"""Threaded CLI and evaluation execution, resource limits, and host slots."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from tests.test_evaluation import FIXTURE_ENTRYPOINT, seed_teams
from tests.test_server import ADMIN, make_client
from triad_uno import cli, evaluation, store, submissions
from triad_uno.host_slots import HostSlots
from triad_uno.match_worker import MatchResult, MatchWorker, SeatSpec
from triad_uno.resources import AdmissionController, MatchResources
from triad_uno.worker import run_worker

if TYPE_CHECKING:
    import sqlite3
    from pathlib import Path

    from triad_uno.engine import GameConfig, GameState


def test_cli_concurrency_reaches_two_games(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The user-facing flag starts overlapping games, rather than just setting a limit."""
    barrier = threading.Barrier(2)

    def run(
        _self: MatchWorker,
        _seed: int,
        _specs: dict[int, SeatSpec],
        _config: GameConfig,
        game_id: str,
    ) -> tuple[None, SimpleNamespace]:
        del game_id
        barrier.wait(timeout=5)
        return None, SimpleNamespace(
            outcome={}, turns=1, fallbacks={}, restarts={}, backend={}, faults=[]
        )

    monkeypatch.setattr(MatchWorker, "run_match", run)
    assert cli.main(["match", "--cmd", sys.executable, "--games", "2", "--concurrency", "2"]) == 0
    assert capsys.readouterr().out.count(": OK") == 2


def test_parallel_evaluation_real_agents_deduped_and_max_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two real four-process matches overlap and persist exactly one result each."""
    db = tmp_path / "event.db"
    conn = store.connect(db)
    teams = ["a", "b", "c", "d"]
    seed_teams(conn, teams, FIXTURE_ENTRYPOINT, tmp_path / "art")
    submissions.freeze_entries(conn, deadline=100)
    evaluation.create_eval(
        conn,
        "parallel",
        evaluation.ScheduleSpec(teams, 4, 7),
        {"match_concurrency": 2, "decision_deadline_s": 10.0},
        max_turns=20,
    )
    barrier = threading.Barrier(2)
    original_claim = evaluation.claim_game

    def short_claim(
        conn: sqlite3.Connection, eval_id: str, worker_id: str, lease_s: float = 300.0
    ) -> evaluation.Claim | None:
        del lease_s
        # Allow OS/SQLite scheduling jitter while still forcing actual renewal.
        return original_claim(conn, eval_id, worker_id, lease_s=1.0)

    monkeypatch.setattr(evaluation, "claim_game", short_claim)
    original_specs = evaluation._build_specs  # noqa: SLF001 - observe leased setup

    def slow_specs(
        conn: sqlite3.Connection,
        seats: list[str],
        eval_id: str,
        backend: str,
        local_contexts: list[Path],
    ) -> dict[int, SeatSpec]:
        time.sleep(1.2)  # Setup itself exceeds the lease and needs renewal.
        return original_specs(conn, seats, eval_id, backend, local_contexts)

    monkeypatch.setattr(evaluation, "_build_specs", slow_specs)
    original = MatchWorker._run_match  # noqa: SLF001 - observe the actual admitted execution
    active = peak = 0
    lock = threading.Lock()

    def run(  # noqa: PLR0913, PLR0917 - mirror the actual match method signature
        self: MatchWorker,
        seed: int,
        specs: dict[int, SeatSpec],
        config: GameConfig | None,
        game_id: str | None,
        chaos_kill: dict[int, list[int]] | None,
    ) -> tuple[GameState, MatchResult]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=10)
            time.sleep(1.2)  # longer than the lease: renewal must keep the attempt alive
            return original(self, seed, specs, config, game_id, chaos_kill)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(MatchWorker, "_run_match", run)
    first = run_worker(str(db), tmp_path / "art", "w", "parallel", max_games=2, poll_s=0.02)
    assert first["done"] == first["submitted"] == 2
    assert first["failed"] == 0, first
    assert peak == 2
    second = run_worker(str(db), tmp_path / "art", "w", "parallel", poll_s=0.02)
    assert second["done"] == 2
    assert second["failed"] == 0, second
    assert conn.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 4
    assert conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 4
    assert len(list((tmp_path / "art" / "replays").glob("parallel-g*.json"))) == 4
    assert evaluation.eval_progress(conn, "parallel")["done"] == 4
    conn.close()


def test_admission_counts_all_games_and_skips_gpu_for_cpu() -> None:
    """Two CPU matches fit the host; two full GPU matches do not."""
    admission = AdmissionController(MatchResources(match_concurrency=2), host_gpu_gib=4.0)
    assert admission.check_static(gpu=False) is None
    gpu_error = admission.check_static(gpu=True)
    assert gpu_error is not None
    assert "GPU" in gpu_error
    too_many = AdmissionController(MatchResources(match_concurrency=3))
    cpu_error = too_many.check_static(gpu=False)
    assert cpu_error is not None
    assert "CPUs" in cpu_error
    with pytest.raises(ValueError, match="positive"):
        MatchResources(match_concurrency=0)


def test_startup_admission_waits_when_no_deadline() -> None:
    """A startup without a deadline waits for its occupied admission slot."""
    admission = AdmissionController(MatchResources())
    assert admission.acquire_startup()
    acquired = threading.Event()

    def waiter() -> None:
        assert admission.acquire_startup()
        acquired.set()
        admission.release_startup()

    thread = threading.Thread(target=waiter)
    thread.start()
    try:
        assert not acquired.wait(0.05)
    finally:
        admission.release_startup()
        thread.join(timeout=5)
    assert acquired.is_set()
    assert not thread.is_alive()


def test_host_slots_are_shared_and_released_after_process_death(tmp_path: Path) -> None:
    """A second OS process cannot take a held slot; crashes release the slot."""
    slots = HostSlots(tmp_path, {"count": 1})
    script = (
        "import sys,time\n"
        "from pathlib import Path\n"
        "from triad_uno.host_slots import HostSlots\n"
        "p=HostSlots(Path(sys.argv[1]), {'count':1})\n"
        "slot=p.acquire('match',1,None)\n"
        "print('locked',flush=True)\n"
        "time.sleep(30)\n"
    )
    process = subprocess.Popen(  # noqa: S603 - launch the literal local fixture below
        [sys.executable, "-c", script, str(tmp_path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "locked"
        assert slots.acquire("match", 1, 0.05) is None
        with pytest.raises(ValueError, match="different"):
            HostSlots(tmp_path, {"count": 2})
        process.kill()
        process.wait(timeout=5)
        handle = slots.acquire("match", 1, 1.0)
        assert handle is not None
        handle.close()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        slots.close()


def test_stale_failure_cannot_requeue_newer_attempt(tmp_path: Path) -> None:
    """A late old executor cannot modify a newer leased game."""
    conn = store.connect(tmp_path / "stale.db")
    evaluation.create_eval(conn, "e", evaluation.ScheduleSpec(["a", "b", "c", "d"], 4, 7), {})
    old = evaluation.claim_game(conn, "e", "old", lease_s=-1)
    evaluation.expire_leases(conn)
    new = evaluation.claim_game(conn, "e", "new")
    assert old is not None
    assert new is not None
    assert old["game_id"] == new["game_id"]
    evaluation.fail_attempt(conn, old["game_id"], old["attempt_no"], "late", infra=True)
    row = conn.execute(
        "SELECT status FROM scheduled_games WHERE id=?", (new["game_id"],)
    ).fetchone()
    assert row["status"] == "running"
    conn.close()


def test_worker_rejects_raising_frozen_concurrency(tmp_path: Path) -> None:
    """Pool flags cannot alter a running evaluation's frozen concurrency."""
    db = tmp_path / "frozen.db"
    conn = store.connect(db)
    evaluation.create_eval(conn, "e", evaluation.ScheduleSpec(["a", "b", "c", "d"], 4, 7), {})
    conn.close()
    with pytest.raises(ValueError, match="frozen"):
        run_worker(str(db), tmp_path / "art", "w", "e", concurrency=2)


def test_infrastructure_retries_are_bounded(tmp_path: Path) -> None:
    """A permanently failing game stops after three attempts."""
    db = tmp_path / "fail.db"
    conn = store.connect(db)
    # No frozen agents: every execution fails before spawning a subprocess.
    evaluation.create_eval(conn, "e", evaluation.ScheduleSpec(["a", "b", "c", "d"], 4, 7), {})
    out = run_worker(str(db), tmp_path / "art", "w", "e")
    assert out["failed"] == out["submitted"] == 3
    assert out["stopped"] is not None
    assert conn.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0
    conn.close()


def test_portal_freezes_parallel_resources_and_rejects_invalid_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API persists the requested cap and rejects invalid settings before insertion."""
    client = make_client(tmp_path, monkeypatch)
    conn = store.connect(tmp_path / "s.db")
    seed_teams(conn, ["a", "b", "c", "d"], FIXTURE_ENTRYPOINT, tmp_path / "art")
    submissions.freeze_entries(conn, deadline=100)
    headers = {"X-Admin-Token": ADMIN}
    response = client.post(
        "/api/admin/eval",
        headers=headers,
        json={
            "eval_id": "parallel",
            "appearances_per_team": 4,
            "resources": {"match_concurrency": 2},
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["manifest"]["resources"]["match_concurrency"] == 2
    invalid_settings: tuple[object, ...] = ({"match_concurrency": 0}, {"unknown_limit": 2}, [])
    for resources in invalid_settings:
        invalid = client.post(
            "/api/admin/eval", headers=headers, json={"eval_id": "invalid", "resources": resources}
        )
        assert invalid.status_code == 400
    assert conn.execute("SELECT 1 FROM eval_manifests WHERE id='invalid'").fetchone() is None
    conn.close()


def test_failed_submission_preparation_preserves_error_and_cleans_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup failures before worker creation must clean and requeue the attempt."""
    conn = store.connect(tmp_path / "prepare-failure.db")
    context = tmp_path / "partial-submission"

    def fail_specs(
        _conn: sqlite3.Connection,
        _seats: list[str],
        _eval_id: str,
        _backend: str,
        contexts: list[Path],
    ) -> dict[int, SeatSpec]:
        context.mkdir()
        contexts.append(context)
        msg = "submission preparation failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(evaluation, "_build_specs", fail_specs)
    try:
        evaluation.create_eval(
            conn, "e", evaluation.ScheduleSpec(["a", "b", "c", "d"], 4, 7), {}
        )
        claim = evaluation.claim_game(conn, "e", "w")
        assert claim is not None
        with pytest.raises(RuntimeError, match="submission preparation failed"):
            evaluation.execute_claimed(conn, claim, "e", tmp_path / "replays")
        assert not context.exists()
        attempt = conn.execute(
            "SELECT status FROM attempts WHERE game_id=? AND attempt_no=?",
            (claim["game_id"], claim["attempt_no"]),
        ).fetchone()
        assert attempt["status"] == "infra-failed"
        game = conn.execute(
            "SELECT status FROM scheduled_games WHERE id=?", (claim["game_id"],)
        ).fetchone()
        assert game["status"] == "scheduled"
    finally:
        conn.close()

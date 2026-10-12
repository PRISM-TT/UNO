"""Evaluation runs: manifests, leased execution, recovery, standings.

Invariants:
- The schedule (seats + seeds) is generated once and frozen in the manifest.
- Infrastructure retries create new attempts; the DB accepts exactly one
  authoritative result per scheduled game (PK on game_id).
- Engine bugs: identify affected games, publish correction, rerun the set.
  Never selectively rerun inconvenient outcomes.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

from . import replay as replay_mod
from . import scheduler as sched_mod
from . import scoring, store
from .engine import RULESET_VERSION, GameConfig
from .match_worker import MatchWorker, MatchWorkerPool, SeatSpec
from .protocol import PROTOCOL_VERSION
from .resources import RESOURCE_KEYS, AdmissionController, MatchResources, resource_settings
from .submissions import _local_command, _materialize, safe_extract

ENGINE_ID = "engine:triad-uno-v1"
WORKER_ID = "worker:match-worker-v1"
_DEFAULT_LEASE_S = 300.0
_LEASE_RENEW_MIN_S = 0.05
_LEASE_RENEW_MAX_S = 30.0
_RENEW_JOIN_TIMEOUT_S = 1.0


class Claim(TypedDict):
    """A leased scheduled game handed to an executor."""

    game_id: str
    attempt_no: int
    seed: int
    seats: str
    block_id: str
    worker_id: str
    lease_expires: float
    lease_s: float


class FrozenEntry(TypedDict, total=False):
    """Frozen executable entry for one team in an evaluation manifest."""

    version_id: int
    digest: str
    entrypoint: list[str]
    execution: str
    archive_path: str
    backend: str
    image: str


@dataclass(frozen=True)
class ScheduleSpec:
    """Inputs that define the frozen rotation schedule for an evaluation."""

    team_ids: list[str]
    appearances_per_team: int
    schedule_seed: int


@dataclass(frozen=True)
class GameResult:
    """Authoritative result payload for one completed game."""

    outcome: dict[str, object]
    seats: list[str]
    worker_id: str | None = None


@dataclass(frozen=True)
class RunOptions:
    """Optional execution overrides for one claimed game."""

    backend: str = "auto"
    timeout: float | None = None
    max_turns: int | None = None
    admission: AdmissionController | None = None
    sessions: MatchWorkerPool | None = None


def create_eval(
    conn: sqlite3.Connection,
    eval_id: str,
    schedule: ScheduleSpec,
    resources: dict[str, object],
    max_turns: int = 1000,
) -> dict[str, object]:
    """Create an evaluation manifest and its frozen game schedule."""
    resource_settings(resources)
    try:
        frozen = json.loads(store.get_meta(conn, "frozen_entries", "{}"))
    except json.JSONDecodeError:
        frozen = {}
    # Snapshot the selected version metadata into the evaluation manifest.
    # Later uploads, designations, or re-freezes cannot alter an in-progress
    # evaluation's executable entries.
    entries: dict[str, FrozenEntry] = {}
    for team in sorted(schedule.team_ids):
        vid = frozen.get(team)
        if vid is None:
            continue
        row = conn.execute(
            "SELECT id, digest, manifest, archive_path FROM submission_versions WHERE id=?",
            (vid,),
        ).fetchone()
        if row is None:
            continue
        entry_manifest = json.loads(row["manifest"])
        try:
            report = json.loads(
                conn.execute(
                    "SELECT report FROM submission_versions WHERE id=?",
                    (vid,),
                ).fetchone()["report"]
            )
        except (TypeError, json.JSONDecodeError):
            report = {}
        build_mode = report.get("stages", {}).get("build", {}).get("mode")
        entries[team] = {
            "version_id": int(row["id"]),
            "digest": row["digest"],
            "entrypoint": entry_manifest.get("entrypoint"),
            "execution": entry_manifest.get("execution"),
            "archive_path": row["archive_path"],
            "backend": "docker" if build_mode == "docker" else "subprocess",
        }
    manifest: dict[str, object] = {
        "eval_id": eval_id,
        "ruleset": RULESET_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "engine": ENGINE_ID,
        "worker": WORKER_ID,
        "teams": sorted(schedule.team_ids),
        "appearances_per_team": schedule.appearances_per_team,
        "schedule_seed": schedule.schedule_seed,
        "resources": resources,
        "max_turns": max_turns,
        "scoring": {"points": [5, 3, 2, 1], "draw": 2.75},
        "entries": entries,
    }
    games = sched_mod.generate_schedule(
        sorted(schedule.team_ids),
        schedule.appearances_per_team,
        schedule.schedule_seed,
        eval_id=eval_id,
    )
    sched_mod.audit_schedule(games, sorted(schedule.team_ids), schedule.appearances_per_team)
    conn.execute(
        "INSERT INTO eval_manifests(id,config,created_at) VALUES(?,?,?)",
        (eval_id, store.dumps(manifest), store.now()),
    )
    for g in games:
        conn.execute(
            "INSERT INTO scheduled_games(id,eval_id,game_no,block_id,seed,seats,"
            "status,created_at) VALUES(?,?,?,?,?,?,?,?)",
            (
                g.game_id,
                eval_id,
                g.game_no,
                g.block_id,
                g.seed,
                store.dumps(g.seats),
                "scheduled",
                store.now(),
            ),
        )
    return manifest


def claim_game(
    conn: sqlite3.Connection, eval_id: str, worker_id: str, lease_s: float = _DEFAULT_LEASE_S
) -> Claim | None:
    """Claim one scheduled game with an expiring lease. None if queue empty."""
    now = store.now()
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute(
            "SELECT g.* FROM scheduled_games g WHERE g.eval_id=? AND g.status='scheduled' "
            "AND NOT EXISTS (SELECT 1 FROM results r WHERE r.game_id=g.id) "
            "AND NOT EXISTS (SELECT 1 FROM attempts a WHERE a.game_id=g.id "
            "AND a.status='running' AND a.lease_expires > ?) "
            "ORDER BY g.game_no LIMIT 1",
            (eval_id, now),
        ).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        game_id = row["id"]
        n = (
            conn.execute(
                "SELECT COALESCE(MAX(attempt_no),0) AS m FROM attempts WHERE game_id=?", (game_id,)
            ).fetchone()["m"]
            + 1
        )
        conn.execute(
            "INSERT INTO attempts(game_id,attempt_no,worker_id,lease_expires,status,"
            "created_at) VALUES(?,?,?,?,?,?)",
            (game_id, n, worker_id, now + lease_s, "running", now),
        )
        conn.execute("UPDATE scheduled_games SET status='running' WHERE id=?", (game_id,))
        conn.execute("COMMIT")
        return Claim(
            game_id=game_id,
            attempt_no=n,
            seed=row["seed"],
            seats=row["seats"],
            block_id=row["block_id"],
            worker_id=worker_id,
            lease_expires=now + lease_s,
            lease_s=lease_s,
        )
    except Exception:
        conn.execute("ROLLBACK")
        raise


def renew_lease(
    conn: sqlite3.Connection,
    game_id: str,
    attempt_no: int,
    worker_id: str,
    lease_s: float = _DEFAULT_LEASE_S,
) -> bool:
    """Extend a running attempt's lease; False if it is no longer owned."""
    cur = conn.execute(
        "UPDATE attempts SET lease_expires=? WHERE game_id=? AND attempt_no=? "
        "AND worker_id=? AND status='running'",
        (store.now() + lease_s, game_id, attempt_no, worker_id),
    )
    return cur.rowcount > 0


def complete_game(
    conn: sqlite3.Connection,
    eval_id: str,
    game_id: str,
    attempt_no: int,
    result: GameResult,
) -> bool:
    """Store authoritative result. Returns False if a result already exists."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        if result.worker_id is not None:
            query = (
                "SELECT status, lease_expires FROM attempts WHERE game_id=? "
                "AND attempt_no=? AND worker_id=?"
            )
            params: list[str | int] = [game_id, attempt_no, result.worker_id]
        else:
            query = "SELECT status, lease_expires FROM attempts WHERE game_id=? AND attempt_no=?"
            params = [game_id, attempt_no]
        attempt = conn.execute(query, params).fetchone()
        if (
            attempt is None
            or attempt["status"] != "running"
            or attempt["lease_expires"] <= store.now()
        ):
            conn.execute("ROLLBACK")
            return False
        pts = scoring.points_for_game(result.outcome, result.seats)
        conn.execute(
            "INSERT INTO results(game_id,eval_id,outcome,points,attempts,created_at)"
            " VALUES(?,?,?,?,?,?)",
            (
                game_id,
                eval_id,
                store.dumps(result.outcome),
                store.dumps(pts),
                attempt_no,
                store.now(),
            ),
        )
    except sqlite3.IntegrityError:
        conn.execute("ROLLBACK")
        return False  # duplicate completion: first write wins
    conn.execute(
        "UPDATE attempts SET status='done' WHERE game_id=? AND attempt_no=? AND status='running'",
        (game_id, attempt_no),
    )
    conn.execute("UPDATE scheduled_games SET status='done' WHERE id=?", (game_id,))
    conn.execute("COMMIT")
    return True


def fail_attempt(
    conn: sqlite3.Connection, game_id: str, attempt_no: int, error: str, *, infra: bool
) -> None:
    """Record an attempt failure and requeue it when the fault is infra.

    Agent faults never reach here (they fallback inside the game).
    infra=True -> attempt invalid, game requeues. infra=False -> recorded.
    """
    status = "infra-failed" if infra else "failed"
    conn.execute("BEGIN IMMEDIATE")
    try:
        changed = conn.execute(
            "UPDATE attempts SET status=?, result=? WHERE game_id=? AND attempt_no=? "
            "AND status='running'",
            (status, store.dumps({"error": error}), game_id, attempt_no),
        ).rowcount
        if infra and changed:
            conn.execute(
                "UPDATE scheduled_games SET status='scheduled' WHERE id=? "
                "AND status='running' AND NOT EXISTS (SELECT 1 FROM results WHERE game_id=?) "
                "AND NOT EXISTS (SELECT 1 FROM attempts WHERE game_id=? AND status='running')",
                (game_id, game_id, game_id),
            )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def expire_leases(conn: sqlite3.Connection) -> int:
    """Requeue expired attempts atomically against concurrent heartbeats."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        rows = conn.execute(
            "SELECT game_id, attempt_no FROM attempts "
            "WHERE status='running' AND lease_expires <= ?",
            (store.now(),),
        ).fetchall()
        for r in rows:
            conn.execute(
                "UPDATE attempts SET status='interrupted' WHERE game_id=? AND attempt_no=?",
                (r["game_id"], r["attempt_no"]),
            )
            conn.execute(
                "UPDATE scheduled_games SET status='scheduled' WHERE id=? AND status='running' "
                "AND NOT EXISTS (SELECT 1 FROM results WHERE game_id=?) "
                "AND NOT EXISTS (SELECT 1 FROM attempts WHERE game_id=? AND status='running')",
                (r["game_id"], r["game_id"], r["game_id"]),
            )
        conn.execute("COMMIT")
        return len(rows)
    except Exception:
        conn.execute("ROLLBACK")
        raise


def quarantine_game(conn: sqlite3.Connection, game_id: str, reason: str) -> None:
    """Corrupt result: remove it so the game reruns. Logged, never silent."""
    conn.execute("DELETE FROM results WHERE game_id=?", (game_id,))
    conn.execute("UPDATE scheduled_games SET status='scheduled' WHERE id=?", (game_id,))
    store.log_admin(conn, "organizer", "quarantine_game", f"{game_id}: {reason}")


def compute_standings(conn: sqlite3.Connection, eval_id: str) -> list[dict[str, object]]:
    """Compute ranked standings from an evaluation's authoritative results."""
    rows = conn.execute(
        "SELECT r.game_id, r.outcome, g.seats, g.block_id FROM results r "
        "JOIN scheduled_games g ON g.id=r.game_id WHERE r.eval_id=?",
        (eval_id,),
    ).fetchall()
    results = [
        {
            "game_id": r["game_id"],
            "block_id": r["block_id"],
            "seats": json.loads(r["seats"]),
            "outcome": json.loads(r["outcome"]),
        }
        for r in rows
    ]
    return scoring.standings(results)


def eval_progress(conn: sqlite3.Connection, eval_id: str) -> dict[str, int]:
    """Return total, done, running, and pending counts for an evaluation."""
    total = conn.execute(
        "SELECT COUNT(*) AS c FROM scheduled_games WHERE eval_id=?", (eval_id,)
    ).fetchone()["c"]
    done = conn.execute("SELECT COUNT(*) AS c FROM results WHERE eval_id=?", (eval_id,)).fetchone()[
        "c"
    ]
    running = conn.execute(
        "SELECT COUNT(*) AS c FROM scheduled_games WHERE eval_id=? AND status='running'", (eval_id,)
    ).fetchone()["c"]
    return {"total": total, "done": done, "running": running, "pending": total - done}


def resolve_entry(
    conn: sqlite3.Connection, team_id: str, eval_id: str | None = None
) -> FrozenEntry | None:
    """Resolve a team's frozen entry from an eval manifest or a dev freeze."""
    if eval_id is not None:
        return _entry_from_manifest(conn, team_id, eval_id)
    return _entry_from_dev_freeze(conn, team_id)


def _entry_from_manifest(
    conn: sqlite3.Connection, team_id: str, eval_id: str
) -> FrozenEntry | None:
    row = conn.execute("SELECT config FROM eval_manifests WHERE id=?", (eval_id,)).fetchone()
    if row is None:
        return None
    entries = json.loads(row["config"]).get("entries", {})
    entry = entries.get(team_id)
    if not isinstance(entry, dict):
        return None
    return cast("FrozenEntry", entry)


def _entry_from_dev_freeze(conn: sqlite3.Connection, team_id: str) -> FrozenEntry | None:
    # Development compatibility for callers that resolve a frozen entry
    # outside an evaluation; official execution always passes eval_id.
    try:
        mapping = json.loads(store.get_meta(conn, "frozen_entries", "{}"))
    except json.JSONDecodeError:
        return None
    vid = mapping.get(team_id)
    if vid is None:
        return None
    row = conn.execute(
        "SELECT manifest, digest FROM submission_versions WHERE id=?", (vid,)
    ).fetchone()
    if row is None:
        return None
    return FrozenEntry(
        entrypoint=json.loads(row["manifest"]).get("entrypoint"), digest=row["digest"]
    )


def resolve_entrypoint(
    conn: sqlite3.Connection, team_id: str, eval_id: str | None = None
) -> list[str] | None:
    """Resolve a team's frozen entrypoint command, if any."""
    entry = resolve_entry(conn, team_id, eval_id)
    return entry.get("entrypoint") if entry else None


def execute_claimed(
    conn: sqlite3.Connection,
    claim: Claim,
    eval_id: str,
    artifact_dir: Path,
    options: RunOptions | None = None,
) -> dict[str, object]:
    """Run one claimed game to completion with guaranteed result-or-requeue."""
    run = options or RunOptions()
    resources, run_max_turns = _resolve_run_settings(conn, eval_id, run.timeout, run.max_turns)
    seats: list[str] = json.loads(claim["seats"])
    local_contexts: list[Path] = []
    accepted = False
    try:
        renewal_conn = store.independent_connection(conn)
    except Exception as exc:
        fail_attempt(conn, claim["game_id"], claim["attempt_no"], str(exc), infra=True)
        _cleanup_contexts(local_contexts)
        raise
    worker: MatchWorker | None = None
    stop_renew = threading.Event()
    lease_lost = threading.Event()
    renewer = threading.Thread(
        target=_renew_loop, args=(renewal_conn, claim, stop_renew, lease_lost), daemon=True
    )
    renewer.start()
    try:
        # Submission extraction and setup are part of the leased attempt.
        specs = _build_specs(conn, seats, eval_id, run.backend, local_contexts)
        worker = (
            run.sessions.get(resources, run.admission)
            if run.sessions is not None and run.admission is not None
            else MatchWorker(resources=resources, admission=run.admission)
        )
        # In-process fast path is NOT used here: official games always go
        # through the protocol worker (subprocess seats), even in dev.
        state, res = worker.run_match(
            claim["seed"], specs, GameConfig(max_turns=run_max_turns), game_id=claim["game_id"]
        )
        # Replay artifact: seed + uid action log reconstructed from history?
        # We persist outcome + public history + points (no hidden hands).
        payload: dict[str, object] = {
            "manifest": {
                "eval_id": eval_id,
                "seed": claim["seed"],
                "seats": seats,
                "block_id": claim["block_id"],
            },
            "outcome": res.outcome,
            "turns": res.turns,
            "history": state.history,
            "fallbacks": res.fallbacks,
            "faults": res.faults,
        }
        # Keep every attempt's artifact isolated until the lease and the
        # authoritative-result insert have both succeeded. A stale attempt
        # must never overwrite the public replay for the accepted attempt.
        staged_dir = artifact_dir / "attempts" / claim["game_id"] / str(claim["attempt_no"])
        staged_path = replay_mod.save_replay(staged_dir, "replay", payload)
        _raise_if_lease_lost(lease_lost)
        ok = complete_game(
            conn,
            eval_id,
            claim["game_id"],
            claim["attempt_no"],
            GameResult(res.outcome, seats, claim.get("worker_id")),
        )
        accepted = ok
        replay_error: str | None = None
        if ok:
            try:
                artifact_dir.mkdir(parents=True, exist_ok=True)
                published_tmp = artifact_dir / (
                    f".{claim['game_id']}.json.attempt-{claim['attempt_no']}.tmp"
                )
                shutil.copyfile(staged_path, published_tmp)
                published_tmp.replace(artifact_dir / f"{claim['game_id']}.json")
            except OSError as exc:
                # The DB result is already authoritative. Do not turn a
                # publication failure into a requeue that could run twice.
                replay_error = f"replay publication failed: {exc}"
    except Exception as exc:
        fail_attempt(
            conn, claim["game_id"], claim["attempt_no"], f"{type(exc).__name__}: {exc}", infra=True
        )
        raise
    finally:
        stop_renew.set()
        renewer.join(timeout=_RENEW_JOIN_TIMEOUT_S)
        if local_contexts and worker is not None:
            worker.close()
        _cleanup_contexts(local_contexts)
    result: dict[str, object] = {"ok": ok, "duplicate": not ok, "outcome": res.outcome}
    if accepted and replay_error is not None:
        result["replay_error"] = replay_error
    return result


def _resolve_run_settings(
    conn: sqlite3.Connection, eval_id: str, timeout: float | None, max_turns: int | None
) -> tuple[MatchResources, int]:
    eval_row = conn.execute("SELECT config FROM eval_manifests WHERE id=?", (eval_id,)).fetchone()
    if eval_row is None:
        msg = f"unknown evaluation {eval_id}"
        raise RuntimeError(msg)
    eval_config = json.loads(eval_row["config"])
    run_timeout = (
        timeout
        if timeout is not None
        else float(eval_config.get("resources", {}).get("decision_deadline_s", 5.0))
    )
    run_max_turns = max_turns if max_turns is not None else int(eval_config.get("max_turns", 1000))
    resource_values = eval_config.get("resources", {})
    resource_kwargs = {k: v for k, v in resource_values.items() if k in RESOURCE_KEYS}
    resource_kwargs["decision_deadline_s"] = run_timeout
    return MatchResources(**resource_kwargs), run_max_turns


def _build_specs(
    conn: sqlite3.Connection,
    seats: list[str],
    eval_id: str,
    backend: str,
    local_contexts: list[Path],
) -> dict[int, SeatSpec]:
    specs: dict[int, SeatSpec] = {}
    for i, team in enumerate(seats):
        entry = resolve_entry(conn, team, eval_id)
        if entry is None:
            msg = f"no frozen entry for team {team}"
            raise RuntimeError(msg)
        ep = entry.get("entrypoint")
        if not ep:
            msg = f"no frozen entry for team {team}"
            raise RuntimeError(msg)
        selected_backend = entry.get("backend", "subprocess") if backend == "auto" else backend
        if selected_backend == "docker":
            image = entry.get("image") or entry.get("digest", "")
            specs[i] = SeatSpec(
                seat=i,
                backend="docker",
                image=image,
                entrypoint=ep,
                gpu=entry.get("execution") == "gpu",
            )
        else:
            cwd: str | None = None
            env: dict[str, str] | None = None
            archive = entry.get("archive_path")
            if archive:
                files, err = safe_extract(Path(archive).read_bytes(), Path(archive).name)
                if err or files is None:
                    raise RuntimeError(err or "unable to extract submission")
                cwd_path = _materialize(files, Path(archive).parent)
                local_contexts.append(cwd_path)
                cwd = str(cwd_path)
                env = {
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                    "PYTHONPATH": str(Path(__file__).parents[1]),
                    "HOME": str(cwd_path / ".home"),
                }
                (cwd_path / ".home").mkdir(exist_ok=True)
                ep = _local_command(ep, cwd_path)
            specs[i] = SeatSpec(seat=i, backend="subprocess", cmd=ep, cwd=cwd, env=env)
    return specs


def _renew_loop(
    conn: sqlite3.Connection, claim: Claim, stop_renew: threading.Event, lease_lost: threading.Event
) -> None:
    lease_s = float(claim.get("lease_s", _DEFAULT_LEASE_S))
    interval = max(_LEASE_RENEW_MIN_S, min(_LEASE_RENEW_MAX_S, lease_s / 3.0))
    try:
        while not stop_renew.wait(interval):
            if not renew_lease(
                conn,
                claim["game_id"],
                claim["attempt_no"],
                claim.get("worker_id", ""),
                lease_s=lease_s,
            ):
                lease_lost.set()
                return
    except sqlite3.Error:
        lease_lost.set()
    finally:
        conn.close()


def _raise_if_lease_lost(lease_lost: threading.Event) -> None:
    if lease_lost.is_set():
        msg = "evaluation lease was lost during execution"
        raise RuntimeError(msg)


def _cleanup_contexts(contexts: list[Path]) -> None:
    for context in contexts:
        shutil.rmtree(context, ignore_errors=True)

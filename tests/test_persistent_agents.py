"""Regressions for warm sessions, game isolation, reservations, and rotation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

from triad_uno import match_worker
from triad_uno.agent_session import ProcSession
from triad_uno.engine import GameConfig
from triad_uno.match_worker import MatchWorker, SeatSpec, run_matches_concurrent
from triad_uno.resources import AdmissionController, MatchResources

FIXTURE = Path(__file__).parent / "fixture_agent.py"
CHECKPOINT_AGENT = """
import json,sys
seen=set()
for raw in sys.stdin:
    m=json.loads(raw)
    assert m['request_id'] not in seen
    seen.add(m['request_id'])
    r={'request_id':m['request_id']}
    if m['type']=='initialize':
        r.update(type='ready',agent_state={'game':m['game_id'],'count':0})
    elif m['type']=='act':
        cp=m['agent_state']
        assert cp['game']==m['game_id']
        r.update(type='action',action_id=m['observation']['legal_actions'][0]['action_id'],
                 agent_state={'game':m['game_id'],'count':cp['count']+1})
    else:
        r.update(type='done')
    print(json.dumps(r),flush=True)
"""


def test_same_process_fresh_checkpoint_unique_requests_and_crash_recovery() -> None:
    """Each game starts fresh; a mid-game restart retains its accepted state."""
    worker = MatchWorker(persistent=True)
    specs = {
        s: SeatSpec(s, "subprocess", cmd=[sys.executable, "-c", CHECKPOINT_AGENT]) for s in range(4)
    }
    try:
        _, first = worker.run_match(11, specs, GameConfig(max_turns=20), game_id="repeated")
        sessions = dict(worker._sessions)  # noqa: SLF001 - verify actual process lifetimes
        pids = {s: p.proc.pid for s, p in sessions.items() if p.proc is not None}
        _, second = worker.run_match(11, specs, GameConfig(max_turns=20), game_id="repeated")
        assert not first.faults
        assert not second.faults
        assert pids == {s: p.proc.pid for s, p in sessions.items() if p.proc is not None}
        assert all(second.checkpoints[s]["count"] == second.decisions[s] for s in specs)
        _, third = worker.run_match(
            11, specs, GameConfig(max_turns=20), game_id="next", chaos_kill={0: [3]}
        )
        assert third.fallbacks[0] == 0
        assert third.restarts[0] == 1
        assert third.checkpoints[0]["count"] == third.decisions[0]
        assert all(third.checkpoints[s]["game"] == "next" for s in specs)
    finally:
        worker.close()
    assert all(s.is_process_gone() for s in sessions.values())
    assert worker.admission.acquire_match(timeout=0)
    worker.admission.release_match()


def test_docker_sessions_rotate_without_new_launch_or_daemon_probe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Simulated Docker uses real protocol peers and keeps its host slot locked."""
    launches = []
    removals = []
    probes = []
    original = ProcSession._launch_process  # noqa: SLF001 - count process creations

    def launch(self: ProcSession) -> str | None:
        launches.append(self.container_name)
        return original(self)

    monkeypatch.setattr(ProcSession, "_launch_process", launch)
    monkeypatch.setattr(
        ProcSession, "_extra_cleanup", lambda self: removals.append(self.container_name)
    )
    monkeypatch.setattr(match_worker, "docker_daemon_ok", lambda: probes.append(1) or True)
    monkeypatch.setattr(
        match_worker,
        "build_docker_command",
        lambda image, *_args, **_kw: [sys.executable, str(FIXTURE), image],
    )
    admission = AdmissionController(lock_dir=tmp_path / "slots")
    worker = MatchWorker(admission=admission, persistent=True)
    specs = {s: SeatSpec(s, "docker", image=f"image-{s}") for s in range(4)}
    try:
        worker.run_match(12, specs, GameConfig(max_turns=12))
        assert not admission.acquire_match(timeout=0)
        rotated = {s: SeatSpec(s, "docker", image=f"image-{(s + 1) % 4}") for s in range(4)}
        worker.run_match(13, rotated, GameConfig(max_turns=12))
        assert len(launches) == 4
        assert not removals
        assert len(probes) == 1
        # Change one executable after rotation: only that execution is recycled.
        rotated[0] = SeatSpec(0, "docker", image="updated-image")
        worker.run_match(14, rotated, GameConfig(max_turns=12))
        assert len(launches) == 5
        assert len(set(launches)) == 5
        assert len(removals) == 1
    finally:
        worker.close()
    assert len(removals) == 5
    assert admission.acquire_match(timeout=0)
    admission.release_match()
    admission.close()


def test_concurrent_helper_caps_warm_tables_at_admission_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requesting extra executor threads cannot deadlock on retained slots."""
    launches = []
    original = ProcSession._launch_process  # noqa: SLF001 - count process creations

    def launch(self: ProcSession) -> str | None:
        launches.append(self)
        return original(self)

    monkeypatch.setattr(ProcSession, "_launch_process", launch)
    worker = MatchWorker(resources=MatchResources(match_concurrency=1))
    specs = {s: SeatSpec(s, "subprocess", cmd=[sys.executable, str(FIXTURE)]) for s in range(4)}
    results = run_matches_concurrent(worker, [(i, specs) for i in range(5)], max_workers=3)
    assert len(results) == 5
    assert len(launches) == 4
    assert all(not r.faults for r in results if r is not None)
    assert all(s.is_process_gone() for s in launches)


def test_legacy_peer_exiting_after_done_restarts_without_fallbacks() -> None:
    """Reuse remains compatible with old one-shot agent images."""
    agent = CHECKPOINT_AGENT
    agent += "    if m['type']=='game_over': break\n"
    worker = MatchWorker(persistent=True)
    specs = {s: SeatSpec(s, "subprocess", cmd=[sys.executable, "-c", agent]) for s in range(4)}
    try:
        for i in range(4):
            _, result = worker.run_match(i, specs, GameConfig(max_turns=8))
            assert not result.faults
            assert not any(result.fallbacks.values())
    finally:
        worker.close()

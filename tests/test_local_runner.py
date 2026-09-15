"""Local subprocess runner tests: handshake, faults, checkpoint restart."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from triad_uno import engine
from triad_uno import protocol as proto
from triad_uno.baselines import HeuristicAgent, RandomAgent
from triad_uno.engine import GameConfig, GameState
from triad_uno.local_runner import run_protocol_game

if TYPE_CHECKING:
    import pytest

    from triad_uno.agent_session import BaselineAgent

FIXTURE_AGENT = Path(__file__).resolve().parent / "fixture_agent.py"
SIMPLE_AGENT = [sys.executable, str(FIXTURE_AGENT)]

COUNTER_AGENT = (
    "import sys, json\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\\n'); sys.stdout.flush()\n"
    "for raw in sys.stdin:\n"
    "    m = json.loads(raw)\n"
    "    t = m.get('type')\n"
    "    if t == 'initialize':\n"
    "        send({'type':'ready','request_id':m['request_id'],'agent_state':None})\n"
    "    elif t == 'act':\n"
    "        legal = m['observation']['legal_actions']\n"
    "        st = m.get('agent_state') or {'count':0}\n"
    "        nxt = int(st.get('count', 0)) + 1\n"
    "        send({'type':'action','request_id':m['request_id'],"
    "              'action_id':legal[0]['action_id'],'agent_state':{'count':nxt}})\n"
    "    elif t == 'game_over':\n"
    "        send({'type':'done','request_id':m['request_id']}); break\n"
)

FAULTY_SCRIPT = (
    "import sys, json\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\\n'); sys.stdout.flush()\n"
    "for raw in sys.stdin:\n"
    "    m = json.loads(raw)\n"
    "    if m['type'] == 'initialize': send({'type':'ready','request_id':m['request_id']})\n"
    "    elif m['type'] == 'act': send({'type':'action',"
    "'request_id':m['request_id'],'action_id':'a999'})\n"
    "    elif m['type'] == 'game_over': send({'type':'done','request_id':m['request_id']}); break\n"
)

INIT_RESET_AGENT = (
    "import sys, json\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\\n'); sys.stdout.flush()\n"
    "for raw in sys.stdin:\n"
    "    m = json.loads(raw)\n"
    "    if m['type'] == 'initialize':\n"
    "        send({'type':'ready','request_id':m['request_id'],"
    "              'agent_state':{'src':'init','count':0}})\n"
    "    elif m['type'] == 'act':\n"
    "        legal = m['observation']['legal_actions']\n"
    "        st = m.get('agent_state') or {'src':'init','count':0}\n"
    "        nxt = int(st.get('count', 0)) + 1\n"
    "        send({'type':'action','request_id':m['request_id'],"
    "              'action_id':legal[0]['action_id'],"
    "              'agent_state':{'src':'act','count':nxt}})\n"
    "    elif m['type'] == 'game_over':\n"
    "        send({'type':'done','request_id':m['request_id']}); break\n"
)


def run_game_with(
    seed: int,
    cmds: dict[int, list[str]],
    baselines_kind: str = "heuristic",
    chaos: dict[int, list[int]] | None = None,
    timeout: float = 10.0,
) -> tuple[GameState, dict[str, Any]]:
    """Run one protocol game with subprocess agents and baseline opponents."""
    base_cls = RandomAgent if baselines_kind == "random" else HeuristicAgent
    baselines: dict[int, BaselineAgent] = {
        i: base_cls(seed * 10 + i) for i in range(4) if i not in cmds
    }
    return run_protocol_game(
        seed,
        cmds,
        baselines,
        GameConfig(),
        timeout=timeout,
        game_id=f"test-{seed}",
        chaos_kill=chaos,
    )


def test_subprocess_agent_completes_with_no_fallbacks() -> None:
    """A well-behaved subprocess agent completes with no fallbacks."""
    final, info = run_game_with(101, {0: SIMPLE_AGENT})
    assert final.phase == "FINISHED"
    assert info["fallbacks"][0] == 0
    assert info["restarts"][0] == 0
    assert info["outcome"]["reason"] == "all_placed"


def test_illegal_action_id_gets_fallback_and_game_completes() -> None:
    """An illegal action id triggers a fallback while the game still finishes."""
    final, info = run_game_with(104, {0: [sys.executable, "-c", FAULTY_SCRIPT]})
    assert final.phase == "FINISHED"
    assert info["fallbacks"][0] > 0
    assert any(f["seat"] == 0 and f["error"] == "illegal action id" for f in info["faults"])


def test_checkpoint_survives_crash_restart_with_continuity() -> None:
    """A crashed agent restarts and its checkpoint count keeps advancing."""
    # Counter agent increments count per decision; kill mid-game and verify the
    # replacement continues the count instead of resetting.
    final, info = run_game_with(105, {0: [sys.executable, "-c", COUNTER_AGENT]}, chaos={0: [3]})
    assert final.phase == "FINISHED"
    assert info["restarts"][0] >= 1
    assert info["fallbacks"][0] == 0  # respawn succeeded; no fallback needed
    final_count = info["checkpoints"][0]["count"]
    assert final_count == info["decisions"][0], (final_count, info["decisions"])


def test_restarted_agent_receives_full_entitled_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replaced agent's first observation carries the full public history."""
    # After a kill, the replacement's first observation must still carry the
    # complete public history (needed to reconstruct beliefs).
    seen_histories: list[int] = []
    orig_observe = engine.observe

    def spy_observe(s: GameState, seat: int) -> dict[str, object]:
        obs = orig_observe(s, seat)
        if seat == 0 and s.phase != engine.FINISHED:
            history = cast("list[object]", obs["history"])
            seen_histories.append(len(history))
        return obs

    monkeypatch.setattr(engine, "observe", spy_observe)
    final, _info = run_game_with(106, {0: [sys.executable, "-c", COUNTER_AGENT]}, chaos={0: [4]})
    assert final.phase == "FINISHED"
    assert seen_histories == sorted(seen_histories)  # history only grows
    assert seen_histories[-1] > 3  # late-game replacement saw full history
    assert proto.check_observation_shape(orig_observe(final, 0)) is None


def test_restart_initialize_cannot_replace_accepted_checkpoint() -> None:
    """A restart's initialize cannot replace the accepted checkpoint."""
    # Regression: the local runner's respawn path used to accept the
    # replacement's initialize checkpoint, silently discarding the last
    # accepted one. Here initialize returns {"src": "init", "count": 0} while
    # every act returns {"src": "act", "count": n}. A mid-game kill must
    # preserve the accepted "act" lineage, not restart the count.
    final, info = run_game_with(107, {0: [sys.executable, "-c", INIT_RESET_AGENT]}, chaos={0: [3]})
    assert final.phase == "FINISHED"
    assert info["restarts"][0] >= 1
    assert info["fallbacks"][0] == 0
    assert info["decisions"][0] > 3
    cp = info["checkpoints"][0]
    assert cp["src"] == "act", cp
    assert cp["count"] == info["decisions"][0], (cp, info["decisions"])


CFG_LOADING_AGENT = (
    "import sys, json\n"
    "cfg = open('agent.cfg').read().strip()\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\\n'); sys.stdout.flush()\n"
    "for raw in sys.stdin:\n"
    "    m = json.loads(raw)\n"
    "    if m['type'] == 'initialize':\n"
    "        send({'type':'ready','request_id':m['request_id'],'agent_state':{'cfg':cfg}})\n"
    "    elif m['type'] == 'act':\n"
    "        legal = m['observation']['legal_actions']\n"
    "        send({'type':'action','request_id':m['request_id'],"
    "              'action_id':legal[0]['action_id'],'agent_state':m.get('agent_state')})\n"
    "    elif m['type'] == 'game_over':\n"
    "        send({'type':'done','request_id':m['request_id']}); break\n"
)


def test_per_seat_working_directory(tmp_path: Path) -> None:
    """Each agent runs from its own working directory when configured."""
    # Submissions may load relative configuration or weights: per-seat cwd
    # support runs each agent from its own directory.
    (tmp_path / "agent.cfg").write_text("cfg-ok")
    cmd = [sys.executable, "-c", CFG_LOADING_AGENT]
    baselines: dict[int, BaselineAgent] = {i: HeuristicAgent(1080 + i) for i in (1, 2, 3)}
    # Without the seat cwd the relative open() fails (cwd is the repo root).
    final, info = run_protocol_game(
        108, {0: cmd}, baselines, GameConfig(), timeout=10.0, game_id="test-108-nocwd"
    )
    assert final.phase == "FINISHED"
    assert info["fallbacks"][0] > 0  # crashed on initialize without its dir
    # With it, the submission loads its config and plays cleanly.
    final, info = run_protocol_game(
        108,
        {0: cmd},
        baselines,
        GameConfig(),
        timeout=10.0,
        game_id="test-108-cwd",
        agent_cwds={0: str(tmp_path)},
    )
    assert final.phase == "FINISHED"
    assert info["fallbacks"][0] == 0
    assert info["checkpoints"][0]["cfg"] == "cfg-ok"

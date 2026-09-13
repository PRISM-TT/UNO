"""SDK + subprocess protocol tests: handshake, faults, checkpoint restart."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

FAULTY_SCRIPT = (
    "import sys, json\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\\n'); sys.stdout.flush()\n"
    "for raw in sys.stdin:\n"
    "    m = json.loads(raw)\n"
    "    if m['type'] == 'initialize': send({'type':'ready','request_id':m['request_id']})\n"
    "    elif m['type'] == 'act': send({'type':'action','request_id':m['request_id'],'action_id':'a999'})\n"
    "    elif m['type'] == 'game_over': send({'type':'done','request_id':m['request_id']}); break\n"
)


def run_game_with(seed, cmds, baselines_kind="heuristic", chaos=None, timeout=10.0):
    from triad_uno.baselines import HeuristicAgent, RandomAgent
    from triad_uno.engine import GameConfig
    from triad_uno.local_runner import run_protocol_game
    base_cls = RandomAgent if baselines_kind == "random" else HeuristicAgent
    baselines = {i: base_cls(seed * 10 + i) for i in range(4) if i not in cmds}
    return run_protocol_game(seed, cmds, baselines, GameConfig(),
                             timeout=timeout, game_id=f"test-{seed}",
                             chaos_kill=chaos)


def py_example(name):
    return [sys.executable, str(ROOT / "examples" / name / "agent.py")]


def test_python_heuristic_over_protocol_no_fallbacks():
    final, info = run_game_with(101, {0: py_example("python_heuristic")})
    assert final.phase == "FINISHED"
    assert info["fallbacks"][0] == 0
    assert info["restarts"][0] == 0
    assert info["outcome"]["reason"] == "all_placed"


def test_python_torch_example_completes_without_torch():
    final, info = run_game_with(102, {1: py_example("python_torch")})
    assert final.phase == "FINISHED"
    assert info["fallbacks"][1] == 0


def test_node_example_completes_game():
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    final, info = run_game_with(103, {2: [shutil.which("node"),
                                          str(ROOT / "examples" / "node" / "agent.js")]})
    assert final.phase == "FINISHED"
    assert info["fallbacks"][2] == 0


def test_illegal_action_id_gets_fallback_and_game_completes():
    final, info = run_game_with(104, {0: [sys.executable, "-c", FAULTY_SCRIPT]})
    assert final.phase == "FINISHED"
    assert info["fallbacks"][0] > 0
    assert any(f["seat"] == 0 and f["error"] == "illegal action id"
               for f in info["faults"])


def test_checkpoint_survives_crash_restart_with_continuity():
    # Counter agent increments count per decision; kill mid-game and verify the
    # replacement continues the count instead of resetting.
    final, info = run_game_with(105, {0: py_example("python_counter")},
                                chaos={0: [3]})
    assert final.phase == "FINISHED"
    assert info["restarts"][0] >= 1
    assert info["fallbacks"][0] == 0  # respawn succeeded; no fallback needed
    final_count = info["checkpoints"][0]["count"]
    assert final_count == info["decisions"][0], (final_count, info["decisions"])


def test_restarted_agent_receives_full_entitled_history():
    # After a kill, the replacement's first observation must still carry the
    # complete public history (needed to reconstruct beliefs).
    from triad_uno import engine
    from triad_uno import protocol as proto
    seen_histories = []
    orig_observe = engine.observe

    def spy_observe(s, seat):
        obs = orig_observe(s, seat)
        if seat == 0 and s.phase != engine.FINISHED:
            seen_histories.append(len(obs["history"]))
        return obs

    engine.observe = spy_observe
    try:
        final, _info = run_game_with(106, {0: py_example("python_counter")},
                                     chaos={0: [4]})
    finally:
        engine.observe = orig_observe
    assert final.phase == "FINISHED"
    assert seen_histories == sorted(seen_histories)  # history only grows
    assert seen_histories[-1] > 3  # late-game replacement saw full history
    assert proto.check_observation_shape(orig_observe(final, 0)) is None

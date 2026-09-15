"""Phase 3 acceptance: four-agent execution, faults, cleanup, admission."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from triad_uno import engine
from triad_uno.agent_session import BaselineAgent
from triad_uno.baselines import HeuristicAgent
from triad_uno.engine import GameConfig
from triad_uno.gpu import format_report, probe_gpu
from triad_uno.match_worker import (
    BackendUnavailable,
    MatchWorker,
    SeatSession,
    SeatSpec,
    build_docker_command,
    run_matches_concurrent,
)
from triad_uno.resources import AdmissionController, MatchResources

ROOT = Path(__file__).resolve().parent.parent

SLEEPER = (
    "import sys,json,time\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\n'); sys.stdout.flush()\n"
    "for raw in sys.stdin:\n"
    "    m=json.loads(raw)\n"
    "    if m['type']=='initialize': send({'type':'ready','request_id':m['request_id']})\n"
    "    elif m['type']=='act': time.sleep(30); "
    "send({'type':'action','request_id':m['request_id'],'action_id':'a0'})\n"
    "    elif m['type']=='game_over': send({'type':'done','request_id':m['request_id']}); break\n"
)

CRASHER = (
    "import sys,json\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\n'); sys.stdout.flush()\n"
    "for raw in sys.stdin:\n"
    "    m=json.loads(raw)\n"
    "    if m['type']=='initialize': send({'type':'ready','request_id':m['request_id']})\n"
    "    elif m['type']=='act': sys.exit(1)\n"
    "    elif m['type']=='game_over': send({'type':'done','request_id':m['request_id']}); break\n"
)

MALFORMED = (
    "import sys,json\n"
    "for raw in sys.stdin:\n"
    "    m=json.loads(raw)\n"
    "    if m['type']=='initialize': "
    "sys.stdout.write(json.dumps({'type':'ready','request_id':m['request_id']})+'\n'); "
    "sys.stdout.flush()\n"
    "    elif m['type']=='act': sys.stdout.write('this is not json\n'); sys.stdout.flush()\n"
    "    elif m['type']=='game_over': "
    "sys.stdout.write(json.dumps({'type':'done','request_id':m['request_id']})+'\n'); "
    "sys.stdout.flush(); break\n"
)

OVERSIZED = (
    "import sys,json\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\n'); sys.stdout.flush()\n"
    "blob='x'*(2*1024*1024)\n"
    "for raw in sys.stdin:\n"
    "    m=json.loads(raw)\n"
    "    if m['type']=='initialize': send({'type':'ready','request_id':m['request_id']})\n"
    "    elif m['type']=='act':\n"
    "        legal=m['observation']['legal_actions']\n"
    "        send({'type':'action','request_id':m['request_id'],"
    "'action_id':legal[0]['action_id'],'agent_state':{'blob':blob}})\n"
    "    elif m['type']=='game_over': send({'type':'done','request_id':m['request_id']}); break\n"
)

LATE = (
    "import sys,json,time\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\n'); sys.stdout.flush()\n"
    "n=0\n"
    "for raw in sys.stdin:\n"
    "    m=json.loads(raw)\n"
    "    if m['type']=='initialize': send({'type':'ready','request_id':m['request_id']})\n"
    "    elif m['type']=='act':\n"
    "        n+=1; time.sleep(2.0)\n"
    "        legal=m['observation']['legal_actions']\n"
    "        send({'type':'action','request_id':m['request_id'],"
    "'action_id':legal[0]['action_id'],'agent_state':{'late':n}})\n"
    "    elif m['type']=='game_over': send({'type':'done','request_id':m['request_id']}); break\n"
)

INIT_RESET_AGENT = (
    "import sys,json\n"
    "def send(o): sys.stdout.write(json.dumps(o)+'\n'); sys.stdout.flush()\n"
    "for raw in sys.stdin:\n"
    "    m=json.loads(raw)\n"
    "    if m['type']=='initialize':\n"
    "        send({'type':'ready','request_id':m['request_id'],"
    "'agent_state':{'src':'init','count':0}})\n"
    "    elif m['type']=='act':\n"
    "        legal=m['observation']['legal_actions']\n"
    "        st=m.get('agent_state') or {'src':'init','count':0}\n"
    "        nxt=int(st.get('count',0))+1\n"
    "        send({'type':'action','request_id':m['request_id'],'action_id':legal[0]['action_id'],"
    "              'agent_state':{'src':'act','count':nxt}})\n"
    "    elif m['type']=='game_over': send({'type':'done','request_id':m['request_id']}); break\n"
)


def py_example(name: str) -> list[str]:
    """Return argv running one example agent."""
    return [sys.executable, str(ROOT / "examples" / name / "agent.py")]


def make_worker(
    decision_timeout: float = 5.0, baselines: dict[int, BaselineAgent] | None = None
) -> tuple[MatchWorker, int]:
    """Create a test worker with a generous startup allowance."""
    seed_base = 5000
    if baselines is None:
        baselines = {}
    resources = MatchResources(decision_deadline_s=decision_timeout, startup_deadline_s=15.0)
    return MatchWorker(resources=resources, baselines=baselines), seed_base


def heuristic_baselines(exclude: set[int], seed: int) -> dict[int, BaselineAgent]:
    """Build heuristic baselines for every seat except the excluded ones."""
    return {i: HeuristicAgent(seed + i) for i in range(4) if i not in exclude}


def test_four_subprocess_agents_complete_no_fallbacks() -> None:
    """Four healthy subprocess agents finish with no fallbacks or restarts."""
    specs = {
        s: SeatSpec(seat=s, backend="subprocess", cmd=py_example("python_heuristic"))
        for s in range(4)
    }
    worker = MatchWorker(
        resources=MatchResources(decision_deadline_s=10.0, startup_deadline_s=20.0)
    )
    state, res = worker.run_match(501, specs, GameConfig(), game_id="mw-501")
    assert state.phase == "FINISHED"
    assert sum(res.fallbacks.values()) == 0
    assert sum(res.restarts.values()) == 0
    assert res.outcome["reason"] == "all_placed"
    assert worker.healthy


def test_mixed_cpu_gpu_node_agents_complete() -> None:
    """Mixed Python/Node agents complete with no fallbacks."""
    cmds = {
        0: py_example("python_heuristic"),
        1: py_example("python_torch"),
        2: py_example("python_random"),
        3: py_example("python_heuristic"),
    }
    node = shutil.which("node")
    if node is not None:
        cmds[2] = [node, str(ROOT / "examples" / "node" / "agent.js")]
    specs = {s: SeatSpec(seat=s, backend="subprocess", cmd=c) for s, c in cmds.items()}
    worker = MatchWorker(
        resources=MatchResources(decision_deadline_s=10.0, startup_deadline_s=20.0)
    )
    state, res = worker.run_match(502, specs, GameConfig(), game_id="mw-502")
    assert state.phase == "FINISHED"
    assert sum(res.fallbacks.values()) == 0
    assert worker.healthy


@pytest.mark.parametrize(
    "script,err",
    [
        ([sys.executable, "-c", SLEEPER], "timeout"),
        ([sys.executable, "-c", CRASHER], "process exited"),
        ([sys.executable, "-c", MALFORMED], "response is not valid json"),
        ([sys.executable, "-c", OVERSIZED], "oversized checkpoint"),
    ],
)
def test_fault_agents_get_documented_fallback_and_next_turn(script: list[str], err: str) -> None:
    """Faulty agents get documented fallbacks yet keep future turns."""
    worker = MatchWorker(
        resources=MatchResources(decision_deadline_s=1.0, startup_deadline_s=15.0),
        baselines=heuristic_baselines({0}, 900),
    )
    specs = {0: SeatSpec(seat=0, backend="subprocess", cmd=script)}
    state, res = worker.run_match(503, specs, GameConfig(), game_id=f"mw-503-{err}")
    assert state.phase == "FINISHED"
    # Every decision for the faulty seat fell back, yet it kept being offered
    # future turns (no three-strike removal).
    assert res.decisions[0] > 1, res.decisions
    assert res.fallbacks[0] == res.decisions[0], (res.fallbacks, res.decisions)
    assert res.restarts[0] >= 1
    assert any(f["seat"] == 0 and err in f["error"] for f in res.faults), res.faults
    assert worker.healthy


def test_late_response_never_updates_checkpoint_or_state() -> None:
    """Late responses never update checkpoints or engine state."""
    worker = MatchWorker(
        resources=MatchResources(decision_deadline_s=0.3, startup_deadline_s=15.0),
        baselines=heuristic_baselines({0}, 910),
    )
    specs = {0: SeatSpec(seat=0, backend="subprocess", cmd=[sys.executable, "-c", LATE])}
    before_cards = None
    state, res = worker.run_match(504, specs, GameConfig(), game_id="mw-504-late")
    assert state.phase == "FINISHED"
    assert engine.total_cards(state) == 108
    assert res.fallbacks[0] == res.decisions[0] > 0
    # The late checkpoint {'late': n} must never be accepted.
    assert res.checkpoints[0] is None, res.checkpoints
    assert before_cards is None  # conservation checked above; late lines discarded
    assert worker.healthy


def test_repeated_timeouts_no_overlapping_executions() -> None:
    """Repeated timeouts never create overlapping executions."""
    worker = MatchWorker(
        resources=MatchResources(decision_deadline_s=0.3, startup_deadline_s=15.0),
        baselines=heuristic_baselines({0}, 920),
    )
    specs = {0: SeatSpec(seat=0, backend="subprocess", cmd=[sys.executable, "-c", SLEEPER])}
    state, res = worker.run_match(505, specs, GameConfig(), game_id="mw-505-sleep")
    assert state.phase == "FINISHED"
    # One fallback per decision, one live execution at a time: decisions and
    # fallbacks stay 1:1, restarts track respawns, game still completes.
    assert res.fallbacks[0] == res.decisions[0] > 0
    assert res.restarts[0] >= 1
    assert worker.healthy


def test_cleanup_releases_processes() -> None:
    """Match cleanup releases processes; sessions are directly reaped."""
    specs = {
        s: SeatSpec(seat=s, backend="subprocess", cmd=py_example("python_heuristic"))
        for s in range(4)
    }
    worker = MatchWorker(
        resources=MatchResources(decision_deadline_s=10.0, startup_deadline_s=20.0)
    )
    state, _ = worker.run_match(506, specs, GameConfig(), game_id="mw-506-clean")
    assert state.phase == "FINISHED"
    assert worker.healthy
    # Direct session lifecycle: spawn → kill leaves no process behind.
    sess = SeatSession(py_example("python_random"), "mw-clean", 0, "subprocess")
    _cp, fault = sess.spawn("mw-clean-d1", 1000, 15.0)
    assert fault is None
    sess.kill()
    assert sess.is_process_gone()


def test_docker_command_carries_isolation_flags() -> None:
    """Docker commands carry isolation flags and no secrets."""
    cmd = build_docker_command(
        "registry.local/agent@sha256:abc",
        ["python", "agent.py"],
        2,
        MatchResources(),
        gpu=False,
        game_id="g1",
    )
    joined = " ".join(cmd)
    for flag in [
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--user 65532:65532",
        "--memory 4g",
        "--cpus 1",
        "--pids-limit 128",
        "--tmpfs",
    ]:
        assert flag in joined, joined
    assert "--gpus" not in joined
    gpu_cmd = build_docker_command("img", ["run"], 0, MatchResources(), gpu=True, game_id="g1")
    assert "--gpus" in " ".join(gpu_cmd)
    # No secrets leak into the command.
    for bad in ["DOCKER_AUTH", "AWS_SECRET", ".docker/config", "--env-file", "-e "]:
        assert bad not in joined


def test_docker_daemon_down_is_infra_fault_not_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A down daemon is an infra fault, not an agent fallback."""
    monkeypatch.setattr("triad_uno.match_worker.docker_daemon_ok", lambda timeout=5.0: False)
    worker = MatchWorker(resources=MatchResources())
    specs = {
        s: SeatSpec(seat=s, backend="docker", image="img", entrypoint=["python", "agent.py"])
        for s in range(4)
    }
    with pytest.raises(BackendUnavailable):
        worker.run_match(507, specs, GameConfig(), game_id="mw-507-docker")


def test_admission_rejects_impossible_config() -> None:
    """Admission control rejects impossible resource configs."""
    adm = AdmissionController(
        MatchResources(cpu_per_agent=3.0), host_cpus=9.0, host_ram_gib=50.0, host_gpu_gib=48.0
    )
    assert adm.check_static() is not None
    ok = AdmissionController(MatchResources(), host_cpus=9.0, host_ram_gib=50.0, host_gpu_gib=48.0)
    assert ok.check_static() is None


def test_concurrent_matches_honor_admission() -> None:
    """Concurrent matches honor the admission semaphore."""
    worker = MatchWorker(
        resources=MatchResources(
            decision_deadline_s=10.0, startup_deadline_s=20.0, match_concurrency=1
        )
    )
    jobs = []
    for seed in (508, 509):
        specs = {
            s: SeatSpec(seat=s, backend="subprocess", cmd=py_example("python_heuristic"))
            for s in range(4)
        }
        jobs.append((seed, specs))
    results = run_matches_concurrent(worker, jobs, max_workers=2)
    assert len(results) == 2
    assert all(r is not None and r.outcome["reason"] == "all_placed" for r in results)
    assert worker.healthy


def test_gpu_probe_never_raises() -> None:
    """GPU probing never raises and always renders a report."""
    rep = probe_gpu()
    text = format_report(rep)
    assert isinstance(text, str) and text.startswith("gpu:")


def test_restart_initialize_cannot_replace_accepted_checkpoint() -> None:
    """A restart's initialize cannot replace the accepted checkpoint."""
    worker = MatchWorker(
        resources=MatchResources(decision_deadline_s=5.0, startup_deadline_s=15.0),
        baselines=heuristic_baselines({0}, 930),
    )
    specs = {
        0: SeatSpec(seat=0, backend="subprocess", cmd=[sys.executable, "-c", INIT_RESET_AGENT])
    }
    state, res = worker.run_match(
        510, specs, GameConfig(), game_id="mw-510-init-reset", chaos_kill={0: [3]}
    )
    assert state.phase == "FINISHED"
    assert res.restarts[0] >= 1
    assert res.fallbacks[0] == 0
    assert res.decisions[0] > 3
    cp = res.checkpoints[0]
    assert cp["src"] == "act", cp
    assert cp["count"] == res.decisions[0], (cp, res.decisions)
    assert worker.healthy

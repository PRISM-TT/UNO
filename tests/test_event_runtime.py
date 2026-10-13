"""Non-GPU regression tests: rules, quotas, leases, transport, and acceptance."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import pytest
from triad_uno import engine, protocol
from triad_uno.atomic import atomic_write_json, _replace_with_retry
from triad_uno.event import digest, load_accepted, validate_manifest
from triad_uno.event_match import run_match
from triad_uno.event_resources import ResourceLimits, ResourcePool
from triad_uno.event_runner import AgentProcess, CleanupError, InfrastructureError, run_commands
from triad_uno.event_scoring import outcome_record, scoreboard
from triad_uno.event_submissions import ImageSubmission, docker_run_command, inspect_image
from triad_uno.quota_scheduler import build_schedule, audit_schedule

IMAGE = "example/uno@sha256:" + "a" * 64
FIXTURE = Path(__file__).with_name("fixture_agent.py")


@pytest.mark.parametrize("hand", [1, 7, 10])
def test_configured_dealing(hand):
    players = 4
    config = engine.GameConfig(players=players, initial_hand_size=hand, max_turns=30)
    for seed in range(12):
        state = engine.new_game(config, seed)
        start = state.history[0]
        assert start["hand_sizes"] == [hand] * players
        assert start["draw_pile_size"] == 108 - players * hand - 1
        assert len(state.discard_pile) == 1
        assert state.discard_pile[0].kind != "wild_draw_four"
        cards = [c for h in state.hands for c in h] + state.draw_pile + state.discard_pile
        assert sorted(c.uid for c in cards) == list(range(108))
        while state.outcome is None:
            assert engine.step(state, engine.fallback_action(state)).ok
        ranked = outcome_record(state)
        assert sorted(s for group in ranked["ranking"] for s in group) == list(range(players))
        assert sum(ranked["points"].values()) == pytest.approx(sum(config.position_points))


@pytest.mark.parametrize("kwargs", [{"players": p} for p in (1, 2, 3, 5, 8, 10, 11, True, 4.0)] + [
    {"initial_hand_size": 0}, {"players": 4, "initial_hand_size": 26},
    {"max_turns": 0}, {"position_points": [5, 3]}, {"position_points": [5, 3, 2, float("nan")]},
    {"decks": 2}])
def test_invalid_config(kwargs):
    with pytest.raises((ValueError, TypeError)):
        engine.GameConfig(**kwargs)


def test_partial_tie_scoring_and_zero_leader():
    state = engine.new_game(seed=1)
    state.outcome = engine.Outcome([2], True, [0, 1, 3], "turn_limit_partial")
    outcome = outcome_record(state)
    assert outcome["ranking"] == [[2], [0, 1, 3]]
    assert outcome["points"] == {"2": 5., "0": 2., "1": 2., "3": 2.}
    rows = scoreboard([], ["a", "b"])
    assert [r["rank"] for r in rows] == [1, 2]
    assert all(r["relative_score"] == 0 for r in rows)


@pytest.mark.parametrize("teams,appearances,players", [(100, 5, 4), (12, 5, 4), (7, 8, 4), (10, 6, 4), (11, 4, 4)])
def test_quotas_and_deal_independence(teams, appearances, players):
    names = [f"team#{i}" for i in range(1, teams + 1)]
    games = build_schedule(names, appearances, 45, players)
    assert games == build_schedule(names, appearances, 45, players)
    other = build_schedule(names, appearances, 46, players)
    assert games != other
    report = audit_schedule(games, names, appearances, players)
    assert report["games"] == teams * appearances // players
    assert all(v == appearances for v in report["appearance_counts"].values())
    assert all(max(v) - min(v) <= 1 for v in report["seat_counts"].values())
    assert len({g.seed for g in games}) == len(games)
    assert all(len(g.seats) == len(set(g.seats)) for g in games)


def test_impossible_quotas():
    with pytest.raises(ValueError, match="divisible"):
        build_schedule(list("abcde"), 1, 0, 4)


@pytest.mark.parametrize("players", [2, 3, 5, 8, 10, True, 4.0])
def test_schedule_rejects_non_four_player_tables(players):
    with pytest.raises(ValueError, match="four players"):
        build_schedule([str(i) for i in range(12)], 20, 0, players)
    with pytest.raises(ValueError, match="four players"):
        audit_schedule([], [], 0, players)


def req(gpu=0):
    return ResourceLimits(cpu=1, ram_bytes=10, scratch_bytes=10, gpu_bytes=gpu)


def test_shared_resources_and_independent_release(tmp_path):
    args = dict(cpu=8, ram_bytes=80, scratch_bytes=80, gpu_devices={"0": 100},
                gpu_mode="shared", gpu_max_agents_per_device=8, gpu_memory_fraction=.8, lock_dir=tmp_path)
    a, b = ResourcePool(**args), ResourcePool(**args)
    try:
        first = a.acquire([req(10)] * 4)
        second = b.acquire([req(10)] * 4)
        assert first and second and a.acquire([req(1)]) is None
        a.release(first[0])
        with b._accounting():
            assert b.used == [4., 40, 40]
            assert b.gpu_used["0"] == {"bytes": 40, "agents": 4}
        b.release(second[0])
        with a._accounting():
            assert a.used == [0, 0, 0] and not a.leases
    finally:
        a.close(); b.close()


def test_gpu_backtracking_and_exclusive_default():
    # Best-fit greedily puts 6 in 7, then 5+2 in 8 and strands the last 2.
    # A feasible placement is 6+2 in 8 and 5+2 in 7.
    pool = ResourcePool(10, 100, 100, {"a": 7, "b": 8}, gpu_mode="shared", gpu_memory_fraction=1., gpu_max_agents_per_device=3)
    lease = pool.acquire([req(v) for v in (6, 5, 2, 2)])
    assert lease is not None
    assert set(lease[1]) == {"a", "b"}
    exclusive = ResourcePool(10, 100, 100, {"0": 100})
    with pytest.raises(ValueError, match="cannot fit"):
        exclusive.check_capacity([req(1), req(1)])


def test_cross_process_lease(tmp_path):
    pool = ResourcePool(1, 10, 10, lock_dir=tmp_path)
    token, _ = pool.acquire([req()])
    code = "from triad_uno.event_resources import *; import sys; p=ResourcePool(1,10,10,lock_dir=sys.argv[1]); assert p.acquire([ResourceLimits(cpu=1,ram_bytes=10,scratch_bytes=10)]) is None; p.close()"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=env, check=True, timeout=15)
    pool.release(token); pool.close()


def test_cleanup_failure_quarantines(tmp_path):
    pool = ResourcePool(4, 40, 40, lock_dir=tmp_path)
    items = {s: ImageSubmission(IMAGE, "image-id", req()) for s in range(4)}
    with patch("triad_uno.event_match.run_commands", side_effect=CleanupError("uncertain")):
        with pytest.raises(CleanupError):
            run_match(items, 0, engine.GameConfig(), pool)
    assert len(pool.leases) == 1
    assert pool.acquire([req()]) is None
    pool.close()
    reopened = ResourcePool(4, 40, 40, lock_dir=tmp_path)
    assert reopened.acquire([req()]) is None
    reopened.close()


def test_docker_contract_and_unique_names():
    commands = [docker_run_command(IMAGE, 0, req(10), True, "GPU-abc", execution_id="test") for _ in range(3)]
    assert len({c[c.index("--name") + 1] for c in commands}) == 3
    for command in commands:
        assert "--network=none" in command and "--read-only" in command and "--log-driver=none" in command
        assert "device=GPU-abc" in command and "UNO_GPU_MEMORY_BYTES=10" in command
        assert "--memory-swap" in command and "--pids-limit" in command
    labels = {"org.triad-uno." + k: v for k, v in {"protocol": "1.0", "runtime": "2", "sdk": "uno-sdk-2", "cpu": "1", "ram-bytes": "10", "scratch-bytes": "10", "pids": "64", "gpu": "false", "gpu-bytes": "0"}.items()}
    data = {"Size": 1000, "Os": "linux", "Architecture": "amd64", "RepoDigests": [IMAGE], "Id": "id", "Config": {"Entrypoint": ["python", "agent.py"], "User": "10000:10000", "Labels": labels}}
    with patch("triad_uno.event_submissions.subprocess.run", side_effect=lambda *a, **kw: subprocess.CompletedProcess([], 0, json.dumps([data]))), patch("triad_uno.limits.uncompressed_image_size", return_value=1000):
        assert inspect_image(IMAGE).image_id == "id"
        data["Config"]["User"] = "root"
        with pytest.raises(ValueError, match="USER"):
            inspect_image(IMAGE)


def test_runtime_sdk_lifecycle():
    commands = {s: [sys.executable, str(FIXTURE)] for s in range(4)}
    result = run_commands(commands, seed=3, config=engine.GameConfig(initial_hand_size=2, max_turns=20), trusted_development=True)
    assert not result.faults and not sum(result.fallbacks.values())
    assert result.state.outcome is not None


def test_restart_cap_and_fault_fallback():
    commands = {s: [sys.executable, "-c", "raise SystemExit(1)"] for s in range(4)}
    result = run_commands(commands, seed=3, config=engine.GameConfig(max_turns=20),
                          max_restarts=0, trusted_development=True)
    assert sum(result.fallbacks.values()) > 0
    assert len(result.faults) == 4


def test_infrastructure_launch_never_scores():
    with pytest.raises(InfrastructureError):
        run_commands({s: ["missing-executable-uno-test"] for s in range(4)}, config=engine.GameConfig(), trusted_development=True)


@pytest.mark.parametrize("script", ["print('x'*5000,flush=True)", "print('bad json',flush=True)", "print('x\\n'*1000,flush=True)"])
def test_protocol_floods(script):
    process = AgentProcess([sys.executable, "-c", script], stdout_limit=4000)
    try:
        with pytest.raises((ValueError, RuntimeError)):
            process.receive(3)
    finally:
        process.close()


def test_strict_json_and_checkpoints():
    assert protocol.parse_line('{"x":NaN}')[1]
    assert protocol.parse_line('{"x":1e999}')[1]
    assert protocol.parse_line('{"x":1,"x":2}')[1]
    assert not protocol.is_checkpoint_ok(float("inf"))
    assert not protocol.is_checkpoint_ok("x" * (protocol.MAX_CHECKPOINT + 1))
    assert protocol.validate_agent_response({"type":"action", "request_id":"old", "action_id":"a0"}, "action", "new", {"a0"}) == "request id mismatch"


def test_atomic_failure_keeps_old_record(tmp_path):
    path = tmp_path / "accepted.json"
    atomic_write_json(path, {"old": True})
    with patch("triad_uno.atomic.os.replace", side_effect=PermissionError("persistent")):
        with pytest.raises(PermissionError):
            atomic_write_json(path, {"new": True})
    assert json.loads(path.read_text()) == {"old": True}
    assert not list(tmp_path.glob("*.tmp-*"))


def test_windows_atomic_retry_is_selective(tmp_path):
    error = PermissionError("sharing")
    error.winerror = 32
    with patch("triad_uno.atomic._WINDOWS", True), patch("triad_uno.atomic.os.replace", side_effect=[error, None]) as replace, patch("triad_uno.atomic.time.sleep"):
        _replace_with_retry("a", "b")
        assert replace.call_count == 2
    with patch("triad_uno.atomic._WINDOWS", True), patch("triad_uno.atomic.os.replace", side_effect=OSError("disk full")) as replace:
        with pytest.raises(OSError):
            _replace_with_retry("a", "b")
        assert replace.call_count == 1


def test_resume_hashes_cover_faults_and_trace(tmp_path):
    plan = {"config": {}, "games": [{"index":0, "seats":["a", "b"], "seed":123}]}
    record = {"plan_id":digest(plan), "game":0, "seats":["a", "b"], "outcome":{}, "faults":[]}
    trace = {"config":{}, "seed":123, "outcome":{}}
    rp, tp = tmp_path / "results/000000.json", tmp_path / "traces/000000.json"
    atomic_write_json(rp, record); atomic_write_json(tp, trace)
    receipt = {"0":{"result":hashlib.sha256(rp.read_bytes()).hexdigest(), "trace":hashlib.sha256(tp.read_bytes()).hexdigest()}}
    atomic_write_json(tmp_path / "accepted.json", receipt)
    assert len(load_accepted(tmp_path, plan)[1]) == 1
    record["faults"] = ["altered"]
    atomic_write_json(rp, record)
    with pytest.raises(ValueError, match="altered"):
        load_accepted(tmp_path, plan)
    atomic_write_json(rp, {**record, "faults":[]})
    tp.unlink()
    with pytest.raises(ValueError, match="missing"):
        load_accepted(tmp_path, plan)


def test_concurrent_whole_table_accounting():
    from concurrent.futures import ThreadPoolExecutor
    pool = ResourcePool(8, 80, 80, {"0":80}, gpu_mode="shared", gpu_memory_fraction=1, gpu_max_agents_per_device=8)
    with ThreadPoolExecutor(max_workers=10) as executor:
        leases = list(executor.map(lambda _: pool.acquire([req(10)] * 4), range(10)))
    accepted = [lease for lease in leases if lease]
    assert len(accepted) == 2 and pool.used == [8.,80,80]
    for token, _ in accepted:
        pool.release(token)
    assert pool.used == [0,0,0]


def test_blocked_stdin_and_timeout_cleanup():
    process = AgentProcess([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with pytest.raises(TimeoutError):
            process.send({"data":"x" * 1000000}, .05)
    finally:
        process.close()
    assert process.proc.poll() is not None


def test_stderr_flood_is_bounded():
    process = AgentProcess([sys.executable, "-c", "import sys,time; sys.stderr.write('x'*100000);sys.stderr.flush();time.sleep(1)"])
    try:
        with patch.object(protocol, "MAX_STDERR_PER_GAME", 100):
            deadline = time.monotonic() + 2
            while process.failure is None and time.monotonic() < deadline:
                time.sleep(.01)
            assert len(process.stderr_data) <= 100
            assert process.stderr_truncated
            assert isinstance(process.failure, ValueError)
    finally:
        process.close()


def test_safety_telemetry_and_scope():
    from triad_uno import hardware
    with patch.object(hardware, "command", return_value="0, GPU-test, 6144, 10, 20, 79\n"):
        assert hardware.telemetry()[0]["temperature.gpu"] == 79
    for output in ("0, GPU-test, 6144, 10, 20, 80\n", "0, GPU-test, 6144, 10, N/A, 20\n", ""):
        with patch.object(hardware, "command", return_value=output), pytest.raises((RuntimeError, ValueError)):
            hardware.telemetry()
    calls = []
    def fake(argv, **kwargs):
        calls.append(argv)
        return "abc\n" if len(calls) == 1 else ""
    with patch.object(hardware, "command", side_effect=fake):
        hardware.emergency_cleanup("only-this-test")
    assert "label=org.triad-uno.verification=only-this-test" in calls[0]
    assert calls[1] == ["docker", "rm", "-f", "abc"]


def test_manifest_rejects_before_any_docker(tmp_path):
    from triad_uno.event import run_event
    manifest = {"game":{"players":4,"initial_hand_size":27}, "teams":[]}
    with patch("triad_uno.event.inspect_image") as inspect:
        with pytest.raises(ValueError, match="discard"):
            run_event(manifest, tmp_path)
        inspect.assert_not_called()


@pytest.mark.parametrize("players", [2, 3, 5, 8, 10])
def test_manifest_rejects_non_four_player_tables_before_docker(players, tmp_path):
    from triad_uno.event import run_event
    with patch("triad_uno.event.inspect_image") as inspect:
        with pytest.raises(ValueError, match="four players"):
            run_event({"game": {"players": players}, "teams": []}, tmp_path)
        inspect.assert_not_called()


def test_runtime_change_rejected_before_preflight(tmp_path):
    from triad_uno import event
    manifest = {"game":{"players":4,"max_turns":1},"appearances":1,
                "teams":[{"team":t,"image":IMAGE} for t in ("a","b","c","d")],
                "host":{"cpu":4,"ram_bytes":40,"scratch_bytes":40,"lock_dir":str(tmp_path / "host")}}
    output = tmp_path / "event"
    output.mkdir()
    plan = {"identity":{"changed":True}, "images":{}, "games":[]}
    atomic_write_json(output / "private-plan.json", plan)
    atomic_write_json(output / "plan-digest.json", {"sha256":digest(plan)})
    with patch.object(event.platform, "platform", return_value="test-platform"), patch.object(event, "inspect_image", return_value=ImageSubmission(IMAGE,"id",req())), patch.object(event.subprocess,"run",return_value=subprocess.CompletedProcess([],0,"{}")), patch.object(event,"preflight") as preflight:
        with pytest.raises(ValueError, match="resume rejected"):
            event.run_event(manifest, output)
        preflight.assert_not_called()


def test_accept_and_resume_without_reexecution(tmp_path):
    from triad_uno import event
    from triad_uno.event_runner import RunnerResult
    manifest = {"game":{"players":4,"max_turns":1}, "appearances":1,
                "teams":[{"team":t,"image":IMAGE} for t in ("a","b","c","d")],
                "host":{"cpu":4,"ram_bytes":40,"scratch_bytes":40,"lock_dir":str(tmp_path / "host")}}
    def fake_match(items, seed, config, *args, **kwargs):
        state = engine.new_game(config, seed)
        while state.outcome is None:
            engine.step(state, engine.fallback_action(state))
        return RunnerResult(state, dict.fromkeys(range(4), 0), [], {s:[] for s in range(4)}, [], {}, {})
    with patch.object(event.platform, "platform", return_value="test-platform"), patch.object(event,"inspect_image",return_value=ImageSubmission(IMAGE,"id",req())), patch.object(event.subprocess,"run",return_value=subprocess.CompletedProcess([],0,"{}")), patch.object(event,"preflight",return_value={"passed":True}), patch.object(event,"run_match",side_effect=fake_match) as match:
        output = tmp_path / "run"
        first = event.run_event(manifest, output)
        assert match.call_count == 1
        resumed = event.run_event(manifest, output)
        assert match.call_count == 1 and first == resumed
        assert all(row["games"] == 1 and row["relative_score"] == 100 for row in first)
        record_path = output / "results/000000.json"
        record = json.loads(record_path.read_text())
        record["fallbacks"]["a"] = 99
        atomic_write_json(record_path, record)
        with pytest.raises(ValueError, match="altered"):
            event.run_event(manifest, output)


def test_stats_tolerates_sequential_container_cleanup():
    from triad_uno import hardware
    failure = subprocess.CalledProcessError(1, ["docker", "stats"], stderr="No such container")
    with patch.object(hardware, "command", side_effect=["a b c d", failure, "b c d", failure, "c d", failure, "d", failure, ""]):
        assert hardware.container_stats("test-scope") == ([], [], True)


def test_stats_failure_for_live_container_is_fatal():
    from triad_uno import hardware
    failure = subprocess.CalledProcessError(1, ["docker", "stats"], stderr="daemon unavailable")
    with patch.object(hardware, "command", side_effect=["a", failure, "a"]):
        with pytest.raises(RuntimeError, match="daemon unavailable"):
            hardware.container_stats("test-scope")


def test_stats_missing_live_sample_is_fatal():
    from triad_uno import hardware
    with patch.object(hardware, "command", side_effect=["a", "", "a"]):
        with pytest.raises(RuntimeError, match="missing live"):
            hardware.container_stats("test-scope")


def test_watchdog_lost_supervisor_cleans_only_scope(tmp_path):
    from triad_uno import hardware
    from types import SimpleNamespace
    messages = []
    stop = SimpleNamespace(is_set=lambda: False)
    with patch.object(hardware.time, "monotonic", return_value=20), patch.object(hardware, "emergency_cleanup") as cleanup, patch.object(hardware, "telemetry") as gpu:
        hardware.watchdog("test-scope", tmp_path, stop, SimpleNamespace(value=0), SimpleNamespace(value=0), SimpleNamespace(put=messages.append))
        cleanup.assert_called_once_with("test-scope")
        gpu.assert_not_called()
        assert messages == ["supervisor heartbeat lost"]


def test_gpu_headroom_and_agent_caps():
    pool = ResourcePool(10,100,100,{"a":100},gpu_mode="shared",gpu_memory_fraction=.5,gpu_max_agents_per_device=2)
    with pytest.raises(ValueError):
        pool.check_capacity([req(30),req(30)])
    with pytest.raises(ValueError):
        pool.check_capacity([req(1)] * 3)
    token, _ = pool.acquire([req(25),req(25)])
    assert pool.acquire([req(1)]) is None
    pool.release(token)


def test_cancellation_reaps_child():
    from triad_uno.event_runner import Cancelled
    cancel = threading.Event()
    process = AgentProcess([sys.executable,"-c","import time; time.sleep(30)"],cancel=cancel)
    cancel.set()
    try:
        with pytest.raises(Cancelled):
            process.receive(30)
    finally:
        process.close()
    assert process.proc.poll() is not None


def test_hardware_capacity_checks_real_available_ram():
    from triad_uno import hardware
    info = {"OSType":"linux", "Architecture":"amd64", "MemoryLimit":True,
            "CpuCfsQuota":True,"PidsLimit":True,"NCPU":8,"MemTotal":1000}
    manifest = {"host":{"cpu":4,"ram_bytes":600,"gpu_devices":{}}}
    with patch.object(hardware,"command",return_value=json.dumps(info)), patch.object(hardware,"available_ram",return_value=500), patch.object(hardware,"telemetry") as gpu:
        with pytest.raises(ValueError,match="available RAM"):
            hardware.capacity(manifest)
        gpu.assert_not_called()

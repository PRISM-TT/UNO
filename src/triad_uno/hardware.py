"""Opt-in guarded verification. Never runs hardware work without --execute."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

from . import engine, protocol
from .atomic import atomic_write_json
from .event import run_event, validate_manifest
from .event_preflight import preflight
from .event_resources import ResourcePool
from .event_runner import AgentProcess, CleanupError
from .event_submissions import inspect_image, docker_run_command


def command(argv, timeout=4):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=True).stdout


def telemetry():
    fields = ["index", "uuid", "memory.total", "memory.used", "utilization.gpu", "temperature.gpu"]
    raw = command(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"])
    rows = []
    for values in csv.reader(io.StringIO(raw)):
        if len(values) != len(fields):
            raise RuntimeError("invalid GPU telemetry")
        row = dict(zip(fields, [v.strip() for v in values]))
        for key in fields[2:]:
            row[key] = float(row[key])
            if not math.isfinite(row[key]) or row[key] < 0:
                raise RuntimeError("unavailable GPU telemetry")
        if row["temperature.gpu"] >= 80:
            raise RuntimeError("80 C GPU cutoff reached")
        rows.append(row)
    if not rows:
        raise RuntimeError("GPU telemetry absent")
    return rows


def scoped_containers(scope):
    return command(["docker", "ps", "-aq", "--filter", "label=org.triad-uno.verification=" + scope]).split()


def emergency_cleanup(scope):
    ids = scoped_containers(scope)
    if ids:
        command(["docker", "rm", "-f", *ids], timeout=15)
    if scoped_containers(scope):
        raise CleanupError("verification containers remain; leases must stay quarantined")


def container_stats(scope):
    """Resample sequential exits within a bounded window; stable failures abort."""
    def running():
        return command(["docker", "ps", "-q", "--filter", "label=org.triad-uno.verification=" + scope]).split()
    ids = running()
    deadline = time.monotonic() + 6
    raced = False
    while ids:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Docker telemetry resampling deadline exceeded")
        try:
            raw = command(["docker", "stats", "--no-stream", "--format", "{{json .}}", *ids], timeout=min(4, remaining))
            stats = [json.loads(line) for line in raw.splitlines() if line.strip()]
            if len(stats) != len(ids):
                current = running()
                if set(current) == set(ids):
                    raise RuntimeError("Docker telemetry missing live containers")
                ids, raced = current, True
                continue
            return ids, stats, raced
        except subprocess.CalledProcessError as exc:
            current = running()
            if set(current) == set(ids):
                raise RuntimeError("Docker telemetry failed: " + (exc.stderr or "")[-2000:]) from exc
            ids, raced = current, True
    return [], [], raced


def watchdog(scope, output, stop, heartbeat, parent_heartbeat, error):
    """Independent safety process; also notices a dead/unresponsive supervisor."""
    output = Path(output)
    try:
        with (output / "telemetry.jsonl").open("a", encoding="utf-8") as stream:
            while not stop.is_set():
                if time.monotonic() - parent_heartbeat.value > 12:
                    raise RuntimeError("supervisor heartbeat lost")
                sample = {"time_ns": time.time_ns(), "gpu": telemetry()}
                ids, stats, raced = container_stats(scope)
                sample["containers"] = ids
                sample["stats"] = stats
                sample["stats_race"] = raced
                stream.write(json.dumps(sample) + "\n")
                stream.flush()
                heartbeat.value = time.monotonic()
                stop.wait(.5)
    except BaseException as exc:
        error.put(str(exc))
        try:
            emergency_cleanup(scope)
        except BaseException as cleanup:
            error.put("cleanup failed: " + str(cleanup))


def capacity(manifest):
    info = json.loads(command(["docker", "info", "--format", "{{json .}}"], timeout=10))
    if info.get("OSType") != "linux" or info.get("Architecture") not in ("x86_64", "amd64"):
        raise ValueError("requires Linux/amd64 Docker")
    for key in ("MemoryLimit", "CpuCfsQuota", "PidsLimit"):
        if not info.get(key):
            raise ValueError("Docker does not enforce " + key)
    host = manifest["host"]
    if host["cpu"] > info["NCPU"] or host["ram_bytes"] > .8 * info["MemTotal"]:
        raise ValueError("host reservation exceeds Docker capacity with 20% RAM headroom")
    available = available_ram()
    if host["ram_bytes"] > available * .9:
        raise ValueError("host reservation exceeds currently available RAM with 10% headroom")
    gpus = telemetry()
    devices = {row[k]: row for row in gpus for k in ("index", "uuid")}
    for device, budget in host.get("gpu_devices", {}).items():
        if device not in devices or budget > devices[device]["memory.total"] * 1024**2:
            raise ValueError("configured GPU capacity exceeds measured device")
        if devices[device]["memory.used"] > devices[device]["memory.total"] * .15:
            raise ValueError("GPU baseline usage exceeds conservative 15% headroom")
    return {"docker_cpus":info["NCPU"], "docker_ram_bytes":info["MemTotal"],
            "host_available_ram_bytes":available, "gpu":gpus}


def available_ram():
    if os.name == "nt":
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        *[(name, ctypes.c_ulonglong) for name in
                          ("total", "available", "page_total", "page_available", "virtual_total", "virtual_available", "extended")]]
        memory = Memory()
        memory.length = ctypes.sizeof(memory)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise RuntimeError("host RAM telemetry unavailable")
        return memory.available
    values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(values["MemAvailable"].split()[0]) * 1024


def overlap(intervals):
    events = sorted([(start, 1) for start, end in intervals] + [(end, -1) for start, end in intervals])
    active = peak = 0
    for _, change in events:
        active += change
        peak = max(peak, active)
    return peak


def probe(manifest, output, scope, cancel, agents=4, iterations=30):
    config, _, policy, _, _ = validate_manifest(manifest)
    item = inspect_image(manifest["teams"][0]["image"], policy, approved_bases=manifest.get("approved_bases", []))
    if not item.limits.gpu_bytes:
        raise ValueError("concurrent CUDA probe requires the CUDA ML fixture")
    pool = ResourcePool(**manifest["host"])
    processes, checkpoints, intervals = [], [], []
    lease = None
    cleaned = True
    try:
        pool.check_capacity([item.limits] * agents)
        lease = pool.acquire([item.limits] * agents)
        if lease is None:
            raise RuntimeError("probe capacity busy")
        _, devices = lease
        for index in range(agents):
            process = AgentProcess(docker_run_command(item.image, index, item.limits, True, devices[index], scope), cancel=cancel)
            processes.append(process)
            request = protocol.build_initialize(scope, 0, f"{scope}-{index}-init", config.max_turns, config=config.to_dict())
            reply = process.request(request, item.limits.startup_seconds)
            if protocol.validate_agent_response(reply, "ready", request["request_id"]):
                raise ValueError("probe initialization rejected")
            state = reply.get("agent_state") or {}
            if state.get("cuda_self_test") is not True or state.get("device") != "cuda:0":
                raise ValueError("fixture failed to prove CUDA self-test")
            checkpoints.append(state)
        # Every context remains live while all agents receive concurrent act requests.
        barrier = threading.Barrier(agents)
        obs_state = engine.new_game(config, 17)
        obs_state.current_seat = 0
        obs = engine.observe(obs_state, 0)
        legal = {a["action_id"] for a in obs["legal_actions"]}
        def inference(index):
            barrier.wait(timeout=10)
            local = []
            for iteration in range(iterations):
                request = protocol.build_act(scope, f"{scope}-{index}-{iteration}", obs, checkpoints[index])
                start = time.time_ns()
                reply = processes[index].request(request, item.limits.decision_seconds)
                end = time.time_ns()
                if protocol.validate_agent_response(reply, "action", request["request_id"], legal):
                    raise ValueError("invalid probe action")
                checkpoints[index] = reply["agent_state"]
                local.append((start, end))
            return local
        with ThreadPoolExecutor(max_workers=agents) as executor:
            for local in executor.map(inference, range(agents)):
                intervals.extend(local)
        report = {"live_cuda_contexts":agents, "peak_overlapping_requests":overlap(intervals),
                  "intervals_ns":intervals, "states":checkpoints,
                  "note":"Concurrent contexts/requests are evidence of access, not simultaneous GPU kernel execution."}
        if report["peak_overlapping_requests"] < 2 or any(s.get("inferences", 0) < iterations for s in checkpoints):
            raise ValueError("concurrent CUDA inference requests were not verified")
        atomic_write_json(output / "probe.json", report)
    finally:
        errors = []
        for process in processes:
            try:
                process.close()
            except BaseException as exc:
                cleaned = False
                errors.append(str(exc))
        atomic_write_json(output / "agent-diagnostics.json", [
            {"exit_code": process.proc.poll(), "stderr": bytes(process.stderr_data).decode("utf-8", errors="replace"),
             "stderr_truncated": process.stderr_truncated} for process in processes
        ])
        if lease and cleaned:
            pool.release(lease[0])
        pool.close()
        if errors:
            raise CleanupError("; ".join(errors))


def child(manifest, output, scope, mode, agents, cancel):
    if mode == "probe":
        probe(manifest, output, scope, cancel, agents)
    elif mode == "preflight":
        config, _, policy, _, _ = validate_manifest(manifest)
        pool = ResourcePool(**manifest["host"])
        try:
            for entry in manifest["teams"]:
                preflight(inspect_image(entry["image"], policy, approved_bases=manifest.get("approved_bases", [])), config, pool, execution_id=scope)
        finally:
            pool.close()
    else:
        run_event(manifest, output / "round", cancel, execution_id=scope)


def verify(manifest, output, mode, agents, max_seconds=1800):
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "capacity.json", capacity(manifest))
    scope = uuid.uuid4().hex
    atomic_write_json(output / "scope.json", {"scope":scope, "mode":mode})
    ctx = mp.get_context("spawn")
    stop, cancel = ctx.Event(), ctx.Event()
    heartbeat, parent_heartbeat = ctx.Value("d", time.monotonic()), ctx.Value("d", time.monotonic())
    error = ctx.Queue()
    safety = ctx.Process(target=watchdog, args=(scope, output, stop, heartbeat, parent_heartbeat, error))
    worker = ctx.Process(target=child, args=(manifest, output, scope, mode, agents, cancel))
    safety.start()
    started = time.monotonic()
    launched = False
    failure = None
    try:
        while True:
            parent_heartbeat.value = time.monotonic()
            if not safety.is_alive() or time.monotonic() - heartbeat.value > 12:
                raise RuntimeError("safety watchdog failed or heartbeat expired")
            if not error.empty():
                raise RuntimeError(error.get())
            if not launched and heartbeat.value > started:
                worker.start()
                launched = True
            if launched and not worker.is_alive():
                if worker.exitcode:
                    raise RuntimeError("verification workload failed (including possible CUDA/driver error)")
                break
            if time.monotonic() - started > max_seconds:
                raise RuntimeError("verification duration limit reached")
            time.sleep(.1)
    except BaseException as exc:
        failure = str(exc)
        raise
    finally:
        cancel.set()
        if launched:
            # Continue the supervisor heartbeat during cooperative cleanup.
            deadline = time.monotonic() + 8
            while worker.is_alive() and time.monotonic() < deadline:
                parent_heartbeat.value = time.monotonic()
                worker.join(.1)
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
        try:
            emergency_cleanup(scope)
        finally:
            stop.set()
            safety.join(12)
            if safety.is_alive():
                safety.terminate(); safety.join(5)
        report = {"success":failure is None, "failure":failure, "duration_seconds":time.monotonic() - started,
                  "cleanup_confirmed":not scoped_containers(scope)}
        if mode == "event" and failure is None:
            records = [json.loads(p.read_text()) for p in (output / "round/results").glob("*.json")]
            report["peak_overlapping_scored_games"] = overlap([(r["diagnostics"]["execution_start_ns"], r["diagnostics"]["execution_end_ns"]) for r in records])
            report["faults"] = sum(len(r["faults"]) for r in records)
            report["fallbacks"] = sum(sum(r["fallbacks"].values()) for r in records)
            report["scored_games"] = len(records)
        atomic_write_json(output / "verification.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("probe", "event", "preflight"), required=True)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    validate_manifest(manifest)
    if not args.execute:
        parser.error("hardware verification requires explicit --execute after operator approval")
    if not 2 <= args.agents <= 16:
        parser.error("probe agents must be 2..16")
    verify(manifest, args.output, args.mode, args.agents)


if __name__ == "__main__":
    main()

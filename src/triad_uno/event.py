"""Official image-only UNO event runtime. Private artifacts must not be published."""
import argparse
from collections import deque
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import secrets
import signal
import subprocess
import threading
import uuid

from . import engine
from .atomic import atomic_write_json
from .event_match import run_match
from .event_preflight import preflight
from .event_runner import CleanupError, PersistentAgentPool
from .event_resources import HostAdmission, ResourceLimits, ResourcePool
from .event_scoring import outcome_record, scoreboard
from .event_submissions import inspect_image, validate_image_reference
from .file_locks import fcntl
from .quota_scheduler import build_schedule, audit_schedule, ScheduledGame


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def runtime_fingerprint():
    root = Path(__file__).parent
    return {"source": digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(root.rglob("*")) if p.suffix in (".py", ".json")}),
            "python": platform.python_version(), "platform": platform.platform()}


def validate_manifest(manifest):
    config = engine.GameConfig(**manifest.get("game", {}))
    entries = manifest["teams"]
    teams = [e["team"] for e in entries]
    appearances = manifest.get("appearances", 100)
    # The scheduler is resource-agnostic, including for all-GPU tables.
    schedule = build_schedule(teams, appearances, manifest.get("seed", 0), config.players)
    if not math.isfinite(appearances * config.position_points[0]):
        raise ValueError("maximum per-team tournament points must be finite")
    for entry in entries:
        validate_image_reference(entry["image"])
    approved_bases = manifest.get("approved_bases", [])
    if not isinstance(approved_bases, list):
        raise ValueError("approved_bases must be a list of immutable image digests")
    for base in approved_bases:
        validate_image_reference(base)
    if type(manifest.get("reuse_containers", True)) is not bool:
        raise ValueError("reuse_containers must be a boolean")
    workers = manifest.get("workers", 1)
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("workers must be an integer from 1 to 64")
    policy = ResourceLimits(**manifest.get("agent_policy", {}))
    runtime = {"timeout": policy.decision_seconds, "init_timeout": policy.startup_seconds,
               "max_restarts": 2, "match_timeout": 600., "stdout_limit": 64 * 1024**2,
               "allocation_timeout": 600.}
    provided = manifest.get("runtime", {})
    if set(provided) - set(runtime):
        raise ValueError("unknown runtime configuration")
    runtime.update(provided)
    for key in ("timeout", "init_timeout", "match_timeout", "allocation_timeout"):
        if type(runtime[key]) not in (int, float) or not math.isfinite(runtime[key]) or runtime[key] <= 0:
            raise ValueError("invalid runtime deadline: " + key)
    for key, minimum in (("max_restarts", 0), ("stdout_limit", 1)):
        if type(runtime[key]) is not int or runtime[key] < minimum:
            raise ValueError("invalid runtime budget: " + key)
    host = dict(manifest["host"])
    if not host.get("lock_dir"):
        raise ValueError("official events require a common persistent host.lock_dir")
    if not Path(host["lock_dir"]).is_absolute():
        raise ValueError("host.lock_dir must be an absolute path shared by all organizer processes")
    # Check host shape without creating files or reserving anything.
    host.pop("lock_dir")
    ResourcePool(**host).close()
    return config, teams, policy, runtime, audit_schedule(schedule, teams, appearances, config.players)


def load_accepted(output, plan):
    """Verify every byte of accepted records, not only points, before any launch."""
    receipt_path = output / "accepted.json"
    if not receipt_path.exists():
        raise ValueError("accepted-result ledger missing")
    receipts = json.loads(receipt_path.read_text())
    expected_files = {f"{int(index):06}.json" for index in receipts}
    existing_files = {p.name for p in (output / "results").glob("*.json")}
    if expected_files != existing_files:
        raise ValueError("accepted ledger and result files disagree; inspect orphaned or missing artifacts")
    results = []
    plan_id = digest(plan)
    for index, receipt in receipts.items():
        if not index.isdigit() or int(index) >= len(plan["games"]):
            raise ValueError("accepted game outside frozen schedule")
        scheduled = plan["games"][int(index)]
        record_path = output / "results" / f"{int(index):06}.json"
        trace_path = output / "traces" / f"{int(index):06}.json"
        for path, expected in ((record_path, receipt["result"]), (trace_path, receipt["trace"])):
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("accepted result or trace missing or altered: " + path.name)
        record = json.loads(record_path.read_text())
        trace = json.loads(trace_path.read_text())
        if (record["plan_id"] != plan_id or record["seats"] != scheduled["seats"]
                or record["game"] != int(index) or trace["seed"] != scheduled["seed"]
                or trace["config"] != plan["config"] or record["outcome"] != trace["outcome"]):
            raise ValueError("accepted artifacts differ from frozen plan")
        results.append(record)
    return receipts, results


def _dispatch(manifest, output, cancel, execution_id=None):
    config, teams, policy, runtime, _ = validate_manifest(manifest)
    identity = {"manifest": digest(manifest), "runtime": runtime_fingerprint()}
    approved_bases = manifest.get("approved_bases", [])
    inspected = {image: inspect_image(image, policy, approved_bases=approved_bases)
                 for image in dict.fromkeys(e["image"] for e in manifest["teams"])}
    submissions = {e["team"]: inspected[e["image"]] for e in manifest["teams"]}
    images = {team: asdict(item) for team, item in submissions.items()}
    docker = subprocess.run(["docker", "version", "--format", "{{json .Server}}"], capture_output=True,
                            text=True, timeout=15, check=True)
    identity["docker"] = json.loads(docker.stdout)
    path = output / "private-plan.json"
    if path.exists():
        plan = json.loads(path.read_text())
        anchor = json.loads((output / "plan-digest.json").read_text())
        if digest(plan) != anchor["sha256"] or plan["identity"] != identity or plan["images"] != images:
            raise ValueError("resume rejected: configuration, images, runtime or frozen plan changed")
    else:
        if (output / "accepted.json").exists():
            raise ValueError("accepted results exist without a frozen plan")
        seed = manifest.get("seed", secrets.randbits(256))
        schedule = build_schedule(teams, manifest.get("appearances", 100), seed, config.players)
        plan = {"identity": identity, "event_id": uuid.uuid4().hex, "private_seed": seed,
                "manifest": manifest, "config": config.to_dict(), "images": images,
                "games": [asdict(game) for game in schedule],
                "audit": audit_schedule(schedule, teams, manifest.get("appearances", 100), config.players)}
        # Normalize tuples before hashing/comparison.
        plan = json.loads(json.dumps(plan))
        atomic_write_json(output / "accepted.json", {})
        atomic_write_json(path, plan)
        atomic_write_json(output / "plan-digest.json", {"sha256": digest(plan)})
    # Audit the persisted schedule, rather than silently generating another one.
    audit_schedule([ScheduledGame(**g) for g in plan["games"]], teams, manifest.get("appearances", 100), config.players)
    receipts, results = load_accepted(output, plan)
    pending = [g for g in plan["games"] if str(g["index"]) not in receipts]
    if not pending:
        return scoreboard(results, teams)
    pool = ResourcePool(**manifest["host"])
    admission = None
    try:
        # Reject impossible tables before preflight launches even one container.
        for game in plan["games"]:
            pool.check_capacity([submissions[t].limits for t in game["seats"]])
        admission = HostAdmission(manifest.get("workers", 1), Path(manifest["host"]["lock_dir"]) / "admission")
        reports = {}
        for team, item in submissions.items():
            if cancel.is_set():
                raise RuntimeError("event cancelled before admission")
            # Identical digest copies share the same admission report.
            if item.image not in reports:
                reports[item.image] = preflight(item, config, pool, admission, execution_id)
        atomic_write_json(output / "private-preflight.json", reports)

        sessions = threading.local()
        tables = []
        tables_lock = threading.Lock()

        def reclaim_idle():
            with tables_lock:
                snapshot = list(tables)
            for table in snapshot:
                if table.lock.acquire(blocking=False):
                    try:
                        table.close()
                    finally:
                        table.lock.release()

        def execute(game):
            try:
                options = dict(runtime)
                if manifest.get("reuse_containers", True):
                    if not hasattr(sessions, "table"):
                        sessions.table = PersistentAgentPool()
                        with tables_lock:
                            tables.append(sessions.table)
                    options.update(persistent_pool=sessions.table, reclaim_idle=reclaim_idle)
                else:
                    sessions.table = None
                with sessions.table.lock if sessions.table is not None else nullcontext():
                    return run_match({s: submissions[t] for s, t in enumerate(game["seats"])}, game["seed"], config,
                                     pool, admission, cancel, plan["event_id"] + "-g" + str(game["index"]),
                                     execution_id=execution_id, **options)
            except BaseException:
                cancel.set()
                raise

        workers = manifest.get("workers", 1)
        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="uno-event") as executor:
                queue = deque()
                source = iter(pending)
                def enqueue():
                    game = next(source, None)
                    if game is not None:
                        queue.append((game, executor.submit(execute, game)))
                try:
                    for _ in range(workers):
                        enqueue()
                    while queue:
                        game, future = queue.popleft()
                        result = future.result()
                        outcome = outcome_record(result.state)
                        trace = {"seed": game["seed"], "config": config.to_dict(), "outcome": outcome,
                                 "actions": result.trace, "history": result.state.history,
                                 "final_hands": [[asdict(c) for c in hand] for hand in result.state.hands],
                                 "checkpoints": result.checkpoints}
                        record = {"game": game["index"], "seats": game["seats"], "plan_id": digest(plan),
                                  "outcome": outcome, "points": {t: outcome["points"][str(s)] for s, t in enumerate(game["seats"])},
                                  "winner": game["seats"][result.state.outcome.placements[0]] if result.state.outcome.placements else None,
                                  "fallbacks": {t: result.fallbacks[s] for s, t in enumerate(game["seats"])},
                                  "faults": result.faults, "latencies": result.latencies, "diagnostics": result.diagnostics,
                                  "turns": result.state.turn_count, "image_ids": {t: submissions[t].image_id for t in game["seats"]}}
                        trace_path = output / "traces" / f"{game['index']:06}.json"
                        record_path = output / "results" / f"{game['index']:06}.json"
                        atomic_write_json(trace_path, trace)
                        atomic_write_json(record_path, record)
                        receipts[str(game["index"])] = {"result": hashlib.sha256(record_path.read_bytes()).hexdigest(),
                                                       "trace": hashlib.sha256(trace_path.read_bytes()).hexdigest()}
                        atomic_write_json(output / "accepted.json", receipts)
                        results.append(record)
                        atomic_write_json(output / "standings.json", scoreboard(results, teams))
                        enqueue()
                finally:
                    cancel.set()
                    for _, future in queue:
                        future.cancel()
        finally:
            errors = []
            for table in tables:
                try:
                    table.close()
                except BaseException as exc:
                    errors.append(str(exc))
            if errors:
                raise CleanupError("; ".join(errors))

    finally:
        if admission:
            admission.close()
        pool.close()
    return scoreboard(results, teams)


def run_event(manifest, output, cancel=None, execution_id=None):
    validate_manifest(manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Stable OS lock: released on crash; never unlink a held lock inode.
    with (output / ".event.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("event output directory already in use") from exc
        rows = _dispatch(manifest, output, cancel or threading.Event(), execution_id)
        atomic_write_json(output / "standings.json", rows)
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true", help="schedule/config validation; no containers")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.validate_only:
        print(json.dumps(validate_manifest(manifest)[-1], indent=2))
        return
    if args.output is None:
        parser.error("--output is required")
    cancel = threading.Event()
    def interrupt(*_):
        cancel.set()
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    print(json.dumps(run_event(manifest, args.output, cancel), indent=2))


if __name__ == "__main__":
    main()

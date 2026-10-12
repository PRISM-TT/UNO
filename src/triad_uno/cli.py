"""Local CLI: play, validate-agent, match, server, worker, and eval tools."""

from __future__ import annotations

import argparse
import os
import shlex
import statistics
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import uvicorn

from . import evaluation as eval_mod
from . import protocol
from . import store as store_mod
from .baselines import HeuristicAgent, RandomAgent
from .concurrency import bounded_map
from .engine import GameConfig, observe
from .gpu import format_report, probe_gpu
from .local_runner import run_protocol_game
from .match_worker import MatchWorkerPool, SeatSpec
from .resources import AdmissionController, MatchResources
from .scheduler import audit_schedule, generate_schedule
from .server import create_app
from .simulator import run_game
from .worker import main as worker_main

if TYPE_CHECKING:
    from .agent_session import BaselineAgent
    from .engine import GameState
    from .match_worker import MatchResult

MAX_SEAT = 3


def _make_baselines(kind: str, seed: int) -> list[BaselineAgent]:
    if kind == "random":
        return [RandomAgent(seed + i) for i in range(4)]
    if kind == "heuristic":
        return [HeuristicAgent(seed + i) for i in range(4)]
    return [RandomAgent(seed + i) if i % 2 == 0 else HeuristicAgent(seed + i) for i in range(4)]


def _parse_seats(raw: str) -> list[int] | None:
    seats = sorted({int(s) for s in raw.split(",") if s.strip() != ""})
    if any(s < 0 or s > MAX_SEAT for s in seats):
        print("error: --seats must be within 0..3", file=sys.stderr)
        return None
    return seats


def cmd_play(args: argparse.Namespace) -> int:
    """Play in-process baseline games and print per-seat win counts."""
    wins = [0, 0, 0, 0]
    draws = 0

    def one(g: int) -> tuple[int, GameState]:
        seed = args.seed + g
        agents = _make_baselines(args.baselines, seed * 4)
        final, _, _ = run_game(seed, agents, GameConfig(max_turns=args.max_turns))
        return seed, final

    for seed, final in bounded_map(one, range(args.games), args.concurrency):
        if final.outcome and not final.outcome.is_draw:
            wins[final.outcome.placements[0]] += 1
        else:
            draws += 1
        print(f"game seed={seed}: outcome={final.outcome} turns={final.turn_count}")
    print(f"first-place wins by seat over {args.games} games: {wins} draws={draws}")
    return 0


def _validation_reasons(
    phase: str,
    shape_err: str | None,
    unexpected: list[dict[str, object]],
    unexpected_rs: int,
    fb: int,
) -> list[str]:
    reasons = []
    if phase != "FINISHED":
        reasons.append("unfinished game")
    if shape_err is not None:
        reasons.append("bad observation shape")
    if unexpected:
        reasons.append(f"{len(unexpected)} unexpected fault(s)")
    if unexpected_rs:
        reasons.append(f"{unexpected_rs} unexpected restart(s)")
    if fb:
        reasons.append(f"{fb} fallback(s)")
    return reasons


def _validate_one_game(
    args: argparse.Namespace,
    seats: list[int],
    cmd: list[str],
    g: int,
) -> tuple[bool, list[float]]:
    seed = args.seed + g * 100
    game_id = f"validate-{seed}"
    baselines = {
        i: _make_baselines(args.baselines, seed * 4 + 999)[i] for i in range(4) if i not in seats
    }
    chaos = {seats[0]: [3]} if args.restart_test and g == 0 else None
    try:
        final, info = run_protocol_game(
            seed,
            dict.fromkeys(seats, cmd),
            baselines,
            GameConfig(max_turns=args.max_turns),
            timeout=args.timeout,
            game_id=game_id,
            chaos_kill=chaos,
        )
    except Exception as exc:
        print(f"  game {game_id}: RUNNER ERROR {exc}")
        return False, []
    fb = sum(info["fallbacks"].values())
    rs = sum(info["restarts"].values())
    lats = [lat for v in info["latencies"].values() for lat in v]
    mean_ms = (statistics.fmean(lats) * 1000) if lats else 0.0
    max_ms = (max(lats) * 1000) if lats else 0.0
    shape_err = protocol.check_observation_shape(observe(final, seats[0]))
    # Injected chaos kills (restart-test) are expected organizer faults:
    # they must survive as restarts with the accepted checkpoint and never
    # look like agent faults. Everything else is a validation failure.
    injected = [f for f in info["faults"] if f.get("stage") == "chaos-kill"]
    unexpected = [f for f in info["faults"] if f.get("stage") != "chaos-kill"]
    unexpected_rs = rs - min(rs, len(injected))
    reasons = _validation_reasons(final.phase, shape_err, unexpected, unexpected_rs, fb)
    status = "OK" if not reasons else "FAIL"
    print(
        f"  game {game_id}: {status} outcome={info['outcome']} turns={info['turns']} "
        f"fallbacks={fb} restarts={rs} (injected={len(injected)}) "
        f"latency_mean={mean_ms:.1f}ms max={max_ms:.1f}ms"
    )
    if reasons:
        print(f"    reasons: {'; '.join(reasons)}")
    for f in unexpected[:5]:
        print(f"    fault seat={f['seat']} stage={f['stage']}: {f['error']}")
    return not reasons, lats


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate an agent subprocess over the protocol and report faults."""
    try:
        cmd = shlex.split(args.cmd)
    except ValueError as exc:
        print(f"error: cannot parse --cmd: {exc}", file=sys.stderr)
        return 2
    if not cmd:
        print("error: --cmd is empty", file=sys.stderr)
        return 2
    seats = _parse_seats(args.seats)
    if seats is None:
        return 2
    failures = 0
    all_lat: list[float] = []
    print(
        f"validating {args.cmd!r} on seats={seats} games={args.games} "
        f"timeout={args.timeout}s baselines={args.baselines}"
    )
    for g in range(args.games):
        ok, lats = _validate_one_game(args, seats, cmd, g)
        all_lat.extend(lats)
        if not ok:
            failures += 1
    if all_lat:
        print(
            f"overall latency p50~{statistics.median(all_lat) * 1000:.1f}ms "
            f"over {len(all_lat)} decisions"
        )
    if failures:
        print(f"VALIDATION FAILED ({failures} failing games)")
        return 1
    print("VALIDATION PASSED")
    return 0


def cmd_gpu_report(_args: argparse.Namespace) -> int:
    """Probe GPU occupancy and print a formatted report."""
    print(format_report(probe_gpu()))
    return 0


def _match_one(  # noqa: PLR0913, PLR0917 - bound CLI settings and lane pool
    args: argparse.Namespace,
    cmd: list[str],
    seats: list[int],
    admission: AdmissionController,
    warm: MatchWorkerPool,
    g: int,
) -> tuple[int, MatchResult | None, str | None]:
    """Run one isolated CLI match and return an error without stopping other jobs."""
    seed = args.seed + g * 100
    specs = {s: SeatSpec(seat=s, backend="subprocess", cmd=cmd) for s in seats}
    agents = _make_baselines(args.baselines, seed * 4 + 999)
    baselines = {i: agents[i] for i in range(4) if i not in seats}
    worker = warm.get(admission.resources, admission, baselines)
    try:
        _, res = worker.run_match(
            seed, specs, GameConfig(max_turns=args.max_turns), game_id=f"match-{seed}"
        )
    except Exception as exc:
        return seed, None, str(exc)
    else:
        error = None if worker.healthy else admission.unhealthy_reason
        return seed, res, error


def cmd_match(args: argparse.Namespace) -> int:
    """Run four-agent matches through the admission-controlled worker."""
    try:
        cmd = shlex.split(args.cmd)
    except ValueError as exc:
        print(f"error: cannot parse --cmd: {exc}", file=sys.stderr)
        return 2
    if not cmd:
        print("error: --cmd is empty", file=sys.stderr)
        return 2
    seats = _parse_seats(args.seats)
    if seats is None:
        return 2
    resources = MatchResources(decision_deadline_s=args.timeout, match_concurrency=args.concurrency)
    admission = AdmissionController(
        resources,
        host_cpus=args.host_cpus,
        host_ram_gib=args.host_ram_gib,
        host_gpu_gib=args.host_gpu_gib,
    )
    error = admission.check_static(gpu=False)
    if error:
        raise ValueError(error)
    failures = 0

    warm = MatchWorkerPool()
    try:
        for seed, res, error in bounded_map(
            partial(_match_one, args, cmd, seats, admission, warm),
            range(args.games),
            args.concurrency,
        ):
            if res is None:
                print(f"  game match-{seed}: WORKER ERROR {error}")
                failures += 1
                continue
            fb = sum(res.fallbacks.values())
            print(
                f"  game match-{seed}: OK outcome={res.outcome} turns={res.turns} "
                f"fallbacks={fb} restarts={sum(res.restarts.values())} "
                f"backends={res.backend}"
            )
            for f in res.faults[:5]:
                print(f"    fault seat={f['seat']} stage={f['stage']}: {f['error']}")
            if error:
                print(f"  worker unhealthy: {error}")
                failures += 1
    finally:
        warm.close()
    if failures:
        print(f"MATCH FAILED ({failures} failing games)")
        return 1
    print("MATCH COMPLETE")
    return 0


def cmd_schedule(args: argparse.Namespace) -> int:
    """Generate and audit an evaluation schedule."""
    teams = sorted({t.strip() for t in args.teams.split(",") if t.strip()})
    games = generate_schedule(teams, args.appearances, args.seed, eval_id=args.eval_id)
    audit = audit_schedule(games, teams, args.appearances)
    print(
        f"games={audit['games']} blocks={audit['blocks']} "
        f"pair_min={audit['min_pair']} pair_max={audit['max_pair']}"
    )
    return 0


def cmd_standings(args: argparse.Namespace) -> int:
    """Compute and print standings for an evaluation."""
    conn = store_mod.connect(args.db)
    for row in eval_mod.compute_standings(conn, args.eval_id):
        print(
            f"{row['rank']:>3} {row['team']:<20} {row['score']:.3f} "
            f"games={row['games']} se={row['se']:.3f}"
        )
    return 0


def cmd_server(args: argparse.Namespace) -> int:
    """Run the submission/results portal server."""
    os.environ["TRIAD_UNO_DB"] = args.db
    os.environ["TRIAD_UNO_ARTIFACTS"] = args.artifacts
    create_app(args.db, Path(args.artifacts))
    uvicorn.run("triad_uno.server:app", host=args.host, port=args.port)
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    """Run the queue worker for practice and evaluation games."""
    return worker_main(
        args.db,
        args.artifacts,
        args.worker_id,
        args.eval_id,
        max_games=args.max_games,
        concurrency=args.concurrency,
        host_cpus=args.host_cpus,
        host_ram_gib=args.host_ram_gib,
        host_gpu_gib=args.host_gpu_gib,
    )


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        msg = "must be positive"
        raise argparse.ArgumentTypeError(msg)
    return value


def _add_host_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host-cpus", type=float, default=9.0)
    parser.add_argument("--host-ram-gib", type=float, default=50.0)
    parser.add_argument("--host-gpu-gib", type=float, default=48.0)


def _add_game_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("play", help="in-process baseline games")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--games", type=int, default=5)
    p.add_argument("--baselines", choices=["heuristic", "random", "mix"], default="heuristic")
    p.add_argument("--max-turns", type=int, default=1000)
    p.add_argument("--concurrency", type=_positive_int, default=1)
    p.set_defaults(func=cmd_play)

    v = sub.add_parser("validate-agent", help="validate an agent subprocess over the protocol")
    v.add_argument(
        "--cmd",
        required=True,
        help='agent command, e.g. "uv run python /path/to/agent.py"',
    )
    v.add_argument("--games", type=int, default=3)
    v.add_argument(
        "--seats", default="0", help="comma-separated seats for the subprocess, e.g. 0 or 0,2"
    )
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--timeout", type=float, default=5.0)
    v.add_argument("--baselines", choices=["heuristic", "random", "mix"], default="heuristic")
    v.add_argument("--max-turns", type=int, default=1000)
    v.add_argument(
        "--restart-test",
        action="store_true",
        help="inject a mid-game kill in game 1 to exercise checkpoint restart",
    )
    v.set_defaults(func=cmd_validate)

    m = sub.add_parser("match", help="four-agent match via the Phase 3 worker")
    m.add_argument(
        "--cmd",
        required=True,
        help='agent command run on every --seats seat, e.g. "uv run python /path/to/agent.py"',
    )
    m.add_argument("--games", type=int, default=1)
    m.add_argument(
        "--seats",
        default="0,1,2,3",
        help="comma-separated seats for the subprocess (default all four)",
    )
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--timeout", type=float, default=5.0)
    m.add_argument("--baselines", choices=["heuristic", "random", "mix"], default="heuristic")
    m.add_argument("--max-turns", type=int, default=1000)
    m.add_argument("--concurrency", type=_positive_int, default=1)
    _add_host_options(m)
    m.set_defaults(func=cmd_match)


def _add_ops_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    g = sub.add_parser("gpu-report", help="probe GPU occupancy (never fails)")
    g.set_defaults(func=cmd_gpu_report)

    s = sub.add_parser("server", help="run the submission/results portal")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--db", default="data/triad.db")
    s.add_argument("--artifacts", default="data/artifacts")
    s.set_defaults(func=cmd_server)

    w = sub.add_parser("worker", help="run queue worker (practice + eval games)")
    w.add_argument("--db", default="data/triad.db")
    w.add_argument("--artifacts", default="data/artifacts")
    w.add_argument("--worker-id", default="worker-1")
    w.add_argument("--eval-id", default="final")
    w.add_argument("--max-games", type=int, default=None)
    w.add_argument(
        "--concurrency",
        type=_positive_int,
        default=None,
        help="active jobs (defaults to the frozen evaluation concurrency)",
    )
    _add_host_options(w)
    w.set_defaults(func=cmd_worker)

    sc = sub.add_parser("schedule", help="generate and audit an eval schedule")
    sc.add_argument("--teams", required=True, help="comma-separated team ids")
    sc.add_argument("--appearances", type=int, default=8)
    sc.add_argument("--seed", type=int, default=12345)
    sc.add_argument("--eval-id", default="final")
    sc.set_defaults(func=cmd_schedule)

    st = sub.add_parser("standings", help="compute standings for an eval")
    st.add_argument("--db", default="data/triad.db")
    st.add_argument("--eval-id", default="final")
    st.set_defaults(func=cmd_standings)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="triad-uno", description="Triad UNO v1 local tools")
    sub = ap.add_subparsers(dest="command", required=True)
    _add_game_parsers(sub)
    _add_ops_parsers(sub)
    return ap


def main(argv: list[str] | None = None) -> int:
    """Parse command-line arguments and dispatch to the selected command."""
    args = _build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

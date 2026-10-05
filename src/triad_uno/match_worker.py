"""Phase 3 four-agent execution: container lifecycle + deadline + cleanup.

Same trust boundary as local_runner.py: the engine owns state, agents get
filtered observations and return request-scoped a0.. ids. This module adds:

- Backend abstraction: real Docker containers in production, subprocesses in
  local dev/CI. Identical protocol, deadlines, fallback, and restart path.
- Admission control (see resources.py): fixed eval config, sequential
  startups, bounded concurrent matches.
- GPU monitoring (see gpu.py): accounting at admission + occupancy probes;
  failed quiescence marks the worker unhealthy instead of poisoning games.
- No-overlap guarantee: one live execution per seat at a time; late lines
  after a timeout/kill can never mutate state or checkpoints.

Docker daemon absent locally is normal: use SubprocessSeatBackend (the dev
path) and unit-test Docker flag construction without a daemon.

Session I/O lives in :mod:`triad_uno.agent_session`; this module only owns
backends, admission wiring, GPU quiescence, and the four-agent game loop.
"""

from __future__ import annotations

import copy
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, TypedDict, Unpack

from . import engine
from .agent_session import (
    DriveContext,
    GameStats,
    ProcSession,
    baseline_action,
    build_outcome,
    drive_game,
    record_spawn_result,
    run_initial_handshakes,
)
from .concurrency import bounded_map
from .engine import EngineAction, GameConfig, GameState
from .gpu import GpuReport, probe_gpu
from .resources import AdmissionController, MatchResources

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from .agent_session import (
        BaselineAgent,
        CwdType,
        EnvType,
        JsonDict,
        SessionOptions,
    )

__all__ = [
    "BackendUnavailable",
    "BackendUnavailableError",
    "MatchResult",
    "MatchWorker",
    "SeatSession",
    "SeatSpec",
    "WorkerUnhealthy",
    "WorkerUnhealthyError",
    "build_docker_command",
    "docker_daemon_ok",
    "run_matches_concurrent",
    "seat_command",
]

_GPU_QUIESCE_MIB = 256


class BackendUnavailableError(RuntimeError):
    """Infrastructure fault (daemon down, GPU lost): abort, do not fallback."""


class WorkerUnhealthyError(RuntimeError):
    """Worker must stop scheduling: resources did not quiesce after cleanup."""


BackendUnavailable = BackendUnavailableError
WorkerUnhealthy = WorkerUnhealthyError


# ---------------------------------------------------------------------------
# seat session: one live execution, generation-bound IO
# ---------------------------------------------------------------------------


class SeatSession(ProcSession):
    """One agent execution (one container/process lifetime).

    Generation-bound: the reader thread captures this session's queue at
    start, so a late line from a killed session can never appear in the
    replacement session's queue. Combined with request-id echo checks and
    kill-before-respawn, repeated timeouts cannot create overlapping
    executions for one seat.
    """

    def __init__(
        self,
        cmd: list[str],
        game_id: str,
        seat: int,
        backend: str,
        **options: Unpack[SessionOptions],
    ) -> None:
        """Create (but do not start) a session for one seat and backend."""
        super().__init__(cmd, game_id, seat, backend, **options)


@dataclass
class _MatchContext:
    """Mutable per-match state shared by the spawn helper and the game loop."""

    specs: dict[int, SeatSpec]
    game_id: str
    max_turns: int
    sessions: dict[int, ProcSession]
    stats: GameStats


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


class _DockerOptions(TypedDict):
    """Keyword fields of a Docker agent container command."""

    gpu: bool
    game_id: str


def build_docker_command(
    image: str,
    entrypoint: list[str],
    seat: int,
    resources: MatchResources,
    **options: Unpack[_DockerOptions],
) -> list[str]:
    """Pure constructor for the agent container command (tested without daemon).

    Isolation: no network, non-root, dropped caps, read-only root, tmpfs
    /tmp, CPU/RAM/pids limits, no host secrets/env, only required GPU.
    Stdio stays attached (-i) for the newline-JSON protocol.
    """
    gpu = options["gpu"]
    game_id = options["game_id"]
    if not image:
        msg = "image is required"
        raise ValueError(msg)
    if not entrypoint:
        msg = "entrypoint is required"
        raise ValueError(msg)
    name = f"triad-uno-{game_id}-s{seat}"
    cmd = ["docker", "run", "--rm", "-i", "--name", name]
    cmd += resources.docker_flags(gpu=gpu)
    cmd += [image, *entrypoint]
    return cmd


def docker_daemon_ok(timeout: float = 5.0) -> bool:
    """Return True when a Docker daemon answers ``docker info``."""
    exe = shutil.which("docker")
    if exe is None:
        return False
    try:
        proc = subprocess.run([exe, "info"], capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return not proc.returncode


@dataclass
class SeatSpec:
    """Per-seat backend selection for one match."""

    seat: int
    backend: str  # "subprocess" | "docker"
    cmd: list[str] | None = None  # subprocess argv
    image: str = ""  # docker image
    entrypoint: list[str] = field(default_factory=list)
    gpu: bool = False
    cwd: CwdType = None
    env: EnvType = None


def seat_command(spec: SeatSpec, resources: MatchResources, game_id: str) -> list[str]:
    """Resolve a seat spec to an argv list for its backend."""
    if spec.backend == "subprocess":
        if not spec.cmd:
            msg = f"seat {spec.seat}: subprocess backend needs cmd"
            raise ValueError(msg)
        return list(spec.cmd)
    if spec.backend == "docker":
        return build_docker_command(
            spec.image, spec.entrypoint, spec.seat, resources, gpu=spec.gpu, game_id=game_id
        )
    msg = f"seat {spec.seat}: unknown backend {spec.backend!r}"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# match worker
# ---------------------------------------------------------------------------


@dataclass
class MatchResult:
    """Finished-match accounting (placements, faults, timing, diagnostics)."""

    game_id: str
    seed: int
    outcome: JsonDict
    turns: int
    fallbacks: dict[int, int]
    restarts: dict[int, int]
    faults: list[JsonDict]
    latencies: dict[int, list[float]]
    decisions: dict[int, int]
    checkpoints: dict[int, Any]
    stderrs: dict[int, str]
    backend: dict[int, str]
    gpu_before: JsonDict = field(default_factory=dict)
    gpu_after: JsonDict = field(default_factory=dict)


class MatchWorker:
    """Runs four-agent games with admission, deadlines, and guaranteed cleanup."""

    def __init__(
        self,
        resources: MatchResources | None = None,
        admission: AdmissionController | None = None,
        baselines: Mapping[int, BaselineAgent] | None = None,
    ) -> None:
        """Create a worker with fixed resources, admission, and baselines."""
        self.resources = resources or MatchResources()
        self.admission = admission or AdmissionController(self.resources)
        self.baselines: Mapping[int, BaselineAgent] = baselines or {}
        self.unhealthy_reason: str | None = None

    @property
    def healthy(self) -> bool:
        """Return True while the worker may keep scheduling matches."""
        return self.unhealthy_reason is None and self.admission.unhealthy_reason is None

    def _mark_unhealthy(self, reason: str) -> None:
        """Latch the first cleanup/quiescence failure reason."""
        if self.unhealthy_reason is None:
            self.unhealthy_reason = reason
        self.admission.mark_unhealthy(reason)

    def _check_ready(self, specs: dict[int, SeatSpec]) -> None:
        """Reject unhealthy workers, impossible resources, and missing daemons."""
        if not self.healthy:
            reason = self.unhealthy_reason or self.admission.unhealthy_reason or "worker unhealthy"
            raise WorkerUnhealthyError(reason)
        static_err = self.admission.check_static(gpu=any(spec.gpu for spec in specs.values()))
        if static_err is not None:
            msg = f"resource config rejected: {static_err}"
            raise ValueError(msg)
        for spec in specs.values():
            if spec.backend == "docker" and not docker_daemon_ok():
                msg = "docker daemon unreachable"
                raise BackendUnavailableError(msg)

    def _ensure_spawn(self, ctx: _MatchContext, seat: int, deadline: float | None = None) -> bool:
        """Ensure a live session for one seat; return False on fault."""
        if seat in ctx.sessions and ctx.sessions[seat].alive:
            return True
        try:
            cmd = seat_command(ctx.specs[seat], self.resources, ctx.game_id)
        except ValueError as exc:
            ctx.stats.record_fault(seat, "initialize", str(exc))
            return False
        # Sequentialize startups to bound model-load spikes.
        startup_wait = None if deadline is None else max(0.0, deadline - time.monotonic())
        if not self.admission.acquire_startup(timeout=startup_wait):
            ctx.stats.record_fault(seat, "initialize", "startup admission deadline exceeded")
            return False
        try:
            sess = SeatSession(
                cmd,
                ctx.game_id,
                seat,
                ctx.specs[seat].backend,
                cwd=ctx.specs[seat].cwd,
                env=ctx.specs[seat].env,
            )
            ctx.sessions[seat] = sess
            if deadline is None:
                startup_timeout = self.resources.startup_deadline_s
            else:
                startup_timeout = max(0.0, deadline - time.monotonic())
            checkpoint, fault = sess.spawn(
                ctx.stats.next_rid(ctx.game_id), ctx.max_turns, startup_timeout, deadline=deadline
            )
        finally:
            self.admission.release_startup()
        return record_spawn_result(ctx.stats, seat, checkpoint, fault)

    def _baseline_fn(self, state: GameState, seat: int) -> tuple[EngineAction, bool]:
        """Select a baseline action plus whether fallback policy applies."""
        return self._baseline_action(state, seat), seat not in self.baselines

    def _finalize(
        self,
        sessions: dict[int, ProcSession],
        result: MatchResult | None,
        gpu_before: GpuReport,
    ) -> None:
        """Kill sessions, verify cleanup/quiescence, and record GPU usage."""
        for sess in sessions.values():
            sess.kill()
        lingering = [s for s, sess in sessions.items() if not sess.is_process_gone()]
        gpu_after = probe_gpu()
        cleanup_errors = {
            s: sess.cleanup_error for s, sess in sessions.items() if sess.cleanup_error
        }
        if lingering or cleanup_errors:
            self._mark_unhealthy(
                f"execution cleanup failed: lingering={lingering} errors={cleanup_errors}"
            )
        # VRAM quiescence: if a GPU was visible and significantly more memory
        # is used after cleanup with no other explanation, stop scheduling.
        # The threshold avoids flapping on small allocator noise.
        if gpu_before.available and gpu_after.available:
            growth = gpu_after.used_mib - gpu_before.used_mib
            still_running = any(not s.is_process_gone() for s in sessions.values())
            if still_running and growth > _GPU_QUIESCE_MIB:
                self._mark_unhealthy(f"GPU memory grew {growth}MiB with lingering processes")
        if result is not None:
            result.gpu_after = {
                "available": gpu_after.available,
                "tool": gpu_after.tool,
                "used_mib": gpu_after.used_mib,
            }

    def run_match(
        self,
        seed: int,
        specs: dict[int, SeatSpec],
        config: GameConfig | None = None,
        game_id: str | None = None,
        chaos_kill: dict[int, list[int]] | None = None,
    ) -> tuple[GameState, MatchResult]:
        """Run one four-agent game with deadlines, fallback, and cleanup."""
        self.admission.acquire_match()
        try:
            return self._run_match(seed, specs, config, game_id, chaos_kill)
        finally:
            self.admission.release_match()

    def _run_match(
        self,
        seed: int,
        specs: dict[int, SeatSpec],
        config: GameConfig | None,
        game_id: str | None,
        chaos_kill: dict[int, list[int]] | None,
    ) -> tuple[GameState, MatchResult]:
        """Execute an admitted match; every session is local to this call."""
        self._check_ready(specs)
        config = config or GameConfig()
        game_id = game_id or f"g{seed}"
        chaos = chaos_kill or {}
        gpu_before = probe_gpu()
        state = engine.new_game(config, seed)
        sessions: dict[int, ProcSession] = {}
        stats = GameStats()
        ctx = _MatchContext(
            specs=specs,
            game_id=game_id,
            max_turns=config.max_turns,
            sessions=sessions,
            stats=stats,
        )
        ensure_spawn = partial(self._ensure_spawn, ctx)
        drive_ctx = DriveContext(
            game_id=game_id,
            protocol_seats=set(specs),
            sessions=sessions,
            stats=stats,
            decision_timeout=self.resources.decision_deadline_s,
            ensure_spawn=ensure_spawn,
            baseline_fn=self._baseline_fn,
            chaos_kill=chaos,
            step_guard=100_000,
            guard_message="match worker step guard tripped",
        )
        result: MatchResult | None = None
        try:
            run_initial_handshakes(set(specs), ensure_spawn, stats)
            drive_game(state, drive_ctx)
            outcome = build_outcome(state)
            for seat, sess in sessions.items():
                if sess.alive:
                    sess.notify_game_over(
                        outcome, engine.observe(state, seat), stats.next_rid(game_id), game_id
                    )
            result = MatchResult(
                game_id=game_id,
                seed=seed,
                outcome=outcome,
                turns=state.turn_count,
                fallbacks=stats.fallbacks,
                restarts=stats.restarts,
                faults=stats.faults,
                latencies=stats.latencies,
                decisions=stats.decisions,
                checkpoints={s: stats.checkpoints.get(s) for s in specs},
                stderrs={s: (sessions[s].stderr_text if s in sessions else "") for s in specs},
                backend={s: specs[s].backend for s in specs},
                gpu_before={
                    "available": gpu_before.available,
                    "tool": gpu_before.tool,
                    "used_mib": gpu_before.used_mib,
                },
            )
            return state, result
        finally:
            # Cleanup always releases CPU/RAM/GPU reservations, even on error.
            self._finalize(sessions, result, gpu_before)

    def _baseline_action(self, state: GameState, seat: int) -> EngineAction:
        """Select a baseline action, falling back to the organizer policy."""
        agent = self.baselines.get(seat)
        if agent is None:
            action = engine.fallback_action(state)
            if action is None:
                msg = "no fallback action available"
                raise AssertionError(msg)
            return action
        return baseline_action(state, seat, agent)


def run_matches_concurrent(
    worker: MatchWorker,
    jobs: Iterable[tuple[int, dict[int, SeatSpec]]],
    max_workers: int | None = None,
) -> list[MatchResult | None]:
    """Run several matches honoring the worker's admission semaphore.

    The evaluation manifest freezes one MatchResources; this helper only
    bounds parallelism, it never changes per-agent limits mid-run.
    """
    if max_workers is None:
        max_workers = worker.resources.match_concurrency

    def one(job: tuple[int, tuple[int, dict[int, SeatSpec]]]) -> MatchResult:
        """Run a single queued match and store its result."""
        index, (seed, specs) = job
        match = MatchWorker(
            resources=worker.resources,
            admission=worker.admission,
            baselines=copy.deepcopy(worker.baselines),
        )
        _, res = match.run_match(seed, specs, game_id=f"g{seed}-{index}")
        return res

    return list(bounded_map(one, enumerate(jobs), max_workers))

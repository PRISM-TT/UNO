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

import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from . import engine
from .agent_session import (
    BaselineAgent,
    CwdType,
    EnvType,
    GameStats,
    JsonDict,
    ProcSession,
    baseline_action,
    build_outcome,
    drive_game,
    record_spawn_result,
    run_initial_handshakes,
)
from .engine import EngineAction, GameConfig, GameState
from .gpu import probe_gpu
from .resources import AdmissionController, MatchResources

__all__ = [
    "BackendUnavailable",
    "MatchResult",
    "MatchWorker",
    "SeatSession",
    "SeatSpec",
    "WorkerUnhealthy",
    "build_docker_command",
    "docker_daemon_ok",
    "run_matches_concurrent",
    "seat_command",
]


class BackendUnavailable(RuntimeError):
    """Infrastructure fault (daemon down, GPU lost): abort, do not fallback."""


class WorkerUnhealthy(RuntimeError):
    """Worker must stop scheduling: resources did not quiesce after cleanup."""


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

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        cmd: list[str],
        game_id: str,
        seat: int,
        backend: str,
        cwd: CwdType = None,
        env: EnvType = None,
    ) -> None:
        """Create (but do not start) a session for one seat and backend."""
        super().__init__(cmd, game_id, seat, backend=backend, cwd=cwd, env=env)


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


def build_docker_command(  # pylint: disable=too-many-arguments
    image: str,
    entrypoint: list[str],
    seat: int,
    resources: MatchResources,
    *,
    gpu: bool,
    game_id: str,
) -> list[str]:
    """Pure constructor for the agent container command (tested without daemon).

    Isolation: no network, non-root, dropped caps, read-only root, tmpfs
    /tmp, CPU/RAM/pids limits, no host secrets/env, only required GPU.
    Stdio stays attached (-i) for the newline-JSON protocol.
    """
    if not image:
        raise ValueError("image is required")
    if not entrypoint:
        raise ValueError("entrypoint is required")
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
        return not proc.returncode
    except (OSError, subprocess.SubprocessError):
        return False


@dataclass
class SeatSpec:  # pylint: disable=too-many-instance-attributes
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
            raise ValueError(f"seat {spec.seat}: subprocess backend needs cmd")
        return list(spec.cmd)
    if spec.backend == "docker":
        return build_docker_command(
            spec.image, spec.entrypoint, spec.seat, resources, gpu=spec.gpu, game_id=game_id
        )
    raise ValueError(f"seat {spec.seat}: unknown backend {spec.backend!r}")


# ---------------------------------------------------------------------------
# match worker
# ---------------------------------------------------------------------------


@dataclass
class MatchResult:  # pylint: disable=too-many-instance-attributes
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
        baselines: dict[int, BaselineAgent] | None = None,
    ) -> None:
        """Create a worker with fixed resources, admission, and baselines."""
        self.resources = resources or MatchResources()
        self.admission = admission or AdmissionController(self.resources)
        self.baselines = baselines or {}
        self.unhealthy_reason: str | None = None

    @property
    def healthy(self) -> bool:
        """Return True while the worker may keep scheduling matches."""
        return self.unhealthy_reason is None

    def _mark_unhealthy(self, reason: str) -> None:
        """Latch the first cleanup/quiescence failure reason."""
        if self.unhealthy_reason is None:
            self.unhealthy_reason = reason

    def run_match(  # pylint: disable=too-many-locals,too-many-statements
        self,
        seed: int,
        specs: dict[int, SeatSpec],
        config: GameConfig | None = None,
        game_id: str | None = None,
        chaos_kill: dict[int, list[int]] | None = None,
    ) -> tuple[GameState, MatchResult]:
        """Run one four-agent game with deadlines, fallback, and cleanup."""
        if not self.healthy:
            raise WorkerUnhealthy(self.unhealthy_reason or "worker unhealthy")
        static_err = self.admission.check_static()
        if static_err is not None:
            raise ValueError(f"resource config rejected: {static_err}")
        # Docker seats need a live daemon: infra fault, not an agent fallback.
        for spec in specs.values():
            if spec.backend == "docker" and not docker_daemon_ok():
                raise BackendUnavailable("docker daemon unreachable")

        config = config or GameConfig()
        game_id = game_id or f"g{seed}"
        chaos: dict[int, list[int]] = chaos_kill or {}
        gpu_before = probe_gpu()
        state = engine.new_game(config, seed)
        sessions: dict[int, ProcSession] = {}
        result: MatchResult | None = None
        stats = GameStats()

        def ensure_spawn(seat: int, deadline: float | None = None) -> bool:
            """Ensure a live session for one seat; return False on fault."""
            if seat in sessions and sessions[seat].alive:
                return True
            try:
                cmd = seat_command(specs[seat], self.resources, game_id)
            except ValueError as exc:
                stats.record_fault(seat, "initialize", str(exc))
                return False
            # Sequentialize startups to bound model-load spikes.
            startup_wait = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not self.admission.acquire_startup(timeout=startup_wait):
                stats.record_fault(seat, "initialize", "startup admission deadline exceeded")
                return False
            try:
                sess = SeatSession(
                    cmd,
                    game_id,
                    seat,
                    specs[seat].backend,
                    cwd=specs[seat].cwd,
                    env=specs[seat].env,
                )
                sessions[seat] = sess
                if deadline is None:
                    startup_timeout = self.resources.startup_deadline_s
                else:
                    startup_timeout = max(0.0, deadline - time.monotonic())
                checkpoint, fault = sess.spawn(
                    stats.next_rid(game_id), config.max_turns, startup_timeout, deadline=deadline
                )
            finally:
                self.admission.release_startup()
            return record_spawn_result(stats, seat, checkpoint, fault)

        def baseline_fn(game_state: GameState, seat: int) -> tuple[EngineAction, bool]:
            """Select a baseline action plus whether fallback policy applies."""
            return self._baseline_action(game_state, seat), seat not in self.baselines

        try:
            run_initial_handshakes(set(specs), ensure_spawn, stats)

            drive_game(
                state,
                game_id,
                set(specs),
                sessions,
                stats,
                self.resources.decision_deadline_s,
                ensure_spawn,
                baseline_fn,
                chaos,
                guard_message="match worker step guard tripped",
            )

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
            # VRAM quiescence: if a GPU was visible and significantly more
            # memory is used after cleanup with no other explanation, stop
            # scheduling. Threshold avoids flapping on small allocator noise.
            if gpu_before.available and gpu_after.available:
                growth = gpu_after.used_mib - gpu_before.used_mib
                still_running = any(not s.is_process_gone() for s in sessions.values())
                if still_running and growth > 256:
                    self._mark_unhealthy(f"GPU memory grew {growth}MiB with lingering processes")
            if result is not None:
                result.gpu_after = {
                    "available": gpu_after.available,
                    "tool": gpu_after.tool,
                    "used_mib": gpu_after.used_mib,
                }

    def _baseline_action(self, state: GameState, seat: int) -> EngineAction:
        """Select a baseline action, falling back to the organizer policy."""
        agent = self.baselines.get(seat)
        if agent is None:
            action = engine.fallback_action(state)
            assert action is not None
            return action
        return baseline_action(state, seat, agent)


def run_matches_concurrent(
    worker: MatchWorker,
    jobs: list[tuple[int, dict[int, SeatSpec]]],
    max_workers: int | None = None,
) -> list[MatchResult | None]:
    """Run several matches honoring the worker's admission semaphore.

    The evaluation manifest freezes one MatchResources; this helper only
    bounds parallelism, it never changes per-agent limits mid-run.
    """
    max_workers = max_workers or worker.resources.match_concurrency
    results: list[MatchResult | None] = [None] * len(jobs)

    def one(idx: int) -> None:
        """Run a single queued match and store its result."""
        seed, specs = jobs[idx]
        worker.admission.acquire_match()
        try:
            _, res = worker.run_match(seed, specs, game_id=f"g{seed}")
            results[idx] = res
        finally:
            worker.admission.release_match()

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(one, range(len(jobs))))
    return results

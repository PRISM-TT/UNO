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
"""

from __future__ import annotations

import os
import queue
import select
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import engine, protocol
from .engine import EngineAction, GameConfig, GameState
from .gpu import probe_gpu
from .resources import AdmissionController, MatchResources

KEEP = object()
OUTPUT_LIMIT = object()
MAX_QUEUED_LINES = 64
READ_CHUNK = 8192


def _write_with_deadline(stream, payload: bytes, deadline: float | None) -> str | None:
    """Write to a child pipe without allowing a blocked child to stall us."""
    try:
        fd = stream.fileno()
        was_blocking = os.get_blocking(fd)
    except (OSError, ValueError):
        return "process pipe broken"
    os.set_blocking(fd, False)
    try:
        offset = 0
        while offset < len(payload):
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return "timeout"
            try:
                _, writable, _ = select.select([], [fd], [], remaining)
            except (OSError, ValueError):
                return "process pipe broken"
            if not writable:
                return "timeout"
            try:
                offset += os.write(fd, payload[offset:])
            except BlockingIOError:
                continue
            except (BrokenPipeError, OSError):
                return "process pipe broken"
    finally:
        try:
            os.set_blocking(fd, was_blocking)
        except OSError:
            pass
    return None


class BackendUnavailable(RuntimeError):
    """Infrastructure fault (daemon down, GPU lost): abort, do not fallback."""


class WorkerUnhealthy(RuntimeError):
    """Worker must stop scheduling: resources did not quiesce after cleanup."""


# ---------------------------------------------------------------------------
# seat session: one live execution, generation-bound IO
# ---------------------------------------------------------------------------

class SeatSession:
    """One agent execution (one container/process lifetime).

    Generation-bound: the reader thread captures this session's queue at
    start, so a late line from a killed session can never appear in the
    replacement session's queue. Combined with request-id echo checks and
    kill-before-respawn, repeated timeouts cannot create overlapping
    executions for one seat.
    """

    def __init__(self, cmd: list[str], game_id: str, seat: int, backend: str,
                 cwd=None, env: dict[str, str] | None = None):
        self.cmd = cmd
        self.game_id = game_id
        self.seat = seat
        self.backend = backend
        self.cwd = cwd
        self.env = env
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._stderr_buf = bytearray()
        self._reader: threading.Thread | None = None
        self._drainer: threading.Thread | None = None
        self.alive = False
        self._gen = 0
        self._cleanup_error: str | None = None
        self._output_overflow = False
        self.container_name = f"triad-uno-{game_id}-s{seat}"

    # -- lifecycle ------------------------------------------------------

    def spawn(self, request_id: str, max_turns: int, timeout: float,
              deadline: float | None = None) -> tuple[object, str | None]:
        self._gen += 1
        self._cleanup_locked()
        if self.proc is not None:
            return KEEP, self._cleanup_error or "previous process did not exit"
        self._lines = queue.Queue(maxsize=MAX_QUEUED_LINES)
        self._output_overflow = False
        try:
            self.proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=False, bufsize=0,
                start_new_session=True, cwd=self.cwd, env=self.env)
        except OSError as exc:
            return KEEP, f"spawn failed: {exc.strerror or exc}"
        self.alive = True
        assert self.proc.stdout is not None and self.proc.stderr is not None
        q = self._lines  # bind for this generation
        out, err = self.proc.stdout, self.proc.stderr
        buf = self._stderr_buf

        def enqueue(item) -> bool:
            try:
                q.put_nowait(item)
                return True
            except queue.Full:
                self._output_overflow = True
                try:
                    q.put_nowait(OUTPUT_LIMIT)
                except queue.Full:
                    pass
                return False

        def read_loop() -> None:
            pending = b""
            try:
                while True:
                    chunk = os.read(out.fileno(), READ_CHUNK)
                    if not chunk:
                        break
                    pending += chunk
                    if b"\n" not in pending and len(pending) > protocol.MAX_PROTOCOL_LINE:
                        enqueue(OUTPUT_LIMIT)
                        return
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        if len(line) + 1 > protocol.MAX_PROTOCOL_LINE:
                            enqueue(OUTPUT_LIMIT)
                            return
                        if not enqueue(line + b"\n"):
                            return
                if pending:
                    if len(pending) > protocol.MAX_PROTOCOL_LINE:
                        enqueue(OUTPUT_LIMIT)
                    else:
                        enqueue(pending)
            finally:
                enqueue(None)

        def drain() -> None:
            try:
                while True:
                    chunk = err.read(65536)
                    if not chunk:
                        break
                    buf.extend(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8", "replace"))
                    if len(buf) > protocol.MAX_STDERR_PER_GAME:
                        del buf[:len(buf) - protocol.MAX_STDERR_PER_GAME]
            except (OSError, ValueError):
                pass

        self._reader = threading.Thread(target=read_loop, daemon=True)
        self._drainer = threading.Thread(target=drain, daemon=True)
        self._reader.start()
        self._drainer.start()
        msg = protocol.build_initialize(self.game_id, self.seat, request_id, max_turns)
        deadline = deadline if deadline is not None else time.monotonic() + timeout
        serr = self._send(msg, deadline=deadline)
        if serr is not None:
            self.kill()
            return KEEP, serr
        reply, fault = self._recv(deadline=deadline)
        if fault is not None:
            self.kill()
            return KEEP, fault
        rerr = protocol.validate_agent_response(reply, "ready", request_id)
        if rerr is not None:
            self.kill()
            return KEEP, rerr
        state = reply.get("agent_state")
        return (state if state is not None else KEEP), None

    def request_act(self, observation: dict, checkpoint, request_id: str,
                    legal_ids: set[str], timeout: float,
                    game_id: str, deadline: float | None = None,
                    started_at: float | None = None) -> tuple[str | None, object, str | None, float]:
        if not self.alive:
            return None, KEEP, "process not alive", 0.0
        msg = protocol.build_act(game_id, request_id, observation, checkpoint)
        t0 = started_at if started_at is not None else time.monotonic()
        deadline = deadline if deadline is not None else t0 + timeout
        serr = self._send(msg, deadline=deadline)
        if serr is not None:
            self.kill()
            return None, KEEP, serr, time.monotonic() - t0
        reply, fault = self._recv(deadline=deadline)
        latency = time.monotonic() - t0
        if fault is not None:
            self.kill()  # discard process + any later output from it
            return None, KEEP, fault, latency
        rerr = protocol.validate_agent_response(reply, "action", request_id, legal_ids)
        if rerr is not None:
            self.kill()
            return None, KEEP, rerr, latency
        # Late responses with a mismatched id already fail validation above;
        # only the exact current request can update state/checkpoint.
        new_state = reply.get("agent_state")
        return reply["action_id"], (new_state if new_state is not None else KEEP), None, latency

    def notify_game_over(self, outcome: dict, final_obs: dict,
                         request_id: str, game_id: str, timeout: float = 2.0) -> None:
        if not self.alive:
            return
        deadline = time.monotonic() + timeout
        if self._send(protocol.build_game_over(game_id, request_id, outcome, final_obs),
                      deadline=deadline) is not None:
            self.kill()
            return
        reply, fault = self._recv(deadline=deadline)
        if (fault is not None or not isinstance(reply, dict)
                or protocol.validate_agent_response(reply, "done", request_id) is not None):
            self.kill()

    def kill(self) -> None:
        self.alive = False
        self._cleanup_locked()

    @property
    def stderr_text(self) -> str:
        return bytes(self._stderr_buf[-65536:]).decode("utf-8", "replace")

    def is_process_gone(self) -> bool:
        return self.proc is None or self.proc.poll() is not None

    # -- io ---------------------------------------------------------------

    def _send(self, msg: dict, deadline: float | None = None) -> str | None:
        assert self.proc is not None and self.proc.stdin is not None
        try:
            line = protocol.dumps_line(msg)
        except ValueError:
            return "organizer message exceeds line limit"
        return _write_with_deadline(self.proc.stdin, (line + "\n").encode("utf-8"), deadline)

    def _recv(self, timeout: float | None = None,
              deadline: float | None = None) -> tuple[dict | None, str | None]:
        wait = timeout
        if deadline is not None:
            wait = max(0.0, deadline - time.monotonic())
        try:
            raw = self._lines.get(timeout=wait)
        except queue.Empty:
            if self.proc is not None and self.proc.poll() is not None:
                return None, "process exited"
            return None, "timeout"
        if raw is None:
            return None, "process exited"
        if raw is OUTPUT_LIMIT:
            return None, "response exceeds line limit"
        return protocol.parse_line(raw)

    def _cleanup_locked(self) -> None:
        proc = self.proc
        reader, self._reader = self._reader, None
        drainer, self._drainer = self._drainer, None
        if proc is None:
            return
        self._cleanup_error = None
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            try:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=2)
            except OSError:
                self._cleanup_error = "failed to terminate process"
            except subprocess.TimeoutExpired:
                self._cleanup_error = "process remained alive after kill"
        if proc.poll() is None:
            self._cleanup_error = self._cleanup_error or "process remained alive after cleanup"
            self.proc = proc
        else:
            self.proc = None
        for t in (reader, drainer):
            if t is not None and t.is_alive():
                t.join(timeout=1)
        if any(t is not None and t.is_alive() for t in (reader, drainer)):
            self._cleanup_error = self._cleanup_error or "I/O reader did not exit"
        if self.backend == "docker":
            try:
                rm = subprocess.run(["docker", "rm", "-f", self.container_name],
                                    capture_output=True, timeout=5, check=False)
                if rm.returncode not in (0, 1):
                    self._cleanup_error = self._cleanup_error or "docker container cleanup failed"
            except (OSError, subprocess.SubprocessError):
                self._cleanup_error = self._cleanup_error or "docker container cleanup failed"

    @property
    def cleanup_error(self) -> str | None:
        return self._cleanup_error


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------

def build_docker_command(image: str, entrypoint: list[str], seat: int,
                         resources: MatchResources, *, gpu: bool,
                         game_id: str) -> list[str]:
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
    exe = shutil.which("docker")
    if exe is None:
        return False
    try:
        p = subprocess.run([exe, "info"], capture_output=True, timeout=timeout, check=False)
        return p.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@dataclass
class SeatSpec:
    seat: int
    backend: str  # "subprocess" | "docker"
    cmd: list[str] | None = None  # subprocess argv
    image: str = ""  # docker image
    entrypoint: list[str] = field(default_factory=list)
    gpu: bool = False
    cwd: str | None = None
    env: dict[str, str] | None = None


def seat_command(spec: SeatSpec, resources: MatchResources, game_id: str) -> list[str]:
    if spec.backend == "subprocess":
        if not spec.cmd:
            raise ValueError(f"seat {spec.seat}: subprocess backend needs cmd")
        return list(spec.cmd)
    if spec.backend == "docker":
        return build_docker_command(spec.image, spec.entrypoint, spec.seat,
                                    resources, gpu=spec.gpu, game_id=game_id)
    raise ValueError(f"seat {spec.seat}: unknown backend {spec.backend!r}")


# ---------------------------------------------------------------------------
# match worker
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    game_id: str
    seed: int
    outcome: dict
    turns: int
    fallbacks: dict[int, int]
    restarts: dict[int, int]
    faults: list[dict]
    latencies: dict[int, list[float]]
    decisions: dict[int, int]
    checkpoints: dict
    stderrs: dict
    backend: dict[int, str]
    gpu_before: dict = field(default_factory=dict)
    gpu_after: dict = field(default_factory=dict)


class MatchWorker:
    """Runs four-agent games with admission, deadlines, and guaranteed cleanup."""

    def __init__(self, resources: MatchResources | None = None,
                 admission: AdmissionController | None = None,
                 baselines: dict[int, object] | None = None):
        self.resources = resources or MatchResources()
        self.admission = admission or AdmissionController(self.resources)
        self.baselines = baselines or {}
        self.unhealthy_reason: str | None = None

    @property
    def healthy(self) -> bool:
        return self.unhealthy_reason is None

    def _mark_unhealthy(self, reason: str) -> None:
        if self.unhealthy_reason is None:
            self.unhealthy_reason = reason

    def run_match(self, seed: int, specs: dict[int, SeatSpec],
                  config: GameConfig | None = None,
                  game_id: str | None = None,
                  chaos_kill: dict[int, list[int]] | None = None) -> tuple[GameState, MatchResult]:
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
        chaos_kill = chaos_kill or {}
        gpu_before = probe_gpu()
        state = engine.new_game(config, seed)
        sessions: dict[int, SeatSession] = {}
        result: MatchResult | None = None
        checkpoints: dict[int, object] = {}
        fallbacks: dict[int, int] = {s: 0 for s in range(4)}
        restarts: dict[int, int] = {s: 0 for s in range(4)}
        faults: list[dict] = []
        latencies: dict[int, list[float]] = {s: [] for s in range(4)}
        decisions_seen: dict[int, int] = {s: 0 for s in range(4)}
        req_counter = 0

        def next_rid() -> str:
            nonlocal req_counter
            req_counter += 1
            return protocol.make_request_id(game_id, req_counter)

        def ensure_spawn(seat: int, *, deadline: float | None = None) -> bool:
            if seat in sessions and sessions[seat].alive:
                return True
            try:
                cmd = seat_command(specs[seat], self.resources, game_id)
            except ValueError as exc:
                faults.append({"seat": seat, "stage": "initialize", "error": str(exc)})
                return False
            # Sequentialize startups to bound model-load spikes.
            startup_wait = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not self.admission.acquire_startup(timeout=startup_wait):
                faults.append({"seat": seat, "stage": "initialize",
                               "error": "startup admission deadline exceeded"})
                return False
            try:
                sess = SeatSession(cmd, game_id, seat, specs[seat].backend,
                                   cwd=specs[seat].cwd, env=specs[seat].env)
                sessions[seat] = sess
                if deadline is None:
                    startup_timeout = self.resources.startup_deadline_s
                else:
                    startup_timeout = max(0.0, deadline - time.monotonic())
                cp, fault = sess.spawn(next_rid(), config.max_turns,
                                       startup_timeout, deadline=deadline)
            finally:
                self.admission.release_startup()
            if fault is not None:
                faults.append({"seat": seat, "stage": "initialize", "error": fault})
                return False
            if cp is not KEEP:
                checkpoints[seat] = cp
            return True

        try:
            for seat in specs:
                if not ensure_spawn(seat):
                    faults.append({"seat": seat, "stage": "initialize-retry",
                                   "error": "will retry on first decision"})

            steps = 0
            while state.phase != engine.FINISHED:
                steps += 1
                if steps > 100_000:
                    raise RuntimeError("match worker step guard tripped")
                seat = state.current_seat
                obs = engine.observe(state, seat)
                legal_ids = {a["action_id"] for a in obs["legal_actions"]}
                action: EngineAction | None = None
                fallback_used = False
                if seat in specs:
                    # A restart is part of this decision's five-second
                    # allowance.  Keep one absolute deadline across startup,
                    # request delivery, and response receipt.
                    decision_started = time.monotonic()
                    decision_deadline = decision_started + self.resources.decision_deadline_s
                    decisions_seen[seat] += 1
                    if decisions_seen[seat] in (chaos_kill.get(seat) or []):
                        if seat in sessions:
                            sessions[seat].kill()
                        faults.append({"seat": seat, "stage": "chaos-kill",
                                       "error": "injected crash"})
                    sess = sessions.get(seat)
                    if sess is None or not sess.alive:
                        restarts[seat] += 1
                        if not ensure_spawn(seat, deadline=decision_deadline):
                            action = engine.fallback_action(state)
                            fallbacks[seat] += 1
                            fallback_used = True
                            faults.append({"seat": seat, "stage": "respawn-failed",
                                           "error": "handshake failed"})
                            latencies[seat].append(time.monotonic() - decision_started)
                        else:
                            sess = sessions[seat]
                    if action is None:
                        cp = checkpoints.get(seat)
                        aid, new_cp, fault, latency = sess.request_act(
                            obs, cp, next_rid(), legal_ids,
                            self.resources.decision_deadline_s, game_id,
                            deadline=decision_deadline, started_at=decision_started)
                        latencies[seat].append(latency)
                        if fault is not None:
                            fallbacks[seat] += 1
                            fallback_used = True
                            faults.append({"seat": seat, "stage": "act", "error": fault})
                            action = engine.fallback_action(state)
                        else:
                            assert aid is not None
                            action = engine.engine_action_from_id(state, seat, aid)
                            assert action is not None
                            if new_cp is not KEEP:
                                checkpoints[seat] = new_cp
                else:
                    action = self._baseline_action(state, seat)
                    # Missing baselines use the same organizer fallback policy.
                    fallback_used = seat not in self.baselines
                assert action is not None
                tr = engine.step(state, action)
                assert tr.ok, f"worker produced invalid action: {tr.error}"
                if fallback_used and action.type == "draw" and state.phase == engine.AFTER_DRAW:
                    # Fallback policy ends a no-play turn immediately, even if
                    # the drawn card happens to be playable.
                    kept = engine.step(state, EngineAction(type="keep"))
                    assert kept.ok, f"fallback keep failed: {kept.error}"
                    tr.events.extend(kept.events)
                    tr.outcome = kept.outcome

            outcome = {
                "placements": list(state.outcome.placements if state.outcome else []),
                "is_draw": bool(state.outcome.is_draw) if state.outcome else True,
                "unfinished": list(state.outcome.unfinished if state.outcome else []),
                "reason": state.outcome.reason if state.outcome else "unknown",
            }
            for seat, sess in sessions.items():
                if sess.alive:
                    sess.notify_game_over(outcome, engine.observe(state, seat),
                                          next_rid(), game_id)
            result = MatchResult(
                game_id=game_id, seed=seed, outcome=outcome, turns=state.turn_count,
                fallbacks=fallbacks, restarts=restarts, faults=faults,
                latencies=latencies, decisions=decisions_seen,
                checkpoints={s: checkpoints.get(s) for s in specs},
                stderrs={s: (sessions[s].stderr_text if s in sessions else "")
                         for s in specs},
                backend={s: specs[s].backend for s in specs},
                gpu_before={"available": gpu_before.available, "tool": gpu_before.tool,
                            "used_mib": gpu_before.used_mib},
            )
            return state, result
        finally:
            # Cleanup always releases CPU/RAM/GPU reservations, even on error.
            for sess in sessions.values():
                sess.kill()
            lingering = [s for s, sess in sessions.items() if not sess.is_process_gone()]
            gpu_after = probe_gpu()
            cleanup_errors = {s: sess.cleanup_error for s, sess in sessions.items()
                              if sess.cleanup_error}
            if lingering or cleanup_errors:
                self._mark_unhealthy(
                    f"execution cleanup failed: lingering={lingering} errors={cleanup_errors}")
            # VRAM quiescence: if a GPU was visible and significantly more
            # memory is used after cleanup with no other explanation, stop
            # scheduling. Threshold avoids flapping on small allocator noise.
            if gpu_before.available and gpu_after.available:
                growth = gpu_after.used_mib - gpu_before.used_mib
                still_running = any(not s.is_process_gone() for s in sessions.values())
                if still_running and growth > 256:
                    self._mark_unhealthy(
                        f"GPU memory grew {growth}MiB with lingering processes")
            if result is not None:
                result.gpu_after = {
                    "available": gpu_after.available, "tool": gpu_after.tool,
                    "used_mib": gpu_after.used_mib}

    def _baseline_action(self, state: GameState, seat: int) -> EngineAction:
        agent = self.baselines.get(seat)
        if agent is None:
            action = engine.fallback_action(state)
            assert action is not None
            return action
        obs = engine.observe(state, seat)
        try:
            aid = agent.select(obs)
            action = engine.engine_action_from_id(state, seat, aid)
        except Exception:  # noqa: BLE001 — local baseline fault
            action = None
        if action is None:
            action = engine.fallback_action(state)
        assert action is not None
        return action


def run_matches_concurrent(worker: MatchWorker, jobs: list[tuple[int, dict[int, SeatSpec]]],
                           max_workers: int | None = None) -> list:
    """Run several matches honoring the worker's admission semaphore.

    The evaluation manifest freezes one MatchResources; this helper only
    bounds parallelism, it never changes per-agent limits mid-run.
    """
    max_workers = max_workers or worker.resources.match_concurrency
    results: list = [None] * len(jobs)

    def one(idx: int) -> None:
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

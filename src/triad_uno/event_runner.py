"""Bounded UTF-8 protocol transport and fault-tolerant match runner."""

from __future__ import annotations

import os
import json
import math
import logging
import queue
import signal
import subprocess
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from . import engine, protocol
from .event_resources import HostAdmission


class InfrastructureError(RuntimeError):
    """An organizer/transport failure must not become an agent fallback score."""


class CleanupError(InfrastructureError):
    """Keep resource reservations quarantined when container removal is uncertain."""


@dataclass
class RunnerResult:
    state: engine.GameState
    fallbacks: dict[int, int]
    faults: list[dict[str, Any]]
    latencies: dict[int, list[float]]
    trace: list[dict]
    diagnostics: dict
    checkpoints: dict


class AgentProcess:
    def __init__(self, command, cwd=None, stdout_limit=64 * 1024**2, cancel=None,
                 retained_container=False, container_name=None, previous_start=None):
        self.command = command
        self.cancel = cancel
        self.retained_container = retained_container
        self.container_name = container_name
        if self.container_name is None and command[:2] == ["docker", "run"] and "--name" in command:
            self.container_name = command[command.index("--name") + 1]
        self.previous_start = previous_start
        try:
            self.proc = subprocess.Popen(
                command,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                start_new_session=os.name == "posix",
            )
        except OSError as exc:
            raise InfrastructureError("cannot launch agent transport") from exc
        self._process_group = self.proc.pid if os.name == "posix" else None
        self.queue = queue.Queue(maxsize=2)
        self.failure = None
        self._budget_lock = threading.RLock()
        self.stdout_bytes = self.stderr_bytes = 0
        self.stdout_limit = stdout_limit
        self.stderr_data = bytearray()
        self.stderr_truncated = False
        self.stderr_tail = b""
        self.closed = False
        self.threads = [threading.Thread(target=self._read, daemon=True), threading.Thread(target=self._read_stderr, daemon=True)]
        for thread in self.threads:
            thread.start()

    def _read(self):
        pending = bytearray()
        try:
            while True:
                block = self.proc.stdout.read(8192)
                if not block:
                    if pending:
                        raise ValueError("unterminated protocol line")
                    if (
                        self.command[:2] == ["docker", "run"]
                        and self.proc.wait(timeout=2) == 125
                    ):
                        raise InfrastructureError(
                            "Docker failed to create/start the container"
                        )
                    if self.command[:2] == ["docker", "start"] and self.proc.wait(timeout=2) != 0:
                        state = self.container_state()
                        if state.get("Error") or state.get("StartedAt") == self.previous_start:
                            raise InfrastructureError("Docker failed to restart the container")
                    raise RuntimeError("agent exited")
                with self._budget_lock:
                    self.stdout_bytes += len(block)
                    if self.stdout_bytes > self.stdout_limit:
                        raise ValueError("stdout budget exceeded")
                pending.extend(block)
                while b"\n" in pending:
                    end = pending.index(b"\n")
                    if end > protocol.MAX_PROTOCOL_LINE:
                        raise ValueError("oversized stdout line")
                    line = bytes(pending[:end])
                    del pending[: end + 1]
                    try:
                        self.queue.put_nowait(line)
                    except queue.Full:
                        raise ValueError("unsolicited stdout flood")
                if len(pending) > protocol.MAX_PROTOCOL_LINE:
                    raise ValueError("oversized stdout line")
        except Exception as exc:  # noqa: BLE001 - isolate agent/transport faults and clean all sessions
            self._record_failure(exc)

    def _read_stderr(self):
        while True:
            block = self.proc.stderr.read(8192)
            if not block:
                return
            with self._budget_lock:
                self.stderr_bytes += len(block)
                self.stderr_tail = (self.stderr_tail + block)[-4096:]
                if any(marker in self.stderr_tail.lower() for marker in
                       (b"cuda error", b"cuda out of memory", b"device-side assert", b"gpu has fallen off", b"driver shutting down")):
                    self._record_failure(InfrastructureError("CUDA/driver error; stop event and inspect GPU health"))
                    return
                remaining = max(0, protocol.MAX_STDERR_PER_GAME - len(self.stderr_data))
                self.stderr_data.extend(block[:remaining])
                self.stderr_truncated |= len(block) > remaining
                if self.stderr_bytes > protocol.MAX_STDERR_PER_GAME:
                    self._record_failure(ValueError("stderr budget exceeded"))
                    return

    def _record_failure(self, error):
        # EOF and stderr readers can fail together. Never downgrade a driver
        # or Docker infrastructure failure into a recoverable participant fault.
        with self._budget_lock:
            if not isinstance(self.failure, InfrastructureError) or isinstance(error, InfrastructureError):
                self.failure = error

    def send(self, message, timeout=5.0):
        try:
            data = (protocol.dumps_line(message) + "\n").encode("utf-8")
        except (ValueError, RecursionError) as exc:
            raise InfrastructureError(
                "organizer request exceeds protocol contract"
            ) from exc
        done = threading.Event()
        errors = []

        def write():
            try:
                view = memoryview(data)
                while view:
                    count = self.proc.stdin.write(view)
                    if not count:
                        raise BrokenPipeError("agent stdin closed")
                    view = view[count:]
            except Exception as exc:  # noqa: BLE001 - isolate agent/transport faults and clean all sessions
                errors.append(exc)
            finally:
                done.set()

        threading.Thread(target=write, daemon=True).start()
        deadline = time.monotonic() + timeout
        while not done.wait(min(.05, max(0, deadline - time.monotonic()))):
            if self.cancel is not None and self.cancel.is_set():
                raise Cancelled("request cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError("agent request write deadline exceeded")
        if errors:
            raise errors[0]

    def receive(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            if self.cancel is not None and self.cancel.is_set():
                raise Cancelled("response cancelled")
            # Drain a valid final reply even if the process exited after it.
            if self.failure and (self.queue.empty() or not isinstance(self.failure, RuntimeError) or isinstance(self.failure, InfrastructureError)):
                raise self.failure
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("agent response deadline exceeded")
            try:
                line = self.queue.get(timeout=min(remaining, 0.05))
                break
            except queue.Empty:
                continue
        value, error = protocol.parse_line(line)
        if error or not isinstance(value, dict):
            raise ValueError(error or "response is not an object")
        return value

    def request(self, message, timeout):
        deadline = time.monotonic() + timeout
        if not self.queue.empty():
            raise ValueError("unsolicited response before request")
        self.send(message, timeout)
        return self.receive(max(0, deadline - time.monotonic()))

    def reusable(self):
        return (not self.closed and self.proc.poll() is None
                and self.failure is None and self.queue.empty())

    def begin_game(self, stdout_limit, cancel):
        """Reset per-game transport budgets without hiding a process failure."""
        if not self.reusable():
            raise RuntimeError("agent execution is not reusable")
        with self._budget_lock:
            self.stdout_limit = stdout_limit
            self.stdout_bytes = self.stderr_bytes = 0
            self.stderr_data.clear()
            self.stderr_tail = b""
            self.stderr_truncated = False
        self.cancel = cancel

    def container_state(self):
        try:
            result = subprocess.run(
                ["docker", "inspect", "--format", "{{json .State}}", self.container_name],
                capture_output=True, timeout=5, check=False,
            )
            if result.returncode:
                raise InfrastructureError("retained container is unavailable")
            return json.loads(result.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            raise InfrastructureError("retained container state is unavailable") from exc

    def can_restart_container(self):
        return (not self.closed and self.retained_container and self.container_name is not None
                and (self.failure is None or
                     (isinstance(self.failure, RuntimeError) and str(self.failure) == "agent exited"))
                and (self.proc.poll() is not None or
                     (isinstance(self.failure, RuntimeError) and str(self.failure) == "agent exited")))

    def restart_container(self, stdout_limit, cancel):
        """Attach to a new entrypoint execution in the same stopped container."""
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired as exc:
            raise InfrastructureError("exited agent attachment did not finish") from exc
        state = self.container_state()
        if state.get("Running"):
            raise InfrastructureError("agent attachment exited while its container is running")
        self._close_process()
        # Keep the old object's container cleanup ownership until construction
        # succeeds, so a failed docker start cannot leave an unowned container.
        replacement = AgentProcess(
            ["docker", "start", "--attach", "--interactive", self.container_name],
            stdout_limit=stdout_limit, cancel=cancel, retained_container=True,
            container_name=self.container_name, previous_start=state.get("StartedAt"),
        )
        self.closed = True
        return replacement

    def close(self):
        if self.closed:
            return
        self.closed = True
        # Kill the container itself, not merely its attached Docker client.
        if self.container_name is not None:
            name = self.container_name
            try:
                deadline = time.monotonic() + 10
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise CleanupError(
                            "container removal remained in progress past cleanup deadline"
                        )
                    result = subprocess.run(
                        ["docker", "rm", "-f", name],
                        capture_output=True,
                        timeout=remaining,
                        check=False,
                    )
                    if not result.returncode or b"No such container" in result.stderr:
                        break
                    # --rm may race this explicit cleanup after a valid done reply.
                    # Release resources only after removal succeeds or absence is confirmed.
                    if (
                        b"removal of container" in result.stderr
                        and b"is already in progress" in result.stderr
                    ):
                        time.sleep(min(0.05, max(0, deadline - time.monotonic())))
                        continue
                    raise CleanupError(
                        "container cleanup failed: "
                        + result.stderr.decode("utf-8", errors="replace")[:300]
                    )
            except subprocess.TimeoutExpired as exc:
                raise CleanupError("container cleanup timed out") from exc
            except OSError as exc:
                raise CleanupError("container cleanup transport unavailable") from exc
            finally:
                self._close_process()
        else:
            self._close_process()

    def _close_process(self):
        try:
            self._reap_process()
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            raise CleanupError("transport/child process cleanup was not confirmed") from exc

    def _reap_process(self):
        if getattr(self, "_process_group", None) is not None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self._process_group, sig)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    if self.proc.poll() is None:
                        self.proc.send_signal(sig)
                if sig == signal.SIGTERM:
                    try:
                        self.proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
            self.proc.wait(timeout=2)
        elif self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
        for thread in self.threads:
            thread.join(timeout=2)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass

    def diagnostics(self):
        return {
            "stdout_bytes": self.stdout_bytes,
            "stderr_bytes": self.stderr_bytes,
            "stderr_truncated": self.stderr_truncated,
        }


class Cancelled(InfrastructureError):
    """Interrupted games are never accepted or scored."""


class PersistentAgentPool:
    """Own a table's containers and reservations until confirmed cleanup."""

    def __init__(self):
        self.processes = {}
        self.submissions = {}
        self.commands = {}
        self.resource_pool = None
        self.resource_token = None
        self.cleanup_failed = False
        self.lock = threading.Lock()

    def close(self):
        uncertain = self.cleanup_failed
        errors = []
        for seat, process in list(self.processes.items()):
            self.processes.pop(seat, None)
            try:
                process.close()
            except BaseException as exc:
                errors.append(str(exc))
        if errors or uncertain:
            self.cleanup_failed = True
            error = CleanupError("; ".join(errors) or "persistent table has uncertain cleanup")
            if self.resource_token is not None:
                self.resource_pool.quarantine(self.resource_token, error)
            raise error
        if self.resource_token is not None:
            self.resource_pool.release(self.resource_token)
        self.resource_token = None
        self.submissions.clear()
        self.commands.clear()


def run_commands(commands, seed=None, config=None, timeout=5., init_timeout=60.,
                 game_id=None, max_restarts=2, match_timeout=600.,
                 stdout_limit=64 * 1024**2, admission=None, cancel=None,
                 trusted_development=False, persistent_pool=None):
    """UNO lifecycle with bounded retries; only participant failures use fallback."""
    import uuid
    from .agent_session import apply_fallback_keep, build_outcome
    config = config or engine.GameConfig()
    if set(commands) != set(range(config.players)):
        raise ValueError("commands must provide all configured seats")
    if not trusted_development and any(cmd[:2] != ["docker", "run"] for cmd in commands.values()):
        raise ValueError("subprocess agents require trusted_development=True")
    if (any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (timeout, init_timeout, match_timeout))
            or type(max_restarts) is not int or max_restarts < 0
            or type(stdout_limit) is not int or stdout_limit <= 0):
        raise ValueError("invalid runtime limits")
    game_id = game_id or uuid.uuid4().hex
    state = engine.new_game(config, seed)
    processes = persistent_pool.processes if persistent_pool is not None else {}
    checkpoints, diagnostics = dict.fromkeys(commands), {}
    diagnostics["execution_start_ns"] = time.time_ns()
    attempts, fallbacks = dict.fromkeys(commands, 0), dict.fromkeys(commands, 0)
    latencies = {s: [] for s in commands}
    faults, trace = [], []
    counter = 0
    deadline = time.monotonic() + match_timeout

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise Cancelled("execution cancelled")
        if time.monotonic() >= deadline:
            raise InfrastructureError("match wall deadline exceeded; result not accepted")

    def rid():
        nonlocal counter
        counter += 1
        return protocol.make_request_id(game_id, counter)

    def stop(seat):
        process = processes.pop(seat, None)
        if process:
            diagnostics.setdefault(str(seat), []).append(process.diagnostics())
            process.close()

    def fault(seat, phase, exc):
        if commands[seat][:2] == ["docker", "run"]:
            try:
                health = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                                        capture_output=True, timeout=5, check=False)
                if health.returncode:
                    raise InfrastructureError("Docker daemon unhealthy during participant fault")
            except (OSError, subprocess.TimeoutExpired) as error:
                raise InfrastructureError("Docker health unavailable during participant fault") from error
        faults.append({"seat": seat, "phase": phase, "reason": type(exc).__name__, "detail": str(exc)[:300]})
        stop(seat)

    def exchange(seat, msg, kind, seconds, legal=None):
        check_cancel()
        reply = processes[seat].request(msg, min(seconds, max(0., deadline - time.monotonic())))
        error = protocol.validate_agent_response(reply, kind, msg["request_id"], legal)
        if error:
            raise ValueError(error)
        return reply

    def start(seat, remaining=None):
        attempts[seat] += 1
        started = time.monotonic()
        budget = min(init_timeout, remaining if remaining is not None else init_timeout, max(0., deadline - started))
        process = processes.get(seat)
        restart = None
        if process is not None and isinstance(process.failure, InfrastructureError):
            raise process.failure
        if process is not None and not process.reusable():
            if process.can_restart_container():
                restart = process
            else:
                stop(seat)
            process = None
        if process is not None:
            try:
                process.begin_game(stdout_limit, cancel)
                reply = exchange(seat, protocol.build_initialize(game_id, seat, rid(), config.max_turns, config=config.to_dict()),
                                 "ready", max(0., budget - (time.monotonic() - started)))
            except (BrokenPipeError, RuntimeError) as exc:
                # Legacy agents may send done and then exit. Their Docker
                # attachment can look alive briefly while CUDA shuts down.
                # Retry that boundary once as a normal cold initialization.
                if isinstance(process.failure, InfrastructureError):
                    raise process.failure
                if isinstance(exc, InfrastructureError) or (not isinstance(exc, BrokenPipeError) and str(exc) not in ("agent exited", "agent execution is not reusable")):
                    raise
                if process.retained_container and process.container_name is not None:
                    restart = process
                else:
                    stop(seat)
                process = None
            else:
                diagnostics.setdefault("reused_seats", []).append(seat)
                if checkpoints[seat] is None:
                    checkpoints[seat] = reply.get("agent_state")
                return
        # Warm initialize performs a new game handshake without launching an
        # execution. Only cold process creation uses the global startup gate.
        with admission.startup(max(0., budget - (time.monotonic() - started))) if admission and process is None else nullcontext():
            check_cancel()
            if restart is not None:
                processes[seat] = restart.restart_container(stdout_limit, cancel)
                diagnostics.setdefault("restarted_container_seats", []).append(seat)
            elif process is None:
                processes[seat] = AgentProcess(commands[seat], stdout_limit=stdout_limit, cancel=cancel,
                                              retained_container=persistent_pool is not None)
            reply = exchange(seat, protocol.build_initialize(game_id, seat, rid(), config.max_turns, config=config.to_dict()),
                             "ready", max(0., budget - (time.monotonic() - started)))
            if checkpoints[seat] is None:
                checkpoints[seat] = reply.get("agent_state")

    completed = False
    try:
        # All table reservations have been made before the first process exists.
        for seat in commands:
            try:
                start(seat)
            except InfrastructureError:
                raise
            except (ValueError, TimeoutError, RuntimeError, BrokenPipeError) as exc:
                fault(seat, "initialize", exc)
        while state.outcome is None:
            check_cancel()
            seat = state.current_seat
            phase = state.phase
            action = None
            started = time.monotonic()
            if attempts[seat] <= max_restarts or seat in processes:
                try:
                    if seat not in processes:
                        start(seat, timeout)
                    obs = engine.observe(state, seat)
                    legal = engine.legal_actions(state)
                    msg = protocol.build_act(game_id, rid(), obs, checkpoints[seat])
                    try:
                        size = len(protocol.dumps_line(msg).encode())
                    except (ValueError, TypeError, RecursionError) as exc:
                        raise InfrastructureError("organizer observation exceeds protocol contract") from exc
                    diagnostics.setdefault("max_request_bytes", 0)
                    diagnostics["max_request_bytes"] = max(size, diagnostics["max_request_bytes"])
                    if size > protocol.MAX_PROTOCOL_LINE * .8:
                        logging.getLogger(__name__).warning("UNO observation nearing protocol limit: %s bytes", size)
                    reply = exchange(seat, msg, "action", max(0., timeout - (time.monotonic() - started)),
                                     {a["action_id"] for a in obs["legal_actions"]})
                    action = legal[int(reply["action_id"][1:])]
                    if reply.get("agent_state") is not None:
                        checkpoints[seat] = reply["agent_state"]
                except InfrastructureError:
                    raise
                except (ValueError, TimeoutError, RuntimeError, BrokenPipeError) as exc:
                    fault(seat, phase, exc)
                finally:
                    latencies[seat].append(time.monotonic() - started)
            fallback = action is None
            if fallback:
                fallbacks[seat] += 1
                action = engine.fallback_action(state)
            trace.append({"seat": seat, "phase": phase, "action": action.to_dict(), "fallback": fallback})
            transition = engine.step(state, action)
            if not transition.ok:
                raise InfrastructureError("engine rejected a validated action")
            apply_fallback_keep(state, action, transition, fallback_used=fallback)
        for seat in list(processes):
            try:
                exchange(seat, protocol.build_game_over(game_id, rid(), build_outcome(state), engine.observe(state, seat)), "done", timeout)
            except InfrastructureError:
                raise
            except (ValueError, TimeoutError, RuntimeError, BrokenPipeError) as exc:
                fault(seat, "FINISHED", exc)
        completed = True
    finally:
        errors = []
        asynchronous_failure = None
        for seat in list(processes):
            if isinstance(processes[seat].failure, InfrastructureError):
                asynchronous_failure = processes[seat].failure
                completed = False
            if completed and persistent_pool is not None and (processes[seat].reusable() or processes[seat].can_restart_container()):
                diagnostics.setdefault(str(seat), []).append(processes[seat].diagnostics())
                continue
            try:
                stop(seat)
            except BaseException as exc:
                errors.append(str(exc))
        if errors:
            if persistent_pool is not None:
                persistent_pool.cleanup_failed = True
            raise CleanupError("; ".join(errors))
        if asynchronous_failure is not None:
            raise asynchronous_failure
    diagnostics["execution_end_ns"] = time.time_ns()
    return RunnerResult(state, fallbacks, faults, latencies, trace, diagnostics, checkpoints)

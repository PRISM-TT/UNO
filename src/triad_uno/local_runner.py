"""Local subprocess runner: play protocol agents against in-process baselines.

This is the development precursor of the Phase 3 container match worker. It
speaks the same newline-JSON protocol (initialize → act* → game_over) over a
subprocess's stdio, enforces request-id matching, legal-action checks, the
1 MiB checkpoint bound, and decision timeouts, and applies the deterministic
``a0`` fallback on any fault. Crashed/timed-out agents are respawned on their
next decision with the last accepted checkpoint — the same restart path the
production evaluator uses.
"""

from __future__ import annotations

import os
import queue
import select
import signal
import subprocess
import threading
import time

from . import engine, protocol
from .engine import EngineAction, GameConfig, GameState

OUTPUT_LIMIT = object()
MAX_QUEUED_LINES = 64
READ_CHUNK = 8192


def _write_with_deadline(stream, payload: bytes, deadline: float | None) -> str | None:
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
                if not writable:
                    return "timeout"
                offset += os.write(fd, payload[offset:])
            except BlockingIOError:
                continue
            except (BrokenPipeError, OSError, ValueError):
                return "process pipe broken"
    finally:
        try:
            os.set_blocking(fd, was_blocking)
        except OSError:
            pass
    return None

KEEP = object()  # sentinel: checkpoint unchanged


class ProcAgent:
    """One agent subprocess within one game."""

    def __init__(self, cmd: list[str], game_id: str, seat: int,
                 cwd=None, env: dict[str, str] | None = None):
        self.cmd = cmd
        self.game_id = game_id
        self.seat = seat
        self.cwd = cwd
        self.env = env
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue(maxsize=MAX_QUEUED_LINES)
        self._stderr_buf = bytearray()
        self._reader: threading.Thread | None = None
        self._drainer: threading.Thread | None = None
        self.alive = False

    # -- lifecycle ------------------------------------------------------

    def spawn(self, request_id: str, max_turns: int,
              timeout: float, deadline: float | None = None) -> tuple[object, str | None]:
        """Start the process and run the initialize handshake.

        Returns (checkpoint-or-KEEP, fault-or-None).
        """
        self._cleanup()
        self._lines = queue.Queue(maxsize=MAX_QUEUED_LINES)
        try:
            self.proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1,
                cwd=self.cwd, env=self.env, start_new_session=True)
        except OSError as exc:
            return KEEP, f"spawn failed: {exc.strerror or exc}"
        self.alive = True
        assert self.proc.stdout is not None and self.proc.stderr is not None
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self._drainer = threading.Thread(target=self._drain_stderr, daemon=True)
        self._drainer.start()
        msg = protocol.build_initialize(self.game_id, self.seat, request_id, max_turns)
        deadline = deadline if deadline is not None else time.monotonic() + timeout
        err = self._send(msg, deadline=deadline)
        if err is not None:
            self.kill()
            return KEEP, err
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
        """Send one act; returns (action_id|None, checkpoint|KEEP, fault|None, latency)."""
        if not self.alive:
            return None, KEEP, "process not alive", 0.0
        msg = protocol.build_act(game_id, request_id, observation, checkpoint)
        t0 = started_at if started_at is not None else time.monotonic()
        deadline = deadline if deadline is not None else t0 + timeout
        err = self._send(msg, deadline=deadline)
        if err is not None:
            self.kill()
            return None, KEEP, err, time.monotonic() - t0
        reply, fault = self._recv(deadline=deadline)
        latency = time.monotonic() - t0
        if fault is not None:
            self.kill()
            return None, KEEP, fault, latency
        rerr = protocol.validate_agent_response(reply, "action", request_id, legal_ids)
        if rerr is not None:
            self.kill()
            return None, KEEP, rerr, latency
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
        # Validate type AND request id: a stale/late 'done' from a previous
        # request must not count as acknowledgement.
        if (fault is not None or not isinstance(reply, dict)
                or protocol.validate_agent_response(reply, "done", request_id) is not None):
            self.kill()

    def kill(self) -> None:
        self.alive = False
        self._cleanup()

    @property
    def stderr_text(self) -> str:
        return bytes(self._stderr_buf[-65536:]).decode("utf-8", "replace")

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
        if raw is None:  # EOF sentinel from reader
            return None, "process exited"
        if raw is OUTPUT_LIMIT:
            return None, "response exceeds line limit"
        return protocol.parse_line(raw)

    def _read_loop(self) -> None:
        proc = self.proc
        out = proc.stdout if proc is not None else None
        # Bind the queue at thread start: if this object is ever respawned,
        # a late line from the old process must not leak into the new queue.
        # (In practice ensure_spawn() creates a fresh ProcAgent per restart,
        # so this is defense-in-depth for the no-overlap guarantee.)
        q = self._lines
        if out is None:
            q.put_nowait(None)
            return
        pending = b""
        def enqueue(item) -> bool:
            try:
                q.put_nowait(item)
                return True
            except queue.Full:
                try:
                    q.put_nowait(OUTPUT_LIMIT)
                except queue.Full:
                    pass
                return False
        try:
            while True:
                chunk = os.read(out.fileno(), READ_CHUNK)
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", "replace")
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
                enqueue(pending)
        finally:
            try:
                q.put_nowait(None)
            except queue.Full:
                pass

    def _drain_stderr(self) -> None:
        proc = self.proc
        err = proc.stderr if proc is not None else None
        if err is None:
            return
        try:
            while True:
                chunk = err.read(65536)
                if not chunk:
                    break
                data = chunk if isinstance(chunk, bytes) else chunk.encode("utf-8", "replace")
                self._stderr_buf.extend(data)
                if len(self._stderr_buf) > protocol.MAX_STDERR_PER_GAME:
                    del self._stderr_buf[:len(self._stderr_buf) - protocol.MAX_STDERR_PER_GAME]
        except (OSError, ValueError):
            pass

    def _cleanup(self) -> None:
        proc, self.proc = self.proc, None
        reader, self._reader = self._reader, None
        drainer, self._drainer = self._drainer, None
        if proc is None:
            return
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
                pass
            except subprocess.TimeoutExpired:
                pass
        # Reap IO threads so repeated timeouts cannot accumulate live
        # readers holding fds (cleanup-releases-resources guarantee).
        for t in (reader, drainer):
            if t is not None and t.is_alive():
                t.join(timeout=1)


def _baseline_action_id(state: GameState, seat: int, agent) -> EngineAction:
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


def run_protocol_game(seed: int, agent_cmds: dict[int, list[str]],
                      baselines: dict[int, object] | list,
                      config: GameConfig | None = None,
                      timeout: float = 5.0, init_timeout: float = 20.0,
                      game_id: str | None = None,
                      chaos_kill: dict[int, list[int]] | None = None,
                      cwd=None, env: dict[str, str] | None = None,
                      ) -> tuple[GameState, dict]:
    """Run one game mixing subprocess protocol agents and in-process baselines.

    ``agent_cmds`` maps seat → argv. ``baselines`` covers the other seats
    (dict seat → agent or list of 4 with None for subprocess seats).
    ``chaos_kill`` maps seat → list of per-seat decision numbers at which to
    kill the process before deciding (restart-path testing).
    """
    config = config or GameConfig()
    game_id = game_id or f"g{seed}"
    if not isinstance(baselines, dict):
        baselines = {i: a for i, a in enumerate(baselines) if a is not None}
    state = engine.new_game(config, seed)
    procs: dict[int, ProcAgent] = {}
    checkpoints: dict[int, object] = {}
    fallbacks: dict[int, int] = {s: 0 for s in range(4)}
    restarts: dict[int, int] = {s: 0 for s in range(4)}
    faults: list[dict] = []
    latencies: dict[int, list[float]] = {s: [] for s in range(4)}
    decisions_seen: dict[int, int] = {s: 0 for s in range(4)}
    chaos_kill = chaos_kill or {}
    req_counter = 0

    def next_rid() -> str:
        nonlocal req_counter
        req_counter += 1
        return protocol.make_request_id(game_id, req_counter)

    def ensure_spawn(seat: int, *, deadline: float | None = None) -> bool:
        if seat in procs and procs[seat].alive:
            return True
        proc = ProcAgent(agent_cmds[seat], game_id, seat, cwd=cwd, env=env)
        procs[seat] = proc
        spawn_timeout = init_timeout if deadline is None else max(0.0, deadline - time.monotonic())
        cp, fault = proc.spawn(next_rid(), config.max_turns, spawn_timeout, deadline=deadline)
        if fault is not None:
            faults.append({"seat": seat, "stage": "initialize", "error": fault})
            return False
        if cp is not KEEP:
            checkpoints[seat] = cp
        return True

    # initial handshakes (sequential to bound memory spikes)
    for seat in agent_cmds:
        if not ensure_spawn(seat):
            faults.append({"seat": seat, "stage": "initialize-retry",
                           "error": "will retry on first decision"})

    steps = 0
    while state.phase != engine.FINISHED:
        steps += 1
        if steps > 100_000:
            raise RuntimeError("protocol runner step guard tripped")
        seat = state.current_seat
        obs = engine.observe(state, seat)
        legal_ids = {a["action_id"] for a in obs["legal_actions"]}
        action: EngineAction | None = None
        fallback_used = False
        if seat in agent_cmds:
            decision_started = time.monotonic()
            decision_deadline = decision_started + timeout
            decisions_seen[seat] += 1
            if decisions_seen[seat] in (chaos_kill.get(seat) or []):
                if seat in procs:
                    procs[seat].kill()
                faults.append({"seat": seat, "stage": "chaos-kill", "error": "injected crash"})
            proc = procs.get(seat)
            if proc is None or not proc.alive:
                restarts[seat] += 1
                if not ensure_spawn(seat, deadline=decision_deadline):
                    action = engine.fallback_action(state)
                    fallbacks[seat] += 1
                    fallback_used = True
                    faults.append({"seat": seat, "stage": "respawn-failed",
                                   "error": "handshake failed"})
                else:
                    proc = procs[seat]
            cp = checkpoints.get(seat)
            if action is None:
                aid, new_cp, fault, latency = proc.request_act(
                    obs, cp, next_rid(), legal_ids, timeout, game_id,
                    deadline=decision_deadline, started_at=decision_started)
            else:
                aid, new_cp, fault, latency = None, KEEP, None, time.monotonic() - decision_started
            latencies[seat].append(latency)
            if action is not None:
                pass
            elif fault is not None:
                fallbacks[seat] += 1
                fallback_used = True
                faults.append({"seat": seat, "stage": "act", "error": fault})
                action = engine.fallback_action(state)
            else:
                assert aid is not None
                action = engine.engine_action_from_id(state, seat, aid)
                assert action is not None  # validated legal
                if new_cp is not KEEP:
                    checkpoints[seat] = new_cp
        else:
            action = _baseline_action_id(state, seat, baselines[seat])
        assert action is not None
        tr = engine.step(state, action)
        assert tr.ok, f"runner produced invalid action: {tr.error}"
        if fallback_used and action.type == "draw" and state.phase == engine.AFTER_DRAW:
            kept = engine.step(state, EngineAction(type="keep"))
            assert kept.ok, f"fallback keep failed: {kept.error}"

    outcome = {
        "placements": list(state.outcome.placements if state.outcome else []),
        "is_draw": bool(state.outcome.is_draw) if state.outcome else True,
        "unfinished": list(state.outcome.unfinished if state.outcome else []),
        "reason": state.outcome.reason if state.outcome else "unknown",
    }
    for seat, proc in procs.items():
        if proc.alive:
            proc.notify_game_over(outcome, engine.observe(state, seat), next_rid(), game_id)
            proc.kill()
    info = {
        "game_id": game_id,
        "outcome": outcome,
        "turns": state.turn_count,
        "fallbacks": fallbacks,
        "restarts": restarts,
        "faults": faults,
        "latencies": latencies,
        "decisions": decisions_seen,
        "checkpoints": {s: checkpoints.get(s) for s in agent_cmds},
        "stderrs": {s: (procs[s].stderr_text if s in procs else "") for s in agent_cmds},
    }
    return state, info

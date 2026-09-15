"""Local subprocess runner: play protocol agents against in-process baselines.

This is the development precursor of the Phase 3 container match worker. It
speaks the same newline-JSON protocol (initialize → act* → game_over) over a
subprocess's stdio, enforces request-id matching, legal-action checks, the
1 MiB checkpoint bound, and decision timeouts, and applies the deterministic
``a0`` fallback on any fault. Crashed/timed-out agents are respawned on their
next decision with the last accepted checkpoint — the same restart path the
production evaluator uses.

Session I/O lives in :mod:`triad_uno.agent_session`; this module only owns
the local game loop (mixed subprocess + in-process seats).
"""

from __future__ import annotations

import time
from typing import Any

from . import engine
from .agent_session import (
    BaselineAgent,
    CwdType,
    EnvType,
    GameStats,
    ProcSession,
    baseline_action,
    build_outcome,
    drive_game,
    record_spawn_result,
    run_initial_handshakes,
)
from .engine import EngineAction, GameConfig, GameState

__all__ = ["ProcAgent", "run_protocol_game"]


class ProcAgent(ProcSession):
    """One agent subprocess within one game (local text-mode session)."""

    def __init__(
        self,
        cmd: list[str],
        game_id: str,
        seat: int,
        cwd: CwdType = None,
        env: EnvType = None,
    ) -> None:
        """Create (but do not start) a local subprocess agent."""
        super().__init__(cmd, game_id, seat, backend="subprocess", cwd=cwd, env=env)


def _baseline_action_id(state: GameState, seat: int, agent: BaselineAgent) -> EngineAction:
    """Select a baseline action for one seat (thin compat wrapper)."""
    return baseline_action(state, seat, agent)


def run_protocol_game(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    seed: int,
    agent_cmds: dict[int, list[str]],
    baselines: dict[int, BaselineAgent] | list[BaselineAgent | None],
    config: GameConfig | None = None,
    timeout: float = 5.0,
    init_timeout: float = 20.0,
    game_id: str | None = None,
    chaos_kill: dict[int, list[int]] | None = None,
    cwd: CwdType = None,
    env: EnvType = None,
    agent_cwds: dict[int, CwdType] | None = None,
    agent_envs: dict[int, EnvType] | None = None,
) -> tuple[GameState, dict[str, Any]]:
    """Run one game mixing subprocess protocol agents and in-process baselines.

    ``agent_cmds`` maps seat → argv. ``baselines`` covers the other seats
    (dict seat → agent or list of 4 with None for subprocess seats).
    ``chaos_kill`` maps seat → list of per-seat decision numbers at which to
    kill the process before deciding (restart-path testing).
    ``agent_cwds``/``agent_envs`` optionally override ``cwd``/``env`` per
    seat, so submissions that load relative configuration or weights run
    from their own directory even when the harness runs elsewhere.
    """
    config = config or GameConfig()
    game_id = game_id or f"g{seed}"
    baseline_map: dict[int, BaselineAgent]
    if isinstance(baselines, dict):
        baseline_map = baselines
    else:
        baseline_map = {i: a for i, a in enumerate(baselines) if a is not None}
    state = engine.new_game(config, seed)
    procs: dict[int, ProcSession] = {}
    stats = GameStats()
    chaos: dict[int, list[int]] = chaos_kill or {}

    def ensure_spawn(seat: int, deadline: float | None = None) -> bool:
        """Ensure a live process for one seat; return False on fault."""
        if seat in procs and procs[seat].alive:
            return True
        seat_cwd = agent_cwds.get(seat, cwd) if agent_cwds else cwd
        seat_env = agent_envs.get(seat, env) if agent_envs else env
        proc = ProcAgent(agent_cmds[seat], game_id, seat, cwd=seat_cwd, env=seat_env)
        procs[seat] = proc
        spawn_timeout = init_timeout if deadline is None else max(0.0, deadline - time.monotonic())
        checkpoint, fault = proc.spawn(
            stats.next_rid(game_id), config.max_turns, spawn_timeout, deadline=deadline
        )
        return record_spawn_result(stats, seat, checkpoint, fault)

    def baseline_fn(game_state: GameState, seat: int) -> tuple[EngineAction, bool]:
        """Select a baseline action; baselines never count as fallbacks here."""
        return _baseline_action_id(game_state, seat, baseline_map[seat]), False

    run_initial_handshakes(set(agent_cmds), ensure_spawn, stats)

    drive_game(
        state,
        game_id,
        set(agent_cmds),
        procs,
        stats,
        timeout,
        ensure_spawn,
        baseline_fn,
        chaos,
        guard_message="protocol runner step guard tripped",
    )

    outcome = build_outcome(state)
    for seat, proc in procs.items():
        if proc.alive:
            proc.notify_game_over(
                outcome, engine.observe(state, seat), stats.next_rid(game_id), game_id
            )
            proc.kill()
    info = {
        "game_id": game_id,
        "outcome": outcome,
        "turns": state.turn_count,
        "fallbacks": stats.fallbacks,
        "restarts": stats.restarts,
        "faults": stats.faults,
        "latencies": stats.latencies,
        "decisions": stats.decisions,
        "checkpoints": {s: stats.checkpoints.get(s) for s in agent_cmds},
        "stderrs": {s: (procs[s].stderr_text if s in procs else "") for s in agent_cmds},
    }
    return state, info

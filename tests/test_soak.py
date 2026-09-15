"""Soak + reproducibility: 10k seeded games, conservation, replay identity."""

from __future__ import annotations

from typing import TYPE_CHECKING

from triad_uno import engine
from triad_uno.baselines import HeuristicAgent, RandomAgent
from triad_uno.engine import GameConfig, GameState
from triad_uno.simulator import replay_actions, run_game

if TYPE_CHECKING:
    from triad_uno.agent_session import BaselineAgent


def _check_outcome(final: GameState) -> None:
    """Assert the shared end-of-game invariants for one finished game."""
    assert engine.total_cards(final) == 108
    assert final.phase == engine.FINISHED
    assert final.outcome is not None
    if final.outcome.is_draw:
        assert final.turn_count >= final.config.max_turns or len(final.outcome.placements) > 0
    else:
        assert final.outcome.placements is not None
        assert sorted(final.outcome.placements) == [0, 1, 2, 3]
        assert final.outcome.reason == "all_placed"


def test_10k_seeded_games_no_invariant_failures() -> None:
    """Ten thousand seeded games preserve deck conservation and outcomes."""
    cfg = GameConfig()
    for seed in range(10_000):
        agents: list[BaselineAgent] = [
            HeuristicAgent(seed * 4 + i) if i % 2 else RandomAgent(seed * 4 + i) for i in range(4)
        ]
        final, _, _ = run_game(seed, agents, cfg)
        assert engine.total_cards(final) == 108
        assert final.phase == engine.FINISHED
        o = final.outcome
        assert o is not None
        if not o.is_draw:
            assert sorted(o.placements) == [0, 1, 2, 3]
        else:
            assert o.reason in ("turn_limit_empty", "turn_limit_partial")


def test_recorded_actions_reproduce_identical_transitions() -> None:
    """Replaying a recorded action log yields the identical final state."""
    for seed in (0, 1, 42, 777, 9999):
        agents: list[BaselineAgent] = [HeuristicAgent(seed + i) for i in range(4)]
        final, action_log, _ = run_game(seed, agents, GameConfig())
        replayed = replay_actions(seed, action_log, GameConfig())
        assert engine.state_snapshot_key(replayed) == engine.state_snapshot_key(final)
        assert final.outcome is not None
        assert replayed.outcome is not None
        assert replayed.outcome.placements == final.outcome.placements
        assert replayed.outcome.is_draw == final.outcome.is_draw
        assert replayed.turn_count == final.turn_count

"""Scheduler blocks + scoring math tests."""

from __future__ import annotations

import pytest

from triad_uno import scoring
from triad_uno.scheduler import ScheduledGame, audit_schedule, generate_schedule


def test_schedule_blocks_equal_appearances_and_seats() -> None:
    """Schedule blocks keep appearances and seat rotations balanced."""
    teams = [f"team{i}" for i in range(8)]
    games = generate_schedule(teams, 8, seed=7, eval_id="e1")
    assert len(games) == 8 * 8 // 4
    audit = audit_schedule(games, teams, 8)
    assert audit["games"] == 16
    assert audit["blocks"] == 4
    # Rotation: each block's four games share one group and one seed.
    by_block: dict[str, list[ScheduledGame]] = {}
    for g in games:
        by_block.setdefault(g.block_id, []).append(g)
    for gs in by_block.values():
        assert len(gs) == 4
        assert len({g.seed for g in gs}) == 1
        seat_sets = [set(g.seats) for g in gs]
        assert all(s == seat_sets[0] for s in seat_sets)
        for t in seat_sets[0]:
            assert sorted(g.seats.index(t) for g in gs) == [0, 1, 2, 3]


def test_schedule_rejects_bad_inputs() -> None:
    """The scheduler rejects too-few teams and non-multiple appearances."""
    with pytest.raises(ValueError, match="at least 4 teams"):
        generate_schedule(["a", "b", "c"], 4, seed=1)
    with pytest.raises(ValueError, match="multiple of 4"):
        generate_schedule(["a", "b", "c", "d"], 6, seed=1)


def test_scoring_points_draws_and_shared_rank() -> None:
    """Scoring awards placement points, draws, and shared ranks correctly."""
    seats = ["a", "b", "c", "d"]
    assert scoring.points_for_game(
        {"placements": [0, 1, 2, 3], "is_draw": False, "unfinished": []}, seats
    ) == {"a": 5.0, "b": 3.0, "c": 2.0, "d": 1.0}
    assert scoring.points_for_game(
        {"placements": [], "is_draw": True, "unfinished": [0, 1, 2, 3]}, seats
    ) == dict.fromkeys(seats, 2.75)
    partial = scoring.points_for_game(
        {"placements": [0], "is_draw": True, "unfinished": [1, 2, 3]}, seats
    )
    assert partial == dict.fromkeys(seats, 2.75)
    rows = scoring.standings(
        [
            {
                "game_id": "g0",
                "block_id": "b0",
                "seats": seats,
                "outcome": {"placements": [0, 1, 2, 3], "is_draw": False, "unfinished": []},
            },
            {
                "game_id": "g1",
                "block_id": "b0",
                "seats": seats,
                "outcome": {"placements": [3, 2, 1, 0], "is_draw": False, "unfinished": []},
            },
        ]
    )
    by_team = {r["team"]: r for r in rows}
    assert by_team["a"]["score"] == 3.0
    assert by_team["d"]["score"] == 3.0
    assert by_team["a"]["rank"] == 1
    assert by_team["d"]["rank"] == 1
    assert by_team["b"]["rank"] == 3  # shared placement skips 2

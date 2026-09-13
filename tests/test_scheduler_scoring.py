"""Scheduler blocks + scoring math tests."""

from __future__ import annotations

import pytest


def test_schedule_blocks_equal_appearances_and_seats():
    from triad_uno.scheduler import audit_schedule, generate_schedule
    teams = [f"team{i}" for i in range(8)]
    games = generate_schedule(teams, 8, seed=7, eval_id="e1")
    assert len(games) == 8 * 8 // 4
    audit = audit_schedule(games, teams, 8)
    assert audit["games"] == 16
    assert audit["blocks"] == 4
    # Rotation: each block's four games share one group and one seed.
    by_block: dict[str, list] = {}
    for g in games:
        by_block.setdefault(g.block_id, []).append(g)
    for gs in by_block.values():
        assert len(gs) == 4
        assert len({g.seed for g in gs}) == 1
        seat_sets = [set(g.seats) for g in gs]
        assert all(s == seat_sets[0] for s in seat_sets)
        for t in seat_sets[0]:
            assert sorted(g.seats.index(t) for g in gs) == [0, 1, 2, 3]


def test_schedule_rejects_bad_inputs():
    from triad_uno.scheduler import generate_schedule
    with pytest.raises(ValueError):
        generate_schedule(["a", "b", "c"], 4, seed=1)
    with pytest.raises(ValueError):
        generate_schedule(["a", "b", "c", "d"], 6, seed=1)


def test_scoring_points_draws_and_shared_rank():
    from triad_uno import scoring
    seats = ["a", "b", "c", "d"]
    assert scoring.points_for_game(
        {"placements": [0, 1, 2, 3], "is_draw": False, "unfinished": []}, seats) == \
        {"a": 5.0, "b": 3.0, "c": 2.0, "d": 1.0}
    assert scoring.points_for_game(
        {"placements": [], "is_draw": True, "unfinished": [0, 1, 2, 3]}, seats) == \
        {t: 2.75 for t in seats}
    partial = scoring.points_for_game(
        {"placements": [0], "is_draw": True, "unfinished": [1, 2, 3]}, seats)
    assert partial == {t: 2.75 for t in seats}
    rows = scoring.standings([
        {"game_id": "g0", "block_id": "b0", "seats": seats,
         "outcome": {"placements": [0, 1, 2, 3], "is_draw": False, "unfinished": []}},
        {"game_id": "g1", "block_id": "b0", "seats": seats,
         "outcome": {"placements": [3, 2, 1, 0], "is_draw": False, "unfinished": []}},
    ])
    by_team = {r["team"]: r for r in rows}
    assert by_team["a"]["score"] == by_team["d"]["score"] == 3.0
    assert by_team["a"]["rank"] == by_team["d"]["rank"] == 1
    assert by_team["b"]["rank"] == 3  # shared placement skips 2

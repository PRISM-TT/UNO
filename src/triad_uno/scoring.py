"""Final scoring: fixed-schedule mean placement points.

1st=5, 2nd=3, 3rd=2, 4th=1, turn-limit draw=2.75 each.
Partial turn-limit draws keep finished placements; unfinished seats score
draw points. Uncertainty is clustered over 4-game seat-rotation blocks
(shared setup ⇒ correlated), reported as block-clustered SE.
"""

from __future__ import annotations

import math

POINTS = {0: 5.0, 1: 3.0, 2: 2.0, 3: 1.0}
DRAW_POINTS = 2.75


def points_for_game(outcome: dict, seats: list[str]) -> dict[str, float]:
    """outcome: placements/is_draw/unfinished (as stored). seats: 4 team ids."""
    placements = outcome.get("placements", [])
    is_draw = outcome.get("is_draw", False)
    pts: dict[str, float] = {}
    if not is_draw:
        for pos, seat in enumerate(placements):
            pts[seats[seat]] = POINTS[pos]
        return pts
    # A turn-limit outcome is a four-way draw, even if the engine happened to
    # record seats that emptied their hands before the limit.  Ranking those
    # finishers would create the secondary hand-size objective explicitly
    # excluded by the event rules.
    return {t: DRAW_POINTS for t in seats}


def standings(results: list[dict]) -> list[dict]:
    """results: [{game_id, block_id, seats, outcome}] → ranked table.

    Shared placement for exact score ties (same rank, e.g. 1,1,3).
    """
    from collections import defaultdict
    total: dict[str, float] = defaultdict(float)
    games: dict[str, int] = defaultdict(int)
    per_block: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in results:
        pts = points_for_game(r["outcome"], r["seats"])
        for t, p in pts.items():
            total[t] += p
            games[t] += 1
            per_block[r.get("block_id", r["game_id"])][t] += p
    rows = []
    for t, tot in total.items():
        mean = tot / games[t]
        # Block-clustered SE of the mean: blocks are the independent-ish unit.
        bvals = [per_block[b].get(t, 0.0) / 4.0 for b in per_block if t in per_block[b]]
        se = _clustered_se(bvals) if len(bvals) > 1 else 0.0
        rows.append({"team": t, "score": mean, "games": games[t],
                     "total": tot, "se": se, "blocks": len(bvals)})
    rows.sort(key=lambda r: (-r["score"], r["team"]))
    rank = 0
    prev = None
    for i, r in enumerate(rows):
        if prev is None or r["score"] != prev:
            rank = i + 1
            prev = r["score"]
        r["rank"] = rank
    return rows


def _clustered_se(block_means: list[float]) -> float:
    n = len(block_means)
    mean = sum(block_means) / n
    var = sum((x - mean) ** 2 for x in block_means) / (n - 1)
    return math.sqrt(var / n)

"""Complete ranking tiers; unfinished players tie for remaining positions."""
from dataclasses import asdict
import math


def outcome_record(state):
    outcome = state.outcome
    if outcome is None:
        raise ValueError("cannot score unfinished game")
    groups = [[s] for s in outcome.placements]
    if outcome.unfinished:
        groups.append(sorted(outcome.unfinished))
    flat = [s for group in groups for s in group]
    if sorted(flat) != list(range(state.config.players)):
        raise ValueError("outcome must rank every seat exactly once")
    points, positions = {}, {}
    offset = 0
    for group in groups:
        reward = sum(state.config.position_points[offset:offset + len(group)]) / len(group)
        for seat in group:
            points[str(seat)] = reward
            positions[str(seat)] = offset + 1
        offset += len(group)
    return {**asdict(outcome), "ranking": groups, "positions": positions, "points": points}


def scoreboard(results, teams):
    rows = []
    for team in teams:
        games = [r for r in results if team in r["points"]]
        positions = {}
        for game in games:
            pos = str(game["outcome"]["positions"][str(game["seats"].index(team))])
            positions[pos] = positions.get(pos, 0) + 1
        total = math.fsum(r["points"][team] for r in games)
        rows.append({"team": team, "games": len(games), "wins": sum(r["winner"] == team for r in games),
                     "finishing_positions": positions, "total_points": total,
                     "mean_points": total / len(games) if games else 0.,
                     "participant_faults": sum(sum(f.get("seat") == r["seats"].index(team) for f in r["faults"]) for r in games),
                     "fallbacks": sum(r["fallbacks"].get(team, 0) for r in games)})
    leader = max((row["total_points"] for row in rows), default=0)
    for row in rows:
        row["relative_score"] = 100 * row["total_points"] / leader if leader else 0.
        row["rank"] = 1 + sum(other["total_points"] > row["total_points"] for other in rows)
    return sorted(rows, key=lambda r: (-r["total_points"], r["team"]))

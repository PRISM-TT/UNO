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

    # First form score tiers. The first tier compares against the next tier
    # below; later tiers compare against the immediately preceding ranked team.
    ordered = sorted(rows, key=lambda r: (-r["total_points"], r["team"]))
    tiers = []
    for row in ordered:
        if not tiers or row["total_points"] != tiers[-1][0]["total_points"]:
            tiers.append([row])
        else:
            tiers[-1].append(row)

    def victories_against(team, opponents):
        wins = 0
        for result in results:
            seats = result["seats"]
            if team not in seats:
                continue
            own_points = result["points"][team]
            for opponent in opponents:
                if opponent in seats and own_points > result["points"][opponent]:
                    wins += 1
        return wins

    ranked = []
    next_rank = 1
    for index, tier in enumerate(tiers):
        if len(tier) > 1:
            if index == 0:
                reference_tier = tiers[1] if len(tiers) > 1 else []
            else:
                reference_tier = [ranked[-1]]
            reference_teams = [row["team"] for row in reference_tier]
            tier.sort(
                key=lambda row: (
                    -victories_against(row["team"], reference_teams),
                    -row["wins"],
                    row["team"],
                )
            )
        for row in tier:
            row["rank"] = next_rank
            ranked.append(row)
            next_rank += 1
    return ranked

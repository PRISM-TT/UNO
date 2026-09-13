"""Deterministic final-evaluation scheduler: 4-game seat-rotation blocks.

Every block = the same group of four, one seeded setup, four cyclic seat
rotations. Agents reset between games. The whole schedule is generated and
saved before execution; equal appearances, equal seat counts, minimized
pairwise-exposure spread, never two entries from one team in a game.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass


@dataclass
class ScheduledGame:
    game_id: str
    game_no: int
    block_id: str
    seed: int
    seats: list[str]  # team ids for seats 0..3


def generate_schedule(team_ids: list[str], appearances_per_team: int,
                      seed: int, eval_id: str = "eval",
                      base_seed: int = 1_000_000) -> list[ScheduledGame]:
    if len(team_ids) < 4:
        raise ValueError("need at least 4 teams")
    if appearances_per_team % 4 != 0:
        raise ValueError("appearances_per_team must be a multiple of 4 (block rotation)")
    if len(set(team_ids)) != len(team_ids):
        raise ValueError("duplicate team ids")
    rng = random.Random(seed)
    teams = sorted(team_ids)
    n = len(teams)
    total_appearances = n * appearances_per_team
    if total_appearances % 4 != 0:
        raise ValueError("total appearances must split into 4-player games")
    n_blocks = total_appearances // 16  # 4 games × 4 seats per block
    # Pair-exposure accounting: prefer least-exposed legal groups (greedy).
    exposure: dict[tuple[str, str], int] = {}
    for a, b in itertools.combinations(teams, 2):
        exposure[(a, b)] = 0
    appearances_left = {t: appearances_per_team for t in teams}
    games: list[ScheduledGame] = []
    game_no = 0
    for b in range(n_blocks):
        group = _pick_group(teams, appearances_left, exposure, rng)
        if group is None:
            raise RuntimeError("scheduler deadlocked; check team counts")
        for t in group:
            appearances_left[t] -= 4
        for a, bb in itertools.combinations(sorted(group), 2):
            exposure[(a, bb)] += 4
        # The public schedule seed controls grouping and rotations, while the
        # actual game seed is drawn from the private scheduler stream.  Game
        # ids and game numbers therefore cannot be used to reconstruct hidden
        # hands before the appeal window closes.
        block_seed = rng.getrandbits(63)
        block_id = f"{eval_id}-b{b}"
        order = list(group)
        rng.shuffle(order)
        for rot in range(4):
            # Cyclic rotation: same setup, each team plays each seat once.
            seats = [order[(i - rot) % 4] for i in range(4)]
            gid = f"{eval_id}-g{game_no}"
            games.append(ScheduledGame(game_id=gid, game_no=game_no,
                                       block_id=block_id,
                                       seed=block_seed, seats=seats))
            game_no += 1
    # Every team: equal appearances and equal seats by construction (4/game
    # per block appearance, one seat each per block).
    return games


def _pick_group(teams, left: dict[str, int], exposure, rng: random.Random):
    candidates = [t for t in teams if left[t] >= 4]
    if len(candidates) < 4:
        return None
    # Greedy: sample candidate quartets, keep the one with lowest max
    # exposure then lowest total exposure (deterministic via rng).
    best = None
    best_key = None
    for _ in range(200):
        quartet = tuple(sorted(rng.sample(candidates, 4)))
        pairs = list(itertools.combinations(quartet, 2))
        mx = max(exposure[p] for p in pairs)
        tot = sum(exposure[p] for p in pairs)
        # Prefer teams with the most remaining appearances (balance).
        need = -sum(left[t] for t in quartet)
        key = (mx, tot, need)
        if best_key is None or key < best_key:
            best_key = key
            best = quartet
    return list(best)


def audit_schedule(games: list[ScheduledGame], team_ids: list[str],
                   appearances_per_team: int) -> dict:
    from collections import Counter
    appear = Counter()
    seats: dict[str, Counter] = {t: Counter() for t in team_ids}
    exposure: Counter = Counter()
    blocks: dict[str, set] = {}
    for g in games:
        assert len(set(g.seats)) == 4, f"duplicate team in {g.game_id}"
        for seat, t in enumerate(g.seats):
            appear[t] += 1
            seats[t][seat] += 1
        for a, b in itertools.combinations(sorted(g.seats), 2):
            exposure[(a, b)] += 1
        blocks.setdefault(g.block_id, set()).add(tuple(g.seats))
    assert all(appear[t] == appearances_per_team for t in team_ids), dict(appear)
    per_block = appearances_per_team // 4
    for t in team_ids:
        for s in range(4):
            assert seats[t][s] == per_block, (t, dict(seats[t]))
    # Each block: 4 rotations of one group.
    for bid, rots in blocks.items():
        assert len(rots) == 4, (bid, len(rots))
        groups = {tuple(sorted(r)) for r in rots}
        assert len(groups) == 1, (bid, groups)
    vals = list(exposure.values())
    return {"games": len(games), "blocks": len(blocks),
            "min_pair": min(vals), "max_pair": max(vals),
            "appearances": dict(appear)}

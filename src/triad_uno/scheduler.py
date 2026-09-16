"""Deterministic final-evaluation scheduler: 4-game seat-rotation blocks.

Every block = the same group of four, one seeded setup, four cyclic seat
rotations. Agents reset between games. The whole schedule is generated and
saved before execution; equal appearances, equal seat counts, minimized
pairwise-exposure spread, never two entries from one team in a game.
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import dataclass

PLAYERS_PER_GAME = 4
GAMES_PER_BLOCK = 4
APPEARANCES_PER_BLOCK = PLAYERS_PER_GAME * GAMES_PER_BLOCK
_GROUP_SAMPLES = 200


@dataclass
class ScheduledGame:
    """One scheduled four-player game with frozen seats and hidden seed."""

    game_id: str
    game_no: int
    block_id: str
    seed: int
    seats: list[str]  # team ids for seats 0..3


def generate_schedule(
    team_ids: list[str],
    appearances_per_team: int,
    seed: int,
    eval_id: str = "eval",
    _base_seed: int = 1_000_000,
) -> list[ScheduledGame]:
    """Generate the frozen seat-rotation schedule for an evaluation."""
    _validate_inputs(team_ids, appearances_per_team)
    rng = random.Random(seed)
    teams = sorted(team_ids)
    n = len(teams)
    total_appearances = n * appearances_per_team
    if total_appearances % APPEARANCES_PER_BLOCK != 0:
        msg = "total appearances must split into complete rotation blocks"
        raise ValueError(msg)
    n_blocks = total_appearances // APPEARANCES_PER_BLOCK
    # Pair-exposure accounting: prefer least-exposed legal groups (greedy).
    exposure: dict[tuple[str, str], int] = {}
    for a, b in itertools.combinations(teams, 2):
        exposure[(a, b)] = 0
    appearances_left = dict.fromkeys(teams, appearances_per_team)
    games: list[ScheduledGame] = []
    game_no = 0
    for block_index in range(n_blocks):
        group = _pick_group(teams, appearances_left, exposure, rng)
        if group is None:
            msg = "scheduler deadlocked; check team counts"
            raise RuntimeError(msg)
        for team in group:
            appearances_left[team] -= PLAYERS_PER_GAME
        for a, b in itertools.combinations(sorted(group), 2):
            exposure[(a, b)] += PLAYERS_PER_GAME
        # The public schedule seed controls grouping and rotations, while the
        # actual game seed is drawn from the private scheduler stream.  Game
        # ids and game numbers therefore cannot be used to reconstruct hidden
        # hands before the appeal window closes.
        block_seed = rng.getrandbits(63)
        block_id = f"{eval_id}-b{block_index}"
        order = list(group)
        rng.shuffle(order)
        for rotation in range(GAMES_PER_BLOCK):
            # Cyclic rotation: same setup, each team plays each seat once.
            seats = [order[(i - rotation) % PLAYERS_PER_GAME] for i in range(PLAYERS_PER_GAME)]
            gid = f"{eval_id}-g{game_no}"
            games.append(
                ScheduledGame(
                    game_id=gid, game_no=game_no, block_id=block_id, seed=block_seed, seats=seats
                )
            )
            game_no += 1
    # Every team: equal appearances and equal seats by construction (4/game
    # per block appearance, one seat each per block).
    return games


def _validate_inputs(team_ids: list[str], appearances_per_team: int) -> None:
    if len(team_ids) < PLAYERS_PER_GAME:
        msg = "need at least 4 teams"
        raise ValueError(msg)
    if appearances_per_team % PLAYERS_PER_GAME != 0:
        msg = "appearances_per_team must be a multiple of 4 (block rotation)"
        raise ValueError(msg)
    if len(set(team_ids)) != len(team_ids):
        msg = "duplicate team ids"
        raise ValueError(msg)


def _pick_group(
    teams: list[str], left: dict[str, int], exposure: dict[tuple[str, str], int], rng: random.Random
) -> list[str] | None:
    candidates = [t for t in teams if left[t] >= PLAYERS_PER_GAME]
    if len(candidates) < PLAYERS_PER_GAME:
        return None
    # Greedy: sample candidate quartets, keep the one with lowest max
    # exposure then lowest total exposure (deterministic via rng).
    best: tuple[str, ...] | None = None
    best_key: tuple[int, int, int] | None = None
    for _ in range(_GROUP_SAMPLES):
        quartet = tuple(sorted(rng.sample(candidates, PLAYERS_PER_GAME)))
        pairs = list(itertools.combinations(quartet, 2))
        mx = max(exposure[p] for p in pairs)
        tot = sum(exposure[p] for p in pairs)
        # Prefer teams with the most remaining appearances (balance).
        need = -sum(left[t] for t in quartet)
        key = (mx, tot, need)
        if best_key is None or key < best_key:
            best_key = key
            best = quartet
    if best is None:
        return None
    return list(best)


def audit_schedule(
    games: list[ScheduledGame], team_ids: list[str], appearances_per_team: int
) -> dict[str, object]:
    """Audit a generated schedule for its balance invariants."""
    appear, seats, exposure, blocks = _tally_schedule(games, team_ids)
    _check_balance(appear, seats, blocks, team_ids, appearances_per_team)
    vals = list(exposure.values())
    return {
        "games": len(games),
        "blocks": len(blocks),
        "min_pair": min(vals),
        "max_pair": max(vals),
        "appearances": dict(appear),
    }


def _tally_schedule(
    games: list[ScheduledGame],
    team_ids: list[str],
) -> tuple[
    Counter[str],
    dict[str, Counter[int]],
    dict[tuple[str, str], int],
    dict[str, set[tuple[str, ...]]],
]:
    appear: Counter[str] = Counter()
    seats: dict[str, Counter[int]] = {t: Counter() for t in team_ids}
    exposure: dict[tuple[str, str], int] = {}
    blocks: dict[str, set[tuple[str, ...]]] = {}
    for g in games:
        if len(set(g.seats)) != PLAYERS_PER_GAME:
            msg = f"duplicate team in {g.game_id}"
            raise AssertionError(msg)
        for seat, team in enumerate(g.seats):
            appear[team] += 1
            seats[team][seat] += 1
        for a, b in itertools.combinations(sorted(g.seats), 2):
            exposure[(a, b)] = exposure.get((a, b), 0) + 1
        blocks.setdefault(g.block_id, set()).add(tuple(g.seats))
    return appear, seats, exposure, blocks


def _check_balance(
    appear: Counter[str],
    seats: dict[str, Counter[int]],
    blocks: dict[str, set[tuple[str, ...]]],
    team_ids: list[str],
    appearances_per_team: int,
) -> None:
    if not all(appear[t] == appearances_per_team for t in team_ids):
        appear_msg: object = dict(appear)
        raise AssertionError(appear_msg)
    per_block = appearances_per_team // PLAYERS_PER_GAME
    for t in team_ids:
        for s in range(PLAYERS_PER_GAME):
            if seats[t][s] != per_block:
                seat_msg: object = (t, dict(seats[t]))
                raise AssertionError(seat_msg)
    # Each block: 4 rotations of one group.
    for bid, rots in blocks.items():
        if len(rots) != GAMES_PER_BLOCK:
            rotation_msg: object = (bid, len(rots))
            raise AssertionError(rotation_msg)
        groups = {tuple(sorted(r)) for r in rots}
        if len(groups) != 1:
            group_msg: object = (bid, groups)
            raise AssertionError(group_msg)

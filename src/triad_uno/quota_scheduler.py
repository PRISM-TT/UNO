"""Randomized quota schedules with exact appearances and balanced seats."""

import hashlib
import hmac
import random
import secrets
from collections import Counter
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class ScheduledGame:
    index: int
    block: int
    rotation: int
    seed: int
    seats: tuple[str, ...]


def build_schedule(
    teams: list[str], appearances: int = 100, seed: int | None = None, players: int = 4
) -> list[ScheduledGame]:
    if (
        not teams
        or len(set(teams)) != len(teams)
        or any(not isinstance(t, str) or not t for t in teams)
    ):
        raise ValueError("teams must be non-empty and unique")
    if type(players) is not int or players != 4:
        raise ValueError("UNO requires exactly four players")
    if len(teams) < players:
        raise ValueError("need at least four teams")
    if type(appearances) is not int or appearances <= 0:
        raise ValueError("appearances must be positive")
    if len(teams) * appearances % players:
        raise ValueError(
            "total appearances must be divisible by players; adjust appearance quota"
        )
    seed = secrets.randbits(256) if seed is None else seed
    if type(seed) is not int or not 0 <= seed < 2**256:
        raise ValueError("seed must be an unsigned 256-bit integer")
    key = seed.to_bytes(32, "big")
    rng = random.Random(int.from_bytes(hmac.new(key, b"schedule", hashlib.sha256).digest(), "big"))
    count = len(teams) * appearances // players
    quotas = {team: [appearances // players] * players for team in teams}
    shuffled = teams[:]
    rng.shuffle(shuffled)
    seat_order = list(range(players))
    rng.shuffle(seat_order)
    for index, team in enumerate(shuffled):
        for extra in range(appearances % players):
            quotas[team][
                seat_order[(index * (appearances % players) + extra) % players]
            ] += 1
    remaining = dict.fromkeys(teams, appearances)
    pairs = Counter()
    games = []
    for index in range(count):
        left = count - index
        matched = {}

        def place(team, seen, matched=matched):
            seats = [s for s in range(players) if quotas[team][s] and s not in seen]
            rng.shuffle(seats)
            for seat in seats:
                seen.add(seat)
                if seat not in matched or place(matched[seat], seen):
                    matched[seat] = team
                    return True
            return False

        # Cover all maximum-degree teams, then every seat. This matching
        # leaves a feasible residual bipartite quota graph for the next game.
        mandatory = [t for t in teams if remaining[t] == left]
        rng.shuffle(mandatory)
        for team in mandatory:
            if not place(team, set()):
                raise RuntimeError("quota matching failed")
        while len(matched) < players:
            selected = set(matched.values())
            candidates = [t for t in teams if remaining[t] and t not in selected]
            rng.shuffle(candidates)
            candidates.sort(
                key=lambda t: (
                    sum(pairs[tuple(sorted((t, x)))] for x in selected),
                    -remaining[t],
                )
            )
            for team in candidates:
                if place(team, set()):
                    break
            else:
                raise RuntimeError("quota matching failed")
        seats = tuple(matched[s] for s in range(players))
        for seat, team in enumerate(seats):
            quotas[team][seat] -= 1
            remaining[team] -= 1
        pairs.update(combinations(sorted(seats), 2))
        deal_seed = int.from_bytes(
            hmac.new(key, f"deal:{index}".encode(), hashlib.sha256).digest(), "big"
        )
        games.append(ScheduledGame(index, index, 0, deal_seed, seats))
    audit_schedule(games, teams, appearances, players)
    return games


def audit_schedule(schedule, teams, appearances, players=4):
    if type(players) is not int or players != 4:
        raise ValueError("UNO requires exactly four players")
    counts = Counter()
    seats = {t: Counter() for t in teams}
    pairs = Counter()
    for index, game in enumerate(schedule):
        if (
            game.index != index
            or len(game.seats) != players
            or len(set(game.seats)) != players
        ):
            raise ValueError("invalid index or duplicate/wrong number of teams")
        for seat, team in enumerate(game.seats):
            if team not in seats:
                raise ValueError("unknown team")
            counts[team] += 1
            seats[team][seat] += 1
        pairs.update(combinations(sorted(game.seats), 2))
    if any(counts[t] != appearances for t in teams):
        raise ValueError("appearance quota mismatch")
    if any(
        max(v[s] for s in range(players)) - min(v[s] for s in range(players)) > 1
        for v in seats.values()
    ):
        raise ValueError("seat exposure is unbalanced")
    opponents = {t: set() for t in teams}
    for a, b in pairs:
        opponents[a].add(b)
        opponents[b].add(a)
    return {
        "games": len(schedule),
        "appearances": appearances,
        "appearance_counts": dict(counts),
        "seat_counts": {t: [v[s] for s in range(players)] for t, v in seats.items()},
        "unique_opponents": {t: len(v) for t, v in opponents.items()},
        "pair_count_max": max(pairs.values(), default=0),
        "covered_pairs": len(pairs),
        "possible_pairs": len(teams) * (len(teams) - 1) // 2,
    }

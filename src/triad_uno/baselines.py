"""Baseline opponents for local training and validation games.

Both baselines operate only on the filtered observation (own hand + counts +
explicit legal actions). They never touch hidden state.
"""

from __future__ import annotations

import random


class RandomAgent:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def select(self, observation: dict) -> str:
        legal = observation["legal_actions"]
        if not legal:
            raise RuntimeError("no legal actions")
        return self.rng.choice(legal)["action_id"]


class HeuristicAgent:
    """Plays first non-wild in canonical order; keeps wilds; plays drawn cards.

    Canonical order already sorts numbers → actions → wild → WD4 with a0 as
    fallback, so this is: prefer cheap cards, save wilds, always press a
    playable draw, and choose the most-common-hand colour (server orders wild
    variants that way, so a0 among wilds is already the preferred colour).
    """

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def select(self, observation: dict) -> str:
        legal = observation["legal_actions"]
        if not legal:
            raise RuntimeError("no legal actions")
        phase = observation["phase"]
        if phase == "CHOOSE_INITIAL_COLOR":
            return legal[0]["action_id"]
        if phase == "AFTER_DRAW":
            plays = [a for a in legal if a["type"] == "play"]
            if plays:
                return plays[0]["action_id"]
            return legal[0]["action_id"]
        # TURN
        non_wild = [a for a in legal
                    if a["type"] == "play" and (a.get("card") or {}).get("kind") not in ("wild", "wild_draw_four")]
        if non_wild:
            return non_wild[0]["action_id"]
        return legal[0]["action_id"]

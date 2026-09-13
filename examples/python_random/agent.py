#!/usr/bin/env python3
"""CPU random example agent (stdlib only). Usage: python agent.py (via `uv run`)."""

import hashlib
import random

from triad_uno.sdk import UnoAgent, run_agent


class RandomAgent(UnoAgent):
    def on_initialize(self, game_id, seat, config):
        seed = int(hashlib.sha256(f"{game_id}:{seat}".encode()).hexdigest()[:16], 16)
        self.rng = random.Random(seed)

    def select_action(self, observation, agent_state):
        legal = observation["legal_actions"]
        return self.rng.choice(legal)["action_id"], None


if __name__ == "__main__":
    run_agent(RandomAgent())

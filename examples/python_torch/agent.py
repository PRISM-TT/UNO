#!/usr/bin/env python3
"""GPU-optional scoring example. Uses CUDA when torch+GPU exist, else CPU fallback.

Both paths compute the same function (fixed random projection over a tiny
action encoding), so behaviour is identical with or without a GPU. The torch
import is lazy: this agent runs on a plain CPU image with no extra deps.

Published CUDA images are tested on the A40 host before the event; see
docs/protocol.md runtime contract. Locally: `uv run python agent.py`.
"""

import random

from triad_uno.sdk import UnoAgent, log, run_agent

KIND_RANK = {"number": 0, "skip": 1, "reverse": 2, "draw_two": 3,
             "wild": 4, "wild_draw_four": 5, "draw": 6, "keep": 7,
             "choose_color": 8}
COLOR_RANK = {"red": 0, "yellow": 1, "green": 2, "blue": 3}


def encode(action):
    card = action.get("card") or {}
    kind = card.get("kind", action["type"])
    color = action.get("color") or card.get("color")
    return [float(KIND_RANK.get(kind, 0)), float(COLOR_RANK.get(color, 0)),
            float(card.get("value") if card.get("value") is not None else 0)]


class TorchScoringAgent(UnoAgent):
    def on_initialize(self, game_id, seat, config):
        self.torch = None
        self.device = "cpu"
        try:
            import torch  # lazy: optional dependency
        except ImportError:
            log("torch-agent: torch not installed, CPU fallback")
        else:
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            log(f"torch-agent: device={self.device}")
        # Fixed random projection shared by both paths (seeded once per game).
        rng = random.Random(1234)
        self.proj = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(4)]
        return {"device": self.device}

    def _scores_python(self, legal):
        out = []
        for a in legal:
            x = encode(a)
            out.append(sum(max(0.0, sum(x[j] * self.proj[k][j] for j in range(3)))
                           for k in range(4)))
        return out

    def _scores_torch(self, legal):
        import torch.nn.functional as F
        x = self.torch.tensor([encode(a) for a in legal],
                              dtype=self.torch.float32, device=self.device)
        w = self.torch.tensor(self.proj, dtype=self.torch.float32, device=self.device)
        return F.relu(x @ w.T).sum(dim=1).tolist()

    def select_action(self, observation, agent_state):
        legal = observation["legal_actions"]
        try:
            scores = self._scores_torch(legal) if self.torch is not None else self._scores_python(legal)
        except Exception as exc:  # noqa: BLE001 — device failure must not kill the game
            log(f"torch-agent: scoring failed ({exc}); argmax fallback to a0 path")
            scores = self._scores_python(legal)
        best = max(range(len(legal)), key=lambda i: scores[i])
        state = {"device": self.device}
        if isinstance(agent_state, dict):
            state["n"] = int(agent_state.get("n", 0)) + 1
        else:
            state["n"] = 1
        return legal[best]["action_id"], state


if __name__ == "__main__":
    run_agent(TorchScoringAgent())

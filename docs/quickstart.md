# Quickstart: from zero to a validated UNO agent in 15 minutes

You submit an **executable agent**, not a weights file. It speaks newline-JSON
over stdin/stdout (see `protocol.md`), loads in ≤ 60 s, and answers each
decision in ≤ 5 s. Any language works; Python has an SDK.

## 1. Install

```sh
uv sync --group dev
uv run triad-uno play --seed 1 --games 3
```

You should see three completed games with placements and turn counts.

## 2. Implement `act`

Create `agent.py`:

<!-- test: exec-select -->
```python
from triad_uno.sdk import UnoAgent, run_agent

class MyAgent(UnoAgent):
    def select_action(self, observation, agent_state):
        legal = observation["legal_actions"]
        non_wild = [a for a in legal
                    if a["type"] == "play"
                    and (a.get("card") or {}).get("kind") not in ("wild", "wild_draw_four")]
        return (non_wild or legal)[0]["action_id"], None
```

Wire it up:

```python
if __name__ == "__main__":
    run_agent(MyAgent())
```

Rules inside `select_action`:

- Return one `action_id` from the current `legal_actions` (`a0` is always safe —
  it is the deterministic fallback in canonical order).
- `agent_state` is your optional JSON checkpoint (≤ 1 MiB). Return `None` to
  keep the previous one. Process memory may vanish between turns, so a
  recurrent model must serialize its hidden state here; an algorithm can
  rebuild from `observation["history"]`.
- Never `print()` to stdout — protocol only. Log to stderr.
- Never assume `h0..` / `a0..` ids persist past the current request.

## 3. Play locally

```sh
uv run triad-uno validate-agent --cmd "uv run python agent.py" --games 3 --restart-test
```

This checks the handshake, every response (request-id echo, legal action,
checkpoint bound), full games against baselines, and a mid-game kill that
exercises your checkpoint restart. Expect `VALIDATION PASSED`.

Train and measure with the in-process simulator (see `training.md`):

```sh
uv run python -m triad_uno.simulator --seed 1 --games 20 --mix
```

## 4. Go further

- `examples/python_heuristic/agent.py` — the snippet above as a runnable agent.
- `examples/python_random/agent.py` — seeded random baseline over the protocol.
- `examples/python_torch/agent.py` — GPU-optional scoring (CUDA when present,
  identical CPU fallback; torch import is lazy).
- `examples/node/agent.js` — minimal non-Python agent (`node agent.js`).
- `examples/python_counter/agent.py` — stateful checkpoint demo; kill it
  mid-game and watch the count continue.
- `protocol.md` — wire format, observation/action reference, runtime limits,
  checkpoint/restart contract, troubleshooting.
- `training.md` — seeds, self-play, baseline opponents.
- `ruleset.md` — the frozen Triad UNO v1 rules.

Submission packaging (Dockerfile, `submission.json`, weights) is published with
the portal before the event; agents validated here run unchanged there because
the protocol and engine are frozen.

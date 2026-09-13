# Training guide: simulator, seeds, self-play

The engine runs without Docker, databases, or ML dependencies, so training
loops stay in-process and fast (~2.7M games/hour for baseline play on a
laptop; measure your own loop).

## In-process simulator

```python
from triad_uno.engine import GameConfig
from triad_uno.simulator import run_game, replay_actions, to_replay_dict
from triad_uno.baselines import RandomAgent, HeuristicAgent

agents = [HeuristicAgent(seed) for seed in range(4)]
final, action_log, events = run_game(42, agents, GameConfig())
print(final.outcome, final.turn_count)

# Reproduce the exact game from seed + actions (auditable replays).
replayed = replay_actions(42, action_log, GameConfig())
assert [c.uid for h in replayed.hands for c in h] == [c.uid for h in final.hands for c in h]
```

`run_game` expects agents exposing `select(observation) -> action_id` — the
same observation dict the protocol delivers. Invalid outputs fall back to
`a0`, mirroring production.

## Seeds and determinism

- `new_game(config, seed)` drives shuffle, deal, starter, and recycling from
  one `random.Random(seed)`. Never use module-global randomness in agents or
  training code; give every bot its own `random.Random`.
- Practice uses separate seeds from final evaluation. Final seeds stay private
  until appeals close — do not hardcode seed-specific play.
- Replays are `seed + action log`; `to_replay_dict` shows the artifact shape
  (placements, turn count, hand sizes, full public history).

## Baseline opponents

| Baseline | Behaviour |
|---|---|
| `RandomAgent(seed)` | Uniform over legal actions (seeded per instance). |
| `HeuristicAgent(seed)` | Plays first non-wild in canonical order, presses playable draws, saves wilds. |

Mix them (`--mix` in `triad-uno play` / `python -m triad_uno.simulator`) for
diverse self-play. Independent per-instance RNG keeps bots uncorrelated.

## Protocol agents in training

Validate subprocess agents (any language) against baselines without containers:

```sh
uv run triad-uno validate-agent --cmd "uv run python examples/python_heuristic/agent.py" --games 3 --seats 0
uv run triad-uno validate-agent --cmd "node examples/node/agent.js" --games 1 --seats 2
```

Reports include wins/placements, inference latency (mean/max), fallbacks, and
restarts — the same signals the practice queue returns.

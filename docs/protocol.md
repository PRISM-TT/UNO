# Protocol, observation/action reference, and runtime contract

Authoritative wire contract: `src/triad_uno/schemas/*.json` (protocol v1.0,
ruleset `triad-uno-v1`). The JSON below is tested against those schemas in CI.
SDK: `src/triad_uno/sdk.py`. Engine rules: `ruleset.md`.

## 1. Transport

- Newline-delimited JSON over stdin/stdout. One line = one message.
- **Stdout is protocol-only.** Diagnostics go to stderr (retained, 10 MiB cap).
- Every organizer message carries a unique `request_id`; echo it exactly.
  Wrong/stale ids are faults (deterministic `a0` fallback, no retry).
- `a0..` action ids are valid only for the issuing request. `a0` is the
  canonical fallback: numbers → coloured actions → wild → wild-draw-four;
  wild colours prefer your most common hand colour.

## 2. Lifecycle

1. Organizer spawns one process per seat per game.
2. `initialize` → you load weights and reply `ready` (≤ 60 s startup budget).
3. `act` → you reply `action` (≤ 5 s per decision, monotonic organizer clock).
4. `game_over` → you reply `done`; the container is destroyed.

No network, no disk persistence, no learning across games. Background pondering
between turns is prohibited — compute only when asked.

<!-- schema: initialize -->
```json
{"type": "initialize", "protocol_version": "1.0", "request_id": "doc-game-1-d0", "game_id": "doc-game-1", "seat": 0, "ruleset": "triad-uno-v1", "config": {"max_turns": 1000}}
```

<!-- schema: ready -->
```json
{"type": "ready", "request_id": "doc-game-1-d0", "agent_state": null}
```

## 3. Observation reference (`act`)

Each `act` delivers the per-seat filtered broadcast: **your** current hand
(local `h` refs), the played card/type/number, and hand sizes (counts).
Never: other hands, deck ids/order, seed, RNG state, or opponent identities.

Real engine output (seed 6, seat 0 — wild in hand, four colour variants legal,
ordered red first by most-common-hand-colour):

<!-- schema: act -->
```json
{"type": "act", "protocol_version": "1.0", "request_id": "doc-game-1-d12", "game_id": "doc-game-1", "observation": {"seat": 0, "phase": "TURN", "turn_number": 1, "turns_completed": 0, "direction": 1, "active_color": "blue", "hand": [{"card_ref": "h0", "color": "red", "kind": "number", "value": 0}, {"card_ref": "h1", "color": "red", "kind": "number", "value": 1}, {"card_ref": "h2", "color": "green", "kind": "number", "value": 1}, {"card_ref": "h3", "color": "green", "kind": "number", "value": 5}, {"card_ref": "h4", "color": "green", "kind": "number", "value": 6}, {"card_ref": "h5", "color": "red", "kind": "draw_two", "value": null}, {"card_ref": "h6", "color": null, "kind": "wild", "value": null}], "hand_sizes": [7, 7, 7, 7], "top_discard": {"color": "blue", "kind": "number", "value": 2}, "draw_pile_size": 79, "discard_pile_size": 1, "history": [{"type": "game_start", "turn_number": 0, "seat": null, "hand_sizes": [7, 7, 7, 7], "draw_pile_size": 79, "selected_starter": 0, "initial_discard": {"color": "blue", "kind": "number", "value": 2}}, {"type": "initial_discard", "turn_number": 0, "seat": null, "card": {"color": "blue", "kind": "number", "value": 2}, "hand_sizes": [7, 7, 7, 7]}], "private_events": [], "drawn_card_ref": null, "legal_actions": [{"action_id": "a0", "type": "play", "card_ref": "h6", "card": {"color": null, "kind": "wild", "value": null}, "color": "red"}, {"action_id": "a1", "type": "play", "card_ref": "h6", "card": {"color": null, "kind": "wild", "value": null}, "color": "green"}, {"action_id": "a2", "type": "play", "card_ref": "h6", "card": {"color": null, "kind": "wild", "value": null}, "color": "yellow"}, {"action_id": "a3", "type": "play", "card_ref": "h6", "card": {"color": null, "kind": "wild", "value": null}, "color": "blue"}], "finished_order": [], "is_finished": false}, "agent_state": {"memory": 1}}
```

Field notes:

| Field | Meaning |
|---|---|
| `phase` | `TURN`, `AFTER_DRAW` (only the drawn card may be played), `CHOOSE_INITIAL_COLOR` (initial wild), `FINISHED`. |
| `turn_number` / `turns_completed` | 1-indexed current turn / completed turns. |
| `hand` | Your cards with request-local `card_ref`s. Refs are reissued every decision. |
| `hand_sizes` | All seats' counts — the only opponent-hand information you ever get. |
| `top_discard` + `active_color` | Public pile top and the colour to match (wild choice). |
| `draw_pile_size` / `discard_pile_size` | Public pile sizes, not contents. |
| `history` | Public events so far (plays with card/type/number, draws as counts, penalties, finishes). Full history every decision — reconstruct beliefs here after a restart. |
| `drawn_card_ref` | Set only in `AFTER_DRAW`; points into `hand`. |
| `legal_actions` | Every legal move with `a0..` ids. Wild plays expand to four colour variants. |
| `agent_state` | Your last accepted checkpoint (or null). |

## 4. Action reference (your reply)

<!-- schema: action -->
```json
{"type": "action", "request_id": "doc-game-1-d12", "action_id": "a0", "agent_state": {"memory": 2}}
```

- `play` needs the `card_ref`'s action variant (wilds: pick your colour).
- `draw` is legal only with no playable card; `keep` only in `AFTER_DRAW`;
  `choose_color` only for the initial wild.
- `agent_state` updates your checkpoint on valid responses only. Late,
  invalid, oversized, or wrong-id responses never update it.

Terminal exchange:

<!-- schema: game_over -->
```json
{"type": "game_over", "protocol_version": "1.0", "request_id": "doc-game-1-d99", "game_id": "doc-game-1", "outcome": {"placements": [2, 0, 1, 3], "is_draw": false, "unfinished": [], "reason": "all_placed"}, "final_observation": {"seat": 0, "phase": "FINISHED", "turn_number": 78, "turns_completed": 77, "direction": 1, "active_color": "red", "hand": [], "hand_sizes": [0, 2, 1, 3], "top_discard": {"color": "red", "kind": "number", "value": 4}, "draw_pile_size": 40, "discard_pile_size": 62, "history": [{"type": "game_start"}], "private_events": [], "drawn_card_ref": null, "legal_actions": [], "finished_order": [2, 0, 1, 3], "is_finished": true}}
```

<!-- schema: done -->
```json
{"type": "done", "request_id": "doc-game-1-d99"}
```

## 5. Checkpoint and restart contract

- Checkpoint: any JSON value, ≤ 1 MiB serialized. `null`/absent keeps the
  previous one (checkpoints are only overwritten, never implicitly cleared).
- The organizer stores the last **accepted** checkpoint outside your container
  and returns it on the next `act`.
- Crash/timeout/malformed output → process is discarded, fallback `a0`
  applied, and a clean replacement is spawned for your next decision with the
  checkpoint + full entitled history. Your next 5 s budget **includes**
  restart and weight reload — keep startup fast or stay small.
- Requirement: be correct after a restart. Test it:
  `validate-agent --cmd "..." --restart-test`, which kills your process
  mid-game. See `examples/python_counter/agent.py`.

## 6. Runtime contract

| Setting | Value |
|---|---|
| Startup deadline | 60 s |
| Decision deadline | 5 s (organizer monotonic clock, delivery + compute + receipt) |
| CPU / RAM per agent | 1 vCPU / 4 GiB |
| GPU allowance per agent | 8 GiB (shared A40, monitored, no hard partitions) |
| Checkpoint / protocol line | 1 MiB / 4 MiB |
| Writable tmp / retained stderr | 1 GiB / 10 MiB |
| Users / syscalls / fs | non-root, dropped caps, restrictive seccomp, read-only root |
| Network during evaluation | none |

## 7. Troubleshooting

- **Build/CUDA failure:** pin to a published Python/PyTorch/CUDA image tested
  on the A40; import torch lazily with a CPU fallback
  (`examples/python_torch/agent.py`); never download weights at runtime.
- **Invalid output / fallback spike:** print nothing to stdout; validate
  `action_id` comes from the current request; wilds need `color`.
- **Timeouts:** preload weights in `initialize`; keep per-decision work small;
  measure with `validate-agent` latencies (p50/max per decision).
- **Restart bugs:** reproduce with `--restart-test`; diff behaviour with and
  without process memory (checkpoint-only run).
- **Leaks:** observations carry no `uid`/`seed`/opponent hands — if your logs
  show them, you are reading engine internals, not the protocol.

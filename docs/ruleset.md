# Triad UNO v1 — ruleset (normative for Phase 1 engine)

Version: `triad-uno-v1`. This document is the frozen rule source for the engine.
Any code/docs disagreement is resolved in favour of this file until an ADR changes it.

## 1. Deck (108)

Colours (canonical order): red, yellow, green, blue.
Kinds: number, skip, reverse, draw_two, wild, wild_draw_four.

Per colour: 1×0, 2×(1..9), 2×skip, 2×reverse, 2×draw_two = 25 per colour → 100.
Plus: 4×wild, 4×wild_draw_four → 108.

## 2. Deal and setup

- Shuffle with explicit seeded RNG (`random.Random(seed)`).
- Use one fixed 108-card deck. Configure 2–10 players and a positive initial hand size (default 4 and 7). Deal only that many per seat round-robin. Require players × initial_hand_size <= 103 to guarantee a non-WD4 initial discard. The rest remain in the draw pile.
- Flip one initial discard. While it is Wild Draw Four: return it to the
  draw pile, reshuffle, reveal another.
- Choose starter uniformly from the configured seats with the same RNG.
- Direction starts clockwise (+1).
- Apply initial discard:
  - number → starter acts.
  - skip → starter skipped; next seat acts.
  - draw_two → starter draws 2 (recycling/exhaustion apply) and is skipped.
  - reverse → direction becomes −1; starter is the seat immediately before
    the selected seat in the original direction: `(selected − 1) mod players`.
  - wild → starter chooses colour (`CHOOSE_INITIAL_COLOR`), then takes a normal turn.
- `turn_count` (completed turns) starts at 0.

## 3. Normal play

- Match active colour, number value, or action symbol. Wilds are special.
- Wild: always playable; player chooses active colour as part of the action.
- Wild Draw Four: playable **only** when the hand contains no card whose
  colour equals the active colour (wilds ignored). Engine enforces.
- Penalty stacking: while a Draw Two / Wild Draw Four penalty is unresolved,
  the recipient may either accept the accumulated penalty or continue it.
  Draw Two may be stacked only on Draw Two; Wild Draw Four may be stacked on
  either multiplier. A stacked Wild Draw Four is legal even when the hand has
  a card matching the active colour. Accepting the chain draws the full
  accumulated amount (as many as possible when short) and loses the turn.
- Skip: next player in current direction is skipped.
- Reverse: direction flips, then play proceeds to the next player in the new
  direction.
- UNO declaration: automatic, no action required.
- Challenges: none.

## 4. Drawing (restricted)

- Drawing is allowed **only** when no card can legally be played.
- Draw exactly one card when cards remain.
- `AFTER_DRAW` exists only when the drawn card is itself legally playable
  (checked against the updated hand). Otherwise the drawn card is kept
  automatically and the turn ends.
- In `AFTER_DRAW` the player may play the drawn card (with colour choice for
  wilds) or keep it. No other card may be played that turn.
- Drawing one turn does not carry over; each `TURN` re-evaluates playability.

## 5. Turn counting and limit

- One completed turn = one seat opportunity resolving (play, draw→auto-keep,
  keep, play-drawn, or accepting a penalty), including any penalty skip it
  causes.
- `CHOOSE_INITIAL_COLOR` is not a turn.
- `AFTER_DRAW` is part of the same turn, not a new one.
- `turn_count` increments once per resolved turn.
- Default `max_turns = 1000`. Reaching it ends the game as a draw
  (see §7). A finishing play on the limit turn counts as a finish, not a draw.

## 6. Recycling and exhaustion

- When the draw pile is empty and cards are needed: keep the top discard,
  shuffle all other discards with the engine RNG into a new draw pile.
- If insufficient cards remain even after recycling, draw as many as possible
  (possibly zero). A zero-draw turn simply passes (counts as a turn).

## 7. Winning and placements

- Players finish in the order they empty their hands.
- Finished seats are skipped for all future turn advancement and penalties.
- A final-card Draw Two / Wild Draw Four is applied before recording the finish
  when its recipient has no compatible stack; otherwise the winner is recorded
  and the recipient may continue the multiplier chain. Skip/Reverse effects of
  a finishing card also apply.
- A finishing Wild / Wild Draw Four still sets the active colour.
- When players − 1 seats have finished, the remaining seat is automatically last and the game ends. `placements` then contains every seat.
- Turn-limit outcomes retain the confirmed `placements` prefix and `unfinished` seats. Official event scoring ranks confirmed finishers first, then ties all unfinished seats across the remaining positions and splits those position rewards equally. A pure four-way 5/3/2/1 draw remains 2.75 each. Legacy all-player partial-draw scoring is superseded. See RUNNING.md.

## 8. State machine

Phases: `SETUP` (transient, never returned by `new_game`), `CHOOSE_INITIAL_COLOR`,
`TURN`, `AFTER_DRAW`, `FINISHED`.

- A penalty recipient is asked to stack or accept the accumulated penalty;
  penalty draws then resolve inside the engine and skip that recipient.
- `step` rejects invalid actions without partial mutation.

## 9. Observation privacy (per-decision broadcast)

Each decision delivers to the acting seat only:

- its own current hand (local refs `h0..`, never global deck ids),
- the played card / type / number / chosen colour (public),
- hand sizes for all seats (counts only, “No. of cards”),
- top discard, pile sizes, direction, active colour, turn number,
- public event history, drawn-card ref in `AFTER_DRAW`,
- explicit legal actions with request-scoped ids `a0..` in canonical order
  (`a0` is the deterministic fallback).

Other hands, draw-pile order, deck ids, shuffle seed, RNG state, and real
opponent identities are never exposed.

## 10. Canonical ordering (fallback + `a0`)

1. ordinary numbers, 2. coloured actions (skip, reverse, draw_two),
3. wild, 4. wild_draw_four.
Within a category: fixed colour order (red, yellow, green, blue), then value
(0..9) / kind order (skip, reverse, draw_two).
Wild colour variants are ordered by most-common colour in the acting hand;
ties break by fixed colour order.
`draw` / `keep` / `choose_color` have exactly one variant each where legal;
their ordering is trivial. While a penalty is pending, `draw` is the
accept-penalty option and compatible multiplier cards are offered as `play`
actions.

# CONTEXT.md — Triad Tactics UNO glossary + durable decisions

## Glossary (use consistently in code, docs, website)

| Term | Meaning |
|---|---|
| Team | A competing participant group. |
| Agent | Complete autonomous player: program, dependencies, optional weights. |
| Submission version | Immutable uploaded revision of an agent. |
| Final entry | Validated submission version selected for official evaluation. |
| Game | One four-player UNO hand. |
| Seat | One of four positions in a game (0..3). |
| Turn | One seat's opportunity to act, including a possible draw decision. |
| Decision | One engine request requiring an agent response. |
| Observation | Per-seat filtered broadcast: own hand (local `h` refs), played card / type / number, hand sizes (counts), top discard, pile sizes, direction, active colour, turn number, public history, drawn ref in `AFTER_DRAW`, legal actions (`a0..`). Never other hands, uids, deck order, seed, or RNG state. |
| Action | Seat's selected move, returned as one request-scoped action id. |
| Evaluation run | Fixed schedule executed with frozen entries, rules, config. |
| Game attempt | One execution of a scheduled game; infra retries add attempts. |
| Fallback | Organizer-selected legal action after an agent fault: canonical first play, draw-and-keep, or phase-specific colour choice. |

## Durable tradeoffs (ADRs to write as platform grows)

- Triad UNO v1 event rules (no stacking/challenges, restricted draw-1, WD4 colour-absence enforcement, autoUNO, 1000-turn cap preserving confirmed finishes while unfinished seats share remaining points, finish-continuation to all placements).
- Newline-JSON protocol with request-scoped `a0..` ids; stdout protocol-only.
- Per-seat private broadcast (own hand + counts + played card), full hands only in trusted organizer logs — answers “broadcast their current hand” as the receiver’s own hand.
- GPU execution on shared A40: no hard VRAM partitions; monitor + fixed eval config.
- Final scoring: aggregate scheduled placement points (5/3/2/1; 2.75 only for a pure no-finisher draw), unique event ranks with the published opponent-victory tiebreak, uncertainty over 4-game seat-rotation blocks.

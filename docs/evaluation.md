> Historical evaluator documentation. Official image events use [RUNNING.md](../RUNNING.md); its admission, scheduling, scoring and resource policies supersede this legacy path.

# Evaluation guide: schedule, scoring, replays, standings

## Manifest

Each run freezes: ruleset + protocol versions, engine/worker ids, final
image digests (frozen entries), resource/timeout config, scheduling
algorithm + seed, full seat/seed schedule, scoring policy. Seeds stay
private until appeals close.

## Schedule

`triad-uno schedule --teams a,b,… --appearances 8 --seed 12345`:

- 4-game blocks: one group of four, one seeded setup, four cyclic seat
  rotations; agents reset between games.
- Equal appearances and equal seat counts per team; greedy minimization of
  pairwise-exposure spread; never two entries from one team in a game.
- The audit (`min_pair`/`max_pair`) is saved with the manifest.

Default target 400 appearances/team (6,000 games at 60 teams) is a
benchmark, not a promise — freeze the count only after measuring the A40
(see runbook capacity).

## Scoring

Per game: 1st=5, 2nd=3, 3rd=2, 4th=1. At a turn limit, confirmed finishers
retain their placement points and unfinished players share the remaining placement
points equally (2.75 each only when no player finished). Official event ranks are
unique under the published tiebreaks; see RUNNING.md and event_scoring.py. The
legacy scoring.py path is retained for historical evaluation artifacts. Final
benchmark score is the mean over scheduled valid games. Uncertainty is
the block-clustered standard error (blocks share a setup ⇒ correlated).

Multiplayer ratings are practice-only signals; prizes use this fixed-schedule
score.

## Attempts, retries, reruns

- Agent fault → `a0` fallback, game counts.
- Worker loss / organizer bug → attempt invalid, game requeues with the same
  seed/seats/entries/config.
- Corrupt result → quarantine + rerun (`POST /api/admin/quarantine`).
- Duplicate completion → first write wins (`results.game_id` PK).
- Engine bug → identify affected games, publish correction, rerun the set.

## Replays and standings

- `GET /api/standings?eval_id=final` — rank, score, games, block-clustered SE.
- `GET /api/replays/{game_id}` — your entitled (participant-filtered) view;
  full hidden-information replays stay private during the event.
- Standings recompute from authoritative results at any time
  (`triad-uno standings --db …`); exports carry no silent manual edits
  (every admin action is logged).

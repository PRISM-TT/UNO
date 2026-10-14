# Event runtime update (2026-10-11)

Official competition uses `python -m triad_uno.event`, immutable Docker images, exactly four players, configurable initial hands, one fixed deck, quota scheduling and position scoring. See [RUNNING.md](RUNNING.md) and [CHANGELOG.md](CHANGELOG.md). The historical workflows below are development/legacy interfaces.

# Triad Tactics — UNO evaluation engine (Triad UNO v1)

Deterministic engine and evaluation platform: four-agent execution,
submission validation, practice queue, scheduled evaluation with standings and
replays, organizer controls, and the runbook. Participant-facing material
(starter agent, Python/TypeScript SDK, quickstart, submission guide) lives in
the separate **unoSDK** repository.

- Engine + runner + match worker: `src/triad_uno/`
- Authoritative wire contract: `src/triad_uno/schemas/*.json` (protocol v1.0),
  vendored by unoSDK
- Player rulebook: `docs/rulebook.md`
- Normative engine ruleset: `docs/ruleset.md`
- Execution + isolation + GPU: `docs/match_worker.md`
- Evaluation + scoring + operations: `docs/evaluation.md`, `docs/runbook.md`
- Run tests: `uv run pytest`
- Quick sim: `uv run triad-uno play --seed 1 --games 5`
- Validate an agent: `uv run triad-uno validate-agent --cmd "uv run python /path/to/agent.py" --games 3 --restart-test`
- Four-agent match: `uv run triad-uno match --cmd "uv run python /path/to/agent.py" --seats 0,1,2,3 --games 1`
- Parallel matches: `uv run triad-uno match --cmd "python3 /path/to/agent.py" --games 10000 --concurrency 2`
- GPU probe: `uv run triad-uno gpu-report`
- Portal: `uv run triad-uno server --db data/triad.db --artifacts data/artifacts`
- Worker: `uv run triad-uno worker --db data/triad.db --artifacts data/artifacts --worker-id w1`
- Schedule audit: `uv run triad-uno schedule --teams a,b,c,d,e,f,g,h --appearances 4 --seed 7`
- Standings: `uv run triad-uno standings --db data/triad.db --eval-id final`

`match --concurrency N` now executes up to N games concurrently, with isolated
agent sessions and per-game baseline agents. `play --concurrency N` also supports
threaded baseline simulation. The pool submits only N jobs at a time and prints
results in input order. Agent programs run in separate processes; in-process
Python baseline simulations do not gain the same CPU parallelism.

Official evaluation workers default to the frozen manifest's
`resources.match_concurrency`. See [the runbook](docs/runbook.md) for creating a
parallel evaluation and sizing its host budgets.

## Participant resource limits

RAM is limited to **1 GiB**, GPU VRAM to **1 GiB**, and participant code/assets to
**1.5 GiB**. Organizer-approved dependency bases are exempt from image accounting. Existing turn-limit scoring and timing rules remain unchanged.
See [resource limits and the Git-aware size checker](docs/resource-limits.md).

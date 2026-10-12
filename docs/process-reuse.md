# Reusing agent executions

The queue dispatcher, CLI `match` batches, concurrent match helper, practice jobs,
and submission validation retain one table of sessions per executor thread.
Healthy agents receive `game_over` / `done`, then another `initialize`; compatible
executions follow their submission when seats rotate. Changed commands, images,
entrypoints, environments, working directories, or limits recycle the affected
execution or table. Warm tables are bounded by admitted match concurrency.

Checkpoints, stderr, decision/fallback counts, and latencies start fresh each game.
Request IDs remain unique across a worker's lifetime, even for repeated game IDs.
Within a game, fault recovery still preserves the last accepted checkpoint.
Stale output is validated rather than discarded at the next initialization.

A warm table keeps its host match reservation, including its file lock, until the
sessions are removed. Crashes and protocol faults replace only affected sessions.
Container names identify execution lifetimes and remain stable through seat
rotations; replacements receive new names. Failed cleanup marks shared admission
unhealthy and stops further scheduling. All warm tables are closed after executor
shutdown, including exception paths. CPU games skip GPU probes; a warm Docker
worker checks the daemon once when first needed.

Python and TypeScript SDK adapters now wait for another `initialize` after `done`
and exit when stdin closes. Rebuild images from the updated SDK to retain loaded
models. Legacy agents that exit after `done` remain compatible but need new
processes/containers. Initialize hooks must reset game-specific state, including
private information from previous games, while retaining reusable model weights.

Standalone `MatchWorker` defaults to one-game session lifetimes. For an explicitly
owned sequence, construct `MatchWorker(persistent=True)` and call `close()` in a
`finally` block. A persistent worker belongs to one executor thread and must never
run games concurrently.

Local archive evaluation currently extracts a private working directory per
attempt; its sessions close before that directory is deleted. Direct subprocess
commands and Docker evaluation use the warm execution path. The low-level local
`run_protocol_game` helper remains a single-game runner with guaranteed cleanup.

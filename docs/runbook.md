> Historical evaluator documentation. Official image events use [RUNNING.md](../RUNNING.md); its admission, scheduling, scoring and resource policies supersede this legacy path.

# Organizer runbook: operate the event

## Pre-event release gate

- [ ] Freeze rules, protocol, resource limits, scoring, submission policy.
- [ ] Publish docs + starter images; verify `uv run pytest` green.
- [ ] End-to-end rehearsal on the A40 host (synthetic teams, full pipeline).
- [ ] Verify backups (DB + artifacts) and worker recovery (kill -9 a worker
      mid-game → lease expires → requeue → exactly one result).
- [ ] Capacity: `estimated = games / measured_games_per_hour`, +30% recovery
      reserve. Freeze game count only if it fits the window.
- [ ] Confirm admin token, GPU report clean, queue empty, uploads open.

## Topology (single host v1)

```
teams → FastAPI portal → SQLite (WAL) + local artifacts
portal → worker(s) → MatchWorker → 4 containers → engine
```

Workers claim jobs via expiring leases and renew while active. A dispatcher
uses a bounded thread pool: each job and heartbeat owns a separate SQLite
connection. Start a portal and dispatcher:

```sh
uv run triad-uno server --db data/triad.db --artifacts data/artifacts &
uv run triad-uno worker --db data/triad.db --artifacts data/artifacts --worker-id w1 &
```

Create the evaluation with the intended concurrency before starting workers.
For two concurrent CPU games, the authenticated `POST /api/admin/eval` body is:

```json
{
  "eval_id": "final",
  "appearances_per_team": 1000,
  "resources": {"match_concurrency": 2, "startup_concurrency": 1}
}
```

With 40 teams this schedules 10,000 games. Then run:

```sh
uv run triad-uno worker --db data/triad.db --artifacts data/artifacts --worker-id w1 --eval-id final --concurrency 2
```

Omitting `--concurrency` uses the frozen cap. The flag can lower the number of
active jobs but cannot raise the frozen cap. Defaults remain one game and one
agent startup at a time. `--max-games` bounds submitted jobs, including practice
jobs and retries, across the whole dispatcher. Three failed attempts for the
same job stop new dispatch and return a nonzero exit status with the errors.

The published default host budget is 9 CPUs, 50 GiB RAM, and 48 GiB GPU memory.
Each GPU agent receives a maximum 1 GiB admission allowance; this allowance is
not a hard VRAM cap.
Set `--host-cpus`, `--host-ram-gib`, and `--host-gpu-gib` to the capacities allocated
to this evaluator when using another host. Checks reserve all four agents for
every possible active game: with the default per-agent limits, two games require
8 CPUs and 8 GiB agent RAM, plus organizer/OS headroom. Two fully GPU-backed games require 8 GiB of GPU
allowance. CPU-only games do not reserve GPU memory. CPU/RAM/VRAM headroom and
actual throughput still need the pre-event rehearsal.

On Linux/macOS, processes sharing the same artifact directory share match and
startup file locks under `.host-admission`. They must use the same frozen
resource settings and host budgets; mismatched active profiles are rejected.
The OS releases slots if a process dies. Keep the same artifact directory for
all dispatchers on a host, and do not delete its lock files during execution.
The shared startup limit bounds model-loading spikes across those processes.

## Controls

| Need | Call |
|---|---|
| Pause/resume scheduling | `POST /api/admin/pause` · `/resume` |
| Queue + worker health | `GET /api/admin/progress?eval_id=` + worker logs |
| Change concurrency | New evaluation config (never mid-run) |
| Inspect builds/validation | `GET /api/admin/builds` |
| Freeze entries | `POST /api/admin/freeze {"deadline": <unix>}` |
| Launch evaluation | `POST /api/admin/eval {"eval_id":…,"appearances_per_team":…}` |
| Step the queue inline | `POST /api/admin/run-next {"eval_id":…}` |
| Rerun invalid attempts | automatic via lease expiry; corrupt → `POST /api/admin/quarantine` |
| Export standings/evidence | `GET /api/admin/export?eval_id=` + replay artifacts |

All admin actions append to `admin_log` (`GET /api/admin/log`).

## Monitor

GPU (`triad-uno gpu-report`), host RAM/CPU, queue age, decision latency,
fault rate, draw rate, games/hour. Key alerts:

- Timeout spike → check GPU contention / startup pile-up (handshakes are
  sequential by design; do not raise concurrency to compensate).
- `worker unhealthy` (lingering processes / VRAM growth >256 MiB) → stop
  scheduling onto it, `docker ps` for strays, investigate before rejoin.
- Lease-expiry storm → worker loss; verify exactly-once results held
  (PK on `results.game_id`), then restart workers.

## Failure playbooks

- **Agent fault storm**: games continue with `a0`; fault counts ship
  separately. No scoring penalty beyond board outcome.
- **Worker OOM/crash**: lease expires → `interrupted` → requeue; partial
  logs retained. Restart worker, confirm no double-count.
- **Corrupt result**: `quarantine` (deletes result, requeues, logs).
- **Engine bug**: freeze eval, identify affected game ids, publish
  correction note, rerun that set only.
- **Appeals**: seeds + manifests + replay artifacts are the evidence pack;
  standings recompute deterministically from `results`.

## Capacity benchmark

Run CPU, GPU, search, and deliberately slow agents on the A40; record
elapsed time incl. model load + cleanup, decision-latency distribution,
VRAM occupancy, and worst-case 5 s/move math. `games / games_per_hour +
30%` decides the frozen game count.

> Historical evaluator documentation. Official image events use [RUNNING.md](../RUNNING.md); its admission, scheduling, scoring and resource policies supersede this legacy path.

# Phase 3: four-agent execution, GPU access, and faults

Worker: `src/triad_uno/match_worker.py`. Resources: `src/triad_uno/resources.py`.
GPU monitor: `src/triad_uno/gpu.py`. Dev precursor: `src/triad_uno/local_runner.py`
(same protocol, subprocess only — the container worker's reference).

## 1. Lifecycle (per game)

1. Resolve four entries (image digests in production, argv in dev).
2. Admission check: reject impossible configs before starting.
3. Create four isolated executions (Docker containers, one per seat).
4. Sequential handshakes (`initialize` → `ready`) to bound model-load spikes.
5. Trusted engine state; dispatch each decision to the acting seat only.
6. Validate or fallback (`a0`), record, checkpoint on valid responses only.
7. Commit result and send `game_over` → `done`. Batch workers retain healthy
   sessions and reservations for the next initialize; close them at batch end.
   See [process reuse](process-reuse.md).

Fresh execution per seat per game, kept alive across that game's decisions
so weights load once. No persistence or learning across games.

## 2. Isolation (Docker)

Every agent container runs with:

```sh
docker run --rm -i --network none --read-only \
  --cap-drop ALL --security-opt no-new-privileges \
  --user 65532:65532 \
  --memory 1g --memory-swap 1g --cpus 1 --pids-limit 128 \
  --tmpfs /tmp:size=1G,mode=1777 \
  [--gpus all] <image> <entrypoint...>
```

- No network during evaluation, non-root, read-only root, tmpfs scratch.
- CPU/RAM/pids limits; stderr captured (10 MiB retained per agent/game).
- No host secrets, Docker socket, or other teams' artifacts in the container.
- GPU only when the entry declares `gpu: true` (`--gpus all` + libraries).

`build_docker_command()` is pure and unit-tested without a daemon; if the
daemon is unreachable at match time the worker raises `BackendUnavailable`
(infra fault → invalid attempt, replay) rather than silently falling back.

## 3. Deadlines

- Organizer monotonic clock per decision: delivery + compute + receipt.
- Startup 60 s, decisions 5 s (frozen per evaluation manifest).
- Restart + reload come out of the *next* 5 s budget — no free extra loads.
- Bounded organizer validation happens after the clock stops.

## 4. Faults → deterministic `a0`

Malformed output, wrong request ids, illegal `a` ids, crashes, oversized
output/checkpoints, and timeouts are agent faults: discard the process and
any later output from it, keep the last valid checkpoint, apply `a0`, and
respawn clean before that seat's next decision. No three-strike removal:
the same agent is offered every future turn. Fault counts are reported
separately; valid games count normally.

## 5. No-overlap guarantee

- One live execution per seat: kill-before-respawn, verified `alive` flags.
- Generation-bound IO queues: a late line from a killed session can never
  appear in its replacement's queue.
- Request-id echo: only the exact current request can update state or the
  checkpoint. Tested with sleeper/crash/malformed/oversized/late agents —
  including repeated timeouts for every decision of a game.

## 6. GPU on a shared A40 (no hard partitions)

- Admission budgets at most 1 GiB per GPU agent (4 × 1 = 4 GiB per game).
- This is an admission allowance, not a hard VRAM cap: Docker RAM limits do
  not cap VRAM, and an agent may allocate more than its allowance.
- Docker RAM limits do not cap VRAM — enforcement granularity is
  monitor-and-stop, not partition-and-guarantee.
- `triad-uno gpu-report` probes `nvidia-smi` (per-process VRAM) then torch.
- After each match the worker checks process release + VRAM quiescence
  (256 MiB growth tolerance). Lingering GPU work marks the worker
  unhealthy and stops scheduling; an operator investigates before the
  worker rejoins. CPU suspension alone is never claimed to stop GPU work.

## 7. Concurrency

Default one active four-agent game (`match_concurrency: 1`). Concurrency and
limits are organizer settings frozen per evaluation run — changing them
creates a new evaluation configuration. Benchmark latency, VRAM occupancy,
CPU saturation, startup time, timeout rate, and cleanup before raising it.

## 8. Try it

```sh
uv run triad-uno match --cmd "uv run python /path/to/agent.py" --seats 0,1,2,3 --games 1
uv run triad-uno gpu-report
uv run pytest tests/test_match_worker.py -q
```

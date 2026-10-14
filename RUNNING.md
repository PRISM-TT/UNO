# UNO event runtime

Use `triad_uno.event` for official image-versus-image competition. The older
server, registration, source-upload evaluation, `run_matches.py`, and local
benchmark runners are development/legacy tools, not the event admission path.
The engine owns UNO rules; neither the scheduler nor the Docker runner invents
actions. Participant messages remain UNO protocol 1.0 (`action_id: "a0"`, etc.).

## Workspace and non-GPU checks

Commands below run in the outer UNO directory containing `UNO`, `unoSDK`,
`unoEngine`, and `uno-agent`. Python 3.11+ is required. PowerShell:

The published branches are `implementation/event-runtime` in PRISM-TT/UNO,
PRISM-TT/unoSDK and PRISM-TT/unoEngine. Clone them into one workspace as sibling
directories:

```powershell
git clone --branch implementation/event-runtime https://github.com/PRISM-TT/UNO.git UNO
git clone --branch implementation/event-runtime https://github.com/PRISM-TT/unoSDK.git unoSDK
git clone --branch implementation/event-runtime https://github.com/PRISM-TT/unoEngine.git unoEngine
```

`uno-agent` is an optional local personal-agent folder, not a fourth published
repository. Its image-build example applies only when that folder is present.
Install the pinned uv version (0.11.28) before running these checks.

```powershell
Set-Location 'C:\Users\Kishlaya\Desktop\PRISM\TECH TATVA\UNO'
uv sync --project UNO --locked
uv sync --project unoSDK --locked
uv sync --project unoEngine --locked
uv run --project UNO --locked pytest UNO/tests --ignore=UNO/tests/test_server.py -q
uv run --project unoSDK --locked pytest unoSDK/tests -q
uv run --project unoEngine --locked pytest unoEngine/tests -q
uv run --project UNO --locked python UNO/tools/sync_sdk.py --check
uv run --project unoSDK --locked python unoSDK/tools/check.py --agent python
uv run --project unoSDK --locked python unoSDK/tools/check.py --agent ts
```

The historical registration/upload portal integration test is outside event scope and stalled in this Windows environment; it is excluded from these commands.

The engine suite includes an existing 10,000-game in-process invariant test;
it does not launch Docker or GPUs. For a quick development check use
`uv run --project UNO --locked pytest UNO/tests --ignore=UNO/tests/test_soak.py --ignore=UNO/tests/test_server.py -q`.
The SDK TypeScript symlink test skips when Windows denies symlink creation.
For an offline setup, first populate uv's cache with the locked dependencies,
then use `uv sync --project UNO --locked --offline` (and the equivalent command
for the SDK and engine). Pytest can use a writable `--basetemp` when required.

## Build participant images

Docker must run Linux containers and support CPU, memory and PID limits.
The initial implementation used non-GPU checks. Subsequent approved hardware
verification is recorded in CHANGELOG.md and HARDWARE-VERIFICATION.md.

```powershell
docker build --platform linux/amd64 -t uno-algorithm:local -f unoSDK/Dockerfile.cpu unoSDK
docker build --platform linux/amd64 -t uno-ml-cpu:local -f unoSDK/Dockerfile.ml-cpu unoSDK
docker build --platform linux/amd64 -t uno-ml-cuda:local -f unoSDK/Dockerfile.gpu unoSDK
docker build --platform linux/amd64 -t uno-benchmark:local unoEngine
docker build --platform linux/amd64 -t uno-own-agent:local uno-agent
```

Builds install dependencies and package weights. The ML build creates a tiny,
untrained policy on CPU. It verifies model loading and inference, and makes no
competitive model claim. CUDA inference is deferred until runtime admission.
The fixed Torch dependency is shown in `examples/ml_fixture/requirements.*.txt`;
for competition, resolve and archive a complete hashed dependency lock and
base-image digest during rehearsal. Images themselves are admitted by digest.

Teams publish to the event's chosen registry, then submit the immutable digest:

```powershell
$Registry = 'registry.example.org/event'
docker tag uno-ml-cuda:local "$Registry/uno-ml-cuda:submission"
docker push "$Registry/uno-ml-cuda:submission"
$Image = docker image inspect "$Registry/uno-ml-cuda:submission" --format '{{index .RepoDigests 0}}'
docker pull --platform linux/amd64 $Image
```

Organizers pre-pull every digest before admission. Runtime uses `--pull=never`
and does not download dependencies, weights, or missing images. Do not submit
mutable tags or local image IDs. See `../unoSDK/docs/docker-submission.md`.

## Configuration, scheduling, and scoring

One fixed 108-card deck; there is **no deck-count option**. Every game has
exactly four players (`players: 4`). Other player counts are rejected. Initial hand size: positive integer with `players * initial_hand_size <=
103`. Reserving five undealt cards guarantees that at least one remaining card
is not Wild Draw Four, which is forbidden as the initial discard. This deliberately
rejects near-full-deck settings whose initialization could otherwise depend on
luck. Default four players/seven cards retains the old deal. Initial Draw Two
may immediately add penalty cards to the selected starter after the deal.

UNO's restricted drawing, stacking, wild-color rules, automatic declaration,
finishing attacks, discard recycling and exhausted draws remain unchanged.
This is the project's Triad UNO ruleset, including its reverse behavior: flip
direction then advance to the next active seat, including with two active seats.
Do not substitute other commercial/house-rule variants.

`position_points` must have exactly one finite nonnegative value per player,
in non-increasing order. Finishers rank in the order they empty their hands;
the final remaining player is automatically placed. At the turn cap, unfinished
players form one tied group and split the points for all remaining positions.
No hand-size or alphabetical game tiebreaker is used for an individual game. Final track ties use the participant rulebook procedure. A pure four-way draw with
5/3/2/1 still gives 2.75 each. **Breaking scoring change:** a partial draw now
preserves confirmed finishers' points, rather than awarding 2.75 to everyone.
The legacy `scoring.py` remains available only for old evaluation artifacts.

The schedule gives every team exactly `appearances` games. Team count must be
at least the table size, and `team_count * appearances` must be divisible by
`players`. Appearances do not need to be a multiple of four. Each team's seat
counts differ by at most one. Repeated opponents are minimized heuristically;
universal opponent coverage is not promised at small quotas. The schedule audit
reports exact counts, seat exposure, distinct opponents, repeated pairs and
coverage. GPU needs never influence opponent selection.

Prepare a 100-team CPU example, using copies of one digest only for rehearsal:

```powershell
uv run --project UNO --locked python UNO/tools/prepare_event.py --image $Image --output event-output/cpu-event.json --teams 100 --appearances 20 --players 4 --initial-hand-size 7 --points 5 3 2 1 --workers 2 --host-cpu 8 --host-ram-gib 8 --host-scratch-gib 2 --host-lock-dir "$PWD/host-resources"
uv run --project UNO --locked python -m triad_uno.event event-output/cpu-event.json --validate-only
```

Replace every roster image with the team's actual digest. `$Image` above must
be a CPU image for the CPU manifest. `--validate-only` checks game configuration,
quota feasibility and host profile shape without contacting Docker. Actual
admission additionally inspects every image, checks all complete tables fit,
then preflights initialization, UNO action phases, a real restart/checkpoint,
and shutdown. Identical digest copies share one preflight report.

The checked-in example manifests use `/tmp/triad-uno-host-resources` as a
portable POSIX sample path. Set `host.lock_dir` to a shared, persistent absolute
directory on the organizer host before running them; on Windows, use a Windows
absolute path.

CPU container validation and event execution:

```powershell
uv run --project UNO --locked python -m triad_uno.image_check $Image --manifest event-output/cpu-event.json
uv run --project UNO --locked python -m triad_uno.event event-output/cpu-event.json --output event-output/run-001
```

Explicit reproducible debugging: add `--seed 42` to `prepare_event.py`.
Otherwise each new event gets a fresh 256-bit OS seed. Scheduling and each deal
use independent HMAC domains. Worker completion order cannot change them.
Participant inference/output is **not** guaranteed deterministic.

## Parallelism, leases, and recovery

`workers` bounds both executor threads and queued games. Every game atomically
reserves the sum of its image CPU, RAM, scratch and GPU requests before starting
any participant. Different organizer processes **must use the same absolute
host.lock_dir** on the same machine and the same host profile. Native Windows
LockFileEx and POSIX flock coordinate admission and ledger updates. Host startup
is serialized to reduce model-loading spikes. Independent leases release
independently, after container cleanup.

The evaluator reuses healthy containers between games by default. Each worker
keeps one table and its entire resource lease. Reuse requires the same immutable
images and limits (seat rotation is supported); changed table composition closes
the old executions before acquiring another lease. Idle tables can be reclaimed
when other games need their reservations. All retained containers are removed
before event shutdown, and uncertain cleanup keeps the lease quarantined.

Every game sends a new `initialize` and starts with fresh checkpoints, retry
counters, and transport budgets. An agent that stays alive after `done` can keep
its imported libraries and loaded model; its warm handshake does not use the
cold-start gate. Agents that exit after `done` also retain their Docker container:
the evaluator runs `docker start --attach --interactive` to restart the original
entrypoint in that same stopped container. Its user, image, network isolation,
read-only root and resource limits remain the original Docker configuration.
PyTorch/CUDA must initialize again; container reuse cannot retain an exited
process's memory. Containers are removed if their table changes or at shutdown.
No participant image or entrypoint is modified. Set top-level
`"reuse_containers": false` in the event manifest to require fresh containers
for every game; this setting is part of the frozen event identity.

Exclusive GPU mode is the default: four GPU players require four devices.
Opt-in `gpu_mode: "shared"` permits concurrent contexts on the same device,
subject to `gpu_max_agents_per_device`, `gpu_memory_fraction` headroom, and
per-image declared VRAM. Backtracking packs tables across multiple devices.
Only the assigned GPU is visible inside each container. `UNO_GPU_MEMORY_BYTES`
passes the declared reservation to the participant; the fixture sets the Torch
allocator fraction before model loading.

Reservations are accounting, **not hard CUDA memory isolation**. Torch limits
exclude some CUDA context/library/non-Torch allocations. Arbitrary CUDA code
can exceed declarations. Concurrent access does not promise simultaneous kernel
execution or stable decision latency. For hostile GPU submissions use exclusive
devices or suitable hardware isolation. Rehearse actual load with telemetry.

Leases survive crashes and cleanup failures. A failed cleanup marks the lease
quarantined; stale active leases after forced termination also remain charged.
Do not automatically expire leases or delete a ledger to regain capacity.
Stop relevant workers, confirm all their participant containers are gone, then
an organizer may remove only the verified stale lease and its metadata under
the ledger lock. Keep a recovery audit. This implementation coordinates one
Docker host, not a distributed cluster; unrelated hosts need separate profiles
and orchestration. Network filesystems must support the required OS locks.

## Fault and I/O policy

Limits: 4 MiB JSON line, 1 MiB checkpoint, two queued responses, 64 MiB stdout
per process attempt by default, 10 MiB stderr per process attempt, bounded
restart count (default two), 60-second startup and five-second decisions.
Restart initialization and the next act share the decision deadline. A game
also has a 600-second wall deadline; expiry aborts acceptance, requiring
operator investigation. Terminal acknowledgements are checked.

Invalid JSON, duplicate keys, non-finite values, illegal actions, wrong request
IDs, floods, participant exits and deadlines produce recorded participant
faults. The existing UNO fallback selects the canonical legal `a0`; if its draw
enters AFTER_DRAW it keeps the drawn card immediately. After restart exhaustion,
the seat continues via fallbacks. Checkpoints change only after valid responses;
restart-ready state cannot replace the last accepted checkpoint. Late output
from a terminated attempt cannot enter a replacement process's queue.

Organizer serialization errors, Docker launch/daemon failures, uncertain
cleanup, cancellation and CUDA/driver errors stop acceptance; they do not earn
fallback scores. SIGINT/SIGTERM request cooperative cleanup. SIGKILL, host loss
or daemon loss cannot guarantee immediate cleanup; persistent leases prevent
silently reusing the uncertain capacity.

Containers: prescribed UID 10000, no network, read-only root, bounded `/tmp`
tmpfs, RAM+swap cap, CPU quota, PID cap, dropped capabilities, no privilege
escalation, disabled healthchecks and Docker logging. Image VOLUME declarations
are rejected. No host directories, socket, credentials or secrets are mounted.
Names remain unique across seats, restarts, workers and organizer runs.

Full public history remains on the wire for SDK compatibility. Request sizes
are measured, with a warning at 80% of the line limit. Organizers must budget
disk for every accepted trace (all are retained for integrity); inspect pilot
storage and provision space before large events. History transfer and stored
traces can grow substantially with the turn cap. No whole-event disk quota or
24-hour throughput guarantee is claimed.

## Resume and results

Repeat the identical event command and output directory. The runtime verifies
the frozen manifest/schedule/configuration, image identities, organizer source,
schema hashes, Python/platform and Docker version, and every accepted record
and private trace before launching any new container. Changed fault counts,
latencies, scores or trace bytes are rejected, not just changed winners.
An orphan file from a crash between acceptance writes requires inspection
before resume. No accepted games are rerun. OS directory locks release on crash.

```powershell
uv run --project UNO --locked python -m triad_uno.event event-output/cpu-event.json --output event-output/run-001
Get-Content event-output/run-001/standings.json -Raw | ConvertFrom-Json | Format-Table rank,team,games,wins,total_points,relative_score,participant_faults,fallbacks
```

Tied total points share competition rank (1,1,3). `relative_score` is team
points / highest team points * 100; if the leader has zero points every relative
score is zero. Position histograms include shared positions. During an incomplete
event, totals may compare teams with different completed appearances; final
quotas are equal. `mean_points` is included for inspection.

Only `standings.json` is intended for publication. The entire event directory
is organizer-private: `private-plan.json` contains seeds; `traces/` contains
hidden hands/checkpoints; `results/` may include participant fault details.
`accepted.json` anchors hashes of result and trace bytes. This detects alteration
relative to a trusted organizer ledger, not a malicious administrator rewriting
all files and hashes. Back up the private directory. Git ignores these directories.

## First hardware verification: approval required

Proposal: 12 copies of the CUDA fixture named `team#1` through `team#12`, five
appearances each, 15 scored games, four players, one fixed deck, seven initial
cards, points 5/3/2/1, ordinary randomized quota scheduling. Four players and
seven cards are **test settings**, not hard-coded runtime limits.

Read-only snapshot on 2026-10-11: 12 logical CPUs, ~15.65 GiB physical RAM,
~5.33 GiB available at that instant; RTX 4050 Laptop GPU, 6141 MiB, 52 C,
no reported GPU allocation. The Docker Linux daemon was unavailable. These are
not load measurements and do not prove feasible parallel gameplay.

Fixture request per agent: 0.5 CPU, 1 GiB RAM, 128 MiB scratch, 64 PIDs,
512 MiB declared GPU reservation. Begin with a separately guarded four-context
probe and one table capacity. If measured Docker/host RAM, actual GPU memory,
temperature and latency permit, prepare a **new** configuration for eight
contexts and two workers (8 GiB RAM, 1 GiB scratch, at least four CPU units,
GPU cap eight, 20% GPU headroom). Validate that eight-context probe before
choosing two scored games at once. Never change a frozen event mid-run.

After approval, prepare configuration (does not itself execute hardware):

```powershell
uv run --project UNO --locked python UNO/tools/prepare_event.py --image $Image --output event-output/cuda-12.json --teams 12 --appearances 5 --players 4 --initial-hand-size 7 --points 5 3 2 1 --workers 1 --host-cpu 4 --host-ram-gib 4 --host-scratch-gib 1 --host-lock-dir "$PWD/host-resources" --gpu-device GPU-d769a7c3-698c-8cb8-4a66-f7dfc9c97cdf --gpu-mib 6141 --gpu-shared --gpu-agent-cap 4
uv run --project UNO --locked python -m triad_uno.event event-output/cuda-12.json --validate-only
uv run --project UNO --locked python -m triad_uno.hardware event-output/cuda-12.json --output verification-output/probe-4 --mode probe --agents 4 --execute
uv run --project UNO --locked python -m triad_uno.hardware event-output/cuda-12.json --output verification-output/scored-12 --mode event --execute
```

Use `$Image` resolved from the CUDA fixture for these commands. The guarded
verifier refuses to execute without `--execute`; it checks Docker capacity and
GPU telemetry before launching and uses an independent watchdog with mutual
heartbeats. It stops at 80 C, telemetry failure, CUDA/driver errors, lost
watchdog/supervisor heartbeat, or the 30-minute verification deadline. It never
changes GPU clocks or power limits. Emergency cleanup filters an unguessable
run-specific container label and never removes unrelated containers.

Evidence: `capacity.json`, `telemetry.jsonl` (per-container CPU, memory, PIDs,
GPU memory/utilization/temperature, active container IDs), `probe.json`
(coexisting self-tested contexts, actual overlapping request intervals and
inference counts), `verification.json` (overlapping scored-game intervals,
faults, fallbacks, cleanup), and `round/standings.json`. Probe access and scored
game overlap are separate measurements. A one-worker run must not be described
as verified parallel gameplay. Retained resource leases after emergency cleanup
need explicit recovery inspection before another run.

Remaining competition risks: shared arbitrary CUDA lacks hard isolation;
untrusted Docker and shared kernels are not equivalent to VMs; decisions under
contention can time out; quotas do not guarantee all opponents meet; slow agents
may force incomplete events via the wall deadline; full histories increase I/O;
storage and real throughput require rehearsal. No admission websites, accounts,
registration services or model-training pipeline were added.

## Fixed participant limits and source checks

Per-agent RAM and GPU VRAM are capped at 1 GiB. Participant source code/assets
and added image layers are capped at 1.5 GiB. Organizer-approved dependency
base layers are exempt; without approval the whole-image cap remains enforced.
Existing turn limits and scoring stay unchanged.
Use the trusted organizer checker against the participant checkout:

```sh
uv run --project UNO --locked python tools/check_submission_size.py --repo /path/to/participant --revision FROZEN_SHA --image REGISTRY/TEAM@sha256:DIGEST
```

Run from this organizer repository. The source check respects Git ignore rules;
tracked files always count. Fetch/materialize every frozen LFS asset before packaging.
See [resource limits](docs/resource-limits.md). Old cached images with larger resource
labels must be rebuilt before admission; historical rehearsal reports are not the
current resource policy.

## Shared PyTorch 2.7.1 / CUDA 12.8 runtime

Build `unoSDK/Dockerfile.gpu.shared` or `unoModel/Dockerfile.gpu.shared` to reuse
the official runtime in `examples/approved-bases.json`. When preparing a GPU
event, pass `--approved-base` with that exact digest; repeat the option for
multiple organizer-approved runtimes. The resulting manifest's `approved_bases`
is used by event admission, image checking and guarded hardware verification.
The organizer may also pass `approved_bases` to the submission validation API;
participants cannot approve their own dependency exemptions.

Never put participant source or model weights in an approved dependency base.
All layers added to it count, including extra dependency installs and generated
weights. CPU submissions require their own approved CPU runtime when a manifest
sets `approved_bases`.

# Event runtime implementation — 2026-10-11

Work is on `implementation/event-runtime` in the existing UNO, unoSDK and
unoEngine repositories. The outer directory and uno-agent were not Git
repositories. No branch pushes, PRs, Docker runs or GPU workloads were performed.

## Changes

- Engine: validated 2–10 players and positive initial hand size, exactly one
  108-card deck, reserve-five initialization constraint, dynamic active seats,
  dealing, observations and finishing detection. Fresh OS randomness when no
  game seed is provided. Existing UNO rules, actions and legacy wire preserved.
- New quota scheduler: arbitrary feasible appearance counts, exact per-team
  quotas, floor/ceil seat balance, unique teams per table, randomized opponent
  selection with pair-repeat minimization, coverage/seat/appearance audits,
  independent HMAC scheduling/deal domains and explicit debug seeds.
- New event scoring: complete ranking tiers, points per configured position,
  confirmed finisher ordering, unfinished tie groups, shared standings ranks,
  wins, games, position counts, participant faults, fallbacks, totals and percent
  of leader. Zero-point leaders explicitly yield zero percent for all teams.
- New image-only event entrypoint, manifest generator, image inspector and UNO
  preflight. Frozen plan/config/images/runtime and accepted byte hashes; atomic
  trace/result/acceptance/standings persistence, rejection of altered/missing
  accepted data and incompatible resumes. Private plans/checkpoints/traces are
  excluded from public standings and Git patterns.
- Adapted Bluff resource pool and Windows/POSIX locks: whole-table CPU/RAM/
  scratch/GPU reservations, persistent cross-process leases, separate atomic
  profile and stable lock files, owner/status metadata, independent release,
  quarantine after cleanup failure, bounded queues and startup admission.
- Exclusive GPU default; opt-in sharing with VRAM reservation, per-device
  agent caps, memory headroom, complete backtracking placement and allocated
  device-only visibility. Ordinary opponent scheduling applies to all teams.
- Hardened Docker contract: Linux/amd64 digests, exec ENTRYPOINT, UID 10000,
  protocol/runtime/SDK/resource labels, disabled networking, read-only root,
  bounded tmpfs, CPU/RAM/swap/PID limits, no capabilities/privilege escalation,
  no healthchecks or Docker disk logs, rejected image VOLUMEs and unique names.
- New UNO protocol runner using bounded transport adapted from Bluff: strict
  JSON, request IDs, checkpoint/line/stdout/stderr/queue bounds, restart caps,
  preserved fallback-draw-keep semantics, shutdown validation, cooperative
  cancellation, Docker health checks and infrastructure failure separation.
  Accepted state changes only follow validated actions. Match wall expiry
  aborts acceptance. CUDA errors stop acceptance for safety.
- Atomic persistence now retries only Windows errors 5/32/33 for a bounded
  interval; unique temporary names, fsync and visible persistent failures.
  Legacy replay writes also use this helper. Windows pipe/group cleanup fixes
  and dynamic stats improve the existing development subprocess runner.
- SDK/schema/template changes: dynamic seat ranges, additive initialization
  config, bounded Python input, strict JSON protocol copies, normalized vendor
  hashes and `sync_sdk.py --check`, dynamic benchmark opponent tracking,
  CPU algorithm/CPU ML/CUDA ML Dockerfiles and packaged model folders.
- New untrained ML fixture loads packaged weights, uses only UNO legal actions,
  enforces CUDA presence when requested, applies Torch's allocator budget before
  model loading, and reports device, self-test, weights hash, inference counts
  and timing through checkpoints. CUDA isolation limitations documented.
- New guarded hardware verifier: runtime capacity checks, independent safety
  process and mutual heartbeat, 80 C/telemetry/CUDA aborts, scoped cleanup,
  CPU/RAM/GPU telemetry, separate concurrent CUDA probe and scored-game overlap.
- TypeScript onboarding helper creates a fresh starter without deleting Python
  code; Node floor is 22.18. Windows URL import tests fixed and unavailable
  symlink capability explicitly skipped. Sample manifests, participant contract,
  operations guide, compatibility notes and issue mapping added.

## Bluff-to-UNO mapping and issue register disposition

| Reference improvement / issue | UNO equivalent / decision |
| --- | --- |
| Bluff configurable decks/full deal | Intentionally excluded: fixed single UNO deck, configurable partial deal and discard/draw piles |
| Bluff quota scheduler / UNO-001 | `quota_scheduler.py`; configurable quotas/workers, audited exact counts; no 24h guarantee |
| ResourcePool / UNO-002, UNO-011 | `event_resources.py`, platform locks, shared host directory, exclusive/shared devices and backtracking |
| Startup/restarts / UNO-003, UNO-006 | Frozen deadlines, pre-pulled digests, serialized startup, lifecycle/restart preflight and bounded restarts |
| Observation growth / UNO-005 | Wire preserved, size measurements, near-limit warning and safe oversize abort; no truncation protocol change |
| Local boundary / UNO-007, UNO-008 | Official image-only entrypoint, explicit trusted-development gate on new subprocess harness; no in-process event seats |
| Draw scores / UNO-009 | User's position scoring takes precedence: complete tiers, remaining-position ties; old scorer retained for legacy artifacts |
| Replay/storage / UNO-010 | Atomic writes, bounded/truncated stderr accounting, total attempt stdout cap, private trace receipts; storage still needs provisioning |
| Existing SDK / UNO-012 | Retained, synchronized, smoke/compatibility checks; no unverified novice onboarding claim |
| Canonical fallback / UNO-013 | Retained `a0` and fallback draw+keep, separately aggregated faults/fallbacks |
| GPU template / UNO-014 | CUDA Dockerfile, GPU helper, packaged model, fail-fast self-test and guarded verification |
| TS swap/version / UNO-015 | Non-destructive starter generator and corrected 22.18+ floor |
| Vendor provenance / UNO-016 | Protocol content hashes plus synchronization check; upstream bundled evaluator added during release integration is refreshed from the merged organizer commit |
| Offline weights / UNO-017 | Build-time model packaging, fixed Torch example dependencies; full transitive locking remains participant release responsibility |
| Container validation / UNO-018 | `triad_uno.image_check` for CPU; guarded hardware preflight for GPU |

The issue register was treated as reference material. Its instructions to keep
rotation blocks and all-player partial-draw scoring conflict with the user's
requested quota scheduling and complete position scoring and were not followed.
Bluff card formats, distribution, challenges and protocol messages were not ported.

## Compatibility

Default UNO setup and action messages remain compatible. New images must use
the mandatory runtime 2 / SDK 2 labels and UID 10000; prior CMD-only/UID 65532
images need rebuilding. Configurable-player agents must avoid hard-coded seats.
Official partial-draw scoring changes as described above. Old web/source intake
and fixed block evaluation APIs remain legacy; use only `triad_uno.event` for
the new event. Full protocol history stays available.

See RUNNING.md for exact commands, measured hardware snapshot, proposed approval-
gated 12-team test, resource semantics, remaining risks and artifact privacy.

## Verification performed (2026-10-11)

- Organizer event-relevant regressions: 117 passed; existing soak checks: 2
  passed, including the 10,000-seed invariant/replay check.
- Participant SDK: 15 passed, 1 skipped because Windows symlink creation was
  unavailable. Benchmark agent: 66 passed. Total: 200 passed, 1 skipped.
- Python and TypeScript SDK smoke checks: 8 checks passed each. Vendor content
  synchronization, source compilation, example JSON validation and Git whitespace
  checks passed.
- Schedule-only scale check: 100 teams, 100 appearances each, 2,500 tables;
  exactly 25 appearances in each seat per team. With debugging seed 123, all
  4,950 opponent pairs met and the maximum pair repetition was 4. This measures
  scheduling, not container throughput.
- The legacy registration/upload server integration test stalled and was excluded
  from the final event-runtime run; that out-of-scope portal is not claimed tested.
- No Docker images were built, participant containers launched, actual tournaments
  run, or GPU workloads executed. Read-only hardware inspection found 12 logical
  CPUs, approximately 15.65 GiB physical RAM (5.33 GiB available at inspection),
  and an RTX 4050 Laptop GPU with 6,141 MiB VRAM at 52 C. The Docker Linux daemon
  was offline. Actual capacity, image lifecycle, CUDA overlap, scored-game
  concurrency, thermal safety and cleanup still require the approval-gated
  verification described in RUNNING.md.

## Hardware verification follow-up (2026-10-12)

- Fixed the CUDA fixture's local model import precedence when reusing a cached
  dependency image with an unrelated module of the same name.
- Preserved bounded participant stderr diagnostics from hardware probes.
- Fixed Docker telemetry races during sequential container exits with bounded
  resampling. Stable failures, missing samples for live containers and telemetry
  timeouts remain fatal. Four targeted watchdog/telemetry checks passed.
- The guarded four-context CUDA probe passed, including 30 inference requests
  per agent and four overlapping requests, with confirmed cleanup.
- This verification uses a cached Torch 2.6.0+cu124 dependency image and an
  enforced 768 MiB per-agent RAM cap; normal SDK template defaults remain 1 GiB.
  Docker's idle WSL filesystem cache was reclaimed before event admission.
  Live manifests, private schedules and telemetry remain outside Git.
- The approved 12-team CUDA event completed all 15 games in 524.76 seconds:
  five appearances each, zero faults/fallbacks, peak 54°C and 499 MiB GPU memory.
  Hash checks and completed-run resume passed; all containers/leases were released.
  Scored games used one worker due to host RAM. See HARDWARE-VERIFICATION.md for
  standings, measurements, limitations and exact artifact paths. All 72
  event-runtime regressions passed after the telemetry fix.

## PRISM-TT branch delivery and upstream integration

- Integrated current organizer main and SDK/benchmark master branches into
  separate `implementation/event-runtime` branches. Retained upstream legacy
  parallel workers and local evaluator tooling alongside the official image-only
  event entrypoint.
- Resolved host-slot conflicts using cross-platform locks and atomic profile
  writes, and retained both upstream cache ignores and private-artifact ignores.
- Updated upstream bundled local evaluators and their hash/revision provenance
  to the merged organizer. Their local match tools now accept configurable UNO
  players and initial hands; UNO has no deck-count command-line option.
- Canonicalized local evaluator vendor paths and hashes for Windows/Linux
  portability, and pinned bundled text files to LF endings. Removed trailing
  blank lines from two new runtime modules for clean release diffs.
- Vendor synchronization no longer requires the optional personal `uno-agent`
  folder, so the three published repositories can be cloned independently.
- Fixed two upstream legacy-worker integration issues: deadline-free startup
  admission now waits rather than returning immediately, and attempt renewal
  starts before submission preparation. The threaded regression explicitly
  covers preparation and execution longer than a lease, with a one-second
  lease to allow Windows/SQLite scheduling jitter. Its GPU accounting check
  uses explicit host capacity rather than depending on an outdated allowance.
- Pre-push checks: SDK 21 passed/1 Windows skip; benchmark 72 passed. Organizer
  regression passed 127 checks initially, then all eight affected threaded
  checks passed after fixes. Snapshot hashes, provenance, synchronization and
  whitespace checks passed. Legacy portal integration and the previously passed
  soak checks were excluded from this release regression run.

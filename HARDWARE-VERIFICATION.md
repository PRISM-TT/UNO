# Approved CUDA verification — 2026-10-12

The 12-team event completed successfully: 15 scored games, exactly five
appearances per team, four players, one fixed deck, seven initial cards and
5/3/2/1 position points. Duration including preflight: 524.76 seconds (8m 45s).
There were zero participant faults and zero fallbacks.

The ordinary randomized quota scheduler covered 61 of 66 possible opponent
pairs; maximum pair repetition was three. Every team's seat counts were a
permutation of 2/1/1/1. Total awarded points were 165. Result and private trace
hashes passed verification. Completed-run resume returned identical standings
without replaying games.

## CUDA concurrency and measurements

The separate guarded probe passed with four live CUDA contexts, four overlapping
inference requests, 30 successful inferences per agent (120 total), model/CUDA
self-tests and confirmed cleanup. This verifies concurrent CUDA access and
request overlap; it does not establish simultaneous kernel execution.

This machine ran one scored table at a time because of available RAM. It did
not verify overlapping scored games or capacity for larger participant models.

| Measurement | Observed peak |
| --- | ---: |
| GPU temperature (probe and event) | 54°C |
| GPU memory (probe and event) | 499 MiB |
| GPU utilization (probe and event) | 9% |
| Concurrent participant containers | 4 |
| Container RAM | 480.6 MiB |
| Combined participant RAM per sample | 1,920.6 MiB |
| Combined container CPU per sample | 122.87% (about 1.23 CPU cores) |
| Overlapping scored games | 1 |

These are sampled measurements, not guaranteed instantaneous maxima. GPU
telemetry was collected on the host; CPU and RAM came from Docker stats. The
fixture is a small untrained model, so this is an execution-contract check,
not a heavy GPU stress test or a competitive model evaluation.

The independent watchdog enforced the 80°C cutoff and aborted on telemetry,
CUDA/driver or heartbeat failures. No clocks or power limits were changed.
All test containers and resource leases were removed at completion; the final
snapshot showed 0 MiB GPU allocation, 0% utilization and 53°C.

## Standings

All teams played five games with zero faults and fallbacks. Percentages are
points divided by the leader's points, multiplied by 100. Equal totals share rank.

| Team | Points | Leader percentage | Wins |
| --- | ---: | ---: | ---: |
| team#6 | 18 | 100.00% | 2 |
| team#8 | 17 | 94.44% | 2 |
| team#2 | 16 | 88.89% | 2 |
| team#3 | 16 | 88.89% | 2 |
| team#4 | 16 | 88.89% | 2 |
| team#10 | 15 | 83.33% | 1 |
| team#5 | 15 | 83.33% | 1 |
| team#11 | 13 | 72.22% | 1 |
| team#7 | 11 | 61.11% | 1 |
| team#9 | 11 | 61.11% | 1 |
| team#1 | 10 | 55.56% | 0 |
| team#12 | 7 | 38.89% | 0 |

## Fixture and corrections

The verification image reused an existing cached Torch 2.6.0+cu124 dependency
image; the version was asserted during the build. UNO's own SDK, model weights
and agent entrypoint were packaged over that base. A name collision in the
cached base exposed a fixture import bug, corrected by explicitly prioritizing
the fixture's model directory. The enforced verification RAM cap was 768 MiB
per agent; standard SDK image defaults remain 1 GiB. CPU, scratch and GPU
reservations were 0.5 CPU, 128 MiB and 512 MiB per agent respectively.

Earlier attempts stopped safely on initialization and container-exit telemetry
errors. The telemetry reader now performs bounded resampling while containers
exit sequentially, retaining fatal behavior for stable failures and missing
live samples. All 72 event-runtime regression tests passed after the fix.

## Retained artifacts and repeat commands

Paths below are relative to the outer workspace. Live artifacts are ignored by
Git. Only standings and this sanitized report are intended for publication;
private plans and traces contain seeds, hands and participant checkpoints.

- `event-output/cuda-12.json`: accepted manifest and immutable fixture digest.
- `event-output/Dockerfile.cached-cuda`: exact verification image recipe.
- `verification-output/probe-4-oct12/`: concurrent-context/request evidence.
- `verification-output/scored-12-oct12-run/`: capacity, telemetry, verification
  summary and round standings; `round/` also contains private integrity records.

From the outer workspace, resume the completed round (no games are pending):

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'UNO/src')
python -m triad_uno.event event-output/cuda-12.json --output verification-output/scored-12-oct12-run/round
Get-Content verification-output/scored-12-oct12-run/round/standings.json -Raw | ConvertFrom-Json | Format-Table rank,team,games,total_points,relative_score,participant_faults,fallbacks
```

For another approved hardware run, use fresh output directories with the guarded
commands in RUNNING.md. Recheck available RAM after Docker starts. Idle WSL
filesystem cache retained after an earlier probe was reclaimed before this
event; admission and thermal safety checks were not bypassed.

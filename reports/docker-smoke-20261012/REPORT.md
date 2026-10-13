# UNO Docker smoke test — 12 October 2026

Built the supplied unoEngine Dockerfile as Linux/amd64 and ran the supplied UNO organizer's official image-only event path on Docker Desktop. Four benchmark copies played three complete games, with lifecycle and restart/checkpoint preflight before the matches. This tests CPU protocol inference; no UNO ML model or CUDA path was tested.

Three games completed with **zero participant faults and zero fallbacks**, across 402 turns. Total event time including preflight was **9.06 seconds**. Individual match execution times were **2.22, 1.16, and 4.79 seconds**. Container startup/cleanup is included in these match durations. macOS CPU emulation timings are not GPU-server performance measurements.

The immutable image digest, exact repository commits, manifest, accepted results, hidden game traces, per-request timings, diagnostics, stderr, and console output are retained in this directory. `round/private-preflight.json` records the real container lifecycle/restart checks. All participant containers were cleaned up and the resource ledger has no remaining leases.

The initial temporary registry push failed due to Docker Desktop loopback routing. It was unnecessary: the local image already had a verified repository digest, and the event used that immutable reference with offline runtime pulls. The registry was removed. This preparation failure is retained in `image-push.log`; it was not an UNO inference failure.

The event source snapshots are archived beside this report. The runner's temporary source path can be replaced with the extracted `UNO/src` path to reproduce the run in a fresh output directory.

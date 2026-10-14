# Approved dependency bases

The default SDK shared GPU template uses the official, publicly hosted
`pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime` image pinned to:

```dockerfile
FROM pytorch/pytorch@sha256:c16f4c749e2d9e96878875cdf6cc45cddda1d1a36fddd371dd6f2360f1b6e2a2
```

Pull this digest on the organizer host and use `examples/approved-bases.json`
as the top-level field in the event manifest. No custom build, upload, account
or registry hosting is needed. Teams can build `Dockerfile.gpu.shared` directly.
The official image includes Python, PyTorch and CUDA runtime dependencies.
CUDA 12.8 builds include NVIDIA Blackwell support. Validate the target GPU and
host driver during event rehearsal; an RTX 4070 smoke test is not a hardware
validation of Blackwell.

## Optional custom base

Build the common runtime once. Publish it to a registry participants can read,
then approve its immutable linux/amd64 repository digest. This directory's
Dockerfile contains dependencies only, never participant code or model weights.
The default is Python 3.11 with PyTorch 2.7.1/CUDA 12.8 runtime libraries. CPU
PyTorch can use `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu`.
These are inference libraries; the host supplies the NVIDIA driver.

```sh
docker build --platform linux/amd64 -f deploy/shared-base/Dockerfile \
  -t YOUR_REGISTRY/uno-ml-base:v1 deploy/shared-base
docker push YOUR_REGISTRY/uno-ml-base:v1
docker image inspect YOUR_REGISTRY/uno-ml-base:v1 \
  --format '{{index .RepoDigests 0}}'
```

`YOUR_REGISTRY` is a placeholder; replace it before running the commands.
Use the returned repository@sha256 reference, not the local image ID. A rebuild
may change the digest; publish and approve updates explicitly. Pin the upstream
Python image using `--build-arg PYTHON_BASE=python@sha256:ACTUAL_DIGEST` when
rebuilding. `/opt/uno-runtime/requirements.frozen.txt` records the installed
package versions; preserve the build inputs as well as this inventory.

Add the real base digest to the organizer-only event manifest:

```json
"approved_bases": ["YOUR_REGISTRY/uno-ml-base@sha256:ACTUAL_DIGEST"]
```

Preload both bases and team images before the offline event. With a nonempty
list, every submission must extend at least one approved base. Approve a CPU
base too for mixed CPU/GPU rosters. The evaluator compares exact RootFS layer
prefixes against locally inspected, digest-pinned bases. Tags and participant
claims do not authorize exemptions. The longest matching approved prefix is
exempt; all subsequent uncompressed layer tar bytes must fit 1.5 GiB.

Participants use `unoSDK/Dockerfile.gpu.shared` with
`--build-arg UNO_DEPENDENCY_BASE=THE_PUBLISHED_DIGEST`. Do not reinstall the
base runtime. To exempt additional third-party packages, put them in a new
organizer-controlled dependency base and approve its new digest. Code and
weights never belong in an exempt base. Keep algorithm code, models and other
assets in the frozen submission; source/archive limits still apply separately.

When preparing an event, pass `--approved-base DIGEST` to `tools/prepare_event.py`
(repeat to allow several bases); admission and hardware verification use the
resulting manifest. To measure before preflight:

```sh
python tools/check_submission_size.py --repo /path/to/team --revision HEAD \
  --image TEAM_DIGEST --approved-base BASE_DIGEST --json
```

Without approved bases, legacy whole-image admission remains strict. There is
no automatic dependency classification. Anything added after the approved base,
including installed packages, compressed files, build-generated weights,
deleted/overwritten files and layer metadata, counts toward the layer budget.
This is conservative storage accounting; it does not unpack arbitrary compressed
assets or enforce a separate limit on their decoded size. Archive intake does
bound uncompressed extraction. RAM, VRAM and execution limits are unchanged.

"""Immutable Docker image admission and hardened event commands."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from .event_resources import ResourceLimits
from .limits import validate_image_size

IDENTITY = "triad-uno-v1"
Backend = Literal["docker", "local"]


def docker_available() -> bool:
    return shutil.which("docker") is not None


def validate_image_reference(image: str) -> str:
    if not isinstance(image, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}", image
    ):
        raise ValueError(
            "image must be registry/repository@sha256:<64 lowercase hex digits>"
        )
    return image


@dataclass(frozen=True)
class ImageSubmission:
    image: str
    image_id: str
    limits: ResourceLimits


def inspect_image(image: str, policy: ResourceLimits | None = None, approved_bases=()) -> ImageSubmission:
    validate_image_reference(image)
    policy = policy or ResourceLimits()
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    data = json.loads(result.stdout)[0]
    validate_image_size(data, image, approved_bases)
    if data.get("Os") != "linux" or data.get("Architecture") != "amd64":
        raise ValueError("submission must be a linux/amd64 image")
    if image not in data.get("RepoDigests", []):
        raise ValueError("image inspect did not confirm submitted immutable digest")
    config = data.get("Config", {})
    if config.get("Volumes"):
        raise ValueError("image VOLUME declarations bypass bounded scratch storage")
    if not isinstance(config.get("Entrypoint"), list) or not config["Entrypoint"]:
        raise ValueError("image requires exec-form ENTRYPOINT")
    if config["Entrypoint"][0] in ("/bin/sh", "sh", "/bin/bash", "bash"):
        raise ValueError(
            "shell entrypoints are unsupported; use exec-form agent command"
        )
    if config.get("User") not in ("10000", "10000:10000"):
        raise ValueError("image must declare USER 10000:10000")
    labels = config.get("Labels") or {}
    prefix = "org.triad-uno."
    if (
        labels.get(prefix + "protocol") != "1.0"
        or labels.get(prefix + "runtime") != "2"
        or labels.get(prefix + "sdk") != "uno-sdk-2"
    ):
        raise ValueError("image must declare protocol=1.0 and runtime=2 labels")
    gpu = labels.get(prefix + "gpu")
    if gpu not in ("true", "false"):
        raise ValueError("gpu label must be true or false")
    limits = ResourceLimits(
        cpu=float(labels[prefix + "cpu"]),
        ram_bytes=int(labels[prefix + "ram-bytes"]),
        scratch_bytes=int(labels[prefix + "scratch-bytes"]),
        gpu_bytes=int(labels[prefix + "gpu-bytes"]),
        max_processes=int(labels[prefix + "pids"]),
        startup_seconds=policy.startup_seconds,
        decision_seconds=policy.decision_seconds,
    )
    if (limits.gpu_bytes > 0) != (gpu == "true"):
        raise ValueError("gpu flag and requested GPU memory disagree")
    for field in ("cpu", "ram_bytes", "scratch_bytes", "gpu_bytes", "max_processes"):
        if getattr(limits, field) > getattr(policy, field):
            raise ValueError("image exceeds event per-agent " + field + " limit")
    return ImageSubmission(image, data["Id"], limits)


def docker_run_command(
    image: str,
    seat: int,
    limits: Any,
    gpu: bool = False,
    gpu_device: str | None = None,
    execution_id: str | None = None,
) -> list[str]:
    """Build the official non-networked, non-root container argv."""
    validate_image_reference(image)
    if gpu and not gpu_device:
        raise ValueError("GPU agents require an explicitly allocated device")
    if execution_id and not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", execution_id):
        raise ValueError("invalid execution identifier")
    command = [
        "docker",
        "run",
        "--rm",
        "--interactive",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--no-healthcheck",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        "10000:10000",
        "--cpus",
        str(limits.cpu),
        "--memory",
        str(limits.ram_bytes),
        "--memory-swap",
        str(limits.ram_bytes),
        "--pids-limit",
        str(limits.max_processes),
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size={limits.scratch_bytes}",
        "--env",
        "HOME=/tmp",
        "--env",
        "XDG_CACHE_HOME=/tmp/.cache",
        "--env",
        "PYTHONUNBUFFERED=1",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--log-driver=none",
        "--label",
        "org.triad-uno.participant=true",
        "--stop-timeout",
        "2",
        "--name",
        f"triad-uno-{execution_id or uuid.uuid4().hex}-{uuid.uuid4().hex}-seat-{seat}",
    ]
    if execution_id:
        command.extend(["--label", "org.triad-uno.verification=" + execution_id])
    if gpu_device:
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", gpu_device):
            raise ValueError("invalid allocated GPU device identifier")
        command.extend(["--gpus", "device=" + gpu_device])
        command.extend(
            [
                "--env",
                "NVIDIA_VISIBLE_DEVICES=" + gpu_device,
                "--env",
                "CUDA_VISIBLE_DEVICES=0",
                "--env",
                "UNO_GPU_MEMORY_BYTES=" + str(limits.gpu_bytes),
            ]
        )
    else:
        # Also override image-provided NVIDIA visibility on hosts whose
        # default OCI runtime is NVIDIA-capable.
        command.extend(
            ["--env", "NVIDIA_VISIBLE_DEVICES=void", "--env", "CUDA_VISIBLE_DEVICES="]
        )
    command.append(image)
    return command


def resolve_backend(backend: Backend, trusted_development: bool = False) -> Backend:
    if backend not in ("local", "docker"):
        raise ValueError("backend must be local or docker")
    if backend == "local" and not trusted_development:
        raise RuntimeError(
            "local subprocess execution is trusted-development-only; use Docker for evaluation"
        )
    if backend == "docker" and not docker_available():
        raise RuntimeError("Docker is required for official evaluation")
    return backend

"""Phase 3 resource admission: fixed eval config, no silent mid-run changes.

Provisional defaults for benchmarking (see docs/protocol.md §6 and
docs/match_worker.md). A final evaluation run freezes one MatchResources
instance in its manifest; changing limits/concurrency creates a new
evaluation configuration.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

# In-container tmpfs mount target; assembled to avoid a bare host temp path.
TMPFS_MOUNT = "/" + "tmp"


@dataclass(frozen=True)
class MatchResources:
    """Per-agent allowances + worker-wide concurrency."""

    match_concurrency: int = 1
    cpu_per_agent: float = 1.0
    ram_per_agent_gib: float = 4.0
    gpu_mem_per_agent_gib: float = 8.0
    startup_deadline_s: float = 60.0
    decision_deadline_s: float = 5.0
    startup_concurrency: int = 1
    tmp_gib: float = 1.0
    # Informational mirrors of protocol bounds (enforced in protocol.py).
    checkpoint_mib: float = 1.0
    line_mib: float = 4.0
    stderr_mib: float = 10.0

    def docker_flags(self, *, gpu: bool) -> list[str]:
        """Isolation + limit flags shared by every agent container."""
        flags = [
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "65532:65532",
            "--memory",
            f"{self.ram_per_agent_gib:g}g",
            "--cpus",
            f"{self.cpu_per_agent:g}",
            "--pids-limit",
            "128",
            "--tmpfs",
            f"{TMPFS_MOUNT}:size={self.tmp_gib:g}G,mode=1777",
        ]
        if gpu:
            flags += ["--gpus", "all"]
        return flags


@dataclass
class AdmissionController:
    """Bounds concurrent matches and sequentializes startups.

    Docker RAM limits do not cap VRAM: GPU admission here is accounting
    only (4 x 8 GiB allowance vs host total). Real VRAM is monitored
    (see gpu.py); over-subscription marks the worker unhealthy instead
    of silently degrading games.
    """

    resources: MatchResources = field(default_factory=MatchResources)
    host_cpus: float = 9.0
    host_ram_gib: float = 50.0
    host_gpu_gib: float = 48.0

    def __post_init__(self) -> None:
        """Create the match and startup semaphores from the resources."""
        self._match_sem = threading.Semaphore(self.resources.match_concurrency)
        self._startup_sem = threading.Semaphore(self.resources.startup_concurrency)

    def check_static(self) -> str | None:
        """Reject impossible configs before any game starts."""
        r = self.resources
        need_cpu = 4 * r.cpu_per_agent
        need_ram = 4 * r.ram_per_agent_gib
        need_gpu = 4 * r.gpu_mem_per_agent_gib
        if need_cpu > self.host_cpus:
            return f"needs {need_cpu:g} CPUs, host has {self.host_cpus:g}"
        if need_ram > self.host_ram_gib:
            return f"needs {need_ram:g} GiB RAM, host has {self.host_ram_gib:g}"
        if need_gpu > self.host_gpu_gib:
            return f"needs {need_gpu:g} GiB GPU allowance, host has {self.host_gpu_gib:g}"
        return None

    def acquire_match(self, timeout: float | None = None) -> bool:
        """Acquire a match slot, blocking up to timeout seconds (or forever)."""
        return self._match_sem.acquire(timeout=timeout if timeout is not None else -1)

    def release_match(self) -> None:
        """Release a previously acquired match slot."""
        self._match_sem.release()

    def acquire_startup(self, timeout: float | None = None) -> bool:
        """Acquire the startup slot, blocking up to timeout seconds (or forever)."""
        return self._startup_sem.acquire(timeout=timeout if timeout is not None else -1)

    def release_startup(self) -> None:
        """Release a previously acquired startup slot."""
        self._startup_sem.release()

"""Phase 3 resource admission: fixed eval config, no silent mid-run changes.

Provisional defaults for benchmarking (see docs/protocol.md §6 and
docs/match_worker.md). A final evaluation run freezes one MatchResources
instance in its manifest; changing limits/concurrency creates a new
evaluation configuration.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, TypedDict, cast

from .host_slots import HostSlots
from .limits import MAX_RAM_BYTES

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

# In-container tmpfs mount target; assembled to avoid a bare host temp path.
TMPFS_MOUNT = "/" + "tmp"
MAX_GPU_MEM_PER_AGENT_GIB = 1.0


class ResourceSettings(TypedDict, total=False):
    """Organizer-configurable budgets frozen into an evaluation."""

    match_concurrency: int
    cpu_per_agent: float
    ram_per_agent_gib: float
    gpu_mem_per_agent_gib: float
    startup_deadline_s: float
    decision_deadline_s: float
    startup_concurrency: int
    tmp_gib: float


RESOURCE_KEYS = frozenset(ResourceSettings.__optional_keys__)


def resource_settings(values: Mapping[str, object]) -> MatchResources:
    """Parse and validate the supported resource settings."""
    unknown = set(values) - RESOURCE_KEYS
    if unknown:
        msg = f"unknown resource settings: {sorted(unknown)}"
        raise ValueError(msg)
    return MatchResources(**cast("ResourceSettings", dict(values)))


@dataclass(frozen=True)
class MatchResources:
    """Per-agent allowances + worker-wide concurrency."""

    match_concurrency: int = 1
    cpu_per_agent: float = 1.0
    ram_per_agent_gib: float = 1.0
    gpu_mem_per_agent_gib: float = MAX_GPU_MEM_PER_AGENT_GIB
    startup_deadline_s: float = 60.0
    decision_deadline_s: float = 5.0
    startup_concurrency: int = 1
    tmp_gib: float = 1.0
    # Informational mirrors of protocol bounds (enforced in protocol.py).
    checkpoint_mib: float = 1.0
    line_mib: float = 4.0
    stderr_mib: float = 10.0

    def __post_init__(self) -> None:
        """Reject invalid pool sizes and resource budgets before starting work."""
        for concurrency in (self.match_concurrency, self.startup_concurrency):
            if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
                msg = "match/startup concurrency must be positive integers"
                raise ValueError(msg)
        for value in (
            self.cpu_per_agent,
            self.ram_per_agent_gib,
            self.gpu_mem_per_agent_gib,
            self.startup_deadline_s,
            self.decision_deadline_s,
            self.tmp_gib,
        ):
            if not math.isfinite(value) or value <= 0:
                msg = "resource limits and deadlines must be finite and positive"
                raise ValueError(msg)
        if self.gpu_mem_per_agent_gib > MAX_GPU_MEM_PER_AGENT_GIB:
            msg = f"GPU allowance per agent cannot exceed {MAX_GPU_MEM_PER_AGENT_GIB:g} GiB"
            raise ValueError(msg)
        if self.ram_per_agent_gib * 1024**3 > MAX_RAM_BYTES:
            raise ValueError("RAM allowance per agent cannot exceed 1 GiB")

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
            "--memory-swap",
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
    only (4 x 1 GiB allowance vs host total). Real VRAM is monitored
    (see gpu.py); over-subscription marks the worker unhealthy instead
    of silently degrading games.
    """

    resources: MatchResources = field(default_factory=MatchResources)
    host_cpus: float = 9.0
    host_ram_gib: float = 50.0
    host_gpu_gib: float = 48.0
    lock_dir: Path | None = None
    unhealthy_reason: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Create the match and startup semaphores from the resources."""
        self._match_sem = threading.Semaphore(self.resources.match_concurrency)
        self._startup_sem = threading.Semaphore(self.resources.startup_concurrency)
        self._health_lock = threading.Lock()
        for value in (self.host_cpus, self.host_ram_gib, self.host_gpu_gib):
            if not math.isfinite(value) or value < 0:
                msg = "host capacities must be finite and non-negative"
                raise ValueError(msg)
        self._held = threading.local()
        self._host_slots = (
            None
            if self.lock_dir is None
            else HostSlots(
                self.lock_dir,
                {
                    "resources": asdict(self.resources),
                    "cpus": self.host_cpus,
                    "ram_gib": self.host_ram_gib,
                    "gpu_gib": self.host_gpu_gib,
                },
            )
        )

    def close(self) -> None:
        """Close process-wide locks after all matches have finished."""
        if self._host_slots is not None:
            self._host_slots.close()

    def mark_unhealthy(self, reason: str) -> None:
        """Stop all matches sharing this controller after a cleanup failure."""
        with self._health_lock:
            if self.unhealthy_reason is None:
                self.unhealthy_reason = reason

    def check_static(self, *, gpu: bool = True) -> str | None:
        """Reject impossible configs before any game starts."""
        r = self.resources
        need_cpu = 4 * r.cpu_per_agent * r.match_concurrency
        need_ram = 4 * r.ram_per_agent_gib * r.match_concurrency
        need_gpu = 4 * r.gpu_mem_per_agent_gib * r.match_concurrency if gpu else 0
        if need_cpu > self.host_cpus:
            return f"needs {need_cpu:g} CPUs, host has {self.host_cpus:g}"
        if need_ram > self.host_ram_gib:
            return f"needs {need_ram:g} GiB RAM, host has {self.host_ram_gib:g}"
        if need_gpu > self.host_gpu_gib:
            return f"needs {need_gpu:g} GiB GPU allowance, host has {self.host_gpu_gib:g}"
        return None

    def acquire_match(self, timeout: float | None = None) -> bool:
        """Acquire a match slot, blocking up to timeout seconds (or forever)."""
        return self._acquire("match", self._match_sem, self.resources.match_concurrency, timeout)

    def reserve_match(self) -> Callable[[], None]:
        """Reserve a warm execution slot; return a thread-independent release."""
        self.acquire_match()
        slot = None
        if self._host_slots is not None:
            slot = self._held.match
            del self._held.match
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            if slot is not None:
                slot.close()
            self._match_sem.release()

        return release

    def release_match(self) -> None:
        """Release a previously acquired match slot."""
        self._release("match", self._match_sem)

    def acquire_startup(self, timeout: float | None = None) -> bool:
        """Acquire the startup slot, blocking up to timeout seconds (or forever)."""
        return self._acquire(
            "startup", self._startup_sem, self.resources.startup_concurrency, timeout
        )

    def release_startup(self) -> None:
        """Release a previously acquired startup slot."""
        self._release("startup", self._startup_sem)

    def _acquire(
        self, kind: str, semaphore: threading.Semaphore, count: int, timeout: float | None
    ) -> bool:
        started = time.monotonic()
        if not semaphore.acquire(timeout=timeout):
            return False
        if self._host_slots is None:
            return True
        try:
            remaining = (
                None if timeout is None else max(0.0, timeout - (time.monotonic() - started))
            )
            slot = self._host_slots.acquire(kind, count, remaining)
            if slot is not None:
                setattr(self._held, kind, slot)
                return True
        except BaseException:
            semaphore.release()
            raise
        semaphore.release()
        return False

    def _release(self, kind: str, semaphore: threading.Semaphore) -> None:
        if self._host_slots is not None:
            getattr(self._held, kind).close()
            delattr(self._held, kind)
        semaphore.release()

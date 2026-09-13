"""GPU presence + occupancy monitoring (shared A40, no hard partitions).

Enforcement granularity (publish before participants begin):
- Docker `--memory` caps system RAM, never VRAM.
- Four containers sharing one GPU cannot get hard VRAM partitions from
  Docker alone. This module *observes* VRAM via nvidia-smi (or torch as a
  fallback) and the worker *accounts* 8 GiB per GPU agent at admission.
- If post-match VRAM does not quiesce after cleanup, the worker marks
  itself unhealthy and stops scheduling (see match_worker.py) instead of
  letting a lingering process interfere with the next game.

All probes are best-effort and never raise: no GPU locally is a normal
development state, not an error.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field


@dataclass
class GpuReport:
    available: bool
    tool: str  # "nvidia-smi" | "torch" | "none"
    count: int = 0
    total_mib: int = 0
    used_mib: int = 0
    per_proc_mib: list[dict] = field(default_factory=list)
    note: str = ""


def _probe_nvidia_smi() -> GpuReport | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
        if out.returncode != 0:
            return None
        total = used = 0
        count = 0
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                t, u = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            total += t
            used += u
            count += 1
        if count == 0:
            return None
        per_proc: list[dict] = []
        p = subprocess.run(
            [exe, "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
        if p.returncode == 0:
            for line in p.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    per_proc.append({"pid": int(parts[0]), "used_mib": int(parts[1])})
        return GpuReport(available=True, tool="nvidia-smi", count=count,
                         total_mib=total, used_mib=used, per_proc_mib=per_proc)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _probe_torch() -> GpuReport | None:
    try:
        import torch
    except ImportError:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        count = torch.cuda.device_count()
        total = used = 0
        for i in range(count):
            props = torch.cuda.get_device_properties(i)
            total += props.total_memory // (1024 * 1024)
            used += torch.cuda.memory_allocated(i) // (1024 * 1024)
        return GpuReport(available=True, tool="torch", count=count,
                         total_mib=total, used_mib=used,
                         note="torch sees allocated tensors only, not all processes")
    except Exception:  # noqa: BLE001 — monitoring must never crash a match
        return None


def probe_gpu() -> GpuReport:
    """Return the best available GPU report; unavailable GPUs are normal."""
    for probe in (_probe_nvidia_smi, _probe_torch):
        rep = probe()
        if rep is not None:
            return rep
    return GpuReport(available=False, tool="none",
                     note="no nvidia-smi or torch+CUDA; CPU-only development state")


def format_report(rep: GpuReport) -> str:
    if not rep.available:
        return f"gpu: unavailable ({rep.note})"
    lines = [(f"gpu: {rep.count} device(s) via {rep.tool} "
              f"total={rep.total_mib}MiB used={rep.used_mib}MiB")]
    for proc in rep.per_proc_mib[:8]:
        lines.append(f"  pid={proc['pid']} used={proc['used_mib']}MiB")
    if rep.note:
        lines.append(f"  note: {rep.note}")
    return "\n".join(lines)

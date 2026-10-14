"""Write a reviewable image roster. This script never launches containers."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triad_uno.event import validate_manifest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--image", required=True, help="registry/repository@sha256:...")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--approved-base", action="append", default=[], help="organizer-approved dependency base digest; repeat for multiple bases")
parser.add_argument("--teams", type=int, default=12)
parser.add_argument("--appearances", type=int, default=5)
parser.add_argument("--players", type=int, choices=[4], default=4, help="UNO requires four players")
parser.add_argument("--initial-hand-size", type=int, default=7)
parser.add_argument("--points", type=float, nargs="+", default=[5, 3, 2, 1])
parser.add_argument("--workers", type=int, default=1)
parser.add_argument("--host-cpu", type=float, default=4)
parser.add_argument("--host-ram-gib", type=float, default=4)
parser.add_argument("--host-scratch-gib", type=float, default=1)
parser.add_argument("--host-lock-dir", type=Path, required=True)
parser.add_argument("--gpu-device", help="allocated NVIDIA UUID, index, or MIG device")
parser.add_argument("--gpu-mib", type=int, default=6141)
parser.add_argument("--gpu-shared", action="store_true")
parser.add_argument("--gpu-agent-cap", type=int, default=4)
parser.add_argument("--seed", type=int)
args = parser.parse_args()
gib = 1024**3
manifest = {
    "approved_bases":args.approved_base,
    "game":{"players":args.players,"initial_hand_size":args.initial_hand_size,"position_points":args.points,"max_turns":1000},
    "appearances":args.appearances,"workers":args.workers,
    "teams":[{"team":f"team#{i}","image":args.image} for i in range(1,args.teams+1)],
    "agent_policy":{"cpu":1,"ram_bytes":gib,"scratch_bytes":128*1024**2,"max_processes":64,
                    "gpu_bytes":gib if args.gpu_device else 0,"startup_seconds":60,"decision_seconds":5},
    "host":{"cpu":args.host_cpu,"ram_bytes":int(args.host_ram_gib*gib),"scratch_bytes":int(args.host_scratch_gib*gib),
            "gpu_devices":{args.gpu_device:args.gpu_mib*1024**2} if args.gpu_device else {},
            "gpu_mode":"shared" if args.gpu_shared else "exclusive","gpu_max_agents_per_device":args.gpu_agent_cap,
            "gpu_memory_fraction":.8,"lock_dir":str(args.host_lock_dir.resolve())},
    "runtime":{"max_restarts":2,"match_timeout":600,"allocation_timeout":600,"stdout_limit":67108864}}
if args.seed is not None:
    manifest["seed"] = args.seed
audit = validate_manifest(manifest)[-1]
args.output.parent.mkdir(parents=True,exist_ok=True)
if args.output.exists():
    parser.error("output exists; choose a new filename so frozen configurations cannot be overwritten")
args.output.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
print(json.dumps(audit,indent=2))

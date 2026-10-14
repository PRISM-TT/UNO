"""Inspect and preflight one immutable submission against an event manifest."""
import argparse
import json
from pathlib import Path
from .event import validate_manifest
from .event_preflight import preflight
from .event_resources import ResourcePool
from .event_submissions import inspect_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    config, _, policy, _, _ = validate_manifest(manifest)
    item = inspect_image(args.image, policy, approved_bases=manifest.get("approved_bases", []))
    if args.inspect_only:
        print(item)
        return
    if item.limits.gpu_bytes:
        parser.error("GPU preflight must use the guarded hardware verifier")
    pool = ResourcePool(**manifest["host"])
    try:
        print(json.dumps(preflight(item, config, pool), indent=2))
    finally:
        pool.close()


if __name__ == "__main__":
    main()

"""Refresh/check independent UNO protocol vendors. No engine code goes into images."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "UNO" / "src" / "triad_uno"


def sync(check=False):
    targets = [ROOT / "unoSDK/src/uno_agent", ROOT / "unoEngine/src/uno_benchmark"]
    personal_agent = ROOT / "uno-agent/src/uno_agent"
    if personal_agent.exists():
        targets.append(personal_agent)
    files = [SOURCE / "protocol.py", *sorted((SOURCE / "schemas").glob("*.json"))]
    for target in targets:
        hashes = {}
        for source in files:
            relative = source.relative_to(SOURCE)
            # Normalize line endings so hashes are identical across checkouts.
            content = source.read_text(encoding="utf-8")
            destination = target / relative
            hashes[str(relative).replace("\\", "/")] = hashlib.sha256(content.encode()).hexdigest()
            if check:
                if not destination.exists() or destination.read_text(encoding="utf-8") != content:
                    raise ValueError("stale vendor: " + str(destination))
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(content, encoding="utf-8", newline="\n")
        metadata = {"source_repository": "UNO", "source_revision": "event-runtime-v2", "sha256": hashes}
        vendor = target / "VENDOR.json"
        if check:
            if json.loads(vendor.read_text()) != metadata:
                raise ValueError("stale VENDOR manifest")
        else:
            vendor.write_text(json.dumps(metadata, indent=2) + "\n")
    for template in (ROOT / "unoSDK/templates/typescript/src", ROOT / "unoEngine/templates/typescript/src"):
        if not template.exists():
            continue
        for source in files[1:]:
            destination = template / "schemas" / source.name
            if check:
                if destination.read_text() != source.read_text():
                    raise ValueError("stale TypeScript schema: " + str(destination))
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(source.read_text(), newline="\n")
    print("SDK vendors verified" if check else "SDK vendors refreshed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    sync(parser.parse_args().check)

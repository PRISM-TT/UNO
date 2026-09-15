"""Minimal stdlib protocol agent used as a submission fixture in engine tests.

This file is copied verbatim into test submission archives as ``src/agent.py``
and executed as a child process. It always answers the canonical first legal
action and echoes the checkpoint, so it never triggers an organizer fallback.
It depends only on the standard library and speaks the protocol directly; it
does not import the engine (a participant agent must stand alone).
"""

from __future__ import annotations

import json
import sys
from typing import Any

JsonDict = dict[str, Any]


def _send(message: JsonDict) -> None:
    """Write one protocol message as a newline-JSON line to stdout."""
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def main() -> None:
    """Run the newline-JSON protocol loop until game_over."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        message: JsonDict = json.loads(line)
        message_type = message.get("type")
        if message_type == "initialize":
            _send({"type": "ready", "request_id": message["request_id"], "agent_state": None})
        elif message_type == "act":
            legal = message["observation"]["legal_actions"]
            if not legal:
                sys.stderr.write("fixture agent: no legal actions\n")
                sys.exit(1)
            _send(
                {
                    "type": "action",
                    "request_id": message["request_id"],
                    "action_id": legal[0]["action_id"],
                    "agent_state": message.get("agent_state"),
                }
            )
        elif message_type == "game_over":
            _send({"type": "done", "request_id": message["request_id"]})
            return


if __name__ == "__main__":
    main()

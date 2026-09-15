"""Python agent SDK for Triad UNO v1.

Subclass :class:`UnoAgent`, implement :meth:`select_action`, and call
:func:`run_agent` from your entrypoint::

    from triad_uno.sdk import UnoAgent, run_agent

    class MyAgent(UnoAgent):
        def select_action(self, observation, agent_state):
            return observation["legal_actions"][0]["action_id"], None

    if __name__ == "__main__":
        run_agent(MyAgent())

Rules your agent must follow (enforced by the organizer):

- Read newline-JSON from stdin, write protocol replies to stdout **only**.
- Log diagnostics to stderr via :func:`log` (never ``print()`` to stdout).
- Echo the current ``request_id`` exactly; ``a0..`` ids die with the request.
- Return an optional JSON checkpoint (<= 1 MiB) as the second tuple item;
  oversized checkpoints invalidate the whole response.
- Be correct after a restart: any in-memory state may vanish between turns.
  Reconstruct from ``observation["history"]`` + ``agent_state``.
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any

from . import protocol

JsonDict = dict[str, Any]
Checkpoint = Any


def log(*parts: Any) -> None:
    """Write diagnostics to stderr (stdout is protocol-only)."""
    print(*parts, file=sys.stderr, flush=True)


class UnoAgent:
    """Base class for Python agents."""

    def on_initialize(  # pylint: disable=unused-argument
        self, game_id: str, seat: int, config: JsonDict
    ) -> Checkpoint:
        """Called once per game. Return the initial checkpoint (or None)."""
        return None

    def select_action(
        self, observation: JsonDict, agent_state: Checkpoint
    ) -> tuple[str, Checkpoint]:
        """Return ``(action_id, new_agent_state)``.

        ``new_agent_state`` of None keeps the previous checkpoint.
        """
        raise NotImplementedError

    def on_game_over(  # pylint: disable=unused-argument
        self, outcome: JsonDict, final_observation: JsonDict, agent_state: Checkpoint
    ) -> None:
        """Called once per game before the container is destroyed."""
        return

    # -- protocol loop ----------------------------------------------------

    def run(self) -> None:
        """Run the newline-JSON protocol loop on stdin/stdout."""
        stdin = sys.stdin
        for raw in stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                log("sdk: ignoring non-JSON input line")
                continue
            err = protocol.validate_organizer_message(msg)
            if err is not None:
                log(f"sdk: invalid organizer message: {err}")
                continue
            mtype = msg["type"]
            if mtype == "initialize":
                self._handle_initialize(msg)
            elif mtype == "act":
                self._handle_act(msg)
            elif mtype == "game_over":
                self._handle_game_over(msg)
                return

    def _handle_initialize(self, msg: JsonDict) -> None:
        """Answer one initialize request; exit(1) on agent fault."""
        try:
            # pylint: disable=assignment-from-none  # hook returns Checkpoint (= Any); None is valid
            state = self.on_initialize(msg["game_id"], msg["seat"], msg.get("config", {}))
        except Exception:  # pylint: disable=broad-exception-caught  # noqa: BLE001 — crash loudly; organizer restarts us
            traceback.print_exc(file=sys.stderr)
            sys.exit(1)
        if state is not None and not protocol.is_checkpoint_ok(state):
            log("sdk: initial checkpoint oversized; sending null")
            state = None
        self._send(protocol.build_ready(msg["request_id"], state))

    def _handle_act(self, msg: JsonDict) -> None:
        """Answer one act request; exit(1) on agent fault or bad response."""
        try:
            action_id, new_state = self.select_action(msg["observation"], msg.get("agent_state"))
        except Exception:  # pylint: disable=broad-exception-caught  # noqa: BLE001 — crash loudly; organizer restarts us
            traceback.print_exc(file=sys.stderr)
            sys.exit(1)
        if not isinstance(action_id, str):
            log("sdk: select_action must return a string action_id")
            sys.exit(1)
        if new_state is not None and not protocol.is_checkpoint_ok(new_state):
            log("sdk: checkpoint exceeds 1 MiB; failing this response")
            sys.exit(1)
        self._send(protocol.build_action(msg["request_id"], action_id, new_state))

    def _handle_game_over(self, msg: JsonDict) -> None:
        """Answer one game_over request; exit(1) on agent fault."""
        try:
            self.on_game_over(msg["outcome"], msg.get("final_observation", {}), None)
        except Exception:  # pylint: disable=broad-exception-caught  # noqa: BLE001 — crash loudly; organizer restarts us
            traceback.print_exc(file=sys.stderr)
            sys.exit(1)
        self._send(protocol.build_done(msg["request_id"]))

    def _send(self, msg: JsonDict) -> None:
        """Write one protocol line to stdout."""
        sys.stdout.write(protocol.dumps_line(msg) + "\n")
        sys.stdout.flush()


def run_agent(agent: UnoAgent) -> None:
    """Run an agent's protocol loop until game_over."""
    agent.run()

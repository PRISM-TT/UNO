#!/usr/bin/env python3
"""Stateful counter agent: demonstrates checkpoint + restart recovery.

Checkpoint {"count": n} increments once per decision. After a crash the
organizer respawns us with the last accepted checkpoint, so the count
continues (1, 2, 3, ...) instead of resetting. Any learned beliefs must work
the same way: never rely on process memory alone.
"""

from triad_uno.sdk import UnoAgent, run_agent


class CounterAgent(UnoAgent):
    def select_action(self, observation, agent_state):
        legal = observation["legal_actions"]
        count = int((agent_state or {}).get("count", 0)) + 1 if isinstance(agent_state, (dict, type(None))) else 1
        non_wild = [a for a in legal
                    if a["type"] == "play"
                    and (a.get("card") or {}).get("kind") not in ("wild", "wild_draw_four")]
        aid = (non_wild or legal)[0]["action_id"] if legal[0]["type"] != "choose_color" else legal[0]["action_id"]
        return aid, {"count": count}


if __name__ == "__main__":
    run_agent(CounterAgent())

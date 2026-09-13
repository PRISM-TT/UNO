#!/usr/bin/env python3
"""CPU heuristic example agent (stdlib only). Saves wilds, presses playable draws."""

from triad_uno.sdk import UnoAgent, run_agent


def pick(legal, phase):
    if phase == "CHOOSE_INITIAL_COLOR":
        return legal[0]["action_id"]
    if phase == "AFTER_DRAW":
        plays = [a for a in legal if a["type"] == "play"]
        return (plays or legal)[0]["action_id"]
    non_wild = [a for a in legal
                if a["type"] == "play"
                and (a.get("card") or {}).get("kind") not in ("wild", "wild_draw_four")]
    return (non_wild or legal)[0]["action_id"]


class HeuristicAgent(UnoAgent):
    def select_action(self, observation, agent_state):
        return pick(observation["legal_actions"], observation["phase"]), None


if __name__ == "__main__":
    run_agent(HeuristicAgent())

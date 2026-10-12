"""UNO lifecycle admission under exactly the tournament Docker restrictions."""
import uuid
from dataclasses import replace
from contextlib import nullcontext
from . import engine, protocol
from .agent_session import build_outcome
from .event_runner import AgentProcess, CleanupError
from .event_submissions import docker_run_command


def preflight(submission, config, pool, admission=None, execution_id=None):
    lease = pool.acquire([submission.limits])
    if lease is None:
        raise RuntimeError("preflight resources unavailable")
    token, devices = lease
    process = None
    try:
        def launch():
            return AgentProcess(docker_run_command(submission.image, 0, submission.limits,
                                bool(submission.limits.gpu_bytes), devices[0], execution_id))
        with admission.startup(submission.limits.startup_seconds) if admission else nullcontext():
            process = launch()
            game_id = uuid.uuid4().hex
            counter = 0

            def exchange(message, kind, legal=None):
                timeout = submission.limits.startup_seconds if kind == "ready" else submission.limits.decision_seconds
                reply = process.request(message, timeout)
                error = protocol.validate_agent_response(reply, kind, message["request_id"], legal)
                if error:
                    raise ValueError("preflight: " + error)
                return reply

            def rid():
                nonlocal counter
                counter += 1
                return protocol.make_request_id(game_id, counter)

            message = protocol.build_initialize(game_id, 0, rid(), config.max_turns, config=config.to_dict())
            ready = exchange(message, "ready")
        checkpoint = ready.get("agent_state")
        states = []
        # Real engine observations exercise each UNO decision phase without Bluff logic.
        fixtures = []
        state = engine.new_game(config, 173)
        state.current_seat = 0
        fixtures.append(state)
        wild = engine.copy_state(state)
        wild.phase = engine.CHOOSE_INITIAL_COLOR
        wild.active_color = None
        fixtures.append(wild)
        drawn = engine.copy_state(state)
        drawn.phase = engine.AFTER_DRAW
        drawn.drawn_card_uid = drawn.hands[0][0].uid
        fixtures.append(drawn)
        for state in fixtures:
            obs = engine.observe(state, 0)
            reply = exchange(protocol.build_act(game_id, rid(), obs, checkpoint), "action", {a["action_id"] for a in obs["legal_actions"]})
            action = engine.engine_action_from_id(state, 0, reply["action_id"])
            if action is None or not engine.step(state, action).ok:
                raise ValueError("preflight action rejected by UNO")
            if reply.get("agent_state") is not None:
                checkpoint = reply["agent_state"]
            states.append(checkpoint)
        # A real process restart with the last checkpoint on the next act.
        process.close()
        process = None
        with admission.startup(submission.limits.startup_seconds) if admission else nullcontext():
            process = launch()
            exchange(protocol.build_initialize(game_id, 0, rid(), config.max_turns, config=config.to_dict()), "ready")
        state = engine.new_game(replace(config, max_turns=1), 17)
        state.current_seat = 0
        obs = engine.observe(state, 0)
        reply = exchange(protocol.build_act(game_id, rid(), obs, checkpoint), "action", {a["action_id"] for a in obs["legal_actions"]})
        if reply.get("agent_state") is not None:
            checkpoint = reply["agent_state"]
        while state.outcome is None:
            engine.step(state, engine.fallback_action(state))
        exchange(protocol.build_game_over(game_id, rid(), build_outcome(state), engine.observe(state, 0)), "done")
        return {"lifecycle_passed": True, "restart_passed": True, "ready_state": ready.get("agent_state"),
                "action_states": states, "final_state": checkpoint, "diagnostics": process.diagnostics()}
    finally:
        if process:
            try:
                process.close()
            except CleanupError as exc:
                pool.quarantine(token, exc)
                raise
        pool.release(token)

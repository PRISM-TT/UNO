"""Wire-contract tests: schemas, builders, validators, privacy."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator

from triad_uno import engine, protocol
from triad_uno.engine import GameConfig

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "src" / "triad_uno" / "schemas"

SCHEMA_FILES = [
    "initialize",
    "act",
    "game_over",
    "ready",
    "action",
    "done",
    "observation",
    "legal_action",
    "card",
    "outcome",
]


def load_schemas() -> dict[str, dict[str, Any]]:
    """Load every referenced JSON schema by name."""
    return {name: json.loads((SCHEMA_DIR / f"{name}.json").read_text()) for name in SCHEMA_FILES}


def get_validator(name: str, schemas: dict[str, dict[str, Any]]) -> Draft202012Validator:
    """Build a validator for one schema, inlining local `$ref`s."""

    def resolve(node: object, stack: list[str]) -> object:
        if isinstance(node, dict):
            if set(node) == {"$ref"}:
                ref = node["$ref"].split("/")[-1]
                if ref in stack:
                    msg = f"circular $ref: {ref}"
                    raise ValueError(msg)
                return resolve(copy.deepcopy(schemas[ref.removesuffix(".json")]), [*stack, ref])
            return {k: resolve(v, stack) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v, stack) for v in node]
        return node

    resolved = cast("dict[str, Any]", resolve(copy.deepcopy(schemas[name]), []))
    return Draft202012Validator(resolved)


@pytest.fixture(scope="module")
def schemas() -> dict[str, dict[str, Any]]:
    """All protocol schemas, loaded once per module."""
    return load_schemas()


def test_schemas_are_valid_draft202012(schemas: dict[str, dict[str, Any]]) -> None:
    """Every protocol schema is a valid Draft 2020-12 schema."""
    for schema in schemas.values():
        Draft202012Validator.check_schema(schema)


def test_builders_match_schemas(schemas: dict[str, dict[str, Any]]) -> None:
    """Protocol builders emit payloads accepted by their schemas."""
    st = engine.new_game(GameConfig(), 6)
    while st.phase != engine.TURN:
        engine.step(st, engine.legal_actions(st)[0])
    seat = st.current_seat
    obs: Any = engine.observe(st, seat)
    get_validator("observation", schemas).validate(obs)
    get_validator("initialize", schemas).validate(
        protocol.build_initialize("g1", seat, "g1-d0", 1000)
    )
    get_validator("act", schemas).validate(protocol.build_act("g1", "g1-d1", obs, {"memory": 1}))
    outcome = {
        "placements": [0, 1, 2, 3],
        "is_draw": False,
        "unfinished": [],
        "reason": "all_placed",
    }
    get_validator("game_over", schemas).validate(
        protocol.build_game_over("g1", "g1-d9", outcome, {**obs, "phase": "FINISHED"})
    )
    get_validator("ready", schemas).validate(protocol.build_ready("g1-d0", None))
    get_validator("action", schemas).validate(
        protocol.build_action("g1-d1", obs["legal_actions"][0]["action_id"], None)
    )
    get_validator("done", schemas).validate(protocol.build_done("g1-d9"))


@pytest.mark.parametrize("players", [2, 3, 5, 8, 10, True, "4"])
def test_initialize_rejects_non_four_player_tables(players, schemas) -> None:
    message = protocol.build_initialize("g", 0, "r", 10,
                                       config={"max_turns": 10, "players": players})
    assert protocol.validate_organizer_message(message) == "invalid players"
    assert not get_validator("initialize", schemas).is_valid(message)


@pytest.mark.parametrize("seat", [-1, 4, 9, True, 1.5])
def test_initialize_rejects_invalid_seats(seat, schemas) -> None:
    message = protocol.build_initialize("g", seat, "r", 10,
                                       config={"max_turns": 10, "players": 4})
    assert protocol.validate_organizer_message(message) == "invalid seat"
    assert not get_validator("initialize", schemas).is_valid(message)


def test_observation_and_outcome_schemas_require_four_seats(schemas) -> None:
    state = engine.new_game(seed=6)
    obs = engine.observe(state, state.current_seat)
    validator = get_validator("observation", schemas)
    assert validator.is_valid(obs)
    for size in (2, 3, 5, 8, 10):
        assert not validator.is_valid({**obs, "hand_sizes": [7] * size})
    assert not validator.is_valid({**obs, "seat": 4})
    assert not validator.is_valid({**obs, "finished_order": [4]})
    outcome = {"placements": [0, 1, 2, 4], "is_draw": False,
               "unfinished": [], "reason": "all_placed"}
    assert not get_validator("outcome", schemas).is_valid(outcome)


def test_response_validation_rejects_faults() -> None:
    """Agent-response validation rejects stale ids, illegal ids, and oversized state."""
    legal = {"a0", "a1"}
    # wrong request id
    err = protocol.validate_agent_response(
        {"type": "action", "request_id": "stale", "action_id": "a0"},
        "action",
        "g1-d5",
        legal,
    )
    assert err == "request id mismatch"
    # illegal action id
    err = protocol.validate_agent_response(
        {"type": "action", "request_id": "g1-d5", "action_id": "a9"},
        "action",
        "g1-d5",
        legal,
    )
    assert err == "illegal action id"
    # oversized checkpoint invalidates the whole response
    err = protocol.validate_agent_response(
        {
            "type": "action",
            "request_id": "g1-d5",
            "action_id": "a0",
            "agent_state": {"blob": "x" * (2 * 1024 * 1024)},
        },
        "action",
        "g1-d5",
        legal,
    )
    assert err == "oversized checkpoint"
    # malformed lines
    _, err = protocol.parse_line("{not json")
    assert err == "response is not valid json"
    _, err = protocol.parse_line("   ")
    assert err == "empty response"


def test_validation_errors_never_carry_hidden_state() -> None:
    """Validator errors stay within a fixed allowlist and observations stay clean."""
    st = engine.new_game(GameConfig(), 11)
    while st.phase != engine.TURN:
        engine.step(st, engine.legal_actions(st)[0])
    obs = engine.observe(st, st.current_seat)
    # Validators emit fixed strings only — no interpolated values that could
    # carry hidden state. Assert membership in the known fixed set so any
    # future interpolation fails this test for review.
    allowed_exact = {
        "message must be an object",
        "unknown organizer message type",
        "unsupported protocol version",
        "invalid seat",
        "act requires observation",
        "oversized agent_state",
        "game_over requires outcome",
        "response must be an object",
        "request id mismatch",
        "illegal action id",
        "oversized checkpoint",
        "response is not valid utf-8",
        "response exceeds line limit",
        "empty response",
        "response is not valid json",
        "observation must be an object",
        "hand entries need local card_ref",
        "hand leaks internal ids",
        "observation leaks hidden state",
    }
    allowed_prefix = ("missing or invalid ", "expected ", "observation missing keys: ")
    candidates = [
        protocol.validate_agent_response({"type": "nope"}, "action", "x", {"a0"}),
        protocol.validate_agent_response(
            {"type": "action", "request_id": "x", "action_id": "a0"}, "action", "y", {"a0"}
        ),
        protocol.validate_organizer_message({"type": "act"}),
        protocol.validate_organizer_message(
            {"type": "initialize", "protocol_version": "9.9", "request_id": "r", "game_id": "g"}
        ),
        protocol.check_observation_shape({}),
    ]
    for err in candidates:
        assert err
        assert err in allowed_exact or err.startswith(allowed_prefix), (
            f"unexpected validator error (review for leaks): {err}"
        )
    # observations themselves carry no hidden tokens
    assert protocol.check_observation_shape(obs) is None
    bad_obs = json.loads(json.dumps(obs))
    bad_obs["hand"][0]["uid"] = 5
    assert protocol.check_observation_shape(bad_obs) is not None

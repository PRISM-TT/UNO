"""Wire-contract tests: schemas, builders, validators, privacy."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "src" / "triad_uno" / "schemas"
DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"

SCHEMA_FILES = ["initialize", "act", "game_over", "ready", "action", "done",
                "observation", "legal_action", "card", "outcome"]


def load_schemas() -> dict[str, dict]:
    return {name: json.loads((SCHEMA_DIR / f"{name}.json").read_text())
            for name in SCHEMA_FILES}


def get_validator(name: str, schemas: dict):
    import copy

    from jsonschema import Draft202012Validator

    def resolve(node, stack):
        if isinstance(node, dict):
            if set(node) == {"$ref"}:
                ref = node["$ref"].split("/")[-1]
                if ref in stack:
                    raise ValueError(f"circular $ref: {ref}")
                return resolve(copy.deepcopy(schemas[ref.removesuffix(".json")]), stack + [ref])
            return {k: resolve(v, stack) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v, stack) for v in node]
        return node

    return Draft202012Validator(resolve(copy.deepcopy(schemas[name]), []))


@pytest.fixture(scope="module")
def schemas():
    return load_schemas()


def test_schemas_are_valid_draft202012(schemas):
    from jsonschema import Draft202012Validator
    for schema in schemas.values():
        Draft202012Validator.check_schema(schema)


def extract_doc_json_blocks(doc: str) -> list[tuple[str, dict]]:
    text = (DOCS_DIR / doc).read_text()
    pattern = re.compile(r"<!-- schema: (\w+) -->\s*```json\s*(.*?)```", re.DOTALL)
    out = []
    for name, body in pattern.findall(text):
        out.append((name, json.loads(body)))
    return out


def test_protocol_doc_examples_validate(schemas):
    blocks = extract_doc_json_blocks("protocol.md")
    assert len(blocks) >= 6, f"expected init/ready/act/action/game_over/done, got {len(blocks)}"
    names = {n for n, _ in blocks}
    assert {"initialize", "ready", "act", "action", "game_over", "done"} <= names
    for name, msg in blocks:
        get_validator(name, schemas).validate(msg)


def test_builders_match_schemas(schemas):
    from triad_uno import engine, protocol
    from triad_uno.engine import GameConfig
    st = engine.new_game(GameConfig(), 6)
    while st.phase != engine.TURN:
        engine.step(st, engine.legal_actions(st)[0])
    seat = st.current_seat
    obs = engine.observe(st, seat)
    get_validator("observation", schemas).validate(obs)
    get_validator("initialize", schemas).validate(
        protocol.build_initialize("g1", seat, "g1-d0", 1000))
    get_validator("act", schemas).validate(
        protocol.build_act("g1", "g1-d1", obs, {"memory": 1}))
    outcome = {"placements": [0, 1, 2, 3], "is_draw": False,
               "unfinished": [], "reason": "all_placed"}
    get_validator("game_over", schemas).validate(
        protocol.build_game_over("g1", "g1-d9", outcome, {**obs, "phase": "FINISHED"}))
    get_validator("ready", schemas).validate(protocol.build_ready("g1-d0", None))
    get_validator("action", schemas).validate(
        protocol.build_action("g1-d1", obs["legal_actions"][0]["action_id"], None))
    get_validator("done", schemas).validate(protocol.build_done("g1-d9"))


def test_response_validation_rejects_faults():
    from triad_uno import protocol
    legal = {"a0", "a1"}
    # wrong request id
    err = protocol.validate_agent_response(
        {"type": "action", "request_id": "stale", "action_id": "a0"},
        "action", "g1-d5", legal)
    assert err == "request id mismatch"
    # illegal action id
    err = protocol.validate_agent_response(
        {"type": "action", "request_id": "g1-d5", "action_id": "a9"},
        "action", "g1-d5", legal)
    assert err == "illegal action id"
    # oversized checkpoint invalidates the whole response
    err = protocol.validate_agent_response(
        {"type": "action", "request_id": "g1-d5", "action_id": "a0",
         "agent_state": {"blob": "x" * (2 * 1024 * 1024)}},
        "action", "g1-d5", legal)
    assert err == "oversized checkpoint"
    # malformed lines
    _, err = protocol.parse_line("{not json")
    assert err == "response is not valid json"
    _, err = protocol.parse_line("   ")
    assert err == "empty response"


def test_validation_errors_never_carry_hidden_state():
    from triad_uno import engine, protocol
    from triad_uno.engine import GameConfig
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
            {"type": "action", "request_id": "x", "action_id": "a0"}, "action", "y", {"a0"}),
        protocol.validate_organizer_message({"type": "act"}),
        protocol.validate_organizer_message({"type": "initialize", "protocol_version": "9.9",
                                             "request_id": "r", "game_id": "g"}),
        protocol.check_observation_shape({}),
    ]
    for err in candidates:
        assert err
        assert err in allowed_exact or err.startswith(allowed_prefix), \
            f"unexpected validator error (review for leaks): {err}"
    # observations themselves carry no hidden tokens
    assert protocol.check_observation_shape(obs) is None
    bad_obs = json.loads(json.dumps(obs))
    bad_obs["hand"][0]["uid"] = 5
    assert protocol.check_observation_shape(bad_obs) is not None

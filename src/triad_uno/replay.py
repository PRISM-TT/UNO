"""Replay artifacts: organizer-full vs participant-filtered views.

The engine never persists hidden hands; the action log carries internal
card_uids (needed for exact replay). Participant views strip uids and
keep only entitled info: public history, hand counts, placements.
"""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pathlib import Path


def save_replay(artifact_dir: Path, game_id: str, payload: dict[str, object]) -> Path:
    """Write one replay payload as compact JSON and return its path."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    p = artifact_dir / f"{game_id}.json"
    p.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True))
    return p


def load_replay(artifact_dir: Path, game_id: str) -> dict[str, object]:
    """Load one replay payload from the artifact directory."""
    data = json.loads((artifact_dir / f"{game_id}.json").read_text())
    return cast("dict[str, object]", data)


def participant_view(replay: dict[str, object], seat: int) -> dict[str, object]:
    """Return only fields a participant is entitled to receive.

    In particular, evaluation seeds and the team ids assigned to the other
    seats are organizer metadata.  Removing those fields is an allowlist,
    rather than relying on individual hidden-field deletions as the replay
    schema evolves.
    """
    source = copy.deepcopy(replay)
    allowed = {"game_id", "outcome", "turns", "history", "actions", "seat", "note"}
    view = {key: source[key] for key in allowed if key in source}
    manifest = source.get("manifest")
    # The evaluation id is useful for support, but seed/seats/block ids are
    # private until appeals complete.
    if isinstance(manifest, dict) and "eval_id" in manifest:
        view["manifest"] = {"eval_id": manifest["eval_id"]}
    actions = view.get("actions")
    if isinstance(actions, list):
        view["actions"] = [
            {
                key: value
                for key, value in entry.items()
                if key in {"seat", "type", "action_id", "color"}
            }
            for entry in actions
            if isinstance(entry, dict)
        ]
    history = view.get("history")
    if isinstance(history, list):
        view["history"] = [_redact_public_event(entry) for entry in history]
    view["seat"] = seat
    view["note"] = "participant view: public history only, no hidden hands/uids"
    return view


def organizer_view(replay: dict[str, object]) -> dict[str, object]:
    """Return the full organizer replay unchanged."""
    return replay


def _redact_public_event(value: object) -> object:
    """Remove hidden-state keys if a future engine event adds one."""
    forbidden = {
        "uid",
        "card_uid",
        "seed",
        "rng",
        "draw_pile",
        "hands",
        "hand",
        "agent_state",
        "checkpoint",
        "team_ids",
        "seats",
    }
    if isinstance(value, dict):
        return {k: _redact_public_event(v) for k, v in value.items() if k not in forbidden}
    if isinstance(value, list):
        return [_redact_public_event(v) for v in value]
    return value

"""Portal API end-to-end: teams, upload, practice, freeze, eval, replays."""

from __future__ import annotations

import io
import json
import zipfile
from typing import TYPE_CHECKING

from fastapi.testclient import TestClient

from triad_uno import server as srv
from triad_uno import store as store_mod

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

ADMIN = "test-admin-token"

# Self-contained stdlib agent: always answers the canonical first legal
# action and echoes the checkpoint. Runs identically on the host (validation
# fallback) and inside the fixture image (Docker path).
MINIMAL_AGENT = (
    "import sys, json\n"
    "def send(o): sys.stdout.write(json.dumps(o) + '\\n'); sys.stdout.flush()\n"
    "for raw in sys.stdin:\n"
    "    m = json.loads(raw)\n"
    "    t = m.get('type')\n"
    "    if t == 'initialize':\n"
    "        send({'type': 'ready', 'request_id': m['request_id'], 'agent_state': None})\n"
    "    elif t == 'act':\n"
    "        legal = m['observation']['legal_actions']\n"
    "        send({'type': 'action', 'request_id': m['request_id'],\n"
    "              'action_id': legal[0]['action_id'], 'agent_state': m.get('agent_state')})\n"
    "    elif t == 'game_over':\n"
    "        send({'type': 'done', 'request_id': m['request_id']}); break\n"
)


def make_archive_bytes() -> bytes:
    """Build the hermetic fixture archive used by the portal tests."""
    # Hermetic fixture: the same archive must validate on the Docker path
    # (container-valid argv + self-contained stdlib agent, no host paths or
    # organizer imports) and on the Docker-less subprocess fallback.
    manifest = {
        "game": "triad-uno-v1",
        "protocol_version": "1.0",
        "entrypoint": ["python3", "src/agent.py"],
        "execution": "cpu",
        "language": "python",
        "models": [],
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("submission.json", json.dumps(manifest))
        z.writestr("Dockerfile", "FROM python:3.11-slim\nWORKDIR /app\nCOPY src/ ./src/\n")
        z.writestr("src/agent.py", MINIMAL_AGENT)
        z.writestr("README.md", "# t\n")
        z.writestr("provenance.md", "none\n")
    return buf.getvalue()


def make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create a portal test client backed by a temporary database."""
    monkeypatch.setenv("TRIAD_UNO_ADMIN_TOKEN", ADMIN)
    srv.ADMIN_TOKEN = ADMIN
    return TestClient(srv.create_app(str(tmp_path / "s.db"), tmp_path / "art"))


def _create_teams(client: TestClient, names: list[str]) -> dict[str, str]:
    """Create portal teams and return their tokens keyed by team id."""
    teams: dict[str, str] = {}
    for t in names:
        r = client.post(
            "/api/teams", json={"team_id": t, "name": t}, headers={"X-Admin-Token": ADMIN}
        )
        assert r.status_code == 200, r.text
        teams[t] = r.json()["token"]
    return teams


def _submit_and_designate(client: TestClient, teams: dict[str, str]) -> None:
    """Upload each team's submission and designate it as final."""
    for tok in teams.values():
        r = client.post(
            "/api/submissions",
            files={"file": ("s.zip", make_archive_bytes())},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] is True, body
        r = client.post(
            "/api/final",
            json={"version_id": body["version_id"]},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert r.status_code == 200


def test_full_event_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Teams, uploads, practice, freeze, eval, and replay export all work."""
    client = make_client(tmp_path, monkeypatch)
    teams = _create_teams(client, ["s0", "s1", "s2", "s3"])
    _submit_and_designate(client, teams)
    # Practice: small job, quota enforced, worker runs it.
    tok0 = teams["s0"]
    r = client.post("/api/practice", json={"games": 2}, headers={"Authorization": f"Bearer {tok0}"})
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    r = client.post(
        "/api/practice", json={"games": 19}, headers={"Authorization": f"Bearer {tok0}"}
    )
    assert r.status_code == 429  # 2 + 19 > 20 per 30 min
    r = client.post("/api/admin/run-practice-next", headers={"X-Admin-Token": ADMIN})
    assert r.status_code == 200, r.text
    assert r.json()["ran"] is True
    assert r.json()["result"]["games"] == 2
    r = client.get(f"/api/practice/{jid}", headers={"Authorization": f"Bearer {tok0}"})
    assert r.json()["state"] == "done"
    # Freeze + launch + run the whole eval inline.
    r = client.post("/api/admin/freeze", json={}, headers={"X-Admin-Token": ADMIN})
    assert r.status_code == 200
    assert len(r.json()["frozen"]) == 4
    r = client.post(
        "/api/admin/eval",
        json={"eval_id": "final", "appearances_per_team": 4, "schedule_seed": 7},
        headers={"X-Admin-Token": ADMIN},
    )
    assert r.status_code == 200, r.text
    for _ in range(6):
        r = client.post(
            "/api/admin/run-next", json={"eval_id": "final"}, headers={"X-Admin-Token": ADMIN}
        )
        assert r.status_code == 200, r.text
        if r.json()["progress"]["pending"] == 0:
            break
    r = client.get("/api/standings?eval_id=final")
    assert r.status_code == 200
    table = r.json()["standings"]
    assert len(table) == 4
    assert all(x["games"] == 4 for x in table)
    # Participant replay is filtered (no uids); organizer export works.
    conn = store_mod.connect(tmp_path / "s.db")
    gid = conn.execute("SELECT id, seats FROM scheduled_games LIMIT 1").fetchone()
    seats = json.loads(gid["seats"])
    # A team in the game gets its filtered view.
    in_game_team = seats[0]
    r = client.get(
        f"/api/replays/{gid['id']}", headers={"Authorization": f"Bearer {teams[in_game_team]}"}
    )
    assert r.status_code == 200
    assert '"uid"' not in r.text
    assert '"card_uid"' not in r.text
    r = client.get("/api/admin/export?eval_id=final", headers={"X-Admin-Token": ADMIN})
    assert r.status_code == 200
    assert len(r.json()["standings"]) == 4
    assert client.get("/").status_code == 200


def test_upload_rejected_after_freeze_and_bad_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uploads are rejected after freeze and bad tokens get 401."""
    client = make_client(tmp_path, monkeypatch)
    r = client.post("/api/teams", json={"team_id": "z1"}, headers={"X-Admin-Token": ADMIN})
    tok = r.json()["token"]
    client.post(
        "/api/admin/uploads-freeze", json={"frozen": True}, headers={"X-Admin-Token": ADMIN}
    )
    r = client.post(
        "/api/submissions",
        files={"file": ("s.zip", make_archive_bytes())},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert r.status_code == 403
    r = client.get("/api/me", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401

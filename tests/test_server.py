"""Portal API end-to-end: teams, upload, practice, freeze, eval, replays."""

from __future__ import annotations

import io
import json
import sys
import zipfile

from fastapi.testclient import TestClient

ADMIN = "test-admin-token"


def make_archive_bytes(entrypoint) -> bytes:
    manifest = {"game": "triad-uno-v1", "protocol_version": "1.0",
                "entrypoint": entrypoint, "execution": "cpu",
                "language": "python", "models": []}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("submission.json", json.dumps(manifest))
        z.writestr("Dockerfile", "FROM python:3.11\n")
        z.writestr("src/agent.py", "x=1\n")
        z.writestr("README.md", "# t\n")
        z.writestr("provenance.md", "none\n")
    return buf.getvalue()


def make_client(tmp_path, monkeypatch):
    import triad_uno.server as srv
    monkeypatch.setenv("TRIAD_UNO_ADMIN_TOKEN", ADMIN)
    srv.ADMIN_TOKEN = ADMIN
    client = TestClient(srv.create_app(str(tmp_path / "s.db"), tmp_path / "art"))
    return client


def test_full_event_flow(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch)
    teams = {}
    for t in ["s0", "s1", "s2", "s3"]:
        r = client.post("/api/teams", json={"team_id": t, "name": t},
                        headers={"X-Admin-Token": ADMIN})
        assert r.status_code == 200, r.text
        teams[t] = r.json()["token"]
    ep = [sys.executable, "examples/python_heuristic/agent.py"]
    for t, tok in teams.items():
        r = client.post("/api/submissions", files={"file": ("s.zip", make_archive_bytes(ep))},
                        headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] is True, body
        r = client.post("/api/final", json={"version_id": body["version_id"]},
                        headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 200
    # Practice: small job, quota enforced, worker runs it.
    tok0 = teams["s0"]
    r = client.post("/api/practice", json={"games": 2},
                    headers={"Authorization": f"Bearer {tok0}"})
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    r = client.post("/api/practice", json={"games": 19},
                    headers={"Authorization": f"Bearer {tok0}"})
    assert r.status_code == 429  # 2 + 19 > 20 per 30 min
    r = client.post("/api/admin/run-practice-next", headers={"X-Admin-Token": ADMIN})
    assert r.status_code == 200 and r.json()["ran"] is True, r.text
    assert r.json()["result"]["games"] == 2
    r = client.get(f"/api/practice/{jid}", headers={"Authorization": f"Bearer {tok0}"})
    assert r.json()["state"] == "done"
    # Freeze + launch + run the whole eval inline.
    r = client.post("/api/admin/freeze", json={}, headers={"X-Admin-Token": ADMIN})
    assert r.status_code == 200 and len(r.json()["frozen"]) == 4
    r = client.post("/api/admin/eval",
                    json={"eval_id": "final", "appearances_per_team": 4, "schedule_seed": 7},
                    headers={"X-Admin-Token": ADMIN})
    assert r.status_code == 200, r.text
    for _ in range(6):
        r = client.post("/api/admin/run-next", json={"eval_id": "final"},
                        headers={"X-Admin-Token": ADMIN})
        assert r.status_code == 200, r.text
        if r.json()["progress"]["pending"] == 0:
            break
    r = client.get("/api/standings?eval_id=final")
    assert r.status_code == 200
    table = r.json()["standings"]
    assert len(table) == 4 and all(x["games"] == 4 for x in table)
    # Participant replay is filtered (no uids); organizer export works.
    import triad_uno.store as store_mod
    conn = store_mod.connect(tmp_path / "s.db")
    gid = conn.execute("SELECT id, seats FROM scheduled_games LIMIT 1").fetchone()
    seats = json.loads(gid["seats"])
    # A team in the game gets its filtered view.
    in_game_team = seats[0]
    r = client.get(f"/api/replays/{gid['id']}",
                   headers={"Authorization": f"Bearer {teams[in_game_team]}"})
    assert r.status_code == 200 and '"uid"' not in r.text and '"card_uid"' not in r.text
    r = client.get("/api/admin/export?eval_id=final", headers={"X-Admin-Token": ADMIN})
    assert r.status_code == 200 and len(r.json()["standings"]) == 4
    assert client.get("/").status_code == 200


def test_upload_rejected_after_freeze_and_bad_token(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch)
    r = client.post("/api/teams", json={"team_id": "z1"}, headers={"X-Admin-Token": ADMIN})
    tok = r.json()["token"]
    ep = [sys.executable, "examples/python_heuristic/agent.py"]
    client.post("/api/admin/uploads-freeze", json={"frozen": True},
                headers={"X-Admin-Token": ADMIN})
    r = client.post("/api/submissions", files={"file": ("s.zip", make_archive_bytes(ep))},
                    headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 403
    r = client.get("/api/me", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401

"""Submission + results portal: FastAPI, SQLite, local artifacts.

Auth: teams use `Authorization: Bearer <token>`; organizers use
`X-Admin-Token`. Team ownership comes from the authenticated token —
never from a team id embedded in an archive.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from . import evaluation as eval_mod
from . import practice as practice_mod
from . import replay as replay_mod
from . import store, submissions
from .resources import RESOURCE_KEYS, resource_settings

JsonDict = dict[str, Any]

MAX_TEAM_ID_LEN = 64
MIN_TEAMS = 4

ADMIN_TOKEN = os.environ.get("TRIAD_UNO_ADMIN_TOKEN", "admin-dev-token")


@dataclass
class _AppState:
    """Mutable storage configuration for the portal process."""

    db_path: str
    artifacts: Path
    conn: sqlite3.Connection | None = None


_state = _AppState(
    db_path=os.environ.get("TRIAD_UNO_DB", "data/triad.db"),
    artifacts=Path(os.environ.get("TRIAD_UNO_ARTIFACTS", "data/artifacts")),
)


def get_conn() -> sqlite3.Connection:
    """Return the process-wide SQLite connection, opening it on first use."""
    if _state.conn is None:
        _state.conn = store.connect(_state.db_path)
    return _state.conn


def artifact_dir() -> Path:
    """Ensure the artifact directory exists and return it."""
    _state.artifacts.mkdir(parents=True, exist_ok=True)
    return _state.artifacts


def team_auth(authorization: Annotated[str, Header()] = "") -> JsonDict:
    """Resolve the bearer token to a team row or raise 401."""
    token = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not token:
        raise HTTPException(401, "team token required")
    team = store.auth_team(get_conn(), token)
    if team is None:
        raise HTTPException(401, "invalid team token")
    return team


def admin_auth(x_admin_token: Annotated[str, Header()] = "") -> str:
    """Check the organizer token or raise 401."""
    if x_admin_token != ADMIN_TOKEN:
        raise HTTPException(401, "invalid admin token")
    return "organizer"


app = FastAPI(title="Triad Tactics UNO")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the single-page portal shell."""
    return HTMLResponse(_index_html())


@app.post("/api/teams")
def api_create_team(payload: JsonDict, _: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """Create a team and return its submission token."""
    team_id = str(payload.get("team_id", "")).strip()
    name = str(payload.get("name", team_id)).strip()
    if not team_id or len(team_id) > MAX_TEAM_ID_LEN:
        raise HTTPException(400, "team_id required (<=64 chars)")
    try:
        token = store.create_team(get_conn(), team_id, name)
    except sqlite3.IntegrityError:
        raise HTTPException(409, "team exists") from None
    store.log_admin(get_conn(), "organizer", "create_team", team_id)
    return {"team_id": team_id, "token": token}


@app.get("/api/me")
def api_me(team: Annotated[JsonDict, Depends(team_auth)]) -> JsonDict:
    """Return the caller's versions and final designation."""
    conn = get_conn()
    versions = [
        dict(r)
        for r in conn.execute(
            "SELECT id, version_no, state, digest, report, created_at FROM submission_versions "
            "WHERE team_id=? ORDER BY version_no",
            (team["id"],),
        ).fetchall()
    ]
    des = conn.execute(
        "SELECT version_id FROM final_designations WHERE team_id=?", (team["id"],)
    ).fetchone()
    return {
        "team": team["id"],
        "versions": versions,
        "final": des["version_id"] if des else None,
        "frozen": store.get_meta(conn, "frozen_entries", "") != "",
    }


@app.post("/api/submissions")
async def api_upload(
    file: Annotated[UploadFile, File()],
    team: Annotated[JsonDict, Depends(team_auth)],
) -> JsonDict:
    """Accept, store, and validate a team's submitted archive."""
    conn = get_conn()
    if store.get_meta(conn, "uploads_frozen", "") == "1":
        raise HTTPException(403, "submissions frozen")
    data = await file.read()
    if len(data) > submissions.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "archive too large")
    vid, err = submissions.create_version(
        conn, team["id"], data, file.filename or "submission.zip", artifact_dir() / "archives"
    )
    if err is not None:
        return {"version_id": vid, "ok": False, "error": err}
    report = submissions.run_validation(conn, vid)
    ok = report.get("stages", {}).get("baseline_games", {}).get("ok", False)
    return {"version_id": vid, "ok": ok, "report": report}


@app.get("/api/versions")
def api_versions(team: Annotated[JsonDict, Depends(team_auth)]) -> JsonDict:
    """List every submission version belonging to the caller."""
    conn = get_conn()
    return {
        "versions": [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM submission_versions WHERE team_id=? ORDER BY version_no",
                (team["id"],),
            ).fetchall()
        ]
    }


@app.post("/api/final")
def api_final(payload: JsonDict, team: Annotated[JsonDict, Depends(team_auth)]) -> JsonDict:
    """Designate one submission version as the team's final entry."""
    err = submissions.designate_final(get_conn(), team["id"], int(payload.get("version_id", -1)))
    if err is not None:
        raise HTTPException(400, err)
    return {"ok": True}


@app.post("/api/practice")
def api_practice(payload: JsonDict, team: Annotated[JsonDict, Depends(team_auth)]) -> JsonDict:
    """Queue a practice job subject to the team quota."""
    jid, err = practice_mod.request_practice(get_conn(), team["id"], int(payload.get("games", 20)))
    if err is not None:
        raise HTTPException(429 if "quota" in err or "outstanding" in err else 400, err)
    return {"job_id": jid}


@app.get("/api/practice/{job_id}")
def api_practice_status(
    job_id: str,
    team: Annotated[JsonDict, Depends(team_auth)],
) -> JsonDict:
    """Return the state of the caller's practice job."""
    st = practice_mod.job_status(get_conn(), job_id, team["id"])
    if st is None:
        raise HTTPException(404, "unknown job")
    return st


@app.get("/api/standings")
def api_standings(eval_id: str = "final") -> JsonDict:
    """Return standings and progress for an evaluation."""
    conn = get_conn()
    if conn.execute("SELECT 1 FROM eval_manifests WHERE id=?", (eval_id,)).fetchone() is None:
        raise HTTPException(404, "unknown eval")
    rows = eval_mod.compute_standings(conn, eval_id)
    return {
        "eval_id": eval_id,
        "standings": rows,
        "progress": eval_mod.eval_progress(conn, eval_id),
    }


@app.get("/api/replays/{game_id}")
def api_replay(
    game_id: str,
    team: Annotated[JsonDict, Depends(team_auth)],
    seat: int = -1,
) -> JsonDict:
    """Return the caller's filtered view of an eval or practice replay."""
    conn = get_conn()
    row = conn.execute("SELECT seats FROM scheduled_games WHERE id=?", (game_id,)).fetchone()
    is_eval_game = row is not None
    try:
        payload = replay_mod.load_replay(artifact_dir() / "replays", game_id)
    except (OSError, json.JSONDecodeError):
        # Practice replays live under practice/ dir.
        try:
            payload = replay_mod.load_replay(artifact_dir() / "practice", game_id)
        except (OSError, json.JSONDecodeError):
            raise HTTPException(404, "unknown replay") from None
    if is_eval_game:
        seats = json.loads(row["seats"])
        if team["id"] not in seats:
            raise HTTPException(403, "not your game")
        my_seat = seats.index(team["id"]) if seat < 0 else seat
        return replay_mod.participant_view(payload, my_seat)
    if payload.get("_owner_team_id") != team["id"]:
        raise HTTPException(403, "not your practice replay")
    return replay_mod.participant_view(payload, max(seat, 0))


# -- organizer ------------------------------------------------------------


@app.post("/api/admin/freeze")
def admin_freeze(payload: JsonDict, _: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """Freeze the current best versions as final entries."""
    conn = get_conn()
    deadline = float(payload.get("deadline", time.time()))
    frozen = submissions.freeze_entries(conn, deadline)
    store.log_admin(conn, "organizer", "freeze", f"{len(frozen)} teams")
    return {"frozen": frozen}


@app.post("/api/admin/uploads-freeze")
def admin_uploads_freeze(
    payload: JsonDict,
    _: Annotated[str, Depends(admin_auth)],
) -> JsonDict:
    """Open or close the upload window."""
    if not payload.get("frozen", True) and store.get_meta(get_conn(), "freeze_time", ""):
        raise HTTPException(409, "deadline freeze cannot be reopened")
    store.set_meta(get_conn(), "uploads_frozen", "1" if payload.get("frozen", True) else "")
    store.log_admin(get_conn(), "organizer", "uploads_freeze", str(payload))
    return {"ok": True}


@app.post("/api/admin/eval")
def admin_eval(payload: JsonDict, _: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """Create an evaluation manifest from the frozen entries."""
    conn = get_conn()
    eval_id = str(payload.get("eval_id", "final"))
    appearances = int(payload.get("appearances_per_team", 8))
    sched_seed = int(payload.get("schedule_seed", 12345))
    frozen = submissions.get_frozen(conn)
    teams = sorted(t for t, v in frozen.items() if v is not None)
    if len(teams) < MIN_TEAMS:
        raise HTTPException(400, "need >=4 frozen entries")
    manifest = eval_mod.create_eval(
        conn,
        eval_id,
        eval_mod.ScheduleSpec(teams, appearances, sched_seed),
        _eval_resources(payload),
    )
    store.log_admin(conn, "organizer", "create_eval", eval_id)
    return {"manifest": manifest, "progress": eval_mod.eval_progress(conn, eval_id)}


def _eval_resources(payload: JsonDict) -> JsonDict:
    """Validate and freeze the organizer's explicit execution budgets."""
    values = payload.get("resources", {})
    if not isinstance(values, dict):
        raise HTTPException(400, "resources must be an object")
    try:
        settings = asdict(resource_settings(values))
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {k: v for k, v in settings.items() if k in RESOURCE_KEYS}


@app.get("/api/admin/progress")
def admin_progress(
    _: Annotated[str, Depends(admin_auth)],
    eval_id: str = "final",
) -> JsonDict:
    """Return progress for an evaluation."""
    return eval_mod.eval_progress(get_conn(), eval_id)


@app.post("/api/admin/pause")
def admin_pause(_: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """Pause the scheduler."""
    store.set_meta(get_conn(), "paused", "1")
    store.log_admin(get_conn(), "organizer", "pause")
    return {"paused": True}


@app.post("/api/admin/resume")
def admin_resume(_: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """Resume the scheduler."""
    store.set_meta(get_conn(), "paused", "")
    store.log_admin(get_conn(), "organizer", "resume")
    return {"paused": False}


@app.post("/api/admin/run-next")
def admin_run_next(payload: JsonDict, _: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """Claim and inline-execute the next scheduled eval game."""
    conn = get_conn()
    if store.get_meta(conn, "paused", "") == "1":
        raise HTTPException(409, "scheduler paused")
    eval_id = str(payload.get("eval_id", "final"))
    n = eval_mod.expire_leases(conn)
    claim = eval_mod.claim_game(conn, eval_id, "admin-inline", lease_s=600.0)
    if claim is None:
        return {"ran": False, "expired": n, "progress": eval_mod.eval_progress(conn, eval_id)}
    try:
        out = eval_mod.execute_claimed(conn, claim, eval_id, artifact_dir() / "replays")
    except Exception as exc:
        raise HTTPException(500, f"infra fault, attempt requeued: {exc}") from exc
    return {
        "ran": True,
        "game_id": claim["game_id"],
        "result": out,
        "progress": eval_mod.eval_progress(conn, eval_id),
    }


@app.post("/api/admin/run-practice-next")
def admin_run_practice(_: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """Claim and inline-execute the next practice job."""
    conn = get_conn()
    job = practice_mod.claim_practice(conn, "admin-inline")
    if job is None:
        practice_mod.expire_practice_leases(conn)
        job = practice_mod.claim_practice(conn, "admin-inline")
    if job is None:
        return {"ran": False}
    res = practice_mod.run_practice_job(conn, job, artifact_dir() / "practice")
    return {"ran": True, "job_id": job["id"], "result": res}


@app.post("/api/admin/quarantine")
def admin_quarantine(payload: JsonDict, _: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """Quarantine a scheduled game with a reason."""
    eval_mod.quarantine_game(
        get_conn(), str(payload.get("game_id", "")), str(payload.get("reason", "corrupt result"))
    )
    return {"ok": True}


@app.get("/api/admin/builds")
def admin_builds(_: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """List every team's submission builds for organizers."""
    conn = get_conn()
    return {
        "versions": [
            dict(r)
            for r in conn.execute(
                "SELECT team_id, version_no, state, report FROM submission_versions "
                "ORDER BY team_id, version_no"
            ).fetchall()
        ]
    }


@app.get("/api/admin/export")
def admin_export(
    _: Annotated[str, Depends(admin_auth)],
    eval_id: str = "final",
) -> JsonDict:
    """Export standings for an evaluation."""
    conn = get_conn()
    return {"eval_id": eval_id, "standings": eval_mod.compute_standings(conn, eval_id)}


@app.get("/api/admin/log")
def admin_log(_: Annotated[str, Depends(admin_auth)]) -> JsonDict:
    """Return the most recent organizer audit-log entries."""
    conn = get_conn()
    return {
        "log": [
            dict(r)
            for r in conn.execute("SELECT * FROM admin_log ORDER BY id DESC LIMIT 100").fetchall()
        ]
    }


def _index_html() -> str:
    return """<!doctype html><html><head><meta charset="utf-8">
<title>Triad Tactics UNO</title>
<style>
body{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em}
table{border-collapse:collapse;width:100%}
td,th{border:1px solid #ccc;padding:.3em .6em;text-align:left}
code{background:#f4f4f4;padding:.1em .3em}
</style></head><body>
<h1>Triad Tactics UNO</h1>
<p>Submit an executable agent (newline-JSON protocol v1.0, Triad UNO v1).
See <code>docs/quickstart.md</code>, <code>docs/protocol.md</code>.</p>
<h2>Standings</h2>
<div id="standings">loading…</div>
<h2>Your team</h2>
<p>Team token: <input id="token" size="40" placeholder="paste team token">
<button onclick="me()">status</button></p>
<pre id="me"></pre>
<h2>Upload submission (.zip/.tar.gz)</h2>
<input type="file" id="file"><button onclick="upload()">upload + validate</button>
<pre id="up"></pre>
<script>
async function me(){const t=document.getElementById('token').value;
 const r=await fetch('/api/me',{headers:{Authorization:'Bearer '+t}});
 document.getElementById('me').textContent=await r.text();}
async function upload(){const t=document.getElementById('token').value;
 const f=document.getElementById('file').files[0];if(!f)return;
 const fd=new FormData();fd.append('file',f,f.name);
 const r=await fetch('/api/submissions',
  {method:'POST',headers:{Authorization:'Bearer '+t},body:fd});
 document.getElementById('up').textContent=await r.text();}
fetch('/api/standings?eval_id=final').then(r=>r.json()).then(j=>{
 const s=j.standings||[];
 if(!s.length){document.getElementById('standings').textContent='no final results yet';return;}
 let h='<table><tr><th>rank</th><th>team</th><th>score</th><th>games</th><th>±SE</th></tr>';
 for(const r of s)h+=`<tr><td>${r.rank}</td><td>${r.team}</td>`+
  `<td>${r.score.toFixed(3)}</td><td>${r.games}</td><td>${r.se.toFixed(3)}</td></tr>`;
 document.getElementById('standings').innerHTML=h+'</table>';}).catch(()=>{});
</script></body></html>"""


def create_app(db_path: str | None = None, artifacts: Path | None = None) -> FastAPI:
    """Configure storage paths, reset the connection, and return the app."""
    if db_path is not None:
        _state.db_path = db_path
    if artifacts is not None:
        _state.artifacts = artifacts
    _state.conn = None
    get_conn()
    return app

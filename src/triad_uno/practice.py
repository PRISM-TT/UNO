"""Practice queue: one outstanding job per team, quota, baseline feedback.

Separate seeds from final evaluation; never contributes to final scores.
Feedback: wins, draws, latency, fallbacks, resource peaks, own logs.
Full hidden-information replays stay private; participant artifacts contain
only entitled information.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any, cast

from . import replay as replay_mod
from . import store
from .baselines import HeuristicAgent, RandomAgent
from .engine import GameConfig
from .match_worker import MatchWorker, SeatSpec
from .resources import MatchResources

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Mapping
    from pathlib import Path

    from .agent_session import BaselineAgent

QUOTA_WINDOW_S = 30 * 60
QUOTA_GAMES = 20
PRACTICE_SEED_BASE = 2_000_000


def request_practice(
    conn: sqlite3.Connection, team_id: str, games: int = 20, baselines: str = "heuristic"
) -> tuple[str | None, str | None]:
    """Return (job_id, error). Enforce one-outstanding plus quota."""
    if games < 1 or games > QUOTA_GAMES:
        return None, f"games must be 1..{QUOTA_GAMES}"
    open_row = conn.execute(
        "SELECT id FROM practice_jobs WHERE team_id=? AND state IN ('queued','running') LIMIT 1",
        (team_id,),
    ).fetchone()
    if open_row is not None:
        return None, "one outstanding practice job per team"
    cutoff = store.now() - QUOTA_WINDOW_S
    recent = conn.execute(
        "SELECT config FROM practice_jobs WHERE team_id=? AND state='done' AND created_at > ?",
        (team_id, cutoff),
    ).fetchall()
    used = sum(json.loads(r["config"]).get("games", 0) for r in recent)
    if used + games > QUOTA_GAMES:
        return None, f"quota: {QUOTA_GAMES} practice games per 30 minutes"
    jid = f"prac-{uuid.uuid4().hex[:12]}"
    conn.execute(
        "INSERT INTO practice_jobs(id,team_id,kind,state,config,created_at) VALUES(?,?,?,?,?,?)",
        (
            jid,
            team_id,
            "baseline",
            "queued",
            store.dumps({"games": games, "baselines": baselines}),
            store.now(),
        ),
    )
    return jid, None


def claim_practice(
    conn: sqlite3.Connection, worker_id: str, lease_s: float = 600.0
) -> dict[str, Any] | None:
    """Lease the oldest queued practice job for one worker."""
    row = conn.execute(
        "SELECT * FROM practice_jobs WHERE state='queued' ORDER BY created_at LIMIT 1"
    ).fetchone()
    if row is None:
        return None
    conn.execute(
        "UPDATE practice_jobs SET state='running', worker_id=?, lease_expires=? "
        "WHERE id=? AND state='queued'",
        (worker_id, store.now() + lease_s, row["id"]),
    )
    return dict(conn.execute("SELECT * FROM practice_jobs WHERE id=?", (row["id"],)).fetchone())


def _resolve_cmd(conn: sqlite3.Connection, team_id: str) -> list[str] | None:
    """Practice uses the latest VALID version (not the frozen final)."""
    row = conn.execute(
        "SELECT manifest FROM submission_versions WHERE team_id=? AND state='VALID' "
        "ORDER BY version_no DESC LIMIT 1",
        (team_id,),
    ).fetchone()
    if row is None:
        return None
    entrypoint = json.loads(row["manifest"]).get("entrypoint")
    return cast("list[str] | None", entrypoint)


def run_practice_job(
    conn: sqlite3.Connection, job: dict[str, Any], artifact_dir: Path
) -> dict[str, Any]:
    """Run one leased practice job and persist its summary result."""
    cfg = json.loads(job["config"])
    games = int(cfg.get("games", 20))
    kind = cfg.get("baselines", "heuristic")
    cmd = _resolve_cmd(conn, job["team_id"])
    if cmd is None:
        result = {"ok": False, "error": "no VALID version to practice"}
        conn.execute(
            "UPDATE practice_jobs SET state='failed', result=? WHERE id=?",
            (store.dumps(result), job["id"]),
        )
        return result
    wins = draws = fallbacks = faults = 0
    lat_all: list[float] = []
    placements_count = [0, 0, 0, 0]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for i in range(games):
        seed = PRACTICE_SEED_BASE + (abs(hash(job["id"])) % 100_000) + i
        seat = i % 4
        specs = {seat: SeatSpec(seat=seat, backend="subprocess", cmd=cmd)}
        baselines: Mapping[int, BaselineAgent]
        if kind == "random":
            baselines = {s: RandomAgent(seed + s) for s in range(4) if s != seat}
        else:
            baselines = {s: HeuristicAgent(seed + s) for s in range(4) if s != seat}
        worker = MatchWorker(
            resources=MatchResources(decision_deadline_s=5.0, startup_deadline_s=30.0),
            baselines=baselines,
        )
        _, res = worker.run_match(seed, specs, GameConfig(), game_id=f"{job['id']}-g{i}")
        outcome = res.outcome
        if outcome.get("is_draw"):
            draws += 1
        else:
            pos = outcome["placements"].index(seat)
            placements_count[pos] += 1
            if pos == 0:
                wins += 1
        fallbacks += res.fallbacks.get(seat, 0)
        faults += sum(1 for f in res.faults if f["seat"] == seat)
        lat_all.extend(res.latencies.get(seat, []))
        replay_mod.save_replay(
            artifact_dir,
            f"{job['id']}-g{i}",
            replay_mod.participant_view(
                {
                    "game_id": f"{job['id']}-g{i}",
                    "team_id": job["team_id"],
                    "seed": seed,
                    "seat": seat,
                    "outcome": outcome,
                    "turns": res.turns,
                    "history": None,
                    "actions": [],
                },
                seat,
            ),
        )
    lat_all.sort()

    def pct(p: float) -> float:
        """Return the p-quantile latency (0.0 when no samples exist)."""
        return lat_all[min(len(lat_all) - 1, int(p * len(lat_all)))] if lat_all else 0.0

    result = {
        "ok": True,
        "games": games,
        "wins": wins,
        "draws": draws,
        "placements": placements_count,
        "fallbacks": fallbacks,
        "faults": faults,
        "latency": {
            "mean": sum(lat_all) / len(lat_all) if lat_all else 0,
            "p50": pct(0.5),
            "max": lat_all[-1] if lat_all else 0,
            "n": len(lat_all),
        },
    }
    conn.execute(
        "UPDATE practice_jobs SET state='done', result=? WHERE id=?",
        (store.dumps(result), job["id"]),
    )
    return result


def expire_practice_leases(conn: sqlite3.Connection) -> int:
    """Requeue running practice jobs whose leases have expired."""
    now = store.now()
    rows = conn.execute(
        "SELECT id FROM practice_jobs WHERE state='running' AND lease_expires <= ?",
        (now,),
    ).fetchall()
    for r in rows:
        conn.execute("UPDATE practice_jobs SET state='queued', worker_id='' WHERE id=?", (r["id"],))
    return len(rows)


def job_status(conn: sqlite3.Connection, job_id: str, team_id: str) -> dict[str, Any] | None:
    """Return one practice job with config/result decoded, or None."""
    row = conn.execute(
        "SELECT * FROM practice_jobs WHERE id=? AND team_id=?", (job_id, team_id)
    ).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["config"] = json.loads(d["config"])
    d["result"] = json.loads(d["result"])
    return d

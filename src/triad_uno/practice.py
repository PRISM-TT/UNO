"""Practice queue: one outstanding job per team, quota, baseline feedback.

Separate seeds from final evaluation; never contributes to final scores.
Feedback: wins, draws, latency, fallbacks, resource peaks, own logs.
Full hidden-information replays stay private; participant artifacts contain
only entitled information.
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from . import replay as replay_mod
from . import store
from .baselines import HeuristicAgent, RandomAgent
from .engine import GameConfig
from .match_worker import MatchWorkerPool, SeatSpec
from .resources import AdmissionController, MatchResources
from .submissions import _local_command, _materialize, safe_extract

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Mapping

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
    now = store.now()
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute(
            "SELECT * FROM practice_jobs WHERE state='queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        cur = conn.execute(
            "UPDATE practice_jobs SET state='running', worker_id=?, lease_expires=? "
            "WHERE id=? AND state='queued'",
            (worker_id, now + lease_s, row["id"]),
        )
        if cur.rowcount != 1:
            conn.execute("COMMIT")
            return None
        claimed = conn.execute("SELECT * FROM practice_jobs WHERE id=?", (row["id"],)).fetchone()
        conn.execute("COMMIT")
        return dict(claimed) if claimed is not None else None
    except Exception:
        conn.execute("ROLLBACK")
        raise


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


def _resolve_spec(
    conn: sqlite3.Connection, team_id: str, local_contexts: list[Path]
) -> SeatSpec | None:
    """Resolve the latest valid submission using its validated runtime setup."""
    row = conn.execute(
        "SELECT manifest, archive_path, digest, report FROM submission_versions "
        "WHERE team_id=? AND state='VALID' ORDER BY version_no DESC LIMIT 1",
        (team_id,),
    ).fetchone()
    if row is None:
        return None
    manifest = json.loads(row["manifest"])
    entrypoint = manifest.get("entrypoint")
    if not isinstance(entrypoint, list) or not entrypoint:
        return None
    report = json.loads(row["report"] or "{}")
    stages = report.get("stages", {})
    build = stages.get("build", {}) if isinstance(stages, dict) else {}
    if build.get("mode") == "docker":
        image = build.get("image") or row["digest"]
        if not image:
            return None
        return SeatSpec(
            seat=0,
            backend="docker",
            image=str(image),
            entrypoint=list(entrypoint),
            gpu=manifest.get("execution") == "gpu",
        )

    archive = row["archive_path"]
    if not archive:
        return None
    archive_path = Path(archive)
    files, err = safe_extract(archive_path.read_bytes(), archive_path.name)
    if err is not None or files is None:
        raise ValueError(err or "unable to extract submission")
    context = _materialize(files, archive_path.parent)
    local_contexts.append(context)
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": str(Path(__file__).parents[1]),
        "HOME": str(context / ".home"),
    }
    (context / ".home").mkdir(exist_ok=True)
    command = _local_command(list(entrypoint), context)
    return SeatSpec(seat=0, backend="subprocess", cmd=command, cwd=str(context), env=env)


def run_practice_job(
    conn: sqlite3.Connection,
    job: dict[str, Any],
    artifact_dir: Path,
    admission: AdmissionController | None = None,
    sessions: MatchWorkerPool | None = None,
) -> dict[str, Any]:
    """Run one leased practice job and persist its summary result."""
    cfg = json.loads(job["config"])
    games = int(cfg.get("games", 20))
    kind = cfg.get("baselines", "heuristic")
    local_contexts: list[Path] = []
    warm = sessions or MatchWorkerPool()
    try:
        spec = _resolve_spec(conn, job["team_id"], local_contexts)
        if spec is None:
            result = {"ok": False, "error": "no VALID version to practice"}
            conn.execute(
                "UPDATE practice_jobs SET state='failed', result=? WHERE id=?",
                (store.dumps(result), job["id"]),
            )
            return result
        return _run_practice_games(conn, job, artifact_dir, spec, (games, kind, admission), warm)
    finally:
        if sessions is None:
            warm.close()
        elif local_contexts:
            warm.close_current()
        for context in local_contexts:
            shutil.rmtree(context, ignore_errors=True)


def _run_practice_games(  # noqa: PLR0913, PLR0917 - leased practice execution inputs
    conn: sqlite3.Connection,
    job: dict[str, Any],
    artifact_dir: Path,
    spec: SeatSpec,
    practice_config: tuple[int, str, AdmissionController | None],
    sessions: MatchWorkerPool,
) -> dict[str, Any]:
    """Run practice games after the validated seat runtime is resolved."""
    games, kind, admission = practice_config
    resources = (
        replace(admission.resources, decision_deadline_s=5.0, startup_deadline_s=30.0)
        if admission
        else MatchResources(decision_deadline_s=5.0, startup_deadline_s=30.0)
    )
    admission = admission or AdmissionController(resources)
    wins = draws = fallbacks = faults = 0
    lat_all: list[float] = []
    placements_count = [0, 0, 0, 0]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    staged_dir = artifact_dir / ".attempts" / job["id"] / uuid.uuid4().hex
    for i in range(games):
        owned = conn.execute(
            "SELECT 1 FROM practice_jobs WHERE id=? AND worker_id=? AND state='running' "
            "AND lease_expires>?",
            (job["id"], job["worker_id"], store.now()),
        ).fetchone()
        if owned is None:
            msg = "practice lease was lost during execution"
            raise RuntimeError(msg)
        seed = PRACTICE_SEED_BASE + (abs(hash(job["id"])) % 100_000) + i
        seat = i % 4
        specs = {
            seat: SeatSpec(
                seat=seat,
                backend=spec.backend,
                cmd=list(spec.cmd) if spec.cmd is not None else None,
                image=spec.image,
                entrypoint=list(spec.entrypoint),
                gpu=spec.gpu,
                cwd=spec.cwd,
                env=spec.env,
            )
        }
        baselines: Mapping[int, BaselineAgent]
        if kind == "random":
            baselines = {s: RandomAgent(seed + s) for s in range(4) if s != seat}
        else:
            baselines = {s: HeuristicAgent(seed + s) for s in range(4) if s != seat}
        worker = sessions.get(resources, admission, baselines)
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
        replay = replay_mod.participant_view(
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
        )
        # Private storage metadata used by the replay endpoint for practice
        # authorization; participant_view omits it from API responses.
        replay["_owner_team_id"] = job["team_id"]
        replay_mod.save_replay(
            staged_dir,
            f"{job['id']}-g{i}",
            replay,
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
    changed = conn.execute(
        "UPDATE practice_jobs SET state='done', result=? WHERE id=? AND worker_id=? "
        "AND state='running' AND lease_expires>?",
        (store.dumps(result), job["id"], job["worker_id"], store.now()),
    ).rowcount
    if not changed:
        msg = "practice lease was lost before completion"
        raise RuntimeError(msg)
    # Only the executor that accepted this job may publish its replays.
    # A stale executor leaves attempt-local files, never public artifacts.
    if staged_dir.exists():
        for staged in staged_dir.glob("*.json"):
            staged.replace(artifact_dir / staged.name)
    return result


def expire_practice_leases(conn: sqlite3.Connection) -> int:
    """Requeue running practice jobs whose leases have expired."""
    now = store.now()
    return conn.execute(
        "UPDATE practice_jobs SET state='queued', worker_id='' "
        "WHERE state='running' AND lease_expires <= ?",
        (now,),
    ).rowcount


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

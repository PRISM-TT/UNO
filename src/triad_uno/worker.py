"""Background worker: leases eval games + practice jobs until queues drain.

Single-host first version: PostgreSQL-backed leasing in the plan maps to
the store's expiring leases here. Run one or more worker processes;
uniqueness constraints prevent double scoring after restarts.
"""

from __future__ import annotations

import time
from pathlib import Path

from . import evaluation as eval_mod
from . import practice as practice_mod
from . import store


def run_worker(db_path: str, artifacts: Path, worker_id: str, eval_id: str = "final",
               poll_s: float = 2.0, max_games: int | None = None) -> dict:
    conn = store.connect(db_path)
    artifacts = Path(artifacts)
    done = failed = 0
    while True:
        if store.get_meta(conn, "paused", "") == "1":
            time.sleep(poll_s)
            continue
        eval_mod.expire_leases(conn)
        practice_mod.expire_practice_leases(conn)
        # Practice first (fast feedback), then official games.
        pjob = practice_mod.claim_practice(conn, worker_id)
        if pjob is not None:
            try:
                practice_mod.run_practice_job(conn, pjob, artifacts / "practice")
                done += 1
            except Exception:  # noqa: BLE001 — requeue, never crash the worker
                conn.execute("UPDATE practice_jobs SET state='queued', worker_id='' WHERE id=?",
                             (pjob["id"],))
                failed += 1
            continue
        claim = eval_mod.claim_game(conn, eval_id, worker_id)
        if claim is None:
            break
        try:
            eval_mod.execute_claimed(conn, claim, eval_id, artifacts / "replays")
            done += 1
        except Exception:  # noqa: BLE001 — already requeued inside execute_claimed
            failed += 1  # infra fault already requeued inside execute_claimed
        if max_games is not None and done >= max_games:
            break
        time.sleep(0.1)
    return {"done": done, "failed": failed,
            "progress": eval_mod.eval_progress(conn, eval_id)}


def main(db_path: str, artifacts: str, worker_id: str, eval_id: str = "final",
         max_games: int | None = None) -> int:
    out = run_worker(db_path, Path(artifacts), worker_id, eval_id, max_games=max_games)
    print(out)
    return 0

"""Background worker: leases eval games + practice jobs until queues drain.

Single-host first version: PostgreSQL-backed leasing in the plan maps to
the store's expiring leases here. Run one or more worker processes;
uniqueness constraints prevent double scoring after restarts.
"""

from __future__ import annotations

import contextlib
import sys
import time
from pathlib import Path
from typing import Any, TypedDict, Unpack

from . import evaluation as eval_mod
from . import practice as practice_mod
from . import store


class _WorkerOptions(TypedDict, total=False):
    """Optional keyword knobs for :func:`run_worker`."""

    poll_s: float
    max_games: int | None


def run_worker(
    db_path: str,
    artifacts: Path,
    worker_id: str,
    eval_id: str = "final",
    **options: Unpack[_WorkerOptions],
) -> dict[str, Any]:
    """Lease and execute practice/eval jobs until the queue drains.

    Returns counts of completed and failed jobs plus evaluation progress.
    """
    poll_s = options.get("poll_s", 2.0)
    max_games = options.get("max_games")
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
            succeeded = False
            with contextlib.suppress(Exception):
                practice_mod.run_practice_job(conn, pjob, artifacts / "practice")
                succeeded = True
            if succeeded:
                done += 1
            else:
                conn.execute(
                    "UPDATE practice_jobs SET state='queued', worker_id='' WHERE id=?",
                    (pjob["id"],),
                )
                failed += 1
            continue
        claim = eval_mod.claim_game(conn, eval_id, worker_id)
        if claim is None:
            break
        succeeded = False
        with contextlib.suppress(Exception):
            eval_mod.execute_claimed(conn, claim, eval_id, artifacts / "replays")
            succeeded = True
        if succeeded:
            done += 1
        else:
            failed += 1
        if max_games is not None and done >= max_games:
            break
        time.sleep(0.1)
    return {
        "done": done,
        "failed": failed,
        "progress": eval_mod.eval_progress(conn, eval_id),
    }


def main(
    db_path: str,
    artifacts: str,
    worker_id: str,
    eval_id: str = "final",
    max_games: int | None = None,
) -> int:
    """Run the worker once from the command line and print its summary."""
    out = run_worker(db_path, Path(artifacts), worker_id, eval_id, max_games=max_games)
    sys.stdout.write(str(out) + "\n")
    return 0

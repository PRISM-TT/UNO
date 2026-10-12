"""Bounded threaded dispatcher for leased practice and evaluation jobs.

Only the dispatcher claims jobs. Each execution and lease heartbeat owns a
separate SQLite connection. Host file locks coordinate other dispatchers
using the same artifact directory, including after process crashes.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, Unpack, cast

from . import evaluation as eval_mod
from . import practice as practice_mod
from . import store
from .match_worker import MatchWorkerPool
from .resources import AdmissionController, MatchResources, resource_settings

if TYPE_CHECKING:
    from collections.abc import Mapping

MAX_FAILURES = 3
MAX_REPORTED_ERRORS = 20
JobResult = tuple[bool, str | None]


class _PoolOptions(TypedDict, total=False):
    """Execution pool and published host budgets."""

    concurrency: int | None
    host_cpus: float
    host_ram_gib: float
    host_gpu_gib: float


class _WorkerOptions(_PoolOptions, total=False):
    """Optional dispatcher settings."""

    poll_s: float
    max_games: int | None


def _practice_heartbeat(db_path: str, job: Mapping[str, Any], stop: threading.Event) -> None:
    """Renew a practice lease without sharing the executor's transaction."""
    conn = store.connect(db_path, initialize=False)
    try:
        while not stop.wait(30.0):
            changed = conn.execute(
                "UPDATE practice_jobs SET lease_expires=? WHERE id=? AND worker_id=? "
                "AND state='running'",
                (store.now() + 600.0, job["id"], job["worker_id"]),
            ).rowcount
            if not changed:
                return
    except sqlite3.Error:
        # Execution checks ownership/expiry before each game and completion.
        return
    finally:
        conn.close()


@dataclass(frozen=True)
class _Runtime:
    db_path: str
    artifacts: Path
    eval_id: str
    admission: AdmissionController
    sessions: MatchWorkerPool = field(default_factory=MatchWorkerPool)

    def execute(self, kind: str, job: Mapping[str, Any]) -> JobResult:
        """Execute one job with its own DB connection and lease heartbeat."""
        conn = store.connect(self.db_path, initialize=False)
        stop = threading.Event()
        heartbeat = None
        try:
            if kind == "practice":
                heartbeat = threading.Thread(
                    target=_practice_heartbeat, args=(self.db_path, job, stop), daemon=True
                )
                heartbeat.start()
                out = practice_mod.run_practice_job(
                    conn, dict(job), self.artifacts / "practice", self.admission, self.sessions
                )
            else:
                out = eval_mod.execute_claimed(
                    conn,
                    cast("eval_mod.Claim", job),
                    self.eval_id,
                    self.artifacts / "replays",
                    eval_mod.RunOptions(admission=self.admission, sessions=self.sessions),
                )
            return bool(out.get("ok")), None if out.get("ok") else str(out)
        except Exception as exc:  # noqa: BLE001 - report job failures, keep other games running
            if kind == "practice":
                conn.execute(
                    "UPDATE practice_jobs SET state='queued', worker_id='' WHERE id=? "
                    "AND worker_id=? AND state='running'",
                    (job["id"], job["worker_id"]),
                )
            return False, f"{type(exc).__name__}: {exc}"
        finally:
            stop.set()
            if heartbeat is not None:
                heartbeat.join(timeout=1.0)
            conn.close()


@dataclass
class _Dispatcher:
    conn: sqlite3.Connection
    runtime: _Runtime
    worker_id: str
    concurrency: int
    max_games: int | None
    poll_s: float
    done: int = 0
    failed: int = 0
    submitted: int = 0
    errors: list[str] = field(default_factory=list)
    failures: dict[str, int] = field(default_factory=dict)
    stopped: str | None = None
    pending: dict[Future[JobResult], str] = field(default_factory=dict)

    def _can_submit(self) -> bool:
        return self.max_games is None or self.submitted < self.max_games

    def _fill(self, pool: ThreadPoolExecutor) -> None:
        eval_mod.expire_leases(self.conn)
        practice_mod.expire_practice_leases(self.conn)
        while len(self.pending) < self.concurrency and self._can_submit():
            owner = f"{self.worker_id}-{self.submitted}"
            job: Mapping[str, Any] | None = practice_mod.claim_practice(self.conn, owner)
            kind, id_key = "practice", "id"
            if job is None:
                job = eval_mod.claim_game(self.conn, self.runtime.eval_id, owner)
                kind, id_key = "eval", "game_id"
            if job is None:
                break
            values = cast("Mapping[str, Any]", job)
            key = f"{kind}:{values[id_key]}"
            future = pool.submit(self.runtime.execute, kind, job)
            self.pending[future] = key
            self.submitted += 1

    def _collect(self, finished: set[Future[JobResult]]) -> None:
        for future in finished:
            key = self.pending.pop(future)
            try:
                ok, error = future.result()
            except Exception as exc:  # noqa: BLE001 - include failures before execution starts
                ok, error = False, f"{type(exc).__name__}: {exc}"
            if ok:
                self.done += 1
                continue
            self.failed += 1
            self.failures[key] = self.failures.get(key, 0) + 1
            if len(self.errors) < MAX_REPORTED_ERRORS:
                self.errors.append(f"{key}: {error}")
            if self.failures[key] >= MAX_FAILURES:
                self.stopped = f"stopped after {MAX_FAILURES} failed attempts for {key}"

    def run(self) -> dict[str, Any]:
        """Drain available jobs; never submit more jobs than there are slots."""
        with ThreadPoolExecutor(
            max_workers=self.concurrency, thread_name_prefix="uno-worker"
        ) as pool:
            while True:
                if self.runtime.admission.unhealthy_reason:
                    self.stopped = self.runtime.admission.unhealthy_reason
                paused = store.get_meta(self.conn, "paused", "") == "1"
                if not paused and self.stopped is None:
                    self._fill(pool)
                if not self.pending:
                    if paused and self.stopped is None and self._can_submit():
                        threading.Event().wait(self.poll_s)
                        continue
                    break
                finished, _ = wait(self.pending, timeout=self.poll_s, return_when=FIRST_COMPLETED)
                self._collect(finished)
        return {
            "done": self.done,
            "failed": self.failed,
            "submitted": self.submitted,
            "errors": self.errors,
            "stopped": self.stopped,
            "progress": eval_mod.eval_progress(self.conn, self.runtime.eval_id),
        }


def run_worker(
    db_path: str,
    artifacts: Path,
    worker_id: str,
    eval_id: str = "final",
    **options: Unpack[_WorkerOptions],
) -> dict[str, Any]:
    """Drain queues with bounded in-flight jobs and up to three failed attempts.

    max_games bounds submitted jobs (including practice jobs and retries).
    Concurrency defaults to the frozen evaluation cap; an explicit value may
    lower that cap but cannot raise it halfway through an evaluation.
    """
    poll_s = options.get("poll_s", 2.0)
    if poll_s <= 0:
        msg = "poll_s must be positive"
        raise ValueError(msg)
    max_games = options.get("max_games")
    if max_games is not None and max_games < 1:
        msg = "max_games must be positive"
        raise ValueError(msg)
    conn = store.connect(db_path)
    admission = None
    try:
        row = conn.execute("SELECT config FROM eval_manifests WHERE id=?", (eval_id,)).fetchone()
        if row is None:
            resources = MatchResources(match_concurrency=options.get("concurrency") or 1)
            uses_gpu = False
        else:
            config = json.loads(row["config"])
            resources = resource_settings(config.get("resources", {}))
            uses_gpu = any(
                entry.get("execution") == "gpu" for entry in config.get("entries", {}).values()
            )
        concurrency = options.get("concurrency")
        if concurrency is None:
            concurrency = resources.match_concurrency
        if concurrency < 1 or concurrency > resources.match_concurrency:
            msg = "concurrency must be positive and <= the frozen match_concurrency"
            raise ValueError(msg)
        admission = AdmissionController(
            resources=resources,
            host_cpus=options.get("host_cpus", 9.0),
            host_ram_gib=options.get("host_ram_gib", 50.0),
            host_gpu_gib=options.get("host_gpu_gib", 48.0),
            lock_dir=Path(artifacts).resolve() / ".host-admission",
        )
        error = admission.check_static(gpu=uses_gpu)
        if error:
            raise ValueError(error)
        runtime = _Runtime(db_path, Path(artifacts), eval_id, admission)
        try:
            return _Dispatcher(conn, runtime, worker_id, concurrency, max_games, poll_s).run()
        finally:
            runtime.sessions.close()
    finally:
        if admission is not None:
            admission.close()
        conn.close()


def main(
    db_path: str,
    artifacts: str,
    worker_id: str,
    eval_id: str = "final",
    max_games: int | None = None,
    **options: Unpack[_PoolOptions],
) -> int:
    """Run a dispatcher and print its final summary."""
    out = run_worker(db_path, Path(artifacts), worker_id, eval_id, max_games=max_games, **options)
    sys.stdout.write(str(out) + "\n")
    return 1 if out["failed"] or out["stopped"] else 0

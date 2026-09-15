"""Submission package, versioning, and freeze tests (no subprocesses)."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from typing import TYPE_CHECKING

from triad_uno import store, submissions

if TYPE_CHECKING:
    import sqlite3
    from pathlib import Path

ENTRYPOINT = [sys.executable, "src/agent.py"]


def make_archive(
    entrypoint: list[str] | str = ENTRYPOINT,
    execution: str = "cpu",
    extra: dict[str, str] | None = None,
    missing: tuple[str, ...] = (),
) -> bytes:
    """Build a minimal valid submission archive for the given options."""
    manifest = {
        "game": "triad-uno-v1",
        "protocol_version": "1.0",
        "entrypoint": entrypoint,
        "execution": execution,
        "language": "python",
        "models": [],
    }
    files = {
        "submission.json": json.dumps(manifest),
        "Dockerfile": "FROM python:3.11\n",
        "src/agent.py": "x=1\n",
        "README.md": "# t\n",
        "provenance.md": "none\n",
    }
    files.update(extra or {})
    for m in missing:
        files.pop(m, None)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def make_conn(tmp_path: Path) -> sqlite3.Connection:
    """Open a fresh database with a single registered team."""
    conn = store.connect(tmp_path / "t.db")
    conn.execute(
        "INSERT INTO teams(id,name,token_hash,created_at) VALUES(?,?,?,?)",
        ("t1", "Team 1", "h1", 1.0),
    )
    return conn


def test_rejects_unsafe_paths_and_missing_entries() -> None:
    """Unsafe paths, missing files, and malformed manifests are rejected."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../../evil.py", "x")
        z.writestr("submission.json", "{}")
    files, err = submissions.safe_extract(buf.getvalue(), "s.zip")
    assert files is None
    assert err is not None
    assert "unsafe" in err
    files, err = submissions.safe_extract(make_archive(missing=("Dockerfile",)), "s.zip")
    assert files is None
    assert err is not None
    assert "Dockerfile" in err
    files, err = submissions.safe_extract(make_archive(entrypoint="not-a-list"), "s.zip")
    assert files is None
    assert err is not None
    assert "entrypoint" in err


def test_version_lifecycle_and_invalid_keeps_old_valid(tmp_path: Path) -> None:
    """Invalid uploads record failure without disturbing the old valid version."""
    conn = make_conn(tmp_path)
    art = tmp_path / "art"
    vid1, err = submissions.create_version(conn, "t1", make_archive(), "s.zip", art)
    assert err is None
    conn.execute("UPDATE submission_versions SET state='VALID' WHERE id=?", (vid1,))
    assert submissions.designate_final(conn, "t1", vid1) is None
    # Invalid new upload records failure but leaves the old VALID intact.
    vid2, err = submissions.create_version(
        conn, "t1", make_archive(missing=("src/agent.py",)), "s.zip", art
    )
    assert err is not None
    row = conn.execute("SELECT state FROM submission_versions WHERE id=?", (vid1,)).fetchone()
    assert row["state"] == "VALID"
    row2 = conn.execute("SELECT state FROM submission_versions WHERE id=?", (vid2,)).fetchone()
    assert row2["state"] == "VALIDATION_FAILED"
    # Only VALID can be designated.
    assert submissions.designate_final(conn, "t1", vid2) is not None


def test_freeze_picks_designated_else_latest_valid(tmp_path: Path) -> None:
    """Freeze prefers the designated entry, else the latest valid before deadline."""
    conn = make_conn(tmp_path)
    art = tmp_path / "art"
    v1, _ = submissions.create_version(conn, "t1", make_archive(), "s.zip", art)
    v2, _ = submissions.create_version(conn, "t1", make_archive(), "s.zip", art)
    for v in (v1, v2):
        conn.execute(
            "UPDATE submission_versions SET state='VALID', created_at=? WHERE id=?",
            (100.0 if v == v1 else 200.0, v),
        )
    assert submissions.designate_final(conn, "t1", v1) is None
    frozen = submissions.freeze_entries(conn, deadline=300.0)
    assert frozen["t1"] == v1  # designated wins over newer
    conn.execute("DELETE FROM final_designations WHERE team_id='t1'")
    frozen = submissions.freeze_entries(conn, deadline=300.0)
    assert frozen["t1"] == v2  # latest valid before deadline
    frozen = submissions.freeze_entries(conn, deadline=150.0)
    assert frozen["t1"] == v1  # v2 created after the deadline
    assert submissions.get_frozen(conn)["t1"] == v1


def test_run_validation_stub_marks_valid(tmp_path: Path) -> None:
    """The validation stub marks a submission VALID and reports baselines."""
    conn = make_conn(tmp_path)
    vid, _ = submissions.create_version(conn, "t1", make_archive(), "s.zip", tmp_path / "art")
    report = submissions.run_validation(
        conn,
        vid,
        run_games=lambda _cmd, n, **_kw: [{"fallbacks": {0: 0}} for _ in range(n)],
    )
    assert (
        conn.execute("SELECT state FROM submission_versions WHERE id=?", (vid,)).fetchone()["state"]
        == "VALID"
    )
    assert report["stages"]["baseline_games"] == {"ok": True, "fallbacks": 0}

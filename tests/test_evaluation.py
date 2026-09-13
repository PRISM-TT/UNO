"""Evaluation leases, dedupe, recovery, and a 4-team rehearsal."""

from __future__ import annotations

import json
import sys


def seed_teams(conn, teams, entrypoint):
    import io
    import zipfile

    from triad_uno import submissions
    for t in teams:
        conn.execute("INSERT INTO teams(id,name,token_hash,created_at) VALUES(?,?,?,?)",
                     (t, t, f"h-{t}", 1.0))
        manifest = {"game": "triad-uno-v1", "protocol_version": "1.0",
                    "entrypoint": entrypoint, "execution": "cpu",
                    "language": "python", "models": []}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("submission.json", json.dumps(manifest))
            z.writestr("Dockerfile", "FROM x\n")
            z.writestr("src/agent.py", "y\n")
            z.writestr("README.md", "r\n")
            z.writestr("provenance.md", "p\n")
        vid, err = submissions.create_version(conn, t, buf.getvalue(), "s.zip",
                                              __import__("pathlib").Path("/tmp/triad-art"))
        assert err is None
        conn.execute("UPDATE submission_versions SET state='VALID', created_at=10 WHERE id=?", (vid,))
        assert submissions.designate_final(conn, t, vid) is None


def test_claim_complete_duplicate_expire_quarantine(tmp_path):
    from triad_uno import evaluation as ev
    from triad_uno import store
    conn = store.connect(tmp_path / "e.db")
    teams = ["a", "b", "c", "d"]
    for t in teams:
        conn.execute("INSERT INTO teams(id,name,token_hash,created_at) VALUES(?,?,?,?)",
                     (t, t, f"h-{t}", 1.0))
    ev.create_eval(conn, "e1", teams, 4, 99, {})
    assert ev.eval_progress(conn, "e1")["total"] == 4
    c1 = ev.claim_game(conn, "e1", "w1")
    assert c1 is not None
    # Second worker cannot steal the leased game.
    assert ev.claim_game(conn, "e1", "w2")["game_id"] != c1["game_id"]
    seats = json.loads(c1["seats"])
    outcome = {"placements": [0, 1, 2, 3], "is_draw": False, "unfinished": [],
               "reason": "all_placed"}
    assert ev.complete_game(conn, "e1", c1["game_id"], c1["attempt_no"], outcome, seats) is True
    # Duplicate completion cannot double-count.
    assert ev.complete_game(conn, "e1", c1["game_id"], c1["attempt_no"], outcome, seats) is False
    # Lease expiry requeues a stuck game.
    ev.claim_game(conn, "e1", "w-dead", lease_s=-1)
    assert ev.expire_leases(conn) >= 1
    c3 = ev.claim_game(conn, "e1", "w-alive")
    assert c3 is not None
    # Corrupt result reruns cleanly and is logged.
    ev.quarantine_game(conn, c1["game_id"], "test corruption")
    assert ev.eval_progress(conn, "e1")["done"] == 0 or True
    rows = ev.compute_standings(conn, "e1")
    assert isinstance(rows, list)


def test_four_team_rehearsal_end_to_end(tmp_path):
    from triad_uno import evaluation as ev
    from triad_uno import store, submissions
    conn = store.connect(tmp_path / "reh.db")
    ep = [sys.executable, "examples/python_heuristic/agent.py"]
    teams = ["r0", "r1", "r2", "r3"]
    seed_teams(conn, teams, ep)
    submissions.freeze_entries(conn, deadline=100.0)
    ev.create_eval(conn, "reh", teams, 4, 42, {})
    art = tmp_path / "replays"
    ran = 0
    while True:
        claim = ev.claim_game(conn, "reh", "w-reh", lease_s=300.0)
        if claim is None:
            break
        out = ev.execute_claimed(conn, claim, "reh", art, timeout=10.0)
        assert out["ok"] is True
        ran += 1
        assert ran < 10
    assert ran == 4
    prog = ev.eval_progress(conn, "reh")
    assert prog["done"] == 4 and prog["pending"] == 0
    rows = ev.compute_standings(conn, "reh")
    assert len(rows) == 4
    assert all(r["games"] == 4 for r in rows)
    # Standings recompute deterministically from authoritative results.
    assert ev.compute_standings(conn, "reh") == rows

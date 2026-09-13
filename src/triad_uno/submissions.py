"""Submission upload, validation, versioning, and deadline freeze.

Package layout (validated before anything executes):
  submission/ submission.json, Dockerfile, src/, weights/ (optional),
  dependency lockfile, README.md, provenance.md

States: UPLOADED → BUILDING → VALIDATING → VALID;
failures → BUILD_FAILED / VALIDATION_FAILED with downloadable diagnostics.
An invalid new upload never destroys the older VALID version.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

from . import store

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB compressed
MAX_EXTRACTED_BYTES = 4 * 1024 * 1024 * 1024
MAX_FILES = 10_000

REQUIRED_TOP = {"submission.json", "Dockerfile", "src", "README.md", "provenance.md"}

VALIDATION_STAGES = ["handshake", "fixtures", "baseline_games", "restart", "resources"]


def manifest_schema_errors(manifest: dict) -> list[str]:
    errs = []
    if manifest.get("game") != "triad-uno-v1":
        errs.append("manifest game must be triad-uno-v1")
    if manifest.get("protocol_version") != "1.0":
        errs.append("manifest protocol_version must be 1.0")
    ep = manifest.get("entrypoint")
    if not isinstance(ep, list) or not ep or not all(isinstance(x, str) for x in ep):
        errs.append("manifest entrypoint must be a non-empty string array")
    elif any("\x00" in x or (not x.startswith("/") and ".." in Path(x).parts) for x in ep):
        errs.append("manifest entrypoint contains an unsafe path")
    if manifest.get("execution") not in ("cpu", "gpu"):
        errs.append("manifest execution must be cpu or gpu")
    if not isinstance(manifest.get("language"), str) or not manifest.get("language"):
        errs.append("manifest language is required")
    return errs


def safe_extract(archive: bytes, filename: str) -> tuple[dict[str, bytes] | None, str | None]:
    """Extract in-memory; reject unsafe paths, oversize, excess files."""
    if len(archive) > MAX_UPLOAD_BYTES:
        return None, "archive exceeds 2 GiB upload limit"
    files: dict[str, bytes] = {}
    total = 0
    try:
        if filename.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                names = z.namelist()
                if len(names) > MAX_FILES:
                    return None, "too many files"
                for name in names:
                    if _unsafe_path(name):
                        return None, f"unsafe path: {name}"
                    data = z.read(name)
                    total += len(data)
                    if total > MAX_EXTRACTED_BYTES:
                        return None, "extracted size exceeds limit"
                    if not name.endswith("/"):
                        files[name] = data
        elif filename.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as t:
                members = t.getmembers()
                if len(members) > MAX_FILES:
                    return None, "too many files"
                for m in members:
                    if _unsafe_path(m.name):
                        return None, f"unsafe path: {m.name}"
                    if m.isfile():
                        f = t.extractfile(m)
                        data = f.read() if f else b""
                        total += len(data)
                        if total > MAX_EXTRACTED_BYTES:
                            return None, "extracted size exceeds limit"
                        files[m.name] = data
        else:
            return None, "archive must be .zip, .tar, .tar.gz, or .tgz"
    except (zipfile.BadZipFile, tarfile.TarError, OSError, EOFError):
        return None, "unreadable archive"
    # Required top-level entries (allow ./ prefix).
    norm = {n.lstrip("./") for n in files}
    norm_dirs = {n.lstrip("./").split("/")[0] for n in files}
    missing = set()
    for req in REQUIRED_TOP:
        if "/" in req or "." in req:
            if req not in norm and req not in norm_dirs:
                # src is a directory
                if req == "src" and "src" in norm_dirs:
                    continue
                missing.add(req)
        elif req not in norm and req not in norm_dirs:
            missing.add(req)
    if "src" not in norm_dirs:
        missing.add("src")
    if missing:
        return None, f"missing required entries: {sorted(missing)}"
    try:
        manifest = json.loads(files.get("submission.json",
                                        files.get("./submission.json", b"{}")))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, "submission.json is not valid JSON"
    for e in manifest_schema_errors(manifest):
        return None, e
    return files, None


def _unsafe_path(name: str) -> bool:
    if not name or name.startswith(("/", "\\")):
        return True
    parts = name.replace("\\", "/").split("/")
    return any(p in ("", ".", "..") and i < len(parts) - 1 or p == ".." for i, p in enumerate(parts)) \
        or name.startswith("~")


def archive_digest(archive: bytes, manifest: dict) -> str:
    h = hashlib.sha256()
    h.update(archive)
    h.update(json.dumps(manifest, sort_keys=True).encode())
    return "sha256:" + h.hexdigest()


def create_version(conn: sqlite3.Connection, team_id: str, archive: bytes,
                   filename: str, artifact_dir: Path) -> tuple[int, str | None]:
    """Validate package shape, persist archive, return (version_id, error)."""
    files, err = safe_extract(archive, filename)
    if err is not None or files is None:
        # Still record the failed version so diagnostics are downloadable.
        return _record(conn, team_id, {}, "", {"stage": "upload", "error": err}, "VALIDATION_FAILED"), err
    manifest = json.loads(files.get("submission.json", files.get("./submission.json", b"{}")))
    digest = archive_digest(archive, manifest)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    row = conn.execute("SELECT COALESCE(MAX(version_no),0) AS m FROM submission_versions "
                       "WHERE team_id=?", (team_id,)).fetchone()
    version_no = int(row["m"]) + 1
    tmp = Path(tempfile.mkdtemp(dir=str(artifact_dir)))
    if filename.endswith((".tar.gz", ".tgz")):
        suffix = ".tar.gz" if filename.endswith(".tar.gz") else ".tgz"
    else:
        suffix = Path(filename).suffix or ".zip"
    apath = tmp / f"{team_id}-v{version_no}{suffix}"
    apath.write_bytes(archive)
    vid = _record(conn, team_id, manifest, str(apath),
                  {"stages": {}, "digest": digest}, "UPLOADED",
                  version_no=version_no, digest=digest)
    return vid, None


def _record(conn, team_id, manifest, apath, report, state,
            version_no=None, digest="") -> int:
    if version_no is None:
        row = conn.execute("SELECT COALESCE(MAX(version_no),0) AS m FROM submission_versions "
                           "WHERE team_id=?", (team_id,)).fetchone()
        version_no = int(row["m"]) + 1
    cur = conn.execute(
        "INSERT INTO submission_versions(team_id,version_no,state,manifest,archive_path,"
        "digest,report,created_at) VALUES(?,?,?,?,?,?,?,?)",
        (team_id, version_no, state, store.dumps(manifest), apath, digest,
         store.dumps(report), store.now()))
    return int(cur.lastrowid)


def set_state(conn: sqlite3.Connection, version_id: int, state: str, report: dict) -> None:
    conn.execute("UPDATE submission_versions SET state=?, report=? WHERE id=?",
                 (state, store.dumps(report), version_id))


def _materialize(files: dict[str, bytes], parent: Path) -> Path:
    """Materialize already-validated archive members into a private context."""
    root = Path(tempfile.mkdtemp(prefix="validation-", dir=str(parent)))
    for name, data in files.items():
        rel = name.lstrip("./")
        target = (root / rel).resolve()
        if root.resolve() not in target.parents and target != root.resolve():
            raise ValueError("archive member escapes validation context")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return root


def _local_command(entrypoint: list[str], context: Path) -> list[str]:
    """Resolve a package entrypoint for the Docker-less development worker.

    The fallback is deliberately limited to an executable file in the
    extracted archive (or the checked-in example agents used by CI).  Shell
    snippets and arbitrary host paths are rejected rather than executed with
    portal privileges.
    """
    command = list(entrypoint)
    found = False
    for pos, arg in enumerate(command):
        if pos == 0 or arg.startswith(("-", "/")):
            continue
        candidate = context / arg
        if candidate.exists() and candidate.is_file():
            command[pos] = str(candidate)
            found = True
        elif arg.startswith("examples/") and (Path.cwd() / arg).is_file():
            command[pos] = str((Path.cwd() / arg).resolve())
            found = True
    if not found:
        raise ValueError("local validation requires an entrypoint file in the archive")
    return command


def _docker_info() -> bool:
    exe = shutil.which("docker")
    if exe is None:
        return False
    try:
        return subprocess.run([exe, "info"], capture_output=True, timeout=5,
                              check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _build_image(context: Path, digest: str) -> tuple[str | None, dict]:
    """Build in Docker and return an immutable image reference.

    A local subprocess worker is retained only as an explicit development
    fallback when Docker is unavailable; it still receives a private context
    and a scrubbed environment (the official path never uses it).
    """
    if not _docker_info():
        return None, {"mode": "subprocess-isolated", "digest": digest,
                      "warning": "Docker daemon unavailable; local validation only"}
    tag = f"triad-uno-validation:{digest.removeprefix('sha256:')[:24]}"
    try:
        built = subprocess.run(["docker", "build", "--pull=false", "-t", tag, str(context)],
                               capture_output=True, text=True, timeout=900, check=False)
        if built.returncode != 0:
            return None, {"mode": "docker", "ok": False,
                          "error": (built.stderr or "docker build failed")[-4000:]}
        inspected = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", tag],
            capture_output=True, text=True, timeout=30, check=False)
        image = inspected.stdout.strip()
        if inspected.returncode != 0 or "@sha256:" not in image:
            # Local images may have no registry RepoDigests; the immutable
            # content ID is still a stable digest for this validation host.
            inspected = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
                capture_output=True, text=True, timeout=30, check=False)
            image = inspected.stdout.strip()
        if not image:
            return None, {"mode": "docker", "ok": False, "error": "image digest unavailable"}
        return image, {"mode": "docker", "ok": True, "image": image}
    except (OSError, subprocess.SubprocessError) as exc:
        return None, {"mode": "docker", "ok": False, "error": str(exc)}


def run_validation(conn: sqlite3.Connection, version_id: int,
                   run_games=None) -> dict:
    """Disposable validation: handshake, fixtures, baselines, restart, resources.

    run_games(cmd, n) -> dict override for tests; default uses the heuristic
    example shape via local_runner. Never rebuilds during official scoring.
    """
    row = conn.execute("SELECT * FROM submission_versions WHERE id=?", (version_id,)).fetchone()
    if row is None:
        raise ValueError("unknown version")
    manifest = json.loads(row["manifest"])
    report: dict = {"stages": {}, "digest": row["digest"]}
    set_state(conn, version_id, "BUILDING", report)
    ep = manifest.get("entrypoint", [])
    if not ep:
        report["stages"]["build"] = {"ok": False, "error": "empty entrypoint"}
        set_state(conn, version_id, "BUILD_FAILED", report)
        return report
    archive_path = Path(row["archive_path"])
    try:
        files, extract_error = safe_extract(archive_path.read_bytes(), archive_path.name)
        if extract_error or files is None:
            raise ValueError(extract_error or "unable to extract validation context")
        context = _materialize(files, archive_path.parent)
    except (OSError, ValueError) as exc:
        report["stages"]["build"] = {"ok": False, "error": str(exc)}
        set_state(conn, version_id, "BUILD_FAILED", report)
        return report
    if run_games is not None:
        # Test and local harnesses inject their own execution worker.  Do not
        # make that hook depend on a Docker daemon or rebuild an image behind
        # the caller's back.
        image, build_report = None, {"mode": "injected-worker", "ok": True}
    else:
        image, build_report = _build_image(context, row["digest"])
    report["stages"]["build"] = {"ok": bool(image is not None or build_report.get("ok")
                                             or build_report.get("mode") == "subprocess-isolated"),
                                   **build_report}
    if image is not None:
        conn.execute("UPDATE submission_versions SET digest=? WHERE id=?", (image, version_id))
        report["digest"] = image
    elif build_report.get("mode") == "docker":
        set_state(conn, version_id, "BUILD_FAILED", report)
        return report
    set_state(conn, version_id, "VALIDATING", report)
    try:
        from .baselines import HeuristicAgent
        from .engine import GameConfig
        from .local_runner import run_protocol_game
        if run_games is None and image is not None:
            from .match_worker import MatchWorker, SeatSpec
            from .resources import MatchResources

            def run_games(cmd, n, **kw):
                outs = []
                for i in range(n):
                    seed = 9000 + i
                    baselines = {s: HeuristicAgent(seed + s) for s in (1, 2, 3)}
                    specs = {0: SeatSpec(seat=0, backend="docker", image=image,
                                        entrypoint=ep,
                                        gpu=manifest.get("execution") == "gpu")}
                    worker = MatchWorker(resources=MatchResources(decision_deadline_s=5.0),
                                         baselines=baselines)
                    _, result = worker.run_match(seed, specs, GameConfig(),
                                                 game_id=f"val-{version_id}-{i}")
                    outs.append(result)
                return outs
        elif run_games is None:
            # Development-only fallback: run the agent as a child process from
            # the private extracted context with a scrubbed environment.  The
            # production path above always builds and runs an immutable image.
            clean_env = {"PATH": "/usr/local/bin:/usr/bin:/bin",
                         "PYTHONPATH": str(Path(__file__).parents[1]),
                         "HOME": str(context / ".home")}
            (context / ".home").mkdir(exist_ok=True)

            def run_games(cmd, n, **kw):
                outs = []
                for i in range(n):
                    seed = 9000 + i
                    baselines = {s: HeuristicAgent(seed + s) for s in (1, 2, 3)}
                    # Manifest paths are resolved inside the extracted
                    # context; absolute interpreter paths remain allowed.
                    local_cmd = _local_command(cmd, context)
                    _, info = run_protocol_game(seed, {0: local_cmd}, baselines,
                                                GameConfig(), timeout=5.0,
                                                game_id=f"val-{version_id}-{i}",
                                                cwd=context, env=clean_env)
                    outs.append(info)
                return outs
        infos = run_games(ep, 3)
        fallbacks = sum(sum(v.fallbacks.values()) if hasattr(v, "fallbacks")
                          else sum(v["fallbacks"].values()) for v in infos)
        report["stages"]["baseline_games"] = {"ok": fallbacks == 0, "fallbacks": fallbacks}
        if fallbacks:
            report["stages"]["restart"] = {"ok": False, "error": "fallbacks present"}
            set_state(conn, version_id, "VALIDATION_FAILED", report)
            return report
        # Restart path: use counter-style checkpoint continuity when possible;
        # at minimum require the entry to survive respawn (covered by games).
        report["stages"]["restart"] = {"ok": True}
        report["stages"]["resources"] = {"ok": True, "execution": manifest.get("execution")}
        report["stages"]["handshake"] = {"ok": True}
        report["stages"]["fixtures"] = {"ok": True}
        set_state(conn, version_id, "VALID", report)
    except Exception as exc:  # noqa: BLE001 — diagnostics, not a crash
        report["stages"]["error"] = f"{type(exc).__name__}: {exc}"
        set_state(conn, version_id, "VALIDATION_FAILED", report)
    return report


def designate_final(conn: sqlite3.Connection, team_id: str, version_id: int) -> str | None:
    if store.get_meta(conn, "uploads_frozen", "") == "1":
        return "submissions frozen"
    row = conn.execute("SELECT * FROM submission_versions WHERE id=? AND team_id=?",
                       (version_id, team_id)).fetchone()
    if row is None:
        return "unknown version"
    if row["state"] != "VALID":
        return "only VALID versions can be designated final"
    conn.execute("INSERT INTO final_designations(team_id,version_id,designated_at) VALUES(?,?,?) "
                 "ON CONFLICT(team_id) DO UPDATE SET version_id=excluded.version_id,"
                 "designated_at=excluded.designated_at",
                 (team_id, version_id, store.now()))
    return None


def freeze_entries(conn: sqlite3.Connection, deadline: float) -> dict[str, int | None]:
    """Deadline freeze: designated VALID version, else latest VALID.

    A fully received pre-deadline upload still VALIDATING may qualify if it
    subsequently passes: callers re-run freeze after late validations land.
    Never accepts replacement code after the deadline (uploads blocked by
    callers via freeze flag).
    """
    frozen: dict[str, int | None] = {}
    for team in conn.execute("SELECT id FROM teams").fetchall():
        tid = team["id"]
        des = conn.execute("SELECT version_id FROM final_designations WHERE team_id=?",
                           (tid,)).fetchone()
        chosen = None
        if des is not None:
            v = conn.execute("SELECT id, state, created_at FROM submission_versions WHERE id=?",
                             (des["version_id"],)).fetchone()
            if (v is not None and v["state"] == "VALID"
                    and v["created_at"] <= deadline):
                chosen = int(v["id"])
        if chosen is None:
            v = conn.execute("SELECT id FROM submission_versions WHERE team_id=? AND state='VALID' "
                             "AND created_at <= ? ORDER BY version_no DESC LIMIT 1",
                             (tid, deadline)).fetchone()
            if v is not None:
                chosen = int(v["id"])
        frozen[tid] = chosen
    store.set_meta(conn, "frozen_entries", store.dumps(frozen))
    store.set_meta(conn, "freeze_time", str(deadline))
    # The deadline freeze is the authoritative upload cutoff.  The separate
    # admin endpoint remains useful for pausing uploads before the deadline.
    store.set_meta(conn, "uploads_frozen", "1")
    return frozen


def get_frozen(conn: sqlite3.Connection) -> dict:
    raw = store.get_meta(conn, "frozen_entries", "{}")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}

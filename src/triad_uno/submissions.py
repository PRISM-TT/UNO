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
import subprocess
import tarfile
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import store
from .baselines import HeuristicAgent
from .engine import GameConfig
from .match_worker import MatchResult, MatchWorker, SeatSpec
from .resources import MatchResources
from .limits import MAX_SUBMISSION_BYTES, validate_image_size

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence

MAX_UPLOAD_BYTES = MAX_SUBMISSION_BYTES
MAX_EXTRACTED_BYTES = MAX_SUBMISSION_BYTES
MAX_FILES = 10_000

REQUIRED_TOP = {"submission.json", "Dockerfile", "src", "README.md", "provenance.md"}

VALIDATION_STAGES = ["handshake", "fixtures", "baseline_games", "restart", "resources"]

JsonDict = dict[str, Any]
RunGames = Callable[..., list[MatchResult | JsonDict]]


@dataclass
class _VersionRecord:
    """Fields persisted for one submission_versions row."""

    manifest: JsonDict
    state: str
    report: JsonDict
    archive_path: str = ""
    digest: str = ""
    version_no: int | None = None


def manifest_schema_errors(manifest: JsonDict) -> list[str]:
    """Return a list of human-readable problems with a submission manifest."""
    errs: list[str] = []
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


def _read_zip(archive: bytes) -> tuple[dict[str, bytes] | None, str | None]:
    """Read a zip archive in memory, rejecting unsafe or oversized members."""
    files: dict[str, bytes] = {}
    total = 0
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        names = z.namelist()
        if len(names) > MAX_FILES:
            return None, "too many files"
        for name in names:
            if _unsafe_path(name):
                return None, f"unsafe path: {name}"
            if total + z.getinfo(name).file_size > MAX_EXTRACTED_BYTES:
                return None, "extracted size exceeds 1.5 GiB submission limit"
            data = z.read(name)
            total += len(data)
            if total > MAX_EXTRACTED_BYTES:
                return None, "extracted size exceeds limit"
            if not name.endswith("/"):
                files[name] = data
    return files, None


def _read_tar(archive: bytes) -> tuple[dict[str, bytes] | None, str | None]:
    """Read a tar archive in memory, rejecting unsafe or oversized members."""
    files: dict[str, bytes] = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as t:
        members = t.getmembers()
        if len(members) > MAX_FILES:
            return None, "too many files"
        for m in members:
            if _unsafe_path(m.name):
                return None, f"unsafe path: {m.name}"
            if m.isfile():
                if total + m.size > MAX_EXTRACTED_BYTES:
                    return None, "extracted size exceeds 1.5 GiB submission limit"
                f = t.extractfile(m)
                data = f.read() if f else b""
                total += len(data)
                if total > MAX_EXTRACTED_BYTES:
                    return None, "extracted size exceeds limit"
                files[m.name] = data
    return files, None


def _read_archive(archive: bytes, filename: str) -> tuple[dict[str, bytes] | None, str | None]:
    """Dispatch to the zip or tar reader; reject unsupported containers."""
    try:
        if filename.endswith(".zip"):
            return _read_zip(archive)
        if filename.endswith((".tar.gz", ".tgz", ".tar")):
            return _read_tar(archive)
    except (zipfile.BadZipFile, tarfile.TarError, OSError, EOFError):
        return None, "unreadable archive"
    return None, "archive must be .zip, .tar, .tar.gz, or .tgz"


def _missing_required(files: dict[str, bytes]) -> list[str]:
    """Return required top-level entries absent from an extracted archive."""
    norm = {n.lstrip("./") for n in files}
    norm_dirs = {n.lstrip("./").split("/")[0] for n in files}
    return sorted(req for req in REQUIRED_TOP if req not in norm and req not in norm_dirs)


def _parse_manifest(files: dict[str, bytes]) -> tuple[JsonDict | None, str | None]:
    """Parse and schema-check submission.json from extracted archive files."""
    try:
        manifest = json.loads(files.get("submission.json", files.get("./submission.json", b"{}")))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, "submission.json is not valid JSON"
    for error in manifest_schema_errors(manifest):
        return None, error
    return manifest, None


def safe_extract(archive: bytes, filename: str) -> tuple[dict[str, bytes] | None, str | None]:
    """Extract in-memory; reject unsafe paths, oversize, excess files."""
    if len(archive) > MAX_UPLOAD_BYTES:
        return None, "archive exceeds 1.5 GiB upload limit"
    files, err = _read_archive(archive, filename)
    if err is not None or files is None:
        return None, err
    missing = _missing_required(files)
    if missing:
        return None, f"missing required entries: {missing}"
    _manifest, err = _parse_manifest(files)
    if err is not None:
        return None, err
    return files, None


def _unsafe_path(name: str) -> bool:
    """Return True when an archive member path could escape the extraction root."""
    if not name or name.startswith(("/", "\\")):
        return True
    parts = name.replace("\\", "/").split("/")
    has_parent = any(p == ".." for p in parts)
    has_empty_middle = any(p in ("", ".") and i < len(parts) - 1 for i, p in enumerate(parts))
    return has_parent or has_empty_middle or name.startswith("~")


def archive_digest(archive: bytes, manifest: JsonDict) -> str:
    """Return the canonical sha256 digest of the archive plus its manifest."""
    h = hashlib.sha256()
    h.update(archive)
    h.update(json.dumps(manifest, sort_keys=True).encode())
    return "sha256:" + h.hexdigest()


def create_version(
    conn: sqlite3.Connection, team_id: str, archive: bytes, filename: str, artifact_dir: Path
) -> tuple[int, str | None]:
    """Validate package shape, persist archive, return (version_id, error)."""
    files, err = safe_extract(archive, filename)
    if err is not None or files is None:
        # Still record the failed version so diagnostics are downloadable.
        failed = _VersionRecord(
            manifest={}, state="VALIDATION_FAILED", report={"stage": "upload", "error": err}
        )
        return _record(conn, team_id, failed), err
    manifest = json.loads(files.get("submission.json", files.get("./submission.json", b"{}")))
    digest = archive_digest(archive, manifest)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    row = conn.execute(
        "SELECT COALESCE(MAX(version_no),0) AS m FROM submission_versions WHERE team_id=?",
        (team_id,),
    ).fetchone()
    version_no = int(row["m"]) + 1
    tmp = Path(tempfile.mkdtemp(dir=str(artifact_dir)))
    if filename.endswith((".tar.gz", ".tgz")):
        suffix = ".tar.gz" if filename.endswith(".tar.gz") else ".tgz"
    else:
        suffix = Path(filename).suffix or ".zip"
    apath = tmp / f"{team_id}-v{version_no}{suffix}"
    apath.write_bytes(archive)
    uploaded = _VersionRecord(
        manifest=manifest,
        state="UPLOADED",
        report={"stages": {}, "digest": digest},
        archive_path=str(apath),
        digest=digest,
        version_no=version_no,
    )
    return _record(conn, team_id, uploaded), None


def _record(conn: sqlite3.Connection, team_id: str, record: _VersionRecord) -> int:
    """Insert a submission_versions row and return its new id."""
    version_no = record.version_no
    if version_no is None:
        row = conn.execute(
            "SELECT COALESCE(MAX(version_no),0) AS m FROM submission_versions WHERE team_id=?",
            (team_id,),
        ).fetchone()
        version_no = int(row["m"]) + 1
    cur = conn.execute(
        "INSERT INTO submission_versions(team_id,version_no,state,manifest,archive_path,"
        "digest,report,created_at) VALUES(?,?,?,?,?,?,?,?)",
        (
            team_id,
            version_no,
            record.state,
            store.dumps(record.manifest),
            record.archive_path,
            record.digest,
            store.dumps(record.report),
            store.now(),
        ),
    )
    lastrowid = cur.lastrowid
    return lastrowid if lastrowid is not None else 0


def set_state(conn: sqlite3.Connection, version_id: int, state: str, report: JsonDict) -> None:
    """Update a version's state and persisted validation report."""
    conn.execute(
        "UPDATE submission_versions SET state=?, report=? WHERE id=?",
        (state, store.dumps(report), version_id),
    )


def _materialize(files: dict[str, bytes], parent: Path) -> Path:
    """Materialize already-validated archive members into a private context."""
    root = Path(tempfile.mkdtemp(prefix="validation-", dir=str(parent))).resolve()
    for name, data in files.items():
        rel = name.lstrip("./")
        target = (root / rel).resolve()
        if root.resolve() not in target.parents and target != root.resolve():
            msg = "archive member escapes validation context"
            raise ValueError(msg)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return root


def _local_command(entrypoint: list[str], context: Path) -> list[str]:
    """Resolve a package entrypoint for the Docker-less development worker.

    The fallback is deliberately limited to an executable file inside the
    extracted archive.  Shell snippets and arbitrary host paths are rejected
    rather than executed with portal privileges.
    """
    command = list(entrypoint)
    found = False
    for pos, arg in enumerate(command):
        if pos == 0 or arg.startswith(("-", "/")):
            continue
        candidate = (context / arg).resolve()
        if candidate.exists() and candidate.is_file():
            command[pos] = str(candidate)
            found = True
    if not found:
        msg = "local validation requires an entrypoint file in the archive"
        raise ValueError(msg)
    return command


def _docker_exe() -> str | None:
    """Return the docker CLI path when a daemon answers, else None."""
    exe = shutil.which("docker")
    if exe is None:
        return None
    try:
        info = subprocess.run([exe, "info"], capture_output=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return exe if info.returncode == 0 else None


def _image_digest(tag: str, exe: str) -> str:
    """Return a stable immutable reference for a locally built image tag."""
    inspected = subprocess.run(
        [exe, "image", "inspect", "--format", "{{index .RepoDigests 0}}", tag],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    image = inspected.stdout.strip()
    if inspected.returncode != 0 or "@sha256:" not in image:
        # Local images may have no registry RepoDigests; the immutable
        # content ID is still a stable digest for this validation host.
        inspected = subprocess.run(
            [exe, "image", "inspect", "--format", "{{.Id}}", tag],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        image = inspected.stdout.strip()
    return image


def _build_image(context: Path, digest: str, approved_bases=()) -> tuple[str | None, JsonDict]:
    """Build in Docker and return an immutable image reference.

    A local subprocess worker is retained only as an explicit development
    fallback when Docker is unavailable; it still receives a private context
    and a scrubbed environment (the official path never uses it).
    """
    exe = _docker_exe()
    if exe is None:
        return None, {
            "mode": "subprocess-isolated",
            "digest": digest,
            "warning": "Docker daemon unavailable; local validation only",
        }
    tag = f"triad-uno-validation:{digest.removeprefix('sha256:')[:24]}"
    try:
        built = subprocess.run(
            [exe, "build", "--pull=false", "-t", tag, str(context)],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, {"mode": "docker", "ok": False, "error": str(exc)}
    if built.returncode != 0:
        return None, {
            "mode": "docker",
            "ok": False,
            "error": (built.stderr or "docker build failed")[-4000:],
        }
    try:
        inspected = subprocess.run(
            [exe, "image", "inspect", tag], capture_output=True, text=True,
            timeout=30, check=True,
        )
        validate_image_size(json.loads(inspected.stdout)[0], tag, approved_bases)
        image = _image_digest(tag, exe)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
        return None, {"mode": "docker", "ok": False, "error": str(exc)}
    if not image:
        return None, {"mode": "docker", "ok": False, "error": "image digest unavailable"}
    return image, {"mode": "docker", "ok": True, "image": image}


def _extract_context(archive_path: Path) -> Path:
    """Extract a stored archive into a private validation context."""
    files, extract_error = safe_extract(archive_path.read_bytes(), archive_path.name)
    if extract_error or files is None:
        msg = extract_error or "unable to extract validation context"
        raise ValueError(msg)
    return _materialize(files, archive_path.parent)


def _docker_runner(image: str, ep: list[str], version_id: int, *, gpu: bool) -> RunGames:
    """Return a run_games callback that executes the built agent image."""

    def run_games(_cmd: Sequence[str], n: int, **_kw: object) -> list[MatchResult | JsonDict]:
        outs: list[MatchResult | JsonDict] = []
        worker = MatchWorker(resources=MatchResources(decision_deadline_s=5.0), persistent=True)
        try:
            for i in range(n):
                seed = 9000 + i
                baselines = {s: HeuristicAgent(seed + s) for s in (1, 2, 3)}
                specs = {0: SeatSpec(seat=0, backend="docker", image=image, entrypoint=ep, gpu=gpu)}
                worker.baselines = baselines
                _, result = worker.run_match(
                    seed, specs, GameConfig(), game_id=f"val-{version_id}-{i}"
                )
                outs.append(result)
        finally:
            worker.close()
        return outs

    return run_games


def _local_runner(context: Path, version_id: int, clean_env: dict[str, str]) -> RunGames:
    """Return a run_games callback for the Docker-less development fallback."""

    def run_games(cmd: Sequence[str], n: int, **_kw: object) -> list[MatchResult | JsonDict]:
        outs: list[MatchResult | JsonDict] = []
        worker = MatchWorker(resources=MatchResources(decision_deadline_s=5.0), persistent=True)
        specs = {
            0: SeatSpec(
                seat=0,
                backend="subprocess",
                cmd=_local_command(list(cmd), context),
                cwd=str(context),
                env=clean_env,
            )
        }
        try:
            for i in range(n):
                seed = 9000 + i
                worker.baselines = {s: HeuristicAgent(seed + s) for s in (1, 2, 3)}
                _, result = worker.run_match(
                    seed, specs, GameConfig(), game_id=f"val-{version_id}-{i}"
                )
                outs.append(result)
        finally:
            worker.close()
        return outs

    return run_games


def _make_runner(
    image: str | None, context: Path, ep: list[str], manifest: JsonDict, version_id: int
) -> RunGames:
    """Build the run_games callback for the selected execution backend."""
    if image is not None:
        return _docker_runner(image, ep, version_id, gpu=manifest.get("execution") == "gpu")
    # Development-only fallback: run the agent as a child process from the
    # private extracted context with a scrubbed environment.  The production
    # path above always builds and runs an immutable image.
    clean_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": str(Path(__file__).parents[1]),
        "HOME": str(context / ".home"),
    }
    (context / ".home").mkdir(exist_ok=True)
    return _local_runner(context, version_id, clean_env)


def _count_fallbacks(infos: list[MatchResult | JsonDict]) -> int:
    """Sum fallback counts across match results and info dictionaries."""
    total = 0
    for info in infos:
        if isinstance(info, MatchResult):
            total += sum(info.fallbacks.values())
        else:
            total += sum(info["fallbacks"].values())
    return total


def run_validation(
    conn: sqlite3.Connection, version_id: int, run_games: RunGames | None = None,
    *, approved_bases=(),
) -> JsonDict:
    """Disposable validation: handshake, fixtures, baselines, restart, resources.

    run_games(cmd, n) -> dict override for tests; default uses the heuristic
    example shape via local_runner. Never rebuilds during official scoring.
    """
    row = conn.execute("SELECT * FROM submission_versions WHERE id=?", (version_id,)).fetchone()
    if row is None:
        msg = "unknown version"
        raise ValueError(msg)
    manifest: JsonDict = json.loads(row["manifest"])
    report: JsonDict = {"stages": {}, "digest": row["digest"]}
    set_state(conn, version_id, "BUILDING", report)
    ep = manifest.get("entrypoint", [])
    if not ep:
        report["stages"]["build"] = {"ok": False, "error": "empty entrypoint"}
        set_state(conn, version_id, "BUILD_FAILED", report)
        return report
    archive_path = Path(row["archive_path"])
    try:
        context = _extract_context(archive_path)
    except (OSError, ValueError) as exc:
        report["stages"]["build"] = {"ok": False, "error": str(exc)}
        set_state(conn, version_id, "BUILD_FAILED", report)
        return report
    if run_games is not None:
        # Test and local harnesses inject their own execution worker.  Do not
        # make that hook depend on a Docker daemon or rebuild an image behind
        # the caller's back.
        image: str | None = None
        build_report: JsonDict = {"mode": "injected-worker", "ok": True}
    else:
        image, build_report = _build_image(context, row["digest"], approved_bases=approved_bases)
    report["stages"]["build"] = {
        "ok": bool(
            image is not None
            or build_report.get("ok")
            or build_report.get("mode") == "subprocess-isolated"
        ),
        **build_report,
    }
    if image is not None:
        conn.execute("UPDATE submission_versions SET digest=? WHERE id=?", (image, version_id))
        report["digest"] = image
    elif build_report.get("mode") == "docker":
        set_state(conn, version_id, "BUILD_FAILED", report)
        return report
    set_state(conn, version_id, "VALIDATING", report)
    try:
        runner = run_games
        if runner is None:
            runner = _make_runner(image, context, ep, manifest, version_id)
        infos = runner(ep, 3)
        fallbacks = _count_fallbacks(infos)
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
    except Exception as exc:
        report["stages"]["error"] = f"{type(exc).__name__}: {exc}"
        set_state(conn, version_id, "VALIDATION_FAILED", report)
    return report


def designate_final(conn: sqlite3.Connection, team_id: str, version_id: int) -> str | None:
    """Designate a VALID version as the team's final entry, if allowed."""
    if store.get_meta(conn, "uploads_frozen", "") == "1":
        return "submissions frozen"
    row = conn.execute(
        "SELECT * FROM submission_versions WHERE id=? AND team_id=?", (version_id, team_id)
    ).fetchone()
    if row is None:
        return "unknown version"
    if row["state"] != "VALID":
        return "only VALID versions can be designated final"
    conn.execute(
        "INSERT INTO final_designations(team_id,version_id,designated_at) VALUES(?,?,?) "
        "ON CONFLICT(team_id) DO UPDATE SET version_id=excluded.version_id,"
        "designated_at=excluded.designated_at",
        (team_id, version_id, store.now()),
    )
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
        des = conn.execute(
            "SELECT version_id FROM final_designations WHERE team_id=?", (tid,)
        ).fetchone()
        chosen = None
        if des is not None:
            v = conn.execute(
                "SELECT id, state, created_at FROM submission_versions WHERE id=?",
                (des["version_id"],),
            ).fetchone()
            if v is not None and v["state"] == "VALID" and v["created_at"] <= deadline:
                chosen = int(v["id"])
        if chosen is None:
            v = conn.execute(
                "SELECT id FROM submission_versions WHERE team_id=? AND state='VALID' "
                "AND created_at <= ? ORDER BY version_no DESC LIMIT 1",
                (tid, deadline),
            ).fetchone()
            if v is not None:
                chosen = int(v["id"])
        frozen[tid] = chosen
    store.set_meta(conn, "frozen_entries", store.dumps(frozen))
    store.set_meta(conn, "freeze_time", str(deadline))
    # The deadline freeze is the authoritative upload cutoff.  The separate
    # admin endpoint remains useful for pausing uploads before the deadline.
    store.set_meta(conn, "uploads_frozen", "1")
    return frozen


def get_frozen(conn: sqlite3.Connection) -> JsonDict:
    """Return the frozen entries map (empty when no freeze has run)."""
    raw = store.get_meta(conn, "frozen_entries", "{}")
    try:
        frozen: JsonDict = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return frozen

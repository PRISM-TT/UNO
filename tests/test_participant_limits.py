"""Boundary checks for fixed participant resource and artifact limits."""
import json
import subprocess
from unittest.mock import patch
import pytest
from triad_uno.event_resources import ResourceLimits
from triad_uno.limits import MAX_RAM_BYTES, MAX_GPU_BYTES, MAX_SUBMISSION_BYTES, validate_image_size
from triad_uno.event_submissions import inspect_image
from triad_uno import submissions
import io
import zipfile

IMAGE = "example/agent@sha256:" + "a" * 64


def test_resource_caps_allow_boundary_and_reject_one_byte_over():
    assert ResourceLimits().ram_bytes == MAX_RAM_BYTES
    ResourceLimits(ram_bytes=MAX_RAM_BYTES, gpu_bytes=MAX_GPU_BYTES)
    for field, limit in [("ram_bytes", MAX_RAM_BYTES), ("gpu_bytes", MAX_GPU_BYTES)]:
        with pytest.raises(ValueError, match="1 GiB"):
            ResourceLimits(**{field: limit + 1})


def test_image_size_boundary_and_missing_size():
    validate_image_size({"Size": MAX_SUBMISSION_BYTES})
    for size in [MAX_SUBMISSION_BYTES + 1, -1, None, True]:
        with pytest.raises(ValueError):
            validate_image_size({"Size": size})


def test_admission_rejects_large_image_before_agent_launch():
    data = {"Size": MAX_SUBMISSION_BYTES + 1}
    with patch("triad_uno.event_submissions.subprocess.run", return_value=subprocess.CompletedProcess([], 0, json.dumps([data]))):
        with pytest.raises(ValueError, match="1.5 GiB"):
            inspect_image(IMAGE)


def test_compressed_archive_cannot_bypass_expanded_limit(monkeypatch):
    monkeypatch.setattr(submissions, "MAX_EXTRACTED_BYTES", 100)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as stream:
        stream.writestr("model.bin", b"a" * 101)
    files, error = submissions.safe_extract(archive.getvalue(), "submission.zip")
    assert files is None and "extracted size" in error


def test_upload_limit_rejects_before_reading_archive(monkeypatch):
    monkeypatch.setattr(submissions, "MAX_UPLOAD_BYTES", 100)
    files, error = submissions.safe_extract(b"a" * 101, "submission.zip")
    assert files is None and "upload limit" in error


def test_built_image_size_checked_before_validation(tmp_path):
    oversized = json.dumps([{"Size": MAX_SUBMISSION_BYTES + 1}])
    responses = [subprocess.CompletedProcess([], 0, ""), subprocess.CompletedProcess([], 0, oversized)]
    with patch.object(submissions, "_docker_exe", return_value="docker"), patch.object(submissions.subprocess, "run", side_effect=responses), patch.object(submissions, "_image_digest") as digest:
        image, report = submissions._build_image(tmp_path, "sha256:" + "a" * 64)
    assert image is None and not report["ok"] and "1.5 GiB" in report["error"]
    digest.assert_not_called()

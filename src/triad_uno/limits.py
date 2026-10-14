"""Fixed participant limits for the TechTatva 2026 card tracks."""

MAX_RAM_BYTES = 1024**3
MAX_GPU_BYTES = 1024**3
MAX_SUBMISSION_BYTES = 3 * 1024**3 // 2


def validate_image_size(data, image=None, approved_bases=()):
    """Exempt approved dependency bases; retain strict legacy checks otherwise."""
    size = data.get("Size")
    if type(size) is not int or size < 0:
        raise ValueError("image inspect must report a nonnegative Size in bytes")
    if approved_bases:
        from .image_size import measure_submission_image

        if image is None:
            raise ValueError("approved-base admission requires an actual image")
        report = measure_submission_image(
            image, approved_bases, data=data, limit_bytes=MAX_SUBMISSION_BYTES
        )
        if not report["ok"]:
            raise ValueError("participant layers exceed 1.5 GiB code/assets limit")
        return report
    if image is not None and size <= MAX_SUBMISSION_BYTES:
        size = uncompressed_image_size(image)
    if size > MAX_SUBMISSION_BYTES:
        raise ValueError("image exceeds 1.5 GiB complete-submission limit")


def uncompressed_image_size(image: str) -> int:
    """Count exported uncompressed layer tar bytes; stop once the cap is exceeded."""
    import gzip
    import json
    import subprocess
    import tarfile

    proc = subprocess.Popen(["docker", "image", "save", image], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    sizes = {}
    manifest = None
    total = 0
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                source = archive.extractfile(member)
                if member.name == "manifest.json":
                    if member.size > 1024**2:
                        raise ValueError("image manifest is too large")
                    manifest = json.loads(source.read())
                    continue
                prefix = source.peek(512)
                if prefix.startswith(b"\x1f\x8b"):
                    size = 0
                    with gzip.GzipFile(fileobj=source) as layer:
                        while chunk := layer.read(min(1024**2, MAX_SUBMISSION_BYTES - total + 1)):
                            size += len(chunk)
                            total += len(chunk)
                            if total > MAX_SUBMISSION_BYTES:
                                return total
                    sizes[member.name] = size
                elif member.name.endswith("/layer.tar") or prefix[257:262] == b"ustar":
                    sizes[member.name] = member.size
                    total += member.size
                    if total > MAX_SUBMISSION_BYTES:
                        return total
        if proc.wait(timeout=120) != 0:
            raise ValueError("Docker image export failed")
        if not isinstance(manifest, list) or len(manifest) != 1:
            raise ValueError("build a single-platform linux/amd64 image before checking")
        layers = manifest[0].get("Layers", [])
        if not isinstance(layers, list) or not layers or any(path not in sizes for path in layers):
            raise ValueError("image layers are missing or use unsupported compression")
        return sum(sizes[path] for path in set(layers))
    except (tarfile.TarError, EOFError) as exc:
        raise ValueError("unable to read Docker image export; check the image and daemon") from exc
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)

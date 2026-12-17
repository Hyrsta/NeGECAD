"""Run provenance: file hashes, the git state and the manifest of a training run."""

import glob
import hashlib
import json
import logging
import os
import subprocess

from negecad.utils.io import write_json_atomic

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Manifest fields that may differ between two launches of the same run.
_VOLATILE_FIELDS = {"timestamp_utc", "host", "command"}
# Manifest fields that describe the code. A change here is reported but does not stop a resume.
_CODE_FIELDS = {"git_head", "code_diff_sha256", "source_sha256"}


def sha256_file(path: str) -> str | None:
    """SHA-256 hex digest of a file, or None if it cannot be read."""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def source_hashes(root: str = REPO_ROOT) -> dict[str, str | None]:
    """``{relative_path: sha256}`` of the Python files of the package and the scripts."""
    paths = glob.glob(os.path.join(root, "negecad", "**", "*.py"), recursive=True)
    paths += glob.glob(os.path.join(root, "scripts", "*.py"))
    return {os.path.relpath(p, root): sha256_file(p) for p in sorted(paths)}


def git_state(root: str = REPO_ROOT) -> tuple[str | None, str | None]:
    """``(head, diff_sha256)`` of the checkout. The diff hash is ``"clean"`` for a clean tree."""
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        )
        diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=root, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head.decode().strip(), hashlib.sha256(diff).hexdigest() if diff.strip() else "clean"


def write_run_manifest(log_dir: str, manifest: dict) -> None:
    """Write ``run_manifest.json`` to ``log_dir``, or check it against the one already there.

    A resume into the same directory must describe the same experiment: any difference outside
    the volatile and the code fields is an error. Only the process of rank 0 writes.
    """
    if int(os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or 0) != 0:
        return
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, "run_manifest.json")
    if not os.path.exists(path):
        write_json_atomic(path, manifest, sort_keys=False)
        return

    with open(path) as f:
        previous = json.load(f)
    fields = (set(previous) | set(manifest)) - _VOLATILE_FIELDS
    changed = sorted(k for k in fields if previous.get(k) != manifest.get(k))
    experiment_changed = [k for k in changed if k not in _CODE_FIELDS]
    if experiment_changed:
        raise RuntimeError(
            f"{path} belongs to another experiment (fields {experiment_changed} differ); "
            f"use a new --log-path"
        )
    if changed:
        logger.warning("the code changed since this run started (%s)", changed)

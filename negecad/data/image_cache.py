"""The prerendered image cache and its manifest.

The cache holds one PNG view grid per mesh, named ``<key>.png``. Its ``cache_manifest.json``
records the render settings, and a dataset refuses a cache that was rendered with other
settings. After a prerender, :func:`finalize_manifest` adds the coverage of the cache.
"""

import hashlib
import json
import os
from collections.abc import Iterable

from negecad.data.rendering import supersample_size
from negecad.utils.io import utc_timestamp, write_json_atomic

MANIFEST_NAME = "cache_manifest.json"
RENDER_BACKEND = "pytorch3d"
RENDER_PROTOCOL = "fronts4_border3_white_uphalfflip"


def manifest_spec(img_size: int, num_imgs: int) -> dict:
    """The manifest fields that determine the cached pixels."""
    return {
        "cache_format": 1,
        "render_backend": RENDER_BACKEND,
        "img_size": int(img_size),
        "num_imgs": int(num_imgs),
        "supersample_size": supersample_size(int(img_size)),
        "protocol": RENDER_PROTOCOL,
    }


def _png_names(cache_dir: str) -> list[str]:
    return sorted(name for name in os.listdir(cache_dir) if name.endswith(".png"))


def verify_manifest(cache_dir: str, img_size: int, num_imgs: int) -> None:
    """Raise if the cache has no manifest or was rendered with other settings."""
    path = os.path.join(cache_dir, MANIFEST_NAME)
    if not os.path.exists(path):
        raise RuntimeError(
            f"image cache {cache_dir!r} has no {MANIFEST_NAME}; render it with "
            f"scripts/prerender_images.py"
        )
    with open(path) as f:
        found = json.load(f)
    expected = manifest_spec(img_size, num_imgs)
    found = {key: found.get(key) for key in expected}
    if found != expected:
        raise RuntimeError(
            f"image cache {cache_dir!r} was rendered with other settings.\n"
            f"  expected: {expected}\n  found:    {found}"
        )


def ensure_manifest(
    cache_dir: str, img_size: int, num_imgs: int, adopt_existing: bool = False
) -> None:
    """Write the manifest of a new cache, or check the manifest of an existing one.

    A directory that holds PNG files but no manifest is refused, because its render settings
    are unknown. Pass ``adopt_existing=True`` only after you have checked those images.
    """
    os.makedirs(cache_dir, exist_ok=True)
    if os.path.exists(os.path.join(cache_dir, MANIFEST_NAME)):
        verify_manifest(cache_dir, img_size, num_imgs)
        return
    if _png_names(cache_dir) and not adopt_existing:
        raise RuntimeError(
            f"{cache_dir!r} holds PNG files but no {MANIFEST_NAME}; render into an empty "
            f"directory, or pass --adopt-existing-cache"
        )
    # Several prerender shards can write the same manifest at the same time.
    write_json_atomic(os.path.join(cache_dir, MANIFEST_NAME), manifest_spec(img_size, num_imgs))


def finalize_manifest(cache_dir: str, split: str, expected_names: Iterable[str]) -> dict:
    """Add the coverage of a finished cache to its manifest and return that record.

    Args:
        cache_dir: The cache directory. Its manifest must exist.
        split: Name of the split that the cache covers.
        expected_names: The PNG file names that the split needs.
    """
    path = os.path.join(cache_dir, MANIFEST_NAME)
    if not os.path.exists(path):
        raise RuntimeError(f"{cache_dir!r} has no {MANIFEST_NAME}; run the prerender first")
    with open(path) as f:
        manifest = json.load(f)
    names = _png_names(cache_dir)
    present, expected = set(names), set(expected_names)
    coverage = {
        "split": split,
        "num_files": len(names),
        "file_list_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        "expected_count": len(expected),
        "missing_count": len(expected - present),
        "extra_count": len(present - expected),
        "complete": expected <= present,
        "completion_timestamp_utc": utc_timestamp(),
    }
    manifest.update(coverage)
    write_json_atomic(path, manifest)
    return coverage


def missing_images(cache_dir: str, keys: Iterable[str]) -> list[str]:
    """The keys in ``keys`` that have no ``<key>.png`` in the cache."""
    present = set(_png_names(cache_dir))
    return [key for key in keys if f"{key}.png" not in present]

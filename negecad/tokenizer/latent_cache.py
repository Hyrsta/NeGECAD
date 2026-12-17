"""A sharded memmap cache of precomputed mesh latents.

The frozen encoder runs once per mesh, and its float16 latents are stored in shard files, so a
cache of about one million meshes takes about 500 files::

    <cache>/shard_00000.dat      float16 memmap of shape (rows, num_latents, dim)
    <cache>/shard_00001.dat      ...
    <cache>/index.json           {"keys": {key: [shard, row]}, "shard_size", "num_latents", "dim"}
    <cache>/cache_manifest.json  written once the cache is complete

Mesh ``i`` is sampled with the seed ``seed_base + i``, so a rebuild gives the same latents.
"""

import json
import os
import random
from collections.abc import Iterable

import numpy as np
import torch
import trimesh

from negecad.tokenizer.encoder import VecSetEncoder
from negecad.tokenizer.sampling import NUM_SURFACE_SAMPLES, sample_surface_with_features
from negecad.utils.io import utc_timestamp, write_json_atomic

INDEX_NAME = "index.json"
MANIFEST_NAME = "cache_manifest.json"


def shard_name(shard: int) -> str:
    return f"shard_{shard:05d}.dat"


def encode_mesh(mesh: trimesh.Trimesh, encoder: VecSetEncoder, seed: int) -> np.ndarray:
    """Sample ``mesh`` with ``seed`` and return its ``(num_latents, dim)`` float16 latents."""
    seed = int(seed) & 0xFFFFFFFF
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    points, features = sample_surface_with_features(
        mesh, NUM_SURFACE_SAMPLES, normalize=True, in_feat=encoder.in_feat
    )
    device = next(encoder.parameters()).device
    points = torch.from_numpy(points).unsqueeze(0).float().to(device)
    features = torch.from_numpy(features).unsqueeze(0).float().to(device)
    with torch.no_grad():
        latents = encoder(points, features)
    return latents.squeeze(0).to(torch.float16).cpu().numpy()


def _write_shard(buffer: np.ndarray, cache_dir: str, shard: int, rows: int) -> None:
    num_latents, dim = buffer.shape[1:]
    path = os.path.join(cache_dir, shard_name(shard))
    memmap = np.memmap(path, dtype=np.float16, mode="w+", shape=(rows, num_latents, dim))
    memmap[:] = buffer[:rows]
    memmap.flush()
    del memmap


def build_latent_cache(
    items: Iterable[tuple[str, trimesh.Trimesh]],
    cache_dir: str,
    encoder: VecSetEncoder,
    shard_size: int = 2000,
    seed_base: int = 0,
    expected_keys: Iterable[str] | None = None,
) -> None:
    """Encode ``(key, mesh)`` pairs with the frozen ``encoder`` and write the cache.

    If ``expected_keys`` is given, the manifest records which of them are missing or extra.
    """
    os.makedirs(cache_dir, exist_ok=True)
    encoder.eval()
    num_latents, dim = (int(n) for n in encoder.latents.shape)

    index = {}
    shard, rows = 0, 0
    buffer = None
    for i, (key, mesh) in enumerate(items):
        if rows == 0:
            buffer = np.zeros((shard_size, num_latents, dim), dtype=np.float16)
        buffer[rows] = encode_mesh(mesh, encoder, seed_base + i)
        index[key] = [shard, rows]
        rows += 1
        if rows == shard_size:
            _write_shard(buffer, cache_dir, shard, rows)
            shard, rows = shard + 1, 0
    if rows > 0:
        _write_shard(buffer, cache_dir, shard, rows)

    write_json_atomic(
        os.path.join(cache_dir, INDEX_NAME),
        {"keys": index, "shard_size": shard_size, "num_latents": num_latents, "dim": dim},
    )

    manifest = {
        "cache_format": 1,
        "cache_type": "mesh_latent",
        "num_latents": num_latents,
        "dim": dim,
        "dtype": "float16",
        "num_keys": len(index),
        "completion_timestamp_utc": utc_timestamp(),
    }
    if expected_keys is not None:
        expected, present = set(expected_keys), set(index)
        manifest.update(
            expected_count=len(expected),
            missing_count=len(expected - present),
            extra_count=len(present - expected),
            complete=expected == present,
        )
    write_json_atomic(os.path.join(cache_dir, MANIFEST_NAME), manifest)


def read_index(cache_dir: str) -> dict:
    """Load ``index.json`` of a latent cache."""
    path = os.path.join(cache_dir, INDEX_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"latent cache index not found: {path}")
    with open(path) as f:
        return json.load(f)


def index_shape(index: dict) -> tuple[int, int, np.dtype]:
    """``(num_latents, dim, dtype)`` of a cache index.

    Caches from older builders name the token count ``"latents"``. Both names are accepted.
    """
    num_latents = index.get("num_latents", index.get("latents"))
    if num_latents is None or "dim" not in index:
        raise KeyError("latent cache index needs 'num_latents' (or 'latents') and 'dim'")
    return int(num_latents), int(index["dim"]), np.dtype(index.get("dtype", "float16"))


def _shard_rows(cache_dir: str, shard: int, num_latents: int, dim: int, dtype: np.dtype) -> int:
    size = os.path.getsize(os.path.join(cache_dir, shard_name(shard)))
    return size // (num_latents * dim * dtype.itemsize)


def read_latent(cache_dir: str, index: dict, key: str) -> np.ndarray:
    """Read the ``(num_latents, dim)`` latents of ``key`` as a writable array."""
    num_latents, dim, dtype = index_shape(index)
    if key not in index["keys"]:
        raise KeyError(f"key {key!r} is not in the latent cache {cache_dir!r}")
    shard, row = index["keys"][key]
    path = os.path.join(cache_dir, shard_name(shard))
    if not os.path.exists(path):
        raise RuntimeError(
            f"shard file {path!r} for key {key!r} does not exist; the cache build is not complete"
        )
    rows = _shard_rows(cache_dir, shard, num_latents, dim, dtype)
    memmap = np.memmap(path, dtype=dtype, mode="r", shape=(rows, num_latents, dim))
    return np.array(memmap[row])


def load_latent(cache_dir: str, key: str) -> np.ndarray:
    """Read the latents of one ``key``. Use :func:`read_latent` to read many keys."""
    return read_latent(cache_dir, read_index(cache_dir), key)


def find_missing(cache_dir: str, index: dict, keys: Iterable[str]) -> tuple[list[str], list[str]]:
    """``(missing_keys, missing_shard_files)`` among the ``keys`` that a run will read.

    A key can be in the index while its shard file is not written yet, so both are checked.
    """
    missing_keys, needed_shards = [], set()
    for key in keys:
        ref = index["keys"].get(key)
        if ref is None:
            missing_keys.append(key)
        else:
            needed_shards.add(int(ref[0]))
    present = set(os.listdir(cache_dir))
    missing_shards = [shard_name(s) for s in sorted(needed_shards) if shard_name(s) not in present]
    return missing_keys, missing_shards


def verify_latent_cache(
    cache_dir: str, expected_keys: int | None = None, check_rows: bool = True
) -> tuple[bool, dict]:
    """Check that a latent cache is complete.

    The cache is complete when every shard file that the index refers to exists, every key
    points to a row inside its shard file (if ``check_rows``) and the index holds
    ``expected_keys`` keys (if given).

    Returns:
        ``(ok, report)``, where ``report["failures"]`` lists every problem found.
    """
    report = {"cache_dir": cache_dir, "failures": []}
    failures = report["failures"]
    index = read_index(cache_dir)
    num_latents, dim, dtype = index_shape(index)
    keys = index["keys"]
    report.update(
        num_keys=len(keys),
        num_latents=num_latents,
        dim=dim,
        dtype=dtype.name,
        shard_size=index.get("shard_size"),
    )

    if expected_keys is not None and len(keys) != expected_keys:
        failures.append(f"index has {len(keys)} keys, expected {expected_keys}")

    referenced = {int(ref[0]) for ref in keys.values()}
    present = {
        name
        for name in os.listdir(cache_dir)
        if name.startswith("shard_") and name.endswith(".dat")
    }
    missing = sorted(s for s in referenced if shard_name(s) not in present)
    report.update(referenced_shards=len(referenced), num_shards=len(present))
    if missing:
        names = [shard_name(s) for s in missing]
        failures.append(f"{len(missing)} referenced shard file(s) missing, e.g. {names[:10]}")

    if check_rows and not missing:
        rows = {s: _shard_rows(cache_dir, s, num_latents, dim, dtype) for s in referenced}
        bad = [(key, s, r) for key, (s, r) in keys.items() if not 0 <= int(r) < rows[int(s)]]
        if bad:
            failures.append(f"{len(bad)} key(s) point outside their shard file, e.g. {bad[:5]}")

    report["complete"] = not failures
    return not failures, report


def finalize_latent_cache(
    cache_dir: str, expected_keys: int | None = None, check_rows: bool = True
) -> tuple[bool, dict]:
    """Verify the cache and, only if it is complete, write its ``cache_manifest.json``."""
    ok, report = verify_latent_cache(cache_dir, expected_keys, check_rows)
    if ok:
        fields = (
            "num_keys",
            "num_latents",
            "dim",
            "dtype",
            "num_shards",
            "referenced_shards",
            "shard_size",
        )
        manifest = {field: report[field] for field in fields}
        manifest.update(complete=True, completion_timestamp_utc=utc_timestamp())
        write_json_atomic(os.path.join(cache_dir, MANIFEST_NAME), manifest)
    return ok, report

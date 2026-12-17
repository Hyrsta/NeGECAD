"""Select the valid solids of a mesh corpus and split them into train and held-out lists.

Occupancy labels need a well-defined interior. A mesh is valid when it is watertight, trimesh
reports it as a volume, all its vertex coordinates are finite, its surface area is positive and
its bounding box is larger than 1e-8 on all three axes. A mesh that does not load is not valid.
"""

import glob
import hashlib
import logging
import multiprocessing
import os
import random

import numpy as np
import trimesh

logger = logging.getLogger(__name__)

MIN_EXTENT = 1e-8


def is_valid_solid(path: str) -> tuple[str, bool]:
    """``(path, valid)`` for the mesh file at ``path``."""
    try:
        mesh = trimesh.load(path, force="mesh")
        valid = (
            mesh.is_watertight
            and mesh.is_volume
            and np.isfinite(mesh.vertices).all()
            and mesh.area > 0
            and (mesh.bounding_box.extents > MIN_EXTENT).all()
        )
        return path, bool(valid)
    except Exception:
        return path, False


def _write_path_list(out_path: str, paths: list[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        f.writelines(os.path.abspath(p) + "\n" for p in paths)


def split_valid_meshes(
    data_glob: str,
    out_train: str,
    out_heldout: str,
    num_heldout: int = 512,
    num_workers: int = 16,
    seed: int = 42,
) -> dict:
    """Filter the meshes that match ``data_glob`` and write the train and held-out path lists.

    The valid paths are shuffled with ``seed``. The first ``num_heldout`` of them are held out
    and the rest are for training. Each list holds one absolute path per line, sorted.

    Returns:
        The counts of the split and the SHA-256 of the held-out list.
    """
    paths = sorted(glob.glob(data_glob))
    if not paths:
        logger.warning("%r matches no files", data_glob)

    with multiprocessing.get_context("spawn").Pool(num_workers) as pool:
        results = pool.map(is_valid_solid, paths)
    valid = [path for path, ok in results if ok]

    shuffled = list(valid)
    random.Random(seed).shuffle(shuffled)
    if num_heldout >= len(valid):
        heldout, train = sorted(shuffled), []
    else:
        heldout, train = sorted(shuffled[:num_heldout]), sorted(shuffled[num_heldout:])
    _write_path_list(out_train, train)
    _write_path_list(out_heldout, heldout)

    heldout_abs = sorted(os.path.abspath(p) for p in heldout)
    return {
        "total": len(paths),
        "valid": len(valid),
        "dropped": len(paths) - len(valid),
        "train": len(train),
        "heldout": len(heldout),
        "heldout_sha256": hashlib.sha256("\n".join(heldout_abs).encode()).hexdigest(),
        "seed": seed,
    }

# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""Score one generated program: execute it, then compute its CD and IoU."""

import logging
import os
import zlib

import trimesh

from negecad.evaluation.execution import program_to_mesh_with_timeout
from negecad.evaluation.metrics import chamfer_distance, normalize_prediction, volumetric_iou

logger = logging.getLogger(__name__)


def split_prediction_name(py_name: str) -> tuple[str, str]:
    """``"name+3.py"`` -> ``("name", "3")``."""
    stem = py_name[: py_name.rfind("+")]
    return stem, py_name[len(stem) + 1 : -3]


def score_program(
    py_name: str,
    pred_py_dir: str,
    pred_mesh_dir: str,
    gt_mesh_dir: str,
    n_points: int,
    timeout: float = 3,
    seed: int | None = None,
) -> dict:
    """Execute one generated program and score it against its ground-truth mesh.

    With ``seed`` set (deterministic scoring), a program that does not finish is run once more
    with twice the timeout, the CD samples are seeded per program, and a failed IoU is tried
    once more.

    Returns:
        ``{"file_name", "id", "cd", "iou"}``, where ``cd`` and ``iou`` are None on failure.
    """
    file_name, candidate = split_prediction_name(py_name)
    py_path = os.path.join(pred_py_dir, py_name)
    mesh_path = os.path.join(pred_mesh_dir, py_name[:-3] + ".stl")
    program_to_mesh_with_timeout(py_path, mesh_path, timeout=timeout)
    if seed is not None and not os.path.exists(mesh_path):
        program_to_mesh_with_timeout(py_path, mesh_path, timeout=timeout * 2)

    cd, iou = None, None
    if os.path.exists(mesh_path):
        try:
            pred_mesh = normalize_prediction(trimesh.load_mesh(mesh_path))
            gt_mesh = trimesh.load_mesh(os.path.join(gt_mesh_dir, file_name + ".stl"))
            if seed is None:
                item_seed = None
            else:
                item_seed = (seed + zlib.crc32(py_name.encode())) % (2**31 - 1)
            cd = chamfer_distance(gt_mesh, pred_mesh, n_points, seed=item_seed)
            retries = 1 if seed is not None else 0
            iou = volumetric_iou(gt_mesh, pred_mesh, context=py_name, retries=retries)
        except Exception as error:
            logger.warning("scoring failed for %s: %s: %s", py_name, type(error).__name__, error)
    return {"file_name": file_name, "id": candidate, "cd": cd, "iou": iou}

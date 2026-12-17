# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""Volumetric IoU, Chamfer distance and invalidity ratio of generated programs.

Predictions are named ``<mesh name>+<candidate index>.py``. For each test mesh, the reported
IoU is the largest IoU of its candidates and the reported CD is the smallest CD, as in cadrille.
With greedy decoding there is one candidate per mesh.

* IoU: mean over the meshes with at least one valid IoU.
* CD: median over the meshes with at least one valid CD, multiplied by 1,000.
* IR: share of the meshes with no executable candidate (no CD).
"""

import logging
from collections import defaultdict

import numpy as np
import trimesh
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


def chamfer_distance(
    gt_mesh: trimesh.Trimesh, pred_mesh: trimesh.Trimesh, n_points: int, seed: int | None = None
) -> float:
    """Symmetric Chamfer distance (sum of the mean squared nearest-neighbour distances).

    With ``seed`` set, the ground truth is sampled with ``seed`` and the prediction with
    ``seed + 1``.
    """
    gt_points, _ = trimesh.sample.sample_surface(gt_mesh, n_points, seed=seed)
    pred_points, _ = trimesh.sample.sample_surface(
        pred_mesh, n_points, seed=None if seed is None else seed + 1
    )
    gt_distance, _ = cKDTree(gt_points).query(pred_points, k=1)
    pred_distance, _ = cKDTree(pred_points).query(gt_points, k=1)
    return np.mean(np.square(gt_distance)) + np.mean(np.square(pred_distance))


def _volumetric_iou_once(gt_mesh: trimesh.Trimesh, pred_mesh: trimesh.Trimesh) -> float:
    intersection = 0
    for gt_part in gt_mesh.split():
        for pred_part in pred_mesh.split():
            overlap = gt_part.intersection(pred_part)
            intersection += overlap.volume if overlap is not None else 0
    gt_volume = sum(part.volume for part in gt_mesh.split())
    pred_volume = sum(part.volume for part in pred_mesh.split())
    union = gt_volume + pred_volume - intersection
    if not union > 0:
        raise ValueError(f"union volume is {union}")
    return intersection / union


def volumetric_iou(
    gt_mesh: trimesh.Trimesh, pred_mesh: trimesh.Trimesh, context: str = "", retries: int = 0
) -> float | None:
    """IoU of the solids, over the watertight components of each mesh, or None on failure.

    ``retries`` repeats a failed boolean operation, which can fail at random.
    """
    for attempt in range(retries + 1):
        try:
            return _volumetric_iou_once(gt_mesh, pred_mesh)
        except Exception as error:
            logger.warning(
                "volumetric IoU failed for %s%s: %s: %s",
                context,
                " (retrying)" if attempt < retries else "",
                type(error).__name__,
                error,
            )
    return None


def normalize_prediction(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Map a predicted mesh, in place, to the frame of the test meshes: unit cube [0, 1]^3."""
    center = (mesh.bounds[0] + mesh.bounds[1]) / 2.0
    mesh.apply_translation(-center)
    extent = np.max(mesh.extents)
    if extent > 1e-7:
        mesh.apply_scale(1.0 / extent)
    mesh.apply_transform(trimesh.transformations.translation_matrix([0.5, 0.5, 0.5]))
    return mesh


def select_best_candidates(results: list[dict], select_by: str = "iou") -> tuple[dict, list[str]]:
    """Pick one candidate program per mesh, by the largest IoU or the smallest CD.

    Returns:
        ``(selected, invalid)``: ``selected[file_name]`` is ``{"id", "cd", "iou", "best_name"}``
        or None, and ``invalid`` lists the meshes with no valid candidate.
    """
    if select_by not in {"iou", "cd"}:
        raise ValueError(f"select_by must be 'iou' or 'cd', got {select_by!r}")
    by_mesh = defaultdict(list)
    for result in results:
        by_mesh[result["file_name"]].append(result)

    def iou_then_cd(candidate):
        cd = candidate.get("cd")
        return candidate["iou"], -(cd if cd is not None else float("inf"))

    def cd_then_iou(candidate):
        iou = candidate.get("iou")
        return candidate["cd"], -(iou if iou is not None else -float("inf"))

    selected, invalid = {}, []
    for file_name, candidates in by_mesh.items():
        valid = [c for c in candidates if c.get(select_by) is not None]
        if not valid:
            selected[file_name] = None
            invalid.append(file_name)
            continue
        best = max(valid, key=iou_then_cd) if select_by == "iou" else min(valid, key=cd_then_iou)
        selected[file_name] = {
            "id": best["id"],
            "cd": best.get("cd"),
            "iou": best.get("iou"),
            "best_name": f"{file_name}+{best['id']}.py",
        }
    return selected, invalid


def best_per_mesh(results: list[dict]) -> dict[str, tuple[float | None, float | None]]:
    """``{file_name: (best IoU or None, best CD or None)}`` over all candidates."""
    ious, cds = {}, {}
    for result in results:
        name = result["file_name"]
        ious.setdefault(name, [])
        cds.setdefault(name, [])
        if result["cd"] is not None:
            cds[name].append(result["cd"])
        if result["iou"] is not None:
            ious[name].append(result["iou"])
    return {
        name: (max(ious[name]) if ious[name] else None, min(cds[name]) if cds[name] else None)
        for name in ious
    }


def summarize(per_mesh: dict[str, tuple[float | None, float | None]]) -> dict:
    """Reduce the output of :func:`best_per_mesh` to the reported metrics.

    Returns:
        A dict with ``mean_iou``, ``median_cd`` (x 1,000), ``ir`` (percent), the counts behind
        them and the sorted list of CDs. A mesh can have a CD but no IoU (for example, when
        its ground truth is not watertight). It is then valid for IR and CD but is not in the
        IoU mean.
    """
    n_meshes = len(per_mesh)
    ious = [iou for iou, _ in per_mesh.values() if iou is not None]
    cds = sorted(cd for _, cd in per_mesh.values() if cd is not None)
    no_cd = sum(1 for _, cd in per_mesh.values() if cd is None)
    no_iou = sum(1 for iou, _ in per_mesh.values() if iou is None)
    return {
        "n_meshes": n_meshes,
        "mean_iou": float(np.mean(ious)),
        "median_cd": float(np.median(cds)) * 1000,
        "ir": no_cd / n_meshes * 100,
        "n_iou": len(ious),
        "no_cd": no_cd,
        "no_iou": no_iou,
        "cds": cds,
    }

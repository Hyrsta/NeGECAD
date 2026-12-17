"""Surface IoU (SIoU) under the CADBench protocol.

For one mesh, with ``tau`` = 1% of the diagonal of the ground-truth bounding box::

    precision = share of the predicted surface samples within tau of a ground-truth sample
    recall    = share of the ground-truth surface samples within tau of a predicted sample
    SIoU      = (precision + recall) / 2

Both surfaces get 100,000 samples, so the point-to-point distance is a good approximation of
the point-to-surface distance. A missing or unreadable prediction scores 0.0, as in CADBench.

The predictions are mapped to the frame of the test meshes in the same way as for the
volumetric IoU. No alignment step is used, because our predictions are already in that frame.

Two statistics are reported (see :func:`summarize`). They differ when the invalidity ratio is
not 0, so do not mix them in one table:

* the valid-only median, over the meshes with SIoU > 0 (the main tables of the paper);
* the failures-as-zero median, over all meshes (the CADBench convention).
"""

import os
import statistics
from collections.abc import Iterable

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from negecad.evaluation.metrics import normalize_prediction

DEFAULT_SAMPLES = 100_000
DEFAULT_TAU_FRACTION = 0.01


def surface_iou(
    gt_path: str,
    pred_path: str,
    n_points: int = DEFAULT_SAMPLES,
    tau_fraction: float = DEFAULT_TAU_FRACTION,
    seed: int | None = None,
) -> dict[str, str]:
    """Score one prediction. Returns ``{"tau", "siou"}``, or ``{"error"}`` for a bad ground truth.

    Without ``seed``, the surface sampling is not seeded, as in the CADBench reference code.
    """
    try:
        gt = trimesh.load_mesh(gt_path)
        if seed is not None:
            np.random.seed(seed)
        gt_points, _ = trimesh.sample.sample_surface(gt, n_points)
        tau = tau_fraction * float(np.linalg.norm(gt.bounds[1] - gt.bounds[0]))
        gt_tree = cKDTree(gt_points)
    except Exception as error:
        return {"error": f"gt: {str(error)[:80]}"}

    row = {"tau": f"{tau:.6f}"}
    if not os.path.exists(pred_path):
        row["siou"] = "0.0"
        return row
    try:
        pred = normalize_prediction(trimesh.load_mesh(pred_path))
        pred_points, _ = trimesh.sample.sample_surface(pred, n_points)
        precision = float((gt_tree.query(pred_points, workers=1)[0] < tau).mean())
        recall = float((cKDTree(pred_points).query(gt_points, workers=1)[0] < tau).mean())
        row["siou"] = f"{0.5 * (precision + recall):.6f}"
    except Exception:
        row["siou"] = "0.0"
    return row


def summarize(values: Iterable[float]) -> dict | None:
    """The two SIoU statistics (in percent) and the zero count of a list of scores.

    The zero rows are the failed executions, so ``zeros / n`` gives the invalidity ratio again.
    """
    values = list(values)
    if not values:
        return None
    valid = [v for v in values if v > 0]
    return {
        "valid_only": statistics.median(valid) * 100 if valid else float("nan"),
        "n_valid": len(valid),
        "failures_as_zero": statistics.median(values) * 100,
        "n": len(values),
        "zeros": len(values) - len(valid),
        "ir": 100.0 * (len(values) - len(valid)) / len(values),
    }

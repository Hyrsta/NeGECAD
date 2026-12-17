"""Compute the surface IoU (CADBench protocol) of the meshes that evaluate.py executed.

The script writes one CSV row per ground-truth mesh and reads the prediction
``<pred-mesh-dir>/<name>+0.stl`` (the greedy candidate). A missing prediction scores 0. A
second run appends only the meshes that are not in the CSV yet. Reduce the CSV with
``scripts/summarize_surface_iou.py``.

Without ``--seed``, the surface sampling is not seeded, as in the CADBench reference code, and
two runs differ by about 1e-3. The paper numbers were computed in this way.

Example:
    python scripts/surface_iou.py --gt-dir $DATA/deepcad_test_mesh \
        --pred-mesh-dir work_dirs/negecad_mesh/deepcad/meshes --out-csv siou_deepcad.csv
"""

import argparse
import csv
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from negecad.evaluation.surface_iou import DEFAULT_SAMPLES, DEFAULT_TAU_FRACTION, surface_iou
from negecad.utils.log import setup_logging

logger = logging.getLogger("surface_iou")

COLUMNS = ["file_name", "tau", "siou", "error"]
LOG_EVERY = 200


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gt-dir", required=True, help="directory of the ground-truth meshes")
    parser.add_argument(
        "--pred-mesh-dir", required=True, help="the meshes/ directory that evaluate.py wrote"
    )
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--n-points", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument(
        "--tau-frac",
        type=float,
        default=DEFAULT_TAU_FRACTION,
        help="tolerance as a fraction of the ground-truth bounding-box diagonal",
    )
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=None, help="seed the surface sampling")
    return parser.parse_args()


def score(name, gt_dir, pred_dir, n_points, tau_fraction, seed):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    row = surface_iou(
        os.path.join(gt_dir, name + ".stl"),
        os.path.join(pred_dir, name + "+0.stl"),
        n_points=n_points,
        tau_fraction=tau_fraction,
        seed=seed,
    )
    return {"file_name": name, **row}


def scored_names(csv_path):
    """The meshes that an earlier run already wrote to the CSV."""
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path) as f:
        return {row["file_name"] for row in csv.DictReader(f)}


def main():
    args = parse_args()
    setup_logging()
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(args.gt_dir) if f.endswith(".stl"))
    done = scored_names(args.out_csv)
    remaining = [name for name in names if name not in done]
    logger.info("%d meshes to score, %d already in %s", len(remaining), len(done), args.out_csv)

    score_one = partial(
        score,
        gt_dir=args.gt_dir,
        pred_dir=args.pred_mesh_dir,
        n_points=args.n_points,
        tau_fraction=args.tau_frac,
        seed=args.seed,
    )
    with open(args.out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if not done:
            writer.writeheader()
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            for i, row in enumerate(pool.map(score_one, remaining, chunksize=8), 1):
                writer.writerow(row)
                if i % LOG_EVERY == 0:
                    logger.info("%d/%d", i, len(remaining))
                    f.flush()


if __name__ == "__main__":
    main()

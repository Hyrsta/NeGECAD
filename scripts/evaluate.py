# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""Score generated programs: mean volumetric IoU, median Chamfer distance and invalidity ratio.

Each program runs in its own process under a timeout. The executed meshes are written to
``<out-dir>/meshes/``, where ``scripts/surface_iou.py`` reads them. The per-mesh scores go to
``<out-dir>/per_mesh_metrics.csv`` and the chosen program of each mesh to
``<out-dir>/best_candidates.txt``.

With ``--seed-eval`` the scoring is deterministic: the CD samples are seeded per program, a
program that does not finish runs once more with twice the timeout, and a failed IoU is tried
once more.

Example:
    python scripts/evaluate.py --gt-mesh-path $DATA/fusion360_test_mesh_full \
        --pred-py-path work_dirs/negecad_mesh/fusion360/py --seed-eval 42
"""

import argparse
import os
from functools import partial

import numpy as np
from tqdm import tqdm

from negecad.evaluation.execution import NonDaemonPool
from negecad.evaluation.metrics import best_per_mesh, select_best_candidates, summarize
from negecad.evaluation.scoring import score_program
from negecad.utils.log import setup_logging


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gt-mesh-path", required=True, help="directory of the ground-truth .stl meshes"
    )
    parser.add_argument("--pred-py-path", required=True, help="directory of the generated programs")
    parser.add_argument(
        "--out-dir", default=None, help="output directory (default: the parent of --pred-py-path)"
    )
    parser.add_argument("--n-points", type=int, default=8192, help="CD samples per surface")
    parser.add_argument(
        "--select-by",
        choices=("iou", "cd"),
        default="iou",
        help="criterion for best_candidates.txt; the metrics use the best IoU and the best CD "
        "of each mesh independently",
    )
    parser.add_argument("--timeout", type=int, default=3, help="seconds per program")
    parser.add_argument("--seed-eval", type=int, default=None, help="deterministic scoring")
    parser.add_argument("--num-workers", type=int, default=min(32, os.cpu_count() or 16))
    return parser.parse_args()


def write_best_candidates(path, results, select_by):
    selected, _ = select_best_candidates(results, select_by=select_by)
    with open(path, "w") as f:
        f.writelines(best["best_name"] + "\n" for best in selected.values() if best is not None)


def write_per_mesh_csv(path, per_mesh):
    with open(path, "w") as f:
        f.write("file_name,iou,cd\n")
        for name in sorted(per_mesh):
            iou, cd = per_mesh[name]
            iou = "" if iou is None else f"{iou:.6f}"
            cd = "" if cd is None else f"{cd:.6f}"
            f.write(f"{name},{iou},{cd}\n")


def print_summary(summary):
    n_meshes, n_iou = summary["n_meshes"], summary["n_iou"]
    no_iou, no_cd = summary["no_iou"], summary["no_cd"]
    print(f"mean iou: {summary['mean_iou']:.3f} median cd: {summary['median_cd']:.3f}")
    print(
        f"iou-eligible: {n_iou}/{n_meshes} ({n_iou / n_meshes * 100:.2f}%) | no-iou: {no_iou} "
        f"(no-cd: {no_cd}, valid-cd-but-no-iou: {no_iou - no_cd})"
    )
    # The output format of cadrille. "skip: 0" gives the reported IR. "skip: i" also counts
    # the i largest CDs as failures.
    cds = summary["cds"]
    for i in range(5):
        kept = cds[: len(cds) - i]
        print(
            f"skip: {i} ir: {(no_cd + i) / n_meshes * 100:.2f} mean cd: {np.mean(kept) * 1000:.3f}"
        )


def main():
    args = parse_args()
    setup_logging()
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.pred_py_path))
    mesh_dir = os.path.join(out_dir, "meshes")
    os.makedirs(mesh_dir, exist_ok=True)
    if os.listdir(mesh_dir):
        raise SystemExit(f"{mesh_dir} is not empty; remove it or choose another --out-dir")

    py_names = os.listdir(args.pred_py_path)
    score = partial(
        score_program,
        pred_py_dir=args.pred_py_path,
        pred_mesh_dir=mesh_dir,
        gt_mesh_dir=args.gt_mesh_path,
        n_points=args.n_points,
        timeout=args.timeout,
        seed=args.seed_eval,
    )
    with NonDaemonPool(args.num_workers) as pool:
        results = list(tqdm(pool.imap(score, py_names), total=len(py_names)))

    per_mesh = best_per_mesh(results)
    csv_path = os.path.join(out_dir, "per_mesh_metrics.csv")
    write_best_candidates(os.path.join(out_dir, "best_candidates.txt"), results, args.select_by)
    write_per_mesh_csv(csv_path, per_mesh)

    if args.seed_eval is not None:
        print(f"deterministic scoring with seed {args.seed_eval}")
    print(f"per-mesh metrics: {csv_path}")
    print_summary(summarize(per_mesh))


if __name__ == "__main__":
    main()

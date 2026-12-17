"""Label each ground-truth mesh of a test split as curved or prismatic.

The labels depend only on the ground truth, so compute them once per split. The CSV has one 0/1
column per threshold pair. The paper uses the column ``curved_sf0.5_ma0.0``.

Example:
    python scripts/feature_type_split.py --mesh-dir $DATA/deepcad_test_mesh --out-csv ft_deepcad.csv
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product

from negecad.evaluation.feature_type import PAPER_COLUMN, classify_mesh, column_name

MESH_SUFFIXES = (".stl", ".ply", ".obj")


def float_list(text):
    return [float(x) for x in text.split(",")]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh-dir", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument(
        "--sharp-fracs",
        type=float_list,
        default=[0.3, 0.5, 0.7],
        help="comma-separated sharp-boundary thresholds (default: 0.3,0.5,0.7)",
    )
    parser.add_argument(
        "--min-areas",
        type=float_list,
        default=[0.0, 0.01, 0.02],
        help="comma-separated minimum area fractions (default: 0.0,0.01,0.02)",
    )
    return parser.parse_args()


def classify(path, sharp_fracs, min_areas):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return classify_mesh(path, sharp_fracs, min_areas)


def main():
    args = parse_args()
    paths = sorted(
        os.path.join(args.mesh_dir, name)
        for name in os.listdir(args.mesh_dir)
        if name.lower().endswith(MESH_SUFFIXES)
    )
    print(f"{len(paths)} meshes in {args.mesh_dir}", flush=True)

    classify_one = partial(classify, sharp_fracs=args.sharp_fracs, min_areas=args.min_areas)
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        rows = list(pool.map(classify_one, paths, chunksize=16))

    label_columns = [column_name(sf, ma) for sf, ma in product(args.sharp_fracs, args.min_areas)]
    columns = ["file_name", "n_faces", "n_patches", "max_sharp_frac", *label_columns, "error"]
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    errors = sum("error" in row for row in rows)
    curved = sum(row.get(PAPER_COLUMN, 0) for row in rows if "error" not in row)
    print(f"wrote {args.out_csv}: {len(rows)} rows, {errors} errors")
    print(f"  [{PAPER_COLUMN}] curved={curved} prismatic={len(rows) - errors - curved}")


if __name__ == "__main__":
    main()

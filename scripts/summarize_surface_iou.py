"""Reduce a per-mesh SIoU CSV to the table numbers, optionally per curved / prismatic subset.

Two statistics are printed for each subset:

* valid-only median: over the meshes with SIoU > 0, as in the main tables of the paper;
* failures-as-zero median: over all meshes, the CADBench convention.

The zero rows are the failed executions, so their share is the invalidity ratio again.

Example:
    python scripts/summarize_surface_iou.py --siou-csv siou_deepcad.csv --ft-csv ft_deepcad.csv
"""

import argparse
import csv

from negecad.evaluation.feature_type import PAPER_COLUMN
from negecad.evaluation.surface_iou import summarize


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--siou-csv", required=True, help="output of scripts/surface_iou.py")
    parser.add_argument("--ft-csv", help="output of scripts/feature_type_split.py")
    parser.add_argument("--ft-key", default=PAPER_COLUMN, help="curved / prismatic column")
    return parser.parse_args()


def read_column(path, column):
    """Return ``{file_name: float}`` of a CSV column, without error rows and empty cells."""
    values = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            cell = (row.get(column) or "").strip()
            if not row.get("error") and cell:
                values[row["file_name"]] = float(cell)
    return values


def report(label, values):
    stats = summarize(values)
    if stats is None:
        print(f"  {label:12} (no rows)")
        return
    print(
        f"  {label:12} valid-only {stats['valid_only']:6.2f} (n={stats['n_valid']})"
        f" | failures-as-zero {stats['failures_as_zero']:6.2f} (n={stats['n']})"
        f" | zeros {stats['zeros']} = IR {stats['ir']:.2f}%"
    )


def main():
    args = parse_args()
    siou = read_column(args.siou_csv, "siou")
    print(f"{args.siou_csv}: {len(siou)} meshes")
    report("all", siou.values())
    if not args.ft_csv:
        return

    is_curved = {name: int(value) for name, value in read_column(args.ft_csv, args.ft_key).items()}
    report("curved", [v for name, v in siou.items() if is_curved.get(name) == 1])
    report("prismatic", [v for name, v in siou.items() if is_curved.get(name) == 0])
    unlabelled = sum(1 for name in siou if name not in is_curved)
    if unlabelled:
        print(f"  {unlabelled} mesh(es) have no curved / prismatic label")


if __name__ == "__main__":
    main()

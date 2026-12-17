"""Select the watertight solids of a mesh corpus and split them into train and held-out lists.

Example:
    python scripts/prefilter_meshes.py --data-glob "$DATA/cad-recode-v1.5/train/*/*.stl" \
        --out-train work_dirs/train_meshes.txt --out-heldout work_dirs/heldout_meshes.txt
"""

import argparse

from negecad.tokenizer.prefilter import split_valid_meshes
from negecad.utils.log import setup_logging


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-glob", required=True, help="glob of the .stl meshes")
    parser.add_argument("--out-train", required=True, help="output list of training meshes")
    parser.add_argument("--out-heldout", required=True, help="output list of held-out meshes")
    parser.add_argument("--num-heldout", type=int, default=512, help="number of held-out meshes")
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42, help="seed of the train/held-out split")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging()
    counts = split_valid_meshes(
        args.data_glob,
        args.out_train,
        args.out_heldout,
        num_heldout=args.num_heldout,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(" ".join(f"{key}={value}" for key, value in counts.items()))


if __name__ == "__main__":
    main()

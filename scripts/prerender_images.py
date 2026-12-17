"""Prerender the view grids of the training corpus into an image cache.

Run one process per shard, then run once more with ``--finalize`` after all shards are done.
PyTorch3D renders on the GPU, so give each process its own GPU or share a few GPUs.

Example (16 shards):
    for s in $(seq 0 15); do
        python scripts/prerender_images.py --train-root $DATA/cad-recode-v1.5 \
            --img-cache-dir $DATA/img_cache --shard-index $s --num-shards 16 &
    done; wait
    python scripts/prerender_images.py --train-root $DATA/cad-recode-v1.5 \
        --img-cache-dir $DATA/img_cache --finalize
"""

import argparse
import logging
import os

from negecad.data import CadRecodeDataset, image_cache, sample_key
from negecad.utils.log import setup_logging

logger = logging.getLogger("prerender_images")

NUM_IMGS = 4
LOG_EVERY = 2000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-root", required=True, help="CAD-Recode root with train.pkl")
    parser.add_argument("--img-cache-dir", required=True, help="output cache directory")
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--adopt-existing-cache",
        action="store_true",
        help="accept a directory that already holds PNG files but no manifest",
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="record the coverage of the finished cache in its manifest",
    )
    return parser.parse_args()


def finalize(cache_dir, keys):
    expected = [f"{key}.png" for key in keys]
    duplicates = len(expected) - len(set(expected))
    if duplicates:
        logger.warning("%d annotations share a cache key", duplicates)
    print(image_cache.finalize_manifest(cache_dir, "train", expected))


def render_shard(dataset, keys, cache_dir, shard_index, num_shards):
    """Render the images of one shard that are not in the cache yet. Returns the failure count."""
    rendered = skipped = failed = 0
    for i in range(shard_index, len(keys), num_shards):
        path = os.path.join(cache_dir, keys[i] + ".png")
        if os.path.exists(path):
            skipped += 1
            continue
        try:
            image = dataset.load_view_grid(dataset.annotations[i])
            image.save(path + ".tmp", format="PNG")
            os.replace(path + ".tmp", path)
            rendered += 1
        except Exception as error:
            failed += 1
            logger.warning("failed to render %s (index %d): %r", keys[i], i, error)
        if rendered and rendered % LOG_EVERY == 0:
            logger.info(
                "shard %d: %d rendered, %d skipped, %d failed",
                shard_index,
                rendered,
                skipped,
                failed,
            )
    logger.info(
        "shard %d finished: %d rendered, %d skipped, %d failed",
        shard_index,
        rendered,
        skipped,
        failed,
    )
    return failed


def main():
    args = parse_args()
    setup_logging()
    image_cache.ensure_manifest(
        args.img_cache_dir, args.img_size, NUM_IMGS, adopt_existing=args.adopt_existing_cache
    )
    dataset = CadRecodeDataset(
        args.train_root, "train", "img", img_size=args.img_size, num_imgs=NUM_IMGS
    )
    keys = [sample_key(item["mesh_path"]) for item in dataset.annotations]

    if args.finalize:
        finalize(args.img_cache_dir, keys)
    elif render_shard(dataset, keys, args.img_cache_dir, args.shard_index, args.num_shards):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

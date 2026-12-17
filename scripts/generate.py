# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""Generate CadQuery programs for a test split with a trained generator.

The default is greedy decoding with one program per mesh. Each program is written to
``<py-path>/<mesh name>+<candidate>.py``. Score the programs with ``scripts/evaluate.py``.

Input draws are reproducible. With live encoding, the surface samples of each mesh are seeded
by its key, and ``--draw`` selects another draw. Point-cloud inputs are seeded with
``--seed-pc``.

Example (NeGECAD (mesh), draw 0):
    python scripts/generate.py --mode mesh --data-path $DATA --split fusion360_test_mesh_full \
        --checkpoint-path work_dirs/negecad_mesh/checkpoint-120000 \
        --mesh-encoder work_dirs/tokenizer/ckpt-120000.pt \
        --py-path work_dirs/negecad_mesh/fusion360/py
"""

import argparse
import logging
import os
from functools import partial

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from tqdm import tqdm

from negecad.data import MODES, CadRecodeDataset, MeshInput
from negecad.model import NeGECADModel, collate, load_processor
from negecad.model.checkpoint import check_mesh_dim, has_mesh_branch, read_tensor_shapes
from negecad.utils.log import setup_logging
from negecad.utils.seeding import SeededDataset

logger = logging.getLogger("generate")

DEFAULT_BATCH_SIZE = {"pc": 256, "mesh": 256}
IMAGE_BATCH_SIZE = 32

# The tensors of a collated batch that the model reads.
MODEL_INPUTS = (
    "input_ids",
    "attention_mask",
    "pixel_values_videos",
    "video_grid_thw",
    "point_clouds",
    "is_pc",
    "is_img",
    "is_mesh",
    "mesh_latents",
    "mesh_points",
    "mesh_feats",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-path", default="./data", help="root that holds the split")
    parser.add_argument("--split", default="deepcad_test_mesh", help="test split directory")
    parser.add_argument("--mode", default="mesh", choices=MODES)
    parser.add_argument("--checkpoint-path", required=True, help="trained generator checkpoint")
    parser.add_argument("--py-path", required=True, help="output directory for the programs")
    parser.add_argument("--n-points", type=int, default=256)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument(
        "--img-cache-dir", default=None, help="prerendered image cache of the split (image modes)"
    )
    parser.add_argument(
        "--render-on-cache-miss",
        action="store_true",
        help="render the images that the cache does not have",
    )
    mesh = parser.add_mutually_exclusive_group()
    mesh.add_argument(
        "--latent-cache-dir", default=None, help="mesh latent cache of the split (mesh modes)"
    )
    mesh.add_argument(
        "--mesh-encoder", default=None, help="tokenizer checkpoint for live encoding (mesh modes)"
    )
    parser.add_argument(
        "--draw",
        type=int,
        default=0,
        help="draw of the surface samples for live encoding (the paper averages draws 0, 43 "
        "and 44)",
    )
    parser.add_argument(
        "--seed-pc",
        type=int,
        default=None,
        help="base seed of the point-cloud draws (seed + dataset index)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="default: 256 for pc and mesh, 32 for the image modes",
    )
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1,
        help="programs per mesh; more than 1 turns on sampling",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N meshes")
    parser.add_argument(
        "--num-shards", type=int, default=1, help="split the meshes over N independent processes"
    )
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    try:
        args.mesh_input = MeshInput.for_mode(args.mode, args.mesh_encoder, args.latent_cache_dir)
    except ValueError as error:
        parser.error(str(error))
    return args


def load_model(args):
    """Load the generator, after a check that the checkpoint matches the input mode."""
    shapes = read_tensor_shapes(args.checkpoint_path)
    if args.mesh_input is None and has_mesh_branch(shapes):
        raise SystemExit(f"{args.checkpoint_path} has a trained mesh branch; use a mesh mode")
    if args.mesh_input is not None:
        check_mesh_dim(args.checkpoint_path, args.mesh_input.dim)
    return NeGECADModel.from_pretrained(
        args.checkpoint_path,
        mesh_input=args.mesh_input,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )


def build_dataset(args):
    """The meshes of this process: the split, cut by ``--limit`` and then by the shard."""
    dataset = CadRecodeDataset(
        args.data_path,
        args.split,
        args.mode,
        mesh_input=args.mesh_input,
        n_points=args.n_points,
        img_size=args.img_size,
        img_cache_dir=args.img_cache_dir,
        render_on_cache_miss=args.render_on_cache_miss,
        draw=args.draw,
    )
    if args.limit > 0:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    if args.num_shards > 1:
        dataset = Subset(dataset, list(range(args.shard_index, len(dataset), args.num_shards)))
        logger.info("shard %d/%d: %d meshes", args.shard_index + 1, args.num_shards, len(dataset))
    return dataset


def build_loader(args, dataset, processor):
    """A loader over ``--n-samples`` passes of ``dataset``, one pass per candidate."""
    candidates = ConcatDataset([dataset] * args.n_samples)
    if args.seed_pc is not None:
        candidates = SeededDataset(candidates, seed=args.seed_pc)
    # Rendering on a cache miss cannot run in forked workers, which have no CUDA.
    cache_only = args.img_cache_dir is not None and not args.render_on_cache_miss
    num_workers = args.num_workers if args.mode in ("pc", "mesh") or cache_only else 0
    return DataLoader(
        candidates,
        batch_size=args.batch_size or DEFAULT_BATCH_SIZE.get(args.mode, IMAGE_BATCH_SIZE),
        num_workers=num_workers,
        collate_fn=partial(
            collate,
            processor=processor,
            n_points=args.n_points,
            mesh_input=args.mesh_input,
            inference=True,
        ),
    )


def decoding_options(args):
    options = {"max_new_tokens": args.max_new_tokens}
    if args.n_samples > 1:
        # top_k must be set here: the generation config of the checkpoint has top_k=1, which
        # would make every sample the greedy program.
        options.update(
            do_sample=True, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k
        )
    return options


def main():
    args = parse_args()
    setup_logging()
    os.makedirs(args.py_path, exist_ok=True)
    if os.listdir(args.py_path):
        raise SystemExit(f"{args.py_path} is not empty")

    model = load_model(args)
    processor = load_processor()
    dataset = build_dataset(args)
    loader = build_loader(args, dataset, processor)
    options = decoding_options(args)

    num_written = 0
    for batch in tqdm(loader):
        inputs = {key: batch[key].to(model.device) for key in MODEL_INPUTS if key in batch}
        generated = model.generate(**inputs, **options)
        programs = processor.batch_decode(
            [output[len(prompt) :] for prompt, output in zip(batch["input_ids"], generated)],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        for name, program in zip(batch["file_name"], programs):
            candidate = num_written // len(dataset)
            with open(os.path.join(args.py_path, f"{name}+{candidate}.py"), "w") as f:
                f.write(program)
            num_written += 1


if __name__ == "__main__":
    main()

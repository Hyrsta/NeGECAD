"""Pretrain the mesh tokenizer with self-supervised occupancy prediction.

The encoder and the occupancy decoder learn together to classify query points as inside or
outside the solid (binary cross-entropy). No CAD program is used. After pretraining, only the
encoder is kept, frozen.

The defaults are the configuration of the paper: 256 latents of width 512, six self-attention
blocks, 8,192 samples and 4,096 queries per mesh, 120k steps at batch size 8, AdamW at learning
rate 2e-4 with cosine annealing, seed 42.

Example:
    python scripts/pretrain_tokenizer.py --file-list work_dirs/train_meshes.txt \
        --log-path work_dirs/tokenizer
"""

import argparse
import functools
import glob
import logging
import os
import platform
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from negecad.tokenizer.dataset import OccupancyDataset
from negecad.tokenizer.decoder import OccupancyDecoder
from negecad.tokenizer.encoder import VecSetEncoder
from negecad.tokenizer.sampling import NUM_ATTRIBUTES, NUM_SURFACE_SAMPLES
from negecad.utils.io import write_json_atomic
from negecad.utils.log import setup_logging
from negecad.utils.provenance import git_state, source_hashes
from negecad.utils.seeding import seed_all

logger = logging.getLogger("pretrain_tokenizer")

# Settings that must match when a run is resumed. max_steps sets the cosine schedule.
RESUME_FIELDS = (
    "num_latents",
    "dim",
    "depth",
    "in_feat",
    "num_samples",
    "num_queries",
    "lr",
    "batch_size",
    "seed",
    "data",
    "max_steps",
)
LOG_EVERY = 100


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--file-list",
        help="text file with one mesh path per line (output of prefilter_meshes.py)",
    )
    source.add_argument("--data-glob", help="glob of the training meshes")
    parser.add_argument("--log-path", required=True, help="output directory")
    parser.add_argument("--num-latents", type=int, default=256)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument(
        "--in-feat",
        type=int,
        default=NUM_ATTRIBUTES,
        choices=(0, NUM_ATTRIBUTES),
        help="attribute channels per sample: 5, or 0 for positions only",
    )
    parser.add_argument(
        "--num-samples", type=int, default=NUM_SURFACE_SAMPLES, help="surface samples per mesh"
    )
    parser.add_argument("--num-queries", type=int, default=4096, help="occupancy queries per mesh")
    parser.add_argument("--max-steps", type=int, default=120000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--resume", action="store_true", help="continue from the latest checkpoint in --log-path"
    )
    return parser.parse_args()


def read_mesh_list(args):
    """Return the training mesh paths and a short name of their source."""
    if args.file_list:
        with open(args.file_list) as f:
            files = [line.strip() for line in f if line.strip()]
        source = f"file-list:{os.path.basename(args.file_list)}"
    else:
        files = sorted(glob.glob(args.data_glob))
        source = args.data_glob
    if not files:
        raise SystemExit(f"no training meshes found in {args.file_list or args.data_glob!r}")
    return files, source


def seed_worker(worker_id, base_seed):
    np.random.seed(base_seed + worker_id)
    random.seed(base_seed + worker_id)


def build_loader(files, args):
    dataset = OccupancyDataset(
        files, num_samples=args.num_samples, num_queries=args.num_queries, in_feat=args.in_feat
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    # Spawned workers do not inherit the CUDA context of the parent. A forked context can
    # crash the Open3D ray casting in the workers.
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
        generator=generator,
        worker_init_fn=functools.partial(seed_worker, base_seed=args.seed),
        multiprocessing_context="spawn" if args.num_workers > 0 else None,
    )


def cycle(loader):
    while True:
        yield from loader


def latest_checkpoint(log_path):
    """Return ``(path, step)`` of the newest ``ckpt-<step>.pt``, or ``(None, 0)``."""
    steps = {}
    for path in glob.glob(os.path.join(log_path, "ckpt-*.pt")):
        try:
            steps[path] = int(os.path.basename(path)[len("ckpt-") : -len(".pt")])
        except ValueError:
            pass
    if not steps:
        return None, 0
    path = max(steps, key=steps.get)
    return path, steps[path]


def rng_state():
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def restore_rng_state(state):
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def write_run_manifest(log_path, cfg, n_files):
    git_head, git_diff = git_state()
    manifest = {
        "cfg": cfg,
        "n_files": n_files,
        "git_head": git_head,
        "code_diff_sha256": git_diff,
        "source_sha256": source_hashes(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    write_json_atomic(os.path.join(log_path, "run_manifest.json"), manifest, sort_keys=False)


def occupancy_step(encoder, decoder, batch, device):
    """Return the BCE loss and the occupancy IoU (at logit 0) of one batch."""
    points, features, queries, labels = (t.to(device) for t in batch)
    logits = decoder(queries, encoder(points, features))
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    pred, inside = logits > 0, labels > 0.5
    iou = ((pred & inside).sum().float() / (pred | inside).sum().float().clamp(min=1)).item()
    return loss, iou


def main():
    args = parse_args()
    setup_logging()
    seed_all(args.seed)

    files, source = read_mesh_list(args)
    cfg = {
        "num_latents": args.num_latents,
        "dim": args.dim,
        "depth": args.depth,
        "in_feat": args.in_feat,
        "num_samples": args.num_samples,
        "num_queries": args.num_queries,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "data": source,
        "max_steps": args.max_steps,
        "num_workers": args.num_workers,
        "save_steps": args.save_steps,
    }
    checkpoint_path, step = latest_checkpoint(args.log_path)
    if checkpoint_path and not args.resume:
        raise SystemExit(
            f"{args.log_path} already has checkpoints; pass --resume or use a new --log-path"
        )
    os.makedirs(args.log_path, exist_ok=True)

    loader = build_loader(files, args)
    device = args.device
    encoder = VecSetEncoder(
        in_feat=args.in_feat, num_latents=args.num_latents, dim=args.dim, depth=args.depth
    ).to(device)
    decoder = OccupancyDecoder(dim=args.dim).to(device)
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(decoder.parameters()), args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.max_steps)

    if checkpoint_path:
        # A resume restores the weights, the optimizer and the random state, but not the
        # position of the data loader. The continuation is equivalent in distribution only.
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        changed = [k for k in RESUME_FIELDS if state["cfg"].get(k) != cfg[k]]
        if changed:
            raise SystemExit(f"cannot resume {checkpoint_path}: {changed} differ from this run")
        encoder.load_state_dict(state["enc"])
        decoder.load_state_dict(state["dec"])
        optimizer.load_state_dict(state["opt"])
        scheduler.load_state_dict(state["sched"])
        restore_rng_state(state["rng"])
        logger.info("resumed from step %d", step)
    else:
        write_run_manifest(args.log_path, cfg, len(files))

    batches = cycle(loader)
    while step < args.max_steps:
        batch = next(batches)
        optimizer.zero_grad()
        loss, iou = occupancy_step(encoder, decoder, batch, device)
        loss.backward()
        optimizer.step()
        scheduler.step()
        step += 1
        if step % LOG_EVERY == 0:
            logger.info(
                "step %d/%d loss %.4f occupancy IoU %.3f", step, args.max_steps, loss.item(), iou
            )
        if step % args.save_steps == 0 or step == args.max_steps:
            state = {
                "enc": encoder.state_dict(),
                "dec": decoder.state_dict(),
                "opt": optimizer.state_dict(),
                "sched": scheduler.state_dict(),
                "cfg": cfg,
                "step": step,
                "rng": rng_state(),
            }
            path = os.path.join(args.log_path, f"ckpt-{step}.pt")
            torch.save(state, path + ".tmp")
            os.replace(path + ".tmp", path)
    logger.info("finished at step %d", step)


if __name__ == "__main__":
    main()

# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""Supervised fine-tuning of the program generator on CAD-Recode.

The full VLM is fine-tuned from Qwen/Qwen2-VL-2B-Instruct. Each run writes ``run_manifest.json``
into ``--log-path`` with its configuration and the hashes of its data and code.

Mesh inputs come from a latent cache (``--latent-cache-dir``) or from live encoding with the
frozen tokenizer (``--mesh-encoder``). Live encoding draws new surface samples in every epoch.

Example (NeGECAD (mesh) on 2 GPUs, effective batch 8 x 2 x 2 = 32):
    torchrun --nproc_per_node 2 scripts/train.py --mode mesh --data-path $DATA \
        --mesh-encoder work_dirs/tokenizer/ckpt-120000.pt --accum-steps 2 \
        --log-path work_dirs/negecad_mesh
"""

import argparse
import logging
import os
import socket
import sys
from functools import partial

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from negecad.data import MESH_MODES, MODES, CadRecodeDataset, MeshInput
from negecad.model import BASE_MODEL, NeGECADModel, collate, load_processor
from negecad.model.checkpoint import check_mesh_dim
from negecad.tokenizer import latent_cache
from negecad.utils.io import utc_timestamp
from negecad.utils.log import setup_logging
from negecad.utils.provenance import git_state, sha256_file, source_hashes, write_run_manifest

logger = logging.getLogger("train")

CORPUS_NAME = "cad-recode-v1.5"
POINT_CLOUD_NOISE_STD = 0.01


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-path", default="./data", help=f"data root that holds {CORPUS_NAME}/"
    )
    parser.add_argument("--log-path", default="./work_dirs/run", help="output directory")
    parser.add_argument("--mode", default="mesh", choices=MODES)
    parser.add_argument("--init-checkpoint", default=BASE_MODEL)
    parser.add_argument("--max-steps", type=int, default=120000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--save-steps", type=int, default=10000)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8, help="batch size per GPU")
    parser.add_argument(
        "--accum-steps",
        type=int,
        default=4,
        help="gradient accumulation steps (effective batch = batch size x accumulation steps "
        "x GPUs = 32 in the paper)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-points", type=int, default=256)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=16, help="data workers per GPU")
    parser.add_argument(
        "--img-cache-dir", default=None, help="prerendered image cache (image modes)"
    )
    mesh = parser.add_mutually_exclusive_group()
    mesh.add_argument("--latent-cache-dir", default=None, help="mesh latent cache (mesh modes)")
    mesh.add_argument(
        "--mesh-encoder", default=None, help="tokenizer checkpoint for live encoding (mesh modes)"
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue from the latest checkpoint in --log-path"
    )
    parser.add_argument("--resume-from", default=None, help="continue from this checkpoint")
    args = parser.parse_args()
    try:
        args.mesh_input = MeshInput.for_mode(args.mode, args.mesh_encoder, args.latent_cache_dir)
    except ValueError as error:
        parser.error(str(error))
    return args


def mesh_manifest(mesh_input):
    """The manifest fields that identify the mesh input of the run."""
    if mesh_input is None:
        return {}
    fields = {"mesh_dim": mesh_input.dim, "mesh_latent_count": mesh_input.num_latents}
    if mesh_input.live:
        fields.update(
            mesh_encoder=mesh_input.encoder_path,
            mesh_encoder_sha256=sha256_file(mesh_input.encoder_path),
            mesh_in_feat=mesh_input.in_feat,
        )
    else:
        index_path = os.path.join(mesh_input.latent_cache_dir, latent_cache.INDEX_NAME)
        fields.update(
            latent_cache_dir=mesh_input.latent_cache_dir,
            latent_cache_index_sha256=sha256_file(index_path),
        )
    return fields


def run_manifest(args, corpus, num_train_samples):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    git_head, git_diff = git_state()
    return {
        "timestamp_utc": utc_timestamp(),
        "host": socket.gethostname(),
        "command": " ".join(sys.argv),
        "mode": args.mode,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "save_steps": args.save_steps,
        "world_size": world_size,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accum_steps,
        "eff_batch": args.batch_size * args.accum_steps * world_size,
        "n_points": args.n_points,
        "img_size": args.img_size,
        "init_checkpoint": args.init_checkpoint,
        "data_path": args.data_path,
        "img_cache_dir": args.img_cache_dir,
        "split_len": num_train_samples,
        "train_pkl_sha256": sha256_file(os.path.join(corpus, "train.pkl")),
        "git_head": git_head,
        "code_diff_sha256": git_diff,
        "source_sha256": source_hashes(),
        **mesh_manifest(args.mesh_input),
    }


def training_arguments(args):
    return TrainingArguments(
        output_dir=args.log_path,
        per_device_train_batch_size=args.batch_size,
        dataloader_num_workers=args.num_workers,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        gradient_accumulation_steps=args.accum_steps,
        remove_unused_columns=False,
        logging_steps=20,
        save_total_limit=args.save_total_limit,
        save_strategy="steps",
        save_steps=args.save_steps,
        eval_strategy="no",
        # Some added layers get no gradient, for example the point encoder in the mesh modes.
        ddp_find_unused_parameters=True if args.mode in MESH_MODES else None,
        seed=args.seed,
        report_to="none",
    )


def resume_checkpoint(args):
    """The ``resume_from_checkpoint`` argument of ``Trainer.train``."""
    if args.resume_from:
        return args.resume_from
    if not args.resume:
        return None
    if not any(name.startswith("checkpoint-") for name in os.listdir(args.log_path)):
        logger.info("no checkpoint in %s; starting from step 0", args.log_path)
        return None
    return True


class LogToFileCallback(TrainerCallback):
    """Append the training logs to ``<logging_dir>/log.txt``."""

    def on_init_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            os.makedirs(args.logging_dir, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero:
            with open(os.path.join(args.logging_dir, "log.txt"), "a") as f:
                f.write(str(logs) + "\n")


def main():
    args = parse_args()
    setup_logging()
    # Seed before the model is built, so that the new layers get a reproducible initialization.
    set_seed(args.seed)
    mesh_input = args.mesh_input
    if mesh_input is not None:
        check_mesh_dim(args.init_checkpoint, mesh_input.dim)

    corpus = os.path.join(args.data_path, CORPUS_NAME)
    dataset = CadRecodeDataset(
        corpus,
        "train",
        args.mode,
        mesh_input=mesh_input,
        n_points=args.n_points,
        img_size=args.img_size,
        pc_noise_std=POINT_CLOUD_NOISE_STD,
        img_cache_dir=args.img_cache_dir,
    )
    write_run_manifest(args.log_path, run_manifest(args, corpus, len(dataset)))

    processor = load_processor()
    model = NeGECADModel.from_pretrained(
        args.init_checkpoint,
        mesh_input=mesh_input,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    trainer = Trainer(
        model=model,
        args=training_arguments(args),
        train_dataset=dataset,
        data_collator=partial(
            collate, processor=processor, n_points=args.n_points, mesh_input=mesh_input
        ),
        processing_class=processor,
        callbacks=[LogToFileCallback()],
    )
    trainer.train(resume_from_checkpoint=resume_checkpoint(args))


if __name__ == "__main__":
    main()

"""Encode meshes with the frozen tokenizer and write a mesh latent cache.

Give one of two inputs:

* ``--train-root ROOT``: the training corpus. All meshes of ``ROOT/train.pkl`` are encoded,
  with the keys of :func:`negecad.data.sample_key`.
* ``--split-dir DIR``: one evaluation split. All ``.stl`` files in ``DIR`` are encoded with the
  keys ``<split>_<name>``. Meshes with an inconsistent face winding are repaired first, so that
  their normals point outward as in the pretraining corpus.

Example:
    python scripts/build_latent_cache.py --mesh-encoder work_dirs/tokenizer/ckpt-120000.pt \
        --split-dir $DATA/fusion360_test_mesh_full \
        --latent-cache-dir $DATA/latents/fusion360_test_mesh_full
"""

import argparse
import os
import pickle

import trimesh

from negecad.data import sample_key
from negecad.tokenizer.encoder import load_encoder
from negecad.tokenizer.latent_cache import build_latent_cache
from negecad.tokenizer.sampling import needs_winding_fix
from negecad.utils.log import setup_logging


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-root", help="training corpus root with train.pkl")
    source.add_argument("--split-dir", help="directory of the .stl meshes of one split")
    parser.add_argument("--mesh-encoder", required=True, help="tokenizer checkpoint (.pt)")
    parser.add_argument("--latent-cache-dir", required=True, help="output cache directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--seed-base", type=int, default=0)
    return parser.parse_args()


def training_items(root):
    """Keys and a lazy ``(key, mesh)`` iterator over the training corpus."""
    with open(os.path.join(root, "train.pkl"), "rb") as f:
        annotations = pickle.load(f)
    keys = [sample_key(a["mesh_path"]) for a in annotations]
    items = (
        (key, trimesh.load(os.path.join(root, a["mesh_path"]), force="mesh"))
        for key, a in zip(keys, annotations)
    )
    return keys, items


def split_items(split_dir):
    """Keys and a lazy ``(key, mesh)`` iterator over one evaluation split."""
    split = os.path.basename(os.path.normpath(split_dir))
    names = sorted(name for name in os.listdir(split_dir) if name.endswith(".stl"))
    keys = [f"{split}_{name[:-4]}" for name in names]

    def load(name):
        mesh = trimesh.load(os.path.join(split_dir, name), force="mesh")
        if needs_winding_fix(mesh):
            mesh = mesh.copy()
            mesh.fix_normals()
        return mesh

    return keys, ((key, load(name)) for key, name in zip(keys, names))


def main():
    args = parse_args()
    setup_logging()
    encoder = load_encoder(args.mesh_encoder, device=args.device)
    if args.train_root:
        keys, items = training_items(args.train_root)
    else:
        keys, items = split_items(args.split_dir)
    build_latent_cache(
        items,
        args.latent_cache_dir,
        encoder,
        shard_size=args.shard_size,
        seed_base=args.seed_base,
        expected_keys=keys,
    )


if __name__ == "__main__":
    main()

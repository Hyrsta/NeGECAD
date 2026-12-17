"""Inspect the tensor shapes of a local Hugging Face checkpoint without loading it.

``from_pretrained`` drops a weight whose shape does not match the model and initializes it
again, with only a warning. The scripts use these helpers to stop with an error before that
can happen to the mesh projection.
"""

import glob
import json
import os
import struct

MESH_PROJECTION_KEY = "mesh_proj.proj.weight"


def _read_safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(length))


def read_tensor_shapes(checkpoint: str) -> dict[str, list[int]]:
    """``{tensor_name: shape}`` of a checkpoint directory, or ``{}`` for a hub id."""
    if not os.path.isdir(checkpoint):
        return {}
    index_path = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f).get("weight_map", {})
        files = sorted({os.path.join(checkpoint, name) for name in weight_map.values()})
    else:
        files = sorted(glob.glob(os.path.join(checkpoint, "*.safetensors")))

    shapes = {}
    for path in files:
        for name, meta in _read_safetensors_header(path).items():
            if isinstance(meta, dict) and "shape" in meta:
                shapes[name] = list(meta["shape"])
    return shapes


def has_mesh_branch(shapes: dict[str, list[int]]) -> bool:
    """True if the checkpoint holds a trained mesh projection or gate."""
    return any(name.startswith(("mesh_proj", "mesh_alpha")) for name in shapes)


def mesh_projection_dim(shapes: dict[str, list[int]]) -> int | None:
    """The input width of the stored mesh projection, or None if there is none."""
    shape = shapes.get(MESH_PROJECTION_KEY)
    return int(shape[1]) if shape and len(shape) == 2 else None


def check_mesh_dim(checkpoint: str, dim: int) -> None:
    """Raise if ``checkpoint`` holds a mesh projection whose input width is not ``dim``."""
    stored = mesh_projection_dim(read_tensor_shapes(checkpoint))
    if stored is not None and stored != dim:
        raise RuntimeError(
            f"{checkpoint} has a mesh projection for {stored}-dim latents, but the mesh latents "
            f"are {dim}-dim. from_pretrained would initialize the projection again at random. "
            f"Use the tokenizer or latent cache that the checkpoint was trained with."
        )

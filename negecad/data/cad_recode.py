# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""The CAD-Recode dataset in every input mode of the paper.

Layout under ``root_dir``:

* training: ``train.pkl`` (and ``val.pkl``), a list of ``{"mesh_path", "py_path"}`` with paths
  relative to ``root_dir``;
* evaluation: one directory per split (for example ``deepcad_test_mesh``) of ``<name>.stl``
  meshes that are already normalized to the unit cube [0, 1]^3.

Input modes:

=============  =========================================================================
``pc``         a point cloud of ``n_points`` points
``img``        four rendered views in one image
``pc_img``     a point cloud or the views, each with probability 0.5 (the cadrille recipe)
``mesh``       mesh latent tokens
``img_mesh``   the rendered views and the mesh latent tokens
=============  =========================================================================
"""

import os
import pickle
import random
import zlib

import numpy as np
import trimesh
from PIL import Image
from torch.utils.data import Dataset

from negecad.data import image_cache
from negecad.data.mesh_input import MESH_MODES, MeshInput
from negecad.data.point_cloud import sample_point_cloud
from negecad.data.rendering import render_view_grid
from negecad.tokenizer import latent_cache
from negecad.tokenizer.sampling import NUM_SURFACE_SAMPLES, sample_surface_with_features

PROMPT = "Generate cadquery code"
MODES = ("pc", "img", "pc_img", "mesh", "img_mesh")
IMAGE_MODES = frozenset({"img", "pc_img", "img_mesh"})
TRAINING_SPLITS = ("train", "val")


def sample_key(mesh_path: str) -> str:
    """The cache key of a mesh: its relative path without extension, with "/" as "_"."""
    return mesh_path.rsplit(".", 1)[0].replace("/", "_")


class CadRecodeDataset(Dataset):
    """Rows of geometry input and, for the training splits, the target CadQuery program.

    Args:
        root_dir: Dataset root (see the module docstring).
        split: ``"train"``, ``"val"`` or the directory name of an evaluation split.
        mode: One of :data:`MODES`.
        mesh_input: Source of the mesh tokens. Required for the mesh modes.
        n_points: Points per point cloud.
        img_size: Side of one rendered view in pixels.
        num_imgs: Views per image (1, 2 or 4).
        pc_scale: Training meshes are divided by this value to reach the model frame.
        pc_noise_std: Standard deviation of the vertex noise added to half of the training
            meshes before point sampling, or None for no noise.
        img_scale: Training meshes are divided by this value and shifted by 0.5 for rendering.
        img_cache_dir: Prerendered image cache, or None to render each image when it is read.
        render_on_cache_miss: Render the images that the cache does not have, instead of failing.
        draw: Which draw of surface samples an evaluation mesh gets under live encoding. Draw 0
            seeds each mesh with the CRC32 of its key, and draw ``k`` adds ``k`` to that seed.

    A row holds ``description``, ``file_name`` and, by mode, ``point_cloud``, ``video`` (the
    view grid), ``mesh_latents`` (cached tokens) or ``mesh_points`` with ``mesh_feats`` (surface
    samples for live encoding). Training rows also hold ``answer``.
    """

    def __init__(
        self,
        root_dir: str,
        split: str,
        mode: str,
        *,
        mesh_input: MeshInput | None = None,
        n_points: int = 256,
        img_size: int = 128,
        num_imgs: int = 4,
        pc_scale: float = 100.0,
        pc_noise_std: float | None = None,
        img_scale: float = 200.0,
        img_cache_dir: str | None = None,
        render_on_cache_miss: bool = False,
        draw: int = 0,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode in MESH_MODES and mesh_input is None:
            raise ValueError(f"mode {mode!r} needs a mesh_input")
        self.root_dir = root_dir
        self.split = split
        self.mode = mode
        self.mesh_input = mesh_input if mode in MESH_MODES else None
        self.n_points = n_points
        self.img_size = img_size
        self.num_imgs = num_imgs
        self.pc_scale = pc_scale
        self.pc_noise_std = pc_noise_std
        self.img_scale = img_scale
        self.img_cache_dir = img_cache_dir if mode in IMAGE_MODES else None
        self.render_on_cache_miss = render_on_cache_miss
        self.draw = int(draw)
        self.is_training_split = split in TRAINING_SPLITS

        self.annotations = self._load_annotations()
        self._latent_index = None
        self._check_caches()

    def _load_annotations(self) -> list[dict]:
        if self.is_training_split:
            with open(os.path.join(self.root_dir, f"{self.split}.pkl"), "rb") as f:
                return pickle.load(f)
        # Sorted, so that an evaluation split has the same order on every file system.
        names = sorted(os.listdir(os.path.join(self.root_dir, self.split)))
        return [
            {"mesh_path": os.path.join(self.split, name)} for name in names if name.endswith(".stl")
        ]

    def _check_caches(self) -> None:
        """Fail now, before the model is loaded, if a cache does not cover the split."""
        keys = [sample_key(item["mesh_path"]) for item in self.annotations]

        if self.img_cache_dir is not None:
            image_cache.verify_manifest(self.img_cache_dir, self.img_size, self.num_imgs)
            missing = image_cache.missing_images(self.img_cache_dir, keys)
            if missing and not self.render_on_cache_miss:
                raise RuntimeError(
                    f"image cache {self.img_cache_dir!r} misses {len(missing)} of {len(keys)} "
                    f"images (e.g. {missing[:3]}); finish the prerender or pass "
                    f"render_on_cache_miss=True"
                )

        if self.mesh_input is not None and not self.mesh_input.live:
            cache_dir = self.mesh_input.latent_cache_dir
            self._latent_index = latent_cache.read_index(cache_dir)
            missing_keys, missing_shards = latent_cache.find_missing(
                cache_dir, self._latent_index, keys
            )
            if missing_keys or missing_shards:
                raise RuntimeError(
                    f"latent cache {cache_dir!r} is incomplete: {len(missing_keys)} of "
                    f"{len(keys)} keys are not in the index (e.g. {missing_keys[:3]}) and "
                    f"{len(missing_shards)} shard file(s) are missing (e.g. {missing_shards[:3]})"
                )

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, index: int) -> dict:
        item = self.annotations[index]
        row = {"description": PROMPT, "file_name": os.path.basename(item["mesh_path"])[:-4]}

        if self.mode == "pc":
            row["point_cloud"] = self.load_point_cloud(item)
        elif self.mode == "img":
            row["video"] = [self.load_view_grid(item)]
        elif self.mode == "pc_img":
            if np.random.rand() < 0.5:
                row["point_cloud"] = self.load_point_cloud(item)
            else:
                row["video"] = [self.load_view_grid(item)]
        elif self.mode == "mesh":
            row.update(self.load_mesh_tokens(item))
        else:  # img_mesh
            row["video"] = [self.load_view_grid(item)]
            row.update(self.load_mesh_tokens(item))

        if self.is_training_split:
            with open(os.path.join(self.root_dir, item["py_path"])) as f:
                row["answer"] = f.read()
        return row

    def load_point_cloud(self, item: dict) -> np.ndarray:
        """Sample the point cloud of a mesh, in the frame that the model was trained in."""
        mesh = trimesh.load(os.path.join(self.root_dir, item["mesh_path"]))
        if self.pc_noise_std is not None and np.random.rand() < 0.5:
            mesh.vertices += np.random.normal(
                loc=0, scale=self.pc_noise_std, size=mesh.vertices.shape
            )
        points = sample_point_cloud(mesh, self.n_points)
        if self.is_training_split:
            return points / self.pc_scale
        return (points - 0.5) * 2

    def load_view_grid(self, item: dict) -> Image.Image:
        """Return the view grid of a mesh, from the image cache or rendered now."""
        if self.img_cache_dir is not None:
            path = os.path.join(self.img_cache_dir, sample_key(item["mesh_path"]) + ".png")
            if os.path.exists(path):
                return Image.open(path).convert("RGB")
            if not self.render_on_cache_miss:
                raise RuntimeError(f"image cache {self.img_cache_dir!r} has no {path!r}")
        mesh = trimesh.load(os.path.join(self.root_dir, item["mesh_path"]))
        if self.is_training_split:
            # Training meshes are in CAD-Recode units. Map them to the unit cube [0, 1]^3.
            mesh.apply_transform(trimesh.transformations.scale_matrix(1 / self.img_scale))
            mesh.apply_transform(trimesh.transformations.translation_matrix([0.5, 0.5, 0.5]))
        return render_view_grid(
            np.asarray(mesh.vertices), np.asarray(mesh.faces), self.img_size, self.num_imgs
        )

    def load_mesh_tokens(self, item: dict) -> dict:
        """Return the cached latents of a mesh, or its surface samples for live encoding."""
        key = sample_key(item["mesh_path"])
        if not self.mesh_input.live:
            latents = latent_cache.read_latent(
                self.mesh_input.latent_cache_dir, self._latent_index, key
            )
            return {"mesh_latents": latents}

        mesh = trimesh.load(os.path.join(self.root_dir, item["mesh_path"]), force="mesh")
        if not self.is_training_split:
            # An evaluation mesh always gets the same draw. Training draws anew in every epoch.
            seed = (zlib.crc32(key.encode()) + self.draw) % 2**32
            np.random.seed(seed)
            random.seed(seed)
        points, features = sample_surface_with_features(
            mesh, NUM_SURFACE_SAMPLES, normalize=True, in_feat=self.mesh_input.in_feat
        )
        return {"mesh_points": points, "mesh_feats": features}

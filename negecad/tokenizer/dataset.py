"""The dataset for self-supervised occupancy pretraining of the tokenizer."""

import logging
import random

import torch
import trimesh
from torch.utils.data import Dataset

from negecad.tokenizer.sampling import (
    NUM_ATTRIBUTES,
    NUM_SURFACE_SAMPLES,
    normalize_to_unit_cube,
    remesh_augment,
    sample_occupancy_queries,
    sample_surface_with_features,
)

logger = logging.getLogger(__name__)

NEAR_SURFACE_FRACTION = 0.7  # share of the occupancy queries drawn near the surface

# One mesh in three is midpoint-subdivided before the encoder samples it.
_AUGMENTATIONS = ["identity", "identity", "subdivide"]
_MAX_RETRIES = 10
_WARN_EVERY = 100


class OccupancyDataset(Dataset):
    """Yield ``(points, features, queries, labels)`` for each mesh file.

    The mesh is mapped to the unit cube, and this normalized solid defines the occupancy labels.
    The encoder input is sampled from a copy that may be subdivided (``augment``), so the labels
    never depend on the augmentation. 70% of the queries lie near the surface, where they carry
    the boundary signal, and the rest are uniform over the interior and the exterior.

    A mesh that is not watertight cannot be labelled. It is skipped in favour of the next file.
    """

    def __init__(
        self,
        files: list[str],
        num_samples: int = NUM_SURFACE_SAMPLES,
        num_queries: int = 4096,
        augment: bool = True,
        in_feat: int = NUM_ATTRIBUTES,
    ):
        self.files = files
        self.num_samples = num_samples
        self.num_queries = num_queries
        self.augment = augment
        self.in_feat = in_feat
        self._skipped = 0

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        retries = min(_MAX_RETRIES, len(self.files))
        for attempt in range(retries):
            path = self.files[(index + attempt) % len(self.files)]
            try:
                return self._load(path)
            except ValueError as error:
                if "watertight" not in str(error).lower():
                    raise
                self._skipped += 1
                if self._skipped == 1 or self._skipped % _WARN_EVERY == 0:
                    logger.warning(
                        "skipped a mesh that is not watertight (%d so far): %s",
                        self._skipped,
                        path,
                    )
        raise RuntimeError(f"no watertight mesh found in {retries} tries from index {index}")

    def _load(self, path: str):
        mesh = normalize_to_unit_cube(trimesh.load(path, force="mesh"))
        if self.augment:
            encoder_mesh = remesh_augment(mesh, random.choice(_AUGMENTATIONS))
        else:
            encoder_mesh = mesh
        points, features = sample_surface_with_features(
            encoder_mesh, self.num_samples, normalize=False, in_feat=self.in_feat
        )
        n_near = int(self.num_queries * NEAR_SURFACE_FRACTION)
        queries, labels = sample_occupancy_queries(
            mesh, n_near, self.num_queries - n_near, normalize=False
        )
        return (
            torch.from_numpy(points),
            torch.from_numpy(features),
            torch.from_numpy(queries),
            torch.from_numpy(labels),
        )

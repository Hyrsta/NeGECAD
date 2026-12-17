"""The mesh tokenizer: a triangle mesh in, a fixed set of latent tokens out.

* :mod:`~negecad.tokenizer.sampling` - attributed surface samples and occupancy queries.
* :mod:`~negecad.tokenizer.encoder` - ``VecSetEncoder``: 8,192 samples to 256 latent tokens.
* :mod:`~negecad.tokenizer.decoder` - ``OccupancyDecoder``, the pretraining head.
* :mod:`~negecad.tokenizer.dataset` - ``OccupancyDataset`` for self-supervised pretraining.
* :mod:`~negecad.tokenizer.latent_cache` - precomputed latents in a sharded memmap cache.
* :mod:`~negecad.tokenizer.prefilter` - the watertight-solid filter of the pretraining corpus.

Pretraining needs only watertight meshes. It never sees a ground-truth CAD program.
"""

from negecad.tokenizer.decoder import OccupancyDecoder
from negecad.tokenizer.encoder import VecSetEncoder, load_encoder
from negecad.tokenizer.sampling import (
    normalize_to_unit_cube,
    sample_occupancy_queries,
    sample_surface_with_features,
)

__all__ = [
    "OccupancyDecoder",
    "VecSetEncoder",
    "load_encoder",
    "normalize_to_unit_cube",
    "sample_occupancy_queries",
    "sample_surface_with_features",
]

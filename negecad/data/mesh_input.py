"""The mesh input of a run: the shape of the mesh latent tokens and where they come from."""

import os
from dataclasses import dataclass

from negecad.tokenizer import latent_cache
from negecad.tokenizer.encoder import read_encoder_config
from negecad.tokenizer.sampling import NUM_ATTRIBUTES

MESH_MODES = frozenset({"mesh", "img_mesh"})


@dataclass(frozen=True)
class MeshInput:
    """Describes the mesh latent tokens that the generator reads.

    The tokens have one of two sources:

    * ``encoder_path``: the frozen tokenizer encodes fresh surface samples during the forward
      pass ("live encoding");
    * ``latent_cache_dir``: the tokens are read from a precomputed latent cache.

    The dataset, the batch collation and the model all take the same ``MeshInput``, so the
    token shape is stated once per run.
    """

    dim: int
    num_latents: int
    in_feat: int = NUM_ATTRIBUTES
    encoder_path: str | None = None
    latent_cache_dir: str | None = None

    def __post_init__(self):
        if (self.encoder_path is None) == (self.latent_cache_dir is None):
            raise ValueError("a MeshInput needs exactly one of encoder_path and latent_cache_dir")

    @property
    def live(self) -> bool:
        """True if the tokens are encoded during the forward pass."""
        return self.encoder_path is not None

    @classmethod
    def from_encoder(cls, checkpoint_path: str) -> "MeshInput":
        """Live encoding with the tokenizer checkpoint at ``checkpoint_path``."""
        dim, num_latents, in_feat = read_encoder_config(checkpoint_path)
        return cls(dim, num_latents, in_feat, encoder_path=os.path.abspath(checkpoint_path))

    @classmethod
    def from_latent_cache(cls, cache_dir: str) -> "MeshInput":
        """Precomputed tokens from the latent cache in ``cache_dir``."""
        num_latents, dim, _ = latent_cache.index_shape(latent_cache.read_index(cache_dir))
        return cls(dim, num_latents, latent_cache_dir=cache_dir)

    @classmethod
    def for_mode(
        cls, mode: str, encoder_path: str | None = None, latent_cache_dir: str | None = None
    ) -> "MeshInput | None":
        """The mesh input of an input mode, or None for a mode without mesh tokens."""
        if mode not in MESH_MODES:
            if encoder_path or latent_cache_dir:
                raise ValueError(f"mode {mode!r} does not use mesh inputs")
            return None
        if encoder_path and latent_cache_dir:
            raise ValueError("give a tokenizer checkpoint or a latent cache, not both")
        if encoder_path:
            return cls.from_encoder(encoder_path)
        if latent_cache_dir:
            return cls.from_latent_cache(latent_cache_dir)
        raise ValueError(f"mode {mode!r} needs a tokenizer checkpoint or a latent cache")

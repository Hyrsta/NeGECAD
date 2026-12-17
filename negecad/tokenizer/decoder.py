"""The occupancy decoder: the pretraining head of the tokenizer.

Each query point is Fourier-embedded and cross-attends to the latent tokens, which gives one
inside/outside logit. Only the encoder is kept after pretraining.
"""

import torch
from torch import nn

from negecad.tokenizer.encoder import CrossAttention, fourier_features


class OccupancyDecoder(nn.Module):
    """Map queries ``[B, Q, 3]`` and latent tokens ``[B, N, dim]`` to logits ``[B, Q]``."""

    def __init__(self, dim: int = 512, n_bands: int = 8):
        super().__init__()
        self.n_bands = n_bands
        self.embed = nn.Linear(3 + 3 * 2 * n_bands, dim)
        self.cross = CrossAttention(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )

    def forward(self, queries: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        q = self.embed(fourier_features(queries, self.n_bands))
        z = self.cross(q, latents)
        return self.head(z).squeeze(-1)

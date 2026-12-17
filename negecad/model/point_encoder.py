# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""The point-cloud encoder of the generator (the cadrille point branch)."""

import torch
from torch import nn


class FourierEmbedder(nn.Module):
    """Concatenate ``x`` with sine and cosine features at ``num_freqs`` octave frequencies."""

    def __init__(self, num_freqs: int = 8):
        super().__init__()
        frequencies = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed = (x[..., None].contiguous() * self.frequencies).view(*x.shape[:-1], -1)
        return torch.cat((x, embed.sin(), embed.cos()), dim=-1)


class PointCloudEncoder(nn.Module):
    """Map points ``[B, N, 3]`` to one token each, ``[B, N, hidden_size]``."""

    num_freqs = 8
    embed_dim = 3 + 3 * 2 * num_freqs

    def __init__(self, hidden_size: int):
        super().__init__()
        self.fourier_embedder = FourierEmbedder(num_freqs=self.num_freqs)
        self.projection = nn.Linear(self.embed_dim, hidden_size)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.projection(self.fourier_embedder(points[..., :3]))

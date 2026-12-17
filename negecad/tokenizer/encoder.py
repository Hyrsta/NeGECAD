"""The tokenizer encoder: attributed surface samples to mesh latent tokens.

Each sample is embedded as ``[xyz, Fourier(xyz), attributes]``. A bank of learned queries
cross-attends once to all embedded samples, and a stack of self-attention blocks refines the
result. The queries are learned parameters, not a subsample of the input, so every mesh reaches
the generator with the same token identities.

The architecture follows 3DShape2VecSet (https://github.com/1zb/3DShape2VecSet).
"""

import logging
import math

import torch
from torch import nn

from negecad.tokenizer.sampling import NUM_ATTRIBUTES

logger = logging.getLogger(__name__)


def fourier_features(x: torch.Tensor, n_bands: int = 8) -> torch.Tensor:
    """Concatenate ``x`` with its sine and cosine features at ``n_bands`` octave frequencies."""
    freqs = 2.0 ** torch.arange(n_bands, device=x.device) * math.pi
    xb = x[..., None] * freqs
    enc = torch.cat([xb.sin(), xb.cos()], dim=-1).flatten(-2)
    return torch.cat([x, enc], dim=-1)


class CrossAttention(nn.Module):
    """Pre-norm multi-head attention of ``q`` over ``kv``, with a residual connection."""

    def __init__(self, dim: int, heads: int = 8):
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        batch, n_q, dim = q.shape
        n_kv = kv.shape[1]
        heads = self.heads
        qq = self.q(self.n1(q)).view(batch, n_q, heads, dim // heads).transpose(1, 2)
        kv_norm = self.n2(kv)
        kk = self.k(kv_norm).view(batch, n_kv, heads, dim // heads).transpose(1, 2)
        vv = self.v(kv_norm).view(batch, n_kv, heads, dim // heads).transpose(1, 2)
        att = (qq @ kk.transpose(-1, -2) * self.scale).softmax(-1)
        out = (att @ vv).transpose(1, 2).reshape(batch, n_q, dim)
        return q + self.o(out)


class SelfAttentionBlock(nn.Module):
    """Self-attention followed by a 2x-wide GELU feed-forward layer, each with a residual."""

    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.attn = CrossAttention(dim, heads)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(x, x)
        return x + self.ff(x)


class VecSetEncoder(nn.Module):
    """Encode attributed surface samples into ``num_latents`` latent tokens.

    Args:
        in_feat: Attribute channels per sample: 5 (normal, sharpness, edge distance) or 0
            (positions only).
        num_latents: Number of output tokens.
        dim: Token width.
        depth: Number of self-attention blocks after the cross-attention.
        n_bands: Fourier frequency bands of the positions.

    The defaults are the configuration of the paper. ``forward`` maps points ``[B, M, 3]`` and
    features ``[B, M, in_feat]`` to tokens ``[B, num_latents, dim]``. The points must be in the
    unit-cube frame of :func:`negecad.tokenizer.sampling.normalize_to_unit_cube`.
    """

    def __init__(
        self,
        in_feat: int = NUM_ATTRIBUTES,
        num_latents: int = 256,
        dim: int = 512,
        depth: int = 6,
        n_bands: int = 8,
    ):
        super().__init__()
        point_dim = 3 + 3 * 2 * n_bands + in_feat
        self.embed = nn.Sequential(nn.Linear(point_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.latents = nn.Parameter(torch.randn(num_latents, dim) * 0.02)
        self.cross = CrossAttention(dim)
        self.blocks = nn.ModuleList([SelfAttentionBlock(dim) for _ in range(depth)])
        # Normalize the exported tokens, so that the occupancy decoder in pretraining and the
        # projection of the generator afterwards see tokens with the same statistics.
        self.out_norm = nn.LayerNorm(dim)
        self.n_bands = n_bands
        self.in_feat = in_feat

    def forward(self, points: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        x = self.embed(torch.cat([fourier_features(points, self.n_bands), features], dim=-1))
        z = self.cross(self.latents[None].expand(x.shape[0], -1, -1), x)
        for block in self.blocks:
            z = block(z)
        return self.out_norm(z)


def load_encoder(checkpoint_path: str, device: str | torch.device = "cpu") -> VecSetEncoder:
    """Load the encoder of a ``pretrain_tokenizer.py`` checkpoint, in eval mode.

    The checkpoint stores the encoder weights under ``"enc"`` and its configuration under
    ``"cfg"``.
    """
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = state["cfg"]
    encoder = VecSetEncoder(
        in_feat=cfg.get("in_feat", NUM_ATTRIBUTES),
        num_latents=cfg["num_latents"],
        dim=cfg["dim"],
        depth=cfg["depth"],
    )
    encoder = encoder.to(device).eval()
    encoder.load_state_dict(state["enc"])
    logger.info(
        "loaded tokenizer encoder from %s (step=%s, num_latents=%d, dim=%d, depth=%d)",
        checkpoint_path,
        state.get("step", "?"),
        cfg["num_latents"],
        cfg["dim"],
        cfg["depth"],
    )
    return encoder


def read_encoder_config(checkpoint_path: str) -> tuple[int, int, int]:
    """``(dim, num_latents, in_feat)`` of a tokenizer checkpoint, without building the encoder."""
    cfg = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["cfg"]
    return int(cfg["dim"]), int(cfg["num_latents"]), int(cfg.get("in_feat", NUM_ATTRIBUTES))

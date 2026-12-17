"""Shared fixtures. All tests run on the CPU and need no trained weights."""

import pytest
import torch
from transformers import Qwen2VLConfig

from negecad.model import NeGECADModel, load_processor
from negecad.tokenizer.encoder import VecSetEncoder

TOKENIZER_CONFIG = {"num_latents": 16, "dim": 32, "depth": 1, "in_feat": 5}


@pytest.fixture(scope="session")
def tiny_config():
    """A Qwen2-VL config with the real vocabulary and two small layers."""
    return Qwen2VLConfig(
        vocab_size=151936,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=4096,
        rope_scaling={"type": "mrope", "mrope_section": [4, 6, 6]},
        vision_config=dict(
            depth=1,
            embed_dim=32,
            hidden_size=64,
            num_heads=2,
            mlp_ratio=2,
            in_channels=3,
            patch_size=14,
            spatial_merge_size=2,
            temporal_patch_size=2,
        ),
        attn_implementation="eager",
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
    )


@pytest.fixture
def build_model(tiny_config):
    """Build a randomly initialized float32 generator: ``build_model(mesh_input=None)``."""

    def build(mesh_input=None):
        torch.manual_seed(0)
        return NeGECADModel(tiny_config, mesh_input=mesh_input).float().eval()

    return build


@pytest.fixture
def tokenizer_checkpoint(tmp_path):
    """A small random tokenizer checkpoint. Gives ``(encoder, path)``."""
    torch.manual_seed(0)
    encoder = VecSetEncoder(**TOKENIZER_CONFIG).eval()
    path = str(tmp_path / "tokenizer.pt")
    torch.save({"cfg": TOKENIZER_CONFIG, "enc": encoder.state_dict()}, path)
    return encoder, path


@pytest.fixture(scope="session")
def processor():
    """The Qwen2-VL processor. Tests that use it are skipped when it cannot be downloaded."""
    try:
        return load_processor()
    except Exception as error:
        pytest.skip(f"the processor is not available: {error}")

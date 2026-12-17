import numpy as np
import pytest

from negecad.data import MeshInput
from negecad.model import collate

PROMPT = "Generate cadquery code"
CACHED = MeshInput(dim=512, num_latents=256, latent_cache_dir="latents")
LIVE = MeshInput(dim=64, num_latents=16, encoder_path="tokenizer.pt")


def test_cached_mesh_row(processor):
    row = {
        "description": PROMPT,
        "answer": "r = 1",
        "mesh_latents": np.zeros((256, 512), dtype=np.float16),
    }
    out = collate([row], processor, n_points=64, mesh_input=CACHED)
    assert bool(out["is_mesh"][0])
    assert tuple(out["mesh_latents"].shape) == (1, 256, 512)
    start = int((out["attention_mask"][0] == 0).sum())
    assert bool((out["labels"][0][start : start + 256] == -100).all())
    assert bool((out["labels"][0] != -100).any())

    with pytest.raises(ValueError):
        collate([row], processor, n_points=64)
    wrong_shape = dict(row, mesh_latents=np.zeros((16, 64), dtype=np.float16))
    with pytest.raises(ValueError):
        collate([wrong_shape], processor, n_points=64, mesh_input=CACHED)


def test_live_mesh_rows_carry_the_surface_samples(processor):
    row = {
        "description": PROMPT,
        "answer": "r = 1",
        "mesh_points": np.zeros((512, 3), np.float32),
        "mesh_feats": np.zeros((512, 5), np.float32),
    }
    out = collate([row, dict(row)], processor, n_points=64, mesh_input=LIVE)
    assert tuple(out["mesh_points"].shape) == (2, 512, 3)
    assert tuple(out["mesh_feats"].shape) == (2, 512, 5)
    assert "mesh_latents" not in out
    # The mesh block has one pad token for each latent of the encoder.
    pad = processor.tokenizer.pad_token_id
    assert int((out["input_ids"][0] == pad).sum()) == LIVE.num_latents


def test_labels_cover_only_the_answer(processor):
    row = {"description": PROMPT, "answer": "r = 1", "point_cloud": np.zeros((64, 3))}
    out = collate([row], processor, n_points=64)
    labels = out["labels"][0]
    answer = processor.tokenizer.decode(labels[labels != -100])
    assert answer.startswith("\nr = 1")
    assert PROMPT not in answer


def test_inference_rows_have_no_labels(processor):
    row = {"description": PROMPT, "point_cloud": np.zeros((64, 3)), "file_name": "a"}
    out = collate([row], processor, n_points=64, inference=True)
    assert out["file_name"] == ["a"]
    assert "labels" not in out
    assert bool(out["is_pc"][0])
    assert "mesh_latents" not in out

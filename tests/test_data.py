import os
import pickle

import numpy as np
import pytest
import trimesh

from negecad.data import CadRecodeDataset, MeshInput, sample_key
from negecad.tokenizer import latent_cache
from negecad.utils.seeding import SeededDataset


@pytest.fixture
def root(tmp_path):
    """A data root with one training mesh and one mesh in the split ``test_split``."""
    root = tmp_path / "data"
    os.makedirs(root / "train")
    os.makedirs(root / "test_split")
    trimesh.creation.box(extents=(100.0, 60.0, 40.0)).export(root / "train" / "a.stl")
    trimesh.creation.cylinder(radius=0.4, height=0.8).export(root / "test_split" / "b.stl")
    (root / "train" / "a.py").write_text("r = 1\n")
    with open(root / "train.pkl", "wb") as f:
        pickle.dump([{"mesh_path": "train/a.stl", "py_path": "train/a.py"}], f)
    return str(root)


@pytest.fixture
def live_input(tokenizer_checkpoint):
    _, path = tokenizer_checkpoint
    return MeshInput.from_encoder(path)


def test_sample_key():
    assert sample_key("train/batch_01/00001.stl") == "train_batch_01_00001"


def test_mesh_input_for_mode(tokenizer_checkpoint):
    _, path = tokenizer_checkpoint
    assert MeshInput.for_mode("pc") is None
    mesh_input = MeshInput.for_mode("img_mesh", encoder_path=path)
    assert mesh_input.live
    assert (mesh_input.dim, mesh_input.num_latents, mesh_input.in_feat) == (32, 16, 5)
    with pytest.raises(ValueError):
        MeshInput.for_mode("mesh")
    with pytest.raises(ValueError):
        MeshInput.for_mode("pc", encoder_path=path)
    with pytest.raises(ValueError):
        MeshInput.for_mode("mesh", encoder_path=path, latent_cache_dir="cache")


def test_live_training_row(root, live_input):
    row = CadRecodeDataset(root, "train", "mesh", mesh_input=live_input)[0]
    assert row["mesh_points"].shape == (8192, 3)
    assert row["mesh_feats"].shape == (8192, 5)
    assert row["answer"] == "r = 1\n"
    assert float(np.abs(row["mesh_points"]).max()) <= 0.5 + 1e-5


def test_evaluation_draws_are_reproducible_and_selectable(root, live_input):
    first = CadRecodeDataset(root, "test_split", "mesh", mesh_input=live_input)
    again = CadRecodeDataset(root, "test_split", "mesh", mesh_input=live_input)
    other = CadRecodeDataset(root, "test_split", "mesh", mesh_input=live_input, draw=43)
    assert first[0]["file_name"] == "b"
    assert "answer" not in first[0]
    assert np.array_equal(first[0]["mesh_points"], again[0]["mesh_points"])
    assert not np.array_equal(first[0]["mesh_points"], other[0]["mesh_points"])


def test_cached_latent_row(root, tokenizer_checkpoint, tmp_path):
    encoder, _ = tokenizer_checkpoint
    cache = str(tmp_path / "latents")
    mesh = trimesh.load(os.path.join(root, "test_split", "b.stl"))
    latent_cache.build_latent_cache([("test_split_b", mesh)], cache, encoder)

    mesh_input = MeshInput.from_latent_cache(cache)
    assert not mesh_input.live
    assert (mesh_input.num_latents, mesh_input.dim) == (16, 32)
    row = CadRecodeDataset(root, "test_split", "mesh", mesh_input=mesh_input)[0]
    assert np.array_equal(row["mesh_latents"], latent_cache.load_latent(cache, "test_split_b"))

    with pytest.raises(RuntimeError, match="incomplete"):
        CadRecodeDataset(root, "train", "mesh", mesh_input=mesh_input)


def test_mesh_mode_needs_a_mesh_input(root):
    with pytest.raises(ValueError):
        CadRecodeDataset(root, "test_split", "mesh")


def test_unknown_mode(root):
    with pytest.raises(ValueError):
        CadRecodeDataset(root, "test_split", "text")


def test_seeded_dataset_gives_the_same_item_for_the_same_index():
    class Draw:
        def __len__(self):
            return 3

        def __getitem__(self, index):
            return np.random.rand()

    dataset = SeededDataset(Draw(), seed=42)
    assert dataset[1] == dataset[1]
    assert dataset[1] != dataset[2]


def test_point_cloud_rows(root):
    pytest.importorskip("pytorch3d")
    train = CadRecodeDataset(root, "train", "pc", n_points=64)[0]
    test = CadRecodeDataset(root, "test_split", "pc", n_points=64)[0]
    assert train["point_cloud"].shape == (64, 3)
    assert float(np.abs(train["point_cloud"]).max()) <= 0.5 + 1e-5
    assert float(np.abs(test["point_cloud"]).max()) <= 1.0 + 1e-5

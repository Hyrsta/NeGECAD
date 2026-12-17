import json
import os

import numpy as np
import torch
import trimesh

from negecad.tokenizer import (
    OccupancyDecoder,
    VecSetEncoder,
    latent_cache,
    sample_surface_with_features,
)
from negecad.tokenizer.dataset import OccupancyDataset
from negecad.tokenizer.encoder import load_encoder, read_encoder_config
from negecad.tokenizer.prefilter import is_valid_solid
from negecad.tokenizer.sampling import normalize_to_unit_cube


def test_encoder_and_decoder_shapes():
    encoder = VecSetEncoder(in_feat=5, num_latents=16, dim=64, depth=1).eval()
    decoder = OccupancyDecoder(dim=64).eval()
    with torch.no_grad():
        latents = encoder(torch.randn(2, 128, 3), torch.randn(2, 128, 5))
        logits = decoder(torch.rand(2, 32, 3), latents)
    assert latents.shape == (2, 16, 64)
    assert logits.shape == (2, 32)


def test_paper_configuration_is_the_default():
    encoder = VecSetEncoder()
    assert encoder.in_feat == 5
    assert tuple(encoder.latents.shape) == (256, 512)
    assert len(encoder.blocks) == 6


def test_checkpoint_round_trip(tokenizer_checkpoint):
    encoder, path = tokenizer_checkpoint
    assert read_encoder_config(path) == (32, 16, 5)
    loaded = load_encoder(path, device="cpu")
    points, features = torch.randn(1, 64, 3), torch.randn(1, 64, 5)
    with torch.no_grad():
        assert torch.allclose(loaded(points, features), encoder(points, features))


def test_surface_samples_have_unit_normals():
    points, features = sample_surface_with_features(trimesh.creation.box(), num_samples=256)
    assert points.shape == (256, 3)
    assert features.shape == (256, 5)
    assert np.allclose(np.linalg.norm(features[:, :3], axis=1), 1.0, atol=1e-4)


def test_sharpness_and_edge_distance_of_a_box():
    _, features = sample_surface_with_features(trimesh.creation.box(), num_samples=2048)
    sharpness, edge_distance = features[:, 3], features[:, 4]
    # Every face of a box meets its neighbours at 90 degrees. In the unit cube, no surface
    # point is farther than half a side from an edge.
    assert np.allclose(sharpness, np.pi / 2, atol=1e-4)
    assert edge_distance.min() >= 0 and edge_distance.max() <= 0.5 + 1e-3


def test_surface_samples_are_seeded_by_the_global_state():
    mesh = trimesh.creation.cylinder(radius=1.0, height=2.0)
    np.random.seed(7)
    first = sample_surface_with_features(mesh, num_samples=512)
    np.random.seed(7)
    second = sample_surface_with_features(mesh, num_samples=512)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_normalize_to_unit_cube():
    mesh = normalize_to_unit_cube(trimesh.creation.box(extents=(100.0, 60.0, 40.0)))
    assert np.allclose(mesh.bounds[0] + mesh.bounds[1], 0.0)
    assert np.isclose(mesh.extents.max(), 1.0)


def test_occupancy_dataset_row(tmp_path):
    path = str(tmp_path / "box.stl")
    trimesh.creation.box(extents=(2.0, 1.0, 1.0)).export(path)
    points, features, queries, labels = OccupancyDataset([path], num_samples=256, num_queries=128)[
        0
    ]
    assert points.shape == (256, 3) and features.shape == (256, 5)
    assert queries.shape == (128, 3) and labels.shape == (128,)
    assert 0 < float(labels.mean()) < 1


def test_prefilter_keeps_only_closed_solids(tmp_path):
    solid, open_surface = str(tmp_path / "solid.stl"), str(tmp_path / "open.stl")
    box = trimesh.creation.box()
    box.export(solid)
    trimesh.Trimesh(box.vertices, box.faces[:-2]).export(open_surface)
    assert is_valid_solid(solid) == (solid, True)
    assert is_valid_solid(open_surface) == (open_surface, False)
    assert is_valid_solid(str(tmp_path / "missing.stl"))[1] is False


def test_latent_cache_round_trip_and_finalize(tmp_path):
    encoder = VecSetEncoder(in_feat=5, num_latents=16, dim=64, depth=1).eval()
    cache = str(tmp_path / "cache")
    items = [("box", trimesh.creation.box()), ("cyl", trimesh.creation.cylinder(0.5, 1.0))]
    latent_cache.build_latent_cache(
        items, cache, encoder, shard_size=1, expected_keys=["box", "cyl"]
    )
    latents = latent_cache.load_latent(cache, "cyl")
    assert latents.shape == (16, 64) and latents.dtype == np.float16
    assert np.array_equal(latents, latent_cache.encode_mesh(items[1][1], encoder, seed=1))

    ok, report = latent_cache.finalize_latent_cache(cache, expected_keys=2)
    assert ok, report
    with open(os.path.join(cache, latent_cache.MANIFEST_NAME)) as f:
        assert json.load(f)["num_keys"] == 2

    os.remove(os.path.join(cache, latent_cache.shard_name(1)))
    ok, _ = latent_cache.verify_latent_cache(cache, expected_keys=2)
    assert not ok

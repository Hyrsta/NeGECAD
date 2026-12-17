import inspect
import os

import pytest
import torch

from negecad.data import MeshInput
from negecad.model import NeGECADModel

PAD, N_POINTS = 151643, 8


@pytest.fixture
def live_input(tokenizer_checkpoint):
    _, path = tokenizer_checkpoint
    return MeshInput.from_encoder(path)


def prompt(batch_size, block_length, text_length=6):
    """Token ids of ``block_length`` pad tokens and some text, with a full attention mask."""
    text = torch.arange(100, 100 + text_length)
    input_ids = torch.cat([torch.full((block_length,), PAD), text]).repeat(batch_size, 1)
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


def test_forward_takes_no_var_keyword():
    # The Trainer scales the loss differently for a model whose forward takes **kwargs.
    parameters = inspect.signature(NeGECADModel.forward).parameters.values()
    assert not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


def test_without_a_mesh_input_there_is_no_mesh_branch(build_model):
    model = build_model()
    assert not any(name.startswith("mesh") for name in model.state_dict())
    assert torch.get_default_dtype() == torch.float32


def test_state_dict_names_of_the_added_layers(build_model, live_input):
    names = set(build_model(live_input).state_dict())
    assert {"point_encoder.projection.weight", "mesh_proj.proj.weight", "mesh_alpha"} <= names
    assert not any("mesh_encoder" in name for name in names)


def test_closed_gate_writes_a_zero_block_after_the_point_block(build_model, live_input):
    model = build_model(live_input)
    num_latents, dim = live_input.num_latents, live_input.dim
    embeds = torch.randn(1, N_POINTS + num_latents + 6, 64)
    original = embeds.clone()
    with torch.no_grad():
        model._fill_geometry_blocks(
            embeds,
            attention_mask=torch.ones(1, embeds.shape[1], dtype=torch.long),
            point_clouds=torch.randn(1, N_POINTS, 3),
            is_pc=torch.tensor([True]),
            mesh_latents=torch.randn(1, num_latents, dim),
            is_mesh=torch.tensor([True]),
        )
    mesh_block = slice(N_POINTS, N_POINTS + num_latents)
    assert not torch.equal(embeds[0, :N_POINTS], original[0, :N_POINTS])
    assert bool((embeds[0, mesh_block] == 0).all())
    assert torch.equal(embeds[0, mesh_block.stop :], original[0, mesh_block.stop :])


def test_gate_gets_a_gradient_at_initialization(build_model, live_input):
    model = build_model(live_input)
    inputs = prompt(2, live_input.num_latents)
    latents = torch.randn(2, live_input.num_latents, live_input.dim)
    loss = model(**inputs, mesh_latents=latents, is_mesh=torch.tensor([True, True])).logits.sum()
    loss.backward()
    assert float(model.mesh_alpha.grad.abs().sum()) > 0


def test_point_cloud_reaches_the_language_model(build_model):
    model = build_model()
    inputs = prompt(1, N_POINTS)
    is_pc = torch.tensor([True])
    with torch.no_grad():
        first = model(**inputs, point_clouds=torch.zeros(1, N_POINTS, 3), is_pc=is_pc).logits
        second = model(**inputs, point_clouds=torch.ones(1, N_POINTS, 3), is_pc=is_pc).logits
    assert not torch.equal(first, second)


def test_live_encoding_matches_cached_latents(build_model, live_input, tokenizer_checkpoint):
    encoder, _ = tokenizer_checkpoint
    model = build_model(live_input)
    torch.nn.init.constant_(model.mesh_alpha, 0.5)
    inputs = prompt(2, live_input.num_latents)
    is_mesh = torch.tensor([True, False])
    points, features = torch.rand(2, 256, 3) - 0.5, torch.rand(2, 256, 5)
    with torch.no_grad():
        latents = torch.zeros(2, live_input.num_latents, live_input.dim)
        latents[0] = encoder(points[:1], features[:1])[0]
        cached = model(**inputs, mesh_latents=latents, is_mesh=is_mesh).logits
        live = model(**inputs, mesh_points=points, mesh_feats=features, is_mesh=is_mesh).logits
    assert torch.allclose(live, cached, atol=1e-5)
    assert not any(p.requires_grad for p in model.mesh_encoder.parameters())
    assert not any("mesh_encoder" in name for name in model.state_dict())


def test_generate_takes_the_geometry_inputs(build_model, live_input):
    model = build_model(live_input)
    inputs = prompt(2, live_input.num_latents)
    latents = torch.randn(2, live_input.num_latents, live_input.dim)
    output = model.generate(
        **inputs,
        mesh_latents=latents,
        is_mesh=torch.tensor([True, True]),
        max_new_tokens=3,
        do_sample=False,
    )
    assert output.shape[0] == 2
    assert torch.equal(output[:, : inputs["input_ids"].shape[1]], inputs["input_ids"])


def test_mesh_rows_need_the_mesh_branch(build_model):
    inputs = prompt(1, 16)
    with pytest.raises(RuntimeError):
        build_model()(**inputs, mesh_latents=torch.zeros(1, 16, 32), is_mesh=torch.tensor([True]))


def test_a_missing_encoder_checkpoint_fails_at_construction(build_model):
    missing = MeshInput(dim=32, num_latents=16, encoder_path=os.path.join("missing", "tok.pt"))
    with pytest.raises(FileNotFoundError):
        build_model(missing)

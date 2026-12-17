# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
#
# NeGECADModel.forward places the vision-tower output in the input embeddings in the same way
# as Qwen2VLForConditionalGeneration.forward of Hugging Face Transformers
# (https://github.com/huggingface/transformers), Copyright The HuggingFace Inc. team,
# Apache License 2.0.
"""The CAD program generator: Qwen2-VL-2B with point-cloud and mesh-token inputs.

The model reads three geometry inputs, alone or together:

* a point cloud, embedded by :class:`~negecad.model.point_encoder.PointCloudEncoder`;
* rendered views, through the Qwen2-VL vision tower;
* mesh latent tokens from the frozen tokenizer, through one linear projection.

The output of the mesh projection is scaled by a learned gate ``tanh(alpha)``, with ``alpha``
initialized to 0. At the start of training the mesh block is therefore all zeros, and the
model behaves like the base model.

:meth:`NeGECADModel.forward` builds the input embeddings and then calls the Qwen2-VL forward
pass, which is not changed.
"""

import os
from contextlib import contextmanager

import torch
from torch import nn
from transformers import Qwen2VLForConditionalGeneration

from negecad.data.mesh_input import MeshInput
from negecad.model.point_encoder import PointCloudEncoder
from negecad.tokenizer.encoder import VecSetEncoder, load_encoder

LIVE_ENCODER_CHUNK = 32  # meshes per encoder call in live encoding (limits the attention memory)


@contextmanager
def _default_dtype(dtype: torch.dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


class MeshProjection(nn.Module):
    """Linear map from the mesh latent width to the hidden size of the language model."""

    def __init__(self, dim: int, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(dim, hidden_size)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.proj(latents)


class NeGECADModel(Qwen2VLForConditionalGeneration):
    """Qwen2-VL with a point-cloud encoder and an optional gated mesh-token branch.

    Args:
        config: The Qwen2-VL model config.
        mesh_input: The mesh input of the run, or None for a model without the mesh branch.
            Pass it through ``from_pretrained(checkpoint, mesh_input=...)``.
    """

    def __init__(self, config, mesh_input: MeshInput | None = None):
        super().__init__(config)
        self.mesh_input = mesh_input
        if mesh_input is not None and mesh_input.live:
            if not os.path.isfile(mesh_input.encoder_path):
                raise FileNotFoundError(f"no tokenizer checkpoint at {mesh_input.encoder_path!r}")
        # from_pretrained(torch_dtype=bfloat16) builds the model with bfloat16 as the default
        # dtype. The geometry layers are built, and run, in float32.
        with _default_dtype(torch.float32):
            self.point_encoder = PointCloudEncoder(config.hidden_size)
            if mesh_input is not None:
                self.mesh_proj = MeshProjection(mesh_input.dim, config.hidden_size)
                self.mesh_alpha = nn.Parameter(torch.zeros(1))

    @property
    def mesh_encoder(self) -> VecSetEncoder:
        """The frozen tokenizer encoder for live encoding, loaded on first use.

        The encoder is kept outside the module tree. It is therefore not in the state dict of
        the generator, not seen by the optimizer and not wrapped by DDP.
        """
        encoder = self.__dict__.get("_mesh_encoder")
        if encoder is None:
            if self.mesh_input is None or not self.mesh_input.live:
                raise RuntimeError("live encoding needs a MeshInput with a tokenizer checkpoint")
            encoder = load_encoder(self.mesh_input.encoder_path, device="cpu")
            encoder = encoder.float().requires_grad_(False)
            # object.__setattr__ skips the submodule registration of nn.Module.
            object.__setattr__(self, "_mesh_encoder", encoder)
        return encoder

    @torch.no_grad()
    def encode_meshes(self, points: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Encode surface samples ``[B, M, 3]`` and attributes ``[B, M, F]`` to mesh latents."""
        encoder = self.mesh_encoder.to(points.device)
        points, features = points.float(), features.float()
        chunks = range(0, len(points), LIVE_ENCODER_CHUNK)
        return torch.cat(
            [
                encoder(points[i : i + LIVE_ENCODER_CHUNK], features[i : i + LIVE_ENCODER_CHUNK])
                for i in chunks
            ]
        )

    def _scatter_visual(
        self, inputs_embeds: torch.Tensor, input_ids: torch.Tensor, embeds: torch.Tensor, token: int
    ) -> torch.Tensor:
        """Put the vision-tower output at the positions of its placeholder ``token``."""
        mask = input_ids == token
        if int(mask.sum()) != embeds.shape[0]:
            raise ValueError(
                f"the prompt has {int(mask.sum())} visual tokens, but the vision tower gave "
                f"{embeds.shape[0]} features"
            )
        mask = mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        embeds = embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        return inputs_embeds.masked_scatter(mask, embeds)

    def _fill_geometry_blocks(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        point_clouds: torch.Tensor | None,
        is_pc: torch.Tensor | None,
        mesh_latents: torch.Tensor | None,
        is_mesh: torch.Tensor | None,
    ) -> None:
        """Write the point and mesh embeddings into the pad blocks at the start of each prompt.

        The prompts are left-padded. The point block of a row starts where its padding ends,
        and the mesh block follows the point block.
        """
        has_points = is_pc is not None and bool(is_pc.any())
        has_meshes = is_mesh is not None and bool(is_mesh.any())
        if not has_points and not has_meshes:
            return
        starts = attention_mask.shape[1] - attention_mask.sum(axis=1)

        if has_points:
            point_embeds = self.point_encoder(point_clouds.float()).bfloat16()
            n_points = point_embeds.shape[1]
            for i, start in enumerate(starts):
                if is_pc[i]:
                    inputs_embeds[i, start : start + n_points, :] = point_embeds[i]

        if has_meshes:
            if self.mesh_input is None:
                raise RuntimeError("the batch has mesh rows, but the model has no mesh branch")
            num_latents, dim = mesh_latents.shape[-2:]
            if dim != self.mesh_proj.proj.in_features:
                raise RuntimeError(
                    f"mesh latents are {dim}-dim, but the mesh projection expects "
                    f"{self.mesh_proj.proj.in_features}"
                )
            for i, start in enumerate(starts):
                if not is_mesh[i]:
                    continue
                if has_points and is_pc[i]:
                    start = start + point_clouds.shape[1]
                # The gate is applied also while it is 0, so that alpha gets a gradient from
                # the first step.
                gate = torch.tanh(self.mesh_alpha.float())
                block = gate * self.mesh_proj(mesh_latents[i].float())
                inputs_embeds[i, start : start + num_latents, :] = block.to(inputs_embeds.dtype)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        rope_deltas=None,
        cache_position=None,
        point_clouds=None,
        is_pc=None,
        is_img=None,
        mesh_latents=None,
        is_mesh=None,
        mesh_points=None,
        mesh_feats=None,
    ):
        """Qwen2-VL forward pass with the geometry inputs of :func:`negecad.model.collate`.

        The geometry arguments are ``point_clouds`` ``[B, N, 3]``, ``mesh_latents``
        ``[B, L, D]`` (cached tokens) or ``mesh_points`` with ``mesh_feats`` (surface samples
        for live encoding), and the boolean row masks ``is_pc``, ``is_img`` and ``is_mesh``.
        ``pixel_values_videos`` and ``video_grid_thw`` hold one slot per row, and ``is_img``
        marks the rows whose slot is real. All other arguments are those of Qwen2-VL.

        The signature has no ``**kwargs`` on purpose. For a model that takes ``**kwargs``, the
        Hugging Face ``Trainer`` passes more loss arguments and does not divide the loss by the
        number of gradient accumulation steps.
        """
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)

            if pixel_values is not None:
                pixel_values = pixel_values.type(self.visual.get_dtype())
                image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
                inputs_embeds = self._scatter_visual(
                    inputs_embeds, input_ids, image_embeds, self.config.image_token_id
                )

            if pixel_values_videos is not None and is_img is not None and bool(is_img.any()):
                video_grid_thw = video_grid_thw[is_img]
                patches = pixel_values_videos[is_img]
                patches = patches.view(-1, patches.shape[-1]).type(self.visual.get_dtype())
                video_embeds = self.visual(patches, grid_thw=video_grid_thw)
                inputs_embeds = self._scatter_visual(
                    inputs_embeds, input_ids, video_embeds, self.config.video_token_id
                )

            # During generation, only the first step sees the prompt and its geometry blocks.
            is_first_step = past_key_values is None or past_key_values.get_seq_length() == 0
            if is_first_step:
                if mesh_points is not None and is_mesh is not None and bool(is_mesh.any()):
                    latents = self.encode_meshes(mesh_points[is_mesh], mesh_feats[is_mesh])
                    mesh_latents = latents.new_zeros((len(is_mesh), *latents.shape[1:]))
                    mesh_latents[is_mesh] = latents
                self._fill_geometry_blocks(
                    inputs_embeds, attention_mask, point_clouds, is_pc, mesh_latents, is_mesh
                )

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            rope_deltas=rope_deltas,
            cache_position=cache_position,
        )

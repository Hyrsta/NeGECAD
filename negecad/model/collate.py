# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""Batch assembly for the generator.

Each prompt starts with blocks of pad tokens that the model fills with geometry embeddings::

    [point block: n_points tokens, if pc] [mesh block: num_latents tokens, if mesh] [chat text]

Rendered views go through the Qwen2-VL vision tower as a one-frame video. In training, the
labels cover only the assistant answer, so the loss is computed on the program text alone.
"""

import torch
from qwen_vl_utils import process_vision_info
from transformers import BatchFeature

from negecad.data.mesh_input import MeshInput

# Qwen2 chat-template token ids: "<|im_start|>", "assistant" and "<|im_end|>".
_IM_START, _ASSISTANT, _IM_END = 151644, 77091, 151645
_IGNORE_INDEX = -100


def _messages(row: dict, inference: bool) -> list[dict]:
    user = [{"type": "text", "text": row["description"]}]
    if "video" in row:
        user.insert(0, {"type": "video", "video": row["video"], "fps": 1.0})
    messages = [{"role": "user", "content": user}]
    if not inference:
        answer = [{"type": "text", "text": row["answer"]}]
        messages.append({"role": "assistant", "content": answer})
    return messages


def _assistant_spans(ids: list[int]) -> list[tuple[int, int]]:
    """``(start, end)`` index pairs of each assistant turn in a list of token ids."""
    spans = []
    for i in range(len(ids) - 1):
        if ids[i] == _IM_START and ids[i + 1] == _ASSISTANT:
            for j in range(i + 2, len(ids)):
                if ids[j] == _IM_END:
                    spans.append((i, j))
                    break
    return spans


def _labels(input_ids: torch.Tensor) -> torch.Tensor:
    labels = []
    for ids in input_ids.tolist():
        row = [_IGNORE_INDEX] * len(ids)
        for start, end in _assistant_spans(ids):
            # Skip "<|im_start|>assistant" and keep the answer up to and with "<|im_end|>".
            row[start + 2 : end + 1] = ids[start + 2 : end + 1]
        labels.append(row)
    return torch.tensor(labels, dtype=torch.int64)


def _stack(batch: list[dict], key: str, shape: tuple[int, ...]) -> torch.Tensor:
    """Stack ``row[key]`` over the batch as float32. A row without ``key`` gets zeros."""
    return torch.stack(
        [
            torch.as_tensor(row[key], dtype=torch.float32)
            if key in row
            else torch.zeros(shape, dtype=torch.float32)
            for row in batch
        ]
    )


def _give_every_row_a_video_slot(inputs: BatchFeature, is_img: torch.Tensor) -> None:
    """Expand the video tensors to the batch size, so that the model can index them by row.

    The processor returns the patches of all videos in one tensor. All view grids have the same
    size, so that tensor splits evenly over the image rows.
    """
    patches = inputs["pixel_values_videos"]
    grid = inputs["video_grid_thw"]
    n_patches = torch.prod(grid[0])
    patch_slots = patches.new_zeros((len(is_img), n_patches, patches.shape[1]))
    patch_slots[is_img] = torch.stack(torch.chunk(patches, chunks=int(is_img.sum())))
    grid_slots = grid.new_zeros((len(is_img), 3))
    grid_slots[is_img] = grid
    inputs["pixel_values_videos"] = patch_slots
    inputs["video_grid_thw"] = grid_slots


def collate(
    batch: list[dict],
    processor,
    n_points: int,
    mesh_input: MeshInput | None = None,
    inference: bool = False,
) -> BatchFeature:
    """Collate dataset rows into model inputs.

    Args:
        batch: Rows from :class:`negecad.data.CadRecodeDataset`.
        processor: The Qwen2-VL processor.
        n_points: Size of the point block.
        mesh_input: The mesh input of the run. Required if a row has mesh tokens.
        inference: End each prompt with the generation prompt and add no labels.

    Returns:
        The processor outputs and

        * ``point_clouds`` ``[B, n_points, 3]`` and the row masks ``is_pc``, ``is_img`` and
          ``is_mesh``;
        * for a batch with mesh rows, ``mesh_latents`` ``[B, num_latents, dim]`` (cached
          tokens) or ``mesh_points`` and ``mesh_feats`` (surface samples for live encoding);
        * ``labels`` in training, or ``file_name`` in inference.
    """
    is_pc = torch.tensor(["point_cloud" in row for row in batch])
    is_img = torch.tensor(["video" in row for row in batch])
    is_mesh = torch.tensor(["mesh_latents" in row or "mesh_points" in row for row in batch])
    if is_mesh.any() and mesh_input is None:
        raise ValueError("the batch has mesh rows, but collate got no mesh_input")

    messages = [_messages(row, inference) for row in batch]
    texts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=inference)
        for m in messages
    ]
    pad = processor.tokenizer.pad_token
    point_block = pad * n_points
    mesh_block = pad * mesh_input.num_latents if mesh_input is not None else ""
    texts = [
        (point_block if pc else "") + (mesh_block if mesh else "") + text
        for text, pc, mesh in zip(texts, is_pc.tolist(), is_mesh.tolist())
    ]

    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
    )
    inputs["point_clouds"] = _stack(batch, "point_cloud", (n_points, 3))
    inputs["is_pc"] = is_pc
    inputs["is_img"] = is_img
    inputs["is_mesh"] = is_mesh

    if is_mesh.any() and mesh_input.live:
        reference = next(row for row in batch if "mesh_points" in row)
        inputs["mesh_points"] = _stack(batch, "mesh_points", reference["mesh_points"].shape)
        inputs["mesh_feats"] = _stack(batch, "mesh_feats", reference["mesh_feats"].shape)
    elif is_mesh.any():
        shape = (mesh_input.num_latents, mesh_input.dim)
        for row in batch:
            if "mesh_latents" in row and tuple(row["mesh_latents"].shape) != shape:
                raise ValueError(
                    f"mesh latents of shape {tuple(row['mesh_latents'].shape)} do not match "
                    f"the mesh input {shape}"
                )
        inputs["mesh_latents"] = _stack(batch, "mesh_latents", shape)

    if "pixel_values_videos" in inputs:
        _give_every_row_a_video_slot(inputs, is_img)

    if inference:
        inputs["file_name"] = [row["file_name"] for row in batch]
    else:
        inputs["labels"] = _labels(inputs["input_ids"])
    return inputs

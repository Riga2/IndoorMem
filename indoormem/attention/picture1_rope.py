"""Align cached exploration Picture 1 positions with target latent frame zero."""
from __future__ import annotations

import torch


def align_picture1_rope(packed, video_shape, reference_count):
    """Return a new packed layout, changing only Picture 1's RoPE coordinates.

    The exploration visual layout is [N RGB pictures | depth video | target
    video], with equal depth/target geometry. Token order and attention masks
    are independent of these coordinates and remain unchanged.
    """
    if tuple(video_shape) != (1, 24, 72, 30, 52):
        raise ValueError(f"Expected exploration target shape (1,24,72,30,52), got {tuple(video_shape)}")
    if not 0 <= reference_count <= 9:
        raise ValueError("Expected 0 to 9 exploration reference pictures")
    if reference_count == 0:
        return packed

    latent_t, latent_h, latent_w = video_shape[2:]
    frame_rows = (latent_h // 2) * (latent_w // 2)
    positions = packed["img_pos"]
    coordinates = packed["img_position_ids"]
    if positions.ndim != 1 or positions.numel() != (reference_count + 2 * latent_t) * frame_rows:
        raise ValueError("Packed visual rows do not match pictures, depth video, and target video")
    if tuple(coordinates.shape) != (1, int(packed["seq_len"]), 3):
        raise ValueError("Expected img_position_ids with shape [1, seq_len, 3]")

    picture1_rows = positions[:frame_rows].to(device=coordinates.device, dtype=torch.long)
    target_start = (reference_count + latent_t) * frame_rows
    target_frame0_rows = positions[target_start:target_start + frame_rows].to(
        device=coordinates.device, dtype=torch.long
    )
    first_positions = coordinates[:, picture1_rows, :]
    target_positions = coordinates[:, target_frame0_rows, :]
    if not torch.equal(first_positions[..., 1:], target_positions[..., 1:]):
        raise ValueError("Picture 1 and target frame zero must share the same spatial grid")

    aligned = dict(packed)
    aligned["img_position_ids"] = coordinates.clone()
    aligned["img_position_ids"][:, picture1_rows, :] = target_positions
    return aligned


def align_cached_picture1_rope(inputs):
    """Transform a validated Stage 1 sample without mutating cached tensors."""
    shared, posi, nega = inputs
    meta = shared["exploration_meta"]
    mode = meta["condition_mode"]
    reference_count = len(meta["reference_ids"])
    if mode == "video-text":
        if reference_count:
            raise ValueError("video-text samples must not contain Picture 1")
        return inputs
    if mode not in ("picture1-video-text", "picture1-memory-video-text") or not reference_count:
        raise ValueError(f"Invalid Picture 1 condition mode/count: {mode!r}/{reference_count}")
    if not any("packed" in branch for branch in inputs):
        raise ValueError("Stage 1 sample is missing its packed token layout")

    result = []
    for branch in (shared, posi, nega):
        if "packed" in branch:
            branch = dict(branch)
            branch["packed"] = align_picture1_rope(
                branch["packed"], shared["input_latents"].shape, reference_count
            )
        result.append(branch)
    return tuple(result)

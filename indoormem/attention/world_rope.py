"""Opt-in World RoPE on H3's previously unrotated channels; one attention.

Original 96-dimensional THW/Picture1 RoPE is unchanged. Of the remaining 32
head channels, 30 receive fixed metric XYZ rotations and two remain unchanged.
This is NOT the viewer's exp(-distance^2/2tau) pasted into attention scores.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

import torch
from torch import nn
from safetensors import safe_open

from indoormem.backbones.ref2va.dit import MiniMaxH3Attention, _apply_rope, _sdpa_varlen_attention
from indoormem.runtime.flex_attention import flex_attention_forward

WORLD_CONFIG = dict(
    schema='h3.exploration_coarse_world_rope.v1', head_dim=128, thw_dims=96, world_dims=30, passthrough_dims=2,
    wavelengths_meters=[3.8, 7.6, 15.2, 30.4, 60.8], pairs_per_axis=5,
    pairing='world30_first15_real_last15_imag_axis_major_xyz',
    point='3x3_actual_coarse_hit_nearest_median_positive_camera_z_center_tiebreak',
    temporal='lower_middle_source_frame_of_h3_logical_bin',
    coordinate_frame='first_target_camera_axes_and_optical_origin', scale_meters=1.,
    injection='after_qk_norm; unchanged_thw96_then_world30_then_passthrough2',
    picture1_rope='target-frame0',
    scope='picture1_memory_control_video_target_video',
    invalid='identity_world_rotation; mixed_valid_invalid_pair_scores_can_change',
    training='fixed_world_frequencies_lora_only_no_new_trainable_geometry_parameters',
)


@dataclass(frozen=True)
class WorldAttentionContext:
    cosine: torch.Tensor  # [S,15] FP32, once per sample, shared by all blocks
    sine: torch.Tensor
    valid: torch.Tensor   # [S] bool; text/audio/padding/missing coarse hits False
    block_mask: object = None


def pack_world_context(packed, visual_xyz, visual_valid, block_mask=None):
    positions = packed['img_pos'].to(device=visual_xyz.device, dtype=torch.long)
    count = int(packed['seq_len'])
    if visual_xyz.dtype != torch.float32 or visual_xyz.shape != (positions.numel(), 3):
        raise ValueError('World XYZ must be FP32 rows matching packed actual pictures/control/target')
    if visual_valid.dtype != torch.bool or visual_valid.shape != (positions.numel(),):
        raise ValueError('World geometry requires explicit boolean validity')
    if (not torch.isfinite(visual_xyz).all() or positions.unique().numel() != positions.numel() or
            (positions < 0).any() or (positions >= count).any()):
        raise ValueError('Invalid world positions or packed visual indices')
    with torch.autocast(device_type=visual_xyz.device.type, enabled=False):
        frequency = 2*torch.pi/torch.tensor(WORLD_CONFIG['wavelengths_meters'], device=visual_xyz.device, dtype=torch.float32)
        phase = (visual_xyz[:, :, None]*frequency).reshape(-1, 15)
        valid = torch.zeros(count, dtype=torch.bool, device=visual_xyz.device)
        valid.index_copy_(0, positions, visual_valid.to(visual_xyz.device))
        cosine = torch.ones(count, 15, dtype=torch.float32, device=visual_xyz.device)
        sine = torch.zeros_like(cosine)
        cosine.index_copy_(0, positions, torch.where(visual_valid[:, None], phase.cos(), 1.))
        sine.index_copy_(0, positions, torch.where(visual_valid[:, None], phase.sin(), 0.))
    return WorldAttentionContext(cosine, sine, valid, block_mask)


def apply_world_rope(x, context):
    """Rotate channels [96:126] with FP32 trig/products, preserve dtype/layout.

    The caller has already applied original THW RoPE to [0:96]. Identity on an
    invalid token does NOT imply unchanged visual-to-text dot products.
    """
    if x.shape[-1] != 128:
        raise ValueError('World RoPE v1 requires 128-dimensional H3 attention heads')
    middle = x[..., 96:126]
    with torch.autocast(device_type=x.device.type, enabled=False):
        first, second = middle.float().chunk(2, dim=-1)
        cos, sin = context.cosine[:, None], context.sine[:, None]
        rotated = torch.cat((first*cos-second*sin, second*cos+first*sin), dim=-1).to(x.dtype)
        rotated = torch.where(context.valid[:, None, None], rotated, middle)
    return torch.cat((x[..., :96], rotated, x[..., 126:]), dim=-1)


class WorldMiniMaxH3Attention(MiniMaxH3Attention):
    def __init__(self, source):
        nn.Module.__init__(self)
        if type(source) is not MiniMaxH3Attention or source.head_dim != 128:
            raise TypeError('Expected unpatched 128-head-dim H3 attention (LoRA submodules are supported)')
        self.num_heads, self.head_dim, self.softmax_scale = source.num_heads, source.head_dim, source.softmax_scale
        self.qkv_proj, self.q_norm, self.k_norm, self.out_proj = source.qkv_proj, source.q_norm, source.k_norm, source.out_proj
        self.train(source.training)

    def forward(self, x, *, rope_freqs, cu_seqlens, max_seqlen=None, block_mask=None):
        if not isinstance(block_mask, WorldAttentionContext):
            raise ValueError('World RoPE checkpoint requires geometry + WorldAttentionContext; vanilla inference is insufficient')
        context, total = block_mask, x.shape[0]
        if (context.cosine.shape != (total, 15) or context.sine.shape != (total, 15) or
                context.valid.shape != (total,) or context.valid.dtype != torch.bool or
                context.cosine.dtype != torch.float32 or context.sine.dtype != torch.float32 or
                context.cosine.device != x.device or context.sine.device != x.device or context.valid.device != x.device):
            raise ValueError('World context shape/device/dtype differs from packed H3 sequence')
        if rope_freqs is None or rope_freqs.shape != (total, 96):
            raise ValueError('Expected the original 96-dimensional THW RoPE frequencies')
        qkv = self.qkv_proj(x).view(total, self.num_heads, 3, self.head_dim)
        q, k, v = qkv[:, :, 0, :], qkv[:, :, 1, :], qkv[:, :, 2, :]
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = _apply_rope(q, rope_freqs), _apply_rope(k, rope_freqs)
        q, k = apply_world_rope(q, context), apply_world_rope(k, context)
        if context.block_mask is None:
            out = _sdpa_varlen_attention(q, k, v, cu_seqlens, self.softmax_scale)
        else:
            out = flex_attention_forward(
                *(t.transpose(0, 1).unsqueeze(0).contiguous() for t in (q, k, v)),
                block_mask=context.block_mask, scale=self.softmax_scale,
            ).squeeze(0).transpose(0, 1).contiguous()
        return self.out_proj(out.reshape(total, self.num_heads*self.head_dim))


def install_world_rope(dit):
    if dit.rope.inv_freq_len != 16:
        raise ValueError('Original H3 THW RoPE must have 16 pairs per axis / 96 dimensions')
    if any(type(block.attn) is not MiniMaxH3Attention or block.attn.head_dim != 128 for block in dit.blocks):
        raise ValueError('World RoPE cannot be combined with another patched attention variant')
    for block in dit.blocks:
        block.attn = WorldMiniMaxH3Attention(block.attn)
    return len(dit.blocks)


def validate_world_checkpoint(path, *, allow_legacy=False):
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        metadata = handle.metadata() or {}
        if 'ray_config' in metadata or any('.ray_encoder.' in key for key in handle.keys()):
            raise ValueError('Ray-conditioned checkpoints cannot initialize the World RoPE variant')
        config = json.loads(metadata.get('world_rope_config', 'null'))
        if config is None and allow_legacy:
            return False
        if config != WORLD_CONFIG:
            raise ValueError('Missing/incompatible world_rope_config; legacy LoRA needs explicit warm-start permission')
    return True

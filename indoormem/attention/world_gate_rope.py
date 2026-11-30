"""Zero-initialized per-block angle gates for coarse XYZ World RoPE.

No sigmoid, clipping, residual interpolation, or zero-gate early return.
g=0 is identity on World30; g=1 matches the fixed World implementation.
Original THW96, V, softmax scale and Flex mask are unchanged.
"""
from copy import deepcopy
from dataclasses import dataclass
import json

import torch
from torch import nn
from safetensors import safe_open

from indoormem.backbones.ref2va.dit import MiniMaxH3Attention, _apply_rope, _sdpa_varlen_attention
from indoormem.runtime.flex_attention import flex_attention_forward
from indoormem.attention.world_rope import WORLD_CONFIG

WORLD_GATE_CONFIG = dict(deepcopy(WORLD_CONFIG),
    schema='h3.exploration_coarse_world_angle_gate_rope.v1',
    gate='one_trainable_fp32_scalar_per_joint_block_shared_by_q_k_and_all_heads',
    gate_initial_value=0., gate_parameterization='direct_unconstrained_real_no_sigmoid_no_clamp',
    rotation='R(g_block*theta_xyz); gate_multiplies_unwrapped_phase_not_qk_content',
    training='dit_lora_plus_world_gates; same_optimizer_lr_and_weight_decay; no_extra_loss',
)


@dataclass(frozen=True)
class WorldGateAttentionContext:
    phase: torch.Tensor  # [S,15] FP32, UNWRAPPED phase; zero on invalid tokens
    valid: torch.Tensor  # [S] bool
    block_mask: object = None


def pack_world_gate_context(packed, visual_xyz, visual_valid, block_mask=None):
    positions = packed['img_pos'].to(device=visual_xyz.device, dtype=torch.long)
    count = int(packed['seq_len'])
    if visual_xyz.dtype != torch.float32 or visual_xyz.shape != (positions.numel(), 3):
        raise ValueError('World XYZ must be FP32 rows matching packed pictures/control/target')
    if (visual_valid.dtype != torch.bool or visual_valid.shape != (positions.numel(),) or
            visual_valid.device != visual_xyz.device):
        raise ValueError('World geometry requires boolean validity on the same device')
    if (not torch.isfinite(visual_xyz).all() or positions.unique().numel() != positions.numel() or
            (positions < 0).any() or (positions >= count).any()):
        raise ValueError('Invalid world positions or packed visual indices')
    with torch.autocast(device_type=visual_xyz.device.type, enabled=False):
        frequency = 2*torch.pi/torch.tensor(WORLD_GATE_CONFIG['wavelengths_meters'], device=visual_xyz.device, dtype=torch.float32)
        visual_phase = (visual_xyz[:, :, None]*frequency).reshape(-1, 15)
        valid = torch.zeros(count, dtype=torch.bool, device=visual_xyz.device)
        valid.index_copy_(0, positions, visual_valid)
        phase = torch.zeros(count, 15, dtype=torch.float32, device=visual_xyz.device)
        phase.index_copy_(0, positions, torch.where(visual_valid[:, None], visual_phase, 0.))
    return WorldGateAttentionContext(phase, valid, block_mask)


def world_gate_trig(context, gate):
    # Must retain autograd at gate=0, including gradient-checkpoint recomputation.
    # atan2(sin(theta), cos(theta)) is NOT a substitute for the unwrapped phase.
    if gate.shape != () or gate.dtype != torch.float32 or gate.device != context.phase.device:
        raise ValueError('World gate must be an FP32 scalar on the geometry device')
    with torch.autocast(device_type=context.phase.device.type, enabled=False):
        phase = context.phase*gate
        return phase.cos(), phase.sin()


def apply_world_gate_rope(x, context, gate, trig=None):
    if x.ndim != 3 or x.shape[-1] != 128:
        raise ValueError('World gate v1 requires [S,H,128] Q/K')
    cosine, sine = world_gate_trig(context, gate) if trig is None else trig
    middle = x[..., 96:126]
    with torch.autocast(device_type=x.device.type, enabled=False):
        first, second = middle.float().chunk(2, dim=-1)
        cos, sin = cosine[:, None], sine[:, None]
        rotated = torch.cat((first*cos-second*sin, second*cos+first*sin), dim=-1).to(x.dtype)
        rotated = torch.where(context.valid[:, None, None], rotated, middle)
    return torch.cat((x[..., :96], rotated, x[..., 126:]), dim=-1)


class WorldGateMiniMaxH3Attention(MiniMaxH3Attention):
    def __init__(self, source):
        nn.Module.__init__(self)
        if type(source) is not MiniMaxH3Attention or source.head_dim != 128:
            raise TypeError('Expected unpatched H3 attention with head_dim=128')
        self.num_heads, self.head_dim, self.softmax_scale = source.num_heads, source.head_dim, source.softmax_scale
        self.qkv_proj, self.q_norm, self.k_norm, self.out_proj = source.qkv_proj, source.q_norm, source.k_norm, source.out_proj
        # Install AFTER base freezing/LoRA injection so this parameter remains trainable.
        self.world_gate = nn.Parameter(torch.zeros((), dtype=torch.float32, device=next(source.parameters()).device))
        self.train(source.training)

    def forward(self, x, *, rope_freqs, cu_seqlens, max_seqlen=None, block_mask=None):
        if not isinstance(block_mask, WorldGateAttentionContext):
            raise ValueError('Gated World checkpoint requires WorldGateAttentionContext, not plain/World inference')
        context, total = block_mask, x.shape[0]
        if (context.phase.shape != (total, 15) or context.phase.dtype != torch.float32 or context.phase.device != x.device or
                context.valid.shape != (total,) or context.valid.dtype != torch.bool or context.valid.device != x.device):
            raise ValueError('World gate context differs from packed sequence/device/dtype')
        if rope_freqs is None or rope_freqs.shape != (total, 96):
            raise ValueError('Expected original 96-dimensional THW RoPE')
        qkv = self.qkv_proj(x).view(total, self.num_heads, 3, self.head_dim)
        q, k, v = qkv[:, :, 0, :], qkv[:, :, 1, :], qkv[:, :, 2, :]
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = _apply_rope(q, rope_freqs), _apply_rope(k, rope_freqs)
        trig = world_gate_trig(context, self.world_gate)  # once per block, shared Q/K
        q, k = apply_world_gate_rope(q, context, self.world_gate, trig), apply_world_gate_rope(k, context, self.world_gate, trig)
        if context.block_mask is None:
            out = _sdpa_varlen_attention(q, k, v, cu_seqlens, self.softmax_scale)
        else:
            out = flex_attention_forward(
                *(t.transpose(0, 1).unsqueeze(0).contiguous() for t in (q, k, v)),
                block_mask=context.block_mask, scale=self.softmax_scale,
            ).squeeze(0).transpose(0, 1).contiguous()
        return self.out_proj(out.reshape(total, self.num_heads*self.head_dim))


def install_world_gate_rope(dit):
    if dit.rope.inv_freq_len != 16:
        raise ValueError('World gate v1 preserves original THW96')
    if any(type(b.attn) is not MiniMaxH3Attention or b.attn.head_dim != 128 for b in dit.blocks):
        raise ValueError('World gate cannot be combined with another attention patch')
    for block in dit.blocks:
        block.attn = WorldGateMiniMaxH3Attention(block.attn)
    return len(dit.blocks)


def validate_world_gate_state(state, count):
    expected = {f'blocks.{i}.attn.world_gate' for i in range(count)}
    non_lora = {key for key in state if 'lora_' not in key}
    if non_lora != expected or not any('lora_' in key for key in state):
        raise ValueError('Checkpoint must contain only LoRA plus exactly one gate per joint block')
    for key in expected:
        if state[key].shape != () or state[key].dtype != torch.float32 or not torch.isfinite(state[key]):
            raise ValueError(f'Gate must be a finite FP32 scalar: {key}')


def validate_world_gate_checkpoint(path, expected_gate_count=None):
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        metadata = handle.metadata() or {}
        if any(key in metadata for key in ('world_rope_config', 'ray_config', 'segment_rope_config')):
            raise ValueError('Fixed World/ray/segment checkpoints cannot initialize zero-init World gate training')
        if json.loads(metadata.get('world_gate_rope_config', 'null')) != WORLD_GATE_CONFIG:
            raise ValueError('Missing/incompatible world_gate_rope_config; use a fresh base model or a matching gated checkpoint')
        count = int(metadata.get('world_gate_count', '0'))
        if count <= 0 or expected_gate_count is not None and count != expected_gate_count:
            raise ValueError('Checkpoint gate count differs from expected joint block count')
        # Reject full-model/partial checkpoints before reading any large tensors.
        gate_keys = {k for k in handle.keys() if 'lora_' not in k}
        if gate_keys != {f'blocks.{i}.attn.world_gate' for i in range(count)}:
            raise ValueError('Checkpoint must contain exactly one gate per joint block and no base weights')
        non_lora = {k: handle.get_tensor(k) for k in gate_keys}
        lora = {k: None for k in handle.keys() if 'lora_' in k}
        validate_world_gate_state(dict(non_lora, **lora), count)
    return count


def restore_world_gates(dit, state):
    validate_world_gate_state(state, len(dit.blocks))
    with torch.no_grad():
        for i, block in enumerate(dit.blocks):
            if not isinstance(block.attn, WorldGateMiniMaxH3Attention):
                raise TypeError('Install the gated attention before restoring gates')
            block.attn.world_gate.copy_(state[f'blocks.{i}.attn.world_gate'].to(block.attn.world_gate.device))

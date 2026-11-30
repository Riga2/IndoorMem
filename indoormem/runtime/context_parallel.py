"""Inference-only Ulysses context parallelism with the exploration training mask."""
from types import MethodType

import torch
import torch.distributed as dist

from indoormem.runtime.flex_attention import flex_attention_forward
import indoormem.runtime.distributed as base


def masked_attention_forward(attn, x, *, rope_freqs, cu_seqlens, max_seqlen=None, block_mask=None):
    del max_seqlen
    mask = block_mask if block_mask is not None else getattr(attn, "_exploration_mask", None)
    if mask is None:
        raise RuntimeError("Context-parallel exploration attention requires the training relevance mask")
    local_length = x.shape[0]
    qkv = attn.qkv_proj(x).view(local_length, attn.num_heads, 3, attn.head_dim)
    q, k, v = attn.q_norm(qkv[:, :, 0]), attn.k_norm(qkv[:, :, 1]), qkv[:, :, 2]
    if rope_freqs is not None:
        q, k = base._apply_rope(q, rope_freqs), base._apply_rope(k, rope_freqs)
    # Each rank owns a sequence slice; exchange it for all tokens of H/world heads.
    q, k, v = base._all_to_all_heads_to_sequence(torch.stack((q, k, v), dim=2)).unbind(2)
    if q.shape[0] != int(cu_seqlens[-1]):
        raise ValueError("Global attention sequence differs from the packed training mask")
    # Rotations commute with token/head exchange: use global positions with
    # this rank's local attention heads, then retain the original Flex mask.
    if getattr(attn, "_exploration_world_gate_rope", False):
        from indoormem.attention.world_gate_rope import WorldGateAttentionContext, apply_world_gate_rope, world_gate_trig

        if not isinstance(mask, WorldGateAttentionContext) or mask.block_mask is None:
            raise ValueError("Gated World context-parallel attention requires geometry and a relevance mask")
        if rope_freqs is None or rope_freqs.shape != (local_length, 96):
            raise ValueError("Gated World RoPE requires the original 96-dimensional THW frequencies")
        if (mask.phase.shape != (q.shape[0], 15) or mask.phase.dtype != torch.float32 or
                mask.phase.device != q.device or mask.valid.shape != (q.shape[0],) or
                mask.valid.dtype != torch.bool or mask.valid.device != q.device):
            raise ValueError("World gate context differs from global sequence/device/dtype")
        trig = world_gate_trig(mask, attn.world_gate)
        q = apply_world_gate_rope(q, mask, attn.world_gate, trig)
        k = apply_world_gate_rope(k, mask, attn.world_gate, trig)
        mask = mask.block_mask
    elif getattr(attn, "_exploration_world_rope", False):
        from indoormem.attention.world_rope import WorldAttentionContext, apply_world_rope

        if not isinstance(mask, WorldAttentionContext) or mask.block_mask is None:
            raise ValueError("World context-parallel attention requires geometry and a relevance mask")
        if rope_freqs is None or rope_freqs.shape != (local_length, 96):
            raise ValueError("World RoPE requires the original 96-dimensional THW frequencies")
        q, k = apply_world_rope(q, mask), apply_world_rope(k, mask)
        mask = mask.block_mask
    output = flex_attention_forward(
        *(value.transpose(0, 1).unsqueeze(0).contiguous() for value in (q, k, v)),
        mask, attn.softmax_scale,
    ).squeeze(0).transpose(0, 1).contiguous()
    output = base._all_to_all_sequence_to_heads(output)
    return attn.out_proj(output.reshape(local_length, attn.num_heads * attn.head_dim))


def masked_dit_forward(dit, *args, joint_attention_mask=None, **kwargs):
    if joint_attention_mask is None:
        raise RuntimeError("Missing exploration relevance mask in context-parallel DiT")
    if kwargs.get("use_gradient_checkpointing") or kwargs.get("use_gradient_checkpointing_offload"):
        raise ValueError("This context-parallel adapter is for inference without checkpoint recomputation")
    # The existing CP DiT partitions embeddings/MLPs and gathers final logits.
    # Its blocks predate joint_attention_mask; bind the mask only for this call.
    # Positive and negative CFG forwards execute sequentially, each with its own mask.
    for block in dit.blocks:
        block.attn._exploration_mask = joint_attention_mask
    try:
        return base.minimax_h3_context_parallel_dit_forward(dit, *args, **kwargs)
    finally:
        for block in dit.blocks:
            block.attn._exploration_mask = None


def enable_context_parallel(dit):
    if not dist.is_initialized() or dist.get_world_size() < 2:
        raise RuntimeError("Initialize the distributed process group before enabling context parallelism")
    from indoormem.attention.world_rope import WorldMiniMaxH3Attention
    from indoormem.attention.world_gate_rope import WorldGateMiniMaxH3Attention

    for block in dit.blocks:
        block.attn._exploration_world_rope = isinstance(block.attn, WorldMiniMaxH3Attention)
        block.attn._exploration_world_gate_rope = isinstance(block.attn, WorldGateMiniMaxH3Attention)
    base.enable_minimax_h3_context_parallel(dit)
    for block in dit.blocks:
        block.attn.forward = MethodType(masked_attention_forward, block.attn)
    dit.forward = MethodType(masked_dit_forward, dit)

# Derived from DiffSynth-Studio; see THIRD_PARTY_NOTICES.md and licenses/DiffSynth.txt.
"""Differentiable FlexAttention for explicitly supplied joint-sequence block masks."""
import torch
from torch.nn.attention.flex_attention import flex_attention

_compiled_flex = None


def flex_attention_forward(q, k, v, block_mask, scale):
    global _compiled_flex
    if q.device.type != 'cuda':
        raise RuntimeError('Joint masked attention requires CUDA FlexAttention')
    if block_mask.q_indices is None or block_mask.full_q_indices is None:
        raise ValueError('Training BlockMask requires transposed Q blocks for backward')
    if _compiled_flex is None:
        _compiled_flex = torch.compile(flex_attention, dynamic=True, fullgraph=True)
    return _compiled_flex(q, k, v, block_mask=block_mask, scale=scale)

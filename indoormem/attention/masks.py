"""Map cached reference masks onto packed H3 tokens, with backward-capable blocks."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.attention.flex_attention import BlockMask

from indoormem.attention.layout import AttentionLayout

PATCHES = 15*26


def layout_from_cache(packed, video_shape, reference_mask, reference_count, all_allow=False):
    if tuple(video_shape) != (1,24,72,30,52):
        raise ValueError(f'expected 480x832/243 target latents, got {tuple(video_shape)}')
    if (reference_mask.dtype != torch.bool or tuple(reference_mask.shape) != (72,reference_count,15,26)
            or not 0 <= reference_count <= 9):
        raise ValueError('cached mask does not match actual reference-image count/order')
    n = int(packed['seq_len'])
    boundaries = tuple(int(v) for v in packed['cu_seqlens'].tolist())
    if boundaries[0] != 0 or boundaries[-1] != n or any(b<a for a,b in zip(boundaries,boundaries[1:])):
        raise ValueError('invalid packed sequence boundaries')
    positions = packed['img_pos'].detach().cpu().numpy()
    # Canonical layout: N RGB pictures, one 72-frame coarse video, then 72 target frames.
    reference_tokens = reference_count*PATCHES
    if len(positions) != reference_tokens+2*72*PATCHES or len(np.unique(positions)) != len(positions):
        raise ValueError('packed image/control/target token counts disagree with cached references')
    if positions.min() < 0 or positions.max() >= n:
        raise ValueError('packed visual positions are outside sequence')
    qtime = np.full(n,-1,np.int64)
    key = np.full(n,-1,np.int64)
    key[positions[:reference_tokens]] = np.arange(reference_tokens)
    qtime[positions[reference_tokens+72*PATCHES:]] = np.repeat(np.arange(72),PATCHES)
    segment = np.empty(n,np.int64)
    for owner,(start,end) in enumerate(zip(boundaries,boundaries[1:])):segment[start:end]=owner
    if np.any(segment[positions] != 0):
        raise ValueError('image/control/target tokens must be in the first packed sample')
    allowed = reference_mask.detach().cpu().numpy().reshape(72,reference_tokens).copy()
    if reference_tokens == 0: allowed = np.ones((72,1),dtype=bool)
    if all_allow: allowed[:] = True
    return AttentionLayout(qtime,key,segment,allowed,boundaries)


def make_training_block_mask(layout, device, block_size=128):
    states = layout.block_states(block_size)
    qt = torch.as_tensor(layout.query_time,device=device)
    keys = torch.as_tensor(layout.memory_key,device=device)
    segment = torch.as_tensor(layout.segment,device=device)
    relevance = torch.as_tensor(layout.relevance,device=device)

    def mask_mod(batch,head,q_index,k_index):
        length = qt.shape[0]
        q,k = q_index.clamp(0,length-1),k_index.clamp(0,length-1)
        t,ref = qt[q],keys[k]
        return ((q_index < length) & (k_index < length) & (segment[q] == segment[k])
                & ((t < 0) | (ref < 0) | relevance[t.clamp(min=0),ref.clamp(min=0)]))

    def rows(value):
        present = states == value
        counts = present.sum(-1).astype(np.int32)
        indices = np.zeros(states.shape,dtype=np.int32)
        for row in range(len(states)):
            selected = np.flatnonzero(present[row]); indices[row,:len(selected)] = selected
        return torch.as_tensor(counts[None,None],device=device),torch.as_tensor(indices[None,None],device=device)
    partial,partial_indices = rows(1)
    full,full_indices = rows(2)
    # Inference's compute_q_blocks=False is insufficient for dK/dV in training.
    return BlockMask.from_kv_blocks(partial,partial_indices,full,full_indices,
        BLOCK_SIZE=block_size,mask_mod=mask_mod,seq_lengths=(layout.length,layout.length),compute_q_blocks=True)

"""Context parallel collectives and the Ref2VA distributed forward pass."""
import argparse
import os
import types
import torch
import torch.distributed as dist
from indoormem.runtime.gradient import gradient_checkpoint_forward
from indoormem.backbones.ref2va.dit import MINIMAX_H3_ADALN_MODALITY_NUM, _apply_rope, _sdpa_varlen_attention
def initialize_context_parallel(args: argparse.Namespace) -> tuple[int, int, torch.device]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for context-parallel inference")
    required_env = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    missing = [name for name in required_env if name not in os.environ]
    if missing:
        raise RuntimeError(
            "--context-parallel must be launched with torchrun; missing "
            + ", ".join(missing)
        )
    dist.init_process_group(backend="nccl", init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    if world_size < 2:
        raise RuntimeError("context-parallel inference requires at least two ranks")
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} is outside {torch.cuda.device_count()} visible GPUs"
        )
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    args.device = str(device)
    return rank, world_size, device

def _all_to_all_heads_to_sequence(qkv: torch.Tensor) -> torch.Tensor:
    """[local_S, H, 3, D] -> [global_S, H/world, 3, D]."""
    world_size = dist.get_world_size()
    local_sequence, num_heads, three, head_dim = qkv.shape
    if three != 3:
        raise ValueError(f"expected a QKV axis of length 3, got {three}")
    if num_heads % world_size:
        raise ValueError(
            f"attention heads ({num_heads}) must be divisible by world size "
            f"({world_size})"
        )
    heads_per_rank = num_heads // world_size
    send = (
        qkv.reshape(
            local_sequence,
            world_size,
            heads_per_rank,
            three,
            head_dim,
        )
        .permute(1, 0, 2, 3, 4)
        .contiguous()
    )
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send)
    return received.reshape(
        world_size * local_sequence,
        heads_per_rank,
        three,
        head_dim,
    )

def _all_to_all_sequence_to_heads(output: torch.Tensor) -> torch.Tensor:
    """[global_S, H/world, D] -> [local_S, H, D]."""
    world_size = dist.get_world_size()
    global_sequence, heads_per_rank, head_dim = output.shape
    if global_sequence % world_size:
        raise ValueError(
            f"global sequence length {global_sequence} is not divisible by "
            f"world size {world_size}"
        )
    local_sequence = global_sequence // world_size
    send = output.reshape(
        world_size,
        local_sequence,
        heads_per_rank,
        head_dim,
    ).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send)
    return (
        received.permute(1, 0, 2, 3)
        .reshape(local_sequence, world_size * heads_per_rank, head_dim)
        .contiguous()
    )

def _gather_sequence_rows(local_rows: torch.Tensor) -> torch.Tensor:
    gathered = [torch.empty_like(local_rows) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local_rows.contiguous())
    return torch.cat(gathered, dim=0)

def minimax_h3_context_parallel_attention_forward(
    self,
    x,
    *,
    rope_freqs,
    cu_seqlens,
    max_seqlen=None,
):
    del max_seqlen
    local_sequence = x.shape[0]
    qkv = self.qkv_proj(x)
    qkv = qkv.view(local_sequence, self.num_heads, 3, self.head_dim)
    q = self.q_norm(qkv[:, :, 0, :])
    k = self.k_norm(qkv[:, :, 1, :])
    v = qkv[:, :, 2, :]
    if rope_freqs is not None:
        q = _apply_rope(q, rope_freqs)
        k = _apply_rope(k, rope_freqs)

    qkv_full = _all_to_all_heads_to_sequence(torch.stack((q, k, v), dim=2))
    q_full, k_full, v_full = qkv_full.unbind(dim=2)
    output_full = _sdpa_varlen_attention(
        q_full,
        k_full,
        v_full,
        cu_seqlens=cu_seqlens,
        softmax_scale=self.softmax_scale,
    )
    output = _all_to_all_sequence_to_heads(output_full)
    output = output.reshape(local_sequence, self.num_heads * self.head_dim)
    return self.out_proj(output)

def minimax_h3_context_parallel_dit_forward(
    self,
    x,
    audio_x,
    img_position_ids,
    unique_timesteps,
    inverse_indices,
    update_mask,
    token_tags,
    prompt_embeds,
    img_pos_info,
    audio_pos_info,
    text_pos_info,
    img_pos_for_infer_output_info,
    packed_seq_params,
    refiner_packed_seq_params,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    update_audio_mask=None,
    skip_mask_out_condition=False,
):
    inverse_indices = inverse_indices.view(-1).to(torch.long)
    token_tags = token_tags.view(-1).to(torch.long)
    img_pos = img_pos_info["position_ids"].view(-1).to(torch.long)
    audio_pos = audio_pos_info["position_ids"].view(-1).to(torch.long)
    text_pos = text_pos_info["position_ids"].view(-1).to(torch.long)
    infer_out_pos = (
        img_pos_for_infer_output_info["position_ids"].view(-1).to(torch.long)
    )

    cu_seqlens = packed_seq_params["cu_seqlens_q"].to(torch.int32)
    max_seqlen = int(packed_seq_params["max_seqlen_q"])
    refiner_cu = refiner_packed_seq_params["cu_seqlens_q"].to(torch.int32)
    refiner_max = int(refiner_packed_seq_params["max_seqlen_q"])

    if x.dim() != 3 or x.shape[0] != 1:
        raise ValueError(f"x must be [1, S, C], got {list(x.shape)}")
    seq_len = int(x.shape[1])
    device = x.device
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    if seq_len % world_size:
        raise ValueError(
            f"packed sequence length {seq_len} is not divisible by world size "
            f"{world_size}"
        )
    if self.num_attention_heads % world_size:
        raise ValueError(
            f"attention heads {self.num_attention_heads} are not divisible by "
            f"world size {world_size}"
        )

    rope_freqs = self.rope(img_position_ids).to(device)
    decoder_input, t_emb = self._embed(
        x=x,
        audio_x=audio_x,
        text_embeddings_selected=prompt_embeds,
        unique_timesteps=unique_timesteps.view(-1).to(device),
        img_pos=img_pos.to(device),
        audio_pos=audio_pos.to(device),
        text_pos=text_pos.to(device),
        refiner_cu_seqlens=refiner_cu.to(device),
        refiner_max_seqlen=refiner_max,
        seq_len=seq_len,
        device=device,
    )
    combined_indices = (
        inverse_indices * MINIMAX_H3_ADALN_MODALITY_NUM
        + token_tags.clamp(min=0)
    ).to(device)
    inverse_indices = inverse_indices.to(device)
    cu_seqlens = cu_seqlens.to(device)

    local_sequence = seq_len // world_size
    local_slice = slice(rank * local_sequence, (rank + 1) * local_sequence)
    hidden = decoder_input[local_slice].contiguous()
    local_combined_indices = combined_indices[local_slice].contiguous()
    local_inverse_indices = inverse_indices[local_slice].contiguous()
    local_rope_freqs = rope_freqs[local_slice].contiguous()
    del decoder_input, combined_indices, inverse_indices, rope_freqs

    for block in self.blocks:
        hidden = gradient_checkpoint_forward(
            block,
            use_gradient_checkpointing,
            use_gradient_checkpointing_offload,
            hidden,
            t_emb=t_emb,
            combined_indices=local_combined_indices,
            rope_freqs=local_rope_freqs,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )

    local_video_logits, local_audio_logits = self.final_layer(
        hidden,
        t_emb=t_emb,
        inverse_indices=local_inverse_indices,
    )
    video_logits = _gather_sequence_rows(local_video_logits)
    audio_logits = _gather_sequence_rows(local_audio_logits)

    video_logits = video_logits.index_select(0, infer_out_pos.to(device))
    audio_logits = audio_logits.index_select(0, audio_pos.to(device))
    if not skip_mask_out_condition:
        update_mask = update_mask.view(-1).to(device)
        if update_mask.shape[0] != video_logits.shape[0]:
            raise ValueError(
                f"update_mask length mismatch: {update_mask.shape[0]} != "
                f"{video_logits.shape[0]}"
            )
        video_logits = video_logits * update_mask.unsqueeze(-1)
        if update_audio_mask is not None:
            audio_logits = (
                audio_logits * update_audio_mask.view(-1).to(device).unsqueeze(-1)
            )
    return video_logits, audio_logits

def enable_minimax_h3_context_parallel(dit: torch.nn.Module) -> None:
    world_size = dist.get_world_size()
    if dit.num_attention_heads % world_size:
        raise ValueError(
            f"MiniMax-H3 attention heads ({dit.num_attention_heads}) must be "
            f"divisible by world size ({world_size})"
        )
    for block in dit.blocks:
        block.attn.forward = types.MethodType(
            minimax_h3_context_parallel_attention_forward,
            block.attn,
        )
    dit.forward = types.MethodType(minimax_h3_context_parallel_dit_forward, dit)
    if dist.get_rank() == 0:
        print(
            f"enabled MiniMax-H3 Ulysses context parallelism across "
            f"{world_size} ranks",
            flush=True,
        )

"""Inference-only, clip-scoped caches; the original entry points are unchanged."""
from collections import Counter
from types import MethodType

import torch


def tensor_key(value):
    # Keep the source tensors alive in cache entries. Include the version so an
    # in-place change cannot silently reuse an old result. Storage-based keys
    # also recognize the fresh, identical CP slice views made on every step.
    return (value.data_ptr(), value._version, tuple(value.shape), value.stride(),
            value.dtype, value.device)


class StaticClipCache:
    def __init__(self, verify=False):
        self.verify = verify
        self.entries = {}
        self.counts = Counter()
        self.patches = []

    def clear(self):
        self.entries.clear()

    def cached(self, kind, key, sources, compute):
        key = (kind, key)
        if key not in self.entries:
            result = compute()
            self.entries[key] = (sources, result)
            self.counts[kind + "_misses"] += 1
            return result
        self.counts[kind + "_hits"] += 1
        result = self.entries[key][1]
        if self.verify:
            expected = compute()
            actual_values = result if isinstance(result, tuple) else (result,)
            expected_values = expected if isinstance(expected, tuple) else (expected,)
            if not all(torch.equal(a, b) if torch.is_tensor(a) else a == b
                       for a, b in zip(actual_values, expected_values)):
                raise RuntimeError(f"Static cache verification failed: {kind}")
            self.counts[kind + "_verified"] += 1
        return result

    def replace(self, obj, name, function):
        self.patches.append((obj, name, getattr(obj, name)))
        setattr(obj, name, MethodType(function, obj))

    def restore(self):
        for obj, name, original in reversed(self.patches):
            setattr(obj, name, original)
        self.patches.clear()
        self.clear()

    def apply_rope(self, x, freqs):
        from indoormem.backbones.ref2va.dit import _rotate_half

        cos, sin = self.cached("rope_trig", (tensor_key(freqs), x.dtype), (freqs,),
            lambda: (torch.cos(freqs).to(x.dtype).unsqueeze(1),
                     torch.sin(freqs).to(x.dtype).unsqueeze(1)))
        dim = freqs.shape[-1]
        rot, tail = x[..., :dim], x[..., dim:]
        # Keep the original dtype, operation order, and unfused arithmetic.
        rot = (rot * cos) + (_rotate_half(rot) * sin)
        return torch.cat((rot, tail), dim=-1)

    def sequence_length(self, cu_seqlens):
        return self.cached("sequence_length", tensor_key(cu_seqlens), (cu_seqlens,),
                           lambda: int(cu_seqlens[-1]))

    def install(self, dit, *, context_parallel=False, attention_mode="relevance"):
        cache = self
        original_rope = dit.rope.forward

        def rope_forward(module, positions):
            return cache.cached("rope_freqs", tensor_key(positions), (positions,),
                                lambda: original_rope(positions))

        def embed(module, *, x, audio_x, text_embeddings_selected, unique_timesteps,
                  img_pos, audio_pos, text_pos, refiner_cu_seqlens, refiner_max_seqlen,
                  seq_len, device):
            if torch.is_grad_enabled():
                raise RuntimeError("Static Ref2VA caches require torch.no_grad() inference")
            dtype = text_embeddings_selected.dtype
            x_rows = x.view(-1, x.shape[-1]).index_select(0, img_pos).to(dtype)
            video_embed = module.video_patch_proj(x_rows)
            audio_rows = audio_x.view(-1, audio_x.shape[-1]).index_select(0, audio_pos).to(dtype)
            audio_embed = module.audio_patch_proj(audio_rows)

            def refine():
                # model_fn_minimax_h3 constructs exactly this layout on every
                # step. Check it on a miss, instead of copying it to CPU 50x.
                length = text_embeddings_selected.shape[0]
                if (refiner_max_seqlen != length or
                        refiner_cu_seqlens.tolist() != [0, length, length]):
                    raise ValueError("Unexpected H3 text-refiner layout")
                rows = text_embeddings_selected.to(device=device)
                projected = module.condition_proj(rows)
                return module.token_refiner(projected, cu_seqlens=refiner_cu_seqlens,
                                            max_seqlen=refiner_max_seqlen)

            text_embed = cache.cached("text_refiner",
                (tensor_key(text_embeddings_selected), refiner_max_seqlen, str(device)),
                (text_embeddings_selected,), refine)
            # Only the text branch is cached: video/audio rows and time
            # embeddings change each step and retain their original execution.
            embeddings = torch.zeros((seq_len, module.hidden_size), device=device, dtype=dtype)
            embeddings.index_add_(0, text_pos, text_embed.to(dtype)[:text_pos.shape[0]])
            embeddings.index_add_(0, img_pos, video_embed.to(dtype)[:img_pos.shape[0]])
            embeddings.index_add_(0, audio_pos, audio_embed.to(dtype)[:audio_pos.shape[0]])
            t_emb = module.time_embedder(unique_timesteps, dtype=dtype)
            return embeddings, t_emb

        self.replace(dit.rope, "forward", rope_forward)
        self.replace(dit, "_embed", embed)
        if context_parallel and attention_mode == "relevance":
            for block in dit.blocks:
                self.replace(block.attn, "forward", self.masked_attention_forward())

    def masked_attention_forward(self):
        cache = self

        def forward(attn, x, *, rope_freqs, cu_seqlens, max_seqlen=None, block_mask=None):
            import indoormem.runtime.context_parallel as cp

            mask = block_mask if block_mask is not None else getattr(attn, "_exploration_mask", None)
            if mask is None:
                raise RuntimeError("Context-parallel attention requires the training relevance mask")
            if (getattr(attn, "_exploration_world_rope", False) or
                    getattr(attn, "_exploration_world_gate_rope", False)):
                raise ValueError("Fast floorplan attention does not support World RoPE")
            local_length = x.shape[0]
            qkv = attn.qkv_proj(x).view(local_length, attn.num_heads, 3, attn.head_dim)
            q, k, v = attn.q_norm(qkv[:, :, 0]), attn.k_norm(qkv[:, :, 1]), qkv[:, :, 2]
            if rope_freqs is not None:
                q, k = cache.apply_rope(q, rope_freqs), cache.apply_rope(k, rope_freqs)
            q, k, v = cp.base._all_to_all_heads_to_sequence(torch.stack((q, k, v), dim=2)).unbind(2)
            if q.shape[0] != cache.sequence_length(cu_seqlens):
                raise ValueError("Global attention sequence differs from the packed training mask")
            output = cp.flex_attention_forward(
                *(value.transpose(0, 1).unsqueeze(0).contiguous() for value in (q, k, v)),
                mask, attn.softmax_scale,
            ).squeeze(0).transpose(0, 1).contiguous()
            output = cp.base._all_to_all_sequence_to_heads(output)
            return attn.out_proj(output.reshape(local_length, attn.num_heads * attn.head_dim))

        return forward


class PersistentInference:
    """Reuse one pipeline/LoRA per rank while calling the existing causal loop.

    The three entry-module overrides are scoped to this context. No class-level
    patch, on-disk edit, weight fusion, RNG change, or attention-kernel change.
    """

    def __init__(self, entry, *, static_cache=True, verify=False):
        self.entry = entry
        self.cache = StaticClipCache(verify) if static_cache else None
        self.pipe = self.lora = self.signature = None
        self.pipeline_loads = self.lora_loads = self.clips = 0
        self.originals = {}

    def __enter__(self):
        for name in ("load_pipeline", "load_inference_lora", "set_lora_scale"):
            self.originals[name] = getattr(self.entry, name)
            setattr(self.entry, name, getattr(self, name))
        return self

    def load_pipeline(self, args):
        signature = tuple(str(getattr(args, name)) for name in (
            "model_root", "lora_checkpoint", "device", "world_size", "vram_management",
            "vram_reserve_gb", "attention_mode", "world_rope", "world_gate_rope"))
        if self.signature is not None and signature != self.signature:
            raise ValueError("Model/device configuration changed inside a persistent worker")
        if self.pipe is None:
            self.pipe = self.originals["load_pipeline"](args)
            self.signature = signature
            self.pipeline_loads += 1
            if self.cache is not None:
                self.cache.install(self.pipe.dit, context_parallel=args.world_size > 1,
                                   attention_mode=args.attention_mode)
        return self.pipe

    def load_inference_lora(self, pipe, args):
        self.load_pipeline(args)  # Also validate the model identity on reuse.
        if pipe is not self.pipe:
            raise ValueError("LoRA requested for an unexpected pipeline")
        if self.lora is None:
            self.lora = self.originals["load_inference_lora"](pipe, args)
            self.lora_loads += 1
        return self.lora

    def set_lora_scale(self, pipe, state, scale):
        # Every clip, including a new scene's 0.5 -> 0.25 transition, must
        # invalidate both CFG branches before any weights or inputs change.
        self.clear_clip()
        self.originals["set_lora_scale"](pipe, state, scale)
        self.clips += 1

    def clear_clip(self):
        if self.cache is not None:
            self.cache.clear()

    def statistics(self):
        return dict(pipeline_loads=self.pipeline_loads, lora_loads=self.lora_loads,
                    clips=self.clips, cache=dict(self.cache.counts) if self.cache else {})

    def __exit__(self, *exc):
        for name, original in self.originals.items():
            setattr(self.entry, name, original)
        if self.cache is not None:
            self.cache.restore()
        self.pipe = self.lora = None

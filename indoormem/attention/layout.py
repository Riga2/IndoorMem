"""Opt-in H3 target-video -> memory-image FlexAttention gating.

No global attention backend changes. Qwen/token-refiner attention is untouched.
Block metadata is constructed at block resolution, never as an S-by-S tensor.
PyTorch API: https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
import re
import time
import types

import numpy as np
import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention


MASK_SHAPE = (72, 8, 15, 26)
PATCHES = 390
_compiled_flex = None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RelevanceBundle:
    def __init__(self, path, retrieval_path, mode="relevance", picture1_path=None):
        self.path = Path(path).resolve()
        self.retrieval_path = Path(retrieval_path).resolve()
        self.mode = mode
        if mode not in ("relevance", "all-allow"):
            raise ValueError(f"unknown mask mode: {mode}")
        with np.load(self.path, allow_pickle=False) as data:
            self.mask = data["mask"].copy()
            self.ids = data["memory_ids"].tolist()
            self.valid = data["slot_valid"].copy()
            self.global_ids = data["memory_global_frame_indices"].copy()
            self.spans = data["latent_frame_spans"].copy()
            self.target_global_ids = data["target_global_frame_indices"].copy()
        if self.mask.shape != MASK_SHAPE or self.mask.dtype != np.bool_:
            raise ValueError("memory mask must be bool [72,8,15,26]")
        if self.valid.shape != (8,) or self.valid.dtype != np.bool_ or len(self.ids) != 8 or self.global_ids.shape != (8,):
            raise ValueError("invalid memory slot metadata")
        if self.mask[:, ~self.valid].any() or any(self.ids[i] or self.global_ids[i] != -1 for i in np.flatnonzero(~self.valid)):
            raise ValueError("padding slots must be empty and entirely False")
        valid_ids = [self.ids[i] for i in np.flatnonzero(self.valid)]
        if any(not x for x in valid_ids) or len(set(valid_ids)) != len(valid_ids):
            raise ValueError("valid memory IDs must be nonempty and unique")
        expected_spans = [(s+a, min(s+b, 243)) for s in range(0, 243, 17)
                          for a, b in ((0,1), (1,5), (5,9), (9,13), (13,17)) if s+a < 243]
        if not np.array_equal(self.spans, expected_spans) or self.target_global_ids.shape != (243,):
            raise ValueError("mask does not use the supported H3 243 -> 72 temporal bins")
        self.metadata = json.loads(self.path.with_name("metadata.json").read_text())
        manifest = json.loads((self.path.parent.parent / "manifest.json").read_text())
        expected_axes = ["target_latent_time", "memory_slot", "memory_patch_y", "memory_patch_x"]
        if manifest.get("axes") != expected_axes or manifest.get("fixed_first_frame_included") is not False:
            raise ValueError("mask axis/fixed-first-frame contract mismatch")
        self.digest = sha256(self.path)
        if self.metadata["mask_sha256"] != self.digest:
            raise ValueError("mask SHA256 differs from precomputation metadata")
        self.retrieval = json.loads(self.retrieval_path.read_text())
        if self.retrieval["source"]["query_clip_index"] != self.metadata["query_clip_index"]:
            raise ValueError("retrieval query clip does not match the relevance mask")
        indices_path = (self.retrieval_path.parent / self.retrieval["source"]["indices_json"]).resolve()
        indices = json.loads(indices_path.read_text())
        for field in ("source_floorplan", "source_trajectory"):
            expected = Path(manifest[field]).resolve()
            actual = (indices_path.parent / indices[field]).resolve()
            if actual != expected:
                raise ValueError(f"mask/retrieval {field} mismatch")
            if sha256(actual) != manifest["source_sha256"][manifest[field]]:
                raise ValueError(f"precomputation source SHA256 changed: {actual}")
        self.precompute_settings = manifest["settings"]
        self.path_to_slot = {}
        for record in self.retrieval["retrieved_memory_frames"]:
            memory_id = record["memory_id"]
            if memory_id not in valid_ids:
                raise ValueError(f"retrieved memory is absent from mask: {memory_id}")
            slot = self.ids.index(memory_id)
            if record["global_frame_index"] != int(self.global_ids[slot]):
                raise ValueError(f"memory global index mismatch: {memory_id}")
            image_path = (self.retrieval_path.parent / record["copied_image_path"]).resolve()
            if image_path in self.path_to_slot or slot in self.path_to_slot.values():
                raise ValueError("duplicate retrieval path/slot")
            self.path_to_slot[image_path] = slot
        if set(self.path_to_slot.values()) != set(np.flatnonzero(self.valid)):
            raise ValueError("retrieval must contain exactly the valid mask memories, with no truncation")
        fixed = self.retrieval["fixed_last_frame"]["record"]["global_frame_index"]
        if not np.array_equal(self.target_global_ids, np.arange(int(fixed), int(fixed) + 243)):
            raise ValueError("mask starts at a different target/fixed frame")
        self.picture_slots = None
        self.picture1_mask = None
        self.picture1_report = None
        if picture1_path is not None:
            self._load_picture1(picture1_path, indices_path, manifest)

    def _load_picture1(self, path, indices_path, memory_manifest):
        path = Path(path).resolve()
        metadata = json.loads(path.with_name("metadata.json").read_text())
        fixed = self.retrieval["fixed_last_frame"]
        expected = {
            "schema": "increboundary_picture1_relevance/v1",
            "shape": [72, 15, 26], "dtype": "bool",
            "axes": ["target_latent_time", "picture1_patch_y", "picture1_patch_x"],
            "query_clip_index": self.metadata["query_clip_index"],
            "picture1_global_frame_index": fixed["record"]["global_frame_index"],
            "picture1_memory_id": fixed["record"]["memory_id"],
            "memory_mask_sha256": self.digest,
            "memory_manifest_sha256": sha256(self.path.parent.parent / "manifest.json"),
            "indices_sha256": sha256(indices_path),
            "source_sha256": memory_manifest["source_sha256"],
            "geometry_generator_sha256": memory_manifest["generator_sha256"],
            "settings": self.precompute_settings,
            "first_latent_policy": "geometry", "first_latent_forced_all_allow": False,
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(f"Picture 1 relevance metadata mismatch: {key}")
        digest = sha256(path)
        if digest != metadata["mask_sha256"]:
            raise ValueError("Picture 1 mask SHA256 differs from metadata")
        with np.load(path, allow_pickle=False) as data:
            mask = data["mask"].copy()
            if mask.shape != (72,15,26) or mask.dtype != np.bool_:
                raise ValueError("Picture 1 mask must be bool [72,15,26]")
            if int(data["picture1_global_frame_index"].item()) != expected["picture1_global_frame_index"] or data["picture1_memory_id"].item() != expected["picture1_memory_id"]:
                raise ValueError("Picture 1 NPZ identity differs from the actual fixed frame")
            if not np.array_equal(data["latent_frame_spans"], self.spans) or not np.array_equal(data["target_global_frame_indices"], self.target_global_ids):
                raise ValueError("Picture 1 temporal mapping differs from the memory mask")
        self.picture1_mask = mask
        self.picture1_source = (self.retrieval_path.parent / fixed["copied_image_path"]).resolve()
        self.picture1_report = {
            "npz": str(path), "sha256": digest, "shape": list(mask.shape),
            "memory_id": expected["picture1_memory_id"], "global_frame_index": expected["picture1_global_frame_index"],
            "source_image": str(self.picture1_source), "first_latent_policy": "geometry",
            "first_latent_forced_all_allow": False, "first_latent_allowed_patches": int(mask[0].sum()),
            "allowed_fraction": float(mask.mean()),
        }

    def validate_reference_clip(self, video_path):
        # A named clip must agree; generic filenames still require the caller to select the right video.
        match = re.search(r"(?:^|_)clip_(\d+)(?:_|$)", Path(video_path).stem)
        if match and int(match[1]) != self.metadata["query_clip_index"]:
            raise ValueError("reference video clip does not match the relevance mask query clip")

    def align_sources(self, sources, first_source=None):
        paths = [Path(p).resolve() for p in sources]
        if len(set(paths)) != len(paths) or set(paths) != set(self.path_to_slot):
            raise ValueError("actual shuffled memory images do not match retrieval/mask")
        if self.picture1_mask is not None and (first_source is None or Path(first_source).resolve() != self.picture1_source):
            raise ValueError("actual Picture 1 image does not match retrieval/mask")
        self.picture_slots = [self.path_to_slot[p] for p in paths]

    def report(self):
        return {"npz": str(self.path), "sha256": self.digest, "mode": self.mode,
                "shape": list(self.mask.shape), "precompute_settings": self.precompute_settings,
                "query_clip_index": self.metadata["query_clip_index"],
                "npz_slots_in_picture_order": self.picture_slots,
                "memory_ids_in_picture_order": None if self.picture_slots is None else [self.ids[i] for i in self.picture_slots],
                "scope": "target video queries -> Picture 1 AND memory image keys" if self.picture1_mask is not None else "target video queries -> memory image keys ONLY",
                "fixed_first_frame_masked": self.picture1_mask is not None,
                "picture1": self.picture1_report,
                "reference_mask_shape": [72, 9 if self.picture1_mask is not None else 8, 15, 26],
                "reference_slots_in_picture_order": None if self.picture_slots is None else
                    ([0] + [s + 1 for s in self.picture_slots] if self.picture1_mask is not None else self.picture_slots),
                "indirect_paths_blocked": False}


@dataclass
class AttentionLayout:
    query_time: np.ndarray
    memory_key: np.ndarray
    segment: np.ndarray
    relevance: np.ndarray
    boundaries: tuple

    @property
    def length(self):
        return len(self.query_time)

    def dense(self, q=None, k=None):
        """Small oracle for tests/edge tiles, never call without indices at H3 scale."""
        if q is None and self.length > 4096:
            raise ValueError("refusing to materialize a full H3 attention matrix")
        q = np.arange(self.length) if q is None else np.asarray(q)
        k = np.arange(self.length) if k is None else np.asarray(k)
        qt, mk = self.query_time[q, None], self.memory_key[None, k]
        return ((self.segment[q, None] == self.segment[None, k])
                & ((qt < 0) | (mk < 0) | self.relevance[qt.clip(min=0), mk.clip(min=0)]))

    def block_states(self, block_size=128):
        """0 = empty, 1 = partial, 2 = full. O((S/block_size)^2) storage."""
        n = (self.length + block_size - 1) // block_size
        starts = np.arange(n) * block_size
        ends = np.minimum(starts + block_size, self.length)
        states = np.zeros((n, n), dtype=np.int8)
        for start, end in zip(self.boundaries[:-1], self.boundaries[1:]):
            overlap = (starts < end) & (ends > start)
            inside = (starts >= start) & (ends <= end) & (ends - starts == block_size)
            states[np.ix_(overlap, overlap)] = 1
            states[np.ix_(inside, inside)] = 2
        q_blocks = np.unique(np.flatnonzero(self.query_time >= 0) // block_size)
        k_blocks = np.unique(np.flatnonzero(self.memory_key >= 0) // block_size)
        for qb in q_blocks:
            q_values = self.query_time[starts[qb]:ends[qb]]
            times = np.unique(q_values[q_values >= 0])
            for kb in k_blocks:
                if states[qb, kb] == 0:
                    continue
                # Rare segment-boundary tiles: exact small oracle handles mixed owners.
                if states[qb, kb] == 1:
                    tile = self.dense(np.arange(starts[qb], ends[qb]), np.arange(starts[kb], ends[kb]))
                    states[qb, kb] = 1 if tile.any() else 0
                    continue
                k_values = self.memory_key[starts[kb]:ends[kb]]
                allowed = self.relevance[np.ix_(times, k_values[k_values >= 0])]
                if allowed.all():
                    continue
                if allowed.any() or (q_values < 0).any() or (k_values < 0).any():
                    states[qb, kb] = 1
                else:
                    states[qb, kb] = 0
        return states

    def make_block_mask(self, device, block_size=128):
        states = self.block_states(block_size)
        qt = torch.as_tensor(self.query_time, device=device)
        mk = torch.as_tensor(self.memory_key, device=device)
        owners = torch.as_tensor(self.segment, device=device)
        allowed = torch.as_tensor(self.relevance, device=device)
        length = self.length

        def mask_mod(batch, head, q_idx, kv_idx):
            q = q_idx.clamp(0, length - 1)
            k = kv_idx.clamp(0, length - 1)
            t, memory = qt[q], mk[k]
            return ((q_idx < length) & (kv_idx < length) & (owners[q] == owners[k])
                    & ((t < 0) | (memory < 0) | allowed[t.clamp(min=0), memory.clamp(min=0)]))

        def rows_for(state):
            present = states == state
            counts = present.sum(-1).astype(np.int32)
            indices = np.zeros(states.shape, dtype=np.int32)
            for row in range(len(states)):
                selected = np.flatnonzero(present[row])
                indices[row, :len(selected)] = selected
            return (torch.as_tensor(counts[None, None], device=device),
                    torch.as_tensor(indices[None, None], device=device))

        counts, indices = rows_for(1)
        full_counts, full_indices = rows_for(2)
        block_mask = BlockMask.from_kv_blocks(
            counts, indices, full_counts, full_indices, BLOCK_SIZE=block_size,
            mask_mod=mask_mod, seq_lengths=(length, length), compute_q_blocks=False,
        )
        stats = {"sequence_length": length, "block_size": block_size,
                 "empty_blocks": int((states == 0).sum()), "partial_blocks": int((states == 1).sum()),
                 "full_blocks": int((states == 2).sum()), "dense_mask_materialized": False}
        return block_mask, stats


def layout_from_packed(bundle, packed, video_shape, ref_blocks):
    if bundle.picture_slots is None:
        raise ValueError("memory sources were not aligned before packing")
    if tuple(video_shape) != (1, 24, 72, 30, 52):
        raise ValueError(f"expected target latent [1,24,72,30,52], got {video_shape}")
    kinds = [b["kind"] for b in ref_blocks]
    if kinds != ["image"] * (1 + len(bundle.picture_slots)) + ["video"]:
        raise ValueError(f"unsupported reference layout: {kinds}")
    seq_len = int(packed["seq_len"])
    boundaries = tuple(int(v) for v in packed["cu_seqlens"].tolist())
    if boundaries[0] != 0 or boundaries[-1] != seq_len or any(b < a for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("invalid packed segment boundaries")
    image_positions = packed["img_pos"].detach().cpu().numpy()
    picture1_mask = getattr(bundle, "picture1_mask", None)
    slot_offset = int(picture1_mask is not None)
    if picture1_mask is not None and (picture1_mask.shape != (72,15,26) or picture1_mask.dtype != np.bool_):
        raise ValueError("Picture 1 mask must be bool [72,15,26]")
    qtime = np.full(seq_len, -1, dtype=np.int64)
    memory_key = np.full(seq_len, -1, dtype=np.int64)
    cursor = 0
    for index, block in enumerate(ref_blocks):
        t, h, w = (int(block[k]) for k in ("latent_t", "latent_h", "latent_w"))
        count = t * (h // 2) * (w // 2)
        if block["kind"] == "image":
            if (t, h, w) != (1, 30, 52):
                raise ValueError(f"reference picture has incompatible latent/token grid: {(t,h,w)}")
            if index > 0:
                memory_key[image_positions[cursor:cursor+count]] = (bundle.picture_slots[index-1] + slot_offset) * PATCHES + np.arange(PATCHES)
            elif picture1_mask is not None:
                memory_key[image_positions[cursor:cursor+count]] = np.arange(PATCHES)
        cursor += count
    if len(image_positions) != cursor + 72 * PATCHES:
        raise ValueError("packed reference/target visual token counts disagree")
    target_positions = image_positions[cursor:]
    qtime[target_positions] = np.repeat(np.arange(72), PATCHES)
    segment = np.empty(seq_len, dtype=np.int64)
    for owner, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        segment[start:end] = owner
    if not np.all(segment[target_positions] == 0) or not np.all(segment[memory_key >= 0] == 0):
        raise ValueError("target/memory tokens must belong to the first packed sample")
    masks = bundle.mask if picture1_mask is None else np.concatenate((picture1_mask[:, None], bundle.mask), axis=1)
    relevance = masks.reshape(72, -1).copy()
    if bundle.mode == "all-allow":
        relevance[:] = True
    return AttentionLayout(qtime, memory_key, segment, relevance, boundaries)


def run_flex(q, k, v, block_mask, scale):
    global _compiled_flex
    if q.device.type != "cuda":
        raise RuntimeError("masked H3 attention requires CUDA FlexAttention; no silent fallback")
    if _compiled_flex is None:
        _compiled_flex = torch.compile(flex_attention, dynamic=False, fullgraph=True)
    return _compiled_flex(q, k, v, block_mask=block_mask, scale=scale)


class MemoryFlexController:
    def __init__(self, bundle, context_parallel=False, cp_module=None):
        self.bundle = bundle
        self.context_parallel = context_parallel
        self.cp_module = cp_module
        self.layouts = {}
        self.active = None
        self.attention_calls = 0
        self.layout_reports = []
        self.patched = False

    def report(self):
        return {**self.bundle.report(), "context_parallel": self.context_parallel,
                "attention_calls": self.attention_calls, "layouts": self.layout_reports}

    def install(self, pipe):
        # Instance-only hooks; original core attention/model/pipeline files remain unchanged.
        builder = next(u for u in pipe.units if type(u).__name__ == "MiniMaxH3Unit_PackedSequenceBuilder")
        original_process = builder.process
        process_signature = inspect.signature(original_process)

        def process(*args, **kwargs):
            bound = process_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            result = original_process(*args, **kwargs)
            layout = layout_from_packed(self.bundle, result["packed"],
                                        bound.arguments["video_latents"].shape, bound.arguments["ref_blocks"])
            self.layouts[id(result["packed"])] = [layout, None]
            return result

        builder.process = process
        original_model_fn = pipe.model_fn
        model_signature = inspect.signature(original_model_fn)

        def model_fn(*args, **kwargs):
            bound = model_signature.bind(*args, **kwargs)
            packed = bound.arguments["packed"]
            if id(packed) not in self.layouts:
                raise RuntimeError("packed sequence was not validated for the memory mask")
            layout, cached = self.layouts[id(packed)]
            if cached is None:
                started = time.monotonic()
                device = bound.arguments["video_latents"].device
                block_mask, stats = layout.make_block_mask(device)
                stats["build_seconds"] = time.monotonic() - started
                cached = (layout, block_mask)
                self.layouts[id(packed)][1] = cached
                self.layout_reports.append(stats)
                print("memory FlexAttention layout: " + json.dumps(stats), flush=True)
            self.active = cached
            if not self.patched:
                self.patch_attention(bound.arguments["dit"])
                self.patched = True
            return original_model_fn(*args, **kwargs)

        pipe.model_fn = model_fn

    def patch_attention(self, dit):
        from indoormem.backbones.ref2va.dit import _apply_rope
        controller = self

        def forward(attn, x, *, rope_freqs, cu_seqlens, max_seqlen=None):
            layout, block_mask = controller.active
            local_length = x.shape[0]
            qkv = attn.qkv_proj(x).view(local_length, attn.num_heads, 3, attn.head_dim)
            q, k, v = attn.q_norm(qkv[:, :, 0]), attn.k_norm(qkv[:, :, 1]), qkv[:, :, 2]
            if rope_freqs is not None:
                q, k = _apply_rope(q, rope_freqs), _apply_rope(k, rope_freqs)
            if controller.context_parallel:
                q, k, v = controller.cp_module._all_to_all_heads_to_sequence(torch.stack((q, k, v), dim=2)).unbind(2)
            if q.shape[0] != layout.length or cu_seqlens.numel() != len(layout.boundaries):
                raise RuntimeError("attention sequence layout changed after mask construction")
            out = run_flex(*(t.transpose(0, 1).unsqueeze(0).contiguous() for t in (q, k, v)),
                           block_mask, attn.softmax_scale).squeeze(0).transpose(0, 1).contiguous()
            if controller.context_parallel:
                out = controller.cp_module._all_to_all_sequence_to_heads(out)
            controller.attention_calls += 1
            return attn.out_proj(out.reshape(local_length, attn.num_heads * attn.head_dim))

        for block in dit.blocks:
            block.attn.forward = types.MethodType(forward, block.attn)

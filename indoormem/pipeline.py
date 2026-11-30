#!/usr/bin/env python3
"""Causal four-clip exploration inference using the training memory and masks."""
from __future__ import annotations

from indoormem.paths import PROJECT_ROOT as PROJECT_ROOT_PATH, source_path, source_key, source_fingerprints
from indoormem.data.seeds import clip_generation_seed, clip_memory_shuffle_seed
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = PROJECT_ROOT_PATH

DATASET = (PROJECT_ROOT_PATH / 'data')
CAPTIONS = (PROJECT_ROOT_PATH / 'data/captions.json')
CHECKPOINT = PROJECT_ROOT_PATH / "models/indoormem/step-1000.safetensors"
WINDOWS = ((0, 243), (242, 485), (484, 727), (726, 969))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def door_relevance_cache(path, mode='strict'):
    """Preserve the existing separate paths for strict and motion masks."""
    if mode not in ('strict', 'motion'):
        raise ValueError('door relevance mode must be strict or motion')
    return path if mode == 'motion' else path.with_name(path.name + '_strict')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def freeze_jsonl(path, rows):
    value = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    if path.exists():
        if path.read_text() != value:
            raise ValueError(f"Frozen inputs changed; use a new --cache-dir: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(value)
    temporary.replace(path)


def is_primary():
    return int(os.environ.get("RANK", "0")) == 0


def rank_zero(action):
    """Execute file mutations once and propagate completion/errors to all ranks."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return action()
    payload = [None, None]
    if dist.get_rank() == 0:
        try:
            payload[0] = action()
        except Exception as error:
            payload[1] = f"{type(error).__name__}: {error}"
    dist.broadcast_object_list(payload, src=0)
    if payload[1] is not None:
        raise RuntimeError(f"Primary rank failed: {payload[1]}")
    return payload[0]


def context_parallel_command(args):
    # Serialize parsed options, so the stage can appear anywhere in the user CLI
    # and prompt strings (including leading dashes) remain single arguments.
    forwarded = []
    for name, value in vars(args).items():
        if name in ("stage", "rank", "world_size") or value is None:
            continue
        option = name.replace("_", "-")
        if isinstance(value, bool):
            if value:
                forwarded.append(f"--{option}")
            elif name in ("vram_management", "tiled_vae", "save_frames"):
                forwarded.append(f"--no-{option}")
        else:
            for item in value if isinstance(value, list) else [value]:
                forwarded.append(f"--{option}={item}")
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            f"--nproc_per_node={args.num_gpus}", "--module", "indoormem.pipeline", "infer", *forwarded]


def make_windows(trajectory):
    from indoormem.data.windows import SCHEMA

    if trajectory["frame_start"] != 0 or trajectory["frame_count"] != 972 or trajectory["fps"] != 24:
        raise ValueError("Expected zero-based 972-frame trajectories at 24 FPS")
    for clip_index, (start, stop) in enumerate(WINDOWS):
        key = f'{trajectory["trajectory_key"]}/frames_{start:06d}_{stop:06d}'
        yield dict(
            {name: trajectory[name] for name in (
                "trajectory_key", "scene_id", "trajectory_id", "trajectory_dir", "rgb_dir",
                "camera_path", "camera_params", "camera_timeline", "fps")},
            schema=SCHEMA, split="test", sample_id=key, caption_key=key,
            clip_index=clip_index, target_start=start, target_stop=stop,
            target_frame_indices=list(range(start, stop)),
            target_rgb_filenames=[trajectory["rgb_filenames"][str(i)] for i in range(start, stop)],
            first_frame_index=start, target_duration_seconds=243 / 24,
            memory_candidate_indices=list(range(start)), memory_candidate_count=start,
            memory_policy="strictly_before_target_start",
        )


def baseline_runs(directory):
    """Read the recorded test set, including trajectories interrupted mid-run."""
    if directory is None:
        return {}
    runs = {}
    for path in sorted(directory.glob("*/*/run.json")):
        run = json.loads(path.read_text())
        key = path.parent.relative_to(directory).as_posix()
        if (run.get("schema") != "exploration.causal_inference.v1"
                or run["trajectory"]["trajectory_key"] != key):
            raise ValueError(f"Invalid baseline trajectory: {path}")
        sample_ids = {row["sample_id"] for row in make_windows(run["trajectory"])}
        references = run["references"]
        if (set(run["captions"]) != sample_ids or len(references) != len(sample_ids)
                or {row["sample_id"] for row in references} != sample_ids):
            raise ValueError(f"Baseline must record all four captions and reference lists: {path}")
        runs[key] = run
    if not runs:
        raise ValueError(f"No baseline run.json files found in {directory}")
    return runs


def prepare(args):
    from PIL import Image
    from indoormem.data.windows import index_trajectory, read_trajectory_list

    baseline = baseline_runs(args.baseline_output_dir)
    captions = ({key: value for run in baseline.values() for key, value in run["captions"].items()}
                if baseline else json.loads(args.captions.read_text()))
    keys = read_trajectory_list(args.dataset_root / "completed_trajectories.txt")
    if baseline:
        missing = set(baseline) - set(keys)
        if missing:
            raise ValueError(f"Baseline trajectories absent from dataset: {sorted(missing)}")
        keys = [key for key in keys if key in baseline]
    if args.trajectory_key:
        missing = set(args.trajectory_key) - set(keys)
        if missing:
            raise ValueError(f"Unknown trajectories: {sorted(missing)}")
        keys = [key for key in keys if key in args.trajectory_key]
    if args.limit_trajectories:
        keys = keys[:args.limit_trajectories]
    trajectories, samples = [], []
    for key in keys:
        trajectory = index_trajectory(args.dataset_root / "extracted", key, 972)
        trajectory["split"] = "test"
        if baseline and trajectory != baseline[key]["trajectory"]:
            raise ValueError(f"Dataset trajectory changed since baseline: {key}")
        directory = Path(trajectory["trajectory_dir"])
        for name in ("house.json", "render_metadata.json"):
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
        motion = args.door_motion_root / key / "door_motion.json"
        if not motion.is_file():
            raise FileNotFoundError(motion)
        controls = directory / "semantic_depth_reference/frames"
        marker = json.loads((controls.parent / "REFERENCE_COMPLETE.json").read_text())["signature"]
        if marker["frame_start"] != 0 or marker["frame_count"] < 969 or marker["fps"] != 24:
            raise ValueError(f"Reference video timeline mismatch: {key}")
        names = {path.name for path in controls.iterdir()}
        missing = {f"{i:06d}.png" for i in range(969)} - names
        if missing:
            raise FileNotFoundError(f"{key}: missing controls: {sorted(missing)[:3]}")
        with Image.open(controls / "000000.png") as image:
            if image.size != (832, 480):
                raise ValueError(f"Expected 832x480 control frames: {key}")
        for sample in make_windows(trajectory):
            caption = captions.get(sample["caption_key"])
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f'Missing/empty caption: {sample["caption_key"]}')
            samples.append(sample)
        trajectories.append(trajectory)
    scope = digest(keys)[:12]
    cache = door_relevance_cache(args.cache_dir / scope, args.door_relevance_mode)
    if is_primary():
        print(json.dumps(dict(trajectories=len(keys), clips=len(samples), windows=WINDOWS,
            output_frames_per_trajectory=969, omitted_frames=[969, 970, 971],
            first_lora_scale=args.first_lora_scale, later_lora_scale=args.later_lora_scale,
            reference_source=("generated PNG history only" if args.save_frames else
                              "generated RGB history in host memory only"),
            cache_dir=str(cache),
            baseline_cache_dirs=[str(path) for path in args.baseline_cache_dir or []]), indent=2), flush=True)
    return trajectories, samples, captions, cache


def precompute(args, trajectories, samples, cache):
    if args.baseline_cache_dir is not None:
        read_relevance(args, samples, cache)
        print(f"Reusing validated baseline memory/relevance cache: {args.baseline_cache_dir}", flush=True)
        return
    windows = cache / "windows"
    freeze_jsonl(windows / "trajectories.jsonl", trajectories)
    # Keep the training filename because both existing precompute tools require it.
    freeze_jsonl(windows / "train_samples.jsonl", samples)
    commands = [
        [sys.executable, "-m", "indoormem.memory.precompute",
         "--input-dir", str(windows), "--output-dir", str(cache / "memory"),
         "--door-motion-root", str(args.door_motion_root), "--camera-y-offset", "0.675",
         "--workers", str(args.workers), "--floor-weight", "0.5", "--query-anchors", "243",
         "--selection-policy", "coverage-first", "--min-support-improvement-gain", "0.001", "--resume"],
        [sys.executable, "-m", "indoormem.relevance.precompute",
         "--retrieval-dir", str(cache / "memory"), "--output-dir", str(cache / "relevance"),
         "--device", args.device, "--door-relevance-mode", args.door_relevance_mode, "--resume"],
    ]
    for command in commands:
        print("Running: " + " ".join(command), flush=True)
        subprocess.run(command, check=True, cwd=ROOT)


def reference_order(row, seed, initial_image=False):
    if row["clip_index"] == 0:
        return [0] if initial_image else []
    indices = list(row["retrieved_memory_indices"])
    start = row["target_start"]
    if (len(indices) != row["memory_count"] or len(indices) > 8
            or len(indices) != len(set(indices))
            or any(type(i) is not int or not 0 <= i < start for i in indices)):
        raise ValueError(f'Noncausal/invalid memory indices: {row["sample_id"]}')
    # Saved per-clip seeds survive case renames; older inputs keep name hashing.
    random.Random(clip_memory_shuffle_seed(row, seed)).shuffle(indices)
    return [start, *indices]


def read_relevance(args, samples, cache):
    import numpy as np
    from indoormem.data.conditioning import load_aligned_mask

    rows = []
    for directory in args.baseline_cache_dir or [cache]:
        path = directory / "relevance/memory_samples_with_relevance.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Run the precompute or all stage first: {path}")
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    by_id = {row["sample_id"]: row for row in rows}
    sample_ids = {row["sample_id"] for row in samples}
    valid_ids = (sample_ids <= set(by_id) if args.baseline_cache_dir else sample_ids == set(by_id))
    if len(by_id) != len(rows) or not valid_ids:
        raise ValueError("Relevance manifest does not match the selected windows")
    baseline = baseline_runs(args.baseline_output_dir)
    expected = {row["sample_id"]: row for run in baseline.values() for row in run["references"]}
    result = []
    for sample in samples:
        row = by_id[sample["sample_id"]]
        if any(row.get(key) != value for key, value in sample.items()):
            raise ValueError(f'Changed target window: {sample["sample_id"]}')
        references = reference_order(row, args.memory_seed, bool(getattr(args, "initial_image", None)))
        if getattr(args, "disable_memory", False):
            # Select P1 before loading RGB or aligning masks. Keep the original
            # manifest intact so its reference identities/checksums still verify.
            references = references[:1]
        if row["clip_index"] and not row["memory_count"] and not args.allow_empty_memory:
            raise ValueError(f'{row["sample_id"]}: training retrieval selected no memory; '
                             'use --allow-empty-memory to explicitly allow Picture 1 + Video 1 + text')
        with np.load(row['relevance_mask_path'], allow_pickle=False) as data:
            mode = str(data['door_relevance_mode']) if 'door_relevance_mode' in data else 'strict'
        if mode != args.door_relevance_mode:
            raise ValueError(f"Door relevance mode mismatch for {row['sample_id']}: "
                             f"cache={mode}, requested={args.door_relevance_mode}; precompute the selected mode")
        mask, slots, sha = load_aligned_mask(row, references)
        if baseline and expected[row["sample_id"]] != dict(
                sample_id=row["sample_id"], indices=references, mask_sha256=sha):
            raise ValueError(f'Memory selection/order or mask changed since baseline: {row["sample_id"]}')
        result.append((row, references, mask, slots, sha))
    return result


class TrainingAttention:
    """Apply training positions and attention mode to each CFG branch."""

    def __init__(self, model_fn, mask, count, device, picture1_rope=False, world_geometry=None,
                 world_gate_rope=False, attention_mode="relevance"):
        self.model_fn, self.mask, self.count, self.device = model_fn, mask, count, device
        self.picture1_rope = picture1_rope
        self.world_geometry = world_geometry
        self.world_gate_rope = world_gate_rope
        if attention_mode not in ("relevance", "full"):
            raise ValueError(f"Unsupported attention mode: {attention_mode}")
        if attention_mode == "full" and (world_geometry is not None or world_gate_rope):
            raise ValueError("World RoPE inference currently requires relevance attention")
        self.attention_mode = attention_mode
        if world_gate_rope and world_geometry is None:
            raise ValueError("Gated World RoPE requires World geometry")
        if world_geometry is not None and not picture1_rope:
            raise ValueError("World RoPE requires Picture 1 frame-zero alignment")
        self.cache = {}
        self.calls = 0

    def __call__(self, **kwargs):
        from indoormem.attention.masks import layout_from_cache, make_training_block_mask

        packed = kwargs["packed"]
        key = id(packed)
        if key not in self.cache:
            effective_packed = packed
            if self.picture1_rope:
                from indoormem.attention.picture1_rope import align_picture1_rope

                effective_packed = align_picture1_rope(packed, kwargs["video_latents"].shape, self.count)
            attention = None
            if self.attention_mode == "relevance":
                layout = layout_from_cache(effective_packed, kwargs["video_latents"].shape, self.mask, self.count)
                attention = make_training_block_mask(layout, self.device)
            # Keep packed alive, so positive/negative IDs cannot be accidentally reused.
            if self.world_geometry is not None:
                if self.world_gate_rope:
                    from indoormem.attention.world_gate_rope import pack_world_gate_context as pack_world_context
                else:
                    from indoormem.attention.world_rope import pack_world_context

                attention = pack_world_context(effective_packed, *self.world_geometry, attention)
            self.cache[key] = (packed, effective_packed, attention)
        kwargs["packed"] = self.cache[key][1]
        kwargs["joint_attention_mask"] = self.cache[key][2]
        self.calls += 1
        return self.model_fn(**kwargs)


def load_pipeline(args):
    import torch
    from indoormem.backbones.ref2va.pipeline import MiniMaxH3Pipeline
    from indoormem.backbones.ref2va.loading import local_model_configs

    if not torch.cuda.is_available() or torch.device(args.device).type != "cuda":
        raise RuntimeError("Inference requires a CUDA device")
    torch.cuda.set_device(args.device)
    configs, processor = local_model_configs(args)
    limit = None
    if args.vram_management:
        limit = torch.cuda.mem_get_info(args.device)[0] / 1024**3 - args.vram_reserve_gb
        if limit <= 0:
            raise RuntimeError("Insufficient free VRAM for the requested reserve")
    pipe = MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch.bfloat16, device=args.device,
        model_configs=configs, processor_config=processor, vram_limit=limit)
    pipe.dit = pipe.enable_lora_hot_loading(pipe.dit)
    if getattr(args, "world_gate_rope", False):
        from indoormem.attention.world_gate_rope import install_world_gate_rope

        blocks = install_world_gate_rope(pipe.dit)
        # Wrapped base weights may live on CPU; gates stay FP32 on the compute device.
        for block in pipe.dit.blocks:
            block.attn.world_gate.data = block.attn.world_gate.data.to(device=pipe.device, dtype=torch.float32)
            block.attn.world_gate.requires_grad_(False)
        if is_primary():
            print(f"Installed gated World RoPE on {blocks} joint attention blocks", flush=True)
    elif getattr(args, "world_rope", False):
        from indoormem.attention.world_rope import install_world_rope

        blocks = install_world_rope(pipe.dit)
        if is_primary():
            print(f"Installed World RoPE on {blocks} joint attention blocks", flush=True)
    if args.world_size > 1:
        if getattr(args, "attention_mode", "relevance") == "full":
            from indoormem.runtime.distributed import enable_minimax_h3_context_parallel as enable_context_parallel
        else:
            from indoormem.runtime.context_parallel import enable_context_parallel
        enable_context_parallel(pipe.dit)
    return pipe


def load_inference_lora(pipe, args):
    import torch
    from safetensors.torch import load_file

    if args.world_gate_rope:
        from indoormem.attention.world_gate_rope import restore_world_gates, validate_world_gate_checkpoint

        validate_world_gate_checkpoint(args.lora_checkpoint, expected_gate_count=len(pipe.dit.blocks))
    raw = load_file(str(args.lora_checkpoint), device="cpu")
    if args.world_gate_rope:
        restore_world_gates(pipe.dit, raw)
        # LoRA scales apply only to LoRA; learned angular gates are restored verbatim.
        raw = {name: value for name, value in raw.items() if "lora_" in name}
    elif any(name.endswith(".world_gate") for name in raw):
        raise ValueError("Gated World checkpoint requires --world-gate-rope")
    lora = pipe.lora_loader(device="cpu", torch_dtype=torch.bfloat16).convert_state_dict(raw)
    return {name: value.to(device=pipe.device, dtype=torch.bfloat16) for name, value in lora.items()}


def set_lora_scale(pipe, state, scale):
    # Hot loading never fuses deltas into the base weights. Reset on every clip,
    # including the first clip of the next trajectory (0.5 -> 0.25).
    pipe.clear_lora(verbose=0)
    pipe.load_lora(pipe.dit, state_dict=state, alpha=scale, hotload=True)
    loaded = sum(len(getattr(module, "lora_A_weights", [])) for module in pipe.dit.modules())
    expected = sum(key.endswith(".lora_A.weight") for key in state)
    if not expected or loaded != expected:
        raise RuntimeError(f"Only {loaded}/{expected} LoRA modules loaded")


def history_path(root, index):
    return root / "frames" / f"{index:06d}.png"


def load_generated_references(root, indices, start, history=None, *, disk_fallback=False):
    from indoormem.data.conditioning import load_rgb

    # Only Picture 1 can equal start. No fallback to dataset RGB is permitted.
    if indices and (indices[0] != start or any(i >= start or i < 0 for i in indices[1:])):
        raise ValueError("Picture 1/history boundary mismatch")
    if history is not None:
        return [load_rgb(history_path(root, index)) if disk_fallback and index not in history
                else history[index].copy() for index in indices]
    return [load_rgb(history_path(root, index)) for index in indices]


def save_clip(root, row, video, picture1, history=None):
    if len(video) != 243 or any(frame.size != (832, 480) for frame in video):
        raise ValueError("Pipeline output must be exactly 243 frames at 832x480")
    start, stop = row["target_start"], row["target_stop"]
    if start:
        boundary_exists = start in history if history is not None else history_path(root, start).is_file()
        if picture1 is None or not boundary_exists:
            raise ValueError("Missing previous clip's generated last frame")
        # Ref2VA's Picture 1 is a reference, not latent inpainting. Preserve the
        # shared frame exactly at export; all remaining frames are model outputs.
    if picture1 is not None:
        # The optional supplied initial image owns global frame zero as well.
        video[0] = picture1.copy()
    if history is not None:
        for local_index, index in enumerate(range(start, stop)):
            if start and local_index == 0:
                continue
            # Match load_rgb after a lossless PNG round trip; retain no GPU data.
            frame = video[local_index]
            history[index] = frame if frame.mode == "RGB" else frame.convert("RGB")
        return
    write_clip_frames(root, row, video)


def write_clip_frames(root, row, video):
    """Persist already boundary-corrected CPU images without mutating them."""
    start, stop = row["target_start"], row["target_stop"]
    (root / "frames").mkdir(parents=True, exist_ok=True)
    for local_index, index in enumerate(range(start, stop)):
        if start and local_index == 0:
            continue  # Preserve the previous clip's boundary PNG byte-for-byte.
        path = history_path(root, index)
        temporary = path.with_suffix(".tmp.png")
        video[local_index].save(temporary)
        temporary.replace(path)


def save_mp4(path, frames, quality):
    import imageio.v2 as imageio
    import numpy as np

    temporary = path.with_name("." + path.stem + ".tmp.mp4")
    with imageio.get_writer(str(temporary), fps=24, codec="libx264", quality=quality,
                            macro_block_size=16) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    temporary.replace(path)


def export_clip(clip_dir, video, quality, metadata, frame_root=None, row=None):
    if frame_root is not None:
        write_clip_frames(frame_root, row, video)
    clip_dir.mkdir(parents=True, exist_ok=True)
    save_mp4(clip_dir / "generated.mp4", video, quality)
    # A marker commits both the frames and video, in causal clip order.
    write_json(clip_dir / "complete.json", metadata)


class BackgroundExport:
    """At most one outstanding CPU export; no CUDA or collectives in workers."""

    def __init__(self, enabled):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-export") if enabled else None
        self.pending = None

    def __enter__(self):
        return self

    def check(self):
        if self.pending is not None and self.pending.done():
            self.wait()

    def wait(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def submit(self, *args):
        self.wait()
        self.pending = self.executor.submit(export_clip, *args)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                self.wait()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)


def memory_trajectory_is_complete(output, run_config):
    """Without PNGs, resume only trajectories whose final export completed."""
    marker = output / "complete.json"
    if not marker.exists():
        return False
    markers = [marker, *(output / "clips" / f"frames_{a:06d}_{b:06d}" / "complete.json"
                         for a, b in run_config.get("clip_windows", WINDOWS))]
    for path in markers:
        if json.loads(path.read_text()).get("run_sha256") != digest(run_config):
            raise ValueError(f"Incompatible completion: {path}")
        video = path.parent / "generated.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
    return True


def infer(args, trajectories, samples, captions, cache, *, online_memory=None):
    with BackgroundExport(getattr(args, "async_save", False) and is_primary()) as exporter:
        return _infer(args, trajectories, samples, captions, cache, exporter, online_memory=online_memory)


def _infer(args, trajectories, samples, captions, cache, exporter, *, online_memory=None):
    import torch
    from indoormem.data.conditioning import build_prompt, load_rgb

    async_save = getattr(args, "async_save", False)
    items = (read_relevance(args, samples, cache) if online_memory is None else
             [(sample, [], None, [], None) for sample in samples])
    initial_image = getattr(args, "initial_image", None)
    world_geometry = None
    if args.world_rope:
        from indoormem.memory.world import InferenceWorldGeometry

        world_geometry = InferenceWorldGeometry(args, samples, cache)
        world_geometry.validate()
    grouped = defaultdict(list)
    for item in items:
        grouped[item[0]["trajectory_key"]].append(item)
    config = dict(schema="exploration.causal_inference.v1", checkpoint=str(args.lora_checkpoint),
        checkpoint_sha256=file_digest(args.lora_checkpoint), model_root=str(args.model_root),
        first_lora_scale=args.first_lora_scale, later_lora_scale=args.later_lora_scale,
        generation_seed=args.generation_seed, memory_seed=args.memory_seed,
        num_inference_steps=args.num_inference_steps, cfg_scale=args.cfg_scale,
        negative_prompt=args.negative_prompt, video_flow_shift=12, audio_flow_shift=3,
        height=480, width=832, frames=243, fps=24, reference_source="generated",
        boundary_policy="copy_previous_last_frame_at_export", video_quality=args.video_quality,
        tiled_vae=args.tiled_vae, attention=f"training_{args.attention_mode}",
        door_relevance_mode=args.door_relevance_mode,
        context_parallel_world_size=args.world_size,
        code_sha256=source_fingerprints())
    if args.baseline_output_dir is not None:
        config["baseline_output_dir"] = str(args.baseline_output_dir)
    if getattr(args, "disable_memory", False):
        config.update(disable_memory=True, memory_conditioning="picture1_only")
    if initial_image is not None:
        config["initial_image"] = dict(path=str(initial_image), sha256=file_digest(initial_image))
        config["reference_source"] = "supplied frame zero then generated history"
        config["boundary_policy"] = "copy_initial_image_and_previous_last_frame_at_export"
    if not args.save_frames:
        config["frame_storage"] = "host_memory"
    if args.picture1_rope:
        config["picture1_rope"] = "target-frame0"
        helper = source_path("indoormem.attention.picture1_rope")
        config["code_sha256"][source_key(helper)] = file_digest(helper)
    if world_geometry is not None:
        config.update(world_geometry.run_config())
    if args.world_gate_rope:
        from indoormem.attention.world_gate_rope import WORLD_GATE_CONFIG

        config.pop("world_rope_config", None)
        config["world_gate_rope_config"] = WORLD_GATE_CONFIG
        helper = source_path("indoormem.attention.world_gate_rope")
        config["code_sha256"][source_key(helper)] = file_digest(helper)
    pipe, lora = None, None
    for trajectory in trajectories:
        key = trajectory["trajectory_key"]
        output = args.output_dir / key
        grouped[key].sort(key=lambda item: item[0]["clip_index"])
        windows = [[item[0]["target_start"], item[0]["target_stop"]] for item in grouped[key]]
        windows = windows or [list(window) for window in WINDOWS]
        output_frames = windows[-1][1]
        source_frames = trajectory.get("frame_count", output_frames + 3)
        run_config = dict(config, trajectory=trajectory, clip_windows=windows,
            captions={item[0]["caption_key"]: captions[item[0]["caption_key"]] for item in grouped[key]},
            references=[dict(sample_id=r["sample_id"], indices=refs, mask_sha256=sha)
                        for r, refs, _, _, sha in grouped[key]])
        if "generation_seed" in trajectory:
            run_config.update(generation_seed=clip_generation_seed(trajectory, args.generation_seed, 0),
                              generation_seed_mode="first_clip")
        if "memory_shuffle_seeds" in trajectory:
            run_config["memory_shuffle_seeds"] = list(trajectory["memory_shuffle_seeds"])
        if online_memory is not None:
            # Online selections depend on generated RGB and cannot be frozen
            # before clip 1. Each clip records and verifies its own references.
            run_config["references"] = {"mode": "online", "records": "clips/*/complete.json"}
        if world_geometry is not None:
            run_config['world_geometry_sha256'] = world_geometry.sample_config(
                [item[0]['sample_id'] for item in grouped[key]])
        run_path = output / "run.json"
        def initialize_output():
            if run_path.exists():
                if not args.resume or json.loads(run_path.read_text()) != run_config:
                    raise ValueError(f"Output exists/config changed: {output}; use --resume with the same settings or a new --output-dir")
            elif output.exists() and any(output.iterdir()):
                raise ValueError(f"Nonempty output without run.json: {output}")
            else:
                write_json(run_path, run_config)
        rank_zero(initialize_output)
        if not args.save_frames:
            if rank_zero(lambda: memory_trajectory_is_complete(output, run_config)):
                if is_primary():
                    print(f'Reusing completed trajectory {key}', flush=True)
                continue
            if is_primary():
                print(f'{key}: keeping RGB history in host memory; incomplete trajectories restart from clip 1', flush=True)
        # Only rank 0 retains history. References are broadcast from its exact
        # RGB frames, matching the shared PNG source used by the default mode.
        # Async PNG mode retains only the most recent clip. Older clips have
        # finished writing before this buffer is replaced and can be read back.
        history = None if args.save_frames and not async_save else {}
        for row, indices, mask, slots, sha in grouped[key]:
            if async_save:
                rank_zero(exporter.check)
            if online_memory is not None:
                # Depth reads only committed generated PNGs. Finish the previous
                # async export before retrieval, including after a resumed clip.
                if async_save:
                    rank_zero(exporter.wait)
                if pipe is not None:
                    pipe.load_models_to_device([])
                    torch.cuda.empty_cache()
                row, indices, mask, slots, sha = rank_zero(
                    lambda: online_memory.prepare(row, output, digest(run_config)))
            tag = row["sample_id"].rsplit("/", 1)[1]
            clip_dir = output / "clips" / tag
            marker = clip_dir / "complete.json"
            def clip_is_complete():
                if marker.exists():
                    previous = json.loads(marker.read_text())
                    if previous.get("run_sha256") != digest(run_config):
                        raise ValueError(f"Incompatible clip completion: {marker}")
                    if online_memory is not None and (
                            previous.get("reference_frame_indices") != indices or previous.get("mask_sha256") != sha):
                        raise ValueError(f"Online memory changed since clip completion: {marker}")
                    for index in row["target_frame_indices"]:
                        if not history_path(output, index).is_file():
                            raise FileNotFoundError(history_path(output, index))
                    if not (clip_dir / "generated.mp4").is_file():
                        raise FileNotFoundError(clip_dir / "generated.mp4")
                    print(f'Reusing {row["sample_id"]}', flush=True)
                    return True
                if any((output / "clips" / f"frames_{a:06d}_{b:06d}" / "complete.json").exists()
                       for a, b in windows[row["clip_index"] + 1:]):
                    raise ValueError("A later clip is complete but its causal predecessor is incomplete; use a new output directory")
                return False
            if args.save_frames and rank_zero(clip_is_complete):
                continue
            if row["clip_index"] == 0 and initial_image is not None:
                pictures = [load_rgb(initial_image)]
            elif args.save_frames and not async_save:
                pictures = load_generated_references(output, indices, row["target_start"])
            else:
                pictures = rank_zero(lambda: load_generated_references(
                    output, indices, row["target_start"], history,
                    disk_fallback=async_save and args.save_frames))
            reference = [load_rgb(Path(row["trajectory_dir"]) / "semantic_depth_reference/frames" / f"{i:06d}.png")
                         for i in row["target_frame_indices"]]
            mode = ("video-text" if not indices else
                    "picture1-memory-video-text" if len(indices) > 1 else "picture1-video-text")
            if mode == "picture1-video-text" and row["clip_index"] > 0 and is_primary():
                message = ("P1-only ablation: retrieved memory disabled"
                           if getattr(args, "disable_memory", False) else
                           "WARNING: no eligible memory, explicitly allowed P1-only mode")
                print(f'{row["sample_id"]}: {message}', flush=True)
            prompt = build_prompt(mode, max(0, len(indices) - 1), captions[row["caption_key"]])
            scale = args.first_lora_scale if row["clip_index"] == 0 else args.later_lora_scale
            seed = clip_generation_seed(trajectory, args.generation_seed, row["clip_index"])
            if pipe is None:
                pipe = load_pipeline(args)
                lora = load_inference_lora(pipe, args)
            set_lora_scale(pipe, lora, scale)
            visual_world = world_geometry.load(row["sample_id"], pipe.device) if world_geometry else None
            controller = TrainingAttention(pipe.model_fn, mask, len(indices), pipe.device,
                                           picture1_rope=args.picture1_rope, world_geometry=visual_world,
                                           world_gate_rope=args.world_gate_rope, attention_mode=args.attention_mode)
            original_model_fn = pipe.model_fn
            pipe.model_fn = controller
            if is_primary():
                print(f'Generating {row["sample_id"]}: LoRA={scale}, pictures={indices}, '
                      f'seed={seed}, '
                      f'context_parallel={args.world_size} GPUs, '
                      f'attention={args.attention_mode}, '
                      f'picture1_rope={"target-frame0" if args.picture1_rope and indices else "reference"}', flush=True)
            try:
                video, audio = pipe(prompt=prompt, negative_prompt=args.negative_prompt,
                    height=480, width=832, num_frames=243, num_inference_steps=args.num_inference_steps,
                    seed=seed, rand_device="cpu", cfg_scale=args.cfg_scale, flow_shift=12,
                    audio_flow_shift=3, tiled=args.tiled_vae,
                    references=[dict(type="image", image=p) for p in pictures] + [dict(type="video", video=reference)],
                    ref_image_short_edge=480, ref_video_short_edge=480, ref_video_max_pixels=480 * 832)
            finally:
                pipe.model_fn = original_model_fn
            if controller.calls == 0:
                raise RuntimeError("No training attention controller calls occurred")
            def save_result():
                if async_save:
                    # Bound outstanding frame buffers, surface worker failures
                    # on all ranks, and commit each clip before its successor.
                    exporter.wait()
                    start = row["target_start"]
                    if args.save_frames and start and start not in history:
                        # Resume may have skipped the predecessor; pictures was
                        # loaded from its verified, completed PNG history.
                        history[start] = pictures[0].copy()
                save_clip(output, row, video, pictures[0] if pictures else None, history)
                metadata = dict(sample_id=row["sample_id"], run_sha256=digest(run_config),
                    lora_scale=scale, seed=seed, condition_mode=mode, prompt=prompt,
                    reference_frame_indices=indices,
                    reference_paths=([str(initial_image)] if row["clip_index"] == 0 and initial_image is not None
                                     else [str(history_path(output, i)) for i in indices] if args.save_frames else []),
                    mask_slot_order=slots, mask_sha256=sha, attention_calls=controller.calls,
                    boundary_frame_copied=bool(pictures), target_start=row["target_start"], target_stop=row["target_stop"])
                if "memory_shuffle_seed" in row:
                    metadata["memory_shuffle_seed"] = clip_memory_shuffle_seed(row, args.memory_seed)
                if online_memory is not None:
                    metadata["online_memory_record"] = row["online_memory_record"]
                if async_save:
                    if args.save_frames:
                        for index in list(history):
                            if index < row["target_start"]:
                                del history[index]
                    # Bind each clip's data now; the worker must never capture
                    # mutable loop variables, controllers, or GPU tensors.
                    exporter.submit(clip_dir, video, args.video_quality, metadata,
                                    output if args.save_frames else None, row)
                else:
                    export_clip(clip_dir, video, args.video_quality, metadata)
            rank_zero(save_result)
            del video, audio, pictures, reference, controller, visual_world
        if async_save:
            rank_zero(exporter.wait)
        def merge_trajectory():
            frames = (load_rgb(history_path(output, i)) for i in range(output_frames)) if args.save_frames else (
                history[i] for i in range(output_frames))
            save_mp4(output / "generated.mp4", frames, args.video_quality)
            write_json(output / "complete.json", dict(run_sha256=digest(run_config), frames=output_frames,
                clips=len(windows), omitted_source_frames=list(range(output_frames, source_frames)),
                output=str(output / "generated.mp4")))
            print(f'Saved {output / "generated.mp4"}', flush=True)
        rank_zero(merge_trajectory)
        if history is not None:
            history.clear()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("validate", "precompute", "geometry", "infer", "all"), default="all")
    parser.add_argument("--dataset-root", type=Path, default=DATASET)
    parser.add_argument("--captions", type=Path, default=CAPTIONS)
    parser.add_argument("--door-motion-root", type=Path, help="Defaults to DATASET_ROOT/extracted, where test calibrations live")
    parser.add_argument("--model-root", type=Path, default=(PROJECT_ROOT_PATH / 'models'))
    parser.add_argument("--lora-checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--initial-image", type=Path,
                        help="Use this 832x480 RGB image as Picture 1 in clip 1 and preserve it as output frame zero")
    parser.add_argument("--attention-mode", choices=("relevance", "full"), default="relevance",
                        help="Match training: relevance uses Flex masks; full uses native unmasked attention")
    parser.add_argument("--door-relevance-mode", choices=("strict", "motion"), default="strict",
                        help=argparse.SUPPRESS)
    parser.add_argument("--picture1-rope", action="store_true",
                        help="Align Picture 1 RoPE to target frame 0, matching the picture1-rope training mode")
    parser.add_argument("--world-rope", action="store_true",
                        help="Use training coarse-hit World RoPE; also enables Picture 1 alignment")
    parser.add_argument("--world-gate-rope", action="store_true",
                        help="Restore learned per-block World angle gates; implies --world-rope and Picture 1 alignment")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/exploration_ref2va_s650")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/exploration_ref2va_test_cache")
    parser.add_argument("--baseline-output-dir", type=Path,
                        help="Match trajectories, frozen captions and memory references recorded in */*/run.json")
    parser.add_argument("--baseline-cache-dir", type=Path, action="append",
                        help="Reuse a scoped memory/relevance cache with --baseline-output-dir; repeat for disjoint caches")
    parser.add_argument("--trajectory-key", action="append", help="Repeat to select multiple completed trajectories")
    parser.add_argument("--limit-trajectories", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0", help="Single-GPU/precompute device; CP uses LOCAL_RANK")
    parser.add_argument("--num-gpus", type=int, default=8,
                        help="GPUs jointly generating each clip via context parallelism (default: 8; 1 disables CP)")
    parser.add_argument("--first-lora-scale", type=float, default=0.25)
    parser.add_argument("--later-lora-scale", type=float, default=0.5)
    parser.add_argument("--generation-seed", type=int, default=42,
                        help="Legacy base seed when camera.json has no generation_seed; camera seeds take priority")
    parser.add_argument("--memory-seed", type=int, default=42,
                        help="Legacy base shuffle seed when camera.json has no memory_shuffle_seeds")
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--video-quality", type=int, default=5)
    parser.add_argument("--vram-reserve-gb", type=float, default=5.0)
    parser.add_argument("--vram-management", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tiled-vae", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-frames", action=argparse.BooleanOptionalAction, default=True,
                        help="Save generated PNG history (default); --no-save-frames uses host memory and resumes only complete trajectories")
    parser.add_argument("--async-save", action="store_true",
                        help="Overlap CPU PNG/MP4 export with the next clip; keep one pending export and propagate write failures")
    parser.add_argument("--allow-empty-memory", action="store_true",
                        help="Explicitly permit P1-only conditioning when training retrieval selects zero memories")
    parser.add_argument("--disable-memory", action="store_true",
                        help="Ablate retrieved RGB history: keep only Picture 1 and its relevance mask; implies --allow-empty-memory")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate selected data without precomputation or model loading")
    args = parser.parse_args(argv)
    if args.disable_memory:
        args.allow_empty_memory = True
        if args.baseline_output_dir is not None or args.world_rope or args.world_gate_rope:
            parser.error("--disable-memory cannot use frozen baseline replay or World RoPE reference caches")
    if args.world_gate_rope:
        args.world_rope = True
    if args.world_rope:
        args.picture1_rope = True
        if args.attention_mode != "relevance":
            parser.error("World RoPE inference currently requires --attention-mode relevance")
    if args.baseline_cache_dir is not None and args.baseline_output_dir is None:
        parser.error("--baseline-cache-dir requires --baseline-output-dir")
    if args.initial_image is not None:
        args.initial_image = args.initial_image.expanduser().resolve()
        if args.baseline_output_dir is not None:
            parser.error("--initial-image cannot change the references of a frozen --baseline-output-dir")
    if args.stage == "geometry" and not args.world_rope:
        parser.error("The geometry stage requires --world-rope or --world-gate-rope")
    for field in ("dataset_root", "captions", "model_root", "lora_checkpoint", "output_dir", "cache_dir"):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    if args.baseline_output_dir is not None:
        args.baseline_output_dir = args.baseline_output_dir.expanduser().resolve()
    if args.baseline_cache_dir is not None:
        args.baseline_cache_dir = [path.expanduser().resolve() for path in args.baseline_cache_dir]
    args.door_motion_root = (args.door_motion_root or args.dataset_root / "extracted").expanduser().resolve()
    if (args.num_gpus < 1 or args.workers < 1 or args.num_inference_steps < 1 or
            args.limit_trajectories is not None and args.limit_trajectories < 1):
        parser.error("GPU, worker, step and trajectory counts must be positive")
    if any(not math.isfinite(v) or v < 0 for v in (
            args.first_lora_scale, args.later_lora_scale, args.cfg_scale, args.vram_reserve_gb)):
        parser.error("LoRA scales, CFG and VRAM reserve must be finite and nonnegative")
    if not 0 <= args.video_quality <= 10:
        parser.error("Video quality must be between 0 and 10")
    return args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.world_gate_rope:
        from indoormem.attention.world_gate_rope import validate_world_gate_checkpoint

        count = validate_world_gate_checkpoint(args.lora_checkpoint)
        if is_primary():
            print(f"Gated World RoPE checkpoint validated: {count} learned FP32 gates", flush=True)
    elif args.world_rope:
        from indoormem.attention.world_rope import WORLD_CONFIG, validate_world_checkpoint

        validate_world_checkpoint(args.lora_checkpoint)
        if is_primary():
            print(f"World RoPE checkpoint validated: wavelengths={WORLD_CONFIG['wavelengths_meters']} meters", flush=True)
    args.rank, args.world_size = 0, 1
    launched = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if launched:
        if args.stage != "infer" or args.dry_run:
            raise ValueError("Use the regular launcher for validate/precompute/all; torchrun workers run infer only")
        if int(os.environ["WORLD_SIZE"]) != args.num_gpus:
            raise ValueError("--num-gpus must match torchrun WORLD_SIZE")
        from indoormem.runtime.distributed import initialize_context_parallel
        args.rank, args.world_size, _ = initialize_context_parallel(args)
    try:
        if args.stage in ("all", "infer") and not args.dry_run and not launched and args.num_gpus > 1:
            import torch
            visible = torch.cuda.device_count()
            if visible < args.num_gpus:
                raise ValueError(f"Requested {args.num_gpus} GPUs but only {visible} are visible; "
                                 "adjust CUDA_VISIBLE_DEVICES or --num-gpus")
        trajectories, samples, captions, cache = prepare(args)
        if args.dry_run or args.stage == "validate":
            if not args.lora_checkpoint.is_file():
                raise FileNotFoundError(args.lora_checkpoint)
            if args.initial_image is not None:
                from indoormem.data.conditioning import load_rgb
                load_rgb(args.initial_image)
            if args.baseline_cache_dir is not None:
                read_relevance(args, samples, cache)
                print("Baseline captions, trajectories and memory references validated.", flush=True)
            print("Data validation passed; model weights were not loaded.", flush=True)
            return
        # Precomputation finishes before torchrun starts: no duplicate writes or
        # NCCL workers waiting through a full-dataset geometry preprocessing run.
        if args.stage in ("precompute", "all"):
            precompute(args, trajectories, samples, cache)
        if args.world_rope and args.stage in ("precompute", "geometry", "all"):
            from indoormem.memory.world import InferenceWorldGeometry

            InferenceWorldGeometry(args, samples, cache).precompute(args.workers)
        if args.stage in ("infer", "all"):
            if args.num_gpus > 1 and not launched:
                command = context_parallel_command(args)
                print(f"Launching {args.num_gpus} GPUs to jointly generate each clip", flush=True)
                subprocess.run(command, check=True)
            else:
                infer(args, trajectories, samples, captions, cache)
    finally:
        if launched:
            import torch.distributed as dist
            dist.destroy_process_group()


if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Error: {error}") from error

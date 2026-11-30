#!/usr/bin/env python3
"""Floorplan Ref2VA: optional first image, semantic-depth controls, causal memory."""
from indoormem.paths import PROJECT_ROOT as PROJECT_ROOT_PATH
import argparse
import os
from pathlib import Path
import subprocess
import sys

import indoormem.pipeline as base

SOURCE = (PROJECT_ROOT_PATH / 'data')
CAPTIONS = (PROJECT_ROOT_PATH / 'data/captions.json')
CHECKPOINT = PROJECT_ROOT_PATH / "models/indoormem/step-1000.safetensors"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--source-dir", type=Path, default=SOURCE,
                        help="Floorplan directory with camera.json, scene_geometry.json and semantic_depth_reference")
    parser.add_argument("--no-initial-image", action="store_true",
                        help="Clip 1 uses video + text only; later clips keep generated Picture 1 and memory")
    selected, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if "--help" in remaining or "-h" in remaining:
        parser.print_help()
    if selected.no_initial_image and any(arg.split("=", 1)[0] == "--initial-image" for arg in remaining):
        raise ValueError("--no-initial-image cannot be combined with --initial-image")
    initial = ([] if selected.no_initial_image else
               ["--initial-image", str(selected.source_dir / "000000_832x480.png")])
    args = base.parse_args([
        "--captions", str(CAPTIONS), *initial,
        "--lora-checkpoint", str(CHECKPOINT), "--picture1-rope", "--allow-empty-memory",
        "--output-dir", str(base.ROOT / "outputs/floorplan_v4_ref2va_picture1_rope_s1000"),
        "--cache-dir", str(base.ROOT / "outputs/floorplan_ref2va_cache"), *remaining])
    args.source_dir = selected.source_dir.expanduser().resolve()
    # Forward this flag to torchrun; otherwise each worker restores the default image.
    args.no_initial_image = selected.no_initial_image
    if args.no_initial_image and args.initial_image is not None:
        raise ValueError("--no-initial-image cannot be combined with --initial-image")
    if args.world_rope or args.baseline_output_dir or args.stage == "geometry":
        raise ValueError("Floorplan entry supports validate/precompute/infer/all without World RoPE or baseline replay")
    return args


def context_parallel_command(args):
    command = base.context_parallel_command(args)
    command[command.index("indoormem.pipeline")] = "indoormem.runtime.single"
    return command


def main(argv=None):
    import indoormem.data.prepared as floorplan

    args = parse_args(argv)
    args.rank, args.world_size = 0, 1
    launched = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if launched:
        if args.stage != "infer" or args.dry_run or int(os.environ["WORLD_SIZE"]) != args.num_gpus:
            raise ValueError("torchrun workers must run infer with matching --num-gpus")
        from indoormem.runtime.distributed import initialize_context_parallel
        args.rank, args.world_size, _ = initialize_context_parallel(args)
    try:
        trajectories, samples, captions, cache = base.rank_zero(lambda: floorplan.prepare(args))
        if args.dry_run or args.stage == "validate":
            if (cache / "relevance/memory_samples_with_relevance.jsonl").exists():
                floorplan.validate_cache(trajectories[0], samples, cache, args.door_relevance_mode)
                base.read_relevance(args, samples, cache)
                print("Existing floorplan memory and relevance cache validated.", flush=True)
            condition = "video + text (no RGB first frame)" if args.initial_image is None else "Picture 1 + video + text"
            print(f"Floorplan camera, geometry, controls and captions validated; clip 1: {condition}; no model loaded.", flush=True)
            return
        if args.stage in ("precompute", "all"):
            floorplan.precompute(args, trajectories[0], samples, cache)
        floorplan.validate_cache(trajectories[0], samples, cache, args.door_relevance_mode)
        base.read_relevance(args, samples, cache)
        if args.stage in ("infer", "all"):
            if args.num_gpus > 1 and not launched:
                import torch
                if torch.cuda.device_count() < args.num_gpus:
                    raise ValueError(f"Requested {args.num_gpus} GPUs but only {torch.cuda.device_count()} are visible")
                subprocess.run(context_parallel_command(args), check=True, cwd=base.ROOT)
            else:
                base.infer(args, trajectories, samples, captions, cache)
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

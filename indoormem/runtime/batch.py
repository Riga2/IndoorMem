#!/usr/bin/env python3
"""Floorplan batch inference with one persistent torchrun group and exact caches."""
from __future__ import annotations

from indoormem.paths import source_path, source_fingerprints
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

# Set these before importing NumPy/PyTorch through the original entry modules.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import indoormem.runtime.jobs as batch
import indoormem.data.prepared as floorplan

base = batch.single.base


def has_option(argv, name):
    return any(value.split("=", 1)[0] == name for value in argv)


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--static-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="Cache clip-invariant text refinement and RoPE (default: enabled)")
    parser.add_argument("--verify-static-cache", action="store_true",
                        help="Recompute cache hits and require torch.equal; slow diagnostic mode")
    parser.add_argument("--async-save", action=argparse.BooleanOptionalAction, default=True,
                        help="Overlap CPU exports with inference (default: enabled)")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    fast, remaining = parser.parse_known_args(argv)
    if "--help" in remaining or "-h" in remaining:
        print(__doc__)
        parser.print_help()
    args = batch.parse_args(remaining)
    if args.continue_on_error:
        raise ValueError("Persistent distributed workers stop on an error; remove --continue-on-error and use --resume")
    if fast.verify_static_cache and not fast.static_cache:
        raise ValueError("--verify-static-cache requires --static-cache")
    if not has_option(remaining, "--output-dir"):
        source_name = args.source_root.name if args.source_root else args.scene_list.stem
        args.output_dir = batch.ROOT / "outputs" / f"{source_name}_ref2va_s1000_fast"
    if not has_option(remaining, "--cache-dir"):
        args.cache_dir = args.output_dir / "_cache"
    args.forwarded = [*args.forwarded, *(["--async-save"] if fast.async_save else [])]
    args.static_cache = fast.static_cache
    args.verify_static_cache = fast.verify_static_cache
    args.worker = fast.worker
    args.original_argv = argv
    return args


def runtime_config(args):
    config = dict(schema="indoormem.runtime.v2", persistent_workers=True,
                  static_cache=args.static_cache,
                  code_sha256=source_fingerprints())
    if args.disable_memory:
        config["memory_conditioning"] = "picture1_only"
    return config


def check_output(args, jobs, config):
    for job in jobs:
        path = job.video_path.parent / "run.json"
        if path.exists():
            previous = json.loads(path.read_text())
            if previous.get("trajectory", {}).get("inference_runtime") != config:
                raise ValueError(f"Output belongs to another implementation/configuration: {path.parent}; use a new --output-dir")
            if not batch.single.parse_args(job.command[3:]).resume:
                raise ValueError(f"Output already exists: {path.parent}; use --resume or a new --output-dir")


def summary_path(args):
    return args.output_dir / "_batch" / f"fast_{args.stage}_summary.json"


def make_summary(args, jobs, config):
    summary = dict(schema="floorplan.ref2va_fast_batch.v1", stage=args.stage,
                runtime=config, worker_log=str(args.output_dir / "_batch/logs/fast_worker.log"),
                source_root=str(args.source_root) if args.source_root else None, merged_captions=str(args.captions),
                jobs=[dict(trajectory_key=job.key, clips=len(job.captions),
                           source_dir=str(job.source), video=str(job.video_path), status="pending") for job in jobs])
    if args.scene_list is not None:
        summary.update(scene_list=str(args.scene_list), scene_list_sha256=base.file_digest(args.scene_list))
    return summary


def prepare_job(child, *, precompute=False):
    trajectories, samples, captions, cache = floorplan.prepare(child)
    if precompute:
        floorplan.precompute(child, trajectories[0], samples, cache)
    if child.stage != "validate" or (cache / "relevance/memory_samples_with_relevance.jsonl").exists():
        floorplan.validate_cache(trajectories[0], samples, cache, child.door_relevance_mode)
        base.read_relevance(child, samples, cache)
    return trajectories, samples, captions, cache


def worker_command(args, num_gpus):
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            f"--nproc_per_node={num_gpus}", "--module", "indoormem.runtime.batch",
            *args.original_argv, "--worker"]


def run_worker(args, jobs, config):
    from indoormem.runtime.acceleration import PersistentInference

    child = batch.single.parse_args(jobs[0].command[3:])
    child.rank, child.world_size = 0, 1
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        if int(os.environ["WORLD_SIZE"]) != child.num_gpus:
            raise ValueError("torchrun WORLD_SIZE must match --num-gpus")
        from indoormem.runtime.distributed import initialize_context_parallel
        child.rank, child.world_size, _ = initialize_context_parallel(child)
    elif child.num_gpus != 1:
        raise ValueError("Multi-GPU workers must be started by the launcher")
    rank, world_size, device = child.rank, child.world_size, child.device
    try:
        summary = base.rank_zero(lambda: json.loads(summary_path(args).read_text()))
        if summary["runtime"] != config or [j["trajectory_key"] for j in summary["jobs"]] != [j.key for j in jobs]:
            raise ValueError("Worker plan or implementation changed since preparation")
        with PersistentInference(base, static_cache=args.static_cache,
                                 verify=args.verify_static_cache) as runtime:
            for index, (job, record) in enumerate(zip(jobs, summary["jobs"]), 1):
                child = batch.single.parse_args(job.command[3:])
                child.rank, child.world_size, child.device, child.stage = rank, world_size, device, "infer"
                record.update(status="running")
                base.rank_zero(lambda: base.write_json(summary_path(args), summary))
                started = time.perf_counter()
                before = runtime.statistics()
                if base.is_primary():
                    print(f"[fast {index}/{len(jobs)}] {job.key}; persistent model loads={runtime.pipeline_loads}", flush=True)
                try:
                    trajectories, samples, captions, cache = base.rank_zero(lambda: prepare_job(child))
                    # The original run.json hashes this trajectory metadata.
                    # Geometry cache signatures retain their original meaning.
                    trajectories = [dict(t, inference_runtime=config) for t in trajectories]
                    base.infer(child, trajectories, samples, captions, cache)
                    runtime.clear_clip()
                    after = runtime.statistics()
                    record.update(status="succeeded", elapsed_seconds=time.perf_counter() - started,
                                  generated_clips=after["clips"] - before["clips"],
                                  cache_counts=dict(Counter(after["cache"]) - Counter(before["cache"])))
                    summary["worker_statistics"] = after
                    base.rank_zero(lambda: base.write_json(summary_path(args), summary))
                    if base.is_primary():
                        print(f"[fast done] {job.key}: {record['elapsed_seconds']:.1f}s; {record['cache_counts']}", flush=True)
                except BaseException as error:
                    # A rank may have failed inside a collective. Do not enter
                    # another collective here; torchrun terminates its peers.
                    if base.is_primary():
                        record.update(status="failed", error=f"{type(error).__name__}: {error}")
                        base.write_json(summary_path(args), summary)
                    raise
    finally:
        if distributed:
            import torch.distributed as dist
            dist.destroy_process_group()
    return 0


def run(args):
    jobs = batch.make_jobs(args)
    if not jobs:
        raise ValueError("No trajectories selected")
    config = runtime_config(args)
    if args.worker:
        if args.stage not in ("all", "infer") or args.dry_run:
            raise ValueError("Workers require all/infer without --dry-run")
        return run_worker(args, jobs, config)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Run this script directly; it starts one torchrun group after preprocessing")
    print(f"Fast batch: {len(jobs)} trajectories, {sum(len(j.captions) for j in jobs)} clips; "
          f"stage={args.stage}; one persistent worker group; static_cache={args.static_cache}; "
          f"memory={'picture1_only' if args.disable_memory else 'retrieved'}", flush=True)
    check_output(args, jobs, config)
    if args.dry_run:
        for job in jobs:
            print(f"  {job.key} -> {job.video_path}")
        print("Dry run: input mapping checked; no writes, preprocessing, or model loading.")
        return 0
    for job in jobs:
        batch.freeze_captions(job)
    summary = make_summary(args, jobs, config)
    base.write_json(summary_path(args), summary)
    for job, record in zip(jobs, summary["jobs"]):
        child = batch.single.parse_args(job.command[3:])
        record["status"] = "preparing"
        base.write_json(summary_path(args), summary)
        started = time.perf_counter()
        try:
            prepare_job(child, precompute=args.stage in ("all", "precompute"))
            record.update(status="ready" if args.stage in ("all", "infer") else "succeeded",
                          preparation_seconds=time.perf_counter() - started)
        except BaseException as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            base.write_json(summary_path(args), summary)
            raise
        base.write_json(summary_path(args), summary)
    if args.stage not in ("all", "infer"):
        return 0
    child = batch.single.parse_args(jobs[0].command[3:])
    if child.num_gpus == 1:
        return run_worker(args, jobs, config)
    import torch
    if torch.cuda.device_count() < child.num_gpus:
        raise ValueError(f"Requested {child.num_gpus} GPUs but only {torch.cuda.device_count()} are visible")
    code = batch.run_command(worker_command(args, child.num_gpus), args.output_dir / "_batch/logs/fast_worker.log")
    if code:
        summary = json.loads(summary_path(args).read_text())
        summary["worker_returncode"] = code
        for record in summary["jobs"]:
            if record["status"] == "running":
                record.update(status="failed", error="Worker group exited; see fast_worker.log")
        base.write_json(summary_path(args), summary)
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Error: {error}") from error

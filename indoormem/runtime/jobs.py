#!/usr/bin/env python3
"""Split merged floorplan captions and run the existing s1000 launcher per scene."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys

import indoormem.runtime.single as single
from indoormem.data.prepared import clip_windows
from indoormem.data import manifest
from indoormem.data.seeds import camera_generation_seed, camera_memory_shuffle_seeds

ROOT = single.base.ROOT
WORKER_MODULE = "indoormem.runtime.single"
SAMPLE_KEY = re.compile(r"([A-Za-z0-9][A-Za-z0-9_.-]*)/([A-Za-z0-9][A-Za-z0-9_.-]*)/frames_(\d{6,})_(\d{6,})")
REQUIRED_FILES = (
    "camera.json", "scene_geometry.json", "door_motion.json", "floorplan.dsl",
    "floorplan.json", "exploration_plan.json", "DSL_PLAN_COMPLETE.json", "000000_832x480.png",
    "semantic_depth_reference/REFERENCE_COMPLETE.json",
    "semantic_depth_reference/reference_metadata.json", "semantic_depth_reference/semantic_depth.mp4",
)


@dataclass
class Job:
    key: str
    source: Path
    captions: dict
    caption_path: Path
    log_path: Path
    video_path: Path
    command: list[str]


def read_scene_list(path):
    """Resolve one scene directory per line, including scenes from several roots."""
    sources = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        source = Path(line).expanduser()
        if not source.is_absolute():
            source = path.parent / source
        scene = source.name
        if scene in sources:
            raise ValueError(f"Duplicate scene name in {path}:{number}: {scene}")
        sources[scene] = source.resolve()
    if not sources:
        raise ValueError(f"Scene list is empty: {path}")
    return sources


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        usage="%(prog)s [batch options] [validate|precompute|infer|all] [inference options]",
        epilog="Inference options are passed to the original launcher, e.g. --resume, --num-gpus 8, --device cpu.")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--source-root", type=Path, help="Contains SCENE/camera.json and controls")
    sources.add_argument("--scene-list", type=Path,
                        help="One scene directory per line; relative paths resolve from this file; supports multiple dataset roots")
    parser.add_argument("--captions", type=Path, required=True, help="Merged scene/trajectory/frames_START_STOP captions")
    parser.add_argument("--output-dir", type=Path, help="Defaults to outputs/SOURCE_NAME_ref2va_picture1_rope_s1000_cell_index")
    parser.add_argument("--cache-dir", type=Path, help="Defaults to OUTPUT_DIR/_cache; isolated per trajectory")
    parser.add_argument("--scene", action="append", help="Scene name to select; repeat for multiple scenes")
    parser.add_argument("--limit-scenes", type=int, help="Only run the first N selected scenes in sorted order")
    parser.add_argument("--continue-on-error", action="store_true", help="Finish other scenes after a child failure; still exit nonzero")
    parser.add_argument("--dry-run", action="store_true", help="Check scene/caption window mapping and print commands; no writes or child processes")
    args, forwarded = parser.parse_known_args(argv)
    if args.limit_scenes is not None and args.limit_scenes < 1:
        parser.error("--limit-scenes must be positive")
    managed = {"--source-dir", "--initial-image", "--trajectory-key", "--limit-trajectories"}
    if any(option.split("=", 1)[0] in managed for option in forwarded):
        parser.error("Batch source/image/trajectory paths are automatic; use --source-root, --scene or --limit-scenes")
    # Use the original parser for stage/defaults and all inference overrides.
    # This does not load the model or read the single-scene default inputs.
    child = single.parse_args(forwarded)
    args.stage = child.stage
    args.disable_memory = child.disable_memory
    args.forwarded = forwarded
    args.source_root = args.source_root.expanduser().resolve() if args.source_root else None
    args.scene_list = args.scene_list.expanduser().resolve() if args.scene_list else None
    args.scene_sources = read_scene_list(args.scene_list) if args.scene_list else None
    args.captions = args.captions.expanduser().resolve()
    source_name = args.source_root.name if args.source_root else args.scene_list.stem
    args.output_dir = (args.output_dir or ROOT / "outputs" /
        f"{source_name}_ref2va_picture1_rope_s1000_cell_index").expanduser().resolve()
    args.cache_dir = (args.cache_dir or args.output_dir / "_cache").expanduser().resolve()
    return args


def natural_key(value):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def make_jobs(args):
    captions = json.loads(args.captions.read_text())
    if not isinstance(captions, dict) or not captions:
        raise ValueError("Merged captions must be a nonempty JSON object")
    grouped = defaultdict(dict)
    for key, caption in captions.items():
        match = SAMPLE_KEY.fullmatch(key)
        if not match or not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Invalid caption key or empty text: {key!r}")
        grouped["/".join(match.groups()[:2])][key] = caption
    available = {key.split("/")[0] for key in grouped}
    selected = set(args.scene) if args.scene else (set(args.scene_sources) if args.scene_sources else available)
    if args.scene_sources is not None and selected - set(args.scene_sources):
        raise ValueError(f"Scenes missing from scene list: {sorted(selected - set(args.scene_sources))}")
    if selected - available:
        raise ValueError(f"Scenes missing from captions: {sorted(selected - available)}")
    selected = set(sorted(selected, key=natural_key)[:args.limit_scenes])
    jobs = []
    for key in sorted(grouped, key=natural_key):
        scene, trajectory = key.split("/")
        if scene not in selected:
            continue
        source = args.scene_sources[scene] if args.scene_sources is not None else args.source_root / scene
        required = ('manifest.json', *manifest.FILES) if (source / 'manifest.json').exists() else REQUIRED_FILES
        for name in required:
            if not (source / name).is_file():
                raise FileNotFoundError(source / name)
        if not (source / "semantic_depth_reference/frames").is_dir():
            raise FileNotFoundError(source / "semantic_depth_reference/frames")
        camera = json.loads((source / "camera.json").read_text())
        camera_generation_seed(camera)
        windows = clip_windows(camera.get("frame_count"))
        camera_memory_shuffle_seeds(camera, len(windows))
        expected = {f"{key}/frames_{start:06d}_{stop:06d}" for start, stop in windows}
        actual = set(grouped[key])
        if actual != expected:
            raise ValueError(f"Caption windows mismatch for {key}: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
        caption_path = args.output_dir / "_batch/captions" / scene / f"{trajectory}.json"
        command = [sys.executable, "-m", WORKER_MODULE, *args.forwarded,
            "--source-dir", str(source), "--captions", str(caption_path),
            "--initial-image", str(source / "000000_832x480.png"),
            "--output-dir", str(args.output_dir), "--cache-dir", str(args.cache_dir / key)]
        jobs.append(Job(key, source, dict(sorted(grouped[key].items())), caption_path,
            args.output_dir / "_batch/logs" / key / f"{args.stage}.log",
            args.output_dir / key / "generated.mp4", command))
    return jobs


def freeze_captions(job):
    if job.caption_path.exists():
        if json.loads(job.caption_path.read_text()) != job.captions:
            raise ValueError(f"Split captions changed; choose a new --output-dir: {job.caption_path}")
    else:
        single.base.write_json(job.caption_path, job.captions)


def run_command(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Use this interpreter for the original shell launcher, including direct
    # invocation of this Python entry without an explicit PYTHON_BIN.
    env = dict(os.environ, PYTHON_BIN=sys.executable, PYTHONUNBUFFERED="1")
    with log_path.open("a", buffering=1) as log:
        log.write(f"\n$ {shlex.join(command)}\n")
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1,
                start_new_session=True) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                return process.wait()
            except BaseException:
                # Interrupt the whole torchrun group, not only its launcher.
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                raise


def run(args, jobs=None, *, schema="floorplan.ref2va_batch.v1"):
    if jobs is None:
        jobs = make_jobs(args)
    print(f"Batch: {len({j.key.split('/')[0] for j in jobs})} scenes, {len(jobs)} trajectories, "
          f"{sum(len(j.captions) for j in jobs)} clips; stage={args.stage}; sequential trajectories", flush=True)
    if args.dry_run:
        for job in jobs:
            print(f"{job.key}: {len(job.captions)} clips\n  {shlex.join(job.command)}", flush=True)
        return 0
    for job in jobs:
        freeze_captions(job)
    summary_path = args.output_dir / "_batch" / f"{args.stage}_summary.json"
    summary = dict(schema=schema, stage=args.stage,
        source_root=str(args.source_root) if args.source_root else None, merged_captions=str(args.captions),
        output_dir=str(args.output_dir), cache_dir=str(args.cache_dir),
        jobs=[dict(trajectory_key=j.key, source_dir=str(j.source), clips=len(j.captions), captions=str(j.caption_path),
            log=str(j.log_path), video=str(j.video_path), command=j.command,
            status="pending", returncode=None) for j in jobs])
    if args.scene_list is not None:
        summary.update(scene_list=str(args.scene_list), scene_list_sha256=single.base.file_digest(args.scene_list))
    single.base.write_json(summary_path, summary)
    failed = False
    for index, (job, record) in enumerate(zip(jobs, summary["jobs"]), 1):
        print(f"[{index}/{len(jobs)}] {job.key} -> {job.log_path}", flush=True)
        record["status"] = "running"
        single.base.write_json(summary_path, summary)
        try:
            code = run_command(job.command, job.log_path)
        except KeyboardInterrupt:
            record.update(status="interrupted", returncode=130)
            single.base.write_json(summary_path, summary)
            raise
        except OSError as error:
            print(f"Failed to launch {job.key}: {error}", file=sys.stderr, flush=True)
            record["error"] = str(error)
            code = 1
        record.update(status="succeeded" if code == 0 else "failed", returncode=code)
        single.base.write_json(summary_path, summary)
        if code:
            failed = True
            if not args.continue_on_error:
                break
    print(f"Batch summary: {summary_path}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, OSError) as error:
        raise SystemExit(f"Error: {error}") from error

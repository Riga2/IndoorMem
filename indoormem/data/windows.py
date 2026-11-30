#!/usr/bin/env python3
"""Pin stratified target windows and historical RGB candidates before captioning.

This is a metadata-only, CPU-only step. It does not retrieve memories, assign
conditioning modes, encode videos, or produce a ready-to-train Ref2VA manifest.
"""

from __future__ import annotations

from indoormem.paths import PROJECT_ROOT as PROJECT_ROOT_PATH
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile


DEFAULT_DATASET_ROOT = (PROJECT_ROOT_PATH / 'data')
PROJECT_ROOT = PROJECT_ROOT_PATH
SCHEMA = "procthor.exploration_target_windows.v1"
TRAJECTORY_KEY = re.compile(r"(?:train|test)_\d+_(?:train|test)_\d+/trajectory_\d+")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def read_trajectory_list(path: Path) -> list[str]:
    keys = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        key = line.strip()
        if not key or key.startswith("#"):
            continue
        if not TRAJECTORY_KEY.fullmatch(key):
            raise ValueError(f"{path}:{line_number}: invalid scene/trajectory name: {key!r}")
        keys.append(key)
    if not keys:
        raise ValueError(f"trajectory list is empty: {path}")
    if len(keys) != len(set(keys)):
        duplicates = [key for key, count in Counter(keys).items() if count > 1]
        raise ValueError(f"duplicate trajectories in {path}: {duplicates[:5]}")
    return sorted(keys)


def stratified_windows(
    frame_start: int, frame_count: int, target_frames: int,
    sample_count: int, seed: int, trajectory_key: str,
) -> list[dict]:
    start_count = frame_count - target_frames + 1
    if target_frames < 1 or sample_count < 1 or sample_count > start_count:
        raise ValueError("need positive target/sample counts and at least one start per stratum")
    # Independent of list ordering, worker count, and the other trajectories.
    seed_material = json.dumps([SCHEMA, seed, trajectory_key], separators=(",", ":"))
    local_seed = int.from_bytes(hashlib.sha256(seed_material.encode()).digest(), "big")
    rng = random.Random(local_seed)
    width, remainder = divmod(start_count, sample_count)
    windows = []
    lower = frame_start
    for stratum in range(sample_count):
        upper = lower + width + int(stratum < remainder)
        start = rng.randrange(lower, upper)
        windows.append({
            "sample_index": stratum,
            "target_start": start,
            "target_stop": start + target_frames,
            "start_stratum": {"start": lower, "stop": upper},
        })
        lower = upper
    return windows


def index_trajectory(extracted_root: Path, key: str, expected_frames: int) -> dict:
    trajectory_dir = extracted_root / key
    rgb_dir = trajectory_dir / "rgb"
    filenames = {}
    with os.scandir(rgb_dir) as items:
        for item in items:
            stem, suffix = os.path.splitext(item.name)
            if suffix.lower() not in IMAGE_SUFFIXES or not item.is_file():
                continue
            if not stem.isdigit():
                raise ValueError(f"{key}: RGB filename must have a numeric stem: {item.name}")
            index = int(stem)
            if index in filenames:
                raise ValueError(f"{key}: duplicate RGB index {index}")
            filenames[index] = item.name
    indices = sorted(filenames)
    if len(indices) != expected_frames:
        raise ValueError(f"{key}: expected {expected_frames} RGB frames, found {len(indices)}")
    if indices != list(range(indices[0], indices[0] + expected_frames)):
        raise ValueError(f"{key}: RGB frame indices are not contiguous")

    # camera_params.json is the shorter planning timeline before door waits.
    # camera.json uses rendered frame_index, not planning source_frame_index.
    camera_path = trajectory_dir / "camera.json"
    camera = json.loads(camera_path.read_text(encoding="utf-8"))
    camera_indices = [frame["frame_index"] for frame in camera["frames"]]
    if any(type(index) is not int for index in camera_indices) or camera_indices != indices:
        raise ValueError(f"{key}: camera frame indices/order do not match RGB")
    render_path = trajectory_dir / "RENDER_COMPLETE.json"
    render = json.loads(render_path.read_text(encoding="utf-8"))
    fps = float(render["fps"])
    if not math.isfinite(fps) or fps <= 0 or render["frame_count"] != expected_frames:
        raise ValueError(f"{key}: invalid render FPS/frame count")
    if camera["frame_count"] != expected_frames or float(camera["fps"]) != fps:
        raise ValueError(f"{key}: camera FPS/frame count do not match the render")
    scene_id, trajectory_id = key.split("/")
    return {
        "schema": SCHEMA,
        "split": "train",
        "trajectory_key": key,
        "scene_id": scene_id,
        "trajectory_id": trajectory_id,
        "trajectory_dir": str(trajectory_dir),
        "rgb_dir": str(rgb_dir),
        "camera_path": str(camera_path),
        "camera_params": str(camera_path),
        "camera_timeline": "rendered",
        "render_completion": str(render_path),
        "fps": fps,
        "frame_start": indices[0],
        "frame_stop": indices[-1] + 1,
        "frame_count": len(indices),
        "rgb_filenames": {str(index): filenames[index] for index in indices},
    }


def make_samples(trajectory: dict, target_frames: int, sample_count: int, seed: int):
    key = trajectory["trajectory_key"]
    for window in stratified_windows(
        trajectory["frame_start"], trajectory["frame_count"],
        target_frames, sample_count, seed, key,
    ):
        start, stop = window["target_start"], window["target_stop"]
        caption_key = f"{key}/frames_{start:06d}_{stop:06d}"
        yield {
            "schema": SCHEMA,
            "split": "train",
            "sample_id": caption_key,
            "caption_key": caption_key,
            "trajectory_key": key,
            "scene_id": trajectory["scene_id"],
            "trajectory_id": trajectory["trajectory_id"],
            "trajectory_dir": trajectory["trajectory_dir"],
            "rgb_dir": trajectory["rgb_dir"],
            "camera_path": trajectory["camera_path"],
            "camera_params": trajectory["camera_params"],
            "camera_timeline": "rendered",
            **window,
            "target_window_seed": seed,
            "target_frame_indices": list(range(start, stop)),
            "target_rgb_filenames": [
                trajectory["rgb_filenames"][str(index)] for index in range(start, stop)
            ],
            "fps": trajectory["fps"],
            "target_duration_seconds": target_frames / trajectory["fps"],
            "first_frame_index": start,
            "memory_candidate_indices": list(range(trajectory["frame_start"], start)),
            "memory_candidate_count": start - trajectory["frame_start"],
            "memory_policy": "strictly_before_target_start",
        }


def write_jsonl_row(handle, row: dict) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare(args: argparse.Namespace) -> Path:
    dataset_root = args.dataset_root.expanduser().resolve()
    if (dataset_root / "completed_trajectories.txt").is_file():
        extracted_root = dataset_root / "extracted"
        default_list = dataset_root / "completed_trajectories.txt"
    elif dataset_root.name == "extracted":
        extracted_root = dataset_root
        default_list = dataset_root.parent / "completed_trajectories.txt"
    else:
        raise ValueError("dataset-root must be the snapshot directory or its extracted directory")
    trajectory_list = (args.trajectory_list or default_list).expanduser().resolve()
    keys = read_trajectory_list(trajectory_list)
    output = (args.output_dir or (
        PROJECT_ROOT / "outputs" / "procthor_exploration_target_windows"
        / f"f{args.target_frames}_k{args.samples_per_trajectory}_seed{args.seed}"
    )).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"output already exists; choose a new --output-dir: {output}")
    # Metadata outputs belong outside the source snapshot.
    snapshot_root = extracted_root.parent
    if output == snapshot_root or snapshot_root in output.parents:
        raise ValueError("output-dir must be outside the source dataset snapshot")

    summary = {
        "schema": SCHEMA,
        "stage": "target_window_sampling",
        "split": "train",
        "dataset_root": str(snapshot_root),
        "extracted_root": str(extracted_root),
        "trajectory_list": str(trajectory_list),
        "trajectory_list_sha256": hashlib.sha256(trajectory_list.read_bytes()).hexdigest(),
        "seed": args.seed,
        "expected_frames": args.expected_frames,
        "target_frames": args.target_frames,
        "samples_per_trajectory": args.samples_per_trajectory,
        "scene_count": len({key.split("/")[0] for key in keys}),
        "trajectory_count": len(keys),
        "sample_count": 0,
        "empty_history_sample_count": 0,
        "memory_policy": "strictly_before_target_start",
        "range_convention": "start inclusive, stop exclusive; indices are original source frame IDs",
        "sampling": "one uniform start per balanced contiguous stratum; SHA256-derived per-trajectory RNG",
        "conditioning_modes_assigned": False,
        "memories_retrieved": False,
        "files": {"samples": "train_samples.jsonl", "trajectories": "trajectories.jsonl"},
    }
    fps_counts = Counter()
    history_min, history_max = args.expected_frames, 0
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    print(f"Indexing {len(keys)} listed trajectories with {args.workers} workers", flush=True)
    try:
        with (
            (staging / "train_samples.jsonl").open("w", encoding="utf-8") as samples_file,
            (staging / "trajectories.jsonl").open("w", encoding="utf-8") as trajectories_file,
            ThreadPoolExecutor(max_workers=args.workers) as executor,
        ):
            records = executor.map(
                lambda key: index_trajectory(extracted_root, key, args.expected_frames), keys,
            )
            for count, trajectory in enumerate(records, 1):
                write_jsonl_row(trajectories_file, trajectory)
                fps_counts[str(trajectory["fps"])] += 1
                for sample in make_samples(
                    trajectory, args.target_frames, args.samples_per_trajectory, args.seed,
                ):
                    write_jsonl_row(samples_file, sample)
                    history = sample["memory_candidate_count"]
                    history_min, history_max = min(history_min, history), max(history_max, history)
                    summary["sample_count"] += 1
                    summary["empty_history_sample_count"] += int(history == 0)
                if count == 1 or count % 100 == 0 or count == len(keys):
                    print(f"Validated {count}/{len(keys)} trajectories; {summary['sample_count']} samples", flush=True)
        summary["fps_trajectory_counts"] = dict(sorted(fps_counts.items()))
        summary["memory_candidate_count_range"] = [history_min, history_max]
        (staging / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        if output.exists():
            raise FileExistsError(f"output appeared during processing: {output}")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"Saved {summary['sample_count']} samples to {output}", flush=True)
    return output


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--trajectory-list", type=Path, help="Defaults to completed_trajectories.txt")
    parser.add_argument("--output-dir", type=Path, help="New output directory, outside the dataset")
    parser.add_argument("--expected-frames", type=int, default=972)
    parser.add_argument("--target-frames", type=int, default=243)
    parser.add_argument("--samples-per-trajectory", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if min(args.expected_frames, args.target_frames, args.samples_per_trajectory, args.workers) < 1:
        parser.error("frame counts, samples-per-trajectory, and workers must be positive")
    if args.samples_per_trajectory > args.expected_frames - args.target_frames + 1:
        parser.error("not enough valid target starts for the requested number of strata")
    return args


def main() -> None:
    try:
        prepare(parse_args())
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()

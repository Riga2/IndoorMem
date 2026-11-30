"""Floorplan DSL geometry and causal memory caches for Ref2VA inference.

Uses the supplied optical camera matrices verbatim (including pitch), with no
ProcTHOR agent-height offset. Door angles follow the DSL's linear interpolation.
Only camera/geometry/control data are read; historical RGB comes from inference.
"""
from indoormem.paths import source_path, source_key
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from indoormem.data import manifest
from indoormem.data.seeds import camera_generation_seed, camera_memory_shuffle_seeds, clip_generation_seed
import indoormem.pipeline as base
import indoormem.geometry.scene as house
import indoormem.geometry.visibility as geometry
import indoormem.memory.retrieval as cells


SCHEMA = "floorplan.ref2va_memory.v1"


def read_json(path):
    return json.loads(Path(path).read_text())


class FloorplanScene(geometry.Scene):
    def __init__(self, document, camera, motion=None):
        if document.get("schema") != "floorplan.exploration_geometry.v1" or document.get("units") != "meters":
            raise ValueError("Expected floorplan.exploration_geometry.v1 in meters")
        if motion is not None and (motion.get("schema") != "floorplan.door_motion.v1" or motion["doors"] != document["doors"]
                or motion["door_height"] != document["door_height"]
                or motion["door_thickness"] != document["door_thickness"]):
            raise ValueError("Door motion and scene geometry disagree")
        self.door_specs = document["doors"]
        self.door_height = float(document["door_height"])
        self.door_thickness = float(document["door_thickness"])
        wall_height = float(document["wall_height"])
        if not all(math.isfinite(v) and v > 0 for v in (self.door_height, self.door_thickness, wall_height)):
            raise ValueError("Invalid floorplan heights/thickness")
        rectangles = []
        for item in document["rectangles"]:
            segment = np.asarray(item["segment"], dtype=float)
            bottom, top = float(item["bottom"]), float(item["top"])
            if (segment.shape != (2, 2) or not np.isfinite(segment).all()
                    or np.linalg.norm(segment[1] - segment[0]) < 1e-8
                    or not math.isfinite(bottom) or not math.isfinite(top) or top <= bottom):
                raise ValueError("Invalid floorplan rectangle")
            rectangles.append(house.Rectangle(tuple(map(tuple, segment)), bottom, top, int(item["label"])))
        polygons = []
        for room in document["rooms"]:
            polygon = np.asarray(room["polygon"], dtype=float)
            if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
                raise ValueError("Invalid room polygon")
            polygons.append(tuple(map(tuple, polygon)))
        doors = []
        for item in self.door_specs:
            if not item["leaves"]:
                raise ValueError(f"Door {item['id']} has no leaves")
            for leaf in item["leaves"]:
                segment = np.asarray([leaf["hinge"], leaf["closed_tip"]], dtype=float)
                angle = float(leaf["signed_angle_degrees"])
                if (segment.shape != (2, 2) or not np.isfinite(segment).all()
                        or np.linalg.norm(segment[1] - segment[0]) < 1e-8
                        or not math.isfinite(angle) or not 0 < abs(angle) <= 180):
                    raise ValueError(f"Invalid analytic door leaf: {item['id']}")
            doors.append(SimpleNamespace(id=item["id"], interactive=True,
                         initial_openness=float(item["initial_openness"]), leaves=len(item["leaves"])))
        ids = {door.id for door in doors}
        if len(ids) != len(doors):
            raise ValueError("Duplicate floorplan door IDs")
        for frame in camera["frames"]:
            matrix = np.asarray(frame["camera_to_world_matrix"], dtype=float)
            inverse = np.asarray(frame["world_to_camera_matrix"], dtype=float)
            position = np.asarray([frame["camera"]["position"][k] for k in ("x", "y", "z")])
            if (matrix.shape != (4, 4) or inverse.shape != (4, 4)
                    or not np.isfinite(matrix).all() or not np.isfinite(inverse).all()
                    or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
                    or not np.allclose(matrix @ inverse, np.eye(4), atol=1e-6)
                    or not np.allclose(matrix[:3, 3], position, atol=1e-7)
                    or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6)
                    or set(frame["door_openness"]) != ids):
                raise ValueError(f"Invalid camera matrix/door state at frame {frame['frame_index']}")
        model = house.Geometry(house._group_rectangles(rectangles),
            {(0.0, house.FLOOR): polygons, (wall_height, house.CEILING): polygons}, doors, [], len(rectangles))
        super().__init__(model, camera["frames"], camera_y_offset=0.0,
                         settings=geometry.GeometrySettings(door_thickness=self.door_thickness))

    def frame_rectangles(self, index):
        state = tuple(self.openness[index])
        if state not in self.rectangles:
            moving = []
            for door, openness in zip(self.door_specs, state):
                for leaf in door["leaves"]:
                    hinge, closed = np.asarray(leaf["hinge"]), np.asarray(leaf["closed_tip"])
                    angle = math.radians(leaf["signed_angle_degrees"]) * openness
                    rotation = np.asarray([[math.cos(angle), -math.sin(angle)],
                                           [math.sin(angle), math.cos(angle)]])
                    tip = hinge + rotation @ (closed - hinge)
                    delta = tip - hinge
                    normal = np.asarray([-delta[1], delta[0]]) / np.linalg.norm(delta) * self.door_thickness / 2
                    points = [hinge + normal, tip + normal, tip - normal, hinge - normal]
                    for a, b in zip(points, [*points[1:], points[0]]):
                        moving.append((*a, *b, 0.0, self.door_height))
            self.rectangles[state] = np.concatenate((self.static, np.asarray(moving).reshape(-1, 6)))
        return self.rectangles[state]


def visibility_maps(scene, frame, grid, settings, occupancy):
    """Training's horizontal cell support projected through the full camera pose.

    The slice stays at optical height; its rays lie on the actual image horizon,
    which need not be the principal row when the camera has pitch or roll.
    """
    intr, rotation, origin3 = scene.cameras[frame]
    if abs(rotation[1, 1]) < 1e-6:
        raise ValueError("Horizontal-cell retrieval cannot use a vertical image horizon")
    origin, height = origin3[[0, 2]], float(origin3[1])
    rectangles = scene.frame_rectangles(frame)
    key = (tuple(scene.openness[frame]), height)
    if key not in occupancy:
        occupancy[key] = cells.occupied_cells(rectangles, height, grid)
    delta = grid.centers - origin
    camera = np.column_stack((delta[:, 0], np.zeros(len(delta)), delta[:, 1])) @ rotation
    z = camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = camera[:, 0] / z * intr["fx"] + intr["cx"]
        v = -camera[:, 1] / z * intr["fy"] + intr["cy"]
    eligible = (grid.inside & ~occupancy[key] & (z >= settings.near_depth) & (z <= settings.max_depth)
                & (u >= -.5) & (u < intr["width"] - .5) & (v >= -.5) & (v < intr["height"] - .5))
    selected = np.flatnonzero(eligible)
    visible = np.zeros(len(delta), bool)
    if len(selected):
        depths, _, _ = cells.trace2d(origin, delta[selected] / z[selected, None], rectangles, height,
                                     settings.near_depth, settings.max_depth + 1e-6)
        visible[selected] = depths >= z[selected] - 1e-7
    half_fov = math.atan(intr["width"] / (2 * intr["fx"]))
    angle = np.abs(np.arctan2(camera[:, 0], z))
    angle_weight = np.exp(-.5 * (angle / max(math.radians(5), .75 * half_fov)) ** 2)
    distance_weight = settings.minimum_distance_weight + (1 - settings.minimum_distance_weight) * np.exp(
        -np.linalg.norm(delta, axis=1) / settings.distance_scale)
    floor = np.rint(visible * angle_weight * distance_weight * 255).astype(np.uint8)
    columns = np.linspace(0, intr["width"] - 1, settings.ray_count)
    x = (columns - intr["cx"]) / intr["fx"]
    y = -(rotation[1, 0] * x + rotation[1, 2]) / rotation[1, 1]
    horizon_v = -y * intr["fy"] + intr["cy"]
    rays = (np.column_stack((x, y, np.ones(len(x)))) @ rotation.T)[:, [0, 2]]
    depth, hit_id, side = cells.trace2d(origin, rays, rectangles, height, settings.near_depth, settings.max_depth)
    points = origin + rays * depth[:, None]
    cols = np.floor((points[:, 0] - grid.min_x) / grid.cell_size).astype(int)
    rows = np.floor((points[:, 1] - grid.min_z) / grid.cell_size).astype(int)
    offset = np.abs(columns - intr["cx"]) / (intr["width"] / 2)
    weights = np.rint(255 * np.exp(-.5 * (offset / .72) ** 2) * (settings.minimum_distance_weight +
                      (1 - settings.minimum_distance_weight) * np.exp(-depth / settings.distance_scale))).astype(np.uint8)
    surface = np.zeros((grid.size, grid.size), np.uint8)
    ids, sides = np.full(surface.shape, -1, np.int32), np.zeros(surface.shape, np.int8)
    for i, (row, col) in enumerate(zip(rows, cols)):
        if (hit_id[i] >= 0 and -.5 <= horizon_v[i] < intr["height"] - .5
                and 0 <= row < grid.size and 0 <= col < grid.size and weights[i] > surface[row, col]):
            surface[row, col], ids[row, col], sides[row, col] = weights[i], hit_id[i], side[i]
    surface, ids, sides = cells.dilate_surface(surface, ids, sides, settings.surface_dilation)
    return floor, surface.ravel(), ids.ravel(), sides.ravel()


def build_bank(scene, settings):
    settings.validate()
    grid = cells.make_grid(scene, settings)
    shape = (len(scene.frames), grid.size ** 2)
    arrays = [np.empty(shape, dtype=dtype) for dtype in (np.uint8, np.uint8, np.int32, np.int8)]
    occupancy = {}
    for index in range(len(scene.frames)):
        for array, values in zip(arrays, visibility_maps(scene, index, grid, settings, occupancy)):
            array[index] = values
        if index % 100 == 0:
            print(f"Memory visibility: {index + 1}/{len(scene.frames)} camera poses", flush=True)
    return cells.Bank(scene, grid, *arrays)


def load_scene(directory):
    directory = Path(directory)
    motion = None if (directory / 'manifest.json').exists() else read_json(directory / 'door_motion.json')
    return FloorplanScene(read_json(directory / 'scene_geometry.json'), read_json(directory / 'camera.json'), motion)


def clip_windows(frame_count):
    """All complete 243-frame clips, with one shared boundary frame."""
    if type(frame_count) is not int or frame_count < 243:
        raise ValueError("Floorplan timeline must contain at least 243 frames")
    return tuple((start, start + 243) for start in range(0, frame_count - 242, 242))


def _legacy_sources(source, workers):
    """Read existing prepared directories without rewriting them."""
    camera = read_json(source / "camera.json")
    plan = read_json(source / "DSL_PLAN_COMPLETE.json")
    reference = source / "semantic_depth_reference"
    completion = read_json(reference / "REFERENCE_COMPLETE.json")
    metadata = read_json(reference / "reference_metadata.json")
    if (camera.get("schema") != "floorplan.exploration_camera.v1" or not camera.get("baked_timeline")
            or plan.get("schema") != "floorplan.exploration_plan_complete.v1"
            or metadata.get("schema") != "floorplan.semantic_depth_reference.v1"
            or completion.get("schema") != "floorplan.reference_complete.v1"):
        raise ValueError("Expected floorplan camera, plan and semantic-depth metadata schemas")
    frame_count = camera.get("frame_count")
    clip_windows(frame_count)
    if any(doc.get("frame_count") != frame_count for doc in (plan, metadata, completion)):
        raise ValueError("Camera, plan and reference frame counts disagree")
    if any(float(doc["fps"]) != 24 for doc in (camera, plan, metadata)):
        raise ValueError("Floorplan inference requires 24 FPS")
    if (metadata["width"], metadata["height"]) != (832, 480):
        raise ValueError("Reference video must be 832x480")
    if len(camera["frames"]) != frame_count or len(metadata["frames"]) != frame_count:
        raise ValueError("Camera/control timeline is incomplete")
    for i, frame in enumerate(camera["frames"]):
        if frame["frame_index"] != i or abs(frame["timestamp_seconds"] - i / 24) > 1e-7:
            raise ValueError(f"Non-contiguous camera timeline at {i}")
    required = {"floorplan.dsl", "floorplan.json", "scene_geometry.json", "camera.json", "exploration_plan.json", "door_motion.json"}
    declared = set(plan["files_sha256"])
    # Manual replay adds the recorded trajectory to the renderer's provenance.
    # Verify it too, while keeping the six geometry/camera inputs mandatory.
    if (not required <= declared or declared - required - {"manual_trajectory.json"}
            or metadata["plan_files_sha256"] != plan["files_sha256"]):
        raise ValueError("Control video and exploration plan do not share geometry/camera sources")
    sources = {name: base.file_digest(source / name) for name in sorted(declared)}
    if sources != plan["files_sha256"]:
        raise ValueError("Source geometry/camera changed since reference rendering")
    for name, expected in (("reference_metadata.json", completion["metadata_sha256"]),
                           ("semantic_depth.mp4", completion["video_sha256"])):
        actual = base.file_digest(reference / name)
        if actual != expected:
            raise ValueError(f"Reference checksum mismatch: {name}")
        sources["semantic_depth_reference/" + name] = actual

    def check_control(item):
        index, record = item
        name = f"frames/{index:06d}.png"
        if record["frame_index"] != index or record["png"] != name:
            raise ValueError(f"Control timeline/path mismatch: {index}")
        path = reference / name
        if base.file_digest(path) != record["png_sha256"]:
            raise ValueError(f"Control frame checksum mismatch: {path}")
        with Image.open(path) as image:
            if image.size != (832, 480):
                raise ValueError(f"Control frame dimensions changed: {path}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(check_control, enumerate(metadata["frames"])))
    return camera, sources


def prepare(args):
    source = args.source_dir
    if (source / 'manifest.json').exists():
        record = manifest.validate(source, workers=args.workers)
        camera = read_json(source / 'camera.json')
        if (camera.get('schema') != 'floorplan.exploration_camera.v1' or not camera.get('baked_timeline')):
            raise ValueError('Expected a baked floorplan camera timeline')
        for i, frame in enumerate(camera['frames']):
            if frame['frame_index'] != i or abs(frame['timestamp_seconds'] - i / 24) > 1e-7:
                raise ValueError(f'Non-contiguous camera timeline at {i}')
        sources = dict(record['files_sha256'], **{'manifest.json': base.file_digest(source / 'manifest.json')})
    else:
        camera, sources = _legacy_sources(source, args.workers)
    generation_seed = camera_generation_seed(camera)
    frame_count = camera['frame_count']
    windows = clip_windows(frame_count)
    memory_shuffle_seeds = camera_memory_shuffle_seeds(camera, len(windows))
    if args.initial_image is not None:
        from indoormem.data.conditioning import load_rgb
        load_rgb(args.initial_image)
    if not args.lora_checkpoint.is_file():
        raise FileNotFoundError(args.lora_checkpoint)
    # Check full pose matrices and analytic doors even in the validate stage.
    load_scene(source)
    captions = read_json(args.captions)
    keys = {name.rsplit("/", 1)[0] for name in captions}
    if len(keys) != 1:
        raise ValueError("Caption file must describe exactly one floorplan trajectory")
    key = next(iter(keys))
    parts = Path(key).parts
    if len(parts) != 2 or Path(key).is_absolute() or any(part in (".", "..") for part in parts):
        raise ValueError("Caption keys must be scene/trajectory/frames_START_STOP")
    if args.trajectory_key and set(args.trajectory_key) != {key}:
        raise ValueError(f"Only {key} is present in the supplied captions")
    trajectory = dict(schema="floorplan.ref2va_trajectory.v1", trajectory_key=key,
        scene_id=parts[0], trajectory_id=parts[1], trajectory_dir=str(source),
        camera_path=str(source / "camera.json"), camera_timeline="rendered", fps=24,
        frame_start=0, frame_count=frame_count, source_sha256=sources,
        floorplan_code_sha256={p.name: base.file_digest(p) for p in
            (Path(__file__), source_path("indoormem.runtime.single"))})
    if generation_seed is not None:
        trajectory["generation_seed"] = generation_seed
    if memory_shuffle_seeds is not None:
        trajectory["memory_shuffle_seeds"] = memory_shuffle_seeds
    samples = []
    for index, (start, stop) in enumerate(windows):
        sample_id = f"{key}/frames_{start:06d}_{stop:06d}"
        if not isinstance(captions.get(sample_id), str) or not captions[sample_id].strip():
            raise ValueError(f"Missing/empty caption: {sample_id}")
        samples.append(dict(schema="floorplan.ref2va_window.v1", sample_id=sample_id, caption_key=sample_id,
            trajectory_key=key, trajectory_dir=str(source), scene_id=parts[0], trajectory_id=parts[1],
            clip_index=index, target_start=start, target_stop=stop, first_frame_index=start,
            target_frame_indices=list(range(start, stop)), memory_candidate_indices=list(range(start)),
            memory_candidate_count=start, memory_policy="strictly_before_target_start", fps=24))
        if memory_shuffle_seeds is not None:
            samples[-1]["memory_shuffle_seed"] = memory_shuffle_seeds[index]
    if set(captions) != {row["sample_id"] for row in samples}:
        raise ValueError(f"Caption keys must match all {len(windows)} complete 243-frame windows: {windows}")
    cache = base.door_relevance_cache(
        args.cache_dir / base.digest(dict(sources=sources, key=key, windows=windows))[:12],
        args.door_relevance_mode)
    print(json.dumps(dict(trajectory=key, clips=len(windows), source_frames=frame_count,
        first_clip_generation_seed=clip_generation_seed(trajectory, args.generation_seed, 0),
        output_frames=windows[-1][1], omitted_source_frames=list(range(windows[-1][1], frame_count)), fps=24,
        initial_image=str(args.initial_image) if args.initial_image is not None else None,
        initial_condition="picture1-video-text" if args.initial_image is not None else "video-text",
        historical_rgb=("supplied frame zero and generated frames only" if args.initial_image is not None
                        else "generated frames only"), cache_dir=str(cache)), indent=2), flush=True)
    return [trajectory], samples, captions, cache


def cache_config(trajectory, samples, door_relevance_mode='strict'):
    import indoormem.relevance.visibility as fast
    files = [Path(__file__), *(source_path(name) for name in (
        "indoormem.geometry.scene", "indoormem.geometry.visibility", "indoormem.memory.retrieval",
        "indoormem.relevance.visibility", "indoormem.relevance.door_motion",
        "indoormem.memory.precompute", "indoormem.relevance.precompute"))]
    return dict(schema=SCHEMA, sources=trajectory["source_sha256"], samples=samples,
        camera_y_offset=0.0, camera_rotation="saved full camera_to_world_matrix",
        door_interpolation="linear angle = signed_angle_degrees * openness",
        retrieval=asdict(cells.Settings(floor_weight=.5, query_anchors=243)),
        relevance=asdict(fast.Settings(door_relevance_mode=door_relevance_mode)),
        code_sha256={source_key(p): base.file_digest(p) for p in files})


def validate_cache(trajectory, samples, cache, door_relevance_mode='strict'):
    if read_json(cache / "run.json") != cache_config(trajectory, samples, door_relevance_mode):
        raise ValueError("Floorplan cache inputs/settings/code changed; use a new --cache-dir")


def precompute(args, trajectory, samples, cache):
    import indoormem.relevance.visibility as fast
    import indoormem.memory.precompute as memory_io
    import indoormem.relevance.precompute as mask_io

    config = cache_config(trajectory, samples, args.door_relevance_mode)
    cache.mkdir(parents=True, exist_ok=True)
    lock = cache / ".precompute.lock"
    with lock.open("x"):
        pass
    try:
        run_path = cache / "run.json"
        if run_path.exists():
            validate_cache(trajectory, samples, cache, args.door_relevance_mode)
        elif any(p != lock for p in cache.iterdir()):
            raise ValueError("Nonempty floorplan cache without run.json; choose a new --cache-dir")
        else:
            base.write_json(run_path, config)
        scene = load_scene(args.source_dir)
        settings = cells.Settings(**config["retrieval"])
        relevance = fast.Settings(**config["relevance"])
        fingerprint = base.digest(config)
        bank = projector = None
        rows = []
        for sample in samples:
            tag = sample["sample_id"].rsplit("/", 1)[1]
            retrieval_path = cache / "memory" / (tag + ".json")
            identity = base.digest(dict(config=fingerprint, sample=sample))
            if retrieval_path.exists():
                retrieval = read_json(retrieval_path)
                if retrieval["fingerprint"] != identity:
                    raise ValueError(f"Changed memory retrieval: {retrieval_path}")
            else:
                if not sample["memory_candidate_indices"]:
                    memories, diagnostics = [], dict(stop_reason="no_history")
                else:
                    if bank is None:
                        path = cache / "memory/cell_maps.npz"
                        if path.exists():
                            bank = memory_io.read_maps(path, scene, settings, fingerprint)
                        else:
                            bank = build_bank(scene, settings)
                            memory_io.write_maps(path, bank, fingerprint)
                    memories, diagnostics = cells.retrieve(bank, sample["target_frame_indices"],
                                                            sample["memory_candidate_indices"], settings)
                retrieval = dict(fingerprint=identity, sample_id=sample["sample_id"],
                    retrieved_memory_indices=memories, retrieval=diagnostics)
                base.write_json(retrieval_path, retrieval)
            memories = retrieval["retrieved_memory_indices"]
            mask_io.reference_identity(sample, memories)
            if len(memories) != len(set(memories)):
                raise ValueError("Duplicate memory frames in cache")
            path = cache / "relevance/masks" / (tag + ".npz")
            record_path = cache / "relevance/records" / (tag + ".json")
            mask_fingerprint = base.digest(dict(identity=identity, retrieval_sha256=base.file_digest(retrieval_path)))
            if record_path.exists():
                record = read_json(record_path)
                if record["fingerprint"] != mask_fingerprint:
                    raise ValueError(f"Changed mask provenance: {record_path}")
                mask_io.verify_relevance(path, sample, memories, mask_fingerprint, record["sha256"], relevance)
            else:
                if projector is None:
                    depth, _ = mask_io.load_depth_bank(cache / "relevance/depth.npz", scene, relevance, fingerprint)
                    projector = fast.Projector(scene, depth, relevance, args.device)
                fractions, stats = mask_io.reference_fractions(projector, sample, memories)
                mask = mask_io.write_relevance(path, fractions, sample, memories, mask_fingerprint,
                                               relevance.minimum_visible_fraction, relevance.door_relevance_mode)
                record = dict(schema=mask_io.SCHEMA, fingerprint=mask_fingerprint, sample_id=sample["sample_id"],
                    sha256=base.file_digest(path), memory_indices=memories, stats=stats,
                    picture1_allowed_fraction=float(mask[:, 0].mean()))
                base.write_json(record_path, record)
            rows.append(dict(sample, memory_count=len(memories), retrieved_memory_indices=memories,
                memory_precompute_record=str(retrieval_path), memory_retrieval=retrieval["retrieval"],
                relevance_mask_path=str(path), relevance_precompute_record=str(record_path)))
            print(f"{sample['sample_id']}: memory indices={memories}; Picture 1 relevance cached", flush=True)
        base.freeze_jsonl(cache / "relevance/memory_samples_with_relevance.jsonl", rows)
        base.write_json(cache / "summary.json", dict(trajectory=trajectory["trajectory_key"], clips=len(rows),
            memories={r["sample_id"]: r["retrieved_memory_indices"] for r in rows},
            reference_mask_shape=[72, 9, 15, 26], rgb_history_precomputed=False))
    finally:
        lock.unlink()

#!/usr/bin/env python3
"""Precompute historical RGB memories, optionally with H3 patch relevance masks.

Run with the minimax-h3 Python environment (numpy, Pillow, numba). Inputs are the
frozen target-window manifests; no target or memory candidate is resampled.
"""
from __future__ import annotations
from indoormem.paths import PROJECT_ROOT as PROJECT_ROOT_PATH, source_path
import os
# Ray tracing is single-threaded per process; prevent small BLAS calls from
# creating hundreds of threads on the batch host.
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import numpy as np

import indoormem.geometry.scene as house_geo
import indoormem.geometry.visibility as geo

ROOT = PROJECT_ROOT_PATH
DEFAULT_INPUT = ROOT/'outputs/procthor_exploration_target_windows/f243_k6_seed42'
DEFAULT_DOOR_MOTION = (PROJECT_ROOT_PATH / 'data')
SCHEMA = 'procthor.exploration_memory.v3'
AXES = ['target_latent_time', 'memory_slot', 'memory_patch_y', 'memory_patch_x']


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)



def compatible_resume_config(previous, current):
    """Resume only an identical v3 run; missing-frame and guessed-motion caches are invalid."""
    if previous.get('schema') != SCHEMA or current.get('schema') != SCHEMA:
        raise ValueError('legacy door geometry cache cannot be resumed; rebuild memory with calibrated door motion and fixed-frame occlusion in a clean --output-dir')
    if previous != current:
        raise ValueError('existing run inputs/code/retrieval settings differ; choose a new --output-dir')
    return previous, None



def sample_tag(sample):
    return f"frames_{sample['target_start']:06d}_{sample['target_stop']:06d}"


def validate_sample(sample, trajectory):
    key = trajectory['trajectory_key']
    start, stop = sample['target_start'], sample['target_stop']
    target, candidates = sample['target_frame_indices'], sample['memory_candidate_indices']
    if any(type(i) is not int for i in [start, stop, *target, *candidates]):
        raise ValueError('frame IDs must be integers')
    if sample['trajectory_key'] != key or sample['scene_id']+'/'+sample['trajectory_id'] != key:
        raise ValueError('sample/trajectory identity mismatch')
    expected_id = key+'/'+sample_tag(sample)
    if sample['sample_id'] != expected_id or sample['caption_key'] != expected_id:
        raise ValueError('sample/caption key must identify its exact target window')
    if stop-start != 243 or target != list(range(start, stop)):
        raise ValueError(f'{expected_id}: expected 243 contiguous target frames')
    if not 0 <= start < stop <= trajectory['frame_count']:
        raise ValueError(f'{expected_id}: target outside trajectory')
    if candidates != sorted(set(candidates)) or any(not 0 <= i < start for i in candidates):
        raise ValueError(f'{expected_id}: memory candidates must be unique, sorted, and strictly historical')
    if sample['memory_candidate_count'] != len(candidates) or sample['first_frame_index'] != start:
        raise ValueError(f'{expected_id}: candidate count/first-frame mismatch')
    for field in ('trajectory_dir', 'rgb_dir', 'camera_path'):
        if Path(sample[field]).resolve() != Path(trajectory[field]).resolve():
            raise ValueError(f'{expected_id}: {field} differs from trajectory manifest')
    if sample['target_rgb_filenames'] != [trajectory['rgb_filenames'][str(i)] for i in target]:
        raise ValueError(f'{expected_id}: target RGB mapping differs from trajectory manifest')


def load_inputs(input_dir, limit_samples=None, trajectory_key=None, scene_id=None):
    trajectories = {}
    with (input_dir/'trajectories.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = row['trajectory_key']
            if key in trajectories or key != row['scene_id']+'/'+row['trajectory_id']:
                raise ValueError('duplicate or inconsistent trajectory identity')
            if row['frame_start'] != 0:
                raise ValueError('this renderer requires the zero-based rendered camera timeline')
            trajectories[key] = row
    groups, seen = defaultdict(list), set()
    total, selected = 0, 0
    with (input_dir/'train_samples.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            total += 1
            if row['sample_id'] in seen:
                raise ValueError('duplicate sample ID in input')
            seen.add(row['sample_id'])
            validate_sample(row, trajectories[row['trajectory_key']])
            if scene_id and row['scene_id'] != scene_id:
                continue
            if trajectory_key and row['trajectory_key'] != trajectory_key:
                continue
            if limit_samples is not None and selected >= limit_samples:
                continue
            groups[row['trajectory_key']].append(row)
            selected += 1
    if not groups:
        raise ValueError('no samples selected')
    return trajectories, groups, total


def load_scene(trajectory, geometry_settings, camera_y_offset, door_motion_root=DEFAULT_DOOR_MOTION):
    directory = Path(trajectory['trajectory_dir']).resolve()
    paths = {name: directory/name for name in ('camera.json', 'house.json', 'render_metadata.json', 'RENDER_COMPLETE.json')}
    if Path(trajectory['camera_path']).resolve() != paths['camera.json']:
        raise ValueError('use rendered camera.json, not planning camera_params.json')
    source_hashes = {name: house_geo.fingerprint(path) for name, path in paths.items()}
    camera, house, rendered = (read_json(paths[name]) for name in ('camera.json', 'house.json', 'render_metadata.json'))
    completion = read_json(paths['RENDER_COMPLETE.json'])
    frames = camera['frames']
    count = trajectory['frame_count']
    if (camera.get('schema') != 'procthor.ego_camera.v1' or camera.get('baked_timeline') is not True
            or len(frames) != count or camera['frame_count'] != count
            or len(rendered['frames']) != count or rendered['frame_count'] != count
            or completion['frame_count'] != count):
        raise ValueError(f'{directory}: rendered timeline length/schema mismatch')
    fps = trajectory['fps']
    if any(float(x['fps']) != fps for x in (camera, rendered, completion)):
        raise ValueError('camera/render/sample FPS mismatch')
    for i, (frame, record) in enumerate(zip(frames, rendered['frames'])):
        if (frame['frame_index'] != i or record['sequence_index'] != i
                or abs(frame['timestamp_seconds']-i/fps) > 1e-7
                or record['saved_camera'] != frame['camera']
                or record['door_openness'] != frame['door_openness']):
            raise ValueError(f'{directory}: RGB/camera/door mismatch at rendered frame {i}')
    motion_path = Path(door_motion_root).resolve()/trajectory['trajectory_key']/'door_motion.json'
    if not motion_path.is_file():
        raise ValueError(f'missing required door-motion calibration: {motion_path}; no guessed-direction fallback')
    # Hash the exact bytes parsed, so a concurrent edit cannot separate the
    # loaded geometry from its recorded source fingerprint.
    motion_bytes = motion_path.read_bytes()
    source_hashes['door_motion.json'] = hashlib.sha256(motion_bytes).hexdigest()
    motion = json.loads(motion_bytes)
    calibrated = house_geo.calibrated_door_leaves(house, motion, source_hashes['house.json'], trajectory['trajectory_key'])
    model = house_geo.build_geometry(house, camera, rendered, windows=True, door_motion=calibrated)
    calibration = None
    reference = directory/'semantic_depth_reference/reference_metadata.json'
    if camera_y_offset == 'auto' and reference.is_file():
        metadata = read_json(reference)
        signature = metadata.get('signature', {})
        hashes = signature.get('plan_files_sha256', {})
        if (all(hashes.get(name) == source_hashes[name] for name in ('camera.json', 'house.json'))
                and signature.get('render_metadata_sha256') == source_hashes['render_metadata.json']):
            calibration = metadata['camera_height_calibration']
    if calibration is None:
        calibration = house_geo.resolve_offset(directory, camera, rendered, model, camera_y_offset)
    offset = float(calibration['offset_meters'])
    if not math.isfinite(offset):
        raise ValueError('non-finite optical camera height correction')
    # Record calibration evidence too, so resumed results cannot silently use a
    # changed optical offset or different original depth-preview files.
    for name, expected in calibration.get('depth_samples_sha256', {}).items():
        if house_geo.fingerprint(directory/name) != expected:
            raise ValueError(f'camera calibration depth preview changed: {directory/name}')
    scene = geo.Scene(model, frames, offset, geometry_settings)
    state_changes = np.count_nonzero(np.any(np.abs(np.diff(scene.openness, axis=0)) > 1e-8, axis=1))
    provenance = {'source_sha256': source_hashes, 'camera_height_calibration': calibration,
                  'door_count': len(model.doors), 'door_state_change_frame_count': int(state_changes),
                  'door_policy': 'unity_calibrated_rigid_panels_quaternion_nlerp_v1',
                  'fixed_door_frame_policy': 'wall_aperture_minus_closed_panel_envelope_v1',
                  'fixed_door_frame_count': len(calibrated),
                  'door_motion_calibration': {
                      'path': str(motion_path), 'sha256': source_hashes['door_motion.json'],
                      'schema': motion['schema'], 'calibration_version': motion['calibration_version'],
                      'unity_commit_id': motion['unity_commit_id'], 'ai2thor_version': motion['ai2thor_version'],
                      'coordinate_convention': motion['coordinate_convention'],
                      'calibrated_door_count': len(calibrated),
                      'calibrated_leaf_count': sum(map(len, calibrated.values())),
                      'max_vertex_residual_meters': max((leaf['max_vertex_residual_meters'] for d in motion['doors'] for leaf in d['leaves']), default=0.0)},
                  'geometry_scope': 'house walls/apertures, fixed planar frame proxies inferred from closed panel envelopes, measured rigid door panels; static noninteractive doors and opaque windows are proxies; room floors/ceilings; no furniture or exact panel/frame mesh'}
    return scene, provenance


def validate_retrieved(record, sample, settings):
    selected = record['retrieved_memory_indices']
    if (any(type(i) is not int for i in selected) or len(selected) > settings.k
            or len(selected) != len(set(selected)) or not set(selected).issubset(sample['memory_candidate_indices'])):
        raise ValueError('retrieved frames are not a unique subset of historical candidates')
    if any(abs(a-b) < settings.min_frame_gap for i, a in enumerate(selected) for b in selected[i+1:]):
        raise ValueError('retrieved frames violate minimum frame gap')


def write_mask(path, mask, sample, memories, fingerprint):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    valid = np.arange(8) < len(memories)
    indices = np.full(8, -1, dtype=np.int64)
    indices[:len(memories)] = memories
    ids = [f"{sample['trajectory_key']}/frame_{i:06d}" for i in memories]+['']*(8-len(memories))
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, mask=mask, slot_valid=valid, memory_ids=np.asarray(ids),
                memory_frame_indices=indices, memory_global_frame_indices=indices,
                target_frame_indices=np.asarray(sample['target_frame_indices'], dtype=np.int64),
                target_global_frame_indices=np.asarray(sample['target_frame_indices'], dtype=np.int64),
                latent_frame_spans=geo.latent_frame_spans(), first_frame_index=np.asarray(sample['first_frame_index']),
                sample_id=np.asarray(sample['sample_id']), fingerprint=np.asarray(fingerprint))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def verify_mask(path, sample, memories, fingerprint, expected_sha):
    if house_geo.fingerprint(path) != expected_sha:
        raise ValueError(f'mask checksum mismatch: {path}')
    with np.load(path, allow_pickle=False) as arrays:
        mask, valid = arrays['mask'], arrays['slot_valid']
        expected = np.full(8, -1, dtype=np.int64)
        expected[:len(memories)] = memories
        expected_ids = [f"{sample['trajectory_key']}/frame_{i:06d}" for i in memories]+['']*(8-len(memories))
        if (mask.shape != (72, 8, 15, 26) or mask.dtype != np.bool_ or valid.dtype != np.bool_
                or arrays['memory_ids'].tolist() != expected_ids
                or not np.array_equal(arrays['memory_global_frame_indices'], expected)
                or not np.array_equal(arrays['target_global_frame_indices'], sample['target_frame_indices'])
                or arrays['first_frame_index'].item() != sample['first_frame_index']
                or not np.array_equal(valid, np.arange(8) < len(memories))
                or mask[:, ~valid].any() or not np.array_equal(arrays['memory_frame_indices'], expected)
                or not np.array_equal(arrays['target_frame_indices'], sample['target_frame_indices'])
                or not np.array_equal(arrays['latent_frame_spans'], geo.latent_frame_spans())
                or arrays['sample_id'].item() != sample['sample_id']
                or arrays['fingerprint'].item() != fingerprint):
            raise ValueError(f'mask identity/shape/padding mismatch: {path}')


def process_trajectory(job):
    try:
        return _process_trajectory(job)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise ValueError(f"{job[0]['trajectory_key']}: {error}") from error


def _process_trajectory(job):
    trajectory, samples, config, output, with_relevance, mask_options = job
    output = Path(output)
    retrieval = geo.RetrievalSettings(**config['retrieval'])
    mask_settings = geo.MaskSettings(**mask_options)
    scene, provenance = load_scene(trajectory, geo.GeometrySettings(**config['geometry']), config['camera_y_offset'], config['door_motion_root'])
    source_fingerprint = digest_json({'config': config, 'provenance': provenance})
    directory = output/'records'/trajectory['trajectory_key']
    geometry_path = directory/'geometry.json'
    if geometry_path.exists() and read_json(geometry_path) != provenance:
        raise ValueError(f'existing geometry sources/calibration changed: {geometry_path}; use a new output directory')
    if not geometry_path.exists():
        atomic_json(geometry_path, provenance)
    counts = Counter()
    for sample in samples:
        started = time.monotonic()
        record_path = directory/(sample_tag(sample)+'.json')
        fingerprint = digest_json({'source': source_fingerprint, 'sample': sample})
        if record_path.is_file():
            record = read_json(record_path)
            if record.get('fingerprint') != fingerprint:
                raise ValueError(f'existing retrieval inputs/settings changed: {record_path}; use a new output directory')
            validate_retrieved(record, sample, retrieval)
            reused = True
        else:
            memories, diagnostics = geo.retrieve(scene, sample['target_frame_indices'], sample['memory_candidate_indices'], retrieval)
            record = {'schema': SCHEMA, 'sample_id': sample['sample_id'], 'fingerprint': fingerprint,
                      'source_fingerprint': source_fingerprint, 'retrieved_memory_indices': memories,
                      'retrieval': diagnostics, 'relevance': None}
            validate_retrieved(record, sample, retrieval)
            atomic_json(record_path, record)
            reused = False
        memories = record['retrieved_memory_indices']
        for i in memories:
            image = Path(trajectory['rgb_dir'])/trajectory['rgb_filenames'][str(i)]
            if not image.is_file():
                raise FileNotFoundError(image)
        if with_relevance:
            mask_fingerprint = digest_json({'retrieval_fingerprint': fingerprint, 'memory_indices': memories,
                                           'mask_settings': mask_options, 'axes': AXES})
            path = output/'relevance'/trajectory['trajectory_key']/(sample_tag(sample)+'.npz')
            previous = record.get('relevance')
            if previous:
                if previous['fingerprint'] != mask_fingerprint:
                    raise ValueError(f'existing relevance settings changed: {path}; use a new output directory')
                verify_mask(path, sample, memories, mask_fingerprint, previous['sha256'])
            else:
                mask = geo.relevance_mask(scene, sample['target_frame_indices'], memories, mask_settings)
                write_mask(path, mask, sample, memories, mask_fingerprint)
                record['relevance'] = {'path': str(path.relative_to(output)), 'sha256': house_geo.fingerprint(path),
                    'fingerprint': mask_fingerprint, 'shape': list(mask.shape), 'dtype': 'bool', 'axes': AXES,
                    'settings': mask_options, 'fixed_first_frame_included': False,
                    'temporal_reduction': 'any', 'true_means': 'allow',
                    'allowed_fraction_valid_slots': float(mask[:, :len(memories)].mean()) if memories else 0.0}
                atomic_json(record_path, record)
        counts[str(len(memories))] += 1
        print(f"{sample['sample_id']}: memories={len(memories)}, retrieval={'reused' if reused else 'computed'}, mode={'with-relevance' if with_relevance else 'memory-only'}, {time.monotonic()-started:.2f}s", flush=True)
    return dict(counts)


def run(args):
    input_dir, output = args.input_dir.resolve(), args.output_dir.resolve()
    trajectories, groups, input_count = load_inputs(input_dir, args.limit_samples, args.trajectory_key, args.scene_id)
    selected_count = sum(map(len, groups.values()))
    retrieval = geo.RetrievalSettings(k=args.retrieval_k, query_anchors=args.query_anchors,
        samples_per_patch_axis=args.retrieval_samples_per_axis, min_frame_gap=args.min_frame_gap)
    geometry = geo.GeometrySettings(door_thickness=args.door_thickness)
    masks = asdict(geo.MaskSettings(args.mask_samples_per_axis, args.minimum_visible_fraction))
    config = {'schema': SCHEMA, 'input_dir': str(input_dir), 'input_sha256': {
                  name: house_geo.fingerprint(input_dir/name) for name in ('train_samples.jsonl', 'trajectories.jsonl')},
              'retrieval': asdict(retrieval), 'geometry': asdict(geometry), 'camera_y_offset': args.camera_y_offset,
              'door_motion_root': str(args.door_motion_root.resolve()),
              'code_sha256': {name: house_geo.fingerprint(source_path(name)) for name in (
                  'indoormem.memory.precompute_common', 'indoormem.geometry.visibility', 'indoormem.geometry.scene')}}
    output.mkdir(parents=True, exist_ok=True)
    config_path = output/'run.json'
    # Only one coordinator may publish records/manifests in this directory.
    lock = output/'.precompute.lock'
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise ValueError(f'precompute already running or interrupted lock remains: {lock}') from error
    os.close(descriptor)
    counts = Counter()
    try:
        if config_path.exists():
            if not args.resume:
                raise ValueError('output already initialized; use --resume to continue or add masks')
            config, _ = compatible_resume_config(read_json(config_path), config)
        elif any(path != lock for path in output.iterdir()):
            raise ValueError('output directory is nonempty without a run.json')
        else:
            atomic_json(config_path, config)
        jobs = [(trajectories[key], samples, config, str(output), args.mode == 'with-relevance', masks)
                for key, samples in groups.items()]
        print(f'{args.mode}: {selected_count}/{input_count} samples, {len(jobs)} trajectories, {args.workers} workers', flush=True)
        if args.workers == 1:
            for job in jobs:
                counts.update(process_trajectory(job))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(process_trajectory, job) for job in jobs]
                try:
                    for future in as_completed(futures):
                        counts.update(future.result())
                except BaseException:
                    # Keep already completed records for --resume, but do not
                    # keep processing thousands of queued jobs after a failure.
                    for future in futures:
                        future.cancel()
                    raise
        filename = 'memory_samples_with_relevance.jsonl' if args.mode == 'with-relevance' else 'memory_samples.jsonl'
        fd, temporary = tempfile.mkstemp(prefix='.'+filename, dir=output)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                for key, samples in groups.items():
                    trajectory = trajectories[key]
                    for sample in samples:
                        record_path = output/'records'/key/(sample_tag(sample)+'.json')
                        record = read_json(record_path)
                        memories = record['retrieved_memory_indices']
                        row = dict(sample, retrieved_memory_indices=memories,
                            memory_rgb_filenames=[trajectory['rgb_filenames'][str(i)] for i in memories],
                            memory_ids=[f'{key}/frame_{i:06d}' for i in memories],
                            memory_count=len(memories), memory_precompute_record=str(record_path),
                            memory_precompute_schema=SCHEMA, memory_retrieval=record['retrieval'],
                            relevance_mask_path=str(output/record['relevance']['path']) if args.mode == 'with-relevance' else None)
                        stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n')
            os.replace(temporary, output/filename)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        summary = {'schema': SCHEMA, 'mode': args.mode, 'input_sample_count': input_count,
                   'processed_sample_count': selected_count, 'complete_input': selected_count == input_count,
                   'trajectory_count': len(groups), 'memory_count_histogram': dict(sorted(counts.items())),
                   'manifest': filename, 'mask_settings': masks if args.mode == 'with-relevance' else None}
        atomic_json(output/f'summary.{args.mode}.json', summary)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        lock.unlink()
    return output/filename


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=('memory-only', 'with-relevance'), default='memory-only')
    parser.add_argument('--resume', action='store_true', help='Resume this run; with-relevance reuses its fixed memories')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit-samples', type=int, help='Process a subset for a smoke test; summary records incomplete input')
    parser.add_argument('--trajectory-key', help='Only process this scene/trajectory')
    parser.add_argument('--scene-id', help='Only process trajectories in this scene')
    parser.add_argument('--door-motion-root', type=Path, default=DEFAULT_DOOR_MOTION,
                        help='Required per-trajectory Unity calibration root (scene/trajectory/door_motion.json)')
    parser.add_argument('--retrieval-k', type=int, default=8)
    parser.add_argument('--query-anchors', type=int, default=16)
    parser.add_argument('--retrieval-samples-per-axis', type=int, default=1)
    parser.add_argument('--min-frame-gap', type=int, default=8)
    parser.add_argument('--mask-samples-per-axis', type=int, default=8,
                        help='8 is 64 rays per memory patch; use 32 for the older dense 1024-ray setting')
    parser.add_argument('--minimum-visible-fraction', type=float, default=0.10)
    parser.add_argument('--camera-y-offset', default='auto', help='Use verified reference calibration or fit depth previews; alternatively a numeric offset')
    parser.add_argument('--door-thickness', type=float, default=0.12,
                        help='Proxy thickness for noninteractive doors only; interactive panels use measured thickness')
    args = parser.parse_args(argv)
    if (args.workers < 1 or not 1 <= args.retrieval_k <= 8 or not 1 <= args.query_anchors <= 243
            or not 1 <= args.retrieval_samples_per_axis <= 32 or not 1 <= args.mask_samples_per_axis <= 32
            or args.min_frame_gap < 0 or args.limit_samples is not None and args.limit_samples < 1):
        parser.error('invalid worker/sample/retrieval counts')
    if not math.isfinite(args.minimum_visible_fraction) or not 0 < args.minimum_visible_fraction <= 1:
        parser.error('minimum-visible-fraction must be in (0,1]')
    if not math.isfinite(args.door_thickness) or args.door_thickness <= 0:
        parser.error('door-thickness must be positive and finite')
    if args.camera_y_offset != 'auto':
        try:
            if not math.isfinite(float(args.camera_y_offset)):
                raise ValueError()
        except ValueError:
            parser.error('camera-y-offset must be auto or a finite number')
    return args


if __name__ == '__main__':
    try:
        run(parse_args())
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit(f'Error: {error}') from error

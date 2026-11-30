"""Frozen coarse-hit XYZ caches for the opt-in World RoPE training variant.

Uses the same single-frame, actual median-depth sample as the World RoPE viewer.
Never reads generated RGB for depth or modifies the latent/relevance caches.
"""
from __future__ import annotations

from indoormem.paths import source_path
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import indoormem.geometry.visibility as geo
import indoormem.memory.precompute_common as common

GEOMETRY_SCHEMA = 'h3.exploration_coarse_world_geometry.v1'
SAMPLING = dict(samples_per_axis=3, selection='actual_hit_nearest_median_positive_camera_z_center_tiebreak',
                temporal='lower_middle_source_frame_of_logical_bin_not_exact_vae_receptive_field',
                coordinate_frame='first_target_camera_axes_and_optical_origin', units='meters', scale=1.,
                layout='actual_pictures_then_control72_then_target72', invalid='explicit_bool_validity')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sample_path(root, sample_id):
    relative = Path(sample_id)
    if relative.is_absolute() or '..' in relative.parts or len(relative.parts) != 3:
        raise ValueError('Invalid world geometry sample ID')
    return Path(root)/'samples'/relative.with_suffix('.npz')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def median_depth_indices(depths, valid, uv):
    """Exactly the viewer's selection, including even-count and center ties."""
    depths, valid, uv = np.asarray(depths), np.asarray(valid, dtype=bool), np.asarray(uv)
    if depths.ndim != 2 or valid.shape != depths.shape or uv.shape != (*depths.shape, 2):
        raise ValueError('Invalid patch sample shapes')
    valid = valid & np.isfinite(depths) & (depths > 0)
    counts = valid.sum(axis=1)
    ordered = np.sort(np.where(valid, depths, np.inf), axis=1)
    rows = np.arange(len(depths))
    lower = ordered[rows, np.maximum(counts-1, 0)//2]
    upper = ordered[rows, np.maximum(counts, 1)//2]
    medians = np.where(counts > 0, (lower+upper)/2, 0.)
    errors = np.where(valid, np.abs(depths-medians[:, None]), np.inf)
    tied = valid & np.isclose(errors, errors.min(axis=1)[:, None], rtol=1e-10, atol=1e-10)
    center_distance = np.sum((uv-uv.mean(axis=1, keepdims=True))**2, axis=-1)
    selected = np.argmin(np.where(tied, center_distance, np.inf), axis=1)
    return np.where(counts > 0, selected, -1), counts


def frame_positions(scene, frame_index):
    u, v = geo.sample_pixels(3)
    depths, surfaces, _, directions = scene.raycast(frame_index, u, v)
    uv = np.column_stack((u, v)).reshape(390, 9, 2)
    depth = depths.reshape(390, 9)
    valid = np.isfinite(depth) & (depth > 0) & (surfaces.reshape(390, 9) >= 0)
    indices, counts = median_depth_indices(depth, valid, uv)
    ok, chosen, rows = indices >= 0, np.maximum(indices, 0), np.arange(390)
    selected_depth = np.where(ok, depth[rows, chosen], 0.)
    # Unnormalized direction with camera Z=1; depth is camera-Z, not radial range.
    xyz = scene.cameras[frame_index][2] + directions.reshape(390, 9, 3)[rows, chosen]*selected_depth[:, None]
    xyz[~ok] = 0
    return dict(xyz=xyz, valid=ok, uv=np.where(ok[:, None], uv[rows, chosen], 0), depth=selected_depth,
                sample_index=indices.astype(np.int16), hit_count=counts.astype(np.uint8),
                surface=np.where(ok, surfaces.reshape(390, 9)[rows, chosen], -1).astype(np.int32))


def validate_frame_indices(target_indices, reference_indices):
    target, refs = np.asarray(target_indices, dtype=np.int64), np.asarray(reference_indices, dtype=np.int64)
    if target.shape != (243,) or not np.array_equal(target, np.arange(target[0], target[0]+243)):
        raise ValueError('Expected 243 consecutive target frames')
    if (refs.ndim != 1 or len(refs) > 9 or len(np.unique(refs)) != len(refs) or
            (len(refs) and (refs[0] != target[0] or (refs[1:] >= target[0]).any())) or
            (refs < 0).any() or target[0] < 0):
        raise ValueError('Expected actual Picture 1 followed by unique historical memories, or no pictures')
    spans = geo.latent_frame_spans().astype(np.int64)
    return target, refs, spans, target[(spans[:, 0]+spans[:, 1]-1)//2]


def build_positions(scene, target_indices, reference_indices, bank=None):
    target, refs, spans, representative = validate_frame_indices(target_indices, reference_indices)
    if target[-1] >= len(scene.cameras):
        raise ValueError('Target frames exceed rendered camera timeline')
    bank = {} if bank is None else bank
    for frame in sorted(set(refs.tolist()+representative.tolist())):
        if frame not in bank:
            bank[frame] = frame_positions(scene, frame)
    origin, rotation = scene.cameras[int(target[0])][2], scene.cameras[int(target[0])][1]
    output = dict(target_frame_indices=target, reference_source_frames=refs,
                  target_source_frames=representative, latent_frame_spans=spans,
                  origin_world_meters=np.asarray(origin), camera_to_world_rotation=np.asarray(rotation))
    for prefix, indices in (('target', representative), ('reference', refs)):
        for name in ('xyz', 'valid', 'uv', 'depth', 'sample_index', 'hit_count', 'surface'):
            prototype = bank[int(target[0])][name]
            value = np.stack([bank[int(i)][name] for i in indices]) if len(indices) else np.empty((0, *prototype.shape), dtype=prototype.dtype)
            output[f'{prefix}_{name}'] = value.reshape(len(indices), 15, 26, *value.shape[2:])
        xyz = output[f'{prefix}_xyz']
        local = (xyz-origin)@rotation
        local[~output[f'{prefix}_valid']] = 0
        output[f'{prefix}_xyz_local'] = local.astype(np.float32)
        output[f'{prefix}_xyz'] = xyz.astype(np.float32)
    if len(refs):
        np.testing.assert_array_equal(output['target_xyz_local'][0], output['reference_xyz_local'][0])
        np.testing.assert_array_equal(output['target_valid'][0], output['reference_valid'][0])
    return output


def read_sources(cache_root, max_data_items=None):
    """Read only metadata, not large VAE/Qwen .pth samples; verify provenance."""
    root = Path(cache_root).resolve()
    config = common.read_json(root/'cache_config.json')
    if config['schema'] != 'procthor.exploration_ref2va_latent_cache.v1':
        raise ValueError('Expected an exploration Stage-1 cache')
    cache_rows = [json.loads(line) for line in (root/'cache_manifest.jsonl').read_text().splitlines() if line.strip()]
    if len(cache_rows) != config['dataset']['samples'] or len({r['sample_id'] for r in cache_rows}) != len(cache_rows):
        raise ValueError('Incomplete/duplicate latent-cache manifest')
    if max_data_items is not None:
        if max_data_items <= 0:
            raise ValueError('max_data_items must be positive')
        cache_rows = cache_rows[:max_data_items]
    tracked = dict(config['dataset']['source_sha256'])
    candidates = [Path(p) for p in tracked if Path(p).name == 'memory_samples_with_relevance.jsonl']
    if len(candidates) != 1:
        raise ValueError('Expected one frozen relevance manifest in Stage-1 config')
    manifest = candidates[0]
    wanted = {r['sample_id'] for r in cache_rows}
    rows = {}
    keys = ('sample_id', 'trajectory_key', 'trajectory_dir', 'camera_path', 'camera_timeline', 'fps',
            'target_frame_indices', 'first_frame_index', 'retrieved_memory_indices',
            'relevance_precompute_record', 'relevance_mask_path')
    with manifest.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row['sample_id'] in wanted:
                if row['sample_id'] in rows:
                    raise ValueError('Duplicate geometry sample ID')
                rows[row['sample_id']] = {key: row[key] for key in keys}
    if set(rows) != wanted:
        raise ValueError('Relevance manifest does not cover latent cache')
    relevance_config = common.read_json(manifest.parent/'run.json')
    retrieval_path = Path(relevance_config['retrieval_dir'])/'run.json'
    if sha256(retrieval_path) != relevance_config['retrieval_sha256']['run.json']:
        raise ValueError('Retrieval geometry config changed')
    retrieval = common.read_json(retrieval_path)
    for filename in ('indoormem.geometry.visibility', 'indoormem.geometry.scene'):
        path = source_path(filename)
        if sha256(path) != relevance_config['code_sha256'][filename]:
            raise ValueError(f'Frozen coarse geometry implementation changed: {filename}')
        tracked[str(path.resolve())] = sha256(path)
    for path in (root/'cache_config.json', root/'cache_manifest.jsonl', manifest.parent/'run.json',
                 retrieval_path, Path(__file__), Path(common.__file__)):
        tracked[str(path.resolve())] = sha256(path)
    for path, expected in tracked.items():
        if sha256(path) != expected:
            raise ValueError(f'Frozen Stage-1/geometry input changed: {path}')
    dataset_root = Path(config['dataset']['dataset_root']).resolve()
    for cached in cache_rows:
        row, meta = rows[cached['sample_id']], cached['metadata']
        directory = (dataset_root/row['trajectory_key']).resolve()
        if (not directory.is_relative_to(dataset_root) or Path(row['trajectory_dir']).resolve() != directory or
                Path(row['camera_path']).resolve() != directory/'camera.json' or row['camera_timeline'] != 'rendered'):
            raise ValueError('Geometry must use the same rendered trajectory as the cached RGB')
        refs = meta['reference_frame_indices']
        validate_frame_indices(row['target_frame_indices'], refs)
        if (any(i not in [row['first_frame_index'], *row['retrieved_memory_indices']] for i in refs) or
                meta['reference_ids'] != [f'{row["trajectory_key"]}/frame_{i:06d}' for i in refs]):
            raise ValueError('Actual cached Picture order/IDs differ from frozen retrieval')
    signature = dict(schema=GEOMETRY_SCHEMA, sampling=SAMPLING, latent_cache_root=str(root), source_sha256=tracked)
    return cache_rows, rows, retrieval, signature


def sample_identity(cached, row, signature_digest):
    record_path = Path(row['relevance_precompute_record'])
    record = common.read_json(record_path)
    if record['sample_id'] != cached['sample_id']:
        raise ValueError('Relevance record sample mismatch')
    return dict(sample_id=cached['sample_id'], condition_mode=cached['metadata']['condition_mode'],
                reference_ids=cached['metadata']['reference_ids'], reference_frame_indices=cached['metadata']['reference_frame_indices'],
                target_frame_indices=row['target_frame_indices'], mask_sha256=record['sha256'],
                geometry_record_sha256=sha256(record_path.with_name('geometry.json')),
                relevance_record_sha256=sha256(record_path), signature_digest=signature_digest)


def read_sample(path, expected):
    with np.load(path, allow_pickle=False) as saved:
        meta = json.loads(str(saved['metadata_json'].item()))
        if meta['schema'] != GEOMETRY_SCHEMA or meta['identity'] != expected:
            raise ValueError(f'World cache provenance/order mismatch: {path}')
        result = {key: saved[key].copy() for key in saved.files if key != 'metadata_json'}
    refs = expected['reference_frame_indices']
    _, _, spans, middle = validate_frame_indices(expected['target_frame_indices'], refs)
    for key, value in (('reference_source_frames', refs), ('target_frame_indices', expected['target_frame_indices']),
                       ('target_source_frames', middle), ('latent_frame_spans', spans)):
        if not np.array_equal(result[key], value):
            raise ValueError(f'World cache timeline mismatch: {key}')
    for prefix, count in (('target', 72), ('reference', len(refs))):
        xyz, valid = result[f'{prefix}_xyz_local'], result[f'{prefix}_valid']
        if (xyz.shape != (count, 15, 26, 3) or xyz.dtype != np.float32 or
                valid.shape != (count, 15, 26) or valid.dtype != np.bool_ or not np.isfinite(xyz).all()):
            raise ValueError('World cache XYZ/valid shape or dtype mismatch')
        if (xyz[~valid] != 0).any():
            raise ValueError('Invalid world coordinates must be zero placeholders with validity=False')
    if refs:
        np.testing.assert_array_equal(result['target_xyz_local'][0], result['reference_xyz_local'][0])
        np.testing.assert_array_equal(result['target_valid'][0], result['reference_valid'][0])
    return result, meta


def process_trajectory(job):
    """Worker owns a trajectory and reuses per-frame 3x3 raycasts across clips."""
    output, entries, retrieval, signature_digest = job
    bank, scene, provenance, frozen_digest = {}, None, None, None
    counts = defaultdict(int)
    for cached, row in entries:
        identity = sample_identity(cached, row, signature_digest)
        path = sample_path(output, cached['sample_id'])
        # Verify the geometry sources even for a resumed trajectory.
        if scene is None:
            frozen = common.read_json(Path(row['relevance_precompute_record']).with_name('geometry.json'))
            camera = common.read_json(row['camera_path'])
            scene, provenance = common.load_scene(dict(row, frame_count=camera['frame_count']),
                geo.GeometrySettings(**retrieval['geometry']), str(frozen['camera_height_calibration']['offset_meters']),
                retrieval['door_motion_root'])
            if provenance['source_sha256'] != frozen['source_sha256']:
                raise ValueError('Scene/door/camera changed since relevance precomputation')
            frozen_digest = identity['geometry_record_sha256']
        if identity['geometry_record_sha256'] != frozen_digest:
            raise ValueError('One trajectory has inconsistent frozen geometry records')
        if sha256(row['relevance_mask_path']) != identity['mask_sha256']:
            raise ValueError('Relevance mask checksum changed')
        with np.load(row['relevance_mask_path'], allow_pickle=False) as mask:
            if (not np.array_equal(mask['latent_frame_spans'], geo.latent_frame_spans()) or
                    not np.array_equal(mask['target_frame_indices'], row['target_frame_indices'])):
                raise ValueError('World bins differ from relevance bins')
        if path.exists():
            read_sample(path, identity)
            counts['reused'] += 1
            continue
        values = build_positions(scene, row['target_frame_indices'], identity['reference_frame_indices'], bank)
        meta = dict(schema=GEOMETRY_SCHEMA, identity=identity, geometry_provenance=provenance, sampling=SAMPLING)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                np.savez_compressed(stream, **values, metadata_json=np.asarray(json.dumps(meta, sort_keys=True)))
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        read_sample(path, identity)
        counts['computed'] += 1
    return dict(trajectory=entries[0][1]['trajectory_key'], **counts, raycast_frames=len(bank))

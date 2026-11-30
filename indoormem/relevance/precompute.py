#!/usr/bin/env python3
"""Add coarse-geometry relevance masks to frozen 2-D memory selections."""
from __future__ import annotations
from indoormem.paths import source_path
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import argparse
from collections import Counter
from dataclasses import asdict, fields
import json
from pathlib import Path
import tempfile
import time
import numpy as np
import indoormem.geometry.scene as house_geo
import indoormem.geometry.visibility as geo
import indoormem.memory.retrieval as cells
import indoormem.relevance.visibility as fast
import indoormem.memory.precompute_common as common
import indoormem.memory.precompute as retrieval

SCHEMA = 'procthor.exploration_relevance_cached.v3'
CACHE_SCHEMA = 'procthor.exploration_pseudo_depth.v1'
AXES = ['target_latent_time', 'reference_slot', 'reference_patch_y', 'reference_patch_x']
DEFAULT_RETRIEVAL = common.ROOT/'outputs/procthor_exploration_memory_2d/f243_k6_seed42_floor050_q243_coverage_first_imp001_pose'
DEFAULT_OUTPUT = common.ROOT/'outputs/procthor_exploration_relevance/f243_k6_seed42_floor050_q243_imp001_pose_d60_ref9_v3'
CODE_FILES = ('indoormem.relevance.precompute', 'indoormem.relevance.visibility',
              'indoormem.relevance.door_motion',
              'indoormem.memory.precompute_common', 'indoormem.geometry.visibility', 'indoormem.geometry.scene')


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name, suffix='.npz', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_depth_bank(path, scene, settings, fingerprint):
    started = time.monotonic()
    if path.exists():
        meta = common.read_json(path.with_suffix('.json'))
        if (meta.get('schema') != CACHE_SCHEMA or meta.get('fingerprint') != fingerprint
                or meta.get('sha256') != house_geo.fingerprint(path)):
            raise ValueError(f'pseudo-depth cache checksum/source mismatch: {path}')
        with np.load(path, allow_pickle=False) as data:
            if str(data['fingerprint']) != fingerprint:
                raise ValueError('pseudo-depth embedded fingerprint mismatch')
            bank = fast.DepthBank(data['depth'], data['surface'], data['uncertain'])
        shape = (len(scene.frames), settings.depth_height, settings.depth_width)
        if (bank.depth.shape != shape or bank.surface.shape != shape or bank.uncertain.shape != shape
                or bank.depth.dtype != np.float32 or bank.surface.dtype != np.int32 or bank.uncertain.dtype != bool
                or np.isnan(bank.depth).any() or np.any(np.isfinite(bank.depth) != (bank.surface >= 0))
                or np.any(bank.surface < -1) or np.any(bank.surface >= len(scene.surface_door))):
            raise ValueError('invalid pseudo-depth cache arrays')
        return bank, dict(reused=True, seconds=time.monotonic()-started, original_build_seconds=meta['build_seconds'])
    bank = fast.build_depth_bank(scene, settings, progress=lambda n, total, seconds:
                                print(f'  pseudo-depth {n}/{total}, {seconds:.2f}s', flush=True))
    built = time.monotonic()-started
    atomic_npz(path, fingerprint=np.asarray(fingerprint), depth=bank.depth, surface=bank.surface, uncertain=bank.uncertain)
    common.atomic_json(path.with_suffix('.json'), dict(schema=CACHE_SCHEMA, fingerprint=fingerprint,
        sha256=house_geo.fingerprint(path), shape=list(bank.depth.shape), build_seconds=built,
        edge_guard_fraction=float(bank.uncertain.mean()), depth_source='coarse house geometry only'))
    return bank, dict(reused=False, seconds=time.monotonic()-started, original_build_seconds=built)


def reduce_references(fractions, threshold):
    if (fractions.shape != (243, 9, 15, 26) or fractions.dtype != np.float32
            or not np.isfinite(fractions).all() or np.any((fractions < 0) | (fractions > 1))):
        raise ValueError('invalid nine-slot source-frame visibility fractions')
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('visible fraction must be in (0,1]')
    pooled = np.stack([fractions[a:b].max(0) for a, b in geo.latent_frame_spans()])
    return pooled.astype(np.float64) >= threshold, pooled


def reference_identity(sample, memories):
    target, first = sample['target_frame_indices'], sample['first_frame_index']
    if (len(target) != 243 or target != list(range(first, first+243)) or len(memories) > 8
            or len(memories) != len(set(memories)) or any(type(i) is not int or not 0 <= i < first for i in memories)):
        raise ValueError('reference identity requires Picture 1 at target start and up to 8 historical memories')
    indices = np.full(9, -1, np.int64)
    indices[:len(memories)+1] = [first, *memories]
    ids = [f"{sample['trajectory_key']}/frame_{i:06d}" for i in [first, *memories]]+['']*(8-len(memories))
    return indices, np.asarray(ids), np.arange(9) < len(memories)+1


def write_relevance(path, fractions, sample, memories, fingerprint, threshold, door_relevance_mode='strict'):
    if door_relevance_mode not in fast.door_motion.MODES:
        raise ValueError('door relevance mode must be strict or motion')
    mask, pooled = reduce_references(fractions, threshold)
    indices, ids, valid = reference_identity(sample, memories)
    if fractions[:, ~valid].any():
        raise ValueError('padding reference slots must be zero')
    atomic_npz(path, mask=mask, source_visible_fraction=fractions,
        latent_visible_fraction=pooled, minimum_visible_fraction=np.asarray(threshold),
        slot_valid=valid, reference_ids=ids, reference_frame_indices=indices,
        reference_global_frame_indices=indices, picture1_slot=np.asarray(0, np.int64),
        target_frame_indices=np.asarray(sample['target_frame_indices'], np.int64),
        target_global_frame_indices=np.asarray(sample['target_frame_indices'], np.int64),
        latent_frame_spans=geo.latent_frame_spans(), first_frame_index=np.asarray(sample['first_frame_index']),
        sample_id=np.asarray(sample['sample_id']), fingerprint=np.asarray(fingerprint), schema=np.asarray(SCHEMA),
        door_relevance_mode=np.asarray(door_relevance_mode))
    return mask


def verify_relevance(path, sample, memories, fingerprint, sha, settings):
    if house_geo.fingerprint(path) != sha:
        raise ValueError(f'mask checksum mismatch: {path}')
    indices, ids, valid = reference_identity(sample, memories)
    with np.load(path, allow_pickle=False) as data:
        mode = str(data['door_relevance_mode']) if 'door_relevance_mode' in data else 'strict'
        if mode != settings.door_relevance_mode:
            raise ValueError('door relevance mode mismatch; use a separate mask output directory')
        if str(data['schema']) != SCHEMA:
            raise ValueError('unified nine-slot mask required; use a new output for legacy relevance')
        source, pooled = data['source_visible_fraction'], data['latent_visible_fraction']
        mask, expected = reduce_references(source, settings.minimum_visible_fraction)
        if (source[:, ~valid].any() or pooled.dtype != np.float32
                or data['mask'].shape != (72, 9, 15, 26) or data['mask'].dtype != np.bool_
                or not np.array_equal(expected, pooled) or not np.array_equal(mask, data['mask'])
                or float(data['minimum_visible_fraction']) != settings.minimum_visible_fraction):
            raise ValueError('relevance fractions/shape/threshold/padding mismatch')
        if (data['slot_valid'].dtype != np.bool_ or not np.array_equal(data['slot_valid'], valid)
                or not np.array_equal(data['reference_ids'], ids)
                or data['picture1_slot'].shape != () or data['picture1_slot'].item() != 0
                or not np.array_equal(data['latent_frame_spans'], geo.latent_frame_spans())
                or data['first_frame_index'].item() != sample['first_frame_index']
                or data['sample_id'].item() != sample['sample_id'] or data['fingerprint'].item() != fingerprint):
            raise ValueError('reference mask identity/order/temporal mapping mismatch')
        for name in ('reference_frame_indices', 'reference_global_frame_indices'):
            if data[name].dtype != np.int64 or not np.array_equal(data[name], indices):
                raise ValueError('reference mask identity/order mismatch')
        for name in ('target_frame_indices', 'target_global_frame_indices'):
            if data[name].dtype != np.int64 or not np.array_equal(data[name], sample['target_frame_indices']):
                raise ValueError('target mask identity/order mismatch')
    return source, mask


def reference_fractions(projector, sample, memories):
    reference_identity(sample, memories)
    target = sample['target_frame_indices']
    # The original geometric helper has 8 work slots. Both calls use the same
    # visibility rules; the stored/consumed result is a single 9-slot tensor.
    fractions, stats = projector.fractions(target, memories)
    picture1, picture1_stats = projector.fractions(target, [sample['first_frame_index']])
    stats['memory_seconds'] = stats['seconds']
    stats['picture1_seconds'] = picture1_stats['seconds']
    for key in ('seconds', 'valid_points', 'fallback_points', 'memory_hit_computations', 'motion_raycast_points'):
        stats[key] += picture1_stats[key]
    return np.concatenate((picture1[:, :1], fractions), axis=1), stats


def compare_exact(projector, fractions, sample, memories, settings):
    started = time.monotonic()
    exact_memory = fast.exact_fractions(projector.scene, sample['target_frame_indices'], memories,
                                      settings.samples_per_patch_axis, settings.door_relevance_mode)
    exact_first = fast.exact_fractions(projector.scene, sample['target_frame_indices'],
                                     [sample['first_frame_index']], settings.samples_per_patch_axis,
                                     settings.door_relevance_mode)[:, :1]
    exact = np.concatenate((exact_first, exact_memory), axis=1)
    seconds = time.monotonic()-started
    old, _ = reduce_references(exact, settings.minimum_visible_fraction)
    new, _ = reduce_references(fractions, settings.minimum_visible_fraction)
    difference = np.abs(fractions-exact)
    return dict(exact_seconds=seconds, mask_different=int(np.count_nonzero(old != new)),
        memory_mask_different=int(np.count_nonzero(old[:, 1:] != new[:, 1:])),
        picture1_mask_different=int(np.count_nonzero(old[:, 0] != new[:, 0])),
        false_allow=int(np.count_nonzero(new & ~old)), false_block=int(np.count_nonzero(old & ~new)),
        source_fraction_different=int(np.count_nonzero(difference)),
        memory_source_fraction_different=int(np.count_nonzero(difference[:, 1:])),
        picture1_source_fraction_different=int(np.count_nonzero(difference[:, 0])),
        maximum_source_fraction_error=float(difference.max()), source_fraction_mae=float(difference.mean()))


def frozen_rows(args, run):
    input_dir = Path(run['input_dir'])
    for name, expected in run['input_sha256'].items():
        if house_geo.fingerprint(input_dir/name) != expected:
            raise ValueError('frozen target-window manifests have changed')
    trajectories, groups, total = common.load_inputs(input_dir, args.limit_samples, args.trajectory_key, args.scene_id)
    with (args.retrieval_dir/'memory_samples.jsonl').open() as stream:
        rows = {}
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] in rows:
                raise ValueError('duplicate sample in retrieval manifest')
            rows[row['sample_id']] = row
    # Allow a scene-only retrieval export to be processed without explicit filters.
    if args.scene_id or args.trajectory_key or args.limit_samples:
        missing = [s['sample_id'] for samples in groups.values() for s in samples if s['sample_id'] not in rows]
        if missing:
            raise ValueError(f'selected target has no frozen retrieval: {missing[0]}')
    else:
        groups = {key: [s for s in samples if s['sample_id'] in rows] for key, samples in groups.items()}
        groups = {key: samples for key, samples in groups.items() if samples}
    if not groups:
        raise ValueError('no frozen retrieval samples selected')
    return trajectories, groups, rows, total


def run(args):
    args.retrieval_dir, args.output_dir = args.retrieval_dir.resolve(), args.output_dir.resolve()
    if args.output_dir == args.retrieval_dir:
        raise ValueError('use a separate mask output directory; retrievals remain immutable')
    settings = fast.Settings(**{f.name: getattr(args, f.name) for f in fields(fast.Settings)})
    settings.validate()
    previous = common.read_json(args.retrieval_dir/'run.json')
    if previous.get('schema') != retrieval.SCHEMA:
        raise ValueError('expected frozen procthor.exploration_memory_2d.v2 retrievals')
    for name in ('indoormem.geometry.scene', 'indoormem.geometry.visibility', 'indoormem.memory.precompute_common'):
        if previous['code_sha256'].get(name) != house_geo.fingerprint(source_path(name)):
            raise ValueError('retrieval geometry code differs; validate/rebuild retrieval before making masks')
    trajectories, groups, rows, total = frozen_rows(args, previous)
    output = args.output_dir
    cache_dir = (args.depth_cache_dir or output/'pseudo_depth').resolve()
    config = dict(schema=SCHEMA, retrieval_dir=str(args.retrieval_dir),
        retrieval_sha256={n: house_geo.fingerprint(args.retrieval_dir/n) for n in ('run.json', 'memory_samples.jsonl')},
        settings=asdict(settings), depth_cache_dir=str(cache_dir),
        code_sha256={n: house_geo.fingerprint(source_path(n)) for n in CODE_FILES},
        geometry_source='coarse house walls/floors/ceilings/frames and calibrated dynamic doors; no furniture',
        camera_height_source='reuse frozen retrieval optical height; never fit from depth_vis',
        axes=AXES, true_means='allow', fixed_first_frame_included=True,
        picture1_mask_included=True, picture1_slot=0, max_reference_images=9,
        temporal_reduction='max fraction per logical bin, then threshold; equivalent to per-frame threshold OR')
    output.mkdir(parents=True, exist_ok=True)
    lock = output/'.precompute.lock'
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    try:
        run_path = output/'run.json'
        if run_path.exists():
            if not args.resume or common.read_json(run_path) != config:
                raise ValueError('mask output exists or settings/code/source changed; use --resume or a new output directory')
        elif any(p != lock for p in output.iterdir()):
            raise ValueError('mask output nonempty without run.json')
        else:
            common.atomic_json(run_path, config)
        started = time.monotonic()
        published, records, bank_reports = [], [], {}
        for key, samples in groups.items():
            print(f'{key}: {len(samples)} frozen windows, device={args.device}', flush=True)
            trajectory = trajectories[key]
            stored_geo = common.read_json(args.retrieval_dir/'records'/key/'geometry.json')
            # Height reuse is explicitly allowed. Supplying a numeric offset
            # bypasses both automatic depth_vis fitting AND its checksum reads.
            offset = str(stored_geo['camera_height_calibration']['offset_meters'])
            scene, provenance = common.load_scene(trajectory, geo.GeometrySettings(**previous['geometry']),
                                                   offset, previous['door_motion_root'])
            if provenance['source_sha256'] != stored_geo['source_sha256']:
                raise ValueError(f'{key}: camera/geometry/door sources changed since retrieval')
            source = common.digest_json(dict(config=previous, provenance=stored_geo))
            bank_fingerprint = common.digest_json(dict(schema=CACHE_SCHEMA, provenance=provenance,
                geometry=previous['geometry'], depth_height=settings.depth_height, depth_width=settings.depth_width,
                edge_radius=settings.edge_radius, code={n: config['code_sha256'][n] for n in
                ('indoormem.relevance.visibility', 'indoormem.geometry.visibility', 'indoormem.geometry.scene')}))
            projector = None
            common.atomic_json(output/'records'/key/'geometry.json', dict(provenance,
                reused_camera_height_calibration=stored_geo['camera_height_calibration'],
                depth_vis_used_for_visibility=False))
            for sample in samples:
                original_path = args.retrieval_dir/'records'/key/(common.sample_tag(sample)+'.json')
                original = common.read_json(original_path)
                retrieval.validate_record(original, sample, cells.Settings(**previous['retrieval']),
                                          common.digest_json(dict(source=source, sample=sample)))
                memories = original['retrieved_memory_indices']
                row = rows[sample['sample_id']]
                expected_ids = [f'{key}/frame_{i:06d}' for i in memories]
                if (any(row.get(k) != v for k, v in sample.items())
                        or row['retrieved_memory_indices'] != memories or row['memory_ids'] != expected_ids
                        or row['memory_count'] != len(memories)
                        or row['memory_rgb_filenames'] != [trajectory['rgb_filenames'][str(i)] for i in memories]):
                    raise ValueError('retrieval manifest differs from frozen sample/record')
                fingerprint = common.digest_json(dict(config=config, source=source, sample=sample,
                    retrieval_sha256=house_geo.fingerprint(original_path), memory_indices=memories))
                path = output/'relevance'/key/(common.sample_tag(sample)+'.npz')
                record_path = output/'records'/key/(common.sample_tag(sample)+'.json')
                reused = record_path.exists()
                if reused:
                    record = common.read_json(record_path)
                    if record.get('fingerprint') != fingerprint:
                        raise ValueError('existing mask record fingerprint mismatch')
                    fractions, mask = verify_relevance(path, sample, memories, fingerprint, record['sha256'], settings)
                if not reused or args.verify_exact and 'verification' not in record:
                    if projector is None:
                        bank, bank_report = load_depth_bank(cache_dir/key/'depth.npz', scene, settings, bank_fingerprint)
                        bank_reports[key] = bank_report
                        projector = fast.Projector(scene, bank, settings, args.device)
                    if not reused:
                        fractions, stats = reference_fractions(projector, sample, memories)
                        mask = write_relevance(path, fractions, sample, memories, fingerprint,
                                               settings.minimum_visible_fraction, settings.door_relevance_mode)
                        record = dict(schema=SCHEMA, sample_id=sample['sample_id'], fingerprint=fingerprint,
                            sha256=house_geo.fingerprint(path), path=str(path), memory_indices=memories,
                            stats=stats, allowed_fraction=float(mask[:, :len(memories)+1].mean()),
                            shape=list(mask.shape), axes=AXES, true_means='allow', fixed_first_frame_included=True,
                            picture1_mask_included=True, picture1_slot=0,
                            reference_indices=[sample['first_frame_index'], *memories],
                            picture1_allowed_fraction=float(mask[:, 0].mean()))
                    if args.verify_exact:
                        record['verification'] = compare_exact(projector, fractions, sample, memories, settings)
                    common.atomic_json(record_path, record)
                if args.verify_exact and record.get('verification', {}).get('source_fraction_different', 0):
                    raise ValueError(f"{sample['sample_id']}: exact-oracle mismatch; diagnostic record saved, manifest not published")
                records.append(record)
                published.append(dict(row, relevance_mask_path=str(path), relevance_precompute_record=str(record_path),
                                      relevance_precompute_schema=SCHEMA, reference_frame_indices=[sample['first_frame_index'], *memories],
                                      reference_ids=reference_identity(sample, memories)[1][:len(memories)+1].tolist(),
                                      reference_count=len(memories)+1))
                print(f"{sample['sample_id']}: {len(memories)} memories, mask={'reused' if reused else 'computed'}, "
                      f"{record['stats']['seconds']:.2f}s, exact={record.get('verification', {}).get('exact_seconds', '-')}, "
                      f"different={record.get('verification', {}).get('mask_different', '-')}, Picture1=included", flush=True)
            del projector
        manifest = output/'memory_samples_with_relevance.jsonl'
        fd, name = tempfile.mkstemp(prefix='.manifest.', dir=output)
        try:
            with os.fdopen(fd, 'w') as stream:
                for row in published:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n')
            os.replace(name, manifest)
        finally:
            if os.path.exists(name):
                os.unlink(name)
        summary = dict(schema=SCHEMA, input_sample_count=total, processed_sample_count=len(published),
            complete_input=len(published) == total, trajectory_count=len(groups),
            memory_count_histogram=dict(Counter(str(len(r['memory_indices'])) for r in records)),
            manifest=manifest.name, mask_settings=asdict(settings), device=args.device,
            picture1_mask_included=True, picture1_sample_count=len(published), mask_shape=[72, 9, 15, 26],
            picture1_cached_projection_seconds=sum(r['stats']['picture1_seconds'] for r in records),
            picture1_mask_different=sum(r.get('verification', {}).get('picture1_mask_different', 0) for r in records),
            invocation_seconds=time.monotonic()-started, depth_caches=bank_reports,
            cached_projection_seconds=sum(r['stats']['seconds'] for r in records),
            verification_count=sum('verification' in r for r in records),
            exact_seconds=sum(r.get('verification', {}).get('exact_seconds', 0.) for r in records),
            mask_different=sum(r.get('verification', {}).get('mask_different', 0) for r in records),
            source_fraction_different=sum(r.get('verification', {}).get('source_fraction_different', 0) for r in records))
        common.atomic_json(output/'summary.json', summary)
        print(json.dumps(summary, indent=2), flush=True)
        if args.verify_exact and summary['source_fraction_different']:
            raise ValueError('exact-oracle differences found; inspect verification records before using masks')
        return manifest
    finally:
        lock.unlink()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieval-dir', type=Path, default=DEFAULT_RETRIEVAL)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--depth-cache-dir', type=Path)
    parser.add_argument('--device', default='cuda:0', help='cuda:N or cpu; one trajectory at a time')
    parser.add_argument('--scene-id')
    parser.add_argument('--trajectory-key')
    parser.add_argument('--limit-samples', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--verify-exact', action='store_true', help='also run the exact per-ray visibility oracle')
    defaults = fast.Settings()
    for field in fields(fast.Settings):
        value = getattr(defaults, field.name)
        options = {'help': argparse.SUPPRESS} if field.name == 'door_relevance_mode' else {}
        parser.add_argument('--'+field.name.replace('_', '-'), type=type(value), default=value, **options)
    args = parser.parse_args(argv)
    try:
        fast.Settings(**{f.name: getattr(args, f.name) for f in fields(fast.Settings)}).validate()
        if args.limit_samples is not None and args.limit_samples < 1:
            raise ValueError('limit samples must be positive')
    except ValueError as error:
        parser.error(str(error))
    return args


if __name__ == '__main__':
    try:
        run(parse_args())
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit(f'Error: {error}') from error

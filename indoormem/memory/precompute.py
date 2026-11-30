#!/usr/bin/env python3
"""Freeze causal 2-D-cell memory retrievals; this entry point never makes masks."""
from __future__ import annotations
from indoormem.paths import PROJECT_ROOT as PROJECT_ROOT_PATH, source_path
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(_key,'1')
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict,fields
import json
import math
from pathlib import Path
import tempfile
import time
import numpy as np
import indoormem.geometry.scene as house_geo
import indoormem.geometry.visibility as geometry
import indoormem.memory.retrieval as cells
import indoormem.memory.precompute_common as common

ROOT = PROJECT_ROOT_PATH
SCHEMA='procthor.exploration_memory_2d.v2'
MAP_SCHEMA='procthor.exploration_cell_maps.v1'
DEFAULT_OUTPUT=ROOT/'outputs/procthor_exploration_memory_2d/f243_k6_seed42_coverage_first_imp001_pose'
CODE_FILES=('indoormem.memory.precompute','indoormem.memory.retrieval',
            'indoormem.memory.precompute_common','indoormem.geometry.visibility','indoormem.geometry.scene')


def current_code_hashes():
    return {name:house_geo.fingerprint(source_path(name)) for name in CODE_FILES}


def validate_config(previous,current):
    if previous.get('schema')!=SCHEMA or current.get('schema')!=SCHEMA:
        raise ValueError('incompatible retrieval schema; use a separate output directory for 2-D cell retrieval')
    if previous!=current: raise ValueError('2-D run inputs/code/settings changed; choose a new output directory')


def load_scene(trajectory,config):
    scene,provenance=common.load_scene(trajectory,geometry.GeometrySettings(**config['geometry']),
        config['camera_y_offset'],config['door_motion_root'])
    grid=cells.make_grid(scene,cells.Settings(**config['retrieval']))
    provenance=dict(provenance,retrieval_geometry='2-D horizontal slices at each frame optical camera height',
        grid=grid.metadata(),boundary_matching='stable surface ID + same side + same door openness',
        target_aggregation='per-anchor normalization, per-cell max over compatible anchors, union normalization')
    return scene,provenance


def write_maps(path,bank,fingerprint):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.cell_maps.',suffix='.npz',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez_compressed(f,schema=np.asarray(MAP_SCHEMA),fingerprint=np.asarray(fingerprint),
                grid=np.asarray(json.dumps(bank.grid.metadata(),sort_keys=True)),inside=bank.grid.inside,
                floor=bank.floor,surface=bank.surface,surface_ids=bank.surface_ids,surface_sides=bank.surface_sides)
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)
    common.atomic_json(path.with_suffix('.json'),dict(schema=MAP_SCHEMA,fingerprint=fingerprint,
        sha256=house_geo.fingerprint(path),shape=list(bank.floor.shape),grid=bank.grid.metadata()))


def read_maps(path,scene,settings,fingerprint):
    meta=common.read_json(path.with_suffix('.json'))
    if meta.get('schema')!=MAP_SCHEMA or meta.get('fingerprint')!=fingerprint or house_geo.fingerprint(path)!=meta['sha256']:
        raise ValueError('cell-map checksum/provenance mismatch; use a new output directory')
    grid=cells.make_grid(scene,settings);shape=(len(scene.frames),grid.size**2)
    with np.load(path,allow_pickle=False) as archive:
        if (str(archive['schema'])!=MAP_SCHEMA or str(archive['fingerprint'])!=fingerprint
            or json.loads(str(archive['grid']))!=grid.metadata() or not np.array_equal(archive['inside'],grid.inside)):
            raise ValueError('cell-map metadata does not match current geometry')
        arrays=[archive[key] for key in ('floor','surface','surface_ids','surface_sides')]
    for array,dtype in zip(arrays,(np.uint8,np.uint8,np.int32,np.int8)):
        if array.shape!=shape or array.dtype!=dtype:raise ValueError('invalid cell-map shape or dtype')
    floor,surface,ids,sides=arrays;valid=surface>0
    if (np.any(ids[valid]<0) or np.any(ids[valid]>=len(scene.static)+sum(d.leaves*4 for d in scene.model.doors))
            or not np.isin(sides[valid],[-1,1]).all()):
        raise ValueError('invalid cell-map surface identities')
    return cells.Bank(scene,grid,floor,surface,ids,sides)


def validate_record(record,sample,settings,fingerprint):
    if record.get('schema')!=SCHEMA or record.get('fingerprint')!=fingerprint or record.get('sample_id')!=sample['sample_id']:
        raise ValueError('existing 2-D retrieval inputs/settings changed; choose a new output directory')
    common.validate_retrieved(record,sample,settings)
    if settings.exclude_fixed_window and any(sample['first_frame_index']-f<=settings.exclude_fixed_window for f in record['retrieved_memory_indices']):
        raise ValueError('retrieved frame is in the excluded Picture 1 neighborhood')
    if record.get('relevance') is not None:raise ValueError('2-D memory-only records must not contain masks')


def process_trajectory(job):
    trajectory,samples,config,output=job
    try:
        settings=cells.Settings(**config['retrieval']);started=time.monotonic()
        scene,provenance=load_scene(trajectory,config)
        source=common.digest_json(dict(config=config,provenance=provenance))
        directory=Path(output)/'records'/trajectory['trajectory_key'];geo_path=directory/'geometry.json'
        if geo_path.exists() and common.read_json(geo_path)!=provenance:
            raise ValueError('existing geometry sources/calibration changed; choose a new output directory')
        if not geo_path.exists(): common.atomic_json(geo_path,provenance)
        bank=None;counts=Counter()
        for sample in samples:
            path=directory/(common.sample_tag(sample)+'.json')
            fingerprint=common.digest_json(dict(source=source,sample=sample))
            if path.exists():
                record=common.read_json(path);validate_record(record,sample,settings,fingerprint);reused=True
            else:
                if bank is None:
                    maps=directory/'cell_maps.npz'
                    if maps.exists() and maps.with_suffix('.json').exists():
                        bank=read_maps(maps,scene,settings,source)
                    else:
                        bank=cells.build_bank(scene,settings);write_maps(maps,bank,source)
                    print(f"{trajectory['trajectory_key']}: {bank.grid.size}x{bank.grid.size} cell bank ready, {time.monotonic()-started:.2f}s",flush=True)
                memories,diagnostics=cells.retrieve(bank,sample['target_frame_indices'],sample['memory_candidate_indices'],settings)
                record=dict(schema=SCHEMA,sample_id=sample['sample_id'],fingerprint=fingerprint,
                    source_fingerprint=source,retrieved_memory_indices=memories,retrieval=diagnostics,relevance=None)
                validate_record(record,sample,settings,fingerprint);common.atomic_json(path,record);reused=False
            for frame in record['retrieved_memory_indices']:
                image=Path(trajectory['rgb_dir'])/trajectory['rgb_filenames'][str(frame)]
                if not image.is_file():raise FileNotFoundError(image)
            count=len(record['retrieved_memory_indices']);counts[str(count)]+=1
            print(f"{sample['sample_id']}: memories={count}, retrieval={'reused' if reused else 'computed'}, method=2d-cells",flush=True)
        return dict(counts)
    except (ValueError,OSError,KeyError,TypeError) as error:
        raise ValueError(f"{trajectory['trajectory_key']}: {error}") from error


def run(args):
    settings=cells.Settings(**{f.name:getattr(args,f.name) for f in fields(cells.Settings)})
    settings.validate()
    input_dir,output=args.input_dir.resolve(),args.output_dir.resolve()
    trajectories,groups,total=common.load_inputs(input_dir,args.limit_samples,args.trajectory_key,args.scene_id)
    config=dict(schema=SCHEMA,mode='memory-only',input_dir=str(input_dir),
        input_sha256={name:house_geo.fingerprint(input_dir/name) for name in ('train_samples.jsonl','trajectories.jsonl')},
        retrieval=asdict(settings),geometry=asdict(geometry.GeometrySettings()),
        camera_y_offset=args.camera_y_offset,door_motion_root=str(args.door_motion_root.resolve()),code_sha256=current_code_hashes())
    output.mkdir(parents=True,exist_ok=True);lock=output/'.precompute.lock'
    try: fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    except FileExistsError as e:raise ValueError(f'precompute running or interrupted lock remains: {lock}') from e
    os.close(fd);counts=Counter()
    try:
        path=output/'run.json'
        if path.exists():
            if not args.resume:raise ValueError('output already initialized; use --resume')
            validate_config(common.read_json(path),config)
        elif any(p!=lock for p in output.iterdir()):raise ValueError('output is nonempty without run.json')
        else:common.atomic_json(path,config)
        jobs=[(trajectories[key],samples,config,str(output)) for key,samples in groups.items()]
        selected_count=sum(map(len,groups.values()))
        print(f'2d-cells memory-only: {selected_count}/{total} samples, {len(jobs)} trajectories, {args.workers} workers',flush=True)
        if args.workers==1:
            for job in jobs:counts.update(process_trajectory(job))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures=[executor.submit(process_trajectory,job) for job in jobs]
                try:
                    for f in as_completed(futures):counts.update(f.result())
                except BaseException:
                    for f in futures:f.cancel()
                    raise
        fd,name=tempfile.mkstemp(prefix='.memory_samples.',dir=output)
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as stream:
                for key,samples in groups.items():
                    trajectory=trajectories[key]
                    for sample in samples:
                        path=output/'records'/key/(common.sample_tag(sample)+'.json');record=common.read_json(path)
                        memories=record['retrieved_memory_indices']
                        row=dict(sample,retrieved_memory_indices=memories,
                            memory_rgb_filenames=[trajectory['rgb_filenames'][str(f)] for f in memories],
                            memory_ids=[f'{key}/frame_{f:06d}' for f in memories],memory_count=len(memories),
                            memory_precompute_record=str(path),memory_precompute_schema=SCHEMA,
                            memory_retrieval=record['retrieval'],memory_retrieval_method='2d-cells',relevance_mask_path=None)
                        stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            os.replace(name,output/'memory_samples.jsonl')
        finally:
            if os.path.exists(name):os.unlink(name)
        summary=dict(schema=SCHEMA,mode='memory-only',method='2d-cells',input_sample_count=total,
            processed_sample_count=selected_count,complete_input=selected_count==total,trajectory_count=len(groups),
            memory_count_histogram=dict(sorted(counts.items())),manifest='memory_samples.jsonl',mask_settings=None)
        common.atomic_json(output/'summary.memory-only.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
    finally:lock.unlink()
    return output/'memory_samples.jsonl'


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=common.DEFAULT_INPUT)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--door-motion-root',type=Path,default=common.DEFAULT_DOOR_MOTION)
    parser.add_argument('--camera-y-offset',default='0.675')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--limit-samples',type=int)
    parser.add_argument('--trajectory-key')
    parser.add_argument('--scene-id')
    defaults=cells.Settings()
    for field in fields(cells.Settings):
        default=getattr(defaults,field.name)
        parser.add_argument('--'+field.name.replace('_','-'),type=type(default),default=default)
    args=parser.parse_args(argv)
    try:
        cells.Settings(**{f.name:getattr(args,f.name) for f in fields(cells.Settings)}).validate()
        if args.camera_y_offset!='auto' and not math.isfinite(float(args.camera_y_offset)):raise ValueError('non-finite camera offset')
        if args.workers<1 or args.limit_samples is not None and args.limit_samples<1:raise ValueError('invalid worker/sample counts')
    except ValueError as error:parser.error(str(error))
    return args


if __name__=='__main__':
    try:run(parse_args())
    except (ValueError,OSError,KeyError,TypeError) as error:raise SystemExit(f'Error: {error}') from error

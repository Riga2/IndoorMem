"""Derive controls from inputs"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from PIL import Image

from indoormem.geometry import dsl as floorplan, render as geometry, control as reference
from indoormem.data import manifest
from indoormem.data.seeds import camera_generation_seed, camera_memory_shuffle_seeds
from indoormem.geometry import topdown
from indoormem.paths import source_path
RENDERER_FILES = tuple(source_path('indoormem.geometry.' + name) for name in ('dsl', 'render', 'control', 'topdown'))


INPUTS = manifest.INPUTS
SETTINGS = dict(near_depth=.02, max_depth=20., vis_max_depth=20., depth_mapping='gamma', gamma=.5, save_depth_npy=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def discover(root, selected=None):
    root = Path(root).resolve()
    cases = sorted((p for p in root.iterdir() if p.is_dir() and re.fullmatch(r'case_[1-9][0-9]*', p.name)), key=lambda p: int(p.name[5:]))
    if selected:
        missing = set(selected) - {p.name for p in cases}
        if missing: raise ValueError(f'Unknown cases: {sorted(missing)}')
        cases = [p for p in cases if p.name in selected]
    if not cases: raise ValueError(f'No case_N directories in {root}')
    return cases


def load_case(path):
    path = Path(path).resolve()
    for name in INPUTS:
        if not (path / name).is_file(): raise FileNotFoundError(path / name)
    hashes = {name: digest(path / name) for name in INPUTS}
    with Image.open(path / INPUTS[0]) as image:
        image.load()
        if image.size != (832, 480): raise ValueError(f'{path.name}: first RGB image must be 832x480')
    state = floorplan.parse_state_text((path / 'floorplan.dsl').read_text(encoding='utf-8-sig'))
    scene, _ = geometry.build_scene(state)
    camera, captions = read(path / 'camera.json'), read(path / 'captions.json')
    camera_generation_seed(camera)
    n = camera.get('frame_count')
    if (camera.get('schema') != 'floorplan.exploration_camera.v1' or not camera.get('baked_timeline')
            or type(n) is not int or n < 243 or len(camera['frames']) != n or float(camera['fps']) != 24):
        raise ValueError(f'{path.name}: expected baked 24 FPS camera timeline with >=243 frames')
    if (camera['camera_config']['width'], camera['camera_config']['height']) != (832, 480):
        raise ValueError(f'{path.name}: camera must be 832x480')
    ids = {d['id'] for d in scene['doors']}
    for i, frame in enumerate(camera['frames']):
        if frame['frame_index'] != i or abs(frame['timestamp_seconds'] - i / 24) > 1e-7:
            raise ValueError(f'{path.name}: non-contiguous frame {i}')
        a, b = (np.asarray(frame[k], dtype=float) for k in ('camera_to_world_matrix', 'world_to_camera_matrix'))
        position = [frame['camera']['position'][k] for k in ('x', 'y', 'z')]
        if (a.shape != (4,4) or b.shape != (4,4) or not np.isfinite(a).all() or not np.isfinite(b).all()
                or not np.allclose(a @ b, np.eye(4), atol=1e-6) or not np.allclose(a[:3,3], position, atol=1e-7)
                or not np.allclose(a[3], [0,0,0,1], atol=1e-7) or not np.isclose(np.linalg.det(a[:3,:3]), 1, atol=1e-6)
                or set(frame['door_openness']) != ids
                or any(not math.isfinite(v) or not 0 <= v <= 1 for v in frame['door_openness'].values())):
            raise ValueError(f'{path.name}: invalid pose or door states at {i}')
        intr = frame['intrinsics']
        if ((intr['width'], intr['height']) != (832,480) or any(not math.isfinite(intr[k]) for k in ('fx','fy','cx','cy'))
                or intr['fx'] <= 0 or intr['fy'] <= 0):
            raise ValueError(f'{path.name}: invalid intrinsics at {i}')
    windows = [(s,s+243) for s in range(0,n-242,242)]
    camera_memory_shuffle_seeds(camera, len(windows))
    expected = {f'{path.name}/trajectory_000/frames_{s:06d}_{e:06d}' for s,e in windows}
    if (not isinstance(captions,dict) or set(captions) != expected
            or any(not isinstance(v,str) or not v.strip() for v in captions.values())):
        raise ValueError(f'{path.name}: captions must cover exactly {len(windows)} full 243-frame windows (overlap 1)')
    signature = dict(schema='indoormem.four_inputs.v2', inputs=hashes, rendering=SETTINGS,
                     code={p.name:digest(p) for p in [Path(__file__), *RENDERER_FILES]})
    return dict(path=path, state=state, scene=scene, camera=camera, captions=captions, windows=windows, signature=signature)


_CONTEXT = None

def init_render(scene, destination):
    global _CONTEXT
    _CONTEXT = (scene, Path(destination))


def render_frame(frame):
    scene, destination = _CONTEXT
    depth, labels = geometry.render_maps(frame, scene, SETTINGS['near_depth'], SETTINGS['max_depth'])
    image = reference.color_image(depth, labels, vis_max_depth=SETTINGS['vis_max_depth'], depth_mapping=SETTINGS['depth_mapping'], gamma=SETTINGS['gamma'])
    index = frame['frame_index']
    path = destination / 'frames' / f'{index:06d}.png'
    temp = path.with_suffix('.tmp')
    image.save(temp, format='PNG', compress_level=3)
    temp.replace(path)
    return index, digest(path)


def check_prepared(directory, signature):
    directory = Path(directory)
    if (directory / 'manifest.json').exists():
        manifest.validate(directory, signature=signature)
        return True
    # Read-only compatibility with the previous prepared layout.
    complete = directory / 'PREPARED.json'
    if not complete.exists(): return False
    record = read(complete)
    if record['inputs'] != signature: raise ValueError(f'Inputs or renderer changed: use a new output directory ({directory})')
    for name, sha in record['files_sha256'].items():
        if digest(directory / name) != sha: raise ValueError(f'Derived cache changed: {directory / name}')
    metadata = read(directory / 'semantic_depth_reference/reference_metadata.json')
    for frame in metadata['frames']:
        if digest(directory / 'semantic_depth_reference' / frame['png']) != frame['png_sha256']:
            raise ValueError(f'Control frame changed: {directory / frame["png"]}')
    return True


def video_info(path, count):
    info = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames',
        '-of', 'json', str(path)], text=True))['streams'][0]
    if (int(info['nb_read_frames']) != count or (info['width'], info['height']) != (832, 480)
            or Fraction(info['avg_frame_rate']) != 24):
        raise ValueError(f'Prepared video has wrong timeline: {path}: {info}')
    return dict(frame_count=count, fps=24, width=832, height=480)


def prepare_case(case, root, workers=8):
    destination = Path(root) / case['path'].name
    destination.mkdir(parents=True, exist_ok=True)
    if check_prepared(destination, case['signature']):
        print(f'{case["path"].name}: reusing verified controls', flush=True)
        return destination
    if any((destination / name).exists() for name in ('PREPARING.json', 'DSL_PLAN_COMPLETE.json')):
        raise ValueError(f'Incomplete legacy preparation: use a new output directory ({destination})')
    # Only this one temporary checkpoint exists during preparation. The final
    # manifest replaces it once both videos and all lossless frames are ready.
    progress = destination / '.prepare_state.json'
    saved = read(progress) if progress.exists() else dict(signature=case['signature'], frames={})
    if saved['signature'] != case['signature']:
        raise ValueError(f'Inputs changed during preparation: use a new output directory ({destination})')
    write(progress, saved)
    for name in manifest.SAVED_INPUTS:
        shutil.copy2(case['path'] / name, destination / name)
    scene, camera = case['scene'], case['camera']
    write(destination / 'scene_geometry.json', scene)
    reference_dir = destination / 'semantic_depth_reference'
    (reference_dir / 'frames').mkdir(parents=True, exist_ok=True)
    frames = camera['frames']
    hashes = saved['frames']
    pending = []
    for frame in frames:
        index = frame['frame_index']
        path = reference_dir / 'frames' / f'{index:06d}.png'
        if str(index) not in hashes or not path.is_file() or digest(path) != hashes[str(index)]:
            pending.append(frame)
    print(f'{case["path"].name}: render {len(pending)}/{len(frames)} controls, {workers} workers', flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_render, initargs=(scene, reference_dir)) as pool:
            for done, (index, sha) in enumerate(pool.map(render_frame, pending, chunksize=4), 1):
                hashes[str(index)] = sha
                if done % 48 == 0 or done == len(pending):
                    write(progress, saved)
                    print(f'  controls {done}/{len(pending)} rendered', flush=True)
    reference.encode_video(reference_dir / 'frames', reference_dir / 'semantic_depth.mp4', 0, len(frames), 24)
    print(f'{case["path"].name}: rendering topdown video', flush=True)
    topdown.encode_video(scene, camera, destination / 'topdown_reference/topdown.mp4',
                         floorplan=asdict(case['state']))
    videos = {name: video_info(destination / name, len(frames)) for name in manifest.VIDEOS}
    inputs = {name: digest(case['path'] / name) for name in INPUTS}
    copied = {name: digest(destination / name) for name in manifest.SAVED_INPUTS}
    if (inputs != case['signature']['inputs']
            or copied != {name: inputs[name] for name in manifest.SAVED_INPUTS}):
        raise ValueError('Input files changed during rendering; rerun with a new output directory')
    write(destination / 'manifest.json', dict(
        schema=manifest.SCHEMA, signature=case['signature'], frame_count=len(frames), fps=24, size=[832,480],
        files_sha256={name: digest(destination / name) for name in manifest.FILES},
        control_sha256=[hashes[str(i)] for i in range(len(frames))], videos=videos))
    progress.unlink()
    return destination

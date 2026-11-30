"""The compact, self-contained prepared-case format (no model imports)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from PIL import Image


SCHEMA = 'indoormem.prepared.v1'
INPUTS = ('000000_832x480.png', 'floorplan.dsl', 'camera.json', 'captions.json')
SAVED_INPUTS = tuple(name for name in INPUTS if name != 'floorplan.dsl')
VIDEOS = ('semantic_depth_reference/semantic_depth.mp4', 'topdown_reference/topdown.mp4')
FILES = (*SAVED_INPUTS, 'scene_geometry.json', *VIDEOS)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate(directory, *, signature=None, workers=8):
    """Validate all saved inputs, both videos and every lossless control frame."""
    directory = Path(directory)
    record = json.loads((directory / 'manifest.json').read_text())
    if record.get('schema') != SCHEMA:
        raise ValueError(f'Unsupported prepared manifest: {directory}')
    if signature is not None and record['signature'] != signature:
        raise ValueError(f'Inputs or renderer changed: use a new output directory ({directory})')
    if set(record['files_sha256']) != set(FILES):
        raise ValueError('Prepared manifest must declare the inputs, geometry and both videos')
    for name, expected in record['files_sha256'].items():
        if digest(directory / name) != expected:
            raise ValueError(f'Derived cache changed: {directory / name}')
    inputs = record['signature']['inputs']
    if (set(inputs) != set(INPUTS)
            or any(inputs[name] != record['files_sha256'][name] for name in SAVED_INPUTS)):
        raise ValueError('Prepared inputs disagree with the original input signature')
    camera = json.loads((directory / 'camera.json').read_text())
    count = record['frame_count']
    if (type(count) is not int or count < 243 or count != camera['frame_count']
            or count != len(camera['frames']) or count != len(record['control_sha256'])
            or record['fps'] != 24 or float(camera['fps']) != 24
            or record['size'] != [832, 480]):
        raise ValueError('Prepared camera/control timeline or dimensions disagree')
    if set(record['videos']) != set(VIDEOS):
        raise ValueError('Prepared manifest must describe both videos')
    for info in record['videos'].values():
        if info != dict(frame_count=count, fps=24, width=832, height=480):
            raise ValueError('Prepared videos must align with the full camera timeline')

    def check_frame(item):
        index, expected = item
        path = directory / 'semantic_depth_reference/frames' / f'{index:06d}.png'
        if digest(path) != expected:
            raise ValueError(f'Control frame changed: {path}')
        with Image.open(path) as image:
            if image.size != (832, 480):
                raise ValueError(f'Control frame dimensions changed: {path}')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(check_frame, enumerate(record['control_sha256'])))
    return record

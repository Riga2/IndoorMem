"""Semantic-depth ray rendering, palette and video encoding helpers."""
from __future__ import annotations

from PIL import Image
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import hashlib
import math
import numpy as np
import os
import shutil
import subprocess



# Reference

def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda : stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def points_inside_floorplan(world_x: np.ndarray, world_z: np.ndarray, polygons: Sequence[Sequence[tuple[float, float]]]) -> np.ndarray:
    """Vectorized even-odd point-in-polygon test over the union of rooms."""
    inside_union = np.zeros(world_x.shape, dtype=bool)
    finite = np.isfinite(world_x) & np.isfinite(world_z)
    for polygon in polygons:
        inside = np.zeros(world_x.shape, dtype=bool)
        (previous_x, previous_z) = polygon[-1]
        for (current_x, current_z) in polygon:
            crosses_z = (current_z > world_z) != (previous_z > world_z)
            with np.errstate(divide='ignore', invalid='ignore'):
                crossing_x = (previous_x - current_x) * (world_z - current_z) / (previous_z - current_z) + current_x
            inside ^= crosses_z & (world_x < crossing_x)
            (previous_x, previous_z) = (current_x, current_z)
        inside_union |= inside & finite
    return inside_union

(WALL, DOOR, FLOOR, CEILING, WINDOW) = (0, 1, 2, 3, 4)

PALETTE = {DOOR: (245.0, 65.0, 55.0), FLOOR: (55.0, 190.0, 95.0), CEILING: (75.0, 125.0, 245.0), WINDOW: (245.0, 210.0, 45.0)}

ALPHA = {DOOR: 0.7, FLOOR: 0.25, CEILING: 0.25, WINDOW: 0.7}

NAMES = {WALL: 'wall', DOOR: 'door', FLOOR: 'floor', CEILING: 'ceiling', WINDOW: 'window'}

DEFAULT_DOOR_THICKNESS = 0.12

def mapped_depth_visualization(depth_meters: np.ndarray, maximum: float, mapping: str, gamma: float) -> Image.Image:
    """Map metric depth to a grayscale RGB visualization."""
    valid = np.isfinite(depth_meters) & (depth_meters > 0.0)
    normalized = np.zeros(depth_meters.shape, dtype=np.float32)
    linear = np.clip(depth_meters[valid] / maximum, 0.0, 1.0)
    if mapping == 'gamma':
        normalized[valid] = np.power(linear, gamma)
    elif mapping == 'log':
        normalized[valid] = np.log1p(linear * maximum) / np.log1p(maximum)
    elif mapping == 'linear':
        normalized[valid] = linear
    else:
        raise ValueError(f'unsupported depth mapping: {mapping}')
    grayscale = np.zeros(depth_meters.shape, dtype=np.uint8)
    grayscale[valid] = np.maximum(1, np.rint(normalized[valid] * 255.0)).astype(np.uint8)
    return Image.fromarray(grayscale).convert('RGB')

def semantic_depth_image(depth_meters: np.ndarray, semantics: np.ndarray, maximum: float, mapping: str, gamma: float, *, palette: dict[int, tuple[float, float, float]] | None=None, alpha_by_class: dict[int, float] | None=None) -> Image.Image:
    """Fuse grayscale depth and semantic tints; defaults preserve the three-class style."""
    base_rgb = np.asarray(mapped_depth_visualization(depth_meters, maximum, mapping, gamma), dtype=np.uint8).astype(np.float32)
    result = base_rgb.copy()
    depth_brightness = base_rgb[..., 0] / 255.0
    semantic_shading = 0.3 + 0.7 * depth_brightness
    valid = np.isfinite(depth_meters) & (depth_meters > 0.0)
    for (semantic_id, color) in (PALETTE if palette is None else palette).items():
        mask = valid & (semantics == semantic_id)
        if not np.any(mask):
            continue
        alpha = (ALPHA if alpha_by_class is None else alpha_by_class)[semantic_id]
        tinted = np.asarray(color, dtype=np.float32)[None, :] * semantic_shading[mask][:, None]
        result[mask] = (1.0 - alpha) * base_rgb[mask] + alpha * tinted
    pixels = np.clip(np.rint(result), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(pixels, mode='RGB')

@dataclass(frozen=True)
class Rectangle:
    segment: tuple
    bottom: float
    top: float
    label: int

@dataclass(frozen=True)
class Door:
    id: str
    segment: tuple
    bottom: float
    top: float
    interactive: bool
    initial_openness: float
    leaves: int
    angle_degrees: float
    swing_sign: int
    calibrated_leaves: tuple = ()

def door_angle(leaf, openness):
    half = math.radians(leaf['signed_swing_degrees']) / 2
    return 2 * math.atan2(openness * math.sin(half), 1 - openness + openness * math.cos(half))

def door_rectangles(doors, states, thickness):
    result = []
    for door in doors:
        openness = float(states[door.id]) if door.interactive else door.initial_openness
        label = DOOR if door.interactive else WALL
        if not math.isfinite(openness) or not 0 <= openness <= 1:
            raise ValueError(f'Invalid saved openness: {door.id}')
        if door.calibrated_leaves:
            for leaf in door.calibrated_leaves:
                hinge = np.asarray(leaf['hinge_world_xz'])
                segment = np.asarray(leaf['closed_segment_world_xz'])
                angle = door_angle(leaf, openness)
                (c, s) = (math.cos(angle), math.sin(angle))
                matrix = np.array([[c, -s], [s, c]])
                (first, tip) = (segment - hinge) @ matrix.T + hinge
                tangent = tip - first
                normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent) * leaf['thickness_meters'] / 2
                points = (first + normal, tip + normal, tip - normal, first - normal)
                for i in range(4):
                    result.append(Rectangle((tuple(points[i]), tuple(points[(i + 1) % 4])), leaf['bottom_y'], leaf['top_y'], label))
            continue
        (first, last) = map(np.asarray, door.segment)
        middle = (first + last) / 2
        leaves = [(first, middle, door.swing_sign), (last, middle, -door.swing_sign)] if door.leaves == 2 else [(first, last, door.swing_sign)]
        for (hinge, closed_tip, sign) in leaves:
            angle = math.radians(door.angle_degrees) * openness * sign
            (c, s) = (math.cos(angle), math.sin(angle))
            delta = closed_tip - hinge
            tip = hinge + np.array([c * delta[0] - s * delta[1], s * delta[0] + c * delta[1]])
            normal = np.array([-(tip - hinge)[1], (tip - hinge)[0]]) / np.linalg.norm(tip - hinge) * thickness / 2
            points = (hinge + normal, tip + normal, tip - normal, hinge - normal)
            for i in range(4):
                result.append(Rectangle((tuple(points[i]), tuple(points[(i + 1) % 4])), door.bottom, door.top, label))
    return result

def color_image(depth, labels, *, vis_max_depth=20.0, depth_mapping='gamma', gamma=0.5):
    return semantic_depth_image(depth, labels, vis_max_depth, depth_mapping, gamma, palette=PALETTE, alpha_by_class=ALPHA)

def encode_video(image_dir: Path, output_path: Path, first_index: int, frame_count: int, fps: float) -> None:
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('ffmpeg is not available on PATH')
    temporary = output_path.with_name(f'.{output_path.stem}.{os.getpid()}.tmp.mp4')
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-framerate', f'{fps:.12g}', '-start_number', str(first_index), '-i', str(image_dir / '%06d.png'), '-frames:v', str(frame_count), '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
    try:
        subprocess.run(command, check=True)
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()

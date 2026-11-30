"""Exact coarse-house visibility, retrieval and H3 masks on CPU using Numba."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from numba import njit
import indoormem.geometry.scene as house_geo

HEIGHT, WIDTH, PATCH = 480, 832, 32
GRID_H, GRID_W, MAX_MEMORIES = 15, 26, 8


@dataclass(frozen=True)
class RetrievalSettings:
    k: int = 8
    query_anchors: int = 16
    samples_per_patch_axis: int = 1
    min_frame_gap: int = 8
    min_marginal_gain: float = 1e-4
    min_relative_gain: float = 0.01
    standalone_weight: float = 0.05
    view_angle_sigma_degrees: float = 45.0
    pose_distance_scale: float = 4.0


@dataclass(frozen=True)
class GeometrySettings:
    near_depth: float = 0.02
    max_depth: float = 20.0
    absolute_depth_tolerance: float = 0.02
    relative_depth_tolerance: float = 0.005
    door_state_tolerance: float = 1e-6
    door_thickness: float = 0.12


@dataclass(frozen=True)
class MaskSettings:
    samples_per_patch_axis: int = 8
    minimum_visible_fraction: float = 0.10


@njit(cache=True)
def trace(origin, directions, rectangles, plane_heights, edges, polygon_offsets,
          polygon_planes, near, far):
    """Camera-Z ray parameter; stable IDs: rectangles followed by planes."""
    count = len(directions)
    depths = np.full(count, np.inf)
    surfaces = np.full(count, -1, dtype=np.int32)
    normals = np.zeros((count, 3))
    for i in range(count):
        dx, dy, dz = directions[i]
        best = far + 1.0
        for j in range(len(rectangles)):
            ax, az, bx, bz, bottom, top = rectangles[j]
            ex, ez = bx-ax, bz-az
            denominator = dx*ez-dz*ex
            if abs(denominator) < 1e-12:
                continue
            ox, oz = ax-origin[0], az-origin[2]
            t = (ox*ez-oz*ex)/denominator
            if t < near or t > far or t >= best-1e-9:
                continue
            u = (ox*dz-oz*dx)/denominator
            if u < -1e-8 or u > 1+1e-8:
                continue
            y = origin[1]+t*dy
            if y < bottom-1e-8 or y > top+1e-8:
                continue
            best = t
            surfaces[i] = j
            scale = 1.0/math.sqrt(ex*ex+ez*ez)
            nx, nz = -ez*scale, ex*scale
            if nx*(origin[0]-ax)+nz*(origin[2]-az) < 0:
                nx, nz = -nx, -nz
            normals[i, 0], normals[i, 1], normals[i, 2] = nx, 0., nz
        if abs(dy) > 1e-12:
            for plane in range(len(plane_heights)):
                t = (plane_heights[plane]-origin[1])/dy
                if t < near or t > far or t >= best-1e-9:
                    continue
                x, z = origin[0]+t*dx, origin[2]+t*dz
                hit = False
                for polygon in range(len(polygon_planes)):
                    if polygon_planes[polygon] != plane:
                        continue
                    inside = False
                    for edge in range(polygon_offsets[polygon], polygon_offsets[polygon+1]):
                        ax, az, bx, bz = edges[edge]
                        if (az > z) != (bz > z) and x < (bx-ax)*(z-az)/(bz-az)+ax:
                            inside = not inside
                    if inside:
                        hit = True
                        break
                if hit:
                    best = t
                    surfaces[i] = len(rectangles)+plane
                    normals[i, 0], normals[i, 1], normals[i, 2] = 0., (1. if origin[1] > plane_heights[plane] else -1.), 0.
        if surfaces[i] >= 0:
            depths[i] = best
    return depths, surfaces, normals


def sample_pixels(samples_per_axis):
    py, px, sy, sx = np.indices((GRID_H, GRID_W, samples_per_axis, samples_per_axis))
    u = px*PATCH+(sx+0.5)*PATCH/samples_per_axis-0.5
    v = py*PATCH+(sy+0.5)*PATCH/samples_per_axis-0.5
    return u.ravel(), v.ravel()


def latent_frame_spans():
    """Logical pooling bins, not exact temporal/spatial VAE receptive fields."""
    return np.asarray([(s+a, min(s+b, 243)) for s in range(0, 243, 17)
                       for a, b in ((0, 1), (1, 5), (5, 9), (9, 13), (13, 17))
                       if s+a < 243], dtype=np.int16)


@dataclass
class Hits:
    points: np.ndarray
    normals: np.ndarray
    surfaces: np.ndarray
    door_indices: np.ndarray
    door_states: np.ndarray
    valid: np.ndarray
    origin: np.ndarray


class Scene:
    def __init__(self, model, frames, camera_y_offset, settings=GeometrySettings()):
        self.model, self.frames, self.settings = model, frames, settings
        self.cameras = []
        for frame in frames:
            intrinsics, rotation, origin = house_geo.compatible_frame_geometry(frame)
            if (intrinsics['height'], intrinsics['width']) != (HEIGHT, WIDTH):
                raise ValueError('memory geometry currently requires 480x832 source frames')
            origin = origin.copy()
            origin[1] += camera_y_offset
            if not np.isfinite([*intrinsics.values(), *origin, *rotation.ravel()]).all():
                raise ValueError('non-finite camera geometry')
            if min(intrinsics['fx'], intrinsics['fy']) <= 0 or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5):
                raise ValueError('invalid focal length or camera rotation')
            self.cameras.append((intrinsics, rotation, origin))
        static = []
        for (bottom, top, _), segments in model.groups.items():
            for (ax, az), (bx, bz) in segments:
                static.append((ax, az, bx, bz, bottom, top))
        self.static = np.asarray(static, dtype=np.float64).reshape(-1, 6)
        self.door_ids = [door.id for door in model.doors]
        self.openness = np.asarray([
            [float(frame['door_openness'][door.id]) if door.interactive else door.initial_openness
             for door in model.doors] for frame in frames], dtype=np.float64)
        if not np.isfinite(self.openness).all() or np.any((self.openness < 0) | (self.openness > 1)):
            raise ValueError('invalid per-frame door openness')
        self.rectangles = {}
        door_tags = [-1]*len(static)
        for i, door in enumerate(model.doors):
            door_tags.extend([i]*(door.leaves*4))
        self.surface_door = np.asarray(door_tags+[-1]*len(model.planes), dtype=np.int32)
        heights, edges, offsets, planes = [], [], [0], []
        for plane_id, ((height, _), polygons) in enumerate(model.planes.items()):
            heights.append(height)
            for polygon in polygons:
                for (ax, az), (bx, bz) in zip(polygon, (*polygon[1:], polygon[0])):
                    edges.append((ax, az, bx, bz))
                offsets.append(len(edges))
                planes.append(plane_id)
        self.plane_heights = np.asarray(heights, dtype=np.float64)
        self.edges = np.asarray(edges, dtype=np.float64).reshape(-1, 4)
        self.polygon_offsets = np.asarray(offsets, dtype=np.int32)
        self.polygon_planes = np.asarray(planes, dtype=np.int32)

    def frame_rectangles(self, index):
        state = tuple(self.openness[index])
        if state not in self.rectangles:
            moving = house_geo.door_rectangles(self.model.doors, self.frames[index]['door_openness'], self.settings.door_thickness)
            values = [(r.segment[0][0], r.segment[0][1], r.segment[1][0], r.segment[1][1], r.bottom, r.top) for r in moving]
            self.rectangles[state] = np.concatenate((self.static, np.asarray(values, dtype=np.float64).reshape(-1, 6)))
        return self.rectangles[state]

    def raycast(self, index, u, v):
        intrinsics, rotation, origin = self.cameras[index]
        camera_rays = np.column_stack(((u-intrinsics['cx'])/intrinsics['fx'],
                                      -(v-intrinsics['cy'])/intrinsics['fy'], np.ones(len(u))))
        directions = camera_rays@rotation.T
        depth, surface, normals = trace(origin, directions, self.frame_rectangles(index),
            self.plane_heights, self.edges, self.polygon_offsets, self.polygon_planes,
            self.settings.near_depth, self.settings.max_depth)
        return depth, surface, normals, directions

    def hits(self, index, u, v):
        depth, surface, normals, directions = self.raycast(index, u, v)
        origin = self.cameras[index][2]
        valid = np.isfinite(depth)
        points = origin+directions*np.where(valid, depth, 0.)[:, None]
        doors = np.full(len(surface), -1, dtype=np.int32)
        doors[valid] = self.surface_door[surface[valid]]
        state = np.zeros(len(surface))
        moving = doors >= 0
        state[moving] = self.openness[index, doors[moving]]
        return Hits(points, normals, surface, doors, state, valid, origin)

    def visible(self, hits, target_index):
        """Reproject reference hits and re-raycast with TARGET-time door states."""
        intrinsics, rotation, origin = self.cameras[target_index]
        delta = hits.points-origin
        camera_points = delta@rotation
        z = camera_points[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = camera_points[:, 0]/z*intrinsics['fx']+intrinsics['cx']
            v = -camera_points[:, 1]/z*intrinsics['fy']+intrinsics['cy']
        valid = (hits.valid & (z >= self.settings.near_depth) & (z <= self.settings.max_depth)
                 & (u >= -0.5) & (u < WIDTH-0.5) & (v >= -0.5) & (v < HEIGHT-0.5)
                 & (np.sum(hits.normals*(origin-hits.points), axis=1) > 1e-8))
        moving = hits.door_indices >= 0
        valid[moving] &= np.abs(hits.door_states[moving]-self.openness[target_index, hits.door_indices[moving]]) <= self.settings.door_state_tolerance
        indices = np.flatnonzero(valid)
        visible = np.zeros(len(valid), dtype=np.bool_)
        if len(indices):
            depth, surface, _, _ = self.raycast(target_index, u[indices], v[indices])
            tolerance = self.settings.absolute_depth_tolerance+self.settings.relative_depth_tolerance*z[indices]
            visible[indices] = ((surface == hits.surfaces[indices]) & (np.abs(depth-z[indices]) <= tolerance))
        return visible


def retrieve(scene, target_indices, candidates, settings=RetrievalSettings()):
    """Greedy coverage beyond Picture 1 on dynamic 3-D target-surface samples.

    Preserves the earlier fixed-first-frame/gap/marginal-gain selection idea;
    replaces static 2-D floorplan support with visibility under per-frame doors.
    """
    anchors = np.asarray(target_indices)[np.unique(np.rint(np.linspace(0, len(target_indices)-1, settings.query_anchors)).astype(int))]
    u, v = sample_pixels(settings.samples_per_patch_axis)
    queries = [scene.hits(int(index), u, v) for index in anchors]
    bank = [*candidates, target_indices[0]]
    support = np.zeros((len(bank), len(anchors)*len(u)), dtype=np.float32)
    for bank_index, frame in enumerate(bank):
        origin = scene.cameras[frame][2]
        for anchor_index, hits in enumerate(queries):
            visibility = scene.visible(hits, frame)
            old_ray = hits.points-hits.origin
            new_ray = hits.points-origin
            lengths = np.linalg.norm(old_ray, axis=1)*np.linalg.norm(new_ray, axis=1)
            cosine = np.sum(old_ray*new_ray, axis=1)/np.maximum(lengths, 1e-12)
            angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            angle_weight = np.maximum(0.05, np.exp(-0.5*(angle/settings.view_angle_sigma_degrees)**2))
            pose_weight = max(0.25, math.exp(-float(np.linalg.norm(origin-hits.origin))/settings.pose_distance_scale))
            weight = visibility*angle_weight*pose_weight/max(int(hits.valid.sum()), 1)/len(anchors)
            support[bank_index, anchor_index*len(u):(anchor_index+1)*len(u)] = weight
    covered = support[-1].copy()
    available = np.ones(len(candidates), dtype=bool)
    standalone = support[:-1].sum(axis=1)
    selected, diagnostics = [], []
    initial = float(covered.sum())
    first_gain = None
    stop_reason = 'maximum_memories'
    for _ in range(settings.k):
        marginal = np.maximum(support[:-1]-covered, 0).sum(axis=1)
        threshold = max(settings.min_marginal_gain, (first_gain or 0)*settings.min_relative_gain)
        eligible = available & (marginal > threshold)
        for previous in selected:
            eligible &= np.abs(np.asarray(candidates)-previous) >= settings.min_frame_gap
        if not eligible.any():
            stop_reason = 'no_additional_visible_coverage'
            break
        score = np.where(eligible, marginal+settings.standalone_weight*standalone, -np.inf)
        best = int(np.argmax(score))
        gain = float(marginal[best])
        first_gain = gain if first_gain is None else first_gain
        selected.append(candidates[best])
        available[best] = False
        covered = np.maximum(covered, support[best])
        diagnostics.append({'frame_index': candidates[best], 'marginal_gain': gain,
                            'standalone_support': float(standalone[best]), 'coverage_after': float(covered.sum())})
    return selected, {'query_anchor_indices': anchors.tolist(), 'fixed_first_frame_index': target_indices[0],
                      'initial_coverage': initial, 'final_coverage': float(covered.sum()),
                      'stop_reason': stop_reason, 'selected': diagnostics}


def relevance_mask(scene, target_indices, memories, settings=MaskSettings()):
    if len(target_indices) != 243 or len(memories) > MAX_MEMORIES:
        raise ValueError('expected 243 target frames and at most 8 memory frames')
    u, v = sample_pixels(settings.samples_per_patch_axis)
    mask = np.zeros((72, MAX_MEMORIES, GRID_H, GRID_W), dtype=np.bool_)
    for slot, memory in enumerate(memories):
        hits = scene.hits(memory, u, v)
        for t, (start, stop) in enumerate(latent_frame_spans()):
            for local in range(int(start), int(stop)):
                visible = scene.visible(hits, target_indices[local])
                fraction = visible.reshape(GRID_H, GRID_W, -1).mean(axis=-1)
                mask[t, slot] |= fraction >= settings.minimum_visible_fraction
    return mask

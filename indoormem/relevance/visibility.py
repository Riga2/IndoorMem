"""Coarse-house relevance: cached depth/identity, batched reprojection, exact edges.

No rendered depth inputs. The Scene supplies calibrated cameras and per-frame
door geometry. A cache pixel is accepted only away from projected geometry
edges (including surface intersections); all uncertain rays use Scene.visible.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np
from numba import njit
import indoormem.geometry.visibility as geo
import indoormem.relevance.door_motion as door_motion


@dataclass(frozen=True)
class Settings:
    depth_height: int = 60
    depth_width: int = 104
    edge_radius: int = 1
    samples_per_patch_axis: int = 8
    minimum_visible_fraction: float = .10
    target_batch_size: int = 16
    door_relevance_mode: str = 'strict'

    def validate(self):
        if not (1 <= self.depth_height <= geo.HEIGHT and 1 <= self.depth_width <= geo.WIDTH):
            raise ValueError('invalid pseudo-depth resolution')
        if not 1 <= self.edge_radius <= 8:
            raise ValueError('edge radius must be in [1,8]; disabling exact-edge guards is unsupported')
        if self.samples_per_patch_axis not in (1, 2, 4, 8, 16, 32):
            raise ValueError('samples per patch axis must be one of 1,2,4,8,16,32')
        if not math.isfinite(self.minimum_visible_fraction) or not 0 < self.minimum_visible_fraction <= 1:
            raise ValueError('visible fraction must be in (0,1]')
        if self.target_batch_size < 1:
            raise ValueError('target batch size must be positive')
        if self.door_relevance_mode not in door_motion.MODES:
            raise ValueError('door relevance mode must be strict or motion')


@njit(cache=True)
def intersection_edges(rectangles, heights):
    """Depth order can change inside polygons where two surfaces intersect."""
    lines = []
    for i in range(len(rectangles)):
        ax, az, bx, bz, bottom, top = rectangles[i]
        dx, dz = bx-ax, bz-az
        for j in range(i):
            cx, cz, ex, ez, low, high = rectangles[j]
            sx, sz = ex-cx, ez-cz
            cross = dx*sz-dz*sx
            if abs(cross) < 1e-12:
                continue
            t = ((cx-ax)*sz-(cz-az)*sx)/cross
            u = ((cx-ax)*dz-(cz-az)*dx)/cross
            y0, y1 = max(bottom, low), min(top, high)
            if -1e-8 <= t <= 1+1e-8 and -1e-8 <= u <= 1+1e-8 and y1 > y0:
                x, z = ax+t*dx, az+t*dz
                lines.append((x, y0, z, x, y1, z))
        for y in heights:
            if bottom+1e-8 < y < top-1e-8:
                lines.append((ax, y, az, bx, y, bz))
    return lines


@njit(cache=True)
def draw_guard(mask, ax, ay, bx, by, radius):
    """Clip a screen-space segment and conservatively mark touched pixels."""
    h, w = mask.shape
    dx, dy = bx-ax, by-ay
    lo, hi = 0., 1.
    for p, q in ((-dx, ax+radius+1), (dx, w+radius+1-ax),
                 (-dy, ay+radius+1), (dy, h+radius+1-ay)):
        if abs(p) < 1e-20:
            if q < 0:
                return
        elif p < 0:
            lo = max(lo, q/p)
        else:
            hi = min(hi, q/p)
    if hi < lo:
        return
    x0, y0 = ax+lo*dx, ay+lo*dy
    x1, y1 = ax+hi*dx, ay+hi*dy
    steps = max(1, int(math.ceil(max(abs(x1-x0), abs(y1-y0))*2)))
    for k in range(steps+1):
        x = int(math.floor(x0+(x1-x0)*k/steps))
        y = int(math.floor(y0+(y1-y0)*k/steps))
        for iy in range(max(0, y-radius), min(h, y+radius+1)):
            for ix in range(max(0, x-radius), min(w, x+radius+1)):
                mask[iy, ix] = True


def clip_polygon_z(vertices, depth, keep_above):
    if not len(vertices):
        return vertices
    result = []
    a = vertices[-1]
    a_in = (a[2] >= depth) if keep_above else (a[2] <= depth)
    for b in vertices:
        b_in = (b[2] >= depth) if keep_above else (b[2] <= depth)
        if a_in != b_in:
            result.append(a+(b-a)*((depth-a[2])/(b[2]-a[2])))
        if b_in:
            result.append(b)
        a, a_in = b, b_in
    return np.asarray(result, dtype=np.float64).reshape(-1, 3)


def geometry_polygons(scene, index):
    rectangles = scene.frame_rectangles(index)
    polygons = [np.asarray(((ax, lo, az), (bx, lo, bz), (bx, hi, bz), (ax, hi, az)))
                for ax, az, bx, bz, lo, hi in rectangles]
    for (height, _), rooms in scene.model.planes.items():
        polygons.extend(np.asarray([(x, height, z) for x, z in room]) for room in rooms)
    polygons.extend(np.asarray(edge).reshape(2, 3) for edge in intersection_edges(rectangles, scene.plane_heights))
    return polygons


def pack_polygons(polygons):
    offsets = np.cumsum([0]+[len(p) for p in polygons]).astype(np.int64)
    vertices = np.concatenate(polygons) if polygons else np.empty((0, 3))
    return vertices, offsets


@njit(cache=True)
def project_guard_polygons(mask, vertices, offsets, rotation, origin,
                           fx, fy, cx, cy, near, far, radius):
    h, w = mask.shape
    for polygon in range(len(offsets)-1):
        first, last = offsets[polygon], offsets[polygon+1]
        count = last-first
        # Extra capacity covers even nonconvex floor polygons after clipping.
        a = np.empty((4*count+16, 3), np.float64)
        b = np.empty_like(a)
        for i in range(count):
            for k in range(3):
                a[i, k] = 0.
                for j in range(3):
                    a[i, k] += (vertices[first+i, j]-origin[j])*rotation[j, k]
        for clipping in range(2):
            if count == 0:
                break
            depth = near if clipping == 0 else far
            output_count = 0
            for i in range(count):
                previous = (i-1) % count
                a_in = a[previous, 2] >= depth if clipping == 0 else a[previous, 2] <= depth
                b_in = a[i, 2] >= depth if clipping == 0 else a[i, 2] <= depth
                if a_in != b_in:
                    t = (depth-a[previous, 2])/(a[i, 2]-a[previous, 2])
                    for k in range(3):
                        b[output_count, k] = a[previous, k]+t*(a[i, k]-a[previous, k])
                    output_count += 1
                if b_in:
                    b[output_count] = a[i]
                    output_count += 1
            a, b = b, a
            count = output_count
        if count < 2:
            continue
        for i in range(count):
            j = (i-1) % count
            ax = (a[j, 0]/a[j, 2]*fx+cx+.5)*w/geo.WIDTH
            ay = (-a[j, 1]/a[j, 2]*fy+cy+.5)*h/geo.HEIGHT
            bx = (a[i, 0]/a[i, 2]*fx+cx+.5)*w/geo.WIDTH
            by = (-a[i, 1]/a[i, 2]*fy+cy+.5)*h/geo.HEIGHT
            draw_guard(mask, ax, ay, bx, by, radius)


def edge_guard(scene, index, settings, polygons=None):
    mask = np.zeros((settings.depth_height, settings.depth_width), dtype=bool)
    intr, rotation, origin = scene.cameras[index]
    if polygons is None:
        polygons = pack_polygons(geometry_polygons(scene, index))
    vertices, offsets = polygons
    project_guard_polygons(mask, vertices, offsets, rotation, origin,
                           intr['fx'], intr['fy'], intr['cx'], intr['cy'],
                           scene.settings.near_depth, scene.settings.max_depth, settings.edge_radius)
    return mask


@dataclass
class DepthBank:
    depth: np.ndarray
    surface: np.ndarray
    uncertain: np.ndarray


def build_depth_bank(scene, settings=Settings(), progress=None):
    """Raycast once per frame. No pose-only reuse: doors can move at fixed pose."""
    settings.validate()
    h, w = settings.depth_height, settings.depth_width
    y, x = np.indices((h, w))
    u = (x.ravel()+.5)*geo.WIDTH/w-.5
    v = (y.ravel()+.5)*geo.HEIGHT/h-.5
    shape = (len(scene.frames), h, w)
    bank = DepthBank(np.empty(shape, np.float32), np.empty(shape, np.int32), np.empty(shape, bool))
    polygons_by_state = {}
    started = time.monotonic()
    for index in range(len(scene.frames)):
        depth, surface, _, _ = scene.raycast(index, u, v)
        bank.depth[index] = depth.reshape(h, w)
        bank.surface[index] = surface.reshape(h, w)
        state = tuple(scene.openness[index])
        if state not in polygons_by_state:
            polygons_by_state[state] = pack_polygons(geometry_polygons(scene, index))
        bank.uncertain[index] = edge_guard(scene, index, settings, polygons_by_state[state])
        if progress and (index % 100 == 0 or index+1 == len(scene.frames)):
            progress(index+1, len(scene.frames), time.monotonic()-started)
    return bank


def subset_hits(hits, indices):
    return geo.Hits(*(getattr(hits, key)[indices] for key in
                     ('points', 'normals', 'surfaces', 'door_indices', 'door_states', 'valid')), hits.origin)


class Projector:
    def __init__(self, scene, bank, settings=Settings(), device='cuda:0'):
        import torch
        settings.validate()
        self.torch, self.scene, self.bank, self.settings = torch, scene, bank, settings
        self.device = torch.device(device)
        if self.device.type not in ('cuda', 'cpu'):
            raise ValueError('device must be cpu or cuda')
        self.dtype = torch.float64  # Match the existing geometric predicates.
        self.depth = self.tensor(bank.depth)
        self.surface = self.tensor(bank.surface, torch.int32)
        self.uncertain = self.tensor(bank.uncertain, torch.bool)
        self.origins = self.tensor(np.asarray([c[2] for c in scene.cameras]))
        self.rotations = self.tensor(np.asarray([c[1] for c in scene.cameras]))
        self.intrinsics = self.tensor(np.asarray([[c[0][k] for k in ('fx', 'fy', 'cx', 'cy')]
                                                 for c in scene.cameras]))
        # The extra column permits safe indexing for static surfaces / no doors.
        self.openness = self.tensor(np.column_stack((scene.openness, np.zeros(len(scene.frames)))))
        self.hits_cache = {}

    def tensor(self, value, dtype=None):
        return self.torch.as_tensor(value, dtype=dtype or self.dtype, device=self.device)

    def synchronize(self):
        if self.device.type == 'cuda':
            self.torch.cuda.synchronize(self.device)

    def visibility(self, hits, targets, reference_index=None):
        """Cached static geometry; exact transported rays for moving door faces."""
        if self.settings.door_relevance_mode == 'motion':
            if reference_index is None or not 0 <= reference_index < len(self.scene.frames):
                raise ValueError('motion relevance requires a valid reference frame index')
        visible, stats = self._strict_visibility(hits, targets)
        stats['motion_raycast_points'] = 0
        if self.settings.door_relevance_mode == 'motion':
            for row, target in enumerate(targets):
                indices = door_motion.changed_door_samples(self.scene, hits, int(target))
                if len(indices):
                    moved = door_motion.transport_hits(self.scene, subset_hits(hits, indices),
                                                       reference_index, int(target))
                    visible[row, indices] = self.scene.visible(moved, int(target))
                    stats['motion_raycast_points'] += len(indices)
        return visible, stats

    def _strict_visibility(self, hits, targets):
        """Return [target, sample] booleans and exact-fallback work counts."""
        torch, scene, settings = self.torch, self.scene, self.settings
        ids = self.tensor(targets, torch.long)
        points, normals = self.tensor(hits.points), self.tensor(hits.normals)
        origins, rotations = self.origins[ids], self.rotations[ids]
        delta = points[None]-origins[:, None]
        cam = torch.bmm(delta, rotations)
        z = cam[..., 2]
        fx, fy, cx, cy = self.intrinsics[ids].unbind(-1)
        u = cam[..., 0]/z*fx[:, None]+cx[:, None]
        v = -cam[..., 1]/z*fy[:, None]+cy[:, None]
        valid = (self.tensor(hits.valid, torch.bool)[None] & (z >= scene.settings.near_depth)
                 & (z <= scene.settings.max_depth) & (u >= -.5) & (u < geo.WIDTH-.5)
                 & (v >= -.5) & (v < geo.HEIGHT-.5) & ((normals[None]*(-delta)).sum(-1) > 1e-8))
        door = self.tensor(np.where(hits.door_indices < 0, scene.openness.shape[1], hits.door_indices), torch.long)
        moving = self.tensor(hits.door_indices >= 0, torch.bool)
        valid &= (~moving[None] | ((self.openness[ids[:, None], door[None]]-
                                   self.tensor(hits.door_states)[None]).abs() <= scene.settings.door_state_tolerance))
        h, w = settings.depth_height, settings.depth_width
        x = torch.nan_to_num((u+.5)*w/geo.WIDTH).floor().clamp(0, w-1).long()
        y = torch.nan_to_num((v+.5)*h/geo.HEIGHT).floor().clamp(0, h-1).long()
        depth = self.depth[ids[:, None], y, x]
        surface = self.surface[ids[:, None], y, x]
        uncertain = self.uncertain[ids[:, None], y, x]
        # Correct cached camera-Z to the exact subpixel ray on the same plane.
        # Never blend depth values across different surface IDs.
        ncam = torch.matmul(normals[None], rotations)
        rx = ((x+.5)*geo.WIDTH/w-.5-cx[:, None])/fx[:, None]
        ry = -((y+.5)*geo.HEIGHT/h-.5-cy[:, None])/fy[:, None]
        num = ncam[..., 0]*rx+ncam[..., 1]*ry+ncam[..., 2]
        den = (ncam*cam).sum(-1)/z
        corrected = depth*num/den
        tolerance = scene.settings.absolute_depth_tolerance+scene.settings.relative_depth_tolerance*z
        matching = surface == self.tensor(hits.surfaces, torch.int32)[None]
        close = (corrected-z).abs() <= tolerance
        # Numeric/tolerance ambiguities also fall back to the exact oracle.
        uncertain |= (den.abs() < 1e-8) | (matching & (~torch.isfinite(corrected) |
                      (((corrected-z).abs()-tolerance).abs() < 1e-5)))
        fallback = valid & uncertain
        visible = (valid & matching & close & ~uncertain).cpu().numpy()
        fallback = fallback.cpu().numpy()
        for row, target in enumerate(targets):
            indices = np.flatnonzero(fallback[row])
            if len(indices):
                visible[row, indices] = scene.visible(subset_hits(hits, indices), int(target))
        return visible, {'valid_points': int(valid.sum().item()), 'fallback_points': int(fallback.sum())}

    def fractions(self, target_indices, memories):
        if (len(target_indices) != 243 or len(memories) > 8 or len(memories) != len(set(memories))
                or list(target_indices) != list(range(target_indices[0], target_indices[0]+243))
                or any(i < 0 or i >= len(self.scene.frames) for i in [*target_indices, *memories])):
            raise ValueError('expected one contiguous 243-frame target and up to 8 unique valid memories')
        result = np.zeros((243, 8, geo.GRID_H, geo.GRID_W), np.float32)
        stats = {'valid_points': 0, 'fallback_points': 0, 'memory_hit_computations': 0,
                 'motion_raycast_points': 0}
        self.synchronize()
        started = time.monotonic()
        u, v = geo.sample_pixels(self.settings.samples_per_patch_axis)
        for slot, memory in enumerate(memories):
            if memory not in self.hits_cache:
                self.hits_cache[memory] = self.scene.hits(memory, u, v)
                stats['memory_hit_computations'] += 1
            hits = self.hits_cache[memory]
            for start in range(0, 243, self.settings.target_batch_size):
                targets = target_indices[start:start+self.settings.target_batch_size]
                visible, work = self.visibility(hits, targets, reference_index=memory)
                result[start:start+len(targets), slot] = visible.reshape(len(targets), geo.GRID_H, geo.GRID_W, -1).mean(-1)
                for key, value in work.items():
                    stats[key] += value
        self.synchronize()
        stats['seconds'] = time.monotonic()-started
        return result, stats


def reduce_fractions(fractions, threshold):
    if fractions.shape != (243, 8, 15, 26) or not np.isfinite(fractions).all() or np.any((fractions < 0) | (fractions > 1)):
        raise ValueError('invalid source-frame visibility fractions')
    pooled = np.stack([fractions[a:b].max(0) for a, b in geo.latent_frame_spans()])
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('visible fraction must be in (0,1]')
    return pooled.astype(np.float64) >= threshold, pooled


def exact_fractions(scene, target_indices, memories, samples_per_axis=8, door_relevance_mode='strict'):
    """Existing per-ray oracle, keeping fractions for diagnostics."""
    result = np.zeros((243, 8, 15, 26), np.float32)
    u, v = geo.sample_pixels(samples_per_axis)
    for slot, memory in enumerate(memories):
        hits = scene.hits(memory, u, v)
        for row, target in enumerate(target_indices):
            result[row, slot] = door_motion.visible(scene, hits, memory, target, door_relevance_mode).reshape(15, 26, -1).mean(-1)
    return result

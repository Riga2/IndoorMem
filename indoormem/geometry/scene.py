"""House geometry and optical-height calibration used by exploration memory.

Adapted from the dataset semantic-depth renderer (house_semantic_depth_windows_v1).
Only geometry/calibration helpers are retained; there is no runtime /tmp import.
Interactive door panels use measured Unity pivots, extents and quaternion nlerp
motion. Fixed frames use the wall aperture minus the closed panel envelope.
Closed noninteractive doors remain coarse proxies. Windows are opaque;
floors/ceilings are room-bounded. Furniture and exact Unity meshes are not modeled.
Source snapshot SHA256: 3ddd7c948115ed5a0e4ba2e49a88257d9a217b0d76b5114a7f49aff76cee4e0a
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

WALL, DOOR, FLOOR, CEILING, WINDOW = 0, 1, 2, 3, 4

def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def frame_geometry(frame: dict[str, object]) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    intrinsics = frame.get("intrinsics")
    camera = frame.get("camera")
    if not isinstance(intrinsics, dict) or not isinstance(camera, dict):
        raise ValueError(f"frame {frame.get('frame_index')} is missing camera geometry")
    matrix = np.asarray(camera.get("camera_to_world_matrix"), dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"frame {frame.get('frame_index')} camera_to_world_matrix is not 4x4")
    required = ("width", "height", "fx", "fy", "cx", "cy")
    if any(key not in intrinsics for key in required):
        raise ValueError(f"frame {frame.get('frame_index')} has incomplete intrinsics")
    values = {key: float(intrinsics[key]) for key in required}
    return values, matrix[:3, :3], matrix[:3, 3]


def compatible_frame_geometry(
    frame: dict[str, object],
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Load a saved matrix or reconstruct a yaw-only ProcTHOR camera pose."""
    camera = frame.get("camera")
    if not isinstance(camera, dict):
        raise ValueError(f"frame {frame.get('frame_index')} has no camera")
    matrix = frame.get("camera_to_world_matrix", camera.get("camera_to_world_matrix"))
    if matrix is not None:
        return frame_geometry(dict(frame, camera=dict(camera, camera_to_world_matrix=matrix)))
    intrinsics = frame.get("intrinsics")
    position = camera.get("position")
    rotation_value = camera.get("rotation")
    if not isinstance(intrinsics, dict) or not isinstance(position, dict):
        raise ValueError(
            f"frame {frame.get('frame_index')} is missing camera geometry"
        )
    if not isinstance(rotation_value, dict):
        raise ValueError(f"frame {frame.get('frame_index')} has no camera rotation")
    pitch = float(rotation_value.get("x", 0.0))
    roll = float(rotation_value.get("z", 0.0))
    horizon = float(camera.get("horizon", 0.0))
    if max(abs(pitch), abs(roll), abs(horizon)) > 1e-5:
        raise ValueError(
            f"frame {frame.get('frame_index')} needs a saved matrix because "
            "its camera is pitched or rolled"
        )
    yaw = math.radians(float(rotation_value.get("y", 0.0)))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray(
        (
            (cosine, 0.0, sine),
            (0.0, 1.0, 0.0),
            (-sine, 0.0, cosine),
        ),
        dtype=np.float64,
    )
    required = ("width", "height", "fx", "fy", "cx", "cy")
    if any(key not in intrinsics for key in required):
        raise ValueError(
            f"frame {frame.get('frame_index')} has incomplete intrinsics"
        )
    values = {key: float(intrinsics[key]) for key in required}
    origin = np.asarray(
        (
            float(position["x"]),
            float(position["y"]),
            float(position["z"]),
        ),
        dtype=np.float64,
    )
    return values, rotation, origin


def points_inside_floorplan(
    world_x: np.ndarray,
    world_z: np.ndarray,
    polygons: Sequence[Sequence[tuple[float, float]]],
) -> np.ndarray:
    """Vectorized even-odd point-in-polygon test over the union of rooms."""
    inside_union = np.zeros(world_x.shape, dtype=bool)
    finite = np.isfinite(world_x) & np.isfinite(world_z)
    for polygon in polygons:
        inside = np.zeros(world_x.shape, dtype=bool)
        previous_x, previous_z = polygon[-1]
        for current_x, current_z in polygon:
            crosses_z = (current_z > world_z) != (previous_z > world_z)
            with np.errstate(divide="ignore", invalid="ignore"):
                crossing_x = (
                    (previous_x - current_x)
                    * (world_z - current_z)
                    / (previous_z - current_z)
                    + current_x
                )
            inside ^= crosses_z & (world_x < crossing_x)
            previous_x, previous_z = current_x, current_z
        inside_union |= inside & finite
    return inside_union


@dataclass(frozen=True)
class Rectangle:
    segment: tuple
    bottom: float
    top: float
    label: int


@dataclass(frozen=True)
class DoorLeaf:
    hinge: tuple[float, float]
    closed_segment: tuple
    bottom: float
    top: float
    thickness: float
    signed_swing_degrees: float
    interpolation: str = "quaternion_nlerp"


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
    calibrated_leaves: tuple[DoorLeaf, ...] = ()


@dataclass
class Geometry:
    groups: dict
    planes: dict
    doors: list[Door]
    windows: list[dict]
    wall_rectangle_count: int


def door_leaf_angle(signed_swing_degrees, openness):
    """Relative world-XZ rotation from Unity Quaternion.Lerp (normalized lerp)."""
    if not math.isfinite(openness) or not 0 <= openness <= 1:
        raise ValueError('door openness must be finite and in [0, 1]')
    half = math.radians(signed_swing_degrees)/2
    return 2*math.atan2(openness*math.sin(half), 1-openness+openness*math.cos(half))


def calibrated_door_leaves(house, calibration, house_sha256, trajectory_key):
    """Validate Unity measurements and return all interactive doors, no fallback."""
    if (calibration.get('schema') != 'procthor.door_motion.v1'
            or calibration.get('calibration_version') != 'unity_world_mesh_rigid_fit_v1'
            or calibration.get('coordinate_convention') != "world_xz: x'=cos(a)*x-sin(a)*z; z'=sin(a)*x+cos(a)*z"):
        raise ValueError('unsupported door-motion calibration schema/version/coordinate convention')
    if calibration.get('house_sha256') != house_sha256:
        raise ValueError('door-motion calibration house SHA256 mismatch')
    if calibration.get('source_trajectory_relative') != trajectory_key:
        raise ValueError('door-motion calibration trajectory mismatch')
    expected = {d['id']: d for d in house.get('doors', [])
                if d.get('openable') is True and 'doorframe' not in d.get('assetId', '').lower()}
    records = calibration.get('doors', [])
    ids = [d['source_door_id'] for d in records]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError(f'door-motion calibration door set mismatch: missing={sorted(set(expected)-set(ids))}, extra={sorted(set(ids)-set(expected))}')
    samples = np.asarray(calibration.get('sample_openness', []), dtype=float)
    if (samples.ndim != 1 or len(samples) < 3 or not np.isfinite(samples).all()
            or samples[0] != 0 or samples[-1] != 1 or not np.all(np.diff(samples) > 0)):
        raise ValueError('invalid door-motion calibration openness samples')
    result = {}
    for record in records:
        item = expected[record['source_door_id']]
        if (record.get('validation_passed') is not True or record.get('asset_id') != item.get('assetId')
                or any(record.get(k) != item.get(k) for k in ('wall0', 'wall1'))):
            raise ValueError(f"door-motion calibration asset/wall/validation mismatch: {item['id']}")
        leaves = record.get('leaves', [])
        if len(leaves) not in (1, 2):
            raise ValueError(f"unsupported calibrated leaf count: {item['id']}")
        converted = []
        for leaf in leaves:
            hinge = np.asarray(leaf['hinge_world_xz'], dtype=float)
            segment = np.asarray(leaf['closed_segment_world_xz'], dtype=float)
            values = np.asarray([leaf['bottom_y'], leaf['top_y'], leaf['thickness_meters'],
                                 leaf['signed_swing_degrees'], leaf['max_vertex_residual_meters']], dtype=float)
            if (hinge.shape != (2,) or segment.shape != (2, 2)
                    or not all(np.isfinite(a).all() for a in (hinge, segment, values))
                    or np.linalg.norm(segment[1]-segment[0]) < 1e-6
                    or values[1] <= values[0] or values[2] <= 0
                    or not 0 < abs(values[3]) <= 180 or not 0 <= values[4] <= 1e-3
                    or leaf.get('interpolation') != 'quaternion_nlerp'):
                raise ValueError(f"invalid calibrated door panel: {item['id']}")
            measured = np.asarray(leaf['measured_angles_degrees'], dtype=float)
            if (not np.array_equal(np.asarray(leaf['sample_openness'], dtype=float), samples)
                    or measured.shape != samples.shape or not np.isfinite(measured).all()
                    or not np.allclose(measured, [math.degrees(door_leaf_angle(values[3], t)) for t in samples], rtol=0, atol=1e-3)):
                raise ValueError(f"calibrated door angles do not match quaternion_nlerp: {item['id']}")
            converted.append(DoorLeaf(tuple(hinge), tuple(map(tuple, segment)), *map(float, values[:4])))
        result[item['id']] = tuple(converted)
    return result


def cross2d(first, second):
    return first[0]*second[1] - first[1]*second[0]


def wall_basis(wall):
    polygon = wall["polygon"]
    first = polygon[0]
    second = next(p for p in polygon[1:] if math.hypot(p["x"]-first["x"], p["z"]-first["z"]) > 1e-8)
    start = np.array([first["x"], first["z"]], dtype=float)
    delta = np.array([second["x"], second["z"]], dtype=float) - start
    length = float(np.linalg.norm(delta))
    bottom, top = min(p["y"] for p in polygon), max(p["y"] for p in polygon)
    if not np.isfinite([*start, *delta, bottom, top]).all() or top <= bottom:
        raise ValueError(f"Invalid rectangular wall: {wall['id']}")
    tangent = delta / length
    for p in polygon:
        relative = np.array([p["x"], p["z"]]) - start
        if abs(cross2d(tangent, relative)) > 1e-5:
            raise ValueError(f"Nonplanar wall: {wall['id']}")
    return start, tangent, length, float(bottom), float(top)


def aperture(item, walls):
    """holePolygon X is distance along wall0; Y is relative to its floor."""
    wall = walls[item["wall0"]]
    start, tangent, length, floor, top = wall_basis(wall)
    hole = item["holePolygon"]
    left, right = min(p["x"] for p in hole), max(p["x"] for p in hole)
    bottom, upper = floor + min(p["y"] for p in hole), floor + max(p["y"] for p in hole)
    # Wall endpoints are rounded to millimeters in these ProcTHOR houses,
    # while asset apertures retain submillimeter precision. Allow 1 mm of
    # boundary disagreement; retain the original aperture/hinge coordinates.
    # Wall cuts are already clipped to each wall in build_geometry().
    tolerance = 1e-3
    if (not np.isfinite([left, right, bottom, upper]).all() or right <= left or upper <= bottom
            or left < -tolerance or right > length + tolerance
            or bottom < floor-tolerance or upper > top+tolerance):
        raise ValueError(f"Aperture outside its wall: {item['id']} (wall={item['wall0']}, "
            f"hole_x=[{left:.9g}, {right:.9g}], wall_x=[0, {length:.9g}], "
            f"hole_y=[{bottom:.9g}, {upper:.9g}], wall_y=[{floor:.9g}, {top:.9g}], "
            f"tolerance={tolerance:g} m)")
    segment = (tuple(start + tangent*left), tuple(start + tangent*right))
    return segment, float(bottom), float(upper)


def _group_rectangles(rectangles):
    groups = defaultdict(list)
    seen = set()
    for rect in rectangles:
        endpoints = tuple(sorted(tuple(round(float(v), 8) for v in p) for p in rect.segment))
        key = (rect.bottom, rect.top, rect.label, endpoints)
        if key not in seen:
            seen.add(key)
            groups[(rect.bottom, rect.top, rect.label)].append(rect.segment)
    return dict(groups)


def calibrated_clear_aperture(segment, bottom, top, leaves):
    """Opening inside a fixed frame, inferred from the closed panel envelope.

    house.json describes the OUTER asset hole, including the fixed frame.
    Cutting that entire hole but inserting only the measured moving panels
    leaves false passages at both jambs and above the door. Keep those bands
    as static wall geometry, independently of the per-frame door state.

    This is a planar frame proxy, not a measurement of the stationary mesh.
    The wall plane must intersect the closed panel thickness, so oblique rays
    cannot slip between the plane and an offset panel. Double leaves share one
    opening: never infer a permanent centre post from the seam between them.
    """
    first, last = map(np.asarray, segment)
    length = np.linalg.norm(last-first)
    tangent = (last-first)/length
    normal = np.array([-tangent[1], tangent[0]])
    coordinates = []
    for leaf in leaves:
        relative = np.asarray(leaf.closed_segment)-first
        depth = relative@normal
        if (np.ptp(depth) > 1e-5 or np.max(np.abs(depth)) > leaf.thickness/2+1e-8):
            raise ValueError('closed calibrated panel must straddle its wall plane and run parallel to it')
        coordinates.extend(relative@tangent)
    left, right = max(0., min(coordinates)), min(length, max(coordinates))
    lower, upper = max(bottom, min(leaf.bottom for leaf in leaves)), min(top, max(leaf.top for leaf in leaves))
    if right-left <= 1e-8 or upper-lower <= 1e-8:
        raise ValueError('closed calibrated panels do not overlap their wall aperture')
    return (tuple(first+tangent*left), tuple(first+tangent*right)), lower, upper


def build_geometry(house, camera, metadata, *, windows=True, swing_side="away", door_motion=None):
    """Build coarse walls and panels; production requires calibrated door_motion.

    Uncalibrated construction remains available for analytic test fixtures.
    The precompute entry point always supplies a complete validated motion map.
    """
    walls = {w["id"]: w for w in house["walls"]}
    if len(walls) != len(house["walls"]):
        raise ValueError("Duplicate wall IDs")
    records = {d["source_door_id"]: d for d in metadata.get("all_floorplan_doors", [])}
    records.update({d["source_door_id"]: d for d in metadata.get("scheduled_doors", [])})
    cuts = defaultdict(list)
    door_models, window_records = [], []
    for kind, items in ((DOOR, house.get("doors", [])), (WINDOW, house.get("windows", []))):
        for item in items:
            segment, bottom, top = aperture(item, walls)
            calibrated = None
            cut_segment, cut_bottom, cut_top = segment, bottom, top
            if (kind == DOOR and item.get('openable') is True and door_motion is not None
                    and 'doorframe' not in item.get('assetId', '').lower()):
                calibrated = door_motion.get(item['id'])
                if not calibrated:
                    raise ValueError(f"Missing calibrated door motion: {item['id']}")
                try:
                    cut_segment, cut_bottom, cut_top = calibrated_clear_aperture(segment, bottom, top, calibrated)
                except ValueError as error:
                    raise ValueError(f"Invalid calibrated frame for {item['id']}: {error}") from error
            # Project the SAME world aperture onto both sides. wall1 can have
            # the reverse tangent: reusing wall0-local X on wall1 is incorrect.
            for wall_id in set((item["wall0"], item.get("wall1", item["wall0"]))):
                if wall_id not in walls:
                    if wall_id is not None and "exterior" in wall_id:
                        continue
                    raise ValueError(f"Missing wall {wall_id} for {item['id']}")
                start, tangent, length, _, _ = wall_basis(walls[wall_id])
                offsets = [np.asarray(p)-start for p in cut_segment]
                if any(abs(cross2d(tangent, p)) > 1e-4 for p in offsets):
                    raise ValueError(f"Aperture sides are not coplanar: {item['id']}")
                left, right = sorted(float(np.dot(p, tangent)) for p in offsets)
                cuts[wall_id].append((max(0.0, left), min(length, right), cut_bottom, cut_top, kind))
            if kind == WINDOW:
                window_records.append(dict(id=item["id"], asset_id=item.get("assetId"),
                    segment_world_xz=segment, bottom_y=bottom, top_y=top))
                continue
            record = records.get(item["id"], {})
            # Doorframes are permanent holes, not closed red door leaves.
            if "doorframe" in item.get("assetId", "").lower():
                continue
            interactive = item.get("openable") is True
            if interactive and any(item["id"] not in f["door_openness"] for f in camera["frames"]):
                raise ValueError(f"Missing saved door states: {item['id']}")
            if calibrated is not None:
                # Every leaf has its own measured pivot, extent, thickness and
                # signed angle. Camera approach direction plays no role here.
                first_angle = calibrated[0].signed_swing_degrees
                door_models.append(Door(item['id'], segment, bottom, top, True,
                    float(item.get('openness', 0.0)), len(calibrated), abs(first_angle),
                    1 if first_angle > 0 else -1, calibrated))
                continue
            anchor = next((f for f in camera["frames"] if f["door_openness"].get(item["id"], 0) > 1e-8), camera["frames"][0])
            position = anchor["camera"]["position"]
            tangent = np.asarray(segment[1])-segment[0]
            toward_camera = np.array([position["x"], position["z"]])-segment[0]
            sign = -1 if cross2d(tangent, toward_camera) >= 0 else 1
            if swing_side == "toward":
                sign *= -1
            leaves = int(record.get("modeled_leaf_count") or (2 if "double" in item.get("assetId", "").lower() else 1))
            angle = float(record.get("modeled_swing_degrees", 90.0))
            initial = float(item.get("openness", 0.0))
            if leaves not in (1, 2) or not math.isfinite(angle) or not 0 < angle <= 180 or not 0 <= initial <= 1:
                raise ValueError(f"Invalid door proxy settings: {item['id']}")
            door_models.append(Door(item["id"], segment, bottom, top, interactive, initial, leaves, angle, sign))

    rectangles = []
    for wall_id, wall in walls.items():
        if wall.get("empty"):
            continue
        start, tangent, length, bottom, top = wall_basis(wall)
        openings = cuts.get(wall_id, [])
        xs = sorted({0.0, length, *(max(0.0, min(length, x)) for o in openings for x in o[:2])})
        ys = sorted({bottom, top, *(max(bottom, min(top, y)) for o in openings for y in o[2:4])})
        for left, right in zip(xs, xs[1:]):
            for lower, upper in zip(ys, ys[1:]):
                if right-left < 1e-8 or upper-lower < 1e-8:
                    continue
                x, y = (left+right)/2, (lower+upper)/2
                covering = [o[4] for o in openings if o[0]-1e-8 <= x <= o[1]+1e-8 and o[2]-1e-8 <= y <= o[3]+1e-8]
                if DOOR in covering:
                    continue
                label = WINDOW if windows and WINDOW in covering else WALL
                rectangles.append(Rectangle((tuple(start+tangent*left), tuple(start+tangent*right)), lower, upper, label))

    planes = defaultdict(list)
    for room in house["rooms"]:
        polygon = room["floorPolygon"]
        floor = float(polygon[0]["y"])
        if len(polygon) < 3 or any(abs(p["y"]-floor) > 1e-6 for p in polygon):
            raise ValueError("Only flat room floors are supported")
        tops = [wall_basis(w)[4] for w in walls.values() if w.get("roomId") == room["id"]]
        if not tops:
            raise ValueError(f"Cannot infer ceiling for {room['id']}")
        points = tuple((float(p["x"]), float(p["z"])) for p in polygon)
        planes[(floor, FLOOR)].append(points)
        planes[(max(tops), CEILING)].append(points)
    return Geometry(_group_rectangles(rectangles), dict(planes), door_models, window_records, len(rectangles))


def door_rectangles(doors, states, thickness):
    result = []
    for door in doors:
        openness = float(states[door.id]) if door.interactive else door.initial_openness
        if not math.isfinite(openness) or not 0 <= openness <= 1:
            raise ValueError(f"Invalid saved openness: {door.id}")
        if door.calibrated_leaves:
            for leaf in door.calibrated_leaves:
                if leaf.interpolation != 'quaternion_nlerp':
                    raise ValueError(f'Unsupported door interpolation: {leaf.interpolation}')
                angle = door_leaf_angle(leaf.signed_swing_degrees, openness)
                c, s = math.cos(angle), math.sin(angle)
                hinge = np.asarray(leaf.hinge)
                rotation = np.array([[c, -s], [s, c]])
                # The measured pivot is not necessarily a panel endpoint.
                first, last = hinge+(np.asarray(leaf.closed_segment)-hinge)@rotation.T
                normal = np.array([-(last-first)[1], (last-first)[0]])/np.linalg.norm(last-first)*leaf.thickness/2
                points = (first+normal, last+normal, last-normal, first-normal)
                for i in range(4):
                    result.append(Rectangle((tuple(points[i]), tuple(points[(i+1)%4])), leaf.bottom, leaf.top, DOOR))
            continue
        first, last = map(np.asarray, door.segment)
        middle = (first+last)/2
        leaves = [(first, middle, door.swing_sign), (last, middle, -door.swing_sign)] if door.leaves == 2 else [(first, last, door.swing_sign)]
        for hinge, closed_tip, sign in leaves:
            angle = math.radians(door.angle_degrees)*openness*sign
            c, s = math.cos(angle), math.sin(angle)
            delta = closed_tip-hinge
            tip = hinge + np.array([c*delta[0]-s*delta[1], s*delta[0]+c*delta[1]])
            normal = np.array([-(tip-hinge)[1], (tip-hinge)[0]]) / np.linalg.norm(tip-hinge) * thickness/2
            points = (hinge+normal, tip+normal, tip-normal, hinge-normal)
            for i in range(4):
                result.append(Rectangle((tuple(points[i]), tuple(points[(i+1)%4])), door.bottom, door.top, DOOR))
    return result


def fit_offset(floor_offsets, ceiling_offsets):
    """Robust shared mode: furniture biases floor/ceiling estimates oppositely."""
    samples = [np.asarray(values, dtype=float) for values in (floor_offsets, ceiling_offsets)]
    samples = [a[np.isfinite(a) & (a >= -0.2) & (a <= 1.2)] for a in samples]
    if min(map(len, samples)) < 100:
        raise ValueError("Insufficient floor/ceiling depth evidence; specify --camera-y-offset explicitly")
    edges = np.arange(-0.2, 1.2001, 0.01)
    histograms = [np.convolve(np.histogram(a, bins=edges)[0], np.ones(7), mode="same") for a in samples]
    # Both sides must support the mode: a large floor-standing object cannot
    # by itself redefine the eye height, nor can a ceiling lamp.
    scores = np.minimum(histograms[0]/len(samples[0]), histograms[1]/len(samples[1]))
    best = int(np.argmax(scores))
    centre = float((edges[best]+edges[best+1])/2)
    inliers = [a[np.abs(a-centre) <= 0.04] for a in samples]
    if min(map(len, inliers)) < 100 or float(scores[best]) < 0.08:
        raise ValueError("Floor/ceiling depth do not agree on camera height; specify --camera-y-offset explicitly")
    medians = [float(np.median(a)) for a in inliers]
    if abs(medians[0]-medians[1]) > 0.04:
        raise ValueError("Floor/ceiling camera-height estimates disagree")
    estimate = sum(medians)/2
    # 8-bit previews have quantization error. Snap only when supported by the
    # measured mode: 0 means optical poses; +0.675 is the standing-agent offset
    # already supported by the repository's earlier world-XYZ renderer.
    resolved = next((value for value in (0.0, 0.675) if abs(estimate-value) <= 0.025), estimate)
    return dict(offset_meters=resolved, measured_offset_meters=estimate,
                floor_offset_median=medians[0], ceiling_offset_median=medians[1],
                floor_inliers=len(inliers[0]), ceiling_inliers=len(inliers[1]),
                floor_samples=len(samples[0]), ceiling_samples=len(samples[1]),
                minimum_joint_support=float(scores[best]))


def resolve_offset(directory, camera, metadata, model, requested):
    if requested != "auto":
        offset = float(requested)
        if not math.isfinite(offset):
            raise ValueError("camera-y-offset must be finite")
        return dict(method="explicit_offset", offset_meters=offset)
    depth_settings = metadata["depth"]
    maximum = float(depth_settings["preview_max_meters"])
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("Invalid depth preview scale for height calibration")
    floor_offsets, ceiling_offsets, files = [], [], {}
    indices = np.unique(np.linspace(0, camera["frame_count"]-1, min(12, camera["frame_count"]), dtype=int))
    for index in indices:
        frame = camera["frames"][int(index)]
        intrinsics, rotation, origin = compatible_frame_geometry(frame)
        path = directory/"depth_vis"/f"{index:06d}.png"
        files[path.relative_to(directory).as_posix()] = fingerprint(path)
        with Image.open(path) as image:
            values = np.asarray(image.convert("L"), dtype=float)[::8, ::8]
            if image.size != (int(intrinsics["width"]), int(intrinsics["height"])):
                raise ValueError("Depth preview dimensions differ from camera intrinsics")
        if depth_settings.get("preview_inverted"):
            values = 255-values
        depths = values/255*maximum
        xs = (np.arange(0, int(intrinsics["width"]), 8)-intrinsics["cx"])/intrinsics["fx"]
        ys = -(np.arange(0, int(intrinsics["height"]), 8)-intrinsics["cy"])/intrinsics["fy"]
        dx, dz = rotation[0, 0]*xs+rotation[0, 2], rotation[2, 0]*xs+rotation[2, 2]
        hit_x, hit_z = origin[0]+depths*dx[None, :], origin[2]+depths*dz[None, :]
        for (height, label), polygons in model.planes.items():
            rows = ys < -0.15 if label == FLOOR else ys > 0.15
            candidate = rows[:, None] & (values > 0) & (values < 254)
            inside = points_inside_floorplan(hit_x, hit_z, polygons)
            offsets = height - depths*ys[:, None] - origin[1]
            (floor_offsets if label == FLOOR else ceiling_offsets).extend(offsets[candidate & inside].tolist())
    return dict(method="joint_floor_ceiling_depth_preview_mode", **fit_offset(floor_offsets, ceiling_offsets),
                sample_frame_indices=[int(i) for i in indices], depth_samples_sha256=files,
                note="Constant optical-Y correction only; original saved camera files are unchanged")


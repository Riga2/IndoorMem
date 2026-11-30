"""Room geometry, wall/panel clearance, grid paths and camera projection."""
from __future__ import annotations

from dataclasses import replace
from typing import Any
import heapq
import math
import numpy as np

import indoormem.geometry.dsl as _floorplan
import indoormem.geometry.control as _reference

# Segment

def cross_2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[1] - a[1] * b[0]

def segment_intersection(p0: tuple[float, float], p1: tuple[float, float], q0: tuple[float, float], q1: tuple[float, float], epsilon: float=1e-08) -> tuple[float, float] | None:
    """Return path and door parameters for a non-collinear segment intersection."""
    r = (p1[0] - p0[0], p1[1] - p0[1])
    s = (q1[0] - q0[0], q1[1] - q0[1])
    denominator = cross_2d(r, s)
    if abs(denominator) <= epsilon:
        return None
    q_minus_p = (q0[0] - p0[0], q0[1] - p0[1])
    path_parameter = cross_2d(q_minus_p, s) / denominator
    door_parameter = cross_2d(q_minus_p, r) / denominator
    if -epsilon <= path_parameter <= 1.0 + epsilon and -epsilon <= door_parameter <= 1.0 + epsilon:
        return (path_parameter, door_parameter)
    return None

def point_to_segment_distance(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    direction = (end[0] - start[0], end[1] - start[1])
    length_squared = direction[0] * direction[0] + direction[1] * direction[1]
    if length_squared <= 1e-16:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    projection = ((point[0] - start[0]) * direction[0] + (point[1] - start[1]) * direction[1]) / length_squared
    projection = min(1.0, max(0.0, projection))
    closest = (start[0] + projection * direction[0], start[1] + projection * direction[1])
    return math.hypot(point[0] - closest[0], point[1] - closest[1])


# Opening

def opening_door_world_segment(door: dict[str, Any], walls_by_id: dict[str, dict[str, Any]]) -> tuple[tuple[float, float], tuple[float, float], float] | None:
    hole = door.get('holePolygon', [])
    if len(hole) < 2:
        return None
    wall = walls_by_id.get(str(door.get('wall0')))
    if wall is None:
        wall = walls_by_id.get(str(door.get('wall1')))
    if wall is None:
        return None
    polygon = wall.get('polygon', [])
    if len(polygon) < 2:
        return None
    start_x = round(float(polygon[0]['x']), 3)
    start_z = round(float(polygon[0]['z']), 3)
    dx = round(float(polygon[1]['x']), 3) - start_x
    dz = round(float(polygon[1]['z']), 3) - start_z
    wall_length = math.hypot(dx, dz)
    if wall_length <= 1e-08:
        return None
    hole_start = max(0.0, min(wall_length, min((float(point['x']) for point in hole))))
    hole_end = max(0.0, min(wall_length, max((float(point['x']) for point in hole))))
    if hole_end - hole_start <= 1e-08:
        return None
    unit_x = dx / wall_length
    unit_z = dz / wall_length
    start = (start_x + unit_x * hole_start, start_z + unit_z * hole_start)
    end = (start_x + unit_x * hole_end, start_z + unit_z * hole_end)
    return (start, end, hole_end - hole_start)


# Polygon

def room_polygons(house: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    result: dict[str, list[tuple[float, float]]] = {}
    for room in house.get('rooms', []):
        polygon = room.get('floorPolygon', [])
        result[str(room['id'])] = [(float(point['x']), float(point['z'])) for point in polygon]
    return result

def point_on_segment(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float], epsilon: float=1e-05) -> bool:
    cross = (point[0] - start[0]) * (end[1] - start[1]) - (point[1] - start[1]) * (end[0] - start[0])
    if abs(cross) > epsilon:
        return False
    dot = (point[0] - start[0]) * (end[0] - start[0]) + (point[1] - start[1]) * (end[1] - start[1])
    squared_length = (end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2
    return -epsilon <= dot <= squared_length + epsilon

def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    if len(polygon) < 3:
        return False
    inside = False
    previous = polygon[-1]
    for current in polygon:
        if point_on_segment(point, previous, current):
            return True
        if (current[1] > point[1]) != (previous[1] > point[1]):
            intersection_x = (previous[0] - current[0]) * (point[1] - current[1]) / (previous[1] - current[1]) + current[0]
            if point[0] < intersection_x:
                inside = not inside
        previous = current
    return inside

def point_to_polygon_boundary_distance(point: tuple[float, float], polygon: list[tuple[float, float]]) -> float:
    """Return the shortest planar distance from a point to a polygon edge."""
    if len(polygon) < 2:
        return float('inf')
    minimum = float('inf')
    for (start, end) in zip(polygon, polygon[1:] + polygon[:1]):
        dx = end[0] - start[0]
        dz = end[1] - start[1]
        squared_length = dx * dx + dz * dz
        if squared_length <= 1e-12:
            projection = 0.0
        else:
            projection = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dz) / squared_length
            projection = min(1.0, max(0.0, projection))
        closest = (start[0] + projection * dx, start[1] + projection * dz)
        minimum = min(minimum, math.hypot(point[0] - closest[0], point[1] - closest[1]))
    return minimum

def polygon_door_world_segment(house: dict[str, Any], door_id: str) -> tuple[tuple[float, float], tuple[float, float]]:
    walls = {str(wall.get('id')): wall for wall in house.get('walls', []) if isinstance(wall, dict)}
    for door in house.get('doors', []):
        if str(door.get('id')) != door_id:
            continue
        value = opening_door_world_segment(door, walls)
        if value is None:
            raise RuntimeError(f'Could not derive world segment for {door_id}')
        return (value[0], value[1])
    raise KeyError(f'House has no door {door_id}')

def nearest_reachable_in_room(reachable: list[dict[str, float]], polygon: list[tuple[float, float]], target: tuple[float, float]) -> dict[str, float]:
    candidates = [position for position in reachable if point_in_polygon((float(position['x']), float(position['z'])), polygon)]
    if not candidates:
        raise RuntimeError('No reachable positions lie inside the requested room')
    result = min(candidates, key=lambda position: (float(position['x']) - target[0]) ** 2 + (float(position['z']) - target[1]) ** 2)
    distance = math.hypot(float(result['x']) - target[0], float(result['z']) - target[1])
    if distance > 1.0:
        raise RuntimeError(f'Nearest reachable door-side pose is unexpectedly far away: {distance:.3f} m')
    return {axis: float(result[axis]) for axis in ('x', 'y', 'z')}

def shortest_room_grid_path(reachable: list[dict[str, float]], room_polygon: list[tuple[float, float]], start: dict[str, float], goal: dict[str, float], grid_size: float, *, minimum_wall_clearance: float=0.0, wall_clearance_transition_distance: float=0.0, wall_clearance_transition_endpoints: list[dict[str, float]] | None=None, preferred_wall_clearance: float=0.0, wall_clearance_weight: float=0.0, history_avoid_positions: list[dict[str, float]] | None=None, history_avoidance_radius: float=0.0, history_avoidance_weight: float=0.0, turn_penalty_meters: float=0.0) -> list[dict[str, float]]:
    """A* over reachable lattice points, constrained to one source room.

    ``minimum_wall_clearance`` is enforced away from endpoints.  When an
    endpoint is beside a doorway, ``wall_clearance_transition_distance``
    creates a short linear ramp from the portal into the clearance-valid room
    interior.  The preferred clearance remains a soft A* cost above that hard
    floor. A positive ``turn_penalty_meters`` charges each change between the
    eight grid headings, in equivalent unweighted path metres. The search state
    then includes the incoming heading; zero preserves the legacy position-only
    search and tie-breaking. The first step has no turn cost (no entry heading
    is prescribed), and endpoints/door crossings are never moved.
    """
    if minimum_wall_clearance < 0 or wall_clearance_transition_distance < 0 or preferred_wall_clearance < 0 or (wall_clearance_weight < 0):
        raise ValueError('Wall-clearance path settings must be non-negative')
    if history_avoidance_radius < 0 or history_avoidance_weight < 0:
        raise ValueError('History-avoidance path settings must be non-negative')
    if not math.isfinite(turn_penalty_meters) or turn_penalty_meters < 0:
        raise ValueError('Turn penalty must be finite and non-negative')
    if not math.isfinite(grid_size) or grid_size <= 0:
        raise ValueError('Grid size must be finite and positive')
    history = history_avoid_positions or []
    start_key = (int(round(start['x'] / grid_size)), int(round(start['z'] / grid_size)))
    goal_key = (int(round(goal['x'] / grid_size)), int(round(goal['z'] / grid_size)))
    transition_endpoints = [endpoint for endpoint in wall_clearance_transition_endpoints or [] if point_to_polygon_boundary_distance((float(endpoint['x']), float(endpoint['z'])), room_polygon) < minimum_wall_clearance - 1e-06]
    candidates: dict[tuple[int, int], dict[str, float]] = {}
    for position in reachable:
        if not point_in_polygon((position['x'], position['z']), room_polygon):
            continue
        key = (int(round(position['x'] / grid_size)), int(round(position['z'] / grid_size)))
        clearance = point_to_polygon_boundary_distance((float(position['x']), float(position['z'])), room_polygon)
        required_clearance = minimum_wall_clearance
        if transition_endpoints and wall_clearance_transition_distance > 0:
            for endpoint in transition_endpoints:
                endpoint_distance = math.hypot(float(position['x']) - float(endpoint['x']), float(position['z']) - float(endpoint['z']))
                ramp = minimum_wall_clearance * min(1.0, endpoint_distance / wall_clearance_transition_distance)
                required_clearance = min(required_clearance, ramp)
        if clearance < required_clearance - 1e-06:
            continue
        candidates[key] = position
    if start_key not in candidates or goal_key not in candidates:
        raise RuntimeError('A room-constrained waypoint is absent from the reachable grid')
    clearance_multiplier: dict[tuple[int, int], float] = {}
    for (key, position) in candidates.items():
        multiplier = 1.0
        if preferred_wall_clearance > 0 and wall_clearance_weight > 0:
            clearance = point_to_polygon_boundary_distance((float(position['x']), float(position['z'])), room_polygon)
            deficit = max(0.0, preferred_wall_clearance - clearance)
            normalized = deficit / preferred_wall_clearance
            multiplier += wall_clearance_weight * normalized * normalized
        if history and history_avoidance_radius > 0 and (history_avoidance_weight > 0):
            nearest_history_distance = min((math.hypot(float(position['x']) - float(previous['x']), float(position['z']) - float(previous['z'])) for previous in history))
            normalized_reuse = max(0.0, 1.0 - nearest_history_distance / history_avoidance_radius)
            multiplier += history_avoidance_weight * normalized_reuse * normalized_reuse
        clearance_multiplier[key] = multiplier

    def heuristic(key: tuple[int, int]) -> float:
        return math.hypot(key[0] - goal_key[0], key[1] - goal_key[1])
    turn_cost = turn_penalty_meters / grid_size
    start_state = (*start_key, -1)
    queue: list[tuple[float, float, tuple[int, int, int]]] = [(heuristic(start_key), 0.0, start_state)]
    costs = {start_state: 0.0}
    parents: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    goal_state = None
    neighbor_steps = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while queue:
        (_, cost, state) = heapq.heappop(queue)
        current = state[:2]
        if cost > costs.get(state, float('inf')) + 1e-09:
            continue
        if current == goal_key:
            goal_state = state
            break
        for (heading, (dx, dz)) in enumerate(neighbor_steps):
            neighbor = (current[0] + dx, current[1] + dz)
            if neighbor not in candidates:
                continue
            if dx and dz:
                if (current[0] + dx, current[1]) not in candidates or (current[0], current[1] + dz) not in candidates:
                    continue
            base_step_cost = math.sqrt(2.0) if dx and dz else 1.0
            step_cost = base_step_cost * 0.5 * (clearance_multiplier[current] + clearance_multiplier[neighbor])
            if state[2] != -1 and state[2] != heading:
                step_cost += turn_cost
            neighbor_state = (*neighbor, heading if turn_cost > 0 else -1)
            new_cost = cost + step_cost
            if new_cost + 1e-09 >= costs.get(neighbor_state, float('inf')):
                continue
            costs[neighbor_state] = new_cost
            parents[neighbor_state] = state
            heapq.heappush(queue, (new_cost + heuristic(neighbor), new_cost, neighbor_state))
    if goal_state is None:
        raise RuntimeError(f'No room-constrained reachable path connects loop waypoints start={start} goal={goal}; candidates={len(candidates)}')
    states = [goal_state]
    while states[-1] != start_state:
        states.append(parents[states[-1]])
    keys = [state[:2] for state in reversed(states)]
    points = [{'x': float(candidates[key]['x']), 'y': float(start['y']), 'z': float(candidates[key]['z'])} for key in keys]
    simplified = [points[0]]
    for index in range(1, len(points) - 1):
        previous = points[index - 1]
        current = points[index]
        following = points[index + 1]
        first_direction = (round(current['x'] - previous['x'], 6), round(current['z'] - previous['z'], 6))
        second_direction = (round(following['x'] - current['x'], 6), round(following['z'] - current['z'], 6))
        if first_direction != second_direction:
            simplified.append(current)
    simplified.append(points[-1])
    return simplified

def path_crosses_segment(path: list[dict[str, float]], segment: tuple[tuple[float, float], tuple[float, float]]) -> bool:
    for (previous, current) in zip(path, path[1:]):
        if segment_intersection((previous['x'], previous['z']), (current['x'], current['z']), segment[0], segment[1]) is not None:
            return True
    return False

def densify_polyline(points: list[dict[str, float]], step: float) -> list[dict[str, float]]:
    dense = [dict(points[0])]
    for (start, end) in zip(points, points[1:]):
        distance = math.sqrt(sum(((end[axis] - start[axis]) ** 2 for axis in ('x', 'y', 'z'))))
        count = max(1, int(math.ceil(distance / step)))
        for index in range(1, count + 1):
            alpha = index / count
            dense.append({axis: start[axis] + alpha * (end[axis] - start[axis]) for axis in ('x', 'y', 'z')})
    return dense

def signed_yaw_delta(start: float, end: float) -> float:
    return (end - start + 180.0) % 360.0 - 180.0

def camera_intrinsics(width: int, height: int, field_of_view: float) -> dict[str, Any]:
    focal = 0.5 * height / math.tan(math.radians(field_of_view) * 0.5)
    cx = (width - 1.0) * 0.5
    cy = (height - 1.0) * 0.5
    return {'width': width, 'height': height, 'vertical_field_of_view_degrees': field_of_view, 'fx': focal, 'fy': focal, 'cx': cx, 'cy': cy, 'matrix': [[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]]}


# Scene

SCALE = 0.1

DOOR_HEIGHT = 2.1

DOOR_THICKNESS = _reference.DEFAULT_DOOR_THICKNESS

def world(p):
    return [float(p[0]) * SCALE, -float(p[1]) * SCALE]

def rotate(hinge, tip, angle):
    delta = np.asarray(tip) - hinge
    (c, s) = (math.cos(angle), math.sin(angle))
    return np.asarray(hinge) + [c * delta[0] - s * delta[1], s * delta[0] + c * delta[1]]

def leaf_segments(door, openness):
    return [(np.asarray(leaf['hinge']), rotate(leaf['hinge'], leaf['closed_tip'], math.radians(leaf['signed_angle_degrees']) * openness)) for leaf in door['leaves']]

def _fits_swing(state, drawing, side):
    """Check centerline sweep containment; full camera/door clearance is separate."""
    polygons = {r.id: r.polygon for r in state.rooms}
    for (hinge, _, arc) in drawing['leaves']:
        for tip in arc[1:]:
            for fraction in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
                p = tuple((hinge[k] + fraction * (tip[k] - hinge[k]) for k in (0, 1)))
                if side == 'OUTSIDE':
                    if any((_floorplan.contains(p, poly) for poly in polygons.values())):
                        return False
                elif not (_floorplan.contains(p, polygons[side]) or any((_floorplan.on_segment(p, e) for e in _floorplan.edges(polygons[side])))):
                    return False
    return True

def build_scene(state):
    """Resolve DSL defaults without constructing a Unity house or altering the DSL."""
    wall_height = state.wall_height
    _floorplan.validate_wall_height(wall_height)
    rooms = [dict(id=r.id, type=r.type, polygon=[world(p) for p in r.polygon]) for r in state.rooms]
    rectangles = []
    nav_walls = []
    for segment in _floorplan.wall_segments(state):
        seg = [world(p) for p in segment]
        rectangles.append(dict(segment=seg, bottom=0.0, top=wall_height, label=_reference.WALL))
        nav_walls.append(seg)
    doors = []
    resolved_doors = []
    for d in state.doors:
        segment = [world(p) for p in d.segment]
        rectangles.append(dict(segment=segment, bottom=d.height, top=wall_height, label=_reference.WALL))
        if 'OUTSIDE' in d.connect:
            nav_walls.append(segment)
        if d.kind == 'PASSAGE':
            resolved_doors.append(d)
            continue
        hinges = [d.hinge] if d.hinge else ['FIRST', 'SECOND'] if d.kind == 'SINGLE' else [None]
        sides = [d.swing_into] if d.swing_into else d.connect
        selected = None
        for hinge in hinges:
            for side in sides:
                candidate = replace(d, hinge=hinge, swing_into=side)
                view = replace(state.view, door_states={d.id: 1.0}) if state.view else _floorplan.View(state.rooms[0].id, (0, 0), 0, door_states={d.id: 1.0})
                temporary = replace(state, doors=[candidate], view=view)
                drawing = _floorplan.door_drawings(temporary)[0]
                if _fits_swing(state, drawing, side):
                    selected = (candidate, drawing)
                    break
            if selected:
                break
        if selected is None:
            raise ValueError(f'{d.id}: door swing exits its designated region; correct HINGE/SWING_INTO or geometry')
        (candidate, drawing) = selected
        resolved_doors.append(candidate)
        leaves = []
        for (pivot, opened, arc) in drawing['leaves']:
            (hinge, closed, tip) = map(lambda p: np.asarray(world(p)), (pivot, arc[0], opened))
            (a, b) = (closed - hinge, tip - hinge)
            angle = math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], np.dot(a, b)))
            leaves.append(dict(hinge=hinge.tolist(), closed_tip=closed.tolist(), signed_angle_degrees=angle))
        doors.append(dict(id=d.id, kind=d.kind, connect=d.connect, segment=segment, leaves=leaves, initial_openness=state.view.door_states.get(d.id, 0.0) if state.view else 0.0, hinge=candidate.hinge, swing_into=candidate.swing_into, inferred_hinge=d.kind == 'SINGLE' and d.hinge is None, inferred_swing=d.swing_into is None))
        if d.height != DOOR_HEIGHT:
            doors[-1]['height'] = d.height
    for window in state.windows:
        seg = [world(p) for p in window.segment]
        nav_walls.append(seg)
        sill, top_y = window.sill_height, window.sill_height + window.height
        for (bottom, top, label) in ((0.0, sill, _reference.WALL), (sill, top_y, _reference.WINDOW), (top_y, wall_height, _reference.WALL)):
            rectangles.append(dict(segment=seg, bottom=bottom, top=top, label=label))
    scene = dict(schema='floorplan.exploration_geometry.v1', units='meters', world_axes='X right, Y up, Z = -0.1 * DSL v', scale_meters_per_unit=SCALE, wall_height=wall_height, door_height=DOOR_HEIGHT, door_thickness=DOOR_THICKNESS, rooms=rooms, doors=doors, nav_walls=nav_walls, rectangles=rectangles)
    return (scene, replace(state, doors=resolved_doors))

def distances(points, segments):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    segments = np.asarray(segments, dtype=float).reshape(-1, 2, 2)
    if not len(segments):
        return np.full(len(points), np.inf)
    (a, delta) = (segments[:, 0], segments[:, 1] - segments[:, 0])
    offsets = points[:, None, :] - a
    t = np.clip(np.sum(offsets * delta, axis=-1) / np.sum(delta * delta, axis=-1), 0.0, 1.0)
    return np.sqrt(np.min(np.sum((offsets - t[..., None] * delta) ** 2, axis=-1), axis=1))

def segment_clearance(a, b, obstacles):
    """Minimum distance of two segments, including interior intersections."""
    obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 2, 2)
    if not len(obstacles):
        return math.inf
    (a, b) = (np.asarray(a), np.asarray(b))
    u = b - a
    if np.linalg.norm(u) < 1e-10:
        return float(distances([a], obstacles)[0])
    (c, v) = (obstacles[:, 0], obstacles[:, 1] - obstacles[:, 0])
    cross = lambda x, y: x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
    denominator = cross(u, v)
    with np.errstate(divide='ignore', invalid='ignore'):
        (t, s) = (cross(c - a, v) / denominator, cross(c - a, u) / denominator)
    if np.any((abs(denominator) > 1e-10) & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)):
        return 0.0
    return float(min(distances([a, b], obstacles).min(), distances(obstacles.reshape(-1, 2), [(a, b)]).min()))

def door_sweep_segments(door, first=0.0, last=1.0):
    return [seg for fraction in np.linspace(first, last, 91) for seg in leaf_segments(door, float(fraction))]

class SceneCollision:

    def __init__(self, scene, clearance=0.3):
        (self.scene, self.clearance) = (scene, clearance)
        self.polygons = [r['polygon'] for r in scene['rooms']]
        self.walls = np.asarray(scene['nav_walls'], dtype=float).reshape(-1, 2, 2)
        self.door_radius = clearance + scene['door_thickness'] / 2
        self.open_states = {d['id']: d['initial_openness'] if 'OUTSIDE' in d['connect'] else 1.0 for d in scene['doors']}
        self.open_leaves = self.leaves(self.open_states)

    def leaves(self, states):
        return [s for d in self.scene['doors'] for s in leaf_segments(d, states[d['id']])]

    def inside(self, points):
        p = np.asarray(points, dtype=float).reshape(-1, 2)
        return _reference.points_inside_floorplan(p[:, 0], p[:, 1], self.polygons)

    def safe_points(self, points, states=None):
        leaves = self.open_leaves if states is None else self.leaves(states)
        return self.inside(points) & (distances(points, self.walls) >= self.clearance - 1e-07) & (distances(points, leaves) >= self.door_radius - 1e-07)

    def safe_segment(self, a, b, states=None):
        leaves = self.open_leaves if states is None else self.leaves(states)
        return self.inside([(np.asarray(a) + b) / 2])[0] and segment_clearance(a, b, self.walls) >= self.clearance - 1e-07 and (segment_clearance(a, b, leaves) >= self.door_radius - 1e-07)

    def safe_motion_point(self, p):
        return bool(self.safe_points([(p['x'], p['z'])])[0])

def camera_matrix(position, yaw, pitch):
    (y, p) = (math.radians(yaw), math.radians(pitch))
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    matrix = np.eye(4)
    matrix[:3, :3] = ry @ rx
    matrix[:3, 3] = [position[k] for k in ('x', 'y', 'z')]
    return matrix

def moving_rectangles(scene, states):
    panels = []
    for door in scene['doors']:
        for leaf in door['leaves']:
            angle = leaf['signed_angle_degrees']
            panels.append(_reference.Door(door['id'], (tuple(leaf['hinge']), tuple(leaf['closed_tip'])), 0.0, door.get('height', scene['door_height']), True, door['initial_openness'], 1, abs(angle), 1 if angle > 0 else -1))
    return [dict(segment=r.segment, bottom=r.bottom, top=r.top, label=r.label) for r in _reference.door_rectangles(panels, states, scene['door_thickness'])]

def render_maps(frame, scene, near_depth=0.02, max_depth=20.0):
    """Full pinhole ray intersections; unlike the old column shortcut, pitch works."""
    intr = frame['intrinsics']
    (width, height) = (intr['width'], intr['height'])
    matrix = np.asarray(frame['camera_to_world_matrix'])
    (rotation, origin) = (matrix[:3, :3], matrix[:3, 3])
    xs = (np.arange(width, dtype=float) - intr['cx'])[None, :] / intr['fx']
    ys = -(np.arange(height, dtype=float) - intr['cy'])[:, None] / intr['fy']
    rays = [rotation[k, 0] * xs + rotation[k, 1] * ys + rotation[k, 2] for k in range(3)]
    best = np.full((height, width), np.inf)
    labels = np.zeros((height, width), dtype=np.uint8)
    rectangles = [*scene['rectangles'], *moving_rectangles(scene, frame['door_openness'])]
    groups = {}
    for rectangle in rectangles:
        (a, b) = np.asarray(rectangle['segment'])
        tangent = (b - a) / np.linalg.norm(b - a)
        if tangent[0] < -1e-08 or (abs(tangent[0]) < 1e-08 and tangent[1] < 0):
            tangent = -tangent
        normal = np.array([-tangent[1], tangent[0]])
        constant = float(np.dot(a, normal))
        key = (*np.round(normal, 9), round(constant, 9))
        group = groups.setdefault(key, (normal, tangent, constant, []))
        (left, right) = sorted((float(np.dot(a, tangent)), float(np.dot(b, tangent))))
        group[3].append((left, right, rectangle['bottom'], rectangle['top'], rectangle['label']))
    for (normal, tangent, constant, pieces) in groups.values():
        denominator = normal[0] * rays[0] + normal[1] * rays[2]
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = (constant - normal[0] * origin[0] - normal[1] * origin[2]) / denominator
            along = np.dot(origin[[0, 2]], tangent) + depth * (tangent[0] * rays[0] + tangent[1] * rays[2])
            hit_y = origin[1] + depth * rays[1]
        eligible = np.isfinite(depth) & (depth >= near_depth) & (depth <= max_depth) & (depth < best)
        for (left, right, bottom, top, label) in pieces:
            mask = eligible & (along >= left - 1e-08) & (along <= right + 1e-08) & (hit_y >= bottom - 1e-08) & (hit_y <= top + 1e-08)
            (best[mask], labels[mask]) = (depth[mask], label)
    polygons = [r['polygon'] for r in scene['rooms']]
    for (plane_y, label) in ((0.0, _reference.FLOOR), (scene['wall_height'], _reference.CEILING)):
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = np.broadcast_to((plane_y - origin[1]) / rays[1], best.shape)
        mask = np.isfinite(depth) & (depth >= near_depth) & (depth <= max_depth) & (depth < best)
        (rows, cols) = np.nonzero(mask)
        t = depth[rows, cols]
        inside = _reference.points_inside_floorplan(origin[0] + t * rays[0][rows, cols], origin[2] + t * rays[2][rows, cols], polygons)
        (rows, cols, t) = (rows[inside], cols[inside], t[inside])
        (best[rows, cols], labels[rows, cols]) = (t, label)
    return (np.where(np.isfinite(best), best, 0.0).astype(np.float32), labels)

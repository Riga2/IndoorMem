"""Floorplan DSL parsing, validation and SVG visualization."""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from html import escape
import math
import re
import xml.etree.ElementTree as ET



# Dsl

Point = tuple[float, float]

Segment = tuple[Point, Point]

ROOM_TYPE_PATTERN = re.compile('[A-Z][A-Z0-9_]*')

COLORS = {'SINGLE': '#b45336', 'DOUBLE': '#7952ad', 'PASSAGE': '#138775'}

ROOM_COLORS = {'LIVING_ROOM': '#e5efe8', 'BEDROOM': '#ece6f3', 'KITCHEN': '#fbecd5', 'BATHROOM': '#dfeef5', 'DINING_ROOM': '#f3e5de', 'OFFICE': '#e5eaf5'}

EPS = 1e-08

DEFAULT_WALL_HEIGHT = 2.8

MIN_WALL_HEIGHT = 2.5

MAX_WALL_HEIGHT = 5.03

class DSLError(ValueError):
    """An invalid DSL field or geometric relationship."""

@dataclass
class Room:
    id: str
    type: str
    polygon: list[Point]

@dataclass
class Door:
    id: str
    connect: list[str]
    segment: Segment
    kind: str = 'SINGLE'
    hinge: str | None = None
    swing_into: str | None = None
    height: float = 2.1

@dataclass
class Window:
    id: str
    room: str
    segment: Segment
    sill_height: float = 0.9
    height: float = 1.2

@dataclass
class View:
    room: str
    position: Point
    yaw: float
    height: float = 1.5
    pitch: float = 0.0
    vfov: float = 60.0
    aspect: tuple[int, int] = (26, 15)
    door_states: dict[str, float] = field(default_factory=dict)

@dataclass
class State:
    rooms: list[Room]
    doors: list[Door]
    windows: list[Window]
    view: View | None
    wall_height: float = DEFAULT_WALL_HEIGHT

def require(condition, message):
    if not condition:
        raise DSLError(message)

def validate_wall_height(height):
    require(math.isfinite(height) and MIN_WALL_HEIGHT <= height <= MAX_WALL_HEIGHT, f'WALL_HEIGHT: expected {MIN_WALL_HEIGHT:.2f}..{MAX_WALL_HEIGHT:.2f} meters (inclusive)')

def children(node, order, required=(), repeated=()):
    """Validate containers, ordering and uniqueness before extracting values."""
    require(not node.attrib, f'{node.tag}: attributes are not allowed')
    require(not (node.text or '').strip(), f'{node.tag}: unexpected text')
    result = {}
    previous = -1
    for child in node:
        tag = child.tag
        require(tag in order, f'{node.tag}: unknown field {tag}')
        index = order.index(tag)
        require(index >= previous, f'{node.tag}: {tag} is out of order')
        require(tag not in result or tag in repeated, f'{node.tag}: duplicate {tag}')
        require(not child.attrib and (not (child.tail or '').strip()), f'{tag}: invalid markup')
        result.setdefault(tag, []).append(child)
        previous = index
    for tag in required:
        require(tag in result, f'{node.tag}: missing {tag}')
    return result

def value(fields, tag, default=None):
    if tag not in fields:
        return default
    node = fields[tag][0]
    require(not list(node), f'{tag}: expected a value, not nested fields')
    result = (node.text or '').strip()
    require(bool(result), f'{tag}: empty value')
    return result

def number(text, name, lo, hi, *, integer=False, exclusive_hi=False):
    pattern = '[+-]?\\d+' if integer else '[+-]?\\d+(?:\\.\\d{1,2})?'
    require(re.fullmatch(pattern, text) is not None, f'{name}: invalid number {text!r}')
    result = int(text) if integer else float(text)
    require(lo <= result and (result < hi if exclusive_hi else result <= hi), f'{name}: value {text} outside allowed range')
    return result

def point(text, name, *, integer=True):
    parts = text.split()
    require(len(parts) == 2, f'{name}: expected two coordinates')
    return tuple((number(p, name, 0, 383, integer=integer) for p in parts))

def points(fields, container, tag):
    nodes = children(fields[container][0], [tag], [tag], [tag])[tag]
    return [point(value({tag: [node]}, tag), tag) for node in nodes]

def segment(fields):
    p = points(fields, 'SEGMENT', 'POINT')
    require(len(p) == 2, 'SEGMENT: expected exactly two POINT fields')
    require((p[0][0] == p[1][0]) != (p[0][1] == p[1][1]), 'SEGMENT: must be nonzero and horizontal or vertical')
    require(p[0] < p[1], 'SEGMENT: endpoints must run left to right or top to bottom')
    return tuple(p)

def parse_state_text(text: str) -> State:
    for (lineno, raw) in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if line:
            require(re.fullmatch('</?[A-Z_]+>|<([A-Z_]+)>\\s+([^<>&]*?)\\s+</\\1>', line) is not None, f'Line {lineno}: expected one DSL tag or property per line')
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise DSLError(f'Invalid STATE markup: {exc}') from exc
    require(root.tag == 'STATE', 'Root must be STATE')
    blocks = children(root, ['WALL_HEIGHT', 'ROOM', 'DOOR', 'WINDOW', 'VIEW'], ['ROOM'], ['ROOM', 'DOOR', 'WINDOW'])
    wall_height = number(value(blocks, 'WALL_HEIGHT', str(DEFAULT_WALL_HEIGHT)), 'WALL_HEIGHT', MIN_WALL_HEIGHT, MAX_WALL_HEIGHT)
    (rooms, doors, windows) = ([], [], [])
    for node in blocks['ROOM']:
        f = children(node, ['ID', 'TYPE', 'POLYGON'], ['ID', 'TYPE', 'POLYGON'])
        rooms.append(Room(value(f, 'ID'), value(f, 'TYPE'), points(f, 'POLYGON', 'VERTEX')))
    for node in blocks.get('DOOR', []):
        f = children(node, ['ID', 'KIND', 'CONNECT', 'SEGMENT', 'HEIGHT', 'HINGE', 'SWING_INTO'], ['ID', 'CONNECT', 'SEGMENT'])
        doors.append(Door(value(f, 'ID'), value(f, 'CONNECT').split(), segment(f), value(f, 'KIND', 'SINGLE'), value(f, 'HINGE'), value(f, 'SWING_INTO'), number(value(f, 'HEIGHT', '2.1'), 'DOOR/HEIGHT', 0.01, wall_height)))
    for node in blocks.get('WINDOW', []):
        f = children(node, ['ID', 'ROOM', 'SEGMENT', 'SILL_HEIGHT', 'HEIGHT'], ['ID', 'ROOM', 'SEGMENT'])
        windows.append(Window(value(f, 'ID'), value(f, 'ROOM'), segment(f), number(value(f, 'SILL_HEIGHT', '0.9'), 'WINDOW/SILL_HEIGHT', 0, wall_height), number(value(f, 'HEIGHT', '1.2'), 'WINDOW/HEIGHT', 0.01, wall_height)))
    view = None
    if 'VIEW' in blocks:
        f = children(blocks['VIEW'][0], ['ROOM', 'POSITION', 'YAW', 'HEIGHT', 'PITCH', 'VFOV', 'ASPECT', 'DOOR_STATE'], ['ROOM', 'POSITION', 'YAW'], ['DOOR_STATE'])
        aspect = value(f, 'ASPECT', '26 15').split()
        require(len(aspect) == 2, 'ASPECT: expected width and height')
        ratio = tuple((number(p, 'ASPECT', 1, math.inf, integer=True) for p in aspect))
        states = {}
        for node in f.get('DOOR_STATE', []):
            parts = value({'DOOR_STATE': [node]}, 'DOOR_STATE').split()
            require(len(parts) == 2, 'DOOR_STATE: expected door ID and openness')
            require(parts[0] not in states, f'DOOR_STATE: duplicate {parts[0]}')
            states[parts[0]] = number(parts[1], 'DOOR_STATE', 0, 1)
        view = View(value(f, 'ROOM'), point(value(f, 'POSITION'), 'POSITION', integer=False), number(value(f, 'YAW'), 'YAW', 0, 360, exclusive_hi=True), number(value(f, 'HEIGHT', '1.5'), 'HEIGHT', 0.5, 2.2), number(value(f, 'PITCH', '0'), 'PITCH', -30, 30), number(value(f, 'VFOV', '60'), 'VFOV', 20, 100), ratio, states)
    state = State(rooms, doors, windows, view, wall_height)
    validate_state(state)
    return state

def edges(poly):
    return list(zip(poly, poly[1:] + poly[:1]))

def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

def on_segment(p, seg):
    (a, b) = seg
    return abs(cross(a, b, p)) < EPS and all((min(a[k], b[k]) - EPS <= p[k] <= max(a[k], b[k]) + EPS for k in (0, 1)))

def intersects(first, second):
    (a, b) = first
    (c, d) = second
    return any((on_segment(p, second) for p in first)) or any((on_segment(p, first) for p in second)) or (cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0)

def contains(p, poly):
    if any((on_segment(p, e) for e in edges(poly))):
        return False
    (x, y) = p
    inside = False
    for ((ax, ay), (bx, by)) in edges(poly):
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside

def attached(seg, poly):
    return any((all((on_segment(p, e) for p in seg)) for e in edges(poly)))

def collinear_overlap(a, b):
    if any((abs(cross(*a, p)) > EPS for p in b)):
        return False
    k = 0 if a[0][0] != a[1][0] else 1
    return max(min((p[k] for p in a)), min((p[k] for p in b))) < min(max((p[k] for p in a)), max((p[k] for p in b))) - EPS

def spans(poly):
    """Exact occupied row intervals for integer, orthogonal polygons."""
    for y in range(int(min((p[1] for p in poly))), int(max((p[1] for p in poly)))):
        xs = sorted((a[0] for (a, b) in edges(poly) if (a[1] > y + 0.5) != (b[1] > y + 0.5)))
        for (lo, hi) in zip(xs[::2], xs[1::2]):
            yield (y, lo, hi)

def validate_state(state):
    validate_wall_height(state.wall_height)
    rows = {}
    for (prefix, items) in (('R', state.rooms), ('D', state.doors), ('W', state.windows)):
        require([x.id for x in items] == [f'{prefix}{i}' for i in range(len(items))], f'{prefix} IDs must be unique, consecutive and ordered from {prefix}0')
    for room in state.rooms:
        p = room.polygon
        require(isinstance(room.type, str) and ROOM_TYPE_PATTERN.fullmatch(room.type) is not None, f'{room.id}: TYPE must match [A-Z][A-Z0-9_]*, got {room.type!r}')
        require(len(p) >= 4 and len(set(p)) == len(p), f'{room.id}: need at least four distinct vertices')
        e = edges(p)
        for (i, (a, b)) in enumerate(e):
            require((a[0] == b[0]) != (a[1] == b[1]), f'{room.id}: edges must be nonzero and orthogonal')
            require(abs(cross(p[i - 1], a, b)) > EPS, f'{room.id}: redundant collinear vertex or backtracking')
            for j in range(i + 1, len(e)):
                if j != i + 1 and (not (i == 0 and j == len(e) - 1)):
                    require(not intersects(e[i], e[j]), f'{room.id}: polygon self-intersects')
        require(sum((a[0] * b[1] - b[0] * a[1] for (a, b) in e)) > 0, f'{room.id}: vertices must be clockwise on the page')
        for (y, lo, hi) in spans(p):
            for (old_lo, old_hi, old_id) in rows.get(y, []):
                require(max(lo, old_lo) >= min(hi, old_hi), f'{room.id} overlaps {old_id}')
            rows.setdefault(y, []).append((lo, hi, room.id))
    rooms = {r.id: r for r in state.rooms}
    for door in state.doors:
        require(math.isfinite(door.height) and 0 < door.height <= state.wall_height, f'{door.id}: HEIGHT must be positive and no greater than WALL_HEIGHT')
        refs = door.connect
        require(door.kind in COLORS, f'{door.id}: invalid KIND {door.kind}')
        require(len(refs) == 2 and refs[0] != refs[1], f'{door.id}: CONNECT needs two different references')
        require(all((r in rooms or r == 'OUTSIDE' for r in refs)), f'{door.id}: unknown CONNECT reference')
        require(refs == sorted(refs, key=lambda r: math.inf if r == 'OUTSIDE' else int(r[1:])), f'{door.id}: CONNECT references out of order')
        for rid in refs:
            if rid != 'OUTSIDE':
                require(attached(door.segment, rooms[rid].polygon), f"{door.id}: segment is not on {rid}'s wall")
        if 'OUTSIDE' in refs:
            require(not any((collinear_overlap(door.segment, e) for r in state.rooms if r.id not in refs for e in edges(r.polygon))), f'{door.id}: exterior door is on a shared wall')
        require(door.hinge is None or (door.kind == 'SINGLE' and door.hinge in ('FIRST', 'SECOND')), f'{door.id}: invalid HINGE for {door.kind}')
        require(door.swing_into is None or (door.kind != 'PASSAGE' and door.swing_into in refs), f'{door.id}: invalid SWING_INTO')
    for window in state.windows:
        require(math.isfinite(window.sill_height) and window.sill_height >= 0 and math.isfinite(window.height) and window.height > 0 and window.sill_height + window.height <= state.wall_height + EPS, f'{window.id}: window height interval must fit inside WALL_HEIGHT')
        require(window.room in rooms, f'{window.id}: unknown room {window.room}')
        require(attached(window.segment, rooms[window.room].polygon), f'{window.id}: segment is not on its room wall')
        require(not any((collinear_overlap(window.segment, e) for r in state.rooms if r.id != window.room for e in edges(r.polygon))), f'{window.id}: windows must be on exterior walls')
    openings = state.doors + state.windows
    for (i, a) in enumerate(openings):
        for b in openings[i + 1:]:
            require(not collinear_overlap(a.segment, b.segment), f'Openings {a.id} and {b.id} overlap')
    if state.view:
        v = state.view
        require(v.room in rooms, f'VIEW: unknown room {v.room}')
        require(contains(v.position, rooms[v.room].polygon), 'VIEW: position must be strictly inside its room')
        doors = {d.id: d for d in state.doors}
        for did in v.door_states:
            require(did in doors and doors[did].kind != 'PASSAGE', f'DOOR_STATE: {did} must refer to a door with leaves')
        for drawing in door_drawings(state):
            for (hinge, tip, _) in drawing['leaves']:
                require(point_distance(v.position, (hinge, tip)) > 0.6 + EPS, 'VIEW: position lies inside a door panel')

def point_distance(p, seg):
    (a, b) = seg
    (dx, dy) = (b[0] - a[0], b[1] - a[1])
    t = max(0, min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.dist(p, (a[0] + t * dx, a[1] + t * dy))

def rotate_tip(hinge, tip, angle):
    (c, s) = (math.cos(angle), math.sin(angle))
    (x, y) = (tip[0] - hinge[0], tip[1] - hinge[1])
    return (hinge[0] + c * x - s * y, hinge[1] + s * x + c * y)

def door_drawings(state):
    """Resolve unspecified hinges/sides for a schematic, not motion planning."""
    rooms = {r.id: r for r in state.rooms}
    result = []
    for d in state.doors:
        if d.kind == 'PASSAGE':
            result.append(dict(door=d, leaves=[], assumed=False, openness=None, side=None, hinge=None))
            continue
        hinge = d.hinge or 'FIRST'
        side = d.swing_into or d.connect[0]
        (a, b) = d.segment
        middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        length = math.dist(a, b)
        normal = (-(b[1] - a[1]) / length, (b[0] - a[0]) / length)
        probe = (middle[0] + normal[0] * 0.01, middle[1] + normal[1] * 0.01)
        desired = not any((contains(probe, r.polygon) for r in state.rooms)) if side == 'OUTSIDE' else contains(probe, rooms[side].polygon)
        sign = 1 if desired else -1
        openness = state.view.door_states.get(d.id, 0) if state.view else 0
        specs = [(a, middle, sign), (b, middle, -sign)] if d.kind == 'DOUBLE' else [(a, b, sign)] if hinge == 'FIRST' else [(b, a, -sign)]
        leaves = []
        for (pivot, closed, direction) in specs:
            angle = direction * math.pi / 2
            arc = [rotate_tip(pivot, closed, angle * i / 24) for i in range(25)]
            leaves.append((pivot, rotate_tip(pivot, closed, angle * openness), arc))
        result.append(dict(door=d, leaves=leaves, assumed=d.swing_into is None or (d.kind == 'SINGLE' and d.hinge is None), openness=openness, side=side, hinge=hinge if d.kind == 'SINGLE' else 'BOTH'))
    return result

def merged(intervals):
    result = []
    for (lo, hi) in sorted(intervals):
        if result and lo <= result[-1][1] + EPS:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result

def wall_segments(state):
    """Merge shared walls and cut the actual openings, including windows."""
    (groups, cuts) = ({}, {})
    for room in state.rooms:
        for (a, b) in edges(room.polygon):
            horizontal = a[1] == b[1]
            k = 0 if horizontal else 1
            groups.setdefault((horizontal, a[1 - k]), []).append(tuple(sorted((a[k], b[k]))))
    for item in state.doors + state.windows:
        (a, b) = item.segment
        horizontal = a[1] == b[1]
        k = 0 if horizontal else 1
        cuts.setdefault((horizontal, a[1 - k]), []).append((a[k], b[k]))
    result = []
    for (key, intervals) in groups.items():
        (horizontal, constant) = key
        for (lo, hi) in merged(intervals):
            cursor = lo
            for (a, b) in merged(cuts.get(key, [])):
                if b <= cursor or a >= hi:
                    continue
                if a > cursor:
                    result.append(((cursor, constant), (a, constant)) if horizontal else ((constant, cursor), (constant, a)))
                cursor = max(cursor, b)
            if cursor < hi:
                result.append(((cursor, constant), (hi, constant)) if horizontal else ((constant, cursor), (constant, hi)))
    return result

def label_position(room):
    p = room.polygon
    center = ((min((x for (x, _) in p)) + max((x for (x, _) in p))) / 2, (min((y for (_, y) in p)) + max((y for (_, y) in p))) / 2)
    candidates = [((lo + hi) / 2, y + 0.5) for (y, lo, hi) in spans(p)]
    if contains(center, p):
        candidates.append(center)
    return max(candidates, key=lambda q: min((point_distance(q, e) for e in edges(p))) - 0.01 * math.dist(q, center))

def horizontal_fov(view):
    return 2 * math.atan(math.tan(math.radians(view.vfov) / 2) * view.aspect[0] / view.aspect[1])

def render_svg(state, *, title='Floorplan DSL', fit='bounds', labels=True):
    drawings = door_drawings(state)
    points_all = [p for r in state.rooms for p in r.polygon]
    for d in drawings:
        points_all.extend((p for (_, _, arc) in d['leaves'] for p in arc))
    (xmin, xmax) = (min((p[0] for p in points_all)), max((p[0] for p in points_all)))
    (ymin, ymax) = (min((p[1] for p in points_all)), max((p[1] for p in points_all)))
    cone = None
    if state.view:
        v = state.view
        length = max(8, min(25, max(xmax - xmin, ymax - ymin) * 0.24))
        half = horizontal_fov(v) / 2
        angles = [math.radians(v.yaw) - half + 2 * half * i / 40 for i in range(41)]
        arc = [(v.position[0] + length * math.sin(a), v.position[1] - length * math.cos(a)) for a in angles]
        tip = (v.position[0] + length * 0.72 * math.sin(math.radians(v.yaw)), v.position[1] - length * 0.72 * math.cos(math.radians(v.yaw)))
        cone = (arc, tip)
        points_all.extend(arc)
    if fit == 'canvas':
        (xmin, xmax, ymin, ymax) = (0, 383, 0, 383)
    else:
        (xmin, xmax) = (min((p[0] for p in points_all)), max((p[0] for p in points_all)))
        (ymin, ymax) = (min((p[1] for p in points_all)), max((p[1] for p in points_all)))
        pad = max(5, max(xmax - xmin, ymax - ymin) * 0.09)
        (xmin, xmax, ymin, ymax) = (xmin - pad, xmax + pad, ymin - pad, ymax + pad)
    scale = min(820 / (xmax - xmin), 660 / (ymax - ymin))
    (ox, oy) = (48 + (820 - (xmax - xmin) * scale) / 2, 128 + (660 - (ymax - ymin) * scale) / 2)

    def xy(p):
        return (ox + (p[0] - xmin) * scale, oy + (p[1] - ymin) * scale)

    def coordinates(ps):
        return ' '.join((f'{x:.3f},{y:.3f}' for (x, y) in map(xy, ps)))

    def line(a, b, color='#263a42', width=2.5, extra=''):
        (x1, y1) = xy(a)
        (x2, y2) = xy(b)
        return f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{color}" stroke-width="{width}" {extra}/>'

    def text_at(x, y, text, size=13, color='#344651', extra=''):
        return f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size}" fill="{color}" {extra}>{escape(str(text))}</text>'
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="880" viewBox="0 0 1160 880" role="img" aria-label="{escape(title, quote=True)}">', '<style>text{font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}line,path,polyline{stroke-linecap:round;stroke-linejoin:round}.tag{paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round}</style>', '<defs><clipPath id="map-clip"><rect x="24" y="108" width="865" height="710" rx="16"/></clipPath>', '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#2563eb"/></marker></defs>', '<rect width="1160" height="880" fill="#f5f7f8"/>', text_at(40, 45, title, 25, '#172e38'), text_at(40, 76, f'{len(state.rooms)} rooms   /   {len(state.doors)} doors   /   {len(state.windows)} windows     ·     1 unit = 0.1 m', 14), '<rect x="24" y="108" width="865" height="710" rx="16" fill="white" stroke="#dce4e8"/>', '<g clip-path="url(#map-clip)"><g id="viewport">']
    grid_step = 10 if scale >= 3 else 50
    for x in range(math.ceil(xmin / grid_step) * grid_step, math.floor(xmax / grid_step) * grid_step + 1, grid_step):
        svg.append(line((x, ymin), (x, ymax), '#edf1f4', 1))
        (px, py) = xy((x, ymax))
        svg.append(text_at(px, py - 4, x, 10, '#98a6ae', 'text-anchor="middle"'))
    for y in range(math.ceil(ymin / grid_step) * grid_step, math.floor(ymax / grid_step) * grid_step + 1, grid_step):
        svg.append(line((xmin, y), (xmax, y), '#edf1f4', 1))
        (px, py) = xy((xmin, y))
        svg.append(text_at(px + 3, py - 3, y, 10, '#98a6ae'))
    for room in state.rooms:
        svg.append(f'''<polygon points="{coordinates(room.polygon)}" fill="{ROOM_COLORS.get(room.type, '#ecf0f2')}"/>''')
    if cone:
        v = state.view
        svg.append(f'<g data-layer="view"><polygon points="{coordinates([v.position] + cone[0])}" fill="#60a5fa" fill-opacity=".16" stroke="#60a5fa" stroke-width="1" stroke-dasharray="5 5"/></g>')
    for (a, b) in wall_segments(state):
        svg.append(line(a, b))
    labels_out = []
    for item in drawings:
        d = item['door']
        (a, b) = d.segment
        color = COLORS[d.kind]
        details = f"{d.id} {d.kind}; {' ↔ '.join(d.connect)}"
        if d.kind != 'PASSAGE':
            details += f"; openness={item['openness']:g}; hinge={item['hinge']}; into={item['side']}"
        if item['assumed']:
            details += '; unspecified hinge/side shown with schematic defaults'
        svg.append(f'<g><title>{escape(details)}</title>')
        svg.append(line(a, b, color, 1.4, 'stroke-dasharray="3 4"' if d.kind == 'PASSAGE' else 'opacity=".30"'))
        normal = (0, 3 / scale) if a[1] == b[1] else (3 / scale, 0)
        for p in (a, b):
            svg.append(line((p[0] - normal[0], p[1] - normal[1]), (p[0] + normal[0], p[1] + normal[1]), color, 2.5))
        for (pivot, tip, arc) in item['leaves']:
            svg.append(f'<polyline data-layer="arcs" points="{coordinates(arc)}" fill="none" stroke="{color}" stroke-width="1.2" stroke-dasharray="4 4" opacity=".65"/>')
            svg.append(line(pivot, tip, color, 3.5))
            (x, y) = xy(pivot)
            svg.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3" fill="{color}"/>')
        svg.append('</g>')
        (x, y) = xy(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        if a[0] == b[0]:
            x += 12
            anchor = 'start'
        else:
            y -= 9
            anchor = 'middle'
        labels_out.append(text_at(x, y, d.id + ('*' if item['assumed'] else ''), 12, color, f'class="tag" text-anchor="{anchor}"'))
    for w in state.windows:
        (a, b) = w.segment
        normal = (0, 2 / scale) if a[1] == b[1] else (2 / scale, 0)
        svg.append(f'<g><title>{w.id}: window in {w.room}</title>')
        for sign in (-1, 1):
            svg.append(line(tuple((a[k] + sign * normal[k] for k in (0, 1))), tuple((b[k] + sign * normal[k] for k in (0, 1))), '#0891b2', 2))
        svg.append('</g>')
        (x, y) = xy(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        labels_out.append(text_at(x + 9 if a[0] == b[0] else x, y - 9, w.id, 12, '#087c98', 'class="tag" text-anchor="middle"'))
    if cone:
        svg.append('<g data-layer="view">')
        svg.append(line(state.view.position, cone[1], '#2563eb', 2.5, 'marker-end="url(#arrow)"'))
        (x, y) = xy(state.view.position)
        svg.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="5.5" fill="#2563eb" stroke="white" stroke-width="2"/>')
        svg.append(text_at(x + 10, y - 10, 'VIEW', 11, '#2563eb', 'class="tag"'))
        svg.append('</g>')
    for room in state.rooms:
        (x, y) = xy(label_position(room))
        labels_out.append(text_at(x, y - 4, room.id, 15, '#243d47', 'class="tag" text-anchor="middle" font-weight="600"'))
        labels_out.append(text_at(x, y + 14, room.type.replace('_', ' '), 10, '#526871', 'class="tag" text-anchor="middle"'))
    svg.append(f'''<g data-layer="labels" visibility="{('visible' if labels else 'hidden')}">''' + ''.join(labels_out) + '</g></g></g>')
    svg.append(text_at(922, 145, 'PLAN KEY', 12, '#798c97', 'letter-spacing="1.5"'))
    legend = [('#263a42', 'Wall'), (COLORS['SINGLE'], 'Single door'), (COLORS['DOUBLE'], 'Double door'), (COLORS['PASSAGE'], 'Open passage'), ('#0891b2', 'Window'), ('#2563eb', 'Reference view')]
    for (i, (color, label)) in enumerate(legend):
        y = 177 + 30 * i
        svg.append(f'<line x1="922" y1="{y}" x2="949" y2="{y}" stroke="{color}" stroke-width="3"/>')
        svg.append(text_at(961, y + 4, label, 13))
    if state.view:
        v = state.view
        svg.append(text_at(922, 396, 'VIEW', 12, '#798c97', 'letter-spacing="1.5"'))
        entries = [f'Room     {v.room}', f'Position  {v.position[0]:g}, {v.position[1]:g}', f'Yaw       {v.yaw:g}°', f'Height    {v.height:g} m', f'Pitch      {v.pitch:g}°', f'VFOV      {v.vfov:g}°', f'HFOV      {math.degrees(horizontal_fov(v)):.1f}°', f'Aspect    {v.aspect[0]} : {v.aspect[1]}']
        for (i, text) in enumerate(entries):
            svg.append(text_at(922, 425 + 25 * i, text, 13))
    for (i, note) in enumerate(['u → right / v ↓ down', 'Dashed arcs: 90° swing', '* Assumed hinge or side', 'FOV is a schematic sector.', 'Walls do not clip the sector.', 'No motion/collision planning.']):
        svg.append(text_at(922, 682 + 22 * i, note, 11, '#6b7f89'))
    svg.append(text_at(40, 850, f'floorplan_reference_v1   ·   top-down geometry   ·   Wall height {state.wall_height:.2f} m', 12, '#6b7f89'))
    svg.append('</svg>')
    return '\n'.join(svg)

"""Top-down drawing adapted from dsl_exploration_server/render_topdown.py.

The renderer lives in this package; the source server is not a runtime dependency.
Defaults match --style reference --white-background --no-labels
--no-fov-occlusion --visited-only. Floorplan input is transient,
so preparation does not need to save floorplan.json or extra preview metadata.
"""
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont


DEFAULT_SETTINGS = dict(width=832, height=480, supersample=2, trail=True, labels=False,
                        fov_distance=2.5, fov_occlusion=False, transparent_background=False,
                        white_background=True, style='reference', visited_only=True,
                        margin=10, label_size=13)


ROOM_COLORS = {
    'LIVING_ROOM': '#e5efe8', 'BEDROOM': '#ece6f3', 'KITCHEN': '#fbecd5',
    'BATHROOM': '#dfeef5', 'DINING_ROOM': '#f3e5de', 'DINING_NOOK': '#eaf2ee',
    'OFFICE': '#e5eaf5', 'ENTRY': '#eef0f2',
}



REFERENCE_ROOM_COLORS = {
    'LIVING_ROOM': '#e7efeb', 'LIVING_DINING': '#e7efeb', 'BEDROOM': '#f6ead5',
    'KITCHEN': '#f8ecd7', 'KITCHEN_DINING': '#f8ecd7', 'BATHROOM': '#e8f0f3',
    'DINING_ROOM': '#f5ecdd', 'DINING_NOOK': '#f5ecdd', 'OFFICE': '#edf0f1',
    'ENTRY': '#eaf1f2', 'HALLWAY': '#eaf1f2',
}



TRAJECTORY_COLORS = ((245, 140, 43), (213, 184, 54), (65, 168, 216),
                     (39, 166, 100), (132, 98, 190), (212, 88, 164), (157, 53, 64))



def require(condition, message):
    if not condition:
        raise ValueError(message)



def leaf_segment(leaf, openness):
    """Same X/Z rotation as the semantic-depth renderer's analytic door model."""
    x, z = leaf['hinge']
    dx, dz = leaf['closed_tip'][0] - x, leaf['closed_tip'][1] - z
    angle = math.radians(leaf['signed_angle_degrees'] * openness)
    c, s = math.cos(angle), math.sin(angle)
    return (x, z), (x + c * dx - s * dz, z + s * dx + c * dz)



def camera_direction(frame, image_x=None):
    """Project the optical axis (or a center-row image ray) into the X/Z plane."""
    intrinsics = frame['intrinsics']
    x = 0.0 if image_x is None else (image_x - intrinsics['cx']) / intrinsics['fx']
    matrix = frame['camera_to_world_matrix']
    dx, dz = matrix[0][0] * x + matrix[0][2], matrix[2][0] * x + matrix[2][2]
    length = math.hypot(dx, dz)
    require(length > 1e-8, 'Cannot show a vertical optical axis as a top-down heading')
    return dx / length, dz / length



def point_in_room(point, polygon):
    """Strict interior test: touching a wall alone does not count as a visit."""
    x, z = point
    inside = False
    for (ax, az), (bx, bz) in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (x - ax) * (bz - az) - (z - az) * (bx - ax)
        if abs(cross) < 1e-8 and min(ax, bx) - 1e-8 <= x <= max(ax, bx) + 1e-8 and min(az, bz) - 1e-8 <= z <= max(az, bz) + 1e-8:
            return False
        if (az > z) != (bz > z) and x < ax + (z - az) * (bx - ax) / (bz - az):
            inside = not inside
    return inside



def path_visits_room(points, polygon):
    if any(point_in_room(p, polygon) for p in points):
        return True
    # Also catch rooms traversed between two recorded camera positions.
    for a, b in zip(points, points[1:]):
        dx, dz = b[0] - a[0], b[1] - a[1]
        cuts = [0.0, 1.0]
        for c, d in zip(polygon, polygon[1:] + polygon[:1]):
            ex, ez = d[0] - c[0], d[1] - c[1]
            denominator = dx * ez - dz * ex
            if abs(denominator) < 1e-12:
                continue
            qx, qz = c[0] - a[0], c[1] - a[1]
            t = (qx * ez - qz * ex) / denominator
            u = (qx * dz - qz * dx) / denominator
            if 0 <= t <= 1 and 0 <= u <= 1:
                cuts.append(t)
        cuts = sorted(set(cuts))
        for lo, hi in zip(cuts, cuts[1:]):
            t = (lo + hi) / 2
            if point_in_room((a[0] + t * dx, a[1] + t * dz), polygon):
                return True
    return False



def boundary_overlap(segment, edge):
    """Clip a possibly merged wall to one retained room boundary edge."""
    a, b = segment
    dx, dz = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dz * dz
    if length2 < 1e-16:
        return None
    if any(abs((p[0] - a[0]) * dz - (p[1] - a[1]) * dx) > 1e-7 * math.sqrt(length2) for p in edge):
        return None
    ts = [((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / length2 for p in edge]
    lo, hi = max(0.0, min(ts)), min(1.0, max(ts))
    if hi - lo <= 1e-8:
        return None
    return [(a[0] + t * dx, a[1] + t * dz) for t in (lo, hi)]



def visited_geometry(geometry, floorplan, camera):
    """Filter only the display geometry; source plans and camera data stay intact."""
    points = [(f['camera']['position']['x'], f['camera']['position']['z']) for f in camera['frames']]
    rooms = [r for r in geometry['rooms'] if path_visits_room(points, r['polygon'])]
    require(rooms, 'The camera trajectory does not enter any room')
    kept = {r['id'] for r in rooms}
    removed = {r['id'] for r in geometry['rooms']} - kept
    edges = [(a, b) for r in rooms for a, b in zip(r['polygon'], r['polygon'][1:] + r['polygon'][:1])]
    walls = [part for wall in geometry['nav_walls'] for edge in edges
             if (part := boundary_overlap(wall, edge)) is not None]
    unit = geometry['scale_meters_per_unit']
    # Close openings into removed rooms so no detached door leaves remain.
    for door in floorplan.get('doors', []):
        if removed.intersection(door.get('connect', [])):
            segment = [(p[0] * unit, -p[1] * unit) for p in door['segment']]
            walls.extend(part for edge in edges if (part := boundary_overlap(segment, edge)) is not None)
    def keep_door(door):
        connected = set(door.get('connect', []))
        if connected:
            return bool(connected & kept) and not bool(connected & removed)
        return any(boundary_overlap(door['segment'], edge) for edge in edges)
    display_geometry = dict(geometry, rooms=rooms, nav_walls=walls,
                            doors=[d for d in geometry['doors'] if keep_door(d)])
    display_floorplan = dict(floorplan,
                            doors=[d for d in floorplan.get('doors', []) if keep_door(d)],
                            windows=[w for w in floorplan.get('windows', []) if w['room'] in kept])
    return display_geometry, display_floorplan, sorted(removed)



def trajectory_color(frame_index, frame_count):
    position = max(0.0, min(1.0, frame_index / max(1, frame_count - 1))) * (len(TRAJECTORY_COLORS) - 1)
    index = min(int(position), len(TRAJECTORY_COLORS) - 2)
    fraction = position - index
    return tuple(round(a + (b - a) * fraction) for a, b in zip(TRAJECTORY_COLORS[index], TRAJECTORY_COLORS[index + 1]))



def dashed_segments(start, end, phase, dash, gap):
    """Keep dash phase continuous across frames, turns and stationary poses."""
    length = math.dist(start, end)
    if length < 1e-9:
        return [], phase
    period = dash + gap
    segments = []
    distance = 0.0
    while distance < length - 1e-9:
        offset = (phase + distance) % period
        visible = offset < dash
        step = min(length - distance, (dash if visible else period) - offset)
        if step < 1e-9:
            distance += 1e-8
            continue
        if visible:
            segments.append([tuple(a + (b - a) * t / length for a, b in zip(start, end))
                             for t in (distance, distance + step)])
        distance += step
    return segments, (phase + length) % period



def subtract_openings(wall, openings):
    """Navigation seals exterior doorways; visibility must reopen those gaps."""
    a, b = wall
    dx, dz = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dz * dz
    if length2 < 1e-16:
        return []
    intervals = [(0.0, 1.0)]
    for opening in openings:
        overlap = boundary_overlap(wall, opening)
        if overlap is None:
            continue
        lo, hi = sorted(((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / length2 for p in overlap)
        remaining = []
        for start, end in intervals:
            if hi <= start or lo >= end:
                remaining.append((start, end))
            else:
                if lo > start:
                    remaining.append((start, lo))
                if hi < end:
                    remaining.append((hi, end))
        intervals = remaining
    return [[(a[0] + t * dx, a[1] + t * dz) for t in (lo, hi)] for lo, hi in intervals if hi - lo > 1e-8]



def door_occluders(geometry, frame):
    """Current door panels in X/Z, including their physical thickness."""
    segments = []
    half_thickness = geometry.get('door_thickness', 0.12) / 2
    for door in geometry['doors']:
        for leaf in door['leaves']:
            a, b = leaf_segment(leaf, frame['door_openness'][door['id']])
            length = math.dist(a, b)
            if length < 1e-9:
                continue
            nx, nz = -(b[1] - a[1]) * half_thickness / length, (b[0] - a[0]) * half_thickness / length
            corners = [(a[0] + nx, a[1] + nz), (b[0] + nx, b[1] + nz),
                       (b[0] - nx, b[1] - nz), (a[0] - nx, a[1] - nz)]
            segments.extend(zip(corners, corners[1:] + corners[:1]))
    return segments



def ray_hit_distance(origin, direction, segments, max_distance):
    nearest = max_distance
    dx, dz = direction
    for a, b in segments:
        sx, sz = b[0] - a[0], b[1] - a[1]
        qx, qz = a[0] - origin[0], a[1] - origin[1]
        denominator = dx * sz - dz * sx
        if abs(denominator) < 1e-12:
            if abs(qx * dz - qz * dx) < 1e-9:
                start = qx * dx + qz * dz
                end = (b[0] - origin[0]) * dx + (b[1] - origin[1]) * dz
                if max(start, end) >= 0:
                    nearest = min(nearest, max(0.0, min(start, end)))
            continue
        distance = (qx * sz - qz * sx) / denominator
        fraction = (qx * dz - qz * dx) / denominator
        if 0 <= distance < nearest and -1e-9 <= fraction <= 1 + 1e-9:
            nearest = distance
    return nearest



def visibility_boundary(frame, distance, segments):
    """Range-limited visibility polygon with rays on both sides of each corner."""
    position = frame['camera']['position']
    origin = (position['x'], position['z'])
    # Only nearby surfaces can intersect a ray within the specified range.
    nearby = []
    for a, b in segments:
        dx, dz = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dz * dz
        if length2 < 1e-16:
            continue
        t = max(0.0, min(1.0, ((origin[0] - a[0]) * dx + (origin[1] - a[1]) * dz) / length2))
        if math.hypot(a[0] + t * dx - origin[0], a[1] + t * dz - origin[1]) <= distance + 1e-8:
            nearby.append((a, b))
    heading = camera_direction(frame)
    angle = math.atan2(heading[1], heading[0])
    def relative(direction):
        return math.atan2(heading[0] * direction[1] - heading[1] * direction[0],
                          heading[0] * direction[0] + heading[1] * direction[1])
    low, high = sorted(relative(camera_direction(frame, x)) for x in (-0.5, frame['intrinsics']['width'] - 0.5))
    angles = {low + (high - low) * i / 96 for i in range(97)}
    for segment in nearby:
        for x, z in segment:
            corner = relative((x - origin[0], z - origin[1]))
            for epsilon in (-1e-7, 0.0, 1e-7):
                candidate = corner + epsilon
                if low < candidate < high:
                    angles.add(candidate)
    boundary = []
    for offset in sorted(angles):
        direction = (math.cos(angle + offset), math.sin(angle + offset))
        reach = ray_hit_distance(origin, direction, nearby, distance)
        boundary.append((origin[0] + direction[0] * reach, origin[1] + direction[1] * reach))
    return boundary



class TopdownRenderer:
    def __init__(self, geometry, camera, *, floorplan, settings=None):
        settings = dict(DEFAULT_SETTINGS, **(settings or {}))
        self.hidden_room_ids = []
        if settings.get('visited_only', True):
            geometry, floorplan, self.hidden_room_ids = visited_geometry(geometry, floorplan, camera)
        self.geometry, self.camera, self.settings = geometry, camera, settings
        self.reference_style = settings.get('style', 'clean') == 'reference'
        self.transparent = settings.get('transparent_background', False)
        unit = geometry['scale_meters_per_unit']
        openings = [[(p[0] * unit, -p[1] * unit) for p in door['segment']] for door in floorplan.get('doors', [])]
        walls = [segment for wall in geometry['nav_walls'] for segment in subtract_openings(wall, openings)]
        # Shared room edges can occur twice after clipping. Keep one copy.
        self.occlusion_walls = list({tuple(sorted(tuple(round(v, 8) for v in p) for p in segment)): segment for segment in walls}.values())
        self.width, self.height = settings['width'], settings['height']
        self.ss = settings['supersample']
        self.size = (self.width * self.ss, self.height * self.ss)
        vertices = [point for room in geometry['rooms'] for point in room['polygon']]
        xs, zs = zip(*vertices)
        # A fixed transform for every frame: north/+Z up, equal metric scale on both axes.
        self.center = ((min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2)
        margin = settings.get('margin', 10)
        require(0 < 2 * margin < min(self.width, self.height), 'Margin must leave a positive drawing area')
        self.scale = min((self.width - 2 * margin) / (max(xs) - min(xs)),
                         (self.height - 2 * margin) / (max(zs) - min(zs)))
        self.center_pixel = (self.width / 2, self.height / 2)
        background = '#ffffff' if settings.get('white_background', False) or not self.reference_style else '#fbfafc'
        self.base = (Image.new('RGBA', self.size, (0, 0, 0, 0)) if self.transparent else
                     Image.new('RGB', self.size, background))
        draw = ImageDraw.Draw(self.base)
        room_colors = REFERENCE_ROOM_COLORS if self.reference_style else ROOM_COLORS
        for room in geometry['rooms']:
            draw.polygon([self.xy(p) for p in room['polygon']],
                         fill=room_colors.get(room['type'], '#edf1ef' if self.reference_style else '#ecf0f2'))
        for wall in geometry['nav_walls']:
            points = [self.xy(p) for p in wall]
            width = 4 * self.ss if self.reference_style else 2 * self.ss
            draw.line(points, fill='#293e47' if self.reference_style else '#2b414c', width=width)
            if self.reference_style:
                for x, y in points:
                    r = width / 2
                    draw.ellipse((x-r, y-r, x+r, y+r), fill='#293e47')
        unit = geometry['scale_meters_per_unit']
        for window in floorplan.get('windows', []):
            a, b = [(p[0] * unit, -p[1] * unit) for p in window['segment']]
            draw.line([self.xy(a), self.xy(b)], fill='#39a8c5', width=(4 if self.reference_style else 3) * self.ss)
            draw.line([self.xy(a), self.xy(b)], fill='#e8f8ff', width=self.ss)
        physical = {d['id'] for d in geometry['doors']}
        for door in floorplan.get('doors', []):
            points = [(p[0] * unit, -p[1] * unit) for p in door['segment']]
            color = '#238b80' if door['id'] not in physical else '#c16d45'
            draw.line([self.xy(p) for p in points], fill=color, width=self.ss)
        if settings['labels']:
            for room in geometry['rooms']:
                self.draw_room_label(draw, room)
        # Incrementally accumulated history avoids redrawing the entire path each frame.
        self.history = Image.new('RGBA', self.size, (0, 0, 0, 0))
        self.previous = None
        self.dash_phase = 0.0

    def draw_room_label(self, draw, room):
        polygon = [self.xy(p) for p in room['polygon']]
        center = self.xy(room_label_position(room['polygon']))
        xs, ys = zip(*polygon)
        candidates = [center] + sorted(
            [(min(xs) + (max(xs) - min(xs)) * i / 20,
              min(ys) + (max(ys) - min(ys)) * j / 20)
             for i in range(1, 20) for j in range(1, 20)],
            key=lambda p: math.dist(p, center))
        label = room['type'].replace('_', ' ')
        for size in range(self.settings.get('label_size', 13), 6, -1):
            font = ImageFont.load_default(size=size * self.ss)
            for text in dict.fromkeys([label, label.replace(' ', '\n')]):
                bounds = draw.multiline_textbbox((0, 0), text, font=font, anchor='mm', align='center', spacing=2 * self.ss)
                for x, y in candidates:
                    left, top, right, bottom = bounds
                    pad = 3 * self.ss
                    if all(point_in_room((x + u, y + v), polygon)
                           for u in (left - pad, (left + right) / 2, right + pad)
                           for v in (top - pad, (top + bottom) / 2, bottom + pad)):
                        draw.multiline_text((x, y), text, font=font, anchor='mm', align='center',
                                            spacing=2 * self.ss, fill='#344955')
                        return
        raise ValueError(f"Room {room['id']} is too small for a legible type label")

    def xy(self, point):
        x = self.center_pixel[0] + (point[0] - self.center[0]) * self.scale
        y = self.center_pixel[1] - (point[1] - self.center[1]) * self.scale
        return x * self.ss, y * self.ss

    def frame(self, frame):
        position = frame['camera']['position']
        point = (position['x'], position['z'])
        color = trajectory_color(frame['frame_index'], self.camera['frame_count']) if self.reference_style else (35, 103, 237)
        image = self.base.copy().convert('RGBA')
        if self.settings['trail']:
            if self.previous is not None:
                history_draw = ImageDraw.Draw(self.history)
                if self.reference_style:
                    segments, self.dash_phase = dashed_segments(self.xy(self.previous), self.xy(point), self.dash_phase,
                                                                8 * self.ss, 5 * self.ss)
                    for segment in segments:
                        history_draw.line(segment, fill=(*color, 235), width=round(2.2 * self.ss))
                else:
                    history_draw.line([self.xy(self.previous), self.xy(point)], fill=(48, 121, 199, 150), width=2 * self.ss)
            if not self.reference_style:
                image = Image.alpha_composite(image, self.history)
        self.previous = point
        overlay = Image.new('RGBA', self.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        distance = self.settings['fov_distance']
        if distance > 0:
            if self.settings.get('fov_occlusion', True):
                boundary = visibility_boundary(frame, distance, self.occlusion_walls + door_occluders(self.geometry, frame))
            else:
                rays = [camera_direction(frame, -0.5 + self.width * i / 24) for i in range(25)]
                boundary = [(point[0] + dx * distance, point[1] + dz * distance) for dx, dz in rays]
            fan = [self.xy(point)] + [self.xy(p) for p in boundary]
            draw.polygon(fan, fill=(67, 145, 225, 26) if self.reference_style else (67, 135, 247, 36))
            draw.line(fan + [fan[0]], fill=(67, 145, 225, 115) if self.reference_style else (67, 135, 247, 135), width=self.ss)
        image = Image.alpha_composite(image, overlay)
        if self.reference_style and self.settings['trail']:
            image = Image.alpha_composite(image, self.history)
        if not self.transparent:
            image = image.convert('RGB')
        draw = ImageDraw.Draw(image)
        for door in self.geometry['doors']:
            for leaf in door['leaves']:
                a, b = leaf_segment(leaf, frame['door_openness'][door['id']])
                draw.line([self.xy(a), self.xy(b)], fill='#c35b36', width=3 * self.ss)
                x, y = self.xy(a)
                r = 1.7 * self.ss
                draw.ellipse((x-r, y-r, x+r, y+r), fill='#ae4828')
        dx, dz = camera_direction(frame)
        arrow_length = min(0.85, (32 if self.reference_style else 26) / self.scale)
        tip = (point[0] + dx * arrow_length, point[1] + dz * arrow_length)
        if self.reference_style:
            draw.line([self.xy(point), self.xy(tip)], fill='white', width=5 * self.ss)
        draw.line([self.xy(point), self.xy(tip)], fill=color, width=round((2.8 if self.reference_style else 2) * self.ss))
        tip_x, tip_y = self.xy(tip)
        origin_x, origin_y = self.xy(point)
        angle = math.atan2(tip_y - origin_y, tip_x - origin_x)
        arrow_size = (13 if self.reference_style else 7) * self.ss
        arrow = [(tip_x, tip_y)] + [(tip_x - arrow_size * math.cos(angle + offset), tip_y - arrow_size * math.sin(angle + offset)) for offset in (-0.45, 0.45)]
        draw.polygon(arrow, fill=color)
        if self.reference_style:
            draw.line(arrow + [arrow[0]], fill='white', width=self.ss, joint='curve')
        r = (5.5 if self.reference_style else 3.5) * self.ss
        draw.ellipse((origin_x-r, origin_y-r, origin_x+r, origin_y+r), fill=color if self.reference_style else '#2674ff',
                     outline='white', width=round((1.5 if self.reference_style else 1) * self.ss))
        return image.resize((self.width, self.height), Image.Resampling.LANCZOS) if self.ss != 1 else image

    def transform_metadata(self):
        cx, cz = self.center
        px, py = self.center_pixel
        s = self.scale
        return dict(world_xz_to_pixel_matrix=[[s, 0, px - s * cx], [0, -s, py + s * cz], [0, 0, 1]],
                    pixels_per_meter=s, orientation='+X right, +Z up',
                    dsl_to_world='x = u * scale_meters_per_unit; z = -v * scale_meters_per_unit',
                    scale_meters_per_unit=self.geometry['scale_meters_per_unit'])



def room_label_position(polygon):
    def inside(x, z):
        result = False
        for (ax, az), (bx, bz) in zip(polygon, polygon[1:] + polygon[:1]):
            if (az > z) != (bz > z) and x < ax + (z - az) * (bx - ax) / (bz - az):
                result = not result
        return result
    xs, zs = zip(*polygon)
    center = (sum(xs) / len(xs), sum(zs) / len(zs))
    if inside(*center):
        return center
    candidates = [(min(xs) + (max(xs)-min(xs)) * i / 20, min(zs) + (max(zs)-min(zs)) * j / 20)
                  for i in range(1, 20) for j in range(1, 20)]
    return min((p for p in candidates if inside(*p)), key=lambda p: math.dist(p, center), default=center)



def encode_video(scene, camera, output, *, floorplan):
    """Frame i uses camera.frames[i], including the corresponding door angles."""
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is not available on PATH')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f'.{output.stem}.{os.getpid()}.tmp.mp4')
    renderer = TopdownRenderer(scene, camera, floorplan=floorplan)
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-f', 'rawvideo',
               '-pixel_format', 'rgb24', '-video_size', '832x480', '-framerate', str(camera['fps']),
               '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'fast', '-threads', '2', '-crf', '18',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
    try:
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                for frame in camera['frames']:
                    process.stdin.write(renderer.frame(frame).tobytes())
                process.stdin.close()
                if process.wait():
                    errors.seek(0)
                    raise RuntimeError(f'Topdown video encoding failed: {errors.read().decode(errors="replace")}')
            except BaseException:
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise
            finally:
                process.stdin.close()
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

"""软件渲染预览。不依赖 OpenGL，便于在桌面和批处理里出图。"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .models import Segment


def _segment_color(seg: Segment, selected: bool) -> tuple[int, int, int]:
    if selected:
        return (220, 30, 30)
    if seg.status == "review":
        return (196, 145, 40)
    return {
        "pipe": (30, 90, 200),
        "large_vertical_cylinder": (200, 60, 40),
        "large_cylinder": (190, 100, 40),
        "shell_fragment": (150, 100, 60),
        "beam_or_column": (90, 90, 95),
        "elbow": (20, 140, 80),
    }.get(seg.class_name, (20, 20, 20))


def render_view(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    segments: list[Segment],
    width: int = 1100,
    height: int = 820,
    mode: str = "top",
    azimuth_deg: float = 40.0,
    elevation_deg: float = 28.0,
    distance_scale: float = 1.0,
    pan: tuple[float, float] = (0.0, 0.0),
    selected_id: str | None = None,
    show_points: bool = True,
    show_models: bool = True,
    failures=None,
) -> Image.Image:
    image = Image.new("RGB", (width, height), (246, 247, 249))
    if xyz is None or len(xyz) == 0 and not segments:
        return image
    if len(xyz) == 0:
        center = np.mean([s.axis_point for s in segments], axis=0) if segments else np.zeros(3)
        span = np.ones(3)
    else:
        center = xyz.mean(axis=0)
        span = np.maximum(xyz.max(axis=0) - xyz.min(axis=0), 0.5)
    if mode == "top":
        return _render_top(
            image, xyz, rgb, segments, center, span, pan, selected_id, show_points, show_models, distance_scale, failures or []
        )
    return _render_oblique(
        image, xyz, rgb, segments, center, span, azimuth_deg, elevation_deg, distance_scale, pan, selected_id, show_points, show_models
    )


def _paint_points(draw_px, draw_py, draw_rgb, image: Image.Image) -> None:
    arr = np.array(image)
    h, w = arr.shape[:2]
    ui = np.rint(draw_px).astype(np.int32)
    vi = np.rint(draw_py).astype(np.int32)
    ok = (ui >= 1) & (ui < w - 1) & (vi >= 1) & (vi < h - 1)
    ui, vi = ui[ok], vi[ok]
    col = draw_rgb[ok]
    arr[vi, ui] = col
    arr[vi, np.clip(ui + 1, 0, w - 1)] = col
    arr[np.clip(vi + 1, 0, h - 1), ui] = col
    image.paste(Image.fromarray(arr))


def _render_top(image, xyz, rgb, segments, center, span, pan, selected_id, show_points, show_models, distance_scale, failures):
    width, height = image.size
    if len(xyz):
        minxy = xyz[:, :2].min(axis=0)
        maxxy = xyz[:, :2].max(axis=0)
    else:
        minxy = center[:2] - span[:2]
        maxxy = center[:2] + span[:2]
    pad = 0.08 * np.maximum(maxxy - minxy, 0.5)
    minxy = minxy - pad
    maxxy = maxxy + pad
    size = np.maximum(maxxy - minxy, 1e-3)
    scale = 0.92 * min(width / size[0], height / size[1]) / max(float(distance_scale), 0.2) 
    # pan 以像素计
    origin = np.array(
        [
            (width - size[0] * scale) * 0.5 + pan[0],
            (height - size[1] * scale) * 0.5 + pan[1],
        ]
    )
    if show_points and len(xyz):
        u = (xyz[:, 0] - minxy[0]) * scale + origin[0]
        v = height - ((xyz[:, 1] - minxy[1]) * scale + origin[1])
        cols = _point_colors(xyz, rgb)
        _paint_points(u, v, cols, image)
    draw = ImageDraw.Draw(image)
    if show_models:
        for seg in segments:
            _draw_seg_top(draw, seg, minxy, scale, origin, height, seg.segment_id == selected_id)
    for fail in failures or []:
        if fail.axis_point is None:
            continue
        u = (float(fail.axis_point[0]) - minxy[0]) * scale + origin[0]
        v = height - ((float(fail.axis_point[1]) - minxy[1]) * scale + origin[1])
        r = 5
        draw.line((u - r, v - r, u + r, v + r), fill=(20, 80, 180), width=2)
        draw.line((u - r, v + r, u + r, v - r), fill=(20, 80, 180), width=2)
    _scale_bar(draw, scale, width, height)
    return image


def _camera(center, span, azimuth_deg, elevation_deg, distance_scale):
    az = np.radians(azimuth_deg)
    el = np.radians(np.clip(elevation_deg, -80, 80))
    radius = float(np.linalg.norm(span)) * 0.9 * distance_scale + 0.5
    eye_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    cam = center + eye_dir * radius
    forward = center - cam
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([0.0, 1.0, 0.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    return cam, forward, right, up, radius


def _render_oblique(image, xyz, rgb, segments, center, span, az, el, dist_scale, pan, selected_id, show_points, show_models):
    width, height = image.size
    cam, forward, right, up, radius = _camera(center, span, az, el, dist_scale)
    focal = 0.85 * min(width, height) * (radius / max(radius, 1e-3))
    focal = 0.9 * min(width, height)

    def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - cam
        z = rel @ forward
        x = rel @ right
        y = rel @ up
        z_safe = np.maximum(z, 1e-3)
        u = width * 0.5 + x / z_safe * focal + pan[0]
        v = height * 0.5 - y / z_safe * focal + pan[1]
        return u, v, z

    if show_points and len(xyz):
        u, v, z = project(xyz)
        order = np.argsort(-z)
        cols = _point_colors(xyz, rgb)[order]
        _paint_points(u[order], v[order], cols, image)
    draw = ImageDraw.Draw(image)
    if show_models:
        for seg in segments:
            _draw_seg_3d(draw, seg, project, seg.segment_id == selected_id)
    _scale_bar(draw, focal / max(radius, 1e-3), width, height)
    return image


def _point_colors(xyz: np.ndarray, rgb: np.ndarray | None) -> np.ndarray:
    if rgb is not None and len(rgb) == len(xyz) and float(rgb.std()) > 4:
        return rgb.astype(np.uint8)
    z = xyz[:, 2]
    t = (z - z.min()) / max(float(z.max() - z.min()), 1e-6)
    # 灰蓝到深色，避免把高度误看成分类
    c = np.stack(
        [
            40 + t * 140,
            70 + t * 120,
            90 + t * 80,
        ],
        axis=1,
    )
    return np.clip(c, 0, 255).astype(np.uint8)


def _draw_seg_top(draw, seg: Segment, minxy, scale, origin, height, selected: bool) -> None:
    color = _segment_color(seg, selected)
    width = 3 if selected else 2
    if seg.mesh_mode == "torus" and seg.arc_center is not None and seg.arc_angle_rad:
        pts = _arc_points(seg, 16)
    else:
        pts = np.stack([seg.point_at(seg.s_min), seg.point_at(seg.s_max)])
    u = (pts[:, 0] - minxy[0]) * scale + origin[0]
    v = height - ((pts[:, 1] - minxy[1]) * scale + origin[1])
    seq = [(float(a), float(b)) for a, b in zip(u, v)]
    if len(seq) >= 2:
        draw.line(seq, fill=color, width=width)
    vertical = abs(float(seg.direction[2])) > 0.9 and seg.shell_radius_m > 0
    if vertical:
        c = seg.point_at(0.5 * seg.length_m)
        cu = (c[0] - minxy[0]) * scale + origin[0]
        cv = height - ((c[1] - minxy[1]) * scale + origin[1])
        rad = seg.shell_radius_m * scale
        draw.ellipse((cu - rad, cv - rad, cu + rad, cv + rad), outline=color, width=width)


def _draw_seg_3d(draw, seg, project, selected: bool) -> None:
    color = _segment_color(seg, selected)
    width = 3 if selected else 2
    pts = _arc_points(seg, 18) if seg.mesh_mode == "torus" and seg.arc_center is not None else np.stack(
        [seg.point_at(seg.s_min), seg.point_at(seg.s_max)]
    )
    u, v, z = project(pts)
    if np.any(z <= 0.05):
        return
    seq = [(float(a), float(b)) for a, b in zip(u, v)]
    if len(seq) >= 2:
        draw.line(seq, fill=color, width=width)
    if seg.shell_radius_m > 0 and seg.mesh_mode != "box":
        # 两端画一圈，帮助辨认管径
        for s in (seg.s_min, seg.s_max):
            ring = _ring(seg, s, 16)
            if seg.mesh_mode == "torus":
                break
            ru, rv, rz = project(ring)
            if np.any(rz <= 0.05):
                continue
            poly = [(float(a), float(b)) for a, b in zip(ru, rv)]
            draw.line(poly + [poly[0]], fill=color, width=width)


def _ring(seg: Segment, s: float, n: int) -> np.ndarray:
    from .geom import basis_from_direction

    u, v, w = basis_from_direction(seg.direction)
    center = seg.point_at(s)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return center + seg.shell_radius_m * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)


def _arc_points(seg: Segment, n: int) -> np.ndarray:
    theta = float(seg.arc_angle_rad or 0.0)
    normal = seg.arc_normal / np.linalg.norm(seg.arc_normal)
    start = seg.arc_start / np.linalg.norm(seg.arc_start)
    bitangent = np.cross(normal, start)
    ts = np.linspace(0.0, theta, n)
    pts = []
    for t in ts:
        radial = np.cos(t) * start + np.sin(t) * bitangent
        radial = radial / max(np.linalg.norm(radial), 1e-9)
        pts.append(seg.arc_center + radial * float(seg.bend_radius_m))
    return np.asarray(pts)


def _scale_bar(draw: ImageDraw.ImageDraw, pixels_per_meter: float, width: int, height: int) -> None:
    if pixels_per_meter <= 1:
        return
    meters = 1.0
    if pixels_per_meter > width * 0.4:
        meters = 0.5
    if pixels_per_meter < 40:
        meters = 5.0
    length = meters * pixels_per_meter
    x0, y0 = 24, height - 28
    draw.line((x0, y0, x0 + length, y0), fill=(20, 20, 20), width=3)
    draw.text((x0, y0 - 16), f"{meters:g} m", fill=(20, 20, 20))

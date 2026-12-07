"""合成点，只用于退化测试。不是现场测量。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeextract.geom import basis_from_direction


def cylinder_points(axis_point, direction, radius, length, spacing=0.015, noise=0.0, arc=(0.0, 2.0 * np.pi), rng=None):
    rng = rng or np.random.default_rng(0)
    u, v, w = basis_from_direction(np.asarray(direction, dtype=np.float64))
    span = float(arc[1] - arc[0])
    n_along = max(2, int(round(length / spacing)) + 1)
    n_ang = max(8, int(round(max(radius * span, spacing) / spacing)))
    ss = np.linspace(0.0, length, n_along)
    an = np.linspace(arc[0], arc[1], n_ang, endpoint=False)
    centers = np.asarray(axis_point, dtype=np.float64) + ss[:, None] * w
    ring = radius * (np.cos(an)[:, None] * u + np.sin(an)[:, None] * v)
    pts = (centers[:, None, :] + ring[None, :, :]).reshape(-1, 3)
    if noise:
        pts = pts + rng.normal(0.0, noise, pts.shape)
    return pts


def box_beam_points(origin, direction, length, width, thickness, spacing=0.018, rng=None):
    rng = rng or np.random.default_rng(1)
    u, v, w = basis_from_direction(np.asarray(direction, dtype=np.float64))
    origin = np.asarray(origin, dtype=np.float64)
    n_l = max(2, int(round(length / spacing)) + 1)
    n_w = max(2, int(round(width / spacing)) + 1)
    n_t = max(2, int(round(thickness / spacing)) + 1)
    ss = np.linspace(0.0, length, n_l)
    ws = np.linspace(-width / 2, width / 2, n_w)
    ts = np.linspace(-thickness / 2, thickness / 2, n_t)
    faces = []
    for s in ss:
        c = origin + w * s
        for t in (-thickness / 2, thickness / 2):
            faces.append(c + ws[:, None] * u + t * v)
        for x in (-width / 2, width / 2):
            faces.append(c + x * u + ts[:, None] * v)
    pts = np.concatenate(faces, axis=0)
    return pts


def torus_elbow_points(center, normal, start, bend_radius, shell_radius, angle, spacing=0.012, rng=None):
    rng = rng or np.random.default_rng(2)
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    start = np.asarray(start, dtype=np.float64)
    start = start / np.linalg.norm(start)
    bitangent = np.cross(normal, start)
    n_t = max(8, int(round(bend_radius * angle / spacing)))
    n_a = max(8, int(round(2 * np.pi * shell_radius / spacing)))
    ts = np.linspace(0.0, angle, n_t)
    an = np.linspace(0.0, 2 * np.pi, n_a, endpoint=False)
    pts = []
    for t in ts:
        radial = np.cos(t) * start + np.sin(t) * bitangent
        radial = radial / np.linalg.norm(radial)
        c = np.asarray(center, dtype=np.float64) + radial * bend_radius
        tangent = np.cross(normal, radial)
        tangent = tangent / np.linalg.norm(tangent)
        side = np.cross(tangent, radial)
        ring = c + shell_radius * (np.cos(an)[:, None] * radial + np.sin(an)[:, None] * side)
        pts.append(ring)
    return np.concatenate(pts, axis=0)


def write_las(path: Path, xyz: np.ndarray, offset, scale=0.0001, rgb=None, wkt: str | None = None) -> None:
    import laspy

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.array([scale, scale, scale])
    header.offsets = np.asarray(offset, dtype=np.float64)
    las = laspy.LasData(header)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    n = len(xyz)
    if rgb is None:
        rgb = np.column_stack(
            (
                np.full(n, 80, dtype=np.uint16),
                np.full(n, 90, dtype=np.uint16),
                np.full(n, 100, dtype=np.uint16),
            )
        )
    las.red = rgb[:, 0].astype(np.uint16)
    las.green = rgb[:, 1].astype(np.uint16)
    las.blue = rgb[:, 2].astype(np.uint16)
    if wkt:
        vlr = laspy.VLR(
            user_id="LASF_Projection",
            record_id=2112,
            description="OGC WKT",
            record_data=(wkt + "\x00").encode("utf-8"),
        )
        las.header.vlrs.append(vlr)
    las.write(str(path))

"""点选或框选引导的逐管追踪。轨迹只提供仪器位置，不当成管道中心线。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .geom import angular_coverage, basis_from_direction, fit_circle_algebraic, unit
from .models import Link, Segment
from .posl import Trajectory


@dataclass
class TraceParams:
    neighborhood_m: float = 0.34
    slab_m: float = 0.16
    step_m: float = 0.12
    max_gap_m: float = 0.42
    min_radius_m: float = 0.02
    max_radius_m: float = 1.35
    facing_min: float = 0.05
    facing_fraction: float = 0.30
    inner_ratio_max: float = 0.38
    min_section_points: int = 16
    max_length_m: float = 8.0
    elbow_skew_m: float = 0.06


@dataclass
class TraceResult:
    ok: bool
    message: str
    segments: list[Segment] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    gaps_m: list[float] = field(default_factory=list)


def load_las_with_time(path: str, apply_station_origin: bool = True) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """世界坐标、gps_time、RGB。没有 gps_time 时第二项为 None。

    世界坐标会加上该文件/测站的局部原点。不要把不同测站的局部坐标直接拼在一起。
    """
    import laspy

    from .io_las import effective_point_count, resolve_station_origin, to_world, _apply_header_count, rgb_to_uint8

    xyz_parts: list[np.ndarray] = []
    time_parts: list[np.ndarray] = []
    rgb_parts: list[np.ndarray] = []
    origin = resolve_station_origin(path)["origin"] if apply_station_origin else (0.0, 0.0, 0.0)
    with laspy.open(path, mode="r") as handle:
        _apply_header_count(handle.header, effective_point_count(path, handle.header))
        names = set(handle.header.point_format.dimension_names)
        has_time = "gps_time" in names
        has_rgb = "red" in names
        for points in handle.chunk_iterator(400_000):
            xyz = np.column_stack(
                (
                    np.asarray(points.x, dtype=np.float64),
                    np.asarray(points.y, dtype=np.float64),
                    np.asarray(points.z, dtype=np.float64),
                )
            )
            if apply_station_origin and origin != (0.0, 0.0, 0.0):
                xyz = to_world(xyz, origin)
            finite = np.isfinite(xyz).all(axis=1)
            xyz_parts.append(xyz[finite])
            if has_time:
                time_parts.append(np.asarray(points.gps_time, dtype=np.float64)[finite])
            if has_rgb:
                rgb, _mode = rgb_to_uint8(points.red, points.green, points.blue)
                rgb_parts.append(rgb[finite])
    xyz_all = np.concatenate(xyz_parts) if xyz_parts else np.zeros((0, 3))
    times = np.concatenate(time_parts) if time_parts else None
    rgb_all = np.concatenate(rgb_parts) if rgb_parts else None
    return xyz_all, times, rgb_all


def load_las_many(paths: list[str]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, list[dict]]:
    """把多个测站的 LAS 读到同一世界坐标系。每个文件单独加自己的原点。"""
    xyz_parts, time_parts, rgb_parts, metas = [], [], [], []
    have_time = True
    have_rgb = True
    for raw in paths:
        xyz, times, rgb = load_las_with_time(raw, apply_station_origin=True)
        from .io_las import resolve_station_origin

        origin_info = resolve_station_origin(raw)
        metas.append({"path": str(raw), **origin_info, "point_count": int(len(xyz))})
        xyz_parts.append(xyz)
        if times is None:
            have_time = False
        else:
            time_parts.append(times)
        if rgb is None:
            have_rgb = False
        else:
            rgb_parts.append(rgb)
    xyz_all = np.concatenate(xyz_parts) if xyz_parts else np.zeros((0, 3))
    times = np.concatenate(time_parts) if have_time and time_parts else None
    rgb_all = np.concatenate(rgb_parts) if have_rgb and rgb_parts else None
    return xyz_all, times, rgb_all, metas


def _query(tree: cKDTree, xyz: np.ndarray, scanner: np.ndarray | None, center: np.ndarray, radius: float):
    idx = tree.query_ball_point(np.asarray(center, dtype=np.float64), float(radius))
    if not idx:
        return np.zeros((0, 3)), None
    picked = np.asarray(idx, dtype=np.int64)
    scan = None if scanner is None else scanner[picked]
    return xyz[picked], scan


def _axis_from_neighborhood(points: np.ndarray, direction: np.ndarray | None) -> np.ndarray | None:
    if direction is not None:
        return unit(np.asarray(direction, dtype=np.float64))
    if len(points) < 16:
        return None
    centered = points - points.mean(axis=0)
    _eval, evec = np.linalg.eigh(centered.T @ centered)
    ratio = float(_eval[2]) / max(float(_eval[1]), 1e-9)
    if ratio < 2.3:
        return None
    return unit(evec[:, 2])


def _measure_section(
    points: np.ndarray,
    axis_point: np.ndarray,
    direction: np.ndarray,
    s_center: float,
    params: TraceParams,
    scanner: np.ndarray | None,
    gate_m: float,
) -> tuple[float, np.ndarray, int] | None:
    """只看轴附近 gate_m 内的点。圆内过满或壳面背向扫描仪时拒绝。"""
    w = unit(direction)
    if w is None or len(points) < params.min_section_points:
        return None
    u, v, w = basis_from_direction(w)
    rel = points - axis_point
    axial = rel @ w
    xy = np.column_stack((rel @ u, rel @ v))
    slab = (np.abs(axial - s_center) <= params.slab_m * 0.5) & (np.linalg.norm(xy, axis=1) <= gate_m)
    if int(slab.sum()) < params.min_section_points:
        return None
    xy_s = xy[slab]
    fit = fit_circle_algebraic(xy_s)
    if fit is None:
        return None
    cx, cy, radius = fit
    if not (params.min_radius_m <= radius <= params.max_radius_m):
        return None
    dist = np.linalg.norm(xy_s - np.array([cx, cy]), axis=1)
    tol = max(0.01, 0.08 * radius)
    shell = np.abs(dist - radius) < tol
    inner = dist < radius * 0.58
    if int(shell.sum()) < max(10, params.min_section_points // 2):
        return None
    if int(inner.sum()) > params.inner_ratio_max * max(int(shell.sum()), 1):
        return None
    ang = angular_coverage(xy_s[shell] - np.array([cx, cy]), 24)
    if float(ang["coverage"]) < 0.22:
        return None
    if scanner is not None:
        scan = scanner[slab][shell]
        pts = points[slab][shell]
        radial = pts - (axis_point + u * cx + v * cy)
        radial = radial - (radial @ w)[:, None] * w
        rn = np.linalg.norm(radial, axis=1)
        view = scan - pts
        view = view - (view @ w)[:, None] * w
        vn = np.linalg.norm(view, axis=1)
        usable = (rn > 1e-4) & (vn > 0.05) & np.isfinite(scan).all(axis=1)
        if int(usable.sum()) >= 8:
            dots = np.sum((radial[usable] / rn[usable, None]) * (view[usable] / vn[usable, None]), axis=1)
            if float(np.mean(dots > params.facing_min)) < params.facing_fraction:
                return None
    return float(radius), axis_point + u * cx + v * cy, int(shell.sum())


def trace_seed(
    xyz: np.ndarray,
    seed: np.ndarray,
    direction: np.ndarray | None = None,
    times: np.ndarray | None = None,
    trajectory: Trajectory | None = None,
    params: TraceParams | None = None,
    tree: cKDTree | None = None,
) -> TraceResult:
    params = params or TraceParams()
    xyz = np.asarray(xyz, dtype=np.float64)
    seed = np.asarray(seed, dtype=np.float64).reshape(3)
    if len(xyz) < 30:
        return TraceResult(False, "点太少，无法追踪")
    if tree is None:
        tree = cKDTree(xyz)
    scanner = None
    if times is not None and trajectory is not None and len(times) == len(xyz):
        scanner, _inside = trajectory.interpolate(times)
    query_r = params.neighborhood_m if direction is None else max(1.3, params.neighborhood_m)
    neigh, neigh_scan = _query(tree, xyz, scanner, seed, query_r)
    axis = _axis_from_neighborhood(neigh, direction)
    if axis is None:
        return TraceResult(False, "种子附近不是细长管壁，已拒绝。可能是楼板、杂物或点太少。")
    gate0 = 0.22 if direction is None else max(0.7, params.neighborhood_m)
    first = _measure_section(neigh, seed, axis, 0.0, params, neigh_scan, gate_m=gate0)
    if first is None:
        return TraceResult(False, "截面不像朝向扫描仪的空心管，已拒绝。")
    radius, axis_point, _count = first
    if axis[2] < 0:
        axis = -axis

    def walk(sign: float) -> tuple[float, list[float]]:
        reached = 0.0
        misses = 0
        gaps: list[float] = []
        gap_from = None
        cursor = params.step_m
        while cursor <= params.max_length_m:
            center = axis_point + axis * (sign * cursor)
            pts, scan = _query(tree, xyz, scanner, center, radius + 0.08)
            hit = _measure_section(pts, axis_point, axis, sign * cursor, params, scan, gate_m=radius + 0.08)
            if hit is None or abs(hit[0] - radius) > max(0.025, 0.25 * radius):
                misses += 1
                if gap_from is None:
                    gap_from = cursor - params.step_m
                if misses * params.step_m > params.max_gap_m:
                    break
            else:
                if gap_from is not None:
                    gaps.append(float(cursor - gap_from))
                    gap_from = None
                misses = 0
                reached = cursor
            cursor += params.step_m
        return reached, gaps

    forward, gaps_f = walk(1.0)
    backward, gaps_b = walk(-1.0)
    length = forward + backward
    if length < 0.30:
        return TraceResult(False, "追踪长度太短，不作为一根管。")
    start = axis_point - axis * backward
    sample, _scan = _query(tree, xyz, scanner, start + axis * (length * 0.5), length * 0.6 + radius + 0.25)
    rel = sample - start
    w = unit(axis)
    assert w is not None
    axial = rel @ w
    on = (axial >= -0.02) & (axial <= length + 0.02)
    uu, vv, ww = basis_from_direction(w)
    shell_xy = np.column_stack((rel[on] @ uu, rel[on] @ vv)) if int(on.sum()) else np.zeros((0, 2))
    radial = np.linalg.norm(shell_xy, axis=1) if len(shell_xy) else np.zeros(0)
    shell = np.abs(radial - radius) < max(0.015, 0.12 * radius) if len(radial) else np.zeros(0, dtype=bool)
    if int(shell.sum()) >= 12:
        ang = angular_coverage(shell_xy[shell] - np.median(shell_xy[shell], axis=0), 24)
        residual = radial[shell] - radius
        rms = float(np.sqrt(np.mean(residual * residual)))
        p95 = float(np.percentile(np.abs(residual), 95))
        inliers = int(shell.sum())
    else:
        ang = {"coverage": 0.0, "bins_hit": 0, "mask": np.zeros(24, dtype=bool)}
        rms = 0.0
        p95 = 0.0
        inliers = int(shell.sum()) if len(shell) else 0
    gaps = [g for g in gaps_f + gaps_b if g >= params.step_m]
    notes = "点选追踪的壳面圆柱。半径不是 DN，残差不是测绘精度。"
    if gaps:
        notes += " 遮挡跨度 " + "、".join(f"{g:.2f} m" for g in gaps) + "。只在同轴同径点恢复后续段，没有补造点。"
    klass = "large_vertical_cylinder" if radius >= 0.75 and abs(float(w[2])) > 0.9 else "pipe"
    segment = Segment(
        class_name=klass,
        status="review",
        shell_radius_m=float(radius),
        axis_point=np.asarray(start, dtype=np.float64),
        direction=np.asarray(w, dtype=np.float64),
        s_min=0.0,
        s_max=float(length),
        rms_m=rms,
        p95_m=p95,
        angular_coverage=float(ang["coverage"]),
        angular_bins=24,
        angular_bins_hit=int(ang["bins_hit"]),
        angle_mask=ang["mask"],
        longitudinal_coverage=float(max(0.0, 1.0 - sum(gaps) / max(length, 1e-6))),
        inlier_count=inliers,
        mesh_mode="full_revolution" if ang["coverage"] >= 0.55 else "observed_arc",
        notes=notes,
        reason="guided_trace",
    )
    return TraceResult(True, f"追踪到长度 {length:.2f} m，半径 {radius:.3f} m。", [segment], [], gaps)


def trace_box(
    xyz: np.ndarray,
    box: tuple[float, float, float, float, float, float],
    times: np.ndarray | None = None,
    trajectory: Trajectory | None = None,
    params: TraceParams | None = None,
    max_pipes: int = 8,
) -> TraceResult:
    params = params or TraceParams()
    xyz = np.asarray(xyz, dtype=np.float64)
    chosen = (
        (xyz[:, 0] >= box[0]) & (xyz[:, 0] <= box[3])
        & (xyz[:, 1] >= box[1]) & (xyz[:, 1] <= box[4])
        & (xyz[:, 2] >= box[2]) & (xyz[:, 2] <= box[5])
    )
    if int(chosen.sum()) < 40:
        return TraceResult(False, "框内点太少")
    sub = xyz[chosen]
    sub_time = None if times is None else np.asarray(times)[chosen]
    tree = cKDTree(sub)
    keys = np.floor(sub / 0.4).astype(np.int32)
    _, first = np.unique(keys, axis=0, return_index=True)
    segments: list[Segment] = []
    for index in first:
        if len(segments) >= max_pipes:
            break
        result = trace_seed(sub, sub[index], None, sub_time, trajectory, params, tree)
        if not result.ok:
            continue
        seg = result.segments[0]
        duplicate = False
        for old in segments:
            aligned = abs(float(np.dot(unit(old.direction), unit(seg.direction))))
            if aligned < 0.95:
                continue
            delta = seg.axis_point - old.axis_point
            w = unit(old.direction)
            assert w is not None
            lateral = float(np.linalg.norm(delta - w * np.dot(delta, w)))
            if lateral < 0.08 and abs(old.shell_radius_m - seg.shell_radius_m) < 0.03:
                duplicate = True
                break
        if not duplicate:
            segments.append(seg)
    if not segments:
        return TraceResult(False, "框内没有追踪到空心管")
    return TraceResult(True, f"框内追踪到 {len(segments)} 根", segments)

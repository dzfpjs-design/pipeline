"""在一块点里提取任意方向直管，并标出不像圆管的长条构件。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .circles import extract_circles
from .config import Params
from .decide import decide_cylinder, mesh_mode_for, note_for
from .geom import (
    angular_coverage,
    axis_distance,
    basis_from_direction,
    fit_circle_algebraic,
    longitudinal_coverage,
    near_bounds,
    prism_metrics,
    radial_slice_kind,
    unit,
    voxel_downsample_indices,
)
from .models import Failure, Segment


@dataclass
class _Hit:
    s: float
    center: np.ndarray
    r: float
    coverage: float
    mask: np.ndarray


def _empty_mask(n: int) -> np.ndarray:
    return np.zeros(n, dtype=bool)


def _segment_from_metrics(
    class_name: str,
    status: str,
    reason: str,
    radius: float,
    axis_point: np.ndarray,
    direction: np.ndarray,
    s0: float,
    s1: float,
    rms: float,
    p95: float,
    ang: dict,
    long_cov: float,
    inliers: int,
    files: list[int],
    crop_touch: bool,
    data_touch: bool,
    mesh_mode: str,
) -> Segment:
    new_axis = axis_point + direction * s0
    return Segment(
        class_name=class_name,
        status=status,
        shell_radius_m=float(radius),
        axis_point=new_axis,
        direction=np.array(direction, dtype=np.float64, copy=True),
        s_min=0.0,
        s_max=float(s1 - s0),
        rms_m=float(rms),
        p95_m=float(p95),
        angular_coverage=float(ang["coverage"]),
        angular_bins=int(len(ang["mask"])),
        angular_bins_hit=int(ang["bins_hit"]),
        angle_mask=ang["mask"],
        longitudinal_coverage=float(long_cov),
        inlier_count=int(inliers),
        source_files=files,
        truncated_by_crop=crop_touch,
        touches_data_boundary=data_touch,
        mesh_mode=mesh_mode,
        notes=note_for(reason),
        reason=reason,
    )


def verify_cylinder(
    xyz: np.ndarray,
    files: np.ndarray,
    axis_point: np.ndarray,
    direction: np.ndarray,
    radius: float,
    s_lo: float,
    s_hi: float,
    params: Params,
    crop_bounds: np.ndarray | None,
    data_bounds: np.ndarray | None,
) -> tuple[list[Segment], list[Failure]]:
    w = unit(direction)
    if w is None or len(xyz) == 0:
        return [], []
    u, v, w = basis_from_direction(w)
    axis_point = np.asarray(axis_point, dtype=np.float64)
    radius = float(radius)
    rel = xyz - axis_point
    s = rel @ w
    pad = max(0.12, params.slab_m)
    win = (s >= s_lo - pad) & (s <= s_hi + pad)
    if int(win.sum()) < 12:
        return [], [Failure("insufficient_support", "轴线附近点数不足", radius, None, None, None, int(win.sum()), axis_point, w)]
    rel_w = rel[win]
    dist = np.linalg.norm(np.cross(rel_w, w), axis=1)
    s_w = s[win]
    files_w = files[win]
    xyz_w = xyz[win]
    tol = params.residual_tol(radius)
    band = np.abs(dist - radius) < max(tol * 3.0, 0.035)
    if int(band.sum()) >= 25:
        proj = np.column_stack((rel_w[band] @ u, rel_w[band] @ v))
        ang0 = angular_coverage(proj, params.n_angle_bins)
        if ang0["coverage"] >= 0.34:
            fit = fit_circle_algebraic(proj)
            if fit is not None:
                cx, cy, r2 = fit
                if params.r_min_m * 0.7 <= r2 <= params.r_max_m * 1.15 and abs(r2 - radius) <= max(0.03, 0.28 * radius):
                    axis_point = axis_point + u * cx + v * cy
                    radius = float(r2)
                    rel = xyz - axis_point
                    s = rel @ w
                    win = (s >= s_lo - pad) & (s <= s_hi + pad)
                    rel_w = rel[win]
                    dist = np.linalg.norm(np.cross(rel_w, w), axis=1)
                    s_w = s[win]
                    files_w = files[win]
                    xyz_w = xyz[win]
                    tol = params.residual_tol(radius)

    inl = np.abs(dist - radius) < tol
    if int(inl.sum()) < params.min_inliers_review:
        return [], [
            Failure(
                "insufficient_support",
                "三维复核内点不足",
                radius,
                None,
                None,
                None,
                int(inl.sum()),
                axis_point,
                w,
            )
        ]

    s_inl = s_w[inl]
    order = np.argsort(s_inl)
    inl_idx = np.flatnonzero(inl)[order]
    s_sorted = s_inl[order]
    gap_at = np.flatnonzero(np.diff(s_sorted) > params.gap_split_m)
    starts = np.concatenate(([0], gap_at + 1))
    ends = np.concatenate((gap_at + 1, [len(s_sorted)]))
    segments: list[Segment] = []
    failures: list[Failure] = []
    for a, b in zip(starts, ends):
        idx = inl_idx[a:b]
        ss = s_w[idx]
        s0 = float(ss.min())
        s1 = float(ss.max())
        length = s1 - s0
        r_med = float(np.median(dist[idx]))
        if params.r_min_m * 0.7 <= r_med <= params.r_max_m * 1.1 and abs(r_med - radius) <= max(0.025, 0.22 * radius):
            radius_use = r_med
        else:
            radius_use = radius
        res = dist[idx] - radius_use
        rms = float(np.sqrt(np.mean(res * res)))
        p95 = float(np.percentile(np.abs(res), 95))
        rel_i = xyz_w[idx] - axis_point
        xy = np.column_stack((rel_i @ u, rel_i @ v))
        ang = angular_coverage(xy, params.n_angle_bins)
        long_cov = longitudinal_coverage(ss, s0, s1, 0.15)
        src = sorted({int(v) for v in files_w[idx]})
        tol_use = params.residual_tol(radius_use)
        # 只看壳附近的环带，不把大圆柱内部的设备算进“不像管”。
        # 小管若在半径深部仍有很多点，更像实心杆或方梁，拒绝。
        trim = min(0.12, 0.15 * length)
        span = (s_w >= s0 + trim) & (s_w <= s1 - trim)
        if int(span.sum()) < 30:
            span = (s_w >= s0) & (s_w <= s1)
        half_wide = max(0.045, 2.2 * tol_use)
        annulus = span & (np.abs(dist - radius_use) <= half_wide)
        tight = span & (np.abs(dist - radius_use) <= tol_use)
        # 空心管的点应集中在壳上。0.62 倍半径以内仍有成片点，就是实心或杂点，不是管。
        inner_cut = radius_use * 0.62
        inner = span & (dist < inner_cut) & (dist > 0.01)
        inner_ratio = 0.0
        if int(tight.sum()) >= 25:
            inner_ratio = int(inner.sum()) / float(tight.sum())
            # 半径深部的点多于壳上的点时，不是空心管。0.5 m 左右的杂点大圆会落在这里。
            filled = radius_use < params.large_r_m and inner_ratio > 0.35
            peaked = int(annulus.sum()) == 0 or (int(tight.sum()) / float(annulus.sum())) >= 0.42
            weak_arc = float(ang["coverage"]) < 0.62 and not peaked
            if filled or weak_arc:
                failures.append(
                    Failure(
                        "filled_section" if filled else "cluttered_section",
                        "截面内部点过多或壳带不集中，不作为空心直管",
                        radius_use,
                        length,
                        rms,
                        float(ang["coverage"]),
                        int(len(idx)),
                        axis_point + w * ((s0 + s1) * 0.5),
                        w,
                    )
                )
                continue
        # 形状判断用更宽的邻域，否则只看圆的内点会把方梁的一条边看成圆弧。
        shape = (s_w >= s0) & (s_w <= s1) & (dist <= max(radius_use * 1.45, radius_use + 0.03))
        rel_shape = xyz_w[shape] - axis_point
        xy_shape = np.column_stack((rel_shape @ u, rel_shape @ v)) if int(shape.sum()) >= 20 else xy
        prism = prism_metrics(xy_shape)
        clean_cylinder = float(ang["coverage"]) >= 0.70 and float(ang["contig_frac"]) >= 0.75
        if (
            prism is not None
            and not clean_cylinder
            and prism["rect_median"] < max(0.0025, 0.035 * radius_use)
            and (prism["aspect"] >= 1.22 or float(ang["coverage"]) < 0.80)
        ):
            if length >= 0.70 and prism["width"] <= 1.5:
                axis2 = prism["major_axis_2d"]
                section_u = u * float(axis2[0]) + v * float(axis2[1])
                segments.append(
                    Segment(
                        class_name="beam_or_column",
                        status="review",
                        shell_radius_m=0.0,
                        axis_point=axis_point + w * s0,
                        direction=np.array(w, copy=True),
                        s_min=0.0,
                        s_max=length,
                        rms_m=rms,
                        p95_m=p95,
                        angular_coverage=float(ang["coverage"]),
                        angular_bins=int(len(ang["mask"])),
                        angular_bins_hit=int(ang["bins_hit"]),
                        angle_mask=ang["mask"],
                        longitudinal_coverage=float(long_cov),
                        inlier_count=int(len(idx)),
                        source_files=src,
                        truncated_by_crop=near_bounds(xyz_w[idx], crop_bounds, 0.06),
                        touches_data_boundary=near_bounds(xyz_w[idx], data_bounds, 0.06),
                        mesh_mode="box",
                        notes=note_for("beam_section"),
                        reason="beam_section",
                        section_width_m=float(prism["width"]),
                        section_thickness_m=float(prism["thickness"]),
                        section_u=section_u,
                    )
                )
            else:
                failures.append(
                    Failure(
                        "noncircular_section",
                        "截面更接近直线或矩形，不作为圆管",
                        radius_use,
                        length,
                        rms,
                        float(ang["coverage"]),
                        int(len(idx)),
                        axis_point + w * ((s0 + s1) * 0.5),
                        w,
                    )
                )
            continue
        status, reason, klass = decide_cylinder(
            radius_use,
            float(w[2]),
            float(ang["coverage"]),
            float(ang["contig_frac"]),
            rms,
            length,
            int(len(idx)),
            float(ang["linearity"]),
            params,
        )
        if klass == "pipe" and status == "accepted" and inner_ratio > 0.18:
            status = "review"
            reason = "interior_points"
        if status == "rejected" or klass is None:
            detail = "圆柱候选未通过覆盖、残差或截面检查"
            if (
                reason == "short_axis"
                and radius_use >= params.large_r_m
                and abs(float(w[2])) >= 0.9
                and int(span.sum()) >= 30
            ):
                kind = radial_slice_kind(dist[span], radius_use)
                if kind == "filled_disk":
                    detail = "轴线短，圆内点多于壳环，是满盘或楼层，不是可沿高度接长的薄壁。不升为直管，也不把层间空隙补成罐壳。"
                elif kind == "shell_ring":
                    detail = "轴线短，但壳环上的点多于圆内。当前这段没有足够高度。不把没有点的空隙补成罐壁。"
            failures.append(
                Failure(
                    reason,
                    detail,
                    radius_use,
                    length,
                    rms,
                    float(ang["coverage"]),
                    int(len(idx)),
                    axis_point + w * ((s0 + s1) * 0.5),
                    w,
                )
            )
            continue
        crop_touch = near_bounds(xyz_w[idx], crop_bounds, 0.06)
        data_touch = near_bounds(xyz_w[idx], data_bounds, 0.06)
        segments.append(
            _segment_from_metrics(
                klass,
                status,
                reason,
                radius_use,
                axis_point,
                w,
                s0,
                s1,
                rms,
                p95,
                ang,
                long_cov,
                int(len(idx)),
                src,
                crop_touch,
                data_touch,
                mesh_mode_for(status, klass),
            )
        )
    return segments, failures


def _dominant_directions(xyz: np.ndarray, max_dirs: int) -> list[np.ndarray]:
    if len(xyz) < 40:
        return []
    cell = 0.45
    keys = np.floor(xyz / cell).astype(np.int32)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys_s = keys[order]
    if len(keys_s) < 2:
        return []
    change = np.any(np.diff(keys_s, axis=0) != 0, axis=1)
    bounds = np.concatenate(([0], np.flatnonzero(change) + 1, [len(keys_s)]))
    votes: list[tuple[np.ndarray, float]] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 25:
            continue
        pts = xyz[order[a:b]]
        c = pts - pts.mean(axis=0)
        cov = c.T @ c
        ev, evec = np.linalg.eigh(cov)
        if float(ev[2]) < 3.2 * max(float(ev[1]), 1e-9):
            continue
        d = evec[:, 2]
        if d[2] < 0:
            d = -d
        if float(d[2]) > 0.94:
            continue
        votes.append((d.astype(np.float64), float(b - a)))
    votes.sort(key=lambda item: item[1], reverse=True)
    selected: list[np.ndarray] = []
    for d, _w in votes:
        if any(abs(float(np.dot(d, s))) > 0.961 for s in selected):  # 16°
            continue
        selected.append(d)
        if len(selected) >= max_dirs:
            break
    return selected


def _fallback_axes(existing: list[np.ndarray]) -> list[np.ndarray]:
    out = []
    for d in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
        if any(abs(float(np.dot(d, s))) > 0.961 for s in existing):
            continue
        out.append(d)
    return out


def _collect_hits(xyz: np.ndarray, direction: np.ndarray, params: Params, rng: np.random.Generator) -> list[_Hit]:
    u, v, w = basis_from_direction(direction)
    if len(xyz) < 30:
        return []
    origin = np.median(xyz, axis=0)
    rel = xyz - origin
    s = rel @ w
    s0 = float(s.min())
    s1 = float(s.max())
    if s1 - s0 < params.min_length_review_m:
        return []
    slab = params.slab_m
    edges = np.arange(s0, s1 + slab * 0.5, slab)
    if len(edges) < 2:
        edges = np.array([s0, s1 + 1e-6])
    hits: list[_Hit] = []
    det_voxel = max(params.voxel_m, 0.01)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (s >= a) & (s < b if b < edges[-1] - 1e-9 else s <= b)
        if int(m.sum()) < 18:
            continue
        rel_m = rel[m]
        xy = np.column_stack((rel_m @ u, rel_m @ v))
        # 小目标用更细体素，先粗后细由 extract_circles 内部两趟完成
        if len(xy) > 2500:
            keep = voxel_downsample_indices(np.column_stack((xy, np.zeros(len(xy)))), det_voxel)
            xy = xy[keep]
        circles = extract_circles(xy, params, rng)
        s_mid = 0.5 * (float(a) + float(b))
        for c in circles:
            center = origin + u * c.cx + v * c.cy + w * s_mid
            hits.append(_Hit(s=s_mid, center=center, r=c.r, coverage=c.coverage, mask=c.mask))
            if len(hits) > 80:
                return hits
    return hits


def _link_hits(hits: list[_Hit], direction: np.ndarray, params: Params) -> list[list[_Hit]]:
    if not hits:
        return []
    w = unit(direction)
    assert w is not None
    order = sorted(range(len(hits)), key=lambda i: hits[i].s)
    used = np.zeros(len(hits), dtype=bool)
    clusters: list[list[_Hit]] = []
    for i0 in order:
        if used[i0]:
            continue
        group = [i0]
        used[i0] = True
        growing = True
        while growing:
            growing = False
            centers = np.stack([hits[k].center for k in group])
            med = np.median(centers, axis=0)
            rr = float(np.median([hits[k].r for k in group]))
            for j in order:
                if used[j]:
                    continue
                other = hits[j]
                if abs(other.r - rr) > max(0.02, 0.16 * rr):
                    continue
                delta = other.center - med
                lat = float(np.linalg.norm(delta - w * np.dot(delta, w)))
                if lat > max(0.05, 0.24 * rr):
                    continue
                if min(abs(other.s - hits[k].s) for k in group) > params.slab_m * 2.8:
                    continue
                used[j] = True
                group.append(j)
                growing = True
        clusters.append([hits[k] for k in group])
    return clusters


def _claim(mask: np.ndarray, xyz: np.ndarray, seg: Segment, params: Params) -> None:
    s, dist = axis_distance(xyz, seg.axis_point, seg.direction)
    tol = params.residual_tol(max(seg.shell_radius_m, 0.02))
    mask |= (np.abs(dist - seg.shell_radius_m) < tol) & (s >= -0.02) & (s <= seg.length_m + 0.02)


def _detect_beams(
    xyz: np.ndarray,
    files: np.ndarray,
    free: np.ndarray,
    params: Params,
    crop_bounds: np.ndarray | None,
    data_bounds: np.ndarray | None,
) -> list[Segment]:
    pts_idx = np.flatnonzero(free)
    if len(pts_idx) < 80:
        return []
    xyz_f = xyz[pts_idx]
    keep = voxel_downsample_indices(xyz_f, 0.04)
    xyz_d = xyz_f[keep]
    if len(xyz_d) < 40:
        return []
    keys = np.floor(xyz_d / 0.05).astype(np.int32)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    parent = np.arange(len(uniq), dtype=np.int32)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    key_to_i = {tuple(int(x) for x in k): i for i, k in enumerate(uniq)}
    neigh = []
    for dz in (0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                if dz == 0 and (dy < 0 or (dy == 0 and dx <= 0)):
                    continue
                neigh.append((dx, dy, dz))
    for i, k in enumerate(uniq):
        for dx, dy, dz in neigh:
            j = key_to_i.get((int(k[0] + dx), int(k[1] + dy), int(k[2] + dz)))
            if j is not None:
                union(i, j)
    roots = np.array([find(int(v)) for v in inv], dtype=np.int32)
    beams: list[Segment] = []
    for root in np.unique(roots):
        m = roots == root
        if int(m.sum()) < 20:
            continue
        comp = xyz_d[m]
        c = comp - comp.mean(axis=0)
        ev, evec = np.linalg.eigh(c.T @ c)
        if float(ev[2]) < 4.0 * max(float(ev[1]), 1e-9):
            continue
        direction = evec[:, 2]
        if direction[2] < 0:
            direction = -direction
        u, v, w = basis_from_direction(direction)
        rel = comp - comp.mean(axis=0)
        ss = rel @ w
        length = float(ss.max() - ss.min())
        if length < 1.0:
            continue
        cu = rel @ u
        cv = rel @ v
        width = float(np.percentile(np.abs(cu), 95) * 2.0)
        thick = float(np.percentile(np.abs(cv), 95) * 2.0)
        major = max(width, thick)
        minor = max(min(width, thick), 1e-4)
        if major > 1.6 or major < 0.04:
            continue
        if length / major < 3.5:
            continue
        # 若其实很圆，留给圆管复核，不标成梁
        ang = angular_coverage(np.column_stack((cu, cv)), params.n_angle_bins)
        radial = np.hypot(cu, cv)
        r_med = float(np.median(radial))
        if r_med > 1e-4:
            rms = float(np.sqrt(np.mean((radial - r_med) ** 2)))
            if ang["coverage"] >= params.accept_coverage and rms < params.residual_tol(r_med) and major / minor < 1.45:
                continue
        if major / minor < 1.25 and ang["coverage"] >= 0.55:
            continue
        axis_point = comp.mean(axis=0) + w * float(ss.min())
        # 宽度方向取跨度更大的那根
        section_u = u if width >= thick else v
        if width < thick:
            width, thick = thick, width
        raw_idx = pts_idx[keep[m]]
        src = sorted({int(v) for v in files[raw_idx]}) if len(raw_idx) else []
        beams.append(
            Segment(
                class_name="beam_or_column",
                status="review",
                shell_radius_m=0.0,
                axis_point=axis_point,
                direction=w,
                s_min=0.0,
                s_max=length,
                rms_m=0.0,
                p95_m=0.0,
                angular_coverage=float(ang["coverage"]),
                angular_bins=params.n_angle_bins,
                angular_bins_hit=int(ang["bins_hit"]),
                angle_mask=ang["mask"],
                longitudinal_coverage=1.0,
                inlier_count=int(len(raw_idx)),
                source_files=src,
                truncated_by_crop=near_bounds(comp, crop_bounds, 0.06),
                touches_data_boundary=near_bounds(comp, data_bounds, 0.06),
                mesh_mode="box",
                notes=note_for("beam_section"),
                reason="beam_section",
                section_width_m=width,
                section_thickness_m=thick,
                section_u=section_u,
            )
        )
    beams.sort(key=lambda s: s.length_m, reverse=True)
    return beams[:40]


def _bin_occupancy(s_inl: np.ndarray, bin_m: float) -> tuple[np.ndarray, np.ndarray]:
    """沿轴线把半径带内点分到固定宽度的窗口，返回 (counts, edges)。"""
    s0 = float(np.min(s_inl))
    s1 = float(np.max(s_inl))
    bin_m = max(float(bin_m), 1e-3)
    if s1 <= s0:
        return np.array([int(len(s_inl))], dtype=np.int64), np.array([s0, s0 + bin_m], dtype=np.float64)
    edges = np.arange(s0, s1 + bin_m * 1.0001, bin_m, dtype=np.float64)
    if len(edges) < 2:
        edges = np.array([s0, s0 + bin_m], dtype=np.float64)
    counts, edges = np.histogram(s_inl, bins=edges)
    return counts.astype(np.int64, copy=False), edges


def _supported_axis_spans(
    s_inl: np.ndarray,
    *,
    bin_m: float,
    min_count: int,
    empty_gap: float,
) -> list[tuple[float, float]]:
    """占用窗口的连续段。空窗口累计长度超过 empty_gap 则断开，不把稀疏杂点连到裁区边界。"""
    if len(s_inl) == 0:
        return []
    counts, edges = _bin_occupancy(s_inl, bin_m)
    occupied = counts >= int(min_count)
    if not np.any(occupied):
        return []
    idx = np.flatnonzero(occupied)
    clusters: list[list[int]] = [[int(idx[0])]]
    for raw in idx[1:]:
        i = int(raw)
        prev = clusters[-1][-1]
        gap = float(edges[i] - edges[prev + 1])
        if gap <= empty_gap:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    spans: list[tuple[float, float]] = []
    n_counts = len(counts)
    for cl in clusters:
        mask = np.zeros(len(s_inl), dtype=bool)
        for b in cl:
            lo = float(edges[b])
            hi = float(edges[b + 1])
            if b == n_counts - 1:
                mask |= (s_inl >= lo) & (s_inl <= hi)
            else:
                mask |= (s_inl >= lo) & (s_inl < hi)
        if not np.any(mask):
            continue
        zs = s_inl[mask]
        spans.append((float(zs.min()), float(zs.max())))
    return spans


def _radius_scaled_min_count(params: Params, radius: float) -> int:
    """占用下限随圆周放大。小管仍用 extend_min_bin_points；大壳不能只用 8 个点就往上爬。"""
    min_abs = max(int(getattr(params, "extend_min_bin_points", 8)), 1)
    ref = float(getattr(params, "extend_bin_ref_radius_m", 0.08))
    r = max(float(radius), 1e-3)
    return max(min_abs, int(np.ceil(min_abs * (r / max(ref, 1e-3)))))


def _occupancy_min_count(
    s_inl: np.ndarray,
    params: Params,
    seed_s0: float | None,
    seed_s1: float | None,
    radius: float = 0.08,
) -> int:
    """占用阈值：按半径放大的绝对下限，以及种子段窗口中位数的一定比例。"""
    min_count = _radius_scaled_min_count(params, radius)
    frac = float(getattr(params, "extend_min_bin_frac", 0.15))
    bin_m = float(getattr(params, "extend_bin_m", 0.20))
    if seed_s0 is None or seed_s1 is None or seed_s1 <= seed_s0:
        return min_count
    seed = s_inl[(s_inl >= float(seed_s0) - bin_m) & (s_inl <= float(seed_s1) + bin_m)]
    min_abs = int(getattr(params, "extend_min_bin_points", 8))
    if len(seed) < min_abs:
        return min_count
    counts, _edges = _bin_occupancy(seed, bin_m)
    strong = counts[counts >= min_abs]
    if len(strong) == 0:
        return min_count
    return max(min_count, int(np.ceil(frac * float(np.median(strong)))))


def _runs_along_axis(
    xyz: np.ndarray,
    axis: np.ndarray,
    direction: np.ndarray,
    radius: float,
    params: Params,
    *,
    split_gap: float,
    min_points: int,
    min_length: float,
    tol: float | None = None,
    seed_s0: float | None = None,
    seed_s1: float | None = None,
) -> list[dict]:
    """按轴线占用窗口把半径带内的支撑点切成连续段。

    只用紧公差半径带（与平行管分离相同），空段或过稀疏段大于 split_gap 就断开。
    不再仅凭相邻内点间距小于 6 m 就把包络拉到裁区边界。
    """
    if len(xyz) == 0:
        return []
    direction = np.asarray(direction, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    sval, dist = axis_distance(xyz, axis, direction)
    if tol is None:
        tol = params.residual_tol(radius)
    inl = np.abs(dist - radius) < tol
    if int(inl.sum()) < min_points:
        return []
    s_inl = sval[inl]
    min_count = _occupancy_min_count(s_inl, params, seed_s0, seed_s1, radius=radius)
    bin_m = float(getattr(params, "extend_bin_m", 0.20))
    spans = _supported_axis_spans(s_inl, bin_m=bin_m, min_count=min_count, empty_gap=float(split_gap))
    if not spans:
        return []
    chosen_all = np.flatnonzero(inl)
    u, v, _w = basis_from_direction(direction)
    runs: list[dict] = []
    for z0, z1 in spans:
        if z1 - z0 < min_length:
            continue
        in_run = (s_inl >= z0) & (s_inl <= z1)
        if int(in_run.sum()) < min_points:
            continue
        chosen = chosen_all[in_run]
        radius_med = float(np.median(dist[chosen]))
        rel = xyz[chosen] - axis
        xy = np.column_stack((rel @ u, rel @ v))
        ang = angular_coverage(xy, params.n_angle_bins)
        res = dist[chosen] - radius_med
        zs = s_inl[in_run]
        runs.append(
            {
                "z0": float(z0),
                "z1": float(z1),
                "radius": radius_med,
                "count": int(in_run.sum()),
                "rms": float(np.sqrt(np.mean(res * res))),
                "p95": float(np.percentile(np.abs(res), 95)),
                "ang": ang,
                "long_cov": longitudinal_coverage(zs, z0, z1, 0.15),
            }
        )
    return runs


def extend_large_shells(segments: list[Segment], xyz: np.ndarray, params: Params) -> list[Segment]:
    """大竖直壳一旦有了轴线，就沿整段高度收回有点支撑的部分，并在空隙处断开。

    点云大小由调用方决定：可以是整块裁区，也可以是该轴线附近的邻域点。
    不再要求整云必须小于 250 万点。延伸只沿着占用足够的窗口生长，不把空段拉到裁区顶。
    """
    if len(xyz) == 0:
        return segments
    out: list[Segment] = []
    split_gap = float(getattr(params, "extend_empty_gap_m", getattr(params, "logical_gap_m", 1.0)))
    for seg in segments:
        if seg.class_name not in ("large_vertical_cylinder", "large_cylinder") or seg.shell_radius_m < params.large_r_m:
            out.append(seg)
            continue
        if abs(float(seg.direction[2])) < 0.90:
            out.append(seg)
            continue
        direction = np.array([0.0, 0.0, 1.0])
        axis = np.asarray(seg.axis_point, dtype=np.float64)
        tol = max(params.residual_tol(seg.shell_radius_m), 0.030)
        runs = _runs_along_axis(
            xyz,
            axis,
            direction,
            seg.shell_radius_m,
            params,
            split_gap=split_gap,
            min_points=150,
            min_length=0.40,
            tol=tol,
            seed_s0=float(seg.s_min),
            seed_s1=float(seg.s_max),
        )
        produced = 0
        for run in runs:
            piece = seg.copy()
            piece.direction = direction
            piece.axis_point = axis + direction * run["z0"]
            piece.s_min = 0.0
            piece.s_max = run["z1"] - run["z0"]
            piece.shell_radius_m = run["radius"]
            piece.class_name = "large_vertical_cylinder"
            piece.inlier_count = run["count"]
            piece.rms_m = run["rms"]
            piece.p95_m = run["p95"]
            piece.angular_coverage = float(run["ang"]["coverage"])
            piece.angular_bins = int(len(run["ang"]["mask"]))
            piece.angular_bins_hit = int(run["ang"]["bins_hit"])
            piece.angle_mask = run["ang"]["mask"]
            piece.longitudinal_coverage = float(run["long_cov"])
            piece.status = "accepted" if run["ang"]["coverage"] >= 0.45 and piece.rms_m <= tol else "review"
            piece.mesh_mode = mesh_mode_for(piece.status, piece.class_name)
            piece.reason = "large_vertical_shell" if piece.status == "accepted" else "large_vertical_partial"
            piece.notes = (
                note_for(piece.reason)
                + " 高度按轴线占用窗口有点支撑的包络取值；空段或过稀疏段大于 extend_empty_gap 即断开，"
                + "不用 shell_stack_gap 把空隙发明成实心壳。"
            )
            out.append(piece)
            produced += 1
        if produced == 0:
            out.append(seg)
    return out


def extend_pipes(segments: list[Segment], xyz: np.ndarray, params: Params) -> list[Segment]:
    """沿已有工艺管轴线，用附近点把共轴支撑包络延长。平行管各走各的轴线，不会被并成一根。

    复核窗口只有约一个 slab 的余量，所以密集管廊里常停在约 1 m。这里用完整邻域/整云把同一轴线接起来。
    空隙大于 logical_gap_m 仍断开。
    """
    if len(xyz) == 0:
        return segments
    out: list[Segment] = []
    split_gap = float(getattr(params, "extend_empty_gap_m", getattr(params, "logical_gap_m", 1.0)))
    min_points = max(40, int(params.min_inliers_review))
    min_length = float(params.min_length_review_m)
    for seg in segments:
        if seg.class_name != "pipe" or seg.shell_radius_m <= 0:
            out.append(seg)
            continue
        direction = unit(seg.direction)
        if direction is None:
            out.append(seg)
            continue
        axis = np.asarray(seg.axis_point, dtype=np.float64)
        tol = params.residual_tol(seg.shell_radius_m)
        runs = _runs_along_axis(
            xyz,
            axis,
            direction,
            seg.shell_radius_m,
            params,
            split_gap=split_gap,
            min_points=min_points,
            min_length=min_length,
            tol=tol,
            seed_s0=float(seg.s_min),
            seed_s1=float(seg.s_max),
        )
        produced = 0
        for run in runs:
            piece = seg.copy()
            piece.direction = np.array(direction, dtype=np.float64, copy=True)
            piece.axis_point = axis + direction * run["z0"]
            piece.s_min = 0.0
            piece.s_max = run["z1"] - run["z0"]
            piece.shell_radius_m = float(run["radius"])
            piece.inlier_count = run["count"]
            piece.rms_m = run["rms"]
            piece.p95_m = run["p95"]
            piece.angular_coverage = float(run["ang"]["coverage"])
            piece.angular_bins = int(len(run["ang"]["mask"]))
            piece.angular_bins_hit = int(run["ang"]["bins_hit"])
            piece.angle_mask = run["ang"]["mask"]
            piece.longitudinal_coverage = float(run["long_cov"])
            keep_accept = (
                seg.status == "accepted"
                and run["ang"]["coverage"] >= params.review_coverage
                and piece.rms_m <= max(tol * 1.35, 0.020)
                and piece.length_m >= params.min_length_m
            )
            accept = keep_accept or (
                run["ang"]["coverage"] >= params.accept_coverage
                and piece.rms_m <= tol
                and piece.inlier_count >= params.min_inliers_accept
                and piece.length_m >= params.min_length_m
            )
            piece.status = "accepted" if accept else "review"
            piece.mesh_mode = mesh_mode_for(piece.status, piece.class_name)
            piece.reason = "pipe" if piece.status == "accepted" else "pipe_partial"
            piece.notes = (
                (seg.notes + " ") if seg.notes else ""
            ) + "已沿同一轴线按占用窗口延长；空段或过稀疏段大于 extend_empty_gap 即停止，logical_gap 以内的短空隙仍可连接，平行管不会合并。"
            out.append(piece)
            produced += 1
        if produced == 0:
            out.append(seg)
    return out


def extract_cloud(
    xyz: np.ndarray,
    files: np.ndarray,
    params: Params,
    rng: np.random.Generator | None = None,
    crop_bounds: np.ndarray | None = None,
    data_bounds: np.ndarray | None = None,
    cancel_check=None,
) -> tuple[list[Segment], list[Failure]]:
    if rng is None:
        rng = np.random.default_rng(int(params.rng_seed))
    xyz = np.asarray(xyz, dtype=np.float64)
    files = np.asarray(files, dtype=np.int32)
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    files = files[finite]
    if len(xyz) < 30:
        return [], []
    claimed = np.zeros(len(xyz), dtype=bool)
    segments: list[Segment] = []
    failures: list[Failure] = []

    def guard() -> None:
        if cancel_check is not None and cancel_check():
            from .models import Cancelled

            raise Cancelled("已取消")

    vertical = np.array([0.0, 0.0, 1.0])
    initial = xyz[~claimed]
    extra = _dominant_directions(initial, params.max_directions)
    directions = [vertical, *extra, *_fallback_axes([vertical, *extra])]

    for direction in directions:
        guard()
        free_idx = np.flatnonzero(~claimed)
        if len(free_idx) < 30:
            break
        det_idx_local = voxel_downsample_indices(xyz[free_idx], params.voxel_m)
        det = xyz[free_idx[det_idx_local]]
        hits = _collect_hits(det, direction, params, rng)
        for cluster in _link_hits(hits, direction, params):
            guard()
            centers = np.stack([h.center for h in cluster])
            radius = float(np.median([h.r for h in cluster]))
            if len(centers) >= 2:
                c = centers - centers.mean(axis=0)
                _ev, evec = np.linalg.eigh(c.T @ c)
                d = evec[:, 2]
                if float(np.dot(d, direction)) < 0:
                    d = -d
                if float(np.dot(unit(d), unit(direction))) < 0.95:
                    d = unit(direction)
                else:
                    d = unit(d)
            else:
                d = unit(direction)
            if d is None:
                continue
            point = np.median(centers, axis=0)
            ss = (centers - point) @ d
            s_lo = float(ss.min()) - params.slab_m * 0.5
            s_hi = float(ss.max()) + params.slab_m * 0.5
            free = ~claimed
            segs, fails = verify_cylinder(
                xyz[free],
                files[free],
                point,
                d,
                radius,
                s_lo,
                s_hi,
                params,
                crop_bounds,
                data_bounds,
            )
            failures.extend(fails)
            for seg in segs:
                segments.append(seg)
                _claim(claimed, xyz, seg, params)

    guard()
    beams = _detect_beams(xyz, files, ~claimed, params, crop_bounds, data_bounds)
    segments.extend(beams)
    return segments, failures

"""跨块去重。平行管保持分开；没有点支撑的空隙不并成一段网格。"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .config import CYLINDER_CLASSES, Params
from .geom import axis_distance, interval_separation, unit
from .models import Link, Segment

_PREFIX = {
    "pipe": "P",
    "large_vertical_cylinder": "C",
    "large_cylinder": "C",
    "shell_fragment": "H",
    "beam_or_column": "B",
    "elbow": "E",
}


def _aligned(a: np.ndarray, b: np.ndarray) -> float:
    ua = unit(a)
    ub = unit(b)
    if ua is None or ub is None:
        return 0.0
    return abs(float(np.dot(ua, ub)))


def _projected_interval(src: Segment, point: np.ndarray, direction: np.ndarray) -> tuple[float, float]:
    w = unit(direction)
    assert w is not None
    s0 = float((src.point_at(src.s_min) - point) @ w)
    s1 = float((src.point_at(src.s_max) - point) @ w)
    return (s0, s1) if s0 <= s1 else (s1, s0)


def _is_large_shell(seg: Segment) -> bool:
    return seg.class_name in ("large_vertical_cylinder", "large_cylinder")


def _same_merge_class(a: Segment, b: Segment) -> bool:
    if a.class_name == b.class_name and a.class_name in CYLINDER_CLASSES:
        return True
    # 同一大壳体可能一段被标成 large_cylinder、一段是 large_vertical_cylinder。
    return _is_large_shell(a) and _is_large_shell(b)


def can_merge(a: Segment, b: Segment, params: Params) -> bool:
    if not _same_merge_class(a, b):
        return False
    aligned = _aligned(a.direction, b.direction)
    ra, rb = float(a.shell_radius_m), float(b.shell_radius_m)
    if min(ra, rb) <= 0:
        return False
    w = unit(a.direction)
    assert w is not None
    delta = b.axis_point - a.axis_point
    lat = float(np.linalg.norm(delta - w * np.dot(delta, w)))
    # 轴线距小于约 0.7 倍较小半径时，两段圆柱体重叠，是同一次拟合的重复，不是并排的两根管。
    # 外切的平行管中心距约为半径之和，不会被这条规则合并。
    intersecting = lat < 0.70 * min(ra, rb)
    radius_tol = max(0.03, 0.20 * max(ra, rb)) if intersecting else max(0.02, 0.12 * max(ra, rb))
    if abs(ra - rb) > radius_tol:
        return False
    if aligned < (0.97 if intersecting else 0.985):
        return False
    limit = max(params.merge_lateral_m, 0.12 * min(ra, rb))
    if intersecting:
        limit = max(limit, 0.70 * min(ra, rb))
    # 同一大壳体的分层切片：轴线几乎重合、半径接近，允许跨越比工艺管更大的空隙。
    # 不把这类对象改成工艺管，也不合并并排的两个壳体。
    stack_shells = _is_large_shell(a) and _is_large_shell(b)
    if stack_shells:
        limit = max(limit, 0.25 * min(ra, rb), 0.15)
    if lat > limit:
        return False
    sb0, sb1 = _projected_interval(b, a.axis_point, w)
    sep = interval_separation(a.s_min, a.s_max, sb0, sb1)
    gap_limit = params.merge_gap_m
    if stack_shells:
        gap_limit = max(gap_limit, float(getattr(params, "shell_stack_gap_m", 6.0)), 2.0 * max(ra, rb))
    elif a.class_name == "pipe":
        # 共轴工艺管：沿同一轴线把 logical_gap 以内的短段连成更长的一根。
        # 并排管的轴线距通常接近半径之和，会被上面的 lat 限制挡住。
        gap_limit = max(gap_limit, float(getattr(params, "logical_gap_m", 1.0)))
    return sep <= gap_limit


def _combine(a: Segment, b: Segment) -> Segment:
    d1 = unit(a.direction)
    d2 = unit(b.direction)
    assert d1 is not None and d2 is not None
    if float(np.dot(d1, d2)) < 0:
        d2 = -d2
    # 内点多的轴线权重大
    wa = max(a.inlier_count, 1)
    wb = max(b.inlier_count, 1)
    direction = unit(d1 * wa + d2 * wb)
    assert direction is not None
    axis_point = (a.axis_point * wa + b.axis_point * wb) / (wa + wb)
    ia = _projected_interval(a, axis_point, direction)
    ib = _projected_interval(b, axis_point, direction)
    s0 = min(ia[0], ib[0])
    s1 = max(ia[1], ib[1])
    out = a.copy()
    out.direction = direction
    out.axis_point = axis_point + direction * s0
    out.s_min = 0.0
    out.s_max = float(s1 - s0)
    out.shell_radius_m = float((a.shell_radius_m * wa + b.shell_radius_m * wb) / (wa + wb))
    out.rms_m = float((a.rms_m * wa + b.rms_m * wb) / (wa + wb))
    out.p95_m = max(a.p95_m, b.p95_m)
    out.inlier_count = int(wa + wb)
    out.angular_bins_hit = int(max(a.angular_bins_hit, b.angular_bins_hit))
    if a.angle_mask.shape == b.angle_mask.shape:
        out.angle_mask = a.angle_mask | b.angle_mask
        out.angular_bins_hit = int(out.angle_mask.sum())
        out.angular_coverage = float(out.angular_bins_hit / max(len(out.angle_mask), 1))
    out.longitudinal_coverage = max(a.longitudinal_coverage, b.longitudinal_coverage)
    out.source_files = sorted(set(a.source_files) | set(b.source_files))
    out.truncated_by_crop = a.truncated_by_crop or b.truncated_by_crop
    out.touches_data_boundary = a.touches_data_boundary or b.touches_data_boundary
    if "accepted" in (a.status, b.status):
        out.status = "accepted"
        if out.class_name in ("pipe", "large_vertical_cylinder", "large_cylinder"):
            out.mesh_mode = "full_revolution"
    if _is_large_shell(out):
        if abs(float(out.direction[2])) >= 0.90:
            out.class_name = "large_vertical_cylinder"
        out.notes = (
            a.notes
            + " 同一大壳体的共轴分层切片已合并为一段，高度包络中间可能有未采样空隙，网格未按空隙切开。"
            " 这不是工艺管，也不是罐体提取结果。"
        ).strip()
    else:
        out.notes = (
            a.notes
            + " 共轴分段已沿同一轴线合并。轴线距很小的重复拟合会并掉，并排的平行管不会合并。"
            + (" 中间若有短空隙，网格未按空隙切开。" if (a.class_name == "pipe") else "")
        ).strip()
    return out


def merge_segments(segments: list[Segment], params: Params) -> list[Segment]:
    items = [s.copy() for s in segments]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if can_merge(items[i], items[j], params):
                    items[i] = _combine(items[i], items[j])
                    del items[j]
                    changed = True
                    break
            if changed:
                break
    return items


def _gap_pair(a: Segment, b: Segment, params: Params) -> float | None:
    if a.class_name != b.class_name or a.class_name not in CYLINDER_CLASSES:
        return None
    if _aligned(a.direction, b.direction) < 0.985:
        return None
    ra, rb = float(a.shell_radius_m), float(b.shell_radius_m)
    if min(ra, rb) <= 0 or abs(ra - rb) > max(0.02, 0.12 * max(ra, rb)):
        return None
    w = unit(a.direction)
    assert w is not None
    delta = b.axis_point - a.axis_point
    lat = float(np.linalg.norm(delta - w * np.dot(delta, w)))
    if lat > max(params.merge_lateral_m, 0.12 * min(ra, rb)):
        return None
    sb0, sb1 = _projected_interval(b, a.axis_point, w)
    sep = interval_separation(a.s_min, a.s_max, sb0, sb1)
    if params.merge_gap_m < sep <= params.logical_gap_m:
        return float(sep)
    return None


def drop_covered_pipes(segments: list[Segment], xyz: np.ndarray) -> list[Segment]:
    """较短圆柱若大部分内点已经落在更长的圆柱上，就不是另一根管。"""
    if len(xyz) == 0:
        return segments
    pipes = [s for s in segments if s.class_name == "pipe" and s.shell_radius_m > 0]
    order = sorted(pipes, key=lambda s: (-s.length_m, -s.inlier_count))
    kept: list[Segment] = []
    masks: list[np.ndarray] = []
    for seg in order:
        sval, dist = axis_distance(xyz, seg.axis_point, seg.direction)
        tol = max(0.012, 0.02 * seg.shell_radius_m)
        inl = (np.abs(dist - seg.shell_radius_m) < tol) & (sval >= -0.02) & (sval <= seg.length_m + 0.02)
        if int(inl.sum()) < 20:
            kept.append(seg)
            masks.append(inl)
            continue
        covered = False
        for mask in masks:
            if float((inl & mask).sum()) / float(inl.sum()) > 0.65:
                covered = True
                break
        if not covered:
            kept.append(seg)
            masks.append(inl)
    keep = {id(s) for s in kept}
    return [s for s in segments if s.class_name != "pipe" or s.shell_radius_m <= 0 or id(s) in keep]


def drop_elbow_splinters(segments: list[Segment]) -> list[Segment]:
    """弯头上沿切向重复拟合出的短圆柱不是独立管。两根长管夹角里的短段去掉，留给弯头判断。"""
    longs = [s for s in segments if s.class_name == "pipe" and s.status == "accepted" and s.length_m >= 1.0 and s.shell_radius_m > 0]
    drop: set[int] = set()
    for i, a in enumerate(longs):
        for b in longs[i + 1 :]:
            if abs(a.shell_radius_m - b.shell_radius_m) > max(0.02, 0.2 * max(a.shell_radius_m, b.shell_radius_m)):
                continue
            best = None
            for pa, da in ((a.point_at(0.0), -unit(a.direction)), (a.point_at(a.length_m), unit(a.direction))):
                for pb, db in ((b.point_at(0.0), -unit(b.direction)), (b.point_at(b.length_m), unit(b.direction))):
                    dist = float(np.linalg.norm(pa - pb))
                    turn = float(np.degrees(np.arccos(np.clip(np.dot(da, db), -1.0, 1.0))))
                    if dist <= max(0.25, 6.0 * (a.shell_radius_m + b.shell_radius_m)) and 25.0 <= turn <= 150.0:
                        if best is None or dist < best[0]:
                            best = (dist, 0.5 * (pa + pb), da, db)
            if best is None:
                continue
            _dist, junction, da, db = best
            for s in segments:
                if s.class_name != "pipe" or s is a or s is b or s.shell_radius_m <= 0:
                    continue
                if s.length_m > 0.85 * min(a.length_m, b.length_m):
                    continue
                if abs(s.shell_radius_m - a.shell_radius_m) > max(0.015, 0.25 * a.shell_radius_m):
                    continue
                mid = s.point_at(0.5 * s.length_m)
                if float(np.linalg.norm(mid - junction)) > 0.65:
                    continue
                ds = unit(s.direction)
                if ds is None or da is None or db is None:
                    continue
                ang_a = float(np.degrees(np.arccos(np.clip(abs(np.dot(ds, da)), 0.0, 1.0))))
                ang_b = float(np.degrees(np.arccos(np.clip(abs(np.dot(ds, db)), 0.0, 1.0))))
                if 18.0 <= ang_a <= 72.0 and 18.0 <= ang_b <= 72.0:
                    drop.add(id(s))
    if not drop:
        return segments
    return [s for s in segments if id(s) not in drop]


def assign_ids(segments: list[Segment], params: Params) -> list[Link]:
    n = len(segments)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    pending_gaps: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            gap = _gap_pair(segments[i], segments[j], params)
            if gap is not None:
                union(i, j)
                pending_gaps.append((i, j, gap))

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        if segments[i].class_name in CYLINDER_CLASSES:
            groups[find(i)].append(i)
        else:
            groups[i].append(i)

    def sort_key(indices: list[int]) -> tuple:
        pts = [segments[i].axis_point for i in indices]
        m = np.mean(np.stack(pts), axis=0)
        klass = segments[indices[0]].class_name
        order = {"pipe": 0, "elbow": 1, "large_vertical_cylinder": 2, "large_cylinder": 3, "shell_fragment": 4, "beam_or_column": 5}
        return (order.get(klass, 9), float(m[0]), float(m[1]), float(m[2]))

    ordered = sorted(groups.values(), key=sort_key)
    counters: dict[str, int] = defaultdict(int)
    root_logical: dict[int, str] = {}
    for indices in ordered:
        klass = segments[indices[0]].class_name
        prefix = _PREFIX.get(klass, "X")
        counters[prefix] += 1
        logical = f"{prefix}{counters[prefix]:04d}"
        direction = unit(segments[indices[0]].direction)
        assert direction is not None
        indices.sort(key=lambda i: float(segments[i].axis_point @ direction))
        for part, i in enumerate(indices, start=1):
            segments[i].logical_id = logical
            segments[i].segment_id = f"{logical}-S{part:02d}"
            root_logical[i] = logical

    links: list[Link] = []
    seen_pairs: set[tuple[str, str]] = set()
    serial = 1
    for i, j, gap in pending_gaps:
        a = segments[i].segment_id
        b = segments[j].segment_id
        key = tuple(sorted((a, b)))
        if key in seen_pairs or not a or not b:
            continue
        seen_pairs.add(key)
        links.append(
            Link(
                link_id=f"L{serial:04d}",
                type="collinear_gap",
                status="unresolved",
                segment_ids=[a, b],
                elbow_segment_id=None,
                angle_deg=0.0,
                gap_m=gap,
                evidence="共线且半径接近，但中间没有点云支持",
                detail="未生成连接网格，也不把两段合成一根连续实体。逻辑编号只表示续接假设。",
            )
        )
        serial += 1
    for seg in segments:
        if seg.class_name in CYLINDER_CLASSES and "逻辑编号" not in seg.notes:
            seg.notes = (seg.notes + " 逻辑编号相同只表示共线续接假设，空隙以连接记录为准。").strip()
    return links

"""几何弯头、三通解析：端点几何支持时解析，平行管和过远/变径不当连接则保持未解析。"""

from __future__ import annotations

import numpy as np

from pipeextract.config import Params
from pipeextract.elbows import apply_resolved_runs, find_connections
from pipeextract.models import Segment


def _pipe(sid, point, direction, length, radius=0.08):
    direction = np.array(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    return Segment(
        class_name="pipe",
        status="accepted",
        shell_radius_m=radius,
        axis_point=np.array(point, dtype=np.float64),
        direction=direction,
        s_min=0.0,
        s_max=length,
        rms_m=0.004,
        p95_m=0.01,
        angular_coverage=0.8,
        angular_bins=36,
        angular_bins_hit=28,
        angle_mask=np.ones(36, dtype=bool),
        longitudinal_coverage=1.0,
        inlier_count=400,
        logical_id=sid.split("-")[0],
        segment_id=sid,
    )


def _connect(segments, xyz=None):
    xyz = np.zeros((0, 3), dtype=np.float64) if xyz is None else xyz
    extra, links, _n, _e = find_connections(segments, xyz, Params(), 1, 1)
    all_segs = list(segments) + list(extra)
    apply_resolved_runs(all_segs, links)
    return all_segs, links


def test_ninety_degree_close_ends_resolve_as_elbow_and_one_run():
    a = _pipe("P0001-S01", (0.0, 0.0, 0.0), (1, 0, 0), 1.0)
    b = _pipe("P0002-S01", (1.0, 0.16, 0.0), (0, 1, 0), 1.0)
    segs, links = _connect([a, b])
    elbows = [s for s in segs if s.class_name == "elbow"]
    supported = [lk for lk in links if lk.type == "elbow" and lk.status == "supported"]
    assert len(elbows) == 1
    assert len(supported) == 1
    assert elbows[0].mesh_mode == "torus"
    assert elbows[0].bend_radius_m is not None
    assert abs(supported[0].angle_deg - 90.0) < 5.0
    ids = {a.logical_id, b.logical_id, elbows[0].logical_id}
    assert len(ids) == 1


def test_forty_five_degree_close_ends_resolve_as_elbow():
    d = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0])
    a = _pipe("P0001-S01", (0.0, 0.0, 0.0), (1, 0, 0), 1.0)
    start = np.array([1.0, 0.0, 0.0]) + 0.12 * d
    b = _pipe("P0002-S01", start, d, 1.0)
    segs, links = _connect([a, b])
    supported = [lk for lk in links if lk.type == "elbow" and lk.status == "supported"]
    elbows = [s for s in segs if s.class_name == "elbow"]
    assert len(elbows) == 1
    assert len(supported) == 1
    assert abs(supported[0].angle_deg - 45.0) < 8.0
    assert a.logical_id == b.logical_id == elbows[0].logical_id


def test_side_branch_resolves_as_supported_tee():
    header = _pipe("P0001-S01", (0.0, 0.0, 0.0), (1, 0, 0), 2.0, 0.10)
    branch = _pipe("P0002-S01", (1.0, 0.14, 0.0), (0, 1, 0), 1.0, 0.08)
    segs, links = _connect([header, branch])
    supported = [lk for lk in links if lk.type == "branch" and lk.status == "supported"]
    elbows = [s for s in segs if s.class_name == "elbow"]
    assert elbows == []
    assert len(supported) == 1
    assert set(supported[0].segment_ids) == {"P0001-S01", "P0002-S01"}
    # 三通不合并逻辑号
    assert header.logical_id != branch.logical_id


def test_parallel_distinct_lines_do_not_get_a_false_elbow():
    a = _pipe("P0001-S01", (0.0, 0.0, 0.0), (1, 0, 0), 1.0)
    b = _pipe("P0002-S01", (0.0, 0.30, 0.0), (1, 0, 0), 1.0)
    segs, links = _connect([a, b])
    assert [s for s in segs if s.class_name == "elbow"] == []
    assert [lk for lk in links if lk.type == "elbow" and lk.status == "supported"] == []
    assert a.logical_id != b.logical_id


def test_ends_too_far_stay_unresolved_or_unlinked():
    a = _pipe("P0001-S01", (0.0, 0.0, 0.0), (1, 0, 0), 1.0)
    b = _pipe("P0002-S01", (1.0, 0.85, 0.0), (0, 1, 0), 1.0)
    segs, links = _connect([a, b])
    assert [s for s in segs if s.class_name == "elbow"] == []
    assert [lk for lk in links if lk.status == "supported"] == []


def test_radius_mismatch_on_a_corner_stays_unresolved():
    a = _pipe("P0001-S01", (0.0, 0.0, 0.0), (1, 0, 0), 1.0, 0.08)
    b = _pipe("P0002-S01", (1.0, 0.16, 0.0), (0, 1, 0), 1.0, 0.25)
    segs, links = _connect([a, b])
    assert [s for s in segs if s.class_name == "elbow"] == []
    assert [lk for lk in links if lk.type == "elbow" and lk.status == "supported"] == []
    unresolved = [lk for lk in links if "unresolved" in lk.type or lk.status == "unresolved"]
    assert unresolved


def _annulus_points(axis_point, direction, s0, s1, radius, n=80, rng=None, noise=0.003):
    rng = np.random.default_rng(0) if rng is None else rng
    direction = np.array(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    # 任意正交标架
    ref = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(direction, ref)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    s = rng.uniform(s0, s1, size=n)
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n)
    rad = radius + rng.normal(0.0, noise, size=n)
    pts = (
        np.asarray(axis_point, dtype=np.float64)
        + s[:, None] * direction
        + rad[:, None] * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    )
    return pts


def _torus_shell_points(center, bend_r, shell, normal, start_radial, angle_rad, n=120, rng=None, noise=0.003):
    rng = np.random.default_rng(1) if rng is None else rng
    normal = np.array(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    start = np.array(start_radial, dtype=np.float64)
    start = start / np.linalg.norm(start)
    tangent = np.cross(normal, start)
    tangent = tangent / np.linalg.norm(tangent)
    phi = rng.uniform(0.05 * angle_rad, 0.95 * angle_rad, size=n)
    psi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    rad = shell + rng.normal(0.0, noise, size=n)
    ring = (
        np.cos(phi)[:, None] * start
        + np.sin(phi)[:, None] * tangent
    )
    # 圆环法向（指向弯心）与副法向
    binormal = normal
    pts = (
        np.asarray(center, dtype=np.float64)
        + bend_r * ring
        + rad[:, None] * (np.cos(psi)[:, None] * ring + np.sin(psi)[:, None] * binormal)
    )
    return pts


def _tilted_ninety_pair():
    """无限长轴线异面约 0.36 m，真实管端是 90°、空隙约 0.71 m。中位半径量级。"""
    r = 0.10
    # 真轴：A 沿 +X 到 (12,0,0)；B 从 (12.5, 0.5, 0) 沿 +Y。交点 (12.5, 0, 0)。
    a_true_p = np.array([0.0, 0.0, 0.0])
    a_true_d = np.array([1.0, 0.0, 0.0])
    b_true_p = np.array([12.5, 0.5, 0.0])
    b_true_d = np.array([0.0, 1.0, 0.0])
    # 存盘轴线给 A 加约 1.7° 的 Z 向倾斜，远端抬高，异面约 0.36 m。
    a_stored_d = np.array([12.0, 0.0, 0.35])
    a_stored_d = a_stored_d / np.linalg.norm(a_stored_d)
    a = _pipe("P0001-S01", (0.0, 0.0, 0.0), a_stored_d, 12.0, r)
    b = _pipe("P0002-S01", tuple(b_true_p), b_true_d, 12.0, r)
    # 标准 1.5D、90° 圆环
    center = np.array([12.2, 0.3, 0.0])
    bend_r = 1.5 * 2 * r
    # 端点附近约 1 m 的真管壳点（精炼用）
    pipe_pts = np.vstack(
        [
            _annulus_points(a_true_p, a_true_d, 11.0, 12.0, r, n=200, rng=np.random.default_rng(2)),
            _annulus_points(b_true_p, b_true_d, 0.0, 1.0, r, n=200, rng=np.random.default_rng(3)),
        ]
    )
    torus_pts = _torus_shell_points(
        center, bend_r, r, np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]), np.pi / 2, n=180, rng=np.random.default_rng(4)
    )
    return a, b, pipe_pts, torus_pts


def _tilted_forty_five_pair():
    """无限长轴线异面约 0.3 m，真实管端是 45°、空隙约 0.6 m。"""
    r = 0.10
    d = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0])
    # 交点 (8.0, 0, 0)；A 沿 +X 到 (7.6, 0, 0)；B 从交点沿 45° 走出 0.42 m。
    a_true_p = np.array([0.0, 0.0, 0.0])
    a_true_d = np.array([1.0, 0.0, 0.0])
    gap = 0.42
    b_true_p = np.array([8.0, 0.0, 0.0]) + gap * d
    a = _pipe("P0001-S01", (0.0, 0.0, 0.0), (8.0, 0.0, 0.30), 8.0, r)  # 倾斜约 2.1°
    b = _pipe("P0002-S01", tuple(b_true_p), d, 8.0, r)
    # 1.5D、45°：切长 = 0.30 * tan(22.5°) ≈ 0.124，圆心在转向内侧。
    bend_r = 1.5 * 2 * r
    back = bend_r * np.tan(np.radians(22.5))
    corner = np.array([8.0, 0.0, 0.0])
    center = corner + np.array([-back, bend_r, 0.0])  # 与既有几何弯头一致：圆心在管身扇形内
    start_radial = unit_local(np.array([8.0 - back, 0.0, 0.0]) - center)
    pipe_pts = np.vstack(
        [
            _annulus_points(a_true_p, a_true_d, 7.0, 7.6, r, n=200, rng=np.random.default_rng(5)),
            _annulus_points(b_true_p, d, 0.0, 1.0, r, n=200, rng=np.random.default_rng(6)),
        ]
    )
    torus_pts = _torus_shell_points(
        center, bend_r, r, np.array([0.0, 0.0, 1.0]), start_radial, np.radians(45.0), n=180, rng=np.random.default_rng(7)
    )
    return a, b, pipe_pts, torus_pts


def unit_local(v):
    n = np.linalg.norm(v)
    return v / n


def _assert_unrefined_skew(a, b, lo=0.2, hi=0.5):
    from pipeextract.elbows import _axis_meeting

    meet = _axis_meeting(a, b)
    assert meet["ok"]
    assert lo <= meet["skew_m"] <= hi, f"expected unrefined skew in [{lo}, {hi}], got {meet['skew_m']:.3f}"


def test_tilted_long_cylinders_with_supported_ninety_gap_resolve():
    a, b, pipe_pts, torus_pts = _tilted_ninety_pair()
    _assert_unrefined_skew(a, b, 0.2, 0.5)
    segs, links = _connect([a, b], xyz=np.vstack([pipe_pts, torus_pts]))
    elbows = [s for s in segs if s.class_name == "elbow"]
    supported = [lk for lk in links if lk.type == "elbow" and lk.status == "supported"]
    assert len(elbows) == 1
    assert len(supported) == 1
    assert elbows[0].mesh_mode == "torus"
    assert abs(supported[0].angle_deg - 90.0) < 15.0
    assert a.logical_id == b.logical_id == elbows[0].logical_id


def test_tilted_long_cylinders_with_supported_forty_five_gap_resolve():
    a, b, pipe_pts, torus_pts = _tilted_forty_five_pair()
    _assert_unrefined_skew(a, b, 0.2, 0.55)
    segs, links = _connect([a, b], xyz=np.vstack([pipe_pts, torus_pts]))
    elbows = [s for s in segs if s.class_name == "elbow"]
    supported = [lk for lk in links if lk.type == "elbow" and lk.status == "supported"]
    assert len(elbows) == 1
    assert len(supported) == 1
    assert abs(supported[0].angle_deg - 45.0) < 15.0
    assert a.logical_id == b.logical_id == elbows[0].logical_id


def test_tilted_ninety_empty_gap_stays_unresolved():
    a, b, pipe_pts, _torus = _tilted_ninety_pair()
    _assert_unrefined_skew(a, b, 0.2, 0.5)
    segs, links = _connect([a, b], xyz=pipe_pts)
    assert [s for s in segs if s.class_name == "elbow"] == []
    assert [lk for lk in links if lk.type == "elbow" and lk.status == "supported"] == []
    assert a.logical_id != b.logical_id

"""大点云上的壳体延伸和共轴工艺管延长。"""

from __future__ import annotations

import numpy as np

from pipeextract.config import Params, params_for_post_extend_merge, uses_incore_cleanup
from pipeextract.extract import extend_large_shells, extend_pipes
from pipeextract.merge import can_merge, merge_segments
from pipeextract.models import Segment


def _seg(
    class_name: str,
    point,
    direction,
    length: float,
    radius: float,
    status: str = "accepted",
    inliers: int = 400,
) -> Segment:
    direction = np.array(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    return Segment(
        class_name=class_name,
        status=status,
        shell_radius_m=radius,
        axis_point=np.array(point, dtype=np.float64),
        direction=direction,
        s_min=0.0,
        s_max=length,
        rms_m=0.008,
        p95_m=0.02,
        angular_coverage=0.85,
        angular_bins=36,
        angular_bins_hit=30,
        angle_mask=np.ones(36, dtype=bool),
        longitudinal_coverage=0.9,
        inlier_count=inliers,
    )


def _cylinder_points(axis, direction, radius, s0, s1, n=2400, jitter=0.004, seed=0):
    rng = np.random.default_rng(seed)
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    axis = np.asarray(axis, dtype=np.float64)
    # orthonormal frame
    ref = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(direction, ref)
    u = u / np.linalg.norm(u)
    v = np.cross(direction, u)
    s = rng.uniform(s0, s1, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    rad = radius + rng.normal(0, jitter, n)
    pts = axis + np.outer(s, direction) + np.outer(rad * np.cos(ang), u) + np.outer(rad * np.sin(ang), v)
    return pts


def test_incore_cleanup_covers_26_million_point_crop():
    params = Params()
    assert uses_incore_cleanup(2_500_001, params)
    assert uses_incore_cleanup(26_139_227, params)
    assert not uses_incore_cleanup(params.incore_cleanup_points + 1, params)


def test_short_shell_seed_extends_to_full_height():
    # 短切片种子，点沿 8 m 高度都有壳。以前超过 250 万点会跳过延伸。
    xyz = _cylinder_points((0, 0, 0), (0, 0, 1), 1.2, 0.0, 8.0, n=8000, seed=3)
    seed = _seg("large_vertical_cylinder", (0, 0, 2.0), (0, 0, 1), 0.8, 1.2)
    out = extend_large_shells([seed], xyz, Params())
    shells = [s for s in out if s.class_name == "large_vertical_cylinder"]
    assert len(shells) == 1
    assert shells[0].length_m > 7.0


def test_short_pipe_seed_extends_along_axis():
    direction = np.array([-0.618, 0.786, 0.0])
    direction = direction / np.linalg.norm(direction)
    xyz = _cylinder_points((0, 0, 0), direction, 0.08, 0.0, 4.2, n=5000, seed=4)
    # 种子只覆盖中间约 0.8 m，模拟复核窗口截断。
    seed = _seg("pipe", direction * 1.6, direction, 0.8, 0.08)
    out = extend_pipes([seed], xyz, Params())
    pipes = [s for s in out if s.class_name == "pipe"]
    assert len(pipes) == 1
    assert pipes[0].length_m > 3.5
    assert pipes[0].status == "accepted"


def test_parallel_pipes_extend_separately():
    direction = np.array([0.0, 1.0, 0.0])
    # 轴线距 0.30 m，约为半径之和的两倍，是并排管。
    a_pts = _cylinder_points((0, 0, 0), direction, 0.08, 0.0, 4.0, n=4000, seed=5)
    b_pts = _cylinder_points((0.30, 0, 0), direction, 0.08, 0.0, 4.0, n=4000, seed=6)
    xyz = np.vstack((a_pts, b_pts))
    seeds = [
        _seg("pipe", (0.0, 1.5, 0.0), direction, 0.7, 0.08),
        _seg("pipe", (0.30, 1.5, 0.0), direction, 0.7, 0.08),
    ]
    params = Params()
    assert not can_merge(seeds[0], seeds[1], params)
    out = extend_pipes(seeds, xyz, params)
    out = merge_segments(out, params)
    pipes = [s for s in out if s.class_name == "pipe"]
    assert len(pipes) == 2
    assert all(s.length_m > 3.3 for s in pipes)
    # 两条轴线仍保持约 0.30 m 的横向间距
    w = direction / np.linalg.norm(direction)
    mid = [s.axis_point + w * (0.5 * s.length_m) for s in pipes]
    delta = mid[1] - mid[0]
    lat = float(np.linalg.norm(delta - w * np.dot(delta, w)))
    assert 0.22 < lat < 0.38


def test_coaxial_half_metre_gap_becomes_one_pipe():
    direction = np.array([0.0, 1.0, 0.0])
    # 0–1.0 m 和 1.5–2.5 m，空隙 0.5 m，小于 logical_gap_m=1.0
    first = _cylinder_points((0, 0, 0), direction, 0.08, 0.0, 1.0, n=2000, seed=7)
    second = _cylinder_points((0, 0, 0), direction, 0.08, 1.5, 2.5, n=2000, seed=8)
    xyz = np.vstack((first, second))
    seed = _seg("pipe", (0.0, 0.1, 0.0), direction, 0.8, 0.08)
    out = extend_pipes([seed], xyz, Params())
    pipes = [s for s in out if s.class_name == "pipe"]
    assert len(pipes) == 1
    assert pipes[0].length_m > 2.2


def test_coaxial_two_metre_gap_stays_split():
    direction = np.array([0.0, 1.0, 0.0])
    first = _cylinder_points((0, 0, 0), direction, 0.08, 0.0, 1.0, n=2000, seed=9)
    second = _cylinder_points((0, 0, 0), direction, 0.08, 3.0, 4.0, n=2000, seed=10)
    xyz = np.vstack((first, second))
    seed = _seg("pipe", (0.0, 0.1, 0.0), direction, 0.8, 0.08)
    params = Params()
    out = extend_pipes([seed], xyz, params)
    pipes = [s for s in out if s.class_name == "pipe"]
    assert len(pipes) == 2
    assert all(s.length_m < 1.3 for s in pipes)
    assert not can_merge(pipes[0], pipes[1], params)



def _stray_cylinder_points(axis, direction, radius, positions, per_hit=3, jitter=0.003, seed=0):
    rng = np.random.default_rng(seed)
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    axis = np.asarray(axis, dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(direction, ref)
    u = u / np.linalg.norm(u)
    v = np.cross(direction, u)
    pts = []
    for s in positions:
        ang = rng.uniform(0, 2 * np.pi, per_hit)
        rad = radius + rng.normal(0, jitter, per_hit)
        ss = np.full(per_hit, float(s)) + rng.normal(0, 0.01, per_hit)
        pts.append(axis + np.outer(ss, direction) + np.outer(rad * np.cos(ang), u) + np.outer(rad * np.sin(ang), v))
    return np.vstack(pts)


def test_pipe_extension_stops_at_sparse_stretch():
    # 密实支撑约 2.2 m，之后只有每隔约 0.7 m 的稀疏内点。旧逻辑会沿 logical_gap 一路拉长。
    direction = np.array([0.0, 1.0, 0.0])
    dense = _cylinder_points((0, 0, 0), direction, 0.08, 0.0, 2.2, n=4000, seed=11)
    stray = _stray_cylinder_points((0, 0, 0), direction, 0.08, np.arange(2.6, 12.0, 0.7), per_hit=3, seed=12)
    xyz = np.vstack((dense, stray))
    seed = _seg("pipe", (0.0, 0.3, 0.0), direction, 0.8, 0.08)
    out = extend_pipes([seed], xyz, Params())
    pipes = [s for s in out if s.class_name == "pipe"]
    assert pipes
    assert max(s.length_m for s in pipes) > 1.8
    assert all(s.length_m < 2.8 for s in pipes)


def test_shell_does_not_jump_six_metre_void():
    # 两段密实壳中间空约 6 m。extend 不得并成一根拉到 12 m 的包络。
    xyz = np.vstack(
        (
            _cylinder_points((0, 0, 0), (0, 0, 1), 1.2, 0.0, 3.0, n=6000, seed=13),
            _cylinder_points((0, 0, 0), (0, 0, 1), 1.2, 9.0, 12.0, n=6000, seed=14),
        )
    )
    seed = _seg("large_vertical_cylinder", (0, 0, 0.5), (0, 0, 1), 0.8, 1.2)
    params = Params()
    out = extend_large_shells([seed], xyz, params)
    shells = [s for s in out if s.class_name == "large_vertical_cylinder"]
    assert shells
    assert all(s.length_m < 4.0 for s in shells)
    assert max(s.length_m for s in shells) > 2.0
    # 延伸后的合并也不能用 6 m 叠合空隙把空段并回去。
    merged = merge_segments(out, params_for_post_extend_merge(params))
    shells = [s for s in merged if s.class_name == "large_vertical_cylinder"]
    assert len(shells) >= 2
    assert all(s.length_m < 4.0 for s in shells)


def test_large_radius_shell_does_not_walk_sparse_clutter():
    # r=1.8 m 时占用下限约 180 点/0.20 m 窗。稀疏壳面杂点不得爬到 12 m 外的裁区边界。
    radius = 1.8
    dense = _cylinder_points((0, 0, 0), (0, 0, 1), radius, 0.0, 1.6, n=12000, seed=21)
    # 约每窗 25 个点，超过旧的 8 点下限，但低于按圆周放大后的阈值。
    stray_s = np.linspace(2.0, 14.0, 40)
    stray = _stray_cylinder_points((0, 0, 0), (0, 0, 1), radius, stray_s, per_hit=12, seed=22)
    xyz = np.vstack((dense, stray))
    seed = _seg("large_vertical_cylinder", (0, 0, 0.2), (0, 0, 1), 0.8, radius)
    out = extend_large_shells([seed], xyz, Params())
    shells = [s for s in out if s.class_name == "large_vertical_cylinder"]
    assert shells
    assert max(s.length_m for s in shells) > 1.0
    assert all(s.length_m < 3.0 for s in shells)


def test_small_radius_dense_pipe_still_grows_with_scaled_occupancy():
    # 与 test_short_pipe_seed_extends_along_axis 相同意图，确认半径缩放没有抬高小管阈值。
    direction = np.array([0.0, 1.0, 0.0])
    xyz = _cylinder_points((0, 0, 0), direction, 0.08, 0.0, 4.0, n=5000, seed=23)
    seed = _seg("pipe", (0.0, 1.4, 0.0), direction, 0.8, 0.08)
    out = extend_pipes([seed], xyz, Params())
    pipes = [s for s in out if s.class_name == "pipe"]
    assert len(pipes) == 1
    assert pipes[0].length_m > 3.4

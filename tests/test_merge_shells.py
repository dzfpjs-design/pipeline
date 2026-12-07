"""同一大壳体的共轴分层切片应合并为一段，且不得改成工艺管。"""

from __future__ import annotations

import numpy as np

from pipeextract.config import Params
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
        angular_coverage=0.7,
        angular_bins=36,
        angular_bins_hit=25,
        angle_mask=np.ones(36, dtype=bool),
        longitudinal_coverage=0.8,
        inlier_count=inliers,
    )


def test_stacked_large_vertical_slices_merge_into_one_shell():
    # 模拟上次裁区里半径约 1.88 m、平面位置几乎相同、沿高程切开的壳体。
    xy = (346576.49, 3587676.47)
    slices = [
        _seg("large_vertical_cylinder", (*xy, 48.50), (0, 0, 1), 0.56, 1.879, "accepted"),
        _seg("large_vertical_cylinder", (*xy, 50.95), (0, 0, 1), 1.25, 1.879, "review"),
        _seg("large_vertical_cylinder", (*xy, 54.31), (0, 0, 1), 0.88, 1.879, "accepted"),
        _seg("large_vertical_cylinder", (*xy, 56.40), (0, 0, 1), 0.70, 1.870, "accepted"),
    ]
    # 与观测到的切片类似，相邻空隙约 1.9–2.1 m，超过工艺管的 merge_gap_m=0.16
    assert can_merge(slices[0], slices[1], Params())
    merged = merge_segments(slices, Params())
    shells = [s for s in merged if s.class_name == "large_vertical_cylinder"]
    pipes = [s for s in merged if s.class_name == "pipe"]
    assert pipes == []
    assert len(shells) == 1, [ (s.length_m, s.status, s.axis_point.tolist()) for s in shells ]
    shell = shells[0]
    assert shell.class_name == "large_vertical_cylinder"
    assert shell.status == "accepted"
    # 包络应从约 48.50 到 56.40+0.70=57.10，长度约 8.6 m
    assert shell.length_m > 8.0
    assert abs(shell.shell_radius_m - 1.879) < 0.05
    assert "工艺管" in shell.notes and "不是工艺管" in shell.notes


def test_side_by_side_large_shells_stay_separate():
    a = _seg("large_vertical_cylinder", (0.0, 0.0, 0.0), (0, 0, 1), 4.0, 1.2)
    # 中心距 3 m，约为半径之和，是并排的两个壳体，不应合并
    b = _seg("large_vertical_cylinder", (3.0, 0.0, 0.5), (0, 0, 1), 4.0, 1.2)
    assert not can_merge(a, b, Params())
    merged = merge_segments([a, b], Params())
    assert len(merged) == 2


def test_gapped_process_pipes_are_not_merged_by_shell_rule():
    a = _seg("pipe", (0.0, 0.0, 0.0), (0, 1, 0), 1.0, 0.08)
    b = _seg("pipe", (0.0, 3.0, 0.0), (0, 1, 0), 1.0, 0.08)
    params = Params()
    assert not can_merge(a, b, params)
    merged = merge_segments([a, b], params)
    assert len(merged) == 2
    assert all(s.class_name == "pipe" for s in merged)



def test_coaxial_process_pipes_within_logical_gap_merge():
    a = _seg("pipe", (0.0, 0.0, 0.0), (0, 1, 0), 1.0, 0.08)
    # 空隙 0.5 m：在 merge_gap_m=0.16 之外，但不超过 logical_gap_m=1.0
    b = _seg("pipe", (0.0, 1.5, 0.0), (0, 1, 0), 1.0, 0.08)
    params = Params()
    assert can_merge(a, b, params)
    merged = merge_segments([a, b], params)
    pipes = [s for s in merged if s.class_name == "pipe"]
    assert len(pipes) == 1
    assert pipes[0].length_m > 2.2


def test_parallel_process_pipes_do_not_merge():
    a = _seg("pipe", (0.0, 0.0, 0.0), (0, 1, 0), 2.0, 0.08)
    b = _seg("pipe", (0.30, 0.0, 0.0), (0, 1, 0), 2.0, 0.08)
    params = Params()
    assert not can_merge(a, b, params)
    assert len(merge_segments([a, b], params)) == 2


def test_stacked_large_cylinder_and_vertical_shell_merge():
    xy = (346576.49, 3587676.47)
    a = _seg("large_vertical_cylinder", (*xy, 48.50), (0, 0, 1), 0.80, 1.88)
    b = _seg("large_cylinder", (*xy, 51.20), (0, 0, 1), 0.90, 1.87)
    params = Params()
    assert can_merge(a, b, params)
    merged = merge_segments([a, b], params)
    shells = [s for s in merged if s.class_name in ("large_vertical_cylinder", "large_cylinder")]
    assert len(shells) == 1
    assert shells[0].class_name == "large_vertical_cylinder"
    assert shells[0].length_m > 3.5

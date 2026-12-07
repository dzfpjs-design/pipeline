"""轨迹插值与点选追踪。合成管用来锁行为，不是现场精度。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeextract.posl import Trajectory, load_posl
from pipeextract.trace import TraceParams, trace_box, trace_seed
from tests.synthetic import cylinder_points


def _write_posl(path: Path, times, east, north, height) -> None:
    lines = ["GPSTime(sec) Latitude(deg) Longitude(deg) H_Ell(m) Roll(deg) Pitch(deg) Heading(deg) Easting(m) Northing(m) Height(m)"]
    for t, e, n, h in zip(times, east, north, height):
        lines.append(f"{t:.6f} 0 0 {h:.3f} 0 0 0 {e:.3f} {n:.3f} {h:.3f}")
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")


def test_posl_interpolates_with_zero_offset(tmp_path: Path):
    path = tmp_path / "traj.PosL"
    _write_posl(path, [10.0, 12.0, 14.0], [0.0, 2.0, 4.0], [5.0, 5.0, 7.0], [1.0, 1.0, 3.0])
    traj = load_posl(path)
    pos, valid = traj.interpolate(np.array([11.0, 9.0, 15.0]))
    assert valid.tolist() == [True, False, False]
    assert np.allclose(pos[0], [1.0, 5.0, 1.0])


def test_seed_follows_a_hollow_pipe_and_records_a_gap():
    left = cylinder_points([0, 0, 0], [0, 1, 0], 0.08, 0.8, spacing=0.02)
    right = cylinder_points([0, 1.15, 0], [0, 1, 0], 0.08, 0.8, spacing=0.02)
    xyz = np.concatenate((left, right))
    result = trace_seed(xyz, np.array([0.08, 0.2, 0.0]), params=TraceParams(max_gap_m=0.5))
    assert result.ok, result.message
    seg = result.segments[0]
    assert seg.class_name == "pipe"
    assert 0.05 < seg.shell_radius_m < 0.12
    assert seg.length_m > 1.2
    assert result.gaps_m, "遮挡间隙应被记下"


def test_floor_and_solid_bar_are_rejected():
    rng = np.random.default_rng(1)
    floor = np.column_stack((rng.uniform(-1, 1, 800), rng.uniform(-1, 1, 800), np.zeros(800)))
    floor_result = trace_seed(floor, np.array([0.0, 0.0, 0.0]))
    assert not floor_result.ok
    along = np.linspace(0, 1.2, 40)
    theta = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    radial = np.linspace(0.0, 0.07, 6)
    solid = []
    for s in along:
        for r in radial:
            for ang in theta:
                solid.append([r * np.cos(ang), s, r * np.sin(ang)])
    solid_result = trace_seed(np.asarray(solid), np.array([0.05, 0.4, 0.0]))
    assert not solid_result.ok


def test_facing_scanner_accepts_the_near_wall():
    pipe = cylinder_points([0, 0, 0], [0, 0, 1], 0.1, 1.2, spacing=0.025)
    # 扫描仪在 +X，时间与点一一对应，仪器位置固定
    times = np.linspace(0, 1, len(pipe))
    traj = Trajectory(time_s=np.array([0.0, 1.0]), position_m=np.array([[2.0, 0.0, 0.6], [2.0, 0.0, 0.6]]))
    result = trace_seed(pipe, np.array([0.1, 0.0, 0.4]), times=times, trajectory=traj)
    assert result.ok, result.message
    assert result.segments[0].length_m > 0.6


def test_box_does_not_merge_parallel_pipes():
    a = cylinder_points([0, 0, 0], [0, 1, 0], 0.06, 1.0, spacing=0.02)
    b = cylinder_points([0.4, 0, 0], [0, 1, 0], 0.06, 1.0, spacing=0.02)
    xyz = np.concatenate((a, b))
    result = trace_box(xyz, (-0.3, -0.1, -0.3, 0.8, 1.1, 0.3), max_pipes=4)
    assert result.ok, result.message
    assert len(result.segments) >= 2

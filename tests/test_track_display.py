"""轨迹显示：按时段断开、不裁高程、深度遮挡。不改世界坐标。"""

from __future__ import annotations

import numpy as np

from pipeextract.guided import project_points, splat_nearest
from pipeextract.posl import Trajectory, occupied_intervals, track_for_cloud


def _track(times, xyz) -> Trajectory:
    return Trajectory(time_s=np.asarray(times, dtype=np.float64), position_m=np.asarray(xyz, dtype=np.float64))


def test_intervals_do_not_bridge_a_gap():
    times = np.concatenate([np.arange(0.0, 2.0, 0.1), np.arange(10.0, 12.0, 0.1)])
    intervals = occupied_intervals(times, gap_s=1.0)
    assert len(intervals) == 2
    assert intervals[0][1] < 3
    assert intervals[1][0] > 9


def test_slice_uses_return_time_and_keeps_instrument_height():
    # 两段采集。仪器比回波高 2 米。切片只盖住第一段回波。
    cloud_t = np.concatenate([np.arange(0.0, 2.0, 0.05), np.arange(20.0, 22.0, 0.05)])
    cloud = np.zeros((len(cloud_t), 3))
    cloud[:40, 2] = 10.0
    cloud[40:, 2] = 40.0
    track_t = np.arange(0.0, 30.0, 0.05)
    track = np.zeros((len(track_t), 3))
    track[:, 0] = track_t
    track[:, 2] = np.where(track_t < 10, 12.0, 42.0)
    lines = track_for_cloud(_track(track_t, track), cloud, cloud_t, z_center=10.0, z_half=0.5)
    assert lines
    shown = np.concatenate(lines)
    assert shown[:, 2].min() > 11.0
    assert shown[:, 2].max() < 13.0
    assert shown[:, 0].max() < 3.0
    # 没有把第二段楼层连过来
    assert all(np.diff(line[:, 0]).max() < 0.2 for line in lines)


def test_gap_between_two_las_is_not_drawn():
    track_t = np.arange(0.0, 40.0, 0.05)
    track = np.column_stack((track_t, np.zeros(len(track_t)), np.full(len(track_t), 5.0)))
    cloud_a_t = np.arange(0.0, 3.0, 0.05)
    cloud_a = np.column_stack((np.zeros(len(cloud_a_t)), np.zeros(len(cloud_a_t)), np.full(len(cloud_a_t), 4.0)))
    lines = track_for_cloud(_track(track_t, track), cloud_a, cloud_a_t, z_center=4.0, z_half=2.0)
    shown = np.concatenate(lines)
    assert shown[:, 0].max() < 4.0
    assert shown[:, 0].min() > -0.2
    # 坐标就是原来的仪器位置
    assert np.allclose(shown[:, 2], 5.0)


def test_unmatched_track_is_empty_and_unshifted():
    track_t = np.arange(0.0, 2.0, 0.05)
    original = np.column_stack((np.arange(len(track_t)), np.zeros(len(track_t)), np.ones(len(track_t)) * 8))
    trajectory = _track(track_t, original)
    cloud_t = np.arange(5000.0, 5001.0, 0.05)
    cloud = np.zeros((len(cloud_t), 3))
    cloud[:, 2] = 1.0
    lines = track_for_cloud(trajectory, cloud, cloud_t, z_center=1.0, z_half=1.0)
    assert lines == []
    assert np.allclose(trajectory.position_m, original)


def test_full_overview_breaks_a_time_gap():
    track_t = np.concatenate([np.arange(0.0, 1.0, 0.05), np.arange(10.0, 11.0, 0.05)])
    track = np.column_stack((track_t, np.zeros(len(track_t)), np.zeros(len(track_t))))
    cloud_t = track_t.copy()
    cloud = np.column_stack((np.zeros(len(cloud_t)), np.zeros(len(cloud_t)), np.zeros(len(cloud_t))))
    lines = track_for_cloud(_track(track_t, track), cloud, cloud_t, 0.0, 1.0, full=True)
    assert len(lines) == 2
    jump = np.linalg.norm(lines[1][0] - lines[0][-1])
    assert jump > 5.0


def test_nearer_point_occludes_the_far_one():
    # pitch=0 时深度就是 Z，Z 更大更靠近观察者。两点投到同一像素。
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    px, py, depth = project_points(points, np.zeros(3), 0.0, 0.0, 10.0, 80, 80, np.zeros(2))
    assert abs(px[0] - px[1]) < 1e-6
    assert abs(py[0] - py[1]) < 1e-6
    assert depth[1] > depth[0]
    color = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
    image = splat_nearest(px, py, depth, color, 80, 80)
    pixel = image[int(round(py[0])), int(round(px[0]))]
    assert tuple(pixel.tolist()) == (0, 0, 255)


def test_track_behind_cloud_does_not_cover_it():
    cloud = np.array([[0.0, 0.0, 2.0]])
    track = np.array([[0.0, 0.0, 0.0]])
    px, py, depth = project_points(np.vstack((cloud, track)), np.zeros(3), 0.0, 0.0, 10.0, 40, 40, np.zeros(2))
    color = np.array([[10, 10, 10], [30, 90, 200]], dtype=np.uint8)
    image = splat_nearest(px, py, depth, color, 40, 40)
    pixel = image[int(round(py[0])), int(round(px[0]))]
    assert tuple(pixel.tolist()) == (10, 10, 10)

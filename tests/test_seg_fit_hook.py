"""分割结果接到圆柱拟合：pipe 点拟合，tank 不走罐体工具，不确定段进待人工。"""

from __future__ import annotations

import numpy as np

from pipeextract.config import Params
from pipeextract.seg.classes import PSNET5_CLASS_TO_ID
from pipeextract.seg.fit_hook import segments_from_prediction


def _cylinder_points(axis_point, direction, radius, length, n=800, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    # 与 Z 不完全平行的正交基底
    helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(direction, helper)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    s = rng.uniform(0.0, length, size=n)
    ang = rng.uniform(0.0, 2 * np.pi, size=n)
    # 约 270 度可见弧，类似手持扫描
    ang = ang[ang < 1.75 * np.pi]
    s = s[: len(ang)]
    noise = rng.normal(0.0, 0.003, size=(len(ang), 3))
    pts = (
        np.asarray(axis_point, dtype=np.float64)
        + s[:, None] * direction
        + (radius * np.cos(ang))[:, None] * u
        + (radius * np.sin(ang))[:, None] * v
        + noise
    )
    return pts


def _box_points(center, size, n=400, seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # 表面点
    pts = rng.uniform(-0.5, 0.5, size=(n, 3)) * np.asarray(size)
    # 推到六个面上
    axis = rng.integers(0, 3, size=n)
    sign = rng.choice([-1.0, 1.0], size=n)
    for i in range(n):
        pts[i, axis[i]] = sign[i] * 0.5 * size[axis[i]]
    return np.asarray(center, dtype=np.float64) + pts


def test_pipe_points_go_to_cylinder_fit():
    pipe = _cylinder_points((0, 0, 0), (0, 1, 0), 0.08, 1.6, n=1200, seed=2)
    labels = np.full(len(pipe), PSNET5_CLASS_TO_ID["pipe"], dtype=np.int32)
    conf = np.full(len(pipe), 0.92, dtype=np.float64)
    segs, _fails, info = segments_from_prediction(pipe, labels, conf, params=Params(), conf_threshold=0.55)
    pipes = [s for s in segs if s.class_name == "pipe"]
    assert pipes, ([(s.class_name, s.status, s.reason, s.length_m) for s in segs], info)
    assert any(s.status in ("accepted", "review") for s in pipes)
    assert info["high_pipe"]["n_points"] == len(pipe)
    assert all("罐体提取" not in (s.notes or "") for s in segs)


def test_low_confidence_pipe_is_review_only():
    pipe = _cylinder_points((0, 0, 0), (1, 0, 0), 0.10, 1.4, n=1000, seed=3)
    labels = np.full(len(pipe), PSNET5_CLASS_TO_ID["pipe"], dtype=np.int32)
    conf = np.full(len(pipe), 0.30, dtype=np.float64)
    segs, _fails, info = segments_from_prediction(pipe, labels, conf, params=Params(), conf_threshold=0.55)
    assert info["low_pipe"]["n_points"] == len(pipe)
    pipe_segs = [s for s in segs if s.class_name == "pipe"]
    assert pipe_segs
    assert all(s.status == "review" for s in pipe_segs)
    assert all(s.reason == "model_uncertain_pipe" for s in pipe_segs)


def test_tank_is_review_and_not_a_tank_tool():
    tank = _box_points((0, 0, 0), (1.2, 1.2, 2.0), n=600, seed=4)
    # 加点圆柱壳让 PCA 有长度
    shell = _cylinder_points((0, 0, 0), (0, 0, 1), 0.6, 2.0, n=500, seed=5)
    xyz = np.vstack([tank, shell])
    labels = np.full(len(xyz), PSNET5_CLASS_TO_ID["tank"], dtype=np.int32)
    conf = np.full(len(xyz), 0.88, dtype=np.float64)
    segs, _fails, info = segments_from_prediction(xyz, labels, conf, params=Params())
    assert info["by_class"]["tank"]["fit_cylinder"] is False
    assert segs, "tank 应进入待人工清单"
    assert all(s.status == "review" for s in segs)
    assert all(s.class_name == "tank_candidate" for s in segs)
    assert all(s.reason == "model_tank_review" for s in segs)
    assert all("不是罐体提取" in s.notes for s in segs)
    # 不得升为已接受工艺管
    assert not any(s.class_name == "pipe" and s.status == "accepted" for s in segs)


def test_ibeam_goes_to_beam_review():
    # 细长方盒模拟工字钢/矩形梁
    beam = _box_points((0, 0, 0), (2.0, 0.15, 0.25), n=500, seed=6)
    labels = np.full(len(beam), PSNET5_CLASS_TO_ID["ibeam"], dtype=np.int32)
    conf = np.full(len(beam), 0.8, dtype=np.float64)
    segs, _fails, info = segments_from_prediction(beam, labels, conf, params=Params())
    assert info["by_class"]["ibeam"]["pipeextract_class"] == "beam_or_column"
    assert segs
    assert all(s.class_name == "beam_or_column" for s in segs)
    assert all(s.status == "review" for s in segs)

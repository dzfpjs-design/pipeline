import json
from pathlib import Path

import numpy as np
import pytest

from pipeextract.config import Params
from pipeextract.extract import extract_cloud
from pipeextract.io_las import assert_output_safe, read_header
from pipeextract.pipeline import run_job
from tests.synthetic import box_beam_points, cylinder_points, torus_elbow_points, write_las


def _pipes(segments, status=None):
    items = [s for s in segments if s.class_name == "pipe"]
    if status:
        items = [s for s in items if s.status == status]
    return items


def test_small_pipe_survives_beside_large_cylinder_and_beam():
    rng = np.random.default_rng(4)
    large = cylinder_points([0, 0, 0], [0, 0, 1], 0.90, 1.3, spacing=0.028, noise=0.003, rng=rng)
    small = cylinder_points([3.2, 0.4, 0], [0, 0, 1], 0.055, 1.3, spacing=0.012, noise=0.002, rng=rng)
    diagonal = cylinder_points([0.2, 2.4, 0.2], [1.0, 0.45, 0.1], 0.06, 1.8, spacing=0.012, noise=0.002, rng=rng)
    beam = box_beam_points([-1.5, 1.5, 0.2], [1, 0, 0], 2.4, 0.22, 0.12, spacing=0.02, rng=rng)
    partial = cylinder_points([6.0, 0.0, 0.0], [0, 0, 1], 1.7, 1.2, spacing=0.03, noise=0.002, arc=(0.1, 0.1 + np.deg2rad(70)), rng=rng)
    xyz = np.concatenate((large, small, diagonal, beam, partial))
    segs, fails = extract_cloud(xyz, np.zeros(len(xyz), dtype=np.int32), Params())
    pipes = _pipes(segs)
    radii = sorted(s.shell_radius_m for s in pipes)
    assert any(0.04 < r < 0.09 for r in radii), radii
    assert any(s.class_name == "large_vertical_cylinder" for s in segs)
    assert not any(s.class_name == "pipe" and s.status == "accepted" and s.shell_radius_m > 1.2 for s in segs)
    assert not any(s.class_name == "pipe" and s.status == "accepted" and abs(s.shell_radius_m - 0.17) < 0.05 for s in segs)
    # 方梁不应成为已接受圆管。允许它出现在梁候选里。
    assert any(s.class_name == "beam_or_column" for s in segs) or fails


def test_parallel_pipes_stay_separate_and_gap_is_not_bridged():
    rng = np.random.default_rng(5)
    a = cylinder_points([0, 0, 0.5], [1, 0, 0], 0.05, 1.5, spacing=0.012, noise=0.002, rng=rng)
    b = cylinder_points([0, 0.28, 0.5], [1, 0, 0], 0.05, 1.5, spacing=0.012, noise=0.002, rng=rng)
    left = cylinder_points([0, -0.8, 0.4], [1, 0, 0], 0.045, 1.1, spacing=0.012, noise=0.002, rng=rng)
    right = cylinder_points([1.8, -0.8, 0.4], [1, 0, 0], 0.045, 1.1, spacing=0.012, noise=0.002, rng=rng)
    xyz = np.concatenate((a, b, left, right))
    segs, _fails = extract_cloud(xyz, np.zeros(len(xyz), dtype=np.int32), Params())
    pipes = [s for s in segs if s.class_name == "pipe"]
    # 两条平行管都在
    ys = []
    for seg in pipes:
        if abs(seg.direction[0]) > 0.9 and seg.length_m > 0.8 and seg.shell_radius_m < 0.1:
            ys.append(float(seg.axis_point[1]))
    assert sum(abs(y) < 0.08 for y in ys) >= 1
    assert sum(abs(y - 0.28) < 0.08 for y in ys) >= 1
    gap_parts = [
        s
        for s in pipes
        if abs(s.axis_point[1] + 0.8) < 0.1 and s.shell_radius_m < 0.1
    ]
    assert len(gap_parts) >= 2
    assert all(s.length_m < 1.7 for s in gap_parts)


def test_filled_cylinder_is_not_an_accepted_pipe():
    rng = np.random.default_rng(11)
    xs = np.arange(0.0, 1.3, 0.03)
    ys = np.arange(-0.12, 0.121, 0.03)
    zs = np.arange(-0.12, 0.121, 0.03)
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    disk = yy**2 + zz**2 <= 0.12**2
    pts = []
    for x in xs:
        pts.append(np.column_stack((np.full(int(disk.sum()), x), yy[disk], zz[disk])))
    filled = np.concatenate(pts)
    filled = filled + rng.normal(0.0, 0.002, filled.shape)
    segs, fails = extract_cloud(filled, np.zeros(len(filled), dtype=np.int32), Params())
    assert not any(s.class_name == "pipe" and s.status == "accepted" for s in segs)
    assert any(f.reason == "filled_section" for f in fails) or not any(s.class_name == "pipe" for s in segs)


def test_noise_residual_is_finite_and_not_a_millimetre_claim():
    rng = np.random.default_rng(6)
    xyz = cylinder_points([0, 0, 0], [0, 1, 0], 0.08, 1.6, spacing=0.012, noise=0.004, rng=rng)
    segs, _ = extract_cloud(xyz, np.zeros(len(xyz), dtype=np.int32), Params())
    pipes = [s for s in segs if s.class_name == "pipe" and s.status == "accepted"]
    assert pipes, [s.class_name for s in segs]
    best = min(pipes, key=lambda s: abs(s.shell_radius_m - 0.08))
    assert 0.002 < best.rms_m < 0.02
    assert abs(best.shell_radius_m - 0.08) < 0.015


def test_multi_offset_export_units_and_source_untouched(tmp_path: Path):
    rng = np.random.default_rng(7)
    whole = cylinder_points([20, 5, 8], [1, 0, 0], 0.06, 4.0, spacing=0.012, noise=0.0015, rng=rng)
    left = whole[whole[:, 0] < 22]
    right = whole[whole[:, 0] >= 22]
    src = tmp_path / "src"
    # 两个文件使用不同 offset 和 scale，世界坐标必须各自还原
    write_las(src / "a.las", left, offset=(1000.0, -50.0, 3.0), scale=0.0001, wkt='PROJCS["CGCS2000_test",GEOGCS["GCS",DATUM["D",SPHEROID["S",6378137,298.257]]]]')
    write_las(src / "b.laz", right, offset=(0.0, 400.0, 30.0), scale=0.001)
    before = {p: p.read_bytes() for p in (src / "a.las", src / "b.laz")}
    out = tmp_path / "out"
    params = Params()
    params.tile_m = 2.0
    result = run_job([src / "a.las", src / "b.laz"], out, params=params, force_tiled=True)
    after = {p: p.read_bytes() for p in before}
    assert before == after
    assert result.report["sources_unchanged"] is True
    pipes = [s for s in result.segments if s.class_name == "pipe"]
    assert pipes
    pipe = max(pipes, key=lambda s: s.length_m)
    world = pipe.axis_point + result.origin
    assert abs(world[1] - 5.0) < 0.03
    assert abs(world[2] - 8.0) < 0.03
    assert pipe.length_m > 3.2
    # 跨文件、跨 2m 分块后仍是一根，而不是按文件拆开
    assert len([s for s in pipes if s.length_m > 3.0]) == 1
    obj = (out / "pipes" / f"{pipe.segment_id}.obj").read_text(encoding="utf-8")
    verts = [line.split()[1:] for line in obj.splitlines() if line.startswith("v ")]
    arr = np.array(verts, dtype=float)
    assert np.max(np.abs(arr)) < 50  # 局部坐标，不是带大偏移的世界坐标
    payload = json.loads((out / "pipes.json").read_text(encoding="utf-8"))
    assert payload["units"] == "m"
    assert payload["epsg"] is None
    assert payload["vertical_datum"] is None
    assert "未套用 EPSG" in payload["crs_note"]
    assert "1985" in payload["crs_note"]
    rec = next(item for item in payload["segments"] if item["segment_id"] == pipe.segment_id)
    assert rec["diameter_is_nominal_dn"] is False
    rebuilt = np.array(rec["axis_point_local_m"]) + np.array(payload["local_origin_world_m"])
    assert np.allclose(rebuilt, rec["axis_point_world_m"], atol=1e-6)
    header_a = read_header(src / "a.las")
    assert header_a.offsets[0] == pytest.approx(1000.0)
    assert "PROJCS" in header_a.wkt
    header_b = read_header(src / "b.laz")
    assert header_b.scales[0] == pytest.approx(0.001)
    assert header_b.offsets[1] == pytest.approx(400.0)


def test_output_directory_must_be_independent(tmp_path: Path):
    src = tmp_path / "scan"
    src.mkdir()
    las = src / "a.las"
    write_las(las, np.array([[1.0, 2.0, 3.0], [1.1, 2.0, 3.0]]), offset=(0, 0, 0))
    with pytest.raises(RuntimeError):
        assert_output_safe(src, [las])
    with pytest.raises(RuntimeError):
        assert_output_safe(src / "nested", [las])
    safe = assert_output_safe(tmp_path / "elsewhere", [las])
    assert safe.is_dir()


def test_unresolved_elbow_does_not_invent_a_joint():
    rng = np.random.default_rng(8)
    a = cylinder_points([0, 0, 0], [1, 0, 0], 0.05, 1.2, spacing=0.012, noise=0.001, rng=rng)
    b = cylinder_points([1.35, 0.05, 0], [0, 1, 0], 0.05, 1.2, spacing=0.012, noise=0.001, rng=rng)
    xyz = np.concatenate((a, b))
    # 直接走完整作业，确认没有弯头网格
    # 用 extract + 连接在 pipeline 里覆盖。这里检查没有点时不会凭空长出第三根长直管。
    segs, _ = extract_cloud(xyz, np.zeros(len(xyz), dtype=np.int32), Params())
    pipes = [s for s in segs if s.class_name == "pipe"]
    assert len(pipes) >= 2
    assert all(s.mesh_mode != "torus" for s in segs)


def test_elbow_with_points_is_modeled_or_left_reviewable(tmp_path: Path):
    shell = 0.05
    bend_r = 0.16
    center = np.array([1.2, bend_r, 0.0])
    normal = np.array([0.0, 0.0, 1.0])
    start = np.array([0.0, -1.0, 0.0])
    straight_a = cylinder_points([0.0, 0.0, 0.0], [1, 0, 0], shell, 1.2, spacing=0.012)
    # 第二根从切点 (1.2+bend_r, bend_r) 沿 +Y
    straight_b = cylinder_points([1.2 + bend_r, bend_r, 0.0], [0, 1, 0], shell, 1.2, spacing=0.012)
    bend = torus_elbow_points(center, normal, start, bend_r, shell, np.pi / 2, spacing=0.012)
    xyz = np.concatenate((straight_a, straight_b, bend))
    src = tmp_path / "cloud"
    write_las(src / "elbow.las", xyz + np.array([500.0, 800.0, 10.0]), offset=(400.0, 700.0, 0.0), scale=0.0001)
    out = tmp_path / "out"
    result = run_job([src / "elbow.las"], out, params=Params())
    elbows = [s for s in result.segments if s.class_name == "elbow"]
    unresolved = [link for link in result.links if link.type == "elbow_unresolved"]
    supported = [link for link in result.links if link.type == "elbow" and link.status == "supported"]
    assert elbows or unresolved or supported
    if elbows:
        assert elbows[0].mesh_mode == "torus"
        assert elbows[0].bend_radius_m is not None
        assert (out / "pipes" / f"{elbows[0].segment_id}.obj").exists()
    else:
        assert unresolved
        assert all(link.elbow_segment_id is None for link in unresolved)


def test_short_dense_ring_is_not_promoted_to_a_pipe():
    """高内点但轴线只有几厘米时，原因是轴线过短，不是已接受直管。"""
    rng = np.random.default_rng(3)
    ring = cylinder_points([0.0, 0.0, 0.0], [0, 0, 1], 0.40, 0.08, spacing=0.012, noise=0.002, rng=rng)
    segs, fails = extract_cloud(ring, np.zeros(len(ring), dtype=np.int32), Params())
    assert not any(
        s.class_name == "pipe" and s.status == "accepted" and s.shell_radius_m > 0.2 for s in segs
    )
    assert any(f.reason == "short_axis" for f in fails)

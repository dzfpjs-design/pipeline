"""用真实样块的受控分片触发分块分支。这不是新的现场扫描。"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from pipeextract.models import Cancelled
from pipeextract.pipeline import run_job
from tests.synthetic import cylinder_points, write_las

LAS = Path("/tmp/pipeextract-real/unpack/inputs/east_circles_Z56.5-59.5.las")
REF_B = np.array([346572.272, 3587515.227])


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_xyz(path: Path) -> np.ndarray:
    import laspy

    las = laspy.read(str(path))
    return np.column_stack((np.asarray(las.x), np.asarray(las.y), np.asarray(las.z))).astype(np.float64)


def test_cancel_and_bad_output_leave_source_unchanged(tmp_path: Path):
    src = tmp_path / "scan"
    src.mkdir()
    las = src / "part.las"
    pts = cylinder_points([0, 0, 0], [0, 0, 1], 0.08, 1.2, spacing=0.02)
    write_las(las, pts, offset=(1000.0, -50.0, 3.0), scale=0.0001)
    before = _hash(las)
    state = {"stop": False}

    def progress(frac, _text):
        if frac >= 0.02:
            state["stop"] = True

    with pytest.raises(Cancelled):
        run_job([las], tmp_path / "out-cancel", progress=progress, cancel=lambda: state["stop"], write_preview=False)
    assert _hash(las) == before
    with pytest.raises(RuntimeError):
        run_job([las], src, write_preview=False)
    assert _hash(las) == before


@pytest.mark.skipif(not LAS.exists(), reason="真实样块不在本机，跳过分块集成")
def test_real_shards_use_tiled_path_and_different_headers(tmp_path: Path):
    xyz = _read_xyz(LAS)
    before = _hash(LAS)
    mid = float(np.median(xyz[:, 0]))
    left = xyz[xyz[:, 0] < mid + 0.4]
    right = xyz[xyz[:, 0] >= mid - 0.4]
    src = tmp_path / "shards"
    src.mkdir()
    west = src / "west.las"
    east = src / "east.las"
    write_las(west, left, offset=(346000.0, 3587000.0, 0.0), scale=0.0001)
    write_las(east, right, offset=(346500.0, 3587500.0, 50.0), scale=0.001)
    out = tmp_path / "tiled-out"
    result = run_job([west, east], out, force_tiled=True, force_stream_refine=True, write_preview=False)
    assert _hash(LAS) == before
    assert _hash(west) == hashlib.sha256(west.read_bytes()).hexdigest()
    shells = [
        s
        for s in result.segments
        if s.class_name == "large_vertical_cylinder" and s.status == "accepted" and s.shell_radius_m > 0.9
    ]
    centers = [s.axis_point + result.origin for s in shells]
    near_b = [c for c in centers if np.hypot(c[0] - REF_B[0], c[1] - REF_B[1]) < 0.3]
    assert len(near_b) == 1
    assert result.report["points_used"] == len(left) + len(right)


@pytest.mark.skipif(not LAS.exists(), reason="真实样块不在本机，跳过大于150万点的分块分支")
def test_duplicated_real_cloud_exceeds_memory_threshold(tmp_path: Path):
    """把同一裁块平移 40 m 再写一份，只为让点数超过 150 万。不是第二处现场。"""
    xyz = _read_xyz(LAS)
    before = _hash(LAS)
    src = tmp_path / "copies"
    src.mkdir()
    a = src / "a.las"
    b = src / "b.las"
    write_las(a, xyz, offset=(346000.0, 3587000.0, 0.0), scale=0.0001)
    write_las(b, xyz + np.array([40.0, 0.0, 0.0]), offset=(340000.0, 3587000.0, 0.0), scale=0.0002)
    result = run_job([a, b], tmp_path / "big-out", write_preview=False)
    assert result.report["points_used"] > 1_500_000
    assert _hash(LAS) == before
    shells = [
        s
        for s in result.segments
        if s.class_name == "large_vertical_cylinder" and s.status == "accepted" and 1.0 < s.shell_radius_m < 1.2
    ]
    centers = np.array([s.axis_point + result.origin for s in shells])[:, :2]
    assert any(np.hypot(centers[:, 0] - REF_B[0], centers[:, 1] - REF_B[1]) < 0.4)
    assert any(np.hypot(centers[:, 0] - (REF_B[0] + 40), centers[:, 1] - REF_B[1]) < 0.4)

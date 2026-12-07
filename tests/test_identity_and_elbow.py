import hashlib
from pathlib import Path

import numpy as np

from pipeextract.config import Params
from pipeextract.elbows import find_connections
from pipeextract.identity import export_confirmed, set_identity
from pipeextract.models import Segment
from tests.synthetic import write_las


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


def test_skew_pair_is_one_unresolved_elbow_without_mesh():
    # 两条轴线异面约 0.4 m，转角约 25°。两端都靠近，但不能生成弯头。
    a = _pipe("P0001-S01", (0, 0, 0), (1, 0, 0), 1.2)
    b = _pipe("P0002-S01", (1.35, 0.15, 0.40), (0.766, 0.643, 0.0), 0.8)
    segments, links, _n, _e = find_connections([a, b], np.zeros((0, 3)), Params(), 1, 1)
    elbows = [s for s in segments if s.class_name == "elbow"]
    unresolved = [link for link in links if link.type == "elbow_unresolved"]
    assert elbows == []
    assert len(unresolved) == 1
    assert "异面" in unresolved[0].evidence or "异面" in unresolved[0].detail
    assert unresolved[0].elbow_segment_id is None


def test_identity_does_not_touch_source_or_merge_ids(tmp_path: Path):
    las = tmp_path / "src" / "a.las"
    out = tmp_path / "out"
    out.mkdir()
    write_las(las, np.array([[1.0, 2.0, 3.0], [1.2, 2.0, 3.1]]), offset=(10, 20, 0))
    before = hashlib.sha256(las.read_bytes()).hexdigest()
    (out / "pipes.json").write_text(
        '{"segments": ['
        '{"segment_id": "P0001-S01", "logical_id": "P0001", "status": "accepted"},'
        '{"segment_id": "P0002-S01", "logical_id": "P0002", "status": "review"}'
        "]}",
        encoding="utf-8",
    )
    (out / "pipes").mkdir()
    (out / "pipes" / "P0001-S01.obj").write_text("o P0001-S01\nv 0 0 0\n", encoding="utf-8")
    set_identity(out, "P0001-S01", "confirmed_pipe")
    dest = export_confirmed(out)
    assert hashlib.sha256(las.read_bytes()).hexdigest() == before
    text = (out / "pipes.json").read_text(encoding="utf-8")
    assert "confirmed_pipe" in text
    assert "P0002" in text
    manifest = (dest / "confirmed.json").read_text(encoding="utf-8")
    assert "P0001-S01" in manifest
    assert "P0002-S01" not in manifest
    assert "没有按距离" in manifest

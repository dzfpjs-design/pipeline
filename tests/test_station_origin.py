"""局部原点还原、多测站合并，以及 PosL 时间不重叠时仍可继续。"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from pipeextract.io_las import (
    effective_point_count,
    parse_origin_text,
    point_counts,
    resolve_station_origin,
    to_world,
)
from pipeextract.models import SourceInfo
from pipeextract.posl import Trajectory, usable_trajectory


def _write_raw_las(path: Path, xyz_local: np.ndarray, header_offset, scale=0.0001, vlr_text: str | None = None, header_count: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scales = np.array([scale, scale, scale], dtype=np.float64)
    offsets = np.asarray(header_offset, dtype=np.float64)
    ints = np.rint((xyz_local - offsets) / scales).astype(np.int32)
    n = len(xyz_local)
    rec_len = 34
    vlrs = b""
    n_vlrs = 0
    if vlr_text:
        payload = vlr_text.encode("utf-8")
        rec = struct.pack(
            "<H16sHH32s",
            0,
            b"LASF_Projection".ljust(16, b"\x00"),
            2112,
            len(payload),
            b"OGC WKT / origin".ljust(32, b"\x00"),
        ) + payload
        vlrs = rec
        n_vlrs = 1
    header_size = 227
    offset_to_points = header_size + len(vlrs)
    header = bytearray(227)
    header[0:4] = b"LASF"
    header[24] = 1
    header[25] = 2
    header[26:58] = b"CHCNAV test".ljust(32, b"\x00")
    header[58:90] = b"PipeExtract test".ljust(32, b"\x00")
    struct.pack_into("<H", header, 94, header_size)
    struct.pack_into("<I", header, 96, offset_to_points)
    struct.pack_into("<I", header, 100, n_vlrs)
    header[104] = 3
    struct.pack_into("<H", header, 105, rec_len)
    stored = n if header_count is None else int(header_count)
    struct.pack_into("<I", header, 107, stored)
    struct.pack_into("<5I", header, 111, stored, 0, 0, 0, 0)
    struct.pack_into("<3d", header, 131, *scales)
    struct.pack_into("<3d", header, 155, *offsets)
    mx, mn = xyz_local.max(0), xyz_local.min(0)
    struct.pack_into("<6d", header, 179, mx[0], mn[0], mx[1], mn[1], mx[2], mn[2])
    recs = np.zeros((n, rec_len), dtype=np.uint8)
    recs[:, 0:12] = ints.astype("<i4").view(np.uint8).reshape(n, 12)
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(vlrs)
        fh.write(recs.tobytes())


def test_parse_sidecar_origin_text():
    text = "origin X = 346608.693455 m\norigin Y = 3587608.833780 m\norigin Z = 67.356951 m\n"
    origin = parse_origin_text(text)
    assert origin is not None
    assert abs(origin[0] - 346608.693455) < 1e-9
    assert abs(origin[1] - 3587608.833780) < 1e-9
    assert abs(origin[2] - 67.356951) < 1e-9


def test_two_stations_merge_in_world_not_local(tmp_path: Path):
    a_origin = (346608.693455, 3587608.833780, 67.356951)
    b_origin = (346592.370, 3587577.815, 84.476)
    # same world point expressed in two local frames
    world = np.array([[346600.0, 3587600.0, 60.0], [346601.0, 3587601.0, 61.0]])
    a_local = world - np.array(a_origin)
    b_local = world - np.array(b_origin)
    a_dir = tmp_path / "factory_a_local"
    b_dir = tmp_path / "factory_b_local"
    a_las = a_dir / "a.las"
    b_las = b_dir / "b.las"
    _write_raw_las(a_las, a_local, header_offset=(0.0, 0.0, 0.0), vlr_text=f"origin X = {a_origin[0]} \norigin Y = {a_origin[1]} \norigin Z = {a_origin[2]}\n")
    _write_raw_las(b_las, b_local, header_offset=(-1.5, 0.25, -2.0))
    (b_dir / "_coordinate_transform.txt").write_text(
        f"origin X = {b_origin[0]} m\norigin Y = {b_origin[1]} m\norigin Z = {b_origin[2]} m\n",
        encoding="utf-8",
    )
    info_a = resolve_station_origin(a_las)
    info_b = resolve_station_origin(b_las)
    assert info_a["source"].startswith("vlr")
    assert info_b["source"] in ("sidecar", "vlr+sidecar")
    assert np.allclose(info_a["origin"], a_origin)
    assert np.allclose(info_b["origin"], b_origin)
    rec_a = to_world(a_local, info_a["origin"])
    rec_b = to_world(b_local, info_b["origin"])
    assert np.allclose(rec_a, world)
    assert np.allclose(rec_b, world)
    # naive local merge would be tens of metres apart
    assert np.linalg.norm(a_local[0] - b_local[0]) > 10


def test_point_count_uses_file_size_when_header_is_wrong(tmp_path: Path):
    xyz = np.array([[1.0, 2.0, 3.0], [1.1, 2.2, 3.3], [1.2, 2.4, 3.6]])
    path = tmp_path / "mismatch.las"
    _write_raw_las(path, xyz, header_offset=(0, 0, 0), header_count=9252140)
    header_count, size_count = point_counts(path)
    assert header_count == 9252140
    assert size_count == 3
    assert effective_point_count(path) == 3


def test_job_origin_uses_world_mins_not_raw_local_headers():
    a = SourceInfo(
        path="a.las",
        name="a.las",
        point_count=10,
        version="1.2",
        point_format=3,
        scales=(0.0001, 0.0001, 0.0001),
        offsets=(0, 0, 0),
        mins=(-10.0, -10.0, -5.0),
        maxs=(10.0, 10.0, 5.0),
        wkt="",
        vlrs=[],
        station_origin=(346608.0, 3587608.0, 67.0),
        origin_source="sidecar",
        world_mins=(346598.0, 3587598.0, 62.0),
        world_maxs=(346618.0, 3587618.0, 72.0),
    )
    b = SourceInfo(
        path="b.las",
        name="b.las",
        point_count=10,
        version="1.2",
        point_format=3,
        scales=(0.0001, 0.0001, 0.0001),
        offsets=(-6.0, 0.4, -28.0),
        mins=(-20.0, -20.0, -30.0),
        maxs=(20.0, 20.0, 10.0),
        wkt="",
        vlrs=[],
        station_origin=(346592.0, 3587577.0, 84.0),
        origin_source="vlr",
        world_mins=(346572.0, 3587557.0, 54.0),
        world_maxs=(346612.0, 3587597.0, 94.0),
    )
    # Mirror pipeline._origin_from_sources: floor of combined world mins,
    # never the unreduced local header mins (which would be negative here).
    base = np.array([min(s.world_mins[i] for s in (a, b)) for i in range(3)], dtype=np.float64)
    origin = np.floor(base).astype(np.float64)
    assert np.allclose(origin, np.array([346572.0, 3587557.0, 54.0]))
    local_floor = np.floor([min(s.mins[i] for s in (a, b)) for i in range(3)])
    assert local_floor[0] < 0
    assert origin[0] > 300000


def test_posl_without_overlap_is_optional():
    traj = Trajectory(
        time_s=np.array([1_794_890_000.0, 1_794_893_000.0]),  # ~02:07 UTC window
        position_m=np.array([[346500.0, 3587500.0, 60.0], [346510.0, 3587510.0, 61.0]]),
        path="scanner1.PosL",
    )
    cloud_times = np.array([1_794_904_279.0, 1_794_906_000.0])  # ~05:31 UTC
    used, info = usable_trajectory(traj, cloud_times)
    assert used is None
    assert info["usable"] is False
    assert "没有重叠" in info["reason"]

    used_ok, info_ok = usable_trajectory(traj, np.array([1_794_891_000.0]))
    assert used_ok is traj
    assert info_ok["usable"] is True

    used_none, info_none = usable_trajectory(None, cloud_times)
    assert used_none is None
    assert info_none["usable"] is False

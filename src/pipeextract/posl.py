"""读取华测 .PosL 轨迹。轨迹是仪器位置 S(t)，不是管道中心线。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER_PREFIX = "GPSTime"


@dataclass
class Trajectory:
    time_s: np.ndarray
    position_m: np.ndarray
    path: str = ""

    def __len__(self) -> int:
        return int(len(self.time_s))

    def interpolate(self, time_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """按 GPSTime 线性插值仪器位置。时间窗外的点标记为无效，不做周秒换算。"""
        query = np.asarray(time_s, dtype=np.float64).reshape(-1)
        pos = np.full((len(query), 3), np.nan, dtype=np.float64)
        valid = np.isfinite(query)
        if len(self.time_s) < 2:
            return pos, np.zeros(len(query), dtype=bool)
        inside = valid & (query >= float(self.time_s[0])) & (query <= float(self.time_s[-1]))
        if np.any(inside):
            q = query[inside]
            for axis in range(3):
                pos[inside, axis] = np.interp(q, self.time_s, self.position_m[:, axis])
        return pos, inside


def load_posl(path: str | Path) -> Trajectory:
    """读 ASCII .PosL。只用 GPSTime 与 Easting/Northing/Height，单位米。"""
    path = Path(path)
    rows = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        header = handle.readline()
        if "GPSTime" not in header or "Easting" not in header:
            raise ValueError(f"不是可识别的 PosL 表头: {path.name}")
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            rows.append((float(parts[0]), float(parts[7]), float(parts[8]), float(parts[9])))
    if len(rows) < 2:
        raise ValueError(f"PosL 数据行不足: {path.name}")
    data = np.asarray(rows, dtype=np.float64)
    order = np.argsort(data[:, 0], kind="stable")
    data = data[order]
    # 去掉重复时刻，保留先出现的一条
    _, unique = np.unique(data[:, 0], return_index=True)
    data = data[np.sort(unique)]
    return Trajectory(time_s=data[:, 0], position_m=data[:, 1:4], path=str(path))


def occupied_intervals(times_s: np.ndarray, gap_s: float = 1.0) -> list[tuple[float, float]]:
    """按真实采样间隔切开。只取最小/最大时间会把中间没采集的楼层连进去。"""
    times = np.asarray(times_s, dtype=np.float64).reshape(-1)
    times = times[np.isfinite(times)]
    if len(times) == 0:
        return []
    times = np.sort(times)
    if len(times) == 1:
        return [(float(times[0]), float(times[0]))]
    splits = np.flatnonzero(np.diff(times) > gap_s)
    starts = np.concatenate(([0], splits + 1))
    ends = np.concatenate((splits, [len(times) - 1]))
    return [(float(times[a]), float(times[b])) for a, b in zip(starts, ends)]


def times_near_reference(query_s: np.ndarray, reference_s: np.ndarray, pad_s: float) -> np.ndarray:
    """query 时刻附近是否有参考时刻。用于按当前点云的真实采样时刻取轨迹，而不是只看最小/最大时间。"""
    query = np.asarray(query_s, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference_s, dtype=np.float64).reshape(-1)
    ref = np.sort(ref[np.isfinite(ref)])
    near = np.zeros(len(query), dtype=bool)
    if len(ref) == 0 or len(query) == 0:
        return near
    idx = np.clip(np.searchsorted(ref, query), 0, len(ref) - 1)
    prev = np.clip(idx - 1, 0, len(ref) - 1)
    dist = np.minimum(np.abs(ref[idx] - query), np.abs(ref[prev] - query))
    finite = np.isfinite(query)
    near[finite] = dist[finite] <= pad_s
    return near


def split_track_mask(
    trajectory: Trajectory,
    keep: np.ndarray,
    break_gap_s: float = 0.25,
) -> list[np.ndarray]:
    """把保留下来的仪器位置按时间空隙拆成多段。坐标原样返回，不平移、不改高程。"""
    if len(trajectory) == 0:
        return []
    mask = np.asarray(keep, dtype=bool).reshape(-1)
    if mask.shape != (len(trajectory),):
        raise ValueError("轨迹筛选长度必须和 PosL 相同")
    index = np.flatnonzero(mask)
    if len(index) == 0:
        return []
    times = trajectory.time_s
    cuts = np.flatnonzero(np.diff(times[index]) > break_gap_s) + 1
    bounds = np.concatenate(([0], cuts, [len(index)]))
    lines = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        lines.append(np.asarray(trajectory.position_m[index[a:b]], dtype=np.float64))
    return lines


def track_polylines(
    trajectory: Trajectory,
    intervals: list[tuple[float, float]],
    break_gap_s: float = 0.25,
    time_pad_s: float = 0.05,
) -> list[np.ndarray]:
    """只保留落在采集时段内的仪器位置，并在时段空隙处断开。不改坐标。"""
    if not intervals or len(trajectory) == 0:
        return []
    times = trajectory.time_s
    inside = np.zeros(len(times), dtype=bool)
    for start, end in intervals:
        inside |= (times >= start - time_pad_s) & (times <= end + time_pad_s)
    return split_track_mask(trajectory, inside, break_gap_s=break_gap_s)


def track_for_cloud(
    trajectory: Trajectory,
    cloud_xyz: np.ndarray,
    cloud_times: np.ndarray | None,
    z_center: float,
    z_half: float,
    full: bool = False,
    pad_s: float = 0.12,
    break_gap_s: float = 0.25,
) -> list[np.ndarray]:
    """默认只画当前切片里真实有回波的时刻。全轨迹总览仍按空隙断开。"""
    if full:
        return split_track_mask(trajectory, np.ones(len(trajectory), dtype=bool), break_gap_s=break_gap_s)
    if cloud_times is None or len(cloud_xyz) == 0:
        return []
    z = np.asarray(cloud_xyz, dtype=np.float64)[:, 2]
    in_slice = np.abs(z - z_center) <= z_half
    if not np.any(in_slice):
        return []
    keep = times_near_reference(trajectory.time_s, np.asarray(cloud_times)[in_slice], pad_s)
    return split_track_mask(trajectory, keep, break_gap_s=break_gap_s)


def time_overlap(
    trajectory: Trajectory,
    cloud_times: np.ndarray | None,
    pad_s: float = 0.0,
) -> dict:
    """检查 PosL 与点云 gps_time 是否有重叠。不做周秒换算，不平移坐标。"""
    info = {
        "usable": False,
        "reason": "没有点云时间或轨迹",
        "cloud_min": None,
        "cloud_max": None,
        "traj_min": None,
        "traj_max": None,
        "overlap_s": 0.0,
    }
    if trajectory is None or len(trajectory) == 0 or cloud_times is None:
        return info
    times = np.asarray(cloud_times, dtype=np.float64).reshape(-1)
    times = times[np.isfinite(times)]
    if len(times) == 0:
        info["reason"] = "点云没有有效 gps_time"
        return info
    c0, c1 = float(times.min()), float(times.max())
    t0, t1 = float(trajectory.time_s[0]), float(trajectory.time_s[-1])
    # interpolate() already sorts times; load_posl sorts them.
    t0, t1 = float(np.min(trajectory.time_s)), float(np.max(trajectory.time_s))
    # 区间相交（含点云时间落在轨迹内的单点）即视为可用；完全不相交时 overlap 为负。
    overlap = min(c1 + pad_s, t1) - max(c0 - pad_s, t0)
    info.update(
        {
            "cloud_min": c0,
            "cloud_max": c1,
            "traj_min": t0,
            "traj_max": t1,
            "overlap_s": float(min(c1, t1) - max(c0, t0)),
        }
    )
    if overlap >= 0:
        info["usable"] = True
        info["reason"] = "时间重叠"
    else:
        info["usable"] = False
        info["reason"] = "PosL 与点云采集时段没有重叠，不使用这条轨迹做朝向过滤。没有平移坐标。"
    return info


def usable_trajectory(trajectory: Trajectory | None, cloud_times: np.ndarray | None) -> tuple[Trajectory | None, dict]:
    """没有轨迹或时间不重叠时返回 None，调用方可按点云形状继续追踪。"""
    if trajectory is None:
        return None, {"usable": False, "reason": "未提供 PosL"}
    info = time_overlap(trajectory, cloud_times)
    if not info["usable"]:
        return None, info
    return trajectory, info


def discover_posl(las_path: str | Path, search_parents: int = 1) -> Path | None:
    """只在点云所在目录（及有限层父目录）里寻找唯一的 PosL。多个文件时不擅自选择。"""
    start = Path(las_path).expanduser().resolve()
    folder = start if start.is_dir() else start.parent
    seen: set[Path] = set()
    for level in range(search_parents + 1):
        if not folder.is_dir() or folder in seen:
            break
        seen.add(folder)
        found = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".posl")
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            return None
        if folder.parent == folder:
            break
        folder = folder.parent
    return None

"""从 LAS/LAZ 到逐管模型的完整流程。大点云按块落盘，一次只处理一个邻域。"""

from __future__ import annotations

import platform
import shutil
import sys
import time
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import psutil

from .buildinfo import VERSION, commit_id
from .config import CLASS_ZH, Params, STATUS_ZH, params_for_post_extend_merge, uses_incore_cleanup
from .elbows import apply_resolved_runs, find_connections, summarize_fittings
from .export import failures_from_export, segments_from_export, write_outputs
from .extract import extend_large_shells, extend_pipes, extract_cloud, verify_cylinder
from .geom import unit
from .io_las import (
    assert_output_safe,
    discover_files,
    fingerprint,
    read_header,
    sample_notes,
    stream_file,
)
from .merge import assign_ids, drop_covered_pipes, drop_elbow_splinters, merge_segments
from .models import Cancelled, Failure, Link, Segment, SourceInfo
from .preview import render_view
from .tiles import TileStore

__version_report__ = VERSION


@dataclass
class JobResult:
    output_dir: Path
    origin: np.ndarray
    segments: list[Segment]
    failures: list[Failure]
    links: list[Link]
    preview_xyz: np.ndarray
    preview_rgb: np.ndarray
    report: dict
    sources: list[SourceInfo]
    messages: list[str] = field(default_factory=list)


def _rss_mb() -> float:
    return float(psutil.Process().memory_info().rss / (1024 * 1024))


def _check(cancel) -> None:
    if cancel is not None and cancel():
        raise Cancelled("已取消")


def _world_mins_of(source: SourceInfo) -> tuple[float, float, float]:
    if source.world_mins != (0.0, 0.0, 0.0):
        return source.world_mins
    origin = source.station_origin
    return (source.mins[0] + origin[0], source.mins[1] + origin[1], source.mins[2] + origin[2])


def _origin_from_sources(sources: list[SourceInfo], crop: np.ndarray | None) -> np.ndarray:
    """预览/提取用的局部原点取世界坐标范围的下限，而不是各文件未还原的局部头范围。"""
    if crop is not None:
        base = crop[:3]
    else:
        base = np.array([min(_world_mins_of(s)[i] for s in sources) for i in range(3)], dtype=np.float64)
    return np.floor(base).astype(np.float64)


def _in_crop(xyz: np.ndarray, crop: np.ndarray | None) -> np.ndarray:
    if crop is None or len(xyz) == 0:
        return np.ones(len(xyz), dtype=bool)
    return (
        (xyz[:, 0] >= crop[0])
        & (xyz[:, 0] <= crop[3])
        & (xyz[:, 1] >= crop[1])
        & (xyz[:, 1] <= crop[4])
        & (xyz[:, 2] >= crop[2])
        & (xyz[:, 2] <= crop[5])
    )


def _bounds_local(world_min: np.ndarray, world_max: np.ndarray, origin: np.ndarray) -> np.ndarray:
    a = world_min - origin
    b = world_max - origin
    return np.array([a[0], a[1], a[2], b[0], b[1], b[2]], dtype=np.float64)


def _failure_key(item: Failure) -> tuple:
    pt = item.axis_point
    if pt is None:
        return (item.reason, None, round(item.radius_m or 0.0, 3))
    return (
        item.reason,
        round(float(pt[0]), 2),
        round(float(pt[1]), 2),
        round(float(pt[2]), 2),
        round(item.radius_m or 0.0, 3),
    )


def _dedup_failures(items: list[Failure], per_bucket: int = 40, origin_z: float = 0.0) -> tuple[list[Failure], dict]:
    """去重后按原因和 2 m 高度带保留记录。

    全场基线曾按内点排序只写前 250 条，低处高内点记录挤掉了上层。
    failure_total 和 failure_z_bands 覆盖全部去重结果，不把清单长度当成拒绝总数。
    """
    best: dict[tuple, Failure] = {}
    for item in items:
        key = _failure_key(item)
        old = best.get(key)
        if old is None or item.inlier_count > old.inlier_count:
            best[key] = item
    deduped = list(best.values())

    def z_band(item: Failure) -> int | None:
        if item.axis_point is None:
            return None
        world_z = float(item.axis_point[2]) + float(origin_z)
        return int(np.floor(world_z / 2.0)) * 2

    by_reason: dict[str, int] = {}
    by_band: dict[str, int] = {}
    buckets: dict[tuple, list[Failure]] = {}
    for item in deduped:
        by_reason[item.reason] = by_reason.get(item.reason, 0) + 1
        band = z_band(item)
        band_key = "none" if band is None else str(band)
        by_band[band_key] = by_band.get(band_key, 0) + 1
        buckets.setdefault((item.reason, band_key), []).append(item)
    kept: list[Failure] = []
    for group in buckets.values():
        group.sort(key=lambda f: f.inlier_count, reverse=True)
        kept.extend(group[:per_bucket])
    kept.sort(key=lambda f: (z_band(f) if z_band(f) is not None else 10**6, f.reason, -f.inlier_count))
    summary = {
        "failure_total": len(deduped),
        "failure_listed": len(kept),
        "failure_truncated": len(deduped) - len(kept),
        "failure_by_reason": by_reason,
        "failure_z_bands_m": by_band,
        "failure_recording": "failure_total 是位置去重后的拒绝数。清单按原因和 2 m 高度带各保留若干条，避免只留下内点最多的低处记录。",
    }
    return kept, summary


def _refine(store: TileStore, segments: list[Segment], params: Params, crop_local, data_local, force_stream: bool):
    out: list[Segment] = []
    failures: list[Failure] = []
    use_all = (not force_stream) and store.total <= 2_500_000
    packed = store.load_all() if use_all else None
    xyz_all = files_all = None
    if packed is not None:
        xyz_all, _rgb, files_all = TileStore.unpack(packed)
    cache: dict[tuple[int, int], np.ndarray] = {}

    def gather(seg: Segment):
        if xyz_all is not None:
            return xyz_all, files_all
        rad = max(seg.shell_radius_m, seg.section_width_m, 0.2) + 0.15
        p0 = seg.point_at(seg.s_min)
        p1 = seg.point_at(seg.s_max)
        mins = np.minimum(p0, p1) - rad
        maxs = np.maximum(p0, p1) + rad
        ix0 = int(np.floor(mins[0] / store.tile_m))
        ix1 = int(np.floor(maxs[0] / store.tile_m))
        iy0 = int(np.floor(mins[1] / store.tile_m))
        iy1 = int(np.floor(maxs[1] / store.tile_m))
        parts = []
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                key = (ix, iy)
                data = cache.get(key)
                if data is None:
                    data = store.load_tile(key)
                    if sum(len(v) for v in cache.values()) < 4_000_000:
                        cache[key] = data
                if len(data):
                    parts.append(data)
        if not parts:
            return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32)
        xyz, _rgb, files = TileStore.unpack(np.concatenate(parts))
        return xyz, files

    for seg in segments:
        if seg.class_name == "beam_or_column":
            out.append(seg)
            continue
        xyz, files = gather(seg)
        segs, fails = verify_cylinder(
            xyz,
            files,
            seg.axis_point,
            seg.direction,
            seg.shell_radius_m,
            seg.s_min,
            seg.s_max,
            params,
            crop_local,
            data_local,
        )
        if segs:
            for item in segs:
                item.verification_mode = "full" if use_all else "tiles"
            out.extend(segs)
        else:
            if not fails:
                fails = [Failure("refine_rejected", "复核后没有足够内点", seg.shell_radius_m, seg.length_m, seg.rms_m, seg.angular_coverage, 0, seg.axis_point, seg.direction)]
            failures.extend(fails)
    return out, failures


def _count_summary(segments: list[Segment]) -> dict:
    summary: dict[str, int] = {}
    for seg in segments:
        key = f"{seg.class_name}_{seg.status}"
        summary[key] = summary.get(key, 0) + 1
    return summary



def params_from_dict(data: dict | None) -> Params:
    if not data:
        return Params()
    known = {f.name for f in fields(Params)}
    return Params(**{k: v for k, v in data.items() if k in known})


def points_near_axis(store: TileStore, axis_point: np.ndarray, direction: np.ndarray, radius: float, pad: float = 0.35) -> np.ndarray:
    """沿整段点云范围取轴线附近的块，而不是只取当前短段的包围盒。"""
    w = unit(direction)
    if w is None:
        return np.zeros((0, 3), dtype=np.float64)
    local_min = np.asarray(store.mins, dtype=np.float64) - store.origin
    local_max = np.asarray(store.maxs, dtype=np.float64) - store.origin
    if not np.isfinite(local_min).all() or not np.isfinite(local_max).all():
        packed = store.load_all()
        xyz, _rgb, _files = TileStore.unpack(packed)
        return xyz
    corners = np.array(
        [
            [local_min[0], local_min[1], local_min[2]],
            [local_min[0], local_min[1], local_max[2]],
            [local_min[0], local_max[1], local_min[2]],
            [local_min[0], local_max[1], local_max[2]],
            [local_max[0], local_min[1], local_min[2]],
            [local_max[0], local_min[1], local_max[2]],
            [local_max[0], local_max[1], local_min[2]],
            [local_max[0], local_max[1], local_max[2]],
        ],
        dtype=np.float64,
    )
    axis_point = np.asarray(axis_point, dtype=np.float64)
    s = (corners - axis_point) @ w
    p0 = axis_point + w * float(s.min())
    p1 = axis_point + w * float(s.max())
    rad = float(radius) + float(pad)
    mins = np.minimum(p0, p1) - rad
    maxs = np.maximum(p0, p1) + rad
    packed = store.load_aabb_local(mins, maxs)
    xyz, _rgb, _files = TileStore.unpack(packed)
    return xyz


def apply_axis_cleanup(store: TileStore, segments: list[Segment], params: Params) -> list[Segment]:
    """对任意规模点云做遮挡管清理、大壳体延伸和共轴工艺管延长。"""
    xyz_all = None
    if uses_incore_cleanup(store.total, params):
        packed = store.load_all()
        xyz_all, _rgb, _files = TileStore.unpack(packed)

    def cloud_for(seg: Segment) -> np.ndarray:
        if xyz_all is not None:
            return xyz_all
        rad = max(float(seg.shell_radius_m), float(seg.section_width_m), 0.2)
        return points_near_axis(store, seg.axis_point, seg.direction, rad)

    if xyz_all is not None:
        segments = drop_covered_pipes(segments, xyz_all)
        segments = extend_large_shells(segments, xyz_all, params)
        segments = extend_pipes(segments, xyz_all, params)
        segments = merge_segments(segments, params_for_post_extend_merge(params))
        segments = drop_covered_pipes(segments, xyz_all)
        return segments

    # 超大点云：每个对象只用轴线走廊上的点。
    segments = drop_covered_pipes(
        segments, _points_near_pipes(store, segments, margin=0.5, cap_points=params.incore_cleanup_points)
    )
    out: list[Segment] = []
    for seg in segments:
        if seg.class_name in ("large_vertical_cylinder", "large_cylinder"):
            out.extend(extend_large_shells([seg], cloud_for(seg), params))
        elif seg.class_name == "pipe":
            out.extend(extend_pipes([seg], cloud_for(seg), params))
        else:
            out.append(seg)
    out = merge_segments(out, params_for_post_extend_merge(params))
    out = drop_covered_pipes(
        out, _points_near_pipes(store, out, margin=0.5, cap_points=params.incore_cleanup_points)
    )
    return out


def run_job(
    inputs: list[str | Path],
    output: str | Path,
    params: Params | None = None,
    crop: tuple[float, float, float, float, float, float] | None = None,
    progress=None,
    cancel=None,
    force_tiled: bool = False,
    force_stream_refine: bool = False,
    write_preview: bool = True,
) -> JobResult:
    params = params or Params()
    messages: list[str] = []
    t0 = time.perf_counter()
    peak = _rss_mb()

    def tick(frac: float, text: str) -> None:
        nonlocal peak
        peak = max(peak, _rss_mb())
        messages.append(text)
        if progress is not None:
            progress(frac, text)

    files = discover_files(list(inputs))
    tick(0.01, f"找到 {len(files)} 个 LAS/LAZ，正在读取文件头")
    _check(cancel)
    sources: list[SourceInfo] = []
    for path in files:
        info = read_header(path)
        fp = fingerprint(path)
        info.sha256 = fp["sha256"]
        info.size_bytes = fp["size"]
        info.mtime_ns = fp["mtime_ns"]
        cls_note, rgb_note = sample_notes(path)
        info.classification_note = cls_note
        info.rgb_note = rgb_note
        sources.append(info)
        origin = info.station_origin
        tick(
            0.03,
            f"{info.name}：点 {info.point_count}（头 {info.point_count_header or info.point_count}，"
            f"按大小 {info.point_count_from_size or info.point_count}），格式 {info.point_format}，"
            f"scale {info.scales[0]}，header offset ({info.offsets[0]:.3f}, {info.offsets[1]:.3f}, {info.offsets[2]:.3f})，"
            f"测站原点 ({origin[0]:.3f}, {origin[1]:.3f}, {origin[2]:.3f}) 来源 {info.origin_source}",
        )
    crop_arr = None if crop is None else np.asarray(crop, dtype=np.float64)
    out = assert_output_safe(Path(output), files)
    origin = _origin_from_sources(sources, crop_arr)
    wkts = []
    for src in sources:
        if src.wkt and src.wkt not in wkts:
            wkts.append(src.wkt)
    if len(wkts) > 1:
        messages.append("多个文件的 WKT 不一致，已全部保留，没有合并成某一个 EPSG")
    work = out / "_work"
    if work.exists():
        shutil.rmtree(work)
    store = TileStore(work / "tiles", origin, params.tile_m)
    store.preview_cap = params.preview_points
    tiled = 0
    header_points = sum(s.point_count for s in sources)
    try:
        for index, src in enumerate(sources):
            _check(cancel)
            for xyz, rgb in stream_file(Path(src.path), params.chunk_points):
                _check(cancel)
                keep = _in_crop(xyz, crop_arr)
                if not np.any(keep):
                    continue
                tiled += store.add(xyz[keep], rgb[keep], index)
            frac = 0.05 + 0.30 * (index + 1) / max(len(sources), 1)
            tick(frac, f"已分块写入 {tiled} 点（源文件未改动）")
        store.close()
        peak = max(peak, _rss_mb())
        if store.total == 0:
            raise RuntimeError("裁区或文件内没有可用点")
        data_local = _bounds_local(store.mins, store.maxs, origin)
        crop_local = None if crop_arr is None else _bounds_local(crop_arr[:3], crop_arr[3:], origin)
        keys = store.tile_keys()
        segments: list[Segment] = []
        failures: list[Failure] = []
        small = store.total <= 1_500_000 and not force_tiled
        if small:
            tick(0.40, f"点数 {store.total}，整块提取（仍由分块文件读入，不是把更大的全场一次性规划进内存）")
            packed = store.load_all()
            xyz, _rgb, file_ids = TileStore.unpack(packed)
            segments, failures = extract_cloud(
                xyz, file_ids, params, crop_bounds=crop_local, data_bounds=data_local, cancel_check=lambda: cancel() if cancel else False
            )
        else:
            tick(0.40, f"{len(keys)} 个平面块，按邻域提取")
            for n, key in enumerate(keys):
                _check(cancel)
                packed = store.load_neighborhood(key)
                xyz, _rgb, file_ids = TileStore.unpack(packed)
                segs, fails = extract_cloud(
                    xyz,
                    file_ids,
                    params,
                    crop_bounds=crop_local,
                    data_bounds=data_local,
                    cancel_check=lambda: cancel() if cancel else False,
                )
                for seg in segs:
                    mid = seg.point_at(0.5 * seg.length_m)
                    owner = (int(np.floor(mid[0] / params.tile_m)), int(np.floor(mid[1] / params.tile_m)))
                    if owner == key:
                        segments.append(seg)
                for fail in fails:
                    if fail.axis_point is None:
                        continue
                    pt = fail.axis_point
                    owner = (int(np.floor(pt[0] / params.tile_m)), int(np.floor(pt[1] / params.tile_m)))
                    if owner == key:
                        failures.append(fail)
                tick(0.40 + 0.35 * (n + 1) / max(len(keys), 1), f"块 {n + 1}/{len(keys)} 提取完成")
        tick(0.78, f"初步对象 {len(segments)}，正在合并跨块重复段")
        segments = merge_segments(segments, params)
        refined, refine_fail = _refine(store, segments, params, crop_local, data_local, force_stream_refine)
        failures.extend(refine_fail)
        segments = merge_segments(refined, params)
        tick(0.82, f"正在沿轴线延长壳体和共轴工艺管（{store.total} 点，不再因超过 250 万点跳过）")
        segments = apply_axis_cleanup(store, segments, params)
        # 延伸之后再合并共轴短管；壳体不再用 6 m 叠合空隙把刚切开的空段并回去。
        segments = merge_segments(segments, params_for_post_extend_merge(params))
        segments = drop_elbow_splinters(segments)
        links = assign_ids(segments, params)
        tick(0.88, "检查弯头和支管。不可靠的连接只记未解析")
        if uses_incore_cleanup(store.total, params):
            elbow_xyz, _rgb, _files = TileStore.unpack(store.load_all())
        else:
            elbow_xyz = _points_near_pipes(store, segments, cap_points=params.incore_cleanup_points)
        extra, elbow_links, _nlink, _nelbow = find_connections(segments, elbow_xyz, params, len(links) + 1, 1)
        segments.extend(extra)
        links.extend(elbow_links)
        segments = apply_resolved_runs(segments, links)
        failures, failure_summary = _dedup_failures(failures, origin_z=float(origin[2]))
        preview_xyz = store.preview_xyz().astype(np.float32, copy=True)
        preview_rgb = store.preview_rgb().copy()
        unchanged = []
        for src in sources:
            st = Path(src.path).stat()
            unchanged.append(st.st_size == src.size_bytes and st.st_mtime_ns == src.mtime_ns)
        elapsed = time.perf_counter() - t0
        peak = max(peak, _rss_mb())
        summary = _count_summary(segments)
        report = {
            "schema": "pipeextract.run.v1",
            "version": __version_report__,
            "commit": commit_id(),
            "rng_seed": int(params.rng_seed),
            "params": asdict(params),
            "runtime": {
                "python": sys.version,
                "implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "machine": platform.machine(),
                "numpy": np.__version__,
            },
            "sources": [
                {
                    "name": src.name,
                    "sha256": src.sha256,
                    "size_bytes": src.size_bytes,
                    "point_count": src.point_count,
                    "point_count_header": src.point_count_header,
                    "point_count_from_size": src.point_count_from_size,
                    "las_version": src.version,
                    "point_format": src.point_format,
                    "scales": list(src.scales),
                    "offsets": list(src.offsets),
                    "station_origin_m": list(src.station_origin),
                    "origin_source": src.origin_source,
                    "world_mins_m": list(src.world_mins),
                    "world_maxs_m": list(src.world_maxs),
                    "header_mins_m": list(src.mins),
                    "header_maxs_m": list(src.maxs),
                    "crs_note": src.crs_note,
                }
                for src in sources
            ],
            "reproducibility": (
                "同一份输入、同一套 params 和同一个 rng_seed，在同一套数值实现上应得到相同分段签名。"
                "同分圆候选按出现顺序稳定排序。特征分解仍使用当前平台的 LAPACK，"
                "所以 arm64 与 x86_64 的对象数可以不同，不以固定对象数作为验收。"
            ),
            "seconds": round(elapsed, 3),
            "peak_rss_mb": round(peak, 1),
            "header_point_count": header_points,
            "points_used": int(store.total),
            "tile_count": len(keys),
            "tile_m": params.tile_m,
            "local_origin_world_m": origin.tolist(),
            "crop_world_m": None if crop is None else [float(v) for v in crop],
            "axis_cleanup": (
                "extend_large_shells 和 extend_pipes 在任意规模点云上都会运行。"
                f" 点数不超过 {params.incore_cleanup_points} 时整云载入，否则按轴线邻域取点。"
            ),
            "counts": summary,
            "segment_count": len(segments),
            "failure_count": len(failures),
            "failure_total": failure_summary["failure_total"],
            "failure_listed": failure_summary["failure_listed"],
            "failure_truncated": failure_summary["failure_truncated"],
            "failure_by_reason": failure_summary["failure_by_reason"],
            "failure_z_bands_m": failure_summary["failure_z_bands_m"],
            "failure_recording": failure_summary["failure_recording"],
            "hit_search": "搜索方向仍在约 80 个命中后停止该方向的后续切片。把预算改成按高度分段会在密集区接受内部点成片的圆柱，因此没有改几何。",
            "link_count": len(links),
            "fittings": summarize_fittings(segments, links),
            "sources_unchanged": all(unchanged),
            "wkt_count": len(wkts),
            "epsg_assigned": None,
            "vertical_datum": None,
            "crs_note": (
                "世界坐标 = 各文件解码 XYZ + 该测站局部原点。输出模型的局部坐标再加 local_origin_world_m 即世界坐标。"
                "未把中央经线改成 117°，未套用 1985 国家高程基准，也未强制平移轨迹。"
            ),
            "disclaimer": "拟合残差不是绝对精度，壳面半径不是 DN。未改源文件。",
            "class_zh": CLASS_ZH,
            "status_zh": STATUS_ZH,
            "segments": [
                {
                    "segment_id": s.segment_id,
                    "logical_id": s.logical_id,
                    "class": s.class_name,
                    "status": s.status,
                    "shell_radius_m": None if s.class_name == "beam_or_column" else s.shell_radius_m,
                    "length_m": s.length_m,
                    "rms_residual_m": s.rms_m,
                    "angular_coverage": s.angular_coverage,
                    "inlier_count": s.inlier_count,
                    "axis_point_world_m": (s.axis_point + origin).tolist(),
                    "axis_direction": s.direction.tolist(),
                }
                for s in segments
            ],
        }
        tick(0.94, "写出逐管 OBJ/GLB、场景和清单")
        write_outputs(out, segments, links, failures, sources, origin, report)
        if write_preview:
            top = render_view(preview_xyz, preview_rgb, segments, mode="top", failures=failures)
            top.save(out / "preview_top.png")
            oblique = render_view(preview_xyz, preview_rgb, segments, mode="oblique")
            oblique.save(out / "preview_oblique.png")
        tick(1.0, f"完成。对象 {len(segments)}，拒绝记录 {len(failures)}，用时 {elapsed:.1f} 秒，峰值内存 {peak:.0f} MB")
        return JobResult(
            output_dir=out,
            origin=origin,
            segments=segments,
            failures=failures,
            links=links,
            preview_xyz=preview_xyz,
            preview_rgb=preview_rgb,
            report=report,
            sources=sources,
            messages=messages,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _points_near_pipes(
    store: TileStore,
    segments: list[Segment],
    margin: float = 0.4,
    cap_points: int = 40_000_000,
) -> np.ndarray:
    keys: set[tuple[int, int]] = set()
    for seg in segments:
        if seg.class_name not in ("pipe", "large_vertical_cylinder", "large_cylinder"):
            continue
        length = max(seg.length_m, 0.0)
        step = max(store.tile_m * 0.5, 0.5)
        n = max(1, int(np.ceil(length / step)))
        rad = max(float(seg.shell_radius_m), float(seg.section_width_m), 0.2) + margin
        for i in range(n + 1):
            s = seg.s_min + (seg.s_max - seg.s_min) * (i / n)
            pt = seg.point_at(s)
            ix = int(np.floor(pt[0] / store.tile_m))
            iy = int(np.floor(pt[1] / store.tile_m))
            span = max(1, int(np.ceil(rad / store.tile_m)))
            for dx in range(-span, span + 1):
                for dy in range(-span, span + 1):
                    keys.add((ix + dx, iy + dy))
    parts = []
    total = 0
    for key in keys:
        data = store.load_tile(key)
        if len(data) == 0:
            continue
        if total > cap_points:
            break
        parts.append(data)
        total += len(data)
    if not parts:
        return np.zeros((0, 3), dtype=np.float64)
    xyz, _rgb, _files = TileStore.unpack(np.concatenate(parts))
    return xyz


def sample_cloud(
    inputs: list[str | Path],
    crop: tuple[float, float, float, float, float, float] | None = None,
    cap: int = 140_000,
    chunk: int = 750_000,
    progress=None,
    cancel=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[SourceInfo]]:
    """流式抽稀，用于提取前预览。返回局部坐标、颜色、原点和文件头。"""
    files = discover_files(list(inputs))
    sources = []
    for path in files:
        info = read_header(path)
        cls_note, rgb_note = sample_notes(path)
        info.classification_note = cls_note
        info.rgb_note = rgb_note
        sources.append(info)
    crop_arr = None if crop is None else np.asarray(crop, dtype=np.float64)
    origin = _origin_from_sources(sources, crop_arr)
    rng = np.random.default_rng(1)
    buf_xyz = np.zeros((0, 3), dtype=np.float32)
    buf_rgb = np.zeros((0, 3), dtype=np.uint8)
    seen = 0
    for index, src in enumerate(sources):
        _check(cancel)
        for xyz, rgb in stream_file(Path(src.path), chunk):
            _check(cancel)
            keep = _in_crop(xyz, crop_arr)
            xyz = xyz[keep] - origin
            rgb = rgb[keep]
            n = len(xyz)
            if n == 0:
                continue
            if len(buf_xyz) < cap:
                take = min(cap - len(buf_xyz), n)
                buf_xyz = np.concatenate((buf_xyz, xyz[:take].astype(np.float32)))
                buf_rgb = np.concatenate((buf_rgb, rgb[:take]))
                xyz = xyz[take:]
                rgb = rgb[take:]
                n = len(xyz)
            seen += n + 0
            seen_total = seen + len(buf_xyz)
            if n and len(buf_xyz):
                prob = cap / float(seen_total)
                pick = rng.random(n) < prob
                if np.any(pick):
                    chosen_xyz = xyz[pick].astype(np.float32)
                    slots = rng.integers(0, len(buf_xyz), size=len(chosen_xyz))
                    buf_xyz[slots] = chosen_xyz
                    buf_rgb[slots] = rgb[pick]
        if progress:
            progress((index + 1) / len(sources), f"预览抽样 {src.name}")
    return buf_xyz, buf_rgb, origin, sources



def run_relink_job(
    result_dir: str | Path,
    output: str | Path,
    inputs: list[str | Path],
    crop: tuple[float, float, float, float, float, float] | None = None,
    params: Params | None = None,
    origin: np.ndarray | None = None,
    progress=None,
    cancel=None,
    write_preview: bool = True,
) -> JobResult:
    """对已有提取结果做壳体延伸和共轴管延长，不重新跑 RANSAC。

    使用原 run_report 里的局部原点和同一世界裁区重新载入点云，写出到新目录。
    不修改源扫描，也不覆盖原结果目录。
    """
    messages: list[str] = []
    t0 = time.perf_counter()
    peak = _rss_mb()

    def tick(frac: float, text: str) -> None:
        nonlocal peak
        peak = max(peak, _rss_mb())
        messages.append(text)
        if progress is not None:
            progress(frac, text)

    src_dir = Path(result_dir)
    report_path = src_dir / "run_report.json"
    pipes_path = src_dir / "pipes.json"
    if not report_path.is_file() or not pipes_path.is_file():
        raise FileNotFoundError(f"在 {src_dir} 找不到 run_report.json 或 pipes.json")
    prev = json.loads(report_path.read_text(encoding="utf-8"))
    params = params or params_from_dict(prev.get("params"))
    if origin is None:
        origin = np.asarray(prev["local_origin_world_m"], dtype=np.float64)
    else:
        origin = np.asarray(origin, dtype=np.float64)
    if crop is None:
        saved = prev.get("crop_world_m")
        if saved:
            crop = tuple(float(v) for v in saved)  # type: ignore[assignment]
    if crop is None:
        raise ValueError("需要 --crop，或原 run_report 中的 crop_world_m")
    crop_arr = np.asarray(crop, dtype=np.float64)

    tick(0.02, "读取已有分段，不重新拟合")
    segments = segments_from_export(pipes_path, origin)
    failures: list[Failure] = []
    fail_path = src_dir / "failures.json"
    if fail_path.is_file():
        failures = failures_from_export(fail_path, origin)

    files = discover_files(list(inputs))
    prev_by_name = {item.get("name"): item for item in prev.get("sources") or [] if item.get("name")}
    sources: list[SourceInfo] = []
    for path in files:
        _check(cancel)
        info = read_header(path)
        st = Path(path).stat()
        info.size_bytes = int(st.st_size)
        info.mtime_ns = int(st.st_mtime_ns)
        prev_src = prev_by_name.get(info.name, {})
        info.sha256 = str(prev_src.get("sha256") or "")
        info.classification_note = str(prev_src.get("classification_note") or "")
        info.rgb_note = str(prev_src.get("rgb_note") or "")
        sources.append(info)
    if not sources:
        raise RuntimeError("没有找到可重新载入的 LAS/LAZ")

    out = assert_output_safe(Path(output), files)
    if out.resolve() == src_dir.resolve():
        raise RuntimeError("relink 必须写到新目录，不能覆盖原提取结果")
    work = out / "_work"
    if work.exists():
        shutil.rmtree(work)
    store = TileStore(work / "tiles", origin, params.tile_m)
    store.preview_cap = params.preview_points
    tiled = 0
    header_points = sum(s.point_count for s in sources)
    try:
        for index, src in enumerate(sources):
            _check(cancel)
            for xyz, rgb in stream_file(Path(src.path), params.chunk_points):
                _check(cancel)
                keep = _in_crop(xyz, crop_arr)
                if not np.any(keep):
                    continue
                tiled += store.add(xyz[keep], rgb[keep], index)
            tick(0.05 + 0.45 * (index + 1) / max(len(sources), 1), f"已载入 {tiled} 点（源文件未改动，未重算 SHA256）")
        store.close()
        peak = max(peak, _rss_mb())
        if store.total == 0:
            raise RuntimeError("裁区或文件内没有可用点")
        tick(0.55, f"点云 {store.total}，开始壳体延伸和共轴管延长")
        segments = apply_axis_cleanup(store, segments, params)
        segments = merge_segments(segments, params_for_post_extend_merge(params))
        segments = drop_elbow_splinters(segments)
        links = assign_ids(segments, params)
        tick(0.82, "检查弯头和支管")
        if uses_incore_cleanup(store.total, params):
            elbow_xyz, _rgb, _files = TileStore.unpack(store.load_all())
        else:
            elbow_xyz = _points_near_pipes(store, segments, cap_points=params.incore_cleanup_points)
        extra, elbow_links, _nlink, _nelbow = find_connections(segments, elbow_xyz, params, len(links) + 1, 1)
        segments.extend(extra)
        links.extend(elbow_links)
        segments = apply_resolved_runs(segments, links)
        failures, failure_summary = _dedup_failures(failures, origin_z=float(origin[2]))
        preview_xyz = store.preview_xyz().astype(np.float32, copy=True)
        preview_rgb = store.preview_rgb().copy()
        unchanged = []
        for src in sources:
            st = Path(src.path).stat()
            unchanged.append(st.st_size == src.size_bytes and st.st_mtime_ns == src.mtime_ns)
        elapsed = time.perf_counter() - t0
        peak = max(peak, _rss_mb())
        summary = _count_summary(segments)
        report = {
            "schema": "pipeextract.run.v1",
            "version": __version_report__,
            "commit": commit_id(),
            "rng_seed": int(params.rng_seed),
            "params": asdict(params),
            "runtime": {
                "python": sys.version,
                "implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "machine": platform.machine(),
                "numpy": np.__version__,
            },
            "sources": prev.get("sources") or [],
            "reproducibility": prev.get("reproducibility"),
            "seconds": round(elapsed, 3),
            "peak_rss_mb": round(peak, 1),
            "header_point_count": header_points,
            "points_used": int(store.total),
            "tile_count": len(store.tile_keys()),
            "tile_m": params.tile_m,
            "local_origin_world_m": origin.tolist(),
            "crop_world_m": [float(v) for v in crop],
            "relink_of": str(src_dir),
            "relink_note": (
                "未重新做 RANSAC 提取。沿已有轴线用同一世界裁区的点云延伸大壳体和共轴工艺管，再合并。"
                "平行管不会合并。这不是罐体提取。"
            ),
            "axis_cleanup": (
                "extend_large_shells 和 extend_pipes 在任意规模点云上都会运行。"
                f" 点数不超过 {params.incore_cleanup_points} 时整云载入，否则按轴线邻域取点。"
            ),
            "counts": summary,
            "segment_count": len(segments),
            "failure_count": len(failures),
            "failure_total": failure_summary["failure_total"],
            "failure_listed": failure_summary["failure_listed"],
            "failure_truncated": failure_summary["failure_truncated"],
            "failure_by_reason": failure_summary["failure_by_reason"],
            "failure_z_bands_m": failure_summary["failure_z_bands_m"],
            "failure_recording": failure_summary["failure_recording"],
            "link_count": len(links),
            "fittings": summarize_fittings(segments, links),
            "sources_unchanged": all(unchanged),
            "wkt_count": prev.get("wkt_count"),
            "epsg_assigned": prev.get("epsg_assigned"),
            "vertical_datum": prev.get("vertical_datum"),
            "crs_note": prev.get("crs_note"),
            "disclaimer": "拟合残差不是绝对精度，壳面半径不是 DN。未改源文件。未重跑提取，只做轴线延伸与合并。",
            "class_zh": CLASS_ZH,
            "status_zh": STATUS_ZH,
            "segments": [
                {
                    "segment_id": s.segment_id,
                    "logical_id": s.logical_id,
                    "class": s.class_name,
                    "status": s.status,
                    "shell_radius_m": None if s.class_name == "beam_or_column" else s.shell_radius_m,
                    "length_m": s.length_m,
                    "rms_residual_m": s.rms_m,
                    "angular_coverage": s.angular_coverage,
                    "inlier_count": s.inlier_count,
                    "axis_point_world_m": (s.axis_point + origin).tolist(),
                    "axis_direction": s.direction.tolist(),
                }
                for s in segments
            ],
        }
        tick(0.92, "写出逐管 OBJ/GLB、场景和清单")
        write_outputs(out, segments, links, failures, sources, origin, report)
        if write_preview:
            top = render_view(preview_xyz, preview_rgb, segments, mode="top", failures=failures)
            top.save(out / "preview_top.png")
            oblique = render_view(preview_xyz, preview_rgb, segments, mode="oblique")
            oblique.save(out / "preview_oblique.png")
        tick(1.0, f"完成。对象 {len(segments)}，拒绝记录 {len(failures)}，用时 {elapsed:.1f} 秒，峰值内存 {peak:.0f} MB")
        return JobResult(
            output_dir=out,
            origin=origin,
            segments=segments,
            failures=failures,
            links=links,
            preview_xyz=preview_xyz,
            preview_rgb=preview_rgb,
            report=report,
            sources=sources,
            messages=messages,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)

"""命令行：无参数打开界面，extract 做批处理。"""

from __future__ import annotations

import argparse
import sys

from .config import Params


def _build_params(args) -> Params:
    params = Params()
    mapping = {
        "tile_m": "tile_m",
        "voxel_m": "voxel_m",
        "residual_abs_m": "residual_abs_m",
        "r_min_m": "r_min_m",
        "r_max_m": "r_max_m",
        "large_r_m": "large_r_m",
        "min_length_m": "min_length_m",
    }
    for arg_name, field in mapping.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            setattr(params, field, value)
    return params


def cmd_extract(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="pipeextract extract", description="从 LAS/LAZ 提取直管并写出逐段模型")
    parser.add_argument("--input", action="append", default=[], help="LAS/LAZ 文件或文件夹，可重复")
    parser.add_argument("--output", required=True, help="与源数据分开的输出目录")
    parser.add_argument("--crop", nargs=6, type=float, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    parser.add_argument("--tile-m", type=float)
    parser.add_argument("--voxel-m", type=float)
    parser.add_argument("--residual-abs-m", type=float)
    parser.add_argument("--r-min-m", type=float)
    parser.add_argument("--r-max-m", type=float)
    parser.add_argument("--large-r-m", type=float)
    parser.add_argument("--min-length-m", type=float)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument(
        "--allow-full-cloud",
        action="store_true",
        help="点数达到未验收全场规模且没有裁区时，显式继续。不加此参数则取消。",
    )
    args = parser.parse_args(argv)
    if not args.input:
        parser.error("至少给一个 --input")
    from .fullcloud import full_cloud_warning
    from .io_las import discover_files, read_header

    if args.crop is None and not args.allow_full_cloud:
        total = sum(read_header(path).point_count for path in discover_files(args.input))
        warning = full_cloud_warning(total, cropped=False, allow=False)
        if warning:
            print(warning, file=sys.stderr)
            print("若仍要跑全场，请加上 --allow-full-cloud。当前已取消。", file=sys.stderr)
            return 2
    from .pipeline import run_job

    def progress(frac: float, text: str) -> None:
        print(f"[{frac * 100:5.1f}%] {text}", flush=True)

    result = run_job(
        args.input,
        args.output,
        params=_build_params(args),
        crop=tuple(args.crop) if args.crop else None,
        progress=progress,
        write_preview=not args.no_preview,
    )
    counts = result.report.get("counts", {})
    total = result.report.get("failure_total", result.report["failure_count"])
    listed = result.report["failure_count"]
    reject = f"拒绝 {total}"
    if total != listed:
        reject += f"（清单列出 {listed}，截断 {result.report.get('failure_truncated', 0)}）"
    print(
        f"完成：对象 {result.report['segment_count']}，{reject}，"
        f"用时 {result.report['seconds']} 秒，峰值内存 {result.report['peak_rss_mb']} MB"
    )
    print(f"分类计数：{counts}")
    print(f"输出：{result.output_dir}")
    print("壳面半径不是 DN，拟合残差不是绝对精度。源文件未修改。")
    return 0


def cmd_relink(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="pipeextract relink",
        description="对已有提取结果沿轴线延长壳体和共轴工艺管，不重新跑 RANSAC，写出到新目录",
    )
    parser.add_argument("--from", dest="result_dir", required=True, help="已有 run_report.json / pipes.json 的结果目录")
    parser.add_argument("--input", action="append", default=[], help="与原提取相同的 LAS/LAZ 文件或文件夹，可重复")
    parser.add_argument("--output", required=True, help="新的输出目录，不能覆盖原结果目录")
    parser.add_argument("--crop", nargs=6, type=float, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args(argv)
    if not args.input:
        parser.error("至少给一个 --input，用于按原裁区重新载入点云")
    from .pipeline import run_relink_job

    def progress(frac: float, text: str) -> None:
        print(f"[{frac * 100:5.1f}%] {text}", flush=True)

    result = run_relink_job(
        args.result_dir,
        args.output,
        args.input,
        crop=tuple(args.crop) if args.crop else None,
        progress=progress,
        write_preview=not args.no_preview,
    )
    counts = result.report.get("counts", {})
    print(
        f"完成：对象 {result.report['segment_count']}，"
        f"用时 {result.report['seconds']} 秒，峰值内存 {result.report['peak_rss_mb']} MB"
    )
    print(f"分类计数：{counts}")
    print(f"输出：{result.output_dir}")
    print("未重新提取。壳面半径不是 DN。源文件未修改。")
    return 0


def cmd_headers(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="pipeextract headers")
    parser.add_argument("--input", action="append", required=True)
    args = parser.parse_args(argv)
    from .io_las import discover_files, read_header, sample_notes

    for path in discover_files(args.input):
        info = read_header(path)
        cls_note, rgb_note = sample_notes(path)
        print(f"{info.name}")
        print(f"  点数 {info.point_count}  LAS {info.version}  点格式 {info.point_format}")
        print(f"  点数 采用 {info.point_count}  文件头 {info.point_count_header}  按大小 {info.point_count_from_size}")
        print(f"  scale {info.scales}")
        print(f"  header offset {info.offsets}")
        print(f"  测站原点 {info.station_origin}  来源 {info.origin_source}")
        print(f"  文件头范围（未加原点） {info.mins} .. {info.maxs}")
        print(f"  世界范围 {info.world_mins} .. {info.world_maxs}")
        print(f"  {cls_note}；{rgb_note}")
        print(f"  WKT {'有' if info.wkt else '无'}")
        if info.crs_note:
            print(f"  {info.crs_note}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] == "gui":
        from .ui import run_app

        return run_app()
    if argv[0] == "extract":
        return cmd_extract(argv[1:])
    if argv[0] == "relink":
        return cmd_relink(argv[1:])
    if argv[0] == "headers":
        return cmd_headers(argv[1:])
    if argv[0] == "trace":
        return cmd_trace(argv[1:])
    if argv[0] == "seg-train":
        from .seg.train import main as seg_train_main

        return seg_train_main(argv[1:])
    if argv[0] == "seg-infer":
        from .seg.infer import main as seg_infer_main

        return seg_infer_main(argv[1:])
    print("用法：pipeextract            打开中文界面")
    print("      pipeextract extract --input 文件或目录 --output 独立目录")
    print("      pipeextract relink --from 已有结果目录 --input 文件或目录 --output 新目录 --crop ...")
    print("      pipeextract trace --input LAS --output 目录 --seed X Y Z [--posl 轨迹]")
    print("      pipeextract headers --input 文件或目录")
    print("      pipeextract seg-train --data PSNet5目录 --output 独立目录 [--dry-run]")
    print("      pipeextract seg-infer --input LAS --checkpoint 权重.pt --output 独立目录")
    return 2


def cmd_trace(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="pipeextract trace")
    parser.add_argument("--input", action="append", required=True, help="LAS/LAZ 文件或文件夹，可重复；不同测站会各自加原点后进入同一世界坐标")
    parser.add_argument("--output", required=True)
    parser.add_argument("--posl", default="")
    parser.add_argument("--seed", nargs=3, action="append", type=float, default=[])
    parser.add_argument("--box", nargs=6, type=float, default=None)
    args = parser.parse_args(argv)
    import numpy as np
    from pathlib import Path

    from .export import write_outputs
    from .models import SourceInfo
    from .io_las import discover_files, resolve_station_origin
    from .posl import discover_posl, load_posl, usable_trajectory
    from .trace import load_las_many, load_las_with_time, trace_box, trace_seed

    inputs = discover_files(list(args.input))
    xyz, times, _rgb, metas = load_las_many([str(p) for p in inputs])
    for meta in metas:
        origin = meta["origin"]
        print(
            f"{Path(meta['path']).name}: 测站原点 ({origin[0]:.3f}, {origin[1]:.3f}, {origin[2]:.3f}) "
            f"来源 {meta['source']}，{meta['point_count']} 点"
        )
    posl_path = args.posl or ""
    if not posl_path:
        found = discover_posl(inputs[0])
        posl_path = "" if found is None else str(found)
    trajectory = load_posl(posl_path) if posl_path else None
    trajectory, overlap = usable_trajectory(trajectory, times)
    if trajectory is None:
        print(overlap.get("reason") or "没有 PosL，按点云形状追踪，不做朝向过滤。")
        if overlap.get("traj_min") is not None:
            print(
                f"点云 gps_time {overlap['cloud_min']:.3f}..{overlap['cloud_max']:.3f}，"
                f"PosL {overlap['traj_min']:.3f}..{overlap['traj_max']:.3f}，不强制对齐。"
            )
    else:
        print(f"轨迹 {len(trajectory)} 条，时间与 gps_time 直接插值。重叠 {overlap['overlap_s']:.1f} 秒。")
    segments = []
    if args.box is not None:
        result = trace_box(xyz, tuple(args.box), times, trajectory)
        print(result.message)
        segments.extend(result.segments)
    for seed in args.seed:
        result = trace_seed(xyz, np.array(seed, dtype=np.float64), None, times, trajectory)
        print(result.message)
        segments.extend(result.segments)
    if not segments:
        print("没有追踪到管段。")
        return 2
    origin = np.floor(xyz.min(axis=0))
    local = []
    for index, seg in enumerate(segments, start=1):
        copied = seg.copy()
        copied.axis_point = seg.axis_point - origin
        copied.logical_id = f"G{index:04d}"
        copied.segment_id = f"{copied.logical_id}-S01"
        local.append(copied)
    source = SourceInfo(
        path=str(inputs[0]),
        name=Path(inputs[0]).name,
        point_count=len(xyz),
        version="1.2",
        point_format=3,
        scales=(0.0001, 0.0001, 0.0001),
        offsets=(0.0, 0.0, 0.0),
        mins=tuple(float(v) for v in xyz.min(0)),
        maxs=tuple(float(v) for v in xyz.max(0)),
        wkt="",
        vlrs=[],
    )
    report = {
        "schema": "pipeextract.guided.v1",
        "segment_count": len(local),
        "posl": None if trajectory is None else trajectory.path,
        "disclaimer": "半径不是 DN，拟合残差不是测绘精度。轨迹是仪器位置，不是管道中心线。",
    }
    write_outputs(Path(args.output), local, [], [], [source], origin, report)
    print(f"已写出 {len(local)} 段到 {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

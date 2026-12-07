"""在世界坐标 LAS/裁区上运行五类分割，可选地把 pipe 点交给圆柱拟合。

坐标保持真实世界米制：每个输入文件按 scale/offset 解码后再加该测站原点。
已经是世界坐标、没有测站原点的裁区（原点为零）不会被再次平移。
输出必须写到与源扫描分开的目录。不修改源文件。不是罐体工具。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .classes import PSNET5_CLASSES, PSNET5_CLASS_TO_ID


def _device(name: str, allow_cpu: bool):
    import torch

    if name == "cpu":
        return torch.device("cpu")
    if name in ("cuda", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if name == "auto" or allow_cpu:
            import torch.backends

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        raise SystemExit("未检测到 CUDA。推理可加 --allow-cpu（或 --device auto）。")
    return torch.device(name)


def _voxel_unique(xyz: np.ndarray, voxel_m: float) -> tuple[np.ndarray, np.ndarray]:
    keys = np.floor((xyz - xyz.min(axis=0)) / max(voxel_m, 1e-6)).astype(np.int64)
    span = keys.max(axis=0) + 1
    hid = keys[:, 0] + keys[:, 1] * span[0] + keys[:, 2] * span[0] * span[1]
    _, first, inv = np.unique(hid, return_index=True, return_inverse=True)
    return first, inv


def predict_cloud(
    model,
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    *,
    device,
    num_points: int = 15_000,
    voxel_m: float = 0.04,
    sphere_radius_m: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """返回每点类别 id 与最大 softmax。先 体素再球推理，再映射回原点数。"""
    import torch
    import torch.nn.functional as F

    n = len(xyz)
    votes = np.zeros((n, len(PSNET5_CLASSES)), dtype=np.float64)
    first, inv = _voxel_unique(xyz, voxel_m)
    v_xyz = xyz[first]
    v_rgb = None if rgb is None else rgb[first]
    # 球心：体素点再抽样，保证覆盖
    step = max(int(len(v_xyz) * voxel_m / max(sphere_radius_m, 1e-3) * 0.25), 1)
    centers = np.arange(0, len(v_xyz), step)
    model.eval()
    with torch.no_grad():
        for ci in centers:
            center = v_xyz[int(ci)]
            dist = np.linalg.norm(v_xyz - center, axis=1)
            sel = np.flatnonzero(dist <= sphere_radius_m)
            if len(sel) < 32:
                continue
            if len(sel) > num_points:
                # 均匀下采样，不引入训练 rng 偏差以外的随机也可固定
                pick = sel[np.linspace(0, len(sel) - 1, num_points).astype(np.int64)]
            else:
                pick = sel
            pts = (v_xyz[pick] - center).astype(np.float32)
            tensor = torch.from_numpy(pts).unsqueeze(0).to(device)
            feat = None
            if model.in_channels == 6:
                if v_rgb is None:
                    colors = np.zeros((len(pick), 3), dtype=np.float32)
                else:
                    colors = (v_rgb[pick] / 255.0).astype(np.float32)
                feat = torch.from_numpy(colors).unsqueeze(0).to(device)
            logits = model(tensor, feat)[0].cpu()
            prob = F.softmax(logits, dim=-1).numpy()
            # 映射到体素下标 pick，再累加到原始点（经 inv）
            # 先累到体素
            # votes 是原始点数。体素 first[pick] 是原始下标
            src = first[pick]
            votes[src] += prob
    # 同一体素的其他点共享中心预测：把有票的体素代表分发给 inv
    voxel_votes = np.zeros((len(first), len(PSNET5_CLASSES)), dtype=np.float64)
    voxel_votes[inv] = votes  # 错了：votes 在原始点，只有 first 位置有票
    # 正确：把 first 位置的票按 inv 广播
    seed = votes[first]
    empty = seed.sum(axis=1) <= 0
    if empty.any():
        # 最近已投票体素
        filled = np.flatnonzero(~empty)
        if len(filled):
            from scipy.spatial import cKDTree

            tree = cKDTree(v_xyz[filled])
            _, nn = tree.query(v_xyz[empty], k=1, workers=-1)
            seed[empty] = seed[filled[nn]]
    full = seed[inv]
    conf = full.max(axis=1)
    labels = full.argmax(axis=1).astype(np.int32)
    # 仍全零则标为不确定：保持 argmax 但 conf=0
    return labels, conf.astype(np.float32)


def write_labeled_las(source_path: Path, dest_path: Path, labels: np.ndarray, conf: np.ndarray) -> None:
    import laspy

    las = laspy.read(source_path)
    n = len(las.points)
    if n != len(labels):
        raise ValueError(f"标签数 {len(labels)} 与 LAS 点数 {n} 不一致，未写文件")
    las.classification = np.clip(labels, 0, 31).astype(np.uint8)
    las.user_data = np.clip(np.round(conf * 255.0), 0, 255).astype(np.uint8)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    las.write(dest_path)


def run_infer(
    inputs: list[str],
    output: str,
    checkpoint: str,
    *,
    device_name: str = "auto",
    allow_cpu: bool = True,
    voxel_m: float = 0.04,
    num_points: int = 15_000,
    sphere_radius_m: float = 2.0,
    fit: bool = True,
    conf_threshold: float = 0.55,
    write_preview: bool = True,
) -> dict:
    import torch

    from pipeextract.config import Params
    from pipeextract.export import write_outputs
    from pipeextract.io_las import discover_files, read_header
    from pipeextract.merge import assign_ids, merge_segments
    from pipeextract.trace import load_las_many

    from .model import load_checkpoint
    from .fit_hook import segments_from_prediction

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    files = discover_files(inputs)
    if not files:
        raise SystemExit("没有找到 LAS/LAZ")
    device = _device(device_name, allow_cpu=allow_cpu)
    model, blob = load_checkpoint(checkpoint, map_location="cpu")
    model.to(device)
    model.eval()
    xyz, _times, rgb, metas = load_las_many([str(p) for p in files])
    if rgb is not None and rgb.max() > 1:
        rgb = rgb.astype(np.float32)
    labels, conf = predict_cloud(
        model,
        xyz,
        rgb,
        device=device,
        num_points=num_points,
        voxel_m=voxel_m,
        sphere_radius_m=sphere_radius_m,
    )
    counts = {name: int((labels == i).sum()) for i, name in enumerate(PSNET5_CLASSES)}
    origin = np.floor(xyz.min(axis=0))
    local_xyz = xyz - origin
    # 单文件且点数吻合时写出带标签的 LAS 副本（不改源）
    labeled_path = None
    if len(files) == 1:
        try:
            labeled_path = out / f"{files[0].stem}_psnet5_labels.las"
            write_labeled_las(files[0], labeled_path, labels, conf)
        except Exception as exc:
            labeled_path = None
            labeled_error = str(exc)
        else:
            labeled_error = None
    else:
        labeled_error = "多输入未写单文件标签 LAS"
        np.savez_compressed(out / "psnet5_labels.npz", xyz=xyz, labels=labels, conf=conf)

    report = {
        "schema": "pipeextract.seg.infer.v1",
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": blob.get("epoch"),
        "checkpoint_metrics": blob.get("metrics"),
        "device": str(device),
        "n_points": int(len(xyz)),
        "class_counts": counts,
        "mean_max_softmax": float(np.mean(conf)) if len(conf) else 0.0,
        "conf_threshold": conf_threshold,
        "world_min_m": xyz.min(axis=0).tolist(),
        "world_max_m": xyz.max(axis=0).tolist(),
        "local_origin_world_m": origin.tolist(),
        "sources": [
            {
                "path": m["path"],
                "station_origin_m": list(m.get("origin", (0.0, 0.0, 0.0))),
                "origin_source": m.get("source"),
                "point_count": m["point_count"],
            }
            for m in metas
        ],
        "labeled_las": None if labeled_path is None else str(labeled_path),
        "labeled_las_error": labeled_error,
        "note": "坐标是世界米制。tank / pump 不会进入罐体提取，只进入待人工。",
    }

    segments, failures, hook_info = [], [], {}
    if fit:
        segments, failures, hook_info = segments_from_prediction(
            local_xyz,
            labels,
            conf,
            params=Params(),
            conf_threshold=conf_threshold,
        )
        segments = merge_segments(segments, Params())
        links = assign_ids(segments, Params())
        report["fit"] = hook_info
        report["segment_count"] = len(segments)
        report["failure_count"] = len(failures)
        sources = [read_header(p) for p in files]
        write_outputs(out, segments, links, failures, sources, origin, report)
    else:
        (out / "infer_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if write_preview and len(xyz):
        _write_simple_preview(out / "preview_top_seg.png", xyz, labels)

    if fit:
        (out / "infer_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _write_simple_preview(path: Path, xyz: np.ndarray, labels: np.ndarray) -> None:
    from PIL import Image

    palette = np.array(
        [
            [220, 80, 40],
            [80, 80, 180],
            [80, 160, 80],
            [200, 180, 40],
            [40, 120, 160],
        ],
        dtype=np.uint8,
    )
    mins, maxs = xyz.min(0), xyz.max(0)
    w = 1000
    scale = w / max(maxs[0] - mins[0], 1e-3)
    h = max(int(round((maxs[1] - mins[1]) * scale)), 1)
    px = np.clip(((xyz[:, 0] - mins[0]) * scale).astype(np.int32), 0, w - 1)
    py = np.clip(((maxs[1] - xyz[:, 1]) * scale).astype(np.int32), 0, h - 1)
    order = np.argsort(xyz[:, 2])
    img = np.full((h, w, 3), 20, dtype=np.uint8)
    img[py[order], px[order]] = palette[labels[order] % len(palette)]
    Image.fromarray(img, "RGB").save(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="pipeextract seg-infer",
        description="用已训练的 PSNet5 权重标注世界坐标 LAS，并可把 pipe 点交给圆柱拟合。",
    )
    p.add_argument("--input", action="append", default=[], help="LAS/LAZ 文件或文件夹，可重复")
    p.add_argument("--checkpoint", required=True, help="seg-train 写出的 best.pt / last.pt")
    p.add_argument("--output", required=True, help="与源扫描分开的输出目录")
    p.add_argument("--device", default="auto")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--voxel-m", type=float, default=0.04)
    p.add_argument("--num-points", type=int, default=15_000)
    p.add_argument("--sphere-radius-m", type=float, default=2.0)
    p.add_argument("--conf-threshold", type=float, default=0.55)
    p.add_argument("--no-fit", action="store_true", help="只写标签，不调用圆柱拟合")
    p.add_argument("--no-preview", action="store_true")
    args = p.parse_args(argv)
    if not args.input:
        p.error("至少给一个 --input")
    report = run_infer(
        args.input,
        args.output,
        args.checkpoint,
        device_name=args.device,
        allow_cpu=args.allow_cpu or args.device in ("cpu", "auto"),
        voxel_m=args.voxel_m,
        num_points=args.num_points,
        sphere_radius_m=args.sphere_radius_m,
        fit=not args.no_fit,
        conf_threshold=args.conf_threshold,
        write_preview=not args.no_preview,
    )
    print(json.dumps({k: report[k] for k in report if k not in {"sources"}}, ensure_ascii=False, indent=2)[:4000])
    print(f"输出：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

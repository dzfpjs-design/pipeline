"""在 PSNet5 上训练五类分割网络。默认目标设备是 CUDA（RTX 4090）。

发表风格的默认日程（参考 ResPointNet++ / 后续 PSNet5 复现，而非凭空发明数据集）：
- 留出 Area_3 做验证，其余 Area 训练
- 体素 0.04 m，球半径 2 m，每球 15_000 点
- 40 个 epoch，Adam，学习率 1e-3，余弦退火
- 类别权重 1/(freq+0.02)，标签平滑 0.2

没有数据集、没有通过检查时不会开始训练。不要在没有用户提供的 PSNet5
和 GPU 计划时启动多日训练。本脚本不是罐体工具。
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .classes import PSNET5_CLASSES
from .dataset import class_weights, discover_psnet5_root, iter_spheres, load_psnet5


@dataclass
class TrainConfig:
    data: str
    output: str
    test_area: str = "Area_3"
    epochs: int = 40
    batch_size: int = 8
    num_points: int = 15_000
    sphere_radius_m: float = 2.0
    voxel_m: float = 0.04
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.2
    spheres_per_epoch: int = 64
    device: str = "cuda"
    allow_cpu: bool = False
    seed: int = 7
    in_channels: int = 3
    resume: str = ""


def _resolve_device(cfg: TrainConfig):
    import torch

    if cfg.device == "cpu":
        if not cfg.allow_cpu:
            raise SystemExit("默认拒绝在 CPU 上训练。若只做短烟雾测试，请加 --allow-cpu。")
        return torch.device("cpu")
    if cfg.device in ("cuda", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if cfg.device == "auto" and cfg.allow_cpu:
            return torch.device("cpu")
        raise SystemExit(
            "未检测到 CUDA。本训练脚本面向 RTX 4090。"
            "加上 --allow-cpu 仅用于短测试。"
        )
    return torch.device(cfg.device)


def _batches(rooms, cfg: TrainConfig, rng: np.random.Generator):
    import torch

    buf_xyz, buf_lab, buf_rgb = [], [], []
    have_rgb = cfg.in_channels == 6
    produced = 0
    room_order = rng.permutation(len(rooms))
    for ri in room_order:
        room = rooms[int(ri)]
        rgb = room.rgb if have_rgb else None
        if have_rgb and rgb is None:
            rgb = np.zeros((len(room.xyz), 3), dtype=np.float32)
        per_room = max(1, cfg.spheres_per_epoch // max(len(rooms), 1) + 1)
        for sample in iter_spheres(
            room.xyz,
            room.labels,
            rgb,
            radius=cfg.sphere_radius_m,
            n_points=cfg.num_points,
            voxel_m=cfg.voxel_m,
            rng=rng,
            max_spheres=per_room,
        ):
            buf_xyz.append(sample["xyz"])
            buf_lab.append(sample["labels"])
            if have_rgb:
                buf_rgb.append(sample["rgb"] / 255.0)
            if len(buf_xyz) == cfg.batch_size:
                xyz = torch.from_numpy(np.stack(buf_xyz))
                lab = torch.from_numpy(np.stack(buf_lab))
                feat = torch.from_numpy(np.stack(buf_rgb)) if have_rgb else None
                yield xyz, feat, lab
                produced += cfg.batch_size
                buf_xyz, buf_lab, buf_rgb = [], [], []
                if produced >= cfg.spheres_per_epoch:
                    return
    if buf_xyz and (len(buf_xyz) >= 2 or cfg.batch_size == 1):
        xyz = torch.from_numpy(np.stack(buf_xyz))
        lab = torch.from_numpy(np.stack(buf_lab))
        feat = torch.from_numpy(np.stack(buf_rgb)) if have_rgb and buf_rgb else None
        yield xyz, feat, lab


def _iou_from_cm(cm: np.ndarray) -> dict:
    iou = []
    for i in range(cm.shape[0]):
        inter = cm[i, i]
        union = cm[i, :].sum() + cm[:, i].sum() - inter
        iou.append(float(inter / union) if union > 0 else 0.0)
    return {
        "mIoU": float(np.mean(iou)) if iou else 0.0,
        "per_class_iou": {PSNET5_CLASSES[i]: iou[i] for i in range(len(iou))},
        "overall_acc": float(cm.trace() / cm.sum()) if cm.sum() else 0.0,
    }


def _evaluate(model, rooms, cfg: TrainConfig, device, rng: np.random.Generator) -> dict:
    import torch

    n = len(PSNET5_CLASSES)
    cm = np.zeros((n, n), dtype=np.int64)
    model.eval()
    eval_cfg = TrainConfig(**{**asdict(cfg), "batch_size": max(1, min(cfg.batch_size, 4)), "spheres_per_epoch": 16})
    with torch.no_grad():
        for xyz, feat, lab in _batches(rooms, eval_cfg, rng):
            xyz = xyz.to(device)
            feat = None if feat is None else feat.to(device)
            pred = model(xyz, feat).argmax(dim=-1).cpu().numpy().reshape(-1)
            target = lab.numpy().reshape(-1)
            mask = (target >= 0) & (target < n)
            pred = pred[mask]
            target = target[mask]
            for t, p in zip(target, pred):
                cm[int(t), int(p)] += 1
    return _iou_from_cm(cm)


def train(cfg: TrainConfig) -> int:
    import torch
    import torch.nn.functional as F

    from .model import build_model, load_checkpoint, save_checkpoint

    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(cfg)
    dataset = load_psnet5(cfg.data)
    train_rooms, val_rooms = dataset.split_by_area(cfg.test_area)
    if not train_rooms:
        raise SystemExit(f"训练集为空：检查 --test-area {cfg.test_area} 与数据分区")
    hist = dataset.class_histogram()
    weights = class_weights(hist)
    rng = np.random.default_rng(cfg.seed)
    model = build_model(in_channels=cfg.in_channels)
    start_epoch = 1
    if cfg.resume:
        model, blob = load_checkpoint(cfg.resume, map_location="cpu")
        start_epoch = int(blob.get("epoch", 0)) + 1
    model.to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg.epochs)
    w = torch.tensor(weights, dtype=torch.float32, device=device)
    best_miou = -1.0
    history = []
    print(
        f"PSNet5 根目录 {dataset.root}，房间 {len(dataset.rooms)}，点 {dataset.n_points}，"
        f"训练 {len(train_rooms)} 间，验证 {len(val_rooms)} 间，设备 {device}",
        flush=True,
    )
    print(f"类别计数 {hist}  权重 {weights.tolist()}", flush=True)
    t0 = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        losses = []
        for xyz, feat, lab in _batches(train_rooms, cfg, rng):
            xyz = xyz.to(device)
            lab = lab.to(device)
            feat = None if feat is None else feat.to(device)
            logits = model(xyz, feat)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                lab.reshape(-1),
                weight=w,
                label_smoothing=cfg.label_smoothing,
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss.item()))
        sched.step()
        metrics = {"epoch": epoch, "train_loss": float(np.mean(losses) if losses else 0.0)}
        if val_rooms:
            metrics.update(_evaluate(model, val_rooms, cfg, device, rng))
        history.append(metrics)
        save_checkpoint(out / "last.pt", model, epoch=epoch, metrics=metrics, config=asdict(cfg))
        tag = f"epoch {epoch}/{cfg.epochs} loss {metrics['train_loss']:.4f}"
        if "mIoU" in metrics:
            tag += f" mIoU {metrics['mIoU']:.4f} OA {metrics['overall_acc']:.4f}"
        print(tag, flush=True)
        if val_rooms and metrics["mIoU"] >= best_miou:
            best_miou = metrics["mIoU"]
            save_checkpoint(out / "best.pt", model, epoch=epoch, metrics=metrics, config=asdict(cfg))
        elif not val_rooms:
            save_checkpoint(out / "best.pt", model, epoch=epoch, metrics=metrics, config=asdict(cfg))
    report = {
        "schema": "pipeextract.seg.train.v1",
        "dataset_root": str(dataset.root),
        "n_points": dataset.n_points,
        "class_histogram": hist,
        "class_weights": weights.tolist(),
        "config": asdict(cfg),
        "history": history,
        "seconds": round(time.time() - t0, 2),
        "device": str(device),
        "note": "五类工业构件分割。tank 不是罐体提取结果。官方 ResPointNet++ 权重仍未发布。",
    }
    (out / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"写出 {out / 'train_report.json'}", flush=True)
    return 0


def dry_run(cfg: TrainConfig) -> int:
    root = discover_psnet5_root(cfg.data)
    plan = {
        "schema": "pipeextract.seg.train.dry_run.v1",
        "would_train": False,
        "data": cfg.data,
        "data_found": root is not None,
        "data_root": None if root is None else str(root),
        "output": cfg.output,
        "config": asdict(cfg),
        "schedule": {
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "num_points": cfg.num_points,
            "sphere_radius_m": cfg.sphere_radius_m,
            "voxel_m": cfg.voxel_m,
            "test_area": cfg.test_area,
            "device": cfg.device,
        },
        "note": "仅打印计划，未开始训练，未下载数据。",
    }
    if root is not None:
        dataset = load_psnet5(root)
        train_rooms, val_rooms = dataset.split_by_area(cfg.test_area)
        plan.update(
            {
                "n_points": dataset.n_points,
                "n_rooms": len(dataset.rooms),
                "areas": dataset.areas(),
                "n_train_rooms": len(train_rooms),
                "n_val_rooms": len(val_rooms),
                "class_histogram": dataset.class_histogram(),
                "class_weights": class_weights(dataset.class_histogram()).tolist(),
                "skipped_files": dataset.skipped_files,
            }
        )
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0 if root is not None else 2


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pipeextract seg-train",
        description="在用户提供的 PSNet5 上训练五类分割（默认 CUDA）。默认不在缺数据或缺 GPU 时开始训练。",
    )
    p.add_argument("--data", required=True, help="PSNet5 根目录（含 Area_1.. 与 Annotations）")
    p.add_argument("--output", required=True, help="与源数据分开的输出目录（权重与训练报告）")
    p.add_argument("--test-area", default="Area_3")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-points", type=int, default=15_000)
    p.add_argument("--sphere-radius-m", type=float, default=2.0)
    p.add_argument("--voxel-m", type=float, default=0.04)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda", help="cuda（默认）、auto 或 cpu（需 --allow-cpu）")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--in-channels", type=int, default=3, choices=[3, 6])
    p.add_argument("--resume", default="")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--spheres-per-epoch", type=int, default=64)
    p.add_argument("--dry-run", action="store_true", help="只检查数据与日程，不训练")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = TrainConfig(
        data=args.data,
        output=args.output,
        test_area=args.test_area,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_points=args.num_points,
        sphere_radius_m=args.sphere_radius_m,
        voxel_m=args.voxel_m,
        lr=args.lr,
        device=args.device,
        allow_cpu=args.allow_cpu,
        in_channels=args.in_channels,
        resume=args.resume,
        seed=args.seed,
        spheres_per_epoch=args.spheres_per_epoch,
    )
    if args.dry_run:
        return dry_run(cfg)
    if discover_psnet5_root(cfg.data) is None:
        print(f"未找到 PSNet5：{cfg.data}。不会开始训练。", file=__import__("sys").stderr)
        return 2
    return train(cfg)


if __name__ == "__main__":
    raise SystemExit(main())

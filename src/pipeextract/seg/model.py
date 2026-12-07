"""纯 PyTorch 的轻量点云分割网络（PointNet++ SSG 风格），不编译自定义 CUDA 算子。

在 RTX 4090 上用 CUDA 训练；没有 torch 时本模块不可导入，几何提取不受影响。
这不是官方 ResPointNet++（其自定义 CUDA 算子与权重仍未发布）。
"""

from __future__ import annotations

from typing import Any

from .classes import PSNET5_CLASSES

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - 可选依赖
    raise ImportError(
        "语义分割需要可选依赖 torch。几何提取不需要它。安装：pip install torch"
    ) from exc


def _mlp(channels: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(channels, channels[1:]):
        layers.extend([nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)])
    return nn.Sequential(*layers)


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """xyz: (B, N, 3) -> indices (B, npoint)"""
    b, n, _ = xyz.shape
    npoint = min(npoint, n)
    device = xyz.device
    centroids = torch.zeros(b, npoint, dtype=torch.long, device=device)
    dist = torch.full((b, n), 1e10, device=device)
    farthest = torch.zeros(b, dtype=torch.long, device=device)
    for i in range(b):
        farthest[i] = 0
    batch_indices = torch.arange(b, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)
        d = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = d < dist
        dist = torch.where(mask, d, dist)
        farthest = torch.max(dist, dim=-1).indices
    return centroids


def knn_indices(xyz: torch.Tensor, query: torch.Tensor, k: int) -> torch.Tensor:
    """xyz (B,N,3), query (B,S,3) -> (B,S,k)"""
    dist = torch.cdist(query, xyz)
    k = min(k, xyz.shape[1])
    return dist.topk(k, dim=-1, largest=False).indices


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """points (B,N,C), idx (B,S) or (B,S,K) -> gathered."""
    b = points.shape[0]
    batch = torch.arange(b, device=points.device).view(b, *([1] * (idx.dim() - 1)))
    return points[batch.expand_as(idx), idx]


class SetAbstraction(nn.Module):
    def __init__(self, npoint: int, k: int, in_channels: int, mlp_channels: list[int]):
        super().__init__()
        self.npoint = npoint
        self.k = k
        self.mlp = _mlp([in_channels + 3] + mlp_channels)

    def forward(self, xyz: torch.Tensor, features: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        fps_idx = farthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, fps_idx)
        grouped_idx = knn_indices(xyz, new_xyz, self.k)
        grouped_xyz = index_points(xyz, grouped_idx) - new_xyz.unsqueeze(2)
        if features is None:
            grouped = grouped_xyz
        else:
            grouped_feat = index_points(features, grouped_idx)
            grouped = torch.cat([grouped_xyz, grouped_feat], dim=-1)
        grouped = grouped.permute(0, 3, 1, 2).contiguous()
        new_feat = self.mlp(grouped).max(dim=-1).values.permute(0, 2, 1).contiguous()
        return new_xyz, new_feat


class FeaturePropagation(nn.Module):
    def __init__(self, in_channels: int, mlp_channels: list[int]):
        super().__init__()
        self.mlp = _mlp([in_channels] + mlp_channels)

    def forward(
        self,
        xyz_low: torch.Tensor,
        xyz_high: torch.Tensor,
        feat_low: torch.Tensor,
        feat_high: torch.Tensor | None,
    ) -> torch.Tensor:
        dist = torch.cdist(xyz_high, xyz_low)
        dist, idx = dist.topk(3, dim=-1, largest=False)
        dist = torch.clamp(dist, min=1e-8)
        weight = 1.0 / dist
        weight = weight / weight.sum(dim=-1, keepdim=True)
        interp = torch.sum(index_points(feat_low, idx) * weight.unsqueeze(-1), dim=2)
        if feat_high is not None:
            interp = torch.cat([interp, feat_high], dim=-1)
        x = interp.permute(0, 2, 1).unsqueeze(-1)
        return self.mlp(x).squeeze(-1).permute(0, 2, 1).contiguous()


class PSNet5SegNet(nn.Module):
    """两层集合抽象 + 特征上采样的五类分割网络。输入为相对球心的 XYZ，可选 RGB（0–255）。"""

    def __init__(self, in_channels: int = 3, num_classes: int = len(PSNET5_CLASSES)):
        super().__init__()
        if in_channels not in (3, 6):
            raise ValueError("in_channels 只能是 3 (XYZ) 或 6 (XYZ+RGB)")
        self.in_channels = in_channels
        self.num_classes = num_classes
        feat_ch = 0 if in_channels == 3 else 3
        self.sa1 = SetAbstraction(512, 16, feat_ch, [64, 64, 128])
        self.sa2 = SetAbstraction(128, 16, 128, [128, 128, 256])
        self.fp2 = FeaturePropagation(256 + 128, [256, 128])
        self.fp1 = FeaturePropagation(128 + feat_ch, [128, 128, 64])
        self.head = nn.Sequential(
            nn.Conv1d(64, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Conv1d(64, num_classes, 1),
        )

    def forward(self, xyz: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        """xyz (B,N,3) 米制相对坐标；features 可选 (B,N,3) RGB/255。返回 logits (B,N,C)。"""
        l1_xyz, l1_feat = self.sa1(xyz, features)
        l2_xyz, l2_feat = self.sa2(l1_xyz, l1_feat)
        l1_up = self.fp2(l2_xyz, l1_xyz, l2_feat, l1_feat)
        l0_up = self.fp1(l1_xyz, xyz, l1_up, features)
        logits = self.head(l0_up.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        return logits


def build_model(in_channels: int = 3) -> PSNet5SegNet:
    return PSNet5SegNet(in_channels=in_channels)


def save_checkpoint(path, model: PSNet5SegNet, *, epoch: int, metrics: dict[str, Any], config: dict[str, Any]) -> None:
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "in_channels": model.in_channels,
            "num_classes": model.num_classes,
            "classes": list(PSNET5_CLASSES),
            "epoch": epoch,
            "metrics": metrics,
            "config": config,
        },
        path,
    )


def load_checkpoint(path, map_location: str | torch.device = "cpu") -> tuple[PSNet5SegNet, dict]:
    blob = torch.load(path, map_location=map_location, weights_only=False)
    model = PSNet5SegNet(in_channels=int(blob.get("in_channels", 3)), num_classes=int(blob.get("num_classes", 5)))
    model.load_state_dict(blob["model"])
    return model, blob

"""读取官方 PSNet5 目录（只读），不改写源标注。

约定的布局（ResPointNet++ README）：

    PSNet5/
      Area_1/
        Room_*/   或任意房间目录
          Annotations/
            pipe_1.txt
            ibeam_2.txt
            ...

每个 txt 为空白分隔的 X Y Z，或 X Y Z R G B（0–255 或 0–1）。
类名取自文件名，经 map_psnet5_name 规范化。本加载器不会在数据集目录里写缓存。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .classes import PSNET5_CLASSES, PSNET5_CLASS_TO_ID, map_psnet5_name

_AREA_RE = re.compile(r"^Area[_\-]?(\d+)$", re.IGNORECASE)


@dataclass
class PSNet5Room:
    area: str
    area_index: int
    room: str
    path: Path
    xyz: np.ndarray
    rgb: np.ndarray | None
    labels: np.ndarray  # int32, 0..4
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return int(len(self.xyz))


@dataclass
class PSNet5Dataset:
    root: Path
    rooms: list[PSNet5Room]
    skipped_files: list[str]

    @property
    def n_points(self) -> int:
        return int(sum(r.n_points for r in self.rooms))

    def areas(self) -> list[str]:
        seen: list[str] = []
        for room in self.rooms:
            if room.area not in seen:
                seen.append(room.area)
        return seen

    def split_by_area(self, test_area: str) -> tuple[list[PSNet5Room], list[PSNet5Room]]:
        test_key = _norm_area(test_area)
        train, test = [], []
        for room in self.rooms:
            if _norm_area(room.area) == test_key:
                test.append(room)
            else:
                train.append(room)
        return train, test

    def class_histogram(self) -> dict[str, int]:
        total = {name: 0 for name in PSNET5_CLASSES}
        for room in self.rooms:
            for name, n in room.counts.items():
                total[name] = total.get(name, 0) + int(n)
        return total


def discover_psnet5_root(path: str | Path) -> Path | None:
    """若 path 本身或常见子目录下是 PSNet5 根，返回该根；否则 None。不创建目录。"""
    start = Path(path).expanduser()
    if not start.exists():
        return None
    candidates = [start]
    if start.is_file():
        return None
    candidates.extend(
        [
            start / "PSNet5",
            start / "PSNet" / "PSNet5",
            start / "data" / "PSNet" / "PSNet5",
        ]
    )
    for cand in candidates:
        if _looks_like_psnet5(cand):
            return cand.resolve()
    # 有时用户解压得到 Area_1 直接落在 Downloads/PSNet5-xxx/
    if any(_AREA_RE.match(p.name) and p.is_dir() for p in start.iterdir()):
        return start.resolve()
    return None


def _looks_like_psnet5(path: Path) -> bool:
    if not path.is_dir():
        return False
    areas = [p for p in path.iterdir() if p.is_dir() and _AREA_RE.match(p.name)]
    if not areas:
        return False
    return any((area / "Annotations").is_dir() or any(area.rglob("Annotations")) for area in areas)


def _norm_area(name: str) -> str:
    m = _AREA_RE.match(name.strip())
    if not m:
        return name.strip().lower()
    return f"area_{int(m.group(1))}"


def _area_index(name: str) -> int:
    m = _AREA_RE.match(name)
    return int(m.group(1)) if m else 0


def _load_annotation_txt(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    raw = np.loadtxt(path, dtype=np.float64)
    if raw.size == 0:
        return np.zeros((0, 3), dtype=np.float64), None
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.shape[1] < 3:
        raise ValueError(f"{path} 列数不足 3，无法读取 XYZ")
    xyz = np.ascontiguousarray(raw[:, :3], dtype=np.float64)
    rgb = None
    if raw.shape[1] >= 6:
        rgb = np.ascontiguousarray(raw[:, 3:6], dtype=np.float32)
        if rgb.max() <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(np.round(rgb), 0, 255).astype(np.float32)
    return xyz, rgb


def _class_from_filename(path: Path) -> str | None:
    return map_psnet5_name(path.stem)


def load_psnet5(path: str | Path) -> PSNet5Dataset:
    """只读加载。找不到标准布局时抛出 FileNotFoundError，不会开始训练。"""
    root = discover_psnet5_root(path)
    if root is None:
        raise FileNotFoundError(
            f"未找到 PSNet5 目录（需要 Area_*/.../Annotations/*.txt）：{path}"
        )
    rooms: list[PSNet5Room] = []
    skipped: list[str] = []
    area_dirs = sorted(
        [p for p in root.iterdir() if p.is_dir() and _AREA_RE.match(p.name)],
        key=lambda p: _area_index(p.name),
    )
    for area_dir in area_dirs:
        ann_dirs = sorted({p.parent for p in area_dir.rglob("Annotations") if p.is_dir()})
        # Annotations 可能直接位于 Area_N/Annotations
        if (area_dir / "Annotations").is_dir():
            ann_dirs = [area_dir] + [d for d in ann_dirs if d != area_dir]
        # 每个含 Annotations 的目录视为一个房间
        seen: set[Path] = set()
        for room_dir in ann_dirs:
            room_dir = room_dir if room_dir.name != "Annotations" else room_dir.parent
            if room_dir in seen:
                continue
            seen.add(room_dir)
            ann = room_dir / "Annotations"
            if not ann.is_dir():
                continue
            xyz_parts: list[np.ndarray] = []
            rgb_parts: list[np.ndarray] = []
            lab_parts: list[np.ndarray] = []
            counts: dict[str, int] = {name: 0 for name in PSNET5_CLASSES}
            have_rgb = True
            for txt in sorted(ann.glob("*.txt")):
                cls = _class_from_filename(txt)
                if cls is None:
                    skipped.append(str(txt))
                    continue
                try:
                    xyz, rgb = _load_annotation_txt(txt)
                except Exception:
                    skipped.append(str(txt))
                    continue
                if len(xyz) == 0:
                    continue
                xyz_parts.append(xyz)
                lab_parts.append(np.full(len(xyz), PSNET5_CLASS_TO_ID[cls], dtype=np.int32))
                counts[cls] += int(len(xyz))
                if rgb is None:
                    have_rgb = False
                else:
                    rgb_parts.append(rgb)
            if not xyz_parts:
                continue
            xyz = np.concatenate(xyz_parts, axis=0)
            labels = np.concatenate(lab_parts, axis=0)
            rgb = np.concatenate(rgb_parts, axis=0) if have_rgb and rgb_parts and sum(len(a) for a in rgb_parts) == len(xyz) else None
            rooms.append(
                PSNet5Room(
                    area=area_dir.name,
                    area_index=_area_index(area_dir.name),
                    room=room_dir.name if room_dir != area_dir else area_dir.name,
                    path=room_dir,
                    xyz=xyz,
                    rgb=rgb,
                    labels=labels,
                    counts=counts,
                )
            )
    if not rooms:
        raise FileNotFoundError(f"在 {root} 下没有读到任何已标注房间")
    return PSNet5Dataset(root=root, rooms=rooms, skipped_files=skipped)


def class_weights(hist: dict[str, int], eps: float = 0.02) -> np.ndarray:
    """与 Point Cloud Mamba / PSNet5 实验接近：1/(freq+eps)，再归一化到均值 1。"""
    counts = np.array([hist.get(name, 0) for name in PSNET5_CLASSES], dtype=np.float64)
    total = max(float(counts.sum()), 1.0)
    freq = counts / total
    w = 1.0 / (freq + eps)
    w = w / max(float(w.mean()), 1e-8)
    return w.astype(np.float64)


def iter_spheres(
    xyz: np.ndarray,
    labels: np.ndarray,
    rgb: np.ndarray | None,
    *,
    radius: float = 2.0,
    n_points: int = 15_000,
    voxel_m: float = 0.04,
    rng: np.random.Generator,
    max_spheres: int | None = None,
):
    """按发表设置做球采样：半径 2 m、每球 15_000 点、先做 0.04 m 体素。供训练脚本使用。"""
    if len(xyz) == 0:
        return
    keys = np.floor((xyz - xyz.min(axis=0)) / max(voxel_m, 1e-6)).astype(np.int64)
    span = keys.max(axis=0) + 1
    hid = keys[:, 0] + keys[:, 1] * span[0] + keys[:, 2] * span[0] * span[1]
    _, first = np.unique(hid, return_index=True)
    v_xyz = xyz[first]
    v_lab = labels[first]
    v_rgb = None if rgb is None else rgb[first]
    n = len(v_xyz)
    order = rng.permutation(n)
    if max_spheres is not None:
        order = order[: max(int(max_spheres), 0)]
    for idx in order:
        center = v_xyz[int(idx)]
        dist = np.linalg.norm(v_xyz - center, axis=1)
        sel = np.flatnonzero(dist <= radius)
        if len(sel) < 32:
            continue
        if len(sel) >= n_points:
            pick = rng.choice(sel, size=n_points, replace=False)
        else:
            extra = rng.choice(sel, size=n_points - len(sel), replace=True)
            pick = np.concatenate([sel, extra])
        pts = v_xyz[pick] - center
        out = {
            "xyz": pts.astype(np.float32),
            "labels": v_lab[pick].astype(np.int64),
            "center": center.astype(np.float64),
        }
        if v_rgb is not None:
            out["rgb"] = v_rgb[pick].astype(np.float32)
        yield out

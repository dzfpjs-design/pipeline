"""把点流写入平面分块。处理时一次只读一个邻域，不把整场装进内存。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DT = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("r", "u1"),
        ("g", "u1"),
        ("b", "u1"),
        ("pad", "u1"),
        ("file", "<u2"),
    ]
)


class TileStore:
    def __init__(self, root: Path, origin: np.ndarray, tile_m: float):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.origin = np.asarray(origin, dtype=np.float64)
        self.tile_m = float(tile_m)
        self.counts: dict[tuple[int, int], int] = {}
        self.total = 0
        self._handles: dict[tuple[int, int], object] = {}
        self._order: list[tuple[int, int]] = []
        self.mins = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        self.maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
        self._preview_xyz: list[np.ndarray] = []
        self._preview_rgb: list[np.ndarray] = []
        self._preview_n = 0
        self._preview_seen = 0
        self.preview_cap = 140_000
        self._rng = np.random.default_rng(1)

    def _path(self, key: tuple[int, int]) -> Path:
        return self.root / f"{key[0]}_{key[1]}.bin"

    def _handle(self, key: tuple[int, int]):
        fh = self._handles.get(key)
        if fh is not None:
            return fh
        if len(self._handles) > 48:
            old = self._order.pop(0)
            self._handles.pop(old).close()
        fh = self._path(key).open("ab")
        self._handles[key] = fh
        self._order.append(key)
        return fh

    def add(self, xyz_world: np.ndarray, rgb: np.ndarray, file_index: int) -> int:
        if len(xyz_world) == 0:
            return 0
        local = xyz_world - self.origin
        self.mins = np.minimum(self.mins, xyz_world.min(axis=0))
        self.maxs = np.maximum(self.maxs, xyz_world.max(axis=0))
        ix = np.floor(local[:, 0] / self.tile_m).astype(np.int32)
        iy = np.floor(local[:, 1] / self.tile_m).astype(np.int32)
        keys = np.stack((ix, iy), axis=1)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        keys_s = keys[order]
        change = np.any(np.diff(keys_s, axis=0) != 0, axis=1) if len(keys_s) > 1 else np.zeros(0, dtype=bool)
        bounds = np.concatenate(([0], np.flatnonzero(change) + 1, [len(keys_s)])) if len(keys_s) else np.array([0])
        if len(keys_s) == 1:
            bounds = np.array([0, 1])
        written = 0
        for a, b in zip(bounds[:-1], bounds[1:]):
            sl = order[a:b]
            key = (int(keys_s[a, 0]), int(keys_s[a, 1]))
            rec = np.empty(len(sl), dtype=DT)
            block = local[sl]
            rec["x"] = block[:, 0]
            rec["y"] = block[:, 1]
            rec["z"] = block[:, 2]
            rec["r"] = rgb[sl, 0]
            rec["g"] = rgb[sl, 1]
            rec["b"] = rgb[sl, 2]
            rec["pad"] = 0
            rec["file"] = np.uint16(file_index)
            rec.tofile(self._handle(key))
            self.counts[key] = self.counts.get(key, 0) + len(sl)
            written += len(sl)
        self.total += written
        self._preview_add(local, rgb)
        return written

    def _preview_add(self, local: np.ndarray, rgb: np.ndarray) -> None:
        n = len(local)
        if n == 0:
            return
        cap = self.preview_cap
        if self._preview_n < cap:
            take = min(cap - self._preview_n, n)
            self._preview_xyz.append(local[:take].astype(np.float32, copy=False))
            self._preview_rgb.append(rgb[:take])
            self._preview_n += take
            local = local[take:]
            rgb = rgb[take:]
            n = len(local)
        self._preview_seen += n + 0
        # seen includes points already stored; keep a running total
        if not hasattr(self, "_seen_total"):
            self._seen_total = self._preview_n
        self._seen_total += n
        if n == 0 or self._preview_n == 0:
            return
        prob = cap / float(self._seen_total)
        pick = self._rng.random(n) < prob
        if not np.any(pick):
            return
        chosen_xyz = local[pick].astype(np.float32, copy=False)
        chosen_rgb = rgb[pick]
        buf_xyz = self.preview_xyz()
        buf_rgb = self.preview_rgb()
        slots = self._rng.integers(0, len(buf_xyz), size=len(chosen_xyz))
        buf_xyz[slots] = chosen_xyz
        buf_rgb[slots] = chosen_rgb
        self._preview_xyz = [buf_xyz]
        self._preview_rgb = [buf_rgb]

    def preview_xyz(self) -> np.ndarray:
        if not self._preview_xyz:
            return np.zeros((0, 3), dtype=np.float32)
        return np.concatenate(self._preview_xyz, axis=0)

    def preview_rgb(self) -> np.ndarray:
        if not self._preview_rgb:
            return np.zeros((0, 3), dtype=np.uint8)
        return np.concatenate(self._preview_rgb, axis=0)

    def close(self) -> None:
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()
        manifest = {
            "origin_world_m": self.origin.tolist(),
            "tile_m": self.tile_m,
            "total_points": self.total,
            "tiles": {f"{k[0]}_{k[1]}": int(v) for k, v in self.counts.items()},
            "world_min": None if not np.isfinite(self.mins).all() else self.mins.tolist(),
            "world_max": None if not np.isfinite(self.maxs).all() else self.maxs.tolist(),
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def tile_keys(self) -> list[tuple[int, int]]:
        return sorted(self.counts)

    def load_tile(self, key: tuple[int, int]) -> np.ndarray:
        path = self._path(key)
        if not path.exists() or path.stat().st_size == 0:
            return np.zeros(0, dtype=DT)
        return np.fromfile(path, dtype=DT)

    def load_neighborhood(self, key: tuple[int, int]) -> np.ndarray:
        parts = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                data = self.load_tile((key[0] + dx, key[1] + dy))
                if len(data):
                    parts.append(data)
        if not parts:
            return np.zeros(0, dtype=DT)
        return np.concatenate(parts)

    def load_aabb_local(self, mins, maxs) -> np.ndarray:
        """载入与局部坐标 AABB 相交的平面块。用于沿一根长轴线取邻域，而不必整云进内存。"""
        import numpy as np

        mins = np.asarray(mins, dtype=np.float64)
        maxs = np.asarray(maxs, dtype=np.float64)
        ix0 = int(np.floor(float(mins[0]) / self.tile_m))
        ix1 = int(np.floor(float(maxs[0]) / self.tile_m))
        iy0 = int(np.floor(float(mins[1]) / self.tile_m))
        iy1 = int(np.floor(float(maxs[1]) / self.tile_m))
        parts = []
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                data = self.load_tile((ix, iy))
                if len(data):
                    parts.append(data)
        if not parts:
            return np.zeros(0, dtype=DT)
        return np.concatenate(parts)

    def load_all(self) -> np.ndarray:
        parts = [self.load_tile(k) for k in self.tile_keys()]
        parts = [p for p in parts if len(p)]
        if not parts:
            return np.zeros(0, dtype=DT)
        return np.concatenate(parts)

    @staticmethod
    def unpack(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(data) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros(0, dtype=np.int32),
            )
        xyz = np.column_stack((data["x"], data["y"], data["z"])).astype(np.float64)
        rgb = np.column_stack((data["r"], data["g"], data["b"])).astype(np.uint8)
        files = data["file"].astype(np.int32)
        return xyz, rgb, files

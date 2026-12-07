"""在一个切片的平面点里找圆。种子局限在邻域内，避免整片点云的极小内点率。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Params
from .geom import angular_coverage, circles_from_triplets, linearity_2d, stratified_seed_indices


@dataclass
class CircleFound:
    cx: float
    cy: float
    r: float
    inliers: np.ndarray
    coverage: float
    contig_frac: float
    mask: np.ndarray
    linearity: float


class _Grid2D:
    def __init__(self, xy: np.ndarray, voxel: float):
        self.voxel = float(voxel)
        self.cells: dict[tuple[int, int], np.ndarray] = {}
        if len(xy) == 0:
            return
        keys = np.floor(xy / self.voxel).astype(np.int32)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        keys_s = keys[order]
        change = np.any(np.diff(keys_s, axis=0) != 0, axis=1)
        bounds = np.concatenate(([0], np.flatnonzero(change) + 1, [len(keys_s)]))
        for a, b in zip(bounds[:-1], bounds[1:]):
            k = (int(keys_s[a, 0]), int(keys_s[a, 1]))
            self.cells[k] = order[a:b]

    def radius_indices(self, xy: np.ndarray, index: int, radius: float) -> np.ndarray:
        if len(xy) == 0:
            return np.zeros(0, dtype=np.int64)
        voxel = self.voxel
        c = np.floor(xy[index] / voxel).astype(np.int32)
        rad_cells = int(np.ceil(radius / voxel))
        parts = []
        for dx in range(-rad_cells, rad_cells + 1):
            for dy in range(-rad_cells, rad_cells + 1):
                hit = self.cells.get((int(c[0] + dx), int(c[1] + dy)))
                if hit is not None:
                    parts.append(hit)
        if not parts:
            return np.zeros(0, dtype=np.int64)
        idx = np.concatenate(parts)
        d = xy[idx] - xy[index]
        keep = (d * d).sum(axis=1) <= radius * radius
        return idx[keep]


def _score_neighborhood(
    nb: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    rad: np.ndarray,
    valid: np.ndarray,
    params: Params,
) -> int | None:
    if not np.any(valid):
        return None
    sel = np.flatnonzero(valid)
    cx, cy, rad = cx[sel], cy[sel], rad[sel]
    dx = nb[None, :, 0] - cx[:, None]
    dy = nb[None, :, 1] - cy[:, None]
    dist = np.sqrt(dx * dx + dy * dy)
    tol = np.array([params.residual_tol(float(r)) for r in rad], dtype=np.float64)[:, None]
    inl = np.abs(dist - rad[:, None]) < tol
    counts = inl.sum(axis=1)
    if counts.size == 0 or int(counts.max()) < 8:
        return None
    order = np.argsort(-counts)[:6]
    best_i = None
    best_score = -1.0
    for local_i in order:
        cnt = int(counts[local_i])
        if cnt < 8:
            continue
        pts = nb[inl[local_i]]
        ang = angular_coverage(pts - np.array([cx[local_i], cy[local_i]]), params.n_angle_bins)
        lin = linearity_2d(pts)
        if ang["coverage"] < 0.16 or ang["contig_frac"] < 0.40:
            continue
        if lin > 16.0 and ang["coverage"] < 0.55:
            continue
        # 超大半径又只盖住一小段弧时，常常是真壳被放大拟合。不要让它抢走真圆。
        if float(rad[local_i]) > 1.15 and ang["coverage"] < 0.58:
            continue
        score = (cnt / max(float(rad[local_i]), 0.05)) * (0.35 + ang["coverage"])
        if score > best_score:
            best_score = score
            best_i = int(sel[local_i])
    return best_i


def find_one_circle(
    xy: np.ndarray,
    r_min: float,
    r_max: float,
    search_r: float,
    params: Params,
    rng: np.random.Generator,
    seed_cell: float,
) -> CircleFound | None:
    if len(xy) < 12:
        return None
    seeds = stratified_seed_indices(xy, seed_cell, params.seed_cap, rng)
    if len(seeds) == 0:
        return None
    grid = _Grid2D(xy, voxel=max(0.02, min(search_r / 3.0, 0.08)))
    best: tuple[float, float, float, float] | None = None
    best_score = -1.0
    for si in seeds:
        nb_idx = grid.radius_indices(xy, int(si), search_r)
        if len(nb_idx) < 12:
            continue
        nb = xy[nb_idx]
        n = len(nb)
        k = params.ransac_iters
        i1 = rng.integers(0, n, k)
        i2 = rng.integers(0, n, k)
        i3 = rng.integers(0, n, k)
        # 丢掉退化三点
        ok = (i1 != i2) & (i2 != i3) & (i1 != i3)
        if not np.any(ok):
            continue
        cx, cy, rad, valid = circles_from_triplets(nb[i1], nb[i2], nb[i3])
        valid &= ok & (rad >= r_min) & (rad <= r_max) & np.isfinite(cx) & np.isfinite(cy)
        chosen = _score_neighborhood(nb, cx, cy, rad, valid, params)
        if chosen is None:
            continue
        # 在邻域上算一个分数，和全局最好比
        d = np.hypot(nb[:, 0] - cx[chosen], nb[:, 1] - cy[chosen])
        tol = params.residual_tol(float(rad[chosen]))
        local_inl = np.abs(d - rad[chosen]) < tol
        cnt = int(np.count_nonzero(local_inl))
        if cnt < 8:
            continue
        local_ang = angular_coverage(nb[local_inl] - np.array([cx[chosen], cy[chosen]]), params.n_angle_bins)
        if float(rad[chosen]) > 1.15 and local_ang["coverage"] < 0.58:
            continue
        score = (cnt / max(float(rad[chosen]), 0.05)) * (0.35 + local_ang["coverage"])
        if score > best_score:
            best_score = score
            best = (float(cx[chosen]), float(cy[chosen]), float(rad[chosen]), score)

    if best is None:
        return None
    cx, cy, rad, _ = best
    d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
    tol = params.residual_tol(rad)
    inl = np.abs(d - rad) < tol
    if int(inl.sum()) < 10:
        return None
    rel = xy[inl] - np.array([cx, cy])
    ang = angular_coverage(rel, params.n_angle_bins)
    lin = linearity_2d(xy[inl])
    if ang["coverage"] < 0.16 or ang["contig_frac"] < 0.40:
        return None
    if lin > 16.0 and ang["coverage"] < 0.55:
        return None
    return CircleFound(
        cx=cx,
        cy=cy,
        r=rad,
        inliers=inl,
        coverage=float(ang["coverage"]),
        contig_frac=float(ang["contig_frac"]),
        mask=ang["mask"],
        linearity=lin,
    )


def extract_circles(
    xy: np.ndarray,
    params: Params,
    rng: np.random.Generator,
) -> list[CircleFound]:
    """先找大圆，再在剩余点里找小圆。"""
    found: list[CircleFound] = []
    work = xy
    passes = (
        (max(params.r_min_m, 0.30), params.r_max_m, max(0.9, min(params.r_max_m, 2.4)), 0.40),
        (params.r_min_m, min(0.38, params.r_max_m), 0.42, 0.10),
    )
    for r_min, r_max, search_r, seed_cell in passes:
        if r_min >= r_max or len(work) < 12:
            continue
        guard = 0
        while guard < params.max_circles_per_slab:
            guard += 1
            hit = find_one_circle(work, r_min, r_max, search_r, params, rng, seed_cell)
            if hit is None:
                break
            # 映射回当前 work 的行，调用方只使用几何，不使用原始下标
            found.append(hit)
            work = work[~hit.inliers]
            if len(work) < 12:
                break
    return found

"""圆、角度覆盖、轴线距离。纯几何，不含点云读写。"""

from __future__ import annotations

import numpy as np


def unit(v: np.ndarray) -> np.ndarray | None:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return None
    return a / n


def basis_from_direction(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = unit(direction)
    if w is None:
        w = np.array([0.0, 0.0, 1.0])
    helper = np.array([0.0, 0.0, 1.0]) if abs(float(w[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(helper, w))
    if u is None:
        u = np.array([1.0, 0.0, 0.0])
    v = unit(np.cross(w, u))
    if v is None:
        v = np.array([0.0, 1.0, 0.0])
    return u, v, w


def circles_from_triplets(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """三点定圆。p1/p2/p3 形状 (k, 2)。无效时 valid=False。"""
    x1, y1 = p1[:, 0], p1[:, 1]
    x2, y2 = p2[:, 0], p2[:, 1]
    x3, y3 = p3[:, 0], p3[:, 1]
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    valid = np.abs(d) > 1e-8
    cx = np.zeros(len(d), dtype=np.float64)
    cy = np.zeros(len(d), dtype=np.float64)
    r = np.zeros(len(d), dtype=np.float64)
    if np.any(valid):
        a1 = x1 * x1 + y1 * y1
        a2 = x2 * x2 + y2 * y2
        a3 = x3 * x3 + y3 * y3
        cx[valid] = (a1 * (y2 - y3) + a2 * (y3 - y1) + a3 * (y1 - y2))[valid] / d[valid]
        cy[valid] = (a1 * (x3 - x2) + a2 * (x1 - x3) + a3 * (x2 - x1))[valid] / d[valid]
        r[valid] = np.sqrt((x1[valid] - cx[valid]) ** 2 + (y1[valid] - cy[valid]) ** 2)
        valid &= np.isfinite(r) & (r > 1e-6)
    return cx, cy, r, valid


def fit_circle_algebraic(xy: np.ndarray) -> tuple[float, float, float] | None:
    if len(xy) < 6:
        return None
    x = xy[:, 0]
    y = xy[:, 1]
    A = np.column_stack((x, y, np.ones(len(xy))))
    b = -(x * x + y * y)
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3 or not np.all(np.isfinite(sol)):
        return None
    cx = float(-sol[0] / 2.0)
    cy = float(-sol[1] / 2.0)
    r2 = cx * cx + cy * cy - float(sol[2])
    if r2 <= 1e-8 or not np.isfinite(r2):
        return None
    return cx, cy, float(np.sqrt(r2))


def linearity_2d(xy: np.ndarray) -> float:
    if len(xy) < 4:
        return 1e9
    c = xy - xy.mean(axis=0)
    cov = (c.T @ c) / max(len(xy) - 1, 1)
    ev = np.linalg.eigvalsh(cov)
    return float(ev[-1] / max(float(ev[0]), 1e-12))


def largest_circular_true_run(mask: np.ndarray) -> int:
    if mask.size == 0 or not bool(mask.any()):
        return 0
    n = int(mask.size)
    if bool(mask.all()):
        return n
    doubled = np.concatenate((mask, mask))
    best = 0
    cur = 0
    for v in doubled:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(min(best, n))


def fill_circular_gaps(mask: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """补上环形直方图里一两个空箱。均匀但略稀的整圆不该被看成散点。"""
    n = int(mask.size)
    if n == 0 or max_gap <= 0 or not bool(mask.any()) or bool(mask.all()):
        return mask
    out = mask.copy()
    idx = np.flatnonzero(mask)
    extended = np.concatenate((idx, idx[:1] + n))
    for left, right in zip(extended[:-1], extended[1:]):
        gap = int(right - left - 1)
        if 0 < gap <= max_gap:
            for step in range(1, gap + 1):
                out[int((left + step) % n)] = True
    return out


def angular_coverage(xy_from_center: np.ndarray, n_bins: int = 36) -> dict:
    mask = np.zeros(n_bins, dtype=bool)
    if len(xy_from_center) == 0:
        return {
            "coverage": 0.0,
            "bins_hit": 0,
            "contig": 0,
            "contig_frac": 0.0,
            "mask": mask,
            "linearity": 1e9,
        }
    ang = np.arctan2(xy_from_center[:, 1], xy_from_center[:, 0])
    bins = np.floor((ang + np.pi) / (2.0 * np.pi) * n_bins).astype(np.int32)
    bins = np.clip(bins, 0, n_bins - 1)
    mask[bins] = True
    hit = int(mask.sum())
    # 连续性按补过小空隙后的弧计算；覆盖率仍按实际命中的箱。
    filled = fill_circular_gaps(mask, 2)
    contig = largest_circular_true_run(filled)
    filled_hit = int(filled.sum())
    return {
        "coverage": hit / float(n_bins),
        "bins_hit": hit,
        "contig": contig,
        "contig_frac": (contig / filled_hit) if filled_hit else 0.0,
        "mask": mask,
        "linearity": linearity_2d(xy_from_center),
    }


def longitudinal_coverage(s: np.ndarray, s0: float, s1: float, bin_m: float = 0.15) -> float:
    length = float(s1 - s0)
    if length < 1e-6 or len(s) == 0:
        return 0.0
    n = max(1, int(np.ceil(length / bin_m)))
    idx = np.floor((s - s0) / bin_m).astype(np.int32)
    idx = np.clip(idx, 0, n - 1)
    return float(len(np.unique(idx)) / n)


def radial_slice_kind(dist: np.ndarray, radius: float, shell_tol: float = 0.06) -> str:
    """竖直圆切片：圆内点多于壳环就是满盘，不能当成可向上延伸的薄壁。"""
    d = np.asarray(dist, dtype=np.float64)
    if len(d) == 0 or radius <= 0:
        return "sparse"
    shell = int(np.count_nonzero(np.abs(d - radius) < shell_tol))
    inner = int(np.count_nonzero(d < radius * 0.75))
    if shell < 30 and inner < 30:
        return "sparse"
    if inner > shell:
        return "filled_disk"
    return "shell_ring"


def axis_distance(points: np.ndarray, axis_point: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = unit(direction)
    if w is None:
        w = np.array([0.0, 0.0, 1.0])
    rel = points - axis_point
    s = rel @ w
    dist = np.linalg.norm(np.cross(rel, w), axis=1)
    return s, dist


def line_line_closest(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray):
    """两条轴线的最近点。返回 t、s、最近点、间距。点 = p + t*d。"""
    A = np.column_stack((d1, -d2))
    try:
        ts, _, _, _ = np.linalg.lstsq(A, p2 - p1, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if len(ts) < 2 or not np.all(np.isfinite(ts)):
        return None
    t = float(ts[0])
    s = float(ts[1])
    q1 = p1 + d1 * t
    q2 = p2 + d2 * s
    return t, s, q1, q2, float(np.linalg.norm(q1 - q2))


def lateral_distance(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> float:
    info = line_line_closest(p1, unit(d1), p2, unit(d2))
    if info is None:
        return 1e9
    return float(info[4])


def interval_separation(a0: float, a1: float, b0: float, b1: float) -> float:
    """正值是空隙，负值是重叠长度。"""
    if a1 < b0:
        return float(b0 - a1)
    if b1 < a0:
        return float(a0 - b1)
    return -float(min(a1, b1) - max(a0, b0))


def angles_from_mask(mask: np.ndarray, samples_per_bin: int = 2) -> tuple[np.ndarray, bool]:
    n = int(mask.size)
    if n == 0 or mask.sum() >= n - 1:
        return np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False), True
    if not bool(mask.any()):
        return np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False), True
    doubled = np.concatenate((mask, mask))
    best_len = 0
    best_start = 0
    cur = 0
    cur_start = 0
    for i, v in enumerate(doubled):
        if v:
            if cur == 0:
                cur_start = i
            cur += 1
            if n >= cur > best_len:
                best_len = cur
                best_start = cur_start
        else:
            cur = 0
    start = best_start % n
    step = 2.0 * np.pi / n
    first = -np.pi + (start + 0.5) * step
    last = first + (best_len - 1) * step
    count = max(6, best_len * samples_per_bin)
    return np.linspace(first, last, count), False


def prism_metrics(xy: np.ndarray) -> dict | None:
    """截面点到外接矩形边界的距离。圆管不会贴着矩形边，方梁会。"""
    if len(xy) < 20:
        return None
    centered = xy - xy.mean(axis=0)
    _evals, evec = np.linalg.eigh(centered.T @ centered)
    local = centered @ evec
    lo = np.percentile(local, 4, axis=0)
    hi = np.percentile(local, 96, axis=0)
    extent = hi - lo
    if np.any(extent <= 1e-6):
        return None
    dx = np.minimum(local[:, 0] - lo[0], hi[0] - local[:, 0])
    dy = np.minimum(local[:, 1] - lo[1], hi[1] - local[:, 1])
    dist = np.maximum(np.minimum(dx, dy), 0.0)
    major = int(np.argmax(extent))
    return {
        "rect_median": float(np.median(dist)),
        "aspect": float(extent.max() / extent.min()),
        "width": float(extent.max()),
        "thickness": float(extent.min()),
        "major_axis_2d": evec[:, major],
    }


def near_bounds(points: np.ndarray, bounds: np.ndarray | None, margin: float) -> bool:
    if bounds is None or len(points) == 0:
        return False
    b = np.asarray(bounds, dtype=np.float64)
    return bool(
        np.any(points[:, 0] <= b[0] + margin)
        or np.any(points[:, 1] <= b[1] + margin)
        or np.any(points[:, 2] <= b[2] + margin)
        or np.any(points[:, 0] >= b[3] - margin)
        or np.any(points[:, 1] >= b[4] - margin)
        or np.any(points[:, 2] >= b[5] - margin)
    )


def voxel_downsample_indices(xyz: np.ndarray, voxel: float) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros(0, dtype=np.int64)
    keys = np.floor(xyz / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return idx.astype(np.int64)


def stratified_seed_indices(xy: np.ndarray, cell: float, cap: int, rng: np.random.Generator) -> np.ndarray:
    if len(xy) == 0:
        return np.zeros(0, dtype=np.int64)
    keys = np.floor(xy / cell).astype(np.int64)
    # one index per cell: first occurrence, then subsample
    _, idx = np.unique(keys, axis=0, return_index=True)
    if len(idx) > cap:
        idx = rng.choice(idx, size=cap, replace=False)
    return idx.astype(np.int64)

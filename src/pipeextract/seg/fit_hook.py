"""把分割结果接到现有圆柱拟合与待人工队列。

- pipe 且置信度足够：只在这些点上调用 extract_cloud，再走合并与判定。
- pipe 但置信度低：仍尝试拟合，但强制 status=review。
- ibeam / rbeam：生成 beam_or_column 待人工段（PCA 轴线，不按圆管出网格）。
- tank / pump：只生成待人工记录，不调用罐体提取，也不升为已接受工艺管。
- 其余低置信度点：待人工，类别标为 model_uncertain。
"""

from __future__ import annotations

import numpy as np

from pipeextract.config import Params
from pipeextract.extract import extract_cloud
from pipeextract.models import Failure, Segment

from .classes import PSNET5_CLASSES, pipeextract_class_for, should_fit_cylinder

UNCERTAIN_CLASS = "model_uncertain"


def _connected_clusters(xyz: np.ndarray, radius: float, min_points: int = 40) -> list[np.ndarray]:
    """简单半径图的连通域（用于非管类的待人工分组）。"""
    if len(xyz) == 0:
        return []
    from scipy.spatial import cKDTree

    tree = cKDTree(xyz)
    pairs = tree.query_pairs(radius, output_type="ndarray")
    parent = np.arange(len(xyz), dtype=np.int32)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    if len(pairs):
        for a, b in pairs:
            union(int(a), int(b))
    roots = np.array([find(i) for i in range(len(xyz))], dtype=np.int32)
    clusters = []
    for root in np.unique(roots):
        idx = np.flatnonzero(roots == root)
        if len(idx) >= min_points:
            clusters.append(idx)
    return clusters


def _pca_segment(
    xyz: np.ndarray,
    class_name: str,
    status: str,
    reason: str,
    notes: str,
    conf_mean: float,
) -> Segment | None:
    if len(xyz) < 20:
        return None
    center = xyz.mean(axis=0)
    cov = np.cov((xyz - center).T)
    evals, evecs = np.linalg.eigh(cov)
    direction = evecs[:, int(np.argmax(evals))]
    direction = direction / max(float(np.linalg.norm(direction)), 1e-9)
    s = (xyz - center) @ direction
    s_min, s_max = float(s.min()), float(s.max())
    if s_max - s_min < 0.15:
        return None
    axis_point = center + direction * s_min
    s0 = (xyz - axis_point) @ direction
    lat = np.linalg.norm((xyz - axis_point) - s0[:, None] * direction, axis=1)
    radius = float(np.median(lat)) if len(lat) else 0.05
    # 截面：次主轴方向的宽度/厚度
    order = np.argsort(evals)[::-1]
    widths = []
    for idx in order[1:]:
        vec = evecs[:, int(idx)]
        axis = vec / max(float(np.linalg.norm(vec)), 1e-9)
        proj = (xyz - center) @ axis
        widths.append(float(proj.max() - proj.min()) if len(proj) else 0.0)
    width = widths[0] if widths else radius * 2
    thick = widths[1] if len(widths) > 1 else width * 0.5
    notes = notes + f" 模型置信度均值 {conf_mean:.2f}。"
    return Segment(
        class_name=class_name,
        status=status,
        shell_radius_m=0.0 if class_name == "beam_or_column" else max(radius, 0.0),
        axis_point=axis_point.astype(np.float64),
        direction=direction.astype(np.float64),
        s_min=0.0,
        s_max=s_max - s_min,
        rms_m=float(np.sqrt(np.mean(lat**2))) if len(lat) else 0.0,
        p95_m=float(np.percentile(lat, 95)) if len(lat) else 0.0,
        angular_coverage=0.0,
        angular_bins=36,
        angular_bins_hit=0,
        angle_mask=np.zeros(36, dtype=bool),
        longitudinal_coverage=1.0,
        inlier_count=int(len(xyz)),
        notes=notes,
        reason=reason,
        identity="unconfirmed",
        section_width_m=width if class_name == "beam_or_column" else 0.0,
        section_thickness_m=thick if class_name == "beam_or_column" else 0.0,
    )


def segments_from_prediction(
    xyz_local: np.ndarray,
    labels: np.ndarray,
    conf: np.ndarray,
    *,
    params: Params | None = None,
    conf_threshold: float = 0.55,
    files: np.ndarray | None = None,
) -> tuple[list[Segment], list[Failure], dict]:
    """xyz_local 已是工程局部米制（世界 - origin）。"""
    params = params or Params()
    xyz_local = np.asarray(xyz_local, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    conf = np.asarray(conf, dtype=np.float64)
    if files is None:
        files = np.zeros(len(xyz_local), dtype=np.int32)
    info: dict = {
        "conf_threshold": conf_threshold,
        "n_points": int(len(xyz_local)),
        "by_class": {},
        "note": "pipe 点走现有圆柱拟合；tank/pump 只待人工，不是罐体提取。",
    }
    segments: list[Segment] = []
    failures: list[Failure] = []

    certain = conf >= conf_threshold
    for cid, name in enumerate(PSNET5_CLASSES):
        mask = labels == cid
        info["by_class"][name] = {
            "n_points": int(mask.sum()),
            "n_certain": int((mask & certain).sum()),
            "n_uncertain": int((mask & ~certain).sum()),
            "pipeextract_class": pipeextract_class_for(name),
            "fit_cylinder": should_fit_cylinder(name),
        }

    # --- pipe: 只在高置信 pipe 点上拟合；低置信 pipe 另拟合并强制待人工 ---
    pipe_id = 0  # PSNET5_CLASSES index of pipe
    high_pipe = (labels == pipe_id) & certain
    low_pipe = (labels == pipe_id) & ~certain
    for mask, force_review, reason_tag in (
        (high_pipe, False, "model_pipe"),
        (low_pipe, True, "model_uncertain_pipe"),
    ):
        if int(mask.sum()) < 30:
            continue
        segs, fails = extract_cloud(xyz_local[mask], files[mask], params)
        for seg in segs:
            if force_review or reason_tag == "model_uncertain_pipe":
                seg.status = "review"
                extra = "模型将点标为 pipe 但置信度不足，进入待人工，不自动接受。"
                seg.reason = reason_tag
                seg.notes = (seg.notes + " " + extra).strip()
            else:
                # 保留 decide 给出的 accepted/review；注明来自模型掩膜
                tag = "由分割模型的 pipe 点拟合。壳面半径不是 DN。"
                seg.notes = (seg.notes + " " + tag).strip()
            segments.append(seg)
        failures.extend(fails)
        key = "high_pipe" if not force_review else "low_pipe"
        info[key] = {"n_points": int(mask.sum()), "n_segments": len(segs), "n_failures": len(fails)}

    # --- 非管类：连通域 + PCA，全部待人工 ---
    cluster_radius = max(float(params.voxel_m) * 4.0, 0.12)
    for cid, name in enumerate(PSNET5_CLASSES):
        if name == "pipe":
            continue
        # 低置信的非管与高置信一起分组，但一律 review
        mask = labels == cid
        if int(mask.sum()) < 40:
            continue
        pts = xyz_local[mask]
        confs = conf[mask]
        clusters = _connected_clusters(pts, radius=cluster_radius, min_points=40)
        made = 0
        pe_class = pipeextract_class_for(name)
        if name == "tank":
            notes = "模型标为 tank 候选。这不是罐体提取结果，只进入待人工清单。"
            reason = "model_tank_review"
        elif name == "pump":
            notes = "模型标为 pump 候选。未按工艺管接受，待人工。"
            reason = "model_pump_review"
        else:
            notes = f"模型标为 {name}，按梁或柱候选进入待人工。截面不是型钢库尺寸。"
            reason = "model_beam_review"
        for idx in clusters:
            seg = _pca_segment(
                pts[idx],
                class_name=pe_class,
                status="review",
                reason=reason,
                notes=notes,
                conf_mean=float(np.mean(confs[idx])),
            )
            if seg is not None:
                segments.append(seg)
                made += 1
        info["by_class"][name]["n_review_segments"] = made

    # 低置信且未被上面覆盖的点（例如模型乱标）再聚一次
    leftover = ~certain & (labels >= 0)
    # 已处理 low_pipe；其余低置信按 uncertain
    leftover = leftover & (labels != pipe_id)
    # 已在各类循环里包含低置信非管，无需重复

    info["n_segments"] = len(segments)
    info["n_failures"] = len(failures)
    info["n_review_segments"] = int(sum(1 for s in segments if s.status == "review"))
    info["n_accepted_segments"] = int(sum(1 for s in segments if s.status == "accepted"))
    return segments, failures, info

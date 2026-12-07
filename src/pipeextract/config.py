"""提取参数。半径是壳面拟合半径，不是公称直径。"""

from __future__ import annotations

from dataclasses import dataclass

# 已测过的样块约 114 万点。约 8200 万点的全场没有验收，未裁区时先询问。
UNVALIDATED_FULL_CLOUD_POINTS = 5_000_000


@dataclass
class Params:
    tile_m: float = 5.0
    voxel_m: float = 0.015
    small_voxel_m: float = 0.008
    residual_abs_m: float = 0.012
    residual_rel: float = 0.02
    r_min_m: float = 0.018
    r_max_m: float = 2.3
    large_r_m: float = 0.75
    accept_coverage: float = 0.40
    review_coverage: float = 0.28
    min_length_m: float = 0.40
    min_length_review_m: float = 0.30
    slab_m: float = 0.20
    max_directions: int = 5
    min_inliers_accept: int = 70
    min_inliers_review: int = 28
    merge_lateral_m: float = 0.045
    merge_gap_m: float = 0.16
    # 共轴工艺管沿轴线延伸/合并允许跨越的空隙。平行管不合并（仍受 merge_lateral_m 约束）。
    logical_gap_m: float = 1.0
    gap_split_m: float = 0.40
    # 大竖直壳体沿轴线的切片允许跨越的空隙。只用于 merge 已有分层切片（同一 XY 叠合），
    # 不会把中间有空隙的工艺管并成一根。这不是罐体提取。
    # 延伸时不得用这个 6 m 上限把空段发明成实心包络，延伸改走 extend_empty_gap_m。
    shell_stack_gap_m: float = 6.0
    # 沿轴线延伸时的占用窗口。窗口内半径带（与平行管分离相同的紧公差）点数不足则视为无支撑。
    extend_bin_m: float = 0.20
    extend_min_bin_points: int = 8
    # 占用下限按圆周比例放大的参考半径。r=0.08 时仍是 8 点；r=2 m 时约 200 点/窗，避免大壳被稀疏杂点爬到裁区顶。
    extend_bin_ref_radius_m: float = 0.08
    # 相对种子段占用中位数的下限，避免被稀疏杂点拉到裁区边界。
    extend_min_bin_frac: float = 0.15
    # 无密实圆环点时，几何弯头允许的转角相对 45/60/90° 的容差。
    elbow_geom_angle_tol_deg: float = 20.0
    # 端点局部精炼：只用管端附近约 1 m 或 6 倍直径内的点重估轴线，减轻长圆柱 1–2° 倾斜造成的异面误差。
    elbow_end_refine_length_m: float = 1.0
    elbow_end_refine_diameters: float = 6.0
    # 标准长半径弯头（1.5 倍外径，必要时在 1.0–2.0 倍之间调整）。管端到交点的允许距离覆盖 0.50–0.88 m 空隙。
    elbow_bend_ratio: float = 1.5
    elbow_min_bend_ratio: float = 1.0
    elbow_max_bend_ratio: float = 2.0
    elbow_reach_m: float = 0.9
    # 轴线已经近似相交时，才允许在没有圆环点的情况下建立纯几何弯头。不是延伸前的硬拒绝阈值。
    elbow_meet_skew_m: float = 0.06
    # 延伸时不允许跨越的空段长度。工艺管与大壳体延伸都用它；空段大于此值就断开。
    # 默认与 logical_gap_m 一致。0.5 m 短空隙仍可跨过，2 m 空段保持断开。
    extend_empty_gap_m: float = 1.0
    # 壳体延伸、共轴管延长、遮挡管清理允许整云载入的点数。超过则按轴线邻域取点，
    # 不再因为超过 250 万点就跳过这些步骤。26,139,227 点的裁区应走整云路径。
    incore_cleanup_points: int = 40_000_000
    seed_cap: int = 180
    rng_seed: int = 7
    ransac_iters: int = 40
    max_circles_per_slab: int = 8
    n_angle_bins: int = 36
    preview_points: int = 140_000
    chunk_points: int = 750_000

    def residual_tol(self, radius: float) -> float:
        tol = max(self.residual_abs_m, self.residual_rel * float(radius))
        # 手持扫描的大壳厚度常到 2 cm，容差略放宽，仍不是精度声明。
        return float(min(max(tol, 0.006), 0.036))


def uses_incore_cleanup(n_points: int, params: Params | None = None) -> bool:
    """26,139,227 点的裁区应整云清理；只有远大于 incore_cleanup_points 才改走轴线邻域。"""
    cap = int(getattr(params, "incore_cleanup_points", 40_000_000) if params is not None else 40_000_000)
    return int(n_points) <= cap


def params_for_post_extend_merge(params: Params) -> Params:
    """延伸之后再合并时，不再用 shell_stack_gap_m=6.0 把占用检查刚切开的空段重新并上。"""
    from dataclasses import replace

    empty = float(getattr(params, "extend_empty_gap_m", getattr(params, "logical_gap_m", 1.0)))
    return replace(params, shell_stack_gap_m=min(float(params.shell_stack_gap_m), empty))


CYLINDER_CLASSES = (
    "pipe",
    "large_vertical_cylinder",
    "large_cylinder",
    "shell_fragment",
)

CLASS_ZH = {
    "pipe": "直管",
    "large_vertical_cylinder": "大直径竖直圆柱",
    "large_cylinder": "大直径圆柱",
    "shell_fragment": "壳面碎片",
    "beam_or_column": "梁或柱候选",
    "elbow": "弯头",
    "tank_candidate": "储罐或筒体候选（非罐体提取）",
    "pump_candidate": "泵或设备候选",
    "model_uncertain": "分割不确定",
}

STATUS_ZH = {
    "accepted": "已接受",
    "review": "待人工",
    "rejected": "已拒绝",
}

LINK_ZH = {
    "collinear_gap": "共线空隙（未补造）",
    "elbow": "弯头",
    "elbow_unresolved": "弯头未解析",
    "branch": "支管或三通（已解析）",
    "branch_unresolved": "支管未解析",
    "radius_change": "变径（已解析）",
    "radius_change_unresolved": "变径未解析",
    "shell_nozzle": "管端靠壳体（已解析，非罐体提取）",
    "shell_nozzle_unresolved": "管端靠壳体，接头未解析",
}

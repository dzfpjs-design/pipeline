"""把圆柱候选分成直管、大圆柱、壳碎片或拒绝。"""

from __future__ import annotations

from .config import Params

_NOTES = {
    "cylinder_fit": "直管壳面圆柱拟合。壳面半径不是公称直径 DN。拟合残差不是绝对测量精度。网格沿有点云支持的长度生成，不补造纵向遮挡段。",
    "low_coverage": "角覆盖偏低，状态为待人工。网格只保留观测到的弧，不补全看不见的一侧，也不把空隙连成整管。",
    "large_vertical_shell": "大直径竖直圆柱的壳面拟合。可能是罐壳或设备筒体，不是已确认的工艺管。半径不是 DN，残差不是绝对精度。",
    "large_radius_cylinder": "大直径圆柱壳面。未当作工艺管，待人工区分罐壳、设备或大管。半径不是 DN。",
    "large_radius_partial_arc": "大半径局部弧。更像壳面碎片或梁缘误拟合，不当作整根管道，只保留观测弧。",
    "large_vertical_partial": "大直径竖直圆柱，但角覆盖不足，待人工。未补全未见部分。",
    "beam_section": "沿长向伸展且截面不圆，列为梁或柱候选。没有按管道出圆柱网格。截面尺寸来自点云分布，不是型钢库。",
    "interior_points": "圆柱内部仍有不少点，不能确认是空心管。标为待人工，不升为已接受直管。",
    "elbow_fit": "弯头按实测点拟合圆环段。只覆盖有点支持的弧，不把两侧直管合成一根网格。",
    "elbow_geometry": "按两端轴线交点建立几何弯头。圆环处点云不足或未扫到，不表示弯头有密实扫描。两侧直管仍是独立分段，同属一条逻辑管线。",
    "elbow_standard_bend": "在管端附近局部精炼轴线后，按标准长半径（默认 1.5 倍外径）在两轴公有平面上构造圆环弯头。弧段有点云覆盖和残差支持，不是凭空补造。两侧直管仍是独立分段，同属一条逻辑管线。",
}


def note_for(reason: str) -> str:
    return _NOTES.get(reason, reason)


def decide_cylinder(
    radius: float,
    direction_z: float,
    angular_cov: float,
    contig_frac: float,
    rms: float,
    length: float,
    inliers: int,
    linearity: float,
    params: Params,
) -> tuple[str, str, str | None]:
    """返回 (status, reason, class_name)。拒绝时 class_name 为 None。"""
    tol = params.residual_tol(radius)
    vertical = abs(direction_z) >= 0.985

    if linearity > 14.0 and angular_cov < 0.50:
        return "rejected", "linear_edge", None
    if rms > tol * 2.4:
        return "rejected", "high_residual", None
    if length < params.min_length_review_m and inliers >= params.min_inliers_review:
        # 点很多但轴线很短。这不是“没有点”，也不升为直管。
        return "rejected", "short_axis", None
    if inliers < params.min_inliers_review or length < params.min_length_review_m:
        return "rejected", "insufficient_support", None
    # 两片相对的平面会在对角上各占一块；真管的可见部分是一段连续弧。
    if contig_frac < 0.62 and angular_cov < 0.90:
        return "rejected", "scattered_angles", None

    good_rms = rms <= tol * 1.25
    ok_rms = rms <= tol * 1.85

    if radius >= params.large_r_m and angular_cov < 0.48:
        if (
            angular_cov >= params.review_coverage
            and contig_frac >= 0.6
            and ok_rms
            and length >= params.min_length_review_m
        ):
            if vertical:
                return "review", "large_vertical_partial", "large_vertical_cylinder"
            return "review", "large_radius_partial_arc", "shell_fragment"
        return "rejected", "large_radius_low_coverage", None

    accept = (
        angular_cov >= params.accept_coverage
        and good_rms
        and inliers >= params.min_inliers_accept
        and length >= params.min_length_m
        and contig_frac >= 0.55
    )
    if accept:
        if radius >= params.large_r_m and vertical:
            return "accepted", "large_vertical_shell", "large_vertical_cylinder"
        if radius >= params.large_r_m:
            return "review", "large_radius_cylinder", "large_cylinder"
        return "accepted", "cylinder_fit", "pipe"

    if angular_cov >= params.review_coverage and ok_rms and length >= params.min_length_review_m:
        if radius >= params.large_r_m and vertical:
            return "review", "large_vertical_partial", "large_vertical_cylinder"
        if radius >= params.large_r_m:
            return "review", "large_radius_partial_arc", "shell_fragment"
        return "review", "low_coverage", "pipe"

    return "rejected", "low_coverage", None


def mesh_mode_for(status: str, class_name: str) -> str:
    if status == "accepted" and class_name in ("pipe", "large_vertical_cylinder", "large_cylinder"):
        return "full_revolution"
    return "observed_arc"

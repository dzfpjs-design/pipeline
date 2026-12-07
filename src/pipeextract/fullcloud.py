"""未裁区的超大点云不能默认开跑。小样块不受这条限制。"""

from __future__ import annotations

from .config import UNVALIDATED_FULL_CLOUD_POINTS


def full_cloud_warning(point_count: int, cropped: bool, allow: bool = False) -> str | None:
    if cropped or allow or int(point_count) < UNVALIDATED_FULL_CLOUD_POINTS:
        return None
    return (
        f"当前约 {int(point_count)} 个点，而且没有裁区。"
        "约 8200 万点的全场还没有验收，建议先裁一块再提取。"
        "可以显式继续全场，也可以取消。程序不会默认开始全场。"
    )

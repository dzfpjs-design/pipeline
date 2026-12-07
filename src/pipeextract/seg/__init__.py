"""工业点云语义分割路径（PSNet5 五类）。

这是自动提取的模型路径骨架：先把点分成 pipe / pump / tank / ibeam / rbeam，
再只在 pipe 点上调用现有圆柱拟合。不是罐体提取工具；tank 类只进入待人工清单。
训练与推理需要可选依赖 torch，以及用户提供的 PSNet5 数据和 CUDA 设备。
本模块在没有数据集、没有权重时不会自行开始训练。
"""

from .classes import (
    PSNET5_ALIASES,
    PSNET5_CLASSES,
    PSNET5_CLASS_TO_ID,
    map_psnet5_name,
    pipeextract_class_for,
)

__all__ = [
    "PSNET5_CLASSES",
    "PSNET5_CLASS_TO_ID",
    "PSNET5_ALIASES",
    "map_psnet5_name",
    "pipeextract_class_for",
]

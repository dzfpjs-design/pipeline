"""PSNet5 五类名称，以及到 PipeExtract 类别的映射。"""

from __future__ import annotations

# Yin et al., Automation in Construction 130 (2021): pipes, pumps, tanks,
# I-shape beams, rectangular beams. 官方权重仍标记为 TOADD。
PSNET5_CLASSES: tuple[str, ...] = ("pipe", "pump", "tank", "ibeam", "rbeam")
PSNET5_CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(PSNET5_CLASSES)}

PSNET5_ALIASES: dict[str, str] = {
    "pipe": "pipe",
    "pipes": "pipe",
    "pump": "pump",
    "pumps": "pump",
    "tank": "tank",
    "tanks": "tank",
    "ibeam": "ibeam",
    "i-beam": "ibeam",
    "i_beam": "ibeam",
    "ishape": "ibeam",
    "i-shape": "ibeam",
    "i_shape": "ibeam",
    "rbeam": "rbeam",
    "r-beam": "rbeam",
    "r_beam": "rbeam",
    "rectangularbeam": "rbeam",
    "rectangular-beam": "rbeam",
    "rectangular_beam": "rbeam",
}

# pipe 交给现有圆柱拟合。ibeam/rbeam 进入梁或柱待人工。
# tank / pump 只记录为待人工，不调用罐体工具，也不升为已接受工艺管。
_TO_PIPEEXTRACT = {
    "pipe": "pipe",
    "ibeam": "beam_or_column",
    "rbeam": "beam_or_column",
    "tank": "tank_candidate",
    "pump": "pump_candidate",
}

_FIT_CYLINDER = frozenset({"pipe"})


def map_psnet5_name(raw: str) -> str | None:
    """把标注文件名或标签字符串规范成五个类名之一。无法识别时返回 None。"""
    text = raw.strip().lower().replace(" ", "")
    if not text:
        return None
    if text in PSNET5_ALIASES:
        return PSNET5_ALIASES[text]
    # 常见 S3DIS 风格：pipe_1.txt、I-beam_03.txt
    stem = text
    for sep in ("_", "-", "."):
        if sep in stem:
            head = stem.split(sep)[0]
            if head in PSNET5_ALIASES:
                return PSNET5_ALIASES[head]
    compact = text.replace("-", "").replace("_", "")
    return PSNET5_ALIASES.get(compact)


def class_id(name: str) -> int:
    mapped = map_psnet5_name(name)
    if mapped is None:
        raise KeyError(f"未知 PSNet5 类名：{name}")
    return PSNET5_CLASS_TO_ID[mapped]


def pipeextract_class_for(psnet5_name: str) -> str:
    mapped = map_psnet5_name(psnet5_name)
    if mapped is None:
        raise KeyError(f"未知 PSNet5 类名：{psnet5_name}")
    return _TO_PIPEEXTRACT[mapped]


def should_fit_cylinder(psnet5_name: str) -> bool:
    mapped = map_psnet5_name(psnet5_name)
    return mapped in _FIT_CYLINDER

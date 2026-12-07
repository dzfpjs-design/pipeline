"""人工确认工艺身份。不改拟合状态，不把分段连起来，不碰源点云。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

IDENTITIES = {
    "unconfirmed": "未确认工艺身份",
    "confirmed_pipe": "人工确认为管道",
    "rejected_not_pipe": "人工拒绝为管道",
}


def decision_path(output: Path) -> Path:
    return Path(output) / "identity_decisions.json"


def load_decisions(output: Path) -> dict:
    path = decision_path(output)
    if not path.exists():
        return {"schema": "pipeextract.identity.v1", "decisions": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("decisions", {})
    return data


def set_identity(output: Path, segment_id: str, identity: str, note: str = "") -> dict:
    if identity not in IDENTITIES:
        raise ValueError(f"未知工艺身份: {identity}")
    output = Path(output)
    data = load_decisions(output)
    if identity == "unconfirmed":
        data["decisions"].pop(segment_id, None)
    else:
        data["decisions"][segment_id] = {"identity": identity, "note": note}
    data["note"] = "工艺身份只由人工写入。拟合接受不是工艺管确认。保存不会连接相邻分段，也不会改源点云。"
    decision_path(output).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    pipes = output / "pipes.json"
    if pipes.exists():
        doc = json.loads(pipes.read_text(encoding="utf-8"))
        for seg in doc.get("segments", []):
            chosen = data["decisions"].get(seg["segment_id"], {}).get("identity", "unconfirmed")
            seg["identity"] = chosen
            seg["identity_zh"] = IDENTITIES.get(chosen, chosen)
        pipes.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def export_confirmed(output: Path) -> Path:
    """只复制人工确认的分段文件。不新建连接，不改逻辑编号。"""
    output = Path(output)
    data = load_decisions(output)
    dest = output / "confirmed_pipes"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()
    doc = json.loads((output / "pipes.json").read_text(encoding="utf-8")) if (output / "pipes.json").exists() else {"segments": []}
    chosen = []
    for seg in doc.get("segments", []):
        if data["decisions"].get(seg["segment_id"], {}).get("identity") != "confirmed_pipe":
            continue
        chosen.append(seg)
        for suffix in (".obj", ".mtl", ".glb"):
            src = output / "pipes" / f"{seg['segment_id']}{suffix}"
            if src.exists():
                (dest / src.name).write_bytes(src.read_bytes())
    manifest = {
        "schema": "pipeextract.confirmed.v1",
        "note": "只有人工确认为管道的分段。拟合状态保持原样。这里没有按距离把分段接成一根。",
        "count": len(chosen),
        "segments": [
            {
                "segment_id": s["segment_id"],
                "logical_id": s["logical_id"],
                "status": s["status"],
                "identity": "confirmed_pipe",
            }
            for s in chosen
        ],
    }
    (dest / "confirmed.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest

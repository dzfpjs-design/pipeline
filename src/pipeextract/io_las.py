"""按文件头逐个解码 LAS/LAZ。不改源文件，不套用统一偏移。

世界坐标 = 按该文件 scale/offset 解码后的 XYZ + 该文件/测站的局部原点。
局部原点来自 LASF_Projection VLR 或同目录 _coordinate_transform.txt。
两个测站的原点通常不同，不能把局部坐标直接合并。
"""

from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path

import numpy as np

from .models import SourceInfo

LAS_SUFFIXES = {".las", ".laz"}
HEADER_COUNT_OFF = 107  # LAS 1.2 uint32；不要去读 LAS 1.4 位于 247 的 64 位计数
GPS_TIME_OFF = 20  # point format 3 中 gps_time 的字节偏移，不是 22

CRS_NOTE = (
    "世界坐标 = 按各文件 scale/offset 解码的 XYZ + 该测站局部原点（VLR 或 "
    "_coordinate_transform.txt）。不同测站原点不同，不能直接合并局部坐标。"
    "水平基准保持源中的投影（常见为 CGCS2000 横轴墨卡托、中央经线 120°），"
    "不改写成 117° 带，也不假定 1985 国家高程基准，除非另行转换并写明。"
)


def discover_files(paths: list[str | Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            candidates = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in LAS_SUFFIXES]
            candidates.sort()
        elif path.is_file() and path.suffix.lower() in LAS_SUFFIXES:
            candidates = [path]
        else:
            raise FileNotFoundError(f"不是 LAS/LAZ 文件或目录: {path}")
        for item in candidates:
            resolved = item.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    if not found:
        raise FileNotFoundError("没有找到 LAS 或 LAZ 文件")
    return found


def fingerprint(path: Path) -> dict:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    st = path.stat()
    return {"sha256": h.hexdigest(), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _bytes_of(record_data) -> bytes:
    if isinstance(record_data, (bytes, bytearray)):
        return bytes(record_data)
    try:
        return bytes(record_data)
    except Exception:
        return b""


def _vlr_payload(vlr) -> bytes:
    text = getattr(vlr, "string", None)
    if isinstance(text, str) and text.strip():
        return text.encode("utf-8")
    raw_fn = getattr(vlr, "record_data_bytes", None)
    if callable(raw_fn):
        try:
            raw = raw_fn()
            if raw:
                return bytes(raw)
        except Exception:
            pass
    return _bytes_of(getattr(vlr, "record_data", b""))


def extract_wkt(header) -> tuple[str, list[dict]]:
    texts: list[str] = []
    meta: list[dict] = []
    vlrs = list(getattr(header, "vlrs", []) or [])
    evlrs = getattr(header, "evlrs", None)
    if evlrs:
        vlrs.extend(list(evlrs))
    for vlr in vlrs:
        user_id = str(getattr(vlr, "user_id", "") or "")
        record_id = int(getattr(vlr, "record_id", -1))
        desc = str(getattr(vlr, "description", "") or "")
        raw = _vlr_payload(vlr)
        meta.append({"user_id": user_id.strip(), "record_id": record_id, "description": desc.strip(), "bytes": len(raw)})
        decoded = raw.decode("utf-8", errors="ignore")
        for key in ("COMPD_CS", "PROJCS", "GEOGCS", "VERT_CS", "VERTCS"):
            at = decoded.find(key)
            if at >= 0:
                text = decoded[at:].replace("\x00", "").strip()
                if text and text not in texts:
                    texts.append(text)
                break
    return "\n".join(texts), meta


def _dim_names(header) -> set[str]:
    try:
        return set(header.point_format.dimension_names)
    except Exception:
        return set()


def parse_origin_text(text: str) -> tuple[float, float, float] | None:
    """从说明文本里读测站局部原点，单位米。"""
    if not text:
        return None
    mx = re.search(r"origin\s*X\s*=\s*([-+0-9.]+)", text, re.I)
    my = re.search(r"origin\s*Y\s*=\s*([-+0-9.]+)", text, re.I)
    mz = re.search(r"origin\s*Z\s*=\s*([-+0-9.]+)", text, re.I)
    if mx and my and mz:
        return float(mx.group(1)), float(my.group(1)), float(mz.group(1))
    m = re.search(
        r"origin(?:_xyz|_enu|_world)?\s*[:=]?\s*\(?\s*([-+0-9.]+)\s*[, ]+\s*([-+0-9.]+)\s*[, ]+\s*([-+0-9.]+)",
        text,
        re.I,
    )
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return None


def read_sidecar_origin(folder: Path) -> tuple[tuple[float, float, float] | None, Path | None, str]:
    folder = Path(folder)
    for name in ("_coordinate_transform.txt", "coordinate_transform.txt"):
        path = folder / name
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            origin = parse_origin_text(text)
            return origin, path, text
    return None, None, ""


def raw_vlr_payloads(path: Path) -> list[tuple[str, int, str, bytes]]:
    """不依赖 laspy，直接从 LAS 1.2 文件头读取 VLR。"""
    path = Path(path)
    with path.open("rb") as fh:
        prefix = fh.read(227)
        if prefix[:4] != b"LASF":
            return []
        header_size = struct.unpack_from("<H", prefix, 94)[0]
        offset_to_points = struct.unpack_from("<I", prefix, 96)[0]
        n_vlrs = struct.unpack_from("<I", prefix, 100)[0]
        fh.seek(header_size)
        blob = fh.read(max(0, offset_to_points - header_size))
    items: list[tuple[str, int, str, bytes]] = []
    pos = 0
    for _ in range(n_vlrs):
        if pos + 54 > len(blob):
            break
        _reserved, user_id, record_id, rec_len, desc = struct.unpack_from("<H16sHH32s", blob, pos)
        pos += 54
        payload = blob[pos : pos + rec_len]
        pos += rec_len
        items.append(
            (
                user_id.split(b"\x00", 1)[0].decode("ascii", "replace").strip(),
                int(record_id),
                desc.split(b"\x00", 1)[0].decode("ascii", "replace").strip(),
                payload,
            )
        )
    return items


def parse_vlr_origin(path: Path, vlrs_meta: list[dict] | None = None) -> tuple[tuple[float, float, float] | None, str]:
    payloads = raw_vlr_payloads(path)
    ranked = sorted(payloads, key=lambda item: 0 if item[0] == "LASF_Projection" and item[1] == 2112 else 1)
    for user_id, record_id, desc, raw in ranked:
        text = "\n".join(
            [
                raw.decode("utf-8", errors="ignore").replace("\x00", " "),
                "".join(ch if 32 <= ord(ch) < 127 else " " for ch in raw.decode("latin-1", "replace")),
                desc,
            ]
        )
        origin = parse_origin_text(text)
        if origin is not None:
            return origin, f"vlr:{user_id}:{record_id}"
    return None, ""


def resolve_station_origin(path: Path) -> dict:
    """确定该 LAS 的测站局部原点。没有记录时为 (0,0,0)，适用于已是世界坐标的文件。"""
    path = Path(path)
    side_origin, side_path, _text = read_sidecar_origin(path.parent)
    vlr_origin, vlr_source = parse_vlr_origin(path)
    conflict = None
    if vlr_origin is not None and side_origin is not None:
        same = all(abs(a - b) <= 1e-3 for a, b in zip(vlr_origin, side_origin))
        if same:
            origin, source = vlr_origin, "vlr+sidecar"
        else:
            # 目录里的变换说明覆盖单个 VLR，冲突会写入来源说明。
            origin, source = side_origin, "sidecar"
            conflict = {"vlr": list(vlr_origin), "sidecar": list(side_origin)}
    elif vlr_origin is not None:
        origin, source = vlr_origin, vlr_source
    elif side_origin is not None:
        origin, source = side_origin, "sidecar"
    else:
        origin, source = (0.0, 0.0, 0.0), "none"
    return {
        "origin": (float(origin[0]), float(origin[1]), float(origin[2])),
        "source": source,
        "sidecar_path": None if side_path is None else str(side_path),
        "vlr_origin": None if vlr_origin is None else [float(v) for v in vlr_origin],
        "sidecar_origin": None if side_origin is None else [float(v) for v in side_origin],
        "conflict": conflict,
    }


def point_counts(path: Path, header=None) -> tuple[int, int]:
    """返回 (文件头计数, 按文件尺寸推算的计数)。LAS 1.2 只使用偏移 107 的 uint32。"""
    path = Path(path)
    if header is not None:
        offset = int(header.offset_to_point_data)
        rec_len = int(header.point_format.size)
        header_count = int(header.point_count)
    else:
        with path.open("rb") as fh:
            prefix = fh.read(227)
        if prefix[:4] != b"LASF":
            return 0, 0
        offset = struct.unpack_from("<I", prefix, 96)[0]
        rec_len = struct.unpack_from("<H", prefix, 105)[0]
        header_count = struct.unpack_from("<I", prefix, HEADER_COUNT_OFF)[0]
    if rec_len <= 0:
        return header_count, 0
    size_count = max(0, (path.stat().st_size - offset) // rec_len)
    return header_count, size_count


def effective_point_count(path: Path, header=None) -> int:
    header_count, size_count = point_counts(path, header)
    if size_count and header_count != size_count:
        return size_count
    return header_count or size_count


def _apply_header_count(header, count: int) -> None:
    current = int(getattr(header, "point_count", 0) or 0)
    if current == count:
        return
    try:
        header.point_count = int(count)
    except Exception:
        try:
            header.legacy_point_count = int(count)
        except Exception:
            pass


def to_world(xyz: np.ndarray, origin: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    if len(xyz) == 0:
        return xyz
    return np.asarray(xyz, dtype=np.float64) + np.asarray(origin, dtype=np.float64)


def read_header(path: Path) -> SourceInfo:
    import laspy

    path = Path(path)
    origin_info = resolve_station_origin(path)
    origin = origin_info["origin"]
    with laspy.open(str(path), mode="r") as fh:
        header = fh.header
        wkt, vlrs = extract_wkt(header)
        names = _dim_names(header)
        header_count, size_count = point_counts(path, header)
        count = size_count if size_count and size_count != header_count else (header_count or size_count)
        mins = (float(header.x_min), float(header.y_min), float(header.z_min))
        maxs = (float(header.x_max), float(header.y_max), float(header.z_max))
        world_mins = (mins[0] + origin[0], mins[1] + origin[1], mins[2] + origin[2])
        world_maxs = (maxs[0] + origin[0], maxs[1] + origin[1], maxs[2] + origin[2])
        note = CRS_NOTE
        if origin_info["conflict"]:
            note += (
                f" 该文件 VLR 原点 {origin_info['conflict']['vlr']} 与 sidecar "
                f"{origin_info['conflict']['sidecar']} 不一致，已采用 sidecar。"
            )
        if header_count != size_count:
            note += f" 文件头点数 {header_count} 与按文件大小推算的 {size_count} 不一致，读取时按文件大小。"
        return SourceInfo(
            path=str(path),
            name=path.name,
            point_count=int(count),
            version=f"{header.version.major}.{header.version.minor}",
            point_format=int(header.point_format.id),
            scales=(float(header.x_scale), float(header.y_scale), float(header.z_scale)),
            offsets=(float(header.x_offset), float(header.y_offset), float(header.z_offset)),
            mins=mins,
            maxs=maxs,
            wkt=wkt,
            vlrs=vlrs,
            classification_note="未读取" if "classification" not in names else "",
            rgb_note="无 RGB" if "red" not in names else "含 RGB",
            station_origin=origin,
            origin_source=origin_info["source"],
            point_count_header=int(header_count),
            point_count_from_size=int(size_count),
            world_mins=world_mins,
            world_maxs=world_maxs,
            crs_note=note,
            sidecar_path=origin_info["sidecar_path"] or "",
        )


def rgb_to_uint8(red, green, blue) -> tuple[np.ndarray, str]:
    r = np.asarray(red)
    g = np.asarray(green)
    b = np.asarray(blue)
    mx = 0
    for ch in (r, g, b):
        if ch.size:
            mx = max(mx, int(np.max(ch)))
    channels = []
    for ch in (r, g, b):
        arr = ch.astype(np.float32, copy=False)
        if mx > 255:
            arr = arr / 256.0
        channels.append(np.clip(np.round(arr), 0, 255).astype(np.uint8))
    mode = "uint8_stored_in_uint16" if 0 < mx <= 255 else ("scaled_from_uint16" if mx > 255 else "empty")
    return np.column_stack(channels), mode


def stream_file(path: Path, chunk_size: int, apply_station_origin: bool = True):
    """生成 (xyz, rgb) 块。默认 xyz 已是世界坐标。"""
    import laspy

    path = Path(path)
    origin = resolve_station_origin(path)["origin"] if apply_station_origin else (0.0, 0.0, 0.0)
    with laspy.open(str(path), mode="r") as fh:
        _apply_header_count(fh.header, effective_point_count(path, fh.header))
        names = _dim_names(fh.header)
        has_rgb = "red" in names
        for pts in fh.chunk_iterator(chunk_size):
            xyz = np.column_stack(
                (
                    np.asarray(pts.x, dtype=np.float64),
                    np.asarray(pts.y, dtype=np.float64),
                    np.asarray(pts.z, dtype=np.float64),
                )
            )
            if apply_station_origin and origin != (0.0, 0.0, 0.0):
                xyz = to_world(xyz, origin)
            if has_rgb:
                rgb, _mode = rgb_to_uint8(pts.red, pts.green, pts.blue)
            else:
                rgb = np.zeros((len(xyz), 3), dtype=np.uint8)
            finite = np.isfinite(xyz).all(axis=1)
            if not np.any(finite):
                continue
            yield xyz[finite], rgb[finite]


def sample_notes(path: Path, chunk_size: int = 200_000) -> tuple[str, str]:
    import laspy

    path = Path(path)
    with laspy.open(str(path), mode="r") as fh:
        _apply_header_count(fh.header, effective_point_count(path, fh.header))
        names = _dim_names(fh.header)
        has_rgb = "red" in names
        has_cls = "classification" in names
        cls_nonzero = 0
        cls_seen = 0
        rgb_mode = "无 RGB"
        mx = 0
        for pts in fh.chunk_iterator(chunk_size):
            if has_cls:
                cls = np.asarray(pts.classification)
                cls_seen += int(cls.size)
                cls_nonzero += int(np.count_nonzero(cls))
            if has_rgb:
                for ch in (pts.red, pts.green, pts.blue):
                    arr = np.asarray(ch)
                    if arr.size:
                        mx = max(mx, int(np.max(arr)))
            break
        if has_rgb:
            rgb_mode = "16位字段内约为0-255" if 0 < mx <= 255 else ("按16位缩放到8位" if mx > 255 else "RGB 为空")
        if not has_cls:
            cls_note = "点格式无分类字段"
        elif cls_seen and cls_nonzero == 0:
            cls_note = "首块分类值全为 0，不使用分类"
        else:
            cls_note = "不使用分类字段"
        return cls_note, rgb_mode


def assert_output_safe(output: Path, files: list[Path]) -> Path:
    output = output.expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise RuntimeError("输出路径已存在且不是目录")
    for src in files:
        src = src.resolve()
        if not src.is_file():
            raise RuntimeError(f"找不到源文件: {src.name}")
        parent = src.parent
        if output == parent:
            raise RuntimeError("输出目录不能与源 LAS/LAZ 所在目录相同，请另选独立目录")
        if output == src:
            raise RuntimeError("输出路径不能是源文件")
        try:
            output.relative_to(parent)
        except ValueError:
            inside_source = False
        else:
            inside_source = True
        if inside_source:
            raise RuntimeError("输出目录不能位于源文件目录之内")
        try:
            src.relative_to(output)
        except ValueError:
            contains_source = False
        else:
            contains_source = True
        if contains_source:
            raise RuntimeError("输出目录不能包含源文件")
    output.mkdir(parents=True, exist_ok=True)
    return output

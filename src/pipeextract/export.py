"""逐段 OBJ/GLB、总场景、JSON 和 CSV。顶点是局部米，不是世界坐标。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .config import CLASS_ZH, LINK_ZH, STATUS_ZH
from .geom import angles_from_mask, basis_from_direction
from .models import Failure, Link, Segment, SourceInfo

DISCLAIMER = (
    "壳面半径是点云拟合半径，不是公称直径 DN。"
    "rms 是点到拟合圆柱的残差，不是绝对测量精度。"
    "纵向没有点的地方不补管段。"
)


def _color(seg: Segment) -> tuple[float, float, float]:
    if seg.status == "review" and seg.class_name == "pipe":
        rgb = (196, 145, 40)
    else:
        rgb = {
            "pipe": (52, 110, 168),
            "large_vertical_cylinder": (196, 84, 42),
            "large_cylinder": (184, 112, 48),
            "shell_fragment": (150, 112, 72),
            "beam_or_column": (110, 114, 120),
            "elbow": (36, 140, 96),
        }.get(seg.class_name, (80, 80, 80))
    return tuple(c / 255.0 for c in rgb)


def _tube(axis_point, direction, radius, s0, s1, angles, closed: bool) -> tuple[np.ndarray, np.ndarray]:
    u, v, w = basis_from_direction(direction)
    n_along = max(2, int(np.ceil((s1 - s0) / 0.15)) + 1)
    ss = np.linspace(s0, s1, n_along)
    an = np.asarray(angles, dtype=np.float64)
    verts = np.zeros((n_along * len(an), 3), dtype=np.float64)
    k = 0
    for s in ss:
        center = axis_point + w * s
        ring = center + radius * (np.cos(an)[:, None] * u + np.sin(an)[:, None] * v)
        verts[k : k + len(an)] = ring
        k += len(an)
    faces = []
    n_a = len(an)
    for i in range(n_along - 1):
        for j in range(n_a - (0 if closed else 1)):
            j2 = (j + 1) % n_a
            a = i * n_a + j
            b = i * n_a + j2
            c = a + n_a
            d = b + n_a
            if not closed and j2 == 0:
                continue
            faces.append((a, c, b))
            faces.append((b, c, d))
    if not faces:
        return verts[:0], np.zeros((0, 3), dtype=np.int32)
    return verts, np.asarray(faces, dtype=np.int32)


def _box(seg: Segment) -> tuple[np.ndarray, np.ndarray]:
    w = seg.direction / max(np.linalg.norm(seg.direction), 1e-12)
    u = seg.section_u if seg.section_u is not None else basis_from_direction(w)[0]
    u = u / max(np.linalg.norm(u), 1e-12)
    v = np.cross(w, u)
    v = v / max(np.linalg.norm(v), 1e-12)
    hw = max(seg.section_width_m, 0.01) * 0.5
    ht = max(seg.section_thickness_m, 0.01) * 0.5
    corners = []
    for s in (seg.s_min, seg.s_max):
        c = seg.point_at(s)
        for su in (-1, 1):
            for sv in (-1, 1):
                corners.append(c + u * hw * su + v * ht * sv)
    verts = np.asarray(corners, dtype=np.float64)
    faces = np.array(
        [
            (0, 2, 1), (1, 2, 3),
            (4, 5, 6), (5, 7, 6),
            (0, 1, 4), (1, 5, 4),
            (2, 6, 3), (3, 6, 7),
            (0, 4, 2), (2, 4, 6),
            (1, 3, 5), (3, 7, 5),
        ],
        dtype=np.int32,
    )
    return verts, faces


def _torus(seg: Segment) -> tuple[np.ndarray, np.ndarray]:
    assert seg.arc_center is not None and seg.arc_start is not None and seg.arc_normal is not None
    theta = float(seg.arc_angle_rad or 0.0)
    steps = max(6, int(np.ceil(np.degrees(theta) / 12.0)))
    angles = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    normal = seg.arc_normal / max(np.linalg.norm(seg.arc_normal), 1e-12)
    start = seg.arc_start / max(np.linalg.norm(seg.arc_start), 1e-12)
    bitangent = np.cross(normal, start)
    n_s = steps + 1
    n_a = len(angles)
    verts = np.zeros((n_s * n_a, 3), dtype=np.float64)
    ts = np.linspace(0.0, theta, n_s)
    k = 0
    for t in ts:
        radial = np.cos(t) * start + np.sin(t) * bitangent
        radial = radial / max(np.linalg.norm(radial), 1e-12)
        center = seg.arc_center + radial * float(seg.bend_radius_m)
        tangent = np.cross(normal, radial)
        tangent = tangent / max(np.linalg.norm(tangent), 1e-12)
        side = np.cross(tangent, radial)
        ring = center + float(seg.shell_radius_m) * (
            np.cos(angles)[:, None] * radial + np.sin(angles)[:, None] * side
        )
        verts[k : k + n_a] = ring
        k += n_a
    faces = []
    for i in range(n_s - 1):
        for j in range(n_a):
            j2 = (j + 1) % n_a
            a = i * n_a + j
            b = i * n_a + j2
            c = a + n_a
            d = b + n_a
            faces.append((a, c, b))
            faces.append((b, c, d))
    return verts, np.asarray(faces, dtype=np.int32)


def mesh_for(seg: Segment) -> tuple[np.ndarray, np.ndarray] | None:
    if seg.class_name == "beam_or_column":
        return _box(seg)
    if seg.mesh_mode == "torus" and seg.arc_center is not None:
        return _torus(seg)
    if seg.shell_radius_m <= 0 or seg.length_m <= 0:
        return None
    if seg.mesh_mode == "observed_arc":
        angles, closed = angles_from_mask(seg.angle_mask)
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False)
        closed = True
    return _tube(seg.axis_point, seg.direction, seg.shell_radius_m, seg.s_min, seg.s_max, angles, closed)


def _write_obj(path: Path, objects: list[tuple[str, np.ndarray, np.ndarray, tuple[float, float, float]]]) -> None:
    mtl_path = path.with_suffix(".mtl")
    lines = [f"mtllib {mtl_path.name}", "# 局部坐标，单位米。世界坐标 = 局部 + 原点。Z 向上。"]
    mtl = ["# 颜色只用于分辨对象"]
    offset = 1
    for name, verts, faces, color in objects:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        mtl.append(f"newmtl {safe}")
        mtl.append(f"Kd {color[0]:.4f} {color[1]:.4f} {color[2]:.4f}")
        mtl.append("d 1")
        lines.append(f"o {safe}")
        lines.append(f"usemtl {safe}")
        for v in verts:
            lines.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}")
        for f in faces:
            lines.append(f"f {f[0] + offset} {f[1] + offset} {f[2] + offset}")
        offset += len(verts)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    mtl_path.write_text("\n".join(mtl) + "\n", encoding="utf-8")


def _write_glb(path: Path, objects: list[tuple[str, np.ndarray, np.ndarray, tuple[float, float, float]]]) -> str | None:
    try:
        import trimesh
    except Exception as exc:  # pragma: no cover
        return f"未写 GLB：{exc}"
    scene = trimesh.Scene()
    for name, verts, faces, color in objects:
        if len(verts) == 0 or len(faces) == 0:
            continue
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        rgba = np.array([*(int(c * 255) for c in color), 255], dtype=np.uint8)
        mesh.visual.face_colors = np.tile(rgba, (len(faces), 1))
        scene.add_geometry(mesh, geom_name=name, node_name=name)
    if not scene.geometry:
        return "没有可写入的网格"
    scene.export(path)
    return None


def _segment_dict(seg: Segment, origin: np.ndarray, names: list[str]) -> dict:
    world = seg.axis_point + origin
    payload = {
        "logical_id": seg.logical_id,
        "segment_id": seg.segment_id,
        "class": seg.class_name,
        "class_zh": CLASS_ZH.get(seg.class_name, seg.class_name),
        "status": seg.status,
        "status_zh": STATUS_ZH.get(seg.status, seg.status),
        "identity": seg.identity,
        "identity_zh": {"unconfirmed": "未确认工艺身份", "confirmed_pipe": "人工确认为管道", "rejected_not_pipe": "人工拒绝为管道"}.get(seg.identity, seg.identity),
        "identity_note": "拟合状态不是工艺管身份。确认不会把相邻分段连成一根。",
        "shell_radius_m": None if seg.class_name == "beam_or_column" else seg.shell_radius_m,
        "shell_diameter_m": None if seg.class_name == "beam_or_column" else seg.shell_radius_m * 2.0,
        "diameter_is_nominal_dn": False,
        "length_m": seg.length_m,
        "axis_point_local_m": seg.axis_point.tolist(),
        "axis_point_world_m": world.tolist(),
        "axis_direction": seg.direction.tolist(),
        "s_min_m": seg.s_min,
        "s_max_m": seg.s_max,
        "rms_residual_m": seg.rms_m,
        "p95_abs_residual_m": seg.p95_m,
        "angular_coverage": seg.angular_coverage,
        "angular_bins": seg.angular_bins,
        "angular_bins_hit": seg.angular_bins_hit,
        "longitudinal_coverage": seg.longitudinal_coverage,
        "inlier_count": seg.inlier_count,
        "mesh_mode": seg.mesh_mode,
        "source_files": [names[i] for i in seg.source_files if 0 <= i < len(names)],
        "truncated_by_user_crop": seg.truncated_by_crop,
        "touches_data_boundary": seg.touches_data_boundary,
        "section_width_m": seg.section_width_m,
        "section_thickness_m": seg.section_thickness_m,
        "bend_radius_m": seg.bend_radius_m,
        "arc_center_local_m": None if seg.arc_center is None else seg.arc_center.tolist(),
        "arc_angle_deg": None if seg.arc_angle_rad is None else float(np.degrees(seg.arc_angle_rad)),
        "reason": seg.reason,
        "notes": seg.notes,
        "fit_disclaimer": DISCLAIMER,
    }
    return payload


def _failure_dict(item: Failure, origin: np.ndarray) -> dict:
    world = None if item.axis_point is None else (item.axis_point + origin).tolist()
    return {
        "reason": item.reason,
        "detail": item.detail,
        "shell_radius_m": item.radius_m,
        "length_m": item.length_m,
        "rms_residual_m": item.rms_m,
        "angular_coverage": item.angular_coverage,
        "inlier_count": item.inlier_count,
        "axis_point_world_m": world,
        "axis_direction": None if item.direction is None else item.direction.tolist(),
    }


def write_outputs(
    output: Path,
    segments: list[Segment],
    links: list[Link],
    failures: list[Failure],
    sources: list[SourceInfo],
    origin: np.ndarray,
    report: dict,
) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    pipe_dir = output / "pipes"
    pipe_dir.mkdir(exist_ok=True)
    names = [s.name for s in sources]
    objects = []
    written = []
    for seg in segments:
        built = mesh_for(seg)
        if built is None:
            continue
        verts, faces = built
        color = _color(seg)
        objects.append((seg.segment_id, verts, faces, color))
        one = [(seg.segment_id, verts, faces, color)]
        obj_path = pipe_dir / f"{seg.segment_id}.obj"
        _write_obj(obj_path, one)
        glb_note = _write_glb(pipe_dir / f"{seg.segment_id}.glb", one)
        written.append(seg.segment_id)
        if glb_note:
            report.setdefault("glb_warnings", []).append(f"{seg.segment_id}: {glb_note}")
    if objects:
        _write_obj(output / "scene.obj", objects)
        note = _write_glb(output / "scene.glb", objects)
        if note:
            report.setdefault("glb_warnings", []).append(f"scene: {note}")

    payload = {
        "schema": "pipeextract.v1",
        "units": "m",
        "axis_order": "X东 Y北 Z上，与源 LAS 轴一致，只做平移",
        "local_origin_world_m": origin.tolist(),
        "world_from_local": "world = local + local_origin_world_m",
        "crs_wkt": [s.wkt for s in sources if s.wkt],
        "epsg": None,
        "vertical_datum": None,
        "crs_note": (
            "世界坐标 = 各文件按自身 scale/offset 解码的 XYZ + 该测站局部原点（VLR 或 _coordinate_transform.txt）。"
            "未套用 EPSG，未把中央经线改成 117°，未使用 1985 国家高程基准。"
            "垂直基准以源 WKT 为准；源文件没有时记为未知。轨迹若提供，使用 Easting/Northing/Height，不做强制平移。"
        ),
        "station_origins_m": [
            {
                "name": s.name,
                "station_origin_m": list(s.station_origin),
                "origin_source": s.origin_source,
                "sidecar_path": s.sidecar_path,
                "world_mins_m": list(s.world_mins if s.world_mins != (0.0, 0.0, 0.0) else (
                    s.mins[0] + s.station_origin[0],
                    s.mins[1] + s.station_origin[1],
                    s.mins[2] + s.station_origin[2],
                )),
            }
            for s in sources
        ],
        "mesh_axis_note": "OBJ 与 GLB 的顶点数值都是局部测量坐标（Z 向上）。glTF 查看器若按 Y 向上显示，竖直方向会看错。导入三维软件时按 Z 向上，并与 JSON 中的轴线核对。本环境没有用 3ds Max 实测导入。",
        "disclaimer": DISCLAIMER,
        "sources": [
            {
                "name": s.name,
                "path": s.path,
                "point_count": s.point_count,
                "version": s.version,
                "point_format": s.point_format,
                "scales_m": s.scales,
                "offsets_m": s.offsets,
                "station_origin_m": list(s.station_origin),
                "origin_source": s.origin_source,
                "header_min_m": s.mins,
                "header_max_m": s.maxs,
                "world_min_m": list(s.world_mins),
                "world_max_m": list(s.world_maxs),
                "point_count_header": s.point_count_header,
                "point_count_from_size": s.point_count_from_size,
                "wkt": s.wkt,
                "vlrs": s.vlrs,
                "classification_note": s.classification_note,
                "rgb_note": s.rgb_note,
                "sha256": s.sha256,
                "size_bytes": s.size_bytes,
            }
            for s in sources
        ],
        "segments": [_segment_dict(s, origin, names) for s in segments],
        "links": [
            {
                "link_id": link.link_id,
                "type": link.type,
                "type_zh": LINK_ZH.get(link.type, link.type),
                "status": link.status,
                "segment_ids": link.segment_ids,
                "elbow_segment_id": link.elbow_segment_id,
                "angle_deg": link.angle_deg,
                "gap_m": link.gap_m,
                "evidence": link.evidence,
                "detail": link.detail,
            }
            for link in links
        ],
    }
    (output / "pipes.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "links.json").write_text(
        json.dumps(payload["links"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "failures.json").write_text(
        json.dumps([_failure_dict(f, origin) for f in failures], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_csv(output / "pipes.csv", payload["segments"])
    review_segments = [row for row in payload["segments"] if row.get("status") == "review"]
    unresolved_links = [row for row in payload["links"] if "unresolved" in str(row.get("type") or "") or row.get("status") in ("unresolved", "review")]
    accepted_n = sum(1 for row in payload["segments"] if row.get("status") == "accepted")
    review_queue = {
        "schema": "pipeextract.review_queue.v1",
        "purpose": "自动提取后需要人工复查或用辅助追踪补提的不确定对象。不是失败清单的全部拷贝。",
        "accepted_count": accepted_n,
        "review_count": len(review_segments),
        "unresolved_link_count": len(unresolved_links),
        "segments": review_segments,
        "unresolved_links": unresolved_links,
        "assist": "可在「人工辅助追踪」中对附近点云做点选或框选。PosL 可选，没有重叠时仍可按点云形状追踪。",
    }
    (output / "review_queue.json").write_text(json.dumps(review_queue, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(output / "review_queue.csv", review_segments)
    report["review_queue"] = {
        "accepted_count": accepted_n,
        "review_count": len(review_segments),
        "unresolved_link_count": len(unresolved_links),
        "path": str(output / "review_queue.json"),
    }
    (output / "run_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "坐标与单位.txt").write_text(
        "\n".join(
            [
                "单位：米",
                "局部坐标 = 世界坐标 - 局部原点（下面这组是本次输出用的平移，不是测站扫描原点）",
                "世界坐标 = 局部坐标 + 局部原点",
                f"输出局部原点（米）: {origin[0]:.4f} {origin[1]:.4f} {origin[2]:.4f}",
                "读取源 LAS 时：世界坐标 = 按该文件 scale/offset 解码的 XYZ + 该测站 VLR 或 _coordinate_transform 原点。",
                "不同测站原点不同，不能把未还原的局部坐标直接合并。",
                "坐标轴与源 LAS 一致，仅平移，无旋转。X 为东向，Y 为北向，Z 向上。",
                "未套用 EPSG。未改用中央经线 117°。未使用 1985 国家高程基准。",
                "垂直基准：源 WKT 没有给出时，程序不假定。",
                DISCLAIMER,
                "已接受直管的网格是拟合圆柱整周，角覆盖写在 JSON 里，不表示背面一定有实测点。",
                "待人工直管只输出观测弧。梁或柱候选是方盒，不是圆管。",
                "OBJ/GLB 均使用上述局部坐标。若软件默认 Y 向上，请改成 Z 向上再和 JSON 轴线核对。",
                "3ds Max 导入没有在本环境实测。",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return {"segments": str(len(written)), "scene_obj": str(output / "scene.obj")}


def _write_csv(path: Path, rows: list[dict]) -> None:
    headers = [
        "分段编号",
        "逻辑编号",
        "类别",
        "状态",
        "工艺身份",
        "壳面半径_米",
        "壳面直径_米",
        "是否公称直径DN",
        "长度_米",
        "拟合残差RMS_米",
        "残差P95_米",
        "角覆盖",
        "纵向覆盖",
        "内点数",
        "轴线点世界X",
        "轴线点世界Y",
        "轴线点世界Z",
        "轴线方向X",
        "轴线方向Y",
        "轴线方向Z",
        "网格方式",
        "来源文件",
        "触及用户裁区",
        "触及数据边界",
        "弯曲半径_米",
        "说明",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for row in rows:
            world = row["axis_point_world_m"]
            direction = row["axis_direction"]
            writer.writerow(
                [
                    row["segment_id"],
                    row["logical_id"],
                    row["class_zh"],
                    row["status_zh"],
                    row.get("identity_zh", "未确认工艺身份"),
                    "" if row["shell_radius_m"] is None else f"{row['shell_radius_m']:.4f}",
                    "" if row["shell_diameter_m"] is None else f"{row['shell_diameter_m']:.4f}",
                    "否",
                    f"{row['length_m']:.4f}",
                    f"{row['rms_residual_m']:.4f}",
                    f"{row['p95_abs_residual_m']:.4f}",
                    f"{row['angular_coverage']:.3f}",
                    f"{row['longitudinal_coverage']:.3f}",
                    row["inlier_count"],
                    f"{world[0]:.4f}",
                    f"{world[1]:.4f}",
                    f"{world[2]:.4f}",
                    f"{direction[0]:.6f}",
                    f"{direction[1]:.6f}",
                    f"{direction[2]:.6f}",
                    row["mesh_mode"],
                    ";".join(row["source_files"]),
                    "是" if row["truncated_by_user_crop"] else "否",
                    "是" if row["touches_data_boundary"] else "否",
                    "" if row["bend_radius_m"] is None else f"{row['bend_radius_m']:.4f}",
                    row["notes"],
                ]
            )


def segment_from_export(data: dict, origin: np.ndarray) -> Segment:
    """从 pipes.json 的一段记录还原 Segment。坐标回到局部米，与当时的 origin 一致。"""
    origin = np.asarray(origin, dtype=np.float64)
    if data.get("axis_point_local_m") is not None:
        axis = np.asarray(data["axis_point_local_m"], dtype=np.float64)
    elif data.get("axis_point_world_m") is not None:
        axis = np.asarray(data["axis_point_world_m"], dtype=np.float64) - origin
    else:
        raise ValueError("分段缺少轴线点")
    direction = np.asarray(data.get("axis_direction") or (0.0, 0.0, 1.0), dtype=np.float64)
    n_bins = int(data.get("angular_bins") or 36)
    mask = np.ones(n_bins, dtype=bool)
    hit = int(data.get("angular_bins_hit") or n_bins)
    if 0 < hit < n_bins:
        mask[hit:] = False
    arc = data.get("arc_center_local_m")
    ang = data.get("arc_angle_deg")
    return Segment(
        class_name=str(data.get("class") or "pipe"),
        status=str(data.get("status") or "review"),
        shell_radius_m=float(data.get("shell_radius_m") or 0.0),
        axis_point=axis,
        direction=direction,
        s_min=float(data.get("s_min_m") or 0.0),
        s_max=float(data.get("s_max_m") if data.get("s_max_m") is not None else data.get("length_m") or 0.0),
        rms_m=float(data.get("rms_residual_m") or 0.0),
        p95_m=float(data.get("p95_abs_residual_m") or 0.0),
        angular_coverage=float(data.get("angular_coverage") or 0.0),
        angular_bins=n_bins,
        angular_bins_hit=hit,
        angle_mask=mask,
        longitudinal_coverage=float(data.get("longitudinal_coverage") or 0.0),
        inlier_count=int(data.get("inlier_count") or 0),
        source_files=[],
        truncated_by_crop=bool(data.get("truncated_by_user_crop") or False),
        touches_data_boundary=bool(data.get("touches_data_boundary") or False),
        mesh_mode=str(data.get("mesh_mode") or "full_revolution"),
        notes=str(data.get("notes") or ""),
        reason=str(data.get("reason") or ""),
        logical_id=str(data.get("logical_id") or ""),
        segment_id=str(data.get("segment_id") or ""),
        identity=str(data.get("identity") or "unconfirmed"),
        section_width_m=float(data.get("section_width_m") or 0.0),
        section_thickness_m=float(data.get("section_thickness_m") or 0.0),
        bend_radius_m=None if data.get("bend_radius_m") is None else float(data["bend_radius_m"]),
        arc_center=None if arc is None else np.asarray(arc, dtype=np.float64),
        arc_angle_rad=None if ang is None else float(np.radians(ang)),
    )


def segments_from_export(path: Path, origin: np.ndarray) -> list[Segment]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("segments") or []
    else:
        items = []
    return [segment_from_export(item, origin) for item in items]


def failures_from_export(path: Path, origin: np.ndarray) -> list[Failure]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("failures") or []
    else:
        items = []
    origin = np.asarray(origin, dtype=np.float64)
    out: list[Failure] = []
    for item in items:
        world = item.get("axis_point_world_m")
        axis = None if world is None else np.asarray(world, dtype=np.float64) - origin
        direction = item.get("axis_direction")
        out.append(
            Failure(
                reason=str(item.get("reason") or ""),
                detail=str(item.get("detail") or ""),
                radius_m=item.get("shell_radius_m"),
                length_m=item.get("length_m"),
                rms_m=item.get("rms_residual_m"),
                angular_coverage=item.get("angular_coverage"),
                inlier_count=int(item.get("inlier_count") or 0),
                axis_point=axis,
                direction=None if direction is None else np.asarray(direction, dtype=np.float64),
            )
        )
    return out

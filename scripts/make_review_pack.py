"""把一次提取结果打成审查包：模型、清单、对照图。不放入原始 LAS。"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeextract.geom import axis_distance, basis_from_direction  # noqa: E402
from pipeextract.preview import render_view  # noqa: E402


def _parse_obj(path: Path):
    verts = []
    faces = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = []
            for tok in line.split()[1:]:
                idx.append(int(tok.split("/")[0]) - 1)
            if len(idx) >= 3:
                faces.append(idx[:3])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _check_models(output: Path, doc: dict) -> dict:
    origin = np.array(doc["local_origin_world_m"], dtype=np.float64)
    problems = []
    checked = 0
    for seg in doc["segments"]:
        sid = seg["segment_id"]
        obj = output / "pipes" / f"{sid}.obj"
        glb = output / "pipes" / f"{sid}.glb"
        if not obj.exists() or not glb.exists():
            problems.append(f"{sid} 缺少 OBJ 或 GLB")
            continue
        verts, faces = _parse_obj(obj)
        checked += 1
        if len(verts) < 4 or len(faces) < 2:
            problems.append(f"{sid} 网格过小 v={len(verts)} f={len(faces)}")
            continue
        if not np.isfinite(verts).all():
            problems.append(f"{sid} 顶点含非有限数")
        if verts.shape[1] != 3:
            problems.append(f"{sid} 顶点不是三维")
        if faces.min() < 0 or faces.max() >= len(verts):
            problems.append(f"{sid} 面索引越界")
        if np.max(np.abs(verts)) > 500:
            problems.append(f"{sid} 顶点不像局部米坐标，绝对值超过 500")
        world = np.array(seg["axis_point_local_m"]) + origin
        if not np.allclose(world, seg["axis_point_world_m"], atol=1e-4):
            problems.append(f"{sid} 世界坐标不等于局部坐标加原点")
        try:
            import trimesh

            mesh = trimesh.load(glb, force="mesh")
            if len(mesh.vertices) < 4 or len(mesh.faces) < 2:
                problems.append(f"{sid} GLB 拓扑过小")
            if abs(len(mesh.vertices) - len(verts)) > 5:
                problems.append(f"{sid} OBJ/GLB 顶点数不一致 {len(verts)} vs {len(mesh.vertices)}")
        except Exception as exc:
            problems.append(f"{sid} GLB 读入失败 {exc}")
    return {"checked": checked, "problems": problems}


def _slice_image(xyz: np.ndarray, seg: dict, width=640, height=640) -> Image.Image:
    axis = np.array(seg["axis_point_world_m"], dtype=np.float64)
    direction = np.array(seg["axis_direction"], dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    radius = float(seg["shell_radius_m"] or 0.05)
    length = float(seg["length_m"])
    sval, dist = axis_distance(xyz, axis, direction)
    mid = 0.5 * length
    slab = (np.abs(sval - mid) <= 0.08) & (dist <= max(0.45, radius * 3))
    pts = xyz[slab]
    u, v, _w = basis_from_direction(direction)
    rel = pts - axis if len(pts) else np.zeros((0, 3))
    xy = np.column_stack((rel @ u, rel @ v)) if len(pts) else np.zeros((0, 2))
    image = Image.new("RGB", (width, height), (248, 248, 246))
    draw = ImageDraw.Draw(image)
    span = max(0.35, radius * 3.2)
    scale = 0.42 * min(width, height) / span

    def proj(p):
        return width / 2 + p[0] * scale, height / 2 - p[1] * scale

    if len(xy):
        for p in xy[:: max(1, len(xy) // 4000)]:
            x, y = proj(p)
            if 0 <= x < width and 0 <= y < height:
                draw.point((x, y), fill=(40, 40, 40))
    if radius > 0:
        c = proj((0.0, 0.0))
        rad = radius * scale
        draw.ellipse((c[0] - rad, c[1] - rad, c[0] + rad, c[1] + rad), outline=(20, 90, 180), width=2)
    draw.text((12, 12), f"{seg['segment_id']} 截面  r={radius:.3f} m", fill=(0, 0, 0))
    draw.text((12, height - 28), "灰点=轴线中点附近的源点  蓝圈=拟合壳", fill=(0, 0, 0))
    return image


def build(output: Path, las: Path, zip_path: Path) -> dict:
    doc = json.loads((output / "pipes.json").read_text(encoding="utf-8"))
    report = json.loads((output / "run_report.json").read_text(encoding="utf-8"))
    import laspy

    cloud = laspy.read(str(las))
    xyz = np.column_stack((np.asarray(cloud.x), np.asarray(cloud.y), np.asarray(cloud.z))).astype(np.float64)
    origin = np.array(doc["local_origin_world_m"])
    local = (xyz - origin).astype(np.float32)
    # 抽稀，避免对照图过重
    if len(local) > 180000:
        sel = np.random.default_rng(0).choice(len(local), 180000, replace=False)
        local = local[sel]
        xyz_s = xyz[sel]
    else:
        xyz_s = xyz
    segs = []
    from pipeextract.models import Segment

    for raw in doc["segments"]:
        segs.append(
            Segment(
                class_name=raw["class"],
                status=raw["status"],
                shell_radius_m=float(raw["shell_radius_m"] or 0.0),
                axis_point=np.array(raw["axis_point_local_m"], dtype=np.float64),
                direction=np.array(raw["axis_direction"], dtype=np.float64),
                s_min=0.0,
                s_max=float(raw["length_m"]),
                rms_m=float(raw["rms_residual_m"]),
                p95_m=float(raw["p95_abs_residual_m"]),
                angular_coverage=float(raw["angular_coverage"]),
                angular_bins=int(raw["angular_bins"]),
                angular_bins_hit=int(raw["angular_bins_hit"]),
                angle_mask=np.ones(int(raw["angular_bins"]), dtype=bool),
                longitudinal_coverage=float(raw["longitudinal_coverage"]),
                inlier_count=int(raw["inlier_count"]),
                logical_id=raw["logical_id"],
                segment_id=raw["segment_id"],
                mesh_mode=raw["mesh_mode"],
            )
        )
    fig_dir = output / "figures"
    fig_dir.mkdir(exist_ok=True)
    render_view(local, None, segs, width=1100, height=820, mode="top").save(fig_dir / "top.png")
    render_view(local, None, segs, width=1100, height=820, mode="oblique").save(fig_dir / "oblique.png")
    render_view(local, None, segs, width=1100, height=820, mode="oblique", azimuth_deg=120, elevation_deg=12).save(
        fig_dir / "side.png"
    )
    pipes = [s for s in doc["segments"] if s["class"] == "pipe" and s["status"] == "accepted"]
    vertical = sorted([s for s in pipes if abs(s["axis_direction"][2]) > 0.9], key=lambda s: -s["length_m"])[:3]
    horizontal = sorted(
        [s for s in pipes if abs(s["axis_direction"][2]) < 0.35 and s["length_m"] > 0.8],
        key=lambda s: -s["inlier_count"],
    )[:2]
    for seg in vertical + horizontal:
        _slice_image(xyz_s, seg).save(fig_dir / f"section_{seg['segment_id']}.png")
    audit = _check_models(output, doc)
    note = output / "审查说明.txt"
    counts = report.get("counts", {})
    note.write_text(
        "\n".join(
            [
                "这是几何对象审查包，不是现场工艺管验收证书。",
                f"对象数 {report.get('segment_count')} 不是已确认工艺管根数。",
                f"用时 {report.get('seconds')} 秒，峰值内存 {report.get('peak_rss_mb')} MB。",
                f"分类计数 {counts}",
                f"局部原点 {doc['local_origin_world_m']} 米。世界坐标 = 局部坐标 + 原点。",
                "OBJ/GLB 顶点是局部米，Z 向上。壳面半径不是 DN。拟合残差不是绝对精度。",
                "弯头和支管没有可靠实体时只出现在 links.json，状态为 unresolved。",
                f"重导入检查对象 {audit['checked']}，问题 {len(audit['problems'])}。",
                *audit["problems"],
                "本包不含原始 LAS。",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (output / "reimport_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in output.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() in {".las", ".laz"}:
                continue
            if path.name.endswith(".bin"):
                continue
            zf.write(path, path.relative_to(output).as_posix())
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    return {"zip": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": digest, "audit": audit}


def main() -> int:
    if len(sys.argv) != 4:
        print("用法: python scripts/make_review_pack.py 输出目录 LAS路径 zip路径")
        return 2
    info = build(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps({k: info[k] for k in ("zip", "bytes", "sha256")}, ensure_ascii=False))
    print("problems", len(info["audit"]["problems"]))
    for item in info["audit"]["problems"][:20]:
        print(" ", item)
    return 0 if not info["audit"]["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

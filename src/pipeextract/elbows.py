"""弯头和支管。先在管端局部精炼轴线，再用标准长半径圆环（约 1.5 倍外径）在公有平面上构造弯头；有点支持才接受。轴线已相交且转角清楚、但圆环点不足时，仍可建立几何弯头。不把平行管或空洞连上。"""

from __future__ import annotations

import numpy as np

from .config import Params
from .decide import note_for
from .geom import axis_distance, unit
from .models import Link, Segment


def _endpoints(seg: Segment) -> list[tuple[np.ndarray, np.ndarray]]:
    d = unit(seg.direction)
    assert d is not None
    return [(seg.point_at(0.0), -d), (seg.point_at(seg.length_m), d)]


def _pipe_like(seg: Segment) -> bool:
    return seg.class_name == "pipe" and seg.shell_radius_m > 0 and seg.status in ("accepted", "review")


def _signed_angle(a: np.ndarray, b: np.ndarray, normal: np.ndarray) -> float:
    return float(np.arctan2(np.dot(np.cross(a, b), normal), np.dot(a, b)))


def _evaluate_fillet(
    xyz: np.ndarray,
    seg_a: Segment,
    seg_b: Segment,
    params: Params,
) -> dict | None:
    da = unit(seg_a.direction)
    db = unit(seg_b.direction)
    assert da is not None and db is not None
    A = np.column_stack((da, -db))
    try:
        ts, _, _, _ = np.linalg.lstsq(A, seg_b.axis_point - seg_a.axis_point, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if len(ts) < 2 or not np.all(np.isfinite(ts)):
        return None
    q1 = seg_a.axis_point + da * float(ts[0])
    q2 = seg_b.axis_point + db * float(ts[1])
    skew = float(np.linalg.norm(q1 - q2))
    if skew > 0.06:
        return {"ok": False, "reason": "轴线异面", "skew_m": skew}
    inter = 0.5 * (q1 + q2)
    ends_a = [seg_a.point_at(0.0), seg_a.point_at(seg_a.length_m)]
    ends_b = [seg_b.point_at(0.0), seg_b.point_at(seg_b.length_m)]
    ta = min(ends_a, key=lambda p: float(np.linalg.norm(p - inter)))
    tb = min(ends_b, key=lambda p: float(np.linalg.norm(p - inter)))
    ua = unit(ta - inter)
    ub = unit(tb - inter)
    if ua is None or ub is None:
        return {"ok": False, "reason": "端点与交点重合"}
    delta = float(np.degrees(np.arccos(np.clip(np.dot(ua, ub), -1.0, 1.0))))
    if delta < 25.0 or delta > 150.0:
        return {"ok": False, "reason": "转角不在弯头范围", "angle_deg": delta}
    shell = 0.5 * (seg_a.shell_radius_m + seg_b.shell_radius_m)
    if abs(seg_a.shell_radius_m - seg_b.shell_radius_m) > max(0.015, 0.25 * shell):
        return {"ok": False, "reason": "半径相差过大，未按变径或弯头连接", "angle_deg": delta}
    normal = unit(np.cross(ua, ub))
    if normal is None:
        return {"ok": False, "reason": "方向平行", "angle_deg": delta}
    half = np.radians(delta) * 0.5
    tan_half = float(np.tan(half))
    sin_half = float(np.sin(half))
    if tan_half < 1e-3 or sin_half < 1e-3:
        return {"ok": False, "reason": "转角过小", "angle_deg": delta}
    diameter = 2.0 * shell
    best = None
    for factor in (1.0, 1.5, 2.0, 3.0, 4.0):
        bend_r = factor * diameter
        tangent_len = bend_r * tan_half
        if tangent_len > 1.5:
            continue
        bis = unit(ua + ub)
        if bis is None:
            continue
        center = inter + bis * (bend_r / sin_half)
        va = unit((inter + ua * tangent_len) - center)
        vb = unit((inter + ub * tangent_len) - center)
        if va is None or vb is None:
            continue
        theta = _signed_angle(va, vb, normal)
        if theta < 0:
            theta = -theta
            normal = -normal
            va, vb = vb, va
        if theta < np.radians(20) or theta > np.radians(170):
            continue
        reach = bend_r + shell + 0.12
        near = xyz[np.linalg.norm(xyz - center, axis=1) < reach]
        if len(near) < 20:
            continue
        sa, da_ = axis_distance(near, seg_a.axis_point, seg_a.direction)
        sb, db_ = axis_distance(near, seg_b.axis_point, seg_b.direction)
        tol = params.residual_tol(shell)
        on_a = (np.abs(da_ - seg_a.shell_radius_m) < tol) & (sa >= -0.02) & (sa <= seg_a.length_m - 0.03)
        on_b = (np.abs(db_ - seg_b.shell_radius_m) < tol) & (sb >= 0.03) & (sb <= seg_b.length_m + 0.02)
        cand = near[~(on_a | on_b)]
        if len(cand) < 20:
            cand = near
        rel = cand - center
        inplane = rel - np.outer(rel @ normal, normal)
        dist_in = np.linalg.norm(inplane, axis=1)
        good = dist_in > 1e-5
        if int(good.sum()) < 20:
            continue
        direc = np.zeros_like(inplane)
        direc[good] = inplane[good] / dist_in[good, None]
        ang = np.arctan2(
            np.sum(np.cross(va, direc) * normal, axis=1),
            direc @ va,
        )
        on_arc = good & (ang >= -0.12) & (ang <= theta + 0.12)
        if int(on_arc.sum()) < 20:
            continue
        cl = center + direc[on_arc] * bend_r
        resid = np.abs(np.linalg.norm(cand[on_arc] - cl, axis=1) - shell)
        rms = float(np.sqrt(np.mean(resid * resid)))
        if rms > tol * 1.6:
            continue
        # 弧覆盖：把角度分成 8 箱
        bins = np.floor(np.clip(ang[on_arc], 0, theta) / theta * 8).astype(int)
        bins = np.clip(bins, 0, 7)
        cover = len(np.unique(bins)) / 8.0
        if cover < 0.35:
            continue
        record = {
            "ok": True,
            "bend_radius_m": bend_r,
            "center": center,
            "normal": normal,
            "start": va,
            "angle": theta,
            "shell_radius_m": shell,
            "rms_m": rms,
            "inliers": int(on_arc.sum()),
            "coverage": cover,
            "angle_deg": delta,
            "tangent_len": tangent_len,
        }
        if best is None or rms < best["rms_m"]:
            best = record
    if best is not None:
        return best
    return {"ok": False, "reason": "弯头区域点云不足以拟合圆环", "angle_deg": delta, "skew_m": skew}


def _elbow_segment(fit: dict, sources: list[int]) -> Segment:
    theta = float(fit["angle"])
    length = float(fit["bend_radius_m"] * theta)
    start_dir = unit(np.cross(fit["normal"], fit["start"]))
    if start_dir is None:
        start_dir = np.array([1.0, 0.0, 0.0])
    # 起点在圆弧起点
    origin = fit["center"] + fit["start"] * fit["bend_radius_m"]
    return Segment(
        class_name="elbow",
        status="accepted",
        shell_radius_m=float(fit["shell_radius_m"]),
        axis_point=origin,
        direction=start_dir,
        s_min=0.0,
        s_max=length,
        rms_m=float(fit["rms_m"]),
        p95_m=float(fit["rms_m"]),
        angular_coverage=float(fit["coverage"]),
        angular_bins=8,
        angular_bins_hit=int(round(fit["coverage"] * 8)),
        angle_mask=np.ones(8, dtype=bool),
        longitudinal_coverage=float(fit["coverage"]),
        inlier_count=int(fit["inliers"]),
        source_files=sources,
        mesh_mode="torus",
        notes=note_for("elbow_fit"),
        reason="elbow_fit",
        bend_radius_m=float(fit["bend_radius_m"]),
        arc_center=np.array(fit["center"], dtype=np.float64),
        arc_normal=np.array(fit["normal"], dtype=np.float64),
        arc_start=np.array(fit["start"], dtype=np.float64),
        arc_angle_rad=theta,
    )



def _axis_meeting(seg_a: Segment, seg_b: Segment) -> dict:
    """求两根直管轴线的交点、转角和最近端点。不看点云。"""
    da = unit(seg_a.direction)
    db = unit(seg_b.direction)
    if da is None or db is None:
        return {"ok": False, "reason": "方向无效"}
    A = np.column_stack((da, -db))
    try:
        ts, _, _, _ = np.linalg.lstsq(A, seg_b.axis_point - seg_a.axis_point, rcond=None)
    except np.linalg.LinAlgError:
        return {"ok": False, "reason": "轴线求解失败"}
    if len(ts) < 2 or not np.all(np.isfinite(ts)):
        return {"ok": False, "reason": "轴线求解失败"}
    q1 = seg_a.axis_point + da * float(ts[0])
    q2 = seg_b.axis_point + db * float(ts[1])
    skew = float(np.linalg.norm(q1 - q2))
    inter = 0.5 * (q1 + q2)
    ends_a = [seg_a.point_at(0.0), seg_a.point_at(seg_a.length_m)]
    ends_b = [seg_b.point_at(0.0), seg_b.point_at(seg_b.length_m)]
    ta = min(ends_a, key=lambda p: float(np.linalg.norm(p - inter)))
    tb = min(ends_b, key=lambda p: float(np.linalg.norm(p - inter)))
    other_a = ends_a[1] if np.allclose(ta, ends_a[0]) else ends_a[0]
    other_b = ends_b[1] if np.allclose(tb, ends_b[0]) else ends_b[0]

    def into_body(end_pt, other_pt):
        # 从交点指向管身。近端稍稍越过交点时，近端方向会指向管外，必须改用远端。
        body = unit(other_pt - inter)
        if body is not None:
            return body
        return unit(end_pt - inter)

    ua = into_body(ta, other_a)
    ub = into_body(tb, other_b)
    if ua is None or ub is None:
        return {"ok": False, "reason": "端点与交点重合", "skew_m": skew}
    # 弯头转角是走过接头时的方向改变：从一根管走向接头再进入另一根，不是两段从交点指向管身的夹角。
    # 例如 45° 弯，两段从交点指向管身夹角是 135°，转角应记 45°。
    delta = float(np.degrees(np.arccos(np.clip(np.dot(-ua, ub), -1.0, 1.0))))
    return {
        "ok": True,
        "skew_m": skew,
        "inter": inter,
        "delta_deg": delta,
        "ua": ua,
        "ub": ub,
        "ta": ta,
        "tb": tb,
        "end_gap_m": float(np.linalg.norm(ta - tb)),
        "end_a_m": float(np.linalg.norm(ta - inter)),
        "end_b_m": float(np.linalg.norm(tb - inter)),
        "da": da,
        "db": db,
    }


def _plausible_elbow_angle(delta_deg: float, params: Params, *, tight: bool) -> bool:
    if not tight:
        return 25.0 <= float(delta_deg) <= 150.0
    tol = float(getattr(params, "elbow_geom_angle_tol_deg", 20.0))
    return any(abs(float(delta_deg) - target) <= tol for target in (45.0, 60.0, 90.0))


def _geometric_fillet(meet: dict, shell: float, params: Params) -> dict | None:
    """用轴线交点构造圆环弯头。

    ua/ub 从交点指向已有管身。圆心落在两管所夹的扇形内（夹角 = 180° − 转角）。
    对 90° 弯这与转角扇形重合；对 45° 弯圆心在 135° 一侧，切点落在已有管段上。
    """
    delta = float(meet["delta_deg"])  # 中心线转角，如 45/90
    ua, ub = meet["ua"], meet["ub"]
    inter = meet["inter"]
    bis = unit(ua + ub)
    if bis is None:
        return None
    corner = float(np.degrees(np.arccos(np.clip(np.dot(ua, ub), -1.0, 1.0))))
    half = np.radians(corner) * 0.5
    tan_half = float(np.tan(half))
    sin_half = float(np.sin(half))
    if tan_half < 1e-3 or sin_half < 1e-3:
        return None
    diameter = 2.0 * shell
    best = None
    for factor in (1.5, 1.0, 2.0, 3.0, 4.0):
        bend_r = factor * diameter
        tangent_len = bend_r / tan_half
        if tangent_len > 1.5:
            continue
        nrm = unit(np.cross(-ua, ub))
        if nrm is None:
            continue
        nrm = np.array(nrm, dtype=np.float64, copy=True)
        center = inter + bis * (bend_r / sin_half)
        va = unit((inter + ua * tangent_len) - center)
        vb = unit((inter + ub * tangent_len) - center)
        if va is None or vb is None:
            continue
        theta = _signed_angle(va, vb, nrm)
        if theta < 0:
            theta = -theta
            nrm = -nrm
            va, vb = vb, va
        # 圆环扫角应接近转角，而不是两管身夹角。
        if theta < np.radians(20) or theta > np.radians(170):
            continue
        rec = {
            "ok": True,
            "geometric": True,
            "bend_radius_m": bend_r,
            "center": center,
            "normal": nrm,
            "start": va,
            "angle": theta,
            "shell_radius_m": shell,
            "rms_m": 0.0,
            "inliers": 0,
            "coverage": 1.0,
            "angle_deg": delta,
            "tangent_len": tangent_len,
            "skew_m": meet["skew_m"],
        }
        if factor == 1.5:
            return rec
        if best is None:
            best = rec
    return best



def _refine_window_m(seg: Segment, params: Params) -> float:
    r = max(float(seg.shell_radius_m), 1e-3)
    length = float(getattr(params, "elbow_end_refine_length_m", 1.0))
    diams = float(getattr(params, "elbow_end_refine_diameters", 6.0))
    return float(max(length, diams * 2.0 * r, 0.25))


def _end_local_axis(seg: Segment, end_s: float, xyz: np.ndarray, params: Params) -> tuple[np.ndarray, np.ndarray]:
    """用管端附近的点重估轴线。点不足时退回原轴线。不改原分段。"""
    d0 = unit(seg.direction)
    if d0 is None:
        return np.array(seg.axis_point, dtype=np.float64, copy=True), np.array(seg.direction, dtype=np.float64, copy=True)
    if xyz is None or len(xyz) < 12:
        return np.array(seg.axis_point, dtype=np.float64, copy=True), np.array(d0, dtype=np.float64, copy=True)
    end_pt = seg.point_at(end_s)
    win = _refine_window_m(seg, params)
    # 长轴倾斜时，真管端可能偏离原轴线数分米，先用包围盒再放宽径向。
    pad = max(win, 0.80)
    lo, hi = end_pt - pad, end_pt + pad
    box = (
        (xyz[:, 0] >= lo[0])
        & (xyz[:, 0] <= hi[0])
        & (xyz[:, 1] >= lo[1])
        & (xyz[:, 1] <= hi[1])
        & (xyz[:, 2] >= lo[2])
        & (xyz[:, 2] <= hi[2])
    )
    pts = xyz[box]
    if len(pts) < 12:
        return np.array(seg.axis_point, dtype=np.float64, copy=True), np.array(d0, dtype=np.float64, copy=True)
    s, rad = axis_distance(pts, seg.axis_point, d0)
    if end_s <= (seg.s_min + seg.s_max) * 0.5:
        along = (s >= float(seg.s_min) - 0.05) & (s <= float(seg.s_min) + win + 0.05)
    else:
        along = (s >= float(seg.s_max) - win - 0.05) & (s <= float(seg.s_max) + 0.05)
    # 径向放宽到能接到倾斜造成的偏移，但不把邻管并进来。
    lateral = max(0.60, 4.0 * seg.shell_radius_m)
    cand = pts[along & (rad <= lateral)]
    if len(cand) < 12:
        return np.array(seg.axis_point, dtype=np.float64, copy=True), np.array(d0, dtype=np.float64, copy=True)
    center = cand.mean(axis=0)
    _, _, vt = np.linalg.svd(cand - center, full_matrices=False)
    direction = unit(vt[0])
    if direction is None:
        return np.array(seg.axis_point, dtype=np.float64, copy=True), np.array(d0, dtype=np.float64, copy=True)
    if float(np.dot(direction, d0)) < 0:
        direction = -direction
    # 丢掉离新轴过远的点后再估一次。
    rel = cand - center
    dist = np.linalg.norm(rel - np.outer(rel @ direction, direction), axis=1)
    keep = dist <= max(3.0 * params.residual_tol(seg.shell_radius_m), 1.5 * seg.shell_radius_m)
    if int(keep.sum()) >= 12:
        cand = cand[keep]
        center = cand.mean(axis=0)
        _, _, vt = np.linalg.svd(cand - center, full_matrices=False)
        direction = unit(vt[0])
        if direction is None:
            return np.array(seg.axis_point, dtype=np.float64, copy=True), np.array(d0, dtype=np.float64, copy=True)
        if float(np.dot(direction, d0)) < 0:
            direction = -direction
    return center, direction


def _refined_end_segment(seg: Segment, end_s: float, xyz: np.ndarray, params: Params) -> Segment:
    """只改用于求交的轴线，原分段网格和编号不变。"""
    center, direction = _end_local_axis(seg, end_s, xyz, params)
    start = seg.point_at(seg.s_min)
    end = seg.point_at(seg.s_max)
    s0 = float(np.dot(start - center, direction))
    s1 = float(np.dot(end - center, direction))
    refined = seg.copy()
    refined.axis_point = center + direction * s0
    refined.direction = direction
    refined.s_min = 0.0
    refined.s_max = abs(s1 - s0) if abs(s1 - s0) > 1e-6 else seg.length_m
    if s1 < s0:
        refined.direction = -direction
        refined.axis_point = center + direction * s1
    return refined


def _nearer_end_s(seg: Segment, point: np.ndarray) -> float:
    p0, p1 = seg.point_at(seg.s_min), seg.point_at(seg.s_max)
    if float(np.linalg.norm(p0 - point)) <= float(np.linalg.norm(p1 - point)):
        return float(seg.s_min)
    return float(seg.s_max)


def _torus_point_support(
    xyz: np.ndarray,
    rec: dict,
    seg_a: Segment,
    seg_b: Segment,
    params: Params,
) -> dict | None:
    """用空隙处的点检查标准圆环：弧覆盖和 RMS。点不足则不算通过。"""
    if xyz is None or len(xyz) < 20:
        return None
    center = np.asarray(rec["center"], dtype=np.float64)
    normal = np.asarray(rec["normal"], dtype=np.float64)
    va = np.asarray(rec["start"], dtype=np.float64)
    theta = float(rec["angle"])
    bend_r = float(rec["bend_radius_m"])
    shell = float(rec["shell_radius_m"])
    tol = params.residual_tol(shell)
    reach = bend_r + shell + 0.15
    rel_all = xyz - center
    dist_all = np.linalg.norm(rel_all, axis=1)
    near = xyz[dist_all < reach]
    if len(near) < 20:
        return None
    sa, da_ = axis_distance(near, seg_a.axis_point, seg_a.direction)
    sb, db_ = axis_distance(near, seg_b.axis_point, seg_b.direction)
    on_a = (np.abs(da_ - seg_a.shell_radius_m) < tol) & (sa >= -0.02) & (sa <= seg_a.length_m + 0.02)
    on_b = (np.abs(db_ - seg_b.shell_radius_m) < tol) & (sb >= -0.02) & (sb <= seg_b.length_m + 0.02)
    cand = near[~(on_a | on_b)]
    if len(cand) < 20:
        return None
    rel = cand - center
    inplane = rel - np.outer(rel @ normal, normal)
    dist_in = np.linalg.norm(inplane, axis=1)
    good = dist_in > 1e-5
    if int(good.sum()) < 20:
        return None
    direc = np.zeros_like(inplane)
    direc[good] = inplane[good] / dist_in[good, None]
    ang = np.arctan2(np.sum(np.cross(va, direc) * normal, axis=1), direc @ va)
    on_arc = good & (ang >= -0.12) & (ang <= theta + 0.12)
    if int(on_arc.sum()) < 20:
        return None
    cl = center + direc[on_arc] * bend_r
    resid = np.abs(np.linalg.norm(cand[on_arc] - cl, axis=1) - shell)
    rms = float(np.sqrt(np.mean(resid * resid)))
    # 标准弯头圆心和弯半径受 1.0–2.0 D 约束，不是对点做最小二乘，残差门限比实测拟合略宽。
    if rms > max(tol * 2.5, 0.024):
        return None
    span = max(theta, 1e-3)
    bins = np.floor(np.clip(ang[on_arc], 0, span) / span * 8).astype(int)
    bins = np.clip(bins, 0, 7)
    cover = len(np.unique(bins)) / 8.0
    if cover < 0.35:
        return None
    supported = dict(rec)
    supported["ok"] = True
    supported["geometric"] = False
    supported["standard_bend"] = True
    supported["rms_m"] = rms
    supported["inliers"] = int(on_arc.sum())
    supported["coverage"] = cover
    return supported


def _standard_bend_torus(meet: dict, shell: float, params: Params, seg_a: Segment, seg_b: Segment) -> list[dict]:
    """按标准长半径在两轴公有平面上构造切线圆环。思路来自 Kang 等（2020）/ scan_to_bim 的切线圆环与 elbow reach，实现是我们自己的。"""
    if not meet.get("ok"):
        return []
    delta = float(meet["delta_deg"])
    if not _plausible_elbow_angle(delta, params, tight=True):
        return []
    reach = float(getattr(params, "elbow_reach_m", 0.9))
    # 交点到两端的距离允许到 reach，才能接上 0.50–0.88 m 的空隙。
    if float(meet["end_a_m"]) > reach or float(meet["end_b_m"]) > reach:
        return []
    ua, ub = meet["ua"], meet["ub"]
    inter = meet["inter"]
    da = -ua  # 从管身走向交点
    db = -ub
    theta = np.radians(delta)
    half = 0.5 * theta
    tan_half = float(np.tan(half))
    cos_half = float(np.cos(half))
    if tan_half < 1e-3 or cos_half < 1e-3:
        return []
    bis = unit(da + db)
    if bis is None:
        return []
    nrm = unit(np.cross(da, -db))
    if nrm is None:
        nrm = unit(np.cross(da, db))
    if nrm is None:
        return []
    diameter = 2.0 * shell
    default = float(getattr(params, "elbow_bend_ratio", 1.5))
    lo = float(getattr(params, "elbow_min_bend_ratio", 1.0))
    hi = float(getattr(params, "elbow_max_bend_ratio", 2.0))
    factors = []
    for f in (default, lo, 0.5 * (default + lo), 0.5 * (default + hi), hi):
        f = float(max(lo, min(hi, f)))
        if f not in factors:
            factors.append(f)
    # 各管从远端到交点还剩多少，弯头切点不能吃掉整根直管。
    room_a = max(0.0, seg_a.length_m + float(meet["end_a_m"]) - 0.05)
    room_b = max(0.0, seg_b.length_m + float(meet["end_b_m"]) - 0.05)
    room = min(room_a, room_b)
    recs: list[dict] = []
    for factor in factors:
        bend_r = factor * diameter
        back = bend_r * tan_half
        if back > room and tan_half > 1e-3:
            back = room
            bend_r = back / tan_half
            if bend_r < lo * diameter:
                continue
        if back <= 1e-4:
            continue
        center = inter - bis * (bend_r / cos_half)
        ta = inter - da * back
        tb = inter - db * back
        va = unit(ta - center)
        vb = unit(tb - center)
        if va is None or vb is None:
            continue
        nrm_use = np.array(nrm, dtype=np.float64, copy=True)
        sweep = _signed_angle(va, vb, nrm_use)
        if sweep < 0:
            sweep = -sweep
            nrm_use = -nrm_use
            va, vb = vb, va
        if sweep < np.radians(20) or sweep > np.radians(170):
            continue
        rec = {
            "ok": True,
            "standard_bend": True,
            "geometric": False,
            "bend_radius_m": float(bend_r),
            "center": center,
            "normal": nrm_use,
            "start": va,
            "angle": float(sweep),
            "shell_radius_m": float(shell),
            "rms_m": 0.0,
            "inliers": 0,
            "coverage": 0.0,
            "angle_deg": delta,
            "tangent_len": float(back),
            "skew_m": float(meet["skew_m"]),
        }
        recs.append(rec)
    # 1.5 D 优先，其余作短管或更宽松空隙的备选。
    recs.sort(key=lambda r: (0 if abs(r["bend_radius_m"] / diameter - default) < 1e-6 else 1, r["bend_radius_m"]))
    return recs


def _resolve_elbow(xyz: np.ndarray, seg_a: Segment, seg_b: Segment, params: Params) -> dict:
    """先不按无限长轴线 0.06 m 异面阈值硬拒绝。长轴倾斜时先做端点局部精炼，再尝试标准长半径圆环。"""
    meet0 = _axis_meeting(seg_a, seg_b)
    if not meet0.get("ok"):
        return meet0
    shell = 0.5 * (seg_a.shell_radius_m + seg_b.shell_radius_m)
    if abs(seg_a.shell_radius_m - seg_b.shell_radius_m) > max(0.015, 0.25 * shell):
        return {
            "ok": False,
            "reason": "半径相差过大，未按变径或弯头连接",
            "angle_deg": meet0["delta_deg"],
            "skew_m": meet0["skew_m"],
            "coaxial": abs(float(np.dot(meet0["da"], meet0["db"]))) >= 0.985,
        }
    if not _plausible_elbow_angle(meet0["delta_deg"], params, tight=False) and not _plausible_elbow_angle(
        meet0.get("delta_deg", -1.0), params, tight=True
    ):
        # 长轴倾斜时粗转角可能略偏，仍允许进入局部精炼。
        pass
    meet_skew = float(getattr(params, "elbow_meet_skew_m", 0.06))
    end_limit = max(0.40, 6.0 * shell)
    # 1) 原轴线已经接近相交时，沿用原有点拟合 / 近端几何弯头。
    if meet0["skew_m"] <= meet_skew and _plausible_elbow_angle(meet0["delta_deg"], params, tight=False):
        if meet0["end_a_m"] <= end_limit and meet0["end_b_m"] <= end_limit:
            if xyz is not None and len(xyz):
                fitted = _evaluate_fillet(xyz, seg_a, seg_b, params)
                if fitted and fitted.get("ok"):
                    fitted["geometric"] = False
                    return fitted
            if _plausible_elbow_angle(meet0["delta_deg"], params, tight=True):
                geom = _geometric_fillet(meet0, shell, params)
                if geom is not None:
                    return geom
    # 2) 端点局部精炼 + 标准长半径圆环。不在精炼前用 0.06 m 异面阈值拒绝。
    #    只在空隙点支持圆环时接受，空洞不补造。
    mid = 0.5 * (np.asarray(meet0["ta"], dtype=np.float64) + np.asarray(meet0["tb"], dtype=np.float64))
    seg_ar = _refined_end_segment(seg_a, _nearer_end_s(seg_a, mid), xyz, params)
    seg_br = _refined_end_segment(seg_b, _nearer_end_s(seg_b, mid), xyz, params)
    meet = _axis_meeting(seg_ar, seg_br)
    if not meet.get("ok"):
        return {
            "ok": False,
            "reason": meet.get("reason", "轴线求解失败"),
            "skew_m": meet0["skew_m"],
            "angle_deg": meet0.get("delta_deg"),
        }
    if not _plausible_elbow_angle(meet["delta_deg"], params, tight=True):
        return {
            "ok": False,
            "reason": "转角不在弯头范围",
            "angle_deg": meet["delta_deg"],
            "skew_m": meet["skew_m"],
        }
    tori = _standard_bend_torus(meet, shell, params, seg_ar, seg_br) or []
    if tori and xyz is not None and len(xyz):
        best = None
        for torus in tori:
            supported = _torus_point_support(xyz, torus, seg_ar, seg_br, params)
            if supported and supported.get("ok"):
                if best is None or supported["rms_m"] < best["rms_m"]:
                    best = supported
        if best is not None:
            return best
    return {
        "ok": False,
        "reason": "弯头区域点云不足以拟合圆环" if (xyz is not None and len(xyz)) else "轴线异面",
        "angle_deg": meet.get("delta_deg", meet0.get("delta_deg")),
        "skew_m": meet.get("skew_m", meet0.get("skew_m")),
    }


def _tee_candidate(branch: Segment, end_pt: np.ndarray, outward: np.ndarray, header: Segment) -> dict | None:
    if header is branch or header.shell_radius_m <= 0:
        return None
    hb = unit(header.direction)
    bb = unit(branch.direction)
    if hb is None or bb is None:
        return None
    ang = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(hb, bb))), 0.0, 1.0))))
    if ang < 40.0 or ang > 140.0:
        return None
    sval, radial = axis_distance(end_pt.reshape(1, 3), header.axis_point, header.direction)
    s = float(sval[0])
    rad = float(radial[0])
    margin = max(0.18, 1.6 * header.shell_radius_m, 1.6 * branch.shell_radius_m)
    if s < margin or s > header.length_m - margin:
        return None
    gap = abs(rad - header.shell_radius_m)
    if gap > max(0.08, 1.2 * branch.shell_radius_m):
        return None
    if rad > header.shell_radius_m + max(0.12, 2.0 * branch.shell_radius_m):
        return None
    axis_pt = header.point_at(float(np.clip(s, 0.0, header.length_m)))
    toward = axis_pt - end_pt
    norm = float(np.linalg.norm(toward))
    if norm < 1e-6:
        return None
    align = float(np.dot(outward, toward / norm))
    if align < 0.35:
        return None
    if branch.shell_radius_m > header.shell_radius_m * 1.8 + 0.02:
        return None
    return {"gap_m": gap, "angle_deg": ang, "align": align, "s": s}


def apply_resolved_runs(segments: list[Segment], links: list[Link]) -> list[Segment]:
    """已解析弯头/变径把两侧直管收成同一逻辑管线；分段网格和 segment_id 不变。三通不合并逻辑号。"""
    by_id = {s.segment_id: s for s in segments if s.segment_id}
    parent = {sid: sid for sid in by_id}

    def find(sid: str) -> str:
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for link in links:
        if link.status != "supported" or link.type not in ("elbow", "radius_change"):
            continue
        ids = [i for i in list(link.segment_ids) + ([link.elbow_segment_id] if link.elbow_segment_id else []) if i in by_id]
        for a, b in zip(ids, ids[1:]):
            union(a, b)
    from collections import defaultdict

    groups: dict[str, list[Segment]] = defaultdict(list)
    for sid, seg in by_id.items():
        groups[find(sid)].append(seg)
    for members in groups.values():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda s: (0 if s.class_name == "pipe" else 1, s.logical_id or s.segment_id))
        logical = members[0].logical_id or members[0].segment_id.split("-")[0]
        for seg in members:
            seg.logical_id = logical
            extra = "与相邻直管或弯头同属一条逻辑管线，分段网格仍按段输出，没有把整条跑成一根圆柱。"
            if extra not in (seg.notes or ""):
                seg.notes = ((seg.notes or "") + " " + extra).strip()
    return segments


def summarize_fittings(segments: list[Segment], links: list[Link]) -> dict:
    """供 run_report 使用的解析统计。"""
    from collections import Counter, defaultdict

    by_type_status = Counter((link.type, link.status) for link in links)
    resolved = [link for link in links if link.status == "supported"]
    unresolved = [
        link
        for link in links
        if link.status == "unresolved" or "unresolved" in str(link.type)
    ]
    runs: dict[str, list[Segment]] = defaultdict(list)
    for seg in segments:
        if seg.class_name in ("pipe", "elbow"):
            runs[seg.logical_id or seg.segment_id or id(seg)].append(seg)
    accepted_runs = []
    for lid, members in runs.items():
        pipes = [s for s in members if s.class_name == "pipe"]
        if any(s.status == "accepted" for s in pipes) or (
            not pipes and any(s.class_name == "elbow" and s.status == "accepted" for s in members)
        ):
            accepted_runs.append((lid, members, sum(s.length_m for s in members)))
    acc_pipes = [s for s in segments if s.class_name == "pipe" and s.status == "accepted"]
    return {
        "link_count": len(links),
        "resolved_link_count": len(resolved),
        "unresolved_link_count": len(unresolved),
        "links_by_type_status": {f"{k[0]}_{k[1]}": v for k, v in sorted(by_type_status.items())},
        "accepted_pipe_segments": len(acc_pipes),
        "accepted_pipe_segment_length_m": round(sum(s.length_m for s in acc_pipes), 3),
        "accepted_logical_runs": len(accepted_runs),
        "accepted_logical_run_length_m": round(sum(item[2] for item in accepted_runs), 3),
        "longest_logical_run_m": round(max((item[2] for item in accepted_runs), default=0.0), 3),
        "longest_accepted_pipe_segment_m": round(max((s.length_m for s in acc_pipes), default=0.0), 3),
    }


def find_connections(
    segments: list[Segment],
    xyz: np.ndarray,
    params: Params,
    next_link: int,
    next_elbow: int,
) -> tuple[list[Segment], list[Link], int, int]:
    pipes = [s for s in segments if _pipe_like(s)]
    ends: list[tuple[int, int, np.ndarray]] = []
    for i, seg in enumerate(pipes):
        for k, (pt, _out) in enumerate(_endpoints(seg)):
            ends.append((i, k, pt))
    if len(ends) < 2:
        return [], [], next_link, next_elbow

    def limit(i: int, j: int) -> float:
        r = pipes[i].shell_radius_m + pipes[j].shell_radius_m
        return float(min(0.9, max(0.16, 8.0 * r)))

    neighbors: dict[tuple[int, int], list[tuple[float, int, int]]] = {(i, k): [] for i, k, _ in ends}
    outward = {i: _endpoints(seg) for i, seg in enumerate(pipes)}
    for a in range(len(ends)):
        ia, ka, pa = ends[a]
        for b in range(a + 1, len(ends)):
            ib, kb, pb = ends[b]
            if ia == ib:
                continue
            dist = float(np.linalg.norm(pa - pb))
            if dist > limit(ia, ib):
                continue
            da = outward[ia][ka][1]
            db = outward[ib][kb][1]
            turn = float(np.degrees(np.arccos(np.clip(np.dot(da, db), -1.0, 1.0))))
            if turn < 25.0 or turn > 150.0:
                continue
            neighbors[(ia, ka)].append((dist, ib, kb))
            neighbors[(ib, kb)].append((dist, ia, ka))

    used: set[tuple[int, int]] = set()
    seen_pairs: set[tuple[str, str]] = set()
    new_segments: list[Segment] = []
    links: list[Link] = []

    def remember(ids: list[str]) -> bool:
        key = tuple(sorted(ids))
        if key in seen_pairs:
            return False
        seen_pairs.add(key)
        return True
    for key, nbs in neighbors.items():
        if len(nbs) >= 2:
            # 一支端点附近有两根以上，先记支管，不假装三通
            ia, ka = key
            if key in used:
                continue
            ids = [pipes[ia].segment_id]
            for _d, ib, kb in nbs:
                ids.append(pipes[ib].segment_id)
                used.add((ib, kb))
            used.add(key)
            if not remember(sorted(set(ids))):
                continue
            links.append(
                Link(
                    link_id=f"L{next_link:04d}",
                    type="branch_unresolved",
                    status="unresolved",
                    segment_ids=sorted(set(ids)),
                    elbow_segment_id=None,
                    angle_deg=None,
                    gap_m=float(min(d for d, _, _ in nbs)),
                    evidence="一个端点附近有多根管端",
                    detail="未拟合三通，也未假定连通。",
                )
            )
            next_link += 1

    for key, nbs in neighbors.items():
        if key in used or len(nbs) != 1:
            continue
        dist, ib, kb = nbs[0]
        other = (ib, kb)
        if other in used:
            continue
        back = neighbors[other]
        if len(back) != 1 or back[0][1] != key[0] or back[0][2] != key[1]:
            continue
        ia, ka = key
        seg_a = pipes[ia]
        seg_b = pipes[ib]
        used.add(key)
        used.add(other)
        ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(unit(seg_a.direction), unit(seg_b.direction))), 0, 1))))
        # 上面用了 abs，平行会得到小角度。改用端点朝向。
        if not remember([seg_a.segment_id, seg_b.segment_id]):
            continue
        fit = _resolve_elbow(xyz, seg_a, seg_b, params)
        if fit and fit.get("ok"):
            elbow = _elbow_segment(fit, sorted(set(seg_a.source_files) | set(seg_b.source_files)))
            if fit.get("geometric"):
                elbow.reason = "elbow_geometry"
                elbow.notes = note_for("elbow_geometry")
            elif fit.get("standard_bend"):
                elbow.reason = "elbow_standard_bend"
                elbow.notes = note_for("elbow_standard_bend")
            elbow.logical_id = f"E{next_elbow:04d}"
            elbow.segment_id = f"{elbow.logical_id}-S01"
            next_elbow += 1
            new_segments.append(elbow)
            links.append(
                Link(
                    link_id=f"L{next_link:04d}",
                    type="elbow",
                    status="supported",
                    segment_ids=[seg_a.segment_id, seg_b.segment_id],
                    elbow_segment_id=elbow.segment_id,
                    angle_deg=float(fit["angle_deg"]),
                    gap_m=dist,
                    evidence=(
                        "按轴线交点建立几何弯头（圆环点云不足）"
                        if fit.get("geometric")
                        else (
                            "端点局部精炼后按标准长半径圆环拟合，弧段点云覆盖和残差通过"
                            if fit.get("standard_bend")
                            else "弯头圆环拟合通过覆盖和残差检查"
                        )
                    ),
                    detail=(
                        "弯头是独立分段，与两侧直管同属一条逻辑管线，没有并成一根圆柱网格。"
                    ),
                )
            )
        else:
            reason = (fit or {}).get("reason", "未解析")
            # 共轴且半径不同：只在端点很近时记为已解析变径，否则仍待人工。
            coaxial = bool((fit or {}).get("coaxial"))
            if "半径" in str(reason) and coaxial and dist <= max(0.20, 3.0 * max(seg_a.shell_radius_m, seg_b.shell_radius_m)):
                links.append(
                    Link(
                        link_id=f"L{next_link:04d}",
                        type="radius_change",
                        status="supported",
                        segment_ids=[seg_a.segment_id, seg_b.segment_id],
                        elbow_segment_id=None,
                        angle_deg=0.0,
                        gap_m=dist,
                        evidence="共轴端点接近且半径不同，记为变径",
                        detail="未生成变径网格，两侧直管同属一条逻辑管线。",
                    )
                )
            else:
                kind = "radius_change_unresolved" if "半径" in str(reason) else "elbow_unresolved"
                skew = (fit or {}).get("skew_m")
                angle = (fit or {}).get("angle_deg", ang)
                parts = [f"端点距 {dist:.3f} m", f"转角 {float(angle):.1f}°"]
                if skew is not None:
                    parts.append(f"轴线异面间距 {float(skew):.3f} m")
                parts.append("未生成弯头网格。局部精炼后仍异面、空隙没有圆环点支持、交点离管端过远或转角接近平行时不连接。")
                links.append(
                    Link(
                        link_id=f"L{next_link:04d}",
                        type=kind,
                        status="unresolved",
                        segment_ids=[seg_a.segment_id, seg_b.segment_id],
                        elbow_segment_id=None,
                        angle_deg=float(angle) if angle is not None else None,
                        gap_m=dist,
                        evidence=str(reason),
                        detail="，".join(parts),
                    )
                )
        next_link += 1
    # 管端碰到另一根管的侧面：解析为支管/三通，不合并逻辑号，也不把平行管连上。
    for i, seg in enumerate(pipes):
        for k, (pt, outward_dir) in enumerate(_endpoints(seg)):
            if (i, k) in used:
                continue
            best = None
            for header in pipes:
                hit = _tee_candidate(seg, pt, outward_dir, header)
                if hit is None:
                    continue
                if best is None or hit["gap_m"] < best[0]["gap_m"]:
                    best = (hit, header)
            if best is None:
                continue
            hit, header = best
            used.add((i, k))
            if not remember([seg.segment_id, header.segment_id]):
                continue
            links.append(
                Link(
                    link_id=f"L{next_link:04d}",
                    type="branch",
                    status="supported",
                    segment_ids=[seg.segment_id, header.segment_id],
                    elbow_segment_id=None,
                    angle_deg=float(hit["angle_deg"]),
                    gap_m=float(hit["gap_m"]),
                    evidence="管端落到另一根管的侧面，方向和半径匹配",
                    detail="已解析为支管/三通。主管与支管保持两条逻辑管线，平行管廊不会因此合并。未生成三通实体网格。",
                )
            )
            next_link += 1

    shells = [
        s
        for s in segments
        if s.class_name in ("large_vertical_cylinder", "large_cylinder") and s.shell_radius_m > 0 and s.segment_id
    ]
    for i, seg in enumerate(pipes):
        for k, (pt, outward_dir) in enumerate(_endpoints(seg)):
            if (i, k) in used:
                continue
            best = None
            for shell in shells:
                sval, radial = axis_distance(pt.reshape(1, 3), shell.axis_point, shell.direction)
                if float(sval[0]) < -0.25 or float(sval[0]) > shell.length_m + 0.25:
                    continue
                gap = abs(float(radial[0]) - shell.shell_radius_m)
                if gap > max(0.20, 2.8 * seg.shell_radius_m):
                    continue
                axis_pt = shell.point_at(float(np.clip(sval[0], 0.0, shell.length_m)))
                toward = axis_pt - pt
                norm = float(np.linalg.norm(toward))
                if norm < 1e-6:
                    continue
                align = abs(float(np.dot(outward_dir, toward / norm)))
                if align < 0.40:
                    continue
                if best is None or gap < best[0]:
                    best = (gap, shell, align)
            if best is None:
                continue
            gap, shell, align = best
            used.add((i, k))
            clear = align >= 0.85 and gap <= 0.08
            links.append(
                Link(
                    link_id=f"L{next_link:04d}",
                    type="shell_nozzle" if clear else "shell_nozzle_unresolved",
                    status="supported" if clear else "unresolved",
                    segment_ids=[seg.segment_id, shell.segment_id],
                    elbow_segment_id=None,
                    angle_deg=None,
                    gap_m=float(gap),
                    evidence="管端靠近大圆柱壳且方向对齐较好" if clear else "管端靠近大圆柱壳，两者半径差大",
                    detail=(
                        f"方向对齐 {align:.2f}。未做罐体提取，未把壳体半径当作这根管的直径，也未生成接头网格。"
                    ),
                )
            )
            next_link += 1
    return new_segments, links, next_link, next_elbow

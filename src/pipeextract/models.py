"""提取结果的数据结构。坐标默认为工程局部米制，世界坐标 = 局部 + 原点。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SourceInfo:
    path: str
    name: str
    point_count: int
    version: str
    point_format: int
    scales: tuple[float, float, float]
    offsets: tuple[float, float, float]
    mins: tuple[float, float, float]
    maxs: tuple[float, float, float]
    wkt: str
    vlrs: list[dict]
    classification_note: str = ""
    rgb_note: str = ""
    sha256: str = ""
    size_bytes: int = 0
    mtime_ns: int = 0
    station_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_source: str = "none"
    point_count_header: int = 0
    point_count_from_size: int = 0
    world_mins: tuple[float, float, float] = (0.0, 0.0, 0.0)
    world_maxs: tuple[float, float, float] = (0.0, 0.0, 0.0)
    crs_note: str = ""
    sidecar_path: str = ""


@dataclass
class Segment:
    class_name: str
    status: str
    shell_radius_m: float
    axis_point: np.ndarray
    direction: np.ndarray
    s_min: float
    s_max: float
    rms_m: float
    p95_m: float
    angular_coverage: float
    angular_bins: int
    angular_bins_hit: int
    angle_mask: np.ndarray
    longitudinal_coverage: float
    inlier_count: int
    source_files: list[int] = field(default_factory=list)
    truncated_by_crop: bool = False
    touches_data_boundary: bool = False
    mesh_mode: str = "full_revolution"
    notes: str = ""
    reason: str = ""
    logical_id: str = ""
    segment_id: str = ""
    identity: str = "unconfirmed"
    section_width_m: float = 0.0
    section_thickness_m: float = 0.0
    section_u: np.ndarray | None = None
    bend_radius_m: float | None = None
    arc_center: np.ndarray | None = None
    arc_normal: np.ndarray | None = None
    arc_start: np.ndarray | None = None
    arc_angle_rad: float | None = None
    verification_mode: str = "full"

    @property
    def length_m(self) -> float:
        return float(self.s_max - self.s_min)

    def point_at(self, s: float) -> np.ndarray:
        return self.axis_point + self.direction * float(s)

    def copy(self) -> "Segment":
        return Segment(
            class_name=self.class_name,
            status=self.status,
            shell_radius_m=self.shell_radius_m,
            axis_point=np.array(self.axis_point, dtype=np.float64, copy=True),
            direction=np.array(self.direction, dtype=np.float64, copy=True),
            s_min=self.s_min,
            s_max=self.s_max,
            rms_m=self.rms_m,
            p95_m=self.p95_m,
            angular_coverage=self.angular_coverage,
            angular_bins=self.angular_bins,
            angular_bins_hit=self.angular_bins_hit,
            angle_mask=np.array(self.angle_mask, copy=True),
            longitudinal_coverage=self.longitudinal_coverage,
            inlier_count=self.inlier_count,
            source_files=list(self.source_files),
            truncated_by_crop=self.truncated_by_crop,
            touches_data_boundary=self.touches_data_boundary,
            mesh_mode=self.mesh_mode,
            notes=self.notes,
            reason=self.reason,
            logical_id=self.logical_id,
            segment_id=self.segment_id,
            identity=self.identity,
            section_width_m=self.section_width_m,
            section_thickness_m=self.section_thickness_m,
            section_u=None if self.section_u is None else np.array(self.section_u, copy=True),
            bend_radius_m=self.bend_radius_m,
            arc_center=None if self.arc_center is None else np.array(self.arc_center, copy=True),
            arc_normal=None if self.arc_normal is None else np.array(self.arc_normal, copy=True),
            arc_start=None if self.arc_start is None else np.array(self.arc_start, copy=True),
            arc_angle_rad=self.arc_angle_rad,
            verification_mode=self.verification_mode,
        )


@dataclass
class Failure:
    reason: str
    detail: str
    radius_m: float | None = None
    length_m: float | None = None
    rms_m: float | None = None
    angular_coverage: float | None = None
    inlier_count: int = 0
    axis_point: np.ndarray | None = None
    direction: np.ndarray | None = None


@dataclass
class Link:
    link_id: str
    type: str
    status: str
    segment_ids: list[str]
    elbow_segment_id: str | None
    angle_deg: float | None
    gap_m: float | None
    evidence: str
    detail: str


class Cancelled(RuntimeError):
    pass

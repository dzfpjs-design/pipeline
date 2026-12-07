"""半自动点选追踪界面。视图用 numpy 投影和 QImage，不依赖 OpenGL。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .export import write_outputs
from .io_las import read_header
from .models import SourceInfo
from .posl import Trajectory, discover_posl, load_posl, occupied_intervals, track_for_cloud
from .trace import load_las_with_time, trace_box, trace_seed


def project_points(xyz, center, yaw, pitch, zoom, width, height, pan):
    """屏幕坐标和远离观察者的深度。深度不是屏幕纵坐标。"""
    p = np.asarray(xyz, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    x = p[:, 0] * cy - p[:, 1] * sy
    y = p[:, 0] * sy + p[:, 1] * cy
    z = p[:, 2]
    screen_up = y * cp - z * sp
    depth = y * sp + z * cp
    px = width * 0.5 + x * zoom + pan[0]
    py = height * 0.5 - screen_up * zoom + pan[1]
    return px, py, depth


def splat_nearest(px, py, depth, color, height: int, width: int) -> np.ndarray:
    """同一像素只留更靠近观察者的颜色。depth 越大越近。"""
    arr = np.full((height, width, 3), 248, dtype=np.uint8)
    ui = np.rint(np.asarray(px)).astype(np.int32)
    vi = np.rint(np.asarray(py)).astype(np.int32)
    depth = np.asarray(depth, dtype=np.float64)
    color = np.asarray(color, dtype=np.uint8)
    ok = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height) & np.isfinite(depth)
    if not np.any(ok):
        return arr
    ui, vi, depth, color = ui[ok], vi[ok], depth[ok], color[ok]
    order = np.argsort(depth, kind="stable")
    ui, vi, color = ui[order], vi[order], color[order]
    flat = vi * width + ui
    _uniq, first = np.unique(flat[::-1], return_index=True)
    pick = len(flat) - 1 - first
    arr[vi[pick], ui[pick]] = color[pick]
    return arr


def _resample_polyline(line: np.ndarray, count: int) -> np.ndarray:
    if len(line) < 2 or count <= len(line):
        return np.asarray(line, dtype=np.float64)
    t = np.linspace(0.0, len(line) - 1, int(count))
    i = np.clip(np.floor(t).astype(int), 0, len(line) - 2)
    frac = (t - i)[:, None]
    return line[i] * (1.0 - frac) + line[i + 1] * frac


class CloudView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(640, 480)
        self.xyz = np.zeros((0, 3), dtype=np.float32)
        self.rgb = np.zeros((0, 3), dtype=np.uint8)
        self.trajectory = np.zeros((0, 3), dtype=np.float32)
        self.segments = []
        self.yaw = 0.6
        self.pitch = 0.7
        self.zoom = 40.0
        self.pan = np.zeros(2)
        self.center = np.zeros(3)
        self.z_center = 0.0
        self.z_half = 1e9
        self.show_trajectory = True
        self.show_full_trajectory = False
        self.track_lines: list[np.ndarray] = []
        self.mode = "orbit"
        self._last = None
        self._box_start = None
        self._box_end = None
        self.picked: list[np.ndarray] = []
        self.on_pick = None
        self.on_box = None
        self._disp_xyz = np.zeros((0, 3))
        self._disp_px = np.zeros(0)
        self._disp_py = np.zeros(0)

    def set_cloud(self, xyz: np.ndarray, rgb: np.ndarray | None, trajectory: np.ndarray | None) -> None:
        if len(xyz) > 90000:
            step = int(np.ceil(len(xyz) / 90000))
            xyz = xyz[::step]
            rgb = None if rgb is None else rgb[::step]
        self.xyz = np.asarray(xyz, dtype=np.float64)
        if rgb is None or len(rgb) != len(self.xyz):
            z = self.xyz[:, 2] if len(self.xyz) else np.zeros(0)
            span = max(float(z.max() - z.min()), 1e-3) if len(z) else 1.0
            tone = ((z - (float(z.min()) if len(z) else 0)) / span * 255).astype(np.uint8)
            self.rgb = np.column_stack((tone, 180 - tone // 3, 80 + tone // 4))
        else:
            self.rgb = np.asarray(rgb, dtype=np.uint8)
        self.trajectory = np.zeros((0, 3)) if trajectory is None else np.asarray(trajectory, dtype=np.float64)
        if len(self.xyz):
            self.center = np.asarray(self.xyz, dtype=np.float64).mean(axis=0)
            self.z_center = float(np.median(self.xyz[:, 2]))
            self.z_half = float(self.xyz[:, 2].max() - self.xyz[:, 2].min()) * 0.5 + 0.1
            extent = float(np.linalg.norm(self.xyz.max(0) - self.xyz.min(0)))
            self.zoom = max(8.0, min(self.width(), self.height()) / max(extent, 0.5) * 0.8)
        self.update()

    def _project(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return project_points(
            xyz, self.center, self.yaw, self.pitch, self.zoom, self.width(), self.height(), self.pan
        )

    def _frame_array(self) -> np.ndarray:
        height = max(self.height(), 2)
        width = max(self.width(), 2)
        xs = []
        ys = []
        zs = []
        cols = []
        shown_xyz = []
        if len(self.xyz):
            keep = np.abs(self.xyz[:, 2] - self.z_center) <= self.z_half
            shown = self.xyz[keep]
            shown_cols = self.rgb[keep]
            if len(shown):
                px, py, depth = self._project(shown)
                xs.append(px)
                ys.append(py)
                zs.append(depth)
                cols.append(shown_cols)
                shown_xyz.append(shown)
        if self.show_trajectory:
            for line in self.track_lines:
                if len(line) < 2:
                    continue
                count = max(len(line), int(np.ceil(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() * self.zoom / 3)))
                count = int(min(max(count, len(line)), 20000))
                samples = _resample_polyline(line, count)
                px, py, depth = self._project(samples)
                xs.append(px)
                ys.append(py)
                zs.append(depth)
                cols.append(np.tile(np.array([[30, 90, 200]], dtype=np.uint8), (len(samples), 1)))
        if not xs:
            self._disp_xyz = np.zeros((0, 3))
            self._disp_px = np.zeros(0)
            self._disp_py = np.zeros(0)
            return np.full((height, width, 3), 248, dtype=np.uint8)
        px = np.concatenate(xs)
        py = np.concatenate(ys)
        depth = np.concatenate(zs)
        color = np.concatenate(cols)
        arr = splat_nearest(px, py, depth, color, height, width)
        if shown_xyz:
            # 点选仍用切片后的点云，不把轨迹点当成种子
            cpx, cpy, _cdepth = self._project(shown_xyz[0])
            self._disp_xyz = shown_xyz[0]
            self._disp_px = cpx
            self._disp_py = cpy
        else:
            self._disp_xyz = np.zeros((0, 3))
            self._disp_px = np.zeros(0)
            self._disp_py = np.zeros(0)
        return arr

    def paintEvent(self, _event) -> None:
        arr = self._frame_array()
        image = QImage(arr.data, arr.shape[1], arr.shape[0], arr.shape[1] * 3, QImage.Format.Format_RGB888).copy()
        painter = QPainter(self)
        painter.drawImage(0, 0, image)
        painter.setPen(Qt.GlobalColor.darkGreen)
        for seg in self.segments:
            a = seg.axis_point
            b = seg.point_at(seg.length_m)
            sx, sy, _sd = self._project(np.vstack((a, b)))
            painter.drawLine(int(sx[0]), int(sy[0]), int(sx[1]), int(sy[1]))
        painter.setPen(Qt.GlobalColor.red)
        if self.picked:
            sx, sy, _sd = self._project(np.vstack(self.picked))
            for x, y in zip(sx, sy):
                painter.drawEllipse(int(x) - 5, int(y) - 5, 10, 10)
        if self._box_start and self._box_end:
            painter.drawRect(*self._rect())
        painter.end()

    def _rect(self):
        x0, y0 = self._box_start
        x1, y1 = self._box_end
        return int(min(x0, x1)), int(min(y0, y1)), int(abs(x1 - x0)), int(abs(y1 - y0))

    def wheelEvent(self, event: QWheelEvent) -> None:
        self.zoom *= 1.1 if event.angleDelta().y() > 0 else 0.9
        self.zoom = float(np.clip(self.zoom, 1.0, 400.0))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last = (event.position().x(), event.position().y())
        if self.mode == "box" and event.button() == Qt.MouseButton.LeftButton:
            self._box_start = self._last
            self._box_end = self._last
        elif self.mode == "pick" and event.button() == Qt.MouseButton.LeftButton:
            self._pick(event.position().x(), event.position().y())
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last is None:
            return
        x, y = event.position().x(), event.position().y()
        dx, dy = x - self._last[0], y - self._last[1]
        if self.mode == "box" and self._box_start:
            self._box_end = (x, y)
        elif event.buttons() & Qt.MouseButton.RightButton:
            self.yaw += dx * 0.01
            self.pitch = float(np.clip(self.pitch + dy * 0.01, -1.2, 1.2))
        elif event.buttons() & Qt.MouseButton.MiddleButton or (
            self.mode == "orbit" and event.buttons() & Qt.MouseButton.LeftButton
        ):
            self.pan += np.array([dx, dy])
        self._last = (x, y)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.mode == "box" and self._box_start and self._box_end and self.on_box:
            self.on_box(self._rect(), self._disp_xyz, self._disp_px, self._disp_py)
        self._last = None

    def _pick(self, x: float, y: float) -> None:
        if len(self._disp_px) == 0:
            return
        d2 = (self._disp_px - x) ** 2 + (self._disp_py - y) ** 2
        index = int(np.argmin(d2))
        if d2[index] > 16 ** 2:
            return
        point = np.array(self._disp_xyz[index], dtype=np.float64)
        if len(self.picked) >= 2:
            self.picked = []
        self.picked.append(point)
        if self.on_pick:
            self.on_pick(list(self.picked))
        self.update()

    def raster_image(self) -> QImage:
        """和窗口相同的点光栅。线段用 numpy 画，避免无头环境里 QWidget.render 崩溃。"""
        arr = self._frame_array()
        for seg in self.segments:
            sx, sy, _sd = self._project(np.vstack((seg.axis_point, seg.point_at(seg.length_m))))
            steps = 40
            xs = np.linspace(sx[0], sx[1], steps)
            ys = np.linspace(sy[0], sy[1], steps)
            ui = np.rint(xs).astype(np.int32)
            vi = np.rint(ys).astype(np.int32)
            for du in range(-1, 2):
                for dv in range(-1, 2):
                    xx = ui + du
                    yy = vi + dv
                    ok = (xx >= 0) & (xx < arr.shape[1]) & (yy >= 0) & (yy < arr.shape[0])
                    arr[yy[ok], xx[ok]] = (20, 120, 40)
        return QImage(arr.data, arr.shape[1], arr.shape[0], arr.shape[1] * 3, QImage.Format.Format_RGB888).copy()

    def set_top(self) -> None:
        self.yaw, self.pitch = 0.0, 1.2
        self.update()

    def set_front(self) -> None:
        self.yaw, self.pitch = 0.0, 0.0
        self.update()

    def set_side(self) -> None:
        self.yaw, self.pitch = 1.57, 0.0
        self.update()


class GuidedPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.full_xyz = np.zeros((0, 3))
        self.full_rgb = None
        self.times = None
        self.trajectory: Trajectory | None = None
        self.las_path = ""
        self.posl_path = ""
        self.segments = []
        self.source_name = ""
        self.output_dir = ""
        self._build()

    def _build(self) -> None:
        layout = QHBoxLayout(self)
        split = QSplitter()
        layout.addWidget(split)
        left = QWidget()
        form = QVBoxLayout(left)
        self.view = CloudView()
        self.view.on_pick = self._picked
        self.view.on_box = self._boxed
        form.addWidget(self.view, 1)
        row = QHBoxLayout()
        for text, slot in (
            ("旋转", lambda: self._mode("orbit")),
            ("点选", lambda: self._mode("pick")),
            ("框选", lambda: self._mode("box")),
            ("顶视", self.view.set_top),
            ("前视", self.view.set_front),
            ("侧视", self.view.set_side),
        ):
            button = QPushButton(text)
            button.clicked.connect(slot)
            row.addWidget(button)
        form.addLayout(row)
        zrow = QHBoxLayout()
        zrow.addWidget(QLabel("高程切片"))
        self.z_slider = QSlider(Qt.Orientation.Horizontal)
        self.z_slider.setRange(0, 1000)
        self.z_slider.setValue(500)
        self.z_slider.valueChanged.connect(self._z_changed)
        zrow.addWidget(self.z_slider)
        form.addLayout(zrow)
        self.track_check = QCheckBox("显示当前采集轨迹")
        self.track_check.setChecked(True)
        self.track_check.toggled.connect(self._toggle_track)
        form.addWidget(self.track_check)
        self.full_track_check = QCheckBox("全轨迹总览（含其他时段和楼层，空隙断开）")
        self.full_track_check.setChecked(False)
        self.full_track_check.toggled.connect(self._toggle_full_track)
        form.addWidget(self.full_track_check)
        self.diag = QLabel("尚未加载。")
        self.diag.setWordWrap(True)
        form.addWidget(self.diag)
        split.addWidget(left)
        side = QWidget()
        side_layout = QVBoxLayout(side)
        side.setMinimumWidth(280)
        files = QGroupBox("数据")
        files_layout = QVBoxLayout(files)
        for text, slot in (("打开 LAS", self._open_las), ("打开 PosL", self._open_posl), ("选择输出目录", self._output)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            files_layout.addWidget(button)
        self.status = QLabel("先打开带 gps_time 的 LAS。没有轨迹时仍可追踪，但不做朝向过滤。")
        self.status.setWordWrap(True)
        files_layout.addWidget(self.status)
        side_layout.addWidget(files)
        actions = QGroupBox("追踪")
        actions_layout = QVBoxLayout(actions)
        trace_btn = QPushButton("按已选点追踪")
        trace_btn.clicked.connect(self._trace_picks)
        clear_btn = QPushButton("撤销上一段")
        clear_btn.clicked.connect(self._undo)
        export_btn = QPushButton("导出当前管段")
        export_btn.clicked.connect(self._export)
        actions_layout.addWidget(trace_btn)
        actions_layout.addWidget(clear_btn)
        actions_layout.addWidget(export_btn)
        side_layout.addWidget(actions)
        self.list = QListWidget()
        side_layout.addWidget(self.list, 1)
        split.addWidget(side)
        split.setStretchFactor(0, 1)

    def _mode(self, mode: str) -> None:
        self.view.mode = mode
        self.view._box_start = None

    def _toggle_track(self, checked: bool) -> None:
        self.view.show_trajectory = checked
        self.view.update()

    def _z_changed(self, value: int) -> None:
        if not len(self.view.xyz):
            return
        z0 = float(self.view.xyz[:, 2].min())
        z1 = float(self.view.xyz[:, 2].max())
        self.view.z_center = z0 + (z1 - z0) * value / 1000.0
        self.view.z_half = max(0.15, (z1 - z0) * 0.08)
        self._refresh_track()

    def _open_las(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 LAS", "", "LAS (*.las *.laz)")
        if not path:
            return
        self.load_las(path)

    def load_las(self, path: str) -> None:
        xyz, times, rgb = load_las_with_time(path)
        self.full_xyz = xyz
        self.full_rgb = rgb
        self.times = times
        self.las_path = path
        self.source_name = Path(path).name
        self.view.set_cloud(xyz, rgb, None)
        self._refresh_track()
        auto = discover_posl(path)
        note = f"已载入 {self.source_name}，{len(xyz)} 点。"
        if times is None:
            note += " 没有 gps_time，不能对齐轨迹。"
        if auto is not None:
            self.load_posl(str(auto))
            note += f" 已自动使用 {auto.name}。"
        elif self.trajectory is None:
            note += " 尚未指定 PosL。"
        self.status.setText(note)

    def _open_posl(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 PosL", "", "PosL (*.PosL *.posl)")
        if path:
            self.load_posl(path)

    def load_posl(self, path: str) -> None:
        self.trajectory = load_posl(path)
        self.posl_path = path
        self._refresh_track()

    def _toggle_full_track(self, checked: bool) -> None:
        self.view.show_full_trajectory = checked
        self._refresh_track()

    def _refresh_track(self) -> None:
        self.view.track_lines = []
        if self.trajectory is None:
            self._write_diag("未加载轨迹。")
            self.view.update()
            return
        if self.times is None or not len(self.full_xyz):
            self._write_diag("点云没有 gps_time，不能按采集时段对齐。没有平移坐标。")
            self.view.update()
            return
        lines = track_for_cloud(
            self.trajectory,
            self.full_xyz,
            self.times,
            self.view.z_center,
            self.view.z_half,
            full=self.view.show_full_trajectory,
        )
        matched = sum(len(line) for line in lines)
        z = self.full_xyz[:, 2]
        in_slice = np.abs(z - self.view.z_center) <= self.view.z_half
        intervals = occupied_intervals(self.times[in_slice], gap_s=1.0)
        if self.view.show_full_trajectory:
            extra = f"全轨迹总览 {len(lines)} 段、{matched} 点。空隙已断开，坐标未平移。"
        elif matched == 0:
            extra = "当前切片的采集时段里没有轨迹点。没有平移坐标。"
        else:
            extra = (
                f"当前采集轨迹 {len(lines)} 段、{matched} 点，采集时段 {len(intervals)} 段。"
                "仪器可以离开回波数米，这不是把轨迹贴到管壁。"
            )
        self.view.track_lines = lines
        self._write_diag(extra)
        self.view.update()

    def _write_diag(self, extra: str) -> None:
        las_line = "LAS 未加载"
        if len(self.full_xyz):
            lo = self.full_xyz.min(0)
            hi = self.full_xyz.max(0)
            las_line = (
                f"LAS {getattr(self, 'las_path', self.source_name)}  {len(self.full_xyz)} 点  "
                f"X {lo[0]:.2f}–{hi[0]:.2f}  Y {lo[1]:.2f}–{hi[1]:.2f}  Z {lo[2]:.2f}–{hi[2]:.2f}"
            )
            if self.times is not None:
                las_line += f"  时间 {float(np.nanmin(self.times)):.3f}–{float(np.nanmax(self.times)):.3f}"
        posl_line = "PosL 未加载"
        if self.trajectory is not None:
            lo = self.trajectory.position_m.min(0)
            hi = self.trajectory.position_m.max(0)
            posl_line = (
                f"PosL {getattr(self, 'posl_path', self.trajectory.path)}  {len(self.trajectory)} 条  "
                f"E {lo[0]:.2f}–{hi[0]:.2f}  N {lo[1]:.2f}–{hi[1]:.2f}  H {lo[2]:.2f}–{hi[2]:.2f}  "
                f"时间 {float(self.trajectory.time_s[0]):.3f}–{float(self.trajectory.time_s[-1]):.3f}"
            )
        slice_line = (
            f"切片 Z {self.view.z_center - self.view.z_half:.2f}–{self.view.z_center + self.view.z_half:.2f} m  "
            f"{'全轨迹总览' if self.view.show_full_trajectory else '当前采集轨迹'}"
        )
        self.diag.setText("\n".join((las_line, posl_line, slice_line, extra)))

    def _output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.output_dir = path

    def _trace_picks(self) -> None:
        points = self.view.picked
        if not points:
            self.status.setText("先在点选模式下点一下管壁。两点可锁定方向。")
            return
        if len(points) == 1:
            self._run_seed(points[0], None)
        else:
            self._run_seed(points[0], points[1] - points[0])

    def _picked(self, points: list[np.ndarray]) -> None:
        if len(points) == 1:
            self._run_seed(points[0], None)
        elif len(points) >= 2:
            direction = points[1] - points[0]
            self._run_seed(points[0], direction)

    def _run_seed(self, seed: np.ndarray, direction: np.ndarray | None) -> None:
        if not len(self.full_xyz):
            return
        # 只取种子附近，避免每次在全云上建树
        radius = 6.0
        near = np.linalg.norm(self.full_xyz - seed, axis=1) < radius
        if int(near.sum()) < 30:
            self.status.setText("种子周围 6 米内点太少。")
            return
        result = trace_seed(
            self.full_xyz[near],
            seed,
            direction,
            None if self.times is None else self.times[near],
            self.trajectory,
        )
        self._accept(result)

    def _boxed(self, rect, xyz, px, py) -> None:
        if xyz is None or len(xyz) == 0 or rect[2] < 8:
            return
        x, y, w, h = rect
        inside = (px >= x) & (px <= x + w) & (py >= y) & (py <= y + h)
        if int(inside.sum()) < 20:
            self.status.setText("框里显示点太少。")
            return
        picked = xyz[inside]
        box = (
            float(picked[:, 0].min()),
            float(picked[:, 1].min()),
            float(self.view.z_center - self.view.z_half),
            float(picked[:, 0].max()),
            float(picked[:, 1].max()),
            float(self.view.z_center + self.view.z_half),
        )
        mask = (
            (self.full_xyz[:, 0] >= box[0]) & (self.full_xyz[:, 0] <= box[3])
            & (self.full_xyz[:, 1] >= box[1]) & (self.full_xyz[:, 1] <= box[4])
            & (self.full_xyz[:, 2] >= box[2]) & (self.full_xyz[:, 2] <= box[5])
        )
        result = trace_box(
            self.full_xyz[mask],
            box,
            None if self.times is None else self.times[mask],
            self.trajectory,
            max_pipes=6,
        )
        self._accept(result)

    def _accept(self, result) -> None:
        self.status.setText(result.message)
        if not result.ok:
            return
        for seg in result.segments:
            seg.logical_id = f"G{len(self.segments) + 1:04d}"
            seg.segment_id = f"{seg.logical_id}-S01"
            self.segments.append(seg)
            self.list.addItem(
                f"{seg.segment_id}  r={seg.shell_radius_m:.3f} m  L={seg.length_m:.2f} m"
            )
        self.view.segments = list(self.segments)
        self.view.picked = []
        self.view.update()

    def _undo(self) -> None:
        if not self.segments:
            return
        self.segments.pop()
        self.list.takeItem(self.list.count() - 1)
        self.view.segments = list(self.segments)
        self.view.update()

    def _export(self) -> None:
        if not self.segments:
            QMessageBox.information(self, "没有管段", "先点选或框选追踪。")
            return
        if not self.output_dir:
            self._output()
        if not self.output_dir:
            return
        origin = np.floor(self.full_xyz.min(axis=0)) if len(self.full_xyz) else np.zeros(3)
        local_segments = []
        for seg in self.segments:
            copied = seg.copy()
            copied.axis_point = seg.axis_point - origin
            local_segments.append(copied)
        header = read_header(Path(".")) if False else None
        source = SourceInfo(
            path=self.source_name,
            name=self.source_name or "guided",
            point_count=int(len(self.full_xyz)),
            version="1.2",
            point_format=3,
            scales=(0.0001, 0.0001, 0.0001),
            offsets=(0.0, 0.0, 0.0),
            mins=tuple(self.full_xyz.min(0)) if len(self.full_xyz) else (0, 0, 0),
            maxs=tuple(self.full_xyz.max(0)) if len(self.full_xyz) else (0, 0, 0),
            wkt="",
            vlrs=[],
        )
        report = {
            "schema": "pipeextract.guided.v1",
            "segment_count": len(local_segments),
            "disclaimer": "半径不是 DN，拟合残差不是测绘精度。轨迹不是管道中心线。",
            "posl": None if self.trajectory is None else self.trajectory.path,
        }
        write_outputs(Path(self.output_dir), local_segments, [], [], [source], origin, report)
        self.status.setText(f"已导出到 {self.output_dir}")

"""中文桌面界面。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .config import CLASS_ZH, STATUS_ZH, Params
from .io_las import discover_files
from .models import Cancelled
from .pipeline import run_job, sample_cloud
from .preview import render_view


class CloudView(QWidget):
    def __init__(self):
        super().__init__()
        self.xyz = np.zeros((0, 3), dtype=np.float32)
        self.rgb = np.zeros((0, 3), dtype=np.uint8)
        self.segments = []
        self.selected = None
        self.mode = "oblique"
        self.azimuth = 38.0
        self.elevation = 26.0
        self.distance = 1.0
        self.pan = [0.0, 0.0]
        self.hidden_ids: set[str] = set()
        self.show_points = True
        self.show_models = True
        self._drag = None
        self._pixmap = None
        self.setMinimumSize(640, 420)
        self.setMouseTracking(True)

    def set_scene(self, xyz, rgb, segments) -> None:
        self.xyz = np.asarray(xyz if xyz is not None else np.zeros((0, 3)), dtype=np.float32)
        self.rgb = np.asarray(rgb if rgb is not None else np.zeros((len(self.xyz), 3), dtype=np.uint8), dtype=np.uint8)
        self.segments = list(segments or [])
        self._pixmap = None
        self.update()

    def reset_camera(self) -> None:
        self.azimuth = 38.0
        self.elevation = 26.0
        self.distance = 1.0
        self.pan = [0.0, 0.0]
        self._pixmap = None
        self.update()

    def wheelEvent(self, event) -> None:
        step = 0.9 if event.angleDelta().y() > 0 else 1.1
        self.distance = float(np.clip(self.distance * step, 0.25, 8.0))
        self._pixmap = None
        self.update()

    def mousePressEvent(self, event) -> None:
        self._drag = (event.position().x(), event.position().y(), event.button())

    def mouseMoveEvent(self, event) -> None:
        if self._drag is None:
            return
        x0, y0, button = self._drag
        dx = event.position().x() - x0
        dy = event.position().y() - y0
        self._drag = (event.position().x(), event.position().y(), button)
        if button == Qt.MouseButton.LeftButton and self.mode == "oblique":
            self.azimuth -= dx * 0.35
            self.elevation = float(np.clip(self.elevation + dy * 0.25, -75, 75))
        else:
            self.pan[0] += dx
            self.pan[1] += dy
        self._pixmap = None
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None

    def paintEvent(self, _event) -> None:
        if self._pixmap is None or self._pixmap.size() != self.size():
            shown = [s for s in self.segments if s.segment_id not in self.hidden_ids]
            image = render_view(
                self.xyz,
                self.rgb,
                shown,
                width=max(self.width(), 2),
                height=max(self.height(), 2),
                mode=self.mode,
                azimuth_deg=self.azimuth,
                elevation_deg=self.elevation,
                distance_scale=self.distance,
                pan=(self.pan[0], self.pan[1]),
                selected_id=self.selected,
                show_points=self.show_points,
                show_models=self.show_models,
            )
            data = image.tobytes("raw", "RGB")
            qimg = QImage(data, image.width, image.height, image.width * 3, QImage.Format.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(qimg)
        from PySide6.QtGui import QPainter

        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._pixmap)
        painter.end()


class _Worker(QThread):
    progressed = Signal(float, str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, kind: str, kwargs: dict):
        super().__init__()
        self.kind = kind
        self.kwargs = kwargs
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            def progress(frac, text):
                self.progressed.emit(float(frac), str(text))

            def cancelled():
                return self._cancel

            if self.kind == "extract":
                result = run_job(**self.kwargs, progress=progress, cancel=cancelled)
            else:
                result = sample_cloud(**self.kwargs, progress=progress, cancel=cancelled)
            self.succeeded.emit(result)
        except Cancelled:
            self.failed.emit("已取消")
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("管道提取 — 自动提取")
        self.resize(1440, 900)
        self.files: list[Path] = []
        self.result = None
        self.worker: _Worker | None = None
        self._build()

    def _build(self) -> None:
        root = QSplitter()
        root.setChildrenCollapsible(False)
        self.setCentralWidget(root)

        left_inner = QWidget()
        left_layout = QVBoxLayout(left_inner)
        left_inner.setMinimumWidth(300)

        files_box = QGroupBox("源数据")
        files_layout = QVBoxLayout(files_box)
        self.file_list = QListWidget()
        files_layout.addWidget(self.file_list)
        row = QHBoxLayout()
        add_files = QPushButton("添加文件")
        add_dir = QPushButton("添加文件夹（可多次，多测站）")
        remove = QPushButton("移除")
        add_files.clicked.connect(self._add_files)
        add_dir.clicked.connect(self._add_dir)
        remove.clicked.connect(self._remove_files)
        row.addWidget(add_files)
        row.addWidget(add_dir)
        row.addWidget(remove)
        files_layout.addLayout(row)
        hint = QLabel(
            "默认流程：添加一个或多个测站文件夹，先自动提取，再在待人工列表里复查不确定管段。"
            "每个文件按自身 scale/offset 解码，再加该测站 VLR 或 _coordinate_transform 原点，进入同一世界坐标。"
            "不同测站不要用未还原的局部坐标直接合并。不套用 117° 或 1985 高程。源文件只读。"
        )
        hint.setWordWrap(True)
        files_layout.addWidget(hint)
        left_layout.addWidget(files_box)

        out_box = QGroupBox("输出目录")
        out_form = QFormLayout(out_box)
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("必须是与源文件分开的空目录或新目录")
        browse = QPushButton("浏览")
        browse.clicked.connect(self._browse_output)
        out_row = QHBoxLayout()
        out_row.addWidget(self.output_edit)
        out_row.addWidget(browse)
        wrap = QWidget()
        wrap.setLayout(out_row)
        out_form.addRow("目录", wrap)
        left_layout.addWidget(out_box)

        crop_box = QGroupBox("空间裁区（世界坐标，米）")
        crop_form = QFormLayout(crop_box)
        self.crop_enabled = QCheckBox("启用裁区")
        crop_form.addRow(self.crop_enabled)
        self.crop_spins = []
        for label in ("X 最小", "Y 最小", "Z 最小", "X 最大", "Y 最大", "Z 最大"):
            spin = QDoubleSpinBox()
            spin.setRange(-1e8, 1e8)
            spin.setDecimals(3)
            spin.setValue(0.0)
            self.crop_spins.append(spin)
            crop_form.addRow(label, spin)
        fill = QPushButton("用世界坐标范围填入")
        fill.clicked.connect(self._fill_crop)
        crop_form.addRow(fill)
        left_layout.addWidget(crop_box)

        param_box = QGroupBox("参数")
        param_form = QFormLayout(param_box)
        self.tile_spin = self._spin(1.0, 50.0, 5.0, 1)
        self.voxel_spin = self._spin(0.005, 0.05, 0.015, 3)
        self.tol_spin = self._spin(0.004, 0.05, 0.012, 3)
        self.rmin_spin = self._spin(0.01, 0.5, 0.018, 3)
        self.rmax_spin = self._spin(0.2, 5.0, 2.3, 2)
        self.large_spin = self._spin(0.3, 3.0, 0.75, 2)
        self.cover_spin = self._spin(0.2, 0.9, 0.40, 2)
        self.length_spin = self._spin(0.1, 5.0, 0.40, 2)
        for label, widget in (
            ("分块边长 m", self.tile_spin),
            ("检测体素 m", self.voxel_spin),
            ("拟合容差 m", self.tol_spin),
            ("最小壳面半径 m", self.rmin_spin),
            ("最大壳面半径 m", self.rmax_spin),
            ("大圆柱阈值 m", self.large_spin),
            ("接受角覆盖", self.cover_spin),
            ("最小长度 m", self.length_spin),
        ):
            param_form.addRow(label, widget)
        note = QLabel("壳面半径不是公称直径 DN。拟合残差不是绝对测量精度。不确定结果进入待人工复查队列，可用「人工辅助追踪」补提。不补造遮挡段。")
        note.setWordWrap(True)
        param_form.addRow(note)
        left_layout.addWidget(param_box)

        actions = QHBoxLayout()
        self.preview_btn = QPushButton("预览点云")
        self.start_btn = QPushButton("开始自动提取")
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setEnabled(False)
        self.preview_btn.clicked.connect(self._preview)
        self.start_btn.clicked.connect(self._start)
        self.cancel_btn.clicked.connect(self._cancel)
        actions.addWidget(self.preview_btn)
        actions.addWidget(self.start_btn)
        actions.addWidget(self.cancel_btn)
        left_layout.addLayout(actions)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        left_layout.addWidget(self.progress)
        self.status = QLabel("等待选择点云")
        self.status.setWordWrap(True)
        left_layout.addWidget(self.status)
        left_layout.addStretch(1)
        left = QScrollArea()
        left.setWidgetResizable(True)
        left.setWidget(left_inner)
        left.setMinimumWidth(320)

        center = QWidget()
        center_layout = QVBoxLayout(center)
        self.view = CloudView()
        center_layout.addWidget(self.view, 1)
        view_row = QHBoxLayout()
        top_btn = QPushButton("俯视")
        persp_btn = QPushButton("透视")
        reset_btn = QPushButton("重置视角")
        self.points_check = QCheckBox("点云")
        self.models_check = QCheckBox("模型")
        self.points_check.setChecked(True)
        self.models_check.setChecked(True)
        top_btn.clicked.connect(lambda: self._set_mode("top"))
        persp_btn.clicked.connect(lambda: self._set_mode("oblique"))
        reset_btn.clicked.connect(self.view.reset_camera)
        self.points_check.toggled.connect(self._toggle_layers)
        self.models_check.toggled.connect(self._toggle_layers)
        for widget in (top_btn, persp_btn, reset_btn, self.points_check, self.models_check):
            view_row.addWidget(widget)
        view_row.addStretch(1)
        center_layout.addLayout(view_row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        center_layout.addWidget(self.log)

        right = QWidget()
        right.setMinimumWidth(340)
        right_layout = QVBoxLayout(right)
        self.summary = QLabel("尚未自动提取。完成后会区分已接受与待人工。对象数不是现场工艺管根数。")
        self.summary.setWordWrap(True)
        right_layout.addWidget(self.summary)
        self.filter = QComboBox()
        self.filter.addItems(["全部对象", "已接受直管", "待人工", "已确认管道", "已拒绝非管", "大壳体", "梁或柱"])
        self.filter.currentIndexChanged.connect(self._apply_filter)
        right_layout.addWidget(self.filter)
        tool_row = QHBoxLayout()
        self.hide_btn = QPushButton("隐藏所选")
        self.show_all_btn = QPushButton("显示全部")
        self.export_btn = QPushButton("导出所选")
        self.confirm_btn = QPushButton("确认为管道")
        self.reject_btn = QPushButton("不是管道")
        self.hide_btn.clicked.connect(self._hide_selected)
        self.show_all_btn.clicked.connect(self._show_all)
        self.export_btn.clicked.connect(self._export_selected)
        self.confirm_btn.clicked.connect(lambda: self._set_identity("confirmed_pipe"))
        self.reject_btn.clicked.connect(lambda: self._set_identity("rejected_not_pipe"))
        tool_row.addWidget(self.hide_btn)
        tool_row.addWidget(self.show_all_btn)
        tool_row.addWidget(self.export_btn)
        tool_row.addWidget(self.confirm_btn)
        tool_row.addWidget(self.reject_btn)
        right_layout.addLayout(tool_row)
        right_layout.addWidget(QLabel("逐段列表"))
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["编号", "类别", "状态", "半径 m", "长度 m", "残差", "角覆盖"])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_select)
        right_layout.addWidget(self.table, 1)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setPlaceholderText("选择一段后在这里看轴线、来源和限制说明。")
        right_layout.addWidget(self.detail, 1)

        root.addWidget(left)
        root.addWidget(center)
        root.addWidget(right)
        root.setStretchFactor(0, 0)
        root.setStretchFactor(1, 1)
        root.setStretchFactor(2, 0)

    def _spin(self, lo, hi, value, decimals) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(decimals)
        spin.setValue(value)
        spin.setSingleStep(10 ** (-decimals))
        return spin

    def _params(self) -> Params:
        params = Params()
        params.tile_m = self.tile_spin.value()
        params.voxel_m = self.voxel_spin.value()
        params.residual_abs_m = self.tol_spin.value()
        params.r_min_m = self.rmin_spin.value()
        params.r_max_m = self.rmax_spin.value()
        params.large_r_m = self.large_spin.value()
        params.accept_coverage = self.cover_spin.value()
        params.min_length_m = self.length_spin.value()
        return params

    def _crop(self):
        if not self.crop_enabled.isChecked():
            return None
        vals = [spin.value() for spin in self.crop_spins]
        if vals[3] <= vals[0] or vals[4] <= vals[1] or vals[5] <= vals[2]:
            raise RuntimeError("裁区最大值必须大于最小值")
        return tuple(vals)

    def _add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "选择 LAS/LAZ", "", "点云 (*.las *.laz)")
        self._remember(paths)

    def _add_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择包含 LAS/LAZ 的文件夹")
        if not path:
            return
        try:
            found = discover_files([path])
        except Exception as exc:
            QMessageBox.warning(self, "没有点云", str(exc))
            return
        self._remember([str(p) for p in found])

    def _remember(self, paths: list[str]) -> None:
        existing = {p.resolve() for p in self.files}
        for raw in paths:
            path = Path(raw).resolve()
            if path not in existing and path.suffix.lower() in {".las", ".laz"}:
                self.files.append(path)
                existing.add(path)
                self.file_list.addItem(path.name)
                self.file_list.item(self.file_list.count() - 1).setToolTip(str(path))
        self.status.setText(f"已选 {len(self.files)} 个文件")

    def _remove_files(self) -> None:
        rows = sorted({self.file_list.row(item) for item in self.file_list.selectedItems()}, reverse=True)
        if not rows and self.file_list.currentRow() >= 0:
            rows = [self.file_list.currentRow()]
        for row in rows:
            self.file_list.takeItem(row)
            del self.files[row]

    def _browse_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择独立输出目录")
        if path:
            self.output_edit.setText(path)

    def _fill_crop(self) -> None:
        if not self.files:
            QMessageBox.information(self, "还没有文件", "先添加 LAS/LAZ。")
            return
        from .io_las import read_header

        infos = [read_header(path) for path in self.files]
        mins = [min((info.world_mins or info.mins)[i] for info in infos) for i in range(3)]
        maxs = [max((info.world_maxs or info.maxs)[i] for info in infos) for i in range(3)]
        # world_mins 默认 (0,0,0) 时回退到 mins+原点
        def world_min(info, i):
            if info.world_mins != (0.0, 0.0, 0.0):
                return info.world_mins[i]
            return info.mins[i] + info.station_origin[i]

        def world_max(info, i):
            if info.world_maxs != (0.0, 0.0, 0.0):
                return info.world_maxs[i]
            return info.maxs[i] + info.station_origin[i]

        mins = [min(world_min(info, i) for info in infos) for i in range(3)]
        maxs = [max(world_max(info, i) for info in infos) for i in range(3)]
        for spin, value in zip(self.crop_spins, mins + maxs):
            spin.setValue(value)
        self.crop_enabled.setChecked(True)
        self._log("已按还原后的世界坐标范围填入裁区。不同测站的局部坐标没有直接合并。")
        for info in infos[:12]:
            o = info.station_origin
            self._log(
                f"{info.name} 测站原点 ({o[0]:.3f}, {o[1]:.3f}, {o[2]:.3f}) 来源 {info.origin_source}，"
                f"点数 {info.point_count}"
            )
        if len(infos) > 12:
            self._log(f"另有 {len(infos) - 12} 个文件未在日志中逐条列出。")

    def _set_mode(self, mode: str) -> None:
        self.view.mode = mode
        self.view._pixmap = None
        self.view.update()

    def _toggle_layers(self) -> None:
        self.view.show_points = self.points_check.isChecked()
        self.view.show_models = self.models_check.isChecked()
        self.view._pixmap = None
        self.view.update()

    def _preview(self) -> None:
        if not self.files:
            QMessageBox.information(self, "还没有文件", "先添加 LAS/LAZ。")
            return
        try:
            crop = self._crop()
        except Exception as exc:
            QMessageBox.warning(self, "裁区无效", str(exc))
            return
        if not self._confirm_full_cloud(crop):
            return
        self._run("preview", {"inputs": [str(p) for p in self.files], "crop": crop, "cap": 140_000})

    def _start(self) -> None:
        if not self.files:
            QMessageBox.information(self, "还没有文件", "先添加 LAS/LAZ。")
            return
        if not self.output_edit.text().strip():
            QMessageBox.warning(self, "需要输出目录", "请选择一个与源文件分开的目录。程序不会往源目录里写。")
            return
        try:
            crop = self._crop()
        except Exception as exc:
            QMessageBox.warning(self, "裁区无效", str(exc))
            return
        if not self._confirm_full_cloud(crop):
            return
        self._run(
            "extract",
            {
                "inputs": [str(p) for p in self.files],
                "output": self.output_edit.text().strip(),
                "params": self._params(),
                "crop": crop,
            },
        )

    def _confirm_full_cloud(self, crop) -> bool:
        from .fullcloud import full_cloud_warning
        from .io_las import read_header

        total = sum(read_header(path).point_count for path in self.files)
        warning = full_cloud_warning(total, cropped=crop is not None, allow=False)
        if warning is None:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("全场尚未验收")
        box.setText(warning)
        accept = box.addButton("继续全场", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is accept

    def _run(self, kind: str, kwargs: dict) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.progress.setValue(0)
        self.start_btn.setEnabled(False)
        self.preview_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.worker = _Worker(kind, kwargs)
        self.worker.progressed.connect(self._on_progress)
        self.worker.succeeded.connect(self._on_success)
        self.worker.failed.connect(self._on_fail)
        self.worker.start()

    def _cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.status.setText("正在取消…")

    def _on_progress(self, frac: float, text: str) -> None:
        self.progress.setValue(int(max(0.0, min(1.0, frac)) * 1000))
        self.status.setText(text)
        self._log(text)

    def _on_success(self, result) -> None:
        self._idle()
        if isinstance(result, tuple):
            xyz, rgb, origin, sources = result
            self.view.set_scene(xyz, rgb, [])
            self._log(
                f"预览局部原点（米） {origin[0]:.3f}, {origin[1]:.3f}, {origin[2]:.3f}。"
                "显示坐标 = 世界坐标 - 该原点。这只是抽稀显示。"
            )
            for src in sources:
                so = src.station_origin
                self._log(
                    f"{src.name} 测站原点=({so[0]:.3f},{so[1]:.3f},{so[2]:.3f}) 来源 {src.origin_source} "
                    f"header offset=({src.offsets[0]:.3f},{src.offsets[1]:.3f},{src.offsets[2]:.3f}) "
                    f"scale={src.scales[0]} {src.classification_note} {src.rgb_note}"
                )
            return
        self.result = result
        self.view.hidden_ids.clear()
        self.view.set_scene(result.preview_xyz, result.preview_rgb, result.segments)
        review_n = sum(1 for seg in result.segments if seg.status == "review")
        if review_n:
            self.filter.setCurrentText("待人工")
        self._fill_table(result)
        counts = result.report.get("counts", {})
        self._fill_summary(result)
        self._log(
            f"写出到 {result.output_dir} 。峰值内存 {result.report.get('peak_rss_mb')} MB，"
            f"用时 {result.report.get('seconds')} 秒。{_format_counts(counts)}。"
            "对象数不是现场工艺管根数。"
        )
        self.status.setText("提取完成。对象数不是已确认工艺管根数。残差不是绝对精度。")

    def _on_fail(self, text: str) -> None:
        self._idle()
        self.status.setText(text)
        self._log(text)
        if text != "已取消":
            QMessageBox.warning(self, "没有完成", text)

    def _idle(self) -> None:
        self.start_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)

    def _fill_table(self, result) -> None:
        self.table.setRowCount(len(result.segments))
        for row, seg in enumerate(result.segments):
            radius = "" if seg.class_name == "beam_or_column" else f"{seg.shell_radius_m:.3f}"
            values = [
                seg.segment_id,
                CLASS_ZH.get(seg.class_name, seg.class_name),
                STATUS_ZH.get(seg.status, seg.status),
                radius,
                f"{seg.length_m:.2f}",
                f"{seg.rms_m:.3f}",
                f"{seg.angular_coverage:.2f}",
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, seg.segment_id)
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        self._apply_filter()

    def _fill_summary(self, result) -> None:
        segs = result.segments
        acc = sum(1 for s in segs if s.class_name == "pipe" and s.status == "accepted")
        rev = sum(1 for s in segs if s.status == "review")
        rev_pipe = sum(1 for s in segs if s.class_name == "pipe" and s.status == "review")
        shells = sum(1 for s in segs if s.class_name == "large_vertical_cylinder" and s.status == "accepted")
        review_path = ""
        if getattr(result, "output_dir", None):
            review_path = f" 待人工清单：{result.output_dir}/review_queue.json"
        self.summary.setText(
            f"自动提取完成：几何对象 {len(segs)} 个，不是现场工艺管根数。"
            f"已接受直管 {acc}，待人工 {rev}（其中直管 {rev_pipe}），已接受大壳体 {shells}。"
            "不确定段请在「待人工」列表复查，或转到「人工辅助追踪」补提。"
            "弯头和支管没有可靠拟合时只保留未解析记录，不生成连接网格。"
            f"{review_path}"
        )

    def _match_filter(self, seg) -> bool:
        mode = self.filter.currentText()
        if mode == "已接受直管":
            return seg.class_name == "pipe" and seg.status == "accepted"
        if mode == "待人工":
            return seg.status == "review"
        if mode == "已确认管道":
            return seg.identity == "confirmed_pipe"
        if mode == "已拒绝非管":
            return seg.identity == "rejected_not_pipe"
        if mode == "大壳体":
            return seg.class_name in ("large_vertical_cylinder", "large_cylinder", "shell_fragment")
        if mode == "梁或柱":
            return seg.class_name == "beam_or_column"
        return True

    def _apply_filter(self) -> None:
        if self.result is None:
            return
        for row, seg in enumerate(self.result.segments):
            show = self._match_filter(seg) and seg.segment_id not in self.view.hidden_ids
            self.table.setRowHidden(row, not show)
        self.view._pixmap = None
        self.view.update()

    def _current_segment(self):
        if self.result is None:
            return None
        row = self.table.currentRow()
        if row < 0 or row >= len(self.result.segments):
            return None
        return self.result.segments[row]

    def _hide_selected(self) -> None:
        seg = self._current_segment()
        if seg is None:
            return
        self.view.hidden_ids.add(seg.segment_id)
        self._apply_filter()
        self._log(f"已从预览和列表隐藏 {seg.segment_id}。点“显示全部”恢复。")

    def _show_all(self) -> None:
        self.view.hidden_ids.clear()
        self.filter.setCurrentIndex(0)
        self._apply_filter()

    def _export_selected(self) -> None:
        seg = self._current_segment()
        if seg is None or self.result is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "选择该对象的导出目录")
        if not folder:
            return
        folder = Path(folder)
        copied = []
        for suffix in (".obj", ".mtl", ".glb"):
            src = Path(self.result.output_dir) / "pipes" / f"{seg.segment_id}{suffix}"
            if src.exists():
                dest = folder / src.name
                dest.write_bytes(src.read_bytes())
                copied.append(dest.name)
        if not copied:
            QMessageBox.warning(self, "没有文件", f"输出目录里没有 {seg.segment_id} 的模型。")
            return
        self._log(f"已单独导出 {seg.segment_id}：{', '.join(copied)}。这不是整场真管清单。")

    def _set_identity(self, identity: str) -> None:
        seg = self._current_segment()
        if seg is None or self.result is None:
            return
        from .identity import IDENTITIES, export_confirmed, set_identity

        set_identity(self.result.output_dir, seg.segment_id, identity)
        seg.identity = identity
        folder = export_confirmed(self.result.output_dir)
        self._fill_summary(self.result)
        self._apply_filter()
        self._on_select()
        self._log(
            f"{seg.segment_id} 工艺身份改为{IDENTITIES[identity]}。"
            f"拟合状态仍是{STATUS_ZH.get(seg.status, seg.status)}。"
            f"已按确认结果重写 {folder}，没有把别的分段连进来。"
        )

    def _on_select(self) -> None:
        if self.result is None:
            return
        row = self.table.currentRow()
        if row < 0 or row >= len(self.result.segments):
            return
        seg = self.result.segments[row]
        self.view.selected = seg.segment_id
        self.view._pixmap = None
        self.view.update()
        world = seg.axis_point + self.result.origin
        names = [self.result.sources[i].name for i in seg.source_files if i < len(self.result.sources)]
        radius = "非圆截面，不报壳面半径" if seg.class_name == "beam_or_column" else f"{seg.shell_radius_m:.4f} m（不是 DN）"
        self.detail.setPlainText(
            "\n".join(
                [
                    f"{seg.segment_id}  逻辑编号 {seg.logical_id}",
                    f"类别 {CLASS_ZH.get(seg.class_name, seg.class_name)}  拟合状态 {STATUS_ZH.get(seg.status, seg.status)}",
                    f"工艺身份 { {'unconfirmed': '未确认', 'confirmed_pipe': '人工确认为管道', 'rejected_not_pipe': '人工拒绝为管道'}.get(seg.identity, seg.identity) }",
                    "拟合接受只说明几何像圆柱，不是工艺管身份。",
                    f"壳面半径 {radius}",
                    f"长度 {seg.length_m:.3f} m",
                    f"拟合残差 RMS {seg.rms_m:.4f} m，P95 {seg.p95_m:.4f} m",
                    f"角覆盖 {seg.angular_coverage:.2f}（{seg.angular_bins_hit}/{seg.angular_bins}）",
                    f"纵向覆盖 {seg.longitudinal_coverage:.2f}，内点 {seg.inlier_count}",
                    f"世界轴线点 {world[0]:.3f}, {world[1]:.3f}, {world[2]:.3f}",
                    f"方向 {seg.direction[0]:.4f}, {seg.direction[1]:.4f}, {seg.direction[2]:.4f}",
                    f"局部原点 {self.result.origin[0]:.3f}, {self.result.origin[1]:.3f}, {self.result.origin[2]:.3f}",
                    f"来源 {', '.join(names) if names else '—'}",
                    f"网格 {seg.mesh_mode}",
                    seg.notes,
                    "拟合残差不是绝对测量精度。",
                ]
            )
        )

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)


def _format_counts(counts: dict) -> str:
    parts = []
    for key, count in counts.items():
        status = "已接受" if key.endswith("_accepted") else "待人工" if key.endswith("_review") else key
        klass = key
        for suffix in ("_accepted", "_review", "_rejected"):
            if key.endswith(suffix):
                klass = key[: -len(suffix)]
                break
        parts.append(f"{CLASS_ZH.get(klass, klass)}{status} {count}")
    return "分类：" + ("，".join(parts) if parts else "无")


def run_app() -> int:
    from PySide6.QtWidgets import QTabWidget

    from .guided import GuidedPanel

    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setFont(QFont("WenQuanYi Micro Hei", 10))
    shell = QMainWindow()
    shell.setWindowTitle("管道提取")
    shell.resize(1440, 900)
    tabs = QTabWidget()
    guided = GuidedPanel()
    auto = MainWindow()
    auto_page = auto.takeCentralWidget()
    tabs.addTab(auto_page, "自动提取")
    tabs.addTab(guided, "人工辅助追踪")
    tabs.setCurrentIndex(0)
    tabs.setTabToolTip(0, "默认：载入点云（世界坐标）后先自动提取，再复查待人工结果。")
    tabs.setTabToolTip(1, "用于待人工或漏提管段的点选/框选追踪。PosL 可选，没有重叠也可以只用点云形状。")
    shell.setCentralWidget(tabs)
    shell._guided = guided
    shell._auto = auto
    shell.show()
    return app.exec()

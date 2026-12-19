"""Step 5 controls for implant-axis views, manual rulers, and bone morphology."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ivn.bone_quality import (
    BoneQualityError,
    ConcentricGvProfile,
    FIXED_INDICATORS,
    GRAY_VALUE_LABEL,
    UNCALIBRATED_GV_UNIT,
    implant_concentric_gv_profile,
    implant_gray_profile,
)
from ivn.frames import FrameError

from ..logic.reslice import build_implant_frame
from ..logic.reslice_measure_step import (
    RAW_INTENSITY_LABEL,
    ResliceMeasureError,
    ResliceMeasureStep,
    defined_markup_points_lps,
    implant_mpr,
    measure_angle_deg,
    measure_distance_mm,
    register_reslice_measure_step,
    sample_raw_intensity,
    volume_affine_lps,
)
from ..logic.workflow_gate import WorkflowGateError, is_ai_actor

_VIEW_NAMES = {"long_mesiodistal": "Yellow", "long_buccolingual": "Green", "cross_axial": "Red"}
_RULERS = {
    "distance": ("vtkMRMLMarkupsLineNode", 2, "Đo khoảng cách thẳng giữa 2 điểm bề mặt (mm)"),
    "angle": ("vtkMRMLMarkupsFiducialNode", 4, "Đặt 4 điểm theo thứ tự hai đoạn 1→2 và 3→4"),
    "gray": ("vtkMRMLMarkupsFiducialNode", 1, "Đọc giá trị xám tại 1 điểm (GV)"),
}
_OPTIONS = {
    "cortical": ("Vỏ xương", {
        "thick": "Dày", "moderate": "Vừa", "thin": "Mỏng", "not_assessable": "Chưa đánh giá được",
    }),
    "trabecular": ("Bè xương (quan sát)", {
        "dense_visual": "Dày", "moderate_visual": "Vừa", "sparse_visual": "Thưa",
        "not_assessable": "Chưa đánh giá được",
    }),
    "defect": ("Hình thái khuyết xương", {
        "none_observed": "Chưa thấy", "buccal_concavity": "Lõm mặt ngoài",
        "crestal_narrowing": "Hẹp mào xương", "fenestration_suspected": "Nghi khuyết cửa sổ",
        "dehiscence_suspected": "Nghi hở xương", "other_qualitative": "Khác (ghi chú)",
    }),
}
_GEOMETRY_ERRORS = (ValueError, FrameError, np.linalg.LinAlgError)
GV_PROFILE_TABLE_HEADERS_VI: tuple[str, ...] = (
    "Độ sâu (mm)",
    "Tâm r=0 (GV)",
    "Giữa 0.6R (GV)",
    "Vỏ 1.0R (GV)",
    "Tương đối (GV chưa hiệu chuẩn)",
)
_EMPTY_CONCENTRIC_SUMMARY_VI = f"{UNCALIBRATED_GV_UNIT} · 3 lớp đồng tâm (chưa lấy mẫu)"


def _relative_gv_bar(value: float, gv_min: float, gv_max: float, width: int = 5) -> str:
    """Relative visual bar scaled strictly within the sampled uncalibrated GV span."""
    span = gv_max - gv_min
    if not np.isfinite(span) or span <= 1e-12:
        filled = max(1, width // 2)
    else:
        ratio = max(0.0, min(1.0, (value - gv_min) / span))
        filled = int(round(ratio * width))
    return ("█" * filled) + ("░" * (width - filled))


def format_concentric_gv_summary(profile: ConcentricGvProfile) -> str:
    """Vietnamese F06-compliant summary for the 11-depth x 3-layer uncalibrated GV profile."""
    return (
        f"{profile.unit_label} · {len(profile.depths_mm)} mức sâu × 3 lớp đồng tâm "
        f"(r=0, r={profile.mid_radius_mm:.2f} mm, r={profile.outer_radius_mm:.2f} mm) · "
        f"dải tương đối {profile.gv_min:.1f}..{profile.gv_max:.1f} GV · "
        "chỉ tham khảo hình thái, cần bác sĩ duyệt"
    )


def format_concentric_gv_rows(profile: ConcentricGvProfile) -> list[dict[str, str]]:
    """Format 11 depths x 3 concentric layers into F06-compliant Vietnamese table rows."""
    gv_min, gv_max = profile.gv_min, profile.gv_max
    rows: list[dict[str, str]] = []
    n_rows = len(profile.depths_mm)
    for idx, (depth, c_gv, m_gv, o_gv) in enumerate(
        zip(profile.depths_mm, profile.axis_gv, profile.mid_ring_gv, profile.outer_ring_gv)
    ):
        depth_str = f"{depth:.2f} (chóp)" if idx == n_rows - 1 else f"{depth:.2f}"
        bar_str = (
            f"T:{_relative_gv_bar(c_gv, gv_min, gv_max)} "
            f"G:{_relative_gv_bar(m_gv, gv_min, gv_max)} "
            f"V:{_relative_gv_bar(o_gv, gv_min, gv_max)}"
        )
        rows.append({
            "depth_mm": depth_str,
            "axis_gv": f"{c_gv:.1f}",
            "mid_ring_gv": f"{m_gv:.1f}",
            "outer_ring_gv": f"{o_gv:.1f}",
            "bar_vi": bar_str,
        })
    return rows


class ResliceMeasurePanel:
    def __init__(
        self, step: ResliceMeasureStep, actor_provider: Callable[[], str],
        on_saved: Callable[[], None] | None = None,
    ) -> None:
        import qt  # type: ignore

        self.step = step
        self._actor = actor_provider
        self._on_saved = on_saved
        self._views: list[tuple[Any, Any, Any, Any, str]] = []
        self._rulers: dict[str, Any] = {}
        self._ruler_tags: dict[str, list[Any]] = {}
        self._last_concentric_profile: ConcentricGvProfile | None = None
        self._preview_editor: Callable[[], Any] | None = None
        self._preview_transform = self._preview_tag = None
        self._mpr_key = self._profile_key = None
        self.widget = qt.QGroupBox("MPR implant và đo xương")
        layout = qt.QFormLayout(self.widget)

        self.follow = qt.QCheckBox("Bám theo implant (gần–xa, ngoài–trong, ngang trục)")
        self.follow.toggled.connect(self._follow_toggled)
        layout.addRow(self.follow)
        self.angle = qt.QDoubleSpinBox()
        self.angle.setRange(-180.0, 180.0)
        self.angle.setSuffix(" °")
        self.angle.valueChanged.connect(self._sync_mpr)
        layout.addRow("Góc xoay quanh trục", self.angle)
        self.depth = qt.QDoubleSpinBox()
        self.depth.setSuffix(" mm")
        self.depth.setKeyboardTracking(False)
        self.depth.valueChanged.connect(self._sync_mpr)
        layout.addRow("Độ sâu lát ngang từ platform", self.depth)
        self.mpr_status = qt.QLabel()
        self.mpr_status.setWordWrap(True)
        layout.addRow(self.mpr_status)

        self._ruler_buttons: dict[str, Any] = {}
        self._ruler_labels = {}
        for key, (_, _, prompt) in _RULERS.items():
            button = qt.QPushButton(prompt)
            button.clicked.connect(lambda _checked=False, kind=key: self._place_ruler(kind))
            self._ruler_buttons[key] = button
            layout.addRow(button)
            label = self._ruler_labels[key] = qt.QLabel()
            label.setWordWrap(True)
            layout.addRow(label)
        clear = qt.QPushButton("Xóa điểm đo")
        clear.clicked.connect(self._clear_rulers)
        self.clear_button = clear
        layout.addRow(clear)

        self.profile_button = qt.QPushButton("Lấy mẫu GV dọc trục và quanh chóp implant")
        self.profile_button.clicked.connect(self._sample_profile)
        layout.addRow(self.profile_button)
        self.profile = qt.QPlainTextEdit()
        self.profile.setReadOnly(True)
        self.profile.setPlaceholderText(GRAY_VALUE_LABEL)
        self.profile.setMaximumHeight(130)
        layout.addRow(self.profile)

        self.gv_profile_summary = qt.QLabel(_EMPTY_CONCENTRIC_SUMMARY_VI)
        self.gv_profile_summary.setTextFormat(qt.Qt.PlainText)
        self.gv_profile_summary.setWordWrap(True)
        layout.addRow(self.gv_profile_summary)
        self.gv_profile_table = qt.QTableWidget(0, len(GV_PROFILE_TABLE_HEADERS_VI))
        self.gv_profile_table.setHorizontalHeaderLabels(list(GV_PROFILE_TABLE_HEADERS_VI))
        self.gv_profile_table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.gv_profile_table.setSelectionMode(qt.QAbstractItemView.NoSelection)
        self.gv_profile_table.setAlternatingRowColors(True)
        v_header = self.gv_profile_table.verticalHeader()
        if v_header is not None:
            v_header.setVisible(False)
        self.gv_profile_table.setMinimumHeight(140)
        self.gv_profile_table.setMaximumHeight(230)
        layout.addRow(self.gv_profile_table)

        form = qt.QGroupBox("Chất lượng xương định tính")
        form_layout = qt.QFormLayout(form)
        self._choices = {}
        for key, (title, options) in _OPTIONS.items():
            combo = self._choices[key] = qt.QComboBox()
            combo.addItem("Chọn đánh giá", None)
            for value, label in options.items():
                combo.addItem(label, value)
            form_layout.addRow(title, combo)
        self.notes = qt.QPlainTextEdit()
        self.notes.setMaximumHeight(80)
        form_layout.addRow("Ghi chú", self.notes)
        fixed = qt.QLabel("\n".join(FIXED_INDICATORS.values()))
        fixed.setWordWrap(True)
        form_layout.addRow(fixed)
        sign = qt.QPushButton("Ký và ghi đánh giá định tính")
        sign.clicked.connect(self._save_assessment)
        self.sign_button = sign
        form_layout.addRow(sign)
        self.assessment_status = qt.QLabel()
        self.assessment_status.setTextFormat(qt.Qt.PlainText)
        self.assessment_status.setWordWrap(True)
        form_layout.addRow(self.assessment_status)
        layout.addRow(form)
        self._set_controls_enabled(self._edit_block_reason() is None)

    def _edit_block_reason(self) -> str | None:
        step = getattr(self, "step", None)
        sess = getattr(step, "session", None)
        if sess is None:
            return "BLOCKED: Thiếu phiên làm việc hợp lệ cho Bước 5."
        layers = getattr(sess, "layers", None)
        if getattr(layers, "mode", None) != "clinician":
            return "BLOCKED: Chế độ Tư vấn chỉ đọc — không chỉnh sửa hoặc ký Bước 5."
        gate = getattr(sess, "gate", None)
        if getattr(gate, "is_intake_blocked", None) is not False:
            return "BLOCKED: Hồ sơ đang bị khóa QC đầu vào — không chỉnh sửa hoặc ký Bước 5."
        step_avail = getattr(sess, "step_available", None)
        if callable(step_avail) and step_avail(5) is not True:
            return "BLOCKED: Bước 5 chưa mở khóa — cần duyệt các bước trước."
        actor_fn = getattr(self, "_actor", None)
        actor = actor_fn() if callable(actor_fn) else None
        if is_ai_actor(actor):
            return "BLOCKED: AI/agent hoặc người dùng chưa định danh không được thao tác Bước 5."
        return None

    def _set_controls_enabled(self, enabled: bool) -> None:
        controls = [
            getattr(self, "follow", None),
            getattr(self, "angle", None),
            getattr(self, "depth", None),
            *getattr(self, "_ruler_buttons", {}).values(),
            getattr(self, "clear_button", None),
            getattr(self, "profile_button", None),
            *getattr(self, "_choices", {}).values(),
            getattr(self, "notes", None),
            getattr(self, "sign_button", None),
        ]
        for ctrl in controls:
            if ctrl is not None and hasattr(ctrl, "setEnabled"):
                ctrl.setEnabled(enabled)

    def refresh(self) -> None:
        if self.step.sync_case():
            if hasattr(self.follow, "blockSignals"):
                self.follow.blockSignals(True)
            try:
                self.follow.setChecked(False)
            finally:
                if hasattr(self.follow, "blockSignals"):
                    self.follow.blockSignals(False)
            self._restore_views()
            self._drop_rulers_internal()
            self.angle.setValue(0.0)
            self.depth.setValue(0.0)
            for combo in self._choices.values():
                combo.setCurrentIndex(0)
            self.notes.clear()
            self.assessment_status.clear()
            self.mpr_status.clear()
            self._clear_concentric_profile()
        editable = self._edit_block_reason() is None
        if not editable and getattr(self, "follow", None) is not None and getattr(self.follow, "checked", False):
            if hasattr(self.follow, "blockSignals"):
                self.follow.blockSignals(True)
            try:
                self.follow.setChecked(False)
            finally:
                if hasattr(self.follow, "blockSignals"):
                    self.follow.blockSignals(False)
            self._restore_views()
            self.mpr_status.clear()
        self._set_controls_enabled(editable)
        self.step.bind_editor(self._on_implant_changed)
        editor = self._preview_editor() if self._preview_editor else None
        self._bind_preview(getattr(getattr(editor, "scene", None), "transform_node", None))
        self._on_implant_changed()

    def _bind_preview(self, transform: Any) -> None:
        # The demo editor is intentionally never stored in session.plan_edit.
        if transform is self._preview_transform:
            return
        if self._preview_transform is not None:
            self._preview_transform.RemoveObserver(self._preview_tag)
        self._preview_transform, self._preview_tag = transform, None
        self._mpr_key = None  # the editor may have recentered the views
        if transform is not None:
            self._preview_tag = transform.AddObserver(
                transform.TransformModifiedEvent, lambda *_: self._on_implant_changed(), -1.0)

    def _on_implant_changed(self) -> None:
        try:
            pose = self.step.pose()
            key = (tuple(pose.platform_lps), tuple(pose.axis_lps), pose.length_mm,
                   pose.diameter_mm, self.step.volume_node)
        except _GEOMETRY_ERRORS:
            key = None
        if key != self._profile_key:
            self.profile.clear()
            self._clear_concentric_profile()
            self._profile_key = key
        self._sync_mpr()

    def _follow_toggled(self, checked: bool) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            follow = getattr(self, "follow", None)
            if follow is not None and checked:
                if hasattr(follow, "blockSignals"):
                    follow.blockSignals(True)
                try:
                    if hasattr(follow, "setChecked"):
                        follow.setChecked(False)
                finally:
                    if hasattr(follow, "blockSignals"):
                        follow.blockSignals(False)
            mpr_status = getattr(self, "mpr_status", None)
            if mpr_status is not None and hasattr(mpr_status, "setText"):
                mpr_status.setText(reason)
            return
        if checked:
            self._sync_mpr()
        else:
            self._restore_views()
            self.mpr_status.clear()

    @staticmethod
    def _slice_widgets() -> dict[str, Any]:
        import slicer  # type: ignore

        manager = slicer.app.layoutManager()
        names = set(manager.sliceViewNames()) if manager is not None else set()
        if not set(_VIEW_NAMES.values()).issubset(names):
            raise ResliceMeasureError("Chọn bố cục có ba lát cắt Red, Yellow và Green")
        widgets = {key: manager.sliceWidget(name) for key, name in _VIEW_NAMES.items()}
        if any(widget is None for widget in widgets.values()):
            raise ResliceMeasureError("Chọn bố cục có ba lát cắt Red, Yellow và Green")
        return widgets

    def _sync_mpr(self, *_args: Any) -> None:
        if not self.follow.checked or self._edit_block_reason() is not None:
            return
        try:
            pose = self.step.pose()
            self.depth.blockSignals(True)
            try:
                self.depth.setRange(0.0, pose.length_mm)
            finally:
                self.depth.blockSignals(False)
            bl, warning = self.step.bl_direction()
            widgets = self._slice_widgets()
            nodes = {key: widget.mrmlSliceNode() for key, widget in widgets.items()}
            volume = self.step.volume_node
            key = (tuple(pose.platform_lps), tuple(pose.axis_lps), tuple(bl) if bl is not None else None,
                   self.angle.value, self.depth.value, volume, tuple(nodes.values()))
            if key == self._mpr_key:
                return
            planes = implant_mpr(pose.platform_lps, pose.axis_lps, bl,
                                 angle_deg=self.angle.value, depth_mm=self.depth.value)
            if not self._views or tuple(row[0] for row in self._views) != tuple(nodes.values()):
                self._restore_views()
                self._capture_views(widgets)
            self.step.apply_mpr(planes, nodes)
            for _, _, composite, _, volume_id in self._views:
                if composite.GetBackgroundVolumeID() != volume_id:
                    composite.SetBackgroundVolumeID(volume_id)
            self._mpr_key = key
            self.mpr_status.setText(warning or planes.frame.warning or "")
        except _GEOMETRY_ERRORS as exc:
            self._restore_views()
            self.mpr_status.setText(str(exc))

    def _capture_views(self, widgets: dict[str, Any]) -> None:
        import vtk  # type: ignore

        volume = self.step.volume_node
        if volume is None:
            raise ResliceMeasureError("Chưa có volume CBCT hợp lệ")
        for widget in widgets.values():
            node, composite = widget.mrmlSliceNode(), widget.mrmlSliceCompositeNode()
            old = vtk.vtkMatrix4x4()
            old.DeepCopy(node.GetSliceToRAS())
            self._views.append((node, old, composite, composite.GetBackgroundVolumeID(), volume.GetID()))

    def _restore_views(self) -> None:
        for node, matrix, composite, background, volume_id in self._views:
            if composite.GetBackgroundVolumeID() == volume_id:
                node.GetSliceToRAS().DeepCopy(matrix)
                node.UpdateMatrices()
                composite.SetBackgroundVolumeID(background)
        if self._views:
            self.step.session.last_reslice = None
        self._views.clear()
        self._mpr_key = None

    def _place_ruler(self, kind: str) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            label = getattr(self, "_ruler_labels", {}).get(kind)
            if label is not None and hasattr(label, "setText"):
                label.setText(reason)
            return

        import slicer  # type: ignore

        label = self._ruler_labels[kind]
        cls, count, prompt = _RULERS[kind]
        try:
            volume_affine_lps(self.step.volume_node)
        except _GEOMETRY_ERRORS as exc:
            label.setText(str(exc))
            return
        node = self._rulers.get(kind)
        if node is None or node.GetScene() is None:
            node = slicer.mrmlScene.AddNewNodeByClass(cls, "ImplantVN " + prompt)
            self._rulers[kind] = node
            node.CreateDefaultDisplayNodes()
            # Slicer 5.8 lines have two fixed endpoints and no point-count setters.
            if kind != "distance":
                node.SetMaximumNumberOfControlPoints(count)
                node.SetRequiredNumberOfControlPoints(count)
            node.SetControlPointLabelFormat("%d")
            ruler_tags = getattr(self, "_ruler_tags", None)
            if ruler_tags is None:
                ruler_tags = {}
                self._ruler_tags = ruler_tags
            tags = ruler_tags.setdefault(kind, [])
            for event in (node.PointModifiedEvent, node.PointPositionDefinedEvent, node.PointPositionUndefinedEvent):
                tags.append(node.AddObserver(event, lambda *_, ruler=kind: self._read_ruler(ruler)))
        node.RemoveAllControlPoints()
        node.SetLastUsedControlPointNumber(0)
        markups = slicer.modules.markups.logic()
        markups.SetActiveList(node)
        label.setText(prompt if markups.StartPlaceMode(True) else "Không mở được chế độ đặt điểm đo")

    def _read_ruler(self, kind: str) -> None:
        import slicer  # type: ignore

        node = self._rulers[kind]
        _, count, prompt = _RULERS[kind]
        if node.GetNumberOfDefinedControlPoints() != count:
            self._ruler_labels[kind].setText(prompt)
            return
        self._stop_placing_ruler(slicer, node)
        try:
            volume = self.step.volume_node
            affine = volume_affine_lps(volume)
            points = defined_markup_points_lps(node, count)
            if kind == "gray":
                reading = sample_raw_intensity(
                    slicer.util.arrayFromVolume(volume), affine, points[0], (0, 0, 1), (0,),
                )
                text = f"{reading.raw_intensity[0]:g} {GRAY_VALUE_LABEL}"
            elif kind == "distance":
                text = f"Khoảng cách thẳng giữa hai điểm đã chọn · {measure_distance_mm(*points):.3f} mm"
            else:
                text = f"{measure_angle_deg(*points):.2f} °"
        except _GEOMETRY_ERRORS as exc:
            text = str(exc)
        self._ruler_labels[kind].setText(text)

    @staticmethod
    def _stop_placing_ruler(slicer: Any, node: Any) -> None:
        app_logic = slicer.app.applicationLogic()
        if app_logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID():
            app_logic.GetInteractionNode().SwitchToViewTransformMode()

    def _drop_rulers_internal(self) -> None:
        ruler_tags = getattr(self, "_ruler_tags", None)
        rulers = getattr(self, "_rulers", None)
        if rulers:
            import slicer  # type: ignore

            for kind, node in rulers.items():
                if ruler_tags and kind in ruler_tags:
                    for tag in ruler_tags[kind]:
                        if tag is not None and hasattr(node, "RemoveObserver"):
                            node.RemoveObserver(tag)
                scene = node.GetScene()
                if scene is not None:
                    self._stop_placing_ruler(slicer, node)
                    scene.RemoveNode(node)
            rulers.clear()
        if ruler_tags is not None:
            ruler_tags.clear()
        for label in getattr(self, "_ruler_labels", {}).values():
            if label is not None and hasattr(label, "clear"):
                label.clear()

    def _clear_rulers(self, *_args: Any) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            for label in getattr(self, "_ruler_labels", {}).values():
                if label is not None and hasattr(label, "setText"):
                    label.setText(reason)
            return
        self._drop_rulers_internal()

    def _clear_concentric_profile(self, message: str = "") -> None:
        self._last_concentric_profile = None
        table = getattr(self, "gv_profile_table", None)
        if table is not None:
            table.setRowCount(0)
        summary = getattr(self, "gv_profile_summary", None)
        if summary is not None:
            summary.setText(message or _EMPTY_CONCENTRIC_SUMMARY_VI)

    def _render_concentric_profile(self, profile: ConcentricGvProfile) -> None:
        self._last_concentric_profile = profile
        summary = getattr(self, "gv_profile_summary", None)
        if summary is not None:
            summary.setText(format_concentric_gv_summary(profile))
        table = getattr(self, "gv_profile_table", None)
        if table is None:
            return
        import qt  # type: ignore

        rows = format_concentric_gv_rows(profile)
        table.setRowCount(len(rows))
        keys = ("depth_mm", "axis_gv", "mid_ring_gv", "outer_ring_gv", "bar_vi")
        for r_idx, row in enumerate(rows):
            for c_idx, key in enumerate(keys):
                table.setItem(r_idx, c_idx, qt.QTableWidgetItem(row[key]))

    def _sample_profile(self, *_args: Any) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            prof = getattr(self, "profile", None)
            if prof is not None and hasattr(prof, "setPlainText"):
                prof.setPlainText(reason)
            self._clear_concentric_profile(f"{UNCALIBRATED_GV_UNIT} · {reason}")
            return

        import slicer  # type: ignore

        try:
            pose = self.step.pose()
            volume = self.step.volume_node
            affine = volume_affine_lps(volume)
            data = slicer.util.arrayFromVolume(volume)
            frame = build_implant_frame(pose.platform_lps, pose.axis_lps)
            report = implant_gray_profile(
                frame.T_lps, pose.length_mm, pose.diameter_mm,
                lambda start, axis, depths: sample_raw_intensity(
                    data, affine, start, axis, depths,
                ).raw_intensity,
            )
            lines = [GRAY_VALUE_LABEL, RAW_INTENSITY_LABEL,
                     f"Độ sâu (mm) | Trục (GV) | TB 4 điểm vòng r = {report.ring_radius_mm:.2f} mm (GV)"]
            for depth, center, ring in zip(report.depths_mm, report.axis_gv, report.ring_mean_gv):
                lines.append(f"{depth:.2f} | {center:g} | {ring:g}")
            lines[-1] += "  (chóp)"
            self.profile.setPlainText("\n".join(lines))
        except ResliceMeasureError as exc:
            message = str(exc)
            if self._profile_key is None:
                message += ". Đặt trục implant ở Bước 7 rồi quay lại lấy mẫu."
            self.profile.setPlainText(message)
            self._clear_concentric_profile(f"{UNCALIBRATED_GV_UNIT} · {message}")
            return
        except (*_GEOMETRY_ERRORS, BoneQualityError) as exc:
            self.profile.setPlainText(str(exc))
            self._clear_concentric_profile(f"{UNCALIBRATED_GV_UNIT} · {exc}")
            return

        try:
            concentric = implant_concentric_gv_profile(
                data, affine, frame.T_lps, pose.length_mm, pose.diameter_mm,
            )
        except (*_GEOMETRY_ERRORS, BoneQualityError) as exc:
            self._clear_concentric_profile(f"{UNCALIBRATED_GV_UNIT} · Chưa lấy mẫu đủ 3 lớp: {exc}")
            return
        self._render_concentric_profile(concentric)

    def _save_assessment(self, *_args: Any) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            st = getattr(self, "assessment_status", None)
            if st is not None and hasattr(st, "setText"):
                st.setText(reason)
            return
        payload = {key: combo.currentData for key, combo in self._choices.items()}
        payload["notes"] = self.notes.toPlainText()
        try:
            signed = self.step.save_assessment(payload, actor=self._actor())
        except (BoneQualityError, WorkflowGateError, ResliceMeasureError) as exc:
            self.assessment_status.setText(str(exc))
            return
        self.assessment_status.setText(f"Đã ký bởi {signed.assessment.assessor}. Cần bác sĩ xác nhận.")
        if self._on_saved is not None:
            self._on_saved()

    def dispose(self) -> None:
        self.step.unbind_editor()
        self._bind_preview(None)
        self._restore_views()
        self._drop_rulers_internal()
        self._clear_concentric_profile()


def attach_reslice_measure_panel(
    shell: Any, layout: Any, *, pose_provider: Callable[[], Any] | None = None,
) -> ResliceMeasurePanel:
    """Add to the Step 5 layout; call refresh after editor refresh, dispose on cleanup."""
    def preview_editor():
        session = shell.session
        if session.demo_mode and session.is_real_case() and session.real_seed is None:
            panel = shell.implant_edit_panel
            if panel is not None and panel._bundle_ref is session.demo_bundle:
                return panel.editor
        return None

    def pose():
        editor = preview_editor()
        if editor is not None:
            return editor.current_pose
        if shell.session.demo_mode and shell.session.is_real_case():
            return shell.session.current_real_pose()
        return pose_provider() if pose_provider else None

    step = register_reslice_measure_step(shell.session, pose_provider=pose)
    panel = ResliceMeasurePanel(step, shell._actor_id, shell.refresh)
    panel._preview_editor = preview_editor
    layout.addWidget(panel.widget)
    return panel

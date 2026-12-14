"""Qt controls for the maxillary sinus ROI preview and RBH check."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from ivn.frames import FrameError
from ivn.geom.grid import GeometryError
from ivn.sinus import SinusError
from ivn.sinus_lift import SinusLiftPlanSpec

from ..logic import sinus_step


class SinusPanel:
    def __init__(
        self,
        get_volume_node: Callable[[], Any],
        get_implant: Callable[[], Any] | None = None,
        *,
        preset_path: Path = sinus_step.DEFAULT_PRESET,
    ) -> None:
        import qt
        import slicer

        self._get_volume = get_volume_node
        self._get_implant = get_implant
        self._preset = sinus_step.load_sinus_preset(preset_path)
        self._volume = None
        self._implant_key = None
        self._points = {}
        self._preview = None
        self._scene = slicer.mrmlScene
        self.result: sinus_step.SinusStepResult | None = None

        self.widget = qt.QGroupBox("Vùng xoang hàm và chiều cao xương (RBH)")
        form = qt.QFormLayout(self.widget)
        voxel_note = qt.QLabel(f"{self._preset.preset_source} • {self._preset.note_vi}")
        voxel_note.setWordWrap(True)
        form.addRow(voxel_note)
        self._seed_button = qt.QPushButton("Đặt hạt giống trong khoang khí")
        self._seed_button.clicked.connect(lambda _checked=False: self._place_point("seed"))
        form.addRow(self._seed_button)
        self._site_button = qt.QPushButton("Đặt điểm mào xương (đo về phía hạt giống)")
        self._site_button.clicked.connect(lambda _checked=False: self._place_point("site"))
        form.addRow(self._site_button)
        roi_box = qt.QWidget()
        roi_layout = qt.QHBoxLayout(roi_box)
        roi_layout.setContentsMargins(0, 0, 0, 0)
        self._roi = []
        for initial in self._preset.roi_size_mm:
            field = qt.QLineEdit(f"{initial:g}")
            roi_layout.addWidget(field)
            self._roi.append(field)
        form.addRow("Hộp ROI X × Y × Z (mm)", roi_box)

        self._air = qt.QLineEdit(f"{self._preset.air_threshold:g}")
        self._bone = qt.QLineEdit(f"{self._preset.bone_threshold:g}")
        self._budget = qt.QLineEdit(f"{self._preset.error_budget_mm:g}")
        form.addRow("Ngưỡng khí (giá trị xám ≤)", self._air)
        form.addRow("Ngưỡng xương (giá trị xám ≥)", self._bone)
        form.addRow("Sai số RBH (mm)", self._budget)

        self._lift = qt.QGroupBox("Mô phỏng nâng xoang với implant (ESTIMATED)")
        self._lift.setCheckable(True)
        self._lift.setChecked(False)
        lift_form = qt.QFormLayout(self._lift)
        self._lift_height = qt.QLineEdit()
        self._lift_radius = qt.QLineEdit()
        self._approach = qt.QComboBox()
        self._approach.addItems(["Chọn đường tiếp cận", "Qua mào xương", "Cửa sổ bên"])
        lift_form.addRow("Chiều cao mô phỏng (mm)", self._lift_height)
        lift_form.addRow("Bán kính mô phỏng (mm)", self._lift_radius)
        lift_form.addRow("Đường tiếp cận", self._approach)
        ridge_note = qt.QLabel(
            "Khảo sát vỏ mào và ổ nhổ răng (nghiên cứu). Nhập hai mốc GV từ cùng ảnh CBCT "
            "và lùi từ platform dọc trục tới ngoài xương. Để trống cả ba ô nếu chưa khảo sát."
        )
        ridge_note.setWordWrap(True)
        lift_form.addRow(ridge_note)
        self._coronal_offset = qt.QLineEdit()
        self._air_gv = qt.QLineEdit()
        self._cancellous_gv = qt.QLineEdit()
        lift_form.addRow("Lùi về phía thân răng (mm)", self._coronal_offset)
        lift_form.addRow("GV khí", self._air_gv)
        lift_form.addRow("GV xương xốp", self._cancellous_gv)
        form.addRow(self._lift)

        self._run = qt.QPushButton("Phân đoạn xoang và đo RBH")
        self._run.clicked.connect(lambda _checked=False: self.run())
        form.addRow(self._run)
        self._status = qt.QLabel()
        self._status.setTextFormat(qt.Qt.PlainText)
        self._status.setWordWrap(True)
        form.addRow(self._status)
        for field in (*self._roi, self._air, self._bone, self._budget, self._lift_height, self._lift_radius,
                      self._coronal_offset, self._air_gv, self._cancellous_gv):
            field.textChanged.connect(self._invalidate)
        self._lift.toggled.connect(self._invalidate)
        self._approach.currentIndexChanged.connect(self._invalidate)
        self._close_observer = self._scene.AddObserver(self._scene.StartCloseEvent, self._on_scene_close)
        self.refresh()

    def _implant(self) -> Any:
        return self._get_implant() if self._get_implant is not None else None

    def _invalidate(self, *_args: Any) -> None:
        if self._preview is not None and self._preview.GetScene() is not None:
            self._scene.RemoveNode(self._preview)
        self._preview = None
        self.result = None
        self._status.setText(sinus_step.UNKNOWN_RBH)

    def _on_scene_close(self, *_args: Any) -> None:
        self._points.clear()
        self._preview = None
        self._volume = self._implant_key = None
        self._invalidate()
        self._run.setEnabled(False)
        self._seed_button.setEnabled(False)
        self._site_button.setEnabled(False)
        self._lift.setEnabled(False)

    def _clear_points(self) -> None:
        for node in self._points.values():
            if node.GetScene() is not None:
                self._scene.RemoveNode(node)
        self._points.clear()

    def refresh(self) -> None:
        """Call on shell case/pose changes to remove previews derived from stale inputs."""
        volume = self._get_volume()
        if volume is not None and volume.GetScene() is None:
            volume = None
        implant = self._implant()
        implant_key = None if implant is None else (
            tuple(implant.platform_lps), tuple(implant.axis_lps), implant.diameter_mm, implant.length_mm,
        )
        volume_changed = volume != self._volume
        if volume_changed:
            self._clear_points()
            self._air_gv.clear()
            self._cancellous_gv.clear()
        if volume_changed or implant_key != self._implant_key:
            self._coronal_offset.clear()
            self._invalidate()
        self._volume, self._implant_key = volume, implant_key
        self._seed_button.setEnabled(volume is not None)
        self._run.setEnabled(volume is not None)
        self._site_button.setEnabled(volume is not None and implant is None)
        self._lift.setEnabled(volume is not None and implant is not None)
        if volume is None:
            self._status.setText("Nạp ảnh CBCT để chọn vùng xoang.")

    def dispose(self) -> None:
        """Detach scene observers and remove the panel’s own MRML nodes."""
        self._scene.RemoveObserver(self._close_observer)
        self._clear_points()
        self._invalidate()

    def _place_point(self, kind: str) -> None:
        import slicer

        self.refresh()
        if self._volume is None:
            return
        node = self._points.get(kind)
        if node is None or node.GetScene() is None:
            names = {"seed": "ImplantVN • Hạt giống xoang", "site": "ImplantVN • Điểm mào xương"}
            node = sinus_step.create_point_node(names[kind])
            for event in (node.PointAddedEvent, node.PointModifiedEvent, node.PointRemovedEvent,
                          node.TransformModifiedEvent):
                node.AddObserver(event, self._invalidate)
            self._points[kind] = node
        node.RemoveAllControlPoints()
        self._invalidate()
        slicer.modules.markups.logic().SetActiveListID(node)
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetPlaceModePersistence(0)
        interaction.SetCurrentInteractionMode(interaction.Place)

    @staticmethod
    def _number(field: Any) -> float:
        try:
            return float(field.text.strip().replace(",", "."))
        except ValueError as exc:
            raise ValueError("Điền giá trị số cho các trường đang dùng.") from exc

    def _draft_lift(self, implant: Any) -> SinusLiftPlanSpec | None:
        if implant is None or not self._lift.checked:
            return None
        if self._approach.currentIndex == 0:
            raise ValueError("Chọn đường tiếp cận để mô phỏng nâng xoang.")
        spec = SinusLiftPlanSpec(
            site_lps=implant.platform_lps,
            axis_lps=implant.axis_lps,
            elevation_height_mm=self._number(self._lift_height),
            lift_radius_mm=self._number(self._lift_radius),
            approach=("", "crestal", "lateral")[self._approach.currentIndex],
        )
        fields = (self._coronal_offset, self._air_gv, self._cancellous_gv)
        present = [bool(field.text.strip()) for field in fields]
        if not any(present):
            return spec
        if not all(present):
            raise ValueError("Cần đủ khoảng lùi, GV khí và GV xương xốp để khảo sát mào xương.")
        return sinus_step.with_ridge_probe(
            spec, self._preset.ridge_config, coronal_offset_mm=self._number(self._coronal_offset),
            air_gv=self._number(self._air_gv), cancellous_gv=self._number(self._cancellous_gv),
        )

    def run(self) -> None:
        self.refresh()
        self._invalidate()
        try:
            preset = replace(
                self._preset,
                roi_size_mm=tuple(self._number(field) for field in self._roi),
                air_threshold=self._number(self._air), bone_threshold=self._number(self._bone),
                error_budget_mm=self._number(self._budget),
            )
            seed = sinus_step.point_node_to_lps(self._points.get("seed"))
            if seed is None:
                raise SinusError("Đặt một hạt giống trong khoang khí xoang.")
            implant = self._implant()
            site = sinus_step.point_node_to_lps(self._points.get("site")) if implant is None else None
            lift_error = None
            try:
                lift_spec = self._draft_lift(implant)
            except ValueError as exc:
                lift_spec = None
                lift_error = str(exc)
            volume = sinus_step.volume_from_mrml(self._volume)
            result = sinus_step.run_sinus_step(
                volume, seed_lps=seed, preset=preset, site_lps=site, implant=implant, lift_spec=lift_spec,
            )
            if lift_error:
                result = replace(result, lift_error=lift_error, rbh_lower_bound_mm=None,
                                 rbh_lower_bound_after_budget_mm=None)
            self._preview = sinus_step.create_sinus_preview(result)
            self.result = result
            self._status.setText("\n".join(result.display_lines()))
        except (SinusError, FrameError, GeometryError, RuntimeError, ValueError) as exc:
            self._status.setText(f"{sinus_step.UNKNOWN_RBH}\n{exc}")


def attach_sinus_panel(
    layout: Any,
    get_volume_node: Callable[[], Any],
    get_implant: Callable[[], Any] | None = None,
    *,
    preset_path: Path = sinus_step.DEFAULT_PRESET,
) -> SinusPanel:
    """Attach a panel to a Qt layout; keep the instance for refresh and disposal."""
    panel = SinusPanel(get_volume_node, get_implant, preset_path=preset_path)
    layout.addWidget(panel.widget)
    return panel


def register_sinus_step(session: Any, layout: Any) -> SinusPanel:
    """ShellSession entry point for the maxillary path. Call panel.refresh() from shell refresh."""
    def get_volume_node() -> Any:
        return getattr(session.demo_scene, "volume_node", None)

    def get_implant() -> Any:
        if session.is_real_case():
            return session.current_real_pose()
        if session.plan_edit is not None:
            return session.plan_edit.current_pose
        return getattr(session.demo_bundle, "selected_implant", None)

    return attach_sinus_panel(layout, get_volume_node, get_implant)

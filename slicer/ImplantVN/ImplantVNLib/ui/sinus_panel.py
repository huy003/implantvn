"""Qt controls for the maxillary sinus ROI preview and RBH check."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Callable

import numpy as np

from ivn.frames import FrameError
from ivn.geom.grid import GeometryError, LabelMap
from ivn.graft_region import GraftRegionError
from ivn.sinus import SinusError
from ivn.sinus_lift import SinusLiftPlanSpec

from ..logic import sinus_step


def _sanitize_status(text: str) -> str:
    from .chairside_panel import _sanitize_ui_status_text

    return _sanitize_ui_status_text(text)


class SinusPanel:
    def __init__(
        self,
        get_volume_node: Callable[[], Any],
        get_implant: Callable[[], Any] | None = None,
        *,
        preset_path: Path = sinus_step.DEFAULT_PRESET,
        get_bone: Callable[[], LabelMap | None] | None = None,
        is_active: Callable[[], bool] | None = None,
    ) -> None:
        import qt
        import slicer

        self._get_volume = get_volume_node
        self._get_implant = get_implant
        self._get_bone = get_bone
        self._is_active = is_active or (lambda: True)
        self._active = False
        self._disposed = False
        self._preset = sinus_step.load_sinus_preset(preset_path)
        self._volume = None
        self._implant_key = None
        self._points = {}
        self._observers = []
        self._close_observer = None
        self._preview = None
        self._lift_preview = self._graft_preview = None
        self.graft_result: sinus_step.RidgeGraft | None = None
        self._scene = slicer.mrmlScene
        self.result: sinus_step.SinusStepResult | None = None
        # Wave20: last clinician-run sinus air mask + the seed/volume it was computed from. Survives
        # implant-pose changes and leaving Step 3 (the air mask is pose-independent) so Step 7/8/9
        # safety gates keep measuring the sinus; cleared on volume/scene change and dispose.
        self._accepted_sinus: tuple[LabelMap, tuple[float, float, float], Any] | None = None
        # Wave20 R2 (P2-1): an accepted segmentation went stale (failed re-run / CBCT modified in place) ->
        # (reason, volume): the provider raises for that volume until a successful re-run (fail closed).
        self._sinus_stale: tuple[str, Any] | None = None
        # Wave20 R2 (P1): shell callback that live-syncs an open Step 7 editor (``sync_clinician_sinus``).
        self._on_sinus_change: Callable[[], Any] | None = None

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

        self._run = qt.QPushButton("Phân đoạn xoang và đo RBH")
        self._run.clicked.connect(lambda _checked=False: self.run())
        form.addRow(self._run)
        title = "Mô phỏng nâng màng xoang & vùng ghép xương · NHÁP"
        try:
            import ctk
        except ImportError:  # standalone Qt
            self._draft = qt.QGroupBox(title)
            self._set_draft_collapsed(True)
        else:
            self._draft = ctk.ctkCollapsibleButton()
            self._draft.text = title
            self._draft.collapsed = True
            self._draft.toggled.connect(self._toggle_draft)
        form.addRow(self._draft)
        draft_form = qt.QFormLayout(self._draft)
        hint = qt.QLabel("Cần vị trí implant. Chỉ ước lượng hình học, cần bác sĩ xác nhận.")
        hint.setWordWrap(True)
        draft_form.addRow(hint)
        self._lift = qt.QGroupBox("Nâng xoang theo trục implant")
        lift_form = qt.QFormLayout(self._lift)
        self._lift_height = qt.QLineEdit()
        self._lift_radius = qt.QLineEdit()
        self._membrane = qt.QLineEdit()
        self._approach = qt.QComboBox()
        self._approach.addItems(["Chọn đường tiếp cận", "Qua mào xương", "Cửa sổ bên"])
        lift_form.addRow("Chiều cao nâng (mm)", self._lift_height)
        lift_form.addRow("Bán kính vòm (mm)", self._lift_radius)
        lift_form.addRow("Dày màng tại đỉnh (mm)", self._membrane)
        membrane_note = qt.QLabel("Hai vòm cùng đáy. Phần dành cho màng giảm dần từ đỉnh về 0 ở mép.")
        membrane_note.setWordWrap(True)
        lift_form.addRow(membrane_note)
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
        self._simulate = qt.QPushButton("Đo lại RBH và xem vòm nâng")
        self._simulate.clicked.connect(lambda _checked=False: self.run(simulate=True))
        lift_form.addRow(self._simulate)
        draft_form.addRow(self._lift)

        self._graft = qt.QGroupBox("Ghép sống hàm quanh trụ")
        graft_form = qt.QFormLayout(self._graft)
        note = qt.QLabel("Chấm bên cần ghép để chọn hướng giữa cung. Vùng ghép từ platform về phía "
                         "chóp, ngoài thân trụ và trừ xương hiện có. Kéo mốc rồi xem lại để đổi hướng.")
        note.setWordWrap(True)
        graft_form.addRow(note)
        self._direction_button = qt.QPushButton("Đặt mốc hướng ghép")
        self._direction_button.clicked.connect(lambda _checked=False: self._place_point("direction"))
        graft_form.addRow(self._direction_button)
        self._graft_height = qt.QLineEdit()
        self._graft_thickness = qt.QLineEdit()
        self._graft_angle = qt.QLineEdit()
        graft_form.addRow("Chiều cao (mm)", self._graft_height)
        graft_form.addRow("Dày ngoài trụ (mm)", self._graft_thickness)
        graft_form.addRow("Góc mở (°)", self._graft_angle)
        self._graft_button = qt.QPushButton("Xem vùng ghép sống hàm")
        self._graft_button.clicked.connect(lambda _checked=False: self.run_graft())
        graft_form.addRow(self._graft_button)
        draft_form.addRow(self._graft)
        self._clear_button = qt.QPushButton("Xóa xem trước")
        self._clear_button.clicked.connect(self._invalidate)
        draft_form.addRow(self._clear_button)

        self._status = qt.QLabel()
        self._status.setTextFormat(qt.Qt.PlainText)
        self._status.setWordWrap(True)
        form.addRow(self._status)
        self._case_fields = (self._lift_height, self._lift_radius, self._membrane, self._coronal_offset,
                             self._air_gv, self._cancellous_gv, self._graft_height, self._graft_thickness,
                             self._graft_angle)
        for field in (*self._roi, self._air, self._bone, self._budget, *self._case_fields):
            field.textChanged.connect(self._invalidate)
        self._approach.currentIndexChanged.connect(self._invalidate)
        self.refresh()

    def _implant(self) -> Any:
        return self._get_implant() if self._get_implant is not None else None

    def _toggle_draft(self, *_args: Any) -> None:
        active = self._active is True
        direction = self._points.get("direction")
        if not active:
            if direction is not None and direction.GetScene() is not None:
                direction.SetDisplayVisibility(False)
                self._stop_placement(direction)
            return
        self._invalidate()
        if direction is not None and direction.GetScene() is not None:
            show_draft = not self._draft_collapsed()
            direction.SetDisplayVisibility(show_draft)
            if not show_draft:
                self._stop_placement(direction)

    def _draft_collapsed(self) -> bool:
        # Standalone QGroupBox has no `collapsed`: treat it as collapsed (drafts hidden).
        return bool(getattr(self._draft, "collapsed", True))

    def _set_draft_collapsed(self, value: bool) -> None:
        try:
            self._draft.collapsed = value
        except AttributeError:
            pass

    @staticmethod
    def _stop_placement(node: Any) -> None:
        import slicer

        logic = slicer.app.applicationLogic()
        if logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID():
            logic.GetInteractionNode().SwitchToViewTransformMode()

    def _invalidate(self, *_args: Any) -> None:
        nodes = self._preview, self._lift_preview, self._graft_preview
        self._preview = self._lift_preview = self._graft_preview = None
        self.result = self.graft_result = None
        for node in nodes:
            sinus_step.remove_draft_node(node)
        self._status.setText(sinus_step.UNKNOWN_RBH)
        # Seed moves arrive here through the point observers: let an open Step 7 editor re-read the sinus.
        self._notify_sinus_change()

    def _notify_sinus_change(self) -> None:
        """Wave20 R2 (P1): push the current clinician sinus state into an open Step 7 editor."""
        callback = getattr(self, "_on_sinus_change", None)
        if callable(callback):
            callback()

    def _mark_sinus_stale(self, reason: str) -> None:
        """Drop the cached mask; if one had been accepted, fail closed until a successful re-run."""
        acc = getattr(self, "_accepted_sinus", None)
        self._accepted_sinus = None
        if acc is not None:
            self._sinus_stale = (reason, acc[2])

    def _clear_sinus_cache(self) -> None:
        self._accepted_sinus = None
        self._sinus_stale = None

    def _on_volume_modified(self, *_args: Any) -> None:
        """Wave20 R2 (P2-1): voxels/registration of the SAME volume node changed -> cached mask is stale."""
        self._mark_sinus_stale("Ảnh CBCT đã thay đổi sau khi phân đoạn xoang: chạy lại phân đoạn xoang ở Bước 3.")
        self._invalidate()

    def _detach(self) -> None:
        if self._close_observer is not None:
            self._scene.RemoveObserver(self._close_observer)
            self._close_observer = None
        for obj, tag in self._observers:
            obj.RemoveObserver(tag)
        self._observers.clear()
        for node in self._points.values():
            if node.GetScene() is not None:
                self._stop_placement(node)
        self._active = False

    def _watch_point(self, node: Any) -> None:
        for event in (node.PointAddedEvent, node.PointModifiedEvent, node.PointRemovedEvent,
                      node.TransformModifiedEvent):
            self._observers.append((node, node.AddObserver(event, self._invalidate)))

    def _reset_fields(self) -> None:
        self._set_draft_collapsed(True)
        for field in self._case_fields:
            field.clear()
        self._approach.setCurrentIndex(0)
        preset = self._preset
        defaults = (*preset.roi_size_mm, preset.air_threshold, preset.bone_threshold, preset.error_budget_mm)
        for field, value in zip((*self._roi, self._air, self._bone, self._budget), defaults):
            field.setText(f"{value:g}")

    def clinician_sinus_mask(self) -> LabelMap | None:
        """Provider for ``session.real_inputs[CLINICIAN_SINUS_INPUT]`` (see ``implant_edit``).

        ``None`` = no clinician-run sinus segmentation for the current volume. Raises (-> fail closed
        downstream) when the seed was moved/removed after the segmentation was run.
        """
        if getattr(self, "_disposed", False):
            return None
        live_volume = self._get_volume()
        stale = getattr(self, "_sinus_stale", None)
        if stale is not None and stale[1] is live_volume:
            raise SinusError(stale[0])
        acc = getattr(self, "_accepted_sinus", None)
        if acc is None:
            return None
        mask, seed, volume = acc
        if live_volume is not volume:
            return None
        get_scene = getattr(volume, "GetScene", None)
        if callable(get_scene):
            scene = get_scene()
            own_scene = getattr(self, "_scene", None)
            if scene is None or (own_scene is not None and scene is not own_scene):
                raise SinusError("Ảnh CBCT của phân đoạn xoang không còn trong cảnh: chạy lại phân đoạn xoang.")
        current = sinus_step.point_node_to_lps(self._points.get("seed"))
        if current is None or tuple(float(c) for c in current) != seed:
            raise SinusError("Hạt giống xoang đã đổi sau khi phân đoạn: chạy lại phân đoạn xoang ở Bước 3.")
        # Wave20 R2 (P2-2): never hand out the cached arrays (callers may mutate in place).
        return LabelMap(np.array(mask.data, dtype=bool, copy=True), np.array(mask.affine, dtype=float, copy=True))

    def _on_scene_close(self, *_args: Any) -> None:
        self._clear_sinus_cache()
        self._detach()
        self._points.clear()
        self._volume = self._implant_key = None
        self._invalidate()
        self._reset_fields()
        self._run.setEnabled(False)
        self._seed_button.setEnabled(False)
        self._site_button.setEnabled(False)
        self._lift.setEnabled(False)
        self._graft.setEnabled(False)
        if hasattr(self._draft, "setEnabled"):
            self._draft.setEnabled(False)

    def _clear_points(self) -> None:
        for node in self._points.values():
            sinus_step.remove_draft_node(node)
        self._points.clear()

    def refresh(self) -> None:
        """Call on shell case/pose changes to remove previews derived from stale inputs."""
        if self._disposed:
            return
        volume = self._get_volume()
        if volume is not None and volume.GetScene() is None:
            volume = None
        implant = self._implant()
        implant_key = None if implant is None else (
            tuple(implant.platform_lps), tuple(implant.axis_lps), implant.diameter_mm, implant.length_mm,
        )
        volume_changed = volume != self._volume
        active = volume is not None and self._is_active() is True
        if volume_changed or (self._active and not active):
            self._detach()
            self._invalidate()
        if volume_changed:
            self._clear_sinus_cache()
            self._clear_points()
            self._reset_fields()
        elif not active:
            # Keep the seed and crest for workflow gates in subsequent steps.
            for node in self._points.values():
                if node.GetScene() is not None:
                    node.SetDisplayVisibility(False)
        if active and not self._active:
            self._close_observer = self._scene.AddObserver(self._scene.StartCloseEvent, self._on_scene_close)
            for name in ("ImageDataModifiedEvent", "TransformModifiedEvent"):
                event = getattr(volume, name, None)
                if event is not None:
                    self._observers.append((volume, volume.AddObserver(event, self._on_volume_modified)))
            for kind, node in self._points.items():
                if node.GetScene() is not None:
                    self._watch_point(node)
                    node.SetDisplayVisibility(kind != "direction" or not self._draft_collapsed())
            self._active = True
        if volume_changed or implant_key != self._implant_key:
            self._coronal_offset.clear()
            self._invalidate()
        self._volume, self._implant_key = volume, implant_key
        self._seed_button.setEnabled(active)
        self._run.setEnabled(active)
        self._site_button.setEnabled(active)
        self._lift.setEnabled(active and implant is not None)
        self._graft.setEnabled(active and implant is not None)
        if hasattr(self._draft, "setEnabled"):
            self._draft.setEnabled(active)
        if volume is None:
            self._status.setText("Nạp ảnh CBCT để chọn vùng xoang.")

    def dispose(self) -> None:
        """Detach scene observers and remove the panel’s own MRML nodes."""
        self._disposed = True
        self._clear_sinus_cache()
        self._detach()
        self._clear_points()
        self._invalidate()

    def _place_point(self, kind: str) -> None:
        import slicer

        self.refresh()
        if not self._active:
            return
        node = self._points.get(kind)
        if node is None or node.GetScene() is None:
            names = {"seed": "ImplantVN • Hạt giống xoang", "site": "ImplantVN • Điểm mào xương",
                     "direction": "ImplantVN • Hướng ghép sống hàm"}
            node = sinus_step.create_point_node(names[kind])
            self._watch_point(node)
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

    def _draft_lift(self, implant: Any) -> sinus_step.LiftDraft:
        if implant is None:
            raise ValueError("Cần vị trí implant.")
        if self._approach.currentIndex not in (1, 2):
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
        if any(present):
            if not all(present):
                raise ValueError("Cần đủ khoảng lùi, GV khí và GV xương xốp để khảo sát mào xương.")
            spec = sinus_step.with_ridge_probe(
                spec, self._preset.ridge_config, coronal_offset_mm=self._number(self._coronal_offset),
                air_gv=self._number(self._air_gv), cancellous_gv=self._number(self._cancellous_gv),
            )
        return sinus_step.LiftDraft(spec, self._number(self._membrane))

    def run(self, *, simulate: bool = False) -> None:
        self.refresh()
        self._invalidate()
        if not self._active:
            return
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
            site = None if simulate else sinus_step.point_node_to_lps(self._points.get("site"))
            implant = self._implant() if site is None else None
            lift_spec = self._draft_lift(implant) if simulate else None
            volume = sinus_step.volume_from_mrml(self._volume)
            result = sinus_step.run_sinus_step(
                volume, seed_lps=seed, preset=preset, site_lps=site, implant=implant, lift_spec=lift_spec,
            )
            self._preview = sinus_step.create_sinus_preview(result)
            if simulate and result.lift is not None and result.lift_graft is not None:
                self._lift_preview = sinus_step.create_graft_preview(result.lift.graft_mask, membrane=True)
                self._graft_preview = sinus_step.create_graft_preview(result.lift_graft.graft_mask)
            self.result = result
            self._accepted_sinus = (
                sinus_step.accepted_sinus_labelmap(result),
                tuple(float(c) for c in seed),
                self._volume,
            )
            self._sinus_stale = None
            self._notify_sinus_change()
            axis = "Đo từ mào xương tới hạt giống" if site is not None else "Đo theo trục implant"
            self._status.setText("\n".join(([axis] if site or implant else []) + result.display_lines()))
        except (SinusError, FrameError, GeometryError, RuntimeError, ValueError, ArithmeticError) as exc:
            # Wave20 R2 (P2-1): a failed re-run must not keep serving the previous run's mask.
            self._mark_sinus_stale("Lần chạy lại phân đoạn xoang gần nhất lỗi: chạy lại thành công ở Bước 3.")
            self._invalidate()
            self._status.setText(_sanitize_status(f"{sinus_step.UNKNOWN_RBH}\nBLOCKED • {exc}"))

    def run_graft(self) -> None:
        self.refresh()
        self._invalidate()
        if not self._active:
            return
        try:
            direction = sinus_step.point_node_to_lps(self._points.get("direction"))
            bone = self._get_bone() if self._get_bone else None
            result = sinus_step.plan_ridge_graft(
                sinus_step.volume_from_mrml(self._volume), bone, self._implant(), direction,
                height_mm=self._number(self._graft_height), thickness_mm=self._number(self._graft_thickness),
                angle_deg=self._number(self._graft_angle),
            )
            self._graft_preview = sinus_step.create_graft_preview(result.graft_mask)
            self.graft_result = result
            self._status.setText("\n".join(result.display_lines()))
        except (SinusError, FrameError, GeometryError, GraftRegionError, RuntimeError, ValueError, ArithmeticError) as exc:
            self._invalidate()
            self._status.setText(_sanitize_status(f"Ghép sống hàm BLOCKED • {exc}"))


def attach_sinus_panel(
    layout: Any,
    get_volume_node: Callable[[], Any],
    get_implant: Callable[[], Any] | None = None,
    *,
    preset_path: Path = sinus_step.DEFAULT_PRESET,
    get_bone: Callable[[], LabelMap | None] | None = None,
    is_active: Callable[[], bool] | None = None,
) -> SinusPanel:
    """Attach a panel to a Qt layout; keep the instance for refresh and disposal."""
    panel = SinusPanel(get_volume_node, get_implant, preset_path=preset_path,
                       get_bone=get_bone, is_active=is_active)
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

    def get_bone() -> LabelMap | None:
        bundle = session.demo_bundle
        if bundle is None:
            return None
        masks = getattr(bundle, "masks", None)
        if not isinstance(masks, Mapping):
            return None
        if session.is_real_case():
            key = "mandible" if bundle.pathway == "mandible" else "maxilla_skull"
            data = masks.get(key)
            return None if data is None else LabelMap(data, bundle.volume_affine_lps)
        mask = masks.get("bone")
        return None if mask is None else LabelMap(mask.data, mask.affine_ijk_to_lps)

    def _is_active() -> bool:
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        step_avail = getattr(session, "step_available", None)
        return (
            session.current_step == 3
            and getattr(layers, "mode", None) == "clinician"
            and getattr(gate, "is_intake_blocked", None) is False
            and (not callable(step_avail) or step_avail(3) is True)
        )

    panel = attach_sinus_panel(layout, get_volume_node, get_implant, get_bone=get_bone,
                               is_active=_is_active)
    # Wave20: Step 7/8/9 + export safety gates read the clinician-run sinus mask via the session registry
    # (mirrors CLINICIAN_CANAL_INPUT). Only a real panel exposes the provider.
    inputs = getattr(session, "real_inputs", None)
    provider = getattr(panel, "clinician_sinus_mask", None)
    if isinstance(inputs, dict) and callable(provider):
        from ..logic.implant_edit import CLINICIAN_SINUS_INPUT, sync_clinician_sinus

        inputs[CLINICIAN_SINUS_INPUT] = provider
        if isinstance(panel, SinusPanel):
            # Wave20 R2 (P1): run / seed move / volume change / scene close -> live-sync an open Step 7 editor.
            panel._on_sinus_change = lambda: sync_clinician_sinus(session)
            sync_clinician_sinus(session)
    return panel

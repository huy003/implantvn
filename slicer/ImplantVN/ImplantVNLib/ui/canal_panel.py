"""Slicer Step 3 controls for drawing and editing a mandibular canal."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import math
from typing import Any, Callable, Optional

import numpy as np

from ivn import frames
from ivn.canal import (
    simplify_control_points_bsr,
    AnatomyExtractionError,
    IANCanalResult,
    IANExtractionReport,
    extract_ian_canals_from_mask,
)
from ivn.geom.grid import LabelMap, assert_affine_matches

from ..logic.canal_step import (
    ARTIFACT_ID,
    GEOMETRY_ERRORS,
    STEP_INDEX,
    CanalDraft,
    SlicerCanalScene,
    _check_fov,
    load_canal_preset,
    radius_from_diameter_mm,
    automatic_radius_mm,
)
from ..logic.session_state import CANAL_IDS, CanalSlot, first_free_canal_id, SessionStateError
from ..logic.workflow_gate import is_ai_actor

_DRAFT_LABEL = "Ước lượng (ESTIMATED) · Cần bác sĩ xác nhận trước khi duyệt."
_AI_EXTRACT_BTN_TEXT = "AI tự trích xuất ống thần kinh IAN & vòng lặp trước (Nháp)"
_AI_APPLY_BTN_TEXT = "Áp dụng nháp AI vào điểm điều khiển (chưa duyệt CS-2)"
_AI_CONFIRM_TEXT = "Tôi đã kiểm tra nháp AI trên CBCT trước khi áp dụng"
_AI_DRAFT_HEADER = "BẢN NHÁP AI (draft_ai / ESTIMATED) · Cần bác sĩ xác nhận · CHƯA duyệt CS-2."
# Full-arch clinic CBCT bilateral IAN bboxes exceed 4M voxels (e.g. real_lower ~5.97M);
# cap at 16M to stay fail-closed against oversized/OOM masks.
_CANAL_AI_MAX_BBOX_VOXELS = 16_000_000
_SIDE_LABELS_VI = {"left": "Trái", "right": "Phải", "midline": "Giữa"}


def _sanitize_status(text: str) -> str:
    from .chairside_panel import _sanitize_ui_status_text

    return _sanitize_ui_status_text(text)


def _qt_checked(widget: Any) -> bool:
    if widget is None:
        return False
    is_checked = getattr(widget, "isChecked", None)
    if callable(is_checked):
        return bool(is_checked()) is True
    raw = getattr(widget, "checked", False)
    val = raw() if callable(raw) else raw
    return val is True


def _qt_current_index(combo: Any) -> int:
    if combo is None:
        return -1
    raw = getattr(combo, "currentIndex", -1)
    val = raw() if callable(raw) else raw
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        return -1
    return int(val)


def _qt_value_float(spin: Any) -> float:
    raw = getattr(spin, "value", 0.0)
    val = raw() if callable(raw) else raw
    return float(val)


def _qt_count(widget: Any) -> int:
    raw = getattr(widget, "count", 0)
    val = raw() if callable(raw) else raw
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        return 0
    return int(val)


def _qt_current_row(widget: Any) -> int:
    raw = getattr(widget, "currentRow", -1)
    val = raw() if callable(raw) else raw
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        return -1
    return int(val)


def _qt_bool_prop(widget: Any, name: str) -> bool:
    if widget is None:
        return False
    raw = getattr(widget, name, False)
    val = raw() if callable(raw) else raw
    return val is True


def _qt_wrap_safe_button(qt: Any, button: Any, tooltip: str) -> None:
    set_tip = getattr(button, "setToolTip", None)
    if callable(set_tip):
        set_tip(tooltip)
    set_min_w = getattr(button, "setMinimumWidth", None)
    if callable(set_min_w):
        set_min_w(0)
    sp_cls = getattr(qt, "QSizePolicy", None)
    ignored = getattr(sp_cls, "Ignored", None) if sp_cls is not None else None
    fixed = getattr(sp_cls, "Fixed", None) if sp_cls is not None else None
    set_sp = getattr(button, "setSizePolicy", None)
    if ignored is not None and fixed is not None and callable(set_sp):
        set_sp(ignored, fixed)


def _qt_wrap_safe_combo(qt: Any, combo: Any, tooltip: str = "") -> None:
    if tooltip:
        set_tip = getattr(combo, "setToolTip", None)
        if callable(set_tip):
            set_tip(tooltip)
    set_min_w = getattr(combo, "setMinimumWidth", None)
    if callable(set_min_w):
        set_min_w(0)
    sp_cls = getattr(qt, "QSizePolicy", None)
    ignored = getattr(sp_cls, "Ignored", None) if sp_cls is not None else None
    fixed = getattr(sp_cls, "Fixed", None) if sp_cls is not None else None
    set_sp = getattr(combo, "setSizePolicy", None)
    if ignored is not None and fixed is not None and callable(set_sp):
        set_sp(ignored, fixed)
    adj_cls = getattr(type(combo), "AdjustToMinimumContentsLengthWithIcon", None)
    if adj_cls is None:
        cb_cls = getattr(qt, "QComboBox", None)
        adj_cls = getattr(cb_cls, "AdjustToMinimumContentsLengthWithIcon", None) if cb_cls is not None else None
    set_adj = getattr(combo, "setSizeAdjustPolicy", None)
    if adj_cls is not None and callable(set_adj):
        set_adj(adj_cls)


def _make_collapsible_section(qt: Any, title: str, *, collapsed: bool = True) -> Any:
    ctk_cls = None
    try:
        import ctk  # type: ignore
    except ImportError:
        ctk = None
    if ctk is not None:
        ctk_cls = getattr(ctk, "ctkCollapsibleButton", None)
    if ctk_cls is not None:
        box = ctk_cls()
        box.text = title
        _set_section_collapsed(box, collapsed)
        return box
    return qt.QGroupBox(title)


def _set_section_collapsed(box: Any, value: bool) -> None:
    if box is None:
        return
    flag = bool(value)
    if hasattr(box, "collapsed"):
        try:
            box.collapsed = flag
            return
        except (AttributeError, TypeError):
            pass
    setter = getattr(box, "setCollapsed", None)
    if callable(setter):
        setter(flag)


def _qt_set_label_text(label: Any, text: str) -> None:
    if label is not None and hasattr(label, "setText"):
        label.setText(text)


def _qt_set_enabled(widget: Any, flag: bool) -> None:
    if widget is not None and hasattr(widget, "setEnabled"):
        widget.setEnabled(bool(flag))


def _qt_set_checked(widget: Any, flag: bool) -> None:
    if widget is None:
        return
    block = getattr(widget, "blockSignals", None)
    if callable(block):
        block(True)
    try:
        setter = getattr(widget, "setChecked", None)
        if callable(setter):
            setter(bool(flag))
    finally:
        if callable(block):
            block(False)


def _is_real_affine_like(affine: Any) -> bool:
    if affine is None:
        return False
    arr = np.asarray(affine)
    if arr.dtype == np.dtype(bool) or arr.dtype.kind not in "iuf" or np.iscomplexobj(arr):
        return False
    return True


def _unpack_bundle_mask(raw: Any, bundle: Any) -> Optional[tuple[np.ndarray, np.ndarray]]:
    if raw is None:
        return None
    if isinstance(raw, LabelMap):
        return raw.data, raw.affine
    data = getattr(raw, "data", None)
    affine = getattr(raw, "affine_ijk_to_lps", None)
    if isinstance(data, np.ndarray) and _is_real_affine_like(affine):
        return data, np.asarray(affine, dtype=np.float64)
    vol_aff = getattr(bundle, "volume_affine_lps", None)
    if isinstance(raw, np.ndarray) and _is_real_affine_like(vol_aff):
        return raw, np.asarray(vol_aff, dtype=np.float64)
    return None


def _fmt_pt_lps(pt: Optional[tuple[float, float, float]]) -> str:
    if pt is None or len(pt) != 3:
        return "UNKNOWN"
    return f"({pt[0]:.1f}, {pt[1]:.1f}, {pt[2]:.1f}) mm"


def _subsample_centerline_for_ui(
    canal: IANCanalResult,
    max_points: Optional[int] = None,
) -> tuple[list[tuple[float, float, float]], bool]:
    """Protect the actual dense-loop apex, even between exported stations."""
    pts = np.asarray(canal.centerline_lps, dtype=float)
    if len(pts) < 2:
        return list(canal.centerline_lps), False
    keep = []
    if canal.anterior_loop_apex_lps is not None:
        apex = np.asarray(canal.anterior_loop_apex_lps)
        idx = int(np.argmin(np.linalg.norm(pts - apex, axis=1)))
        # Snap sub-micron differences to avoid near-duplicate controls.
        if np.linalg.norm(pts[idx] - apex) >= 1e-3:
            edges = np.diff(pts, axis=0)
            v = apex - pts[:-1]
            edge_sq = np.sum(edges**2, axis=1)
            fraction = np.divide(np.sum(v * edges, axis=1), edge_sq,
                                 out=np.zeros_like(edge_sq), where=edge_sq > 1e-18)
            fraction = np.clip(fraction, 0, 1)
            idx = int(np.argmin(np.linalg.norm(v - fraction[:, None] * edges, axis=1))) + 1
            pts = np.insert(pts, idx, apex, axis=0)
        keep.append(idx)
    reduced = simplify_control_points_bsr(pts, preserve_indices=keep) if len(pts) >= 3 else pts
    # Older callers can request more stations. Never discard an RDP split.
    if max_points is not None and len(reduced) < max_points < len(pts):
        selected = set(map(tuple, reduced))
        indices = [i for i, pt in enumerate(pts) if tuple(pt) in selected]
        while len(indices) < max_points:
            i = int(np.argmax(np.diff(indices)))
            indices.insert(i + 1, (indices[i] + indices[i + 1]) // 2)
        reduced = pts[indices]
    return list(map(tuple, reduced.tolist())), len(reduced) < len(pts)


class _CanalTimer:
    """A queued timeout belongs to just one edit, including session history listeners."""

    def __init__(self, single_shot: Callable[..., None]) -> None:
        self._single_shot = single_shot
        self._callbacks: list = []
        self.generation = 0
        self.pending = False
        self._firing = False

    @property
    def timeout(self) -> "_CanalTimer":
        # ShellSessionAdapter connects once and calls stop() during snapshot playback.
        return self

    def connect(self, callback: Callable[[], None]) -> None:
        self._callbacks.append(callback)

    def start(self, delay: int) -> None:
        self.generation += 1
        generation = self.generation
        self.pending = True
        self._single_shot(delay, lambda: self._fire(generation))

    def stop(self) -> None:
        self.generation += 1
        self.pending = False

    def flush(self) -> None:
        self._fire(self.generation)

    def _fire(self, generation: int) -> None:
        if not self.pending or self._firing or generation != self.generation:
            return
        self._firing = True
        failed = False
        try:
            for callback in self._callbacks:
                if generation != self.generation or not self.pending:
                    break
                callback()
        except BaseException:
            failed = True
            raise
        finally:
            self._firing = False
            if not failed and generation == self.generation:
                self.pending = False


class CanalPanel:
    last_ai_canal_report: Optional[IANExtractionReport] = None
    ai_canal_error: Optional[str] = None
    _ai_canal_choices: tuple[IANCanalResult, ...] = ()
    _ai_bundle_ref: Any = None
    _ai_volume_ref: Any = None
    _ai_box: Any = None
    _ai_extract_button: Any = None
    _ai_side_combo: Any = None
    _ai_status: Any = None
    _ai_confirm_check: Any = None
    _ai_apply_button: Any = None

    def __init__(
        self, session: Any, actor_provider: Callable[[], str], on_change: Optional[Callable[[], None]] = None,
    ) -> None:
        self.session = session
        self._actor_provider = actor_provider
        self._on_change = on_change
        self._bundle: Any = None
        self._volume: Any = None
        self._scene: Optional[SlicerCanalScene] = None
        self._scenes = {}
        self._paths = ()
        self._startup_error = ""
        self._sync_error: Optional[str] = None
        self._measurement_error: Optional[str] = None
        self.clearance_mm: Optional[float] = None
        self.widget: Any = None
        # P1-1: Step 7 reads the clinician canal through the session's input registry.
        inputs = getattr(session, "real_inputs", None)
        if isinstance(inputs, dict):
            from ..logic.implant_edit import CLINICIAN_CANAL_INPUT

            inputs[CLINICIAN_CANAL_INPUT] = self.clinician_canal
        try:
            import qt  # type: ignore
            import slicer  # type: ignore
        except ImportError:
            return
        if getattr(slicer, "mrmlScene", None) is None:
            return
        self._preset = load_canal_preset()
        self._default_radius_mm = self._preset["radius_mm"]
        self._build(qt, slicer)
        self.refresh()

    @property
    def draft(self) -> Optional[CanalDraft]:
        if self._sync_error is not None:
            return None
        return self._scene.draft if self._scene is not None else None

    @property
    def minimum_draft_points(self) -> Optional[int]:
        """Least complete active canal, independent of selection. None means no canal."""
        if self._startup_error or self._sync_error is not None:
            return 0
        scenes = tuple(self._scenes.values()) or ((self._scene,) if self._scene is not None else ())
        return min((len(s.draft.path.points) if s.draft is not None else 0 for s in scenes), default=None)

    def _build(self, qt: Any, slicer: Any) -> None:
        self.widget = qt.QGroupBox("Vẽ / Sửa ống thần kinh hàm dưới")
        layout = qt.QVBoxLayout(self.widget)
        self._status = qt.QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        self._slot_combo = qt.QComboBox()
        self._slot_combo.currentIndexChanged.connect(self._select_index)
        layout.addWidget(self._slot_combo)
        self._add_buttons = []
        for side in ("left", "right"):
            button = qt.QPushButton("Thêm ống " + _SIDE_LABELS_VI[side].lower())
            button.clicked.connect(lambda _checked=False, side=side: self.add_canal(side))
            self._add_buttons.append(button)
            layout.addWidget(button)
        self._lock = qt.QCheckBox("Khóa ống đang chọn")
        self._lock.toggled.connect(self.set_locked)
        layout.addWidget(self._lock)
        self._show_slot = qt.QCheckBox("Hiện ống đang chọn (ẩn vẫn kiểm tra khoảng cách)")
        self._show_slot.toggled.connect(self.set_slot_visible)
        layout.addWidget(self._show_slot)
        self._remove_slot = qt.QPushButton("Xóa ống đang chọn")
        self._remove_slot.clicked.connect(self.remove_canal)
        layout.addWidget(self._remove_slot)

        self._place = slicer.qSlicerMarkupsPlaceWidget()
        self._place.setMRMLScene(slicer.mrmlScene)
        self._place.setButtonsVisible(False)
        self._place.activeMarkupsPlaceModeChanged.connect(self._set_place_checked)
        self._place.setParent(self.widget)
        self._place.hide()

        self._draw = qt.QPushButton("Đặt điểm trên lát cắt")
        self._draw.setCheckable(True)
        self._draw.toggled.connect(self._toggle_placement)
        layout.addWidget(self._draw)
        self._points = qt.QListWidget()
        self._points.setMaximumHeight(120)
        self._points.currentRowChanged.connect(self._sync_selection)
        layout.addWidget(self._points)
        self._insert = qt.QPushButton("Chèn giữa điểm chọn và điểm sau")
        self._insert.clicked.connect(self._insert_point)
        layout.addWidget(self._insert)
        self._delete = qt.QPushButton("Xóa điểm đã chọn")
        self._delete.clicked.connect(self._delete_point)
        layout.addWidget(self._delete)

        form = qt.QFormLayout()
        self._coordinates = []
        for axis, label in enumerate(("L", "P", "S")):
            spin = qt.QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(-1e6, 1e6)
            spin.setSingleStep(0.1)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda value, i=axis: self._edit_coordinate(i, value))
            form.addRow(f"{label} (mm)", spin)
            self._coordinates.append(spin)
        self._radius = qt.QDoubleSpinBox()
        # Internal R in mm remains available to legacy editor integrations.
        if hasattr(self._radius, "setParent"):
            self._radius.setParent(self.widget)
            self._radius.hide()
        self._radius.setDecimals(18)
        low, high = self._preset["diameter_range_mm"]
        self._radius.setRange(low / 2, high / 2)
        self._radius.setSuffix(" mm")
        self._radius.setSingleStep(self._preset["diameter_step_mm"] / 2)
        self._radius.setKeyboardTracking(False)
        self._radius.setValue(self._default_radius_mm)
        self._radius.valueChanged.connect(self._radius_changed)
        self._diameter = qt.QDoubleSpinBox()
        self._diameter.setDecimals(3)
        self._diameter.setRange(*self._preset["diameter_range_mm"])
        self._diameter.setSingleStep(self._preset["diameter_step_mm"])
        self._diameter.setKeyboardTracking(False)
        self._diameter.setValue(2 * self._default_radius_mm)
        self._diameter.valueChanged.connect(self._diameter_changed)
        form.addRow("Đường kính ống (mm)", self._diameter)
        layout.addLayout(form)

        self._timer = _CanalTimer(qt.QTimer.singleShot)
        self._timer.timeout.connect(self._update_draft)

        self._ai_box = _make_collapsible_section(
            qt,
            "Trích xuất AI ống thần kinh IAN (Bản nháp)",
            collapsed=True,
        )
        ai_layout = qt.QVBoxLayout(self._ai_box)
        self._ai_extract_button = qt.QPushButton(_AI_EXTRACT_BTN_TEXT)
        _qt_wrap_safe_button(qt, self._ai_extract_button, _AI_EXTRACT_BTN_TEXT)
        self._ai_extract_button.clicked.connect(lambda _checked=False: self.extract_ai_canal())
        ai_layout.addWidget(self._ai_extract_button)
        self._ai_side_combo = qt.QComboBox()
        _qt_wrap_safe_combo(qt, self._ai_side_combo, "Chọn nhánh ống thần kinh IAN")
        self._ai_side_combo.currentIndexChanged.connect(self._on_ai_side_changed)
        ai_layout.addWidget(self._ai_side_combo)
        self._ai_status = qt.QLabel("")
        self._ai_status.setWordWrap(True)
        plain_fmt = getattr(getattr(qt, "Qt", None), "PlainText", None)
        if plain_fmt is not None and hasattr(self._ai_status, "setTextFormat"):
            self._ai_status.setTextFormat(plain_fmt)
        ai_layout.addWidget(self._ai_status)
        self._ai_confirm_check = qt.QCheckBox(_AI_CONFIRM_TEXT)
        _qt_wrap_safe_button(qt, self._ai_confirm_check, _AI_CONFIRM_TEXT)
        self._ai_confirm_check.toggled.connect(self._sync_ai_controls)
        ai_layout.addWidget(self._ai_confirm_check)
        self._ai_apply_button = qt.QPushButton(_AI_APPLY_BTN_TEXT)
        _qt_wrap_safe_button(qt, self._ai_apply_button, _AI_APPLY_BTN_TEXT)
        self._ai_apply_button.setEnabled(False)
        self._ai_apply_button.clicked.connect(lambda _checked=False: self.apply_ai_canal_draft())
        ai_layout.addWidget(self._ai_apply_button)
        layout.addWidget(self._ai_box)

        self.widget.destroyed.connect(self.dispose)

    def _eligible(self) -> bool:
        return (getattr(self.session.demo_bundle, "pathway", None) in ("mandible", "both")
                and ARTIFACT_ID in self.session.gate.graph.a)

    def _editor_available(self) -> bool:
        return (
            self._eligible() and self._bundle is self.session.demo_bundle
            and self._volume is not None and self._volume.GetScene() is not None
            and self.session.current_step == STEP_INDEX and self.session.step_available(STEP_INDEX)
            and self.session.layers.mode == "clinician"
            and getattr(self.session.gate, "is_intake_blocked", None) is False
        )

    def _can_manage(self) -> bool:
        return self._editor_available() and not is_ai_actor(self._actor_provider())

    def _can_edit(self) -> bool:
        return (self._can_manage() and not getattr(self._scene, "locked", False)
                and getattr(self._scene, "visible", True))

    def _new_scene(self, side, radius, slot_id=None):
        if not hasattr(self, "_scenes"):
            self._scenes = {}
            self._paths = ()
        if slot_id is None:
            slot_id = first_free_canal_id(self._scenes.values())
        scene = SlicerCanalScene(self._volume, self._bundle.volume_affine_lps, radius, self._queue_update)
        scene.slot_id, scene.side, scene.radius_mm, scene.locked = slot_id, side, radius, False
        scene.visible = True
        self._scenes[slot_id] = scene
        self._startup_error = ""
        return scene

    def _set_radius(self, radius):
        for spin, value in ((self._radius, radius), (self._diameter, 2 * radius)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def _activate(self, scene):
        self._scene = scene
        self._set_radius(scene.radius_mm if scene else self._default_radius_mm)
        self._points.blockSignals(True)
        self._points.clear()
        if scene:
            for index in scene.point_indices():
                self._points.addItem(scene.markups.GetNthControlPointLabel(index))
        if _qt_count(self._points):
            self._points.setCurrentRow(0)
        self._points.blockSignals(False)
        _qt_set_checked(self._ai_confirm_check, False)
        self.refresh()

    def _select_index(self, index):
        scenes = list(self._scenes.values())
        if not 0 <= index < len(scenes) or scenes[index] is self._scene:
            return
        self._end_placement()
        self.flush_pending()
        self._activate(scenes[index])

    def _record_slots(self):
        """Structural edits have no Markups event. Record a single CAD snapshot."""
        self.session.gate.record_placement_edit(ARTIFACT_ID, self._actor_provider(), note="Chỉnh danh sách ống.")
        shell = getattr(self._on_change, "__self__", None)
        adapter = getattr(shell, "session_adapter", None)
        if adapter is not None and adapter._canal is self and not adapter.suppressed:
            adapter._live_edit(ARTIFACT_ID, self.cad_inputs())
        self._sync_step7()
        if self._on_change:
            self._on_change()

    def add_canal(self, side: str):
        if not self._can_manage() or side not in ("left", "right") or len(self._scenes) >= len(CANAL_IDS):
            return None
        self._end_placement()
        self.flush_pending()
        scene = self._new_scene(side, self._default_radius_mm)
        self._activate(scene)
        self._record_slots()
        return scene.slot_id

    def remove_canal(self, *_args):
        if not self._can_edit() or self._scene is None:
            return False
        self._end_placement()
        self.flush_pending()
        scene = self._scenes.pop(self._scene.slot_id)
        self._scene = None
        scene.dispose()
        self._timer.stop()
        self._activate(next(iter(self._scenes.values()), None))
        self._record_slots()
        return True

    def set_locked(self, locked: bool):
        if not self._can_manage() or self._scene is None or type(locked) is not bool:
            return False
        self._end_placement()
        self.flush_pending()
        if locked != self._scene.locked:
            self._scene.locked = locked
            self.refresh()
            self._record_slots()
        return True

    def set_slot_visible(self, visible: bool):
        if (not self._can_manage() or self._scene is None or self._scene.locked
                or type(visible) is not bool or self._scene.visible == visible):
            return
        self._end_placement()
        self.flush_pending()
        self._scene.visible = visible
        self.refresh()
        self._record_slots()

    def cad_inputs(self):
        """Store all active slots. Keep the first as a stable legacy projection."""
        rows = []
        scenes = self._scenes.values() if self._scenes else ([self._scene] if self._scene else [])
        for scene in scenes:
            if scene is not self._scene or scene.locked:
                scene.assert_unchanged()
            ras = scene.read_points_ras()
            if not len(ras) and scene.side == "unknown" and not scene.locked:
                continue
            pts = tuple(map(tuple, frames.ras_to_lps_points(ras).tolist())) if len(ras) else ()
            radius = _qt_value_float(self._radius) if scene is self._scene else scene.radius_mm
            rows.append(CanalSlot(scene.slot_id, scene.side, pts, radius, scene.locked, scene.visible))
        return dict(canals=tuple(rows), canal_points_lps=rows[0].points_lps if rows else (),
                    canal_radius_mm=rows[0].radius_mm if rows else None)

    def restore_canals(self, cad, replace_points):
        """Undo/redo and load restore geometry directly, without a second review event."""
        previous = getattr(self._scene, "slot_id", None)
        self._end_placement()
        self.dispose()
        rows = cad.canals
        if not rows and cad.canal_radius_mm is not None:
            rows = (CanalSlot(CANAL_IDS.start, "unknown", cad.canal_points_lps, cad.canal_radius_mm),)
        try:
            for row in rows:
                radius_from_diameter_mm(2 * row.radius_mm, self._preset)
                scene = self._new_scene(row.side, row.radius_mm, row.slot_id)
                replace_points(scene.markups, row.points_lps)
                expected = np.asarray(row.points_lps, dtype=float).reshape(-1, 3)
                if len(expected) and not np.array_equal(scene.read_points_ras(), frames.lps_to_ras_points(expected)):
                    raise SessionStateError("Không khôi phục đủ điểm điều khiển của ống.")
                scene.update(row.radius_mm)
                scene.locked, scene.visible = row.locked, row.visible
            self._timer.stop()
            self._activate(self._scenes.get(previous, next(iter(self._scenes.values()), None)))
        except Exception:
            self.dispose()
            self._startup_error = "Không khôi phục được danh sách ống."
            raise

    def _refresh_slots(self):
        combo = self._slot_combo
        combo.blockSignals(True)
        combo.clear()
        for i, scene in enumerate(self._scenes.values()):
            side = _SIDE_LABELS_VI.get(scene.side, "Chưa chọn bên")
            combo.addItem(f"{scene.slot_id:#x} · {side}" + (" · Khóa" if scene.locked else ""))
            if scene is self._scene:
                combo.setCurrentIndex(i)
        combo.blockSignals(False)
        manage = self._can_manage()
        for button in self._add_buttons:
            button.setEnabled(manage and len(self._scenes) < len(CANAL_IDS))
        self._remove_slot.setEnabled(self._scene is not None and self._can_edit())
        self._lock.setEnabled(manage and self._scene is not None)
        _qt_set_checked(self._lock, getattr(self._scene, "locked", False))
        self._show_slot.setEnabled(manage and self._scene is not None and not self._scene.locked)
        _qt_set_checked(self._show_slot, getattr(self._scene, "visible", False))

    def refresh(self) -> None:
        """Synchronize the panel on shell refresh, including loading another case."""
        if self.widget is None:
            return
        bundle = self.session.demo_bundle
        eligible = self._eligible()
        volume = getattr(self.session.demo_scene, "volume_node", None) if eligible else None
        if bundle is not self._bundle or volume != self._volume:
            self._end_placement()
            self.dispose()
            self._bundle, self._volume = bundle, volume
            self._startup_error = ""
            self._points.clear()
            self._set_radius(self._default_radius_mm)
        self.widget.setVisible(eligible)
        editable = self._can_edit()
        if not editable:
            self._end_placement()
        self._refresh_slots()
        self._diameter.setEnabled(editable and self._scene is not None)
        self._draw.setEnabled(editable)
        self._radius.setEnabled(editable and self._scene is not None)
        self._sync_ai_controls()
        self._sync_selection()
        if self._scene is not None:
            visible = self.session.layers.mode != "patient_consultation" and self.session.step_available(STEP_INDEX)
            self._scene.set_visible(visible, editable=editable)
            for other in self._scenes.values():
                if other is not self._scene:
                    other.set_visible(visible, editable=False)
        self._update_status()

    def _set_place_checked(self, checked: bool) -> None:
        self._draw.blockSignals(True)
        self._draw.setChecked(checked)
        self._draw.setText("Dừng đặt điểm" if checked else "Đặt điểm trên lát cắt")
        self._draw.blockSignals(False)

    def _end_placement(self) -> None:
        if _qt_bool_prop(self._place, "currentNodeActive"):
            self._place.setCurrentNodeActive(False)
        self._place.setCurrentNode(None)
        self._set_place_checked(False)

    def _toggle_placement(self, enabled: bool) -> None:
        if not enabled or not self._can_edit():
            self._end_placement()
            self._update_status()
            return
        if self._scene is None:
            try:
                self._scene = self._new_scene("unknown", _qt_value_float(self._radius))
            except GEOMETRY_ERRORS as exc:
                self._startup_error = str(exc)
                self._end_placement()
                self._update_status()
                self._sync_step7()
                return
            self._startup_error = ""
            self._sync_step7()
        self._scene.set_visible(True, editable=True)
        self._place.setCurrentNode(self._scene.markups)
        self._place.setPlaceModePersistency(True)
        self._place.setPlaceModeEnabled(True)
        self.refresh()

    def _selected_index(self) -> Optional[int]:
        if self._scene is None or not self._can_edit():
            return None
        row = _qt_current_row(self._points)
        indices = self._scene.point_indices()
        return indices[row] if 0 <= row < len(indices) else None

    def _sync_selection(self, *_args: Any) -> None:
        index = self._selected_index()
        selected = index is not None
        self._delete.setEnabled(selected)
        self._insert.setEnabled(selected and _qt_current_row(self._points) + 1 < _qt_count(self._points))
        point = None
        if selected:
            try:
                point = self._scene.point_lps(index)
            except GEOMETRY_ERRORS:
                # An undefined point may still be deleted.
                self._insert.setEnabled(False)
        for axis, spin in enumerate(self._coordinates):
            spin.setEnabled(point is not None)
            spin.blockSignals(True)
            spin.setValue(float(point[axis]) if point is not None else 0.0)
            spin.blockSignals(False)

    def _edit_coordinate(self, axis: int, value: float) -> None:
        index = self._selected_index()
        if index is not None:
            try:
                self._scene.edit_coordinate(index, axis, value)
            except GEOMETRY_ERRORS as exc:
                self._status.setText(str(exc))

    def _insert_point(self, *_args: Any) -> None:
        self._end_placement()
        index = self._selected_index()
        row = _qt_current_row(self._points)
        if index is not None and row + 1 < _qt_count(self._points):
            try:
                self._scene.insert_midpoint(index)
                self._points.setCurrentRow(row + 1)
            except GEOMETRY_ERRORS as exc:
                self._status.setText(str(exc))

    def _delete_point(self, *_args: Any) -> None:
        self._end_placement()
        index = self._selected_index()
        if index is not None:
            self._timer.stop()
            self._scene.markups.RemoveNthControlPoint(index)

    def _diameter_changed(self, value: float) -> None:
        if self._can_edit() and self._scene is not None:
            self._set_radius(radius_from_diameter_mm(value, self._preset))
            self._queue_update()
        elif self._scene is not None:
            self._set_radius(self._scene.radius_mm)

    def _radius_changed(self, value: float) -> None:
        self._diameter_changed(2.0 * value)

    def _queue_update(self, *_args: Any) -> None:
        if self._scene is not None and self._bundle is self.session.demo_bundle and self._eligible():
            self._timer.start(0)

    def _record_partial_history(self) -> None:
        """Keep incomplete points undoable without versioning an anatomy artifact."""
        # The shell binds its refresh callback before constructing the session adapter.
        shell = getattr(self._on_change, "__self__", None)
        adapter = getattr(shell, "session_adapter", None)
        if (adapter is None or adapter._canal is not self or adapter.suppressed
                or getattr(adapter.panel._bound, "gate", None) is not self.session.gate
                or not adapter.can_edit()
                or getattr(self.session.gate, "is_intake_blocked", None) is not False
                or is_ai_actor(self._actor_provider())):
            return
        rad_val = _qt_value_float(self._radius)
        if not math.isfinite(rad_val) or rad_val <= 0:
            return
        try:
            inputs = adapter._canal_inputs()
        except GEOMETRY_ERRORS:
            return  # Out-of-FOV or undefined points cannot enter CAD history.
        # Otherwise the adapter's next sync would treat the already displayed
        # points as a new command and invalidate downstream review via the stack.
        current = adapter.panel.current_cad
        if (not inputs.get("canal_points_lps")
                and not current.canal_points_lps and current.canal_radius_mm is None):
            return  # AUDIT-V239 P2-1: empty 0-point scene must not push a no-op undo entry.
        target = replace(current, **inputs)
        if target != current:
            adapter.panel.record_edit(target, applied=True)

    def _invalidate_step7_on_fault(self, error: str) -> None:
        editor = getattr(self.session, "plan_edit", None)
        if editor is not None and not getattr(editor, "preview_only", True) and hasattr(editor, "set_clinician_canal"):
            editor.set_clinician_canal(None, error)

    def _update_draft(self) -> None:
        if self._scene is None:
            return
        timer = getattr(self, "_timer", None)
        if (self._bundle is not self.session.demo_bundle or not self._eligible()
                or self._volume != getattr(self.session.demo_scene, "volume_node", None)):
            if timer is not None and timer.pending and not getattr(timer, "_firing", False):
                timer.stop()
            self._sync_error = None
            self.refresh()
            return
        had_fault = self._sync_error is not None
        prev_inputs = getattr(self._scene, "_inputs", None)
        try:
            for other in self._scenes.values():
                if other is not self._scene or not other.visible:
                    other.assert_unchanged()
            changed = self._scene.update(_qt_value_float(self._radius))
            if self._scene.draft is None:
                if changed:
                    self._version_invalid_change()
                self._record_partial_history()
            elif changed:
                gate = self.session.gate
                actor = self._actor_provider()
                if is_ai_actor(actor):
                    gate.mark_ai_regenerated(ARTIFACT_ID)
                else:
                    gate.record_placement_edit(ARTIFACT_ID, actor, note="Chỉnh bản nháp ống thần kinh.")
        except Exception as exc:  # noqa: BLE001 - keep pending/fault so transient MRML errors fail closed
            self._scene._inputs = prev_inputs
            self._sync_error = f"không đồng bộ được ống thần kinh ({type(exc).__name__}: {exc})"
            self._invalidate_step7_on_fault(self._sync_error)
            raise
        self._sync_error = None
        if timer is not None and timer.pending and not getattr(timer, "_firing", False):
            timer.stop()  # synchronous flush before Save / Undo / Redo after successful update
        if not changed:
            if had_fault:
                self._sync_step7()
                self.refresh()
            if self._scene.error:
                self._sync_selection()
            return

        # update() also reports rejected edits. Keep the editor in sync for correction.
        self._sync_step7()

        current_row = _qt_current_row(self._points)
        self._points.blockSignals(True)
        self._points.clear()
        markups = self._scene.markups
        for number, index in enumerate(self._scene.point_indices(), 1):
            self._points.addItem(f"{number} · {markups.GetNthControlPointLabel(index)}")
        self._points.setCurrentRow(min(max(0, current_row), _qt_count(self._points) - 1))
        self._points.blockSignals(False)
        self.refresh()
        if self._on_change is not None:
            self._on_change()

    def _canal_was_approved(self) -> bool:
        """True once anatomy_canal left the never-approved draft states (ReviewGraph state + log)."""
        graph = self.session.gate.graph
        art = graph.a.get(ARTIFACT_ID)
        if art is None:
            return False
        if art.state not in ("draft_ai", "edited_by_clinician"):
            return True  # approved / under_review / rejected / superseded
        return any(event.get("artifact") == ARTIFACT_ID and event.get("to") == "approved"
                   for event in graph.log)

    def _version_invalid_change(self) -> None:
        """P1-2: an invalid edit of a once-approved canal is still a content change.

        V2-39 keeps never-approved 0/1-point drafts unversioned. After approval every
        geometry change versions anatomy_canal and supersedes all downstream review,
        including approved_plan, so export closes until the chain is reviewed again.
        """
        if not self._canal_was_approved():
            return
        gate = self.session.gate
        actor = self._actor_provider()
        if is_ai_actor(actor):
            gate.mark_ai_regenerated(ARTIFACT_ID)
        else:
            # Directly on ReviewGraph: invalidation must not be blocked by the intake lock.
            gate.graph.new_version(ARTIFACT_ID, by=str(actor).strip(), state="edited_by_clinician")

    def flush_pending(self) -> None:
        """Flush a queued 0 ms canal edit (or retry after a prior sync fault) synchronously."""
        timer = getattr(self, "_timer", None)
        if timer is not None and timer.pending:
            timer.flush()
        elif self._sync_error is not None and self._scene is not None:
            self._update_draft()

    def clinician_canal(self) -> Any:
        """Return one path, an identity-stable tuple of paths, an error, or None.

        Visibility and selection do not exclude any active path from Step 7.
        """
        if self._bundle is not self.session.demo_bundle or not self._eligible():
            return None
        if self._startup_error:
            return f"không khởi tạo được trình vẽ ống thần kinh: {self._startup_error}"
        if self._scene is None:
            return None
        self.flush_pending()
        if self._sync_error is not None:
            return self._sync_error
        if self._scene is None or self._bundle is not self.session.demo_bundle or not self._eligible():
            return None
        if self._scenes:
            paths = []
            for scene in self._scenes.values():
                # Recheck protected geometry even if an external MRML change
                # did not deliver a markup event before Step 7 read the path.
                if scene.locked or not scene.visible or scene is not self._scene:
                    scene.assert_unchanged()
                if scene.draft is None:
                    if scene.side == "unknown" and not scene.point_indices():
                        continue
                    return scene.error or "Cần ít nhất hai điểm cho từng ống."
                paths.append(scene.draft.path)
            # Shell approval checks identity between reads. Selection is not an edit.
            if len(paths) != len(self._paths) or any(a is not b for a, b in zip(paths, self._paths)):
                self._paths = tuple(paths)
            return self._paths if len(paths) > 1 else (paths[0] if paths else None)
        if self._scene.draft is not None:
            return self._scene.draft.path
        if not len(self._scene.point_indices()):
            return None  # nothing drawn: Step 7 keeps the AI mask
        return self._scene.error or "Cần ít nhất hai điểm điều khiển theo thứ tự dọc ống."

    def _sync_step7(self) -> None:
        from ..logic.implant_edit import sync_clinician_canal

        sync_clinician_canal(self.session)

    def _update_status(self) -> None:
        self.clearance_mm = None
        self._measurement_error = None
        error = self._startup_error or self._sync_error or (self._scene.error if self._scene is not None else None)
        if len(self._scenes) > 1 and any(scene.draft is None for scene in self._scenes.values()):
            text = "UNKNOWN · Cần hoàn tất mọi ống đang hoạt động."
            self._status.setText(f"{text} {error}" if error else text)
        elif error:
            self._status.setText(f"Chưa đo được · {error}")
        elif self.draft is None:
            text = "Đặt điểm theo thứ tự dọc ống. Kéo điểm trong các khung nhìn để chỉnh vị trí."
            if is_ai_actor(self._actor_provider()):
                text = "Nhập mã bác sĩ để vẽ / sửa ống thần kinh."
            self._status.setText(text)
        else:
            editor = self.session.plan_edit
            if self.session.is_real_case():
                implant = self.session.current_real_pose()
            else:
                implant = editor.current_pose if editor is not None else getattr(self._bundle, "selected_implant", None)
            try:
                scenes = tuple(self._scenes.values()) or (self._scene,)
                gaps = [scene.draft.implant_gap_mm(implant) for scene in scenes]
                self.clearance_mm = None if None in gaps else min(gaps)
                gap = "Chưa có implant để đo khoảng cách."
                if self.clearance_mm is not None:
                    gap = (f"Cận dưới khoảng cách từ mọi ống đến implant {self.clearance_mm:.3f} mm "
                           "(chưa trừ sai số của ca).")
            except GEOMETRY_ERRORS as exc:
                gap = f"Chưa đo được khoảng cách đến implant · {exc}"
                self._measurement_error = gap
            self._status.setText(f"{_DRAFT_LABEL}\n{gap}")

    def approval_blocker(self) -> Optional[str]:
        """Reason to block Step 3 approval when a manual draft has invalid geometry."""
        self.refresh()
        if self._scene is not None:
            try:
                if self._timer.pending:
                    self._timer.flush()
                else:
                    self._update_draft()
            except Exception as exc:  # noqa: BLE001 - fail closed on MRML read fault
                return self._sync_error or f"Không đọc được ống thần kinh ({type(exc).__name__}): không duyệt"
            if self._sync_error is not None:
                return self._sync_error
            for scene in self._scenes.values():
                if scene.draft is None:
                    return scene.error or "Cần ít nhất hai điểm cho từng ống."
            if self._scene is not None and self.draft is None:
                return self._scene.error or "Cần ít nhất hai điểm điều khiển theo thứ tự dọc ống."
        return self._startup_error or self._measurement_error

    def dispose(self, *_args: Any) -> None:
        if self.widget is not None:
            self._timer.stop()
        self._sync_error = None
        self._startup_error = ""
        self.clearance_mm = None
        self._measurement_error = None
        scenes = list(self._scenes.values())
        if self._scene is not None and self._scene not in scenes:
            scenes.append(self._scene)
        self._scenes.clear()
        self._paths = ()
        self._scene = None
        for scene in scenes:
            scene.dispose()
        self._clear_ai_canal_draft()
        _set_section_collapsed(self._ai_box, True)

    def _clear_ai_canal_draft(self, status_text: str = "") -> None:
        self.last_ai_canal_report = None
        self.ai_canal_error = None
        self._ai_canal_choices = ()
        self._ai_bundle_ref = None
        self._ai_volume_ref = None
        combo = self._ai_side_combo
        if combo is not None:
            block = getattr(combo, "blockSignals", None)
            if callable(block):
                block(True)
            try:
                if hasattr(combo, "clear"):
                    combo.clear()
            finally:
                if callable(block):
                    block(False)
        _qt_set_checked(self._ai_confirm_check, False)
        _qt_set_label_text(self._ai_status, _sanitize_status(status_text))
        self._sync_ai_controls()

    def _selected_ai_canal(self) -> Optional[IANCanalResult]:
        choices = self._ai_canal_choices
        if not choices or self.last_ai_canal_report is None:
            return None
        if self._ai_side_combo is None:
            return choices[0]
        idx = _qt_current_index(self._ai_side_combo)
        if 0 <= idx < len(choices):
            return choices[idx]
        return None

    def _ai_draft_matches_live_case(self) -> bool:
        return (
            self.last_ai_canal_report is not None
            and self._ai_bundle_ref is self.session.demo_bundle
            and self._ai_volume_ref == getattr(self.session.demo_scene, "volume_node", None)
            and self._selected_ai_canal() is not None
        )

    def _ai_target(self, side: str) -> Optional[SlicerCanalScene]:
        """Resolve by side before allocating a BP!140a8dda0 slot. None requests a new slot."""
        matches = [scene for scene in self._scenes.values() if scene.side == side]
        if len(matches) > 1:
            raise SessionStateError("Có nhiều ống cùng bên, không thể tự chọn ống để ghi đè.")
        if matches:
            target = matches[0]
            if target.locked or not target.visible:
                raise SessionStateError("Ống bên đã chọn đang khóa hoặc ẩn.")
            return target
        if getattr(self._scene, "side", "unknown") == "unknown" and self._can_edit():
            return self._scene
        if len(self._scenes) >= len(CANAL_IDS):
            raise SessionStateError("Không còn ô trống cho ống mới.")
        return None

    def _sync_ai_controls(self, *_args: Any) -> None:
        manage = self._can_manage()
        has_draft = self._ai_draft_matches_live_case()
        can_apply = manage and has_draft
        if can_apply:
            try:
                self._ai_target(self._selected_ai_canal().side)
            except SessionStateError:
                can_apply = False
        if not can_apply:
            _qt_set_checked(self._ai_confirm_check, False)
        _qt_set_enabled(self._ai_extract_button, manage)
        _qt_set_enabled(self._ai_side_combo, manage and has_draft)
        _qt_set_enabled(self._ai_confirm_check, can_apply)
        _qt_set_enabled(
            self._ai_apply_button,
            can_apply and _qt_checked(self._ai_confirm_check),
        )

    def _on_ai_side_changed(self, *_args: Any) -> None:
        _qt_set_checked(self._ai_confirm_check, False)
        if self.last_ai_canal_report is not None:
            _qt_set_label_text(
                self._ai_status,
                self._format_ai_canal_status(self.last_ai_canal_report, self._selected_ai_canal()),
            )
        self._sync_ai_controls()

    def _format_ai_canal_status(
        self,
        report: IANExtractionReport,
        selected: Optional[IANCanalResult],
    ) -> str:
        lines = [
            _AI_DRAFT_HEADER,
            f"Trích xuất: {len(report.canals)} nhánh · loại {report.rejected_components} đảo nhỏ "
            f"({report.rejected_voxels} voxel).",
            f"Khe gián đoạn nội bộ: Trái {report.left_interior_gap_mm:.2f} mm · "
            f"Phải {report.right_interior_gap_mm:.2f} mm.",
            "Độ tin cậy AI: CHƯA HIỆU CHUẨN (UNKNOWN · bản nháp hình học từ mask, "
            "không có xác suất lâm sàng).",
        ]
        lo, hi = self._preset["unmeasured_loop_warning_mm"]
        lines.append(f"Đo lại đường kính và quai trước trên CBCT. Khi đã đo, biên ≥ "
                     f"{self._preset['anterior_loop_safety_margin_mm']:g} mm. Nếu chưa rõ quai, "
                     f"cảnh báo vùng ≥ {lo:g}–{hi:g} mm phía gần lỗ cằm.")
        if selected is not None:
            side_vi = _SIDE_LABELS_VI.get(selected.side, selected.side)
            radii = [float(r) for r in selected.radii_mm]
            mid_pt = (
                selected.centerline_lps[len(selected.centerline_lps) // 2]
                if selected.centerline_lps
                else None
            )
            lines.append(
                f"Nhánh chọn: {side_vi} ({selected.side}) · {selected.voxel_count} voxel · "
                f"{len(selected.centerline_lps)} điểm tâm · dài {selected.total_length_mm:.2f} mm."
            )
            if radii and all(math.isfinite(r) for r in radii):
                diams = [2.0 * r for r in radii]
                d_min, d_med, d_max = min(diams), float(np.median(diams)), max(diams)
                r_med = float(np.median(radii))
                lines.append(
                    f"Đường kính: {d_min:.2f}–{d_max:.2f} mm (trung vị {d_med:.2f} mm · "
                    f"bán kính trung vị {r_med:.2f} mm; tham khảo BSR {2.0 * selected.bsr_observed_radius_mm:.2f} mm)."
                )
            else:
                lines.append("Đường kính: UNKNOWN (thiếu dữ liệu bán kính hợp lệ).")
            lines.append(
                f"Tâm (LPS): sau {_fmt_pt_lps(selected.posterior_foramen_lps)} → "
                f"giữa {_fmt_pt_lps(mid_pt)} → lỗ cằm {_fmt_pt_lps(selected.mental_foramen_lps)}."
            )
            if selected.anterior_loop_present:
                lines.append(
                    f"Vòng lặp trước: CÓ ({selected.anterior_loop_length_mm:.2f} mm "
                    f"≥ ngưỡng {report.anterior_loop_threshold_mm:.1f} mm) · "
                    f"Đỉnh: {_fmt_pt_lps(selected.anterior_loop_apex_lps)}."
                )
            else:
                lines.append(
                    f"Vòng lặp trước: Chưa vượt ngưỡng {report.anterior_loop_threshold_mm:.1f} mm "
                    f"(đo {selected.anterior_loop_length_mm:.2f} mm) · "
                    f"Đỉnh: {_fmt_pt_lps(selected.anterior_loop_apex_lps)}."
                )
            lines.append(
                f"Tham chiếu: lề an toàn {selected.safety_margin_ref_mm:.1f} mm · "
                f"sai số inward p95 OSS {selected.inward_p95_ref_mm:.2f} mm."
            )
        else:
            lines.append("Nhánh chọn: UNKNOWN (chưa có dữ liệu nhánh ống thần kinh).")

        combined_warnings: list[str] = list(report.warnings)
        if selected is not None:
            combined_warnings.extend(selected.warnings)
        dedup_warnings = list(dict.fromkeys(w for w in combined_warnings if str(w).strip()))
        if dedup_warnings:
            lines.append("Cảnh báo:")
            for warning in dedup_warnings:
                lines.append(f"• {warning}")
            if selected is not None and not selected.warnings:
                lines.append(
                    "Nhánh đang chọn chưa có cảnh báo hình học tự động — UNKNOWN lâm sàng "
                    "(bắt buộc bác sĩ tự kiểm trên lát cắt CBCT)."
                )
        else:
            lines.append(
                "Cảnh báo: Không có cảnh báo hình học tự động — UNKNOWN lâm sàng "
                "(bắt buộc bác sĩ tự kiểm trên lát cắt CBCT trước khi áp dụng/duyệt)."
            )
        lines.append("Tích xác nhận và bấm Áp dụng để chép vào điểm điều khiển (KHÔNG tự duyệt CS-2).")
        return _sanitize_status("\n".join(lines))

    def _canal_masks_from_bundle(self) -> tuple[Optional[tuple[np.ndarray, np.ndarray]], Optional[np.ndarray]]:
        bundle = self.session.demo_bundle
        masks = getattr(bundle, "masks", None)
        if not isinstance(masks, Mapping):
            return None, None
        canal_pair = _unpack_bundle_mask(masks.get("mandibular_canal"), bundle)
        if canal_pair is None:
            return None, None
        canal_data, canal_aff = canal_pair
        vol_aff = getattr(bundle, "volume_affine_lps", None)
        if vol_aff is not None:
            assert_affine_matches(canal_aff, vol_aff, "mandibular_canal")
        mand_raw = masks.get("mandible")
        if mand_raw is None:
            mand_raw = masks.get("bone")
        mand_data: Optional[np.ndarray] = None
        if mand_raw is not None:
            mand_pair = _unpack_bundle_mask(mand_raw, bundle)
            if mand_pair is None:
                raise AnatomyExtractionError("mandible_mask không hợp lệ để xác định đường giữa.")
            mand_arr, mand_aff = mand_pair
            assert_affine_matches(mand_aff, canal_aff, "mandible_mask")
            mand_data = mand_arr
        return (canal_data, canal_aff), mand_data

    def extract_ai_canal(self) -> Optional[IANExtractionReport]:
        """Run draft IAN canal & anterior-loop extraction from the case mask (NEVER auto-approves CS-2)."""
        self.refresh()
        self._clear_ai_canal_draft()
        if not self._can_manage():
            msg = "BLOCKED · Cần chế độ bác sĩ (Bước 3) và mã bác sĩ để chạy trích xuất AI."
            if is_ai_actor(self._actor_provider()):
                msg = "BLOCKED · Tác nhân AI không được phép tự chạy/áp dụng trích xuất lâm sàng."
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, _sanitize_status(msg))
            self._sync_ai_controls()
            return None
        try:
            canal_pair, mand_data = self._canal_masks_from_bundle()
            if canal_pair is None:
                msg = (
                    "UNKNOWN · Không tìm thấy mặt nạ ống thần kinh hàm dưới (mandibular_canal) "
                    "trong ca hiện tại để AI trích xuất."
                )
                self.ai_canal_error = msg
                _qt_set_label_text(self._ai_status, _sanitize_status(msg))
                self._sync_ai_controls()
                return None
            canal_data, canal_aff = canal_pair
            report = extract_ian_canals_from_mask(
                canal_data,
                canal_aff,
                mandible_mask=mand_data,
                max_bbox_voxels=_CANAL_AI_MAX_BBOX_VOXELS,
            )
        except (AnatomyExtractionError, *GEOMETRY_ERRORS, ValueError, RuntimeError, TypeError) as exc:
            msg = _sanitize_status(f"BLOCKED · Không trích xuất được ống thần kinh IAN: {exc}")
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, msg)
            self._sync_ai_controls()
            return None

        self.last_ai_canal_report = report
        self.ai_canal_error = None
        self._ai_canal_choices = tuple(report.canals)
        self._ai_bundle_ref = self.session.demo_bundle
        self._ai_volume_ref = getattr(self.session.demo_scene, "volume_node", None)

        combo = self._ai_side_combo
        if combo is not None:
            block = getattr(combo, "blockSignals", None)
            if callable(block):
                block(True)
            try:
                if hasattr(combo, "clear"):
                    combo.clear()
                add_item = getattr(combo, "addItem", None)
                if callable(add_item):
                    for idx, canal in enumerate(self._ai_canal_choices, 1):
                        side_vi = _SIDE_LABELS_VI.get(canal.side, canal.side)
                        loop_tag = "có quai trước" if canal.anterior_loop_present else "không vượt ngưỡng quai"
                        add_item(
                            f"{idx}. {side_vi} ({canal.side}) · {canal.total_length_mm:.1f} mm · {loop_tag}"
                        )
                if hasattr(combo, "setCurrentIndex") and self._ai_canal_choices:
                    combo.setCurrentIndex(0)
            finally:
                if callable(block):
                    block(False)

        _qt_set_checked(self._ai_confirm_check, False)
        _qt_set_label_text(
            self._ai_status,
            self._format_ai_canal_status(report, self._selected_ai_canal()),
        )
        self._sync_ai_controls()
        return report

    def apply_ai_canal_draft(self) -> bool:
        """Apply clinician-confirmed AI canal draft into editable markups (still unapproved, never CS-2 pass)."""
        if not self._can_manage():
            msg = "BLOCKED · Cần chế độ bác sĩ (Bước 3) và mã bác sĩ để áp dụng nháp AI."
            if is_ai_actor(self._actor_provider()):
                msg = "BLOCKED · Tác nhân AI không được phép tự áp dụng trích xuất lâm sàng."
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, _sanitize_status(msg))
            self._sync_ai_controls()
            return False
        if not self._ai_draft_matches_live_case():
            msg = "UNKNOWN · Chưa có nháp AI hợp lệ cho ca hiện tại. Hãy chạy trích xuất AI trước."
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, _sanitize_status(msg))
            self._sync_ai_controls()
            return False
        if not _qt_checked(self._ai_confirm_check):
            msg = "BLOCKED · Cần tích xác nhận đã xem xét nháp AI trên CBCT trước khi áp dụng."
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, _sanitize_status(msg))
            self._sync_ai_controls()
            return False

        selected = self._selected_ai_canal()
        report = self.last_ai_canal_report
        if selected is None or report is None:
            msg = "UNKNOWN · Chưa có nhánh nháp AI được chọn cho ca hiện tại."
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, _sanitize_status(msg))
            self._sync_ai_controls()
            return False

        try:
            pts_lps, was_subsampled = _subsample_centerline_for_ui(selected)
        except (ValueError, *GEOMETRY_ERRORS) as exc:
            self.ai_canal_error = _sanitize_status(f"BLOCKED · RDP: {exc}")
            _qt_set_label_text(self._ai_status, self.ai_canal_error)
            return False
        if len(pts_lps) < 2:
            msg = "BLOCKED · Nháp AI có ít hơn 2 điểm tâm, không thể áp dụng."
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, _sanitize_status(msg))
            return False

        try:
            pts_lps_arr = np.asarray(pts_lps, dtype=np.float64)
            if pts_lps_arr.ndim != 2 or pts_lps_arr.shape[1] != 3 or not np.all(np.isfinite(pts_lps_arr)):
                raise AnatomyExtractionError("tọa độ tâm ống thần kinh AI không hữu hạn.")
            med_radius = automatic_radius_mm(selected.radii_mm, self._preset)
            img_data = self._volume.GetImageData() if self._volume is not None else None
            if img_data is not None and hasattr(img_data, "GetExtent"):
                _check_fov(pts_lps_arr, self._bundle.volume_affine_lps, img_data.GetExtent())
            pts_ras_arr = frames.lps_to_ras_points(pts_lps_arr)
            if not np.all(np.isfinite(pts_ras_arr)):
                raise AnatomyExtractionError("tọa độ chuyển đổi sang RAS không hữu hạn.")
        except (AnatomyExtractionError, *GEOMETRY_ERRORS, ValueError, RuntimeError) as exc:
            msg = _sanitize_status(f"BLOCKED · Không áp dụng được nháp AI: {exc}")
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, msg)
            return False

        self._end_placement()
        self.flush_pending()
        previous = self._scene
        try:
            target = self._ai_target(selected.side)
            created = target is None
            if created:
                self._scene = self._new_scene(selected.side, med_radius)
            elif target is not previous:
                self._activate(target)
        except (SessionStateError, *GEOMETRY_ERRORS) as exc:
            self.ai_canal_error = _sanitize_status(f"BLOCKED · Không áp dụng được ống: {exc}")
            _qt_set_label_text(self._ai_status, self.ai_canal_error)
            return False
        previous_side = getattr(self._scene, "side", "unknown")
        markups = self._scene.markups
        if not (hasattr(markups, "RemoveAllControlPoints") and hasattr(markups, "AddControlPointWorld")):
            if created:
                self._scenes.pop(self._scene.slot_id).dispose()
            if self._scene is not previous:
                self._activate(previous)
            msg = "BLOCKED · Node điểm điều khiển thiếu API nạp hàng loạt nháp AI."
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, msg)
            return False

        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.stop()

        snapshot: list[tuple[list[float], str]] = []
        if hasattr(markups, "GetNumberOfControlPoints") and hasattr(markups, "GetNthControlPointPositionWorld"):
            n_old = int(markups.GetNumberOfControlPoints())
            for idx in range(n_old):
                buf = [math.nan, math.nan, math.nan]
                if markups.GetNthControlPointPositionWorld(idx, buf) and np.isfinite(buf).all():
                    lbl = markups.GetNthControlPointLabel(idx) if hasattr(markups, "GetNthControlPointLabel") else f"IAN {idx + 1}"
                    snapshot.append((list(buf), str(lbl)))

        managed_attrs = (
            "ImplantVN.ai_draft_applied",
            "ImplantVN.draft_ai",
            "ImplantVN.requires_doctor_confirmation",
            "ImplantVN.status",
        )
        attr_snapshots: list[tuple[Any, dict[str, Optional[str]]]] = []
        for node in (markups, self._scene.model):
            get_attr = getattr(node, "GetAttribute", None)
            snap_map: dict[str, Optional[str]] = {}
            for key in managed_attrs:
                if callable(get_attr):
                    raw_val = get_attr(key)
                    snap_map[key] = None if raw_val is None else str(raw_val)
                else:
                    snap_map[key] = None
            attr_snapshots.append((node, snap_map))

        prev_radius = _qt_value_float(self._radius)
        prev_inputs = getattr(self._scene, "_inputs", None)
        prev_draft = getattr(self._scene, "draft", None)
        prev_error = getattr(self._scene, "error", None)
        prev_user_edited = getattr(self._scene, "user_edited", False)
        try:
            markups.RemoveAllControlPoints()
            for idx, pt_ras in enumerate(pts_ras_arr, 1):
                res_idx = markups.AddControlPointWorld([float(c) for c in pt_ras], f"IAN AI {idx}")
                if isinstance(res_idx, (int, np.integer)) and int(res_idx) < 0:
                    raise RuntimeError("Không thêm được điểm điều khiển AI.")
            if timer is not None:
                timer.stop()
            for node in (markups, self._scene.model):
                set_attr = getattr(node, "SetAttribute", None)
                if callable(set_attr):
                    set_attr("ImplantVN.ai_draft_applied", "true")
                    set_attr("ImplantVN.draft_ai", "true")
                    set_attr("ImplantVN.requires_doctor_confirmation", "true")
                    set_attr("ImplantVN.status", "ESTIMATED")
            self._scene.side = selected.side
            self._set_radius(med_radius)
            self._update_draft()
            if self._scene.draft is None or self._scene.error:
                raise RuntimeError(self._scene.error or "Không dựng được đường ống thần kinh từ nháp AI.")
        except Exception as exc:  # noqa: BLE001 - restore prior control points and fail closed
            if timer is not None:
                timer.stop()
            restore_note = ""
            try:
                markups.RemoveAllControlPoints()
                for pos, lbl in snapshot:
                    markups.AddControlPointWorld(pos, lbl)
            except (RuntimeError, ValueError, TypeError) as restore_exc:
                restore_note = f" (cảnh báo khôi phục điểm cũ thất bại: {type(restore_exc).__name__})"
            if timer is not None:
                timer.stop()
            for node, snap_map in attr_snapshots:
                rm_attr = getattr(node, "RemoveAttribute", None)
                set_attr = getattr(node, "SetAttribute", None)
                for key, old_val in snap_map.items():
                    if old_val is None and callable(rm_attr):
                        rm_attr(key)
                    elif callable(set_attr):
                        set_attr(key, "" if old_val is None else old_val)
            self._scene.side = previous_side
            self._scene.radius_mm = prev_radius
            self._set_radius(prev_radius)
            try:
                if snapshot and prev_draft is not None:
                    self._scene._inputs = None
                    self._scene.update(prev_radius)
                    self._scene._inputs = prev_inputs
                    self._scene.user_edited = prev_user_edited
                else:
                    self._scene._inputs = prev_inputs
                    self._scene.draft = prev_draft
                    self._scene.error = prev_error
                    self._scene.user_edited = prev_user_edited
            except Exception as scene_exc:  # noqa: BLE001 - keep rollback error visible
                restore_note += f" (cảnh báo khôi phục mô hình cũ: {type(scene_exc).__name__})"
            if timer is not None:
                timer.stop()
            points_w = getattr(self, "_points", None)
            if points_w is not None and hasattr(points_w, "clear") and hasattr(points_w, "addItem"):
                block_pts = getattr(points_w, "blockSignals", None)
                if callable(block_pts):
                    block_pts(True)
                try:
                    points_w.clear()
                    for number, idx_pt in enumerate(self._scene.point_indices(), 1):
                        lbl_fn = getattr(markups, "GetNthControlPointLabel", None)
                        pt_lbl = lbl_fn(idx_pt) if callable(lbl_fn) else f"IAN {number}"
                        points_w.addItem(f"{number} · {pt_lbl}")
                    if hasattr(points_w, "setCurrentRow") and _qt_count(points_w) > 0:
                        points_w.setCurrentRow(0)
                finally:
                    if callable(block_pts):
                        block_pts(False)
            if created:
                self._scenes.pop(self._scene.slot_id).dispose()
            if self._scene is not previous:
                self._activate(previous)
            msg = _sanitize_status(
                f"BLOCKED · Lỗi khi nạp nháp AI vào điểm điều khiển ({type(exc).__name__}): {exc}{restore_note}"
            )
            self.ai_canal_error = msg
            _qt_set_label_text(self._ai_status, msg)
            self._sync_step7()
            self._update_status()
            self._sync_ai_controls()
            return False

        self._queue_update()  # notify session adapter after the synchronous draft build
        self.ai_canal_error = None
        _qt_set_checked(self._ai_confirm_check, False)
        sub_note = (
            f" (đã lấy mẫu còn {len(pts_lps)}/{len(selected.centerline_lps)} điểm để kéo mượt)"
            if was_subsampled
            else ""
        )
        art = self.session.gate.graph.a.get(ARTIFACT_ID)
        state_label = str(art.state) if art is not None else "UNKNOWN"
        applied_text = (
            f"{self._format_ai_canal_status(report, selected)}\n"
            f"ĐÃ ÁP DỤNG NHÁP AI{sub_note} · bán kính áp dụng sau giới hạn AI {med_radius:.2f} mm · "
            f"Trạng thái: {state_label} (CHƯA duyệt CS-2)."
        )
        _qt_set_label_text(self._ai_status, _sanitize_status(applied_text))
        self._sync_ai_controls()
        return True


def attach_canal_panel(
    layout: Any,
    session: Any,
    actor_provider: Callable[[], str],
    on_change: Optional[Callable[[], None]] = None,
) -> CanalPanel:
    """Mount on Step 3; expose refresh and approval_blocker to the shell."""
    panel = CanalPanel(session, actor_provider, on_change)
    if panel.widget is not None:
        layout.addWidget(panel.widget)
    return panel


def register_canal_step(registry: MutableMapping[int, Any]) -> None:
    """Register the canal presenter and widget with ImplantVN's step registry."""
    registry[STEP_INDEX] = {
        "f_code": "F04",
        "artifact_id": ARTIFACT_ID,
        "presenter_cls": SlicerCanalScene,
        "widget_cls": CanalPanel,
    }

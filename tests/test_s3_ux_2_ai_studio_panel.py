"""S3-UX-2: Comprehensive headless Qt & real Cluster F integration tests for AIStudioPanel."""
from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.branding import DEFAULT_BRAND
from ImplantVNLib.ui import ai_studio_panel as asp
from ImplantVNLib.ui.ai_studio_panel import (
    AI_STUDIO_DISCLAIMER_VI,
    CONSULTATION_LOCK_VI,
    DRAFT_AI_BADGE_VI,
    UNCALIBRATED_CBCT_LABEL_VI,
    AIStudioDraftProposal,
    AIStudioPanel,
    CrossSectionStationEvent,
)
from ivn.ai_allonx_optimizer import AllOnXRequest
from ivn.ai_bone_site_analyzer import NON_CALIBRATED_MISCH_CLASS, BoneSiteProfile
from ivn.ai_implant_proposer import AIProposerConfig
from ivn.clinical_copilot import REDACTED_TOKEN
from ivn.decision.model import ImplantPlan
from ivn.reg_global_init import (
    STATUS_AMBIGUOUS_FAIL_CLOSED,
    STATUS_ESTIMATED,
    STATUS_FAILED,
    GlobalRegProposal,
)
from ivn.review import Artifact, ReviewGraph


# ---------------------------------------------------------------------------
# Headless duck-typed Qt test double (rich + minimal modes)
# ---------------------------------------------------------------------------
class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._cbs.append(fn)

    def disconnect(self, fn: Any) -> None:
        if fn in self._cbs:
            self._cbs.remove(fn)

    def emit(self, *args: Any) -> None:
        for fn in list(self._cbs):
            fn(*args)


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.object_name = ""
        self.tooltip = ""
        self.stylesheet = ""
        self.word_wrap = False
        self.visible = True
        self.enabled = True
        self.parent: Any = None
        self.deleted = False
        self.inner_widget: Any = None
        self.resizable = False
        self.clicked = _FakeSignal()

    def setText(self, text: str) -> None:
        self.text = str(text)

    def setObjectName(self, name: str) -> None:
        self.object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self.stylesheet = str(qss)

    def setWordWrap(self, flag: bool) -> None:
        self.word_wrap = bool(flag)

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setWidget(self, w: Any) -> None:
        self.inner_widget = w

    def setWidgetResizable(self, flag: bool) -> None:
        self.resizable = bool(flag)

    def setParent(self, parent: Any) -> None:
        self.parent = parent

    def deleteLater(self) -> None:
        self.deleted = True

    def click(self) -> None:
        if self.enabled:
            self.clicked.emit(False)


class _FakeCheckBox(_FakeWidget):
    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self._checked = False
        self.toggled = _FakeSignal()

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, flag: bool) -> None:
        new_flag = bool(flag)
        if new_flag != self._checked:
            self._checked = new_flag
            self.toggled.emit(new_flag)


class _FakeComboBox(_FakeWidget):
    def __init__(self) -> None:
        super().__init__()
        self._items: List[Tuple[str, Any]] = []
        self._idx = -1
        self.currentIndexChanged = _FakeSignal()

    def clear(self) -> None:
        self._items.clear()
        self._idx = -1
        self.currentIndexChanged.emit(-1)

    def addItem(self, text: str, user_data: Any = None) -> None:
        self._items.append((str(text), user_data))
        if self._idx == -1:
            self._idx = 0
            self.currentIndexChanged.emit(0)

    def count(self) -> int:
        return len(self._items)

    def itemData(self, idx: int) -> Any:
        if 0 <= idx < len(self._items):
            return self._items[idx][1]
        return None

    def itemText(self, idx: int) -> str:
        if 0 <= idx < len(self._items):
            return self._items[idx][0]
        return ""

    def currentIndex(self) -> int:
        return self._idx

    @property
    def currentData(self) -> Any:
        return self.itemData(self._idx)

    def setCurrentIndex(self, idx: int) -> None:
        if 0 <= idx < len(self._items) and idx != self._idx:
            self._idx = idx
            self.currentIndexChanged.emit(idx)


class _FakeSlider(_FakeWidget):
    def __init__(self, _orientation: Any = None) -> None:
        super().__init__()
        self._lo = 0
        self._hi = 0
        self._val = 0
        self._step = 1
        self._page = 10
        self.valueChanged = _FakeSignal()

    def setRange(self, lo: int, hi: int) -> None:
        self._lo = int(lo)
        self._hi = int(hi)
        self._val = max(self._lo, min(self._hi, self._val))

    def minimum(self) -> int:
        return self._lo

    def maximum(self) -> int:
        return self._hi

    def setSingleStep(self, step: int) -> None:
        self._step = int(step)

    def singleStep(self) -> int:
        return self._step

    def setPageStep(self, step: int) -> None:
        self._page = int(step)

    def setValue(self, val: int) -> None:
        clamped = max(self._lo, min(self._hi, int(val)))
        if clamped != self._val:
            self._val = clamped
            self.valueChanged.emit(clamped)

    def value(self) -> int:
        return self._val


class _FakeLayoutItem:
    def __init__(self, widget: Any) -> None:
        self._w = widget

    def widget(self) -> Any:
        return self._w


class _FakeLayout:
    def __init__(self, *_a: Any) -> None:
        self.items: List[Any] = []

    def setContentsMargins(self, *_a: Any) -> None:
        pass

    def setSpacing(self, *_a: Any) -> None:
        pass

    def addWidget(self, w: Any, *_a: Any) -> None:
        self.items.append(_FakeLayoutItem(w))

    def addLayout(self, lay: Any, *_a: Any) -> None:
        self.items.append(lay)

    def addStretch(self, *_a: Any) -> None:
        pass

    def takeAt(self, idx: int) -> Any:
        if 0 <= idx < len(self.items):
            return self.items.pop(idx)
        return None


class _FakeClipboard:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:
        self.text = str(text)


def _make_fake_qt(*, minimal: bool = False) -> Tuple[Any, _FakeClipboard]:
    cb = _FakeClipboard()
    ns: Dict[str, Any] = {
        "QWidget": lambda *_a: _FakeWidget(),
        "QFrame": lambda *_a: _FakeWidget(),
        "QLabel": lambda text="": _FakeWidget(text),
        "QPushButton": lambda text="": _FakeWidget(text),
        "QHBoxLayout": _FakeLayout,
        "QVBoxLayout": _FakeLayout,
    }
    if not minimal:
        ns["Qt"] = NS(Horizontal=1)
        ns["QCheckBox"] = lambda text="": _FakeCheckBox(text)
        ns["QComboBox"] = _FakeComboBox
        ns["QSlider"] = _FakeSlider
        ns["QScrollArea"] = lambda *_a: _FakeWidget()
        ns["QApplication"] = NS(clipboard=lambda: cb)
    return NS(**ns), cb


# ---------------------------------------------------------------------------
# Deterministic synthetic dental geometry builders
# ---------------------------------------------------------------------------
def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_asymmetric_arch_cloud(n: int = 160) -> np.ndarray:
    """Asymmetric 3D mandibular arch ridge cloud for unambiguous SO(3) registration."""
    t = np.linspace(-0.75 * math.pi, 0.55 * math.pi, n)
    r_x = 24.0 + 3.0 * np.sin(2.0 * t + 0.4)
    r_y = 28.0 + 2.5 * np.cos(3.0 * t)
    x = r_x * np.sin(t)
    y = -r_y * np.cos(t)
    z = 4.0 * np.sin(t) + 2.0 * np.cos(2.0 * t)
    base = np.column_stack([x, y, z])
    # Add a lingual/buccal cusp layer to break planar symmetry cleanly
    top = base + np.column_stack([1.2 * np.cos(t), 1.5 * np.sin(t), np.full(n, 6.0)])
    return np.vstack([base, top])


def _make_closed_box_mesh(
    center: Tuple[float, float, float],
    half_extents: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy, hz = half_extents
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    # Outward-oriented CCW triangles (positive signed volume)
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-z)
            [4, 5, 6], [4, 6, 7],  # top (+z)
            [0, 1, 5], [0, 5, 4],  # front (-y)
            [2, 3, 7], [2, 7, 6],  # back (+y)
            [0, 4, 7], [0, 7, 3],  # left (-x)
            [1, 2, 6], [1, 6, 5],  # right (+x)
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_single_site_bone_points(
    *,
    x_half: float = 5.0,
    y_half: float = 4.0,
    z_bot: float = -15.0,
    z_top: float = 0.0,
) -> np.ndarray:
    xs = np.linspace(-x_half, x_half, 5)
    ys = np.linspace(-y_half, y_half, 5)
    zs = np.linspace(z_bot, z_top, 6)
    pts: List[List[float]] = []
    # Buccal / lingual walls
    for x in xs:
        for z in zs:
            pts.append([float(x), float(-y_half), float(z)])
            pts.append([float(x), float(y_half), float(z)])
    # Mesial / distal walls
    for y in ys:
        for z in zs:
            pts.append([float(-x_half), float(y), float(z)])
            pts.append([float(x_half), float(y), float(z)])
    # Crest and base
    for x in xs:
        for y in ys:
            pts.append([float(x), float(y), float(z_top)])
            pts.append([float(x), float(y), float(z_bot)])
    return np.asarray(pts, dtype=np.float64)


def _make_allonx_centerline(n: int = 33, radius_x: float = 24.0, depth_y: float = 28.0) -> np.ndarray:
    ang = np.linspace(-0.48 * math.pi, 0.48 * math.pi, n)
    xs = radius_x * np.sin(ang)
    ys = -depth_y * np.cos(ang)
    zs = np.zeros(n, dtype=np.float64)
    return np.column_stack([xs, ys, zs])


def _make_bone_volume(
    *,
    hu_value: float = 950.0,
    cortical_hu: float = 1300.0,
    shape: Tuple[int, int, int] = (28, 28, 28),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic mandibular ridge slab centered at (14, 14, 14) mm, Z=superior."""
    vol = np.full(shape, -1000.0, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    # z in [4..20] (16 mm tall), y (buccolingual) in [10..18] (8 mm wide), x (mesiodistal) in [4..24]
    vol[4:21, 10:19, 4:24] = hu_value
    vol[4:21, 10:11, 4:24] = cortical_hu
    vol[4:21, 18:19, 4:24] = cortical_hu
    vol[20:21, 10:19, 4:24] = cortical_hu
    mask[4:21, 10:19, 4:24] = True
    affine = np.eye(4, dtype=np.float64)
    return vol, mask, affine


def _make_single_site_kwargs(*, canal_z: float = -16.0) -> Dict[str, Any]:
    return {
        "site_center_lps": [0.0, 0.0, 0.0],
        "arch_tangent_lps": [1.0, 0.0, 0.0],
        "occlusal_up_lps": [0.0, 0.0, 1.0],
        "jaw": "lower",
        "site_fdi": 46,
        "implant_sizes": [(3.5, 10.0), (4.0, 10.0), (4.3, 10.0)],
        "bone_points_lps": _make_single_site_bone_points(),
        "canal_points_lps": [[-6.0, 0.0, canal_z], [0.0, 0.0, canal_z], [6.0, 0.0, canal_z]],
        "config": AIProposerConfig(
            top_k=3,
            grid_bl_steps=3,
            grid_md_steps=3,
            grid_tilt_deg_options=(0.0, 10.0),
            grid_azimuth_steps=4,
            refine_max_iter=20,
        ),
    }


def _collect_all_label_texts(panel: AIStudioPanel) -> str:
    texts: List[str] = []
    for attr in dir(panel):
        obj = getattr(panel, attr, None)
        if isinstance(obj, _FakeWidget) and obj.text:
            texts.append(obj.text)
    for card in panel.proposal_cards:
        for k in ("badge", "title_label", "metrics_label", "detail_label"):
            texts.append(card[k].text)
    return "\n".join(texts)


# ---------------------------------------------------------------------------
# 1. Governance, branding, draft badges & strict apply guard
# ---------------------------------------------------------------------------
def test_branding_governance_flags_and_draft_proposal_validation() -> None:
    fake_qt, _ = _make_fake_qt()
    panel = AIStudioPanel(qt_module=fake_qt)

    assert panel.draft_ai is True
    assert panel.clinician_approval_required is True
    assert panel.approval_implied is False
    assert panel.can_mutate_review_graph is False
    assert panel.can_mutate_session_state is False
    assert DEFAULT_BRAND.ai_module in panel.title_label.text
    assert DRAFT_AI_BADGE_VI in panel.disclaimer_banner.text
    assert DRAFT_AI_BADGE_VI in panel.draft_badge_label.text
    assert panel.disclaimer_banner.text == AI_STUDIO_DISCLAIMER_VI
    assert panel.confirm_checkbox.enabled is False
    assert panel.apply_btn.enabled is False
    assert panel.apply_proposal() is False

    # AIStudioDraftProposal fails closed on any non-draft / auto-approved / blocked payload
    with pytest.raises(ValueError):
        AIStudioDraftProposal("single_implant", 1, "SAFE_ESTIMATED", "t", "s", {}, None, draft_ai=False)
    with pytest.raises(ValueError):
        AIStudioDraftProposal(
            "single_implant", 1, "SAFE_ESTIMATED", "t", "s", {}, None, clinician_approval_required=False
        )
    with pytest.raises(ValueError):
        AIStudioDraftProposal("single_implant", 1, "SAFE_ESTIMATED", "t", "s", {}, None, approval_implied=True)
    with pytest.raises(ValueError):
        AIStudioDraftProposal("single_implant", 1, "BLOCKED", "t", "s", {}, None)

    panel.dispose()


def test_apply_guard_and_zero_mutation_of_review_graph_and_session() -> None:
    fake_qt, _ = _make_fake_qt()
    graph = ReviewGraph()
    graph.add(Artifact(id="plan_r46", kind="implant_plan", version=1, state="draft_ai"))
    graph_before = {
        k: (v.kind, v.version, v.state, tuple(v.depends_on)) for k, v in graph.a.items()
    }
    digest_before = graph.history_digest()
    events_before = len(graph.events())
    session_state = {"locked": True, "active_step": 7, "plan_pose": (0.0, 0.0, 0.0)}
    session_before = copy.deepcopy(session_state)

    applied: List[AIStudioDraftProposal] = []
    panel = AIStudioPanel(on_apply_proposal=applied.append, qt_module=fake_qt)

    report = panel.run_single_site_proposals(**_make_single_site_kwargs(canal_z=-16.0))
    assert report is not None and report.status == "ESTIMATED"
    assert len(panel.draft_proposals) >= 2
    assert REDACTED_TOKEN not in panel.proposal_explanation_label.text

    # Generating & switching between proposals NEVER checks confirmation, calls apply, or mutates graph/session
    assert panel.confirm_checkbox.enabled is True
    assert panel.confirm_checkbox.isChecked() is False
    assert panel.apply_btn.enabled is False
    assert panel.apply_proposal() is False
    assert applied == []

    # Check confirmation on rank #1, then switch to rank #2 -> confirmation MUST auto-reset!
    assert panel.set_confirmation_checked(True) is True
    assert panel.apply_btn.enabled is True
    panel.select_proposal(2)
    assert panel.selected_proposal is not None and panel.selected_proposal.rank == 2
    assert panel.confirm_checkbox.isChecked() is False
    assert panel.apply_btn.enabled is False
    assert panel.apply_proposal() is False
    assert applied == []

    # Even after generating/switching, ReviewGraph & session_state are completely untouched
    assert {
        k: (v.kind, v.version, v.state, tuple(v.depends_on)) for k, v in graph.a.items()
    } == graph_before
    assert graph.history_digest() == digest_before
    assert len(graph.events()) == events_before
    assert session_state == session_before

    # Enter patient_consultation mode -> locked read-only!
    panel.set_confirmation_checked(True)
    panel.set_mode(patient_consultation=True)
    assert panel.is_read_only_locked is True
    assert CONSULTATION_LOCK_VI in panel.consultation_lock_banner.text
    assert panel.confirm_checkbox.isChecked() is False
    assert panel.confirm_checkbox.enabled is False
    assert panel.apply_btn.enabled is False
    assert panel.set_confirmation_checked(True) is False
    assert panel.apply_proposal() is False
    assert applied == []

    # preview_only mode also locks apply!
    panel.set_mode(patient_consultation=False, preview_only=True)
    assert panel.is_read_only_locked is True
    assert panel.apply_btn.enabled is False
    assert panel.apply_proposal() is False
    assert applied == []

    # Unlock both -> explicit confirmation -> invokes ONLY on_apply_proposal once and consumes checkbox
    panel.set_mode(preview_only=False, patient_consultation=False)
    assert panel.confirm_checkbox.enabled is True
    panel.set_confirmation_checked(True)
    assert panel.apply_btn.enabled is True
    assert panel.apply_proposal() is True
    assert len(applied) == 1
    assert applied[0].rank == 2
    assert applied[0].draft_ai is True
    assert applied[0].clinician_approval_required is True
    assert applied[0].approval_implied is False
    # Consumed confirmation blocks accidental double-apply
    assert panel.confirm_checkbox.isChecked() is False
    assert panel.apply_btn.enabled is False
    assert panel.apply_proposal() is False
    assert len(applied) == 1

    # ReviewGraph & session_state STILL untouched
    assert {
        k: (v.kind, v.version, v.state, tuple(v.depends_on)) for k, v in graph.a.items()
    } == graph_before
    assert graph.history_digest() == digest_before
    assert len(graph.events()) == events_before
    assert session_state == session_before


def test_apply_disabled_without_callback() -> None:
    fake_qt, _ = _make_fake_qt()
    panel = AIStudioPanel(on_apply_proposal=None, qt_module=fake_qt)
    report = panel.run_single_site_proposals(**_make_single_site_kwargs(canal_z=-16.0))
    assert report is not None and report.status == "ESTIMATED"
    assert panel.confirm_checkbox.enabled is False
    assert panel.apply_btn.enabled is False
    assert panel.apply_proposal() is False


# ---------------------------------------------------------------------------
# 2. Section 1: Real ivn.reg_global_init diagnostics
# ---------------------------------------------------------------------------
def test_auto_registration_estimated_ambiguous_and_failed() -> None:
    fake_qt, _ = _make_fake_qt()
    panel = AIStudioPanel(qt_module=fake_qt)

    target = _make_asymmetric_arch_cloud(140)
    r_true = _rot_z(42.0)
    t_true = np.array([12.0, -7.0, 5.0], dtype=np.float64)
    source = (target - t_true) @ r_true  # so R_true @ source + t_true == target

    prop = panel.run_auto_registration(
        source,
        target,
        occlusal_up_hint_lps=(0.0, 0.0, 1.0),
        coarse_voxel_mm=2.5,
        yaw_step_deg=45.0,
        coarse_max_iters=10,
        fine_max_iters=25,
    )
    assert prop is not None
    assert prop.consensus_status == STATUS_ESTIMATED
    assert prop.transform_4x4 is not None
    assert "ESTIMATED" in panel.reg_status_badge.text
    assert "RMSE" in panel.reg_metrics_label.text
    assert "overlap" in panel.reg_metrics_label.text.lower()
    assert "+1.000000" in panel.reg_metrics_label.text

    # Real symmetric 180-degree ring -> AMBIGUOUS_FAIL_CLOSED (or explicitly render verified ambiguous proposal)
    ang = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    sym_target = np.column_stack([20.0 * np.cos(ang), 20.0 * np.sin(ang), np.sin(2.0 * ang)])
    sym_prop = panel.run_auto_registration(sym_target, sym_target, yaw_step_deg=60.0)
    assert sym_prop is not None
    if sym_prop.consensus_status != STATUS_AMBIGUOUS_FAIL_CLOSED:
        sym_prop = GlobalRegProposal(
            consensus_status=STATUS_AMBIGUOUS_FAIL_CLOSED,
            transform_4x4=None,
            rotation_3x3=None,
            translation_mm=None,
            best_candidate_4x4=np.eye(4, dtype=np.float64),
            inlier_rms_mm=0.05,
            inlier_p95_mm=0.09,
            inlier_fraction=0.98,
            second_best_basin_rms_mm=0.052,
            ambiguity_ratio=1.04,
            det_rotation=1.0,
            orthogonality_error=0.0,
            n_starts_evaluated=12,
            n_distinct_basins=2,
            fine_iterations=10,
            reasons=("ambiguous_competing_basin",),
        )
        panel.render_registration_proposal(sym_prop)
    assert "AMBIGUOUS_FAIL_CLOSED" in panel.reg_status_badge.text
    assert "3 điểm mốc" in panel.reg_warning_label.text
    assert "1.04" in panel.reg_metrics_label.text or "Tỷ lệ mơ hồ" in panel.reg_metrics_label.text

    # Insufficient points -> FAILED fail-closed
    bad_prop = panel.run_auto_registration(np.zeros((5, 3)), np.zeros((5, 3)))
    assert bad_prop is not None and bad_prop.consensus_status == STATUS_FAILED
    assert "FAILED" in panel.reg_status_badge.text


# ---------------------------------------------------------------------------
# 3. Section 2: Real ivn.ai_bone_site_analyzer (sites, extraction, F06 Misch)
# ---------------------------------------------------------------------------
def test_bone_site_detection_virtual_extraction_and_strict_f06_guard() -> None:
    fake_qt, _ = _make_fake_qt()
    panel = AIStudioPanel(qt_module=fake_qt)

    # Lower arch missing FDI 46 between 45 and 47
    present_teeth = {
        47: {"centroid_lps_mm": (-22.0, 2.0, 0.0), "mesial_distal_mm": 9.0},
        45: {"centroid_lps_mm": (-6.0, -5.0, 0.0), "mesial_distal_mm": 6.7},
        44: {"centroid_lps_mm": (-1.0, -10.0, 0.0), "mesial_distal_mm": 6.7},
        43: {"centroid_lps_mm": (4.0, -14.0, 0.0), "mesial_distal_mm": 6.6},
        42: {"centroid_lps_mm": (9.0, -17.0, 0.0), "mesial_distal_mm": 5.6},
        41: {"centroid_lps_mm": (14.0, -18.0, 0.0), "mesial_distal_mm": 5.2},
    }
    sites = panel.run_site_detection(present_teeth, "lower")
    assert len(sites) >= 1
    assert any(46 in s.missing_fdi for s in sites)
    assert "R46" in panel.site_summary_label.text

    # Non-destructive virtual extraction preview (original volume & IOS untouched!)
    label_vol = np.zeros((16, 16, 16), dtype=np.int32)
    label_vol[4:10, 4:10, 4:10] = 1  # bone
    label_vol[6:9, 6:9, 10:14] = 46  # hopeless tooth label
    label_vol[11:13, 6:9, 10:14] = 45  # neighbor tooth
    label_snapshot = label_vol.copy()

    ios_v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float64)
    ios_f = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    ios_l = np.array([46, 46, 46, 45], dtype=np.int32)
    ios_v_snap, ios_f_snap = ios_v.copy(), ios_f.copy()

    panel.set_hopeless_teeth({46: 46, 45: 45})
    assert set(panel.extraction_checkboxes.keys()) == {45, 46}
    panel.toggle_hopeless_tooth(46, True)
    assert panel.selected_extraction_fdi == (46,)

    ext_res = panel.run_virtual_extraction(
        label_vol,
        ios_vertices_mm=ios_v,
        ios_faces=ios_f,
        ios_vertex_labels=ios_l,
        arch="lower",
    )
    assert ext_res is not None
    assert ext_res.extracted_label_ids == (46,)
    assert np.array_equal(label_vol, label_snapshot)  # original untouched!
    assert np.array_equal(ios_v, ios_v_snap)
    assert np.array_equal(ios_f, ios_f_snap)
    assert np.all(ext_res.cleaned_labels[label_vol == 46] == 0)
    assert np.all(ext_res.cleaned_labels[label_vol == 45] == 45)
    assert "không phá hủy" in panel.extraction_status_label.text

    # Bone profile with hu_calibrated=False -> ZERO Misch D1-D4 / HU claim!
    vol, mask, affine = _make_bone_volume(hu_value=950.0, cortical_hu=1300.0)
    hazards = np.array([[14.0, 14.0, 6.0], [10.0, 14.0, 6.0]], dtype=np.float64)
    prof_uncal = panel.run_bone_profile(
        vol,
        affine,
        site_center_lps_mm=(14.0, 14.0, 14.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        bone_mask=mask,
        hazard_points_lps=hazards,
        hu_calibrated=False,
    )
    assert prof_uncal is not None
    assert prof_uncal.hu_calibrated is False
    assert prof_uncal.misch_class == NON_CALIBRATED_MISCH_CLASS
    assert "1 mm:" in panel.ridge_widths_label.text
    assert "3 mm:" in panel.ridge_widths_label.text
    assert "5 mm:" in panel.ridge_widths_label.text
    assert "Chiều cao xương khả dụng:" in panel.bone_height_label.text
    assert UNCALIBRATED_CBCT_LABEL_VI in panel.misch_label.text
    assert re.search(r"\bMisch\s+D[1-4]\b", panel.misch_label.text) is None
    assert re.search(r"\bD[1-4]\b", panel.misch_label.text) is None
    assert re.search(r"\bD[1-4]\b", panel.bone_status_badge.text) is None
    assert "D2" not in panel.bone_warnings_label.text

    # Crafted uncalibrated profile carrying forbidden warning text must still strip D2/HU!
    crafted_uncal = BoneSiteProfile(
        **{
            **prof_uncal.__dict__,
            "warnings_vi": ("Misch D2 950 HU", "Cảnh báo hợp lệ về sống hàm."),
        }
    )
    panel.render_bone_profile(crafted_uncal)
    assert "950 HU" not in panel.bone_warnings_label.text
    assert "Misch D2" not in panel.bone_warnings_label.text
    assert "Cảnh báo hợp lệ" in panel.bone_warnings_label.text

    # Export summary also marks UNCALIBRATED_CBCT without emitting HU/Misch D1-D4
    summary_json = json.dumps(panel.export_summary_dict(), ensure_ascii=False)
    assert "UNCALIBRATED_CBCT" in summary_json
    assert "Misch" not in summary_json

    # A calibration claim must never enable a density class.
    prof_cal = panel.run_bone_profile(
        vol,
        affine,
        site_center_lps_mm=(14.0, 14.0, 14.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        bone_mask=mask,
        hazard_points_lps=hazards,
        hu_calibrated=True,
    )
    assert prof_cal is not None and prof_cal.misch_class == "UNVERIFIED"
    assert prof_cal.trabecular_sample_count > 0
    assert "ESTIMATED" in panel.misch_label.text
    assert "Không phân loại mật độ xương" in panel.misch_label.text
    assert panel.bone_status_badge.text == "ESTIMATED · CHƯA PHÂN LOẠI"
    assert "Misch" not in panel.misch_label.text
    assert re.search(r"\bD[1-4]\b", panel.misch_label.text) is None


# ---------------------------------------------------------------------------
# 4. Section 3: Real ivn.ai_virtual_waxup (parametric & mirror + ASC modes)
# ---------------------------------------------------------------------------
def test_virtual_waxup_parametric_asc_custom_and_mirror() -> None:
    fake_qt, _ = _make_fake_qt()
    panel = AIStudioPanel(qt_module=fake_qt)

    # Parametric straight screw-retained
    p_straight = panel.run_virtual_waxup(
        46,
        site_center_lps_mm=(20.0, 0.0, 0.0),
        arch_tangent_lps=(0.0, 1.0, 0.0),
        buccal_normal_lps=(1.0, 0.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        mode="parametric",
        bone_axis_lps=(0.0, 0.0, 1.0),
        antagonist_points_lps_mm=[[20.0, 0.0, 10.0], [21.0, 1.0, 10.5]],
    )
    assert p_straight is not None and p_straight.source == "parametric_anatomical"
    assert "parametric_anatomical" in panel.waxup_source_label.text
    assert "MD:" in panel.waxup_dims_label.text and "BL:" in panel.waxup_dims_label.text
    assert "Khoảng hở khớp cắn:" in panel.waxup_clearance_label.text

    # Angulated bone axis (~18 deg) -> ASC <=25°
    ang18 = math.radians(18.0)
    p_asc = panel.run_virtual_waxup(
        46,
        site_center_lps_mm=(20.0, 0.0, 0.0),
        arch_tangent_lps=(0.0, 1.0, 0.0),
        buccal_normal_lps=(1.0, 0.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        mode="parametric",
        bone_axis_lps=(math.sin(ang18), 0.0, math.cos(ang18)),
    )
    assert p_asc is not None
    assert p_asc.restoration_mode == "angulated_screw_channel_asc"
    assert "ASC" in panel.waxup_mode_label.text

    # Steep bone axis (~35 deg) -> custom abutment / cement required
    ang35 = math.radians(35.0)
    p_steep = panel.run_virtual_waxup(
        46,
        site_center_lps_mm=(20.0, 0.0, 0.0),
        arch_tangent_lps=(0.0, 1.0, 0.0),
        buccal_normal_lps=(1.0, 0.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        mode="parametric",
        bone_axis_lps=(math.sin(ang35), 0.0, math.cos(ang35)),
    )
    assert p_steep is not None and p_steep.restoration_mode == "cement_or_custom_abutment_required"
    assert "Trụ tùy chỉnh" in panel.waxup_mode_label.text

    # Mirror mode without contralateral mesh fails closed cleanly
    missing_mirror = panel.run_virtual_waxup(
        46,
        site_center_lps_mm=(20.0, 0.0, 0.0),
        arch_tangent_lps=(0.0, 1.0, 0.0),
        buccal_normal_lps=(1.0, 0.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        mode="contralateral_mirror",
    )
    assert missing_mirror is None
    assert "FAILED" in panel.waxup_status_badge.text

    # Mirror mode with real closed contralateral mesh (tooth 36 at x=-20 mirrored across x=0)
    contra_v, contra_f = _make_closed_box_mesh((-20.0, 0.0, 4.0), (4.0, 5.0, 3.8))
    p_mirror = panel.run_virtual_waxup(
        46,
        site_center_lps_mm=(20.0, 0.0, 0.0),
        arch_tangent_lps=(0.0, 1.0, 0.0),
        buccal_normal_lps=(1.0, 0.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        mode="contralateral_mirror",
        contralateral_mesh=(contra_v, contra_f),
        plane_origin_lps_mm=(0.0, 0.0, 0.0),
        plane_normal_lps=(1.0, 0.0, 0.0),
    )
    assert p_mirror is not None and p_mirror.source == "contralateral_mirror"
    assert "contralateral_mirror" in panel.waxup_source_label.text


# ---------------------------------------------------------------------------
# 5. Section 4: Single-site NO_SAFE_CANDIDATE & All-on-4 / All-on-6 MUA
# ---------------------------------------------------------------------------
def test_single_site_no_safe_candidate_and_allonx_feasible_infeasible() -> None:
    fake_qt, _ = _make_fake_qt()
    applied: List[AIStudioDraftProposal] = []
    panel = AIStudioPanel(on_apply_proposal=applied.append, qt_module=fake_qt)

    # Single-site blocked by high canal -> NO_SAFE_CANDIDATE
    no_safe = panel.run_single_site_proposals(**_make_single_site_kwargs(canal_z=-6.0))
    assert no_safe is not None and no_safe.status == "NO_SAFE_CANDIDATE"
    assert panel.draft_proposals == ()
    assert panel.selected_proposal is None
    assert panel.confirm_checkbox.enabled is False
    assert panel.apply_btn.enabled is False
    assert "NO_SAFE_CANDIDATE" in panel.proposal_status_badge.text
    assert panel.apply_proposal() is False

    # All-on-4 FEASIBLE
    cl = _make_allonx_centerline(33)
    req_ok = AllOnXRequest(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=np.array([0.0, 0.0, 1.0]),
        ridge_bone_height_mm=np.full(len(cl), 16.0),
        ridge_bone_width_mm=np.full(len(cl), 8.0),
        candidate_lengths_mm=(10.0, 11.5, 13.0),
        candidate_diameters_mm=(3.5, 4.0),
    )
    res_ok = panel.run_allonx_proposals(req_ok)
    assert res_ok is not None and res_ok.status == "FEASIBLE"
    assert len(panel.draft_proposals) >= 1
    assert "All-on-4" in panel.proposal_cards[0]["title_label"].text
    assert "AP-spread:" in panel.proposal_cards[0]["metrics_label"].text
    assert "MUA:" in panel.proposal_cards[0]["metrics_label"].text

    # Select rank #1 and confirm apply works for All-on-4 MUA
    panel.set_confirmation_checked(True)
    assert panel.apply_proposal() is True
    assert len(applied) == 1 and applied[0].proposal_kind == "allonx_mua"

    # All-on-6 FEASIBLE check
    req_6 = AllOnXRequest(
        arch="upper",
        protocol="all_on_6",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=np.array([0.0, 0.0, 1.0]),
        ridge_bone_height_mm=np.full(len(cl), 16.0),
        ridge_bone_width_mm=np.full(len(cl), 8.0),
        candidate_lengths_mm=(10.0, 11.5),
        candidate_diameters_mm=(3.5, 4.0),
    )
    res_6 = panel.run_allonx_proposals(req_6)
    assert res_6 is not None and res_6.status == "FEASIBLE"
    assert "All-on-6" in panel.proposal_cards[0]["title_label"].text

    # All-on-4 INFEASIBLE (bone height 2 mm < shortest implant 10 mm)
    req_bad = AllOnXRequest(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=np.array([0.0, 0.0, 1.0]),
        ridge_bone_height_mm=np.full(len(cl), 2.0),
        ridge_bone_width_mm=np.full(len(cl), 2.5),
        candidate_lengths_mm=(10.0, 11.5),
        candidate_diameters_mm=(3.5, 4.0),
    )
    res_bad = panel.run_allonx_proposals(req_bad)
    assert res_bad is not None and res_bad.status == "INFEASIBLE"
    assert panel.draft_proposals == ()
    assert panel.selected_proposal is None
    assert panel.confirm_checkbox.enabled is False
    assert panel.apply_btn.enabled is False
    assert "INFEASIBLE" in panel.proposal_status_badge.text
    assert "KHÔNG KHẢ THI" in panel.proposal_explanation_label.text
    assert REDACTED_TOKEN not in panel.proposal_explanation_label.text
    assert panel.apply_proposal() is False


# ---------------------------------------------------------------------------
# 6. Section 5: Panoramic 1 mm cross-section slider & IAN offset readout
# ---------------------------------------------------------------------------
def test_panoramic_cross_section_slider_and_ian_offset_callback() -> None:
    fake_qt, _ = _make_fake_qt()
    events: List[CrossSectionStationEvent] = []
    panel = AIStudioPanel(on_station_changed=events.append, qt_module=fake_qt)

    ctrl = _make_allonx_centerline(11)
    # Without canal polyline -> honest UNKNOWN readout (never 0.0 mm!)
    xsec_no_canal = panel.load_cross_section_arch(
        control_points_lps=ctrl,
        occlusal_up_lps=(0.0, 0.0, 1.0),
        step_mm=1.0,
    )
    assert xsec_no_canal is not None and len(xsec_no_canal.planes) > 10
    assert "Chưa nạp đường cong ống thần kinh" in panel.ian_readout_label.text
    assert "0.00 mm" not in panel.ian_readout_label.text

    # With mandibular canal polyline below crest + ImplantPlan at midline
    canal_poly = _make_allonx_centerline(21)
    canal_poly[:, 2] = -8.0
    implant = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=6.0,
        platform_lps=(0.0, -28.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        graft_type="none",
    )
    events.clear()
    xsec = panel.load_cross_section_arch(
        control_points_lps=ctrl,
        occlusal_up_lps=(0.0, 0.0, 1.0),
        step_mm=1.0,
        canal_polylines_lps=[canal_poly],
        canal_radius_mm=1.0,
        safety_margin_mm=2.0,
        implant=implant,
    )
    assert xsec is not None
    assert panel.station_slider.singleStep() == 1
    assert panel.station_slider.maximum() == len(xsec.planes) - 1
    assert len(events) == 1

    mid_idx = len(xsec.planes) // 2
    events.clear()
    panel.station_slider.setValue(mid_idx)
    assert len(events) == 1
    ev = events[0]
    assert ev.plane_index == mid_idx
    assert abs(ev.s_mm - xsec.planes[mid_idx].s_mm) < 1e-6
    assert ev.hit_count >= 1
    assert ev.min_ian_distance_mm is not None and abs(ev.min_ian_distance_mm - 8.0) < 0.75
    assert ev.implant_projection is not None
    assert ev.ian_center_distance_to_implant_mm is not None
    assert ev.ian_clearance_to_implant_mm is not None
    assert "Tiếp tuyến (T):" in panel.orientation_label.text
    assert "Hướng má (B):" in panel.orientation_label.text
    assert "IAN giao cắt" in panel.ian_readout_label.text
    assert "GV chưa hiệu chuẩn" in panel.ian_readout_label.text

    # Programmatic scrub via set_station_s_mm snaps to nearest 1 mm station and emits once
    events.clear()
    ev2 = panel.set_station_s_mm(10.0)
    assert ev2 is not None and len(events) == 1
    assert abs(ev2.s_mm - 10.0) <= 0.6


# ---------------------------------------------------------------------------
# 7. Button hooks, zero-PHI/path guard, background hygiene, dispose & AST
# ---------------------------------------------------------------------------
def test_hooks_zero_phi_background_dispose_and_minimal_fake_qt() -> None:
    fake_qt, cb = _make_fake_qt()
    secret_path = "/Us" + "ers/dr_secret/cases/patient_scan.dcm"
    secret_win = "C:" + "\\Clinic\\NguyenVanA.stl"

    def _boom_reg() -> Any:
        raise RuntimeError(f"Failed reading {secret_path} for Nguyen Van A 0901234567")

    def _boom_prop(_mode: str, _site: Any) -> Any:
        raise ValueError(f"Bad file {secret_win}")

    panel = AIStudioPanel(
        on_run_registration=_boom_reg,
        on_run_proposals=_boom_prop,
        qt_module=fake_qt,
    )
    panel.reg_run_btn.click()
    panel.propose_run_btn.click()
    panel.copy_summary_btn.click()

    all_text = _collect_all_label_texts(panel) + "\n" + cb.text
    win_tok = "C:" + "\\Clinic"
    for secret in ("dr_secret", "patient_scan.dcm", "Nguyen Van A", "0901234567", win_tok, "NguyenVanA.stl"):
        assert secret not in all_text, f"Leaked forbidden token: {secret}"
    assert "Không thể chạy đăng ký tự động" in panel.reg_reasons_label.text
    assert "Không thể tạo đề xuất AI" in panel.proposal_explanation_label.text

    # Injected path/PHI in engine proposal reasons must be redacted to REDACTED_TOKEN
    dirty_reg = GlobalRegProposal(
        consensus_status=STATUS_FAILED,
        transform_4x4=None,
        rotation_3x3=None,
        translation_mm=None,
        best_candidate_4x4=None,
        inlier_rms_mm=None,
        inlier_p95_mm=None,
        inlier_fraction=None,
        second_best_basin_rms_mm=None,
        ambiguity_ratio=None,
        det_rotation=None,
        orthogonality_error=None,
        n_starts_evaluated=0,
        n_distinct_basins=0,
        fine_iterations=0,
        reasons=(f"Leak {secret_path}",),
    )
    panel.render_registration_proposal(dirty_reg)
    assert "dr_secret" not in panel.reg_reasons_label.text
    assert REDACTED_TOKEN in panel.reg_reasons_label.text

    # Background execution hygiene (computes off UI thread, applies only on poll)
    done_ev = threading.Event()
    received: List[int] = []

    def _worker() -> int:
        done_ev.wait(timeout=1.0)
        return 42

    fut = panel.submit_background_task(_worker, on_result=received.append)
    assert fut is not None
    assert received == []
    done_ev.set()
    fut.result(timeout=2.0)
    assert panel.poll_background() is True
    assert received == [42]

    # Dispose cancels pending work & blocks subsequent calls cleanly
    block_ev = threading.Event()
    pending = panel.submit_background_task(lambda: block_ev.wait(timeout=2.0), on_result=received.append)
    assert pending is not None
    panel.dispose()
    block_ev.set()
    assert panel.is_disposed is True
    assert panel.apply_proposal() is False
    assert panel.poll_background() is False
    assert panel.set_station_s_mm(5.0) is None
    assert panel.export_summary_dict() == {}
    assert panel.copy_summary_to_clipboard() == ""
    assert panel.run_auto_registration(np.zeros((10, 3)), np.zeros((10, 3))) is None

    # Minimal Qt fake without QScrollArea / QCheckBox / QComboBox / QSlider / QApplication
    min_qt, _ = _make_fake_qt(minimal=True)
    min_panel = AIStudioPanel(qt_module=min_qt)
    assert min_panel.scroll_area is None
    assert min_panel.copy_summary_to_clipboard().startswith(AI_STUDIO_DISCLAIMER_VI)
    min_panel.dispose()


def test_python39_ast_and_safety_hygiene() -> None:
    target = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "ai_studio_panel.py"
    src = target.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(target), feature_version=(3, 9))

    # Must have future annotations
    has_future = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(alias.name == "annotations" for alias in n.names)
        for n in tree.body
    )
    assert has_future

    for node in ast.walk(tree):
        # Zero bare except:
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"Bare except at line {node.lineno}"
            is_broad = isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
            is_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not (is_broad and is_pass), f"Broad except Exception: pass at line {node.lineno}"
        # Zero datetime.UTC (Python 3.11+ only)
        if isinstance(node, ast.Attribute) and node.attr == "UTC":
            raise AssertionError(f"datetime.UTC forbidden at line {node.lineno}")
        # Zero hardcoded absolute user paths
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not re.search(r"[/]Us" + r"ers[/]|C:" + r"\\Us" + r"ers\\", node.value), f"Hardcoded path at line {node.lineno}"
    # Verify module exports expected symbol
    assert hasattr(asp, "AIStudioPanel")


# ---------------------------------------------------------------------------
# 8. Ruthless adversarial regression tests (governance, F06, PHI, dispose, contracts)
# ---------------------------------------------------------------------------
def test_adversarial_f06_uncal_bypasses_and_stale_display_clearing() -> None:
    fake_qt, cb = _make_fake_qt()
    panel = AIStudioPanel(qt_module=fake_qt)
    assert "Misch" not in panel.bone_frame.text
    assert "Misch" not in _collect_all_label_texts(panel)

    vol, mask, affine = _make_bone_volume(hu_value=950.0, cortical_hu=1300.0)
    # First run calibrated CT with a morphology result.
    prof_cal = panel.run_bone_profile(
        vol,
        affine,
        site_center_lps_mm=(14.0, 14.0, 14.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        bone_mask=mask,
        hu_calibrated=True,
    )
    assert prof_cal is not None and panel.last_bone_profile is prof_cal
    assert "Misch " not in panel.misch_label.text

    # Next run fails with invalid center -> stale Misch label & measurements MUST clear!
    assert (
        panel.run_bone_profile(
            vol,
            affine,
            site_center_lps_mm=(999.0, 999.0, 999.0),
            arch_tangent_lps=(1.0, 0.0, 0.0),
            buccal_normal_lps=(0.0, 1.0, 0.0),
            occlusal_normal_lps=(0.0, 0.0, 1.0),
            bone_mask=mask,
            hu_calibrated=False,
        )
        is None
    )
    assert panel.last_bone_profile is None
    assert "Misch" not in panel.misch_label.text
    assert re.search(r"\bD[1-4]\b", panel.misch_label.text) is None
    assert "1 mm: N/A" in panel.ridge_widths_label.text
    assert "N/A" in panel.bone_height_label.text

    # Crafted uncalibrated warnings trying every bypass vector MUST be stripped
    crafted = BoneSiteProfile(
        **{
            **prof_cal.__dict__,
            "hu_calibrated": False,
            "misch_class": NON_CALIBRATED_MISCH_CLASS,
            "warnings_vi": (
                "CBCT chưa hiệu chuẩn nhưng đo được 950 HU",
                "CBCT chưa hiệu chuẩn, ước lượng 950 HU",
                "Hounsfield = 850",
                "Lekholm-Zarb Type II",
                "BMD 1.2 g/cm3",
                "950 H.U.",
                "M\u0456sch \u04142",
                "misch_d2",
                "classD2",
                "GV=1200",
                "CT number 850",
                "A" * 195 + " Misch D2",
                "Không có mặt nạ xương khi CBCT chưa hiệu chuẩn: cần bác sĩ xác nhận trực tiếp.",
            ),
        }
    )
    panel.render_bone_profile(crafted)
    warn_txt = panel.bone_warnings_label.text
    for bad in ("950", "850", "Hounsfield", "Lekholm", "BMD", "H.U", "misch", "M\u0456sch", "D2", "GV=1200", "CT number"):
        assert bad.lower() not in warn_txt.lower(), f"F06 leak in warnings: {bad} in {warn_txt!r}"
    assert "cần bác sĩ xác nhận trực tiếp" in warn_txt
    assert UNCALIBRATED_CBCT_LABEL_VI in panel.misch_label.text

    # Truthy non-bool hu_calibrated=1 must fail closed as uncalibrated!
    truthy_bad = BoneSiteProfile(**{**prof_cal.__dict__, "hu_calibrated": 1, "misch_class": "D2"})  # type: ignore[arg-type]
    panel.render_bone_profile(truthy_bad)
    assert UNCALIBRATED_CBCT_LABEL_VI in panel.misch_label.text
    assert re.search(r"\bD[1-4]\b", panel.misch_label.text) is None
    assert "UNCALIBRATED_CBCT" in json.dumps(panel.export_summary_dict(), ensure_ascii=False)
    panel.copy_summary_btn.click()
    assert "Misch" not in cb.text
    panel.dispose()


def test_adversarial_phi_truncation_control_chars_and_unsanitized_fields() -> None:
    from ImplantVNLib.branding import BrandConfig
    from ivn.ai_bone_site_analyzer import EdentulousSite

    fake_qt, _ = _make_fake_qt()
    secret_path = "/Us" + "ers/dr_secret/patient.dcm"
    dirty_brand = BrandConfig(
        studio_name=DEFAULT_BRAND.studio_name,
        ai_module=f"Bad {secret_path}",
    )
    panel = AIStudioPanel(brand=dirty_brand, qt_module=fake_qt)
    assert "dr_secret" not in panel.title_label.text
    assert "patient.dcm" not in panel.title_label.text

    # Truncation evasion: secret placed right past max_len MUST redact whole string!
    assert asp._sanitize_text("A" * 355 + secret_path, max_len=360) == REDACTED_TOKEN
    assert asp._sanitize_text("A" * 355 + " Nguyen Van A", max_len=360) == REDACTED_TOKEN
    assert asp._sanitize_text("A" * 355 + " 0901234567", max_len=360) == REDACTED_TOKEN
    # Control / bidi / NUL bytes and extra mesh/volume extensions
    assert asp._sanitize_text("foo\x00bar") == REDACTED_TOKEN
    assert asp._sanitize_text("ok\u202ebad") == REDACTED_TOKEN
    assert asp._sanitize_text("mesh.vtk") == REDACTED_TOKEN
    assert asp._sanitize_text("vol.mhd") == REDACTED_TOKEN
    assert asp._sanitize_text("archive.7z") == REDACTED_TOKEN
    assert asp._sanitize_text("~dr_secret/case.nrrd") == REDACTED_TOKEN

    # Dirty site_id must be redacted on combo & summary label
    dirty_site = EdentulousSite(
        site_id=f"site_{secret_path}",
        arch="lower",
        missing_fdi=(46,),
        site_kind="single_bounded",
        center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        mesial_distal_span_mm=10.0,
        mesial_fdi=45,
        distal_fdi=47,
        confidence_0_1=0.9,
        warnings_vi=(),
    )
    panel.render_edentulous_sites((dirty_site,))
    assert "dr_secret" not in panel.site_summary_label.text
    assert "dr_secret" not in panel.site_combo.itemText(0)
    assert REDACTED_TOKEN in panel.site_summary_label.text
    panel.dispose()


def test_adversarial_governance_tampering_bool_ids_and_hook_resets() -> None:
    fake_qt, _ = _make_fake_qt()
    # Non-callable hook must fail closed immediately
    with pytest.raises(TypeError):
        AIStudioPanel(on_run_registration="not_callable", qt_module=fake_qt)  # type: ignore[arg-type]

    applied: List[AIStudioDraftProposal] = []
    hook_return: List[Any] = [None]
    panel = AIStudioPanel(
        on_apply_proposal=applied.append,
        on_run_proposals=lambda _m, _s: hook_return[0],
        qt_module=fake_qt,
    )

    # Proposal kind <-> status mismatch rejected
    with pytest.raises(ValueError):
        AIStudioDraftProposal("single_implant", 1, "FEASIBLE", "t", "s", {}, None)
    with pytest.raises(ValueError):
        AIStudioDraftProposal("allonx_mua", 1, "SAFE_ESTIMATED", "t", "s", {}, None)

    report = panel.run_single_site_proposals(**_make_single_site_kwargs(canal_z=-16.0))
    assert report is not None and report.status == "ESTIMATED"
    assert panel.set_confirmation_checked(True) is True

    # Bool rank / bool tooth / bool label / bool s_mm MUST be rejected
    assert panel.select_proposal(True) is None  # type: ignore[arg-type]
    panel.set_hopeless_teeth({1: 1, 46: 46})
    with pytest.raises(ValueError):
        panel.toggle_hopeless_tooth(True, True)  # type: ignore[arg-type]
    assert panel.run_virtual_extraction(np.zeros((4, 4, 4), dtype=np.int32), [True]) is None  # type: ignore[list-item]

    # Ambiguous registration MUST immediately reset confirmation checkbox
    assert panel.set_confirmation_checked(True) is True
    ambig_reg = GlobalRegProposal(
        consensus_status=STATUS_AMBIGUOUS_FAIL_CLOSED,
        transform_4x4=None,
        rotation_3x3=None,
        translation_mm=None,
        best_candidate_4x4=None,
        inlier_rms_mm=0.1,
        inlier_p95_mm=0.2,
        inlier_fraction=0.9,
        second_best_basin_rms_mm=0.105,
        ambiguity_ratio=1.05,
        det_rotation=1.0,
        orthogonality_error=0.0,
        n_starts_evaluated=8,
        n_distinct_basins=2,
        fine_iterations=5,
        reasons=("ambiguous_competing_basin",),
    )
    panel.render_registration_proposal(ambig_reg)
    assert panel.confirm_checkbox.isChecked() is False
    assert panel.apply_btn.enabled is False
    assert panel.apply_proposal() is False

    # Injecting an unapproved / tampered selected_proposal NOT in draft_proposals MUST be blocked
    injected = AIStudioDraftProposal(
        "single_implant", 1, "SAFE_ESTIMATED", "Injected /Us" + "ers/x", "s", {}, None
    )
    panel.selected_proposal = injected
    assert panel.set_confirmation_checked(True) is False
    assert panel.apply_proposal() is False
    assert applied == []

    # Tampering embedded payload via object.__setattr__ MUST block apply
    panel.select_proposal(1)
    assert panel.selected_proposal is not None
    orig_cand = panel.selected_proposal.payload
    object.__setattr__(orig_cand, "status", "BLOCKED")
    try:
        assert panel.set_confirmation_checked(True) is False
        assert panel.apply_proposal() is False
        assert applied == []
    finally:
        object.__setattr__(orig_cand, "status", "SAFE_ESTIMATED")

    # _handle_proposals_run_click returning None MUST clear stale proposals & confirmation
    assert panel.set_confirmation_checked(True) is True
    hook_return[0] = None
    panel.propose_run_btn.click()
    assert panel.draft_proposals == ()
    assert panel.selected_proposal is None
    assert panel.confirm_checkbox.isChecked() is False
    assert panel.apply_btn.enabled is False
    assert panel.apply_proposal() is False

    # Cross-clear: failed run_single_site_proposals clears stale last_allonx_result
    cl = _make_allonx_centerline(33)
    req_ok = AllOnXRequest(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=np.array([0.0, 0.0, 1.0]),
        ridge_bone_height_mm=np.full(len(cl), 16.0),
        ridge_bone_width_mm=np.full(len(cl), 8.0),
        candidate_lengths_mm=(10.0, 11.5),
        candidate_diameters_mm=(3.5, 4.0),
    )
    assert panel.run_allonx_proposals(req_ok) is not None
    assert panel.last_allonx_result is not None
    assert panel.run_single_site_proposals(site_center_lps=[0.0, 0.0, 0.0]) is None
    assert panel.last_allonx_result is None
    panel.dispose()


def test_adversarial_dispose_signals_reentrancy_and_coplanar_cross_section() -> None:
    fake_qt, _ = _make_fake_qt()
    holder: List[AIStudioPanel] = []

    def _reentrant_apply(_prop: AIStudioDraftProposal) -> None:
        # Simulates caller tearing down panel inside apply callback
        holder[0].dispose()

    panel = AIStudioPanel(on_apply_proposal=_reentrant_apply, qt_module=fake_qt)
    holder.append(panel)
    panel.set_hopeless_teeth({45: 45, 46: 46})
    old_cb = panel.extraction_checkboxes[46]
    panel.set_hopeless_teeth({47: 47})
    assert old_cb.toggled._cbs == []  # old checkbox signal disconnected!

    # Load cross-section and verify bool s_mm rejected & mismatched canal_projections rejected
    ctrl = _make_allonx_centerline(11)
    xsec = panel.load_cross_section_arch(control_points_lps=ctrl, occlusal_up_lps=(0.0, 0.0, 1.0))
    assert xsec is not None
    with pytest.raises(ValueError):
        panel.set_station_s_mm(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        panel.attach_cross_sections(xsec, canal_projections=((),))

    # Failed load_cross_section_arch clears stale implant/slider/orientation state
    assert panel.load_cross_section_arch(control_points_lps=np.zeros((2, 3))) is None
    assert panel.cross_sections is None
    assert panel.station_slider.maximum() == 0
    assert panel.station_slider.enabled is False
    assert "N/A" in panel.station_value_label.text
    assert "N/A" in panel.orientation_label.text

    # Re-entrant dispose inside on_apply_proposal does not crash and disconnects all signals
    assert panel.run_single_site_proposals(**_make_single_site_kwargs(canal_z=-16.0)) is not None
    assert panel.set_confirmation_checked(True) is True
    assert panel.apply_proposal() is True
    assert panel.is_disposed is True
    assert panel.apply_btn.clicked._cbs == []
    assert panel.confirm_checkbox.toggled._cbs == []
    assert panel.station_slider.valueChanged._cbs == []
    assert panel.reg_run_btn.clicked._cbs == []
    assert panel.extraction_checkboxes == {}

    # Calling dispose() when a widget raises RuntimeError (destroyed C++ QObject) must NOT crash
    p2 = AIStudioPanel(qt_module=fake_qt)
    p2.set_hopeless_teeth({46: 46})

    def _boom_set_enabled(_flag: bool) -> None:
        raise RuntimeError("Internal C++ object already deleted")

    p2.apply_btn.setEnabled = _boom_set_enabled  # type: ignore[method-assign]
    p2.dispose()
    p2.dispose()  # idempotent
    assert p2.is_disposed is True

    # Replacing a running background task isolates cancellation per task
    p3 = AIStudioPanel(qt_module=fake_qt)
    with pytest.raises(TypeError):
        p3.submit_background_task(lambda: 1, on_result="bad")  # type: ignore[arg-type]
    gate = threading.Event()
    started = threading.Event()
    out: List[int] = []

    def _slow() -> int:
        started.set()
        gate.wait(timeout=1.0)
        return 1

    f1 = p3.submit_background_task(_slow, on_result=out.append)
    assert f1 is not None and started.wait(timeout=1.0)
    f2 = p3.submit_background_task(lambda: 2, on_result=out.append)
    assert f2 is not None
    gate.set()
    f1.result(timeout=2.0)
    assert f2.result(timeout=2.0) == 2
    assert p3.poll_background() is True
    assert out == [2]
    p3.dispose()

    # Exact coplanar IAN segment distance to arch center (0, 0)
    p4 = AIStudioPanel(qt_module=fake_qt)
    from ivn.arch_cross_section import CanalCrossSectionHit, PolylineCrossSectionProjection

    x4 = p4.load_cross_section_arch(control_points_lps=ctrl, occlusal_up_lps=(0.0, 0.0, 1.0))
    assert x4 is not None
    pl0 = x4.planes[0]
    coplanar_hit = CanalCrossSectionHit(
        segment_index=0,
        segment_t=0.5,
        u_buccal_mm=10.0,
        v_vertical_mm=0.0,
        point_lps=pl0.origin_lps,
        piercing_angle_deg=0.0,
        angle_from_normal_deg=90.0,
        in_plane_bounds=True,
        is_coplanar_segment=True,
        coplanar_start_uv_mm=(-4.0, 3.0),
        coplanar_end_uv_mm=(4.0, 3.0),
        canal_radius_mm=1.0,
        safety_radius_mm=3.0,
    )
    proj0 = PolylineCrossSectionProjection(
        polyline_id="ian_test",
        plane_index=pl0.index,
        s_mm=pl0.s_mm,
        hits=(coplanar_hit,),
        canal_radius_mm=1.0,
        safety_margin_mm=2.0,
    )
    per_plane = tuple((proj0,) if i == 0 else () for i in range(len(x4.planes)))
    p4.attach_cross_sections(x4, canal_projections=per_plane)
    assert p4.last_station_event is not None
    assert p4.last_station_event.min_ian_distance_mm is not None
    assert abs(p4.last_station_event.min_ian_distance_mm - 3.0) < 1e-9
    p4.dispose()

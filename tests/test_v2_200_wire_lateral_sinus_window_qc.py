"""Wave 25 Slice 3 (#200): Wire V2-162 Lateral Maxillary Sinus-Lift Osteotomy Window QC
into Step 3 SinusPanel with hardened zero-echo preset, non-destructive window point/field
observers, certified-floor gating, maxilla fail-closed checks, and clinical disclosures.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, Callable, List, Tuple
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames  # noqa: E402
from ivn.lateral_sinus_window_qc import (  # noqa: E402
    AntralSeptumObstacleSpec,
    LateralSinusWindowQC,
    LateralSinusWindowThresholds,
    PsaaVesselCanalSpec,
)
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import lateral_sinus_window_step as lsw_step  # noqa: E402
from ImplantVNLib.logic import real_sample, sinus_step  # noqa: E402
from ImplantVNLib.ui import sinus_panel as panel_mod  # noqa: E402


def _valid_preset_dict() -> dict:
    return json.loads(lsw_step.DEFAULT_LATERAL_SINUS_WINDOW_QC_PRESET.read_text(encoding="utf-8"))


def _make_implant(
    platform_lps: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis_lps: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    diameter_mm: float = 4.0,
    length_mm: float = 10.0,
) -> Any:
    return NS(
        platform_lps=platform_lps,
        axis_lps=axis_lps,
        diameter_mm=diameter_mm,
        length_mm=length_mm,
    )


def _assert_clean_vi(text: str, field_name: str = "vi_text") -> None:
    assert "/" not in text, f"Forward slash forbidden in {field_name}: {text!r}"
    for idx, line in enumerate(text.splitlines()):
        if not line:
            continue
        cleaned = validate_clean_identifier(
            line,
            field_name=f"{field_name}_{idx}",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
        assert cleaned == line


# ---------------------------------------------------------------------------
# Minimal headless Qt/Slicer test harness for SinusPanel
# ---------------------------------------------------------------------------


class _FakeSignal:
    def __init__(self) -> None:
        self._callbacks: List[Callable[..., Any]] = []

    def connect(self, cb: Callable[..., Any]) -> None:
        self._callbacks.append(cb)

    def emit(self, *args: Any) -> None:
        for cb in list(self._callbacks):
            cb(*args)


class _FakeLineEdit:
    def __init__(self, initial: str = "") -> None:
        self.text = str(initial)
        self.textChanged = _FakeSignal()
        self.enabled = True

    def setText(self, value: str) -> None:  # noqa: N802
        self.text = str(value)
        self.textChanged.emit(self.text)

    def clear(self) -> None:
        self.setText("")

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeLabel:
    def __init__(self, initial: str = "") -> None:
        self.text = str(initial)
        self.toolTip = ""
        self.word_wrap = False
        self.text_format = None

    def setText(self, value: str) -> None:  # noqa: N802
        self.text = str(value)

    def setToolTip(self, value: str) -> None:  # noqa: N802
        self.toolTip = str(value)

    def setWordWrap(self, flag: bool) -> None:  # noqa: N802
        self.word_wrap = bool(flag)

    def setTextFormat(self, fmt: Any) -> None:  # noqa: N802
        self.text_format = fmt


class _FakeButton:
    def __init__(self, label: str = "") -> None:
        self.label = label
        self.clicked = _FakeSignal()
        self.enabled = True

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeComboBox:
    def __init__(self) -> None:
        self.items: List[str] = []
        self.currentIndex = 0
        self.currentIndexChanged = _FakeSignal()

    def addItems(self, items: List[str]) -> None:  # noqa: N802
        self.items.extend(items)

    def setCurrentIndex(self, idx: int) -> None:  # noqa: N802
        self.currentIndex = int(idx)
        self.currentIndexChanged.emit(self.currentIndex)


class _FakeGroupBox:
    def __init__(self, title: str = "") -> None:
        self.title = title
        self.enabled = True

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeCollapsible:
    def __init__(self) -> None:
        self.text = ""
        self.collapsed = True
        self.enabled = True
        self.toggled = _FakeSignal()

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeLayout:
    def __init__(self, _parent: Any = None) -> None:
        self.rows: List[Any] = []
        self.widgets: List[Any] = []

    def addRow(self, *args: Any) -> None:  # noqa: N802
        self.rows.append(args)

    def addWidget(self, w: Any) -> None:  # noqa: N802
        self.widgets.append(w)

    def setContentsMargins(self, *_args: Any) -> None:  # noqa: N802
        pass


class _FakePointNode:
    PointAddedEvent = "PointAddedEvent"
    PointModifiedEvent = "PointModifiedEvent"
    PointRemovedEvent = "PointRemovedEvent"
    TransformModifiedEvent = "TransformModifiedEvent"

    def __init__(self, name: str, scene: Any, node_id: str) -> None:
        self.name = name
        self._scene = scene
        self._id = node_id
        self.visible = True
        self.lps: Tuple[float, float, float] | None = None
        self._next_tag = 1
        self._observers: dict[int, Tuple[str, Callable[..., Any]]] = {}

    def GetID(self) -> str:  # noqa: N802
        return self._id

    def GetScene(self) -> Any:  # noqa: N802
        return self._scene

    def SetDisplayVisibility(self, flag: bool) -> None:  # noqa: N802
        self.visible = bool(flag)

    def AddObserver(self, event: str, cb: Callable[..., Any]) -> int:  # noqa: N802
        tag = self._next_tag
        self._next_tag += 1
        self._observers[tag] = (event, cb)
        return tag

    def RemoveObserver(self, tag: int) -> None:  # noqa: N802
        self._observers.pop(tag, None)

    def fire(self, event: str) -> None:
        for ev, cb in list(self._observers.values()):
            if ev == event:
                cb(self, event)

    def RemoveAllControlPoints(self) -> None:  # noqa: N802
        self.lps = None
        self.fire(self.PointRemovedEvent)


class _FakeScene:
    StartCloseEvent = "StartCloseEvent"

    def __init__(self) -> None:
        self._next_tag = 1
        self._observers: dict[int, Tuple[str, Callable[..., Any]]] = {}

    def AddObserver(self, event: str, cb: Callable[..., Any]) -> int:  # noqa: N802
        tag = self._next_tag
        self._next_tag += 1
        self._observers[tag] = (event, cb)
        return tag

    def RemoveObserver(self, tag: int) -> None:  # noqa: N802
        self._observers.pop(tag, None)

    def fire_close(self) -> None:
        for ev, cb in list(self._observers.values()):
            if ev == self.StartCloseEvent:
                cb(self, ev)


class _FakeVolumeNode:
    ImageDataModifiedEvent = "ImageDataModifiedEvent"
    TransformModifiedEvent = "TransformModifiedEvent"

    def __init__(self, scene: Any) -> None:
        self._scene = scene
        self._next_tag = 1
        self._observers: dict[int, Tuple[str, Callable[..., Any]]] = {}

    def GetScene(self) -> Any:  # noqa: N802
        return self._scene

    def AddObserver(self, event: str, cb: Callable[..., Any]) -> int:  # noqa: N802
        tag = self._next_tag
        self._next_tag += 1
        self._observers[tag] = (event, cb)
        return tag

    def RemoveObserver(self, tag: int) -> None:  # noqa: N802
        self._observers.pop(tag, None)


def _install_fake_qt_slicer(monkeypatch: pytest.MonkeyPatch) -> Tuple[_FakeScene, List[_FakePointNode], dict]:
    scene = _FakeScene()
    created_points: List[_FakePointNode] = []
    interaction_state = {"active_list": None, "mode": None, "persistence": None}

    qt_mod = NS(
        Qt=NS(PlainText="PlainText"),
        QGroupBox=_FakeGroupBox,
        QFormLayout=_FakeLayout,
        QHBoxLayout=_FakeLayout,
        QWidget=lambda: NS(),
        QLabel=_FakeLabel,
        QPushButton=_FakeButton,
        QLineEdit=_FakeLineEdit,
        QComboBox=_FakeComboBox,
    )
    ctk_mod = NS(ctkCollapsibleButton=_FakeCollapsible)

    class _FakeInteraction:
        Place = "PLACE"

        def SetPlaceModePersistence(self, val: int) -> None:  # noqa: N802
            interaction_state["persistence"] = val

        def SetCurrentInteractionMode(self, mode: Any) -> None:  # noqa: N802
            interaction_state["mode"] = mode

        def SwitchToViewTransformMode(self) -> None:  # noqa: N802
            interaction_state["mode"] = "VIEW"

    interaction = _FakeInteraction()
    selection = NS(GetActivePlaceNodeID=lambda: None)
    app_logic = NS(
        GetSelectionNode=lambda: selection,
        GetInteractionNode=lambda: interaction,
    )
    slicer_mod = NS(
        mrmlScene=scene,
        app=NS(applicationLogic=lambda: app_logic),
        modules=NS(
            markups=NS(
                logic=lambda: NS(SetActiveListID=lambda node: interaction_state.__setitem__("active_list", node))
            )
        ),
    )

    monkeypatch.setitem(sys.modules, "qt", qt_mod)
    monkeypatch.setitem(sys.modules, "ctk", ctk_mod)
    monkeypatch.setitem(sys.modules, "slicer", slicer_mod)

    def _create_point_node(name: str) -> _FakePointNode:
        node = _FakePointNode(name, scene, f"pt-{len(created_points) + 1}")
        created_points.append(node)
        return node

    def _point_node_to_lps(node: Any) -> Tuple[float, float, float] | None:
        return None if node is None else getattr(node, "lps", None)

    def _remove_draft_node(node: Any) -> None:
        if node is not None and hasattr(node, "_scene"):
            node._scene = None

    monkeypatch.setattr(sinus_step, "create_point_node", _create_point_node)
    monkeypatch.setattr(sinus_step, "point_node_to_lps", _point_node_to_lps)
    monkeypatch.setattr(sinus_step, "remove_draft_node", _remove_draft_node)
    return scene, created_points, interaction_state


def _make_certified_result(
    *,
    rbh_status: str = "CERTIFIED",
    has_lift: bool = True,
    approach: str = "lateral",
    lift_rbh_status: str = "CERTIFIED",
    floor_pt: Any = (0.0, 0.0, 5.0),
) -> Any:
    lift = (
        NS(
            approach=approach,
            rbh_status=lift_rbh_status,
            sinus_floor_lower_bound_point_lps=floor_pt,
        )
        if has_lift
        else None
    )
    return NS(rbh_status=rbh_status, lift=lift)


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & Adversarial Zero-Echo Loader Tests
# ---------------------------------------------------------------------------


def test_default_preset_schema_honesty_and_phi_f06_clean() -> None:
    expected_path = _REPO_ROOT / "config" / "presets" / "lateral_sinus_window_qc_ivn.json"
    assert lsw_step.DEFAULT_LATERAL_SINUS_WINDOW_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert set(raw.keys()) == {
        "schema_version",
        "preset_id",
        "preset_source",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "disclaimer_vi",
        "assumptions",
        "parameters",
    }
    assert raw["schema_version"] == 1
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert set(raw["assumptions"].keys()) == {
        "superior_axis_source",
        "psaa_canal_traced_by_default",
        "antral_obstacles_traced_by_default",
    }
    assert raw["assumptions"]["superior_axis_source"] == "implant_apical_axis"
    assert raw["assumptions"]["psaa_canal_traced_by_default"] is False
    assert raw["assumptions"]["antral_obstacles_traced_by_default"] is False
    assert set(raw["parameters"].keys()) == lsw_step._THRESHOLDS_FIELDS
    assert "thành xương ngoài" in raw["disclaimer_vi"]
    assert "cort" not in raw["disclaimer_vi"].lower()
    _assert_clean_vi(raw["disclaimer_vi"], "preset_disclaimer_vi")

    preset = lsw_step.load_lateral_sinus_window_qc_preset()
    assert type(preset) is lsw_step.LateralSinusWindowQCPreset
    assert preset.schema_version == 1
    assert preset.preset_id == "lateral_sinus_window_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.superior_axis_source == "implant_apical_axis"
    assert preset.psaa_canal_traced_by_default is False
    assert preset.antral_obstacles_traced_by_default is False
    assert type(preset.thresholds) is LateralSinusWindowThresholds
    assert preset.thresholds.min_window_width_mm == pytest.approx(6.0)
    assert preset.thresholds.max_window_width_mm == pytest.approx(20.0)
    assert preset.thresholds.min_window_height_mm == pytest.approx(5.0)
    assert preset.thresholds.max_window_height_mm == pytest.approx(15.0)
    assert preset.thresholds.min_corner_radius_mm == pytest.approx(1.5)
    assert preset.thresholds.min_inferior_border_above_floor_mm == pytest.approx(2.0)
    assert preset.thresholds.max_inferior_border_above_floor_mm == pytest.approx(6.0)
    assert preset.thresholds.min_psaa_clearance_mm == pytest.approx(2.0)
    assert preset.thresholds.max_safe_unmanaged_psaa_diameter_mm == pytest.approx(2.0)
    assert preset.thresholds.min_septum_and_root_clearance_mm == pytest.approx(1.5)
    assert preset.thresholds.max_lateral_wall_thickness_mm == pytest.approx(3.5)


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return ""


class _BadPathLikeRaises:
    def __fspath__(self) -> str:
        raise TypeError("SECRET_FSPATH_BOOM_888")


def test_preset_loader_adversarial_zero_echo_rejections(tmp_path: Path) -> None:
    secret = "NGUYEN_VAN_SECRET_999"

    # Bad path types / missing / dir / symlink / oversize / bad utf8
    for bad_path in ("", "   ", 123, _BadPathLikeEmpty(), _BadPathLikeRaises()):
        with pytest.raises(lsw_step.LateralSinusWindowStepError) as exc:
            lsw_step.load_lateral_sinus_window_qc_preset(bad_path)  # type: ignore[arg-type]
        assert "SECRET_FSPATH_BOOM_888" not in str(exc.value)

    missing = tmp_path / f"{secret}_missing.json"
    with pytest.raises(lsw_step.LateralSinusWindowStepError) as exc:
        lsw_step.load_lateral_sinus_window_qc_preset(missing)
    assert secret not in str(exc.value)

    with pytest.raises(lsw_step.LateralSinusWindowStepError):
        lsw_step.load_lateral_sinus_window_qc_preset(tmp_path)

    real_file = tmp_path / "valid.json"
    real_file.write_text(json.dumps(_valid_preset_dict()), encoding="utf-8")
    loaded = lsw_step.load_lateral_sinus_window_qc_preset(str(real_file))
    assert loaded.preset_id == "lateral_sinus_window_qc_ivn_v1"

    sym_leaf = tmp_path / "sym_leaf.json"
    os.symlink(real_file, sym_leaf)
    with pytest.raises(lsw_step.LateralSinusWindowStepError, match="SYMLINK"):
        lsw_step.load_lateral_sinus_window_qc_preset(sym_leaf)

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    nested = real_dir / "p.json"
    nested.write_text(json.dumps(_valid_preset_dict()), encoding="utf-8")
    sym_dir = tmp_path / "sym_dir"
    os.symlink(real_dir, sym_dir)
    with pytest.raises(lsw_step.LateralSinusWindowStepError, match="SYMLINK"):
        lsw_step.load_lateral_sinus_window_qc_preset(sym_dir / "p.json")

    huge = tmp_path / "huge.json"
    huge.write_bytes(b" " * (65536 + 10))
    with pytest.raises(lsw_step.LateralSinusWindowStepError, match="TOO_LARGE"):
        lsw_step.load_lateral_sinus_window_qc_preset(huge)

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(lsw_step.LateralSinusWindowStepError, match="INVALID_UTF8"):
        lsw_step.load_lateral_sinus_window_qc_preset(bad_utf8)

    # Syntax / duplicate key / non-finite constant / non-object JSON
    for raw_text in (
        f'{{"bad": "{secret}"',
        '{"schema_version": 1, "schema_version": 1}',
        '{"schema_version": NaN}',
        '{"schema_version": Infinity}',
        "[1, 2, 3]",
    ):
        p = tmp_path / "malformed.json"
        p.write_text(raw_text, encoding="utf-8")
        with pytest.raises(lsw_step.LateralSinusWindowStepError) as exc:
            lsw_step.load_lateral_sinus_window_qc_preset(p)
        assert secret not in str(exc.value)

    # Schema / governance / F06 / parameter mutations
    mutations = [
        lambda d: d.pop("units"),
        lambda d: d.__setitem__("extra_key", 1),
        lambda d: d.__setitem__("schema_version", 2),
        lambda d: d.__setitem__("schema_version", True),
        lambda d: d.__setitem__("preset_id", f"bad/{secret}"),
        lambda d: d.__setitem__("preset_source", "bsr_observed"),
        lambda d: d.__setitem__("frame", "RAS"),
        lambda d: d.__setitem__("units", "cm"),
        lambda d: d.__setitem__("evidence_tier", "CERTIFIED"),
        lambda d: d.__setitem__("review_mode", "approved"),
        lambda d: d.__setitem__("requires_doctor_confirmation", False),
        lambda d: d.__setitem__("disclaimer_vi", "Kiểm định vỏ xương cortical"),
        lambda d: d.__setitem__("disclaimer_vi", "Ngưỡng 850 HU hoặc D1"),
        lambda d: d.__setitem__("disclaimer_vi", "Cửa sổ bên/xoang hàm"),
        lambda d: d.__setitem__("disclaimer_vi", "Đo mật độ xương trên ảnh"),
        lambda d: d["assumptions"].pop("superior_axis_source"),
        lambda d: d["assumptions"].__setitem__("superior_axis_source", "world_z"),
        lambda d: d["assumptions"].__setitem__("psaa_canal_traced_by_default", True),
        lambda d: d["assumptions"].__setitem__("antral_obstacles_traced_by_default", True),
        lambda d: d["parameters"].pop("max_lateral_wall_thickness_mm"),
        lambda d: d["parameters"].__setitem__("min_window_width_mm", True),
        lambda d: d["parameters"].__setitem__("min_window_width_mm", 0.0),
        lambda d: d["parameters"].__setitem__("min_corner_radius_mm", -0.0),
        lambda d: d["parameters"].__setitem__("min_corner_radius_mm", -0.5),
        lambda d: d["parameters"].__setitem__("min_window_width_mm", 25.0),
        lambda d: d["parameters"].__setitem__("min_window_height_mm", 18.0),
        lambda d: d["parameters"].__setitem__("min_inferior_border_above_floor_mm", 7.0),
    ]
    for idx, mutate in enumerate(mutations):
        d = _valid_preset_dict()
        mutate(d)
        p = tmp_path / f"mut_{idx}.json"
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(lsw_step.LateralSinusWindowStepError) as exc:
            lsw_step.load_lateral_sinus_window_qc_preset(p)
        assert secret not in str(exc.value)


# ---------------------------------------------------------------------------
# 2. Adapter Oracles, SE(3) Invariance, Tilted Implant & Fail-Closed Gates
# ---------------------------------------------------------------------------


def test_adapter_analytical_oracle_unassessed_unknown_and_full_pass_and_fail() -> None:
    imp = _make_implant(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0))
    floor = (0.0, 0.0, 5.0)
    center = (0.0, -8.0, 12.0)  # inferior border = 12 - 4 - 5 = 3.0 mm above floor

    # Unassessed PSAA & obstacles -> UNKNOWN with both unassessed codes
    b_unk = lsw_step.evaluate_draft_lateral_sinus_window_qc(
        imp,
        pathway="maxilla",
        sinus_floor_point_lps=floor,
        window_center_lps=center,
        width_mm=10.0,
        height_mm=8.0,
        corner_radius_mm=2.0,
        lateral_wall_thickness_mm=1.8,
    )
    qc = b_unk["qc"]
    assert type(qc) is LateralSinusWindowQC
    assert qc.status == "UNKNOWN" and qc.passed is False
    assert qc.failure_reasons == ("PSAA_UNASSESSED", "OBSTACLES_UNASSESSED")
    expected_area = 10.0 * 8.0 - (4.0 - math.pi) * 4.0
    assert qc.window_area_mm2 == pytest.approx(expected_area, abs=1e-11)
    assert qc.inferior_border_height_above_floor_mm == pytest.approx(3.0, abs=1e-11)
    assert b_unk["psaa_assessed"] is False and b_unk["obstacles_assessed"] is False
    assert b_unk["implant_axis_tilt_from_superior_deg"] == pytest.approx(0.0, abs=1e-12)

    txt_unk = lsw_step.format_lateral_sinus_window_qc_status(b_unk)
    assert "UNKNOWN" in txt_unk
    assert "PSAA_UNASSESSED" in txt_unk and "OBSTACLES_UNASSESSED" in txt_unk
    assert "implant đặt nghiêng" in txt_unk
    _assert_clean_vi(txt_unk, "status_unknown")

    # Geometry violation (wall too thick + sharp corner) -> FAIL even without PSAA/obstacles
    b_fail = lsw_step.evaluate_draft_lateral_sinus_window_qc(
        imp,
        pathway="maxilla",
        sinus_floor_point_lps=floor,
        window_center_lps=center,
        width_mm=10.0,
        height_mm=8.0,
        corner_radius_mm=0.5,
        lateral_wall_thickness_mm=4.2,
    )
    assert b_fail["qc"].status == "FAIL"
    assert "WINDOW_CORNER_RADIUS_TOO_SHARP" in b_fail["qc"].failure_reasons
    assert "LATERAL_WALL_TOO_THICK" in b_fail["qc"].failure_reasons
    txt_fail = lsw_step.format_lateral_sinus_window_qc_status(b_fail)
    assert "FAIL" in txt_fail
    _assert_clean_vi(txt_fail, "status_fail")

    # Explicit safe PSAA & obstacle -> PASS
    psaa = PsaaVesselCanalSpec("PSAA-1", ((-12.0, -8.0, 21.0), (12.0, -8.0, 21.0)), 1.4, True)
    sep = AntralSeptumObstacleSpec("SEP-1", "underwood_septum", ((10.0, -8.0, 7.0), (10.0, -8.0, 17.0)), 1.0)
    rg = ReviewGraph()
    rg.add(Artifact(id="cbct_s3", kind="cbct", state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    b_pass = lsw_step.evaluate_draft_lateral_sinus_window_qc(
        imp,
        pathway="maxilla",
        sinus_floor_point_lps=floor,
        window_center_lps=center,
        width_mm=10.0,
        height_mm=8.0,
        corner_radius_mm=2.0,
        lateral_wall_thickness_mm=1.8,
        psaa_vessels=(psaa,),
        obstacles=(sep,),
        review_graph=rg,
    )
    assert b_pass["qc"].status == "PASS" and b_pass["qc"].passed is True
    assert b_pass["diagnostics"]["review_graph_attached"] is True
    assert b_pass["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap
    txt_pass = lsw_step.format_lateral_sinus_window_qc_status(b_pass)
    assert "PASS" in txt_pass
    _assert_clean_vi(txt_pass, "status_pass")


def test_adapter_se3_invariance_numpy_coercion_and_tilted_implant_frame() -> None:
    # 4 rigid SE(3) transforms with large 1000+ mm shifts and physiological tilt keeping axis_lps[2] > 0
    yaw_tilt_shifts = (
        (0.0, 0.0, (1000.0, -820.0, 640.0)),
        (47.0, 15.0, (-1150.0, 930.0, -510.0)),
        (133.0, 25.0, (780.0, 1090.0, -880.0)),
        (-118.0, 20.0, (-620.0, -1040.0, 1210.0)),
    )
    expected_area = 10.0 * 8.0 - (4.0 - math.pi) * 4.0
    for yaw_deg, tilt_deg, shift in yaw_tilt_shifts:
        rot = (
            Rotation.from_euler("z", yaw_deg, degrees=True)
            * Rotation.from_euler("x", tilt_deg, degrees=True)
        ).as_matrix()
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = rot
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)

        plat = rot @ np.array([0.0, 0.0, 0.0]) + tf[:3, 3]
        axis = rot @ np.array([0.0, 0.0, 1.0])
        floor = rot @ np.array([0.0, 0.0, 5.0]) + tf[:3, 3]
        center = rot @ np.array([0.0, -8.0, 12.0]) + tf[:3, 3]

        # Pass numpy arrays & numpy float scalars directly (tests X-2 exact float tuple coercion)
        imp = _make_implant(platform_lps=plat, axis_lps=axis)
        b = lsw_step.evaluate_draft_lateral_sinus_window_qc(
            imp,
            pathway="maxilla",
            sinus_floor_point_lps=floor,
            window_center_lps=center,
            width_mm=np.float64(10.0),
            height_mm=np.float32(8.0),
            corner_radius_mm=np.int64(2),
            lateral_wall_thickness_mm=np.float64(1.8),
        )
        assert b["qc"].window_area_mm2 == pytest.approx(expected_area, abs=1e-11)
        assert b["qc"].inferior_border_height_above_floor_mm == pytest.approx(3.0, abs=1e-11)
        assert b["implant_axis_tilt_from_superior_deg"] == pytest.approx(tilt_deg, abs=1e-9)
        assert type(b["qc"].window.center_lps) is tuple
        assert all(type(c) is float for c in b["qc"].window.center_lps)
        assert all(type(c) is float for c in b["qc"].window.buccal_normal_lps)
        assert all(type(c) is float for c in b["qc"].window.superior_dir_lps)


def test_adapter_200_4_maxilla_superior_axis_and_collinear_fail_closed() -> None:
    good_imp = _make_implant(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0))

    # Non-maxilla pathway
    for bad_pathway in ("mandible", "", None, "MAXILLA", 1):
        with pytest.raises(lsw_step.LateralSinusWindowStepError, match="MUST_BE_MAXILLA"):
            lsw_step.evaluate_draft_lateral_sinus_window_qc(
                good_imp,
                pathway=bad_pathway,  # type: ignore[arg-type]
                sinus_floor_point_lps=(0.0, 0.0, 5.0),
                window_center_lps=(0.0, -8.0, 12.0),
                width_mm=10.0,
                height_mm=8.0,
                corner_radius_mm=2.0,
                lateral_wall_thickness_mm=1.8,
            )

    # Missing implant
    with pytest.raises(lsw_step.LateralSinusWindowStepError, match="MISSING_IMPLANT"):
        lsw_step.evaluate_draft_lateral_sinus_window_qc(
            None,
            pathway="maxilla",
            sinus_floor_point_lps=(0.0, 0.0, 5.0),
            window_center_lps=(0.0, -8.0, 12.0),
            width_mm=10.0,
            height_mm=8.0,
            corner_radius_mm=2.0,
            lateral_wall_thickness_mm=1.8,
        )

    # Non-superior axis (axis_lps[2] <= 0.0)
    for bad_axis in ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, -1.0, -0.001), (0.0, 1.0, -0.0)):
        with pytest.raises(lsw_step.LateralSinusWindowStepError, match="NON_SUPERIOR_MAXILLA_AXIS"):
            lsw_step.evaluate_draft_lateral_sinus_window_qc(
                _make_implant(axis_lps=bad_axis),
                pathway="maxilla",
                sinus_floor_point_lps=(0.0, 0.0, 5.0),
                window_center_lps=(0.0, -8.0, 12.0),
                width_mm=10.0,
                height_mm=8.0,
                corner_radius_mm=2.0,
                lateral_wall_thickness_mm=1.8,
            )

    # Zero-norm axis fails closed
    with pytest.raises(lsw_step.LateralSinusWindowStepError, match="ZERO_OR_NONFINITE_DIRECTION"):
        lsw_step.evaluate_draft_lateral_sinus_window_qc(
            _make_implant(axis_lps=(0.0, 0.0, 0.0)),
            pathway="maxilla",
            sinus_floor_point_lps=(0.0, 0.0, 5.0),
            window_center_lps=(0.0, -8.0, 12.0),
            width_mm=10.0,
            height_mm=8.0,
            corner_radius_mm=2.0,
            lateral_wall_thickness_mm=1.8,
        )

    # Collinear window_center - platform with superior_dir_lps
    for bad_center in ((0.0, 0.0, 0.0), (0.0, 0.0, 12.0), (0.0, 5e-7, 12.0)):
        with pytest.raises(lsw_step.LateralSinusWindowStepError, match="COLLINEAR_WITH_IMPLANT_AXIS"):
            lsw_step.evaluate_draft_lateral_sinus_window_qc(
                good_imp,
                pathway="maxilla",
                sinus_floor_point_lps=(0.0, 0.0, 5.0),
                window_center_lps=bad_center,
                width_mm=10.0,
                height_mm=8.0,
                corner_radius_mm=2.0,
                lateral_wall_thickness_mm=1.8,
            )


# ---------------------------------------------------------------------------
# 3. Step 3 SinusPanel Wiring, 200-1..200-5 & Lifecycle Tests
# ---------------------------------------------------------------------------


def _build_live_sinus_panel(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pathway: str = "maxilla",
    implant: Any = None,
    review_graph: Any = None,
) -> Tuple[panel_mod.SinusPanel, _FakeScene, _FakeVolumeNode, NS]:
    scene, _pts, _inter = _install_fake_qt_slicer(monkeypatch)
    vol = _FakeVolumeNode(scene)
    active_implant = _make_implant() if implant is None else implant
    rg = ReviewGraph() if review_graph is None else review_graph

    session = NS(
        current_step=3,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False, pathway=pathway, graph=rg),
        step_available=lambda _i: True,
        demo_scene=NS(volume_node=vol),
        demo_bundle=NS(pathway=pathway, masks={}, selected_implant=active_implant),
        plan_edit=None,
        is_real_case=lambda: False,
        real_inputs={},
    )
    from ImplantVNLib.logic import implant_edit as ie

    monkeypatch.setattr(ie, "sync_clinician_sinus", lambda _s: None)
    layout = _FakeLayout()
    panel = panel_mod.register_sinus_step(session, layout)
    assert isinstance(panel, panel_mod.SinusPanel)
    assert panel._active is True
    return panel, scene, vol, session


def test_200_1_window_center_point_never_wipes_result_and_rewatches_kind_aware(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel, _scene, _vol, session = _build_live_sinus_panel(monkeypatch)
    certified = _make_certified_result(floor_pt=(0.0, 0.0, 5.0))
    panel.result = certified
    sentinel_accepted = (object(), (0.0, 0.0, 8.0), panel._volume)
    panel._accepted_sinus = sentinel_accepted  # type: ignore[assignment]

    # 1) _place_point("window_center") must NOT raise KeyError and must NOT wipe self.result
    panel._place_point("window_center")
    assert "window_center" in panel._points
    wc_node = panel._points["window_center"]
    _assert_clean_vi(wc_node.name, "window_center_node_name")
    assert panel.result is certified
    assert panel._accepted_sinus is sentinel_accepted

    # 2) Fill dimensions + place point -> run_lateral_window_qc succeeds without wiping self.result
    wc_node.lps = (0.0, -8.0, 12.0)
    panel._window_width.setText("10,0")
    panel._window_height.setText("8,0")
    panel._window_corner_radius.setText("2,0")
    panel._window_wall_thickness.setText("1,8")
    assert panel.result is certified  # typing window fields must NOT wipe self.result!

    panel.run_lateral_window_qc()
    assert panel.result is certified
    assert panel.last_lateral_window_qc is not None
    assert panel.last_lateral_window_diagnostics is not None
    assert panel.last_lateral_window_diagnostics["status"] == "UNKNOWN"
    assert panel.last_lateral_window_diagnostics["review_graph_attached"] is True
    assert panel.last_lateral_window_diagnostics["review_graph_mutated"] is False
    assert panel.lateral_window_qc_error is None
    _assert_clean_vi(panel._window_status.text, "panel_window_status")

    # 3) Moving window_center clears lateral window QC ONLY, preserving self.result & _accepted_sinus!
    wc_node.fire(wc_node.PointModifiedEvent)
    assert panel.last_lateral_window_qc is None
    assert panel.last_lateral_window_diagnostics is None
    assert panel._window_status.text == ""
    assert panel.result is certified
    assert panel._accepted_sinus is sentinel_accepted

    # 4) Re-run, then leave & re-enter Step 3 -> refresh() must re-watch window_center with _clear_lateral_window_qc!
    panel._place_point("seed")
    panel._points["seed"].lps = (0.0, 0.0, 8.0)
    session.current_step = 4
    panel.refresh()
    assert panel._active is False
    assert wc_node.visible is False

    session.current_step = 3
    panel._draft.collapsed = True
    panel.refresh()
    assert panel._active is True
    assert wc_node.visible is False  # hidden when _draft_collapsed()!

    panel.result = certified
    panel.run_lateral_window_qc()
    assert panel.last_lateral_window_qc is not None
    # Moving window_center after refresh() STILL preserves panel.result!
    wc_node.fire(wc_node.PointModifiedEvent)
    assert panel.last_lateral_window_qc is None
    assert panel.result is certified

    # Moving seed still invalidates self.result as before!
    panel._points["seed"].fire(panel._points["seed"].PointModifiedEvent)
    assert panel.result is None

    # 5) _toggle_draft() hides/shows window_center alongside direction, preserving inactive guard
    panel._place_point("direction")
    dir_node = panel._points["direction"]
    panel._draft.collapsed = False
    panel._toggle_draft()
    assert dir_node.visible is True and wc_node.visible is True
    panel._draft.collapsed = True
    panel._toggle_draft()
    assert dir_node.visible is False and wc_node.visible is False

    panel._active = False
    panel.result = certified
    panel._draft.collapsed = False
    panel._toggle_draft()
    assert dir_node.visible is False and wc_node.visible is False
    assert panel.result is certified


@pytest.mark.parametrize(
    "case_name,res_obj",
    [
        ("no_result", None),
        ("result_unknown", _make_certified_result(rbh_status="UNKNOWN")),
        ("no_lift", _make_certified_result(has_lift=False)),
        ("crestal_approach", _make_certified_result(approach="crestal")),
        ("lift_unknown", _make_certified_result(lift_rbh_status="UNKNOWN")),
        ("floor_none", _make_certified_result(floor_pt=None)),
        ("floor_bad_shape", _make_certified_result(floor_pt=(0.0, 0.0))),
        ("floor_nan", _make_certified_result(floor_pt=(0.0, float("nan"), 5.0))),
        ("floor_inf", _make_certified_result(floor_pt=(0.0, float("inf"), 5.0))),
        ("floor_bool", _make_certified_result(floor_pt=(True, 0.0, 5.0))),
    ],
)
def test_200_2_certified_lateral_floor_gate_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    res_obj: Any,
) -> None:
    panel, _scene, _vol, _session = _build_live_sinus_panel(monkeypatch)
    panel._place_point("window_center")
    panel._points["window_center"].lps = (0.0, -8.0, 12.0)
    panel._window_width.setText("10")
    panel._window_height.setText("8")
    panel._window_corner_radius.setText("2")
    panel._window_wall_thickness.setText("1.8")
    panel.result = res_obj

    panel.run_lateral_window_qc()
    assert panel.last_lateral_window_qc is None, case_name
    assert panel.last_lateral_window_diagnostics is None, case_name
    assert panel.lateral_window_qc_error == "MISSING_CERTIFIED_FLOOR", case_name
    assert "UNKNOWN" in panel._window_status.text
    assert "chưa có sàn xoang đã chứng nhận" in panel._window_status.text
    assert (
        "(chọn đường tiếp cận 'Cửa sổ bên' rồi bấm 'Đo lại RBH và xem vòm nâng' ở mục Mô phỏng nâng màng xoang)"
        in panel._window_status.text
    )
    assert "draft_ai" in panel._window_status.toolTip
    _assert_clean_vi(panel._window_status.text, f"floor_{case_name}")


def test_200_3_empty_and_invalid_fields_never_default_and_zero_echo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel, _scene, _vol, _session = _build_live_sinus_panel(monkeypatch)
    panel.result = _make_certified_result(floor_pt=(0.0, 0.0, 5.0))
    panel._place_point("window_center")
    panel._points["window_center"].lps = (0.0, -8.0, 12.0)

    # All 4 fields start empty -> UNKNOWN with "chưa nhập"
    assert all(f.text == "" for f in panel._window_fields)
    panel.run_lateral_window_qc()
    assert panel.last_lateral_window_qc is None
    assert panel.lateral_window_qc_error == "MISSING_INPUT"
    assert "chưa nhập" in panel._window_status.text
    _assert_clean_vi(panel._window_status.text, "empty_all")

    # Each individual field left empty must NOT default
    for empty_idx in range(4):
        vals = ["10", "8", "2", "1.8"]
        vals[empty_idx] = "   "
        for fld, v in zip(panel._window_fields, vals):
            fld.setText(v)
        panel.run_lateral_window_qc()
        assert panel.last_lateral_window_qc is None
        assert panel.lateral_window_qc_error == "MISSING_INPUT"
        assert "chưa nhập" in panel._window_status.text

    # Comma decimals accepted
    for fld, v in zip(panel._window_fields, ("10,5", "8,5", "2,0", "1,8")):
        fld.setText(v)
    panel.run_lateral_window_qc()
    assert panel.last_lateral_window_qc is not None
    assert panel.last_lateral_window_qc.window.width_mm == pytest.approx(10.5)
    assert panel.last_lateral_window_qc.window.height_mm == pytest.approx(8.5)
    assert panel.last_lateral_window_qc.window.lateral_wall_thickness_mm == pytest.approx(1.8)

    # corner_radius == 0 is valid (>= 0) and produces FAIL (WINDOW_CORNER_RADIUS_TOO_SHARP)
    panel._window_corner_radius.setText("0")
    panel.run_lateral_window_qc()
    assert panel.last_lateral_window_qc is not None
    assert panel.last_lateral_window_qc.status == "FAIL"
    assert "WINDOW_CORNER_RADIUS_TOO_SHARP" in panel.last_lateral_window_qc.failure_reasons

    # Invalid inputs -> UNKNOWN (INPUT_INVALID), zero echo of raw input
    bad_cases = [
        ("SECRET_BAD_777", "8", "2", "1.8"),
        ("0", "8", "2", "1.8"),
        ("10", "-5", "2", "1.8"),
        ("10", "8", "-0.1", "1.8"),
        ("10", "8", "-0.0", "1.8"),
        ("10", "8", "2", "0"),
        ("10", "8", "2", "nan"),
        ("inf", "8", "2", "1.8"),
        ("10", "8", "4.5", "1.8"),  # 2 * 4.5 > min(10, 8)
    ]
    for vals in bad_cases:
        for fld, v in zip(panel._window_fields, vals):
            fld.setText(v)
        panel.run_lateral_window_qc()
        assert panel.last_lateral_window_qc is None
        assert panel.lateral_window_qc_error == "INPUT_INVALID"
        assert "UNKNOWN (INPUT_INVALID)" in panel._window_status.text
        assert "SECRET_BAD_777" not in panel._window_status.text
        _assert_clean_vi(panel._window_status.text, "invalid_input")


def test_200_4_and_200_5_panel_maxilla_spoof_rg_lifecycle_and_bare_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Mandible pathway fails closed in panel
    panel_m, _s, _v, _sess = _build_live_sinus_panel(monkeypatch, pathway="mandible")
    panel_m.result = _make_certified_result(floor_pt=(0.0, 0.0, 5.0))
    panel_m._place_point("window_center")
    panel_m._points["window_center"].lps = (0.0, -8.0, 12.0)
    for fld, v in zip(panel_m._window_fields, ("10", "8", "2", "1.8")):
        fld.setText(v)
    panel_m.run_lateral_window_qc()
    assert panel_m.last_lateral_window_qc is None
    assert panel_m.lateral_window_qc_error == "NON_MAXILLA_OR_AXIS"
    _assert_clean_vi(panel_m._window_status.text, "mandible_panel")

    # 2) Inverted implant axis (axis_lps[2] <= 0) fails closed
    panel_inv, _s2, _v2, _sess2 = _build_live_sinus_panel(
        monkeypatch,
        pathway="maxilla",
        implant=_make_implant(axis_lps=(0.0, 0.0, -1.0)),
    )
    panel_inv.result = _make_certified_result(floor_pt=(0.0, 0.0, 5.0))
    panel_inv._place_point("window_center")
    panel_inv._points["window_center"].lps = (0.0, -8.0, 12.0)
    for fld, v in zip(panel_inv._window_fields, ("10", "8", "2", "1.8")):
        fld.setText(v)
    panel_inv.run_lateral_window_qc()
    assert panel_inv.last_lateral_window_qc is None
    assert panel_inv.lateral_window_qc_error == "NON_MAXILLA_OR_AXIS"

    # 3) Spoofed ReviewGraph subclass on session.gate.graph is ignored as None (never crashes panel)
    class _SpoofRG(ReviewGraph):
        pass

    panel_sp, scene_sp, _v3, _sess3 = _build_live_sinus_panel(
        monkeypatch,
        pathway="maxilla",
        review_graph=_SpoofRG(),
    )
    panel_sp.result = _make_certified_result(floor_pt=(0.0, 0.0, 5.0))
    panel_sp._place_point("window_center")
    panel_sp._points["window_center"].lps = (0.0, -8.0, 12.0)
    for fld, v in zip(panel_sp._window_fields, ("10", "8", "2", "1.8")):
        fld.setText(v)
    panel_sp.run_lateral_window_qc()
    assert panel_sp.last_lateral_window_diagnostics is not None
    assert panel_sp.last_lateral_window_diagnostics["review_graph_attached"] is False

    # 4) Window fields NOT in _case_fields, cleared in _reset_fields(), cleared on _on_scene_close() and dispose()
    for fld in panel_sp._window_fields:
        assert fld not in panel_sp._case_fields
    scene_sp.fire_close()
    assert panel_sp.last_lateral_window_qc is None
    assert panel_sp.last_lateral_window_diagnostics is None
    assert panel_sp._window_status.text == ""
    assert all(fld.text == "" for fld in panel_sp._window_fields)
    assert panel_sp._window_box.enabled is False

    panel_sp.dispose()
    assert panel_sp.last_lateral_window_qc is None

    # 5) Bare object.__new__(SinusPanel) has all class-level defaults
    bare = object.__new__(panel_mod.SinusPanel)
    assert bare.last_lateral_window_qc is None
    assert bare.last_lateral_window_diagnostics is None
    assert bare.lateral_window_qc_error is None
    assert bare._lateral_window_qc_preset_path is None
    assert bare._window_status is None
    assert bare._get_review_graph is None
    assert bare._window_box is None
    assert bare._window_width is None
    assert bare._window_height is None
    assert bare._window_corner_radius is None
    assert bare._window_wall_thickness is None
    bare._preview = bare._lift_preview = bare._graft_preview = None
    bare.result = bare.graft_result = None
    bare._status = _FakeLabel()
    bare._invalidate()
    assert bare.last_lateral_window_qc is None


# ---------------------------------------------------------------------------
# 4. Py3.9 AST, Zero re / "import re" / "re.compile", Standalone & Monkeypatch
# ---------------------------------------------------------------------------


def test_ast_hygiene_standalone_load_and_monkeypatch_immunity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "lateral_sinus_window_step.py"
    panel_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "sinus_panel.py"

    # Python 3.9 AST check on all touched Python files
    for py_path in (step_path, panel_path, Path(__file__)):
        ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path), feature_version=(3, 9))

    step_src = step_path.read_text(encoding="utf-8")
    assert "import re" not in step_src
    assert "re.compile" not in step_src
    assert "from ivn.phi_f06_guard import" in step_src

    tree = ast.parse(step_src, filename=str(step_path), feature_version=(3, 9))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports forbidden in lateral_sinus_window_step.py"
            if node.module:
                imported.add(node.module)
                imported.add(node.module.split(".")[0])
    assert "re" not in imported
    assert "ivn.phi_f06_guard" in imported
    assert imported.isdisjoint({"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6", "pydicom"})

    # Standalone importlib load
    spec = importlib.util.spec_from_file_location("_standalone_lsw_step_200", step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_standalone_lsw_step_200"] = mod
    try:
        spec.loader.exec_module(mod)
        loaded = mod.load_lateral_sinus_window_qc_preset()
        assert loaded.preset_source == "ivn_estimated_no_bsr_formula"
    finally:
        sys.modules.pop("_standalone_lsw_step_200", None)

    # Monkeypatch immunity on upstream ivn + json modules
    import ivn.lateral_sinus_window_qc as lsw_core
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(lsw_core, "evaluate_lateral_sinus_window_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")

    imp = _make_implant()
    b = lsw_step.evaluate_draft_lateral_sinus_window_qc(
        imp,
        pathway="maxilla",
        sinus_floor_point_lps=(0.0, 0.0, 5.0),
        window_center_lps=(0.0, -8.0, 12.0),
        width_mm=10.0,
        height_mm=8.0,
        corner_radius_mm=2.0,
        lateral_wall_thickness_mm=1.8,
    )
    assert b["diagnostics"]["status"] == "UNKNOWN"
    with pytest.raises(lsw_step.LateralSinusWindowStepError):
        lsw_step.evaluate_draft_lateral_sinus_window_qc(
            imp,
            pathway="maxilla",
            sinus_floor_point_lps=(0.0, 0.0, 5.0),
            window_center_lps=(0.0, -8.0, 12.0),
            width_mm=10.0,
            height_mm=8.0,
            corner_radius_mm=2.0,
            lateral_wall_thickness_mm=1.8,
            case_tag="850 HU",
        )


# ---------------------------------------------------------------------------
# 5. Real Anonymized BlueSky Demo Bundles (real_upper maxilla & real_lower mandible)
# ---------------------------------------------------------------------------


def test_real_clinical_bundles_maxilla_eval_and_mandible_fail_closed() -> None:
    try:
        upper = real_sample.get_real_bundle("real_upper")
        lower = real_sample.get_real_bundle("real_lower")
    except Exception:
        pytest.skip("Demo bundles real_upper/real_lower not mounted in this environment")

    assert upper.pathway == "maxilla"
    assert lower.pathway == "mandible"

    # real_upper (maxilla): compute real CBCT_LPS maxillary bone centroid
    affine_u = np.asarray(upper.volume_affine_lps, dtype=np.float64)
    bone_u = np.asarray(upper.masks["maxilla_skull"], dtype=bool)
    assert bone_u.any()
    kji_u = np.argwhere(bone_u)
    ijk_mean = np.array([float(kji_u[:, 2].mean()), float(kji_u[:, 1].mean()), float(kji_u[:, 0].mean()), 1.0])
    centroid_u = tuple(float(v) for v in (affine_u @ ijk_mean)[:3])

    imp_u = _make_implant(
        platform_lps=(centroid_u[0], centroid_u[1], centroid_u[2] - 8.0),
        axis_lps=(0.0, 0.0, 1.0),
    )
    floor_u = (centroid_u[0], centroid_u[1], centroid_u[2] - 2.0)
    center_u = (centroid_u[0], centroid_u[1] - 8.0, centroid_u[2] + 5.0)  # inf border = +5 - 4 - (-2) = 3.0 mm

    rg = ReviewGraph()
    rg.add(Artifact(id="real_upper_step3", kind="sinus_seg", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    bundle_u = lsw_step.evaluate_draft_lateral_sinus_window_qc(
        imp_u,
        pathway=upper.pathway,
        sinus_floor_point_lps=floor_u,
        window_center_lps=center_u,
        width_mm=10.0,
        height_mm=8.0,
        corner_radius_mm=2.0,
        lateral_wall_thickness_mm=1.8,
        review_graph=rg,
    )
    assert bundle_u["diagnostics"]["status"] == "UNKNOWN"
    assert bundle_u["diagnostics"]["blocking_reasons"] == ["PSAA_UNASSESSED", "OBSTACLES_UNASSESSED"]
    assert bundle_u["diagnostics"]["review_graph_attached"] is True
    assert bundle_u["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap

    status_u = lsw_step.format_lateral_sinus_window_qc_status(bundle_u)
    _assert_clean_vi(status_u, "real_upper_status")

    # real_lower (mandible): MUST fail closed on pathway == "mandible"
    with pytest.raises(lsw_step.LateralSinusWindowStepError, match="MUST_BE_MAXILLA"):
        lsw_step.evaluate_draft_lateral_sinus_window_qc(
            _make_implant(platform_lps=centroid_u, axis_lps=(0.0, 0.0, -1.0)),
            pathway=lower.pathway,
            sinus_floor_point_lps=floor_u,
            window_center_lps=center_u,
            width_mm=10.0,
            height_mm=8.0,
            corner_radius_mm=2.0,
            lateral_wall_thickness_mm=1.8,
        )

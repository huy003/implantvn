"""Wave 22 Slice B (#193 WIRE-DRILL-SEQ-QC) unit & UI-wiring tests.

Covers:
1. Default preset (`config/presets/drill_sequence_qc_ivn.json`) schema, exact 11 parameters,
   transparent Vietnamese disclaimer (Opus B-3a), and int->float coercion (Opus B-4).
2. Fail-closed F06 zero-echo preset loader (`load_drill_sequence_qc_preset`):
   missing/unreadable path, invalid UTF-8/JSON, NaN/Infinity/1e999, duplicate keys,
   trailing newline tokens (`\\A...\\Z`), PHI/F06 tokens, bool-as-numeric, non-True
   `requires_doctor_confirmation`, wrong tier/mode/label, missing/unknown keys, out-of-range.
3. Exact-rational adapter (`evaluate_drilling_sequence_with_preset`, Opus B-1 & Trim 5)
   and status formatter (`format_drill_sequence_qc_status`, Opus B-3b & B-6):
   `simulated_drill_inputs` PASS, step-jump FAIL, tip-overdrill (>1.0 mm) FAIL, exact
   boundary equality, frame mismatch detection, None-metric `—` rendering, UNKNOWN fallback.
4. `DrillProtocolPanel` lifecycle (Opus B-5):
   `__init__(qc_preset_path=...)` -> `clear()` -> `refresh()` PASS / FAIL / malformed preset
   (preserving `sequence`, 3-row table & 3D stop-collar preview while showing `UNKNOWN` with
   zero echo), callback ordering (`setCurrentCell(0, 0)` after QC), and zero `ReviewGraph`
   mutation.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = _ROOT / "slicer" / "ImplantVN"
if str(_SLICER_PKG) not in sys.path:
    sys.path.insert(0, str(_SLICER_PKG))

from ImplantVNLib.logic import drill_sequence_qc_step as qc_step
from ImplantVNLib.logic import guide_export_step as guide_step
from ImplantVNLib.ui import drill_protocol_panel as panel_mod
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import (
    DrillSpec,
    DrillingSequence,
    build_drilling_sequence,
)
from ivn.drill_sequence_qc import OsteotomySequenceThresholds
from ivn.review import Artifact, ReviewGraph


_EXPECTED_DISCLOSURE_800 = (
    " · Giả định: RPM 800 & tưới nguội (không đo)"
    " · khe ống–mũi chỉ kiểm va chạm, CHƯA kiểm dẫn hướng (thiếu Ø thân/khoá mũi)"
)


def _teeth_grid() -> np.ndarray:
    x, y = np.meshgrid(np.arange(-20, 21), np.arange(-15, 16))
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])


def _sim_inputs(z: int = -1, jaw: str = "lower"):
    plan = ImplantPlan("standard", 4.0, 10.0, (5.0, 2.0, 0.0), (0.0, 0.0, float(z)), "none")
    return guide_step.simulated_drill_inputs(plan, _teeth_grid(), jaw)


def _valid_preset_dict() -> Dict[str, Any]:
    return json.loads(qc_step.DEFAULT_DRILL_SEQUENCE_QC_PRESET.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _make_fake_qt() -> ModuleType:
    """Minimal Qt stand-in matching the subset used by DrillProtocolPanel."""
    qt_mod = ModuleType("qt")

    class _SignalMixin:
        def __init__(self) -> None:
            self._slots: Dict[str, List[Any]] = {}

        def connect(self, sig: str, fn: Any) -> None:
            self._slots.setdefault(sig, []).append(fn)

        def disconnect(self, sig: str, fn: Any) -> None:
            if sig in self._slots and fn in self._slots[sig]:
                self._slots[sig].remove(fn)

        def _emit(self, sig: str, *args: Any) -> None:
            for fn in list(self._slots.get(sig, ())):
                fn(*args)

    class _QWidget(_SignalMixin):
        def __init__(self, parent: Any = None) -> None:
            super().__init__()
            self.parent = parent
            self.deleted = False

        def deleteLater(self) -> None:
            self.deleted = True

    class _QVBoxLayout:
        def __init__(self, widget: Any) -> None:
            self.widget = widget
            self.items: List[Any] = []

        def addWidget(self, item: Any) -> None:
            self.items.append(item)

    class _QLabel:
        def __init__(self) -> None:
            self.text = ""
            self.toolTip = ""
            self.text_format = None
            self.word_wrap = False

        def setTextFormat(self, fmt: Any) -> None:
            self.text_format = fmt

        def setWordWrap(self, flag: bool) -> None:
            self.word_wrap = flag

        def setToolTip(self, text: str) -> None:
            self.toolTip = text

        def setText(self, text: str) -> None:
            self.text = text

    class _QHeader:
        def __init__(self) -> None:
            self.hidden = False

        def hide(self) -> None:
            self.hidden = True

    class _QTableWidgetItem:
        def __init__(self, value: str) -> None:
            self.value = value

    class _QTableWidget(_SignalMixin):
        def __init__(self) -> None:
            super().__init__()
            self.rowCount = 0
            self.columnCount = 0
            self.headers: List[str] = []
            self.cells: Dict[Tuple[int, int], str] = {}
            self.current_row = -1
            self.current_col = -1
            self._vheader = _QHeader()

        def setEditTriggers(self, _v: Any) -> None:
            pass

        def setSelectionBehavior(self, _v: Any) -> None:
            pass

        def setSelectionMode(self, _v: Any) -> None:
            pass

        def setSortingEnabled(self, _v: Any) -> None:
            pass

        def verticalHeader(self) -> _QHeader:
            return self._vheader

        def setColumnCount(self, n: int) -> None:
            self.columnCount = int(n)

        def setHorizontalHeaderLabels(self, labels: List[str]) -> None:
            self.headers = list(labels)

        def setRowCount(self, n: int) -> None:
            self.rowCount = int(n)
            if n == 0:
                self.cells.clear()
                self.current_row = -1
                self.current_col = -1

        def setItem(self, row: int, col: int, item: _QTableWidgetItem) -> None:
            self.cells[(row, col)] = item.value

        def resizeColumnsToContents(self) -> None:
            pass

        def setCurrentCell(self, row: int, col: int) -> None:
            prev_row, prev_col = self.current_row, self.current_col
            self.current_row, self.current_col = int(row), int(col)
            self._emit("currentCellChanged(int,int,int,int)", row, col, prev_row, prev_col)

    qt_mod.QWidget = _QWidget
    qt_mod.QVBoxLayout = _QVBoxLayout
    qt_mod.QLabel = _QLabel
    qt_mod.QTableWidget = _QTableWidget
    qt_mod.QTableWidgetItem = _QTableWidgetItem
    qt_mod.Qt = SimpleNamespace(PlainText=0)
    qt_mod.QAbstractItemView = SimpleNamespace(NoEditTriggers=0, SelectRows=1, SingleSelection=1)
    return qt_mod


class _FakeScene:
    def __init__(self) -> None:
        self.nodes: List[Any] = []

    def RemoveNode(self, node: Any) -> None:
        if node in self.nodes:
            self.nodes.remove(node)
        node._scene = None


class _FakeModelNode:
    def __init__(self, scene: _FakeScene, name: str) -> None:
        self._scene: Optional[_FakeScene] = scene
        self.name = name
        self.save_with_scene = True
        scene.nodes.append(self)

    def GetScene(self) -> Optional[_FakeScene]:
        return self._scene

    def SetSaveWithScene(self, flag: bool) -> None:
        self.save_with_scene = bool(flag)


# =============================================================================
# 1. Preset schema, Opus B-3a disclaimer & Opus B-4 int->float conversion
# =============================================================================


def test_default_preset_loads_with_exact_schema_and_transparent_disclaimer() -> None:
    raw = _valid_preset_dict()
    assert raw["preset_id"] == "drill_sequence_qc_ivn"
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["requires_doctor_confirmation"] is True
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["status_label"] == "ESTIMATED"

    # Opus B-3(a): transparent disclosure of nominal assumptions, interference-only clearance, >1.0mm tip flag
    disclaimer = raw["disclaimer_vi"]
    assert "800" in disclaimer
    assert "true" in disclaimer
    assert "DrillSpec" in disclaimer
    assert "shank/key" in disclaimer or "Ø thân/khoá" in disclaimer
    assert "drill_tip_length_mm > 1.0" in disclaimer
    assert "ESTIMATED" in disclaimer

    preset = qc_step.load_drill_sequence_qc_preset()
    assert preset.preset_id == "drill_sequence_qc_ivn"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.requires_doctor_confirmation is True
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert type(preset.nominal_rpm) is float and preset.nominal_rpm == 800.0
    assert preset.assumed_irrigation is True
    assert type(preset.max_apical_overdrill_allowance_mm) is float
    assert preset.max_apical_overdrill_allowance_mm == 1.0
    assert isinstance(preset.thresholds, OsteotomySequenceThresholds)
    assert preset.thresholds.max_diameter_step_jump_mm == 1.0
    assert preset.thresholds.min_final_underprep_mm == 1.25
    assert preset.thresholds.max_final_overprep_mm == 0.0
    assert preset.thresholds.min_sleeve_radial_clearance_mm == 0.02
    assert preset.thresholds.max_sleeve_radial_play_mm == 2.0
    assert preset.thresholds.min_irrigation_clearance_mm == 0.02
    assert preset.thresholds.max_rpm == 1200.0
    assert preset.thresholds.require_irrigation is True


def test_loader_accepts_integer_json_numbers_and_coerces_to_exact_float(tmp_path: Path) -> None:
    data = _valid_preset_dict()
    data["parameters"]["nominal_rpm"] = 800
    data["parameters"]["max_rpm"] = 1200
    data["parameters"]["max_diameter_step_jump_mm"] = 1
    data["parameters"]["max_final_overprep_mm"] = 0
    data["parameters"]["max_sleeve_radial_play_mm"] = 2
    data["parameters"]["max_apical_overdrill_allowance_mm"] = 1
    path = _write_json(tmp_path / "int_preset.json", data)

    preset = qc_step.load_drill_sequence_qc_preset(path)
    assert type(preset.nominal_rpm) is float and preset.nominal_rpm == 800.0
    assert type(preset.thresholds.max_rpm) is float and preset.thresholds.max_rpm == 1200.0
    assert type(preset.thresholds.max_diameter_step_jump_mm) is float
    assert type(preset.thresholds.max_final_overprep_mm) is float
    assert type(preset.thresholds.max_sleeve_radial_play_mm) is float
    assert type(preset.max_apical_overdrill_allowance_mm) is float


# =============================================================================
# 2. Fail-closed F06 zero-echo preset loader
# =============================================================================


def test_loader_rejects_missing_unreadable_and_bad_path_types_with_zero_echo(tmp_path: Path) -> None:
    secret_missing = tmp_path / "PatientNguyenVanA_SECRET_999.json"
    with pytest.raises(qc_step.DrillSequenceQCStepError) as exc_info:
        qc_step.load_drill_sequence_qc_preset(secret_missing)
    assert "PatientNguyenVanA" not in str(exc_info.value)
    assert "SECRET_999" not in str(exc_info.value)

    bad_utf8 = tmp_path / "PatientBadUTF8_SECRET.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(qc_step.DrillSequenceQCStepError) as exc_info2:
        qc_step.load_drill_sequence_qc_preset(bad_utf8)
    assert "PatientBadUTF8" not in str(exc_info2.value)

    for bad_path in (123, True, False, "", "   ", object()):
        with pytest.raises(qc_step.DrillSequenceQCStepError):
            qc_step.load_drill_sequence_qc_preset(bad_path)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "raw_text",
    [
        '{"preset_id": "a", "parameters": {"nominal_rpm": NaN}}',
        '{"preset_id": "a", "parameters": {"nominal_rpm": Infinity}}',
        '{"preset_id": "a", "parameters": {"nominal_rpm": -Infinity}}',
        "not-valid-json{",
        "[1, 2, 3]",
    ],
)
def test_loader_rejects_non_finite_constants_and_malformed_json(tmp_path: Path, raw_text: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(raw_text, encoding="utf-8")
    with pytest.raises(qc_step.DrillSequenceQCStepError):
        qc_step.load_drill_sequence_qc_preset(path)


def test_loader_rejects_1e999_and_duplicate_keys(tmp_path: Path) -> None:
    valid_text = qc_step.DEFAULT_DRILL_SEQUENCE_QC_PRESET.read_text(encoding="utf-8")

    # 1e999 overflows IEEE-754 float64 to +inf without calling parse_constant
    overflow_text = valid_text.replace("800.0", "1e999")
    p_overflow = tmp_path / "overflow.json"
    p_overflow.write_text(overflow_text, encoding="utf-8")
    with pytest.raises(qc_step.DrillSequenceQCStepError):
        qc_step.load_drill_sequence_qc_preset(p_overflow)

    # Duplicate key at top level
    dup_top = valid_text.replace(
        '"preset_id": "drill_sequence_qc_ivn",',
        '"preset_id": "drill_sequence_qc_ivn", "preset_id": "drill_sequence_qc_ivn",',
    )
    p_dup_top = tmp_path / "dup_top.json"
    p_dup_top.write_text(dup_top, encoding="utf-8")
    with pytest.raises(qc_step.DrillSequenceQCStepError):
        qc_step.load_drill_sequence_qc_preset(p_dup_top)

    # Duplicate key inside parameters
    dup_param = valid_text.replace(
        '"max_rpm": 1200.0,',
        '"max_rpm": 1200.0, "max_rpm": 1200.0,',
    )
    p_dup_param = tmp_path / "dup_param.json"
    p_dup_param.write_text(dup_param, encoding="utf-8")
    with pytest.raises(qc_step.DrillSequenceQCStepError):
        qc_step.load_drill_sequence_qc_preset(p_dup_param)


@pytest.mark.parametrize("field", ["preset_id", "preset_source"])
@pytest.mark.parametrize(
    "bad_token",
    [
        "drill_sequence_qc_ivn\n",
        "ivn_estimated_no_bsr_formula\n",
        "bad token with space",
        "_leading_underscore",
        "",
        "A" * 65,
        "PatientName_SECRET",
        "HU_D1_BONE_SECRET",
    ],
)
def test_loader_rejects_bad_tokens_including_trailing_newline_with_zero_echo(
    tmp_path: Path, field: str, bad_token: str
) -> None:
    data = _valid_preset_dict()
    data[field] = bad_token
    path = _write_json(tmp_path / "bad_token.json", data)
    with pytest.raises(qc_step.DrillSequenceQCStepError) as exc_info:
        qc_step.load_drill_sequence_qc_preset(path)
    msg = str(exc_info.value)
    assert "SECRET" not in msg
    assert "PatientName" not in msg
    assert "\n" not in msg


def test_loader_rejects_bool_as_numeric_governance_tamper_keys_and_bounds(tmp_path: Path) -> None:
    # bool as numeric
    for key in (
        "max_diameter_step_jump_mm",
        "min_final_underprep_mm",
        "max_final_overprep_mm",
        "min_sleeve_radial_clearance_mm",
        "max_sleeve_radial_play_mm",
        "min_irrigation_clearance_mm",
        "max_rpm",
        "max_apical_overdrill_allowance_mm",
        "nominal_rpm",
    ):
        for bval in (True, False):
            data = _valid_preset_dict()
            data["parameters"][key] = bval
            path = _write_json(tmp_path / f"bool_{key}_{bval}.json", data)
            with pytest.raises(qc_step.DrillSequenceQCStepError):
                qc_step.load_drill_sequence_qc_preset(path)

    # non-bool for bool flags
    for bkey in ("require_irrigation", "assumed_irrigation"):
        for bad in (1, 0, "true", None):
            data = _valid_preset_dict()
            data["parameters"][bkey] = bad
            path = _write_json(tmp_path / f"nonbool_{bkey}.json", data)
            with pytest.raises(qc_step.DrillSequenceQCStepError):
                qc_step.load_drill_sequence_qc_preset(path)

    # Governance tampering
    for key, bad_val in (
        ("requires_doctor_confirmation", False),
        ("requires_doctor_confirmation", 1),
        ("requires_doctor_confirmation", "true"),
        ("evidence_tier", "VERIFIED"),
        ("review_mode", "approved"),
        ("status_label", "APPROVED"),
        ("disclaimer_vi", "   "),
    ):
        data = _valid_preset_dict()
        data[key] = bad_val
        path = _write_json(tmp_path / f"gov_{key}.json", data)
        with pytest.raises(qc_step.DrillSequenceQCStepError):
            qc_step.load_drill_sequence_qc_preset(path)

    # Missing & unknown keys (top-level & parameters) with zero echo
    data_miss_top = _valid_preset_dict()
    del data_miss_top["disclaimer_vi"]
    with pytest.raises(qc_step.DrillSequenceQCStepError):
        qc_step.load_drill_sequence_qc_preset(_write_json(tmp_path / "miss_top.json", data_miss_top))

    data_extra_top = _valid_preset_dict()
    data_extra_top["SecretTopKeyXYZ"] = 1
    with pytest.raises(qc_step.DrillSequenceQCStepError) as exc_top:
        qc_step.load_drill_sequence_qc_preset(_write_json(tmp_path / "extra_top.json", data_extra_top))
    assert "SecretTopKeyXYZ" not in str(exc_top.value)

    data_miss_p = _valid_preset_dict()
    del data_miss_p["parameters"]["nominal_rpm"]
    with pytest.raises(qc_step.DrillSequenceQCStepError):
        qc_step.load_drill_sequence_qc_preset(_write_json(tmp_path / "miss_p.json", data_miss_p))

    data_extra_p = _valid_preset_dict()
    data_extra_p["parameters"]["SecretParamKeyXYZ"] = 1.0
    with pytest.raises(qc_step.DrillSequenceQCStepError) as exc_p:
        qc_step.load_drill_sequence_qc_preset(_write_json(tmp_path / "extra_p.json", data_extra_p))
    assert "SecretParamKeyXYZ" not in str(exc_p.value)

    # Out-of-range parameters
    for updates in (
        {"nominal_rpm": 0.0},
        {"nominal_rpm": -50.0},
        {"max_rpm": 0.0},
        {"max_apical_overdrill_allowance_mm": -0.1},
        {"min_sleeve_radial_clearance_mm": -0.01},
        {"min_sleeve_radial_clearance_mm": 2.5, "max_sleeve_radial_play_mm": 2.0},
    ):
        data = _valid_preset_dict()
        data["parameters"].update(updates)
        with pytest.raises(qc_step.DrillSequenceQCStepError):
            qc_step.load_drill_sequence_qc_preset(_write_json(tmp_path / "range.json", data))


# =============================================================================
# 3. Adapter (`evaluate_drilling_sequence_with_preset`) & status formatting
# =============================================================================


@pytest.mark.parametrize("z,jaw", [(1, "upper"), (-1, "lower")])
def test_evaluate_simulated_drill_inputs_passes_with_exact_frame_and_disclosure(
    z: int, jaw: str
) -> None:
    demo, sleeve, kit, review, _opening = _sim_inputs(z, jaw)
    seq = build_drilling_sequence(demo, sleeve, kit, review)

    qc, diag, preset = qc_step.evaluate_drilling_sequence_with_preset(seq)
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.max_target_depth_mm_measured == 10.5
    assert qc.max_diameter_step_jump_mm_measured == 0.5
    assert qc.final_diameter_mm == 3.0
    assert all(step.is_countersink is False for step in qc.steps)
    assert all(step.rpm == 800.0 for step in qc.steps)
    assert diag["overall_status"] == "PASS"
    assert diag["case_tag"] == "step7_drill_qc"
    assert diag["review_graph_checked"] is False
    assert diag["review_graph_mutated"] is False
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True

    line = qc_step.format_drill_sequence_qc_status(qc, diag, preset)
    assert line.startswith("QC trình tự khoan: PASS · ESTIMATED · draft_ai")
    assert f"nguồn {preset.preset_source}" in line
    assert "ΔØ_max 0.50 mm" in line
    assert "Ø_cuối 3.00 mm" in line
    assert line.endswith(_EXPECTED_DISCLOSURE_800)


def test_evaluate_flags_step_jump_and_tip_overdrill_with_disclosure() -> None:
    demo, sleeve, kit, review, _opening = _sim_inputs(-1, "lower")

    # 1. Step jump > 1.0 mm (1.5 -> 2.8 jump = 1.3 mm)
    big_jump_kit = replace(
        kit,
        drills=(
            DrillSpec("sim-P", "pilot", 1.5, 18.0),
            DrillSpec("sim-T", "twist", 2.8, 26.0),
            DrillSpec("sim-F", "final", 3.0, 26.0),
        ),
    )
    seq_jump = build_drilling_sequence(demo, sleeve, big_jump_kit, review)
    qc_j, diag_j, preset_j = qc_step.evaluate_drilling_sequence_with_preset(seq_jump)
    assert qc_j.status == "FAIL"
    assert "DIAMETER_STEP_JUMP_EXCEEDED" in qc_j.failure_reasons
    assert diag_j["overall_status"] == "FAIL"
    line_j = qc_step.format_drill_sequence_qc_status(qc_j, diag_j, preset_j)
    assert "QC trình tự khoan: FAIL (DIAMETER_STEP_JUMP_EXCEEDED)" in line_j
    assert line_j.endswith(_EXPECTED_DISCLOSURE_800)

    # 2. Tip length > 1.0 mm (1.5 mm -> bone depth 11.5 > 11.0 mm budget)
    long_tip_kit = replace(
        kit,
        drill_tip_length_mm=1.5,
        available_drill_lengths_mm=(20.0, 26.0),
        drills=(
            DrillSpec("sim-P", "pilot", 2.0, 20.0),
            DrillSpec("sim-T", "twist", 2.5, 26.0),
            DrillSpec("sim-F", "final", 3.0, 26.0),
        ),
    )
    seq_tip = build_drilling_sequence(demo, sleeve, long_tip_kit, review)
    qc_t, diag_t, preset_t = qc_step.evaluate_drilling_sequence_with_preset(seq_tip)
    assert qc_t.status == "FAIL"
    assert "TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET" in qc_t.failure_reasons
    assert qc_t.max_target_depth_mm_measured == 11.5
    line_t = qc_step.format_drill_sequence_qc_status(qc_t, diag_t, preset_t)
    assert "TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET" in line_t
    assert line_t.endswith(_EXPECTED_DISCLOSURE_800)


def test_evaluate_exact_rational_boundary_and_frame_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    demo, sleeve, kit, review, _opening = _sim_inputs(-1, "lower")

    # Exact boundary equality: drill_tip_length_mm == 1.0 == max_apical_overdrill_allowance_mm
    exact_tip_kit = replace(
        kit,
        drill_tip_length_mm=1.0,
        available_drill_lengths_mm=(20.0, 26.0),
        drills=(
            DrillSpec("sim-P", "pilot", 2.0, 20.0),
            DrillSpec("sim-T", "twist", 2.5, 26.0),
            DrillSpec("sim-F", "final", 3.0, 26.0),
        ),
    )
    seq_exact = build_drilling_sequence(demo, sleeve, exact_tip_kit, review)
    qc_exact, diag_exact, _ = qc_step.evaluate_drilling_sequence_with_preset(seq_exact)
    assert qc_exact.status == "PASS" and diag_exact["overall_status"] == "PASS"
    assert qc_exact.max_target_depth_mm_measured == 11.0

    # Frame mismatch: tip_depth_mm - stack_f != target_f (detected even if validate() is bypassed)
    seq = build_drilling_sequence(demo, sleeve, kit, review)
    bad_step = replace(seq.steps[0], tip_depth_mm=seq.steps[0].tip_depth_mm + 0.25)
    mismatched_seq = replace(seq, steps=(bad_step,) + seq.steps[1:])
    monkeypatch.setattr(DrillingSequence, "validate", lambda self: None)
    with pytest.raises(qc_step.DrillSequenceQCStepError, match="frame mismatch"):
        qc_step.evaluate_drilling_sequence_with_preset(mismatched_seq)


def test_evaluate_rejects_invalid_sequence_types_and_tampered_sequence() -> None:
    with pytest.raises(qc_step.DrillSequenceQCStepError):
        qc_step.evaluate_drilling_sequence_with_preset(None)
    with pytest.raises(qc_step.DrillSequenceQCStepError):
        qc_step.evaluate_drilling_sequence_with_preset(SimpleNamespace(steps=()))

    demo, sleeve, kit, review, _opening = _sim_inputs(-1, "lower")
    seq = build_drilling_sequence(demo, sleeve, kit, review)
    tampered = replace(seq, requires_doctor_confirmation=False)
    with pytest.raises(qc_step.DrillSequenceQCStepError):
        qc_step.evaluate_drilling_sequence_with_preset(tampered)


def test_format_status_renders_em_dash_for_none_metrics_and_unknown_on_invalid() -> None:
    preset = qc_step.load_drill_sequence_qc_preset()
    none_qc = SimpleNamespace(max_diameter_step_jump_mm_measured=None, final_diameter_mm=None)
    line = qc_step.format_drill_sequence_qc_status(none_qc, {"overall_status": "PASS"}, preset)
    assert "ΔØ_max — · Ø_cuối —" in line
    assert line.endswith(_EXPECTED_DISCLOSURE_800)

    expected_unknown = (
        "QC trình tự khoan: UNKNOWN (không chứng nhận được) · ESTIMATED · draft_ai · cần bác sĩ xác nhận"
    )
    assert qc_step.format_drill_sequence_qc_status(None, None, None) == expected_unknown
    assert qc_step.format_drill_sequence_qc_status(none_qc, {"overall_status": "UNKNOWN"}, preset) == expected_unknown
    assert qc_step.format_drill_sequence_qc_status(none_qc, {"overall_status": "FAIL", "blocking_reasons": []}, preset) == expected_unknown


# =============================================================================
# 4. DrillProtocolPanel UI wiring lifecycle & ReviewGraph immutability
# =============================================================================


def test_drill_protocol_panel_lifecycle_pass_fail_and_malformed_preset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_qt = _make_fake_qt()
    fake_scene = _FakeScene()
    preview_events: List[Tuple[Optional[str], Optional[str]]] = []

    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    def _fake_model_node(verts: Any, faces: Any, *, name: str, color_rgb: Any) -> _FakeModelNode:
        assert len(verts) > 0 and len(faces) > 0
        return _FakeModelNode(fake_scene, name)

    monkeypatch.setattr(panel_mod, "model_node_from_mesh_lps", _fake_model_node)

    # Set up a ReviewGraph to prove zero mutation across full panel lifecycle
    graph = ReviewGraph()
    graph.add(Artifact("plan", "plan", 1, "draft_ai"))
    graph_before = deepcopy(vars(graph))

    demo, sleeve, kit, review, opening = _sim_inputs(-1, "lower")

    # 1. __init__ stores _qc_preset_path BEFORE clear() and clear() resets QC attributes
    panel = panel_mod.DrillProtocolPanel(qc_preset_path=qc_step.DEFAULT_DRILL_SEQUENCE_QC_PRESET)
    assert panel._qc_preset_path == qc_step.DEFAULT_DRILL_SEQUENCE_QC_PRESET
    assert panel.sequence is None
    assert panel.sequence_qc is None
    assert panel.sequence_qc_diagnostics is None
    assert panel.sequence_qc_error is None
    assert "BLOCKED" in panel.status.text

    # Wrap _preview to verify QC state is already populated BEFORE setCurrentCell(0, 0) triggers _preview
    orig_preview = panel._preview

    def _tracked_preview(row: int, col: int, prev: int, prev_col: int) -> None:
        qc_st = panel.sequence_qc.status if panel.sequence_qc is not None else None
        preview_events.append((qc_st, panel.sequence_qc_error))
        orig_preview(row, col, prev, prev_col)

    panel.table.disconnect(panel._selection_signal, orig_preview)
    panel.table.connect(panel._selection_signal, _tracked_preview)

    # 2. refresh PASS
    panel.refresh(demo, sleeve, kit, review, opening_direction_lps=opening)
    assert panel.sequence is not None
    assert panel.table.rowCount == 3
    assert panel.sequence_qc is not None and panel.sequence_qc.status == "PASS"
    assert panel.sequence_qc_diagnostics is not None
    assert panel.sequence_qc_diagnostics["overall_status"] == "PASS"
    assert panel.sequence_qc_error is None
    assert "QC trình tự khoan: PASS" in panel.status.text
    assert "Giả định RPM 800 & tưới nguội (chưa đo)" in panel.status.text
    assert "CHƯA kiểm dẫn hướng" in panel.status.text
    assert _EXPECTED_DISCLOSURE_800 in panel.status.toolTip
    assert len(panel.status.text.splitlines()) <= 4
    assert panel.preview_node is not None and panel.preview_node.GetScene() is fake_scene
    assert panel.preview_node.save_with_scene is False
    assert preview_events[-1] == ("PASS", None)

    # 3. refresh FAIL (tip length > 1.0 mm)
    long_tip_kit = replace(
        kit,
        drill_tip_length_mm=1.5,
        available_drill_lengths_mm=(20.0, 26.0),
        drills=(
            DrillSpec("sim-P", "pilot", 2.0, 20.0),
            DrillSpec("sim-T", "twist", 2.5, 26.0),
            DrillSpec("sim-F", "final", 3.0, 26.0),
        ),
    )
    panel.refresh(demo, sleeve, long_tip_kit, review, opening_direction_lps=opening)
    assert panel.sequence is not None
    assert panel.table.rowCount == 3
    assert panel.sequence_qc is not None and panel.sequence_qc.status == "FAIL"
    assert panel.sequence_qc_error is None
    assert "QC trình tự khoan: FAIL (TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET)" in panel.status.text
    assert "Giả định RPM 800 & tưới nguội (chưa đo)" in panel.status.text
    assert "CHƯA kiểm dẫn hướng" in panel.status.text
    assert _EXPECTED_DISCLOSURE_800 in panel.status.toolTip
    assert len(panel.status.text.splitlines()) <= 4
    assert panel.preview_node is not None and panel.preview_node.GetScene() is fake_scene
    assert preview_events[-1] == ("FAIL", None)

    # 4. refresh with malformed preset -> UNKNOWN + QC_UNAVAILABLE, zero echo, NEVER clears sequence/table/3D preview
    bad_preset = tmp_path / "PatientSecretBadPreset_777.json"
    bad_preset.write_text('{"preset_id": "PatientSecretLeak_888", "parameters": {"nominal_rpm": NaN}}', encoding="utf-8")
    panel.refresh(
        demo,
        sleeve,
        kit,
        review,
        opening_direction_lps=opening,
        qc_preset_path=bad_preset,
    )
    assert panel.sequence is not None
    assert panel.table.rowCount == 3
    assert panel.sequence_qc is None
    assert panel.sequence_qc_diagnostics is None
    assert panel.sequence_qc_error == "QC_UNAVAILABLE"
    assert "QC trình tự khoan: UNKNOWN" in panel.status.text
    assert "PatientSecretBadPreset_777" not in panel.status.text
    assert "PatientSecretLeak_888" not in panel.status.text
    assert panel.preview_node is not None and panel.preview_node.GetScene() is fake_scene
    assert preview_events[-1] == (None, "QC_UNAVAILABLE")

    # 5. clear() resets QC state and removes preview node
    panel.clear("Đổi ca")
    assert panel.sequence is None
    assert panel.sequence_qc is None
    assert panel.sequence_qc_diagnostics is None
    assert panel.sequence_qc_error is None
    assert panel.preview_node is None
    assert panel.table.rowCount == 0
    assert panel.status.text == "BLOCKED · Đổi ca"

    # 6. ReviewGraph untouched
    assert vars(graph) == graph_before


def test_slice_b_python_files_are_py39_ast_clean() -> None:
    targets = (
        _ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "drill_sequence_qc_step.py",
        _ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "drill_protocol_panel.py",
        Path(__file__).resolve(),
    )
    for fpath in targets:
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath), feature_version=(3, 9))
        assert tree is not None

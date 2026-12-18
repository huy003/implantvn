"""Wave 21 Slice A (#190): Wire V2-90 hollow print readiness QC into prosthetic_step & ProstheticPanel."""
from __future__ import annotations

from concurrent.futures import Future
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))

from ivn import frames  # noqa: E402
from ivn.print_model import (  # noqa: E402
    HollowPrintReadinessQC,
    PrintModel,
    PrintModelError,
)
from ImplantVNLib.logic import prosthetic_step as ps  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import prosthetic_panel as panel_mod  # noqa: E402


def _open_ios_patch(size_mm: float = 10.0, grid_n: int = 12) -> tuple:
    """Open outward-oriented rectangular IOS patch (>= 200 faces for prepare_open_ios)."""
    xs = np.linspace(0.0, size_mm, grid_n, dtype=np.float64)
    ys = np.linspace(0.0, size_mm, grid_n, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    # Mild dome (0.6 mm) keeps occlusal roof clean while preserving flat base.
    gz = 0.6 * np.sin(np.pi * gx / size_mm) * np.sin(np.pi * gy / size_mm)
    verts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    faces = []
    for i in range(grid_n - 1):
        for j in range(grid_n - 1):
            a = i * grid_n + j
            b = (i + 1) * grid_n + j
            c = (i + 1) * grid_n + (j + 1)
            d = i * grid_n + (j + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))
    return verts, np.asarray(faces, dtype=np.int64)


@pytest.fixture(scope="module")
def _ref_pass_case():
    v, f = _open_ios_patch(size_mm=10.0, grid_n=12)
    ref = ps.draft_print_model(v, f, 1.5, smooth_iterations=0, decimate_fraction=0.0)
    return v, f, ref


def _valid_preset_dict() -> dict:
    return json.loads(ps.DEFAULT_PRINT_READINESS_PRESET.read_text(encoding="utf-8"))


class _FakeLabel:
    def __init__(self) -> None:
        self.text = ""
        self.style = ""

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = text

    def setStyleSheet(self, style: str) -> None:  # noqa: N802
        self.style = style

    def clear(self) -> None:
        self.text = ""


class _FakeText:
    def __init__(self) -> None:
        self.text = ""

    def setPlainText(self, text: str) -> None:  # noqa: N802
        self.text = text


class _FakeDraftNode:
    def __init__(self) -> None:
        self.save_with_scene = True
        self.attrs = {}
        self.removed = False

    def SetSaveWithScene(self, flag: bool) -> None:  # noqa: N802
        self.save_with_scene = bool(flag)

    def SetAttribute(self, key: str, value: str) -> None:  # noqa: N802
        self.attrs[str(key)] = str(value)

    def GetScene(self):  # noqa: N802
        return None


def _make_panel_for_finish_print(monkeypatch):
    session = ShellSession()
    session.current_step = 6
    ios = Mock(key=1)
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda model: model.key)
    pan = panel_mod.ProstheticPanel(session, lambda: "SYNTHETIC-REVIEWER-1", lambda: None, lambda: ios)
    pan.print_label = _FakeLabel()
    pan.status_label = _FakeLabel()
    pan.report_text = _FakeText()
    created_nodes = []

    def fake_publish_draft(key, v, f, color):
        node = _FakeDraftNode()
        node.SetSaveWithScene(False)
        node.SetAttribute("ImplantVN.Provenance", "ESTIMATED · NHÁP · cần bác sĩ xác nhận")
        pan._draft_nodes[key] = node
        created_nodes.append(node)

    monkeypatch.setattr(pan, "_publish_draft", fake_publish_draft)
    return pan, session, created_nodes


# ---------------------------------------------------------------------------
# 1. Fail-closed F06 zero-echo preset loader tests
# ---------------------------------------------------------------------------


def test_default_print_readiness_preset_loads_cleanly():
    preset = ps.load_print_readiness_preset()
    assert preset.preset_id == "print_model_readiness_ivn"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.requires_doctor_confirmation is True
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.status_label == "ESTIMATED"
    assert preset.min_wall_thickness_mm == pytest.approx(1.0)
    assert preset.min_base_contact_area_mm2 == pytest.approx(50.0)
    assert preset.max_base_planarity_tol_mm == pytest.approx(0.35)
    assert preset.min_drain_radius_mm == pytest.approx(0.75)
    assert preset.min_mount_edge_margin_mm == pytest.approx(1.0)


def test_preset_loader_missing_file_zero_echo(tmp_path):
    secret_path = tmp_path / "SECRET_PATIENT_PATH_98765" / "missing_preset.json"
    with pytest.raises(ps.ProstheticStepError) as exc_info:
        ps.load_print_readiness_preset(secret_path)
    msg = str(exc_info.value)
    assert "SECRET_PATIENT_PATH_98765" not in msg
    assert "missing_preset.json" not in msg
    assert str(tmp_path) not in msg


@pytest.mark.parametrize("bad_path", [None, True, False, 123, ["a"]])
def test_preset_loader_bad_path_type_fails_closed(bad_path):
    with pytest.raises(ps.ProstheticStepError):
        ps.load_print_readiness_preset(bad_path)


@pytest.mark.parametrize("bad_literal", ["NaN", "Infinity", "-Infinity"])
def test_preset_loader_rejects_nan_and_infinity_zero_echo(tmp_path, bad_literal):
    p = tmp_path / "nan_preset.json"
    raw = ps.DEFAULT_PRINT_READINESS_PRESET.read_text(encoding="utf-8").replace("0.35", bad_literal)
    p.write_text(raw, encoding="utf-8")
    with pytest.raises(ps.ProstheticStepError) as exc_info:
        ps.load_print_readiness_preset(p)
    msg = str(exc_info.value)
    assert "nan_preset.json" not in msg
    assert str(tmp_path) not in msg


@pytest.mark.parametrize("bad_bool_val", [True, False])
def test_preset_loader_rejects_bool_as_number(tmp_path, bad_bool_val):
    data = _valid_preset_dict()
    data["parameters"]["min_wall_thickness_mm"] = bad_bool_val
    p = tmp_path / "bool_num.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ps.ProstheticStepError) as exc_info:
        ps.load_print_readiness_preset(p)
    msg = str(exc_info.value)
    assert "min_wall_thickness_mm" in msg
    assert "bool_num.json" not in msg


@pytest.mark.parametrize("bad_confirm", [False, "true", 1, None])
def test_preset_loader_rejects_non_true_doctor_confirmation(tmp_path, bad_confirm):
    data = _valid_preset_dict()
    data["requires_doctor_confirmation"] = bad_confirm
    p = tmp_path / "bad_confirm.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ps.ProstheticStepError) as exc_info:
        ps.load_print_readiness_preset(p)
    msg = str(exc_info.value)
    assert "requires_doctor_confirmation" in msg
    assert "bad_confirm.json" not in msg


def test_preset_loader_rejects_unknown_and_missing_keys_zero_echo(tmp_path):
    # Unknown top-level key with secret token must NOT be echoed
    data = _valid_preset_dict()
    data["SECRET_EXTRA_KEY_ABC"] = "SECRET_VALUE_XYZ"
    p1 = tmp_path / "extra_root.json"
    p1.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ps.ProstheticStepError) as exc_info:
        ps.load_print_readiness_preset(p1)
    msg = str(exc_info.value)
    assert "SECRET_EXTRA_KEY_ABC" not in msg
    assert "SECRET_VALUE_XYZ" not in msg
    assert "extra_root.json" not in msg

    # Unknown parameter key with secret token must NOT be echoed
    data2 = _valid_preset_dict()
    data2["parameters"]["SECRET_PARAM_KEY_777"] = 42.0
    p2 = tmp_path / "extra_param.json"
    p2.write_text(json.dumps(data2), encoding="utf-8")
    with pytest.raises(ps.ProstheticStepError) as exc_info2:
        ps.load_print_readiness_preset(p2)
    msg2 = str(exc_info2.value)
    assert "SECRET_PARAM_KEY_777" not in msg2
    assert "42.0" not in msg2

    # Missing required parameter key
    data3 = _valid_preset_dict()
    del data3["parameters"]["max_base_planarity_tol_mm"]
    p3 = tmp_path / "missing_param.json"
    p3.write_text(json.dumps(data3), encoding="utf-8")
    with pytest.raises(ps.ProstheticStepError) as exc_info3:
        ps.load_print_readiness_preset(p3)
    assert "max_base_planarity_tol_mm" in str(exc_info3.value)

    # Invalid value with secret token must NOT be echoed
    data4 = _valid_preset_dict()
    data4["preset_source"] = "SECRET_PHI_VALUE_999"
    data4["evidence_tier"] = "SECRET_TIER_888"
    p4 = tmp_path / "bad_val.json"
    p4.write_text(json.dumps(data4), encoding="utf-8")
    with pytest.raises(ps.ProstheticStepError) as exc_info4:
        ps.load_print_readiness_preset(p4)
    msg4 = str(exc_info4.value)
    assert "SECRET_TIER_888" not in msg4
    assert "SECRET_PHI_VALUE_999" not in msg4
    assert "evidence_tier" in msg4


def test_preset_loader_rejects_out_of_domain_numbers_and_duplicate_keys(tmp_path):
    for key, bad_val in (
        ("min_wall_thickness_mm", 0.0),
        ("min_wall_thickness_mm", -1.5),
        ("min_base_contact_area_mm2", 0.0),
        ("max_base_planarity_tol_mm", -0.01),
        ("min_drain_radius_mm", 0.0),
        ("min_mount_edge_margin_mm", -0.5),
    ):
        data = _valid_preset_dict()
        data["parameters"][key] = bad_val
        p = tmp_path / f"domain_{key}.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ps.ProstheticStepError) as exc_info:
            ps.load_print_readiness_preset(p)
        assert key in str(exc_info.value)
        assert str(bad_val) not in str(exc_info.value)

    p_dup = tmp_path / "dup.json"
    p_dup.write_text('{"preset_id": "a", "preset_id": "b"}', encoding="utf-8")
    with pytest.raises(ps.ProstheticStepError):
        ps.load_print_readiness_preset(p_dup)


# ---------------------------------------------------------------------------
# 2. draft_print_model wiring & SE(3) + 1000 mm invariance
# ---------------------------------------------------------------------------


def test_draft_print_model_populates_qc_and_is_se3_1000mm_invariant(_ref_pass_case):
    v, f, ref = _ref_pass_case

    assert type(ref) is PrintModel
    assert ref.status == "ESTIMATED"
    assert ref.requires_doctor_confirmation is True
    assert ref.readiness_preset_source == "ivn_estimated_no_bsr_formula"
    assert ref.build_plate_normal_lps is not None
    assert ref.base_plane_point_lps is not None
    assert ref.drain_center_lps is not None
    assert ref.base_plane_point_lps == ref.drain_center_lps
    assert np.linalg.norm(ref.build_plate_normal_lps) == pytest.approx(1.0, abs=1e-9)

    qc_ref = ref.readiness_qc
    assert type(qc_ref) is HollowPrintReadinessQC
    assert qc_ref.valid_drain_hole_count == 1
    assert qc_ref.vented_cavity_count == 1
    assert qc_ref.cavity_count == 1
    assert qc_ref.overall_status == "PASS"
    assert qc_ref.failed_checks == ()

    # Apply SO(3) rotation + 1000 mm translation (||t|| = 1732 mm)
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = Rotation.random(random_state=190).as_matrix()
    tf[:3, 3] = np.array([1000.0, -1000.0, 1000.0], dtype=np.float64)
    frames.assert_rigid(tf)

    moved = ps.draft_print_model(frames.apply(tf, v), f, 1.5, smooth_iterations=0, decimate_fraction=0.0)
    assert type(moved) is PrintModel
    qc_mov = moved.readiness_qc
    assert type(qc_mov) is HollowPrintReadinessQC
    assert qc_mov.valid_drain_hole_count == 1
    assert qc_mov.overall_status == qc_ref.overall_status
    assert qc_mov.failed_checks == qc_ref.failed_checks
    assert qc_mov.base_planarity_error_mm == pytest.approx(qc_ref.base_planarity_error_mm, abs=1e-4)
    assert qc_mov.base_contact_area_mm2 == pytest.approx(qc_ref.base_contact_area_mm2, rel=1e-3)
    assert qc_mov.measured_min_wall_thickness_mm == pytest.approx(
        qc_ref.measured_min_wall_thickness_mm, abs=1e-3
    )


# ---------------------------------------------------------------------------
# 3. Thin wall FAIL & ProstheticPanel._finish_print UI + ReviewGraph invariance
# ---------------------------------------------------------------------------


def test_thin_wall_fails_qc_and_panel_displays_fail_without_ok_style_or_graph_mutation(monkeypatch):
    v, f = _open_ios_patch(size_mm=6.0, grid_n=12)
    thin = ps.draft_print_model(v, f, 0.8, smooth_iterations=0, decimate_fraction=0.0)
    assert type(thin) is PrintModel
    assert thin.readiness_qc is not None
    assert thin.readiness_qc.overall_status == "FAIL"
    assert "wall_thickness" in thin.readiness_qc.failed_checks

    pan, session, created_nodes = _make_panel_for_finish_print(monkeypatch)
    graph = session.gate.graph
    snapshot = copy.deepcopy((graph.a, graph.log))

    fut = Future()
    fut.set_result(thin)
    pan._print_future = fut
    pan._finish_print()

    assert pan.last_print is thin
    assert "Euler 2" in pan.print_label.text
    assert "FAIL" in pan.print_label.text
    assert "wall_thickness" in pan.print_label.text
    assert "ivn_estimated_no_bsr_formula" in pan.print_label.text
    assert "cần bác sĩ xác nhận" in pan.print_label.text
    assert pan.status_label.style != panel_mod._OK_STYLE
    assert pan.status_label.style in (panel_mod._WARN_STYLE, panel_mod._ERR_STYLE)
    assert "FAIL" in pan.status_label.text
    assert len(created_nodes) == 1
    assert created_nodes[0].save_with_scene is False
    assert created_nodes[0].attrs["ImplantVN.PrintReadinessStatus"] == "FAIL"
    assert created_nodes[0].attrs["ImplantVN.PresetSource"] == "ivn_estimated_no_bsr_formula"
    assert (graph.a, graph.log) == snapshot


def test_pass_print_panel_finish_preserves_euler_sets_mrml_attrs_never_ok_style(monkeypatch, _ref_pass_case):
    _, _, ok_model = _ref_pass_case
    assert ok_model.readiness_qc is not None
    assert ok_model.readiness_qc.overall_status == "PASS"

    pan, session, created_nodes = _make_panel_for_finish_print(monkeypatch)
    graph = session.gate.graph
    snapshot = copy.deepcopy((graph.a, graph.log))

    fut = Future()
    fut.set_result(ok_model)
    pan._print_future = fut
    pan._finish_print()

    assert pan.last_print is ok_model
    assert "Euler 2" in pan.print_label.text
    assert "PASS" in pan.print_label.text
    assert "ivn_estimated_no_bsr_formula" in pan.print_label.text
    assert pan.status_label.style == panel_mod._WARN_STYLE
    assert pan.status_label.style != panel_mod._OK_STYLE
    assert len(created_nodes) == 1
    assert created_nodes[0].save_with_scene is False
    assert created_nodes[0].attrs["ImplantVN.PrintReadinessStatus"] == "PASS"
    assert created_nodes[0].attrs["ImplantVN.PresetSource"] == "ivn_estimated_no_bsr_formula"
    assert (graph.a, graph.log) == snapshot


# ---------------------------------------------------------------------------
# 4. PrintModelError from evaluate_hollow_print_readiness wraps fail-closed
# ---------------------------------------------------------------------------


def test_evaluate_print_readiness_error_wraps_into_prosthetic_step_error_zero_echo(monkeypatch, _ref_pass_case):
    import ivn.print_model as pm

    v, f, ref = _ref_pass_case

    def _boom(*_args, **_kwargs):
        raise PrintModelError("INTERNAL_SECRET_DIAG_4242")

    monkeypatch.setattr(pm, "hollow_print_model", lambda *_a, **_kw: ref)
    monkeypatch.setattr(pm, "evaluate_hollow_print_readiness", _boom)

    with pytest.raises(ps.ProstheticStepError) as exc_info:
        ps.draft_print_model(v, f, 1.5)
    msg = str(exc_info.value)
    assert "INTERNAL_SECRET_DIAG_4242" not in msg
    assert "PASS" not in msg

    # Verify panel handles the wrapped error fail-closed (no draft, _ERR_STYLE, never PASS)
    pan, session, created_nodes = _make_panel_for_finish_print(monkeypatch)
    graph = session.gate.graph
    snapshot = copy.deepcopy((graph.a, graph.log))
    fut = Future()
    fut.set_exception(exc_info.value)
    pan._print_future = fut
    pan._finish_print()

    assert pan.last_print is None
    assert not created_nodes
    assert pan.status_label.style == panel_mod._ERR_STYLE
    assert "PASS" not in pan.status_label.text
    assert "INTERNAL_SECRET_DIAG_4242" not in pan.status_label.text
    assert (graph.a, graph.log) == snapshot

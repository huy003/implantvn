"""Unit and integration tests for S3-UX-13 (3D surface rim, custom rim undercut, safety fixes)."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, List, Optional
from unittest.mock import Mock

import numpy as np
import pytest

from tests.test_audit_v214 import _bare_s7_panel

_ROOT = Path(__file__).resolve().parents[1]
_EXT = _ROOT / "slicer" / "ImplantVN"


@pytest.fixture(autouse=True)
def _slicer_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(_EXT))


def _make_curve_node(
    points: Any,
    *,
    defined_count: Optional[int] = None,
    node_id: str = "custom-rim-1",
    parent_tx: Any = None,
) -> Any:
    pts = [list(map(float, p)) for p in points]
    n_def = len(pts) if defined_count is None else int(defined_count)

    class _Curve:
        PositionDefined = 2
        PositionUndefined = 0

        def __init__(self) -> None:
            self.points = pts
            self.n_def = n_def
            self._id = node_id
            self._parent_tx = parent_tx
            self.save_with_scene = True
            self.removed_all = 0
            self.curve_type = None
            self.surface_node: Any = "UNSET"

        def GetID(self) -> str:  # noqa: N802
            return self._id

        def GetMTime(self) -> int:  # noqa: N802
            return 11

        def GetParentTransformNode(self) -> Any:  # noqa: N802
            return self._parent_tx

        def SetSaveWithScene(self, flag: bool) -> None:  # noqa: N802
            self.save_with_scene = bool(flag)

        def GetNumberOfControlPoints(self) -> int:  # noqa: N802
            return len(self.points)

        def GetNumberOfDefinedControlPoints(self) -> int:  # noqa: N802
            return self.n_def

        def GetNthControlPointPositionStatus(self, idx: int) -> int:  # noqa: N802
            return self.PositionDefined if idx < self.n_def else self.PositionUndefined

        def GetNthControlPointPositionWorld(self, idx: int, out: List[float]) -> bool:  # noqa: N802
            out[:] = self.points[idx]
            return True

        def RemoveAllControlPoints(self) -> None:  # noqa: N802
            self.removed_all += 1
            self.points.clear()
            self.n_def = 0

        def SetCurveTypeToShortestDistanceOnSurface(self, node: Any = None) -> None:  # noqa: N802
            self.curve_type = ("shortest", node)

        def SetAndObserveSurfaceConstraintNode(self, node: Any) -> None:  # noqa: N802
            self.surface_node = node

        def SetCurveTypeToLinear(self) -> None:  # noqa: N802
            self.curve_type = ("linear", None)

    return _Curve()


def _make_model_node(
    n_pts: int = 10,
    *,
    parent_tx: Any = None,
    scene: Any = object(),
    node_id: str = "ios-1",
) -> Any:
    pd = NS(GetNumberOfPoints=lambda: n_pts, GetMTime=lambda: 5) if n_pts >= 0 else None
    return NS(
        GetID=lambda: node_id,
        GetMTime=lambda: 5,
        GetPolyData=lambda: pd,
        GetParentTransformNode=lambda: parent_tx,
        GetScene=lambda: scene,
    )


def _make_s7_with_insertion(monkeypatch: pytest.MonkeyPatch) -> Any:
    from ImplantVNLib.ui import guide_export_panel as gep

    panel = _bare_s7_panel()
    ios_tx = object()
    ios_model = _make_model_node(20, parent_tx=ios_tx)
    panel.ios_provider = lambda: ios_model
    monkeypatch.setattr(gep, "registered_ios_key", lambda m: ("ios", 1) if m is not None else None)
    panel.insertion_mode = NS(currentIndex=0)
    panel.insertion_box = Mock()
    panel.insertion_status = Mock()
    panel.insertion_button = Mock()
    panel.clear_rim_button = Mock()
    panel.fields = {
        "undercut": (NS(text=""), "undercut"),
        "eps": (NS(text=""), "eps"),
    }
    panel.direction.setEnabled = Mock()
    panel.direction_spins = [Mock(value=v) for v in (0.0, 0.0, 1.0)]
    panel.drill_box = Mock()
    panel.session.select_step(7)
    panel.refresh()
    return panel


# ---------------------------------------------------------------------------
# 1. Surface constraint helper (1-arg, 0-arg fallback, clear/linear)
# ---------------------------------------------------------------------------
def test_bind_curve_surface_constraint_slicer5_variants() -> None:
    from ImplantVNLib.logic.guide_export_step import bind_curve_surface_constraint

    model = _make_model_node(6)

    # Variant A: 1-arg SetCurveTypeToShortestDistanceOnSurface(surface_node)
    calls_a: List[tuple] = []
    curve_a = NS(
        SetCurveTypeToShortestDistanceOnSurface=lambda m: calls_a.append(("shortest1", m)),
        SetAndObserveSurfaceConstraintNode=lambda m: calls_a.append(("observe", m)),
        SetCurveTypeToLinear=lambda: calls_a.append(("linear",)),
    )
    assert bind_curve_surface_constraint(curve_a, model) is True
    assert calls_a == [("shortest1", model)]

    # Variant B: 0-arg SetCurveTypeToShortestDistanceOnSurface() + SetAndObserveSurfaceConstraintNode
    calls_b: List[tuple] = []

    def _zero_arg() -> None:
        calls_b.append(("shortest0",))

    curve_b = NS(
        SetCurveTypeToShortestDistanceOnSurface=_zero_arg,
        SetAndObserveSurfaceConstraintNode=lambda m: calls_b.append(("observe", m)),
        SetCurveTypeToLinear=lambda: calls_b.append(("linear",)),
    )
    assert bind_curve_surface_constraint(curve_b, model) is True
    assert calls_b == [("shortest0",), ("observe", model)]

    # Variant C: missing / too-small surface clears constraint and switches to linear
    for bad_model in (None, _make_model_node(-1), _make_model_node(2)):
        calls_c: List[tuple] = []
        curve_c = NS(
            SetCurveTypeToShortestDistanceOnSurface=lambda m: calls_c.append(("shortest1", m)),
            SetAndObserveSurfaceConstraintNode=lambda m: calls_c.append(("observe", m)),
            SetCurveTypeToLinear=lambda: calls_c.append(("linear",)),
        )
        assert bind_curve_surface_constraint(curve_c, bad_model) is False
        assert calls_c == [("observe", None), ("linear",)]

    assert bind_curve_surface_constraint(None, model) is False


# ---------------------------------------------------------------------------
# 2. _draw_rim and _clear_rim ownership + surface selection + clinician guard
# ---------------------------------------------------------------------------
def test_draw_rim_guards_clinician_and_binds_surface_without_reparenting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _make_s7_with_insertion(monkeypatch)
    created: List[Any] = []

    def _add_node(cls_name: str, name: str) -> Any:
        assert cls_name == "vtkMRMLMarkupsClosedCurveNode"
        assert name == "IVN_GuideFootprint"
        c = _make_curve_node([], node_id="owned-1")
        created.append(c)
        return c

    monkeypatch.setitem(sys.modules, "slicer", NS(mrmlScene=NS(AddNewNodeByClass=_add_node)))

    # Non-clinician mode -> early return
    panel.session.layers = NS(mode="patient_consultation")
    panel._draw_rim()
    assert created == []
    panel._place.setPlaceModeEnabled.assert_not_called()

    # Clinician mode with registered auto IOS -> surface constrained, unparented, not saved
    panel.session.layers = NS(mode="clinician")
    auto_ios = panel.ios_provider()
    panel._draw_rim()
    assert len(created) == 1
    rim = created[0]
    assert rim.save_with_scene is False
    assert rim.GetParentTransformNode() is None
    assert rim.curve_type == ("shortest", auto_ios)
    assert any(n is rim for n in panel._owned_rim_nodes)
    panel._place.setPlaceModeEnabled.assert_called_with(True)

    # Manual IOS takes precedence even without a parent transform
    manual_ios = _make_model_node(8, parent_tx=None)
    panel.ios.setCurrentNode(manual_ios)
    panel._draw_rim()
    assert rim.curve_type == ("shortest", manual_ios)

    # Invalid manual IOS falls back to linear freehand with explicit Vietnamese status
    panel.ios.setCurrentNode(_make_model_node(2, parent_tx=None))
    panel._draw_rim()
    assert rim.surface_node is None
    assert rim.curve_type == ("linear", None)
    assert panel.status.text == "Chưa có IOS đã ghép — đang chấm đường viền tuyến tính tự do."
    panel._place.setPlaceModeEnabled.assert_called_with(True)


def test_draw_rim_checks_registration_panel_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.logic import reg_step

    panel = _make_s7_with_insertion(monkeypatch)
    created: List[Any] = []
    monkeypatch.setitem(
        sys.modules,
        "slicer",
        NS(mrmlScene=NS(AddNewNodeByClass=lambda _cls, _n: created.append(_make_curve_node([])) or created[-1])),
    )
    monkeypatch.setattr(reg_step, "auto_mesh_index", lambda _b: 0)
    auto_ios = panel.ios_provider()
    tx = auto_ios.GetParentTransformNode()
    # Mismatched _preview_pose is None -> must reject auto IOS constraint
    panel.session.registration_panel = NS(
        _bundle=panel.session.demo_bundle,
        _model=auto_ios,
        _transform_node=tx,
        _preview_pose=None,
        _mesh_index=1,
    )
    panel._draw_rim()
    assert created[0].curve_type == ("linear", None)
    assert panel.status.text == "Chưa có IOS đã ghép — đang chấm đường viền tuyến tính tự do."

    # Valid registration panel state -> binds constraint
    panel.session.registration_panel._preview_pose = object()
    panel._draw_rim()
    assert created[0].curve_type == ("shortest", auto_ios)


def test_clear_rim_mutates_only_owned_nodes_and_preserves_foreign_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _make_s7_with_insertion(monkeypatch)
    pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]

    # Owned rim node -> RemoveAllControlPoints called
    owned = _make_curve_node(pts, node_id="owned-rim")
    panel._owned_rim_nodes = [owned]
    panel._insertion_key = ("stale",)
    panel.rim.setCurrentNode(owned)
    panel._clear_rim()
    assert owned.removed_all == 1
    assert panel.rim.currentNode() is None
    assert panel._insertion_key is None
    panel._place.setPlaceModeEnabled.assert_called_with(False)

    # _suggestion_node alias -> RemoveAllControlPoints called
    sugg = _make_curve_node(pts, node_id="sugg-rim")
    panel._suggestion_node = sugg
    panel._insertion_key = ("stale-sugg",)
    panel.rim.setCurrentNode(sugg)
    panel._clear_rim()
    assert sugg.removed_all == 1
    assert panel.rim.currentNode() is None
    assert panel._insertion_key is None

    # Foreign user node -> NEVER mutated or deleted, only detached
    foreign = _make_curve_node(pts, node_id="user-foreign")
    foreign_scene = NS(RemoveNode=Mock())
    foreign.GetScene = lambda: foreign_scene
    panel._insertion_key = ("stale-foreign",)
    panel.rim.setCurrentNode(foreign)
    panel._clear_rim()
    assert foreign.removed_all == 0
    foreign_scene.RemoveNode.assert_not_called()
    assert panel.rim.currentNode() is None
    assert panel._insertion_key is None


# ---------------------------------------------------------------------------
# 3. Unlock undercut measurement for >=3-pt custom rim while keeping Preview locked
# ---------------------------------------------------------------------------
def test_custom_rim_unlocks_insertion_only_and_passes_edited_rim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _make_s7_with_insertion(monkeypatch)
    pts3 = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]

    # 2 points -> disabled (preserves test_v2_43)
    rim2 = _make_curve_node(pts3[:2], node_id="rim-2")
    panel.rim.setCurrentNode(rim2)
    assert not panel._custom_rim_ready()
    panel.insertion_button.setEnabled.assert_called_with(False)
    assert "tối thiểu 3 điểm" in panel.insertion_button.setToolTip.call_args.args[0]

    # 3 points with 1 undefined -> still disabled
    rim3_undef = _make_curve_node(pts3, defined_count=2, node_id="rim-3u")
    panel.rim.setCurrentNode(rim3_undef)
    assert not panel._custom_rim_ready()
    panel.insertion_button.setEnabled.assert_called_with(False)

    # 3 defined points -> insertion unlocked, _auto_mode stays False, default _options omits rim
    rim3 = _make_curve_node(pts3, node_id="rim-3")
    panel.rim.setCurrentNode(rim3)
    assert panel._custom_rim_ready() is True
    assert panel._auto_mode() is False
    panel.insertion_button.setEnabled.assert_called_with(True)
    assert panel._options().edited_rim is None
    assert panel._snapshot().guide_options.edited_rim is None
    snap_ins = panel._snapshot(for_insertion=True)
    assert snap_ins.guide_options.edited_rim is not None
    assert snap_ins.guide_options.edited_rim.shape == (3, 3)
    assert snap_ins.guide_options.edited_rim.flags.writeable is False

    # Other manual pickers still block insertion measurement
    panel.window.setCurrentNode(_make_curve_node(pts3[:2], node_id="win-1"))
    panel.insertion_button.setEnabled.assert_called_with(False)
    assert panel.insertion_button.setToolTip.call_args.args[0] == (
        "Đo vùng lẹm chỉ áp dụng khi bỏ chọn dữ liệu thủ công (IOS, trục, cửa sổ)."
    )
    panel.window.setCurrentNode(None)
    panel.insertion_button.setEnabled.assert_called_with(True)

    # _check_insertion submits snapshot WITH edited_rim
    captured: List[Any] = []
    monkeypatch.setattr(panel, "_registered_mesh", lambda: (np.zeros((3, 3)), np.array([[0, 1, 2]])))
    monkeypatch.setattr(panel, "_manual_offset_override", lambda: None)
    monkeypatch.setattr(panel, "_insertion_timer", Mock(), raising=False)
    panel._executor = NS(submit=lambda fn, *args: captured.append((fn, args)) or Mock(done=lambda: False, cancel=lambda: None))
    panel._check_insertion()
    assert len(captured) == 1
    submitted_snap = captured[0][1][0]
    assert submitted_snap.guide_options.edited_rim is not None
    assert submitted_snap.guide_options.edited_rim.shape == (3, 3)


def test_custom_rim_non_finite_fails_closed_in_insertion_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    panel = _make_s7_with_insertion(monkeypatch)
    rim_nan = _make_curve_node([(0.0, 0.0, 0.0), (1.0, float("nan"), 0.0), (0.0, 1.0, 0.0)])
    panel.rim.setCurrentNode(rim_nan)
    from ivn.frames import FrameError
    from ivn.guide_pipeline import GuidePipelineError

    with pytest.raises((GuidePipelineError, FrameError), match="NaN|vô cực|không hữu hạn"):
        panel._snapshot(for_insertion=True)


# ---------------------------------------------------------------------------
# 4. Geometric cropped-mesh containment check (analytic + non-convex arch)
# ---------------------------------------------------------------------------
def _u_shaped_arch_mesh() -> tuple:
    """Flat U-shaped horseshoe in XY (z=0), enclosing a concave empty gap at (0, 2)."""
    quads = [
        ((-6.0, -4.0), (6.0, -4.0), (6.0, -1.0), (-6.0, -1.0)),  # anterior bar
        ((-6.0, -1.0), (-3.0, -1.0), (-3.0, 6.0), (-6.0, 6.0)),  # left arm
        ((3.0, -1.0), (6.0, -1.0), (6.0, 6.0), (3.0, 6.0)),      # right arm
    ]
    verts: List[tuple] = []
    faces: List[tuple] = []
    for p0, p1, p2, p3 in quads:
        base = len(verts)
        verts.extend([(p0[0], p0[1], 0.0), (p1[0], p1[1], 0.0), (p2[0], p2[1], 0.0), (p3[0], p3[1], 0.0)])
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_assert_rim_within_cropped_mesh_analytic_and_non_convex() -> None:
    from ImplantVNLib.logic.guide_export_step import assert_rim_within_cropped_mesh
    from ivn.guide_pipeline import GuidePipelineError

    verts, faces = _u_shaped_arch_mesh()
    axis_z = (0.0, 0.0, 1.0)

    # Interior points on arch bars + exact boundary point (within 1e-6 mm) pass
    in_rim = np.array([[-4.5, 2.0, 1.0], [0.0, -2.5, -1.0], [6.0, -4.0, 0.5]])
    assert_rim_within_cropped_mesh(in_rim, verts, faces, axis_z)

    # Point in concave tongue space (inside convex hull and AABB!) MUST fail closed
    concave_rim = np.array([[-4.5, 2.0, 0.0], [0.0, 2.0, 0.0], [4.5, 2.0, 0.0]])
    with pytest.raises(GuidePipelineError, match="vượt ra ngoài"):
        assert_rim_within_cropped_mesh(concave_rim, verts, faces, axis_z)

    # Point 0.01 mm beyond outer edge MUST fail closed
    just_out = np.array([[-4.5, 2.0, 0.0], [6.01, -2.0, 0.0], [0.0, -2.5, 0.0]])
    with pytest.raises(GuidePipelineError, match="vượt ra ngoài"):
        assert_rim_within_cropped_mesh(just_out, verts, faces, axis_z)

    # Tilted projection axis works identically (invariant to orientation)
    rot_axis = (0.0, 0.0, -2.0)
    assert_rim_within_cropped_mesh(in_rim, verts, faces, rot_axis)

    # Invalid inputs fail closed
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(in_rim[:2], verts, faces, axis_z)
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(in_rim, verts, faces, (0.0, 0.0, 0.0))


def test_measure_pose_insertion_rejects_out_of_crop_edited_rim(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.logic import guide_export_step as step
    from ivn.guide_pipeline import GuidePipelineError

    verts, faces = _u_shaped_arch_mesh()
    closed = NS(
        vertices=verts,
        faces=faces,
        extension_mm=2.0,
        report={"is_closed": True, "n_boundary_loops": 0},
        site=NS(up_lps=np.array([0.0, 0.0, 1.0]), center_lps=np.zeros(3)),
    )
    monkeypatch.setattr(step, "prepare_pose", lambda *a, **kw: closed)
    oob_rim = np.array([[-4.5, 2.0, 0.0], [0.0, 2.0, 0.0], [4.5, 2.0, 0.0]])
    opts = step.GuideOptions(edited_rim=oob_rim)
    with pytest.raises(GuidePipelineError, match="vượt ra ngoài"):
        step.measure_pose_insertion((verts, faces), NS(length_mm=10.0), None, "lower", opts, 0.5, 0.05)


# ---------------------------------------------------------------------------
# 5. Cross-WP fixes: irrigation max tip depth, drill QC mismatch, C-stop None,
#    Audit step title, and main_shell delegation bridge
# ---------------------------------------------------------------------------
def test_irrigation_stackup_uses_max_tip_depth() -> None:
    from ImplantVNLib.logic.guide_export_step import build_irrigation_site_stackups

    res = NS(
        metadata={
            "sleeves": [
                {
                    "sleeve": {
                        "inner_diameter_mm": 5.0,
                        "height_mm": 4.0,
                        "offset_mm": 3.0,
                        "lip": {"height_mm": 1.0},
                    }
                }
            ]
        }
    )
    seq = NS(
        kit=NS(drill_tip_length_mm=0.8),
        steps=[NS(tip_depth_mm=28.5), NS(tip_depth_mm=23.0)],
    )
    rows = build_irrigation_site_stackups(res, [NS(length_mm=10.0)], drilling_sequence=seq)
    assert rows[0]["drill_stop_to_tip_mm"] == pytest.approx(28.5)


def test_drill_compact_status_rejects_unknown_prefix_and_status_mismatch() -> None:
    from ImplantVNLib.logic.drill_sequence_qc_step import _UNKNOWN_QC_STATUS
    from ImplantVNLib.ui import drill_protocol_panel as dpp

    qc_obj = NS(max_diameter_step_jump_mm_measured=0.5, final_diameter_mm=3.0)
    preset_obj = NS(nominal_rpm=800.0)

    # _UNKNOWN_QC_STATUS overrides even diag PASS
    txt_u, _ = dpp._format_compact_drill_status(
        "Title", "dữ liệu tổng hợp mô phỏng", _UNKNOWN_QC_STATUS, qc_obj, {"overall_status": "PASS"}, preset_obj
    )
    assert len(txt_u.splitlines()) == 2
    assert "QC trình tự khoan: UNKNOWN" in txt_u

    # PASS text vs FAIL diag -> UNKNOWN
    txt_m1, _ = dpp._format_compact_drill_status(
        "Title", "Kit", "QC trình tự khoan: PASS · chi tiết", qc_obj, {"overall_status": "FAIL", "blocking_reasons": ["X"]}, preset_obj
    )
    assert len(txt_m1.splitlines()) == 2
    assert "QC trình tự khoan: UNKNOWN" in txt_m1

    # FAIL text vs PASS diag -> UNKNOWN
    txt_m2, _ = dpp._format_compact_drill_status(
        "Title", "Kit", "QC trình tự khoan: FAIL (X)", qc_obj, {"overall_status": "PASS"}, preset_obj
    )
    assert len(txt_m2.splitlines()) == 2
    assert "QC trình tự khoan: UNKNOWN" in txt_m2

    # Consistent FAIL -> 4-line FAIL
    txt_f, _ = dpp._format_compact_drill_status(
        "Title", "Kit", "QC trình tự khoan: FAIL (STEP_JUMP)", qc_obj, {"overall_status": "FAIL", "blocking_reasons": ["STEP_JUMP"]}, preset_obj
    )
    assert len(txt_f.splitlines()) == 4
    assert "QC trình tự khoan: FAIL (STEP_JUMP)" in txt_f


def test_drill_preview_none_c_stop_does_not_clear_or_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.ui import drill_protocol_panel as dpp

    panel = object.__new__(dpp.DrillProtocolPanel)
    panel.sequence = NS(kit=NS(drill_stop=None))
    panel._opening = (0.0, 0.0, 1.0)
    panel.preview_node = None
    panel.clear = Mock()
    panel._remove_preview = Mock()
    panel.status = NS(text="QC trình tự khoan: PASS", setText=lambda t: setattr(panel.status, "text", t))
    build_spy = Mock(side_effect=AssertionError("must not call build_drill_stop_mesh"))
    monkeypatch.setattr(dpp, "build_drill_stop_mesh", build_spy)

    panel._preview(0, 0, -1, -1)
    panel.clear.assert_not_called()
    build_spy.assert_not_called()
    assert "Kit không dùng cữ C-stop rời" in panel.status.text
    assert "QC trình tự khoan: PASS" in panel.status.text


def test_main_shell_audit_title_and_delegation_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.logic import real_plan
    from ImplantVNLib.ui import main_shell as ms

    assert ms._AUDIT_STEP_SHORT_TITLES_VI["Ứng viên Implant, Thiếu xương & Mô phỏng ghép"] == (
        "Ứng viên trụ & Ghép xương"
    )

    # 1. impl returns sentinel -> returned verbatim
    sentinel = object()
    called: List[tuple] = []
    monkeypatch.setattr(
        real_plan,
        "build_verified_drilling_sequence_for_session_impl",
        lambda s, *, selected_kit_ref=None: called.append((s, selected_kit_ref)) or sentinel,
        raising=False,
    )
    fake_session = NS(is_real_case=lambda: True)
    assert ms.build_verified_drilling_sequence_for_session(fake_session, selected_kit_ref="kit-a") is sentinel
    assert called == [(fake_session, "kit-a")]

    # 2. impl returns None -> NO fallback to legacy body
    def _legacy_trap() -> Any:
        raise AssertionError("legacy body must not run when impl is present")

    trap_session = NS(is_real_case=_legacy_trap)
    monkeypatch.setattr(
        real_plan,
        "build_verified_drilling_sequence_for_session_impl",
        lambda _s, *, selected_kit_ref=None: None,
        raising=False,
    )
    assert ms.build_verified_drilling_sequence_for_session(trap_session) is None

    # 3. impl raises -> fail closed returning None, NO fallback
    def _boom(_s: Any, *, selected_kit_ref: Any = None) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        real_plan,
        "build_verified_drilling_sequence_for_session_impl",
        _boom,
        raising=False,
    )
    assert ms.build_verified_drilling_sequence_for_session(trap_session) is None


def test_touched_files_py39_ast_no_bare_except_and_no_host_paths() -> None:
    targets = [
        _ROOT / "slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py",
        _ROOT / "slicer/ImplantVN/ImplantVNLib/logic/guide_export_step.py",
        _ROOT / "slicer/ImplantVN/ImplantVNLib/ui/drill_protocol_panel.py",
        _ROOT / "slicer/ImplantVN/ImplantVNLib/ui/main_shell.py",
    ]
    for path in targets:
        src = path.read_text(encoding="utf-8")
        assert "/Users/" not in src, f"host path found in {path}"
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"bare except in {path}:{node.lineno}"

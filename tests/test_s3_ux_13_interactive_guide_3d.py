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


def test_clear_rim_and_clear_scene_follow_exact_five_step_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _make_s7_with_insertion(monkeypatch)
    pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]

    def _instrument_node(node_id: str, events: List[tuple]) -> Any:
        c = _make_curve_node(pts, node_id=node_id)
        orig_clear = c.RemoveAllControlPoints
        c.RemoveAllControlPoints = lambda: (events.append(("clear_pts", node_id)), orig_clear())  # type: ignore[method-assign]
        orig_obs = c.SetAndObserveSurfaceConstraintNode
        c.SetAndObserveSurfaceConstraintNode = lambda m: (events.append(("unbind", node_id, m)), orig_obs(m))  # type: ignore[method-assign]
        c.GetScene = lambda: NS(RemoveNode=lambda n: events.append(("remove_node", n.GetID())))  # type: ignore[attr-defined]
        return c

    # 1. _clear_rim exact 5-step order
    ev1: List[tuple] = []
    panel._place = NS(
        setPlaceModeEnabled=lambda flag: ev1.append(("place_enabled", flag)),
        setCurrentNode=lambda n: ev1.append(("place_node", None if n is None else n.GetID())),
    )
    orig_set_rim = panel.rim.setCurrentNode
    panel.rim.setCurrentNode = lambda n: (ev1.append(("rim_node", None if n is None else n.GetID())), orig_set_rim(n))
    owned1 = _instrument_node("owned-1", ev1)
    panel._owned_rim_nodes = [owned1]
    panel._suggestion_node = owned1
    panel._suggested_rim = owned1
    panel._suggestion = ("meta",)
    panel._insertion_key = ("stale",)
    orig_set_rim(owned1)
    ev1.clear()
    panel._clear_rim()
    assert ev1 == [
        ("place_enabled", False),
        ("place_node", None),
        ("rim_node", None),
        ("unbind", "owned-1", None),
        ("clear_pts", "owned-1"),
        ("remove_node", "owned-1"),
    ]
    assert panel._owned_rim_nodes == []
    assert panel._suggested_rim is None
    assert panel._suggestion is None
    assert panel._suggestion_node is None
    assert panel._insertion_key is None

    # 2. clear_scene exact 5-step order including _suggested_rim & _suggestion_node, preserving foreign
    ev2: List[tuple] = []
    panel._place = NS(
        setPlaceModeEnabled=lambda flag: ev2.append(("place_enabled", flag)),
        setCurrentNode=lambda n: ev2.append(("place_node", None if n is None else n.GetID())),
    )
    panel.rim.setCurrentNode = lambda n: (ev2.append(("rim_node", None if n is None else n.GetID())), orig_set_rim(n))
    panel._cancel_insertion = Mock()
    panel._dispose_drill = Mock()
    panel._watch = Mock()
    panel._cancel_suggestion = Mock()
    panel.cancel_package = Mock()
    panel._reset = Mock()
    sugg_node = _instrument_node("sugg-2", ev2)
    extra_sugg = _instrument_node("sugg-alias", ev2)
    foreign = _make_curve_node(pts, node_id="foreign-keep")
    foreign_scene = NS(RemoveNode=Mock())
    foreign.GetScene = lambda: foreign_scene
    panel._owned_rim_nodes = []
    panel._suggested_rim = sugg_node
    panel._suggestion = ("sugg-meta",)
    panel._suggestion_node = extra_sugg
    panel._insertion_key = ("stale-2",)
    orig_set_rim(sugg_node)
    ev2.clear()
    panel.clear_scene()
    assert ev2 == [
        ("place_enabled", False),
        ("place_node", None),
        ("rim_node", None),
        ("unbind", "sugg-2", None),
        ("clear_pts", "sugg-2"),
        ("remove_node", "sugg-2"),
        ("unbind", "sugg-alias", None),
        ("clear_pts", "sugg-alias"),
        ("remove_node", "sugg-alias"),
    ]
    assert panel._owned_rim_nodes == []
    assert panel._suggested_rim is None
    assert panel._suggestion is None
    assert panel._suggestion_node is None
    assert panel._insertion_key is None
    assert foreign.removed_all == 0
    foreign_scene.RemoveNode.assert_not_called()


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

    # Closed polygon strictly inside one bar (all closed edges including N-1->0 stay on mesh)
    in_rim = np.array([[-5.5, 5.0, 1.0], [-3.5, 5.0, -1.0], [-3.5, -3.5, 0.5], [-5.5, -3.5, 0.0]])
    assert_rim_within_cropped_mesh(in_rim, verts, faces, axis_z)

    # Point in concave tongue space (inside convex hull and AABB!) MUST fail closed
    concave_rim = np.array([[-4.5, 2.0, 0.0], [0.0, 2.0, 0.0], [4.5, 2.0, 0.0]])
    with pytest.raises(GuidePipelineError, match="vượt ra ngoài"):
        assert_rim_within_cropped_mesh(concave_rim, verts, faces, axis_z)

    # Wrap-around chord N-1 -> 0 crossing U-gap (ALL vertices inside bars!) MUST fail closed
    wrap_chord = np.array([[-4.5, 2.0, 0.0], [-4.5, -2.5, 0.0], [4.5, -2.5, 0.0], [4.5, 2.0, 0.0]])
    with pytest.raises(GuidePipelineError, match="vượt ra ngoài"):
        assert_rim_within_cropped_mesh(wrap_chord, verts, faces, axis_z)

    # Interior chord 0 -> 1 crossing U-gap (ALL vertices inside bars!) MUST fail closed
    mid_chord = np.roll(wrap_chord, 1, axis=0)
    with pytest.raises(GuidePipelineError, match="vượt ra ngoài"):
        assert_rim_within_cropped_mesh(mid_chord, verts, faces, axis_z)

    # Parallel edge |dw_k| < 1e-15 (exact boundary passes, 0.001 mm outside fails without zero-div)
    parallel_in = np.array([[-6.0, 5.0, 0.0], [-3.0, 5.0, 0.0], [-3.0, -4.0, 0.0], [-6.0, -4.0, 0.0]])
    assert_rim_within_cropped_mesh(parallel_in, verts, faces, axis_z)
    parallel_out = np.array([[-6.001, 5.0, 0.0], [-3.0, 5.0, 0.0], [-3.0, -4.0, 0.0], [-6.001, -4.0, 0.0]])
    with pytest.raises(GuidePipelineError, match="vượt ra ngoài"):
        assert_rim_within_cropped_mesh(parallel_out, verts, faces, axis_z)

    # Point 0.01 mm beyond outer edge MUST fail closed
    just_out = np.array([[-4.5, 2.0, 0.0], [-4.5, -2.5, 0.0], [6.01, -2.5, 0.0]])
    with pytest.raises(GuidePipelineError, match="vượt ra ngoài"):
        assert_rim_within_cropped_mesh(just_out, verts, faces, axis_z)

    # Tilted projection axis works identically (invariant to orientation)
    rot_axis = (0.0, 0.0, -2.0)
    assert_rim_within_cropped_mesh(in_rim, verts, faces, rot_axis)

    # Strict validation rejects bool, float faces, NaN, Inf, degenerate inputs
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(in_rim[:2], verts, faces, axis_z)
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(in_rim, verts, faces, (0.0, 0.0, 0.0))
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(in_rim, verts, faces.astype(np.float64), axis_z)
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(in_rim, verts, [[True, 1, 2]], axis_z)
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(in_rim, verts, [[0.0, 1.0, 2.0]], axis_z)
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(
            [[-5.5, 5.0, False], [-3.5, 5.0, 0.0], [-3.5, -3.5, 0.0]], verts, faces, axis_z
        )
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(
            [[-5.5, 5.0, float("nan")], [-3.5, 5.0, 0.0], [-3.5, -3.5, 0.0]], verts, faces, axis_z
        )
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(in_rim, verts, faces, (0.0, 0.0, float("inf")))
    with pytest.raises(GuidePipelineError):
        assert_rim_within_cropped_mesh(in_rim, verts, faces, (False, 0.0, 1.0))


def _analytic_patch_fixture(
    *,
    n_grid: int = 20,
    half_mm: float = 12.0,
    pinhole_center: Optional[tuple] = None,
    pinhole_skip_cells: int = 1,
    bowtie_at: Optional[tuple] = None,
) -> tuple:
    """Build triangulated quadratic surface z = 2 + 0.02 x^2 + 0.01 y^2 + 0.005 x y (CBCT_LPS, lower jaw)."""
    xs = np.linspace(-half_mm, half_mm, n_grid + 1)
    ys = np.linspace(-half_mm, half_mm, n_grid + 1)
    verts_l: List[tuple] = []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            z = 2.0 + 0.02 * x * x + 0.01 * y * y + 0.005 * x * y
            verts_l.append((float(x), float(y), float(z)))
    verts = np.asarray(verts_l, dtype=np.float64)
    stride = n_grid + 1
    skip = set()
    if pinhole_center is not None:
        ci, cj = pinhole_center
        for di in range(pinhole_skip_cells):
            for dj in range(pinhole_skip_cells):
                skip.add((ci + di, cj + dj))
    faces_l: List[tuple] = []
    for j in range(n_grid):
        for i in range(n_grid):
            if (i, j) in skip:
                continue
            v00 = j * stride + i
            v10 = v00 + 1
            v01 = v00 + stride
            v11 = v01 + 1
            if bowtie_at is not None and (i, j) in ((bowtie_at[0], bowtie_at[1]), (bowtie_at[0] + 1, bowtie_at[1] + 1)):
                continue
            faces_l.append((v00, v10, v11))
            faces_l.append((v00, v11, v01))
    faces = np.asarray(faces_l, dtype=np.int64)
    # Deterministic symmetric lower-jaw slab cloud (clean PCA +Z occlusal up)
    tx = np.linspace(-30.0, 30.0, 20)
    ty = np.linspace(-20.0, 20.0, 15)
    tz = np.linspace(0.0, 6.0, 4)
    gx, gy, gz = np.meshgrid(tx, ty, tz, indexing="ij")
    teeth = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    from ivn.decision.model import ImplantPlan

    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), "none")
    return verts, faces, plan, teeth


def test_measure_pose_insertion_rejects_out_of_crop_edited_rim() -> None:
    from ImplantVNLib.logic import guide_export_step as step
    from ivn.guide_pipeline import GuidePipelineError

    verts, faces = _u_shaped_arch_mesh()
    _, _, plan, teeth = _analytic_patch_fixture(n_grid=20)
    oob_rim = np.array([[-4.5, 2.0, 0.0], [0.0, 3.0, 0.0], [4.5, 2.0, 0.0]])
    opts = step.GuideOptions(edited_rim=oob_rim)
    with pytest.raises(GuidePipelineError, match="vượt ra ngoài"):
        step.measure_pose_insertion((verts, faces), plan, teeth, "lower", opts, 0.5, 0.05)


def test_closed_for_options_analytic_volume_and_zero_tjunctions() -> None:
    from ImplantVNLib.logic import guide_export_step as step
    from ivn import ios_close, mesh_selfint

    v, f, plan, teeth = _analytic_patch_fixture(n_grid=20, half_mm=12.0)
    rim = np.array([[-4.0, -4.0, 2.0], [4.0, -4.0, 2.0], [4.0, 4.0, 2.0], [-4.0, 4.0, 2.0]])
    preset = step.load_guide_preset()
    opts = step.GuideOptions(edited_rim=rim)
    closed = step._closed_for_options(
        (v, f), plan, teeth, "lower", preset, opts,
        preview=True, reference_up_lps=(0.0, 0.0, 1.0),
    )
    rep = closed.report
    assert rep["is_closed"] is True
    assert rep["n_boundary_loops"] == 0
    assert rep["base_smooth_iterations"] == 0
    assert rep["n_self_intersections_added"] == 0
    assert rep["n_pinholes_patched"] == 0
    assert rep["n_pinch_vertices_split"] == 0
    # Strict closed 2-manifold (0 T-junctions, 0 pinches)
    chi, vol = ios_close._validate_closed(closed.vertices, closed.faces)
    assert chi == 2
    assert vol > 0.0
    assert mesh_selfint.self_intersections(closed.vertices, closed.faces, check_patch=True)[0] == 0

    # Exact analytic volume over clipped box [-x_lim, x_lim] x [-y_lim, y_lim]
    lat = float(rep["lat_buf_mm"])
    x0, x1 = -4.0 - lat, 4.0 + lat
    y0, y1 = -4.0 - lat, 4.0 + lat
    z_base = -float(rep["w_base_mm"])
    # integral of (2 + 0.02 x^2 + 0.01 y^2 + 0.005 x y - z_base) dx dy
    vol_analytic = (
        ((2.0 - z_base) * (x1 - x0) + (0.02 / 3.0) * (x1**3 - x0**3)) * (y1 - y0)
        + (0.01 / 3.0) * (y1**3 - y0**3) * (x1 - x0)
        + (0.005 / 4.0) * (x1**2 - x0**2) * (y1**2 - y0**2)
    )
    assert vol == pytest.approx(vol_analytic, rel=2e-3)
    # Also verify exact closed-form volume on a planar tilted surface (discretization error = 0)
    z_plane = 2.0 + 0.1 * v[:, 0] - 0.05 * v[:, 1]
    vp = np.column_stack([v[:, 0], v[:, 1], z_plane])
    closed_p = step._closed_for_options(
        (vp, f), plan, teeth, "lower", preset, opts,
        preview=True, reference_up_lps=(0.0, 0.0, 1.0),
    )
    chi_p, vol_p = ios_close._validate_closed(closed_p.vertices, closed_p.faces)
    assert chi_p == 2
    assert closed_p.report["base_smooth_iterations"] == 0
    zb_p = -float(closed_p.report["w_base_mm"])
    # Symmetric box [-x1, x1] x [-y1, y1]: linear terms integrate to 0!
    vol_plane_exact = (2.0 - zb_p) * (x1 - x0) * (y1 - y0)
    assert vol_p == pytest.approx(vol_plane_exact, rel=1e-9)


def test_closed_for_options_scope_guards_and_self_intersecting_rim() -> None:
    from ImplantVNLib.logic import guide_export_step as step
    from ivn.decision.model import ImplantPlan
    from ivn.guide_pipeline import GuidePipelineError

    v, f, plan, teeth = _analytic_patch_fixture(n_grid=20, half_mm=12.0)
    preset = step.load_guide_preset()
    good_rim = np.array([[-3.0, -3.0, 2.0], [3.0, -3.0, 2.0], [3.0, 3.0, 2.0], [-3.0, 3.0, 2.0]])
    opts = step.GuideOptions(edited_rim=good_rim)

    # Multi-site & inspection windows rejected
    p2 = ImplantPlan("standard", 4.0, 10.0, (2.0, 0.0, -1.0), (0.0, 0.0, -1.0), "none")
    with pytest.raises(GuidePipelineError, match="multi-site|nhiều vị trí"):
        step._closed_for_options((v, f), plan, teeth, "lower", preset, opts, extra_plans=(p2,))
    with pytest.raises(GuidePipelineError, match="cửa sổ kiểm tra"):
        step._closed_for_options((v, f), plan, teeth, "lower", preset, opts, windows=(object(),))

    # Self-intersecting / degenerate / duplicate 2D rims rejected without modifying rim
    bad_rims = (
        np.array([[-3.0, -3.0, 2.0], [3.0, 3.0, 2.0], [3.0, -3.0, 2.0], [-3.0, 3.0, 2.0]]),  # bowtie crossing
        np.array([[-3.0, 0.0, 2.0], [0.0, 0.0, 2.0], [3.0, 0.0, 2.0]]),                       # collinear 0-area
        np.array([[-3.0, -3.0, 2.0], [3.0, -3.0, 2.0], [0.0, 0.0, 2.0], [3.0, 3.0, 2.0], [-3.0, 3.0, 2.0], [0.0, 0.0, 2.0]]),  # touching vertex
        np.array([[-3.0, -3.0, 2.0], [-3.0, -3.0, 2.0], [3.0, -3.0, 2.0], [0.0, 3.0, 2.0]]),  # duplicate vertex
    )
    for bad in bad_rims:
        snap = bad.copy()
        with pytest.raises(GuidePipelineError):
            step._closed_for_options((v, f), plan, teeth, "lower", preset, step.GuideOptions(edited_rim=bad))
        assert np.array_equal(bad, snap)

    # Opposite insertion direction rejected
    with pytest.raises(GuidePipelineError):
        step._closed_for_options(
            (v, f), plan, teeth, "lower", preset,
            step.GuideOptions(edited_rim=good_rim, insertion_direction=(0.0, 0.0, 1.0)),
        )


def test_closed_for_options_checks_rim_only_on_unpatched_ios(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.logic import guide_export_step as step

    v, f, plan, teeth = _analytic_patch_fixture(n_grid=20, half_mm=12.0)
    rim = np.array([[-3.0, -3.0, 2.0], [3.0, -3.0, 2.0], [3.0, 3.0, 2.0], [-3.0, 3.0, 2.0]])
    seen_face_counts: List[int] = []
    orig = step.assert_rim_within_cropped_mesh

    def _spy(rim_lps: Any, verts_lps: Any, faces: Any, axis_lps: Any) -> None:
        seen_face_counts.append(int(np.asarray(faces).shape[0]))
        return orig(rim_lps, verts_lps, faces, axis_lps)

    monkeypatch.setattr(step, "assert_rim_within_cropped_mesh", _spy)
    closed = step._closed_for_options(
        (v, f), plan, teeth, "lower", step.load_guide_preset(), step.GuideOptions(edited_rim=rim),
        preview=True, reference_up_lps=(0.0, 0.0, 1.0),
    )
    assert len(seen_face_counts) == 2
    assert seen_face_counts[0] == len(f)
    assert seen_face_counts[1] < len(closed.faces)  # Step B ran BEFORE artificial curtain/cap faces


def test_closed_for_options_pinhole_and_large_hole_rules() -> None:
    from ImplantVNLib.logic import guide_export_step as step
    from ivn import mesh_selfint
    from ivn.guide_pipeline import GuidePipelineError

    preset = step.load_guide_preset()
    rim = np.array([[-4.0, -4.0, 2.0], [4.0, -4.0, 2.0], [4.0, 4.0, 2.0], [-4.0, 4.0, 2.0]])

    # 1. Small pinhole (1x1 cell of 1.2 mm -> diag ~1.70 mm <= 2.0 mm) inside rim -> patched with ESTIMATED provenance
    v_ph, f_ph, plan, teeth = _analytic_patch_fixture(
        n_grid=20, half_mm=12.0, pinhole_center=(10, 10), pinhole_skip_cells=1
    )
    # Keep rim outside the pinhole cell [0, 1.2] x [0, 1.2] so Step A/B pass while pinhole is inside rim+shell
    rim_around_ph = np.array([[2.0, -2.0, 2.0], [5.0, -2.0, 2.0], [5.0, 3.0, 2.0], [2.0, 3.0, 2.0]])
    closed = step._closed_for_options(
        (v_ph, f_ph), plan, teeth, "lower", preset, step.GuideOptions(edited_rim=rim_around_ph),
        preview=True, reference_up_lps=(0.0, 0.0, 1.0),
    )
    rep = closed.report
    assert rep["n_pinholes_patched"] == 1
    assert 0.0 < rep["max_pinhole_diam_mm"] <= step.CUSTOM_RIM_MAX_PINHOLE_DIAM_MM
    assert rep["pinhole_max_threshold_mm"] == 2.0
    assert rep["pinhole_threshold_status"] == "ESTIMATED"
    assert rep["n_boundary_loops"] == 0
    assert mesh_selfint.self_intersections(closed.vertices, closed.faces, check_patch=True)[0] == 0

    # 2. Large hole (3x3 cells of 1.2 mm -> diag > 5 mm > 2.0 mm) touching rim+shell -> HARD_STOP
    v_big, f_big, plan, teeth = _analytic_patch_fixture(
        n_grid=20, half_mm=12.0, pinhole_center=(9, 9), pinhole_skip_cells=3
    )
    rim_next_to_big = np.array([[3.0, -2.0, 2.0], [6.0, -2.0, 2.0], [6.0, 3.0, 2.0], [3.0, 3.0, 2.0]])
    with pytest.raises(GuidePipelineError, match="HARD_STOP|Lỗ hổng"):
        step._closed_for_options(
            (v_big, f_big), plan, teeth, "lower", preset, step.GuideOptions(edited_rim=rim_next_to_big),
            preview=True, reference_up_lps=(0.0, 0.0, 1.0),
        )

    # 3. Large hole (> 2.0 mm) outside rim+shell but inside every valid lat_buf -> fail closed (never extrude tube)
    v_out, f_out, _plan_unused, teeth = _analytic_patch_fixture(
        n_grid=24, half_mm=15.0, pinhole_center=(14, 10), pinhole_skip_cells=3
    )
    from ivn.decision.model import ImplantPlan

    plan_wide = ImplantPlan("standard", 4.0, 10.0, (7.0, 0.0, -1.0), (0.0, 0.0, -1.0), "none")
    rim_left = np.array([[-9.0, -3.0, 2.0], [-5.0, -3.0, 2.0], [-5.0, 3.0, 2.0], [-9.0, 3.0, 2.0]])
    # Hole cells (14..16, 10..12) span x=[2.5, 6.25], y=[-2.5, 1.25]: outside rim_left+shell (x <= -1.62),
    # yet strictly inside anchor box [-9, 7] ± lat_buf for EVERY valid lat_buf (5.0, 6.5, 8.0).
    with pytest.raises(GuidePipelineError, match="Không đóng được"):
        step._closed_for_options(
            (v_out, f_out), plan_wide, teeth, "lower", preset, step.GuideOptions(edited_rim=rim_left),
            preview=True, reference_up_lps=(0.0, 0.0, 1.0),
        )


def test_split_pinch_zero_offset_and_mesh_selfint() -> None:
    from ImplantVNLib.logic import guide_export_step as step
    from ivn import ios_close, mesh_selfint
    from ivn.guide_pipeline import GuidePipelineError

    # (a) Two closed tetrahedra touching at a single vertex split at 0.0 mm -> selfint == 0
    v_tet = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)
    f_tet = np.array([
        [0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3],
        [0, 5, 4], [0, 4, 6], [0, 6, 5], [4, 5, 6],
    ], dtype=np.int64)
    assert ios_close._has_pinch(f_tet, len(v_tet)) is True
    v_sp, f_sp, n_split = step._split_pinch_vertices_zero_offset(v_tet, f_tet)
    assert n_split == 1
    assert ios_close._has_pinch(f_sp, len(v_sp)) is False
    assert np.array_equal(v_sp[-1], v_tet[0])  # exact 0.0 mm displacement
    assert mesh_selfint.self_intersections(v_sp, f_sp, check_patch=True)[0] == 0

    # (b) LOCK 7 order: patching two <= 2.0 mm pinholes touching at a bowtie resolves the pinch BEFORE _has_pinch
    preset = step.load_guide_preset()
    v_bw, f_bw, plan, teeth = _analytic_patch_fixture(n_grid=20, half_mm=12.0, bowtie_at=(10, 10))
    rim_side_in = np.array([[3.0, -2.0, 2.0], [6.0, -2.0, 2.0], [6.0, 2.0, 2.0], [3.0, 2.0, 2.0]])
    assert ios_close._has_pinch(f_bw, len(v_bw)) is True
    closed_resolved = step._closed_for_options(
        (v_bw, f_bw), plan, teeth, "lower", preset, step.GuideOptions(edited_rim=rim_side_in),
        preview=True, reference_up_lps=(0.0, 0.0, 1.0),
    )
    assert closed_resolved.report["n_pinholes_patched"] == 2
    assert closed_resolved.report["n_pinch_vertices_split"] == 0
    assert ios_close._has_pinch(closed_resolved.faces, len(closed_resolved.vertices)) is False

    def _attach_bowtie_tet(vv: np.ndarray, ff: np.ndarray, v_idx: int) -> tuple:
        cx, cy, cz = vv[v_idx]
        tet_v = np.array(
            [[cx + 0.5, cy, cz + 0.8], [cx, cy + 0.5, cz + 0.8], [cx - 0.5, cy - 0.5, cz + 0.8]],
            dtype=np.float64,
        )
        bt = len(vv)
        vv2 = np.vstack([vv, tet_v])
        ff2 = np.vstack([
            ff,
            np.array(
                [[v_idx, bt, bt + 1], [v_idx, bt + 1, bt + 2], [v_idx, bt + 2, bt], [bt, bt + 2, bt + 1]],
                dtype=np.int64,
            ),
        ])
        return vv2, ff2

    # (c) Remaining pinch vertex INSIDE rim+shell -> HARD_STOP
    v_pin_in, f_pin_in, plan_in, teeth_in = _analytic_patch_fixture(n_grid=20, half_mm=12.0)
    v_pin_in, f_pin_in = _attach_bowtie_tet(v_pin_in, f_pin_in, 11 * 21 + 11)  # (1.2, 1.2) within shell of rim_side_in
    assert ios_close._has_pinch(f_pin_in, len(v_pin_in)) is True
    with pytest.raises(GuidePipelineError, match="HARD_STOP|bowtie|đỉnh thắt"):
        step._closed_for_options(
            (v_pin_in, f_pin_in), plan_in, teeth_in, "lower", preset, step.GuideOptions(edited_rim=rim_side_in),
            preview=True, reference_up_lps=(0.0, 0.0, 1.0),
        )

    # (d) Remaining pinch vertex OUTSIDE rim+shell -> split with 0.0 mm offset, closed manifold, selfint == 0
    rim_far = np.array([[-10.0, -4.0, 2.0], [-6.0, -4.0, 2.0], [-6.0, 4.0, 2.0], [-10.0, 4.0, 2.0]])
    v_bw2, f_bw2, plan2, teeth2 = _analytic_patch_fixture(n_grid=26, half_mm=16.0)
    v_bw2, f_bw2 = _attach_bowtie_tet(v_bw2, f_bw2, 15 * 27 + 15)  # (2.46, 2.46): >8 mm from rim_far, inside box [-15, 5]
    assert ios_close._has_pinch(f_bw2, len(v_bw2)) is True
    closed_bw = step._closed_for_options(
        (v_bw2, f_bw2), plan2, teeth2, "lower", preset, step.GuideOptions(edited_rim=rim_far),
        preview=True, reference_up_lps=(0.0, 0.0, 1.0),
    )
    assert closed_bw.report["n_pinch_vertices_split"] == 1
    assert closed_bw.report["pinch_split_offset_mm"] == 0.0
    assert closed_bw.report["n_boundary_loops"] == 0
    assert ios_close._has_pinch(closed_bw.faces, len(closed_bw.vertices)) is False
    assert mesh_selfint.self_intersections(closed_bw.vertices, closed_bw.faces, check_patch=True)[0] == 0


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
    assert rows[0]["drill_tip_bevel_mm"] == pytest.approx(0.8)

    # bevel == 0.0 MUST PASS
    seq_zero = NS(kit=NS(drill_tip_length_mm=0.0), steps=[NS(tip_depth_mm=25.0)])
    rows_zero = build_irrigation_site_stackups(res, [NS(length_mm=10.0)], drilling_sequence=seq_zero)
    assert rows_zero[0]["drill_tip_bevel_mm"] == 0.0
    assert rows_zero[0]["drill_stop_to_tip_mm"] == pytest.approx(25.0)

    # None preserves fallback defaults
    seq_none = NS(kit=NS(drill_tip_length_mm=None), steps=[NS(tip_depth_mm=None)])
    rows_none = build_irrigation_site_stackups(res, [NS(length_mm=10.0)], drilling_sequence=seq_none)
    assert rows_none[0]["drill_tip_bevel_mm"] == pytest.approx(0.5)
    assert rows_none[0]["drill_stop_to_tip_mm"] == pytest.approx(18.5)

    # Adversarial values fail closed BEFORE max()
    from ivn.guide_pipeline import GuidePipelineError

    for bad_bevel in (-0.1, True, False, float("nan"), float("inf"), "0.5"):
        with pytest.raises(GuidePipelineError):
            build_irrigation_site_stackups(
                res, [NS(length_mm=10.0)],
                drilling_sequence=NS(kit=NS(drill_tip_length_mm=bad_bevel), steps=[NS(tip_depth_mm=25.0)]),
            )
    for bad_tip in (0.0, -5.0, True, False, float("nan"), float("inf"), "25"):
        with pytest.raises(GuidePipelineError):
            build_irrigation_site_stackups(
                res, [NS(length_mm=10.0)],
                drilling_sequence=NS(
                    kit=NS(drill_tip_length_mm=0.5),
                    steps=[NS(tip_depth_mm=28.0), NS(tip_depth_mm=bad_tip)],
                ),
            )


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
    panel.status = NS(
        text="QC trình tự khoan: PASS",
        toolTip="Chi tiết",
        setText=lambda t: setattr(panel.status, "text", t),
        setToolTip=lambda t: setattr(panel.status, "toolTip", t),
    )
    build_spy = Mock(side_effect=AssertionError("must not call build_drill_stop_mesh"))
    monkeypatch.setattr(dpp, "build_drill_stop_mesh", build_spy)

    panel._preview(0, 0, -1, -1)
    panel.clear.assert_not_called()
    build_spy.assert_not_called()
    assert "Kit không dùng cữ C-stop rời" in panel.status.text
    assert "QC trình tự khoan: PASS" in panel.status.text
    assert len(panel.status.text.splitlines()) == 2
    assert "Kit không dùng cữ C-stop rời" in panel.status.toolTip

    # 3-line status -> 4 lines; 4-line status stays <= 4 lines (appends to line 4) + always in toolTip
    for initial_lines, expected_count in (
        ("L1\nL2\nL3", 4),
        ("L1\nL2\nL3\nL4", 4),
    ):
        panel.status.text = initial_lines
        panel.status.toolTip = "Base tip"
        panel._preview(1, 0, 0, 0)
        out_lines = panel.status.text.splitlines()
        assert len(out_lines) == expected_count
        assert "Kit không dùng cữ C-stop rời" in out_lines[-1]
        assert "Kit không dùng cữ C-stop rời" in panel.status.toolTip
        if expected_count == 4 and "L4" in initial_lines:
            assert "L4 · Kit không dùng cữ C-stop rời" == out_lines[-1]
        # Repeat call is idempotent
        prev_txt, prev_tip = panel.status.text, panel.status.toolTip
        panel._preview(2, 0, 1, 0)
        assert panel.status.text == prev_txt
        assert panel.status.toolTip == prev_tip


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


def test_real_cases_custom_rim_5mm_8mm_and_none_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LOCK 13 + Nit 4: real_lower & real_upper 5mm/8mm custom rims + same-machine None baseline."""
    import os
    import shutil

    bundle_root = (os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR") or "").strip()
    if not bundle_root:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not set")
    root_p = Path(bundle_root)
    if not all((root_p / k / "manifest.json").is_file() for k in ("real_lower", "real_upper")):
        pytest.skip("real_lower/real_upper bundles unavailable")

    monkeypatch.syspath_prepend(str(_ROOT / "scripts"))
    from bench_a11_21_guide_speed import prepare
    from ivn import guide_pipeline as gp, ios_close, mesh_io, mesh_ops, mesh_selfint
    from ivn.decision.model import ImplantPlan
    from ImplantVNLib.logic import guide_export_step as ges
    from scripts import build_windows_native_dlls as nat_builder

    if not os.environ.get("IVN_SELFINT_LIB") and (
        sys.platform == "win32" or shutil.which("clang++") is not None or shutil.which("g++") is not None
    ):
        nat_dir = tmp_path / "native_tmp"
        nat_builder.verify_host_native_build(out_dir=nat_dir, strict_warnings=True)
        monkeypatch.setenv("IVN_SELFINT_LIB", str(next((nat_dir / "native" / "ivn_selfint").glob("*ivn_selfint*"))))
        monkeypatch.setenv("IVN_BVH_LIB", str(next((nat_dir / "native" / "ivn_bvh").glob("*ivn_bvh*"))))

    def _rim_circle(verts: np.ndarray, center: np.ndarray, d_vec: np.ndarray, rad: float, ox: float, oy: float) -> np.ndarray:
        e1, e2 = ios_close._roi_basis(d_vec)
        c = center + ox * e1 + oy * e2
        angs = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        pts = []
        for ang in angs:
            xy = (c @ e1 + rad * np.cos(ang)) * e1 + (c @ e2 + rad * np.sin(ang)) * e2 + (c @ d_vec) * d_vec
            d2 = np.hypot((verts @ e1) - (xy @ e1), (verts @ e2) - (xy @ e2))
            pts.append(verts[int(np.argmin(d2))].copy())
        return np.asarray(pts, dtype=np.float64)

    preset = ges.load_guide_preset()
    cases = (
        ("real_lower", (0.0, 0.0), (0.0, 2.0)),
        ("real_upper", (-2.0, 4.0), (-2.0, 4.0)),
    )
    for case_key, off_5mm, off_8mm in cases:
        data = prepare(case_key)
        verts, faces, teeth, jaw, prm = data["V"], data["F"], data["teeth"], data["jaw"], data["prm"]
        plan = ImplantPlan(
            "standard", 4.0, 10.0,
            tuple(float(x) for x in data["platform"]),
            tuple(float(x) for x in data["axis"]),
            "none",
        )
        # Nit 4: edited_rim=None baseline is bit-exact on the same machine & backend.
        opt_none = ges.GuideOptions()
        b1 = ges.measure_pose_insertion((verts, faces), plan, teeth, jaw, opt_none, 0.5, 0.05)
        b2 = ges.measure_pose_insertion((verts, faces), plan, teeth, jaw, opt_none, 0.5, 0.05)
        assert b1.check == b2.check
        assert np.array_equal(b1.closed_vertices_lps, b2.closed_vertices_lps)
        assert np.array_equal(b1.closed_faces, b2.closed_faces)

        surf = gp.axis_point_at_surface(plan.platform_lps, plan.axis_lps, verts, prm)
        ref_up = (0.0, 0.0, 1.0) if jaw == "lower" else (0.0, 0.0, -1.0)
        orient = gp.check_jaw_orientation(jaw, [plan.axis_lps], teeth_points_lps=teeth, reference_up_lps=ref_up)
        assert orient.status == "CONSISTENT" and orient.occlusal_up_lps is not None
        d_vec = -np.asarray(orient.occlusal_up_lps, dtype=np.float64)

        # 5 mm diameter rim: closure + undercut measurement pass with 0 boundary loops & 0 selfint
        rim5 = _rim_circle(verts, surf, d_vec, 2.5, off_5mm[0], off_5mm[1])
        opts5 = ges.GuideOptions(edited_rim=rim5)
        cl5 = ges._closed_for_options((verts, faces), plan, teeth, jaw, preset, opts5, preview=False)
        assert cl5.report["n_boundary_loops"] == 0
        assert cl5.report["n_self_intersections_added"] == 0
        assert set(cl5.report["artificial_face_labels"]) == {"pinhole_patch", "wall", "curtain", "bottom_cap"}
        est5 = ges.measure_pose_insertion((verts, faces), plan, teeth, jaw, opts5, 0.5, 0.05)
        assert est5.status == "ESTIMATED" and est5.check.passed is True

        # 8 mm diameter rim: closure + undercut measurement + full watertight STL export
        rim8 = _rim_circle(verts, surf, d_vec, 4.0, off_8mm[0], off_8mm[1])
        opts8 = ges.GuideOptions(edited_rim=rim8)
        cl8 = ges._closed_for_options((verts, faces), plan, teeth, jaw, preset, opts8, preview=False)
        assert cl8.report["n_boundary_loops"] == 0
        assert cl8.report["n_self_intersections_added"] == 0
        est8 = ges.measure_pose_insertion((verts, faces), plan, teeth, jaw, opts8, 0.5, 0.05)
        assert est8.status == "ESTIMATED" and est8.check.passed is True
        settings = gp.GuidePipelineSettings(jaw, 0.5, 0.05, 0.23, 1e-6, 1.0, thin_opening=True)
        out_dir = tmp_path / f"{case_key}_8mm"
        res8 = ges.run_pose_with_options((verts, faces), plan, teeth, settings, out_dir, None, True, opts8, preview=False)
        assert res8.stl_path.is_file() and res8.metadata["triangles_written"] > 0
        sv, sf = mesh_io.load_mesh(res8.stl_path)
        topo = mesh_ops.mesh_topology_report(sv, sf)
        assert topo.is_closed_manifold is True
        assert mesh_selfint.self_intersections(sv, sf, check_patch=True)[0] == 0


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

"""WP V2-72 tests: BSR 45-deg Ti-base emergence profile, KS steep-surface flag & Step 6 margin UX.

Covers:
1. BSR CAD!0x1802582e0 45-deg emergence profile cutter (r0 at z=0.01, r0+0.45 at z=-0.44,
   Euler=2, 0 self-intersections, outward normals, SE(3) invariance at ||t||=1000 mm,
   opt-in build_crown_on_tibase integration, fail-closed invalid inputs, +0x3f0 preset fix).
2. AUDIT-V207R KS steep-surface warning in ivn/crown_bottom.py (flat plane -> False,
   sharply folded isometric meshes & steep closed stump -> True, opt-in fail-closed, SE(3)).
3. Step 6 vtkMRMLMarkupsClosedCurveNode preview + live K21/V2-49 geodesic snapping on drag:
   100% ReviewGraph immutability, 0 observer leaks across step leave / pose / FDI / IOS /
   case switch / dispose(), preserving 100% of V2-68 and V2-40 invariants.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import prosthetic_step as ps  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import prosthetic_panel as panel_mod  # noqa: E402
from ivn import crown_bottom as cb  # noqa: E402
from ivn import crown_tibase as ct  # noqa: E402
from ivn.frames import apply, assert_rigid, lps_to_ras_points, ras_to_lps_points  # noqa: E402
from ivn.mesh_ops import mesh_topology_report  # noqa: E402
from ivn.mesh_selfint import self_intersections  # noqa: E402
from tests.crown_tibase_meshes import params as tb_params, uv_sphere, z_cylinder  # noqa: E402
from tests.margin_line_meshes import revolve  # noqa: E402
from tests.test_crown_bottom import cylinder as cb_cylinder, params as cb_params  # noqa: E402


def _se3_matrix(seed: int, translation_mm: float = 1000.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
    t_dir = rng.normal(size=3)
    t_dir /= np.linalg.norm(t_dir)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = t_dir * float(translation_mm)
    assert_rigid(mat)
    return mat


def _folded_grid(nx: int, ny: int, h_mm: float, fold_row: int, fold_angle_deg: float):
    jj, ii = np.mgrid[:ny, :nx]
    x = ii.astype(np.float64) * h_mm
    y = jj.astype(np.float64) * h_mm
    v = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size, dtype=np.float64)))
    y_hinge = float(fold_row) * h_mm
    ang = math.radians(float(fold_angle_deg))
    above = v[:, 1] > y_hinge
    dy = v[above, 1] - y_hinge
    v[above, 1] = y_hinge + dy * math.cos(ang)
    v[above, 2] = dy * math.sin(ang)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = nx * j + i
            faces.extend(((a, a + 1, a + nx + 1), (a, a + nx + 1, a + nx)))
    return v, np.asarray(faces, dtype=np.int64)


# =============================================================================
# 1. BSR 45-deg Ti-base emergence profile & preset metadata (+0x3f0)
# =============================================================================

def test_preset_metadata_corrects_0x3f0_and_preserves_backward_compat():
    raw = json.loads(ct.DEFAULT_TIBASE_PRESET.read_text(encoding="utf-8"))
    tb = raw["bsr_observations"]["crown_tibase"]
    min_thk = tb["parameters"]["min_thickness_mm"]
    assert min_thk["value"] == 0.5
    assert min_thk["bsr_offset"] == "+0x3f0"
    assert min_thk["bsr_r08_observed_h_mm"] == 0.3
    assert "+0x3f0" in min_thk["source"] and "Minimal thickness" in min_thk["source"]
    assert "shares source with cement_spacer" not in raw["case_parameters"]["gap_mm"]
    assert "+0x3f0" in raw["case_parameters"]["gap_mm"]

    ep_params = tb["emergence_profile"]["parameters"]
    assert ep_params["bevel_height_h_mm"]["value"] == 0.3
    assert ep_params["margin_z_offset_mm"]["value"] == 0.01
    assert ep_params["bevel_factor"]["value"] == 1.5
    assert ep_params["outer_scale"]["value"] == 4.0
    assert ep_params["sides"]["value"] == 200

    # Existing call remains 100% backward compatible (opt-in emergence profile is None).
    p_default = ct.load_crown_tibase_params(gap_mm=0.05)
    assert p_default.emergence_profile is None
    assert p_default.min_thickness_mm == 0.5

    # Opt-in via tibase_diameter_mm loads BSR emergence profile constants from preset.
    p_ep = ct.load_crown_tibase_params(gap_mm=0.05, tibase_diameter_mm=4.0)
    assert p_ep.emergence_profile is not None
    assert p_ep.emergence_profile.r0_mm == pytest.approx(2.0, abs=1e-12)
    assert p_ep.emergence_profile.bevel_outer_radius_mm == pytest.approx(2.45, abs=1e-12)
    assert p_ep.emergence_profile.bevel_bottom_z_mm == pytest.approx(-0.44, abs=1e-12)
    assert p_ep.emergence_profile.sides == 200

    with pytest.raises(ct.CrownTiBaseError):
        ct.load_crown_tibase_params(
            gap_mm=0.05,
            tibase_diameter_mm=4.0,
            emergence_profile=ct.EmergenceProfileSpec(tibase_diameter_mm=4.0),
        )


@pytest.mark.parametrize("diameter_mm", [3.0, 3.8, 4.5, 5.2])
@pytest.mark.parametrize("sides", [64, 200])
def test_emergence_profile_analytic_radii_topology_volume_and_zero_si(diameter_mm: float, sides: int):
    spec = ct.EmergenceProfileSpec(tibase_diameter_mm=diameter_mm, sides=sides)
    r0 = 0.5 * diameter_mm
    r_bevel = r0 + 0.45
    r_outer = 4.0 * r_bevel
    z_top = 4.0 * r_bevel + 0.01

    prof = ct.emergence_profile_rz(spec)
    assert prof.shape == (7, 2)
    np.testing.assert_allclose(prof[1], [r0, 0.01], atol=1e-12)
    np.testing.assert_allclose(prof[2], [r_bevel, -0.44], atol=1e-12)

    v, f = ct.emergence_profile_cutter_mesh(spec)
    rep = mesh_topology_report(v, f)
    assert rep.is_closed_manifold and rep.is_watertight and rep.is_oriented
    assert rep.n_components == 1
    assert rep.euler_characteristic == 2
    assert rep.n_zero_area_faces == 0
    assert rep.n_duplicate_vertices == 0
    assert rep.signed_volume is not None and rep.signed_volume > 0.0
    assert self_intersections(v, f, check_patch=True)[0] == 0

    rad = np.hypot(v[:, 0], v[:, 1])
    z = v[:, 2]
    ring_margin = (np.abs(z - 0.01) < 1e-12) & (rad > 1e-9)
    assert int(np.count_nonzero(ring_margin)) == sides
    assert float(np.max(np.abs(rad[ring_margin] - r0))) < 1e-6

    ring_bevel_inner = (np.abs(z - (-0.44)) < 1e-12) & (rad < 2.0 * r_bevel)
    assert int(np.count_nonzero(ring_bevel_inner)) == sides
    assert float(np.max(np.abs(rad[ring_bevel_inner] - r_bevel))) < 1e-6

    ring_outer_bot = (np.abs(z - (-0.44)) < 1e-12) & (rad > 2.0 * r_bevel)
    assert int(np.count_nonzero(ring_outer_bot)) == sides
    assert float(np.max(np.abs(rad[ring_outer_bot] - r_outer))) < 1e-6

    # Analytic exact N-gon revolution volume: outer cylinder minus lower 45-deg frustum cutout.
    ngon_pi = 0.5 * sides * math.sin(2.0 * math.pi / sides)
    expected_vol = (
        ngon_pi * (r_outer ** 2) * (z_top - (-0.44))
        - (ngon_pi / 3.0) * 0.45 * (r_bevel ** 2 + r_bevel * r0 + r0 ** 2)
    )
    assert rep.signed_volume == pytest.approx(expected_vol, rel=1e-10)


@pytest.mark.parametrize("seed", [11, 42, 72])
def test_emergence_profile_se3_invariance_1000mm(seed: int):
    spec = ct.EmergenceProfileSpec(tibase_diameter_mm=4.2, sides=120)
    r0 = 2.1
    v0, f0 = ct.emergence_profile_cutter_mesh(spec)
    rep0 = mesh_topology_report(v0, f0)

    mat = _se3_matrix(seed, translation_mm=1000.0)
    # 1. Rigid 4x4 transform_lps
    vt, ft = ct.emergence_profile_cutter_mesh(spec, transform_lps=mat)
    np.testing.assert_allclose(vt, apply(mat, v0), atol=1e-10)
    np.testing.assert_array_equal(ft, f0)
    rept = mesh_topology_report(vt, ft)
    assert rept.euler_characteristic == 2 and rept.is_closed_manifold
    assert rept.signed_volume == pytest.approx(rep0.signed_volume, rel=1e-9)
    assert self_intersections(vt, ft, check_patch=True)[0] == 0

    # 2. Origin + rotated axis in LPS (||t|| = 1000 mm)
    origin = mat[:3, 3]
    axis = mat[:3, 2]
    va, fa = ct.emergence_profile_cutter_mesh(spec, origin_lps=origin, axis_lps=axis)
    repa = mesh_topology_report(va, fa)
    assert repa.euler_characteristic == 2 and repa.is_closed_manifold
    assert repa.signed_volume == pytest.approx(rep0.signed_volume, rel=1e-9)
    assert self_intersections(va, fa, check_patch=True)[0] == 0

    rel = va - origin
    z_loc = rel @ axis
    r_loc = np.linalg.norm(rel - np.outer(z_loc, axis), axis=1)
    at_margin = (np.abs(z_loc - 0.01) < 1e-9) & (r_loc > 1e-6)
    at_bevel = (np.abs(z_loc - (-0.44)) < 1e-9) & (r_loc < 2.0 * (r0 + 0.45))
    assert float(np.max(np.abs(r_loc[at_margin] - r0))) < 1e-6
    assert float(np.max(np.abs(r_loc[at_bevel] - (r0 + 0.45)))) < 1e-6


def test_emergence_profile_fail_closed_invalid_inputs():
    bad_specs = [
        dict(tibase_diameter_mm=0.0),
        dict(tibase_diameter_mm=-4.0),
        dict(tibase_diameter_mm=float("nan")),
        dict(tibase_diameter_mm=float("inf")),
        dict(tibase_diameter_mm=True),
        dict(tibase_diameter_mm=4.0, bevel_height_h_mm=0.0),
        dict(tibase_diameter_mm=4.0, bevel_height_h_mm=-0.3),
        dict(tibase_diameter_mm=4.0, bevel_height_h_mm=float("nan")),
        dict(tibase_diameter_mm=4.0, margin_z_offset_mm=-0.01),
        dict(tibase_diameter_mm=4.0, bevel_factor=0.0),
        dict(tibase_diameter_mm=4.0, outer_scale=1.0),
        dict(tibase_diameter_mm=4.0, outer_scale=0.5),
        dict(tibase_diameter_mm=4.0, sides=2),
        dict(tibase_diameter_mm=4.0, sides=True),
    ]
    for kw in bad_specs:
        with pytest.raises(ct.CrownTiBaseError):
            ct.emergence_profile_cutter_mesh(ct.EmergenceProfileSpec(**kw))

    good = ct.EmergenceProfileSpec(tibase_diameter_mm=4.0, sides=32)
    with pytest.raises(ct.CrownTiBaseError):
        ct.emergence_profile_cutter_mesh("not-a-spec")  # type: ignore[arg-type]
    with pytest.raises(ct.CrownTiBaseError):
        ct.emergence_profile_cutter_mesh(good, origin_lps=[np.nan, 0.0, 0.0])
    with pytest.raises(ct.CrownTiBaseError):
        ct.emergence_profile_cutter_mesh(good, axis_lps=[0.0, 0.0, 0.0])
    bad_mat = np.diag([2.0, 1.0, 1.0, 1.0])
    with pytest.raises(ct.CrownTiBaseError):
        ct.emergence_profile_cutter_mesh(good, transform_lps=bad_mat)
    reflected = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ct.CrownTiBaseError):
        ct.emergence_profile_cutter_mesh(good, transform_lps=reflected)


def test_build_crown_on_tibase_with_opt_in_emergence_profile():
    crown = uv_sphere(3.0, [0.0, 0.0, 2.0], 24, 48)
    tb = z_cylinder(2.0, 0.0, 4.0, sides=64)
    axis_kw = dict(axis_lps=[0.0, 0.0, 1.0], axis_origin_lps=[0.0, 0.0, 0.0])
    ep = ct.EmergenceProfileSpec(tibase_diameter_mm=4.0, sides=200)

    res_no = ct.build_crown_on_tibase(*crown, *tb, **axis_kw, params=tb_params(chimney_reach="tibase_top"))
    res_ep = ct.build_crown_on_tibase(
        *crown,
        *tb,
        **axis_kw,
        params=tb_params(chimney_reach="tibase_top", emergence_profile=ep),
    )
    assert res_ep.closed and res_ep.n_components == 1 and res_ep.volume_mm3 > 0.0
    assert res_ep.volume_mm3 < res_no.volume_mm3  # 45-deg bevel trims excess apical M_thk shell
    assert any(op.get("step") == "merge_crown_emergence_profile" for op in res_ep.ops)
    assert res_ep.verification["emergence_profile"]["r0_mm"] == pytest.approx(2.0)
    assert res_ep.verification["emergence_profile"]["bevel_outer_radius_mm"] == pytest.approx(2.45)
    assert res_ep.verification["emergence_profile"]["bevel_bottom_z_mm"] == pytest.approx(-0.44)


# =============================================================================
# 2. AUDIT-V207R KS steep-surface warning in ivn/crown_bottom.py
# =============================================================================

def test_assess_steep_surface_flat_vs_folded_and_se3_invariance():
    v_flat, f_flat = _folded_grid(9, 9, 0.5, fold_row=4, fold_angle_deg=0.0)
    rep_flat = cb.assess_steep_surface(v_flat, f_flat)
    assert rep_flat["steep_surface_warning"] is False
    assert rep_flat["max_dihedral_deg"] == pytest.approx(0.0, abs=1e-12)
    assert rep_flat["n_steep_edges"] == 0
    assert rep_flat["ks_fold_error_indicator_mm"] == pytest.approx(0.0, abs=1e-12)

    prev_ind = 0.0
    for angle in (60.0, 90.0, 120.0, 150.0, 178.0):
        v_fold, f_fold = _folded_grid(9, 9, 0.5, fold_row=4, fold_angle_deg=angle)
        rep = cb.assess_steep_surface(v_fold, f_fold, steep_dihedral_deg=45.0)
        assert rep["steep_surface_warning"] is True
        assert rep["max_dihedral_deg"] == pytest.approx(angle, abs=1e-9)
        assert rep["n_steep_edges"] > 0
        assert rep["ks_fold_error_indicator_mm"] > prev_ind
        prev_ind = rep["ks_fold_error_indicator_mm"]

    # SE(3) invariance at ||t|| = 1000 mm
    v90, f90 = _folded_grid(9, 9, 0.5, fold_row=4, fold_angle_deg=90.0)
    mat = _se3_matrix(207, translation_mm=1000.0)
    rep_orig = cb.assess_steep_surface(v90, f90)
    rep_moved = cb.assess_steep_surface(apply(mat, v90), f90)
    assert rep_moved["steep_surface_warning"] == rep_orig["steep_surface_warning"] is True
    assert rep_moved["max_dihedral_deg"] == pytest.approx(rep_orig["max_dihedral_deg"], abs=1e-9)
    assert rep_moved["ks_fold_error_indicator_mm"] == pytest.approx(rep_orig["ks_fold_error_indicator_mm"], abs=1e-10)


def test_build_crown_bottom_steep_surface_warning_and_fail_closed():
    # Smooth cylinder -> active transition band dihedral = 7.5 deg -> False
    v_cyl, f_cyl, ids_cyl = cb_cylinder(R=2.0, H=4.0, zm=2.0, nth=48, dz=0.25)
    r_smooth = cb.build_crown_bottom(v_cyl, f_cyl, ids_cyl, cb_params())
    assert r_smooth.verification["steep_surface_warning"] is False
    assert r_smooth.verification["intaglio"]["steep_surface_warning"] is False
    assert r_smooth.provenance["steep_surface_warning"] is False
    assert r_smooth.verification["steep_surface"]["max_dihedral_deg"] == pytest.approx(7.5, abs=1e-5)

    # Sharp convex ridge (60 deg outward bend) inside active transition band -> passes concave gate, triggers warning!
    zs_lo = np.arange(0.0, 2.2 + 1e-9, 0.1)
    zs_hi = np.arange(2.3, 3.0 + 1e-9, 0.1)
    # Below z=2.2: vertical wall r=2.0; above z=2.2: steep inward taper dr/dz = -tan(60 deg) -> 60 deg convex crease at z=2.2
    taper = math.tan(math.radians(60.0))
    prof = (
        [(0.0, 0.0)]
        + [(2.0, float(z)) for z in zs_lo]
        + [(max(0.25, 2.0 - taper * (float(z) - 2.2)), float(z)) for z in zs_hi]
        + [(0.0, 3.0)]
    )
    v_steep, f_steep = revolve(np.asarray(prof, dtype=np.float64), 72)
    ids_steep = np.nonzero((np.abs(v_steep[:, 2] - 2.0) < 1e-9) & (np.hypot(v_steep[:, 0], v_steep[:, 1]) > 1e-6))[0]
    ids_steep = ids_steep[np.argsort(np.arctan2(v_steep[ids_steep, 1], v_steep[ids_steep, 0]))]

    p_warn = cb_params(
        spacing_mm=0.08,
        gap_tol_mm=0.08,
        max_grid_to_gap_ratio=0.95,
        max_edge_to_transition_ratio=1.0,
        no_cement_gap_mm=0.4,
        transition_len_mm=0.6,
        steep_dihedral_warning_deg=45.0,
        fail_on_steep_surface=False,
    )
    r_steep = cb.build_crown_bottom(v_steep, f_steep, ids_steep, p_warn)
    assert r_steep.verification["steep_surface_warning"] is True
    assert r_steep.verification["intaglio"]["steep_surface_warning"] is True
    assert r_steep.provenance["steep_surface_warning"] is True
    assert r_steep.verification["steep_surface"]["max_dihedral_deg"] >= 55.0

    # Opt-in fail-closed raises CrownBottomError on the exact same steep surface
    p_fail = cb_params(
        spacing_mm=0.08,
        gap_tol_mm=0.08,
        max_grid_to_gap_ratio=0.95,
        max_edge_to_transition_ratio=1.0,
        no_cement_gap_mm=0.4,
        transition_len_mm=0.6,
        steep_dihedral_warning_deg=45.0,
        fail_on_steep_surface=True,
    )
    with pytest.raises(cb.CrownBottomError, match="gấp gắt"):
        cb.build_crown_bottom(v_steep, f_steep, ids_steep, p_fail)


def test_assess_steep_surface_fail_closed_invalid_inputs():
    v, f = _folded_grid(5, 5, 0.5, fold_row=2, fold_angle_deg=0.0)
    for bad in (0.0, -5.0, 180.0, float("nan"), True, "45"):
        with pytest.raises(cb.CrownBottomError):
            cb.assess_steep_surface(v, f, steep_dihedral_deg=bad)  # type: ignore[arg-type]
    with pytest.raises(cb.CrownBottomError):
        cb.assess_steep_surface(v, f, seed_vertex_ids=[0, 1], cutoff_mm=None)
    # Non-manifold edge shared by 3 distinct triangles
    v_nm = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64)
    f_nm = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    with pytest.raises(cb.CrownBottomError, match="đa tạp"):
        cb.assess_steep_surface(v_nm, f_nm)
    with pytest.raises(cb.CrownBottomError):
        cb_params(steep_dihedral_warning_deg=0.0).validate()
    with pytest.raises(cb.CrownBottomError):
        cb_params(fail_on_steep_surface=1).validate()  # type: ignore[arg-type]


# =============================================================================
# 3. Step 6 vtkMRMLMarkupsClosedCurveNode preview, live K21 drag & 0 leaks
# =============================================================================

class _FakeScene:
    def __init__(self):
        self.nodes = []
        self.removed = []

    def add(self, node):
        node._scene = self
        self.nodes.append(node)
        return node

    def RemoveNode(self, node):  # noqa: N802
        self.removed.append(node)
        if node in self.nodes:
            self.nodes.remove(node)
        node._scene = None


class _FakeClosedCurveNode:
    """In-memory stand-in for vtkMRMLMarkupsClosedCurveNode with real observer dispatch."""

    PointModifiedEvent = 1001
    PointEndInteractionEvent = 1002
    PointAddedEvent = 1003
    PointRemovedEvent = 1004
    PointPositionDefinedEvent = 1005
    PointPositionUndefinedEvent = 1006
    TransformModifiedEvent = 1007

    def __init__(self, name: str = "Curve", points_ras=None, scene: _FakeScene | None = None):
        self.name = name
        self.points_ras = [list(map(float, p)) for p in ([] if points_ras is None else points_ras)]
        self._scene = scene
        if scene is not None:
            scene.add(self)
        self.save_with_scene = True
        self.locked = False
        self.curve_type = None
        self.attributes = {}
        self.observers: dict[int, tuple[int, object]] = {}
        self.removed_tags: list[int] = []
        self._next_tag = 1
        self._display = NS(
            GetScene=lambda: self._scene,
            SetSelectedColor=Mock(),
            SetColor=Mock(),
            SetSaveWithScene=Mock(),
        )

    def GetScene(self):  # noqa: N802
        return self._scene

    def GetDisplayNode(self):  # noqa: N802
        return self._display

    def SetSaveWithScene(self, flag: bool):  # noqa: N802
        self.save_with_scene = bool(flag)

    def SetLocked(self, flag: bool):  # noqa: N802
        self.locked = bool(flag)

    def SetAttribute(self, key: str, value: str):  # noqa: N802
        self.attributes[key] = value

    def SetCurveTypeToLinear(self):  # noqa: N802
        self.curve_type = "linear"

    def StartModify(self):  # noqa: N802
        return 1

    def EndModify(self, _state):  # noqa: N802
        pass

    def RemoveAllControlPoints(self):  # noqa: N802
        self.points_ras.clear()

    def AddControlPointWorld(self, pt):  # noqa: N802
        self.points_ras.append([float(pt[0]), float(pt[1]), float(pt[2])])

    def GetNumberOfControlPoints(self):  # noqa: N802
        return len(self.points_ras)

    def GetNthControlPointPositionWorld(self, i: int, out):  # noqa: N802
        out[:] = list(self.points_ras[i])

    def AddObserver(self, event, callback):  # noqa: N802
        tag = self._next_tag
        self._next_tag += 1
        self.observers[tag] = (event, callback)
        return tag

    def RemoveObserver(self, tag: int):  # noqa: N802
        self.removed_tags.append(tag)
        self.observers.pop(tag, None)

    def move_point_ras(self, index: int, new_pos_ras, *, event: int | None = None):
        self.points_ras[index] = [float(x) for x in new_pos_ras]
        ev = self.PointModifiedEvent if event is None else event
        for _, (reg_ev, cb_fn) in list(self.observers.items()):
            if reg_ev == ev:
                cb_fn(self, ev)


def _open_ios_dome(radius: float = 4.0, n_r: int = 16, n_th: int = 48):
    """Open smooth dome mesh simulating a local tooth surface on an IOS scan."""
    rings_r = np.linspace(0.4, radius, n_r)
    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    verts = [[0.0, 0.0, 3.0]]
    for r in rings_r:
        z = 3.0 - 0.12 * r * r
        for a in th:
            verts.append([r * math.cos(a), r * math.sin(a), z])
    v = np.asarray(verts, dtype=np.float64)
    faces = []
    for j in range(n_th):
        faces.append([0, 1 + j, 1 + (j + 1) % n_th])
    for i in range(n_r - 1):
        b0 = 1 + i * n_th
        b1 = 1 + (i + 1) * n_th
        for j in range(n_th):
            jn = (j + 1) % n_th
            faces.append([b0 + j, b1 + j, b1 + jn])
            faces.append([b0 + j, b1 + jn, b0 + jn])
    return v, np.asarray(faces, dtype=np.int64)


def test_snap_margin_curve_geodesic_snaps_on_open_ios_and_updates_on_drag():
    v, f = _open_ios_dome()
    # Add a zero-area degenerate face to confirm local zero-area filtering works cleanly.
    f_with_deg = np.vstack([f, [[0, 1, 1]]])
    ring_r = 2.0
    z_ring = 3.0 - 0.12 * ring_r * ring_r
    angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    ctrl_lps = np.column_stack([ring_r * np.cos(angles), ring_r * np.sin(angles), np.full(6, z_ring + 0.15)])

    res1 = ps.snap_margin_curve_geodesic(v, f_with_deg, ctrl_lps)
    assert res1.closed is True
    assert res1.geodesic_method == "dijkstra_ks"
    assert res1.status == "ESTIMATED" and res1.label == "RESEARCH ONLY"
    assert res1.requires_doctor_confirmation is True and res1.review_status == "draft"
    assert res1.steep_surface_warning is False
    # Every curve point is an exact vertex of the surface mesh
    np.testing.assert_array_equal(res1.curve_points_lps, v[res1.vertex_ids])
    np.testing.assert_array_equal(res1.control_points_lps, v[res1.control_vertex_ids])
    # Consecutive vertices along closed curve are connected mesh edges
    graph, _ = cb._edge_graph(v, f)
    for idx in range(len(res1.vertex_ids)):
        u = int(res1.vertex_ids[idx])
        w = int(res1.vertex_ids[(idx + 1) % len(res1.vertex_ids)])
        assert graph[u, w] > 0.0

    # Drag control point 0 outward from r=2.0 to r=3.2 -> curve adapts immediately
    ctrl_dragged = ctrl_lps.copy()
    r_new = 3.2
    ctrl_dragged[0] = [r_new, 0.0, 3.0 - 0.12 * r_new * r_new + 0.1]
    res2 = ps.snap_margin_curve_geodesic(v, f_with_deg, ctrl_dragged)
    assert res2.control_vertex_ids[0] != res1.control_vertex_ids[0]
    assert res2.total_length_mm > res1.total_length_mm
    np.testing.assert_array_equal(res2.curve_points_lps, v[res2.vertex_ids])

    # SLICER_RAS roundtrip via ivn.frames
    res_ras = ps.snap_margin_curve_geodesic(
        lps_to_ras_points(v), f, lps_to_ras_points(ctrl_lps), frame="SLICER_RAS"
    )
    np.testing.assert_allclose(res_ras.curve_points_lps, res1.curve_points_lps, atol=1e-12)

    # Fail-closed checks
    with pytest.raises(ps.ProstheticStepError):
        ps.snap_margin_curve_geodesic(v, f, ctrl_lps[:2])
    with pytest.raises(ps.ProstheticStepError):
        ps.snap_margin_curve_geodesic(v, f, ctrl_lps + np.array([0.0, 0.0, 20.0]), max_control_distance_mm=2.0)
    bad_nan = ctrl_lps.copy()
    bad_nan[1, 0] = np.nan
    with pytest.raises(ps.ProstheticStepError):
        ps.snap_margin_curve_geodesic(v, f, bad_nan)


def test_panel_closed_curve_drag_preview_preserves_review_graph_and_updates_in_place(monkeypatch):
    scene = _FakeScene()
    v, f = _open_ios_dome()
    ring_r = 2.0
    z_ring = 3.0 - 0.12 * ring_r * ring_r
    angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    ctrl_lps = np.column_stack([ring_r * np.cos(angles), ring_r * np.sin(angles), np.full(6, z_ring)])
    ctrl_node = _FakeClosedCurveNode("MarginCtrl", lps_to_ras_points(ctrl_lps), scene=scene)

    created_curves = []

    def fake_add_node(cls_name, name):
        assert cls_name == "vtkMRMLMarkupsClosedCurveNode"
        node = _FakeClosedCurveNode(name=name, scene=scene)
        created_curves.append(node)
        return node

    fake_slicer = NS(mrmlScene=NS(AddNewNodeByClass=fake_add_node))
    fake_vtk = NS(vtkVector3d=lambda x, y, z: (x, y, z))
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    monkeypatch.setitem(sys.modules, "vtk", fake_vtk)

    session = ShellSession(workflow_mode="audit")
    for step_idx in range(1, 5):
        session.gate.approve_step(step_idx, actor="SYNTHETIC-REVIEWER-1")
    session.select_step(6)
    graph = session.gate.graph
    snapshot = deepcopy((graph.a, graph.log))

    ios = Mock(key=1, TransformModifiedEvent=10, MeshModifiedEvent=11)
    ios.GetScene.return_value = scene
    ios.AddObserver.side_effect = [101, 102, 103, 104, 105, 106]
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda m: m.key if m is ios else None)
    monkeypatch.setattr("ImplantVNLib.logic.guide_export_step.mesh_from_model_node", lambda _m: (v, f))

    panel = panel_mod.ProstheticPanel(session, lambda: "SYNTHETIC-REVIEWER-1", lambda: None, lambda: ios)
    panel.combos["Điểm margin (markups, theo thứ tự quanh vòng)"] = NS(currentNode=lambda: ctrl_node)

    # Start live preview on Step 6
    panel._on_margin_preview()
    assert len(created_curves) == 1
    preview_node = created_curves[0]
    assert panel._margin_preview_node is preview_node
    assert preview_node.save_with_scene is False
    assert preview_node.locked is True
    assert preview_node.curve_type == "linear"
    assert "ESTIMATED" in preview_node.attributes["ImplantVN.Provenance"]
    assert len(panel._margin_observers) > 0
    assert len(ctrl_node.observers) == len(panel._margin_observers)
    pts_before = ras_to_lps_points(preview_node.points_ras)
    assert len(pts_before) == len(panel.last_margin_preview.curve_points_lps)
    np.testing.assert_allclose(pts_before, panel.last_margin_preview.curve_points_lps, atol=1e-12)

    # Drag control point 0 -> preview updates IN PLACE (no duplicate curve node created!)
    r_new = 3.1
    moved_lps = np.array([[r_new, 0.0, 3.0 - 0.12 * r_new * r_new]])
    ctrl_node.move_point_ras(0, lps_to_ras_points(moved_lps)[0])
    assert len(created_curves) == 1
    assert panel._margin_preview_node is preview_node
    pts_after = ras_to_lps_points(preview_node.points_ras)
    assert not np.array_equal(pts_after, pts_before)
    assert panel.last_margin_preview.total_length_mm > 12.0

    # Drag control point far off surface -> fail-closed clears stale preview, keeps watcher live
    ctrl_node.move_point_ras(0, lps_to_ras_points([[0.0, 0.0, 50.0]])[0])
    assert panel._margin_preview_node is None and panel.last_margin_preview is None
    assert len(ctrl_node.observers) == len(panel._margin_observers) > 0

    # Drag back onto IOS -> preview cleanly restores
    ctrl_node.move_point_ras(0, lps_to_ras_points(moved_lps)[0])
    assert panel._margin_preview_node is not None and panel.last_margin_preview is not None

    # ReviewGraph MUST be 100% untouched throughout
    assert (graph.a, graph.log) == snapshot

    # Dispose cleans 100% of margin and IOS observers and removes preview node
    panel.dispose()
    assert panel._margin_observers == []
    assert panel._ios_observers == []
    assert ctrl_node.observers == {}
    assert panel._margin_preview_node is None
    assert (graph.a, graph.log) == snapshot


@pytest.mark.parametrize("demo_mode", [False, True])
@pytest.mark.parametrize("transition", ["leave_step", "pose", "fdi", "ios", "case_switch", "dispose"])
def test_margin_observers_zero_leak_and_preserves_v268_v240(monkeypatch, demo_mode: bool, transition: str):
    scene = _FakeScene()
    ctrl_node = _FakeClosedCurveNode("Ctrl", [[0, 0, 0], [1, 0, 0], [0, 1, 0]], scene=scene)
    preview_node = _FakeClosedCurveNode("ImplantVN_MarginPreview_DRAFT", [[0, 0, 0], [1, 0, 0], [0, 1, 0]], scene=scene)
    session = NS(
        demo_bundle=object(),
        demo_mode=demo_mode,
        current_step=6,
        current_real_pose=Mock(return_value=None),
        real_fdi_confirmed=None,
        is_real_case=lambda: True,
    )
    ios = Mock(key=1, TransformModifiedEvent=10, MeshModifiedEvent=11)
    ios.AddObserver.side_effect = [301, 302]
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda m: m.key if m is ios else None)
    panel = panel_mod.ProstheticPanel(session, lambda: "", lambda: None, lambda: ios)

    manual_nodes = [Mock(), Mock()]
    panel._nodes.extend(manual_nodes)
    tibase = panel._tibase_node = Mock()
    panel._tibase_auto = demo_mode  # True in demo mode to test V2-68 keep_auto_tibase_watch!
    panel._watch_ios()
    panel._watch_margin(ctrl_node)
    panel._margin_preview_node = preview_node
    assert len(panel._margin_observers) > 0
    assert len(ctrl_node.observers) == len(panel._margin_observers)

    if transition == "leave_step":
        session.current_step = 7
        panel.refresh()
    elif transition == "pose":
        session.current_real_pose.return_value = object()
        panel.refresh()
    elif transition == "fdi":
        session.real_fdi_confirmed = 46
        panel.refresh()
    elif transition == "ios":
        ios.key += 1
        panel.refresh()
    elif transition == "case_switch":
        session.demo_bundle = object()
        panel.refresh()
    else:
        panel.dispose()

    # Margin observers MUST ALWAYS be 0 after every transition!
    assert panel._margin_observers == []
    assert ctrl_node.observers == {}
    assert panel._margin_preview_node is None
    assert preview_node.GetScene() is None

    # V2-68 / V2-40 IOS observer & manual-node invariants MUST remain 100% intact!
    if demo_mode and transition == "leave_step":
        # Auto tibase in demo mode keeps _ios_observers until dispose(), while margin observers are 0.
        assert len(panel._ios_observers) == 2
        panel.dispose()
        assert panel._ios_observers == [] and panel._tibase_auto is False
    else:
        assert panel._ios_observers == []
    if not demo_mode and transition in ("leave_step", "pose", "fdi", "ios"):
        assert panel._nodes == manual_nodes and panel._tibase_node is tibase
        for node in manual_nodes + [tibase]:
            node.GetScene().RemoveNode.assert_not_called()


def test_late_margin_event_after_step_leave_before_refresh_drops_immediately(monkeypatch):
    scene = _FakeScene()
    ctrl_node = _FakeClosedCurveNode("Ctrl", [[0, 0, 0], [1, 0, 0], [0, 1, 0]], scene=scene)
    preview_node = _FakeClosedCurveNode("ImplantVN_MarginPreview_DRAFT", [[0, 0, 0], [1, 0, 0], [0, 1, 0]], scene=scene)
    session = NS(
        demo_bundle=object(),
        demo_mode=False,
        current_step=6,
        current_real_pose=Mock(return_value=None),
        real_fdi_confirmed=None,
    )
    panel = panel_mod.ProstheticPanel(session, lambda: "", lambda: None)
    panel._watch_margin(ctrl_node)
    panel._margin_preview_node = preview_node
    session.current_step = 7  # stepped away BEFORE refresh() ran
    ctrl_node.move_point_ras(0, [2.0, 0.0, 0.0])
    assert panel._margin_observers == []
    assert ctrl_node.observers == {}
    assert panel._margin_preview_node is None
    assert preview_node.GetScene() is None

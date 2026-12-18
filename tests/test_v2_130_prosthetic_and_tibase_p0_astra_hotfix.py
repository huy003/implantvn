"""V2-130 (XA-CORE-GEO3 Core P0/P1 Hotfix): Mandatory regression proofs for:
- #01 P0 (`ivn/prosthetic.py`, `ivn/crown_tibase.py`): final carved Ti-base crown collision
  recheck (supporting Euler=0 through-holes), SHA-256 geometry-digest & stage provenance, and
  fail-closed invalidation (contacts=None / unknown) when final clearance cannot be certified.
- #09 P1 (`ivn/crown_tibase.py`): unobstructed socket-to-exterior screw-channel clearance check
  over the required passage disk catching blind occlusal caps, apical bridges, and incomplete
  angled channels even when CSG subtraction removes material.
- #10 P1 (`ivn/crown_tibase.py`, `ivn/prosthetic.py`): strict pre-coercion bool/shape/overflow
  rejection and frexp/ldexp scaled-norm unit normalization safe against 1e200 and 1e-320.
"""
from __future__ import annotations

from collections import UserList, deque
import copy
from pathlib import Path
import os
import struct
import sys
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parent.parent
SLICER_ROOT = REPO_ROOT / "slicer" / "ImplantVN"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SLICER_ROOT) not in sys.path:
    sys.path.insert(0, str(SLICER_ROOT))

from ivn import crown as cr
from ivn import prosthetic as p
from ivn.crown_tibase import (
    CrownTiBaseError,
    EmergenceProfileSpec,
    ScrewChannelSpec,
    _ray_solid_intervals_in_frame,
    _strict_vec3_tb,
    _verify_screw_channel_through_passage,
    build_crown_on_tibase,
    carve_meshes,
    count_components,
    cylinder_mesh,
    emergence_profile_cutter_mesh,
    load_crown_tibase_params,
)
from ivn.mesh_io import write_stl_binary
from ivn.review import Artifact, ReviewGraph
from tests.crown_tibase_meshes import params as tb_params, z_cylinder
from tests.margin_line_meshes import revolve


def _box(lo: Tuple[float, float, float], hi: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    u = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    return lo_a + u * (hi_a - lo_a), f


def _pose(angles_deg: Tuple[float, float, float], shift: Tuple[float, float, float] = (1000.0, -350.0, 220.0)) -> Tuple[np.ndarray, np.ndarray]:
    rot = Rotation.from_euler("xyz", angles_deg, degrees=True).as_matrix()
    t = np.asarray(shift, dtype=np.float64)
    return rot, t


def _xf_pts(pts: np.ndarray, rot: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((rot @ np.asarray(pts, dtype=np.float64).T).T + t[None, :], dtype=np.float64)


def _stl_bytes(verts: np.ndarray, faces: np.ndarray) -> bytes:
    tris = np.asarray(verts, dtype=np.float32)[np.asarray(faces, dtype=np.int64)]
    buf = bytearray(80)
    buf.extend(struct.pack("<I", len(tris)))
    for tri in tris:
        buf.extend(struct.pack("<12fH", 0.0, 0.0, 0.0, *tri[0], *tri[1], *tri[2], 0))
    return bytes(buf)


def _prep_mesh() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v, f = revolve(
        np.array([(0.0, 0.0), *[(0.8 - 0.15 * abs(z - 2.0), z) for z in np.linspace(0.0, 4.0, 65)], (0.0, 4.0)]),
        72,
    )
    return v, f, v[2305:2377:9]


def _build_astra(
    *,
    L: float = 5.0,
    z: float = 5.5,
    axis: Any = (0.0, 0.0, 1.0),
    D: Any = 1.2,
    opp_box: Tuple[Tuple[float, float, float], Tuple[float, float, float]] = ((1.7, -0.25, 1.0), (2.7, 0.25, 3.0)),
    rot: np.ndarray | None = None,
    shift: np.ndarray | None = None,
    tmp_path: Path | None = None,
) -> p.ProstheticResult:
    v, f, ctrl = _prep_mesh()
    outer_v, outer_f = z_cylinder(1.5, 0.0, 7.0, 32)
    tb_v, tb_f = z_cylinder(1.25, -1.0, 3.0, 32)
    opp_v, opp_f = _box(*opp_box)
    ax_prep = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    orig_prep = np.array([0.0, 0.0, 2.0], dtype=np.float64)
    ax_tb = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    orig_tb = np.zeros(3, dtype=np.float64)
    ch_center = np.array([0.0, 0.0, z], dtype=np.float64)
    ch_dir: Any = axis

    if rot is not None and shift is not None:
        v = _xf_pts(v, rot, shift)
        ctrl = _xf_pts(ctrl, rot, shift)
        outer_v = _xf_pts(outer_v, rot, shift)
        tb_v = _xf_pts(tb_v, rot, shift)
        opp_v = _xf_pts(opp_v, rot, shift)
        ax_prep = rot @ ax_prep
        orig_prep = rot @ orig_prep + shift
        ax_tb = rot @ ax_tb
        orig_tb = rot @ orig_tb + shift
        ch_center = rot @ ch_center + shift
        if not isinstance(axis, (bool, np.bool_)) and not any(isinstance(x, (bool, np.bool_)) for x in axis):
            ch_dir = tuple(float(val) for val in (rot @ np.asarray(axis, dtype=np.float64)))

    tb = p.CrownTiBaseInputs(
        outer_v,
        outer_f,
        tb_v,
        tb_f,
        ax_tb,
        orig_tb,
        ScrewChannelSpec(D, L, tuple(float(x) for x in ch_center), ch_dir),
        chimney_reach="tibase_top",
    )
    if tmp_path is not None:
        crown_stl = tmp_path / "crown.stl"
        opp_stl = tmp_path / "opp.stl"
        write_stl_binary(crown_stl, outer_v, outer_f)
        write_stl_binary(opp_stl, opp_v, opp_f)
        c = p.CrownContactInputs(crown_stl, opp_stl, 0.05, 0.1, 20.0)
        inputs = p.ProstheticInputs(v, f, ctrl, ax_prep, orig_prep, 0.2, contacts=c, tibase=tb)
        return p.run_prosthetic_pipeline(inputs)

    c = p.CrownContactInputs(Path("crown.stl"), Path("opp.stl"), 0.05, 0.1, 20.0)
    inputs = p.ProstheticInputs(v, f, ctrl, ax_prep, orig_prep, 0.2, contacts=c, tibase=tb)
    with patch.object(cr, "load_mesh", side_effect=[(outer_v, outer_f), (opp_v, opp_f)]):
        return p.run_prosthetic_pipeline(inputs)


# ---------------------------------------------------------------------------
# 1. XA-CORE-GEO3 #01 P0: Final Carved Crown Collision Recheck & Digest Provenance
# ---------------------------------------------------------------------------

def test_01_p0_final_tibase_crown_collision_rechecked_and_bound_to_digest(tmp_path: Path) -> None:
    # Exact Astra #01 counterexample through real binary STL parser AND mocked load_mesh:
    # Input cylinder r=1.5 vs box x=[1.7, 2.7] -> input gap +0.20, penetrating=False;
    # After Ti-base min-wall union (r_nom=1.95) + Euler=0 through screw channel -> penetrates ~0.2186 mm!
    for use_stl in (False, True):
        r = _build_astra(tmp_path=tmp_path if use_stl else None)
        assert r.crown_tibase is not None
        assert r.crown_tibase.closed and r.crown_tibase.euler == 0
        assert r.crown_tibase.verification["screw_channel_through"] is True

        # Pre-Ti-base input clearance is preserved separately and tagged to the input mesh digest!
        assert r.input_contacts is not None and r.input_contacts.occlusal_contact is not None
        assert r.input_contacts.occlusal_contact.min_signed_distance_mm == pytest.approx(0.20, abs=1e-4)
        assert r.input_contacts.occlusal_contact.penetrating is False
        assert r.input_contacts.qc_reports["stage"] == "input_crown"
        assert r.input_contacts_mesh_digest is not None

        # Final contacts MUST reflect the carved Euler=0 Ti-base crown collision (NOT stale +0.20)!
        assert r.contacts is not None and r.contacts.occlusal_contact is not None
        assert r.contacts_stage == "final_crown_tibase"
        assert r.contacts_certified_for_final_crown is True
        assert r.final_crown_mesh_digest is not None
        assert r.contacts_mesh_digest == r.final_crown_mesh_digest
        assert r.contacts_mesh_digest != r.input_contacts_mesh_digest
        assert r.contacts.qc_reports["stage"] == "final_crown_tibase"
        assert r.contacts.qc_reports["crown_mesh_digest"] == r.final_crown_mesh_digest
        assert r.contacts.occlusal_contact.penetrating is True
        # Reinforced nominal radius = 1.25 + 0.20 + 0.50 = 1.95 mm vs box x >= 1.70 mm -> exact depth ~0.25 mm!
        assert r.contacts.occlusal_contact.max_penetration_mm == pytest.approx(0.25, abs=0.035)
        assert r.contacts.occlusal_contact.min_signed_distance_mm < -0.20
        assert any(w.startswith("final_crown_collision_detected:") for w in r.warnings)
        # P3-1: digest-bound buffers are independent read-only copies (zero shared writable memory).
        assert not np.shares_memory(r.crown_tibase.vertices_lps, r.contacts.crown_vertices)
        assert not np.shares_memory(r.crown_tibase.faces, r.contacts.crown_faces)
        assert r.crown_tibase.vertices_lps.flags.writeable is False
        assert r.crown_tibase.faces.flags.writeable is False
        assert r.contacts.crown_vertices.flags.writeable is False
        assert r.contacts.crown_faces.flags.writeable is False
        assert r.input_contacts.crown_vertices.flags.writeable is False
        assert r.input_contacts.crown_faces.flags.writeable is False


def test_02_p0_clear_final_tibase_crown_passes_and_uncertifiable_mesh_fails_closed() -> None:
    # 1. Opposing box safely outside reinforced r=1.95 (x in [2.6, 3.6]) -> certified non-penetrating!
    r_clear = _build_astra(opp_box=((2.6, -0.25, 1.0), (3.6, 0.25, 3.0)))
    assert r_clear.contacts is not None and r_clear.contacts.occlusal_contact is not None
    assert r_clear.contacts_stage == "final_crown_tibase"
    assert r_clear.contacts_certified_for_final_crown is True
    assert r_clear.contacts.occlusal_contact.penetrating is False
    assert r_clear.contacts.occlusal_contact.min_signed_distance_mm > 0.55
    assert not any(w.startswith("final_crown_collision_detected:") for w in r_clear.warnings)

    # 2. If final crown recheck cannot certify (e.g. self-intersecting / corrupted final mesh),
    # result.contacts MUST be invalidated to None ("unknown") rather than keeping stale positive input gap!
    with patch.object(p, "_validate_closed_arbitrary_genus_mesh", side_effect=cr.CrownError("injected self-int")):
        r_unk = _build_astra()
    assert r_unk.contacts is None
    assert r_unk.contacts_stage == "unknown"
    assert r_unk.contacts_mesh_digest is None
    assert r_unk.contacts_certified_for_final_crown is False
    assert r_unk.input_contacts is not None
    assert r_unk.input_contacts.occlusal_contact.min_signed_distance_mm == pytest.approx(0.20, abs=1e-4)
    assert any(w.startswith("final_crown_contacts_uncertified:") for w in r_unk.warnings)


# ---------------------------------------------------------------------------
# 2. XA-CORE-GEO3 #09 P1: Blind / Incomplete Screw Channels Flagged Clearly
# ---------------------------------------------------------------------------

def test_03_p1_blind_occlusal_cap_and_apical_bridge_channels_flagged() -> None:
    # 1. Exact Astra #09 counterexample: build(L=2, z=4) removes 0.928 mm^3 but leaves 2.0 mm occlusal cap [5, 7]!
    r_blind_cap = _build_astra(L=2.0, z=4.0, opp_box=((3.0, -0.25, 1.0), (4.0, 0.25, 3.0)))
    tb_cap = r_blind_cap.crown_tibase
    assert tb_cap is not None
    assert tb_cap.removed_by_channel_mm3 > 0.5
    assert tb_cap.euler == 2
    assert tb_cap.verification["screw_channel_through"] is False
    assert tb_cap.verification["screw_channel_blind"] is True
    assert tb_cap.verification["screw_channel_blocking_thickness_mm"] == pytest.approx(2.0, abs=0.15)
    assert tb_cap.verification["screw_channel_disk_rays_blocked"] > 0
    assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in tb_cap.warnings)
    assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in r_blind_cap.warnings)

    # 2. Reverse blind channel (occlusal dimple z in [5.5, 7.5], leaving ~1.3 mm solid bridge [4.2, 5.5] above socket)!
    r_blind_bridge = _build_astra(L=2.0, z=6.5, opp_box=((3.0, -0.25, 1.0), (4.0, 0.25, 3.0)))
    tb_br = r_blind_bridge.crown_tibase
    assert tb_br is not None
    assert tb_br.removed_by_channel_mm3 > 0.5
    assert tb_br.verification["screw_channel_through"] is False
    assert tb_br.verification["screw_channel_blind"] is True
    assert tb_br.verification["screw_channel_blocking_thickness_mm"] == pytest.approx(1.3, abs=0.20)
    assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in tb_br.warnings)

    # 3. Healthy through-channel control build(L=5, z=5.5) -> Euler=0, through=True, 0 blind warnings!
    r_ok = _build_astra(L=5.0, z=5.5, opp_box=((3.0, -0.25, 1.0), (4.0, 0.25, 3.0)))
    tb_ok = r_ok.crown_tibase
    assert tb_ok is not None and tb_ok.euler == 0
    assert tb_ok.verification["screw_channel_through"] is True
    assert tb_ok.verification["screw_channel_blind"] is False
    assert tb_ok.verification["screw_channel_blocking_thickness_mm"] == 0.0
    assert not any(w.startswith("screw_channel_blind_or_incomplete:") for w in tb_ok.warnings)


# ---------------------------------------------------------------------------
# 3. XA-CORE-GEO3 #10 P1: Invalid Screw / Bool / 1e200 / Shape Guards
# ---------------------------------------------------------------------------

def test_04_p1_1e200_and_1e_320_scaled_normalization_and_bool_shape_rejection() -> None:
    # 1. Astra #10: build(axis=(0, 0, 1e200)) MUST normalize cleanly to (0, 0, 1) and match control!
    r_ctrl = _build_astra(axis=(0.0, 0.0, 1.0), opp_box=((3.0, -0.25, 1.0), (4.0, 0.25, 3.0)))
    r_big = _build_astra(axis=(0.0, 0.0, 1e200), opp_box=((3.0, -0.25, 1.0), (4.0, 0.25, 3.0)))
    r_sub = _build_astra(axis=(0.0, 0.0, 1e-320), opp_box=((3.0, -0.25, 1.0), (4.0, 0.25, 3.0)))
    for res in (r_big, r_sub):
        assert res.crown_tibase is not None
        assert res.crown_tibase.euler == 0
        assert res.crown_tibase.removed_by_channel_mm3 == pytest.approx(r_ctrl.crown_tibase.removed_by_channel_mm3, abs=1e-6)
        assert res.crown_tibase.verification["screw_channel_through"] is True
        assert not any("disjoint" in w for w in res.crown_tibase.warnings)

    # 2. Astra #10: bool axis, bool D/L/sides, mixed bool, 10**400, NaN, Inf, 2D shape, UserList/deque -> REJECTED!
    with pytest.raises(p.ProstheticError):
        _build_astra(axis=(False, False, True), D=True)
    with pytest.raises(p.ProstheticError):
        _build_astra(axis=(0, 0, True))
    with pytest.raises(p.ProstheticError):
        _build_astra(D=True)
    with pytest.raises(p.ProstheticError):
        _build_astra(L=True)
    with pytest.raises(p.ProstheticError):
        _build_astra(axis=np.array([[0.0, 0.0, 1.0]]))
    with pytest.raises(p.ProstheticError):
        _build_astra(axis=UserList([False, False, True]))
    with pytest.raises(p.ProstheticError):
        _build_astra(axis=deque([0.0, 0.0, True]))
    with pytest.raises(p.ProstheticError):
        _build_astra(D=10**400)
    with pytest.raises(p.ProstheticError):
        _build_astra(L=float("nan"))

    # Direct CrownTiBaseError checks on ScrewChannelSpec.validate, build_crown_on_tibase & cylinder_mesh:
    outer = z_cylinder(1.5, 0.0, 7.0, 32)
    tb_m = z_cylinder(1.25, -1.0, 3.0, 32)
    pr = tb_params(chimney_reach="tibase_top", screw_channel_enabled=True)
    for bad_ch in (
        ScrewChannelSpec(True, 5.0, (0.0, 0.0, 5.5), (0.0, 0.0, 1.0)),  # type: ignore[arg-type]
        ScrewChannelSpec(1.2, True, (0.0, 0.0, 5.5), (0.0, 0.0, 1.0)),  # type: ignore[arg-type]
        ScrewChannelSpec(1.2, 5.0, (True, 0.0, 5.5), (0.0, 0.0, 1.0)),  # type: ignore[arg-type]
        ScrewChannelSpec(1.2, 5.0, (0.0, 0.0, 5.5), (False, False, True)),  # type: ignore[arg-type]
        ScrewChannelSpec(1.2, 5.0, (0.0, 0.0, 5.5), (0.0, 0.0, 1.0), sides=True),  # type: ignore[arg-type]
        ScrewChannelSpec(1.2, 5.0, (0.0, 0.0, 5.5), np.array([[0.0, 0.0, 1.0]])),  # type: ignore[arg-type]
        ScrewChannelSpec(1.2, 5.0, (0.0, 0.0, 5.5), (0.0, 0.0, 0.0)),
        ScrewChannelSpec(1.2, 5.0, (0.0, 0.0, 5.5), (0.0, 0.0, float("inf"))),
        ScrewChannelSpec(1.2, 5.0, (10**400, 0.0, 5.5), (0.0, 0.0, 1.0)),  # type: ignore[arg-type]
    ):
        with pytest.raises(CrownTiBaseError):
            build_crown_on_tibase(*outer, *tb_m, axis_lps=[0, 0, 1], axis_origin_lps=[0, 0, 0], params=pr, screw_channel=bad_ch)

    with pytest.raises(CrownTiBaseError):
        cylinder_mesh(True, 4.0, (0, 0, 0), (0, 0, 1))  # type: ignore[arg-type]
    with pytest.raises(CrownTiBaseError):
        cylinder_mesh(1.0, 4.0, (0, 0, 0), (False, False, True))  # type: ignore[arg-type]

    # Boolean cement_spacer_mm rejected in run_prosthetic_pipeline:
    v, f, ctrl = _prep_mesh()
    with pytest.raises(p.ProstheticError):
        p.run_prosthetic_pipeline(p.ProstheticInputs(v, f, ctrl, np.array([0, 0, 1.0]), np.array([0, 0, 2.0]), True))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. SE(3) 1000 mm Invariance on #01 P0 Collision, #09 P1 Blind Channel & #10 P1
# ---------------------------------------------------------------------------

def test_05_se3_1000mm_invariance_collision_blind_channel_and_1e200() -> None:
    rot, shift = _pose((23.0, -41.0, 67.0), (720.0, -580.0, 381.0))

    # Colliding final crown under SE(3) 1000 mm -> preserves penetrating=True & depth!
    r0 = _build_astra()
    r_se3 = _build_astra(rot=rot, shift=shift)
    assert r_se3.contacts is not None and r_se3.contacts.occlusal_contact is not None
    assert r_se3.contacts_stage == "final_crown_tibase"
    assert r_se3.contacts.occlusal_contact.penetrating is True
    assert abs(r_se3.contacts.occlusal_contact.max_penetration_mm - r0.contacts.occlusal_contact.max_penetration_mm) < 0.03
    assert any(w.startswith("final_crown_collision_detected:") for w in r_se3.warnings)

    # Blind channel under SE(3) 1000 mm -> still flagged blind with ~2.0 mm blocking cap!
    rb_se3 = _build_astra(L=2.0, z=4.0, opp_box=((3.0, -0.25, 1.0), (4.0, 0.25, 3.0)), rot=rot, shift=shift)
    assert rb_se3.crown_tibase is not None
    assert rb_se3.crown_tibase.verification["screw_channel_through"] is False
    assert rb_se3.crown_tibase.verification["screw_channel_blocking_thickness_mm"] == pytest.approx(2.0, abs=0.15)
    assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in rb_se3.crown_tibase.warnings)


# ---------------------------------------------------------------------------
# 5. Real Anonymized Demo Bundles (`real_lower` & `real_upper`) via get_real_bundle
# ---------------------------------------------------------------------------

def _real_bundles_available() -> bool:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = [Path(env_dir)] if env_dir else []
    candidates.extend([REPO_ROOT / "outputs" / "demo_bundles", REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"])
    for c in candidates:
        if (c / "real_lower" / "manifest.json").is_file() and (c / "real_upper" / "manifest.json").is_file():
            os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(c)
            return True
    return False


def test_06_real_lower_and_real_upper_frame_smoke_and_review_graph_immutability() -> None:
    if not _real_bundles_available():
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    from ivn.guide_pipeline import occlusal_axis
    from ImplantVNLib.logic.real_sample import get_real_bundle

    g = ReviewGraph()
    g.add(Artifact(id="seg", kind="segmentation"))
    snap0 = ({k: (v.state, v.version, v.kind) for k, v in g.a.items()}, copy.deepcopy(g.log))

    for case_key, teeth_key, jaw in (("real_lower", "lower_teeth", "lower"), ("real_upper", "upper_teeth", "upper")):
        bundle = get_real_bundle(case_key)
        aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
        teeth_mask = np.asarray(bundle.masks[teeth_key], dtype=bool)
        tk, tj, ti = np.nonzero(teeth_mask)
        step = max(1, len(tk) // 4000)
        pts_t = (aff[:3, :3] @ np.column_stack((ti[::step], tj[::step], tk[::step])).astype(np.float64).T).T + aff[:3, 3]
        occ = occlusal_axis(pts_t, jaw)
        anchor = np.median(pts_t, axis=0)

        # Build an orthonormal rigid frame anchored at the real CBCT_LPS tooth arch with +Z = occlusal_axis.
        helper = np.array([1.0, 0.0, 0.0]) if abs(occ[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(helper, occ)
        u /= np.linalg.norm(u)
        v_ax = np.cross(occ, u)
        rot_real = np.column_stack((u, v_ax, occ))

        r_col = _build_astra(rot=rot_real, shift=anchor)
        assert r_col.contacts is not None and r_col.contacts.occlusal_contact is not None
        assert r_col.contacts_stage == "final_crown_tibase"
        assert r_col.contacts.occlusal_contact.penetrating is True
        assert any(w.startswith("final_crown_collision_detected:") for w in r_col.warnings)

        r_bl = _build_astra(L=2.0, z=4.0, opp_box=((3.0, -0.25, 1.0), (4.0, 0.25, 3.0)), rot=rot_real, shift=anchor)
        assert r_bl.crown_tibase is not None
        assert r_bl.crown_tibase.verification["screw_channel_through"] is False
        assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in r_bl.crown_tibase.warnings)

    snap1 = ({k: (v.state, v.version, v.kind) for k, v in g.a.items()}, copy.deepcopy(g.log))
    assert snap0 == snap1


# ---------------------------------------------------------------------------
# 6. AUDIT_V2130 R2 Regressions: P1-1, P1-2 (72-Angle SO(3) Spin), P2-1, P3-1, P3-2
# ---------------------------------------------------------------------------

def _sloped_cylinder(r: float, z0: float, z_mid: float, slope_x: float, n: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    ang = np.arange(n, dtype=np.float64) * (2.0 * np.pi / n)
    xs = r * np.cos(ang)
    ys = r * np.sin(ang)
    lo = np.column_stack([xs, ys, np.full(n, z0)])
    hi = np.column_stack([xs, ys, z_mid + slope_x * xs])
    verts = np.vstack([lo, hi, [[0.0, 0.0, z0], [0.0, 0.0, z_mid]]])
    faces: List[List[int]] = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        faces.append([2 * n, j, i])
        faces.append([2 * n + 1, n + i, n + j])
    return verts, np.asarray(faces, dtype=np.int64)


class _FailingIterable:
    def __iter__(self) -> Any:
        raise RuntimeError("disallowed iterable __iter__ must never be called")


def test_07_p1_1_unseated_offset_fringe_offsocket_crown_top_pit_and_flared_fallback() -> None:
    outer = z_cylinder(4.0, 0.0, 7.0, 32)
    tb = z_cylinder(1.25, -1.0, 3.0, 32)
    rot, shift = _pose((23.0, -41.0, 67.0), (1000.0, -350.0, 220.0))

    # 1. Blind occlusal pit with chimney_reach="crown_top" (5.0 mm solid floor, euler==0) at origin & SE(3) 1000 mm:
    pr_top = tb_params(chimney_reach="crown_top", screw_channel_enabled=True, spacing_mm=0.1)
    for ov, of, tv, tf, ax, org, c_ch, d_ch in (
        (*outer, *tb, [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], (2.6, 0.0, 6.5), (0.0, 0.0, 1.0)),
        (
            _xf_pts(outer[0], rot, shift), outer[1],
            _xf_pts(tb[0], rot, shift), tb[1],
            rot @ np.array([0.0, 0.0, 1.0]), shift,
            tuple(float(x) for x in (rot @ np.array([2.6, 0.0, 6.5]) + shift)),
            tuple(float(x) for x in (rot @ np.array([0.0, 0.0, 1.0]))),
        ),
    ):
        r_pit = build_crown_on_tibase(
            ov, of, tv, tf,
            axis_lps=ax, axis_origin_lps=org,
            params=pr_top,
            screw_channel=ScrewChannelSpec(1.2, 3.0, c_ch, d_ch),
        )
        vp = r_pit.verification
        assert r_pit.euler == 0
        assert vp["screw_channel_through"] is False
        assert vp["screw_channel_blind"] is True
        assert vp["screw_channel_socket_connected"] is False
        assert vp["screw_channel_blocking_thickness_mm"] >= 4.8
        assert vp["screw_channel_disk_rays_blocked"] > 0
        assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in r_pit.warnings)

    # 2. Half-offset (x=1.55) & fringe-grazing (x=1.75) channels with tibase_top (3.0 mm floor) at origin & SE(3) 1000 mm:
    pr_tb = tb_params(chimney_reach="tibase_top", screw_channel_enabled=True, spacing_mm=0.1, gap_mm=0.2)
    for x_off in (1.55, 1.75):
        for ov, of, tv, tf, ax, org, c_ch, d_ch in (
            (*outer, *tb, [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], (x_off, 0.0, 5.5), (0.0, 0.0, 1.0)),
            (
                _xf_pts(outer[0], rot, shift), outer[1],
                _xf_pts(tb[0], rot, shift), tb[1],
                rot @ np.array([0.0, 0.0, 1.0]), shift,
                tuple(float(x) for x in (rot @ np.array([x_off, 0.0, 5.5]) + shift)),
                tuple(float(x) for x in (rot @ np.array([0.0, 0.0, 1.0]))),
            ),
        ):
            r_off = build_crown_on_tibase(
                ov, of, tv, tf,
                axis_lps=ax, axis_origin_lps=org,
                params=pr_tb,
                screw_channel=ScrewChannelSpec(1.2, 5.0, c_ch, d_ch),
            )
            vo = r_off.verification
            assert vo["screw_channel_through"] is False
            assert vo["screw_channel_blind"] is True
            assert vo["screw_channel_socket_connected"] is False
            assert vo["screw_channel_blocking_thickness_mm"] >= 2.8
            assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in r_off.warnings)

    # 3. Off-socket through-hole (center=(2.8, 0.0, 3.5), L=10.0) -> sock_conn=False AND through=False:
    r_miss = build_crown_on_tibase(
        *outer, *tb,
        axis_lps=[0.0, 0.0, 1.0], axis_origin_lps=[0.0, 0.0, 0.0],
        params=pr_tb,
        screw_channel=ScrewChannelSpec(1.2, 10.0, (2.8, 0.0, 3.5), (0.0, 0.0, 1.0)),
    )
    assert r_miss.euler == 0
    assert r_miss.verification["screw_channel_socket_connected"] is False
    assert r_miss.verification["screw_channel_through"] is False
    assert r_miss.verification["screw_channel_blind"] is True
    assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in r_miss.warnings)

    # 4. Flared Ti-base (tb_r_max=2.5 base collar, narrow r=1.0 chimney) socket_phi_gap=None fallback (3.5 mm floor)
    #    PLUS full build_crown_on_tibase hole into lateral basal flange:
    flared_v, flared_f = revolve(
        np.array([(0.0, -1.0), (2.5, -1.0), (2.5, 0.4), (1.0, 0.4), (1.0, 3.0), (0.0, 3.0)]),
        48,
    )
    floor_v, floor_f = z_cylinder(3.5, 0.0, 3.5, 48)
    for tf_arg in (flared_f, None):
        qc_fl = _verify_screw_channel_through_passage(
            floor_v, floor_f,
            ch_radius=0.6, ch_length=4.0,
            ch_center_local=np.array([1.6, 0.0, 5.5]),
            ch_dir_local=np.array([0.0, 0.0, 1.0]),
            socket_phi_gap=None,
            socket_origin=np.zeros(3),
            socket_spacing=0.1,
            tibase_verts_local=flared_v,
            tibase_gap_mm=0.2,
            tibase_top_z=3.0,
            chimney_top_z=4.0,
            channel_disjoint=False,
            euler=2,
            tibase_faces_local=tf_arg,
        )
        assert qc_fl["screw_channel_through"] is False
        assert qc_fl["screw_channel_blind"] is True
        assert qc_fl["screw_channel_socket_connected"] is False
        assert qc_fl["screw_channel_blocking_thickness_mm"] == pytest.approx(3.5, abs=0.05)

    r_flange = build_crown_on_tibase(
        *z_cylinder(3.5, 0.0, 6.0, 36), flared_v, flared_f,
        axis_lps=[0.0, 0.0, 1.0], axis_origin_lps=[0.0, 0.0, 0.0],
        params=tb_params(chimney_reach="tibase_top", screw_channel_enabled=True, min_thickness_mm=0.6, spacing_mm=0.2, gap_mm=0.2),
        screw_channel=ScrewChannelSpec(1.2, 10.0, (1.8, 0.0, 3.0), (0.0, 0.0, 1.0)),
    )
    assert r_flange.verification["screw_channel_socket_connected"] is False
    assert r_flange.verification["screw_channel_through"] is False


def test_08_p1_2_sealed_blind_caps_sloped_cusps_parity_and_72_angle_so3_spins() -> None:
    tb = z_cylinder(1.25, -1.0, 3.0, 32)

    # 1. Sealed blind occlusal caps: 0.04 mm (s=0.1), 0.07 & 0.08 mm (s=0.16), 0.20 mm (s=0.5):
    for r_out, t_min, s, d_ch, len_ch, zc in (
        (1.8, 0.5, 0.10, 1.2, 2.96, 5.48),   # z in [4.0, 6.96] -> 0.04 mm cap
        (1.8, 0.5, 0.16, 1.2, 2.93, 5.465),  # z in [4.0, 6.93] -> 0.07 mm cap
        (1.8, 0.5, 0.16, 1.2, 2.92, 5.46),   # z in [4.0, 6.92] -> 0.08 mm cap
        (3.5, 1.5, 0.50, 2.0, 3.00, 5.30),   # z in [3.8, 6.80] -> 0.20 mm cap
    ):
        r_cap = build_crown_on_tibase(
            *z_cylinder(r_out, 0.0, 7.0, 32), *tb,
            axis_lps=[0.0, 0.0, 1.0], axis_origin_lps=[0.0, 0.0, 0.0],
            params=tb_params(
                chimney_reach="tibase_top",
                screw_channel_enabled=True,
                min_thickness_mm=t_min,
                spacing_mm=s,
                gap_mm=0.2,
            ),
            screw_channel=ScrewChannelSpec(d_ch, len_ch, (0.0, 0.0, zc), (0.0, 0.0, 1.0)),
        )
        assert r_cap.verification["screw_channel_through"] is False
        assert r_cap.verification["screw_channel_blind"] is True
        assert r_cap.verification["screw_channel_blocking_thickness_mm"] > 0.03
        assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in r_cap.warnings)

    # 2. Sloped occlusal cusp overhangs (0.27-0.37 mm buccal rim cap):
    sloped = _sloped_cylinder(1.8, 0.0, 6.5, 1.5, 64)
    for s, len_ch, zc in ((0.10, 3.6, 5.30), (0.16, 3.5, 5.25)):
        r_sl = build_crown_on_tibase(
            *sloped, *tb,
            axis_lps=[0.0, 0.0, 1.0], axis_origin_lps=[0.0, 0.0, 0.0],
            params=tb_params(chimney_reach="tibase_top", screw_channel_enabled=True, spacing_mm=s, gap_mm=0.2),
            screw_channel=ScrewChannelSpec(1.2, len_ch, (0.0, 0.0, zc), (0.0, 0.0, 1.0)),
        )
        v_sl = r_sl.verification
        assert v_sl["screw_channel_through"] is False
        assert v_sl["screw_channel_blind"] is True
        assert v_sl["screw_channel_min_clearance_radius_mm"] < v_sl["screw_channel_disk_radius_checked_mm"]
        assert any(w.startswith("screw_channel_blind_or_incomplete:") for w in r_sl.warnings)

    # 3. Inter-ring blocks (0.25x0.40x1.0 & 0.32x0.30x1.0) & radial fin (0.30x0.20x1.0) across ALL 72 SO(3) spins,
    #    while clean D=2.4 through-channel control passes across all 72 spins:
    tb24 = z_cylinder(1.5, -1.0, 3.0, 48)
    clean24 = build_crown_on_tibase(
        *z_cylinder(3.0, 0.0, 7.0, 48), *tb24,
        axis_lps=[0.0, 0.0, 1.0], axis_origin_lps=[0.0, 0.0, 0.0],
        params=tb_params(chimney_reach="tibase_top", screw_channel_enabled=True, spacing_mm=0.1, gap_mm=0.2),
        screw_channel=ScrewChannelSpec(2.4, 5.0, (0.0, 0.0, 5.5), (0.0, 0.0, 1.0)),
    )
    assert clean24.verification["screw_channel_through"] is True

    for deg in range(0, 360, 5):
        rz = Rotation.from_euler("z", float(deg), degrees=True).as_matrix()
        qc_clean = _verify_screw_channel_through_passage(
            (rz @ clean24.vertices_lps.T).T, clean24.faces,
            ch_radius=1.2, ch_length=5.0,
            ch_center_local=np.array([0.0, 0.0, 5.5]),
            ch_dir_local=np.array([0.0, 0.0, 1.0]),
            socket_phi_gap=None,
            socket_origin=np.zeros(3),
            socket_spacing=0.1,
            tibase_verts_local=(rz @ tb24[0].T).T,
            tibase_gap_mm=0.2,
            tibase_top_z=3.0,
            chimney_top_z=4.0,
            channel_disjoint=False,
            euler=clean24.euler,
            tibase_faces_local=tb24[1],
            n_components=1,
        )
        assert qc_clean["screw_channel_through"] is True

    for box_lo, box_hi, exp_min_r in (
        ((0.55, -0.20, 5.0), (0.80, 0.20, 6.0), 0.55),
        ((0.52, -0.15, 5.0), (0.84, 0.15, 6.0), 0.52),
        ((0.75, -0.10, 5.0), (1.05, 0.10, 6.0), 0.75),
    ):
        bv, bf = _box(box_lo, box_hi)
        comb_v0 = np.vstack([clean24.vertices_lps, bv])
        comb_f0 = np.vstack([clean24.faces, bf + len(clean24.vertices_lps)])
        min_radii: List[float] = []
        for deg in range(0, 360, 5):
            rz = Rotation.from_euler("z", float(deg), degrees=True).as_matrix()
            qc_blk = _verify_screw_channel_through_passage(
                (rz @ comb_v0.T).T, comb_f0,
                ch_radius=1.2, ch_length=5.0,
                ch_center_local=np.array([0.0, 0.0, 5.5]),
                ch_dir_local=np.array([0.0, 0.0, 1.0]),
                socket_phi_gap=None,
                socket_origin=np.zeros(3),
                socket_spacing=0.1,
                tibase_verts_local=(rz @ tb24[0].T).T,
                tibase_gap_mm=0.2,
                tibase_top_z=3.0,
                chimney_top_z=4.0,
                channel_disjoint=False,
                euler=2,
                tibase_faces_local=tb24[1],
                n_components=2,
            )
            assert qc_blk["screw_channel_through"] is False
            assert qc_blk["screw_channel_blind"] is True
            assert "clearance_cylinder_obstructed" in qc_blk["screw_channel_block_reasons"]
            min_radii.append(float(qc_blk["screw_channel_min_clearance_radius_mm"]))
        assert len(min_radii) == 72
        assert max(min_radii) - min(min_radii) < 1e-12
        assert min_radii[0] == pytest.approx(exp_min_r, abs=1e-12)

    # 4. Genuine clean small (D=0.45, s=0.16), coarse (D=2.0, s=0.5) & angled (20 deg) through-channels still pass:
    ov_c, of_c = z_cylinder(3.5, 0.0, 7.0, 48)
    for d_ch, s, t_min, d_vec in (
        (0.45, 0.16, 0.5, (0.0, 0.0, 1.0)),
        (2.00, 0.50, 1.5, (0.0, 0.0, 1.0)),
        (1.20, 0.16, 0.5, (0.21, -0.19, 0.959)),
    ):
        dn = np.asarray(d_vec, dtype=np.float64) / np.linalg.norm(d_vec)
        cn = np.array([0.0, 0.0, 3.2]) + 2.2 * dn
        rc = build_crown_on_tibase(
            ov_c, of_c, *tb24,
            axis_lps=[0.0, 0.0, 1.0], axis_origin_lps=[0.0, 0.0, 0.0],
            params=tb_params(chimney_reach="tibase_top", screw_channel_enabled=True, spacing_mm=s, min_thickness_mm=t_min, gap_mm=0.2),
            screw_channel=ScrewChannelSpec(d_ch, 6.0, tuple(float(x) for x in cn), tuple(float(x) for x in dn)),
        )
        assert rc.verification["screw_channel_through"] is True
        assert rc.verification["screw_channel_blind"] is False

    # 5. Unbalanced ray crossing parity fails closed (returns None, never silently drops unclosed solid interval):
    u0 = np.array([-1.0], dtype=np.float64)
    v0 = np.array([-1.0], dtype=np.float64)
    t0 = np.array([5.0], dtype=np.float64)
    u1 = np.array([-1.0], dtype=np.float64)
    v1 = np.array([2.0], dtype=np.float64)
    t1 = np.array([5.0], dtype=np.float64)
    u2 = np.array([2.0], dtype=np.float64)
    v2 = np.array([-1.0], dtype=np.float64)
    t2 = np.array([5.0], dtype=np.float64)
    assert _ray_solid_intervals_in_frame(
        u0, v0, t0, u1, v1, t1, u2, v2, t2,
        np.array([-1.0]), np.array([2.0]), np.array([-1.0]), np.array([2.0]),
        0.0, 0.0, 0.5,
    ) is None


def test_09_p2_1_sibling_public_api_bool_and_overflow_guards() -> None:
    a = z_cylinder(1.0, 0.0, 2.0, 16)
    b = z_cylinder(1.0, 0.5, 2.5, 16)

    # 1. carve_meshes & count_components bool / 10**400 / 1<<15000 guards:
    for kw in (
        dict(op=True, tolerance_mm=1.0, spacing_mm=0.2),
        dict(op=False, tolerance_mm=1.0, spacing_mm=0.2),
        dict(op=np.bool_(True), tolerance_mm=1.0, spacing_mm=0.2),
        dict(op=10**400, tolerance_mm=1.0, spacing_mm=0.2),
        dict(op=1 << 15000, tolerance_mm=1.0, spacing_mm=0.2),
        dict(op=0, tolerance_mm=True, spacing_mm=0.2),
        dict(op=0, tolerance_mm=10**400, spacing_mm=0.2),
        dict(op=0, tolerance_mm=1.0, spacing_mm=True),
        dict(op=0, tolerance_mm=1.0, spacing_mm=10**400),
        dict(op=0, tolerance_mm=1.0, spacing_mm=0.2, max_voxels=True),
        dict(op=0, tolerance_mm=1.0, spacing_mm=0.2, max_voxels=10**400),
    ):
        with pytest.raises(CrownTiBaseError):
            carve_meshes(*a, *b, **kw)  # type: ignore[arg-type]

    for bad_f, bad_n in (
        (a[1], True),
        (a[1], 10**400),
        (np.zeros((2, 3), dtype=bool), 4),
        ([[0, 1, True]], 4),
        ([[10**400, 0, 1]], 4),
    ):
        with pytest.raises(CrownTiBaseError):
            count_components(bad_f, bad_n)  # type: ignore[arg-type]

    # 2. CrownTiBaseParams.validate() & EmergenceProfileSpec.validate() bool / 10**400 / negative int guards:
    for bad_pr in (
        tb_params(gap_mm=10**400),
        tb_params(gap_mm=True),
        tb_params(min_thickness_mm=10**400),
        tb_params(min_thickness_mm=True),
        tb_params(spacing_mm=10**400),
        tb_params(spacing_mm=True),
        tb_params(tibase_margin_mm=10**400),
        tb_params(chimney_cut_below_top_mm=10**400),
        tb_params(chimney_extension_mm=10**400),
        tb_params(local_tolerance_mm=10**400),
        tb_params(max_voxels=True),
        tb_params(max_voxels=-1),
        tb_params(max_voxels=10**400),
        tb_params(max_pair_evals=True),
        tb_params(max_pair_evals=0),
        tb_params(max_pair_evals=10**400),
        tb_params(iso_method=True),
        tb_params(sdf_backend=True),
    ):
        with pytest.raises(CrownTiBaseError):
            bad_pr.validate()

    for bad_ep in (
        EmergenceProfileSpec(tibase_diameter_mm=10**400),  # type: ignore[arg-type]
        EmergenceProfileSpec(tibase_diameter_mm=True),  # type: ignore[arg-type]
        EmergenceProfileSpec(tibase_diameter_mm=4.0, bevel_height_h_mm=10**400),  # type: ignore[arg-type]
        EmergenceProfileSpec(tibase_diameter_mm=4.0, margin_z_offset_mm=10**400),  # type: ignore[arg-type]
        EmergenceProfileSpec(tibase_diameter_mm=4.0, bevel_factor=10**400),  # type: ignore[arg-type]
        EmergenceProfileSpec(tibase_diameter_mm=4.0, outer_scale=10**400),  # type: ignore[arg-type]
        EmergenceProfileSpec(tibase_diameter_mm=4.0, sides=True),  # type: ignore[arg-type]
        EmergenceProfileSpec(tibase_diameter_mm=4.0, sides=10**400),  # type: ignore[arg-type]
        EmergenceProfileSpec(tibase_diameter_mm=4.0, sides=1 << 15000),  # type: ignore[arg-type]
    ):
        with pytest.raises(CrownTiBaseError):
            bad_ep.validate()

    # 3. emergence_profile_cutter_mesh bool / 10**400 guards:
    ep_ok = EmergenceProfileSpec(tibase_diameter_mm=4.0, sides=16)
    for bad_em_kw in (
        dict(origin_lps=(False, False, True)),
        dict(origin_lps=(10**400, 0.0, 0.0)),
        dict(axis_lps=(False, False, True)),
        dict(axis_lps=(0.0, 0.0, 10**400)),
        dict(transform_lps=[[1.0, 0.0, 0.0, True], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        dict(transform_lps=np.eye(4, dtype=bool)),
        dict(transform_lps=[[10**400, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
    ):
        with pytest.raises(CrownTiBaseError):
            emergence_profile_cutter_mesh(ep_ok, **bad_em_kw)

    # 4. load_crown_tibase_params & run_prosthetic_pipeline bool / 10**400 guards:
    for bad_lkw in (
        dict(gap_mm=10**400),
        dict(gap_mm=True),
        dict(gap_mm=0.2, min_thickness_mm=10**400),
        dict(gap_mm=0.2, min_thickness_mm=True),
        dict(gap_mm=0.2, tibase_diameter_mm=10**400),
        dict(gap_mm=0.2, tibase_diameter_mm=True),
    ):
        with pytest.raises(CrownTiBaseError):
            load_crown_tibase_params(**bad_lkw)  # type: ignore[arg-type]

    v_p, f_p, ctrl_p = _prep_mesh()
    for bad_pi in (
        p.ProstheticInputs(v_p, f_p, ctrl_p, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 2.0]), 10**400),  # type: ignore[arg-type]
        p.ProstheticInputs(v_p, f_p, ctrl_p, (False, False, True), np.array([0.0, 0.0, 2.0]), 0.2),  # type: ignore[arg-type]
        p.ProstheticInputs(v_p, f_p, ctrl_p, np.array([0.0, 0.0, 1.0]), (False, False, True), 0.2),  # type: ignore[arg-type]
        p.ProstheticInputs(v_p, f_p, ctrl_p, np.array([0.0, 0.0, 1.0]), (10**400, 0.0, 2.0), 0.2),  # type: ignore[arg-type]
        p.ProstheticInputs(
            v_p, f_p, ctrl_p, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 2.0]), 0.2,
            tibase=p.CrownTiBaseInputs(*a, *b, np.array([0.0, 0.0, 1.0]), np.zeros(3), min_thickness_mm=10**400),  # type: ignore[arg-type]
        ),
        p.ProstheticInputs(
            v_p, f_p, ctrl_p, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 2.0]), 0.2,
            contacts=p.CrownContactInputs(Path("crown.stl"), Path("opp.stl"), 10**400, 0.1, 20.0),  # type: ignore[arg-type]
        ),
    ):
        with pytest.raises(p.ProstheticError):
            p.run_prosthetic_pipeline(bad_pi)


def test_10_p3_1_and_p3_2_readonly_buffers_validator_and_container_type_guard() -> None:
    # P3-2: _strict_vec3_tb rejects non-(tuple, list, ndarray) containers BEFORE calling __iter__:
    for bad_vec in (_FailingIterable(), (x for x in (1.0, 2.0, 3.0)), UserList([1.0, 2.0, 3.0]), deque([1.0, 2.0, 3.0])):
        with pytest.raises(CrownTiBaseError):
            _strict_vec3_tb(bad_vec, "vec3")

    # P3-1: build_crown_on_tibase buffers are immutable read-only copies:
    r_tb = build_crown_on_tibase(
        *z_cylinder(1.8, 0.0, 6.0, 24), *z_cylinder(1.0, -0.5, 2.5, 24),
        axis_lps=[0.0, 0.0, 1.0], axis_origin_lps=[0.0, 0.0, 0.0],
        params=tb_params(chimney_reach="tibase_top", screw_channel_enabled=False, min_thickness_mm=0.6, spacing_mm=0.2, gap_mm=0.2),
    )
    assert r_tb.vertices_lps.flags.writeable is False
    assert r_tb.faces.flags.writeable is False
    with pytest.raises(ValueError):
        r_tb.vertices_lps[0, 0] = 999.0
    with pytest.raises(ValueError):
        r_tb.faces[0, 0] = 0

    # P3-1: _validate_closed_arbitrary_genus_mesh wraps self_intersections ValueError & 10**400 OverflowError
    #       into CrownError and enforces [min_size_mm, max_size_mm] unit bounds directly:
    cyl_v, cyl_f = z_cylinder(2.0, 0.0, 4.0, 24)
    with patch("ivn.mesh_selfint.self_intersections", side_effect=ValueError("injected selfint ValueError")):
        with pytest.raises(cr.CrownError, match="self-intersection check failed"):
            p._validate_closed_arbitrary_genus_mesh(cyl_v, cyl_f, role="direct_call")
    with pytest.raises(cr.CrownError, match="unit/size"):
        p._validate_closed_arbitrary_genus_mesh(cyl_v, cyl_f, role="direct_call", min_size_mm=0.1, max_size_mm=1.0)
    with pytest.raises(cr.CrownError):
        p._validate_closed_arbitrary_genus_mesh(cyl_v, cyl_f, role="direct_call", min_size_mm=0.1, max_size_mm=None)
    with pytest.raises(cr.CrownError):
        p._validate_closed_arbitrary_genus_mesh([[10**400, 0, 0]] * 4, cyl_f[:4], role="direct_call")  # type: ignore[arg-type]

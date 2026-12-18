"""Wave19 P0/P1 regressions (GULTRA3 QC audit batch 2 @ e754939a).

- P0 Z-1: zygomatic "apical" anchorage must be the most-apical contiguous enclosed bone
  interval, never the sum of alveolar crest + zygoma bone along the whole body.
- P0 BR-2: a subcrestal planned platform must not be silently lifted onto the cut plane for
  the vital-structure (IAN) clearance cylinder.
- P1 BR-1: the bone-reduction depth must cover bone removed between implant sites.

Synthetic analytic phantoms only (no PHI); every geometric case is checked at identity and
under 10 random SE(3) poses with ~1000 mm translations (< 1e-11 mm drift).
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.bone_reduction_qc import (  # noqa: E402
    AlveoloplastyPlaneSpec,
    BoneReductionQC,
    BoneReductionQCError,
    BoneReductionThresholds,
    ReductionSiteSpec,
    VitalStructurePolylineSpec,
    evaluate_bone_reduction_qc,
)
from ivn.zygomatic_anchorage_qc import (  # noqa: E402
    ZygomaticAnchorageThresholds,
    ZygomaticImplantSpec,
    evaluate_zygomatic_anchorage_qc,
)
from ImplantVNLib.logic.bone_reduction_step import (  # noqa: E402
    BoneReductionStepError,
    bone_reduction_diagnostics,
)
from ImplantVNLib.logic.zygomatic_anchorage_step import zygomatic_anchorage_diagnostics  # noqa: E402

_SE3_TOL = 1e-11
_N_POSES = 10


# ---------------------------------------------------------------------------
# Analytic builders
# ---------------------------------------------------------------------------


def _closed_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return v, f


def _combine(meshes: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    vs: List[np.ndarray] = []
    fs: List[np.ndarray] = []
    off = 0
    for v, f in meshes:
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.vstack(vs), np.vstack(fs)


def _peak_ridge_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Closed prism (y in [-5, 5]) of the XZ profile: ridge top z=14 with a bony peak to z=30 at x=0."""
    prof = [(-20.0, 0.0), (0.0, 0.0), (20.0, 0.0), (20.0, 14.0), (5.0, 14.0), (0.0, 30.0), (-5.0, 14.0), (-20.0, 14.0)]
    fan = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 6, 7), (1, 7, 0)]
    n = len(prof)
    v = np.array([[x, -5.0, z] for x, z in prof] + [[x, 5.0, z] for x, z in prof], dtype=np.float64)
    f: List[List[int]] = []
    for k in range(n):
        kn = (k + 1) % n
        f.append([k, n + kn, kn])
        f.append([k, n + k, n + kn])
    for a, b, c in fan:
        f.append([a, b, c])
        f.append([n + a, n + c, n + b])
    f_arr = np.array(f, dtype=np.int64)
    vol = np.einsum("ij,ij->i", v[f_arr[:, 0]], np.cross(v[f_arr[:, 1]], v[f_arr[:, 2]])).sum() / 6.0
    if vol < 0.0:
        f_arr = f_arr[:, ::-1].copy()
    return v, f_arr


def _poses() -> List[Tuple[np.ndarray, np.ndarray]]:
    out: List[Tuple[np.ndarray, np.ndarray]] = [(np.eye(3), np.zeros(3))]
    rng = np.random.default_rng(19019)
    for _ in range(_N_POSES):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q * np.sign(np.diag(r))[None, :]
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        t = rng.uniform(-1000.0, 1000.0, size=3)
        out.append((q, t))
    return out


def _tp(rot: np.ndarray, t: np.ndarray, p: Sequence[float]) -> Tuple[float, float, float]:
    o = rot @ np.asarray(p, dtype=np.float64) + t
    return (float(o[0]), float(o[1]), float(o[2]))


def _tv(rot: np.ndarray, d: Sequence[float]) -> Tuple[float, float, float]:
    o = rot @ np.asarray(d, dtype=np.float64)
    n = float(np.linalg.norm(o))
    return (float(o[0] / n), float(o[1] / n), float(o[2] / n))


# ---------------------------------------------------------------------------
# P0 Z-1 — zygomatic apical anchorage
# ---------------------------------------------------------------------------


def _zyg_thresholds(**kw: float) -> ZygomaticAnchorageThresholds:
    base = dict(
        min_apical_bone_engagement_mm=10.0,
        min_orbital_floor_clearance_mm=2.0,
        min_neurovascular_clearance_mm=2.0,
        max_apical_protrusion_past_cortex_mm=1.5,
        min_inter_zygomatic_clearance_mm=3.0,
        max_coronal_palatal_cantilever_mm=5.0,
    )
    base.update(kw)
    return ZygomaticAnchorageThresholds(**base)


def _zyg_eval(
    bone: Tuple[np.ndarray, np.ndarray],
    rot: np.ndarray,
    t: np.ndarray,
    *,
    length: float = 41.0,
    over: float = 0.0,
    th: Optional[ZygomaticAnchorageThresholds] = None,
):
    bv, bf = bone
    imp = ZygomaticImplantSpec(
        "ZYG_16", _tp(rot, t, (0.0, 0.0, 0.0)), _tv(rot, (0.0, 0.0, 1.0)), length, 4.2, 3.6, over, "intrasinus"
    )
    return evaluate_zygomatic_anchorage_qc([imp], bv @ rot.T + t, bf, thresholds=th or _zyg_thresholds())


def test_z1_unified_maxilla_zygoma_mesh_counts_only_apical_zygoma_bone_se3() -> None:
    """Alveolar z in [-1, 15] + zygoma z in [40.5, 60], L = 41: oracle apical engagement 0.5 mm -> FAIL.

    The pre-fix code summed both enclosed intervals (15.0 + 0.5 = 15.5 mm) and returned PASS.
    """
    bone = _combine([_closed_box(-8.0, 8.0, -8.0, 8.0, -1.0, 15.0), _closed_box(-12.0, 12.0, -12.0, 12.0, 40.5, 60.0)])
    ref = None
    for rot, t in _poses():
        qc = _zyg_eval(bone, rot, t)
        m = qc.per_implant[0]
        assert m.apical_bone_engagement_mm == pytest.approx(0.5, abs=_SE3_TOL)
        # Axis engagement (total bone on the axis) still reports both segments.
        assert m.axis_bone_engagement_mm == pytest.approx(15.5, abs=_SE3_TOL)
        assert m.apical_cortex_protrusion_mm == pytest.approx(0.0, abs=_SE3_TOL)
        assert qc.status == "FAIL" and qc.passed is False
        assert "APICAL_ANCHORAGE_INSUFFICIENT" in qc.failure_reasons
        if ref is None:
            ref = m.apical_bone_engagement_mm
        assert abs(m.apical_bone_engagement_mm - ref) < _SE3_TOL
    diag = zygomatic_anchorage_diagnostics(_zyg_eval(bone, np.eye(3), np.zeros(3)))
    assert diag["status"] == "FAIL"


def test_z1_control_12mm_zygoma_engagement_passes_se3() -> None:
    """Alveolar z in [-1, 15] + zygoma z in [29, 60], L = 41: apical engagement 12 mm >= 10 -> PASS."""
    bone = _combine([_closed_box(-8.0, 8.0, -8.0, 8.0, -1.0, 15.0), _closed_box(-12.0, 12.0, -12.0, 12.0, 29.0, 60.0)])
    for rot, t in _poses():
        qc = _zyg_eval(bone, rot, t)
        m = qc.per_implant[0]
        assert m.apical_bone_engagement_mm == pytest.approx(12.0, abs=_SE3_TOL)
        assert m.axis_bone_engagement_mm == pytest.approx(27.0, abs=_SE3_TOL)
        assert qc.status == "PASS" and qc.passed is True and qc.failure_reasons == ()
    diag = zygomatic_anchorage_diagnostics(_zyg_eval(bone, np.eye(3), np.zeros(3)))
    assert diag["status"] == "PASS"


def test_z1_single_block_unchanged_and_through_and_through_protrusion() -> None:
    """Single solid block keeps the full enclosed length; a through-and-through zygoma keeps its
    enclosed [30, 40] (10 mm) while the 2 mm apical protrusion still FAILs."""
    single = _closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 36.0)
    for rot, t in _poses():
        qc = _zyg_eval(single, rot, t, length=34.0)
        assert qc.per_implant[0].apical_bone_engagement_mm == pytest.approx(14.0, abs=_SE3_TOL)
        assert qc.status == "PASS"

    thru = _combine([_closed_box(-8.0, 8.0, -8.0, 8.0, -1.0, 15.0), _closed_box(-12.0, 12.0, -12.0, 12.0, 30.0, 40.0)])
    for rot, t in _poses():
        qc = _zyg_eval(thru, rot, t, length=42.0)
        m = qc.per_implant[0]
        assert m.apical_bone_engagement_mm == pytest.approx(10.0, abs=_SE3_TOL)
        assert m.apical_cortex_protrusion_mm == pytest.approx(2.0, abs=_SE3_TOL)
        assert qc.status == "FAIL"
        assert qc.failure_reasons == ("EXCESSIVE_APICAL_CORTEX_PROTRUSION",)


def test_z1_unenclosed_apical_zygoma_never_falls_back_to_alveolar_bone() -> None:
    """Axis inside the zygoma box but the apical frustum (r = 1.8) pokes out of its x = 1.0 wall:
    the apical segment has no full-circumference enclosure -> 0.0, never the 15 mm alveolar piece."""
    bone = _combine([_closed_box(-8.0, 8.0, -8.0, 8.0, -1.0, 15.0), _closed_box(-12.0, 1.0, -12.0, 12.0, 29.0, 60.0)])
    for rot, t in _poses():
        qc = _zyg_eval(bone, rot, t)
        m = qc.per_implant[0]
        assert m.axis_bone_engagement_mm == pytest.approx(27.0, abs=_SE3_TOL)
        assert m.apical_bone_engagement_mm == pytest.approx(0.0, abs=_SE3_TOL)
        assert qc.status == "FAIL" and "APICAL_ANCHORAGE_INSUFFICIENT" in qc.failure_reasons


def test_z1_no_bone_reports_zero_and_fails_closed() -> None:
    far = _closed_box(100.0, 120.0, 100.0, 120.0, 0.0, 50.0)
    qc = _zyg_eval(far, np.eye(3), np.zeros(3))
    assert qc.per_implant[0].apical_bone_engagement_mm == 0.0
    assert qc.passed is False and qc.status != "PASS"


# ---------------------------------------------------------------------------
# P0 BR-2 / P1 BR-1 — bone reduction
# ---------------------------------------------------------------------------


def _br_thresholds(**kw: float) -> BoneReductionThresholds:
    base = dict(
        min_plateau_width_mm=5.5,
        min_buccolingual_wall_margin_mm=0.8,
        min_plateau_area_mm2=200.0,
        min_residual_bone_height_mm=8.0,
        min_vital_structure_clearance_mm=1.5,
        max_plane_occlusal_tilt_deg=5.0,
        max_bone_reduction_depth_mm=5.0,
    )
    base.update(kw)
    return BoneReductionThresholds(**base)


def _br_eval(
    bone: Tuple[np.ndarray, np.ndarray],
    rot: np.ndarray,
    t: np.ndarray,
    site_xz: Sequence[Tuple[str, float, float]],
    *,
    th: BoneReductionThresholds,
    with_ian: bool = True,
) -> BoneReductionQC:
    bv, bf = bone
    plane = AlveoloplastyPlaneSpec(
        plane_id="PL-W19",
        origin_lps=_tp(rot, t, (0.0, 0.0, 12.0)),
        coronal_normal_lps=_tv(rot, (0.0, 0.0, 1.0)),
        occlusal_normal_lps=_tv(rot, (0.0, 0.0, 1.0)),
    )
    sites = tuple(
        ReductionSiteSpec(
            site_id=sid,
            platform_lps=_tp(rot, t, (x, 0.0, z)),
            buccolingual_dir_lps=_tv(rot, (0.0, 1.0, 0.0)),
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=9.0,
        )
        for sid, x, z in site_xz
    )
    vitals = (
        (
            VitalStructurePolylineSpec(
                structure_id="IAN-1",
                structure_kind="ian_canal",
                points_lps=(_tp(rot, t, (-18.0, 0.0, 0.5)), _tp(rot, t, (18.0, 0.0, 0.5))),
                safety_radius_mm=0.5,
            ),
        )
        if with_ian
        else ()
    )
    return evaluate_bone_reduction_qc(
        bv @ rot.T + t, bf, plane_spec=plane, sites=sites, vital_structures=vitals, thresholds=th
    )


_RIDGE_BOX = _closed_box(-20.0, 20.0, -5.0, 5.0, 0.0, 14.0)


def test_br2_on_plane_platform_ian_clearance_2mm_pass() -> None:
    """Platform z = 12 on the cut plane, apex z = 3, IAN centreline z = 0.5 (r = 0.5): clearance 2.0 -> PASS."""
    for rot, t in _poses():
        qc = _br_eval(_RIDGE_BOX, rot, t, [("S-36", 0.0, 12.0)], th=_br_thresholds())
        assert qc.min_vital_structure_clearance_mm == pytest.approx(2.0, abs=_SE3_TOL)
        assert qc.status == "PASS" and qc.passed is True and qc.failure_reasons == ()


def test_br2_subcrestal_platform_uses_true_apex_and_fails_se3() -> None:
    """Platform 3 mm subcrestal (z = 9), apex z = 0 pierces the IAN: oracle -1.0 -> FAIL.

    The pre-fix code snapped the platform onto z = 12 and reported +2.0 PASS.
    """
    ref = None
    for rot, t in _poses():
        qc = _br_eval(_RIDGE_BOX, rot, t, [("S-36", 0.0, 9.0)], th=_br_thresholds())
        assert qc.min_vital_structure_clearance_mm == pytest.approx(-1.0, abs=_SE3_TOL)
        assert qc.site_metrics[0].vital_structure_clearance_mm == pytest.approx(-1.0, abs=_SE3_TOL)
        assert qc.status == "FAIL" and qc.passed is False
        assert qc.failure_reasons == ("VITAL_STRUCTURE_CLEARANCE_VIOLATION",)
        # Plateau metrics still use the projected (u, v) on the cut plane.
        assert qc.min_plateau_width_mm == pytest.approx(10.0, abs=_SE3_TOL)
        assert qc.min_residual_bone_height_mm == pytest.approx(12.0, abs=_SE3_TOL)
        if ref is None:
            ref = qc.min_vital_structure_clearance_mm
        assert abs(qc.min_vital_structure_clearance_mm - ref) < _SE3_TOL
    diag = bone_reduction_diagnostics(_br_eval(_RIDGE_BOX, np.eye(3), np.zeros(3), [("S-36", 0.0, 9.0)], th=_br_thresholds()))
    assert diag["status"] == "FAIL"


def test_br2_partial_subcrestal_and_coronal_platforms_never_false_safe() -> None:
    """1 mm subcrestal -> apex z = 2 -> clearance 1.0 (FAIL); a platform coronal to the plane (z = 14)
    keeps the plane-seated cylinder (clearance 2.0), never the shallower literal apex (4.0)."""
    for rot, t in _poses():
        q_sub = _br_eval(_RIDGE_BOX, rot, t, [("S-36", 0.0, 11.0)], th=_br_thresholds())
        assert q_sub.min_vital_structure_clearance_mm == pytest.approx(1.0, abs=_SE3_TOL)
        assert q_sub.status == "FAIL"
        q_cor = _br_eval(_RIDGE_BOX, rot, t, [("S-36", 0.0, 14.0)], th=_br_thresholds())
        assert q_cor.min_vital_structure_clearance_mm == pytest.approx(2.0, abs=_SE3_TOL)
        assert q_cor.status == "PASS"


def test_br1_bony_peak_between_sites_reports_full_reduction_depth_se3() -> None:
    """Peak z = 30 at x = 0, sites at x = +-10 (crest z = 14), plane z = 12: depth 18 mm > 5 -> FAIL.

    The pre-fix code sampled only the site rays and reported 2.0 mm PASS.
    """
    bone = _peak_ridge_mesh()
    th = _br_thresholds(min_residual_bone_height_mm=10.0)
    sites = [("S-34", -10.0, 12.0), ("S-44", 10.0, 12.0)]
    ref = None
    for rot, t in _poses():
        qc = _br_eval(bone, rot, t, sites, th=th)
        assert qc.max_bone_reduction_depth_mm == pytest.approx(18.0, abs=_SE3_TOL)
        # Per-site ray depth is kept unchanged as the local value.
        for sm in qc.site_metrics:
            assert sm.bone_reduction_depth_mm == pytest.approx(2.0, abs=_SE3_TOL)
        assert qc.status == "FAIL" and qc.passed is False
        assert qc.failure_reasons == ("REDUCTION_DEPTH_EXCEEDED",)
        if ref is None:
            ref = qc.max_bone_reduction_depth_mm
        assert abs(qc.max_bone_reduction_depth_mm - ref) < _SE3_TOL
    q0 = _br_eval(bone, np.eye(3), np.zeros(3), sites, th=th)
    diag = bone_reduction_diagnostics(q0)
    assert diag["status"] == "FAIL"
    assert diag["metrics"]["max_bone_reduction_depth_mm"] == pytest.approx(18.0, abs=_SE3_TOL)


def test_br1_flat_ridge_depth_unchanged_and_uncut_component_ignored() -> None:
    """Flat ridge (top z = 14): depth stays 2.0.  A separate bone block entirely apical to the plane
    is not cut and cannot change the depth."""
    extra = _closed_box(40.0, 50.0, -5.0, 5.0, 0.0, 8.0)
    for bone in (_RIDGE_BOX, _combine([_RIDGE_BOX, extra])):
        qc = _br_eval(bone, np.eye(3), np.zeros(3), [("S-34", -10.0, 12.0), ("S-44", 10.0, 12.0)], th=_br_thresholds())
        assert qc.max_bone_reduction_depth_mm == pytest.approx(2.0, abs=1e-12)
        assert qc.status == "PASS"


def test_br1_forged_aggregate_below_site_rays_rejected_in_core_and_step() -> None:
    """The aggregate may exceed the per-site maximum (cut-component vertices) but never fall below it."""
    bone = _peak_ridge_mesh()
    th = _br_thresholds(min_residual_bone_height_mm=10.0, max_bone_reduction_depth_mm=25.0)
    qc = _br_eval(bone, np.eye(3), np.zeros(3), [("S-34", -10.0, 12.0), ("S-44", 10.0, 12.0)], th=th)
    assert qc.status == "PASS" and qc.max_bone_reduction_depth_mm == pytest.approx(18.0, abs=1e-12)
    with pytest.raises(BoneReductionQCError):
        replace(qc, max_bone_reduction_depth_mm=1.0)
    forged = replace(qc)
    object.__setattr__(forged, "max_bone_reduction_depth_mm", 1.0)
    orig_val = BoneReductionQC.validate
    try:
        BoneReductionQC.validate = lambda self: None  # type: ignore[assignment]
        with pytest.raises(BoneReductionStepError):
            bone_reduction_diagnostics(forged)
    finally:
        BoneReductionQC.validate = orig_val  # type: ignore[assignment]
    # A forged 18 -> 30 mm aggregate stays fail-closed: classification uses the larger value.
    with pytest.raises(BoneReductionQCError):
        replace(qc, max_bone_reduction_depth_mm=30.0)
    assert math.isfinite(qc.max_bone_reduction_depth_mm)

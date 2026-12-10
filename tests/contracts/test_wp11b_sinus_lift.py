"""Contract WP-11b / A6-01 (maxillary sinus floor elevation) + phantom unit tests.

100% SYNTHETIC — NOT patient data.

Contract tests for ``ivn.sinus_lift`` are marked ``@pytest.mark.xfail(strict=True)``
until WP A6-01b implements ``ivn/sinus_lift.py``. When A6-01b is complete, remove
the ``xfail`` markers (``strict=True`` converts XPASS into a reminder failure).

All thresholds and tolerances below marked ``THAM_SO_MO`` are SYNTHETIC test
parameters ONLY — NOT clinical thresholds. Final clinical parameters must be
reviewed and approved by Technical Lead / clinician.
"""
from __future__ import annotations

import ast
import dataclasses
import gc
import inspect
import math
import sys
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import CroppedMask, planned_augmentation, rasterize_occupancy
from ivn.geom.grid import LabelMap
from ivn.sinus import segment_sinus_roi
from ivn.sinus_lift import (
    SinusLiftError,
    SinusLiftPlanSpec,
    SinusLiftResult,
    simulate_sinus_lift,
)

# THAM_SO_MO: synthetic test parameters ONLY (NOT clinical thresholds).
THAM_SO_MO_VOLUME_REL_TOL = 0.05          # 5% discretization tolerance vs closed-form analytic GT
THAM_SO_MO_RBH_TOL_MM = 0.40              # <= max(spacing) = 0.40 mm RBH discretization tolerance
THAM_SO_MO_ERROR_BUDGET_MM = 0.50         # synthetic test error budget (not clinical)
THAM_SO_MO_LIFT_RADIUS_MM = 4.0           # synthetic lateral radius (< SINUS_HALF_W_X = 6.0 mm)
THAM_SO_MO_LIFT_HEIGHT_MM = 5.0           # synthetic elevation height (z_top < SINUS_ROOF_Z = 26.0 mm)
THAM_SO_MO_SYNTH_BONE_THRESHOLD = 600.0   # synthetic CBCT bone separation (bone=1200, mucosa=80)
THAM_SO_MO_SYNTH_AIR_THRESHOLD = -400.0   # synthetic CBCT air separation (air=-1000, mucosa=80)
THAM_SO_MO_PEAK_MEM_LIMIT_BYTES = 100 * 1024 * 1024  # 100 MiB (vs ~824 MiB full float32 at 600^3)


# K11b: analytic bound of the RBH lower-bound shortfall (2*||spacing||) / lift overshoot (4*rho = 2*||spacing||) of the default synthetic grid

def _rbh_ok(res, gt):
    """K11h (Owner A): certified RBH <= GT, or explicit UNKNOWN (None, labelled, no after-budget)."""
    if res.residual_bone_height_mm is None:
        assert res.rbh_status == "UNKNOWN" and res.rbh_after_budget_mm is None
        assert "cần bác sĩ đo tay xác nhận" in str(res.rbh_unknown_reason)
        assert math.isfinite(res.residual_bone_height_display_mm)  # display only, uncertified
        return False
    assert res.rbh_status == "CERTIFIED" and res.residual_bone_height_mm <= gt + 1e-6
    return True


def _after_budget_ok(res):
    if res.residual_bone_height_mm is not None:
        assert res.rbh_after_budget_mm == pytest.approx(
            res.residual_bone_height_mm - THAM_SO_MO_ERROR_BUDGET_MM, abs=1e-6
        )


_K11B_SPN = (0.30 ** 2 + 0.25 ** 2 + 0.40 ** 2) ** 0.5


def _analytic_cylinder_volume_mm3(radius_mm: float, height_mm: float) -> float:
    """Exact closed-form volume integral_{r <= R} H dA = pi * R^2 * H."""
    return float(math.pi * (radius_mm ** 2) * height_mm)


def _analytic_dome_volume_mm3(radius_mm: float, height_mm: float) -> float:
    """Exact closed-form volume integral_{r <= R} H*(1 - r^2/R^2) dA = 0.5 * pi * R^2 * H."""
    return float(0.5 * math.pi * (radius_mm ** 2) * height_mm)


def _analytic_volume_mm3(shape: str, radius_mm: float, height_mm: float) -> float:
    if shape == "cylinder":
        return _analytic_cylinder_volume_mm3(radius_mm, height_mm)
    if shape == "dome":
        return _analytic_dome_volume_mm3(radius_mm, height_mm)
    raise ValueError(f"Unsupported shape: {shape!r}")


def _extract_graft_bool_and_affine(graft_mask: object) -> tuple[np.ndarray, np.ndarray]:
    """Extract dense bool array (for small phantoms only) and validated 4x4 affine."""
    assert hasattr(graft_mask, "affine"), "graft_mask must carry .affine"
    aff = np.asarray(graft_mask.affine, dtype=np.float64)
    assert aff.shape == (4, 4)
    if isinstance(graft_mask, CroppedMask):
        arr = graft_mask.to_dense()
    elif isinstance(graft_mask, LabelMap):
        arr = graft_mask.data
    else:
        arr = np.asarray(graft_mask, dtype=bool)
    assert arr.dtype == bool and arr.ndim == 3
    return arr, aff


def _extract_graft_coords_lps(graft_mask: object, vol: Volume) -> tuple[np.ndarray, int]:
    """Return voxel center coordinates (N, 3) in CBCT_LPS and voxel count without dense 600^3 allocation."""
    assert hasattr(graft_mask, "affine"), "graft_mask must carry .affine"
    aff = np.asarray(graft_mask.affine, dtype=np.float64)
    assert aff.shape == (4, 4)
    assert np.allclose(aff, vol.affine, atol=1e-6)
    assert graft_mask.shape == vol.data.shape  # type: ignore[attr-defined]

    if isinstance(graft_mask, CroppedMask):
        assert graft_mask.data.dtype == bool and graft_mask.data.ndim == 3
        gk, gj, gi = np.nonzero(graft_mask.data)
        ok, oj, oi = graft_mask.offset_kji
        pts = vol.index_to_lps(np.c_[gi + oi, gj + oj, gk + ok])
        return pts, int(gk.size)
    if isinstance(graft_mask, LabelMap):
        arr = graft_mask.data
    else:
        arr = np.asarray(graft_mask, dtype=bool)
    assert arr.dtype == bool and arr.ndim == 3
    gk, gj, gi = np.nonzero(arr)
    pts = vol.index_to_lps(np.c_[gi, gj, gk])
    return pts, int(gk.size)


def _assert_graft_mask_geometry(
    res: SinusLiftResult,
    vol: Volume,
    spec: SinusLiftPlanSpec,
    bone_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Assert graft_mask voxel volume consistency, zero bone overlap, footprint, and dome/cylinder profile."""
    pts, n_vox = _extract_graft_coords_lps(res.graft_mask, vol)
    assert n_vox > 0, "graft_mask must be non-empty"

    vv = float(np.prod(vol.spacing))
    vox_vol_mm3 = float(n_vox) * vv
    assert abs(vox_vol_mm3 - res.planned_volume_mm3) <= max(
        res.discretization_uncertainty_mm3, 0.25 * res.planned_volume_mm3
    )
    assert abs(vox_vol_mm3 - res.planned_volume_mm3) <= 0.25 * res.planned_volume_mm3
    assert 0.0 < res.discretization_uncertainty_mm3 < 0.5 * res.planned_volume_mm3

    if bone_mask is not None:
        if isinstance(res.graft_mask, CroppedMask):
            assert not (bone_mask[res.graft_mask.bbox_slices] & res.graft_mask.data).any()
        else:
            dense, _ = _extract_graft_bool_and_affine(res.graft_mask)
            assert not (dense & bone_mask).any()

    p0 = np.asarray(spec.site_lps, dtype=np.float64)
    a_hat = np.asarray(spec.axis_lps, dtype=np.float64)
    a_hat = a_hat / np.linalg.norm(a_hat)
    rel = pts - p0[None, :]
    w = rel @ a_hat
    r = np.linalg.norm(rel - w[:, None] * a_hat[None, :], axis=1)

    max_sp = float(max(vol.spacing))
    assert float(r.max()) <= spec.lift_radius_mm + 0.5 * max_sp + 1e-6

    r_center = min(0.8, 0.5 * spec.lift_radius_mm)
    r_rim = 0.75 * spec.lift_radius_mm
    h_center = (float(np.count_nonzero(r <= r_center)) * vv) / (math.pi * (r_center ** 2))
    h_rim = (float(np.count_nonzero(r >= r_rim)) * vv) / (
        math.pi * ((spec.lift_radius_mm ** 2) - (r_rim ** 2))
    )
    assert h_center >= 0.75 * spec.elevation_height_mm
    if spec.shape == "dome":
        assert h_rim < 0.55 * spec.elevation_height_mm
    elif spec.shape == "cylinder":
        assert h_rim >= 0.75 * spec.elevation_height_mm
    return pts


@pytest.fixture(scope="module")
def sinus_no_mucosa(tmp_path_factory):
    d = tmp_path_factory.mktemp("sinus_lift_no_mucosa")
    gt = PS.write_sinus_phantom(d, mucosa_thickness_mm=0.0, seed=0)
    vol = load_series(d)
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    return {
        "gt": gt,
        "vol": vol,
        "bone_gt": LabelMap(gt["bone_mask"], gt["affine"]),
        "air_gt": LabelMap(gt["air_mask"], gt["affine"]),
        "bone_seg": LabelMap(seg.bone_mask, seg.affine),
        "air_seg": LabelMap(seg.air_mask, seg.affine),
    }


@pytest.fixture(scope="module")
def sinus_thick_mucosa(tmp_path_factory):
    d = tmp_path_factory.mktemp("sinus_lift_thick_mucosa")
    gt = PS.write_sinus_phantom(d, mucosa_thickness_mm=4.0, seed=1)
    vol = load_series(d)
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    return {
        "gt": gt,
        "vol": vol,
        "bone_gt": LabelMap(gt["bone_mask"], gt["affine"]),
        "air_gt": LabelMap(gt["air_mask"], gt["affine"]),
        "bone_seg": LabelMap(seg.bone_mask, seg.affine),
        "air_seg": LabelMap(seg.air_mask, seg.affine),
    }


@pytest.fixture(scope="module")
def sinus_flipped(tmp_path_factory):
    d = tmp_path_factory.mktemp("sinus_lift_flipped")
    gt = PS.write_sinus_phantom(
        d,
        mucosa_thickness_mm=0.0,
        row_dir=(-1, 0, 0),
        col_dir=(0, 1, 0),
        seed=2,
    )
    vol = load_series(d)
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    return {
        "gt": gt,
        "vol": vol,
        "bone_gt": LabelMap(gt["bone_mask"], gt["affine"]),
        "air_gt": LabelMap(gt["air_mask"], gt["affine"]),
        "bone_seg": LabelMap(seg.bone_mask, seg.affine),
        "air_seg": LabelMap(seg.air_mask, seg.affine),
    }


# ===========================================================================
# Part 1: Non-xfail unit tests for stub contract & analytic phantom helpers
# ===========================================================================


def test_sinus_lift_stub_contract_zero_clinical_thresholds_and_py39_dataclasses() -> None:
    """Verify stub dataclasses, required parameters, zero clinical defaults, and Py3.9 AST."""
    import ivn.sinus_lift as sl_mod

    assert issubclass(SinusLiftError, Exception)

    assert dataclasses.is_dataclass(SinusLiftPlanSpec)
    spec_fields = {f.name: f for f in dataclasses.fields(SinusLiftPlanSpec)}
    assert tuple(spec_fields) == (
        "site_lps",
        "axis_lps",
        "elevation_height_mm",
        "lift_radius_mm",
        "approach",
        "shape",
        "frame",
    )
    for req_name in ("site_lps", "axis_lps", "elevation_height_mm", "lift_radius_mm", "approach"):
        assert spec_fields[req_name].default is dataclasses.MISSING
        assert spec_fields[req_name].default_factory is dataclasses.MISSING
    assert spec_fields["shape"].default == "dome"
    assert spec_fields["frame"].default == "CBCT_LPS"

    assert dataclasses.is_dataclass(SinusLiftResult)
    res_fields = {f.name: f for f in dataclasses.fields(SinusLiftResult)}
    assert tuple(res_fields) == (
        "planned_volume_mm3",
        "planned_volume_cm3",
        "discretization_uncertainty_mm3",
        "elevation_height_mm",
        "residual_bone_height_mm",
        "rbh_after_budget_mm",
        "error_budget_mm",
        "approach",
        "graft_mask",
        "not_a_biological_prediction",
        "note",
        "frame",
        "residual_bone_height_display_mm",  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
        "rbh_lower_bound_mm",  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
        "rbh_lower_bound_after_budget_mm",  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
        "sinus_floor_lower_bound_point_lps",  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
        "rbh_status",  # K11h: explicit CERTIFIED/UNKNOWN label (not a clinical threshold)
        "rbh_unknown_reason",  # K11h
    )
    for name, f in res_fields.items():
        if name == "frame":
            assert f.default == "CBCT_LPS"
        elif name in (  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
            "residual_bone_height_display_mm",
            "rbh_lower_bound_mm",
            "rbh_lower_bound_after_budget_mm",
            "sinus_floor_lower_bound_point_lps",
        ):
            assert f.default is None
        elif name == "rbh_status":  # K11h: label, not a clinical value
            assert f.default == "CERTIFIED"
        elif name == "rbh_unknown_reason":
            assert f.default is None
        else:
            assert f.default is dataclasses.MISSING
            assert f.default_factory is dataclasses.MISSING

    # Missing required clinical parameters must raise TypeError (zero clinical defaults).
    with pytest.raises(TypeError):
        SinusLiftPlanSpec(site_lps=PS.SITE_LPS, axis_lps=PS.AXIS_LPS)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        SinusLiftPlanSpec(
            site_lps=PS.SITE_LPS,
            axis_lps=PS.AXIS_LPS,
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
        )  # type: ignore[call-arg]

    spec = SinusLiftPlanSpec(
        site_lps=PS.SITE_LPS,
        axis_lps=PS.AXIS_LPS,
        elevation_height_mm=THAM_SO_MO_LIFT_HEIGHT_MM,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach="lateral",
    )
    assert spec.shape == "dome"
    assert spec.frame == "CBCT_LPS"
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.elevation_height_mm = 10.0  # type: ignore[misc]

    sig = inspect.signature(simulate_sinus_lift)
    assert list(sig.parameters) == [
        "bone",
        "sinus_cavity",
        "vol",
        "spec",
        "error_budget_mm",
        "supersample",
    ]
    assert sig.parameters["error_budget_mm"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["error_budget_mm"].default is inspect.Parameter.empty
    assert sig.parameters["supersample"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["supersample"].default == 5

    with pytest.raises(TypeError):
        simulate_sinus_lift(None, None, None, spec)  # type: ignore[call-arg, arg-type]

    # Zero hardcoded public numeric thresholds in ivn.sinus_lift.
    numeric_consts = [
        name
        for name, val in vars(sl_mod).items()
        if not name.startswith("_") and isinstance(val, (int, float))
    ]
    assert numeric_consts == []

    # Verify Python 3.9 AST compatibility of ivn/sinus_lift.py.
    src_path = Path(sl_mod.__file__)
    source = src_path.read_text(encoding="utf-8")
    if sys.version_info >= (3, 9):
        ast.parse(source, filename=str(src_path), feature_version=(3, 9))


def test_phantom_sinus_analytic_lift_integrals_and_occupancy_reference(
    sinus_no_mucosa,
    sinus_thick_mucosa,
) -> None:
    """Verify exact closed-form lift integrals & ROI occupancy on curved phantom_sinus."""
    r = THAM_SO_MO_LIFT_RADIUS_MM
    h = THAM_SO_MO_LIFT_HEIGHT_MM
    gt_cyl = _analytic_cylinder_volume_mm3(r, h)
    gt_dome = _analytic_dome_volume_mm3(r, h)
    assert gt_cyl == pytest.approx(80.0 * math.pi, abs=1e-9)
    assert gt_dome == pytest.approx(40.0 * math.pi, abs=1e-9)
    assert gt_cyl == pytest.approx(251.32741228718345, abs=1e-9)
    assert gt_dome == pytest.approx(125.66370614359172, abs=1e-9)

    # Verify 2D quadrature over curved floor z_floor(x, y) = 10 + 0.05*x^2 + 0.02*y^2.
    n_grid = 400
    dx = (2.0 * r) / n_grid
    xs = np.linspace(-r + 0.5 * dx, r - 0.5 * dx, n_grid)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    r2 = gx * gx + gy * gy
    disk = r2 <= (r * r)
    z_floor = PS.sinus_floor_z(gx, gy)
    z_top_cyl = z_floor + h
    z_top_dome = z_floor + h * (1.0 - r2 / (r * r))
    quad_cyl = float(np.sum(np.where(disk, z_top_cyl - z_floor, 0.0)) * (dx * dx))
    quad_dome = float(np.sum(np.where(disk, z_top_dome - z_floor, 0.0)) * (dx * dx))
    assert quad_cyl == pytest.approx(gt_cyl, rel=1e-3)
    assert quad_dome == pytest.approx(gt_dome, rel=1e-3)
    assert float(z_top_cyl[disk].max()) < PS.SINUS_ROOF_Z

    # Verify occupancy + planned_augmentation above bony floor matches closed-form GT
    # identically for both mucosa=0.0 and mucosa=4.0.
    bbox_lps = ((-r - 1.0, -r - 1.0, PS.SINUS_FLOOR_Z - 1.0), (r + 1.0, r + 1.0, 17.0))

    def _cyl_fn(x, y, z):
        rr2 = x * x + y * y
        zf = PS.sinus_floor_z(x, y)
        return PS.sinus_cavity_fn(x, y, z) & (rr2 <= r * r) & (z > zf) & (z <= zf + h)

    def _dome_fn(x, y, z):
        rr2 = x * x + y * y
        zf = PS.sinus_floor_z(x, y)
        hh = h * (1.0 - rr2 / (r * r))
        return PS.sinus_cavity_fn(x, y, z) & (rr2 <= r * r) & (z > zf) & (z <= zf + hh)

    for case in (sinus_no_mucosa, sinus_thick_mucosa):
        vol = case["vol"]
        bone_lm = case["bone_gt"]
        assert case["gt"]["gt_rbh_mm"] == pytest.approx(5.0)
        for fn, expected_vol in ((_cyl_fn, gt_cyl), (_dome_fn, gt_dome)):
            occ = rasterize_occupancy(fn, vol, bbox_lps, supersample=5)
            aug_mask, aug_info = planned_augmentation(occ, bone_lm, vol)
            assert aug_info["planned_volume_mm3"] == pytest.approx(
                expected_vol, rel=THAM_SO_MO_VOLUME_REL_TOL
            )
            assert aug_info["planned_volume_cm3"] == pytest.approx(
                aug_info["planned_volume_mm3"] / 1000.0, abs=1e-6
            )
            assert aug_info["not_a_biological_prediction"] is True
            assert not (aug_mask.to_dense() & bone_lm.data).any()


# ===========================================================================
# Part 2: Contract tests (XFAIL STRICT) for ivn.sinus_lift (WP A6-01b)
# ===========================================================================


@pytest.mark.parametrize(
    ("shape", "approach"),
    [
        ("cylinder", "lateral"),
        ("cylinder", "crestal"),
        ("dome", "crestal"),
        ("dome", "lateral"),
    ],
)
def test_contract_cylinder_and_dome_volumes_no_mucosa(
    sinus_no_mucosa,
    shape: str,
    approach: str,
) -> None:
    """Contract 1: Cylinder & dome volumes match closed-form GT within 5% on phantom_sinus."""
    gt = sinus_no_mucosa["gt"]
    vol = sinus_no_mucosa["vol"]
    expected_mm3 = _analytic_volume_mm3(
        shape, THAM_SO_MO_LIFT_RADIUS_MM, THAM_SO_MO_LIFT_HEIGHT_MM
    )

    spec = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=THAM_SO_MO_LIFT_HEIGHT_MM,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach=approach,
        shape=shape,
    )

    for bone_key, air_key in (("bone_seg", "air_seg"), ("bone_gt", "air_gt")):
        res = simulate_sinus_lift(
            sinus_no_mucosa[bone_key],
            sinus_no_mucosa[air_key],
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
        assert isinstance(res, SinusLiftResult)
        assert res.frame == "CBCT_LPS"
        assert res.approach == approach
        assert res.elevation_height_mm == pytest.approx(THAM_SO_MO_LIFT_HEIGHT_MM)
        assert res.planned_volume_mm3 == pytest.approx(
            expected_mm3, rel=THAM_SO_MO_VOLUME_REL_TOL
        )
        assert res.planned_volume_cm3 == pytest.approx(
            res.planned_volume_mm3 / 1000.0, abs=1e-6
        )
        assert res.discretization_uncertainty_mm3 > 0.0
        _ = _rbh_ok(res, gt["gt_rbh_mm"])  # K11h: certified <= GT or labelled UNKNOWN
        assert res.error_budget_mm == pytest.approx(THAM_SO_MO_ERROR_BUDGET_MM)
        _after_budget_ok(res)
        assert res.not_a_biological_prediction is True
        assert isinstance(res.note, str) and len(res.note.strip()) > 0

        pts = _assert_graft_mask_geometry(res, vol, spec, bone_mask=gt["bone_mask"])
        floors = PS.sinus_floor_z(pts[:, 0], pts[:, 1])
        assert np.all(pts[:, 2] > floors - 1e-6)
        assert np.all(pts[:, 2] <= PS.SINUS_ROOF_Z + 1e-6)


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
def test_contract_thick_mucosa_invariance(
    sinus_no_mucosa,
    sinus_thick_mucosa,
    shape: str,
) -> None:
    """Contract 2: Thickened mucosa (4.0 mm) preserves planned volume & RBH (bony floor anchor)."""
    gt0 = sinus_no_mucosa["gt"]
    gt4 = sinus_thick_mucosa["gt"]
    vol4 = sinus_thick_mucosa["vol"]
    expected_mm3 = _analytic_volume_mm3(
        shape, THAM_SO_MO_LIFT_RADIUS_MM, THAM_SO_MO_LIFT_HEIGHT_MM
    )
    spec = SinusLiftPlanSpec(
        site_lps=gt0["site_lps"],
        axis_lps=gt0["axis_lps"],
        elevation_height_mm=THAM_SO_MO_LIFT_HEIGHT_MM,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach="lateral",
        shape=shape,
    )

    for bone_key, air_key in (("bone_seg", "air_seg"), ("bone_gt", "air_gt")):
        res0 = simulate_sinus_lift(
            sinus_no_mucosa[bone_key],
            sinus_no_mucosa[air_key],
            sinus_no_mucosa["vol"],
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
        res4 = simulate_sinus_lift(
            sinus_thick_mucosa[bone_key],
            sinus_thick_mucosa[air_key],
            vol4,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
        assert res4.planned_volume_mm3 == pytest.approx(
            expected_mm3, rel=THAM_SO_MO_VOLUME_REL_TOL
        )
        assert res4.planned_volume_mm3 == pytest.approx(
            res0.planned_volume_mm3, rel=THAM_SO_MO_VOLUME_REL_TOL
        )
        _ = _rbh_ok(res4, gt4["gt_rbh_mm"])  # K11h: certified <= GT or labelled UNKNOWN
        assert (res4.residual_bone_height_mm is None) == (res0.residual_bone_height_mm is None)
        if res4.residual_bone_height_mm is not None:
            assert res4.residual_bone_height_mm == pytest.approx(
                res0.residual_bone_height_mm, abs=1e-6
            )
        assert res4.error_budget_mm == pytest.approx(THAM_SO_MO_ERROR_BUDGET_MM)
        _after_budget_ok(res4)
        assert res4.not_a_biological_prediction is True

        # Prove the ENTIRE graft is anchored to the bony floor (not a hybrid
        # center-on-bone / rim-on-air cheater): high Dice with mucosa=0 mask,
        # z_max <= 16.5 mm (well below air-shifted ~19.8 mm), and substantial
        # volume occupying the mucosal space (10..14 mm).
        pts4 = _assert_graft_mask_geometry(res4, vol4, spec, bone_mask=gt4["bone_mask"])
        graft0, _ = _extract_graft_bool_and_affine(res0.graft_mask)
        graft4, _ = _extract_graft_bool_and_affine(res4.graft_mask)
        n0 = int(np.count_nonzero(graft0))
        n4 = int(np.count_nonzero(graft4))
        dice = (2.0 * int(np.count_nonzero(graft0 & graft4))) / (n0 + n4)
        assert dice >= 0.90, f"mucosa=4 vs mucosa=0 graft Dice {dice:.3f} < 0.90"
        assert float(pts4[:, 2].min()) < PS.SINUS_FLOOR_Z + 1.0
        assert float(pts4[:, 2].max()) <= 16.5
        vv4 = float(np.prod(vol4.spacing))
        mucosa_overlap_mm3 = float(np.count_nonzero(graft4 & gt4["mucosa_mask"])) * vv4
        assert mucosa_overlap_mm3 >= 0.65 * expected_mm3


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
def test_contract_flipped_acquisition_invariant(
    sinus_no_mucosa,
    sinus_flipped,
    shape: str,
) -> None:
    """Contract 3: Flipped acquisition orientation (row_dir=(-1,0,0)) gives identical volume."""
    gt_std = sinus_no_mucosa["gt"]
    gt_flip = sinus_flipped["gt"]
    vol_flip = sinus_flipped["vol"]
    expected_mm3 = _analytic_volume_mm3(
        shape, THAM_SO_MO_LIFT_RADIUS_MM, THAM_SO_MO_LIFT_HEIGHT_MM
    )

    spec_std = SinusLiftPlanSpec(
        site_lps=gt_std["site_lps"],
        axis_lps=gt_std["axis_lps"],
        elevation_height_mm=THAM_SO_MO_LIFT_HEIGHT_MM,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach="crestal",
        shape=shape,
    )
    spec_flip = SinusLiftPlanSpec(
        site_lps=gt_flip["site_lps"],
        axis_lps=gt_flip["axis_lps"],
        elevation_height_mm=THAM_SO_MO_LIFT_HEIGHT_MM,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach="crestal",
        shape=shape,
    )

    res_std = simulate_sinus_lift(
        sinus_no_mucosa["bone_gt"],
        sinus_no_mucosa["air_gt"],
        sinus_no_mucosa["vol"],
        spec_std,
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    res_flip = simulate_sinus_lift(
        sinus_flipped["bone_gt"],
        sinus_flipped["air_gt"],
        vol_flip,
        spec_flip,
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )

    assert res_flip.planned_volume_mm3 == pytest.approx(
        expected_mm3, rel=THAM_SO_MO_VOLUME_REL_TOL
    )
    assert res_flip.planned_volume_mm3 == pytest.approx(
        res_std.planned_volume_mm3, rel=THAM_SO_MO_VOLUME_REL_TOL
    )
    assert (res_flip.residual_bone_height_mm is None) == (res_std.residual_bone_height_mm is None)
    if res_flip.residual_bone_height_mm is not None:
        assert res_flip.residual_bone_height_mm == pytest.approx(
            res_std.residual_bone_height_mm, abs=THAM_SO_MO_RBH_TOL_MM
        )
    assert res_flip.not_a_biological_prediction is True

    _assert_graft_mask_geometry(res_flip, vol_flip, spec_flip, bone_mask=gt_flip["bone_mask"])


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
def test_contract_tilted_15deg_axis_volumes(
    sinus_no_mucosa,
    shape: str,
) -> None:
    """Contract 3b: Oblique 15-deg axis in XZ plane matches analytic cylinder/dome GT & profile."""
    gt = sinus_no_mucosa["gt"]
    vol = sinus_no_mucosa["vol"]
    theta = math.radians(15.0)
    axis_15 = (math.sin(theta), 0.0, math.cos(theta))
    r_tilt = 2.5
    h_tilt = 4.0
    expected_mm3 = _analytic_volume_mm3(shape, r_tilt, h_tilt)

    # Analytic RBH along 15-deg ray from crest (0, 0, 5.0) to curved floor z = 10 + 0.05*x^2.
    a_q = PS.FLOOR_CURVATURE_X * (axis_15[0] ** 2)
    b_q = -axis_15[2]
    c_q = PS.SINUS_FLOOR_Z - PS.CREST_Z
    t_gt = (2.0 * c_q) / (-b_q + math.sqrt(b_q * b_q - 4.0 * a_q * c_q))

    spec = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=axis_15,
        elevation_height_mm=h_tilt,
        lift_radius_mm=r_tilt,
        approach="crestal",
        shape=shape,
    )
    res = simulate_sinus_lift(
        sinus_no_mucosa["bone_gt"],
        sinus_no_mucosa["air_gt"],
        vol,
        spec,
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    assert res.frame == "CBCT_LPS"
    assert res.approach == "crestal"
    assert res.planned_volume_mm3 == pytest.approx(
        expected_mm3, rel=THAM_SO_MO_VOLUME_REL_TOL
    )
    assert res.planned_volume_cm3 == pytest.approx(
        res.planned_volume_mm3 / 1000.0, abs=1e-6
    )
    _ = _rbh_ok(res, t_gt)  # K11h: certified <= GT or labelled UNKNOWN
    assert res.error_budget_mm == pytest.approx(THAM_SO_MO_ERROR_BUDGET_MM)
    _after_budget_ok(res)
    assert res.not_a_biological_prediction is True

    pts = _assert_graft_mask_geometry(res, vol, spec, bone_mask=gt["bone_mask"])
    assert np.all(PS.sinus_cavity_fn(pts[:, 0], pts[:, 1], pts[:, 2]))


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
def test_contract_scaling_monotonicity_and_zero_bone_overlap(
    sinus_no_mucosa,
    shape: str,
) -> None:
    """Contract 4: Doubling elevation_height_mm (2.5 -> 5.0 mm) doubles volume (~2x), 0 bone overlap."""
    gt = sinus_no_mucosa["gt"]
    vol = sinus_no_mucosa["vol"]
    bone_lm = sinus_no_mucosa["bone_gt"]
    air_lm = sinus_no_mucosa["air_gt"]

    h_low = 2.5
    h_high = 5.0
    spec_low = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=h_low,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach="lateral",
        shape=shape,
    )
    spec_high = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=h_high,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach="lateral",
        shape=shape,
    )

    res_low = simulate_sinus_lift(
        bone_lm, air_lm, vol, spec_low, error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM
    )
    res_high = simulate_sinus_lift(
        bone_lm, air_lm, vol, spec_high, error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM
    )

    exp_low = _analytic_volume_mm3(shape, THAM_SO_MO_LIFT_RADIUS_MM, h_low)
    exp_high = _analytic_volume_mm3(shape, THAM_SO_MO_LIFT_RADIUS_MM, h_high)
    assert res_low.planned_volume_mm3 == pytest.approx(exp_low, rel=THAM_SO_MO_VOLUME_REL_TOL)
    assert res_high.planned_volume_mm3 == pytest.approx(exp_high, rel=THAM_SO_MO_VOLUME_REL_TOL)
    assert res_high.planned_volume_mm3 > res_low.planned_volume_mm3
    assert (res_high.planned_volume_mm3 / res_low.planned_volume_mm3) == pytest.approx(
        2.0, rel=THAM_SO_MO_VOLUME_REL_TOL
    )

    _assert_graft_mask_geometry(res_low, vol, spec_low, bone_mask=gt["bone_mask"])
    _assert_graft_mask_geometry(res_high, vol, spec_high, bone_mask=gt["bone_mask"])


def test_contract_fail_closed_bare_ndarray_and_mismatched_affines(
    sinus_no_mucosa,
    sinus_flipped,
) -> None:
    """Contract 5a: Bare ndarray, wrong shape/dtype, shifted/flipped affine, empty mask -> SinusLiftError."""
    gt = sinus_no_mucosa["gt"]
    vol = sinus_no_mucosa["vol"]
    bone_lm = sinus_no_mucosa["bone_gt"]
    air_lm = sinus_no_mucosa["air_gt"]
    spec = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=THAM_SO_MO_LIFT_HEIGHT_MM,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach="lateral",
        shape="dome",
    )

    # Bare np.ndarray without affine must fail closed.
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            gt["bone_mask"],  # type: ignore[arg-type]
            air_lm,
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            bone_lm,
            gt["air_mask"],  # type: ignore[arg-type]
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )

    # Wrong shape or non-bool dtype mask-like objects.
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            LabelMap(gt["bone_mask"][:-1], gt["affine"]),
            air_lm,
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            bone_lm,
            SimpleNamespace(data=gt["air_mask"].astype(np.uint8), affine=gt["affine"]),  # type: ignore[arg-type]
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )

    # Half-voxel shifted LabelMap affine on bone or sinus_cavity.
    shifted_aff = vol.affine.copy()
    shifted_aff[2, 3] += 0.5 * vol.spacing[2]
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            LabelMap(gt["bone_mask"], shifted_aff),
            air_lm,
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            bone_lm,
            LabelMap(gt["air_mask"], shifted_aff),
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )

    # Same-shape flipped acquisition affine mismatched with standard Volume.
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            sinus_flipped["bone_gt"],
            air_lm,
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            bone_lm,
            sinus_flipped["air_gt"],
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )

    # Empty bone or empty sinus_cavity masks.
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            LabelMap(np.zeros_like(gt["bone_mask"]), gt["affine"]),
            air_lm,
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            bone_lm,
            LabelMap(np.zeros_like(gt["air_mask"]), gt["affine"]),
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )


def test_contract_fail_closed_invalid_spec_and_budget(sinus_no_mucosa) -> None:
    """Contract 5b: Invalid elevation_height, lift_radius, approach, shape, axis, frame, budget -> SinusLiftError."""
    gt = sinus_no_mucosa["gt"]
    vol = sinus_no_mucosa["vol"]
    bone_lm = sinus_no_mucosa["bone_gt"]
    air_lm = sinus_no_mucosa["air_gt"]

    base_spec = dict(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=THAM_SO_MO_LIFT_HEIGHT_MM,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach="lateral",
        shape="dome",
        frame="CBCT_LPS",
    )

    bad_overrides = [
        {"elevation_height_mm": 0.0},
        {"elevation_height_mm": -2.0},
        {"elevation_height_mm": float("nan")},
        {"elevation_height_mm": float("inf")},
        {"elevation_height_mm": float("-inf")},
        {"elevation_height_mm": True},
        {"elevation_height_mm": False},
        {"lift_radius_mm": 0.0},
        {"lift_radius_mm": -1.5},
        {"lift_radius_mm": float("nan")},
        {"lift_radius_mm": float("inf")},
        {"lift_radius_mm": True},
        {"lift_radius_mm": False},
        {"approach": ""},
        {"approach": "auto"},
        {"approach": "osteotome"},
        {"approach": "sinus_lift_crestal"},
        {"shape": ""},
        {"shape": "sphere"},
        {"shape": "box"},
        {"axis_lps": (0.0, 0.0, 2.0)},
        {"axis_lps": (0.0, 0.0, 0.0)},
        {"axis_lps": (float("nan"), 0.0, 1.0)},
        {"axis_lps": (float("inf"), 0.0, 0.0)},
        {"axis_lps": (0.0, 0.0, -1.0)},
        {"frame": "RAS"},
        {"frame": "LPS"},
        {"frame": ""},
    ]
    for ov in bad_overrides:
        kw = dict(base_spec)
        kw.update(ov)
        with pytest.raises(SinusLiftError):
            spec = SinusLiftPlanSpec(**kw)  # type: ignore[arg-type]
            simulate_sinus_lift(
                bone_lm,
                air_lm,
                vol,
                spec,
                error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            )

    valid_spec = SinusLiftPlanSpec(**base_spec)  # type: ignore[arg-type]
    for bad_budget in (-0.1, float("nan"), float("inf"), True, False, None):
        with pytest.raises(SinusLiftError):
            simulate_sinus_lift(
                bone_lm,
                air_lm,
                vol,
                valid_spec,
                error_budget_mm=bad_budget,  # type: ignore[arg-type]
            )

    for bad_ss in (0, -1, True, False, 1.5, None):
        with pytest.raises(SinusLiftError):
            simulate_sinus_lift(
                bone_lm,
                air_lm,
                vol,
                valid_spec,
                error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
                supersample=bad_ss,  # type: ignore[arg-type]
            )


def test_contract_fail_closed_outside_fov_off_anatomy_and_exceeding_roof(
    sinus_no_mucosa,
) -> None:
    """Contract 5c: Out-of-FOV site, off-anatomy ray, and lift exceeding sinus roof/FOV -> SinusLiftError."""
    gt = sinus_no_mucosa["gt"]
    vol = sinus_no_mucosa["vol"]
    bone_lm = sinus_no_mucosa["bone_gt"]
    air_lm = sinus_no_mucosa["air_gt"]

    bad_specs = [
        # site_lps outside FOV
        SinusLiftPlanSpec(
            site_lps=(0.0, 0.0, 60.0),
            axis_lps=gt["axis_lps"],
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
            approach="lateral",
        ),
        SinusLiftPlanSpec(
            site_lps=(50.0, 0.0, PS.CREST_Z),
            axis_lps=gt["axis_lps"],
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
            approach="lateral",
        ),
        SinusLiftPlanSpec(
            site_lps=(float("nan"), 0.0, PS.CREST_Z),
            axis_lps=gt["axis_lps"],
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
            approach="lateral",
        ),
        # Off-anatomy ray through posterior cortical bone wall with no sinus cavity above
        SinusLiftPlanSpec(
            site_lps=(0.0, 14.5, PS.CREST_Z),
            axis_lps=gt["axis_lps"],
            elevation_height_mm=5.0,
            lift_radius_mm=2.0,
            approach="crestal",
        ),
        # Lift exceeding superior sinus roof (10.0 + 18.0 = 28.0 > SINUS_ROOF_Z = 26.0)
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            elevation_height_mm=18.0,
            lift_radius_mm=4.0,
            approach="lateral",
        ),
        # Lift exceeding superior volume FOV (10.0 + 25.0 = 35.0 > BOX_MAX[2] = 30.9)
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            elevation_height_mm=25.0,
            lift_radius_mm=4.0,
            approach="lateral",
        ),
        # Lift disk exceeding lateral volume FOV (R = 25.0 > BOX_MAX[0] = 20.0)
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            elevation_height_mm=5.0,
            lift_radius_mm=25.0,
            approach="lateral",
        ),
    ]
    for spec in bad_specs:
        with pytest.raises(SinusLiftError):
            simulate_sinus_lift(
                bone_lm,
                air_lm,
                vol,
                spec,
                error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            )


def test_contract_600_cubed_memory_safety() -> None:
    """Contract 6: 600^3 CBCT volume uses ROI cropping with < 100 MiB peak traced allocation."""
    shape = (600, 600, 600)
    spacing = (0.3, 0.3, 0.3)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing
    affine[:3, 3] = [-90.0, -90.0, -90.0]
    vol = Volume(
        data=np.broadcast_to(np.float32(0.0), shape),
        affine=affine,
        spacing=spacing,
        series_uid="SYNTH-600-SINUS",
    )

    # Sparse slab anatomy around origin:
    # subantral bone: z in [0, 5] mm; sinus cavity: z in (5, 20] mm; roof bone: z in (20, 23] mm.
    bone_arr = np.zeros(shape, dtype=bool)
    sinus_arr = np.zeros(shape, dtype=bool)

    def _fill_box(arr: np.ndarray, xyz_min: tuple[float, float, float], xyz_max: tuple[float, float, float]) -> None:
        lo = np.ceil(vol.lps_to_index([xyz_min])[0] - 1e-9).astype(int)
        hi = np.floor(vol.lps_to_index([xyz_max])[0] + 1e-9).astype(int) + 1
        arr[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] = True

    _fill_box(bone_arr, (-8.0, -12.0, 0.0), (8.0, 12.0, 5.0))
    _fill_box(bone_arr, (-8.0, -12.0, 20.1), (8.0, 12.0, 23.0))
    _fill_box(sinus_arr, (-6.0, -10.0, 5.1), (6.0, 10.0, 20.0))

    bone_lm = LabelMap(bone_arr, affine)
    sinus_lm = LabelMap(sinus_arr, affine)
    spec = SinusLiftPlanSpec(
        site_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        elevation_height_mm=THAM_SO_MO_LIFT_HEIGHT_MM,
        lift_radius_mm=THAM_SO_MO_LIFT_RADIUS_MM,
        approach="lateral",
        shape="dome",
    )

    gc.collect()
    tracemalloc.start()
    try:
        res = simulate_sinus_lift(
            bone_lm,
            sinus_lm,
            vol,
            spec,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        del sinus_lm, bone_lm, sinus_arr
        gc.collect()

    assert peak_bytes < THAM_SO_MO_PEAK_MEM_LIMIT_BYTES, (
        f"simulate_sinus_lift peak memory {peak_bytes / (1024 * 1024):.1f} MiB "
        f"exceeded {THAM_SO_MO_PEAK_MEM_LIMIT_BYTES / (1024 * 1024):.0f} MiB limit"
    )
    assert isinstance(res.graft_mask, CroppedMask)
    assert res.graft_mask.shape == shape
    assert np.allclose(res.graft_mask.affine, affine, atol=1e-6)
    assert res.not_a_biological_prediction is True
    _ = _rbh_ok(res, 5.0)  # K11h: certified <= GT or labelled UNKNOWN
    assert res.error_budget_mm == pytest.approx(THAM_SO_MO_ERROR_BUDGET_MM)
    _after_budget_ok(res)

    expected_dome = _analytic_dome_volume_mm3(
        THAM_SO_MO_LIFT_RADIUS_MM, THAM_SO_MO_LIFT_HEIGHT_MM
    )
    assert res.planned_volume_mm3 == pytest.approx(
        expected_dome, rel=THAM_SO_MO_VOLUME_REL_TOL
    )
    _assert_graft_mask_geometry(res, vol, spec, bone_mask=bone_arr)
    del bone_arr

"""Contract WP-02 / A2-06 (dental arch curve, CBCT panoramic CPR, FDI numbering) + phantom tests.

100% SYNTHETIC — NOT patient data.

Contract behavioral tests invoking ``ivn.pano`` functions are marked
``@pytest.mark.xfail(strict=True)`` until WP A2-06b implements ``ivn/pano.py``.
When A2-06b is complete, remove the ``xfail`` markers (``strict=True`` converts
any XPASS into a reminder failure).

All thresholds and tolerances below marked ``THAM_SO_MO`` are SYNTHETIC test
parameters ONLY — NOT clinical thresholds. Final clinical parameters must be
reviewed and approved by clinician & Technical Lead.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import ndimage

from ivn.geom import phantom_arch as PA
from ivn.geom.dicom_io import load_series
from ivn.geom.grid import LabelMap, validate_voxel_affine
from ivn.pano import (
    ArchCurve,
    FdiNumberingResult,
    FdiToothDetection,
    MissingSiteCandidate,
    PanoConfig,
    PanoError,
    PanoramicResult,
    assign_fdi_numbers,
    fit_arch_curve,
    render_panoramic,
    validate_pano_fdi_detections,
)

# ---------------------------------------------------------------------------
# THAM_SO_MO: synthetic test parameters ONLY (NOT clinical thresholds).
# ---------------------------------------------------------------------------
THAM_SO_MO_MIN_CONTROL_POINTS = 5
THAM_SO_MO_CURVE_SAMPLES = 512
THAM_SO_MO_PIXEL_SPACING_S_MM = 0.40
THAM_SO_MO_PIXEL_SPACING_Z_MM = 0.40
THAM_SO_MO_SLAB_THICKNESS_MM = 16.0
THAM_SO_MO_SLAB_STEP_MM = 0.50
THAM_SO_MO_Z_MIN_MM = -24.0
THAM_SO_MO_Z_MAX_MM = 24.0
THAM_SO_MO_MIN_TOOTH_VOXELS = 25
THAM_SO_MO_MIN_CONFIDENCE = 0.60
THAM_SO_MO_MISSING_GAP_RATIO = 1.55
THAM_SO_MO_MIDLINE_TOL_MM = 2.0
THAM_SO_MO_MAX_ARCH_OFFSET_MM = 8.0

THAM_SO_MO_ARCH_LENGTH_TOL_MM = 0.25
THAM_SO_MO_CENTROID_TOL_MM = 0.35
THAM_SO_MO_FIDUCIAL_PX_TOL = 1.25

SYNTH_PANO_CONFIG = PanoConfig(
    min_control_points=THAM_SO_MO_MIN_CONTROL_POINTS,
    curve_samples=THAM_SO_MO_CURVE_SAMPLES,
    pixel_spacing_s_mm=THAM_SO_MO_PIXEL_SPACING_S_MM,
    pixel_spacing_z_mm=THAM_SO_MO_PIXEL_SPACING_Z_MM,
    slab_thickness_mm=THAM_SO_MO_SLAB_THICKNESS_MM,
    slab_step_mm=THAM_SO_MO_SLAB_STEP_MM,
    z_min_mm=THAM_SO_MO_Z_MIN_MM,
    z_max_mm=THAM_SO_MO_Z_MAX_MM,
    projection_mode="mip",
    min_tooth_voxels=THAM_SO_MO_MIN_TOOTH_VOXELS,
    min_confidence_threshold=THAM_SO_MO_MIN_CONFIDENCE,
    missing_gap_ratio_threshold=THAM_SO_MO_MISSING_GAP_RATIO,
    midline_tolerance_mm=THAM_SO_MO_MIDLINE_TOL_MM,
    max_arch_offset_mm=THAM_SO_MO_MAX_ARCH_OFFSET_MM,
)

_XFAIL_A2_06B = pytest.mark.xfail(
    strict=True,
    raises=NotImplementedError,
    reason="WP A2-06b pano/FDI not implemented yet",
)

_VALID_PERMANENT_FDI = frozenset(PA.PERMANENT_FDI_ALL)
_VALID_IMPLANT_SITE_FDI = _VALID_PERMANENT_FDI - PA.THIRD_MOLAR_FDI


# ---------------------------------------------------------------------------
# Module-scoped synthetic fixtures (fast reuse across tests)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def phantom_full():
    return PA.build_arch_phantom(scenario="full", seed=0)


@pytest.fixture(scope="module")
def phantom_missing_r46():
    return PA.build_arch_phantom(scenario="missing_r46", seed=1)


@pytest.fixture(scope="module")
def phantom_missing_r16():
    return PA.build_arch_phantom(scenario="missing_r16", seed=2)


@pytest.fixture(scope="module")
def phantom_r46_flipped():
    return PA.build_arch_phantom(
        scenario="missing_r46",
        row_dir=(-1.0, 0.0, 0.0),
        col_dir=(0.0, -1.0, 0.0),
        seed=1,
    )


@pytest.fixture(scope="module")
def phantom_r46_rot90():
    return PA.build_arch_phantom(
        scenario="missing_r46",
        row_dir=(0.0, 1.0, 0.0),
        col_dir=(-1.0, 0.0, 0.0),
        seed=1,
    )


@pytest.fixture(scope="module")
def phantom_r46_oblique():
    return PA.build_arch_phantom(
        scenario="missing_r46",
        rotation_deg=(12.0, -8.0, 25.0),
        seed=1,
    )


@pytest.fixture(scope="module")
def phantom_r16_oblique():
    return PA.build_arch_phantom(
        scenario="missing_r16",
        rotation_deg=(-10.0, 14.0, -22.0),
        seed=2,
    )


# ===========================================================================
# Part 1: NON-XFAIL Unit Tests (Phantom Ground Truth, Chirality, Types)
# ===========================================================================


def test_phantom_analytic_arch_curves_exact_quadrature_and_closed_form() -> None:
    """Verify exact Gauss-Legendre convergence (<1e-12 mm) and closed-form curve identities."""
    model = PA.HorseshoeArchModel()
    l64 = model.arc_length_at_u(1.0, n_quad=64)
    l128 = model.arc_length_at_u(1.0, n_quad=128)
    assert abs(l64 - l128) < 1e-12

    # Check inverse u(s) accuracy round-trip
    for s_val in (0.0, 15.0, model.midline_s_mm, 100.0, l64):
        u_val = model.u_from_s(s_val)
        assert abs(model.arc_length_at_u(u_val) - s_val) < 1e-11

    # Closed-form catenary vs high-order quadrature
    b, wr, wl = 18.0, 32.5, 34.0
    cat = PA.analytic_catenary_arch(b=b, w_right=wr, w_left=wl, n_points=13)
    nodes, weights = np.polynomial.legendre.leggauss(64)
    xs = 0.5 * (wl + wr) * nodes + 0.5 * (wl - wr)
    l_cat_quad = float(0.5 * (wl + wr) * np.sum(weights * np.cosh(xs / b)))
    assert abs(cat["gt_arch_length_mm"] - l_cat_quad) < 1e-12

    # Closed-form circular arc
    circ = PA.analytic_circular_arc_arch(radius_mm=28.0, half_angle_rad=1.65)
    assert circ["gt_arch_length_mm"] == pytest.approx(2.0 * 28.0 * 1.65, abs=1e-12)
    assert circ["gt_midline_s_mm"] == pytest.approx(28.0 * 1.65, abs=1e-12)

    # 3D non-planar Curve of Spee quadrature convergence & z_override guard
    m3d = PA.HorseshoeArchModel(z_0=0.0, c_z=4.0)
    assert abs(m3d.arc_length_at_u(1.0, n_quad=64) - m3d.arc_length_at_u(1.0, n_quad=128)) < 1e-12
    with pytest.raises(ValueError, match="z_override"):
        m3d.sample_control_points(n_points=9, z_override=0.0)


def test_phantom_strict_lps_chirality_and_panoramic_ordering(phantom_full) -> None:
    """Verify strict CBCT_LPS Left/Right, Anterior/Posterior, Superior/Inferior chirality."""
    gt = phantom_full
    assert gt["frame"] == "CBCT_LPS"
    assert len(gt["gt_present_fdi"]) == 32
    assert gt["gt_missing_fdi"] == ()
    teeth = gt["gt_teeth"]

    # Left (+X) vs Right (-X)
    for fdi, spec in teeth.items():
        x, y, z = spec["centroid_lps"]
        q = fdi // 10
        if q in (1, 4):  # Patient Right
            assert x < 0.0, f"Patient Right tooth {fdi} must have x < 0 in LPS, got {x}"
            assert spec["s_mm"] < gt["gt_midline_s_mm"]
        else:  # Patient Left (Q2, Q3)
            assert x > 0.0, f"Patient Left tooth {fdi} must have x > 0 in LPS, got {x}"
            assert spec["s_mm"] > gt["gt_midline_s_mm"]
        if q in (1, 2):  # Upper
            assert z > 0.0
        else:  # Lower
            assert z < 0.0

    # Anterior (-Y) to Posterior (+Y) progression within each quadrant
    for q in (1, 2, 3, 4):
        ys = [teeth[q * 10 + slot]["centroid_lps"][1] for slot in range(1, 9)]
        assert np.all(np.diff(ys) > 0.0), f"Quadrant {q} Y must increase anterior->posterior: {ys}"

    # Superior (+Z) upper > lower for every matching slot
    for u_fdi, l_fdi in zip(PA.UPPER_FDI_LR, PA.LOWER_FDI_LR):
        assert teeth[u_fdi]["centroid_lps"][2] > teeth[l_fdi]["centroid_lps"][2] + 10.0

    # Exact panoramic Left-to-Right s_mm ordering: Q1 (18->11) < Q2 (21->28) and Q4 (48->41) < Q3 (31->38)
    s_upper = [teeth[f]["s_mm"] for f in PA.UPPER_FDI_LR]
    s_lower = [teeth[f]["s_mm"] for f in PA.LOWER_FDI_LR]
    assert np.all(np.diff(s_upper) > 0.0)
    assert np.all(np.diff(s_lower) > 0.0)


def test_phantom_asymmetry_and_missing_tooth_scenarios(
    phantom_full,
    phantom_missing_r46,
    phantom_missing_r16,
) -> None:
    """Verify Left-Right asymmetry (mirror x->-x breaks correspondence) and R46/R16 edentulous gaps."""
    teeth_full = phantom_full["gt_teeth"]

    # Bilateral mirror x -> -x cannot match opposite-side tooth centroids due to asymmetry
    max_mirror_err = 0.0
    for slot in range(1, 9):
        c_r = np.array(teeth_full[40 + slot]["centroid_lps"])
        c_l = np.array(teeth_full[30 + slot]["centroid_lps"])
        mirrored_r = np.array([-c_r[0], c_r[1], c_r[2]])
        max_mirror_err = max(max_mirror_err, float(np.linalg.norm(mirrored_r - c_l)))
    assert max_mirror_err > 1.5, f"Arch is unexpectedly symmetric under L/R mirror: {max_mirror_err}"

    # Missing R46: 46 absent, 36 present, wide gap 45 <-> 47
    r46 = phantom_missing_r46
    assert len(r46["gt_present_fdi"]) == 31
    assert 46 not in r46["gt_teeth"] and 36 in r46["gt_teeth"]
    assert r46["gt_missing_fdi"] == (46,)
    assert r46["gt_missing_implant_sites"] == (46,)
    gap_45_47 = abs(r46["gt_teeth"][45]["s_mm"] - r46["gt_teeth"][47]["s_mm"])
    gap_35_36 = abs(r46["gt_teeth"][35]["s_mm"] - r46["gt_teeth"][36]["s_mm"])
    assert gap_45_47 > 16.0 and gap_45_47 > 1.8 * gap_35_36

    # Missing R16: 16 absent, 26 present, wide gap 15 <-> 17
    r16 = phantom_missing_r16
    assert len(r16["gt_present_fdi"]) == 31
    assert 16 not in r16["gt_teeth"] and 26 in r16["gt_teeth"]
    assert r16["gt_missing_fdi"] == (16,)
    assert r16["gt_missing_implant_sites"] == (16,)
    gap_15_17 = abs(r16["gt_teeth"][15]["s_mm"] - r16["gt_teeth"][17]["s_mm"])
    gap_25_26 = abs(r16["gt_teeth"][25]["s_mm"] - r16["gt_teeth"][26]["s_mm"])
    assert gap_15_17 > 16.0 and gap_15_17 > 1.8 * gap_25_26

    # Verify clean connected components & disjoint bone vs teeth masks
    for ph in (phantom_full, r46, r16):
        vol = ph["volume"]
        t_lm: LabelMap = ph["teeth_mask"]
        b_lm: LabelMap = ph["bone_mask"]
        assert isinstance(t_lm, LabelMap) and isinstance(b_lm, LabelMap)
        assert not (t_lm.data & b_lm.data).any()
        assert float(vol.data[t_lm.data].mean()) > float(vol.data[b_lm.data].mean()) + 600.0
        _, n_comp = ndimage.label(t_lm.data)
        assert n_comp == len(ph["gt_present_fdi"])


def test_phantom_affine_invariance_and_dicom_roundtrip(
    tmp_path: Path,
    phantom_missing_r46,
    phantom_r46_flipped,
    phantom_r46_rot90,
    phantom_r46_oblique,
) -> None:
    """Verify flipped/rotated affines preserve exact LPS tooth centroids and DICOM round-trip."""
    for ph in (phantom_missing_r46, phantom_r46_flipped, phantom_r46_rot90, phantom_r46_oblique):
        vol = ph["volume"]
        validate_voxel_affine(vol.affine, name="phantom.affine")
        lbl, n = ndimage.label(ph["teeth_mask"].data)
        assert n == 31
        max_err = 0.0
        for cid in range(1, n + 1):
            ks, js, is_ = np.nonzero(lbl == cid)
            pts = vol.index_to_lps(np.c_[is_, js, ks])
            c = pts.mean(axis=0)
            best_d = min(
                float(np.linalg.norm(c - np.array(spec["centroid_lps"])))
                for spec in ph["gt_teeth"].values()
            )
            max_err = max(max_err, best_d)
        assert max_err < 0.25

    # DICOM write + load_series round-trip with flipped orientation & reversed InstanceNumber
    dcm_dir = tmp_path / "arch_dcm"
    gt_d = PA.write_arch_dicom_phantom(
        dcm_dir,
        scenario="missing_r46",
        row_dir=(-1.0, 0.0, 0.0),
        col_dir=(0.0, -1.0, 0.0),
        seed=5,
    )
    vol_d = load_series(dcm_dir)
    assert np.allclose(vol_d.affine, gt_d["affine"], atol=1e-5)
    assert vol_d.spacing == pytest.approx(gt_d["spacing"], abs=1e-5)
    assert vol_d.data.shape == gt_d["shape"]


def test_phantom_adversarial_variants_construct_expected_defects(phantom_missing_r46) -> None:
    """Verify all adversarial arch phantom builders expose their intended defect."""
    empty_t = PA.build_adversarial_arch_variant("empty_teeth_mask")
    assert isinstance(empty_t["teeth_mask"], LabelMap) and not empty_t["teeth_mask"].data.any()

    empty_b = PA.build_adversarial_arch_variant("empty_bone_mask")
    assert isinstance(empty_b["bone_mask"], LabelMap) and not empty_b["bone_mask"].data.any()

    bare = PA.build_adversarial_arch_variant("bare_ndarray_mask")
    assert isinstance(bare["teeth_mask"], np.ndarray) and not hasattr(bare["teeth_mask"], "affine")

    shifted = PA.build_adversarial_arch_variant("shifted_affine_mask")
    assert not np.allclose(shifted["teeth_mask"].affine, phantom_missing_r46["affine"])

    lh = PA.build_adversarial_arch_variant("left_handed_volume")
    assert float(np.linalg.det(lh["volume"].affine[:3, :3])) < 0.0

    collinear = PA.build_adversarial_arch_variant("collinear_control_points")
    _, s_vals, _ = np.linalg.svd(
        collinear["control_points_lps"][:, :2] - collinear["control_points_lps"][:, :2].mean(axis=0)
    )
    assert float(s_vals[1]) < 1e-10


def test_pano_stub_contract_zero_clinical_defaults_and_py39() -> None:
    """Verify PanoConfig has zero defaults, zero public numeric constants, and Py3.9 AST."""
    import ivn.pano as pano_mod

    assert issubclass(PanoError, Exception)
    assert dataclasses.is_dataclass(PanoConfig)
    cfg_fields = dataclasses.fields(PanoConfig)
    assert len(cfg_fields) == 14
    for f in cfg_fields:
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING

    with pytest.raises(TypeError):
        PanoConfig(min_control_points=5)  # type: ignore[call-arg]

    with pytest.raises(dataclasses.FrozenInstanceError):
        SYNTH_PANO_CONFIG.slab_thickness_mm = 20.0  # type: ignore[misc]

    for cls in (ArchCurve, PanoramicResult, FdiNumberingResult):
        assert dataclasses.is_dataclass(cls)
        fmap = {f.name: f for f in dataclasses.fields(cls)}
        assert fmap["frame"].default == "CBCT_LPS"
        assert fmap["review_status"].default == "draft_ai"
        assert fmap["review_status"].default != "approved"

    for fn in (fit_arch_curve, render_panoramic, assign_fdi_numbers, validate_pano_fdi_detections):
        sig = inspect.signature(fn)
        cfg_param = sig.parameters["config"]
        assert cfg_param.kind is inspect.Parameter.KEYWORD_ONLY
        assert cfg_param.default is inspect.Parameter.empty

    assert inspect.signature(validate_pano_fdi_detections).parameters["pano_source"].default is inspect.Parameter.empty

    # Zero hardcoded public numeric constants in ivn.pano
    numeric_consts = [
        name
        for name, val in vars(pano_mod).items()
        if not name.startswith("_") and isinstance(val, (int, float))
    ]
    assert numeric_consts == []

    # Verify Python 3.9 AST compatibility on all 3 WP A2-06 files
    for p in (
        Path(pano_mod.__file__),  # type: ignore[arg-type]
        Path(PA.__file__),  # type: ignore[arg-type]
        Path(__file__),
    ):
        source = p.read_text(encoding="utf-8")
        if sys.version_info >= (3, 9):
            ast.parse(source, filename=str(p), feature_version=(3, 9))


# ===========================================================================
# Part 2: Contract Behavioral Tests (XFAIL STRICT until WP A2-06b)
# ===========================================================================


@_XFAIL_A2_06B
@pytest.mark.parametrize(
    "curve_kind",
    [
        "horseshoe_uniform_13",
        "horseshoe_nonuniform_9",
        "catenary_nonuniform_13",
        "circular_arc_13",
        "spee_3d_15",
    ],
)
def test_contract_fit_arch_curve_analytic_arc_length_and_frames(curve_kind: str) -> None:
    """Contract 1: Analytic arc-length recovery (<0.25 mm) and Right->Left / buccal frames."""
    if curve_kind == "horseshoe_uniform_13":
        ph = PA.build_arch_phantom(scenario="missing_r46", n_control_points=13, non_uniform_control_points=False)
        pts, gt_len, gt_mid = ph["control_points_lps"], ph["gt_arch_length_mm"], ph["gt_midline_s_mm"]
    elif curve_kind == "horseshoe_nonuniform_9":
        ph = PA.build_arch_phantom(scenario="missing_r46", n_control_points=9, non_uniform_control_points=True)
        pts, gt_len, gt_mid = ph["control_points_lps"], ph["gt_arch_length_mm"], ph["gt_midline_s_mm"]
    elif curve_kind == "catenary_nonuniform_13":
        c = PA.analytic_catenary_arch(n_points=13, non_uniform=True)
        pts, gt_len, gt_mid = c["control_points_lps"], c["gt_arch_length_mm"], c["gt_midline_s_mm"]
    elif curve_kind == "circular_arc_13":
        c = PA.analytic_circular_arc_arch(n_points=13)
        pts, gt_len, gt_mid = c["control_points_lps"], c["gt_arch_length_mm"], c["gt_midline_s_mm"]
    else:
        c = PA.analytic_3d_spee_arch(n_points=15)
        pts, gt_len, gt_mid = c["control_points_lps"], c["gt_arch_length_mm"], c["gt_midline_s_mm"]

    arch = fit_arch_curve(pts, config=SYNTH_PANO_CONFIG)

    assert isinstance(arch, ArchCurve)
    assert arch.frame == "CBCT_LPS"
    assert arch.review_status == "draft_ai"
    assert arch.review_status != "approved"
    assert arch.arc_length_mm == pytest.approx(gt_len, abs=THAM_SO_MO_ARCH_LENGTH_TOL_MM)
    assert arch.midline_s_mm == pytest.approx(gt_mid, abs=0.35)

    assert arch.sample_s_mm.shape == (SYNTH_PANO_CONFIG.curve_samples,)
    assert arch.sample_s_mm[0] == pytest.approx(0.0, abs=1e-9)
    assert arch.sample_s_mm[-1] == pytest.approx(arch.arc_length_mm, abs=1e-6)
    assert np.all(np.diff(arch.sample_s_mm) > 0.0)

    # Chirality: Patient Right (-X) at s=0 -> Patient Left (+X) at s=L
    assert arch.sample_points_lps[0, 0] < -15.0
    assert arch.sample_points_lps[-1, 0] > 15.0

    # Unit tangents & outward buccal normals (t_xy x +Z)
    t_norms = np.linalg.norm(arch.sample_tangents_lps, axis=1)
    n_norms = np.linalg.norm(arch.sample_buccal_normals_lps, axis=1)
    assert np.allclose(t_norms, 1.0, atol=1e-5)
    assert np.allclose(n_norms, 1.0, atol=1e-5)
    mid_idx = int(np.argmin(np.abs(arch.sample_s_mm - arch.midline_s_mm)))
    assert arch.sample_tangents_lps[mid_idx, 0] > 0.90
    assert arch.sample_buccal_normals_lps[mid_idx, 1] < -0.90  # Anterior (-Y) labial
    assert arch.sample_buccal_normals_lps[0, 0] < -0.70        # Patient Right (-X) buccal
    assert arch.sample_buccal_normals_lps[-1, 0] > 0.70        # Patient Left (+X) buccal


@_XFAIL_A2_06B
def test_contract_fit_arch_curve_reversed_input_canonicalizes_lr(phantom_missing_r46) -> None:
    """Contract 2: Passing Left->Right reversed control points canonicalizes to identical Right->Left curve."""
    pts = phantom_missing_r46["control_points_lps"]
    arch_fwd = fit_arch_curve(pts, config=SYNTH_PANO_CONFIG, volume=phantom_missing_r46["volume"])
    arch_rev = fit_arch_curve(pts[::-1].copy(), config=SYNTH_PANO_CONFIG, volume=phantom_missing_r46["volume"])

    assert arch_rev.arc_length_mm == pytest.approx(arch_fwd.arc_length_mm, abs=1e-5)
    assert arch_rev.midline_s_mm == pytest.approx(arch_fwd.midline_s_mm, abs=1e-4)
    assert arch_rev.sample_points_lps[0, 0] < 0.0 and arch_rev.sample_points_lps[-1, 0] > 0.0
    assert np.allclose(arch_rev.sample_points_lps, arch_fwd.sample_points_lps, atol=1e-3)


@_XFAIL_A2_06B
def test_contract_render_panoramic_fiducial_projection_and_lr_chirality() -> None:
    """Contract 3: Off-center buccal/lingual fiducials project to exact (row, col) and preserve L/R & S/I chirality."""
    fids = [
        (22.0, 2.5, -14.0),   # Patient Right inferior, buccal +2.5 mm
        (55.0, -2.0, 12.0),   # Patient Right anterior superior, lingual -2.0 mm
        (88.0, 2.5, -10.0),   # Patient Left anterior inferior, buccal +2.5 mm
        (118.0, -2.5, 14.0),  # Patient Left superior, lingual -2.5 mm
    ]
    ph = PA.build_arch_phantom(scenario="missing_r46", fiducials=fids, noise_sd=10.0, seed=7)
    arch = fit_arch_curve(ph["control_points_lps"], config=SYNTH_PANO_CONFIG, volume=ph["volume"])

    pano_mip = render_panoramic(ph["volume"], arch, config=SYNTH_PANO_CONFIG)
    cfg_mean = dataclasses.replace(SYNTH_PANO_CONFIG, projection_mode="mean")
    pano_mean = render_panoramic(ph["volume"], arch, config=cfg_mean)
    cfg_thin = dataclasses.replace(SYNTH_PANO_CONFIG, slab_thickness_mm=1.0, slab_step_mm=0.50)
    pano_thin = render_panoramic(ph["volume"], arch, config=cfg_thin)

    assert isinstance(pano_mip, PanoramicResult)
    assert pano_mip.frame == "CBCT_LPS"
    assert pano_mip.review_status == "draft_ai"
    assert pano_mip.review_status != "approved"
    assert pano_mip.pano_source == "cbct_reconstruction"
    assert pano_mip.domain_shift_warning == "cbct_reconstruction"
    assert pano_mip.projection_mode == "mip"
    assert pano_mean.projection_mode == "mean"
    assert pano_thin.slab_thickness_mm == pytest.approx(1.0)

    h, w = pano_mip.image.shape
    assert pano_mip.s_mm_coords.shape == (w,)
    assert pano_mip.z_mm_coords.shape == (h,)
    assert np.all(np.diff(pano_mip.s_mm_coords) > 0.0)
    assert np.all(np.diff(pano_mip.z_mm_coords) < 0.0)  # row=0 Superior -> row=H-1 Inferior

    # Exact fiducial projection + MIP vs Mean + wide vs thin slab separation
    detected_cols: list[float] = []
    detected_rows: list[float] = []
    for s_fid, _, z_fid in fids:
        c_exp = s_fid / SYNTH_PANO_CONFIG.pixel_spacing_s_mm
        r_exp = (SYNTH_PANO_CONFIG.z_max_mm - z_fid) / SYNTH_PANO_CONFIG.pixel_spacing_z_mm
        r0, c0 = int(round(r_exp)), int(round(c_exp))
        r_lo, r_hi = max(0, r0 - 5), min(h, r0 + 6)
        c_lo, c_hi = max(0, c0 - 5), min(w, c0 + 6)
        win = pano_mip.image[r_lo:r_hi, c_lo:c_hi]
        assert float(win.max()) > 2700.0
        assert float(win.max()) > float(pano_mean.image[r_lo:r_hi, c_lo:c_hi].max()) + 800.0
        # Thin 1.0 mm slab excludes off-center fiducials (+/-2.0..2.5 mm), catching hardcoded slab=16 mm
        assert float(pano_thin.image[r_lo:r_hi, c_lo:c_hi].max()) < 2650.0
        rr, cc = np.nonzero(win >= 2800.0)
        r_cent = r_lo + float(rr.mean())
        c_cent = c_lo + float(cc.mean())
        assert math.hypot(r_cent - r_exp, c_cent - c_exp) <= THAM_SO_MO_FIDUCIAL_PX_TOL
        detected_cols.append(c_cent)
        detected_rows.append(r_cent)

    # Chirality order checks on the rendered image
    assert detected_cols[0] < detected_cols[1] < detected_cols[2] < detected_cols[3]
    assert detected_rows[1] < detected_rows[0]  # Superior (+12) higher (smaller row) than Inferior (-14)
    assert detected_rows[3] < detected_rows[2]

    # Asymmetric clinical missing R46 check on panoramic image: R36 crown >> R46 edentulous bone
    s_46_est = ph["gt_midline_s_mm"] - 42.0
    s_36_est = ph["gt_teeth"][36]["s_mm"]
    col_46 = int(round(s_46_est / SYNTH_PANO_CONFIG.pixel_spacing_s_mm))
    col_36 = int(round(s_36_est / SYNTH_PANO_CONFIG.pixel_spacing_s_mm))
    row_lower_crown_lo = int(round((SYNTH_PANO_CONFIG.z_max_mm - (-2.5)) / SYNTH_PANO_CONFIG.pixel_spacing_z_mm))
    row_lower_crown_hi = int(round((SYNTH_PANO_CONFIG.z_max_mm - (-10.0)) / SYNTH_PANO_CONFIG.pixel_spacing_z_mm))
    r46_crown_peak = float(pano_mip.image[row_lower_crown_lo:row_lower_crown_hi + 1, col_46 - 2:col_46 + 3].max())
    r36_crown_peak = float(pano_mip.image[row_lower_crown_lo:row_lower_crown_hi + 1, col_36 - 2:col_36 + 3].max())
    assert r36_crown_peak > 2100.0 and r46_crown_peak < 1500.0


@_XFAIL_A2_06B
def test_contract_render_panoramic_flipped_and_oblique_affine_invariance(
    phantom_missing_r46,
    phantom_r46_flipped,
    phantom_r46_rot90,
    phantom_r46_oblique,
) -> None:
    """Contract 4: Voxel flips, 90-deg, and 25-deg oblique affines yield identical LPS panoramic views."""
    arch_std = fit_arch_curve(phantom_missing_r46["control_points_lps"], config=SYNTH_PANO_CONFIG)
    pano_std = render_panoramic(phantom_missing_r46["volume"], arch_std, config=SYNTH_PANO_CONFIG)

    for ph_var in (phantom_r46_flipped, phantom_r46_rot90, phantom_r46_oblique):
        arch_v = fit_arch_curve(ph_var["control_points_lps"], config=SYNTH_PANO_CONFIG, volume=ph_var["volume"])
        pano_v = render_panoramic(ph_var["volume"], arch_v, config=SYNTH_PANO_CONFIG)
        assert pano_v.image.shape == pano_std.image.shape
        assert np.allclose(pano_v.s_mm_coords, pano_std.s_mm_coords, atol=1e-6)
        assert np.allclose(pano_v.z_mm_coords, pano_std.z_mm_coords, atol=1e-6)
        corr = float(np.corrcoef(pano_std.image.ravel(), pano_v.image.ravel())[0, 1])
        assert corr >= 0.94, f"Affine-transformed panoramic correlation too low: {corr:.4f}"


@_XFAIL_A2_06B
@pytest.mark.parametrize(
    ("scenario", "z_shift_mm"),
    [
        ("full", 0.0),
        ("full", -15.0),
        ("upper_only_full", 0.0),
        ("lower_only_full", 0.0),
    ],
)
def test_contract_fdi_numbering_full_dual_and_single_arches(scenario: str, z_shift_mm: float) -> None:
    """Contract 5: Full dual/single arches and Z-shifted volumes yield 100% exact FDI numbering & LPS order."""
    ph = PA.build_arch_phantom(scenario=scenario, z_shift_mm=z_shift_mm, seed=4)
    cfg = dataclasses.replace(
        SYNTH_PANO_CONFIG,
        z_min_mm=THAM_SO_MO_Z_MIN_MM + z_shift_mm,
        z_max_mm=THAM_SO_MO_Z_MAX_MM + z_shift_mm,
    )
    arch = fit_arch_curve(ph["control_points_lps"], config=cfg, arch_jaw=ph["arch_jaw"], volume=ph["volume"])
    pano = render_panoramic(ph["volume"], arch, config=cfg)
    res = assign_fdi_numbers(
        ph["teeth_mask"],
        ph["volume"],
        arch,
        config=cfg,
        panoramic=pano,
        pano_source="cbct_reconstruction",
    )

    assert isinstance(res, FdiNumberingResult)
    assert res.frame == "CBCT_LPS"
    assert res.review_status == "draft_ai"
    assert res.review_status != "approved"
    assert res.pano_source == "cbct_reconstruction"
    assert res.domain_shift_warning == "cbct_reconstruction"
    assert res.status == "ok"
    assert res.partial_fov_suspected is False
    assert res.anatomy_order_violation is False
    assert res.duplicate_fdi == ()
    assert res.missing_site_candidates == ()
    assert res.target_site_fdi is None
    assert res.present_fdi == ph["gt_present_fdi"]
    assert set(res.present_fdi).issubset(_VALID_PERMANENT_FDI)

    by_fdi = {d.fdi: d for d in res.detections}
    for fdi, gt_spec in ph["gt_teeth"].items():
        det = by_fdi[fdi]
        assert det.quadrant == fdi // 10
        assert det.centroid_lps is not None
        err_mm = float(np.linalg.norm(np.array(det.centroid_lps) - np.array(gt_spec["centroid_lps"])))
        assert err_mm <= THAM_SO_MO_CENTROID_TOL_MM
        assert det.pano_col_px is not None and det.pano_row_px is not None
        assert det.pano_col_px == pytest.approx(det.s_mm / cfg.pixel_spacing_s_mm, abs=1.0)

    # Strict Right -> Left monotonic ordering in each active jaw
    if ph["arch_jaw"] in ("upper", "combined"):
        s_u = [by_fdi[f].s_mm for f in PA.UPPER_FDI_LR]
        c_u = [by_fdi[f].pano_col_px for f in PA.UPPER_FDI_LR]
        assert np.all(np.diff(s_u) > 0.0)
        assert np.all(np.diff(c_u) > 0.0)  # type: ignore[arg-type]
    if ph["arch_jaw"] in ("lower", "combined"):
        s_l = [by_fdi[f].s_mm for f in PA.LOWER_FDI_LR]
        c_l = [by_fdi[f].pano_col_px for f in PA.LOWER_FDI_LR]
        assert np.all(np.diff(s_l) > 0.0)
        assert np.all(np.diff(c_l) > 0.0)  # type: ignore[arg-type]
    if ph["arch_jaw"] == "combined":
        assert max(float(by_fdi[f].pano_row_px) for f in PA.UPPER_FDI_LR if by_fdi[f].pano_row_px is not None) < min(
            float(by_fdi[f].pano_row_px) for f in PA.LOWER_FDI_LR if by_fdi[f].pano_row_px is not None
        )


@_XFAIL_A2_06B
@pytest.mark.parametrize(
    ("scenario", "expected_target", "expected_mesial", "expected_distal"),
    [
        ("missing_r46", 46, 45, 47),
        ("missing_r16", 16, 15, 17),
        ("missing_r46_no_wisdom", 46, 45, 47),
        ("missing_r16_no_wisdom", 16, 15, 17),
        ("upper_only_missing_r16", 16, 15, 17),
        ("lower_only_missing_r46", 46, 45, 47),
    ],
)
def test_contract_fdi_missing_r46_and_r16_no_neighbor_shift(
    phantom_full,
    scenario: str,
    expected_target: int,
    expected_mesial: int,
    expected_distal: int,
) -> None:
    """Contract 6: Missing R46/R16 never shifts 47/48 or 17/18; wisdom teeth excluded from implant sites."""
    ph = PA.build_arch_phantom(scenario=scenario, seed=8)
    arch = fit_arch_curve(ph["control_points_lps"], config=SYNTH_PANO_CONFIG, arch_jaw=ph["arch_jaw"], volume=ph["volume"])

    # Exercise both LabelMap and explicit (ndarray, teeth_affine) calling forms
    res = assign_fdi_numbers(
        ph["teeth_mask"].data,
        ph["volume"],
        arch,
        config=SYNTH_PANO_CONFIG,
        teeth_affine=ph["affine"],
        pano_source="cbct_reconstruction",
    )

    assert res.status == "ok"
    assert res.target_site_fdi == expected_target
    assert res.present_fdi == ph["gt_present_fdi"]
    assert expected_target not in res.present_fdi
    assert expected_mesial in res.present_fdi
    assert expected_distal in res.present_fdi

    # Absent third molars must appear in third_molar_absent_info and NEVER in missing_site_candidates
    assert res.third_molar_absent_info == ph["gt_absent_third_molars"]
    cand_fdis = {c.fdi for c in res.missing_site_candidates}
    assert cand_fdis == {expected_target}
    assert cand_fdis.issubset(_VALID_IMPLANT_SITE_FDI)
    assert cand_fdis.isdisjoint(PA.THIRD_MOLAR_FDI)

    cand = res.missing_site_candidates[0]
    assert isinstance(cand, MissingSiteCandidate)
    assert cand.quadrant == expected_target // 10
    assert cand.adjacent_mesial_fdi == expected_mesial
    assert cand.adjacent_distal_fdi == expected_distal
    assert cand.expected_center_lps is not None

    # Compare interpolated missing center against true missing tooth position from full arch
    full_gt = phantom_full["gt_teeth"]
    gt_missing_xy = np.array(full_gt[expected_target]["centroid_lps"][:2])
    est_missing_xy = np.array(cand.expected_center_lps[:2])
    assert float(np.linalg.norm(est_missing_xy - gt_missing_xy)) <= 2.5


@_XFAIL_A2_06B
def test_contract_fdi_flipped_and_oblique_affine_invariance(
    phantom_missing_r46,
    phantom_r46_flipped,
    phantom_r46_rot90,
    phantom_r46_oblique,
    phantom_r16_oblique,
) -> None:
    """Contract 7: Flipped/rotated CBCT volumes preserve exact L/R FDI chirality (46 vs 36, 16 vs 26)."""
    for ph, expected_target in (
        (phantom_missing_r46, 46),
        (phantom_r46_flipped, 46),
        (phantom_r46_rot90, 46),
        (phantom_r46_oblique, 46),
        (phantom_r16_oblique, 16),
    ):
        arch = fit_arch_curve(ph["control_points_lps"], config=SYNTH_PANO_CONFIG, volume=ph["volume"])
        res = assign_fdi_numbers(
            ph["teeth_mask"],
            ph["volume"],
            arch,
            config=SYNTH_PANO_CONFIG,
        )
        assert res.status == "ok"
        assert res.target_site_fdi == expected_target
        assert res.present_fdi == ph["gt_present_fdi"]
        assert expected_target not in res.present_fdi
        # Contralateral molar must remain present
        contra = 36 if expected_target == 46 else 26
        assert contra in res.present_fdi
        # Verify LPS centroids and Right->Left ordering match analytic GT on every rotated/flipped grid
        by_fdi = {d.fdi: d for d in res.detections}
        for fdi, gt_spec in ph["gt_teeth"].items():
            det = by_fdi[fdi]
            assert det.centroid_lps is not None
            err_mm = float(np.linalg.norm(np.array(det.centroid_lps) - np.array(gt_spec["centroid_lps"])))
            assert err_mm <= THAM_SO_MO_CENTROID_TOL_MM
        s_u = [by_fdi[f].s_mm for f in PA.UPPER_FDI_LR if f in by_fdi]
        s_l = [by_fdi[f].s_mm for f in PA.LOWER_FDI_LR if f in by_fdi]
        assert np.all(np.diff(s_u) > 0.0) and np.all(np.diff(s_l) > 0.0)


@_XFAIL_A2_06B
def test_contract_validate_pano_fdi_detections_2d_postprocessing(phantom_missing_r46) -> None:
    """Contract 8: Deterministic 2D OPG post-processing (order violations, duplicates, partial FOV, pano_source)."""
    teeth = phantom_missing_r46["gt_teeth"]
    clean_dets = [
        FdiToothDetection(
            fdi=fdi,
            quadrant=fdi // 10,
            centroid_lps=None,
            s_mm=spec["s_mm"],
            confidence=0.95,
        )
        for fdi, spec in sorted(teeth.items(), key=lambda kv: kv[1]["s_mm"])
    ]

    # 1. Native radiograph: domain_shift_warning must be None; missing R46 recovered
    res_rad = validate_pano_fdi_detections(
        clean_dets,
        config=SYNTH_PANO_CONFIG,
        pano_source="radiograph",
    )
    assert res_rad.domain_shift_warning is None
    assert res_rad.pano_source == "radiograph"
    assert res_rad.status == "ok"
    assert res_rad.target_site_fdi == 46
    assert res_rad.anatomy_order_violation is False
    assert res_rad.duplicate_fdi == ()

    # 2. CBCT reconstruction: domain_shift_warning must be "cbct_reconstruction"
    res_cbct = validate_pano_fdi_detections(
        clean_dets,
        config=SYNTH_PANO_CONFIG,
        pano_source="cbct_reconstruction",
    )
    assert res_cbct.domain_shift_warning == "cbct_reconstruction"

    # 3. Order violation: (a) intra-quadrant swap 45<->47 AND (b) cross-midline swap 41<->31
    swapped = list(clean_dets)
    idx45 = next(i for i, d in enumerate(swapped) if d.fdi == 45)
    idx47 = next(i for i, d in enumerate(swapped) if d.fdi == 47)
    swapped[idx45] = dataclasses.replace(swapped[idx45], s_mm=teeth[47]["s_mm"])
    swapped[idx47] = dataclasses.replace(swapped[idx47], s_mm=teeth[45]["s_mm"])
    res_order = validate_pano_fdi_detections(swapped, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert res_order.anatomy_order_violation is True
    assert res_order.status == "needs_manual_selection"
    assert res_order.target_site_fdi is None

    cross_mid = list(clean_dets)
    idx41 = next(i for i, d in enumerate(cross_mid) if d.fdi == 41)
    idx31 = next(i for i, d in enumerate(cross_mid) if d.fdi == 31)
    cross_mid[idx41] = dataclasses.replace(cross_mid[idx41], s_mm=teeth[31]["s_mm"])
    cross_mid[idx31] = dataclasses.replace(cross_mid[idx31], s_mm=teeth[41]["s_mm"])
    res_cross = validate_pano_fdi_detections(cross_mid, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert res_cross.anatomy_order_violation is True
    assert res_cross.status == "needs_manual_selection"
    assert res_cross.target_site_fdi is None

    # 4. Duplicate FDI: duplicate present 45 on 47 slot (count(45)==2) -> duplicate_fdi=(45,), fail closed
    dup_dets = [
        dataclasses.replace(d, fdi=45) if d.fdi == 47 else d
        for d in clean_dets
    ]
    res_dup = validate_pano_fdi_detections(dup_dets, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert 45 in res_dup.duplicate_fdi
    assert res_dup.status == "needs_manual_selection"
    assert res_dup.target_site_fdi is None

    # 5. Unilateral / partial FOV (only Q4 present) -> partial_fov_suspected=True, fail closed
    q4_only = [d for d in clean_dets if d.quadrant == 4]
    res_pfov = validate_pano_fdi_detections(q4_only, config=SYNTH_PANO_CONFIG, pano_source="cbct_reconstruction")
    assert res_pfov.partial_fov_suspected is True
    assert res_pfov.status == "needs_manual_selection"
    assert res_pfov.target_site_fdi is None

    # 6. Low confidence flag honors caller-supplied config.min_confidence_threshold (both above & below)
    cfg_strict_conf = dataclasses.replace(SYNTH_PANO_CONFIG, min_confidence_threshold=0.80)
    low_conf = [
        dataclasses.replace(d, confidence=0.72) if d.fdi == 45 else d
        for d in clean_dets
    ]
    res_ok_conf = validate_pano_fdi_detections(low_conf, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    det45_ok = next(d for d in res_ok_conf.detections if d.fdi == 45)
    assert "low_confidence" not in det45_ok.flags

    res_lc = validate_pano_fdi_detections(low_conf, config=cfg_strict_conf, pano_source="radiograph")
    det45_lc = next(d for d in res_lc.detections if d.fdi == 45)
    assert "low_confidence" in det45_lc.flags

    # 7. Multiple missing implant sites (46 and 36 both missing) -> needs_manual_selection, target=None
    multi_miss = [d for d in clean_dets if d.fdi != 36]
    res_multi = validate_pano_fdi_detections(multi_miss, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert {c.fdi for c in res_multi.missing_site_candidates} == {36, 46}
    assert res_multi.status == "needs_manual_selection"
    assert res_multi.target_site_fdi is None

    # 8. Third-molar exclusion & geometric missing_gap_ratio_threshold enforcement (anti-naive-set-diff)
    no_wis = [d for d in clean_dets if d.fdi not in PA.THIRD_MOLAR_FDI]
    res_nowis = validate_pano_fdi_detections(no_wis, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert res_nowis.third_molar_absent_info == (18, 28, 38, 48)
    assert {c.fdi for c in res_nowis.missing_site_candidates} == {46}
    assert res_nowis.target_site_fdi == 46
    assert res_nowis.status == "ok"

    # High gap threshold (3.0 > ~2.29 gap ratio of 45<->47) suppresses unconfirmed missing_site_candidates
    cfg_high_gap = dataclasses.replace(SYNTH_PANO_CONFIG, missing_gap_ratio_threshold=3.0)
    res_high_gap = validate_pano_fdi_detections(clean_dets, config=cfg_high_gap, pano_source="radiograph")
    assert 46 not in {c.fdi for c in res_high_gap.missing_site_candidates}
    assert res_high_gap.target_site_fdi is None

    # Orthodontically closed 46 gap (47/48 shifted mesially toward 45 so gap < 1.55 * pitch)
    closed_dets = [
        dataclasses.replace(d, s_mm=d.s_mm + 9.0) if d.fdi in (47, 48) else d
        for d in clean_dets
    ]
    res_closed = validate_pano_fdi_detections(closed_dets, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert 46 not in {c.fdi for c in res_closed.missing_site_candidates}
    assert res_closed.target_site_fdi is None


@_XFAIL_A2_06B
def test_contract_fdi_filters_noise_specks_and_off_arch_outliers(
    phantom_full,
    phantom_missing_r46,
) -> None:
    """Contract 8b: Honor config.min_tooth_voxels and config.max_arch_offset_mm on 3D masks."""
    ph = phantom_missing_r46
    vol = ph["volume"]
    arch = fit_arch_curve(ph["control_points_lps"], config=SYNTH_PANO_CONFIG, volume=vol)

    # 1. Tiny 8-voxel speck inside the empty R46 gap (< min_tooth_voxels=25)
    c46 = np.array(phantom_full["gt_teeth"][46]["centroid_lps"])
    ijk46 = np.round(vol.lps_to_index([c46])[0]).astype(int)
    speck_data = ph["teeth_mask"].data.copy()
    speck_data[ijk46[2]:ijk46[2] + 2, ijk46[1]:ijk46[1] + 2, ijk46[0]:ijk46[0] + 2] = True
    speck_lm = LabelMap.from_volume(speck_data, vol)

    res_speck_filtered = assign_fdi_numbers(speck_lm, vol, arch, config=SYNTH_PANO_CONFIG)
    assert res_speck_filtered.status == "ok"
    assert res_speck_filtered.target_site_fdi == 46
    assert res_speck_filtered.present_fdi == ph["gt_present_fdi"]

    # Lowering min_tooth_voxels=4 (< 8) admits the speck as a 32nd component inside the R46 gap
    cfg_tiny_vox = dataclasses.replace(SYNTH_PANO_CONFIG, min_tooth_voxels=4)
    res_speck_kept = assign_fdi_numbers(speck_lm, vol, arch, config=cfg_tiny_vox)
    assert len(res_speck_kept.detections) == 32

    # 2. Large 150-voxel blob 12.0 mm lingual to empty R46 site (> max_arch_offset_mm=8.0)
    spec46 = phantom_full["gt_teeth"][46]
    p_blob = np.array(spec46["centroid_lps"]) - 12.0 * np.array(spec46["buccal_normal"])
    ijk_blob = np.round(vol.lps_to_index([p_blob])[0]).astype(int)
    blob_data = ph["teeth_mask"].data.copy()
    blob_data[
        ijk_blob[2] - 2:ijk_blob[2] + 3,
        ijk_blob[1] - 2:ijk_blob[1] + 3,
        ijk_blob[0] - 3:ijk_blob[0] + 3,
    ] = True
    blob_lm = LabelMap.from_volume(blob_data, vol)

    res_blob_filtered = assign_fdi_numbers(blob_lm, vol, arch, config=SYNTH_PANO_CONFIG)
    assert res_blob_filtered.status == "ok"
    assert res_blob_filtered.target_site_fdi == 46
    assert res_blob_filtered.present_fdi == ph["gt_present_fdi"]

    # Raising max_arch_offset_mm=20.0 (> 12.0 mm) admits the off-arch lingual blob
    cfg_wide_off = dataclasses.replace(SYNTH_PANO_CONFIG, max_arch_offset_mm=20.0)
    res_blob_kept = assign_fdi_numbers(blob_lm, vol, arch, config=cfg_wide_off)
    assert len(res_blob_kept.detections) == 32


@_XFAIL_A2_06B
def test_contract_fail_closed_invalid_configs_and_inputs(phantom_missing_r46) -> None:
    """Contract 9: Fail closed with PanoError on invalid configs, bare ndarray, bad affines, and bad control points."""
    vol = phantom_missing_r46["volume"]
    ctrl = phantom_missing_r46["control_points_lps"]
    valid_arch = fit_arch_curve(ctrl, config=SYNTH_PANO_CONFIG, volume=vol)

    # 1. Invalid PanoConfig fields (bool, NaN, Inf, <=0, invalid projection_mode, inverted bounds)
    bad_configs = [
        dataclasses.replace(SYNTH_PANO_CONFIG, min_control_points=True),  # type: ignore[arg-type]
        dataclasses.replace(SYNTH_PANO_CONFIG, min_control_points=2),
        dataclasses.replace(SYNTH_PANO_CONFIG, curve_samples=8),
        dataclasses.replace(SYNTH_PANO_CONFIG, pixel_spacing_s_mm=0.0),
        dataclasses.replace(SYNTH_PANO_CONFIG, pixel_spacing_z_mm=float("nan")),
        dataclasses.replace(SYNTH_PANO_CONFIG, slab_thickness_mm=-4.0),
        dataclasses.replace(SYNTH_PANO_CONFIG, slab_step_mm=20.0),
        dataclasses.replace(SYNTH_PANO_CONFIG, z_min_mm=10.0, z_max_mm=-10.0),
        dataclasses.replace(SYNTH_PANO_CONFIG, projection_mode="sum"),
        dataclasses.replace(SYNTH_PANO_CONFIG, min_tooth_voxels=0),
        dataclasses.replace(SYNTH_PANO_CONFIG, min_confidence_threshold=1.5),
        dataclasses.replace(SYNTH_PANO_CONFIG, missing_gap_ratio_threshold=1.0),
        dataclasses.replace(SYNTH_PANO_CONFIG, midline_tolerance_mm=0.0),
        dataclasses.replace(SYNTH_PANO_CONFIG, midline_tolerance_mm=-1.0),
        dataclasses.replace(SYNTH_PANO_CONFIG, max_arch_offset_mm=float("inf")),
    ]
    for bad_cfg in bad_configs:
        with pytest.raises(PanoError):
            fit_arch_curve(ctrl, config=bad_cfg)

    # 2. Invalid control points (below min_control_points, duplicate, collinear, non-monotone, self-intersecting, out-of-FOV)
    with pytest.raises(PanoError):
        fit_arch_curve(ctrl[:4], config=SYNTH_PANO_CONFIG)
    for bad_kind in (
        "too_few_control_points",
        "duplicate_control_points",
        "collinear_control_points",
        "non_monotone_control_points",
        "self_intersecting_control_points",
    ):
        adv = PA.build_adversarial_arch_variant(bad_kind)
        with pytest.raises(PanoError):
            fit_arch_curve(adv["control_points_lps"], config=SYNTH_PANO_CONFIG)

    oof = PA.build_adversarial_arch_variant("out_of_fov_control_points")
    with pytest.raises(PanoError):
        fit_arch_curve(oof["control_points_lps"], config=SYNTH_PANO_CONFIG, volume=vol)
    oof_arch = fit_arch_curve(oof["control_points_lps"], config=SYNTH_PANO_CONFIG)
    with pytest.raises(PanoError):
        render_panoramic(vol, oof_arch, config=SYNTH_PANO_CONFIG)
    cfg_z_oof = dataclasses.replace(SYNTH_PANO_CONFIG, z_min_mm=-100.0, z_max_mm=100.0)
    with pytest.raises(PanoError):
        render_panoramic(vol, valid_arch, config=cfg_z_oof)

    # 3. Left-handed volume (det < 0) fails closed
    lh = PA.build_adversarial_arch_variant("left_handed_volume")
    with pytest.raises(PanoError):
        render_panoramic(lh["volume"], valid_arch, config=SYNTH_PANO_CONFIG)
    with pytest.raises(PanoError):
        assign_fdi_numbers(lh["teeth_mask"], lh["volume"], valid_arch, config=SYNTH_PANO_CONFIG)

    # 4. Empty teeth mask, bare ndarray without affine, mismatched shape, shifted/flipped affines (both LabelMap & teeth_affine=)
    for bad_mask_kind in (
        "empty_teeth_mask",
        "bare_ndarray_mask",
        "mismatched_shape_mask",
        "shifted_affine_mask",
        "flipped_affine_mask",
    ):
        adv_m = PA.build_adversarial_arch_variant(bad_mask_kind)
        with pytest.raises(PanoError):
            assign_fdi_numbers(adv_m["teeth_mask"], vol, valid_arch, config=SYNTH_PANO_CONFIG)
    for bad_kw_kind in ("shifted_affine_mask", "flipped_affine_mask"):
        adv_kw = PA.build_adversarial_arch_variant(bad_kw_kind)
        with pytest.raises(PanoError):
            assign_fdi_numbers(
                adv_kw["teeth_mask"].data,
                vol,
                valid_arch,
                config=SYNTH_PANO_CONFIG,
                teeth_affine=adv_kw["teeth_mask"].affine,
            )

    # 5. Invalid pano_source and malformed 2D FDI detections fail closed
    for bad_src in (None, "", "ultrasound", 123):
        with pytest.raises(PanoError):
            assign_fdi_numbers(
                phantom_missing_r46["teeth_mask"],
                vol,
                valid_arch,
                config=SYNTH_PANO_CONFIG,
                pano_source=bad_src,  # type: ignore[arg-type]
            )
        with pytest.raises(PanoError):
            validate_pano_fdi_detections(
                [FdiToothDetection(fdi=45, quadrant=4, centroid_lps=None, s_mm=30.0, confidence=0.9)],
                config=SYNTH_PANO_CONFIG,
                pano_source=bad_src,  # type: ignore[arg-type]
            )

    with pytest.raises(PanoError):
        validate_pano_fdi_detections([], config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    for bad_det in (
        FdiToothDetection(fdi=0, quadrant=0, centroid_lps=None, s_mm=30.0, confidence=0.9),
        FdiToothDetection(fdi=49, quadrant=4, centroid_lps=None, s_mm=30.0, confidence=0.9),
        FdiToothDetection(fdi=46, quadrant=3, centroid_lps=None, s_mm=30.0, confidence=0.9),
        FdiToothDetection(fdi=46, quadrant=4, centroid_lps=None, s_mm=30.0, confidence=float("nan")),
    ):
        with pytest.raises(PanoError):
            validate_pano_fdi_detections([bad_det], config=SYNTH_PANO_CONFIG, pano_source="radiograph")

"""WP V2-86 tests: BSP-M2 multi-vendor CBCT DICOM orientation, gantry-tilt reject & F06 GV QC."""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_EXT = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(REPO_ROOT), str(SLICER_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames  # noqa: E402
from ivn.bone_quality import (  # noqa: E402
    GRAY_VALUE_LABEL,
    INTENSITY_UNIT_GV_UNCALIBRATED,
    INTENSITY_UNIT_HU_CALIBRATED_CT,
    BoneQualityError,
    CalibrationProvenance,
    classify_intensity_calibration,
    detect_cbct_vendor_family,
    guard_hu_calibration_claim,
)
from ivn.geom.dicom_io import (  # noqa: E402
    KNOWN_CBCT_VENDORS,
    DicomError,
    DicomGeometryQC,
    IngestError,
    extract_dicom_slice_headers,
    inspect_dicom_geometry_and_calibration,
    load_series,
    normalize_cbct_vendor,
)
from ivn.geom.dicom_write import write_dicom, write_multiframe_ct  # noqa: E402
from ivn.geom.grid import validate_voxel_affine  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402

from ImplantVNLib.logic.clinic_case_import import (  # noqa: E402
    ClinicImportError,
    dicom_geometry_qc_summary,
)
from ImplantVNLib.logic.real_sample import load_real_bundle  # noqa: E402


# ---------------------------------------------------------------------------
# Adversarial str subclasses & slice builders
# ---------------------------------------------------------------------------


class EvilStr(str):
    """str subclass hiding payload behind __str__."""

    def __new__(cls, base: str, rendered: str) -> "EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


class NestedEvilStr(str):
    """Nested str subclass returning another str subclass from __str__."""

    def __new__(cls, base: str, inner_base: str, inner_rendered: str) -> "NestedEvilStr":
        obj = super().__new__(cls, base)
        obj._inner = EvilStr(inner_base, inner_rendered)
        return obj

    def __str__(self) -> str:
        return self._inner


class RaisingEvilStr(str):
    """str subclass raising on __str__."""

    def __str__(self) -> str:
        raise RuntimeError("boom-evil-str")


class FlipFlopEvilStr(str):
    """Stateful str subclass alternating values across __str__ calls."""

    def __new__(cls, base: str, payload: str) -> "FlipFlopEvilStr":
        obj = super().__new__(cls, base)
        obj._payload = payload
        obj._calls = 0
        return obj

    def __str__(self) -> str:
        self._calls += 1
        return str.__str__(self) if self._calls == 1 else self._payload


def _make_dict_stack(
    n: int = 8,
    *,
    iop: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    origin: tuple[float, float, float] = (10.0, -20.0, 5.0),
    pixel_spacing: tuple[float, float] = (0.3, 0.25),
    dz: float = 0.4,
    reverse: bool = False,
    gantry_tilt: float | None = 0.0,
    rescale_slope: float | None = 1.0,
    rescale_intercept: float | None = -1000.0,
    rescale_type: str | None = "US",
    modality: str | None = "CT",
    manufacturer: str | None = "Planmeca",
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    r = np.asarray(iop[:3], dtype=np.float64)
    c = np.asarray(iop[3:], dtype=np.float64)
    n_vec = np.cross(r, c)
    n_vec = n_vec / np.linalg.norm(n_vec)
    org = np.asarray(origin, dtype=np.float64)
    slices: list[dict[str, Any]] = []
    for k in range(n):
        pos = org + k * dz * n_vec
        hdr: dict[str, Any] = {
            "ImagePositionPatient": [float(pos[0]), float(pos[1]), float(pos[2])],
            "ImageOrientationPatient": [float(v) for v in iop],
            "PixelSpacing": [float(pixel_spacing[0]), float(pixel_spacing[1])],
            "InstanceNumber": k + 1,
        }
        if gantry_tilt is not None:
            hdr["GantryDetectorTilt"] = gantry_tilt
        if rescale_slope is not None:
            hdr["RescaleSlope"] = rescale_slope
        if rescale_intercept is not None:
            hdr["RescaleIntercept"] = rescale_intercept
        if rescale_type is not None:
            hdr["RescaleType"] = rescale_type
        if modality is not None:
            hdr["Modality"] = modality
        if manufacturer is not None:
            hdr["Manufacturer"] = manufacturer
        if model_name is not None:
            hdr["ManufacturerModelName"] = model_name
        slices.append(hdr)
    return list(reversed(slices)) if reverse else slices


def _make_dataset_stack(
    n: int = 6,
    *,
    iop: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pixel_spacing: tuple[float, float] = (0.25, 0.2),
    dz: float = 0.35,
    reverse: bool = False,
    gantry_tilt: float | None = 0.0,
    rescale_slope: float = 1.0,
    rescale_intercept: float = -1000.0,
    rescale_type: str | None = "HU",
    modality: str = "CT",
    manufacturer: str | None = "Planmeca",
    model_name: str | None = None,
    include_phi: bool = False,
) -> list[Dataset]:
    r = np.asarray(iop[:3], dtype=np.float64)
    c = np.asarray(iop[3:], dtype=np.float64)
    n_vec = np.cross(r, c)
    n_vec = n_vec / np.linalg.norm(n_vec)
    org = np.asarray(origin, dtype=np.float64)
    study_uid = generate_uid()
    series_uid = generate_uid()
    out: list[Dataset] = []
    for k in range(n):
        ds = Dataset()
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = generate_uid()
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.Modality = modality
        ds.InstanceNumber = n - k if reverse else k + 1
        pos = org + k * dz * n_vec
        ds.ImagePositionPatient = [float(pos[0]), float(pos[1]), float(pos[2])]
        ds.ImageOrientationPatient = [float(v) for v in iop]
        ds.PixelSpacing = [float(pixel_spacing[0]), float(pixel_spacing[1])]
        if gantry_tilt is not None:
            ds.GantryDetectorTilt = gantry_tilt
        ds.RescaleSlope = rescale_slope
        ds.RescaleIntercept = rescale_intercept
        if rescale_type is not None:
            ds.RescaleType = rescale_type
        if manufacturer is not None:
            ds.Manufacturer = manufacturer
        if model_name is not None:
            ds.ManufacturerModelName = model_name
        if include_phi:
            ds.PatientName = "NGUYEN^VAN_SECRET_ALPHA"
            ds.PatientID = "BN-SECRET-0912345678"
        out.append(ds)
    return list(reversed(out)) if reverse else out


def _demo_bundle_root() -> Path:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for candidate in (
        REPO_ROOT / "outputs" / "demo_bundles",
        REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles",
    ):
        if (candidate / "real_lower" / "meta.json").is_file():
            return candidate
    return REPO_ROOT / "outputs" / "demo_bundles"


# ---------------------------------------------------------------------------
# 1. Multi-vendor CBCT slice stacks & vendor normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "manufacturer,model,expected_vendor,reverse,rtype",
    [
        ("Planmeca", "ProMax 3D Mid", "planmeca", True, "US"),
        ("Carestream Health", "CS 9300", "carestream", False, "HU"),
        ("QR s.r.l.", "NewTom VGi evo", "newtom", True, "HU"),
        ("J. Morita Mfg. Corp.", "3D Accuitomo 170", "morita", False, None),
        ("VATECH", "PaX-i3D Smart", "vatech", True, "HU"),
        ("Imaging Sciences International", "i-CAT FLX", "icat", True, "HU"),
    ],
)
def test_01_multivendor_cbct_stacks_all_right_handed_and_uncalibrated_gv(
    manufacturer: str,
    model: str,
    expected_vendor: str,
    reverse: bool,
    rtype: str | None,
):
    stack = _make_dataset_stack(
        10,
        pixel_spacing=(0.25, 0.2),
        dz=0.3,
        reverse=reverse,
        manufacturer=manufacturer,
        model_name=model,
        rescale_type=rtype,
        modality="CT",
        include_phi=True,
    )
    qc = inspect_dicom_geometry_and_calibration(stack, max_spacing_rel_tol=0.01)
    assert isinstance(qc, DicomGeometryQC)
    assert qc.vendor_family == expected_vendor
    assert expected_vendor in KNOWN_CBCT_VENDORS
    assert qc.spacing_mm == pytest.approx((0.2, 0.25, 0.3), abs=1e-12)
    assert qc.affine_det == pytest.approx(0.2 * 0.25 * 0.3, abs=1e-12)
    assert qc.affine_det > 0.0
    assert float(np.linalg.det(qc.affine[:3, :3])) > 0.0
    assert qc.rotation_det == pytest.approx(1.0, abs=1e-12)
    assert qc.was_reversed is reverse
    assert qc.was_reordered is reverse
    # Strict F06: dental CBCT vendor claiming CT + HU still defaults fail-closed to GV_uncalibrated
    assert qc.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert qc.allows_misch_hu_classification is False
    assert qc.requires_cbct_gv_disclaimer is True
    assert qc.review_status == "draft_ai"
    assert qc.requires_doctor_confirmation is True


def test_02_vendor_normalization_and_homoglyph_evasion_defense():
    assert normalize_cbct_vendor("Planmeca Oy") == "planmeca"
    assert normalize_cbct_vendor("Carestream Dental") == "carestream"
    assert normalize_cbct_vendor("NewTom / Cefla") == "newtom"
    assert normalize_cbct_vendor("J. Morita") == "morita"
    assert normalize_cbct_vendor("Vatech Co.") == "vatech"
    assert normalize_cbct_vendor("i-CAT Next Generation") == "icat"
    assert normalize_cbct_vendor("Siemens Healthineers") == "unknown"
    assert normalize_cbct_vendor(None) == "unknown"
    # Zero-width + Cyrillic homoglyph cannot disguise a CBCT vendor
    assert detect_cbct_vendor_family("Pl\u200banmeca") == "planmeca"
    assert detect_cbct_vendor_family("\u0420lanmeca") == "planmeca"
    assert detect_cbct_vendor_family("C\u200bBCT Scanner") == "cbct_other"
    # PHI in manufacturer string is mapped only to allowlist enum, never echoed
    fam = normalize_cbct_vendor("Planmeca / Patient Nguyen Van A 0912345678")
    assert fam == "planmeca"


def test_03_multiframe_enhanced_ct_matches_multifile_stack(tmp_path: Path):
    iop = (0.8, 0.6, 0.0, 0.0, 0.0, -1.0)
    r, c = np.asarray(iop[:3]), np.asarray(iop[3:])
    n_vec = np.cross(r, c)
    org = np.array([15.0, -30.0, 42.0])
    dz = 0.45
    ps = (0.31, 0.27)
    positions = [org + k * dz * n_vec for k in range(7)]
    frames_arr = np.zeros((7, 8, 9), dtype=np.int16)
    mf_path = tmp_path / "enh.dcm"
    write_multiframe_ct(
        mf_path,
        frames_arr[::-1],
        positions=positions[::-1],
        orientation=iop,
        pixel_spacing=ps,
        slice_thickness=dz,
        rescale_slope=1.5,
        rescale_intercept=-1000.0,
        rescale_type="US",
    )
    ds = pydicom.dcmread(mf_path)
    ds.Manufacturer = "Planmeca"
    qc_direct = inspect_dicom_geometry_and_calibration(ds, max_spacing_rel_tol=0.01)
    qc_wrapped = inspect_dicom_geometry_and_calibration([ds], max_spacing_rel_tol=0.01)
    dict_stack = _make_dict_stack(
        7,
        iop=iop,
        origin=tuple(org.tolist()),
        pixel_spacing=ps,
        dz=dz,
        reverse=True,
        rescale_slope=1.5,
        rescale_intercept=-1000.0,
        rescale_type="US",
        manufacturer="Planmeca",
    )
    qc_multi = inspect_dicom_geometry_and_calibration(dict_stack, max_spacing_rel_tol=0.01)
    assert qc_direct == qc_wrapped
    np.testing.assert_allclose(qc_direct.affine, qc_multi.affine, atol=1e-11, rtol=0.0)
    assert qc_direct.slice_order == qc_multi.slice_order == tuple(range(6, -1, -1))
    assert qc_direct.spacing_mm == pytest.approx((0.27, 0.31, 0.45), abs=1e-12)


def test_04_dict_and_namespace_headers_produce_identical_qc():
    dict_stack = _make_dict_stack(6, reverse=True, manufacturer="VATECH", rescale_type="US")
    ns_stack = [SimpleNamespace(**d) for d in dict_stack]
    qc_dict = inspect_dicom_geometry_and_calibration(dict_stack, max_spacing_rel_tol=0.01)
    qc_ns = inspect_dicom_geometry_and_calibration(ns_stack, max_spacing_rel_tol=0.01)
    assert qc_dict == qc_ns
    assert len(extract_dicom_slice_headers(ns_stack)) == 6


# ---------------------------------------------------------------------------
# 2. Reverse Z-stacks, flipped IOP & SE(3) + 1000 mm invariance
# ---------------------------------------------------------------------------


def test_05_reverse_z_stack_preserves_right_handed_det_positive():
    fwd = _make_dict_stack(9, origin=(-12.0, 4.0, -50.0), pixel_spacing=(0.4, 0.3), dz=0.5, reverse=False)
    rev = _make_dict_stack(9, origin=(-12.0, 4.0, -50.0), pixel_spacing=(0.4, 0.3), dz=0.5, reverse=True)
    qc_fwd = inspect_dicom_geometry_and_calibration(fwd, max_spacing_rel_tol=0.01)
    qc_rev = inspect_dicom_geometry_and_calibration(rev, max_spacing_rel_tol=0.01)
    np.testing.assert_allclose(qc_rev.affine, qc_fwd.affine, atol=1e-12, rtol=0.0)
    assert qc_rev.affine_det == pytest.approx(0.3 * 0.4 * 0.5, abs=1e-12)
    assert qc_rev.affine_det > 0.0
    assert qc_rev.was_reversed is True
    assert qc_rev.was_reordered is True
    assert qc_rev.slice_order == tuple(range(8, -1, -1))
    assert qc_fwd.was_reversed is False
    assert qc_fwd.was_reordered is False


def test_06_flipped_col_iop_sorts_along_negative_z_without_reflection():
    iop = (1.0, 0.0, 0.0, 0.0, -1.0, 0.0)  # cross(r, c) = (0, 0, -1)
    stack = _make_dict_stack(6, iop=iop, origin=(0.0, 0.0, 20.0), pixel_spacing=(0.25, 0.25), dz=0.5, reverse=True)
    qc = inspect_dicom_geometry_and_calibration(stack, max_spacing_rel_tol=0.01)
    assert qc.slice_normal_lps == pytest.approx((0.0, 0.0, -1.0), abs=1e-12)
    assert qc.origin_lps_mm == pytest.approx((0.0, 0.0, 20.0), abs=1e-12)
    assert float(np.linalg.det(qc.affine[:3, :3])) == pytest.approx(0.25 * 0.25 * 0.5, abs=1e-12)
    assert qc.rotation_det == pytest.approx(1.0, abs=1e-12)
    validate_voxel_affine(qc.affine)


@pytest.mark.parametrize("seed", [3, 17, 42])
def test_07_random_slice_permutations_recover_exact_affine(seed: int):
    rng = np.random.default_rng(seed)
    base = _make_dict_stack(12, origin=(3.5, -7.2, 11.1), pixel_spacing=(0.35, 0.28), dz=0.42)
    perm = rng.permutation(len(base)).tolist()
    if perm == list(range(len(base))):
        perm = perm[::-1]
    shuffled = [base[i] for i in perm]
    qc_base = inspect_dicom_geometry_and_calibration(base, max_spacing_rel_tol=0.01)
    qc_shuf = inspect_dicom_geometry_and_calibration(shuffled, max_spacing_rel_tol=0.01)
    np.testing.assert_allclose(qc_shuf.affine, qc_base.affine, atol=1e-12, rtol=0.0)
    assert qc_shuf.spacing_mm == pytest.approx(qc_base.spacing_mm, abs=1e-12)
    assert qc_shuf.was_reordered is True
    assert [shuffled[i]["ImagePositionPatient"] for i in qc_shuf.slice_order] == [
        b["ImagePositionPatient"] for b in base
    ]


@pytest.mark.parametrize("seed", [101, 202, 303, 404, 505, 606])
def test_08_se3_oblique_so3_and_1000mm_shift_invariance(seed: int):
    rng = np.random.default_rng(seed)
    rot_m = Rotation.random(random_state=rng).as_matrix()
    shift_dir = rng.normal(size=3)
    shift_vec = (shift_dir / np.linalg.norm(shift_dir)) * 1000.0
    t_se3 = np.eye(4, dtype=np.float64)
    t_se3[:3, :3] = rot_m
    t_se3[:3, 3] = shift_vec
    frames.assert_rigid(t_se3, name="test_se3")

    ps = (0.37, 0.23)  # (dy, dx) -> spacing (sx=0.23, sy=0.37, sz=0.51)
    dz = 0.51
    base = _make_dict_stack(11, origin=(5.0, -8.0, 2.0), pixel_spacing=ps, dz=dz, reverse=False)
    qc_base = inspect_dicom_geometry_and_calibration(base, max_spacing_rel_tol=0.01)

    transformed: list[dict[str, Any]] = []
    for hdr in reversed(base):
        iop0 = np.asarray(hdr["ImageOrientationPatient"], dtype=np.float64)
        r_new = rot_m @ iop0[:3]
        c_new = rot_m @ iop0[3:]
        p_new = rot_m @ np.asarray(hdr["ImagePositionPatient"], dtype=np.float64) + shift_vec
        h2 = dict(hdr)
        h2["ImageOrientationPatient"] = [*r_new.tolist(), *c_new.tolist()]
        h2["ImagePositionPatient"] = p_new.tolist()
        transformed.append(h2)

    qc_rot = inspect_dicom_geometry_and_calibration(transformed, max_spacing_rel_tol=0.01)
    expected_affine = t_se3 @ qc_base.affine
    np.testing.assert_allclose(qc_rot.affine, expected_affine, atol=1e-10, rtol=0.0)
    assert qc_rot.spacing_mm == pytest.approx((0.23, 0.37, 0.51), abs=1e-11)
    assert qc_rot.affine_det == pytest.approx(0.23 * 0.37 * 0.51, abs=1e-11)
    assert qc_rot.affine_det > 0.0
    assert qc_rot.rotation_det == pytest.approx(1.0, abs=1e-12)
    assert qc_rot.max_shear_cos < 1e-11
    assert qc_rot.spacing_rel_jitter < 1e-11
    assert qc_rot.was_reversed is True


def test_09_analytic_voxel_to_lps_formula_on_oblique_shifted_stack():
    rot_m = Rotation.from_euler("xyz", [27.0, -41.0, 63.0], degrees=True).as_matrix()
    iop = tuple(rot_m[:, 0].tolist() + rot_m[:, 1].tolist())
    origin = (700.0, -600.0, 387.2983346)  # norm ~ 1000 mm
    ps = (0.4, 0.25)  # sy=0.4, sx=0.25
    dz = 0.6
    stack = _make_dict_stack(8, iop=iop, origin=origin, pixel_spacing=ps, dz=dz, reverse=True)
    qc = inspect_dicom_geometry_and_calibration(stack, max_spacing_rel_tol=0.01)
    # Check arbitrary lattice point (i=5, j=9, k=6) against analytic LPS formula
    i_idx, j_idx, k_idx = 5.0, 9.0, 6.0
    got = (qc.affine @ np.array([i_idx, j_idx, k_idx, 1.0]))[:3]
    expected = (
        np.asarray(origin)
        + i_idx * 0.25 * rot_m[:, 0]
        + j_idx * 0.4 * rot_m[:, 1]
        + k_idx * 0.6 * rot_m[:, 2]
    )
    np.testing.assert_allclose(got, expected, atol=1e-10, rtol=0.0)


# ---------------------------------------------------------------------------
# 3. Gantry tilt, parallelogram shear, spacing jitter & duplicate slices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_tilt", [0.51, -0.51, 5.0, -15.0, 89.9, 90.0, -90.0, 120.0])
def test_10_rejects_gantry_tilt_above_tolerance(bad_tilt: float):
    stack = _make_dict_stack(6, gantry_tilt=bad_tilt)
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(stack, max_spacing_rel_tol=0.01, max_gantry_tilt_deg=0.5)


def test_11_accepts_gantry_tilt_within_tolerance_and_rejects_inconsistent_tilt():
    ok_stack = _make_dict_stack(6, gantry_tilt=0.49)
    qc = inspect_dicom_geometry_and_calibration(ok_stack, max_spacing_rel_tol=0.01, max_gantry_tilt_deg=0.5)
    assert qc.gantry_tilt_deg == pytest.approx(0.49, abs=1e-12)

    mixed = _make_dict_stack(6, gantry_tilt=0.0)
    mixed[3]["GantryDetectorTilt"] = 0.2
    with pytest.raises(DicomError, match="GantryDetectorTilt"):
        inspect_dicom_geometry_and_calibration(mixed, max_spacing_rel_tol=0.01, max_gantry_tilt_deg=0.5)


@pytest.mark.parametrize("shear_ratio", [0.011, 0.02, 0.15, 0.5])
def test_12_rejects_parallelogram_shear_even_without_gantry_tag(shear_ratio: float):
    stack = _make_dict_stack(8, dz=0.5, gantry_tilt=None)
    for k, hdr in enumerate(stack):
        hdr["ImagePositionPatient"][1] += k * 0.5 * shear_ratio
    with pytest.raises(DicomError, match="shear"):
        inspect_dicom_geometry_and_calibration(stack, max_spacing_rel_tol=0.01, max_shear_cos=1e-2)


def test_13_accepts_subthreshold_shear_and_rejects_zigzag_shear():
    sub_stack = _make_dict_stack(6, dz=0.5, gantry_tilt=0.0)
    for k, hdr in enumerate(sub_stack):
        hdr["ImagePositionPatient"][0] += k * 0.5 * 0.005
    qc = inspect_dicom_geometry_and_calibration(sub_stack, max_spacing_rel_tol=0.01, max_shear_cos=1e-2)
    assert qc.max_shear_cos == pytest.approx(0.005, abs=1e-12)
    assert qc.max_lateral_drift_mm == pytest.approx(5 * 0.5 * 0.005, abs=1e-12)

    # Zig-zag shear has 0 net endpoint drift, but per-step ratio is 0.04 > 0.01
    zigzag = _make_dict_stack(6, dz=0.5, gantry_tilt=0.0)
    for k, hdr in enumerate(zigzag):
        if k % 2 == 1:
            hdr["ImagePositionPatient"][0] += 0.02  # 0.02 / 0.5 = 0.04
    with pytest.raises(DicomError, match="shear"):
        inspect_dicom_geometry_and_calibration(zigzag, max_spacing_rel_tol=0.01, max_shear_cos=1e-2)


def test_14_variable_slice_spacing_jitter_reject_and_boundary_accept():
    # Missing interior slice: gap doubles -> rel_err = 1.0 > 0.01
    missing = _make_dict_stack(7, dz=0.5)
    del missing[3]
    with pytest.raises(DicomError, match="Khoảng cách lát"):
        inspect_dicom_geometry_and_calibration(missing, max_spacing_rel_tol=0.01)

    # Subtle 1.5% jitter > 1% tolerance
    jittery = _make_dict_stack(7, dz=1.0)
    for k in range(3, 7):
        jittery[k]["ImagePositionPatient"][2] += 0.015
    with pytest.raises(DicomError, match="Khoảng cách lát"):
        inspect_dicom_geometry_and_calibration(jittery, max_spacing_rel_tol=0.01)

    # 0.5% jitter <= 1% tolerance -> accepted with exact measured jitter
    mild = _make_dict_stack(7, dz=1.0)
    for k in range(3, 7):
        mild[k]["ImagePositionPatient"][2] += 0.005
    qc = inspect_dicom_geometry_and_calibration(mild, max_spacing_rel_tol=0.01)
    assert qc.spacing_rel_jitter == pytest.approx(0.005, abs=1e-12)


def test_15_duplicate_and_near_zero_slice_spacing_rejected():
    dup = _make_dict_stack(6, dz=0.5)
    dup[2]["ImagePositionPatient"] = list(dup[1]["ImagePositionPatient"])
    with pytest.raises(DicomError, match="trùng"):
        inspect_dicom_geometry_and_calibration(dup, max_spacing_rel_tol=0.01)

    tiny = _make_dict_stack(2, dz=1e-7)
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(tiny, max_spacing_rel_tol=0.01)


@pytest.mark.parametrize(
    "bad_input",
    [
        [],
        _make_dict_stack(1),
        None,
        "not-a-stack",
        b"bytes",
        True,
        42,
        _make_dict_stack(2)[0],  # single mapping instead of list
    ],
)
def test_16_fewer_than_two_slices_or_invalid_container_rejected(bad_input: Any):
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(bad_input, max_spacing_rel_tol=0.01)

    one_ds = _make_dataset_stack(1)[0]
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(one_ds, max_spacing_rel_tol=0.01)


# ---------------------------------------------------------------------------
# 4. IOP, PixelSpacing, RescaleSlope & bool/NaN/Inf/EvilStr adversarial probes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_iop",
    [
        (2.0, 0.0, 0.0, 0.0, 1.0, 0.0),          # non-unit row
        (1.0, 0.0, 0.0, 0.0, 0.5, 0.0),          # non-unit col
        (1.0, 0.0, 0.0, 0.01, 0.99995, 0.0),     # non-orthogonal (> 1e-3)
        (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),          # collinear
        (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),          # zero vector
        (1.0, 0.0, 0.0, 0.0, 1.0),               # length 5
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),     # length 7
        (float("nan"), 0.0, 0.0, 0.0, 1.0, 0.0),
        (float("inf"), 0.0, 0.0, 0.0, 1.0, 0.0),
        (True, 0.0, 0.0, 0.0, 1.0, 0.0),
        (np.bool_(True), 0.0, 0.0, 0.0, 1.0, 0.0),
    ],
)
def test_17_invalid_iop_rejected(bad_iop: tuple[Any, ...]):
    stack = _make_dict_stack(4)
    for hdr in stack:
        hdr["ImageOrientationPatient"] = list(bad_iop)
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(stack, max_spacing_rel_tol=0.01)


def test_18_inconsistent_iop_and_invalid_pixel_spacing_rejected():
    # Inconsistent IOP across slices
    inc = _make_dict_stack(4)
    inc[2]["ImageOrientationPatient"] = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0]
    with pytest.raises(DicomError, match="ImageOrientationPatient"):
        inspect_dicom_geometry_and_calibration(inc, max_spacing_rel_tol=0.01)

    for bad_ps in (
        [0.0, 0.3],
        [-0.3, 0.3],
        [float("nan"), 0.3],
        [float("inf"), 0.3],
        [True, 0.3],
        [0.3, np.bool_(True)],
        [0.3],
        ["0.3", "0.3"],
    ):
        st = _make_dict_stack(4)
        st[1]["PixelSpacing"] = bad_ps
        with pytest.raises(DicomError):
            inspect_dicom_geometry_and_calibration(st, max_spacing_rel_tol=0.01)

    # Inconsistent PixelSpacing between slices
    mismatch = _make_dict_stack(4, pixel_spacing=(0.3, 0.3))
    mismatch[2]["PixelSpacing"] = [0.35, 0.35]
    with pytest.raises(DicomError, match="PixelSpacing"):
        inspect_dicom_geometry_and_calibration(mismatch, max_spacing_rel_tol=0.01)


@pytest.mark.parametrize(
    "field,bad_val",
    [
        ("RescaleSlope", 0.0),
        ("RescaleSlope", -1.0),
        ("RescaleSlope", -1e-9),
        ("RescaleSlope", float("nan")),
        ("RescaleSlope", float("inf")),
        ("RescaleSlope", float("-inf")),
        ("RescaleSlope", True),
        ("RescaleSlope", False),
        ("RescaleSlope", np.bool_(True)),
        ("RescaleSlope", "1.0"),
        ("RescaleIntercept", float("nan")),
        ("RescaleIntercept", float("inf")),
        ("RescaleIntercept", True),
        ("RescaleIntercept", np.bool_(False)),
        ("GantryDetectorTilt", float("nan")),
        ("GantryDetectorTilt", float("inf")),
        ("GantryDetectorTilt", False),
        ("GantryDetectorTilt", np.bool_(False)),
    ],
)
def test_19_bad_rescale_and_tilt_values_rejected(field: str, bad_val: Any):
    stack = _make_dict_stack(4)
    stack[1][field] = bad_val
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(stack, max_spacing_rel_tol=0.01)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_spacing_rel_tol": True},
        {"max_spacing_rel_tol": np.bool_(False)},
        {"max_spacing_rel_tol": float("nan")},
        {"max_spacing_rel_tol": float("inf")},
        {"max_spacing_rel_tol": -0.01},
        {"max_spacing_rel_tol": 0.01, "max_orthonormality_tol": True},
        {"max_spacing_rel_tol": 0.01, "max_orthonormality_tol": 0.6},
        {"max_spacing_rel_tol": 0.01, "max_gantry_tilt_deg": np.bool_(True)},
        {"max_spacing_rel_tol": 0.01, "max_gantry_tilt_deg": 90.0},
        {"max_spacing_rel_tol": 0.01, "max_shear_cos": float("nan")},
        {"max_spacing_rel_tol": 0.01, "max_shear_cos": 1.0},
    ],
)
def test_20_bad_tolerance_arguments_rejected(kwargs: dict[str, Any]):
    stack = _make_dict_stack(4)
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(stack, **kwargs)


@pytest.mark.parametrize("tag", ["Modality", "RescaleType", "Manufacturer", "ManufacturerModelName"])
@pytest.mark.parametrize(
    "evil",
    [
        EvilStr("CT", "CBCT"),
        NestedEvilStr("HU", "HU", "US"),
        RaisingEvilStr("Planmeca"),
        FlipFlopEvilStr("Siemens", "Planmeca"),
        True,
        np.bool_(True),
    ],
)
def test_21_evil_str_and_bool_in_header_string_tags_rejected(tag: str, evil: Any):
    stack = _make_dict_stack(4, manufacturer=None)
    stack[0][tag] = evil
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(stack, max_spacing_rel_tol=0.01)


def test_22_missing_required_tags_mixed_modality_and_qc_immutability():
    for missing_key in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing"):
        st = _make_dict_stack(4)
        del st[2][missing_key]
        with pytest.raises(DicomError):
            inspect_dicom_geometry_and_calibration(st, max_spacing_rel_tol=0.01)

    mixed_mod = _make_dict_stack(4, modality="CT")
    mixed_mod[2]["Modality"] = "MR"
    with pytest.raises(DicomError, match="Modality"):
        inspect_dicom_geometry_and_calibration(mixed_mod, max_spacing_rel_tol=0.01)

    # IPP with bool/NaN/Inf
    for bad_ipp in ([True, 0.0, 0.0], [np.bool_(False), 0.0, 0.0], [float("nan"), 0.0, 0.0], [0.0, float("inf"), 0.0]):
        st = _make_dict_stack(4)
        st[0]["ImagePositionPatient"] = bad_ipp
        with pytest.raises(DicomError):
            inspect_dicom_geometry_and_calibration(st, max_spacing_rel_tol=0.01)

    qc = inspect_dicom_geometry_and_calibration(_make_dict_stack(4), max_spacing_rel_tol=0.01)
    assert qc.affine.flags.writeable is False
    assert qc.affine_ijk_to_lps is qc.affine
    with pytest.raises(ValueError):
        qc.affine[0, 0] = -999.0
    with pytest.raises(FrozenInstanceError):
        qc.review_status = "approved"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 5. F06 CalibrationProvenance & guard_hu_calibration_claim
# ---------------------------------------------------------------------------


def test_23_f06_calibrated_medical_ct_allows_hu_guard():
    prov_hu = classify_intensity_calibration(
        "CT",
        rescale_type="HU",
        phantom_calibrated=False,
        manufacturer="Siemens Healthineers",
        rescale_slope=1.0,
        rescale_intercept=-1024.0,
    )
    assert isinstance(prov_hu, CalibrationProvenance)
    assert prov_hu.intensity_unit == INTENSITY_UNIT_HU_CALIBRATED_CT
    assert prov_hu.allows_misch_hu_classification is True
    assert prov_hu.requires_cbct_gv_disclaimer is False
    assert prov_hu.is_cbct_device is False
    assert prov_hu.reason_code == "CT_HU_TAG_CONFIRMED"
    guard_hu_calibration_claim(prov_hu)

    prov_phantom = classify_intensity_calibration(
        "CT",
        rescale_type=None,
        phantom_calibrated=True,
        manufacturer="GE Medical Systems",
        rescale_slope=1.25,
        rescale_intercept=-1000.0,
    )
    assert prov_phantom.intensity_unit == INTENSITY_UNIT_HU_CALIBRATED_CT
    assert prov_phantom.allows_misch_hu_classification is True
    assert prov_phantom.requires_cbct_gv_disclaimer is False
    assert prov_phantom.reason_code == "CT_PHANTOM_CALIBRATED"
    guard_hu_calibration_claim(prov_phantom)


@pytest.mark.parametrize(
    "bad_modality",
    [
        "CBCT",
        "cbct",
        "Dental CBCT",
        "Cone-Beam CT",
        "CONE BEAM CT",
        "DX",
        "PX",
        "OT",
        "MR",
        "",
        "   ",
        "\u0421\u0422",  # Cyrillic С + Т homoglyph
        "C\u200bT",      # zero-width space inside CT
    ],
)
@pytest.mark.parametrize("phantom_cal", [False, True])
def test_24_f06_cbct_and_non_ct_always_uncalibrated_even_with_hu_or_phantom(
    bad_modality: str,
    phantom_cal: bool,
):
    prov = classify_intensity_calibration(
        bad_modality,
        rescale_type="HU",
        phantom_calibrated=phantom_cal,
        manufacturer=None,
        rescale_slope=1.0,
        rescale_intercept=-1000.0,
    )
    assert prov.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert prov.allows_misch_hu_classification is False
    assert prov.requires_cbct_gv_disclaimer is True
    assert prov.disclaimer_label == GRAY_VALUE_LABEL
    with pytest.raises(BoneQualityError, match="F06"):
        guard_hu_calibration_claim(prov)


@pytest.mark.parametrize(
    "vendor_name",
    [
        "Planmeca",
        "Carestream Health",
        "NewTom",
        "QR s.r.l.",
        "J. Morita Mfg. Corp.",
        "VATECH",
        "i-CAT",
        "Imaging Sciences International",
        "Dentsply Sirona Orthophos",
        "Pl\u200banmeca",
        "\u0420lanmeca",
    ],
)
def test_25_f06_dental_cbct_vendors_claiming_ct_hu_remain_uncalibrated(vendor_name: str):
    prov = classify_intensity_calibration(
        "CT",
        rescale_type="HU",
        phantom_calibrated=False,
        manufacturer=vendor_name,
        rescale_slope=1.0,
        rescale_intercept=-1000.0,
    )
    assert prov.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert prov.is_cbct_device is True
    assert prov.allows_misch_hu_classification is False
    assert prov.requires_cbct_gv_disclaimer is True
    assert prov.reason_code == "CBCT_VENDOR_UNCALIBRATED"
    with pytest.raises(BoneQualityError, match="F06"):
        guard_hu_calibration_claim(prov)


@pytest.mark.parametrize("rt", [None, "", "US", "OD", "\u041dU", "H\u200bU"])
def test_26_f06_ct_without_confirmed_hu_or_phantom_defaults_fail_closed(rt: str | None):
    prov = classify_intensity_calibration("CT", rescale_type=rt, phantom_calibrated=False)
    assert prov.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert prov.allows_misch_hu_classification is False
    assert prov.requires_cbct_gv_disclaimer is True
    assert prov.reason_code == "MISSING_OR_NON_HU_RESCALE_TYPE"
    with pytest.raises(BoneQualityError, match="F06"):
        guard_hu_calibration_claim(prov)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"modality": EvilStr("CT", "CBCT"), "rescale_type": "HU"},
        {"modality": NestedEvilStr("CT", "CT", "CBCT"), "rescale_type": "HU"},
        {"modality": RaisingEvilStr("CT"), "rescale_type": "HU"},
        {"modality": FlipFlopEvilStr("CT", "CBCT"), "rescale_type": "HU"},
        {"modality": "CT", "rescale_type": EvilStr("HU", "US")},
        {"modality": "CT", "rescale_type": "HU", "manufacturer": EvilStr("Siemens", "Planmeca")},
        {"modality": None},
        {"modality": True},
        {"modality": np.bool_(True)},
        {"modality": "CT", "rescale_type": "HU", "phantom_calibrated": 1},
        {"modality": "CT", "rescale_type": "HU", "phantom_calibrated": np.bool_(True)},
        {"modality": "CT", "rescale_type": "HU", "phantom_calibrated": "true"},
        {"modality": "CT", "rescale_type": "HU", "rescale_slope": True},
        {"modality": "CT", "rescale_type": "HU", "rescale_slope": np.bool_(True)},
        {"modality": "CT", "rescale_type": "HU", "rescale_slope": 0.0},
        {"modality": "CT", "rescale_type": "HU", "rescale_slope": -1.0},
        {"modality": "CT", "rescale_type": "HU", "rescale_slope": float("nan")},
        {"modality": "CT", "rescale_type": "HU", "rescale_slope": float("inf")},
        {"modality": "CT", "rescale_type": "HU", "rescale_intercept": False},
        {"modality": "CT", "rescale_type": "HU", "rescale_intercept": np.bool_(False)},
        {"modality": "CT", "rescale_type": "HU", "rescale_intercept": float("nan")},
        {"modality": "CT", "rescale_type": "HU", "rescale_intercept": float("-inf")},
    ],
)
def test_27_f06_classify_rejects_bool_nan_inf_and_evil_str(kwargs: dict[str, Any]):
    with pytest.raises(BoneQualityError):
        classify_intensity_calibration(**kwargs)


def test_28_f06_guard_and_provenance_tamper_rejection():
    for bad in (None, {}, {"intensity_unit": INTENSITY_UNIT_HU_CALIBRATED_CT}, "HU_calibrated_CT", 123):
        with pytest.raises(BoneQualityError):
            guard_hu_calibration_claim(bad)  # type: ignore[arg-type]

    # Forged inconsistent CalibrationProvenance blocked at __post_init__
    with pytest.raises(BoneQualityError):
        CalibrationProvenance(
            intensity_unit=INTENSITY_UNIT_GV_UNCALIBRATED,
            allows_misch_hu_classification=True,
            requires_cbct_gv_disclaimer=True,
            modality="CBCT",
            rescale_type="US",
            phantom_calibrated=False,
            vendor_family="planmeca",
            is_cbct_device=True,
            rescale_slope=1.0,
            rescale_intercept=-1000.0,
            reason_code="NON_CT_MODALITY",
            disclaimer_label=GRAY_VALUE_LABEL,
        )

    # Even post-construction object.__setattr__ tamper is caught by guard_hu_calibration_claim
    prov = classify_intensity_calibration("CT", rescale_type="HU")
    object.__setattr__(prov, "is_cbct_device", True)
    with pytest.raises(BoneQualityError):
        guard_hu_calibration_claim(prov)


def test_29_calibration_provenance_to_dict_is_phi_free_allow_nan_false_json():
    prov = classify_intensity_calibration(
        "PATIENT_NGUYEN_VAN_A",
        rescale_type="HU_SECRET_0912345678",
        manufacturer="Planmeca / BN_TRAN_1980",
    )
    d = prov.to_dict()
    raw = json.dumps(d, allow_nan=False)
    for secret in ("NGUYEN", "0912345678", "TRAN", "1980", "SECRET"):
        assert secret not in raw
    assert d["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
    assert d["vendor_family"] == "planmeca"


# ---------------------------------------------------------------------------
# 6. PHI-free dicom_geometry_qc_summary & ReviewGraph non-mutation
# ---------------------------------------------------------------------------


def test_30_clinic_summary_valid_cbct_and_calibrated_ct_override():
    cbct_qc = inspect_dicom_geometry_and_calibration(
        _make_dict_stack(6, manufacturer="Planmeca", rescale_type="HU", reverse=True),
        max_spacing_rel_tol=0.01,
    )
    summary = dicom_geometry_qc_summary(cbct_qc)
    raw = json.dumps(summary, allow_nan=False)
    parsed = json.loads(raw)
    assert parsed["frame"] == "CBCT_LPS"
    assert parsed["right_handed_lps"] is True
    assert parsed["review_status"] == "draft_ai"
    assert parsed["requires_doctor_confirmation"] is True
    assert parsed["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
    assert parsed["allows_misch_hu_classification"] is False
    assert parsed["requires_cbct_gv_disclaimer"] is True
    assert parsed["f06_disclaimer_vi"] == GRAY_VALUE_LABEL
    assert parsed["was_reversed"] is True
    assert parsed["affine_det"] > 0.0

    # Medical CT stack with explicit phantom calibration provenance
    ct_qc = inspect_dicom_geometry_and_calibration(
        _make_dict_stack(6, manufacturer="Siemens", rescale_type=None, modality="CT"),
        max_spacing_rel_tol=0.01,
    )
    cal = classify_intensity_calibration("CT", rescale_type=None, phantom_calibrated=True, manufacturer="Siemens")
    ct_summary = dicom_geometry_qc_summary(ct_qc, calibration=cal)
    assert json.loads(json.dumps(ct_summary, allow_nan=False))["intensity_unit"] == INTENSITY_UNIT_HU_CALIBRATED_CT
    assert ct_summary["phantom_calibrated"] is True
    assert ct_summary["allows_misch_hu_classification"] is True
    assert ct_summary["requires_cbct_gv_disclaimer"] is False
    assert ct_summary["review_status"] == "draft_ai"
    assert ct_summary["requires_doctor_confirmation"] is True


def test_31_clinic_summary_zero_phi_uid_and_path_leakage():
    fake_path = "/".join(("", "clinic_drive", "Nguyen_Secret", "scan_001.dcm"))
    stack = _make_dataset_stack(
        6,
        manufacturer="Carestream / 0987654321",
        model_name="CS 9600 / patient@example.com",
        rescale_type="US",
        modality="CT",
        include_phi=True,
    )
    for ds in stack:
        ds.PatientBirthDate = "19850101"
        ds.InstitutionName = "Phong Kham Bi Mat"
    qc = inspect_dicom_geometry_and_calibration(stack, max_spacing_rel_tol=0.01)
    summary = dicom_geometry_qc_summary(qc)
    raw = json.dumps(summary, allow_nan=False)
    forbidden = (
        "NGUYEN",
        "Nguyen",
        "SECRET",
        "0912345678",
        "0987654321",
        "19850101",
        "example.com",
        "Phong Kham",
        str(stack[0].StudyInstanceUID),
        str(stack[0].SeriesInstanceUID),
        str(stack[0].SOPInstanceUID),
        "PatientName",
        "PatientID",
    )
    for token in forbidden:
        assert token not in raw

    # Also verify dict header with embedded file path leaks 0 path fragments
    dict_stack = _make_dict_stack(5, manufacturer=f"Planmeca / {fake_path}", rescale_type="US")
    for h in dict_stack:
        h["file_path"] = fake_path
        h["PatientName"] = "TRAN^THI_SECRET"
        h["PatientID"] = "CCCD-012345678901"
    qc_dict = inspect_dicom_geometry_and_calibration(dict_stack, max_spacing_rel_tol=0.01)
    raw_dict = json.dumps(dicom_geometry_qc_summary(qc_dict), allow_nan=False)
    for token in ("clinic_drive", "Nguyen_Secret", "scan_001.dcm", "TRAN", "012345678901"):
        assert token not in raw_dict


def test_32_clinic_summary_rejects_tampered_bool_nan_inf_evilstr_and_cbct_hu_smuggling():
    qc = inspect_dicom_geometry_and_calibration(
        _make_dict_stack(5, manufacturer="Planmeca", rescale_type="US"),
        max_spacing_rel_tol=0.01,
    )
    # Wrong types
    with pytest.raises(ClinicImportError):
        dicom_geometry_qc_summary("not-a-qc")  # type: ignore[arg-type]
    with pytest.raises(ClinicImportError):
        dicom_geometry_qc_summary(qc, calibration={"intensity_unit": "HU_calibrated_CT"})  # type: ignore[arg-type]

    # Cannot smuggle HU_calibrated_CT onto a known CBCT vendor QC
    med_cal = classify_intensity_calibration("CT", rescale_type="HU", manufacturer="Siemens")
    with pytest.raises(ClinicImportError, match="F06"):
        dicom_geometry_qc_summary(qc, calibration=med_cal)

    # Tamper fields via object.__setattr__ and verify every single tamper is rejected
    tampers: list[tuple[str, Any]] = [
        ("n_slices", True),
        ("n_slices", np.bool_(True)),
        ("spacing_mm", (float("nan"), 0.3, 0.4)),
        ("spacing_mm", (True, 0.3, 0.4)),
        ("affine_det", float("inf")),
        ("affine_det", -1.0),
        ("affine_det", 999.0),
        ("affine", np.diag([-0.25, 0.3, 0.4, 1.0])),
        ("max_shear_cos", float("nan")),
        ("gantry_tilt_deg", np.bool_(False)),
        ("review_status", "approved"),
        ("review_status", EvilStr("draft_ai", "approved")),
        ("requires_doctor_confirmation", False),
        ("vendor_family", EvilStr("planmeca", "Patient_Leak")),
        ("intensity_unit", EvilStr("GV_uncalibrated", "HU_calibrated_CT")),
    ]
    for attr, bad_val in tampers:
        mutated = inspect_dicom_geometry_and_calibration(
            _make_dict_stack(5, manufacturer="Planmeca", rescale_type="US"),
            max_spacing_rel_tol=0.01,
        )
        object.__setattr__(mutated, attr, bad_val)
        with pytest.raises(ClinicImportError):
            dicom_geometry_qc_summary(mutated)


def test_33_review_graph_untouched_by_qc_and_summary():
    rg = ReviewGraph()
    rg.add(Artifact(id="cbct_import", kind="cbct_volume", state="draft_ai"))
    before_states = {k: (v.state, v.version) for k, v in rg.a.items()}
    before_log = list(rg.log)
    qc = inspect_dicom_geometry_and_calibration(
        _make_dict_stack(5, manufacturer="Morita", modality="CBCT", rescale_type="HU"),
        max_spacing_rel_tol=0.01,
    )
    cal = classify_intensity_calibration("CBCT", rescale_type="HU", manufacturer="Morita")
    summary = dicom_geometry_qc_summary(qc, calibration=cal)
    assert summary["review_status"] == "draft_ai"
    assert summary["requires_doctor_confirmation"] is True
    assert {k: (v.state, v.version) for k, v in rg.a.items()} == before_states
    assert rg.log == before_log


# ---------------------------------------------------------------------------
# 7. load_series backward compatibility + real_lower & real_upper bundles
# ---------------------------------------------------------------------------


def test_34_load_series_backward_compat_and_negative_slope_reject(tmp_path: Path):
    stack = _make_dataset_stack(5, pixel_spacing=(0.3, 0.25), dz=0.5, manufacturer="Siemens", rescale_type="HU")
    arr = np.zeros((5, 6, 8), dtype=np.int16)
    for k, ds in enumerate(stack):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.file_meta = meta
        ds.Rows, ds.Columns = 6, 8
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.PixelData = arr[k].tobytes()
        write_dicom(tmp_path / f"s{k}.dcm", ds)

    vol = load_series(tmp_path)
    assert vol.provenance["intensity_unit"] == "HU"
    assert vol.provenance["right_handed_lps"] is True
    assert vol.provenance["affine_det"] == pytest.approx(0.25 * 0.3 * 0.5, abs=1e-12)
    assert vol.provenance["calibration_provenance"]["intensity_unit"] == INTENSITY_UNIT_HU_CALIBRATED_CT

    # Mutate RescaleSlope to -1.0 -> fail closed (IngestError)
    bad_dir = tmp_path / "neg_slope"
    bad_dir.mkdir()
    for p in tmp_path.glob("*.dcm"):
        ds = pydicom.dcmread(p)
        ds.RescaleSlope = -1.0
        write_dicom(bad_dir / p.name, ds)
    with pytest.raises(IngestError):
        load_series(bad_dir)


def _headers_from_bundle_affine(
    affine: np.ndarray,
    n_slices: int,
    *,
    modality: str,
    rescale_type: str | None,
    reverse: bool = False,
) -> list[dict[str, Any]]:
    col_norms = np.linalg.norm(affine[:3, :3], axis=0)
    sx, sy, sz = float(col_norms[0]), float(col_norms[1]), float(col_norms[2])
    r_u = affine[:3, 0] / sx
    c_u = affine[:3, 1] / sy
    n_u = affine[:3, 2] / sz
    org = affine[:3, 3]
    # Sample first/middle/last slice indices spanning full stack uniformly (10 slices along real step)
    step_k = max(1, (n_slices - 1) // 9)
    ks = list(range(0, n_slices, step_k))
    headers = []
    for k in ks:
        pos = org + k * sz * n_u
        headers.append({
            "ImagePositionPatient": pos.tolist(),
            "ImageOrientationPatient": [*r_u.tolist(), *c_u.tolist()],
            "PixelSpacing": [sy, sx],
            "GantryDetectorTilt": 0.0,
            "RescaleSlope": 1.0,
            "RescaleIntercept": 0.0,
            "RescaleType": rescale_type,
            "Modality": modality,
        })
    return list(reversed(headers)) if reverse else headers


@pytest.mark.parametrize("case_key,expected_dims,expected_sp", [
    ("real_lower", (450, 550, 550), (0.2, 0.2, 0.2)),
    ("real_upper", (262, 394, 394), (0.35, 0.35, 0.35)),
])
def test_35_real_bluesky_bundles_affine_right_handed_and_f06_uncalibrated(
    case_key: str,
    expected_dims: tuple[int, int, int],
    expected_sp: tuple[float, float, float],
):
    bdir = _demo_bundle_root() / case_key
    assert (bdir / "meta.json").is_file(), f"Missing mandatory BlueSky bundle: {bdir}"
    bundle = load_real_bundle(bdir)
    assert bundle.volume_data.shape == expected_dims
    aff = validate_voxel_affine(bundle.volume_affine_lps, name=case_key)
    det = float(np.linalg.det(aff[:3, :3]))
    assert det > 0.0
    col_norms = np.linalg.norm(aff[:3, :3], axis=0)
    np.testing.assert_allclose(col_norms, expected_sp, atol=1e-9, rtol=0.0)
    rot4 = np.eye(4, dtype=np.float64)
    rot4[:3, :3] = aff[:3, :3] / col_norms
    frames.assert_rigid(rot4, name=f"{case_key}_rot")

    # Reconstruct reverse-ordered slice headers from real bundle affine and run full QC + F06
    meta_unit = bundle.meta.get("intensity_unit")
    raw_rt = "HU" if meta_unit == "HU" else "US"
    # Both real_lower and real_upper are REAL_ANONYMIZED_CBCT -> modality="CBCT"
    assert bundle.data_kind == "REAL_ANONYMIZED_CBCT"
    headers_rev = _headers_from_bundle_affine(
        aff,
        bundle.volume_data.shape[0],
        modality="CBCT",
        rescale_type=raw_rt,
        reverse=True,
    )
    qc = inspect_dicom_geometry_and_calibration(headers_rev, max_spacing_rel_tol=0.01)
    assert qc.affine_det > 0.0
    assert qc.rotation_det == pytest.approx(1.0, abs=1e-12)
    assert qc.was_reversed is True
    assert qc.spacing_mm[:2] == pytest.approx(expected_sp[:2], abs=1e-9)
    # Strict F06: even though real_upper scanner claims HU, CBCT MUST fail closed to GV_uncalibrated
    assert qc.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert qc.allows_misch_hu_classification is False
    assert qc.requires_cbct_gv_disclaimer is True

    cal = classify_intensity_calibration("CBCT", rescale_type=raw_rt, phantom_calibrated=False)
    with pytest.raises(BoneQualityError, match="F06"):
        guard_hu_calibration_claim(cal)

    summary = dicom_geometry_qc_summary(qc, calibration=cal)
    encoded = json.dumps(summary, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
    assert decoded["allows_misch_hu_classification"] is False
    assert decoded["requires_cbct_gv_disclaimer"] is True
    assert decoded["review_status"] == "draft_ai"
    assert decoded["requires_doctor_confirmation"] is True
    assert decoded["right_handed_lps"] is True


# ---------------------------------------------------------------------------
# 8. R2 Adversarial Regression Suite (AUDIT-V286 P1-1, P1-2, P2-1..P2-3, P3-1, P3-2)
# ---------------------------------------------------------------------------


def test_36_r2_p1_1_tamper_proof_calibration_provenance_and_guard():
    # Direct forgery: CBCT vendor claiming HU_calibrated_CT blocked at __post_init__
    with pytest.raises(BoneQualityError, match="F06"):
        CalibrationProvenance(
            intensity_unit=INTENSITY_UNIT_HU_CALIBRATED_CT,
            allows_misch_hu_classification=True,
            requires_cbct_gv_disclaimer=False,
            modality="CT",
            rescale_type="HU",
            phantom_calibrated=False,
            vendor_family="planmeca",
            is_cbct_device=False,
            rescale_slope=1.0,
            rescale_intercept=-1000.0,
            reason_code="CT_HU_TAG_CONFIRMED",
            disclaimer_label="",
        )

    # Direct forgery: is_cbct_device mismatch & bad reason_code / disclaimer_label
    for bad_kwargs in (
        {
            "intensity_unit": INTENSITY_UNIT_GV_UNCALIBRATED,
            "allows_misch_hu_classification": False,
            "requires_cbct_gv_disclaimer": True,
            "modality": "CBCT",
            "rescale_type": "US",
            "phantom_calibrated": False,
            "vendor_family": "unknown",
            "is_cbct_device": False,
            "rescale_slope": 1.0,
            "rescale_intercept": 0.0,
            "reason_code": "NON_CT_MODALITY",
            "disclaimer_label": GRAY_VALUE_LABEL,
        },
        {
            "intensity_unit": INTENSITY_UNIT_GV_UNCALIBRATED,
            "allows_misch_hu_classification": False,
            "requires_cbct_gv_disclaimer": True,
            "modality": "CT",
            "rescale_type": None,
            "phantom_calibrated": False,
            "vendor_family": "unknown",
            "is_cbct_device": True,
            "rescale_slope": 1.0,
            "rescale_intercept": 0.0,
            "reason_code": "MISSING_OR_NON_HU_RESCALE_TYPE",
            "disclaimer_label": GRAY_VALUE_LABEL,
        },
        {
            "intensity_unit": INTENSITY_UNIT_HU_CALIBRATED_CT,
            "allows_misch_hu_classification": True,
            "requires_cbct_gv_disclaimer": False,
            "modality": "CT",
            "rescale_type": "HU",
            "phantom_calibrated": False,
            "vendor_family": "unknown",
            "is_cbct_device": False,
            "rescale_slope": 1.0,
            "rescale_intercept": -1000.0,
            "reason_code": "CT_PHANTOM_CALIBRATED",
            "disclaimer_label": "",
        },
        {
            "intensity_unit": INTENSITY_UNIT_HU_CALIBRATED_CT,
            "allows_misch_hu_classification": True,
            "requires_cbct_gv_disclaimer": False,
            "modality": "CT",
            "rescale_type": None,
            "phantom_calibrated": True,
            "vendor_family": "unknown",
            "is_cbct_device": False,
            "rescale_slope": 1.0,
            "rescale_intercept": -1000.0,
            "reason_code": "CT_HU_TAG_CONFIRMED",
            "disclaimer_label": "",
        },
        {
            "intensity_unit": INTENSITY_UNIT_GV_UNCALIBRATED,
            "allows_misch_hu_classification": False,
            "requires_cbct_gv_disclaimer": True,
            "modality": "CT",
            "rescale_type": None,
            "phantom_calibrated": False,
            "vendor_family": "unknown",
            "is_cbct_device": False,
            "rescale_slope": 1.0,
            "rescale_intercept": 0.0,
            "reason_code": "CT_HU_TAG_CONFIRMED",
            "disclaimer_label": GRAY_VALUE_LABEL,
        },
        {
            "intensity_unit": INTENSITY_UNIT_GV_UNCALIBRATED,
            "allows_misch_hu_classification": False,
            "requires_cbct_gv_disclaimer": True,
            "modality": "CBCT",
            "rescale_type": "US",
            "phantom_calibrated": False,
            "vendor_family": "planmeca",
            "is_cbct_device": True,
            "rescale_slope": 1.0,
            "rescale_intercept": 0.0,
            "reason_code": "NON_CT_MODALITY",
            "disclaimer_label": "PATIENT_LEAK",
        },
    ):
        with pytest.raises(BoneQualityError):
            CalibrationProvenance(**bad_kwargs)  # type: ignore[arg-type]

    # Exact-type enforcement rejects CalibrationProvenance subclass
    class SubCalibrationProvenance(CalibrationProvenance):
        pass

    sub_prov = SubCalibrationProvenance.__new__(SubCalibrationProvenance)
    valid_ct_prov = classify_intensity_calibration("CT", rescale_type="HU", manufacturer="Siemens")
    for k, v in valid_ct_prov.__dict__.items():
        object.__setattr__(sub_prov, k, v)
    with pytest.raises(BoneQualityError, match="F06"):
        guard_hu_calibration_claim(sub_prov)

    ct_qc = inspect_dicom_geometry_and_calibration(
        _make_dict_stack(5, manufacturer="Siemens", rescale_type="HU", modality="CT"),
        max_spacing_rel_tol=0.01,
    )
    with pytest.raises(ClinicImportError, match="F06"):
        dicom_geometry_qc_summary(ct_qc, calibration=sub_prov)

    # All post-construction object.__setattr__ tampers defeated by guard, to_dict, and clinic summary
    tampers: list[tuple[tuple[str, Any], ...]] = [
        (("vendor_family", "planmeca"),),
        (("vendor_family", "planmeca"), ("is_cbct_device", True)),
        (("rescale_type", None),),
        (("rescale_slope", -1.0),),
        (("rescale_slope", 0.0),),
        (("rescale_slope", float("nan")),),
        (("rescale_slope", True),),
        (("rescale_intercept", float("inf")),),
        (("rescale_intercept", False),),
        (("modality", EvilStr("CT", "CBCT")),),
        (("disclaimer_label", "PATIENT_LEAK"),),
        (("reason_code", "NON_CT_MODALITY"),),
        (("intensity_unit", EvilStr(INTENSITY_UNIT_HU_CALIBRATED_CT, INTENSITY_UNIT_GV_UNCALIBRATED)),),
    ]
    for mutations in tampers:
        p = classify_intensity_calibration("CT", rescale_type="HU", manufacturer="Siemens")
        for attr, bad_val in mutations:
            object.__setattr__(p, attr, bad_val)
        with pytest.raises(BoneQualityError):
            guard_hu_calibration_claim(p)
        with pytest.raises(BoneQualityError):
            p.to_dict()
        with pytest.raises(ClinicImportError):
            dicom_geometry_qc_summary(ct_qc, calibration=p)


def test_37_r2_p1_1_dicom_geometry_qc_hu_invariants_and_summary_cross_validation():
    base_ct = inspect_dicom_geometry_and_calibration(
        _make_dict_stack(5, manufacturer="Siemens", rescale_type="HU", modality="CT"),
        max_spacing_rel_tol=0.01,
    )
    base_fields = {f: getattr(base_ct, f) for f in base_ct.__dataclass_fields__}

    # Direct DicomGeometryQC forgery of HU_calibrated_CT blocked in __post_init__
    for overrides in (
        {"modality": "CBCT", "vendor_family": "planmeca"},
        {"modality": "CT", "vendor_family": "planmeca"},
        {"modality": "CT", "vendor_family": "unknown", "rescale_type": None},
        {"modality": "CT", "vendor_family": "unknown", "rescale_type": "US"},
        {"modality": "CT", "vendor_family": "unknown", "rescale_type": "HU", "rescale_present_all_slices": False},
        {"modality": "CT", "vendor_family": "unknown", "rescale_type": "HU", "calibration_reason_code": "CT_PHANTOM_CALIBRATED"},
        {"modality": "CT", "vendor_family": "unknown", "rescale_type": "HU", "allows_misch_hu_classification": False},
        {"modality": "CT", "vendor_family": "unknown", "rescale_type": "HU", "requires_cbct_gv_disclaimer": True},
    ):
        forged = dict(base_fields)
        forged.update(overrides)
        with pytest.raises(DicomError):
            DicomGeometryQC(**forged)

        # Also verify post-construction object.__setattr__ tamper is rejected by dicom_geometry_qc_summary
        mutated = inspect_dicom_geometry_and_calibration(
            _make_dict_stack(5, manufacturer="Siemens", rescale_type="HU", modality="CT"),
            max_spacing_rel_tol=0.01,
        )
        for attr, val in overrides.items():
            object.__setattr__(mutated, attr, val)
        with pytest.raises(ClinicImportError):
            dicom_geometry_qc_summary(mutated)

    # Exact-type enforcement rejects DicomGeometryQC subclass
    class SubQC(DicomGeometryQC):
        pass

    sub_qc = SubQC.__new__(SubQC)
    for k, v in base_fields.items():
        object.__setattr__(sub_qc, k, v)
    with pytest.raises(ClinicImportError):
        dicom_geometry_qc_summary(sub_qc)

    # Cross-validation conflicts between qc and calibration rejected by dicom_geometry_qc_summary
    ct_us_qc = inspect_dicom_geometry_and_calibration(
        _make_dict_stack(5, manufacturer="Siemens", rescale_type="US", modality="CT"),
        max_spacing_rel_tol=0.01,
    )
    cal_hu_non_phantom = classify_intensity_calibration("CT", rescale_type="HU", phantom_calibrated=False, manufacturer="Siemens")
    with pytest.raises(ClinicImportError, match="F06"):
        dicom_geometry_qc_summary(ct_us_qc, calibration=cal_hu_non_phantom)

    cal_hu_phantom = classify_intensity_calibration("CT", rescale_type="HU", phantom_calibrated=True, manufacturer="Siemens")
    with pytest.raises(ClinicImportError, match="F06"):
        dicom_geometry_qc_summary(ct_us_qc, calibration=cal_hu_phantom)

    # Valid phantom calibration matching qc rescale_type="US" succeeds
    cal_us_phantom = classify_intensity_calibration("CT", rescale_type="US", phantom_calibrated=True, manufacturer="Siemens")
    ok_sum = dicom_geometry_qc_summary(ct_us_qc, calibration=cal_us_phantom)
    assert ok_sum["intensity_unit"] == INTENSITY_UNIT_HU_CALIBRATED_CT
    assert ok_sum["phantom_calibrated"] is True

    # Modality / vendor mismatch rejected
    cal_cbct = classify_intensity_calibration("CBCT", rescale_type="HU", manufacturer="Siemens")
    with pytest.raises(ClinicImportError, match="F06"):
        dicom_geometry_qc_summary(base_ct, calibration=cal_cbct)

    planmeca_qc = inspect_dicom_geometry_and_calibration(
        _make_dict_stack(5, manufacturer="Planmeca", rescale_type="US", modality="CT"),
        max_spacing_rel_tol=0.01,
    )
    cal_morita = classify_intensity_calibration("CT", rescale_type="US", manufacturer="Morita")
    with pytest.raises(ClinicImportError, match="F06"):
        dicom_geometry_qc_summary(planmeca_qc, calibration=cal_morita)
    cal_unknown = classify_intensity_calibration("CT", rescale_type="US", manufacturer="Siemens")
    with pytest.raises(ClinicImportError, match="F06"):
        dicom_geometry_qc_summary(planmeca_qc, calibration=cal_unknown)


@pytest.mark.parametrize(
    "probe,expected_family",
    [
        ("New Tom VGi", "newtom"),
        ("CS-9600", "carestream"),
        ("CS-8100", "carestream"),
        ("CS-9300", "carestream"),
        ("i CAT FLX", "icat"),
        ("Cone_Beam", "cbct_other"),
        ("Cone  Beam", "cbct_other"),
        ("C.B.C.T.", "cbct_other"),
        ("Plan-meca", "planmeca"),
        ("Pl\u0061\u0301nmeca", "planmeca"),
        ("Plánmeca", "planmeca"),
        ("C\u0061\u0301restream", "carestream"),
        ("NewT\u006f\u0301m", "newtom"),
        ("M\u006f\u0301rita", "morita"),
        ("V\u0061\u0301tech", "vatech"),
        ("i-C\u0041\u0301T", "icat"),
        ("S\u0130RONA", "cbct_other"),
        ("Mor\u0131ta", "morita"),
        ("New\u03c4om", "newtom"),
        ("P\u04cfanmeca", "planmeca"),
        ("Pl\u200banmeca", "planmeca"),
        ("\u0420lanmeca", "planmeca"),
        ("C\u200bBCT Scanner", "cbct_other"),
        ("Mor\u04cfta", "morita"),
        ("\u03bd\u03b1tech", "vatech"),
    ],
)
def test_38a_r2_p1_2_all_25_cbct_vendor_variants_and_homoglyphs_blocked(probe: str, expected_family: str):
    assert detect_cbct_vendor_family(probe) == expected_family
    prov = classify_intensity_calibration("CT", rescale_type="HU", manufacturer=probe)
    assert prov.vendor_family == expected_family
    assert prov.is_cbct_device is True
    assert prov.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert prov.allows_misch_hu_classification is False
    assert prov.requires_cbct_gv_disclaimer is True
    assert prov.reason_code == "CBCT_VENDOR_UNCALIBRATED"
    with pytest.raises(BoneQualityError, match="F06"):
        guard_hu_calibration_claim(prov)


def test_38b_r2_p1_2_non_ascii_fail_closed_and_multivalue_dicom_p3_2(tmp_path: Path):
    # Unknown non-ASCII manufacturer fails closed to GV_uncalibrated
    exotic = classify_intensity_calibration("CT", rescale_type="HU", manufacturer="Unkn\u13beCorp")
    assert exotic.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert exotic.allows_misch_hu_classification is False
    assert exotic.requires_cbct_gv_disclaimer is True
    assert exotic.reason_code == "NON_ASCII_MANUFACTURER_UNVERIFIED"
    with pytest.raises(BoneQualityError, match="F06"):
        guard_hu_calibration_claim(exotic)

    # Punctuated CBCT modality maps cleanly to CBCT + GV_uncalibrated
    for mod_probe in ("C.B.C.T.", "Cone_Beam", "Cone  Beam", "C\u0042\u0301CT"):
        p_mod = classify_intensity_calibration(mod_probe, rescale_type="HU", manufacturer="Siemens")
        assert p_mod.modality == "CBCT"
        assert p_mod.is_cbct_device is True
        assert p_mod.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED

    # Medical CT ASCII manufacturers containing substrings like 'icat' ('Application', 'Certification') must NOT false-positive
    for med_mfr in ("Siemens Healthineers", "GE Medical Application", "Philips Certification", "Canon Medical Systems"):
        p_med = classify_intensity_calibration("CT", rescale_type="HU", manufacturer=med_mfr)
        assert p_med.vendor_family == "unknown"
        assert p_med.intensity_unit == INTENSITY_UNIT_HU_CALIBRATED_CT
        guard_hu_calibration_claim(p_med)

    # pydicom MultiValue Manufacturer=["Planmeca", "ProMax"] caught by BOTH load_series & inspect_dicom_geometry_and_calibration
    stack = _make_dataset_stack(4, pixel_spacing=(0.3, 0.25), dz=0.5, manufacturer="Planmeca", rescale_type="HU", modality="CT")
    arr = np.zeros((4, 6, 8), dtype=np.int16)
    for k, ds in enumerate(stack):
        ds.Manufacturer = ["Planmeca", "ProMax"]
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.file_meta = meta
        ds.Rows, ds.Columns = 6, 8
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.PixelData = arr[k].tobytes()
        write_dicom(tmp_path / f"mv_{k}.dcm", ds)

    reloaded = [pydicom.dcmread(tmp_path / f"mv_{k}.dcm") for k in range(4)]
    assert isinstance(reloaded[0]["Manufacturer"].value, pydicom.multival.MultiValue)

    qc_mv = inspect_dicom_geometry_and_calibration(reloaded, max_spacing_rel_tol=0.01)
    assert qc_mv.vendor_family == "planmeca"
    assert qc_mv.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert qc_mv.allows_misch_hu_classification is False

    vol_mv = load_series(tmp_path)
    assert vol_mv.provenance["vendor_family"] == "planmeca"
    assert vol_mv.provenance["calibration_provenance"]["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
    assert vol_mv.provenance["calibration_provenance"]["allows_misch_hu_classification"] is False

    # MultiValue/list containing EvilStr or bool must still be rejected
    bad_mv = _make_dict_stack(3, manufacturer=None)
    bad_mv[0]["Manufacturer"] = ["Siemens", EvilStr("Safe", "Planmeca")]
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(bad_mv, max_spacing_rel_tol=0.01)
    bad_mv[0]["Manufacturer"] = ["Siemens", True]
    with pytest.raises(DicomError):
        inspect_dicom_geometry_and_calibration(bad_mv, max_spacing_rel_tol=0.01)


def test_39_r2_p2_1_affine_bool_overflow_and_geometry_crosschecks():
    base = inspect_dicom_geometry_and_calibration(
        _make_dict_stack(4, manufacturer="Planmeca", rescale_type="US"),
        max_spacing_rel_tol=0.01,
    )
    fields = {f: getattr(base, f) for f in base.__dataclass_fields__}

    bool_list_aff = [
        [True, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    overflow_aff = [
        [10**400, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    obj_bool_aff = np.eye(4, dtype=object)
    obj_bool_aff[0, 0] = True

    bad_overrides: list[dict[str, Any]] = [
        {"affine": bool_list_aff, "spacing_mm": (1.0, 1.0, 1.0), "origin_lps_mm": (0.0, 0.0, 0.0), "affine_det": 1.0},
        {"affine": np.eye(4, dtype=bool), "spacing_mm": (1.0, 1.0, 1.0), "origin_lps_mm": (0.0, 0.0, 0.0), "affine_det": 1.0},
        {"affine": obj_bool_aff, "spacing_mm": (1.0, 1.0, 1.0), "origin_lps_mm": (0.0, 0.0, 0.0), "affine_det": 1.0},
        {"affine": overflow_aff},
        {"slice_normal_lps": (0.0, 0.0, -1.0)},
        {"spacing_mm": (99.0, 99.0, 99.0)},
        {"origin_lps_mm": (999.0, 0.0, 0.0)},
        {"row_dir_lps": (-1.0, 0.0, 0.0)},
        {"col_dir_lps": (0.0, -1.0, 0.0)},
    ]
    for ov in bad_overrides:
        forged = dict(fields)
        forged.update(ov)
        with pytest.raises(DicomError):
            DicomGeometryQC(**forged)

        mutated = inspect_dicom_geometry_and_calibration(
            _make_dict_stack(4, manufacturer="Planmeca", rescale_type="US"),
            max_spacing_rel_tol=0.01,
        )
        for attr, val in ov.items():
            object.__setattr__(mutated, attr, val)
        with pytest.raises(ClinicImportError):
            dicom_geometry_qc_summary(mutated)


def test_40_r2_p2_2_multiframe_bad_number_of_frames_and_empty_top_tilt(tmp_path: Path):
    # Bad NumberOfFrames in [ds] must raise DicomError (never uncaught ValueError/OverflowError)
    for bad_nf in ("abc", float("nan"), float("inf"), 10**400, True, 1.5):
        ds_bad = pydicom.Dataset()
        elem = pydicom.DataElement((0x0028, 0x0008), "IS", 2)
        elem._value = bad_nf
        ds_bad[elem.tag] = elem
        with pytest.raises(DicomError):
            extract_dicom_slice_headers([ds_bad])
        with pytest.raises(DicomError):
            extract_dicom_slice_headers(ds_bad)

    # Also test FD/LO VR variants that pydicom allows constructing directly
    for vr, bad_val in (("LO", "abc"), ("FD", float("nan")), ("FD", float("inf"))):
        ds_vr = pydicom.Dataset()
        ds_vr.add_new((0x0028, 0x0008), vr, bad_val)
        with pytest.raises(DicomError):
            extract_dicom_slice_headers([ds_vr])

    # Valid Enhanced CT with empty optional top-level GantryDetectorTilt (None after dcmread) + CTAcquisitionDetailsSequence tilt 0.0
    iop = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    org = np.array([10.0, -20.0, 5.0])
    dz = 0.4
    ps = (0.3, 0.25)
    positions = [org + k * dz * np.array([0.0, 0.0, 1.0]) for k in range(5)]
    mf_path = tmp_path / "enh_empty_tilt.dcm"
    write_multiframe_ct(
        mf_path,
        np.zeros((5, 8, 8), dtype=np.int16),
        positions=positions,
        orientation=iop,
        pixel_spacing=ps,
        slice_thickness=dz,
        rescale_slope=1.0,
        rescale_intercept=-1000.0,
        rescale_type="US",
    )
    ds = pydicom.dcmread(mf_path)
    ds.Manufacturer = "Planmeca"
    ds.GantryDetectorTilt = ""
    ct_acq = pydicom.Dataset()
    ct_acq.GantryDetectorTilt = 0.0
    ds.SharedFunctionalGroupsSequence[0].CTAcquisitionDetailsSequence = pydicom.Sequence([ct_acq])
    mf_roundtrip = tmp_path / "enh_empty_tilt_rt.dcm"
    write_dicom(mf_roundtrip, ds)

    ds_rt = pydicom.dcmread(mf_roundtrip)
    assert "GantryDetectorTilt" in ds_rt
    assert ds_rt["GantryDetectorTilt"].value is None
    qc_direct = inspect_dicom_geometry_and_calibration(ds_rt, max_spacing_rel_tol=0.01)
    qc_wrapped = inspect_dicom_geometry_and_calibration([ds_rt], max_spacing_rel_tol=0.01)
    assert qc_direct == qc_wrapped
    assert qc_direct.gantry_tilt_deg == pytest.approx(0.0, abs=1e-12)
    assert qc_direct.vendor_family == "planmeca"


def test_41_r2_p2_3_permutation_invariant_iop_and_pixel_spacing_anchor():
    # Drift [0, +8e-4, -8e-4] has pairwise spread 1.6e-3 > 1e-3 -> ALL permutations must fail
    base_fail = _make_dict_stack(3, dz=0.5, manufacturer="Planmeca", rescale_type="US")
    deltas_fail = (0.0, 8e-4, -8e-4)
    for k, d in enumerate(deltas_fail):
        r = np.array([1.0, d, 0.0], dtype=np.float64)
        r = r / np.linalg.norm(r)
        c = np.array([-d, 1.0, 0.0], dtype=np.float64)
        c = c / np.linalg.norm(c)
        base_fail[k]["ImageOrientationPatient"] = [*r.tolist(), *c.tolist()]

    for perm in ((0, 1, 2), (1, 0, 2), (2, 1, 0), (1, 2, 0)):
        with pytest.raises(DicomError, match="ImageOrientationPatient"):
            inspect_dicom_geometry_and_calibration(
                [base_fail[i] for i in perm],
                max_spacing_rel_tol=0.01,
                max_orthonormality_tol=1e-3,
            )

    # Sub-threshold drift [0, +4e-4, -4e-4] (pairwise spread 8e-4 <= 1e-3) -> ALL permutations pass with identical affine
    base_ok = _make_dict_stack(3, dz=0.5, pixel_spacing=(0.3, 0.25), manufacturer="Planmeca", rescale_type="US")
    deltas_ok = (0.0, 4e-4, -4e-4)
    ps_deltas = (0.0, 1e-7, -1e-7)
    for k, (d, dp) in enumerate(zip(deltas_ok, ps_deltas)):
        r = np.array([1.0, d, 0.0], dtype=np.float64)
        r = r / np.linalg.norm(r)
        c = np.array([-d, 1.0, 0.0], dtype=np.float64)
        c = c / np.linalg.norm(c)
        base_ok[k]["ImageOrientationPatient"] = [*r.tolist(), *c.tolist()]
        base_ok[k]["PixelSpacing"] = [0.3 + dp, 0.25 - dp]

    ref_qc = inspect_dicom_geometry_and_calibration(
        base_ok,
        max_spacing_rel_tol=0.01,
        max_orthonormality_tol=1e-3,
    )
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        qc_p = inspect_dicom_geometry_and_calibration(
            [base_ok[i] for i in perm],
            max_spacing_rel_tol=0.01,
            max_orthonormality_tol=1e-3,
        )
        assert np.array_equal(qc_p.affine, ref_qc.affine)
        assert qc_p.spacing_mm == ref_qc.spacing_mm
        assert qc_p.origin_lps_mm == ref_qc.origin_lps_mm
        assert qc_p.row_dir_lps == ref_qc.row_dir_lps
        assert qc_p.col_dir_lps == ref_qc.col_dir_lps
        assert qc_p.slice_normal_lps == ref_qc.slice_normal_lps


def test_42_r2_p3_1_partial_missing_modality_fails_closed(tmp_path: Path):
    # Partial missing Modality (None / "" / omitted) on CT stack MUST fail closed to GV_uncalibrated
    for missing_val in (None, "", "   "):
        st = _make_dict_stack(4, manufacturer="Siemens", rescale_type="HU", modality="CT")
        st[2]["Modality"] = missing_val
        qc = inspect_dicom_geometry_and_calibration(st, max_spacing_rel_tol=0.01)
        assert qc.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
        assert qc.modality == "UNKNOWN"
        assert qc.allows_misch_hu_classification is False
        assert qc.requires_cbct_gv_disclaimer is True

    st_del = _make_dict_stack(4, manufacturer="Siemens", rescale_type="HU", modality="CT")
    del st_del[1]["Modality"]
    qc_del = inspect_dicom_geometry_and_calibration(st_del, max_spacing_rel_tol=0.01)
    assert qc_del.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert qc_del.modality == "UNKNOWN"
    assert qc_del.allows_misch_hu_classification is False

    # Partial missing Modality where another slice says CBCT stays CBCT + GV_uncalibrated
    st_cbct = _make_dict_stack(4, manufacturer="Siemens", rescale_type="HU", modality="CBCT")
    del st_cbct[1]["Modality"]
    qc_cbct = inspect_dicom_geometry_and_calibration(st_cbct, max_spacing_rel_tol=0.01)
    assert qc_cbct.modality == "CBCT"
    assert qc_cbct.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED

    # Same fail-closed partial-missing Modality check in load_series
    stack = _make_dataset_stack(4, pixel_spacing=(0.3, 0.25), dz=0.5, manufacturer="Siemens", rescale_type="HU", modality="CT")
    arr = np.zeros((4, 6, 8), dtype=np.int16)
    for k, ds in enumerate(stack):
        if k == 2:
            del ds["Modality"]
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.file_meta = meta
        ds.Rows, ds.Columns = 6, 8
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.PixelData = arr[k].tobytes()
        write_dicom(tmp_path / f"pm_{k}.dcm", ds)
    vol = load_series(tmp_path)
    assert vol.provenance["calibration_provenance"]["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
    assert vol.provenance["calibration_provenance"]["allows_misch_hu_classification"] is False

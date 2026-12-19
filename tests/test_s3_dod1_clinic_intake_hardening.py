"""Adversarial unit tests for S3-DOD1 clinic CBCT DICOM & IOS mesh preflight/auto-repair."""
from __future__ import annotations

import ast
import json
import math
import os
import stat
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import ivn.clinic_intake_hardening as cih
from ivn.clinic_intake_hardening import (
    CbctSeriesCandidate,
    CbctSeriesPreflightReport,
    ClinicIntakeError,
    DicomSliceHeader,
    IosPreflightReport,
    audit_cbct_dicom_series,
    hash_series_uid,
    list_cbct_series_candidates,
    preflight_and_repair_ios_mesh,
    read_dicom_bytes_safe,
    slice_header_from_pydicom,
)


def _rotation_matrix_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    a, b, c = (math.radians(x) for x in (yaw_deg, pitch_deg, roll_deg))
    rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(c), -math.sin(c)], [0.0, math.sin(c), math.cos(c)]])
    return rz @ ry @ rx


_AUTO = object()


def _make_slice_dict(
    idx: int,
    z_mm: float,
    *,
    instance_number: Any = _AUTO,
    iop: Tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    pixel_spacing: Tuple[float, float] = (0.3, 0.3),
    slice_thickness: float | None = 0.3,
    rows: int = 512,
    cols: int = 512,
    modality: str = "CBCT",
    manufacturer: str = "Vatech",
    rescale_slope: float | None = 1.0,
    rescale_intercept: float | None = -1000.0,
    gantry_tilt_deg: float | None = 0.0,
    series_uid_hash: str | None = None,
    origin_xy: Tuple[float, float] = (-75.0, -75.0),
) -> Dict[str, Any]:
    return {
        "instance_number": (idx + 1) if instance_number is _AUTO else instance_number,
        "image_position_patient_mm": (origin_xy[0], origin_xy[1], z_mm),
        "image_orientation_patient": iop,
        "pixel_spacing_mm": pixel_spacing,
        "slice_thickness_mm": slice_thickness,
        "rows": rows,
        "cols": cols,
        "modality": modality,
        "manufacturer": manufacturer,
        "rescale_slope": rescale_slope,
        "rescale_intercept": rescale_intercept,
        "gantry_tilt_deg": gantry_tilt_deg,
        "series_uid_hash": series_uid_hash,
    }


def _make_box_mesh(
    sx: float = 60.0,
    sy: float = 40.0,
    sz: float = 30.0,
    *,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    invert: bool = False,
    drop_bottom: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    ox, oy, oz = origin
    verts = np.array(
        [
            [ox, oy, oz],
            [ox + sx, oy, oz],
            [ox + sx, oy + sy, oz],
            [ox, oy + sy, oz],
            [ox, oy, oz + sz],
            [ox + sx, oy, oz + sz],
            [ox + sx, oy + sy, oz + sz],
            [ox, oy + sy, oz + sz],
        ],
        dtype=np.float64,
    )
    bottom = [[0, 2, 1], [0, 3, 2]]
    rest = [
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [1, 2, 6], [1, 6, 5],  # +X
        [2, 3, 7], [2, 7, 6],  # +Y
        [3, 0, 4], [3, 4, 7],  # -X
    ]
    faces = np.array(rest if drop_bottom else (bottom + rest), dtype=np.int64)
    if invert:
        faces = faces[:, [0, 2, 1]].copy()
    return verts, faces


def _append_fragment(
    verts: np.ndarray, faces: np.ndarray, tri_pts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    base = len(verts)
    new_v = np.vstack([verts, tri_pts])
    new_f = np.vstack([faces, np.array([[base, base + 1, base + 2]], dtype=np.int64)])
    return new_v, new_f


# ---------------------------------------------------------------------------
# 1. Static hygiene, Python 3.9 AST, zero Qt/VTK/network, zero bare except:pass
# ---------------------------------------------------------------------------
def test_module_static_hygiene_and_py39_ast() -> None:
    mod_path = Path(cih.__file__).resolve()
    source = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=mod_path.name, feature_version=(3, 9))

    forbidden_tops = {
        "PyQt5", "PyQt6", "PySide2", "PySide6", "qt", "qtpy",
        "vtk", "vtkmodules", "slicer", "ctk",
        "urllib", "http", "socket", "requests", "httpx", "ssl", "ftplib", "smtplib",
        "pydicom",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top not in forbidden_tops, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            assert top not in forbidden_tops, f"Forbidden import-from: {node.module}"
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "Bare except forbidden"
            is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_only_pass, "except ...: pass forbidden"


# ---------------------------------------------------------------------------
# 2. CBCT DICOM series geometry, ordering, calibration, zero-PHI, SE(3)
# ---------------------------------------------------------------------------
def test_cbct_series_clean_and_json_serializable() -> None:
    uid_hash = hash_series_uid("1.2.840.113619.2.55.3.604688119.969.1234567890.42")
    slices = [_make_slice_dict(i, z_mm=i * 0.3, series_uid_hash=uid_hash) for i in range(6)]
    report = audit_cbct_dicom_series(slices)
    assert isinstance(report, CbctSeriesPreflightReport)
    assert report.n_slices == 6
    assert report.sorted_indices == (0, 1, 2, 3, 4, 5)
    assert not report.was_reordered
    assert not report.was_reversed
    assert np.allclose(report.spacing_mm, (0.3, 0.3, 0.3), atol=1e-12)
    assert math.isclose(report.anisotropy_ratio, 1.0, abs_tol=1e-12)
    assert report.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"
    assert report.hu_calibrated is False
    assert report.f06_block_quantitative_hu is True
    assert report.requires_phantom_verification is True
    assert report.phi_free is True
    assert report.review_status == "draft_ai"
    assert report.requires_doctor_confirmation is True
    assert report.series_uid_hash == uid_hash
    dumped = json.dumps(report.to_dict(), allow_nan=False, ensure_ascii=False)
    assert "1.2.840" not in dumped
    assert "CBCT_LPS" in dumped


def test_cbct_reorders_by_projected_z_ignoring_misleading_instance_number() -> None:
    # Scrambled physical Z with intentionally inverted/wrong InstanceNumber values.
    zs = [1.2, 0.0, 0.9, 0.3, 0.6]
    insts = [1, 2, 3, 4, 5]  # completely disagrees with physical Z
    slices = [_make_slice_dict(i, z_mm=z, instance_number=inst) for i, (z, inst) in enumerate(zip(zs, insts))]
    report = audit_cbct_dicom_series(slices)
    assert report.sorted_indices == (1, 3, 4, 2, 0)
    assert report.was_reordered is True
    assert report.was_reversed is False
    assert "SLICES_REORDERED_BY_PROJECTED_Z" in report.warnings
    assert "INSTANCE_NUMBER_ORDER_MISMATCH" in report.warnings
    assert np.allclose(report.origin_lps_mm, (-75.0, -75.0, 0.0))
    assert np.allclose(report.spacing_mm, (0.3, 0.3, 0.3))


def test_cbct_reversed_and_missing_instance_numbers() -> None:
    slices = [
        _make_slice_dict(i, z_mm=(4 - i) * 0.5, instance_number=None, slice_thickness=0.5)
        for i in range(5)
    ]
    report = audit_cbct_dicom_series(slices)
    assert report.sorted_indices == (4, 3, 2, 1, 0)
    assert report.was_reordered is True
    assert report.was_reversed is True
    assert "INSTANCE_NUMBER_NON_UNIQUE_OR_MISSING" in report.warnings
    assert "SLICE_THICKNESS_SPACING_MISMATCH" not in report.warnings

    # Duplicate InstanceNumber also warns and still sorts strictly by IPP projection
    dup_inst = [
        _make_slice_dict(i, z_mm=z, instance_number=1, slice_thickness=0.5)
        for i, z in enumerate([1.0, 0.0, 0.5])
    ]
    rep_dup = audit_cbct_dicom_series(dup_inst)
    assert rep_dup.sorted_indices == (1, 2, 0)
    assert "INSTANCE_NUMBER_NON_UNIQUE_OR_MISSING" in rep_dup.warnings


@pytest.mark.parametrize("dup_z", [0.0, 0.0005, 0.00099])
def test_cbct_rejects_duplicate_slice_position(dup_z: float) -> None:
    slices = [
        _make_slice_dict(0, 0.0),
        _make_slice_dict(1, 0.5),
        _make_slice_dict(2, 0.5 + dup_z),
        _make_slice_dict(3, 1.0),
    ]
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(slices)
    assert exc.value.reason_code == "DUPLICATE_SLICE_POSITION"


def test_cbct_rejects_missing_slice_gap_and_accepts_boundary() -> None:
    gapped = [_make_slice_dict(i, z) for i, z in enumerate([0.0, 0.5, 1.0, 2.0])]
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(gapped)
    assert exc.value.reason_code == "MISSING_SLICE_GAP"

    just_over = [_make_slice_dict(i, z) for i, z in enumerate([0.0, 0.5, 1.0, 1.63])]
    with pytest.raises(ClinicIntakeError) as exc2:
        audit_cbct_dicom_series(just_over)
    assert exc2.value.reason_code == "MISSING_SLICE_GAP"

    at_boundary = [_make_slice_dict(i, z) for i, z in enumerate([0.0, 0.5, 1.0, 1.625])]
    report = audit_cbct_dicom_series(at_boundary)
    assert math.isclose(report.max_gap_ratio, 1.25, abs_tol=1e-12)
    assert "MINOR_SPACING_JITTER_WARNING" in report.warnings


def test_cbct_rejects_tight_non_uniform_step() -> None:
    slices = [_make_slice_dict(i, z) for i, z in enumerate([0.0, 0.5, 1.0, 1.5, 1.65])]
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(slices)
    assert exc.value.reason_code == "NON_UNIFORM_SLICE_SPACING"


def test_cbct_anisotropic_warning_threshold() -> None:
    aniso = [_make_slice_dict(i, i * 0.6, pixel_spacing=(0.2, 0.2)) for i in range(4)]
    rep = audit_cbct_dicom_series(aniso)
    assert math.isclose(rep.anisotropy_ratio, 3.0, abs_tol=1e-12)
    assert "ANISOTROPIC_SPACING_WARNING" in rep.warnings

    borderline = [_make_slice_dict(i, i * 0.5, pixel_spacing=(0.2, 0.2)) for i in range(4)]
    rep2 = audit_cbct_dicom_series(borderline)
    assert math.isclose(rep2.anisotropy_ratio, 2.5, abs_tol=1e-12)
    assert "ANISOTROPIC_SPACING_WARNING" not in rep2.warnings


@pytest.mark.parametrize("tilt", [1.01, -1.5, 12.0, -30.0])
def test_cbct_rejects_gantry_tilt(tilt: float) -> None:
    slices = [_make_slice_dict(i, i * 0.5, gantry_tilt_deg=tilt) for i in range(4)]
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(slices)
    assert exc.value.reason_code == "GANTRY_TILT_UNSUPPORTED"


def test_cbct_allows_small_gantry_tilt_and_rejects_implicit_shear() -> None:
    ok_slices = [_make_slice_dict(i, i * 0.5, gantry_tilt_deg=0.8) for i in range(4)]
    rep = audit_cbct_dicom_series(ok_slices)
    assert math.isclose(rep.gantry_tilt_deg, 0.8, abs_tol=1e-12)

    sheared = [
        _make_slice_dict(i, i * 0.5, origin_xy=(-75.0 + i * 0.05, -75.0))
        for i in range(4)
    ]
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(sheared)
    assert exc.value.reason_code == "GANTRY_TILT_UNSUPPORTED"


@pytest.mark.parametrize(
    "bad_iop",
    [
        (1.0, 0.0, 0.0, 0.01, 1.0, 0.0),      # non-orthogonal
        (1.01, 0.0, 0.0, 0.0, 1.0, 0.0),      # non-unit row
        (1.0, 0.0, 0.0, 0.0, 0.99, 0.0),      # non-unit col
        (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),       # collinear
        (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),       # zero row
    ],
)
def test_cbct_rejects_invalid_iop(bad_iop: Tuple[float, ...]) -> None:
    slices = [_make_slice_dict(i, i * 0.5, iop=bad_iop) for i in range(4)]
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(slices)
    assert exc.value.reason_code == "INVALID_IOP"


def test_cbct_rejects_inconsistent_slice_geometry() -> None:
    # Mixed rows
    s_rows = [_make_slice_dict(i, i * 0.5) for i in range(3)]
    s_rows[2]["rows"] = 256
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(s_rows)
    assert exc.value.reason_code == "INCONSISTENT_SLICE_GEOMETRY"

    # Mixed PixelSpacing
    s_ps = [_make_slice_dict(i, i * 0.5) for i in range(3)]
    s_ps[1]["pixel_spacing_mm"] = (0.4, 0.4)
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(s_ps)
    assert exc.value.reason_code == "INCONSISTENT_SLICE_GEOMETRY"

    # Mixed IOP
    s_iop = [_make_slice_dict(i, i * 0.5) for i in range(3)]
    s_iop[1]["image_orientation_patient"] = (0.0, 1.0, 0.0, -1.0, 0.0, 0.0)
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(s_iop)
    assert exc.value.reason_code == "INCONSISTENT_SLICE_GEOMETRY"

    # Mixed series_uid_hash
    s_uid = [_make_slice_dict(i, i * 0.5, series_uid_hash=f"series_{i}") for i in range(3)]
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(s_uid)
    assert exc.value.reason_code == "INCONSISTENT_SLICE_GEOMETRY"

    # Mixed modality
    s_mod = [_make_slice_dict(i, i * 0.5, modality="CT") for i in range(3)]
    s_mod[2]["modality"] = "CBCT"
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(s_mod)
    assert exc.value.reason_code == "INCONSISTENT_SLICE_GEOMETRY"


@pytest.mark.parametrize(
    "mfr",
    [
        "Vatech",
        "Vatech Co., Ltd.",
        "Planmeca Oy",
        "Carestream Dental",
        "J. Morita Mfg. Corp.",
        "NewTom / QR s.r.l.",
        "Dentsply Sirona",
        "KaVo Dental",
        "Acteon",
        "MyRay",
        "HDX",
        "HDX WILL",
        "PointNix",
        "Genoray",
        "V\u0430tech",         # Cyrillic 'а' homoglyph
        "P\u043eintN\u0456x",  # Cyrillic 'о', 'і' homoglyphs
        "S\u0456emens",        # Cyrillic 'і' non-ASCII spoof
        "",                    # empty manufacturer
    ],
)
def test_f06_locks_all_dental_cbct_and_unverified_vendors_even_when_modality_ct(mfr: str) -> None:
    slices = [
        _make_slice_dict(
            i,
            i * 0.5,
            modality="CT",
            manufacturer=mfr,
            rescale_slope=1.0,
            rescale_intercept=-1024.0,
        )
        for i in range(3)
    ]
    report = audit_cbct_dicom_series(slices)
    assert report.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"
    assert report.hu_calibrated is False
    assert report.f06_block_quantitative_hu is True
    assert report.requires_phantom_verification is True


@pytest.mark.parametrize("modality", ["CBCT", "DX", "PX", "CR", "MR", "Cone Beam CT"])
def test_f06_locks_non_ct_modalities_even_for_siemens(modality: str) -> None:
    slices = [
        _make_slice_dict(
            i,
            i * 0.5,
            modality=modality,
            manufacturer="Siemens Healthineers",
            rescale_slope=1.0,
            rescale_intercept=-1024.0,
        )
        for i in range(3)
    ]
    report = audit_cbct_dicom_series(slices)
    assert report.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"
    assert report.hu_calibrated is False
    assert report.f06_block_quantitative_hu is True


def test_f06_medical_ct_candidate_rules_and_mixed_slice_downgrade() -> None:
    ct_slices = [
        _make_slice_dict(
            i,
            i * 0.5,
            modality="CT",
            manufacturer="Siemens Healthineers",
            rescale_slope=1.0,
            rescale_intercept=-1024.0,
        )
        for i in range(3)
    ]
    rep = audit_cbct_dicom_series(ct_slices)
    assert rep.intensity_calibration_status == "CALIBRATED_MEDICAL_CT_CANDIDATE"
    assert rep.hu_calibrated is False
    assert rep.f06_block_quantitative_hu is True
    assert rep.requires_phantom_verification is True
    assert "PHANTOM_VERIFICATION_REQUIRED" in rep.warnings

    # Intercept > -500 downgrades to UNVERIFIED_CBCT_GRAYSCALE
    bad_icpt = [dict(s, rescale_intercept=-400.0) for s in ct_slices]
    assert audit_cbct_dicom_series(bad_icpt).intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"

    # Missing rescale tag on one slice downgrades
    missing_r = [dict(s) for s in ct_slices]
    missing_r[1]["rescale_slope"] = None
    rep_miss = audit_cbct_dicom_series(missing_r)
    assert rep_miss.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"
    assert "MISSING_RESCALE_TAGS" in rep_miss.warnings

    # One Vatech slice mixed into Siemens CT downgrades the entire series
    mixed_cbct = [dict(s) for s in ct_slices]
    mixed_cbct[2]["manufacturer"] = "Vatech"
    assert audit_cbct_dicom_series(mixed_cbct).intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"

    # Non-positive RescaleSlope fails closed
    bad_slope = [dict(s, rescale_slope=0.0) for s in ct_slices]
    with pytest.raises(ClinicIntakeError) as exc:
        audit_cbct_dicom_series(bad_slope)
    assert exc.value.reason_code == "INVALID_RESCALE"


def test_zero_phi_rejection_and_zero_echo() -> None:
    secret_name = "Nguyễn Văn An"
    secret_path = os.path.join("secret_clinic", "Nguyen_Van_An_1990.dcm")
    forbidden_cases = [
        ("PatientName", secret_name),
        ("patient_name", secret_name),
        ("PatientID", "BN-99998888"),
        ("patient_id", "123456789"),
        ("PatientBirthDate", "19900101"),
        ("dob", "1990-01-01"),
        ("AccessionNumber", "ACC-445566"),
        ("accession_number", "ACC-445566"),
        ("StudyDate", "20261219"),
        ("study_date", "2026-12-19"),
        ("SeriesInstanceUID", "1.2.840.113619.2.55.123456"),
        ("file_path", secret_path),
        ("filename", "bn_nguyen.dcm"),
    ]
    for bad_key, bad_val in forbidden_cases:
        s0 = _make_slice_dict(0, 0.0)
        s1 = _make_slice_dict(1, 0.5)
        s0[bad_key] = bad_val
        with pytest.raises(ClinicIntakeError) as exc:
            audit_cbct_dicom_series([s0, s1])
        msg = str(exc.value)
        assert exc.value.reason_code == "PHI_FIELD_REJECTED"
        assert secret_name not in msg
        assert secret_path not in msg
        assert bad_val not in msg
        assert bad_key not in msg

    # Raw dotted UID in series_uid_hash is rejected with zero echo
    raw_uid = "1.2.840.113619.2.55.3.1234567890"
    s0 = _make_slice_dict(0, 0.0, series_uid_hash=raw_uid)
    s1 = _make_slice_dict(1, 0.5, series_uid_hash=raw_uid)
    with pytest.raises(ClinicIntakeError) as exc_uid:
        audit_cbct_dicom_series([s0, s1])
    assert exc_uid.value.reason_code == "PHI_FIELD_REJECTED"
    assert raw_uid not in str(exc_uid.value)

    # Person name hidden in manufacturer is rejected with zero echo
    s0 = _make_slice_dict(0, 0.0, manufacturer=secret_name)
    s1 = _make_slice_dict(1, 0.5, manufacturer=secret_name)
    with pytest.raises(ClinicIntakeError) as exc_mfr:
        audit_cbct_dicom_series([s0, s1])
    assert exc_mfr.value.reason_code == "PHI_FIELD_REJECTED"
    assert secret_name not in str(exc_mfr.value)

    # Bool / subclass spoofing / insufficient slices
    s_bool = _make_slice_dict(0, 0.0)
    s_bool["rows"] = True
    with pytest.raises(ClinicIntakeError) as exc_bool:
        audit_cbct_dicom_series([s_bool, _make_slice_dict(1, 0.5)])
    assert exc_bool.value.reason_code == "INVALID_SLICE_HEADER"

    class EvilDict(dict):
        pass

    with pytest.raises(ClinicIntakeError) as exc_evil:
        audit_cbct_dicom_series([EvilDict(_make_slice_dict(0, 0.0)), _make_slice_dict(1, 0.5)])
    assert exc_evil.value.reason_code == "INVALID_SLICE_HEADER"

    with pytest.raises(ClinicIntakeError) as exc_one:
        audit_cbct_dicom_series([_make_slice_dict(0, 0.0)])
    assert exc_one.value.reason_code == "INSUFFICIENT_SLICES"

    # Tampered DicomSliceHeader via object.__setattr__
    hdr = slice_header_from_pydicom(
        {
            "PatientName": secret_name,
            "PatientID": "BN987654321",
            "PatientBirthDate": "19850505",
            "AccessionNumber": "ACC123",
            "StudyDate": "20261201",
            "SeriesInstanceUID": raw_uid,
            "InstanceNumber": 1,
            "ImagePositionPatient": [0.0, 0.0, 0.0],
            "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "PixelSpacing": [0.25, 0.25],
            "SliceThickness": 0.25,
            "Rows": 512,
            "Columns": 512,
            "Modality": "CBCT",
            "Manufacturer": "Planmeca Oy",
            "RescaleSlope": 1.0,
            "RescaleIntercept": -1000.0,
            "GantryDetectorTilt": 0.0,
        },
        series_uid_salt=b"clinic-salt-2026",
    )
    assert isinstance(hdr, DicomSliceHeader)
    assert hdr.series_uid_hash == hash_series_uid(raw_uid, salt=b"clinic-salt-2026")
    assert secret_name not in repr(hdr)
    assert raw_uid not in repr(hdr)
    object.__setattr__(hdr, "extra_phi", secret_name)
    with pytest.raises(ClinicIntakeError) as exc_tamper:
        audit_cbct_dicom_series([hdr, _make_slice_dict(1, 0.25)])
    assert exc_tamper.value.reason_code == "PHI_FIELD_REJECTED"
    assert secret_name not in str(exc_tamper.value)


def test_cbct_se3_invariance() -> None:
    rot = _rotation_matrix_zyx(37.0, -23.0, 14.0)
    trans = np.array([123.4, -456.7, 789.0], dtype=np.float64)
    base_row = np.array([1.0, 0.0, 0.0])
    base_col = np.array([0.0, 1.0, 0.0])
    base_n = np.array([0.0, 0.0, 1.0])

    base_slices = [_make_slice_dict(i, i * 0.4, pixel_spacing=(0.25, 0.35)) for i in range(5)]
    base_rep = audit_cbct_dicom_series(base_slices)

    # Permute order AND apply rigid SE(3) transform.
    perm = [3, 0, 4, 2, 1]
    r_row = rot @ base_row
    r_col = rot @ base_col
    r_iop = tuple(float(v) for v in np.concatenate([r_row, r_col]))
    rot_slices = []
    for i in perm:
        ipp0 = np.array(base_slices[i]["image_position_patient_mm"], dtype=np.float64)
        ipp1 = rot @ ipp0 + trans
        s = dict(base_slices[i])
        s["image_position_patient_mm"] = tuple(float(v) for v in ipp1)
        s["image_orientation_patient"] = r_iop
        rot_slices.append(s)

    rot_rep = audit_cbct_dicom_series(rot_slices)
    assert np.allclose(rot_rep.spacing_mm, base_rep.spacing_mm, atol=1e-11)
    assert math.isclose(rot_rep.anisotropy_ratio, base_rep.anisotropy_ratio, abs_tol=1e-11)
    assert math.isclose(rot_rep.max_gap_ratio, base_rep.max_gap_ratio, abs_tol=1e-11)
    assert math.isclose(rot_rep.max_shear_cos, base_rep.max_shear_cos, abs_tol=1e-11)
    assert np.allclose(rot_rep.slice_normal_lps, rot @ base_n, atol=1e-11)
    assert np.allclose(
        rot_rep.origin_lps_mm,
        rot @ np.array(base_rep.origin_lps_mm) + trans,
        atol=1e-10,
    )
    assert rot_rep.intensity_calibration_status == base_rep.intensity_calibration_status


# ---------------------------------------------------------------------------
# 3. Safe non-ASCII path loader (read_dicom_bytes_safe)
# ---------------------------------------------------------------------------
def test_read_dicom_bytes_safe_vietnamese_nfc_and_nfd(tmp_path: Path) -> None:
    payload = b"\x00" * 128 + b"DICM" + b"test-payload-vn"
    for form in ("NFC", "NFD"):
        folder_name = unicodedata.normalize(form, "Bệnh nhân Nguyễn Văn A")
        sub_name = unicodedata.normalize(form, "Ảnh CBCT Hàm Dưới")
        file_name = unicodedata.normalize(form, f"lát_{form}.dcm")
        target = tmp_path / folder_name / sub_name / file_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        assert read_dicom_bytes_safe(target) == payload
        assert read_dicom_bytes_safe(str(target)) == payload


def test_read_dicom_bytes_safe_rejects_symlinks_reparse_and_never_echoes_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_dir = tmp_path / "Bệnh nhân Trần Thị Bí Mật"
    secret_dir.mkdir()
    real_file = secret_dir / "cbct_secret.dcm"
    real_file.write_bytes(b"DICM_BYTES")

    # Symlink file
    sym_file = secret_dir / "link_secret.dcm"
    try:
        sym_file.symlink_to(real_file)
    except OSError:
        pytest.skip("Platform does not permit creating symlinks")

    with pytest.raises(ClinicIntakeError) as exc_sym:
        read_dicom_bytes_safe(sym_file)
    assert exc_sym.value.reason_code == "SYMLINK_OR_REPARSE_POINT_REJECTED"
    assert "Trần Thị Bí Mật" not in str(exc_sym.value)
    assert "link_secret" not in str(exc_sym.value)

    # Symlink parent directory
    sym_dir = tmp_path / "alias_parent"
    sym_dir.symlink_to(secret_dir, target_is_directory=True)
    with pytest.raises(ClinicIntakeError) as exc_dir:
        read_dicom_bytes_safe(sym_dir / "cbct_secret.dcm")
    assert exc_dir.value.reason_code == "SYMLINK_OR_REPARSE_POINT_REJECTED"
    assert "alias_parent" not in str(exc_dir.value)

    # Simulated Windows NTFS reparse point attribute
    orig_lstat = os.lstat

    class _FakeStat:
        def __init__(self, real_st: os.stat_result) -> None:
            self.st_mode = real_st.st_mode
            self.st_dev = real_st.st_dev
            self.st_ino = real_st.st_ino
            self.st_size = real_st.st_size
            self.st_file_attributes = 0x0400  # FILE_ATTRIBUTE_REPARSE_POINT

    def _patched_lstat(p: Any, *args: Any, **kwargs: Any) -> Any:
        st = orig_lstat(p, *args, **kwargs)
        if Path(p) == real_file:
            return _FakeStat(st)
        return st

    monkeypatch.setattr(os, "lstat", _patched_lstat)
    with pytest.raises(ClinicIntakeError) as exc_rep:
        read_dicom_bytes_safe(real_file)
    assert exc_rep.value.reason_code == "SYMLINK_OR_REPARSE_POINT_REJECTED"
    assert "Trần Thị Bí Mật" not in str(exc_rep.value)
    monkeypatch.setattr(os, "lstat", orig_lstat)

    # Directory, missing file, oversized, NUL byte, bytes path
    with pytest.raises(ClinicIntakeError) as exc_is_dir:
        read_dicom_bytes_safe(secret_dir)
    assert exc_is_dir.value.reason_code == "UNSAFE_PATH_REJECTED"
    assert "Trần Thị Bí Mật" not in str(exc_is_dir.value)

    missing = secret_dir / "khong_ton_tai_999.dcm"
    with pytest.raises(ClinicIntakeError) as exc_miss:
        read_dicom_bytes_safe(missing)
    assert exc_miss.value.reason_code == "FILE_NOT_FOUND"
    assert "khong_ton_tai_999" not in str(exc_miss.value)

    with pytest.raises(ClinicIntakeError) as exc_big:
        read_dicom_bytes_safe(real_file, max_bytes=4)
    assert exc_big.value.reason_code == "FILE_TOO_LARGE"

    with pytest.raises(ClinicIntakeError) as exc_nul:
        read_dicom_bytes_safe(str(real_file) + "\x00.dcm")
    assert exc_nul.value.reason_code == "UNSAFE_PATH_REJECTED"

    with pytest.raises(ClinicIntakeError) as exc_bytes:
        read_dicom_bytes_safe(b"some/path.dcm")  # type: ignore[arg-type]
    assert exc_bytes.value.reason_code == "UNSAFE_PATH_REJECTED"

    assert stat.S_ISREG(orig_lstat(real_file).st_mode)


# ---------------------------------------------------------------------------
# 4. IOS mesh preflight & non-destructive auto-repair
# ---------------------------------------------------------------------------
def test_ios_clean_closed_box_pass_and_non_mutation() -> None:
    verts, faces = _make_box_mesh(60.0, 40.0, 30.0)
    verts.setflags(write=False)
    faces.setflags(write=False)
    v_snap = verts.copy()
    f_snap = faces.copy()

    report, v_out, f_out = preflight_and_repair_ios_mesh(verts, faces)
    assert isinstance(report, IosPreflightReport)
    assert report.status == "PASS"
    assert report.phi_free is True
    assert report.review_status == "draft_ai"
    assert report.requires_doctor_confirmation is True
    assert report.is_watertight is True
    assert report.is_oriented is True
    assert report.winding_flipped is False
    assert report.self_intersection_count == 0
    assert report.n_boundary_loops == 0
    assert report.non_manifold_edges == 0
    assert math.isclose(report.surface_area_mm2, 10800.0, rel_tol=1e-12)
    assert math.isclose(report.signed_volume_mm3 or 0.0, 72000.0, rel_tol=1e-12)
    assert np.array_equal(verts, v_snap)
    assert np.array_equal(faces, f_snap)
    assert len(v_out) == 8 and len(f_out) == 12
    json.dumps(report.to_dict(), allow_nan=False, ensure_ascii=False)


def test_ios_removes_nonfinite_degenerate_and_small_stray_fragments() -> None:
    verts, faces = _make_box_mesh(60.0, 40.0, 30.0)
    # Add 1 NaN vertex, 1 Inf vertex, 1 orphan NaN vertex, 1 repeated-vertex tri, 1 collinear zero-area tri
    extra_v = np.array(
        [
            [np.nan, 0.0, 0.0],     # 8: NaN referenced
            [np.inf, 1.0, 2.0],     # 9: Inf referenced
            [np.nan, np.nan, 0.0],  # 10: NaN unreferenced
            [10.0, 0.0, 0.0],       # 11: collinear A
            [20.0, 0.0, 0.0],       # 12: collinear B
            [30.0, 0.0, 0.0],       # 13: collinear C
            # Stray cheek fragment 1 (area = 0.5 * 2 * 2 = 2.0 mm²)
            [120.0, 0.0, 0.0],      # 14
            [122.0, 0.0, 0.0],      # 15
            [120.0, 2.0, 0.0],      # 16
            # Stray tongue fragment 2 (area = 0.5 * 4 * 3 = 6.0 mm²)
            [-50.0, 0.0, 0.0],      # 17
            [-46.0, 0.0, 0.0],      # 18
            [-50.0, 3.0, 0.0],      # 19
        ],
        dtype=np.float64,
    )
    extra_f = np.array(
        [
            [8, 0, 1],    # non-finite
            [9, 1, 2],    # non-finite
            [0, 0, 1],    # repeated vertex
            [11, 12, 13], # zero-area collinear
            [14, 15, 16], # stray frag 1
            [17, 18, 19], # stray frag 2
        ],
        dtype=np.int64,
    )
    v_messy = np.vstack([verts, extra_v])
    f_messy = np.vstack([faces, extra_f])
    v_orig = v_messy.copy()
    f_orig = f_messy.copy()

    report, v_out, f_out = preflight_and_repair_ios_mesh(v_messy, f_messy)
    # Caller arrays untouched
    assert np.array_equal(v_messy, v_orig, equal_nan=True)
    assert np.array_equal(f_messy, f_orig)

    assert report.removed_nonfinite_vertices == 3
    assert report.removed_nonfinite_faces == 2
    assert report.removed_repeated_vertex_faces == 1
    assert report.removed_zero_area_faces == 1
    assert report.removed_degenerate_faces == 2
    assert report.n_components_initial == 3
    assert report.removed_fragments_count == 2
    expected_ratio = 8.0 / (10800.0 + 8.0)
    assert math.isclose(report.removed_area_ratio, expected_ratio, rel_tol=1e-12)
    assert np.all(np.isfinite(v_out))
    assert len(v_out) == 8 and len(f_out) == 12
    assert report.is_watertight is True
    assert report.self_intersection_count == 0
    assert report.status == "WARN"
    assert "STRAY_FRAGMENTS_REMOVED" in report.warnings
    assert "NONFINITE_ELEMENTS_REMOVED" in report.warnings
    assert "DEGENERATE_FACES_REMOVED" in report.warnings


def test_ios_split_arch_exceeding_removed_area_ratio_fails_closed() -> None:
    v1, f1 = _make_box_mesh(25.0, 25.0, 25.0, origin=(0.0, 0.0, 0.0))
    v2, f2 = _make_box_mesh(25.0, 25.0, 25.0, origin=(40.0, 0.0, 0.0))
    v = np.vstack([v1, v2])
    f = np.vstack([f1, f2 + len(v1)])

    with pytest.raises(ClinicIntakeError) as exc:
        preflight_and_repair_ios_mesh(v, f)
    assert exc.value.reason_code == "REMOVED_AREA_RATIO_EXCEEDED"


@pytest.mark.parametrize("scale", [0.001, 0.05, 0.15, 10.0, 1000.0])
def test_ios_extreme_unit_scale_fails_closed(scale: float) -> None:
    v, f = _make_box_mesh(60.0 * scale, 40.0 * scale, 30.0 * scale)
    with pytest.raises(ClinicIntakeError) as exc:
        preflight_and_repair_ios_mesh(v, f)
    assert exc.value.reason_code == "SUSPECT_UNIT_SCALE_NOT_MM"


def test_ios_inverted_closed_mesh_auto_flips_but_open_mesh_never_flips() -> None:
    v_inv, f_inv = _make_box_mesh(50.0, 40.0, 25.0, invert=True)
    rep_inv, _, f_out = preflight_and_repair_ios_mesh(v_inv, f_inv)
    assert rep_inv.winding_flipped is True
    assert rep_inv.is_watertight is True
    assert math.isclose(rep_inv.signed_volume_mm3 or 0.0, 50000.0, rel_tol=1e-12)
    assert "CLOSED_MESH_WINDING_FLIPPED" in rep_inv.warnings
    # Flipping is non-destructive (faces reversed relative to original)
    assert np.array_equal(f_out, f_inv[:, [0, 2, 1]])

    # Open arch shell (missing bottom face): 1 boundary loop, 4 boundary edges, NEVER flipped
    v_open, f_open = _make_box_mesh(50.0, 40.0, 25.0, drop_bottom=True, invert=True)
    rep_open, _, f_open_out = preflight_and_repair_ios_mesh(v_open, f_open)
    assert rep_open.is_watertight is False
    assert rep_open.winding_flipped is False
    assert rep_open.signed_volume_mm3 is None
    assert rep_open.n_boundary_loops == 1
    assert rep_open.n_boundary_edges == 4
    assert "OPEN_MESH_BOUNDARY_LOOPS" in rep_open.warnings
    assert rep_open.status == "WARN"
    assert np.array_equal(f_open_out, f_open)


def test_ios_detects_non_manifold_edge_and_self_intersection() -> None:
    # Add a fin sharing edge (0, 1) with 2 existing box faces -> non-manifold edge (3 faces share edge)
    v_box, f_box = _make_box_mesh(50.0, 40.0, 25.0)
    v_fin = np.vstack([v_box, np.array([[25.0, -15.0, -10.0]], dtype=np.float64)])
    f_fin = np.vstack([f_box, np.array([[0, 1, 8]], dtype=np.int64)])
    rep_nm, _, _ = preflight_and_repair_ios_mesh(v_fin, f_fin)
    assert rep_nm.non_manifold_edges == 1
    assert rep_nm.is_watertight is False
    assert rep_nm.winding_flipped is False
    assert "NON_MANIFOLD_EDGES_DETECTED" in rep_nm.warnings
    assert rep_nm.status == "WARN"

    # Self-intersection: fin starting on bottom-front edge (0,1) piercing through +Z top face (z=25)
    v_si = np.vstack([v_box, np.array([[25.0, 20.0, 35.0]], dtype=np.float64)])
    f_si = np.vstack([f_box, np.array([[0, 1, 8]], dtype=np.int64)])
    rep_si, _, _ = preflight_and_repair_ios_mesh(v_si, f_si)
    assert rep_si.self_intersection_count is not None and rep_si.self_intersection_count > 0
    assert "SELF_INTERSECTIONS_DETECTED" in rep_si.warnings
    assert rep_si.status == "WARN"

    # Skipping self-intersection check reports None (never fabricates 0!)
    rep_skip, _, _ = preflight_and_repair_ios_mesh(v_box, f_box, check_self_intersections=False)
    assert rep_skip.self_intersection_count is None
    assert "SELF_INTERSECTION_CHECK_SKIPPED" in rep_skip.warnings
    assert rep_skip.status == "WARN"


def test_ios_rejects_bad_inputs_and_empty_repaired_mesh() -> None:
    with pytest.raises(ClinicIntakeError) as exc_bool:
        preflight_and_repair_ios_mesh([[True, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], [[0, 1, 2]])
    assert exc_bool.value.reason_code == "INVALID_MESH_INPUT"

    with pytest.raises(ClinicIntakeError) as exc_oob:
        preflight_and_repair_ios_mesh(np.zeros((3, 3)), np.array([[0, 1, 9]], dtype=np.int64))
    assert exc_oob.value.reason_code == "INVALID_FACE_INDEX"

    nan_verts = np.array([[np.nan, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float64)
    with pytest.raises(ClinicIntakeError) as exc_empty:
        preflight_and_repair_ios_mesh(nan_verts, np.array([[0, 1, 2]], dtype=np.int64))
    assert exc_empty.value.reason_code == "EMPTY_REPAIRED_MESH"


def test_ios_se3_invariance() -> None:
    v0, f0 = _make_box_mesh(50.0, 40.0, 25.0, invert=True)
    v0, f0 = _append_fragment(
        v0,
        f0,
        np.array([[90.0, 0.0, 0.0], [93.0, 0.0, 0.0], [90.0, 2.0, 0.0]], dtype=np.float64),
    )
    rot = _rotation_matrix_zyx(-29.0, 41.0, 18.0)
    trans = np.array([250.0, -310.0, 180.0], dtype=np.float64)
    v1 = v0 @ rot.T + trans

    r0, _, _ = preflight_and_repair_ios_mesh(v0, f0)
    r1, _, _ = preflight_and_repair_ios_mesh(v1, f0)

    assert r0.winding_flipped is True and r1.winding_flipped is True
    assert r0.removed_fragments_count == r1.removed_fragments_count == 1
    assert math.isclose(r0.removed_area_ratio, r1.removed_area_ratio, rel_tol=1e-12)
    assert math.isclose(r0.surface_area_mm2, r1.surface_area_mm2, rel_tol=1e-11)
    assert math.isclose(r0.signed_volume_mm3 or 0.0, r1.signed_volume_mm3 or 0.0, rel_tol=1e-11)
    assert r0.self_intersection_count == r1.self_intersection_count == 0
    assert r0.is_watertight == r1.is_watertight is True


# ---------------------------------------------------------------------------
# 5. Adversarial regression tests (pre-audit findings)
# ---------------------------------------------------------------------------
def test_adversarial_nested_phi_dotted_uid_paths_and_spoofed_scalars() -> None:
    secret_name = "Nguyễn Văn An"
    raw_uid = "1.2.840.113619.2.55.123456"
    short_uid = "1.2.3.4"
    secret_path = "../secret_clinic/bn_an_scan.dcm"

    # Nested dict/list/bytes/spoof under innocuous unknown keys -> PHI_FIELD_REJECTED with zero echo
    class _EvilStr(str):
        pass

    class _EvilFloat(float):
        pass

    nested_attacks = [
        {"meta": {"PatientName": secret_name}},
        {"meta": {"nested": [raw_uid]}},
        {"extra": [short_uid]},
        {"extra": {"info": secret_path}},
        {"extra": b"PatientName=Nguyen Van An"},
        {"extra": [_EvilStr("harmless")]},
        {"extra": {"f\u0456le_path": "secret"}},
        {"extra": {"ng\u00e0y_sinh": "1990-01-01"}},
        {"extra": {"p\u200bath": "secret"}},
    ]
    for payload in nested_attacks:
        s0 = _make_slice_dict(0, 0.0)
        s0.update(payload)
        with pytest.raises(ClinicIntakeError) as exc:
            audit_cbct_dicom_series([s0, _make_slice_dict(1, 0.3)])
        msg = str(exc.value)
        assert exc.value.reason_code == "PHI_FIELD_REJECTED", f"Failed for {payload!r}: {exc.value}"
        assert secret_name not in msg
        assert raw_uid not in msg
        assert short_uid not in msg
        assert secret_path not in msg

    # Benign unknown scalar key still reports UNKNOWN_HEADER_FIELD
    s_benign = _make_slice_dict(0, 0.0)
    s_benign["vendor_note_code"] = 42
    with pytest.raises(ClinicIntakeError) as exc_unk:
        audit_cbct_dicom_series([s_benign, _make_slice_dict(1, 0.3)])
    assert exc_unk.value.reason_code == "UNKNOWN_HEADER_FIELD"

    # Dotted UIDs & paths & control/variation-selector characters in manufacturer/modality
    for bad_mfr in (
        short_uid,
        "Acme 1.2.840.113",
        "../secret/scan.dcm",
        "/data/clinic/scan.dcm",
        "foo\\bar",
        "Vatech / scan.dcm",
        "Vatech\ufe0f",
        "\n\r\t",
        "C\uff1a\\Users\\secret",
    ):
        s0 = _make_slice_dict(0, 0.0, manufacturer=bad_mfr)
        s1 = _make_slice_dict(1, 0.3, manufacturer=bad_mfr)
        with pytest.raises(ClinicIntakeError) as exc_mfr:
            audit_cbct_dicom_series([s0, s1])
        assert exc_mfr.value.reason_code == "PHI_FIELD_REJECTED", f"mfr={bad_mfr!r}"
        assert bad_mfr not in str(exc_mfr.value)

    for bad_mod in (short_uid, "\nCT\n", "CT\ufe0f", "a\u2044b"):
        with pytest.raises(ClinicIntakeError) as exc_mod:
            audit_cbct_dicom_series([
                _make_slice_dict(0, 0.0, modality=bad_mod),
                _make_slice_dict(1, 0.3, modality=bad_mod),
            ])
        assert exc_mod.value.reason_code == "PHI_FIELD_REJECTED", f"mod={bad_mod!r}"
        assert bad_mod not in str(exc_mod.value)

    # Arbitrary 8-digit token in modality is never echoed into report/JSON
    rep_mod = audit_cbct_dicom_series([
        _make_slice_dict(0, 0.0, modality="12345678", manufacturer="Siemens Healthineers"),
        _make_slice_dict(1, 0.3, modality="12345678", manufacturer="Siemens Healthineers"),
    ])
    assert rep_mod.modality == "OTHER_NON_CT"
    assert rep_mod.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"
    assert "12345678" not in json.dumps(rep_mod.to_dict(), allow_nan=False)

    # EvilStr, EvilFloat, Decimal("sNaN") strictly rejected
    with pytest.raises(ClinicIntakeError) as exc_es:
        audit_cbct_dicom_series([_make_slice_dict(0, 0.0, manufacturer=_EvilStr("Vatech")), _make_slice_dict(1, 0.3)])
    assert exc_es.value.reason_code == "INVALID_SLICE_HEADER"

    with pytest.raises(ClinicIntakeError) as exc_ef:
        audit_cbct_dicom_series([_make_slice_dict(0, 0.0, rescale_slope=_EvilFloat(1.0)), _make_slice_dict(1, 0.3)])
    assert exc_ef.value.reason_code == "INVALID_RESCALE"

    from decimal import Decimal

    with pytest.raises(ClinicIntakeError) as exc_snan:
        audit_cbct_dicom_series([_make_slice_dict(0, 0.0, gantry_tilt_deg=Decimal("sNaN")), _make_slice_dict(1, 0.3)])
    assert exc_snan.value.reason_code == "GANTRY_TILT_UNSUPPORTED"


def test_adversarial_pydicom_coercion_and_f06_vendor_lock() -> None:
    base_ds: Dict[str, Any] = {
        "ImagePositionPatient": [0.0, 0.0, 0.0],
        "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "PixelSpacing": [0.3, 0.3],
        "Rows": 512,
        "Columns": 512,
        "Modality": "CT",
        "Manufacturer": "Siemens Healthineers",
    }
    # String IPP must not split into characters ("1","2","3")
    with pytest.raises(ClinicIntakeError) as exc_ipp:
        slice_header_from_pydicom(dict(base_ds, ImagePositionPatient="123"))
    assert exc_ipp.value.reason_code == "INVALID_SLICE_HEADER"

    # Float Rows must not truncate silently (512.7 -> 512)
    with pytest.raises(ClinicIntakeError) as exc_rows:
        slice_header_from_pydicom(dict(base_ds, Rows=512.7))
    assert exc_rows.value.reason_code == "INVALID_SLICE_HEADER"

    # Bytes SeriesInstanceUID/Modality/Manufacturer must fail closed
    for bad_key, bad_val in (
        ("SeriesInstanceUID", b"1.2.3.4"),
        ("Modality", b"CT"),
        ("Manufacturer", b"Vatech"),
    ):
        with pytest.raises(ClinicIntakeError) as exc_b:
            slice_header_from_pydicom(dict(base_ds, **{bad_key: bad_val}))
        assert exc_b.value.reason_code == "INVALID_SLICE_HEADER"

    # C-arm / flat-panel CBCT signatures on Siemens host never pass as CT candidate
    for mfr in ("Siemens Artis DynaCT", "Siemens C-arm", "Siemens FDCT", "Xoran MiniCAT"):
        rep = audit_cbct_dicom_series([
            _make_slice_dict(i, i * 0.5, modality="CT", manufacturer=mfr, rescale_slope=1.0, rescale_intercept=-1024.0)
            for i in range(3)
        ])
        assert rep.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"
        assert rep.hu_calibrated is False
        assert rep.f06_block_quantitative_hu is True

    # Mixed CBCT manufacturers produce order-independent vendor_family and warn
    r_vp = audit_cbct_dicom_series([
        _make_slice_dict(0, 0.0, manufacturer="Vatech"),
        _make_slice_dict(1, 0.3, manufacturer="Planmeca"),
    ])
    r_pv = audit_cbct_dicom_series([
        _make_slice_dict(0, 0.0, manufacturer="Planmeca"),
        _make_slice_dict(1, 0.3, manufacturer="Vatech"),
    ])
    assert r_vp.vendor_family == r_pv.vendor_family == "cbct_other"
    assert "MIXED_MANUFACTURERS_DETECTED" in r_vp.warnings
    assert "MIXED_MANUFACTURERS_DETECTED" in r_pv.warnings


def test_adversarial_cbct_overflow_and_report_tamper() -> None:
    # Extreme PixelSpacing overflow must fail closed with NON_FINITE_GEOMETRY (never inf in JSON)
    with pytest.raises(ClinicIntakeError) as exc_ovf:
        audit_cbct_dicom_series([
            _make_slice_dict(0, 0.0, pixel_spacing=(1e308, 1e308)),
            _make_slice_dict(1, 0.3, pixel_spacing=(1e308, 1e308)),
        ])
    assert exc_ovf.value.reason_code == "NON_FINITE_GEOMETRY"

    # Tampered CbctSeriesPreflightReport cannot serialize hu_calibrated=True
    rep = audit_cbct_dicom_series([_make_slice_dict(0, 0.0), _make_slice_dict(1, 0.3)])
    object.__setattr__(rep, "hu_calibrated", True)
    with pytest.raises(ClinicIntakeError) as exc_tamp:
        rep.to_dict()
    assert exc_tamp.value.reason_code == "F06_VIOLATION"

    # Invalid anisotropy_warning_ratio < 1.0 rejected
    with pytest.raises(ClinicIntakeError) as exc_aniso:
        audit_cbct_dicom_series(
            [_make_slice_dict(0, 0.0), _make_slice_dict(1, 0.3)],
            anisotropy_warning_ratio=0.5,
        )
    assert exc_aniso.value.reason_code == "INVALID_PARAMETER"


def test_adversarial_read_dicom_bytes_safe_uncollapsed_symlink_dotdot_and_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sub = tmp_path / "Bệnh nhân Thử Nghiệm"
    sub.mkdir()
    real_file = tmp_path / "target_secret.dcm"
    real_file.write_bytes(b"DICM_TARGET")

    sym_dir = tmp_path / "sym_link_dir"
    try:
        sym_dir.symlink_to(sub, target_is_directory=True)
    except OSError:
        pytest.skip("Platform does not permit creating symlinks")

    # Uncollapsed symlink/../target (both absolute and relative) must fail closed with zero echo
    attack_abs = f"{sym_dir}{os.sep}..{os.sep}target_secret.dcm"
    with pytest.raises(ClinicIntakeError) as exc_abs:
        read_dicom_bytes_safe(attack_abs)
    assert exc_abs.value.reason_code == "SYMLINK_OR_REPARSE_POINT_REJECTED"
    assert "sym_link_dir" not in str(exc_abs.value)
    assert "target_secret" not in str(exc_abs.value)

    monkeypatch.chdir(tmp_path)
    attack_rel = f"sym_link_dir{os.sep}..{os.sep}target_secret.dcm"
    with pytest.raises(ClinicIntakeError) as exc_rel:
        read_dicom_bytes_safe(attack_rel)
    assert exc_rel.value.reason_code == "SYMLINK_OR_REPARSE_POINT_REJECTED"
    assert "sym_link_dir" not in str(exc_rel.value)

    # Trailing slash on regular file must fail closed
    with pytest.raises(ClinicIntakeError) as exc_slash:
        read_dicom_bytes_safe(str(real_file) + os.sep)
    assert exc_slash.value.reason_code == "UNSAFE_PATH_REJECTED"

    # Huge max_bytes must not raise OverflowError
    assert read_dicom_bytes_safe(real_file, max_bytes=1 << 80) == b"DICM_TARGET"

    # Named pipe / FIFO must fail closed without hanging (POSIX only)
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.dcm"
        os.mkfifo(fifo)
        with pytest.raises(ClinicIntakeError) as exc_fifo:
            read_dicom_bytes_safe(fifo)
        assert exc_fifo.value.reason_code == "UNSAFE_PATH_REJECTED"


def test_adversarial_ios_pinch_vertex_never_passes_and_report_tamper() -> None:
    # Horn torus: watertight, consistently oriented, 0 non-manifold edges, 0 self-intersections, 1 pinch vertex
    n_seg, m_seg = 6, 4
    radius = 15.0
    v_list: List[List[float]] = [[0.0, 0.0, 0.0]]
    ring_idx: Dict[Tuple[int, int], int] = {}
    for i in range(n_seg):
        phi = 2.0 * math.pi * i / n_seg
        for j in range(1, m_seg):
            th = math.pi + 2.0 * math.pi * j / m_seg
            rad = radius + radius * math.cos(th)
            v_list.append([rad * math.cos(phi), rad * math.sin(phi), radius * math.sin(th)])
            ring_idx[(i, j)] = len(v_list) - 1

    def _vid(i: int, j: int) -> int:
        return 0 if (j % m_seg == 0) else ring_idx[(i % n_seg, j % m_seg)]

    f_list: List[List[int]] = []
    for i in range(n_seg):
        for j in range(m_seg):
            a, b, c, d = _vid(i, j), _vid(i + 1, j), _vid(i + 1, j + 1), _vid(i, j + 1)
            if a != b and b != c and a != c:
                f_list.append([a, b, c])
            if a != c and c != d and a != d:
                f_list.append([a, c, d])

    vt = np.asarray(v_list, dtype=np.float64)
    ft = np.asarray(f_list, dtype=np.int64)
    rep_t, _, _ = preflight_and_repair_ios_mesh(vt, ft)
    assert rep_t.status == "WARN"
    assert "NON_MANIFOLD_VERTICES_DETECTED" in rep_t.warnings

    # Tampered IosPreflightReport cannot serialize arbitrary field injection
    object.__setattr__(rep_t, "phi_free", False)
    with pytest.raises(ClinicIntakeError) as exc_rep:
        rep_t.to_dict()
    assert exc_rep.value.reason_code == "INVARIANT_VIOLATION"

    # uint64 out-of-range face index rejected before int64 cast
    vb, _ = _make_box_mesh(20.0, 20.0, 20.0)
    bad_u64 = np.array([[0, 1, (1 << 64) - 1]], dtype=np.uint64)
    with pytest.raises(ClinicIntakeError) as exc_u64:
        preflight_and_repair_ios_mesh(vb, bad_u64)
    assert exc_u64.value.reason_code == "INVALID_FACE_INDEX"

    # Removed area ratio strictly > 0.25 fails closed; exact 0.25 passes
    v_main, f_main = _make_box_mesh(20.0, 20.0, 20.0)  # area = 2400 mm²
    # Add a detached triangle of area = 800 mm² -> ratio = 800 / 3200 = 0.25 (exact boundary)
    v_ok, f_ok = _append_fragment(
        v_main,
        f_main,
        np.array([[40.0, 0.0, 0.0], [80.0, 0.0, 0.0], [40.0, 40.0, 0.0]], dtype=np.float64),
    )
    rep_eq, _, _ = preflight_and_repair_ios_mesh(v_ok, f_ok)
    assert math.isclose(rep_eq.removed_area_ratio, 0.25, rel_tol=1e-12)
    assert rep_eq.removed_fragments_count == 1

    # Area = 801 mm² -> ratio = 801 / 3201 > 0.25 -> fail closed
    v_bad, f_bad = _append_fragment(
        v_main,
        f_main,
        np.array([[40.0, 0.0, 0.0], [80.05, 0.0, 0.0], [40.0, 40.0, 0.0]], dtype=np.float64),
    )
    with pytest.raises(ClinicIntakeError) as exc_ratio:
        preflight_and_repair_ios_mesh(v_bad, f_bad)
    assert exc_ratio.value.reason_code == "REMOVED_AREA_RATIO_EXCEEDED"

    # Exact unit-scale boundaries: 10mm passes, 300mm passes, 9.99mm & 300.01mm fail
    for ok_sz in (10.0, 300.0):
        v_b, f_b = _make_box_mesh(ok_sz, 10.0, 10.0)
        rep_b, _, _ = preflight_and_repair_ios_mesh(v_b, f_b)
        assert rep_b.status == "PASS"
    for bad_sz in (9.99, 300.01):
        v_b, f_b = _make_box_mesh(bad_sz, 5.0, 5.0)
        with pytest.raises(ClinicIntakeError) as exc_sc:
            preflight_and_repair_ios_mesh(v_b, f_b)
        assert exc_sc.value.reason_code == "SUSPECT_UNIT_SCALE_NOT_MM"


# ---------------------------------------------------------------------------
# 6. 4-archive BSR + 13-OSS parity regression tests
# ---------------------------------------------------------------------------
def test_parity_f06_model_name_rescale_type_and_homoglyphs() -> None:
    # Siemens host + CBCT ManufacturerModelName -> strictly locked to UNVERIFIED_CBCT_GRAYSCALE
    for mdl in ("Artis zee DynaCT", "CS 9300", "OP3D", "PaX-i3D", "i-CAT FLX"):
        ds_list = [
            {
                "ImagePositionPatient": [0.0, 0.0, i * 0.5],
                "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                "PixelSpacing": [0.5, 0.5],
                "Rows": 512,
                "Columns": 512,
                "Modality": "CT",
                "Manufacturer": "Siemens Healthineers",
                "ManufacturerModelName": mdl,
                "RescaleSlope": 1.0,
                "RescaleIntercept": -1024.0,
                "RescaleType": "HU",
            }
            for i in range(3)
        ]
        hdrs = [slice_header_from_pydicom(d) for d in ds_list]
        rep = audit_cbct_dicom_series(hdrs)
        assert rep.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE", mdl
        assert rep.hu_calibrated is False
        assert rep.f06_block_quantitative_hu is True

    # Non-HU RescaleType (US / OD / GV) and mixed HU+None lock Siemens CT to UNVERIFIED_CBCT_GRAYSCALE
    for rtype in ("US", "OD", "GV"):
        slices = [
            dict(
                _make_slice_dict(
                    i, i * 0.5, modality="CT", manufacturer="Siemens Healthineers", rescale_intercept=-1024.0
                ),
                rescale_type=rtype,
            )
            for i in range(3)
        ]
        rep = audit_cbct_dicom_series(slices)
        assert rep.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"
        assert "NON_HU_OR_MIXED_RESCALE_TYPE" in rep.warnings

    mixed_rt = [
        dict(
            _make_slice_dict(
                i, i * 0.5, modality="CT", manufacturer="Siemens Healthineers", rescale_intercept=-1024.0
            ),
            rescale_type=("HU" if i != 1 else None),
        )
        for i in range(3)
    ]
    rep_mix_rt = audit_cbct_dicom_series(mixed_rt)
    assert rep_mix_rt.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"
    assert "NON_HU_OR_MIXED_RESCALE_TYPE" in rep_mix_rt.warnings

    # RescaleType=["HU"] MultiValue-like list works & zero-PHI rejects raw UID/path in model name or rescale_type
    hdr_mv = slice_header_from_pydicom(
        {
            "ImagePositionPatient": [0.0, 0.0, 0.0],
            "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "PixelSpacing": [0.5, 0.5],
            "Rows": 512,
            "Columns": 512,
            "Modality": "CT",
            "Manufacturer": "Siemens Healthineers",
            "RescaleType": ["HU"],
            "RescaleSlope": 1.0,
            "RescaleIntercept": -1024.0,
        }
    )
    assert hdr_mv.rescale_type == "HU"

    with pytest.raises(ClinicIntakeError) as exc_mdl_phi:
        audit_cbct_dicom_series(
            [
                dict(_make_slice_dict(0, 0.0), manufacturer_model_name="1.2.840.113619.2.55"),
                dict(_make_slice_dict(1, 0.3), manufacturer_model_name="1.2.840.113619.2.55"),
            ]
        )
    assert exc_mdl_phi.value.reason_code == "PHI_FIELD_REJECTED"
    assert "1.2.840" not in str(exc_mdl_phi.value)

    # Armenian/Cyrillic spoofed supplemental token (HDX) classified as cbct_other and locked
    rep_arm = audit_cbct_dicom_series([
        _make_slice_dict(i, i * 0.5, modality="CT", manufacturer="\u0570DX")
        for i in range(3)
    ])
    assert rep_arm.vendor_family == "cbct_other"
    assert rep_arm.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"

    # Extra Vietnamese PHI wrapper keys rejected with zero echo
    for key in ("sdt", "dien_thoai", "dia_chi", "ma_benh_an", "bac_si"):
        s0 = _make_slice_dict(0, 0.0)
        s0[key] = "secret_value_0909"
        with pytest.raises(ClinicIntakeError) as exc_vn:
            audit_cbct_dicom_series([s0, _make_slice_dict(1, 0.3)])
        assert exc_vn.value.reason_code == "PHI_FIELD_REJECTED"
        assert "secret_value_0909" not in str(exc_vn.value)


def test_parity_pydicom_multiframe_pixel_format_monochrome1_and_lossy() -> None:
    base_ds: Dict[str, Any] = {
        "ImagePositionPatient": [0.0, 0.0, 0.0],
        "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "PixelSpacing": [0.3, 0.3],
        "Rows": 512,
        "Columns": 512,
        "Modality": "CBCT",
        "Manufacturer": "Vatech",
    }
    # Multi-frame / Enhanced CT rejected explicitly
    for mf_patch in (
        {"NumberOfFrames": 4},
        {"PerFrameFunctionalGroupsSequence": [{}]},
    ):
        with pytest.raises(ClinicIntakeError) as exc_mf:
            slice_header_from_pydicom(dict(base_ds, **mf_patch))
        assert exc_mf.value.reason_code == "MULTIFRAME_UNSUPPORTED"

    # Invalid pixel formats (incl. BSR R-32 BitsStored=0 quirk) rejected
    for bad_fmt in (
        {"SamplesPerPixel": 3},
        {"PhotometricInterpretation": "RGB"},
        {"BitsAllocated": 24},
        {"BitsAllocated": 16, "BitsStored": 0},
        {"BitsAllocated": 16, "BitsStored": 12, "HighBit": 15},
        {"PixelRepresentation": 2},
        {"ModalityLUTSequence": [{"LUTDescriptor": [1, 0, 16]}]},
    ):
        with pytest.raises(ClinicIntakeError) as exc_pf:
            slice_header_from_pydicom(dict(base_ds, **bad_fmt))
        assert exc_pf.value.reason_code == "UNSUPPORTED_PIXEL_FORMAT", bad_fmt

    # MONOCHROME1 accepted with display-inversion warning; mixed MONOCHROME1/2 fails closed
    class _FakeMeta:
        TransferSyntaxUID = "1.2.840.10008.1.2.4.91"

    class _FakeDS(dict):
        file_meta = _FakeMeta()

    h0 = slice_header_from_pydicom(
        _FakeDS(
            dict(
                base_ds,
                PhotometricInterpretation="MONOCHROME1",
                BitsAllocated=16,
                BitsStored=12,
                HighBit=11,
                PixelRepresentation=0,
            )
        )
    )
    h1 = slice_header_from_pydicom(
        dict(base_ds, ImagePositionPatient=[0.0, 0.0, 0.3], PhotometricInterpretation="MONOCHROME1")
    )
    rep_m1 = audit_cbct_dicom_series([h0, h1])
    assert "MONOCHROME1_DISPLAY_INVERTED" in rep_m1.warnings
    assert "LOSSY_COMPRESSION" in rep_m1.warnings

    h2 = slice_header_from_pydicom(
        dict(base_ds, ImagePositionPatient=[0.0, 0.0, 0.6], PhotometricInterpretation="MONOCHROME2")
    )
    with pytest.raises(ClinicIntakeError) as exc_mix_p:
        audit_cbct_dicom_series([h0, h1, h2])
    assert exc_mix_p.value.reason_code == "INCONSISTENT_SLICE_GEOMETRY"


def test_parity_multi_series_candidates_and_explicit_selection() -> None:
    h_scout = hash_series_uid("1.2.840.113619.2.55.1")
    h_cbct = hash_series_uid("1.2.840.113619.2.55.2")
    mixed = [
        _make_slice_dict(0, 0.0, modality="SC", series_uid_hash=h_scout, rows=256, cols=256),
        *[_make_slice_dict(i, i * 0.3, series_uid_hash=h_cbct) for i in range(4)],
    ]
    cands = list_cbct_series_candidates(mixed)
    assert len(cands) == 2
    assert isinstance(cands[0], CbctSeriesCandidate)
    assert cands[0].series_uid_hash == h_cbct
    assert cands[0].is_3d_candidate is True
    assert cands[0].estimated_volume_bytes_f32 == 4 * 512 * 512 * 4
    assert cands[1].series_uid_hash == h_scout
    assert cands[1].is_3d_candidate is False
    dumped = json.dumps([c.to_dict() for c in cands], allow_nan=False, ensure_ascii=False)
    assert "1.2.840" not in dumped

    # Mixed without explicit selection still fails closed
    with pytest.raises(ClinicIntakeError) as exc_mix:
        audit_cbct_dicom_series(mixed)
    assert exc_mix.value.reason_code == "INCONSISTENT_SLICE_GEOMETRY"

    # Explicit selection succeeds; missing hash fails closed
    rep = audit_cbct_dicom_series(mixed, selected_series_uid_hash=h_cbct)
    assert rep.n_slices == 4
    assert rep.series_uid_hash == h_cbct

    with pytest.raises(ClinicIntakeError) as exc_nf:
        audit_cbct_dicom_series(mixed, selected_series_uid_hash=hash_series_uid("1.2.840.9999"))
    assert exc_nf.value.reason_code == "SERIES_NOT_FOUND"

    # Mixing hashed + missing series_uid_hash fails closed
    partial_uid = [
        _make_slice_dict(0, 0.0, series_uid_hash=h_cbct),
        _make_slice_dict(1, 0.3, series_uid_hash=None),
    ]
    with pytest.raises(ClinicIntakeError) as exc_pu:
        audit_cbct_dicom_series(partial_uid)
    assert exc_pu.value.reason_code == "INCONSISTENT_SLICE_GEOMETRY"

    # PHI in an unselected series still fails closed before filtering
    poison = list(mixed)
    poison[0] = dict(poison[0], PatientName="Nguyễn Văn Bí Mật")
    with pytest.raises(ClinicIntakeError) as exc_phi:
        audit_cbct_dicom_series(poison, selected_series_uid_hash=h_cbct)
    assert exc_phi.value.reason_code == "PHI_FIELD_REJECTED"
    assert "Bí Mật" not in str(exc_phi.value)


def test_parity_variable_slice_thickness_voxel_bounds_memory_and_tilt_mismatch() -> None:
    var_th = [
        _make_slice_dict(i, i * 0.5, pixel_spacing=(0.5, 0.5), slice_thickness=t)
        for i, t in enumerate([0.5, 0.5, 1.5, 0.5])
    ]
    rep_vt = audit_cbct_dicom_series(var_th)
    assert "VARIABLE_SLICE_THICKNESS_WARNING" in rep_vt.warnings
    assert "SLICE_THICKNESS_SPACING_MISMATCH" in rep_vt.warnings

    part_th = [
        _make_slice_dict(i, i * 0.5, pixel_spacing=(0.5, 0.5), slice_thickness=(None if i == 1 else 0.5))
        for i in range(3)
    ]
    assert "PARTIAL_SLICE_THICKNESS_MISSING" in audit_cbct_dicom_series(part_th).warnings

    tiny_vox = [_make_slice_dict(i, i * 0.01, pixel_spacing=(0.01, 0.01), slice_thickness=0.01) for i in range(3)]
    assert "VOXEL_SPACING_OUT_OF_TYPICAL_BOUNDS" in audit_cbct_dicom_series(tiny_vox).warnings

    big_mem = [_make_slice_dict(i, i * 0.5, rows=2048, cols=2048) for i in range(130)]
    assert "HIGH_MEMORY_VOLUME_WARNING" in audit_cbct_dicom_series(big_mem).warnings

    tilt_mismatch = [_make_slice_dict(i, i * 0.5, gantry_tilt_deg=0.8) for i in range(4)]
    assert "GANTRY_TILT_TAG_GEOMETRY_MISMATCH" in audit_cbct_dicom_series(tilt_mismatch).warnings


def test_parity_ios_unwelded_stl_triangle_soup_and_duplicate_faces_and_pinch_with_nm() -> None:
    # Un-welded inverted STL triangle soup (36 vertices, 12 faces)
    v_box, f_box = _make_box_mesh(60.0, 40.0, 30.0, invert=True)
    v_soup = v_box[f_box.reshape(-1)].copy()
    f_soup = np.arange(len(v_soup), dtype=np.int64).reshape(-1, 3)

    # Exact duplicate soup (also rotated & translated so float rounding creates 1e-13 jitter)
    rot = _rotation_matrix_zyx(22.0, -17.0, 31.0)
    trans = np.array([150.0, -90.0, 45.0], dtype=np.float64)
    for v_test in (v_soup, v_soup @ rot.T + trans):
        rep, v_out, f_out = preflight_and_repair_ios_mesh(v_test, f_soup)
        assert rep.output_vertices == 8
        assert rep.output_faces == 12
        assert rep.n_components_initial == 1
        assert rep.is_watertight is True
        assert rep.winding_flipped is True
        assert math.isclose(rep.signed_volume_mm3 or 0.0, 72000.0, rel_tol=1e-11)
        assert "DUPLICATE_VERTICES_WELDED" in rep.warnings
        assert "CLOSED_MESH_WINDING_FLIPPED" in rep.warnings
        assert rep.status == "WARN"
        assert len(v_out) == 8 and len(f_out) == 12

    # Doubled face warning without silently deleting geometry
    v_dup, f_dup = _make_box_mesh(40.0, 30.0, 20.0)
    f_doubled = np.vstack([f_dup, f_dup[:1]])
    rep_dup, _, f_dup_out = preflight_and_repair_ios_mesh(v_dup, f_doubled)
    assert "DUPLICATE_FACES_DETECTED" in rep_dup.warnings
    assert "NON_MANIFOLD_EDGES_DETECTED" in rep_dup.warnings
    assert len(f_dup_out) == len(f_doubled)
    assert rep_dup.status == "WARN"

    # Horn torus pinch vertex + fin on an existing edge -> BOTH warnings reported (never masked)
    n_seg, m_seg = 6, 4
    radius = 15.0
    v_list: List[List[float]] = [[0.0, 0.0, 0.0]]
    ring_idx: Dict[Tuple[int, int], int] = {}
    for i in range(n_seg):
        phi = 2.0 * math.pi * i / n_seg
        for j in range(1, m_seg):
            th = math.pi + 2.0 * math.pi * j / m_seg
            rad = radius + radius * math.cos(th)
            v_list.append([rad * math.cos(phi), rad * math.sin(phi), radius * math.sin(th)])
            ring_idx[(i, j)] = len(v_list) - 1

    def _vid(i: int, j: int) -> int:
        return 0 if (j % m_seg == 0) else ring_idx[(i % n_seg, j % m_seg)]

    f_list: List[List[int]] = []
    for i in range(n_seg):
        for j in range(m_seg):
            a, b, c, d = _vid(i, j), _vid(i + 1, j), _vid(i + 1, j + 1), _vid(i, j + 1)
            if a != b and b != c and a != c:
                f_list.append([a, b, c])
            if a != c and c != d and a != d:
                f_list.append([a, c, d])
    # Add a fin sharing edge (1, 2) of the horn torus (non-manifold edge) while preserving pinch vertex 0.
    fin_vid = len(v_list)
    v_list.append([45.0, 0.0, 20.0])
    e0, e1 = f_list[0][1], f_list[0][2]
    f_list.append([e0, e1, fin_vid])
    rep_both, _, _ = preflight_and_repair_ios_mesh(
        np.asarray(v_list, dtype=np.float64), np.asarray(f_list, dtype=np.int64)
    )
    assert "NON_MANIFOLD_EDGES_DETECTED" in rep_both.warnings
    assert "NON_MANIFOLD_VERTICES_DETECTED" in rep_both.warnings
    assert rep_both.status == "WARN"

    # Near-coincident seam jitter (2e-10 mm) exercises cKDTree union-find + centroid welding branch
    # plus sliver face collapse caused by welding (updating DEGENERATE_FACES_REMOVED count).
    v_jit = v_soup.copy()
    v_jit[0] = v_jit[0] + np.array([2e-10, 0.0, 0.0], dtype=np.float64)
    # Add a micro-sliver triangle whose two corners sit 2e-10 mm apart (collapses when welded)
    base_i = len(v_jit)
    v_jit = np.vstack([
        v_jit,
        np.array([
            [0.0, 0.0, 0.0],
            [2e-10, 0.0, 0.0],
            [0.0, 40.0, 0.0],
        ], dtype=np.float64),
    ])
    f_jit = np.vstack([f_soup, np.array([[base_i, base_i + 1, base_i + 2]], dtype=np.int64)])
    rep_jit, _, _ = preflight_and_repair_ios_mesh(v_jit, f_jit)
    assert rep_jit.output_vertices == 8
    assert rep_jit.output_faces == 12
    assert rep_jit.is_watertight is True
    assert rep_jit.winding_flipped is True
    assert rep_jit.removed_repeated_vertex_faces == 1
    assert "DUPLICATE_VERTICES_WELDED" in rep_jit.warnings
    assert "DEGENERATE_FACES_REMOVED" in rep_jit.warnings

    # Raw dotted UID passed as selected_series_uid_hash is rejected with zero echo
    raw_sel_uid = "1.2.840.113619.2.55.99999"
    with pytest.raises(ClinicIntakeError) as exc_sel:
        audit_cbct_dicom_series(
            [_make_slice_dict(0, 0.0), _make_slice_dict(1, 0.3)],
            selected_series_uid_hash=raw_sel_uid,
        )
    assert exc_sel.value.reason_code == "PHI_FIELD_REJECTED"
    assert raw_sel_uid not in str(exc_sel.value)

    # Empty Manufacturer + CBCT ManufacturerModelName still locks F06
    rep_m_only = audit_cbct_dicom_series([
        dict(_make_slice_dict(i, i * 0.5, modality="CT", manufacturer="", rescale_intercept=-1024.0),
             manufacturer_model_name="PaX-i3D")
        for i in range(3)
    ])
    assert rep_m_only.vendor_family == "vatech"
    assert rep_m_only.intensity_calibration_status == "UNVERIFIED_CBCT_GRAYSCALE"

    # Flat 2D open patch emits DEGENERATE_FLAT_BBOX_WARNING
    v_flat = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]], dtype=np.float64)
    f_flat = np.array([[0, 1, 2]], dtype=np.int64)
    rep_flat, _, _ = preflight_and_repair_ios_mesh(v_flat, f_flat)
    assert "DEGENERATE_FLAT_BBOX_WARNING" in rep_flat.warnings
    assert rep_flat.status == "WARN"

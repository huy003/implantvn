"""V2-97 regression suite: close all 18 findings (10 P1, 7 P2, 1 P3) from XA-W11W12 cross-review.

Covers:
- Cluster A (V2-85): P1-1, P1-2, P1-3, P2-1, P2-2
- Cluster B (V2-86): P1-4, P1-5, P2-3, P2-4, P2-5
- Cluster C (V2-87): P1-6, P1-7, P2-6, P2-7, P3-1
- Cluster D (V2-89): P1-8, P1-9, P1-10
- Cross-cutting: SE(3) 1000 mm invariance, ReviewGraph immutability, CS-2 lock, allow_nan=False, real_lower/real_upper.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = _ROOT / "slicer" / "ImplantVN"
if str(_SLICER_PKG) not in sys.path:
    sys.path.insert(0, str(_SLICER_PKG))

import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.multival import MultiValue
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from ivn.bone_audit import (
    BoneAuditError,
    evaluate_peri_implant_bone_envelope,
)
from ivn.bone_quality import (
    INTENSITY_UNIT_GV_UNCALIBRATED,
    INTENSITY_UNIT_HU_CALIBRATED_CT,
    BoneQualityError,
    classify_intensity_calibration,
)
from ivn.catalog_select import ParametricImplantSpec
from ivn.drill_protocol import (
    DrillProtocolError,
    verify_guided_stack_kinematics,
)
from ivn.geom.dicom_io import (
    DicomError,
    extract_dicom_slice_headers,
    inspect_dicom_geometry_and_calibration,
    load_series,
    validate_dicom_geometry_qc,
)
from ivn.guide import (
    FixationPinSpec,
    GuideError,
    evaluate_fixation_pin_clearances,
)
from ivn.guide_body import (
    GuideBodyError,
    build_fixation_pin_boss_mesh,
)
from ivn.guide_pipeline import GuidePipelineError
from ivn.report_data import build_guided_kinematics_report_block
from ImplantVNLib.logic.chairside_export import guided_kinematics_preop_checklist
from ImplantVNLib.logic.clinic_case_import import (
    ClinicImportError,
    dicom_geometry_qc_summary,
    import_clinic_case,
)
from ImplantVNLib.logic.guide_export_step import (
    evaluate_guide_fixation_pins,
    fixation_pin_diagnostics,
)
from ImplantVNLib.logic.implant_edit import (
    PlacementEditError,
    implant_bone_envelope_summary,
)
from ImplantVNLib.logic.real_sample import attach_segmentation, load_real_bundle
from ImplantVNLib.logic.real_segmentation import load_segmentation
from ImplantVNLib.logic.workflow_gate import WorkflowGate
from ivn.mesh_io import write_stl_binary


def _rot_z(cos_t: float, sin_t: float) -> np.ndarray:
    return np.array(
        [
            [cos_t, -sin_t, 0.0],
            [sin_t, cos_t, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _se3(rot: np.ndarray, trans: tuple[float, float, float]) -> np.ndarray:
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rot
    tf[:3, 3] = np.asarray(trans, dtype=np.float64)
    return tf


def _make_dicom_slice(
    z_mm: float,
    *,
    instance_number: int,
    manufacturer: Any = "SIEMENS",
    model: Any = "SOMATOM Definition",
    modality: str = "CT",
    rescale_type: Any = "HU",
    rescale_slope: float = 1.0,
    rescale_intercept: float = -1024.0,
    series_uid: str = "1.2.826.0.1.3680043.9.9999.1",
    study_uid: str = "1.2.826.0.1.3680043.9.9999.2",
    number_of_frames: Any = None,
    shape: tuple[int, int] = (8, 8),
) -> pydicom.FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = pydicom.FileDataset("slice.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = modality
    if manufacturer is not None:
        ds.Manufacturer = manufacturer
    if model is not None:
        ds.ManufacturerModelName = model
    if rescale_type is not None:
        ds.RescaleType = rescale_type
    ds.RescaleSlope = rescale_slope
    ds.RescaleIntercept = rescale_intercept
    ds.ImagePositionPatient = [0.0, 0.0, float(z_mm)]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 0.5
    ds.InstanceNumber = int(instance_number)
    ds.Rows, ds.Columns = shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    if number_of_frames is not None:
        ds.NumberOfFrames = number_of_frames
        arr = np.full((int(number_of_frames), shape[0], shape[1]), 1200, dtype=np.int16)
    else:
        arr = np.full(shape, 1200, dtype=np.int16)
    ds.PixelData = arr.tobytes()
    return ds


def _write_dicom_series(folder: Path, slices: List[pydicom.FileDataset]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for idx, ds in enumerate(slices):
        ds.save_as(str(folder / f"slice_{idx:03d}.dcm"))
    return folder


# =============================================================================
# Cluster A — V2-85 Fixation Pins & Annular Boss (P1-1, P1-2, P1-3, P2-1, P2-2)
# =============================================================================


def test_p1_1a_single_pin_with_zero_targets_never_passes_vacuously() -> None:
    pin = FixationPinSpec("PIN-SOLO", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    rep = evaluate_fixation_pin_clearances(
        [pin],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
    )
    assert rep.items == ()
    assert rep.overall_status == "UNKNOWN"
    assert rep.passed is False
    assert rep.has_unknown is True
    assert len(rep.violations) >= 1

    diag = fixation_pin_diagnostics(rep)
    assert diag["overall_status"] == "UNKNOWN"
    assert diag["passed"] is False
    assert diag["has_unknown"] is True
    json.dumps(diag, allow_nan=False)

    # Forged single-pin zero-items report claiming PASS MUST be rejected
    forged_pass = replace(
        rep,
        overall_status="PASS",
        passed=True,
        has_unknown=False,
        violations=(),
    )
    with pytest.raises(GuidePipelineError):
        fixation_pin_diagnostics(forged_pass)


def test_p1_1b_fixation_pin_diagnostics_recomputes_pairwise_pin_geometry() -> None:
    pin_a = FixationPinSpec("PIN-A", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    pin_b_far = FixationPinSpec("PIN-B", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    rep_pass = evaluate_fixation_pin_clearances(
        [pin_a, pin_b_far],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
    )
    assert rep_pass.overall_status == "PASS"
    diag_ok = fixation_pin_diagnostics(rep_pass)
    assert diag_ok["overall_status"] == "PASS"

    # Forge: keep IDs identical, replace PIN-B with a pin coincident with PIN-A!
    pin_b_coincident = FixationPinSpec("PIN-B", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    forged_report = replace(rep_pass, pins=(pin_a, pin_b_coincident))
    with pytest.raises(GuidePipelineError, match="hình học thực"):
        fixation_pin_diagnostics(forged_report)


def test_p1_2_crossing_pins_at_1e200_scale_never_false_pass() -> None:
    # Exact Astra repro: A (-4e199, 0, 0) +X len 1e200, B (0, -1e199, 0) +Y len 7e199 (intersect at origin!)
    pin_a = FixationPinSpec("PIN-A", (-4e199, 0.0, 0.0), (1.0, 0.0, 0.0), diameter_mm=2.0, length_mm=1e200)
    pin_b = FixationPinSpec("PIN-B", (0.0, -1e199, 0.0), (0.0, 1.0, 0.0), diameter_mm=2.0, length_mm=7e199)
    rep = evaluate_fixation_pin_clearances(
        [pin_a, pin_b],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
    )
    assert rep.overall_status == "COLLISION"
    assert rep.passed is False
    assert rep.has_collision is True
    assert rep.min_pin_clearance_mm == pytest.approx(-2.0, abs=1e-9)
    assert rep.items[0].centerline_distance_mm == pytest.approx(0.0, abs=1e-9)
    diag = fixation_pin_diagnostics(rep)
    assert diag["overall_status"] == "COLLISION"
    json.dumps(diag, allow_nan=False)

    # Skew pins at 1e200 separated by exactly 0.5 mm in Z -> centerline=0.5, clearance=-1.5 COLLISION
    pin_b_z = FixationPinSpec("PIN-BZ", (0.0, -1e199, 0.5), (0.0, 1.0, 0.0), diameter_mm=2.0, length_mm=7e199)
    rep_z = evaluate_fixation_pin_clearances(
        [pin_a, pin_b_z],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
    )
    assert rep_z.overall_status == "COLLISION"
    assert rep_z.min_pin_clearance_mm == pytest.approx(-1.5, abs=1e-9)


def test_p1_3_bone_engagement_se3_invariance_at_voxel_face_boundary() -> None:
    # Exact Astra repro: boolean 12^3 mask with i < 4, pin (3.5, 5, 1) +Z len 8,
    # rotated by (cos=0.6, sin=0.8) + translated (600, 800, 0).
    mask = np.zeros((12, 12, 12), dtype=bool)
    mask[:, :, :4] = True  # i in {0, 1, 2, 3}
    aff0 = np.eye(4, dtype=np.float64)
    pin0 = FixationPinSpec("PIN-FACE", (3.5, 5.0, 1.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=8.0)

    rep0 = evaluate_fixation_pin_clearances(
        [pin0],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
        min_bone_engagement_mm=4.0,
        bone_mask=mask,
        bone_affine=aff0,
    )
    assert rep0.min_measured_bone_engagement_mm == pytest.approx(0.0, abs=1e-12)
    assert rep0.overall_status == "FAIL"
    assert rep0.passed is False

    rot = _rot_z(0.6, 0.8)
    tf = _se3(rot, (600.0, 800.0, 0.0))
    aff1 = tf @ aff0
    entry1 = (tf @ np.array([3.5, 5.0, 1.0, 1.0]))[:3]
    axis1 = rot @ np.array([0.0, 0.0, 1.0])
    pin1 = FixationPinSpec("PIN-FACE", tuple(entry1.tolist()), tuple(axis1.tolist()), diameter_mm=2.0, length_mm=8.0)

    rep1 = evaluate_fixation_pin_clearances(
        [pin1],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
        min_bone_engagement_mm=4.0,
        bone_mask=mask,
        bone_affine=aff1,
    )
    assert rep1.min_measured_bone_engagement_mm == pytest.approx(0.0, abs=1e-12)
    assert rep1.overall_status == "FAIL"
    assert rep1.passed is False

    # Interior bone pin at (2.0, 5.0, 1.0) MUST remain 8.0 PASS under SE(3) 1000 mm!
    pin_in0 = FixationPinSpec("PIN-IN", (2.0, 5.0, 1.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=8.0)
    entry_in1 = (tf @ np.array([2.0, 5.0, 1.0, 1.0]))[:3]
    pin_in1 = FixationPinSpec("PIN-IN", tuple(entry_in1.tolist()), tuple(axis1.tolist()), diameter_mm=2.0, length_mm=8.0)
    for p_cur, a_cur in ((pin_in0, aff0), (pin_in1, aff1)):
        r_in = evaluate_fixation_pin_clearances(
            [p_cur],
            min_pin_to_implant_mm=2.0,
            min_pin_to_pin_mm=3.0,
            min_pin_to_canal_mm=2.0,
            min_pin_to_sleeve_mm=1.5,
            min_bone_engagement_mm=4.0,
            bone_mask=mask,
            bone_affine=a_cur,
        )
        assert r_in.min_measured_bone_engagement_mm == pytest.approx(8.0, abs=1e-9)
        assert r_in.overall_status == "PASS"


def test_p2_1_optional_root_targets_clearance_evaluation_and_diagnostics() -> None:
    pin = FixationPinSpec("PIN-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    # Root capsule at x=4.0, radius=1.5 -> centerline=4.0, surface clearance = 4.0 - 1.0 - 1.5 = 1.5 mm
    root_far = {
        "root_id": "tooth_45_root",
        "points_lps": [[4.0, 0.0, 0.0], [4.0, 0.0, 10.0]],
        "radius_mm": 1.5,
    }
    rep_pass = evaluate_guide_fixation_pins(
        [pin],
        root_targets=[root_far],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
        min_pin_to_root_clearance_mm=1.5,
    )
    assert rep_pass.overall_status == "PASS"
    assert rep_pass.min_root_clearance_mm == pytest.approx(1.5, abs=1e-9)
    assert rep_pass.min_pin_to_root_clearance_mm == pytest.approx(1.5, abs=1e-9)
    diag_pass = fixation_pin_diagnostics(rep_pass)
    assert diag_pass["overall_status"] == "PASS"
    assert diag_pass["counts_by_kind"]["root"] == 1
    assert diag_pass["min_clearances_mm"]["root"] == pytest.approx(1.5, abs=1e-9)
    assert "tooth_45_root" not in json.dumps(diag_pass, allow_nan=False)

    # Stricter threshold 2.0 mm -> BELOW_THRESHOLD / FAIL
    rep_fail = evaluate_fixation_pin_clearances(
        [pin],
        root_targets=[root_far],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
        min_pin_to_root_clearance_mm=2.0,
    )
    assert rep_fail.overall_status == "FAIL"
    assert rep_fail.passed is False

    # Root colliding with pin (centerline 2.0, r_pin=1.0, r_root=1.5 -> clearance -0.5 -> COLLISION)
    root_hit = {
        "root_id": "tooth_45_hit",
        "points_lps": [[2.0, 0.0, 0.0], [2.0, 0.0, 10.0]],
        "radius_mm": 1.5,
    }
    rep_col = evaluate_fixation_pin_clearances(
        [pin],
        root_targets=[root_hit],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
        min_pin_to_root_clearance_mm=1.5,
    )
    assert rep_col.overall_status == "COLLISION"
    assert rep_col.has_collision is True

    # Supplying root_targets without min_pin_to_root_clearance_mm MUST fail closed
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances(
            [pin],
            root_targets=[root_far],
            min_pin_to_implant_mm=2.0,
            min_pin_to_pin_mm=3.0,
            min_pin_to_canal_mm=2.0,
            min_pin_to_sleeve_mm=1.5,
        )


def test_p2_2_polygonal_boss_bore_inscribed_radius_never_interferes_with_pin() -> None:
    pin = FixationPinSpec("PIN-2MM", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    # Exact Astra repro: bore_radius_mm=1.05, n_segments=8 (raw 1.05 * cos(pi/8) = 0.970074 < 1.0!)
    verts, faces = build_fixation_pin_boss_mesh(
        pin,
        boss_outer_radius_mm=2.5,
        bore_radius_mm=1.05,
        boss_length_mm=5.0,
        n_segments=8,
    )
    assert verts.shape == (32, 3)
    assert faces.shape == (64, 3)
    # Inner bore ring vertices are indices [0:8] and [24:32]; check exact inscribed apothem of inner edges!
    inner_ring = verts[:8, :2]
    for i in range(8):
        p0 = inner_ring[i]
        p1 = inner_ring[(i + 1) % 8]
        mid_r = float(np.linalg.norm(0.5 * (p0 + p1)))
        assert mid_r >= 1.0 - 1e-9  # strictly >= pin_radius (1.0 mm) with zero interference!

    # If compensated circumradius (pin_rad / cos(pi/8) = 1.08239) >= boss_outer_radius_mm -> fail closed!
    with pytest.raises(GuideBodyError):
        build_fixation_pin_boss_mesh(
            pin,
            boss_outer_radius_mm=1.07,
            bore_radius_mm=1.05,
            boss_length_mm=5.0,
            n_segments=8,
        )

    # Bore radius smaller than pin radius MUST always fail closed
    with pytest.raises(GuideBodyError):
        build_fixation_pin_boss_mesh(
            pin,
            boss_outer_radius_mm=2.5,
            bore_radius_mm=0.95,
            boss_length_mm=5.0,
            n_segments=36,
        )


# =============================================================================
# Cluster B — V2-86 CBCT DICOM Orientation QC & F06 (P1-4, P1-5, P2-3, P2-4, P2-5)
# =============================================================================


def test_p1_4_carestream_cs_imaging_cs_8100_loader_and_qc_agree(tmp_path: Path) -> None:
    # Exact Astra repro: Manufacturer="CS Imaging", ManufacturerModelName="CS 8100"
    for mfr, mdl in (
        ("CS Imaging", "CS 8100"),
        (MultiValue(str, ["CS", "Imaging"]), MultiValue(str, ["CS", "8100"])),
    ):
        slices = [
            _make_dicom_slice(
                z_mm=float(k) * 0.5,
                instance_number=k + 1,
                manufacturer=mfr,
                model=mdl,
                modality="CT",
                rescale_type="HU",
            )
            for k in range(3)
        ]
        series_dir = _write_dicom_series(tmp_path / f"cs_{type(mfr).__name__}", slices)
        loaded = load_series(series_dir)
        qc = inspect_dicom_geometry_and_calibration(slices, max_spacing_rel_tol=0.05)
        cal_dict = loaded.provenance["calibration_provenance"]
        assert loaded.provenance["vendor_family"] == "carestream"
        assert cal_dict["vendor_family"] == "carestream"
        assert cal_dict["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
        assert loaded.provenance["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
        assert qc.vendor_family == "carestream"
        assert qc.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
        assert qc.allows_misch_hu_classification is False


def test_p1_5_dicom_geometry_qc_summary_blocks_contradictory_calibration() -> None:
    # Exact Astra repro: Unkn\u13beCorp, slope=2, intercept=-10 -> QC classifies NON_ASCII_MANUFACTURER_UNVERIFIED / GV
    slices = [
        _make_dicom_slice(
            z_mm=float(k) * 0.5,
            instance_number=k + 1,
            manufacturer="Unkn\u13beCorp",
            model="Scanner-X",
            modality="CT",
            rescale_type="HU",
            rescale_slope=2.0,
            rescale_intercept=-10.0,
        )
        for k in range(3)
    ]
    qc = inspect_dicom_geometry_and_calibration(slices, max_spacing_rel_tol=0.05)
    assert qc.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert qc.calibration_reason_code == "NON_ASCII_MANUFACTURER_UNVERIFIED"

    # Attempt 1: caller injects unrelated verified-CT classify_intensity_calibration("CT", "HU", manufacturer="SIEMENS") -> MUST reject!
    forged_hu = classify_intensity_calibration("CT", "HU", manufacturer="SIEMENS")
    assert forged_hu.intensity_unit == INTENSITY_UNIT_HU_CALIBRATED_CT
    with pytest.raises(ClinicImportError, match="F06"):
        dicom_geometry_qc_summary(qc, calibration=forged_hu)

    # Attempt 2: even with phantom_calibrated=True on unverified non-ASCII -> MUST reject!
    forged_phantom = classify_intensity_calibration("CT", "HU", phantom_calibrated=True)
    with pytest.raises(ClinicImportError, match="F06"):
        dicom_geometry_qc_summary(qc, calibration=forged_phantom)

    # Attempt 3: clean Siemens CT with slope=2, intercept=-10 vs mismatched calibration slope=1, intercept=0 -> reject!
    siemens_slices = [
        _make_dicom_slice(
            z_mm=float(k) * 0.5,
            instance_number=k + 1,
            manufacturer="SIEMENS",
            model="SOMATOM",
            modality="CT",
            rescale_type="HU",
            rescale_slope=2.0,
            rescale_intercept=-10.0,
        )
        for k in range(3)
    ]
    qc_siemens = inspect_dicom_geometry_and_calibration(siemens_slices, max_spacing_rel_tol=0.05)
    mismatched_cal = classify_intensity_calibration(
        "CT", "HU", manufacturer="SIEMENS", rescale_slope=1.0, rescale_intercept=0.0
    )
    with pytest.raises(ClinicImportError, match="rescale_slope|rescale_intercept"):
        dicom_geometry_qc_summary(qc_siemens, calibration=mismatched_cal)

    # Matching calibration succeeds cleanly
    matched_cal = classify_intensity_calibration(
        "CT", "HU", manufacturer="SIEMENS", rescale_slope=2.0, rescale_intercept=-10.0
    )
    summary_ok = dicom_geometry_qc_summary(qc_siemens, calibration=matched_cal)
    assert summary_ok["intensity_unit"] == INTENSITY_UNIT_HU_CALIBRATED_CT
    json.dumps(summary_ok, allow_nan=False)


def test_p2_3_planmeca_ct_hu_propagates_gv_uncalibrated_consistently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slices = [
        _make_dicom_slice(
            z_mm=float(k) * 0.5,
            instance_number=k + 1,
            manufacturer="Planmeca",
            model="ProMax 3D Mid",
            modality="CT",
            rescale_type="HU",
        )
        for k in range(3)
    ]
    series_dir = _write_dicom_series(tmp_path / "planmeca_cbct", slices)
    loaded = load_series(series_dir)
    cal_dict = loaded.provenance["calibration_provenance"]
    assert loaded.provenance["vendor_family"] == "planmeca"
    assert cal_dict["vendor_family"] == "planmeca"
    assert cal_dict["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
    assert loaded.provenance["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED

    # Valid outward-oriented closed tetrahedron IOS mesh in mm (bounds ~20 mm -> passes mesh_qc.check_units)
    verts = np.array(
        [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    ios_path = tmp_path / "ios_lower.stl"
    write_stl_binary(ios_path, verts, faces, note="v2_97_test")

    clinic_root = tmp_path / "clinic_cases"
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(clinic_root))
    res = import_clinic_case(series_dir, ios_path, jaw="lower", fdi=46)
    meta = json.loads((res.out_dir / "meta.json").read_text(encoding="utf-8"))
    assert res.meta["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
    assert meta["info"]["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED


def test_p2_4_multiframe_datasets_in_multi_file_series_rejected() -> None:
    # Exact Astra repro: 3 datasets each declaring NumberOfFrames=2 without functional groups
    mf_slices = [
        _make_dicom_slice(
            z_mm=float(k) * 0.5,
            instance_number=k + 1,
            number_of_frames=2,
        )
        for k in range(3)
    ]
    with pytest.raises(DicomError, match="đa khung|NumberOfFrames"):
        extract_dicom_slice_headers(mf_slices)
    with pytest.raises(DicomError, match="đa khung|NumberOfFrames"):
        inspect_dicom_geometry_and_calibration(mf_slices, max_spacing_rel_tol=0.05)

    # Also reject mapping inputs declaring NumberOfFrames > 1
    mf_maps = [
        {
            "ImagePositionPatient": [0.0, 0.0, float(k)],
            "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "PixelSpacing": [0.5, 0.5],
            "NumberOfFrames": 2,
        }
        for k in range(3)
    ]
    with pytest.raises(DicomError, match="đa khung|NumberOfFrames"):
        extract_dicom_slice_headers(mf_maps)


def test_p2_5_forged_reverse_order_flags_rejected_in_qc_validation_and_summary() -> None:
    # Slices stored in descending Z -> slice_order == (2, 1, 0), was_reordered=True, was_reversed=True
    rev_slices = [
        _make_dicom_slice(z_mm=float(2 - k) * 0.5, instance_number=k + 1)
        for k in range(3)
    ]
    qc = inspect_dicom_geometry_and_calibration(rev_slices, max_spacing_rel_tol=0.05)
    assert qc.slice_order == (2, 1, 0)
    assert qc.was_reordered is True
    assert qc.was_reversed is True

    # Forge: clear reverse-order flags to (False, False) while keeping slice_order=(2, 1, 0)
    with pytest.raises(DicomError, match="was_reordered|was_reversed"):
        replace(qc, was_reordered=False, was_reversed=False)
    forged_qc = inspect_dicom_geometry_and_calibration(rev_slices, max_spacing_rel_tol=0.05)
    object.__setattr__(forged_qc, "was_reordered", False)
    object.__setattr__(forged_qc, "was_reversed", False)
    with pytest.raises(DicomError, match="was_reordered|was_reversed"):
        validate_dicom_geometry_qc(forged_qc)
    with pytest.raises(ClinicImportError, match="DicomGeometryQC|was_reordered|was_reversed"):
        dicom_geometry_qc_summary(forged_qc)


# =============================================================================
# Cluster C — V2-87 Parametric Implant & 360° Cortical Bone Envelope
# (P1-6, P1-7, P2-6, P2-7, P3-1)
# =============================================================================


def test_p1_6_high_res_0_125mm_single_voxel_fenestration_never_stepped_over() -> None:
    # Exact Astra repro: 0.125 mm spacing, single-voxel cortical fenestration [:, 32, 49] = False
    # Center implant at voxel (32, 32) -> (4.0, 4.0, 1.0) mm; radius = 2.0 mm (16 voxels);
    # +X surface is at i = 32 + 16 = 48; voxel i = 49 is at radial distance 0.125 mm from surface!
    spacing = 0.125
    mask = np.zeros((100, 65, 65), dtype=bool)
    # Bone block of radius ~3.5 mm (28 voxels) around i=32, j=32, covering k=4..95
    jj, ii = np.ogrid[:65, :65]
    bone_2d = ((ii - 32) ** 2 + (jj - 32) ** 2) <= (28 ** 2)
    mask[4:96, :, :] = bone_2d[None, :, :]
    # Carve single-voxel fenestration at j=32, i=49 across depth!
    mask[:, 32, 49] = False

    aff = np.diag([spacing, spacing, spacing, 1.0])
    pose = _se3(np.eye(3), (32 * spacing, 32 * spacing, 8 * spacing))

    env = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=8.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        step_mm=0.25,  # default coarse step MUST be clamped to <= 0.5 * 0.125 = 0.0625 mm!
        n_angles=36,
        n_depths=16,
        mask_certified=True,
    )
    assert env.step_mm <= 0.5 * spacing + 1e-12
    assert env.status == "FAIL"
    assert env.min_wall_mm is not None and env.min_wall_mm < 0.15
    summary = implant_bone_envelope_summary(env)
    assert summary["status"] == "FAIL"
    json.dumps(summary, allow_nan=False)


def test_p1_7_flared_coronal_collar_uses_exact_depth_varying_radius() -> None:
    # Exact Astra repro: 4/4/10, collar_height=2, platform_diameter=5 -> at depth=1 mm, r(1.0) = 2.25 mm (NOT 2.0 mm!).
    # Build a bone cylinder of exact radius 3.0625 mm around the implant axis ->
    # at depth 1.0 mm, true wall = 3.0625 - 2.25 = 0.8125 mm (< 1.0 -> FAIL),
    # whereas constant r=2.0 would falsely report 1.0625 mm (PASS!).
    spec = ParametricImplantSpec(
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        collar_height_mm=2.0,
        platform_diameter_mm=5.0,
    )
    assert spec.radius_at_depth(1.0) == pytest.approx(2.25, abs=1e-12)

    spacing = 0.125
    # Voxel centers at (i - 40)*0.125; bone for |x|,|y| <= 24*0.125 = 3.0 mm -> trilinear 0.5 crossing at 3.0625 mm!
    mask = np.zeros((104, 81, 81), dtype=bool)
    mask[4:100, 16:65, 16:65] = True  # i in [16..64], center 40 -> half-width 24.5 * 0.125 = 3.0625 mm
    aff = np.diag([spacing, spacing, spacing, 1.0])
    pose = _se3(np.eye(3), (40 * spacing, 40 * spacing, 10 * spacing))

    # With flared collar spec -> at coronal depth ~1 mm, radius=2.25 -> wall ~0.8125 < 1.0 -> FAIL!
    env_flared = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        spec=spec,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        step_mm=0.0625,
        n_angles=4,
        n_depths=5,  # centers at z = 1.0, 3.0, 5.0, 7.0, 9.0 mm -> hits z = 1.0 exactly!
        mask_certified=True,
    )
    assert env_flared.status == "FAIL"
    assert env_flared.min_wall_mm == pytest.approx(0.8125, abs=1e-6)

    # Also works via keyword args collar_height_mm & platform_diameter_mm
    env_kw = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        collar_height_mm=2.0,
        platform_diameter_mm=5.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        step_mm=0.0625,
        n_angles=4,
        n_depths=5,
        mask_certified=True,
    )
    assert env_kw.status == "FAIL"
    assert env_kw.min_wall_mm == pytest.approx(0.8125, abs=1e-6)

    # Without flared collar (straight cylinder r=2.0), wall is 3.0625 - 2.0 = 1.0625 -> PASS!
    env_straight = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        step_mm=0.0625,
        n_angles=4,
        n_depths=5,
        mask_certified=True,
    )
    assert env_straight.status == "PASS"
    assert env_straight.min_wall_mm == pytest.approx(1.0625, abs=1e-6)


def test_p2_6_exact_threshold_se3_1000mm_drift_never_flips_pass_to_fail() -> None:
    # Exact boundary: bone half-width = 24.5 * 0.125 = 3.0625, r = 2.0 -> wall = 1.0625 == min_wall_thickness_mm!
    spacing = 0.125
    mask = np.zeros((64, 81, 81), dtype=bool)
    mask[4:60, 16:65, 16:65] = True
    aff0 = np.diag([spacing, spacing, spacing, 1.0])
    pose0 = _se3(np.eye(3), (40 * spacing, 40 * spacing, 8 * spacing))

    env0 = evaluate_peri_implant_bone_envelope(
        pose0,
        bone_mask=mask,
        bone_affine=aff0,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=5.0,
        min_wall_thickness_mm=1.0625,
        max_probe_mm=1.5,
        step_mm=0.0625,
        n_angles=4,
        n_depths=5,
        mask_certified=True,
    )
    assert env0.status == "PASS"

    # Apply non-trivial SO(3) rotation + 1000 mm translation
    ang = 0.731
    rot = _rot_z(math.cos(ang), math.sin(ang))
    tf = _se3(rot, (600.0, -800.0, 500.0))
    env1 = evaluate_peri_implant_bone_envelope(
        tf @ pose0,
        bone_mask=mask,
        bone_affine=tf @ aff0,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=5.0,
        min_wall_thickness_mm=1.0625,
        max_probe_mm=1.5,
        step_mm=0.0625,
        n_angles=4,
        n_depths=5,
        mask_certified=True,
    )
    assert env1.status == "PASS"
    assert env1.below_min_wall_fraction == 0.0
    summary1 = implant_bone_envelope_summary(env1)
    assert summary1["status"] == "PASS"


def test_p2_7_total_ray_sample_budget_cap_blocks_oom_allocation() -> None:
    # Exact Astra repro: individually-valid maxima 720 * 256 * 10001 -> must fail closed with BoneAuditError, NOT OOM!
    mask = np.ones((8, 8, 8), dtype=bool)
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    pose = _se3(np.eye(3), (2.0, 2.0, 1.0))
    with pytest.raises(BoneAuditError, match="total ray samples|exceeds cap"):
        evaluate_peri_implant_bone_envelope(
            pose,
            bone_mask=mask,
            bone_affine=aff,
            diameter_mm=4.0,
            apical_diameter_mm=4.0,
            length_mm=10.0,
            min_wall_thickness_mm=1.0,
            max_probe_mm=10.0,
            step_mm=0.001,
            n_angles=720,
            n_depths=256,
            mask_certified=True,
        )


def test_p3_1_forged_saturated_ray_count_rejected_in_summary() -> None:
    spacing = 0.25
    mask = np.zeros((48, 41, 41), dtype=bool)
    mask[4:44, 7:34, 7:34] = True  # half-width = 13.5 * 0.25 = 3.375 -> wall = 1.375 < max_probe 2.0
    aff = np.diag([spacing, spacing, spacing, 1.0])
    pose = _se3(np.eye(3), (20 * spacing, 20 * spacing, 8 * spacing))
    env = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=6.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=2.0,
        step_mm=0.125,
        n_angles=4,
        n_depths=4,
        mask_certified=True,
    )
    assert env.status == "PASS"
    assert env.probe_saturated_rays == 0
    assert env.min_wall_mm is not None and env.min_wall_mm < 2.0

    # Forge probe_saturated_rays == total_rays while min_wall_mm < max_probe_mm
    forged_all_sat = replace(env, probe_saturated_rays=env.total_rays)
    with pytest.raises(PlacementEditError, match="probe_saturated_rays"):
        implant_bone_envelope_summary(forged_all_sat)

    # Forge partial saturation exceeding mathematical mean bound
    forged_partial_sat = replace(env, probe_saturated_rays=env.total_rays - 1)
    with pytest.raises(PlacementEditError, match="probe_saturated_rays"):
        implant_bone_envelope_summary(forged_partial_sat)


# =============================================================================
# Cluster D — V2-89 Drill Kinematics & Chairside Checklist (P1-8, P1-9, P1-10)
# =============================================================================


def test_p1_8_positive_axial_drill_overrun_subtracted_from_apical_clearance() -> None:
    # Exact Astra repro: planned depth 17.0 (10 + 7 + 0), drill 17.2 (+0.2 overrun within tol 0.5),
    # rad_clear=0.0, measured_critical_clearance=2.1, required=2.0 -> 2.1 - 0.2 = 1.9 < 2.0 -> FAIL!
    kin = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=7.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=0.0,
        drill_active_length_mm=17.2,
        radial_clearance_mm=0.0,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.5,
        measured_critical_clearance_mm=2.1,
        crest_to_sleeve_bottom_mm=2.0,
        implant_id="IMP-46",
    )
    assert kin.stack_delta_mm == pytest.approx(0.2, abs=1e-12)
    assert kin.effective_worst_case_clearance_mm == pytest.approx(1.9, abs=1e-12)
    assert kin.safety_status == "FAIL"

    # Forging effective clearance back to 2.1 / PASS MUST be caught by replace/__post_init__, validate(), and report block!
    with pytest.raises(DrillProtocolError):
        replace(kin, effective_worst_case_clearance_mm=2.1, safety_status="PASS")
    forged = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=7.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=0.0,
        drill_active_length_mm=17.2,
        radial_clearance_mm=0.0,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.5,
        measured_critical_clearance_mm=2.1,
        crest_to_sleeve_bottom_mm=2.0,
        implant_id="IMP-46",
    )
    object.__setattr__(forged, "effective_worst_case_clearance_mm", 2.1)
    object.__setattr__(forged, "safety_status", "PASS")
    with pytest.raises(DrillProtocolError):
        forged.validate()
    with pytest.raises(DrillProtocolError):
        build_guided_kinematics_report_block([forged])

    # Exact boundary: 2.2 - 0.2 == 2.0 -> PASS
    kin_edge = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=7.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=0.0,
        drill_active_length_mm=17.2,
        radial_clearance_mm=0.0,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.5,
        measured_critical_clearance_mm=2.2,
        crest_to_sleeve_bottom_mm=2.0,
        implant_id="IMP-46",
    )
    assert kin_edge.effective_worst_case_clearance_mm == pytest.approx(2.0, abs=1e-12)
    assert kin_edge.safety_status == "PASS"

    # Negative stack_delta (-0.2 under-drilling) must NOT inflate clearance above measured (conservative!)
    kin_under = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=7.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=0.0,
        drill_active_length_mm=16.8,
        radial_clearance_mm=0.0,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.5,
        measured_critical_clearance_mm=1.95,
        crest_to_sleeve_bottom_mm=2.0,
        implant_id="IMP-46",
    )
    assert kin_under.effective_worst_case_clearance_mm == pytest.approx(1.95, abs=1e-12)
    assert kin_under.safety_status == "FAIL"


def test_p1_9_unmeasured_crest_to_sleeve_bottom_never_passes_checklist() -> None:
    kin_no_crest = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=7.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=0.0,
        drill_active_length_mm=17.0,
        radial_clearance_mm=0.05,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.2,
        measured_critical_clearance_mm=4.0,
        crest_to_sleeve_bottom_mm=None,
        implant_id="IMP-36",
    )
    assert kin_no_crest.safety_status == "PASS"

    chk = guided_kinematics_preop_checklist([kin_no_crest])
    assert chk["status"] == "UNKNOWN"
    drill_item = next(it for it in chk["items"] if it["id"] == "drill_stack_length")
    assert drill_item["status"] == "UNKNOWN"
    assert drill_item["required"] is True
    assert any("crest_to_sleeve_bottom_mm" in r for r in chk["blocking_reasons"])
    json.dumps(chk, allow_nan=False, ensure_ascii=False)

    # With measured crest_to_sleeve_bottom_mm >= 0 -> PASS
    kin_ok = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=7.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=0.0,
        drill_active_length_mm=17.0,
        radial_clearance_mm=0.05,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.2,
        measured_critical_clearance_mm=4.0,
        crest_to_sleeve_bottom_mm=2.0,
        implant_id="IMP-36",
    )
    chk_ok = guided_kinematics_preop_checklist([kin_ok])
    assert chk_ok["status"] == "PASS"


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens", "exc_cls"),
    [
        ("pin-PatientID=SYNTH", ("SYNTH", "PatientID"), ValueError),
        ("IMP_PatientName:NguyenA", ("NguyenA", "PatientName"), ValueError),
        ("site.DOB=1991-04-12", ("1991", "DOB"), ValueError),
        ("site-Ngày sinh: 05/06/1988", ("05/06/1988", "Ngày sinh"), ValueError),
        ("site-Nga\u0300y sinh: 05/06/1988", ("05/06/1988",), ValueError),
        ("IMP_Ho_Ten:TranB", ("TranB", "Ho_Ten"), ValueError),
        ("IMP-Benh_Nhan=LeC", ("LeC", "Benh_Nhan"), ValueError),
        ("pin-MRN=77889", ("77889", "MRN"), ValueError),
        ("IMP-850 HU", ("850 HU", "850"), BoneQualityError),
        ("IMP-Misch D2", ("Misch", "D2"), BoneQualityError),
        ("PatientBirthDate=20000101", ("20000101", "PatientBirthDate"), ValueError),
        ('{"PatientName":"X"}', ("PatientName",), ValueError),
        ('"PatientID":"12345"', ("12345", "PatientID"), ValueError),
        ("PatientSex=M", ("PatientSex",), ValueError),
        ("PatientAge=45Y", ("45Y", "PatientAge"), ValueError),
        ("PatientAddress=123 Main", ("123 Main", "PatientAddress"), ValueError),
        ("PatientPhone=5550199", ("5550199", "PatientPhone"), ValueError),
        ("PatientComments=secret", ("secret", "PatientComments"), ValueError),
        ("OtherPatientIDs=999", ("999", "OtherPatientIDs"), ValueError),
        ("BirthDate=19900101", ("19900101", "BirthDate"), ValueError),
        ("fooPatientBirthDate", ("PatientBirthDate",), ValueError),
        ("IMP_091_234_5678", ("091_234_5678",), ValueError),
        ("HU_CALIBRATED", ("HU_CALIBRATED", "HU"), BoneQualityError),
        ("H.U.", ("H.U.",), BoneQualityError),
        ("D_2", ("D_2",), BoneQualityError),
    ],
)
def test_p1_10_delimiter_prefixed_phi_and_f06_blocked_zero_echo(
    bad_id: str,
    secret_tokens: tuple[str, ...],
    exc_cls: type[Exception],
) -> None:
    kin = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=7.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=0.0,
        drill_active_length_mm=17.0,
        radial_clearance_mm=0.05,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.2,
        measured_critical_clearance_mm=4.0,
        crest_to_sleeve_bottom_mm=2.0,
        implant_id=bad_id,
    )
    with pytest.raises(exc_cls) as exc_rep:
        build_guided_kinematics_report_block([kin])
    for tok in secret_tokens:
        assert tok not in str(exc_rep.value)

    with pytest.raises(exc_cls) as exc_chk:
        guided_kinematics_preop_checklist([kin])
    for tok in secret_tokens:
        assert tok not in str(exc_chk.value)


# =============================================================================
# Real Demo Bundles Smoke (real_lower & real_upper) + ReviewGraph Immutability
# =============================================================================


@pytest.mark.parametrize("case_name", ["real_lower", "real_upper"])
def test_real_cases_smoke_envelope_pins_and_review_graph_immutable(case_name: str) -> None:
    bundle_root = Path(
        os.environ.get(
            "IMPLANTVN_DEMO_BUNDLE_DIR",
            str(_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"),
        )
    )
    case_dir = bundle_root / case_name
    if not case_dir.exists():
        pytest.skip(f"Demo bundle {case_dir} not present")

    bundle = attach_segmentation(load_real_bundle(case_dir), load_segmentation(case_dir))
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    spacing = tuple(float(x) for x in np.linalg.norm(affine[:3, :3], axis=0))

    # Select mandible or maxilla bone mask from bundle masks
    bone_arr = None
    for lbl_key in ("mandible", "maxilla_skull", "bone"):
        if lbl_key in bundle.masks:
            cand = bundle.masks[lbl_key]
            bone_arr = np.asarray(cand.data if hasattr(cand, "data") else cand, dtype=bool)
            if bool(bone_arr.any()):
                break
    if bone_arr is None or not bool(bone_arr.any()):
        for raw_mask in bundle.masks.values():
            cand = np.asarray(raw_mask.data if hasattr(raw_mask, "data") else raw_mask, dtype=bool)
            if bool(cand.any()):
                bone_arr = cand
                break
    assert bone_arr is not None and bool(bone_arr.any())

    coords = np.argwhere(bone_arr)
    k_mid, j_mid, i_mid = coords[len(coords) // 2]
    center_lps = (affine @ np.array([float(i_mid), float(j_mid), float(k_mid), 1.0]))[:3]
    pose = _se3(np.eye(3), tuple(center_lps.tolist()))

    # 1. Bone envelope with flared collar spec runs cleanly and serializes JSON allow_nan=False
    spec = ParametricImplantSpec(
        diameter_mm=4.0,
        apical_diameter_mm=3.5,
        length_mm=10.0,
        collar_height_mm=1.5,
        platform_diameter_mm=4.5,
    )
    env = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=bone_arr,
        bone_affine=affine,
        spec=spec,
        min_wall_thickness_mm=1.0,
        max_probe_mm=3.0,
        step_mm=0.25,
        n_angles=12,
        n_depths=6,
        mask_certified=False,
    )
    assert env.status == "UNKNOWN"
    assert env.step_mm <= 0.5 * float(min(spacing)) + 1e-12
    env_sum = implant_bone_envelope_summary(env)
    json.dumps(env_sum, allow_nan=False)

    # 2. Fixation pin with root target & bone mask + diagnostics
    pin = FixationPinSpec("PIN-REAL", tuple(center_lps.tolist()), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=6.0)
    root = {
        "root_id": "adjacent_root",
        "points_lps": [
            (float(center_lps[0] + 6.0), float(center_lps[1]), float(center_lps[2])),
            (float(center_lps[0] + 6.0), float(center_lps[1]), float(center_lps[2] + 6.0)),
        ],
        "radius_mm": 1.5,
    }
    pin_rep = evaluate_guide_fixation_pins(
        [pin],
        root_targets=[root],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
        min_pin_to_root_clearance_mm=1.5,
        min_bone_engagement_mm=2.0,
        bone_mask=bone_arr,
        bone_affine=affine,
    )
    pin_diag = fixation_pin_diagnostics(pin_rep)
    json.dumps(pin_diag, allow_nan=False)

    # 3. WorkflowGate / ReviewGraph remains 100% immutable across checklist check
    gate = WorkflowGate()
    snap_before = (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        copy.deepcopy(gate.graph.log),
    )
    kin = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=7.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=0.0,
        drill_active_length_mm=17.0,
        radial_clearance_mm=0.05,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.2,
        measured_critical_clearance_mm=3.5,
        crest_to_sleeve_bottom_mm=2.0,
        implant_id="IMP-REAL",
    )
    chk = guided_kinematics_preop_checklist([kin])
    assert chk["status"] == "PASS"
    snap_after = (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        copy.deepcopy(gate.graph.log),
    )
    assert snap_after == snap_before


# =============================================================================
# AUDIT-V297 R2 Regression Tests (P1-1, P2-1, P2-2, P3-1, P3-2)
# =============================================================================


def test_r2_p2_1_spec_rejects_conflicting_or_invalid_collar_platform_dome_kwargs() -> None:
    spacing = 0.25
    mask = np.zeros((48, 41, 41), dtype=bool)
    mask[4:44, 7:34, 7:34] = True
    aff = np.diag([spacing, spacing, spacing, 1.0])
    pose = _se3(np.eye(3), (20 * spacing, 20 * spacing, 8 * spacing))
    straight_spec = ParametricImplantSpec(diameter_mm=4.0, apical_diameter_mm=4.0, length_mm=6.0)

    for bad_kw in (
        {"collar_height_mm": 2.0},
        {"platform_diameter_mm": 5.0},
        {"apical_dome_height_mm": 1.0},
        {"collar_height_mm": float("nan")},
        {"collar_height_mm": True},
        {"collar_height_mm": -99.0},
        {"platform_diameter_mm": float("inf")},
        {"platform_diameter_mm": False},
        {"apical_dome_height_mm": -1.0},
    ):
        with pytest.raises(BoneAuditError):
            evaluate_peri_implant_bone_envelope(
                pose,
                bone_mask=mask,
                bone_affine=aff,
                spec=straight_spec,
                min_wall_thickness_mm=1.0,
                max_probe_mm=2.0,
                n_angles=4,
                n_depths=4,
                mask_certified=True,
                **bad_kw,
            )

    # Matching explicit collar/platform/dome kwargs with spec succeeds cleanly
    flared_spec = ParametricImplantSpec(
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=6.0,
        collar_height_mm=1.5,
        platform_diameter_mm=4.5,
        apical_dome_height_mm=0.5,
    )
    env_ok = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        spec=flared_spec,
        collar_height_mm=1.5,
        platform_diameter_mm=4.5,
        apical_dome_height_mm=0.5,
        min_wall_thickness_mm=1.0,
        max_probe_mm=2.0,
        n_angles=4,
        n_depths=4,
        mask_certified=True,
    )
    assert env_ok.status == "PASS"


def test_r2_p2_2_mixed_ct_mr_ct_series_propagates_gv_uncalibrated_consistently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mixed_slices = [
        _make_dicom_slice(z_mm=0.0, instance_number=1, modality="CT", rescale_type="HU"),
        _make_dicom_slice(z_mm=0.5, instance_number=2, modality="MR", rescale_type="HU"),
        _make_dicom_slice(z_mm=1.0, instance_number=3, modality="CT", rescale_type="HU"),
    ]
    series_dir = _write_dicom_series(tmp_path / "mixed_ct_mr_ct", mixed_slices)
    loaded = load_series(series_dir)
    cal = loaded.provenance["calibration_provenance"]
    assert cal["reason_code"] == "NON_CT_MODALITY"
    assert cal["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
    assert loaded.provenance["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED

    verts = np.array(
        [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    ios_path = tmp_path / "ios_mixed.stl"
    write_stl_binary(ios_path, verts, faces, note="v2_97_r2")
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_mixed"))
    res = import_clinic_case(series_dir, ios_path, jaw="lower", fdi=46)
    meta = json.loads((res.out_dir / "meta.json").read_text(encoding="utf-8"))
    assert res.meta["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
    assert meta["info"]["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED


def test_r2_p3_1_root_target_rejects_ambiguous_crown_lps_and_coronal_lps() -> None:
    pin = FixationPinSpec("PIN-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    ambiguous_root = {
        "root_id": "tooth_45",
        "crown_lps": [4.0, 0.0, 0.0],
        "coronal_lps": [1.0, 0.0, 0.0],
        "apex_lps": [4.0, 0.0, 10.0],
        "radius_mm": 1.5,
    }
    with pytest.raises(GuideError, match="crown_lps.*coronal_lps"):
        evaluate_fixation_pin_clearances(
            [pin],
            root_targets=[ambiguous_root],
            min_pin_to_implant_mm=2.0,
            min_pin_to_pin_mm=3.0,
            min_pin_to_canal_mm=2.0,
            min_pin_to_sleeve_mm=1.5,
            min_pin_to_root_clearance_mm=1.5,
        )


def test_r2_p3_2_boss_inscribed_bore_radius_is_monotonically_non_decreasing() -> None:
    pin = FixationPinSpec("PIN-MONO", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    apothems: List[float] = []
    for r_bore in (1.00, 1.05, 1.08, 1.085, 1.15):
        verts, _ = build_fixation_pin_boss_mesh(
            pin,
            boss_outer_radius_mm=3.0,
            bore_radius_mm=r_bore,
            boss_length_mm=5.0,
            n_segments=8,
        )
        inner_ring = verts[:8, :2]
        min_apothem = min(
            float(np.linalg.norm(0.5 * (inner_ring[i] + inner_ring[(i + 1) % 8])))
            for i in range(8)
        )
        assert min_apothem >= pin.radius_mm - 1e-12
        apothems.append(min_apothem)
    for prev, curr in zip(apothems, apothems[1:]):
        assert curr >= prev - 1e-12

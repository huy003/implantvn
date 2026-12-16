"""V2-104 regression & adversarial suite closing ALL 12 GPT-6.3 Astra XA-W14B1 findings for #100 (V2-97).

Covers:
  Blocking P1 (5):
    - P1-05: Exact voxel-grid trilinear ray tracing catches sub-step shifted 0.125 mm cortical fenestrations
             (exact first 0.5 crossing at s = 7/96 = 0.072916666... FAIL, 560/576 saturated) + work-budget fail-closed.
    - P1-06: Flared collar height = 1.0 mm (or partial-miss / converging collar) never skipped by coarse n_depths = 5.
    - P1-07: Order-independent per-slice (Manufacturer, ManufacturerModelName) reduction vetoes HU_calibrated_CT
             on Carestream CS + ["X", "8100", "X"] across all slice/file permutations in both loader and QC.
    - P1-08: Conflicting root geometry (radius_mm + diameter_mm; points + points_lps / centerline aliases) fails closed
             for both mappings and attribute objects before extracting values.
    - P1-10: OtherPatientNames=SYN, AccessionNumber, StudyID, separator-obfuscated SITE-Pa.tientName-SYN,
             bidi/format Unicode, and colon/semicolon/pipe digit runs blocked with 0 echo in report & checklist.
  Non-blocking P2 (4):
    - P2-05: Exact Fraction segment displacement selected BEFORE float64 subtraction at L = 2**60 and 2**600
             so crossing pins meet at (3, 4, 0) -> -2.0 COLLISION in evaluator and diagnostics.
    - P2-06: Dropping a colliding root row or omitting root_target_manifest fails closed in fixation_pin_diagnostics.
    - P2-07: Joint per-frame (slope, intercept) pairs prevent phantom calibration (2, -500) or (1, -10) from
             promoting heterogeneous [(1, -1024), (3, -10), (1, -1024)] US series to HU_calibrated_CT.
    - P2-09: Embedded F06 labels (SITEhu_850, SITEd2, SITEHU850, SITED2, GV_850, 850GV, H_U, D__2) rejected
             with BoneQualityError and 0 echo across drill report & chairside checklist while clean IDs pass.
  Narrow P3 (3):
    - P3-01: Pin classification computed on exact geometry BEFORE display tolerance comparison (2.9999995 -> 3.0 PASS rejected).
    - P3-02: Reverse saturation implication & per-sector probe_saturated_rays sum block erasing 576/576 -> 0/576
             and partial 560/576 -> 0/576.
    - P3-03: Shared validate_envelope_sample_budget rejects step_mm=0.000375 (2,304,576 > 2,000,000) in summary too.
"""
from __future__ import annotations

from dataclasses import replace
import itertools
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_ROOT = _ROOT / "slicer" / "ImplantVN"
if str(_SLICER_ROOT) not in sys.path:
    sys.path.insert(0, str(_SLICER_ROOT))

from ivn.bone_audit import (
    BoneAuditError,
    evaluate_peri_implant_bone_envelope,
    validate_envelope_sample_budget,
)
from ivn.bone_quality import (
    BoneQualityError,
    INTENSITY_UNIT_GV_UNCALIBRATED,
    INTENSITY_UNIT_HU_CALIBRATED_CT,
    classify_intensity_calibration,
)
from ivn.catalog_select import ParametricImplantSpec
from ivn.drill_protocol import DrillProtocolError, verify_guided_stack_kinematics
from ivn.geom.dicom_io import (
    DicomError,
    inspect_dicom_geometry_and_calibration,
    load_series,
    validate_dicom_geometry_qc,
)
from ivn.guide import (
    FixationPinSpec,
    GuideError,
    ImplantPlan,
    evaluate_fixation_pin_clearances,
)
from ivn.report_data import build_guided_kinematics_report_block
from ImplantVNLib.logic.chairside_export import guided_kinematics_preop_checklist
from ImplantVNLib.logic.clinic_case_import import ClinicImportError, dicom_geometry_qc_summary
from ImplantVNLib.logic.guide_export_step import GuidePipelineError, fixation_pin_diagnostics
from ImplantVNLib.logic.implant_edit import PlacementEditError, implant_bone_envelope_summary
from ImplantVNLib.logic.real_sample import attach_segmentation, load_real_bundle
from ImplantVNLib.logic.real_segmentation import load_segmentation


# ---------------------------------------------------------------------------
# Local Helpers
# ---------------------------------------------------------------------------


def _se3(rot: np.ndarray, trans: Sequence[float]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = np.asarray(rot, dtype=np.float64)
    m[:3, 3] = np.asarray(trans, dtype=np.float64)
    return m


def _rot_z(cos_t: float, sin_t: float) -> np.ndarray:
    return np.array(
        [[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _make_dicom_slice(
    z_mm: float,
    *,
    instance_number: int,
    manufacturer: Any = "Siemens",
    model: Any = "SOMATOM",
    modality: str = "CT",
    rescale_type: Optional[str] = "HU",
    rescale_slope: float = 1.0,
    rescale_intercept: float = -1024.0,
    series_uid: str = "1.2.826.0.1.3680043.8.498.1040001",
    study_uid: str = "1.2.826.0.1.3680043.8.498.1040000",
) -> FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = modality
    ds.Manufacturer = manufacturer
    ds.ManufacturerModelName = model
    ds.Rows = 8
    ds.Columns = 8
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 0.5
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.ImagePositionPatient = [0.0, 0.0, float(z_mm)]
    ds.InstanceNumber = int(instance_number)
    ds.RescaleSlope = float(rescale_slope)
    ds.RescaleIntercept = float(rescale_intercept)
    if rescale_type is not None:
        ds.RescaleType = rescale_type
    arr = np.full((8, 8), 100, dtype=np.int16)
    ds.PixelData = arr.tobytes()
    return ds


def _write_dicom_series(folder: Path, slices: Sequence[FileDataset], filenames: Optional[Sequence[str]] = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for idx, ds in enumerate(slices):
        name = filenames[idx] if filenames is not None else f"slice_{idx:03d}.dcm"
        pydicom.dcmwrite(str(folder / name), ds, enforce_file_format=True)
    return folder


def _base_drill_kwargs(**overrides: Any) -> Dict[str, Any]:
    kw: Dict[str, Any] = {
        "implant_length_mm": 10.0,
        "sleeve_offset_mm": 7.0,
        "sleeve_guide_length_mm": 4.0,
        "stop_collar_mm": 0.0,
        "drill_active_length_mm": 17.0,
        "radial_clearance_mm": 0.05,
        "required_critical_clearance_mm": 2.0,
        "stack_tolerance_mm": 0.2,
        "measured_critical_clearance_mm": 4.0,
        "crest_to_sleeve_bottom_mm": 2.0,
        "implant_id": "IMP-46",
    }
    kw.update(overrides)
    return kw


# =============================================================================
# P1-05 · Exact trilinear ray tracing catches shifted 0.125 mm cortical defect
# =============================================================================


def test_p1_05_exact_trilinear_ray_catches_shifted_0125mm_defect_and_se3_invariant() -> None:
    # Exact Astra P1-05 repro:
    # All-true mask [100, 65, 65], mask[:, 32, 49] = False, spacing 0.125,
    # platform (4.03125, 4.05, 1.0), diameters 4, length 8, 36 angles x 16 depths,
    # wall limit 1.0, probe 1.5, requested step 0.25.
    mask = np.ones((100, 65, 65), dtype=bool)
    mask[:, 32, 49] = False
    spacing = 0.125
    aff = np.diag([spacing, spacing, spacing, 1.0])
    pose = _se3(np.eye(3), (4.03125, 4.05, 1.0))

    env = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=8.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        n_angles=36,
        n_depths=16,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env.status == "FAIL"
    assert env.min_wall_mm == pytest.approx(7.0 / 96.0, abs=1e-9)
    assert env.probe_saturated_rays == 560
    assert env.total_rays == 576
    assert sum(int(s.probe_saturated_rays) for s in env.sectors) == 560

    summ = implant_bone_envelope_summary(env)
    assert summ["status"] == "FAIL"
    assert summ["min_wall_mm"] == pytest.approx(7.0 / 96.0, abs=1e-9)
    assert summ["probe_saturated_rays"] == 560
    json.dumps(summ, allow_nan=False)

    # SE(3) 1000 mm invariance under rotation + large translation
    rot = _rot_z(0.6, 0.8)
    shift = np.array([600.0, 800.0, -400.0], dtype=np.float64)
    rigid = _se3(rot, shift)
    env_rigid = evaluate_peri_implant_bone_envelope(
        rigid @ pose,
        bone_mask=mask,
        bone_affine=rigid @ aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=8.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        n_angles=36,
        n_depths=16,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env_rigid.status == "FAIL"
    assert env_rigid.min_wall_mm == pytest.approx(7.0 / 96.0, abs=1e-9)
    assert env_rigid.probe_saturated_rays == 560


def test_p1_05_cubic_interior_dip_trilinear_minimum_detected() -> None:
    # Diagonal ray crossing cell (14, 14, 10) at w=0.25 with corners (15,14,*)=0, (14,15,*)=0,
    # and (14,14,11)=0 gives f(0)=0.75, f(1)=1.0, and interior minimum f(0.5)=0.4375 < 0.5!
    mask = np.ones((24, 24, 24), dtype=bool)
    mask[8:16, 14, 15] = False
    mask[8:16, 15, 14] = False
    mask[11, 14, 14] = False
    aff = np.diag([0.2, 0.2, 0.2, 1.0])
    # Center at (10, 10), z=2.05 (k=10.25 -> w=0.25 in cell k0=10); diameter 1.0 (r=0.5).
    # Ray along +45 deg enters cell (14, 14, 10) at (u,v)=(0,0) with s = 0.8*sqrt(2) - 0.5 = 0.63137.
    # Exact first 0.5 crossing inside cell (14,14,10) occurs strictly before s = 0.63137 + 0.1*sqrt(2) = 0.7728!
    pose = _se3(np.eye(3), (2.0, 2.0, 2.05))
    env = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        diameter_mm=1.0,
        apical_diameter_mm=1.0,
        length_mm=0.001,
        min_wall_thickness_mm=1.2,
        max_probe_mm=1.5,
        n_angles=8,
        n_depths=1,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env.status == "FAIL"
    assert env.min_wall_mm is not None and env.min_wall_mm < 0.80


# =============================================================================
# P1-06 · Flared collar (height=1 mm) never falls outside sampled depths
# =============================================================================


@pytest.mark.parametrize("collar_h", [1.0, 1.05, 1.5, 1.9, 0.4])
def test_p1_06_flared_collar_covered_even_at_default_five_depths(collar_h: float) -> None:
    # Exact Astra P1-06 repro: test_p1_7 mask & pose with collar_height = 1.0 (and partial-miss heights)
    spacing = 0.125
    mask = np.zeros((104, 81, 81), dtype=bool)
    mask[4:100, 16:65, 16:65] = True  # half-width = 24.5 * 0.125 = 3.0625 mm
    aff = np.diag([spacing, spacing, spacing, 1.0])
    pose = _se3(np.eye(3), (40 * spacing, 40 * spacing, 10 * spacing))

    spec = ParametricImplantSpec(
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        collar_height_mm=collar_h,
        platform_diameter_mm=5.0,
    )
    env = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        spec=spec,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        step_mm=0.0625,
        n_angles=4,
        n_depths=5,  # default five uniform band centers [1, 3, 5, 7, 9]
        mask_certified=True,
    )
    assert env.status == "FAIL"
    # Coronal top z=0 has radius 2.5 -> wall = 3.0625 - 2.5 = 0.5625 <= 0.8125!
    assert env.min_wall_mm == pytest.approx(0.5625, abs=1e-6)
    summ = implant_bone_envelope_summary(env)
    assert summ["status"] == "FAIL"
    assert summ["min_wall_mm"] == pytest.approx(0.5625, abs=1e-6)


def test_p1_06_converging_collar_junction_sampled_at_coarse_depths() -> None:
    # Converging bevel (platform=3.0 < body=4.4, collar_height=2.0, tapered apical=3.0)
    # Peak radius 2.2 occurs precisely at the collar/body junction z=2.0!
    spacing = 0.125
    mask = np.zeros((104, 81, 81), dtype=bool)
    mask[4:100, 16:65, 16:65] = True  # half-width = 3.0625 mm
    aff = np.diag([spacing, spacing, spacing, 1.0])
    pose = _se3(np.eye(3), (40 * spacing, 40 * spacing, 10 * spacing))
    spec = ParametricImplantSpec(
        diameter_mm=4.4,
        apical_diameter_mm=3.0,
        length_mm=10.0,
        collar_height_mm=2.0,
        platform_diameter_mm=3.0,
    )
    env = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        spec=spec,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        step_mm=0.0625,
        n_angles=4,
        n_depths=5,
        mask_certified=True,
    )
    # At junction z=2.0, radius=2.2 -> wall = 3.0625 - 2.2 = 0.8625 < 1.0 -> FAIL!
    assert env.status == "FAIL"
    assert env.min_wall_mm == pytest.approx(0.8625, abs=1e-6)


# =============================================================================
# P1-07 · Order-independent CBCT vendor reduction across all file permutations
# =============================================================================


def test_p1_07_file_order_never_promotes_carestream_cs_8100_to_hu(tmp_path: Path) -> None:
    # Exact Astra P1-07 repro: Manufacturer="CS", models=["X", "8100", "X"], CT/HU.
    base_slices = [
        _make_dicom_slice(
            z_mm=float(k) * 0.5,
            instance_number=k + 1,
            manufacturer="CS",
            model=mdl,
            modality="CT",
            rescale_type="HU",
        )
        for k, mdl in enumerate(["X", "8100", "X"])
    ]

    for perm_idx, perm in enumerate(itertools.permutations([0, 1, 2])):
        ordered = [base_slices[i] for i in perm]
        fnames = [f"f_{j}.dcm" for j in range(3)]
        series_dir = _write_dicom_series(tmp_path / f"perm_{perm_idx}", ordered, filenames=fnames)

        loaded = load_series(series_dir)
        qc = inspect_dicom_geometry_and_calibration(ordered, max_spacing_rel_tol=0.05)
        summ = dicom_geometry_qc_summary(qc)

        assert loaded.provenance["vendor_family"] == "carestream"
        assert loaded.provenance["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
        assert loaded.provenance["calibration_provenance"]["vendor_family"] == "carestream"
        assert loaded.provenance["calibration_provenance"]["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
        assert loaded.provenance["calibration_provenance"]["allows_misch_hu_classification"] is False

        assert qc.vendor_family == "carestream"
        assert qc.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
        assert qc.allows_misch_hu_classification is False
        assert summ["intensity_unit"] == INTENSITY_UNIT_GV_UNCALIBRATED
        assert summ["allows_misch_hu_classification"] is False
        json.dumps(summ, allow_nan=False)


# =============================================================================
# P1-08 · Conflicting root geometry rejected for mappings AND objects
# =============================================================================


def test_p1_08_conflicting_root_size_or_coordinate_representation_rejected() -> None:
    pin = FixationPinSpec("PIN-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)

    # (a) Exact Astra repro: mapping with BOTH radius_mm=1 and diameter_mm=7 -> must fail closed!
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances(
            [pin],
            root_targets=[
                {
                    "root_id": "R-CONFLICT-SIZE",
                    "points_lps": [[4.0, 0.0, 0.0], [4.0, 0.0, 10.0]],
                    "radius_mm": 1.0,
                    "diameter_mm": 7.0,
                }
            ],
            min_pin_to_implant_mm=2.0,
            min_pin_to_pin_mm=3.0,
            min_pin_to_canal_mm=2.0,
            min_pin_to_sleeve_mm=1.5,
            min_pin_to_root_clearance_mm=1.0,
        )

    # (b) Exact Astra repro: attribute object with BOTH points (x=4) and points_lps (x=1) -> must fail closed!
    class _DualCoordRoot:
        root_id = "R-DUAL-COORD"
        points = [[4.0, 0.0, 0.0], [4.0, 0.0, 10.0]]
        points_lps = [[1.0, 0.0, 0.0], [1.0, 0.0, 10.0]]
        radius_mm = 1.0

    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances(
            [pin],
            root_targets=[_DualCoordRoot()],
            min_pin_to_implant_mm=2.0,
            min_pin_to_pin_mm=3.0,
            min_pin_to_canal_mm=2.0,
            min_pin_to_sleeve_mm=1.5,
            min_pin_to_root_clearance_mm=1.0,
        )

    # (c) Attribute object with BOTH radius_mm and diameter_mm -> must fail closed!
    class _DualSizeRoot:
        root_id = "R-DUAL-SIZE"
        points_lps = [[4.0, 0.0, 0.0], [4.0, 0.0, 10.0]]
        radius_mm = 1.0
        diameter_mm = 7.0

    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances(
            [pin],
            root_targets=[_DualSizeRoot()],
            min_pin_to_implant_mm=2.0,
            min_pin_to_pin_mm=3.0,
            min_pin_to_canal_mm=2.0,
            min_pin_to_sleeve_mm=1.5,
            min_pin_to_root_clearance_mm=1.0,
        )

    # (d) Mapping with points_lps AND crown_lps/apex_lps -> must fail closed!
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances(
            [pin],
            root_targets=[
                {
                    "root_id": "R-MIXED",
                    "points_lps": [[4.0, 0.0, 0.0], [4.0, 0.0, 10.0]],
                    "crown_lps": [1.0, 0.0, 0.0],
                    "apex_lps": [1.0, 0.0, 10.0],
                    "radius_mm": 1.0,
                }
            ],
            min_pin_to_implant_mm=2.0,
            min_pin_to_pin_mm=3.0,
            min_pin_to_canal_mm=2.0,
            min_pin_to_sleeve_mm=1.5,
            min_pin_to_root_clearance_mm=1.0,
        )

    # (e) Clean single-representation root (radius=3.5 at x=4) collides (-0.5 COLLISION)
    rep_col = evaluate_fixation_pin_clearances(
        [pin],
        root_targets=[
            {
                "root_id": "R-DIAM7",
                "points_lps": [[4.0, 0.0, 0.0], [4.0, 0.0, 10.0]],
                "diameter_mm": 7.0,
            }
        ],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
        min_pin_to_root_clearance_mm=1.0,
    )
    assert rep_col.overall_status == "COLLISION"
    assert rep_col.min_root_clearance_mm == pytest.approx(-0.5, abs=1e-9)


# =============================================================================
# P1-10 & P2-09 · PHI / DICOM tokens & embedded F06 labels blocked (0 echo)
# =============================================================================


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens", "exc_cls"),
    [
        # P1-10 Astra exact repro + DICOM / separator-split PHI variants
        ("OtherPatientNames=SYN", ("OtherPatientNames", "SYN"), ValueError),
        ("OtherPatientName=SYN", ("OtherPatientName", "SYN"), ValueError),
        ("OtherPatientIDs=TEST", ("OtherPatientIDs", "TEST"), ValueError),
        ("AccessionNumber-TEST", ("AccessionNumber", "TEST"), ValueError),
        ("StudyID-SYN", ("StudyID", "SYN"), ValueError),
        ("SITE-Pa.tientName-SYN", ("Pa.tientName", "SYN"), ValueError),
        ("SITE-Patient_Names=SYN", ("Patient_Names", "SYN"), ValueError),
        ("IMP-123:456:7890", ("123:456:7890",), ValueError),
        ("IMP-123;456;7890", ("123;456;7890",), ValueError),
        ("IMP-123|456|7890", ("123|456|7890",), ValueError),
        ("IMP-Birth_Date-1990", ("Birth_Date", "1990"), ValueError),
        ("IMP-Benh_Nhan-XYZ", ("Benh_Nhan", "XYZ"), ValueError),
        ("IMP-Ho_Va_Ten-XYZ", ("Ho_Va_Ten", "XYZ"), ValueError),
        ("IMP-Ngay_Sinh-1990", ("Ngay_Sinh", "1990"), ValueError),
        # P2-09 Astra exact repro + embedded F06 variants
        ("SITEhu_850", ("SITEhu_850", "850"), BoneQualityError),
        ("SITEd2", ("SITEd2", "d2"), BoneQualityError),
        ("SITEHU850", ("SITEHU850", "850"), BoneQualityError),
        ("SITED2", ("SITED2", "D2"), BoneQualityError),
        ("H_U", ("H_U",), BoneQualityError),
        ("H.U.", ("H.U.",), BoneQualityError),
        ("GV_850", ("GV_850", "850"), BoneQualityError),
        ("850GV", ("850GV", "850"), BoneQualityError),
        ("D__2", ("D__2",), BoneQualityError),
        ("D - 2", ("D - 2",), BoneQualityError),
        ("BONE_DENSITY_850", ("BONE_DENSITY_850", "850"), BoneQualityError),
        # R2 P1-1: Vietnamese F06, non-numeric embedded HU/GV, digit-flanked PHI, colon-split PHI
        ("mật độ xương", ("mật độ xương", "xương"), BoneQualityError),
        ("mat_do_xuong", ("mat_do_xuong",), BoneQualityError),
        ("SITEHU_CAL", ("SITEHU_CAL",), BoneQualityError),
        ("SITEHU_MEAN", ("SITEHU_MEAN",), BoneQualityError),
        ("SITEGV_RAW", ("SITEGV_RAW",), BoneQualityError),
        ("SITEhu_cal", ("SITEhu_cal",), BoneQualityError),
        ("D1", ("D1",), BoneQualityError),
        ("D5", ("D5",), BoneQualityError),
        ("D/2", ("D/2",), ValueError),
        ("01DOB2000", ("01DOB2000", "2000"), ValueError),
        ("123SSN4567", ("123SSN4567",), ValueError),
        ("091SDT2345", ("091SDT2345",), ValueError),
        ("SITE-Pa:tientName-SYN", ("Pa:tientName", "SYN"), ValueError),
        # R3 P1-1R: residual DICOM PHI tags & unseparated HU/GV metric tokens
        ("RequestedProcedureID-Q7", ("RequestedProcedureID", "Q7"), ValueError),
        ("AdmissionID-Q7", ("AdmissionID", "Q7"), ValueError),
        ("PatientBirthTime-1200", ("PatientBirthTime", "1200"), ValueError),
        ("ReferringPhysicianName-DrX", ("ReferringPhysicianName", "DrX"), ValueError),
        ("InstitutionName-ClinicA", ("InstitutionName", "ClinicA"), ValueError),
        ("HUvalue850", ("HUvalue850", "850"), BoneQualityError),
        ("GVvalue850", ("GVvalue850", "850"), BoneQualityError),
        ("HUcal850", ("HUcal850", "850"), BoneQualityError),
        ("HUmean", ("HUmean",), BoneQualityError),
        ("GVraw", ("GVraw",), BoneQualityError),
        ("SITEHUmean", ("SITEHUmean",), BoneQualityError),
        ("SITEGVraw", ("SITEGVraw",), BoneQualityError),
    ],
)
def test_p1_10_and_p2_09_phi_and_embedded_f06_blocked_zero_echo(
    bad_id: str,
    secret_tokens: Tuple[str, ...],
    exc_cls: type,
) -> None:
    kin = verify_guided_stack_kinematics(**_base_drill_kwargs(implant_id=bad_id))

    with pytest.raises(exc_cls) as exc_rep:
        build_guided_kinematics_report_block([kin])
    for tok in secret_tokens:
        assert tok not in str(exc_rep.value)

    with pytest.raises(exc_cls) as exc_chk:
        guided_kinematics_preop_checklist([kin])
    for tok in secret_tokens:
        assert tok not in str(exc_chk.value)


def test_p1_10_bidi_control_rejected_and_clean_vietnamese_ids_preserved() -> None:
    # Bidi RLO rejected even at kinematics constructor (no echo)
    with pytest.raises(DrillProtocolError) as exc_bidi:
        verify_guided_stack_kinematics(**_base_drill_kwargs(implant_id="IMP-46\u202eSECRET"))
    assert "SECRET" not in str(exc_bidi.value)

    # Clean technical & Vietnamese IDs must still pass both report and checklist!
    for clean_id in (
        "IMP-46",
        "REAL_LOWER-FDI46",
        "REAL_UPPER-FDI14",
        "Vị trí 46",
        "huấn_luyện",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "mand_1",
        "GUIDED2",
        "QUAD_1",
        "ID_1",
        "CAD_2",
        "SITE_ID_4",
    ):
        kin = verify_guided_stack_kinematics(**_base_drill_kwargs(implant_id=clean_id))
        block = build_guided_kinematics_report_block([kin])
        chk = guided_kinematics_preop_checklist([kin])
        assert block["overall_status"] == "PASS"
        assert block["phi_free"] is True
        assert chk["status"] == "PASS"
        assert chk["phi_free"] is True
        json.dumps(block, allow_nan=False, ensure_ascii=False)
        json.dumps(chk, allow_nan=False, ensure_ascii=False)


# =============================================================================
# P2-05 · Exact Fraction segment displacement preserved at L = 2**60 and 2**600
# =============================================================================


@pytest.mark.parametrize("scale_L", [8.0, float(2**60), float(2**600)])
def test_p2_05_large_scale_crossing_pins_collide_in_evaluator_and_diagnostics(scale_L: float) -> None:
    # Exact Astra P2-05 repro:
    # A starts at (-3, 4, -6), axis (sqrt(0.5), 0, sqrt(0.5)), length 12.
    # B starts at (-0.6*L, -0.8*L, 0), axis (0.6, 0.8, 0), length 2*L.
    # Both lines meet at (3, 4, 0) -> clearance = -2.0 COLLISION!
    s2 = math.sqrt(0.5)
    pin_a = FixationPinSpec("PIN-A", (-3.0, 4.0, -6.0), (s2, 0.0, s2), diameter_mm=2.0, length_mm=12.0)
    pin_b = FixationPinSpec(
        "PIN-B",
        (-0.6 * scale_L, -0.8 * scale_L, 0.0),
        (0.6, 0.8, 0.0),
        diameter_mm=2.0,
        length_mm=2.0 * scale_L,
    )
    rep = evaluate_fixation_pin_clearances(
        [pin_a, pin_b],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=1.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
    )
    assert rep.overall_status == "COLLISION"
    assert rep.min_pin_clearance_mm == pytest.approx(-2.0, abs=1e-6)
    diag = fixation_pin_diagnostics(rep)
    assert diag["overall_status"] == "COLLISION"
    assert diag["min_clearances_mm"]["pin"] == pytest.approx(-2.0, abs=1e-6)
    json.dumps(diag, allow_nan=False)


# =============================================================================
# P2-06 · Dropping a colliding root row or stripping manifest rejected
# =============================================================================


def test_p2_06_dropping_colliding_root_row_rejected_by_diagnostics() -> None:
    # Exact Astra P2-06 repro:
    # Two parallel Ø2 pins at x=0 and x=10, y=0, z=0..10; one radius-1 root coincides with pin 2.
    pin1 = FixationPinSpec("PIN-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    pin2 = FixationPinSpec("PIN-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    root = {"root_id": "ROOT-1", "points_lps": [[10.0, 0.0, 0.0], [10.0, 0.0, 10.0]], "radius_mm": 1.0}

    rep = evaluate_fixation_pin_clearances(
        [pin1, pin2],
        root_targets=[root],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=1.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
        min_pin_to_root_clearance_mm=1.0,
    )
    assert rep.overall_status == "COLLISION"
    assert len(rep.root_target_manifest) == 1
    assert fixation_pin_diagnostics(rep)["overall_status"] == "COLLISION"

    # Forge: drop only the colliding PIN-2 root row and flip report to PASS!
    kept_items = tuple(it for it in rep.items if not (it.target_kind == "root" and it.pin_id == "PIN-2"))
    forged_drop = replace(
        rep,
        items=kept_items,
        min_root_clearance_mm=8.0,
        overall_status="PASS",
        passed=True,
        has_collision=False,
        violations=(),
    )
    with pytest.raises(GuidePipelineError):
        fixation_pin_diagnostics(forged_drop)

    # Also forge by stripping root_target_manifest altogether while keeping a root item -> rejected!
    forged_no_manifest = replace(forged_drop, root_target_manifest=())
    with pytest.raises(GuidePipelineError):
        fixation_pin_diagnostics(forged_no_manifest)


# =============================================================================
# P2-07 · Joint per-frame (slope, intercept) rescale pairs block mismatched HU
# =============================================================================


def test_p2_07_heterogeneous_rescale_pairs_reject_nonexistent_phantom_calibration() -> None:
    # Exact Astra P2-07 repro:
    # Siemens CT with RescaleType="US" and frame pairs [(1, -1024), (3, -10), (1, -1024)].
    # Phantom calibrations (2, -500) and (1, -10) do NOT exist on any slice -> MUST fail closed!
    pairs = [(1.0, -1024.0), (3.0, -10.0), (1.0, -1024.0)]
    slices = [
        _make_dicom_slice(
            z_mm=float(k) * 0.5,
            instance_number=k + 1,
            manufacturer="Siemens",
            model="SOMATOM",
            modality="CT",
            rescale_type="US",
            rescale_slope=s,
            rescale_intercept=b,
        )
        for k, (s, b) in enumerate(pairs)
    ]
    qc = inspect_dicom_geometry_and_calibration(slices, max_spacing_rel_tol=0.05)
    assert qc.rescale_slope_min == pytest.approx(1.0)
    assert qc.rescale_slope_max == pytest.approx(3.0)
    assert qc.rescale_pairs == ((1.0, -1024.0), (3.0, -10.0))
    assert qc.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED

    for bad_slope, bad_intercept in ((2.0, -500.0), (1.0, -10.0), (1.0, -1024.0)):
        cal = classify_intensity_calibration(
            modality="CT",
            rescale_type="US",
            manufacturer="Siemens SOMATOM",
            rescale_slope=bad_slope,
            rescale_intercept=bad_intercept,
            phantom_calibrated=True,
        )
        assert cal.intensity_unit == INTENSITY_UNIT_HU_CALIBRATED_CT
        with pytest.raises(ClinicImportError):
            dicom_geometry_qc_summary(qc, calibration=cal)

    # Forging qc.rescale_pairs fails BOTH at __post_init__ AND after object.__setattr__ tampering!
    with pytest.raises(DicomError):
        replace(qc, rescale_pairs=((2.0, -500.0),))
    qc_tampered = inspect_dicom_geometry_and_calibration(slices, max_spacing_rel_tol=0.05)
    object.__setattr__(qc_tampered, "rescale_pairs", ((2.0, -500.0),))
    with pytest.raises(DicomError):
        validate_dicom_geometry_qc(qc_tampered)
    with pytest.raises((DicomError, ClinicImportError)):
        dicom_geometry_qc_summary(qc_tampered)

    # Control: uniform series with single pair (1.0, -1024.0) + matching phantom calibration PASSES!
    uniform_slices = [
        _make_dicom_slice(
            z_mm=float(k) * 0.5,
            instance_number=k + 1,
            manufacturer="Siemens",
            model="SOMATOM",
            modality="CT",
            rescale_type="US",
            rescale_slope=1.0,
            rescale_intercept=-1024.0,
        )
        for k in range(3)
    ]
    qc_uni = inspect_dicom_geometry_and_calibration(uniform_slices, max_spacing_rel_tol=0.05)
    cal_uni = classify_intensity_calibration(
        modality="CT",
        rescale_type="US",
        manufacturer="Siemens SOMATOM",
        rescale_slope=1.0,
        rescale_intercept=-1024.0,
        phantom_calibrated=True,
    )
    summ_uni = dicom_geometry_qc_summary(qc_uni, calibration=cal_uni)
    assert summ_uni["intensity_unit"] == INTENSITY_UNIT_HU_CALIBRATED_CT


# =============================================================================
# P3-01 · Pin comparison tolerance never crosses a decision threshold
# =============================================================================


def test_p3_01_forged_threshold_crossing_pin_pair_rejected() -> None:
    # Exact Astra P3-01 repro: parallel Ø2 pins at x=0 and x=2.9999995, z=0..10, threshold=1.0
    pin1 = FixationPinSpec("PIN-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    pin2 = FixationPinSpec("PIN-2", (2.9999995, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    rep = evaluate_fixation_pin_clearances(
        [pin1, pin2],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=1.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
    )
    assert rep.overall_status == "FAIL"
    assert rep.min_pin_clearance_mm == pytest.approx(0.9999995, abs=1e-12)

    forged_item = replace(
        rep.items[0],
        centerline_distance_mm=3.0,
        clearance_mm=1.0,
        margin_mm=0.0,
        status="PASS",
        passed=True,
    )
    forged_rep = replace(
        rep,
        items=(forged_item,),
        min_pin_clearance_mm=1.0,
        overall_status="PASS",
        passed=True,
        violations=(),
    )
    with pytest.raises(GuidePipelineError):
        fixation_pin_diagnostics(forged_rep)

    # Even a sub-nanometer (5e-10 mm) threshold crossing within numeric tol MUST still be rejected!
    pin2_tiny = FixationPinSpec("PIN-2", (2.9999999995, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    rep_tiny = evaluate_fixation_pin_clearances(
        [pin1, pin2_tiny],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=1.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
    )
    assert rep_tiny.overall_status == "FAIL"
    forged_tiny = replace(
        rep_tiny,
        items=(
            replace(
                rep_tiny.items[0],
                centerline_distance_mm=3.0,
                clearance_mm=1.0,
                margin_mm=0.0,
                status="PASS",
                passed=True,
            ),
        ),
        min_pin_clearance_mm=1.0,
        overall_status="PASS",
        passed=True,
        violations=(),
    )
    with pytest.raises(GuidePipelineError):
        fixation_pin_diagnostics(forged_tiny)


# =============================================================================
# P3-02 · Saturation count cannot be erased (576/576 -> 0/576 or 560/576 -> 0/576)
# =============================================================================


def test_p3_02_erasing_full_or_partial_saturation_count_rejected() -> None:
    # Exact Astra P3-02 repro: P1-05 with voxel restored and platform (4, 4, 1) -> 576/576 saturated.
    mask = np.ones((100, 65, 65), dtype=bool)
    aff = np.diag([0.125, 0.125, 0.125, 1.0])
    pose = _se3(np.eye(3), (4.0, 4.0, 1.0))

    env_full = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=8.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        n_angles=36,
        n_depths=16,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env_full.probe_saturated_rays == 576
    assert env_full.min_wall_mm == pytest.approx(1.5, abs=1e-9)

    # Erase total probe_saturated_rays -> 0 (keeping sectors intact AND even also erasing sector counts!)
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(replace(env_full, probe_saturated_rays=0))
    forged_sectors_zero = tuple(replace(s, probe_saturated_rays=0) for s in env_full.sectors)
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(
            replace(env_full, probe_saturated_rays=0, sectors=forged_sectors_zero)
        )
    forged_sectors_none = tuple(replace(s, probe_saturated_rays=None) for s in env_full.sectors)
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(
            replace(env_full, probe_saturated_rays=0, sectors=forged_sectors_none)
        )

    # Partial saturation (560/576 from P1-05 defect): erasing top-level probe_saturated_rays to 0 rejected!
    mask_def = mask.copy()
    mask_def[:, 32, 49] = False
    env_part = evaluate_peri_implant_bone_envelope(
        _se3(np.eye(3), (4.03125, 4.05, 1.0)),
        bone_mask=mask_def,
        bone_affine=aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=8.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        n_angles=36,
        n_depths=16,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env_part.probe_saturated_rays == 560
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(replace(env_part, probe_saturated_rays=0))


# =============================================================================
# P3-03 · Summary rejects oversized ray-sample workload matching evaluator
# =============================================================================


def test_p3_03_summary_rejects_oversized_step_workload_matching_evaluator() -> None:
    # Exact Astra P3-03 repro: P3-02 with step_mm = 0.000375 -> 16 x 36 x 4001 = 2,304,576 > 2,000,000!
    with pytest.raises(BoneAuditError):
        validate_envelope_sample_budget(max_probe_mm=1.5, step_mm=0.000375, n_angles=36, n_depths=16)

    mask = np.ones((100, 65, 65), dtype=bool)
    aff = np.diag([0.125, 0.125, 0.125, 1.0])
    pose = _se3(np.eye(3), (4.0, 4.0, 1.0))

    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(
            pose,
            bone_mask=mask,
            bone_affine=aff,
            diameter_mm=4.0,
            apical_diameter_mm=4.0,
            length_mm=8.0,
            min_wall_thickness_mm=1.0,
            max_probe_mm=1.5,
            n_angles=36,
            n_depths=16,
            step_mm=0.000375,
            mask_certified=True,
        )

    env_ok = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=mask,
        bone_affine=aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=8.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        n_angles=36,
        n_depths=16,
        step_mm=0.25,
        mask_certified=True,
    )
    # Replacing only step_mm with 0.000375 in the original result MUST fail summary validation!
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(replace(env_ok, step_mm=0.000375))


# =============================================================================
# V2-104 R2 · AUDIT-V2104 Closure Tests (P2-1, P2-2, P3-1)
# =============================================================================


def test_r2_p2_1_pin_to_implant_exact_fraction_at_extreme_coordinates() -> None:
    # Exact AUDIT-V2104 P2-1 repro: Implant at x = 2**57, length 10, Ø4 + Pin crossing at (2**57 + 7.5, 0, 0).
    x0 = float(2**57)
    imp = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=10.0,
        platform_lps=(x0, 0.0, 0.0),
        axis_lps=(1.0, 0.0, 0.0),
        graft_type="none",
    )
    pin = FixationPinSpec("P1", (x0, -10.0, 0.0), (0.6, 0.8, 0.0), diameter_mm=2.0, length_mm=25.0)
    rep = evaluate_fixation_pin_clearances(
        [pin],
        implants=[imp],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=3.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
    )
    assert rep.overall_status == "COLLISION"
    assert rep.min_implant_clearance_mm == pytest.approx(-3.0, abs=1e-9)
    diag = fixation_pin_diagnostics(rep)
    assert diag["overall_status"] == "COLLISION"
    assert diag["min_clearances_mm"]["implant"] == pytest.approx(-3.0, abs=1e-9)


def test_r2_p2_2_stripping_manifest_and_all_root_rows_while_keeping_threshold_rejected() -> None:
    # Exact AUDIT-V2104 P2-2 repro: strip root_target_manifest=() AND all root rows while leaving
    # min_pin_to_root_clearance_mm=1.0 -> MUST fail closed!
    pin1 = FixationPinSpec("PIN-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    pin2 = FixationPinSpec("PIN-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    root = {"root_id": "ROOT-1", "points_lps": [[10.0, 0.0, 0.0], [10.0, 0.0, 10.0]], "radius_mm": 1.0}
    rep = evaluate_fixation_pin_clearances(
        [pin1, pin2],
        root_targets=[root],
        min_pin_to_implant_mm=2.0,
        min_pin_to_pin_mm=1.0,
        min_pin_to_canal_mm=2.0,
        min_pin_to_sleeve_mm=1.5,
        min_pin_to_root_clearance_mm=1.0,
    )
    non_root_items = tuple(it for it in rep.items if it.target_kind != "root")
    forged_stripped = replace(
        rep,
        items=non_root_items,
        root_target_manifest=(),
        min_root_clearance_mm=None,
        overall_status="PASS",
        passed=True,
        has_collision=False,
        violations=(),
    )
    assert forged_stripped.min_pin_to_root_clearance_mm == pytest.approx(1.0)
    with pytest.raises(GuidePipelineError):
        fixation_pin_diagnostics(forged_stripped)


def test_r2_p3_1_none_sector_saturation_cannot_bypass_partial_erasure() -> None:
    # Exact AUDIT-V2104 P3-1 repro: P1-05 partial saturation (560/576) with sec.probe_saturated_rays=None
    # and top-level probe_saturated_rays tampered to 432 -> MUST fail closed!
    mask = np.ones((100, 65, 65), dtype=bool)
    mask[:, 32, 49] = False
    aff = np.diag([0.125, 0.125, 0.125, 1.0])
    env = evaluate_peri_implant_bone_envelope(
        _se3(np.eye(3), (4.03125, 4.05, 1.0)),
        bone_mask=mask,
        bone_affine=aff,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=8.0,
        min_wall_thickness_mm=1.0,
        max_probe_mm=1.5,
        n_angles=36,
        n_depths=16,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env.probe_saturated_rays == 560
    none_sectors = tuple(replace(s, probe_saturated_rays=None) for s in env.sectors)
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(replace(env, probe_saturated_rays=432, sectors=none_sectors))
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(replace(env, sectors=none_sectors))


# =============================================================================
# Real Demo Bundles Smoke (real_lower & real_upper)
# =============================================================================


@pytest.mark.parametrize("case_name", ["real_lower", "real_upper"])
def test_real_cases_v2_104_exact_trilinear_bone_envelope_smoke(case_name: str) -> None:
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
    bone_key = "mandible" if case_name == "real_lower" else "maxilla_skull"
    raw_mask = bundle.masks[bone_key]
    bone_mask = np.asarray(raw_mask.data if hasattr(raw_mask, "data") else raw_mask, dtype=bool)
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)

    # Pick a bone centroid pose in CBCT_LPS and confirm exact trilinear audit stays UNKNOWN when uncertified.
    pts_kji = np.argwhere(bone_mask)
    assert len(pts_kji) > 0
    mid_kji = np.median(pts_kji, axis=0)
    ijk_h = np.array([mid_kji[2], mid_kji[1], mid_kji[0], 1.0], dtype=np.float64)
    origin_lps = (affine @ ijk_h)[:3]
    pose = _se3(np.eye(3), origin_lps)

    env = evaluate_peri_implant_bone_envelope(
        pose,
        bone_mask=bone_mask,
        bone_affine=affine,
        diameter_mm=4.0,
        apical_diameter_mm=3.5,
        length_mm=10.0,
        collar_height_mm=1.0,
        platform_diameter_mm=4.8,
        min_wall_thickness_mm=1.0,
        max_probe_mm=2.0,
        n_angles=16,
        n_depths=5,
        step_mm=0.25,
        mask_certified=False,
    )
    assert env.status == "UNKNOWN"
    assert env.requires_doctor_confirmation is True
    assert "mask_not_certified" in env.unknown_reasons
    summ = implant_bone_envelope_summary(env)
    assert summ["status"] == "UNKNOWN"
    assert summ["requires_doctor_confirmation"] is True
    json.dumps(summ, allow_nan=False)

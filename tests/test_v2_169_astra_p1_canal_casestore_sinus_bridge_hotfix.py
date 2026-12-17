"""V2-169 Adversarial Regression Suite — Close Astra XA-VERIFY-FIXES P1/P2/P3 Findings.

Covers:
1. Astra P1-05 + P3-32 (ivn/canal.py):
   - P1-05: Connected-component labeling in canal_continuity_from_mask runs AFTER filtering
     voxels to the selected canal tube/corridor (and per jaw side), preventing an outside-tube
     detour mask from triggering the single-component shortcut and hiding a 5 mm gap (4 mm jump).
   - P3-32: Empty mask still enforces mask_coverage_certified validation before returning early.
2. Astra P1-09 + P2-23 + P2-24 (ivn/case_store.py):
   - P1-09: Consent JSON (and manifest/audit/plan JSON) parsed with object_pairs_hook rejecting
     duplicate object keys so {"revoked": true, "revoked": false} cannot drop a revocation.
   - P2-23: register_source rejects registering a file inside an already-registered source
     directory (or a directory containing an already-registered file, or overlapping raw/)
     BEFORE writing, preserving verify_integrity.
   - P2-24: scan_dicom_identifiers flags non-empty opaque DICOM containers ((0400,0500)
     EncryptedAttributesSequence, (FFFA,FFFA) DigitalSignaturesSequence, (0088,0200)
     IconImageSequence, and non-empty OB/OW/UN payloads in those tags) with zero PHI echo.
3. Astra P1-10 (ivn/sinus_lift.py):
   - Fail closed when both a declared lift height/volume (SinusLiftResult) and a 2D elevation
     grid are supplied and the grid's max elevation or integrated volume materially contradicts
     the declared lift (e.g., 0.001 mm interior peak replacing a declared 3 mm / 3+-0.1 mm^3 plan).
4. Astra P1-11 + P2-30 + P2-31 + P3-38 (ivn/bridge.py, ivn/crown_tibase.py, ivn/graft_region.py,
   slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py,
   slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py):
   - P1-11: Block ScheduledProcedureStepID and PerformedProcedureStepID across all 5 files (0 echo).
   - P2-31: Block Vietnamese gray-value density labels (gia_tri_xam_850, do_xam_850,
     muc_xam_850, thang_xam_850, etc.) across all 5 files (0 echo).
   - P2-30: Directional axis-projected ULP roundoff snapping keeps 4 - 1e-12 bridge height FAIL
     under x=+1000 (and y/z=+1000) and 3 - 1e-12 occlusal cap FAIL under y=+1000 (and x/z=+1000)
     while preserving exact-boundary SE(3) 1000 mm PASS stability.
   - P3-38: Unicode word-aware drive-path lookbehind accepts clean Vietnamese "Hàm dưới: răng 46"
     without misclassifying "dưới:" as Windows drive "i:", while still blocking real drive paths.

100% SYNTHETIC (plus optional local demo-bundle check when present). Python 3.9+ AST clean.
"""
from __future__ import annotations

import ast
from dataclasses import replace
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Tuple
import unicodedata

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
import pytest
from scipy import ndimage
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic.multi_implant_step import bridge_and_tibase_biomechanics_summary  # noqa: E402
from ImplantVNLib.logic.sinus_step import (  # noqa: E402
    SinusAugmentationQCError,
    sinus_and_graft_augmentation_summary as sinus_augmentation_qc_summary,
)
from ivn.bridge import (  # noqa: E402
    BridgeError,
    evaluate_bridge_connector_and_pontic_qc,
)
from ivn.canal import (  # noqa: E402
    CanalPath,
    canal_continuity_from_mask,
)
import ivn.case_store as cs  # noqa: E402
from ivn.case_store import (  # noqa: E402
    CASE_SALT_FILENAME,
    CaseError,
    assert_purpose,
    compute_manifest_sha256,
    create_case,
    load_case_plan,
    register_source,
    scan_dicom_identifiers,
    verify_integrity,
)
from ivn.crown_tibase import (  # noqa: E402
    CrownTiBaseError,
    verify_tibase_axial_seating_and_chimney_clearance,
)
from ivn.geom.grid import GeometryError, LabelMap  # noqa: E402
from ivn.graft_region import (  # noqa: E402
    GraftRegionError,
    estimate_particulate_graft_volume_and_mass,
)
from ivn.pano import ArchCurve  # noqa: E402
from ivn.sinus_lift import (  # noqa: E402
    SinusLiftError,
    SinusLiftResult,
    evaluate_sinus_membrane_tenting_qc,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _box_mesh(
    lo: Tuple[float, float, float],
    hi: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [0, 4, 7],
            [0, 7, 3],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_base_dicom_dataset() -> Dataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = "2.25.169"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = "2.25.169"
    return ds


def _serialize_dicom(ds: Dataset) -> bytes:
    buf = io.BytesIO()
    try:
        pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    except TypeError:
        pydicom.dcmwrite(buf, ds, write_like_original=False)
    return buf.getvalue()


def _straight_lower_arch() -> ArchCurve:
    pts = np.column_stack([np.arange(41, dtype=np.float64), np.full(41, 3.0), np.full(41, 10.0)])
    return ArchCurve(
        control_points_lps=pts,
        sample_s_mm=np.arange(41, dtype=np.float64),
        sample_points_lps=pts,
        sample_tangents_lps=np.tile([1.0, 0.0, 0.0], (41, 1)),
        sample_buccal_normals_lps=np.tile([0.0, -1.0, 0.0], (41, 1)),
        arc_length_mm=40.0,
        midline_s_mm=20.0,
        arch_jaw="lower",
    )


def _xy_se3_pose_1000mm(angle_rad: float, tx: float = 650.0, ty: float = -750.0, tz: float = 180.0) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    pose = np.eye(4, dtype=np.float64)
    pose[0, 0], pose[0, 1] = c, -s
    pose[1, 0], pose[1, 1] = s, c
    pose[:3, 3] = [tx, ty, tz]
    return pose


def _spike_grid(height: float = 3.0) -> np.ndarray:
    g = np.zeros((3, 3), dtype=np.float64)
    g[1, 1] = height
    return g


def _certified_lift_result(grid: np.ndarray, **overrides: Any) -> SinusLiftResult:
    base: dict[str, Any] = dict(
        planned_volume_mm3=3.0,
        planned_volume_cm3=0.003,
        discretization_uncertainty_mm3=0.1,
        elevation_height_mm=3.0,
        residual_bone_height_mm=3.0,
        rbh_after_budget_mm=2.5,
        error_budget_mm=0.5,
        approach="crestal",
        graft_mask=LabelMap(np.ones((3, 3, 3), dtype=bool), np.eye(4)),
        not_a_biological_prediction=True,
        note="synthetic",
        rbh_status="CERTIFIED",
        rbh_lower_bound_mm=3.0,
        rbh_lower_bound_after_budget_mm=2.5,
    )
    base.update(overrides)
    res = SinusLiftResult(**base)
    object.__setattr__(res, "lift_heights_mm", grid)
    return res


# ===========================================================================
# 0. Worktree Hygiene, Python 3.9 AST & Zero Legacy Ortho Branding
# ===========================================================================


def test_00_worktree_hygiene_ast39_and_zero_legacy_branding() -> None:
    touched = (
        _REPO_ROOT / "ivn" / "canal.py",
        _REPO_ROOT / "ivn" / "case_store.py",
        _REPO_ROOT / "ivn" / "sinus_lift.py",
        _REPO_ROOT / "ivn" / "bridge.py",
        _REPO_ROOT / "ivn" / "crown_tibase.py",
        _REPO_ROOT / "ivn" / "graft_region.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "multi_implant_step.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "sinus_step.py",
        Path(__file__).resolve(),
    )
    forbidden_legacy = "".join(["ce", "ph", "vn"])
    assert Path(cs.__file__).resolve().is_relative_to(_REPO_ROOT)
    for p in touched:
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p), feature_version=(3, 9))
        assert forbidden_legacy not in src.lower(), f"Legacy branding in {p}"


# ===========================================================================
# 1. Astra P1-05 + P3-32 (ivn/canal.py)
# ===========================================================================


def test_p1_05_outside_tube_detour_cannot_hide_5mm_gap_via_single_component_shortcut() -> None:
    """Astra P1-05: outside-corridor 26-connected detour loop must NOT merge broken tube segments."""
    arch = _straight_lower_arch()
    path = CanalPath(np.array([[2.0, 3.0, 3.0], [18.0, 3.0, 3.0]], dtype=np.float64), radii_mm=2.0)

    # Unfiltered mask is ONE single 26-connected component (n_comp == 1):
    # - True canal along z=3 has a 5.0 mm gap (stations 8..12 missing).
    # - Shifted decoy at stations 8..12 sits at z=7 (4.0 mm transverse jump, inside 4.0 mm corridor).
    # - Outside-corridor detour along z=8 (d_path = 5.0 mm > 4.0 mm corridor) connects x=2, x=8..12, x=18.
    mask = np.zeros((20, 20, 41), dtype=bool)
    mask[3, 3, 2:8] = True
    mask[3, 3, 13:19] = True
    mask[7, 3, 8:13] = True
    mask[3:9, 3, 2] = True
    mask[3:9, 3, 18] = True
    mask[8, 3, 2:19] = True

    _, n_unfiltered = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=np.int8))
    assert n_unfiltered == 1

    lm = LabelMap(mask, np.eye(4, dtype=np.float64))
    qc = canal_continuity_from_mask(
        lm, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0, path=path
    )
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        qc.require_continuous()

    # Variant B: tighter corridor_mm=2.1 with radii_mm=2.0 (cutoff 4.1 mm) and Y-detour at y=8
    mask_y = np.zeros((20, 20, 41), dtype=bool)
    mask_y[3, 3, 2:8] = True
    mask_y[3, 3, 13:19] = True
    mask_y[3, 7, 8:13] = True  # 4 mm buccal/lingual jump
    mask_y[3, 3:9, 2] = True
    mask_y[3, 3:9, 18] = True
    mask_y[3, 8, 2:19] = True
    _, n_y = ndimage.label(mask_y, structure=np.ones((3, 3, 3), dtype=np.int8))
    assert n_y == 1
    qc_y = canal_continuity_from_mask(
        LabelMap(mask_y, np.eye(4, dtype=np.float64)),
        arch,
        site_s_mm=10.0,
        window_mm=3.0,
        max_gap_mm=1.0,
        path=path,
        corridor_mm=2.1,
    )
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        qc_y.require_continuous()

    # Variant C: SE(3) 1000 mm rigid-motion invariance
    pose = _xy_se3_pose_1000mm(0.41)
    rot = pose[:3, :3]
    arch_xf = ArchCurve(
        control_points_lps=(rot @ arch.control_points_lps.T).T + pose[:3, 3],
        sample_s_mm=arch.sample_s_mm.copy(),
        sample_points_lps=(rot @ arch.sample_points_lps.T).T + pose[:3, 3],
        sample_tangents_lps=(rot @ arch.sample_tangents_lps.T).T,
        sample_buccal_normals_lps=(rot @ arch.sample_buccal_normals_lps.T).T,
        arc_length_mm=arch.arc_length_mm,
        midline_s_mm=arch.midline_s_mm,
        arch_jaw=arch.arch_jaw,
    )
    path_xf = CanalPath((rot @ path.points.T).T + pose[:3, 3], radii_mm=2.0)
    qc_xf = canal_continuity_from_mask(
        LabelMap(mask, pose), arch_xf, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0, path=path_xf
    )
    assert qc_xf.sides == qc.sides
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        qc_xf.require_continuous()

    # Positive control: intact canal inside corridor passes even with outside-corridor detour attached
    mask_intact = mask.copy()
    mask_intact[7, 3, 8:13] = False
    mask_intact[3, 3, 8:13] = True
    qc_ok = canal_continuity_from_mask(
        LabelMap(mask_intact, np.eye(4, dtype=np.float64)),
        arch,
        site_s_mm=10.0,
        window_mm=3.0,
        max_gap_mm=1.0,
        path=path,
    )
    assert qc_ok.require_continuous() == 0.0


@pytest.mark.parametrize(
    "bad_cert",
    [False, 0, 1, None, "false", "true", np.bool_(False), np.bool_(True)],
)
def test_p3_32_empty_mask_still_rejects_uncertified_canal_path(bad_cert: object) -> None:
    """Astra P3-32: empty mask must check mask_coverage_certified BEFORE early return."""
    arch = _straight_lower_arch()
    empty_lm = LabelMap(np.zeros((10, 10, 41), dtype=bool), np.eye(4, dtype=np.float64))
    uncert_path = CanalPath(
        np.array([[2.0, 3.0, 3.0], [18.0, 3.0, 3.0]], dtype=np.float64),
        radii_mm=1.0,
        source="from_mask",
        provenance={"mask_coverage_certified": bad_cert},
    )
    with pytest.raises(GeometryError, match="mask_coverage_certified|chứng nhận"):
        canal_continuity_from_mask(
            empty_lm, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0, path=uncert_path
        )

    # Certified path on empty mask returns empty continuity cleanly (which then fails require_continuous)
    cert_path = CanalPath(
        np.array([[2.0, 3.0, 3.0], [18.0, 3.0, 3.0]], dtype=np.float64),
        radii_mm=1.0,
        source="from_mask",
        provenance={"mask_coverage_certified": True},
    )
    qc_empty = canal_continuity_from_mask(
        empty_lm, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0, path=cert_path
    )
    with pytest.raises(GeometryError, match="canal_terminal"):
        qc_empty.require_continuous()


# ===========================================================================
# 2. Astra P1-09 + P2-23 + P2-24 (ivn/case_store.py)
# ===========================================================================


@pytest.mark.parametrize(
    "dup_json",
    [
        '{"purposes_allowed": ["internal_dev"], "revoked": true, "revoked": false}',
        '{"purposes_allowed": ["internal_dev"], "revoked": false, "revoked": true}',
        '{"purposes_allowed": [], "purposes_allowed": ["internal_dev"], "revoked": false}',
        '{"purposes_allowed": ["internal_dev"], "revoked": false, "meta": {"k": 1, "k": 2}}',
    ],
)
def test_p1_09_consent_duplicate_json_keys_rejected_fail_closed(tmp_path: Path, dup_json: str) -> None:
    """Astra P1-09: duplicate JSON object keys in consent_and_rights.json must raise CaseError."""
    case_dir = create_case(tmp_path, "IVN-DUPKEY-01")
    consent = case_dir / "consent_and_rights.json"
    consent.write_text(dup_json, encoding="utf-8")
    with pytest.raises(CaseError, match="trùng lặp"):
        assert_purpose(case_dir, "internal_dev")

    # Control: clean non-duplicate consent passes
    consent.write_text(
        '{"purposes_allowed": ["internal_dev"], "revoked": false}',
        encoding="utf-8",
    )
    assert_purpose(case_dir, "internal_dev")


def test_p2_23_register_source_rejects_nested_file_and_dir_before_writing(tmp_path: Path) -> None:
    """Astra P2-23: file-in-registered-dir and dir-containing-registered-file rejected BEFORE writing."""
    dcm_bytes = _serialize_dicom(_make_base_dicom_dataset())
    src_dir = tmp_path / "src_series"
    src_dir.mkdir()
    (src_dir / "IM_0001.dcm").write_bytes(dcm_bytes)
    single_file = tmp_path / "single.dcm"
    single_file.write_bytes(dcm_bytes)

    # Case A: Directory registered FIRST -> registering a file of same kind (into raw/cbct_dicom/) rejected!
    case_a = create_case(tmp_path, "IVN-NEST-A")
    register_source(case_a, "cbct_dicom", src_dir)
    verify_integrity(case_a)
    manifest_before_a = (case_a / "raw" / "manifest.json").read_text(encoding="utf-8")
    audit_before_a = (case_a / "audit.log").read_text(encoding="utf-8")
    files_before_a = sorted(p.relative_to(case_a).as_posix() for p in (case_a / "raw").rglob("*") if p.is_file())

    with pytest.raises(CaseError):
        register_source(case_a, "cbct_dicom", single_file)

    assert (case_a / "raw" / "manifest.json").read_text(encoding="utf-8") == manifest_before_a
    assert (case_a / "audit.log").read_text(encoding="utf-8") == audit_before_a
    assert sorted(p.relative_to(case_a).as_posix() for p in (case_a / "raw").rglob("*") if p.is_file()) == files_before_a
    verify_integrity(case_a)

    #Also reject passing a file located inside an already-registered raw/ directory as src
    with pytest.raises(CaseError):
        register_source(case_a, "ios_upper", case_a / "raw" / "cbct_dicom" / "slice_0001.dcm")
    verify_integrity(case_a)

    # Case B: File registered FIRST -> registering a directory of same kind (containing raw/cbct_dicom/cbct_dicom.dcm) rejected!
    case_b = create_case(tmp_path, "IVN-NEST-B")
    register_source(case_b, "cbct_dicom", single_file)
    verify_integrity(case_b)
    manifest_before_b = (case_b / "raw" / "manifest.json").read_text(encoding="utf-8")
    audit_before_b = (case_b / "audit.log").read_text(encoding="utf-8")
    files_before_b = sorted(p.relative_to(case_b).as_posix() for p in (case_b / "raw").rglob("*") if p.is_file())

    with pytest.raises(CaseError):
        register_source(case_b, "cbct_dicom", src_dir)

    assert (case_b / "raw" / "manifest.json").read_text(encoding="utf-8") == manifest_before_b
    assert (case_b / "audit.log").read_text(encoding="utf-8") == audit_before_b
    assert sorted(p.relative_to(case_b).as_posix() for p in (case_b / "raw").rglob("*") if p.is_file()) == files_before_b
    verify_integrity(case_b)

    # Positive control: multiple sibling files of the same kind still succeed and pass verify_integrity
    stl1 = tmp_path / "a.stl"
    stl2 = tmp_path / "b.stl"
    stl1.write_bytes(b"solid a\nendsolid a\n")
    stl2.write_bytes(b"solid b\nendsolid b\n")
    r1 = register_source(case_b, "ios_upper", stl1)
    r2 = register_source(case_b, "ios_upper", stl2)
    assert r1["stored_path"] == "raw/ios_upper/ios_upper.stl"
    assert r2["stored_path"] == "raw/ios_upper/ios_upper_2.stl"
    verify_integrity(case_b)


def test_p2_24_scan_dicom_flags_non_empty_opaque_containers_and_payloads_zero_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra P2-24: (0400,0500), (FFFA,FFFA), (0088,0200) and nested OB/OW/UN payloads must be flagged."""
    cid = "IVN-OPAQUE-01"

    # 1. (0400,0500) EncryptedAttributesSequence with (0400,0520) OB EncryptedContent
    ds_enc = _make_base_dicom_dataset()
    enc_item = Dataset()
    enc_item.EncryptedContentTransferSyntaxUID = ExplicitVRLittleEndian
    enc_item.add_new(0x04000520, "OB", b"SECRET_CMS_ENVELOPE_PAYLOAD")
    ds_enc.add_new(0x04000500, "SQ", [enc_item])

    # 2. (FFFA,FFFA) DigitalSignaturesSequence with (0400,0115) CertificateOfSigner & (0400,0120) Signature
    ds_sig = _make_base_dicom_dataset()
    sig_item = Dataset()
    sig_item.add_new(0x04000115, "OB", b"X509_CERT_DR_SECRET_CN")
    sig_item.add_new(0x04000120, "OB", b"RSA_SIGNATURE_BYTES")
    ds_sig.add_new(0xFFFAFFFA, "SQ", [sig_item])

    # 3. (0088,0200) IconImageSequence with OB/OW thumbnail PixelData (even all-null bytes!)
    ds_icon = _make_base_dicom_dataset()
    icon_item = Dataset()
    icon_item.Rows = 8
    icon_item.Columns = 8
    icon_item.add_new(0x7FE00010, "OB", b"\x00" * 64)
    ds_icon.add_new(0x00880200, "SQ", [icon_item])

    # 4. Direct OB / OW / UN opaque payloads on (0400,0500), (FFFA,FFFA), (0088,0200) (including >65KB deferred)
    ds_raw_un = _make_base_dicom_dataset()
    ds_raw_un.add_new(0x04000500, "UN", b"OPAQUE_UN_ENCRYPTED_BLOB" + b"\x00" * 70_000)
    ds_raw_un.add_new(0xFFFAFFFA, "OB", b"OPAQUE_OB_SIG_BLOB")
    ds_raw_un.add_new(0x00880200, "OW", b"\x01\x02\x03\x04")

    cases = [
        ("enc_sq", ds_enc, {"EncryptedAttributesSequence", "EncryptedContent"}, ("SECRET_CMS_ENVELOPE_PAYLOAD",)),
        ("sig_sq", ds_sig, {"DigitalSignaturesSequence", "CertificateOfSigner", "Signature"}, ("X509_CERT_DR_SECRET_CN", "RSA_SIGNATURE_BYTES")),
        ("icon_sq", ds_icon, {"IconImageSequence", "PixelData"}, ()),
        ("raw_un", ds_raw_un, {"EncryptedAttributesSequence", "DigitalSignaturesSequence", "IconImageSequence"}, ("OPAQUE_UN_ENCRYPTED_BLOB", "OPAQUE_OB_SIG_BLOB")),
    ]

    for name, ds_obj, expected_tags, secrets_tuple in cases:
        sub = tmp_path / name
        sub.mkdir()
        (sub / "slice_0001.dcm").write_bytes(_serialize_dicom(ds_obj))
        findings = scan_dicom_identifiers(sub, cid)
        tags = {f["tag"] for f in findings}
        for exp in expected_tags:
            assert exp in tags, f"{name}: missing {exp} in {tags}"
        serialized = json.dumps(findings, ensure_ascii=False)
        for sec in secrets_tuple:
            assert sec not in serialized

    # Verify closed-BytesIO deferred stream handling (> 65 KB deferred UN/OB)
    orig_dcmread = pydicom.dcmread
    raw_deferred = _serialize_dicom(ds_raw_un)
    mem_dir = tmp_path / "mem_deferred_opaque"
    mem_dir.mkdir()
    (mem_dir / "slice_0001.dcm").write_bytes(b"placeholder")
    monkeypatch.setattr(
        cs.pydicom,
        "dcmread",
        lambda _p, **kw: orig_dcmread(io.BytesIO(raw_deferred), **kw),
    )
    mem_findings = scan_dicom_identifiers(mem_dir, cid)
    mem_tags = {f["tag"] for f in mem_findings}
    assert {"EncryptedAttributesSequence", "DigitalSignaturesSequence", "IconImageSequence"} <= mem_tags
    monkeypatch.setattr(cs.pydicom, "dcmread", orig_dcmread)

    # Positive control: empty zero-length sequences + bulky top-level CBCT PixelData -> clean []
    ds_clean = _make_base_dicom_dataset()
    ds_clean.add_new(0x04000500, "SQ", [])
    ds_clean.add_new(0x00880200, "SQ", [])
    ds_clean.add_new(0x7FE00010, "OB", b"\x00" * 100_000)
    clean_dir = tmp_path / "clean_opaque"
    clean_dir.mkdir()
    (clean_dir / "slice_0001.dcm").write_bytes(_serialize_dicom(ds_clean))
    assert scan_dicom_identifiers(clean_dir, cid) == []


# ===========================================================================
# 3. Astra P1-10 (ivn/sinus_lift.py)
# ===========================================================================


def test_p1_10_sinus_lift_grid_contradicting_declared_height_or_volume_fails_closed() -> None:
    """Astra P1-10: 0.001 mm interior peak replacing a declared 3 mm & 3+-0.1 mm^3 plan must NEVER pass."""
    limits = dict(
        grid_spacing_u_mm=1.0,
        grid_spacing_v_mm=1.0,
        max_lift_height_mm=4.0,
        max_membrane_slope_deg=50.0,
        max_tenting_aspect_ratio=4.0,
    )

    # Exact Astra P1-10 counterexample: 0.001 mm interior peak (bare grid would be 0.081 deg PASS)
    tiny_peak = _spike_grid(0.001)
    bad_tiny = _certified_lift_result(tiny_peak)
    with pytest.raises(SinusLiftError, match="contradicts"):
        evaluate_sinus_membrane_tenting_qc(bad_tiny, **limits)

    # Must ALSO fail closed when require_certified_rbh=False!
    bad_tiny_unk = _certified_lift_result(
        tiny_peak,
        rbh_status="UNKNOWN",
        residual_bone_height_mm=None,
        rbh_after_budget_mm=None,
        rbh_lower_bound_mm=None,
        rbh_lower_bound_after_budget_mm=None,
    )
    with pytest.raises(SinusLiftError, match="contradicts"):
        evaluate_sinus_membrane_tenting_qc(bad_tiny_unk, require_certified_rbh=False, **limits)

    # Variant A: Volume-matched 0.001 mm flat pancake (60x52 -> area ~3000 mm^2, vol ~3.0 mm^3, slope 0.08 deg!)
    pancake = np.zeros((62, 52), dtype=np.float64)
    pancake[1:-1, 1:-1] = 0.001
    bad_pancake = _certified_lift_result(pancake)
    with pytest.raises(SinusLiftError, match="elevation"):
        evaluate_sinus_membrane_tenting_qc(bad_pancake, **limits)

    # Variant B: Height-matched 3.0 mm spike on fine 0.1 mm grid (vol = 0.03 mm^3 << 3.0+-0.1 mm^3)
    bad_starved = _certified_lift_result(_spike_grid(3.0))
    with pytest.raises(SinusLiftError, match="volume"):
        evaluate_sinus_membrane_tenting_qc(
            bad_starved,
            grid_spacing_u_mm=0.1,
            grid_spacing_v_mm=0.1,
            max_lift_height_mm=4.0,
            max_membrane_slope_deg=89.0,
            max_tenting_aspect_ratio=50.0,
        )

    # Variant C: Height-matched 3.0 mm broad gentle dome (vol ~75 mm^3 >> 3.0+-0.1 mm^3) trying to hide steep spike
    u, v = np.meshgrid(np.linspace(-5.0, 5.0, 21), np.linspace(-5.0, 5.0, 21), indexing="ij")
    broad_dome = 3.0 * np.maximum(0.0, 1.0 - (u * u + v * v) / 16.0)
    bad_bloated = _certified_lift_result(broad_dome)
    with pytest.raises(SinusLiftError, match="volume"):
        evaluate_sinus_membrane_tenting_qc(
            bad_bloated,
            grid_spacing_u_mm=0.5,
            grid_spacing_v_mm=0.5,
            max_lift_height_mm=4.0,
            max_membrane_slope_deg=50.0,
            max_tenting_aspect_ratio=4.0,
        )

    # Variant D: Subtle volume contradiction right outside planned_volume_mm3 +- discretization_uncertainty_mm3
    # (planned 3.0 +- 0.1 mm^3 vs grid integrated volume 3.25 mm^3 at peak 3.0 mm -> rejected!)
    subtle_grid = np.zeros((3, 3), dtype=np.float64)
    subtle_grid[1, 1] = 3.0
    subtle_grid[1, 2] = 0.5  # edge weight 0.5 -> +0.25 mm^3 -> total 3.25 > 3.10
    bad_subtle = _certified_lift_result(subtle_grid)
    with pytest.raises(SinusLiftError, match="volume"):
        evaluate_sinus_membrane_tenting_qc(bad_subtle, **limits)

    # Positive control: consistent analytic dome (H=3.0, R=4.0, V = 0.5 * pi * 16 * 3 = 75.398 mm^3) PASSES!
    v_analytic = 0.5 * math.pi * 16.0 * 3.0
    ok_dome = _certified_lift_result(
        broad_dome,
        elevation_height_mm=3.0,
        planned_volume_mm3=v_analytic,
        planned_volume_cm3=v_analytic / 1000.0,
        discretization_uncertainty_mm3=0.5,
    )
    qc_ok = evaluate_sinus_membrane_tenting_qc(
        ok_dome,
        grid_spacing_u_mm=0.5,
        grid_spacing_v_mm=0.5,
        max_lift_height_mm=4.0,
        max_membrane_slope_deg=60.0,
        max_tenting_aspect_ratio=4.0,
    )
    assert qc_ok.status == "PASS"
    assert qc_ok.peak_lift_mm == pytest.approx(3.0, abs=1e-12)


# ===========================================================================
# 4. Astra P1-11 + P2-31 + P2-30 + P3-38 (5 Prosthetic / Graft / Step Modules)
# ===========================================================================


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens"),
    [
        # P1-11: ScheduledProcedureStepID & PerformedProcedureStepID
        ("ScheduledProcedureStepID-Q7", ("ScheduledProcedureStepID", "Q7")),
        ("PerformedProcedureStepID-Q7", ("PerformedProcedureStepID", "Q7")),
        ("Scheduled_Procedure_Step_ID_99", ("Scheduled_Procedure_Step_ID_99", "99")),
        ("Performed.Procedure.Step.ID-A4", ("Performed", "A4")),
        # P2-31: Vietnamese gray-value density labels
        ("gia_tri_xam_850", ("gia_tri_xam_850", "850")),
        ("do_xam_850", ("do_xam_850", "850")),
        ("muc_xam_850", ("muc_xam_850", "850")),
        ("thang_xam_850", ("thang_xam_850", "850")),
        ("muc_do_xam_850", ("muc_do_xam_850", "850")),
        ("cuong_do_xam_850", ("cuong_do_xam_850", "850")),
        ("giá trị xám 850", ("xám", "850")),
        ("độ xám 850", ("xám", "850")),
        ("mức xám 850", ("xám", "850")),
        ("thang xám 850", ("xám", "850")),
    ],
)
def test_p1_11_and_p2_31_procedure_step_ids_and_vn_gray_labels_blocked_zero_echo(
    bad_id: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    """Astra P1-11 + P2-31: blocked across all 5 files (all 7 entry points) with strict 0 echo."""
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    b_clean = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
        bridge_id="IMP-46",
    )
    c_clean = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
        crown_id="IMP-46",
    )
    g_clean = estimate_particulate_graft_volume_and_mass(
        cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id="IMP-46",
    )

    with pytest.raises(BridgeError) as eb:
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=bad_id,
        )
    with pytest.raises(CrownTiBaseError) as ec:
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
            crown_id=bad_id,
        )
    b_mut = replace(b_clean)
    object.__setattr__(b_mut, "bridge_id", bad_id)
    with pytest.raises((ValueError, BridgeError)) as esb:
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)

    c_mut = replace(c_clean)
    object.__setattr__(c_mut, "crown_id", bad_id)
    with pytest.raises((ValueError, CrownTiBaseError)) as esc:
        bridge_and_tibase_biomechanics_summary(tibase_qc=c_mut)

    with pytest.raises(GraftRegionError) as eg:
        estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=bad_id,
        )
    with pytest.raises(SinusAugmentationQCError) as ess:
        sinus_augmentation_qc_summary(g_clean, site_id=bad_id)

    g_mut = replace(g_clean)
    object.__setattr__(g_mut, "defect_id", bad_id)
    with pytest.raises(SinusAugmentationQCError) as esg:
        sinus_augmentation_qc_summary(g_mut, site_id="IMP-46")

    for exc_info in (eb, ec, esb, esc, eg, ess, esg):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        for tok in secret_tokens:
            assert tok not in msg and tok not in rep


def test_p2_30_unrelated_coordinate_translation_does_not_snap_subthreshold_to_pass() -> None:
    """Astra P2-30: 4 - 1e-12 bridge height at x=+1000 and 3 - 1e-12 cap at y=+1000 MUST stay FAIL."""
    # 1. Bridge height 4 - 1e-12 (< 4.0) translated along x=+1000 (and z=+1000, y=+1000) -> FAIL!
    half_h = 2.0 - 0.5e-12
    bv, bf = _box_mesh((0.0, -half_h, -2.0), (12.0, half_h, 2.0))
    for shift in (
        np.array([0.0, 0.0, 0.0]),
        np.array([1000.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1000.0]),
        np.array([0.0, 1000.0, 0.0]),
    ):
        res_b = evaluate_bridge_connector_and_pontic_qc(
            bv + shift,
            bf,
            span_start_lps=shift,
            span_end_lps=shift + np.array([12.0, 0.0, 0.0]),
            occlusal_axis_lps=(0.0, 1.0, 0.0),
            min_connector_area_mm2=10.0,
            min_section_modulus_mm3=8.0,
            min_occluso_gingival_height_mm=4.0,
        )
        assert res_b.min_occluso_gingival_height_mm < 4.0
        assert res_b.occluso_gingival_height_ok is False
        assert res_b.connector_status == "FAIL"
        assert res_b.overall_status == "FAIL"
        assert "occluso_gingival_height_below_min" in res_b.violations

    # 2. Ti-base occlusal cap 3 - 1e-12 (< 3.0) translated along y=+1000 (and x=+1000, z=+1000) -> FAIL!
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0 - 1e-12))
    for shift in (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 1000.0, 0.0]),
        np.array([1000.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1000.0]),
    ):
        res_c = verify_tibase_axial_seating_and_chimney_clearance(
            cv + shift,
            cf,
            tibase_platform_lps=shift,
            tibase_axis_lps=(0.0, 0.0, 1.0),
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=2.0,
            min_occlusal_cap_mm=3.0,
        )
        assert res_c.min_occlusal_cap_mm_measured < 3.0
        assert res_c.occlusal_cap_ok is False
        assert res_c.overall_status == "FAIL"
        assert "occlusal_cap_below_min" in res_c.violations

    # 3. Ti-base radial wall 2 - 1e-12 (< 2.0) translated along z=+1000 (and x/y=+1000) -> FAIL!
    cv_w, cf_w = _box_mesh((-(4.0 - 1e-12), -4.0, 0.0), (4.0, 4.0, 8.0))
    for shift in (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1000.0]),
        np.array([0.0, 1000.0, 0.0]),
    ):
        res_w = verify_tibase_axial_seating_and_chimney_clearance(
            cv_w + shift,
            cf_w,
            tibase_platform_lps=shift,
            tibase_axis_lps=(0.0, 0.0, 1.0),
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=2.0,
            min_occlusal_cap_mm=3.0,
        )
        assert res_w.min_radial_wall_mm_measured < 2.0
        assert res_w.radial_wall_ok is False
        assert res_w.overall_status == "FAIL"
        assert "radial_wall_below_min" in res_w.violations


def test_p3_38_clean_vietnamese_colon_label_accepted_while_drive_paths_blocked() -> None:
    """Astra P3-38: 'Hàm dưới: răng 46' must NOT be misclassified as Windows drive 'i:' (user_path)."""
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))

    for clean_vi in (
        "Hàm dưới: răng 46",
        "Hàm trên: răng 16",
        "Cầu dưới: vị trí 35-37",
        "Mão tạm: trụ 46",
    ):
        b = evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=clean_vi,
        )
        c = verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
            crown_id=clean_vi,
        )
        summ = bridge_and_tibase_biomechanics_summary(bridge_qc=b, tibase_qc=c)
        assert summ["overall_status"] == "PASS"
        assert summ["bridge"]["bridge_id"] == clean_vi
        assert summ["tibase"]["crown_id"] == clean_vi

    # Genuine Windows drive paths still blocked with 0 echo
    for drive_id, secret in (
        ("I:" + "\\Patients\\SecretName\\scan.dcm", "SecretName"),
        ("i:" + "/Users/SecretName/crown.stl", "SecretName"),
        ("i: standalone_drive_token", "standalone_drive_token"),
        ("C:", ""),
    ):
        with pytest.raises(BridgeError) as eb:
            evaluate_bridge_connector_and_pontic_qc(
                bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
                bridge_id=drive_id,
            )
        with pytest.raises(CrownTiBaseError) as ec:
            verify_tibase_axial_seating_and_chimney_clearance(
                cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
                chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
                crown_id=drive_id,
            )
        if secret:
            assert secret not in str(eb.value)
            assert secret not in str(ec.value)


# ===========================================================================
# 5. AUDIT-V2169 Closures (P1-1..2, P2-1..5, P3-1..4)
# ===========================================================================


def _make_symlink_or_skip(link_path: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link_path.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if os.name == "nt":
            pytest.skip(f"Symlink unavailable on Windows without privilege: {exc}")
        raise


def _build_staircase_continuity(
    *,
    yaw_deg: float = 0.0,
    shift: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    use_path: bool = False,
    sp: float = 1.0,
    max_gap: float = 2.0,
    mode: str = "thick_step",
) -> Any:
    n = 61
    s = np.linspace(0.0, 60.0, n, dtype=np.float64)
    th = math.radians(yaw_deg)
    rot = np.array(
        [
            [math.cos(th), -math.sin(th), 0.0],
            [math.sin(th), math.cos(th), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    sh = np.asarray(shift, dtype=np.float64)
    pts = np.column_stack([s - 30.0, np.zeros(n), np.zeros(n)]) @ rot.T + sh
    arch = ArchCurve(
        control_points_lps=pts[[0, 30, 60]],
        sample_points_lps=pts,
        sample_tangents_lps=np.tile([1.0, 0.0, 0.0], (n, 1)) @ rot.T,
        sample_buccal_normals_lps=np.tile([0.0, -1.0, 0.0], (n, 1)) @ rot.T,
        sample_s_mm=s,
        arc_length_mm=60.0,
        midline_s_mm=30.0,
        arch_jaw="lower",
    )
    z_ax = np.arange(-2.0, 23.0 + 1e-9, sp, dtype=np.float64)
    y_ax = np.arange(-7.0, 8.0 + 1e-9, sp, dtype=np.float64)
    x_ax = np.arange(-31.0, 32.0 + 1e-9, sp, dtype=np.float64)
    zz, yy, xx = np.meshgrid(z_ax, y_ax, x_ax, indexing="ij")
    data = np.zeros_like(xx, dtype=bool)
    corr: Any = None if use_path else 0.5
    if mode == "tilted_zero_hop":
        segs = [
            (36.0, 39.0, 3.0, 5.0),
            (41.0, 44.0, 5.0, 7.0),
            (46.0, 49.0, 7.0, 9.0),
            (51.0, 54.0, 9.0, 11.0),
            (56.0, 59.0, 11.0, 13.0),
        ]
        for s0, s1, z0, z1 in segs:
            t_seg = np.clip((xx - (s0 - 30.0)) / max(1e-9, s1 - s0), 0.0, 1.0)
            zc = z0 + t_seg * (z1 - z0)
            data |= (xx >= s0 - 30.0) & (xx <= s1 - 30.0) & (yy * yy + (zz - zc) ** 2 <= 1.5 ** 2 + 1e-9)
    elif mode == "micro_step_default_corridor":
        corr = None
        for idx_i in range(9):
            s0 = 34.0 + 3.0 * idx_i
            s1 = s0 + 1.0
            zc = 3.0 + 0.8 * idx_i  # 6.4 mm total drift across 9 islands (> tol_trans = 3.0 mm)
            data |= (xx >= s0 - 30.0) & (xx <= s1 - 30.0) & (yy * yy + (zz - zc) ** 2 <= 1.5 ** 2 + 1e-9)
    elif mode == "intact_control":
        data |= (xx >= 36.0 - 30.0) & (xx <= 59.0 - 30.0) & (yy * yy + (zz - 7.0) ** 2 <= 1.5 ** 2 + 1e-9)
    else:
        if sp == 0.5:
            islands = [
                (36.0, 39.0, 3.0),
                (40.0, 43.0, 5.5),
                (44.0, 47.0, 8.0),
                (48.0, 51.0, 10.5),
                (52.0, 59.0, 13.0),
            ]
        elif use_path:
            islands = [(36.0, 40.0, 3.5), (42.0, 46.0, 6.0), (48.0, 52.0, 8.5), (54.0, 58.0, 10.5)]
        else:
            islands = [
                (36.0, 39.0, 3.0),
                (41.0, 44.0, 5.5),
                (46.0, 49.0, 8.0),
                (51.0, 54.0, 10.5),
                (56.0, 59.0, 13.0),
            ]
        for s0, s1, zc in islands:
            data |= (xx >= s0 - 30.0) & (xx <= s1 - 30.0) & (yy * yy + (zz - zc) ** 2 <= 1.5 ** 2 + 1e-9)

    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = rot * sp
    aff[:3, 3] = rot @ np.array([x_ax[0], y_ax[0], z_ax[0]], dtype=np.float64) + sh
    path = None
    if use_path:
        p_pts = np.array([[6.0, 0.0, 7.0], [18.0, 0.0, 7.0], [29.0, 0.0, 7.0]], dtype=np.float64) @ rot.T + sh
        path = CanalPath(p_pts, radii_mm=2.0)
    return canal_continuity_from_mask(
        LabelMap(data, aff),
        arch,
        site_s_mm=48.0,
        window_mm=9.0 if use_path else 10.0,
        max_gap_mm=max_gap,
        corridor_mm=corr,
        path=path,
    )


def test_audit_p1_1_thick_tube_staircase_and_tilted_drift_fail_closed() -> None:
    """AUDIT-V2169 P1-1 + XA-MATH-VERIF-MAIN P1-1: center-to-center & corridor drift blocks thick staircases."""
    # 1. 5-island staircase (10.0 mm drift, 20x corridor_mm=0.5) at origin & SE(3) 1000 mm
    c_orig = _build_staircase_continuity(yaw_deg=0.0, shift=(0.0, 0.0, 0.0))
    c_se3 = _build_staircase_continuity(yaw_deg=37.3, shift=(1000.0, -1000.0, 1000.0))
    assert c_se3.sides == c_orig.sides
    with pytest.raises(GeometryError):
        c_orig.require_continuous()
    with pytest.raises(GeometryError):
        c_se3.require_continuous()

    # 2. sp=0.5 mm, max_gap_mm=0.0, corridor_mm=0.5 mm (0 missing arch stations, 10.0 mm drift)
    c_fine = _build_staircase_continuity(sp=0.5, max_gap=0.0)
    c_fine_se3 = _build_staircase_continuity(yaw_deg=-28.4, shift=(-700.0, 850.0, -900.0), sp=0.5, max_gap=0.0)
    assert c_fine_se3.sides == c_fine.sides
    with pytest.raises(GeometryError):
        c_fine.require_continuous()
    with pytest.raises(GeometryError):
        c_fine_se3.require_continuous()

    # 3. 4-island staircase inside certified CanalPath (radii_mm=2.0, 7.0 mm drift inside 8.02 mm tube)
    c_path = _build_staircase_continuity(use_path=True)
    c_path_se3 = _build_staircase_continuity(yaw_deg=41.2, shift=(900.0, 750.0, -650.0), use_path=True)
    assert c_path_se3.sides == c_path.sides
    with pytest.raises(GeometryError):
        c_path.require_continuous()
    with pytest.raises(GeometryError):
        c_path_se3.require_continuous()

    # 4. Adversarial tilted islands (0.0 mm hop jump, 10.0 mm total drift) & 9-island micro-step
    with pytest.raises(GeometryError):
        _build_staircase_continuity(mode="tilted_zero_hop").require_continuous()
    with pytest.raises(GeometryError):
        _build_staircase_continuity(mode="micro_step_default_corridor").require_continuous()

    # 5. Positive control: intact r=1.5 mm canal passes at origin and SE(3) 1000 mm
    assert _build_staircase_continuity(mode="intact_control", use_path=True).require_continuous() == 0.0
    assert (
        _build_staircase_continuity(
            yaw_deg=37.3, shift=(1000.0, -1000.0, 1000.0), mode="intact_control", use_path=True
        ).require_continuous()
        == 0.0
    )


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens"),
    [
        # P1-2: Cyrillic & Greek homoglyph lookalikes
        ("ScheduledProcedureSte\u0440ID-Q7", ("\u0440", "Q7", "ScheduledProcedureSte")),
        ("PerformedProcedureSte\u0440ID-Q7", ("\u0440", "Q7", "PerformedProcedureSte")),
        ("gia_tri_x\u0430m_850", ("\u0430", "850", "gia_tri")),
        ("độ x\u0430m 850", ("\u0430", "850", "độ")),
        ("ScheduledProcedureSte\u03c1ID-Q7", ("\u03c1", "Q7")),
        ("gr\u0430y_850", ("\u0430", "850")),
        ("Op\u0435ratorsName-DrX", ("\u0435", "DrX")),
        ("\u0421:secret_drive", ("\u0421", "secret_drive")),
        # P2-5: Plain-ASCII Vietnamese/English gray-value & PS3.15 tag names
        ("xam_850", ("xam_850", "850")),
        ("trung_binh_xam_850", ("trung_binh_xam_850", "850")),
        ("gia_tri_anh_xam_850", ("gia_tri_anh_xam_850", "850")),
        ("gray_850", ("gray_850", "850")),
        ("grey_850", ("grey_850", "850")),
        ("grayscale_850", ("grayscale_850", "850")),
        ("OperatorsName-DrX", ("OperatorsName", "DrX")),
        ("DeviceSerialNumber-99", ("DeviceSerialNumber", "99")),
    ],
)
def test_audit_p1_2_and_p2_5_homoglyphs_gray_values_and_ps315_blocked_zero_echo(
    bad_id: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    """AUDIT-V2169 P1-2 + P2-5: Cyrillic/Greek homoglyphs, plain-ASCII gray-value & PS3.15 tags blocked (0 echo)."""
    bv, bf = _box_mesh((0.0, 0.0, -2.0), (10.0, 4.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    b_clean = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
        bridge_id="IMP-46",
    )
    c_clean = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
        crown_id="IMP-46",
    )
    g_clean = estimate_particulate_graft_volume_and_mass(
        cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id="IMP-46",
    )

    with pytest.raises(BridgeError) as eb:
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=bad_id,
        )
    with pytest.raises(CrownTiBaseError) as ec:
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
            crown_id=bad_id,
        )
    b_mut = replace(b_clean)
    object.__setattr__(b_mut, "bridge_id", bad_id)
    with pytest.raises((ValueError, BridgeError)) as esb:
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)

    c_mut = replace(c_clean)
    object.__setattr__(c_mut, "crown_id", bad_id)
    with pytest.raises((ValueError, CrownTiBaseError)) as esc:
        bridge_and_tibase_biomechanics_summary(tibase_qc=c_mut)

    with pytest.raises(GraftRegionError) as eg:
        estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=bad_id,
        )
    with pytest.raises(SinusAugmentationQCError) as ess:
        sinus_augmentation_qc_summary(g_clean, site_id=bad_id)

    g_mut = replace(g_clean)
    object.__setattr__(g_mut, "defect_id", bad_id)
    with pytest.raises(SinusAugmentationQCError) as esg:
        sinus_augmentation_qc_summary(g_mut, site_id="IMP-46")

    for exc_info in (eb, ec, esb, esc, eg, ess, esg):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        assert bad_id not in msg and bad_id not in rep
        for tok in secret_tokens:
            assert tok not in msg and tok not in rep


def test_audit_p3_1_dangling_combining_mark_drive_blocked_and_nfd_vietnamese_preserved() -> None:
    """AUDIT-V2169 P3-1: dangling combining mark before C:secret blocked; NFC & NFD Vietnamese colons pass."""
    bv, bf = _box_mesh((0.0, 0.0, -2.0), (10.0, 4.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    b_clean = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
        bridge_id="IMP-46",
    )

    for bad_drive in (" \u0301C:secret_tok", "X\u0301C:secret_tok", " \u0301~" + "\\secret_tok"):
        with pytest.raises(BridgeError) as eb:
            evaluate_bridge_connector_and_pontic_qc(
                bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
                bridge_id=bad_drive,
            )
        with pytest.raises(CrownTiBaseError) as ec:
            verify_tibase_axial_seating_and_chimney_clearance(
                cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
                chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
                crown_id=bad_drive,
            )
        b_mut = replace(b_clean)
        object.__setattr__(b_mut, "bridge_id", bad_drive)
        with pytest.raises((ValueError, BridgeError)) as es:
            bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)
        for exc_info in (eb, ec, es):
            assert "secret_tok" not in str(exc_info.value)

    for raw_vi in ("Hàm dưới: răng 46", "Vị trí: răng 36"):
        for form in ("NFC", "NFD"):
            vi_id = unicodedata.normalize(form, raw_vi)
            rb = evaluate_bridge_connector_and_pontic_qc(
                bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
                bridge_id=vi_id,
            )
            rc = verify_tibase_axial_seating_and_chimney_clearance(
                cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
                chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
                crown_id=vi_id,
            )
            sm = bridge_and_tibase_biomechanics_summary(bridge_qc=rb, tibase_qc=rc)
            assert sm["overall_status"] == "PASS" and sm["phi_free"] is True


def test_audit_p2_1_case_store_rejects_nonfinite_json_and_wraps_utf8_errors_zero_echo(tmp_path: Path) -> None:
    """AUDIT-V2169 P2-1: Reject NaN/Infinity/1e400 across all 4 json.loads gates & wrap UnicodeDecodeError (0 echo)."""
    # 1. consent_and_rights.json
    c_con = create_case(tmp_path, "IVN-P21-CON")
    for tok in ("NaN", "Infinity", "-Infinity", "1e400", "-1e400"):
        (c_con / "consent_and_rights.json").write_text(
            f'{{"purposes_allowed":["internal_dev"],"revoked":false,"x":{tok}}}',
            encoding="utf-8",
        )
        with pytest.raises(CaseError):
            assert_purpose(c_con, "internal_dev")
    (c_con / "consent_and_rights.json").write_bytes(b"\xff\xfe\x00SECRET_CONSENT_PHI")
    with pytest.raises(CaseError) as e_con:
        assert_purpose(c_con, "internal_dev")
    assert "SECRET_CONSENT_PHI" not in str(e_con.value) and e_con.value.__cause__ is None

    # 2. audit.log
    c_aud = create_case(tmp_path, "IVN-P21-AUD")
    orig_audit = (c_aud / "audit.log").read_text(encoding="utf-8")
    for tok in ("NaN", "Infinity", "-Infinity", "1e400"):
        (c_aud / "audit.log").write_text(
            orig_audit + f'{{"t":"2026-01-01T00:00:00Z","event":"note","x":{tok}}}\n',
            encoding="utf-8",
        )
        with pytest.raises(CaseError):
            verify_integrity(c_aud)
    (c_aud / "audit.log").write_bytes(b"\xff\xfe\x00SECRET_AUDIT_PHI")
    with pytest.raises(CaseError) as e_aud:
        verify_integrity(c_aud)
    assert "SECRET_AUDIT_PHI" not in str(e_aud.value) and e_aud.value.__cause__ is None

    # 3. raw/manifest.json (and _manifest_canonical_bytes / _atomic_write_json allow_nan=False)
    c_man = create_case(tmp_path, "IVN-P21-MAN")
    mp = c_man / "raw" / "manifest.json"
    orig_man = mp.read_text(encoding="utf-8")
    for tok in ("NaN", "Infinity", "-Infinity", "1e400"):
        mp.write_text(orig_man.rstrip().rstrip("}") + f',"extra":{tok}}}', encoding="utf-8")
        with pytest.raises(CaseError):
            compute_manifest_sha256(c_man)
        with pytest.raises(CaseError):
            verify_integrity(c_man)
    mp.write_bytes(b"\xff\xfe\x00SECRET_MANIFEST_PHI")
    with pytest.raises(CaseError) as e_man:
        compute_manifest_sha256(c_man)
    assert "SECRET_MANIFEST_PHI" not in str(e_man.value) and e_man.value.__cause__ is None
    with pytest.raises(CaseError):
        cs._manifest_canonical_bytes({"case_id": "IVN-P21-MAN", "sources": [], "x": math.nan})

    # 4. plan/plan.json & .case_salt UTF-8 decode protection
    c_pln = create_case(tmp_path, "IVN-P21-PLN")
    for tok in ("NaN", "Infinity", "-Infinity", "1e400"):
        (c_pln / "plan" / "plan.json").write_text(f'{{"extra":{tok}}}', encoding="utf-8")
        with pytest.raises(CaseError):
            load_case_plan(c_pln, {})
    (c_pln / "plan" / "plan.json").write_bytes(b"\xff\xfe\x00SECRET_PLAN_PHI")
    with pytest.raises(CaseError) as e_pln:
        load_case_plan(c_pln, {})
    assert "SECRET_PLAN_PHI" not in str(e_pln.value) and e_pln.value.__cause__ is None

    (c_pln / CASE_SALT_FILENAME).write_bytes(b"\xff\xfe\x00SECRET_SALT_PHI")
    with pytest.raises(CaseError) as e_salt:
        verify_integrity(c_pln)
    assert "SECRET_SALT_PHI" not in str(e_salt.value) and e_salt.value.__cause__ is None


def test_audit_p2_2_rejects_symlink_audit_log_before_write_and_symlink_case_dir_in_load_plan(
    tmp_path: Path,
) -> None:
    """AUDIT-V2169 P2-2: symlink audit.log blocked BEFORE writing in register_source; symlink case_dir blocked in load_case_plan."""
    c_dir = create_case(tmp_path, "IVN-P22-AUD")
    manifest_before = (c_dir / "raw" / "manifest.json").read_text(encoding="utf-8")
    victim = tmp_path / "external_victim.txt"
    victim.write_text("INIT\n", encoding="utf-8")
    (c_dir / "audit.log").unlink()
    _make_symlink_or_skip(c_dir / "audit.log", victim)

    src = tmp_path / "scan.stl"
    src.write_bytes(b"solid t\nendsolid t\n")
    with pytest.raises(CaseError):
        register_source(c_dir, "ios_lower", src)
    assert victim.read_text(encoding="utf-8") == "INIT\n"
    assert not (c_dir / "raw" / "ios_lower").exists()
    assert (c_dir / "raw" / "manifest.json").read_text(encoding="utf-8") == manifest_before

    valid_case = create_case(tmp_path, "IVN-P22-PLN")
    (valid_case / "plan" / "plan.json").write_text('{"implants": []}', encoding="utf-8")
    sym_case = tmp_path / "IVN-P22-SYM"
    _make_symlink_or_skip(sym_case, valid_case, target_is_directory=True)
    with pytest.raises(CaseError):
        load_case_plan(sym_case, {"implants": []})


def test_audit_p2_3_and_p3_4_encapsulated_document_un_and_deferred_unreadable_flagged_zero_echo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V2169 P2-3 + P3-4: top-level (0042,0011) OB PDF, VR=UN, deferred >65KB & OB or OW / OF / OD flagged."""
    cid = "IVN-OPAQUE-02"
    ds = _make_base_dicom_dataset()
    ds.PatientName = cid
    ds.PatientID = cid
    ds.add_new(0x00420010, "ST", "Report_SecretPatient_Title")
    ds.add_new(0x00420011, "OB", b"%PDF-1.4 SecretPdfPatient DOB 1980-01-01" + b"\x00" * 70_000)
    ds.add_new(0x00089999, "UN", b"SecretUnTagPayload_0912345678" + b"\x00" * 70_000)
    icon_item = Dataset()
    icon_item.add_new(0x7FE00008, "OF", b"\x00\x00\x80\x3F")
    icon_item.add_new(0x7FE00009, "OD", b"\x00" * 8)
    ds.add_new(0x00880200, "SQ", [icon_item])

    dcm_dir = tmp_path / "p23_disk"
    dcm_dir.mkdir()
    raw_bytes = _serialize_dicom(ds)
    (dcm_dir / "slice_0001.dcm").write_bytes(raw_bytes)
    findings = scan_dicom_identifiers(dcm_dir, cid)
    tags = {f["tag"] for f in findings}
    assert {"DocumentTitle", "EncapsulatedDocument", "(0008,9999)", "IconImageSequence", "FloatPixelData", "DoubleFloatPixelData"} <= tags
    dumped = json.dumps(findings, ensure_ascii=False)
    for sec in ("SecretPatient", "SecretPdfPatient", "SecretUnTagPayload", "0912345678"):
        assert sec not in dumped

    # Also test ImplicitVR "OB or OW" element inside opaque container
    assert {"OB or OW", "OF", "OD"} <= cs._OPAQUE_BINARY_VRS
    ds_imp = _make_base_dicom_dataset()
    it_imp = Dataset()
    it_imp._dict[pydicom.tag.Tag(0x7FE0, 0x0010)] = pydicom.DataElement(
        pydicom.tag.Tag(0x7FE0, 0x0010), "OB or OW", b"\x01\x02"
    )
    ds_imp.add_new(0x00880200, "SQ", [it_imp])
    f_imp: list[dict[str, str]] = []
    cs._scan_dataset(ds_imp, "file_0001", cid, f_imp)
    assert "PixelData" in {f["tag"] for f in f_imp}

    # Unavailable deferred >65 KB stream via BytesIO for (0042,0011) OB and (0008,9999) UN
    orig_dcmread = pydicom.dcmread
    mem_dir = tmp_path / "p23_deferred"
    mem_dir.mkdir()
    (mem_dir / "slice_0001.dcm").write_bytes(b"placeholder")
    monkeypatch.setattr(
        cs.pydicom,
        "dcmread",
        lambda _p, **kw: orig_dcmread(io.BytesIO(raw_bytes), **kw),
    )
    mem_findings = scan_dicom_identifiers(mem_dir, cid)
    mem_tags = {f["tag"] for f in mem_findings}
    assert {"EncapsulatedDocument", "(0008,9999)"} <= mem_tags
    monkeypatch.setattr(cs.pydicom, "dcmread", orig_dcmread)


def test_audit_p2_4_and_p3_3_sinus_height_consistency_uncertainty_cap_and_noncert_rbh_finiteness() -> None:
    """AUDIT-V2169 P2-4 + P3-3: 4.2 > peak 4.0 fails, uncertainty bounded <= 10%, non-certified NaN/Inf RBH rejected."""
    u, v = np.meshgrid(np.linspace(-5.0, 5.0, 21), np.linspace(-5.0, 5.0, 21), indexing="ij")
    cone4 = 4.0 * np.maximum(0.0, 1.0 - np.hypot(u, v) / 4.0)
    w_trap = np.ones(cone4.shape, dtype=np.float64)
    w_trap[[0, -1], :] *= 0.5
    w_trap[:, [0, -1]] *= 0.5
    lifted = cone4 > max(1e-6, 1e-3 * 4.0)
    v4 = float(np.sum(cone4[lifted] * w_trap[lifted]) * 0.25)
    limits = dict(
        grid_spacing_u_mm=0.5,
        grid_spacing_v_mm=0.5,
        max_lift_height_mm=4.0,
        max_membrane_slope_deg=60.0,
        max_tenting_aspect_ratio=4.0,
    )

    # 1. P2-4a: Declared elevation_height_mm = 4.2 (> peak 4.0) or straddling 4.0 + 1e-7 MUST fail closed!
    for bad_elev in (4.2, 3.8, 4.0 + 1e-7):
        bad_h = _certified_lift_result(
            cone4,
            elevation_height_mm=bad_elev,
            planned_volume_mm3=v4,
            planned_volume_cm3=v4 / 1000.0,
            discretization_uncertainty_mm3=0.1,
        )
        with pytest.raises(SinusLiftError):
            evaluate_sinus_membrane_tenting_qc(bad_h, **limits)

    # 2. P2-4b: Unbounded discretization_uncertainty_mm3 (500 on 500, or >10% of planned_volume_mm3) MUST fail closed!
    for pvol, unc in ((500.0, 500.0), (500.0, 55.0), (v4, 0.25 * v4)):
        bad_u = _certified_lift_result(
            cone4,
            elevation_height_mm=4.0,
            planned_volume_mm3=pvol,
            planned_volume_cm3=pvol / 1000.0,
            discretization_uncertainty_mm3=unc,
        )
        with pytest.raises(SinusLiftError):
            evaluate_sinus_membrane_tenting_qc(bad_u, **limits)

    # 3. P3-3: Non-certified SinusLiftResult with NaN/Inf/negative in residual_bone_height_mm / rbh_lower_bound_mm rejected!
    for field_override in (
        dict(residual_bone_height_mm=math.nan, rbh_lower_bound_mm=None),
        dict(residual_bone_height_mm=math.inf, rbh_lower_bound_mm=None),
        dict(residual_bone_height_mm=-0.5, rbh_lower_bound_mm=None),
        dict(residual_bone_height_mm=None, rbh_lower_bound_mm=math.nan),
        dict(residual_bone_height_mm=None, rbh_lower_bound_mm=-math.inf),
        dict(residual_bone_height_mm=None, rbh_lower_bound_mm=None, residual_bone_height_display_mm=math.nan),
    ):
        bad_nc = _certified_lift_result(
            cone4,
            elevation_height_mm=4.0,
            planned_volume_mm3=v4,
            planned_volume_cm3=v4 / 1000.0,
            discretization_uncertainty_mm3=0.1,
            rbh_status="UNAVAILABLE",
            rbh_after_budget_mm=None,
            rbh_lower_bound_after_budget_mm=None,
            **field_override,
        )
        with pytest.raises(SinusLiftError):
            evaluate_sinus_membrane_tenting_qc(bad_nc, require_certified_rbh=False, **limits)

    # Positive control: consistent 4.0 mm cone passes
    ok_cone = _certified_lift_result(
        cone4,
        elevation_height_mm=4.0,
        planned_volume_mm3=v4,
        planned_volume_cm3=v4 / 1000.0,
        discretization_uncertainty_mm3=0.1,
    )
    assert evaluate_sinus_membrane_tenting_qc(ok_cone, **limits).status == "PASS"


def test_audit_p3_2_bridge_eps_a_eps_z_scaling_and_tibase_non_dyadic_radial_wall() -> None:
    """AUDIT-V2169 P3-2: A=16-1e-12 & Z=32/3-1e-12 stay FAIL at y/z=+1000; exact SE(3) 1000mm & r=2.3 PASS."""
    # 1. Sub-threshold area (16 - 1e-12) & modulus (32/3 - 1e-12) stay FAIL on ALL +1000 mm shifts
    s_a = math.sqrt(16.0 - 1e-12) / 2.0
    s_z = (((32.0 / 3.0 - 1e-12) * 6.0) ** (1.0 / 3.0)) / 2.0
    sub_cases = [
        (_box_mesh((0.0, -s_a, -s_a), (12.0, s_a, s_a)), 16.0, 8.0, "connector_area_below_min"),
        (_box_mesh((0.0, -2.0, -((16.0 - 1e-12) / 8.0)), (12.0, 2.0, (16.0 - 1e-12) / 8.0)), 16.0, 8.0, "connector_area_below_min"),
        (_box_mesh((0.0, -s_z, -s_z), (12.0, s_z, s_z)), 10.0, 32.0 / 3.0, "section_modulus_below_min"),
        (
            _box_mesh((0.0, -2.0, -(((32.0 / 3.0 - 1e-12) * 6.0 / 16.0) / 2.0)), (12.0, 2.0, ((32.0 / 3.0 - 1e-12) * 6.0 / 16.0) / 2.0)),
            10.0,
            32.0 / 3.0,
            "section_modulus_below_min",
        ),
    ]
    for (bv_sub, bf_sub), req_a, req_z, exp_viol in sub_cases:
        for sh in (
            np.array([0.0, 0.0, 0.0]),
            np.array([1000.0, 0.0, 0.0]),
            np.array([0.0, 1000.0, 0.0]),
            np.array([0.0, 0.0, 1000.0]),
        ):
            rb = evaluate_bridge_connector_and_pontic_qc(
                bv_sub + sh,
                bf_sub,
                span_start_lps=sh,
                span_end_lps=sh + np.array([12.0, 0.0, 0.0]),
                occlusal_axis_lps=(0.0, 1.0, 0.0),
                min_connector_area_mm2=req_a,
                min_section_modulus_mm3=req_z,
                min_occluso_gingival_height_mm=3.0,
            )
            assert rb.overall_status == "FAIL"
            assert exp_viol in rb.violations

    # 2. Exact boundary bridge (h=4, A=16, Z=32/3) & non-dyadic Ti-base (ch_r=2.0, req_wall=0.3, r=2.3) PASS 60/60 SE(3) 1000 mm
    bv_ex, bf_ex = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    cv_ex, cf_ex = _box_mesh((-2.3, -2.3, 0.0), (2.3, 2.3, 8.0))
    rng = np.random.default_rng(2169)
    for _ in range(60):
        rot = Rotation.random(random_state=rng).as_matrix()
        t_vec = rng.normal(size=3)
        t_vec = t_vec / float(np.linalg.norm(t_vec)) * 1000.0
        rb_ok = evaluate_bridge_connector_and_pontic_qc(
            (bv_ex @ rot.T) + t_vec,
            bf_ex,
            span_start_lps=t_vec,
            span_end_lps=(np.array([12.0, 0.0, 0.0]) @ rot.T) + t_vec,
            occlusal_axis_lps=np.array([0.0, 1.0, 0.0]) @ rot.T,
            min_connector_area_mm2=16.0,
            min_section_modulus_mm3=32.0 / 3.0,
            min_occluso_gingival_height_mm=4.0,
        )
        rc_ok = verify_tibase_axial_seating_and_chimney_clearance(
            (cv_ex @ rot.T) + t_vec,
            cf_ex,
            tibase_platform_lps=t_vec,
            tibase_axis_lps=np.array([0.0, 0.0, 1.0]) @ rot.T,
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=0.3,
            min_occlusal_cap_mm=3.0,
        )
        assert rb_ok.overall_status == "PASS"
        assert rc_ok.overall_status == "PASS"
        assert rc_ok.min_radial_wall_mm_measured >= 0.3
        assert rc_ok.min_radial_wall_mm_measured == pytest.approx(0.3, abs=1e-11)
        assert bridge_and_tibase_biomechanics_summary(bridge_qc=rb_ok, tibase_qc=rc_ok)["overall_status"] == "PASS"

    rc_origin23 = verify_tibase_axial_seating_and_chimney_clearance(
        cv_ex,
        cf_ex,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=0.3,
        min_occlusal_cap_mm=3.0,
    )
    assert rc_origin23.overall_status == "PASS" and rc_origin23.min_radial_wall_mm_measured == 0.3

    # Sub-threshold non-dyadic r = 2.3 - 1e-12 stays FAIL
    cv_sub23, cf_sub23 = _box_mesh((-(2.3 - 1e-12), -2.3, 0.0), (2.3, 2.3, 8.0))
    rc_fail23 = verify_tibase_axial_seating_and_chimney_clearance(
        cv_sub23,
        cf_sub23,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=0.3,
        min_occlusal_cap_mm=3.0,
    )
    assert rc_fail23.overall_status == "FAIL" and "radial_wall_below_min" in rc_fail23.violations


# ===========================================================================
# 6. AUDIT-V2169R Closures (P1-1 Latin Small Caps/Ext-B & P2-1 Non-ASCII Nd/Colon)
# ===========================================================================


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens"),
    [
        # AUDIT-V2169R P1-1: Latin Small Capitals & Latin-Extended-B / IPA lookalikes
        ("ScheduledProcedureSte\u1d18ID-Q7", ("\u1d18", "Q7", "ScheduledProcedureSte")),
        ("PerformedProcedureSte\u1d18ID-Q7", ("\u1d18", "Q7", "PerformedProcedureSte")),
        ("gia_tri_x\u1d00m_850", ("\u1d00", "850", "gia_tri")),
        ("độ x\u1d00m 850", ("\u1d00", "850", "độ")),
        ("P\u1d00tientName-Nguyen", ("\u1d00", "Nguyen")),
        ("B\u1d07nhNhan-Nguyen", ("\u1d07", "Nguyen")),
        ("H\u1d1c_850", ("\u1d1c", "850")),
        ("Oper\u1d00torsName-DrX", ("\u1d00", "DrX")),
        ("D\u1d07viceSerialNumber-99", ("\u1d07", "99")),
        ("\u019fperatorsName", ("\u019f", "peratorsName")),
        ("\u1d04:secret", ("\u1d04", "secret")),
        # Non-PHI Latin Small Capital / Ext-B / IPA lookalikes also fail closed
        ("IMP-\u1d18-Q9", ("\u1d18", "Q9")),
        ("IMP-\u0250-Q9", ("\u0250", "Q9")),
        ("IMP-\u0131-Q9", ("\u0131", "Q9")),
        ("IMP-\u0261-Q9", ("\u0261", "Q9")),
        # AUDIT-V2169R P2-1: Non-ASCII decimal digits (Nd), other numbers (No), & colon/slash homoglyphs
        ("xam_\u0668\u0665\u0660", ("\u0668", "xam_")),
        ("gray_\u0668\u0665\u0660", ("\u0668", "gray_")),
        ("grey_\u0668\u0665\u0660", ("\u0668", "grey_")),
        ("D\u0662_site", ("\u0662", "_site")),
        ("density_\u0668\u0665\u0660", ("\u0668", "density_")),
        ("bn\u0661\u0662\u0663\u0664", ("\u0661", "bn")),
        ("0010,\u0660\u0660\u0661\u0660", ("\u0660", "0010")),
        ("C\u2236secret", ("\u2236", "secret")),
        ("C\ua789secret", ("\ua789", "secret")),
        ("C\ufe55secret", ("\ufe55", "secret")),
        ("C\uff1asecret", ("\uff1a", "secret")),
        ("IMP-\u0664\u0666", ("\u0664",)),
        ("IMP-\u096a\u096c", ("\u096a",)),
        ("IMP-\uff14\uff16", ("\uff14",)),
        ("D\u2777_site", ("\u2777", "_site")),
        ("IMP\u223646", ("\u2236",)),
        ("IMP\u221546", ("\u2215",)),
    ],
)
def test_audit_r3_p1_1_and_p2_1_latin_small_caps_unicode_digits_and_colons_blocked_zero_echo(
    bad_id: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    """AUDIT-V2169R P1-1 & P2-1: Latin Small Caps, Ext-B, non-ASCII Nd/No digits, and colon homoglyphs fail closed (0 echo)."""
    bv, bf = _box_mesh((0.0, 0.0, -2.0), (10.0, 4.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    b_clean = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
        bridge_id="IMP-46",
    )
    c_clean = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
        crown_id="IMP-46",
    )
    g_clean = estimate_particulate_graft_volume_and_mass(
        cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id="IMP-46",
    )

    with pytest.raises(BridgeError) as eb:
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=bad_id,
        )
    with pytest.raises(CrownTiBaseError) as ec:
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
            crown_id=bad_id,
        )
    b_mut = replace(b_clean)
    object.__setattr__(b_mut, "bridge_id", bad_id)
    with pytest.raises((ValueError, BridgeError)) as esb:
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)

    c_mut = replace(c_clean)
    object.__setattr__(c_mut, "crown_id", bad_id)
    with pytest.raises((ValueError, CrownTiBaseError)) as esc:
        bridge_and_tibase_biomechanics_summary(tibase_qc=c_mut)

    with pytest.raises(GraftRegionError) as eg:
        estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=bad_id,
        )
    with pytest.raises(SinusAugmentationQCError) as ess:
        sinus_augmentation_qc_summary(g_clean, site_id=bad_id)

    g_mut = replace(g_clean)
    object.__setattr__(g_mut, "defect_id", bad_id)
    with pytest.raises(SinusAugmentationQCError) as esg:
        sinus_augmentation_qc_summary(g_mut, site_id="IMP-46")

    for exc_info in (eb, ec, esb, esc, eg, ess, esg):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        assert bad_id not in msg and bad_id not in rep
        for tok in secret_tokens:
            assert tok not in msg and tok not in rep


def test_audit_r3_all_134_vietnamese_letters_and_clean_labels_preserved_nfc_nfd() -> None:
    """AUDIT-V2169R P1-1 & P2-1 positive control: all 134 Vietnamese letters & clean colon labels pass NFC & NFD."""
    bv, bf = _box_mesh((0.0, 0.0, -2.0), (10.0, 4.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))

    vi_lower = (
        "àáảãạăằắẳẵặâầấẩẫậ"
        "èéẻẽẹêềếểễệ"
        "ìíỉĩị"
        "òóỏõọôồốổỗộơờớởỡợ"
        "ùúủũụưừứửữự"
        "ỳýỷỹỵ"
        "đ"
    )
    vi_134 = vi_lower + vi_lower.upper()
    assert len(vi_134) == 134

    # Test all 134 Vietnamese letters in safe chunked labels (<= 128 chars, avoiding accidental F06 tokens)
    chunks = [f"vị_trí_{vi_134[i : i + 20]}" for i in range(0, len(vi_134), 20)]
    labels = chunks + [
        "Hàm dưới: răng 46",
        "Vị trí: răng 36",
        "Cầu dưới: vị trí 35-37",
        "Mão tạm: trụ 46",
        "huấn_luyện_mô_hình",
    ]
    for raw_label in labels:
        for form in ("NFC", "NFD"):
            vi_id = unicodedata.normalize(form, raw_label)
            rb = evaluate_bridge_connector_and_pontic_qc(
                bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
                bridge_id=vi_id,
            )
            rc = verify_tibase_axial_seating_and_chimney_clearance(
                cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
                chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
                crown_id=vi_id,
            )
            sm = bridge_and_tibase_biomechanics_summary(bridge_qc=rb, tibase_qc=rc)
            assert sm["overall_status"] == "PASS" and sm["phi_free"] is True
            assert sm["bridge"]["bridge_id"] == vi_id
            assert sm["tibase"]["crown_id"] == vi_id


# ===========================================================================
# 7. AUDIT-V2169R2 R4 Closures (P1-1 CanalSafetyConfig path, P1-2 Unified Guard, P2-1 DICOM Free Text)
# ===========================================================================


def test_audit_r4_p1_1_canal_safety_config_from_mask_forwards_selected_path_blocks_detour_gap() -> None:
    """AUDIT-V2169R2 P1-1: CanalSafetyConfig.from_mask forwards path so a 5 mm off-axis detour cannot mask a 5 mm gap."""
    from ivn.decision.model import ImplantPlan
    from ivn.safety_link import CanalSafetyConfig, SafetyLinkConfig, SafetyLinkError, measure_safety

    arch = _straight_lower_arch()
    cpath = CanalPath(np.array([[2.0, 3.0, 3.0], [18.0, 3.0, 3.0]], dtype=np.float64), radii_mm=2.0)
    kw = dict(site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0)
    plan = ImplantPlan("standard", 3.0, 8.0, (10.0, 3.0, 17.0), (0.0, 0.0, -1.0), "none")

    def _clearance(cfg: CanalSafetyConfig) -> Any:
        return measure_safety(plan, SafetyLinkConfig(canal=cfg), error_budget_mm=0.0)

    # 1. Intact control: both direct path=P and CanalSafetyConfig.from_mask pass with analytic 2.5 mm clearance
    # (platform z=17, length=8 -> apex z=9; canal z=3, r_canal=2.0, r_implant=1.5 -> 9 - 3 - 2.0 - 1.5 = 2.5 mm).
    m = np.zeros((20, 20, 41), dtype=bool)
    m[3, 3, 2:19] = True
    lm_intact = LabelMap(m.copy(), np.eye(4, dtype=np.float64))
    direct_intact = canal_continuity_from_mask(lm_intact, arch, path=cpath, **kw)
    linked_intact = CanalSafetyConfig.from_mask(cpath, lm_intact, arch, **kw)
    assert linked_intact.canal_continuity == direct_intact
    assert direct_intact.require_continuous() == 0.0
    ms_direct_intact = _clearance(CanalSafetyConfig(cpath, None, direct_intact))
    ms_linked_intact = _clearance(linked_intact)
    assert ms_direct_intact.metrics["clearance_canal_min_effective_mm"] == pytest.approx(2.5, abs=1e-9)
    assert ms_linked_intact.metrics["clearance_canal_min_effective_mm"] == pytest.approx(2.5, abs=1e-9)

    # 2. 5 mm gap without detour: both direct and linked block with None
    m[3, 3, 8:13] = False
    lm_gap = LabelMap(m.copy(), np.eye(4, dtype=np.float64))
    direct_gap = canal_continuity_from_mask(lm_gap, arch, path=cpath, **kw)
    linked_gap = CanalSafetyConfig.from_mask(cpath, lm_gap, arch, **kw)
    assert linked_gap.canal_continuity == direct_gap
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        direct_gap.require_continuous()
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        linked_gap.canal_continuity.require_continuous()  # type: ignore[union-attr]
    ms_gap = _clearance(linked_gap)
    assert ms_gap.metrics["clearance_canal_min_effective_mm"] is None
    assert "canal_gap" in ms_gap.reasons["clearance_canal_min_effective_mm"]

    # 3. Exact AUDIT-V2169R2 P1-1 repro: connected parallel segment 5 mm off-axis (z=8, outside r=2+2=4 mm)
    # MUST NOT hide the 5 mm gap in either direct path=P OR CanalSafetyConfig.from_mask -> measure_safety!
    m[3:9, 3, [2, 18]] = True
    m[8, 3, 2:19] = True
    lm_detour = LabelMap(m.copy(), np.eye(4, dtype=np.float64))
    direct_detour = canal_continuity_from_mask(lm_detour, arch, path=cpath, **kw)
    linked_detour = CanalSafetyConfig.from_mask(cpath, lm_detour, arch, **kw)
    assert linked_detour.canal_continuity == direct_detour
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        direct_detour.require_continuous()
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        linked_detour.canal_continuity.require_continuous()  # type: ignore[union-attr]
    ms_direct_detour = _clearance(CanalSafetyConfig(cpath, None, direct_detour))
    ms_linked_detour = _clearance(linked_detour)
    for ms in (ms_direct_detour, ms_linked_detour):
        assert ms.metrics["clearance_canal_path_mm"] is None
        assert ms.metrics["clearance_canal_path_effective_mm"] is None
        assert ms.metrics["collision_canal_path"] is None
        assert ms.metrics["clearance_canal_min_effective_mm"] is None
        assert "canal_gap" in ms.reasons["clearance_canal_min_effective_mm"]

    # 4. SE(3) 1000 mm invariance on the P1-1 detour repro
    rot = Rotation.from_euler("z", 37.3, degrees=True).as_matrix()
    shift = np.array([1000.0, -1000.0, 1000.0], dtype=np.float64)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3], pose[:3, 3] = rot, shift
    arch_xf = ArchCurve(
        control_points_lps=(arch.control_points_lps @ rot.T) + shift,
        sample_s_mm=arch.sample_s_mm.copy(),
        sample_points_lps=(arch.sample_points_lps @ rot.T) + shift,
        sample_tangents_lps=arch.sample_tangents_lps @ rot.T,
        sample_buccal_normals_lps=arch.sample_buccal_normals_lps @ rot.T,
        arc_length_mm=arch.arc_length_mm,
        midline_s_mm=arch.midline_s_mm,
        arch_jaw=arch.arch_jaw,
    )
    cpath_xf = CanalPath((cpath.points @ rot.T) + shift, radii_mm=2.0)
    plan_xf = ImplantPlan(
        "standard",
        3.0,
        8.0,
        tuple((np.array([10.0, 3.0, 17.0]) @ rot.T + shift).tolist()),
        tuple((np.array([0.0, 0.0, -1.0]) @ rot.T).tolist()),
        "none",
    )
    linked_detour_xf = CanalSafetyConfig.from_mask(cpath_xf, LabelMap(m.copy(), pose), arch_xf, **kw)
    assert linked_detour_xf.canal_continuity.sides == linked_detour.canal_continuity.sides  # type: ignore[union-attr]
    ms_detour_xf = measure_safety(plan_xf, SafetyLinkConfig(canal=linked_detour_xf), error_budget_mm=0.0)
    assert ms_detour_xf.metrics["clearance_canal_min_effective_mm"] is None
    assert "canal_gap" in ms_detour_xf.reasons["clearance_canal_min_effective_mm"]

    # 5. Off-axis path completely unsupported by intact mask fails closed (canal_terminal), bad path type -> SafetyLinkError
    off_path = CanalPath(np.array([[2.0, 3.0, 15.0], [18.0, 3.0, 15.0]], dtype=np.float64), radii_mm=2.0)
    linked_off = CanalSafetyConfig.from_mask(off_path, lm_intact, arch, **kw)
    ms_off = _clearance(linked_off)
    assert ms_off.metrics["clearance_canal_min_effective_mm"] is None
    assert "canal_terminal" in ms_off.reasons["clearance_canal_min_effective_mm"]
    with pytest.raises(SafetyLinkError):
        CanalSafetyConfig.from_mask("not-a-path", lm_intact, arch, **kw)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens"),
    [
        # AUDIT-V2169R2 P1-2: exact repro probes that previously disagreed across canonical vs serializers
        ("FullName: DEMO-Q7", ("FullName", "DEMO-Q7")),
        ("FullName-DEMO-Q7", ("FullName", "DEMO-Q7")),
        ("Passport-TEST42", ("Passport", "TEST42")),
        ("BN-TEST42", ("TEST42",)),
        ("demo@example.org", ("demo@example.org", "example.org")),
        ("demo@123.vn", ("demo@123.vn", "123.vn")),
        ("demo@exam\ufe0fple.org", ("demo@exam", "ple.org")),
        # Prior small-cap, non-ASCII digit, ratio, variation-selector, PS3.15 & F06 probes unified on canonical + serializers
        ("P\u1d00tientName-Q7", ("\u1d00", "tientName", "Q7")),
        ("xam_\u0668\u0665\u0660", ("\u0668", "xam_")),
        ("C\u2236secret", ("\u2236", "secret")),
        ("IMP\ufe0f-46", ("\ufe0f",)),
        ("IMP-\u1d18-Q9", ("\u1d18", "Q9")),
        ("IMP-\u0664\u0666", ("\u0664",)),
        ("D\u2777_site", ("\u2777", "_site")),
        ("IMP\u223646", ("\u2236",)),
        ("ScheduledProcedureStepID-Q7", ("ScheduledProcedureStepID", "Q7")),
        ("PerformedProcedureStepID-Q7", ("PerformedProcedureStepID", "Q7")),
        ("xam_850", ("xam_850", "850")),
        ("trung_binh_xam_850", ("trung_binh_xam_850", "850")),
        ("gia_tri_anh_xam_850", ("gia_tri_anh_xam_850", "850")),
        ("grayscale_850", ("grayscale_850", "850")),
    ],
)
def test_audit_r4_p1_2_unified_identifier_guard_blocks_all_8_entry_points_zero_echo(
    bad_id: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    """AUDIT-V2169R2 P1-2: canonical guard and all 7 bridge/Ti-base/graft/sinus serializers block identically (0 echo)."""
    from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

    bv, bf = _box_mesh((0.0, 0.0, -2.0), (10.0, 4.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    b_clean = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
        bridge_id="IMP-46",
    )
    c_clean = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
        crown_id="IMP-46",
    )
    g_clean = estimate_particulate_graft_volume_and_mass(
        cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id="IMP-46",
    )

    with pytest.raises(PhiF06GuardError) as e_can:
        validate_clean_identifier(bad_id, field_name="id")
    with pytest.raises(BridgeError) as eb:
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=bad_id,
        )
    with pytest.raises(CrownTiBaseError) as ec:
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
            crown_id=bad_id,
        )
    b_mut = replace(b_clean)
    object.__setattr__(b_mut, "bridge_id", bad_id)
    with pytest.raises((ValueError, BridgeError)) as esb:
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)

    c_mut = replace(c_clean)
    object.__setattr__(c_mut, "crown_id", bad_id)
    with pytest.raises((ValueError, CrownTiBaseError)) as esc:
        bridge_and_tibase_biomechanics_summary(tibase_qc=c_mut)

    with pytest.raises(GraftRegionError) as eg:
        estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=bad_id,
        )
    with pytest.raises(SinusAugmentationQCError) as ess:
        sinus_augmentation_qc_summary(g_clean, site_id=bad_id)

    g_mut = replace(g_clean)
    object.__setattr__(g_mut, "defect_id", bad_id)
    with pytest.raises(SinusAugmentationQCError) as esg:
        sinus_augmentation_qc_summary(g_mut, site_id="IMP-46")

    for exc_info in (e_can, eb, ec, esb, esc, eg, ess, esg):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        assert bad_id not in msg and bad_id not in rep
        for tok in secret_tokens:
            assert tok not in msg and tok not in rep


def test_audit_r4_p1_2_positive_controls_preserved_across_canonical_and_serializers() -> None:
    """AUDIT-V2169R2 P1-2 positive controls: all 134 Vietnamese letters, clean colons, độ_nghiêng_30, exam_123 pass."""
    from ivn.phi_f06_guard import validate_clean_identifier

    bv, bf = _box_mesh((0.0, 0.0, -2.0), (10.0, 4.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    vi_lower = (
        "àáảãạăằắẳẵặâầấẩẫậ"
        "èéẻẽẹêềếểễệ"
        "ìíỉĩị"
        "òóỏõọôồốổỗộơờớởỡợ"
        "ùúủũụưừứửữự"
        "ỳýỷỹỵ"
        "đ"
    )
    vi_134 = vi_lower + vi_lower.upper()
    assert len(vi_134) == 134
    labels = [f"vị_trí_{vi_134[i : i + 20]}" for i in range(0, len(vi_134), 20)] + [
        "Hàm dưới: răng 46",
        "Vị trí: răng 36",
        "độ_nghiêng_30",
        "huấn_luyện_mô_hình",
        "exam_123",
    ]
    for raw_label in labels:
        for form in ("NFC", "NFD"):
            val = unicodedata.normalize(form, raw_label)
            assert validate_clean_identifier(val, field_name="label") == val
            rb = evaluate_bridge_connector_and_pontic_qc(
                bv, bf, span_start_lps=(0, 2, 0), span_end_lps=(10, 2, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
                bridge_id=val,
            )
            rc = verify_tibase_axial_seating_and_chimney_clearance(
                cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
                chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
                crown_id=val,
            )
            sm = bridge_and_tibase_biomechanics_summary(bridge_qc=rb, tibase_qc=rc)
            assert sm["overall_status"] == "PASS" and sm["phi_free"] is True
            assert sm["bridge"]["bridge_id"] == val and sm["tibase"]["crown_id"] == val

    for ascii_id in ("IMP-46", "SITE-16", "EXAM-123"):
        g = estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=ascii_id,
        )
        out = sinus_augmentation_qc_summary(g, site_id=ascii_id)
        assert out["overall_status"] == "PASS" and out["phi_free"] is True and out["site_id"] == ascii_id


def test_audit_r4_p2_1_dicom_free_text_and_sr_textvalue_caught_after_pydicom_roundtrip_zero_echo(
    tmp_path: Path,
) -> None:
    """AUDIT-V2169R2 P2-1: PatientName: DEMO-Q7 in SR TextValue, CT StudyDescription, or SeriesDescription is caught (0 echo)."""
    cid = "IVN-Q7"
    token = "PatientName: DEMO-Q7"

    def _roundtrip(ds: Dataset) -> tuple[Dataset, list[dict[str, str]]]:
        if pydicom.__version__.startswith("2."):
            ds.is_implicit_VR = False
            ds.is_little_endian = True
        raw = _serialize_dicom(ds)
        obj = pydicom.dcmread(io.BytesIO(raw), defer_size=cs._DICOM_DEFER_SIZE)
        findings: list[dict[str, str]] = []
        for part in (obj.file_meta, obj):
            cs._scan_dataset(part, "file_0001", cid, findings)
        return obj, findings

    # 1. Exact AUDIT-V2169R2 P2-1 five-case matrix (BytesIO round-trip + on-disk scan_dicom_identifiers)
    expected_tags_by_key = {
        "clean": [],
        "PersonName": ["PersonName"],
        "EncapsulatedDocument": ["EncapsulatedDocument"],
        "TextValue": ["TextValue"],
        "StudyDescription": ["StudyDescription"],
    }
    for key, exp_tags in expected_tags_by_key.items():
        ds = _make_base_dicom_dataset()
        ds.PatientIdentityRemoved = "YES"
        ds.DeidentificationMethod = "TEST"
        if key == "StudyDescription":
            ds.StudyDescription = token
        elif key == "EncapsulatedDocument":
            ds.EncapsulatedDocument = token.encode("utf-8") + bytes(70_000)
        elif key in ("TextValue", "PersonName"):
            ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.11"
            item = Dataset()
            item.ValueType = "TEXT" if key == "TextValue" else "PNAME"
            setattr(item, key, token)
            ds.ContentSequence = [item]

        obj, findings = _roundtrip(ds)
        assert cs._has_deid_evidence(obj) is True
        assert token not in repr(findings) and "DEMO-Q7" not in repr(findings)
        if key == "TextValue":
            assert obj.ContentSequence[0].TextValue == token
        if key == "StudyDescription":
            assert obj.StudyDescription == token
        assert [f["tag"] for f in findings] == exp_tags

        # Also verify full on-disk round-trip via scan_dicom_identifiers(..., require_deid_evidence=True)
        sub = tmp_path / f"p21_{key}"
        sub.mkdir()
        (sub / "slice_0001.dcm").write_bytes(_serialize_dicom(ds))
        disk_findings = scan_dicom_identifiers(sub, cid, require_deid_evidence=True)
        assert [f["tag"] for f in disk_findings] == exp_tags
        assert token not in repr(disk_findings) and "DEMO-Q7" not in repr(disk_findings)

    # 2. Nested 2-level SR ContentSequence[].ContentSequence[].TextValue
    ds_nested = _make_base_dicom_dataset()
    ds_nested.PatientIdentityRemoved = "YES"
    ds_nested.DeidentificationMethod = "PS3.15 Basic Profile"
    ds_nested.SOPClassUID = ds_nested.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.11"
    inner = Dataset()
    inner.ValueType = "TEXT"
    inner.TextValue = "FullName: DEMO-Q7"
    outer = Dataset()
    outer.ValueType = "CONTAINER"
    outer.ContentSequence = [inner]
    ds_nested.ContentSequence = [outer]
    _, f_nested = _roundtrip(ds_nested)
    assert [f["tag"] for f in f_nested] == ["TextValue"]
    assert "DEMO-Q7" not in repr(f_nested) and "FullName" not in repr(f_nested)

    # 3. Free-text explicit PHI in SeriesDescription & DeidentificationMethod flagged (0 echo),
    # while clean phantom disclaimer & technical SeriesDescription pass cleanly.
    for bad_desc in (
        "PatientName: DEMO-Q7",
        "SYNTHETIC PHANTOM - NOT PATIENT DATA; Passport-TEST42",
        "CBCT demo@exam\ufe0fple.org",
        "CBCT Nguyen Van A",
    ):
        ds_sd = _make_base_dicom_dataset()
        ds_sd.SpecificCharacterSet = "ISO_IR 192"
        ds_sd.PatientIdentityRemoved = "YES"
        ds_sd.DeidentificationMethod = "TEST"
        ds_sd.SeriesDescription = bad_desc
        _, f_sd = _roundtrip(ds_sd)
        assert [f["tag"] for f in f_sd] == ["SeriesDescription"]
        assert "DEMO-Q7" not in repr(f_sd) and "TEST42" not in repr(f_sd) and "Nguyen" not in repr(f_sd)

    ds_bad_deid = _make_base_dicom_dataset()
    ds_bad_deid.PatientIdentityRemoved = "YES"
    ds_bad_deid.DeidentificationMethod = token
    _, f_deid = _roundtrip(ds_bad_deid)
    assert [f["tag"] for f in f_deid] == ["DeidentificationMethod"]
    assert token not in repr(f_deid) and "DEMO-Q7" not in repr(f_deid)

    for clean_desc in ("SYNTHETIC PHANTOM - NOT PATIENT DATA", "CBCT Mandible 0.3mm"):
        ds_ok = _make_base_dicom_dataset()
        ds_ok.PatientIdentityRemoved = "YES"
        ds_ok.DeidentificationMethod = "PS3.15 Basic Profile"
        ds_ok.SeriesDescription = clean_desc
        _, f_ok = _roundtrip(ds_ok)
        assert f_ok == []

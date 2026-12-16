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
from pathlib import Path
import sys
from typing import Any, Tuple

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
import pytest
from scipy import ndimage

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
    CaseError,
    assert_purpose,
    create_case,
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

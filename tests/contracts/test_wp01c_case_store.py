"""Contract WP-01c. Không sửa file này khi implement (trừ gỡ xfail khi xong)."""
import json

import pydicom
import pytest

from ivn.case_store import (CaseError, assert_purpose, create_case, register_source, scan_dicom_identifiers,
                            verify_integrity)
from ivn.geom import phantom as P

pytestmark = pytest.mark.xfail(strict=True, reason="WP-01c chưa implement")
CID = "IVN-SYNTH-001"


def test_case_layout_and_id_rules(tmp_path):
    d = create_case(tmp_path, CID)
    for sub in ("raw", "derived", "plan", "exports"):
        assert (d / sub).is_dir()
    assert (d / "audit.log").exists()
    with pytest.raises(CaseError):
        create_case(tmp_path, CID)                 # không ghi đè ca đã có
    with pytest.raises(CaseError):
        create_case(tmp_path, "Nguyen Van A")      # ID phải dạng IVN-[A-Z0-9-]+, không chứa tên


def test_register_hash_and_tamper_detection(tmp_path):
    d = create_case(tmp_path, CID)
    src = tmp_path / "upper.stl"; src.write_bytes(b"solid x\nendsolid x\n")
    rec = register_source(d, "ios_upper", src)
    assert len(rec["sha256"]) == 64 and rec["kind"] == "ios_upper"
    manifest = json.loads((d / "raw" / "manifest.json").read_text(encoding="utf-8"))
    assert any(r["sha256"] == rec["sha256"] for r in manifest["sources"])
    verify_integrity(d)
    (d / rec["stored_path"]).write_bytes(b"tampered")
    with pytest.raises(CaseError):
        verify_integrity(d)


def test_pano_requires_declared_source_and_unknown_kind_refused(tmp_path):
    d = create_case(tmp_path, CID)
    img = tmp_path / "pano.png"; img.write_bytes(b"\x89PNG fake")
    with pytest.raises(CaseError):
        register_source(d, "pano", img)                       # thiếu pano_source
    with pytest.raises(CaseError):
        register_source(d, "pano", img, pano_source="maybe")
    register_source(d, "pano", img, pano_source="cbct_reconstruction")
    with pytest.raises(CaseError):
        register_source(d, "selfie", img)


def test_dicom_identifier_scan(tmp_path):
    P.write_phantom(tmp_path / "dcm")
    files = sorted((tmp_path / "dcm").iterdir())
    for f in files:                                   # làm sạch -> không còn phát hiện
        ds = pydicom.dcmread(f)
        ds.PatientName, ds.PatientID = CID, CID
        ds.save_as(f)
    assert scan_dicom_identifiers(tmp_path / "dcm", CID) == []
    ds = pydicom.dcmread(files[0])
    ds.InstitutionName = "Nha khoa ABC"
    ds.PatientName = "NGUYEN^VAN A"
    ds.PatientBirthDate = "19900101"
    ds.save_as(files[0])
    tags = {x["tag"] for x in scan_dicom_identifiers(tmp_path / "dcm", CID)}
    assert {"InstitutionName", "PatientName", "PatientBirthDate"} <= tags


def test_purpose_gate(tmp_path):
    d = create_case(tmp_path, CID)
    with pytest.raises(CaseError):
        assert_purpose(d, "internal_dev")             # chưa có consent_and_rights.json -> chặn
    (d / "consent_and_rights.json").write_text(json.dumps({"purposes_allowed": ["internal_dev"]}), encoding="utf-8")
    assert_purpose(d, "internal_dev")
    with pytest.raises(CaseError):
        assert_purpose(d, "investor_demo")

"""Unit tests độc lập cho WP-01c (ivn/case_store.py). 100% SYNTHETIC — không dữ liệu bệnh nhân."""
import json

import pydicom
import pytest

from ivn.case_store import (
    CaseError,
    assert_purpose,
    create_case,
    register_source,
    scan_dicom_identifiers,
    verify_integrity,
)
from ivn.geom import phantom as P

CID = "IVN-SYNTH-002"


def test_case_id_validation_and_jsonl_audit_log(tmp_path):
    for bad_id in ("", "ivn-synth-001", "IVN-", "IVN--01", "../IVN-001", "IVN-001/evil", "Nguyen Van A"):
        with pytest.raises(CaseError):
            create_case(tmp_path, bad_id)

    d = create_case(tmp_path, CID)
    lines = [json.loads(line) for line in (d / "audit.log").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["event"] == "create_case" and lines[0]["case_id"] == CID


def test_register_directory_cbct_and_detect_file_add_delete_tamper(tmp_path):
    d = create_case(tmp_path, CID)
    dcm_dir = tmp_path / "patient_dir_secret_name" / "cbct"
    P.write_phantom(dcm_dir)

    rec = register_source(d, "cbct_dicom", dcm_dir)
    assert rec["is_dir"] is True
    assert len(rec["sha256"]) == 64
    assert rec["file_count"] > 10
    verify_integrity(d)

    # Không lộ tên thư mục bên ngoài vào manifest hoặc audit.log
    assert "patient_dir_secret_name" not in (d / "raw" / "manifest.json").read_text(encoding="utf-8")
    assert "patient_dir_secret_name" not in (d / "audit.log").read_text(encoding="utf-8")

    # Không cho ghi đè nguồn đã đăng ký
    with pytest.raises(CaseError):
        register_source(d, "cbct_dicom", dcm_dir)

    # Thêm file lạ vào raw/cbct_dicom -> verify_integrity phải chặn
    extra = d / "raw" / "cbct_dicom" / "injected.dcm"
    extra.write_bytes(b"fake")
    with pytest.raises(CaseError):
        verify_integrity(d)
    extra.unlink()
    verify_integrity(d)

    # Xóa 1 file lát -> verify_integrity phải chặn
    first_slice = sorted((d / "raw" / "cbct_dicom").iterdir())[0]
    first_slice.unlink()
    with pytest.raises(CaseError):
        verify_integrity(d)


def test_register_non_pano_rejects_pano_source_and_path_traversal_blocked(tmp_path):
    d = create_case(tmp_path, CID)
    src = tmp_path / "bite.stl"
    src.write_bytes(b"solid b\nendsolid b\n")

    with pytest.raises(CaseError):
        register_source(d, "bite", src, pano_source="radiograph")

    rec = register_source(d, "bite", src)
    assert rec["pano_source"] is None
    verify_integrity(d)

    # Giả mạo manifest trỏ ra ngoài thư mục ca -> phải chặn
    manifest_path = d / "raw" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sources"][0]["stored_path"] = "../outside.stl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CaseError, match="ngoài"):
        verify_integrity(d)


def test_dicom_scan_detects_private_burned_in_and_never_leaks_phi_values(tmp_path):
    P.write_phantom(tmp_path / "dcm")
    files = sorted((tmp_path / "dcm").iterdir())
    for f in files:
        ds = pydicom.dcmread(f)
        ds.PatientName, ds.PatientID = CID, CID
        ds.save_as(f)
    assert scan_dicom_identifiers(tmp_path / "dcm", CID) == []

    ds = pydicom.dcmread(files[0])
    ds.PatientName = "TRAN^SYNTHETIC"
    ds.InstitutionName = "Phong Kham Synthetic"
    ds.BurnedInAnnotation = "YES"
    ds.add_new((0x0019, 0x0010), "LO", "VENDOR_PRIVATE_CREATOR")
    ds.save_as(files[0])

    findings = scan_dicom_identifiers(tmp_path / "dcm", CID)
    tags = {item["tag"] for item in findings}
    assert {"PatientName", "InstitutionName", "BurnedInAnnotation"} <= tags
    assert any(t.startswith("Private(") for t in tags)

    # Không bao giờ để lọt chuỗi định danh thô vào kết quả quét
    serialized = json.dumps(findings, ensure_ascii=False)
    assert "TRAN^SYNTHETIC" not in serialized
    assert "Phong Kham Synthetic" not in serialized
    assert "VENDOR_PRIVATE_CREATOR" not in serialized


def test_dicom_scan_fail_closed_on_empty_or_corrupt_file(tmp_path):
    empty = tmp_path / "empty_dcm"
    empty.mkdir()
    with pytest.raises(CaseError):
        scan_dicom_identifiers(empty, CID)

    bad = tmp_path / "bad_dcm"
    bad.mkdir()
    (bad / "not_a_dicom.bin").write_bytes(b"definitely not dicom")
    with pytest.raises(CaseError):
        scan_dicom_identifiers(bad, CID)


def test_purpose_gate_rejects_string_purposes_corrupt_json_and_revoked(tmp_path):
    d = create_case(tmp_path, CID)
    consent = d / "consent_and_rights.json"

    # purposes_allowed là chuỗi (lỗi substring: "dev" in "internal_dev") -> phải chặn
    consent.write_text(json.dumps({"purposes_allowed": "internal_dev"}), encoding="utf-8")
    with pytest.raises(CaseError):
        assert_purpose(d, "dev")
    with pytest.raises(CaseError):
        assert_purpose(d, "internal_dev")

    # Đã thu hồi (revoked=True) -> phải chặn dù purpose có trong danh sách
    consent.write_text(json.dumps({"purposes_allowed": ["internal_dev"], "revoked": True}), encoding="utf-8")
    with pytest.raises(CaseError):
        assert_purpose(d, "internal_dev")

    # JSON hỏng -> phải chặn
    consent.write_text("{broken json", encoding="utf-8")
    with pytest.raises(CaseError):
        assert_purpose(d, "internal_dev")

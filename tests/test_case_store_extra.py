"""Unit tests độc lập cho WP-01c + A1-02 (ivn/case_store.py). 100% SYNTHETIC — không dữ liệu bệnh nhân."""
import hashlib
import json
import shutil

import pydicom
import pytest

from ivn.case_store import (
    CaseError,
    assert_purpose,
    compute_original_name_hash,
    create_case,
    register_source,
    scan_dicom_identifiers,
    verify_integrity,
)
from ivn.geom import dicom_io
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


def test_register_file_renames_to_canonical_and_hashes_original_name(tmp_path):
    d = create_case(tmp_path, CID)
    src = tmp_path / "Nguyen_Van_A_upper.STL"
    src.write_bytes(b"solid upper\nendsolid upper\n")

    rec = register_source(d, "ios_upper", src)
    assert rec["stored_path"] == "raw/ios_upper/ios_upper.stl"
    assert (d / "raw" / "ios_upper" / "ios_upper.stl").is_file()
    expected_name_hash = compute_original_name_hash(d, "Nguyen_Van_A_upper.STL")
    assert rec["original_name_sha256"] == expected_name_hash
    assert rec["original_name_sha256"] != hashlib.sha256("Nguyen_Van_A_upper.STL".encode("utf-8")).hexdigest()
    assert len(rec["original_name_sha256"]) == 64

    manifest_text = (d / "raw" / "manifest.json").read_text(encoding="utf-8")
    audit_text = (d / "audit.log").read_text(encoding="utf-8")
    assert "Nguyen_Van_A" not in manifest_text
    assert "Nguyen_Van_A_upper" not in manifest_text
    assert "Nguyen_Van_A" not in audit_text
    assert "Nguyen_Van_A_upper" not in audit_text
    assert expected_name_hash in manifest_text
    assert expected_name_hash in audit_text
    verify_integrity(d)


def test_register_multiple_files_same_kind_increments_suffix_without_overwrite(tmp_path):
    d = create_case(tmp_path, CID)
    src1 = tmp_path / "Nguyen_Van_A_upper.stl"
    src2 = tmp_path / "Tran_Thi_B_upper.stl"
    src3 = tmp_path / "Le_Van_C_upper.stl"
    src1.write_bytes(b"solid 1\nendsolid 1\n")
    src2.write_bytes(b"solid 2\nendsolid 2\n")
    src3.write_bytes(b"solid 3\nendsolid 3\n")

    rec1 = register_source(d, "ios_upper", src1)
    rec2 = register_source(d, "ios_upper", src2)
    rec3 = register_source(d, "ios_upper", src3)

    assert rec1["stored_path"] == "raw/ios_upper/ios_upper.stl"
    assert rec2["stored_path"] == "raw/ios_upper/ios_upper_2.stl"
    assert rec3["stored_path"] == "raw/ios_upper/ios_upper_3.stl"
    assert (d / rec1["stored_path"]).read_bytes() == b"solid 1\nendsolid 1\n"
    assert (d / rec2["stored_path"]).read_bytes() == b"solid 2\nendsolid 2\n"
    assert (d / rec3["stored_path"]).read_bytes() == b"solid 3\nendsolid 3\n"
    assert rec2["original_name_sha256"] == compute_original_name_hash(d, "Tran_Thi_B_upper.stl")

    manifest_text = (d / "raw" / "manifest.json").read_text(encoding="utf-8")
    audit_text = (d / "audit.log").read_text(encoding="utf-8")
    for secret in ("Nguyen_Van_A", "Tran_Thi_B", "Le_Van_C"):
        assert secret not in manifest_text
        assert secret not in audit_text
    verify_integrity(d)


def test_register_file_compound_and_no_extension(tmp_path):
    d = create_case(tmp_path, CID)
    nii = tmp_path / "Nguyen_Van_A.nii.gz"
    nii.write_bytes(b"fake nii gz")
    no_ext = tmp_path / "Tran_Thi_B_bite"
    no_ext.write_bytes(b"raw bite bytes")

    rec_nii = register_source(d, "pano", nii, pano_source="radiograph")
    rec_bite = register_source(d, "bite", no_ext)
    assert rec_nii["stored_path"] == "raw/pano/pano.nii.gz"
    assert rec_bite["stored_path"] == "raw/bite/bite"
    verify_integrity(d)


def test_register_dicom_dir_canonicalizes_and_warns_on_suspicious_names(tmp_path):
    d = create_case(tmp_path, CID)
    src_dcm = tmp_path / "Benh_Nhan_001_cbct"
    P.write_phantom(src_dcm)

    # Đổi tên một số file thành tên nghi chứa PHI (và tiếng Việt có dấu / khoảng trắng)
    orig_files = sorted(src_dcm.iterdir())
    assert len(orig_files) >= 3
    renamed_0 = src_dcm / "Nguyen_Van_A_001.dcm"
    renamed_1 = src_dcm / "Nguyễn Văn B 002.dcm"
    nested_dir = src_dcm / "Pham_Thi_C"
    nested_dir.mkdir()
    renamed_2 = nested_dir / "IM_0003.dcm"
    shutil.move(orig_files[0], renamed_0)
    shutil.move(orig_files[1], renamed_1)
    shutil.move(orig_files[2], renamed_2)

    rec = register_source(d, "cbct_dicom", src_dcm)
    assert rec["is_dir"] is True
    assert rec["filename_warnings"] >= 3
    assert rec["original_name_sha256"] == compute_original_name_hash(d, "Benh_Nhan_001_cbct")

    stored_files = sorted(p.name for p in (d / rec["stored_path"]).iterdir())
    assert stored_files[0] == "slice_0001.dcm"
    assert len(stored_files) == rec["file_count"]
    assert all(f.startswith("slice_") and f.endswith(".dcm") for f in stored_files)
    assert all(len(item["original_name_sha256"]) == 64 for item in rec["files"])
    assert any(item["filename_warning"] is True for item in rec["files"])

    manifest_text = (d / "raw" / "manifest.json").read_text(encoding="utf-8")
    audit_text = (d / "audit.log").read_text(encoding="utf-8")
    for secret in ("Nguyen_Van_A", "Nguyễn Văn B", "Pham_Thi_C", "Benh_Nhan_001"):
        assert secret not in manifest_text
        assert secret not in audit_text

    audit_last = json.loads(audit_text.splitlines()[-1])
    assert audit_last["filename_warnings"] == rec["filename_warnings"]

    verify_integrity(d)
    # load_series vẫn đọc được volume từ raw/cbct_dicom đã chuẩn hóa tên
    vol = dicom_io.load_series(d / rec["stored_path"])
    assert vol.data.shape[0] == rec["file_count"]


def test_register_dicom_dir_canonical_names_have_zero_warnings_and_scan_safe(tmp_path):
    d = create_case(tmp_path, CID)
    src_dcm = tmp_path / "clean_cbct"
    P.write_phantom(src_dcm)
    files = sorted(src_dcm.iterdir())
    for idx, f in enumerate(files, start=1):
        ds = pydicom.dcmread(f)
        ds.PatientName, ds.PatientID = CID, CID
        ds.save_as(f)
        f.rename(src_dcm / f"IM_{idx:04d}.dcm")

    rec = register_source(d, "cbct_dicom", src_dcm)
    assert rec["filename_warnings"] == 0
    assert all(item["filename_warning"] is False for item in rec["files"])
    assert scan_dicom_identifiers(d / rec["stored_path"], CID) == []

    # scan_dicom_identifiers trên thư mục thô có tên nghi PHI không được làm lộ tên file
    dirty_dir = tmp_path / "dirty_cbct"
    dirty_dir.mkdir()
    shutil.copy2(d / rec["stored_path"] / "slice_0001.dcm", dirty_dir / "Nguyen_Van_A_001.dcm")
    findings = scan_dicom_identifiers(dirty_dir, CID)
    assert any(f["tag"] == "Filename" for f in findings)
    assert "Nguyen_Van_A" not in json.dumps(findings, ensure_ascii=False)


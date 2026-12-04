"""F01 — Hồ sơ ca: cấu trúc thư mục, nguồn gốc file (hash), quét định danh DICOM, cổng mục đích sử dụng.
WP-01c (giao implementation agent). Hợp đồng: tests/contracts/test_wp01c_case_store.py.

Nguyên tắc:
- Mọi thao tác đường dẫn dùng ``pathlib.Path`` (tương thích Windows và macOS).
- File gốc copy vào ``raw/`` là bất biến; ``raw/manifest.json`` lưu SHA-256; không ghi đường dẫn
  thư mục bên ngoài của máy phòng khám vào manifest/log (tránh lộ tên bệnh nhân trong đường dẫn).
- ``audit.log`` ghi dạng JSONL append-only.
- ``scan_dicom_identifiers`` không bao giờ in giá trị định danh thô (PHI) ra kết quả hay log.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pydicom

SOURCE_KINDS = ("cbct_dicom", "pano", "ios_upper", "ios_lower", "bite")
PANO_SOURCES = ("radiograph", "cbct_reconstruction")

_CASE_ID_RE = re.compile(r"^IVN-[A-Z0-9]+(?:-[A-Z0-9]+)*$")
_CASE_SUBDIRS = ("raw", "derived", "plan", "exports")
_HASH_CHUNK_BYTES = 1 << 20

# Thẻ DICOM chỉ được phép rỗng hoặc khớp chính xác case_id ẩn danh.
_CASE_ID_MATCH_TAGS = frozenset({"PatientName", "PatientID"})

# Thẻ định danh bệnh nhân / cơ sở / bác sĩ / thiết bị / mốc thời gian theo DICOM PS3.15 Basic Profile.
_FORBIDDEN_IDENTIFIER_TAGS = frozenset({
    "OtherPatientIDs",
    "OtherPatientIDsSequence",
    "OtherPatientNames",
    "IssuerOfPatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientBirthName",
    "PatientMotherBirthName",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "PatientComments",
    "EthnicGroup",
    "Occupation",
    "PatientReligiousPreference",
    "MilitaryRank",
    "BranchOfService",
    "MedicalRecordLocator",
    "CurrentPatientLocation",
    "PatientInstitutionResidence",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PhysiciansOfRecord",
    "PerformingPhysicianName",
    "NameOfPhysiciansReadingStudy",
    "OperatorsName",
    "RequestingPhysician",
    "ReviewerName",
    "StationName",
    "DeviceSerialNumber",
    "AccessionNumber",
    "StudyID",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "ContentTime",
})


class CaseError(Exception):
    pass


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_case_id(case_id: object) -> str:
    if not isinstance(case_id, str) or not _CASE_ID_RE.fullmatch(case_id):
        raise CaseError(
            f"case_id không hợp lệ (phải khớp dạng IVN-[A-Z0-9-]+, không chứa tên bệnh nhân): {case_id!r}"
        )
    return case_id


def _append_audit(case_dir: Path, event: str, payload: dict) -> None:
    record = {"t": _utc_now_iso(), "event": event, **payload}
    audit_path = case_dir / "audit.log"
    with audit_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_inside(base_dir: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise CaseError(f"stored_path không hợp lệ: {rel_path!r}")
    rel = Path(rel_path)
    if rel.is_absolute():
        raise CaseError(f"stored_path không được là đường dẫn tuyệt đối: {rel_path!r}")
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise CaseError(f"stored_path vượt ra ngoài thư mục ca: {rel_path!r}") from exc
    return target


def _load_manifest(case_dir: Path) -> dict:
    manifest_path = case_dir / "raw" / "manifest.json"
    if not manifest_path.is_file():
        raise CaseError("Thiếu raw/manifest.json trong thư mục ca")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CaseError(f"Không đọc được raw/manifest.json: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
        raise CaseError("Cấu trúc raw/manifest.json không hợp lệ (thiếu danh sách 'sources')")
    return data


def create_case(root: Path, case_id: str) -> Path:
    """Tạo cấu trúc thư mục hồ sơ ca ẩn danh mới. Fail closed nếu ca đã tồn tại hoặc ID không hợp lệ."""
    cid = _validate_case_id(case_id)
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    case_dir = root_path / cid
    if case_dir.exists():
        raise CaseError(f"Hồ sơ ca đã tồn tại, từ chối ghi đè: {cid}")

    try:
        case_dir.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise CaseError(f"Hồ sơ ca đã tồn tại, từ chối ghi đè: {cid}") from exc

    for sub in _CASE_SUBDIRS:
        (case_dir / sub).mkdir()

    _atomic_write_json(
        case_dir / "raw" / "manifest.json",
        {"case_id": cid, "created_at": _utc_now_iso(), "sources": []},
    )
    _append_audit(case_dir, "create_case", {"case_id": cid})
    return case_dir


def _copy_directory_source(src_dir: Path, dest_dir: Path) -> tuple[list[dict], str, int]:
    if dest_dir.exists():
        raise CaseError(f"Thư mục nguồn đã tồn tại trong raw/, từ chối ghi đè: {dest_dir.name}")
    src_files: list[Path] = []
    for p in sorted(src_dir.rglob("*")):
        if p.is_symlink():
            raise CaseError(f"Từ chối symlink trong thư mục nguồn: {p.name}")
        if p.is_file():
            src_files.append(p)
    if not src_files:
        raise CaseError("Thư mục nguồn rỗng — không có file nào để đăng ký")

    dest_dir.mkdir(parents=True, exist_ok=False)
    file_records: list[dict] = []
    total_size = 0
    for src_file in src_files:
        rel = src_file.relative_to(src_dir)
        dst_file = dest_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        file_hash = _sha256_file(dst_file)
        size = dst_file.stat().st_size
        total_size += size
        file_records.append({
            "rel_path": rel.as_posix(),
            "sha256": file_hash,
            "size_bytes": size,
        })

    file_records.sort(key=lambda r: r["rel_path"])
    agg = hashlib.sha256()
    for item in file_records:
        agg.update(f"{item['rel_path']}:{item['sha256']}\n".encode("utf-8"))
    return file_records, agg.hexdigest(), total_size


def register_source(case_dir: Path, kind: str, src: Path, *, pano_source: str | None = None) -> dict:
    """Copy nguồn bất biến vào raw/<kind>/, tính SHA-256, ghi raw/manifest.json và audit.log."""
    cdir = Path(case_dir)
    if not cdir.is_dir() or not (cdir / "raw").is_dir():
        raise CaseError(f"Thư mục ca không hợp lệ: {cdir}")
    if kind not in SOURCE_KINDS:
        raise CaseError(f"Loại nguồn không hợp lệ '{kind}'; chỉ chấp nhận {SOURCE_KINDS}")

    if kind == "pano":
        if pano_source not in PANO_SOURCES:
            raise CaseError(f"Nguồn pano bắt buộc khai báo pano_source thuộc {PANO_SOURCES}, nhận {pano_source!r}")
    elif pano_source is not None:
        raise CaseError(f"pano_source chỉ dùng cho kind='pano', không áp dụng cho '{kind}'")

    src_path = Path(src)
    if not src_path.exists():
        raise CaseError(f"File/thư mục nguồn không tồn tại: {src_path.name}")
    if src_path.is_symlink():
        raise CaseError(f"Từ chối đăng ký symlink làm nguồn gốc: {src_path.name}")

    manifest = _load_manifest(cdir)
    kind_dir = cdir / "raw" / kind
    registered_at = _utc_now_iso()

    if src_path.is_dir():
        file_records, agg_sha256, total_size = _copy_directory_source(src_path, kind_dir)
        stored_rel = kind_dir.relative_to(cdir).as_posix()
        record: dict = {
            "kind": kind,
            "stored_path": stored_rel,
            "is_dir": True,
            "sha256": agg_sha256,
            "size_bytes": total_size,
            "file_count": len(file_records),
            "files": file_records,
            "pano_source": pano_source,
            "registered_at": registered_at,
        }
    elif src_path.is_file():
        kind_dir.mkdir(parents=True, exist_ok=True)
        dest_file = kind_dir / src_path.name
        if dest_file.exists():
            raise CaseError(f"File nguồn đã tồn tại trong raw/{kind}/, từ chối ghi đè: {src_path.name}")
        shutil.copy2(src_path, dest_file)
        file_sha256 = _sha256_file(dest_file)
        stored_rel = dest_file.relative_to(cdir).as_posix()
        record = {
            "kind": kind,
            "stored_path": stored_rel,
            "is_dir": False,
            "sha256": file_sha256,
            "size_bytes": dest_file.stat().st_size,
            "pano_source": pano_source,
            "registered_at": registered_at,
        }
    else:
        raise CaseError(f"Nguồn không phải file thường hay thư mục: {src_path.name}")

    manifest["sources"].append(record)
    _atomic_write_json(cdir / "raw" / "manifest.json", manifest)
    _append_audit(
        cdir,
        "register_source",
        {
            "kind": kind,
            "stored_path": record["stored_path"],
            "sha256": record["sha256"],
            "is_dir": record["is_dir"],
            "pano_source": pano_source,
        },
    )
    return dict(record)


def verify_integrity(case_dir: Path) -> None:
    """Kiểm tra toàn vẹn SHA-256 cho mọi nguồn đã đăng ký trong raw/manifest.json. Fail closed nếu sai lệch."""
    cdir = Path(case_dir)
    manifest = _load_manifest(cdir)
    for rec in manifest["sources"]:
        if not isinstance(rec, dict):
            raise CaseError("Bản ghi nguồn trong manifest không phải dict")
        stored_path = rec.get("stored_path")
        expected_sha = rec.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise CaseError(f"SHA-256 trong manifest không hợp lệ cho {stored_path!r}")
        target = _resolve_inside(cdir, stored_path)

        if rec.get("is_dir"):
            if not target.is_dir():
                raise CaseError(f"Thiếu thư mục nguồn đã đăng ký: {stored_path}")
            recorded_files = rec.get("files")
            if not isinstance(recorded_files, list) or not recorded_files:
                raise CaseError(f"Manifest thiếu danh sách 'files' cho thư mục nguồn: {stored_path}")
            expected_map: dict[str, str] = {}
            for item in recorded_files:
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("rel_path"), str)
                    or not isinstance(item.get("sha256"), str)
                    or len(item["sha256"]) != 64
                ):
                    raise CaseError(f"Bản ghi file không hợp lệ trong manifest cho {stored_path}")
                expected_map[item["rel_path"]] = item["sha256"]
            actual_files = {}
            for p in sorted(target.rglob("*")):
                if p.is_symlink():
                    raise CaseError(f"Phát hiện symlink trái phép trong {stored_path}: {p.name}")
                if p.is_file():
                    actual_files[p.relative_to(target).as_posix()] = p
            if set(actual_files.keys()) != set(expected_map.keys()):
                raise CaseError(f"Danh sách file trong {stored_path} đã bị thay đổi (thiếu hoặc thêm file)")

            agg = hashlib.sha256()
            for rel_path in sorted(expected_map.keys()):
                actual_hash = _sha256_file(actual_files[rel_path])
                if not hmac.compare_digest(actual_hash, expected_map[rel_path]):
                    raise CaseError(f"Sai lệch SHA-256 (nghi bị sửa) tại {stored_path}/{rel_path}")
                agg.update(f"{rel_path}:{actual_hash}\n".encode("utf-8"))
            if not hmac.compare_digest(agg.hexdigest(), expected_sha):
                raise CaseError(f"Sai lệch SHA-256 tổng hợp của thư mục nguồn: {stored_path}")
        else:
            if not target.is_file():
                raise CaseError(f"Thiếu file nguồn đã đăng ký: {stored_path}")
            actual_sha = _sha256_file(target)
            if not hmac.compare_digest(actual_sha, expected_sha):
                raise CaseError(f"Sai lệch SHA-256 (nghi bị sửa) tại {stored_path}")


def _is_non_empty_dicom_value(elem: pydicom.DataElement) -> bool:
    val = elem.value
    if val is None:
        return False
    if elem.VR == "SQ":
        return len(val) > 0
    if isinstance(val, bytes):
        return len(val.strip(b"\x00 ")) > 0
    return bool(str(val).strip())


def _scan_dataset(ds: pydicom.Dataset, rel_file: str, case_id: str, findings: list[dict]) -> None:
    for elem in ds:
        if elem.tag.is_private:
            findings.append({
                "file": rel_file,
                "tag": f"Private({elem.tag})",
                "reason": "Chứa private tag có nguy cơ mang dữ liệu định danh",
            })
            continue

        kw = elem.keyword
        if kw in _CASE_ID_MATCH_TAGS:
            val_str = str(elem.value).strip() if elem.value is not None else ""
            if val_str and val_str != case_id:
                findings.append({
                    "file": rel_file,
                    "tag": kw,
                    "reason": f"{kw} không khớp case_id ẩn danh",
                })
        elif kw in _FORBIDDEN_IDENTIFIER_TAGS:
            if _is_non_empty_dicom_value(elem):
                findings.append({
                    "file": rel_file,
                    "tag": kw,
                    "reason": "Chứa thẻ định danh cần gỡ bỏ trước khi sử dụng",
                })
        elif kw == "BurnedInAnnotation":
            val_str = str(elem.value).strip().upper() if elem.value is not None else ""
            if val_str == "YES":
                findings.append({
                    "file": rel_file,
                    "tag": "BurnedInAnnotation",
                    "reason": "Ảnh có đánh dấu định danh gắn trực tiếp (BurnedInAnnotation=YES)",
                })

        if elem.VR == "SQ":
            for item_ds in elem.value:
                _scan_dataset(item_ds, rel_file, case_id, findings)


def scan_dicom_identifiers(folder: Path, case_id: str) -> list[dict]:
    """Quét toàn bộ file DICOM trong thư mục tìm thẻ định danh còn sót. Không ghi giá trị PHI thô."""
    if not isinstance(case_id, str) or not case_id.strip():
        raise CaseError("case_id phải là chuỗi không rỗng")
    dir_path = Path(folder)
    if not dir_path.is_dir():
        raise CaseError(f"Thư mục DICOM không tồn tại: {dir_path}")

    files = sorted(p for p in dir_path.rglob("*") if p.is_file())
    if not files:
        raise CaseError(f"Thư mục DICOM rỗng: {dir_path}")

    findings: list[dict] = []
    for path in files:
        rel_name = path.relative_to(dir_path).as_posix()
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception as exc:  # noqa: BLE001
            raise CaseError(f"Không đọc được file DICOM {rel_name}: {exc}") from exc
        _scan_dataset(ds, rel_name, case_id.strip(), findings)
    return findings


def assert_purpose(case_dir: Path, purpose: str) -> None:
    """Cổng kiểm soát mục đích sử dụng dữ liệu theo consent_and_rights.json. Fail closed nếu thiếu/không khớp."""
    if not isinstance(purpose, str) or not purpose.strip():
        raise CaseError("purpose phải là chuỗi không rỗng")
    cdir = Path(case_dir)
    if not cdir.is_dir():
        raise CaseError(f"Thư mục ca không tồn tại: {cdir}")

    consent_path = cdir / "consent_and_rights.json"
    if not consent_path.is_file():
        raise CaseError("Thiếu consent_and_rights.json — chặn sử dụng dữ liệu")
    try:
        data = json.loads(consent_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CaseError(f"Không đọc được consent_and_rights.json: {exc}") from exc

    if not isinstance(data, dict):
        raise CaseError("consent_and_rights.json phải là JSON object")
    if data.get("revoked") is True:
        raise CaseError("Quyền sử dụng dữ liệu trong consent_and_rights.json đã bị thu hồi")

    allowed = data.get("purposes_allowed")
    if not isinstance(allowed, list) or not all(isinstance(p, str) and p.strip() for p in allowed):
        raise CaseError("consent_and_rights.json thiếu danh sách hợp lệ 'purposes_allowed'")
    if purpose not in allowed:
        raise CaseError(f"Mục đích '{purpose}' không nằm trong purposes_allowed của ca")

"""F01 — Hồ sơ ca: cấu trúc thư mục, nguồn gốc file (hash), quét định danh DICOM, cổng mục đích sử dụng.
WP-01c (giao implementation agent). Hợp đồng: tests/contracts/test_wp01c_case_store.py.

Nguyên tắc:
- Mọi thao tác đường dẫn dùng ``pathlib.Path`` (tương thích Windows và macOS).
- File gốc copy vào ``raw/`` là bất biến; ``raw/manifest.json`` lưu SHA-256; không ghi đường dẫn
  thư mục bên ngoài của máy phòng khám vào manifest/log (tránh lộ tên bệnh nhân trong đường dẫn).
- ``audit.log`` ghi dạng JSONL append-only.
- ``.case_salt`` lưu salt bí mật 32 byte cục bộ theo ca (chỉ trên máy trạm, không ghi vào
  ``raw/manifest.json`` hay ``audit.log``) để tính HMAC-SHA256 cho ``original_name_sha256``.
- ``scan_dicom_identifiers`` không bao giờ in giá trị định danh thô (PHI) ra kết quả hay log.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pydicom

from ivn.catalog import CatalogError, CatalogReview, review_catalog

SOURCE_KINDS = ("cbct_dicom", "pano", "ios_upper", "ios_lower", "bite")
PANO_SOURCES = ("radiograph", "cbct_reconstruction")
CASE_SALT_FILENAME = ".case_salt"
DEFAULT_KB_FILENAME = "ekb.jsonl"

_CASE_ID_RE = re.compile(r"\AIVN-[A-Z0-9]+(?:-[A-Z0-9]+)*\Z")
_MAX_CASE_REF_LEN = 64
_CASE_SUBDIRS = ("raw", "derived", "plan", "exports")
_CASE_SALT_BYTES = 32
_CASE_SALT_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_CASE_SALT_MAX_FILE_BYTES = 256
_KB_FILENAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_HASH_CHUNK_BYTES = 1 << 20
_COMPOUND_EXTS = (".nii.gz", ".tar.gz")
_SAFE_EXT_RE = re.compile(r"^\.[a-z0-9]{1,16}$")

# Quy ước tên file/thư mục DICOM hợp lệ (không chứa họ tên/định danh bệnh nhân).
_DICOM_ALLOWED_EXTS = frozenset({"", ".dcm", ".dicom", ".ima"})
_DICOM_NUMERIC_UID_RE = re.compile(r"^\d+(?:[_.-]\d+)*$")
_DICOM_HEX_RE = re.compile(r"^(?:[0-9a-fA-F]{16,}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$")
_DICOM_PREFIX_INDEX_RE = re.compile(
    r"^(?:im|img|image|ct|cbct|mr|dcm|dicom|slice|sl|frame|f|i|s)(?:[_-]?\d+)+$",
    re.IGNORECASE,
)
_DICOM_COMPOUND_INDEX_RE = re.compile(
    r"^(?:ser|series|study|st|s)[_-]?\d+[_-]+(?:im|img|image|slice|sl|frame|i)[_-]?\d+$",
    re.IGNORECASE,
)
_DICOM_DIR_CANONICAL_RE = re.compile(
    r"^(?:dicom|dcm|cbct|ct|mr|series|ser|slices|slice|images|imgs|img|raw|data)(?:[_-]?\d+)*$",
    re.IGNORECASE,
)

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


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hmac_sha256_text(salt_bytes: bytes, text: str) -> str:
    return hmac.new(salt_bytes, text.encode("utf-8"), hashlib.sha256).hexdigest()


def _create_case_salt(case_dir: Path) -> None:
    """Tạo salt bí mật 32 byte cục bộ cho ca tại ``<case_dir>/.case_salt`` (0o600 trên POSIX)."""
    salt_hex = secrets.token_hex(_CASE_SALT_BYTES)
    salt_path = case_dir / CASE_SALT_FILENAME
    if os.name == "posix":
        fd = os.open(str(salt_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        except Exception:
            os.close(fd)
            raise
        with fh:
            fh.write(salt_hex + "\n")
        os.chmod(salt_path, 0o600)
    else:
        with salt_path.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(salt_hex + "\n")


def _load_case_salt(case_dir: Path) -> bytes:
    """Đọc salt bí mật cục bộ của ca từ ``<case_dir>/.case_salt``. Fail closed nếu thiếu/hỏng."""
    cdir = Path(case_dir)
    if not cdir.is_dir():
        raise CaseError("Thư mục ca không tồn tại")
    salt_path = cdir / CASE_SALT_FILENAME
    if salt_path.is_symlink():
        raise CaseError("Từ chối symlink cho file salt bí mật của ca (.case_salt)")
    if not salt_path.is_file():
        raise CaseError("Thiếu file salt bí mật của ca (.case_salt)")
    try:
        size = salt_path.stat().st_size
    except OSError as exc:
        raise CaseError(f"Không kiểm tra được file salt bí mật của ca: {exc}") from exc
    if size == 0 or size > _CASE_SALT_MAX_FILE_BYTES:
        raise CaseError("File salt bí mật của ca (.case_salt) rỗng hoặc kích thước bất thường")
    try:
        raw = salt_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise CaseError(f"Không đọc được file salt bí mật của ca (.case_salt): {exc}") from exc
    if not _CASE_SALT_HEX_RE.fullmatch(raw):
        raise CaseError("File salt bí mật của ca (.case_salt) bị hỏng (phải gồm đúng 64 ký tự hex)")
    return bytes.fromhex(raw)


def compute_original_name_hash(case_dir: Path, name: str) -> str:
    """Tính HMAC-SHA256 cho tên file/thư mục gốc bằng salt bí mật cục bộ của ca (.case_salt)."""
    if not isinstance(case_dir, (str, os.PathLike)):
        raise CaseError(f"case_dir phải là đường dẫn hợp lệ, không nhận {type(case_dir).__name__}")
    if isinstance(case_dir, str) and not case_dir.strip():
        raise CaseError("case_dir không được là chuỗi rỗng")
    if not isinstance(name, str) or not name:
        raise CaseError("name phải là chuỗi không rỗng")
    salt_bytes = _load_case_salt(Path(case_dir))
    return _hmac_sha256_text(salt_bytes, name)


def case_knowledge_base_path(case_dir: Path, *, filename: str = DEFAULT_KB_FILENAME) -> Path:
    """Trả đường dẫn kho tri thức ``<case_dir>/plan/<filename>`` sau khi kiểm tra hợp lệ.

    Fail closed (CaseError) nếu ``case_dir`` không mang mã ca ``IVN-...`` hợp lệ (<=64 ký tự),
    thiếu thư mục ``plan/``, là symlink, hoặc ``filename`` vượt ra ngoài ``plan/``.
    """
    if not isinstance(case_dir, (str, os.PathLike)):
        raise CaseError(f"case_dir phải là đường dẫn hợp lệ, không nhận {type(case_dir).__name__}")
    if isinstance(case_dir, str) and not case_dir.strip():
        raise CaseError("case_dir không được là chuỗi rỗng")
    if not isinstance(filename, str) or not _KB_FILENAME_RE.fullmatch(filename):
        raise CaseError(
            "Tên file kho tri thức không hợp lệ (chỉ nhận tên file đơn [A-Za-z0-9._-] trong plan/)"
        )

    cdir = Path(case_dir)
    if cdir.is_symlink():
        raise CaseError("Từ chối symlink làm thư mục ca")
    if not cdir.is_dir():
        raise CaseError("Thư mục ca không tồn tại")

    cdir_resolved = cdir.resolve()
    cid = cdir_resolved.name
    if not _CASE_ID_RE.fullmatch(cid) or len(cid) > _MAX_CASE_REF_LEN:
        raise CaseError(
            "Tên thư mục ca không hợp lệ (phải khớp dạng IVN-[A-Z0-9-]+ và <=64 ký tự, không chứa tên bệnh nhân)"
        )
    if cdir.name not in ("", ".", ".."):
        if not _CASE_ID_RE.fullmatch(cdir.name) or len(cdir.name) > _MAX_CASE_REF_LEN:
            raise CaseError(
                "Tên thư mục ca không hợp lệ (phải khớp dạng IVN-[A-Z0-9-]+ và <=64 ký tự, không chứa tên bệnh nhân)"
            )
        base_dir = cdir
    else:
        base_dir = cdir_resolved

    plan_dir = base_dir / "plan"
    if plan_dir.is_symlink():
        raise CaseError("Từ chối symlink cho thư mục plan/")
    if not plan_dir.is_dir():
        raise CaseError("Thư mục ca thiếu thư mục con bắt buộc 'plan/'")

    plan_resolved = plan_dir.resolve()
    target = plan_dir / filename
    if target.is_symlink():
        raise CaseError("Từ chối symlink cho file kho tri thức")
    if target.exists() and target.is_dir():
        raise CaseError("Đường dẫn kho tri thức không được là thư mục")
    target_resolved = (plan_resolved / filename).resolve()
    try:
        rel = target_resolved.relative_to(plan_resolved)
    except ValueError as exc:
        raise CaseError("Đường dẫn kho tri thức vượt ra ngoài plan/") from exc
    if len(rel.parts) != 1 or target_resolved.parent != plan_resolved:
        raise CaseError("Đường dẫn kho tri thức phải nằm trực tiếp trong plan/")

    return target


def _safe_ext(path: Path) -> str:
    """Trả phần mở rộng chữ thường an toàn (rỗng nếu không có hoặc chứa ký tự lạ)."""
    name_lower = path.name.lower()
    for compound in _COMPOUND_EXTS:
        if name_lower.endswith(compound):
            return compound
    ext = path.suffix.lower()
    if _SAFE_EXT_RE.fullmatch(ext):
        return ext
    return ""


def _is_canonical_dicom_dirname(name: str) -> bool:
    if not name or not name.isascii() or any(ch.isspace() for ch in name):
        return False
    return bool(
        _DICOM_NUMERIC_UID_RE.fullmatch(name)
        or _DICOM_HEX_RE.fullmatch(name)
        or _DICOM_DIR_CANONICAL_RE.fullmatch(name)
    )


def _is_canonical_dicom_filename(name: str) -> bool:
    if not name or not name.isascii() or any(ch.isspace() for ch in name):
        return False
    if name.upper() == "DICOMDIR":
        return True
    if _DICOM_NUMERIC_UID_RE.fullmatch(name):
        return True
    p = Path(name)
    ext = p.suffix.lower()
    if ext not in _DICOM_ALLOWED_EXTS:
        return False
    stem = p.stem if ext else name
    if not stem:
        return False
    return bool(
        _DICOM_NUMERIC_UID_RE.fullmatch(stem)
        or _DICOM_HEX_RE.fullmatch(stem)
        or _DICOM_PREFIX_INDEX_RE.fullmatch(stem)
        or _DICOM_COMPOUND_INDEX_RE.fullmatch(stem)
    )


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

    _create_case_salt(case_dir)
    _atomic_write_json(
        case_dir / "raw" / "manifest.json",
        {"case_id": cid, "created_at": _utc_now_iso(), "sources": []},
    )
    _append_audit(case_dir, "create_case", {"case_id": cid})
    return case_dir


def _copy_directory_source(src_dir: Path, dest_dir: Path, salt_bytes: bytes) -> tuple[list[dict], str, int, int]:
    if dest_dir.exists():
        raise CaseError(f"Thư mục nguồn đã tồn tại trong raw/, từ chối ghi đè: {dest_dir.name}")
    src_files: list[Path] = []
    suspicious_dirs: set[str] = set()
    for p in sorted(src_dir.rglob("*")):
        if p.is_symlink():
            raise CaseError("Từ chối symlink trong thư mục nguồn")
        if p.is_dir():
            rel_dir = p.relative_to(src_dir)
            if any(not _is_canonical_dicom_dirname(part) for part in rel_dir.parts):
                suspicious_dirs.add(rel_dir.as_posix())
        elif p.is_file():
            src_files.append(p)
    if not src_files:
        raise CaseError("Thư mục nguồn rỗng — không có file nào để đăng ký")

    dest_dir.mkdir(parents=True, exist_ok=False)
    file_records: list[dict] = []
    total_size = 0
    suspicious_files = 0
    for idx, src_file in enumerate(src_files, start=1):
        rel = src_file.relative_to(src_dir)
        ext = _safe_ext(src_file)
        dst_name = f"slice_{idx:04d}{ext}"
        dst_file = dest_dir / dst_name
        shutil.copy2(src_file, dst_file)
        file_hash = _sha256_file(dst_file)
        size = dst_file.stat().st_size
        total_size += size

        bad_file = not _is_canonical_dicom_filename(src_file.name)
        if bad_file:
            suspicious_files += 1
        bad_dir = any(not _is_canonical_dicom_dirname(part) for part in rel.parts[:-1])
        file_records.append({
            "rel_path": dst_name,
            "sha256": file_hash,
            "size_bytes": size,
            "original_name_sha256": _hmac_sha256_text(salt_bytes, src_file.name),
            "filename_warning": bad_file or bad_dir,
        })

    file_records.sort(key=lambda r: r["rel_path"])
    agg = hashlib.sha256()
    for item in file_records:
        agg.update(f"{item['rel_path']}:{item['sha256']}\n".encode("utf-8"))
    filename_warnings = len(suspicious_dirs) + suspicious_files
    return file_records, agg.hexdigest(), total_size, filename_warnings


def register_source(case_dir: Path, kind: str, src: Path, *, pano_source: str | None = None) -> dict:
    """Copy nguồn bất biến vào raw/<kind>/ theo tên chuẩn hóa, tính SHA-256, ghi raw/manifest.json và audit.log."""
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
        raise CaseError("File/thư mục nguồn không tồn tại")
    if src_path.is_symlink():
        raise CaseError("Từ chối đăng ký symlink làm nguồn gốc")

    manifest = _load_manifest(cdir)
    salt_bytes = _load_case_salt(cdir)
    kind_dir = cdir / "raw" / kind
    registered_at = _utc_now_iso()
    orig_name_sha256 = _hmac_sha256_text(salt_bytes, src_path.name)

    if src_path.is_dir():
        file_records, agg_sha256, total_size, filename_warnings = _copy_directory_source(
            src_path, kind_dir, salt_bytes
        )
        stored_rel = kind_dir.relative_to(cdir).as_posix()
        record: dict = {
            "kind": kind,
            "stored_path": stored_rel,
            "is_dir": True,
            "sha256": agg_sha256,
            "size_bytes": total_size,
            "file_count": len(file_records),
            "files": file_records,
            "original_name_sha256": orig_name_sha256,
            "filename_warnings": filename_warnings,
            "pano_source": pano_source,
            "registered_at": registered_at,
        }
    elif src_path.is_file():
        if kind_dir.exists() and not kind_dir.is_dir():
            raise CaseError(f"Đích raw/{kind} không phải thư mục hợp lệ")
        kind_dir.mkdir(parents=True, exist_ok=True)
        ext = _safe_ext(src_path)
        dest_file = kind_dir / f"{kind}{ext}"
        if dest_file.exists():
            n = 2
            while True:
                candidate = kind_dir / f"{kind}_{n}{ext}"
                if not candidate.exists():
                    dest_file = candidate
                    break
                n += 1
        shutil.copy2(src_path, dest_file)
        file_sha256 = _sha256_file(dest_file)
        stored_rel = dest_file.relative_to(cdir).as_posix()
        record = {
            "kind": kind,
            "stored_path": stored_rel,
            "is_dir": False,
            "sha256": file_sha256,
            "size_bytes": dest_file.stat().st_size,
            "original_name_sha256": orig_name_sha256,
            "pano_source": pano_source,
            "registered_at": registered_at,
        }
    else:
        raise CaseError("Nguồn không phải file thường hay thư mục")

    manifest["sources"].append(record)
    _atomic_write_json(cdir / "raw" / "manifest.json", manifest)
    audit_payload: dict = {
        "kind": kind,
        "stored_path": record["stored_path"],
        "sha256": record["sha256"],
        "original_name_sha256": orig_name_sha256,
        "is_dir": record["is_dir"],
        "pano_source": pano_source,
    }
    if record["is_dir"]:
        audit_payload["filename_warnings"] = record["filename_warnings"]
    _append_audit(cdir, "register_source", audit_payload)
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
        rel = path.relative_to(dir_path)
        rel_name = rel.as_posix()
        bad_name = (not _is_canonical_dicom_filename(path.name)) or any(
            not _is_canonical_dicom_dirname(part) for part in rel.parts[:-1]
        )
        file_label = f"sha256:{_sha256_text(rel_name)}" if bad_name else rel_name
        if bad_name:
            findings.append({
                "file": file_label,
                "tag": "Filename",
                "reason": "Tên file/thư mục có dấu hiệu chứa thông tin định danh (không chuẩn DICOM)",
            })
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception as exc:  # noqa: BLE001
            raise CaseError(f"Không đọc được file DICOM {file_label}: {exc}") from exc
        _scan_dataset(ds, file_label, case_id.strip(), findings)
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


def load_case_plan(case_dir: Path, catalog: dict) -> tuple[dict, CatalogReview]:
    """Read plan/plan.json unchanged and report every catalog discrepancy."""
    path = Path(case_dir) / "plan" / "plan.json"
    if path.parent.is_symlink() or path.is_symlink():
        raise CaseError("Từ chối symlink trong đường dẫn plan")
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
        return plan, review_catalog(plan, catalog)
    except (OSError, ValueError, CatalogError) as exc:
        raise CaseError(f"Không thể đối chiếu plan: {exc}") from exc

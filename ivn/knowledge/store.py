"""Expert Knowledge Base — tài sản dữ liệu dài hạn của ImplantVN.

Mỗi ca lưu 3 loại sự kiện, append-only, có chuỗi hash để phát hiện sửa tay:
1. `proposal`: các phương án engine đưa ra (ứng viên, lý do loại, tập Pareto, config đã dùng).
2. `review`: chuyên gia chọn/hiệu chỉnh. Mỗi thay đổi phải có mã lý do (REASON_CODES) + ghi chú.
3. `followup`: kết quả theo dõi sau điều trị.

Lưu dữ liệu KHÔNG có nghĩa là AI đã học. Huấn luyện/hiệu chỉnh thuật toán là quy trình riêng,
có tập kiểm chứng riêng (xem docs/ARCHITECTURE.md).

Không dữ liệu định danh: `case_ref` là mã giả danh; các khóa như tên/ngày sinh/điện thoại bị từ chối.
"""
from __future__ import annotations

import copy
import errno
import hashlib
import json
import math
import os
import re
import stat
import sys
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ivn.decision.engine import DecisionResult
from ivn.decision.model import (
    _BOOL_TYPES,
    Candidate,
    DecisionConfig,
    DecisionError,
    ImplantPlan,
    _finite_number,
    _validate_reviewer,
)
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

from .corrections import REASON_CODES, changed_fields, plan_deltas

SCHEMA_VERSION = 1
VERDICTS = ("accepted", "edited", "rejected_all")
DEFAULT_CASE_KB_FILENAME = "ekb.jsonl"
_CASE_REF = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")
_CASE_DIR_ID_RE = re.compile(r"\AIVN-[A-Z0-9]+(?:-[A-Z0-9]+)*\Z")
_CASE_KB_FILENAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_DATE_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_CAMEL_ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_REQUIRED_EVENT_FIELDS = ("schema", "seq", "type", "record_id", "t", "data", "prev", "hash")
_VALID_EVENT_TYPES = ("proposal", "review", "followup")

# Tập khóa định danh sau chuẩn hóa (bỏ dấu tiếng Việt, đ->d, hạ chữ, bỏ _ - khoảng trắng)
_PII_KEYS_COMPACT = frozenset({
    "name",
    "fullname",
    "firstname",
    "lastname",
    "givenname",
    "familyname",
    "surname",
    "middlename",
    "ten",
    "hoten",
    "hovaten",
    "tenbenhnhan",
    "tenbn",
    "benhnhan",
    "patient",
    "patientname",
    "patientid",
    "patientbirthdate",
    "patientdob",
    "patientsex",
    "patientage",
    "patientaddress",
    "patientphone",
    "patientemail",
    "patienttelephonenumbers",
    "patientmotherbirthname",
    "otherpatientids",
    "otherpatientnames",
    "issuerofpatientid",
    "accessionnumber",
    "referringphysicianname",
    "dob",
    "birthdate",
    "dateofbirth",
    "birthday",
    "ngaysinh",
    "namsinh",
    "phone",
    "phonenumber",
    "mobile",
    "mobilenumber",
    "telephone",
    "telephonenumber",
    "tel",
    "sdt",
    "dienthoai",
    "sodienthoai",
    "address",
    "homeaddress",
    "streetaddress",
    "diachi",
    "email",
    "emailaddress",
    "cccd",
    "cmnd",
    "socccd",
    "socmnd",
    "nationalid",
    "ssn",
    "passport",
    "hochieu",
    "insuranceid",
    "healthinsurance",
    "bhyt",
    "sobhyt",
    "mabhyt",
    "mrn",
    "medicalrecordnumber",
    "sohoso",
    "mahoso",
    "mabenhnhan",
    "mabn",
    "zalo",
})
_PII_STANDALONE_TOKENS = frozenset({
    "cccd",
    "cmnd",
    "bhyt",
    "mrn",
    "sdt",
    "ssn",
    "dob",
    "email",
    "phone",
    "telephone",
    "passport",
    "zalo",
})


class KnowledgeError(ValueError):
    pass


_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_MAX_EKB_INT_ABS = 10**100
_MAX_EKB_SCAN_DEPTH = 48
_LEGACY_RECORD_ID_RE = re.compile(r"\Alegacy0{6,}\d{1,4}\Z")
_HEX16_RECORD_ID_RE = re.compile(r"\A[0-9a-f]{16}\Z")
_VN_PHONE_INLINE_RE = re.compile(r"(?:84|0)[1-9]\d{8,9}")
_CLINICIAN_TITLE_PREFIX_RE = re.compile(
    r"\A(?:BS(?:CKI{1,2})?\.?|TS\.?|PGS\.?|GS\.?|ThS\.?|Dr\.?)\s+\S",
    re.IGNORECASE,
)
_SUPP_F06_HU_GV_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*[hg][\W_]*[uv]\.?(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])[hg][\s_./\u00b7\u2022*:|~+-]+[uv]\.?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_SUPP_F06_D_CLASS_RE = re.compile(
    r"(?<![A-Za-z0-9])d[\s_./\u00b7\u2022*:|~+-]*[1-5](?![A-Za-z0-9])",
    re.IGNORECASE,
)
_SUPP_F06_VN_GREY_RE = re.compile(
    r"(?<![a-z0-9])(?:do|gia[\s_.-]*tri|muc|chi[\s_.-]*so)[\s_.-]*xam(?![a-z])"
)
_SUPP_DICOM_TAG_RE = re.compile(
    r"\(\s*00(?:08|10|12|16|20|32|38|40)\s*[,;.:/_-]\s*[0-9a-f]{4}\s*\)"
    r"|(?<![0-9a-f])00(?:08|10|12|16|20|32|38|40)\s*,\s*[0-9a-f]{4}(?![0-9a-f])"
    r"|(?<![0-9a-f])0010[\s_.:-]*[0-9a-f]{4}(?![0-9a-f])"
    r"|(?<![0-9a-f])(?:0008[\s_.:-]*(?:0018|002[0-3]|003[0-3]|0050|008[01]|009[0246]|1030|104[08]|1050|1060|1070|1080|1155)"
    r"|0020[\s_.:-]*(?:000[de]|0010)|0032[\s_.:-]*1032|0038[\s_.:-]*0010)(?![0-9a-f])",
    re.IGNORECASE,
)
_SUPP_SPACED_PHI_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"d[\W_]+o[\W_]+b"
    r"|m[\W_]+r[\W_]+n"
    r"|c[\W_]+c[\W_]+c[\W_]+d"
    r"|c[\W_]+m[\W_]+n[\W_]+d"
    r"|s[\W_]+d[\W_]+t"
    r"|s[\W_]+s[\W_]+n"
    r"|b[\W_]+h[\W_]+y[\W_]+t"
    r")(?![a-z0-9])"
)
_VN_SURNAMES_TC = (
    r"(?:Nguyen|Tran|Le|Pham|Hoang|Huynh|Phan|Vu|Vo|Dang|Bui|Do|Ho|Ngo|Duong|Ly|Truong|Dinh|Luu|Trinh|Mai)"
)
_VN_MIDDLES_TC = (
    r"(?:Van|Thi|Minh|Hoang|Duc|Ngoc|Thanh|Quoc|Phu|Huu|Gia|Bao|Khanh|Anh|Tuan|Hai|Xuan|Thu|Thuy|Hong|Quang|Dinh|Bich|Phuong|Lan)"
)
_VN_SURNAMES_SAFE_LOWER = r"(?:pham|hoang|huynh|bui|ngo)"
_VN_SURNAMES_NO_DO_LOWER = (
    r"(?:nguyen|tran|le|pham|hoang|huynh|phan|vu|vo|dang|bui|ho|ngo|duong|ly|truong|dinh|luu|trinh|mai)"
)
_VN_MIDDLES_SAFE_LOWER = r"(?:van|thi|minh|hoang|duc|ngoc|quoc|tuan|khanh|xuan|thuy|bich|quang)"
_VN_MIDDLES_NO_THI_LOWER = r"(?:van|minh|hoang|duc|ngoc|quoc|tuan|khanh|xuan|thuy|bich|quang)"
_VN_MIDDLES_NGUYEN_LOWER = (
    r"(?:van|thi|minh|hoang|duc|ngoc|thanh|quoc|phu|huu|bao|khanh|anh|tuan|hai|xuan|thu|thuy|hong|quang|dinh|bich|phuong|lan)"
)
_SUPP_VN_NAME_TC_RE = re.compile(
    r"(?<![A-Za-z0-9])" + _VN_SURNAMES_TC + r"[\s_.-]+" + _VN_MIDDLES_TC + r"[\s_.-]+[A-Z][A-Za-z]{0,24}(?![A-Za-z0-9])"
)
_SUPP_VN_NAME_UPPER_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    + _VN_SURNAMES_TC.upper()
    + r"[\s_.-]+"
    + _VN_MIDDLES_TC.upper()
    + r"[\s_.-]+[A-Z]{1,24}(?![A-Za-z0-9])"
)
_SUPP_VN_NAME_JOINED_RE = re.compile(
    r"(?<![a-z0-9])"
    + _VN_SURNAMES_TC.lower()
    + r"[_.-]+"
    + _VN_MIDDLES_TC.lower()
    + r"[_.-]+[a-z]{1,24}(?![a-z0-9])"
)
_SUPP_VN_NAME_LOWER_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    + _VN_SURNAMES_SAFE_LOWER + r"\s+" + _VN_MIDDLES_TC.lower() + r"\s+[a-z]{1,24}"
    + r"|nguyen\s+" + _VN_MIDDLES_NGUYEN_LOWER + r"\s+[a-z]{1,24}"
    + r"|" + _VN_SURNAMES_NO_DO_LOWER + r"\s+" + _VN_MIDDLES_SAFE_LOWER + r"\s+[a-z]{1,24}"
    + r"|do\s+" + _VN_MIDDLES_NO_THI_LOWER + r"\s+[a-z]{1,24}"
    + r"|(?:mr|mrs|ms|miss)\.?\s+" + _VN_SURNAMES_TC.lower()
    + r")(?![a-z0-9])"
)


def _is_symlink_or_junction(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _is_os_root_symlink(p: Path) -> bool:
    if len(p.parts) != 2 or p.parts[0] != "/":
        return False
    if sys.platform == "darwin":
        return p.parts[1] in ("var", "tmp", "etc")
    if sys.platform.startswith("linux"):
        return p.parts[1] in ("bin", "sbin", "lib", "lib64")
    return False


def _has_symlink_in_chain(path: Path) -> bool:
    p = Path(os.path.abspath(os.fspath(path)))
    for cur in [p, *p.parents]:
        if _is_os_root_symlink(cur):
            continue
        if _is_symlink_or_junction(cur):
            return True
    return False


def _ensure_safe_kb_path(kb_path: Path, *, create_parent: bool) -> None:
    if _is_symlink_or_junction(kb_path) or _has_symlink_in_chain(kb_path):
        raise KnowledgeError("từ chối đường dẫn kho tri thức qua symlink")
    if kb_path.exists() and kb_path.is_dir():
        raise KnowledgeError("đường dẫn kho tri thức không được là thư mục")
    if create_parent:
        kb_path.parent.mkdir(parents=True, exist_ok=True)
        if _is_symlink_or_junction(kb_path) or _has_symlink_in_chain(kb_path):
            raise KnowledgeError("từ chối đường dẫn kho tri thức qua symlink")
    if kb_path.exists() and not kb_path.is_file():
        raise KnowledgeError("đường dẫn kho tri thức phải là file thường")


def _read_regular_file_no_follow(
    path: Path,
    *,
    missing_ok: bool,
    symlink_err: str,
    read_err: str,
) -> bytes | None:
    if _is_symlink_or_junction(path) or _has_symlink_in_chain(path):
        raise KnowledgeError(symlink_err)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise KnowledgeError(read_err) from None
    except OSError as exc:
        if getattr(exc, "errno", None) == getattr(errno, "ELOOP", -1):
            raise KnowledgeError(symlink_err) from None
        raise KnowledgeError(read_err) from None
    try:
        st_fd = os.fstat(fd)
        if not stat.S_ISREG(st_fd.st_mode):
            raise KnowledgeError(read_err)
        st_link = os.lstat(path)
        if stat.S_ISLNK(st_link.st_mode) or (
            st_link.st_ino
            and st_fd.st_ino
            and (st_link.st_ino != st_fd.st_ino or st_link.st_dev != st_fd.st_dev)
        ):
            raise KnowledgeError(symlink_err)
    except KnowledgeError:
        os.close(fd)
        raise
    except OSError:
        os.close(fd)
        raise KnowledgeError(read_err) from None
    try:
        with os.fdopen(fd, "rb") as fh:
            return fh.read()
    except OSError:
        raise KnowledgeError(read_err) from None


def _fold_ascii_for_guard(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text)
    nfd = unicodedata.normalize("NFD", nfkc)
    out = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    return out.replace("\u0111", "d").replace("\u0110", "D")


def _has_forbidden_non_ascii_letter(text: str) -> bool:
    for ch in text:
        if unicodedata.category(ch) == "Lm":
            return True
    folded = _fold_ascii_for_guard(text)
    for ch in folded:
        if ord(ch) > 127 and unicodedata.category(ch).startswith("L"):
            return True
    return False


def _has_supplemental_phi_or_f06(text: str, *, allow_clinician_title: bool = False) -> bool:
    if _has_forbidden_non_ascii_letter(text):
        return True
    folded = _fold_ascii_for_guard(text)
    camel_folded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", _CAMEL_ACRONYM_RE.sub(r"\1 \2", folded))
    fl = folded.lower()
    if (
        _SUPP_F06_HU_GV_RE.search(folded)
        or _SUPP_F06_HU_GV_RE.search(camel_folded)
        or _SUPP_F06_D_CLASS_RE.search(folded)
        or _SUPP_F06_VN_GREY_RE.search(fl)
        or _SUPP_DICOM_TAG_RE.search(fl)
        or _SUPP_SPACED_PHI_RE.search(fl)
    ):
        return True
    if allow_clinician_title and _CLINICIAN_TITLE_PREFIX_RE.match(folded.strip()):
        return False
    return bool(
        _SUPP_VN_NAME_TC_RE.search(folded)
        or _SUPP_VN_NAME_TC_RE.search(camel_folded)
        or _SUPP_VN_NAME_UPPER_RE.search(folded)
        or _SUPP_VN_NAME_JOINED_RE.search(fl)
        or _SUPP_VN_NAME_LOWER_RE.search(fl)
    )


def _raise_phi_f06_error(lineno: int | None = None) -> None:
    if lineno is not None:
        raise KnowledgeError(
            f"kho tri thức chứa dữ liệu định danh hoặc PHI/F06 bị cấm ở dòng {lineno}"
        )
    raise KnowledgeError(
        "dữ liệu định danh hoặc mật độ xương định lượng (PHI/F06) bị cấm trong kho tri thức"
    )


def _check_clean_ekb_text(
    val: str,
    *,
    is_key: bool,
    allow_iso_utc: bool = False,
    allow_clinician_title: bool = False,
    ascii_only: bool = False,
    max_len: int = 4096,
    lineno: int | None = None,
) -> None:
    if type(val) is not str:
        _raise_phi_f06_error(lineno)
    if is_key:
        if not val or not val.strip() or val != val.strip():
            _raise_phi_f06_error(lineno)
        compact, tokens = _normalize_pii_key(val)
        if compact in _PII_KEYS_COMPACT or any(tok in _PII_STANDALONE_TOKENS for tok in tokens):
            _raise_phi_f06_error(lineno)
        target = val
    else:
        for ch in val:
            code = ord(ch)
            if (code < 32 and ch not in ("\n", "\t")) or code == 127:
                _raise_phi_f06_error(lineno)
            if unicodedata.category(ch) in ("Cf", "Cs", "Co", "Cn"):
                _raise_phi_f06_error(lineno)
        if val == "":
            return
        target = re.sub(r"[\t\n]+", " ", val).strip()
        if not target:
            _raise_phi_f06_error(lineno)
    try:
        validate_clean_identifier(
            target,
            field_name="ekb_key" if is_key else "ekb_val",
            ascii_only=ascii_only,
            max_len=max_len,
            allow_iso_utc=(not is_key) and allow_iso_utc,
        )
    except PhiF06GuardError:
        _raise_phi_f06_error(lineno)
    if _has_supplemental_phi_or_f06(target, allow_clinician_title=(not is_key) and allow_clinician_title):
        _raise_phi_f06_error(lineno)


def _normalize_pii_key(key: str) -> tuple[str, tuple[str, ...]]:
    s = key.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", s)
    ascii_ish = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    spaced = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", _CAMEL_ACRONYM_RE.sub(r"\1 \2", ascii_ish))
    tokens = tuple(t for t in _NON_ALNUM_RE.split(spaced.lower()) if t)
    return "".join(tokens), tokens


def _validate_json_keys(x, path: str = "") -> None:
    if isinstance(x, dict):
        if type(x) is not dict:
            raise KnowledgeError("cấu trúc dict trong kho tri thức không hợp lệ")
        for k, v in x.items():
            if type(k) is not str:
                raise KnowledgeError(
                    f"khóa dict trong kho tri thức phải là str, không nhận {type(k).__name__}"
                )
            _validate_json_keys(v, path)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _validate_json_keys(v, path)


def _check_record_id_clean(rec_id: object, *, lineno: int | None = None) -> None:
    if type(rec_id) is not str or not _CASE_REF.fullmatch(rec_id):
        _raise_phi_f06_error(lineno)
    if _LEGACY_RECORD_ID_RE.fullmatch(rec_id):
        return
    if (
        _HEX16_RECORD_ID_RE.fullmatch(rec_id)
        and any(ch in "abcdef" for ch in rec_id)
        and not _VN_PHONE_INLINE_RE.search(rec_id)
        and not _SUPP_DICOM_TAG_RE.search(rec_id)
    ):
        return
    _check_clean_ekb_text(rec_id, is_key=False, ascii_only=True, max_len=64, lineno=lineno)


def _check_allowlist_rel_path(rel_path: object, *, lineno: int | None = None) -> None:
    if type(rel_path) is not str or not rel_path or len(rel_path) > 256:
        _raise_phi_f06_error(lineno)
    if rel_path.startswith(("/", "~")) or "\\" in rel_path or ":" in rel_path:
        _raise_phi_f06_error(lineno)
    segs = rel_path.split("/")
    for seg in segs:
        if not seg or seg in (".", ".."):
            _raise_phi_f06_error(lineno)
        _check_clean_ekb_text(seg, is_key=False, max_len=128, lineno=lineno)


def _scan_pii(
    x: object,
    path: str = "",
    *,
    lineno: int | None = None,
    _depth: int = 0,
    _parent_path: tuple[str, ...] = (),
) -> None:
    if _depth > _MAX_EKB_SCAN_DEPTH:
        raise KnowledgeError("dữ liệu kho tri thức lồng quá sâu")
    if x is None:
        return
    if isinstance(x, _BOOL_TYPES):
        return
    if isinstance(x, (int, np.integer)):
        if abs(int(x)) > _MAX_EKB_INT_ABS:
            raise KnowledgeError("số nguyên trong kho tri thức vượt giới hạn cho phép")
        return
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            raise KnowledgeError("số thực trong kho tri thức không được là NaN/Inf")
        return
    if isinstance(x, str):
        if _parent_path == ("reasons", "*", "code") and type(x) is str and x in REASON_CODES:
            return
        if _parent_path == ("reviewers_allowlist_sha256",):
            if type(x) is not str or not _SHA256_HEX_RE.fullmatch(x):
                _raise_phi_f06_error(lineno)
            return
        if _parent_path == ("reviewers_allowlist_path",):
            _check_allowlist_rel_path(x, lineno=lineno)
            return
        is_clinician = _parent_path in (
            ("reviewer",),
            ("by",),
            ("config", "approved_by"),
        )
        _check_clean_ekb_text(
            x,
            is_key=False,
            allow_clinician_title=is_clinician,
            lineno=lineno,
        )
        return
    if isinstance(x, dict):
        if type(x) is not dict:
            raise KnowledgeError("cấu trúc dict trong kho tri thức không hợp lệ")
        for k, v in x.items():
            if type(k) is not str:
                raise KnowledgeError("khóa dict trong kho tri thức phải là str")
            _check_clean_ekb_text(k, is_key=True, max_len=256, lineno=lineno)
            if _parent_path == ("reasons",):
                next_path: tuple[str, ...] = ("reasons", "*")
            else:
                next_path = (*_parent_path, k)
            _scan_pii(v, path, lineno=lineno, _depth=_depth + 1, _parent_path=next_path)
        return
    if isinstance(x, (list, tuple)):
        if type(x) not in (list, tuple):
            raise KnowledgeError("cấu trúc danh sách trong kho tri thức không hợp lệ")
        for v in x:
            _scan_pii(v, path, lineno=lineno, _depth=_depth + 1, _parent_path=(*_parent_path, "[]"))
        return
    raise KnowledgeError("kiểu dữ liệu không được phép trong kho tri thức")


def _scan_event_envelope(ev: dict, *, lineno: int, scan_data: bool = True) -> None:
    if type(ev) is not dict:
        raise KnowledgeError(f"kho tri thức ở dòng {lineno} phải là JSON object")
    for k in ev:
        if type(k) is not str:
            raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {lineno}")
        _check_clean_ekb_text(k, is_key=True, max_len=64, lineno=lineno)
    if set(ev.keys()) != set(_REQUIRED_EVENT_FIELDS):
        raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {lineno}")
    _check_record_id_clean(ev.get("record_id"), lineno=lineno)
    ev_t = ev.get("t")
    if type(ev_t) is not str:
        raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {lineno}")
    _check_clean_ekb_text(ev_t, is_key=False, allow_iso_utc=True, ascii_only=True, max_len=64, lineno=lineno)
    ev_prev = ev.get("prev")
    if ev_prev is not None and (type(ev_prev) is not str or not _SHA256_HEX_RE.fullmatch(ev_prev)):
        raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {lineno}")
    ev_hash = ev.get("hash")
    if type(ev_hash) is not str or not _SHA256_HEX_RE.fullmatch(ev_hash):
        raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {lineno}")
    data = ev.get("data")
    if type(data) is not dict:
        raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {lineno}")
    if scan_data:
        _scan_pii(data, lineno=lineno)


def _strict_json_loads_line(line: str, lineno: int) -> dict:
    def _reject_const(_tok: str) -> None:
        raise KnowledgeError(f"kho tri thức chứa hằng số JSON bị cấm (NaN/Inf) ở dòng {lineno}")

    def _strict_float(tok: str) -> float:
        try:
            val = float(tok)
        except (ValueError, OverflowError):
            raise KnowledgeError(f"kho tri thức có số thực không hợp lệ ở dòng {lineno}") from None
        if not math.isfinite(val):
            raise KnowledgeError(f"kho tri thức có số thực NaN/Inf ở dòng {lineno}")
        return val

    def _strict_int(tok: str) -> int:
        digits = tok.lstrip("+-")
        if len(digits) > 101:
            raise KnowledgeError(f"kho tri thức có số nguyên quá lớn ở dòng {lineno}")
        val = int(tok)
        if abs(val) > _MAX_EKB_INT_ABS:
            raise KnowledgeError(f"kho tri thức có số nguyên quá lớn ở dòng {lineno}")
        return val

    def _no_dup_pairs(pairs: list[tuple[str, object]]) -> dict:
        out: dict[str, object] = {}
        for k, v in pairs:
            if type(k) is not str or k in out:
                raise KnowledgeError(f"kho tri thức có khóa JSON trùng lặp ở dòng {lineno}")
            out[k] = v
        return out

    try:
        ev = json.loads(
            line,
            parse_constant=_reject_const,
            parse_float=_strict_float,
            parse_int=_strict_int,
            object_pairs_hook=_no_dup_pairs,
        )
    except KnowledgeError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError):
        raise KnowledgeError(f"kho tri thức có JSON hỏng ở dòng {lineno}") from None
    if type(ev) is not dict:
        raise KnowledgeError(f"kho tri thức ở dòng {lineno} phải là JSON object")
    return ev


def _canonical_json(obj: dict) -> str:
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        raise KnowledgeError("dữ liệu không thể tuần tự hóa JSON hợp lệ (NaN/Inf/kiểu lạ)") from None


def _hash(ev: dict) -> str:
    body = {k: v for k, v in ev.items() if k != "hash"}
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _allowlist_audit_metadata(reviewers_path: Path | str, kb_path: Path) -> tuple[str, str]:
    """Chuẩn hóa đường dẫn allowlist (POSIX, tương đối nếu được; ngoài cwd/KB chỉ giữ tên file) và tính SHA-256."""
    if not isinstance(reviewers_path, (str, os.PathLike)):
        raise KnowledgeError("đường dẫn danh sách người duyệt không hợp lệ")
    if isinstance(reviewers_path, str) and not reviewers_path.strip():
        raise KnowledgeError("đường dẫn danh sách người duyệt không hợp lệ")
    p = Path(reviewers_path)
    if _is_symlink_or_junction(p) or _has_symlink_in_chain(p):
        raise KnowledgeError("từ chối đường dẫn danh sách người duyệt qua symlink")

    norm_p = Path(os.path.normpath(p))
    rel_str: str | None = None
    if not p.is_absolute() and not p.drive and ".." not in norm_p.parts:
        rel_str = norm_p.as_posix()
        _check_allowlist_rel_path(rel_str)
    else:
        try:
            resolved = p.resolve()
        except OSError:
            resolved = p
        bases: list[Path] = []
        try:
            bases.append(Path.cwd().resolve())
        except OSError:
            pass
        try:
            bases.append(kb_path.parent.resolve())
        except OSError:
            pass
        for base in bases:
            try:
                cand = resolved.relative_to(base).as_posix()
                _check_allowlist_rel_path(cand)
                rel_str = cand
                break
            except ValueError:
                continue
        if rel_str is None:
            _check_allowlist_rel_path(resolved.name)
            rel_str = resolved.name

    raw_bytes = _read_regular_file_no_follow(
        p,
        missing_ok=False,
        symlink_err="từ chối đường dẫn danh sách người duyệt qua symlink",
        read_err="không đọc được danh sách người duyệt",
    )
    assert raw_bytes is not None
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    return rel_str, sha256


def _validate_reviewer_zero_echo(
    who: object,
    *,
    context: str,
    reviewers_path: Path | str | None,
    kb_path: Path,
) -> tuple[str, tuple[str, str] | None]:
    if type(who) is not str or not who.strip() or who != who.strip():
        raise KnowledgeError(f"{context} phải là tên người duyệt hợp lệ (không rỗng, không phải AI/agent)")
    _check_clean_ekb_text(who, is_key=False, allow_clinician_title=True, max_len=128)
    allowlist_audit: tuple[str, str] | None = (
        _allowlist_audit_metadata(reviewers_path, kb_path)
        if reviewers_path is not None
        else None
    )
    try:
        _validate_reviewer(who, err_cls=KnowledgeError, context=context, reviewers_path=reviewers_path)
    except KnowledgeError as exc:
        msg = str(exc)
        if "AI" in msg:
            raise KnowledgeError(f"{context} bị từ chối: AI/agent không được duyệt") from None
        if "không có trong danh sách" in msg:
            raise KnowledgeError(f"{context} không có trong danh sách người duyệt (config/reviewers.json)") from None
        raise KnowledgeError("danh sách người duyệt không hợp lệ hoặc không đọc được") from None
    return who, allowlist_audit


def _new_clean_record_id() -> str:
    for _ in range(64):
        rid = "f" + uuid.uuid4().hex[:14] + "a"
        try:
            validate_clean_identifier(rid, field_name="record_id", ascii_only=True, max_len=64)
        except PhiF06GuardError:
            continue
        if not _has_supplemental_phi_or_f06(rid):
            return rid
    raise KnowledgeError("không tạo được record_id sạch")


class KnowledgeBase:
    def __init__(self, path) -> None:
        if not isinstance(path, (str, os.PathLike)):
            raise KnowledgeError("đường dẫn kho tri thức phải là str hoặc PathLike")
        if isinstance(path, str) and not path.strip():
            raise KnowledgeError("đường dẫn kho tri thức không được rỗng")
        self.path = Path(path)
        self._verified_prefix: tuple[int, bytes, list[dict], str | None] | None = None
        _ensure_safe_kb_path(self.path, create_parent=True)

    @classmethod
    def for_case(cls, case_dir: Path | str, *, filename: str = DEFAULT_CASE_KB_FILENAME) -> KnowledgeBase:
        """Gắn kho tri thức vào ``<case_dir>/plan/<filename>`` của hồ sơ ca ``IVN-...``.

        Fail closed (KnowledgeError) nếu ``case_dir`` không mang mã ca giả danh ``IVN-...``,
        thiếu thư mục ``plan/``, là symlink, hoặc ``filename`` tìm cách vượt ra ngoài ``plan/``.
        """
        if not isinstance(case_dir, (str, os.PathLike)):
            raise KnowledgeError(f"case_dir phải là đường dẫn hợp lệ, không nhận {type(case_dir).__name__}")
        if isinstance(case_dir, str) and not case_dir.strip():
            raise KnowledgeError("case_dir không được là chuỗi rỗng")
        if not isinstance(filename, str) or not _CASE_KB_FILENAME_RE.fullmatch(filename):
            raise KnowledgeError(
                "filename không hợp lệ (chỉ nhận tên file đơn [A-Za-z0-9._-] nằm trực tiếp trong plan/)"
            )

        cdir = Path(case_dir)
        if cdir.is_symlink():
            raise KnowledgeError("từ chối symlink làm thư mục ca")
        if not cdir.is_dir():
            raise KnowledgeError("thư mục ca không tồn tại")

        cdir_resolved = cdir.resolve()
        case_id = cdir_resolved.name
        if not _CASE_DIR_ID_RE.fullmatch(case_id) or not _CASE_REF.fullmatch(case_id):
            raise KnowledgeError(
                "tên thư mục ca phải là mã giả danh dạng IVN-[A-Z0-9-]+ (<=64 ký tự), không chứa tên bệnh nhân"
            )
        if cdir.name not in ("", ".", ".."):
            if not _CASE_DIR_ID_RE.fullmatch(cdir.name) or not _CASE_REF.fullmatch(cdir.name):
                raise KnowledgeError(
                    "tên thư mục ca phải là mã giả danh dạng IVN-[A-Z0-9-]+ (<=64 ký tự), không chứa tên bệnh nhân"
                )
            base_dir = cdir
        else:
            base_dir = cdir_resolved

        plan_dir = base_dir / "plan"
        if plan_dir.is_symlink():
            raise KnowledgeError("từ chối symlink cho thư mục plan/")
        if not plan_dir.is_dir():
            raise KnowledgeError("thư mục ca thiếu thư mục con bắt buộc 'plan/'")

        plan_resolved = plan_dir.resolve()
        target = plan_dir / filename
        if target.is_symlink():
            raise KnowledgeError("từ chối symlink cho file kho tri thức")
        if target.exists() and target.is_dir():
            raise KnowledgeError("đường dẫn kho tri thức không được là thư mục")
        target_resolved = (plan_resolved / filename).resolve()
        try:
            rel = target_resolved.relative_to(plan_resolved)
        except ValueError as exc:
            raise KnowledgeError("đường dẫn kho tri thức vượt ra ngoài plan/") from exc
        if len(rel.parts) != 1 or target_resolved.parent != plan_resolved:
            raise KnowledgeError("đường dẫn kho tri thức phải nằm trực tiếp trong plan/")

        return cls(target)

    # ---- ghi --------------------------------------------------------------
    def record_proposal(self, *, case_ref: str, site_fdi: int, candidates: list[Candidate],
                        result: DecisionResult, config: DecisionConfig) -> str:
        if type(case_ref) is not str or not _CASE_REF.fullmatch(case_ref):
            raise KnowledgeError("case_ref phải là mã giả danh [A-Za-z0-9_-], cấm chứa dữ liệu định danh")
        try:
            validate_clean_identifier(case_ref, field_name="case_ref", ascii_only=True, max_len=64)
        except PhiF06GuardError:
            raise KnowledgeError("case_ref phải là mã giả danh sạch, cấm chứa dữ liệu định danh hoặc PHI/F06") from None
        if _has_supplemental_phi_or_f06(case_ref):
            raise KnowledgeError("case_ref phải là mã giả danh sạch, cấm chứa dữ liệu định danh hoặc PHI/F06")
        if isinstance(site_fdi, _BOOL_TYPES) or not isinstance(site_fdi, (int, np.integer)):
            raise KnowledgeError("site_fdi phải là số nguyên dương")
        site_fdi_int = int(site_fdi)
        if site_fdi_int <= 0 or site_fdi_int > _MAX_EKB_INT_ABS:
            raise KnowledgeError("site_fdi phải là số nguyên dương hợp lệ")
        ids = {c.id for c in candidates}
        if not set(result.presented) <= ids or not set(result.rejected) <= ids:
            raise KnowledgeError("kết quả engine tham chiếu phương án không có trong danh sách ứng viên")
        rid = _new_clean_record_id()
        self._append("proposal", rid, {"case_ref": case_ref, "site_fdi": site_fdi_int,
                                       "candidates": [c.to_dict() for c in candidates],
                                       "result": result.to_dict(), "config": config.to_dict()})
        return rid

    def record_review(self, record_id: str, *, reviewer: str, verdict: str,
                      base_candidate_id: str | None, approved_plan: ImplantPlan | None,
                      reasons: dict[str, dict], flagged_violation_ids=(),
                      planning_minutes: float | None = None, baseline_minutes: float | None = None,
                      reviewers_path: Path | str | None = None) -> dict:
        """Ghi quyết định của chuyên gia. Trả các độ lệch đã tính.

        reasons: {mục thay đổi: {"code": REASON_CODES, "text": "..."}}. Khóa đặc biệt:
        "_overall" (bắt buộc khi rejected_all), "_override" (khi chọn phương án engine đã loại).
        """
        reviewer, allowlist_audit = _validate_reviewer_zero_echo(
            reviewer,
            context="reviewer",
            reviewers_path=reviewers_path,
            kb_path=self.path,
        )
        if verdict not in VERDICTS:
            raise KnowledgeError(f"verdict phải thuộc {VERDICTS}")
        if type(reasons) is not dict:
            raise KnowledgeError("reasons phải là dict")
        if isinstance(flagged_violation_ids, (str, bytes)):
            raise KnowledgeError("flagged_violation_ids phải là danh sách mã phương án")
        flagged_list = list(flagged_violation_ids)

        _check_record_id_clean(record_id)
        rec = self._records().get(record_id)
        if rec is None or rec["proposal"] is None:
            raise KnowledgeError("không tìm thấy proposal tương ứng với record_id")
        if rec["review"] is not None:
            raise KnowledgeError("ca đã có review; sửa quyết định = tạo proposal mới (append-only)")
        prop = rec["proposal"]
        cands = {c["id"]: ImplantPlan.from_dict(c["plan"]) for c in prop["candidates"]}
        presented, rejected = prop["result"]["presented"], prop["result"]["rejected"]

        seen_flagged: set[str] = set()
        for fid in flagged_list:
            if type(fid) is not str or fid not in presented:
                raise KnowledgeError("flagged_violation_ids chứa mã phương án không nằm trong danh sách trình bày")
            if fid in seen_flagged:
                raise KnowledgeError("flagged_violation_ids bị trùng")
            seen_flagged.add(fid)

        for k, r in reasons.items():
            if type(k) is not str:
                raise KnowledgeError("khóa lý do phải là str")
            _check_clean_ekb_text(k, is_key=True, max_len=256)
            if type(r) is not dict:
                raise KnowledgeError("mỗi lý do phải là dict có code và text")
            text = r.get("text")
            if r.get("code") not in REASON_CODES or type(text) is not str or not text.strip():
                raise KnowledgeError("mỗi lý do cần code thuộc REASON_CODES và ghi chú là chuỗi không rỗng")
            _check_clean_ekb_text(text, is_key=False)

        deltas, changed, override = None, [], False
        if verdict == "rejected_all":
            if "_overall" not in reasons:
                raise KnowledgeError("rejected_all cần lý do '_overall'")
            if base_candidate_id is not None:
                raise KnowledgeError("rejected_all không có phương án gốc")
            if approved_plan is not None and not isinstance(approved_plan, ImplantPlan):
                raise KnowledgeError("approved_plan phải là ImplantPlan hoặc None")
        else:
            if base_candidate_id not in cands or not isinstance(approved_plan, ImplantPlan):
                raise KnowledgeError("cần phương án gốc hợp lệ và phương án được duyệt")
            if base_candidate_id in rejected:
                override = True
                if "_override" not in reasons:
                    raise KnowledgeError("chọn phương án engine đã loại cần lý do '_override'")
            elif base_candidate_id not in presented:
                raise KnowledgeError("phương án gốc không nằm trong danh sách trình bày")
            deltas = plan_deltas(cands[base_candidate_id], approved_plan)
            changed = changed_fields(deltas)
            if verdict == "accepted" and changed:
                raise KnowledgeError(f"verdict 'accepted' nhưng có thay đổi {changed}; dùng 'edited'")
            if verdict == "edited" and not changed:
                raise KnowledgeError("verdict 'edited' nhưng không có thay đổi nào")
            missing = [f for f in changed if f not in reasons]
            if missing:
                raise KnowledgeError(f"thiếu lý do cho thay đổi: {missing}")

        validated_minutes: list[float | None] = []
        for name, m in (("planning_minutes", planning_minutes), ("baseline_minutes", baseline_minutes)):
            if m is None:
                validated_minutes.append(None)
            else:
                try:
                    val = _finite_number(m, name)
                except (DecisionError, OverflowError, TypeError, ValueError):
                    raise KnowledgeError(f"{name} phải là số hữu hạn > 0 hoặc None") from None
                if not val > 0.0:
                    raise KnowledgeError("thời gian lập kế hoạch phải > 0 hoặc None")
                validated_minutes.append(val)

        review_data = {
            "reviewer": reviewer, "verdict": verdict, "base_candidate_id": base_candidate_id,
            "approved_plan": approved_plan.to_dict() if approved_plan else None,
            "deltas": deltas, "changed": changed, "override_of_rejected": override,
            "reasons": reasons, "flagged_violation_ids": flagged_list,
            "planning_minutes": validated_minutes[0], "baseline_minutes": validated_minutes[1]}
        if allowlist_audit is not None:
            review_data["reviewers_allowlist_path"] = allowlist_audit[0]
            review_data["reviewers_allowlist_sha256"] = allowlist_audit[1]
        self._append("review", record_id, review_data)
        return {"deltas": deltas, "changed": changed, "override_of_rejected": override}

    def record_followup(self, record_id: str, *, by: str, date: str, outcome: dict) -> None:
        by, _ = _validate_reviewer_zero_echo(
            by,
            context="kết quả theo dõi by",
            reviewers_path=None,
            kb_path=self.path,
        )
        if type(date) is not str or not _DATE_RE.fullmatch(date):
            raise KnowledgeError("ngày theo dõi không hợp lệ (cần YYYY-MM-DD)")
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            raise KnowledgeError("ngày theo dõi không hợp lệ (cần YYYY-MM-DD)") from None
        if type(outcome) is not dict:
            raise KnowledgeError("outcome phải là dict")
        _check_record_id_clean(record_id)
        rec = self._records().get(record_id)
        if rec is None or rec["review"] is None:
            raise KnowledgeError("chỉ ghi theo dõi cho ca đã có review")
        self._append("followup", record_id, {"by": by, "date": date, "outcome": outcome})

    # ---- đọc --------------------------------------------------------------
    def records(self) -> list[dict]:
        return list(self._records().values())

    def verify(self) -> tuple[int, str | None]:
        """Kiểm tra chuỗi hash. Trả (số_bản_ghi, hash_cuối) hoặc (0, None) nếu rỗng.

        Raise KnowledgeError nếu file bị sửa, xóa/đảo dòng, cắt cụt, JSON vỡ hoặc lỗi UTF-8.
        Lưu ý: phát hiện cắt xóa dòng cuối cần neo hash ngoài (external anchor).
        """
        events, last_hash = self._events_verified(use_cache=False)
        return (len(events), last_hash)

    # ---- nội bộ -----------------------------------------------------------
    def _events(self) -> list[dict]:
        _ensure_safe_kb_path(self.path, create_parent=False)
        raw_bytes = _read_regular_file_no_follow(
            self.path,
            missing_ok=True,
            symlink_err="từ chối đường dẫn kho tri thức qua symlink",
            read_err="không đọc được kho tri thức",
        )
        if not raw_bytes:
            return []
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raise KnowledgeError("kho tri thức không phải UTF-8 hợp lệ") from None
        if not text.endswith("\n"):
            raise KnowledgeError("kho tri thức bị cắt cụt (thiếu ký tự xuống dòng ở cuối file)")
        events: list[dict] = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                raise KnowledgeError(f"kho tri thức có dòng trống bất thường ở dòng {lineno}")
            ev = _strict_json_loads_line(line, lineno)
            events.append(ev)
        return events

    def _events_verified(self, *, use_cache: bool = True) -> tuple[list[dict], str | None]:
        _ensure_safe_kb_path(self.path, create_parent=False)
        raw_bytes = _read_regular_file_no_follow(
            self.path,
            missing_ok=True,
            symlink_err="từ chối đường dẫn kho tri thức qua symlink",
            read_err="không đọc được kho tri thức",
        )
        if not raw_bytes:
            self._verified_prefix = None
            return [], None

        cached = self._verified_prefix if use_cache else None
        if (
            cached is not None
            and len(raw_bytes) >= cached[0]
            and hashlib.sha256(raw_bytes[: cached[0]]).digest() == cached[1]
        ):
            prefix_len, _prefix_digest, cached_events, prev = cached
            tail_bytes = raw_bytes[prefix_len:]
            if not tail_bytes:
                return copy.deepcopy(cached_events), prev
            events = copy.deepcopy(cached_events)
            start_lineno = len(events) + 1
        else:
            tail_bytes = raw_bytes
            events = []
            prev = None
            start_lineno = 1

        try:
            tail_text = tail_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raise KnowledgeError("kho tri thức không phải UTF-8 hợp lệ") from None
        if not tail_text.endswith("\n"):
            raise KnowledgeError("kho tri thức bị cắt cụt (thiếu ký tự xuống dòng ở cuối file)")

        for offset, line in enumerate(tail_text.splitlines()):
            n = start_lineno + offset
            if not line.strip():
                raise KnowledgeError(f"kho tri thức có dòng trống bất thường ở dòng {n}")
            ev = _strict_json_loads_line(line, n)
            try:
                if type(ev) is not dict:
                    raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {n}")
                for req in _REQUIRED_EVENT_FIELDS:
                    if req not in ev:
                        raise KnowledgeError(f"kho tri thức thiếu trường {req!r} ở dòng {n}")
                _scan_event_envelope(ev, lineno=n)
                schema = ev.get("schema")
                seq = ev.get("seq")
                ev_type = ev.get("type")
                rec_id = ev.get("record_id")
                data = ev.get("data")
                ev_hash = ev.get("hash")
                if (
                    isinstance(schema, _BOOL_TYPES)
                    or schema != SCHEMA_VERSION
                    or isinstance(seq, _BOOL_TYPES)
                    or seq != n
                    or ev_type not in _VALID_EVENT_TYPES
                    or type(rec_id) is not str
                    or not rec_id
                    or type(data) is not dict
                    or type(ev_hash) is not str
                    or not _SHA256_HEX_RE.fullmatch(ev_hash)
                    or ev.get("prev") != prev
                ):
                    raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {n}")
                if _hash(ev) != ev_hash:
                    raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {n}")
                prev = ev_hash
                events.append(ev)
            except KnowledgeError:
                raise
            except (AttributeError, KeyError, TypeError, ValueError):
                raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {n}") from None

        self._verified_prefix = (
            len(raw_bytes),
            hashlib.sha256(raw_bytes).digest(),
            copy.deepcopy(events),
            prev,
        )
        return events, prev

    def _records(self) -> dict[str, dict]:
        events, _ = self._events_verified()
        out: dict[str, dict] = {}
        try:
            for ev in events:
                r = out.setdefault(ev["record_id"], {"record_id": ev["record_id"], "proposal": None,
                                                     "review": None, "followups": []})
                if ev["type"] == "followup":
                    r["followups"].append(ev["data"])
                else:
                    r[ev["type"]] = ev["data"]
        except (AttributeError, KeyError, TypeError):
            raise KnowledgeError("cấu trúc sự kiện trong kho tri thức bị hỏng") from None
        return out

    def _append(self, typ: str, record_id: str, data: dict) -> None:
        _ensure_safe_kb_path(self.path, create_parent=False)
        _check_record_id_clean(record_id)
        _validate_json_keys(data)
        _scan_pii(data)
        evs, last_hash = self._events_verified()
        ev = {"schema": SCHEMA_VERSION, "seq": len(evs) + 1, "type": typ, "record_id": record_id,
              "t": datetime.now(timezone.utc).isoformat(), "data": data,
              "prev": last_hash}
        ev["hash"] = _hash(ev)
        _scan_event_envelope(ev, lineno=ev["seq"], scan_data=False)
        line = _canonical_json(ev) + "\n"
        _ensure_safe_kb_path(self.path, create_parent=False)
        open_flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(os.fspath(self.path), open_flags, 0o600)
        except OSError as exc:
            if getattr(exc, "errno", None) == getattr(errno, "ELOOP", -1):
                raise KnowledgeError("từ chối ghi kho tri thức qua symlink") from None
            raise KnowledgeError("không mở được file kho tri thức") from None
        try:
            f = os.fdopen(fd, "a", encoding="utf-8", newline="\n")
        except BaseException:
            os.close(fd)
            raise
        with f:
            try:
                st_fd = os.fstat(f.fileno())
                if not stat.S_ISREG(st_fd.st_mode):
                    raise KnowledgeError("đường dẫn kho tri thức phải là file thường")
                st_link = os.lstat(self.path)
            except KnowledgeError:
                raise
            except OSError:
                raise KnowledgeError("không kiểm tra được file kho tri thức") from None
            if stat.S_ISLNK(st_link.st_mode) or (
                st_link.st_ino
                and st_fd.st_ino
                and (st_link.st_ino != st_fd.st_ino or st_link.st_dev != st_fd.st_dev)
            ):
                raise KnowledgeError("từ chối ghi kho tri thức qua symlink")
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


__all__ = ["KnowledgeBase", "KnowledgeError", "VERDICTS", "DecisionError"]

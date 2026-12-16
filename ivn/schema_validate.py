"""Kiểm tra tính hợp lệ cho case.json (nguồn sự thật duy nhất của ImplantVN).

Hỗ trợ đầy đủ:
- Nạp JSON Schema Draft 2020-12 tại ``ivn/schema/case.schema.json``.
- Nếu ``jsonschema`` (>=4.23) đã được cài đặt trong môi trường: chạy ``Draft202012Validator``.
- Luôn chạy bộ kiểm tra cấu trúc (đọc trực tiếp ``case.schema.json``) + kiểm tra ngữ nghĩa
  fail-closed không phụ thuộc thư viện ngoài, đảm bảo hoạt động giống nhau trên macOS và Windows:
  1. Bắt buộc ``schema_version``, ``case_id`` ẩn danh (``IVN-...``), ``coordinate_frame == "CBCT_LPS"``,
     hệ đơn vị hợp lệ (``mm``, ``mm3``/``cm3``, ``deg``, ``VND``).
  2. Thực thi nghiêm ``null != 0``: trường đo ở trạng thái chưa đo (``not_started``, ``unmeasured``,
     ``pending``, ``failed``, ``unavailable``) hoặc trục ngoài xương có giá trị ``0``/số thay cho ``null``
     đều bị từ chối rõ ràng.
  3. Chặn mọi giá trị số không hữu hạn (``NaN``, ``Infinity``, ``-Infinity``).
  4. Chặn đệ quy khóa định danh bệnh nhân (PHI) và khóa/nhãn định lượng HU / D1–D4.
  5. Chặn AI/agent tự phê duyệt (đồng bộ trạng thái với ``ivn.review``).
  6. Tương thích vòng khép kín JSON (``dumps`` -> ``loads``) và ``ivn.report_guard``.
"""
from __future__ import annotations

import json
import math
import re
import sys
import unicodedata
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from ivn.phi_f06_guard import (
    DICOM_FORBIDDEN_IDENTIFIER_TAGS,
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    _CAMEL_SPLIT_RE,
    _CONFUSABLE_MAP,
    _DICOM_TAG_RAW_RE,
    _DICOM_TAG_STRIPPED_RE,
    _DIGIT_SEP_STRIP_RE,
    _FORBIDDEN_UNICODE_CATS,
    _LONG_DIGIT_RUN_RE,
    _PHI_EMAIL_RE,
    _PHI_SSN_RE,
    _fold_diacritics_ascii,
    _has_phone_match,
)
from ivn.review import ALLOWED as REVIEW_ALLOWED
from ivn.review import is_ai_actor

_FLOAT_MAX = sys.float_info.max

try:
    import jsonschema
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover - optional dependency
    jsonschema = None  # type: ignore[assignment]
    Draft202012Validator = None  # type: ignore[assignment,misc]

SCHEMA_PATH: Path = Path(__file__).resolve().parent / "schema" / "case.schema.json"
SCHEMA_VERSION: str = "1.0.0"
COORDINATE_FRAME: str = "CBCT_LPS"

ALLOWED_UNITS: frozenset[str] = frozenset({"mm", "mm3", "cm3", "deg", "VND"})
ALLOWED_VOLUME_UNITS: frozenset[str] = frozenset({"mm3", "cm3"})
ALLOWED_MEASUREMENT_UNITS: frozenset[str] = frozenset({"mm", "deg"})

UNMEASURED_STATUSES: frozenset[str] = frozenset({
    "not_started",
    "unmeasured",
    "pending",
    "failed",
    "unavailable",
})
ARTIFACT_REVIEW_STATUSES: frozenset[str] = frozenset(REVIEW_ALLOWED.keys())
CASE_REVIEW_STATUSES: frozenset[str] = frozenset({"not_started", "pending"}) | ARTIFACT_REVIEW_STATUSES
MEASUREMENT_REVIEW_STATUSES: frozenset[str] = UNMEASURED_STATUSES | ARTIFACT_REVIEW_STATUSES

VALID_SITE_FDI: frozenset[int] = frozenset(
    {q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)}
)

_SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?\Z")
_CASE_ID_RE = re.compile(r"^IVN-[A-Z0-9]+(?:-[A-Z0-9]+)*\Z")
_ISO_DATETIME_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})\Z"
)

# Bảng ánh xạ homoglyph mở rộng (bao gồm Greek sigma σ/ς/Σ, Turkish İ/ı, Cyrillic/Greek lookalikes).
_SCHEMA_CONFUSABLE_MAP: dict[int, int] = {
    **_CONFUSABLE_MAP,
    ord("\u03c3"): ord("s"),
    ord("\u03c2"): ord("s"),
    ord("\u03a3"): ord("S"),
    ord("\u03b6"): ord("z"),
    ord("\u03bc"): ord("m"),
    ord("\u03f2"): ord("c"),
    ord("\u03f9"): ord("C"),
    ord("\u03f3"): ord("j"),
    ord("\u0130"): ord("I"),
    ord("\u0131"): ord("i"),
    ord("\u017f"): ord("s"),
}

# Khóa định danh bệnh nhân bị cấm (đồng bộ ivn/knowledge/store.py + DICOM PS3.15 + tiếng Việt).
_FORBIDDEN_PHI_KEYS_NORMALIZED: frozenset[str] = frozenset({
    "name",
    "patientname",
    "fullname",
    "firstname",
    "lastname",
    "givenname",
    "familyname",
    "middlename",
    "surname",
    "hoten",
    "hovaten",
    "tenbenhnhan",
    "benhnhan",
    "dob",
    "birthdate",
    "dateofbirth",
    "patientbirthdate",
    "patientbirthtime",
    "patientbirthname",
    "patientmotherbirthname",
    "patientdob",
    "ngaysinh",
    "namsinh",
    "phone",
    "phonenumber",
    "patientphone",
    "patienttelephonenumbers",
    "telephone",
    "sdt",
    "sodienthoai",
    "dienthoai",
    "address",
    "patientaddress",
    "diachi",
    "email",
    "patientemail",
    "cccd",
    "socccd",
    "cancuoc",
    "cancuoccongdan",
    "cmnd",
    "socmnd",
    "chungminh",
    "chungminhnhandan",
    "nationalid",
    "ssn",
    "passport",
    "patientid",
    "otherpatientids",
    "otherpatientidssequence",
    "otherpatientnames",
    "issuerofpatientid",
    "mabenhnhan",
    "insuranceid",
    "bhyt",
    "mabhyt",
    "sobhyt",
    "mrn",
    "medicalrecordnumber",
    "medicalrecordlocator",
    "hosobenhan",
    "patientsex",
    "patientage",
    "patientcomments",
    "tuoibenhnhan",
    "gioitinh",
    "admissionid",
    "issuerofadmissionid",
    "serviceepisodeid",
    "visitid",
    "accessionnumber",
    "requestedprocedureid",
    "scheduledprocedurestepid",
    "performedprocedurestepid",
})

# Dấu hiệu khóa PHI ghép (vd patient_name_vi, ho_ten_bn, my_patient_id, dob.str, mrn.code, AccessionNumber1, AdmissionID).
_PHI_COMPOUND_SUBSTRINGS: tuple[str, ...] = (
    "patientname",
    "patientid",
    "patientbirth",
    "patientdob",
    "patientsex",
    "patientage",
    "patientaddress",
    "patientphone",
    "patienttelephone",
    "patientemail",
    "patientcomment",
    "otherpatient",
    "issuerofpatient",
    "admissionid",
    "issuerofadmission",
    "serviceepisodeid",
    "accessionnumber",
    "accessionnum",
    "requestedprocedureid",
    "scheduledprocedurestepid",
    "performedprocedurestepid",
    "medicalrecord",
    "firstname",
    "lastname",
    "givenname",
    "familyname",
    "surname",
    "hoten",
    "hovaten",
    "tenbenhnhan",
    "benhnhan",
    "ngaysinh",
    "namsinh",
    "sodienthoai",
    "dienthoai",
    "diachi",
    "socccd",
    "cancuoc",
    "socmnd",
    "chungminh",
    "mabhyt",
    "sobhyt",
    "hosobenhan",
    "mabenhnhan",
    "tuoibenhnhan",
    "gioitinh",
    "birthdate",
    "birthtime",
    "dateofbirth",
    "fullname",
    "phonenumber",
    "nationalid",
    "insuranceid",
    "institutionname",
    "institutionaddress",
    "institutionaldepartment",
    "referringphysician",
    "performingphysician",
    "requestingphysician",
    "physiciansofrecord",
    "operatorsname",
    "reviewername",
    "stationname",
    "deviceserialnumber",
    "studyid",
    "studydate",
    "seriesdate",
    "acquisitiondate",
    "contentdate",
    "studytime",
    "seriestime",
    "acquisitiontime",
    "contenttime",
)
_PHI_STANDALONE_TOKENS: frozenset[str] = frozenset({
    "dob",
    "mrn",
    "cccd",
    "cmnd",
    "sdt",
    "ssn",
    "bhyt",
    "bn",
    "passport",
    "surname",
    "email",
    "phone",
    "telephone",
    "address",
})
_PHI_TOKEN_BIGRAMS: frozenset[tuple[str, str]] = frozenset({
    ("ho", "ten"),
    ("patient", "name"),
    ("patient", "id"),
    ("full", "name"),
    ("first", "name"),
    ("last", "name"),
    ("given", "name"),
    ("family", "name"),
    ("birth", "date"),
    ("birth", "time"),
    ("ngay", "sinh"),
    ("nam", "sinh"),
    ("dia", "chi"),
    ("benh", "nhan"),
    ("dien", "thoai"),
    ("can", "cuoc"),
    ("chung", "minh"),
    ("admission", "id"),
    ("accession", "number"),
    ("study", "date"),
    ("study", "id"),
})

# Nhãn thẻ DICOM dạng mã hex (nhóm 0010 Patient, 0038 Visit/Admission, và đầy đủ thẻ định danh PS3.15 ở cả dạng ngoặc đơn lẫn 8-hex).
_DICOM_0008_ELEMS = (
    r"(?:0014|0018|0020|0021|0022|0023|002a|0030|0031|0032|0033"
    r"|0050|0080|0081|0082|0090|0092|0094|0096"
    r"|1010|1030|103e|1040|1048|1050|1060|1070)"
)
_DICOM_0018_ELEMS = r"(?:1000|1004|1007|1008|4000)"
_DICOM_0020_ELEMS = r"(?:000d|000e|0010|0052|0200|4000)"
_DICOM_0032_ELEMS = r"(?:1032|1033)"
_DICOM_0040_ELEMS = r"(?:0006|0007|0009|0253|0254|0275|1001|2016|2017|a124|a730)"
_DICOM_HEX_TAG_RE = re.compile(
    rf"(?:"
    rf"\(\s*(?:0010|0038)\s*[,;:\-_/\s]\s*[0-9a-fA-F]{{4}}\s*\)"
    rf"|\(\s*0008\s*[,;:\-_/\s]\s*{_DICOM_0008_ELEMS}\s*\)"
    rf"|\(\s*0018\s*[,;:\-_/\s]\s*{_DICOM_0018_ELEMS}\s*\)"
    rf"|\(\s*0020\s*[,;:\-_/\s]\s*{_DICOM_0020_ELEMS}\s*\)"
    rf"|\(\s*0032\s*[,;:\-_/\s]\s*{_DICOM_0032_ELEMS}\s*\)"
    rf"|\(\s*0040\s*[,;:\-_/\s]\s*{_DICOM_0040_ELEMS}\s*\)"
    rf"|(?<![0-9a-fA-F])(?<!\d\.)(?:0010|0038)[\s_,;:\-./]?[0-9a-fA-F]{{4}}(?![0-9a-fA-F])"
    rf"|(?<![0-9a-fA-F])(?<!\d\.)0008[\s_,;:\-./]?{_DICOM_0008_ELEMS}(?![0-9a-fA-F])"
    rf"|(?<![0-9a-fA-F])(?<!\d\.)0018[\s_,;:\-./]?{_DICOM_0018_ELEMS}(?![0-9a-fA-F])"
    rf"|(?<![0-9a-fA-F])(?<!\d\.)0020[\s_,;:\-./]?{_DICOM_0020_ELEMS}(?![0-9a-fA-F])"
    rf"|(?<![0-9a-fA-F])(?<!\d\.)0032[\s_,;:\-./]?{_DICOM_0032_ELEMS}(?![0-9a-fA-F])"
    rf"|(?<![0-9a-fA-F])(?<!\d\.)0040[\s_,;:\-./]?{_DICOM_0040_ELEMS}(?![0-9a-fA-F])"
    rf")",
    re.IGNORECASE,
)

_PHI_VAL_SEP = r"[\s_.\-/:;\\|\[\]\(\)\{\}]*"
_PHI_VALUE_MARKER_RE = re.compile(
    rf"(?:^|[\W_])(?:"
    rf"patient{_PHI_VAL_SEP}(?:name|id(?:entifier)?|birth{_PHI_VAL_SEP}(?:date|time|name)|mother{_PHI_VAL_SEP}birth{_PHI_VAL_SEP}name|dob|sex|age|phone|telephone(?:{_PHI_VAL_SEP}numbers)?|address|email|mrn|comments?)"
    rf"|other{_PHI_VAL_SEP}patient{_PHI_VAL_SEP}(?:names?|ids?(?:{_PHI_VAL_SEP}sequence)?)"
    rf"|issuer{_PHI_VAL_SEP}of{_PHI_VAL_SEP}(?:patient|admission){_PHI_VAL_SEP}id"
    rf"|admission{_PHI_VAL_SEP}id|service{_PHI_VAL_SEP}episode{_PHI_VAL_SEP}id|visit{_PHI_VAL_SEP}id"
    rf"|accession{_PHI_VAL_SEP}num(?:ber)?|requested{_PHI_VAL_SEP}procedure{_PHI_VAL_SEP}id"
    rf"|scheduled{_PHI_VAL_SEP}procedure{_PHI_VAL_SEP}step{_PHI_VAL_SEP}id|performed{_PHI_VAL_SEP}procedure{_PHI_VAL_SEP}step{_PHI_VAL_SEP}id"
    rf"|medical{_PHI_VAL_SEP}record(?:{_PHI_VAL_SEP}(?:number|locator))?|national{_PHI_VAL_SEP}id"
    rf"|insurance{_PHI_VAL_SEP}(?:id|num(?:ber)?|code|card)"
    rf"|birth{_PHI_VAL_SEP}(?:date|time)|date{_PHI_VAL_SEP}of{_PHI_VAL_SEP}birth"
    rf"|full{_PHI_VAL_SEP}name|first{_PHI_VAL_SEP}name|last{_PHI_VAL_SEP}name|given{_PHI_VAL_SEP}name|family{_PHI_VAL_SEP}name|sur{_PHI_VAL_SEP}name"
    rf"|ho{_PHI_VAL_SEP}(?:va{_PHI_VAL_SEP})?ten|ten{_PHI_VAL_SEP}benh{_PHI_VAL_SEP}nhan|ma{_PHI_VAL_SEP}benh{_PHI_VAL_SEP}nhan"
    rf"|tuoi{_PHI_VAL_SEP}benh{_PHI_VAL_SEP}nhan|gioi{_PHI_VAL_SEP}tinh|ho{_PHI_VAL_SEP}so{_PHI_VAL_SEP}benh{_PHI_VAL_SEP}an"
    rf"|benh{_PHI_VAL_SEP}nhan[\s_.\-]*[:=|#?&]"
    rf"|ngay{_PHI_VAL_SEP}sinh|nam{_PHI_VAL_SEP}sinh[\s_.\-]*[:=|#?&]|(?:so{_PHI_VAL_SEP})?dien{_PHI_VAL_SEP}thoai|dia{_PHI_VAL_SEP}chi[\s_.\-]*[:=|#?&]"
    rf"|can{_PHI_VAL_SEP}cuoc|chung{_PHI_VAL_SEP}minh|(?:so|ma){_PHI_VAL_SEP}(?:cccd|cmnd|bhyt)"
    r"|(?:address|phone|telephone|tel|email|passport|dob|mrn|sdt|cccd|cmnd|ssn|bhyt)(?:[\s_.\-/:|#@?&\[\]\(\)\{\}]+[A-Za-z0-9_]+){0,2}(?=\s*['\"]?\s*[:=|#?&])"
    r"|(?:dob|mrn|sdt|cccd|cmnd|ssn|bhyt|passport)(?=[\s_.\-/:=|#?&\[\]\(\)\{\}]+[0-9A-Za-z])"
    rf")",
    re.IGNORECASE,
)
# Email bao gồm dấu chấm cuối câu (vd 'verify@example.invalid.').
_SCHEMA_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9_%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{1,}\.?(?![A-Za-z0-9_%+-])"
)
# Số điện thoại quốc tế E.164 ngắn từ 7–15 chữ số sau '+' (liền nhau '+65123456' hoặc phân tách dấu chấm/gạch '+65.123.456').
_E164_SHORT_PHONE_RE = re.compile(r"(?<![A-Za-z\d.])\+[1-9]\d{6,14}(?!\d)(?!\.\d)")
_E164_SEP_PHONE_RE = re.compile(r"(?<![A-Za-z\d.])\+[1-9]\d{0,2}(?:[\s./\-()]+\d{1,12}){1,4}(?!\d)")
_SCHEMA_DICOM_TAG_VALUE_RE = re.compile(
    r"(?<![^\W\d_])(?:"
    + "|".join(
        r"[\s_.\-/:]*".join(re.escape(part.lower()) for part in _CAMEL_SPLIT_RE.sub(" ", tag).split())
        for tag in sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS)
    )
    + r")(?![^\W\d_])",
    re.IGNORECASE,
)
_SCHEMA_EXPLICIT_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc)[/][^\s\"']+"
    r"|(?<!\w)[~][/\\][^\s\"']+"
    r"|(?<![A-Za-z0-9_-])[A-Za-z]:[/\\][^\s\"']*"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']+"
    r"|file:[/]{2,}[^\s\"']+"
    r")",
    re.IGNORECASE,
)
_HEX_HASH_VALUE_RE = re.compile(
    r"(?:\b(?:last_hash|sha256|hash|model_hash|manifest_sha256)\s*[:=]\s*[0-9a-fA-F]{32,64}\b"
    r"|(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F]))",
    re.IGNORECASE,
)
_DOTTED_DIGITS_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)+\Z")
# Chỉ miễn trừ DICOM UID thật theo chuẩn OID (1.2.*, 1.3.*, 2.16.*, 2.25.*), không có số 0 đứng đầu thành phần.
_STRICT_DICOM_UID_RE = re.compile(
    r"^(?:(?:1\.2|1\.3|2\.16)(?:\.(?:0|[1-9][0-9]*)){2,}|2\.25\.[1-9][0-9]{4,})\Z"
)
_SORTED_BY_GEOM_TAG_RE = re.compile(
    r"\b(?:ImagePositionPatient|ImageOrientationPatient|image_position_patient(?:_mm)?|image_orientation_patient)\b"
)

# Khóa định lượng mật độ xương / HU / GV / D1-D5 bị cấm theo F06 (CBCT gray value ≠ HU chuẩn).
_FORBIDDEN_HU_KEYS_NORMALIZED: frozenset[str] = frozenset({
    "hu",
    "hounsfield",
    "hounsfieldunit",
    "hounsfieldunits",
    "meanhu",
    "minhu",
    "maxhu",
    "medianhu",
    "huraw",
    "rawhu",
    "bonehu",
    "bonedensityhu",
    "densityhu",
    "cbcthu",
    "gv",
    "gvhu",
    "meangv",
    "mingv",
    "maxgv",
    "mediangv",
    "gvraw",
    "rawgv",
    "bonegv",
    "cbctgv",
    "gray",
    "grey",
    "grayvalue",
    "grayvalues",
    "greyvalue",
    "greyvalues",
    "meangray",
    "meangrey",
    "grayvaluehu",
    "doxam",
    "giatrixam",
    "giatridoxam",
    "matdo",
    "matdoxuong",
    "matdodinhluong",
    "density",
    "bonedensity",
    "cbctdensity",
    "voxeldensity",
    "corticaldensity",
    "trabeculardensity",
    "quantitativehu",
    "quantitativedensity",
    "bmd",
    "bonemineraldensity",
    "qb",
    "mischclass",
    "mischtype",
    "mischgrade",
    "mischdensity",
    "lekholmzarb",
    "lekholmzarbclass",
    "lekholmzarbtype",
    "lekholmzarbgrade",
    "boneclass",
    "bonetype",
    "bonegrade",
    "densityclass",
    "densitytype",
    "densitygrade",
    "qualityclass",
    "qualitytype",
    "qualitygrade",
    "bonedensityclass",
    "bonedensitygrade",
    "xuongloai",
    "loaixuong",
})
_FORBIDDEN_D_CLASS_KEYS_NORMALIZED: frozenset[str] = frozenset({
    "d1",
    "d2",
    "d3",
    "d4",
    "d5",
    "d1d4",
    "d1d5",
    "boneclassd1d4",
    "boneclassd1d5",
})
_FORBIDDEN_HU_TOKENS: frozenset[str] = frozenset({
    "hu",
    "hounsfield",
    "hounsfieldunit",
    "hounsfieldunits",
    "gv",
    "gray",
    "grey",
    "grayvalue",
    "grayvalues",
    "greyvalue",
    "greyvalues",
    "density",
    "bonedensity",
    "cbctdensity",
    "voxeldensity",
    "boneclass",
    "bonetype",
    "bonegrade",
    "densityclass",
    "densitytype",
    "densitygrade",
    "qualityclass",
    "qualitytype",
    "qualitygrade",
    "doxam",
    "giatrixam",
    "giatridoxam",
    "matdo",
    "matdoxuong",
    "loaixuong",
    "xuongloai",
    "bmd",
    "misch",
    "mischclass",
    "mischtype",
    "mischgrade",
    "lekholm",
    "zarb",
    "lekholmzarb",
})
_FORBIDDEN_BONE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "hounsfield",
    "grayvalue",
    "greyvalue",
    "doxam",
    "giatrixam",
    "matdoxuong",
    "bonedensity",
    "cbctdensity",
    "voxeldensity",
    "boneclass",
    "bonetype",
    "bonegrade",
    "densityclass",
    "densitytype",
    "densitygrade",
    "qualityclass",
    "qualitytype",
    "qualitygrade",
    "misch",
    "lekholm",
)
_FORBIDDEN_BONE_KEY_BIGRAMS: frozenset[tuple[str, str]] = frozenset({
    ("do", "xam"),
    ("tri", "xam"),
    ("mat", "do"),
    ("bone", "class"),
    ("bone", "type"),
    ("bone", "grade"),
    ("density", "class"),
    ("density", "type"),
    ("density", "grade"),
    ("quality", "class"),
    ("quality", "type"),
    ("quality", "grade"),
    ("xuong", "loai"),
    ("loai", "xuong"),
})
_FORBIDDEN_D_CLASS_TOKENS: frozenset[str] = frozenset({"d1", "d2", "d3", "d4", "d5", "d1d4", "d1d5"})
_FORBIDDEN_D_CLASS_KEY_RE = re.compile(r"^d0*[1-5](?:d0*[1-5])?\Z")
_IDENTIFIER_SPLIT_RE = re.compile(
    r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)
_UNIT_KEY_RE = re.compile(r"(?:^|_)(?:units?|currency)$|(?:Units?|Currency)$")
_CANDIDATE_D_ID_RE = re.compile(r"^[dD][1-4]\Z")
_CANDIDATE_ID_VALUE_PATH_RE = re.compile(
    r"^\$(?:"
    r"\.(?:options|implant_candidates)\[[0-9]+\](?:\.cost_summary)?\.id"
    r"|\.implant_sites\[[0-9]+\]\.option_id"
    r"|\.cost\.option_id"
    r"|\.cost\.options\[[0-9]+\]\.id"
    r"|\.decision\.selected_option_id"
    r"|\.decision\.presented\[[0-9]+\]"
    r"|\.decision\.fronts\[[0-9]+\]\[[0-9]+\]"
    r"|\.decision\.dominated_by\.[^.\[]+\[[0-9]+\]"
    r")\Z"
)
_NOT_LETTER_BEFORE = r"(?<![^\W\d_])"
_NOT_ALNUM_BEFORE = r"(?<![^\W_])"
_NOT_LETTER_AFTER = r"(?![^\W\d_])"
_NOT_ALNUM_AFTER = r"(?![^\W_])"
_F06_SEP = r"[\s_.\-/:=|*+~#&;,\\]"
_HU_GV_AFFIX = (
    r"(?:mean|min|max|med(?:ian)?|avg|average|std|bone|cbct|voxel|raw|val(?:ue)?|"
    r"density|quant(?:itative)?|cortical|trabecular)"
)

# Quy tắc F06 gắn với chữ cái tiếng Việt NFC (tránh bắt nhầm 'hư', 'hủ', 'hướng', 'dự'):
# bắt 'HU', '850HU', '850 H+U', '850 H=U', '850 H:U', 'H_U', 'G.V._mean', 'HUraw', 'meanHU', 'meanhu=850', 'GVraw', 'meanGV'.
_FORBIDDEN_NORM_HU_GV_RE = re.compile(
    rf"(?:(?:{_NOT_LETTER_BEFORE}|\d)h{_F06_SEP}{{0,3}}u\.?{_NOT_LETTER_AFTER}"
    rf"|(?:{_NOT_LETTER_BEFORE}|\d)g{_F06_SEP}{{1,3}}v\.?{_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}{_HU_GV_AFFIX}{_F06_SEP}{{0,2}}(?:h{_F06_SEP}{{0,2}}u|g{_F06_SEP}{{0,2}}v)\.?{_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}(?:h{_F06_SEP}{{0,2}}u|g{_F06_SEP}{{0,2}}v)\.?{_F06_SEP}{{0,2}}(?:{_HU_GV_AFFIX}|units?|scores?|class|grade){_NOT_LETTER_AFTER}"
    r"|[A-Za-z0-9_]*(?:hu|gv)\s*(?:[:=~]|>=|<=|>|<)\s*[+-]?\d"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![a-z]))"
    r"|(?-i:(?<![A-Za-z])(?:HU|GV)(?=[a-z0-9]))"
    r"|(?-i:(?<=[a-z])(?:Hu|Gv)(?![a-z]))"
    rf"|(?-i:{_NOT_LETTER_BEFORE}(?:hu|gv)(?=[A-Z0-9])))",
    re.IGNORECASE,
)
_OBFUSCATED_OR_CAMEL_HU_GV_RE = re.compile(
    rf"(?:(?:{_NOT_LETTER_BEFORE}|\d)h{_F06_SEP}{{1,3}}u\.?{_NOT_LETTER_AFTER}"
    rf"|(?:{_NOT_LETTER_BEFORE}|\d)g{_F06_SEP}{{1,3}}v\.?{_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}{_HU_GV_AFFIX}{_F06_SEP}{{0,2}}(?:h{_F06_SEP}{{0,2}}u|g{_F06_SEP}{{0,2}}v)\.?{_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}(?:h{_F06_SEP}{{0,2}}u|g{_F06_SEP}{{0,2}}v)\.?{_F06_SEP}{{0,2}}(?:{_HU_GV_AFFIX}|units?|scores?|class|grade){_NOT_LETTER_AFTER}"
    r"|[A-Za-z0-9_]*(?:hu|gv)\s*(?:[:=~]|>=|<=|>|<)\s*[+-]?\d"
    r"|(?<=\d)hu\b"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![a-z]))"
    r"|(?-i:(?<![A-Za-z])(?:HU|GV)(?=[a-z0-9]))"
    r"|(?-i:(?<=[a-z])(?:Hu|Gv)(?![a-z]))"
    rf"|(?-i:{_NOT_LETTER_BEFORE}(?:hu|gv)(?=[A-Z0-9])))",
    re.IGNORECASE,
)
# Quy tắc F06 không phụ thuộc dấu (chạy trên cả norm lẫn ASCII-folded, dùng chung cho narrative và volume.gray_values).
_FORBIDDEN_NON_HU_F06_RE = re.compile(
    rf"(?:{_NOT_ALNUM_BEFORE}d(?:{_F06_SEP}*|\s*[\(\[\{{~#]\s*)0*[1-5](?:\s*[\)\]\}}])?{_NOT_ALNUM_AFTER}"
    rf"|(?-i:(?<=[a-z])D(?:{_F06_SEP}*|\s*[\(\[\{{~#]\s*)0*[1-5](?:\s*[\)\]\}}])?{_NOT_ALNUM_AFTER})"
    rf"|{_NOT_LETTER_BEFORE}(?:misch|lekholm|zarb){_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}q\s*&\s*b{_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}b{_F06_SEP}*m{_F06_SEP}*d{_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}(?:(?:bone|density|quality|misch|lekholm|zarb){_F06_SEP}*)+"
    rf"(?:class|type|grade)(?:{_F06_SEP}+|\s*(?:>=|<=|>|<)\s*|\s+(?:is|was|are|la|bang)\s+|\s*[\(\[\{{~#]\s*)*"
    rf"(?:d{_F06_SEP}*)?(?:0*[1-5]|i{{1,3}}|iv|v)(?:\s*[\)\]\}}])?{_NOT_ALNUM_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}(?:chat{_F06_SEP}*luong{_F06_SEP}*)?(?:xuong{_F06_SEP}*loai|loai{_F06_SEP}*xuong)"
    rf"(?:{_F06_SEP}+|\s*(?:>=|<=|>|<)\s*|\s+(?:la|bang|is)\s+|\s*[\(\[\{{~#]\s*)*"
    rf"(?:d{_F06_SEP}*)?(?:0*[1-5]|i{{1,3}}|iv|v)(?:\s*[\)\]\}}])?{_NOT_ALNUM_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}g{_F06_SEP}*v\.?(?=\s*(?:>=|<=|>|<|[:=_\-~|*]|[\(\[\{{]|\bis\b|\bla\b)?\s*[+-]?\d)"
    rf"|\d[\d.,]*\s*g{_F06_SEP}*v\.?{_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}(?:gr[ae]y{_F06_SEP}*values?|(?:mean{_F06_SEP}*)?gr[ae]y"
    rf"|gia{_F06_SEP}*tri{_F06_SEP}*(?:do{_F06_SEP}*)?xam|do{_F06_SEP}*xam|mat{_F06_SEP}*do(?:{_F06_SEP}*xuong|{_F06_SEP}*dinh{_F06_SEP}*luong)?"
    rf"|(?:(?:bone|cbct|voxel|quantitative|mean|trabecular|cortical){_F06_SEP}*)*density)"
    r"(?:\s*(?:>=|<=|>|<|[:=~|*\-]|[\(\[\{]|\bis\b|\bla\b)\s*|\s+)[+-]?\d"
    rf"|[+-]?\d[\d.,]*\s*(?:gr[ae]y{_F06_SEP}*values?|gia{_F06_SEP}*tri{_F06_SEP}*(?:do{_F06_SEP}*)?xam|do{_F06_SEP}*xam"
    rf"|mat{_F06_SEP}*do(?:{_F06_SEP}*xuong|{_F06_SEP}*dinh{_F06_SEP}*luong)?"
    rf"|(?:bone|cbct|voxel|quantitative|mean|trabecular|cortical){_F06_SEP}*density){_NOT_LETTER_AFTER})",
    re.IGNORECASE,
)
_STANDALONE_GRAY_VALUE_RE = re.compile(
    rf"{_NOT_LETTER_BEFORE}(?:hounsfield|gr[ae]y{_F06_SEP}*values?){_NOT_LETTER_AFTER}",
    re.IGNORECASE,
)
_GV_DIGIT_DENSITY_TERM_RE = re.compile(
    rf"(?:{_NOT_LETTER_BEFORE}(?:h{_F06_SEP}{{0,2}}u|hounsfield|g{_F06_SEP}{{0,2}}v|gr[ae]y(?:{_F06_SEP}*values?)?|density){_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}(?:bone|cbct|voxel|quantitative|mean|trabecular|cortical){_F06_SEP}*density{_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}{_HU_GV_AFFIX}[_\-]?(?:hu|gv){_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}(?:hu|gv)[_\-]?{_HU_GV_AFFIX}{_NOT_LETTER_AFTER}"
    rf"|(?:gia{_F06_SEP}*tri{_F06_SEP}*(?:do{_F06_SEP}*)?xam|do{_F06_SEP}*xam|mat{_F06_SEP}*do|chat{_F06_SEP}*luong{_F06_SEP}*xuong))",
    re.IGNORECASE,
)
_UNCALIBRATED_NEGATION_RE = re.compile(
    r"(?:!=|≠|\bnot\s+calibrated\b|\buncalibrated\b|\bnon[\s_-]?hu\b|kh[oô]ng\s+ph[aả]i|ch[uư]a\s+hi[eệ]u\s+chu[aẩ]n)",
    re.IGNORECASE,
)
_CALIBRATED_OR_HU_RE = re.compile(
    rf"(?:{_NOT_LETTER_BEFORE}(?:calibrated|hounsfield){_NOT_LETTER_AFTER}"
    rf"|(?:{_NOT_LETTER_BEFORE}|\d)h{_F06_SEP}*u\.?{_NOT_LETTER_AFTER})",
    re.IGNORECASE,
)
_RAS_TOKEN_RE = re.compile(r"(?:^|[^A-Za-z0-9])RAS(?:$|[^A-Za-z0-9])|CBCT_RAS", re.IGNORECASE)
_LPS_TOKEN_RE = re.compile(r"(?:^|[^A-Za-z0-9])LPS(?:$|[^A-Za-z0-9])|CBCT_LPS", re.IGNORECASE)
_CANDIDATE_ID_MAP_PATHS: frozenset[str] = frozenset({
    "$.decision.rejected",
    "$.decision.dominated_by",
})


class SchemaValidationError(Exception):
    """Ngoại lệ fail-closed khi case JSON vi phạm schema hoặc ràng buộc ngữ nghĩa."""

    def __init__(self, errors: list[str] | str) -> None:
        if isinstance(errors, str):
            self.errors: list[str] = [errors]
        else:
            self.errors = [str(e) for e in errors]
        message = "; ".join(self.errors) if self.errors else "Dữ liệu case JSON không hợp lệ"
        super().__init__(message)


def _normalize_f06_text(text: str) -> str:
    """Bỏ ký tự ẩn (Cf), ánh xạ homoglyph mở rộng, NFKC rồi loại dấu tổ hợp dư thừa (giữ NFC tiếng Việt)."""
    no_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    mapped = no_cf.translate(_SCHEMA_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    return "".join(ch for ch in nfkc if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))


def _fold_schema_ascii(text: str) -> str:
    """Bỏ ký tự ẩn (Cf), ánh xạ homoglyph mở rộng (gồm Greek sigma), rồi gập dấu tiếng Việt về ASCII."""
    no_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return _fold_diacritics_ascii(no_cf.translate(_SCHEMA_CONFUSABLE_MAP))


def _has_non_latin_script_letter(text: str) -> bool:
    for ch in text:
        if unicodedata.category(ch).startswith("L") and "LATIN" not in unicodedata.name(ch, ""):
            return True
    return False


def _cross_check_canonical_bone_quality(cleaned_text: str) -> bool:
    """Đối chiếu bổ sung với bộ quy tắc chuẩn ``ivn.bone_quality.reject_quantitative_density`` (0 echo)."""
    try:
        from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    except ImportError:
        return False
    try:
        reject_quantitative_density(cleaned_text, _path="case")
    except BoneQualityError:
        return True
    return False


def _has_forbidden_f06_claim(text: str) -> bool:
    cleaned = _HEX_HASH_VALUE_RE.sub(" ", text)
    norm = _normalize_f06_text(cleaned)
    if (
        _FORBIDDEN_NORM_HU_GV_RE.search(norm) is not None
        or _FORBIDDEN_NON_HU_F06_RE.search(norm) is not None
        or _STANDALONE_GRAY_VALUE_RE.search(norm) is not None
    ):
        return True
    folded = _fold_schema_ascii(cleaned)
    camel_folded = _CAMEL_SPLIT_RE.sub(" ", folded)
    if (
        _FORBIDDEN_NON_HU_F06_RE.search(folded) is not None
        or _FORBIDDEN_NON_HU_F06_RE.search(camel_folded) is not None
        or _STANDALONE_GRAY_VALUE_RE.search(folded) is not None
        or _STANDALONE_GRAY_VALUE_RE.search(camel_folded) is not None
    ):
        return True
    return _cross_check_canonical_bone_quality(cleaned)


def _normalize_key(key: str) -> str:
    folded = _fold_schema_ascii(key)
    return re.sub(r"[^a-z0-9]+", "", folded.strip().lower())


_FORBIDDEN_DICOM_KEYS_NORMALIZED: frozenset[str] = frozenset(
    _normalize_key(tag) for tag in DICOM_FORBIDDEN_IDENTIFIER_TAGS
)


def _is_forbidden_phi_key(raw_key: str) -> bool:
    if raw_key in DICOM_GEOMETRY_ALLOWLIST_KEYS:
        return False
    if _has_non_latin_script_letter(raw_key):
        return True
    if _DICOM_HEX_TAG_RE.search(raw_key) is not None:
        return True
    norm = _normalize_key(raw_key)
    norm_no_digits = re.sub(r"[0-9]+$", "", norm)
    if (
        norm in _FORBIDDEN_PHI_KEYS_NORMALIZED
        or norm in _FORBIDDEN_DICOM_KEYS_NORMALIZED
        or norm_no_digits in _FORBIDDEN_PHI_KEYS_NORMALIZED
        or norm_no_digits in _FORBIDDEN_DICOM_KEYS_NORMALIZED
    ):
        return True
    if any(sub in norm for sub in _PHI_COMPOUND_SUBSTRINGS) or _DICOM_TAG_STRIPPED_RE.search(norm) is not None:
        return True
    folded = _fold_schema_ascii(raw_key)
    if _DICOM_TAG_RAW_RE.search(folded) is not None or _PHI_VALUE_MARKER_RE.search(folded) is not None:
        return True
    raw_tokens = [re.sub(r"[0-9]+$", "", tok.lower()) for tok in _IDENTIFIER_SPLIT_RE.split(folded.strip()) if tok]
    tokens = [t for t in raw_tokens if t]
    if any(t in _PHI_STANDALONE_TOKENS for t in tokens):
        return True
    for i in range(len(tokens) - 1):
        if (tokens[i], tokens[i + 1]) in _PHI_TOKEN_BIGRAMS:
            return True
    if _has_forbidden_phi_value(raw_key, "$key"):
        return True
    return False


def _has_extended_intl_phone(text: str) -> bool:
    if _E164_SHORT_PHONE_RE.search(text) is not None:
        return True
    for m in _E164_SEP_PHONE_RE.finditer(text):
        digits = sum(ch.isdigit() for ch in m.group(0))
        if 7 <= digits <= 15:
            return True
    return False


def _has_forbidden_phi_value(val: str, path: str) -> bool:
    if _is_valid_iso_datetime(val):
        return False
    if path == "$.source.cbct" and _DOTTED_DIGITS_RE.fullmatch(val.strip()) is not None:
        return not (len(val) <= 64 and _STRICT_DICOM_UID_RE.fullmatch(val) is not None)
    target = _SORTED_BY_GEOM_TAG_RE.sub("geom_tag", val) if path == "$.volume.sorted_by" else val
    cleaned_no_hash = _HEX_HASH_VALUE_RE.sub(" ", target)
    folded = _fold_schema_ascii(cleaned_no_hash)
    if _PHI_EMAIL_RE.search(folded) is not None or _SCHEMA_PHI_EMAIL_RE.search(folded) is not None:
        return True
    if _DICOM_HEX_TAG_RE.search(folded) is not None:
        return True
    if _SCHEMA_DICOM_TAG_VALUE_RE.search(folded) is not None:
        return True
    if _PHI_VALUE_MARKER_RE.search(folded) is not None:
        return True
    if _SCHEMA_EXPLICIT_PATH_RE.search(folded) is not None:
        return True
    if (
        _PHI_SSN_RE.search(folded) is not None
        or _has_extended_intl_phone(folded)
        or _has_phone_match(folded)
    ):
        return True
    digits_collapsed = _DIGIT_SEP_STRIP_RE.sub("", folded)
    if _LONG_DIGIT_RUN_RE.search(digits_collapsed) is not None:
        return True
    return False


def _is_clean_identifier(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and value == value.strip()
        and not any(
            ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
            for ch in value
        )
    )


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return abs(value) <= _FLOAT_MAX
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _is_zero_number(value: Any) -> bool:
    return _is_finite_number(value) and float(value) == 0.0


def _safe_vec3(value: Any) -> tuple[float, float, float] | None:
    if not isinstance(value, list) or len(value) != 3 or not all(_is_finite_number(x) for x in value):
        return None
    return (float(value[0]), float(value[1]), float(value[2]))


def _vec3_norm(vec: tuple[float, float, float]) -> float:
    return math.hypot(vec[0], vec[1], vec[2])


def _split_identifier_tokens(key: str) -> list[str]:
    folded_key = _fold_schema_ascii(key)
    return [tok.lower() for tok in _IDENTIFIER_SPLIT_RE.split(folded_key.strip()) if tok]


def _is_forbidden_bone_key(raw_key: str, parent_path: str) -> bool:
    if parent_path == "$.volume" and raw_key == "gray_values":
        return False
    if parent_path == "$.bone_quality.indicators" and raw_key == "quantitative_density_validated":
        return False
    norm = _normalize_key(raw_key)
    norm_text = _normalize_f06_text(raw_key)
    folded_text = _fold_schema_ascii(raw_key)
    tokens = _split_identifier_tokens(raw_key)
    # HU / Hounsfield / Misch / Lekholm / Q&B / GV / gray_value / độ xám / bone class bị cấm ở MỌI nơi.
    if (
        norm in _FORBIDDEN_HU_KEYS_NORMALIZED
        or any(sub in norm for sub in _FORBIDDEN_BONE_KEY_SUBSTRINGS)
        or any(t in _FORBIDDEN_HU_TOKENS for t in tokens)
        or any((tokens[i], tokens[i + 1]) in _FORBIDDEN_BONE_KEY_BIGRAMS for i in range(len(tokens) - 1))
        or _FORBIDDEN_NORM_HU_GV_RE.search(norm_text) is not None
        or _FORBIDDEN_NORM_HU_GV_RE.search(folded_text) is not None
    ):
        return True
    # Chỉ miễn trừ mã ứng viên ngắn dạng 'd1'..'d4' trong decision.rejected / dominated_by.
    if parent_path in _CANDIDATE_ID_MAP_PATHS and _CANDIDATE_D_ID_RE.fullmatch(raw_key):
        return False
    if (
        norm in _FORBIDDEN_D_CLASS_KEYS_NORMALIZED
        or _FORBIDDEN_D_CLASS_KEY_RE.fullmatch(norm) is not None
        or any(t in _FORBIDDEN_D_CLASS_TOKENS or _FORBIDDEN_D_CLASS_KEY_RE.fullmatch(t) is not None for t in tokens)
    ):
        return True
    return _has_forbidden_f06_claim(raw_key)


def _is_ai_identity(who: str | None) -> bool:
    """Ủy quyền cho bộ kiểm tra danh tính chuẩn ``ivn.review.is_ai_actor`` (fail closed)."""
    return is_ai_actor(who)


def _is_valid_iso_datetime(value: Any) -> bool:
    if not isinstance(value, str) or not _ISO_DATETIME_RE.fullmatch(value):
        return False
    # Python 3.10 datetime.fromisoformat không chấp nhận hậu tố 'Z' trực tiếp.
    normalized = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return True


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (_is_finite_number(a) and _is_finite_number(b)):
            return False
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _reject_json_constant(token: str) -> Any:
    raise SchemaValidationError(
        [f"$: giá trị JSON không hợp lệ ({token!r}) — cấm NaN/Infinity"]
    )


@lru_cache(maxsize=1)
def _load_schema_cached() -> dict[str, Any]:
    if not SCHEMA_PATH.is_file():
        raise SchemaValidationError([f"Không tìm thấy file schema: {SCHEMA_PATH}"])
    raw = SCHEMA_PATH.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise SchemaValidationError(["Schema gốc phải là JSON object"])
    return data


@lru_cache(maxsize=1)
def _known_schema_property_keys() -> frozenset[str]:
    """Tập khóa thuộc tính đã biết trong case.schema.json (để không bao giờ echo khóa lạ/không tin cậy trong lỗi)."""
    keys: set[str] = set()
    stack: list[Any] = [_load_schema_cached()]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            props = cur.get("properties")
            if isinstance(props, dict):
                for pk in props:
                    if isinstance(pk, str):
                        keys.add(pk)
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append(item)
    return frozenset(keys)


def _safe_diagnostic_key(raw_key: str, parent_path: str) -> str:
    if (
        raw_key in _known_schema_property_keys()
        and not _is_forbidden_phi_key(raw_key)
        and not _is_forbidden_bone_key(raw_key, parent_path)
    ):
        return raw_key
    return "<redacted_key>"


def load_schema() -> dict[str, Any]:
    """Đọc và trả về bản sao dict của ``ivn/schema/case.schema.json`` (UTF-8)."""
    return json.loads(json.dumps(_load_schema_cached(), ensure_ascii=False))


# ---------------------------------------------------------------------------
# Bộ kiểm tra cấu trúc theo JSON Schema Draft 2020-12 (zero-dependency)
# ---------------------------------------------------------------------------
def _resolve_ref(ref: str, root_schema: dict[str, Any]) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise SchemaValidationError([f"Không hỗ trợ $ref ngoài cục bộ: {ref!r}"])
    node: Any = root_schema
    for part in ref[2:].split("/"):
        unescaped = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or unescaped not in node:
            raise SchemaValidationError([f"Không giải được $ref trong schema: {ref!r}"])
        node = node[unescaped]
    if not isinstance(node, dict):
        raise SchemaValidationError([f"$ref không trỏ tới schema object: {ref!r}"])
    return node


def _matches_json_type(instance: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(instance, dict)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "boolean":
        return isinstance(instance, bool)
    if expected == "null":
        return instance is None
    if expected == "integer":
        return _is_strict_int(instance)
    if expected == "number":
        return _is_number(instance)
    return False


def _validate_against_schema(
    instance: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    path: str,
    errors: list[str],
) -> None:
    if "$ref" in schema:
        target = _resolve_ref(schema["$ref"], root_schema)
        _validate_against_schema(instance, target, root_schema, path, errors)

    if "type" in schema:
        expected = schema["type"]
        types = [expected] if isinstance(expected, str) else list(expected)
        if not any(_matches_json_type(instance, t) for t in types):
            errors.append(
                f"{path}: kiểu dữ liệu không hợp lệ (nhận {type(instance).__name__}, yêu cầu {types})"
            )
            return

    if "const" in schema:
        if not _json_equal(instance, schema["const"]):
            errors.append(
                f"{path}: phải bằng {schema['const']!r} (nhận kiểu {type(instance).__name__}) (0 echo)"
            )

    if "enum" in schema:
        if not any(_json_equal(instance, opt) for opt in schema["enum"]):
            errors.append(
                f"{path}: giá trị (kiểu {type(instance).__name__}) không thuộc tập cho phép {schema['enum']!r} (0 echo)"
            )

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: chuỗi quá ngắn (độ dài tối thiểu {schema['minLength']})")
        if "pattern" in schema:
            if "\n" in instance or re.search(schema["pattern"], instance) is None:
                errors.append(f"{path}: chuỗi không khớp mẫu {schema['pattern']!r} (0 echo)")
        if schema.get("format") == "date-time" and not _is_valid_iso_datetime(instance):
            errors.append(f"{path}: không phải thời điểm ISO-8601 hợp lệ (0 echo)")

    if _is_finite_number(instance):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: giá trị {instance} nhỏ hơn ngưỡng tối thiểu {schema['minimum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: giá trị {instance} phải lớn hơn {schema['exclusiveMinimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: giá trị {instance} lớn hơn ngưỡng tối đa {schema['maximum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: giá trị {instance} phải nhỏ hơn {schema['exclusiveMaximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: mảng cần ít nhất {schema['minItems']} phần tử, nhận {len(instance)}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: mảng tối đa {schema['maxItems']} phần tử, nhận {len(instance)}")
        if "items" in schema and isinstance(schema["items"], dict):
            item_schema = schema["items"]
            for idx, elem in enumerate(instance):
                _validate_against_schema(elem, item_schema, root_schema, f"{path}[{idx}]", errors)

    if isinstance(instance, dict):
        for req_key in schema.get("required", ()):
            if req_key not in instance:
                errors.append(f"{path}.{req_key}: thiếu trường bắt buộc {req_key!r}")

        props = schema.get("properties", {})
        pat_props = schema.get("patternProperties", {})
        addl = schema.get("additionalProperties", True)
        prop_names_schema = schema.get("propertyNames")

        for k, v in instance.items():
            safe_k = k if k in props else _safe_diagnostic_key(k, path) if isinstance(k, str) else "<redacted_key>"
            child_path = f"{path}.{safe_k}"
            if prop_names_schema is not None:
                _validate_against_schema(k, prop_names_schema, root_schema, f"{child_path}(key)", errors)
            matched_schema = False
            if k in props:
                _validate_against_schema(v, props[k], root_schema, child_path, errors)
                matched_schema = True
            for pat, pat_schema in pat_props.items():
                if re.search(pat, k) is not None:
                    _validate_against_schema(v, pat_schema, root_schema, child_path, errors)
                    matched_schema = True
            if not matched_schema:
                if addl is False:
                    errors.append(f"{path}.<redacted_key>: khóa không được phép trong schema (0 echo)")
                elif isinstance(addl, dict):
                    _validate_against_schema(v, addl, root_schema, child_path, errors)

    if "allOf" in schema:
        for sub in schema["allOf"]:
            _validate_against_schema(instance, sub, root_schema, path, errors)

    if "anyOf" in schema:
        matched = False
        for sub in schema["anyOf"]:
            probe: list[str] = []
            _validate_against_schema(instance, sub, root_schema, path, probe)
            if not probe:
                matched = True
                break
        if not matched:
            errors.append(f"{path}: không thỏa mãn bất kỳ nhánh nào trong anyOf")

    if "oneOf" in schema:
        matches = 0
        for sub in schema["oneOf"]:
            probe = []
            _validate_against_schema(instance, sub, root_schema, path, probe)
            if not probe:
                matches += 1
        if matches != 1:
            errors.append(f"{path}: phải khớp đúng 1 nhánh trong oneOf (khớp {matches})")

    if "not" in schema:
        probe = []
        _validate_against_schema(instance, schema["not"], root_schema, path, probe)
        if not probe:
            errors.append(f"{path}: vi phạm điều kiện phủ định (not)")

    if "if" in schema:
        if_probe: list[str] = []
        _validate_against_schema(instance, schema["if"], root_schema, path, if_probe)
        if not if_probe:
            if "then" in schema:
                _validate_against_schema(instance, schema["then"], root_schema, path, errors)
        elif "else" in schema:
            _validate_against_schema(instance, schema["else"], root_schema, path, errors)


# ---------------------------------------------------------------------------
# Kiểm tra ngữ nghĩa fail-closed đặc thù ImplantVN
# ---------------------------------------------------------------------------
def _walk_global_guards(
    obj: Any,
    path: str,
    errors: list[str],
    phi_errors: list[str] | None = None,
) -> None:
    """Quét đệ quy: NaN/Infinity/tràn số nguyên, khóa/giá trị PHI/DICOM (0 echo), khóa/giá trị HU/D1-D4, đơn vị lạ."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        if abs(obj) > _FLOAT_MAX:
            errors.append(f"{path}: giá trị số nguyên vượt phạm vi IEEE-754 float hữu hạn")
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"{path}: giá trị số không hữu hạn ({obj!r}) không hợp lệ trong JSON")
        return

    if isinstance(obj, str):
        is_phi_val = _has_forbidden_phi_value(obj, path)
        if is_phi_val:
            msg = f"{path}: phát hiện thông tin định danh bệnh nhân/DICOM (PHI) bị cấm (0 echo)"
            errors.append(msg)
            if phi_errors is not None:
                phi_errors.append(msg)
        is_exempt_cand_id = (
            _CANDIDATE_ID_VALUE_PATH_RE.fullmatch(path) is not None
            and _CANDIDATE_D_ID_RE.fullmatch(obj) is not None
        )
        if path != "$.volume.gray_values" and not is_exempt_cand_id and _has_forbidden_f06_claim(obj):
            errors.append(
                f"{path}: giá trị định lượng mật độ xương bị cấm theo F06 (CBCT không hiệu chuẩn) (0 echo)"
            )
        return

    if isinstance(obj, dict):
        known_props = _known_schema_property_keys()
        for raw_key, val in obj.items():
            if not isinstance(raw_key, str):
                errors.append(f"{path}: khóa JSON phải là chuỗi, nhận {type(raw_key).__name__}")
                continue
            is_phi_key = _is_forbidden_phi_key(raw_key)
            is_bone_key = _is_forbidden_bone_key(raw_key, path)
            is_known_safe = raw_key in known_props and not is_phi_key and not is_bone_key
            child_path = f"{path}.{raw_key}" if is_known_safe else f"{path}.<redacted_key>"

            if is_phi_key:
                msg = f"{child_path}: khóa định danh bệnh nhân/DICOM (PHI) bị cấm (0 echo)"
                errors.append(msg)
                if phi_errors is not None:
                    phi_errors.append(msg)

            if is_bone_key:
                errors.append(
                    f"{child_path}: khóa định lượng mật độ xương bị cấm theo F06 (CBCT không hiệu chuẩn) (0 echo)"
                )

            if _UNIT_KEY_RE.search(raw_key):
                if isinstance(val, str):
                    if val not in ALLOWED_UNITS:
                        errors.append(
                            f"{child_path}: đơn vị không được hỗ trợ "
                            f"(chỉ chấp nhận {sorted(ALLOWED_UNITS)}) (0 echo)"
                        )
                elif isinstance(val, dict):
                    for u_key, u_val in val.items():
                        safe_ukey = (
                            u_key
                            if (isinstance(u_key, str) and u_key in known_props and not _is_forbidden_phi_key(u_key) and not _is_forbidden_bone_key(u_key, child_path))
                            else "<redacted_key>"
                        )
                        if isinstance(u_val, str) and u_val not in ALLOWED_UNITS:
                            errors.append(
                                f"{child_path}.{safe_ukey}: đơn vị không được hỗ trợ "
                                f"(chỉ chấp nhận {sorted(ALLOWED_UNITS)}) (0 echo)"
                            )

            _walk_global_guards(val, child_path, errors, phi_errors)
    elif isinstance(obj, (list, tuple)):
        for idx, elem in enumerate(obj):
            _walk_global_guards(elem, f"{path}[{idx}]", errors, phi_errors)


_SAFE_STATUS_LITERALS: frozenset[str] = (
    CASE_REVIEW_STATUSES | MEASUREMENT_REVIEW_STATUSES | frozenset({"value=null"})
)


def _safe_status_repr(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return repr(val)
    if isinstance(val, str) and val in _SAFE_STATUS_LITERALS:
        return repr(val)
    return "'<invalid_status>'"


def _safe_bool_repr(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return repr(val)
    return f"<{type(val).__name__}>"


def _check_unmeasured_fields(
    section: dict[str, Any],
    section_path: str,
    numeric_fields: tuple[str, ...],
    extra_null_fields: tuple[str, ...],
    errors: list[str],
    *,
    reason_status: str,
) -> None:
    safe_rs = _safe_status_repr(reason_status)
    for fld in numeric_fields:
        if fld not in section:
            continue
        val = section[fld]
        if val is None:
            continue
        if _is_zero_number(val):
            errors.append(
                f"{section_path}.{fld}: giá trị đo = 0 ở trường chưa đo (phải là null), "
                f"review_status={safe_rs}"
            )
        elif _is_number(val):
            errors.append(
                f"{section_path}.{fld}: trường chưa đo (review_status={safe_rs}) "
                f"nhưng có giá trị số {val!r} (phải là null)"
            )
    for fld in extra_null_fields:
        if fld in section and section[fld] is not None:
            errors.append(
                f"{section_path}.{fld}: trường chưa đo (review_status={safe_rs}) phải là null"
            )


def _check_semantic_rules(data: dict[str, Any], errors: list[str]) -> None:
    # 1. Metadata lõi
    sv = data.get("schema_version")
    if not isinstance(sv, str) or not _SEMVER_RE.fullmatch(sv):
        errors.append("$.schema_version: thiếu hoặc sai định dạng semver (0 echo)")

    cid = data.get("case_id")
    if not isinstance(cid, str) or not _CASE_ID_RE.fullmatch(cid):
        errors.append(
            "$.case_id: phải là mã ca ẩn danh khớp ^IVN-[A-Z0-9]+(?:-[A-Z0-9]+)*$ (0 echo)"
        )

    cf = data.get("coordinate_frame")
    if cf != COORDINATE_FRAME:
        errors.append(f"$.coordinate_frame: hệ tọa độ bắt buộc là {COORDINATE_FRAME!r} (0 echo)")

    fdi = data.get("site_fdi")
    if fdi is not None and (not _is_strict_int(fdi) or fdi not in VALID_SITE_FDI):
        errors.append("$.site_fdi: mã răng FDI không hợp lệ (nếu chưa chọn phải là null, cấm 0) (0 echo)")

    units = data.get("units")
    if not isinstance(units, dict):
        errors.append("$.units: phải là object khai báo đơn vị chuẩn (mm, mm3/cm3, deg, VND) (0 echo)")
    else:
        if units.get("length") != "mm":
            errors.append("$.units.length: đơn vị chiều dài bắt buộc là 'mm' (0 echo)")
        vol_unit = units.get("volume")
        if not isinstance(vol_unit, str) or vol_unit not in ALLOWED_VOLUME_UNITS:
            errors.append(
                f"$.units.volume: đơn vị thể tích bắt buộc thuộc {sorted(ALLOWED_VOLUME_UNITS)} (0 echo)"
            )
        if units.get("angle") != "deg":
            errors.append("$.units.angle: đơn vị góc bắt buộc là 'deg' (0 echo)")
        if units.get("currency") != "VND":
            errors.append("$.units.currency: đơn vị tiền tệ bắt buộc là 'VND' (0 echo)")

    # 1b. Volume: frame phải thuộc LPS (cấm RAS) và gray_values không được khẳng định calibrated HU / D1–D4
    volume = data.get("volume")
    if isinstance(volume, dict):
        vframe = volume.get("frame")
        if isinstance(vframe, str):
            norm_vf = _normalize_f06_text(vframe)
            if not norm_vf.strip() or _RAS_TOKEN_RE.search(norm_vf) or not _LPS_TOKEN_RE.search(norm_vf):
                errors.append(
                    "$.volume.frame: hệ tọa độ ảnh CBCT phải thuộc LPS (cấm RAS) (0 echo)"
                )
        gv = volume.get("gray_values")
        if isinstance(gv, str):
            cleaned_gv = _HEX_HASH_VALUE_RE.sub(" ", gv)
            norm_gv = _normalize_f06_text(cleaned_gv)
            folded_gv = _fold_schema_ascii(cleaned_gv)
            camel_gv = _CAMEL_SPLIT_RE.sub(" ", folded_gv)
            if not norm_gv.strip() or any(
                ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
                for ch in gv
            ):
                errors.append("$.volume.gray_values: nhãn giá trị xám CBCT không hợp lệ")
            elif (
                _FORBIDDEN_NON_HU_F06_RE.search(norm_gv) is not None
                or _FORBIDDEN_NON_HU_F06_RE.search(folded_gv) is not None
                or _FORBIDDEN_NON_HU_F06_RE.search(camel_gv) is not None
                or _OBFUSCATED_OR_CAMEL_HU_GV_RE.search(norm_gv) is not None
                or (
                    re.search(r"\d", folded_gv) is not None
                    and (
                        _GV_DIGIT_DENSITY_TERM_RE.search(folded_gv) is not None
                        or _GV_DIGIT_DENSITY_TERM_RE.search(camel_gv) is not None
                    )
                )
            ):
                errors.append(
                    "$.volume.gray_values: cấm tuyên bố định lượng HU/GV/D1–D5 cho CBCT (0 echo)"
                )
            elif _CALIBRATED_OR_HU_RE.search(norm_gv) and not _UNCALIBRATED_NEGATION_RE.search(norm_gv):
                errors.append(
                    "$.volume.gray_values: CBCT gray value không phải HU chuẩn hóa; cấm khẳng định HU hiệu chuẩn (0 echo)"
                )

    # 2. Source consistency
    source = data.get("source")
    if isinstance(source, dict):
        if source.get("pano") is None and source.get("pano_source") is not None:
            errors.append("$.source.pano_source: không có nguồn pano nhưng lại khai báo pano_source")

    # 3. QC: nếu registration_ok là null hoặc bị bỏ trống thì registration_tre_mm không được là 0 hay số
    qc = data.get("qc")
    if isinstance(qc, dict) and not isinstance(qc.get("registration_ok"), bool):
        tre = qc.get("registration_tre_mm")
        if tre is not None:
            if _is_zero_number(tre):
                errors.append("$.qc.registration_tre_mm: giá trị đo = 0 ở trường chưa đo (phải là null)")
            else:
                errors.append("$.qc.registration_tre_mm: registration_ok chưa xác nhận nên TRE phải là null")

    # 4. Measurements: null != 0, đơn vị khớp trường, ID sạch/không trùng, trường suy dẫn phải null khi value_mm=null
    measurements = data.get("measurements")
    if isinstance(measurements, list):
        seen_meas_ids_nfc: set[str] = set()
        seen_meas_ids_nfkc: set[str] = set()
        for idx, m in enumerate(measurements):
            mpath = f"$.measurements[{idx}]"
            if not isinstance(m, dict):
                continue
            mid = m.get("id")
            if mid is not None:
                if not _is_clean_identifier(mid):
                    errors.append(f"{mpath}.id: mã phép đo phải là chuỗi định danh sạch (0 echo)")
                else:
                    mid_nfc = unicodedata.normalize("NFC", mid)
                    mid_nfkc = unicodedata.normalize("NFKC", mid)
                    if mid_nfc in seen_meas_ids_nfc or mid_nfkc in seen_meas_ids_nfkc:
                        errors.append(f"{mpath}.id: trùng id phép đo (NFC/NFD/NFKC) (0 echo)")
                    else:
                        seen_meas_ids_nfc.add(mid_nfc)
                        seen_meas_ids_nfkc.add(mid_nfkc)
            mnote = m.get("note")
            if isinstance(mnote, str) and _has_forbidden_f06_claim(mnote):
                errors.append(f"{mpath}.note: cấm tuyên bố định lượng HU/D1–D4 trong ghi chú phép đo (0 echo)")

            has_mm = "value_mm" in m
            has_deg = "value_deg" in m
            if has_mm and has_deg:
                errors.append(f"{mpath}: một phép đo không được chứa đồng thời cả 'value_mm' và 'value_deg'")

            mstatus = m.get("review_status")
            mstatus_unmeasured = isinstance(mstatus, str) and mstatus in UNMEASURED_STATUSES
            if mstatus_unmeasured:
                _check_unmeasured_fields(
                    m,
                    mpath,
                    numeric_fields=("value_mm", "value_deg", "value_after_budget_mm", "discretization_mm"),
                    extra_null_fields=(
                        "collision",
                        "interior_overlap",
                        "contact_within_discretization",
                        "closest_implant_point_lps",
                    ),
                    errors=errors,
                    reason_status=str(mstatus),
                )
            elif mstatus == "approved":
                if m.get("value_mm") is None and m.get("value_deg") is None:
                    errors.append(f"{mpath}: không thể duyệt (approved) phép đo khi giá trị còn null")

            # Bất kể review_status (kể cả draft_ai/under_review): khi giá trị đo là null thì các trường suy dẫn phải null
            if (
                ((has_mm and m.get("value_mm") is None) or (has_deg and m.get("value_deg") is None))
                and not mstatus_unmeasured
            ):
                _check_unmeasured_fields(
                    m,
                    mpath,
                    numeric_fields=("value_after_budget_mm", "discretization_mm"),
                    extra_null_fields=(
                        "collision",
                        "interior_overlap",
                        "contact_within_discretization",
                        "closest_implant_point_lps",
                    ),
                    errors=errors,
                    reason_status="value=null",
                )

            # Kiểm tra unit khớp kiểu value (chặt chẽ: mm <-> value_mm, deg <-> value_deg)
            m_unit = m.get("unit")
            if isinstance(m_unit, str):
                if m_unit not in ALLOWED_MEASUREMENT_UNITS:
                    errors.append(
                        f"{mpath}.unit: đơn vị phép đo không hợp lệ "
                        f"(chỉ chấp nhận {sorted(ALLOWED_MEASUREMENT_UNITS)}) (0 echo)"
                    )
                elif has_mm and not has_deg and m_unit != "mm":
                    errors.append(f"{mpath}.unit: phép đo dùng value_mm phải có unit='mm' (0 echo)")
                elif has_deg and not has_mm and m_unit != "deg":
                    errors.append(f"{mpath}.unit: phép đo dùng value_deg phải có unit='deg' (0 echo)")

            # Kiểm tra value_after_budget_mm = value_mm - error_budget_mm
            v_mm = m.get("value_mm")
            eb = m.get("error_budget_mm")
            v_after = m.get("value_after_budget_mm")
            if _is_finite_number(v_mm) and _is_finite_number(eb) and _is_finite_number(v_after):
                if abs((float(v_mm) - float(eb)) - float(v_after)) > 1e-2:
                    errors.append(
                        f"{mpath}.value_after_budget_mm: không khớp value_mm - error_budget_mm "
                        f"({v_mm} - {eb} != {v_after})"
                    )

    # 5. Width profile rows (width_before / width_after_target):
    #    - axis_in_bone=False -> width_mm, deficit_mm phải null
    #    - width_mm phải > 0 khi khác null (cấm 0.0)
    #    - width_mm=null -> deficit_mm phải null
    #    - kế thừa trạng thái chưa đo từ case.review_status nếu dòng bỏ trống review_status
    top_status = data.get("review_status")
    top_unmeasured = isinstance(top_status, str) and top_status in UNMEASURED_STATUSES
    for wkey in ("width_before", "width_after_target"):
        rows = data.get(wkey)
        if not isinstance(rows, list):
            continue
        for idx, row in enumerate(rows):
            rpath = f"$.{wkey}[{idx}]"
            if not isinstance(row, dict):
                continue
            rstatus = row.get("review_status")
            effective_unmeasured = (isinstance(rstatus, str) and rstatus in UNMEASURED_STATUSES) or (
                rstatus is None and top_unmeasured
            )
            if top_status == "approved" and rstatus is not None and rstatus != "approved":
                errors.append(
                    f"{rpath}.review_status: ca đã duyệt (approved) nhưng dòng đo bề rộng có trạng thái {_safe_status_repr(rstatus)}"
                )
            if effective_unmeasured:
                _check_unmeasured_fields(
                    row,
                    rpath,
                    numeric_fields=("width_mm", "deficit_mm"),
                    extra_null_fields=(),
                    errors=errors,
                    reason_status=str(rstatus or data.get("review_status")),
                )
            if row.get("axis_in_bone") is False:
                for fld in ("width_mm", "deficit_mm"):
                    val = row.get(fld)
                    if val is not None:
                        if _is_zero_number(val):
                            errors.append(
                                f"{rpath}.{fld}: giá trị đo = 0 ở trường chưa đo (phải là null) khi axis_in_bone=False"
                            )
                        else:
                            errors.append(f"{rpath}.{fld}: phải là null khi axis_in_bone=False")
            w_val = row.get("width_mm")
            if _is_zero_number(w_val):
                errors.append(
                    f"{rpath}.width_mm: giá trị đo = 0 ở trường chưa đo (phải là null hoặc > 0 khi axis_in_bone=True)"
                )
            if w_val is None and row.get("deficit_mm") is not None:
                d_val = row.get("deficit_mm")
                if _is_zero_number(d_val):
                    errors.append(
                        f"{rpath}.deficit_mm: giá trị đo = 0 ở trường chưa đo (phải là null) khi width_mm=null"
                    )
                else:
                    errors.append(f"{rpath}.deficit_mm: phải là null khi width_mm=null")

    # 6. Implant
    implant = data.get("implant")
    if isinstance(implant, dict):
        istatus = implant.get("review_status")
        if isinstance(istatus, str) and istatus in UNMEASURED_STATUSES:
            _check_unmeasured_fields(
                implant,
                "$.implant",
                numeric_fields=("diameter_mm", "length_mm", "graft_volume_mm3"),
                extra_null_fields=("entry_lps", "platform_lps", "apex_lps", "axis_lps"),
                errors=errors,
                reason_status=str(istatus),
            )
        axis_vec = _safe_vec3(implant.get("axis_lps"))
        if axis_vec is not None:
            norm = _vec3_norm(axis_vec)
            if not math.isfinite(norm) or norm < 1e-9:
                errors.append("$.implant.axis_lps: vector trục implant suy biến (độ dài = 0)")
            elif abs(norm - 1.0) > 1e-3:
                errors.append(f"$.implant.axis_lps: vector trục implant phải có độ dài đơn vị (norm={norm:.6g})")

        # Kiểm tra nhất quán hình học nội bộ: platform/entry + length_mm * axis_lps == apex_lps
        imp_len = implant.get("length_mm")
        p0_vec = _safe_vec3(implant.get("platform_lps"))
        if p0_vec is None:
            p0_vec = _safe_vec3(implant.get("entry_lps"))
        apex_vec = _safe_vec3(implant.get("apex_lps"))
        if p0_vec is not None and apex_vec is not None and _is_finite_number(imp_len) and float(imp_len) > 0.0:
            flen = float(imp_len)
            geom_tol = max(1e-2, 1e-3 * flen)
            span_dist = _vec3_norm((apex_vec[0] - p0_vec[0], apex_vec[1] - p0_vec[1], apex_vec[2] - p0_vec[2]))
            if abs(span_dist - flen) > geom_tol:
                errors.append(
                    f"$.implant.length_mm: chiều dài khai báo ({flen} mm) không khớp khoảng cách "
                    f"|apex_lps - platform_lps| ({span_dist:.6g} mm)"
                )
            if axis_vec is not None and abs(_vec3_norm(axis_vec) - 1.0) <= 1e-3:
                pred_err = _vec3_norm((
                    p0_vec[0] + axis_vec[0] * flen - apex_vec[0],
                    p0_vec[1] + axis_vec[1] * flen - apex_vec[1],
                    p0_vec[2] + axis_vec[2] * flen - apex_vec[2],
                ))
                if pred_err > geom_tol:
                    errors.append(
                        f"$.implant.axis_lps: chiều trục implant không khớp vector platform_lps -> apex_lps "
                        f"(sai lệch {pred_err:.6g} mm)"
                    )

        if implant.get("graft_type") == "none" and implant.get("graft_volume_mm3") is not None:
            gv = implant.get("graft_volume_mm3")
            if _is_zero_number(gv):
                errors.append(
                    "$.implant.graft_volume_mm3: giá trị đo = 0 ở trường chưa đo (phải là null) khi graft_type='none'"
                )
            else:
                errors.append("$.implant.graft_volume_mm3: graft_type='none' nên graft_volume_mm3 phải là null")

    # 7. Augmentation
    aug = data.get("augmentation")
    if isinstance(aug, dict):
        astatus = aug.get("review_status")
        if isinstance(astatus, str) and astatus in UNMEASURED_STATUSES:
            _check_unmeasured_fields(
                aug,
                "$.augmentation",
                numeric_fields=(
                    "planned_volume_mm3",
                    "planned_volume_cm3",
                    "discretization_uncertainty_mm3",
                    "voxel_count",
                    "voxel_volume_mm3",
                    "target_removes_existing_bone_voxels",
                ),
                extra_null_fields=(),
                errors=errors,
                reason_status=str(astatus),
            )
        aug_note = aug.get("note")
        if isinstance(aug_note, str) and _has_forbidden_f06_claim(aug_note):
            errors.append(
                "$.augmentation.note: cấm tuyên bố định lượng HU hoặc D1–D4 trong ghi chú ghép xương (0 echo)"
            )
        if aug.get("clinician_indicated") in (False, None):
            for fld in ("planned_volume_mm3", "planned_volume_cm3", "discretization_uncertainty_mm3", "voxel_count"):
                val = aug.get(fld)
                if val is not None:
                    if _is_zero_number(val):
                        errors.append(
                            f"$.augmentation.{fld}: giá trị đo = 0 ở trường chưa đo (phải là null) "
                            f"khi clinician_indicated={aug.get('clinician_indicated')!r}"
                        )
                    else:
                        errors.append(
                            f"$.augmentation.{fld}: phải là null khi clinician_indicated={aug.get('clinician_indicated')!r}"
                        )
        v_mm3 = aug.get("planned_volume_mm3")
        v_cm3 = aug.get("planned_volume_cm3")
        if _is_finite_number(v_mm3) and _is_finite_number(v_cm3):
            expected_cm3 = float(v_mm3) / 1000.0
            if abs(float(v_cm3) - expected_cm3) > max(1e-3, 1e-4 * abs(expected_cm3)):
                errors.append(
                    f"$.augmentation.planned_volume_cm3: không khớp planned_volume_mm3 / 1000 "
                    f"({v_cm3} != {expected_cm3:.6f})"
                )

    # 8. Bone quality (chỉ định tính — cấm HU / D1-D4 và AI tự đánh giá)
    bq = data.get("bone_quality")
    if isinstance(bq, dict):
        for fld in ("cortical", "trabecular", "defect", "note"):
            val = bq.get(fld)
            if isinstance(val, str) and _has_forbidden_f06_claim(val):
                errors.append(
                    f"$.bone_quality.{fld}: cấm tuyên bố định lượng HU hoặc phân loại D1–D4 "
                    "trong đánh giá chất lượng xương định tính (0 echo)"
                )
        ev_by = bq.get("evaluated_by")
        if ev_by is not None and _is_ai_identity(ev_by if isinstance(ev_by, str) else None):
            errors.append(
                "$.bone_quality.evaluated_by: đánh giá chất lượng xương phải do bác sĩ thực hiện, không phải AI/agent (0 echo)"
            )
        if bq.get("review_status") == "approved" and (not isinstance(ev_by, str) or _is_ai_identity(ev_by)):
            errors.append(
                "$.bone_quality.evaluated_by: đánh giá chất lượng xương đã duyệt (approved) bắt buộc có bác sĩ đánh giá hợp lệ"
            )

    # 9. Options & Implant candidates
    option_ids: set[str] = set()
    options_by_id: dict[str, dict[str, Any]] = {}
    options_list = data.get("options")
    for list_key in ("options", "implant_candidates"):
        items = data.get(list_key)
        if not isinstance(items, list):
            continue
        seen_ids_nfc: set[str] = set()
        seen_ids_nfkc: set[str] = set()
        for idx, item in enumerate(items):
            ipath = f"$.{list_key}[{idx}]"
            if not isinstance(item, dict):
                continue
            oid = item.get("id")
            if oid is not None:
                if not _is_clean_identifier(oid):
                    errors.append(f"{ipath}.id: mã phương án phải là chuỗi định danh sạch (0 echo)")
                else:
                    oid_nfc = unicodedata.normalize("NFC", oid)
                    oid_nfkc = unicodedata.normalize("NFKC", oid)
                    if oid_nfc in seen_ids_nfc or oid_nfkc in seen_ids_nfkc:
                        errors.append(f"{ipath}.id: trùng id trong {list_key} (NFC/NFD/NFKC) (0 echo)")
                    else:
                        seen_ids_nfc.add(oid_nfc)
                        seen_ids_nfkc.add(oid_nfkc)
                        if list_key == "options":
                            option_ids.add(oid)
                            options_by_id[oid] = item
            onote = item.get("note")
            if isinstance(onote, str) and _has_forbidden_f06_claim(onote):
                errors.append(
                    f"{ipath}.note: cấm tuyên bố định lượng HU hoặc D1–D4 trong ghi chú phương án (0 echo)"
                )
            plan = item.get("plan")
            if isinstance(plan, dict):
                p_axis = _safe_vec3(plan.get("axis_lps"))
                if p_axis is not None:
                    p_norm = _vec3_norm(p_axis)
                    if not math.isfinite(p_norm) or p_norm < 1e-9:
                        errors.append(f"{ipath}.plan.axis_lps: vector trục implant suy biến (độ dài = 0)")
                    elif abs(p_norm - 1.0) > 1e-3:
                        errors.append(
                            f"{ipath}.plan.axis_lps: vector trục implant phải có độ dài đơn vị (norm={p_norm:.6g})"
                        )
            cost_summary = item.get("cost_summary")
            if isinstance(cost_summary, dict):
                _check_priced_option_math(cost_summary, f"{ipath}.cost_summary", errors)
                cs_id = cost_summary.get("id")
                if isinstance(cs_id, str) and isinstance(oid, str) and cs_id != oid:
                    errors.append(
                        f"{ipath}.cost_summary.id: mã báo giá không khớp mã phương án (0 echo)"
                    )
                if cost_summary.get("approved") is True and (
                    item.get("review_status") != "approved" or item.get("approved") is False
                ):
                    errors.append(
                        f"{ipath}.cost_summary.approved: cost_summary có approved=True nhưng phương án chưa ở trạng thái 'approved' (0 echo)"
                    )

    # 10. Decision & Config human approver guards + nhất quán đối chiếu phương án
    decision = data.get("decision")
    rejected_option_ids: set[str] = set()
    if isinstance(decision, dict):
        for fld in ("config_approved_by", "selected_by"):
            who = decision.get(fld)
            if who is not None and _is_ai_identity(who if isinstance(who, str) else None):
                errors.append(f"$.decision.{fld}: phải là người có chuyên môn, không phải AI/agent (0 echo)")

        dec_fronts = decision.get("fronts")
        dec_presented = decision.get("presented")
        dec_rejected = decision.get("rejected")
        flat_fronts: list[str] = []
        seen_front_ids: set[str] = set()
        if isinstance(dec_fronts, list):
            for f_idx, front in enumerate(dec_fronts):
                if not isinstance(front, list):
                    continue
                for cid in front:
                    if isinstance(cid, str):
                        if cid in seen_front_ids:
                            errors.append(f"$.decision.fronts[{f_idx}]: trùng phương án (0 echo)")
                        seen_front_ids.add(cid)
                        flat_fronts.append(cid)
        if isinstance(dec_fronts, list) and isinstance(dec_presented, list):
            if dec_presented != flat_fronts:
                errors.append("$.decision.presented: phải khớp chính xác thứ tự phẳng của decision.fronts")
        if isinstance(dec_rejected, dict):
            for rid in dec_rejected.keys():
                if isinstance(rid, str):
                    rejected_option_ids.add(rid)
                    if rid in seen_front_ids or (isinstance(dec_presented, list) and rid in dec_presented):
                        errors.append(
                            "$.decision.rejected: phương án bị loại không được đồng thời nằm trong fronts/presented (0 echo)"
                        )
        sel_id = decision.get("selected_option_id")
        if sel_id is not None:
            if isinstance(sel_id, str):
                if sel_id in rejected_option_ids:
                    errors.append(
                        "$.decision.selected_option_id: không được chọn phương án đã bị loại (0 echo)"
                    )
                if isinstance(dec_presented, list) and sel_id not in dec_presented:
                    errors.append(
                        "$.decision.selected_option_id: phương án được chọn không nằm trong decision.presented (0 echo)"
                    )
                if isinstance(options_list, list) and sel_id not in option_ids:
                    errors.append(
                        "$.decision.selected_option_id: phương án được chọn không tồn tại trong danh sách options (0 echo)"
                    )
            if (decision.get("review_status") == "approved" or top_status == "approved") and (
                not isinstance(decision.get("selected_by"), str) or _is_ai_identity(decision.get("selected_by"))
            ):
                errors.append(
                    "$.decision.selected_by: ca/quyết định đã duyệt có selected_option_id bắt buộc có bác sĩ chọn hợp lệ"
                )

    if isinstance(options_list, list):
        dec_presented_list = decision.get("presented") if isinstance(decision, dict) else None
        for idx, opt in enumerate(options_list):
            if not isinstance(opt, dict):
                continue
            opt_id = opt.get("id")
            if opt.get("approved") is True or opt.get("review_status") == "approved":
                if (
                    not isinstance(dec_presented_list, list)
                    or not isinstance(opt_id, str)
                    or opt_id not in dec_presented_list
                ):
                    errors.append(
                        f"$.options[{idx}].id: phương án đã duyệt không nằm trong decision.presented (0 echo)"
                    )

    implant_sites = data.get("implant_sites")
    if isinstance(implant_sites, list):
        for idx, site in enumerate(implant_sites):
            if not isinstance(site, dict):
                continue
            site_opt_id = site.get("option_id")
            if isinstance(site_opt_id, str):
                if site_opt_id in rejected_option_ids:
                    errors.append(
                        f"$.implant_sites[{idx}].option_id: không được tham chiếu phương án đã bị loại (0 echo)"
                    )
                if isinstance(options_list, list) and site_opt_id not in option_ids:
                    errors.append(
                        f"$.implant_sites[{idx}].option_id: phương án không tồn tại trong danh sách options (0 echo)"
                    )
                if not isinstance(options_list, list) and _CANDIDATE_D_ID_RE.fullmatch(site_opt_id) is not None:
                    errors.append(
                        f"$.implant_sites[{idx}].option_id: giá trị định lượng mật độ xương bị cấm theo F06 (0 echo)"
                    )

    cfg = data.get("config")
    if isinstance(cfg, dict):
        who = cfg.get("approved_by")
        if who is not None and _is_ai_identity(who if isinstance(who, str) else None):
            errors.append("$.config.approved_by: cấu hình ngưỡng phải do người duyệt, không phải AI/agent (0 echo)")

    # 11. Cost: null != 0 + nhất quán trạng thái duyệt + khớp tổng cấu phần + đối chiếu option_id
    cost = data.get("cost")
    if isinstance(cost, dict):
        cstatus = cost.get("review_status")
        total = cost.get("total_vnd")
        cstatus_unmeasured = isinstance(cstatus, str) and cstatus in UNMEASURED_STATUSES
        if cstatus_unmeasured:
            _check_unmeasured_fields(
                cost,
                "$.cost",
                numeric_fields=("total_vnd",),
                extra_null_fields=("has_uncertain_components", "within_budget"),
                errors=errors,
                reason_status=str(cstatus),
            )
        if cstatus == "approved":
            if total is None:
                errors.append("$.cost.total_vnd: cost ở trạng thái 'approved' bắt buộc có total_vnd (không được null)")
            if cost.get("approved") is not True:
                errors.append("$.cost.approved: cost ở trạng thái 'approved' bắt buộc có approved=True")
        if (
            cstatus_unmeasured
            or (isinstance(cstatus, str) and cstatus in {"rejected", "superseded", "under_review", "edited_by_clinician"})
            or total is None
        ) and cost.get("approved") is True:
            errors.append(
                f"$.cost.approved: không được đặt approved=True khi review_status={_safe_status_repr(cstatus)} hoặc total_vnd=null"
            )
        cost_opt_id = cost.get("option_id")
        if isinstance(cost_opt_id, str):
            if cost_opt_id in rejected_option_ids:
                errors.append("$.cost.option_id: không được báo giá phương án đã bị loại (0 echo)")
            if isinstance(options_list, list) and cost_opt_id not in option_ids:
                errors.append("$.cost.option_id: phương án báo giá không tồn tại trong danh sách options (0 echo)")
        comps = cost.get("components")
        if isinstance(comps, list) and comps and _is_strict_int(total):
            _check_components_sum(comps, total, "$.cost", errors)
        priced_opts = cost.get("options")
        dec_presented_for_cost = decision.get("presented") if isinstance(decision, dict) else None
        dec_status_for_cost = decision.get("review_status") if isinstance(decision, dict) else None
        approval_for_cost = data.get("clinician_approval")
        approval_status_for_cost = approval_for_cost.get("status") if isinstance(approval_for_cost, dict) else None
        price_records_by_id: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        if isinstance(cost_opt_id, str):
            price_records_by_id.setdefault(cost_opt_id, []).append(("$.cost", cost))

        def _check_nested_price_approval(priced_rec: dict[str, Any], rec_id: Any, rec_path: str) -> None:
            if isinstance(rec_id, str):
                if rec_id in rejected_option_ids:
                    errors.append(f"{rec_path}.id: không được báo giá phương án đã bị loại (0 echo)")
                if not isinstance(options_list, list) or rec_id not in option_ids:
                    errors.append(f"{rec_path}.id: phương án không tồn tại trong danh sách options (0 echo)")
            if priced_rec.get("approved") is True:
                if (
                    not isinstance(dec_presented_for_cost, list)
                    or not isinstance(rec_id, str)
                    or rec_id not in dec_presented_for_cost
                ):
                    errors.append(
                        f"{rec_path}.id: báo giá đã duyệt đòi hỏi decision hợp lệ và nằm trong decision.presented"
                    )
                matched_opt = options_by_id.get(rec_id) if isinstance(rec_id, str) else None
                if matched_opt is None or matched_opt.get("review_status") != "approved" or matched_opt.get("approved") is False:
                    errors.append(
                        f"{rec_path}.approved: báo giá có approved=True nhưng phương án chưa ở trạng thái 'approved'"
                    )
                if cstatus_unmeasured or (isinstance(cstatus, str) and cstatus in {"rejected", "superseded", "under_review", "edited_by_clinician"}):
                    errors.append(
                        f"{rec_path}.approved: không được đặt approved=True khi cost.review_status={_safe_status_repr(cstatus)}"
                    )
                if cost.get("approved") is not True:
                    errors.append(
                        f"{rec_path}.approved: báo giá con có approved=True mâu thuẫn với cost.approved={_safe_bool_repr(cost.get('approved'))} (cost.review_status={_safe_status_repr(cstatus)})"
                    )
                strict_nested_approval = (
                    rec_path.startswith("$.cost.options[")
                    or cost_opt_id is None
                )
                if strict_nested_approval:
                    if cstatus != "approved":
                        errors.append(
                            f"{rec_path}.approved: báo giá con có approved=True đòi hỏi cost.review_status='approved' (nhận {_safe_status_repr(cstatus)})"
                        )
                    if top_status != "approved":
                        errors.append(
                            f"{rec_path}.approved: báo giá con có approved=True đòi hỏi review_status='approved' (nhận {_safe_status_repr(top_status)})"
                        )
                    if dec_status_for_cost != "approved":
                        errors.append(
                            f"{rec_path}.approved: báo giá con có approved=True đòi hỏi decision.review_status='approved' (nhận {_safe_status_repr(dec_status_for_cost)})"
                        )
                    if approval_status_for_cost != "approved":
                        errors.append(
                            f"{rec_path}.approved: báo giá con có approved=True đòi hỏi clinician_approval.status='approved' (nhận {_safe_status_repr(approval_status_for_cost)})"
                        )
                if isinstance(dec_status_for_cost, str) and dec_status_for_cost in ({"rejected", "superseded"} | UNMEASURED_STATUSES):
                    errors.append(
                        f"{rec_path}.approved: không được đặt approved=True khi decision.review_status={_safe_status_repr(dec_status_for_cost)}"
                    )
                if isinstance(approval_status_for_cost, str) and approval_status_for_cost in {"rejected", "superseded"}:
                    errors.append(
                        f"{rec_path}.approved: không được đặt approved=True khi clinician_approval.status={_safe_status_repr(approval_status_for_cost)}"
                    )
                if isinstance(top_status, str) and top_status in ({"rejected", "superseded"} | UNMEASURED_STATUSES):
                    errors.append(
                        f"{rec_path}.approved: ca đang ở trạng thái {_safe_status_repr(top_status)} nhưng báo giá có approved=True"
                    )

        if isinstance(priced_opts, list):
            seen_priced_nfc: set[str] = set()
            seen_priced_nfkc: set[str] = set()
            for idx, po in enumerate(priced_opts):
                bpath = f"$.cost.options[{idx}]"
                if not isinstance(po, dict):
                    continue
                _check_priced_option_math(po, bpath, errors)
                pid = po.get("id")
                if pid is not None:
                    if not _is_clean_identifier(pid):
                        errors.append(f"{bpath}.id: mã phương án báo giá phải là chuỗi định danh sạch (0 echo)")
                    else:
                        pid_nfc = unicodedata.normalize("NFC", pid)
                        pid_nfkc = unicodedata.normalize("NFKC", pid)
                        if pid_nfc in seen_priced_nfc or pid_nfkc in seen_priced_nfkc:
                            errors.append(f"{bpath}.id: trùng id trong cost.options (NFC/NFD/NFKC) (0 echo)")
                        else:
                            seen_priced_nfc.add(pid_nfc)
                            seen_priced_nfkc.add(pid_nfkc)
                if isinstance(pid, str):
                    price_records_by_id.setdefault(pid, []).append((bpath, po))
                _check_nested_price_approval(po, pid, bpath)

        # Kiểm tra đồng nhất trạng thái duyệt & tổng giá cho mọi options[*].cost_summary và đối chiếu cùng bản ghi chuẩn
        for list_key in ("options", "implant_candidates"):
            items_for_cost = data.get(list_key)
            if not isinstance(items_for_cost, list):
                continue
            for idx, opt_item in enumerate(items_for_cost):
                if not isinstance(opt_item, dict):
                    continue
                cs = opt_item.get("cost_summary")
                if not isinstance(cs, dict):
                    continue
                cspath = f"$.{list_key}[{idx}].cost_summary"
                cs_id = cs.get("id") if isinstance(cs.get("id"), str) else opt_item.get("id")
                if isinstance(cs_id, str):
                    price_records_by_id.setdefault(cs_id, []).append((cspath, cs))
                _check_nested_price_approval(cs, cs_id, cspath)

        for recs in price_records_by_id.values():
            if len(recs) < 2:
                continue
            ref_path, ref_rec = recs[0]
            for other_path, other_rec in recs[1:]:
                for fld in ("approved", "catalog_version", "currency", "total_vnd", "has_uncertain_components", "components"):
                    if (fld in ref_rec or fld in other_rec) and not _json_equal(ref_rec.get(fld), other_rec.get(fld)):
                        errors.append(
                            f"{other_path}.{fld}: báo giá cho cùng phương án mâu thuẫn với {ref_path}.{fld}"
                        )
        top_price_cat = data.get("price_catalog_version")
        if isinstance(top_price_cat, str) and top_price_cat.strip():
            cost_has_pricing = (
                total is not None
                or cost.get("approved") is True
                or (isinstance(priced_opts, list) and len(priced_opts) > 0)
            )
            if cost_has_pricing and cost.get("catalog_version") != top_price_cat:
                errors.append(
                    "$.cost.catalog_version: phiên bản bảng giá không khớp price_catalog_version (0 echo)"
                )
            for recs in price_records_by_id.values():
                for rec_path, rec_obj in recs:
                    if rec_path == "$.cost":
                        continue
                    if rec_obj.get("catalog_version") != top_price_cat:
                        errors.append(
                            f"{rec_path}.catalog_version: phiên bản bảng giá không khớp price_catalog_version (0 echo)"
                        )
    else:
        # Không có khối cost hợp lệ: mọi options[*].cost_summary có approved=True vẫn phải tuân cùng quy tắc duyệt
        dec_presented_no_cost = decision.get("presented") if isinstance(decision, dict) else None
        dec_status_no_cost = decision.get("review_status") if isinstance(decision, dict) else None
        approval_no_cost = data.get("clinician_approval")
        approval_status_no_cost = approval_no_cost.get("status") if isinstance(approval_no_cost, dict) else None
        top_price_cat_no_cost = data.get("price_catalog_version")
        for list_key in ("options", "implant_candidates"):
            items_no_cost = data.get(list_key)
            if not isinstance(items_no_cost, list):
                continue
            for idx, opt_item in enumerate(items_no_cost):
                if not isinstance(opt_item, dict):
                    continue
                cs = opt_item.get("cost_summary")
                if not isinstance(cs, dict):
                    continue
                cspath = f"$.{list_key}[{idx}].cost_summary"
                if (
                    isinstance(top_price_cat_no_cost, str)
                    and top_price_cat_no_cost.strip()
                    and cs.get("catalog_version") != top_price_cat_no_cost
                ):
                    errors.append(
                        f"{cspath}.catalog_version: phiên bản bảng giá không khớp price_catalog_version (0 echo)"
                    )
                if cs.get("approved") is not True:
                    continue
                cs_id = cs.get("id") if isinstance(cs.get("id"), str) else opt_item.get("id")
                if (
                    not isinstance(dec_presented_no_cost, list)
                    or not isinstance(cs_id, str)
                    or cs_id not in dec_presented_no_cost
                    or cs_id in rejected_option_ids
                ):
                    errors.append(f"{cspath}.id: báo giá đã duyệt đòi hỏi decision.presented hợp lệ")
                if dec_status_no_cost != "approved":
                    errors.append(f"{cspath}.approved: không được đặt approved=True khi decision.review_status={_safe_status_repr(dec_status_no_cost)}")
                if approval_status_no_cost != "approved":
                    errors.append(f"{cspath}.approved: không được đặt approved=True khi clinician_approval.status={_safe_status_repr(approval_status_no_cost)}")
                if top_status != "approved":
                    errors.append(f"{cspath}.approved: ca đang ở trạng thái {_safe_status_repr(top_status)} nhưng cost_summary có approved=True")

    # 12. Clinician approval & top-level approval consistency (AGENTS.md luật 7 + ivn.review)
    approval = data.get("clinician_approval")
    if isinstance(approval, dict):
        ap_note = approval.get("note")
        if isinstance(ap_note, str) and _has_forbidden_f06_claim(ap_note):
            errors.append(
                "$.clinician_approval.note: cấm tuyên bố định lượng HU hoặc D1–D4 trong ghi chú duyệt (0 echo)"
            )
        ap_by = approval.get("approved_by")
        if ap_by is not None and _is_ai_identity(ap_by if isinstance(ap_by, str) else None):
            errors.append(
                "$.clinician_approval.approved_by: AI/agent không được duyệt ca (0 echo)"
            )
        if approval.get("status") == "approved":
            if not isinstance(ap_by, str) or _is_ai_identity(ap_by):
                errors.append("$.clinician_approval.approved_by: ca đã duyệt bắt buộc có người duyệt hợp lệ")
            if not _is_valid_iso_datetime(approval.get("approved_at")):
                errors.append("$.clinician_approval.approved_at: ca đã duyệt bắt buộc có thời điểm ISO-8601 hợp lệ")
            if top_status != "approved":
                errors.append(
                    f"$.review_status: clinician_approval.status='approved' mâu thuẫn với review_status={_safe_status_repr(top_status)}"
                )

    if isinstance(options_list, list):
        for idx, opt in enumerate(options_list):
            if not isinstance(opt, dict):
                continue
            if opt.get("approved") is True and opt.get("review_status") != "approved":
                errors.append(
                    f"$.options[{idx}].approved: phương án có approved=True nhưng review_status={_safe_status_repr(opt.get('review_status'))}"
                )

    if isinstance(top_status, str) and top_status in ({"rejected", "superseded"} | UNMEASURED_STATUSES):
        if isinstance(cost, dict) and cost.get("approved") is True:
            errors.append(f"$.cost.approved: ca đang ở trạng thái {_safe_status_repr(top_status)} nhưng cost.approved=True")
        if isinstance(options_list, list):
            for idx, opt in enumerate(options_list):
                if isinstance(opt, dict) and opt.get("approved") is True:
                    errors.append(
                        f"$.options[{idx}].approved: ca đang ở trạng thái {_safe_status_repr(top_status)} nhưng phương án có approved=True"
                    )

    if top_status == "approved":
        if not isinstance(approval, dict) or approval.get("status") != "approved":
            errors.append("$.clinician_approval.status: review_status='approved' đòi hỏi clinician_approval.status='approved'")
        if not isinstance(decision, dict):
            errors.append("$.decision: ca đã duyệt (review_status='approved') bắt buộc có khối decision hợp lệ")
        if isinstance(options_list, list) and len(options_list) == 0:
            errors.append("$.options: ca đã duyệt (review_status='approved') bắt buộc có ít nhất một phương án đã duyệt")
        if isinstance(options_list, list):
            for idx, opt in enumerate(options_list):
                if not isinstance(opt, dict):
                    continue
                if opt.get("review_status") != "approved":
                    errors.append(
                        f"$.options[{idx}].review_status: ca đã duyệt (approved) nhưng phương án có trạng thái {_safe_status_repr(opt.get('review_status'))}"
                    )
                if "approved" in opt and opt.get("approved") is not True:
                    errors.append(
                        f"$.options[{idx}].approved: ca đã duyệt (approved) nhưng phương án có approved={_safe_bool_repr(opt.get('approved'))}"
                    )
                if isinstance(opt.get("id"), str) and opt["id"] in rejected_option_ids:
                    errors.append(
                        f"$.options[{idx}].id: phương án đã bị loại trong decision.rejected không thể duyệt (0 echo)"
                    )
        if isinstance(measurements, list):
            for idx, m in enumerate(measurements):
                if isinstance(m, dict) and m.get("review_status") != "approved":
                    errors.append(
                        f"$.measurements[{idx}].review_status: ca đã duyệt (approved) "
                        f"nhưng phép đo có trạng thái {_safe_status_repr(m.get('review_status'))}"
                    )
        if isinstance(implant, dict) and implant.get("review_status") != "approved":
            errors.append(
                f"$.implant.review_status: ca đã duyệt (approved) "
                f"nhưng implant có trạng thái {_safe_status_repr(implant.get('review_status'))}"
            )
        if isinstance(aug, dict):
            if aug.get("review_status") != "approved":
                errors.append(
                    f"$.augmentation.review_status: ca đã duyệt (approved) "
                    f"nhưng augmentation có trạng thái {_safe_status_repr(aug.get('review_status'))}"
                )
            if aug.get("clinician_indicated") is True and aug.get("planned_volume_mm3") is None:
                errors.append(
                    "$.augmentation.planned_volume_mm3: ca đã duyệt với chỉ định ghép xương không được để null"
                )
        for sec_name, sec_obj, status_key in (
            ("cost", cost, "review_status"),
            ("decision", decision, "review_status"),
            ("bone_quality", bq, "review_status"),
            ("anatomy", data.get("anatomy"), "segmentation_review_status"),
            ("segmentation", data.get("segmentation"), "review_status"),
            ("prosthetic_plan", data.get("prosthetic_plan"), "review_status"),
        ):
            if isinstance(sec_obj, dict) and status_key in sec_obj:
                sec_status = sec_obj.get(status_key)
                if sec_status != "approved":
                    errors.append(
                        f"$.{sec_name}.{status_key}: ca đã duyệt (approved) "
                        f"nhưng mục {sec_name} có trạng thái {_safe_status_repr(sec_status)}"
                    )

    # 13. Artifacts DAG consistency với ivn.review (ID sạch, không trùng, không chu trình / tự phụ thuộc)
    artifacts = data.get("artifacts")
    if isinstance(artifacts, list):
        by_id: dict[str, dict[str, Any]] = {}
        seen_art_nfc: set[str] = set()
        seen_art_nfkc: set[str] = set()
        for idx, art in enumerate(artifacts):
            if not isinstance(art, dict):
                continue
            aid = art.get("id")
            if not _is_clean_identifier(aid):
                errors.append(f"$.artifacts[{idx}].id: mã artifact phải là chuỗi định danh sạch (0 echo)")
                continue
            aid_nfc = unicodedata.normalize("NFC", aid)
            aid_nfkc = unicodedata.normalize("NFKC", aid)
            if aid in by_id or aid_nfc in seen_art_nfc or aid_nfkc in seen_art_nfkc:
                errors.append(f"$.artifacts[{idx}].id: trùng artifact id (NFC/NFD/NFKC) (0 echo)")
            by_id[aid] = art
            seen_art_nfc.add(aid_nfc)
            seen_art_nfkc.add(aid_nfkc)
        for idx, art in enumerate(artifacts):
            if not isinstance(art, dict):
                continue
            apath = f"$.artifacts[{idx}]"
            if top_status == "approved" and art.get("state") != "approved":
                errors.append(
                    f"{apath}.state: ca đã duyệt (approved) nhưng artifact có trạng thái {_safe_status_repr(art.get('state'))}"
                )
            deps = art.get("depends_on")
            if not isinstance(deps, list):
                continue
            aid_self = art.get("id")
            for dep in deps:
                if not isinstance(dep, str):
                    errors.append(f"{apath}.depends_on: mã phụ thuộc phải là chuỗi, nhận {type(dep).__name__}")
                elif dep == aid_self:
                    errors.append(f"{apath}.depends_on: artifact không được tự phụ thuộc chính nó (0 echo)")
                elif dep not in by_id:
                    errors.append(f"{apath}.depends_on: phụ thuộc không tồn tại trong artifacts (0 echo)")
                elif art.get("state") == "approved" and by_id[dep].get("state") != "approved":
                    errors.append(
                        f"{apath}.state: artifact 'approved' nhưng upstream chưa ở trạng thái 'approved' (0 echo)"
                    )
        # Kiểm tra chu trình DAG trong artifacts (3-color DFS)
        visit_color: dict[str, int] = {}
        cycle_reported = False
        for start_id in by_id:
            if visit_color.get(start_id, 0) != 0:
                continue
            stack: list[tuple[str, int]] = [(start_id, 0)]
            while stack and not cycle_reported:
                node, phase = stack.pop()
                if phase == 1:
                    visit_color[node] = 2
                    continue
                c_state = visit_color.get(node, 0)
                if c_state == 2:
                    continue
                visit_color[node] = 1
                stack.append((node, 1))
                node_deps = by_id[node].get("depends_on")
                if not isinstance(node_deps, list):
                    continue
                for dep in node_deps:
                    if not isinstance(dep, str) or dep not in by_id:
                        continue
                    dep_color = visit_color.get(dep, 0)
                    if dep_color == 1:
                        errors.append("$.artifacts: phát hiện chu trình phụ thuộc trong DAG artifacts (0 echo)")
                        cycle_reported = True
                        break
                    if dep_color == 0:
                        stack.append((dep, 0))


def _check_components_sum(
    components: list[Any],
    total_vnd: int,
    base_path: str,
    errors: list[str],
) -> None:
    running = 0
    all_valid = True
    for idx, comp in enumerate(components):
        if not isinstance(comp, dict):
            all_valid = False
            continue
        qty = comp.get("quantity")
        unit_p = comp.get("unit_price_vnd")
        sub = comp.get("subtotal_vnd")
        if _is_strict_int(qty) and _is_strict_int(unit_p) and _is_strict_int(sub):
            if qty * unit_p != sub:
                errors.append(
                    f"{base_path}.components[{idx}].subtotal_vnd: "
                    f"{qty} * {unit_p} != {sub}"
                )
            running += sub
        else:
            all_valid = False
    if all_valid and running != total_vnd:
        errors.append(f"{base_path}.total_vnd: tổng cấu phần ({running}) != total_vnd ({total_vnd})")


def _check_priced_option_math(priced: dict[str, Any], base_path: str, errors: list[str]) -> None:
    comps = priced.get("components")
    total = priced.get("total_vnd")
    if isinstance(comps, list) and _is_strict_int(total):
        _check_components_sum(comps, total, base_path, errors)


_SAFE_JSONSCHEMA_SEG_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}\Z")


def _format_jsonschema_error(err: Any) -> str:
    parts = ["$"]
    for p in err.absolute_path:
        if isinstance(p, int):
            parts.append(f"[{p}]")
        elif (
            isinstance(p, str)
            and _SAFE_JSONSCHEMA_SEG_RE.fullmatch(p) is not None
            and not _is_forbidden_phi_key(p)
            and not _is_forbidden_bone_key(p, "".join(parts))
        ):
            parts.append(f".{p}")
        else:
            parts.append(".<redacted_key>")
    path_str = "".join(parts)
    validator_name = getattr(err, "validator", None)
    raw_msg = str(getattr(err, "message", ""))
    if (
        (isinstance(validator_name, str) and bool(validator_name))
        or _has_forbidden_phi_value(raw_msg, path_str)
        or any(ch in raw_msg for ch in ("'", '"', "[", "{"))
    ):
        return f"{path_str}: vi phạm quy tắc schema ({validator_name or 'validation'}) (0 echo)"
    return f"{path_str}: {raw_msg}"


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def validate_case(data: dict[str, Any]) -> None:
    """Kiểm tra ``data`` theo ``case.schema.json`` và các quy tắc fail-closed của ImplantVN.

    Raises:
        SchemaValidationError: kèm ``.errors`` liệt kê đầy đủ đường dẫn và lý do lỗi.
    """
    if not isinstance(data, dict):
        raise SchemaValidationError([f"$: gốc case JSON phải là object (dict), nhận {type(data).__name__}"])

    schema = _load_schema_cached()
    errors: list[str] = []
    phi_errors: list[str] = []

    # 1. Quét toàn cục: NaN/Inf, PHI, HU/D1-D4, đơn vị lạ (short-circuit ngay lập tức với 0 echo nếu phát hiện PHI)
    _walk_global_guards(data, "$", errors, phi_errors)
    if phi_errors:
        raise SchemaValidationError(_dedupe(phi_errors))

    # 2. Kiểm tra ngữ nghĩa đặc thù (bao gồm null != 0)
    _check_semantic_rules(data, errors)

    # 3. Kiểm tra cấu trúc theo case.schema.json (zero-dependency built-in)
    _validate_against_schema(data, schema, schema, "$", errors)

    # 4. Nếu jsonschema có mặt trong môi trường, kiểm chéo thêm bằng Draft202012Validator
    if Draft202012Validator is not None:
        validator = Draft202012Validator(schema)
        for err in sorted(
            validator.iter_errors(data),
            key=lambda e: tuple((0, p) if isinstance(p, int) else (1, str(p)) for p in e.absolute_path),
        ):
            errors.append(_format_jsonschema_error(err))

    cleaned = _dedupe(errors)
    if cleaned:
        raise SchemaValidationError(cleaned)


def dumps_case(data: dict[str, Any], *, indent: int | None = 2) -> str:
    """Validate và tuần tự hóa case dict sang chuỗi JSON chuẩn (UTF-8, cấm NaN/Infinity)."""
    validate_case(data)
    try:
        return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=indent)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError([f"$: không thể tuần tự hóa JSON hợp lệ: {exc}"]) from exc


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    known_props = _known_schema_property_keys()
    for key, value in pairs:
        if key in out:
            shown = (
                repr(key)
                if (
                    isinstance(key, str)
                    and key in known_props
                    and not _is_forbidden_phi_key(key)
                    and not _is_forbidden_bone_key(key, "$")
                )
                else "<redacted_key>"
            )
            raise SchemaValidationError([f"$: phát hiện khóa JSON trùng lặp bị cấm ({shown})"])
        out[key] = value
    return out


def loads_case(raw_json: str) -> dict[str, Any]:
    """Đọc chuỗi JSON nghiêm ngặt (cấm NaN/Infinity và khóa trùng lặp) và validate theo schema."""
    if not isinstance(raw_json, str):
        raise SchemaValidationError([f"$: đầu vào phải là chuỗi JSON, nhận {type(raw_json).__name__}"])
    try:
        parsed = json.loads(
            raw_json,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except SchemaValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise SchemaValidationError([f"$: JSON không hợp lệ tại dòng {exc.lineno}, cột {exc.colno}: {exc.msg}"]) from exc
    validate_case(parsed)
    return parsed


def validate_case_file(path: str | Path) -> dict[str, Any]:
    """Đọc file ``case.json`` (UTF-8), kiểm tra schema + ngữ nghĩa, trả về dict đã hợp lệ."""
    case_path = Path(path)
    if not case_path.is_file():
        raise SchemaValidationError([f"Không tìm thấy file case JSON: {case_path.name}"])
    try:
        text = case_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SchemaValidationError([f"Không đọc được file {case_path.name}: {exc}"]) from exc
    return loads_case(text)


__all__ = [
    "ALLOWED_MEASUREMENT_UNITS",
    "ALLOWED_UNITS",
    "ALLOWED_VOLUME_UNITS",
    "ARTIFACT_REVIEW_STATUSES",
    "CASE_REVIEW_STATUSES",
    "COORDINATE_FRAME",
    "MEASUREMENT_REVIEW_STATUSES",
    "SCHEMA_PATH",
    "SCHEMA_VERSION",
    "UNMEASURED_STATUSES",
    "VALID_SITE_FDI",
    "SchemaValidationError",
    "dumps_case",
    "load_schema",
    "loads_case",
    "validate_case",
    "validate_case_file",
]

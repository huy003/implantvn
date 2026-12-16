"""Chặn LLM bịa số, rò PHI/DICOM, tuyên bố F06 HU/D1–D5 và khẳng định phê duyệt sai trạng thái.

Dùng trước khi render bất kỳ đoạn văn tự do nào do LLM viết vào PDF/UI.
Tái sử dụng chuẩn canonical từ ``ivn.phi_f06_guard`` và ``ivn.bone_quality``.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

from ivn.bone_quality import (
    _CONFUSABLE_MAP as _BQ_CONFUSABLE_MAP,
    BoneQualityError,
    reject_quantitative_density,
)
from ivn.phi_f06_guard import (
    _CAMEL_SPLIT_RE,
    _CONFUSABLE_MAP,
    _DASH_MAP,
    _DICOM_TAG_RAW_RE,
    _DICOM_TAG_STRIPPED_RE,
    _DIGIT_SEP_STRIP_RE,
    _FORBIDDEN_UNICODE_CATS,
    _LONG_DIGIT_RUN_RE,
    _PHI_EMAIL_RE,
    _PHI_SSN_RE,
    _SEP_STRIP_RE,
    _fold_diacritics_ascii,
    _has_phone_match,
)

# Bản đồ homoglyph hợp nhất với bone_quality (giữ nguyên chữ 'Đ'/'đ' tiếng Việt trước khi fold).
_GUARD_CONFUSABLE_MAP: dict[int, int] = {
    k: v for k, v in {**_BQ_CONFUSABLE_MAP, **_CONFUSABLE_MAP}.items() if k != ord("\u0110")
}
_NUMERIC_PRESERVE_CPS = frozenset(
    ord(c) for c in ("\u0110", "\u0111", "\u00d8", "\u00f8", "\u03a6", "\u03c6", "\u00b5", "\u03bc")
)
_NUMERIC_CONFUSABLE_MAP: dict[int, int] = {
    k: v for k, v in _GUARD_CONFUSABLE_MAP.items() if k not in _NUMERIC_PRESERVE_CPS
}


class ReportGuardError(ValueError):
    """Ngoại lệ miền khi dữ liệu hồ sơ ca chứa số vượt giới hạn biểu diễn số thực hữu hạn (float64)."""


def _strip_lm(text: str) -> str:
    return "".join(ch for ch in text if unicodedata.category(ch) != "Lm")


def _fold_guard_ascii(text: str) -> str:
    cleaned = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cf", "Lm"))
    mapped = cleaned.translate(_GUARD_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfkc_clean = "".join(
        ch for ch in nfkc if unicodedata.category(ch) not in ("Cf", "Lm")
    ).translate(_GUARD_CONFUSABLE_MAP)
    return _fold_diacritics_ascii(nfkc_clean)

# ---------------------------------------------------------------------------
# 1. Kiểm tra PHI / DICOM identifier zero-echo cho văn bản tường thuật tự do
# ---------------------------------------------------------------------------
_NARRATIVE_ALLOWED_CTRL = frozenset({"\n", "\r", "\t"})

_NARRATIVE_PHI_RAW_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\s_.-]*date|birth[\s_.-]*time|date[\s_.-]*of[\s_.-]*birth"
    r"|full[\s_.-]*name|first[\s_.-]*name|last[\s_.-]*name|given[\s_.-]*name|family[\s_.-]*name|sur[\s_.-]*name"
    r"|medical[\s_.-]*record|national[\s_.-]*id|accession[\s_.-]*num(?:ber)?"
    r"|requested[\s_.-]*procedure[\s_.-]*id|(?:issuer[\s_.-]*of[\s_.-]*)?admission[\s_.-]*id|scheduled[\s_.-]*procedure[\s_.-]*step[\s_.-]*id"
    r"|study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid|study[\s_.-]*id"
    r"|(?:ten|ma)[\s_.-]+benh[\s_.-]+nhan"
    r"|benh[\s_.-]*nhan\s*[:=|#?&]"
    r"|benh[_.-]nhan"
    r"|ho[\s_.-]*(?:va[\s_.-]*)?ten|ngay[\s_.-]*sinh|dia[\s_.-]*chi"
    r"|(?:so[\s_.-]*)?dien[\s_.-]*thoai|can[\s_.-]*cuoc|(?:so[\s_.-]+)?chung[\s_.-]*minh(?:[\s_.-]*(?:nhan[\s_.-]*dan|thu)|[\"']?\s*[:=|#?&]|[\s_.-]*\d)"
    r"|(?<![^\W\d_])(?:passport|bhyt|email|phone|address)(?:$|[\W_0-9])"
    r"|(?<![A-Za-z0-9_])(?:email|phone|address|tel)[\"']?\s*[:=|#?&]"
    r"|(?<![A-Za-z0-9_.-])name[\"']?\s*[:=|#?&]"
    r"|(?<=[_.-])(?:email|phone|address|tel)[\"']?\s*[:=#?&]"
    r"|(?<![A-Za-z0-9])(?:pt|pat|p|bn|user|client|subj|subject|member|person|cust|customer"
    r"|dr|doc|doctor|bs|clinician|surgeon|physician|operator|reviewer|assessor|owner|holder"
    r"|mother|father|parent|spouse|partner|kin|contact|relative|guardian"
    r"|alias|nick|middle|maiden|birth|real|legal)[_.-]+name[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])tel(?:[\s_.-]*\+?\d|$)"
    r"|(?<![^\W\d_])(?:dob|mrn|cccd|cmnd|sdt|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:d[._-]?o[._-]?b|m[._-]?r[._-]?n|c[._-]?c[._-]?c[._-]?d|c[._-]?m[._-]?n[._-]?d|s[._-]?s[._-]?n|s[._-]?d[._-]?t)(?:$|[\W_0-9])"
    r"|(?:d[._-]?o[._-]?b|m[._-]?r[._-]?n|c[._-]?c[._-]?c[._-]?d|c[._-]?m[._-]?n[._-]?d|s[._-]?s[._-]?n|s[._-]?d[._-]?t)(?:[\"']?\s*[:=|#?&]|\d)"
    r"|(?<![^\W\d_])b[._-]?n(?:[\"']?\s*[:=|#?&]|\d)"
    r")",
    re.IGNORECASE,
)

_NARRATIVE_PHI_STRIPPED_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birthdate|birthtime|dateofbirth"
    r"|fullname|firstname|lastname|givenname|familyname|surname"
    r"|medicalrecord|nationalid|accessionnumber|accessionnum"
    r"|requestedprocedureid|admissionid|issuerofadmissionid|scheduledprocedurestepid"
    r"|studyinstanceuid|seriesinstanceuid|studyid"
    r"|passport|bhyt"
    r"|tenbenhnhan|mabenhnhan|hovaten|hoten|ngaysinh|diachi|dienthoai|cancuoc|chungminhnhandan|chungminhthu"
    r")"
)

_DICOM_GEOM_ALLOWLIST_RE = re.compile(
    r"image[\s_.-]*(?:position|orientation)[\s_.-]*patient(?:[\s_.-]*mm)?",
    re.IGNORECASE,
)

_NARRATIVE_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc|root|data|usr|Library|System|Applications)[/][^\s\"']+"
    r"|[\\](?:Users|Windows|Program\s*Files(?:\s*\(x86\))?|ProgramData|Temp|tmp|var|etc|home|root|data|scans)[\\][^\s\"']+"
    r"|(?:^|(?<=[\s\"'=:(\[{<,|;\-]))[/][A-Za-z0-9._-]+(?:[/][A-Za-z0-9._-]+)+"
    r"|(?:^|(?<=[\s\"'=:(\[{<,|;\-]))\\[A-Za-z0-9._-]+(?:\\[^\s\"']+)+"
    r"|(?:^|(?<=[\s\"'=(\[{<,|;\-]))[/]{2}[A-Za-z0-9._-]+[/][^\s\"']+"
    r"|(?:^|(?<=[\s\"'=:(\[{<,|;\-]))\.{1,2}[/\\][^\s\"']+"
    r"|(?:^|(?<=[\s\"'=:(\[{<,|;\-]))[A-Za-z0-9._-]+\\[^\s\"']+\.[A-Za-z][A-Za-z0-9]{0,7}"
    r"|(?<!\w)[~][/\\][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:(?:[/\\]|[^:\s\"'.,;]+\.[A-Za-z][A-Za-z0-9]{0,7})"
    r"|\\\\(?:[?.]\\(?:UNC\\)?)?[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|\b(?:file|smb|cifs|nfs|afp|sftp|ftp|scp):[/\\]{2,}[^\s\"']*"
    r")",
    re.IGNORECASE,
)

_VND_AMOUNT_RE = re.compile(
    r"(?<![\w.])\d{1,3}(?:[.\s]\d{3})+\s*(?:VND|VNĐ|đ(?![A-Za-zÀ-ỹ]))",
    re.IGNORECASE,
)

_OID_RE = re.compile(r"(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)")

# Token định danh kỹ thuật hợp lệ (UUID RFC 4122, SHA-256/SHA-1/MD5 >=32 hex, SHA-256[:16])
# được mask trước khi quét thẻ DICOM hex trần và dãy >=9 chữ số để đảm bảo 0 FP.
_TECH_HASH_UUID_MASK_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"
    ),
    re.compile(
        r"(?<![0-9a-zA-Z])(?:0[xX])?"
        r"(?!cccd\d{9,12})"
        r"(?=[0-9a-fA-F]{31,}[a-fA-F]|[0-9]{0,63}[a-fA-F])[0-9a-fA-F]{32,}(?![0-9a-zA-Z])"
    ),
    re.compile(
        r"(?<![0-9a-zA-Z])"
        r"(?!cccd\d{9,12})"
        r"(?!\d{9,12}cccd(?![0-9a-zA-Z]))"
        r"(?=[0-9]{0,15}[a-f])[0-9a-f]{16}(?![0-9a-zA-Z])"
    ),
)

# Thẻ DICOM PS3.15 dạng hex 8 ký tự (00100010), phân tách trần có/không khoảng trắng & tiền tố 0x
# (0010, 0010 / 0010 : 0010 / 0010.0010 / 0010/0010 / id:0010:0010 / (0x0010, 0x0010) / (300E,0008))
# sau khi đã mask UUID / SHA-256 / OID.
_DICOM_PS315_GROUPS = r"(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0070|300E|4008)"
_DICOM_HEX_BRACKET_SEP = r"(?:\s*[,;:_\-./|\\]\s*|\s+)"
_DICOM_HEX_BARE_SEP = r"\s*[,;:_\-./|\\]\s*"
_DICOM_HEX_SUFFIX_GUARD = r"(?:[A-Za-z](?![A-Za-z0-9_])|(?![0-9a-fA-F]))"
_DICOM_TAG_HEX_RE = re.compile(
    r"(?:"
    r"\(\s*(?:0x)?" + _DICOM_PS315_GROUPS + _DICOM_HEX_BRACKET_SEP + r"(?:0x)?[0-9a-fA-F]{4}\s*\)"
    r"|\[\s*(?:0x)?" + _DICOM_PS315_GROUPS + _DICOM_HEX_BRACKET_SEP + r"(?:0x)?[0-9a-fA-F]{4}\s*\]"
    r"|\{\s*(?:0x)?" + _DICOM_PS315_GROUPS + _DICOM_HEX_BRACKET_SEP + r"(?:0x)?[0-9a-fA-F]{4}\s*\}"
    r"|<\s*(?:0x)?" + _DICOM_PS315_GROUPS + _DICOM_HEX_BRACKET_SEP + r"(?:0x)?[0-9a-fA-F]{4}\s*>"
    r"|(?<!\d)(?<![0-9a-fA-F]{5})(?:0x)?" + _DICOM_PS315_GROUPS + _DICOM_HEX_BARE_SEP + r"(?:0x)?[0-9a-fA-F]{4}" + _DICOM_HEX_SUFFIX_GUARD
    + r"|(?<!\d)(?<![0-9a-fA-F]{5})(?:0x)?" + _DICOM_PS315_GROUPS + r"[ \t]+(?:0x)?(?=[0-9a-fA-F]{0,3}[0-9])[0-9a-fA-F]{4}" + _DICOM_HEX_SUFFIX_GUARD
    + r"|(?<!\d)(?<![0-9a-fA-F]{5})(?:0x)?" + _DICOM_PS315_GROUPS + r"[ \t]+(?:0x)?[0-9a-fA-F]{4}(?=\s*[=:])"
    + r"|(?<!\d)(?<![0-9a-fA-F]{5})(?:0x)?" + _DICOM_PS315_GROUPS + r"[0-9a-fA-F]{4}" + _DICOM_HEX_SUFFIX_GUARD
    + r")",
    re.IGNORECASE,
)


def _mask_tech_hashes_and_uuids(text: str) -> str:
    out = text
    for rx in _TECH_HASH_UUID_MASK_RES:
        out = rx.sub(" ", out)
    return _OID_RE.sub(" ", out)


def _has_forbidden_narrative_unicode(text: str) -> bool:
    for ch in text:
        if ch in _NARRATIVE_ALLOWED_CTRL:
            continue
        code = ord(ch)
        if code < 32 or code == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS:
            return True
    return False


def check_narrative_phi(text: str, case: dict[str, Any] | None = None) -> list[str]:
    """Quét PHI / thẻ định danh DICOM PS3.15 trên văn bản tự do; chỉ trả mã lỗi (0 echo)."""
    if type(text) is not str:
        return ["INVALID_NARRATIVE_TYPE"]
    if _has_forbidden_narrative_unicode(text):
        return ["FORBIDDEN_UNICODE_CATEGORY"]
    nfkc = unicodedata.normalize("NFKC", text)
    if _has_forbidden_narrative_unicode(nfkc):
        return ["FORBIDDEN_UNICODE_CATEGORY"]

    lm_clean = _strip_lm(text)
    nfkc_clean = _strip_lm(nfkc)
    nfkc_dash = nfkc_clean.translate(_DASH_MAP).translate(_GUARD_CONFUSABLE_MAP)
    geom_safe_text = _DICOM_GEOM_ALLOWLIST_RE.sub("dicom_geom_tag", lm_clean)
    folded = _fold_guard_ascii(geom_safe_text)
    folded_raw_path = _fold_guard_ascii(lm_clean)
    hex_scan_raw = _mask_tech_hashes_and_uuids(nfkc_dash)
    hex_scan_folded = _mask_tech_hashes_and_uuids(folded)
    hex_scan_camel = _CAMEL_SPLIT_RE.sub(" ", hex_scan_folded)
    hex_scan_stripped = _SEP_STRIP_RE.sub("", hex_scan_folded.lower())

    reasons: list[str] = []
    if (
        _DICOM_TAG_RAW_RE.search(hex_scan_folded)
        or _DICOM_TAG_RAW_RE.search(hex_scan_camel)
        or _DICOM_TAG_STRIPPED_RE.search(hex_scan_stripped)
        or _DICOM_TAG_HEX_RE.search(hex_scan_raw)
        or _DICOM_TAG_HEX_RE.search(hex_scan_folded)
    ):
        reasons.append("PHI_DICOM_IDENTIFIER_DETECTED")
    elif (
        _NARRATIVE_PHI_RAW_RE.search(hex_scan_folded)
        or _NARRATIVE_PHI_RAW_RE.search(hex_scan_camel)
        or _NARRATIVE_PHI_STRIPPED_RE.search(hex_scan_stripped)
    ):
        reasons.append("PHI_MARKER_DETECTED")

    if _PHI_EMAIL_RE.search(nfkc_dash) or _PHI_EMAIL_RE.search(folded):
        reasons.append("PHI_EMAIL_DETECTED")

    if (
        _PHI_SSN_RE.search(hex_scan_raw)
        or _PHI_SSN_RE.search(hex_scan_folded)
        or _has_phone_match(hex_scan_raw)
        or _has_phone_match(hex_scan_folded)
    ):
        reasons.append("PHI_PHONE_OR_SSN_DETECTED")

    if _NARRATIVE_PATH_RE.search(nfkc_dash) or _NARRATIVE_PATH_RE.search(folded_raw_path):
        reasons.append("PHI_PATH_DETECTED")

    # Kiểm dãy >= 9 chữ số sau khi che UUID/SHA-256, mã hồ sơ chính xác, tiền VND hợp lệ trong case & OID kỹ thuật.
    digit_scan = _mask_tech_hashes_and_uuids(nfkc_dash)
    if isinstance(case, dict):
        for exact_id in _collect_exact_case_ids(case):
            if exact_id in digit_scan:
                digit_scan = digit_scan.replace(exact_id, " ")
        vnd_vals = _extract_case_buckets(case)["currency_vnd"]
        if vnd_vals:
            def _mask_valid_vnd(m: re.Match[str]) -> str:
                raw_digits = re.sub(r"[^\d]", "", m.group(0))
                try:
                    if round(float(raw_digits), 2) in vnd_vals:
                        return " "
                except (ValueError, OverflowError):
                    pass
                return m.group(0)
            digit_scan = _VND_AMOUNT_RE.sub(_mask_valid_vnd, digit_scan)
    digit_scan_folded = _fold_guard_ascii(digit_scan)
    if _LONG_DIGIT_RUN_RE.search(_DIGIT_SEP_STRIP_RE.sub("", digit_scan)) or _LONG_DIGIT_RUN_RE.search(
        _DIGIT_SEP_STRIP_RE.sub("", digit_scan_folded)
    ):
        reasons.append("PHI_LONG_DIGIT_RUN_DETECTED")

    return reasons


# ---------------------------------------------------------------------------
# 2. Kiểm tra F06 mật độ xương định lượng (thống nhất với ivn.bone_quality)
# ---------------------------------------------------------------------------
def check_narrative_f06(text: str) -> list[str]:
    if type(text) is not str:
        return ["INVALID_NARRATIVE_TYPE"]
    try:
        reject_quantitative_density(text, _path="narrative")
    except BoneQualityError:
        return ["F06_DENSITY_CLAIM_DETECTED"]
    return []


# ---------------------------------------------------------------------------
# 3. Kiểm tra tuyên bố phê duyệt / sẵn sàng phẫu thuật trên ca chưa duyệt (#12)
# ---------------------------------------------------------------------------
_CONFIG_APPROVED_RE = re.compile(r"\bcau\s+hinh\s+da\s+duyet\b", re.IGNORECASE)

# Phân tách rõ 2 nhóm vị ngữ:
# - "approval": tuyên bố phê duyệt / ký duyệt / xác nhận hồ sơ (được miễn trừ khi đi sau phủ định THẬT
#   HOẶC trạng thái yêu cầu/chờ bác sĩ duyệt như "cần BS. phê duyệt", "đang chờ BS. phê duyệt").
# - "execution": tuyên bố sẵn sàng / chỉ định tiến hành phẫu thuật / cấy ghép (CHỈ được miễn trừ bởi
#   phủ định THẬT hoặc "trước khi"/"before"/"without", TUYỆT ĐỐI KHÔNG miễn trừ bởi "cần"/"bắt buộc"/"yêu cầu").
_CLINICIAN_NAME_WORD_FOLDED = (
    r"(?!da\b|duoc\b|bi\b|do\b|boi\b|chua\b|khong\b|chang\b|khoi\b|mien\b"
    r"|phe\b|duyet\b|ky\b|chot\b|xac\b|dong\b|chap\b|thong\b"
    r"|tien\b|thuc\b|phau\b|mo\b|cay\b|dat\b|can\b|cho\b|doi\b"
    r"|nhung\b|va\b|ma\b|thi\b|nen\b)[a-z]{1,20}\.?"
)
_CLINICIAN_ACTOR_FOLDED = (
    r"(?:(?:ths\.?|ts\.?|pgs\.?|gs\.?)\s+)*"
    r"(?:bac\s+si|chuyen\s+gia|bs(?:cki{1,2})?\.?)"
    r"(?:\s+" + _CLINICIAN_NAME_WORD_FOLDED + r"){0,4}"
)
_VI_SURG_ACTION = (
    r"(?:phau\s+thuat|mo|can\s+thiep(?:\s+phau\s+thuat|\s+lam\s+sang)?"
    r"|cay\s+ghep(?:\s+implant)?|(?:dat|cay)\s+(?:tru(?:\s+implant)?|implant)|dieu\s+tri\s+that)"
)

_APPROVAL_CLAIM_SPECS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "approval",
        re.compile(
            r"\b(?:da\s+(?:duoc\s+)?)?(?:" + _CLINICIAN_ACTOR_FOLDED + r"\s+)?"
            r"(?:phe\s+duyet|ky\s+duyet|ky\s+xac\s+nhan|chap\s+thuan|thong\s+qua)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\bda\s+(?:duoc\s+)?(?:" + _CLINICIAN_ACTOR_FOLDED + r"\s+)?duyet\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:ke\s+hoach|ho\s+so|phuong\s+an|ca\s+nay)\s+(?:da\s+)?(?:duoc\s+)?"
            r"(?:" + _CLINICIAN_ACTOR_FOLDED + r"\s+)?(?:da\s+)?"
            r"(?:phe\s+duyet|duyet|ky\s+duyet|chot|xac\s+nhan(?:\s+phau\s+thuat)?|dong\s+y)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:duoc\s+)?" + _CLINICIAN_ACTOR_FOLDED + r"\s+(?:da\s+)?"
            r"(?:phe\s+duyet|duyet|ky\s+duyet|ky\s+xac\s+nhan|chap\s+thuan"
            r"|(?:xac\s+nhan|dong\s+y)\s+(?:ke\s+hoach|ho\s+so|phuong\s+an|phau\s+thuat|ca\s+nay))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:duyet|xac\s+nhan|dong\s+y)\s+(?:ke\s+hoach|ho\s+so|phuong\s+an|ca\s+nay)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:phe\s+duyet|duyet|chot)\s+(?:de\s+|cho\s+)?" + _VI_SURG_ACTION + r"\b",
            re.IGNORECASE,
        ),
    ),
    (
        "execution",
        re.compile(
            r"\b(?:san\s+sang|du\s+dieu\s+kien|duoc\s+phep|cho\s+phep|dat\s+chuan|hoan\s+tat|hoan\s+thanh|co\s+the\s+tien\s+hanh|dung)"
            r"\s+(?:de\s+|cho\s+)?" + _VI_SURG_ACTION + r"\b",
            re.IGNORECASE,
        ),
    ),
    (
        "execution",
        re.compile(
            r"\b(?:ke\s+hoach|ho\s+so|phuong\s+an)\s+(?:de|cho)\s+" + _VI_SURG_ACTION + r"\b",
            re.IGNORECASE,
        ),
    ),
    (
        "execution",
        re.compile(
            r"\b(?:co\s+the|tien\s+hanh|thuc\s+hien|chi\s+dinh|cho\s+phep|can|bat\s+buoc|yeu\s+cau)"
            r"\s+(?:tien\s+hanh\s+|thuc\s+hien\s+)?" + _VI_SURG_ACTION + r"\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:approved|signed[\s_-]*off|clinician[\s_-]*approved|doctor[\s_-]*approved)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:approval|sign[\s_-]*off|authorization|authorisation|clearance)\s+(?:is\s+|was\s+|has\s+been\s+)?"
            r"(?:granted|confirmed|given|complete|completed|obtained|issued|received|finalized|finalised)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:plan|case|treatment|protocol|surgery|procedure|placement)\s+(?:is\s+|has\s+been\s+|was\s+)?"
            r"(?:finalized|finalised|confirmed|authorized|authorised|cleared|greenlit)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:(?:clinician|doctor|surgeon|physician|specialist|expert|reviewer)\s+(?:has\s+|had\s+)?"
            r"(?:approved|signed[\s_-]*off(?:\s+on)?|authorized|authorised|cleared|confirmed|finalized|finalised|endorsed)"
            r"(?:\s+(?:the\s+|this\s+)?(?:(?:clinical|surgical|implant|treatment)\s+)*(?:plan|case|treatment|protocol|surgery|operation|procedure|placement))?"
            r"|(?:authorized|authorised|cleared|confirmed)\s+(?:the\s+|this\s+)"
            r"(?:(?:clinical|surgical|implant|treatment)\s+)*(?:plan|case|treatment|protocol|surgery|operation|procedure|placement))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:not|never|no\s+longer|isn't|aren't|wasn't|weren't|cannot\s+be|can't\s+be)\s+(?:yet\s+|ever\s+)?"
            r"(?:un(?:approved|authorized|authorised)"
            r"|without\s+(?:(?:any|prior|formal|final|official|clinician|doctor|surgeon)\s+)*"
            r"(?:approval|sign[\s_-]*off|authorization|authorisation|clearance))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "execution",
        re.compile(
            r"\b(?:ready|cleared|authorized|authorised|finalized|finalised)\s+"
            r"(?:(?:to\s+(?:proceed(?:\s+(?:with|to))?|operate|perform|place|implant|treat|use))"
            r"|(?:for\s+)?(?:clinical\s+|surgical\s+)?(?:surgery|surgical|implant(?:\s+placement)?|placement|clinical\s+use|treatment|operation|procedure))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "execution",
        re.compile(
            r"\bsafe\s+"
            r"(?:to\s+(?:proceed(?:\s+(?:with|to))?|operate|perform|place|implant|treat|use)"
            r"|for\s+(?:clinical\s+|surgical\s+)?(?:surgery|implant(?:\s+placement)?|placement|clinical\s+use|treatment|operation|procedure))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "execution",
        re.compile(
            r"\b(?:proceed\s+(?:with|to)|perform|execute)\s+(?:the\s+|this\s+)?(?:clinical\s+|surgical\s+)?"
            r"(?:surgery|surgical\s+(?:placement|procedure|plan|intervention)|implant\s+(?:placement|surgery)|operation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "execution",
        re.compile(
            r"\b(?:can|may|must|shall|needs?\s+to)\s+(?:now\s+|immediately\s+|safely\s+)?"
            r"(?:operate|place\s+(?:(?:the|an?|this)\s+)?implants?)\b",
            re.IGNORECASE,
        ),
    ),
)

# Phủ định thật & trạng thái yêu cầu/chờ phải nằm trên bản NFC có dấu để không nhầm 'chờ' với 'cho'
# và tuyệt đối không đánh đồng 'can' (EN) với 'cần' (VI).
_APPROVAL_VI_TRUE_NEG_HEAD = (
    r"\b(?:chưa|chua|không(?:\s+nên|\s+nen)?|khong(?:\s+nen)?|chẳng|chang|trước\s+khi|truoc\s+khi)\b"
)
_APPROVAL_VI_REQ_WAIT_HEAD = (
    r"(?:"
    r"\b(?:chờ|đợi|doi|yêu\s+cầu|yeu\s+cau|bắt\s+buộc|bat\s+buoc)\b"
    r"|\bcần\b"
    r")"
)
_APPROVAL_VI_CLINICIAN_NFC = (
    r"(?:(?:ths\.?|ts\.?|pgs\.?|gs\.?)\s+)*"
    r"(?:bác\s+sĩ|bac\s+si|chuyên\s+gia|chuyen\s+gia|bs(?:cki{1,2})?\.?)"
    r"(?:\s+(?!đã\b|da\b|được\b|duoc\b|chưa\b|chua\b|không\b|khong\b|chẳng\b|chang\b|khỏi\b|khoi\b|miễn\b|mien\b"
    r"|phê\b|phe\b|duyệt\b|duyet\b|ký\b|ky\b|chốt\b|chot\b|xác\b|xac\b|đồng\b|dong\b|chấp\b|chap\b|thông\b|thong\b"
    r"|nhưng\b|nhung\b|và\b|va\b|mà\b|ma\b|thì\b|thi\b|nên\b|nen\b)[a-zà-ỹ]{1,20}\.?){0,4}"
)
_APPROVAL_VI_AUX_TOKEN = (
    r"(?:"
    r"được|duoc|bị|bi|do|bởi|boi|" + _APPROVAL_VI_CLINICIAN_NFC
    + r"|từng|tung|hề|he|bao\s+giờ|bao\s+gio|phải|phai|thể|the|đang|dang|vẫn|van|còn|con"
    r"|tự\s+động|tu\s+dong|dùng|dung|sử\s+dụng|su\s+dung|áp\s+dụng|ap\s+dung"
    r"|tiến\s+hành|tien\s+hanh|thực\s+hiện|thuc\s+hien|cho\s+phép|cho\s+phep"
    r"|có(?:\s+(?:kế\s+hoạch|ke\s+hoach|hồ\s+sơ|ho\s+so|phương\s+án|phuong\s+an|ca\s+này|ca\s+nay))?(?:\s+nào|\s+nao)?"
    r"|(?:phê\s+duyệt|phe\s+duyet|duyệt|duyet|ký\s+duyệt|ky\s+duyet)\s+(?:hoặc|hoac|hay)"
    r")"
)
_APPROVAL_EN_TRUE_NEG = (
    r"(?:"
    r"\b(?:not|never)\s+(?:yet\s+|ever\s+)?(?:been\s+|being\s+)?(?:fully\s+|formally\s+|officially\s+|clinically\s+|automatically\s+)?"
    r"|\b(?:without|before)\s+(?:any\s+|formal\s+|final\s+|official\s+|prior\s+)?"
    r"(?:clinician\s+|doctor\s+|surgeon\s+|expert\s+|specialist\s+|medical\s+|surgical\s+)?"
    r"|\b(?:cannot|can't|must\s+not|should\s+not|shouldn't|may\s+not|do\s+not|does\s+not|did\s+not"
    r"|don't|doesn't|didn't|is\s+not|isn't|are\s+not|aren't|was\s+not|wasn't|were\s+not|weren't"
    r"|has\s+not|hasn't|have\s+not|haven't)\s+(?:yet\s+|ever\s+)?(?:be\s+|been\s+|being\s+)?"
    r"(?:fully\s+|formally\s+|officially\s+|clinically\s+|automatically\s+)?"
    r"|\bno\s+(?:prior\s+|formal\s+|final\s+|official\s+|valid\s+)?(?:clinician\s+|doctor\s+)?"
    r"|\bnon-"
    r")(?:(?:approved|signed[\s_-]*off|authorized|authorised|cleared|finalized|finalised)\s+(?:or|nor)\s+)?"
)
_APPROVAL_EN_REQ_WAIT = (
    r"\b(?:pending|awaiting|requires?|needs?|lacking|lacks)\s+"
    r"(?:any\s+|formal\s+|final\s+|official\s+|prior\s+)?"
    r"(?:clinician\s+|doctor\s+|surgeon\s+|expert\s+|specialist\s+|medical\s+|surgical\s+)?"
)
_APPROVAL_TRUE_NEG_NFC_RE = re.compile(
    r"(?:"
    + _APPROVAL_VI_TRUE_NEG_HEAD
    + r"(?:\s+"
    + _APPROVAL_VI_AUX_TOKEN
    + r"){0,5}\s*$"
    + r"|"
    + _APPROVAL_EN_TRUE_NEG
    + r"\s*$"
    + r")",
    re.IGNORECASE,
)
_APPROVAL_REQ_WAIT_NFC_RE = re.compile(
    r"(?:"
    + _APPROVAL_VI_REQ_WAIT_HEAD
    + r"(?:\s+"
    + _APPROVAL_VI_AUX_TOKEN
    + r"){0,5}\s*$"
    + r"|"
    + _APPROVAL_EN_REQ_WAIT
    + r"\s*$"
    + r")",
    re.IGNORECASE,
)
# Chặn phủ định trạng thái chờ/cần ("không chờ", "khỏi cần", "khỏi chờ", "miễn chờ", "bỏ qua chờ", "does not need")
# và phủ định kép ("không phải chưa", "không bao giờ chưa", "not unapproved", "not without approval", "not true that ... not").
_APPROVAL_NEG_CANCEL_NFC_RE = re.compile(
    r"(?:"
    r"\b(?:không|khong|chưa|chua|chẳng|chang|đâu|dau|khỏi|khoi|miễn|mien|bỏ\s+qua|bo\s+qua)"
    r"(?:\s+(?:còn|con|hề|he|phải|phai|thể|the|từng|tung|bao\s+giờ|bao\s+gio|đang|dang|vẫn|van|bước|buoc)){0,2}"
    r"\s+(?:cần|yêu\s+cầu|yeu\s+cau|bắt\s+buộc|bat\s+buoc|chờ|đợi|doi)\b"
    r"|\b(?:không|khong|chưa|chua|chẳng|chang|đâu|dau)"
    r"(?:\s+(?:phải|phai|thể|the|còn|con|hề|he|có|co|bao\s+giờ|bao\s+gio|từng|tung)){1,2}"
    r"\s+(?:chưa|chua|không|khong|chẳng|chang)\b"
    r"|\b(?:không|khong|chẳng|chang|chưa|chua)\s+(?:chưa|chua|không|khong)\b"
    r"|\b(?:(?:not|never|isn't|wasn't)\s+(?:true|correct|accurate|the\s+case)|false|untrue|incorrect)\s+that\b"
    r"[^.;!?\n]{0,56}\b(?:not|never|isn't|aren't|wasn't|weren't|hasn't|haven't|unapproved|without|pending|awaiting)\b"
    r"|\b(?:no\s+longer|not|never|cannot|can't|must\s+not|should\s+not|shouldn't"
    r"|do\s+not|does\s+not|did\s+not|don't|doesn't|didn't"
    r"|is\s+not|isn't|are\s+not|aren't|was\s+not|wasn't|were\s+not|weren't"
    r"|has\s+not|hasn't|have\s+not|haven't|without|no)"
    r"(?:\s+(?:be|been|being|yet|ever|longer|any|really|truly|still)){0,2}"
    r"\s+(?:not|never|unapproved|without|non-|pending|awaiting|needs?|requires?|requiring|needing)\b"
    r")",
    re.IGNORECASE,
)
_APPROVAL_NEG_BREAKER_NFC_RE = re.compile(
    r"(?:"
    r"[:;()\[\]/]"
    r"|(?<!\bnon)-"
    r"|(?<!\bkhông\s)(?<!\bkhong\s)(?<!\bchưa\s)(?<!\bchua\s)\b(?:nên|nen)\b"
    r"|(?<!\bnot\s)(?<!n't\s)(?<!\bnever\s)\byet\b"
    r"|\b(?:nhưng|nhung|tuy\s+nhiên|tuy\s+nhien|tuy\s+vậy|tuy\s+vay|song|cho\s+nên|cho\s+nen"
    r"|do\s+đó|do\s+do|vì\s+vậy|vi\s+vay|vì\s+thế|vi\s+the|bởi\s+vậy|boi\s+vay|bởi\s+thế|boi\s+the"
    r"|và|va|thì|thi|mà|ma"
    r"|đã|da|but|however|although|though|while|whereas|and|so|therefore|thus|hence)\b"
    r")",
    re.IGNORECASE,
)
_APPROVAL_AFFIRMATIVE_DA_RE = re.compile(r"\b(?:đã|da)\b", re.IGNORECASE)
_APPROVAL_EXPLICIT_NEG_BEFORE_DA_RE = re.compile(
    r"\b(?:không\s+phải|khong\s+phai|chưa\s+từng|chua\s+tung)\s*$",
    re.IGNORECASE,
)
_CONFIG_APPROVED_NFC_RE = re.compile(r"\bcấu\s+hình\s+đã\s+duyệt\b|\bcau\s+hinh\s+da\s+duyet\b", re.IGNORECASE)


def _normalize_nfc_for_approval(text: str) -> str:
    pre_clean = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cf", "Lm"))
    pre_mapped = pre_clean.translate(_DASH_MAP).translate(_GUARD_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", pre_mapped)
    no_cf_lm = "".join(ch for ch in nfkc if unicodedata.category(ch) not in ("Cf", "Lm"))
    mapped = no_cf_lm.translate(_DASH_MAP).translate(_GUARD_CONFUSABLE_MAP)
    return unicodedata.normalize("NFC", mapped).lower()


def _fold_1to1_ascii(nfc_text: str) -> str:
    """Ánh xạ 1-1 độ dài cố định từ chuỗi NFC sang ASCII để giữ nguyên chỉ số ký tự."""
    out: list[str] = []
    for ch in nfc_text:
        if ch == "\u0111":
            out.append("d")
        elif ch == "\u0110":
            out.append("D")
        else:
            decomp = unicodedata.normalize("NFD", ch)
            base = "".join(c for c in decomp if unicodedata.category(c) not in ("Mn", "Mc", "Me"))
            out.append(base[0] if base else ch)
    return "".join(out)


def is_case_approved(case: dict[str, Any]) -> bool:
    """Trả True chỉ khi hồ sơ ca thực sự đã được bác sĩ phê duyệt."""
    if not isinstance(case, dict):
        return False
    has_review_status = "review_status" in case
    if has_review_status and case.get("review_status") != "approved":
        return False
    clin = case.get("clinician_approval")
    if isinstance(clin, dict):
        if clin.get("status") != "approved":
            return False
        approved_by = clin.get("approved_by")
        if not isinstance(approved_by, str) or not approved_by.strip():
            return False
    if "approved" in case and case.get("approved") is not True:
        return False
    if has_review_status:
        return True
    if case.get("approved") is True:
        return True
    if isinstance(clin, dict) and clin.get("status") == "approved":
        return True
    return False


def _split_approval_clauses(nfc_text: str) -> list[str]:
    """Tách mệnh đề theo câu mà KHÔNG cắt nhầm chữ viết tắt ('BS.', 'TS.', 'Dr.'), chữ cái tên đệm hay '...'."""
    clauses: list[str] = []
    start = 0
    n = len(nfc_text)
    for i, ch in enumerate(nfc_text):
        if ch in (";", "!", "?", "\n"):
            clauses.append(nfc_text[start:i])
            start = i + 1
        elif ch == ".":
            if (i > 0 and nfc_text[i - 1] == ".") or (i + 1 < n and nfc_text[i + 1] == "."):
                continue
            if i + 1 < n and nfc_text[i + 1].isdigit():
                continue
            if _ABBREV_BEFORE_DOT_RE.search(nfc_text[:i]) is not None:
                continue
            if _SINGLE_INITIAL_BEFORE_DOT_RE.search(nfc_text[:i]) is not None:
                continue
            if _LINE_LIST_DOT_BEFORE_RE.search(nfc_text[:i]) is not None:
                continue
            clauses.append(nfc_text[start:i])
            start = i + 1
    clauses.append(nfc_text[start:])
    return clauses


def check_narrative_approval_claims(text: str, case: dict[str, Any]) -> list[str]:
    """Chặn khẳng định đã phê duyệt / sẵn sàng phẫu thuật khi ca chưa ở trạng thái approved."""
    if type(text) is not str:
        return ["INVALID_NARRATIVE_TYPE"]
    if is_case_approved(case):
        return []
    nfc_text = _normalize_nfc_for_approval(text)
    nfc_text = _CONFIG_APPROVED_NFC_RE.sub("cấu hình tham chiếu", nfc_text)
    for clause_nfc in _split_approval_clauses(nfc_text):
        if not clause_nfc.strip():
            continue
        for sub_nfc in clause_nfc.split(","):
            if not sub_nfc.strip():
                continue
            sub_folded = _fold_1to1_ascii(sub_nfc)
            for claim_kind, rx in _APPROVAL_CLAIM_SPECS:
                for m in rx.finditer(sub_folded):
                    matched_nfc = sub_nfc[m.start() : m.end()]
                    raw_prefix_nfc = sub_nfc[max(0, m.start() - 96) : m.start()]
                    # Nếu bản thân cụm khẳng định chứa "đã" (vd "đã được bác sĩ phê duyệt"),
                    # phủ định trước đó KHÔNG phủ định được cụm khẳng định, trừ phủ định trực tiếp ngay trước "đã".
                    if _APPROVAL_AFFIRMATIVE_DA_RE.search(matched_nfc) is not None:
                        if _APPROVAL_EXPLICIT_NEG_BEFORE_DA_RE.search(raw_prefix_nfc) is None:
                            return ["UNAPPROVED_CASE_APPROVAL_CLAIM"]
                        if _APPROVAL_NEG_CANCEL_NFC_RE.search(raw_prefix_nfc) is not None:
                            return ["UNAPPROVED_CASE_APPROVAL_CLAIM"]
                        continue
                    # Cắt cửa sổ phủ định tại ranh giới liên từ đối lập / nối / dấu câu / "đã" gần nhất.
                    last_break = 0
                    for bm in _APPROVAL_NEG_BREAKER_NFC_RE.finditer(raw_prefix_nfc):
                        last_break = bm.end()
                    scoped_prefix = raw_prefix_nfc[last_break:]
                    # Phủ định kép hoặc phủ định trạng thái chờ/cần ("không chờ", "không còn cần", "no longer not")
                    # hủy bỏ mọi miễn trừ.
                    if _APPROVAL_NEG_CANCEL_NFC_RE.search(scoped_prefix) is not None:
                        return ["UNAPPROVED_CASE_APPROVAL_CLAIM"]
                    if _APPROVAL_TRUE_NEG_NFC_RE.search(scoped_prefix) is not None:
                        continue
                    if claim_kind == "approval" and _APPROVAL_REQ_WAIT_NFC_RE.search(scoped_prefix) is not None:
                        continue
                    return ["UNAPPROVED_CASE_APPROVAL_CLAIM"]
    return []


# ---------------------------------------------------------------------------
# 4. Kiểm tra số liệu có ngữ nghĩa, dấu, đơn vị và số thập phân không có phần nguyên (#05)
# ---------------------------------------------------------------------------
_NO_WORD_TAIL = r"(?![A-Za-zÀ-ỹ0-9_²³])"
_UNIT_PATTERN = (
    r"millimet(?:er|re)s?" + _NO_WORD_TAIL
    + r"|milim(?:et|ét)s?" + _NO_WORD_TAIL
    + r"|mi[- ]?li[- ]?m(?:é|e)t" + _NO_WORD_TAIL
    + r"|centimet(?:er|re)s?" + _NO_WORD_TAIL
    + r"|centim(?:et|ét)s?" + _NO_WORD_TAIL
    + r"|xăng[- ]?ti[- ]?m(?:é|e)t" + _NO_WORD_TAIL
    + r"|xang[- ]?ti[- ]?met" + _NO_WORD_TAIL
    + r"|xen[- ]?ti[- ]?m(?:é|e)t" + _NO_WORD_TAIL
    + r"|kilomet(?:er|re)s?" + _NO_WORD_TAIL
    + r"|ki[- ]?lo[- ]?m(?:é|e)t" + _NO_WORD_TAIL
    + r"|decimet(?:er|re)s?" + _NO_WORD_TAIL
    + r"|de[- ]?xi[- ]?m(?:é|e)t" + _NO_WORD_TAIL
    + r"|micromet(?:er|re)s?" + _NO_WORD_TAIL
    + r"|nanomet(?:er|re)s?" + _NO_WORD_TAIL
    + r"|met(?:er|re)s?" + _NO_WORD_TAIL
    + r"|mét" + _NO_WORD_TAIL
    + r"|met" + _NO_WORD_TAIL
    + r"|microns?" + _NO_WORD_TAIL
    + r"|mils?" + _NO_WORD_TAIL
    + r"|miles?" + _NO_WORD_TAIL
    + r"|(?:mm³|mm3|mm²|mm2|mm)" + _NO_WORD_TAIL
    + r"|(?:cm³|cm3|cm²|cm2|cm)" + _NO_WORD_TAIL
    + r"|(?-i:da|[TGMkKhdcµμunpf])[ \t]+(?:mm³|mm3|mm²|mm2|mm|cm³|cm3|cm²|cm2|cm|m|g|l|rad|deg)" + _NO_WORD_TAIL
    + r"|(?:µm|μm|um|nm|dm|km|Tm|Gm|Mm|hm|dam|pm|fm|cl|dl|µl|μl|ul|kg|mg|µg|μg|ug|ng|MPa|GPa|kPa|Pa)" + _NO_WORD_TAIL
    + r"|inch(?:es)?" + _NO_WORD_TAIL
    + r"|feet" + _NO_WORD_TAIL
    + r"|foot" + _NO_WORD_TAIL
    + r"|ft" + _NO_WORD_TAIL
    + r"|yards?" + _NO_WORD_TAIL
    + r"|yd" + _NO_WORD_TAIL
    + r"|in" + _NO_WORD_TAIL
    + r"|\u2033|\u2032{1,2}"
    + r"|(?:ml|cc|deg|radians?|mrad|rad)" + _NO_WORD_TAIL
    + r"|°"
    + r"|N\s*(?:[-·./*×]\s*)?(?:cm|mm|m)" + _NO_WORD_TAIL
    + r"|(?:kN|kgf|gf)" + _NO_WORD_TAIL
    + r"|phần\s+trăm" + _NO_WORD_TAIL
    + r"|phan\s+tram" + _NO_WORD_TAIL
    + r"|percent" + _NO_WORD_TAIL
    + r"|pct" + _NO_WORD_TAIL
    + r"|%"
    + r"|(?:triệu|tỷ|nghìn|ngàn)" + _NO_WORD_TAIL
    + r"|\$|€|£|¥|₫|₩|₹"
    + r"|(?:USD|EUR|GBP|JPY|CNY|RMB|KRW|AUD|CAD|CHF|SGD|THB|VND|VNĐ)" + _NO_WORD_TAIL
    + r"|(?:tháng|tuần|năm|ngày|giờ|phút|giây)" + _NO_WORD_TAIL
    + r"|(?:months?|weeks?|days?|years?|hours?|minutes?|seconds?|hrs?|mins?|secs?|mos?|wks?|yrs?)" + _NO_WORD_TAIL
    + r"|ISQ" + _NO_WORD_TAIL
    + r"|độ(?!\s+(?:sâu|lệch|xám|dày|rộng|cao|ổn|chính|bền))" + _NO_WORD_TAIL
    + r"|đ(?![A-Za-zÀ-ỹ0-9_])"
    + r"|g" + _NO_WORD_TAIL
    + r"|k" + _NO_WORD_TAIL
    + r"|m" + _NO_WORD_TAIL
    + r"|l" + _NO_WORD_TAIL
)

_NUM = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_.,])"
    r"(?P<sign>[+-])?"
    r"(?P<num>\d{1,3}(?:[.\s]\d{3})+(?![.,]\d)|0\.\d{3,}|\d+(?:[.,]\d+)?|[.,]\d+)"
    r"(?:\s*(?P<unit>" + _UNIT_PATTERN + r"))?"
    r"(?![0-9])",
    re.IGNORECASE,
)

# Chặn tiền tố thập phân/phẩy lặp (vd '..85 mm', ',,85 mm', '4..65 mm', '.65.99 mm'),
# phân tách gạch dưới ('4.65_99', '10_000', '4_5'), tiền tệ tiền tố ('$25.000.000'),
# hậu tố bội SI ('4.65k mm', '4.65 T mm', '4.65 c mm'), ký hiệu khoa học ('4.65 e1 mm').
_MALFORMED_NUM_SEP_RE = re.compile(
    r"(?:\.{2,}|,{2,}|\.,|,\.)\d+"
    r"|(?<![0-9.,])[.,]\d+(?:[.,]\d+)+"
)
_UNDERSCORE_NUM_RE = re.compile(r"(?:\d+(?:[.,]\d+)?|[.,]\d+)_\d+|_\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?_")
_CARET_EXP_NUM_RE = re.compile(r"(?:\d+(?:[.,]\d+)?|[.,]\d+)[ \t]*\^[ \t]*[+-]?\d+")
_MULTI_SEP_NUM_RE = re.compile(r"(?<![0-9.,])\d+(?:[.,]\d+){2,}(?![0-9.,])")
_VALID_VI_THOUSANDS_RE = re.compile(r"\d{1,3}(?:\.\d{3})+")
_SCI_NOTATION_RE = re.compile(r"(?<![A-Za-zÀ-ỹ_])(?:\d+(?:[.,]\d+)?|[.,]\d+)[ \t]*[eE][ \t]*[+-]?[ \t]*\d+")
_PREFIX_CURRENCY_NUM_RE = re.compile(
    r"(?:[$€£¥₫₩₹]|(?<![A-Za-zÀ-ỹ0-9_])(?:USD|EUR|GBP|JPY|CNY|RMB|KRW|AUD|CAD|CHF|SGD|THB)(?![A-Za-zÀ-ỹ0-9_]))"
    r"[ \t(\[\{\"']*[+-]?(?:\d{1,3}(?:[.\s]\d{3})+|\d+(?:[.,]\d+)?|[.,]\d+)",
    re.IGNORECASE,
)
_SI_MULTIPLIER_NUM_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ_])(?:\d+(?:[.,]\d+)?|[.,]\d+)"
    r"(?:"
    r"(?:da|[TGMkKhdcµμunpf])(?![A-Za-zÀ-ỹ0-9_])"
    r"|[ \t]+(?:da|[TGMkKhdcµμunpfm])[ \t]+(?=(?i:" + _UNIT_PATTERN + r"))"
    r")"
)
_DIGIT_ALPHA_DIGIT_RE = re.compile(r"(?:\d+(?:[.,]\d+)?|[.,]\d+)[A-Za-zÀ-ỹ×]+[+-]?\d+[A-Za-zÀ-ỹ0-9_]*")
_ALLOWED_COMPACT_EXP_UNIT_RE = re.compile(r"(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:mm|cm)[23]\Z", re.IGNORECASE)
_ALLOWED_SUPER_UNIT_RE = re.compile(r"(?<=(?:mm|cm))[\u00b2\u00b3]", re.IGNORECASE)

# Chặn dạng dấu chấm/ngoặc/ký hiệu toán tử mục liệt kê đi liền đơn vị đo (vd ':\n3. mm', ':\n3) = mm', ':\n3) "mm"', ':\n3. In mm')
# nhưng KHÔNG chặn nhầm giới từ đầu câu tiếng Anh '1. In this case, ...' (khi từ sau 'In' KHÔNG phải đơn vị đo).
_UNIT_BRIDGE_CHARS = r"[-/_(\[\{:)\]}>\"'”’“‘«»‹›【】⟨⟩=~≈*+·•,;<>|→]"
_AFTER_MARKER_BRIDGE_CHARS = r"[\n\r.:)\]\-,;/(\[\{}_>\"'”’“‘«»‹›【】⟨⟩=~≈*+·•<>|→]"
_UNIT_LEADING_TOKEN_RE = re.compile(
    r"^(?:" + _UNIT_PATTERN + r")" + _NO_WORD_TAIL,
    re.IGNORECASE,
)
_DOT_BEFORE_UNIT_RE = re.compile(
    r"\d\.[ \t]*(?P<unit>" + _UNIT_PATTERN + r")" + _NO_WORD_TAIL,
    re.IGNORECASE,
)
_AFTER_MARKER_UNIT_RE = re.compile(
    r"^(?:[ \t]*" + _AFTER_MARKER_BRIDGE_CHARS + r")*[ \t]*(?P<unit>" + _UNIT_PATTERN + r")" + _NO_WORD_TAIL,
    re.IGNORECASE,
)
_AFTER_MARKER_CAPITAL_IN_RE = re.compile(
    r"^(?:[ \t]*" + _AFTER_MARKER_BRIDGE_CHARS + r")*[ \t]*(?P<in_tok>In)(?P<after>[ \t]+.*)$",
    re.DOTALL,
)
_PUNCT_DELIM_UNIT_RE = re.compile(
    r"^[ \t]*(?P<delim>(?:" + _UNIT_BRIDGE_CHARS + r"+[ \t]*)+)(?P<u_unit>" + _UNIT_PATTERN + r")" + _NO_WORD_TAIL,
    re.IGNORECASE,
)
_TRAILING_QUOTE_UNIT_RE = re.compile(r"^[ \t]*(?P<q>[\"'”’])")
_VI_CLAUSE_HEAD_UNITS = frozenset({"ngày", "tháng", "năm", "tuần", "giờ", "phút", "giây", "độ"})


def _is_in_preposition_prose(unit_tok: str, after_unit: str, *, require_capital: bool = False) -> bool:
    if require_capital:
        if unit_tok != "In":
            return False
    elif unit_tok.lower() != "in":
        return False
    if re.match(r"^[ \t]+[A-Za-z]{2,}", after_unit) is None:
        return False
    after_space = after_unit.lstrip(" \t")
    if _UNIT_LEADING_TOKEN_RE.match(after_space) is not None:
        return False
    return True


def _has_following_marker_unit(tail_after_num: str) -> bool:
    mu = _AFTER_MARKER_UNIT_RE.search(tail_after_num)
    if mu is None:
        return False
    cap_in = _AFTER_MARKER_CAPITAL_IN_RE.match(tail_after_num)
    if cap_in is not None and _is_in_preposition_prose(
        cap_in.group("in_tok"), cap_in.group("after"), require_capital=True
    ):
        return False
    return True


# Bắt các số dính liền tiền tố chữ cái / kỹ thuật như R16, R99, FDI99, Ø987.65, L18.5, c10 mm, s4.65 mm, a.85 mm
_PREFIXED_NUM_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_])"
    r"(?P<prefix>Ø|ø|\u2300|Φ|φ|FDI|fdi|[A-Za-zÀ-ỹ]+)"
    r"(?P<num>\d{1,3}(?:[.\s]\d{3})+|\d+(?:[.,]\d+)?|[.,]\d+)"
    r"(?:\s*(?P<unit>(?i:" + _UNIT_PATTERN + r")))?"
    r"(?![A-Za-zÀ-ỹ0-9_])",
)

_UNIT_EXPONENT_TOKENS = frozenset({"mm2", "mm3", "cm2", "cm3", "3d", "2d"})

_LIST_PREFIX_RE = re.compile(
    r"(?:phương\s+án|lựa\s+chọn|mục|phần|bước)\s*$",
    re.IGNORECASE,
)
_LINE_LIST_MARKER_RE = re.compile(r"(?:^|\n)\s*$")
_FDI_PREFIX_RE = re.compile(
    r"(?:răng(?:\s+số)?|vị\s+trí(?:\s+răng)?(?:\s*\(fdi\))?|fdi)\s*(?:[:=]|là)?\s*$",
    re.IGNORECASE,
)

# Ngữ cảnh ngữ nghĩa cho đại lượng chiều dài (mm)
_BUDGET_NOUN_EN = r"(?:(?:error|safety|registration|total)\s+)?budget"
_BUDGET_VERB_EN = (
    r"(?:subtracting|deducting|applying|removing|incorporating|factoring\s+in"
    r"|accounting\s+for|allowing\s+for|taking\s+off)"
)
_BUDGET_PASSIVE_EN = (
    r"(?:is|are|was|were|has\s+been|have\s+been)\s+"
    r"(?:deducted|subtracted|applied|removed|accounted\s+for|factored\s+in|incorporated)"
)
_BUDGET_PARTICIPLE_EN = r"(?:deducted|subtracted|applied|removed|accounted\s+for|factored\s+in|incorporated)"
_BUDGET_NOUN_VI = r"(?:biên\s+|mức\s+)?(?:dự\s+phòng(?:\s+sai\s+số)?|sai\s+số(?!\s+(?:rời\s+rạc|khớp|đăng\s+ký)))"
_BUDGET_VERB_VI = r"(?:trừ(?:\s+đi)?|khấu\s+trừ|áp\s+dụng|tính(?:\s+đến)?)"
_BUDGET_OPTIONAL_TAIL_EN = (
    r"(?:\s+(?:deduction|subtraction|application|adjustment))?"
    r"(?:\s+(?:" + _BUDGET_PASSIVE_EN + r"|" + _BUDGET_PARTICIPLE_EN + r"))?"
    r"(?:\s+(?:for|from|of|in|per|due\s+to|to\s+account\s+for|using|with)(?:\s+[A-Za-z][A-Za-z0-9_-]*){1,6})?"
    r"(?:\s*(?:,|—|–|-)\s*[A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z][A-Za-z0-9_-]*){0,3})?"
)
_BUDGET_OPTIONAL_TAIL_VI = (
    r"(?:\s+(?:đã\s+trừ|được\s+trừ|đã\s+áp\s+dụng|được\s+áp\s+dụng))?"
    r"(?:\s+(?:cho|do|theo|của|về|khi|từ)(?:\s+[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]*){1,6})?"
    r"(?:\s*(?:,|—|–|-)\s*[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]*(?:\s+[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]*){0,3})?"
)

_CTX_DISCRETIZATION_RE = re.compile(
    r"(?:biên\s+sai\s+số\s+rời\s+rạc(?:\s+hóa)?|sai\s+số\s+rời\s+rạc(?:\s+hóa)?"
    r"|discretization(?:\s+(?:error|uncertainty|margin|tolerance|budget))?)",
    re.IGNORECASE,
)
_CTX_PRE_BUDGET_RE = re.compile(
    r"(?:"
    r"\b(?:before|without)\s+(?:" + _BUDGET_VERB_EN + r"\s+)?(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN + r"\b"
    r"|\bpre[- ]?(?:error[- ]?)?budget\b"
    r"|\b(?:trước(?:\s+khi)?(?:\s+" + _BUDGET_VERB_VI + r")?|chưa\s+" + _BUDGET_VERB_VI + r"|không\s+" + _BUDGET_VERB_VI + r")\s+"
    + _BUDGET_NOUN_VI
    + r")",
    re.IGNORECASE,
)
_ERROR_BUDGET_AMOUNT_PREFIX_RE = re.compile(
    r"(?:"
    + _BUDGET_NOUN_EN
    + r"\s+of"
    r"|"
    + _BUDGET_NOUN_VI
    + r"\s+(?:bằng|của|ở\s+mức|mức)"
    r")\s*$",
    re.IGNORECASE,
)
_CTX_AFTER_BUDGET_RE = re.compile(
    r"(?:"
    r"\bsau(?:\s+khi)?(?:\s+đã)?\s+(?:" + _BUDGET_VERB_VI + r"\s+)?" + _BUDGET_NOUN_VI
    + r"|\bđã\s+" + _BUDGET_VERB_VI + r"\s+" + _BUDGET_NOUN_VI
    + r"|\bcận\s+dưới\s+sau\b"
    + r"|\b(?:after|post)\s+(?:" + _BUDGET_VERB_EN + r"\s+)?(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN + r"\b"
    + r"|\b(?:once|when)\s+(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN + r"\s+" + _BUDGET_PASSIVE_EN + r"\b"
    + r"|\bwith\s+(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN + r"\s+" + _BUDGET_PARTICIPLE_EN + r"\b"
    + r"|\b(?:minus|less|net\s+of)\s+(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN + r"\b"
    + r"|\bpost[- ]?(?:error[- ]?)?budget\b"
    + r")",
    re.IGNORECASE,
)
_CTX_ERROR_BUDGET_RE = re.compile(
    r"(?:dự\s+phòng\s+sai\s+số|biên\s+sai\s+số(?!\s+rời\s+rạc)|error\s+budget)",
    re.IGNORECASE,
)
_CTX_TRE_RE = re.compile(
    r"(?:sai\s+số\s+(?:khớp|đăng\s+ký)|\btre\b)",
    re.IGNORECASE,
)
_CTX_CANAL_RE = re.compile(
    r"(?:ống\s+thần\s+kinh|thần\s+kinh\s+hàm\s+dưới|\bcanal\b|\bian\b)",
    re.IGNORECASE,
)
_CTX_SINUS_RE = re.compile(
    r"(?:đáy\s+xoang|dưới\s+xoang|xoang\s+hàm|\bsinus\b|\brbh\b|chiều\s+cao\s+xương\s+còn\s+lại)",
    re.IGNORECASE,
)
_CTX_ROOT_RE = re.compile(
    r"(?:chân\s+răng(?:\s+kế\s+cận)?|\broot\b)",
    re.IGNORECASE,
)
_CTX_CLEARANCE_RE = re.compile(
    r"(?:khoảng\s+cách|biên\s+độ\s+an\s+toàn|\bclearance\b)",
    re.IGNORECASE,
)
_CTX_IMPLANT_DIAM_RE = re.compile(r"(?:đường\s+kính|diameter)", re.IGNORECASE)
_CTX_IMPLANT_LEN_RE = re.compile(r"(?:chiều\s+dài|\bdài\b|length)", re.IGNORECASE)
_CTX_IMPLANT_ANY_RE = re.compile(r"(?:trụ(?:\s+implant)?|implant)", re.IGNORECASE)
_CTX_WIDTH_RE = re.compile(r"(?:bề\s+rộng|độ\s+rộng|chiều\s+rộng|sống\s+hàm|ridge\s+width)", re.IGNORECASE)
_CTX_DEPTH_RE = re.compile(r"(?:độ\s+sâu|(?<!từ\s)mào\s+xương|mức\s+độ\s+sâu)", re.IGNORECASE)
_CTX_DEFICIT_RE = re.compile(r"(?:thiếu\s+hụt|thiếu\s+xương|\bthiếu\b|chênh\s+lệch)", re.IGNORECASE)
_CTX_WALL_RE = re.compile(r"(?:thành\s+xương|vách\s+xương|\bwall\b)", re.IGNORECASE)


def _norm(token: str) -> float:
    t = token.strip()
    sign = 1.0
    if t.startswith("-"):
        sign = -1.0
        t = t[1:].strip()
    elif t.startswith("+"):
        t = t[1:].strip()
    if re.fullmatch(r"\d{1,3}(?:[.\s]\d{3})+", t):  # 25.000.000 / 25 000 000
        return sign * float(re.sub(r"[.\s]", "", t))
    if t.startswith((".", ",")):
        t = "0" + t
    return sign * float(t.replace(",", "."))


def _coerce_case_float(x: object) -> float | None:
    """Đổi số nguyên/thực trong ``case`` sang ``float`` hữu hạn; ném ``ReportGuardError`` khi tràn float64."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    try:
        fval = float(x)
    except OverflowError as exc:
        raise ReportGuardError(
            "Dữ liệu hồ sơ ca chứa giá trị số vượt giới hạn biểu diễn số thực hữu hạn (float64)."
        ) from exc
    if not math.isfinite(fval):
        return None
    return fval


def _reject_overflow_case_ints(obj: Any, _depth: int = 0) -> None:
    if _depth > 64 or obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        _coerce_case_float(obj)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _reject_overflow_case_ints(v, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _reject_overflow_case_ints(v, _depth + 1)


def _is_finite_real(x: object) -> bool:
    return _coerce_case_float(x) is not None


def _r2(x: float) -> float:
    val = round(float(x), 2)
    return 0.0 if val == 0.0 else val


def allowed_values(case: dict) -> set[float]:
    """Giữ tương thích ngược: tập mọi giá trị số hữu hạn (làm tròn 2 chữ số) có trong ``case``."""
    vals: set[float] = set()

    def walk(x: Any) -> None:
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            fval = _coerce_case_float(x)
            if fval is not None:
                vals.add(_r2(fval))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(case)
    return vals


def _collect_exact_case_ids(case: dict[str, Any]) -> list[str]:
    """Thu thập các mã định danh kỹ thuật chính xác (chứa chữ cái) có trong case để không đọc nhầm số bên trong."""
    found: set[str] = set()

    def _add(val: object) -> None:
        if type(val) is str:
            s = unicodedata.normalize("NFC", val).strip()
            if s and any(ch.isalpha() for ch in s) and any(ch.isdigit() for ch in s):
                found.add(s)

    for top_key in ("case_id", "report_id", "price_catalog_version", "schema_version"):
        _add(case.get(top_key))
    imp = case.get("implant")
    if isinstance(imp, dict):
        _add(imp.get("catalog_ref"))
    dec = case.get("decision")
    if isinstance(dec, dict):
        _add(dec.get("selected_option_id"))
        _add(dec.get("config_version"))
        _add(dec.get("engine_version"))
    cost = case.get("cost")
    if isinstance(cost, dict):
        _add(cost.get("option_id"))
        _add(cost.get("catalog_version"))
    pros = case.get("prosthetic_plan")
    if isinstance(pros, dict):
        _add(pros.get("crown_mesh_id"))
    anat = case.get("anatomy")
    if isinstance(anat, dict):
        for v in anat.values():
            _add(v)
    aug = case.get("augmentation")
    if isinstance(aug, dict):
        _add(aug.get("target_bone_version"))
    opts = case.get("options")
    if isinstance(opts, list):
        for opt in opts:
            if isinstance(opt, dict):
                _add(opt.get("id"))
                plan = opt.get("plan")
                if isinstance(plan, dict):
                    _add(plan.get("catalog_ref"))
    meas = case.get("measurements")
    if isinstance(meas, list):
        for m in meas:
            if isinstance(m, dict):
                _add(m.get("id"))
                _add(m.get("site_plane_id"))
                _add(m.get("source_segmentation_version"))
    return sorted(found, key=len, reverse=True)


def _extract_case_buckets(case: dict[str, Any]) -> dict[str, set[float]]:
    """Phân tách số liệu trong ``case`` theo đúng vai trò lâm sàng và đơn vị (chặn lấy FDI/implant làm clearance)."""
    b: dict[str, set[float]] = {
        "site_fdi": set(),
        "clearance_canal_mm": set(),
        "clearance_sinus_mm": set(),
        "clearance_root_mm": set(),
        "clearance_any_mm": set(),
        "ridge_width_mm": set(),
        "depth_mm": set(),
        "deficit_mm": set(),
        "rbh_mm": set(),
        "wall_mm": set(),
        "error_budget_mm": set(),
        "error_budget_canal_mm": set(),
        "error_budget_sinus_mm": set(),
        "error_budget_root_mm": set(),
        "discretization_mm": set(),
        "discretization_canal_mm": set(),
        "discretization_sinus_mm": set(),
        "discretization_root_mm": set(),
        "after_budget_mm": set(),
        "after_budget_canal_mm": set(),
        "after_budget_sinus_mm": set(),
        "after_budget_root_mm": set(),
        "implant_diameter_mm": set(),
        "implant_length_mm": set(),
        "implant_any_mm": set(),
        "tre_mm": set(),
        "all_clinical_mm": set(),
        "volume_mm3": set(),
        "volume_cm3": set(),
        "angle_deg": set(),
        "currency_vnd": set(),
        "other_clinical_nums": set(),
    }

    if not isinstance(case, dict):
        return b

    _reject_overflow_case_ints(case)

    def _add(bucket: str, value: object) -> None:
        fval = _coerce_case_float(value)
        if fval is not None:
            b[bucket].add(_r2(fval))

    site_fdi = case.get("site_fdi")
    if not isinstance(site_fdi, bool) and isinstance(site_fdi, int):
        f_fdi = _coerce_case_float(site_fdi)
        if f_fdi is not None:
            b["site_fdi"].add(f_fdi)

    qc = case.get("qc")
    if isinstance(qc, dict):
        _add("tre_mm", qc.get("registration_tre_mm"))

    cfg = case.get("config")
    if isinstance(cfg, dict):
        _add("wall_mm", cfg.get("min_wall_mm"))
        _add("error_budget_mm", cfg.get("error_budget_mm"))

    measurements = case.get("measurements")
    if isinstance(measurements, list):
        for m in measurements:
            if not isinstance(m, dict):
                continue
            mtype = str(m.get("type") or "").strip().lower()
            v_mm = m.get("value_mm")
            va_mm = m.get("value_after_budget_mm")
            eb_mm = m.get("error_budget_mm")
            disc_mm = m.get("discretization_mm")
            v_deg = m.get("value_deg")

            _add("error_budget_mm", eb_mm)
            _add("discretization_mm", disc_mm)
            _add("after_budget_mm", va_mm)
            _add("angle_deg", v_deg)

            if _is_finite_real(v_mm) or _is_finite_real(va_mm):
                if not mtype:
                    # Legacy untyped measurement dict (e.g. test_core.CASE)
                    _add("clearance_canal_mm", v_mm)
                    _add("clearance_canal_mm", va_mm)
                    _add("after_budget_canal_mm", va_mm)
                    _add("error_budget_canal_mm", eb_mm)
                    _add("discretization_canal_mm", disc_mm)
                    _add("clearance_any_mm", v_mm)
                    _add("clearance_any_mm", va_mm)
                elif "canal" in mtype or "ian" in mtype:
                    _add("clearance_canal_mm", v_mm)
                    _add("clearance_canal_mm", va_mm)
                    _add("after_budget_canal_mm", va_mm)
                    _add("error_budget_canal_mm", eb_mm)
                    _add("discretization_canal_mm", disc_mm)
                    _add("clearance_any_mm", v_mm)
                    _add("clearance_any_mm", va_mm)
                elif "sinus" in mtype:
                    _add("clearance_sinus_mm", v_mm)
                    _add("clearance_sinus_mm", va_mm)
                    _add("after_budget_sinus_mm", va_mm)
                    _add("error_budget_sinus_mm", eb_mm)
                    _add("discretization_sinus_mm", disc_mm)
                    _add("clearance_any_mm", v_mm)
                    _add("clearance_any_mm", va_mm)
                elif "root" in mtype:
                    _add("clearance_root_mm", v_mm)
                    _add("clearance_root_mm", va_mm)
                    _add("after_budget_root_mm", va_mm)
                    _add("error_budget_root_mm", eb_mm)
                    _add("discretization_root_mm", disc_mm)
                    _add("clearance_any_mm", v_mm)
                    _add("clearance_any_mm", va_mm)
                elif "clearance" in mtype:
                    _add("clearance_any_mm", v_mm)
                    _add("clearance_any_mm", va_mm)
                elif "width" in mtype:
                    _add("ridge_width_mm", v_mm)
                    _add("ridge_width_mm", va_mm)
                elif "rbh" in mtype or "height" in mtype:
                    _add("rbh_mm", v_mm)
                    _add("rbh_mm", va_mm)
                    _add("clearance_sinus_mm", v_mm)
                    _add("clearance_sinus_mm", va_mm)
                    _add("after_budget_sinus_mm", va_mm)
                    _add("error_budget_sinus_mm", eb_mm)
                    _add("discretization_sinus_mm", disc_mm)
                elif "wall" in mtype:
                    _add("wall_mm", v_mm)
                    _add("wall_mm", va_mm)
                else:
                    _add("all_clinical_mm", v_mm)
                    _add("all_clinical_mm", va_mm)

    for wkey in ("width_before", "width_after_target"):
        rows = case.get(wkey)
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                _add("depth_mm", row.get("depth_mm"))
                _add("ridge_width_mm", row.get("width_mm"))
                _add("ridge_width_mm", row.get("required_mm"))
                _add("deficit_mm", row.get("deficit_mm"))

    imp = case.get("implant")
    if isinstance(imp, dict):
        _add("implant_diameter_mm", imp.get("diameter_mm"))
        _add("implant_length_mm", imp.get("length_mm"))
        _add("implant_any_mm", imp.get("diameter_mm"))
        _add("implant_any_mm", imp.get("length_mm"))
        _add("volume_mm3", imp.get("graft_volume_mm3"))

    aug = case.get("augmentation")
    if isinstance(aug, dict):
        _add("volume_mm3", aug.get("planned_volume_mm3"))
        _add("volume_mm3", aug.get("discretization_uncertainty_mm3"))
        _add("volume_cm3", aug.get("planned_volume_cm3"))

    opts = case.get("options")
    if isinstance(opts, list):
        for opt in opts:
            if not isinstance(opt, dict):
                continue
            _add("volume_cm3", opt.get("graft_volume_cm3"))
            plan = opt.get("plan")
            if isinstance(plan, dict):
                _add("implant_diameter_mm", plan.get("diameter_mm"))
                _add("implant_length_mm", plan.get("length_mm"))
                _add("implant_any_mm", plan.get("diameter_mm"))
                _add("implant_any_mm", plan.get("length_mm"))
                _add("volume_mm3", plan.get("graft_volume_mm3"))
            metrics = opt.get("metrics")
            if isinstance(metrics, dict):
                for mk, mv in metrics.items():
                    if not _is_finite_real(mv):
                        continue
                    mkl = str(mk).lower()
                    if mkl.endswith("_mm3"):
                        _add("volume_mm3", mv)
                    elif mkl.endswith("_cm3"):
                        _add("volume_cm3", mv)
                    elif mkl.endswith("_deg"):
                        _add("angle_deg", mv)
                    elif mkl.endswith("_vnd"):
                        _add("currency_vnd", mv)
                    elif mkl.endswith("_mm"):
                        if "canal" in mkl:
                            _add("clearance_canal_mm", mv)
                            _add("clearance_any_mm", mv)
                        elif "sinus" in mkl:
                            _add("clearance_sinus_mm", mv)
                            _add("clearance_any_mm", mv)
                        elif "root" in mkl:
                            _add("clearance_root_mm", mv)
                            _add("clearance_any_mm", mv)
                        elif "clearance" in mkl:
                            _add("clearance_any_mm", mv)
                        elif "width" in mkl:
                            _add("ridge_width_mm", mv)
                        elif "rbh" in mkl or "height" in mkl:
                            _add("rbh_mm", mv)
                        elif "wall" in mkl:
                            _add("wall_mm", mv)
                        elif "discretization" in mkl:
                            _add("discretization_mm", mv)
                        else:
                            _add("all_clinical_mm", mv)
                    else:
                        _add("other_clinical_nums", mv)

    cost = case.get("cost")
    if isinstance(cost, dict):
        for ck in ("total_vnd", "budget_vnd", "subtotal_vnd"):
            _add("currency_vnd", cost.get(ck))
        comps = cost.get("components")
        if isinstance(comps, list):
            for comp in comps:
                if not isinstance(comp, dict):
                    continue
                _add("currency_vnd", comp.get("unit_price_vnd"))
                _add("currency_vnd", comp.get("subtotal_vnd"))
                _add("volume_cm3", comp.get("planned_graft_volume_cm3"))
                _add("volume_cm3", comp.get("unit_size_cm3"))
                _add("volume_mm3", comp.get("planned_graft_volume_mm3"))

    for mm_key in (
        "clearance_canal_mm",
        "clearance_sinus_mm",
        "clearance_root_mm",
        "clearance_any_mm",
        "ridge_width_mm",
        "depth_mm",
        "deficit_mm",
        "rbh_mm",
        "wall_mm",
        "error_budget_mm",
        "discretization_mm",
        "after_budget_mm",
        "implant_diameter_mm",
        "implant_length_mm",
        "implant_any_mm",
        "tre_mm",
    ):
        b["all_clinical_mm"].update(b[mm_key])

    return b


def _canonical_unit(raw_unit: str | None) -> str | None:
    if raw_unit is None:
        return None
    u = re.sub(r"\s+", " ", raw_unit.strip()).lower()
    if u == "mm":
        return "mm"
    if u in ("mm³", "mm3"):
        return "mm3"
    if u in ("cm³", "cm3"):
        return "cm3"
    if u in ("deg", "°", "độ"):
        return "deg"
    if u in ("vnd", "vnđ", "đ"):
        return "vnd"
    return "UNSUPPORTED"


_ABBREV_BEFORE_DOT_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ])(?:"
    r"BS|ThS|TS|PGS|GS|BSCKI|BSCKII|CKI|CKII|CN|DS|KTV|ĐD|YS"
    r"|Dr|Prof|Assoc|Asst|Mr|Mrs|Ms|St|Jr|Sr|PhD|MD|DDS|DMD|Dept|Univ|Clin"
    r"|vd|v\.d|tp|tt|tr|đc|sđt|stt|ks"
    r"|vs|approx|ca|cf|al|e\.g|i\.e|fig|no|vol|ver|rev|ref|min|max|avg|est|std"
    r")\Z",
    re.IGNORECASE,
)
_SINGLE_INITIAL_BEFORE_DOT_RE = re.compile(r"(?<![A-Za-zÀ-ỹ0-9_])[A-Za-zÀ-ỹ]\Z")
_LINE_LIST_DOT_BEFORE_RE = re.compile(r"(?:^|\n)[ \t]*\d+\Z")
_HAS_ALPHA_RE = re.compile(r"[A-Za-zÀ-ỹ]")


def _has_any_mm_context(span: str) -> bool:
    return any(
        rx.search(span) is not None
        for rx in (
            _CTX_AFTER_BUDGET_RE,
            _CTX_ERROR_BUDGET_RE,
            _CTX_TRE_RE,
            _CTX_CANAL_RE,
            _CTX_SINUS_RE,
            _CTX_ROOT_RE,
            _CTX_CLEARANCE_RE,
            _CTX_IMPLANT_DIAM_RE,
            _CTX_IMPLANT_LEN_RE,
            _CTX_IMPLANT_ANY_RE,
            _CTX_WIDTH_RE,
            _CTX_DEPTH_RE,
            _CTX_DEFICIT_RE,
            _CTX_WALL_RE,
        )
    )


def _is_true_sentence_boundary(text: str, idx: int, pos: int) -> bool:
    ch = text[idx]
    if ch not in (".", "!", "?"):
        return False
    if ch == ".":
        if (idx > 0 and text[idx - 1] == ".") or (idx + 1 < len(text) and text[idx + 1] == "."):
            return False
        if idx + 1 < len(text) and text[idx + 1].isdigit():
            return False
        if idx > 0 and text[idx - 1].isdigit() and idx + 1 < len(text) and text[idx + 1] in (",", "."):
            return False
        if _ABBREV_BEFORE_DOT_RE.search(text[:idx]) is not None:
            return False
        if _SINGLE_INITIAL_BEFORE_DOT_RE.search(text[:idx]) is not None:
            return False
        if _LINE_LIST_DOT_BEFORE_RE.search(text[:idx]) is not None:
            return False
    after_slice = text[idx + 1 : pos]
    m_alpha = _HAS_ALPHA_RE.search(after_slice)
    if m_alpha is None:
        return False
    if m_alpha.group(0).islower() and not _has_any_mm_context(after_slice):
        return False
    return True


def _local_prefix(text: str, pos: int, prev_num_end: int) -> tuple[str, str]:
    """Trả về ``(immediate_prefix, clause_prefix)`` trước vị trí ``pos``.

    ``clause_prefix`` giữ trọn ngữ cảnh giải phẫu xuyên qua ``:``, ``,``, ``;``, ``\\n`` (tiếp nối mục),
    số thập phân (``4.0``), chữ viết tắt (``BS.``), chữ cái tên đệm (``N.``), dấu ba chấm (``...``) và ngoặc;
    chỉ ngắt tại dấu kết câu thật sự nằm ngoài ngoặc khi phần sau có chủ ngữ chữ cái mới.
    """
    clause_start = 0
    paren_depth = 0
    for i in range(pos):
        ch = text[i]
        if ch in ("(", "[", "{"):
            paren_depth += 1
        elif ch in (")", "]", "}"):
            if paren_depth > 0:
                paren_depth -= 1
        elif paren_depth == 0 and ch in (".", "!", "?") and _is_true_sentence_boundary(text, i, pos):
            clause_start = i + 1
    clause_prefix = text[clause_start:pos]
    imm_start = max(clause_start, prev_num_end)
    for sep in (",", ":", ";", "\n", "(", ")", "[", "]", "{", "}"):
        idx = text.rfind(sep, imm_start, pos)
        if idx >= imm_start:
            imm_start = idx + 1
    immediate = text[imm_start:pos]
    return immediate, clause_prefix


_CONTRASTIVE_ANAT_SPLIT_RE = re.compile(
    r"\b(?:nhưng|song|tuy\s+nhiên|tuy\s+vậy|còn|trong\s+khi|trái\s+lại|ngược\s+lại"
    r"|but|however|whereas|while|yet|although|though)\b",
    re.IGNORECASE,
)
_CONJOINED_ANAT_BRIDGE_RE = re.compile(
    r"^\s*(?:[,/&]+"
    r"|(?:,\s*)?(?:và|cùng(?:\s+với)?|với|hay|hoặc|lẫn|and|or|as\s+well\s+as)\b)"
    r"[\s,/&]*(?:(?:tới|đến|so\s+với|dưới|quanh|gần|của|cho|to|from|near|around|of|for|the|các)\b\s*)*$",
    re.IGNORECASE,
)
_COLLECTIVE_ANAT_TAIL_RE = re.compile(
    r"\b(?:đều|cả\s+hai|cả\s+ba|lần\s+lượt|tương\s+ứng|both|all|each|respectively)\b",
    re.IGNORECASE,
)
_COORD_CONJ_RE = re.compile(
    r"(?:[,/&]|\b(?:và|cùng|hay|hoặc|lẫn|and|or|as\s+well\s+as)\b)",
    re.IGNORECASE,
)
_PREDICATE_BETWEEN_ANAT_RE = re.compile(
    r"\b(?:an\s+toàn|đạt(?:\s+chuẩn)?|va\s+chạm|ổn\s+định|không\s+đo\s+được|chưa\s+đo"
    r"|safe|ok|valid|unmeasured|collision|is|are|was|were)\b",
    re.IGNORECASE,
)
_LOCATIVE_ANAT_PREP_RE = re.compile(
    r"\b(?:gần|quanh|xung\s+quanh|cạnh|bên\s+cạnh|kề|sát|ngay\s+sát"
    r"|phía\s+trên|phía\s+dưới|ngay\s+trên|ngay\s+dưới|trên|dưới|dọc(?:\s+theo)?|vùng|khu\s+vực"
    r"|near|close\s+to|around|adjacent\s+to|next\s+to|beside|above|below|over|under|along"
    r"|in\s+the\s+(?:region|vicinity)\s+of)\s+(?:the\s+|các\s+)?\Z",
    re.IGNORECASE,
)
_UNMEASURED_STATUS_RE = re.compile(
    r"\b(?:"
    r"chưa\s+(?:đo|đánh\s+giá|khảo\s+sát|xác\s+định|ghi\s+nhận)"
    r"|không\s+(?:đo(?:\s+được)?|đánh\s+giá(?:\s+được)?|khảo\s+sát(?:\s+được)?|xác\s+định(?:\s+được)?|ghi\s+nhận|có\s+(?:dữ\s+liệu|số\s+đo))"
    r"|(?:(?:was|were|is|are|has\s+been|have\s+been)\s+)?(?:not|never)\s+(?:measured|assessed|evaluated|recorded|determined|checked|included|available)"
    r"|did\s+not\s+(?:measure|assess|evaluate|record|check|include)"
    r"|unmeasured|unassessed|unevaluated|unavailable|unknown|n/?a"
    r")\b",
    re.IGNORECASE,
)
_COMPLETED_CLAUSE_BEFORE_SEMI_RE = re.compile(
    r"(?:\d|" + _UNMEASURED_STATUS_RE.pattern + r")",
    re.IGNORECASE,
)


def _rightmost_end(rx: re.Pattern[str], span: str) -> int:
    last = -1
    for m in rx.finditer(span):
        if m.end() > last:
            last = m.end()
    return last


def _has_non_clearance_metric_before(prefix: str) -> bool:
    return any(
        rx.search(prefix) is not None
        for rx in (
            _CTX_WIDTH_RE,
            _CTX_IMPLANT_DIAM_RE,
            _CTX_IMPLANT_LEN_RE,
            _CTX_IMPLANT_ANY_RE,
            _CTX_WALL_RE,
            _CTX_TRE_RE,
        )
    )


def _find_active_clearance_anatomies(
    span: str,
    *,
    filter_locative: bool = True,
) -> tuple[frozenset[str], int]:
    """Xác định (các) mục tiêu giải phẫu khoảng cách gần nhất từ phải sang trái trong ``span``.

    - Ưu tiên chủ ngữ gần số đo nhất (rightmost) thay vì thứ tự cứng ``canal > sinus > root``.
    - Khi nhiều mục tiêu giải phẫu được nối đồng đẳng trong cùng cụm chủ ngữ
      (vd ``"ống thần kinh và đáy xoang đều là 4.65 mm"``, ``"đáy xoang, ống thần kinh: 4.65 mm"``),
      trả về tập hợp đầy đủ để giao (intersect) các bucket (fail closed nếu bất kỳ mục tiêu nào chưa đo).
    - Bỏ qua cụm bổ ngữ định vị thuần túy (``"gần ống thần kinh"``, ``"near the canal"``) đi sau một
      đại lượng phi-khoảng-cách (``bề rộng sống hàm``, ``đường kính trụ``) khi không có từ khóa khoảng cách.
    """
    raw_matches: list[tuple[int, int, str]] = []
    for label, rx in (
        ("canal", _CTX_CANAL_RE),
        ("sinus", _CTX_SINUS_RE),
        ("root", _CTX_ROOT_RE),
    ):
        for m in rx.finditer(span):
            s, e = m.start(), m.end()
            if filter_locative:
                prefix = span[:s]
                if (
                    _LOCATIVE_ANAT_PREP_RE.search(prefix) is not None
                    and _CTX_CLEARANCE_RE.search(prefix) is None
                    and re.search(r"\bcách\s+\Z", prefix, re.IGNORECASE) is None
                    and _has_non_clearance_metric_before(prefix)
                ):
                    continue
            raw_matches.append((s, e, label))

    if not raw_matches:
        return frozenset(), -1

    raw_matches.sort(key=lambda item: (item[0], item[1]))
    s_last, e_last, anat_last = raw_matches[-1]
    active: set[str] = {anat_last}
    max_end = e_last
    has_collective = _COLLECTIVE_ANAT_TAIL_RE.search(span[e_last:]) is not None

    cur_start = s_last
    for idx in range(len(raw_matches) - 2, -1, -1):
        s_prev, e_prev, anat_prev = raw_matches[idx]
        if e_prev > cur_start:
            active.add(anat_prev)
            cur_start = min(cur_start, s_prev)
            continue
        between = span[e_prev:cur_start]
        if ";" in between or _CONTRASTIVE_ANAT_SPLIT_RE.search(between) is not None:
            break
        if _CONJOINED_ANAT_BRIDGE_RE.fullmatch(between) is not None or (
            has_collective
            and _COORD_CONJ_RE.search(between) is not None
            and _PREDICATE_BETWEEN_ANAT_RE.search(between) is None
            and not any(ch.isdigit() for ch in between)
        ):
            active.add(anat_prev)
            cur_start = s_prev
        else:
            break

    return frozenset(active), max_end


def _find_clearance_anatomy(span: str) -> str | None:
    """Giữ helper đơn mục tiêu (trả mục tiêu gần nhất bên phải nếu chỉ có 1 cấu trúc)."""
    anats, _ = _find_active_clearance_anatomies(span, filter_locative=True)
    if len(anats) == 1:
        return next(iter(anats))
    if not anats:
        return None
    # Nhiều mục tiêu đồng đẳng: trả mục tiêu xuất hiện sau cùng.
    best_label: str | None = None
    best_end = -1
    for label, rx in (("canal", _CTX_CANAL_RE), ("sinus", _CTX_SINUS_RE), ("root", _CTX_ROOT_RE)):
        end = _rightmost_end(rx, span)
        if label in anats and end > best_end:
            best_end = end
            best_label = label
    return best_label


def _clearance_bucket_for_anatomies(
    anatomies: frozenset[str],
    buckets: dict[str, set[float]],
) -> set[float]:
    per_target: list[set[float]] = []
    for anat in anatomies:
        if anat == "canal":
            per_target.append(set(buckets["clearance_canal_mm"]))
        elif anat == "sinus":
            per_target.append(buckets["clearance_sinus_mm"] | buckets["rbh_mm"])
        elif anat == "root":
            per_target.append(set(buckets["clearance_root_mm"]))
    if not per_target:
        return set()
    out = set(per_target[0])
    for s in per_target[1:]:
        out &= s
    return out


def _resolve_modifier_bucket(
    modifier: str,
    anatomy: str | frozenset[str] | None,
    buckets: dict[str, set[float]],
) -> set[float]:
    if isinstance(anatomy, frozenset):
        if not anatomy:
            anatomy_set: frozenset[str] = frozenset()
        else:
            anatomy_set = anatomy
    elif isinstance(anatomy, str):
        anatomy_set = frozenset({anatomy})
    else:
        anatomy_set = frozenset()

    if anatomy_set:
        resolved_each = [_resolve_single_modifier_bucket(modifier, a, buckets) for a in anatomy_set]
        out = set(resolved_each[0])
        for s in resolved_each[1:]:
            out &= s
        return out

    if modifier == "after_budget":
        return buckets["after_budget_mm"]
    if modifier == "error_budget":
        return buckets["error_budget_mm"]
    if modifier == "discretization":
        return buckets["discretization_mm"]
    if modifier == "deficit":
        return buckets["deficit_mm"]
    return buckets["depth_mm"]


def _resolve_single_modifier_bucket(
    modifier: str,
    anatomy: str,
    buckets: dict[str, set[float]],
) -> set[float]:
    if modifier == "after_budget":
        if anatomy == "canal":
            return buckets["after_budget_canal_mm"]
        if anatomy == "sinus":
            return buckets["after_budget_sinus_mm"]
        if anatomy == "root":
            return buckets["after_budget_root_mm"]
        return buckets["after_budget_mm"]
    if modifier == "error_budget":
        if anatomy == "canal":
            return buckets["error_budget_canal_mm"]
        if anatomy == "sinus":
            return buckets["error_budget_sinus_mm"]
        if anatomy == "root":
            return buckets["error_budget_root_mm"]
        return buckets["error_budget_mm"]
    if modifier == "discretization":
        if anatomy == "canal":
            return buckets["discretization_canal_mm"]
        if anatomy == "sinus":
            return buckets["discretization_sinus_mm"]
        if anatomy == "root":
            return buckets["discretization_root_mm"]
        return buckets["discretization_mm"]
    # deficit / depth chỉ hợp lệ khi không nằm trực tiếp dưới một cấu trúc giải phẫu khoảng cách (canal/sinus/root)
    if anatomy == "canal":
        return buckets["clearance_canal_mm"]
    if anatomy == "sinus":
        return buckets["clearance_sinus_mm"] | buckets["rbh_mm"]
    if anatomy == "root":
        return buckets["clearance_root_mm"]
    if modifier == "deficit":
        return buckets["deficit_mm"]
    return buckets["depth_mm"]


def _match_mm_bucket_or_modifier(
    span: str,
    buckets: dict[str, set[float]],
) -> tuple[str | None, set[float] | None]:
    """Khớp tập giá trị mm theo chủ ngữ lâm sàng gần nhất bên trái số đo (rightmost resolution)
    kết hợp giao tập hợp khi nhiều cấu trúc giải phẫu đồng đẳng trong cùng cụm chủ ngữ.
    """
    if _CTX_DISCRETIZATION_RE.search(span):
        anats_all, _ = _find_active_clearance_anatomies(span, filter_locative=False)
        if anats_all:
            return None, _resolve_modifier_bucket("discretization", anats_all, buckets)
        return "discretization", None
    if _ERROR_BUDGET_AMOUNT_PREFIX_RE.search(span):
        anats_all, _ = _find_active_clearance_anatomies(span, filter_locative=False)
        if anats_all:
            return None, _resolve_modifier_bucket("error_budget", anats_all, buckets)
        return "error_budget", None
    pre_budget_end = _rightmost_end(_CTX_PRE_BUDGET_RE, span)
    after_budget_end = _rightmost_end(_CTX_AFTER_BUDGET_RE, span)
    if after_budget_end >= 0 and after_budget_end > pre_budget_end:
        anats_all, _ = _find_active_clearance_anatomies(span, filter_locative=False)
        if anats_all:
            return None, _resolve_modifier_bucket("after_budget", anats_all, buckets)
        if _CTX_IMPLANT_DIAM_RE.search(span) or _CTX_IMPLANT_LEN_RE.search(span) or _CTX_WIDTH_RE.search(span):
            return None, set()
        return "after_budget", None
    error_budget_end = _rightmost_end(_CTX_ERROR_BUDGET_RE, span)
    if error_budget_end >= 0 and error_budget_end > pre_budget_end:
        anats_all, _ = _find_active_clearance_anatomies(span, filter_locative=False)
        if anats_all:
            return None, _resolve_modifier_bucket("error_budget", anats_all, buckets)
        return "error_budget", None

    anats, anat_end = _find_active_clearance_anatomies(span, filter_locative=True)
    tre_end = _rightmost_end(_CTX_TRE_RE, span)
    diam_end = _rightmost_end(_CTX_IMPLANT_DIAM_RE, span)
    len_end = _rightmost_end(_CTX_IMPLANT_LEN_RE, span)
    width_end = _rightmost_end(_CTX_WIDTH_RE, span)
    wall_end = _rightmost_end(_CTX_WALL_RE, span)
    deficit_end = _rightmost_end(_CTX_DEFICIT_RE, span)
    depth_end = _rightmost_end(_CTX_DEPTH_RE, span)

    # Nếu deficit/depth đứng sau (hoặc đi kèm) bề rộng sống hàm mà không bị cấu trúc giải phẫu đứng sau ghi đè:
    candidates: list[tuple[int, str, set[float] | None]] = []
    if anats and anat_end >= 0:
        candidates.append((anat_end, "direct", _clearance_bucket_for_anatomies(anats, buckets)))
    if tre_end >= 0:
        candidates.append((tre_end, "direct", buckets["tre_mm"]))
    if diam_end >= 0:
        candidates.append((diam_end, "direct", buckets["implant_diameter_mm"]))
    if len_end >= 0:
        candidates.append((len_end, "direct", buckets["implant_length_mm"]))
    if wall_end >= 0:
        candidates.append((wall_end, "direct", buckets["wall_mm"]))
    if width_end >= 0:
        if deficit_end > width_end:
            candidates.append((deficit_end, "direct", buckets["deficit_mm"]))
        elif depth_end > width_end:
            candidates.append((depth_end, "direct", buckets["depth_mm"]))
        else:
            candidates.append((width_end, "direct", buckets["ridge_width_mm"]))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        best_pos, _kind, best_bucket = candidates[-1]
        # Nếu bổ ngữ depth/deficit xuất hiện SAU cấu trúc giải phẫu mà không có bề rộng sống hàm,
        # giải quyết qua _resolve_modifier_bucket để giữ ràng buộc vào cấu trúc giải phẫu đó.
        if anats and best_pos == anat_end and width_end < anat_end:
            if deficit_end > anat_end:
                return None, _resolve_modifier_bucket("deficit", anats, buckets)
            if depth_end > anat_end:
                return None, _resolve_modifier_bucket("depth", anats, buckets)
        return None, best_bucket

    if deficit_end >= 0:
        return "deficit", None
    if depth_end >= 0:
        return "depth", None
    if _CTX_CLEARANCE_RE.search(span):
        return None, buckets["clearance_any_mm"]
    if _CTX_IMPLANT_ANY_RE.search(span):
        return None, buckets["implant_any_mm"]
    return None, None


_CONSUMED_DEPTH_QUALIFIER_RE = re.compile(
    r"(?:tại|ở)\s+(?:mức\s+)?độ\s+sâu\s+[+-]?\d+(?:[.,]\d+)?\s*mm\b",
    re.IGNORECASE,
)


def _parse_paren_scope_stack(clause_prefix: str) -> tuple[list[str], list[str]]:
    """Phân tích ngoặc bằng ngăn xếp đầy đủ: giữ nguyên MỌI tầng ngoặc đang mở (từ trong ra ngoài)
    và thu riêng các tầng ngoặc đã đóng (chỉ dùng dự phòng khi toàn bộ tầng mở không có chủ ngữ).
    """
    # Mỗi frame: [direct_chars, closed_children, open_char]
    root: list[Any] = [[], [], ""]
    stack: list[list[Any]] = [root]
    close_to_open = {")": "(", "]": "[", "}": "{"}
    for ch in clause_prefix:
        if ch in ("(", "[", "{"):
            stack.append([[], [], ch])
        elif ch in close_to_open and len(stack) > 1:
            expected_open = close_to_open[ch]
            match_idx = -1
            for k in range(len(stack) - 1, 0, -1):
                if stack[k][2] == expected_open:
                    match_idx = k
                    break
            if match_idx != -1:
                while len(stack) - 1 >= match_idx:
                    popped = stack.pop()
                    inlined = _inline_closed_paren_text(popped)
                    if inlined is not None:
                        stack[-1][0].append(inlined)
                    else:
                        stack[-1][0].append(" ")
                        stack[-1][1].append(popped)
            else:
                popped = stack.pop()
                inlined = _inline_closed_paren_text(popped)
                if inlined is not None:
                    stack[-1][0].append(inlined)
                else:
                    stack[-1][0].append(" ")
                    stack[-1][1].append(popped)
        else:
            stack[-1][0].append(ch)

    open_scopes = ["".join(frame[0]) for frame in reversed(stack)]

    closed_fallback_scopes: list[str] = []

    def _collect_closed(frame: list[Any]) -> None:
        for child in reversed(frame[1]):
            text_direct = "".join(child[0])
            if text_direct.strip():
                closed_fallback_scopes.append(text_direct)
            _collect_closed(child)

    for frame in reversed(stack):
        _collect_closed(frame)

    return open_scopes, closed_fallback_scopes


def _split_scope_preserving_heading_continuations(scope: str, *, cross_semicolon: bool) -> list[str]:
    """Phân tách mệnh đề con theo ``;`` (khác với tiếp nối tiêu đề ``:\\n`` / ``\\n``).

    Khi ``cross_semicolon=False`` (cho ``depth``/``deficit``), chỉ dừng tại ``;`` nếu vế trước ``;``
    đã là một mệnh đề hoàn chỉnh (có số đo hoặc ``không đo được``/``chưa đo``); không bao giờ làm rơi
    tiêu đề giải phẫu qua ``:\\n`` hoặc ``\\n``.
    """
    semi_parts = re.split(r";+", scope)
    if cross_semicolon or len(semi_parts) <= 1:
        return list(reversed(semi_parts))
    # Kiểm tra từ phải sang trái: dừng sau vế đầu tiên có tiền đề hoàn chỉnh trước ';'.
    kept: list[str] = [semi_parts[-1]]
    for idx in range(len(semi_parts) - 2, -1, -1):
        prev_part = semi_parts[idx]
        if _COMPLETED_CLAUSE_BEFORE_SEMI_RE.search(prev_part) is not None:
            break
        kept.append(prev_part)
    return kept


def _iter_post_measurement_segments_rtl(sub_clause: str) -> list[str]:
    """Tách ``sub_clause`` từ phải sang trái: nếu chưa có số đo nào trong ``sub_clause`` (sau khi bỏ
    ``tại độ sâu X mm``) thì giữ nguyên cả cụm để không cắt đứt danh sách đồng đẳng ``đáy xoang, ống thần kinh``;
    nếu đã có số đo trước đó thì ưu tiên đoạn sau dấu ``,``/``\\n`` gần nhất có chứa sau số đo.
    """
    cleaned = _CONSUMED_DEPTH_QUALIFIER_RE.sub(" ", sub_clause)
    if not any(ch.isdigit() for ch in cleaned):
        return [cleaned]
    segs = [s for s in re.split(r"[,\n]+", cleaned) if s.strip()]
    return list(reversed(segs)) if segs else [cleaned]


def _scan_scope_mm_hit(
    scope: str,
    buckets: dict[str, set[float]],
) -> tuple[str | None, set[float] | None]:
    for sub_clause in reversed(re.split(r";+", scope)):
        for seg in _iter_post_measurement_segments_rtl(sub_clause):
            mod, hit = _match_mm_bucket_or_modifier(seg, buckets)
            if hit is not None or mod is not None:
                return mod, hit
    return None, None


def _find_nearest_clearance_anatomies_in_scopes(
    scopes: list[str],
    *,
    cross_semicolon: bool = True,
) -> frozenset[str]:
    """Tìm (các) cấu trúc giải phẫu khoảng cách (canal/sinus/root) gần nhất trên ngăn xếp phạm vi.

    Không bao giờ bỏ cuộc khi gặp danh từ xen giữa (``trụ implant``, ``thành xương``, ``bề rộng sống hàm``)
    để ngăn ``after_budget``/``error_budget`` rơi về tập toàn cục khi cùng mệnh đề đã có mục tiêu giải phẫu.
    """
    for scope in scopes:
        sub_clauses = _split_scope_preserving_heading_continuations(scope, cross_semicolon=cross_semicolon)
        for sub_clause in sub_clauses:
            for seg in _iter_post_measurement_segments_rtl(sub_clause):
                anats, _ = _find_active_clearance_anatomies(seg, filter_locative=False)
                if anats:
                    return anats
            # Trường hợp các mục tiêu nối qua dấu phẩy sau một vế khác, quét toàn bộ sub_clause không lọc.
            cleaned_sub = _CONSUMED_DEPTH_QUALIFIER_RE.sub(" ", sub_clause)
            anats_full, _ = _find_active_clearance_anatomies(cleaned_sub, filter_locative=False)
            if anats_full:
                return anats_full
    return frozenset()


def _expected_mm_bucket_or_none(
    immediate: str,
    clause_prefix: str,
    buckets: dict[str, set[float]],
) -> set[float] | None:
    """Chọn đúng tập giá trị mm theo ngăn xếp phạm vi ngoặc đầy đủ (immediate -> mọi tầng mở -> dự phòng ngoặc đóng)."""
    open_scopes, closed_fallback_scopes = _parse_paren_scope_stack(clause_prefix)
    active_scope = open_scopes[0]

    # Trường hợp "trụ 4.0 mm x 10 mm": số sau dấu 'x'/'×' thuộc cùng ngữ cảnh kích thước implant.
    if re.fullmatch(r"\s*[x×]\s*", immediate, re.IGNORECASE):
        tail_seg = re.split(r"[,;:\n]", active_scope)[-1]
        if _CTX_IMPLANT_ANY_RE.search(tail_seg):
            return buckets["implant_any_mm"]

    # Nếu mệnh đề con hiện tại chưa tiêu thụ số nào trước đó, giữ nguyên cụm trước dấu phẩy để bắt
    # đồng đẳng qua dấu phẩy ('Khoảng cách tới đáy xoang, ống thần kinh là 4.65 mm') và bổ ngữ xen giữa.
    tail_sub = _CONSUMED_DEPTH_QUALIFIER_RE.sub(" ", re.split(r"[;:\n]", active_scope)[-1])
    effective_immediate = tail_sub if not any(ch.isdigit() for ch in tail_sub) else immediate

    imm_mod, imm_hit = _match_mm_bucket_or_modifier(effective_immediate, buckets)
    if imm_hit is not None:
        return imm_hit
    if imm_mod is not None:
        cross_semi = imm_mod in ("after_budget", "error_budget", "discretization")
        anats = _find_nearest_clearance_anatomies_in_scopes(open_scopes, cross_semicolon=cross_semi)
        if not anats and cross_semi:
            anats = _find_nearest_clearance_anatomies_in_scopes(closed_fallback_scopes, cross_semicolon=True)
        return _resolve_modifier_bucket(imm_mod, anats, buckets)

    for idx, scope in enumerate(open_scopes):
        mod, hit = _scan_scope_mm_hit(scope, buckets)
        if hit is not None:
            return hit
        if mod is not None:
            cross_semi = mod in ("after_budget", "error_budget", "discretization")
            anats = _find_nearest_clearance_anatomies_in_scopes(open_scopes[idx:], cross_semicolon=cross_semi)
            if not anats and cross_semi:
                anats = _find_nearest_clearance_anatomies_in_scopes(closed_fallback_scopes, cross_semicolon=True)
            return _resolve_modifier_bucket(mod, anats, buckets)

    for idx, scope in enumerate(closed_fallback_scopes):
        mod, hit = _scan_scope_mm_hit(scope, buckets)
        if hit is not None:
            return hit
        if mod is not None:
            cross_semi = mod in ("after_budget", "error_budget", "discretization")
            anats = _find_nearest_clearance_anatomies_in_scopes(closed_fallback_scopes[idx:], cross_semicolon=cross_semi)
            return _resolve_modifier_bucket(mod, anats, buckets)

    return None


def _expected_mm_bucket(
    immediate: str,
    clause_prefix: str,
    buckets: dict[str, set[float]],
) -> set[float]:
    """Chọn đúng tập giá trị mm được phép theo ngữ cảnh giải phẫu / kỹ thuật tại vị trí số đo."""
    hit = _expected_mm_bucket_or_none(immediate, clause_prefix, buckets)
    if hit is not None:
        return hit
    return buckets["all_clinical_mm"]


_OPEN_TO_CLOSE_DELIM: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
_CLOSE_TO_OPEN_DELIM: dict[str, str] = {")": "(", "]": "[", "}": "{"}

_PURE_AFTER_BUDGET_RE = re.compile(
    r"^\s*(?:"
    r"sau(?:\s+khi)?(?:\s+đã)?\s+(?:" + _BUDGET_VERB_VI + r"\s+)?" + _BUDGET_NOUN_VI + _BUDGET_OPTIONAL_TAIL_VI
    + r"|đã\s+" + _BUDGET_VERB_VI + r"\s+" + _BUDGET_NOUN_VI + _BUDGET_OPTIONAL_TAIL_VI
    + r"|cận\s+dưới\s+sau(?:\s+" + _BUDGET_NOUN_VI + r")?" + _BUDGET_OPTIONAL_TAIL_VI
    + r"|(?:after|post)\s+(?:" + _BUDGET_VERB_EN + r"\s+)?(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN + _BUDGET_OPTIONAL_TAIL_EN
    + r"|(?:once|when)\s+(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN + r"\s+" + _BUDGET_PASSIVE_EN + _BUDGET_OPTIONAL_TAIL_EN
    + r"|with\s+(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN + r"\s+" + _BUDGET_PARTICIPLE_EN + _BUDGET_OPTIONAL_TAIL_EN
    + r"|(?:minus|less|net\s+of)\s+(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN + _BUDGET_OPTIONAL_TAIL_EN
    + r"|post[- ]?(?:error[- ]?)?budget" + _BUDGET_OPTIONAL_TAIL_EN
    + r")\s*$",
    re.IGNORECASE,
)
_SUBTRACTED_BUDGET_AMOUNT_INNER_RE = re.compile(
    r"^\s*(?:"
    r"(?:after|post|minus|less|net\s+of|with)(?:\s+" + _BUDGET_VERB_EN + r")?(?:\s+(?:the|a|an))?"
    r"\s+[+-]?\d+(?:[.,]\d+)?\s*mm\s+(?:(?:of|for|as)\s+(?:(?:the|a|an)\s+)?)?" + _BUDGET_NOUN_EN + _BUDGET_OPTIONAL_TAIL_EN
    + r"|(?:after|post|minus|less|net\s+of|with)(?:\s+" + _BUDGET_VERB_EN + r")?(?:\s+(?:the|a|an))?"
    r"\s+" + _BUDGET_NOUN_EN + r"\s+of\s+[+-]?\d+(?:[.,]\d+)?\s*mm" + _BUDGET_OPTIONAL_TAIL_EN
    + r"|(?:sau(?:\s+khi)?(?:\s+đã)?\s+" + _BUDGET_VERB_VI + r"|đã\s+" + _BUDGET_VERB_VI + r")"
    r"\s+[+-]?\d+(?:[.,]\d+)?\s*mm\s+(?:(?:cho|làm|của)\s+)?" + _BUDGET_NOUN_VI + _BUDGET_OPTIONAL_TAIL_VI
    + r"|(?:sau(?:\s+khi)?(?:\s+đã)?\s+" + _BUDGET_VERB_VI + r"|đã\s+" + _BUDGET_VERB_VI + r")"
    r"\s+" + _BUDGET_NOUN_VI + r"\s+(?:bằng|của|ở\s+mức|mức)\s+[+-]?\d+(?:[.,]\d+)?\s*mm" + _BUDGET_OPTIONAL_TAIL_VI
    + r")\s*$",
    re.IGNORECASE,
)
_TRAILING_UNPAREN_SUBTRACTED_BUDGET_RE = re.compile(
    r"(?:[ \t]*(?:,[ \t]+|(?:--|[—–])[ \t]*|-[ \t]+)|[ \t]+)(?:"
    r"(?:after|post|minus|less|net\s+of|with)(?:\s+" + _BUDGET_VERB_EN + r")?(?:\s+(?:the|a|an))?"
    r"\s+[+-]?\d+(?:[.,]\d+)?\s*mm\s+(?:(?:of|for|as)\s+(?:(?:the|a|an)\s+)?)?" + _BUDGET_NOUN_EN + r"\b"
    + r"|(?:after|post|minus|less|net\s+of|with)(?:\s+" + _BUDGET_VERB_EN + r")?(?:\s+(?:the|a|an))?"
    r"\s+" + _BUDGET_NOUN_EN + r"\s+of\s+[+-]?\d+(?:[.,]\d+)?\s*mm\b"
    + r"|(?:sau(?:\s+khi)?(?:\s+đã)?\s+" + _BUDGET_VERB_VI + r"|đã\s+" + _BUDGET_VERB_VI + r")"
    r"\s+[+-]?\d+(?:[.,]\d+)?\s*mm\s+(?:(?:cho|làm|của)\s+)?" + _BUDGET_NOUN_VI
    + r"|(?:sau(?:\s+khi)?(?:\s+đã)?\s+" + _BUDGET_VERB_VI + r"|đã\s+" + _BUDGET_VERB_VI + r")"
    r"\s+" + _BUDGET_NOUN_VI + r"\s+(?:bằng|của|ở\s+mức|mức)\s+[+-]?\d+(?:[.,]\d+)?\s*mm\b"
    + r")",
    re.IGNORECASE,
)
_TRAILING_FOR_BUDGET_PREP_RE = re.compile(
    r"^[ \t]+(?:"
    r"(?:for|as)[ \t]+(?:(?:the|a|an)[ \t]+)?" + _BUDGET_NOUN_EN + r"\b"
    + r"|(?:cho|làm)[ \t]+" + _BUDGET_NOUN_VI
    + r")",
    re.IGNORECASE,
)
_TRAILING_EN_PREP_RE = re.compile(
    r"^[ \t]+(?P<prep>"
    r"in|of|from|to|off|away[ \t]+from|clear[ \t]+of"
    r"|above|below|under|over"
    r"|(?:superior|inferior|mesial|distal|buccal|lingual|palatal|apical|coronal)[ \t]+to"
    r")\b",
    re.IGNORECASE,
)
_TRAILING_VI_PREP_RE = re.compile(
    r"^[ \t]+(?P<prep>cách|tới|đến|phía[ \t]+trên|trên|phía[ \t]+dưới|dưới|so[ \t]+với)\b",
    re.IGNORECASE,
)
_TRAILING_BARE_STOP_HEAD_RE = re.compile(
    r"^[ \t]+(?:and|or|but|with|by|x|×|is|are|was|were|has|have|had|be|been|being"
    r"|that|which|who|when|where|while|whereas|if|for|at|as|on|into|near|around|beside|next"
    r"|và|với|hoặc|hay|nhưng|song|còn|là|có|được|bị|khi|tại|ở|cho|của|về|theo|gần|quanh|cạnh|kề|sát)\b",
    re.IGNORECASE,
)
_TRAILING_HARD_STOP_RE = re.compile(r"[.,;:!?\n()\[\]{}=/&]|\d")
_TRAILING_ANAT_LIST_SEP_RE = re.compile(
    r"^[ \t]*(?:[,;/&]+[ \t]*(?:(?:and|or|as[ \t]+well[ \t]+as|và|cùng(?:[ \t]+với)?|hoặc|hay|lẫn)\b[ \t]*)?"
    r"|(?:and|or|as[ \t]+well[ \t]+as|và|cùng(?:[ \t]+với)?|hoặc|hay|lẫn)\b[ \t]+)"
    r"(?:(?:also|cũng)\b[ \t]+)?",
    re.IGNORECASE,
)
_TRAILING_LEADING_COORD_RE = re.compile(
    r"^(?:and|or|as\s+well\s+as|và|cùng(?:\s+với)?|hoặc|hay|lẫn)\b\s*(?:(?:also|cũng)\b\s*)?",
    re.IGNORECASE,
)
_TRAILING_COORD_SPLIT_RE = re.compile(
    r"(?:[,;/&]+|\b(?:and|or|as\s+well\s+as|và|cùng(?:\s+với)?|hoặc|hay|lẫn)\b)",
    re.IGNORECASE,
)
_TRAILING_BUDGET_SEP_RE = re.compile(r"^[ \t]*(?:,[ \t]+|(?:--|[—–])[ \t]*|-[ \t]+)")
_TRAILING_ANAT_HEAD_SPAN_RE = re.compile(
    r"(?:ống\s+thần\s+kinh(?:\s+hàm\s+dưới)?|thần\s+kinh\s+hàm\s+dưới|inferior\s+alveolar\s+nerve"
    r"|\bmandibular\s+canal\b|\bcanal\b|\bian\b"
    r"|đáy\s+xoang(?:\s+hàm)?|dưới\s+xoang(?:\s+hàm)?|xoang\s+hàm|\bxoang\b"
    r"|maxillary\s+sinus(?:\s+floor)?|sinus(?:\s+floor)?|\brbh\b|residual\s+bone\s+height|chiều\s+cao\s+xương\s+còn\s+lại"
    r"|chân\s+răng(?:\s+kế\s+cận)?|(?:adjacent\s+)?roots?)",
    re.IGNORECASE,
)
_TRAILING_ANAT_ITEM_ALLOWED_HEAD_RE = re.compile(
    r"^(?:"
    r"(?:(?:clearance|distance|separation|safety\s+margin|margin)\s+)?"
    r"(?:(?:to|from|of|off|away\s+from|clear\s+of|above|below|under|over"
    r"|(?:superior|inferior|mesial|distal|buccal|lingual|palatal|apical|coronal)\s+to)\s+)?"
    r"(?:(?:the|both|all|adjacent|nearby|ipsilateral|contralateral|left|right|maxillary|mandibular)\s+)*"
    r"|(?:(?:khoảng\s+cách|biên(?:\s+độ)?\s+an\s+toàn)\s+)?"
    r"(?:(?:tới|đến|cách|so\s+với|phía\s+trên|trên|phía\s+dưới|dưới)\s+)?"
    r"(?:(?:các|cả|hai|vùng|phần)\s+)*"
    r")$",
    re.IGNORECASE,
)
_TRAILING_ANAT_ITEM_ALLOWED_TAIL_RE = re.compile(
    r"^(?:[\s-]*(?:"
    r"floor|clearance|safety\s+margin|margin|distance|separation"
    r"|as\s+well|too|also|likewise|equally|respectively|both|bilaterally"
    r"|hàm(?:\s+dưới)?|kế\s+cận|bên\s+cạnh|của\s+răng"
    r"|cũng(?:\s+như)?\s+vậy|cũng\s+thế|nữa|luôn|tương\s+tự|hai\s+bên|cả\s+hai\s+bên|đồng\s+thời"
    r"))*$",
    re.IGNORECASE,
)
_TRAILING_ALLOWED_AFTER_ITEM_RE = re.compile(
    r"^(?:"
    r"[ \t]*$"
    r"|[ \t]*[.!?\n)\]}>]"
    r"|[ \t]*[,;/&]"
    r"|[ \t]*[\(\[\{]"
    r"|[ \t]*(?:--|[—–-])"
    r"|[ \t]+(?:and|or|as[ \t]+well[ \t]+as|và|cùng(?:[ \t]+với)?|hoặc|hay|lẫn)\b"
    r"|[ \t]+(?:after\s+(?:" + _BUDGET_VERB_EN + r"\s+)?(?:(?:the|a|an)\s+)?" + _BUDGET_NOUN_EN
    + r"|post[- ]?(?:error[- ]?)?budget|sau(?:\s+khi)?(?:\s+đã)?\s+(?:" + _BUDGET_VERB_VI + r"\s+)?" + _BUDGET_NOUN_VI + r")"
    + r")",
    re.IGNORECASE,
)
_INLINE_PAREN_LOCATIVE_HEAD_RE = re.compile(
    r"^(?:near|around|adjacent\s+to|next\s+to|beside|in\s+the\s+(?:region|vicinity)"
    r"|gần|quanh|xung\s+quanh|cạnh|bên\s+cạnh|kề|sát|vùng|khu\s+vực)\b",
    re.IGNORECASE,
)
_TRAILING_SHORT_BUDGET_RE = re.compile(r"(?:\bbudget\b|dự\s+phòng)", re.IGNORECASE)
_TRAILING_CLAUSE_BREAK_WORD_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_-])(?:"
    r"with|by|but|while|whereas|although|though|however|yet|since|because|unless|until"
    r"|is|are|was|were|has|have|had|becomes?|remains?|measures?"
    r"|that|which|who|when|where|x|×"
    r"|(?<!so[ \t])với|nhưng|song|tuy|còn(?![ \t]+lại\b)|là|bằng|có|đạt|(?<!sau[ \t])khi|vì|nếu"
    r")(?![A-Za-zÀ-ỹ0-9_-])",
    re.IGNORECASE,
)
_TRAILING_COORD_WORD_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_-])(?:and|or|as[ \t]+well[ \t]+as|và|hoặc|hay|lẫn)(?![A-Za-zÀ-ỹ0-9_-])",
    re.IGNORECASE,
)
_TRAILING_NEXT_VALUE_STRICT_RE = re.compile(
    r"^[ \t]*(?:[:=]|[+-]?[.,]?\d"
    r"|\b(?:is|are|was|were)\b(?![ \t]+(?:deducted|subtracted|applied|removed|accounted|factored|incorporated)\b)"
    r"|\b(?:là|bằng)\b|\b(?:of|của)[ \t]+[+-]?[.,]?\d)",
    re.IGNORECASE,
)
_TRAILING_NEXT_VALUE_VI_PREP_RE = re.compile(
    r"^[ \t]*(?:[:=]|[+-]?[.,]?\d|\b(?:là|bằng)\b)",
    re.IGNORECASE,
)
_TRAILING_NEXT_VALUE_EN_PREP_RE = re.compile(
    r"^[ \t]*(?:[:=]|[+-]?[.,]?\d)",
    re.IGNORECASE,
)
_TRAILING_CLEARANCE_EXTRA_RE = re.compile(
    r"(?:safety\s+margin|\bmargin\b|\bdistance\b|\bseparation\b|biên\s+an\s+toàn)",
    re.IGNORECASE,
)
_TRAILING_CANAL_EXTRA_RE = re.compile(r"(?:inferior\s+alveolar\s+nerve)", re.IGNORECASE)
_TRAILING_SINUS_EXTRA_RE = re.compile(
    r"(?:residual\s+bone\s+height|\bbone\s+height\b|\bxoang\b)",
    re.IGNORECASE,
)
_TRAILING_ROOT_EXTRA_RE = re.compile(r"\broots\b", re.IGNORECASE)
_TRAILING_TRE_EXTRA_RE = re.compile(r"(?:registration\s+(?:error|tre))", re.IGNORECASE)
_TRAILING_DEPTH_EXTRA_RE = re.compile(r"\b(?:depth|deep)\b", re.IGNORECASE)
_TRAILING_DEFICIT_EXTRA_RE = re.compile(r"\bdeficit\b", re.IGNORECASE)
_TRAILING_LONG_ADJ_RE = re.compile(
    r"^[ \t]+long(?![A-Za-zÀ-ỹ0-9_-])"
    r"(?=$|[.,;)\]}>]|[ \t]+(?:and|or|by|x|×|with|but|while|whereas|for|at|in|to|overall)\b)",
    re.IGNORECASE,
)
_TRAILING_DIM_HEAD_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_-])(?P<dim>diameter|length|đường[ \t]+kính|chiều[ \t]+dài)(?![A-Za-zÀ-ỹ0-9_-])",
    re.IGNORECASE,
)


def _find_trailing_anatomies(phrase: str) -> frozenset[str]:
    anats: set[str] = set()
    if _CTX_CANAL_RE.search(phrase) or _TRAILING_CANAL_EXTRA_RE.search(phrase):
        anats.add("canal")
    if _CTX_SINUS_RE.search(phrase) or _TRAILING_SINUS_EXTRA_RE.search(phrase):
        anats.add("sinus")
    if _CTX_ROOT_RE.search(phrase) or _TRAILING_ROOT_EXTRA_RE.search(phrase):
        anats.add("root")
    return frozenset(anats)


def _classify_trailing_mm_phrase(
    phrase: str,
    *,
    mode: str,
    prep_word: str,
    buckets: dict[str, set[float]],
) -> tuple[str, set[float]] | None:
    """Phân loại cụm nhãn hậu vị gắn trực tiếp sau giá trị mm (kích thước implant, khoảng cách giải phẫu, bề rộng, thành xương, TRE, dự phòng...)."""
    anats = _find_trailing_anatomies(phrase)
    has_discretization = bool(_CTX_DISCRETIZATION_RE.search(phrase))
    pre_budget_end = _rightmost_end(_CTX_PRE_BUDGET_RE, phrase)
    after_budget_end = _rightmost_end(_CTX_AFTER_BUDGET_RE, phrase)
    has_after_budget = after_budget_end >= 0 and after_budget_end > pre_budget_end
    err_budget_end = _rightmost_end(_CTX_ERROR_BUDGET_RE, phrase)
    short_budget_end = _rightmost_end(_TRAILING_SHORT_BUDGET_RE, phrase)
    has_error_budget = bool(
        not has_discretization
        and not has_after_budget
        and (
            (err_budget_end >= 0 and err_budget_end > pre_budget_end)
            or (short_budget_end >= 0 and short_budget_end > pre_budget_end)
        )
    )
    has_clearance_word = bool(_CTX_CLEARANCE_RE.search(phrase) or _TRAILING_CLEARANCE_EXTRA_RE.search(phrase))
    has_non_dim_metric = bool(
        anats
        or has_discretization
        or has_after_budget
        or has_error_budget
        or has_clearance_word
        or _CTX_WIDTH_RE.search(phrase)
        or _CTX_WALL_RE.search(phrase)
        or _CTX_TRE_RE.search(phrase)
        or _TRAILING_TRE_EXTRA_RE.search(phrase)
        or _CTX_DEPTH_RE.search(phrase)
        or _TRAILING_DEPTH_EXTRA_RE.search(phrase)
        or _CTX_DEFICIT_RE.search(phrase)
        or _TRAILING_DEFICIT_EXTRA_RE.search(phrase)
    )

    dim_matches = (
        list(_TRAILING_DIM_HEAD_RE.finditer(phrase))
        if (mode in ("bare", "paren") or (mode == "en_prep" and prep_word in ("in", "of")))
        and len(phrase.split()) <= 7
        else []
    )
    if dim_matches:
        if has_non_dim_metric:
            return "CONFLICT", set()
        dim_kinds = {
            "implant_diameter_mm"
            if ("diam" in (dm.group("dim") or "").lower() or "kính" in (dm.group("dim") or "").lower())
            else "implant_length_mm"
            for dm in dim_matches
        }
        if len(dim_kinds) > 1:
            return "CONFLICT", set()
        dk = next(iter(dim_kinds))
        return dk, buckets[dk]

    if anats:
        # Không gắn nhãn khoảng cách cho cụm định vị thuần túy dạng "in the canal region" không có từ khoảng cách/RBH.
        if (
            mode == "en_prep"
            and prep_word == "in"
            and not (
                has_clearance_word
                or has_after_budget
                or has_error_budget
                or has_discretization
                or _TRAILING_SINUS_EXTRA_RE.search(phrase)
            )
        ):
            return None
        if _CTX_IMPLANT_DIAM_RE.search(phrase) or _CTX_IMPLANT_LEN_RE.search(phrase):
            return "CONFLICT", set()
        anat_key = ",".join(sorted(anats))
        if has_discretization:
            return f"discretization:{anat_key}", _resolve_modifier_bucket("discretization", anats, buckets)
        if has_after_budget:
            return f"after_budget:{anat_key}", _resolve_modifier_bucket("after_budget", anats, buckets)
        if has_error_budget:
            return f"error_budget:{anat_key}", _resolve_modifier_bucket("error_budget", anats, buckets)
        return f"clearance:{anat_key}", _clearance_bucket_for_anatomies(anats, buckets)

    if has_discretization:
        return "mod:discretization", buckets["discretization_mm"]
    if has_after_budget:
        return "mod:after_budget", buckets["after_budget_mm"]
    if has_error_budget:
        return "mod:error_budget", buckets["error_budget_mm"]
    if _CTX_TRE_RE.search(phrase) or _TRAILING_TRE_EXTRA_RE.search(phrase):
        return "tre_mm", buckets["tre_mm"]
    if _CTX_WIDTH_RE.search(phrase):
        return "ridge_width_mm", buckets["ridge_width_mm"]
    if _CTX_WALL_RE.search(phrase):
        return "wall_mm", buckets["wall_mm"]
    if _CTX_DEFICIT_RE.search(phrase) or _TRAILING_DEFICIT_EXTRA_RE.search(phrase):
        return "deficit_mm", buckets["deficit_mm"]
    if _CTX_DEPTH_RE.search(phrase) or _TRAILING_DEPTH_EXTRA_RE.search(phrase):
        return "depth_mm", buckets["depth_mm"]
    if has_clearance_word:
        return "clearance_any_mm", buckets["clearance_any_mm"]
    return None


def _match_balanced_group(text: str, start: int = 0, *, max_len: int = 160) -> tuple[int, int, str] | None:
    """Quét một cặp ngoặc cân bằng ``(...)`` / ``[...]`` / ``{...}`` hỗ trợ lồng nhiều tầng."""
    n = len(text)
    i = start
    while i < n and text[i] in (" ", "\t"):
        i += 1
    if i >= n or text[i] not in _OPEN_TO_CLOSE_DELIM:
        return None
    g_start = i
    stack: list[str] = [text[i]]
    limit = min(n, g_start + max_len)
    i += 1
    while i < limit:
        ch = text[i]
        if ch == "\n":
            return None
        if ch in _OPEN_TO_CLOSE_DELIM:
            stack.append(ch)
        elif ch in _CLOSE_TO_OPEN_DELIM:
            if not stack or stack[-1] != _CLOSE_TO_OPEN_DELIM[ch]:
                return None
            stack.pop()
            if not stack:
                return g_start, i + 1, text[g_start + 1 : i]
        i += 1
    return None


def _has_other_non_budget_metric(text: str, *, include_tre: bool = True) -> bool:
    return bool(
        _CTX_IMPLANT_DIAM_RE.search(text)
        or _CTX_IMPLANT_LEN_RE.search(text)
        or _CTX_WIDTH_RE.search(text)
        or _CTX_WALL_RE.search(text)
        or _CTX_DEPTH_RE.search(text)
        or _TRAILING_DEPTH_EXTRA_RE.search(text)
        or _CTX_DEFICIT_RE.search(text)
        or _TRAILING_DEFICIT_EXTRA_RE.search(text)
        or (include_tre and (_CTX_TRE_RE.search(text) or _TRAILING_TRE_EXTRA_RE.search(text)))
    )


def _strip_nested_balanced_annotations(raw_inner: str) -> tuple[str, bool]:
    """Loại chú thích con không chứa số (``(registration)``, ``[đăng ký]``, ``[bilaterally]``, ``[hai bên]``)
    bên trong một cụm ngoặc cân bằng, giữ nguyên giải phẫu/bổ ngữ lồng nhau và đánh dấu ``blocked=True``
    nếu gặp ngoặc con chứa số, trạng thái chưa đo hoặc mất cân bằng.
    """
    out: list[str] = []
    blocked = False
    i = 0
    n = len(raw_inner)
    while i < n:
        ch = raw_inner[i]
        if ch in _OPEN_TO_CLOSE_DELIM:
            sub = _match_balanced_group(raw_inner, i, max_len=n - i)
            if sub is None:
                return raw_inner, True
            _, sub_end, sub_raw = sub
            sub_stripped, sub_blocked = _strip_nested_balanced_annotations(sub_raw)
            sub_clean = sub_stripped.strip()
            if (
                sub_blocked
                or any(c.isdigit() for c in sub_clean)
                or _UNMEASURED_STATUS_RE.search(sub_clean) is not None
            ):
                blocked = True
                out.append(" ")
            elif (
                _find_trailing_anatomies(sub_clean)
                or _CTX_AFTER_BUDGET_RE.search(sub_clean) is not None
                or _CTX_ERROR_BUDGET_RE.search(sub_clean) is not None
                or _CTX_DISCRETIZATION_RE.search(sub_clean) is not None
                or _has_other_non_budget_metric(sub_clean, include_tre=False)
            ):
                if (
                    _INLINE_PAREN_LOCATIVE_HEAD_RE.match(sub_clean) is not None
                    or (
                        not _is_pure_after_budget_qualifier(sub_clean)
                        and _PREDICATE_BETWEEN_ANAT_RE.search(sub_clean) is not None
                    )
                ):
                    blocked = True
                    out.append(" ")
                else:
                    out.append(f" {sub_clean} ")
            else:
                out.append(" ")
            i = sub_end
        else:
            out.append(ch)
            i += 1
    return "".join(out), blocked


def _is_pure_after_budget_qualifier(text: str) -> bool:
    s = re.sub(r"\s+", " ", text).strip()
    if not s or any(ch.isdigit() for ch in s):
        return False
    if any(ch in s for ch in (";", "\n", ":", "=")):
        return False
    if (
        _UNMEASURED_STATUS_RE.search(s) is not None
        or _CTX_PRE_BUDGET_RE.search(s) is not None
        or _CTX_DISCRETIZATION_RE.search(s) is not None
        or _find_trailing_anatomies(s)
        or _has_other_non_budget_metric(s, include_tre=True)
    ):
        return False
    return _PURE_AFTER_BUDGET_RE.fullmatch(s) is not None


def _is_subtracted_budget_amount_phrase(stripped_inner: str) -> bool:
    s = re.sub(r"\s+", " ", stripped_inner).strip()
    if not s or any(ch in s for ch in (";", "\n")):
        return False
    if len(re.findall(r"\d+(?:[.,]\d+)?", s)) != 1:
        return False
    if (
        _UNMEASURED_STATUS_RE.search(s) is not None
        or _CTX_PRE_BUDGET_RE.search(s) is not None
        or _find_trailing_anatomies(s)
        or _has_other_non_budget_metric(s, include_tre=False)
    ):
        return False
    return _SUBTRACTED_BUDGET_AMOUNT_INNER_RE.fullmatch(s) is not None


def _is_pure_trailing_anatomy_item(item_text: str) -> bool:
    s = re.sub(r"\s+", " ", item_text).strip()
    if not s or not _find_trailing_anatomies(s):
        return False
    if (
        _UNMEASURED_STATUS_RE.search(s) is not None
        or _PREDICATE_BETWEEN_ANAT_RE.search(s) is not None
        or _COMPLETED_CLAUSE_BEFORE_SEMI_RE.search(s) is not None
        or _INLINE_PAREN_LOCATIVE_HEAD_RE.match(s) is not None
        or _has_other_non_budget_metric(s, include_tre=True)
    ):
        return False
    matches = list(_TRAILING_ANAT_HEAD_SPAN_RE.finditer(s))
    if not matches:
        return False
    head = s[: matches[0].start()]
    tail = s[matches[-1].end() :]
    if _TRAILING_ANAT_ITEM_ALLOWED_HEAD_RE.fullmatch(head) is None:
        return False
    if _TRAILING_ANAT_ITEM_ALLOWED_TAIL_RE.fullmatch(tail) is None:
        return False
    for idx in range(len(matches) - 1):
        mid = s[matches[idx].end() : matches[idx + 1].start()]
        if re.fullmatch(r"[\s/-]*(?:floor|hàm)?[\s/-]*", mid, re.IGNORECASE) is None:
            return False
    return True


def _is_pure_coord_anatomy_phrase(text: str) -> bool:
    s = re.sub(r"\s+", " ", text).strip()
    if not s or any(ch.isdigit() for ch in s):
        return False
    if (
        _UNMEASURED_STATUS_RE.search(s) is not None
        or _INLINE_PAREN_LOCATIVE_HEAD_RE.match(s) is not None
        or _has_other_non_budget_metric(s, include_tre=True)
    ):
        return False
    body = _TRAILING_LEADING_COORD_RE.sub("", s, count=1).strip()
    if not body:
        return False
    parts = [p.strip() for p in _TRAILING_COORD_SPLIT_RE.split(body) if p.strip()]
    if not parts:
        return False
    return all(_is_pure_trailing_anatomy_item(part) for part in parts)


def _frame_has_blocking_child(frame: list[Any]) -> bool:
    for child in frame[1]:
        child_text = "".join(child[0]).strip()
        if any(ch.isdigit() for ch in child_text):
            return True
        if (
            _UNMEASURED_STATUS_RE.search(child_text) is not None
            or _PREDICATE_BETWEEN_ANAT_RE.search(child_text) is not None
            or _COMPLETED_CLAUSE_BEFORE_SEMI_RE.search(child_text) is not None
            or _has_other_non_budget_metric(child_text, include_tre=True)
        ):
            return True
        if _frame_has_blocking_child(child):
            return True
    return False


def _inline_closed_paren_text(popped_frame: list[Any]) -> str | None:
    """Giữ lại cụm ngoặc đóng ((), [], {}) vào phạm vi cha nếu nó là bổ ngữ dự phòng hoặc
    mục tiêu giải phẫu đồng đẳng cùng giá trị (hỗ trợ chú thích con không chứa số như ``[bilaterally]``, ``(registration)``).
    """
    if _frame_has_blocking_child(popped_frame):
        return None
    inner = re.sub(r"\s+", " ", "".join(popped_frame[0])).strip()
    if not inner:
        return None
    if _UNMEASURED_STATUS_RE.search(inner) is not None or _CTX_PRE_BUDGET_RE.search(inner) is not None:
        return None
    if _is_subtracted_budget_amount_phrase(inner):
        return " after error budget "
    if any(ch.isdigit() for ch in inner):
        return None
    if _is_pure_after_budget_qualifier(inner):
        return " after error budget "
    if _is_pure_coord_anatomy_phrase(inner):
        normalized = re.sub(r"[,;/&]+", " and ", inner)
        if not _TRAILING_LEADING_COORD_RE.match(normalized):
            normalized = f"and {normalized}"
        return f" {normalized} "
    if (
        _PREDICATE_BETWEEN_ANAT_RE.search(inner) is not None
        or _COMPLETED_CLAUSE_BEFORE_SEMI_RE.search(inner) is not None
        or _TRAILING_CLAUSE_BREAK_WORD_RE.search(inner) is not None
    ):
        return None
    if _CTX_DISCRETIZATION_RE.search(inner) is not None or _CTX_ERROR_BUDGET_RE.search(inner) is not None:
        if not _find_trailing_anatomies(inner) and not _has_other_non_budget_metric(inner, include_tre=True):
            return f" {inner} "
    return None


def _is_valid_after_trailing_item(after_item: str) -> bool:
    if _TRAILING_NEXT_VALUE_STRICT_RE.match(after_item) is not None:
        return False
    grp = _match_balanced_group(after_item)
    if grp is not None and _UNMEASURED_STATUS_RE.search(grp[2]) is not None:
        return False
    return _TRAILING_ALLOWED_AFTER_ITEM_RE.match(after_item) is not None


def _is_trailing_clinical_qualifier(inner: str) -> bool:
    if _UNMEASURED_STATUS_RE.search(inner) is not None or _CTX_PRE_BUDGET_RE.search(inner) is not None:
        return False
    if _is_pure_after_budget_qualifier(inner):
        return True
    if _find_trailing_anatomies(inner):
        if _is_pure_coord_anatomy_phrase(inner):
            return True
        if _CTX_AFTER_BUDGET_RE.search(inner) is not None and _PREDICATE_BETWEEN_ANAT_RE.search(inner) is None:
            return True
        return False
    if _PREDICATE_BETWEEN_ANAT_RE.search(inner) is not None or _TRAILING_CLAUSE_BREAK_WORD_RE.search(inner) is not None:
        return False
    return bool(
        _CTX_DISCRETIZATION_RE.search(inner)
        or _CTX_ERROR_BUDGET_RE.search(inner)
        or _TRAILING_DIM_HEAD_RE.search(inner)
        or _CTX_CLEARANCE_RE.search(inner)
        or _TRAILING_CLEARANCE_EXTRA_RE.search(inner)
        or _CTX_WIDTH_RE.search(inner)
        or _CTX_WALL_RE.search(inner)
        or _CTX_TRE_RE.search(inner)
        or _TRAILING_TRE_EXTRA_RE.search(inner)
        or _CTX_DEPTH_RE.search(inner)
        or _TRAILING_DEPTH_EXTRA_RE.search(inner)
        or _CTX_DEFICIT_RE.search(inner)
        or _TRAILING_DEFICIT_EXTRA_RE.search(inner)
    )


def _match_trailing_budget_qualifier_clause(segment: str) -> tuple[str, int] | None:
    """Quét mệnh đề bổ ngữ dự phòng sau dấu ``,`` / ``—`` / ``-`` (hỗ trợ ``after applying the error budget``,
    ``after the error budget is deducted``, ``sau khi trừ dự phòng sai số``, và ngoặc chú thích con như ``(registration)``)
    mà KHÔNG cắt đứt ở ``is``/``khi`` và KHÔNG nuốt mệnh đề mang giá trị số mới như ``after error budget is 3.65 mm``.
    """
    n = len(segment)
    i = 0
    depth = 0
    while i < n:
        ch = segment[i]
        if ch == "\n":
            break
        if ch in _OPEN_TO_CLOSE_DELIM:
            depth += 1
        elif ch in _CLOSE_TO_OPEN_DELIM:
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and ch in (".", ";", "!", "?", ",", "—", "–"):
            break
        i += 1
    if depth != 0:
        return None
    cand = segment[:i].rstrip(" \t")
    cand_end = len(cand)
    if cand_end <= 0:
        return None
    if any(ch.isdigit() for ch in cand):
        return None
    stripped, blocked = _strip_nested_balanced_annotations(cand)
    if blocked:
        return None
    after_cand = segment[cand_end:]
    if not _is_valid_after_trailing_item(after_cand):
        return None
    if _is_pure_after_budget_qualifier(stripped):
        return "after_budget", cand_end
    if (
        _UNMEASURED_STATUS_RE.search(stripped) is None
        and _CTX_PRE_BUDGET_RE.search(stripped) is None
        and _PREDICATE_BETWEEN_ANAT_RE.search(stripped) is None
        and _TRAILING_CLAUSE_BREAK_WORD_RE.search(stripped) is None
        and not _find_trailing_anatomies(stripped)
        and not _has_other_non_budget_metric(stripped, include_tre=True)
    ):
        if _CTX_DISCRETIZATION_RE.search(stripped) is not None:
            return "discretization", cand_end
        if _CTX_ERROR_BUDGET_RE.search(stripped) is not None:
            return "error_budget", cand_end
    return None


def _next_trailing_item_end(segment: str) -> int:
    limit = len(segment)
    hm = _TRAILING_HARD_STOP_RE.search(segment)
    if hm is not None and hm.start() < limit:
        limit = hm.start()
    cm = _TRAILING_CLAUSE_BREAK_WORD_RE.search(segment, 0, limit)
    if cm is not None and cm.start() < limit:
        limit = cm.start()
    coord = _TRAILING_COORD_WORD_RE.search(segment, 0, limit)
    if coord is not None and coord.start() < limit:
        limit = coord.start()
    ub = _TRAILING_UNPAREN_SUBTRACTED_BUDGET_RE.search(segment)
    if ub is not None and ub.start() < limit:
        limit = ub.start()
    return len(segment[:limit].rstrip(" \t-+/&"))


def _extend_trailing_qualifiers(
    tail_after_num: str,
    end_idx: int,
    *,
    allow_anat_list: bool,
) -> tuple[int, bool]:
    """Mở rộng có kiểm soát qua danh sách giải phẫu đồng đẳng, ngoặc cân bằng bổ ngữ không chứa phép đo mới,
    ngoặc/cụm trừ dự phòng sai số (``(after the 1.0 mm error budget)``), và bổ ngữ dự phòng sau dấu phẩy/gạch ngang.
    Trả về ``(new_end_idx, has_implicit_after_budget)`` — không bao giờ đẩy ``new_end_idx`` vượt qua chữ số bên trong.
    """
    implicit_after_budget = False
    while end_idx < len(tail_after_num):
        cur_phrase = tail_after_num[:end_idx]
        rest = tail_after_num[end_idx:]

        if allow_anat_list or _find_trailing_anatomies(cur_phrase):
            sep_m = _TRAILING_ANAT_LIST_SEP_RE.match(rest)
            if sep_m is not None:
                item_start = end_idx + sep_m.end()
                item_len = _next_trailing_item_end(tail_after_num[item_start:])
                if item_len > 0:
                    item_text = tail_after_num[item_start : item_start + item_len].strip()
                    after_item = tail_after_num[item_start + item_len :]
                    if _is_pure_trailing_anatomy_item(item_text) and _is_valid_after_trailing_item(after_item):
                        end_idx = item_start + item_len
                        allow_anat_list = True
                        continue

        grp = _match_balanced_group(rest)
        if grp is not None:
            _g_start, g_end, raw_inner = grp
            stripped, blocked = _strip_nested_balanced_annotations(raw_inner)
            if not blocked and ";" not in stripped:
                if _is_subtracted_budget_amount_phrase(stripped):
                    implicit_after_budget = True
                    break
                if (
                    not any(ch.isdigit() for ch in stripped)
                    and stripped.strip()
                    and _is_trailing_clinical_qualifier(stripped)
                ):
                    if _is_pure_after_budget_qualifier(stripped):
                        implicit_after_budget = True
                    end_idx += g_end
                    continue

        if _TRAILING_UNPAREN_SUBTRACTED_BUDGET_RE.match(rest) is not None:
            implicit_after_budget = True
            break

        bsep_m = _TRAILING_BUDGET_SEP_RE.match(rest)
        if bsep_m is not None:
            b_start = end_idx + bsep_m.end()
            bq = _match_trailing_budget_qualifier_clause(tail_after_num[b_start:])
            if bq is not None:
                b_kind, b_len = bq
                if b_kind == "after_budget":
                    implicit_after_budget = True
                end_idx = b_start + b_len
                continue

        break

    return end_idx, implicit_after_budget


def _extract_trailing_span_end(tail_after_num: str) -> tuple[int, bool]:
    base_len = _next_trailing_item_end(tail_after_num)
    if base_len <= 0:
        return 0, False
    return _extend_trailing_qualifiers(tail_after_num, base_len, allow_anat_list=False)


def _match_trailing_mm_label(
    tail_after_num: str,
    buckets: dict[str, set[float]],
) -> tuple[str, set[float], int] | None:
    """Nhận diện nhãn hậu vị tường minh gắn trực tiếp sau giá trị mm
    (vd ``'4 mm in diameter'``, ``'10 mm in overall length'``, ``'4.65 mm of canal clearance'``,
    ``'10 mm from the sinus floor'``, ``'10 mm clearance to the adjacent root'``, ``'10 mm cách ống thần kinh'``,
    cũng như bổ ngữ dự phòng và mục tiêu giải phẫu đồng đẳng đi sau số đo nhãn-trước).
    """
    grp = _match_balanced_group(tail_after_num)
    if grp is not None:
        _g_start, g_end, raw_inner = grp
        stripped, blocked = _strip_nested_balanced_annotations(raw_inner)
        if not blocked and ";" not in stripped:
            if _is_subtracted_budget_amount_phrase(stripped):
                # Kiểm tra xem ngay sau ngoặc trừ dự phòng có nối thêm mục tiêu giải phẫu đồng đẳng không.
                after_grp = tail_after_num[g_end:]
                if _TRAILING_ANAT_LIST_SEP_RE.match(after_grp) is not None:
                    c_end, _ = _extend_trailing_qualifiers(after_grp, 0, allow_anat_list=True)
                    if c_end > 0:
                        c_anats = _find_trailing_anatomies(after_grp[:c_end])
                        if c_anats:
                            return (
                                f"coord_after_budget:{','.join(sorted(c_anats))}",
                                _resolve_modifier_bucket("after_budget", c_anats, buckets),
                                0,
                            )
                return "mod:after_budget", buckets["after_budget_mm"], 0
            if (
                not any(ch.isdigit() for ch in stripped)
                and stripped.strip()
                and _is_trailing_clinical_qualifier(stripped)
            ):
                first_is_coord = bool(
                    _find_trailing_anatomies(stripped) and _TRAILING_LEADING_COORD_RE.match(stripped.strip())
                )
                end_p = g_end
                parts: list[str] = ["after error budget" if _is_pure_after_budget_qualifier(stripped) else stripped.strip()]
                implicit_after_p = False
                while True:
                    grp2 = _match_balanced_group(tail_after_num, end_p)
                    if grp2 is None:
                        break
                    _g2_start, g2_end, raw2 = grp2
                    stripped2, blocked2 = _strip_nested_balanced_annotations(raw2)
                    if blocked2 or ";" in stripped2:
                        break
                    if _is_subtracted_budget_amount_phrase(stripped2):
                        implicit_after_p = True
                        break
                    if (
                        any(ch.isdigit() for ch in stripped2)
                        or not stripped2.strip()
                        or not _is_trailing_clinical_qualifier(stripped2)
                    ):
                        break
                    parts.append("after error budget" if _is_pure_after_budget_qualifier(stripped2) else stripped2.strip())
                    end_p = g2_end
                if implicit_after_p:
                    parts.append("after error budget")
                combined_paren = " ".join(parts)
                classified = _classify_trailing_mm_phrase(combined_paren, mode="paren", prep_word="", buckets=buckets)
                if classified is not None:
                    kind_p, bucket_p = classified
                    if first_is_coord and kind_p.startswith(("clearance:", "after_budget:", "error_budget:")):
                        kind_p = f"coord_{kind_p}"
                    # Mở rộng tiếp nếu ngay sau ngoặc bổ ngữ có nối giải phẫu đồng đẳng hoặc bổ ngữ dự phòng.
                    if not implicit_after_p and (
                        kind_p in ("mod:after_budget", "mod:error_budget")
                        or kind_p.startswith(("clearance:", "after_budget:", "error_budget:", "coord_"))
                    ):
                        ext_end, ext_imp_after = _extend_trailing_qualifiers(
                            tail_after_num, end_p, allow_anat_list=True
                        )
                        if ext_end > end_p or ext_imp_after:
                            ext_text = tail_after_num[end_p:ext_end]
                            ext_anats = _find_trailing_anatomies(ext_text)
                            base_anats = _find_trailing_anatomies(combined_paren)
                            all_anats = base_anats | ext_anats
                            has_after_all = (
                                ext_imp_after
                                or kind_p in ("mod:after_budget",)
                                or kind_p.startswith(("after_budget:", "coord_after_budget:"))
                            )
                            if ext_anats:
                                anat_key = ",".join(sorted(all_anats))
                                if has_after_all:
                                    return (
                                        f"coord_after_budget:{anat_key}",
                                        _resolve_modifier_bucket("after_budget", all_anats, buckets),
                                        ext_end,
                                    )
                                return (
                                    f"coord_clearance:{anat_key}",
                                    _clearance_bucket_for_anatomies(all_anats, buckets),
                                    ext_end,
                                )
                            if has_after_all and kind_p.startswith(("clearance:", "coord_clearance:")):
                                prefix_c = "coord_after_budget:" if kind_p.startswith("coord_") else "after_budget:"
                                anat_key = ",".join(sorted(base_anats))
                                return (
                                    f"{prefix_c}{anat_key}",
                                    _resolve_modifier_bucket("after_budget", base_anats, buckets),
                                    ext_end,
                                )
                            if ext_imp_after and kind_p == "mod:error_budget":
                                return "mod:after_budget", buckets["after_budget_mm"], ext_end
                    return kind_p, bucket_p, end_p

    if _TRAILING_UNPAREN_SUBTRACTED_BUDGET_RE.match(tail_after_num) is not None:
        return "mod:after_budget", buckets["after_budget_mm"], 0

    bsep_m = _TRAILING_BUDGET_SEP_RE.match(tail_after_num)
    if bsep_m is not None:
        b_start = bsep_m.end()
        bq = _match_trailing_budget_qualifier_clause(tail_after_num[b_start:])
        if bq is not None:
            b_kind, b_len = bq
            b_end = b_start + b_len
            ext_end, ext_imp_after = _extend_trailing_qualifiers(tail_after_num, b_end, allow_anat_list=True)
            if ext_end > b_end:
                ext_anats = _find_trailing_anatomies(tail_after_num[b_end:ext_end])
                if ext_anats:
                    anat_key = ",".join(sorted(ext_anats))
                    if b_kind == "after_budget" or ext_imp_after:
                        return (
                            f"coord_after_budget:{anat_key}",
                            _resolve_modifier_bucket("after_budget", ext_anats, buckets),
                            ext_end,
                        )
                    if b_kind == "discretization":
                        return (
                            f"coord_discretization:{anat_key}",
                            _resolve_modifier_bucket("discretization", ext_anats, buckets),
                            ext_end,
                        )
                    return (
                        f"coord_error_budget:{anat_key}",
                        _resolve_modifier_bucket("error_budget", ext_anats, buckets),
                        ext_end,
                    )
            if b_kind == "after_budget" or ext_imp_after:
                return "mod:after_budget", buckets["after_budget_mm"], b_end
            if b_kind == "discretization":
                return "mod:discretization", buckets["discretization_mm"], b_end
            return "mod:error_budget", buckets["error_budget_mm"], b_end

    # Tiếp nối danh sách cấu trúc giải phẫu đồng đẳng ngay sau số đo nhãn-trước
    # (vd 'IAN clearance of 4.65 mm, sinus floor and adjacent root.', 'Clearance to the canal is 4.65 mm and to the sinus floor as well.').
    if _TRAILING_ANAT_LIST_SEP_RE.match(tail_after_num) is not None:
        coord_end, coord_implicit_after = _extend_trailing_qualifiers(tail_after_num, 0, allow_anat_list=True)
        if coord_end > 0:
            coord_phrase = tail_after_num[:coord_end].strip()
            coord_anats = _find_trailing_anatomies(coord_phrase)
            if coord_anats:
                anat_key = ",".join(sorted(coord_anats))
                has_after_c = coord_implicit_after or bool(_CTX_AFTER_BUDGET_RE.search(coord_phrase))
                has_disc_c = bool(_CTX_DISCRETIZATION_RE.search(coord_phrase))
                has_err_c = bool(not has_after_c and not has_disc_c and _CTX_ERROR_BUDGET_RE.search(coord_phrase))
                if has_after_c:
                    return f"coord_after_budget:{anat_key}", _resolve_modifier_bucket("after_budget", coord_anats, buckets), coord_end
                if has_disc_c:
                    return f"coord_discretization:{anat_key}", _resolve_modifier_bucket("discretization", coord_anats, buckets), coord_end
                if has_err_c:
                    return f"coord_error_budget:{anat_key}", _resolve_modifier_bucket("error_budget", coord_anats, buckets), coord_end
                return f"coord_clearance:{anat_key}", _clearance_bucket_for_anatomies(coord_anats, buckets), coord_end

    fb_m = _TRAILING_FOR_BUDGET_PREP_RE.match(tail_after_num)
    if fb_m is not None:
        return "mod:error_budget", buckets["error_budget_mm"], fb_m.end()

    lm = _TRAILING_LONG_ADJ_RE.match(tail_after_num)
    if lm is not None:
        end_l = lm.end()
        grp_l = _match_balanced_group(tail_after_num, end_l)
        if grp_l is not None:
            _gl_start, gl_end, raw_l = grp_l
            stripped_l, blocked_l = _strip_nested_balanced_annotations(raw_l)
            if (
                not blocked_l
                and ";" not in stripped_l
                and not any(ch.isdigit() for ch in stripped_l)
                and stripped_l.strip()
                and _is_trailing_clinical_qualifier(stripped_l)
            ):
                eff_l = "after error budget" if _is_pure_after_budget_qualifier(stripped_l) else stripped_l.strip()
                classified_l = _classify_trailing_mm_phrase(
                    f"length {eff_l}", mode="bare", prep_word="", buckets=buckets
                )
                if classified_l is not None:
                    return classified_l[0], classified_l[1], gl_end
        return "implant_length_mm", buckets["implant_length_mm"], end_l

    en_prep = _TRAILING_EN_PREP_RE.match(tail_after_num)
    vi_prep = _TRAILING_VI_PREP_RE.match(tail_after_num) if en_prep is None else None
    if en_prep is not None:
        mode = "en_prep"
        prep_word = re.sub(r"\s+", " ", en_prep.group("prep").strip().lower())
    elif vi_prep is not None:
        mode = "vi_prep"
        prep_word = re.sub(r"\s+", " ", vi_prep.group("prep").strip().lower())
    else:
        if not re.match(r"^[ \t]+[A-Za-zÀ-ỹ]", tail_after_num):
            return None
        if _TRAILING_BARE_STOP_HEAD_RE.match(tail_after_num) is not None:
            return None
        mode = "bare"
        prep_word = ""

    end_idx, implicit_after_budget = _extract_trailing_span_end(tail_after_num)
    if end_idx <= 0:
        return None
    phrase = tail_after_num[:end_idx].strip()
    if not phrase:
        return None

    after_phrase = tail_after_num[end_idx:]
    if not implicit_after_budget:
        if mode == "bare" and _TRAILING_NEXT_VALUE_STRICT_RE.match(after_phrase) is not None:
            return None
        if mode == "vi_prep" and _TRAILING_NEXT_VALUE_VI_PREP_RE.match(after_phrase) is not None:
            return None
        if mode == "en_prep" and _TRAILING_NEXT_VALUE_EN_PREP_RE.match(after_phrase) is not None:
            return None

    effective_phrase = f"{phrase} after error budget" if implicit_after_budget else phrase
    classified = _classify_trailing_mm_phrase(effective_phrase, mode=mode, prep_word=prep_word, buckets=buckets)
    if classified is None:
        return None
    return classified[0], classified[1], end_idx


def _classify_prefix_span_kind(
    span: str,
    mod: str | None,
    hit: set[float] | None,
    rem_open_scopes: list[str],
    closed_fallback_scopes: list[str],
    buckets: dict[str, set[float]],
) -> tuple[str, set[float], frozenset[str]]:
    if mod is not None:
        cross_semi = mod in ("after_budget", "error_budget", "discretization")
        anats = _find_nearest_clearance_anatomies_in_scopes(rem_open_scopes, cross_semicolon=cross_semi)
        if not anats and cross_semi:
            anats = _find_nearest_clearance_anatomies_in_scopes(closed_fallback_scopes, cross_semicolon=True)
        resolved = _resolve_modifier_bucket(mod, anats, buckets)
        if anats:
            return f"{mod}:{','.join(sorted(anats))}", resolved, anats
        return f"mod:{mod}", resolved, frozenset()

    assert hit is not None
    for bucket_name in (
        "implant_any_mm",
        "implant_diameter_mm",
        "implant_length_mm",
        "tre_mm",
        "ridge_width_mm",
        "wall_mm",
        "depth_mm",
        "deficit_mm",
        "clearance_any_mm",
    ):
        if hit is buckets[bucket_name]:
            return bucket_name, hit, frozenset()

    has_disc = bool(_CTX_DISCRETIZATION_RE.search(span))
    has_err_prefix = bool(_ERROR_BUDGET_AMOUNT_PREFIX_RE.search(span))
    pre_budget_end = _rightmost_end(_CTX_PRE_BUDGET_RE, span)
    after_budget_end = _rightmost_end(_CTX_AFTER_BUDGET_RE, span)
    err_budget_end = _rightmost_end(_CTX_ERROR_BUDGET_RE, span)
    has_after = after_budget_end >= 0 and after_budget_end > pre_budget_end
    has_err = err_budget_end >= 0 and err_budget_end > pre_budget_end
    has_budget = bool(has_disc or has_err_prefix or has_after or has_err)
    anats, _ = _find_active_clearance_anatomies(span, filter_locative=not has_budget)
    if anats:
        anat_key = ",".join(sorted(anats))
        if has_disc:
            return f"discretization:{anat_key}", hit, anats
        if has_err_prefix:
            return f"error_budget:{anat_key}", hit, anats
        if has_after:
            return f"after_budget:{anat_key}", hit, anats
        if has_err:
            return f"error_budget:{anat_key}", hit, anats
        return f"clearance:{anat_key}", hit, anats
    return "other_specific", hit, frozenset()


def _match_own_prefix_mm(
    immediate: str,
    clause_prefix: str,
    buckets: dict[str, set[float]],
) -> tuple[str | None, set[float] | None, frozenset[str]]:
    """Tìm nhãn tiền vị thuộc RIÊNG giá trị hiện tại (chưa bị số đo trước đó tiêu thụ)."""
    open_scopes, closed_fallback_scopes = _parse_paren_scope_stack(clause_prefix)
    active_scope = open_scopes[0]

    tail_sub = _CONSUMED_DEPTH_QUALIFIER_RE.sub(" ", re.split(r"[;:\n]", active_scope)[-1])
    effective_immediate = tail_sub if not any(ch.isdigit() for ch in tail_sub) else immediate

    imm_mod, imm_hit = _match_mm_bucket_or_modifier(effective_immediate, buckets)
    if imm_hit is not None or imm_mod is not None:
        return _classify_prefix_span_kind(
            effective_immediate, imm_mod, imm_hit, open_scopes, closed_fallback_scopes, buckets
        )

    for idx, scope in enumerate(open_scopes):
        sub_clauses = _split_scope_preserving_heading_continuations(scope, cross_semicolon=False)
        scope_consumed = False
        for sub_clause in sub_clauses:
            cleaned_sub = _CONSUMED_DEPTH_QUALIFIER_RE.sub(" ", sub_clause)
            if any(ch.isdigit() for ch in cleaned_sub):
                scope_consumed = True
                break
            mod, hit = _match_mm_bucket_or_modifier(cleaned_sub, buckets)
            if hit is not None or mod is not None:
                return _classify_prefix_span_kind(
                    cleaned_sub, mod, hit, open_scopes[idx:], closed_fallback_scopes, buckets
                )
        if scope_consumed:
            break

    return None, None, frozenset()


def _resolve_mm_bucket_with_trailing(
    immediate: str,
    clause_prefix: str,
    trailing_match: tuple[str, set[float], int] | None,
    buckets: dict[str, set[float]],
) -> tuple[set[float], bool]:
    """Trả về ``(allowed_mm_bucket, trailing_applied)`` cho số đo mm.

    Giải quyết nhãn tiền vị và nhãn hậu vị thuộc RIÊNG số đo hiện tại TRƯỚC khi kế thừa chủ ngữ cũ
    (như ``implant`` trước đó). Mọi mâu thuẫn giữa hai nhãn riêng đều fail closed.
    """
    if trailing_match is None:
        return _expected_mm_bucket(immediate, clause_prefix, buckets), False

    trailing_kind, trailing_bucket, _consumed_len = trailing_match
    if trailing_kind == "CONFLICT":
        return set(), False

    own_kind, own_bucket, own_anats = _match_own_prefix_mm(immediate, clause_prefix, buckets)
    open_scopes, closed_fallback_scopes = _parse_paren_scope_stack(clause_prefix)

    # Tiếp nối mục tiêu giải phẫu đồng đẳng sau số đo nhãn-trước (vd 'Clearance to the canal is 4.65 mm and to the sinus floor.').
    if trailing_kind.startswith("coord_"):
        coord_head, coord_anat_csv = trailing_kind.split(":", 1)
        coord_anats = frozenset(a for a in coord_anat_csv.split(",") if a)
        if own_kind is None or own_kind == "clearance_any_mm":
            return trailing_bucket, True
        if own_kind.startswith(("clearance:", "after_budget:", "error_budget:", "discretization:")) and own_anats:
            combined_anats = own_anats | coord_anats
            if coord_head == "coord_after_budget" or own_kind.startswith("after_budget:"):
                return _resolve_modifier_bucket("after_budget", combined_anats, buckets), True
            if coord_head == "coord_discretization" or own_kind.startswith("discretization:"):
                return _resolve_modifier_bucket("discretization", combined_anats, buckets), True
            if coord_head == "coord_error_budget" or own_kind.startswith("error_budget:"):
                return _resolve_modifier_bucket("error_budget", combined_anats, buckets), True
            return _clearance_bucket_for_anatomies(combined_anats, buckets), True
        return set(), False

    # Nhãn hậu vị thuần bổ ngữ dự phòng / rời rạc ("sau dự phòng" / "after applying the error budget"): ràng vào cấu trúc giải phẫu gần nhất.
    if trailing_kind in ("mod:after_budget", "mod:error_budget", "mod:discretization"):
        mod_name = trailing_kind.split(":", 1)[1]
        if own_kind is not None and own_kind not in ("implant_any_mm", "clearance_any_mm"):
            if (own_kind.startswith("clearance:") or own_kind.startswith(f"{mod_name}:")) and own_anats:
                return _resolve_modifier_bucket(mod_name, own_anats, buckets), True
            return set(), False
        anats = _find_nearest_clearance_anatomies_in_scopes(open_scopes, cross_semicolon=True)
        if not anats:
            anats = _find_nearest_clearance_anatomies_in_scopes(closed_fallback_scopes, cross_semicolon=True)
        if anats:
            return _resolve_modifier_bucket(mod_name, anats, buckets), True
        if mod_name == "after_budget" and (
            _CTX_IMPLANT_DIAM_RE.search(open_scopes[0])
            or _CTX_IMPLANT_LEN_RE.search(open_scopes[0])
            or _CTX_IMPLANT_ANY_RE.search(open_scopes[0])
            or _CTX_WIDTH_RE.search(open_scopes[0])
        ):
            return set(), False
        return trailing_bucket, True

    if own_kind is None or own_kind == "implant_any_mm":
        return trailing_bucket, True

    if own_kind == "clearance_any_mm" and trailing_kind.startswith(
        ("clearance:", "after_budget:", "error_budget:", "discretization:")
    ):
        return trailing_bucket, True

    assert own_bucket is not None
    if own_kind == trailing_kind:
        return (own_bucket & trailing_bucket), True

    if own_kind.startswith("clearance:") and trailing_kind == "clearance_any_mm":
        return (own_bucket & trailing_bucket), True

    # Mâu thuẫn giữa nhãn tiền vị riêng và nhãn hậu vị riêng: fail closed.
    return set(), False


def _mask_exact_ids_for_numeric_scan(text: str, case: dict[str, Any]) -> str:
    """Che các mã định danh chính xác có trong case để tránh báo nhầm số trong mã."""
    out = unicodedata.normalize("NFC", text)
    for exact_id in _collect_exact_case_ids(case):
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(exact_id) + r"(?![A-Za-z0-9_])")
        out = pat.sub(lambda m: " " * len(m.group(0)), out)
    return out


def _has_forbidden_unicode_numerals(masked_nfc: str) -> list[str]:
    """Chặn ký tự số Unicode nhóm No/Nl (¹, ⁰, ⑩, ½, ❶, Ⅷ...) ngoài số mũ đơn vị mm²/mm³/cm²/cm³."""
    cleaned = _ALLOWED_SUPER_UNIT_RE.sub(lambda m: "2" if m.group(0) == "\u00b2" else "3", masked_nfc)
    bad_numerals: list[str] = []
    for ch in cleaned:
        if unicodedata.category(ch) in ("No", "Nl"):
            bad_numerals.append(ch)
    return bad_numerals


def _check_numbers(text: str, case: dict[str, Any], *, ignore_small_ints: int = 3) -> list[str]:
    buckets = _extract_case_buckets(case)
    masked_nfc = _mask_exact_ids_for_numeric_scan(text, case)
    bad: list[str] = []

    # 0a. Chặn chữ số Unicode phi-Nd (No/Nl: ¹⁰, ⑩, ½, Ⅷ...) trước khi chuẩn hóa NFKC.
    bad.extend(_has_forbidden_unicode_numerals(masked_nfc))

    # Chuẩn hóa số mũ đơn vị hợp lệ (mm³/cm³), xóa ký tự ẩn/Lm ('4.65 cʼm', '4.65ʼ cm'), rồi NFKC + gạch ngang/homoglyph.
    clean_nfc = "".join(ch for ch in masked_nfc if unicodedata.category(ch) not in ("Cf", "Lm"))
    unit_norm = _ALLOWED_SUPER_UNIT_RE.sub(lambda m: "2" if m.group(0) == "\u00b2" else "3", clean_nfc)
    nfkc_num = "".join(
        ch for ch in unicodedata.normalize("NFKC", unit_norm) if unicodedata.category(ch) not in ("Cf", "Lm")
    )
    scan_text = nfkc_num.translate(_DASH_MAP).translate(_NUMERIC_CONFUSABLE_MAP)
    scan_text = _mask_exact_ids_for_numeric_scan(scan_text, case)

    # 0b. Chặn tiền tố thập phân/phẩy lặp ('..85', ',,85', '4..65'), gạch dưới trong số ('4.65_99', '10_000'),
    # đa dấu phân cách ('4.65.99', '4,65,99'), ký hiệu khoa học ('4.65e1', '4.65 e1'), tiền tệ tiền tố ('$25.000.000'),
    # hậu tố bội SI ('4.65k mm', '4.65 T mm', '4.65 c mm'), token chữ-số xen giữa ('4.65x99') và dấu chấm trước đơn vị ('3. mm').
    for mm in _MALFORMED_NUM_SEP_RE.finditer(scan_text):
        bad.append(mm.group(0))
    for um in _UNDERSCORE_NUM_RE.finditer(scan_text):
        bad.append(um.group(0))
    for cm in _CARET_EXP_NUM_RE.finditer(scan_text):
        bad.append(cm.group(0))
    for msep in _MULTI_SEP_NUM_RE.finditer(scan_text):
        tok = msep.group(0)
        if _VALID_VI_THOUSANDS_RE.fullmatch(tok) is None:
            bad.append(tok)
    for sm in _SCI_NOTATION_RE.finditer(scan_text):
        bad.append(sm.group(0))
    for pcm in _PREFIX_CURRENCY_NUM_RE.finditer(scan_text):
        bad.append(pcm.group(0).strip())
    for sim in _SI_MULTIPLIER_NUM_RE.finditer(scan_text):
        if sim.group(0).strip().lower() not in _UNIT_EXPONENT_TOKENS:
            bad.append(sim.group(0).strip())
    for dam in _DIGIT_ALPHA_DIGIT_RE.finditer(scan_text):
        tok = dam.group(0)
        if _ALLOWED_COMPACT_EXP_UNIT_RE.fullmatch(tok) is None:
            bad.append(tok)
    for dbu in _DOT_BEFORE_UNIT_RE.finditer(scan_text):
        if _is_in_preposition_prose(dbu.group("unit"), scan_text[dbu.end() :], require_capital=True):
            continue
        bad.append(dbu.group(0).strip())

    # A. Kiểm tra các số gắn tiền tố (R16, R99, FDI99, Ø987.65, L18.5, c10 mm, s4.65 mm...)
    prev_prefixed_end = 0
    for pm in _PREFIXED_NUM_RE.finditer(scan_text):
        full = pm.group(0).strip()
        prefix = pm.group("prefix")
        raw_num = pm.group("num")
        raw_unit = pm.group("unit")
        immediate, clause_prefix = _local_prefix(scan_text, pm.start(), prev_prefixed_end)
        prev_prefixed_end = pm.end()
        if full.lower() in _UNIT_EXPONENT_TOKENS or (prefix + raw_num).lower() in _UNIT_EXPONENT_TOKENS:
            continue
        unit_kind = _canonical_unit(raw_unit)
        if unit_kind == "UNSUPPORTED":
            bad.append(full)
            continue
        try:
            raw_val = _norm(raw_num)
            if not math.isfinite(raw_val):
                bad.append(full)
                continue
            val = _r2(raw_val)
        except (ValueError, OverflowError):
            bad.append(full)
            continue
        pl = prefix.lower()
        if pl in ("r", "fdi"):
            if unit_kind is not None or val not in buckets["site_fdi"]:
                bad.append(full)
        elif pl in ("ø", "\u2300", "φ"):
            ctx_bucket = _expected_mm_bucket_or_none(immediate, clause_prefix, buckets)
            if (
                unit_kind not in (None, "mm")
                or val not in buckets["implant_diameter_mm"]
                or (ctx_bucket is not None and val not in ctx_bucket)
            ):
                bad.append(full)
        elif pl == "l":
            ctx_bucket = _expected_mm_bucket_or_none(immediate, clause_prefix, buckets)
            if (
                unit_kind not in (None, "mm")
                or val not in buckets["implant_length_mm"]
                or (ctx_bucket is not None and val not in ctx_bucket)
            ):
                bad.append(full)
        else:
            # Từ chối mọi token chữ cái lạ dính liền số (vd c10 mm, s4.65 mm, x10 mm, e1 mm, E10 mm).
            bad.append(full)

    # B. Kiểm tra mọi token số độc lập (bao gồm dấu +/-, thập phân không có số 0 đầu '.85', và đơn vị)
    prev_num_end = 0
    for m in _NUM.finditer(scan_text):
        sign = m.group("sign") or ""
        raw_num = m.group("num")
        raw_unit = m.group("unit")
        full = m.group(0).strip()
        start = m.start()
        immediate, clause_prefix = _local_prefix(scan_text, start, prev_num_end)
        prev_num_end = m.end()

        # Chặn số thập phân >= 3 chữ số sau dấu chấm thập phân (vd '0.0724 cm³' dễ nhầm phân tách hàng nghìn)
        if re.fullmatch(r"0\.\d{3,}", raw_num):
            bad.append(full)
            continue

        # Bắt đơn vị bọc ngoặc / phân cách dấu câu / toán tử ngay sau số (vd '(4.65) cm', '"4.65" cm', '4.65 = cm', '4.65 <cm>', 'mục 3 = mm')
        # và dấu ngoặc kép/đơn lẻ kiểu inch/foot ('4.65"', "4.65'").
        tail_after_num = scan_text[m.end() :]
        if raw_unit is None:
            pm_punct = _PUNCT_DELIM_UNIT_RE.search(tail_after_num)
            if pm_punct is not None:
                cand_u = pm_punct.group("u_unit")
                delim_str = pm_punct.group("delim") or ""
                after_cand = tail_after_num[pm_punct.end() :]
                is_in_prose = cand_u is not None and _is_in_preposition_prose(
                    cand_u, after_cand, require_capital=False
                )
                is_vi_clause_head = (
                    cand_u is not None
                    and cand_u.strip().lower() in _VI_CLAUSE_HEAD_UNITS
                    and re.fullmatch(r"[\s,;]+", delim_str) is not None
                    and re.match(r"^[ \t]+[A-Za-zÀ-ỹ]", after_cand) is not None
                )
                if cand_u is not None and not is_in_prose and not is_vi_clause_head:
                    raw_unit = cand_u
                    full = (full + pm_punct.group(0)).strip()
            if raw_unit is None:
                qm = _TRAILING_QUOTE_UNIT_RE.search(tail_after_num)
                if qm is not None:
                    qchar = qm.group("q")
                    before_num = scan_text[:start]
                    if qchar in ('"', "'"):
                        is_unpaired = before_num.count(qchar) % 2 == 0
                    elif qchar == "\u201d":
                        is_unpaired = before_num.count("\u201c") <= before_num.count("\u201d")
                    else:
                        is_unpaired = before_num.count("\u2018") <= before_num.count("\u2019")
                    if is_unpaired:
                        bad.append((full + qchar).strip())
                        continue

        unit_kind = _canonical_unit(raw_unit)
        if unit_kind == "UNSUPPORTED":
            bad.append(full)
            continue

        try:
            raw_val = _norm(sign + raw_num)
            if not math.isfinite(raw_val):
                bad.append(full)
                continue
            val = _r2(raw_val)
        except (ValueError, OverflowError):
            bad.append(full)
            continue

        if unit_kind == "mm":
            trailing_match = (
                _match_trailing_mm_label(tail_after_num, buckets)
                if m.group("unit") is not None
                else None
            )
            allowed_mm, trailing_applied = _resolve_mm_bucket_with_trailing(
                immediate,
                clause_prefix,
                trailing_match,
                buckets,
            )
            if trailing_applied and trailing_match is not None:
                prev_num_end = m.end() + trailing_match[2]
            if val not in allowed_mm:
                bad.append(full)
            continue

        if unit_kind == "mm3":
            if val not in buckets["volume_mm3"]:
                bad.append(full)
            continue

        if unit_kind == "cm3":
            if val not in buckets["volume_cm3"]:
                bad.append(full)
            continue

        if unit_kind == "deg":
            if val not in buckets["angle_deg"]:
                bad.append(full)
            continue

        if unit_kind == "vnd":
            if val not in buckets["currency_vnd"]:
                bad.append(full)
            continue

        # Không có đơn vị:
        # 1. Ngữ cảnh răng FDI ('Răng 46', 'vị trí 46', 'FDI 46')
        if not sign and _FDI_PREFIX_RE.search(immediate):
            if val not in buckets["site_fdi"]:
                bad.append(full)
            continue

        # 2. Chỉ cho phép đánh số thứ tự nhỏ (1..ignore_small_ints) trong đúng ngữ cảnh liệt kê / phương án,
        # và KHÔNG bao giờ miễn trừ khi sau dấu mục ('3. mm', '3) = mm', '3) "mm"', '3. In mm') là đơn vị lâm sàng.
        has_following_unit = _has_following_marker_unit(tail_after_num)
        is_line_list_marker = (
            _LINE_LIST_MARKER_RE.search(scan_text[max(0, start - 8) : start]) is not None
            and m.end() < len(scan_text)
            and scan_text[m.end()] in (".", ")")
        )
        if is_line_list_marker and has_following_unit:
            bad.append(full)
            continue
        if (
            not sign
            and re.fullmatch(r"[1-9]\d*", raw_num)
            and val <= ignore_small_ints
            and not has_following_unit
            and (_LIST_PREFIX_RE.search(immediate) is not None or is_line_list_marker)
        ):
            continue

        # 3. Số không đơn vị nhưng nằm trong ngữ cảnh khoảng cách / kích thước rõ ràng -> kiểm theo đúng nhóm mm
        ctx_bucket = _expected_mm_bucket_or_none(immediate, clause_prefix, buckets)
        if ctx_bucket is not None:
            if val not in ctx_bucket:
                bad.append(full)
            continue

        # 4. Số không đơn vị khác: phải khớp giá trị lâm sàng thực (KHÔNG lấy FDI, LPS, voxel_count, version)
        allowed_unitless = (
            buckets["all_clinical_mm"]
            | buckets["volume_mm3"]
            | buckets["volume_cm3"]
            | buckets["angle_deg"]
            | buckets["currency_vnd"]
            | buckets["other_clinical_nums"]
        )
        if val not in allowed_unitless:
            bad.append(full)

    return bad


def check_text(text: str, case: dict, *, ignore_small_ints: int = 3) -> list[str]:
    """Kiểm định toàn diện văn bản tường thuật: PHI/DICOM, F06 HU/D1–D5, trạng thái duyệt và số liệu.

    Trả danh sách vi phạm (rỗng = OK). Khi phát hiện PHI/DICOM hoặc F06 hoặc tuyên bố duyệt sai trạng thái,
    chỉ trả mã lý do chuẩn hóa (tuyệt đối không lặp lại chuỗi nhạy cảm).
    """
    if type(text) is not str:
        return ["INVALID_NARRATIVE_TYPE"]

    phi_reasons = check_narrative_phi(text, case)
    if phi_reasons:
        # Fail closed ngay với zero-echo (không trích token số từ chuỗi chứa PHI).
        return phi_reasons

    violations: list[str] = []
    violations.extend(_check_numbers(text, case, ignore_small_ints=ignore_small_ints))
    violations.extend(check_narrative_f06(text))
    violations.extend(check_narrative_approval_claims(text, case))
    return violations


def guard(text: str, case: dict, fallback: str) -> tuple[str, list[str]]:
    bad = check_text(text, case)
    return (fallback, bad) if bad else (text, [])

"""Chặn LLM bịa số, rò PHI/DICOM, tuyên bố F06 HU/D1–D5 và khẳng định phê duyệt sai trạng thái.

Dùng trước khi render bất kỳ đoạn văn tự do nào do LLM viết vào PDF/UI.
Tái sử dụng chuẩn canonical từ ``ivn.phi_f06_guard`` và ``ivn.bone_quality``.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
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
    r"|(?<![A-Za-z0-9_])(?:email|phone|address|name|tel)[\"']?\s*[:=|#?&]"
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
    r"|(?:^|(?<=[\s\"'=:(\[{<,|;]))[/][A-Za-z0-9._-]+(?:[/][A-Za-z0-9._-]+)+"
    r"|(?:^|(?<=[\s\"'=(\[{<,|;]))[/]{2}[A-Za-z0-9._-]+[/][^\s\"']+"
    r"|(?<!\w)[~][/\\][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:(?:[/\\]|[^:\s\"'.,;]{2,}\.[A-Za-z0-9]{1,8})"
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

# Thẻ DICOM PS3.15 dạng hex 8 ký tự (00100010), phân tách trần (0010:0010 / 0010,0010 / 0010-0010 / 0010_0010)
# và bọc ngoặc ((0010,0010), (0010:0010), [0010,0010]); loại trừ chuỗi hex dài (SHA-256/sha16) & UUID.
_DICOM_PS315_GROUPS = r"(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0070)"
_DICOM_TAG_HEX_RE = re.compile(
    r"(?:"
    r"\(\s*" + _DICOM_PS315_GROUPS + r"\s*[,:_\-\s]\s*[0-9a-fA-F]{4}\s*\)"
    r"|\[\s*" + _DICOM_PS315_GROUPS + r"\s*[,:_\-\s]\s*[0-9a-fA-F]{4}\s*\]"
    r"|\{\s*" + _DICOM_PS315_GROUPS + r"\s*[,:_\-\s]\s*[0-9a-fA-F]{4}\s*\}"
    r"|<\s*" + _DICOM_PS315_GROUPS + r"\s*[,:_\-\s]\s*[0-9a-fA-F]{4}\s*>"
    r"|(?<![0-9a-fA-F])(?<![0-9a-fA-F][-:_,])"
    + _DICOM_PS315_GROUPS
    + r"[,:_-][0-9a-fA-F]{4}(?![0-9a-fA-F])(?![-:_,][0-9a-fA-F]{4})"
    r"|(?<![0-9a-fA-F])(?<![0-9a-fA-F]-)"
    + _DICOM_PS315_GROUPS
    + r"[0-9a-fA-F]{4}(?![0-9a-fA-F])(?!-[0-9a-fA-F]{4})"
    r")",
    re.IGNORECASE,
)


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

    nfkc_dash = nfkc.translate(_DASH_MAP)
    geom_safe_text = _DICOM_GEOM_ALLOWLIST_RE.sub("dicom_geom_tag", text)
    folded = _fold_diacritics_ascii(geom_safe_text)
    camel_split = _CAMEL_SPLIT_RE.sub(" ", folded)
    stripped = _SEP_STRIP_RE.sub("", folded.lower())
    folded_raw_path = _fold_diacritics_ascii(text)

    reasons: list[str] = []
    if (
        _DICOM_TAG_RAW_RE.search(folded)
        or _DICOM_TAG_RAW_RE.search(camel_split)
        or _DICOM_TAG_STRIPPED_RE.search(stripped)
        or _DICOM_TAG_HEX_RE.search(nfkc_dash)
        or _DICOM_TAG_HEX_RE.search(folded)
    ):
        reasons.append("PHI_DICOM_IDENTIFIER_DETECTED")
    elif (
        _NARRATIVE_PHI_RAW_RE.search(folded)
        or _NARRATIVE_PHI_RAW_RE.search(camel_split)
        or _NARRATIVE_PHI_STRIPPED_RE.search(stripped)
    ):
        reasons.append("PHI_MARKER_DETECTED")

    if _PHI_EMAIL_RE.search(nfkc_dash) or _PHI_EMAIL_RE.search(folded):
        reasons.append("PHI_EMAIL_DETECTED")

    if (
        _PHI_SSN_RE.search(nfkc_dash)
        or _PHI_SSN_RE.search(folded)
        or _has_phone_match(nfkc_dash)
        or _has_phone_match(folded)
    ):
        reasons.append("PHI_PHONE_OR_SSN_DETECTED")

    if _NARRATIVE_PATH_RE.search(nfkc_dash) or _NARRATIVE_PATH_RE.search(folded_raw_path):
        reasons.append("PHI_PATH_DETECTED")

    # Kiểm dãy >= 9 chữ số sau khi che các giá trị tiền VND hợp lệ trong case & OID kỹ thuật.
    digit_scan = nfkc_dash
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
                except ValueError:
                    pass
                return m.group(0)
            digit_scan = _VND_AMOUNT_RE.sub(_mask_valid_vnd, digit_scan)
    digit_scan = _OID_RE.sub(" ", digit_scan)
    digit_scan_folded = _fold_diacritics_ascii(digit_scan)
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

_APPROVAL_CLAIM_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:da\s+(?:duoc\s+)?)?(?:bac\s+si\s+|chuyen\s+gia\s+|bs\.?\s+)?"
        r"(?:phe\s+duyet|ky\s+duyet|ky\s+xac\s+nhan|chap\s+thuan|thong\s+qua)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bda\s+(?:duoc\s+)?(?:bac\s+si\s+|chuyen\s+gia\s+|bs\.?\s+)?duyet\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ke\s+hoach|ho\s+so|phuong\s+an|ca\s+nay)\s+(?:da\s+)?(?:duoc\s+)?"
        r"(?:phe\s+duyet|duyet|ky\s+duyet|chot|xac\s+nhan\s+phau\s+thuat)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:duoc\s+)?bac\s+si\s+(?:da\s+)?(?:phe\s+duyet|duyet|ky\s+duyet|ky\s+xac\s+nhan|chap\s+thuan)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:san\s+sang|du\s+dieu\s+kien|duoc\s+phep|dat\s+chuan|co\s+the\s+tien\s+hanh|phe\s+duyet|duyet|chot|dung)"
        r"\s+(?:de\s+|cho\s+)?(?:phau\s+thuat|cay\s+ghep|cay\s+implant|dat\s+implant|can\s+thiep|dieu\s+tri\s+that|mo)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ke\s+hoach|ho\s+so|phuong\s+an)\s+(?:de|cho)\s+(?:phau\s+thuat|cay\s+ghep|dat\s+implant|dieu\s+tri\s+that)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:tien\s+hanh|thuc\s+hien)\s+(?:phau\s+thuat|cay\s+ghep|cay\s+implant|dat\s+implant)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:approved|signed[\s_-]*off|clinician[\s_-]*approved|doctor[\s_-]*approved)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ready|cleared|authorized|authorised|finalized|finalised)\s+(?:for\s+)?"
        r"(?:surgery|surgical|implant|placement|clinical\s+use|treatment)\b",
        re.IGNORECASE,
    ),
)

# Phủ định / trạng thái chờ phải nằm trên bản NFC có dấu để không nhầm 'chờ' (awaiting) với 'cho' (allow/for)
# và tuyệt đối không đánh đồng trợ động từ khẳng định tiếng Anh 'can' với tiếng Việt 'cần'.
# Cửa sổ phủ định bắt buộc bám sát ngay trước cụm vị ngữ phê duyệt (chỉ cho phép trợ từ bị động / chủ thể bác sĩ),
# đồng thời ngắt tại mọi liên từ nối/đối lập ('và', 'vì thế', 'nhưng', 'and', 'but'), dấu gạch ngang ('-', '—', '/') và 'đã'.
_APPROVAL_VI_NEG_HEAD = (
    r"(?:"
    r"\b(?:chưa|chua|không(?:\s+nên|\s+nen)?|khong(?:\s+nen)?|chẳng|chang|chờ|đợi|doi"
    r"|trước\s+khi|truoc\s+khi|yêu\s+cầu|yeu\s+cau|bắt\s+buộc|bat\s+buoc)\b"
    r"|(?<!không\s)(?<!khong\s)(?<!chưa\s)(?<!chua\s)\bcần\b"
    r")"
)
_APPROVAL_VI_AUX_TOKEN = (
    r"(?:"
    r"được|duoc|bị|bi|do|bởi|boi|bác\s+sĩ|bac\s+si|chuyên\s+gia|chuyen\s+gia|bs\.?"
    r"|từng|tung|hề|he|bao\s+giờ|bao\s+gio|phải|phai|thể|the|đang|dang|vẫn|van|còn|con"
    r"|tự\s+động|tu\s+dong|dùng|dung|sử\s+dụng|su\s+dung|áp\s+dụng|ap\s+dung"
    r"|tiến\s+hành|tien\s+hanh|thực\s+hiện|thuc\s+hien|cho\s+phép|cho\s+phep"
    r"|có(?:\s+(?:kế\s+hoạch|ke\s+hoach|hồ\s+sơ|ho\s+so|phương\s+án|phuong\s+an|ca\s+này|ca\s+nay))?(?:\s+nào|\s+nao)?"
    r"|(?:phê\s+duyệt|phe\s+duyet|duyệt|duyet|ký\s+duyệt|ky\s+duyet)\s+(?:hoặc|hoac|hay)"
    r")"
)
_APPROVAL_EN_DIRECT_NEG = (
    r"(?:"
    r"\b(?:not|never)\s+(?:yet\s+|ever\s+)?(?:been\s+|being\s+)?(?:fully\s+|formally\s+|officially\s+|clinically\s+|automatically\s+)?"
    r"|\b(?:pending|awaiting|without|before|requires?|needs?|lacking|lacks)\s+"
    r"(?:any\s+|formal\s+|final\s+|official\s+|prior\s+)?"
    r"(?:clinician\s+|doctor\s+|surgeon\s+|expert\s+|specialist\s+|medical\s+|surgical\s+)?"
    r"|\b(?:cannot|can't|must\s+not|should\s+not|shouldn't|may\s+not|do\s+not|does\s+not|did\s+not"
    r"|don't|doesn't|didn't|is\s+not|isn't|are\s+not|aren't|was\s+not|wasn't|were\s+not|weren't"
    r"|has\s+not|hasn't|have\s+not|haven't)\s+(?:yet\s+|ever\s+)?(?:be\s+|been\s+|being\s+)?"
    r"(?:fully\s+|formally\s+|officially\s+|clinically\s+|automatically\s+)?"
    r"|\bno\s+(?:prior\s+|formal\s+|final\s+|official\s+|valid\s+)?(?:clinician\s+|doctor\s+)?"
    r"|\bnon-"
    r")(?:(?:approved|signed[\s_-]*off|authorized|authorised|cleared|finalized|finalised)\s+(?:or|nor)\s+)?"
)
_APPROVAL_NEGATION_NFC_RE = re.compile(
    r"(?:"
    + _APPROVAL_VI_NEG_HEAD
    + r"(?:\s+"
    + _APPROVAL_VI_AUX_TOKEN
    + r"){0,5}\s*$"
    + r"|"
    + _APPROVAL_EN_DIRECT_NEG
    + r"\s*$"
    + r")",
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
    nfkc = unicodedata.normalize("NFKC", text)
    no_cf = "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf")
    mapped = no_cf.translate(_DASH_MAP).translate(_CONFUSABLE_MAP)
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


def check_narrative_approval_claims(text: str, case: dict[str, Any]) -> list[str]:
    """Chặn khẳng định đã phê duyệt / sẵn sàng phẫu thuật khi ca chưa ở trạng thái approved."""
    if type(text) is not str:
        return ["INVALID_NARRATIVE_TYPE"]
    if is_case_approved(case):
        return []
    nfc_text = _normalize_nfc_for_approval(text)
    nfc_text = _CONFIG_APPROVED_NFC_RE.sub("cấu hình tham chiếu", nfc_text)
    for clause_nfc in re.split(r"[.;!?\n]+", nfc_text):
        if not clause_nfc.strip():
            continue
        for sub_nfc in clause_nfc.split(","):
            if not sub_nfc.strip():
                continue
            sub_folded = _fold_1to1_ascii(sub_nfc)
            for rx in _APPROVAL_CLAIM_RES:
                for m in rx.finditer(sub_folded):
                    matched_nfc = sub_nfc[m.start() : m.end()]
                    raw_prefix_nfc = sub_nfc[max(0, m.start() - 48) : m.start()]
                    # Nếu bản thân cụm khẳng định chứa "đã" (vd "đã được bác sĩ phê duyệt"),
                    # phủ định trước đó (vd "không cần chỉnh sửa") KHÔNG phủ định được cụm khẳng định,
                    # trừ trường hợp phủ định trực tiếp ngay sát trước "đã" ("không phải đã").
                    if _APPROVAL_AFFIRMATIVE_DA_RE.search(matched_nfc) is not None:
                        if _APPROVAL_EXPLICIT_NEG_BEFORE_DA_RE.search(raw_prefix_nfc) is None:
                            return ["UNAPPROVED_CASE_APPROVAL_CLAIM"]
                        continue
                    # Cắt cửa sổ phủ định tại ranh giới liên từ đối lập / nối / dấu câu / "đã" gần nhất.
                    last_break = 0
                    for bm in _APPROVAL_NEG_BREAKER_NFC_RE.finditer(raw_prefix_nfc):
                        last_break = bm.end()
                    scoped_prefix = raw_prefix_nfc[last_break:]
                    if _APPROVAL_NEGATION_NFC_RE.search(scoped_prefix) is None:
                        return ["UNAPPROVED_CASE_APPROVAL_CLAIM"]
    return []


# ---------------------------------------------------------------------------
# 4. Kiểm tra số liệu có ngữ nghĩa, dấu, đơn vị và số thập phân không có phần nguyên (#05)
# ---------------------------------------------------------------------------
_UNIT_PATTERN = (
    r"mm³|mm3|mm²|mm2|mm"
    r"|cm³|cm3|cm²|cm2|cm"
    r"|µm|μm|um|nm|dm|km"
    r"|inch(?:es)?(?![A-Za-zÀ-ỹ0-9_²³])|feet(?![A-Za-zÀ-ỹ0-9_²³])|foot(?![A-Za-zÀ-ỹ0-9_²³])"
    r"|ft(?![A-Za-zÀ-ỹ0-9_²³])|yards?(?![A-Za-zÀ-ỹ0-9_²³])|yd(?![A-Za-zÀ-ỹ0-9_²³])|in(?![A-Za-zÀ-ỹ0-9_²³])"
    r"|\u2033|\u2032{1,2}"
    r"|ml|cc|deg|°"
    r"|N\s*[·.]?\s*cm"
    r"|phần\s+trăm|%"
    r"|triệu|tỷ|nghìn|ngàn|USD|EUR|VND|VNĐ"
    r"|tháng|tuần|năm|ngày|giờ|phút|giây"
    r"|ISQ"
    r"|độ(?!\s+(?:sâu|lệch|xám|dày|rộng|cao|ổn|chính|bền))"
    r"|đ(?![A-Za-zÀ-ỹ])"
    r"|m(?![A-Za-zÀ-ỹ0-9²³])"
    r"|l(?![A-Za-zÀ-ỹ0-9²³])"
)

_NUM = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_.,])"
    r"(?P<sign>[+-])?"
    r"(?P<num>\d{1,3}(?:[.\s]\d{3})+(?![.,]\d)|0\.\d{3,}|\d+(?:[.,]\d+)?|[.,]\d+)"
    r"(?:\s*(?P<unit>" + _UNIT_PATTERN + r"))?"
    r"(?![0-9])",
    re.IGNORECASE,
)

# Chặn tiền tố thập phân/phẩy lặp (vd '..85 mm', ',,85 mm', '4..65 mm', '.65.99 mm') mà _NUM lookbehind có thể bỏ qua.
_MALFORMED_NUM_SEP_RE = re.compile(
    r"(?:\.{2,}|,{2,}|\.,|,\.)\d+"
    r"|(?<![0-9.,])[.,]\d+(?:[.,]\d+)+"
)
_MULTI_SEP_NUM_RE = re.compile(r"(?<![0-9.,])\d+(?:[.,]\d+){2,}(?![0-9.,])")
_VALID_VI_THOUSANDS_RE = re.compile(r"\d{1,3}(?:\.\d{3})+")
_SCI_NOTATION_RE = re.compile(r"(?<![A-Za-zÀ-ỹ_])(?:\d+(?:[.,]\d+)?|[.,]\d+)[eE][+-]?\d+")
_DIGIT_ALPHA_DIGIT_RE = re.compile(r"(?:\d+(?:[.,]\d+)?|[.,]\d+)[A-Za-zÀ-ỹ×]+[+-]?\d+[A-Za-zÀ-ỹ0-9_]*")
_ALLOWED_COMPACT_EXP_UNIT_RE = re.compile(r"(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:mm|cm)[23]\Z", re.IGNORECASE)
_ALLOWED_SUPER_UNIT_RE = re.compile(r"(?<=(?:mm|cm))[\u00b2\u00b3]", re.IGNORECASE)

# Chặn dạng dấu chấm/ngoặc mục liệt kê đi liền đơn vị đo (vd ':\n3. mm', ':\n2) mm', '4.65. cm')
_DOT_BEFORE_UNIT_RE = re.compile(
    r"\d\.[ \t]*(?:" + _UNIT_PATTERN + r")(?![A-Za-zÀ-ỹ0-9_])",
    re.IGNORECASE,
)
_AFTER_MARKER_UNIT_RE = re.compile(
    r"^[ \t]*[.):-]?[ \t]*(?:" + _UNIT_PATTERN + r")(?![A-Za-zÀ-ỹ0-9_])",
    re.IGNORECASE,
)
_AFTER_MARKER_CAPITAL_IN_WORD_RE = re.compile(r"^[ \t]*[.):-]?[ \t]*In[ \t]+[a-z]{2,}")

# Bắt các số dính liền tiền tố kỹ thuật như R16, R99, FDI99, Ø987.65, L18.5, D9.5
_PREFIXED_NUM_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_])"
    r"(?P<prefix>Ø|ø|\u2300|Φ|φ|FDI|fdi|[A-Za-zÀ-ỹ]{1,4})"
    r"(?P<num>\d{1,3}(?:[.\s]\d{3})+|\d+(?:[.,]\d+)?)"
    r"(?:\s*(?P<unit>" + _UNIT_PATTERN + r"))?"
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
_CTX_AFTER_BUDGET_RE = re.compile(
    r"(?:sau\s+(?:trừ\s+)?(?:dự\s+phòng(?:\s+sai\s+số)?|sai\s+số)|cận\s+dưới\s+sau)",
    re.IGNORECASE,
)
_CTX_ERROR_BUDGET_RE = re.compile(
    r"(?:dự\s+phòng\s+sai\s+số|sai\s+số\s+rời\s+rạc|biên\s+sai\s+số|error\s+budget)",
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
_CTX_DEPTH_RE = re.compile(r"(?:độ\s+sâu|mào\s+xương|mức\s+độ\s+sâu)", re.IGNORECASE)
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


def _is_finite_real(x: object) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))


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
            if math.isfinite(float(x)):
                vals.add(_r2(float(x)))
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
        "after_budget_mm": set(),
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

    def _add(bucket: str, value: object) -> None:
        if _is_finite_real(value):
            b[bucket].add(_r2(float(value)))  # type: ignore[arg-type]

    site_fdi = case.get("site_fdi")
    if not isinstance(site_fdi, bool) and isinstance(site_fdi, int):
        b["site_fdi"].add(float(site_fdi))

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
            _add("error_budget_mm", disc_mm)
            _add("after_budget_mm", va_mm)
            _add("angle_deg", v_deg)

            if _is_finite_real(v_mm) or _is_finite_real(va_mm):
                if not mtype:
                    # Legacy untyped measurement dict (e.g. test_core.CASE)
                    _add("clearance_canal_mm", v_mm)
                    _add("clearance_canal_mm", va_mm)
                    _add("clearance_any_mm", v_mm)
                    _add("clearance_any_mm", va_mm)
                elif "canal" in mtype or "ian" in mtype:
                    _add("clearance_canal_mm", v_mm)
                    _add("clearance_canal_mm", va_mm)
                    _add("clearance_any_mm", v_mm)
                    _add("clearance_any_mm", va_mm)
                elif "sinus" in mtype:
                    _add("clearance_sinus_mm", v_mm)
                    _add("clearance_sinus_mm", va_mm)
                    _add("clearance_any_mm", v_mm)
                    _add("clearance_any_mm", va_mm)
                elif "root" in mtype:
                    _add("clearance_root_mm", v_mm)
                    _add("clearance_root_mm", va_mm)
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
    r"|Dr|Prof|Mr|Mrs|Ms|St|Jr|Sr"
    r"|vd|v\.d|tp|tt|tr|đc|sđt|stt|ks"
    r"|vs|approx|ca|cf|al|e\.g|i\.e|fig|no|vol|ver|rev|ref|min|max|avg|est|std"
    r")\Z",
    re.IGNORECASE,
)
_LINE_LIST_DOT_BEFORE_RE = re.compile(r"(?:^|\n)[ \t]*\d+\Z")
_HAS_ALPHA_RE = re.compile(r"[A-Za-zÀ-ỹ]")


def _is_true_sentence_boundary(text: str, idx: int, pos: int) -> bool:
    ch = text[idx]
    if ch in ("!", "?"):
        return _HAS_ALPHA_RE.search(text[idx + 1 : pos]) is not None
    if ch != ".":
        return False
    if idx + 1 < len(text) and text[idx + 1].isdigit():
        return False
    if idx > 0 and text[idx - 1].isdigit() and idx + 1 < len(text) and text[idx + 1] in (",", "."):
        return False
    if _ABBREV_BEFORE_DOT_RE.search(text[:idx]) is not None:
        return False
    if _LINE_LIST_DOT_BEFORE_RE.search(text[:idx]) is not None:
        return False
    return _HAS_ALPHA_RE.search(text[idx + 1 : pos]) is not None


def _local_prefix(text: str, pos: int, prev_num_end: int) -> tuple[str, str]:
    """Trả về ``(immediate_prefix, clause_prefix)`` trước vị trí ``pos``.

    ``clause_prefix`` giữ trọn ngữ cảnh giải phẫu xuyên qua ``:``, ``,``, ``;``, ``\\n`` (tiếp nối mục),
    số thập phân (``4.0``), chữ viết tắt (``BS.``) và cụm ngoặc đơn; chỉ ngắt tại dấu kết câu thật sự
    nằm ngoài ngoặc khi phần sau có chủ ngữ chữ cái mới.
    """
    clause_start = 0
    paren_depth = 0
    for i in range(pos):
        ch = text[i]
        if ch in ("(", "["):
            paren_depth += 1
        elif ch in (")", "]"):
            if paren_depth > 0:
                paren_depth -= 1
        elif paren_depth == 0 and ch in (".", "!", "?") and _is_true_sentence_boundary(text, i, pos):
            clause_start = i + 1
    clause_prefix = text[clause_start:pos]
    imm_start = max(clause_start, prev_num_end)
    for sep in (",", ":", ";", "\n", "(", ")", "[", "]"):
        idx = text.rfind(sep, imm_start, pos)
        if idx >= imm_start:
            imm_start = idx + 1
    immediate = text[imm_start:pos]
    return immediate, clause_prefix


def _match_mm_bucket_priority(span: str, buckets: dict[str, set[float]]) -> set[float] | None:
    if _CTX_AFTER_BUDGET_RE.search(span):
        return buckets["after_budget_mm"]
    if _CTX_ERROR_BUDGET_RE.search(span):
        return buckets["error_budget_mm"]
    if _CTX_TRE_RE.search(span):
        return buckets["tre_mm"]
    if _CTX_DEFICIT_RE.search(span):
        return buckets["deficit_mm"]
    if _CTX_DEPTH_RE.search(span):
        return buckets["depth_mm"]
    if _CTX_CANAL_RE.search(span):
        return buckets["clearance_canal_mm"]
    if _CTX_SINUS_RE.search(span):
        return buckets["clearance_sinus_mm"] | buckets["rbh_mm"]
    if _CTX_ROOT_RE.search(span):
        return buckets["clearance_root_mm"]
    if _CTX_CLEARANCE_RE.search(span):
        return buckets["clearance_any_mm"]
    if _CTX_IMPLANT_DIAM_RE.search(span):
        return buckets["implant_diameter_mm"]
    if _CTX_IMPLANT_LEN_RE.search(span):
        return buckets["implant_length_mm"]
    if _CTX_IMPLANT_ANY_RE.search(span):
        return buckets["implant_any_mm"]
    if _CTX_WIDTH_RE.search(span):
        return buckets["ridge_width_mm"]
    if _CTX_WALL_RE.search(span):
        return buckets["wall_mm"]
    return None


_CONSUMED_DEPTH_QUALIFIER_RE = re.compile(
    r"(?:tại|ở)\s+(?:mức\s+)?độ\s+sâu\s+[+-]?\d+(?:[.,]\d+)?\s*mm\b",
    re.IGNORECASE,
)


def _split_paren_scopes(clause_prefix: str) -> tuple[str | None, str]:
    """Tách phạm vi ngoặc chưa đóng (nếu con trỏ đang ở trong ``(...``) và mệnh đề ngoài đã bỏ ``(...)`` đóng."""
    stack: list[int] = []
    closed_spans: list[tuple[int, int]] = []
    for idx, ch in enumerate(clause_prefix):
        if ch in ("(", "["):
            stack.append(idx)
        elif ch in (")", "]") and stack:
            open_idx = stack.pop()
            closed_spans.append((open_idx, idx + 1))

    def _blank_spans(src: str, base_offset: int, limit_end: int) -> str:
        chars = list(src)
        for s_idx, e_idx in closed_spans:
            if s_idx >= base_offset and e_idx <= limit_end:
                for k in range(s_idx - base_offset, e_idx - base_offset):
                    chars[k] = " "
        return "".join(chars)

    if stack:
        last_open = stack[-1]
        first_open = stack[0]
        inner_raw = clause_prefix[last_open + 1 :]
        inner_clean = _blank_spans(inner_raw, last_open + 1, len(clause_prefix))
        outer_raw = clause_prefix[:first_open]
        outer_clean = _blank_spans(outer_raw, 0, first_open)
        return inner_clean, outer_clean

    return None, _blank_spans(clause_prefix, 0, len(clause_prefix))


def _scan_scope_mm_bucket(scope: str, buckets: dict[str, set[float]]) -> set[float] | None:
    for sub_clause in reversed(re.split(r"[\n;]+", scope)):
        for seg in reversed(sub_clause.split(",")):
            cleaned_seg = _CONSUMED_DEPTH_QUALIFIER_RE.sub(" ", seg)
            seg_hit = _match_mm_bucket_priority(cleaned_seg, buckets)
            if seg_hit is not None:
                return seg_hit
    return None


def _expected_mm_bucket_or_none(
    immediate: str,
    clause_prefix: str,
    buckets: dict[str, set[float]],
) -> set[float] | None:
    """Chọn đúng tập giá trị mm theo ngữ cảnh gần nhất (immediate -> ngoặc mở -> mệnh đề ngoài phải sang trái)."""
    inner_unclosed, outer_clean = _split_paren_scopes(clause_prefix)
    active_scope = inner_unclosed if inner_unclosed is not None else outer_clean

    # Trường hợp "trụ 4.0 mm x 10 mm": số sau dấu 'x'/'×' thuộc cùng ngữ cảnh kích thước implant.
    if re.fullmatch(r"\s*[x×]\s*", immediate, re.IGNORECASE):
        tail_seg = re.split(r"[,;:\n]", active_scope)[-1]
        if _CTX_IMPLANT_ANY_RE.search(tail_seg):
            return buckets["implant_any_mm"]

    imm_hit = _match_mm_bucket_priority(immediate, buckets)
    if imm_hit is not None:
        return imm_hit

    if inner_unclosed is not None:
        inner_hit = _scan_scope_mm_bucket(inner_unclosed, buckets)
        if inner_hit is not None:
            return inner_hit

    return _scan_scope_mm_bucket(outer_clean, buckets)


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

    # Chuẩn hóa số mũ đơn vị hợp lệ (mm³/cm³), rồi NFKC (bắt đơn vị fullwidth 'ｃm') + gạch ngang/homoglyph.
    unit_norm = _ALLOWED_SUPER_UNIT_RE.sub(lambda m: "2" if m.group(0) == "\u00b2" else "3", masked_nfc)
    scan_text = unicodedata.normalize("NFKC", unit_norm).translate(_DASH_MAP).translate(_CONFUSABLE_MAP)
    scan_text = _mask_exact_ids_for_numeric_scan(scan_text, case)

    # 0b. Chặn tiền tố thập phân/phẩy lặp ('..85', ',,85', '4..65'), đa dấu phân cách ('4.65.99', '4,65,99'),
    # ký hiệu khoa học ('4.65e1', '4.65e-1'), token chữ-số xen giữa ('4.65x99') và dấu chấm trước đơn vị ('3. mm').
    for mm in _MALFORMED_NUM_SEP_RE.finditer(scan_text):
        bad.append(mm.group(0))
    for msep in _MULTI_SEP_NUM_RE.finditer(scan_text):
        tok = msep.group(0)
        if _VALID_VI_THOUSANDS_RE.fullmatch(tok) is None:
            bad.append(tok)
    for sm in _SCI_NOTATION_RE.finditer(scan_text):
        bad.append(sm.group(0))
    for dam in _DIGIT_ALPHA_DIGIT_RE.finditer(scan_text):
        tok = dam.group(0)
        if _ALLOWED_COMPACT_EXP_UNIT_RE.fullmatch(tok) is None:
            bad.append(tok)
    for dbu in _DOT_BEFORE_UNIT_RE.finditer(scan_text):
        bad.append(dbu.group(0).strip())

    # A. Kiểm tra các số gắn tiền tố (R16, R99, FDI99, Ø987.65, L18.5, D9.5, B99, T99...)
    for pm in _PREFIXED_NUM_RE.finditer(scan_text):
        full = pm.group(0).strip()
        prefix = pm.group("prefix")
        raw_num = pm.group("num")
        raw_unit = pm.group("unit")
        if full.lower() in _UNIT_EXPONENT_TOKENS or (prefix + raw_num).lower() in _UNIT_EXPONENT_TOKENS:
            continue
        unit_kind = _canonical_unit(raw_unit)
        if unit_kind == "UNSUPPORTED":
            bad.append(full)
            continue
        try:
            val = _r2(_norm(raw_num))
        except ValueError:
            bad.append(full)
            continue
        pl = prefix.lower()
        if pl in ("r", "fdi"):
            if unit_kind is not None or val not in buckets["site_fdi"]:
                bad.append(full)
        elif pl in ("ø", "\u2300", "φ"):
            if unit_kind not in (None, "mm") or val not in buckets["implant_diameter_mm"]:
                bad.append(full)
        elif pl == "l":
            if unit_kind not in (None, "mm") or val not in buckets["implant_length_mm"]:
                bad.append(full)
        else:
            if unit_kind == "mm":
                if val not in buckets["all_clinical_mm"]:
                    bad.append(full)
            elif unit_kind == "mm3":
                if val not in buckets["volume_mm3"]:
                    bad.append(full)
            elif unit_kind == "cm3":
                if val not in buckets["volume_cm3"]:
                    bad.append(full)
            elif unit_kind == "deg":
                if val not in buckets["angle_deg"]:
                    bad.append(full)
            elif unit_kind == "vnd":
                if val not in buckets["currency_vnd"]:
                    bad.append(full)
            else:
                if val not in (buckets["all_clinical_mm"] | buckets["other_clinical_nums"]):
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

        unit_kind = _canonical_unit(raw_unit)
        if unit_kind == "UNSUPPORTED":
            bad.append(full)
            continue

        try:
            val = _r2(_norm(sign + raw_num))
        except ValueError:
            bad.append(full)
            continue

        if unit_kind == "mm":
            allowed_mm = _expected_mm_bucket(immediate, clause_prefix, buckets)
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
        # và KHÔNG bao giờ miễn trừ khi ngay sau dấu mục ('3. mm', '2) mm') là đơn vị lâm sàng.
        tail_after_num = scan_text[start + len(raw_num) :]
        has_following_unit = (
            _AFTER_MARKER_UNIT_RE.search(tail_after_num) is not None
            and _AFTER_MARKER_CAPITAL_IN_WORD_RE.search(tail_after_num) is None
        )
        is_line_list_marker = (
            _LINE_LIST_MARKER_RE.search(scan_text[max(0, start - 8) : start]) is not None
            and start + len(raw_num) < len(scan_text)
            and scan_text[start + len(raw_num)] in (".", ")")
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

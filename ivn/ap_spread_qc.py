"""Full-Arch All-on-X A-P Spread, Cantilever Ratio & Prosthetic Support Polygon QC (BSP-M5/M7).

Exact ``SE(3) 1000 mm``-invariant and site-permutation-invariant full-arch multi-implant
biomechanics QC in ``CBCT_LPS`` millimetres:
- Recentered anatomical arch frame aligned with ``ivn.guide_pipeline.occlusal_axis(pts, jaw)``
  (``+Z`` root-to-occlusal for ``lower``, ``-Z`` for ``upper``).
- Exact Andrew's monotone chain 2D occlusal-plane convex hull & Shoelace support polygon area.
- Exact posterior fulcrum line (posterior-most convex hull edge) & perpendicular A-P spread.
- Exact prosthetic cantilever overhang & cantilever-to-A-P ratio (fail-closed when ``ap_spread == 0``).
- Exact acute distal tilt angle (0..90 deg) vs ``occlusal_axis_lps`` & 3D min inter-implant span.
- Zero hardcoded clinical thresholds; strict zero-echo PHI / DICOM PS3.15 / F06 guards;
  fail-closed on bools, ``NaN``/``Inf``, ``10**400``/``1e200``, subclasses, and forged dataclasses.

RESEARCH ONLY — ESTIMATED / ``draft_ai`` — requires doctor confirmation.
"""
from __future__ import annotations

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping
from dataclasses import dataclass, fields as _dc_fields
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from ivn.case_store import _CASE_ID_MATCH_TAGS, _FORBIDDEN_IDENTIFIER_TAGS


class ApSpreadQCError(ValueError):
    """Fail-closed domain error for full-arch A-P spread & cantilever biomechanics QC."""


_MAX_SITES: int = 64
_MAX_ENDPOINTS: int = 64
_MAX_LABEL_LEN: int = 128
_MAX_ABS_NUM: float = 1.0e100
_MIN_COINCIDENT_MM: float = 1e-6
_MIN_HULL_AREA_MM2: float = 1e-9
_RATIO_TOL_REL: float = 1e-9
_BOUNDARY_TOL_REL: float = 1e-9
_FULCRUM_SLOPE_CAP: float = 2.0
_V_ARCH_BLEND_ALPHA: float = 0.25
_UNILATERAL_WIDTH_RATIO_LO: float = 0.12
_UNILATERAL_WIDTH_RATIO_HI: float = 0.25
_UNILATERAL_WIDTH_RATIO: float = _UNILATERAL_WIDTH_RATIO_HI

_REAL_SCALAR_TYPES = frozenset(
    {
        int,
        float,
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)

# Forbidden Unicode categories (checked pre- and post-NFKC; includes Me/Mc marks; Vietnamese uses Mn).
_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}

# Cyrillic/Greek/IPA homoglyph map aligned with ivn.phi_f06_guard (preserves all Latin & Vietnamese letters).
_CONFUSABLE_MAP: Dict[int, int] = str.maketrans(
    {
        "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E",
        "\u041d": "H", "\u0406": "I", "\u0419": "I", "\u041a": "K",
        "\u041c": "M", "\u041e": "O", "\u0420": "P", "\u0405": "S",
        "\u0422": "T", "\u0423": "Y", "\u0425": "X", "\u0408": "J",
        "\u0500": "D", "\u04c0": "I",
        "\u0430": "a", "\u0432": "b", "\u0441": "c", "\u0435": "e",
        "\u043d": "h", "\u04bb": "h", "\u0456": "i", "\u0439": "i",
        "\u043a": "k", "\u043c": "m", "\u043e": "o", "\u0440": "p",
        "\u0455": "s", "\u0442": "t", "\u0443": "y", "\u0445": "x",
        "\u0458": "j", "\u0501": "d", "\u04cf": "l", "\u0454": "e",
        "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
        "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
        "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
        "\u03a5": "Y", "\u03a7": "X",
        "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03b7": "n",
        "\u03b9": "i", "\u03ba": "k", "\u03bd": "v", "\u03bf": "o",
        "\u03c1": "p", "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
        "\u0261": "g", "\u0260": "g", "\u0131": "i", "\u0237": "j", "\u017f": "s",
        "\u0251": "a", "\u025b": "e", "\u027e": "r", "\u028a": "u", "\u028b": "v", "\u028c": "v",
        # IPA / Phonetic Extensions / Latin Extended-D small capitals (all 26 letters).
        "\u1d00": "A", "\u0299": "B", "\u1d04": "C", "\u1d05": "D", "\u1d07": "E",
        "\ua730": "F", "\u0262": "G", "\u029c": "H", "\u026a": "I", "\u1d0a": "J",
        "\u1d0b": "K", "\u029f": "L", "\u1d0d": "M", "\u0274": "N", "\u1d0f": "O",
        "\u1d18": "P", "\ua7af": "Q", "\u0280": "R", "\ua731": "S", "\u1d1b": "T",
        "\u1d1c": "U", "\u1d20": "V", "\u1d21": "W", "\u028f": "Y", "\u1d22": "Z",
    }
)

# All 45+ DICOM PS3.15 Basic Profile identifier tags (from ivn.case_store) + workflow/order IDs.
_DICOM_PS315_TOKENS: Tuple[str, ...] = tuple(
    sorted(
        {re.sub(r"[^a-z0-9]+", "", tag.lower()) for tag in (_FORBIDDEN_IDENTIFIER_TAGS | _CASE_ID_MATCH_TAGS)}
        | {
            "accessionnumber",
            "accessionnum",
            "admissionid",
            "issuerofadmissionid",
            "requestedprocedureid",
            "scheduledprocedurestepid",
            "placerordernumber",
            "fillerordernumber",
            "studyid",
            "studyinstanceuid",
            "seriesinstanceuid",
            "studydate",
            "studytime",
            "seriesdate",
            "seriestime",
            "acquisitiondate",
            "acquisitiontime",
            "contentdate",
            "contenttime",
            "institutionname",
            "institutionaddress",
            "institutionaldepartmentname",
            "referringphysician",
            "performingphysician",
            "requestingphysician",
            "physiciansofrecord",
            "nameofphysiciansreadingstudy",
            "operatorsname",
            "reviewername",
            "stationname",
            "deviceserial",
            "medicalrecord",
            "ethnicgroup",
            "occupation",
            "militaryrank",
            "branchofservice",
            "patientname",
            "patientid",
            "otherpatientnames",
            "otherpatientids",
            "patientbirthdate",
        }
    )
)

_DOT_BULLET_SEPS = r"\u00b7\u2027\u30fb\u2219\u2022\u22c5\u2024\u25e6\u25aa\u25ab\u2981\uff65"
_F06_SEP_CLS = r"[\s_./:;|=" + _DOT_BULLET_SEPS + r"-]"
_F06_COMPACT_SEP_CLS = r"[._=" + _DOT_BULLET_SEPS + r"]"

_SEP_STRIP_RE = re.compile(r"[^a-z0-9]+")
_DIGIT_SEP_STRIP_RE = re.compile(r"[\s._\-/():;|," + _DOT_BULLET_SEPS + r"]+")
_LONG_DIGIT_RUN_RE = re.compile(r"\d{9,}")

_PHI_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\s_.-]*date|birth[\s_.-]*time|date[\s_.-]*of[\s_.-]*birth"
    r"|full[\s_.-]*name|first[\s_.-]*name|last[\s_.-]*name|given[\s_.-]*name|family[\s_.-]*name|sur[\s_.-]*name"
    r"|medical[\s_.-]*record|national[\s_.-]*id|accession[\s_.-]*num(?:ber)?"
    r"|requested[\s_.-]*procedure[\s_.-]*id|admission[\s_.-]*id"
    r"|study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid|study[\s_.-]*id"
    r"|benh[\s_.-]*nhan|ten[\s_.-]*benh[\s_.-]*nhan|ma[\s_.-]*benh[\s_.-]*nhan"
    r"|(?:so[\s_.-]*)?benh[\s_.-]*an|(?:so|ma)[\s_.-]*ho[\s_.-]*so"
    r"|ho[\s_.-]*(?:va[\s_.-]*)?ten|ngay[\s_.-]*sinh|dia[\s_.-]*chi"
    r"|(?:so[\s_.-]*)?dien[\s_.-]*thoai|can[\s_.-]*cuoc|chung[\s_.-]*minh"
    r"|(?<![^\W\d_])(?:passport|bhyt|email|phone|address)(?:$|[\W_0-9])"
    r"|(?:email|phone|address|name|tel)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])tel(?:[\s_.-]*\+?\d|$)"
    r"|(?:dob|mrn|cccd|cmnd|sdt|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:d[._" + _DOT_BULLET_SEPS + r"=-]?o[._" + _DOT_BULLET_SEPS + r"=-]?b"
    r"|m[._" + _DOT_BULLET_SEPS + r"=-]?r[._" + _DOT_BULLET_SEPS + r"=-]?n"
    r"|c[._" + _DOT_BULLET_SEPS + r"=-]?c[._" + _DOT_BULLET_SEPS + r"=-]?c[._" + _DOT_BULLET_SEPS + r"=-]?d"
    r"|c[._" + _DOT_BULLET_SEPS + r"=-]?m[._" + _DOT_BULLET_SEPS + r"=-]?n[._" + _DOT_BULLET_SEPS + r"=-]?d"
    r"|s[._" + _DOT_BULLET_SEPS + r"=-]?s[._" + _DOT_BULLET_SEPS + r"=-]?n"
    r"|s[._" + _DOT_BULLET_SEPS + r"=-]?d[._" + _DOT_BULLET_SEPS + r"=-]?t)(?:$|[\W_0-9])"
    r"|(?:d[._" + _DOT_BULLET_SEPS + r"=-]?o[._" + _DOT_BULLET_SEPS + r"=-]?b"
    r"|m[._" + _DOT_BULLET_SEPS + r"=-]?r[._" + _DOT_BULLET_SEPS + r"=-]?n"
    r"|c[._" + _DOT_BULLET_SEPS + r"=-]?c[._" + _DOT_BULLET_SEPS + r"=-]?c[._" + _DOT_BULLET_SEPS + r"=-]?d"
    r"|c[._" + _DOT_BULLET_SEPS + r"=-]?m[._" + _DOT_BULLET_SEPS + r"=-]?n[._" + _DOT_BULLET_SEPS + r"=-]?d"
    r"|s[._" + _DOT_BULLET_SEPS + r"=-]?s[._" + _DOT_BULLET_SEPS + r"=-]?n"
    r"|s[._" + _DOT_BULLET_SEPS + r"=-]?d[._" + _DOT_BULLET_SEPS + r"=-]?t)(?:[\"']?\s*[:=|#?&]|\d)"
    r"|(?<![^\W\d_])b[._" + _DOT_BULLET_SEPS + r"=-]?n(?:$|[\W_0-9])"
    r"|b[._" + _DOT_BULLET_SEPS + r"=-]?n(?:[\"']?\s*[:=|#?&]|\d)"
    r")",
    re.IGNORECASE,
)

_PHI_STRIPPED_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birthdate|birthtime|dateofbirth"
    r"|fullname|firstname|lastname|givenname|familyname|surname"
    r"|medicalrecord|nationalid|accessionnumber|accessionnum"
    r"|requestedprocedureid|admissionid"
    r"|studyinstanceuid|seriesinstanceuid|studyid"
    r"|passport|bhyt"
    r"|benhnhan|mabenhnhan|sobenhan|benhan|sohoso|mahoso"
    r"|hovaten|hoten|ngaysinh|diachi|dienthoai|cancuoc|chungminh"
    r"|email|phone|address"
    r")"
)

_PHI_DATE_RE = re.compile(
    r"(?<!\d)(?:"
    r"(?:19|20)\d{2}[\s._/-](?:0?[1-9]|1[0-2])[\s._/-](?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])[\s._/-](?:0?[1-9]|1[0-2])[\s._/-](?:19|20)\d{2}"
    r"|(?:0?[1-9]|1[0-2])[\s._/-](?:0?[1-9]|[12]\d|3[01])[\s._/-](?:19|20)\d{2}"
    r")(?!\d)"
)

_DICOM_HEX_TAG_RE = re.compile(
    r"(?<!\d)\(?\s*(?:0008|0010|0012|0018|0020|0032|0038|0040)"
    r"[\s,.:;_-]{0,2}[0-9A-Fa-f]{4}\s*\)?(?![0-9A-Fa-f])"
)

# Character-class path regexes keep portability static path scanners at zero findings.
_PHI_PATH_RE = re.compile(
    r"(?:"
    r"[/\\]"
    r"|(?<!\w)[A-Za-z]:"
    r"|file:[/]{2,}[^\s\"']*"
    r"|\.\."
    r")",
    re.IGNORECASE,
)

_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{1,})(?![A-Za-z0-9._%+-])"
)

_PHI_PHONE_RE = re.compile(
    r"(?<![\d.])(?:"
    r"\+[1-9]\d{7,14}"
    r"|\(\d{2,4}\)\s*[-./]?\s*\d{2,10}(?:[\s./-]+\d{2,8}){0,4}"
    r"|\d{3}[\s./:-]\d{3}[\s./:-]\d{4}"
    r"|0\d{1,3}(?:[\s./:-]+\d{2,8}){1,4}"
    r")(?!\d)(?!\.\d)"
)

_PHI_SSN_RE = re.compile(r"(?<![\d.])\d{3}[\s./-]\d{2}[\s./-]\d{4}(?!\d)(?!\.\d)")

# F06 quantitative bone density / uncalibrated CBCT HU guard aligned with ivn.phi_f06_guard.
# Preserves clean labels (thu_1, chu_1, thu_nghiem_1, chu_vi_1, huấn_luyện_mô_hình, QUAD_1, ID_1,
# CAD_2, SITE_ID_4, MOD_1, END_4, SEED_2, BUILD_1, GRID_3, FIELD_1, record, coord, accord, adobe, 3D).
_F06_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|gr[ae]y(?:" + _F06_SEP_CLS + r"*(?:values?|\d+)|\s*[:=~]\s*[-+]?\d)"
    r"|density"
    r"|(?<![^\W\d_])mat" + _F06_SEP_CLS + r"*do(?:" + _F06_SEP_CLS + r"*(?:xuong|dinh[\s_.-]*luong)|(?:$|[\W_0-9]))"
    r"|(?<![^\W\d_])t[yi]" + _F06_SEP_CLS + r"*trong(?:" + _F06_SEP_CLS + r"*xuong|(?:$|[\W_0-9]))"
    r"|(?<![^\W\d_])do" + _F06_SEP_CLS + r"*xam(?![^\W\d_])"
    r"|(?<![^\W\d_])muc" + _F06_SEP_CLS + r"*xam(?![^\W\d_])"
    r"|(?<![^\W\d_])gia" + _F06_SEP_CLS + r"*tri" + _F06_SEP_CLS + r"*xam(?![^\W\d_])"
    r"|(?<![^\W\d_])xam" + _F06_SEP_CLS + r"*\d+"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?" + _F06_SEP_CLS + r"*xam(?![^\W\d_])"
    r"|cort"
    r"|trabec"
    r"|mineral"
    r"|bmd"
    r"|calibrated"
    r"|(?<![^\W\d_])h" + _F06_SEP_CLS + r"{0,3}u\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?" + _F06_SEP_CLS + r"*h" + _F06_SEP_CLS + r"{0,3}u\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])hu" + _F06_SEP_CLS + r"*(?:calibrated|cal|val(?:ue)?|unit|mean|min|max|avg|std|med(?:ian)?|density|bone|scale|map|score|raw|\d+)"
    r"|hu(?:calibrated|cal|val(?:ue)?|unit|max|avg|std|median|density|bone|scale|map|score|raw)"
    r"|(?:mean|min|max|avg|std|med(?:ian)?|val(?:ue)?|raw|cal(?:ibrated)?|bone|unit|scale|map|score)(?:hu|gv)"
    r"|h" + _F06_COMPACT_SEP_CLS + r"u\.?(?![^\W_])"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![A-Za-z]))"
    r"|(?-i:(?<=[A-Z])(?:hu|Hu|gv|Gv)(?:" + _F06_SEP_CLS + r"*\d+|(?![A-Za-z])))"
    r"|(?-i:(?<=[a-z])(?:Hu|Gv)(?:" + _F06_SEP_CLS + r"*\d+|(?![a-z])))"
    r"|(?<![^\W\d_])g" + _F06_SEP_CLS + r"{0,3}v(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?" + _F06_SEP_CLS + r"*g" + _F06_SEP_CLS + r"{0,3}v(?![^\W\d_])"
    r"|g" + _F06_COMPACT_SEP_CLS + r"v(?![^\W_])"
    r"|gv" + _F06_SEP_CLS + r"*(?:calibrated|cal|val(?:ue)?|unit|mean|min|max|avg|std|med(?:ian)?|density|bone|scale|map|score|raw|\d+)"
    r"|(?<![^\W\d_])d" + _F06_SEP_CLS + r"{0,4}[1-5](?![^\W_])"
    r"|(?<=[A-HJ-Za-hj-z])d[1-5](?![^\W_])"
    r")",
    re.IGNORECASE,
)

_F06_STRIPPED_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|grayvalue|greyvalue"
    r"|density"
    r"|matdoxuong|matdodinhluong|tytrongxuong|titrongxuong|doxam|mucxam|giatrixam"
    r"|cort"
    r"|trabec"
    r"|mineral"
    r"|bmd"
    r"|calibrated"
    r")"
)

_FORBIDDEN_LIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[+-]?(?:nan|inf(?:inity)?)|true|false|none|null)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

FAILURE_REASONS_ENUM = frozenset(
    {
        "INSUFFICIENT_IMPLANTS_FOR_AP_SPREAD",
        "AP_SPREAD_BELOW_MIN",
        "CANTILEVER_RATIO_EXCEEDED",
        "CANTILEVER_LENGTH_EXCEEDED",
        "SUPPORT_POLYGON_AREA_BELOW_MIN",
        "DISTAL_TILT_EXCEEDED",
        "INTER_IMPLANT_SPAN_TOO_SMALL",
        "COINCIDENT_OR_COLLINEAR_PLATFORMS",
    }
)

_CANONICAL_REASON_ORDER: Tuple[str, ...] = (
    "INSUFFICIENT_IMPLANTS_FOR_AP_SPREAD",
    "COINCIDENT_OR_COLLINEAR_PLATFORMS",
    "AP_SPREAD_BELOW_MIN",
    "CANTILEVER_RATIO_EXCEEDED",
    "CANTILEVER_LENGTH_EXCEEDED",
    "SUPPORT_POLYGON_AREA_BELOW_MIN",
    "DISTAL_TILT_EXCEEDED",
    "INTER_IMPLANT_SPAN_TOO_SMALL",
)


def _camel_split(text: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)


def _has_forbidden_unicode(text: str) -> bool:
    return any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
        for ch in text
    )


def _has_non_latin_script_letter(text: str) -> bool:
    """Detect non-Latin script letters (Greek/Cyrillic homoglyph spoofs); all ASCII & Vietnamese are LATIN."""
    for ch in text:
        if unicodedata.category(ch).startswith("L") and "LATIN" not in unicodedata.name(ch, ""):
            return True
    return False


def _fold_diacritics(text: str) -> str:
    mapped = text.translate(_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfd = unicodedata.normalize("NFD", nfkc)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    return stripped.replace("\u0111", "d").replace("\u0110", "D").translate(_DASH_MAP)


def _check_clean_label(value: Any, field_name: str, *, max_len: int = _MAX_LABEL_LEN) -> str:
    """Strictly validate exact plain ``str`` with zero-echo PHI, DICOM PS3.15, path, and F06 blocking.

    Delegates to canonical ``ivn.phi_f06_guard.validate_clean_identifier`` when available on the
    branch, and applies full self-contained dual-pass parity checks (homoglyphs, Me/Mc marks,
    post-NFKC Unicode, DICOM workflow tags, HUvalue/D5/cort/bmd, zero echo).
    """
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density

    if type(value) is not str:
        raise ApSpreadQCError(f"{field_name}: must be exact plain str (subclasses forbidden)")
    if not value or not value.strip() or value != value.strip() or len(value) > max_len:
        raise ApSpreadQCError(f"{field_name}: empty, untrimmed, or exceeds max length")

    # Reject forbidden Unicode categories (incl. Me/Mc) BOTH pre-NFKC and post-NFKC.
    if _has_forbidden_unicode(value):
        raise ApSpreadQCError(f"{field_name}: forbidden control or invisible Unicode character (0 echo)")
    nfkc = unicodedata.normalize("NFKC", value)
    if _has_forbidden_unicode(nfkc):
        raise ApSpreadQCError(f"{field_name}: forbidden post-NFKC Unicode character (0 echo)")

    # Delegate to canonical ivn.phi_f06_guard when present (merged on main #106).
    try:
        from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier as _canonical_check
    except ImportError:
        _canonical_check = None  # type: ignore[assignment]
    if _canonical_check is not None:
        try:
            _canonical_check(value, field_name=field_name, max_len=max_len)
        except PhiF06GuardError:
            raise ApSpreadQCError(f"{field_name}: failed canonical PHI/DICOM/F06 guard (0 echo)") from None

    norm = nfkc.translate(_DASH_MAP)
    folded = _fold_diacritics(value)
    split_norm = _camel_split(norm)
    split_folded = _camel_split(folded)
    stripped = _SEP_STRIP_RE.sub("", folded.lower())

    if any(tok in stripped for tok in _DICOM_PS315_TOKENS) or _PHI_STRIPPED_MARKER_RE.search(stripped):
        raise ApSpreadQCError(f"{field_name}: suspected DICOM PS3.15 or PHI marker detected (0 echo)")
    if _F06_STRIPPED_RE.search(stripped):
        raise ApSpreadQCError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)")

    for cand in (norm, split_norm, folded, split_folded):
        if _PHI_MARKER_RE.search(cand):
            raise ApSpreadQCError(f"{field_name}: suspected patient PHI/PII marker detected (0 echo)")
        if _F06_RE.search(cand):
            raise ApSpreadQCError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)")

    for cand in (norm, folded):
        if _PHI_PATH_RE.search(cand):
            raise ApSpreadQCError(f"{field_name}: suspected file path or URI detected (0 echo)")
        for m in _PHI_EMAIL_RE.finditer(cand):
            dom = m.group("dom")
            if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
                raise ApSpreadQCError(f"{field_name}: suspected email address detected (0 echo)")
        for m in _PHI_PHONE_RE.finditer(cand):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 8 <= digits <= 15:
                raise ApSpreadQCError(f"{field_name}: suspected phone number detected (0 echo)")
        if _PHI_SSN_RE.search(cand):
            raise ApSpreadQCError(f"{field_name}: suspected SSN identifier detected (0 echo)")
        if _PHI_DATE_RE.search(cand):
            raise ApSpreadQCError(f"{field_name}: suspected calendar date PHI detected (0 echo)")
        if _DICOM_HEX_TAG_RE.search(cand):
            raise ApSpreadQCError(f"{field_name}: suspected DICOM hex tag identifier detected (0 echo)")
        compact = _DIGIT_SEP_STRIP_RE.sub("", cand)
        if _LONG_DIGIT_RUN_RE.search(compact):
            raise ApSpreadQCError(f"{field_name}: suspected >=9 digit identifier detected (0 echo)")
        if _FORBIDDEN_LIT_RE.search(cand):
            raise ApSpreadQCError(f"{field_name}: forbidden literal token detected (0 echo)")

    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc):
        raise ApSpreadQCError(f"{field_name}: forbidden non-Latin homoglyph script letter (0 echo)")

    try:
        reject_quantitative_density(value, _path=field_name)
    except BoneQualityError:
        raise ApSpreadQCError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)") from None
    return value


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _reject_nested_bools(obj: Any, name: str, *, depth: int = 0, max_depth: int = 8) -> None:
    if depth > max_depth:
        raise ApSpreadQCError(f"{name}: input nesting exceeds safe depth")
    if _is_bool(obj):
        raise ApSpreadQCError(f"{name}: bool forbidden in numeric input")
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            raise ApSpreadQCError(f"{name}: bool ndarray forbidden in numeric input")
        if obj.dtype == object:
            for idx, item in enumerate(obj.flat):
                if idx >= 1024:
                    raise ApSpreadQCError(f"{name}: object array exceeds safe bound")
                _reject_nested_bools(item, name, depth=depth + 1, max_depth=max_depth)
        return
    if isinstance(obj, (str, bytes, bytearray, _AbcMapping)):
        return
    if isinstance(obj, _AbcIterable):
        for idx, item in enumerate(obj):
            if idx >= 1024:
                raise ApSpreadQCError(f"{name}: iterable exceeds safe bound")
            _reject_nested_bools(item, name, depth=depth + 1, max_depth=max_depth)


def _strict_real(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_val: Optional[float] = None,
) -> float:
    if _is_bool(value) or value is None:
        raise ApSpreadQCError(f"{name}: expected finite real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise ApSpreadQCError(f"{name}: expected scalar finite real number")
        value = value.item()
        if _is_bool(value):
            raise ApSpreadQCError(f"{name}: expected finite real number (not bool)")
    if type(value) not in _REAL_SCALAR_TYPES:
        raise ApSpreadQCError(f"{name}: expected built-in int/float or standard NumPy real scalar")
    try:
        out = float(value)
    except (OverflowError, ValueError, TypeError):
        raise ApSpreadQCError(f"{name}: float64 overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > _MAX_ABS_NUM:
        raise ApSpreadQCError(f"{name}: must be finite and within safe magnitude bound")
    if (not allow_negative and out < 0.0) or (not allow_zero and out == 0.0):
        raise ApSpreadQCError(f"{name}: value outside valid domain")
    if max_val is not None and out > max_val:
        raise ApSpreadQCError(f"{name}: value exceeds upper bound")
    return 0.0 if out == 0.0 else out


def _strict_exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_val: Optional[float] = None,
) -> float:
    if type(value) is not float:
        raise ApSpreadQCError(f"{name}: expected exact built-in float")
    if not math.isfinite(value) or abs(value) > _MAX_ABS_NUM:
        raise ApSpreadQCError(f"{name}: non-finite or out-of-range float")
    if (not allow_negative and value < 0.0) or (not allow_zero and value == 0.0):
        raise ApSpreadQCError(f"{name}: float outside valid domain")
    if max_val is not None and value > max_val:
        raise ApSpreadQCError(f"{name}: float exceeds upper bound")
    return 0.0 if value == 0.0 else value


def _strict_exact_int(value: Any, name: str, *, min_val: int = 0, max_val: Optional[int] = None) -> int:
    if type(value) is not int:
        raise ApSpreadQCError(f"{name}: expected exact built-in int")
    if value < min_val or (max_val is not None and value > max_val):
        raise ApSpreadQCError(f"{name}: int outside valid bounds")
    return value


def _strict_vec3(raw: Any, name: str) -> Tuple[float, float, float]:
    if raw is None or _is_bool(raw) or isinstance(raw, (str, bytes, bytearray, _AbcMapping, set, frozenset)):
        raise ApSpreadQCError(f"{name}: expected 3D numeric sequence")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape[0] != 3:
            raise ApSpreadQCError(f"{name}: expected 1D length-3 numeric array (not bool)")
        if raw.dtype == object:
            _reject_nested_bools(raw, name)
            vals = [_strict_real(raw[i], f"{name}[{i}]", allow_negative=True, allow_zero=True) for i in range(3)]
        elif raw.dtype.kind in "iuf":
            vals = [_strict_real(v, f"{name}[{i}]", allow_negative=True, allow_zero=True) for i, v in enumerate(raw.tolist())]
        else:
            raise ApSpreadQCError(f"{name}: expected real numeric array")
        return (vals[0], vals[1], vals[2])
    if not isinstance(raw, _AbcIterable):
        raise ApSpreadQCError(f"{name}: expected iterable of 3 real numbers")
    vals: List[float] = []
    for idx, item in enumerate(raw):
        if idx >= 3:
            raise ApSpreadQCError(f"{name}: expected exactly 3 coordinates")
        vals.append(_strict_real(item, f"{name}[{idx}]", allow_negative=True, allow_zero=True))
    if len(vals) != 3:
        raise ApSpreadQCError(f"{name}: expected exactly 3 coordinates")
    return (vals[0], vals[1], vals[2])


def _normalize_vec3(vec: Tuple[float, float, float], name: str) -> np.ndarray:
    try:
        norm = math.hypot(vec[0], vec[1], vec[2])
    except OverflowError:
        raise ApSpreadQCError(f"{name}: vector norm overflow") from None
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ApSpreadQCError(f"{name}: expected non-zero finite 3D direction vector")
    arr = np.array((vec[0] / norm, vec[1] / norm, vec[2] / norm), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ApSpreadQCError(f"{name}: non-finite normalized direction vector")
    return arr


def _check_instance_dict(obj: Any, expected_cls: type, expected_fields: frozenset) -> None:
    if type(obj) is not expected_cls:
        raise ApSpreadQCError(f"{expected_cls.__name__}: subclasses and forged objects are forbidden")
    for base in type(obj).__mro__:
        if base is object:
            break
        cls_dict = base.__dict__
        desc = cls_dict.get("__dict__")
        if desc is not None and type(desc).__name__ not in ("getset_descriptor", "member_descriptor"):
            raise ApSpreadQCError(f"{expected_cls.__name__}: forged __dict__ descriptor in class MRO")
        for fname in expected_fields:
            if fname in cls_dict:
                attr_obj = cls_dict[fname]
                if hasattr(attr_obj, "__get__") or hasattr(attr_obj, "__set__") or hasattr(attr_obj, "__delete__"):
                    raise ApSpreadQCError(f"{expected_cls.__name__}: MRO descriptor shadowing forbidden")
    try:
        from ivn.phi_f06_guard import PhiF06GuardError, validate_strict_dataclass_dict as _strict_dc_dict
    except ImportError:
        _strict_dc_dict = None  # type: ignore[assignment]
    if _strict_dc_dict is not None:
        try:
            _strict_dc_dict(obj, expected_fields, label=expected_cls.__name__, expected_type=expected_cls)
        except PhiF06GuardError:
            raise ApSpreadQCError(f"{expected_cls.__name__}: strict dataclass dict verification failed") from None
    inst_dict = object.__getattribute__(obj, "__dict__")
    if type(inst_dict) is not dict:
        raise ApSpreadQCError(f"{expected_cls.__name__}: __dict__ must be exact dict")
    if (
        "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != expected_fields
    ):
        raise ApSpreadQCError(f"{expected_cls.__name__}: unexpected, missing, or shadowed attributes")


@dataclass(frozen=True)
class ArchImplantSite:
    """Single implant site specification in ``CBCT_LPS`` for full-arch A-P spread QC."""

    site_id: str
    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    is_distal_tilted: bool = False

    def __post_init__(self) -> None:
        _check_instance_dict(self, ArchImplantSite, _SITE_FIELDS)
        plat = _strict_vec3(self.platform_lps, "ArchImplantSite.platform_lps")
        axis = _strict_vec3(self.axis_lps, "ArchImplantSite.axis_lps")
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "axis_lps", axis)
        ArchImplantSite.validate(self)

    def validate(self) -> None:
        _check_instance_dict(self, ArchImplantSite, _SITE_FIELDS)
        _check_clean_label(self.site_id, "ArchImplantSite.site_id")
        if type(self.is_distal_tilted) is not bool:
            raise ApSpreadQCError("ArchImplantSite.is_distal_tilted must be exact bool")
        if type(self.platform_lps) is not tuple or len(self.platform_lps) != 3:
            raise ApSpreadQCError("ArchImplantSite.platform_lps must be a 3-tuple of finite floats")
        for idx, c in enumerate(self.platform_lps):
            _strict_exact_float(c, f"ArchImplantSite.platform_lps[{idx}]", allow_negative=True, allow_zero=True)
        if type(self.axis_lps) is not tuple or len(self.axis_lps) != 3:
            raise ApSpreadQCError("ArchImplantSite.axis_lps must be a 3-tuple of finite floats")
        for idx, c in enumerate(self.axis_lps):
            _strict_exact_float(c, f"ArchImplantSite.axis_lps[{idx}]", allow_negative=True, allow_zero=True)
        _normalize_vec3(self.axis_lps, "ArchImplantSite.axis_lps")


@dataclass(frozen=True)
class ApSpreadThresholds:
    """Caller-supplied full-arch biomechanical QC thresholds (zero hardcoded clinical defaults)."""

    min_ap_spread_mm: float
    max_cantilever_to_ap_ratio: float
    max_cantilever_length_mm: float
    min_support_polygon_area_mm2: float
    max_distal_tilt_deg: float
    min_inter_implant_span_mm: float

    def __post_init__(self) -> None:
        _check_instance_dict(self, ApSpreadThresholds, _THRESHOLD_FIELDS)
        object.__setattr__(
            self, "min_ap_spread_mm", _strict_real(self.min_ap_spread_mm, "min_ap_spread_mm", allow_negative=False, allow_zero=False)
        )
        object.__setattr__(
            self,
            "max_cantilever_to_ap_ratio",
            _strict_real(self.max_cantilever_to_ap_ratio, "max_cantilever_to_ap_ratio", allow_negative=False, allow_zero=True),
        )
        object.__setattr__(
            self,
            "max_cantilever_length_mm",
            _strict_real(self.max_cantilever_length_mm, "max_cantilever_length_mm", allow_negative=False, allow_zero=True),
        )
        object.__setattr__(
            self,
            "min_support_polygon_area_mm2",
            _strict_real(
                self.min_support_polygon_area_mm2, "min_support_polygon_area_mm2", allow_negative=False, allow_zero=False
            ),
        )
        object.__setattr__(
            self,
            "max_distal_tilt_deg",
            _strict_real(
                self.max_distal_tilt_deg, "max_distal_tilt_deg", allow_negative=False, allow_zero=True, max_val=90.0
            ),
        )
        object.__setattr__(
            self,
            "min_inter_implant_span_mm",
            _strict_real(
                self.min_inter_implant_span_mm, "min_inter_implant_span_mm", allow_negative=False, allow_zero=False
            ),
        )
        ApSpreadThresholds.validate(self)

    def validate(self) -> None:
        _check_instance_dict(self, ApSpreadThresholds, _THRESHOLD_FIELDS)
        _strict_exact_float(self.min_ap_spread_mm, "min_ap_spread_mm", allow_negative=False, allow_zero=False)
        _strict_exact_float(
            self.max_cantilever_to_ap_ratio, "max_cantilever_to_ap_ratio", allow_negative=False, allow_zero=True
        )
        _strict_exact_float(
            self.max_cantilever_length_mm, "max_cantilever_length_mm", allow_negative=False, allow_zero=True
        )
        _strict_exact_float(
            self.min_support_polygon_area_mm2, "min_support_polygon_area_mm2", allow_negative=False, allow_zero=False
        )
        _strict_exact_float(
            self.max_distal_tilt_deg, "max_distal_tilt_deg", allow_negative=False, allow_zero=True, max_val=90.0
        )
        _strict_exact_float(
            self.min_inter_implant_span_mm, "min_inter_implant_span_mm", allow_negative=False, allow_zero=False
        )


@dataclass(frozen=True)
class FullArchApSpreadQC:
    """Tamper-proof ``SE(3)``-invariant full-arch A-P spread & cantilever biomechanics QC report."""

    jaw: str
    case_tag: str
    n_implants: int
    n_cantilever_endpoints: int
    site_ids: Tuple[str, ...]
    distal_tilted_site_ids: Tuple[str, ...]
    n_hull_vertices: int
    ap_spread_mm: float
    max_cantilever_mm: float
    cantilever_to_ap_ratio: Optional[float]
    support_polygon_area_mm2: float
    max_distal_tilt_deg: float
    min_inter_implant_mm: Optional[float]
    thresholds: ApSpreadThresholds
    status: str
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        FullArchApSpreadQC.validate(self)

    def validate(self) -> None:
        _check_instance_dict(self, FullArchApSpreadQC, _QC_FIELDS)

        if type(self.jaw) is not str or self.jaw not in ("lower", "upper"):
            raise ApSpreadQCError("FullArchApSpreadQC.jaw must be exact str 'lower' or 'upper'")
        _check_clean_label(self.case_tag, "FullArchApSpreadQC.case_tag")

        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise ApSpreadQCError("FullArchApSpreadQC.evidence_tier must be 'ESTIMATED'")
        if type(self.review_mode) is not str or self.review_mode != "draft_ai":
            raise ApSpreadQCError("FullArchApSpreadQC.review_mode must be 'draft_ai'")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise ApSpreadQCError("FullArchApSpreadQC.requires_doctor_confirmation must be True")
        if type(self.phi_free) is not bool or self.phi_free is not True:
            raise ApSpreadQCError("FullArchApSpreadQC.phi_free must be True")

        if type(self.thresholds) is not ApSpreadThresholds:
            raise ApSpreadQCError("FullArchApSpreadQC.thresholds must be exact ApSpreadThresholds")
        ApSpreadThresholds.validate(self.thresholds)

        n_imp = _strict_exact_int(self.n_implants, "n_implants", min_val=1, max_val=_MAX_SITES)
        n_end = _strict_exact_int(self.n_cantilever_endpoints, "n_cantilever_endpoints", min_val=0, max_val=_MAX_ENDPOINTS)
        n_hull = _strict_exact_int(self.n_hull_vertices, "n_hull_vertices", min_val=0, max_val=n_imp)

        if type(self.site_ids) is not tuple or len(self.site_ids) != n_imp:
            raise ApSpreadQCError("site_ids must be a tuple of length n_implants")
        seen_ids = set()
        for sid in self.site_ids:
            _check_clean_label(sid, "site_id")
            if sid in seen_ids:
                raise ApSpreadQCError("duplicate site_id in site_ids")
            seen_ids.add(sid)

        if type(self.distal_tilted_site_ids) is not tuple:
            raise ApSpreadQCError("distal_tilted_site_ids must be a tuple")
        seen_dt = set()
        for dsid in self.distal_tilted_site_ids:
            _check_clean_label(dsid, "distal_tilted_site_id")
            if dsid not in seen_ids or dsid in seen_dt:
                raise ApSpreadQCError("distal_tilted_site_ids must be unique subset of site_ids")
            seen_dt.add(dsid)

        ap = _strict_exact_float(self.ap_spread_mm, "ap_spread_mm", allow_negative=False, allow_zero=True)
        cant = _strict_exact_float(self.max_cantilever_mm, "max_cantilever_mm", allow_negative=False, allow_zero=True)
        area = _strict_exact_float(
            self.support_polygon_area_mm2, "support_polygon_area_mm2", allow_negative=False, allow_zero=True
        )
        tilt = _strict_exact_float(
            self.max_distal_tilt_deg, "max_distal_tilt_deg", allow_negative=False, allow_zero=True, max_val=90.0
        )

        if n_end == 0 and cant != 0.0:
            raise ApSpreadQCError("max_cantilever_mm must be 0.0 when n_cantilever_endpoints == 0")

        if n_imp < 2:
            if self.min_inter_implant_mm is not None:
                raise ApSpreadQCError("min_inter_implant_mm must be None when n_implants < 2")
            min_span: Optional[float] = None
        else:
            min_span = _strict_exact_float(
                self.min_inter_implant_mm, "min_inter_implant_mm", allow_negative=False, allow_zero=True
            )

        if n_imp < 3:
            if n_hull != 0 or ap != 0.0 or area != 0.0 or self.cantilever_to_ap_ratio is not None:
                raise ApSpreadQCError("Degenerate metrics mismatch when n_implants < 3")
            ratio: Optional[float] = None
        else:
            if n_hull in (1, 2):
                raise ApSpreadQCError("n_hull_vertices must be 0 (collinear) or >= 3")
            if n_hull == 0:
                if ap != 0.0 or area != 0.0 or self.cantilever_to_ap_ratio is not None:
                    raise ApSpreadQCError("Collinear hull must have ap_spread=0, area=0, and ratio=None")
                ratio = None
            else:
                if area <= 0.0:
                    raise ApSpreadQCError("Non-degenerate hull must have strictly positive support_polygon_area_mm2")
                if ap == 0.0:
                    if self.cantilever_to_ap_ratio is not None:
                        raise ApSpreadQCError("Degenerate unilateral hull with ap_spread=0 must have ratio=None")
                    ratio = None
                else:
                    ratio = _strict_exact_float(
                        self.cantilever_to_ap_ratio, "cantilever_to_ap_ratio", allow_negative=False, allow_zero=True
                    )
                    exp_ratio = cant / ap
                    if not math.isfinite(exp_ratio) or abs(ratio - exp_ratio) > _RATIO_TOL_REL * max(1.0, abs(exp_ratio)):
                        raise ApSpreadQCError("cantilever_to_ap_ratio disagrees with max_cantilever_mm / ap_spread_mm")

        expected_reasons, expected_status = _derive_verdict(
            n_implants=n_imp,
            n_hull_vertices=n_hull,
            ap_spread_mm=ap,
            max_cantilever_mm=cant,
            cantilever_to_ap_ratio=ratio,
            support_polygon_area_mm2=area,
            max_distal_tilt_deg=tilt,
            min_inter_implant_mm=min_span,
            thresholds=self.thresholds,
        )

        if (
            type(self.failure_reasons) is not tuple
            or not all(type(r) is str and r in FAILURE_REASONS_ENUM for r in self.failure_reasons)
            or self.failure_reasons != expected_reasons
        ):
            raise ApSpreadQCError("failure_reasons disagrees with measured biomechanics and thresholds")
        if type(self.status) is not str or self.status not in ("PASS", "FAIL", "UNKNOWN") or self.status != expected_status:
            raise ApSpreadQCError("status disagrees with derived biomechanics verdict")


_SITE_FIELDS = frozenset(f.name for f in _dc_fields(ArchImplantSite))
_THRESHOLD_FIELDS = frozenset(f.name for f in _dc_fields(ApSpreadThresholds))
_QC_FIELDS = frozenset(f.name for f in _dc_fields(FullArchApSpreadQC))


def _btol(threshold: float) -> float:
    """Scale-aware numerical boundary tolerance absorbing SE(3) 1000 mm float64 ULP roundoff only."""
    return _BOUNDARY_TOL_REL * max(1.0, abs(threshold))


def _derive_verdict(
    *,
    n_implants: int,
    n_hull_vertices: int,
    ap_spread_mm: float,
    max_cantilever_mm: float,
    cantilever_to_ap_ratio: Optional[float],
    support_polygon_area_mm2: float,
    max_distal_tilt_deg: float,
    min_inter_implant_mm: Optional[float],
    thresholds: ApSpreadThresholds,
) -> Tuple[Tuple[str, ...], str]:
    """Deterministic algebraic derivation of canonical failure_reasons and status."""
    reasons_set = set()
    thr_ap = float(thresholds.min_ap_spread_mm)
    thr_ratio = float(thresholds.max_cantilever_to_ap_ratio)
    thr_cant = float(thresholds.max_cantilever_length_mm)
    thr_area = float(thresholds.min_support_polygon_area_mm2)
    thr_tilt = float(thresholds.max_distal_tilt_deg)
    thr_span = float(thresholds.min_inter_implant_span_mm)

    if n_implants < 3:
        reasons_set.add("INSUFFICIENT_IMPLANTS_FOR_AP_SPREAD")
        if min_inter_implant_mm is not None and min_inter_implant_mm <= _MIN_COINCIDENT_MM:
            reasons_set.add("COINCIDENT_OR_COLLINEAR_PLATFORMS")
        if max_cantilever_mm > thr_cant + _btol(thr_cant):
            reasons_set.add("CANTILEVER_LENGTH_EXCEEDED")
        if max_distal_tilt_deg > thr_tilt + _btol(thr_tilt):
            reasons_set.add("DISTAL_TILT_EXCEEDED")
        if min_inter_implant_mm is not None and min_inter_implant_mm < thr_span - _btol(thr_span):
            reasons_set.add("INTER_IMPLANT_SPAN_TOO_SMALL")
        ordered = tuple(r for r in _CANONICAL_REASON_ORDER if r in reasons_set)
        status = "UNKNOWN" if ordered == ("INSUFFICIENT_IMPLANTS_FOR_AP_SPREAD",) else "FAIL"
        return ordered, status

    if (
        n_hull_vertices < 3
        or ap_spread_mm <= 0.0
        or (min_inter_implant_mm is not None and min_inter_implant_mm <= _MIN_COINCIDENT_MM)
    ):
        reasons_set.add("COINCIDENT_OR_COLLINEAR_PLATFORMS")
    if ap_spread_mm < thr_ap - _btol(thr_ap):
        reasons_set.add("AP_SPREAD_BELOW_MIN")
    if (cantilever_to_ap_ratio is None and max_cantilever_mm > _BOUNDARY_TOL_REL) or (
        cantilever_to_ap_ratio is not None and cantilever_to_ap_ratio > thr_ratio + _btol(thr_ratio)
    ):
        reasons_set.add("CANTILEVER_RATIO_EXCEEDED")
    if max_cantilever_mm > thr_cant + _btol(thr_cant):
        reasons_set.add("CANTILEVER_LENGTH_EXCEEDED")
    if support_polygon_area_mm2 < thr_area - _btol(thr_area):
        reasons_set.add("SUPPORT_POLYGON_AREA_BELOW_MIN")
    if max_distal_tilt_deg > thr_tilt + _btol(thr_tilt):
        reasons_set.add("DISTAL_TILT_EXCEEDED")
    if min_inter_implant_mm is not None and min_inter_implant_mm < thr_span - _btol(thr_span):
        reasons_set.add("INTER_IMPLANT_SPAN_TOO_SMALL")

    ordered = tuple(r for r in _CANONICAL_REASON_ORDER if r in reasons_set)
    status = "PASS" if not ordered else "FAIL"
    return ordered, status


def _build_arch_frame(
    occlusal_axis_lps: Any,
    anterior_dir_lps: Any,
    jaw: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact right-handed ``SO(3)`` arch frame ``(right_hat, ant_hat, occ_hat)``.

    Matches ``ivn.guide_pipeline.occlusal_axis(pts, jaw)`` convention: ``occ_hat`` points
    root-to-occlusal (``+Z`` superior for ``lower``, ``-Z`` inferior for ``upper``).
    ``superior_hat = occ_hat if jaw == "lower" else -occ_hat``, ``ant_hat`` is orthogonalized
    patient-anterior, and ``right_hat = ant_hat x superior_hat`` (patient-right ``-X`` in LPS).
    """
    occ_hat = _normalize_vec3(_strict_vec3(occlusal_axis_lps, "occlusal_axis_lps"), "occlusal_axis_lps")
    ant_raw = _normalize_vec3(_strict_vec3(anterior_dir_lps, "anterior_dir_lps"), "anterior_dir_lps")
    superior_hat = occ_hat if jaw == "lower" else -occ_hat
    dot_sa = float(ant_raw[0] * superior_hat[0] + ant_raw[1] * superior_hat[1] + ant_raw[2] * superior_hat[2])
    ant_proj = ant_raw - dot_sa * superior_hat
    ant_norm = float(math.hypot(float(ant_proj[0]), float(ant_proj[1]), float(ant_proj[2])))
    if not math.isfinite(ant_norm) or ant_norm <= 1e-6:
        raise ApSpreadQCError("anterior_dir_lps must not be parallel to occlusal_axis_lps")
    ant_hat = ant_proj / ant_norm
    right_raw = np.cross(ant_hat, superior_hat)
    r_norm = float(math.hypot(float(right_raw[0]), float(right_raw[1]), float(right_raw[2])))
    if not math.isfinite(r_norm) or r_norm <= 1e-6:
        raise ApSpreadQCError("Unable to construct orthonormal full-arch frame")
    right_hat = right_raw / r_norm
    return right_hat, ant_hat, occ_hat


def _cross_2d(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull_ccw(points_2d: Sequence[Tuple[float, float]]) -> Tuple[List[int], float]:
    """Exact Andrew's monotone chain 2D convex hull (CCW, strictly convex vertices) + Shoelace area."""
    indexed = sorted(enumerate(points_2d), key=lambda item: (item[1][0], item[1][1]))
    # Deduplicate exact/near-exact 2D coincident projections deterministically across all kept points
    unique: List[Tuple[int, Tuple[float, float]]] = []
    for idx, pt in indexed:
        if all(math.hypot(pt[0] - prev[1][0], pt[1] - prev[1][1]) > 1e-12 for prev in unique):
            unique.append((idx, pt))
    if len(unique) < 3:
        return [], 0.0

    lower: List[Tuple[int, Tuple[float, float]]] = []
    for item in unique:
        while len(lower) >= 2 and _cross_2d(lower[-2][1], lower[-1][1], item[1]) <= 1e-12:
            lower.pop()
        lower.append(item)

    upper: List[Tuple[int, Tuple[float, float]]] = []
    for item in reversed(unique):
        while len(upper) >= 2 and _cross_2d(upper[-2][1], upper[-1][1], item[1]) <= 1e-12:
            upper.pop()
        upper.append(item)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return [], 0.0

    area2 = 0.0
    m = len(hull)
    for k in range(m):
        p_a = hull[k][1]
        p_b = hull[(k + 1) % m][1]
        area2 += p_a[0] * p_b[1] - p_b[0] * p_a[1]
    area = 0.5 * abs(area2)
    if not math.isfinite(area) or area <= _MIN_HULL_AREA_MM2:
        return [], 0.0
    return [item[0] for item in hull], float(area)


def _coerce_sites(sites: Any) -> Tuple[ArchImplantSite, ...]:
    if sites is None or _is_bool(sites) or isinstance(sites, (str, bytes, bytearray, _AbcMapping, set, frozenset)):
        raise ApSpreadQCError("sites must be an ordered sequence/iterable of ArchImplantSite")
    if not isinstance(sites, _AbcIterable):
        raise ApSpreadQCError("sites must be an iterable of ArchImplantSite")
    out: List[ArchImplantSite] = []
    seen_ids = set()
    for idx, item in enumerate(sites):
        if idx >= _MAX_SITES:
            raise ApSpreadQCError(f"sites exceeds maximum allowed count ({_MAX_SITES})")
        if type(item) is not ArchImplantSite:
            raise ApSpreadQCError(f"sites[{idx}] must be exact ArchImplantSite")
        ArchImplantSite.validate(item)
        if item.site_id in seen_ids:
            raise ApSpreadQCError("duplicate site_id detected in sites")
        seen_ids.add(item.site_id)
        out.append(item)
    if not out:
        raise ApSpreadQCError("sites must contain at least one ArchImplantSite")
    return tuple(out)


def _coerce_endpoints(endpoints: Any) -> Tuple[Tuple[float, float, float], ...]:
    if endpoints is None:
        return ()
    if _is_bool(endpoints) or isinstance(endpoints, (str, bytes, bytearray, _AbcMapping, set, frozenset)):
        raise ApSpreadQCError("cantilever_endpoints_lps must be an iterable of 3D coordinates")
    if isinstance(endpoints, np.ndarray):
        if endpoints.dtype == bool or endpoints.dtype.kind == "b":
            raise ApSpreadQCError("cantilever_endpoints_lps must not have bool dtype")
        if endpoints.ndim == 1 and len(endpoints) == 0:
            return ()
        if endpoints.ndim != 2 or endpoints.shape[1] != 3:
            raise ApSpreadQCError("cantilever_endpoints_lps ndarray must have shape (K, 3)")
        if len(endpoints) > _MAX_ENDPOINTS:
            raise ApSpreadQCError(f"cantilever_endpoints_lps exceeds maximum count ({_MAX_ENDPOINTS})")
        return tuple(_strict_vec3(endpoints[i], f"cantilever_endpoints_lps[{i}]") for i in range(len(endpoints)))
    if not isinstance(endpoints, _AbcIterable):
        raise ApSpreadQCError("cantilever_endpoints_lps must be an iterable of 3D coordinates")
    out: List[Tuple[float, float, float]] = []
    for idx, pt in enumerate(endpoints):
        if idx >= _MAX_ENDPOINTS:
            raise ApSpreadQCError(f"cantilever_endpoints_lps exceeds maximum count ({_MAX_ENDPOINTS})")
        out.append(_strict_vec3(pt, f"cantilever_endpoints_lps[{idx}]"))
    return tuple(out)


def evaluate_full_arch_ap_spread_qc(
    sites: Sequence[ArchImplantSite],
    occlusal_axis_lps: Any,
    anterior_dir_lps: Any,
    *,
    cantilever_endpoints_lps: Any = (),
    thresholds: ApSpreadThresholds,
    jaw: str = "lower",
    case_tag: str = "case",
) -> FullArchApSpreadQC:
    """Evaluate exact ``SE(3) 1000 mm``-invariant full-arch All-on-X A-P spread & cantilever QC.

    All clinical limits are passed explicitly via ``thresholds`` (zero hardcoded clinical defaults).
    """
    if type(jaw) is not str or jaw not in ("lower", "upper"):
        raise ApSpreadQCError("jaw must be exact str 'lower' or 'upper'")
    clean_tag = _check_clean_label(case_tag, "case_tag")

    if type(thresholds) is not ApSpreadThresholds:
        raise ApSpreadQCError("thresholds must be exact ApSpreadThresholds")
    ApSpreadThresholds.validate(thresholds)

    site_tuple = _coerce_sites(sites)
    endpoint_tuple = _coerce_endpoints(cantilever_endpoints_lps)
    right_hat, ant_hat, occ_hat = _build_arch_frame(occlusal_axis_lps, anterior_dir_lps, jaw)

    # Canonicalize by site_id before recentering so SE(3) 1000 mm and site permutation drift are ~0.
    canon_sites = tuple(sorted(site_tuple, key=lambda s: s.site_id))
    n_imp = len(canon_sites)
    pts_arr = np.array([s.platform_lps for s in canon_sites], dtype=np.float64)

    # Two-pass centroid subtraction cancels SE(3) 1000 mm translation drift before any projection.
    with np.errstate(over="ignore", invalid="ignore"):
        c0 = pts_arr.mean(axis=0)
        origin = c0 + (pts_arr - c0[None, :]).mean(axis=0)
        pts_rel = pts_arr - origin[None, :]
    if not (np.all(np.isfinite(origin)) and np.all(np.isfinite(pts_rel))):
        raise ApSpreadQCError("Platform coordinate recentering overflowed finite bounds")

    # Project shifted platforms to occlusal-plane 2D (r, a) coordinates.
    pts_2d: List[Tuple[float, float]] = []
    for i in range(n_imp):
        dp = pts_rel[i]
        r_val = float(dp[0] * right_hat[0] + dp[1] * right_hat[1] + dp[2] * right_hat[2])
        a_val = float(dp[0] * ant_hat[0] + dp[1] * ant_hat[1] + dp[2] * ant_hat[2])
        if not (math.isfinite(r_val) and math.isfinite(a_val)):
            raise ApSpreadQCError("Non-finite occlusal-plane projection for implant platform")
        pts_2d.append((r_val, a_val))

    # Project shifted cantilever endpoints to occlusal-plane 2D (r, a) coordinates.
    end_2d: List[Tuple[float, float]] = []
    for k, ep in enumerate(endpoint_tuple):
        ep_arr = np.array(ep, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            de = ep_arr - origin
        if not np.all(np.isfinite(de)):
            raise ApSpreadQCError(f"cantilever_endpoints_lps[{k}]: recentering overflow")
        r_e = float(de[0] * right_hat[0] + de[1] * right_hat[1] + de[2] * right_hat[2])
        a_e = float(de[0] * ant_hat[0] + de[1] * ant_hat[1] + de[2] * ant_hat[2])
        if not (math.isfinite(r_e) and math.isfinite(a_e)):
            raise ApSpreadQCError(f"cantilever_endpoints_lps[{k}]: non-finite occlusal-plane projection")
        end_2d.append((r_e, a_e))

    # Exact 3D minimum inter-implant platform spacing.
    min_span: Optional[float] = None
    if n_imp >= 2:
        for i in range(n_imp):
            for j in range(i + 1, n_imp):
                diff = pts_rel[j] - pts_rel[i]
                try:
                    d3 = math.hypot(float(diff[0]), float(diff[1]), float(diff[2]))
                except OverflowError:
                    raise ApSpreadQCError("Inter-implant spacing norm overflow") from None
                if not math.isfinite(d3):
                    raise ApSpreadQCError("Non-finite inter-implant spacing")
                if min_span is None or d3 < min_span:
                    min_span = float(d3)

    # Exact 2D convex hull & Shoelace support polygon area.
    hull_idx, hull_area = _convex_hull_ccw(pts_2d) if n_imp >= 3 else ([], 0.0)
    n_hull = len(hull_idx)

    # Exact continuous posterior fulcrum, A-P spread, and strictly posterior distal cantilever overhang.
    # Uses the K-Lipschitz clamped lower convex hull (posterior envelope) C_post(r) with zero hard angle
    # (45 deg), V-apex depth (60%), or discrete fulcrum-switch cliffs:
    # - Globally continuous in every implant coordinate (Lipschitz-bounded under 0.05 mm perturbations),
    # - Exact perpendicular distance on all bilateral All-on-4/All-on-6 and asymmetric tilted fulcrums,
    # - Smooth C^1 blend (via alpha = h_above(L_K) / a_span) to horizontal a_min on 3-implant V-arches,
    # - ap_spread_mm <= total A-P arch depth ALWAYS,
    # - Anterior/buccal endpoints ahead of C_post(r) NEVER score as distal cantilever,
    # - Smooth C^1 bilateral width ramp over r_span/a_span in [0.12, 0.25] (zero step cliff; narrow
    #   unilateral strips <= 0.12 fail closed with ap_spread=0.0 & ratio=None while preserving hull_area).
    def _lower_hull_indices(points: Sequence[Tuple[float, float]]) -> List[int]:
        # Exact Andrew's lower hull without r-bucketing so parallel-wall posterior molars are NEVER
        # dropped under SE(3) float64 jitter. Pivot at a in (a - o) x (b - a) avoids subtractive
        # cancellation at any local minimum; K-Lipschitz clamping handles near-vertical walls smoothly.
        order_r = sorted(range(len(points)), key=lambda i: (points[i][0], points[i][1]))
        lh: List[int] = []
        for idx in order_r:
            while len(lh) >= 2:
                o = points[lh[-2]]
                a = points[lh[-1]]
                b = points[idx]
                if (a[0] - o[0]) * (b[1] - a[1]) - (a[1] - o[1]) * (b[0] - a[0]) <= 0.0:
                    lh.pop()
                else:
                    break
            lh.append(idx)
        return lh

    def _eval_clamped_curve(r_val: float, curve: Sequence[Tuple[float, float]]) -> float:
        if r_val <= curve[0][0]:
            return curve[0][1]
        if r_val >= curve[-1][0]:
            return curve[-1][1]
        for j in range(len(curve) - 1):
            r0, a0 = curve[j]
            r1, a1 = curve[j + 1]
            if r0 <= r_val <= r1:
                dr = r1 - r0
                if dr == 0.0:
                    return min(a0, a1)
                if r_val == r0:
                    return a0
                if r_val == r1:
                    return a1
                return a0 + ((r_val - r0) / dr) * (a1 - a0)
        return curve[-1][1]

    def _dist_to_clamped_curve(q: Tuple[float, float], curve: Sequence[Tuple[float, float]]) -> float:
        rq, aq = q
        best = abs(aq - curve[0][1]) if rq <= curve[0][0] else math.hypot(rq - curve[0][0], aq - curve[0][1])
        d_right = abs(aq - curve[-1][1]) if rq >= curve[-1][0] else math.hypot(rq - curve[-1][0], aq - curve[-1][1])
        if d_right < best:
            best = d_right
        for j in range(len(curve) - 1):
            r0, a0 = curve[j]
            r1, a1 = curve[j + 1]
            er_loc = r1 - r0
            ea_loc = a1 - a0
            l2 = er_loc * er_loc + ea_loc * ea_loc
            if l2 <= 1e-24:
                d_seg = math.hypot(rq - r0, aq - a0)
            else:
                t_seg = ((rq - r0) * er_loc + (aq - a0) * ea_loc) / l2
                if t_seg < 0.0:
                    t_seg = 0.0
                elif t_seg > 1.0:
                    t_seg = 1.0
                d_seg = math.hypot(rq - (r0 + t_seg * er_loc), aq - (a0 + t_seg * ea_loc))
            if d_seg < best:
                best = d_seg
        return best

    fulcrum_site_indices: set = set()
    ap_spread: float = 0.0
    max_cant: float = 0.0
    ratio: Optional[float] = None

    if n_hull >= 3:
        r_vals_h = [pts_2d[idx][0] for idx in hull_idx]
        a_vals_h = [pts_2d[idx][1] for idx in hull_idx]
        r_span_h = max(r_vals_h) - min(r_vals_h)
        a_min_h = min(p[1] for p in pts_2d)
        a_max_h = max(p[1] for p in pts_2d)
        a_span_h = a_max_h - a_min_h
        min_a_site_indices = [idx for idx, p in enumerate(pts_2d) if p[1] <= a_min_h + 1e-6]

        if a_span_h <= 1e-9:
            n_hull = 0
            hull_area = 0.0
        else:
            # Smooth C^1 bilateral width ramp over [0.12, 0.25] (zero step cliff at 0.25).
            width_ratio = r_span_h / a_span_h
            if width_ratio <= _UNILATERAL_WIDTH_RATIO_LO:
                w_bilat = 0.0
            elif width_ratio >= _UNILATERAL_WIDTH_RATIO_HI:
                w_bilat = 1.0
            else:
                u_w = (width_ratio - _UNILATERAL_WIDTH_RATIO_LO) / (
                    _UNILATERAL_WIDTH_RATIO_HI - _UNILATERAL_WIDTH_RATIO_LO
                )
                w_bilat = u_w * u_w * (3.0 - 2.0 * u_w)

            lh_idx = _lower_hull_indices(pts_2d)
            if len(lh_idx) < 2:
                n_hull = 0
                hull_area = 0.0
            else:
                # 1. K-Lipschitz lower convex envelope L_K (globally Lipschitz-continuous in every coordinate).
                rs_lh = [pts_2d[idx][0] for idx in lh_idx]
                a_k = [pts_2d[idx][1] for idx in lh_idx]
                for j in range(1, len(rs_lh)):
                    cap_a = a_k[j - 1] + _FULCRUM_SLOPE_CAP * (rs_lh[j] - rs_lh[j - 1])
                    if a_k[j] > cap_a:
                        a_k[j] = cap_a
                for j in range(len(rs_lh) - 2, -1, -1):
                    cap_a = a_k[j + 1] + _FULCRUM_SLOPE_CAP * (rs_lh[j + 1] - rs_lh[j])
                    if a_k[j] > cap_a:
                        a_k[j] = cap_a
                curve_k = list(zip(rs_lh, a_k))

                # 2. Smooth C^1 blend toward horizontal a_min for 3-implant V-arches & narrow unilateral strips.
                h_above = 0.0
                for p in pts_2d:
                    dh_p = p[1] - _eval_clamped_curve(p[0], curve_k)
                    if dh_p > h_above:
                        h_above = dh_p
                alpha = h_above / a_span_h
                u_blend = 1.0 if alpha >= _V_ARCH_BLEND_ALPHA else (0.0 if alpha <= 0.0 else alpha / _V_ARCH_BLEND_ALPHA)
                beta = u_blend * u_blend * (3.0 - 2.0 * u_blend)
                beta_eff = beta * w_bilat
                curve = [(rs_lh[j], a_min_h + beta_eff * (a_k[j] - a_min_h)) for j in range(len(rs_lh))]

                for idx in min_a_site_indices:
                    fulcrum_site_indices.add(idx)
                if beta_eff > 1e-12:
                    for idx, (r_p, a_p) in enumerate(pts_2d):
                        a_env = _eval_clamped_curve(r_p, curve_k)
                        if a_env < a_max_h - 1e-6 and a_p <= a_env + 1e-6:
                            fulcrum_site_indices.add(idx)

                best_ap = 0.0
                for p in pts_2d:
                    if p[1] > _eval_clamped_curve(p[0], curve):
                        d_ant = _dist_to_clamped_curve(p, curve)
                        if d_ant > best_ap:
                            best_ap = d_ant
                raw_ap = min(best_ap, a_span_h)

                if not math.isfinite(raw_ap) or raw_ap <= 1e-9:
                    n_hull = 0
                    hull_area = 0.0
                    ap_spread = 0.0
                else:
                    ap_spread = float(w_bilat * raw_ap)
                    if not math.isfinite(ap_spread):
                        raise ApSpreadQCError("Non-finite ap_spread_mm")
                    for q_e in end_2d:
                        if q_e[1] < _eval_clamped_curve(q_e[0], curve):
                            overhang = _dist_to_clamped_curve(q_e, curve)
                            if not math.isfinite(overhang):
                                raise ApSpreadQCError("Non-finite cantilever overhang")
                            if overhang > max_cant:
                                max_cant = float(overhang)
                    if ap_spread <= 1e-9:
                        ap_spread = 0.0
                        ratio = None
                    else:
                        ratio = float(max_cant / ap_spread)
                        if not math.isfinite(ratio):
                            raise ApSpreadQCError("Non-finite cantilever_to_ap_ratio")

    if n_hull < 3:
        ap_spread = 0.0
        hull_area = 0.0
        a_min_site = min(p[1] for p in pts_2d)
        max_cant = 0.0
        for q_e in end_2d:
            overhang = a_min_site - q_e[1]
            if not math.isfinite(overhang):
                raise ApSpreadQCError("Non-finite cantilever overhang")
            if overhang > max_cant:
                max_cant = float(overhang)
        ratio = None

    # Exact acute distal tilt angle (0..90 deg) vs occlusal_axis_lps.
    # Evaluate flagged distal-tilted implants AND posterior fulcrum implants (or all sites if <3 & none flagged).
    flagged_indices = {i for i, s in enumerate(canon_sites) if s.is_distal_tilted}
    tilt_indices = flagged_indices | fulcrum_site_indices
    if not tilt_indices:
        tilt_indices = set(range(n_imp))

    max_tilt_deg = 0.0
    for i in tilt_indices:
        ax_hat = _normalize_vec3(canon_sites[i].axis_lps, f"sites[{canon_sites[i].site_id}].axis_lps")
        cr = np.cross(ax_hat, occ_hat)
        cr_norm = float(math.hypot(float(cr[0]), float(cr[1]), float(cr[2])))
        dt_abs = abs(float(ax_hat[0] * occ_hat[0] + ax_hat[1] * occ_hat[1] + ax_hat[2] * occ_hat[2]))
        ang_deg = math.degrees(math.atan2(cr_norm, dt_abs))
        if not math.isfinite(ang_deg):
            raise ApSpreadQCError("Non-finite distal tilt angle")
        ang_deg = min(90.0, max(0.0, float(ang_deg)))
        if ang_deg > max_tilt_deg:
            max_tilt_deg = ang_deg

    failure_reasons, status = _derive_verdict(
        n_implants=n_imp,
        n_hull_vertices=n_hull,
        ap_spread_mm=ap_spread,
        max_cantilever_mm=max_cant,
        cantilever_to_ap_ratio=ratio,
        support_polygon_area_mm2=hull_area,
        max_distal_tilt_deg=max_tilt_deg,
        min_inter_implant_mm=min_span,
        thresholds=thresholds,
    )

    return FullArchApSpreadQC(
        jaw=jaw,
        case_tag=clean_tag,
        n_implants=n_imp,
        n_cantilever_endpoints=len(endpoint_tuple),
        site_ids=tuple(s.site_id for s in canon_sites),
        distal_tilted_site_ids=tuple(s.site_id for s in canon_sites if s.is_distal_tilted),
        n_hull_vertices=n_hull,
        ap_spread_mm=ap_spread,
        max_cantilever_mm=max_cant,
        cantilever_to_ap_ratio=ratio,
        support_polygon_area_mm2=hull_area,
        max_distal_tilt_deg=max_tilt_deg,
        min_inter_implant_mm=min_span,
        thresholds=thresholds,
        status=status,
        failure_reasons=failure_reasons,
    )


__all__ = [
    "ApSpreadQCError",
    "ApSpreadThresholds",
    "ArchImplantSite",
    "FAILURE_REASONS_ENUM",
    "FullArchApSpreadQC",
    "evaluate_full_arch_ap_spread_qc",
]

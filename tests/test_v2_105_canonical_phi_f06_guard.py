"""V2-105 exhaustive regression suite for ``ivn.phi_f06_guard``.

Covers 150+ adversarial PHI / DICOM PS3.15 / Vietnamese / NFD / F06 / digit-run /
Unicode / EvilStr / EvilDict / depth-32 / empty-list-DoS / dataclass-dict /
closed-failure-reasons payloads, strict zero-echo verification, and the full
zero-false-positive technical/clinical/Vietnamese/DICOM allowlist.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple

import pytest

import ivn.case_store as case_store
import ivn.phi_f06_guard as guard_mod
from ivn.phi_f06_guard import (
    DICOM_FORBIDDEN_IDENTIFIER_TAGS,
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    has_explicit_phi_text,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)


class _EvilStr(str):
    """Adversarial str subclass that masquerades as a clean identifier."""

    def __str__(self) -> str:
        return "PatientName=NguyenVanA"

    def __repr__(self) -> str:
        return "'PatientName=NguyenVanA'"


class _EvilDict(dict):
    """Adversarial dict subclass whose methods must never be trusted."""

    def items(self):  # type: ignore[override]
        return [("IMP-46", "OK")]


class _EvilList(list):
    """Adversarial list subclass."""


class _EvilTuple(tuple):
    """Adversarial tuple subclass."""


class _EvilFloat(float):
    """Adversarial float subclass."""


class _EvilInt(int):
    """Adversarial int subclass."""


@dataclass(frozen=True)
class _SampleQC:
    status: str
    score: float
    reasons: Tuple[str, ...]


def _assert_zero_echo(exc_msg: str, payload: str, secret_tokens: Tuple[str, ...] = ()) -> None:
    """Assert that NO sensitive substring/slice of the rejected payload leaks into exc_msg."""
    assert payload not in exc_msg
    for tok in secret_tokens:
        assert tok not in exc_msg
    # Guard against partial echo of any >=4-char alphanumeric segment from the payload.
    clean_chunks = [
        ch
        for ch in (
            payload.replace("_", " ")
            .replace("-", " ")
            .replace(".", " ")
            .replace(":", " ")
            .replace("=", " ")
            .replace("/", " ")
            .replace("|", " ")
            .replace(";", " ")
            .split()
        )
        if len(ch) >= 4 and ch.lower() not in {"id", "field", "payload", "code"}
    ]
    for chunk in clean_chunks:
        assert chunk not in exc_msg


# =============================================================================
# 1. API surface, worktree hygiene & DICOM PS3.15 tag sync
# =============================================================================


def test_01_api_surface_and_case_store_dicom_tag_sync() -> None:
    assert issubclass(PhiF06GuardError, ValueError)
    assert DICOM_GEOMETRY_ALLOWLIST_KEYS == frozenset(
        {"image_position_patient_mm", "image_orientation_patient"}
    )
    # Every single DICOM PS3.15 tag in ivn/case_store.py must be covered by the canonical guard.
    expected_tags = case_store._FORBIDDEN_IDENTIFIER_TAGS | case_store._CASE_ID_MATCH_TAGS
    assert expected_tags.issubset(DICOM_FORBIDDEN_IDENTIFIER_TAGS)
    assert Path(guard_mod.__file__).resolve().name == "phi_f06_guard.py"


# =============================================================================
# 2. Strict type, whitespace, max_len, ascii_only & forbidden Unicode categories
# =============================================================================


@pytest.mark.parametrize(
    "bad_obj",
    [
        None,
        123,
        3.14,
        True,
        False,
        b"IMP-46",
        ["IMP-46"],
        {"id": "IMP-46"},
        _EvilStr("IMP-46"),
        _EvilStr("image_position_patient_mm"),
        _EvilStr("NOT FOR CLINICAL USE"),
    ],
)
def test_02a_rejects_non_str_and_evil_str_subclasses(bad_obj: Any) -> None:
    with pytest.raises(PhiF06GuardError) as exc:
        validate_clean_identifier(bad_obj, field_name="site_id")
    assert "INVALID_IDENTIFIER_TYPE" in str(exc.value)
    assert "NguyenVanA" not in str(exc.value)


@pytest.mark.parametrize(
    ("bad_str", "expected_code"),
    [
        ("", "INVALID_IDENTIFIER_WHITESPACE"),
        ("   ", "INVALID_IDENTIFIER_WHITESPACE"),
        (" IMP-46", "INVALID_IDENTIFIER_WHITESPACE"),
        ("IMP-46 ", "INVALID_IDENTIFIER_WHITESPACE"),
        ("A" * 129, "INVALID_IDENTIFIER_LENGTH"),
        ("SITE\u202e46", "FORBIDDEN_UNICODE_CATEGORY"),  # RLO bidi Cf
        ("SITE\u200b46", "FORBIDDEN_UNICODE_CATEGORY"),  # ZWSP Cf
        ("SITE\ufeff46", "FORBIDDEN_UNICODE_CATEGORY"),  # BOM Cf
        ("SITE\u200f46", "FORBIDDEN_UNICODE_CATEGORY"),  # RLM Cf
        ("SITE\x0046", "FORBIDDEN_UNICODE_CATEGORY"),    # NUL Cc
        ("SITE\n46", "FORBIDDEN_UNICODE_CATEGORY"),      # LF Cc
        ("SITE\r46", "FORBIDDEN_UNICODE_CATEGORY"),      # CR Cc
        ("SITE\t46", "FORBIDDEN_UNICODE_CATEGORY"),      # TAB Cc
        ("SITE\x7f46", "FORBIDDEN_UNICODE_CATEGORY"),    # DEL Cc
        ("SITE\u202846", "FORBIDDEN_UNICODE_CATEGORY"),  # Line Separator Zl
        ("SITE\u202946", "FORBIDDEN_UNICODE_CATEGORY"),  # Paragraph Separator Zp
        ("SITE\ue00046", "FORBIDDEN_UNICODE_CATEGORY"),  # Private Use Co
        ("SITE\u037846", "FORBIDDEN_UNICODE_CATEGORY"),  # Unassigned Cn
        ("SITE\ud80046", "FORBIDDEN_UNICODE_CATEGORY"),  # Surrogate Cs
        ("1\u20dd23456789", "FORBIDDEN_UNICODE_CATEGORY"),  # Enclosing mark Me
        ("1\u090323456789", "FORBIDDEN_UNICODE_CATEGORY"),  # Spacing combining mark Mc
        ("D\u20ddO\u20ddB=20000101", "FORBIDDEN_UNICODE_CATEGORY"),  # Me split DOB
        ("M\u20ddR\u20ddN=8899", "FORBIDDEN_UNICODE_CATEGORY"),      # Me split MRN
        ("H\u20ddU", "FORBIDDEN_UNICODE_CATEGORY"),                  # Me split HU
        ("D\u20dd2", "FORBIDDEN_UNICODE_CATEGORY"),                  # Me split D2
        ("G\u20ddV_850", "FORBIDDEN_UNICODE_CATEGORY"),              # Me split GV
        ("SITE_\u03b146", "FORBIDDEN_UNICODE_CATEGORY"),             # Greek script mixing
        ("IMP_\u043646", "FORBIDDEN_UNICODE_CATEGORY"),              # Cyrillic script mixing
    ],
)
def test_02b_rejects_whitespace_length_and_all_forbidden_unicode_categories_zero_echo(
    bad_str: str, expected_code: str
) -> None:
    with pytest.raises(PhiF06GuardError) as exc:
        validate_clean_identifier(bad_str, field_name="implant_id")
    msg = str(exc.value)
    assert expected_code in msg
    if bad_str:
        assert bad_str not in msg


def test_02c_ascii_only_enforced_without_echo() -> None:
    assert validate_clean_identifier("IMP-46", ascii_only=True) == "IMP-46"
    for non_ascii in ("vùng bên:1", "tên:46", "đơn:46", "huấn_luyện_mô_hình"):
        with pytest.raises(PhiF06GuardError) as exc:
            validate_clean_identifier(non_ascii, field_name="ascii_id", ascii_only=True)
        assert "NON_ASCII_CHARACTER_DETECTED" in str(exc.value)
        assert non_ascii not in str(exc.value)


# =============================================================================
# 3. Exhaustive PHI / DICOM / Vietnamese / NFD / Obfuscated Separator Attacks
# =============================================================================

_ADVERSARIAL_PHI_PAYLOADS: List[Tuple[str, Tuple[str, ...]]] = [
    # Obfuscated separator, CamelCase, uppercase, NFD Vietnamese, JSON/quoted
    ("SITE-Pa.tientName-SYN", ("Pa.tientName", "SYN")),
    ("SITEPatientName", ("SITEPatientName", "PatientName")),
    ("SITEPatientID", ("SITEPatientID", "PatientID")),
    ("SITEPATIENTNAME", ("SITEPATIENTNAME",)),
    ("SITEPATIENTID", ("SITEPATIENTID",)),
    ("SITEPATIENTBIRTHDATE", ("SITEPATIENTBIRTHDATE",)),
    ("OtherPatientNames", ("OtherPatientNames",)),
    ("AccessionNumber-TEST", ("AccessionNumber", "TEST")),
    ("StudyID-SYN", ("StudyID",)),
    ("Birth_Date=20000101", ("Birth_Date", "20000101")),
    ("Benh_Nhan_NguyenVanA", ("Benh_Nhan", "NguyenVanA")),
    ("Ho_Va_Ten_TranVanB", ("Ho_Va_Ten", "TranVanB")),
    ("Ngay_Sinh:1985-04-12", ("Ngay_Sinh", "1985-04-12")),
    ("Be\u0323nh nha\u0302n: Tran A", ("Tran",)),
    ("Ho\u0323 te\u0302n: Le B", ("Le",)),
    ("Nga\u0300y sinh: 1990-01-01", ("1990-01-01",)),
    ("Đi\u0323a chi\u0309: 123 Le Loi", ("Le Loi",)),
    ('"PatientName":"SYN"', ("PatientName", "SYN")),
    ("PatientID", ("PatientID",)),
    ("PatientBirthDate", ("PatientBirthDate",)),
    ("myPatientBirthDate=20000101", ("myPatientBirthDate", "20000101")),
    ("xnavPatientName=NguyenVanA", ("xnavPatientName", "NguyenVanA")),
    ("Patient John Doe", ("John", "Doe")),
    ("image_position_patient_mm_NguyenVanA", ("NguyenVanA",)),
    ("IMAGE_POSITION_PATIENT_MM", ("IMAGE_POSITION_PATIENT_MM",)),
    # Prefixed / attached / delimited / digit-both-sides PII/PHI markers
    ("MRN12345", ("MRN12345", "12345")),
    ("DOB19850412", ("DOB19850412", "19850412")),
    ("CCCD012345", ("CCCD012345", "012345")),
    ("CMND012345", ("CMND012345", "012345")),
    ("SSN12345", ("SSN12345", "12345")),
    ("R16MRN12345", ("R16MRN12345", "12345")),
    ("R16DOB19850412", ("R16DOB19850412", "19850412")),
    ("SITEDOB=20000101", ("SITEDOB", "20000101")),
    ("SITEMRN88991", ("SITEMRN88991", "88991")),
    ("CASEDOB=20000101", ("CASEDOB", "20000101")),
    ("casedob=20000101", ("casedob", "20000101")),
    ("casemrn=8899", ("casemrn", "8899")),
    ("MYFULLNAME=NGUYEN", ("MYFULLNAME", "NGUYEN")),
    ("MYNAME=NGUYEN", ("MYNAME", "NGUYEN")),
    ("SITECCCD=12345678", ("SITECCCD", "12345678")),
    ("XDOB=2000", ("XDOB", "2000")),
    ("XMRN=123", ("XMRN",)),
    ("XBN=123", ("XBN",)),
    ("01DOB2000", ("01DOB2000", "2000")),
    ("123SSN4567", ("123SSN4567", "4567")),
    ("091SDT2345", ("091SDT2345", "2345")),
    ("01BN12345", ("01BN12345", "12345")),
    ("A1DOB2", ("A1DOB2",)),
    ("X9BN8", ("X9BN8",)),
    ("20000101DOB", ("20000101DOB", "20000101")),
    ("999SSN", ("999SSN",)),
    ("1234SDT", ("1234SDT",)),
    ("SITE_FIRSTNAME_A", ("FIRSTNAME",)),
    ("SITE_LASTNAME_B", ("LASTNAME",)),
    ("SITE_GIVENNAME_C", ("GIVENNAME",)),
    ("SITE_FAMILYNAME_D", ("FAMILYNAME",)),
    ("SITE_SURNAME_E", ("SURNAME",)),
    ("MYEMAIL=secret", ("MYEMAIL", "secret")),
    ("SITEPHONE=0912", ("SITEPHONE", "0912")),
    ("MYTEL=0912", ("MYTEL", "0912")),
    ("SITEADDRESS=Hanoi", ("SITEADDRESS", "Hanoi")),
    ("SLV_BN:TranVanB", ("TranVanB",)),
    ("PASSPORT_B12345", ("PASSPORT", "B12345")),
    ("BHYT_VN9988", ("BHYT", "VN9988")),
    # Emails, US/VN/Intl phones, SSNs (including slash SSN), filesystem paths
    ("a@b.c", ("a@b.c",)),
    ("dr.nguyen@clinic.vn", ("dr.nguyen", "clinic.vn")),
    ("(415) 555-1234", ("415", "555", "1234")),
    ("415-555-1234", ("415", "555", "1234")),
    ("+84 91 234 5678", ("234", "5678")),
    ("0912345678", ("0912345678",)),
    ("123/45/6789", ("123/45/6789", "6789")),
    ("123-45-6789", ("123-45-6789", "6789")),
    ("C:patient_secret.dcm", ("patient_secret",)),
    ("IMP-C:secret", ("secret",)),
    ("file://localhost/secret.dcm", ("secret.dcm",)),
    ("\\\\server\\share\\patient.stl", ("server", "patient.stl")),
    ("sub/dir/file", ("sub/dir/file",)),
    # Cyrillic / Greek homoglyph PHI spoofs
    ("\u0420atientName", ("atientName",)),
    ("pa\u03c4ient", ("pa\u03c4ient",)),
    ("patie\u03b7t", ("patie\u03b7t",)),
    # AUDIT-V2105 P1-2: Vietnamese Số điện thoại / Căn cước / Chứng minh (NFC & NFD)
    ("S\u1ed1 \u0111i\u1ec7n tho\u1ea1i", ("tho\u1ea1i",)),
    ("So\u0302\u0301 die\u0323\u0302n thoa\u0323i", ("thoa\u0323i",)),
    ("S\u1ed1 \u0111i\u1ec7n tho\u1ea1i: 12345", ("12345",)),
    ("So_dien_thoai=555", ("dien_thoai", "555")),
    ("Can_cuoc_012345", ("Can_cuoc", "012345")),
    ("Chung_minh_012345", ("Chung_minh", "012345")),
    # AUDIT-V2105 P1-2: Dotted / underscored short PII markers
    ("D.O.B=20000101", ("20000101",)),
    ("D_O_B=20000101", ("20000101",)),
    ("M.R.N=88991", ("88991",)),
    ("M_R_N:88991", ("88991",)),
    ("C.C.C.D=12345678", ("12345678",)),
    ("C_M_N_D=12345678", ("12345678",)),
    ("S.S.N=12345678", ("12345678",)),
    ("S.D.T=0912345", ("0912345",)),
    ("B.N=Nguyen", ("Nguyen",)),
]


@pytest.mark.parametrize(("payload", "secret_tokens"), _ADVERSARIAL_PHI_PAYLOADS)
def test_03_blocks_all_phi_email_phone_ssn_path_payloads_zero_echo(
    payload: str, secret_tokens: Tuple[str, ...]
) -> None:
    with pytest.raises(PhiF06GuardError) as exc:
        validate_clean_identifier(payload, field_name="case_label")
    _assert_zero_echo(str(exc.value), payload, secret_tokens)


@pytest.mark.parametrize("dicom_tag", sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS))
def test_04_blocks_every_case_store_dicom_ps315_identifier_tag_raw_and_obfuscated_zero_echo(
    dicom_tag: str,
) -> None:
    mid = max(1, len(dicom_tag) // 2)
    obfuscated = f"SITE-{dicom_tag[:mid]}.{dicom_tag[mid:]}-QA"
    variants = (
        dicom_tag,
        f"SITE_{dicom_tag}=VAL",
        dicom_tag.lower(),
        dicom_tag.upper(),
        obfuscated,
    )
    for variant in variants:
        with pytest.raises(PhiF06GuardError) as exc:
            validate_clean_identifier(variant, field_name="dicom_key")
        msg = str(exc.value)
        assert "PHI_MARKER_DETECTED" in msg
        assert variant not in msg
        assert dicom_tag not in msg


# =============================================================================
# 4. Long Digit Runs (>= 9 digits, NO 12-digit cap) & Strict ISO-8601 UTC
# =============================================================================


@pytest.mark.parametrize(
    "digit_payload",
    [
        "123456789",
        "1234567890123",
        "12345678901234567890",
        "123_456_789_012",
        "123:456:7890",
        "0912:345:678",
        "123;456;7890",
        "123|456|7890",
        "123.456.789",
        "123-456-789-0123",
        "IMP-1234567890123",
        "(123) 456 7890",
        "1\u030123456789",  # combining-mark digit-run split attack
        "1,2,3,4,5,6,7,8,9",  # comma-grouped 9-digit run (AUDIT-V2105 P1-2)
        "2026-04-12T10:30:00.123456Z",  # rejected when allow_iso_utc=False!
    ],
)
def test_05_blocks_all_9plus_digit_runs_without_upper_cap_zero_echo(digit_payload: str) -> None:
    with pytest.raises(PhiF06GuardError) as exc:
        validate_clean_identifier(digit_payload, field_name="tag_id", allow_iso_utc=False)
    msg = str(exc.value)
    assert digit_payload not in msg
    assert "123456" not in msg


def test_06_allow_iso_utc_accepts_only_valid_strict_utc_timestamps() -> None:
    for ok_ts in (
        "2026-04-12T10:30:00Z",
        "2026-04-12T10:30:00.123456Z",
        "2026-04-12T10:30:00+00:00",
        "2026-04-12T10:30:00.5+00:00",
    ):
        assert validate_clean_identifier(ok_ts, field_name="assessed_at", allow_iso_utc=True) == ok_ts

    # Invalid calendar dates (even WITHOUT fractional seconds!), non-UTC offsets, or trailing PHI fail closed.
    for bad_ts in (
        "2026-02-30T00:00:00Z",
        "2026-02-30T10:30:00.123456Z",
        "9999-99-99T99:99:99Z",
        "9999-99-99T99:99:99.123456Z",
        "2026-01-01T00:00:00+07:00",
        "2026-04-12T10:30:00.123456+07:00",
        "2026-04-12T10:30:00-00:00",
        "2026-04-12T10:30:00",
        "\u0662\u0660\u0662\u0666-\u0660\u0664-\u0661\u0662T\u0661\u0660:\u0663\u0660:\u0660\u0660.\u0661\u0662\u0663\u0664\u0665\u0666Z",
        "2026-04-12T10:30:00Z_PatientName",
        "2026-04-12T10:30:00Z_123456789",
    ):
        with pytest.raises(PhiF06GuardError) as exc:
            validate_clean_identifier(bad_ts, field_name="assessed_at", allow_iso_utc=True)
        assert bad_ts not in str(exc.value)


# =============================================================================
# 5. Exhaustive F06 Quantitative Bone-Density / Uncalibrated CBCT HU Claims
# =============================================================================

_ADVERSARIAL_F06_PAYLOADS: List[str] = [
    "H_U",
    "H-U",
    "H U",
    "H.U.",
    "H\u2013U",  # en-dash
    "H\u2212U",  # minus sign
    "H/U",
    "SITE_H_U",
    "SITEH.U.",
    "SITEHU_850",
    "SITEhu_850",
    "SITEhu850",
    "SITEHU850",
    "CROWNHU",
    "HU_CALIBRATED",
    "SITEHU_CALIBRATED",
    "850HU",
    "850 HU",
    "GV_850",
    "GV-850",
    "GV850",
    "850GV",
    "850_GV",
    "GV_MEAN",
    "SITEGV_850",
    "SITEgv_850",
    "SITEGV850",
    "SITE_G_V_850",
    "G_V",
    "G-V",
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
    "D-5",
    "D_5",
    "D.1",
    "D.2",
    "D.3",
    "D.4",
    "D.5",
    "D__2",
    "D - 2",
    "D. 2",
    "D/2",
    "D/5",
    "SITED2",
    "SITEd2",
    "CRNd2",
    "SITED5",
    "Misch",
    "Misch_D2",
    "SITEMISCH",
    "M.i.s.c.h",
    "Lekholm",
    "SITELEKHOLM",
    "Lekholm-Zarb",
    "Zarb",
    "SITEZARB",
    "Hounsfield",
    "SITEHOUNSFIELD",
    "H.o.u.n.s.f.i.e.l.d",
    "H\u00f2unsfield 850",  # NFD diacritic attack
    "Ho\u0300unsfield 850",  # decomposed NFD attack
    "GRAY_850",
    "GREY_850",
    "gray-values",
    "BONE_DENSITY_850",
    "site_density_850",
    "DENSITY_850",
    "b\u00f4ne_d\u00e9nsity_850",  # diacritic bone density attack
    "m\u1eadt \u0111\u1ed9 x\u01b0\u01a1ng",  # Vietnamese mật độ xương
    "mat do xuong",
    "mat_do_xuong_850",
    "ma\u0323\u0302t \u0111o\u0323\u0302 xu\u031bo\u031bng",  # NFD Vietnamese
    "cort",
    "SITE_CORT",
    "trabec",
    "SITE_TRABEC",
    "mineral",
    "SITE_MINERAL",
    "bmd",
    "SITE_BMD",
    "calibrated",
    "SITE_CALIBRATED",
    "\u041d_U",  # Cyrillic H homoglyph
    "\u041dU_850",
    # AUDIT-V2105 P1-3: dot-spaced F06 & Greek/Cyrillic/IPA homoglyphs
    "d.e.n.s.i.t.y",
    "c.o.r.t",
    "b.m.d",
    "H\u03bfu\u03b7sfield_850",
    "850g\u03bd",
    "850\u0261v",
    "\u05012",
]


@pytest.mark.parametrize("f06_payload", _ADVERSARIAL_F06_PAYLOADS)
def test_07_blocks_all_f06_density_and_uncalibrated_hu_claims_zero_echo(f06_payload: str) -> None:
    with pytest.raises(PhiF06GuardError) as exc:
        validate_clean_identifier(f06_payload, field_name="density_tag")
    msg = str(exc.value)
    assert "F06_DENSITY_CLAIM_DETECTED" in msg
    assert f06_payload not in msg


# =============================================================================
# 6. CRITICAL Zero-False-Positive Allowlist (Technical / Clinical / Vietnamese / DICOM)
# =============================================================================

_CLEAN_ALLOWLIST_LABELS: List[str] = [
    "IMP-46",
    "Guide-16",
    "site_16",
    "XNav_F1",
    "guide_lower_36",
    "tooth_16",
    "SITE_LOWER_36",
    "ARCH-U1",
    "QUAD-1",
    # AUDIT-V2105 P1-1: all 10 clean technical IDs ending in D/d + separator + digit + record/coord/accord
    "QUAD_1",
    "ID_1",
    "CAD_2",
    "SITE_ID_4",
    "MOD_1",
    "END_4",
    "SEED_2",
    "BUILD_1",
    "GRID_3",
    "FIELD_1",
    "record",
    "coord",
    "accord",
    "FDI-16",
    "Site-11.A",
    "3D",
    "adobe",
    "ADOBE",
    "vùng bên:1",
    "nguyên nhân:1",
    "tên:46",
    "đơn:46",
    "huấn_luyện_mô_hình",
    "huan_luyen_mo_hinh",
    "thu_nghiem_1",
    "chu_vi_1",
    "thu_1",
    "chu_1",
    "image_position_patient_mm",
    "image_orientation_patient",
    "NOT FOR CLINICAL USE",
    "NOT  FOR CLINICAL USE",
    # NFD decomposed clean Vietnamese labels must also remain clean
    "vu\u0300ng be\u0302n:1",
    "nguye\u0302n nha\u0302n:1",
    "te\u0302n:46",
    "hua\u0302\u0301n_luye\u0323\u0302n_mo\u0302_hi\u0300nh",
]


@pytest.mark.parametrize("clean_label", _CLEAN_ALLOWLIST_LABELS)
def test_08_zero_false_positive_allowlist_passes_cleanly(clean_label: str) -> None:
    assert validate_clean_identifier(clean_label, field_name="site_label", ascii_only=False) == clean_label


# =============================================================================
# 7. validate_clean_nested_payload (JSON depth parity, empty-list DoS, EvilDict/EvilStr)
# =============================================================================


def test_09_nested_payload_validation_dicom_keys_evil_subclasses_depth_and_dos() -> None:
    # Clean nested payload with DICOM geometry keys passes when allow_dicom_geometry_keys=True.
    clean_payload = {
        "site_id": "IMP-46",
        "label": "NOT  FOR CLINICAL USE",
        "note_vi": "vùng bên:1",
        "image_position_patient_mm": [12.5, -4.0, 31.25],
        "image_orientation_patient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "meta": {
            "ok": True,
            "count": 3,
            "empty": None,
            "assessed_at": "2026-04-12T10:00:00.123456Z",
            "tags": ("Guide-16", "thu_nghiem_1", "adobe", "QUAD_1", "SITE_ID_4"),
        },
    }
    validate_clean_nested_payload(clean_payload, allow_dicom_geometry_keys=True, allow_iso_utc=True)

    # P2-2: nested payload rejects invalid/non-UTC ISO timestamps when allow_iso_utc=True,
    # and rejects fractional UTC timestamps when allow_iso_utc=False.
    for bad_nested_ts in ("2026-02-30T00:00:00Z", "2026-01-01T00:00:00+07:00"):
        with pytest.raises(PhiF06GuardError) as exc_nts:
            validate_clean_nested_payload({"assessed_at": bad_nested_ts}, allow_iso_utc=True)
        assert "INVALID_ISO_UTC_TIMESTAMP" in str(exc_nts.value)
        assert bad_nested_ts not in str(exc_nts.value)
    with pytest.raises(PhiF06GuardError):
        validate_clean_nested_payload({"assessed_at": "2026-04-12T10:00:00.123456Z"}, allow_iso_utc=False)

    # Disabling allow_dicom_geometry_keys rejects image_position_patient_mm / image_orientation_patient.
    for dkey in ("image_position_patient_mm", "image_orientation_patient"):
        with pytest.raises(PhiF06GuardError) as exc_dk:
            validate_clean_nested_payload({dkey: [0.0, 0.0, 0.0]}, allow_dicom_geometry_keys=False)
        assert "PHI_MARKER_DETECTED" in str(exc_dk.value)
        assert dkey not in str(exc_dk.value)

    # EvilStr key, EvilStr value, EvilDict, EvilList, EvilTuple, EvilFloat, EvilInt, non-finite floats -> REJECTED.
    for bad_payload in (
        {_EvilStr("IMP-46"): "ok"},
        {"IMP-46": _EvilStr("Guide-16")},
        _EvilDict({"IMP-46": "ok"}),
        {"nested": _EvilDict({"a": 1})},
        {"arr": _EvilList([1, 2])},
        {"tup": _EvilTuple((1, 2))},
        {"f": _EvilFloat(1.0)},
        {"i": _EvilInt(1)},
        {"nan": float("nan")},
        {"inf": float("inf")},
        {"ninf": float("-inf")},
        {"complex": 1 + 2j},
        {"set": {"IMP-46"}},
        {"bytes": b"IMP-46"},
    ):
        with pytest.raises(PhiF06GuardError) as exc_bad:
            validate_clean_nested_payload(bad_payload)
        assert "NguyenVanA" not in str(exc_bad.value)

    # Poisoned key & poisoned value MUST fail with 0 echo.
    with pytest.raises(PhiF06GuardError) as exc_pk:
        validate_clean_nested_payload({"SITEPatientName_Secret": "IMP-46"})
    assert "SITEPatientName_Secret" not in str(exc_pk.value)
    assert "Secret" not in str(exc_pk.value)

    with pytest.raises(PhiF06GuardError) as exc_pv:
        validate_clean_nested_payload({"site_16": ["IMP-46", "SITEHU_850"]})
    assert "SITEHU_850" not in str(exc_pv.value)

    # Exact max_depth=32 parity with JSON: depth 32 passes, depth 33 fails.
    at_32: Any = []
    for _ in range(32):
        at_32 = [at_32]
    validate_clean_nested_payload(at_32, max_depth=32)

    at_33: Any = [at_32]
    with pytest.raises(PhiF06GuardError) as exc_d33:
        validate_clean_nested_payload(at_33, max_depth=32)
    assert "MAX_DEPTH_EXCEEDED" in str(exc_d33.value)

    # Dict leaf at exact depth 32 passes; leaf at depth 33 fails.
    d32: Any = "IMP-46"
    for _ in range(32):
        d32 = {"k": d32}
    validate_clean_nested_payload(d32, max_depth=32)
    with pytest.raises(PhiF06GuardError) as exc_dd33:
        validate_clean_nested_payload({"k": d32}, max_depth=32)
    assert "MAX_DEPTH_EXCEEDED" in str(exc_dd33.value)

    # Empty-list DoS: EVERY container node including empty [] counts against max_nodes.
    empty_lists_ok = [[] for _ in range(99)]  # 1 root + 99 empty = 100 nodes
    validate_clean_nested_payload(empty_lists_ok, max_nodes=100)
    empty_lists_dos = [[] for _ in range(100)]  # 1 root + 100 empty = 101 nodes > 100
    with pytest.raises(PhiF06GuardError) as exc_dos:
        validate_clean_nested_payload(empty_lists_dos, max_nodes=100)
    assert "MAX_NODES_EXCEEDED" in str(exc_dos.value)

    # Cyclic self-referential list terminates cleanly without RecursionError.
    cyc: List[Any] = []
    cyc.append(cyc)
    with pytest.raises(PhiF06GuardError) as exc_cyc:
        validate_clean_nested_payload(cyc, max_depth=32, max_nodes=10_000)
    assert "MAX_DEPTH_EXCEEDED" in str(exc_cyc.value)


# =============================================================================
# 8. validate_strict_dataclass_dict (EvilStr __dict__ key spoofing closure)
# =============================================================================


def test_10_strict_dataclass_dict_blocks_evil_str_keys_and_injected_fields_zero_echo() -> None:
    expected = frozenset({"status", "score", "reasons"})
    ok = _SampleQC(status="PASS", score=1.5, reasons=())
    d = validate_strict_dataclass_dict(ok, expected, label="sample_qc")
    assert type(d) is dict
    assert d == {"status": "PASS", "score": 1.5, "reasons": ()}

    # EvilStr key spoofed into __dict__ (equals "status" & hashes identically, but type is not str!)
    spoofed = _SampleQC(status="PASS", score=1.5, reasons=())
    raw = object.__getattribute__(spoofed, "__dict__")
    raw.pop("status")
    raw[_EvilStr("status")] = "PASS"
    with pytest.raises(PhiF06GuardError) as exc_evil:
        validate_strict_dataclass_dict(spoofed, expected, label="sample_qc")
    assert "INVALID_DATACLASS_DICT" in str(exc_evil.value)
    assert "NguyenVanA" not in str(exc_evil.value)

    # Injected extra PHI attribute -> rejected with 0 echo.
    extra = _SampleQC(status="PASS", score=1.5, reasons=())
    object.__setattr__(extra, "PatientName_SecretAttr", "NguyenVanA")
    with pytest.raises(PhiF06GuardError) as exc_extra:
        validate_strict_dataclass_dict(extra, expected, label="sample_qc")
    assert "INVALID_DATACLASS_DICT" in str(exc_extra.value)
    assert "PatientName_SecretAttr" not in str(exc_extra.value)

    # Missing field -> rejected.
    missing = _SampleQC(status="PASS", score=1.5, reasons=())
    del object.__getattribute__(missing, "__dict__")["score"]
    with pytest.raises(PhiF06GuardError):
        validate_strict_dataclass_dict(missing, expected, label="sample_qc")

    # Non-dataclass, dataclass class itself, property-spoofed __dict__, or dict -> rejected.
    @dataclass
    class _SpoofedDictDC:
        status: str = "PASS"
        score: float = 1.0
        reasons: Tuple[str, ...] = ()

        @property
        def __dict__(self):  # type: ignore[override]
            return {"status": "PASS", "score": 1.0, "reasons": ()}

    # P2-1: Subclass @property or custom descriptor shadowing an expected field MUST fail closed.
    @dataclass(frozen=True)
    class _ShadowPropQC(_SampleQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PatientName=Nguyen"

    class _NonDataDesc:
        def __get__(self, obj: Any, objtype: Any = None) -> str:
            return "PatientName=Nguyen"

    @dataclass(frozen=True)
    class _ShadowNonDataQC(_SampleQC):
        status = _NonDataDesc()  # type: ignore[assignment]

    sh_prop = _ShadowPropQC.__new__(_ShadowPropQC)
    object.__setattr__(sh_prop, "__dict__", {"status": "PASS", "score": 1.0, "reasons": ()}) if False else None
    sh_raw = object.__getattribute__(sh_prop, "__dict__")
    sh_raw.update({"status": "PASS", "score": 1.0, "reasons": ()})
    with pytest.raises(PhiF06GuardError) as exc_sh1:
        validate_strict_dataclass_dict(sh_prop, expected, label="sample_qc")
    assert "INVALID_DATACLASS_DICT" in str(exc_sh1.value)
    assert "Nguyen" not in str(exc_sh1.value)

    sh_nd = _ShadowNonDataQC.__new__(_ShadowNonDataQC)
    object.__getattribute__(sh_nd, "__dict__").update({"status": "PASS", "score": 1.0, "reasons": ()})
    with pytest.raises(PhiF06GuardError) as exc_sh2:
        validate_strict_dataclass_dict(sh_nd, expected, label="sample_qc")
    assert "INVALID_DATACLASS_DICT" in str(exc_sh2.value)

    # expected_type exact match rejects subclasses even without shadowing
    @dataclass(frozen=True)
    class _SubQC(_SampleQC):
        pass

    assert validate_strict_dataclass_dict(ok, expected, label="sample_qc", expected_type=_SampleQC) == d
    with pytest.raises(PhiF06GuardError):
        validate_strict_dataclass_dict(_SubQC("PASS", 1.0, ()), expected, label="sample_qc", expected_type=_SampleQC)

    for bad_inst in (None, _SampleQC, _SpoofedDictDC(), {"status": "PASS", "score": 1.5, "reasons": ()}, "PASS"):
        with pytest.raises(PhiF06GuardError):
            validate_strict_dataclass_dict(bad_inst, expected, label="sample_qc")


# =============================================================================
# 9. validate_closed_failure_reasons (Closed enum allowlist, 0-echo, unique)
# =============================================================================


def test_11_closed_failure_reasons_enforces_exact_tuple_str_uniqueness_and_zero_echo() -> None:
    allowed = frozenset({"MARGIN_BELOW_MIN", "UNDERCUT_EXCEEDS_MAX", "ANGLE_EXCEEDS_MAX"})
    assert validate_closed_failure_reasons((), allowed) == ()
    assert validate_closed_failure_reasons(("MARGIN_BELOW_MIN", "ANGLE_EXCEEDS_MAX"), allowed) == (
        "MARGIN_BELOW_MIN",
        "ANGLE_EXCEEDS_MAX",
    )

    # Reject non-tuple containers, EvilStr items, duplicates, and arbitrary/PHI free-text with 0 echo.
    bad_cases: List[Tuple[Any, Tuple[str, ...]]] = [
        (["MARGIN_BELOW_MIN"], ()),
        ({"MARGIN_BELOW_MIN"}, ()),
        ("MARGIN_BELOW_MIN", ()),
        (_EvilTuple(("MARGIN_BELOW_MIN",)), ()),
        ((_EvilStr("MARGIN_BELOW_MIN"),), ("NguyenVanA",)),
        (("MARGIN_BELOW_MIN", "MARGIN_BELOW_MIN"), ()),
        (("PatientName=NguyenVanA",), ("PatientName", "NguyenVanA")),
        (("Free text clinician note",), ("Free text", "clinician")),
        (("HU_CALIBRATED",), ("HU_CALIBRATED",)),
        ((None,), ()),
    ]
    for bad_reasons, secrets in bad_cases:
        with pytest.raises(PhiF06GuardError) as exc:
            validate_closed_failure_reasons(bad_reasons, allowed, field_name="failure_reasons")
        msg = str(exc.value)
        assert "INVALID_FAILURE_REASONS" in msg
        for s in secrets:
            assert s not in msg


def test_12_v2169r4_unicode_small_caps_digits_colons_variation_selectors_and_explicit_phi_text() -> None:
    """V2-169 R4 parity: canonical guard blocks small-cap, Nd/No digits, ratio colons, and variation selectors (0 echo)."""
    for bad in (
        "P\u1d00tientName-Q7",
        "IMP-\u1d18-Q9",
        "IMP-\u0250-Q9",
        "IMP-\u0131-Q9",
        "xam_\u0668\u0665\u0660",
        "IMP-\u0664\u0666",
        "IMP-\u096a\u096c",
        "IMP-\uff14\uff16",
        "D\u2777_site",
        "C\u2236secret",
        "C\ua789secret",
        "IMP\u223646",
        "IMP\u221546",
        "demo@123.vn",
        "demo@exam\ufe0fple.org",
        "IMP\ufe0f-46",
        "FullName: DEMO-Q7",
        "Passport-TEST42",
        "BN-TEST42",
        "ScheduledProcedureStepID-Q7",
        "PerformedProcedureStepID-Q7",
        "xam_850",
        "x.a.m_850",
        "SITE-X.A.M-850",
        "R46Xam850",
        "xám: 850",
        "grayscale_850",
    ):
        with pytest.raises(PhiF06GuardError) as exc:
            validate_clean_identifier(bad, field_name="id")
        assert bad not in str(exc.value)

    # Preserve clean Vietnamese labels, độ_nghiêng_30, and exam_123.
    for ok in ("độ_nghiêng_30", "Hàm dưới: răng 46", "Vị trí: răng 36", "exam_123", "IMP-46"):
        assert validate_clean_identifier(ok, field_name="id") == ok

    # Free-text explicit PHI detector (used by DICOM narrative/description scanner).
    assert has_explicit_phi_text("PatientName: DEMO-Q7") is True
    assert has_explicit_phi_text("FullName: DEMO-Q7") is True
    assert has_explicit_phi_text("Passport-TEST42") is True
    assert has_explicit_phi_text("demo@exam\ufe0fple.org") is True
    assert has_explicit_phi_text("P\u1d00tientName-Q7") is True
    assert has_explicit_phi_text("PS3.15 Basic Profile") is False
    assert has_explicit_phi_text("CBCT Mandible 0.3mm") is False

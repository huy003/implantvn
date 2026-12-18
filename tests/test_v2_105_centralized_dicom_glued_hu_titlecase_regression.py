"""V2-105 Wave B Batch 2: centralized DICOM 0002/3006, glued-HU/GV and TitleCase Vietnamese regression.

Every adversarial token MUST be rejected fail-closed by ``ivn.phi_f06_guard`` with zero echo;
every clean clinical / Vietnamese TitleCase label MUST pass unchanged.
"""
from __future__ import annotations

import pytest

from ivn.phi_f06_guard import PhiF06GuardError, has_dicom_numeric_tag, validate_clean_identifier

_DICOM_0002_3006_BAD = [
    "(0002,0003)",
    "0002,0003",
    "0002|0003",
    "00020003",
    "0x0002|0x0003",
    "0x0002,0x0003",
    "(0x0002,0x0003)",
    "(0002,0010)",
    "0x3006,0x0024",
    "(3006,0024)",
    "3006,0024",
    "3006|0024",
    "30060024",
    "0x30060024",
    "(3006, 0024)",
]

_GLUED_HU_GV_BAD = [
    "SITEhU",
    "SITEgV",
    "sitehU",
    "sitegV",
    "Thử_SITEhU",
    "Thử_SITEgV",
    "CRNhU_850",
    "bonegV",
    "ThU_1",
    "Sitehu",
    "Sitehu_850",
    "Sitehu850",
    "SiteHu_850",
    "Jawhu",
    "Jawhu_850",
    "localhu",
    "Localhu_850",
    "LOCALHU_850",
    "localHU",
    "bonehu",
    "crestHu",
    "ridgehu_900",
    "RidgeGV",
    "Sitegv_3",
    "Crestgv",
    "BHU",
    "AHU_850",
    "CTHU",
    "CBCTHU",
    "PKHU_850",
    "KHU_850",
    "THU_850",
    "KHu_1",
    "d2bone",
    "D3Bone",
]

_CLEAN_OK = [
    "virtualToothUUID",
    "pathURI",
    "meshVTK",
    "hashUUID",
    "khu_1",
    "thu_2",
    "phu_1",
    "nhu_1",
    "chu_vi_1",
    "Khu_1",
    "Thu_2",
    "Phu_1",
    "Phu_hinh",
    "Chu_vi_1",
    "Nhu_1",
    "Archu",
    "ARCH-U1",
    "thu_nghiem_1",
    "huấn_luyện_mô_hình",
    "Răng_16_đỉnh_múi",
    "exam_123",
    "QUAD_1",
    "SITE_ID_4",
    "R46",
    "FDI-46",
    # SHA-256 style digest with embedded 0002 / 3006 groups must not false-positive.
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "ab0002cd0003ef" + "a1b2c3d4e5f6a7b8c9d0" * 2,
    "2026-12-18",
]


@pytest.mark.parametrize("bad", _DICOM_0002_3006_BAD + _GLUED_HU_GV_BAD)
def test_centralized_guard_rejects_dicom_0002_3006_and_glued_hu_gv_zero_echo(bad: str) -> None:
    with pytest.raises(PhiF06GuardError) as exc:
        validate_clean_identifier(bad, field_name="site_id")
    assert bad not in str(exc.value)


@pytest.mark.parametrize("bad", _DICOM_0002_3006_BAD)
def test_numeric_tag_detector_or_hex_rule_flags_0002_3006(bad: str) -> None:
    # Whichever centralized rule catches it, the identifier gate must fail closed (see above); the public
    # numeric-tag helper additionally flags the separator-delimited / compact forms.
    if any(ch in bad for ch in "|,()") or bad in ("00020003", "30060024"):
        assert has_dicom_numeric_tag(bad) is True


@pytest.mark.parametrize("ok", _CLEAN_OK)
def test_titlecase_vietnamese_and_clean_clinical_ids_still_pass(ok: str) -> None:
    assert validate_clean_identifier(ok, field_name="site_id") == ok

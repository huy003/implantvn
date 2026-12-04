"""Unit tests cho F06 — ivn/bone_quality.py (WP-06 / A9-03)."""
from __future__ import annotations

import json
import unicodedata

import pytest

from ivn.bone_quality import (
    CORTICAL_OPTIONS,
    DEFECT_OPTIONS,
    FIXED_INDICATOR_CODES,
    FIXED_INDICATORS,
    TRABECULAR_OPTIONS,
    BoneQualityAssessment,
    BoneQualityError,
    from_dict,
    reject_quantitative_density,
    to_dict,
    to_json,
    utc_now_iso,
)


def _valid_kwargs(**overrides) -> dict:
    base = {
        "cortical": "thick",
        "trabecular": "dense_visual",
        "defect": "none_observed",
        "notes": "Vỏ xương dày, hướng trục thuận lợi cho phẫu thuật, chủ yếu đủ thể tích.",
        "assessor": "BS. Nguyen Van Mai",
        "assessed_at": "2026-12-05T03:00:00Z",
    }
    base.update(overrides)
    return base


def test_valid_assessment_and_round_trip():
    assessment = BoneQualityAssessment(**_valid_kwargs())
    assert assessment.indicators == dict(FIXED_INDICATORS)
    assert len(assessment.indicators) == 3
    assert assessment.indicators["morphology_assessable"] == "hình thái đánh giá được"
    assert assessment.indicators["quantitative_density_status"] == "mật độ định lượng chưa xác thực"
    assert assessment.indicators["primary_stability_status"] == "độ ổn định không khẳng định từ ảnh"
    assert set(FIXED_INDICATOR_CODES.values()) == {
        "assessable",
        "unvalidated",
        "not_asserted_from_imaging",
    }

    as_dict = to_dict(assessment)
    assert as_dict["indicators"] == dict(FIXED_INDICATORS)
    rebuilt = from_dict(as_dict)
    assert rebuilt == assessment
    assert assessment.to_dict() == as_dict
    assert BoneQualityAssessment.from_dict(as_dict) == assessment

    # from_dict cũng chấp nhận bỏ qua indicators và tự gắn 3 chỉ báo cố định
    minimal = _valid_kwargs()
    assert from_dict(minimal) == assessment

    # JSON UTF-8 giữ nguyên dấu tiếng Việt (ensure_ascii=False)
    raw_json = to_json(assessment)
    assert "hình thái đánh giá được" in raw_json
    assert json.loads(raw_json) == as_dict


def test_controlled_vocabularies_all_accepted():
    for c in CORTICAL_OPTIONS:
        for t in TRABECULAR_OPTIONS:
            for d in DEFECT_OPTIONS:
                item = BoneQualityAssessment(
                    **_valid_kwargs(cortical=c, trabecular=t, defect=d, assessed_at=utc_now_iso())
                )
                assert item.cortical == c
                assert item.trabecular == t
                assert item.defect == d


def test_vietnamese_clinical_notes_no_false_positives():
    notes = (
        "Mào xương hàm dưới đủ dày, hướng trục thuận lợi, chủ yếu xương vỏ. "
        "Chủ yếu xương xốp trung bình, đủ chiều rộng tại khu vực R46. "
        "Hướng đặt implant thuận lợi cho phẫu thuật; thử đánh giá hình thái "
        "và dự kiến thủ thuật nâng xoang kín nếu dùng màng sinh học, như đã trao đổi. "
        "Tiền sử tiểu đường type 2 ổn định; đo torque và ISQ khi cấy thật. "
        "Khớp cắn Angle Class I, sống hàm Kennedy Class II; hình ảnh CBCT 3D rõ nét, "
        "hình 3D 1 răng, mã hồ sơ ID1."
    )
    # Cả dạng NFC lẫn NFD (phổ biến trên macOS) đều không được báo nhầm "hu"
    for form in ("NFC", "NFD"):
        normalized_notes = unicodedata.normalize(form, notes)
        item = BoneQualityAssessment(
            **_valid_kwargs(
                notes=normalized_notes,
                assessor=unicodedata.normalize(form, "BS. Trần Minh Huy"),
                assessed_at="2026-12-05T03:00:00+00:00",
            )
        )
        reject_quantitative_density(to_dict(item))


@pytest.mark.parametrize(
    "bad_key",
    [
        "hu",
        "HU",
        "hu_mean",
        "mean_hu",
        "hounsfield_unit",
        "bone_density_d1",
        "d2_score",
        "misch_class",
        "gray_value_hu",
        "bone_density_hu",
        "misch_d2",
        "lekholm_zarb_1",
        "bone_type_1",
        "bone_density",
        "gray_value",
        "mean_grey",
        "mean_grey_value",
        "roi_gray_value",
        "density",
        "gray-value",
        "grey value",
        "bone_density_score",
        "cbct_density",
    ],
)
def test_rejects_quantitative_keys(bad_key: str):
    with pytest.raises(BoneQualityError):
        reject_quantitative_density({bad_key: 500})

    # Cũng bị từ chối trong cấu trúc lồng nhau
    with pytest.raises(BoneQualityError):
        reject_quantitative_density({"nested": [{"inner": {bad_key: "x"}}]})

    # Và bị từ chối qua from_dict
    payload = _valid_kwargs()
    payload[bad_key] = 500
    with pytest.raises(BoneQualityError):
        from_dict(payload)


@pytest.mark.parametrize(
    "bad_text",
    [
        "hu",
        "HU",
        "d1",
        "D1",
        "D2",
        "D3",
        "D4",
        "D1-D4",
        "D1–D4",
        "D1/D2",
        "type D2",
        "xương loại D3",
        "xương D3",
        "500 HU",
        "500HU",
        "650 HU",
        "800HU",
        "-200HU",
        "Hounsfield",
        "đơn vị hounsfield",
        "hu=400",
        "meanHU=520",
        "huValue: 450",
        "misch_d2",
        "Misch classification",
        "Lekholm-Zarb type II",
        "bone_type_1",
        "xương loại 2",
        "ＨＵ ６５０",
        "loại Ｄ２",
        # I012C regression: format chars (Cf), homoglyphs, combining marks, gray/density, camelCase, Zarb/Q&B/class
        "H\u200bU 500",
        "H\u200cU 500",
        "H\u200dU 500",
        "H\u00adU 500",
        "\ufeffHU 500",
        "D\u200b1",
        "D\u200d2",
        "\u041dU 500",
        "\u0397U 500",
        "H\u0301U 500",
        "D\u03011",
        "grey value",
        "gray value",
        "gray_value=700",
        "density=800",
        "bone density 800",
        "cbct_density=700",
        "D-1",
        "D-4",
        "D 1",
        "D 3",
        "meanHUvalue",
        "meanHu",
        "typeD2",
        "densityD1",
        "H.U.",
        "500 H.U.",
        "H/U",
        "Zarb",
        "Q&B 2",
        "Q&B type II",
        "bone class II",
        "density class 3",
    ],
)
def test_rejects_quantitative_values_and_notes(bad_text: str):
    with pytest.raises(BoneQualityError):
        reject_quantitative_density({"notes": bad_text})

    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(notes=f"Ghi chú: {bad_text}"))

    with pytest.raises(BoneQualityError):
        from_dict(_valid_kwargs(notes=f"Ghi chú: {bad_text}"))


@pytest.mark.parametrize(
    "bad_assessor",
    [
        "",
        "   ",
        "ai",
        "AI",
        "ai_assistant",
        "agent",
        "agent-01",
        "Agent_Neon",
        "llm",
        "LLM",
        "gemini",
        "Gemini Pro",
        "claude",
        "Claude",
        "auto",
        "auto-generated",
        "system",
        "a\u200bi",
        "a\u200di",
        "\u0430i",
        "\u0410I",
        "g\u200bemini",
    ],
)
def test_rejects_ai_and_empty_assessor(bad_assessor: str):
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(assessor=bad_assessor))


def test_accepts_human_assessors_containing_ai_substring():
    for name in ("BS. Mai", "BS. Hai", "BS. Ái", "Dr. Thai", "clinician_01"):
        item = BoneQualityAssessment(**_valid_kwargs(assessor=name))
        assert item.assessor == name


@pytest.mark.parametrize(
    "bad_ts",
    [
        "",
        "2026-12-05",
        "2026-12-05T03:00:00",
        "2026-12-05T03:00:00+07:00",
        "2026-12-05 03:00:00Z",
        "2026-13-45T03:00:00Z",
        "not-a-timestamp",
        None,
    ],
)
def test_rejects_invalid_or_non_utc_timestamps(bad_ts):
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(assessed_at=bad_ts))


def test_rejects_invalid_qualitative_choices():
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(cortical="D1"))
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(cortical="super_thick"))
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(trabecular="dense"))
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(defect="unknown_defect"))
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(notes=123))  # type: ignore[arg-type]


def test_rejects_indicator_override_and_extra_or_missing_keys():
    overridden = dict(FIXED_INDICATORS)
    overridden["quantitative_density_status"] = "validated"
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(indicators=overridden))

    with pytest.raises(BoneQualityError):
        from_dict(_valid_kwargs(indicators=overridden))

    missing_ind = dict(FIXED_INDICATORS)
    missing_ind.pop("primary_stability_status")
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(indicators=missing_ind))

    extra_ind = dict(FIXED_INDICATORS)
    extra_ind["custom_flag"] = "ok"
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(**_valid_kwargs(indicators=extra_ind))

    # Nếu tự ý sửa dict sau khởi tạo, to_dict vẫn fail closed
    item = BoneQualityAssessment(**_valid_kwargs())
    item.indicators["primary_stability_status"] = "high"
    with pytest.raises(BoneQualityError):
        to_dict(item)

    # Extra unexpected key trong from_dict bị từ chối
    with pytest.raises(BoneQualityError):
        from_dict(_valid_kwargs(unexpected_field="abc"))

    # Thiếu trường bắt buộc bị từ chối
    incomplete = _valid_kwargs()
    del incomplete["assessor"]
    with pytest.raises(BoneQualityError):
        from_dict(incomplete)

    with pytest.raises(BoneQualityError):
        from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

    # Khóa không phải str (kể cả trộn int và str) phải raise BoneQualityError chứ không TypeError
    with pytest.raises(BoneQualityError):
        from_dict({1: "x", "cortical": "thick"})  # type: ignore[dict-item]


def test_rejects_quantitative_bytes_and_bytearray():
    with pytest.raises(BoneQualityError):
        reject_quantitative_density({"raw": b"500 HU"})
    with pytest.raises(BoneQualityError):
        reject_quantitative_density(bytearray(b"type D2"))
    reject_quantitative_density({"raw": b"thick cortical bone"})

"""Unit tests cho ivn/explain.py (A9-07 — giải thích tiếng Việt qua report_guard).

Tuyệt đối KHÔNG gọi mạng: toàn bộ bài kiểm sử dụng mock ``llm_fn`` và dữ liệu 100% SYNTHETIC.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from ivn.bone_quality import reject_quantitative_density
from ivn.explain import (
    ExplainError,
    ExplanationResult,
    build_explanation_prompt,
    explain_case,
    render_template_explanation,
)
from ivn.report_guard import check_text
from ivn.schema_validate import validate_case
from scripts.check_portability import scan_file
from tests.test_schema import make_unstarted_case, make_valid_approved_case


def _make_draft_case_with_null_clearance() -> dict[str, Any]:
    """Ca draft_ai có 0.0 trong tọa độ LPS + depth_mm, nhưng khoảng cách ống thần kinh là None."""
    case = make_valid_approved_case()
    case["review_status"] = "draft_ai"
    case["clinician_approval"] = {
        "status": "draft_ai",
        "approved_by": None,
        "approved_at": None,
    }
    case["measurements"][0] = {
        "id": "m-canal-1",
        "type": "clearance_mandibular_canal",
        "review_status": "unmeasured",
        "unit": "mm",
        "value_mm": None,
        "value_after_budget_mm": None,
        "discretization_mm": None,
        "collision": None,
        "interior_overlap": None,
        "contact_within_discretization": None,
        "closest_implant_point_lps": None,
    }
    validate_case(case)
    return case


# ---------------------------------------------------------------------------
# 1. Đầu ra LLM hợp lệ -> đi qua nguyên văn (verbatim)
# ---------------------------------------------------------------------------
def test_valid_llm_clinician_passes_verbatim():
    case = make_valid_approved_case()
    seen_prompts: list[str] = []
    valid_text = (
        "Răng 46: trụ đường kính 4.0 mm, chiều dài 10 mm; khoảng cách tới ống thần kinh 4,65 mm "
        "(dự phòng sai số 1.0 mm, sau dự phòng 3.65 mm); bề rộng sống hàm 4.1 mm; "
        "thể tích ghép dự kiến 72.4 mm³ (0.07 cm³); tổng chi phí dự kiến 25.000.000 VND. "
        "Đây là thông tin hỗ trợ quyết định nội bộ dưới giám sát chuyên gia."
    )

    def mock_llm(prompt: str) -> str:
        seen_prompts.append(prompt)
        return valid_text

    res = explain_case(case, llm_fn=mock_llm, audience="clinician", provider_name="mock-llm")
    assert isinstance(res, ExplanationResult)
    assert res.text == valid_text
    assert res.audience == "clinician"
    assert res.used_fallback is False
    assert res.unverified_numbers == ()
    assert res.provider_name == "mock-llm"
    assert res.validated_case_id == "IVN-SYNTH-R46-001"
    assert check_text(res.text, case) == []
    assert len(seen_prompts) == 1
    assert "IVN-SYNTH-R46-001" in seen_prompts[0]
    assert "không đo được" in seen_prompts[0]


def test_valid_llm_patient_on_approved_case_passes_verbatim():
    case = make_valid_approved_case()
    patient_text = (
        "Tại vị trí R46, bác sĩ đã rà soát kế hoạch trụ 4.0 mm x 10 mm với khoảng cách tới ống thần kinh "
        "4.65 mm và chi phí dự kiến 25.000.000 VND. Thông tin chỉ phục vụ trao đổi cùng bác sĩ điều trị."
    )
    res = explain_case(
        case,
        llm_fn=lambda _: patient_text,
        audience="patient",
        provider_name="mock-patient-llm",
    )
    assert res.text == patient_text
    assert res.audience == "patient"
    assert res.used_fallback is False
    assert res.unverified_numbers == ()
    assert res.provider_name == "mock-patient-llm"
    assert check_text(res.text, case) == []


def test_valid_llm_with_genuine_zero_depth_and_deficit_passes():
    case = make_valid_approved_case()
    text = (
        "Răng 46: tại độ sâu 0 mm, bề rộng xương trước ghép 4.1 mm (thiếu 2.9 mm); "
        "tại độ sâu 6 mm đạt 7.0 mm (thiếu 0 mm)."
    )
    res = explain_case(case, llm_fn=lambda _: text, audience="clinician", provider_name="mock-llm")
    assert res.text == text
    assert res.used_fallback is False
    assert res.unverified_numbers == ()
    assert check_text(res.text, case) == []


def test_valid_llm_with_angle_measurement_passes():
    case = make_valid_approved_case()
    case["measurements"].append(
        {
            "id": "m-ang-1",
            "type": "implant_angulation",
            "review_status": "approved",
            "unit": "deg",
            "value_deg": 12.5,
        }
    )
    validate_case(case)
    text = "Răng 46: góc lệch trục implant đo được 12.5 deg; khoảng cách tới ống thần kinh 4.65 mm."
    res = explain_case(case, llm_fn=lambda _: text, audience="clinician", provider_name="mock-llm")
    assert res.text == text
    assert res.used_fallback is False
    assert check_text(res.text, case) == []


# ---------------------------------------------------------------------------
# 2. Chặn LLM bịa số (report_guard + chống false-pass)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "hallucinated,expected_fragment",
    [
        ("Răng 46: khoảng cách an toàn 2.5 mm so với ống thần kinh.", "2.5 mm"),
        ("Răng 46: tỷ lệ thành công 98% cho kế hoạch này.", "98%"),
        ("Răng 46: tổng chi phí trọn gói 35.000.000 VND.", "35.000.000 VND"),
        ("Răng 46: ước tính khoảng 25 triệu đồng.", "25 triệu"),
        # Chống false-pass: 1 và 76 có trong JSON (quantity=1, n_slices=76) nhưng '%' không có nguồn.
        ("Răng 46: tỷ lệ biến chứng chỉ 1% và tỷ lệ tích hợp 76%.", "1%"),
        # Chống false-pass: R16 sai mã răng FDI (report_guard bỏ qua R16 vì 'R' là \w).
        ("R16: khoảng cách tới ống thần kinh 4.65 mm.", "R16"),
        ("Răng 16: khoảng cách tới ống thần kinh 4.65 mm.", "16"),
        # Chống false-pass: đơn vị ngoài schema với số nguyên nhỏ <= 3.
        ("Răng 46: dự kiến tích hợp xương sau 3 tháng.", "3 tháng"),
        ("Răng 46: khoảng cách tối thiểu 2 cm.", "2 cm"),
        ("Răng 46: góc nghiêng trục 2 deg.", "2 deg"),
        # Chống false-pass: dấu âm bịa khi JSON chỉ có +4.65.
        ("Răng 46: khoảng cách tới ống thần kinh -4.65 mm.", "-4.65 mm"),
        # Bẫy 3 chữ số thập phân của report_guard (0.0724 bị _norm đọc thành 72).
        ("Răng 46: thể tích ghép dự kiến 0.0724 cm³.", "0.072"),
    ],
)
def test_hallucinated_numbers_caught_and_replaced_with_safe_fallback(
    hallucinated: str,
    expected_fragment: str,
):
    case = make_valid_approved_case()
    res = explain_case(
        case,
        llm_fn=lambda _: hallucinated,
        audience="clinician",
        provider_name="mock-hallucinator",
    )
    assert res.used_fallback is True
    assert res.text != hallucinated
    assert any(expected_fragment in tok for tok in res.unverified_numbers), res.unverified_numbers
    assert check_text(res.text, case) == []
    reject_quantitative_density(res.text)


# ---------------------------------------------------------------------------
# 3. Chặn LLM biến null thành "0 mm" -> fallback chứa "không đo được"
# ---------------------------------------------------------------------------
def test_hallucinated_zero_mm_on_unstarted_case_replaced_with_khong_do_duoc():
    case = make_unstarted_case()
    res = explain_case(
        case,
        llm_fn=lambda _: "Khoảng cách tới ống thần kinh là 0 mm, thể tích ghép 0 mm³.",
        audience="clinician",
        provider_name="mock-zero-bug",
    )
    assert res.used_fallback is True
    assert any("0 mm" in tok for tok in res.unverified_numbers)
    assert "không đo được" in res.text
    assert "0 mm" not in res.text
    assert check_text(res.text, case) == []


def test_hallucinated_zero_mm_when_lps_and_depth_have_zero_still_caught():
    """Ngay cả khi 0.0 có mặt trong entry_lps và width_before.depth_mm, 'khoảng cách 0 mm' khi value_mm=None vẫn bị chặn."""
    case = _make_draft_case_with_null_clearance()
    res = explain_case(
        case,
        llm_fn=lambda _: "Răng 46: khoảng cách tới ống thần kinh hàm dưới là 0 mm.",
        audience="clinician",
        provider_name="mock-zero-leak",
    )
    assert res.used_fallback is True
    assert any("0 mm" in tok for tok in res.unverified_numbers)
    assert "không đo được" in res.text
    assert check_text(res.text, case) == []


# ---------------------------------------------------------------------------
# 4. Chặn tuyên bố mật độ xương định lượng HU / D1–D4 (tái dùng ivn.bone_quality)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_bone_text,expect_unverified_650",
    [
        ("Răng 46: chất lượng xương loại D2 (650 HU), khoảng cách 4.65 mm.", True),
        ("Răng 46: chất lượng xương loại D2, khoảng cách tới ống thần kinh 4.65 mm.", False),
        ("Răng 46: phân loại Misch D3, độ ổn định tốt.", False),
        ("Răng 46: mật độ Hounsfield cao, xương loại D\u200b2.", False),
        ("Răng 46: giá trị \u041dU thuận lợi, khoảng cách 4.65 mm.", False),
    ],
)
def test_quantitative_hu_or_d_class_in_llm_output_blocked(
    bad_bone_text: str,
    expect_unverified_650: bool,
):
    case = make_valid_approved_case()
    res = explain_case(
        case,
        llm_fn=lambda _: bad_bone_text,
        audience="clinician",
        provider_name="mock-hu-llm",
    )
    assert res.used_fallback is True
    assert res.text != bad_bone_text
    if expect_unverified_650:
        assert any("650" in tok for tok in res.unverified_numbers)
    assert check_text(res.text, case) == []
    reject_quantitative_density(res.text)


# ---------------------------------------------------------------------------
# 5. Lỗi provider / exception / rỗng / sai kiểu -> fallback an toàn
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "broken_llm",
    [
        lambda _: (_ for _ in ()).throw(RuntimeError("provider timeout")),
        lambda _: (_ for _ in ()).throw(TimeoutError("deadline exceeded")),
        lambda _: "",
        lambda _: "   \n\t  ",
        lambda _: None,  # type: ignore[arg-type,return-value]
        lambda _: 12345,  # type: ignore[arg-type,return-value]
        lambda _: ["not", "a", "str"],  # type: ignore[arg-type,return-value]
    ],
)
def test_llm_errors_and_empty_outputs_fallback_safely(broken_llm: Any):
    case = make_valid_approved_case()
    res = explain_case(
        case,
        llm_fn=broken_llm,
        audience="clinician",
        provider_name="mock-flaky",
    )
    assert res.used_fallback is True
    assert res.unverified_numbers == ()
    assert res.provider_name == "mock-flaky"
    assert res.text.strip() != ""
    assert check_text(res.text, case) == []
    reject_quantitative_density(res.text)


# ---------------------------------------------------------------------------
# 6. Văn mẫu tất định (llm_fn=None & render_template_explanation)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("audience", ["clinician", "patient"])
def test_deterministic_template_mode_for_both_audiences(audience: str):
    case = make_valid_approved_case()
    res = explain_case(case, llm_fn=None, audience=audience, provider_name="ignored-provider")
    assert res.used_fallback is False
    assert res.provider_name == "template"
    assert res.audience == audience
    assert res.unverified_numbers == ()
    assert res.validated_case_id == case["case_id"]
    assert res.text == render_template_explanation(case, audience=audience)
    assert check_text(res.text, case) == []
    reject_quantitative_density(res.text)
    assert "46" in res.text
    assert "4.65 mm" in res.text
    assert "72.4 mm³" in res.text
    assert "25.000.000 VND" in res.text
    assert "không" in res.text.lower()
    assert "lưu ý" in res.text.lower()


def test_template_handles_tricky_case_id_negative_margin_and_unmeasured_fields():
    # Trường hợp 1: case_id chứa nhiều số sau dấu gạch ngang + value_after_budget âm + bone_quality có số lạ.
    case = make_valid_approved_case()
    case["case_id"] = "IVN-2026-0042"
    case["measurements"][0]["value_mm"] = 0.65
    case["measurements"][0]["error_budget_mm"] = 1.0
    case["measurements"][0]["value_after_budget_mm"] = -0.35
    case["measurements"][0]["collision"] = True
    case["augmentation"]["planned_volume_mm3"] = 1.0
    case["augmentation"]["planned_volume_cm3"] = 0.001
    case["bone_quality"]["cortical"] = "Vỏ xương lát cắt số 99 dày vừa"
    validate_case(case)

    for aud in ("clinician", "patient"):
        res = explain_case(case, llm_fn=None, audience=aud)
        assert res.validated_case_id == "IVN-2026-0042"
        assert res.used_fallback is False
        assert check_text(res.text, case) == []
        reject_quantitative_density(res.text)
        # Không để 0.001 cm³ bị làm tròn thành "0 cm³".
        assert "0 cm³" not in res.text

    # Trường hợp 2: ca chưa đo gì cả (unstarted) -> mọi trường thiếu là "không đo được", không có "0 mm".
    unstarted = make_unstarted_case()
    res_unstarted = explain_case(unstarted, llm_fn=None, audience="clinician")
    assert res_unstarted.used_fallback is False
    assert "không đo được" in res_unstarted.text
    assert "0 mm" not in res_unstarted.text
    assert check_text(res_unstarted.text, unstarted) == []
    reject_quantitative_density(res_unstarted.text)


# ---------------------------------------------------------------------------
# 7. Fail-closed TRƯỚC KHI gọi llm_fn (call_count == 0!)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("status", ["not_started", "draft_ai", "under_review", "edited_by_clinician"])
def test_patient_audience_blocked_when_case_not_approved(status: str):
    case = make_unstarted_case() if status == "not_started" else _make_draft_case_with_null_clearance()
    if status in ("under_review", "edited_by_clinician"):
        case["review_status"] = status
        case["clinician_approval"]["status"] = status
    validate_case(case)

    calls = 0

    def spy_llm(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "Không bao giờ được gọi"

    with pytest.raises(ExplainError, match="approved"):
        explain_case(case, llm_fn=spy_llm, audience="patient", require_approved_for_patient=True)
    assert calls == 0

    # Khi chủ động tắt require_approved_for_patient=False thì vẫn chạy bình thường.
    res = explain_case(
        case,
        llm_fn=None,
        audience="patient",
        require_approved_for_patient=False,
    )
    assert res.audience == "patient"
    assert check_text(res.text, case) == []


def test_phi_injection_and_invalid_schema_blocked_before_llm_called():
    calls = 0

    def spy_llm(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "Không được gọi"

    # 1. Chèn khóa PHI ở cấp gốc
    phi_case = make_valid_approved_case()
    phi_case["patient_name"] = "Nguyen Van A"
    with pytest.raises(ExplainError):
        build_explanation_prompt(phi_case, audience="clinician")
    with pytest.raises(ExplainError):
        explain_case(phi_case, llm_fn=spy_llm, audience="clinician")
    assert calls == 0

    # 2. Chèn khóa PHI lồng sâu trong metrics
    nested_phi = make_valid_approved_case()
    nested_phi["options"][0]["metrics"]["sdt"] = "0900000000"
    with pytest.raises(ExplainError):
        explain_case(nested_phi, llm_fn=spy_llm, audience="clinician")
    assert calls == 0

    # 3. Schema không hợp lệ (sai coordinate_frame)
    bad_frame = make_valid_approved_case()
    bad_frame["coordinate_frame"] = "RAS"
    with pytest.raises(ExplainError):
        explain_case(bad_frame, llm_fn=spy_llm, audience="clinician")
    assert calls == 0

    # 4. Vi phạm null != 0 (trường chưa đo lại ghi 0)
    bad_zero = make_unstarted_case()
    bad_zero["measurements"][0]["value_mm"] = 0.0
    with pytest.raises(ExplainError):
        explain_case(bad_zero, llm_fn=spy_llm, audience="clinician")
    assert calls == 0

    # 5. Khóa HU bị cấm trong case JSON
    bad_hu = make_valid_approved_case()
    bad_hu["options"][0]["metrics"]["mean_hu"] = 650
    with pytest.raises(ExplainError):
        explain_case(bad_hu, llm_fn=spy_llm, audience="clinician")
    assert calls == 0


def test_invalid_arguments_raise_explain_error_without_calling_llm():
    case = make_valid_approved_case()
    calls = 0

    def spy_llm(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "ok"

    for bad_aud in ("admin", "doctor", "", "Clinician", None, 123):
        with pytest.raises(ExplainError):
            explain_case(case, llm_fn=spy_llm, audience=bad_aud)  # type: ignore[arg-type]
        with pytest.raises(ExplainError):
            render_template_explanation(case, audience=bad_aud)  # type: ignore[arg-type]
        with pytest.raises(ExplainError):
            build_explanation_prompt(case, audience=bad_aud)  # type: ignore[arg-type]

    with pytest.raises(ExplainError):
        explain_case(case, llm_fn="not-callable")  # type: ignore[arg-type]
    with pytest.raises(ExplainError):
        explain_case(case, provider_name="   ")
    with pytest.raises(ExplainError):
        explain_case(case, require_approved_for_patient="yes")  # type: ignore[arg-type]
    with pytest.raises(ExplainError):
        explain_case("not-a-dict")  # type: ignore[arg-type]

    assert calls == 0


def test_valid_llm_with_space_separated_vnd_and_r16_sinus_case():
    case = make_valid_approved_case()
    case["case_id"] = "IVN-SYNTH-R16-002"
    case["site_fdi"] = 16
    case["measurements"] = [
        {
            "id": "m-rbh-1",
            "type": "rbh",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": 5.4,
            "error_budget_mm": 1.0,
            "value_after_budget_mm": 4.4,
        }
    ]
    case["augmentation"]["type"] = "sinus_lift_crestal"
    validate_case(case)

    valid_text = (
        "R16: chiều cao xương còn lại dưới xoang 5.4 mm (sau dự phòng sai số 4.4 mm); "
        "tổng chi phí dự kiến 25 000 000 VND."
    )
    res = explain_case(case, llm_fn=lambda _: valid_text, audience="clinician", provider_name="mock-r16")
    assert res.text == valid_text
    assert res.used_fallback is False
    assert res.unverified_numbers == ()
    assert check_text(res.text, case) == []

    # Nếu LLM nhầm sang R46 trên ca R16 -> phải bị chặn.
    wrong_site = explain_case(
        case,
        llm_fn=lambda _: "R46: chiều cao xương còn lại 5.4 mm.",
        audience="clinician",
        provider_name="mock-r16",
    )
    assert wrong_site.used_fallback is True
    assert "R46" in wrong_site.unverified_numbers
    assert check_text(wrong_site.text, case) == []

    # Template khi clinician_indicated=False không có 0 mm³.
    no_graft = make_valid_approved_case()
    no_graft["implant"]["graft_type"] = "none"
    no_graft["implant"]["graft_volume_mm3"] = None
    no_graft["augmentation"] = {
        "review_status": "approved",
        "clinician_indicated": False,
        "type": "none",
        "planned_volume_mm3": None,
        "not_a_biological_prediction": True,
    }
    validate_case(no_graft)
    tpl = explain_case(no_graft, llm_fn=None, audience="clinician")
    assert "không chỉ định ghép xương" in tpl.text
    assert "không đo được" in tpl.text
    assert check_text(tpl.text, no_graft) == []


def test_explanation_result_is_frozen_and_input_case_not_mutated():
    case = make_valid_approved_case()
    snapshot = copy.deepcopy(case)
    res = explain_case(case, llm_fn=None, audience="clinician")
    assert case == snapshot
    with pytest.raises(FrozenInstanceError):
        res.text = "tampered"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 8. Kiểm tra tương thích Python 3.9 AST & portability scanner
# ---------------------------------------------------------------------------
def test_python39_ast_and_zero_portability_violations():
    repo_root = Path(__file__).resolve().parent.parent
    explain_path = repo_root / "ivn" / "explain.py"
    test_path = repo_root / "tests" / "test_explain.py"

    for py_path in (explain_path, test_path):
        source = py_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(py_path), feature_version=(3, 9))

    violations = scan_file(explain_path, display_root=repo_root)
    assert violations == [], [v.format() for v in violations]

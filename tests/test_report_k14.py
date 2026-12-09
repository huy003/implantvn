"""Test K14: tầng dữ liệu báo cáo implant (bảng vị trí, cảnh báo, giới hạn). 100% SYNTHETIC."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_report_pdf import (  # noqa: E402
    _extract_pdf_text_lines,
    _make_approved_case,
    _make_partial_unstarted_case,
)

from ivn import report_data as rd  # noqa: E402
from ivn.report_pdf import (  # noqa: E402
    UNMEASURED_TEXT,
    ReportPDFError,
    build_report_sections,
    generate_report_pdf,
)
from ivn.schema_validate import validate_case  # noqa: E402


def _k14_case(metrics=None, constraints=None, stability=None):
    c = _make_approved_case()
    plan = c["options"][0]["plan"]
    plan.update({"manufacturer": "SYNTH-MAKER", "abutment": "ABT-STRAIGHT-3.5", "drill_depth_mm": 12.5})
    c["options"][0]["metrics"] = metrics if metrics is not None else {
        "clearance_canal_effective_mm": 2.759,
        "clearance_canal_path_effective_mm": 2.75,
        "clearance_drill_canal_effective_mm": 1.999,
        "clearance_canal_min_effective_mm": 1.999,
        "pair_min_surface_distance_mm": 6.268,
        "pair_max_axis_angle_deg": 30.001,
        "pair_violation_count": 0,
        "pair_overlap": False,
    }
    c["decision"]["constraints"] = constraints if constraints is not None else [
        {"id": "C1", "metric": "clearance_canal_min_effective_mm", "op": ">=", "value": 2.0, "source": "synthetic-test"},
    ]
    if stability is not None:
        c["qc"]["registration_stability"] = stability
    validate_case(c)
    return c


def _sec(case, sid):
    return {s["id"]: s for s in build_report_sections(case)}[sid]


def _all_text(sec):
    parts = list(sec["notes"]) + [i["value"] for i in sec["items"]]
    for t in sec["tables"]:
        for r in t["rows"]:
            parts += r
    return "\n".join(parts)


def test_floor_is_conservative_direction():
    assert rd.floor_str(2.759) == "2.75"
    assert rd.floor_str(2.75) == "2.75"
    assert rd.floor_str(0.999) == "0.99"
    assert rd.floor_str(-0.001) == "-0.01"          # âm: càng thấp càng bảo thủ
    assert rd.floor_str(0.0) == "0.00"
    assert rd.floor_str(-0.0) == "0.00"
    assert rd.floor_str(-0.2000000000000002) == "-0.20"   # nhiễu dấu phẩy động không dịch ô lưới
    assert rd.floor_str(2.0 - 1e-6) == "1.99"             # sai lệch thật vẫn cắt xuống
    assert rd.ceil_str(30.001) == "30.01"
    for bad in (None, float("nan"), float("inf"), True, "1"):
        assert rd.floor_str(bad) == UNMEASURED_TEXT
    # không bao giờ hiển thị cao hơn giá trị thật
    for v in (1.0000001, 3.14159, 0.005, 12.3449999):
        assert float(rd.floor_str(v)) <= v


def test_site_tables_content_and_floor_and_threshold():
    sec = _sec(_k14_case(), "implant_sites")
    txt = _all_text(sec)
    assert "SYNTH-MAKER / SYNTHETIC-4.0x10" in txt and "ABT-STRAIGHT-3.5" in txt and "12.5 mm" in txt
    assert "4 x 10" in txt or "4.0 x 10" in txt or "4 x 10.0" in txt
    assert "2.75 mm" in txt and "2.76" not in txt     # floor, không làm tròn lên
    assert "1.99 mm (ngưỡng >= 2 mm [C1])" in txt     # cận dưới + ngưỡng người dùng
    assert "(chưa có ngưỡng)" in txt                  # metric không có Constraint
    assert "30.01" in txt                              # góc tối đa cắt lên
    assert "6.26 mm" in txt
    titles = " ".join(t["title"] for t in sec["tables"])
    assert "CẬN DƯỚI BẢO THỦ" in titles


def test_violation_and_not_computable_in_warnings_never_as_pass():
    case = _k14_case(metrics={"clearance_canal_min_effective_mm": 1.5, "clearance_sinus_effective_mm": None})
    case["decision"]["constraints"].append(
        {"id": "C2", "metric": "clearance_sinus_effective_mm", "op": ">=", "value": 1.0, "source": "synthetic-test"})
    case["decision"]["constraints"].append(
        {"id": "C3", "metric": "clearance_drill_canal_effective_mm", "op": ">=", "value": 1.0, "source": "synthetic-test"})
    validate_case(case)
    warn = _sec(case, "safety_warnings")
    rows = warn["tables"][0]["rows"]
    levels = {r[0]: r[3] for r in rows}
    assert any(r[0] == rd.LEVEL_VIOLATION and "C1" in r[3] and "1.5" in r[3] for r in rows)
    assert any(r[0] == rd.LEVEL_NOT_COMPUTABLE and "C2" in r[3] for r in rows)      # None
    assert any(r[0] == rd.LEVEL_NOT_COMPUTABLE and "C3" in r[3] for r in rows)      # thiếu metric
    # vi phạm xếp trước
    assert rows[0][0] == rd.LEVEL_VIOLATION
    assert "KHÔNG phải xác nhận" not in " ".join(warn["notes"])
    assert levels


def test_none_displays_khong_do_duoc_not_zero():
    case = _k14_case(metrics={"clearance_canal_min_effective_mm": None, "clearance_canal_effective_mm": None})
    sec = _sec(case, "implant_sites")
    dist = [t for t in sec["tables"] if t["title"].startswith("Khoảng cách an toàn")][0]
    row = dist["rows"][0]
    assert row[1] == UNMEASURED_TEXT and row[4] == UNMEASURED_TEXT
    assert "0.00" not in " ".join(row)


def test_clean_case_has_no_pass_claim_and_has_disclaimer():
    case = _k14_case(metrics={"clearance_canal_min_effective_mm": 5.0},
                     stability={"stable": True, "reasons": []})
    case["qc"]["registration_ok"] = True
    case["options"][0]["plan"]["longest_drill_length_mm"] = 15.0
    validate_case(case)
    warn = _sec(case, "safety_warnings")
    assert any("KHÔNG phải xác nhận an toàn" in n for n in warn["notes"])
    assert not [r for r in warn["tables"][0]["rows"] if r[0] in (rd.LEVEL_VIOLATION, rd.LEVEL_NOT_COMPUTABLE)] \
        if warn["tables"] else True


def test_registration_unstable_flag():
    case = _k14_case(stability={"stable": False, "reasons": ["tư thế cạnh tranh"]})
    rows = _sec(case, "safety_warnings")["tables"][0]["rows"]
    assert any(r[0] == rd.LEVEL_VIOLATION and "KHÔNG ổn định" in r[3] and "tư thế cạnh tranh" in r[3] for r in rows)
    case2 = _k14_case(stability={"stable": None})
    rows2 = _sec(case2, "safety_warnings")["tables"][0]["rows"]
    assert any(r[0] == rd.LEVEL_NOT_COMPUTABLE and "K13" in r[3] for r in rows2)
    lim = _all_text(_sec(case, "limitations"))
    assert "L-K13-REG" in lim


def test_limitations_single_source_and_conditional():
    case = _k14_case()
    txt = _all_text(_sec(case, "limitations"))
    for lim in rd.KNOWN_LIMITATIONS:
        applies = lim["id"] in {x["id"] for x in rd.applicable_limitations(case)}
        assert (lim["id"] in txt) == applies
    assert "SYNTHETIC" in txt and "L-K7-SHARP" in txt and "L-K10-DRILL" in txt and "L-K10-PAIR" in txt
    assert "L-K13-REG" not in txt


def test_old_cases_still_validate_and_render(tmp_path):
    for case in (_make_approved_case(), _make_partial_unstarted_case()):
        validate_case(case)
        ids = [s["id"] for s in build_report_sections(case)]
        assert {"implant_sites", "safety_warnings", "limitations"} <= set(ids)
    sec = _sec(_make_partial_unstarted_case(), "safety_warnings")
    assert any(r[0] == rd.LEVEL_NOT_COMPUTABLE for r in sec["tables"][0]["rows"])
    out = generate_report_pdf(_make_approved_case(), tmp_path / "old.pdf")
    assert out.is_file()


def test_pdf_contains_k14_tables(tmp_path):
    out = generate_report_pdf(_k14_case(), tmp_path / "k14.pdf")
    lines = " ".join(_extract_pdf_text_lines(out.read_bytes()))
    assert "SYNTH-MAKER" in lines and "Cảnh báo an toàn" in lines and "L-K7-SHARP" in lines


def test_invalid_constraint_is_reported_not_ignored():
    case = _k14_case()
    # op hợp lệ theo schema nhưng giá trị chuỗi với toán tử so sánh -> Constraint ném lỗi
    case["decision"]["constraints"] = [{"id": "CX", "metric": "m", "op": ">=", "value": "abc", "source": "s"}]
    validate_case(case)
    rows = _sec(case, "safety_warnings")["tables"][0]["rows"]
    assert any("CX" in r[3] and r[0] == rd.LEVEL_NOT_COMPUTABLE for r in rows)


def test_schema_rejects_bad_new_fields():
    from ivn.schema_validate import SchemaValidationError
    case = _k14_case()
    bad = copy.deepcopy(case)
    bad["decision"]["constraints"][0]["op"] = "~"
    with pytest.raises(SchemaValidationError):
        validate_case(bad)
    bad = copy.deepcopy(case)
    bad["options"][0]["plan"]["drill_depth_mm"] = 0
    with pytest.raises(SchemaValidationError):
        validate_case(bad)
    with pytest.raises(ReportPDFError):
        build_report_sections(bad)


def test_implant_sites_multi_site():
    case = _k14_case()
    plan = copy.deepcopy(case["options"][0]["plan"])
    case["implant_sites"] = [
        {"fdi": 46, "option_id": "opt-1", "plan": plan, "metrics": {"clearance_canal_min_effective_mm": 3.0}},
        {"fdi": 45, "plan": plan, "metrics": {}},
    ]
    validate_case(case)
    sec = _sec(case, "implant_sites")
    assert [r[0] for r in sec["tables"][0]["rows"]] == ["46", "45"]


def test_drill_depth_vs_longest_drill_and_kind_column():
    case = _k14_case()
    case["options"][0]["plan"]["longest_drill_length_mm"] = 11.0   # ngắn hơn độ sâu 12.5
    validate_case(case)
    sec = _sec(case, "safety_warnings")
    rows = sec["tables"][0]["rows"]
    hit = [r for r in rows if r[2] == rd.KIND_LABELS["drill_depth"]]
    assert hit and hit[0][0] == rd.LEVEL_VIOLATION and "12.5" in hit[0][3] and "11" in hit[0][3]
    drill = [t for t in _sec(case, "implant_sites")["tables"] if t["title"].startswith("Trình tự khoan")][0]
    assert "ÂM" in drill["rows"][0][5] and drill["rows"][0][5].startswith("-1.50 mm")


def test_drilling_table_spare_floor_and_missing_pair_not_computable():
    case = _k14_case()
    case["options"][0]["plan"]["longest_drill_length_mm"] = 15.009
    validate_case(case)
    drill = [t for t in _sec(case, "implant_sites")["tables"] if t["title"].startswith("Trình tự khoan")][0]
    assert drill["rows"][0][5] == "2.50 mm"         # 15.009-12.5=2.509 -> floor 2.50
    case2 = _k14_case()                              # chỉ có drill_depth, thiếu mũi dài nhất
    rows = _sec(case2, "safety_warnings")["tables"][0]["rows"]
    assert any(r[0] == rd.LEVEL_NOT_COMPUTABLE and r[2] == rd.KIND_LABELS["drill_depth"] for r in rows)
    drill2 = [t for t in _sec(case2, "implant_sites")["tables"] if t["title"].startswith("Trình tự khoan")][0]
    assert drill2["rows"][0][4] == UNMEASURED_TEXT and drill2["rows"][0][5] == UNMEASURED_TEXT


def test_unknown_metric_kind_is_shown_not_hidden():
    case = _k14_case(metrics={"clearance_weird_effective_mm": None})
    rows = _sec(case, "safety_warnings")["tables"][0]["rows"]
    assert any("clearance_weird_effective_mm" in r[3] and r[0] == rd.LEVEL_NOT_COMPUTABLE and
               r[2] == rd.KIND_LABELS["other"] for r in rows)


def test_rejected_option_listed_by_constraint_id():
    case = _k14_case()
    case["decision"]["rejected"] = {"opt-9": ["C-X: m=1.5 vi phạm >= 2"]}
    validate_case(case)
    rows = _sec(case, "safety_warnings")["tables"][0]["rows"]
    assert any(r[1] == "PA opt-9" and "C-X" in r[3] for r in rows)

"""Unit tests cho ivn/schema/case.schema.json và ivn/schema_validate.py (A9-02 / I011).

Toàn bộ ca thử là 100% SYNTHETIC — không chứa dữ liệu bệnh nhân.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from ivn.cost import load_price_catalog, present_options, price_option
from ivn.decision import Candidate, Constraint, DecisionConfig, ImplantPlan, Objective, decide
from ivn.geom import phantom as P
from ivn.geom.pipeline import run_case
from ivn.report_guard import allowed_values, check_text, guard
from ivn.review import ALLOWED as REVIEW_ALLOWED
from ivn.schema_validate import (
    ARTIFACT_REVIEW_STATUSES,
    UNMEASURED_STATUSES,
    SchemaValidationError,
    dumps_case,
    load_schema,
    loads_case,
    validate_case,
    validate_case_file,
)


def make_valid_approved_case() -> dict[str, Any]:
    """Tạo một ca synthetic đầy đủ, đã bác sĩ duyệt (R46, CBCT_LPS, mm/VND)."""
    return {
        "schema_version": "1.0.0",
        "case_id": "IVN-SYNTH-R46-001",
        "created_at": "2026-12-05T03:00:00Z",
        "updated_at": "2026-12-05T03:30:00+07:00",
        "data_kind": "SYNTHETIC_PHANTOM",
        "site_fdi": 46,
        "units": {
            "length": "mm",
            "volume": "mm3",
            "angle": "deg",
            "currency": "VND",
        },
        "coordinate_frame": "CBCT_LPS",
        "review_status": "approved",
        "source": {
            "cbct": "1.2.826.0.1.3680043.8.498.10001",
            "pano": "raw/pano/pano.png",
            "pano_source": "radiograph",
            "ios_upper": "raw/ios_upper/ios_upper.stl",
            "ios_lower": "raw/ios_lower/ios_lower.stl",
            "bite": "raw/bite/bite.stl",
            "manifest_sha256": "a" * 64,
        },
        "qc": {
            "input_ok": True,
            "registration_ok": True,
            "risk_structures_reviewed": True,
            "registration_tre_mm": 0.28,
            "mesh_qc_ok": True,
        },
        "anatomy": {
            "bone_segmentation_version": "dentalseg-synth-v1",
            "canal_version": "dentalseg-synth-v1",
            "sinus_version": None,
            "segmentation_review_status": "approved",
        },
        "volume": {
            "spacing_mm": [0.3, 0.25, 0.4],
            "shape_kji": [76, 161, 134],
            "n_slices": 76,
            "frame": "DICOM LPS (mm)",
            "sorted_by": "ImagePositionPatient · normal",
            "gray_values": "rescaled stored values; CBCT gray value ≠ calibrated HU",
        },
        "config": {
            "min_wall_mm": 1.5,
            "error_budget_mm": 1.0,
            "config_source": "SYNTHETIC_DEMO_CONFIG",
            "approved_by": "dr_implant_reviewer",
        },
        "measurements": [
            {
                "id": "m-canal-1",
                "type": "clearance_mandibular_canal",
                "review_status": "approved",
                "unit": "mm",
                "value_mm": 4.65,
                "error_budget_mm": 1.0,
                "value_after_budget_mm": 3.65,
                "discretization_mm": 0.2,
                "collision": False,
                "interior_overlap": False,
                "contact_within_discretization": False,
                "closest_implant_point_lps": [0.0, 0.0, -31.0],
                "definition": "min distance implant envelope surface -> structure mask surface (EDT, LPS mm)",
                "source_segmentation_version": "dentalseg-synth-v1",
            },
            {
                "id": "m-width-crest",
                "type": "ridge_width",
                "review_status": "approved",
                "unit": "mm",
                "value_mm": 4.1,
                "site_plane_id": "plane-crest",
                "source_segmentation_version": "dentalseg-synth-v1",
            },
        ],
        "width_before": [
            {"depth_mm": 0.0, "axis_in_bone": True, "width_mm": 4.1, "required_mm": 7.0, "deficit_mm": 2.9},
            {"depth_mm": 6.0, "axis_in_bone": True, "width_mm": 7.0, "required_mm": 7.0, "deficit_mm": 0.0},
        ],
        "width_after_target": [
            {"depth_mm": 0.0, "axis_in_bone": True, "width_mm": 7.0, "required_mm": 7.0, "deficit_mm": 0.0},
            {"depth_mm": 6.0, "axis_in_bone": True, "width_mm": 7.0, "required_mm": 7.0, "deficit_mm": 0.0},
        ],
        "prosthetic_plan": {
            "crown_mesh_id": "crown-r46-v1",
            "static_occlusion_reviewed": True,
            "review_status": "approved",
        },
        "implant": {
            "review_status": "approved",
            "catalog_ref": "SYNTHETIC-4.0x10",
            "implant_kind": "standard",
            "diameter_mm": 4.0,
            "length_mm": 10.0,
            "entry_lps": [0.0, 0.0, -21.0],
            "platform_lps": [0.0, 0.0, -21.0],
            "apex_lps": [0.0, 0.0, -31.0],
            "axis_lps": [0.0, 0.0, -1.0],
            "graft_type": "gbr",
            "graft_volume_mm3": 72.4,
        },
        "augmentation": {
            "review_status": "approved",
            "clinician_indicated": True,
            "type": "gbr",
            "target_bone_version": "target-v1",
            "planned_volume_mm3": 72.4,
            "planned_volume_cm3": 0.0724,
            "discretization_uncertainty_mm3": 3.2,
            "voxel_count": 2413,
            "voxel_volume_mm3": 0.03,
            "target_removes_existing_bone_voxels": 0,
            "not_a_biological_prediction": True,
            "note": "Mô phỏng hình học dự kiến; không dự đoán sinh học.",
        },
        "bone_quality": {
            "review_status": "approved",
            "indicators": {
                "morphology_assessable": True,
                "quantitative_density_validated": False,
                "primary_stability_claimed_from_image": False,
            },
            "cortical": "Vỏ xương mặt ngoài liên tục, dày vừa theo quan sát MPR",
            "trabecular": "Mạng bè xương quan sát rõ trên lát cắt cắt ngang",
            "defect": "Khuyết nhẹ mặt ngoài vùng mào xương",
            "note": "Đánh giá định tính của bác sĩ; không quy đổi độ xám CBCT sang mật độ định lượng.",
            "evaluated_by": "dr_implant_reviewer",
            "evaluated_at": "2026-12-05T03:15:00Z",
        },
        "options": [
            {
                "id": "opt-1",
                "review_status": "approved",
                "approved": True,
                "plan": {
                    "implant_kind": "standard",
                    "diameter_mm": 4.0,
                    "length_mm": 10.0,
                    "platform_lps": [0.0, 0.0, -21.0],
                    "axis_lps": [0.0, 0.0, -1.0],
                    "graft_type": "gbr",
                    "graft_volume_mm3": 72.4,
                    "catalog_ref": "SYNTHETIC-4.0x10",
                },
                "metrics": {
                    "clearance_canal_mm": 4.65,
                    "graft_volume_mm3": 72.4,
                },
                "items": ["implant_fixture", "abutment_crown"],
                "graft_volume_cm3": 0.0724,
            }
        ],
        "decision": {
            "review_status": "approved",
            "engine_version": "de-0.1",
            "config_version": "cfg-synth-1",
            "config_approved_by": "dr_implant_reviewer",
            "ordering_rule": "front_then_dominance_count_then_input",
            "objectives": [
                {"metric": "clearance_canal_mm", "sense": "max"},
                {"metric": "graft_volume_mm3", "sense": "min"},
            ],
            "rejected": {},
            "fronts": [["opt-1"]],
            "dominated_by": {"opt-1": []},
            "presented": ["opt-1"],
            "selected_option_id": "opt-1",
            "selected_by": "dr_implant_reviewer",
        },
        "cost": {
            "review_status": "approved",
            "currency": "VND",
            "catalog_version": "SYNTH-PRICE-2026",
            "option_id": "opt-1",
            "approved": True,
            "components": [
                {
                    "item": "implant_fixture",
                    "quantity": 1,
                    "unit_price_vnd": 15000000,
                    "subtotal_vnd": 15000000,
                    "is_estimate": False,
                },
                {
                    "item": "abutment_crown",
                    "quantity": 1,
                    "unit_price_vnd": 7000000,
                    "subtotal_vnd": 7000000,
                    "is_estimate": False,
                },
                {
                    "item": "bone_graft_per_0_5cc",
                    "quantity": 1,
                    "unit_price_vnd": 3000000,
                    "subtotal_vnd": 3000000,
                    "is_estimate": True,
                    "planned_graft_volume_cm3": 0.0724,
                    "unit_size_cm3": 0.5,
                },
            ],
            "total_vnd": 25000000,
            "has_uncertain_components": True,
            "budget_vnd": 30000000,
            "within_budget": True,
        },
        "clinician_approval": {
            "status": "approved",
            "approved_by": "dr_implant_reviewer",
            "approved_at": "2026-12-05T03:25:00Z",
            "note": "Đã rà soát lát cắt MPR, ống thần kinh và mô phỏng ghép xương.",
        },
        "price_catalog_version": "SYNTH-PRICE-2026",
        "report_id": "RPT-SYNTH-001",
        "artifacts": [
            {"id": "canal", "kind": "mask", "version": 1, "state": "approved", "depends_on": []},
            {"id": "plan-1", "kind": "implant_plan", "version": 1, "state": "approved", "depends_on": ["canal"]},
            {"id": "report", "kind": "report", "version": 1, "state": "approved", "depends_on": ["plan-1"]},
        ],
    }


def make_unstarted_case() -> dict[str, Any]:
    """Ca mới khởi tạo: toàn bộ trường chưa đo phải là null (không bao giờ 0)."""
    return {
        "schema_version": "1.0.0",
        "case_id": "IVN-SYNTH-NEW-002",
        "created_at": "2026-12-05T03:00:00Z",
        "site_fdi": None,
        "units": {
            "length": "mm",
            "volume": "mm3",
            "angle": "deg",
            "currency": "VND",
        },
        "coordinate_frame": "CBCT_LPS",
        "review_status": "not_started",
        "source": {"cbct": None},
        "qc": {
            "input_ok": None,
            "registration_ok": None,
            "risk_structures_reviewed": None,
            "registration_tre_mm": None,
        },
        "measurements": [
            {
                "type": "ridge_width",
                "value_mm": None,
                "site_plane_id": "plane-1",
                "source_segmentation_version": None,
                "review_status": "pending",
            },
            {
                "type": "clearance_mandibular_canal",
                "value_mm": None,
                "value_after_budget_mm": None,
                "collision": None,
                "review_status": "unmeasured",
            },
        ],
        "implant": None,
        "augmentation": {
            "review_status": "not_started",
            "clinician_indicated": None,
            "type": None,
            "target_bone_version": None,
            "planned_volume_mm3": None,
            "not_a_biological_prediction": True,
        },
        "bone_quality": {
            "review_status": "not_started",
            "indicators": {
                "morphology_assessable": False,
                "quantitative_density_validated": False,
                "primary_stability_claimed_from_image": False,
            },
            "cortical": None,
            "trabecular": None,
            "defect": None,
            "note": None,
            "evaluated_by": None,
            "evaluated_at": None,
        },
        "options": [],
        "decision": None,
        "cost": {
            "review_status": "not_started",
            "currency": "VND",
            "catalog_version": None,
            "total_vnd": None,
        },
        "clinician_approval": {
            "status": "pending",
            "approved_by": None,
            "approved_at": None,
        },
    }


# ---------------------------------------------------------------------------
# 1. Tính hợp lệ của chính file case.schema.json (Draft 2020-12)
# ---------------------------------------------------------------------------
def test_schema_file_is_valid_draft_2020_12():
    schema = load_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert "$defs" in schema
    assert ARTIFACT_REVIEW_STATUSES == set(REVIEW_ALLOWED.keys())

    # Mọi $ref đều tồn tại trong $defs và mọi regex đều biên dịch được, không dùng (?i) ngoài ECMA-262.
    def walk_schema(node: Any) -> None:
        if isinstance(node, dict):
            if "$ref" in node:
                ref = node["$ref"]
                assert ref.startswith("#/$defs/")
                def_name = ref.split("/", 2)[2]
                assert def_name in schema["$defs"], f"Missing $defs/{def_name}"
            if "pattern" in node:
                pat = node["pattern"]
                assert "(?i)" not in pat, "Không dùng (?i) để tương thích ECMA-262 JSON Schema"
                re.compile(pat)
            if "patternProperties" in node:
                for pat_key in node["patternProperties"]:
                    assert "(?i)" not in pat_key, "Không dùng (?i) trong patternProperties"
                    re.compile(pat_key)
            for v in node.values():
                walk_schema(v)
        elif isinstance(node, list):
            for elem in node:
                walk_schema(elem)

    walk_schema(schema)


# ---------------------------------------------------------------------------
# 2. Ca hợp lệ, JSON round-trip & tích hợp report_guard / pipeline / cost / decision
# ---------------------------------------------------------------------------
def test_valid_approved_and_unstarted_cases_pass():
    validate_case(make_valid_approved_case())
    validate_case(make_unstarted_case())


def test_json_roundtrip_and_file_validation(tmp_path: Path):
    case = make_valid_approved_case()
    serialized = dumps_case(case)
    reloaded = loads_case(serialized)
    assert reloaded == case
    validate_case(reloaded)

    # Kiểm tra đọc/ghi UTF-8 qua file
    case_file = tmp_path / "case.json"
    case_file.write_text(serialized, encoding="utf-8")
    loaded_from_file = validate_case_file(case_file)
    assert loaded_from_file == case


def test_report_guard_integration_with_validated_case():
    case = loads_case(dumps_case(make_valid_approved_case()))

    valid_report = (
        "Răng 46: trụ 4.0 mm x 10 mm, khoảng cách tới ống thần kinh 4,65 mm "
        "(sau trừ sai số 3.65 mm), bề rộng sống hàm 4.1 mm, thể tích ghép dự kiến 72.4 mm³; "
        "tổng chi phí 25.000.000 VND. Phương án 1."
    )
    assert check_text(valid_report, case) == []

    fabricated_report = (
        "Răng 46: mật độ xương 850 HU, khoảng cách an toàn 2.5 mm, "
        "tỷ lệ thành công 98%, chi phí 35.000.000 VND."
    )
    bad = check_text(fabricated_report, case)
    assert any("850" in b for b in bad)
    assert any("98" in b for b in bad)
    assert any("2.5" in b for b in bad)
    assert any("35.000.000" in b for b in bad)
    safe_out, flagged = guard(fabricated_report, case, fallback="[dùng văn mẫu chuẩn]")
    assert safe_out == "[dùng văn mẫu chuẩn]"
    assert len(flagged) >= 4


def test_unmeasured_null_does_not_leak_zero_into_report_guard():
    case = make_unstarted_case()
    validate_case(case)
    assert 0.0 not in allowed_values(case)
    bad = check_text("Khoảng cách đo được 0 mm, thể tích ghép 0 mm³.", case)
    assert len(bad) == 2


def test_integration_with_pipeline_decision_and_cost(tmp_path: Path):
    P.write_phantom(tmp_path)
    pipe = run_case(tmp_path, min_wall_mm=1.5, error_budget_mm=1.0)
    clr = dict(pipe["measurements"][0])
    clr["review_status"] = "draft_ai"

    aug = {k: v for k, v in pipe["augmentation"].items() if k != "naive_center_sampling_mm3"}
    aug["review_status"] = "draft_ai"
    aug["clinician_indicated"] = True
    aug["type"] = "gbr"

    plan = ImplantPlan(
        implant_kind="standard",
        diameter_mm=pipe["implant"]["diameter_mm"],
        length_mm=pipe["implant"]["length_mm"],
        platform_lps=(0.0, 0.0, -21.0),
        axis_lps=(0.0, 0.0, -1.0),
        graft_type="gbr",
        graft_volume_mm3=aug["planned_volume_mm3"],
        catalog_ref=pipe["implant"]["catalog_ref"],
    )
    cand = Candidate(
        id="opt-1",
        plan=plan,
        metrics={"clearance_canal_mm": clr["value_mm"], "graft_volume_mm3": aug["planned_volume_mm3"]},
    )
    dcfg = DecisionConfig(
        version="cfg-test-1",
        approved_by="SYNTHETIC-REVIEWER-1",
        constraints=(Constraint("c1", "clearance_canal_mm", ">=", 2.0, source="demo_test"),),
        objectives=(Objective("clearance_canal_mm", "max"), Objective("graft_volume_mm3", "min")),
    )
    dres = decide([cand], dcfg)

    cat = load_price_catalog(
        {
            "version": "PRICE-SYNTH-1",
            "currency": "VND",
            "valid_from": "2026-01-01",
            "valid_to": "2026-12-31",
            "items": {"implant_fixture": 15000000, "bone_graft_per_0_5cc": 3000000},
        },
        today="2026-12-05",
    )
    priced = present_options(
        [price_option({"id": "opt-1", "approved": True, "items": ["implant_fixture"], "graft_volume_cm3": aug["planned_volume_cm3"]}, cat)],
        budget_vnd=20000000,
    )[0]

    case = make_unstarted_case()
    case["case_id"] = pipe["case_id"]
    case["data_kind"] = pipe["data_kind"]
    case["site_fdi"] = 46
    case["review_status"] = "draft_ai"
    case["source"] = pipe["source"]
    case["volume"] = {**pipe["volume"], "spacing_mm": list(pipe["volume"]["spacing_mm"])}
    case["config"] = {**pipe["config"], "approved_by": "dr_implant"}
    case["measurements"] = [clr]
    case["width_before"] = pipe["width_before"]
    case["width_after_target"] = pipe["width_after_target"]
    case["implant"] = {
        "review_status": "draft_ai",
        "diameter_mm": pipe["implant"]["diameter_mm"],
        "length_mm": pipe["implant"]["length_mm"],
        "catalog_ref": pipe["implant"]["catalog_ref"],
    }
    case["augmentation"] = aug
    case["implant_candidates"] = [cand.to_dict()]
    case["options"] = [
        {
            "id": "opt-1",
            "review_status": "approved",
            "approved": True,
            "plan": plan.to_dict(),
            "metrics": cand.to_dict()["metrics"],
            "cost_summary": priced,
        }
    ]
    case["decision"] = {"review_status": "draft_ai", "config_approved_by": "dr_implant", **dres.to_dict()}
    case["cost"] = {
        "review_status": "draft_ai",
        "currency": priced["currency"],
        "catalog_version": priced["catalog_version"],
        "option_id": priced["id"],
        "approved": priced["approved"],
        "components": priced["components"],
        "total_vnd": priced["total_vnd"],
        "has_uncertain_components": priced["has_uncertain_components"],
        "within_budget": priced["within_budget"],
    }

    reloaded = loads_case(dumps_case(case))
    assert check_text(f"Răng 46, clearance {clr['value_mm']} mm, tổng {priced['total_vnd']} VND.", reloaded) == []


def test_legitimate_measured_collision_zero_passes():
    """Khi đã đo thực sự và có va chạm (collision=True, review_status='draft_ai'), value_mm=0.0 là hợp lệ."""
    case = make_unstarted_case()
    case["review_status"] = "draft_ai"
    case["measurements"] = [
        {
            "type": "clearance_mandibular_canal",
            "review_status": "draft_ai",
            "value_mm": 0.0,
            "collision": True,
            "interior_overlap": False,
        }
    ]
    validate_case(case)


# ---------------------------------------------------------------------------
# 3. Thiếu schema_version / sai case_id / sai coordinate_frame / sai datetime
# ---------------------------------------------------------------------------
def test_missing_or_invalid_schema_version_rejected():
    case = make_valid_approved_case()
    del case["schema_version"]
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_case(case)
    assert any("schema_version" in e for e in exc_info.value.errors)

    for bad_ver in ("", "1.0", "v1.0.0", 1, None):
        c2 = make_valid_approved_case()
        c2["schema_version"] = bad_ver
        with pytest.raises(SchemaValidationError):
            validate_case(c2)


@pytest.mark.parametrize("bad_id", ["Nguyen_Van_A", "case-001", "IVN-", "IVN-001\n", "", None])
def test_invalid_case_id_rejected(bad_id: Any):
    case = make_valid_approved_case()
    case["case_id"] = bad_id
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_case(case)
    assert any("case_id" in e for e in exc_info.value.errors)


@pytest.mark.parametrize("bad_frame", ["RAS", "CBCT_RAS", "LPS", "DICOM_LPS", "", None])
def test_wrong_coordinate_frame_rejected(bad_frame: Any):
    case = make_valid_approved_case()
    case["coordinate_frame"] = bad_frame
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_case(case)
    assert any("coordinate_frame" in e for e in exc_info.value.errors)


@pytest.mark.parametrize("bad_fdi", [0, 1, 19, 49, 99, -46, True, "46"])
def test_invalid_site_fdi_rejected(bad_fdi: Any):
    case = make_valid_approved_case()
    case["site_fdi"] = bad_fdi
    with pytest.raises(SchemaValidationError):
        validate_case(case)


@pytest.mark.parametrize("bad_dt", ["2026-02-30T00:00:00Z", "2026-13-01T00:00:00Z", "2026-12-05", "not-a-date"])
def test_invalid_iso_datetime_rejected(bad_dt: str):
    case = make_valid_approved_case()
    case["created_at"] = bad_dt
    with pytest.raises(SchemaValidationError):
        validate_case(case)


# ---------------------------------------------------------------------------
# 4. Đơn vị sai hoặc không xác định (cm, in, HU, USD, ml...)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c["units"].__setitem__("length", "cm"),
        lambda c: c["units"].__setitem__("length", "in"),
        lambda c: c["units"].__setitem__("length", "HU"),
        lambda c: c["units"].__setitem__("volume", "ml"),
        lambda c: c["units"].__setitem__("angle", "rad"),
        lambda c: c["units"].__setitem__("currency", "USD"),
        lambda c: c["units"].__setitem__("density", "HU"),
        lambda c: c.__setitem__("units", "cm"),
        lambda c: c.__setitem__("units", "in"),
        lambda c: c.__setitem__("units", "HU"),
        lambda c: c["measurements"][0].__setitem__("unit", "cm"),
        lambda c: c["measurements"][0].__setitem__("unit", "in"),
        lambda c: c["measurements"][0].__setitem__("unit", "HU"),
        lambda c: c["measurements"][0].__setitem__("unit", "cm3"),
        lambda c: c["cost"].__setitem__("currency", "USD"),
    ],
)
def test_wrong_or_unknown_units_rejected(mutator):
    case = make_valid_approved_case()
    mutator(case)
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_case(case)
    assert exc_info.value.errors


# ---------------------------------------------------------------------------
# 5. Thực thi nghiêm null != 0 ở trường chưa đo
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("status", sorted(UNMEASURED_STATUSES))
@pytest.mark.parametrize("zero_val", [0, 0.0])
def test_unmeasured_measurement_with_zero_rejected_and_null_passes(status: str, zero_val: int | float):
    case = make_unstarted_case()
    case["measurements"] = [
        {"type": "clearance_mandibular_canal", "review_status": status, "value_mm": zero_val}
    ]
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_case(case)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_info.value.errors)

    # Đổi sang None -> hợp lệ
    case["measurements"][0]["value_mm"] = None
    validate_case(case)


def test_unmeasured_measurement_with_nonzero_number_rejected():
    case = make_unstarted_case()
    case["measurements"] = [
        {"type": "ridge_width", "review_status": "unmeasured", "value_mm": 5.2}
    ]
    with pytest.raises(SchemaValidationError):
        validate_case(case)


def test_unmeasured_augmentation_implant_cost_width_qc_zero_rejected():
    # Augmentation chưa đo nhưng planned_volume_mm3 = 0.0
    c_aug = make_unstarted_case()
    c_aug["augmentation"]["planned_volume_mm3"] = 0.0
    with pytest.raises(SchemaValidationError) as exc_aug:
        validate_case(c_aug)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_aug.value.errors)

    # Augmentation không chỉ định ghép nhưng để 0 thay vì null
    c_aug2 = make_valid_approved_case()
    c_aug2["augmentation"] = {
        "review_status": "approved",
        "clinician_indicated": False,
        "type": "none",
        "planned_volume_mm3": 0,
        "not_a_biological_prediction": True,
    }
    with pytest.raises(SchemaValidationError) as exc_aug2:
        validate_case(c_aug2)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_aug2.value.errors)
    c_aug2["augmentation"]["planned_volume_mm3"] = None
    validate_case(c_aug2)

    # Implant chưa đo nhưng diameter_mm = 0
    c_imp = make_unstarted_case()
    c_imp["implant"] = {"review_status": "not_started", "diameter_mm": 0, "length_mm": None}
    with pytest.raises(SchemaValidationError) as exc_imp:
        validate_case(c_imp)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_imp.value.errors)
    c_imp["implant"]["diameter_mm"] = None
    validate_case(c_imp)

    # Cost chưa tính nhưng total_vnd = 0
    c_cost = make_unstarted_case()
    c_cost["cost"]["total_vnd"] = 0
    with pytest.raises(SchemaValidationError) as exc_cost:
        validate_case(c_cost)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_cost.value.errors)

    # Width profile: trục ngoài xương (axis_in_bone=False) mà width_mm=0.0 -> lỗi; None -> pass
    c_width = make_unstarted_case()
    c_width["width_before"] = [{"depth_mm": 0.0, "axis_in_bone": False, "width_mm": 0.0, "deficit_mm": None}]
    with pytest.raises(SchemaValidationError) as exc_w:
        validate_case(c_width)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_w.value.errors)
    c_width["width_before"][0]["width_mm"] = None
    validate_case(c_width)

    # QC: registration_ok=None mà registration_tre_mm=0.0 -> lỗi
    c_qc = make_unstarted_case()
    c_qc["qc"]["registration_tre_mm"] = 0.0
    with pytest.raises(SchemaValidationError) as exc_qc:
        validate_case(c_qc)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_qc.value.errors)


# ---------------------------------------------------------------------------
# 6. Giá trị số không hữu hạn (NaN / Inf / -Inf)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_rejected(bad_float: float):
    case = make_valid_approved_case()
    case["measurements"][0]["value_mm"] = bad_float
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_case(case)
    assert any("không hữu hạn" in e for e in exc_info.value.errors)

    case_nested = make_valid_approved_case()
    case_nested["options"][0]["metrics"]["extra_metric"] = bad_float
    with pytest.raises(SchemaValidationError):
        validate_case(case_nested)


def test_raw_json_nan_and_infinity_rejected_by_loader(tmp_path: Path):
    raw = dumps_case(make_valid_approved_case()).replace("4.65", "NaN", 1)
    with pytest.raises(SchemaValidationError):
        loads_case(raw)

    bad_file = tmp_path / "nan_case.json"
    bad_file.write_text(raw, encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        validate_case_file(bad_file)


# ---------------------------------------------------------------------------
# 7. Chặn khóa định danh bệnh nhân (PHI) ở mọi tầng
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "phi_key",
    [
        "patient_name",
        "PatientName",
        "ho_ten",
        "dob",
        "ngay_sinh",
        "phone",
        "sdt",
        "address",
        "dia_chi",
        "cccd",
        "cmnd",
        "email",
        "patient_id",
        "ma_benh_nhan",
    ],
)
def test_phi_keys_rejected_top_level_and_nested(phi_key: str):
    c_top = make_valid_approved_case()
    c_top[phi_key] = "REDACTED_SYNTH"
    with pytest.raises(SchemaValidationError) as exc_top:
        validate_case(c_top)
    assert any("PHI" in e for e in exc_top.value.errors)

    c_nested = make_valid_approved_case()
    c_nested["options"][0]["metrics"][phi_key] = "REDACTED_SYNTH"
    with pytest.raises(SchemaValidationError) as exc_nested:
        validate_case(c_nested)
    assert any("PHI" in e for e in exc_nested.value.errors)


# ---------------------------------------------------------------------------
# 8. Chất lượng xương định tính — cấm HU / D1–D4 và chỉ báo sai
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_key", ["hu", "mean_hu", "bone_density_hu", "d1", "d2", "d3", "d4", "misch_class", "lekholm_zarb"])
def test_bone_quality_forbids_hu_and_d1_d4_keys(bad_key: str):
    case = make_valid_approved_case()
    case["bone_quality"][bad_key] = 850
    with pytest.raises(SchemaValidationError):
        validate_case(case)

    c_metrics = make_valid_approved_case()
    c_metrics["options"][0]["metrics"][bad_key] = 850
    with pytest.raises(SchemaValidationError):
        validate_case(c_metrics)


@pytest.mark.parametrize("bad_text", ["Xương loại D2", "Mật độ 850 HU", "850HU", "Hounsfield 650", "Phân loại d3"])
def test_bone_quality_forbids_hu_and_d1_d4_claims_in_values(bad_text: str):
    case = make_valid_approved_case()
    case["bone_quality"]["cortical"] = bad_text
    with pytest.raises(SchemaValidationError):
        validate_case(case)


def test_bone_quality_fixed_indicators_and_human_evaluator():
    c1 = make_valid_approved_case()
    c1["bone_quality"]["indicators"]["quantitative_density_validated"] = True
    with pytest.raises(SchemaValidationError):
        validate_case(c1)

    c2 = make_valid_approved_case()
    c2["bone_quality"]["indicators"]["primary_stability_claimed_from_image"] = True
    with pytest.raises(SchemaValidationError):
        validate_case(c2)

    c3 = make_valid_approved_case()
    c3["bone_quality"]["evaluated_by"] = "agent-gemini"
    with pytest.raises(SchemaValidationError):
        validate_case(c3)


# ---------------------------------------------------------------------------
# 9. Các luật an toàn & nhất quán khác (AI duyệt, augmentation, cost, artifacts, bool)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ai_actor", ["ai", "agent", "agent-neon", "claude", "gemini", "system"])
def test_ai_cannot_approve_case(ai_actor: str):
    case = make_valid_approved_case()
    case["clinician_approval"]["approved_by"] = ai_actor
    with pytest.raises(SchemaValidationError):
        validate_case(case)


def test_approved_case_requires_approved_measurements_and_approval_block():
    c1 = make_valid_approved_case()
    c1["clinician_approval"]["status"] = "under_review"
    with pytest.raises(SchemaValidationError):
        validate_case(c1)

    c2 = make_valid_approved_case()
    c2["measurements"][0]["review_status"] = "draft_ai"
    with pytest.raises(SchemaValidationError):
        validate_case(c2)


def test_augmentation_disclaimer_and_volume_unit_consistency():
    c1 = make_valid_approved_case()
    c1["augmentation"]["not_a_biological_prediction"] = False
    with pytest.raises(SchemaValidationError):
        validate_case(c1)

    c2 = make_valid_approved_case()
    c2["augmentation"]["planned_volume_cm3"] = 72.4  # Nhầm mm³ thành cm³
    with pytest.raises(SchemaValidationError):
        validate_case(c2)


def test_cost_sum_mismatch_and_artifact_upstream_violation():
    c1 = make_valid_approved_case()
    c1["cost"]["total_vnd"] = 99000000
    with pytest.raises(SchemaValidationError):
        validate_case(c1)

    c2 = make_valid_approved_case()
    c2["artifacts"][0]["state"] = "draft_ai"  # upstream canal chưa duyệt nhưng plan-1 lại approved
    with pytest.raises(SchemaValidationError):
        validate_case(c2)


def test_boolean_rejected_where_number_expected_and_invalid_inputs(tmp_path: Path):
    c_bool = make_valid_approved_case()
    c_bool["measurements"][0]["value_mm"] = False
    with pytest.raises(SchemaValidationError):
        validate_case(c_bool)

    c_bool_cost = make_valid_approved_case()
    c_bool_cost["cost"]["total_vnd"] = True
    with pytest.raises(SchemaValidationError):
        validate_case(c_bool_cost)

    with pytest.raises(SchemaValidationError):
        validate_case(["not", "a", "dict"])  # type: ignore[arg-type]

    with pytest.raises(SchemaValidationError):
        validate_case_file(tmp_path / "does_not_exist.json")

    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        validate_case_file(bad_json)


def test_decision_candidate_id_d1_not_false_positive():
    """Mã ứng viên 'd1' trong decision.rejected/dominated_by không bị bắt nhầm là phân loại xương D1."""
    case = copy.deepcopy(make_valid_approved_case())
    case["decision"]["rejected"] = {"d1": ["clearance < 2.0"]}
    case["decision"]["dominated_by"] = {"opt-1": [], "d2": ["opt-1"]}
    validate_case(case)


def test_cm3_volume_unit_and_angle_measurement_supported():
    case = make_valid_approved_case()
    case["units"]["volume"] = "cm3"
    case["measurements"].append(
        {
            "type": "implant_axis_deviation",
            "review_status": "approved",
            "unit": "deg",
            "value_deg": 4.5,
        }
    )
    validate_case(case)

    # Góc chưa đo mà để 0.0 -> lỗi; None -> pass
    c2 = make_unstarted_case()
    c2["measurements"] = [
        {"type": "implant_axis_deviation", "review_status": "unmeasured", "unit": "deg", "value_deg": 0.0}
    ]
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_case(c2)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_info.value.errors)
    c2["measurements"][0]["value_deg"] = None
    validate_case(c2)


def test_error_budget_arithmetic_mismatch_rejected():
    case = make_valid_approved_case()
    case["measurements"][0]["value_after_budget_mm"] = 4.65  # Quên trừ error_budget_mm=1.0
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_case(case)
    assert any("value_after_budget_mm" in e for e in exc_info.value.errors)


def test_optional_jsonschema_validator_hook(monkeypatch: pytest.MonkeyPatch):
    """Khi jsonschema có mặt, Draft202012Validator được gọi và format đường dẫn hỗn hợp int/str an toàn."""
    import ivn.schema_validate as sv

    class _FakeErr:
        def __init__(self, path, msg):
            self.absolute_path = path
            self.message = msg

    class _FakeValidator:
        def __init__(self, schema):
            self.schema = schema

        def iter_errors(self, data):
            return [
                _FakeErr(["measurements", "meta"], "err-str"),
                _FakeErr(["measurements", 0, "value_mm"], "err-int"),
            ]

    monkeypatch.setattr(sv, "Draft202012Validator", _FakeValidator)
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_case(make_valid_approved_case())
    assert "$.measurements[0].value_mm: err-int" in exc_info.value.errors
    assert "$.measurements.meta: err-str" in exc_info.value.errors


# ---------------------------------------------------------------------------
# 10. Regression tests cho các phát hiện I011C (6 mục)
# ---------------------------------------------------------------------------
def test_regression_1_measurement_cannot_have_both_value_mm_and_value_deg_or_bad_unit():
    # Cả value_mm và value_deg cùng tồn tại (kể cả một là None) -> cấm
    for val_mm, val_deg, unit in (
        (4.5, 5.0, "mm"),
        (4.5, None, "cm3"),
        (4.5, None, "mm"),
        (None, 5.0, "deg"),
        (None, None, "mm"),
    ):
        c = make_unstarted_case()
        c["review_status"] = "draft_ai"
        c["measurements"] = [
            {
                "type": "clearance_mandibular_canal",
                "review_status": "draft_ai",
                "unit": unit,
                "value_mm": val_mm,
                "value_deg": val_deg,
            }
        ]
        with pytest.raises(SchemaValidationError):
            validate_case(c)

    # Đơn vị lệch với trường value đơn lẻ -> cấm
    c_mm = make_valid_approved_case()
    c_mm["measurements"][0]["unit"] = "deg"
    with pytest.raises(SchemaValidationError):
        validate_case(c_mm)

    c_deg = make_unstarted_case()
    c_deg["review_status"] = "draft_ai"
    c_deg["measurements"] = [
        {"type": "implant_axis_deviation", "review_status": "draft_ai", "unit": "mm", "value_deg": 3.0}
    ]
    with pytest.raises(SchemaValidationError):
        validate_case(c_deg)


@pytest.mark.parametrize(
    "bad_metric_pair",
    [
        ("density_unit", "HU"),
        ("length_unit", "cm"),
        ("lengthUnit", "in"),
        ("volumeUnits", "ml"),
        ("cost_currency", "USD"),
        ("bone_note", "850 HU"),
        ("bone_label", "D2"),
        ("density_text", "Hounsfield 700"),
    ],
)
def test_regression_1_metrics_map_rejects_bad_unit_keys_and_hu_d1_d4_values(bad_metric_pair: tuple[str, str]):
    k, v = bad_metric_pair
    case = make_valid_approved_case()
    case["options"][0]["metrics"][k] = v
    with pytest.raises(SchemaValidationError):
        validate_case(case)

    # Đơn vị chuẩn trong *_unit vẫn được chấp nhận
    ok_case = make_valid_approved_case()
    ok_case["options"][0]["metrics"]["length_unit"] = "mm"
    validate_case(ok_case)


def test_regression_2_width_profile_zero_and_inherited_unmeasured_and_null_deficit():
    # width_mm=0.0 khi axis_in_bone=True -> cấm (exclusiveMinimum: 0)
    c1 = make_valid_approved_case()
    c1["width_before"][0]["width_mm"] = 0.0
    with pytest.raises(SchemaValidationError):
        validate_case(c1)

    # width_mm=None nhưng deficit_mm=0.0 khi axis_in_bone=True -> cấm; None -> pass trên draft
    c2 = make_unstarted_case()
    c2["review_status"] = "draft_ai"
    c2["width_before"] = [{"depth_mm": 0.0, "axis_in_bone": True, "width_mm": None, "deficit_mm": 0.0}]
    with pytest.raises(SchemaValidationError) as exc_d:
        validate_case(c2)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_d.value.errors)
    c2["width_before"][0]["deficit_mm"] = None
    validate_case(c2)

    # Ca not_started, dòng width_before bỏ trống review_status mà có số đo -> kế thừa chưa đo -> cấm
    c3 = make_unstarted_case()
    c3["width_before"] = [{"depth_mm": 0.0, "axis_in_bone": True, "width_mm": 4.1, "deficit_mm": 2.9}]
    with pytest.raises(SchemaValidationError):
        validate_case(c3)
    c3["width_before"] = [{"depth_mm": 0.0, "axis_in_bone": True, "width_mm": None, "deficit_mm": None}]
    validate_case(c3)


@pytest.mark.parametrize("status", ["draft_ai", "under_review", "edited_by_clinician"])
def test_regression_3_null_value_mm_forbids_derived_numeric_fields_even_in_draft(status: str):
    for bad_field, bad_val in (
        ("value_after_budget_mm", 0.0),
        ("discretization_mm", 0.0),
        ("collision", False),
    ):
        case = make_unstarted_case()
        case["review_status"] = status
        case["measurements"] = [
            {
                "type": "clearance_mandibular_canal",
                "review_status": status,
                "value_mm": None,
                bad_field: bad_val,
            }
        ]
        with pytest.raises(SchemaValidationError):
            validate_case(case)

    # Khi mọi trường suy dẫn đều None -> pass
    ok = make_unstarted_case()
    ok["review_status"] = status
    ok["measurements"] = [
        {
            "type": "clearance_mandibular_canal",
            "review_status": status,
            "value_mm": None,
            "value_after_budget_mm": None,
            "discretization_mm": None,
            "collision": None,
        }
    ]
    validate_case(ok)


def test_regression_4_cost_and_top_level_approved_consistency():
    # cost approved nhưng total_vnd=None -> cấm
    c1 = make_valid_approved_case()
    c1["cost"]["total_vnd"] = None
    c1["cost"]["components"] = []
    with pytest.raises(SchemaValidationError):
        validate_case(c1)

    # cost approved nhưng approved=False hoặc thiếu approved -> cấm
    c2 = make_valid_approved_case()
    c2["cost"]["approved"] = False
    with pytest.raises(SchemaValidationError):
        validate_case(c2)
    del c2["cost"]["approved"]
    with pytest.raises(SchemaValidationError):
        validate_case(c2)

    # cost not_started nhưng approved=True -> cấm
    c3 = make_unstarted_case()
    c3["cost"]["approved"] = True
    with pytest.raises(SchemaValidationError):
        validate_case(c3)

    # cost draft_ai với total_vnd=None nhưng approved=True -> cấm
    c4 = make_unstarted_case()
    c4["review_status"] = "draft_ai"
    c4["cost"] = {"review_status": "draft_ai", "currency": "VND", "total_vnd": None, "approved": True}
    with pytest.raises(SchemaValidationError):
        validate_case(c4)

    # Ca approved nhưng một mục con ở trạng thái rejected hoặc not_started -> cấm
    for bad_status in ("rejected", "not_started"):
        for section, key in (
            ("cost", "review_status"),
            ("decision", "review_status"),
            ("bone_quality", "review_status"),
            ("anatomy", "segmentation_review_status"),
            ("augmentation", "review_status"),
        ):
            cx = make_valid_approved_case()
            cx[section][key] = bad_status
            with pytest.raises(SchemaValidationError):
                validate_case(cx)

    c_art = make_valid_approved_case()
    c_art["artifacts"][2]["state"] = "rejected"
    with pytest.raises(SchemaValidationError):
        validate_case(c_art)


@pytest.mark.parametrize(
    "ai_actor",
    [
        "gemini-4",
        "gemini4",
        "gemini_pro",
        "geminiPro",
        "claude-3.5",
        "claude_opus",
        "gpt-4o",
        "gpt5",
        "system-auto",
        "system_01",
        "llm-v2",
        "bot-1",
        "botHelper",
        "subagent-1",
        "agent_neon",
        "ai-v1",
        "ai_engine",
        "ai 2",
        "auto-approve",
        "auto_plan",
        "dr_ai",
        "review_bot",
    ],
)
def test_regression_5_extended_ai_identities_blocked(ai_actor: str):
    case = make_valid_approved_case()
    case["clinician_approval"]["approved_by"] = ai_actor
    with pytest.raises(SchemaValidationError):
        validate_case(case)


@pytest.mark.parametrize(
    "human_name",
    [
        "Mai",
        "Hai",
        "Thai",
        "dr_mai",
        "bs_hai",
        "dr_thai",
        "Nguyen Thi Mai",
        "BS. Le Hoang Hai",
        "Dr. Pham Thai",
        "dr_abbot",
        "dr_claire",
        "dr_aiden",
    ],
)
def test_regression_5_human_names_not_false_positived_as_ai(human_name: str):
    case = make_valid_approved_case()
    case["clinician_approval"]["approved_by"] = human_name
    case["bone_quality"]["evaluated_by"] = human_name
    case["decision"]["config_approved_by"] = human_name
    case["decision"]["selected_by"] = human_name
    validate_case(case)


@pytest.mark.parametrize(
    "bad_camel_key",
    ["huValue", "meanHu", "densityHu", "HUValue", "boneTypeD2", "d2Class", "D1Bone", "mischClass", "lekholmZarb", "hounsfieldMean"],
)
def test_regression_5_camelcase_bone_density_keys_and_decision_hu_blocked(bad_camel_key: str):
    c1 = make_valid_approved_case()
    c1["bone_quality"][bad_camel_key] = 750
    with pytest.raises(SchemaValidationError):
        validate_case(c1)

    c2 = make_valid_approved_case()
    c2["options"][0]["metrics"][bad_camel_key] = 750
    with pytest.raises(SchemaValidationError):
        validate_case(c2)

    # Key 'hu' trong decision.rejected / dominated_by KHÔNG được miễn trừ
    c3 = make_valid_approved_case()
    c3["decision"]["rejected"] = {"hu": ["invalid"]}
    with pytest.raises(SchemaValidationError):
        validate_case(c3)


def test_regression_6_standalone_json_schema_parity_for_qc_and_implant():
    import ivn.schema_validate as sv

    schema = load_schema()

    # 1) qc bỏ trống registration_ok nhưng vẫn gán registration_tre_mm=0.0 -> fail cả schema thuần lẫn validate_case
    c_qc = make_unstarted_case()
    c_qc["qc"] = {"registration_tre_mm": 0.0}
    schema_errs: list[str] = []
    sv._validate_against_schema(c_qc, schema, schema, "$", schema_errs)
    assert schema_errs, "JSON Schema thuần phải chặn qc bỏ trống registration_ok với registration_tre_mm=0.0"
    with pytest.raises(SchemaValidationError):
        validate_case(c_qc)

    # 2) implant_section graft_type='none' nhưng graft_volume_mm3=0.0 -> fail cả schema thuần lẫn validate_case
    c_imp = make_valid_approved_case()
    c_imp["implant"]["graft_type"] = "none"
    c_imp["implant"]["graft_volume_mm3"] = 0.0
    schema_errs_imp: list[str] = []
    sv._validate_against_schema(c_imp, schema, schema, "$", schema_errs_imp)
    assert schema_errs_imp, "JSON Schema thuần phải chặn implant_section graft_type='none' với graft_volume_mm3=0.0"
    with pytest.raises(SchemaValidationError) as exc_imp:
        validate_case(c_imp)
    assert any("giá trị đo = 0 ở trường chưa đo (phải là null)" in e for e in exc_imp.value.errors)

    c_imp["implant"]["graft_volume_mm3"] = None
    validate_case(c_imp)

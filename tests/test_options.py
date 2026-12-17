"""Unit & integration tests cho ``ivn/options.py`` (WP A7-04).

Dữ liệu hoàn toàn SYNTHETIC (dùng ``SYNTHETIC-REVIEWER-1`` từ ``config/reviewers.json``).
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from ivn.cost import load_price_catalog, present_options, price_option
from ivn.decision import (
    Candidate,
    DecisionConfig,
    DecisionResult,
    ImplantPlan,
    decide,
)
from ivn.options import (
    NO_BEST_DISCLAIMER,
    OptionPresentationBundle,
    OptionsError,
    PresentedOption,
    build_option_presentation,
    export_approved_options_for_cost,
)
from ivn.review import Artifact, ReviewError, ReviewGraph

REVIEWER = "SYNTHETIC-REVIEWER-1"
AX = (0.0, 0.0, -1.0)

FORBIDDEN_KEY_SUBSTRINGS = (
    "best",
    "recommended",
    "top_pick",
    "weight",
    "composite_score",
    "rank_score",
    "tốt nhất",
)

RAW_PRICE_CATALOG = {
    "version": "SYNTHETIC-2026-12",
    "currency": "VND",
    "valid_from": "2026-12-01",
    "valid_to": "2026-12-31",
    "items": {
        "implant_fixture": 12_000_000,
        "abutment": 3_000_000,
        "crown_zirconia": 5_000_000,
        "bone_graft_per_0_5cc": 2_500_000,
        "membrane": 3_500_000,
        "sinus_lift_closed": 6_000_000,
    },
}


def _plan(
    kind: str = "standard",
    d: float = 4.0,
    length: float = 10.0,
    p: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ax: tuple[float, float, float] = AX,
    graft: str = "none",
    gv: float | None = None,
    catalog_ref: str | None = "SYNTH-4010",
) -> ImplantPlan:
    return ImplantPlan(kind, d, length, p, ax, graft, gv, catalog_ref)


def _cfg() -> DecisionConfig:
    return DecisionConfig.from_dict({
        "version": "SYNTH-A704-1",
        "approved_by": REVIEWER,
        "constraints": [
            {"id": "C-IAN", "metric": "clearance_ian_mm", "op": ">=", "value": 2.0, "source": "synthetic-test"},
            {"id": "C-CAT", "metric": "in_catalog", "op": "==", "value": True, "source": "synthetic-test"},
        ],
        "objectives": [
            {"metric": "cost_mvnd", "sense": "min"},
            {"metric": "invasiveness", "sense": "min"},
            {"metric": "prosthetic_axis_dev_deg", "sense": "min"},
        ],
    })


def _cand(
    cid: str,
    cost: float,
    inv: int,
    axis_dev: float,
    clr: float | None = 3.0,
    cat: bool = True,
    extra_metrics: dict[str, Any] | None = None,
    **plan_kwargs: Any,
) -> Candidate:
    metrics: dict[str, Any] = {
        "cost_mvnd": cost,
        "invasiveness": inv,
        "prosthetic_axis_dev_deg": axis_dev,
        "clearance_ian_mm": clr,
        "in_catalog": cat,
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    return Candidate(cid, _plan(**plan_kwargs), metrics)


def _sample_candidates() -> list[Candidate]:
    """Tập ứng viên tạo đủ 3 front + 2 bị loại:
    - Front 0 (Pareto): C (trội 2: B, F), A (trội 0) -> ["C", "A"]
    - Front 1 (Dominated): B (bị C trội; trội F) -> ["B"]
    - Front 2 (Dominated): F (bị C và B trội) -> ["F"]
    - Rejected: D (vi phạm C-IAN), E (vi phạm C-CAT)
    """
    return [
        _cand("A", 15, 1, 15, kind="short", length=6.0, graft="none", gv=None),
        _cand("B", 25, 3, 5, graft="gbr", gv=500.0),
        _cand("C", 22, 2, 5, graft="gbr", gv=74.0),
        _cand("F", 30, 4, 8, graft="gbr", gv=600.0),
        _cand("D", 10, 0, 0, clr=1.0),
        _cand("E", 10, 0, 0, cat=False),
    ]


def _review_chain() -> ReviewGraph:
    g = ReviewGraph()
    g.add(Artifact("anatomy_canal", "segmentation"))
    g.add(Artifact("implant_candidates", "decision_proposal", depends_on=["anatomy_canal"]))
    g.add(Artifact("approved_plan", "decision_approved", depends_on=["implant_candidates"]))
    return g


def _approve(g: ReviewGraph, *aids: str, by: str = REVIEWER) -> None:
    for aid in aids:
        g.transition(aid, "under_review", by=by)
        g.transition(aid, "approved", by=by)


def _collect_all_keys(obj: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            keys.extend(_collect_all_keys(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            keys.extend(_collect_all_keys(item))
    return keys


# ---------------------------------------------------------------------------
# 1. Clinician mode: exact engine preservation & anti-weight / anti-"best"
# ---------------------------------------------------------------------------


def test_clinician_mode_preserves_fronts_ordering_and_zero_best_keys() -> None:
    cands = _sample_candidates()
    res = decide(cands, _cfg())
    g = _review_chain()

    bundle = build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="clinician")

    assert isinstance(bundle, OptionPresentationBundle)
    assert bundle.mode == "clinician"
    assert bundle.ordering_rule == "front_then_dominance_count_then_id"
    assert bundle.ordering_rule == res.to_dict()["ordering_rule"]
    assert bundle.disclaimer == NO_BEST_DISCLAIMER
    assert bundle.config_version == "SYNTH-A704-1"
    assert bundle.no_feasible is False

    # Bảo toàn nguyên thứ tự fronts / pareto / dominated / rejected / presented
    assert [o.candidate_id for o in bundle.pareto_options] == res.pareto == ["C", "A"]
    assert [o.candidate_id for o in bundle.dominated_options] == ["B", "F"]
    assert [o.candidate_id for o in bundle.rejected_options] == list(res.rejected.keys()) == ["D", "E"]
    assert bundle.presented_order == tuple(res.presented) == ("C", "A", "B", "F")

    # Kiểm tra chi tiết section, front_index, dominated_by, rejection_reasons
    for opt in bundle.pareto_options:
        assert opt.section == "pareto"
        assert opt.front_index == 0
        assert opt.dominated_by == ()
        assert opt.rejection_reasons == ()
        assert opt.review_status == "draft_ai"
        assert opt.clinician_edited is False

    opt_b, opt_f = bundle.dominated_options
    assert opt_b.section == "dominated" and opt_b.front_index == 1
    assert opt_b.dominated_by == tuple(res.dominated_by["B"]) == ("C",)
    assert opt_b.rejection_reasons == ()

    assert opt_f.section == "dominated" and opt_f.front_index == 2
    assert opt_f.dominated_by == tuple(res.dominated_by["F"]) == ("B", "C")
    assert opt_f.rejection_reasons == ()

    opt_d, opt_e = bundle.rejected_options
    assert opt_d.section == "rejected" and opt_d.front_index is None
    assert opt_d.dominated_by == ()
    assert opt_d.rejection_reasons == tuple(res.rejected["D"])
    assert "C-IAN" in opt_d.rejection_reasons[0]

    assert opt_e.section == "rejected" and opt_e.front_index is None
    assert opt_e.rejection_reasons == tuple(res.rejected["E"])
    assert "C-CAT" in opt_e.rejection_reasons[0]

    # Kiểm tra bất biến không khóa "best"/"recommended"/"weight"/"score"
    payload = bundle.to_dict()
    all_keys = [k.lower() for k in _collect_all_keys(payload)]
    for bad in FORBIDDEN_KEY_SUBSTRINGS:
        assert not any(bad in k for k in all_keys), f"Phát hiện khóa cấm {bad!r} trong {all_keys}"

    # Không dùng bất kỳ khóa trọng số nào trong đầu ra
    raw_json = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    restored = json.loads(raw_json)
    assert restored == payload


def test_clinician_mode_tags_review_status_and_clinician_edited() -> None:
    cands = _sample_candidates()
    res = decide(cands, _cfg())

    # 1. edited_by_clinician -> clinician_edited=True
    g = _review_chain()
    g.transition("implant_candidates", "edited_by_clinician", by=REVIEWER, note="Sửa trục")
    b_edited = build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="clinician")
    assert all(o.review_status == "edited_by_clinician" and o.clinician_edited is True for o in b_edited.pareto_options)

    # 2. Sau khi bác sĩ sửa rồi chuyển under_review -> approved, vẫn ghi nhận clinician_edited=True
    _approve(g, "anatomy_canal")
    g.transition("implant_candidates", "under_review", by=REVIEWER)
    g.transition("implant_candidates", "approved", by=REVIEWER)
    b_approved_edited = build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="clinician")
    assert all(o.review_status == "approved" and o.clinician_edited is True for o in b_approved_edited.pareto_options)

    # 3. Luồng chưa sửa: draft_ai -> under_review -> approved -> clinician_edited=False
    g_clean = _review_chain()
    _approve(g_clean, "anatomy_canal", "implant_candidates")
    b_clean = build_option_presentation(res, cands, g_clean, artifact_id="implant_candidates", mode="clinician")
    assert all(o.review_status == "approved" and o.clinician_edited is False for o in b_clean.pareto_options)

    # 4. rejected & superseded
    g_rej = _review_chain()
    g_rej.transition("implant_candidates", "rejected", by=REVIEWER)
    b_rej = build_option_presentation(res, cands, g_rej, artifact_id="implant_candidates", mode="clinician")
    assert all(o.review_status == "rejected" and o.clinician_edited is False for o in b_rej.pareto_options)

    g_clean.new_version("anatomy_canal", by=REVIEWER)
    b_sup = build_option_presentation(res, cands, g_clean, artifact_id="implant_candidates", mode="clinician")
    assert all(o.review_status == "superseded" and o.clinician_edited is False for o in b_sup.pareto_options)


# ---------------------------------------------------------------------------
# 2. Patient mode: ReviewGraph approval gate & fail-closed behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target_state",
    ["draft_ai", "edited_by_clinician", "under_review", "rejected", "superseded"],
)
def test_patient_mode_fails_closed_for_all_unapproved_states(target_state: str) -> None:
    cands = _sample_candidates()
    res = decide(cands, _cfg())
    g = _review_chain()

    if target_state == "draft_ai":
        pass
    elif target_state == "edited_by_clinician":
        g.transition("implant_candidates", "edited_by_clinician", by=REVIEWER)
    elif target_state == "under_review":
        g.transition("implant_candidates", "under_review", by=REVIEWER)
    elif target_state == "rejected":
        g.transition("implant_candidates", "rejected", by=REVIEWER)
    elif target_state == "superseded":
        _approve(g, "anatomy_canal", "implant_candidates")
        g.new_version("anatomy_canal", by=REVIEWER)

    assert g.a["implant_candidates"].state == target_state
    assert g.can_render("implant_candidates") is False

    with pytest.raises(OptionsError):
        build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="patient")


def test_patient_mode_blocks_ai_approval_attempts() -> None:
    cands = _sample_candidates()
    res = decide(cands, _cfg())
    g = _review_chain()

    # ivn.review chặn trực tiếp "ai" và "agent-*"
    g.transition("anatomy_canal", "under_review", by=REVIEWER)
    with pytest.raises(ReviewError):
        g.transition("anatomy_canal", "approved", by="ai")
    with pytest.raises(ReviewError):
        g.transition("anatomy_canal", "approved", by="agent-neon")

    with pytest.raises(OptionsError):
        build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="patient")

    # Phòng thủ chiều sâu: ngay cả nếu danh tính LLM khác lọt qua ivn.review, ivn.options vẫn chặn.
    # ReviewGraph (V2-50 P2-7) đã chặn "claude" ngay tại transition -> giữ nguyên lớp chặn đó:
    g_sneak = _review_chain()
    g_sneak.transition("anatomy_canal", "under_review", by=REVIEWER)
    with pytest.raises(ReviewError):
        g_sneak.transition("anatomy_canal", "approved", by="claude")
    assert g_sneak.a["anatomy_canal"].state == "under_review"
    # ... rồi mô phỏng DỮ LIỆU CŨ (nhật ký ghi trước khi ReviewGraph siết bộ lọc): chuỗi duyệt hợp lệ
    # nhưng sự kiện 'approved' trong nhật ký mang danh tính LLM. Lớp ivn.options phải tự chặn.
    g_sneak.transition("anatomy_canal", "approved", by=REVIEWER)
    _approve(g_sneak, "implant_candidates")
    for ev in g_sneak.log:
        if ev.get("to") in ("under_review", "approved") and ev.get("from") is not None:
            ev["by"] = "claude"
    assert all(g_sneak.a[aid].state == "approved" for aid in ("anatomy_canal", "implant_candidates"))
    with pytest.raises(OptionsError, match="không phải bác sĩ duyệt"):
        build_option_presentation(res, cands, g_sneak, artifact_id="implant_candidates", mode="patient")


def test_patient_mode_succeeds_after_human_approval_and_fails_closed_after_upstream_new_version() -> None:
    cands = _sample_candidates()
    res = decide(cands, _cfg())
    g = _review_chain()

    _approve(g, "anatomy_canal", "implant_candidates")
    assert g.can_render("implant_candidates") is True

    bundle = build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="patient")
    assert bundle.mode == "patient"
    assert bundle.no_feasible is False
    assert bundle.ordering_rule == "front_then_dominance_count_then_id"
    assert bundle.disclaimer == NO_BEST_DISCLAIMER
    assert bundle.rejected_options == ()  # ẩn hoàn toàn phương án bị loại khỏi bệnh nhân
    assert [o.candidate_id for o in bundle.pareto_options] == ["C", "A"]
    assert [o.candidate_id for o in bundle.dominated_options] == ["B", "F"]
    assert bundle.presented_order == ("C", "A", "B", "F")
    assert all(o.review_status == "approved" for o in bundle.pareto_options + bundle.dominated_options)

    # Thay đổi upstream -> lan truyền superseded -> fail closed ngay lập tức
    hit = g.new_version("anatomy_canal", by=REVIEWER)
    assert set(hit) == {"implant_candidates", "approved_plan"}
    assert g.can_render("implant_candidates") is False

    with pytest.raises(OptionsError):
        build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="patient")


def test_patient_mode_approved_option_ids_filtering_and_rejections() -> None:
    cands = _sample_candidates()
    res = decide(cands, _cfg())
    g = _review_chain()
    _approve(g, "anatomy_canal", "implant_candidates")

    # Truyền ngược thứ tự ("A", "C") -> phải giữ nguyên thứ tự từ engine ("C", "A"), không xếp hạng lại
    b_pareto_only = build_option_presentation(
        res, cands, g, artifact_id="implant_candidates", mode="patient", approved_option_ids=("A", "C")
    )
    assert [o.candidate_id for o in b_pareto_only.pareto_options] == ["C", "A"]
    assert b_pareto_only.dominated_options == ()
    assert b_pareto_only.rejected_options == ()
    assert b_pareto_only.presented_order == ("C", "A")

    # Bác sĩ có thể chọn phương án khả thi bị trội ("B")
    g_dom = _review_chain()
    _approve(g_dom, "anatomy_canal", "implant_candidates")
    b_dom = build_option_presentation(
        res, cands, g_dom, artifact_id="implant_candidates", mode="patient", approved_option_ids=("B",)
    )
    assert b_dom.pareto_options == ()
    assert [o.candidate_id for o in b_dom.dominated_options] == ["B"]
    assert b_dom.dominated_options[0].dominated_by == ("C",)
    assert b_dom.presented_order == ("B",)

    # Từ chối ID bị loại bởi Decision Engine
    with pytest.raises(OptionsError, match="ràng buộc cứng"):
        build_option_presentation(
            res, cands, g, artifact_id="implant_candidates", mode="patient", approved_option_ids=("D",)
        )

    # Từ chối ID lạ, rỗng, trùng lặp, hoặc truyền chuỗi trần
    for bad_ids in (("UNKNOWN",), (), ("C", "C"), "C"):
        with pytest.raises(OptionsError):
            build_option_presentation(
                res,
                cands,
                g,
                artifact_id="implant_candidates",
                mode="patient",
                approved_option_ids=bad_ids,  # type: ignore[arg-type]
            )

    # Từ chối approved_option_ids ở chế độ clinician
    with pytest.raises(OptionsError):
        build_option_presentation(
            res, cands, g, artifact_id="implant_candidates", mode="clinician", approved_option_ids=("C",)
        )


# ---------------------------------------------------------------------------
# 3. no_feasible=True, validation, None/NaN preservation, JSON round-trip
# ---------------------------------------------------------------------------


def test_no_feasible_clinician_vs_patient_and_export() -> None:
    cands = [
        _cand("D1", 10, 0, 0, clr=1.0),
        _cand("D2", 12, 1, 2, clr=None),
    ]
    res = decide(cands, _cfg())
    assert res.no_feasible is True

    g = _review_chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")

    # Bác sĩ vẫn xem được đầy đủ lý do bị loại khi no_feasible=True
    b_clin = build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="clinician")
    assert b_clin.no_feasible is True
    assert b_clin.pareto_options == ()
    assert b_clin.dominated_options == ()
    assert b_clin.presented_order == ()
    assert [o.candidate_id for o in b_clin.rejected_options] == ["D1", "D2"]
    assert b_clin.rejected_options[1].metrics["clearance_ian_mm"] is None

    # Chế độ bệnh nhân & xuất chi phí phải fail closed khi không có phương án khả thi
    with pytest.raises(OptionsError):
        build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="patient")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_clin, g, artifact_id="approved_plan")


def test_validation_missing_extra_duplicate_candidates_and_bad_mode() -> None:
    cands = _sample_candidates()
    res = decide(cands, _cfg())
    g = _review_chain()

    # Thiếu candidate
    with pytest.raises(OptionsError, match="Thiếu Candidate"):
        build_option_presentation(res, cands[:-1], g)

    # Thừa candidate không có trong DecisionResult
    with pytest.raises(OptionsError, match="thừa ID"):
        build_option_presentation(res, cands + [_cand("EXTRA", 18, 2, 4)], g)

    # Trùng candidate_id
    with pytest.raises(OptionsError, match="Trùng lặp"):
        build_option_presentation(res, cands + [cands[0]], g)

    # Mode không hợp lệ
    for bad_mode in ("", "PATIENT", "admin", None):
        with pytest.raises(OptionsError):
            build_option_presentation(res, cands, g, mode=bad_mode)  # type: ignore[arg-type]

    # Artifact không tồn tại trong ReviewGraph -> OptionsError (không rò KeyError)
    with pytest.raises(OptionsError, match="không tồn tại"):
        build_option_presentation(res, cands, g, artifact_id="nonexistent_artifact")

    # Sai kiểu review_graph / result
    with pytest.raises(OptionsError):
        build_option_presentation(res, cands, {})  # type: ignore[arg-type]
    with pytest.raises(OptionsError):
        build_option_presentation(res.to_dict(), cands, g)  # type: ignore[arg-type]


def test_tampered_decision_result_fails_closed() -> None:
    cands = _sample_candidates()[:4]  # A, B, C, F
    res = decide(cands, _cfg())
    g = _review_chain()

    # presented bị đảo thứ tự so với fronts
    bad_presented = DecisionResult(
        engine_version=res.engine_version,
        config_version=res.config_version,
        rejected=dict(res.rejected),
        fronts=[list(f) for f in res.fronts],
        dominated_by=dict(res.dominated_by),
        presented=list(reversed(res.presented)),
        objectives=list(res.objectives),
    )
    with pytest.raises(OptionsError, match="presented"):
        build_option_presentation(bad_presented, cands, g)

    # Overlap giữa fronts và rejected
    bad_overlap = DecisionResult(
        engine_version=res.engine_version,
        config_version=res.config_version,
        rejected={"C": ["fake reason"]},
        fronts=[list(f) for f in res.fronts],
        dominated_by=dict(res.dominated_by),
        presented=list(res.presented),
        objectives=list(res.objectives),
    )
    with pytest.raises(OptionsError, match="đồng thời"):
        build_option_presentation(bad_overlap, cands, g)

    # Front 0 bị gán dominated_by không rỗng
    bad_dom = DecisionResult(
        engine_version=res.engine_version,
        config_version=res.config_version,
        rejected={},
        fronts=[list(f) for f in res.fronts],
        dominated_by={**res.dominated_by, "C": ["A"]},
        presented=list(res.presented),
        objectives=list(res.objectives),
    )
    with pytest.raises(OptionsError, match="Pareto"):
        build_option_presentation(bad_dom, cands, g)


def test_none_and_nonfinite_metrics_never_become_zero_and_json_roundtrips() -> None:
    c_a = _cand(
        "A",
        15,
        1,
        0.0,  # giá trị 0.0 thật vẫn phải giữ nguyên 0.0
        extra_metrics={
            "buccal_wall_mm": None,
            "sinus_clearance_mm": float("nan"),
            "root_clearance_mm": float("inf"),
            "neg_inf_metric": float("-inf"),
            "np_float": np.float64(3.25),
            "np_int": np.int64(7),
            "np_bool": np.bool_(True),
            "nested": {"missing": None, "nan_val": float("nan")},
        },
        graft="none",
        gv=None,
    )
    c_c = _cand("C", 22, 2, 5.0, graft="gbr", gv=200.0)
    res = decide([c_a, c_c], _cfg())
    g = _review_chain()

    bundle = build_option_presentation(res, [c_a, c_c], g, mode="clinician")
    by_id = {o.candidate_id: o for o in bundle.pareto_options}
    m = by_id["A"].metrics

    assert m["buccal_wall_mm"] is None
    assert m["sinus_clearance_mm"] is None
    assert m["root_clearance_mm"] is None
    assert m["neg_inf_metric"] is None
    assert m["prosthetic_axis_dev_deg"] == 0.0
    assert m["np_float"] == 3.25 and type(m["np_float"]) is float
    assert m["np_int"] == 7 and type(m["np_int"]) is int
    assert m["np_bool"] is True and type(m["np_bool"]) is bool
    assert m["nested"] == {"missing": None, "nan_val": None}
    assert by_id["A"].plan["graft_volume_mm3"] is None

    # JSON round-trip nghiêm ngặt allow_nan=False
    dumped = json.dumps(bundle.to_dict(), ensure_ascii=False, allow_nan=False)
    loaded = json.loads(dumped)
    loaded_a = next(o for o in loaded["pareto_options"] if o["candidate_id"] == "A")
    assert loaded_a["metrics"]["buccal_wall_mm"] is None
    assert loaded_a["metrics"]["sinus_clearance_mm"] is None
    assert loaded_a["plan"]["graft_volume_mm3"] is None

    # Đột biến dict gốc hoặc dict trả về từ to_dict() không làm thay đổi bundle
    c_a.metrics["buccal_wall_mm"] = 999.0
    loaded_a["metrics"]["buccal_wall_mm"] = 123.0
    assert by_id["A"].metrics["buccal_wall_mm"] is None

    # Giá trị không tuần tự hóa JSON -> fail closed
    c_bad = _cand("BAD", 20, 1, 5.0, extra_metrics={"bad_obj": object()})
    res_bad = decide([c_bad], _cfg())
    with pytest.raises(OptionsError, match="JSON"):
        build_option_presentation(res_bad, [c_bad], g, mode="clinician")


# ---------------------------------------------------------------------------
# 4. export_approved_options_for_cost + ivn.cost integration
# ---------------------------------------------------------------------------


def test_export_for_cost_fails_closed_until_approved_plan_can_render() -> None:
    cands = _sample_candidates()
    res = decide(cands, _cfg())
    g = _review_chain()

    # Chưa duyệt gì -> fail closed
    b_clin = build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="clinician")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_clin, g, artifact_id="approved_plan")

    # Chỉ duyệt implant_candidates, chưa duyệt approved_plan -> vẫn fail closed
    _approve(g, "anatomy_canal", "implant_candidates")
    b_pat = build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="patient")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_pat, g, artifact_id="approved_plan")

    # Duyệt đủ chuỗi -> xuất thành công
    _approve(g, "approved_plan")
    exported = export_approved_options_for_cost(b_pat, g, artifact_id="approved_plan")
    assert [o["id"] for o in exported] == ["C", "A", "B", "F"]
    assert all(o["approved"] is True and o["review_status"] == "approved" for o in exported)

    # Sửa upstream -> superseded -> fail closed trở lại ngay lập tức
    g.new_version("anatomy_canal", by=REVIEWER)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_pat, g, artifact_id="approved_plan")


def test_end_to_end_decide_review_options_price_option_and_present_options() -> None:
    cands = [
        _cand(
            "A",
            20,
            1,
            12,
            kind="short",
            length=6.0,
            graft="none",
            gv=None,
            extra_metrics={"cost_items": ["implant_fixture", "abutment", "crown_zirconia"]},
        ),
        _cand(
            "C",
            26,
            2,
            5,
            graft="gbr",
            gv=74.0,  # 74.0 mm³ = 0.074 cm³ -> 1 đơn vị 0.5 cc
            extra_metrics={"cost_items": ["implant_fixture", "abutment", "crown_zirconia", "membrane"]},
        ),
        _cand(
            "B",
            28,
            3,
            5,
            graft="gbr",
            gv=500.0,  # 500.0 mm³ = đúng 0.5 cm³ -> 1 đơn vị 0.5 cc (kiểm Decimal)
            extra_metrics={"cost_items": ["implant_fixture", "abutment", "crown_zirconia", "membrane"]},
        ),
        _cand(
            "D",
            10,
            0,
            0,
            clr=1.0,  # bị loại do sát ống thần kinh
            extra_metrics={"cost_items": ["implant_fixture", "abutment", "crown_zirconia"]},
        ),
    ]
    res = decide(cands, _cfg())
    assert res.pareto == ["C", "A"]
    assert res.dominated_by["B"] == ["C"]
    assert "D" in res.rejected

    g = _review_chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")

    bundle = build_option_presentation(
        res, cands, g, artifact_id="implant_candidates", mode="patient", approved_option_ids=("C", "A", "B")
    )
    exported = export_approved_options_for_cost(bundle, g, artifact_id="approved_plan")

    # Không bao giờ xuất phương án bị loại "D"
    assert [o["id"] for o in exported] == ["C", "A", "B"]
    by_id = {o["id"]: o for o in exported}
    assert by_id["A"]["graft_volume_cm3"] is None
    assert by_id["C"]["graft_volume_cm3"] == pytest.approx(0.074, abs=1e-12)
    assert by_id["B"]["graft_volume_cm3"] == 0.5

    # Nối trực tiếp sang ivn.cost.price_option -> ivn.cost.present_options
    catalog = load_price_catalog(RAW_PRICE_CATALOG, today="2026-12-05")
    priced = [price_option(opt, catalog) for opt in exported]
    priced_by_id = {p["id"]: p for p in priced}

    assert priced_by_id["A"]["total_vnd"] == 20_000_000
    assert priced_by_id["A"]["has_uncertain_components"] is False
    assert priced_by_id["C"]["total_vnd"] == 20_000_000 + 3_500_000 + 2_500_000
    assert priced_by_id["C"]["has_uncertain_components"] is True
    assert priced_by_id["B"]["total_vnd"] == 20_000_000 + 3_500_000 + 2_500_000  # 0.5 cm³ đúng 1 đơn vị

    # Ngân sách chỉ sắp xếp, KHÔNG BAO GIỜ loại phương án bác sĩ đã duyệt
    presented = present_options(priced, budget_vnd=21_000_000)
    assert len(presented) == 3
    assert [p["id"] for p in presented] == ["A", "B", "C"]
    assert presented[0]["within_budget"] is True
    assert presented[1]["within_budget"] is False
    assert presented[2]["within_budget"] is False

    # Kiểm tra exported JSON-safe & không chứa khóa cấm
    raw_exported = json.dumps(exported, ensure_ascii=False, allow_nan=False)
    assert json.loads(raw_exported) == exported
    exported_keys = [k.lower() for k in _collect_all_keys(exported)]
    for bad in FORBIDDEN_KEY_SUBSTRINGS:
        assert not any(bad in k for k in exported_keys)


def test_export_direct_to_present_options_with_estimated_cost_vnd() -> None:
    cands = [
        _cand("A", 15, 1, 12, extra_metrics={"estimated_cost_vnd": 20_000_000}),
        _cand("C", 22, 2, 5, graft="gbr", gv=200.0, extra_metrics={"estimated_cost_vnd": 26_000_000}),
    ]
    res = decide(cands, _cfg())
    g = _review_chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")

    bundle = build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="patient")
    exported = export_approved_options_for_cost(bundle, g, artifact_id="approved_plan")

    # Trình bày trực tiếp qua ivn.cost.present_options
    presented = present_options(exported, budget_vnd=22_000_000)
    assert [p["id"] for p in presented] == ["A", "C"]
    assert presented[0]["within_budget"] is True
    assert presented[1]["within_budget"] is False


def test_export_rejects_stale_superseded_bundle_and_dataclass_invariants() -> None:
    cands = _sample_candidates()
    res = decide(cands, _cfg())

    g1 = _review_chain()
    _approve(g1, "anatomy_canal", "implant_candidates")
    g1.new_version("anatomy_canal", by=REVIEWER)
    stale_bundle = build_option_presentation(res, cands, g1, artifact_id="implant_candidates", mode="clinician")

    g2 = _review_chain()
    _approve(g2, "anatomy_canal", "implant_candidates", "approved_plan")
    with pytest.raises(OptionsError, match="superseded"):
        export_approved_options_for_cost(stale_bundle, g2, artifact_id="approved_plan")

    # Kiểm tra bất biến dataclass (bool không được đóng giả int cho front_index)
    with pytest.raises(OptionsError):
        PresentedOption(
            candidate_id="X",
            section="dominated",
            front_index=True,  # type: ignore[arg-type]
            dominated_by=("C",),
            rejection_reasons=(),
            plan={},
            metrics={},
            review_status="draft_ai",
            clinician_edited=False,
        )


def test_export_edge_cases_clinician_bundle_zero_graft_bad_cost_fields_and_broken_graph() -> None:
    # 1. Clinician bundle (có cả rejected) sau khi approve vẫn chỉ xuất feasible, không xuất rejected
    cands = [
        _cand(
            "A",
            15,
            1,
            10,
            graft="gbr",
            gv=0.0,  # 0.0 mm³ -> graft_volume_cm3=None để tránh CostError <= 0
            extra_metrics={"estimated_cost_vnd": None},
        ),
        _cand("D", 10, 0, 0, clr=1.0),
    ]
    res = decide(cands, _cfg())
    g = _review_chain()
    b_clin = build_option_presentation(res, cands, g, artifact_id="implant_candidates", mode="clinician")
    assert len(b_clin.rejected_options) == 1

    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")
    exported = export_approved_options_for_cost(b_clin, g, artifact_id="approved_plan")
    assert [o["id"] for o in exported] == ["A"]
    assert exported[0]["graft_volume_cm3"] is None
    assert "total_vnd" not in exported[0]
    assert exported[0]["metrics"]["estimated_cost_vnd"] is None

    # 2. estimated_cost_vnd sai kiểu (bool / <=0) hoặc cost_items rỗng -> fail closed
    for bad_metrics in (
        {"estimated_cost_vnd": True},
        {"estimated_cost_vnd": 0},
        {"estimated_cost_vnd": -1000},
        {"cost_items": []},
        {"cost_items": "implant_fixture"},
    ):
        c_bad = [_cand("BAD", 15, 1, 5, extra_metrics=bad_metrics)]
        r_bad = decide(c_bad, _cfg())
        g_bad = _review_chain()
        _approve(g_bad, "anatomy_canal", "implant_candidates", "approved_plan")
        b_bad = build_option_presentation(r_bad, c_bad, g_bad, artifact_id="implant_candidates", mode="patient")
        with pytest.raises(OptionsError):
            export_approved_options_for_cost(b_bad, g_bad, artifact_id="approved_plan")

    # 3. ReviewGraph bị hỏng phụ thuộc upstream -> OptionsError (không rò KeyError)
    g_broken = _review_chain()
    _approve(g_broken, "anatomy_canal", "implant_candidates", "approved_plan")
    g_broken.a["approved_plan"].depends_on.append("missing_upstream_node")
    with pytest.raises(OptionsError, match="ReviewGraph bị hỏng"):
        export_approved_options_for_cost(b_clin, g_broken, artifact_id="approved_plan")


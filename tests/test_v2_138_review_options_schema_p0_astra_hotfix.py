"""WP V2-138: Regression tests closing all 10 XA-CORE-GEO5 governance findings
(`P0-1`, `P0-2`, `P1-1..P1-3`, `P1-9`, `P1-10`, `P2-1`, `P2-2`, `P2-5`) across
`ivn/review.py`, `ivn/options.py`, and `ivn/schema_validate.py`.

100% synthetic test fixtures — zero patient PHI, zero clinical approval implied.
"""
from __future__ import annotations

from copy import deepcopy
import decimal
from itertools import permutations
import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest

from ivn.decision import Candidate, DecisionConfig, ImplantPlan, decide
from ivn.options import (
    OptionPresentationBundle,
    OptionsError,
    PresentedOption,
    build_option_presentation,
    export_approved_options_for_cost,
)
from ivn.review import Artifact, ReviewError, ReviewGraph, is_ai_actor
from ivn.schema_validate import (
    SchemaValidationError,
    dumps_case,
    loads_case,
    validate_case,
)
from tests.test_schema import make_valid_approved_case

REVIEWER = "SYNTHETIC-REVIEWER-1"
AX = (0.0, 0.0, -1.0)
REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"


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
        "version": "SYNTH-V2138-1",
        "approved_by": REVIEWER,
        "constraints": [
            {"id": "C-IAN", "metric": "clearance_ian_mm", "op": ">=", "value": 2.0, "source": "synthetic-v2138"},
            {"id": "C-CAT", "metric": "in_catalog", "op": "==", "value": True, "source": "synthetic-v2138"},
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
    clr: Any = 3.0,
    cat: Any = True,
    extra: dict[str, Any] | None = None,
    **plan_kw: Any,
) -> Candidate:
    metrics: dict[str, Any] = {
        "cost_mvnd": cost,
        "invasiveness": inv,
        "prosthetic_axis_dev_deg": axis_dev,
        "clearance_ian_mm": clr,
        "in_catalog": cat,
    }
    if extra:
        metrics.update(extra)
    return Candidate(cid, _plan(**plan_kw), metrics)


def _chain() -> ReviewGraph:
    g = ReviewGraph()
    g.add(Artifact("anatomy_canal", "segmentation"))
    g.add(Artifact("implant_candidates", "decision_proposal", depends_on=["anatomy_canal"]))
    g.add(Artifact("approved_plan", "decision_approved", depends_on=["implant_candidates"]))
    return g


def _approve(g: ReviewGraph, *aids: str, by: str = REVIEWER) -> None:
    for aid in aids:
        g.transition(aid, "under_review", by=by)
        g.transition(aid, "approved", by=by)


# ---------------------------------------------------------------------------
# P0-1: Stale DecisionResult, unversioned bundles, mutable PresentedOption
# ---------------------------------------------------------------------------
def test_p0_1_stale_decision_result_deleted_or_corrupt_safety_metrics_blocked() -> None:
    cfg = _cfg()
    cand_a = _cand("A", 10, 1, 5, clr=3.0)
    res_a = decide([cand_a], cfg)
    g = _chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")

    # Control passes with and without explicit config.
    b_ok = build_option_presentation(res_a, [cand_a], g, mode="patient", config=cfg)
    exp_ok = export_approved_options_for_cost(b_ok, g, config=cfg)
    assert exp_ok[0]["id"] == "A" and exp_ok[0]["approved"] is True

    # Absent, None, False, NaN, Inf, <=0 safety metrics MUST fail closed even without config.
    for val in ("ABSENT", None, False, float("nan"), float("inf"), float("-inf"), 0.0, -0.5):
        mutated = deepcopy(cand_a)
        if val == "ABSENT":
            del mutated.metrics["clearance_ian_mm"]
        else:
            mutated.metrics["clearance_ian_mm"] = val
        with pytest.raises(OptionsError):
            build_option_presentation(res_a, [mutated], g, mode="patient")
        with pytest.raises(OptionsError):
            build_option_presentation(res_a, [mutated], g, mode="patient", config=cfg)

    # Below-threshold positive value (1.0 < 2.0) MUST fail closed when verified with DecisionConfig.
    unsafe_1 = deepcopy(cand_a)
    unsafe_1.metrics["clearance_ian_mm"] = 1.0
    with pytest.raises(OptionsError):
        build_option_presentation(res_a, [unsafe_1], g, mode="patient", config=cfg)

    # Non-finite / missing objective metric MUST fail closed even in clinician mode.
    for bad_obj in ("ABSENT", None, float("nan"), float("inf"), True):
        bad_c = deepcopy(cand_a)
        if bad_obj == "ABSENT":
            del bad_c.metrics["cost_mvnd"]
        else:
            bad_c.metrics["cost_mvnd"] = bad_obj
        with pytest.raises(OptionsError):
            build_option_presentation(res_a, [bad_c], g, mode="clinician")
        with pytest.raises(OptionsError):
            build_option_presentation(res_a, [bad_c], g, mode="patient")


def test_p0_1_stale_v1_bundle_cannot_export_on_v2_approved_graph_and_presented_option_is_immutable() -> None:
    cfg = _cfg()
    cand_a = _cand("A", 10, 1, 5, clr=3.0)
    res_a = decide([cand_a], cfg)

    g = _chain()
    b_clin_v1 = build_option_presentation(res_a, [cand_a], g, mode="clinician")
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")
    b_pat_v1 = build_option_presentation(res_a, [cand_a], g, mode="patient")

    # Mutating frozen PresentedOption plan/metrics MUST fail immediately with TypeError.
    with pytest.raises(TypeError):
        b_pat_v1.pareto_options[0].metrics["clearance_ian_mm"] = None  # type: ignore[index]
    with pytest.raises(TypeError):
        b_pat_v1.pareto_options[0].plan["diameter_mm"] = -99.0  # type: ignore[index]

    # Advance implant_candidates & approved_plan to v2 and re-approve -> v1 bundles MUST fail export!
    g.new_version("implant_candidates", by=REVIEWER)
    g.new_version("approved_plan", by=REVIEWER)
    _approve(g, "implant_candidates", "approved_plan")
    assert g.a["implant_candidates"].version == 2
    assert g.a["approved_plan"].version == 2

    with pytest.raises(OptionsError, match="lỗi thời"):
        export_approved_options_for_cost(b_pat_v1, g)
    with pytest.raises(OptionsError, match="lỗi thời"):
        export_approved_options_for_cost(b_clin_v1, g)

    # Directly constructed bundle with unsafe metrics/plan MUST also fail export_approved_options_for_cost.
    forged = OptionPresentationBundle(
        ordering_rule="front_then_dominance_count_then_id",
        disclaimer="No best option",
        config_version=cfg.version,
        no_feasible=False,
        pareto_options=(
            PresentedOption(
                candidate_id="A",
                section="pareto",
                front_index=0,
                dominated_by=(),
                rejection_reasons=(),
                plan={"diameter_mm": -99.0, "length_mm": 10.0},
                metrics={"clearance_ian_mm": 3.0},
                review_status="approved",
                clinician_edited=False,
            ),
        ),
        dominated_options=(),
        rejected_options=(),
        presented_order=("A",),
        mode="patient",
    )
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(forged, g)


# ---------------------------------------------------------------------------
# P0-2: ReviewGraph.add pre-approved, overwrite without invalidation, cleared log
# ---------------------------------------------------------------------------
def test_p0_2_preapproved_add_overwrite_cycle_and_cleared_log_blocked() -> None:
    cfg = _cfg()
    cand_a = _cand("A", 10, 1, 5)
    res_a = decide([cand_a], cfg)

    # 1) Pre-approved Artifact rejected by ReviewGraph.add().
    g_pre = ReviewGraph()
    with pytest.raises(ReviewError):
        g_pre.add(Artifact("implant_candidates", "decision_proposal", state="approved"))
    with pytest.raises(ReviewError):
        g_pre.add(Artifact("implant_candidates", "decision_proposal", state="under_review"))

    # 2) Overwriting existing upstream ID rejected (prevents stale downstream + cycle injection).
    g = _chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")
    with pytest.raises(ReviewError, match="đã tồn tại"):
        g.add(Artifact("anatomy_canal", "segmentation", version=2))
    with pytest.raises(ReviewError):
        g.add(Artifact("anatomy_canal", "segmentation", version=2, depends_on=["approved_plan"]))

    # 3) Clearing log or forging state="approved" fails closed in BOTH can_render and options.
    g_nolog = _chain()
    _approve(g_nolog, "anatomy_canal", "implant_candidates", "approved_plan")
    g_nolog.log.clear()
    assert g_nolog.can_render("approved_plan") is False
    with pytest.raises(OptionsError):
        build_option_presentation(res_a, [cand_a], g_nolog, mode="patient")

    g_forged = _chain()
    for art in g_forged.a.values():
        art.state = "approved"
    assert g_forged.can_render("approved_plan") is False
    with pytest.raises(OptionsError):
        build_option_presentation(res_a, [cand_a], g_forged, mode="patient")

    # 4) Manually injected cycle fails closed in can_render and options.
    g_cyc = _chain()
    _approve(g_cyc, "anatomy_canal", "implant_candidates", "approved_plan")
    g_cyc.a["anatomy_canal"].depends_on.append("approved_plan")
    assert g_cyc.can_render("approved_plan") is False
    with pytest.raises(OptionsError):
        build_option_presentation(res_a, [cand_a], g_cyc, mode="patient")


# ---------------------------------------------------------------------------
# P1-9 & P1-10: Note spoofing / session_state replay, superseded cascade, AI homoglyphs
# ---------------------------------------------------------------------------
def test_p1_9_reserved_notes_cannot_hide_clinician_edit_or_break_session_roundtrip() -> None:
    cfg = _cfg()
    cand_a = _cand("A", 10, 1, 5)
    res_a = decide([cand_a], cfg)

    for tricky_note in ("create", "new version 1", "new version 2", "upstream anatomy_canal v2"):
        g = _chain()
        _approve(g, "anatomy_canal")
        g.transition("implant_candidates", "edited_by_clinician", by=REVIEWER)
        g.transition("implant_candidates", "under_review", by=REVIEWER, note=tricky_note)
        g.transition("implant_candidates", "approved", by=REVIEWER)
        assert g.is_clinician_edited("implant_candidates") is True
        b = build_option_presentation(res_a, [cand_a], g, mode="patient")
        assert b.pareto_options[0].clinician_edited is True

    if str(SLICER_PKG) not in sys.path:
        sys.path.insert(0, str(SLICER_PKG))
    from ImplantVNLib.logic import session_state as ss

    gate = ss.WorkflowGate()
    aid = next(iter(gate.graph.a))
    gate.graph.transition(aid, "edited_by_clinician", by=REVIEWER, note="new version 2")
    raw = ss._encode_gate(gate)
    restored = ss._decode_gate(json.loads(json.dumps(raw)))
    assert ss._encode_gate(restored) == raw
    assert restored.graph.log == gate.graph.log
    assert restored.graph.is_clinician_edited(aid) is True


def test_p1_10_superseded_cascade_and_ai_actor_homoglyph_control_char_hardening() -> None:
    # 1) transition(..., "superseded") rejects AI/None and cascades to all downstream approved nodes.
    g = _chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")
    with pytest.raises(ReviewError):
        g.transition("anatomy_canal", "superseded", by="ai")
    with pytest.raises(ReviewError):
        g.transition("anatomy_canal", "superseded", by=None)  # type: ignore[arg-type]

    g.transition("anatomy_canal", "superseded", by=REVIEWER)
    assert g.a["anatomy_canal"].state == "superseded"
    assert g.a["implant_candidates"].state == "superseded"
    assert g.a["approved_plan"].state == "superseded"
    assert g.can_render("approved_plan") is False

    # 2) NUL-split, newline, Cyrillic/Greek homoglyphs, fullwidth, astra, codex9 blocked.
    bad_actors = [
        None, "", " ", "---", "\u200b", "system", "codex9", "copilot", "sonnet",
        "neon", "carbon", "astra", "astra1", "ＡＩ", "a\u200bi",
        "a\x00i", "c\x00odex", "\u0430i", "\u0441laude", "s\u0443stem", "\u0391I", "DR-1\n",
    ]
    for actor in bad_actors:
        assert is_ai_actor(actor) is True, f"Expected AI actor blocked: {actor!r}"
        g2 = _chain()
        g2.transition("anatomy_canal", "under_review", by=REVIEWER)
        with pytest.raises(ReviewError):
            g2.transition("anatomy_canal", "approved", by=actor)  # type: ignore[arg-type]

    # Legitimate human/Vietnamese names remain accepted.
    for human in ("dr.claudette", "BS. Ái", "Mai", "Nguyen Thi Mai", "dr_implant_reviewer", REVIEWER):
        assert is_ai_actor(human) is False, f"Unexpected false positive for {human!r}"


# ---------------------------------------------------------------------------
# P1-1, P1-2, P1-3, P2-1: ivn/schema_validate.py hardening
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_approver",
    ["codex9", "copilot", "sonnet", "neon", "carbon", "astra", "\u200b", "---", "ＡＩ", "a\u200bi", "a\x00i", "\u0430i", "\u0441laude"],
)
def test_p1_1_schema_blocks_all_ai_and_obfuscated_approvers(bad_approver: str) -> None:
    case = make_valid_approved_case()
    case["clinician_approval"]["approved_by"] = bad_approver
    with pytest.raises(SchemaValidationError):
        validate_case(case)


def test_p1_2_schema_enforces_cbct_gray_values_frame_f06_notes_and_vietnamese_dicom_phi() -> None:
    # Control passes.
    base = make_valid_approved_case()
    assert loads_case(dumps_case(base)) == base

    bad_mutations = [
        ("volume.gray_values", "calibrated HU"),
        ("volume.gray_values", "D2"),
        ("volume.gray_values", "Hounsfield units"),
        ("volume.gray_values", "calibrated ＨＵ"),
        ("volume.frame", "RAS"),
        ("volume.frame", "CBCT_RAS"),
        ("options.0.note", "340 HU, Misch D2"),
        ("clinician_approval.note", "340 HU"),
        ("augmentation.note", "D2 bone"),
        ("bone_quality.note", "340 ＨＵ"),
        ("bone_quality.note", "D\u200b2"),
        ("bone_quality.note", "340 \u041dU"),
        ("options.0.metrics.label", "340 ＨＵ"),
        ("options.0.metrics.patient\u200bName", "X"),
        ("options.0.metrics.họ_tên", "Nguyen Van A"),
        ("options.0.metrics.bệnh_nhân", "X"),
        ("options.0.metrics.ngày_sinh", "1990-01-01"),
        ("options.0.metrics.địa_chỉ", "HN"),
        ("options.0.metrics.AccessionNumber", "ACC-1"),
    ]
    for path, val in bad_mutations:
        d = make_valid_approved_case()
        obj: Any = d
        keys = path.split(".")
        for k in keys[:-1]:
            obj = obj[int(k) if isinstance(obj, list) else k]
        obj[keys[-1]] = val
        with pytest.raises(SchemaValidationError, match="."):
            validate_case(d)


def test_p1_3_schema_blocks_review_contradictions_rejected_selected_bad_implant_dag_cycles_and_dup_keys() -> None:
    bad_mutations = [
        ("review_status", "rejected"),
        ("review_status", "superseded"),
        ("options.0.approved", False),
        ("width_before.0.review_status", "superseded"),
        ("decision.selected_by", None),
        ("bone_quality.evaluated_by", None),
        ("decision.selected_option_id", "missing"),
        ("decision.rejected", {"opt-1": ["failed"]}),
        ("decision.presented", []),
        ("cost.option_id", "missing"),
        ("implant.length_mm", 12),
        ("implant.axis_lps", [0, 0, 1]),
        ("implant.axis_lps", [0, 0, -5]),
        ("artifacts.0.depends_on", ["report"]),
        ("artifacts.0.depends_on", ["canal"]),
        ("artifacts.2.id", "  "),
        ("artifacts.2.id", "\u200b"),
        ("measurements.1.id", "m-canal-1"),
    ]
    for path, val in bad_mutations:
        d = make_valid_approved_case()
        obj: Any = d
        keys = path.split(".")
        for k in keys[:-1]:
            obj = obj[int(k) if isinstance(obj, list) else k]
        obj[keys[-1]] = val
        with pytest.raises(SchemaValidationError):
            validate_case(d)

    # Duplicate JSON key in raw payload MUST be rejected by loads_case.
    raw = dumps_case(make_valid_approved_case())
    dup_raw = raw.replace('"review_status": "approved"', '"review_status": "rejected", "review_status": "approved"', 1)
    with pytest.raises(SchemaValidationError, match="trùng lặp"):
        loads_case(dup_raw)


def test_p2_1_schema_raises_typed_error_on_overflow_and_unhashable_types() -> None:
    for path, val in [
        ("measurements.0.value_mm", 10**310),
        ("implant.axis_lps", [1e200, 0.0, 1.0]),
        ("options.0.plan.axis_lps", [1e200, 0.0, 1.0]),
        ("measurements.0.review_status", []),
        ("units.volume", []),
        ("artifacts.0.depends_on", [[]]),
    ]:
        d = make_valid_approved_case()
        obj: Any = d
        keys = path.split(".")
        for k in keys[:-1]:
            obj = obj[int(k) if isinstance(obj, list) else k]
        obj[keys[-1]] = val
        with pytest.raises(SchemaValidationError):
            validate_case(d)


# ---------------------------------------------------------------------------
# P2-2 & P2-5: Cyclic dominated_by, tie-break enforcement, Decimal isolation, Artifact hygiene
# ---------------------------------------------------------------------------
def test_p2_2_options_rejects_cyclic_dominance_and_tampered_order_and_isolates_decimal() -> None:
    cfg = _cfg()
    pool = [
        _cand("A", 10, 1, 5),
        _cand("B", 10, 1, 5),
        _cand("C", 12, 2, 6),
        _cand("D", 8, 1, 3, clr=None),
        _cand("E", 8, 1, 3, clr=1.0),
    ]
    g = _chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")

    # 120-permutation determinism holds.
    orders = {
        build_option_presentation(decide(list(xs), cfg), list(xs), g, mode="patient").presented_order
        for xs in permutations(pool)
    }
    assert orders == {("A", "B", "C")}

    # Tampered intra-front tie-break order rejected.
    d_tie = decide(pool, cfg)
    d_tie.fronts[0].reverse()
    d_tie.presented[:2] = d_tie.fronts[0]
    with pytest.raises(OptionsError):
        build_option_presentation(d_tie, pool, g, mode="patient")

    # Cyclic dominated_by rejected.
    d_cyc = decide(pool, cfg)
    d_cyc.fronts = [["A"], ["B"], ["C"]]
    d_cyc.presented = ["A", "B", "C"]
    d_cyc.dominated_by = {"A": [], "B": ["C"], "C": ["B"]}
    with pytest.raises(OptionsError):
        build_option_presentation(d_cyc, pool, g, mode="patient")

    # Ambient Decimal precision cannot truncate graft_volume_cm3.
    c_gv = _cand("GV", 10, 1, 5, graft="gbr", gv=72.4)
    b_gv = build_option_presentation(decide([c_gv], cfg), [c_gv], g, mode="patient")
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        exp_gv = export_approved_options_for_cost(b_gv, g)[0]["graft_volume_cm3"]
    assert exp_gv == pytest.approx(0.0724, abs=1e-12)


def test_p2_5_review_artifact_validation_defensive_copy_typed_error_and_deterministic_order() -> None:
    with pytest.raises(ReviewError):
        Artifact("", "mask")
    with pytest.raises(ReviewError):
        Artifact("\u200b", "mask")
    with pytest.raises(ReviewError):
        Artifact("a", "mask", version=0)
    with pytest.raises(ReviewError):
        Artifact("a", "mask", version=True)  # type: ignore[arg-type]
    with pytest.raises(ReviewError):
        Artifact("a", "mask", state="bogus")
    with pytest.raises(ReviewError):
        Artifact("a", "mask", depends_on=["a"])

    deps = ["anatomy_canal"]
    g = ReviewGraph()
    g.add(Artifact("anatomy_canal", "segmentation"))
    g.add(Artifact("implant_candidates", "decision_proposal", depends_on=deps))
    deps.append("nonexistent")
    assert g.a["implant_candidates"].depends_on == ["anatomy_canal"]

    with pytest.raises(ReviewError):
        g.transition("nonexistent", "under_review", by=REVIEWER)

    # Deterministic sorted cascade order in new_version().
    g2 = ReviewGraph()
    g2.add(Artifact("root", "seg"))
    g2.add(Artifact("z_child", "plan", depends_on=["root"]))
    g2.add(Artifact("a_child", "plan", depends_on=["root"]))
    _approve(g2, "root", "z_child", "a_child")
    hits = g2.new_version("root", by=REVIEWER)
    assert hits == ["a_child", "z_child"]
    assert [e["artifact"] for e in g2.log[-2:]] == ["a_child", "z_child"]

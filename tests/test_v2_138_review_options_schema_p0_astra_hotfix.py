"""WP V2-138: Regression tests closing all 10 XA-CORE-GEO5 governance findings
(`P0-1`, `P0-2`, `P1-1..P1-3`, `P1-9`, `P1-10`, `P2-1`, `P2-2`, `P2-5`) across
`ivn/review.py`, `ivn/options.py`, and `ivn/schema_validate.py`.

100% synthetic test fixtures — zero patient PHI, zero clinical approval implied.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import decimal
from itertools import permutations
import json
import math
from pathlib import Path
import sys
from typing import Any
import unicodedata

import pytest

from ivn.decision import Candidate, Constraint, DecisionConfig, DecisionResult, ImplantPlan, decide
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
    # 1) Direct transition(..., "superseded") is disallowed (forces new_version() for clean session_state replay).
    g = _chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")
    with pytest.raises(ReviewError):
        g.transition("anatomy_canal", "superseded", by="ai")
    with pytest.raises(ReviewError):
        g.transition("anatomy_canal", "superseded", by=None)  # type: ignore[arg-type]
    with pytest.raises(ReviewError, match="new_version"):
        g.transition("anatomy_canal", "superseded", by=REVIEWER)

    # new_version() cleanly bumps version and cascades superseded downstream.
    hit = g.new_version("anatomy_canal", by=REVIEWER)
    assert set(hit) == {"implant_candidates", "approved_plan"}
    assert g.a["implant_candidates"].state == "superseded"
    assert g.a["approved_plan"].state == "superseded"
    assert g.can_render("approved_plan") is False

    # 2) NUL-split, newline, Cyrillic/Greek homoglyphs (incl. Greek sigma), fullwidth, o1/o3/qwen/grok blocked.
    bad_actors = [
        None, "", " ", "---", "\u200b", "system", "codex9", "copilot", "sonnet",
        "neon", "carbon", "astra", "astra1", "ＡＩ", "a\u200bi",
        "a\x00i", "c\x00odex", "\u0430i", "\u0441laude", "s\u0443stem", "\u0391I", "DR-1\n",
        "\u03c3ystem", "o1", "o3", "qwen", "grok", "o3-mini", "qwen2",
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

    # Ambient Decimal precision cannot truncate graft_volume_cm3 (distinct approved plan uses its own graph).
    g_gv = _chain()
    _approve(g_gv, "anatomy_canal", "implant_candidates", "approved_plan")
    c_gv = _cand("GV", 10, 1, 5, graft="gbr", gv=72.4)
    b_gv = build_option_presentation(decide([c_gv], cfg), [c_gv], g_gv, mode="patient")
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        exp_gv = export_approved_options_for_cost(b_gv, g_gv)[0]["graft_volume_cm3"]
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


# ---------------------------------------------------------------------------
# R2 Regression Tests closing ALL 8 AUDIT_V2138.md findings (2 P0, 4 P1, 2 P2)
# ---------------------------------------------------------------------------
def test_r2_p0_1_all_four_options_safety_and_version_bypasses_closed() -> None:
    cfg = _cfg()
    cand_a = _cand("A", 10, 1, 5, clr=3.0)
    res_a = decide([cand_a], cfg)
    g = _chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")

    # 1) Exact Astra P0-1 no-config call: clr mutated 3.0 -> 1.0 MUST fail closed even with config=None.
    x = deepcopy(cand_a)
    x.metrics["clearance_ian_mm"] = 1.0
    assert decide([x], cfg).no_feasible is True
    with pytest.raises(OptionsError):
        build_option_presentation(res_a, [x], g, mode="patient")
    b_clin_x = build_option_presentation(res_a, [x], g, mode="clinician")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_clin_x, g)

    # 2) Multi-safety-key None/NaN/Inf bypass: 2nd safety key cannot mask None/NaN/Inf on clearance_ian_mm.
    c_two = _cand("A", 10, 1, 5, clr=3.0, extra={"min_bone_wall_mm": 2.0})
    res_two = decide([c_two], cfg)
    for bad_clr in (None, float("nan"), float("inf"), float("-inf")):
        c_mut = deepcopy(c_two)
        c_mut.metrics["clearance_ian_mm"] = bad_clr
        with pytest.raises(OptionsError):
            build_option_presentation(res_two, [c_mut], g, mode="patient")
        b_clin_mut = build_option_presentation(res_two, [c_mut], g, mode="clinician")
        with pytest.raises(OptionsError):
            export_approved_options_for_cost(b_clin_mut, g)

    # 3) All negative safety distances and True collision flags MUST fail closed.
    unsafe_extras = [
        {"clearance_sinus_mm": -5.0},
        {"clearance_effective_ian_mm": -5.0},
        {"min_bone_wall_mm": -2.0},
        {"residual_bone_height_mm": -2.0},
        {"bone_containment": -1.0},
        {"pair_min_surface_distance_mm": -3.0},
        {"collision_sinus": True},
        {"collision_adjacent_tooth": True},
        {"collision_nerve": True},
        {"collision_mental_foramen": True},
        {"collision_root": True},
        {"collision_canal": True},
    ]
    for extra in unsafe_extras:
        c_bad = _cand("A", 10, 1, 5, clr=3.0, extra=extra)
        r_bad = decide([c_bad], cfg)
        with pytest.raises(OptionsError):
            build_option_presentation(r_bad, [c_bad], g, mode="patient")
        b_clin_bad = build_option_presentation(r_bad, [c_bad], g, mode="clinician")
        with pytest.raises(OptionsError):
            export_approved_options_for_cost(b_clin_bad, g)

    # 4a) Unversioned OptionPresentationBundle (source_artifact_id=None) MUST fail export on any graph.
    unversioned = OptionPresentationBundle(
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
                plan={"diameter_mm": 4.0, "length_mm": 10.0},
                metrics={"clearance_ian_mm": 3.0, "in_catalog": True},
                review_status="approved",
                clinician_edited=False,
            ),
        ),
        dominated_options=(),
        rejected_options=(),
        presented_order=("A",),
        mode="patient",
    )
    with pytest.raises(OptionsError, match="source_artifact_id"):
        export_approved_options_for_cost(unversioned, g)

    # 4b) Forged DecisionResult with objectives=[] MUST NOT skip Pareto verification.
    c_dom_a = _cand("A", 10, 1, 5, clr=3.0)
    c_dom_b = _cand("B", 20, 2, 10, clr=3.0)
    forged_empty_obj = DecisionResult(
        engine_version="de-0.1",
        config_version=cfg.version,
        rejected={},
        fronts=[["B"], ["A"]],
        dominated_by={"B": [], "A": ["B"]},
        presented=["B", "A"],
        objectives=[],
    )
    with pytest.raises(OptionsError, match="objectives"):
        build_option_presentation(forged_empty_obj, [c_dom_a, c_dom_b], g, mode="patient")


def test_r2_p0_2_events_log_desync_bypass_closed() -> None:
    cfg = _cfg()
    cand_a = _cand("A", 10, 1, 5, clr=3.0)
    res_a = decide([cand_a], cfg)

    g = _chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")
    b_v1 = build_option_presentation(res_a, [cand_a], g, mode="patient")
    assert g.can_render("approved_plan") is True

    # Desyncing _events (clear or pop) + silent version bump MUST fail closed everywhere.
    g.a["anatomy_canal"].version = 2
    g._events.clear()
    assert g.can_render("approved_plan") is False
    assert g.has_valid_human_approval("anatomy_canal") is False
    with pytest.raises(OptionsError):
        build_option_presentation(res_a, [cand_a], g, mode="patient")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_v1, g)

    g2 = _chain()
    _approve(g2, "anatomy_canal", "implant_candidates", "approved_plan")
    g2._events.pop()
    assert g2.can_render("approved_plan") is False
    with pytest.raises(OptionsError):
        build_option_presentation(res_a, [cand_a], g2, mode="patient")


def test_r2_p1_1_f06_quantitative_bypasses_closed() -> None:
    # Control passes with clean negation disclaimer.
    base = make_valid_approved_case()
    validate_case(base)

    gv_bad = [
        "uncalibrated 340 HU",
        "not calibrated - 850 HU",
        "D/2",
        "H_U",
        "GV 850",
        "mật độ xương 850",
    ]
    for val in gv_bad:
        d = make_valid_approved_case()
        d["volume"]["gray_values"] = val
        with pytest.raises(SchemaValidationError):
            validate_case(d)

    note_bad = [
        "D/2",
        "D.2",
        "D__2",
        "H_U",
        "H-U",
        "GV 850",
        "mật độ xương 850",
        "bone density 850",
    ]
    for val in note_bad:
        for path_fn in (
            lambda c, v=val: c["options"][0].__setitem__("note", v),
            lambda c, v=val: c["bone_quality"].__setitem__("note", v),
        ):
            d = make_valid_approved_case()
            path_fn(d)
            with pytest.raises(SchemaValidationError):
                validate_case(d)

    d_rej = make_valid_approved_case()
    d_rej["decision"]["rejected"] = {"opt-99": ["340 HU, Misch D2"]}
    with pytest.raises(SchemaValidationError):
        validate_case(d_rej)


def test_r2_p1_2_compound_phi_keys_and_string_value_phi_closed_zero_echo() -> None:
    bad_keys = [
        "patient_name_vi",
        "ho_ten_bn",
        "my_patient_id",
        "dob_str",
        "mrn_code",
        "AccessionNumber1",
        "RequestedProcedureID",
    ]
    for bad_k in bad_keys:
        d = make_valid_approved_case()
        d["options"][0]["metrics"][bad_k] = "SYNTH"
        with pytest.raises(SchemaValidationError) as exc_info:
            validate_case(d)
        assert bad_k not in str(exc_info.value)

    bad_notes = [
        ("options", "PatientName: Nguyen Van A, DOB 1990-01-01, SDT 0912345678"),
        ("approval", "PatientBirthDate=20000101 patient@clinic.vn"),
    ]
    for where, bad_val in bad_notes:
        d = make_valid_approved_case()
        if where == "options":
            d["options"][0]["note"] = bad_val
        else:
            d["clinician_approval"]["note"] = bad_val
        with pytest.raises(SchemaValidationError) as exc_info:
            validate_case(d)
        assert "Nguyen Van A" not in str(exc_info.value)
        assert "patient@clinic.vn" not in str(exc_info.value)
        assert "0912345678" not in str(exc_info.value)


def test_r2_p1_3_semantic_contradictions_and_nfc_duplicate_ids_closed() -> None:
    # 1) draft_ai / under_review contradicting clinician_approval.status='approved'
    for st in ("draft_ai", "under_review"):
        d = make_valid_approved_case()
        d["review_status"] = st
        with pytest.raises(SchemaValidationError):
            validate_case(d)

    # 1b) option.approved=True with non-approved option review_status
    d_opt_st = make_valid_approved_case()
    d_opt_st["options"][0]["review_status"] = "draft_ai"
    with pytest.raises(SchemaValidationError):
        validate_case(d_opt_st)

    # 2) decision.fronts=[] and decision.presented=[] with selected_option_id='opt-1'
    d_empty = make_valid_approved_case()
    d_empty["decision"]["fronts"] = []
    d_empty["decision"]["presented"] = []
    d_empty["decision"]["dominated_by"] = {}
    d_empty["decision"]["selected_option_id"] = "opt-1"
    with pytest.raises(SchemaValidationError):
        validate_case(d_empty)

    # 3) Unlisted approved option not in decision.presented
    d_unlisted = make_valid_approved_case()
    extra_opt = deepcopy(d_unlisted["options"][0])
    extra_opt["id"] = "opt-unlisted"
    d_unlisted["options"].append(extra_opt)
    with pytest.raises(SchemaValidationError):
        validate_case(d_unlisted)

    # 4) NFC vs NFD duplicate measurements[*].id
    d_dup = make_valid_approved_case()
    d_dup["measurements"][0]["id"] = unicodedata.normalize("NFC", "m-vùng-1")
    d_dup["measurements"][1]["id"] = unicodedata.normalize("NFD", "m-vùng-1")
    with pytest.raises(SchemaValidationError):
        validate_case(d_dup)


def test_r2_p1_4_p2_2_session_state_roundtrip_and_mutated_artifact_rejected() -> None:
    if str(SLICER_PKG) not in sys.path:
        sys.path.insert(0, str(SLICER_PKG))
    from ImplantVNLib.logic import session_state as ss

    # P1-4: Direct transition to superseded blocked; new_version() round-trips cleanly through _decode_gate.
    gate = ss.WorkflowGate()
    gate.graph.transition("case_intake", "under_review", by=REVIEWER)
    gate.graph.transition("case_intake", "approved", by=REVIEWER)
    with pytest.raises(ReviewError):
        gate.graph.transition("case_intake", "superseded", by=REVIEWER)
    gate.graph.new_version("case_intake", by=REVIEWER)
    raw = ss._encode_gate(gate)
    restored = ss._decode_gate(json.loads(json.dumps(raw)))
    assert ss._encode_gate(restored) == raw
    assert restored.graph.log == gate.graph.log

    # P2-2: Post-init mutated Artifact (a.version = -5) rejected inside ReviewGraph.add().
    g = ReviewGraph()
    bad_art = Artifact("mutated_node", "mask")
    bad_art.version = -5
    with pytest.raises(ReviewError):
        g.add(bad_art)


# ---------------------------------------------------------------------------
# R3 Regression Tests closing ALL 7 AUDIT_V2138R.md findings (1 P0, 3 P1, 3 P2)
# ---------------------------------------------------------------------------
def test_r3_p0_1_clinician_export_safety_keys_null_collisions_and_ancestor_upstream_binding_closed() -> None:
    cfg = _cfg()
    g = _chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")

    # Repro 1: clinician -> export MUST enforce required_safety_keys parity across all bundle options.
    c_a = _cand("A", 10, 1, 5, clr=3.0, extra={"min_bone_wall_mm": 2.0})
    c_b = _cand("B", 12, 2, 6, clr=3.5, extra={"min_bone_wall_mm": 2.0})
    res_ab = decide([c_a, c_b], cfg)
    mut_a = deepcopy(c_a)
    del mut_a.metrics["clearance_ian_mm"]
    with pytest.raises(OptionsError):
        build_option_presentation(res_ab, [mut_a, c_b], g, mode="patient")
    b_clin_ab = build_option_presentation(res_ab, [mut_a, c_b], g, mode="clinician")
    with pytest.raises(OptionsError, match="clearance_ian_mm"):
        export_approved_options_for_cost(b_clin_ab, g)

    # Also blocked when the sibling holding clearance_ian_mm is in rejected_options.
    c_rej = _cand("R", 8, 1, 4, clr=1.0, extra={"min_bone_wall_mm": 2.0})
    res_ar = decide([c_a, c_rej], cfg)
    b_clin_ar = build_option_presentation(res_ar, [mut_a, c_rej], g, mode="clinician")
    with pytest.raises(OptionsError, match="clearance_ian_mm"):
        export_approved_options_for_cost(b_clin_ar, g)

    # Repro 2: unmeasured hard collision / overlap / violation_count=None MUST fail closed.
    r_base = decide([_cand("A", 10, 1, 5, clr=3.0)], cfg)
    for null_flag in (
        {"collision_ian": None},
        {"collision_canal": None},  # even while clearance_ian_mm=3.0 is finite!
        {"clearance_sinus_mm": 4.0, "collision_canal": None},
        {"clearance_sinus_mm": 4.0, "collision_sinus": None},
        {"collision_nerve": None},
        {"collision_drill": None},
        {"collision_drill_canal": None},
        {"collision_canal_path": None},
        {"pair_overlap": None},
        {"violation_count": None},
        {"pair_violation_count": None},
    ):
        c_null = _cand("A", 10, 1, 5, clr=3.0, extra=null_flag)
        with pytest.raises(OptionsError):
            build_option_presentation(r_base, [c_null], g, mode="patient")
        b_clin_null = build_option_presentation(r_base, [c_null], g, mode="clinician")
        with pytest.raises(OptionsError):
            export_approved_options_for_cost(b_clin_null, g)

    # Repro 3a: ancestor artifact (anatomy_canal) MUST be rejected directly in patient mode AND on export.
    res_single = decide([c_a], cfg)
    with pytest.raises(OptionsError):
        build_option_presentation(res_single, [c_a], g, artifact_id="anatomy_canal", mode="patient")
    b_anat_v1 = build_option_presentation(res_single, [c_a], g, artifact_id="anatomy_canal", mode="clinician")
    assert all(o.review_status != "approved" for o in b_anat_v1.pareto_options)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_anat_v1, g, artifact_id="approved_plan")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_anat_v1, g, artifact_id="implant_candidates")

    g_v2 = _chain()
    _approve(g_v2, "anatomy_canal", "implant_candidates", "approved_plan")
    b_anat_stale = build_option_presentation(res_single, [c_a], g_v2, artifact_id="anatomy_canal", mode="clinician")
    g_v2.new_version("implant_candidates", by=REVIEWER)
    g_v2.new_version("approved_plan", by=REVIEWER)
    _approve(g_v2, "implant_candidates", "approved_plan")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_anat_stale, g_v2, artifact_id="approved_plan")

    # Repro 3b: forged OptionPresentationBundle with upstream_versions=() MUST fail export when graph has upstream.
    forged_no_up = OptionPresentationBundle(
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
                plan={"diameter_mm": 4.0, "length_mm": 10.0},
                metrics={"clearance_ian_mm": 3.0, "in_catalog": True},
                review_status="approved",
                clinician_edited=False,
            ),
        ),
        dominated_options=(),
        rejected_options=(),
        presented_order=("A",),
        mode="patient",
        source_artifact_id="approved_plan",
        source_artifact_version=2,
        upstream_versions=(),
    )
    with pytest.raises(OptionsError, match="upstream"):
        export_approved_options_for_cost(forged_no_up, g_v2, artifact_id="approved_plan")


def test_r3_p1_1_all_f06_quantitative_claims_blocked_and_clean_controls_pass() -> None:
    f06_narrative_claims = [
        "HUraw",
        "meanHU",
        "huMean",
        "850 H=U",
        "850 H:U",
        "D=2",
        "Độ xám: 850",
        "độ xám 850",
        "gray value: 850",
        "gray value 850",
        "mật độ là 850",
        "bone class 2",
        "xương loại 2",
        "Q&B",
    ]
    for claim in f06_narrative_claims:
        for setter in (
            lambda d, v=claim: d["options"][0].__setitem__("note", v),
            lambda d, v=claim: d["bone_quality"].__setitem__("note", v),
            lambda d, v=claim: d["decision"].__setitem__("rejected", {"opt-99": [v]}),
            lambda d, v=claim: d["augmentation"].__setitem__("note", v),
            lambda d, v=claim: d["clinician_approval"].__setitem__("note", v),
            lambda d, v=claim: d["measurements"][0].__setitem__("note", v),
        ):
            case = make_valid_approved_case()
            setter(case)
            with pytest.raises(SchemaValidationError):
                validate_case(case)

    f06_gv_claims = [
        "uncalibrated HU ~ 340",
        "uncalibrated HU is 340",
        "HUraw",
        "meanHU",
        "850 H=U",
        "850 H:U",
        "D=2",
        "Độ xám: 850",
        "uncalibrated gray value: 850",
        "uncalibrated xương loại 2",
        "bone class 2",
        "Q&B",
    ]
    for gv_claim in f06_gv_claims:
        case = make_valid_approved_case()
        case["volume"]["gray_values"] = gv_claim
        with pytest.raises(SchemaValidationError):
            validate_case(case)

    # Clean positive controls: SHA-256 hashes (containing d2/00100010/0123456789), EN/VN disclaimers, VN clinical prose.
    clean = make_valid_approved_case()
    tricky_sha = "d2" + "00100010" + "0123456789" + ("a1b2c3f4" * 5) + "ef01"
    assert len(tricky_sha) == 64
    clean["source"]["manifest_sha256"] = tricky_sha
    clean["notes"] = (
        f"Chủ động điều chỉnh hướng đặt trụ 3D, dự phòng 2 mm, BS. Ái đã kiểm tra; last_hash={tricky_sha}"
    )
    for valid_gv in (
        "rescaled stored values; CBCT gray value ≠ calibrated HU",
        "GV chưa hiệu chuẩn · UNVERIFIED / ESTIMATED · cần bác sĩ duyệt",
        "Giá trị độ xám CBCT chưa hiệu chuẩn, không phải HU",
    ):
        clean["volume"]["gray_values"] = valid_gv
        validate_case(clean)


def test_r3_p1_2_all_phi_dicom_bypasses_exempt_paths_and_four_zero_echo_leaks_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ivn.schema_validate as sv

    bad_phi_keys = [
        "AdmissionID",
        "(0010,0010)",
        "(0010,0020)",
        "00100010",
        "00100020",
        "(0008,0050)",
        "00080050",
        "dob.str",
        "mrn.code",
        "patient/name",
        "patient:id",
        "first_name",
        "last_name",
        "surname",
        "can_cuoc",
        "chung_minh",
        "acce\u03c3\u03c3ion_number",
        "addre\u03c3\u03c3",
        "ngay_\u03c3inh",
    ]
    for bad_k in bad_phi_keys:
        d = make_valid_approved_case()
        d["options"][0]["metrics"][bad_k] = "SYNTH_VAL"
        with pytest.raises(SchemaValidationError) as exc_info:
            validate_case(d)
        msg = str(exc_info.value)
        assert bad_k not in msg

    bad_phi_values = [
        ("AdmissionID: ADM-999", "ADM-999"),
        ("(0010,0010) Nguyen Van A", "Nguyen Van A"),
        ("00100010 Nguyen Van A", "Nguyen Van A"),
        ("InstitutionName: Benh vien ABC", "Benh vien ABC"),
        ("ReferringPhysicianName: Dr. Smith", "Dr. Smith"),
        ("FirstName: Nguyen, LastName: An", "Nguyen"),
        ("Address: 123 Le Loi", "123 Le Loi"),
        ("Phone: 1234-5678", "1234-5678"),
        ("CanCuoc: ABC12345", "ABC12345"),
        ("Passport: B1234567", "B1234567"),
        ("StudyDate: 20260101", "20260101"),
        ("a@b.c", "a@b.c"),
        ("+65123456", "+65123456"),
    ]
    for bad_val, secret_token in bad_phi_values:
        d = make_valid_approved_case()
        d["options"][0]["note"] = bad_val
        with pytest.raises(SchemaValidationError) as exc_info:
            validate_case(d)
        assert secret_token not in str(exc_info.value)

    # Narrowed path exemptions: source.cbct & volume.sorted_by MUST NOT pass arbitrary PHI/emails/phones.
    phi_payload = "PatientName: Nguyen Van A patient@clinic.vn 0912345678"
    for mut in (
        lambda c: c["source"].__setitem__("cbct", phi_payload),
        lambda c: c["source"].__setitem__("cbct", "a@b.c"),
        lambda c: c["source"].__setitem__("cbct", "+65123456"),
        lambda c: c["volume"].__setitem__("sorted_by", phi_payload),
        lambda c: c["volume"].__setitem__("sorted_by", "ImagePositionPatient · a@b.c"),
        lambda c: c["volume"].__setitem__("sorted_by", "ImagePositionPatient · +65123456"),
    ):
        d = make_valid_approved_case()
        mut(d)
        with pytest.raises(SchemaValidationError) as exc_info:
            validate_case(d)
        msg = str(exc_info.value)
        for forbidden in ("Nguyen Van A", "patient@clinic.vn", "0912345678", "a@b.c", "+65123456"):
            assert forbidden not in msg

    # Zero-echo leak 1: PHI key + PHI value inside options[0].metrics.
    d1 = make_valid_approved_case()
    d1["options"][0]["metrics"]["patient_name_vi"] = "PatientName: Nguyen Van A, 0912345678"
    with pytest.raises(SchemaValidationError) as exc1:
        validate_case(d1)
    for tok in ("patient_name_vi", "Nguyen Van A", "0912345678"):
        assert tok not in str(exc1.value)

    # Zero-echo leak 2: combined PHI + F06 claim in notes / gray_values.
    for note_mut in (
        lambda c: c["options"][0].__setitem__("note", "PatientName: Nguyen Van A, patient@clinic.vn, 340 HU"),
        lambda c: c["measurements"][0].__setitem__("note", "PatientName: Nguyen Van A, patient@clinic.vn, 340 HU"),
        lambda c: c["augmentation"].__setitem__("note", "PatientName: Nguyen Van A, patient@clinic.vn, D2"),
        lambda c: c["bone_quality"].__setitem__("note", "PatientName: Nguyen Van A, patient@clinic.vn, 340 HU"),
        lambda c: c["clinician_approval"].__setitem__("note", "PatientName: Nguyen Van A, patient@clinic.vn, 340 HU"),
        lambda c: c["volume"].__setitem__("gray_values", "PatientName: Nguyen Van A, calibrated 340 HU"),
    ):
        d2 = make_valid_approved_case()
        note_mut(d2)
        with pytest.raises(SchemaValidationError) as exc2:
            validate_case(d2)
        for tok in ("Nguyen Van A", "patient@clinic.vn"):
            assert tok not in str(exc2.value)

    # Zero-echo leaks 3 & 4 (even if Draft202012Validator is present and would echo property names!):
    class _EchoingValidator:
        def __init__(self, schema: Any) -> None:
            self.schema = schema

        def iter_errors(self, data: Any) -> list[Any]:
            return [type("E", (), {"absolute_path": [], "message": f"Additional properties: {list(data.keys())!r}"})()]

    monkeypatch.setattr(sv, "Draft202012Validator", _EchoingValidator)

    d3 = make_valid_approved_case()
    d3["options"][0]["metrics"]["patient_name_hu"] = "SYNTH_VAL"
    with pytest.raises(SchemaValidationError) as exc3:
        validate_case(d3)
    assert "patient_name_hu" not in str(exc3.value)

    d4 = make_valid_approved_case()
    d4["PatientName"] = "Nguyen Van A"
    with pytest.raises(SchemaValidationError) as exc4:
        validate_case(d4)
    assert "PatientName" not in str(exc4.value)
    assert "Nguyen Van A" not in str(exc4.value)


def test_r3_p1_3_canonical_r16_unsegmented_root_none_and_sinus_lift_crestal_supported() -> None:
    r16_cfg = DecisionConfig.from_dict({
        "version": "SYNTH-R16-DEC-1",
        "approved_by": REVIEWER,
        "constraints": [
            {"id": "C-RBH", "metric": "residual_bone_height_mm", "op": ">", "value": 0.0, "source": "synth-r16"},
            {"id": "C-WALL", "metric": "min_bone_wall_effective_mm", "op": ">=", "value": 0.25, "source": "synth-r16"},
            {"id": "C-CONT", "metric": "bone_containment_ratio", "op": ">=", "value": 0.95, "source": "synth-r16"},
            {"id": "C-CAT", "metric": "in_catalog", "op": "==", "value": True, "source": "synth-r16"},
        ],
        "objectives": [
            {"metric": "estimated_cost_vnd", "sense": "min"},
            {"metric": "intervention_level", "sense": "min"},
        ],
    })

    for lift_graft in ("sinus_lift_lateral", "sinus_lift_crestal", "sinus_lift_closed"):
        g = _chain()
        _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")
        r16_lift = Candidate(
            id=f"SYNTH-3.5x8.5__p0000__{lift_graft}_0",
            plan=_plan(d=3.5, length=8.5, p=(0.0, 0.0, 5.3), ax=(0.0, 0.0, 1.0), graft=lift_graft, gv=180.0),
            metrics={
                "clearance_canal_mm": None,
                "clearance_canal_effective_mm": None,
                "collision_canal": None,
                "clearance_sinus_mm": 0.0,
                "clearance_sinus_effective_mm": -0.2,
                "collision_sinus": True,
                "residual_bone_height_mm": 4.8,
                "clearance_root_mm": None,
                "clearance_root_effective_mm": None,
                "collision_root": None,
                "min_bone_wall_mm": 1.6,
                "min_bone_wall_effective_mm": 1.4,
                "bone_containment_ratio": 1.0,
                "intervention_level": 2,
                "estimated_cost_vnd": 25_000_000,
                "in_catalog": True,
            },
        )
        r16_short = Candidate(
            id="SYNTH-4.0x3.5__p0000__none",
            plan=_plan(kind="short", d=4.0, length=3.5, p=(0.0, 0.0, 5.3), ax=(0.0, 0.0, 1.0), graft="none", gv=None),
            metrics={
                "clearance_canal_mm": None,
                "clearance_canal_effective_mm": None,
                "collision_canal": None,
                "clearance_sinus_mm": 0.9,
                "clearance_sinus_effective_mm": 0.7,
                "collision_sinus": False,
                "residual_bone_height_mm": 4.8,
                "clearance_root_mm": None,
                "clearance_root_effective_mm": None,
                "collision_root": None,
                "min_bone_wall_mm": 1.4,
                "min_bone_wall_effective_mm": 1.2,
                "bone_containment_ratio": 1.0,
                "intervention_level": 0,
                "estimated_cost_vnd": 17_800_000,
                "in_catalog": True,
            },
        )
        res = decide([r16_short, r16_lift], r16_cfg)
        b_pat = build_option_presentation(res, [r16_short, r16_lift], g, mode="patient")
        b_clin = build_option_presentation(res, [r16_short, r16_lift], g, mode="clinician")
        exp = export_approved_options_for_cost(b_pat, g)
        assert exp == export_approved_options_for_cost(b_clin, g)
        assert len(exp) == 2

        # If sibling has finite clearance_root_mm (adjacent_roots WAS segmented), None on sibling MUST fail closed!
        seg_short = deepcopy(r16_short)
        seg_short.metrics["clearance_root_mm"] = 2.1
        seg_short.metrics["clearance_root_effective_mm"] = 1.9
        seg_short.metrics["collision_root"] = False
        res_mixed = decide([seg_short, r16_lift], r16_cfg)
        with pytest.raises(OptionsError, match="root"):
            build_option_presentation(res_mixed, [seg_short, r16_lift], g, mode="patient")
        b_clin_mixed = build_option_presentation(res_mixed, [seg_short, r16_lift], g, mode="clinician")
        with pytest.raises(OptionsError, match="root"):
            export_approved_options_for_cost(b_clin_mixed, g)


def test_r3_p2_1_p2_2_p2_3_empty_plan_dup_objectives_empty_options_and_non_latest_log_tamper() -> None:
    cfg = _cfg()
    g = _chain()
    _approve(g, "anatomy_canal", "implant_candidates", "approved_plan")

    # P2-1(a): Directly constructed PresentedOption(..., plan={}) MUST fail export even with config=None.
    empty_plan_bundle = OptionPresentationBundle(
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
                plan={},
                metrics={"clearance_ian_mm": 3.0, "in_catalog": True},
                review_status="approved",
                clinician_edited=False,
            ),
        ),
        dominated_options=(),
        rejected_options=(),
        presented_order=("A",),
        mode="patient",
        source_artifact_id="implant_candidates",
        source_artifact_version=1,
        upstream_versions=(("anatomy_canal", 1),),
    )
    with pytest.raises(OptionsError, match="diameter_mm"):
        export_approved_options_for_cost(empty_plan_bundle, g)

    # P2-1(b): Duplicate objective metrics in DecisionResult MUST fail closed.
    cand_a = _cand("A", 10, 1, 5, clr=3.0)
    dup_obj_res = DecisionResult(
        engine_version="de-0.1",
        config_version=cfg.version,
        rejected={},
        fronts=[["A"]],
        dominated_by={"A": []},
        presented=["A"],
        objectives=[
            {"metric": "cost_mvnd", "sense": "min"},
            {"metric": "cost_mvnd", "sense": "max"},
        ],
    )
    for mode in ("clinician", "patient"):
        with pytest.raises(OptionsError, match="trùng lặp"):
            build_option_presentation(dup_obj_res, [cand_a], g, mode=mode)

    # P2-2: options=[] with selected_option_id / cost.option_id, and decision=None with approved option MUST fail.
    d_sel_empty = make_valid_approved_case()
    d_sel_empty["review_status"] = "draft_ai"
    d_sel_empty["clinician_approval"] = {"status": "draft_ai", "approved_by": None, "approved_at": None}
    d_sel_empty["options"] = []
    d_sel_empty["cost"]["option_id"] = None
    with pytest.raises(SchemaValidationError, match="selected_option_id"):
        validate_case(d_sel_empty)

    d_cost_empty = make_valid_approved_case()
    d_cost_empty["review_status"] = "draft_ai"
    d_cost_empty["clinician_approval"] = {"status": "draft_ai", "approved_by": None, "approved_at": None}
    d_cost_empty["options"] = []
    d_cost_empty["decision"] = None
    with pytest.raises(SchemaValidationError, match="cost.option_id"):
        validate_case(d_cost_empty)

    d_dec_none = make_valid_approved_case()
    d_dec_none["decision"] = None
    with pytest.raises(SchemaValidationError):
        validate_case(d_dec_none)

    # P2-3: Non-latest log entry tampering (g.log[0]["by"] = "TAMPERED") MUST fail closed against _events.
    res_a = decide([cand_a], cfg)
    b_ok = build_option_presentation(res_a, [cand_a], g, mode="patient")
    g.log[0]["by"] = "TAMPERED"
    assert g.has_valid_human_approval("anatomy_canal") is False
    assert g.has_valid_human_approval("approved_plan") is False
    assert g.can_render("approved_plan") is False
    with pytest.raises(OptionsError):
        build_option_presentation(res_a, [cand_a], g, mode="patient")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_ok, g)


# ---------------------------------------------------------------------------
# R4 Regression Tests closing ALL 8 AUDIT_V2138R2.md findings (3 P0, 3 P1, 2 P2)
# ---------------------------------------------------------------------------
def test_r4_p0_1_deleted_primary_clearance_from_all_candidates_fails_closed_both_routes() -> None:
    cfg = _cfg()
    g = _chain()
    _approve(g, *g.a)

    # Single candidate: delete clearance_ian_mm leaving only min_bone_wall_mm=2.0 (config omitted).
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r = decide([a], cfg)
    del a.metrics["clearance_ian_mm"]
    assert decide([a], cfg).no_feasible is True
    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g, mode="patient")
    b_clin = build_option_presentation(r, [a], g, mode="clinician")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_clin, g)

    # Multi-candidate joint decision: delete clearance_ian_mm from EVERY candidate (A and B).
    a2 = _cand("A", 10, 1, 5, clr=3.0, extra={"min_bone_wall_mm": 2.0})
    b2 = _cand("B", 12, 2, 6, clr=3.5, extra={"min_bone_wall_mm": 2.0})
    r_ab = decide([a2, b2], cfg)
    del a2.metrics["clearance_ian_mm"]
    del b2.metrics["clearance_ian_mm"]
    with pytest.raises(OptionsError):
        build_option_presentation(r_ab, [a2, b2], g, mode="patient")
    b_clin_ab = build_option_presentation(r_ab, [a2, b2], g, mode="clinician")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_clin_ab, g)


def test_r4_p0_2_caller_selected_artifact_and_implant_catalog_substring_bypasses_closed() -> None:
    cfg = _cfg()
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r = decide([a], cfg)

    # 1) Approve only anatomy_canal -> patient build on anatomy_canal MUST fail closed; clinician mode must not mark approved.
    g1 = _chain()
    _approve(g1, "anatomy_canal")
    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g1, artifact_id="anatomy_canal", mode="patient")
    b_clin_anat = build_option_presentation(r, [a], g1, artifact_id="anatomy_canal", mode="clinician")
    assert all(opt.review_status != "approved" for opt in b_clin_anat.pareto_options)

    # 2) Approve implant_candidates while approved_plan is still draft_ai -> export(..., artifact_id="implant_candidates") MUST fail closed.
    _approve(g1, "implant_candidates")
    assert g1.a["approved_plan"].state == "draft_ai"
    b_pat = build_option_presentation(r, [a], g1, artifact_id="implant_candidates", mode="patient")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_pat, g1)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_pat, g1, artifact_id="implant_candidates")

    # 3) implant_catalog (kind='catalog', contains substring 'plan') MUST NEVER be accepted for patient presentation or export.
    g_cat = ReviewGraph()
    g_cat.add(Artifact("implant_catalog", "catalog"))
    g_cat.add(Artifact("implant_candidates", "decision_proposal", depends_on=["implant_catalog"]))
    g_cat.add(Artifact("approved_plan", "decision_approved", depends_on=["implant_catalog", "implant_candidates"]))
    _approve(g_cat, *g_cat.a)

    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g_cat, artifact_id="implant_catalog", mode="patient")
    b_cat_clin = build_option_presentation(r, [a], g_cat, artifact_id="implant_catalog", mode="clinician")
    assert all(opt.review_status != "approved" for opt in b_cat_clin.pareto_options)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_cat_clin, g_cat)

    g_cat.new_version("implant_candidates", by=REVIEWER)
    g_cat.new_version("approved_plan", by=REVIEWER)
    _approve(g_cat, "implant_candidates", "approved_plan")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_cat_clin, g_cat)


def test_r4_p0_3_relabelled_bundle_versions_and_weakened_config_bypasses_closed() -> None:
    cfg = _cfg()
    g = _chain()
    _approve(g, *g.a)
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r = decide([a], cfg)

    # 1) Save v1 bundle on approved_plan, bump all artifacts to v2 and re-approve; relabelling versions via replace() MUST fail closed.
    b_v1 = build_option_presentation(r, [a], g, mode="patient", artifact_id="approved_plan", config=cfg)
    assert export_approved_options_for_cost(b_v1, g, config=cfg)[0]["approved"] is True

    for aid in list(g.a):
        g.new_version(aid, by=REVIEWER)
    _approve(g, *g.a)

    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_v1, g, config=cfg)

    relabelled = replace(
        b_v1,
        source_artifact_version=2,
        upstream_versions=(("anatomy_canal", 2), ("implant_candidates", 2)),
    )
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(relabelled, g, config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(relabelled, g)

    # Also test single-artifact bump on approved_plan after building on implant_candidates v1.
    g_single_bump = _chain()
    _approve(g_single_bump, *g_single_bump.a)
    b_cand_v1 = build_option_presentation(r, [a], g_single_bump, artifact_id="implant_candidates", mode="patient")
    g_single_bump.new_version("approved_plan", by=REVIEWER)
    _approve(g_single_bump, "approved_plan")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_cand_v1, g_single_bump, artifact_id="approved_plan")

    # 2) Mutate clearance_ian_mm = 1.0 after deciding and substitute weakened config dropping C-IAN or lowering C-IAN < 2.0.
    g2 = _chain()
    _approve(g2, *g2.a)
    a_weak = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r_orig = decide([a_weak], cfg)
    a_weak.metrics["clearance_ian_mm"] = 1.0

    dropped_ian_cfg = replace(cfg, constraints=(cfg.constraints[1],))
    lowered_ian_cfg = replace(
        cfg,
        constraints=(replace(cfg.constraints[0], value=0.5), cfg.constraints[1]),
    )
    for bad_cfg in (dropped_ian_cfg, lowered_ian_cfg):
        with pytest.raises(OptionsError):
            build_option_presentation(r_orig, [a_weak], g2, mode="patient", config=bad_cfg)
        with pytest.raises(OptionsError):
            build_option_presentation(r_orig, [a_weak], g2, mode="clinician", config=bad_cfg)
        b_unverified_clin = build_option_presentation(r_orig, [a_weak], g2, mode="clinician")
        with pytest.raises(OptionsError):
            export_approved_options_for_cost(b_unverified_clin, g2, config=bad_cfg)


def test_r4_p1_1_f06_metric_keys_and_alternate_text_forms_blocked_across_all_paths() -> None:
    forbidden_metric_entries = {
        "D5": True,
        "Q&B": 2,
        "GV": 850,
        "gray_value": 850,
        "Độ xám": 850,
        "bone class": 2,
    }
    for bad_key, bad_val in forbidden_metric_entries.items():
        d = make_valid_approved_case()
        d["options"][0]["metrics"][bad_key] = bad_val
        with pytest.raises(SchemaValidationError):
            validate_case(d)

    alternate_f06_texts = (
        "grayValue: 850",
        "meanhu=850",
        "bone class is 2",
        "D(5)",
    )
    for bad_text in alternate_f06_texts:
        for mut in (
            lambda c, v=bad_text: c["options"][0].__setitem__("note", v),
            lambda c, v=bad_text: c["bone_quality"].__setitem__("note", v),
            lambda c, v=bad_text: c["volume"].__setitem__("gray_values", v),
            lambda c, v=bad_text: c["decision"].__setitem__("rejected", {"opt-99": [v]}),
        ):
            d = make_valid_approved_case()
            mut(d)
            with pytest.raises(SchemaValidationError):
                validate_case(d)


def test_r4_p1_2_phi_value_keys_slash_colon_markers_strict_oid_and_compact_dicom_hex_zero_echo() -> None:
    # 1) Email and E.164 phone keys in metrics AND top-level, with ZERO raw key/value echo.
    for phi_key in ("verify@example.invalid", "+65123456"):
        d_m = make_valid_approved_case()
        d_m["options"][0]["metrics"][phi_key] = "SYNTH"
        with pytest.raises(SchemaValidationError) as exc_m:
            validate_case(d_m)
        assert phi_key not in str(exc_m.value)
        assert "<redacted_key>" in str(exc_m.value)

        d_top = make_valid_approved_case()
        d_top[phi_key] = "SYNTH"
        with pytest.raises(SchemaValidationError) as exc_top:
            validate_case(d_top)
        assert phi_key not in str(exc_top.value)

        d_both = make_valid_approved_case()
        d_both["options"][0]["metrics"][phi_key] = "PatientName: SYNTH_SECRET"
        with pytest.raises(SchemaValidationError) as exc_both:
            validate_case(d_both)
        assert phi_key not in str(exc_both.value)
        assert "SYNTH_SECRET" not in str(exc_both.value)

    # 2) Slash/colon/dot PHI markers in source.cbct, volume.sorted_by, options[0].note, and case_id (zero echo).
    phi_markers = (
        "patient/name: SYNTH_MARKER",
        "patient:id=SYNTH_MARKER",
        "dob.str=SYNTH_MARKER",
        "mrn.code: SYNTH_MARKER",
    )
    for marker in phi_markers:
        for mut in (
            lambda c, v=marker: c["source"].__setitem__("cbct", v),
            lambda c, v=marker: c["volume"].__setitem__("sorted_by", v),
            lambda c, v=marker: c["options"][0].__setitem__("note", v),
            lambda c, v=marker: c.__setitem__("case_id", v),
        ):
            d = make_valid_approved_case()
            mut(d)
            with pytest.raises(SchemaValidationError) as exc_mk:
                validate_case(d)
            assert marker not in str(exc_mk.value)
            assert "SYNTH_MARKER" not in str(exc_mk.value)

    # Phone-like dotted digits in source.cbct MUST be blocked, while genuine DICOM OID prefixes pass.
    for fake_uid in ("012.345.6789", "091.234.5678", "1.2.826.01.5"):
        d_uid = make_valid_approved_case()
        d_uid["source"]["cbct"] = fake_uid
        with pytest.raises(SchemaValidationError) as exc_uid:
            validate_case(d_uid)
        assert fake_uid not in str(exc_uid.value)

    for valid_oid in (
        "1.2.826.0.1.3680043.8.498.10001",
        "1.3.6.1.4.1.9590.100.1.2.10001",
        "2.16.840.1.113883.3.100.1",
        "2.25.329800735698586629295641978511506172918",
    ):
        d_ok_uid = make_valid_approved_case()
        d_ok_uid["source"]["cbct"] = valid_oid
        validate_case(d_ok_uid)

    # 3) Compact 8-hex DICOM tags blocked as BOTH metric keys and note prefixes (zero echo).
    for hex_tag in ("00080020", "00181000", "00200010"):
        d_hk = make_valid_approved_case()
        d_hk["options"][0]["metrics"][hex_tag] = "SYNTH"
        with pytest.raises(SchemaValidationError) as exc_hk:
            validate_case(d_hk)
        assert hex_tag not in str(exc_hk.value)

        d_hv = make_valid_approved_case()
        d_hv["options"][0]["note"] = f"{hex_tag} SYNTH_TAG_VAL"
        with pytest.raises(SchemaValidationError) as exc_hv:
            validate_case(d_hv)
        assert hex_tag not in str(exc_hv.value)
        assert "SYNTH_TAG_VAL" not in str(exc_hv.value)


def test_r4_p1_3_clearance_median_mm_does_not_false_match_ian_token() -> None:
    cfg = _cfg()
    wall_cfg = replace(
        cfg,
        constraints=(
            replace(cfg.constraints[0], id="C-WALL", metric="min_bone_wall_mm"),
            cfg.constraints[1],
        ),
    )
    g = _chain()
    _approve(g, *g.a)

    a = _cand(
        "A",
        10,
        1,
        5,
        extra={
            "min_bone_wall_mm": 2.0,
            "clearance_root_mm": None,
            "clearance_root_effective_mm": None,
            "collision_root": None,
            "clearance_median_mm": 3.0,
        },
    )
    del a.metrics["clearance_ian_mm"]
    r = decide([a], wall_cfg)
    assert r.no_feasible is False

    for cfg_arg in (None, wall_cfg):
        with pytest.raises(OptionsError):
            build_option_presentation(r, [a], g, mode="patient", config=cfg_arg)
        if cfg_arg is not None:
            with pytest.raises(OptionsError):
                build_option_presentation(r, [a], g, mode="clinician", config=cfg_arg)
    b_clin = build_option_presentation(r, [a], g, mode="clinician")
    for cfg_arg in (None, wall_cfg):
        with pytest.raises(OptionsError):
            export_approved_options_for_cost(b_clin, g, config=cfg_arg)


def test_r4_p2_1_nested_cost_options_membership_rejected_and_draft_consistency_enforced() -> None:
    # 1) Nested approved price for a rejected / unlisted option ID MUST fail closed.
    d1 = make_valid_approved_case()
    p = {
        k: deepcopy(d1["cost"][k])
        for k in ("approved", "catalog_version", "currency", "components", "total_vnd", "has_uncertain_components")
    }
    p["id"] = "opt-99"
    d1["cost"]["options"] = [p]
    d1["decision"]["rejected"] = {"opt-99": ["failed"]}
    with pytest.raises(SchemaValidationError):
        validate_case(d1)

    # 2) Retaining approved nested price under draft_ai with options=[], decision=None, cost.option_id=None MUST fail closed.
    d2 = deepcopy(d1)
    d2["review_status"] = "draft_ai"
    d2["clinician_approval"] = {"status": "draft_ai", "approved_by": None, "approved_at": None}
    d2["options"] = []
    d2["decision"] = None
    d2["cost"]["review_status"] = "draft_ai"
    d2["cost"]["approved"] = False
    d2["cost"]["option_id"] = None
    with pytest.raises(SchemaValidationError):
        validate_case(d2)

    # Positive control: valid nested cost.options matching approved opt-1 passes.
    d_ok = make_valid_approved_case()
    p_ok = deepcopy(p)
    p_ok["id"] = "opt-1"
    d_ok["cost"]["options"] = [p_ok]
    validate_case(d_ok)


def test_r4_p2_2_non_latest_log_timestamp_and_deleted_key_tamper_invalidate_approval() -> None:
    cfg = _cfg()
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r = decide([a], cfg)

    for tamper_fn in (
        lambda g_inst: g_inst.log[0].__setitem__("t", "TAMPERED"),
        lambda g_inst: g_inst.log[0].__setitem__("t", "2099-01-01T00:00:00+00:00"),
        lambda g_inst: g_inst.log[0].__delitem__("from"),
        lambda g_inst: g_inst.log[0].__setitem__("extra", "1"),
    ):
        g = _chain()
        _approve(g, *g.a)
        b_ok = build_option_presentation(r, [a], g, mode="patient")
        tamper_fn(g)
        assert g._logs_match_events() is False
        assert g.can_render("approved_plan") is False
        assert g.has_valid_human_approval("anatomy_canal") is False
        assert g.has_valid_human_approval("approved_plan") is False
        with pytest.raises(OptionsError):
            build_option_presentation(r, [a], g, mode="patient")
        with pytest.raises(OptionsError):
            export_approved_options_for_cost(b_ok, g)


# ---------------------------------------------------------------------------
# R5 Regression Tests closing ALL 12 AUDIT_V2138R3.md findings (4 P0, 3 P1, 5 P2)
# ---------------------------------------------------------------------------
def test_r5_p0_1_threshold_and_pixel_count_keys_do_not_satisfy_primary_clearance() -> None:
    for fake_key in ("clearance_ian_threshold_mm", "clearance_sinus_px", "clearance_ian_px", "clearance_sinus_limit_mm"):
        for with_wall in (True, False):
            g = _chain()
            cfg = _cfg()
            _approve(g, *g.a)
            extra = {"min_bone_wall_mm": 2.0} if with_wall else None
            a = _cand("A", 10, 1, 5, extra=extra)
            r = decide([a], cfg)
            del a.metrics["clearance_ian_mm"]
            a.metrics[fake_key] = 3.0
            assert decide([a], cfg).no_feasible is True
            with pytest.raises(OptionsError):
                build_option_presentation(r, [a], g, mode="patient")
            b_clin = build_option_presentation(r, [a], g, mode="clinician")
            with pytest.raises(OptionsError):
                export_approved_options_for_cost(b_clin, g)

            # Even a freshly decided config targeting the fake threshold/px key MUST fail closed.
            fake_cfg = replace(
                cfg,
                constraints=(replace(cfg.constraints[0], id="C-FAKE", metric=fake_key), cfg.constraints[1]),
            )
            r_fake = decide([a], fake_cfg)
            assert r_fake.no_feasible is False
            with pytest.raises(OptionsError):
                build_option_presentation(r_fake, [a], g, mode="patient")
            with pytest.raises(OptionsError):
                build_option_presentation(r_fake, [a], g, mode="patient", config=fake_cfg)
            b_fake_clin = build_option_presentation(r_fake, [a], g, mode="clinician")
            with pytest.raises(OptionsError):
                export_approved_options_for_cost(b_fake_clin, g)
            with pytest.raises(OptionsError):
                export_approved_options_for_cost(b_fake_clin, g, config=fake_cfg)


def test_r5_p0_2_decision_time_constraints_and_measurements_bound_at_both_gates() -> None:
    cfg = _cfg()
    eff = replace(cfg.constraints[0], id="C-CANAL-CLR", metric="clearance_canal_effective_mm")
    orig = replace(cfg, constraints=(eff, cfg.constraints[1]))
    weak = replace(orig, constraints=(replace(eff, value=1.5), cfg.constraints[1]))

    # 1) Exact AUDIT_V2138R3 P0-2 repro: lower effective clearance 2.1 -> 1.9, omit config OR pass weak config.
    g = _chain()
    _approve(g, *g.a)
    x = _cand("A", 10, 1, 5, extra={"clearance_canal_mm": 2.3, "clearance_canal_effective_mm": 2.1})
    del x.metrics["clearance_ian_mm"]
    rr = decide([x], orig)
    x.metrics.update(clearance_canal_mm=2.1, clearance_canal_effective_mm=1.9)
    assert decide([x], orig).no_feasible is True
    for cfg_arg in (None, weak, orig):
        with pytest.raises(OptionsError):
            build_option_presentation(rr, [x], g, mode="patient", config=cfg_arg)
        if cfg_arg is not None:
            with pytest.raises(OptionsError):
                build_option_presentation(rr, [x], g, mode="clinician", config=cfg_arg)
    b_clin = build_option_presentation(rr, [x], g, mode="clinician")
    for cfg_arg in (None, weak, orig):
        with pytest.raises(OptionsError):
            export_approved_options_for_cost(b_clin, g, config=cfg_arg)

    # 2) Deleting clearance_canal_effective_mm or in_catalog after deciding MUST fail even with config omitted.
    g2 = _chain()
    _approve(g2, *g2.a)
    x2 = _cand("A", 10, 1, 5, extra={"clearance_canal_mm": 2.3, "clearance_canal_effective_mm": 2.1})
    del x2.metrics["clearance_ian_mm"]
    rr2 = decide([x2], orig)
    del x2.metrics["clearance_canal_effective_mm"]
    with pytest.raises(OptionsError):
        build_option_presentation(rr2, [x2], g2, mode="patient")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(build_option_presentation(rr2, [x2], g2, mode="clinician"), g2)

    g3 = _chain()
    _approve(g3, *g3.a)
    a3 = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r3 = decide([a3], cfg)
    del a3.metrics["in_catalog"]
    with pytest.raises(OptionsError):
        build_option_presentation(r3, [a3], g3, mode="patient")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(build_option_presentation(r3, [a3], g3, mode="clinician"), g3)

    # 3) Generalized stricter threshold (>= 3.0 weakened to >= 2.0) MUST ALSO fail at both gates.
    strict_cfg = replace(cfg, constraints=(replace(cfg.constraints[0], value=3.0), cfg.constraints[1]))
    g4 = _chain()
    _approve(g4, *g4.a)
    a4 = _cand("A", 10, 1, 5, clr=3.2)
    r4 = decide([a4], strict_cfg)
    a4.metrics["clearance_ian_mm"] = 2.5
    with pytest.raises(OptionsError):
        build_option_presentation(r4, [a4], g4, mode="patient")
    with pytest.raises(OptionsError):
        build_option_presentation(r4, [a4], g4, mode="patient", config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(build_option_presentation(r4, [a4], g4, mode="clinician"), g4, config=cfg)


def test_r5_p0_3_plan_swap_v2_old_input_preedit_bundle_and_deepcopy_replay_all_blocked() -> None:
    cfg = _cfg()

    # 1) Plan swap (platform_lps changed) on same result/graph AND rebuilding old inputs after v2 bump.
    g = _chain()
    _approve(g, *g.a)
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r = decide([a], cfg)
    b_v1 = build_option_presentation(r, [a], g, mode="patient", config=cfg)
    assert export_approved_options_for_cost(b_v1, g, config=cfg)[0]["approved"] is True

    x = replace(a, plan=replace(a.plan, platform_lps=(12.0, 0.0, 0.0)))
    with pytest.raises(OptionsError):
        build_option_presentation(r, [x], g, mode="patient", config=cfg)
    with pytest.raises(OptionsError):
        build_option_presentation(r, [x], g, mode="clinician", config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(build_option_presentation(r, [x], g, mode="clinician"), g)

    # Even freshly decided r_x on the SAME approved v1 graph MUST fail (v1 already bound to `a`).
    r_x = decide([x], cfg)
    with pytest.raises(OptionsError):
        build_option_presentation(r_x, [x], g, mode="patient", config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(build_option_presentation(r_x, [x], g, mode="clinician", config=cfg), g, config=cfg)

    # Bump every artifact to v2 and re-approve -> rebuilding the OLD inputs (r, [a]) MUST fail.
    for aid in list(g.a):
        g.new_version(aid, by=REVIEWER)
    _approve(g, *g.a)
    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g, mode="patient", config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(build_option_presentation(r, [a], g, mode="clinician", config=cfg), g, config=cfg)

    # 2) Pre-edit clinician bundle MUST fail export after edited_by_clinician transition.
    g_edit = _chain()
    r_edit = decide([a], cfg)
    b_pre_edit = build_option_presentation(r_edit, [a], g_edit, config=cfg)
    g_edit.transition("implant_candidates", "edited_by_clinician", by=REVIEWER)
    _approve(g_edit, *g_edit.a)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_pre_edit, g_edit, config=cfg)

    # 3) Deepcopy graph replay sharing creation timestamps MUST fail export.
    g_orig = _chain()
    h_clone = deepcopy(g_orig)
    _approve(g_orig, *g_orig.a)
    h_clone.transition("implant_candidates", "edited_by_clinician", by=REVIEWER)
    _approve(h_clone, *h_clone.a, by="SYNTH-REVIEWER-2")
    b_from_g = build_option_presentation(r_edit, [a], g_orig, mode="patient", config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_from_g, h_clone, config=cfg)


def test_r5_p0_4_live_dependency_removal_and_kind_mutation_blocked() -> None:
    cfg = _cfg()
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r = decide([a], cfg)

    # 1) Clearing depends_on before review MUST fail transition, log parity, can_render, patient build & export.
    g1 = _chain()
    g1.a["implant_candidates"].depends_on.clear()
    assert g1._logs_match_events() is False
    assert g1.can_render("approved_plan") is False
    with pytest.raises(ReviewError):
        _approve(g1, "implant_candidates", "approved_plan")
    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g1, mode="patient", config=cfg)

    # 2) Clearing depends_on after full approval MUST fail new_version and invalidate rendering/rebuilding.
    g2 = _chain()
    _approve(g2, *g2.a)
    b_ok = build_option_presentation(r, [a], g2, mode="patient", config=cfg)
    g2.a["implant_candidates"].depends_on.clear()
    assert g2._logs_match_events() is False
    assert g2.can_render("approved_plan") is False
    with pytest.raises(ReviewError):
        g2.new_version("anatomy_canal", by=REVIEWER)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_ok, g2, config=cfg)
    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g2, mode="patient", config=cfg)

    # 3) Mutating implant_catalog.kind = "plan" after approving only catalog MUST fail closed.
    g3 = _chain()
    g3.add(Artifact("implant_catalog", "catalog"))
    _approve(g3, "implant_catalog")
    g3.a["implant_catalog"].kind = "plan"
    assert g3.can_render("implant_catalog") is False
    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g3, mode="patient", artifact_id="implant_catalog")


def test_r5_p1_1_equivalent_f06_claims_keys_and_zero_echo_error_paths() -> None:
    bad_texts = (
        "boneClass: 2",
        "boneDensity=850",
        "Giá trị xám: 850",
        "D(05)",
        "850 H+U",
    )
    for text in bad_texts:
        for mut in (
            lambda c, v=text: c["options"][0]["metrics"].__setitem__("label", v),
            lambda c, v=text: c["options"][0].__setitem__("note", v),
            lambda c, v=text: c["bone_quality"].__setitem__("note", v),
            lambda c, v=text: c["volume"].__setitem__("gray_values", v),
            lambda c, v=text: c["decision"].__setitem__("rejected", {"opt-99": [v]}),
        ):
            d = make_valid_approved_case()
            mut(d)
            with pytest.raises(SchemaValidationError):
                validate_case(d)

    for bad_key in ("D05", "boneclass_score", "G.V._mean", "D5", "Q&B", "GV", "gray_value", "Độ xám", "bone class"):
        d = make_valid_approved_case()
        d["options"][0]["metrics"][bad_key] = 850
        with pytest.raises(SchemaValidationError) as exc_info:
            validate_case(d)
        assert bad_key not in str(exc_info.value)
        assert "<redacted_key>" in str(exc_info.value)


def test_r5_p1_2_punctuated_phi_detection_and_universal_zero_echo() -> None:
    punct_keys = (
        "verify@example.invalid.",
        "+65.123.456",
        "DICOM.00080020",
        "DICOM.00181000",
        "DICOM.00200010",
    )
    for k in punct_keys:
        d_m = make_valid_approved_case()
        d_m["options"][0]["metrics"][k] = "SYNTH"
        with pytest.raises(SchemaValidationError) as exc_m:
            validate_case(d_m)
        assert k not in str(exc_m.value)

        d_top = make_valid_approved_case()
        d_top[k] = "SYNTH"
        with pytest.raises(SchemaValidationError) as exc_top:
            validate_case(d_top)
        assert k not in str(exc_top.value)

        d_val = make_valid_approved_case()
        d_val["options"][0]["metrics"][k] = "PatientName: SYNTH_SECRET"
        with pytest.raises(SchemaValidationError) as exc_val:
            validate_case(d_val)
        assert k not in str(exc_val.value)
        assert "SYNTH_SECRET" not in str(exc_val.value)

        raw_dup = f'{{"{k}": "1", "{k}": "2"}}'
        with pytest.raises(SchemaValidationError) as exc_dup:
            loads_case(raw_dup)
        assert k not in str(exc_dup.value)

    phi_values = punct_keys + ("patient[id]=SYNTH", "MRN#SYNTH", "InsuranceID=SYNTH")
    for val in phi_values:
        for mut in (
            lambda c, v=val: c["source"].__setitem__("cbct", v),
            lambda c, v=val: c["volume"].__setitem__("sorted_by", v),
            lambda c, v=val: c["options"][0].__setitem__("note", v),
            lambda c, v=val: c["decision"].__setitem__("rejected", {"opt-99": [v]}),
            lambda c, v=val: c.__setitem__("case_id", v),
        ):
            d = make_valid_approved_case()
            mut(d)
            with pytest.raises(SchemaValidationError) as exc_v:
                validate_case(d)
            assert val not in str(exc_v.value)

    # Even an unrecognized arbitrary unexpected top-level key / invalid case_id MUST NEVER echo raw untrusted text.
    d_unrec = make_valid_approved_case()
    d_unrec["UNTRUSTED_CUSTOM_KEY_XYZ"] = "SYNTH"
    with pytest.raises(SchemaValidationError) as exc_u:
        validate_case(d_unrec)
    assert "UNTRUSTED_CUSTOM_KEY_XYZ" not in str(exc_u.value)

    d_cid = make_valid_approved_case()
    d_cid["case_id"] = "UNTRUSTED_SECRET_CASE_TOKEN"
    with pytest.raises(SchemaValidationError) as exc_c:
        validate_case(d_cid)
    assert "UNTRUSTED_SECRET_CASE_TOKEN" not in str(exc_c.value)


def test_r5_p1_3_dotted_machine_labels_blocked_and_vietnamese_clinician_preserved() -> None:
    cfg = _cfg()
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r = decide([a], cfg)

    for bad_actor in ("A.I.", "C.O.D.E.X.", "G.P.T.", "G.P.T.4o", "C-O-D-E-X", "Co.De.X", "12345", "X"):
        assert is_ai_actor(bad_actor) is True
        g = _chain()
        with pytest.raises(ReviewError):
            _approve(g, *g.a, by=bad_actor)
        assert g.can_render("approved_plan") is False

        d = make_valid_approved_case()
        d["clinician_approval"]["approved_by"] = bad_actor
        with pytest.raises(SchemaValidationError):
            validate_case(d)

    # Positive controls: legitimate Vietnamese clinician name and ordinary doctor ID pass everywhere.
    for good_actor in ("BS. Ái", "BS. Nguyễn Thị Ái", "dr.claudette", REVIEWER):
        assert is_ai_actor(good_actor) is False
        g_ok = _chain()
        _approve(g_ok, *g_ok.a, by=good_actor)
        assert g_ok.can_render("approved_plan") is True
        b_ok = build_option_presentation(r, [a], g_ok, mode="patient", config=cfg)
        assert export_approved_options_for_cost(b_ok, g_ok, config=cfg)[0]["approved"] is True
        d_ok = make_valid_approved_case()
        d_ok["clinician_approval"]["approved_by"] = good_actor
        validate_case(d_ok)


def test_r5_p2_1_nested_price_approval_and_canonical_total_parity() -> None:
    fields = ("approved", "catalog_version", "currency", "components", "total_vnd", "has_uncertain_components")

    def _with_nested(base: dict[str, Any]) -> dict[str, Any]:
        d = deepcopy(base)
        p = {k: deepcopy(d["cost"][k]) for k in fields}
        p["id"] = "opt-1"
        d["cost"]["options"] = [deepcopy(p)]
        d["options"][0]["cost_summary"] = deepcopy(p)
        return d

    # Positive control: coherent approved totals pass.
    validate_case(_with_nested(make_valid_approved_case()))

    # 1a) Draft case/decision/cost with cost.approved=False while nested prices claim approved=True MUST fail (both together and individually).
    for mode in ("both", "options_only", "summary_only"):
        d_draft = _with_nested(make_valid_approved_case())
        d_draft["review_status"] = "draft_ai"
        d_draft["decision"]["review_status"] = "draft_ai"
        d_draft["clinician_approval"] = {"status": "draft_ai", "approved_by": None, "approved_at": None}
        d_draft["cost"].update(review_status="draft_ai", approved=False)
        if mode == "options_only":
            d_draft["options"][0]["cost_summary"] = None
        elif mode == "summary_only":
            d_draft["cost"]["options"] = []
        with pytest.raises(SchemaValidationError):
            validate_case(d_draft)

    # 1b) Rejected decision & cost with approved cost_summary MUST fail.
    d_rej = _with_nested(make_valid_approved_case())
    d_rej["review_status"] = "draft_ai"
    d_rej["clinician_approval"] = {"status": "draft_ai", "approved_by": None, "approved_at": None}
    d_rej["decision"]["review_status"] = "rejected"
    d_rej["cost"].update(review_status="rejected", approved=False, options=[])
    with pytest.raises(SchemaValidationError):
        validate_case(d_rej)

    # 2) Divergent totals (25M vs 26M vs 27M) for same option ID MUST fail.
    d_div = _with_nested(make_valid_approved_case())
    d_div["cost"]["options"][0]["components"][0]["unit_price_vnd"] += 1_000_000
    d_div["cost"]["options"][0]["components"][0]["subtotal_vnd"] += 1_000_000
    d_div["cost"]["options"][0]["total_vnd"] += 1_000_000
    d_div["options"][0]["cost_summary"]["components"][0]["unit_price_vnd"] += 2_000_000
    d_div["options"][0]["cost_summary"]["components"][0]["subtotal_vnd"] += 2_000_000
    d_div["options"][0]["cost_summary"]["total_vnd"] += 2_000_000
    with pytest.raises(SchemaValidationError):
        validate_case(d_div)


def test_r5_p2_2_decode_gate_rejects_non_monotonic_timestamp_replay() -> None:
    if str(SLICER_PKG) not in sys.path:
        sys.path.insert(0, str(SLICER_PKG))
    from ImplantVNLib.logic import session_state as ss

    gate = ss.WorkflowGate()
    _approve(gate.graph, "case_intake")
    doc = ss._encode_gate(gate)
    # Positive control: intact encoded gate decodes cleanly and preserves approval.
    h_ok = ss._decode_gate(deepcopy(doc)).graph
    assert h_ok._logs_match_events() is True
    assert h_ok.can_render("case_intake") is True

    # Tamper creation timestamp later than approval -> chronology violation MUST invalidate parity & rendering.
    doc_bad = deepcopy(doc)
    doc_bad["log"][0]["t"] = "2099-01-01T00:00:00+00:00"
    h_bad = ss._decode_gate(doc_bad).graph
    assert h_bad._logs_match_events() is False
    assert h_bad.can_render("case_intake") is False


def test_r5_p2_3_malformed_provenance_raises_options_error() -> None:
    cfg = _cfg()
    g = _chain()
    _approve(g, *g.a)
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r = decide([a], cfg)
    b = build_option_presentation(r, [a], g, mode="patient")

    with pytest.raises(OptionsError):
        export_approved_options_for_cost(replace(b, _provenance_seal="é" * 64), g)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(replace(b, _downstream_decision_versions=(("approved_plan",),)), g)  # type: ignore[arg-type]

    # Even if mutated past __post_init__ via object.__setattr__, export MUST still raise OptionsError (never TypeError/ValueError).
    b_bad_seal = replace(b)
    object.__setattr__(b_bad_seal, "_provenance_seal", "é" * 64)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_bad_seal, g)
    b_bad_ds = replace(b)
    object.__setattr__(b_bad_ds, "_downstream_decision_versions", (("approved_plan",),))
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_bad_ds, g)


def test_r5_p2_4_valid_d1_to_d4_candidate_ids_pass_while_narrative_f06_stays_blocked() -> None:
    for cid in ("d1", "d2", "d3", "d4"):
        d = make_valid_approved_case()
        d["options"][0]["id"] = cid
        d["cost"]["option_id"] = cid
        d["decision"].update(
            selected_option_id=cid,
            presented=[cid],
            fronts=[[cid]],
            dominated_by={cid: []},
        )
        validate_case(d)

        # Narrative/note/rejected positions MUST still block d1..d4 as F06 bone-density claims.
        for bad_mut in (
            lambda c, v=cid: c["options"][0].__setitem__("note", v),
            lambda c, v=cid: c["bone_quality"].__setitem__("note", v),
            lambda c, v=cid: c["decision"].__setitem__("rejected", {"opt-99": [v]}),
        ):
            d_bad = make_valid_approved_case()
            bad_mut(d_bad)
            with pytest.raises(SchemaValidationError):
                validate_case(d_bad)


def test_r5_p2_5_unknown_ordering_rule_rejected_and_tie_check_unconditional() -> None:
    cfg = _cfg()
    g = _chain()
    _approve(g, *g.a)
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    xs = [a, replace(a, id="B")]
    rr = decide(xs, cfg)
    rr.fronts[0].reverse()
    rr.presented = rr.fronts[0][:]

    with pytest.raises(OptionsError):
        build_option_presentation(rr, xs, g, mode="patient")
    with pytest.raises(OptionsError):
        build_option_presentation(rr, xs, g, mode="clinician")

    rr.ordering_rule = "arbitrary"  # type: ignore[attr-defined]
    for mode in ("patient", "clinician"):
        with pytest.raises(OptionsError):
            build_option_presentation(rr, xs, g, mode=mode)
        with pytest.raises(OptionsError):
            build_option_presentation(rr, xs, g, mode=mode, config=cfg)


# ---------------------------------------------------------------------------
# R6 Regression Tests closing ALL 8 AUDIT_V2138R4.md findings (3 P0, 2 P1, 3 P2)
# ---------------------------------------------------------------------------
def test_r6_p0_1_unified_chain_binding_blocks_cross_gate_post_approval_and_scope_swaps() -> None:
    cfg = _cfg()
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    b = _cand("B", 12, 2, 6, extra={"min_bone_wall_mm": 2.0})
    x = replace(a, plan=replace(a.plan, platform_lps=(12.0, 0.0, 0.0)))

    # 1a) Cross-gate & cross-artifact plan swap on an already-bound approved graph (patient -> export / approved_plan).
    g1 = _chain()
    _approve(g1, *g1.a)
    r = decide([a], cfg)
    b_pat = build_option_presentation(r, [a], g1, mode="patient", config=cfg)
    assert b_pat.pareto_options[0].review_status == "approved"
    rx = decide([x], cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(
            build_option_presentation(rx, [x], g1, mode="clinician", config=cfg),
            g1,
            config=cfg,
        )
    with pytest.raises(OptionsError):
        build_option_presentation(rx, [x], g1, mode="patient", artifact_id="approved_plan", config=cfg)
    # Same plan on export / approved_plan continues to succeed cleanly.
    assert export_approved_options_for_cost(b_pat, g1, config=cfg)[0]["approved"] is True
    assert build_option_presentation(r, [a], g1, mode="patient", artifact_id="approved_plan", config=cfg).pareto_options[0].review_status == "approved"

    # 1b) Reversed call order: export [0, 0, 0] first, then patient build for shifted [12, 0, 0] MUST fail closed.
    g1_rev = _chain()
    _approve(g1_rev, *g1_rev.a)
    r_rev = decide([a], cfg)
    row_a = export_approved_options_for_cost(
        build_option_presentation(r_rev, [a], g1_rev, mode="clinician", config=cfg),
        g1_rev,
        config=cfg,
    )[0]
    assert row_a["approved"] is True and row_a["plan"]["platform_lps"] == [0.0, 0.0, 0.0]
    with pytest.raises(OptionsError):
        build_option_presentation(rx, [x], g1_rev, mode="patient", config=cfg)

    # 2) Post-approval plan swap after pre-approval clinician inspection MUST fail both patient & export.
    g2 = _chain()
    r2 = decide([a], cfg)
    build_option_presentation(r2, [a], g2, mode="clinician", config=cfg)
    _approve(g2, *g2.a)
    rx_post = decide([x], cfg)
    with pytest.raises(OptionsError):
        build_option_presentation(rx_post, [x], g2, mode="patient", config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(
            build_option_presentation(rx_post, [x], g2, mode="clinician", config=cfg),
            g2,
            config=cfg,
        )
    # Even post-approval re-decide on same candidate [a] fails because pre-approval clinician seal was locked.
    r_post_same = decide([a], cfg)
    with pytest.raises(OptionsError):
        build_option_presentation(r_post_same, [a], g2, mode="patient", config=cfg)
    # Original pre-approval decision r2 still succeeds at both gates.
    pat_ok = build_option_presentation(r2, [a], g2, mode="patient", config=cfg)
    assert export_approved_options_for_cost(pat_ok, g2, config=cfg)[0]["approved"] is True

    # 3) Conflicting approved_option_ids scopes ("A",) vs ("B",) vs ["A", "B"] on same v1 approval MUST fail closed.
    g3 = _chain()
    _approve(g3, *g3.a)
    rab = decide([a, b], cfg)
    pat_a = build_option_presentation(rab, [a, b], g3, mode="patient", approved_option_ids=("A",), config=cfg)
    assert pat_a.presented_order == ("A",)
    assert [row["id"] for row in export_approved_options_for_cost(pat_a, g3, config=cfg)] == ["A"]
    with pytest.raises(OptionsError):
        build_option_presentation(rab, [a, b], g3, mode="patient", approved_option_ids=("B",), config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(
            build_option_presentation(rab, [a, b], g3, mode="clinician", config=cfg),
            g3,
            config=cfg,
        )

    # 4) Single-pass generator input to decide() preserves exact candidate provenance (engine.py:191).
    g_gen = _chain()
    _approve(g_gen, *g_gen.a)
    r_gen = decide((c for c in (a, b)), cfg)
    pat_gen = build_option_presentation(r_gen, [a, b], g_gen, mode="patient", config=cfg)
    assert pat_gen.presented_order == ("A", "B")
    assert [row["id"] for row in export_approved_options_for_cost(pat_gen, g_gen, config=cfg)] == ["A", "B"]


def test_r6_p0_2_unconditional_constraint_coverage_vacuous_sinus_and_strict_rbh_unknown() -> None:
    cfg = _cfg()
    cat_only = replace(cfg, constraints=(cfg.constraints[1],))

    # 1a) Omitting config MUST still run anatomical constraint coverage on _bound_constraints.
    g1 = _chain()
    _approve(g1, *g1.a)
    x = _cand("A", 10, 1, 5, extra={"clearance_canal_mm": 2.1, "clearance_canal_effective_mm": 0.05})
    del x.metrics["clearance_ian_mm"]
    rr = decide([x], cat_only)
    with pytest.raises(OptionsError):
        build_option_presentation(rr, [x], g1, mode="patient")
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(build_option_presentation(rr, [x], g1, mode="clinician"), g1)

    # 1b) Negative or wrong-direction (<=) nerve constraints MUST fail closed even with config=None.
    neg_nerve_cfg = replace(
        cfg,
        constraints=(
            Constraint("C-CANAL-CLR", "clearance_canal_effective_mm", ">=", -1.0, source="synth"),
            cfg.constraints[1],
        ),
    )
    wrong_dir_nerve_cfg = replace(
        cfg,
        constraints=(
            Constraint("C-IAN", "clearance_ian_mm", "<=", 100.0, source="synth"),
            cfg.constraints[1],
        ),
    )
    a_std = _cand("A", 10, 1, 5, extra={"clearance_canal_mm": 2.1, "clearance_canal_effective_mm": 0.05})
    for bad_cfg, cand_obj in ((neg_nerve_cfg, x), (wrong_dir_nerve_cfg, a_std)):
        g_bad = _chain()
        _approve(g_bad, *g_bad.a)
        r_bad = decide([cand_obj], bad_cfg)
        for cfg_arg in (None, bad_cfg):
            with pytest.raises(OptionsError):
                build_option_presentation(r_bad, [cand_obj], g_bad, mode="patient", config=cfg_arg)
            with pytest.raises(OptionsError):
                export_approved_options_for_cost(
                    build_option_presentation(r_bad, [cand_obj], g_bad, mode="clinician"),
                    g_bad,
                    config=cfg_arg,
                )

    # 2) Upper-jaw candidate with dropped/vacuous sinus constraints (<= 999.0, cat_only, or fake RBH-UNKNOWN version) MUST fail closed.
    s = _cand("S", 10, 1, 5, extra={"clearance_sinus_mm": 0.01, "residual_bone_height_mm": 0.2})
    del s.metrics["clearance_ian_mm"]
    vacuous_sinus = replace(
        cfg,
        constraints=(
            replace(cfg.constraints[0], id="C-SINUS", metric="clearance_sinus_mm", op="<=", value=999.0),
            cfg.constraints[1],
        ),
    )
    neg_sinus = replace(
        cfg,
        constraints=(
            replace(cfg.constraints[0], id="C-SINUS", metric="clearance_sinus_mm", op=">=", value=-0.5),
            cfg.constraints[1],
        ),
    )
    fake_rbh_unknown = replace(cfg, version="SYNTH-RBH-UNKNOWN-1", constraints=(cfg.constraints[1],))
    for bad_sinus_cfg in (cat_only, vacuous_sinus, neg_sinus, fake_rbh_unknown):
        g_s = _chain()
        _approve(g_s, *g_s.a)
        rs = decide([s], bad_sinus_cfg)
        for cfg_arg in (None, bad_sinus_cfg):
            with pytest.raises(OptionsError):
                build_option_presentation(rs, [s], g_s, mode="patient", config=cfg_arg)
            with pytest.raises(OptionsError):
                export_approved_options_for_cost(
                    build_option_presentation(rs, [s], g_s, mode="clinician"),
                    g_s,
                    config=cfg_arg,
                )

    # Positive control: genuine RBH-UNKNOWN review config (residual_bone_height_mm=None + positive wall & containment lower bounds) passes.
    g_rbh_ok = _chain()
    _approve(g_rbh_ok, *g_rbh_ok.a)
    s_rbh_none = _cand(
        "S-OK",
        10,
        1,
        5,
        extra={
            "clearance_sinus_mm": 1.2,
            "residual_bone_height_mm": None,
            "min_bone_wall_effective_mm": 0.8,
            "bone_containment_ratio": 0.98,
        },
    )
    del s_rbh_none.metrics["clearance_ian_mm"]
    valid_rbh_cfg = DecisionConfig(
        version="SYNTH-R16-REVIEW-RBH-UNKNOWN",
        approved_by=REVIEWER,
        constraints=(
            Constraint("C-WALL", "min_bone_wall_effective_mm", ">=", 0.25, source="synth"),
            Constraint("C-CONT", "bone_containment_ratio", ">=", 0.95, source="synth"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synth"),
        ),
        objectives=cfg.objectives,
    )
    r_rbh_ok = decide([s_rbh_none], valid_rbh_cfg)
    pat_rbh = build_option_presentation(r_rbh_ok, [s_rbh_none], g_rbh_ok, mode="patient")
    assert export_approved_options_for_cost(pat_rbh, g_rbh_ok)[0]["approved"] is True


def test_r6_p0_3_disconnected_side_proposal_cannot_bypass_unapproved_decision_chain() -> None:
    cfg = _cfg()
    a = _cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    r = decide([a], cfg)

    # 1) Full chain in draft_ai + disconnected approved side_proposal MUST fail closed.
    g = _chain()
    g.add(Artifact("side_proposal", "decision_proposal"))
    _approve(g, "side_proposal")
    assert (g.a["anatomy_canal"].state, g.a["implant_candidates"].state, g.a["approved_plan"].state) == (
        "draft_ai",
        "draft_ai",
        "draft_ai",
    )
    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g, mode="patient", artifact_id="side_proposal", config=cfg)
    b_side_clin = build_option_presentation(r, [a], g, mode="clinician", artifact_id="side_proposal", config=cfg)
    assert all(opt.review_status != "approved" for opt in b_side_clin.pareto_options)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(b_side_clin, g, artifact_id="side_proposal", config=cfg)

    # 2) Graph without approved_plan: anatomy_canal -> implant_candidates stays draft_ai while side_proposal is approved.
    g_no_ap = ReviewGraph()
    g_no_ap.add(Artifact("anatomy_canal", "segmentation"))
    g_no_ap.add(Artifact("implant_candidates", "decision_proposal", depends_on=["anatomy_canal"]))
    g_no_ap.add(Artifact("side_proposal", "decision_proposal"))
    _approve(g_no_ap, "side_proposal")
    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g_no_ap, mode="patient", artifact_id="side_proposal", config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(
            build_option_presentation(r, [a], g_no_ap, mode="clinician", artifact_id="side_proposal", config=cfg),
            g_no_ap,
            artifact_id="side_proposal",
            config=cfg,
        )

    # 3) Even if side_proposal depends on approved anatomy_canal, an unapproved sibling implant_candidates MUST still block it.
    g_sib = ReviewGraph()
    g_sib.add(Artifact("anatomy_canal", "segmentation"))
    g_sib.add(Artifact("implant_candidates", "decision_proposal", depends_on=["anatomy_canal"]))
    g_sib.add(Artifact("side_proposal", "decision_proposal", depends_on=["anatomy_canal"]))
    _approve(g_sib, "anatomy_canal", "side_proposal")
    with pytest.raises(OptionsError):
        build_option_presentation(r, [a], g_sib, mode="patient", artifact_id="side_proposal", config=cfg)
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(
            build_option_presentation(r, [a], g_sib, mode="clinician", artifact_id="side_proposal", config=cfg),
            g_sib,
            artifact_id="side_proposal",
            config=cfg,
        )


def test_r6_p1_1_camel_underscored_inequality_and_parenthesized_f06_claims_blocked_across_all_paths() -> None:
    bad_texts = (
        "boneDensityClass: 2",
        "boneQualityGrade=3",
        "chatLuongXuongLoai: 2",
        "matDoXuong=850",
        "mật_độ_xương: 850",
        "mật-độ-xương: 850",
        "boneDensity >= 850",
        "Giá trị xám >= 850",
        "GV(850)",
        "boneDensity(850)",
    )
    for text in bad_texts:
        for mut in (
            lambda c, v=text: c["options"][0]["metrics"].__setitem__("label", v),
            lambda c, v=text: c["options"][0].__setitem__("note", v),
            lambda c, v=text: c["bone_quality"].__setitem__("note", v),
            lambda c, v=text: c["volume"].__setitem__("gray_values", v),
            lambda c, v=text: c["decision"].__setitem__("rejected", {"opt-99": [v]}),
        ):
            d = make_valid_approved_case()
            mut(d)
            with pytest.raises(SchemaValidationError) as exc_info:
                validate_case(d)
            assert text not in str(exc_info.value)


def test_r6_p1_2_single_dot_phone_semicolon_dicom_and_zero_echo_for_nonstr_status_and_jsonschema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ivn.schema_validate as sv

    # 1) Single-dot E.164 phones & semicolon DICOM hex tags blocked with 0 echo across keys and values.
    for tok in ("+65.123456", "0008;0020", "0018;1000", "0020;0010", "DICOM;0008;0020"):
        d_key = make_valid_approved_case()
        d_key["options"][0]["metrics"][tok] = "SYNTH"
        with pytest.raises(SchemaValidationError) as exc_k:
            validate_case(d_key)
        assert tok not in str(exc_k.value)

        for mut in (
            lambda c, v=tok: c["source"].__setitem__("cbct", v),
            lambda c, v=tok: c["volume"].__setitem__("sorted_by", v),
            lambda c, v=tok: c["options"][0].__setitem__("note", v),
            lambda c, v=tok: c["decision"].__setitem__("rejected", {"opt-99": [v]}),
        ):
            d_val = make_valid_approved_case()
            mut(d_val)
            with pytest.raises(SchemaValidationError) as exc_v:
                validate_case(d_val)
            assert tok not in str(exc_v.value)

    # 2) Zero raw echo on non-str const/enum, invalid review_status, and Draft202012Validator type/not errors.
    secret = "SYNTH_SECRET_ECHO"
    for mut in (
        lambda c: c.__setitem__("coordinate_frame", [secret]),
        lambda c: c.__setitem__("site_fdi", [secret]),
        lambda c: c.__setitem__("review_status", secret),
        lambda c: c["options"][0].__setitem__("review_status", secret),
        lambda c: c["cost"].__setitem__("review_status", secret),
        lambda c: c["artifacts"][0].__setitem__("state", secret),
    ):
        d_sec = make_valid_approved_case()
        mut(d_sec)
        with pytest.raises(SchemaValidationError) as exc_s:
            validate_case(d_sec)
        assert secret not in str(exc_s.value)

    class _TypeNotEchoValidator:
        def __init__(self, schema: Any) -> None:
            self.schema = schema

        def iter_errors(self, data: Any) -> list[Any]:
            return [
                type("E", (), {"absolute_path": ["coordinate_frame"], "validator": "type", "message": f"[{secret!r}] is not of type 'string'"})(),
                type("E", (), {"absolute_path": ["site_fdi"], "validator": "not", "message": f"[{secret!r}] should not be valid"})(),
            ]

    monkeypatch.setattr(sv, "Draft202012Validator", _TypeNotEchoValidator)
    d_js = make_valid_approved_case()
    with pytest.raises(SchemaValidationError) as exc_js:
        validate_case(d_js)
    assert secret not in str(exc_js.value)


def test_r6_p2_1_p2_2_p2_3_nested_under_review_catalog_parity_1letter_actors_and_implant_sites_d1_d4() -> None:
    fields = ("approved", "catalog_version", "currency", "components", "total_vnd", "has_uncertain_components")

    # P2-1(a): draft case/decision with cost.review_status="under_review", approved=None MUST NOT allow nested approved=True.
    d1 = make_valid_approved_case()
    p = {k: deepcopy(d1["cost"][k]) for k in fields}
    p["id"] = "opt-1"
    d1["review_status"] = "draft_ai"
    d1["decision"]["review_status"] = "draft_ai"
    d1["clinician_approval"] = {"status": "draft_ai", "approved_by": None, "approved_at": None}
    d1["cost"].update(review_status="under_review", approved=None, option_id=None, options=[deepcopy(p)])
    d1["options"][0]["cost_summary"] = deepcopy(p)
    with pytest.raises(SchemaValidationError):
        validate_case(d1)

    # P2-1(b): Deleting cost.catalog_version while nested record diverges from price_catalog_version MUST fail closed.
    d2 = make_valid_approved_case()
    p_div = {k: deepcopy(d2["cost"][k]) for k in fields}
    p_div["id"] = "opt-1"
    p_div["catalog_version"] = "DIFFERENT-CATALOG-999"
    del d2["cost"]["catalog_version"]
    d2["cost"]["options"] = [deepcopy(p_div)]
    d2["options"][0]["cost_summary"] = deepcopy(p_div)
    with pytest.raises(SchemaValidationError):
        validate_case(d2)

    # P2-2: Single-letter + punctuation/digit actors rejected across is_ai_actor, ReviewGraph, and validate_case.
    for bad_actor in ("X.", ".X", "A-", "1A"):
        assert is_ai_actor(bad_actor) is True
        g = _chain()
        with pytest.raises(ReviewError):
            _approve(g, *g.a, by=bad_actor)
        assert g.can_render("approved_plan") is False
        d_act = make_valid_approved_case()
        d_act["clinician_approval"]["approved_by"] = bad_actor
        with pytest.raises(SchemaValidationError):
            validate_case(d_act)
    for good_actor in ("BS. Ái", "Mai", "dr.claudette"):
        assert is_ai_actor(good_actor) is False

    # P2-3: Valid candidate IDs "d1".."d4" pass at $.implant_sites[*].option_id when referencing options[*].id; unreferenced rejected.
    for cid in ("d1", "d2", "d3", "d4"):
        d_site = make_valid_approved_case()
        d_site["options"][0]["id"] = cid
        d_site["cost"]["option_id"] = cid
        d_site["decision"].update(
            selected_option_id=cid,
            presented=[cid],
            fronts=[[cid]],
            dominated_by={cid: []},
        )
        d_site["implant_sites"] = [{"fdi": 46, "option_id": cid, "plan": deepcopy(d_site["options"][0]["plan"])}]
        validate_case(d_site)

        # Unreferenced "d1".."d4" at implant_sites[*].option_id MUST fail closed!
        d_unref = make_valid_approved_case()
        d_unref["implant_sites"] = [{"fdi": 46, "option_id": cid, "plan": deepcopy(d_unref["options"][0]["plan"])}]
        with pytest.raises(SchemaValidationError):
            validate_case(d_unref)

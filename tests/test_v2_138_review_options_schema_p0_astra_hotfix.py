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
import unicodedata

import pytest

from ivn.decision import Candidate, DecisionConfig, DecisionResult, ImplantPlan, decide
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

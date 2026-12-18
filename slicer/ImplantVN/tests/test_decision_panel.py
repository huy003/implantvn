"""Headless unit tests for Step 8 Decision Panel (WP-16b / SPEC I017, C1-C14).

Runs completely outside 3D Slicer via ``pytest`` on Python 3.9+.
"""
from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EXT_DIR.parents[1]
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import ImplantVNLib.decision_panel as dp  # noqa: E402
from ImplantVNLib.decision_panel import (  # noqa: E402
    CLINICAL_WARNING_BANNER_VI,
    NO_WEIGHTS_DISCLAIMER_VI,
    TIMER_IDLE,
    TIMER_PAUSED,
    TIMER_RUNNING,
    TIMER_STOPPED,
    UNAVAILABLE_TEXT,
    DecisionPanelError,
    DecisionPanelPresenter,
    DecisionPanelWidget,
    DecisionSlotContext,
    PlanningTimer,
    format_cell_value,
    verify_clinician_identity,
)
from ivn.catalog import CatalogItem  # noqa: E402
from ivn.decision import model as decision_model  # noqa: E402
from ivn.decision.engine import decide  # noqa: E402
from ivn.decision.model import Candidate, Constraint, DecisionConfig, ImplantPlan, Objective  # noqa: E402
from ivn.knowledge.corrections import PlanTolerance  # noqa: E402
from ivn.knowledge.store import KnowledgeBase, KnowledgeError  # noqa: E402
from ivn.review import ReviewError  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402

_REVIEWERS_JSON = _REPO_ROOT / "config" / "reviewers.json"
_REVIEWER = "SYNTHETIC-REVIEWER-1"


def _make_plan(
    *,
    kind: str = "standard",
    d: float = 4.0,
    L: float = 10.0,
    p: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ax: Tuple[float, float, float] = (0.0, 0.0, -1.0),
    graft: str = "none",
    graft_vol: Optional[float] = None,
    catalog_ref: Optional[str] = "SYN-4010",
) -> ImplantPlan:
    return ImplantPlan(
        implant_kind=kind,
        diameter_mm=d,
        length_mm=L,
        platform_lps=p,
        axis_lps=ax,
        graft_type=graft,
        graft_volume_mm3=graft_vol,
        catalog_ref=catalog_ref,
    )


def _make_config() -> DecisionConfig:
    return DecisionConfig(
        version="cfg-wp16b-test",
        approved_by=_REVIEWER,
        constraints=(
            Constraint("C-IAN", "clearance_canal_mm", ">=", 2.0, "SYNTHETIC-NGUONG-IAN"),
            Constraint("C-WALL", "min_bone_wall_mm", ">=", 1.0, "SYNTHETIC-NGUONG-WALL"),
        ),
        objectives=(
            Objective("clearance_canal_mm", "max"),
            Objective("prosthetic_angle_deg", "min"),
            Objective("estimated_cost_vnd", "min"),
        ),
    )


def _make_tolerance() -> PlanTolerance:
    return PlanTolerance(
        position_mm=0.5,
        angle_deg=3.0,
        diameter_mm=0.0,
        length_mm=0.0,
        approved_by=_REVIEWER,
    )


def _make_candidates() -> List[Candidate]:
    # P1 & P2: Front 1 (Pareto trade-off: P1 safer clearance/higher cost, P2 better angle/lower cost)
    # DOM1 (synthetic id, not Misch D1): Front 2 (dominated by P1 on all objectives)
    # R1: Rejected (clearance_canal_mm = 1.0 < 2.0)
    return [
        Candidate(
            "P1",
            _make_plan(d=4.0, L=10.0, catalog_ref="SYN-4010"),
            {
                "clearance_canal_mm": 3.5,
                "prosthetic_angle_deg": 6.0,
                "estimated_cost_vnd": 22000000,
                "min_bone_wall_mm": 1.6,
                "cost_has_uncertain_components": True,
                "residual_bone_height_mm": None,
            },
        ),
        Candidate(
            "P2",
            _make_plan(d=4.2, L=10.0, p=(0.5, 0.0, 0.0), catalog_ref=None),
            {
                "clearance_canal_mm": 2.4,
                "prosthetic_angle_deg": 2.0,
                "estimated_cost_vnd": 18000000,
                "min_bone_wall_mm": 1.2,
                "cost_has_uncertain_components": False,
            },
        ),
        Candidate(
            "DOM1",
            _make_plan(d=4.0, L=11.5, p=(1.0, 0.0, 0.0), graft="gbr", graft_vol=150.0),
            {
                "clearance_canal_mm": 2.8,
                "prosthetic_angle_deg": 8.0,
                "estimated_cost_vnd": 25000000,
                "min_bone_wall_mm": 1.4,
            },
        ),
        Candidate(
            "R1",
            _make_plan(d=4.5, L=13.0, catalog_ref="SYN-4513"),
            {
                "clearance_canal_mm": 1.0,
                "prosthetic_angle_deg": 1.0,
                "estimated_cost_vnd": 17000000,
                "min_bone_wall_mm": 1.5,
            },
        ),
    ]


def _make_approved_gate(pathway: str = "mandible") -> WorkflowGate:
    gate = WorkflowGate(pathway=pathway)
    for step_idx in range(1, 8):
        gate.approve_step(step_idx, actor=_REVIEWER)
    return gate


def _setup_case(
    tmp_path: Path,
    *,
    candidates: Optional[List[Candidate]] = None,
    config: Optional[DecisionConfig] = None,
    clinician_id: str = _REVIEWER,
    upstream_approved: bool = True,
    review_graph: Any = None,
    reviewers_config_path: Optional[Path] = _REVIEWERS_JSON,
    preview_cb: Any = None,
    commit_cb: Any = None,
    clock: Any = None,
    price_catalog: Any = None,
) -> Tuple[DecisionPanelPresenter, KnowledgeBase, str, List[Candidate]]:
    cands = _make_candidates() if candidates is None else candidates
    cfg = _make_config() if config is None else config
    tol = _make_tolerance()
    res = decide(cands, cfg)
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid = kb.record_proposal(
        case_ref="IVN-0001",
        site_fdi=46,
        candidates=cands,
        result=res,
        config=cfg,
    )
    ctx = DecisionSlotContext(
        case_id="IVN-0001",
        site_fdi=46,
        clinician_id=clinician_id,
        decision_result_dict=res.to_dict(),
        candidates=cands,
        decision_config=cfg,
        plan_tolerance=tol,
        knowledge_base=kb,
        proposal_record_id=rid,
        price_catalog=price_catalog,
        preview_plan_in_3d=preview_cb,
        on_review_committed=commit_cb,
        reviewers_config_path=reviewers_config_path,
        upstream_approved=upstream_approved,
        review_graph=review_graph,
    )
    presenter = DecisionPanelPresenter(ctx, clock=clock)
    return presenter, kb, rid, cands


# ---------------------------------------------------------------------------
# Architecture, Python 3.9, headless widget, and formatting (C1, C2, C3, C4)
# ---------------------------------------------------------------------------


def test_module_imports_cleanly_outside_slicer_and_parses_py39() -> None:
    src_path = _EXT_DIR / "ImplantVNLib" / "decision_panel.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path), feature_version=(3, 9))

    # Top-level must not unconditionally import qt, ctk, vtk, or slicer
    top_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".", 1)[0])
    assert not (top_imports & {"qt", "ctk", "vtk", "slicer"})
    signal_refs = [
        node
        for node in ast.walk(tree)
        if (isinstance(node, ast.Attribute) and node.attr == "Signal")
        or (isinstance(node, ast.Name) and node.id == "Signal")
    ]
    assert not signal_refs

    widget = DecisionPanelWidget()
    assert widget.widget is None
    widget.set_read_only(True)
    assert widget.read_only is True


def test_format_cell_value_fail_closed_and_units() -> None:
    assert format_cell_value(None, "mm") == UNAVAILABLE_TEXT
    assert format_cell_value(float("nan"), "mm") == UNAVAILABLE_TEXT
    assert format_cell_value(float("inf"), "deg") == UNAVAILABLE_TEXT
    assert format_cell_value(float("-inf"), "mm³") == UNAVAILABLE_TEXT
    assert format_cell_value("", "") == UNAVAILABLE_TEXT
    assert format_cell_value("   ", "") == UNAVAILABLE_TEXT
    assert format_cell_value(True) == "Có"
    assert format_cell_value(False) == "Không"
    assert format_cell_value(True, bool_context="pass_fail") == "Đạt"
    assert format_cell_value(22000000, "VND") == "22.000.000 VND"
    assert format_cell_value(150.0, "mm³") == "150.0 mm³"
    assert format_cell_value(3.5, "mm") == "3.50 mm"


def test_three_sections_columns_ordering_disclaimer_and_zero_best_labels(tmp_path: Path) -> None:
    presenter, _, _, _ = _setup_case(tmp_path)

    assert presenter.is_blocked is False
    assert presenter.no_feasible is False
    assert presenter.pareto_section_expanded is True
    assert presenter.dominated_section_collapsed is True
    assert presenter.clinical_warning_banner == CLINICAL_WARNING_BANNER_VI
    assert presenter.ordering_disclaimer == NO_WEIGHTS_DISCLAIMER_VI
    assert presenter.ordering_rule == "front_then_dominance_count_then_id"

    # Section A (Pareto Front 1), Section B (Dominated Front 2+), Section C (Rejected)
    assert [r.candidate_id for r in presenter.pareto_rows] == ["P1", "P2"]
    assert [r.candidate_id for r in presenter.dominated_rows] == ["DOM1"]
    assert [r.candidate_id for r in presenter.rejected_rows] == ["R1"]

    dom_row = presenter.dominated_rows[0]
    assert dom_row.dominated_by == ("P1",)
    assert dom_row.dominated_by_text == "Bị trội bởi: P1"

    rej_row = presenter.rejected_rows[0]
    assert any("C-IAN" in msg for msg in rej_row.rejection_reasons)
    assert "SYNTHETIC-NGUONG-IAN" in rej_row.rejection_sources
    assert rej_row.can_flag_violation is False
    assert rej_row.requires_override is True

    # Dynamic objective columns + units
    assert [c.metric for c in presenter.objective_columns] == [
        "clearance_canal_mm",
        "prosthetic_angle_deg",
        "estimated_cost_vnd",
    ]
    assert [c.unit for c in presenter.objective_columns] == ["mm", "deg", "VND"]
    assert presenter.pareto_rows[0].cost_uncertain_warning == "⚠ Ước lượng (làm tròn 0,5 cm³)"

    # None geometry / metrics display strictly "không tính được", never "0"
    assert presenter.pareto_rows[0].geometry_cells["graft_volume_mm3"] == UNAVAILABLE_TEXT
    assert presenter.pareto_rows[1].geometry_cells["catalog_ref"] == UNAVAILABLE_TEXT
    assert presenter.pareto_rows[0].geometry_cells["catalog_ref"] == "SYN-4010"

    # Zero "Best / Tốt nhất" labels on any row or column
    forbidden = ("best", "tốt nhất", "tối ưu", "top-1", "khuyên dùng")
    for row in presenter.pareto_rows + presenter.dominated_rows + presenter.rejected_rows:
        assert not any(tok in row.front_label.lower() for tok in forbidden)
    for col in presenter.objective_columns:
        assert not any(tok in col.header_text.lower() for tok in forbidden)


# ---------------------------------------------------------------------------
# Selection, live deltas (incl. catalog_ref & graft_volume_mm3 None<->float),
# reason gating, and reset (C6, C7, C8)
# ---------------------------------------------------------------------------


def test_selection_live_deltas_reason_gating_and_reset(tmp_path: Path) -> None:
    previews: List[ImplantPlan] = []
    presenter, kb, rid, _ = _setup_case(tmp_path, preview_cb=previews.append)

    base = presenter.select_base_candidate("P1")
    assert len(previews) == 1
    assert presenter.changed == []

    # 1. 3D pose edit updates deltas via plan_deltas and triggers 3D preview
    presenter.on_pose_changed_lps((0.3, 0.4, 0.0), (0.0, 0.0, -1.0))
    assert len(previews) == 2
    assert set(presenter.changed) == {"platform_shift_mm", "apex_shift_mm"}
    assert presenter.within_tolerance is True  # 0.5 mm <= tol.position_mm=0.5, yet STILL needs reasons!

    # Degenerate 3D pose fails closed and retains previous valid edited_plan
    prev_edited = presenter.edited_plan
    with pytest.raises(DecisionPanelError):
        presenter.on_pose_changed_lps((1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert presenter.edited_plan == prev_edited

    # 2. CatalogItem selection updates catalog_ref & dimensions -> catalog_ref_changed
    item = CatalogItem("MegaGen", "AnyRidge", "SYN-4511", 4.5, 11.5, "tapered", "internal_hex")
    presenter.apply_catalog_item(item)
    assert "catalog_ref_changed" in presenter.changed
    assert "diameter_mm" in presenter.changed
    assert "length_mm" in presenter.changed
    assert "implant_kind_changed" in presenter.changed

    # 3. graft_volume_mm3 None <-> float transition
    presenter.edit_plan_fields(graft_type="gbr", graft_volume_mm3=150.0)
    assert "graft_type_changed" in presenter.changed
    assert "graft_volume_changed" in presenter.changed
    gv_row = [r for r in presenter.delta_display_rows() if r.key == "graft_volume_changed"][0]
    assert gv_row.before_text == UNAVAILABLE_TEXT
    assert gv_row.after_text == "150.0 mm³"
    assert "None ↔ số" in gv_row.delta_text

    # Switching back to graft_type="none" enforces graft_volume_mm3=None
    presenter.edit_plan_fields(graft_type="none")
    assert presenter.edited_plan is not None and presenter.edited_plan.graft_volume_mm3 is None
    assert "graft_volume_changed" not in presenter.changed

    # 4. Missing reason blocks approve; invalid REASON_CODES or text=None/blank blocked
    with pytest.raises(DecisionPanelError):
        presenter.set_reason("platform_shift_mm", "not_a_code", "text")
    with pytest.raises(DecisionPanelError):
        presenter.set_reason("platform_shift_mm", "prosthetic_axis", None)
    with pytest.raises(DecisionPanelError):
        presenter.set_reason("platform_shift_mm", "prosthetic_axis", "   ")

    ok_app, _ = presenter.can_approve()
    assert ok_app is False
    with pytest.raises(DecisionPanelError):
        presenter.approve(_REVIEWER)

    # Preserves entered reasons across minor 3D adjustments
    presenter.set_reason("platform_shift_mm", "prosthetic_axis", "Dời về giữa sống hàm")
    presenter.on_pose_changed_lps((0.4, 0.3, 0.0), (0.0, 0.0, -1.0))
    assert presenter.reasons["platform_shift_mm"]["code"] == "prosthetic_axis"

    # 5. Reset restores base_plan and clears deltas -> accepted verdict succeeds
    restored = presenter.reset_edits()
    assert restored == base
    assert presenter.changed == []
    out = presenter.approve(_REVIEWER)
    assert out["verdict"] == "accepted"
    kb.verify()


def test_edited_verdict_writes_to_kb_and_updates_review_graph(tmp_path: Path) -> None:
    gate = _make_approved_gate("mandible")
    committed: List[Tuple[str, Any]] = []
    presenter, kb, _, _ = _setup_case(
        tmp_path,
        review_graph=gate.graph,
        commit_cb=lambda v, p: committed.append((v, p)),
    )

    presenter.select_base_candidate("P1")
    presenter.edit_plan_fields(graft_type="gbr", graft_volume_mm3=120.0, catalog_ref="SYN-4010-B")
    for field in presenter.required_reason_keys:
        presenter.set_reason(field, "bone_volume", f"Bổ sung ghép xương ({field})")

    out = presenter.approve(_REVIEWER, baseline_minutes=25.0)
    assert out["verdict"] == "edited"
    assert set(out["changed"]) == {"graft_type_changed", "graft_volume_changed", "catalog_ref_changed"}
    assert gate.graph.a["approved_plan"].state == "approved"
    assert gate.can_export_report() is False  # Step 9 itself is still draft_ai until approved
    gate.approve_step(9, actor=_REVIEWER)
    assert gate.can_export_report() is True
    assert committed and committed[0][0] == "edited"
    kb.verify()


# ---------------------------------------------------------------------------
# Override of rejected candidate & violation flags (C5, C10)
# ---------------------------------------------------------------------------


def test_override_rejected_requires_override_reason(tmp_path: Path) -> None:
    presenter, kb, _, _ = _setup_case(tmp_path)
    presenter.select_base_candidate("R1")
    assert presenter.override_of_rejected is True
    assert "_override" in presenter.required_reason_keys

    with pytest.raises(DecisionPanelError):
        presenter.approve(_REVIEWER)

    presenter.set_reason("_override", "measurement_error", "Đo lại khoảng cách ống thần kinh đạt 2.3 mm")
    out = presenter.approve(_REVIEWER)
    assert out["override_of_rejected"] is True
    assert out["verdict"] == "accepted"
    [rec] = kb.records()
    assert rec["review"]["override_of_rejected"] is True
    kb.verify()


def test_flagged_violation_ids_restricted_to_presented_and_deduplicated(tmp_path: Path) -> None:
    presenter, kb, _, _ = _setup_case(tmp_path)

    with pytest.raises(DecisionPanelError):
        presenter.toggle_violation_flag("R1")
    with pytest.raises(DecisionPanelError):
        presenter.toggle_violation_flag("UNKNOWN")

    assert presenter.toggle_violation_flag("DOM1", flagged=True) == ("DOM1",)
    assert presenter.toggle_violation_flag("P1", flagged=True) == ("P1", "DOM1")
    # Calling flagged=True again does not duplicate
    assert presenter.toggle_violation_flag("P1", flagged=True) == ("P1", "DOM1")
    assert len(presenter.flagged_violation_ids) == len(set(presenter.flagged_violation_ids))

    presenter.select_base_candidate("P1")
    out = presenter.approve(_REVIEWER)
    assert out["flagged_violation_ids"] == ("P1", "DOM1")
    [rec] = kb.records()
    assert rec["review"]["flagged_violation_ids"] == ["P1", "DOM1"]
    kb.verify()


# ---------------------------------------------------------------------------
# Clinician identity gate & ReviewGraph AI block (C9, E2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_actor",
    [
        "claude-3",
        "gemini-pro",
        "gpt-4o",
        "ai",
        "agent-01",
        "llm",
        "subagent",
        "deepseek",
        "unlisted",
        "",
        "   ",
    ],
)
def test_ai_and_unlisted_reviewer_blocked(tmp_path: Path, bad_actor: str) -> None:
    ok, _ = verify_clinician_identity(bad_actor, _REVIEWERS_JSON)
    assert ok is False

    gate = _make_approved_gate("mandible")
    presenter, kb, _, _ = _setup_case(tmp_path, clinician_id=bad_actor, review_graph=gate.graph)
    assert presenter.clinician_authorized is False
    presenter.select_base_candidate("P1")
    assert presenter.can_approve()[0] is False
    assert presenter.can_reject_all()[0] is False

    with pytest.raises(DecisionPanelError):
        presenter.approve(bad_actor)
    with pytest.raises(DecisionPanelError):
        presenter.reject_all(bad_actor, overall_code="other", overall_text="Không chấp nhận")

    assert gate.graph.a["approved_plan"].state == "draft_ai"
    assert kb.records()[0]["review"] is None

    # Direct ReviewGraph defense-in-depth also blocks AI
    with pytest.raises(ReviewError):
        gate.graph.transition("approved_plan", "under_review", by=_REVIEWER)
        gate.graph.transition("approved_plan", "approved", by="ai")


def test_missing_reviewers_config_locks_approval(tmp_path: Path) -> None:
    presenter, _, _, _ = _setup_case(
        tmp_path,
        reviewers_config_path=tmp_path / "missing_reviewers.json",
    )
    assert presenter.clinician_authorized is False
    assert any(b["code"] == "E2" for b in presenter.banners)
    presenter.select_base_candidate("P1")
    with pytest.raises(DecisionPanelError):
        presenter.approve(_REVIEWER)


@pytest.mark.parametrize(
    "clinician_name",
    [
        "BS. Nguyễn Văn Minh",
        "TS. BS. Trần Thị Ái Hương",
        "PGS.TS. Lê Đức Hải",
        "BS. Phạm Mai Tài",
    ],
)
def test_vietnamese_clinician_names_accepted_via_model_validator(
    tmp_path: Path,
    clinician_name: str,
) -> None:
    custom_reviewers = tmp_path / "reviewers_vn.json"
    custom_reviewers.write_text(
        json.dumps(
            {"schema_version": "1.0", "reviewers": [_REVIEWER, clinician_name]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ok, err = verify_clinician_identity(clinician_name, custom_reviewers)
    assert ok is True, err

    cfg = DecisionConfig(
        version="cfg-vn-test",
        approved_by=_REVIEWER,
        constraints=_make_config().constraints,
        objectives=_make_config().objectives,
    )
    presenter, kb, _, _ = _setup_case(
        tmp_path / "case_vn",
        config=cfg,
        clinician_id=clinician_name,
        reviewers_config_path=custom_reviewers,
    )
    assert presenter.clinician_authorized is True
    presenter.select_base_candidate("P1")
    out = presenter.approve(clinician_name)
    assert out["verdict"] == "accepted"
    assert out["reviewer"] == clinician_name
    kb.verify()


def test_default_none_path_delegates_to_model_validate_reviewer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ok_default, err_default = verify_clinician_identity(_REVIEWER, None)
    assert ok_default is True, err_default

    custom_reviewers = tmp_path / "monkey_reviewers.json"
    custom_reviewers.write_text(
        json.dumps({"schema_version": "1.0", "reviewers": ["BS. Võ Hoàng Nam"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(decision_model, "_REVIEWERS_PATH", custom_reviewers)

    assert verify_clinician_identity("BS. Võ Hoàng Nam", None) == (True, "")
    assert verify_clinician_identity(_REVIEWER, None)[0] is False


@pytest.mark.parametrize(
    "corrupt_content",
    [
        "{not valid json",
        json.dumps([_REVIEWER]),
        json.dumps({"schema_version": "1.0"}),
        json.dumps({"schema_version": "1.0", "reviewers": "not-a-list"}),
        json.dumps({"schema_version": "1.0", "reviewers": []}),
        json.dumps({"schema_version": "1.0", "reviewers": [_REVIEWER, "claude-3"]}),
        json.dumps({"schema_version": "1.0", "reviewers": [_REVIEWER, "gpt-4o"]}),
        json.dumps({"schema_version": "1.0", "reviewers": [_REVIEWER, "gemini-pro"]}),
        json.dumps({"schema_version": "1.0", "reviewers": [_REVIEWER, ""]}),
        json.dumps({"schema_version": "1.0", "reviewers": [_REVIEWER, "   "]}),
        json.dumps({"schema_version": "1.0", "reviewers": [_REVIEWER, f" {_REVIEWER} "]}),
        json.dumps({"schema_version": "1.0", "reviewers": [_REVIEWER, 123]}),
        json.dumps({"schema_version": "1.0", "reviewers": [_REVIEWER, {"id": "BS-1"}]}),
    ],
)
def test_corrupt_reviewers_json_fails_closed_even_with_valid_entry(
    tmp_path: Path,
    corrupt_content: str,
) -> None:
    bad_path = tmp_path / "corrupt_reviewers.json"
    bad_path.write_text(corrupt_content, encoding="utf-8")

    ok, msg = verify_clinician_identity(_REVIEWER, bad_path)
    assert ok is False
    assert msg

    gate = _make_approved_gate("mandible")
    presenter, kb, _, _ = _setup_case(
        tmp_path / "case",
        clinician_id=_REVIEWER,
        review_graph=gate.graph,
        reviewers_config_path=bad_path,
    )
    assert presenter.clinician_authorized is False
    assert any(b["code"] == "E2" for b in presenter.banners)

    presenter.select_base_candidate("P1")
    assert presenter.can_approve()[0] is False
    assert presenter.can_reject_all()[0] is False

    with pytest.raises(DecisionPanelError):
        presenter.approve(_REVIEWER)
    with pytest.raises(DecisionPanelError):
        presenter.reject_all(_REVIEWER, overall_code="other", overall_text="Không chấp nhận")

    assert gate.graph.a["approved_plan"].state == "draft_ai"
    assert kb.records()[0]["review"] is None


def test_decision_panel_has_no_duplicate_reviewer_parser_or_validator() -> None:
    src_path = _EXT_DIR / "ImplantVNLib" / "decision_panel.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path), feature_version=(3, 9))

    defined_names = set()
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined_names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined_names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined_names.add(node.target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)

    for forbidden in (
        "_load_reviewers_allowlist",
        "_load_reviewers",
        "_is_ai",
        "_is_ai_actor",
        "_DEFAULT_REVIEWERS_PATH",
        "_AI_EXACT_TOKENS",
        "_AI_PREFIXES",
    ):
        assert forbidden not in defined_names
        assert forbidden not in imported_names
        assert not hasattr(dp, forbidden)

    assert "json" not in imported_names
    assert "_validate_reviewer" in src


def test_decision_panel_does_not_mutate_module_reviewers_path_or_define_lock(
    tmp_path: Path,
) -> None:
    src_path = _EXT_DIR / "ImplantVNLib" / "decision_panel.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path), feature_version=(3, 9))

    defined_names = set()
    assigned_attrs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined_names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined_names.add(target.id)
                elif isinstance(target, ast.Attribute):
                    assigned_attrs.add(target.attr)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                defined_names.add(node.target.id)
            elif isinstance(node.target, ast.Attribute):
                assigned_attrs.add(node.target.attr)

    assert "_use_reviewers_path" not in defined_names
    assert "_REVIEWERS_PATH_LOCK" not in defined_names
    assert "_REVIEWERS_PATH" not in assigned_attrs
    assert not hasattr(dp, "_use_reviewers_path")
    assert not hasattr(dp, "_REVIEWERS_PATH_LOCK")

    orig_global = decision_model._REVIEWERS_PATH
    custom_reviewers = tmp_path / "panel_reviewers.json"
    custom_reviewers.write_text(
        json.dumps({"schema_version": "1.0", "reviewers": ["BS. Phạm Mai Tài"]}, ensure_ascii=False),
        encoding="utf-8",
    )

    ok, err = verify_clinician_identity("BS. Phạm Mai Tài", custom_reviewers)
    assert ok is True, err
    assert decision_model._REVIEWERS_PATH == orig_global

    presenter, kb, _, _ = _setup_case(
        tmp_path / "case_reject_custom",
        clinician_id="BS. Phạm Mai Tài",
        reviewers_config_path=custom_reviewers,
    )
    assert presenter.clinician_authorized is True
    assert decision_model._REVIEWERS_PATH == orig_global

    out = presenter.reject_all(
        "BS. Phạm Mai Tài",
        overall_code="bone_volume",
        overall_text="Thiếu xương nặng, cần ghép thì 1",
    )
    assert out["verdict"] == "rejected_all"
    assert out["reviewer"] == "BS. Phạm Mai Tài"
    assert decision_model._REVIEWERS_PATH == orig_global
    kb.verify()


# ---------------------------------------------------------------------------
# Reject All flow (C11)
# ---------------------------------------------------------------------------


def test_reject_all_without_and_with_custom_plan_keeps_step9_locked(tmp_path: Path) -> None:
    gate1 = _make_approved_gate("mandible")
    p1, kb1, _, _ = _setup_case(tmp_path / "c1", review_graph=gate1.graph)

    with pytest.raises(DecisionPanelError):
        p1.reject_all(_REVIEWER, overall_code="invalid", overall_text="x")
    with pytest.raises(DecisionPanelError):
        p1.reject_all(_REVIEWER, overall_code="bone_volume", overall_text="   ")

    res1 = p1.reject_all(_REVIEWER, overall_code="bone_volume", overall_text="Thiếu xương nặng, cần ghép thì 1")
    assert res1["verdict"] == "rejected_all"
    assert res1["approved_plan"] is None
    assert res1["step9_unlocked"] is False
    assert gate1.graph.a["approved_plan"].state == "rejected"
    assert gate1.can_export_report() is False
    assert gate1.can_enter_patient_mode() is False
    kb1.verify()

    gate2 = _make_approved_gate("maxilla")
    p2, kb2, _, _ = _setup_case(tmp_path / "c2", review_graph=gate2.graph)
    custom = _make_plan(d=3.8, L=8.5, graft="sinus_lift_crestal", graft_vol=220.0, catalog_ref="CUSTOM-3808")
    res2 = p2.reject_all(
        _REVIEWER,
        overall_code="anatomy_clearance",
        overall_text="Bác sĩ tự đặt phương án nâng xoang kín riêng",
        custom_plan=custom,
    )
    assert res2["verdict"] == "rejected_all"
    assert res2["approved_plan"] == custom
    assert res2["step9_unlocked"] is False
    assert gate2.can_export_report() is False
    [rec2] = kb2.records()
    assert rec2["review"]["verdict"] == "rejected_all"
    assert rec2["review"]["base_candidate_id"] is None
    assert rec2["review"]["approved_plan"]["catalog_ref"] == "CUSTOM-3808"
    kb2.verify()


# ---------------------------------------------------------------------------
# PlanningTimer & baseline_minutes (C12)
# ---------------------------------------------------------------------------


def test_planning_timer_deterministic_and_baseline_validation(tmp_path: Path) -> None:
    now = [100.0]
    timer = PlanningTimer(clock=lambda: now[0])
    assert timer.state == TIMER_IDLE
    assert timer.planning_minutes is None

    timer.start(_REVIEWER)
    assert timer.state == TIMER_RUNNING
    now[0] += 90.0
    timer.pause(_REVIEWER)
    assert timer.state == TIMER_PAUSED
    now[0] += 300.0  # paused duration must not count
    assert timer.elapsed_seconds == pytest.approx(90.0)

    timer.resume(_REVIEWER)
    now[0] += 30.0
    assert timer.formatted_mm_ss == "02:00"
    assert timer.planning_minutes == pytest.approx(2.0)

    timer.reset(_REVIEWER)
    assert timer.state == TIMER_IDLE
    assert timer.planning_minutes is None
    assert timer.audit_log[-1]["action"] == "reset"
    assert timer.audit_log[-1]["previous_seconds"] == pytest.approx(120.0)

    # Full presenter approval stops RUNNING timer & persists positive planning_minutes
    p_clock = [0.0]
    presenter, kb, _, _ = _setup_case(tmp_path, clock=lambda: p_clock[0])
    presenter.start_timer()
    p_clock[0] += 150.0  # 2.5 minutes

    for bad_baseline in (0, -5.0, float("nan"), True, "abc"):
        with pytest.raises(DecisionPanelError):
            presenter.set_baseline_minutes(bad_baseline)
        assert presenter.can_approve()[0] is False

    presenter.set_baseline_minutes("20")
    presenter.select_base_candidate("P1")
    out = presenter.approve(_REVIEWER)
    assert presenter.timer.state == TIMER_STOPPED
    assert out["planning_minutes"] == pytest.approx(2.5)
    assert out["baseline_minutes"] == pytest.approx(20.0)
    [rec] = kb.records()
    assert rec["review"]["planning_minutes"] == pytest.approx(2.5)
    assert rec["review"]["baseline_minutes"] == pytest.approx(20.0)
    kb.verify()


# ---------------------------------------------------------------------------
# Fail-closed startup gates & Consultation mode (C13, C14, E1, E3, E4, E7, E8)
# ---------------------------------------------------------------------------


def test_fail_closed_no_feasible_tampered_kb_upstream_readonly_cost_and_consultation(tmp_path: Path) -> None:
    # 1. E1: no_feasible == True
    only_rejected = [_make_candidates()[3]]
    p_nf, _, _, _ = _setup_case(tmp_path / "nf", candidates=only_rejected)
    assert p_nf.no_feasible is True
    assert p_nf.pareto_rows == []
    assert [r.candidate_id for r in p_nf.rejected_rows] == ["R1"]
    assert any(b["code"] == "E1" for b in p_nf.banners)

    # 2. E3: Tampered ekb.jsonl -> BLOCKED
    p_dir = tmp_path / "tamper"
    _, kb, rid, cands = _setup_case(p_dir)
    ekb_path = p_dir / "ekb.jsonl"
    lines = ekb_path.read_text(encoding="utf-8").splitlines()
    ev = json.loads(lines[0])
    ev["data"]["site_fdi"] = 36
    ekb_path.write_text(json.dumps(ev, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    cfg = _make_config()
    ctx_tampered = DecisionSlotContext(
        case_id="IVN-0001",
        site_fdi=46,
        clinician_id=_REVIEWER,
        decision_result_dict=decide(cands, cfg).to_dict(),
        candidates=cands,
        decision_config=cfg,
        plan_tolerance=_make_tolerance(),
        knowledge_base=KnowledgeBase(ekb_path),
        proposal_record_id=rid,
        reviewers_config_path=_REVIEWERS_JSON,
        upstream_approved=True,
    )
    p_tampered = DecisionPanelPresenter(ctx_tampered)
    assert p_tampered.is_blocked is True
    assert p_tampered.status == "BLOCKED"
    assert any(b["code"] == "E3" for b in p_tampered.banners)
    with pytest.raises(DecisionPanelError):
        p_tampered.select_base_candidate("P1")

    # 3. E4: upstream_approved=False -> BLOCKED
    p_up, _, _, _ = _setup_case(tmp_path / "up", upstream_approved=False)
    assert p_up.is_blocked is True
    assert any(b["code"] == "E4" for b in p_up.banners)

    # 4. E7: invalid price_catalog masks cost as "không tính được"
    expired_cat = {
        "version": "price-old",
        "currency": "VND",
        "valid_from": "2020-01-01",
        "valid_to": "2020-12-31",
        "today": "2026-12-05",
        "items": {"implant": 15000000},
    }
    p_cost, _, _, _ = _setup_case(tmp_path / "cost", price_catalog=expired_cat)
    assert p_cost.cost_catalog_invalid is True
    assert p_cost.pareto_rows[0].objective_cells["estimated_cost_vnd"] == UNAVAILABLE_TEXT

    # 5. E8 + C14: Already reviewed -> Read-Only lock + Patient Consultation lock
    ro_dir = tmp_path / "ro"
    p_ro, kb_ro, rid_ro, cands_ro = _setup_case(ro_dir)
    p_ro.select_base_candidate("P1")
    p_ro.approve(_REVIEWER)
    p_ro.set_consultation_mode(True)
    assert p_ro.consultation_mode is True

    ctx_reopen = DecisionSlotContext(
        case_id="IVN-0001",
        site_fdi=46,
        clinician_id=_REVIEWER,
        decision_result_dict=decide(cands_ro, cfg).to_dict(),
        candidates=cands_ro,
        decision_config=cfg,
        plan_tolerance=_make_tolerance(),
        knowledge_base=kb_ro,
        proposal_record_id=rid_ro,
        reviewers_config_path=_REVIEWERS_JSON,
        upstream_approved=True,
    )
    p_reopen = DecisionPanelPresenter(ctx_reopen)
    assert p_reopen.is_read_only is True
    assert p_reopen.status == "READ_ONLY_REVIEWED"
    assert p_reopen.committed_verdict == "accepted"
    with pytest.raises(DecisionPanelError):
        p_reopen.approve(_REVIEWER)
    with pytest.raises(KnowledgeError):
        kb_ro.record_review(
            rid_ro,
            reviewer=_REVIEWER,
            verdict="accepted",
            base_candidate_id="P2",
            approved_plan=cands_ro[1].plan,
            reasons={},
        )

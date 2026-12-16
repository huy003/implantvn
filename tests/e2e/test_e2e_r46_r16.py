"""End-to-end integration tests on synthetic R46 (mandibular molar) and R16 (maxillary sinus) phantoms.

100% SYNTHETIC — NO patient data.
All clinical thresholds, search grids, price catalogs, and tolerances in this test
are explicit SYNTHETIC TEST INPUTS (not clinical defaults).

Pipeline covered for BOTH R46 and R16:
  1. Deterministic synthetic CBCT DICOM + LabelMap generation (`phantom.py`, `phantom_sinus.py`)
     and ingestion via `ivn.case_store` (verifying per-case salt & KB path linkage).
  2. Deterministic planning via `ivn.planner.plan_candidates` / `plan_with_diagnostics`.
  3. Direct mapping of planner evaluated candidates into `ivn.decision.model.Candidate`
     (verbatim metrics, zero re-measurement) + `ivn.decision.decide` using a
     `DecisionConfig` approved by ``SYNTHETIC-REVIEWER-1`` from ``config/reviewers.json``.
  4. Presentation via `ivn.options.build_option_presentation` + `ivn.review.ReviewGraph`
     (clinician view: zero weights/best labels, preserves ``ordering_rule``; patient view:
     fail-closed before approval, succeeds only after ``SYNTHETIC-REVIEWER-1`` approves)
     and cost integration via `ivn.options.export_approved_options_for_cost` + `ivn.cost`.
  5. Persistence of proposal, simulated clinician review, and followup into
     `ivn.knowledge.KnowledgeBase.for_case(...)` with hash-chain `verify()` checks.
  6. Cross-platform CLI invocation of `scripts/ekb_report.py` via `sys.executable`.
  7. Schema-validated Vietnamese PDF summary generation via `ivn.report_pdf` (with
     `ivn.explain` / `ivn.report_guard`), verifying PDF structure AND verifying that
     every number in both captured matplotlib draw calls and decoded PDF text streams
     matches a number in the source JSON payload.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import math
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest

from tests.k11h_util import assert_unknown_not_auto_pass, rbh_safe_or_unknown

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_report_pdf import extract_pdf_stream, parse_pdf_objects

from ivn.bone_quality import FIXED_INDICATORS
from ivn.case_store import (
    CASE_SALT_FILENAME,
    CaseError,
    assert_purpose,
    case_knowledge_base_path,
    compute_original_name_hash,
    create_case,
    register_source,
    verify_integrity,
)
from ivn.catalog import CatalogItem, load_catalog
from ivn.cost import load_price_catalog, present_options as cost_present_options, price_option
from ivn.decision import (
    Candidate,
    Constraint,
    DecisionConfig,
    DecisionResult,
    ImplantPlan,
    Objective,
    decide,
)
from ivn.explain import explain_case
from ivn.geom import phantom as P
from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import (
    conservative_clearance_bound_mm,
    Implant,
    planned_augmentation,
    rasterize_occupancy,
    width_deficit,
    width_profile,
)
from ivn.geom.grid import LabelMap
from ivn.knowledge import KnowledgeBase, KnowledgeError
from ivn.options import (
    NO_BEST_DISCLAIMER,
    OptionPresentationBundle,
    OptionsError,
    build_option_presentation,
    export_approved_options_for_cost,
)
from ivn.planner import (
    CANONICAL_METRIC_NAMES,
    AnatomyMasks,
    CatalogMetadata,
    CostInputs,
    GraftScenario,
    MeasurementConfig,
    OccupancyMap,
    PlannerConfig,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    plan_candidates,
    plan_with_diagnostics,
)
from ivn.report_guard import check_text as guard_check_text
from ivn.report_pdf import (
    AUGMENTATION_WATERMARK,
    REPORT_DISCLAIMER,
    ReportPDFError,
    format_value,
    generate_report_pdf_from_file,
)
from ivn.review import Artifact, ReviewError, ReviewGraph
from ivn.schema_validate import validate_case_file

REVIEWERS_JSON_PATH = REPO_ROOT / "config" / "reviewers.json"
SYNTHETIC_CATALOG_PATH = REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json"
EKB_REPORT_SCRIPT = REPO_ROOT / "scripts" / "ekb_report.py"

# ---------------------------------------------------------------------------
# Explicit SYNTHETIC TEST INPUTS (NOT clinical defaults)
# ---------------------------------------------------------------------------
SYNTH_REVIEWER = "SYNTHETIC-REVIEWER-1"
SYNTH_TODAY_ISO = "2026-12-05"
SYNTH_CREATED_AT = "2026-12-05T09:00:00Z"
SYNTH_APPROVED_AT = "2026-12-05T09:30:00Z"
SYNTH_FOLLOWUP_DATE = "2026-12-05"

SYNTH_MIN_WALL_MM = 1.0
SYNTH_ERROR_BUDGET_MM = 0.20
SYNTH_MIN_CANAL_CLR_EFF_MM = 2.0
SYNTH_MIN_WALL_EFF_MM = 0.25
SYNTH_MIN_CONTAINMENT_RATIO = 0.95
SYNTH_BUDGET_VND = 22_000_000

FORBIDDEN_OPTION_KEY_SUBSTRINGS = (
    "best",
    "recommended",
    "top_pick",
    "weight",
    "composite_score",
    "rank_score",
    "tốt nhất",
)

_FIXED_PDF_TEXTS_ALLOWLIST = frozenset({
    "HỒ SƠ CA DIBIX STUDIO — BÁO CÁO HỖ TRỢ QUYẾT ĐỊNH",
    REPORT_DISCLAIMER,
    AUGMENTATION_WATERMARK,
    "1. Hồ sơ ca & Cảnh báo sử dụng",
    "2. Số đo giải phẫu & Bề rộng sống hàm",
    "3. Đánh giá chất lượng xương định tính",
    "4. Kế hoạch Implant & Mô phỏng ghép xương",
    "5. Phương án Pareto & Chi phí tất định (VND)",
    "6. Giải thích & Tóm tắt hỗ trợ tư vấn",
})
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(-?\d{1,3}(?:\.\d{3})+(?=\s*(?:VND|đ)\b)|-?\d{1,3}(?:\.\d{3}){2,}|-?\d+(?:\.\d+)?)"
)


# K11b: analytic bound of the RBH lower-bound shortfall (2*||spacing||) / lift overshoot (4*rho = 2*||spacing||) of the default synthetic grid
_K11B_SPN = (0.30 ** 2 + 0.25 ** 2 + 0.40 ** 2) ** 0.5


def _load_verified_synthetic_reviewer() -> str:
    payload = json.loads(REVIEWERS_JSON_PATH.read_text(encoding="utf-8"))
    reviewers = payload.get("reviewers", [])
    assert SYNTH_REVIEWER in reviewers, (
        f"Expected {SYNTH_REVIEWER!r} in {REVIEWERS_JSON_PATH}"
    )
    return SYNTH_REVIEWER


def _make_synthetic_price_catalog() -> dict[str, Any]:
    return {
        "version": "PRICE-SYNTH-E2E-2026",
        "currency": "VND",
        "valid_from": "2026-01-01",
        "valid_to": "2027-12-31",
        "items": {
            "SYNTH-3.0x10.0": 11_000_000,
            "SYNTH-3.5x8.5": 11_500_000,
            "SYNTH-4.0x3.5": 11_800_000,
            "SYNTH-4.0x6.0": 12_000_000,
            "SYNTH-4.0x8.5": 12_500_000,
            "SYNTH-4.0x10.0": 13_000_000,
            "SYNTH-4.0x11.5": 13_500_000,
            "SYNTH-4.5x10.0": 14_000_000,
            "SYNTH-5.0x10.0": 15_000_000,
            "abutment_std": 2_000_000,
            "crown_zirconia": 4_000_000,
            "gbr_membrane": 3_000_000,
            "sinus_lift_lateral_fee": 8_000_000,
            "bone_graft_per_0_5cc": 2_500_000,
        },
    }


def _make_catalog_meta() -> CatalogMetadata:
    return CatalogMetadata(
        catalog_id="SYNTH-CAT-E2E",
        version="2026.1-synth",
        approved_by=SYNTH_REVIEWER,
        source="config/catalogs/SYNTHETIC.json",
    )


def _make_measurement_cfg() -> MeasurementConfig:
    return MeasurementConfig(
        config_version="MEAS-SYNTH-E2E-1",
        approved_by=SYNTH_REVIEWER,
        min_wall_mm=SYNTH_MIN_WALL_MM,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        roi_padding_mm=15.0,
    )


def _make_cost_inputs(price_catalog: dict[str, Any]) -> CostInputs:
    return CostInputs(
        price_catalog=price_catalog,
        today_iso=SYNTH_TODAY_ISO,
        base_items=("abutment_std", "crown_zirconia"),
        graft_items_by_type={
            "gbr": ("gbr_membrane",),
            "sinus_lift_lateral": ("sinus_lift_lateral_fee",),
        },
    )


def _planner_outputs_to_decision_candidates(
    evaluated_plans: Sequence[Any],
) -> list[Candidate]:
    """Map planner evaluated outputs directly into ``ivn.decision.model.Candidate``.

    Preserves planner metrics and plan fields verbatim with ZERO geometric re-measurement.
    """
    out: list[Candidate] = []
    for item in evaluated_plans:
        raw_plan = item.plan
        plan = ImplantPlan(
            implant_kind=str(raw_plan.implant_kind),
            diameter_mm=float(raw_plan.diameter_mm),
            length_mm=float(raw_plan.length_mm),
            platform_lps=tuple(float(v) for v in raw_plan.platform_lps),
            axis_lps=tuple(float(v) for v in raw_plan.axis_lps),
            graft_type=str(raw_plan.graft_type),
            graft_volume_mm3=(
                None
                if raw_plan.graft_volume_mm3 is None
                else float(raw_plan.graft_volume_mm3)
            ),
            catalog_ref=(
                None if raw_plan.catalog_ref is None else str(raw_plan.catalog_ref)
            ),
        )
        metrics_copy = dict(item.metrics)
        cand = Candidate(id=str(item.id), plan=plan, metrics=metrics_copy)
        assert cand.metrics == item.metrics
        assert cand.plan.to_dict() == raw_plan.to_dict()
        out.append(cand)
    return out


def _assert_no_weights_or_best_labels(obj: Any, *, allow_disclaimer: bool = True) -> None:
    """Verify no weight keys or 'best'/'tốt nhất' selection labels appear anywhere in options."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            for bad in FORBIDDEN_OPTION_KEY_SUBSTRINGS:
                assert bad not in kl, f"Forbidden key substring {bad!r} in {k!r}"
            if allow_disclaimer and k == "disclaimer":
                assert v == NO_BEST_DISCLAIMER
                continue
            _assert_no_weights_or_best_labels(v, allow_disclaimer=allow_disclaimer)
    elif isinstance(obj, (list, tuple)):
        for elem in obj:
            _assert_no_weights_or_best_labels(elem, allow_disclaimer=allow_disclaimer)
    elif isinstance(obj, str):
        vl = obj.lower()
        assert "tốt nhất" not in vl, f"Forbidden 'tốt nhất' label in value {obj!r}"
        assert not re.search(r"\bbest\b", vl), f"Forbidden 'best' label in value {obj!r}"


def _build_review_graph_and_present_options(
    result: DecisionResult,
    candidates: list[Candidate],
    *,
    reviewer: str,
) -> tuple[
    ReviewGraph,
    OptionPresentationBundle,
    OptionPresentationBundle,
    list[dict[str, Any]],
]:
    """Exercise clinician view, fail-closed patient gate, human approval, and cost export."""
    g = ReviewGraph()
    g.add(Artifact("segmentation_masks", "segmentation"))
    g.add(
        Artifact(
            "implant_candidates",
            "decision_proposal",
            depends_on=["segmentation_masks"],
        )
    )
    g.add(
        Artifact(
            "approved_plan",
            "decision_approved",
            depends_on=["implant_candidates"],
        )
    )
    g.add(Artifact("report_bundle", "report", depends_on=["approved_plan"]))

    # 1. Clinician view succeeds pre-approval, preserves ordering_rule, has no weights/best.
    clin_bundle = build_option_presentation(
        result,
        candidates,
        g,
        artifact_id="implant_candidates",
        mode="clinician",
    )
    assert clin_bundle.mode == "clinician"
    assert clin_bundle.ordering_rule == result.to_dict()["ordering_rule"]
    assert clin_bundle.disclaimer == NO_BEST_DISCLAIMER
    assert clin_bundle.presented_order == tuple(result.presented)
    assert [o.candidate_id for o in clin_bundle.pareto_options] == result.pareto
    assert [o.candidate_id for o in clin_bundle.rejected_options] == list(
        result.rejected.keys()
    )
    _assert_no_weights_or_best_labels(clin_bundle.to_dict())

    # 2. Patient view and cost export MUST fail closed BEFORE clinician approval.
    assert g.can_render("implant_candidates") is False
    assert g.can_render("approved_plan") is False
    assert g.can_render("report_bundle") is False
    with pytest.raises(OptionsError):
        build_option_presentation(
            result, candidates, g, artifact_id="implant_candidates", mode="patient"
        )
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(
            clin_bundle, g, artifact_id="approved_plan"
        )

    # AI / agent identities must NEVER approve any artifact.
    g.transition("segmentation_masks", "under_review", by=reviewer)
    with pytest.raises(ReviewError):
        g.transition("segmentation_masks", "approved", by="ai")
    with pytest.raises(ReviewError):
        g.transition("segmentation_masks", "approved", by="agent-carbon")

    # Approving only upstream segmentation_masks still leaves patient view blocked.
    g.transition("segmentation_masks", "approved", by=reviewer, note="Synthetic masks checked")
    with pytest.raises(OptionsError):
        build_option_presentation(
            result, candidates, g, artifact_id="implant_candidates", mode="patient"
        )

    # 3. Approve implant_candidates -> patient view succeeds & hides rejected options.
    g.transition("implant_candidates", "under_review", by=reviewer)
    g.transition(
        "implant_candidates",
        "approved",
        by=reviewer,
        note="Synthetic Pareto options reviewed",
    )
    assert g.can_render("implant_candidates") is True

    patient_bundle = build_option_presentation(
        result,
        candidates,
        g,
        artifact_id="implant_candidates",
        mode="patient",
    )
    assert patient_bundle.mode == "patient"
    assert patient_bundle.ordering_rule == clin_bundle.ordering_rule
    assert patient_bundle.rejected_options == ()
    assert patient_bundle.presented_order == tuple(result.presented)
    assert all(
        opt.review_status == "approved"
        for opt in patient_bundle.pareto_options + patient_bundle.dominated_options
    )
    _assert_no_weights_or_best_labels(patient_bundle.to_dict())

    # Cost export remains blocked until approved_plan is also approved.
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(
            patient_bundle, g, artifact_id="approved_plan"
        )

    g.transition("approved_plan", "under_review", by=reviewer)
    g.transition("approved_plan", "approved", by=reviewer, note="Synthetic plan approved")
    g.transition("report_bundle", "under_review", by=reviewer)
    g.transition("report_bundle", "approved", by=reviewer, note="Synthetic report approved")
    assert g.can_render("approved_plan") is True
    assert g.can_render("report_bundle") is True

    exported = export_approved_options_for_cost(
        patient_bundle, g, artifact_id="approved_plan"
    )
    assert [e["id"] for e in exported] == result.presented
    return g, clin_bundle, patient_bundle, exported


def _price_and_present_exported_options(
    exported: list[dict[str, Any]],
    cand_by_id: dict[str, Candidate],
    cost_inputs: CostInputs,
    validated_price_catalog: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Price exported options with ``ivn.cost`` and cross-check against planner estimates."""
    priced: list[dict[str, Any]] = []
    for entry in exported:
        cid = entry["id"]
        cand = cand_by_id[cid]
        ref = entry["plan"]["catalog_ref"]
        graft_type = entry["plan"]["graft_type"]
        items = [ref, *cost_inputs.base_items, *cost_inputs.graft_items_by_type.get(graft_type, ())]
        pricing_input = {**entry, "items": items}
        priced_entry = price_option(pricing_input, validated_price_catalog)
        assert priced_entry["total_vnd"] == cand.metrics["estimated_cost_vnd"]
        assert priced_entry["has_uncertain_components"] == bool(
            cand.metrics["cost_has_uncertain_components"]
        )
        priced.append(priced_entry)

    presented = cost_present_options(priced, budget_vnd=SYNTH_BUDGET_VND)
    assert len(presented) == len(priced)
    return priced, presented


def _ingest_synthetic_case(
    cases_root: Path,
    case_id: str,
    dicom_src_dir: Path,
    original_src_name_label: str,
) -> tuple[Path, dict[str, Any], Volume]:
    """Create CaseStore directory, verify consent gate & salted hash, and load CBCT Volume."""
    case_dir = create_case(cases_root, case_id)

    # Purpose gate fails closed before consent_and_rights.json exists.
    with pytest.raises(CaseError):
        assert_purpose(case_dir, "internal_dev")
    (case_dir / "consent_and_rights.json").write_text(
        json.dumps(
            {
                "case_id": case_id,
                "data_kind": "SYNTHETIC_PHANTOM",
                "purposes_allowed": ["internal_dev", "synthetic_e2e"],
                "revoked": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    assert_purpose(case_dir, "internal_dev")
    assert_purpose(case_dir, "synthetic_e2e")

    salt_path = case_dir / CASE_SALT_FILENAME
    assert salt_path.is_file()
    salt_hex = salt_path.read_text(encoding="utf-8").strip()
    assert len(salt_hex) == 64

    rec = register_source(case_dir, "cbct_dicom", dicom_src_dir)
    verify_integrity(case_dir)

    expected_name_hmac = compute_original_name_hash(case_dir, dicom_src_dir.name)
    assert rec["original_name_sha256"] == expected_name_hmac
    unsalted = hashlib.sha256(dicom_src_dir.name.encode("utf-8")).hexdigest()
    assert rec["original_name_sha256"] != unsalted

    manifest_text = (case_dir / "raw" / "manifest.json").read_text(encoding="utf-8")
    audit_text = (case_dir / "audit.log").read_text(encoding="utf-8")
    assert salt_hex not in manifest_text
    assert salt_hex not in audit_text
    assert original_src_name_label not in manifest_text
    assert original_src_name_label not in audit_text

    vol = load_series(case_dir / rec["stored_path"])
    return case_dir, rec, vol


def _run_ekb_report_cli(
    kb_path: Path,
    tol_path: Path,
    out_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, str]], str]:
    """Run ``scripts/ekb_report.py`` via ``sys.executable`` and verify outputs."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(EKB_REPORT_SCRIPT),
            "--kb",
            str(kb_path),
            "--tolerance",
            str(tol_path),
            "--out",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"ekb_report failed ({proc.returncode}): {proc.stderr}"
    assert "BÁO CÁO ĐÁNH GIÁ DECISION ENGINE" in proc.stdout

    report_path = out_dir / "report.json"
    csv_path = out_dir / "corrections.csv"
    assert report_path.is_file()
    assert csv_path.is_file()

    report_json = json.loads(report_path.read_text(encoding="utf-8"))
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    return report_json, csv_rows, proc.stdout


# ---------------------------------------------------------------------------
# PDF binary stream / ToUnicode decoder + numeric grounding verification
# ---------------------------------------------------------------------------

def _parse_tounicode_cmap(cmap_bytes: bytes) -> dict[int, str]:
    text = cmap_bytes.decode("latin1")
    mapping: dict[int, str] = {}
    for bm in re.finditer(r"beginbfrange\s*(.*?)\s*endbfrange", text, re.S):
        for line in bm.group(1).splitlines():
            m_arr = re.match(
                r"\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*\[(.*)\]\s*$", line
            )
            if m_arr:
                start = int(m_arr.group(1), 16)
                for off, hv in enumerate(re.findall(r"<([0-9a-fA-F]+)>", m_arr.group(3))):
                    mapping[start + off] = "".join(
                        chr(int(hv[i : i + 4], 16)) for i in range(0, len(hv), 4)
                    )
                continue
            m_rng = re.match(
                r"\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*$",
                line,
            )
            if m_rng:
                start = int(m_rng.group(1), 16)
                end = int(m_rng.group(2), 16)
                dst = int(m_rng.group(3), 16)
                for off in range(end - start + 1):
                    mapping[start + off] = chr(dst + off)
    for bm in re.finditer(r"beginbfchar\s*(.*?)\s*endbfchar", text, re.S):
        for m_ch in re.finditer(r"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>", bm.group(1)):
            hv = m_ch.group(2)
            mapping[int(m_ch.group(1), 16)] = "".join(
                chr(int(hv[i : i + 4], 16)) for i in range(0, len(hv), 4)
            )
    return mapping


def _read_pdf_literal_string(stream_bytes: bytes, start_idx: int) -> tuple[bytes, int]:
    """Read PDF literal string starting at '(' (start_idx) handling escapes & nesting."""
    assert stream_bytes[start_idx : start_idx + 1] == b"("
    out = bytearray()
    depth = 1
    i = start_idx + 1
    n = len(stream_bytes)
    simple_escapes = {
        ord("n"): 10,
        ord("r"): 13,
        ord("t"): 9,
        ord("b"): 8,
        ord("f"): 12,
        ord("("): 40,
        ord(")"): 41,
        ord("\\"): 92,
    }
    while i < n and depth > 0:
        b = stream_bytes[i]
        if b == 92:  # '\\'
            if i + 1 >= n:
                i += 1
                break
            nxt = stream_bytes[i + 1]
            if nxt in simple_escapes:
                out.append(simple_escapes[nxt])
                i += 2
            elif 48 <= nxt <= 55:  # octal \ddd
                oct_digits = []
                j = i + 1
                while j < n and len(oct_digits) < 3 and 48 <= stream_bytes[j] <= 55:
                    oct_digits.append(chr(stream_bytes[j]))
                    j += 1
                out.append(int("".join(oct_digits), 8))
                i = j
            elif nxt in (10, 13):  # escaped line continuation
                i += 2
                if nxt == 13 and i < n and stream_bytes[i] == 10:
                    i += 1
            else:
                out.append(nxt)
                i += 2
        elif b == 40:  # '('
            depth += 1
            out.append(b)
            i += 1
        elif b == 41:  # ')'
            depth -= 1
            if depth > 0:
                out.append(b)
            i += 1
        else:
            out.append(b)
            i += 1
    return bytes(out), i


def _extract_pdf_text_lines_from_bytes(pdf_bytes: bytes) -> tuple[list[str], int]:
    """Decode every BT..ET text run directly from matplotlib Type 42 PDF streams."""
    objs = parse_pdf_objects(pdf_bytes)

    pages = sorted(
        (oid, body)
        for oid, body in objs.items()
        if b"/Type /Page" in body and b"/Contents" in body
    )
    lines: list[str] = []
    tf_re = re.compile(rb"\s*/(F\d+)\s+[\d.]+\s+Tf\b")

    for _, body in pages:
        res_m = re.search(rb"/Resources\s+(\d+)\s+0\s+R", body)
        res_body = objs[int(res_m.group(1))] if res_m else body
        font_dict_m = re.search(rb"/Font\s+(\d+)\s+0\s+R", res_body)
        font_body = objs[int(font_dict_m.group(1))] if font_dict_m else res_body
        font_cmaps: dict[str, dict[int, str]] = {}
        for fm_m in re.finditer(rb"/(F\d+)\s+(\d+)\s+0\s+R", font_body):
            tu_m = re.search(rb"/ToUnicode\s+(\d+)\s+0\s+R", objs[int(fm_m.group(2))])
            if tu_m:
                font_cmaps[fm_m.group(1).decode("ascii")] = _parse_tounicode_cmap(
                    extract_pdf_stream(objs, int(tu_m.group(1)))
                )

        cont_m = re.search(rb"/Contents\s+(\d+)\s+0\s+R", body)
        stream_bytes = extract_pdf_stream(objs, int(cont_m.group(1)))

        for bt in re.finditer(rb"\bBT\b(.*?)\bET\b", stream_bytes, re.S):
            block = bt.group(1)
            cur_font: str | None = None
            buf: list[str] = []
            pos = 0
            n_blk = len(block)
            while pos < n_blk:
                m_tf = tf_re.match(block, pos)
                if m_tf:
                    cur_font = m_tf.group(1).decode("ascii")
                    pos = m_tf.end()
                    continue
                if block[pos] == 40 and cur_font in font_cmaps:  # '('
                    raw_bs, next_pos = _read_pdf_literal_string(block, pos)
                    cmap = font_cmaps[cur_font]
                    if len(raw_bs) % 2 == 0:
                        for j in range(0, len(raw_bs), 2):
                            code = (raw_bs[j] << 8) | raw_bs[j + 1]
                            buf.append(cmap.get(code, "?"))
                    else:
                        for b_val in raw_bs:
                            buf.append(cmap.get(b_val, chr(b_val)))
                    pos = next_pos
                    continue
                pos += 1
            if buf:
                lines.append("".join(buf))
    return lines, len(pages)


def _collect_json_numbers_and_strings(
    obj: Any,
) -> tuple[list[float], set[str]]:
    """Collect every numeric value and verbatim string value from the source JSON."""
    nums: list[float] = []
    strs: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            nums.append(float(x))
        elif isinstance(x, str):
            s = x.strip()
            if s:
                strs.add(s)
        elif isinstance(x, dict):
            for k, v in x.items():
                strs.add(str(k))
                walk(v)
        elif isinstance(x, (list, tuple)):
            for item in x:
                walk(item)

    walk(obj)
    return nums, strs


def _number_matches_source_json(
    token: str,
    json_nums: list[float],
    *,
    is_vnd_grouped: bool = False,
) -> bool:
    """Return True if a rendered numeric token matches a numeric value in source JSON."""
    if is_vnd_grouped or re.fullmatch(r"-?\d{1,3}(?:\.\d{3}){2,}", token):
        val = float(token.replace(".", ""))
    else:
        val = float(token)
    for src in json_nums:
        if abs(val - src) <= 5e-7:
            return True
        if abs(val - round(src, 2)) <= 1e-9:
            return True
        if abs(val - round(src, 6)) <= 1e-9:
            return True
        # K14: khoảng cách an toàn hiển thị cắt xuống (floor) / góc cắt lên (ceil) 2 chữ số: vẫn là số suy ra
        # trực tiếp từ giá trị nguồn, không phải số bịa.
        if abs(val - math.floor(src * 100 + 1e-9) / 100) <= 1e-9 or abs(val - math.ceil(src * 100 - 1e-9) / 100) <= 1e-9:
            return True
    return False


def _strip_allowed_non_data_tokens(
    text: str,
    json_strs: set[str],
    page_count: int,
) -> str:
    """Remove fixed PDF template labels/page footers and verbatim JSON string IDs/timestamps."""
    if text in _FIXED_PDF_TEXTS_ALLOWLIST:
        return ""
    for p in range(1, page_count + 1):
        if text == f"Trang {p}/{page_count}":
            return ""
    cleaned = text
    # Strip fixed section headers even if wrapped across lines in narrow contexts.
    for hdr in _FIXED_PDF_TEXTS_ALLOWLIST:
        cleaned = cleaned.replace(hdr, " ")
    # Strip Pareto front tier labels ("Tầng 1:", "Tầng 2:", ...) generated by _format_fronts.
    cleaned = re.sub(r"\bTầng \d+:", " ", cleaned)
    # Remove unit tokens 'mm3' / 'cm3' (whose '3' is a unit exponent, not a numeric datum).
    cleaned = re.sub(r"\b(?:mm3|cm3)\b", " ", cleaned)
    # Remove known verbatim identifier/timestamp strings sourced directly from case_data.
    for s in sorted(json_strs, key=len, reverse=True):
        if any(ch.isdigit() for ch in s):
            cleaned = cleaned.replace(s, " ")
    # Also strip footer banner carrying case_id.
    cleaned = re.sub(r"DIBIX Studio \| [^|]* \| Không dùng điều trị thật", " ", cleaned)
    return cleaned


def _check_text_numbers_against_json(
    text: str,
    json_nums: list[float],
    json_strs: set[str],
    page_count: int,
    *,
    source_label: str,
) -> None:
    """Assert every data number in ``text`` matches a numeric value in source JSON."""
    stripped = _strip_allowed_non_data_tokens(text, json_strs, page_count)
    for m in _NUMERIC_TOKEN_RE.finditer(stripped):
        tok = m.group(1)
        trailing = stripped[m.end() :]
        is_vnd = bool(re.match(r"^\s*(?:VND|đ)\b", trailing))
        assert _number_matches_source_json(tok, json_nums, is_vnd_grouped=is_vnd), (
            f"Ungrounded number {tok!r} in {source_label} {text!r}"
        )


def _assert_pdf_numbers_grounded_in_json(
    pdf_path: Path,
    captured_texts: list[str],
    case_data: dict[str, Any],
    *,
    expected_present_tokens: Sequence[str] = (),
) -> None:
    """Assert binary PDF validity AND that every number in draw calls + PDF streams is in JSON."""
    assert pdf_path.is_file()
    raw = pdf_path.read_bytes()
    assert len(raw) > 2048
    assert raw.startswith(b"%PDF-")
    assert raw.rstrip(b"\r\n").endswith(b"%%EOF")
    assert b"DejaVuSans" in raw
    assert b"/FontDescriptor" in raw
    assert b"/FontFile2" in raw

    decoded_lines, page_count = _extract_pdf_text_lines_from_bytes(raw)
    assert page_count >= 1
    assert len(decoded_lines) > 0
    assert len(captured_texts) > 0

    # Verify decoded binary PDF streams match the captured matplotlib Text draw calls.
    decoded_joined = "".join(re.sub(r"\s+", "", ln) for ln in decoded_lines)
    captured_joined = "".join(re.sub(r"\s+", "", txt) for txt in captured_texts)
    assert decoded_joined == captured_joined

    decoded_full_text = "\n".join(decoded_lines)
    for expected_tok in expected_present_tokens:
        assert expected_tok in decoded_full_text, (
            f"Expected grounded token {expected_tok!r} missing from rendered PDF text"
        )

    json_nums, json_strs = _collect_json_numbers_and_strings(case_data)

    # 1. Check every captured matplotlib Text draw call.
    for txt in captured_texts:
        _check_text_numbers_against_json(
            txt, json_nums, json_strs, page_count, source_label="matplotlib draw call"
        )

    # 2. Check decoded PDF text stream lines (handling long IDs wrapped across table cell lines).
    for ln in decoded_lines:
        if ln in _FIXED_PDF_TEXTS_ALLOWLIST or re.fullmatch(r"Trang \d+/\d+", ln):
            continue
        # If line is a wrapped fragment of a long (>12 char) verbatim ID from case_data, skip fragment check.
        ln_compact = re.sub(r"\s+", "", ln)
        if len(ln_compact) >= 4 and any(
            len(re.sub(r"\s+", "", s)) > 12 and ln_compact in re.sub(r"\s+", "", s)
            for s in json_strs
            if any(ch.isdigit() for ch in s)
        ):
            continue
        _check_text_numbers_against_json(
            ln, json_nums, json_strs, page_count, source_label="decoded PDF stream line"
        )


def _generate_pdf_with_draw_capture(
    case_json_path: Path,
    pdf_path: Path,
    *,
    require_approved: bool,
    narrative_text: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, list[str]]:
    """Run ``generate_report_pdf_from_file`` while capturing all matplotlib Text draw calls."""
    from matplotlib.backends.backend_pdf import PdfPages

    captured_texts: list[str] = []
    orig_savefig = PdfPages.savefig

    def _spy_savefig(self_pdf: PdfPages, figure=None, *args: Any, **kwargs: Any) -> Any:
        if figure is not None:
            for ax in figure.axes:
                for text_obj in ax.texts:
                    captured_texts.append(text_obj.get_text())
        return orig_savefig(self_pdf, figure, *args, **kwargs)

    monkeypatch.setattr(PdfPages, "savefig", _spy_savefig)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = generate_report_pdf_from_file(
            case_json_path,
            pdf_path,
            require_approved=require_approved,
            narrative_text=narrative_text,
        )
    font_warnings = [
        str(w.message)
        for w in caught
        if "glyph" in str(w.message).lower() or "font" in str(w.message).lower()
    ]
    assert font_warnings == [], f"Unexpected font warnings: {font_warnings}"
    return out, captured_texts


def _build_e2e_case_json(
    *,
    case_id: str,
    site_fdi: int,
    vol: Volume,
    manifest_sha256: str,
    selected_cand: Candidate,
    approved_plan: ImplantPlan,
    decision_cfg: DecisionConfig,
    decision_res: DecisionResult,
    exported_options: list[dict[str, Any]],
    priced_options: list[dict[str, Any]],
    presented_cost_options: list[dict[str, Any]],
    selected_priced: dict[str, Any],
    selected_presented_cost: dict[str, Any],
    measurements: list[dict[str, Any]],
    width_before: list[dict[str, Any]],
    width_after_target: list[dict[str, Any]],
    aug_info: dict[str, Any],
    graft_type: str,
    review_graph: ReviewGraph,
    bone_quality_note: str,
    kb_summary_note: str,
    reviewer: str,
    price_catalog_version: str,
) -> dict[str, Any]:
    """Assemble schema-valid case JSON strictly from verified E2E pipeline outputs."""
    priced_by_id = {p["id"]: p for p in presented_cost_options}
    priced_raw_by_id = {p["id"]: p for p in priced_options}

    schema_options: list[dict[str, Any]] = []
    for exp in exported_options:
        cid = exp["id"]
        schema_options.append({
            "id": cid,
            "review_status": "approved",
            "approved": True,
            "plan": exp["plan"],
            "metrics": exp["metrics"],
            "items": [
                c["item"]
                for c in priced_raw_by_id[cid]["components"]
                if c["item"] != "bone_graft_per_0_5cc"
            ],
            "graft_volume_cm3": exp["graft_volume_cm3"],
            "cost_summary": priced_by_id[cid],
        })

    artifacts = [
        {
            "id": art.id,
            "kind": art.kind,
            "version": art.version,
            "state": art.state,
            "depends_on": list(art.depends_on),
        }
        for art in review_graph.a.values()
    ]

    return {
        "schema_version": "1.0.0",
        "case_id": case_id,
        "created_at": SYNTH_CREATED_AT,
        "updated_at": SYNTH_APPROVED_AT,
        "data_kind": "SYNTHETIC_PHANTOM",
        "site_fdi": site_fdi,
        "units": {
            "length": "mm",
            "volume": "mm3",
            "angle": "deg",
            "currency": "VND",
        },
        "coordinate_frame": "CBCT_LPS",
        "review_status": "approved",
        "source": {
            "cbct": vol.series_uid,
            "manifest_sha256": manifest_sha256,
        },
        "qc": {
            "input_ok": True,
            "registration_ok": None,
            "risk_structures_reviewed": True,
            "registration_tre_mm": None,
            "mesh_qc_ok": None,
        },
        "volume": {
            "spacing_mm": [float(s) for s in vol.spacing],
            "shape_kji": [int(d) for d in vol.data.shape],
            "n_slices": int(vol.provenance["n_slices"]),
            "frame": str(vol.provenance["frame"]),
            "sorted_by": str(vol.provenance["sorted_by"]),
            "gray_values": str(vol.provenance["gray_values"]),
        },
        "config": {
            "min_wall_mm": SYNTH_MIN_WALL_MM,
            "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
            "config_source": "synthetic-e2e-test-config",
            "approved_by": reviewer,
        },
        "measurements": measurements,
        "width_before": width_before,
        "width_after_target": width_after_target,
        "implant": {
            "review_status": "approved",
            "catalog_ref": approved_plan.catalog_ref,
            "implant_kind": approved_plan.implant_kind,
            "diameter_mm": approved_plan.diameter_mm,
            "length_mm": approved_plan.length_mm,
            "platform_lps": list(approved_plan.platform_lps),
            "apex_lps": list(approved_plan.apex_lps),
            "axis_lps": list(approved_plan.axis_lps),
            "graft_type": approved_plan.graft_type,
            "graft_volume_mm3": approved_plan.graft_volume_mm3,
        },
        "augmentation": {
            "review_status": "approved",
            "clinician_indicated": True,
            "type": graft_type,
            "target_bone_version": f"{case_id}-target-v1",
            "planned_volume_mm3": float(aug_info["planned_volume_mm3"]),
            "planned_volume_cm3": float(aug_info["planned_volume_cm3"]),
            "discretization_uncertainty_mm3": float(aug_info["discretization_uncertainty_mm3"]),
            "voxel_count": int(aug_info["voxel_count"]),
            "voxel_volume_mm3": float(aug_info["voxel_volume_mm3"]),
            "target_removes_existing_bone_voxels": int(
                aug_info["target_removes_existing_bone_voxels"]
            ),
            "not_a_biological_prediction": True,
            "note": str(aug_info["note"]),
        },
        "bone_quality": {
            "review_status": "approved",
            "indicators": {
                "morphology_assessable": True,
                "quantitative_density_validated": False,
                "primary_stability_claimed_from_image": False,
            },
            "cortical": "Vỏ xương liên tục theo quan sát lát cắt ngang tổng hợp.",
            "trabecular": "Mạng bè xương quan sát rõ trên dữ liệu phantom tổng hợp.",
            "defect": bone_quality_note,
            "note": (
                f"Đánh giá định tính giả lập bởi chuyên gia ({FIXED_INDICATORS['quantitative_density_status']})."
            ),
            "evaluated_by": reviewer,
            "evaluated_at": SYNTH_APPROVED_AT,
        },
        "options": schema_options,
        "decision": {
            "review_status": "approved",
            "engine_version": decision_res.engine_version,
            "config_version": decision_cfg.version,
            "config_approved_by": decision_cfg.approved_by,
            "ordering_rule": decision_res.to_dict()["ordering_rule"],
            "objectives": list(decision_res.objectives),
            "rejected": dict(decision_res.rejected),
            "fronts": [list(f) for f in decision_res.fronts],
            "dominated_by": dict(decision_res.dominated_by),
            "presented": list(decision_res.presented),
            "selected_option_id": selected_cand.id,
            "selected_by": reviewer,
        },
        "cost": {
            "review_status": "approved",
            "currency": "VND",
            "catalog_version": price_catalog_version,
            "option_id": selected_cand.id,
            "approved": True,
            "components": list(selected_priced["components"]),
            "total_vnd": int(selected_priced["total_vnd"]),
            "has_uncertain_components": bool(selected_priced["has_uncertain_components"]),
            "budget_vnd": SYNTH_BUDGET_VND,
            "within_budget": selected_presented_cost["within_budget"],
            "options": list(presented_cost_options),
        },
        "clinician_approval": {
            "status": "approved",
            "approved_by": reviewer,
            "approved_at": SYNTH_APPROVED_AT,
            "note": "Đã rà soát đầy đủ cấu trúc giải phẫu và lưu Expert Knowledge Base.",
        },
        "price_catalog_version": price_catalog_version,
        "report_id": f"RPT-{case_id}",
        "artifacts": artifacts,
        "notes": kb_summary_note,
    }


def _write_synthetic_tolerance_json(path: Path, *, reviewer: str) -> Path:
    path.write_text(
        json.dumps(
            {
                "position_mm": 0.5,
                "angle_deg": 3.0,
                "diameter_mm": 0.0,
                "length_mm": 0.0,
                "approved_by": reviewer,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _export_and_verify_case_pdf(
    *,
    case_dir: Path,
    case_json_filename: str,
    pdf_filename: str,
    case_data: dict[str, Any],
    expected_present_tokens: Sequence[str],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Validate case.json, check fail-closed draft & report_guard, generate PDF, and verify grounding."""
    draft_case = {
        **case_data,
        "review_status": "draft_ai",
        "clinician_approval": {**case_data["clinician_approval"], "status": "draft_ai"},
        "cost": {
            **case_data["cost"],
            "review_status": "draft_ai",
            "approved": False,
            "options": [],
        },
        "options": [
            {
                **opt,
                "review_status": "draft_ai",
                "approved": False,
                **({"cost_summary": None} if "cost_summary" in opt else {}),
            }
            for opt in case_data["options"]
        ],
    }
    draft_json_path = case_dir / "exports" / f"draft_{case_json_filename}"
    draft_json_path.write_text(
        json.dumps(draft_case, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    blocked_pdf = case_dir / "exports" / f"blocked_{pdf_filename}"
    with pytest.raises(ReportPDFError, match="require_approved"):
        generate_report_pdf_from_file(draft_json_path, blocked_pdf, require_approved=True)
    assert not blocked_pdf.exists()

    case_json_path = case_dir / "exports" / case_json_filename
    case_json_path.write_text(
        json.dumps(case_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    validated = validate_case_file(case_json_path)

    expl = explain_case(validated, audience="patient", require_approved_for_patient=True)
    assert expl.used_fallback is False
    assert guard_check_text(expl.text, validated) == []

    # Verify report_guard blocks hallucinated numbers & HU/D1-D4 claims in narrative.
    bad_expl = explain_case(
        validated,
        llm_fn=lambda _p: "Khoảng cách 99.99 mm an toàn tuyệt đối, mật độ 750 HU.",
        audience="patient",
        provider_name="mock-bad-llm",
    )
    assert bad_expl.used_fallback is True
    assert "99.99" not in bad_expl.text
    assert "750" not in bad_expl.text

    pdf_path = case_dir / "exports" / pdf_filename
    out_pdf, captured_texts = _generate_pdf_with_draw_capture(
        case_json_path,
        pdf_path,
        require_approved=True,
        narrative_text=expl.text,
        monkeypatch=monkeypatch,
    )
    assert out_pdf == pdf_path
    _assert_pdf_numbers_grounded_in_json(
        pdf_path,
        captured_texts,
        validated,
        expected_present_tokens=expected_present_tokens,
    )

    # Also verify direct report_pdf guard rejects fabricated narrative numbers before PDF output.
    guarded_pdf = case_dir / "exports" / f"guarded_{pdf_filename}"
    _, guarded_texts = _generate_pdf_with_draw_capture(
        case_json_path,
        guarded_pdf,
        require_approved=True,
        narrative_text="Số đo bịa đặt 77.77 mm.",
        monkeypatch=monkeypatch,
    )
    assert "77.77" not in "\n".join(guarded_texts)
    _assert_pdf_numbers_grounded_in_json(guarded_pdf, guarded_texts, validated)
    return pdf_path


def _assert_ekb_tamper_detection(kb_path: Path, tol_path: Path, tmp_path: Path) -> None:
    """Verify hash chain detects tampered KB both via KnowledgeBase.verify and ekb_report CLI."""
    tampered_path = tmp_path / f"tampered_{kb_path.name}"
    lines = kb_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 2
    ev0 = json.loads(lines[0])
    ev0["data"]["site_fdi"] = 11 if ev0["data"]["site_fdi"] != 11 else 46
    lines[0] = json.dumps(ev0, ensure_ascii=False, separators=(",", ":"))
    tampered_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(KnowledgeError):
        KnowledgeBase(tampered_path).verify()

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONUTF8"] = "1"
    bad_out = tmp_path / "tampered_report_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(EKB_REPORT_SCRIPT),
            "--kb",
            str(tampered_path),
            "--tolerance",
            str(tol_path),
            "--out",
            str(bad_out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert proc.returncode != 0
    assert not bad_out.exists()


# ---------------------------------------------------------------------------
# E2E Test 1: R46 Mandibular Molar (IAN clearance + ridge width + GBR)
# ---------------------------------------------------------------------------

def test_e2e_r46_mandibular_molar_full_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full synthetic E2E pipeline for R46: DICOM -> CaseStore -> Planner -> Decide -> Options/Review -> EKB -> ekb_report -> PDF."""
    reviewer = _load_verified_synthetic_reviewer()
    cases_root = tmp_path / "cases"

    # 1. Generate synthetic R46 CBCT DICOM + ingest via CaseStore.
    r46_src = tmp_path / "Nguyen_Van_A_R46_CBCT"
    P.write_phantom(r46_src, noise_sd=0.0, seed=46)
    r46_case_dir, r46_rec, vol_r46 = _ingest_synthetic_case(
        cases_root, "IVN-SYNTH-R46-001", r46_src, "Nguyen_Van_A"
    )

    x, y, z = P.voxel_world(vol_r46.affine, vol_r46.data.shape)
    bone_lm = LabelMap.from_volume(P.bone_fn(x, y, z), vol_r46)
    canal_lm = LabelMap.from_volume(P.canal_fn(x, y, z), vol_r46)
    roots = (
        (
            ((x ** 2) + ((y - 7.0) ** 2) <= 2.0 ** 2)
            | ((x ** 2) + ((y + 7.0) ** 2) <= 2.0 ** 2)
        )
        & (z >= -35.0)
        & (z <= P.CREST_Z)
    )
    roots_lm = LabelMap.from_volume(roots, vol_r46)

    occ_r46 = rasterize_occupancy(P.graft_region_fn, vol_r46, P.GRAFT_BBOX, supersample=5)
    target_occ = np.maximum(bone_lm.data.astype(np.float32), occ_r46)
    target_occ_map = OccupancyMap(target_occ, vol_r46.affine.copy())
    aug_mask_r46, aug_info_r46 = planned_augmentation(
        target_occ, bone_lm, vol_r46, target_affine=vol_r46.affine.copy()
    )
    eff_bone_arr = bone_lm.data.copy()
    eff_bone_arr[aug_mask_r46.bbox_slices] |= aug_mask_r46.data
    eff_bone_lm = LabelMap(eff_bone_arr, bone_lm.affine)

    # 2. Plan candidates deterministically (R46: IAN clearance + ridge width + GBR).
    catalog = load_catalog(SYNTHETIC_CATALOG_PATH)
    price_catalog_raw = _make_synthetic_price_catalog()
    validated_price_catalog = load_price_catalog(price_catalog_raw, SYNTH_TODAY_ISO)
    cost_inputs = _make_cost_inputs(price_catalog_raw)

    prosthetic_r46 = ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=(0.0, 0.0, P.CREST_Z),
        ideal_axis_lps=(0.0, 0.0, -1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
        prosthetic_space_mm=9.5,
    )
    gbr_scenario = GraftScenario(
        graft_type="gbr",
        indicated_by=reviewer,
        target_bone=target_occ_map,
        scenario_note="Synthetic GBR widening crest from 4.0 mm to 7.0 mm",
    )
    planner_input = PlannerInput(
        case_ref="IVN-SYNTH-R46-001",
        volume=vol_r46,
        masks=AnatomyMasks(
            bone=bone_lm,
            mandibular_canal=canal_lm,
            adjacent_roots=roots_lm,
        ),
        prosthetic=prosthetic_r46,
        catalog=catalog,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=SearchGridConfig(
                apical_offsets_mm=(0.0, 4.0),
                buccolingual_offsets_mm=(0.0,),
                mesiodistal_offsets_mm=(0.0,),
                tilt_angles_deg=(0.0, 10.0),
                tilt_azimuths_deg=(0.0,),
                max_candidates=200,
                catalog_subset_refs=(
                    "SYNTH-3.0x10.0",
                    "SYNTH-4.0x10.0",
                    "SYNTH-4.0x11.5",
                    "SYNTH-5.0x10.0",
                ),
            ),
            measurement=_make_measurement_cfg(),
            cost_inputs=cost_inputs,
        ),
        graft_scenarios=(gbr_scenario,),
    )

    diag_out = plan_with_diagnostics(planner_input)
    evaluated_plans = plan_candidates(planner_input)
    assert len(evaluated_plans) == 32  # 2 scenarios x 4 implants x 2 apical x 2 tilts
    assert [c.id for c in diag_out.candidates] == [c.id for c in evaluated_plans]
    for c in evaluated_plans:
        assert set(c.metrics.keys()) == set(CANONICAL_METRIC_NAMES)
        assert c.metrics["clearance_sinus_mm"] is None
        assert c.metrics["residual_bone_height_mm"] is None

    # Verify determinism across repeated planner runs.
    evaluated_plans_2 = plan_candidates(planner_input)
    assert [c.to_dict() for c in evaluated_plans] == [
        c.to_dict() for c in evaluated_plans_2
    ]

    # 3. Map planner outputs into Candidate (zero re-measurement) & run decide().
    decision_candidates = _planner_outputs_to_decision_candidates(evaluated_plans)
    cand_by_id = {c.id: c for c in decision_candidates}

    decision_cfg = DecisionConfig(
        version="SYNTH-R46-DEC-1",
        approved_by=reviewer,
        constraints=(
            Constraint(
                "C-CANAL-CLR",
                "clearance_canal_effective_mm",
                ">=",
                SYNTH_MIN_CANAL_CLR_EFF_MM,
                source="synthetic-e2e-test",
            ),
            Constraint(
                "C-CANAL-COL",
                "collision_canal",
                "==",
                False,
                source="synthetic-e2e-test",
            ),
            Constraint(
                "C-ROOT-COL",
                "collision_root",
                "==",
                False,
                source="synthetic-e2e-test",
            ),
            Constraint(
                "C-WALL-EFF",
                "min_bone_wall_effective_mm",
                ">=",
                SYNTH_MIN_WALL_EFF_MM,
                source="synthetic-e2e-test",
            ),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-e2e-test"),
        ),
        objectives=(
            Objective("estimated_cost_vnd", "min"),
            Objective("intervention_level", "min"),
            Objective("max_width_deficit_mm", "min"),
            Objective("prosthetic_angle_deg", "min"),
        ),
    )

    res_r46 = decide(decision_candidates, decision_cfg)
    assert not res_r46.no_feasible
    assert len(res_r46.pareto) >= 2
    assert len(res_r46.fronts) >= 2  # both Pareto and dominated fronts present
    assert len(res_r46.rejected) >= 1  # apical=4.0 canal collisions + thin un-grafted walls

    # Verify the GBR SYNTH-3.0x10.0 ideal pose is feasible & on Pareto front,
    # and SYNTH-4.0x10.0 GBR is feasible (dominated on cost by narrower 3.0x10.0).
    gbr_3x10_id = "SYNTH-3.0x10.0__p0000__gbr_0"
    gbr_4x10_id = "SYNTH-4.0x10.0__p0000__gbr_0"
    assert gbr_3x10_id in res_r46.pareto
    assert gbr_4x10_id in res_r46.presented
    selected_cand = cand_by_id[gbr_3x10_id]
    # K7 (Lead duyệt phương án A, 2026-12-09): cận dưới bảo thủ => một chiều GT − (‖spacing‖+s_c) − 0.4 ≤ v ≤ GT + 1e-9.
    _k7_b = conservative_clearance_bound_mm(Implant(**P.IMPLANT), vol_r46.spacing, 0.1)
    assert (
        P.GT_CLEARANCE_MM - _k7_b - 0.4
        <= selected_cand.metrics["clearance_canal_mm"]
        <= P.GT_CLEARANCE_MM + 1e-9
    )
    assert selected_cand.metrics["planned_graft_volume_mm3"] == pytest.approx(
        P.GT_AUG_MM3, rel=0.05
    )
    assert selected_cand.metrics["min_bone_wall_mm"] == pytest.approx(2.0, abs=0.35)

    # 4. Options presentation + ReviewGraph gating + cost presentation.
    review_graph, _clin_bundle, _pat_bundle, exported = _build_review_graph_and_present_options(
        res_r46, decision_candidates, reviewer=reviewer
    )
    priced, presented_cost = _price_and_present_exported_options(
        exported, cand_by_id, cost_inputs, validated_price_catalog
    )
    selected_priced = next(p for p in priced if p["id"] == gbr_3x10_id)
    selected_presented_cost = next(p for p in presented_cost if p["id"] == gbr_3x10_id)

    # 5. Persist simulated clinician review into KnowledgeBase linked to case_dir.
    expected_kb_path = case_knowledge_base_path(r46_case_dir)
    kb = KnowledgeBase.for_case(r46_case_dir)
    assert kb.path == expected_kb_path

    rid = kb.record_proposal(
        case_ref="IVN-SYNTH-R46-001",
        site_fdi=46,
        candidates=decision_candidates,
        result=res_r46,
        config=decision_cfg,
    )
    # Flag a dominated/less preferred feasible candidate if available or keep empty.
    rev_out = kb.record_review(
        rid,
        reviewer=reviewer,
        verdict="accepted",
        base_candidate_id=gbr_3x10_id,
        approved_plan=selected_cand.plan,
        reasons={},
        flagged_violation_ids=[],
        planning_minutes=10.0,
        baseline_minutes=40.0,
    )
    assert rev_out["changed"] == []
    kb.record_followup(
        rid,
        by=reviewer,
        date=SYNTH_FOLLOWUP_DATE,
        outcome={"status": "synthetic_ok", "stability_note": "synthetic_followup_recorded"},
    )
    n_events, last_hash = kb.verify()
    assert n_events == 3
    assert last_hash is not None and len(last_hash) == 64

    # 6. Run scripts/ekb_report.py via subprocess against the case KB.
    tol_path = _write_synthetic_tolerance_json(
        tmp_path / "r46_tolerance.json", reviewer=reviewer
    )
    ekb_out_dir = r46_case_dir / "exports" / "ekb_report"
    report_json, csv_rows, _stdout = _run_ekb_report_cli(
        expected_kb_path, tol_path, ekb_out_dir
    )
    assert report_json["n_proposals"] == 1
    assert report_json["n_reviewed"] == 1
    assert report_json["kb_records_verified"] == 3
    assert report_json["last_hash"] == last_hash
    assert report_json["tolerance_approved_by"] == reviewer
    assert report_json["acceptance"]["accepted"]["rate"] == 1.0
    assert report_json["agreement"]["top3"]["rate"] == 1.0
    assert report_json["planning_time"]["median_ratio"] == pytest.approx(0.25, abs=1e-9)
    assert len(csv_rows) == 1
    assert csv_rows[0]["case_ref"] == "IVN-SYNTH-R46-001"
    assert csv_rows[0]["site_fdi"] == "46"
    assert csv_rows[0]["verdict"] == "accepted"

    _assert_ekb_tamper_detection(expected_kb_path, tol_path, tmp_path)

    # 7. Build schema-valid case JSON -> explain_case -> report_pdf + numeric grounding check.
    selected_imp = Implant(
        entry_lps=selected_cand.plan.platform_lps,
        apex_lps=selected_cand.plan.apex_lps,
        diameter_mm=selected_cand.plan.diameter_mm,
        catalog_ref=selected_cand.plan.catalog_ref,
    )
    depths = [float(i) for i in range(int(selected_cand.plan.length_mm) + 1)]
    prof_before = width_profile(
        bone_lm, vol_r46, selected_imp, prosthetic_r46.buccolingual_dir_lps, depths
    )
    prof_after = width_profile(
        eff_bone_lm, vol_r46, selected_imp, prosthetic_r46.buccolingual_dir_lps, depths
    )
    width_before = width_deficit(prof_before, selected_cand.plan.diameter_mm, SYNTH_MIN_WALL_MM)
    width_after = width_deficit(prof_after, selected_cand.plan.diameter_mm, SYNTH_MIN_WALL_MM)

    measurements_r46 = [
        {
            "id": "m-r46-canal",
            "type": "clearance_mandibular_canal",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": selected_cand.metrics["clearance_canal_mm"],
            "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
            "value_after_budget_mm": selected_cand.metrics["clearance_canal_effective_mm"],
            "discretization_mm": selected_cand.metrics["discretization_uncertainty_mm"],
            "collision": selected_cand.metrics["collision_canal"],
        },
        {
            "id": "m-r46-roots",
            "type": "clearance_adjacent_root",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": selected_cand.metrics["clearance_root_mm"],
            "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
            "value_after_budget_mm": selected_cand.metrics["clearance_root_effective_mm"],
            "discretization_mm": selected_cand.metrics["discretization_uncertainty_mm"],
            "collision": selected_cand.metrics["collision_root"],
        },
        {
            "id": "m-r46-width",
            "type": "ridge_width",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": selected_cand.metrics["min_ridge_width_mm"],
        },
        {
            "id": "m-r46-min-wall",
            "type": "min_bone_wall",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": selected_cand.metrics["min_bone_wall_mm"],
            "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
            "value_after_budget_mm": selected_cand.metrics["min_bone_wall_effective_mm"],
        },
    ]

    case_data = _build_e2e_case_json(
        case_id="IVN-SYNTH-R46-001",
        site_fdi=46,
        vol=vol_r46,
        manifest_sha256=str(r46_rec["sha256"]),
        selected_cand=selected_cand,
        approved_plan=selected_cand.plan,
        decision_cfg=decision_cfg,
        decision_res=res_r46,
        exported_options=exported,
        priced_options=priced,
        presented_cost_options=presented_cost,
        selected_priced=selected_priced,
        selected_presented_cost=selected_presented_cost,
        measurements=measurements_r46,
        width_before=width_before,
        width_after_target=width_after,
        aug_info=aug_info_r46,
        graft_type="gbr",
        review_graph=review_graph,
        bone_quality_note="Khuyết nhẹ mặt ngoài vùng mào xương trên phantom tổng hợp R46.",
        kb_summary_note=(
            f"EKB verified events={n_events}, last_hash={last_hash}, "
            f"ekb_top3_rate={report_json['agreement']['top3']['rate']}"
        ),
        reviewer=reviewer,
        price_catalog_version=validated_price_catalog["version"],
    )

    # Validate JSON, generate guarded narrative via ivn.explain, export PDF, verify grounding.
    total_vnd_str = f"{selected_priced['total_vnd']:,}".replace(",", ".") + " VND"
    _export_and_verify_case_pdf(
        case_dir=r46_case_dir,
        case_json_filename="case_r46.json",
        pdf_filename="bao_cao_r46.pdf",
        case_data=case_data,
        expected_present_tokens=[
            "IVN-SYNTH-R46-001",
            "46",
            format_value(selected_cand.metrics["clearance_canal_mm"], "mm"),
            total_vnd_str,
            "không đo được",
        ],
        monkeypatch=monkeypatch,
    )


# ---------------------------------------------------------------------------
# E2E Test 2: R16 Maxillary Sinus (RBH + sinus clearance + bone augmentation)
# ---------------------------------------------------------------------------

def test_e2e_r16_maxillary_sinus_full_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full synthetic E2E pipeline for R16: sinus phantom -> CaseStore -> Planner -> Decide -> Options/Review -> EKB -> ekb_report -> PDF."""
    reviewer = _load_verified_synthetic_reviewer()
    cases_root = tmp_path / "cases"

    # 1. Generate synthetic R16 sinus CBCT DICOM (with 3.0 mm thickened mucosa) + ingest via CaseStore.
    r16_src = tmp_path / "Tran_Thi_B_R16_CBCT"
    meta_r16 = PS.write_sinus_phantom(
        r16_src, mucosa_thickness_mm=3.0, noise_sd=0.0, seed=16
    )
    r16_case_dir, r16_rec, vol_r16 = _ingest_synthetic_case(
        cases_root, "IVN-SYNTH-R16-001", r16_src, "Tran_Thi_B"
    )

    bone_lm = LabelMap.from_volume(meta_r16["bone_mask"], vol_r16)
    cavity_lm = LabelMap.from_volume(meta_r16["sinus_cavity_mask"], vol_r16)
    mucosa_lm = LabelMap.from_volume(meta_r16["mucosa_mask"], vol_r16)

    # Target bone simulating lateral sinus floor elevation of 5.5 mm flush with sinus walls.
    x, y, z = P.voxel_world(vol_r16.affine, vol_r16.data.shape)
    lift_box = (
        (np.abs(x) <= PS.SINUS_HALF_W_X)
        & (np.abs(y) <= 6.0)
        & (z >= PS.SINUS_FLOOR_Z)
        & (z <= PS.SINUS_FLOOR_Z + 5.5)
    )
    target_lift_lm = LabelMap.from_volume(bone_lm.data | lift_box, vol_r16)
    aug_mask_r16, aug_info_r16 = planned_augmentation(target_lift_lm, bone_lm, vol_r16)
    eff_bone_arr = bone_lm.data.copy()
    eff_bone_arr[aug_mask_r16.bbox_slices] |= aug_mask_r16.data
    eff_bone_lm = LabelMap(eff_bone_arr, bone_lm.affine)

    # 2. Plan candidates deterministically (R16: RBH + sinus clearance + sinus lift).
    base_catalog = load_catalog(SYNTHETIC_CATALOG_PATH)
    r16_catalog = [
        CatalogItem("SYNTHETIC_MFG", "SYNTH-Line", "SYNTH-4.0x3.5", 4.0, 3.5, "short", "SYNTH-RP-4.0"),
        *[
            it
            for it in base_catalog
            if it.ref in {"SYNTH-3.5x8.5", "SYNTH-4.0x8.5", "SYNTH-4.0x10.0", "SYNTH-4.0x11.5"}
        ],
    ]
    price_catalog_raw = _make_synthetic_price_catalog()
    validated_price_catalog = load_price_catalog(price_catalog_raw, SYNTH_TODAY_ISO)
    cost_inputs = _make_cost_inputs(price_catalog_raw)

    prosthetic_r16 = ProstheticTarget(
        site_fdi=16,
        ideal_platform_lps=(0.0, 0.0, 5.3),
        ideal_axis_lps=(0.0, 0.0, 1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
        prosthetic_space_mm=10.0,
    )
    sinus_scenario = GraftScenario(
        graft_type="sinus_lift_lateral",
        indicated_by=reviewer,
        target_bone=target_lift_lm,
        planned_sinus_elevation_mm=5.5,
        scenario_note="Synthetic lateral sinus floor elevation 5.5 mm",
    )
    planner_input = PlannerInput(
        case_ref="IVN-SYNTH-R16-001",
        volume=vol_r16,
        masks=AnatomyMasks(
            bone=bone_lm,
            mandibular_canal=None,
            maxillary_sinus=cavity_lm,
            sinus_mucosa=mucosa_lm,
        ),
        prosthetic=prosthetic_r16,
        catalog=r16_catalog,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=SearchGridConfig(
                apical_offsets_mm=(0.0,),
                buccolingual_offsets_mm=(0.0, 0.5),
                mesiodistal_offsets_mm=(0.0,),
                tilt_angles_deg=(0.0, 10.0),
                tilt_azimuths_deg=(0.0,),
                max_candidates=200,
            ),
            measurement=_make_measurement_cfg(),
            cost_inputs=cost_inputs,
        ),
        graft_scenarios=(sinus_scenario,),
    )

    evaluated_plans = plan_candidates(planner_input)
    assert len(evaluated_plans) == 40  # 2 scenarios x 5 implants x 4 poses
    for c in evaluated_plans:
        # Missing mandibular canal MUST remain None (never 0.0).
        assert c.metrics["clearance_canal_mm"] is None
        assert c.metrics["clearance_canal_effective_mm"] is None
        assert c.metrics["collision_canal"] is None
        # RBH MUST measure ~5.0 mm (bony floor at z=10.0, NOT ~8.0 mm air across mucosa).
        # K11h (Owner A): certified bound <= GT, or UNKNOWN (None) that never auto-passes.
        if rbh_safe_or_unknown(c.metrics["residual_bone_height_mm"], PS.GT_RBH_MM):
            assert c.metrics["residual_bone_height_mm"] < 6.0
        else:
            assert_unknown_not_auto_pass(c)

    # Verify determinism across repeated planner runs.
    evaluated_plans_2 = plan_candidates(planner_input)
    assert [c.to_dict() for c in evaluated_plans] == [
        c.to_dict() for c in evaluated_plans_2
    ]

    # 3. Map planner outputs into Candidate (zero re-measurement) & run decide().
    decision_candidates = _planner_outputs_to_decision_candidates(evaluated_plans)
    cand_by_id = {c.id: c for c in decision_candidates}

    decision_cfg = DecisionConfig(
        version="SYNTH-R16-DEC-1",
        approved_by=reviewer,
        constraints=(
            Constraint(
                "C-RBH-POS",
                "residual_bone_height_mm",
                ">",
                0.0,
                source="synthetic-e2e-test",
            ),
            Constraint(
                "C-WALL-EFF",
                "min_bone_wall_effective_mm",
                ">=",
                SYNTH_MIN_WALL_EFF_MM,
                source="synthetic-e2e-test",
            ),
            Constraint(
                "C-CONTAINMENT",
                "bone_containment_ratio",
                ">=",
                SYNTH_MIN_CONTAINMENT_RATIO,
                source="synthetic-e2e-test",
            ),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-e2e-test"),
        ),
        objectives=(
            Objective("estimated_cost_vnd", "min"),
            Objective("intervention_level", "min"),
            Objective("min_bone_wall_effective_mm", "max"),
            Objective("platform_offset_mm", "min"),
            Objective("prosthetic_angle_deg", "min"),
        ),
    )

    res_r16 = decide(decision_candidates, decision_cfg)
    if res_r16.no_feasible:
        # K11h (Owner A 10/12): RBH is UNKNOWN (no certified bound) -> the hard gate C-RBH-POS rejects
        # everything; nothing passes automatically. Options are then listed only in a REVIEW
        # configuration (no RBH constraint, version says so): each needs clinician confirmation.
        assert all(c.metrics["residual_bone_height_mm"] is None for c in decision_candidates)
        assert all(
            any("C-RBH-POS" in str(r) for r in reasons) for reasons in res_r16.rejected.values()
        )
        decision_cfg = DecisionConfig(
            version=decision_cfg.version + "-REVIEW-RBH-UNKNOWN",
            approved_by=reviewer,
            constraints=tuple(c for c in decision_cfg.constraints if c.id != "C-RBH-POS"),
            objectives=decision_cfg.objectives,
        )
        res_r16 = decide(decision_candidates, decision_cfg)
    assert not res_r16.no_feasible
    assert len(res_r16.pareto) >= 2
    assert len(res_r16.fronts) >= 2
    assert len(res_r16.rejected) >= 1  # un-grafted long implants + L=11.5 above lift box

    short_none_id = "SYNTH-4.0x3.5__p0000__none"
    lift_85_id = "SYNTH-3.5x8.5__p0000__sinus_lift_lateral_0"
    assert short_none_id in res_r16.pareto
    assert lift_85_id in res_r16.pareto
    assert "SYNTH-3.5x8.5__p0000__none" in res_r16.rejected
    assert "SYNTH-4.0x8.5__p0000__none" in res_r16.rejected
    assert "SYNTH-4.0x11.5__p0000__sinus_lift_lateral_0" in res_r16.rejected

    selected_cand = cand_by_id[lift_85_id]
    assert selected_cand.metrics["sinus_lift_mm"] == 5.5
    assert selected_cand.metrics["intervention_level"] == 2
    assert selected_cand.metrics["planned_graft_volume_mm3"] > 0.0

    # 4. Options presentation + ReviewGraph gating + cost presentation.
    review_graph, _clin_bundle, _pat_bundle, exported = _build_review_graph_and_present_options(
        res_r16, decision_candidates, reviewer=reviewer
    )
    priced, presented_cost = _price_and_present_exported_options(
        exported, cand_by_id, cost_inputs, validated_price_catalog
    )
    selected_priced = next(p for p in priced if p["id"] == lift_85_id)
    selected_presented_cost = next(p for p in presented_cost if p["id"] == lift_85_id)

    # 5. Persist simulated clinician edit (0.25 mm mesial refinement) into KnowledgeBase.
    expected_kb_path = case_knowledge_base_path(r16_case_dir)
    kb = KnowledgeBase.for_case(r16_case_dir)
    assert kb.path == expected_kb_path

    rid = kb.record_proposal(
        case_ref="IVN-SYNTH-R16-001",
        site_fdi=16,
        candidates=decision_candidates,
        result=res_r16,
        config=decision_cfg,
    )
    edited_plan = ImplantPlan(
        implant_kind=selected_cand.plan.implant_kind,
        diameter_mm=selected_cand.plan.diameter_mm,
        length_mm=selected_cand.plan.length_mm,
        platform_lps=(
            selected_cand.plan.platform_lps[0],
            selected_cand.plan.platform_lps[1] + 0.25,
            selected_cand.plan.platform_lps[2],
        ),
        axis_lps=selected_cand.plan.axis_lps,
        graft_type=selected_cand.plan.graft_type,
        graft_volume_mm3=selected_cand.plan.graft_volume_mm3,
        catalog_ref=selected_cand.plan.catalog_ref,
    )
    rev_out = kb.record_review(
        rid,
        reviewer=reviewer,
        verdict="edited",
        base_candidate_id=lift_85_id,
        approved_plan=edited_plan,
        reasons={
            "platform_shift_mm": {
                "code": "prosthetic_axis",
                "text": "Synthetic 0.25 mm mesiodistal centering adjustment",
            },
            "apex_shift_mm": {
                "code": "prosthetic_axis",
                "text": "Translated parallel along mesiodistal axis",
            },
        },
        flagged_violation_ids=[],
        planning_minutes=15.0,
        baseline_minutes=60.0,
    )
    assert set(rev_out["changed"]) == {"platform_shift_mm", "apex_shift_mm"}
    assert rev_out["deltas"]["platform_shift_mm"] == pytest.approx(0.25, abs=1e-9)

    n_events, last_hash = kb.verify()
    assert n_events == 2
    assert last_hash is not None and len(last_hash) == 64

    # 6. Run scripts/ekb_report.py via subprocess against the R16 case KB.
    tol_path = _write_synthetic_tolerance_json(
        tmp_path / "r16_tolerance.json", reviewer=reviewer
    )
    ekb_out_dir = r16_case_dir / "exports" / "ekb_report"
    report_json, csv_rows, _stdout = _run_ekb_report_cli(
        expected_kb_path, tol_path, ekb_out_dir
    )
    assert report_json["n_proposals"] == 1
    assert report_json["n_reviewed"] == 1
    assert report_json["kb_records_verified"] == 2
    assert report_json["last_hash"] == last_hash
    assert report_json["acceptance"]["edited"]["rate"] == 1.0
    assert report_json["agreement"]["top3"]["rate"] == 1.0
    assert report_json["correction"]["platform_shift_mm"]["median"] == pytest.approx(
        0.25, abs=1e-9
    )
    assert report_json["planning_time"]["median_ratio"] == pytest.approx(0.25, abs=1e-9)
    assert len(csv_rows) == 1
    assert csv_rows[0]["case_ref"] == "IVN-SYNTH-R16-001"
    assert csv_rows[0]["site_fdi"] == "16"
    assert csv_rows[0]["verdict"] == "edited"
    assert "Synthetic 0.25 mm" not in (ekb_out_dir / "corrections.csv").read_text(
        encoding="utf-8"
    )

    # 7. Build schema-valid case JSON (with native width_before showing axis_in_bone=False -> null) & PDF.
    selected_imp = Implant(
        entry_lps=selected_cand.plan.platform_lps,
        apex_lps=selected_cand.plan.apex_lps,
        diameter_mm=selected_cand.plan.diameter_mm,
        catalog_ref=selected_cand.plan.catalog_ref,
    )
    depths = [0.0, 2.0, 4.0, 6.0, 8.5]
    prof_before = width_profile(
        bone_lm, vol_r16, selected_imp, prosthetic_r16.buccolingual_dir_lps, depths
    )
    prof_after = width_profile(
        eff_bone_lm, vol_r16, selected_imp, prosthetic_r16.buccolingual_dir_lps, depths
    )
    width_before = width_deficit(prof_before, selected_cand.plan.diameter_mm, SYNTH_MIN_WALL_MM)
    width_after = width_deficit(prof_after, selected_cand.plan.diameter_mm, SYNTH_MIN_WALL_MM)
    # Native bone has axis_in_bone=False inside the sinus cavity (depths 6.0, 8.5) -> null width/deficit.
    assert any(row["axis_in_bone"] is False and row["width_mm"] is None for row in width_before)
    assert all(row["axis_in_bone"] is True and row["width_mm"] is not None for row in width_after)

    _rbh_raw = selected_cand.metrics["residual_bone_height_mm"]
    # K11h (Owner A): UNKNOWN -> clinician hand measurement (synthetic stand-in = phantom truth), with a
    # note saying the algorithm did NOT certify it; never a certified-looking number.
    rbh_unknown = _rbh_raw is None
    rbh_val = float(PS.GT_RBH_MM) if rbh_unknown else float(_rbh_raw)
    rbh_after_budget = round(rbh_val - SYNTH_ERROR_BUDGET_MM, 6)
    measurements_r16 = [
        {
            "id": (
                "m-r16-rbh" if not rbh_unknown else "m-r16-rbh đo tay mô phỏng (synthetic, reviewer tổng hợp), KHÔNG phải số chứng nhận"
            ),
            "type": "residual_bone_height",
            "review_status": "approved",
            **(
                {
                    "note": "UNKNOWN: chưa chứng nhận (ô hỗn hợp), cần bác sĩ đo tay xác nhận; "
                    "giá trị là đo tay MÔ PHỎNG (synthetic, lấy từ phantom, reviewer tổng hợp), không phải cận chứng nhận của thuật toán"
                }
                if rbh_unknown
                else {}
            ),
            "unit": "mm",
            "value_mm": rbh_val,
            "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
            "value_after_budget_mm": rbh_after_budget,
            "discretization_mm": selected_cand.metrics["discretization_uncertainty_mm"],
        },
        {
            "id": "m-r16-sinus-clr",
            "type": "clearance_maxillary_sinus",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": selected_cand.metrics["clearance_sinus_mm"],
            "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
            "value_after_budget_mm": selected_cand.metrics["clearance_sinus_effective_mm"],
            "discretization_mm": selected_cand.metrics["discretization_uncertainty_mm"],
            "collision": selected_cand.metrics["collision_sinus"],
        },
        {
            "id": "m-r16-min-wall",
            "type": "min_bone_wall",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": selected_cand.metrics["min_bone_wall_mm"],
            "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
            "value_after_budget_mm": selected_cand.metrics["min_bone_wall_effective_mm"],
        },
    ]

    case_data = _build_e2e_case_json(
        case_id="IVN-SYNTH-R16-001",
        site_fdi=16,
        vol=vol_r16,
        manifest_sha256=str(r16_rec["sha256"]),
        selected_cand=selected_cand,
        approved_plan=edited_plan,
        decision_cfg=decision_cfg,
        decision_res=res_r16,
        exported_options=exported,
        priced_options=priced,
        presented_cost_options=presented_cost,
        selected_priced=selected_priced,
        selected_presented_cost=selected_presented_cost,
        measurements=measurements_r16,
        width_before=width_before,
        width_after_target=width_after,
        aug_info=aug_info_r16,
        graft_type="sinus_lift_lateral",
        review_graph=review_graph,
        bone_quality_note="Mào xương dưới xoang chiều cao hạn chế kèm dày niêm mạc xoang tổng hợp R16.",
        kb_summary_note=(
            f"EKB verified events={n_events}, last_hash={last_hash}, "
            f"ekb_top3_rate={report_json['agreement']['top3']['rate']}"
        ),
        reviewer=reviewer,
        price_catalog_version=validated_price_catalog["version"],
    )

    total_vnd_str = f"{selected_priced['total_vnd']:,}".replace(",", ".") + " VND"
    _export_and_verify_case_pdf(
        case_dir=r16_case_dir,
        case_json_filename="case_r16.json",
        pdf_filename="bao_cao_r16.pdf",
        case_data=case_data,
        expected_present_tokens=[
            "IVN-SYNTH-R16-001",
            "16",
            format_value(rbh_val, "mm"),
            total_vnd_str,
            "không đo được",
            *(["UNKNOWN", "đo tay", "mô phỏng", "synthetic", "KHÔNG phải số chứng nhận"] if rbh_unknown else []),  # K11h: label must appear in the PDF
        ],
        monkeypatch=monkeypatch,
    )


def test_e2e_file_is_python39_compatible_and_has_distinct_case_salts(tmp_path: Path) -> None:
    """Verify this E2E module parses under Python 3.9 AST and distinct cases receive distinct salts."""
    src_path = Path(__file__).resolve()
    ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path), feature_version=(3, 9))

    t0 = time.monotonic()
    c_r46 = create_case(tmp_path, "IVN-SYNTH-R46-SALT")
    c_r16 = create_case(tmp_path, "IVN-SYNTH-R16-SALT")
    s1 = (c_r46 / CASE_SALT_FILENAME).read_text(encoding="utf-8").strip()
    s2 = (c_r16 / CASE_SALT_FILENAME).read_text(encoding="utf-8").strip()
    assert s1 != s2
    assert compute_original_name_hash(c_r46, "same.dcm") != compute_original_name_hash(
        c_r16, "same.dcm"
    )
    assert time.monotonic() - t0 < 5.0

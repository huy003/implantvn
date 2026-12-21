"""V2-41 tests: drill protocol wired into K14, surgical draft PDF, and real report gates.

Includes full counterexample coverage for AUDIT-V241 (P0-1, P1-1..P1-4, P2-1..P2-3).
100% SYNTHETIC data — no PHI, no hardcoded OS paths.
"""
from __future__ import annotations

import copy
import json
import re
import sys
import unicodedata
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR), str(Path(__file__).parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_report_pdf import _extract_pdf_text_lines, _make_approved_case  # noqa: E402

from ImplantVNLib.logic import real_plan, real_unlock, shell_logic  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import CLINIC_DATA_KIND, REAL_DATA_KIND, RealSampleBundle  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGateError  # noqa: E402
from ivn import frames  # noqa: E402
from ivn.catalog import HandpiecePreset, review_catalog  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.drill_protocol import (  # noqa: E402
    DrillSpec,
    DrillStopSpec,
    ProtocolKitSpec,
    build_drilling_sequence,
)
from ivn.guide import DrillKitSpec, GuideError, LipSpec, SleeveSpec  # noqa: E402
from ivn.report_data import (  # noqa: E402
    DRILL_BLOCKED_TEMPLATES,
    DRILL_CODE_INVALID_KIT,
    DRILL_CODE_MISSING_KIT,
    DRILL_CODE_POSE_MISMATCH,
    DRILL_CODE_SIMULATED_FORBIDDEN,
    DRILL_STATUS_BLOCKED,
    build_drill_protocol_section,
    build_drill_protocol_table,
    build_k14_sections,
    is_simulated_kit,
    resolve_drill_protocol_section,
)
from ivn.report_pdf import (  # noqa: E402
    REPORT_DISCLAIMER,
    SAFE_NARRATIVE_FALLBACK,
    ReportPDFError,
    _extract_pdf_stream,
    _parse_pdf_objects,
    _render_sections_pdf_pure_python,
    build_report_sections,
    extract_pdf_text_lines,
    generate_report_pdf,
    generate_report_pdf_from_file,
    render_sections_pdf,
)
from ivn.schema_validate import validate_case  # noqa: E402


PLAN = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", catalog_ref="SYNTHETIC-4.0x10")
SLEEVE_LIP = SleeveSpec(5.0, 7.0, 4.0, 3.0, LipSpec(9.0, 1.5))
SLEEVE_PLAIN = SleeveSpec(4.95, 6.95, 4.0, 3.0)
HANDPIECE = HandpiecePreset("H-SYNTH", "K-SYNTH", 19.0, 31.0, "synthetic")
STOP_LIP = DrillStopSpec(5.0, 9.0, 2.0, 90.0)
STOP_PLAIN = DrillStopSpec(4.95, 8.95, 2.0, 90.0)
KIT_LIP = ProtocolKitSpec(
    0.5,
    (18.0, 20.0, 22.0),
    "K-SYNTH",
    ("SYNTHETIC-4.0x10",),
    HANDPIECE,
    implant_ref="SYNTHETIC-4.0x10",
    sleeve_ref="S-SYNTH",
    source="Mô phỏng V2-41 synthetic fixture",
    catalog_version="synthetic",
    drills=(
        DrillSpec("D-PILOT", "pilot", 2.0, 20.0),
        DrillSpec("D-TWIST", "twist", 2.5, 22.0),
        DrillSpec("D-FINAL", "final", 3.0, 22.0),
    ),
    guidance_type="c_stop",
    drill_stop=STOP_LIP,
)
KIT_SIM = ProtocolKitSpec(
    0.5,
    (18.0, 26.0),
    "sim-K",
    ("sim-I",),
    HandpiecePreset("sim-H", "sim-K", 19.0, 31.0, "V2-03 synthetic"),
    implant_ref="sim-I",
    sleeve_ref="sim-S",
    source="Mô phỏng V2-03 · Ø mẫu Blue Sky Bio · cữ bsr_observed",
    catalog_version="simulation",
    drills=(
        DrillSpec("sim-P", "pilot", 2.0, 18.0),
        DrillSpec("sim-T", "twist", 2.5, 26.0),
        DrillSpec("sim-F", "final", 3.0, 26.0),
    ),
    guidance_type="c_stop",
    drill_stop=STOP_PLAIN,
)
KIT_VENDOR = ProtocolKitSpec(
    0.5,
    (18.0, 26.0),
    "VEND-KIT-1",
    ("VEND-4010",),
    HandpiecePreset("VEND-HP-1", "VEND-KIT-1", 19.0, 31.0, "Vendor IFU 2026"),
    implant_ref="VEND-4010",
    sleeve_ref="VEND-SLV-1",
    source="Vendor IFU 2026 rev 1",
    catalog_version="vendor-2026.1",
    drills=(
        DrillSpec("VEND-P20", "pilot", 2.0, 18.0),
        DrillSpec("VEND-T25", "twist", 2.5, 26.0),
        DrillSpec("VEND-F30", "final", 3.0, 26.0),
    ),
    guidance_type="c_stop",
    drill_stop=STOP_PLAIN,
)


def _review(plan=PLAN, sleeve=SLEEVE_LIP, kit=KIT_LIP):
    saved = dict(
        schema_version=11,
        catalog_version=kit.catalog_version,
        units="mm",
        kit_ref=kit.kit_ref,
        handpiece=asdict(kit.handpiece),
        components=[
            dict(
                catalog_ref=plan.catalog_ref,
                component="implant",
                diameter_mm=plan.diameter_mm,
                length_mm=plan.length_mm,
                apex_diameter_mm=3.0,
            ),
            dict(catalog_ref=kit.sleeve_ref, component="sleeve", **asdict(sleeve)),
        ],
    )
    current = dict(
        units="mm",
        catalog_version=kit.catalog_version,
        items=[dict(saved["components"][0], ref=plan.catalog_ref)],
        components=[dict(saved["components"][1], ref=kit.sleeve_ref)],
    )
    return review_catalog(saved, current)


def _sequence(plan=PLAN, sleeve=SLEEVE_LIP, kit=KIT_LIP):
    return build_drilling_sequence(plan, sleeve, kit, _review(plan, sleeve, kit))


def _case_matching_plan(plan=PLAN):
    case = _make_approved_case()
    case["case_id"] = "IVN-SYNTH-V241-001"
    case["site_fdi"] = 46
    for target in (case["implant"], case["options"][0]["plan"]):
        target["catalog_ref"] = plan.catalog_ref
        target["implant_kind"] = plan.implant_kind
        target["diameter_mm"] = plan.diameter_mm
        target["length_mm"] = plan.length_mm
        target["platform_lps"] = list(plan.platform_lps)
        target["axis_lps"] = list(plan.axis_lps)
    case["implant"]["apex_lps"] = list(plan.apex_lps)
    validate_case(case)
    return case


def _flat_pdf_text(pdf_bytes: bytes) -> str:
    assert pdf_bytes.startswith(b"%PDF-")
    assert pdf_bytes.rstrip(b"\r\n").endswith(b"%%EOF")
    lines = extract_pdf_text_lines(pdf_bytes)
    assert lines
    return re.sub(r"\s+", " ", " ".join(lines))


def _v241_approved_values() -> real_unlock.ApprovedValues:
    """Synthetic doctor-approved measurement/safety values (same set as test_v2_65; no PHI)."""
    vals = {
        "measurement.error_budget_mm": 0.35,
        "measurement.min_wall_mm": 1.0,
        "safety.min_implant_nerve_distance_mm": 1.5,
        "safety.min_sinus_distance_mm": 1.0,
        "safety.min_adjacent_tooth_distance_mm": 1.5,
        "safety.min_buccal_plate_mm": 1.5,
        "safety.min_lingual_plate_mm": 1.5,
        "layers.safety_margin_mm": 1.5,
        "plan_tolerance.position_mm": 0.5,
        "plan_tolerance.angle_deg": 2.0,
    }
    keys = list(vals) + ["decision.min_bone_wall_effective_mm"]
    prov = {k: {"approved_by": "SYNTHETIC-REVIEWER-1", "approved_at": "2026-12-16T00:00:00Z"} for k in keys}
    return real_unlock.ApprovedValues(values=vals, provenance=prov, rejected={}, source_path=None,
                                      source_sha256_16="a1b2c3d4e5f60708")


def _synthetic_bundle(
    jaw: str = "lower",
    *,
    data_kind: str = "SYNTHETIC_TEST",
    case_key: str | None = None,
) -> RealSampleBundle:
    shape = (32, 32, 32)
    lower = jaw == "lower"
    bone = np.ones(shape, dtype=bool)
    structure = np.zeros(shape, dtype=bool)
    structure[8:24, 8:24, 14:18] = True
    meta = {
        "dims_kji": list(shape),
        "spacing_mm": [1.0, 1.0, 1.0],
        "source_kind": "synthetic",
        "meshes": [],
    }
    if data_kind == CLINIC_DATA_KIND:
        meta["clinic_identity"] = {"jaw": jaw, "site_fdi": 46 if lower else 16}
    return RealSampleBundle(
        case_key=case_key or f"real_{jaw}",
        case_id=f"SYNTH-V241-{jaw.upper()}",
        pathway="mandible" if lower else "maxilla",
        data_kind=data_kind,
        disclaimer_vi="PHANTOM TỔNG HỢP — CHỈ DÙNG KIỂM THỬ",
        volume_data=np.zeros(shape, dtype=np.int16),
        volume_affine_lps=np.eye(4),
        meshes=[],
        locks={},
        meta=meta,
        masks={
            "mandible" if lower else "maxilla_skull": bone,
            "mandibular_canal" if lower else "maxillary_sinus": structure,
        },
    )


def _write_vendor_catalog(
    path: Path,
    *,
    sleeve_height_mm: float = 4.0,
    include_kit_metadata: bool = True,
) -> Path:
    cat = json.loads((_REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json").read_text(encoding="utf-8"))
    cat["catalog_kind"] = "VENDOR_FIXTURE_TEST_ONLY"
    cat.pop("not_real_clinical_products", None)
    cat["note"] = "Vendor test fixture rev 1"
    cat["items"] = [
        {
            "manufacturer": "VendorCo",
            "model": "VEND-LINE",
            "ref": "VEND-4010",
            "diameter_mm": 4.0,
            "length_mm": 10.0,
            "kind": "standard",
            "platform": "internal_hex",
        }
    ]
    if include_kit_metadata:
        cat["catalog_version"] = "vendor-2026.1"
        cat["components"] = [
            {
                "component": "sleeve",
                "ref": "VEND-SLV-1",
                "inner_diameter_mm": 4.95,
                "outer_diameter_mm": 6.95,
                "height_mm": float(sleeve_height_mm),
                "offset_mm": 3.0,
                "lip": None,
            }
        ]
        cat["drill_kits"] = [
            {
                "kit_ref": KIT_VENDOR.kit_ref,
                "implant_ref": KIT_VENDOR.implant_ref,
                "sleeve_ref": KIT_VENDOR.sleeve_ref,
                "catalog_version": KIT_VENDOR.catalog_version,
                "source": KIT_VENDOR.source,
                "drill_tip_length_mm": KIT_VENDOR.drill_tip_length_mm,
                "available_drill_lengths_mm": list(KIT_VENDOR.available_drill_lengths_mm),
                "handpiece": asdict(KIT_VENDOR.handpiece),
                "guidance_type": "c_stop",
                "drill_stop": asdict(KIT_VENDOR.drill_stop),
                "drills": [asdict(d) for d in KIT_VENDOR.drills],
            }
        ]
    path.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
    return path


def _graph_snap(session):
    return (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    )


def test_k14_and_pdf_with_valid_drill_protocol_extracts_exact_steps_and_labels(tmp_path: Path):
    seq = _sequence()
    case = _case_matching_plan()
    snapshot = copy.deepcopy(case)

    old_k14 = build_k14_sections(case)
    v229_k14 = build_k14_sections(case, drilling_sequence=seq)
    popped = v229_k14[0]["tables"].pop()
    assert v229_k14 == old_k14 and popped["status"] == "ESTIMATED"

    sections = build_report_sections(case, drilling_sequence=seq)
    by_id = {s["id"]: s for s in sections}
    drill_sec = by_id["drill_protocol"]
    assert drill_sec["status"] == "ESTIMATED"
    assert drill_sec["blocked"] is False
    assert drill_sec["requires_doctor_confirmation"] is True
    assert len(drill_sec["tables"]) == 1 and len(drill_sec["tables"][0]["rows"]) == 3

    out = generate_report_pdf(case, tmp_path / "drill_valid.pdf", drilling_sequence=seq)
    assert case == snapshot
    validate_case(case)
    raw = out.read_bytes()
    assert len(raw) > 2048 and b"DejaVuSans" in raw and b"/FontFile2" in raw

    text_new = _flat_pdf_text(raw)
    text_legacy = re.sub(r"\s+", " ", " ".join(_extract_pdf_text_lines(raw)))
    for txt in (text_new, text_legacy):
        for expected in (
            "IVN-SYNTH-V241-001",
            "46",
            "ESTIMATED",
            "RESEARCH ONLY",
            "NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG",
            "Cần bác sĩ xác nhận",
            REPORT_DISCLAIMER,
            "D-PILOT",
            "pilot",
            "D-TWIST",
            "twist",
            "D-FINAL",
            "final",
            "18.5 mm / 19.0 mm",
            "B1: 1.0 mm",
            "B2: 3.0 mm",
            "B3: 3.0 mm",
            "offset 3.00 mm",
        ):
            assert expected in txt, f"Missing {expected!r} in extracted PDF text"


@pytest.mark.parametrize(
    "kit,expected_code",
    [
        (None, DRILL_CODE_MISSING_KIT),
        (DrillKitSpec(0.5, (20.0,)), DRILL_CODE_MISSING_KIT),
        (replace(KIT_LIP, drills=()), DRILL_CODE_MISSING_KIT),
        (replace(KIT_LIP, available_drill_lengths_mm=None), DRILL_CODE_MISSING_KIT),
        (replace(KIT_LIP, drill_stop=None), DRILL_CODE_MISSING_KIT),
        (replace(KIT_LIP, source=None), DRILL_CODE_MISSING_KIT),
        (
            replace(
                KIT_LIP,
                available_drill_lengths_mm=(19.0, 22.0),
                drills=(replace(KIT_LIP.drills[0], working_length_mm=19.0), *KIT_LIP.drills[1:]),
            ),
            DRILL_CODE_INVALID_KIT,
        ),
        (
            replace(
                KIT_LIP,
                available_drill_lengths_mm=(float(np.nextafter(19.0, 0.0)), 22.0),
                drills=(
                    replace(KIT_LIP.drills[0], working_length_mm=float(np.nextafter(19.0, 0.0))),
                    *KIT_LIP.drills[1:],
                ),
            ),
            DRILL_CODE_INVALID_KIT,
        ),
        (
            replace(KIT_LIP, drill_stop=replace(STOP_LIP, outer_diameter_mm=float(np.nextafter(9.0, 0.0)))),
            DRILL_CODE_INVALID_KIT,
        ),
        (replace(KIT_LIP, drill_stop=replace(STOP_LIP, opening_angle_deg=0.0)), DRILL_CODE_INVALID_KIT),
        (replace(KIT_LIP, drill_stop=replace(STOP_LIP, opening_angle_deg=360.0)), DRILL_CODE_INVALID_KIT),
        (replace(KIT_LIP, implant_ref="WRONG-I"), DRILL_CODE_INVALID_KIT),
        (replace(KIT_LIP, sleeve_ref="WRONG-S"), DRILL_CODE_INVALID_KIT),
        (replace(KIT_LIP, catalog_version="other-v2"), DRILL_CODE_INVALID_KIT),
    ],
)
def test_missing_and_out_of_bounds_kit_emits_blocked_without_fabricating_rows(kit, expected_code, tmp_path: Path):
    review = _review()
    sec = resolve_drill_protocol_section(PLAN, SLEEVE_LIP, kit, review, site_fdi=46)
    assert sec["status"] == DRILL_STATUS_BLOCKED
    assert sec["status_code"] == expected_code
    assert sec["blocked"] is True
    assert sec["requires_doctor_confirmation"] is True
    assert sec["tables"] == []
    assert f"BLOCKED · {expected_code}" in sec["title"]
    assert "ESTIMATED" not in sec["title"]
    flat_sec = " ".join(sec["notes"] + [i["value"] for i in sec["items"]])
    assert "BLOCKED" in flat_sec and expected_code in flat_sec
    assert "RESEARCH ONLY" in flat_sec and "NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG" in flat_sec
    for fabricated in ("D-PILOT", "D-TWIST", "D-FINAL", "18.5 mm", "19.0 mm"):
        assert fabricated not in flat_sec

    case = _case_matching_plan()
    out = generate_report_pdf(
        case,
        tmp_path / f"blocked_{expected_code}.pdf",
        drill_protocol_status_code=sec["status_code"],
    )
    txt = _flat_pdf_text(out.read_bytes())
    assert "BLOCKED" in txt and expected_code in txt
    assert "RESEARCH ONLY" in txt and "NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG" in txt
    for fabricated in ("D-PILOT", "D-TWIST", "D-FINAL", "18.5 mm", "19.0 mm"):
        assert fabricated not in txt


def test_p0_1_export_real_report_refuses_post_gate_bad_kit_without_writing_or_overwriting(tmp_path: Path, monkeypatch):
    """AUDIT-V241 P0-1: post-gate refusal on missing, simulated, shifted, bad-step, uncataloged, unverified kits."""
    monkeypatch.setenv(real_unlock.ENV_UNLOCK_FILE, str(tmp_path / "no_unlock.json"))
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "no_price.json"))
    vendor_cat = _write_vendor_catalog(tmp_path / "vendor_catalog.json")
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(vendor_cat))

    session = shell_logic.ShellSession(workflow_mode="audit")
    bundle = _synthetic_bundle("lower", data_kind=CLINIC_DATA_KIND, case_key="clinic_lower_p01")
    # V2-161 R2 (9e4780bb) made the nerve measurement mandatory before export: supply doctor-approved
    # error_budget_mm/min_wall_mm and keep the synthetic canal slab clear below the 10 mm apex (z = 6 mm),
    # so the post-gate kit refusals below are exercised for their own reason, not masked by UNKNOWN canal.
    canal = bundle.masks["mandibular_canal"]
    canal[...] = False
    canal[1:3, 8:24, 8:24] = True
    session._approved = _v241_approved_values()
    session.demo_bundle = bundle
    session.site_fdi = session.real_fdi_confirmed = 46
    session.real_fdi_confirmed_by = "SYNTHETIC-REVIEWER-1"

    pose_uncat = EditPose((16.0, 16.0, 16.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref=None)
    session.real_seed = pose_uncat
    session.real_decision_pose = pose_uncat

    # Simulate ONLY post-gate state (real_missing(9)==[] and can_export_report()==True) without approving ReviewGraph.
    monkeypatch.setattr(session, "real_missing", lambda _step: [])
    monkeypatch.setattr(session.gate, "can_export_report", lambda: True)
    graph_before = _graph_snap(session)

    sim_plan = ImplantPlan("standard", 4.0, 10.0, pose_uncat.platform_lps, pose_uncat.axis_lps, "none", catalog_ref="sim-I")
    sim_seq = _sequence(sim_plan, SLEEVE_PLAIN, KIT_SIM)
    assert is_simulated_kit(KIT_SIM) is True and is_simulated_kit(KIT_VENDOR) is False

    vendor_plan = ImplantPlan("standard", 4.0, 10.0, pose_uncat.platform_lps, pose_uncat.axis_lps, "none", catalog_ref="VEND-4010")
    vendor_seq = _sequence(vendor_plan, SLEEVE_PLAIN, KIT_VENDOR)
    shifted_plan = replace(vendor_plan, platform_lps=(17.0, 16.0, 16.0))
    shifted_seq = _sequence(shifted_plan, SLEEVE_PLAIN, KIT_VENDOR)
    bad_step_seq = replace(vendor_seq, steps=vendor_seq.steps[:-1])

    empty_dir = tmp_path / "empty_out"
    empty_dir.mkdir()
    sentinel_dir = tmp_path / "sentinel_out"
    sentinel_dir.mkdir()
    sentinel = sentinel_dir / f"report_{bundle.case_key}_APPROVED_VALUES.pdf"
    sentinel.write_bytes(b"PREEXISTING-SENTINEL")

    # 1. All 4 AUDIT-V241 counterexamples on uncataloged pose (plus vendor seq on uncataloged pose)
    for bad_input in (None, sim_seq, shifted_seq, bad_step_seq, vendor_seq):
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, empty_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=bad_input)
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=bad_input)
        assert list(empty_dir.iterdir()) == []
        assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # 2. Cataloged pose matching real catalog: missing / simulated / shifted / bad-step STILL refused (0 files)
    pose_cat = pose_uncat.replaced(catalog_ref="VEND-4010")
    session.real_seed = pose_cat
    session.real_decision_pose = pose_cat
    for bad_input in (None, sim_seq, shifted_seq, bad_step_seq):
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, empty_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=bad_input)
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=bad_input)
        assert list(empty_dir.iterdir()) == []
        assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # 3. Missing real catalog, stripped metadata, sleeve height mismatch (4 vs 5 or 3 mm),
    #    untrusted source ('simulated'/'unverified'/'unknown'/'OFF-CATALOG'), or unlisted/altered drill
    #    MUST all fail closed before rendering (0 files created, sentinel untouched).
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(tmp_path / "missing_catalog.json"))
    with pytest.raises(WorkflowGateError):
        real_plan.export_real_report(session, empty_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=vendor_seq)
    with pytest.raises(WorkflowGateError):
        real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=vendor_seq)
    assert list(empty_dir.iterdir()) == [] and sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # 3a. Catalog stripped to only units/items/catalog_kind (missing catalog_version/components/drill_kits)
    stripped_cat = _write_vendor_catalog(tmp_path / "stripped_catalog.json", include_kit_metadata=False)
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(stripped_cat))
    with pytest.raises(WorkflowGateError):
        real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=vendor_seq)
    assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # 3b. Catalog sleeve height changed 4 -> 5 mm while sequence retains 4 mm
    tall_slv_cat = _write_vendor_catalog(tmp_path / "tall_sleeve_catalog.json", sleeve_height_mm=5.0)
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(tall_slv_cat))
    with pytest.raises(WorkflowGateError):
        real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=vendor_seq)
    assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # 3c. Catalog keeps 4 mm, sequence built from private review with 3 mm sleeve (would shift depth 17->16 mm)
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(vendor_cat))
    short_sleeve = replace(SLEEVE_PLAIN, height_mm=3.0)
    short_slv_seq = _sequence(vendor_plan, short_sleeve, KIT_VENDOR)
    wrong_ver_seq = _sequence(vendor_plan, SLEEVE_PLAIN, replace(KIT_VENDOR, catalog_version="other-2025.0"))
    wrong_slv_seq = _sequence(vendor_plan, SLEEVE_PLAIN, replace(KIT_VENDOR, sleeve_ref="OTHER-SLV"))
    # 3d. Reusing ok.catalog_review with mutated source ('simulated', 'unverified', 'unknown', 'OFF-CATALOG')
    bad_source_seqs = [
        build_drilling_sequence(
            vendor_plan, SLEEVE_PLAIN, replace(KIT_VENDOR, source=bad_src), vendor_seq.catalog_review
        )
        for bad_src in ("simulated", "unverified", "unknown", "OFF-CATALOG")
    ]
    # 3e. Unlisted drill ('UNLISTED-P', working_length 26 instead of 18 mm) with matching review
    unlisted_kit = replace(
        KIT_VENDOR,
        source="OFF-CATALOG",
        drills=(DrillSpec("UNLISTED-P", "pilot", 2.0, 26.0), *KIT_VENDOR.drills[1:]),
    )
    unlisted_same_src_kit = replace(
        KIT_VENDOR,
        drills=(DrillSpec("UNLISTED-P", "pilot", 2.0, 26.0), *KIT_VENDOR.drills[1:]),
    )
    unlisted_seqs = [
        build_drilling_sequence(vendor_plan, SLEEVE_PLAIN, k, vendor_seq.catalog_review)
        for k in (unlisted_kit, unlisted_same_src_kit)
    ]
    for bad_meta_seq in (short_slv_seq, wrong_ver_seq, wrong_slv_seq, *bad_source_seqs, *unlisted_seqs):
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, empty_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=bad_meta_seq)
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=bad_meta_seq)
        assert list(empty_dir.iterdir()) == [] and sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # 3f. AUDIT-V241R2/R3 Biên A + P2 OverflowError: corrupt, non-numeric, huge (10**400), duplicate,
    #     or permuted available_drill_lengths_mm / drills MUST all fail closed with WorkflowGateError (never OverflowError)
    base_cat_data = json.loads(vendor_cat.read_text(encoding="utf-8"))
    for idx, (cat_lens, seq_lens) in enumerate(
        (
            ([18.0, 26.0, None], (18.0, 26.0, 30.0)),
            ([18.0, 26.0, None], (18.0, 26.0, 35.0)),
            ([18.0, None], (18.0, 26.0)),
            ([18.0, "25"], (18.0, 26.0)),
            ([False, "bogus"], (18.0, 26.0)),
            ([26.0, 18.0], (18.0, 26.0)),
            ([18.0, 18.0, 26.0], (18.0, 18.0, 26.0)),
            ([18.0, 26.0, 26.0], (18.0, 26.0, 26.0)),
            ([18.0, 10**400], (18.0, 26.0)),
        )
    ):
        bad_len_cat = copy.deepcopy(base_cat_data)
        bad_len_cat["drill_kits"][0]["available_drill_lengths_mm"] = cat_lens
        p_cat = tmp_path / f"bad_lens_{idx}.json"
        p_cat.write_text(json.dumps(bad_len_cat, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(p_cat))
        seq_try = build_drilling_sequence(
            vendor_plan,
            SLEEVE_PLAIN,
            replace(KIT_VENDOR, available_drill_lengths_mm=seq_lens),
            vendor_seq.catalog_review,
        )
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=seq_try)
        assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # Permuted drills on disk (e.g. final/twist/pilot) and 10**400 in drill diameter/length MUST raise WorkflowGateError
    for idx, mutator in enumerate(
        (
            lambda d: d["drill_kits"][0].update({"drills": list(reversed(d["drill_kits"][0]["drills"]))}),
            lambda d: d["drill_kits"][0]["drills"][0].update({"diameter_mm": 10**400}),
            lambda d: d["drill_kits"][0]["drills"][0].update({"working_length_mm": 10**400}),
            lambda d: d["drill_kits"][0].pop("guidance_type"),
            lambda d: d["drill_kits"][0].update(guidance_type="unknown"),
        )
    ):
        bad_drill_cat = copy.deepcopy(base_cat_data)
        mutator(bad_drill_cat)
        p_bd = tmp_path / f"bad_drill_r3_{idx}.json"
        p_bd.write_text(json.dumps(bad_drill_cat, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(p_bd))
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=vendor_seq)
        assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # 3g. AUDIT-V241R2/R3 Biên B: duplicate sleeve ref ([4,3]/[3,4]), conflicting catalog_ref alias
    #     ('OTHER'/'', 123 on item 0 or 1), & duplicate kit_ref (even with differing implant_ref/sleeve_ref) MUST fail closed
    for order_tag, heights in (("4_3", (4.0, 3.0)), ("3_4", (3.0, 4.0))):
        dup_slv_cat = copy.deepcopy(base_cat_data)
        base_slv = dup_slv_cat["components"][0]
        dup_slv_cat["components"] = [
            {**base_slv, "height_mm": heights[0]},
            {**base_slv, "height_mm": heights[1]},
        ]
        p_dup = tmp_path / f"dup_sleeve_{order_tag}.json"
        p_dup.write_text(json.dumps(dup_slv_cat, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(p_dup))
        for candidate_seq in (vendor_seq, short_slv_seq):
            with pytest.raises(WorkflowGateError):
                real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=candidate_seq)
            assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

        for alias_idx, alias_val in enumerate(("OTHER", "", 123)):
            for target_pos in (0, 1):
                alias_cat = copy.deepcopy(dup_slv_cat)
                alias_cat["components"][target_pos]["catalog_ref"] = alias_val
                p_alias = tmp_path / f"dup_alias_{order_tag}_{alias_idx}_{target_pos}.json"
                p_alias.write_text(json.dumps(alias_cat, ensure_ascii=False), encoding="utf-8")
                monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(p_alias))
                for candidate_seq in (vendor_seq, short_slv_seq):
                    with pytest.raises(WorkflowGateError):
                        real_plan.export_real_report(
                            session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=candidate_seq
                        )
                    assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    for dup_tag, diff_field in (("exact", None), ("diff_implant", "implant_ref"), ("diff_sleeve", "sleeve_ref")):
        dup_kit_cat = copy.deepcopy(base_cat_data)
        extra_kit = copy.deepcopy(dup_kit_cat["drill_kits"][0])
        if diff_field is not None:
            extra_kit[diff_field] = "OTHER"
        dup_kit_cat["drill_kits"].append(extra_kit)
        p_dkit = tmp_path / f"dup_kit_{dup_tag}.json"
        p_dkit.write_text(json.dumps(dup_kit_cat, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(p_dkit))
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=vendor_seq)
        assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # 3h. AUDIT-V241R2 Biên C: missing/null/empty/false catalog_version MUST NOT fall back to 'version'
    for idx, mode in enumerate(("missing", None, "", False)):
        no_cv_cat = copy.deepcopy(base_cat_data)
        no_cv_cat["version"] = "vendor-2026.1"
        if mode == "missing":
            no_cv_cat.pop("catalog_version", None)
        else:
            no_cv_cat["catalog_version"] = mode
        p_nocv = tmp_path / f"no_catalog_version_{idx}.json"
        p_nocv.write_text(json.dumps(no_cv_cat, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(p_nocv))
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, sentinel_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=vendor_seq)
        assert sentinel.read_bytes() == b"PREEXISTING-SENTINEL"

    # 4. Verified real catalog + non-simulated matching vendor_seq succeeds after gate
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(vendor_cat))
    out = real_plan.export_real_report(session, empty_dir, "SYNTHETIC-REVIEWER-1", drilling_sequence=vendor_seq)
    assert out.is_file()
    txt = _flat_pdf_text(out.read_bytes())
    for marker in ("VEND-4010", "VEND-P20", "VEND-T25", "VEND-F30", "17.0 mm / 17.5 mm", "26 mm", "ESTIMATED", "RESEARCH ONLY"):
        assert marker in txt
    assert _graph_snap(session) == graph_before


@pytest.mark.parametrize(
    "data_kind,case_key",
    [
        (CLINIC_DATA_KIND, "clinic_lower_001"),
        ("SYNTHETIC_TEST", "real_lower"),
        (REAL_DATA_KIND, "not_real_key"),
    ],
)
def test_p1_1_simulated_kit_blocked_uniformly_outside_real_demo_bundles(data_kind, case_key, tmp_path: Path, monkeypatch):
    """AUDIT-V241/R P1-1: simulated, unverified, unknown, and unlinked kits are BLOCKED across ALL 3 draft paths."""
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "missing_price.json"))
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(tmp_path / "missing_catalog.json"))
    session = shell_logic.ShellSession(workflow_mode="demo")
    session.demo_bundle = _synthetic_bundle("lower", data_kind=data_kind, case_key=case_key)
    pose = EditPose((16.0, 16.0, 16.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="VEND-4010")
    session.draft_implant_pose = pose
    before = _graph_snap(session)

    sim_plan = ImplantPlan("standard", 4.0, 10.0, pose.platform_lps, pose.axis_lps, "none", catalog_ref="sim-I")
    sim_review = _review(sim_plan, SLEEVE_PLAIN, KIT_SIM)
    sim_seq = _sequence(sim_plan, SLEEVE_PLAIN, KIT_SIM)

    vendor_plan = ImplantPlan("standard", 4.0, 10.0, pose.platform_lps, pose.axis_lps, "none", catalog_ref="VEND-4010")
    unlinked_kits = [
        ("v203", sim_plan, KIT_SIM, sim_review, sim_seq),
    ]
    for tag, bad_src in (
        ("simulated", "simulated"),
        ("unknown", "unknown"),
        ("unverified", "unverified"),
        ("unlinked_vendor", KIT_VENDOR.source),
    ):
        k = replace(KIT_VENDOR, source=bad_src)
        rev = _review(vendor_plan, SLEEVE_PLAIN, k)
        sq = _sequence(vendor_plan, SLEEVE_PLAIN, k)
        unlinked_kits.append((tag, vendor_plan, k, rev, sq))

    if data_kind == CLINIC_DATA_KIND:
        # CS-2 (V2-60): clinic patient cases NEVER emit draft PDFs without full approval,
        # and the underlying draft drill resolver remains defense-in-depth BLOCKED/MISSING_KIT.
        with pytest.raises(shell_logic.WorkflowGateError):
            session.export_draft_report(tmp_path / "auto")
        sec_auto = shell_logic._draft_drill_protocol_section(session, pose)
        assert sec_auto["status"] == DRILL_STATUS_BLOCKED and sec_auto["status_code"] == DRILL_CODE_MISSING_KIT
        assert sec_auto["tables"] == []
        for tag, pln, kt, rev, sq in unlinked_kits:
            for mode, kwargs in (
                ("seq", {"drilling_sequence": sq}),
                ("inputs", {"drill_protocol_inputs": (pln, SLEEVE_PLAIN, kt, rev)}),
            ):
                with pytest.raises(shell_logic.WorkflowGateError):
                    session.export_draft_report(tmp_path / f"{tag}_{mode}", **kwargs)
                sec = shell_logic._draft_drill_protocol_section(session, pose, **kwargs)
                assert sec["status"] == DRILL_STATUS_BLOCKED and sec["status_code"] == DRILL_CODE_MISSING_KIT
                assert sec["tables"] == []
        assert _graph_snap(session) == before
        return

    # 1. Auto-lookup always blocked outside real_lower/real_upper
    pdf_auto = session.export_draft_report(tmp_path / "auto")
    txt_auto = _flat_pdf_text(pdf_auto.read_bytes())
    assert "BLOCKED" in txt_auto and "MISSING_KIT" in txt_auto

    # 2. Both explicit_seq and explicit_inputs blocked for V2-03, simulated/unknown/unverified, and unlinked vendor
    for tag, pln, kt, rev, sq in unlinked_kits:
        for mode, kwargs in (
            ("seq", {"drilling_sequence": sq}),
            ("inputs", {"drill_protocol_inputs": (pln, SLEEVE_PLAIN, kt, rev)}),
        ):
            pdf = session.export_draft_report(tmp_path / f"{tag}_{mode}", **kwargs)
            txt = _flat_pdf_text(pdf.read_bytes())
            assert "BLOCKED" in txt and "MISSING_KIT" in txt, f"{data_kind}/{tag}/{mode} must be BLOCKED/MISSING_KIT"
            for tok in ("sim-P", "sim-T", "sim-F", "VEND-P20", "VEND-T25", "VEND-F30", "17.0 mm / 17.5 mm"):
                assert tok not in txt, f"{data_kind}/{tag}/{mode} leaked drill token {tok!r}"
    assert _graph_snap(session) == before


def test_p1_2_pure_python_fallback_preserves_operators_and_diacritics(tmp_path: Path):
    """AUDIT-V241 P1-2: operators use true Symbol/WinAnsi glyphs & Vietnamese emits vector marks; extract matches draw."""
    sample = "Tiếng Việt (Ống (lồng)) \\ trái ) ( \\\\ Đường kính Ø4 ≤ 5 ≥ 3 ≠ 2"
    exotic = "Biểu tượng lạ: \u2603"
    secs = [{"id": "s1", "title": "T1", "notes": [sample, exotic], "items": [], "tables": []}]
    pdf_path = _render_sections_pdf_pure_python(secs, "CASE-P12", tmp_path / "p12.pdf")
    raw = pdf_path.read_bytes()
    lines = extract_pdf_text_lines(raw)
    flat = re.sub(r"\s+", " ", " ".join(lines))
    assert sample in flat
    # Exotic unsupported glyph is explicitly normalized to ASCII so visual draw == extracted text
    assert "[U+2603]" in flat and "\u2603" not in flat

    # Verify PDF internals cross-platform (no macOS-only imports):
    # 1. Symbol font present for ≤ (<A3>), ≥ (<B3>), ≠ (<B9>) — never mapped to /less, /greater, /equal
    assert b"/BaseFont /Symbol" in raw
    assert b"/less" not in raw and b"/greater" not in raw and b"/equal" not in raw
    # 2. Native WinAnsiEncoding used for Bank 0 (Ø = 0xD8 = /Oslash, never /O)
    assert b"/Encoding /WinAnsiEncoding" in raw
    # 3. Decompressed page content stream contains explicit Symbol <A3>/<B3>/<B9>, WinAnsi <D8>, and vector diacritics
    objs = _parse_pdf_objects(raw)
    page_stream = b"".join(
        _extract_pdf_stream(objs, oid)
        for oid, body in objs.items()
        if b"/FlateDecode" in body and b"BT" in _extract_pdf_stream(objs, oid)
    )
    assert b"<A3>" in page_stream and b"<B3>" in page_stream and b"<B9>" in page_stream
    assert b"D8" in page_stream
    assert b" m " in page_stream and b" l S" in page_stream

    # 4. AUDIT-V241R P1-2: NFD input normalizes to NFC -> byte-identical PDF, 0 [U+03xx] escapes
    nfd_sample = unicodedata.normalize("NFD", sample)
    assert nfd_sample != sample
    pdf_nfd = _render_sections_pdf_pure_python(
        [{"id": "s1", "title": "T1", "notes": [nfd_sample, exotic], "items": [], "tables": []}],
        unicodedata.normalize("NFD", "CASE-P12"),
        tmp_path / "p12_nfd.pdf",
    )
    raw_nfd = pdf_nfd.read_bytes()
    assert raw_nfd == raw, "NFD input must produce byte-identical PDF to NFC (0 pixel diff)"
    flat_nfd = re.sub(r"\s+", " ", " ".join(extract_pdf_text_lines(raw_nfd)))
    assert "[U+03" not in flat_nfd and sample in flat_nfd


def test_p1_3_blocked_code_allowlist_controlled_templates_and_prefixed_guard(tmp_path: Path):
    """AUDIT-V241 P1-3: arbitrary blocked codes rejected, blocked text uses templates only, prefixed numbers guarded."""
    case = _case_matching_plan()
    seq = _sequence()

    # 1. Arbitrary blocked status_code is rejected fail-closed (0 files written)
    for bad_code in ("APPROVED", "PASS", "CUSTOM_CODE", ""):
        with pytest.raises(GuideError):
            build_drill_protocol_section(None, status_code=bad_code)
        with pytest.raises(ReportPDFError):
            generate_report_pdf(
                case,
                tmp_path / "bad_code.pdf",
                require_approved=True,
                drill_protocol_status_code=bad_code,
            )
        assert not (tmp_path / "bad_code.pdf").exists()

    # 2. Arbitrary free-text blocked_reason with fabricated numbers never enters the PDF
    out = generate_report_pdf(
        case,
        tmp_path / "controlled_reason.pdf",
        require_approved=True,
        drill_protocol_status_code=DRILL_CODE_MISSING_KIT,
        drill_protocol_blocked_reason="Độ sâu 987.65 mm giả mạo",
    )
    txt = _flat_pdf_text(out.read_bytes())
    assert DRILL_BLOCKED_TEMPLATES[DRILL_CODE_MISSING_KIT] in txt
    assert "987.65" not in txt

    # 3. Hardened narrative guard catches prefixed fabricated numbers including trailing punctuation (. , ;)
    for bad_narr in (
        "Mũi khoan Ø987.65 mm",
        "Mũi khoan Ø987.65mm",
        "Mũi khoan Ø987,65 mm",
        "Đường kính Ø987.65.",
        "Vị trí R99 cần ghép xương",
        "Vị trí R99.",
        "Vị trí R99, cần xem lại.",
        "Vị trí R99, cần xem lại. Đường kính Ø987.65.",
        "Vị trí T99 cần kiểm tra",
        "Cữ B99 mm",
        "Trụ D9.5 x L18.5 mm",
        "Răng FDI99 an toàn",
        "Vị trí FDI99.",
        "Mật độ 850 HU",
    ):
        for extra in ({}, {"drilling_sequence": seq}):
            secs = build_report_sections(case, narrative_text=bad_narr, **extra)
            narr = [s for s in secs if s["id"] == "narrative"][0]
            assert narr["fallback_used"] is True, f"Expected fallback for {bad_narr!r}"
            assert narr["notes"] == [SAFE_NARRATIVE_FALLBACK]

    # End-to-end PDF check with AUDIT-V241R sentence punctuation counterexample (both with & without drill sequence)
    for idx, extra in enumerate(({}, {"drilling_sequence": seq})):
        out_p = generate_report_pdf(
            case,
            tmp_path / f"punct_guard_{idx}.pdf",
            require_approved=True,
            narrative_text="Vị trí R99, cần xem lại. Đường kính Ø987.65. Vị trí FDI99.",
            **extra,
        )
        txt_p = _flat_pdf_text(out_p.read_bytes())
        assert "R99" not in txt_p and "987.65" not in txt_p and "FDI99" not in txt_p

    # Valid prefixed numbers that exist in case (46, 4.0, 10) still pass
    ok_secs = build_report_sections(case, narrative_text="Vị trí R46, trụ Ø4.0 mm, dài L10 mm.")
    ok_narr = [s for s in ok_secs if s["id"] == "narrative"][0]
    assert ok_narr["fallback_used"] is False


def test_p1_4_conflicting_implant_and_selected_option_rejected_fail_closed(tmp_path: Path):
    """AUDIT-V241/R P1-4: conflicting implant OR site_fdi fails closed WITH and WITHOUT drill protocol (0 files)."""
    case = _case_matching_plan()
    seq = _sequence()
    # 1. Mutate case["implant"] to a different implant (SYNTH-12, L=12 mm) while keeping selected option at 10 mm.
    case["implant"]["catalog_ref"] = "SYNTH-12"
    case["implant"]["length_mm"] = 12.0
    case["implant"]["apex_lps"] = [0.0, 0.0, -33.0]
    validate_case(case)

    with pytest.raises(GuideError, match="mâu thuẫn"):
        build_k14_sections(case)
    with pytest.raises(GuideError, match="mâu thuẫn"):
        build_k14_sections(case, drilling_sequence=seq)
    with pytest.raises(ReportPDFError, match="mâu thuẫn"):
        generate_report_pdf(case, tmp_path / "conflict_default.pdf", require_approved=True)
    with pytest.raises(ReportPDFError, match="mâu thuẫn"):
        generate_report_pdf(case, tmp_path / "conflict.pdf", require_approved=True, drilling_sequence=seq)
    with pytest.raises(ReportPDFError, match="mâu thuẫn"):
        generate_report_pdf(case, tmp_path / "conflict_inc.pdf", include_drill_protocol=True)
    assert not (tmp_path / "conflict_default.pdf").exists()
    assert not (tmp_path / "conflict.pdf").exists()
    assert not (tmp_path / "conflict_inc.pdf").exists()

    # 2. Tilted axis/apex_lps (including 90° orthogonal axis & 10 mm platform shift) rejected WITH and WITHOUT drill protocol
    case_ortho = _case_matching_plan()
    case_ortho["implant"]["axis_lps"] = [1.0, 0.0, 0.0]
    case_ortho["implant"]["apex_lps"] = [10.0, 0.0, -21.0]
    validate_case(case_ortho)
    with pytest.raises(GuideError, match="axis_lps"):
        build_k14_sections(case_ortho)
    with pytest.raises(ReportPDFError, match="axis_lps"):
        generate_report_pdf(case_ortho, tmp_path / "conflict_ortho_default.pdf", require_approved=True)
    with pytest.raises(ReportPDFError, match="axis_lps"):
        generate_report_pdf(case_ortho, tmp_path / "conflict_ortho_seq.pdf", require_approved=True, drilling_sequence=seq)
    assert not (tmp_path / "conflict_ortho_default.pdf").exists()
    assert not (tmp_path / "conflict_ortho_seq.pdf").exists()

    case_shift10 = _case_matching_plan()
    case_shift10["implant"]["platform_lps"] = [10.0, 0.0, -21.0]
    case_shift10["implant"]["apex_lps"] = [10.0, 0.0, -31.0]
    validate_case(case_shift10)
    with pytest.raises(GuideError, match="platform_lps"):
        build_k14_sections(case_shift10)
    with pytest.raises(ReportPDFError, match="platform_lps"):
        generate_report_pdf(case_shift10, tmp_path / "conflict_shift10_default.pdf", require_approved=True)
    with pytest.raises(ReportPDFError, match="platform_lps"):
        generate_report_pdf(case_shift10, tmp_path / "conflict_shift10_seq.pdf", require_approved=True, drilling_sequence=seq)
    assert not (tmp_path / "conflict_shift10_default.pdf").exists()
    assert not (tmp_path / "conflict_shift10_seq.pdf").exists()

    # AUDIT-V241R3 P1-4: pose edit requires a cryptographically verified KnowledgeBase event matching
    # exact case_id, site_fdi, selected_option_id, last_hash, verdict=="edited", and exact approved_plan pose.
    from ivn.decision.engine import decide
    from ivn.decision.model import Candidate, DecisionConfig, Objective
    from ivn.knowledge.store import KnowledgeBase

    case_ungrounded = _case_matching_plan()
    case_ungrounded["implant"]["platform_lps"] = [0.0, 0.25, -21.0]
    case_ungrounded["implant"]["apex_lps"] = [0.0, 0.25, -31.0]
    with pytest.raises(ReportPDFError, match="platform_lps"):
        generate_report_pdf(case_ungrounded, tmp_path / "conflict_ungrounded_shift.pdf", require_approved=True)
    assert not (tmp_path / "conflict_ungrounded_shift.pdf").exists()

    # Build a real verified KnowledgeBase recording an exact Y +0.25 mm clinician edit for IVN-SYNTH-V241-001
    ekb_dir = tmp_path / "IVN-SYNTH-V241-001"
    (ekb_dir / "plan").mkdir(parents=True)
    (ekb_dir / "exports").mkdir(parents=True)
    kb = KnowledgeBase.for_case(ekb_dir)
    reviewer = "SYNTHETIC-REVIEWER-1"
    base_plan_obj = PLAN
    edited_plan_obj = replace(PLAN, platform_lps=(0.0, 0.25, -21.0))
    cand = Candidate(id=case_ungrounded["decision"]["selected_option_id"], plan=base_plan_obj, metrics={"clearance_canal_mm": 4.65})
    dcfg = DecisionConfig(version="v1", approved_by=reviewer, constraints=(), objectives=(Objective("clearance_canal_mm", "max"),))
    dres = decide([cand], dcfg)
    rid = kb.record_proposal(case_ref="IVN-SYNTH-V241-001", site_fdi=46, candidates=[cand], result=dres, config=dcfg)
    kb.record_review(
        rid,
        reviewer=reviewer,
        verdict="edited",
        base_candidate_id=cand.id,
        approved_plan=edited_plan_obj,
        reasons={
            "platform_shift_mm": {"code": "prosthetic_axis", "text": "Synthetic 0.25 mm Y centering"},
            "apex_shift_mm": {"code": "prosthetic_axis", "text": "Parallel translation"},
        },
        planning_minutes=10.0,
        baseline_minutes=40.0,
    )
    _n_ev, real_hash = kb.verify()
    assert real_hash is not None and len(real_hash) == 64

    # Foreign KB for a different case (verdict="accepted") to test cross-case hash/KB rejection
    foreign_dir = tmp_path / "IVN-SYNTH-FOREIGN-002"
    (foreign_dir / "plan").mkdir(parents=True)
    kb_foreign = KnowledgeBase.for_case(foreign_dir)
    rid_f = kb_foreign.record_proposal(case_ref="IVN-SYNTH-FOREIGN-002", site_fdi=46, candidates=[cand], result=dres, config=dcfg)
    kb_foreign.record_review(rid_f, reviewer=reviewer, verdict="accepted", base_candidate_id=cand.id, approved_plan=base_plan_obj, reasons={})
    _, foreign_hash = kb_foreign.verify()

    case_ekb = copy.deepcopy(case_ungrounded)
    case_ekb["clinician_approval"]["approved_by"] = reviewer
    case_ekb["artifacts"] = [
        {"id": "approved_plan", "kind": "decision_approved", "version": 1, "state": "approved", "depends_on": []}
    ]
    case_ekb["notes"] = f"EKB verified events=2, last_hash={real_hash}"

    # 2a. Missing linked KB path -> strict 1e-6 mm fails closed!
    with pytest.raises(ReportPDFError, match="platform_lps"):
        generate_report_pdf(case_ekb, tmp_path / "ekb_no_link.pdf", require_approved=True)
    assert not (tmp_path / "ekb_no_link.pdf").exists()

    # 2b. Valid linked KB path + exact recorded Y+0.25 pose passes without drill protocol
    ekb_out = generate_report_pdf(
        case_ekb, tmp_path / "grounded_ekb_shift.pdf", require_approved=True, knowledge_base_path=kb.path
    )
    assert ekb_out.is_file()

    # 2c. All 10 forged/empty/malformed/foreign hashes MUST fail closed even with linked KB path
    for idx, bad_note in enumerate(
        (
            "EKB verified events=2, last_hash=",
            "EKB verified events=2, last_hash=   ",
            "EKB verified events=2, last_hash=?bogus!",
            "EKB verified events=2, last_hash=" + ("a" * 63),
            "EKB verified events=2, last_hash=" + ("g" * 64),
            "EKB verified events=2, last_hash=" + ("a" * 65),
            "EKB verified events=2, last_hash=" + ("0" * 64),
            f"EKB verified events=2, last_hash={foreign_hash}",
            "EKB last_hash=",
            "NOEKB xlast_hash=bogus",
        )
    ):
        bad_h_case = copy.deepcopy(case_ekb)
        bad_h_case["notes"] = bad_note
        for kb_candidate in (kb.path, kb_foreign.path):
            out_bad = tmp_path / f"bad_hash_{idx}_{kb_candidate.parent.parent.name}.pdf"
            with pytest.raises(ReportPDFError, match="platform_lps"):
                generate_report_pdf(bad_h_case, out_bad, require_approved=True, knowledge_base_path=kb_candidate)
            assert not out_bad.exists()

    # 2d. Shifting along X +0.25 instead of recorded Y +0.25 MUST fail closed even with real hash & real KB!
    case_ekb_wrong_dir = copy.deepcopy(case_ekb)
    case_ekb_wrong_dir["implant"]["platform_lps"] = [0.25, 0.0, -21.0]
    case_ekb_wrong_dir["implant"]["apex_lps"] = [0.25, 0.0, -31.0]
    with pytest.raises(ReportPDFError, match="platform_lps"):
        generate_report_pdf(
            case_ekb_wrong_dir, tmp_path / "ekb_wrong_dir.pdf", require_approved=True, knowledge_base_path=kb.path
        )
    assert not (tmp_path / "ekb_wrong_dir.pdf").exists()

    # 2e. Even with verified EKB: drill protocol, >recorded shift, or axis tilt MUST fail closed
    with pytest.raises(ReportPDFError, match="platform_lps"):
        generate_report_pdf(
            case_ekb,
            tmp_path / "grounded_ekb_with_drill.pdf",
            require_approved=True,
            drilling_sequence=seq,
            knowledge_base_path=kb.path,
        )
    case_ekb_tilt = copy.deepcopy(case_ekb)
    case_ekb_tilt["implant"]["axis_lps"] = [1.0, 0.0, 0.0]
    case_ekb_tilt["implant"]["apex_lps"] = [10.0, 0.25, -21.0]
    with pytest.raises(ReportPDFError, match="axis_lps"):
        generate_report_pdf(
            case_ekb_tilt, tmp_path / "grounded_ekb_tilt.pdf", require_approved=True, knowledge_base_path=kb.path
        )
    assert not (tmp_path / "grounded_ekb_with_drill.pdf").exists()
    assert not (tmp_path / "grounded_ekb_tilt.pdf").exists()

    # 2f. AUDIT-V241R4 P1-4: equal-pose cases with EKB link/reference MUST STILL verify EKB chain & poses!
    #   (i) R16-like edited case reverted Y 0.25 -> 0 (implant == selected_plan, disagrees with EKB approved_plan)
    case_ekb_reverted = copy.deepcopy(case_ekb)
    case_ekb_reverted["implant"]["platform_lps"] = list(base_plan_obj.platform_lps)
    case_ekb_reverted["implant"]["apex_lps"] = list(base_plan_obj.apex_lps)
    with pytest.raises(ReportPDFError, match="EKB"):
        generate_report_pdf(
            case_ekb_reverted, tmp_path / "ekb_reverted.pdf", require_approved=True, knowledge_base_path=kb.path
        )
    assert not (tmp_path / "ekb_reverted.pdf").exists()

    #   (ii) Both implant AND selected option mutated simultaneously to X +0.25 (disagrees with EKB proposal & review)
    case_ekb_both_x = copy.deepcopy(case_ekb)
    case_ekb_both_x["implant"]["platform_lps"] = [0.25, 0.0, -21.0]
    case_ekb_both_x["implant"]["apex_lps"] = [0.25, 0.0, -31.0]
    case_ekb_both_x["options"][0]["plan"]["platform_lps"] = [0.25, 0.0, -21.0]
    with pytest.raises(ReportPDFError, match="EKB"):
        generate_report_pdf(
            case_ekb_both_x, tmp_path / "ekb_both_x.pdf", require_approved=True, knowledge_base_path=kb.path
        )
    assert not (tmp_path / "ekb_both_x.pdf").exists()

    #   (iii) R46-like accepted case (implant == selected_plan): valid exports cleanly, while 1-byte tamper,
    #         fake KB, wrong hash (from edited case), or simultaneous X+0.25 mutation MUST all fail closed
    #         across auto (<case_id>/plan/ekb.jsonl), explicit, and api paths.
    acc_dir = tmp_path / "IVN-SYNTH-ACC-046"
    (acc_dir / "plan").mkdir(parents=True)
    (acc_dir / "exports").mkdir(parents=True)
    kb_acc = KnowledgeBase.for_case(acc_dir)
    assert kb_acc.path.name == "ekb.jsonl"
    rid_a = kb_acc.record_proposal(case_ref="IVN-SYNTH-ACC-046", site_fdi=46, candidates=[cand], result=dres, config=dcfg)
    kb_acc.record_review(
        rid_a, reviewer=reviewer, verdict="accepted", base_candidate_id=cand.id, approved_plan=base_plan_obj, reasons={}
    )
    _, acc_hash = kb_acc.verify()

    case_acc = _case_matching_plan()
    case_acc["case_id"] = "IVN-SYNTH-ACC-046"
    case_acc["clinician_approval"]["approved_by"] = reviewer
    case_acc["artifacts"] = [
        {"id": "approved_plan", "kind": "decision_approved", "version": 1, "state": "approved", "depends_on": []}
    ]
    case_acc["notes"] = f"EKB verified events=2, last_hash={acc_hash}"
    acc_json = acc_dir / "exports" / "case_acc.json"
    acc_json.write_text(json.dumps(case_acc, ensure_ascii=False), encoding="utf-8")

    # Control: valid accepted case exports via auto discovery (<case_dir>/plan/ekb.jsonl)
    acc_ok = generate_report_pdf_from_file(acc_json, acc_dir / "exports" / "acc_ok.pdf", require_approved=True)
    assert acc_ok.is_file()

    # Simultaneous X+0.25 shift on accepted case -> blocked
    case_acc_both_x = copy.deepcopy(case_acc)
    case_acc_both_x["implant"]["platform_lps"] = [0.25, 0.0, -21.0]
    case_acc_both_x["implant"]["apex_lps"] = [0.25, 0.0, -31.0]
    case_acc_both_x["options"][0]["plan"]["platform_lps"] = [0.25, 0.0, -21.0]
    with pytest.raises(ReportPDFError, match="EKB"):
        generate_report_pdf(
            case_acc_both_x, tmp_path / "acc_both_x.pdf", require_approved=True, knowledge_base_path=kb_acc.path
        )
    assert not (tmp_path / "acc_both_x.pdf").exists()

    # Wrong hash (from edited case) on accepted case -> blocked
    case_acc_wrong_hash = copy.deepcopy(case_acc)
    case_acc_wrong_hash["notes"] = f"EKB verified events=2, last_hash={real_hash}"
    wrong_h_json = acc_dir / "exports" / "case_acc_wrong_hash.json"
    wrong_h_json.write_text(json.dumps(case_acc_wrong_hash, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ReportPDFError, match="EKB"):
        generate_report_pdf_from_file(wrong_h_json, acc_dir / "exports" / "acc_wh.pdf", require_approved=True)
    assert not (acc_dir / "exports" / "acc_wh.pdf").exists()

    # Fake KB containing only {"hash": acc_hash} -> blocked
    fake_kb = tmp_path / "fake_ekb.jsonl"
    fake_kb.write_text(json.dumps({"hash": acc_hash}) + "\n", encoding="utf-8")
    with pytest.raises(ReportPDFError, match="EKB"):
        generate_report_pdf(case_acc, tmp_path / "acc_fake.pdf", require_approved=True, knowledge_base_path=fake_kb)
    assert not (tmp_path / "acc_fake.pdf").exists()

    # 1-byte tamper in ekb.jsonl (review line reviewer char flipped to 'Z') -> blocked across auto, explicit, api
    raw_lines = kb_acc.path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2 and reviewer in raw_lines[1]
    tampered_line = raw_lines[1].replace("SYNTHETIC-REVIEWER-1", "ZYNTHETIC-REVIEWER-1", 1)
    kb_acc.path.write_text(raw_lines[0] + "\n" + tampered_line + "\n", encoding="utf-8")
    for tag, call in (
        ("auto", lambda out: generate_report_pdf_from_file(acc_json, out, require_approved=True)),
        ("explicit", lambda out: generate_report_pdf_from_file(acc_json, out, require_approved=True, knowledge_base_path=kb_acc.path)),
        ("api", lambda out: generate_report_pdf(case_acc, out, require_approved=True, knowledge_base_path=kb_acc.path)),
    ):
        out_t = tmp_path / f"acc_tamper_{tag}.pdf"
        with pytest.raises(ReportPDFError, match="EKB"):
            call(out_t)
        assert not out_t.exists()

    case_apex = _case_matching_plan()
    case_apex["implant"].pop("axis_lps", None)
    case_apex["implant"]["apex_lps"] = [10.0, 0.0, -21.0]
    with pytest.raises(GuideError, match="mâu thuẫn"):
        build_k14_sections(case_apex)
    with pytest.raises(GuideError, match="mâu thuẫn"):
        build_k14_sections(case_apex, drilling_sequence=seq)
    with pytest.raises(ReportPDFError, match="mâu thuẫn"):
        generate_report_pdf(case_apex, tmp_path / "conflict_apex.pdf", drilling_sequence=seq)
    assert not (tmp_path / "conflict_apex.pdf").exists()

    # 3. AUDIT-V241R P1-4: site_fdi=46 vs single implant_sites[0].fdi=16 fails closed WITH and WITHOUT drill protocol
    case_fdi = _case_matching_plan()
    case_fdi["implant_sites"] = [
        {
            "fdi": 16,
            "option_id": case_fdi["decision"]["selected_option_id"],
            "plan": copy.deepcopy(case_fdi["options"][0]["plan"]),
            "metrics": {},
        }
    ]
    validate_case(case_fdi)
    with pytest.raises(GuideError, match="FDI"):
        build_k14_sections(case_fdi)
    with pytest.raises(ReportPDFError, match="FDI"):
        generate_report_pdf(case_fdi, tmp_path / "conflict_fdi_default.pdf", require_approved=True)
    with pytest.raises(ReportPDFError, match="FDI"):
        generate_report_pdf(case_fdi, tmp_path / "conflict_fdi_seq.pdf", require_approved=True, drilling_sequence=seq)
    assert not (tmp_path / "conflict_fdi_default.pdf").exists()
    assert not (tmp_path / "conflict_fdi_seq.pdf").exists()

    # 4. Generic draft PDF (require_approved=False) carries Vietnamese BẢN NHÁP / CHƯA DUYỆT banner
    draft_case = _case_matching_plan()
    draft_case["review_status"] = "draft_ai"
    draft_case["clinician_approval"]["status"] = "pending"
    draft_case["clinician_approval"]["approved_by"] = None
    draft_case["clinician_approval"]["approved_at"] = None
    draft_out = generate_report_pdf(draft_case, tmp_path / "generic_draft.pdf", require_approved=False, drilling_sequence=seq)
    draft_txt = _flat_pdf_text(draft_out.read_bytes())
    assert "BẢN NHÁP" in draft_txt and "CHƯA DUYỆT" in draft_txt


def test_p2_1_blocked_title_and_tiny_positive_collar_formatting():
    """AUDIT-V241 P2-1: blocked title never says ESTIMATED; tiny positive collars never display as 0/0.0 mm."""
    blocked_sec = build_drill_protocol_section(None, status_code=DRILL_CODE_MISSING_KIT, site_fdi=46)
    assert "BLOCKED" in blocked_sec["title"] and "MISSING_KIT" in blocked_sec["title"]
    assert "ESTIMATED" not in blocked_sec["title"]

    # 1. Collar = 0.04 mm
    sim_plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none", catalog_ref="sim-I")
    kit_004 = replace(
        KIT_SIM,
        available_drill_lengths_mm=(17.54, 26.0),
        drills=(replace(KIT_SIM.drills[0], working_length_mm=17.54), *KIT_SIM.drills[1:]),
    )
    seq_004 = _sequence(sim_plan, SLEEVE_PLAIN, kit_004)
    sec_004 = build_drill_protocol_section(seq_004, site_fdi=46)
    summary_004 = {i["label"]: i["value"] for i in sec_004["items"]}["Offset cữ khoan (chiều cao cữ)"]
    assert "B1: 0.04 mm" in summary_004 and "0.0 mm" not in summary_004
    assert build_drill_protocol_table(seq_004)["rows"][0][7] == "0.04"

    # 2. Collar = +1 ULP above 17.5 mm (~3.55e-15 mm)
    ulp_len = float(np.nextafter(17.5, np.inf))
    kit_ulp = replace(
        KIT_SIM,
        available_drill_lengths_mm=(ulp_len, 26.0),
        drills=(replace(KIT_SIM.drills[0], working_length_mm=ulp_len), *KIT_SIM.drills[1:]),
    )
    seq_ulp = _sequence(sim_plan, SLEEVE_PLAIN, kit_ulp)
    sec_ulp = build_drill_protocol_section(seq_ulp, site_fdi=46)
    summary_ulp = {i["label"]: i["value"] for i in sec_ulp["items"]}["Offset cữ khoan (chiều cao cữ)"]
    row_ulp = build_drill_protocol_table(seq_ulp)["rows"][0][7]
    assert row_ulp != "0" and "e-" in row_ulp
    assert "0.0 mm" not in summary_ulp and "e-" in summary_ulp


def test_p2_2_long_table_repeats_headers_and_wraps_unbroken_cells(tmp_path: Path):
    """AUDIT-V241 P2-2: multi-page tables repeat headers and hard-wrap 180-char unbroken tokens within A4."""
    long_tok = "A" * 180
    rows = [[str(i), f"step-{i}", long_tok if i == 1 else "ok"] for i in range(1, 140)]
    secs = [
        {
            "id": "t",
            "title": "Long Table Test",
            "notes": [],
            "items": [],
            "tables": [
                {
                    "title": "Many Rows",
                    "headers": ["COL_IDX", "COL_NAME", "COL_VAL"],
                    "col_widths": [0.15, 0.25, 0.60],
                    "rows": rows,
                }
            ],
        }
    ]
    # 1. Pure-Python fallback: header repeats on every page, max line fits within A4 margins
    out_fb = _render_sections_pdf_pure_python(secs, "CASE-P22", tmp_path / "long_fb.pdf")
    raw_fb = out_fb.read_bytes()
    lines_fb = extract_pdf_text_lines(raw_fb)
    n_pages_fb = raw_fb.count(b"/Type /Page ")
    hdr_fb = sum(1 for ln in lines_fb if ln == "COL_IDX | COL_NAME | COL_VAL")
    assert n_pages_fb >= 2 and hdr_fb == n_pages_fb
    for ln in lines_fb:
        assert 34.0 + len(ln) * 0.60 * 7.2 <= 595.28 - 34.0 + 1e-6

    # 2. Matplotlib renderer: header repeats on every page
    out_mpl = render_sections_pdf(secs, "CASE-P22", tmp_path / "long_mpl.pdf")
    raw_mpl = out_mpl.read_bytes()
    lines_mpl = extract_pdf_text_lines(raw_mpl)
    n_pages_mpl = raw_mpl.count(b"/Type /Page\n") + raw_mpl.count(b"/Type /Page ")
    hdr_mpl = sum(1 for ln in lines_mpl if ln.strip() == "COL_IDX")
    assert n_pages_mpl >= 2 and hdr_mpl == n_pages_mpl

    # 3. AUDIT-V241R P2-2: narrow 8-col drill ref cell wraps 24 W and 180 W inside its own cell (no overlap onto pilot)
    drill_headers = [
        "Bước", "Mã mũi", "Loại", "Ø (mm)", "Dài làm việc (mm)",
        "Sâu danh định (mm)", "Sâu tới chóp mũi (mm)", "Cao cữ (mm)",
    ]
    drill_cw = [0.07, 0.15, 0.12, 0.09, 0.14, 0.16, 0.16, 0.11]
    for n_w in (24, 180):
        dsecs = [{
            "id": "d",
            "title": "Drill Narrow Cell",
            "notes": [],
            "items": [],
            "tables": [{
                "title": "T",
                "headers": drill_headers,
                "col_widths": drill_cw,
                "rows": [["1", "W" * n_w, "pilot", "2", "18", "17", "17.5", "0.5"]],
            }],
        }]
        out_w = render_sections_pdf(dsecs, "CASE-W", tmp_path / f"drill_w_{n_w}.pdf")
        lines_w = extract_pdf_text_lines(out_w.read_bytes())
        w_lines = [ln.strip() for ln in lines_w if ln.strip() and set(ln.strip()) == {"W"}]
        assert sum(len(ln) for ln in w_lines) == n_w
        # Each wrapped W chunk in col 1 (0.15 width -> 72.6 pt) must stay <= 15 W chars (< 67 pt at 4.5 pt)
        assert all(len(ln) <= 15 for ln in w_lines), w_lines


def test_p2_3_pose_tolerance_matches_editpose_same_as():
    """AUDIT-V241 P2-3: diagonal 0.8e-6 mm shift (norm 1.13e-6 > 1e-6) must disagree in BOTH EditPose and sequence check."""
    pose = EditPose((16.0, 16.0, 16.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="VEND-4010")
    shifted_out = EditPose((16.0 + 0.8e-6, 16.0 + 0.8e-6, 16.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="VEND-4010")
    shifted_in = EditPose((16.0 + 0.6e-6, 16.0 + 0.6e-6, 16.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="VEND-4010")
    assert pose.same_as(shifted_out) is False
    assert pose.same_as(shifted_in) is True

    seq_out = _sequence(
        ImplantPlan("standard", 4.0, 10.0, shifted_out.platform_lps, shifted_out.axis_lps, "none", catalog_ref="VEND-4010"),
        SLEEVE_PLAIN,
        KIT_VENDOR,
    )
    seq_in = _sequence(
        ImplantPlan("standard", 4.0, 10.0, shifted_in.platform_lps, shifted_in.axis_lps, "none", catalog_ref="VEND-4010"),
        SLEEVE_PLAIN,
        KIT_VENDOR,
    )
    assert real_plan._validate_sequence_for_pose(pose, seq_out, allow_uncataloged_pose=False) is not None
    assert real_plan._validate_sequence_for_pose(pose, seq_in, allow_uncataloged_pose=False) is None


def test_draft_report_wiring_real_demo_qt_html_and_pure_python_fallback(tmp_path: Path, monkeypatch):
    """Real anonymized demo bundle in demo_mode accepts V2-03 kit across matplotlib, Qt HTML, and fallback PDF."""
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "missing_price.json"))
    session = shell_logic.ShellSession(workflow_mode="demo")
    session.load_real_bundle(_synthetic_bundle("lower", data_kind=REAL_DATA_KIND, case_key="real_lower"))
    pose = EditPose((16.0, 16.0, 16.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    session.draft_implant_pose = pose
    before = _graph_snap(session)

    sim_plan = ImplantPlan("standard", 4.0, 10.0, pose.platform_lps, pose.axis_lps, "none", catalog_ref="sim-I")
    sim_review = _review(sim_plan, SLEEVE_PLAIN, KIT_SIM)

    # A. Matplotlib PDF
    pdf_ok = session.export_draft_report(
        tmp_path / "ok_mpl",
        drill_protocol_inputs=(sim_plan, SLEEVE_PLAIN, KIT_SIM, sim_review),
    )
    txt_ok = _flat_pdf_text(pdf_ok.read_bytes())
    for marker in (
        "SYNTH-V241-LOWER",
        "ESTIMATED",
        "RESEARCH ONLY",
        "NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG",
        "17.0 mm / 17.5 mm",
        "sim-P",
        "pilot",
        "sim-T",
        "twist",
        "sim-F",
        "final",
        "0.5",
        "8.5",
    ):
        assert marker in txt_ok

    # B. Qt QPrinter HTML path renders <table> with headers & all 3 drill steps
    printer, doc = Mock(), Mock()
    printer.setOutputFileName.side_effect = lambda name: Path(name).write_bytes(b"%PDF-1.4\n%%EOF")
    monkeypatch.setitem(
        sys.modules,
        "qt",
        NS(QPrinter=Mock(return_value=printer), QTextDocument=lambda: doc, QFont=Mock()),
    )
    session.export_draft_report(
        tmp_path / "ok_qt",
        drill_protocol_inputs=(sim_plan, SLEEVE_PLAIN, KIT_SIM, sim_review),
    )
    rendered_html = doc.setHtml.call_args.args[0]
    for marker in ("<table", "<thead>", "</thead>", "<tbody>", "</tbody>", "<th", "<td", "sim-P", "sim-T", "sim-F", "17.0 mm / 17.5 mm", "ESTIMATED", "RESEARCH ONLY"):
        assert marker in rendered_html

    # C. PythonSlicer simulation: stub qt + missing matplotlib -> pure-Python PDF 1.4 fallback
    monkeypatch.setitem(sys.modules, "qt", NS())
    for mod_name in list(sys.modules):
        if mod_name == "matplotlib" or mod_name.startswith("matplotlib."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    pdf_fb = session.export_draft_report(
        tmp_path / "ok_fallback",
        drill_protocol_inputs=(sim_plan, SLEEVE_PLAIN, KIT_SIM, sim_review),
    )
    txt_fb = _flat_pdf_text(pdf_fb.read_bytes())
    for marker in (
        "SYNTH-V241-LOWER",
        "CHƯA DUYỆT",
        "ESTIMATED",
        "RESEARCH ONLY",
        "NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG",
        "17.0 mm / 17.5 mm",
        "sim-P",
        "pilot",
        "sim-T",
        "twist",
        "sim-F",
        "final",
    ):
        assert marker in txt_fb

    # generate_report_pdf STILL enforces matplotlib requirement
    with pytest.raises(ReportPDFError, match="matplotlib"):
        generate_report_pdf(_case_matching_plan(), tmp_path / "no_mpl.pdf")

    assert _graph_snap(session) == before and not session.gate.can_export_report()


def test_tampered_sequence_and_real_report_sections_fail_closed(tmp_path: Path, monkeypatch):
    seq = _sequence()
    case = _case_matching_plan()
    for bad_seq in (
        replace(seq, status="approved"),
        replace(seq, requires_doctor_confirmation=False),
        replace(seq, steps=seq.steps[::-1]),
    ):
        with pytest.raises(ReportPDFError):
            generate_report_pdf(case, tmp_path / "tampered.pdf", drilling_sequence=bad_seq)
        assert not (tmp_path / "tampered.pdf").exists()

    with pytest.raises(ReportPDFError):
        build_report_sections(case, drilling_sequence=seq, drill_protocol_status_code=DRILL_CODE_MISSING_KIT)
    with pytest.raises(GuideError):
        build_drill_protocol_section(seq, status_code=DRILL_CODE_MISSING_KIT)

    # build_real_report_sections rejects simulated kit directly
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(tmp_path / "no_cat.json"))
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "no_price.json"))
    session = shell_logic.ShellSession(workflow_mode="audit")
    session.demo_bundle = _synthetic_bundle("lower", data_kind=CLINIC_DATA_KIND, case_key="clinic_lower_002")
    pose = EditPose((16.0, 16.0, 16.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="sim-I")
    sim_seq = _sequence(
        ImplantPlan("standard", 4.0, 10.0, pose.platform_lps, pose.axis_lps, "none", catalog_ref="sim-I"),
        SLEEVE_PLAIN,
        KIT_SIM,
    )
    approved_stub = NS(source_sha256_16="abc123", values={}, provenance={})
    report_stub = NS(lines_vi=lambda: ["KẾT LUẬN: UNKNOWN"])
    secs_sim = real_plan.build_real_report_sections(session, pose, report_stub, approved_stub, drilling_sequence=sim_seq)
    drill_sim = [s for s in secs_sim if s["id"] == "drill_protocol"][0]
    assert drill_sim["status"] == DRILL_STATUS_BLOCKED
    assert drill_sim["status_code"] == DRILL_CODE_SIMULATED_FORBIDDEN
    assert drill_sim["tables"] == []


def test_so3_pose_invariance_in_drill_protocol_pdf(tmp_path: Path):
    base_seq = _sequence()
    for idx, rot in enumerate(Rotation.random(3, random_state=41).as_matrix()):
        tf = np.eye(4)
        tf[:3, :3] = rot
        tf[:3, 3] = (13.0 * (idx + 1), -7.0, 5.5)
        frames.assert_rigid(tf)
        rot_plat = tuple(float(x) for x in frames.apply(tf, PLAN.platform_lps)[0])
        rot_axis = tuple(float(x) for x in (rot @ np.asarray(PLAN.axis_lps)))
        rot_plan = replace(PLAN, platform_lps=rot_plat, axis_lps=rot_axis)
        rot_seq = _sequence(rot_plan, SLEEVE_LIP, KIT_LIP)
        assert rot_seq.steps == base_seq.steps
        rot_case = _case_matching_plan(rot_plan)
        pdf = generate_report_pdf(rot_case, tmp_path / f"so3_{idx}.pdf", drilling_sequence=rot_seq)
        txt = _flat_pdf_text(pdf.read_bytes())
        assert "18.5 mm / 19.0 mm" in txt and "B1: 1.0 mm" in txt and "B2: 3.0 mm" in txt
        with pytest.raises(ReportPDFError):
            build_report_sections(rot_case, drilling_sequence=base_seq)

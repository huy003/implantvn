"""V2-41 tests: drill protocol wired into K14, surgical draft PDF, and real report gates.

100% SYNTHETIC data — no PHI, no hardcoded OS paths.
"""
from __future__ import annotations

import copy
import re
import sys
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
from ImplantVNLib.logic.real_sample import CLINIC_DATA_KIND, RealSampleBundle  # noqa: E402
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
    DRILL_CODE_INVALID_KIT,
    DRILL_CODE_MISSING_KIT,
    DRILL_STATUS_BLOCKED,
    build_drill_protocol_section,
    build_k14_sections,
    resolve_drill_protocol_section,
)
from ivn.report_pdf import (  # noqa: E402
    REPORT_DISCLAIMER,
    SAFE_NARRATIVE_FALLBACK,
    ReportPDFError,
    build_report_sections,
    extract_pdf_text_lines,
    generate_report_pdf,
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


def _synthetic_bundle(jaw: str = "lower", *, data_kind: str = "SYNTHETIC_TEST") -> RealSampleBundle:
    shape = (32, 32, 32)
    lower = jaw == "lower"
    bone = np.ones(shape, dtype=bool)
    structure = np.zeros(shape, dtype=bool)
    structure[8:24, 8:24, 14:18] = True
    return RealSampleBundle(
        case_key=f"real_{jaw}",
        case_id=f"SYNTH-V241-{jaw.upper()}",
        pathway="mandible" if lower else "maxilla",
        data_kind=data_kind,
        disclaimer_vi="PHANTOM TỔNG HỢP — CHỈ DÙNG KIỂM THỬ",
        volume_data=np.zeros(shape, dtype=np.int16),
        volume_affine_lps=np.eye(4),
        meshes=[],
        locks={},
        meta={"dims_kji": list(shape), "spacing_mm": [1.0, 1.0, 1.0], "source_kind": "synthetic", "meshes": []},
        masks={
            "mandible" if lower else "maxilla_skull": bone,
            "mandibular_canal" if lower else "maxillary_sinus": structure,
        },
    )


def test_k14_and_pdf_with_valid_drill_protocol_extracts_exact_steps_and_labels(tmp_path: Path):
    seq = _sequence()
    case = _case_matching_plan()
    snapshot = copy.deepcopy(case)

    # Backward compatibility with V2-29 default build_k14_sections(case, drilling_sequence=seq)
    old_k14 = build_k14_sections(case)
    v229_k14 = build_k14_sections(case, drilling_sequence=seq)
    popped = v229_k14[0]["tables"].pop()
    assert v229_k14 == old_k14 and popped["status"] == "ESTIMATED"

    # Dedicated section mode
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
    flat_sec = " ".join(sec["notes"] + [i["value"] for i in sec["items"]])
    assert "BLOCKED" in flat_sec and expected_code in flat_sec
    assert "RESEARCH ONLY" in flat_sec and "NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG" in flat_sec
    for fabricated in ("D-PILOT", "D-TWIST", "D-FINAL", "18.5 mm", "19.0 mm"):
        assert fabricated not in flat_sec

    case = _case_matching_plan()
    out = generate_report_pdf(
        case,
        tmp_path / f"blocked_{expected_code}.pdf",
        drill_protocol_blocked_reason=sec["blocked_reason"],
        drill_protocol_status_code=sec["status_code"],
    )
    txt = _flat_pdf_text(out.read_bytes())
    assert "BLOCKED" in txt and expected_code in txt
    assert "RESEARCH ONLY" in txt and "NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG" in txt
    for fabricated in ("D-PILOT", "D-TWIST", "D-FINAL", "18.5 mm", "19.0 mm"):
        assert fabricated not in txt


def test_include_drill_protocol_without_sequence_defaults_to_missing_kit(tmp_path: Path):
    case = _case_matching_plan()
    out = generate_report_pdf(case, tmp_path / "missing_kit.pdf", include_drill_protocol=True)
    txt = _flat_pdf_text(out.read_bytes())
    assert "BLOCKED" in txt and "MISSING_KIT" in txt and "RESEARCH ONLY" in txt


def test_tampered_sequence_or_mismatched_pose_rejected_fail_closed(tmp_path: Path):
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

    # Contradictory arguments fail closed
    with pytest.raises(ReportPDFError):
        build_report_sections(case, drilling_sequence=seq, drill_protocol_blocked_reason="x")
    with pytest.raises(GuideError):
        build_drill_protocol_section(seq, blocked_reason="x")

    # Pose mismatch fail closed
    moved_case = copy.deepcopy(case)
    moved_case["options"][0]["plan"]["platform_lps"] = [5.0, 0.0, -21.0]
    with pytest.raises(ReportPDFError):
        build_report_sections(moved_case, drilling_sequence=seq)


def test_report_guard_and_require_export_never_bypassed(tmp_path: Path, monkeypatch):
    seq = _sequence()
    case = _case_matching_plan()

    # 1. report_guard still catches fabricated drill numbers / HU in narrative_text
    fabricated_narrative = "Răng 46 khoan sâu 99.5 mm với mũi 22 mm, mật độ 850 HU."
    sections = build_report_sections(case, drilling_sequence=seq, narrative_text=fabricated_narrative)
    narr = [s for s in sections if s["id"] == "narrative"][0]
    assert narr["fallback_used"] is True
    assert narr["notes"] == [SAFE_NARRATIVE_FALLBACK]
    assert "99.5" not in " ".join(narr["notes"])
    assert "850" not in " ".join(narr["notes"])

    # 2. require_approved=True still refuses unapproved case even with valid drilling_sequence
    draft_case = copy.deepcopy(case)
    draft_case["review_status"] = "draft_ai"
    with pytest.raises(ReportPDFError, match="require_approved"):
        generate_report_pdf(draft_case, tmp_path / "unapproved.pdf", require_approved=True, drilling_sequence=seq)
    assert not (tmp_path / "unapproved.pdf").exists()

    # 3. _require_export / export_real_report remain strictly fail-closed on unapproved session
    monkeypatch.setenv(real_unlock.ENV_UNLOCK_FILE, str(tmp_path / "no_unlock.json"))
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(tmp_path / "no_catalog.json"))
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "no_price.json"))
    session = shell_logic.ShellSession(workflow_mode="demo")
    session.load_real_bundle(_synthetic_bundle("lower"))
    pose = EditPose((16.0, 16.0, 16.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    session.draft_implant_pose = pose
    for actor in ("BAC-SI-TAI-MAY", "SYNTHETIC-REVIEWER-1", "ai", "agent", "gemini"):
        with pytest.raises(WorkflowGateError):
            real_plan.export_real_report(session, tmp_path, actor)
        with pytest.raises(WorkflowGateError):
            session.export_demo_report(tmp_path, actor)
    assert not list(tmp_path.glob("*APPROVED_VALUES.pdf"))

    # 4. build_real_report_sections without verified real kit is BLOCKED (MISSING_KIT), never simulated
    approved_stub = NS(source_sha256_16="abc123", values={}, provenance={})
    report_stub = NS(lines_vi=lambda: ["KẾT LUẬN: UNKNOWN"])
    real_secs_missing = real_plan.build_real_report_sections(session, pose, report_stub, approved_stub)
    drill_missing = [s for s in real_secs_missing if s["id"] == "drill_protocol"][0]
    assert drill_missing["status"] == DRILL_STATUS_BLOCKED
    assert drill_missing["status_code"] == DRILL_CODE_MISSING_KIT
    assert drill_missing["tables"] == []

    # 5. build_real_report_sections with matching sequence shows ESTIMATED table; mismatched pose -> BLOCKED
    sim_plan = replace(PLAN, platform_lps=pose.platform_lps, axis_lps=pose.axis_lps, catalog_ref="sim-I")
    sim_seq = _sequence(sim_plan, SLEEVE_PLAIN, KIT_SIM)
    real_secs_ok = real_plan.build_real_report_sections(
        session, pose, report_stub, approved_stub, drilling_sequence=sim_seq
    )
    drill_ok = [s for s in real_secs_ok if s["id"] == "drill_protocol"][0]
    assert drill_ok["status"] == "ESTIMATED" and len(drill_ok["tables"][0]["rows"]) == 3

    wrong_pose = pose.replaced(platform_lps=(20.0, 16.0, 16.0))
    real_secs_bad = real_plan.build_real_report_sections(
        session, wrong_pose, report_stub, approved_stub, drilling_sequence=sim_seq
    )
    drill_bad = [s for s in real_secs_bad if s["id"] == "drill_protocol"][0]
    assert drill_bad["status"] == DRILL_STATUS_BLOCKED
    assert drill_bad["status_code"] == DRILL_CODE_INVALID_KIT
    assert drill_bad["tables"] == []


def test_draft_report_wiring_qt_html_and_pure_python_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "missing_price.json"))
    session = shell_logic.ShellSession(workflow_mode="demo")
    session.load_real_bundle(_synthetic_bundle("lower"))
    pose = EditPose((16.0, 16.0, 16.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    session.draft_implant_pose = pose
    graph_before = (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    )

    # A. Without kit on synthetic bundle -> BLOCKED / MISSING_KIT in draft PDF
    pdf_missing = session.export_draft_report(tmp_path / "missing")
    txt_missing = _flat_pdf_text(pdf_missing.read_bytes())
    assert "BLOCKED" in txt_missing and "MISSING_KIT" in txt_missing
    assert "sim-P" not in txt_missing and "17.5 mm" not in txt_missing

    # B. Explicit valid kit matching pose -> 3 steps (17.0 / 17.5 mm) in matplotlib PDF
    sim_plan = ImplantPlan("standard", 4.0, 10.0, pose.platform_lps, pose.axis_lps, "none", catalog_ref="sim-I")
    sim_review = _review(sim_plan, SLEEVE_PLAIN, KIT_SIM)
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
        assert marker in txt_ok, f"Missing {marker!r} in draft matplotlib PDF"

    # C. Qt QPrinter HTML path renders <table> with headers & all 3 drill steps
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
    for marker in ("<table", "<th", "<td", "sim-P", "sim-T", "sim-F", "17.0 mm / 17.5 mm", "ESTIMATED", "RESEARCH ONLY"):
        assert marker in rendered_html

    # D. PythonSlicer simulation: stub qt (no QPrinter) + missing matplotlib -> pure-Python PDF 1.4 fallback
    monkeypatch.setitem(sys.modules, "qt", NS())
    for mod_name in list(sys.modules):
        if mod_name == "matplotlib" or mod_name.startswith("matplotlib."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    pdf_fb = session.export_draft_report(
        tmp_path / "ok_fallback",
        drill_protocol_inputs=(sim_plan, SLEEVE_PLAIN, KIT_SIM, sim_review),
    )
    raw_fb = pdf_fb.read_bytes()
    txt_fb = _flat_pdf_text(raw_fb)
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
        "0.5",
        "8.5",
    ):
        assert marker in txt_fb, f"Missing {marker!r} in pure-Python fallback PDF"

    # generate_report_pdf STILL enforces matplotlib requirement (no silent fallback on formal K14 API)
    with pytest.raises(ReportPDFError, match="matplotlib"):
        generate_report_pdf(_case_matching_plan(), tmp_path / "no_mpl.pdf")

    # E. Clinic case never falls back to simulated kit
    clinic_session = shell_logic.ShellSession(workflow_mode="demo")
    clinic_bundle = _synthetic_bundle("lower", data_kind=CLINIC_DATA_KIND)
    clinic_bundle.meta["clinic_identity_verified"] = True
    clinic_session.demo_bundle = clinic_bundle
    clinic_session.draft_implant_pose = pose
    clinic_pdf = clinic_session.export_draft_report(tmp_path / "clinic")
    clinic_txt = _flat_pdf_text(clinic_pdf.read_bytes())
    assert "BLOCKED" in clinic_txt and "MISSING_KIT" in clinic_txt and "sim-P" not in clinic_txt

    # ReviewGraph remains completely untouched
    graph_after = (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    )
    assert graph_after == graph_before and not session.gate.can_export_report()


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
        # Cross-matching rotated case with unrotated sequence must fail closed
        with pytest.raises(ReportPDFError):
            build_report_sections(rot_case, drilling_sequence=base_seq)

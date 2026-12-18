"""V2-41 verification on real_lower and real_upper in PythonSlicer and Slicer 5.8.1.

Run with:
  PythonSlicer scripts/slicer_report_drill_pdf_check.py
  Slicer --no-splash --no-main-window --additional-module-paths slicer/ImplantVN \
      --python-script scripts/slicer_report_drill_pdf_check.py

Requires IMPLANTVN_DEMO_BUNDLE_DIR pointing to prepared local demo bundles.
No clinical approval is performed; ReviewGraph remains unchanged.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback

import numpy as np

GUI = hasattr(sys.modules.get("slicer"), "mrmlScene")
if GUI:
    import slicer

    ROOT = Path(slicer.modules.implantvn.path).resolve().parents[2]
else:
    ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "slicer" / "ImplantVN")]

import ivn
from ImplantVNLib.logic import real_plan, real_sample, reg_step, shell_logic
from ImplantVNLib.logic.implant_edit import EditPose
from ImplantVNLib.logic.workflow_gate import WorkflowGateError
from ivn import guide_pipeline as guide
from ivn.report_pdf import extract_pdf_text_lines


def _graph_snapshot(graph):
    return (
        {k: (a.state, a.version) for k, a in graph.a.items()},
        list(graph.log),
    )


def _assert_real_export_blocked(session, dest_dir: Path) -> None:
    for actor in ("BAC-SI-TAI-MAY", "SYNTHETIC-REVIEWER-1", "ai"):
        try:
            real_plan.export_real_report(session, dest_dir, actor)
        except WorkflowGateError:
            pass
        else:
            raise AssertionError(f"export_real_report unexpectedly succeeded for actor={actor!r}")
        try:
            session.export_demo_report(dest_dir, actor)
        except WorkflowGateError:
            pass
        else:
            raise AssertionError(f"export_demo_report unexpectedly succeeded for actor={actor!r}")
    assert not list(dest_dir.glob("*APPROVED_VALUES.pdf"))


def _verify_draft_pdf(pdf_path: Path, bundle, *, expect_blocked: bool = False) -> tuple[int, int]:
    assert pdf_path.is_file(), f"Missing PDF: {pdf_path}"
    raw = pdf_path.read_bytes()
    size = len(raw)
    assert size > 0, f"Empty PDF: {pdf_path}"
    assert raw.startswith(b"%PDF-"), "PDF missing %PDF- header"
    assert raw.rstrip(b"\r\n").endswith(b"%%EOF"), "PDF missing %%EOF trailer"
    lines = extract_pdf_text_lines(raw)
    assert lines, f"No text extracted from {pdf_path}"
    flat = re.sub(r"\s+", " ", " ".join(lines))
    for marker in (
        bundle.case_id,
        "ESTIMATED",
        "RESEARCH ONLY",
        "NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG",
        "CHƯA DUYỆT",
    ):
        assert marker in flat, f"Missing marker {marker!r} in {pdf_path}"
    if expect_blocked:
        assert "BLOCKED" in flat and "MISSING_KIT" in flat, f"Expected BLOCKED/MISSING_KIT in {pdf_path}"
        assert "Bảng trình tự mũi khoan phẫu thuật (BLOCKED · MISSING_KIT)" in flat, (
            f"Blocked drill section heading missing in {pdf_path}"
        )
        assert "Bảng trình tự mũi khoan phẫu thuật (ESTIMATED" not in flat, (
            f"Blocked drill section heading still shows ESTIMATED in {pdf_path}"
        )
        for fabricated in ("sim-P", "sim-T", "sim-F", "17.0 mm / 17.5 mm"):
            assert fabricated not in flat, f"Unexpected fabricated token {fabricated!r} in blocked PDF"
    else:
        for marker in (
            "17.0 mm / 17.5 mm",
            "17.5",
            "sim-P",
            "pilot",
            "sim-T",
            "twist",
            "sim-F",
            "final",
            "0.5",
            "8.5",
            "3 bước",
            "Mô phỏng V2-03",
        ):
            assert marker in flat, f"Missing drill marker {marker!r} in {pdf_path}"
        assert "BLOCKED (MISSING_KIT)" not in flat
    return size, len(lines)


def _arch_pose(bundle) -> EditPose:
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    points, _normals, _info = reg_step.teeth_target_from_bundle(bundle, reg_step.load_registration_preset())
    params = guide.default_arch_site_params()
    site = guide.find_arch_site(points, params, guide.occlusal_axis(points, jaw))
    bone = bundle.masks["mandible" if jaw == "lower" else "maxilla_skull"]
    crest = guide.bone_crest_height(bone, bundle.volume_affine_lps, site, params.bone_window_mm)
    platform = site.center_lps + crest * site.up_lps
    return EditPose(tuple(float(x) for x in platform), tuple(float(x) for x in (-site.up_lps)), 4.0, 10.0)


def _run_pythonslicer_case(key: str, out_root: Path) -> None:
    assert (real_sample.real_bundle_dir(key) / "manifest.json").is_file()
    bundle = real_sample.get_real_bundle(key)
    assert bundle.case_key == key
    pose = _arch_pose(bundle)

    session = shell_logic.ShellSession(workflow_mode="demo")
    session.load_real_bundle(bundle)
    session.draft_implant_pose = pose
    graph = session.gate.graph
    before = _graph_snapshot(graph)

    case_dir = out_root / key
    case_dir.mkdir(parents=True, exist_ok=True)

    _assert_real_export_blocked(session, case_dir)
    pdf_ok = session.export_draft_report(case_dir)
    size_ok, lines_ok = _verify_draft_pdf(pdf_ok, bundle, expect_blocked=False)

    # Missing/non-matching kit on same real case must fail closed as BLOCKED / MISSING_KIT
    session.draft_implant_pose = pose.replaced(length_mm=6.0)
    pdf_blocked = session.export_draft_report(case_dir / "blocked")
    size_blk, _ = _verify_draft_pdf(pdf_blocked, bundle, expect_blocked=True)

    # Audit mode refuses draft export and formal real export
    session.set_workflow_mode("audit")
    try:
        session.export_draft_report(case_dir / "audit_blocked")
    except WorkflowGateError:
        pass
    else:
        raise AssertionError("export_draft_report must fail in audit mode")
    _assert_real_export_blocked(session, case_dir / "audit_blocked")

    assert session.gate.graph is graph and _graph_snapshot(graph) == before
    assert not session.gate.can_export_report()
    print(
        f"[V2-41] {key} PythonSlicer PASS pdf={size_ok}B lines={lines_ok} "
        f"steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf={size_blk}B "
        f"real_export=BLOCKED ReviewGraph=unchanged",
        flush=True,
    )


def _run_slicer_case(shell, key, case_dir, _layout_manager) -> None:
    from slicer_e2e_real_chain import _drag_pose

    session = shell.session
    bundle = session.demo_bundle
    assert session.demo_mode and bundle.case_key == key

    shell._step_buttons[4].click()
    reg = shell.reg_panel
    if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
        reg.wait_auto()
    if reg.last_proposal is None:
        reg._auto_btn.click()
        if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
            reg.wait_auto()
    assert reg.last_proposal is not None and reg.last_proposal.status == "ESTIMATED"

    shell._step_buttons[7].click()
    pose = _drag_pose(shell, reg._model)
    graph = session.gate.graph
    before_vars = deepcopy(vars(graph))
    before_snap = _graph_snapshot(graph)

    _assert_real_export_blocked(session, case_dir)

    shell._step_buttons[9].click()
    assert session.current_step == 9 and session.current_real_pose().same_as(pose)
    shell.pdf_output_dir = case_dir
    shell.pdf_export_button.click()
    pdf_ok = case_dir / f"report_{key}_DRAFT.pdf"
    size_ok, lines_ok = _verify_draft_pdf(pdf_ok, bundle, expect_blocked=False)

    # Fail-closed MISSING_KIT draft export via Qt QPrinter
    pdf_blocked = session.export_draft_report(
        case_dir / "blocked",
        drill_protocol_inputs=(pose.to_plan(), None, None, None),
    )
    size_blk, _ = _verify_draft_pdf(pdf_blocked, bundle, expect_blocked=True)

    assert session.gate.graph is graph
    assert _graph_snapshot(graph) == before_snap
    assert vars(graph) == before_vars
    assert not session.gate.can_export_report()
    print(
        f"[V2-41] {key} Slicer PASS Qt/MRML=True pdf={size_ok}B lines={lines_ok} "
        f"steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf={size_blk}B "
        f"real_export=BLOCKED ReviewGraph=unchanged",
        flush=True,
    )


def main() -> None:
    assert os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"), "IMPLANTVN_DEMO_BUNDLE_DIR must be set"
    assert Path(ivn.__file__).resolve().parents[1] == ROOT, f"Wrong ivn loaded: {ivn.__file__}"
    runtime = f"Slicer {slicer.app.applicationVersion}" if GUI else "PythonSlicer"
    print(sys.version.splitlines()[0], ivn.__file__, runtime, flush=True)
    if GUI:
        from slicer_e2e_real_chain import run_cases

        run_cases(_run_slicer_case, "V2-41")
    else:
        with tempfile.TemporaryDirectory(prefix="implantvn-v241-py-") as tmp:
            out_root = Path(tmp)
            for key in ("real_lower", "real_upper"):
                _run_pythonslicer_case(key, out_root)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if not GUI:
            raise
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        if GUI:
            slicer.util.exit(0)

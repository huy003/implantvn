"""V2-50 / AUDIT-V250 P1-1a: Step 7 == real_plan.evaluate_current == Step 8 == PDF on the local sample cases.

Run with PythonSlicer (no Qt needed). Uses the real AI masks of ``real_lower`` / ``real_upper``, an
in-memory test configuration (NOT clinical values: error budget 0.35 mm, nerve threshold 1.5 mm) and a
straight clinician canal built analytically next to the implant. Nothing is approved, saved or exported:
the PDF check builds the report sections in memory with the same report the exporter uses.
"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "slicer" / "ImplantVN")]

import ivn  # noqa: E402
from ImplantVNLib.logic import real_plan, real_sample  # noqa: E402
from ImplantVNLib.logic.canal_step import build_canal_draft  # noqa: E402
from ImplantVNLib.logic.demo_case import ImplantPose  # noqa: E402
from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    CLINICIAN_CANAL_INPUT,
    PASS,
    build_editor_for_session,
    safety_report_blocker,
)
from ImplantVNLib.logic.real_unlock import ApprovedValues  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402

TEST_ACTOR = "SYNTHETIC-REVIEWER-1"
D, L, R_CANAL = 3.8, 8.0, 1.2


def _approved() -> ApprovedValues:
    """In-memory TEST values (not clinical). Provenance only for keys the Step 8 context reads."""
    values = {"measurement.error_budget_mm": 0.35, "measurement.min_wall_mm": 1.0,
              "safety.min_implant_nerve_distance_mm": 1.5,
              "plan_tolerance.position_mm": 0.5, "plan_tolerance.angle_deg": 2.0}
    keys = list(values) + ["decision.min_bone_wall_effective_mm"]
    prov = {k: {"approved_by": TEST_ACTOR, "approved_at": "2026-12-16T00:00:00+07:00"} for k in keys}
    return ApprovedValues(values=values, provenance=prov, source_sha256_16="TEST-IN-MEMORY")


def _pose_next_to_canal(bundle):
    """Vertical implant (axis -S) whose lateral offset from the AI canal mask gives a PASS on the mask alone."""
    canal = np.asarray(bundle.masks["mandibular_canal"], dtype=bool)
    kji = np.argwhere(canal)
    affine = np.asarray(bundle.volume_affine_lps, dtype=float)
    lps = kji[:, ::-1] @ affine[:3, :3].T + affine[:3, 3]
    centre = lps.mean(axis=0)
    q = lps[np.argmin(np.linalg.norm(lps - centre, axis=1))]  # a real canal voxel near the middle
    for offset in np.arange(4.5, 12.01, 0.5):
        # implant mid-height at the canal voxel height, displaced along +L (canal runs mostly A-P)
        platform = q + np.array([offset, 0.0, L / 2])
        yield ImplantPose(D, L, tuple(float(v) for v in platform), (0.0, 0.0, -1.0), None, "none")


def _session(bundle, approved, seed, provider):
    s = ShellSession(pathway=bundle.pathway)
    s.demo_bundle = bundle
    s._approved = approved
    s.site_fdi = 36 if bundle.pathway == "mandible" else 16
    s.real_seed = seed
    s.real_inputs[CLINICIAN_CANAL_INPUT] = provider
    return s


def _gap_canal(seed, gap):
    axis = np.asarray(seed.axis_lps, float)
    mid = np.asarray(seed.platform_lps, float) + axis * seed.length_mm / 2
    c = mid + np.array([-(D / 2 + R_CANAL + gap), 0.0, 0.0])  # toward the AI canal side (-L)
    pts = [c + np.array([0.0, dy, 0.0]) for dy in (-6.0, 0.0, 6.0)]
    return build_canal_draft(pts, R_CANAL, input_frame="CBCT_LPS")


def _triple(rep):
    m = rep.metrics
    return m.get("clearance_canal_mm"), m.get("collision_canal"), rep.verdict


def _check_case(key, tmp):
    bundle = real_sample.get_real_bundle(key)
    assert bundle.masks, f"{key}: no AI segmentation in the local bundle"
    bundle.out_dir = Path(tmp)  # Step 8 knowledge-base file goes to a temp dir, never into the sample bundle
    approved = _approved()
    if bundle.pathway == "mandible" and "mandibular_canal" in bundle.masks:
        for seed in _pose_next_to_canal(bundle):
            base = real_plan.evaluate_current(_session(bundle, approved, seed, lambda: None))[2]
            if base.verdict == PASS:
                break
        else:
            raise AssertionError(f"{key}: no test pose with a PASS on the AI mask alone")
        sources = [("ai-mask", None), ("gap+0.8", _gap_canal(seed, 0.8).path),
                   ("gap-0.3", _gap_canal(seed, -0.3).path), ("invalid", "Điểm thứ 2 nằm ngoài FOV CBCT.")]
    else:
        affine = np.asarray(bundle.volume_affine_lps, float)
        centre = (np.array(bundle.volume_data.shape[::-1]) - 1) / 2 @ affine[:3, :3].T + affine[:3, 3]
        seed = ImplantPose(D, L, tuple(float(v) for v in centre), (0.0, 0.0, 1.0), None, "none")
        sources = [("no-canal", None)]
    for label, source in sources:
        session = _session(bundle, approved, seed, lambda src=source: src)
        _c, pose, no_editor = real_plan.evaluate_current(session)  # editor never created
        blocked_no_editor = session.approval_blocker(8)
        editor = session.plan_edit = build_editor_for_session(session, actor_provider=lambda: TEST_ACTOR)
        step7 = editor.last_report
        _c, _p, step8_src = real_plan.evaluate_current(session)
        decision = real_plan.build_real_decision_context(session, TEST_ACTOR)
        step8 = decision.candidates[0].metrics
        sections = real_plan.build_real_report_sections(session, pose, step8_src, approved)
        pdf_lines = [item["value"] for sec in sections if sec["id"] == "safety" for item in sec["items"]]
        print(f"[V2-50] {key} {label} S7 {_triple(step7)} evaluate_current {_triple(no_editor)} "
              f"S8 {(step8.get('clearance_canal_mm'), step8.get('collision_canal'))} "
              f"blocked7/8/9 {[bool(session.approval_blocker(i)) for i in (7, 8, 9)]}", flush=True)
        assert asdict(no_editor) == asdict(step7) == asdict(step8_src), label
        assert step8 == step7.metrics and pdf_lines == step7.lines_vi(), label
        expect = safety_report_blocker(step7, editor.ctx)
        assert (blocked_no_editor is None) == (expect is None), label
        assert all((session.approval_blocker(i) is None) == (expect is None) for i in (7, 8, 9)), label
        if label == "gap+0.8":
            assert abs(step7.metrics["clearance_canal_mm"] - 0.8) < 1e-6 and step7.verdict != PASS
        if label == "gap-0.3":
            assert abs(step7.metrics["clearance_canal_mm"] + 0.3) < 1e-6 and step7.metrics["collision_canal"] is True
        if label == "invalid":
            assert step7.metrics["clearance_canal_mm"] is None and step7.verdict != PASS
        if label in ("gap+0.8", "gap-0.3", "invalid"):
            assert all(session.approval_blocker(i) for i in (7, 8, 9)), label
        editor.dispose()
    print(f"[V2-50] PythonSlicer {key} Step7 == evaluate_current == Step8 == PDF PASS", flush=True)
    del bundle


def main() -> None:
    assert Path(ivn.__file__).resolve().parent == ROOT / "ivn"
    print(f"[V2-50] ivn={ivn.__file__}", flush=True)
    with tempfile.TemporaryDirectory(prefix="ivn-v250-") as tmp:
        for key in ("real_lower", "real_upper"):
            _check_case(key, tmp)


if __name__ == "__main__":
    main()

"""A11-12 e2e: pipeline mặc định R46 gọi bsr_vns + catalog_select; xuất XNav ghi artefact RESEARCH ONLY. 100% SYNTHETIC."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

import ivn.plan_default as PD
from ivn import nav_export as N
from ivn.xnav_case_export import (LABEL_NAME, NAV_PLAN_NAME, XNAV_JSON_NAME, XNAV_TAR_NAME, export_xnav_research)
from tests.e2e import test_e2e_full_chain as FC

pytest.importorskip("matplotlib")


def test_default_pipeline_uses_bsr_vns_catalog_select_and_exports_research_xnav(tmp_path, monkeypatch):
    seen = {"vns": [], "sel": []}
    real_vns, real_sel = PD.refine_candidates_vns, PD.select_catalog_refs
    monkeypatch.setattr(PD, "refine_candidates_vns",
                        lambda *a, **k: (seen["vns"].append(k.get("method")), real_vns(*a, **k))[1])
    monkeypatch.setattr(PD, "select_catalog_refs",
                        lambda *a, **k: (seen["sel"].append(k.get("method", "bsr_euclid")), real_sel(*a, **k))[1])
    trace: dict = {}
    out = FC._run_full_chain_pipeline(
        FC._FullChainSpec(case_id="IVN-FULL-R46-001", arch_scenario="missing_r46", bite_mode="clean_r46",
                          src_patient_prefix="Nguyen_Van_A", seed=46),
        tmp_path=tmp_path, monkeypatch=monkeypatch, trace=trace)
    assert seen["vns"] == ["bsr_vns"] and seen["sel"] == ["bsr_euclid"]
    pv = trace["planning_provenance"]
    assert pv["refine"]["status"] == "ok" and pv["refine"]["evaluations"] > 0 and pv["refine"]["seconds"] > 0
    assert pv["catalog_select"]["selected_ref"] == "SYNTH-3.0x10.0" and pv["review_status"] == "draft_ai"
    assert any(c.id.endswith("__vns_bsr") for c in trace["candidates"]) == (pv["refine"]["n_refined"] > 0)

    plan = trace["approved_plan"]
    files = export_xnav_research(
        tmp_path / "xnav", case_id="IVN-FULL-R46-001", site_fdi=out["fdi_detected"], volume=trace["volume"].data,
        implant_id=out["selected_cand"].id, platform_lps=plan.platform_lps, axis_lps=plan.axis_lps,
        diameter_mm=plan.diameter_mm, length_mm=plan.length_mm, catalog_ref=plan.catalog_ref,
        image_affine_lps=trace["volume"].affine)
    assert set(files) == {NAV_PLAN_NAME, XNAV_JSON_NAME, XNAV_TAR_NAME, LABEL_NAME}
    assert all("RESEARCH_ONLY" in p.name for p in files.values() if p.name != LABEL_NAME) and files[LABEL_NAME].name == "RESEARCH_ONLY.txt"
    nav = json.loads(files[NAV_PLAN_NAME].read_text(encoding="utf-8"))
    assert nav["label"] == N.RESEARCH_LABEL and nav["provenance"]["approval"] == "not_approved"
    xn = json.loads(files[XNAV_JSON_NAME].read_text(encoding="utf-8"))
    assert xn["label"] == N.XNAV_RESEARCH_LABEL and xn["approval"] == "not_approved"
    assert xn["implants"][0]["identifier"] == N.fdi_to_universal(46) == 30
    assert xn["image_position_assumption"]["requires_doctor_confirmation"] is True
    with tarfile.open(fileobj=io.BytesIO(files[XNAV_TAR_NAME].read_bytes())) as tf:
        names = set(tf.getnames())
        assert {NAV_PLAN_NAME, XNAV_JSON_NAME, "RESEARCH_ONLY.txt"} <= names
        assert N.XNAV_RESEARCH_LABEL in tf.extractfile("RESEARCH_ONLY.txt").read().decode("ascii")
    # fail-closed khi thiếu preset
    with pytest.raises(N.NavExportError):
        export_xnav_research(tmp_path / "x2", case_id="c", site_fdi=46, volume=trace["volume"].data, implant_id="i",
                             platform_lps=plan.platform_lps, axis_lps=plan.axis_lps, diameter_mm=3.0, length_mm=10.0,
                             preset_path=tmp_path / "missing.json")
    assert not (tmp_path / "x2").exists()

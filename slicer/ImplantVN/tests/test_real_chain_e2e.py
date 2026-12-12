"""Regression probes for the real-case demo path using synthetic data."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_EXT = Path(__file__).resolve().parents[1]
for _p in (str(_EXT), str(_EXT.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import shell_logic
from ImplantVNLib.logic.implant_edit import EditPose
from ImplantVNLib.logic.real_sample import RealSampleBundle
from ImplantVNLib.logic.real_unlock import ENV_PRICE_FILE
from ImplantVNLib.logic.workflow_gate import WorkflowGateError
from ImplantVNLib.ui import guide_export_panel


def synthetic_bundle(jaw):
    shape = (48, 48, 48)
    lower = jaw == "lower"
    bone = np.ones(shape, dtype=bool)
    structure = np.zeros(shape, dtype=bool)
    structure[12:36, 12:36, 22:26] = True
    return RealSampleBundle(
        case_key=f"real_{jaw}", case_id=f"SYNTHETIC-{jaw}",
        pathway="mandible" if lower else "maxilla", data_kind="SYNTHETIC_TEST",
        disclaimer_vi="PHANTOM TỔNG HỢP — CHỈ DÙNG KIỂM THỬ", volume_data=np.zeros(shape, dtype=np.int16),
        volume_affine_lps=np.eye(4), meshes=[], locks={},
        meta={"dims_kji": list(shape), "spacing_mm": [1.0, 1.0, 1.0], "source_kind": "synthetic",
              "gray_min": 0, "gray_max": 0, "intensity_unit": "gray", "meshes": []},
        masks={"mandible" if lower else "maxilla_skull": bone,
               "mandibular_canal" if lower else "maxillary_sinus": structure},
    )


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_draft_pdf_uses_dragged_pose_and_warns_without_approval(jaw, tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_PRICE_FILE, str(tmp_path / "missing_price.json"))
    session = shell_logic.ShellSession(workflow_mode="demo")
    session.load_real_bundle(synthetic_bundle(jaw))
    pose = EditPose((24.0, 24.0, 24.0), (0, 0, -1 if jaw == "lower" else 1), 4.0, 6.0)
    session.draft_implant_pose = pose
    before = {k: (v.state, v.version) for k, v in session.gate.graph.a.items()}, len(session.gate.graph.log)
    render = shell_logic._render_draft_pdf

    def inspect(sections, case_id, target):
        assert shell_logic.DRAFT_REPORT_STAMP_VI in sections[0]["notes"]
        assert sections[1]["items"][0]["value"] == pose.summary_vi()
        measurements = [item["value"] for item in sections[2]["items"]]
        assert measurements[0].startswith("0.00 mm") and "CẢNH BÁO" in measurements[0]
        assert measurements[1].startswith("UNKNOWN")
        assert measurements[2] == "100.0% (ước lượng)"
        return render(sections, case_id, target)

    monkeypatch.setattr(shell_logic, "_render_draft_pdf", inspect)
    draft = session.export_draft_report(tmp_path)
    payload = draft.read_bytes()
    assert draft.name == f"report_real_{jaw}_DRAFT.pdf"
    assert payload.startswith(b"%PDF-") and payload.rstrip().endswith(b"%%EOF")
    assert before == ({k: (v.state, v.version) for k, v in session.gate.graph.a.items()}, len(session.gate.graph.log))
    session.set_workflow_mode("audit")
    with pytest.raises(WorkflowGateError, match="Trải nghiệm"):
        session.export_draft_report(tmp_path)
    with pytest.raises(WorkflowGateError, match="bảng giá|chuỗi"):
        session.export_demo_report(tmp_path, "BAC-SI-TAI-MAY")


def test_preview_uses_temporary_preset_without_changing_export(monkeypatch, tmp_path):
    from ivn.crown_tibase import cylinder_mesh
    from ivn.guide_window import load_guide_preset

    bundle = synthetic_bundle("lower")
    plan = EditPose((10, 10, 10), (0, 0, -1), 4.0, 6.0).to_plan()
    mesh = cylinder_mesh(2.0, 4.0, (0, 0, 0), (0, 0, 1), sides=12)
    panel = object.__new__(guide_export_panel.GuideExportPanel)
    seen = []

    def run(_bundle, _plan, _mesh, output_dir, _undercut, _eps, spacing, *, preset_path=None):
        seen.append((spacing, load_guide_preset(preset_path).value("guide.offset_mm")))
        output_dir.mkdir()
        body = SimpleNamespace(vertices=mesh[0], faces=mesh[1])
        return SimpleNamespace(guide=SimpleNamespace(body=body), stl_path=output_dir / "guide.stl",
                               metadata_path=output_dir / "metadata.json", metadata={})

    monkeypatch.setattr(panel, "_run_from_pose", run)
    preview = panel._run_preview(bundle, plan, mesh, tmp_path / "preview", 0.5, 0.001)
    assert seen == [(0.38, 0.38)]
    assert json.loads(preview.metadata_path.read_text(encoding="utf-8"))["preview_only"] is True
    assert b"DO NOT PRINT" in preview.stl_path.read_bytes()[:80]
    assert load_guide_preset().value("guide.offset_mm") == 0.2

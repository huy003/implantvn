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
    from ivn.guide_body import GuideBodyResult
    from ivn.guide_pipeline import (
        PreparedGuide,
        REVIEW_STATUS_DRAFT,
        _mesh_sha256,
        _prepared_guide_digest,
    )
    from ivn.guide_window import GuideWindowResult, load_guide_preset
    from ivn.mesh_io import STL_RESEARCH_LABEL

    bundle = synthetic_bundle("lower")
    plan = EditPose((10, 10, 10), (0, 0, -1), 4.0, 6.0).to_plan()
    mesh = cylinder_mesh(2.0, 4.0, (0, 0, 0), (0, 0, 1), sides=12)
    panel = object.__new__(guide_export_panel.GuideExportPanel)
    seen = []

    def run(_bundle, _plan, _mesh, output_dir, _undercut, _eps, spacing, *, preset_path=None):
        seen.append((spacing, load_guide_preset(preset_path).value("guide.offset_mm")))
        output_dir.mkdir()
        verts = np.array(mesh[0], dtype=np.float64, copy=True)
        faces = np.array(mesh[1], dtype=np.int64, copy=True)
        verts.setflags(write=False)
        faces.setflags(write=False)
        msha = _mesh_sha256(verts, faces)
        body = GuideBodyResult(
            vertices=verts,
            faces=faces,
            label=STL_RESEARCH_LABEL,
            params={"spacing_mm": spacing},
            grid_shape=(4, 4, 4),
            n_vertices_iso=int(len(verts)),
            n_faces_iso=int(len(faces)),
            checks={"mesh_sha256": msha},
        )
        guide = GuideWindowResult(body=body, windows=(), seats=(), provenance={})
        digest = _prepared_guide_digest(guide, (), (), ())
        meta = {
            "label": STL_RESEARCH_LABEL,
            "approval_implied": False,
            "review_status": REVIEW_STATUS_DRAFT,
            "requires_doctor_confirmation": True,
            "status": "ESTIMATED",
            "mesh_sha256": msha,
            "prepared_digest": digest,
            "timings_s": {},
        }
        return PreparedGuide(
            guide=guide,
            metadata=meta,
            recheck=lambda: {},
            _verify_submitted=lambda _g, _m: None,
        )

    monkeypatch.setattr(panel, "_run_from_pose", run)
    preview = panel._run_preview(bundle, plan, mesh, tmp_path / "preview", 0.5, 0.001)
    assert seen == [(0.38, 0.38)]
    assert json.loads(preview.metadata_path.read_text(encoding="utf-8"))["preview_only"] is True
    assert b"DO NOT PRINT" in preview.stl_path.read_bytes()[:80]
    assert load_guide_preset().value("guide.offset_mm") == 0.2


@pytest.mark.parametrize("name", ["slicer_e2e_real_chain.py", "slicer_l5_widgets_check.py"])
def test_headless_sources_decode_under_c_locale(name):
    source = (_EXT.parents[1] / "scripts" / name).read_bytes().decode("ascii")
    compile(source, name, "exec")


def test_reslice_follows_live_preview_then_saved_draft_only_in_demo(monkeypatch):
    from ImplantVNLib.ui import reslice_measure_panel as ui

    session = shell_logic.ShellSession(workflow_mode="demo")
    bundle = synthetic_bundle("lower")
    session.load_real_bundle(bundle)
    saved = EditPose((24, 24, 24), (0, 0, -1), 4, 10)
    live = saved.replaced(platform_lps=(24.5, 24, 24))
    session.draft_implant_pose = saved
    edit = SimpleNamespace(_bundle_ref=bundle, editor=None)
    shell = SimpleNamespace(session=session, implant_edit_panel=edit, _actor_id=None, refresh=None)

    def init(panel, step, *_):
        panel.step, panel.widget = step, None
        panel._preview_transform = panel._preview_tag = None

    monkeypatch.setattr(ui.ResliceMeasurePanel, "__init__", init)
    panel = ui.attach_reslice_measure_panel(shell, SimpleNamespace(addWidget=lambda _: None),
                                            pose_provider=lambda: session.real_seed)
    assert panel.step.pose() is saved
    edit.editor = SimpleNamespace(current_pose=live, preview_only=True)
    assert panel.step.pose() is live and session.plan_edit is None
    calls = []
    observers = {}

    def observe(event, callback, priority):
        assert event == "modified" and priority < 0
        assert not observers
        observers[1] = callback
        return 1

    tf = SimpleNamespace(TransformModifiedEvent="modified", AddObserver=observe, RemoveObserver=observers.pop)
    panel._on_implant_changed = lambda: calls.append(panel.step.pose())
    panel._bind_preview(tf)
    panel._bind_preview(tf)
    observers[1]()
    assert calls == [live]
    edit.editor = None
    panel._bind_preview(None)
    assert not observers and panel.step.pose() is saved
    session.set_workflow_mode("audit")
    with pytest.raises(ui.ResliceMeasureError):
        panel.step.pose()


def test_distance_button_accepts_fixed_two_point_slicer_line(monkeypatch):
    from ImplantVNLib.ui import reslice_measure_panel as ui

    observed = []
    line = SimpleNamespace(
        CreateDefaultDisplayNodes=lambda: None,
        SetControlPointLabelFormat=lambda fmt: None,
        PointModifiedEvent=1, PointPositionDefinedEvent=2, PointPositionUndefinedEvent=3,
        AddObserver=lambda event, callback: observed.append(event),
        RemoveAllControlPoints=lambda: None, SetLastUsedControlPointNumber=lambda number: None,
    )  # vtkMRMLMarkupsLineNode in Slicer 5.8 has no setters for the point counts
    active, labels = [], []
    logic = SimpleNamespace(SetActiveList=active.append, StartPlaceMode=lambda persistent: True)
    scene = SimpleNamespace(AddNewNodeByClass=lambda cls, name: line)
    modules = SimpleNamespace(markups=SimpleNamespace(logic=lambda: logic))
    monkeypatch.setitem(sys.modules, "slicer", SimpleNamespace(mrmlScene=scene, modules=modules))
    monkeypatch.setattr(ui, "volume_affine_lps", lambda node: np.eye(4))
    panel = object.__new__(ui.ResliceMeasurePanel)
    panel.step = SimpleNamespace(
        volume_node=object(),
        session=SimpleNamespace(
            layers=SimpleNamespace(mode="clinician"),
            gate=SimpleNamespace(is_intake_blocked=False),
        ),
    )
    panel._actor = lambda: "BS-01"
    panel._rulers = {}
    panel._ruler_labels = {"distance": SimpleNamespace(setText=labels.append)}
    panel._place_ruler("distance")
    assert active == [line] and observed == [1, 2, 3]
    assert labels == [ui._RULERS["distance"][2]]

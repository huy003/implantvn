"""S2-2: Surgical Guide Multi-Sleeve/Window, Vendor Drill Kit & Package QC UI tests."""
from __future__ import annotations

import ast
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SLICER_LIB = ROOT / "slicer" / "ImplantVN"
if str(SLICER_LIB) not in sys.path:
    sys.path.insert(0, str(SLICER_LIB))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ivn.catalog import HandpiecePreset, review_catalog
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import DrillSpec, DrillStopSpec, ProtocolKitSpec, build_drilling_sequence
from ivn.guide import SleeveSpec
from ivn.guide_body import SleeveSeatSpec
from ivn.guide_pipeline import GuidePipelineResult, default_arch_site_params, occlusal_axis
from ivn.guide_window import GuideWindowResult, load_guide_preset
from ivn.review import ReviewGraph

from ImplantVNLib.logic import guide_export_step as ges
from ImplantVNLib.logic import guide_shrinkage_step as shrink_step
from ImplantVNLib.logic import guide_sterilization_step as steril_step
from ImplantVNLib.logic import real_sample
from ImplantVNLib.logic.guide_window_step import GuideWindowStep, WindowDraft
from ImplantVNLib.logic.implant_edit import EditPose
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.logic.workflow_gate import WorkflowGateError
from ImplantVNLib.ui import case_qc_dashboard as qcd
from ImplantVNLib.ui import guide_export_panel as gep
from ImplantVNLib.ui.guide_window_panel import GuideWindowPanel

DOCTOR = "BS. Minh"


class _FakeLabel:
    def __init__(self, text: str = "") -> None:
        self._text = text
        self._visible = True
        self.history: List[str] = [text]

    def setText(self, text: str) -> None:
        self._text = str(text)
        self.history.append(self._text)

    @property
    def text(self) -> str:
        return self._text

    def setVisible(self, flag: bool) -> None:
        self._visible = bool(flag)

    def isVisible(self) -> bool:
        return self._visible

    def setWordWrap(self, _flag: bool) -> None:
        pass

    def setTextFormat(self, _fmt: Any) -> None:
        pass


class _FakeTable:
    def __init__(self) -> None:
        self.headers: List[str] = []
        self.rows: int = 0
        self.cols: int = 0
        self.cells: Dict[Tuple[int, int], Any] = {}

    def setColumnCount(self, count: int) -> None:
        self.cols = int(count)

    def setHorizontalHeaderLabels(self, headers: List[str]) -> None:
        self.headers = list(headers)

    def setRowCount(self, count: int) -> None:
        self.rows = int(count)
        if count == 0:
            self.cells.clear()

    def setItem(self, row: int, col: int, item: Any) -> None:
        self.cells[(int(row), int(col))] = item

    def resizeColumnsToContents(self) -> None:
        pass


def _make_vendor_drilling_sequence(pose: EditPose):
    """Build a verified non-simulated vendor DrillingSequence for Audit-mode drill kit tests."""
    plan = ImplantPlan(
        "standard",
        float(pose.diameter_mm),
        float(pose.length_mm),
        tuple(float(x) for x in pose.platform_lps),
        tuple(float(x) for x in pose.axis_lps),
        "none",
        catalog_ref="VENDOR-IMP-4010",
    )
    sleeve = SleeveSpec(4.95, 6.95, 4.0, 3.0)
    hp = HandpiecePreset("HP-PRO-1", "KIT-VENDOR-01", 19.0, 31.0, "Vendor IFU 2026")
    imp_doc = {
        "component": "implant",
        "catalog_ref": "VENDOR-IMP-4010",
        "diameter_mm": float(pose.diameter_mm),
        "length_mm": float(pose.length_mm),
        "apex_diameter_mm": 3.0,
    }
    slv_doc = dict(component="sleeve", catalog_ref="VENDOR-SLV-50", **asdict(sleeve))
    saved = {
        "schema_version": 11,
        "units": "mm",
        "catalog_version": "2026.1-ifu",
        "components": [imp_doc, slv_doc],
        "kit_ref": "KIT-VENDOR-01",
        "handpiece": asdict(hp),
    }
    catalog = {
        "units": "mm",
        "catalog_version": "2026.1-ifu",
        "items": [dict(imp_doc, ref="VENDOR-IMP-4010")],
        "components": [dict(slv_doc, ref="VENDOR-SLV-50")],
    }
    stop = DrillStopSpec(4.95, 6.95, 1.0, 110.0)
    kit = ProtocolKitSpec(
        0.5,
        (18.0, 26.0),
        "KIT-VENDOR-01",
        ("VENDOR-IMP-4010",),
        hp,
        implant_ref="VENDOR-IMP-4010",
        sleeve_ref="VENDOR-SLV-50",
        catalog_version="2026.1-ifu",
        source="Vendor Surgical Kit IFU Rev 2026",
        drills=(
            DrillSpec("VD-20", "pilot", 2.0, 18.0),
            DrillSpec("VD-28", "twist", 2.8, 26.0),
            DrillSpec("VD-35", "final", 3.5, 26.0),
        ),
        guidance_type="c_stop",
        drill_stop=stop,
    )
    review = review_catalog(saved, catalog)
    return build_drilling_sequence(plan, sleeve, kit, review)


def _synthetic_real_bundle(jaw: str = "lower") -> NS:
    lower = jaw == "lower"
    shape = (32, 32, 32)
    bone = np.ones(shape, dtype=bool)
    teeth = np.zeros(shape, dtype=bool)
    teeth[16:28, 6:26, 6:26] = True
    structure = np.zeros(shape, dtype=bool)
    structure[2:5, 2:5, 2:5] = True
    return NS(
        case_id=f"s22-{jaw}",
        case_key=f"real_{jaw}",
        pathway="mandible" if lower else "maxilla",
        site_fdi=None,
        is_real=True,
        fdi_suggestion={"suggested_fdi": 46 if lower else 16},
        data_kind=real_sample.REAL_DATA_KIND,
        disclaimer_vi="PHANTOM TỔNG HỢP — CHỈ DÙNG KIỂM THỬ",
        volume_data=np.zeros(shape, dtype=np.int16),
        volume_affine_lps=np.eye(4),
        meshes=[],
        locks={},
        out_dir=Path("."),
        seg_meta={"volume_sha256": "a" * 64, "mask_sha256": "b" * 64, "input_sha256": "c" * 64},
        source_hashes={},
        meta={
            "jaw": jaw,
            "requested_fdi": 46 if lower else 16,
            "dims_kji": list(shape),
            "spacing_mm": [1.0, 1.0, 1.0],
            "source_kind": "synthetic",
            "gray_min": 0,
            "gray_max": 0,
            "intensity_unit": "gray",
            "meshes": [f"IOS_{jaw}"],
        },
        masks={
            "mandible" if lower else "maxilla_skull": bone,
            f"{jaw}_teeth": teeth,
            "mandibular_canal" if lower else "maxillary_sinus": structure,
        },
    )


def _approve_all_steps_for_audit(session: ShellSession, pose: EditPose) -> None:
    session.set_workflow_mode("audit")
    session.real_fdi_confirmed = 46 if session.demo_bundle.pathway == "mandible" else 16
    session.draft_implant_pose = pose
    session.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)
    session.real_decision_pose = pose
    session.real_decision_report = NS(overall_status="PASS", hard_blocks=())
    rg: ReviewGraph = session.gate.graph
    for aid, art in rg.a.items():
        if art.state == "draft_ai":
            rg.transition(aid, "under_review", by=DOCTOR)
            rg.transition(aid, "approved", by=DOCTOR)


def _make_panel(
    monkeypatch,
    session: ShellSession,
    tmp_path: Path,
    *,
    drilling_sequence_provider: Any = None,
) -> gep.GuideExportPanel:
    monkeypatch.setitem(sys.modules, "qt", NS(QTableWidgetItem=lambda s: NS(text=str(s))))
    monkeypatch.setitem(
        sys.modules,
        "vtk",
        NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))),
    )
    monkeypatch.setattr(gep, "registered_ios_key", lambda m: ("IOS_KEY", 1) if m is not None else None)

    panel = object.__new__(gep.GuideExportPanel)
    panel.session = session
    panel.step = ges.register_guide_export_step(session)
    panel.pose_provider = session.current_real_pose
    panel.actor_provider = lambda: DOCTOR
    panel.drilling_sequence_provider = drilling_sequence_provider
    panel.output_dir_provider = lambda: str(tmp_path)
    panel.window_panel = None
    panel.window_panel_provider = None

    model = Mock()
    model.GetID.return_value = "IOS_MODEL"
    model.GetPolyData.return_value.GetMTime.return_value = 1
    model.GetParentTransformNode.return_value.GetMatrixTransformToWorld.return_value = True
    panel.ios_provider = lambda: model

    panel._disposed = False
    panel._context = None
    panel._revision = 0
    panel._preview_dir = None
    panel._preview_future = None
    panel._preview_inputs = None
    panel._preview_plan = None
    panel.last_preview = None
    panel.preview_node = None
    panel._package_job = None
    panel._package_plan = None
    panel._insertion_job = None
    panel._insertion_error = None
    panel._suggestion_job = None
    panel._suggested_rim = None
    panel._suggestion = None
    panel._observers = []
    panel._watched = ()
    panel.on_change = None
    panel._executor = ThreadPoolExecutor(max_workers=1)
    panel._preview_timer = Mock()
    panel._package_timer = Mock()
    panel._insertion_timer = Mock()
    panel._suggestion_timer = Mock()
    panel._place = Mock()
    panel.preview_button = Mock()
    panel.export_button = Mock()
    panel.insertion_box = Mock()
    panel.insertion_mode = NS(currentIndex=0)
    panel.direction = NS(currentNode=lambda: None, setEnabled=Mock())
    panel.direction_spins = (NS(value=0.0, setEnabled=Mock()), NS(value=0.0, setEnabled=Mock()), NS(value=0.0, setEnabled=Mock()))
    panel.insertion_button = Mock()
    panel.insertion_status = _FakeLabel()
    panel.sleeve_check_button = Mock()
    panel.sleeve_check_status = _FakeLabel()
    panel.undercut_heatmap_check = Mock(checked=False)
    panel.drill_box = Mock(collapsed=True)
    panel.drill_kit = Mock(currentIndex=0)
    panel.drill_status = _FakeLabel()
    panel._drill_warning = _FakeLabel()
    panel.drill_panel = None
    panel.status = _FakeLabel()
    panel.sleeve_fit_qc_status = _FakeLabel()
    panel.print_support_qc_status = _FakeLabel()
    panel.export_package_qc_status = _FakeLabel()
    panel.irrigation_stackup_qc_status = _FakeLabel()
    panel.sterilization_qc_banner = _FakeLabel()
    panel.sterilization_qc_banner.setVisible(False)
    panel.shrinkage_qc_banner = _FakeLabel()
    panel.shrinkage_qc_banner.setVisible(False)
    panel.ios = NS(currentNode=lambda: None)
    panel.rim = NS(currentNode=lambda: None)
    panel.implant_axis = NS(currentNode=lambda: None)
    panel.window = NS(currentNode=lambda: None)
    panel.opening_side = NS(currentIndex=0)
    panel.fields = {
        "undercut": (NS(text="0.5"), "undercut"),
        "eps": (NS(text="0.05"), "eps"),
        "spacing": (NS(text="0.23"), "spacing"),
    }
    panel.decimate_check = NS(checked=False)
    panel.hugging_check = NS(checked=False)
    panel.refresh()
    return panel


# ---------------------------------------------------------------------------
# 1. Opus §C.1: CS-2 Multi-Sleeve Fail-Closed Guard in Audit Mode
# ---------------------------------------------------------------------------


def test_s2_2_cs2_multi_sleeve_blocked_in_audit_mode_zero_files_written(monkeypatch, tmp_path: Path):
    """Audit mode + 2 multi_implant_drafts -> WorkflowGateError & ZERO files written on every path."""
    session = ShellSession(workflow_mode="audit")
    bundle = _synthetic_real_bundle("lower")
    session.load_real_bundle(bundle)
    pose1 = EditPose((16.0, 16.0, 18.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    pose2 = EditPose((28.0, 16.0, 18.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    _approve_all_steps_for_audit(session, pose1)
    session.multi_implant_drafts = (
        (46, pose1, "", ""),
        (45, pose2, "", ""),
    )

    panel = _make_panel(monkeypatch, session, tmp_path)
    try:
        panel._registered_mesh = Mock(side_effect=AssertionError("must block before reading mesh"))
        panel._run_from_pose = Mock(side_effect=AssertionError("must block before CAD"))
        panel.step.export = Mock(side_effect=AssertionError("must block before manual export"))

        # 1) start_package blocked
        with pytest.raises(WorkflowGateError, match=gep.MULTI_SLEEVE_CS2_BLOCK_MSG):
            panel.start_package(DOCTOR)

        # 2) auto _on_export blocked
        with pytest.raises(WorkflowGateError, match=gep.MULTI_SLEEVE_CS2_BLOCK_MSG):
            panel._on_export()

        # 3) direct _export_from_pose blocked
        with pytest.raises(WorkflowGateError, match=gep.MULTI_SLEEVE_CS2_BLOCK_MSG):
            panel._export_from_pose(bundle, actor=DOCTOR)

        # 4) _on_preview blocked
        with pytest.raises(WorkflowGateError, match=gep.MULTI_SLEEVE_CS2_BLOCK_MSG):
            panel._on_preview()

        # 5) GuideWindowPanel._require_window_gate blocked
        win_panel = GuideWindowPanel(guide_provider=lambda: panel)
        with pytest.raises(WorkflowGateError, match=gep.MULTI_SLEEVE_CS2_BLOCK_MSG):
            win_panel._require_window_gate(panel, pose1.to_plan())

        assert list(tmp_path.iterdir()) == []
        panel._registered_mesh.assert_not_called()
        panel._run_from_pose.assert_not_called()
    finally:
        panel._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 2. Opus §C.2: Async Auto _on_export via start_package + TOCTOU & Sync Manual
# ---------------------------------------------------------------------------


def test_s2_2_async_auto_export_routes_through_start_package_and_blocks_toctou(monkeypatch, tmp_path: Path):
    """Auto _on_export stages asynchronously and writes NOTHING if pose/revision changes before finish."""
    session = ShellSession(workflow_mode="demo")
    bundle = _synthetic_real_bundle("lower")
    session.load_real_bundle(bundle)
    pose_a = EditPose((16.0, 16.0, 18.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    pose_b = EditPose((19.0, 16.0, 18.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    session.draft_implant_pose = pose_a
    session.multi_implant_drafts = ()

    panel = _make_panel(monkeypatch, session, tmp_path)
    try:
        started_evt = threading.Event()
        release_evt = threading.Event()
        worker_tid: List[int] = []

        def fake_worker(snapshot, plan, mesh, staging_dir, undercut, eps, spacing, **_kw):
            worker_tid.append(threading.get_ident())
            started_evt.set()
            assert release_evt.wait(timeout=5.0)
            staging_dir.mkdir(parents=True, exist_ok=True)
            stl_p = staging_dir / "guide.stl"
            md_p = staging_dir / "metadata.json"
            stl_p.write_bytes(b"0" * 84)
            md_p.write_text("{}", encoding="utf-8")
            return gep._GuideWorkerPayload(
                result=GuidePipelineResult(
                    guide=NS(body=NS(vertices=np.zeros((3, 3)), faces=np.zeros((1, 3), dtype=int)), seats=(None,)),
                    stl_path=stl_p,
                    metadata_path=md_p,
                    metadata={"guide_parameters": {"spacing_mm": spacing, "n_sleeves": 1}},
                ),
            )

        panel._registered_mesh = lambda: (np.zeros((3, 3), dtype=np.float64), np.zeros((1, 3), dtype=np.int64))
        panel._run_package_with_extended_qc = fake_worker

        main_tid = threading.get_ident()
        panel._on_export()
        assert panel._package_job is not None
        assert started_evt.wait(timeout=5.0)
        assert worker_tid and worker_tid[0] != main_tid
        # Nothing published to destination while worker is still running!
        published_dirs = [p for p in tmp_path.iterdir() if p.name.startswith("ImplantVN-research-")]
        assert published_dirs == []

        # Mutate pose BEFORE worker completes -> TOCTOU check MUST reject publish and discard staging!
        session.draft_implant_pose = pose_b
        release_evt.set()
        panel._package_job[0].result(timeout=5.0)
        panel._finish_package()

        assert panel.last_result is None
        assert [p for p in tmp_path.iterdir() if not p.name.startswith(".")] == []
        assert any("Không xuất được gói" in msg for msg in panel.status.history)

        # Verify manual (non-auto) _on_export stays 100% SYNCHRONOUS
        panel._executor.submit = Mock(side_effect=AssertionError("manual export must be synchronous"))
        fake_node = Mock()
        fake_node.GetID.return_value = "MANUAL_N"
        fake_node.GetMTime.return_value = 1
        fake_node.GetNumberOfControlPoints.return_value = 0
        fake_node.GetPolyData.return_value.GetMTime.return_value = 1
        fake_node.GetParentTransformNode.return_value = None
        panel.ios = NS(currentNode=lambda: fake_node)
        panel.rim = NS(currentNode=lambda: fake_node)
        panel.opening_side = NS(currentIndex=1)
        panel.fields.update({
            "channel": (NS(text="3.2"), "ch"),
            "outer": (NS(text="11.6"), "out"),
            "height": (NS(text="8.0"), "h"),
            "offset": (NS(text="3.5"), "off"),
            "seat": (NS(text="6.2"), "seat"),
            "shoulder": (NS(text="3.0"), "sh"),
        })
        monkeypatch.setattr(gep, "mesh_from_model_node", lambda _n: (np.zeros((3, 3)), np.zeros((1, 3), dtype=int)))
        monkeypatch.setattr(gep, "points_from_markups_node", lambda _n, **_kw: np.zeros((4, 3)))
        panel._options = lambda: NS(postprocess=lambda *_a, **_kw: {})
        panel.step.export = Mock(
            return_value=NS(metadata={"timings_s": {"total": 0.2}}, stl_path=tmp_path / "manual.stl")
        )
        panel.refresh()
        panel._on_export()
        panel.step.export.assert_called_once()
        panel._executor.submit.assert_not_called()
        assert panel.export_package_qc_status.text == gep.EXPORT_PACKAGE_QC_SYNC_STATIC_NOTE
        assert panel.irrigation_stackup_qc_status.text == gep.IRRIGATION_STACKUP_QC_SYNC_STATIC_NOTE
    finally:
        panel._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 3. Opus §C.3 & §D Trim: Vendor Drill Kit in Audit/Clinic Mode
# ---------------------------------------------------------------------------


def test_s2_2_audit_drill_kit_missing_kit_and_readonly_vendor_sequence(monkeypatch, tmp_path: Path):
    """Outside demo mode: None -> MISSING_KIT + disabled (never sim-K); real sequence -> read-only table."""
    session = ShellSession(workflow_mode="audit")
    bundle = _synthetic_real_bundle("lower")
    session.load_real_bundle(bundle)
    session.current_step = 7
    pose = EditPose((16.0, 16.0, 18.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    session.draft_implant_pose = pose
    session.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)

    # 1) Provider returns None -> MISSING_KIT & disabled (never falls back to sim-K)
    panel = _make_panel(monkeypatch, session, tmp_path, drilling_sequence_provider=lambda: None)
    try:
        assert panel._drill_available() is False
        panel.drill_box.setEnabled.assert_called_with(False)
        assert "MISSING_KIT" in panel.drill_status.text
        assert panel.drill_status.isVisible() is True

        # 2) Provider returns simulated sim-K -> MUST still be rejected outside demo mode!
        teeth = np.array([[float(x), float(y), 20.0] for x in range(32) for y in range(32)], dtype=np.float64)
        demo_p, sim_s, sim_k, sim_r, _ = ges.simulated_drill_inputs(pose.to_plan(), teeth, "lower")
        sim_seq = build_drilling_sequence(demo_p, sim_s, sim_k, sim_r)
        panel.drilling_sequence_provider = lambda: sim_seq
        panel.refresh()
        assert panel._drill_available() is False
        assert "MISSING_KIT" in panel.drill_status.text

        # 3) Provider returns verified vendor DrillingSequence -> available + read-only display!
        vendor_seq = _make_vendor_drilling_sequence(pose)
        panel.drilling_sequence_provider = lambda: vendor_seq
        panel.refresh()
        assert panel._drill_available() is True
        panel.drill_box.setEnabled.assert_called_with(True)
        assert "MISSING_KIT" not in panel.drill_status.text

        fake_drill_panel = NS(
            widget=Mock(),
            table=_FakeTable(),
            status=_FakeLabel(),
            sequence=None,
            _opening=None,
            _qc_preset_path=None,
            clear=lambda reason="": (fake_drill_panel.table.setRowCount(0), fake_drill_panel.status.setText(reason)),
            dispose=Mock(),
        )
        panel.drill_panel = fake_drill_panel
        panel.drill_box.collapsed = False
        panel._refresh_drill()

        assert fake_drill_panel.table.rows == 3
        assert len(fake_drill_panel.table.headers) == 8
        assert fake_drill_panel.sequence is None  # read-only: no 3D collar simulation!
        assert fake_drill_panel._opening is None
        assert fake_drill_panel.vendor_sequence is vendor_seq
        assert "KIT-VENDOR-01" in fake_drill_panel.status.text
        assert "sim-K" not in fake_drill_panel.status.text
        assert "chỉ đọc" in fake_drill_panel.status.text.lower()

        # 4) Missing layers -> _drill_available() is False (test_v2_43:138 invariant)
        session.layers = None
        assert panel._drill_available() is False
    finally:
        panel._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 4. Opus §C.4: #210/#211 Banner Rule (UNKNOWN silent, FAIL visible) + Reset
# ---------------------------------------------------------------------------


def test_s2_2_sterilization_and_shrinkage_banner_rule_and_clear_on_key_change(monkeypatch, tmp_path: Path):
    """#210/#211 stay silent in UI panel on UNKNOWN, show banner ONLY on FAIL, and clear on _export_key change."""
    session = ShellSession(workflow_mode="demo")
    bundle = _synthetic_real_bundle("lower")
    session.load_real_bundle(bundle)
    pose = EditPose((16.0, 16.0, 18.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    session.draft_implant_pose = pose
    panel = _make_panel(monkeypatch, session, tmp_path)
    try:
        # Build a valid synthetic GuidePipelineResult for #210 & #211
        plan = pose.to_plan()
        slv = SleeveSpec(3.0, 11.6, 8.0, 3.5)
        from ivn.guide import place_sleeve
        pl = place_sleeve(plan, slv)
        seat = SleeveSeatSpec(6.2, 3.0, "coronal", 3.0)
        gp_params = {
            "thickness_mm": 3.0,
            "offset_mm": 0.2,
            "spacing_mm": 0.23,
            "bore_gap_mm": 0.2,
            "undercut": "none",
            "n_sleeves": 1,
            "n_windows": 0,
            "seats": [asdict(seat)],
        }
        res_ok = GuidePipelineResult(
            guide=GuideWindowResult(
                body=NS(params=gp_params, checks={"min_thickness_mm": 2.6}),
                windows=(),
                seats=(seat,),
                provenance={"preset_source": "bsr_observed"},
            ),
            stl_path=tmp_path / "g.stl",
            metadata_path=tmp_path / "m.json",
            metadata={
                "min_thickness_mm": 2.6,
                "guide_parameters": gp_params,
                "sleeves": [asdict(pl)],
                "insertion": {"direction": [0.0, 0.0, -1.0]},
            },
        )

        # (a) Default UNKNOWN outcome (no lab attestation) -> silent in panel, stored as plain dict!
        steril_unk = steril_step.evaluate_guide_result_sterilization_qc(res_ok, review_graph=None)
        shrink_unk = shrink_step.evaluate_guide_result_shrinkage_qc(res_ok, review_graph=None)
        assert steril_unk["status"] == "UNKNOWN"
        assert shrink_unk["status"] == "UNKNOWN"
        panel._apply_sterilization_qc_outcome((None, steril_unk), case_tag="s22_unk_steril")
        panel._apply_shrinkage_qc_outcome((None, shrink_unk), case_tag="s22_unk_shrink")

        assert panel.last_sterilization_diagnostics["status"] == "UNKNOWN"
        assert panel.last_shrinkage_diagnostics["status"] == "UNKNOWN"
        qcd._audit_input_tree(panel.last_sterilization_diagnostics, field_name="sterilization_qc")
        qcd._audit_input_tree(panel.last_shrinkage_diagnostics, field_name="shrinkage_qc")
        assert panel.sterilization_qc_banner.text == ""
        assert panel.sterilization_qc_banner.isVisible() is False
        assert panel.shrinkage_qc_banner.text == ""
        assert panel.shrinkage_qc_banner.isVisible() is False

        # (b) Injected FAIL outcome (e.g., critically thin guide wall 0.4 mm triggers FAIL in both #210 & #211!)
        res_fail = GuidePipelineResult(
            guide=res_ok.guide,
            stl_path=res_ok.stl_path,
            metadata_path=res_ok.metadata_path,
            metadata={**res_ok.metadata, "min_thickness_mm": 0.4},
        )
        steril_fail = steril_step.evaluate_guide_result_sterilization_qc(res_fail, review_graph=None)
        shrink_fail = shrink_step.evaluate_guide_result_shrinkage_qc(res_fail, review_graph=None)
        assert steril_fail["status"] == "FAIL"
        assert shrink_fail["status"] == "FAIL"
        panel._apply_sterilization_qc_outcome((None, steril_fail), case_tag="s22_fail_steril")
        panel._apply_shrinkage_qc_outcome((None, shrink_fail), case_tag="s22_fail_shrink")

        assert panel.last_sterilization_diagnostics["status"] == "FAIL"
        assert panel.last_shrinkage_diagnostics["status"] == "FAIL"
        qcd._audit_input_tree(panel.last_sterilization_diagnostics, field_name="sterilization_qc")
        qcd._audit_input_tree(panel.last_shrinkage_diagnostics, field_name="shrinkage_qc")
        assert "FAIL" in panel.sterilization_qc_banner.text
        assert panel.sterilization_qc_banner.isVisible() is True
        assert "FAIL" in panel.shrinkage_qc_banner.text
        assert panel.shrinkage_qc_banner.isVisible() is True

        # (c) Changing _export_key() clears all 4 diagnostics and hides banners
        panel.last_export_package_diagnostics = {"status": "PASS"}
        panel.last_irrigation_stackup_diagnostics = {"status": "UNKNOWN"}
        session.draft_implant_pose = EditPose((17.0, 16.0, 18.0), (0.0, 0.0, -1.0), 4.0, 10.0)
        panel.refresh()
        assert panel.last_export_package_diagnostics is None
        assert panel.last_irrigation_stackup_diagnostics is None
        assert panel.last_sterilization_diagnostics is None
        assert panel.last_shrinkage_diagnostics is None
        assert panel.sterilization_qc_banner.isVisible() is False
        assert panel.shrinkage_qc_banner.isVisible() is False
    finally:
        panel._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 5. Real Cases (real_lower & real_upper): Multi-Sleeve + Window Preview & Package
# ---------------------------------------------------------------------------


def _real_bundles_available() -> bool:
    for key in ("real_lower", "real_upper"):
        if not (real_sample.real_bundle_dir(key) / "manifest.json").is_file():
            return False
    return True


def _pick_real_secondary_pose(data: Dict[str, Any]) -> EditPose:
    """Place a collision-free adjacent secondary implant along the real dental arch."""
    from ivn import guide_pipeline as gp
    from ivn.guide import place_sleeve

    V = data["V"]
    teeth = data["teeth"]
    prm = data["prm"]
    up = np.asarray(-data["axis"], dtype=np.float64)
    up = up / np.linalg.norm(up)
    e1, e2 = gp._basis(up)
    cen3 = teeth.mean(axis=0)
    surf1 = gp.axis_point_at_surface(data["platform"], data["axis"], V, prm)
    rel1 = surf1 - cen3
    r1 = float(math.hypot(float(rel1 @ e1), float(rel1 @ e2)))
    th1 = float(math.degrees(math.atan2(float(rel1 @ e2), float(rel1 @ e1))))
    h1 = float(rel1 @ up)

    rel_v = V - cen3
    v_a = rel_v @ e1
    v_b = rel_v @ e2
    v_r = np.hypot(v_a, v_b)
    v_th = np.degrees(np.arctan2(v_b, v_a))
    v_h = rel_v @ up

    s1 = gp.sleeve_input_for_pose(data["platform"], data["axis"], 4.0, 10.0, V, prm)
    p1 = place_sleeve(s1.plan, s1.sleeve)

    # Clear gap between the two sleeve outer housings must exceed guide wall thickness (>= 3.5 mm)
    # so morphological opening & min-thickness checks do not see a sub-wall pinch web between collars.
    # Start at 50 deg (before 42/44 deg) so real_lower lands clear of the steep cusp overhang where
    # the secondary bore pierces < 2.34 mm from the lingual flank at 0.38 mm preview spacing.
    for delta_deg in (50.0, 42.0, 44.0, 40.0, 46.0, -42.0, -44.0, -40.0, -46.0):
        target_th = th1 + delta_deg
        d_th = ((v_th - target_th + 180.0) % 360.0) - 180.0
        sector = (np.abs(d_th) <= 3.5) & (np.abs(v_r - r1) <= 4.5)
        if int(sector.sum()) < 20:
            continue
        sec_idx = np.flatnonzero(sector)
        peak_i = int(sec_idx[int(np.argmax(v_h[sec_idx]))])
        if float(v_h[peak_i]) < h1 - 2.5:
            continue
        plat2 = V[peak_i] - 4.0 * up
        try:
            s2 = gp.sleeve_input_for_pose(plat2, data["axis"], 4.0, 10.0, V, prm)
        except Exception:
            continue
        cand_p2 = place_sleeve(s2.plan, s2.sleeve)
        dist = float(np.linalg.norm(np.asarray(p1.bottom_center_lps) - np.asarray(cand_p2.bottom_center_lps)))
        if dist >= s1.sleeve.outer_diameter_mm + 4.0:
            return EditPose(tuple(float(x) for x in plat2), tuple(float(x) for x in data["axis"]), 4.0, 10.0)
    raise AssertionError(f"Could not find compact secondary implant on {data['key']}")


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_s2_2_real_cases_demo_multi_sleeve_and_window_preview(monkeypatch, tmp_path: Path, case_key: str):
    """Demo 2-sleeve 0.38 mm Preview on real_lower & real_upper + #195/#204/#213/#210/#211."""
    from ivn.mesh_offset import vtk_available

    if not vtk_available():
        pytest.skip("Real-bundle VTK guide builds run under PythonSlicer (VTK available)")
    if not _real_bundles_available():
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR real_lower/real_upper bundles not available")
    from bench_a11_21_guide_speed import prepare
    from ImplantVNLib.logic import prosthetic_step

    data = prepare(case_key)
    bundle = real_sample.get_real_bundle(case_key)
    session = ShellSession(workflow_mode="demo")
    session.load_real_bundle(bundle)
    pose1 = EditPose(tuple(float(x) for x in data["platform"]), tuple(float(x) for x in data["axis"]), 4.0, 10.0)
    pose2 = _pick_real_secondary_pose(data)

    session.draft_implant_pose = pose1
    fdi_sec = 45 if case_key == "real_lower" else 15
    session.multi_implant_drafts = ((fdi_sec, pose2, "", ""),)

    rg: ReviewGraph = session.gate.graph
    rg_states_before = {k: (a.version, a.state) for k, a in rg.a.items()}
    rg_log_before = list(rg.log)

    panel = _make_panel(monkeypatch, session, tmp_path)
    try:
        # Wire GuideWindowPanel peer without breaking _auto_mode() (windows=() on coarse 0.38 mm Preview;
        # inspection window carving at 0.23 mm is verified in test_s2_2_demo_multi_sleeve_and_window_package_023mm_full_qc_and_clear)
        win_step = GuideWindowStep()
        win_panel = GuideWindowPanel(step=win_step, guide_provider=lambda: panel)
        win_panel._sync_guide_peer()
        panel.refresh()
        assert panel._auto_mode() is True
        assert panel._active_window_drafts() == ()

        # Provide the registered real IOS mesh & mock MRML publish_mesh (headless test)
        panel._registered_mesh = lambda: (data["V"], data["F"])
        monkeypatch.setattr(prosthetic_step, "publish_mesh", lambda *a, **kw: Mock())

        # Genuine 2-sleeve 0.38 mm Preview in background worker on real_lower / real_upper
        panel._on_preview()
        assert panel._preview_future is not None
        # Measured in PythonSlicer 3.9.10 on real_lower: ~100s 2-sleeve CAD + ~121s unvectorized sleeve/export-pkg QC (tracked in S3-PERF-7).
        panel._preview_future.result(timeout=360)
        panel._finish_preview()

        assert panel.last_preview is not None, f"Preview failed on {case_key}: {panel.status.text}"
        prev_md = panel.last_preview.metadata
        assert prev_md.get("secondary_implants_unapproved") is True
        assert prev_md["status"] == "ESTIMATED"
        assert prev_md["approval_implied"] is False
        assert len(prev_md["sleeves"]) == 2
        disk_prev_md = json.loads(Path(panel.last_preview.metadata_path).read_text(encoding="utf-8"))
        assert disk_prev_md.get("secondary_implants_unapproved") is True

        # All Preview QC diagnostics populated on UI thread (zero QC_UNAVAILABLE)
        assert panel.sleeve_fit_qc_error is None and panel.last_sleeve_fit_diagnostics is not None
        assert panel.export_package_qc_error is None and panel.last_export_package_diagnostics is not None
        assert panel.irrigation_stackup_qc_error is None and panel.last_irrigation_stackup_diagnostics is not None
        assert panel.sterilization_qc_error is None and panel.last_sterilization_diagnostics is not None
        assert panel.shrinkage_qc_error is None and panel.last_shrinkage_diagnostics is not None

        for name, diag in (
            ("export_package", panel.last_export_package_diagnostics),
            ("irrigation_stackup", panel.last_irrigation_stackup_diagnostics),
            ("sterilization", panel.last_sterilization_diagnostics),
            ("shrinkage", panel.last_shrinkage_diagnostics),
        ):
            assert type(diag) is dict
            assert diag["status"] in ("PASS", "FAIL", "UNKNOWN")
            qcd._audit_input_tree(diag, field_name=name)

        # #204 and #213 display 1 clean Vietnamese line each
        assert panel.export_package_qc_status.text and "\n" not in panel.export_package_qc_status.text
        assert panel.irrigation_stackup_qc_status.text and "\n" not in panel.irrigation_stackup_qc_status.text
        # #210/#211 UNKNOWN stays silent in panel
        if panel.last_sterilization_diagnostics["status"] != "FAIL":
            assert panel.sterilization_qc_banner.isVisible() is False
        if panel.last_shrinkage_diagnostics["status"] != "FAIL":
            assert panel.shrinkage_qc_banner.isVisible() is False

        # Zero ReviewGraph mutation
        assert {k: (a.version, a.state) for k, a in rg.a.items()} == rg_states_before
        assert list(rg.log) == rg_log_before

        # Clearing secondary drafts changes _export_key() and clears all 4 diagnostics
        session.multi_implant_drafts = ()
        panel.refresh()
        assert panel.last_export_package_diagnostics is None
        assert panel.last_irrigation_stackup_diagnostics is None
        assert panel.last_sterilization_diagnostics is None
        assert panel.last_shrinkage_diagnostics is None
    finally:
        panel._executor.shutdown(wait=True)


def _closed_box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, *, nx: int = 12, ny: int = 16, nz: int = 6
) -> Tuple[np.ndarray, np.ndarray]:
    """Subdivided closed manifold outward-oriented box mesh in CBCT_LPS (mm)."""
    xs = np.linspace(x0, x1, nx + 1, dtype=np.float64)
    ys = np.linspace(y0, y1, ny + 1, dtype=np.float64)
    zs = np.linspace(z0, z1, nz + 1, dtype=np.float64)
    idx_map: Dict[Tuple[int, int, int], int] = {}
    verts: List[Tuple[float, float, float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        out = idx_map.get(key)
        if out is None:
            out = len(verts)
            idx_map[key] = out
            verts.append((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return out

    faces: List[Tuple[int, int, int]] = []
    # +Z (top, outward +z) and -Z (bottom, outward -z)
    for ix in range(nx):
        for iy in range(ny):
            a, b, c, d = vid(ix, iy, nz), vid(ix + 1, iy, nz), vid(ix + 1, iy + 1, nz), vid(ix, iy + 1, nz)
            faces.extend(((a, b, c), (a, c, d)))
            a, b, c, d = vid(ix, iy, 0), vid(ix + 1, iy, 0), vid(ix + 1, iy + 1, 0), vid(ix, iy + 1, 0)
            faces.extend(((a, c, b), (a, d, c)))
    # +Y (outward +y) and -Y (outward -y)
    for ix in range(nx):
        for iz in range(nz):
            a, b, c, d = vid(ix, ny, iz), vid(ix + 1, ny, iz), vid(ix + 1, ny, iz + 1), vid(ix, ny, iz + 1)
            faces.extend(((a, c, b), (a, d, c)))
            a, b, c, d = vid(ix, 0, iz), vid(ix + 1, 0, iz), vid(ix + 1, 0, iz + 1), vid(ix, 0, iz + 1)
            faces.extend(((a, b, c), (a, c, d)))
    # +X (outward +x) and -X (outward -x)
    for iy in range(ny):
        for iz in range(nz):
            a, b, c, d = vid(nx, iy, iz), vid(nx, iy + 1, iz), vid(nx, iy + 1, iz + 1), vid(nx, iy, iz + 1)
            faces.extend(((a, b, c), (a, c, d)))
            a, b, c, d = vid(0, iy, iz), vid(0, iy + 1, iz), vid(0, iy + 1, iz + 1), vid(0, iy, iz + 1)
            faces.extend(((a, c, b), (a, d, c)))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_s2_2_demo_multi_sleeve_and_window_package_023mm_full_qc_and_clear(monkeypatch, tmp_path: Path):
    """Fast bounded-mesh 0.23 mm async Package export with 2 sleeves + 1 window + #195/#199/#204/#213/#210/#211."""
    from ivn.mesh_offset import vtk_available
    from ImplantVNLib.logic import reg_step

    if not vtk_available():
        pytest.skip("0.23 mm full-mesh Package VTK build runs under PythonSlicer (VTK available)")

    # Symmetric rectangular occlusal teeth plate (separable axes -> exact zero ICA shear & taper, N > 1000)
    gx, gy, gz = np.meshgrid(
        np.linspace(-20.0, 20.0, 15, dtype=np.float64),
        np.linspace(-30.0, 30.0, 18, dtype=np.float64),
        np.linspace(9.0, 10.0, 4, dtype=np.float64),
        indexing="ij",
    )
    teeth = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Bounded closed ridge block with >= 5 mm flat roof margin around both sleeves & window (>= 3.0 mm wall everywhere)
    mesh_v, mesh_f = _closed_box_mesh(13.0, 34.0, -16.0, 22.0, 4.5, 10.0, nx=5, ny=9, nz=2)
    bundle = _synthetic_real_bundle("lower")
    session = ShellSession(workflow_mode="demo")
    session.load_real_bundle(bundle)

    # Two separated sleeves along the arch (0 deg & +29 deg at r=25 -> 12.5 mm apart) + 1 compact 2x2x12 mm window at -20 deg
    pose1 = EditPose((25.0, 0.0, 6.5), (0.0, 0.0, -1.0), 4.0, 10.0)
    a2 = math.radians(29.0)
    pose2 = EditPose((25.0 * math.cos(a2), 25.0 * math.sin(a2), 6.5), (0.0, 0.0, -1.0), 4.0, 10.0)
    aw = math.radians(-20.0)
    w_center = (25.0 * math.cos(aw), 25.0 * math.sin(aw), 11.7)
    w_radial = (math.cos(aw), math.sin(aw), 0.0)
    w_tangent = (-math.sin(aw), math.cos(aw), 0.0)
    win_draft = WindowDraft(
        window_id=1,
        center_lps=w_center,
        x_axis_lps=w_radial,
        up_axis_lps=w_tangent,
        size_mm=(2.0, 2.0, 12.0),
        source="manual",
        size_source="user",
        fdi=44,
    )

    session.draft_implant_pose = pose1
    session.multi_implant_drafts = ((45, pose2, "", ""),)
    monkeypatch.setattr(reg_step, "teeth_target_from_bundle", lambda _b, _p: (teeth, None, {}))

    rg: ReviewGraph = session.gate.graph
    rg_states_before = {k: (a.version, a.state) for k, a in rg.a.items()}
    rg_log_before = list(rg.log)

    panel = _make_panel(monkeypatch, session, tmp_path)
    try:
        win_step = GuideWindowStep()
        win_step.windows.append(win_draft)
        win_panel = GuideWindowPanel(step=win_step, guide_provider=lambda: panel)
        win_panel._sync_guide_peer()
        panel.refresh()
        assert panel._auto_mode() is True
        panel._registered_mesh = lambda: (mesh_v, mesh_f)

        # Route async Package export (0.23 mm) through auto _on_export -> start_package -> _finish_package
        panel._on_export()
        assert panel._package_job is not None
        panel._package_job[0].result(timeout=180)
        panel._finish_package()

        assert panel.last_result is not None, f"Package export failed: {panel.status.text}"
        stl_path = Path(panel.last_result.stl_path)
        md_path = Path(panel.last_result.metadata_path)
        assert stl_path.is_file() and md_path.is_file()
        disk_md = json.loads(md_path.read_text(encoding="utf-8"))
        assert disk_md.get("secondary_implants_unapproved") is True
        assert disk_md["status"] == "ESTIMATED"
        assert disk_md["approval_implied"] is False
        assert disk_md["guide_parameters"]["spacing_mm"] == pytest.approx(0.23)
        assert disk_md["guide_parameters"]["n_sleeves"] == 2
        assert len(disk_md["windows"]) == 1

        # #195, #199, #204, #213, #210, #211 all cleanly populated on UI thread
        assert panel.sleeve_fit_qc_error is None and panel.last_sleeve_fit_diagnostics is not None
        assert panel.print_support_qc_error is None and panel.last_print_support_diagnostics is not None
        assert panel.export_package_qc_error is None and panel.last_export_package_diagnostics is not None
        assert panel.irrigation_stackup_qc_error is None and panel.last_irrigation_stackup_diagnostics is not None
        assert panel.sterilization_qc_error is None and panel.last_sterilization_diagnostics is not None
        assert panel.shrinkage_qc_error is None and panel.last_shrinkage_diagnostics is not None

        for name, diag in (
            ("export_package", panel.last_export_package_diagnostics),
            ("irrigation_stackup", panel.last_irrigation_stackup_diagnostics),
            ("sterilization", panel.last_sterilization_diagnostics),
            ("shrinkage", panel.last_shrinkage_diagnostics),
        ):
            assert type(diag) is dict
            assert diag["status"] in ("PASS", "FAIL", "UNKNOWN")
            qcd._audit_input_tree(diag, field_name=name)

        # #204 and #213 display 1 clean Vietnamese line each
        assert panel.export_package_qc_status.text and "\n" not in panel.export_package_qc_status.text
        assert panel.irrigation_stackup_qc_status.text and "\n" not in panel.irrigation_stackup_qc_status.text
        # Zero ReviewGraph mutation
        assert {k: (a.version, a.state) for k, a in rg.a.items()} == rg_states_before
        assert list(rg.log) == rg_log_before

        # Changing _export_key() clears all 4 diagnostics
        session.multi_implant_drafts = ()
        panel.refresh()
        assert panel.last_export_package_diagnostics is None
        assert panel.last_irrigation_stackup_diagnostics is None
        assert panel.last_sterilization_diagnostics is None
        assert panel.last_shrinkage_diagnostics is None
    finally:
        panel._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 6. Python 3.9 AST Cleanliness Across All 4 S2-2 Files
# ---------------------------------------------------------------------------


def test_s2_2_py39_ast_clean_for_all_four_files():
    targets = (
        ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "guide_export_panel.py",
        ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "guide_window_panel.py",
        ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_export_step.py",
        Path(__file__).resolve(),
    )
    for path in targets:
        src = path.read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src, f"Missing future annotations in {path.name}"
        ast.parse(src, filename=str(path), feature_version=(3, 9))

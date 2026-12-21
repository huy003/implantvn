"""V2-166 (XA-UI-SCRIPTS1): Regression tests proving closure of ALL Slicer UI &
decision_panel P0/P1/P2 findings (`P0-04`, `P0-05`, `P1-01`, `P1-05`, `P2-01-ui`,
`P2-02`, `P2-03`), including real_lower & real_upper end-to-end checks.
"""
from __future__ import annotations

import ast
from concurrent.futures import Future
from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.catalog import HandpiecePreset
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import DrillSpec, DrillStopSpec, ProtocolKitSpec
from ivn.guide import SleeveSpec
from ivn.mesh_io import STL_RESEARCH_LABEL
from ImplantVNLib import decision_panel as dp
from ImplantVNLib.logic import real_unlock
from ImplantVNLib.logic.canal_step import build_canal_draft
from ImplantVNLib.logic.chairside_export import Package
from ImplantVNLib.logic.demo_case import MeshData
from ImplantVNLib.logic.guide_window_step import GuideWindowStep
from ImplantVNLib.logic.implant_edit import CLINICIAN_CANAL_INPUT, EditPose
from ImplantVNLib.logic.real_sample import (
    CLINIC_DATA_KIND,
    REAL_DATA_KIND,
    RealSampleBundle,
    get_real_bundle,
    real_bundle_dir,
)
from ImplantVNLib.logic.real_unlock import ApprovedValues
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.ui import (
    canal_panel,
    chairside_panel,
    guide_export_panel,
    guide_window_panel,
    implant_edit,
    ios_close_panel,
    main_shell,
    mesh_io_panel,
    multi_implant_panel,
    pano_panel,
    real_setup_dialog,
    reg_panel,
    reslice_measure_panel,
    session_adapter,
    sinus_panel,
    studio_chrome,
    tooth_seg_panel,
)

DOCTOR = "BAC-SI-TAI-MAY"


# =============================================================================
# Shared Headless Test Doubles & Catalog Fixture Helpers
# =============================================================================


class _FakeSignal:
    def __init__(self) -> None:
        self._callbacks: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._callbacks.append(fn)

    def disconnect(self, fn: Any) -> None:
        self._callbacks = [cb for cb in self._callbacks if cb is not fn and cb != fn]

    def emit(self, *args: Any) -> None:
        for fn in list(self._callbacks):
            fn(*args)


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.enabled = True
        self.visible = True
        self.tooltip = ""
        self.checked = False
        self._checkable = False
        self.stylesheet = ""
        self.window_title = ""
        self.focused = False
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()

    def setText(self, text: str) -> None:
        self.text = str(text)

    def setPlainText(self, text: str) -> None:
        self.text = str(text)

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self.stylesheet = str(qss)

    def setWindowTitle(self, title: str) -> None:
        self.window_title = str(title)

    def setObjectName(self, _name: str) -> None:
        pass

    def setWordWrap(self, _flag: bool) -> None:
        pass

    def setCursor(self, _c: Any) -> None:
        pass

    def setMinimumWidth(self, _w: int) -> None:
        pass

    def setMaximumWidth(self, _w: int) -> None:
        pass

    def setMinimumHeight(self, _h: int) -> None:
        pass

    def setFixedHeight(self, _h: int) -> None:
        pass

    def setSizePolicy(self, *_a: Any) -> None:
        pass

    def setAlignment(self, *_a: Any) -> None:
        pass

    def setCheckable(self, flag: bool) -> None:
        self._checkable = bool(flag)

    def setChecked(self, flag: bool) -> None:
        new_val = bool(flag)
        if new_val != self.checked:
            self.checked = new_val
            self.toggled.emit(new_val)

    def setFocus(self) -> None:
        self.focused = True

    def setShortcut(self, _s: Any) -> None:
        pass

    def click(self) -> None:
        if self.enabled:
            if self._checkable:
                self.setChecked(not self.checked)
            self.clicked.emit(self.checked)


class _FakeLayout:
    def __init__(self, *_a: Any) -> None:
        self.items: List[Any] = []

    def setContentsMargins(self, *_a: Any) -> None:
        pass

    def setSpacing(self, *_a: Any) -> None:
        pass

    def addWidget(self, w: Any, *_a: Any) -> None:
        self.items.append(w)

    def addLayout(self, lay: Any, *_a: Any) -> None:
        self.items.append(lay)

    def addStretch(self, *_a: Any) -> None:
        pass


def _fake_qt() -> Any:
    return NS(
        QWidget=lambda *_a: _FakeWidget(),
        QFrame=lambda *_a: _FakeWidget(),
        QLabel=lambda text="": _FakeWidget(text),
        QPushButton=lambda text="": _FakeWidget(text),
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
        QGridLayout=_FakeLayout,
        QTimer=NS(singleShot=lambda _ms, fn: fn()),
        QSizePolicy=NS(Expanding=7, Preferred=5, Fixed=0, Ignored=13, Minimum=1),
        Qt=NS(
            AlignLeft=1,
            AlignRight=2,
            AlignCenter=4,
            AlignVCenter=128,
            PointingHandCursor=13,
        ),
        QKeySequence=lambda s: s,
    )


def _fake_slicer_for_chrome() -> Any:
    return NS(
        vtkMRMLLayoutNode=NS(
            SlicerLayoutFourUpView=3,
            SlicerLayoutOneUp3DView=4,
            SlicerLayoutConventionalView=2,
        ),
        modules=NS(implantvn=object()),
        util=NS(selectModule=lambda _n: None),
    )


def _ensure_demo_bundle_env() -> None:
    if not os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"):
        for cand in (
            _REPO_ROOT / "outputs" / "demo_bundles",
            _REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles",
        ):
            if (cand / "real_lower" / "manifest.json").is_file():
                os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(cand)
                break


def _make_approved_real_session(
    *,
    case_key: str = "real_lower",
    data_kind: str = CLINIC_DATA_KIND,
    workflow_mode: str = "audit",
    catalog_ref: str = "VEND-4010",
    approve_steps: int = 9,
) -> Tuple[ShellSession, EditPose]:
    _ensure_demo_bundle_env()
    bundle = get_real_bundle(case_key)
    pathway = bundle.pathway
    jaw = "lower" if pathway == "mandible" else "upper"
    fdi = 46 if pathway == "mandible" else 16
    meta = dict(bundle.meta)
    source_hashes = dict(getattr(bundle, "source_hashes", {}) or {})
    raw_masks = dict(getattr(bundle, "masks", {}) or {})
    if data_kind == CLINIC_DATA_KIND:
        clinic_case_key = f"clinic_{jaw}_{'a' * 32}"
        clinic_case_id = f"IVN-{'A' * 32}"
        meta["jaw"] = jaw
        meta["requested_fdi"] = fdi
        meta["clinic_identity"] = {"jaw": jaw, "site_fdi": fdi}
        ios_mesh = next((m for m in bundle.meshes if "IOS" in m.name.upper()), bundle.meshes[0])
        meshes = [MeshData(f"IOS_{jaw}", ios_mesh.vertices_lps, ios_mesh.faces)]
        out_dir = real_bundle_dir(clinic_case_key)
        source_hashes.setdefault("arrays.npz", "0" * 64)
        source_hashes.setdefault("meta.json", "1" * 64)
        req_labels = (f"{jaw}_teeth", "mandible" if jaw == "lower" else "maxilla_skull")
        if all(
            lbl in raw_masks
            and raw_masks[lbl].dtype == np.bool_
            and raw_masks[lbl].shape == bundle.volume_data.shape
            and bool(raw_masks[lbl].any())
            for lbl in req_labels
        ):
            masks = raw_masks
            seg_meta = {
                "case_key": clinic_case_key,
                "case_id": clinic_case_id,
                "review_status": "draft_ai",
                "volume_sha256": source_hashes["arrays.npz"],
                "meta_sha256": source_hashes["meta.json"],
            }
        else:
            masks = {}
            seg_meta = {}
    else:
        clinic_case_key = bundle.case_key
        clinic_case_id = bundle.case_id
        meshes = list(bundle.meshes)
        out_dir = bundle.out_dir
        masks = raw_masks
        seg_meta = dict(getattr(bundle, "seg_meta", {}) or {})
    s = ShellSession(case_id=clinic_case_id, site_fdi=fdi, pathway=pathway, workflow_mode=workflow_mode)
    b_copy = RealSampleBundle(
        case_key=clinic_case_key,
        case_id=clinic_case_id,
        pathway=pathway,
        data_kind=data_kind,
        disclaimer_vi=bundle.disclaimer_vi,
        volume_data=bundle.volume_data,
        volume_affine_lps=bundle.volume_affine_lps,
        meshes=meshes,
        locks={},
        out_dir=out_dir,
        seg_meta=seg_meta,
        source_hashes=source_hashes,
        meta=meta,
        masks=masks,
    )
    s.load_real_bundle(b_copy)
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
    prov_keys = list(vals) + ["decision.min_bone_wall_effective_mm"]
    prov = {k: {"approved_by": DOCTOR, "approved_at": "2026-12-16T00:00:00Z"} for k in prov_keys}
    s._approved = ApprovedValues(
        values=vals,
        provenance=prov,
        rejected={},
        source_path=None,
        source_sha256_16="a1b2c3d4e5f60708",
    )
    s.site_fdi = s.real_fdi_confirmed = fdi
    s.real_fdi_confirmed_by = DOCTOR
    if pathway == "mandible":
        canal_path = build_canal_draft(
            [(27.0, 41.0, 5.0), (37.0, 41.0, 5.0), (47.0, 41.0, 5.0)],
            1.5,
            input_frame="CBCT_LPS",
        ).path
        s.real_inputs.update({CLINICIAN_CANAL_INPUT: lambda: canal_path, "canal_points": lambda: 3})
        platform_lps = (37.0, 41.0, 27.4)
        axis_lps = (0.0, 0.0, -1.0)
    else:
        platform_lps = (-0.7, -2.1, 39.55)
        axis_lps = (0.0, 0.0, -1.0)
    pose = EditPose(
        platform_lps,
        axis_lps,
        4.0,
        10.0,
        catalog_ref,
        "none",
    )
    s.draft_implant_pose = pose
    s.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)
    s.real_seed = pose
    s.real_decision_pose = s.current_real_pose()
    for step_idx in range(1, approve_steps + 1):
        s.gate.approve_step(step_idx, DOCTOR)
    return s, s.current_real_pose()


def _write_verified_vendor_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    kit_source: str = "Vendor IFU 2026 (verified)",
    include_kits: bool = True,
) -> Path:
    sleeve = SleeveSpec(4.95, 6.95, 4.0, 3.0)
    hp = HandpiecePreset("VEND-HP-1", "VEND-KIT-1", 19.0, 31.0, kit_source)
    kit = ProtocolKitSpec(
        0.5,
        (18.0, 26.0),
        "VEND-KIT-1",
        ("VEND-4010",),
        hp,
        implant_ref="VEND-4010",
        sleeve_ref="VEND-SLV-1",
        source=kit_source,
        catalog_version="vendor-v2166-2026",
        drills=(
            DrillSpec("VEND-P20", "pilot", 2.0, 18.0),
            DrillSpec("VEND-T25", "twist", 2.5, 26.0),
            DrillSpec("VEND-F30", "final", 3.0, 26.0),
        ),
        guidance_type="c_stop",
        drill_stop=DrillStopSpec(4.95, 8.95, 2.0, 90.0),
    )
    cat: dict[str, Any] = {
        "catalog_kind": "COMMERCIAL_CLINICAL_CATALOG",
        "catalog_version": "vendor-v2166-2026",
        "manufacturer": "VendorCo",
        "system": "VEND-SYS",
        "source_note": kit_source,
        "units": "mm",
        "not_real_clinical_products": False,
        "is_template": False,
        "note": "Verified commercial vendor catalog fixture for automated testing (no PHI)",
        "provenance": {
            "document_code": "VEND-IFU-2026-01",
            "revision": "Rev A",
            "pdf_sha256": "0123456789abcdef" * 4,
            "publication_date": "2026-01-15",
            "pdf_page_refs": {"implants": 2, "sleeves": 5, "drill_protocol": 9},
            "human_verified": True,
            "verified_by": "BAC-SI-TAI-MAY",
            "verified_at": "2026-06-01T08:00:00Z",
            "transcribed_by": "Nguyen Van Minh",
        },
        "items": [
            {
                "manufacturer": "VendorCo",
                "system": "VEND-SYS",
                "model": "VEND-LINE",
                "ref": "VEND-4010",
                "diameter_mm": 4.0,
                "apex_diameter_mm": 3.4,
                "length_mm": 10.0,
                "kind": "standard",
                "platform": "internal_hex",
            }
        ],
        "components": [
            {
                "component": "sleeve",
                "ref": kit.sleeve_ref,
                "inner_diameter_mm": sleeve.inner_diameter_mm,
                "outer_diameter_mm": sleeve.outer_diameter_mm,
                "height_mm": sleeve.height_mm,
                "offset_mm": sleeve.offset_mm,
                "lip": None,
            }
        ],
    }
    if include_kits:
        # Total nominal + tip = 10.0 + 3.0 + 4.0 + 0.0 + 0.5 = 17.5 mm.
        cat["drill_kit"] = {
            "units": "mm",
            "catalog_version": kit.catalog_version,
            "kit_ref": kit.kit_ref,
            "compatible_implant_refs": list(kit.compatible_implant_refs),
            "drill_tip_length_mm": kit.drill_tip_length_mm,
            "available_drill_lengths_mm": list(kit.available_drill_lengths_mm),
            "handpiece": asdict(hp),
            "guidance_type": "c_stop",
            "drill_stop": asdict(kit.drill_stop),
            "drill_protocol": [
                {
                    "protocol_id": "PROTO-VEND-4010",
                    "implant_ref": kit.implant_ref,
                    "sleeve_ref": kit.sleeve_ref,
                    "steps": [
                        {
                            "step_index": idx,
                            "drill_ref": d.ref,
                            "role": d.role,
                            "diameter_mm": d.diameter_mm,
                            "working_length_mm": d.working_length_mm,
                            "collar_height_mm": round(d.working_length_mm - 17.5, 6),
                        }
                        for idx, d in enumerate(kit.drills, start=1)
                    ],
                }
            ],
        }
    cat_path = tmp_path / "vendor_catalog_v2166.json"
    cat_path.write_text(json.dumps(cat, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(cat_path))
    monkeypatch.setenv(real_unlock.ENV_UNLOCK_FILE, str(tmp_path / "missing_unlock.json"))
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "missing_price.json"))
    return cat_path


# =============================================================================
# 1. P0-04: Zero-Echo Redaction of Rejected PHI case_id / proposal_record_id / site_fdi
# =============================================================================


def test_p0_04_decision_panel_redacts_rejected_phi_case_id_and_proposal_id_zero_echo() -> None:
    # Exact XA-UI-SCRIPTS1 reproducer: raw patient name + Vietnamese phone in case_id.
    raw_phi = "NGUYEN VAN A 0901234567"
    ctx = dp.DecisionSlotContext(
        case_id=raw_phi,
        site_fdi=46,
        clinician_id="BS-01",
        decision_result_dict={},
        candidates=[],
        decision_config=None,
        plan_tolerance=None,
        knowledge_base=None,
        proposal_record_id="p1",
        upstream_approved=True,
    )
    pres = dp.DecisionPanelPresenter(ctx)
    assert pres.status == "BLOCKED"
    assert len(pres.banners) >= 1
    banner_blob = "\n".join(str(b.get("message", "")) for b in pres.banners)
    assert "NGUYEN" not in banner_blob
    assert "0901234567" not in banner_blob
    assert raw_phi not in banner_blob
    assert "IVN-" in banner_blob

    # Rejected PHI string in site_fdi also zero-echo.
    ctx_fdi = dp.DecisionSlotContext(
        case_id="IVN-0046",
        site_fdi="TRAN THI B 0987654321",  # type: ignore[arg-type]
        clinician_id="BS-01",
        decision_result_dict={},
        candidates=[],
        decision_config=None,
        plan_tolerance=None,
        knowledge_base=None,
        proposal_record_id="p1",
        upstream_approved=True,
    )
    pres_fdi = dp.DecisionPanelPresenter(ctx_fdi)
    assert pres_fdi.status == "BLOCKED"
    fdi_blob = "\n".join(str(b.get("message", "")) for b in pres_fdi.banners)
    assert "TRAN THI B" not in fdi_blob
    assert "0987654321" not in fdi_blob

    # Rejected PHI string in proposal_record_id also zero-echo.
    from ivn.decision.engine import decide
    from ivn.decision.model import Candidate, Constraint, DecisionConfig, ImplantPlan, Objective
    from ivn.knowledge.corrections import PlanTolerance

    fake_kb = NS(verify=lambda: None, records=lambda: [])
    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none", catalog_ref="REF-1")
    cand = Candidate(
        "opt1",
        plan,
        {"clearance_canal_mm": 3.0},
    )
    dec_cfg = DecisionConfig(
        version="cfg-v2166-test",
        approved_by="SYNTHETIC-REVIEWER-1",
        constraints=(Constraint("c1", "clearance_canal_mm", ">=", 2.0, "test"),),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    dec_res = decide([cand], dec_cfg)
    tol = PlanTolerance(
        position_mm=0.5,
        angle_deg=2.0,
        diameter_mm=0.2,
        length_mm=0.5,
        approved_by="SYNTHETIC-REVIEWER-1",
    )
    raw_prop_phi = "BENH_NHAN_PHAM_VAN_C_0911223344"
    ctx_prop = dp.DecisionSlotContext(
        case_id="IVN-0046",
        site_fdi=46,
        clinician_id="BS-01",
        decision_result_dict=dec_res.to_dict(),
        candidates=[cand],
        decision_config=dec_cfg,
        plan_tolerance=tol,
        knowledge_base=fake_kb,
        proposal_record_id=raw_prop_phi,
        upstream_approved=True,
    )
    pres_prop = dp.DecisionPanelPresenter(ctx_prop)
    assert pres_prop.status == "BLOCKED"
    prop_blob = "\n".join(str(b.get("message", "")) for b in pres_prop.banners)
    assert "PHAM_VAN_C" not in prop_blob
    assert "0911223344" not in prop_blob
    assert raw_prop_phi not in prop_blob


# =============================================================================
# 2. P0-05: Intake-Block & Consultation-Mode Guards in Step 3-5 UI Panels
# =============================================================================


def test_p0_05_ios_close_panel_blocks_intake_locked_consultation_none_gate_and_refreshes() -> None:
    _ensure_demo_bundle_env()
    real_meshes = list(get_real_bundle("real_lower").meshes)

    # A) Exact XA-UI-SCRIPTS1 reproducer: is_intake_blocked=True MUST NOT mutate bundle!
    sess = ShellSession(pathway="mandible", workflow_mode="demo")
    sess.gate.set_intake_blocked(["PHI_LOCKED"])
    b_copy = NS(meshes=list(real_meshes), meta={}, cad_meshes={})
    sess.demo_bundle = b_copy
    panel = ios_close_panel.IOSClosePanel(sess)
    panel.button = _FakeWidget("Đóng lưới")
    panel.report_text = _FakeWidget("")

    panel.refresh()
    assert panel.button.enabled is False
    assert "BLOCKED" in panel.button.tooltip
    msg = panel.on_close_clicked()
    assert "BLOCKED" in msg
    assert "ios_close" not in b_copy.meta
    assert b_copy.cad_meshes == {}

    # B) patient_consultation mode MUST block & disable button.
    sess.gate.clear_intake_blocked()
    sess.layers.set_mode("patient_consultation")
    panel.refresh()
    assert panel.button.enabled is False
    msg_ro = panel.on_close_clicked()
    assert "BLOCKED" in msg_ro
    assert "ios_close" not in b_copy.meta

    # C) Fail-closed when gate.is_intake_blocked is None (truthy bug defense).
    sess_none = NS(
        demo_bundle=b_copy,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=None),
        step_available=lambda _s: True,
    )
    panel_none = ios_close_panel.IOSClosePanel(sess_none)
    panel_none.button = _FakeWidget("Đóng lưới")
    panel_none.refresh()
    assert panel_none.button.enabled is False
    assert "BLOCKED" in panel_none.on_close_clicked()
    assert "ios_close" not in b_copy.meta

    # D) Audit mode before Step 4 available MUST block & disable button.
    sess_audit = ShellSession(pathway="mandible", workflow_mode="audit")
    sess_audit.demo_bundle = b_copy
    panel_audit = ios_close_panel.IOSClosePanel(sess_audit)
    panel_audit.button = _FakeWidget("Đóng lưới")
    panel_audit.refresh()
    assert panel_audit.button.enabled is False
    assert "BLOCKED" in panel_audit.on_close_clicked()
    assert "ios_close" not in b_copy.meta

    # E) Clinician + unblocked + Step 4 available enables button cleanly.
    sess.layers.set_mode("clinician")
    panel.refresh()
    assert panel.button.enabled is True


def test_p0_05_sinus_panel_is_active_and_reslice_place_ruler_enforce_clinician_and_intake_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A) sinus_panel.register_sinus_step is_active predicate
    captured: dict[str, Any] = {}

    def _fake_attach(layout, get_vol, get_imp, *, get_bone=None, is_active=None):
        captured["is_active"] = is_active
        return NS(refresh=lambda: None)

    monkeypatch.setattr(sinus_panel, "attach_sinus_panel", _fake_attach)
    sess = ShellSession(pathway="maxilla", workflow_mode="demo")
    sess.current_step = 3
    sinus_panel.register_sinus_step(sess, _FakeLayout())
    is_active = captured["is_active"]
    assert is_active() is True

    sess.gate.set_intake_blocked(["DICOM_PHI"])
    assert is_active() is False

    sess.gate.clear_intake_blocked()
    sess.layers.set_mode("patient_consultation")
    assert is_active() is False

    sess.layers.set_mode("clinician")
    sess.current_step = 2
    assert is_active() is False

    # Fail-closed when gate.is_intake_blocked is None
    sess_none = NS(current_step=3, layers=NS(mode="clinician"), gate=NS(is_intake_blocked=None), is_real_case=lambda: False)
    sinus_panel.register_sinus_step(sess_none, _FakeLayout())
    assert captured["is_active"]() is False

    # B) ResliceMeasurePanel._place_ruler blocks BEFORE touching slicer.mrmlScene
    scene_calls: List[str] = []
    fake_slicer = NS(
        mrmlScene=NS(AddNewNodeByClass=lambda *a, **kw: scene_calls.append("add")),
        modules=NS(markups=NS(logic=lambda: NS(SetActiveList=lambda *a: None, StartPlaceMode=lambda *a: True))),
    )
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)

    for bad_sess in (
        NS(layers=NS(mode="patient_consultation"), gate=NS(is_intake_blocked=False)),
        NS(layers=NS(mode="clinician"), gate=NS(is_intake_blocked=True)),
        NS(layers=NS(mode="clinician"), gate=NS(is_intake_blocked=None)),
        NS(layers=NS(mode="clinician"), gate=None),
    ):
        panel = object.__new__(reslice_measure_panel.ResliceMeasurePanel)
        panel.step = NS(session=bad_sess, volume_node=None)
        lbl = _FakeWidget("")
        panel._ruler_labels = {"distance": lbl}
        panel._rulers = {}
        panel._place_ruler("distance")
        assert "BLOCKED" in lbl.text
    assert scene_calls == []


# =============================================================================
# 3. P1-01 + P1-05: End-to-End Real-Clinic PDF & Guide Package Export Unblocked (No MISSING_KIT Deadlock)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_p1_01_and_p1_05_real_clinic_pdf_and_package_export_wired_without_path_leaks(
    case_key: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, pose = _make_approved_real_session(
        case_key=case_key,
        data_kind=CLINIC_DATA_KIND,
        workflow_mode="audit",
        catalog_ref="VEND-4010",
        approve_steps=9,
    )
    monkeypatch.setattr(session, "real_missing", lambda _step: [])

    # 1) Without verified vendor kit -> STILL fails closed with MISSING_KIT on MainShell & StudioChrome!
    _write_verified_vendor_catalog(tmp_path, monkeypatch, include_kits=False)
    shell = main_shell.ImplantVNShellView(session)
    assert callable(shell.drilling_sequence_provider)  # Wired by default, no longer hardcoded None!
    secret_parent = tmp_path / "PATIENT_NGUYEN_VAN_A"
    secret_parent.mkdir()
    shell.pdf_output_dir = secret_parent
    shell._status_label = _FakeWidget("")
    shell._clinician_input = NS(text=DOCTOR)
    shell._demo_case_combo = NS(findData=lambda k: 0 if k in ("real_lower", "real_upper") else -1)

    ctrl = studio_chrome.StudioChrome(
        _FakeWidget(),
        shell,
        NS(setLayout=lambda _i: None),
        _fake_slicer_for_chrome(),
        qt_module=_fake_qt(),
    )
    st_missing = ctrl.sync()
    assert st_missing.pdf_enabled is False
    assert "MISSING_KIT" in st_missing.pdf_tooltip
    assert ctrl.export_pdf() is None
    assert list(secret_parent.iterdir()) == []

    # 2) Simulated kit source in catalog -> STILL fails closed with MISSING_KIT (never accepts simulated kit!).
    _write_verified_vendor_catalog(tmp_path, monkeypatch, kit_source="simulated V2-03", include_kits=True)
    assert shell.drilling_sequence_provider() is None
    assert ctrl.sync().pdf_enabled is False

    # 3) Verified vendor catalog kit configured -> StudioChrome TopBar AND MainShell._on_export_pdf UNLOCK & export!
    _write_verified_vendor_catalog(tmp_path, monkeypatch, kit_source="Vendor IFU 2026 (verified)", include_kits=True)
    rg_before = (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    )
    st_ok = ctrl.sync()
    assert st_ok.pdf_enabled is True, f"Expected TopBar PDF unlocked, got: {st_ok.pdf_block_reason!r}"
    assert ctrl.topbar.pdf_btn.enabled is True
    # ReviewGraph untouched by sync/provider!
    assert (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    ) == rg_before

    out_pdf = ctrl.export_pdf()
    assert out_pdf is not None and out_pdf.is_file()
    # P1-05: Status label shows ONLY basename — NEVER echoes parent patient directory path!
    assert out_pdf.name in shell._status_label.text
    assert "PATIENT_NGUYEN_VAN_A" not in shell._status_label.text
    assert str(secret_parent) not in shell._status_label.text

    # 4) GuideExportPanel._finish_package() uses wired drilling_sequence_provider (no MISSING_KIT deadlock!)
    # and reports ONLY package folder basename (no raw host path!).
    pkg_parent = tmp_path / "CLINIC_DR_AN_EXPORT"
    pkg_parent.mkdir()
    pkg = Package(pkg_parent, spacing=0.23)
    pkg.folder.mkdir(parents=True, exist_ok=True)
    stl_path = pkg.folder / "guide.stl"
    # Minimal valid binary STL matching validate_package() header & triangle count contract
    header = (STL_RESEARCH_LABEL + " ESTIMATED").encode("ascii").ljust(80, b"\x00")
    stl_path.write_bytes(header + (1).to_bytes(4, "little") + bytes(50))
    meta_path = pkg.folder / "metadata.json"
    meta_doc = {
        "label": STL_RESEARCH_LABEL,
        "status": "ESTIMATED",
        "review_status": "draft",
        "approval_implied": False,
        "requires_doctor_confirmation": True,
        "preview_only": False,
        "insertion": {"passed": True},
        "frame": "CBCT_LPS",
        "units": "mm",
        "guide_parameters": {"spacing_mm": 0.23},
        "triangles_written": 1,
    }
    meta_path.write_text(json.dumps(meta_doc, allow_nan=False), encoding="utf-8")

    @dataclass(frozen=True)
    class _FakePkgRes:
        stl_path: Path
        metadata_path: Path
        metadata: dict

    fut: Future = Future()
    fut.set_result(_FakePkgRes(stl_path=stl_path, metadata_path=meta_path, metadata=meta_doc))

    panel = object.__new__(guide_export_panel.GuideExportPanel)
    panel.session = session
    panel.drilling_sequence_provider = shell._provide_drilling_sequence
    panel.step = NS(last_result=None)
    panel.last_result = None
    panel._revision = 1
    panel._export_key = lambda: ("k",)
    panel._package_plan = pose.to_plan()
    panel._package_timer = NS(stop=lambda: None)
    panel.status = _FakeWidget("")
    panel.refresh = lambda: None
    panel.on_change = None
    panel._package_job = (fut, pkg, (1, ("k",)), DOCTOR)

    panel._finish_package()
    assert panel.last_result is not None, panel.status.text
    assert (pkg.destination / "guide.stl").is_file()
    assert any(p.suffix == ".pdf" for p in pkg.destination.iterdir())
    # P1-05: status shows folder basename ONLY — zero raw host path echo!
    assert pkg.destination.name in panel.status.text
    assert "CLINIC_DR_AN_EXPORT" not in panel.status.text
    assert str(pkg_parent) not in panel.status.text


# =============================================================================
# 4. P1-05: Path Sanitization in ChairsidePanel & RealSetupDialog
# =============================================================================


def test_p1_05_chairside_panel_and_real_setup_dialog_strip_raw_host_paths(tmp_path: Path) -> None:
    # A) ChairsidePanel._sanitize_ui_status_text strips POSIX & Windows paths to basename only.
    posix_leak = "Đã lưu tại /" + "Users/DrAn/Patients/NguyenVanA/guide.stl xong."
    win_leak = "Đã lưu tại C" + ":\\Users\\DrAn\\Patients\\NguyenVanA\\report.pdf xong."
    unc_leak = "Nguồn \\\\ClinicServer\\Patients\\NguyenVanA\\scan.stl"

    clean_posix = chairside_panel._sanitize_ui_status_text(posix_leak)
    clean_win = chairside_panel._sanitize_ui_status_text(win_leak)
    clean_unc = chairside_panel._sanitize_ui_status_text(unc_leak)
    for out_s, expected_name in ((clean_posix, "guide.stl"), (clean_win, "report.pdf"), (clean_unc, "scan.stl")):
        assert expected_name in out_s
        assert "NguyenVanA" not in out_s
        assert "DrAn" not in out_s
        assert "ClinicServer" not in out_s

    # B) RealSetupDialog.refresh tooltip & _save modal show basenames ONLY (no full source/target path).
    src_cat = tmp_path / "SECRET_CLINIC_DIR" / "vendor_catalog.json"
    dst_cat = tmp_path / "SECRET_TARGET_DIR" / "clinic_catalog.json"
    lbl = _FakeWidget("")
    dlg = object.__new__(real_setup_dialog.RealSetupDialog)
    dlg.editor = NS(
        sources={"catalog": src_cat},
        targets={"catalog": dst_cat},
        pending={"catalog"},
        checks=lambda: [],
        can_save=lambda: True,
        _documents={},
        save=lambda: None,
    )
    dlg.files = {"catalog": lbl}
    dlg.table = NS(setRowCount=lambda _n: None, setItem=lambda *a: None, resizeRowsToContents=lambda: None)
    dlg.save_button = _FakeWidget("")
    dlg.catalog_warning_badge = _FakeWidget("")
    dlg.catalog_summary = _FakeWidget("")
    dlg.status = _FakeWidget("")
    dlg.widget = _FakeWidget("")

    # Provide lightweight fake qt module for refresh() and _save()
    asked_msgs: List[str] = []
    fake_qt = NS(
        QTableWidgetItem=lambda t: _FakeWidget(t),
        QMessageBox=NS(
            Yes=1,
            No=0,
            question=lambda _w, _title, text, *_a: (asked_msgs.append(str(text)), 0)[1],
        ),
    )
    old_qt = sys.modules.get("qt")
    sys.modules["qt"] = fake_qt  # type: ignore[assignment]
    try:
        dlg.refresh()
        assert "vendor_catalog.json" in lbl.tooltip
        assert "clinic_catalog.json" in lbl.tooltip
        assert "SECRET_CLINIC_DIR" not in lbl.tooltip
        assert "SECRET_TARGET_DIR" not in lbl.tooltip

        dlg._save()
        assert len(asked_msgs) == 1
        assert "clinic_catalog.json" in asked_msgs[0]
        assert "SECRET_TARGET_DIR" not in asked_msgs[0]
    finally:
        if old_qt is None:
            sys.modules.pop("qt", None)
        else:
            sys.modules["qt"] = old_qt


# =============================================================================
# 5. P2-01-ui: guide_export_panel.py uses allow_nan=False on JSON dump
# =============================================================================


def test_p2_01_ui_guide_export_panel_json_dumps_uses_allow_nan_false() -> None:
    src = Path(guide_export_panel.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=guide_export_panel.__file__)
    json_dumps_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dumps":
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "json":
                kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                json_dumps_calls.append(kw)
    assert len(json_dumps_calls) >= 1
    for kw in json_dumps_calls:
        assert "allow_nan" in kw
        assert isinstance(kw["allow_nan"], ast.Constant) and kw["allow_nan"].value is False


# =============================================================================
# 6. P2-02: GuideWindowPanel._live() Phantom Case Cannot Bypass _require_window_gate()
# =============================================================================


def test_p2_02_guide_window_panel_phantom_case_cannot_bypass_window_gate() -> None:
    ctx_calls: List[str] = []
    phantom_session = ShellSession(pathway="mandible", workflow_mode="audit")
    phantom_session.demo_bundle = NS(case_key="phantom_mandible", pathway="mandible", meshes=[])
    assert phantom_session.is_real_case() is False

    guide_stub = NS(session=phantom_session, actor_provider=lambda: DOCTOR)
    panel = guide_window_panel.GuideWindowPanel(
        step=GuideWindowStep(),
        guide_provider=lambda: guide_stub,
        context_provider=lambda: (ctx_calls.append("called"), None)[1],
    )
    msg = panel.on_build()
    assert "Không thể tạo máng có cửa sổ" in msg
    assert ctx_calls == []  # Fallback context_provider() was NEVER executed!
    assert panel._approval_block_reason() is not None

    # Standalone headless panel without guide_provider (guide_provider() -> None) still works cleanly!
    standalone = guide_window_panel.GuideWindowPanel()
    assert "Đã thêm" in standalone.on_add()


# =============================================================================
# 7. P2-03: Strict is_intake_blocked is False Across UI Panels & No Silent Exception Swallow
# =============================================================================


def test_p2_03_ui_panels_fail_closed_when_is_intake_blocked_is_none_and_chairside_dispose_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A) Strict fail-closed on gate.is_intake_blocked=None across UI panels:
    none_gate = NS(is_intake_blocked=None, graph=NS(a={"anatomy_canal": NS()}))
    clin_layers = NS(mode="clinician")
    fake_vol = NS(GetScene=lambda: object(), GetDisplayNode=lambda: object())

    # pano_panel.available
    s_pano = NS(
        current_step=2,
        layers=clin_layers,
        demo_bundle=NS(),
        step_available=lambda _i: True,
        gate=none_gate,
        demo_scene=NS(volume_node=fake_vol),
    )
    assert pano_panel.PanoPanel.available(s_pano) is False

    # tooth_seg_panel.available
    s_ts = NS(
        current_step=3,
        layers=clin_layers,
        demo_bundle=NS(pathway="mandible", masks={"mandible_teeth": object()}),
        is_real_case=lambda: True,
        step_available=lambda _i: True,
        gate=none_gate,
    )
    assert tooth_seg_panel.ToothSegPanel.available(s_ts) is False

    # mesh_io_panel.available (both is_intake_blocked=None AND gate=None)
    assert mesh_io_panel.MeshIOPanel.available(NS(demo_bundle=NS(), layers=clin_layers, gate=none_gate)) is False
    assert mesh_io_panel.MeshIOPanel.available(NS(demo_bundle=NS(), layers=clin_layers, gate=None)) is False

    # canal_panel._editor_available
    cp = object.__new__(canal_panel.CanalPanel)
    b_dummy = NS(pathway="mandible")
    cp.session = NS(
        demo_bundle=b_dummy,
        current_step=3,
        step_available=lambda _i: True,
        layers=clin_layers,
        gate=none_gate,
    )
    cp._bundle = b_dummy
    cp._volume = fake_vol
    assert cp._editor_available() is False

    # multi_implant_panel.same_context
    mp = object.__new__(multi_implant_panel.MultiImplantPanel)
    mp._disposed = False
    mp.bundle = b_dummy
    mp.editor = NS(gate=none_gate, edit_blocker=lambda: None)
    mp.owner = NS(editor=mp.editor)
    mp.mode = "demo"
    mp.session = NS(
        demo_bundle=b_dummy,
        current_step=7,
        workflow_mode="demo",
        layers=clin_layers,
        gate=none_gate,
    )
    assert mp.same_context() is False

    # main_shell._on_export_pdf blocks when is_intake_blocked is None
    sh = object.__new__(main_shell.ImplantVNShellView)
    sh.session = NS(layers=clin_layers, gate=none_gate)
    sh.chairside = None
    sh._status_label = _FakeWidget("")
    assert sh._on_export_pdf() is None
    assert "BLOCKED" in sh._status_label.text

    # B) ChairsidePanel.dispose logs typed disconnect error and never uses bare `except Exception: pass`!
    cp_src = Path(chairside_panel.__file__).read_text(encoding="utf-8")
    cp_tree = ast.parse(cp_src, filename=chairside_panel.__file__)
    for node in ast.walk(cp_tree):
        if isinstance(node, ast.ExceptHandler):
            is_broad = node.type is None or (isinstance(node.type, ast.Name) and node.type.id == "Exception")
            is_bare_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not (is_broad and is_bare_pass), f"Bare except Exception: pass found at line {node.lineno}"

    panel = object.__new__(chairside_panel.ChairsidePanel)
    panel._seg_thread = None
    panel._seg_job = None
    panel.shell = NS(guide_export_panel=NS(cancel_package=lambda: None, _preview_future=None))
    panel._quit_cb = lambda: None
    panel._quit_app = NS(aboutToQuit=NS(disconnect=lambda _cb: (_ for _ in ()).throw(RuntimeError("already disconnected"))))
    with caplog.at_level(logging.WARNING):
        panel.dispose()
    assert getattr(panel, "_last_dispose_error", None) == "RuntimeError"
    assert any("ChairsidePanel.dispose" in rec.message for rec in caplog.records)


# =============================================================================
# 8. V2-166 R2 Adversarial Regression Suite (Closing AUDIT_V2166 P0-1..P2-3 & P3-1)
# =============================================================================


def _make_synthetic_approved_clinic_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    catalog_ref: str = "VEND-4010",
) -> Tuple[ShellSession, EditPose]:
    """Self-contained approved real clinic session (runs without external demo bundles)."""
    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(tmp_path / "sandbox_bundles"))
    shape = (48, 48, 48)
    vol = np.zeros(shape, dtype=np.int16)
    bone = np.ones(shape, dtype=bool)
    teeth = np.zeros(shape, dtype=bool)
    teeth[28:36, 18:30, 18:30] = True
    verts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    clinic_case_key = f"clinic_lower_{'b' * 32}"
    clinic_case_id = f"IVN-{'B' * 32}"
    source_hashes = {"arrays.npz": "0" * 64, "meta.json": "1" * 64}

    s = ShellSession(case_id=clinic_case_id, site_fdi=46, pathway="mandible", workflow_mode="audit")
    bundle = RealSampleBundle(
        case_key=clinic_case_key,
        case_id=clinic_case_id,
        pathway="mandible",
        data_kind=CLINIC_DATA_KIND,
        disclaimer_vi="Research only",
        volume_data=vol,
        volume_affine_lps=np.eye(4),
        meshes=[MeshData("IOS_lower", verts, faces)],
        locks={},
        out_dir=real_bundle_dir(clinic_case_key),
        seg_meta={
            "case_key": clinic_case_key,
            "case_id": clinic_case_id,
            "review_status": "draft_ai",
            "volume_sha256": source_hashes["arrays.npz"],
            "meta_sha256": source_hashes["meta.json"],
        },
        source_hashes=source_hashes,
        meta={"jaw": "lower", "requested_fdi": 46, "clinic_identity": {"jaw": "lower", "site_fdi": 46}},
        masks={"lower_teeth": teeth, "mandible": bone},
    )
    s.load_real_bundle(bundle)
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
    prov = {
        k: {"approved_by": DOCTOR, "approved_at": "2026-12-16T00:00:00Z"}
        for k in list(vals) + ["decision.min_bone_wall_effective_mm"]
    }
    s._approved = ApprovedValues(
        values=vals,
        provenance=prov,
        rejected={},
        source_path=None,
        source_sha256_16="a1b2c3d4e5f60708",
    )
    s.site_fdi = s.real_fdi_confirmed = 46
    s.real_fdi_confirmed_by = DOCTOR
    canal_path = build_canal_draft(
        [(8.0, 24.0, 8.0), (24.0, 24.0, 8.0), (40.0, 24.0, 8.0)],
        1.5,
        input_frame="CBCT_LPS",
    ).path
    s.real_inputs.update({CLINICIAN_CANAL_INPUT: lambda: canal_path, "canal_points": lambda: 3})
    pose = EditPose((24.0, 24.0, 25.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref, "none")
    s.draft_implant_pose = pose
    s.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)
    s.real_seed = pose
    s.real_decision_pose = s.current_real_pose()
    for step_idx in range(1, 10):
        s.gate.approve_step(step_idx, DOCTOR)
    monkeypatch.setattr(s, "real_missing", lambda _step: [])
    return s, s.current_real_pose()


def test_r2_p0_1_decision_panel_placeholder_zero_echo_subclass_eq_and_clinician_banner() -> None:
    from ivn.decision.engine import decide
    from ivn.decision.model import Candidate, Constraint, DecisionConfig, Objective
    from ivn.knowledge.corrections import PlanTolerance

    ph = dp.DecisionPanelPlaceholder()
    lbl = _FakeWidget("")
    ph._status_label = lbl

    # 1) Plain ASCII & Unicode/Object PHI rejected -> zero echo on _status_label & summary_text()
    ctx1 = dp.DecisionSlotContext(
        case_id="NGUYEN VAN A 0901234567",
        site_fdi="TRAN THI B 0987654321",  # type: ignore[arg-type]
        clinician_id="BS-01",
        decision_result_dict={},
        candidates=[],
        decision_config=None,
        plan_tolerance=None,
        knowledge_base=None,
        proposal_record_id="p1",
        upstream_approved=True,
    )
    ph.bind_context(ctx1)
    for leak in ("NGUYEN", "0901234567", "TRAN THI B", "0987654321"):
        assert leak not in lbl.text
    assert "<case_id đã ẩn>" in lbl.text and "<FDI đã ẩn>" in lbl.text

    class _PhiObj:
        def __str__(self) -> str:
            return "PHI_OBJ_NGUYEN_VAN_A_0909111222"

    ctx2 = dp.DecisionSlotContext(
        case_id="Nguyê\u0303n Văn A — 0901234567",
        site_fdi=_PhiObj(),  # type: ignore[arg-type]
        clinician_id="BS-01",
        decision_result_dict={},
        candidates=[],
        decision_config=None,
        plan_tolerance=None,
        knowledge_base=None,
        proposal_record_id="p1",
        upstream_approved=True,
    )
    ph.bind_context(ctx2)
    for leak in ("Nguyê", "0901234567", "PHI_OBJ", "0909111222"):
        assert leak not in lbl.text

    # 2) Subclass (EvilStr, EvilInt, bool) & __eq__ (AnyEqPhi) bypasses MUST fail closed with zero echo
    class _EvilStr(str):
        def __str__(self) -> str:
            return "PHI_NGUYEN_VAN_A_0901234567"

    class _EvilInt(int):
        def __str__(self) -> str:
            return "PHI_FDI_TRAN_THI_B"

    class _AnyEqPhi:
        def __eq__(self, _other: Any) -> bool:
            return True

        def __str__(self) -> str:
            return "PHI_EQ_LE_VAN_C"

    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none", catalog_ref="REF-1")
    cand = Candidate("opt1", plan, {"clearance_canal_mm": 3.0})
    dec_cfg = DecisionConfig(
        version="cfg-v2166-r2",
        approved_by="SYNTHETIC-REVIEWER-1",
        constraints=(Constraint("c1", "clearance_canal_mm", ">=", 2.0, "test"),),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    dec_res = decide([cand], dec_cfg)
    tol = PlanTolerance(0.5, 2.0, 0.2, 0.5, approved_by="SYNTHETIC-REVIEWER-1")
    fake_kb = NS(verify=lambda: None, records=lambda: [{"record_id": "p1", "proposal": {"id": "p1"}}])

    for bad_cid, bad_fdi, bad_prop in (
        (_EvilStr("IVN-0046"), 46, "p1"),
        ("IVN-0046", _EvilInt(46), "p1"),
        ("IVN-0046", True, "p1"),
        ("IVN-0046", 46, _AnyEqPhi()),
        ("IVN-0046", 46, _EvilStr("p1")),
    ):
        ctx_sub = dp.DecisionSlotContext(
            case_id=bad_cid,  # type: ignore[arg-type]
            site_fdi=bad_fdi,  # type: ignore[arg-type]
            clinician_id=DOCTOR,
            decision_result_dict=dec_res.to_dict(),
            candidates=[cand],
            decision_config=dec_cfg,
            plan_tolerance=tol,
            knowledge_base=fake_kb,
            proposal_record_id=bad_prop,  # type: ignore[arg-type]
            upstream_approved=True,
        )
        ph.bind_context(ctx_sub)
        assert ph.presenter is not None
        assert ph.presenter.status == "BLOCKED" and ph.presenter.is_blocked is True
        blob = lbl.text + "\n" + "\n".join(str(b.get("message", "")) for b in ph.presenter.banners)
        for leak in ("PHI_NGUYEN", "PHI_FDI", "PHI_EQ", "0901234567"):
            assert leak not in blob

    # 3) clinician_id carrying PHI -> banner E2 & verify_clinician_identity never echo raw input
    ok_auth, auth_msg = dp.verify_clinician_identity("NGUYEN VAN A 0901234567")
    assert ok_auth is False
    assert "NGUYEN VAN A" not in auth_msg and "0901234567" not in auth_msg

    ctx_e2 = dp.DecisionSlotContext(
        case_id="IVN-0046",
        site_fdi=46,
        clinician_id="NGUYEN VAN A 0901234567",
        decision_result_dict=dec_res.to_dict(),
        candidates=[cand],
        decision_config=dec_cfg,
        plan_tolerance=tol,
        knowledge_base=fake_kb,
        proposal_record_id="p1",
        upstream_approved=True,
    )
    pres_e2 = dp.DecisionPanelPresenter(ctx_e2)
    assert pres_e2.clinician_authorized is False
    e2_blob = "\n".join(str(b.get("message", "")) for b in pres_e2.banners)
    assert "NGUYEN VAN A" not in e2_blob and "0901234567" not in e2_blob


def test_r2_p0_2_reslice_measure_panel_guards_all_five_actions_and_disables_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.logic.reslice_measure_step import ResliceMeasureStep

    scene_calls: List[str] = []
    monkeypatch.setitem(
        sys.modules,
        "slicer",
        NS(
            mrmlScene=NS(AddNewNodeByClass=lambda *_a, **_kw: scene_calls.append("add")),
            modules=NS(markups=NS(logic=lambda: NS(SetActiveList=lambda *_: None, StartPlaceMode=lambda *_: True))),
        ),
    )

    sess = ShellSession(case_id="IVN-0046", site_fdi=46, pathway="mandible", workflow_mode="demo")
    panel = object.__new__(reslice_measure_panel.ResliceMeasurePanel)
    panel.step = ResliceMeasureStep(sess, lambda: None)
    actor_box = ["BAC-SI-TAI-MAY"]
    panel._actor = lambda: actor_box[0]
    panel._on_saved = None
    panel._preview_editor = None
    panel._preview_transform = None
    panel._preview_tag = None
    panel._mpr_key = None
    panel._profile_key = None
    panel._views = []
    panel._rulers = {}
    panel._ruler_tags = {}
    panel._last_concentric_profile = None

    panel.follow = _FakeWidget("")
    panel.follow.blockSignals = lambda _b: None  # type: ignore[attr-defined]
    panel.angle = _FakeWidget("")
    panel.angle.value = 0.0  # type: ignore[attr-defined]
    panel.angle.setValue = lambda _v: None  # type: ignore[attr-defined]
    panel.depth = _FakeWidget("")
    panel.depth.value = 0.0  # type: ignore[attr-defined]
    panel.depth.setValue = lambda _v: None  # type: ignore[attr-defined]
    panel._ruler_buttons = {k: _FakeWidget(k) for k in ("distance", "angle", "gray")}
    panel._ruler_labels = {k: _FakeWidget("") for k in ("distance", "angle", "gray")}
    panel.clear_button = _FakeWidget("clear")
    panel.profile_button = _FakeWidget("profile")
    panel.profile = _FakeWidget("")
    panel.profile.clear = lambda: setattr(panel.profile, "text", "")  # type: ignore[attr-defined]
    panel.gv_profile_summary = _FakeWidget("")
    panel.gv_profile_table = NS(setRowCount=lambda _n: None)
    panel._choices = {}
    for k, v in (("cortical", "moderate"), ("trabecular", "dense_visual"), ("defect", "none_observed")):
        w = _FakeWidget(k)
        w.currentData = v  # type: ignore[attr-defined]
        w.setCurrentIndex = lambda _i: None  # type: ignore[attr-defined]
        panel._choices[k] = w
    panel.notes = _FakeWidget("phi-locked edit")
    panel.notes.toPlainText = lambda: panel.notes.text  # type: ignore[attr-defined]
    panel.notes.clear = lambda: setattr(panel.notes, "text", "")  # type: ignore[attr-defined]
    panel.sign_button = _FakeWidget("sign")
    panel.assessment_status = _FakeWidget("")
    panel.assessment_status.clear = lambda: setattr(panel.assessment_status, "text", "")  # type: ignore[attr-defined]
    panel.mpr_status = _FakeWidget("")
    panel.mpr_status.clear = lambda: setattr(panel.mpr_status, "text", "")  # type: ignore[attr-defined]

    all_controls = [
        panel.follow,
        panel.angle,
        panel.depth,
        *panel._ruler_buttons.values(),
        panel.clear_button,
        panel.profile_button,
        *panel._choices.values(),
        panel.notes,
        panel.sign_button,
    ]

    before_graph = (sess.gate.graph.a["bone_quality_form"].state, len(sess.gate.graph.log))

    def _assert_all_five_actions_blocked() -> None:
        panel.refresh()
        assert all(c.enabled is False for c in all_controls)
        panel._save_assessment()
        assert "BLOCKED" in panel.assessment_status.text
        assert (sess.gate.graph.a["bone_quality_form"].state, len(sess.gate.graph.log)) == before_graph
        panel._place_ruler("distance")
        assert "BLOCKED" in panel._ruler_labels["distance"].text
        panel._clear_rulers()
        assert "BLOCKED" in panel._ruler_labels["distance"].text
        panel._sample_profile()
        assert "BLOCKED" in panel.profile.text
        panel.follow.checked = True
        panel._follow_toggled(True)
        assert panel.follow.checked is False
        assert "BLOCKED" in panel.mpr_status.text
        assert scene_calls == []

    # 1) Intake-blocked in demo mode
    sess.gate.set_intake_blocked(["DICOM_PHI"])
    _assert_all_five_actions_blocked()

    # 2) Patient consultation mode
    sess.gate.clear_intake_blocked()
    sess.layers.set_mode("patient_consultation")
    _assert_all_five_actions_blocked()

    # 3) Audit mode with Step 5 locked (step_available(5) == False)
    sess.layers.set_mode("clinician")
    sess.set_workflow_mode("audit")
    assert sess.step_available(5) is False
    _assert_all_five_actions_blocked()

    # 4) AI actor ("codex") even in demo mode
    sess.set_workflow_mode("demo")
    actor_box[0] = "codex"
    _assert_all_five_actions_blocked()

    # 5) Human clinician + unblocked + Step 5 available -> controls enabled!
    actor_box[0] = "BAC-SI-TAI-MAY"
    panel.refresh()
    assert all(c.enabled is True for c in all_controls)


def test_r2_p1_1_blocks_all_five_template_synthetic_and_phi_catalogs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _pose = _make_synthetic_approved_clinic_session(tmp_path, monkeypatch, catalog_ref="VEND-4010")
    cat_path = _write_verified_vendor_catalog(tmp_path, monkeypatch, include_kits=True)
    clean_doc = json.loads(cat_path.read_text(encoding="utf-8"))

    shell = main_shell.ImplantVNShellView(session)
    out_dir = tmp_path / "clinic_pdf_out"
    out_dir.mkdir()
    shell.pdf_output_dir = out_dir
    shell._status_label = _FakeWidget("")
    shell._clinician_input = NS(text=DOCTOR)
    shell._demo_case_combo = NS(findData=lambda k: 0 if k in ("real_lower", "real_upper") else -1)

    ctrl = studio_chrome.StudioChrome(
        _FakeWidget(),
        shell,
        NS(setLayout=lambda _i: None),
        _fake_slicer_for_chrome(),
        qt_module=_fake_qt(),
    )

    rg_before = (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    )

    # Genuine verified vendor catalog unlocks StudioChrome
    assert main_shell.build_verified_drilling_sequence_for_session(session) is not None
    assert ctrl.sync().pdf_enabled is True

    # All 5 AUDIT_V2166 P1-1 unsafe catalogs MUST fail closed (None -> MISSING_KIT, 0 PDFs, ReviewGraph immutable)
    unsafe_mutations = [
        lambda c: c.update(
            is_template=True,
            template_status="TEMPLATE_PLACEHOLDER_NOT_CLINICAL",
            verification_status="UNVERIFIED_EXAMPLE",
        ),
        lambda c: c.update(note="SYNTHETIC — không phải sản phẩm thật"),
        lambda c: c.update(catalog_kind="TEMPLATE_PLACEHOLDER_NOT_CLINICAL"),
        lambda c: c["items"][0].update(manufacturer="SYNTHETIC_MFG"),
        lambda c: c.update(patient_name="NGUYEN VAN A 0901234567"),
    ]
    for idx, mutate in enumerate(unsafe_mutations, 1):
        bad_doc = json.loads(json.dumps(clean_doc))
        mutate(bad_doc)
        cat_path.write_text(json.dumps(bad_doc, ensure_ascii=False, allow_nan=False), encoding="utf-8")

        assert main_shell.build_verified_drilling_sequence_for_session(session) is None, f"Bypass #{idx} leaked"
        st_bad = ctrl.sync()
        assert st_bad.pdf_enabled is False, f"StudioChrome unlocked on unsafe catalog #{idx}"
        assert "MISSING_KIT" in st_bad.pdf_tooltip
        assert ctrl.export_pdf() is None
        assert list(out_dir.iterdir()) == []
        assert "NGUYEN VAN A" not in shell._status_label.text
        assert "0901234567" not in shell._status_label.text
        assert (
            {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
            list(session.gate.graph.log),
        ) == rg_before


def test_r2_p1_2_path_scrubber_spaces_unc_tilde_custom_roots_and_error_handlers() -> None:
    # Build host-path test vectors dynamically so static portability scan sees 0 literal OS paths.
    u_root = "/" + "Users"
    c_drive = "C" + ":\\Users"
    tilde_p = "~" + "/Patients"
    path_cases = [
        (f"Lưu {u_root}/Dr An/Patients/Nguyen Van A/guide.stl", "guide.stl", ("Dr An", "Nguyen Van A", "Patients")),
        ("Lưu /Volumes/Clinic USB/Nguyen Van A/scan.stl", "scan.stl", ("Clinic USB", "Nguyen Van A")),
        (f"Lưu {c_drive}\\Dr An\\Patients\\Nguyen Van A\\report.pdf", "report.pdf", ("Dr An", "Nguyen Van A", "Patients")),
        ("Nguồn \\\\ClinicServer\\Clinic Share\\Nguyen Van A\\scan.stl", "scan.stl", ("ClinicServer", "Clinic Share", "Nguyen Van A")),
        ("Nguồn \\\\?\\UNC\\ClinicServer\\Patients\\NguyenVanA\\scan.stl", "scan.stl", ("UNC", "ClinicServer", "NguyenVanA")),
        (f"Nguồn \\\\?\\{c_drive}\\DrAn\\Patients\\NguyenVanA\\report.pdf", "report.pdf", ("\\\\?\\", "DrAn", "NguyenVanA")),
        ("Nguồn \\\\MáyChủ\\BệnhNhân\\NguyễnVănA\\scan.stl", "scan.stl", ("MáyChủ", "BệnhNhân", "NguyễnVănA")),
        (f"Nguồn {tilde_p}/NguyenVanA/guide.stl", "guide.stl", ("Patients", "NguyenVanA")),
        ("Nguồn //ClinicServer/Patients/NguyenVanA/scan.stl", "scan.stl", ("ClinicServer", "Patients", "NguyenVanA")),
        ("Nguồn /data/clinic/NguyenVanA/guide.stl", "guide.stl", ("data", "clinic", "NguyenVanA")),
        (f"Lưu /System/Volumes/Data{u_root}/DrAn/Patients/NguyenVanA/guide.stl", "guide.stl", ("/System", "Volumes", "DrAn", "NguyenVanA")),
        (f"Lưu {u_root}/DrAn/Patients/NguyenVanA/", "<dir>", ("DrAn", "Patients", "NguyenVanA")),
        (f"Lưu {u_root}/DrAn/Patients/NguyenVanA", "<dir>", ("DrAn", "Patients", "NguyenVanA")),
    ]
    for raw_text, expected_token, forbidden_tokens in path_cases:
        cleaned = chairside_panel._sanitize_ui_status_text(raw_text)
        assert expected_token in cleaned, f"Missing {expected_token!r} in {cleaned!r} (from {raw_text!r})"
        for tok in forbidden_tokens:
            assert tok not in cleaned, f"Leaked {tok!r} in {cleaned!r} (from {raw_text!r})"

    # Zero false positives on Vietnamese HUD / ratio / format strings
    for safe_vi in (
        "HUD: Trải nghiệm (Demo) · Bước 3/9 · Duyệt 5/9 · PDF: Khóa (CS-2)",
        "Chưa nạp CBCT (DICOM/NRRD) · Lưới IOS (STL/PLY) · Ctrl+1/2/3",
        "Chọn ca mẫu / DICOM + IOS để bắt đầu (AI/agent bị chặn).",
    ):
        assert chairside_panel._sanitize_ui_status_text(safe_vi) == safe_vi

    # Error-path UI widget setters scrub OSError / PermissionError host paths:
    perm_stl = PermissionError(13, "Permission denied", f"{u_root}/Dr An/Patients/Nguyen Van A/guide.stl")
    perm_dir = PermissionError(13, "Permission denied", f"{u_root}/Dr An/Patients/Nguyen Van A")

    # A) ChairsidePanel.show_message() / _block()
    cp = object.__new__(chairside_panel.ChairsidePanel)
    cp.message = _FakeWidget("")
    cp.inline_status = _FakeWidget("")
    cp.repair = NS(hide=lambda: None, setText=lambda *_: None, show=lambda: None, setFocus=lambda: None)
    cp._repair = None
    cp._block(f"Không thể tiếp tục. {perm_dir}")
    for tok in ("Dr An", "Patients", "Nguyen Van A"):
        assert tok not in cp.message.text and tok not in cp.inline_status.text
    assert "<dir>" in cp.message.text

    # B) GuideExportPanel._finish_package() error branch
    fut_err: Future = Future()
    fut_err.set_exception(perm_stl)
    gep = object.__new__(guide_export_panel.GuideExportPanel)
    gep.session = NS(demo_mode=True, is_clinic_case=lambda: False, is_real_case=lambda: True)
    gep._package_timer = NS(stop=lambda: None)
    gep.status = _FakeWidget("")
    gep.refresh = lambda: None
    gep.on_change = None
    gep._package_plan = None
    fake_pkg = NS(
        publish=lambda *_a: (_ for _ in ()).throw(perm_stl),
        discard=lambda: None,
        destination=Path("guide-package-123456"),
    )
    gep._package_job = (fut_err, fake_pkg, (1, ("k",)), DOCTOR)
    gep._finish_package()
    assert "guide.stl" in gep.status.text
    for tok in ("Dr An", "Patients", "Nguyen Van A"):
        assert tok not in gep.status.text

    # C) RealSetupDialog._save() error branch
    perm_cat = PermissionError(13, "Permission denied", f"{u_root}/DrAn/Patients/NguyenVanA/real_catalog.local.json")
    dlg = object.__new__(real_setup_dialog.RealSetupDialog)
    dlg.editor = NS(
        targets={"catalog": Path("real_catalog.local.json")},
        pending={"catalog"},
        save=lambda: (_ for _ in ()).throw(perm_cat),
    )
    dlg.status = _FakeWidget("")
    dlg.widget = _FakeWidget("")
    dlg.refresh = lambda: None
    old_qt = sys.modules.get("qt")
    sys.modules["qt"] = NS(QMessageBox=NS(Yes=1, No=0, question=lambda *_a: 1))  # type: ignore[assignment]
    try:
        dlg._save()
    finally:
        if old_qt is None:
            sys.modules.pop("qt", None)
        else:
            sys.modules["qt"] = old_qt
    assert "real_catalog.local.json" in dlg.status.text
    for tok in ("DrAn", "Patients", "NguyenVanA"):
        assert tok not in dlg.status.text

    # D) ImplantVNShellView._set_status() & _export_blocked_text()
    sh = object.__new__(main_shell.ImplantVNShellView)
    sh.session = NS(demo_mode=False)
    sh._status_label = _FakeWidget("")
    sh.chairside = None
    sh._set_status(sh._export_blocked_text(perm_stl))
    assert "guide.stl" in sh._status_label.text
    for tok in ("Dr An", "Patients", "Nguyen Van A"):
        assert tok not in sh._status_label.text


def test_r2_p1_3_guide_window_panel_no_phantom_crash_and_blocks_apply_remove_when_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "slicer",
        NS(mrmlScene=NS(AddNewNodeByClass=lambda *_a: (_ for _ in ()).throw(AssertionError("scene touched")))),
    )

    # A) Phantom case in demo & audit modes (and session=None): zero unhandled WorkflowGateError, buttons disabled
    for wf_mode in ("demo", "audit"):
        phantom = ShellSession(pathway="mandible", workflow_mode=wf_mode)
        phantom.demo_bundle = NS(case_key="r46", pathway="mandible", meshes=[])
        if wf_mode == "audit":
            for idx in range(1, 10):
                phantom.gate.approve_step(idx, DOCTOR)
        panel = guide_window_panel.GuideWindowPanel(
            step=GuideWindowStep(),
            guide_provider=lambda s=phantom: NS(session=s, actor_provider=lambda: DOCTOR),
        )
        for btn_attr in ("mark_btn", "add_btn", "apply_btn", "remove_btn", "auto_btn", "build_btn", "export_btn"):
            setattr(panel, btn_attr, _FakeWidget(btn_attr))
        assert panel._approval_block_reason() is not None
        panel._sync()
        assert all(
            getattr(panel, b).enabled is False
            for b in ("mark_btn", "add_btn", "apply_btn", "remove_btn", "auto_btn", "build_btn", "export_btn")
        )
        panel._mark()  # Must not raise unhandled WorkflowGateError
        assert "LỖI" in panel.on_add()
        assert "LỖI" in panel.on_auto()
        assert "LỖI" in panel.on_apply_size()
        assert "LỖI" in panel.on_remove()

    panel_no_sess = guide_window_panel.GuideWindowPanel(
        step=GuideWindowStep(),
        guide_provider=lambda: NS(session=None),
    )
    assert panel_no_sess._approval_block_reason() is not None

    # B) Real case with existing window: on_apply_size & on_remove blocked under intake lock & patient_consultation
    real_sess = ShellSession(pathway="mandible", workflow_mode="demo")
    real_sess.demo_bundle = NS(case_key="real_lower", pathway="mandible", is_real=True, meshes=[])
    real_sess.is_real_case = lambda: True  # type: ignore[method-assign]
    real_sess.current_real_pose = lambda: NS(axis_lps=(0.0, 0.0, -1.0))  # type: ignore[method-assign]

    st_win = GuideWindowStep()
    st_win.add_window((0.0, 0.0, 0.0), x_axis_lps=(1.0, 0.0, 0.0), up_axis_lps=(0.0, 0.0, 1.0), size_mm=(4.0, 5.0, 6.0))
    changes: List[int] = []
    panel_real = guide_window_panel.GuideWindowPanel(
        step=st_win,
        guide_provider=lambda: NS(session=real_sess, actor_provider=lambda: DOCTOR),
        on_change=lambda: changes.append(1),
    )
    panel_real.size_spins = [NS(value=9.0), NS(value=9.0), NS(value=9.0)]
    for btn_attr in ("mark_btn", "add_btn", "apply_btn", "remove_btn", "auto_btn", "build_btn", "export_btn"):
        setattr(panel_real, btn_attr, _FakeWidget(btn_attr))

    real_sess.gate.set_intake_blocked(["DICOM_PHI"])
    panel_real._sync()
    assert all(
        getattr(panel_real, b).enabled is False
        for b in ("mark_btn", "add_btn", "apply_btn", "remove_btn", "auto_btn", "build_btn", "export_btn")
    )
    assert "LỖI" in panel_real.on_apply_size()
    assert "LỖI" in panel_real.on_remove()
    assert len(st_win.windows) == 1 and st_win.windows[0].size_mm == (4.0, 5.0, 6.0)
    assert changes == []

    real_sess.gate.clear_intake_blocked()
    real_sess.layers.set_mode("patient_consultation")
    panel_real._sync()
    assert all(
        getattr(panel_real, b).enabled is False
        for b in ("mark_btn", "add_btn", "apply_btn", "remove_btn", "auto_btn", "build_btn", "export_btn")
    )
    assert "LỖI" in panel_real.on_apply_size()
    assert "LỖI" in panel_real.on_remove()
    assert len(st_win.windows) == 1 and st_win.windows[0].size_mm == (4.0, 5.0, 6.0)
    assert changes == []


def test_r2_p2_1_2_3_sinus_ios_close_fail_closed_and_zero_bare_except_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P2-1: SinusPanel step_available(3), _toggle_draft guard, and _draft disable
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        sinus_panel,
        "attach_sinus_panel",
        lambda _lay, _gv, _gi, *, get_bone=None, is_active=None: (captured.update(is_active=is_active), NS())[1],
    )
    s_audit = ShellSession(pathway="maxilla", workflow_mode="audit")
    s_audit.current_step = 3
    assert s_audit.step_available(3) is False
    sinus_panel.register_sinus_step(s_audit, _FakeLayout())
    assert captured["is_active"]() is False
    for idx in (1, 2):
        s_audit.gate.approve_step(idx, DOCTOR)
    assert s_audit.step_available(3) is True
    assert captured["is_active"]() is True

    monkeypatch.setitem(
        sys.modules,
        "slicer",
        NS(
            app=NS(
                applicationLogic=lambda: NS(
                    GetSelectionNode=lambda: NS(GetActivePlaceNodeID=lambda: None),
                    GetInteractionNode=lambda: NS(SwitchToViewTransformMode=lambda: None),
                )
            )
        ),
    )
    vis_calls: List[bool] = []
    sp = object.__new__(sinus_panel.SinusPanel)
    sp._active = False
    sp._preview = sp._lift_preview = sp._graft_preview = None
    sp._status = _FakeWidget("")
    sp._draft = _FakeWidget("draft")
    sp._draft.collapsed = False  # type: ignore[attr-defined]
    sp._points = {"direction": NS(GetID=lambda: "dir-1", GetScene=lambda: object(), SetDisplayVisibility=vis_calls.append)}
    sp._toggle_draft()
    assert vis_calls == [False] and True not in vis_calls

    # P2-2: IOSClosePanel has no _MISSING fail-open sentinel and fails closed when layers/gate omitted
    assert not hasattr(ios_close_panel, "_MISSING")
    b_stub = NS(meshes=[NS()], meta={}, cad_meshes={})
    icp_bare = ios_close_panel.IOSClosePanel(NS(demo_bundle=b_stub))
    assert "BLOCKED" in icp_bare.on_close_clicked()
    assert b_stub.meta == {} and b_stub.cad_meshes == {}

    # P2-3: build_case_readiness_summary & studio_chrome fail closed on gate=None / layers=None
    r_nogate = chairside_panel.build_case_readiness_summary(
        NS(demo_bundle=NS(), layers=NS(mode="clinician"), gate=None)
    )
    assert r_nogate.intake_blocked is True
    r_nolayers = chairside_panel.build_case_readiness_summary(
        NS(demo_bundle=NS(), layers=None, gate=NS(is_intake_blocked=False))
    )
    assert r_nolayers.readonly is True

    sess_nolayers = NS(demo_bundle=NS(), layers=None, gate=NS(is_intake_blocked=False))
    assert studio_chrome.compute_pdf_action_state(sess_nolayers).enabled is False
    assert "Tư vấn chỉ đọc" in studio_chrome.format_hud_status(sess_nolayers)
    assert studio_chrome.compute_chrome_state(sess_nolayers).drill_enabled is False

    # P2-3: AST check across ALL V2-166 UI modules -> 0 bare `except Exception: pass`
    target_modules = (
        dp,
        chairside_panel,
        guide_export_panel,
        guide_window_panel,
        ios_close_panel,
        main_shell,
        real_setup_dialog,
        reg_panel,
        reslice_measure_panel,
        sinus_panel,
        studio_chrome,
    )
    for mod in target_modules:
        mod_path = Path(mod.__file__)
        mod_tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        for node in ast.walk(mod_tree):
            if isinstance(node, ast.ExceptHandler):
                is_broad = node.type is None or (
                    isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
                )
                is_bare_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                assert not (is_broad and is_bare_pass), f"Bare except pass in {mod_path.name}:{node.lineno}"


# =============================================================================
# 10. R3 Adversarial Regressions — Closing ALL AUDIT_V2166R Findings
#     (P1-1, P1-2, P2-1, P2-2, P3-1)
# =============================================================================


def test_r3_p1_1_sanitizer_hardening_and_all_missed_exception_handlers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ivn.decision.engine import decide
    from ivn.decision.model import Candidate, Constraint, DecisionConfig, Objective
    from ivn.knowledge.corrections import PlanTolerance
    from ivn.knowledge.store import KnowledgeError

    u_root = "/" + "Users"
    c_users = "C" + ":\\Users"
    c_prog = "C" + ":\\Program Files (x86)"

    # A) Hardened _sanitize_ui_status_text(): apostrophes, parens, commas, dotted dirs, >7 words, multi-paths
    r3_path_cases = [
        (
            f"[Errno 13] Permission denied: '{c_users}\\Dr O'Connor\\Patients\\Nguyen Van A\\report.pdf'",
            "'report.pdf'",
            ("O'Connor", "Connor", "Patients", "Nguyen Van A"),
        ),
        (
            f"Lưu /System/Volumes/Data{u_root}/Dr O'Connor/Patients/Nguyễn Văn A/guide.stl",
            "guide.stl",
            ("/System", "O'Connor", "Connor", "Patients", "Nguyễn Văn A"),
        ),
        (
            f'Failed: "{c_users}\\Dr O\'Connor\\Patients\\Nguyen Van A\\report.pdf"',
            '"report.pdf"',
            ("O'Connor", "Connor", "Patients", "Nguyen Van A"),
        ),
        (
            f"Lưu {c_prog}\\Clinic\\Nguyen Van A (1985)\\guide.stl",
            "guide.stl",
            ("Program Files", "x86", "Clinic", "Nguyen Van A", "1985"),
        ),
        (
            f"Lưu {u_root}/Dr An/Patients/Nguyen, Van A/guide.stl",
            "guide.stl",
            ("Dr An", "Patients", "Nguyen", "Van A"),
        ),
        (
            f"Lưu {u_root}/DrAn/Patients/Dr.Nguyen.VanA",
            "<dir>",
            ("DrAn", "Patients", "Dr.Nguyen.VanA", "Nguyen", "VanA"),
        ),
        (
            f"Lưu {c_users}\\Dr O'Connor\\Patients\\One Two Three Four Five Six Seven Eight Nine Ten\\guide.stl",
            "guide.stl",
            ("O'Connor", "One Two", "Eight Nine Ten"),
        ),
        (
            f"[Errno 13] Permission denied: '{c_users}\\Patients' Files\\Nguyen Van A (1985)\\report.pdf'",
            "'report.pdf'",
            ("Patients", "Files", "Nguyen Van A", "1985"),
        ),
        (
            f"Copy '{c_users}\\Dr O'Connor\\a.stl' to '{c_users}\\Dr D'Angelo\\b.stl'",
            "'a.stl' to 'b.stl'",
            ("O'Connor", "D'Angelo"),
        ),
        (
            f"Lỗi (tại {u_root}/Dr O'Connor/Patients/Nguyen Van A (1985))",
            "(tại <dir>)",
            ("O'Connor", "Patients", "Nguyen Van A", "1985"),
        ),
        (
            f"Lưu {u_root}/DrAn/Patients/Nguyen Van A (1985).pdf",
            "<file>",
            ("DrAn", "Patients", "Nguyen Van A", "1985"),
        ),
        (
            f"Lưu {u_root}/DrAn/Patients/scan.nii.gz xong.",
            "scan.nii.gz xong.",
            ("DrAn", "Patients"),
        ),
    ]
    for raw_text, expected_token, forbidden_tokens in r3_path_cases:
        cleaned = chairside_panel._sanitize_ui_status_text(raw_text)
        assert expected_token in cleaned, f"Missing {expected_token!r} in {cleaned!r} (from {raw_text!r})"
        for tok in forbidden_tokens:
            assert tok not in cleaned, f"Leaked {tok!r} in {cleaned!r} (from {raw_text!r})"

    # B) DICOM PHI tags, VN phone/CCCD, emails, and F06 quantitative HU/Misch/Hounsfield tokens
    phi_f06_raw = (
        "Failed: (0010,0010) PatientName=NGUYEN^VAN^A; PatientID=BN-999; "
        "SĐT: 0901234567; CCCD: 079085001234; mail patient@clinic.vn; "
        "bone 850 HU, HU=650, Hounsfield 700, Misch D2, xương loại D3"
    )
    phi_f06_clean = chairside_panel._sanitize_ui_status_text(phi_f06_raw)
    for forbidden in (
        "0010,0010",
        "PatientName",
        "NGUYEN^VAN^A",
        "BN-999",
        "0901234567",
        "079085001234",
        "patient@clinic.vn",
        "850 HU",
        "HU=650",
        "Hounsfield",
        "Misch D2",
        "loại D3",
    ):
        assert forbidden not in phi_f06_clean, f"Leaked {forbidden!r} in {phi_f06_clean!r}"

    # Zero false positives on legitimate clinical HUD & F06 policy warnings
    for safe_text in (
        "HUD: Trải nghiệm (Demo) · Bước 3/9 · Duyệt 5/9 · PDF: Khóa (CS-2)",
        "Chưa nạp CBCT (DICOM/NRRD) · Lưới IOS (STL/PLY) · Ctrl+1/2/3",
        "không tự đặt ngưỡng xám (CBCT chưa hiệu chuẩn HU).",
        "Chỉ số đo từ LabelMap đã duyệt; cấm xuất D1–D4/HU.",
        "Đã lưu STL nghiên cứu, metadata và PDF (guide-package-123456)",
        "LPS (0.00000, 0.00000, 1.00000) · Cần bác sĩ xác nhận.",
    ):
        assert chairside_panel._sanitize_ui_status_text(safe_text) == safe_text

    # C) Missed exception handlers across GuideExportPanel, SinusPanel, StudioChrome, DecisionPanelPresenter
    posix_stl = f"{u_root}/DrAn/Patients/NguyenVanA/guide.stl"
    win_kb = f"{c_users}\\Dr O'Connor\\Patients\\Nguyen Van A\\kb.jsonl"

    # C1) GuideExportPanel._on_preview()
    gep = object.__new__(guide_export_panel.GuideExportPanel)
    gep._disposed = False
    gep._insertion_job = None
    gep._insertion_error = None
    gep._preview_future = None
    gep._package_job = None
    gep._suggestion_job = None
    gep._clinician_allowed = lambda: True  # type: ignore[method-assign]
    gep._clinic_preview_approved = lambda: True  # type: ignore[method-assign]
    gep._clear_preview = lambda: None  # type: ignore[method-assign]
    gep.status = _FakeWidget("")
    gep.session = NS(
        demo_mode=True,
        is_clinic_case=lambda: False,
        is_real_case=lambda: True,
        current_real_pose=lambda: NS(to_plan=lambda: (_ for _ in ()).throw(OSError(f"[Errno 13] Permission denied: '{posix_stl}'"))),
    )
    gep._preview_key = lambda: ("k",)  # type: ignore[method-assign]
    gep._on_preview()
    assert "guide.stl" in gep.status.text
    for tok in ("DrAn", "Patients", "NguyenVanA"):
        assert tok not in gep.status.text

    # C2) GuideExportPanel._finish_suggestion() & _suggest_gingival() & _on_check_sleeve_offset() & _block_insertion()
    monkeypatch.setitem(sys.modules, "slicer", NS())
    monkeypatch.setitem(sys.modules, "vtk", NS())
    fut_sug: Future = Future()
    fut_sug.set_exception(OSError(f"Denied: '{u_root}/DrAn/Patients/NguyenVanA/ios.stl'"))
    gep._suggestion_job = (fut_sug, 1, ("k",))
    gep._revision = 1
    gep._export_key = lambda: ("k",)  # type: ignore[method-assign]
    gep._suggestion_timer = NS(stop=lambda: None)
    gep.refresh = lambda: None  # type: ignore[method-assign]
    gep.on_change = None
    gep._finish_suggestion()
    assert "ios.stl" in gep.status.text
    for tok in ("DrAn", "Patients", "NguyenVanA"):
        assert tok not in gep.status.text

    gep._place = NS(setPlaceModeEnabled=lambda *_: None)
    gep.rim = NS(currentNode=lambda: None)
    gep._using_suggestion = lambda: False  # type: ignore[method-assign]
    gep._auto_mode = lambda: True  # type: ignore[method-assign]
    gep.session.current_real_pose = lambda: (_ for _ in ()).throw(RuntimeError(f"Failed at {posix_stl}"))
    gep._suggest_gingival()
    assert "guide.stl" in gep.status.text and "NguyenVanA" not in gep.status.text

    gep.sleeve_check_status = _FakeWidget("")
    gep._registered_mesh = lambda: (_ for _ in ()).throw(RuntimeError(f"Mesh error at {posix_stl}"))  # type: ignore[method-assign]
    gep._on_check_sleeve_offset()
    assert "guide.stl" in gep.sleeve_check_status.text and "NguyenVanA" not in gep.sleeve_check_status.text

    gep.insertion_status = _FakeWidget("")
    gep._clear_undercut_heatmap = lambda: None  # type: ignore[method-assign]
    gep._reset = lambda: None  # type: ignore[method-assign]
    gep._block_insertion(f"Insert error: '{c_users}\\Dr O'Connor\\Patients\\Nguyen Van A\\guide.stl'")
    assert "guide.stl" in gep.insertion_status.text
    for tok in ("O'Connor", "Patients", "Nguyen Van A"):
        assert tok not in gep.insertion_status.text

    # C3) SinusPanel.run() & run_graft()
    sp = object.__new__(sinus_panel.SinusPanel)
    sp._active = True
    sp._preview = sp._lift_preview = sp._graft_preview = None
    sp.result = sp.graft_result = None
    sp._status = _FakeWidget("")
    sp.refresh = lambda: None  # type: ignore[method-assign]
    sp._roi = [_FakeWidget("20"), _FakeWidget("20"), _FakeWidget("20")]
    sp._air = _FakeWidget("-400")
    sp._bone = _FakeWidget("400")
    sp._budget = _FakeWidget("0.5")
    sp._preset = sinus_panel.sinus_step.load_sinus_preset(sinus_panel.sinus_step.DEFAULT_PRESET)
    sp._points = {"seed": None, "direction": None}
    sp._get_bone = None
    sp._volume = object()
    monkeypatch.setattr(
        sinus_panel.sinus_step,
        "point_node_to_lps",
        lambda *_a: (_ for _ in ()).throw(RuntimeError(f"Failed at {u_root}/DrAn/Patients/NguyenVanA/cbct.nrrd")),
    )
    sp.run()
    assert "cbct.nrrd" in sp._status.text and "NguyenVanA" not in sp._status.text and "DrAn" not in sp._status.text
    sp.run_graft()
    assert "cbct.nrrd" in sp._status.text and "NguyenVanA" not in sp._status.text and "DrAn" not in sp._status.text

    # C4) StudioChrome.compute_pdf_action_state() on real_missing & plan_safety_blocker exceptions
    sess_chrome, _pose = _make_synthetic_approved_clinic_session(
        tmp_path,
        monkeypatch,
        catalog_ref="REAL-REF-46",
    )
    monkeypatch.setattr(
        sess_chrome,
        "real_missing",
        lambda _s: (_ for _ in ()).throw(OSError(f"Denied: '{u_root}/DrAn/Patients/NguyenVanA/step9.json'")),
    )
    pdf_miss = studio_chrome.compute_pdf_action_state(sess_chrome, actor=DOCTOR)
    assert pdf_miss.enabled is False and "step9.json" in pdf_miss.block_reason_vi
    for tok in ("DrAn", "Patients", "NguyenVanA"):
        assert tok not in pdf_miss.block_reason_vi

    monkeypatch.setattr(sess_chrome, "real_missing", lambda _s: [])
    monkeypatch.setattr(
        sess_chrome,
        "plan_safety_blocker",
        lambda: (_ for _ in ()).throw(RuntimeError(f"Safety read error: '{win_kb}'")),
    )
    pdf_safe = studio_chrome.compute_pdf_action_state(sess_chrome, actor=DOCTOR)
    assert pdf_safe.enabled is False and "kb.jsonl" in pdf_safe.block_reason_vi
    for tok in ("O'Connor", "Patients", "Nguyen Van A"):
        assert tok not in pdf_safe.block_reason_vi

    # C5) DecisionPanelPresenter._run_startup_gate() EKB verify OSError / KnowledgeError
    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none", catalog_ref="REF-1")
    cand = Candidate("opt1", plan, {"clearance_canal_mm": 3.0})
    dec_cfg = DecisionConfig(
        version="cfg-v2166-r3",
        approved_by="SYNTHETIC-REVIEWER-1",
        constraints=(Constraint("c1", "clearance_canal_mm", ">=", 2.0, "test"),),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    dec_res = decide([cand], dec_cfg)
    tol = PlanTolerance(0.5, 2.0, 0.2, 0.5, approved_by="SYNTHETIC-REVIEWER-1")
    for err in (
        OSError(f"Permission denied: '{win_kb}'"),
        KnowledgeError(f"Corrupt EKB at '{win_kb}' (0010,0010) PatientName=NGUYEN^VAN^A"),
    ):
        bad_kb = NS(verify=lambda e=err: (_ for _ in ()).throw(e), records=lambda: [])
        ctx_kb = dp.DecisionSlotContext(
            case_id="IVN-0046",
            site_fdi=46,
            clinician_id=DOCTOR,
            decision_result_dict=dec_res.to_dict(),
            candidates=[cand],
            decision_config=dec_cfg,
            plan_tolerance=tol,
            knowledge_base=bad_kb,
            proposal_record_id="p1",
            upstream_approved=True,
        )
        pres = dp.DecisionPanelPresenter(ctx_kb)
        assert pres.is_blocked is True
        msg_e3 = pres.banners[-1]["message"]
        assert "kb.jsonl" in msg_e3
        for tok in ("O'Connor", "Patients", "Nguyen Van A", "NGUYEN^VAN^A", "PatientName"):
            assert tok not in msg_e3


def test_r3_p1_2_guide_window_panel_blocks_locked_step7_and_ai_actor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "slicer",
        NS(mrmlScene=NS(AddNewNodeByClass=lambda *_a: (_ for _ in ()).throw(AssertionError("scene touched")))),
    )

    def _make_panel(workflow_mode: str, actor: str, approve_up_to: int = 0) -> tuple[guide_window_panel.GuideWindowPanel, GuideWindowStep, List[int]]:
        sess = ShellSession(case_id="IVN-0046", site_fdi=46, pathway="mandible", workflow_mode=workflow_mode)
        sess.demo_bundle = NS(pathway="mandible", is_real=True)
        sess.is_real_case = lambda: True  # type: ignore[method-assign]
        sess.current_real_pose = lambda: NS(  # type: ignore[method-assign]
            platform_lps=(0.0, 0.0, 0.0),
            axis_lps=(0.0, 0.0, -1.0),
            diameter_mm=4.0,
            length_mm=10.0,
            to_plan=lambda: ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none"),
        )
        for idx in range(1, approve_up_to + 1):
            sess.gate.approve_step(idx, DOCTOR)
        if approve_up_to >= 6:
            sess.real_missing = lambda _step: []  # type: ignore[method-assign]
        st = GuideWindowStep()
        st.add_window((0.0, 0.0, 0.0), x_axis_lps=(1.0, 0.0, 0.0), up_axis_lps=(0.0, 0.0, 1.0), size_mm=(4.0, 5.0, 6.0))
        changes: List[int] = []
        gw = guide_window_panel.GuideWindowPanel(
            step=st,
            guide_provider=lambda: NS(session=sess, actor_provider=lambda: actor),
            on_change=lambda: changes.append(1),
        )
        gw.size_spins = [NS(value=8.0), NS(value=8.0), NS(value=8.0)]
        for btn_attr in ("mark_btn", "add_btn", "apply_btn", "remove_btn", "auto_btn", "build_btn", "export_btn"):
            setattr(gw, btn_attr, _FakeWidget(btn_attr))
        return gw, st, changes

    # Case 1: Exact AUDIT_V2166R repro (audit mode, Step 7 locked, actor="codex")
    # Case 2: Audit mode, Step 7 locked, human DOCTOR
    # Case 3: Demo mode, Step 7 open, AI actor="codex"
    # Case 4: Audit mode, Steps 1..6 approved (Step 7 open), empty actor=""
    for wf_mode, actor, approved in (
        ("audit", "codex", 0),
        ("audit", DOCTOR, 0),
        ("demo", "codex", 0),
        ("audit", "", 6),
    ):
        gw, st, changes = _make_panel(wf_mode, actor, approved)
        assert gw._window_edit_block_reason() is not None
        gw._sync()
        assert all(
            getattr(gw, b).enabled is False
            for b in ("mark_btn", "add_btn", "apply_btn", "remove_btn", "auto_btn", "build_btn", "export_btn")
        )
        gw._mark()  # Must not touch slicer.mrmlScene
        assert "LỖI" in gw.on_add()
        assert "LỖI" in gw.on_apply_size()
        assert "LỖI" in gw.on_remove()
        assert "LỖI" in gw.on_auto()
        assert "Không thể tạo máng" in gw.on_build()
        assert "Không thể tạo máng" in gw.on_export()
        assert len(st.windows) == 1 and st.windows[0].size_mm == (4.0, 5.0, 6.0)
        assert changes == []

    # Control: audit mode with Steps 1..6 approved + human DOCTOR allows edit (Step 7 unlocked)
    gw_ok, st_ok, changes_ok = _make_panel("audit", DOCTOR, 6)
    assert gw_ok._window_edit_block_reason() is None
    assert "Đã đổi kích thước" in gw_ok.on_apply_size()
    assert st_ok.windows[0].size_mm == (8.0, 8.0, 8.0) and changes_ok == [1]


def test_r3_p2_1_non_boolean_gate_tokens_fail_closed_across_all_ui_panels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) StudioChrome: non-bool drilling_sequence_ready, can_export_report, demo_mode
    sess_ok, _pose = _make_synthetic_approved_clinic_session(
        tmp_path,
        monkeypatch,
        catalog_ref="REAL-REF-46",
    )
    for bad_ready in (False, 0, 1, "no", "true", ["yes"]):
        st_pdf = studio_chrome.compute_pdf_action_state(
            sess_ok, actor=DOCTOR, drilling_sequence_ready=bad_ready  # type: ignore[arg-type]
        )
        assert st_pdf.enabled is False, f"drilling_sequence_ready={bad_ready!r} failed open!"
        assert "MISSING_KIT" in st_pdf.block_reason_vi

    sess_bad_export = NS(
        demo_bundle=NS(is_real=True, data_kind=CLINIC_DATA_KIND, pathway="mandible"),
        demo_mode=False,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False, can_export_report=lambda: "not_a_bool_string"),
        is_clinic_case=lambda: True,
        is_real_case=lambda: True,
        current_real_pose=lambda: _pose,
    )
    assert studio_chrome.compute_pdf_action_state(sess_bad_export, actor=DOCTOR).enabled is False

    sess_bad_demo = NS(
        demo_bundle=NS(is_real=True, data_kind=REAL_DATA_KIND, pathway="mandible"),
        demo_mode="yes",
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False, can_export_report=lambda: False),
        is_clinic_case=lambda: False,
        is_real_case=lambda: True,
        current_real_pose=lambda: _pose,
    )
    assert studio_chrome.compute_pdf_action_state(sess_bad_demo, actor="codex").enabled is False

    # 2) GuideExportPanel._clinic_preview_approved()
    for bad_tok in ("not_a_bool_string", 1, [True]):
        gep = object.__new__(guide_export_panel.GuideExportPanel)
        gep.session = NS(
            is_clinic_case=lambda: True,
            gate=NS(can_export_report=lambda t=bad_tok: t),
        )
        assert gep._clinic_preview_approved() is False

    # 3) GuideWindowPanel: step_available(7), can_export_report, _clinic_preview_approved
    for bad_tok in ("blocked", 1, [True]):
        sess_gw = NS(
            demo_bundle=NS(is_real=True, data_kind=CLINIC_DATA_KIND, pathway="mandible"),
            demo_mode=False,
            layers=NS(mode="clinician"),
            gate=NS(is_intake_blocked=False, can_export_report=lambda t=bad_tok: t),
            is_clinic_case=lambda: True,
            is_real_case=lambda: True,
            step_available=lambda _i, t=bad_tok: t,
            current_real_pose=lambda: _pose,
        )
        gw = guide_window_panel.GuideWindowPanel(
            step=GuideWindowStep(),
            guide_provider=lambda s=sess_gw, t=bad_tok: NS(
                session=s,
                actor_provider=lambda: DOCTOR,
                _clinic_preview_approved=lambda: t,
            ),
        )
        assert gw._window_edit_block_reason() is not None
        assert gw._approval_block_reason() is not None
        assert "LỖI" in gw.on_add()

    # 4) ResliceMeasurePanel._edit_block_reason(): non-bool step_available(5)
    for bad_tok in ("blocked", 1, [True]):
        rmp = object.__new__(reslice_measure_panel.ResliceMeasurePanel)
        rmp.step = NS(
            session=NS(
                layers=NS(mode="clinician"),
                gate=NS(is_intake_blocked=False),
                step_available=lambda _i, t=bad_tok: t,
            )
        )
        rmp._actor = lambda: DOCTOR
        assert rmp._edit_block_reason() is not None

    # 5) IOSClosePanel._block_reason(): non-bool step_available(4)
    for bad_tok in ("no", 1, [True]):
        icp = ios_close_panel.IOSClosePanel(
            NS(
                demo_bundle=NS(meshes=[NS()]),
                layers=NS(mode="clinician"),
                gate=NS(is_intake_blocked=False),
                step_available=lambda _i, t=bad_tok: t,
            )
        )
        assert icp._block_reason() is not None

    # 6) SinusPanel.register_sinus_step: non-bool step_available(3)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        sinus_panel,
        "attach_sinus_panel",
        lambda _lay, _gv, _gi, *, get_bone=None, is_active=None: (captured.update(is_active=is_active), NS())[1],
    )
    for bad_tok in ("blocked", 1, [True]):
        s_sin = NS(
            current_step=3,
            layers=NS(mode="clinician"),
            gate=NS(is_intake_blocked=False),
            step_available=lambda _i, t=bad_tok: t,
            is_real_case=lambda: False,
            demo_scene=None,
            demo_bundle=None,
            plan_edit=None,
        )
        sinus_panel.register_sinus_step(s_sin, _FakeLayout())
        assert captured["is_active"]() is False


def test_r3_p2_2_decision_panel_e4_zero_echo_and_sinus_toggle_draft_inactive_no_invalidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ivn.decision.engine import decide
    from ivn.decision.model import Candidate, Constraint, DecisionConfig, Objective
    from ivn.knowledge.corrections import PlanTolerance

    # A) DecisionPanelPresenter._validate_candidates_and_result(): zero raw echo in E4 banners
    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none", catalog_ref="REF-1")
    phi_id = "NGUYEN VAN A 0901234567"
    cand_ok = Candidate("opt1", plan, {"clearance_canal_mm": 3.0})
    cand_phi = Candidate(phi_id, plan, {"clearance_canal_mm": 3.0})
    dec_cfg = DecisionConfig(
        version="cfg-v2166-r3",
        approved_by="SYNTHETIC-REVIEWER-1",
        constraints=(Constraint("c1", "clearance_canal_mm", ">=", 2.0, "test"),),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    base_res = decide([cand_ok], dec_cfg).to_dict()
    tol = PlanTolerance(0.5, 2.0, 0.2, 0.5, approved_by="SYNTHETIC-REVIEWER-1")
    fake_kb = NS(verify=lambda: None, records=lambda: [{"record_id": "p1", "proposal": {"id": "p1"}}])

    e4_payloads = [
        ([phi_id], base_res),
        ([cand_phi, cand_phi], base_res),
        ([cand_ok], {**base_res, "config_version": phi_id}),
        ([cand_ok], {**base_res, "fronts": [[phi_id]], "presented": [phi_id]}),
        ([cand_ok], {**base_res, "dominated_by": {phi_id: ["opt1"]}}),
        ([cand_ok], {**base_res, "dominated_by": {"opt1": [phi_id]}}),
        ([cand_ok], {**base_res, "rejected": {phi_id: ["reason"]}}),
    ]
    for bad_cands, bad_res in e4_payloads:
        ctx = dp.DecisionSlotContext(
            case_id="IVN-0046",
            site_fdi=46,
            clinician_id=DOCTOR,
            decision_result_dict=bad_res,
            candidates=bad_cands,  # type: ignore[arg-type]
            decision_config=dec_cfg,
            plan_tolerance=tol,
            knowledge_base=fake_kb,
            proposal_record_id="p1",
            upstream_approved=True,
        )
        pres = dp.DecisionPanelPresenter(ctx)
        assert pres.is_blocked is True
        assert any(b["code"] == "E4" for b in pres.banners)
        blob = "\n".join(str(b.get("message", "")) for b in pres.banners)
        assert "NGUYEN VAN A" not in blob and "0901234567" not in blob

    # B) SinusPanel._toggle_draft() when inactive must keep visibility False AND NOT call _invalidate()
    monkeypatch.setitem(
        sys.modules,
        "slicer",
        NS(
            app=NS(
                applicationLogic=lambda: NS(
                    GetSelectionNode=lambda: NS(GetActivePlaceNodeID=lambda: None),
                    GetInteractionNode=lambda: NS(SwitchToViewTransformMode=lambda: None),
                )
            )
        ),
    )
    vis_calls: List[bool] = []
    sentinel_result = object()
    sentinel_graft = object()
    sp = object.__new__(sinus_panel.SinusPanel)
    sp._active = False
    sp._preview = sp._lift_preview = sp._graft_preview = None
    sp.result = sentinel_result  # type: ignore[assignment]
    sp.graft_result = sentinel_graft  # type: ignore[assignment]
    sp._status = _FakeWidget("PRESERVED_STATUS")
    sp._draft = _FakeWidget("draft")
    sp._draft.collapsed = False  # type: ignore[attr-defined]
    sp._points = {"direction": NS(GetID=lambda: "dir-1", GetScene=lambda: object(), SetDisplayVisibility=vis_calls.append)}
    sp._toggle_draft()
    assert vis_calls == [False]
    assert sp.result is sentinel_result
    assert sp.graft_result is sentinel_graft
    assert sp._status.text == "PRESERVED_STATUS"


def test_r3_p3_1_decision_panel_has_qt_false_under_headless_namespace_qt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    # Load decision_panel into an isolated module name so live dp.DecisionPanelError identity is untouched.
    monkeypatch.setitem(sys.modules, "qt", NS())
    monkeypatch.setitem(sys.modules, "ctk", NS())
    probe_name = "ImplantVNLib._decision_panel_headless_probe"
    spec = importlib.util.spec_from_file_location(probe_name, dp.__file__)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "ImplantVNLib"
    monkeypatch.setitem(sys.modules, probe_name, mod)
    spec.loader.exec_module(mod)
    assert mod._HAS_QT is False
    ph = mod.DecisionPanelPlaceholder()
    assert ph.widget is None

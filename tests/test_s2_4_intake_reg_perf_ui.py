"""S2-4 tests: Clinic .obj intake, DICOM QC summary, safe precomputed mask attach,
async cancellable auto-registration, floating 2nd IOS arch hiding, and 2D MPR contour.

Runs in both .venv and PythonSlicer (including real_lower & real_upper when bundles exist).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import clinic_case_import as clinic  # noqa: E402
from ImplantVNLib.logic import mrml_bridge  # noqa: E402
from ImplantVNLib.logic import real_sample as rs  # noqa: E402
from ImplantVNLib.logic import real_segmentation as seg  # noqa: E402
from ImplantVNLib.logic import reg_step as step  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import case_qc_dashboard as qcd  # noqa: E402
from ImplantVNLib.ui.reg_panel import RegistrationPanel  # noqa: E402
from ivn import mesh_io, reg_auto  # noqa: E402
from ivn.geom import phantom  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dicom(folder: Path) -> dict:
    return phantom.write_phantom(
        folder,
        spacing=(2.0, 2.5, 3.0),
        noise_sd=0,
        row_dir=(0, 1, 0),
        col_dir=(-1, 0, 0),
    )


def _valid_tetra() -> tuple[np.ndarray, np.ndarray]:
    v = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    return v, f


def _write_quad_box_obj(path: Path, size: tuple[float, float, float] = (30.0, 20.0, 15.0)) -> None:
    """Write a clean closed outward-oriented box using quad faces (tests OBJ triangulation)."""
    sx, sy, sz = size
    verts = [
        (0.0, 0.0, 0.0),
        (sx, 0.0, 0.0),
        (sx, sy, 0.0),
        (0.0, sy, 0.0),
        (0.0, 0.0, sz),
        (sx, 0.0, sz),
        (sx, sy, sz),
        (0.0, sy, sz),
    ]
    quads = [
        (1, 4, 3, 2),  # z=0 (-Z)
        (5, 6, 7, 8),  # z=sz (+Z)
        (1, 2, 6, 5),  # y=0 (-Y)
        (3, 4, 8, 7),  # y=sy (+Y)
        (2, 3, 7, 6),  # x=sx (+X)
        (4, 1, 5, 8),  # x=0 (-X)
    ]
    lines = ["# quad box OBJ"]
    for x, y, z in verts:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for a, b, c, d in quads:
        lines.append(f"f {a} {b} {c} {d}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _produce_valid_seg_dir(tmp_path: Path, bundle: rs.RealSampleBundle, monkeypatch) -> Path:
    """Run real_segmentation with a synthetic label stub, then copy seg.npz + seg_meta.json to external dir."""
    run = seg.run_real_segmentation

    def synthetic_labels(vol, device, cfg):
        labels = np.zeros(vol.data.shape, dtype=np.uint8)
        labels[vol.data == 1200] = 2  # mandible
        labels[vol.data == 300] = 4   # lower_teeth
        labels[vol.data == 1200] = 2
        if bundle.pathway == "maxilla":
            labels[vol.data == 1200] = 1  # maxilla_upper_skull
            labels[vol.data == 300] = 3   # upper_teeth
        return labels

    monkeypatch.setattr(seg, "run_real_segmentation", lambda key, **kw: run(key, runner_fn=synthetic_labels, **kw))
    monkeypatch.delenv("SLICER_HOME", raising=False)
    segmented = clinic.segment_clinic_case(bundle, seg_home=tmp_path)
    assert segmented.masks

    external_dir = tmp_path / "rtx_export_seg"
    external_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle.out_dir / "seg.npz", external_dir / "seg.npz")
    shutil.copy2(bundle.out_dir / "seg_meta.json", external_dir / "seg_meta.json")

    # Remove seg files from bundle.out_dir and restore manifest.json to pre-segmentation state
    # so attach_precomputed_segmentation truly attaches onto a fresh unsegmented macOS bundle.
    (bundle.out_dir / "seg.npz").unlink()
    (bundle.out_dir / "seg_meta.json").unlink()
    man = json.loads((bundle.out_dir / "manifest.json").read_text(encoding="utf-8"))
    man.pop("seg_input_sha256", None)
    man["sha256"].pop("seg.npz", None)
    man["sha256"].pop("seg_meta.json", None)
    (bundle.out_dir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return external_dir


def _demo_bundle_dir() -> Path | None:
    candidates = []
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


class _FakeDisplayNode:
    def __init__(self, *, visible: bool = True, scene: object = None) -> None:
        self.visible = visible
        self._scene = scene
        self.slice_intersection_visible = False
        self.slice_intersection_thickness = 1
        self.editor_visible = False

    def GetScene(self) -> object:
        return self._scene

    def SetVisibility(self, val: bool) -> None:
        self.visible = bool(val)

    def GetVisibility(self) -> bool:
        return self.visible

    def SetSliceIntersectionVisibility(self, val: bool) -> None:
        self.slice_intersection_visible = bool(val)

    def GetSliceIntersectionVisibility(self) -> bool:
        return self.slice_intersection_visible

    def SetSliceIntersectionThickness(self, val: int) -> None:
        self.slice_intersection_thickness = int(val)

    def GetSliceIntersectionThickness(self) -> int:
        return self.slice_intersection_thickness

    def SetEditorVisibility(self, val: bool) -> None:
        self.editor_visible = bool(val)

    def SetEditorVisibility3D(self, val: bool) -> None:
        pass

    def SetEditorSliceIntersectionVisibility(self, val: bool) -> None:
        pass


class _ThreadGuardedModelNode:
    """Fake vtkMRMLModelNode that fails immediately if accessed off the UI thread."""

    def __init__(self, name: str, ui_tid: int, scene: object, *, parent_tf: object = None) -> None:
        self._name = name
        self._ui_tid = ui_tid
        self._scene = scene
        self._parent_tf = parent_tf
        self._disp = _FakeDisplayNode(visible=True)

    def _guard(self) -> None:
        if threading.get_ident() != self._ui_tid:
            raise AssertionError(f"MRML node {self._name!r} accessed from worker thread!")

    def GetName(self) -> str:
        self._guard()
        return self._name

    def SetName(self, name: str) -> None:
        self._guard()
        self._name = name

    def GetScene(self) -> object:
        self._guard()
        return self._scene

    def GetParentTransformNode(self) -> object:
        self._guard()
        return self._parent_tf

    def SetAndObserveTransformNodeID(self, tf_id: object) -> None:
        self._guard()
        self._parent_tf = tf_id

    def GetDisplayNode(self) -> _FakeDisplayNode:
        self._guard()
        return self._disp


class _FakeCombo:
    def __init__(self) -> None:
        self._items: list[str] = []
        self.currentIndex = 0
        self._blocked = False

    def blockSignals(self, flag: bool) -> bool:
        prev = self._blocked
        self._blocked = bool(flag)
        return prev

    def clear(self) -> None:
        self._items.clear()
        self.currentIndex = 0

    def addItems(self, items) -> None:
        self._items.extend(items)

    def setCurrentIndex(self, idx: int) -> None:
        self.currentIndex = int(idx)

    def setEnabled(self, _flag: bool) -> None:
        pass


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.enabled = True
        self.visible = True
        self.checked = False
        self.collapsed = True
        self.value = 0.0
        self.minimum = -1000.0
        self.maximum = 1000.0

    def setText(self, text: str) -> None:
        self.text = str(text)

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def setChecked(self, flag: bool) -> None:
        self.checked = bool(flag)

    def setValue(self, val: float) -> None:
        self.value = float(val)

    def blockSignals(self, _flag: bool) -> bool:
        return False


class _FakeTimer:
    def __init__(self) -> None:
        self.active = False
        self.callbacks = []

    def stop(self) -> None:
        self.active = False

    def start(self, *_args) -> None:
        self.active = True

    def isActive(self) -> bool:
        return self.active

    def tick(self) -> None:
        for cb in list(self.callbacks):
            cb()


def _make_fake_panel(session, bundle, mesh_nodes, *, ui_tid: int, fake_scene: object, monkeypatch) -> RegistrationPanel:
    """Construct a RegistrationPanel without requiring a full Qt display server."""
    panel = RegistrationPanel.__new__(RegistrationPanel)
    panel.session = session
    panel._actor_id = lambda: "BS. Nguyễn An"
    panel._shell_refresh = Mock()
    panel._bundle = bundle
    panel._markup_nodes = []
    panel._transform_node = Mock(GetID=Mock(return_value="tf-1"), GetScene=Mock(return_value=fake_scene), GetDisplayNode=Mock(return_value=None))
    panel._transform_observer = None
    panel.last_p2v = None
    panel._model = None
    panel._model_name = None
    panel._mesh_index = 0
    panel._base_pose = None
    panel._preview_pose = None
    panel._target = None
    panel._crown_mask = None
    panel._need_surface = True
    panel._updating = False
    panel._scene_observer = None
    panel._disposed = False
    panel._bite_preset = None
    panel._ext_reference_node = None
    panel._ext_bite_node = None
    panel._ext_selected_ref = None
    panel._ext_selected_bite = None
    panel._ext_node_observers = []
    panel._bite_preview_nodes = []
    panel._auto_executor = None
    panel._auto_gen = 0
    panel._auto_job = None
    panel._auto_pose = None
    panel._auto_done_for = None
    panel.last_proposal = None
    panel.last_bite_qc = None
    panel._preset = step.load_registration_preset()

    panel.widget = _FakeWidget()
    panel._mesh = _FakeCombo()
    panel._reference_mesh = _FakeCombo()
    panel._bite_mesh = _FakeCombo()
    panel._bite_group = _FakeWidget()
    panel._bite_mode = _FakeCombo()
    panel._bite_status = _FakeWidget()
    panel._tooth_count = _FakeWidget()
    panel._count = _FakeWidget()
    panel._auto_btn = _FakeWidget("Ghép tự động")
    panel._auto_cancel_btn = _FakeWidget("Hủy ghép tự động")
    panel._auto_cancel_btn.setVisible(False)
    panel._manual = _FakeWidget()
    panel._manual.setEnabled(False)
    panel._axis_values = np.zeros(6)
    panel._axes = [_FakeWidget() for _ in range(6)]
    panel._dragger = _FakeWidget()
    panel._p2v_btn = _FakeWidget()
    panel._status = _FakeWidget("Chọn lưới IOS để bắt đầu.")
    panel._timer = _FakeTimer()
    panel._auto_timer = _FakeTimer()
    panel._auto_timer.callbacks.append(panel._poll_auto_propose)
    panel._refit_views = Mock()

    # Fake slicer module for _select_mesh_impl
    class _FakeMarkup:
        PointModifiedEvent = 1
        PointAddedEvent = 2
        PointRemovedEvent = 3
        PositionDefined = 1

        def SetControlPointLabelFormat(self, _fmt):
            pass

        def SetAndObserveTransformNodeID(self, _tid):
            pass

        def CreateDefaultDisplayNodes(self):
            pass

        def AddObserver(self, _ev, _cb):
            return 1

        def GetNumberOfControlPoints(self):
            return 0

        def GetScene(self):
            return fake_scene

        def GetDisplayNode(self):
            return _FakeDisplayNode()

        def SetLocked(self, _flag):
            pass

    def _add_node(cls_name, _label=""):
        if cls_name == "vtkMRMLLinearTransformNode":
            return Mock(
                GetID=Mock(return_value="tf-auto"),
                GetScene=Mock(return_value=fake_scene),
                GetDisplayNode=Mock(return_value=None),
            )
        return _FakeMarkup()

    fake_slicer_scene = Mock(
        StartCloseEvent=99,
        AddNewNodeByClass=Mock(side_effect=_add_node),
        AddObserver=Mock(return_value=1),
        RemoveObserver=Mock(),
        RemoveNode=Mock(),
    )
    monkeypatch.setitem(sys.modules, "slicer", SimpleNamespace(mrmlScene=fake_slicer_scene))
    monkeypatch.setattr(mrml_bridge, "set_linear_transform_from_lps", Mock())
    session.demo_scene = SimpleNamespace(
        volume_node=Mock(GetParentTransformNode=Mock(return_value=None)),
        mesh_nodes=list(mesh_nodes),
    )
    return panel


# ===========================================================================
# 1. Clinic .obj intake & CLINIC_IOS_SUFFIXES + dicom_qc_summary
# ===========================================================================


def test_clinic_ios_suffixes_contract():
    assert clinic.CLINIC_IOS_SUFFIXES == (".stl", ".ply", ".obj")


@pytest.mark.parametrize("jaw,fdi,pathway,use_quads", [
    ("lower", 46, "mandible", False),
    ("upper", 16, "maxilla", True),
])
def test_clinic_obj_intake_valid_and_populates_dashboard_safe_dicom_qc(
    tmp_path, monkeypatch, jaw, fdi, pathway, use_quads
):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_store"))
    dcm_dir = tmp_path / "dicom_input"
    _make_dicom(dcm_dir)

    secret_stem = "PATIENT_SECRET_OBJ_999"
    obj_path = tmp_path / f"{secret_stem}.OBJ"
    if use_quads:
        _write_quad_box_obj(obj_path)
    else:
        v, f = _valid_tetra()
        mesh_io.write_mesh(obj_path, v, f)

    bundle = clinic.import_clinic_case(dcm_dir, obj_path, jaw, fdi)
    assert bundle.pathway == pathway
    assert bundle.meta["requested_fdi"] == fdi
    assert len(bundle.meshes) == 1
    assert bundle.meshes[0].name == f"IOS_{jaw}"
    if use_quads:
        # 6 quads -> 12 triangles after triangulation
        assert bundle.meshes[0].faces.shape == (12, 3)

    # Check dicom_qc_summary populated, JSON-clean, and passes CaseQcDashboard._audit_input_tree + Domain 1!
    qc_summary = bundle.meta.get("dicom_qc_summary")
    assert isinstance(qc_summary, dict)
    assert qc_summary["frame"] == "CBCT_LPS"
    assert qc_summary["right_handed_lps"] is True
    assert qc_summary["review_status"] == "draft_ai"
    assert qc_summary["requires_doctor_confirmation"] is True
    assert qc_summary["intensity_unit"] == "GV_uncalibrated"
    assert qc_summary["allows_misch_hu_classification"] is False
    assert qc_summary["requires_cbct_gv_disclaimer"] is True

    # Must pass CaseQcDashboard._audit_input_tree without raising!
    qcd._audit_input_tree(qc_summary, field_name="imaging_qc")

    # Domain 1 card reads it live and produces PASS + DICOM_GV_UNCALIBRATED_LABELED (F06 honest)
    session = ShellSession(workflow_mode="audit")
    session.load_real_bundle(bundle)
    card = qcd._build_imaging_f06_card(session, bundle, qc_summary, intake_blocked=False)
    assert card.status == "PASS"
    assert card.f06_calibrated_hu is False
    assert "DICOM_GV_UNCALIBRATED_LABELED" in card.reason_codes

    # Round-trip via load_real_bundle preserves dicom_qc_summary & leaks zero host path / secret stem
    reloaded = rs.load_real_bundle(bundle.out_dir)
    assert reloaded.meta["dicom_qc_summary"] == qc_summary
    raw_meta_text = (bundle.out_dir / "meta.json").read_text(encoding="utf-8")
    assert secret_stem not in raw_meta_text
    assert str(tmp_path) not in raw_meta_text


@pytest.mark.parametrize("bad_kind", [
    "pinch_island",
    "nonmanifold_edge",
    "mirrored_closed",
    "wrong_units_meters",
    "degenerate_face",
    "corrupt_text",
    "unsupported_ext",
])
def test_clinic_obj_intake_rejects_invalid_meshes_with_zero_path_echo(tmp_path, monkeypatch, bad_kind):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_store"))
    dcm_dir = tmp_path / "dicom_input"
    _make_dicom(dcm_dir)
    secret_dir = tmp_path / "SECRET_CLINIC_PATIENT_DIR"
    secret_dir.mkdir()
    secret_name = "PRIVATE_SCAN_ALPHA"

    if bad_kind == "unsupported_ext":
        ios_path = secret_dir / f"{secret_name}.off"
        ios_path.write_text("OFF\n0 0 0\n", encoding="utf-8")
    elif bad_kind == "corrupt_text":
        ios_path = secret_dir / f"{secret_name}.obj"
        ios_path.write_text(f"invalid_directive {secret_name}\n", encoding="utf-8")
    elif bad_kind == "pinch_island":
        # Two tetrahedra touching at a single pinch vertex -> n_nonmanifold_vertices > 0
        v1, f1 = _valid_tetra()
        v2 = v1[1:] + np.array([-30.0, -20.0, -10.0])
        v = np.vstack([v1, v2])
        f2 = np.array([[0, 5, 4], [0, 4, 6], [4, 5, 6], [5, 0, 6]], dtype=np.int64)
        f = np.vstack([f1, f2])
        ios_path = secret_dir / f"{secret_name}.obj"
        mesh_io.write_mesh(ios_path, v, f)
    elif bad_kind == "nonmanifold_edge":
        v, f = _valid_tetra()
        v = np.vstack([v, [[15.0, 10.0, 15.0]]])
        # Add 3rd face sharing edge (0, 1)
        f = np.vstack([f, [[0, 1, 4]]])
        ios_path = secret_dir / f"{secret_name}.obj"
        mesh_io.write_mesh(ios_path, v, f)
    elif bad_kind == "mirrored_closed":
        v, f = _valid_tetra()
        v[1, 0] = -30.0  # negative signed volume
        ios_path = secret_dir / f"{secret_name}.obj"
        mesh_io.write_mesh(ios_path, v, f)
    elif bad_kind == "wrong_units_meters":
        v, f = _valid_tetra()
        v = v / 1000.0
        ios_path = secret_dir / f"{secret_name}.obj"
        mesh_io.write_mesh(ios_path, v, f)
    else:  # degenerate_face
        ios_path = secret_dir / f"{secret_name}.obj"
        ios_path.write_text(
            "v 0 0 0\nv 30 0 0\nv 0 20 0\nv 0 0 10\nv 15 0 0\n"
            "f 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\nf 1 5 2\n",
            encoding="utf-8",
        )

    with pytest.raises(clinic.ClinicImportError) as exc_info:
        clinic.import_clinic_case(dcm_dir, ios_path, "lower", 46)
    msg = str(exc_info.value)
    assert secret_name not in msg
    assert "SECRET_CLINIC_PATIENT_DIR" not in msg
    assert str(tmp_path) not in msg
    assert not (tmp_path / "clinic_store").exists()


# ===========================================================================
# 2. Safe precomputed IVN segmentation mask attachment
# ===========================================================================


def test_attach_precomputed_segmentation_valid_preserves_draft_ai_and_human_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_store"))
    dcm_dir = tmp_path / "dicom"
    _make_dicom(dcm_dir)
    ios_path = tmp_path / "arch.obj"
    v, f = _valid_tetra()
    mesh_io.write_mesh(ios_path, v, f)

    bundle = clinic.import_clinic_case(dcm_dir, ios_path, "lower", 46)
    assert not bundle.masks
    seg_dir = _produce_valid_seg_dir(tmp_path, bundle, monkeypatch)

    attached = clinic.attach_precomputed_segmentation(bundle, seg_dir)
    # Original bundle is never mutated in place
    assert not bundle.masks and not bundle.seg_meta
    # Returned bundle has validated draft_ai masks
    assert attached.masks["lower_teeth"].dtype == np.bool_
    assert attached.masks["lower_teeth"].shape == bundle.volume_data.shape
    assert attached.masks["mandible"].any()
    assert attached.seg_meta["review_status"] == "draft_ai"
    assert not attached.locks

    # Persisted into bundle.out_dir so load_segmentation + attach_segmentation restores masks cleanly
    reloaded = rs.attach_segmentation(rs.load_real_bundle(bundle.out_dir), seg.load_segmentation(bundle.out_dir))
    assert reloaded.masks and reloaded.seg_meta["review_status"] == "draft_ai"

    # Steps 2-9 still require human clinician approval; anatomy_* stays draft_ai!
    session = ShellSession(workflow_mode="audit")
    session.load_real_bundle(attached)
    for art_key in ("anatomy_bone", "anatomy_teeth", "anatomy_canal", "anatomy_sinus"):
        if art_key in session.gate.graph.a:
            assert session.gate.graph.a[art_key].state == "draft_ai"
    assert not session.gate.can_export_report()
    assert all(session.gate.step_status(i).state != "approved" for i in range(1, 10))


@pytest.mark.parametrize("tamper", [
    "wrong_volume_sha256",
    "wrong_meta_sha256",
    "wrong_case_key",
    "wrong_shape",
    "wrong_dtype_uint8",
    "forged_approved_status",
    "missing_seg_npz",
    "missing_seg_meta",
    "symlink_dir",
    "symlink_npz",
    "symlink_meta",
    "nrrd_file_rejected",
    "tampered_npz_hash",
    "unknown_mask_key",
])
def test_attach_precomputed_segmentation_rejects_tampering_and_symlinks_zero_path_echo(
    tmp_path, monkeypatch, tamper
):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_store"))
    dcm_dir = tmp_path / "dicom"
    _make_dicom(dcm_dir)
    ios_path = tmp_path / "arch.obj"
    v, f = _valid_tetra()
    mesh_io.write_mesh(ios_path, v, f)

    bundle = clinic.import_clinic_case(dcm_dir, ios_path, "lower", 46)
    valid_dir = _produce_valid_seg_dir(tmp_path, bundle, monkeypatch)

    secret_folder = tmp_path / "SECRET_PATIENT_SEG_FOLDER"
    secret_folder.mkdir()
    shutil.copy2(valid_dir / "seg.npz", secret_folder / "seg.npz")
    shutil.copy2(valid_dir / "seg_meta.json", secret_folder / "seg_meta.json")

    target_arg: Path = secret_folder
    meta_path = secret_folder / "seg_meta.json"
    npz_path = secret_folder / "seg.npz"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if tamper == "wrong_volume_sha256":
        meta["volume_sha256"] = "a" * 64
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif tamper == "wrong_meta_sha256":
        meta["meta_sha256"] = "b" * 64
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif tamper == "wrong_case_key":
        meta["case_key"] = "clinic_lower_" + "0" * 32
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif tamper == "forged_approved_status":
        meta["review_status"] = "approved"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif tamper == "missing_seg_npz":
        npz_path.unlink()
    elif tamper == "missing_seg_meta":
        meta_path.unlink()
    elif tamper == "nrrd_file_rejected":
        nrrd = secret_folder / "patient_mask.nrrd"
        nrrd.write_bytes(b"NRRD0004\n")
        target_arg = nrrd
    elif tamper == "wrong_shape":
        bad_shape = (2, 2, 2)
        np.savez_compressed(
            npz_path,
            mask__lower_teeth=np.ones(bad_shape, dtype=bool),
            mask__mandible=np.ones(bad_shape, dtype=bool),
        )
        meta["mask_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif tamper == "wrong_dtype_uint8":
        shape = bundle.volume_data.shape
        np.savez_compressed(
            npz_path,
            mask__lower_teeth=np.ones(shape, dtype=np.uint8),
            mask__mandible=np.ones(shape, dtype=np.uint8),
        )
        meta["mask_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif tamper == "tampered_npz_hash":
        shape = bundle.volume_data.shape
        np.savez_compressed(
            npz_path,
            mask__lower_teeth=np.ones(shape, dtype=bool),
            mask__mandible=np.ones(shape, dtype=bool),
        )
        # Do NOT update meta["mask_sha256"]
    elif tamper == "unknown_mask_key":
        shape = bundle.volume_data.shape
        np.savez_compressed(
            npz_path,
            mask__lower_teeth=np.ones(shape, dtype=bool),
            mask__mandible=np.ones(shape, dtype=bool),
            mask__injected=np.ones(shape, dtype=bool),
        )
        meta["mask_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif tamper == "symlink_dir":
        link_dir = tmp_path / "SECRET_PATIENT_SEG_FOLDER_LINK"
        link_dir.symlink_to(valid_dir, target_is_directory=True)
        target_arg = link_dir
    elif tamper == "symlink_npz":
        npz_path.unlink()
        npz_path.symlink_to(valid_dir / "seg.npz")
    elif tamper == "symlink_meta":
        meta_path.unlink()
        meta_path.symlink_to(valid_dir / "seg_meta.json")

    with pytest.raises(clinic.ClinicImportError) as exc_info:
        clinic.attach_precomputed_segmentation(bundle, target_arg)
    msg = str(exc_info.value)
    assert "SECRET_PATIENT_SEG_FOLDER" not in msg
    assert str(tmp_path) not in msg
    assert not bundle.masks
    assert not (bundle.out_dir / "seg.npz").exists()


# ===========================================================================
# 3. Async cancellable auto-registration + 4. Hide 2nd IOS mesh + 2D MPR contour
# ===========================================================================


def _make_demo_bundle_stub():
    v, f = _valid_tetra()
    meshes = [
        SimpleNamespace(name="Mandibular_Jaw_Scan", vertices_lps=v, faces=f),
        SimpleNamespace(name="Maxilla_Jaw_Scan", vertices_lps=v + 25.0, faces=f),
    ]
    return SimpleNamespace(
        case_key="real_lower",
        case_id="BLUESKY-LOWER-TEST",
        pathway="mandible",
        site_fdi=46,
        is_real=True,
        data_kind=rs.REAL_DATA_KIND,
        meshes=meshes,
        masks={"lower_teeth": np.ones((4, 4, 4), dtype=bool), "mandible": np.ones((4, 4, 4), dtype=bool)},
        volume_data=np.zeros((4, 4, 4), dtype=np.int16),
        volume_affine_lps=np.eye(4),
        meta={"frame": "CBCT_LPS"},
        locks={},
    )


def _fake_proposal(pose: np.ndarray) -> reg_auto.AutoRegProposal:
    return reg_auto.AutoRegProposal(
        status=reg_auto.STATUS_ESTIMATED,
        review_status=reg_auto.REVIEW_STATUS,
        transform_ios_to_cbct=pose,
        best_candidate=pose,
        method="synthetic_auto",
        metrics={"surface_rms_mm": 0.18, "fitness": 0.94, "overlap_fraction": 0.91, "target_coverage": 0.88},
        reasons=(),
        seconds={"total": 0.05},
    )


def test_async_auto_propose_nonblocking_worker_thread_zero_mrml_and_mpr_contour(monkeypatch):
    ui_tid = threading.get_ident()
    fake_scene = Mock(RemoveNode=Mock())
    bundle = _make_demo_bundle_stub()
    session = ShellSession(workflow_mode="demo")
    session.load_demo_bundle(bundle)
    m0 = _ThreadGuardedModelNode("Mandibular_Jaw_Scan", ui_tid, fake_scene)
    m1 = _ThreadGuardedModelNode("Maxilla_Jaw_Scan", ui_tid, fake_scene)
    panel = _make_fake_panel(session, bundle, [m0, m1], ui_tid=ui_tid, fake_scene=fake_scene, monkeypatch=monkeypatch)

    gate_ev = threading.Event()
    started_ev = threading.Event()
    worker_tids: list[int] = []
    pose = np.eye(4)
    pose[:3, 3] = [1.25, -2.5, 0.75]

    def slow_propose(b, idx, preset, *, eval_ios=None, eval_cbct=None):
        worker_tids.append(threading.get_ident())
        started_ev.set()
        assert b is bundle and idx == 0
        gate_ev.wait(timeout=5.0)
        return _fake_proposal(pose)

    monkeypatch.setattr(step, "propose_auto_registration", slow_propose)
    monkeypatch.setattr(step, "extract_mrml_mesh_lps", lambda *a, **kw: pytest.fail("extract_mrml_mesh_lps forbidden in worker!"))

    t0 = time.perf_counter()
    panel._auto_propose(from_demo=True)
    stall_ms = (time.perf_counter() - t0) * 1000.0

    # Immediate non-blocking return on Qt main thread (< 100 ms)
    assert stall_ms < 100.0, f"Main-thread stall too high: {stall_ms:.1f} ms"
    assert panel.auto_busy is True
    assert panel._auto_timer.isActive()
    assert panel._auto_cancel_btn.visible is True
    assert panel._auto_btn.enabled is False

    # Secondary unselected IOS arch mesh is already hidden while target arch stays visible
    assert m0.GetDisplayNode().GetVisibility() is True
    assert m1.GetDisplayNode().GetVisibility() is False

    # Worker is running on a separate background thread (ZERO MRML access occurred)
    assert started_ev.wait(timeout=3.0)
    assert worker_tids == [worker_tids[0]] and worker_tids[0] != ui_tid

    # Release worker and wait for future to complete
    gate_ev.set()
    future = panel._auto_job[0]
    future.result(timeout=5.0)
    panel._auto_timer.tick()

    assert panel.auto_busy is False
    assert not panel._auto_timer.isActive()
    assert panel.last_proposal is not None and panel.last_proposal.status == reg_auto.STATUS_ESTIMATED
    np.testing.assert_allclose(panel._preview_pose, pose)

    # Registered target IOS enables 2D MPR slice-intersection contour (thickness 2)
    assert m0.GetDisplayNode().GetSliceIntersectionVisibility() is True
    assert m0.GetDisplayNode().GetSliceIntersectionThickness() == 2
    assert m0.GetDisplayNode().GetVisibility() is True
    assert m1.GetDisplayNode().GetVisibility() is False

    # NEVER auto-approves registration!
    assert session.gate.graph.a["registration"].state != "approved"
    assert not session.gate.can_export_report()

    # Dispose shuts down executor with wait=False and is idempotent
    shutdown_calls = []
    real_exec = panel._auto_executor
    orig_shutdown = real_exec.shutdown

    def spy_shutdown(*, wait=True, **kw):
        shutdown_calls.append(wait)
        return orig_shutdown(wait=wait, **kw)

    monkeypatch.setattr(real_exec, "shutdown", spy_shutdown)
    panel.dispose()
    panel.dispose()
    assert shutdown_calls == [False]
    assert panel._auto_executor is None


@pytest.mark.parametrize("interruption", ["cancel_auto", "bundle_swap", "clear_scene", "workflow_swap", "dispose"])
def test_async_auto_propose_drops_stale_result_on_cancel_or_context_change(monkeypatch, interruption):
    ui_tid = threading.get_ident()
    fake_scene = Mock(RemoveNode=Mock())
    bundle = _make_demo_bundle_stub()
    session = ShellSession(workflow_mode="demo")
    session.load_demo_bundle(bundle)
    m0 = _ThreadGuardedModelNode("Mandibular_Jaw_Scan", ui_tid, fake_scene)
    m1 = _ThreadGuardedModelNode("Maxilla_Jaw_Scan", ui_tid, fake_scene)
    panel = _make_fake_panel(session, bundle, [m0, m1], ui_tid=ui_tid, fake_scene=fake_scene, monkeypatch=monkeypatch)

    gate_ev = threading.Event()
    started_ev = threading.Event()
    pose = np.eye(4)
    pose[:3, 3] = [3.0, 4.0, 5.0]

    def slow_propose(*_a, **_kw):
        started_ev.set()
        gate_ev.wait(timeout=5.0)
        return _fake_proposal(pose)

    monkeypatch.setattr(step, "propose_auto_registration", slow_propose)
    panel._auto_propose(from_demo=True)
    assert started_ev.wait(timeout=3.0)
    gen_before = panel._auto_gen
    pending_future = panel._auto_job[0]

    if interruption == "cancel_auto":
        panel.cancel_auto()
        assert panel._auto_gen > gen_before
        assert panel.auto_busy is False
    elif interruption == "bundle_swap":
        session.demo_bundle = _make_demo_bundle_stub()
    elif interruption == "clear_scene":
        panel.clear_scene()
        assert panel._auto_gen > gen_before
    elif interruption == "workflow_swap":
        session.set_workflow_mode("audit")
    elif interruption == "dispose":
        panel.dispose()

    # Let the background worker finish and tick the timer
    gate_ev.set()
    pending_future.result(timeout=5.0)
    panel._auto_timer.tick()

    # Stale result MUST be completely dropped!
    assert panel.last_proposal is None
    assert panel._auto_pose is None
    assert panel._preview_pose is None
    assert panel.auto_busy is False
    assert session.gate.graph.a["registration"].state != "approved"
    panel.dispose()


def test_secondary_ios_mesh_hidden_on_load_and_select_and_respects_registered_transform(monkeypatch):
    ui_tid = threading.get_ident()
    fake_scene = Mock(RemoveNode=Mock())
    bundle = _make_demo_bundle_stub()
    session = ShellSession(workflow_mode="audit")
    session.load_demo_bundle(bundle)
    m0 = _ThreadGuardedModelNode("Mandibular_Jaw_Scan", ui_tid, fake_scene)
    m1 = _ThreadGuardedModelNode("Maxilla_Jaw_Scan", ui_tid, fake_scene)
    panel = _make_fake_panel(session, None, [m0, m1], ui_tid=ui_tid, fake_scene=fake_scene, monkeypatch=monkeypatch)

    # First refresh binds bundle and immediately hides floating secondary arch (Maxilla_Jaw_Scan)
    panel.refresh()
    assert m0.GetDisplayNode().GetVisibility() is True
    assert m1.GetDisplayNode().GetVisibility() is False

    # Selecting mesh 2 makes mesh 2 visible and hides mesh 1
    panel._enabled = lambda: True
    panel._select_mesh_impl(2, actor="BS. Nguyễn An")
    assert panel._model is m1
    assert m1.GetDisplayNode().GetVisibility() is True
    assert m0.GetDisplayNode().GetVisibility() is False

    # Displaying a pose turns ON 2D MPR contour; clearing pose turns OFF 2D MPR contour
    panel._display_pose(np.eye(4))
    assert m1.GetDisplayNode().GetSliceIntersectionVisibility() is True
    assert m1.GetDisplayNode().GetSliceIntersectionThickness() == 2
    panel._display_pose(None)
    assert m1.GetDisplayNode().GetSliceIntersectionVisibility() is False

    # If mesh 0 has an explicit registered parent transform (e.g. from bite registration), it is NOT hidden
    m0._parent_tf = "bite-tf-1"
    m0.GetDisplayNode().SetVisibility(True)
    panel._sync_ios_mesh_visibility(active_model=m1)
    assert m0.GetDisplayNode().GetVisibility() is True
    panel.dispose()


# ===========================================================================
# 5. Real BlueSky cases (real_lower & real_upper) — runs in .venv & PythonSlicer
# ===========================================================================


@pytest.mark.parametrize("case_key,expected_idx", [
    ("real_lower", 0),
    ("real_upper", 1),
])
def test_real_cases_async_autoreg_hide_secondary_mesh_and_mpr_contour(monkeypatch, case_key, expected_idx):
    bundle_root = _demo_bundle_dir()
    if bundle_root is None:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not configured")

    bundle = rs.attach_segmentation(
        rs.load_real_bundle(bundle_root / case_key),
        seg.load_segmentation(bundle_root / case_key),
    )
    assert len(bundle.meshes) == 2
    assert step.auto_mesh_index(bundle) == expected_idx
    assert bundle.masks, f"{case_key} requires AI masks for auto-registration"

    ui_tid = threading.get_ident()
    fake_scene = Mock(RemoveNode=Mock())
    session = ShellSession(workflow_mode="demo")
    session.load_real_bundle(bundle)
    nodes = [_ThreadGuardedModelNode(m.name, ui_tid, fake_scene) for m in bundle.meshes]
    panel = _make_fake_panel(session, bundle, nodes, ui_tid=ui_tid, fake_scene=fake_scene, monkeypatch=monkeypatch)

    t0 = time.perf_counter()
    panel._auto_propose(from_demo=True)
    stall_ms = (time.perf_counter() - t0) * 1000.0
    assert stall_ms < 100.0, f"{case_key}: main-thread stall {stall_ms:.1f} ms exceeded 100 ms"
    assert panel.auto_busy is True

    # Floating secondary arch hidden immediately!
    other_idx = 1 - expected_idx
    assert nodes[expected_idx].GetDisplayNode().GetVisibility() is True
    assert nodes[other_idx].GetDisplayNode().GetVisibility() is False

    # Wait for real auto-registration on background thread
    future = panel._auto_job[0]
    prop = future.result(timeout=120.0)
    panel._auto_timer.tick()

    assert panel.auto_busy is False
    assert panel.last_proposal is prop
    assert prop.status == reg_auto.STATUS_ESTIMATED, f"{case_key}: unexpected status {prop.status} ({prop.reasons})"
    assert panel._preview_pose is not None
    assert nodes[expected_idx].GetDisplayNode().GetSliceIntersectionVisibility() is True
    assert nodes[expected_idx].GetDisplayNode().GetSliceIntersectionThickness() == 2
    assert nodes[other_idx].GetDisplayNode().GetVisibility() is False
    assert session.gate.graph.a["registration"].state != "approved"
    panel.dispose()


def test_real_upper_ios_roundtrip_through_clinic_obj_reader(tmp_path):
    """Export real_upper's clean manifold IOS mesh to .obj and verify _read_ios accepts it identically."""
    bundle_root = _demo_bundle_dir()
    if bundle_root is None:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not configured")

    bundle = rs.load_real_bundle(bundle_root / "real_upper")
    upper_mesh = bundle.meshes[step.auto_mesh_index(bundle)]
    obj_path = tmp_path / "real_upper_export.obj"
    mesh_io.write_mesh(obj_path, upper_mesh.vertices_lps, upper_mesh.faces, strict=False)
    loaded = clinic._read_ios(obj_path, "upper")
    assert loaded.name == "IOS_upper"
    assert len(loaded.faces) == len(upper_mesh.faces)
    np.testing.assert_allclose(loaded.vertices_lps, upper_mesh.vertices_lps, atol=1e-6)


# ===========================================================================
# 6. R2 Audit Fixes (P1-1, P2-1, P3-1, P3-3, P3-4a, P3-5)
# ===========================================================================


def test_r2_p1_1_wait_auto_pumps_process_events_and_returns_proposal(monkeypatch):
    ui_tid = threading.get_ident()
    fake_scene = Mock(RemoveNode=Mock())
    bundle = _make_demo_bundle_stub()
    session = ShellSession(workflow_mode="demo")
    session.load_demo_bundle(bundle)
    m0 = _ThreadGuardedModelNode("Mandibular_Jaw_Scan", ui_tid, fake_scene)
    m1 = _ThreadGuardedModelNode("Maxilla_Jaw_Scan", ui_tid, fake_scene)
    panel = _make_fake_panel(session, bundle, [m0, m1], ui_tid=ui_tid, fake_scene=fake_scene, monkeypatch=monkeypatch)

    pumps = []
    sys.modules["slicer"].app = SimpleNamespace(processEvents=lambda: pumps.append(1))

    pose = np.eye(4)
    pose[:3, 3] = [0.5, -0.5, 1.0]

    def delayed_propose(*_a, **_kw):
        time.sleep(0.06)
        return _fake_proposal(pose)

    monkeypatch.setattr(step, "propose_auto_registration", delayed_propose)
    panel._auto_propose(from_demo=True)
    assert panel.auto_busy is True

    result = panel.wait_auto(timeout_s=5.0)
    assert panel.auto_busy is False
    assert result is not None and result.status == reg_auto.STATUS_ESTIMATED
    assert panel.last_proposal is result
    assert len(pumps) >= 1
    assert session.gate.graph.a["registration"].state != "approved"
    # Second wait_auto when idle returns immediately
    assert panel.wait_auto(timeout_s=1.0) is result
    panel.dispose()


def test_r2_p2_1_dicom_qc_uses_real_measurements_and_never_fakes_zero_on_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_store"))
    dcm_dir = tmp_path / "dicom"
    _make_dicom(dcm_dir)
    ios_path = tmp_path / "arch.obj"
    v, f = _valid_tetra()
    mesh_io.write_mesh(ios_path, v, f)

    # Path A: real DICOM folder -> uses inspect_dicom_geometry_and_calibration (measures real was_reordered!)
    bundle = clinic.import_clinic_case(dcm_dir, ios_path, "lower", 46)
    qc = bundle.meta["dicom_qc_summary"]
    assert qc is not None
    # phantom.write_phantom writes slices not in pure sorted order -> real measured was_reordered is True!
    assert qc["was_reordered"] is True
    assert isinstance(qc["spacing_rel_jitter"], float)
    qcd._audit_input_tree(qc, field_name="imaging_qc")

    # Path B: when header inspection is unavailable, unmeasured metrics MUST be None (never fake 0.0 / False)
    monkeypatch.setattr(clinic, "_inspect_measured_dicom_qc", lambda *_a, **_kw: None)
    bundle_fb = clinic.import_clinic_case(dcm_dir, ios_path, "lower", 46)
    qc_fb = bundle_fb.meta["dicom_qc_summary"]
    assert qc_fb is not None
    assert qc_fb["max_shear_cos"] is None
    assert qc_fb["max_lateral_drift_mm"] is None
    assert qc_fb["spacing_rel_jitter"] is None
    assert qc_fb["was_reordered"] is None
    assert qc_fb["was_reversed"] is None
    assert qc_fb["gantry_tilt_deg"] is None
    qcd._audit_input_tree(qc_fb, field_name="imaging_qc")
    session = ShellSession(workflow_mode="audit")
    session.load_real_bundle(bundle_fb)
    card = qcd._build_imaging_f06_card(session, bundle_fb, qc_fb, intake_blocked=False)
    assert card.status == "PASS" and card.f06_calibrated_hu is False


def test_r2_p3_5_dicom_qc_builder_exception_falls_back_to_none_without_aborting_import(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_store"))
    dcm_dir = tmp_path / "dicom"
    _make_dicom(dcm_dir)
    ios_path = tmp_path / "arch.obj"
    v, f = _valid_tetra()
    mesh_io.write_mesh(ios_path, v, f)

    def boom(*_a, **_kw):
        raise RuntimeError("unexpected QC metadata bug")

    monkeypatch.setattr(clinic, "_build_clinic_dicom_qc_summary", boom)
    bundle = clinic.import_clinic_case(dcm_dir, ios_path, "lower", 46)
    assert bundle.meta["dicom_qc_summary"] is None


def test_r2_p3_1_prefers_set_visibility_2d_over_deprecated_slice_intersection(monkeypatch):
    class _Slicer58Display:
        def __init__(self):
            self.vis2d_calls = []
            self.legacy_calls = []
            self.thickness_calls = []

        def SetVisibility2D(self, val: bool) -> None:
            self.vis2d_calls.append(bool(val))

        def SetSliceIntersectionVisibility(self, val: bool) -> None:
            self.legacy_calls.append(bool(val))

        def SetSliceIntersectionThickness(self, val: int) -> None:
            self.thickness_calls.append(int(val))

    disp = _Slicer58Display()
    panel = RegistrationPanel.__new__(RegistrationPanel)
    panel._model = SimpleNamespace(GetScene=lambda: object(), GetDisplayNode=lambda: disp)

    panel._set_model_mpr_contour(True, thickness=2)
    assert disp.vis2d_calls == [True]
    assert disp.legacy_calls == []
    assert disp.thickness_calls == [2]

    panel._set_model_mpr_contour(False)
    assert disp.vis2d_calls == [True, False]
    assert disp.legacy_calls == []


def test_r2_p3_3_attach_precomputed_segmentation_rebuilds_seg_meta_from_allowlist(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_store"))
    dcm_dir = tmp_path / "dicom"
    _make_dicom(dcm_dir)
    ios_path = tmp_path / "arch.obj"
    v, f = _valid_tetra()
    mesh_io.write_mesh(ios_path, v, f)

    bundle = clinic.import_clinic_case(dcm_dir, ios_path, "lower", 46)
    seg_dir = _produce_valid_seg_dir(tmp_path, bundle, monkeypatch)

    # Inject foreign untrusted keys & free-text source into seg_meta.json
    meta_path = seg_dir / "seg_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["source"] = "UNTRUSTED_FREE_TEXT /Users/evil/patient_name"
    meta["approved_by"] = "Dr. Forged"
    meta["patient_name"] = "NGUYEN VAN SECRET"
    meta["voxels"] = {"lower_teeth": 999999999}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    attached = clinic.attach_precomputed_segmentation(bundle, seg_dir)
    assert "approved_by" not in attached.seg_meta
    assert "patient_name" not in attached.seg_meta
    assert attached.seg_meta["source"] == seg.SEG_SOURCE_VI
    assert attached.seg_meta["review_status"] == "draft_ai"
    assert attached.seg_meta["voxels"]["lower_teeth"] == int(attached.masks["lower_teeth"].sum())
    # Persisted seg_meta.json on disk is also clean
    saved_text = (bundle.out_dir / "seg_meta.json").read_text(encoding="utf-8")
    assert "Dr. Forged" not in saved_text
    assert "NGUYEN VAN SECRET" not in saved_text
    assert "UNTRUSTED_FREE_TEXT" not in saved_text


def test_r2_p3_4a_context_change_clears_stale_busy_status_text(monkeypatch):
    ui_tid = threading.get_ident()
    fake_scene = Mock(RemoveNode=Mock())
    bundle = _make_demo_bundle_stub()
    session = ShellSession(workflow_mode="demo")
    session.load_demo_bundle(bundle)
    m0 = _ThreadGuardedModelNode("Mandibular_Jaw_Scan", ui_tid, fake_scene)
    m1 = _ThreadGuardedModelNode("Maxilla_Jaw_Scan", ui_tid, fake_scene)
    panel = _make_fake_panel(session, bundle, [m0, m1], ui_tid=ui_tid, fake_scene=fake_scene, monkeypatch=monkeypatch)

    gate_ev = threading.Event()
    started_ev = threading.Event()

    def slow_propose(*_a, **_kw):
        started_ev.set()
        gate_ev.wait(timeout=5.0)
        return _fake_proposal(np.eye(4))

    monkeypatch.setattr(step, "propose_auto_registration", slow_propose)
    panel._auto_propose(from_demo=True)
    assert started_ev.wait(timeout=3.0)
    assert "Đang ghép tự động" in panel._status.text

    # Switch workflow_mode without calling cancel_auto -> _poll_auto_propose drops job & clears stale busy text
    session.set_workflow_mode("audit")
    panel._auto_timer.tick()
    assert panel.auto_busy is False
    assert "Đang ghép tự động" not in panel._status.text

    gate_ev.set()
    panel.dispose()

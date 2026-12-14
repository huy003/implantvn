"""V2-15 synthetic unit tests. Also runnable as a Slicer --python-script probe."""
from __future__ import annotations

import os
import sys
from concurrent.futures import Future
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pydicom

if __name__ == "__main__":
    import slicer

    _EXT = Path(slicer.modules.implantvn.path).resolve().parent
else:
    _EXT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_EXT), str(_EXT.parents[1])]

from ivn import mesh_io
from ivn.geom import dicom_io, phantom
from ivn.geom.dicom_write import write_dicom
from ImplantVNLib.logic import real_sample as rs, real_segmentation as seg
from ImplantVNLib.logic.clinic_case_import import (
    ClinicImportError, import_clinic_case, segment_clinic_case,
)
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.ui.chairside_panel import ChairsidePanel
from ImplantVNLib.ui.main_shell import ImplantVNShellView
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter


def _sources(root, suffix=".ply", *, mirrored=False, open_scan=False):
    folder = root / "synthetic-dicom"
    expected = phantom.write_phantom(folder, spacing=(2., 2.5, 3.), noise_sd=0,
                                     row_dir=(0, 1, 0), col_dir=(-1, 0, 0))
    ios = root / ("private-source-name" + suffix)
    vertices = np.array([[0., 0, 0], [30, 0, 0], [0, 20, 0], [0, 0, 10]])
    if mirrored:
        vertices[1, 0] = -30.
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    write = mesh_io.write_mesh if suffix.lower() == ".ply" else mesh_io.write_stl_binary
    write(ios, vertices, faces[:-1] if open_scan else faces)
    return folder, ios, expected


def test_anisotropic_rotated_cbct_and_both_ios_formats(tmp_path, monkeypatch):
    from ImplantVNLib.logic.reg_step import auto_mesh_index

    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "local"))
    for ext, jaw, fdi, pathway in ((".STL", "lower", 46, "mandible"), (".ply", "upper", 16, "maxilla")):
        root = tmp_path / jaw
        folder, ios, expected = _sources(root, ext, open_scan=jaw == "upper")
        b = import_clinic_case(folder, ios, jaw, fdi)
        assert b.pathway == pathway and b.meta["requested_fdi"] == fdi
        assert b.site_fdi is None and b.is_real and auto_mesh_index(b) == 0
        assert b.case_key not in rs.REAL_CASE_KEYS and not b.masks and not b.seg_meta
        assert b.volume_data.shape == (11, 17, 21) == expected["shape"]
        assert b.volume_data.dtype == np.int16
        np.testing.assert_allclose(b.volume_affine_lps, expected["affine"])
        np.testing.assert_allclose(b.volume_affine_lps @ [10, 8, 5, 1], [0, 0, -30, 1])
        assert b.volume_data[5, 8, 10] == 1200
        assert b.out_dir == rs.real_bundle_dir(b.case_key) and b.out_dir.parent == (tmp_path / "local").resolve()
        stored = rs.load_real_bundle(b.out_dir)
        assert stored.source_hashes == b.source_hashes and stored.meta == b.meta
        assert stored.locks.keys() == {2, 3} and stored.frames == b.frames
        np.testing.assert_array_equal(stored.meshes[0].vertices_lps, b.meshes[0].vertices_lps)
        text = (b.out_dir / "meta.json").read_text(encoding="utf-8")
        assert all(value not in text for value in (str(root), ios.stem, "SYNTHETIC^PHANTOM", "IVN-SYNTH-001"))
        assert "PHÒNG KHÁM" in rs.step_lines(b, 1)[0]


def test_reject_wrong_jaw_and_fdi_before_writing(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    folder, ios, _ = _sources(tmp_path)
    for jaw, fdi in (("", None), ("mandible", None), (None, None), ("lower", 16), ("upper", 48),
                     ("lower", 49), ("upper", 20), ("lower", True), ("lower", "46")):
        with pytest.raises(ClinicImportError):
            import_clinic_case(folder, ios, jaw, fdi)
    assert not (tmp_path / "cases").exists()


def test_reject_bad_folder_corruption_and_gantry_shear(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    folder, ios, _ = _sources(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    for source in (empty, ios, tmp_path / "absent"):
        with pytest.raises(ClinicImportError, match="DICOM"):
            import_clinic_case(source, ios, "lower")
    (empty / "broken.dcm").write_bytes(b"not a DICOM file")
    with pytest.raises(ClinicImportError):
        import_clinic_case(empty, ios, "lower")
    first = next(folder.glob("*.dcm"))
    ds = pydicom.dcmread(first)
    ds.ImagePositionPatient[0] += 2.
    write_dicom(first, ds)
    with pytest.raises(ClinicImportError, match="tilt"):
        import_clinic_case(folder, ios, "lower")
    assert not (tmp_path / "cases").exists()


def test_reject_invalid_grid_and_nonfinite_cbct(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    folder, ios, _ = _sources(tmp_path)
    vol = dicom_io.load_series(folder)
    monkeypatch.setattr(dicom_io, "load_series", lambda path: vol)
    original = vol.affine.copy()
    for row in ([0, 0, 0, 0], [0, 2.5, 0, 0], [0, np.inf, 0, 0]):
        vol.affine[0] = row
        with pytest.raises(ClinicImportError, match="affine"):
            import_clinic_case(folder, ios, "upper")
    vol.affine = original
    vol.data[0, 0, 0] = np.nan
    with pytest.raises(ClinicImportError, match="NaN"):
        import_clinic_case(folder, ios, "upper")
    vol.data[0, 0, 0] = 12.25
    b = import_clinic_case(folder, ios, "upper")
    assert rs.load_real_bundle(b.out_dir).volume_data[0, 0, 0] == 12.25


def test_ios_errors_are_private_and_do_not_publish(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    folder, ios, _ = _sources(tmp_path, mirrored=True)
    with pytest.raises(ClinicImportError, match="phản chiếu"):
        import_clinic_case(folder, ios, "upper")
    data = ios.read_bytes()
    offset = data.index(b"end_header\n") + len(b"end_header\n")
    for value in (np.nan, np.inf):
        ios.write_bytes(data[:offset] + np.array([value], dtype="<f8").tobytes() + data[offset+8:])
        with pytest.raises(ClinicImportError, match="IOS"):
            import_clinic_case(folder, ios, "upper")
    for path in (ios, ios.with_suffix(".stl"), ios.with_suffix(".obj")):
        path.write_bytes(b"bad private-source-name")
        with pytest.raises(ClinicImportError) as error:
            import_clinic_case(folder, path, "lower")
        assert ios.stem not in str(error.value)
    assert not (tmp_path / "cases").exists()


def test_mesh_qc_and_atomic_publish_failure(tmp_path, monkeypatch):
    import pytest

    root = tmp_path / "cases"
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(root))
    folder, ios, _ = _sources(tmp_path)
    vertices, faces = mesh_io.load_mesh(ios)
    for v, f in ((vertices / 1000, faces), (vertices, np.vstack((faces, faces[0])))):
        mesh_io.write_mesh(ios, v, f)
        with pytest.raises(ClinicImportError, match="IOS"):
            import_clinic_case(folder, ios, "upper")
    mesh_io.write_mesh(ios, vertices, faces)

    def partial_write(bundle, dest):
        (dest / "arrays.npz").write_bytes(b"incomplete")
        raise OSError("write interrupted")

    monkeypatch.setattr(rs, "save_real_bundle", partial_write)
    with pytest.raises(ClinicImportError, match="ghi"):
        import_clinic_case(folder, ios, "lower")
    assert not list(root.iterdir())


def test_no_ai_or_changed_jaw_stays_locked(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    folder, ios, _ = _sources(tmp_path)
    b = import_clinic_case(folder, ios, "lower")
    s = ShellSession(workflow_mode="demo")
    s.load_real_bundle(b)
    with pytest.raises(seg.SegmentationUnavailable):
        segment_clinic_case(b, seg_home=tmp_path / "missing")
    assert not b.masks and not b.fdi_suggestion and not (b.out_dir / "seg.npz").exists()
    for mode in ("audit", "demo"):
        s.set_workflow_mode(mode)
        assert s.step_available(1) and not any(s.step_available(i) for i in range(2, 10))
        assert "phân đoạn" in s.locked_message(7)
    b.pathway = "maxilla"
    with pytest.raises(ClinicImportError, match="hàm"):
        segment_clinic_case(b, seg_home=tmp_path)
    with pytest.raises(ClinicImportError):
        s.load_real_bundle(b)


def test_runner_draft_bound_to_input_hashes(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    folder, ios, _ = _sources(tmp_path)
    b = import_clinic_case(folder, ios, "lower", 46)
    run = seg.run_real_segmentation

    def synthetic_labels(vol, device, cfg):
        # Test double only at the nnU-Net boundary. Real cache, manifest and bindings.
        labels = np.zeros(vol.data.shape, dtype=np.uint8)
        labels[vol.data == 1200] = 2
        labels[vol.data == 300] = 4
        return labels

    monkeypatch.setattr(seg, "run_real_segmentation",
                        lambda key, **kw: run(key, runner_fn=synthetic_labels, **kw))
    result = segment_clinic_case(b, seg_home=tmp_path)
    assert not b.masks and result.masks["lower_teeth"].any()
    assert not result.locks and result.seg_meta["review_status"] == "draft_ai"
    assert result.site_fdi is None
    s = ShellSession(workflow_mode="demo")
    s.load_real_bundle(result)
    assert s.step_available(2) and s.real_fdi_confirmed is None and not s.gate.can_export_report()
    result.masks.pop("lower_teeth")
    with pytest.raises(ClinicImportError, match="thiếu|Thiếu"):
        ShellSession().load_real_bundle(result)
    b.source_hashes["arrays.npz"] = "0" * 64
    with pytest.raises(ClinicImportError, match="khớp"):
        segment_clinic_case(b, seg_home=tmp_path)


def test_switch_case_cancels_pending_work_resets_adapter_and_ignores_late_job(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    folder, ios, _ = _sources(tmp_path)
    session = ShellSession(workflow_mode="demo")
    view = ImplantVNShellView(session)
    view.session_adapter = ShellSessionAdapter(
        session, editor_provider=lambda: None, window_step_provider=lambda: None,
        actor_provider=lambda: "SYNTHETIC-REVIEWER-1", status=Mock(), refresh=Mock())
    panel = view.session_panel = view.session_adapter.panel
    view.clinic_case_provider = lambda: (folder, ios, "lower", 46)
    view.open_clinic_case()
    old, gate, stack = session.demo_bundle, session.gate, panel._stack
    session.real_seed = session.registration_qc = session.last_reslice = object()
    session.case_dir = tmp_path
    view.clinic_case_provider = lambda: None
    view.open_clinic_case()
    view.clinic_case_provider = lambda: (folder, ios, "upper", 46)
    view.open_clinic_case()
    assert session.demo_bundle is old and panel._stack is stack
    view.implant_edit_panel = Mock()
    view.guide_export_panel = Mock()
    ui = view.chairside = object.__new__(ChairsidePanel)
    ui.session, ui.shell = session, view
    ui._seg_timer, ui.body, ui.show_message, ui.refresh, ui.prepare_masks = (Mock() for _ in range(5))
    future, flag = Future(), Event()
    assert future.set_running_or_notify_cancel()
    ui._seg_job = (future, flag, old)
    view.clinic_case_provider = lambda: (folder, ios, "upper", 16)
    view.open_clinic_case()
    assert flag.is_set() and ui._seg_job is None
    view.implant_edit_panel._clear_autoplan.assert_called_once()
    view.guide_export_panel.cancel_package.assert_called_once()
    current = session.demo_bundle
    assert current is not old and current.pathway == "maxilla" and current.case_id != old.case_id
    assert session.current_step == 1 and session.gate is not gate and not session.gate.can_export_report()
    assert session.real_seed is session.registration_qc is session.last_reslice is session.case_dir is None
    assert session.site_fdi is session.real_fdi_confirmed is None
    assert panel._stack is not stack and not panel._stack.can_undo and panel._bound.gate is session.gate
    future.set_exception(RuntimeError("late"))
    ui._seg_job = (future, Event(), old)
    ui._finish_segmentation()
    assert session.demo_bundle is current and not current.masks


def test_background_error_cannot_leak_path_or_install_partial_masks(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    folder, ios, _ = _sources(tmp_path)
    session = ShellSession(workflow_mode="demo")
    bundle = import_clinic_case(folder, ios, "upper")
    session.load_real_bundle(bundle)
    ui = object.__new__(ChairsidePanel)
    ui.session, ui.shell = session, Mock()
    ui.refresh, ui._seg_timer = Mock(), Mock()
    failure = Future()
    failure.set_exception(RuntimeError(str(ios)))
    ui._seg_job = (failure, Event(), bundle)
    ui._finish_segmentation()
    message = ui.shell._set_status.call_args[0][0]
    assert "Chưa có phân đoạn" in message and ios.stem not in message
    assert not session.demo_bundle.masks and ui._seg_job is None
    ui.shell.install_clinic_case.assert_not_called()


def test_slicer_runner_cancellation_is_scoped_to_child(tmp_path, monkeypatch):
    import pytest
    from ivn.seg_runner import SegmentationCancelled
    from ImplantVNLib.logic import clinic_case_import as ci

    monkeypatch.setenv("SLICER_HOME", str(tmp_path))
    monkeypatch.setenv("PYTHONHOME", "slicer-runtime")
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    monkeypatch.setattr(seg, "_segmentator_paths", lambda home: {})
    folder, ios, _ = _sources(tmp_path)
    b = import_clinic_case(folder, ios, "upper")
    cancel = Event()
    stop_paths = []

    class Child:
        def __init__(self, cmd, env, **kwargs):
            assert cmd[1:4] == ["-m", ci.__name__, b.case_key]
            assert env["IVN_CLINIC_CASE_DIR"] == str(tmp_path / "cases")
            stop_paths.append(Path(cmd[-1]))
            cancel.set()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def poll(self):
            return 1 if stop_paths[0].exists() else None

        def wait(self, timeout):
            assert stop_paths[0].is_file()

    monkeypatch.setattr(ci.subprocess, "Popen", Child)
    with pytest.raises(SegmentationCancelled):
        segment_clinic_case(b, seg_home=tmp_path, cancel_requested=cancel.is_set)
    assert not b.masks and not stop_paths[0].exists()
    assert os.environ["PYTHONHOME"] == "slicer-runtime"


def _slicer_probe():
    """Exercise the real compact UI and a missing-model failure without touching any installed weights."""
    import tempfile
    import time
    import qt
    import ivn

    assert Path(ivn.__file__).resolve().parent.parent == _EXT.parents[1]
    os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
    viewport = qt.QWidget()
    if slicer.app.layoutManager() is None:
        manager = slicer.qSlicerLayoutManager(viewport)
        manager.setMRMLScene(slicer.mrmlScene)
        slicer.app.setLayoutManager(manager)
        viewport.resize(960, 720)
        viewport.show()
    slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    widget = slicer.util.getModuleWidget("ImplantVN")
    widget.enter()
    shell = widget.shell_view
    ui, session = shell.chairside, shell.session
    panel = qt.QWidget()
    panel.resize(350, 780)
    qt.QVBoxLayout(panel).addWidget(shell.root_widget)
    panel.show()
    slicer.app.processEvents()
    try:
        with tempfile.TemporaryDirectory(prefix="ivn-v215-") as root:
            folder, ios, expected = _sources(Path(root))
            os.environ["IVN_CLINIC_CASE_DIR"] = str(Path(root) / "local")
            os.environ["IVN_SEG_HOME"] = str(Path(root) / "no-model")
            shell.set_workflow_mode("audit")

            def choose_site():
                dialog = slicer.util.findChild(shell.root_widget, "ivnClinicSite")
                try:
                    jaw = slicer.util.findChild(dialog, "ivnClinicJaw")
                    fdi = slicer.util.findChild(dialog, "ivnClinicFDI")
                    assert not fdi.enabled
                    jaw.setCurrentIndex(jaw.findData("lower"))
                    fdi.setCurrentIndex(fdi.findData(46))
                    assert fdi.currentData == 46
                    jaw.setCurrentIndex(jaw.findData("upper"))
                    assert fdi.currentIndex == 0 and fdi.findData(46) < 0
                    fdi.setCurrentIndex(fdi.findData(16))
                except Exception:
                    dialog.reject()
                    raise
                dialog.accept()

            def pick():
                qt.QTimer.singleShot(100, choose_site)
                return shell._pick_clinic_site(str(folder), str(ios))

            shell.clinic_case_provider = pick
            assert panel.width == 350 and ui.open_clinic_button.visible and ui.open_clinic_button.enabled
            ui.open_clinic_button.click()
            assert session.is_clinic_case(), ascii(str(shell._status_label.text))
            assert session.current_step == ui.page == 1 and session.demo_bundle.pathway == "maxilla"
            assert session.demo_bundle.meta["requested_fdi"] == 16
            assert not session.demo_mode and not session.gate.can_export_report()
            deadline = time.monotonic() + 30
            while ui._seg_job is not None and time.monotonic() < deadline:
                time.sleep(0.04)
                slicer.app.processEvents()
            assert ui._seg_job is None and "DentalSegmentator" in str(ui.message.text), ascii(str(ui.message.text))
            assert not session.demo_bundle.masks and not session.step_available(7)
            assert session.demo_scene.segmentation_node is None and session.real_fdi_confirmed is None
            assert ui.segment.visible and not ui.primary.enabled
            vol, mesh = session.demo_scene.volume_node, session.demo_scene.mesh_nodes[0]
            assert tuple(vol.GetImageData().GetDimensions()) == expected["shape"][::-1]
            assert mesh.GetPolyData().GetNumberOfCells() == 4
            stack = shell.session_panel._stack
            assert not stack.can_undo and not session.gate.can_export_report()
            print(f"[V2-15] Slicer {slicer.app.applicationVersion}, width={panel.width}, "
                  "DICOM + PLY, missing model, S1 locked downstream PASS", flush=True)
            ui.segment.click()
            assert ui._seg_job is not None
            flag = ui._seg_job[1]
            shell.open_case("real_lower")
            slicer.app.processEvents()
            assert flag.is_set() and ui._seg_job is None and shell.session_panel._stack is not stack
            assert session.demo_bundle.case_key == "real_lower" and session.demo_bundle.masks
            assert vol.GetScene() is None and mesh.GetScene() is None
            assert session.current_step == 1 and session.real_fdi_confirmed is None
            assert not session.gate.can_export_report() and not shell.session_panel._stack.can_undo
            assert shell.session_panel._bound.gate is session.gate
            print("[V2-15] retry -> real_lower, cancellation, fresh MRML and history PASS", flush=True)
            slicer.mrmlScene.Clear(0)
            slicer.app.processEvents()
            assert session.demo_bundle is None
    finally:
        widget.layout.addWidget(shell.root_widget)
        panel.close()


if __name__ == "__main__":
    import traceback

    try:
        _slicer_probe()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)

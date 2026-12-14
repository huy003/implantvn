"""Independent cross-audit adversarial probes for WP V2-15 (clinic CBCT + IOS import)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import Future
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pydicom
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_EXT = _ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import mesh_io  # noqa: E402
from ivn.geom import dicom_io, phantom  # noqa: E402
from ivn.geom.dicom_write import write_dicom  # noqa: E402
from ivn.seg_runner import SegmentationCancelled  # noqa: E402
from ImplantVNLib.logic import clinic_case_import as ci  # noqa: E402
from ImplantVNLib.logic import real_sample as rs  # noqa: E402
from ImplantVNLib.logic import real_segmentation as seg  # noqa: E402
from ImplantVNLib.logic.clinic_case_import import (  # noqa: E402
    ClinicImportError,
    import_clinic_case,
    segment_clinic_case,
    validate_clinic_identity,
)
from ImplantVNLib.logic.session_state import (  # noqa: E402
    CADState,
    SessionState,
    SessionStateError,
    load_session,
    save_session,
)
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError  # noqa: E402
from ImplantVNLib.ui.chairside_panel import ChairsidePanel  # noqa: E402
from ImplantVNLib.ui.main_shell import ImplantVNShellView  # noqa: E402
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter  # noqa: E402


def _make_dicom_and_ios(root: Path, suffix: str = ".ply", *, open_scan: bool = False):
    dicom_dir = root / "cbct_src"
    expected = phantom.write_phantom(
        dicom_dir,
        spacing=(1.5, 2.0, 2.5),
        noise_sd=0.0,
        row_dir=(0, 1, 0),
        col_dir=(-1, 0, 0),
    )
    ios_path = root / f"patient_secret_name{suffix}"
    vertices = np.array(
        [[0.0, 0.0, 0.0], [32.0, 0.0, 0.0], [0.0, 24.0, 0.0], [0.0, 0.0, 12.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    if open_scan:
        faces = faces[:-1]
    if suffix.lower() == ".ply":
        mesh_io.write_mesh(ios_path, vertices, faces)
    else:
        mesh_io.write_stl_binary(ios_path, vertices, faces)
    return dicom_dir, ios_path, vertices, faces, expected


def _fake_seg_runner(vol, device, cfg):
    labels = np.zeros(vol.data.shape, dtype=np.uint8)
    labels[vol.data == 1200] = 2  # mandible
    labels[vol.data == 300] = 4   # lower_teeth
    labels[0, 0, 0] = 1           # maxilla_upper_skull
    labels[0, 0, 1] = 3           # upper_teeth
    return labels


# ---------------------------------------------------------------------------
# 1. Counterexample probes for clinic_case_import (fail-closed)
# ---------------------------------------------------------------------------


def test_probe_reject_abnormal_affine_tilt_and_reflection(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    dicom_dir, ios_path, *_ = _make_dicom_and_ios(tmp_path / "ok")
    vol = dicom_io.load_series(dicom_dir)
    base_aff = vol.affine.copy()

    # det <= 0 (reflected x-axis), non-orthogonal shear, zero spacing, bad bottom row
    bad_affines = [
        np.diag([-1.5, 2.0, 2.5, 1.0]),
        np.array([[1.5, 0.4, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.5, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.5, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        np.array([[1.5, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.5, 0.0], [0.0, 0.0, 0.0, 2.0]]),
    ]
    for bad in bad_affines:
        vol.affine = bad.copy()
        monkeypatch.setattr(dicom_io, "load_series", lambda _p, v=vol: v)
        with pytest.raises(ClinicImportError):
            import_clinic_case(dicom_dir, ios_path, "lower", 46)
    vol.affine = base_aff
    assert not (tmp_path / "cases").exists()


def test_probe_reject_dicom_0_and_2_mixed_series(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    dicom_dir, ios_path, *_ = _make_dicom_and_ios(tmp_path / "s1")

    # 0 series: non-CT / empty directory
    zero_dir = tmp_path / "zero_series"
    zero_dir.mkdir()
    (zero_dir / "readme.txt").write_text("not a dicom", encoding="utf-8")
    with pytest.raises(ClinicImportError):
        import_clinic_case(zero_dir, ios_path, "lower")

    # 2 mixed series in one folder
    mixed_dir = tmp_path / "mixed_series"
    phantom.write_phantom(mixed_dir / "a", spacing=(1.5, 2.0, 2.5), noise_sd=0.0)
    phantom.write_phantom(mixed_dir / "b", spacing=(1.5, 2.0, 2.5), noise_sd=0.0)
    with pytest.raises(ClinicImportError):
        import_clinic_case(mixed_dir, ios_path, "lower")

    assert not (tmp_path / "cases").exists()


def test_probe_reject_2mm_lateral_slice_shift(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    dicom_dir, ios_path, *_ = _make_dicom_and_ios(tmp_path / "shift")

    slices = sorted(dicom_dir.glob("*.dcm"))
    mid = slices[len(slices) // 2]
    ds = pydicom.dcmread(mid)
    # Shift laterally by 2.0 mm in X (slice normal is Z, so perpendicular to slice normal)
    ds.ImagePositionPatient[0] = float(ds.ImagePositionPatient[0]) + 2.0
    write_dicom(mid, ds)

    with pytest.raises(ClinicImportError, match="tilt|CBCT"):
        import_clinic_case(dicom_dir, ios_path, "lower")
    assert not (tmp_path / "cases").exists()


def test_probe_ios_open_flipped_normals_nan_reflection_and_units(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    dicom_dir, _, vertices, faces, _ = _make_dicom_and_ios(tmp_path / "ios")

    # 1. Open oriented IOS is accepted without guessing laterality (requested_fdi unconfirmed)
    open_ios = tmp_path / "LEFT_UPPER_46_open.ply"
    mesh_io.write_mesh(open_ios, vertices, faces[:-1])
    b_open = import_clinic_case(dicom_dir, open_ios, "upper")
    assert b_open.site_fdi is None
    assert "trái/phải" in rs.step_lines(b_open, 1)[4] or any("trái/phải" in ln for ln in rs.step_lines(b_open, 1))

    # 2. Open IOS with inconsistent / flipped normal on adjacent face -> rejected
    bad_open = tmp_path / "open_inconsistent.ply"
    inconsistent_faces = faces[:-1].copy()
    inconsistent_faces[1] = inconsistent_faces[1][::-1]
    mesh_io.write_mesh(bad_open, vertices, inconsistent_faces)
    with pytest.raises(ClinicImportError, match="Hướng mặt|liên kết"):
        import_clinic_case(dicom_dir, bad_open, "upper")

    # 3. Closed IOS with all normals flipped -> signed_volume < 0 -> rejected
    flipped_closed = tmp_path / "closed_flipped.ply"
    mesh_io.write_mesh(flipped_closed, vertices, faces[:, ::-1])
    with pytest.raises(ClinicImportError, match="phản chiếu|đảo hướng"):
        import_clinic_case(dicom_dir, flipped_closed, "lower")

    # 4. Closed IOS reflected (x -> -x) -> signed_volume < 0 -> rejected
    reflected_closed = tmp_path / "closed_reflected.ply"
    v_ref = vertices.copy()
    v_ref[:, 0] *= -1.0
    mesh_io.write_mesh(reflected_closed, v_ref, faces)
    with pytest.raises(ClinicImportError, match="phản chiếu|đảo hướng"):
        import_clinic_case(dicom_dir, reflected_closed, "lower")

    # 5. IOS with NaN coordinate in binary PLY -> rejected
    nan_ply = tmp_path / "nan_ios.ply"
    mesh_io.write_mesh(nan_ply, vertices, faces)
    raw = nan_ply.read_bytes()
    off = raw.index(b"end_header\n") + len(b"end_header\n")
    nan_ply.write_bytes(raw[:off] + np.array([np.nan], dtype="<f8").tobytes() + raw[off + 8 :])
    with pytest.raises(ClinicImportError, match="IOS"):
        import_clinic_case(dicom_dir, nan_ply, "lower")

    # 6. Wrong units (meters and micrometers) -> rejected
    for scale in (0.001, 1000.0):
        unit_ply = tmp_path / f"unit_{scale}.ply"
        mesh_io.write_mesh(unit_ply, vertices * scale, faces)
        with pytest.raises(ClinicImportError, match="IOS"):
            import_clinic_case(dicom_dir, unit_ply, "lower")

    # Only the one valid open bundle should exist
    assert len(list((tmp_path / "cases").iterdir())) == 1


def test_probe_fdi_jaw_mismatch_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    dicom_dir, ios_path, *_ = _make_dicom_and_ios(tmp_path / "fdi")

    for jaw, fdi in (
        ("lower", 11),
        ("lower", 26),
        ("upper", 36),
        ("upper", 46),
        ("lower", 39),
        ("upper", 19),
        ("lower", "46"),
        ("invalid", None),
    ):
        with pytest.raises(ClinicImportError):
            import_clinic_case(dicom_dir, ios_path, jaw, fdi)
    assert not (tmp_path / "cases").exists()


def test_probe_replace_failure_and_missing_sha_fail_closed_preserving_old_case(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    dicom_dir, ios_path, *_ = _make_dicom_and_ios(tmp_path / "case1")

    session = ShellSession(workflow_mode="audit")
    view = ImplantVNShellView(session)
    view.session_adapter = ShellSessionAdapter(
        session,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: "BAC-SI-TAI-MAY",
        status=Mock(),
        refresh=Mock(),
    )
    view.session_panel = view.session_adapter.panel
    view.clinic_case_provider = lambda: (dicom_dir, ios_path, "lower", 46)
    view.open_clinic_case()
    old_bundle = session.demo_bundle
    old_gate = session.gate
    old_stack = view.session_panel._stack

    # Fail atomic rename in import_clinic_case -> old case stays untouched
    def broken_rename(self, target):
        raise OSError("simulated os.replace / rename failure")

    monkeypatch.setattr(Path, "rename", broken_rename)
    view.clinic_case_provider = lambda: (dicom_dir, ios_path, "upper", 16)
    view.open_clinic_case()
    assert session.demo_bundle is old_bundle
    assert session.gate is old_gate
    assert view.session_panel._stack is old_stack
    assert len(list((tmp_path / "cases").iterdir())) == 1

    # Restore Path.rename and verify save_segmentation replace failure also fails closed
    monkeypatch.undo()
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    real_replace = Path.replace

    def fail_manifest_replace(self, target):
        if self.name == "manifest.json":
            raise OSError("simulated manifest os.replace failure")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_manifest_replace)
    run = seg.run_real_segmentation
    monkeypatch.setattr(seg, "run_real_segmentation", lambda key, **kw: run(key, runner_fn=_fake_seg_runner, **kw))
    with pytest.raises(OSError):
        segment_clinic_case(old_bundle, seg_home=tmp_path)
    monkeypatch.undo()
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))

    # Missing SHA in manifest.json -> load_real_bundle fails closed
    man_path = old_bundle.out_dir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    del man["sha256"]["arrays.npz"]
    man_path.write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(rs.RealSampleError, match="sha256"):
        rs.load_real_bundle(old_bundle.out_dir)


# ---------------------------------------------------------------------------
# 2. Permissions, session isolation, no fake masks, no .ivnsess, no auto-approve
# ---------------------------------------------------------------------------


def test_probe_cancel_old_worker_no_fake_mask_no_ivnsess_no_auto_approve(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    dicom_dir, ios_path, *_ = _make_dicom_and_ios(tmp_path / "perm")

    session = ShellSession(workflow_mode="audit")
    view = ImplantVNShellView(session)
    view.session_adapter = ShellSessionAdapter(
        session,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: "BAC-SI-TAI-MAY",
        status=Mock(),
        refresh=Mock(),
    )
    view.session_panel = view.session_adapter.panel
    view.implant_edit_panel = Mock()
    view.guide_export_panel = Mock()

    # Load first clinic case and simulate running _seg_job
    view.clinic_case_provider = lambda: (dicom_dir, ios_path, "lower", 46)
    view.open_clinic_case()
    b1 = session.demo_bundle
    assert not b1.masks
    assert not session.gate.can_export_report()
    assert all(session.gate.step_status(i).state != "approved" for i in range(1, 10))

    # Missing AI weights -> SegmentationUnavailable, never generates fake masks
    with pytest.raises(seg.SegmentationUnavailable):
        segment_clinic_case(b1, seg_home=tmp_path / "missing_weights")
    assert not b1.masks
    assert not (b1.out_dir / "seg.npz").exists()
    for mode in ("audit", "demo"):
        session.set_workflow_mode(mode)
        assert session.step_available(1)
        assert not any(session.step_available(i) for i in range(2, 10))

    # Refuse saving .ivnsess.json on LOCAL_CLINIC_CBCT at both SessionState and SessionPanel layers
    sess_file = b1.out_dir / "clinic.ivnsess.json"
    bad_state = SessionState(
        case_id=b1.case_id,
        data_kind=b1.data_kind,
        bundle_ref=".",
        gate=WorkflowGate(pathway=b1.pathway),
        cad=CADState(),
    )
    with pytest.raises(SessionStateError, match="loại dữ liệu"):
        save_session(sess_file, bad_state)
    with pytest.raises(SessionStateError, match="loại dữ liệu"):
        view.session_panel.save(sess_file)
    assert not sess_file.exists()

    # Also verify load_session refuses tampered .ivnsess.json with LOCAL_CLINIC_CBCT
    tampered = {
        "format": "implantvn-session",
        "version": 1,
        "frame": "CBCT_LPS",
        "case_id": b1.case_id,
        "data_kind": rs.CLINIC_DATA_KIND,
        "bundle_ref": ".",
        "gate": {},
        "cad": {},
        "current_step": 1,
        "site_fdi": None,
        "real_fdi_confirmed_by": None,
        "bundle_manifest_sha256": "0" * 64,
    }
    sess_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(SessionStateError):
        load_session(sess_file)

    # Simulate running background worker on b1, then open b2 -> old job cancelled & late result ignored
    ui = view.chairside = object.__new__(ChairsidePanel)
    ui.session, ui.shell = session, view
    ui._seg_timer, ui.body, ui.show_message, ui.refresh, ui.prepare_masks = (Mock() for _ in range(5))
    old_future, old_flag = Future(), Event()
    assert old_future.set_running_or_notify_cancel()
    ui._seg_job = (old_future, old_flag, b1)

    view.clinic_case_provider = lambda: (dicom_dir, ios_path, "upper", 16)
    view.open_clinic_case()
    b2 = session.demo_bundle
    assert b2 is not b1
    assert old_flag.is_set()
    assert ui._seg_job is None

    # Even if a late worker returns a valid segmented b1, _finish_segmentation must ignore it
    run = seg.run_real_segmentation
    monkeypatch.setattr(seg, "run_real_segmentation", lambda key, **kw: run(key, runner_fn=_fake_seg_runner, **kw))
    segmented_b1 = segment_clinic_case(b1, seg_home=tmp_path)
    old_future.set_result(segmented_b1)
    ui._seg_job = (old_future, Event(), b1)  # even with unset flag, demo_bundle is b2 != b1
    ui._finish_segmentation()
    assert session.demo_bundle is b2
    assert not b2.masks

    # Segment b2: must stay draft_ai, never auto-confirm FDI, never auto-approve ReviewGraph
    segmented_b2 = segment_clinic_case(b2, seg_home=tmp_path)
    assert segmented_b2.seg_meta["review_status"] == "draft_ai"
    assert segmented_b2.site_fdi is None
    session.load_real_bundle(segmented_b2)
    assert session.real_fdi_confirmed is None
    assert not session.gate.can_export_report()
    assert all(session.gate.step_status(i).state != "approved" for i in range(1, 10))
    from ImplantVNLib.logic.pano_step import PanoStepError

    with pytest.raises(PanoStepError):
        session.confirm_real_fdi(16, "ai-assistant")
    for ai_actor in ("ai", "agent-bot", "gemini", "claude"):
        with pytest.raises(WorkflowGateError):
            session.gate.approve_step(1, actor=ai_actor)

    # Tampered review_status="approved" on seg_meta must be rejected
    tampered_b2 = segmented_b2
    tampered_b2.seg_meta["review_status"] = "approved"
    with pytest.raises(ClinicImportError, match="không khớp"):
        validate_clinic_identity(tampered_b2)


# ---------------------------------------------------------------------------
# 3. Child environment isolation (python-real when calling nnU-Net from Slicer)
# ---------------------------------------------------------------------------


def test_probe_python_real_child_env_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "cases"))
    dicom_dir, ios_path, *_ = _make_dicom_and_ios(tmp_path / "env")
    b = import_clinic_case(dicom_dir, ios_path, "lower")

    # Fake SLICER_HOME with bin/python-real -> check child argv, env, and parent env preservation
    slicer_home = tmp_path / "fake_slicer"
    bin_dir = slicer_home / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setenv("SLICER_HOME", str(slicer_home))
    monkeypatch.setenv("PYTHONHOME", "/Slicer/lib/Python")
    monkeypatch.setenv("PYTHONPATH", "/Slicer/bin/Python")
    monkeypatch.setattr(seg, "_segmentator_paths", lambda _h: {"exe": tmp_path / "e", "results": tmp_path / "r"})

    captured = {}

    class SpyProc:
        def __init__(self, cmd, env, **kwargs):
            captured["cmd"] = list(cmd)
            captured["env"] = dict(env)
            self._rc = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            return self._rc

        @property
        def returncode(self):
            return self._rc

    monkeypatch.setattr(ci.subprocess, "Popen", SpyProc)
    with pytest.raises(ClinicImportError, match="DentalSegmentator"):
        segment_clinic_case(b, seg_home=tmp_path)

    expected_py = bin_dir / ("python-real.exe" if os.name == "nt" else "python-real")
    assert captured["cmd"][0] == str(expected_py)
    assert captured["cmd"][1:4] == ["-m", ci.__name__, b.case_key]
    assert str(_ROOT) in captured["env"]["PYTHONPATH"].split(os.pathsep)
    assert str(_EXT) in captured["env"]["PYTHONPATH"].split(os.pathsep)
    # Parent Slicer environment must NEVER be mutated
    assert os.environ["PYTHONHOME"] == "/Slicer/lib/Python"
    assert os.environ["PYTHONPATH"] == "/Slicer/bin/Python"
    monkeypatch.undo()

    # Real subprocess check of clinic_case_import.__main__: verify it strips PYTHONHOME & PYTHONPATH
    # before invoking run_real_segmentation!
    probe_script = (
        "import os, sys, runpy\n"
        "from pathlib import Path\n"
        "import ImplantVNLib.logic.real_segmentation as rs_mod\n"
        "seen = {}\n"
        "def fake_run(case_key, *, seg_home, cancel_requested=None):\n"
        "    seen['PYTHONHOME'] = os.environ.get('PYTHONHOME')\n"
        "    seen['PYTHONPATH'] = os.environ.get('PYTHONPATH')\n"
        "    seen['case_key'] = case_key\n"
        "    seen['cancelled'] = bool(cancel_requested())\n"
        "rs_mod.run_real_segmentation = fake_run\n"
        f"sys.argv = ['{ci.__name__}', 'clinic_lower_{'a'*32}', '{tmp_path}', '{tmp_path / 'stop'}']\n"
        f"runpy.run_module('{ci.__name__}', run_name='__main__')\n"
        "assert seen['PYTHONHOME'] is None, seen\n"
        "assert seen['PYTHONPATH'] is None, seen\n"
        "assert seen['cancelled'] is False, seen\n"
        "print('CHILD_ENV_ISOLATION_OK')\n"
    )
    child_env = os.environ.copy()
    child_env["PYTHONHOME"] = str(Path(sys.base_prefix))
    child_env["PYTHONPATH"] = os.pathsep.join((str(_ROOT), str(_EXT)))
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        env=child_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "CHILD_ENV_ISOLATION_OK" in proc.stdout

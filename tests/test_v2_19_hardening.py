"""Regression probes for chairside publication, case changes and child isolation."""
from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
from concurrent.futures import Future
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ivn.mesh_io import STL_RESEARCH_LABEL
from scripts import check_windows_readiness, run_all_checks, test_py39
from tests.test_audit_v214 import _bare_s7_panel


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _slicer_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "slicer" / "ImplantVN"))


@pytest.fixture
def package(tmp_path):
    from ImplantVNLib.logic.chairside_export import validate_package
    from ImplantVNLib.logic.guide_export_step import GuideOptions

    pdf = tmp_path / "draft.pdf"
    pdf.write_bytes(b"%PDF-1.7\n%%EOF")
    header = (STL_RESEARCH_LABEL + " ESTIMATED").encode("ascii")
    (tmp_path / "guide.stl").write_bytes(struct.pack("<80sI50x", header, 1))
    md = {
        "label": STL_RESEARCH_LABEL, "status": "ESTIMATED", "review_status": "draft",
        "approval_implied": False, "requires_doctor_confirmation": True,
        "insertion": {"passed": True}, "frame": "CBCT_LPS", "units": "mm", "triangles_written": 1,
        "guide_curve": {"source": "explicit"}, "guide_parameters": {"spacing_mm": .23, "offset_mm": .2},
        "decimation": {"requested_fraction": .975},
        "hugging": {"rms_gap_mm": 0., "initial_rms_gap_mm": .003},
        "hugging_parameters": {"target_gap_mm": .2, "reach_mm": .205},
    }

    def check(decimate=True, hugging=True):
        (tmp_path / "metadata.json").write_text(json.dumps(md), encoding="utf-8")
        validate_package(tmp_path, pdf, .23, options=GuideOptions(decimate, hugging))

    check()
    return md, check


@pytest.mark.parametrize("key,bad", [
    ("decimation", True), ("decimation", {}), ("decimation.requested_fraction", .95),
    ("decimation.requested_fraction", "0.975"), ("hugging", True), ("hugging", ["rms_gap_mm"]),
    ("hugging.initial_rms_gap_mm", False), ("hugging.rms_gap_mm", float("nan")),
    ("hugging.rms_gap_mm", float("inf")), ("hugging.rms_gap_mm", -1),
    ("hugging_parameters", None), ("hugging_parameters.reach_mm", .205001),
    ("hugging_parameters.reach_mm", "0.205"), ("hugging_parameters.reach_mm", float("inf")),
    ("guide_parameters.offset_mm", True), ("guide_parameters.offset_mm", 10**400),
])
def test_tampered_package_rejected(package, key, bad):
    md, check = package
    parent, _, field = key.rpartition(".")
    (md[parent] if parent else md)[field] = bad
    with pytest.raises(ValueError):
        check()


@pytest.mark.parametrize("offset", [0., .2, .4])
def test_reach_uses_current_offset_and_options_are_independent(package, offset):
    md, check = package
    md["guide_parameters"]["offset_mm"] = md["hugging_parameters"]["target_gap_mm"] = offset
    md["hugging_parameters"]["reach_mm"] = offset + .005 + 1e-12
    check()
    dec = md["decimation"]
    md["decimation"] = {}
    check(False, True)
    md["hugging"] = False
    del md["hugging_parameters"]
    check(False, False)
    md["decimation"] = dec
    check(True, False)


def test_reloading_same_case_with_reused_id_clears_only_previous_options(monkeypatch):
    from ImplantVNLib.ui import guide_export_panel

    monkeypatch.setattr(guide_export_panel, "id", lambda _: 1, raising=False)
    panel = _bare_s7_panel()
    panel.hugging_check.click()
    panel.decimate_check.click()
    panel.refresh()
    assert panel.hugging_check.checked and panel.decimate_check.checked
    panel.session.demo_bundle = copy(panel.session.demo_bundle)
    panel.refresh()
    assert not panel.hugging_check.checked and not panel.decimate_check.checked


def test_place_mode_ends_before_preview_and_package_checks(monkeypatch):
    from ImplantVNLib.ui import guide_export_panel

    monkeypatch.setitem(sys.modules, "qt", SimpleNamespace())
    panel = _bare_s7_panel()
    disable = panel._place.setPlaceModeEnabled

    def check_disabled(*args):
        disable.assert_called_once_with(False)

    panel._preview_key = check_disabled
    panel._on_preview()
    disable.assert_called_once_with(False)
    disable.reset_mock()
    monkeypatch.setattr(guide_export_panel, "require_export", check_disabled)
    with pytest.raises(guide_export_panel.GuidePipelineError, match="xem trước"):
        panel.start_package("tester")
    disable.assert_called_once_with(False)


@pytest.mark.parametrize("option", ["decimate_check", "hugging_check"])
def test_processed_preview_still_requires_metadata(monkeypatch, option):
    from ImplantVNLib.logic import prosthetic_step

    panel = _bare_s7_panel()
    getattr(panel, option).click()
    panel._preview_key = panel._export_key
    panel._preview_inputs = panel._preview_key()
    panel._preview_future = Future()
    body = SimpleNamespace(vertices=[], faces=[])
    panel._preview_future.set_result(SimpleNamespace(guide=SimpleNamespace(body=body)))
    publish = Mock()
    monkeypatch.setattr(prosthetic_step, "publish_mesh", publish)
    panel._finish_preview()
    publish.assert_not_called()
    assert panel.last_preview is None and "Thiếu thông tin xử lý" in panel.status.text


def test_stderr_reader_uses_bounded_reads_and_consumes_to_eof():
    from ImplantVNLib.logic.clinic_case_import import _segmentator_diagnostic

    class Pipe(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 4096
            return super().read(size)

    data = b"MemoryError\n" + b"x" * 50000
    stream = Pipe(data)
    assert "OOM" in _segmentator_diagnostic(stream)
    assert stream.tell() == len(data)


@pytest.mark.parametrize("marker,reason", [
    (b"CUDA out of memory", "OOM"), (b"SegmentationOutOfMemory", "OOM"),
    (b"ModuleNotFoundError", "thư viện"), (b"unrecognized", "Kiểm tra môi trường"),
])
def test_child_drains_large_stderr_without_disclosing_it(tmp_path, monkeypatch, capfd, marker, reason):
    from ImplantVNLib.logic import clinic_case_import as clinic, real_segmentation

    monkeypatch.setenv("SLICER_HOME", str(tmp_path))
    monkeypatch.delenv("PYTHONHOME", raising=False)
    monkeypatch.setenv("PYTHONUTF8", "0")
    inherited = os.pathsep.join(["", str(tmp_path), "", ""])
    monkeypatch.setenv("PYTHONPATH", inherited)
    monkeypatch.setattr(real_segmentation, "_segmentator_paths", lambda home: {})
    popen = subprocess.Popen

    def launch(cmd, **kwargs):
        assert kwargs["stderr"] == subprocess.PIPE and kwargs["stdout"] == subprocess.DEVNULL
        paths = kwargs["env"]["PYTHONPATH"].split(os.pathsep)
        assert "" not in paths and paths[-1] == str(tmp_path)
        assert kwargs["env"]["PYTHONUTF8"] == "1"
        # Split the diagnostic across reads, then exceed the native pipe capacity.
        code = ("import sys; sys.stderr.buffer.write(b'x'*4090 + b' ' + "
                f"{marker!r} + b' private-test.dcm\\xff'*65536); sys.exit(23)")
        return popen([sys.executable, "-c", code], **kwargs)

    monkeypatch.setattr(clinic.subprocess, "Popen", launch)
    with pytest.raises(clinic.ClinicImportError) as caught:
        clinic._run_segmentator("test", tmp_path, None)
    message = str(caught.value)
    assert "23" in message and reason in message
    assert "private-test" not in message + "".join(capfd.readouterr())
    assert os.environ["PYTHONPATH"] == inherited and os.environ["PYTHONUTF8"] == "0"


def test_launch_failure_does_not_echo_path(tmp_path, monkeypatch):
    from ImplantVNLib.logic import clinic_case_import as clinic, real_segmentation

    monkeypatch.setenv("SLICER_HOME", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", "")
    monkeypatch.setattr(real_segmentation, "_segmentator_paths", lambda home: {})
    launch = Mock(side_effect=FileNotFoundError("private-test.dcm"))
    monkeypatch.setattr(clinic.subprocess, "Popen", launch)
    with pytest.raises(clinic.ClinicImportError, match="DentalSegmentator") as caught:
        clinic._run_segmentator("test", tmp_path, None)
    assert "" not in launch.call_args.kwargs["env"]["PYTHONPATH"].split(os.pathsep)
    assert "private-test" not in str(caught.value) and caught.value.__suppress_context__


def test_child_utf8_overrides_parent_without_modifying_caller(tmp_path):
    env = dict(os.environ, PYTHONUTF8="0", LANG="C", LC_ALL="C", IVN_TEST="preserved")
    cmd = [sys.executable, "-c", "import os, sys; print(sys.flags.utf8_mode, os.environ['IVN_TEST'])"]
    for proc in (test_py39._run(cmd, env=env, capture_output=True), run_all_checks._default_runner(cmd, tmp_path, env)):
        assert proc.returncode == 0 and proc.stdout.strip() == "1 preserved"
    assert env["PYTHONUTF8"] == "0"


def test_all_updated_launchers_declare_utf8():
    files = [ROOT / "ivn" / "seg_runner.py",
             ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "clinic_case_import.py"]
    files.extend(ROOT / "scripts" / (name + ".py") for name in (
        "build_demo_video", "collect_logs", "make_snapshot", "run_all_checks", "run_demo", "test_py39",
        "workstation_check"))
    assert not [f for path in files for f in check_windows_readiness.scan_file(path) if f.rule == "SUBPROCESS_UTF8"]

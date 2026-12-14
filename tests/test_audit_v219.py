"""AUDIT-V219: independent cross-audit counterexample probes for team/V2-19 (f0f0bcf)."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import struct
import subprocess
import sys
from concurrent.futures import Future
from copy import copy
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from ivn.mesh_io import STL_RESEARCH_LABEL
from ivn.seg_runner import SegmentationCancelled
from scripts import check_windows_readiness
from tests.test_audit_a1121_22 import _pending_preview, session as a11_session  # noqa: F401
from tests.test_audit_v214 import _bare_s7_panel

ROOT = Path(__file__).resolve().parents[1]
SLICER_ROOT = ROOT / "slicer" / "ImplantVN"
PROBES = (
    "slicer_session_check.py",
    "slicer_implant_edit_check.py",
    "slicer_real_sample_check.py",
)


@pytest.fixture(autouse=True)
def _slicer_path(monkeypatch):
    monkeypatch.syspath_prepend(str(SLICER_ROOT))


def _make_package(tmp_path: Path):
    from ImplantVNLib.logic.chairside_export import validate_package
    from ImplantVNLib.logic.guide_export_step import GuideOptions

    pdf = tmp_path / "draft.pdf"
    pdf.write_bytes(b"%PDF-1.7\n%%EOF")
    header = (STL_RESEARCH_LABEL + " ESTIMATED").encode("ascii")
    (tmp_path / "guide.stl").write_bytes(struct.pack("<80sI50x", header, 1))
    md = {
        "label": STL_RESEARCH_LABEL,
        "status": "ESTIMATED",
        "review_status": "draft",
        "approval_implied": False,
        "requires_doctor_confirmation": True,
        "preview_only": False,
        "insertion": {"passed": True},
        "frame": "CBCT_LPS",
        "units": "mm",
        "triangles_written": 1,
        "guide_curve": {"source": "explicit"},
        "guide_parameters": {"spacing_mm": 0.23, "offset_mm": 0.2},
        "decimation": {"requested_fraction": 0.975, "achieved_fraction": 0.975},
        "hugging": {"rms_gap_mm": 0.01, "initial_rms_gap_mm": 0.04},
        "hugging_parameters": {"target_gap_mm": 0.2, "reach_mm": 0.205},
    }

    def run(*, decimate: bool = True, hugging: bool = True):
        (tmp_path / "metadata.json").write_text(json.dumps(md), encoding="utf-8")
        validate_package(tmp_path, pdf, 0.23, options=GuideOptions(decimate=decimate, hugging=hugging))

    run()
    return md, run


# ---------------------------------------------------------------------------
# 1. AUDIT_V214 P2-1: validate_package strictness
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_dec", [
    True,
    False,
    [],
    "0.975",
    None,
    {},
    {"requested_fraction": 0.95},
    {"requested_fraction": 0.9750000001},
    {"requested_fraction": 0.9749999999},
    {"requested_fraction": 1.0},
    {"requested_fraction": "0.975"},
    {"requested_fraction": True},
    {"achieved_fraction": 0.975},
])
def test_validate_package_rejects_bad_decimation_fraction_or_type(tmp_path, bad_dec):
    md, run = _make_package(tmp_path)
    md["decimation"] = bad_dec
    with pytest.raises(ValueError):
        run(decimate=True, hugging=True)


@pytest.mark.parametrize("offset_mm", [0.0, 0.2, 0.4])
@pytest.mark.parametrize("drift", [1e-6, -1e-6])
def test_validate_package_rejects_reach_1e6_drift_and_accepts_1e12(tmp_path, offset_mm, drift):
    md, run = _make_package(tmp_path)
    md["guide_parameters"]["offset_mm"] = offset_mm
    md["hugging_parameters"]["target_gap_mm"] = offset_mm
    md["hugging_parameters"]["reach_mm"] = offset_mm + 0.005 + 1e-12
    run(decimate=True, hugging=True)

    md["hugging_parameters"]["reach_mm"] = offset_mm + 0.005 + drift
    with pytest.raises(ValueError):
        run(decimate=True, hugging=True)


@pytest.mark.parametrize("field,bad_val", [
    ("hugging", True),
    ("hugging", False),
    ("hugging", ["rms_gap_mm"]),
    ("hugging", "ok"),
    ("hugging", None),
    ("hugging", {"rms_gap_mm": 0.01}),
    ("hugging", {"initial_rms_gap_mm": 0.04}),
    ("hugging", {"rms_gap_mm": float("nan"), "initial_rms_gap_mm": 0.04}),
    ("hugging", {"rms_gap_mm": float("inf"), "initial_rms_gap_mm": 0.04}),
    ("hugging", {"rms_gap_mm": -1e-6, "initial_rms_gap_mm": 0.04}),
    ("hugging", {"rms_gap_mm": True, "initial_rms_gap_mm": 0.04}),
    ("hugging", {"rms_gap_mm": 0.01, "initial_rms_gap_mm": "0.04"}),
    ("hugging_parameters", None),
    ("hugging_parameters", []),
    ("hugging_parameters", {"target_gap_mm": 0.2}),
    ("hugging_parameters", {"reach_mm": 0.205}),
    ("hugging_parameters", {"target_gap_mm": 0.201, "reach_mm": 0.205}),
    ("approval_implied", True),
    ("review_status", "approved"),
    ("requires_doctor_confirmation", False),
])
def test_validate_package_rejects_bad_hugging_rms_and_approval_deviations(tmp_path, field, bad_val):
    md, run = _make_package(tmp_path)
    md[field] = bad_val
    with pytest.raises(ValueError):
        run(decimate=True, hugging=True)


def test_validate_package_rejects_unexpected_postprocess_when_options_off(tmp_path):
    md, run = _make_package(tmp_path)
    with pytest.raises(ValueError):
        run(decimate=False, hugging=True)

    md["decimation"] = {}
    with pytest.raises(ValueError):
        run(decimate=True, hugging=False)

    md["hugging"] = False
    del md["hugging_parameters"]
    run(decimate=False, hugging=False)


# ---------------------------------------------------------------------------
# 2. AUDIT_V214 P2-2/P2-3 & geometry-only preview compatibility fix
# ---------------------------------------------------------------------------
def test_case_switch_detects_reference_change_even_when_id_reused(monkeypatch):
    from ImplantVNLib.ui import guide_export_panel

    monkeypatch.setattr(guide_export_panel, "id", lambda _obj: 0xDEADBEEF, raising=False)
    panel = _bare_s7_panel()
    first_bundle = panel.session.demo_bundle
    panel.decimate_check.click()
    panel.hugging_check.click()
    panel.margins[0].setValue(0.3)
    panel.advanced.collapsed = False
    panel.refresh()
    assert panel._option_bundle is first_bundle
    assert panel.decimate_check.checked and panel.hugging_check.checked

    # Same-bundle refresh keeps user options intact.
    panel.refresh()
    assert panel.decimate_check.checked and panel.hugging_check.checked

    # New bundle object with colliding id() must still trigger _reset_case_options().
    second_bundle = copy(first_bundle)
    panel.session.demo_bundle = second_bundle
    panel.refresh()
    assert panel._option_bundle is second_bundle
    assert not panel.decimate_check.checked
    assert not panel.hugging_check.checked
    assert panel.margins[0].value == 0.0
    assert panel.advanced.collapsed is True


def test_preview_and_start_package_disable_place_mode_first(monkeypatch):
    from ImplantVNLib.ui import guide_export_panel

    monkeypatch.setitem(sys.modules, "qt", NS())
    panel = _bare_s7_panel()

    events = []
    panel._place.setPlaceModeEnabled = Mock(side_effect=lambda flag: events.append(("place", flag)))

    def fail_preview_key():
        events.append(("preview_key", None))
        return None

    panel._preview_key = fail_preview_key
    panel._on_preview()
    assert events[:2] == [("place", False), ("preview_key", None)]

    events.clear()

    def fail_require_export(session, actor):
        events.append(("require_export", actor))
        raise RuntimeError("gate blocked")

    monkeypatch.setattr(guide_export_panel, "require_export", fail_require_export)
    with pytest.raises(RuntimeError, match="gate blocked"):
        panel.start_package("tester")
    assert events[:2] == [("place", False), ("require_export", "tester")]


def test_geometry_only_preview_preserved_only_when_v208_options_off(a11_session, monkeypatch):
    from ImplantVNLib.logic import prosthetic_step

    # Case A: V2-08 options OFF (real panel with decimate/hugging off, AND bare panel without attributes)
    for use_full_panel in (False, True):
        if use_full_panel:
            panel = _bare_s7_panel()
            panel._preview_key = panel._export_key
            panel._preview_inputs = panel._preview_key()
            panel._preview_future = Future()
            panel._preview_future.set_result(NS(guide=NS(body=NS(vertices=[], faces=[]))))
            monkeypatch.setattr(prosthetic_step, "publish_mesh", Mock())
        else:
            panel = _pending_preview(a11_session, monkeypatch)

        panel._finish_preview()
        prosthetic_step.publish_mesh.assert_called_once()
        assert panel.preview_node is not None and panel.last_preview is not None
        status_text = panel.status.text if isinstance(panel.status.text, str) else panel.status.setText.call_args.args[0]
        assert "Không dựng được máng" not in status_text

    # Case B: Either decimate or hugging ON -> missing metadata MUST still fail closed.
    for opt in ("decimate_check", "hugging_check"):
        panel = _bare_s7_panel()
        getattr(panel, opt).click()
        panel._preview_key = panel._export_key
        panel._preview_inputs = panel._preview_key()
        panel._preview_future = Future()
        panel._preview_future.set_result(NS(guide=NS(body=NS(vertices=[], faces=[]))))
        publish = Mock()
        monkeypatch.setattr(prosthetic_step, "publish_mesh", publish)
        panel._finish_preview()
        publish.assert_not_called()
        assert panel.preview_node is None and panel.last_preview is None
        assert "Thiếu thông tin xử lý" in panel.status.text


# ---------------------------------------------------------------------------
# 3. AUDIT_V215 P2-1/P2-2: PYTHONPATH isolation & bounded non-PHI stderr drain
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("parent_pp", ["", os.pathsep, f"{os.pathsep}/tmp/alpha{os.pathsep}{os.pathsep}/tmp/beta{os.pathsep}", None])
def test_clinic_child_pythonpath_has_no_empty_entries_and_keeps_parent_env(tmp_path, monkeypatch, parent_pp):
    from ImplantVNLib.logic import clinic_case_import as clinic, real_segmentation

    monkeypatch.setenv("SLICER_HOME", str(tmp_path))
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv("LANG", "C")
    monkeypatch.setenv("LC_ALL", "C")
    if parent_pp is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", parent_pp)
    monkeypatch.setattr(real_segmentation, "_segmentator_paths", lambda _h: {})

    captured_env = {}

    class _DoneProc:
        returncode = 0
        stderr = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        captured_env.update(kwargs["env"])
        return _DoneProc()

    monkeypatch.setattr(clinic.subprocess, "Popen", fake_popen)
    clinic._run_segmentator("case1", tmp_path, None)

    parts = captured_env["PYTHONPATH"].split(os.pathsep)
    assert "" not in parts
    assert parts[:2] == [str(ROOT), str(SLICER_ROOT)]
    assert captured_env["PYTHONUTF8"] == "1"
    assert os.environ.get("PYTHONPATH") == parent_pp
    assert os.environ["PYTHONUTF8"] == "0"
    assert os.environ["LANG"] == "C" and os.environ["LC_ALL"] == "C"


@pytest.mark.parametrize("split_marker,expected_reason", [
    (b"CUDA out of memory", "OOM"),
    (b"bad_alloc", "OOM"),
    (b"ModuleNotFoundError", "thư viện"),
    (b"DLL load failed", "thư viện"),
    (b"unclassified_failure", "Kiểm tra môi trường"),
])
def test_clinic_child_drains_over_1mib_stderr_in_4kib_chunks_without_phi_leak(
    tmp_path, monkeypatch, capfd, split_marker, expected_reason
):
    from ImplantVNLib.logic import clinic_case_import as clinic, real_segmentation

    monkeypatch.setenv("SLICER_HOME", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", f"{os.pathsep}{tmp_path}{os.pathsep}")
    monkeypatch.setattr(real_segmentation, "_segmentator_paths", lambda _h: {})

    read_sizes = []
    real_popen = subprocess.Popen
    fake_phi = "Nguyen_Van_A_patient_secret_2026.dcm"

    def launch(cmd, **kwargs):
        # Straddle the 4096-byte boundary with the diagnostic marker, then emit >1.2 MiB of PHI + non-UTF8 bytes.
        payload = (
            b"A" * 4092
            + split_marker
            + f" {fake_phi} /secret/phi/dir ".encode("ascii")
            + b"\xff\xfe"
        )
        code = (
            "import sys; "
            f"sys.stderr.buffer.write({payload[:4092 + len(split_marker)]!r}); "
            f"sys.stderr.buffer.write(({fake_phi!r}.encode('ascii') + b' \\xff\\xfe') * 32768); "
            "sys.exit(23)"
        )
        proc = real_popen([sys.executable, "-c", code], **kwargs)
        orig_stderr = proc.stderr

        class _BoundedReadTracker:
            def read(self, size=-1):
                read_sizes.append(size)
                assert 0 < size <= 4096
                return orig_stderr.read(size)

            def __getattr__(self, name):
                return getattr(orig_stderr, name)

        proc.stderr = _BoundedReadTracker()
        return proc

    monkeypatch.setattr(clinic.subprocess, "Popen", launch)
    with pytest.raises(clinic.ClinicImportError) as exc_info:
        clinic._run_segmentator("clinic_phi_probe", tmp_path, None)

    msg = str(exc_info.value)
    out, err = capfd.readouterr()
    assert "23" in msg and expected_reason in msg
    assert fake_phi not in msg and fake_phi not in out and fake_phi not in err
    assert len(read_sizes) > 250  # >1 MiB drained in <=4 KiB chunks


def test_clinic_child_cancellation_does_not_deadlock_on_large_stderr(tmp_path, monkeypatch):
    from ImplantVNLib.logic import clinic_case_import as clinic, real_segmentation

    monkeypatch.setenv("SLICER_HOME", str(tmp_path))
    monkeypatch.setattr(real_segmentation, "_segmentator_paths", lambda _h: {})
    real_popen = subprocess.Popen
    cancelled = False

    def launch(cmd, **kwargs):
        stop_file = cmd[-1]
        code = (
            "import pathlib, sys, time; "
            f"stop = pathlib.Path({stop_file!r}); "
            "sys.stderr.buffer.write(b'patient_phi.dcm ' * 70000); sys.stderr.buffer.flush(); "
            "t0 = time.monotonic(); "
            "\nwhile not stop.exists() and time.monotonic() - t0 < 5.0:\n    time.sleep(0.02)\n"
            "sys.exit(0)"
        )
        return real_popen([sys.executable, "-c", code], **kwargs)

    def poll_cancel():
        nonlocal cancelled
        if not cancelled:
            cancelled = True
            return True
        return True

    monkeypatch.setattr(clinic.subprocess, "Popen", launch)
    with pytest.raises(SegmentationCancelled):
        clinic._run_segmentator("cancel_probe", tmp_path, poll_cancel)


# ---------------------------------------------------------------------------
# 4. AUDIT_V218 P2-1/P2-2: readiness <=1 finding & exact dual labels + 99/99 AST
# ---------------------------------------------------------------------------
def test_windows_readiness_has_at_most_one_advisory_finding_only_in_wp_gate(capsys):
    rc = check_windows_readiness.main(["--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["files"] >= 200
    findings = report["findings"]
    assert len(findings) <= 1
    if findings:
        assert findings[0]["file"] == "scripts/check_wp_gate.py"
        assert findings[0]["rule"] == "SUBPROCESS_UTF8"
    assert report["counts"].get("HARDCODED_PATH", 0) == 0
    assert report["counts"].get("POSIX_FORK", 0) == 0
    assert report["counts"].get("POSIX_SIGNAL", 0) == 0
    assert report["counts"].get("SCAN_ERROR", 0) == 0


def test_slicer_scripts_preserve_all_99_assertions_vs_base():
    def _counts(src: str) -> tuple[int, int, int, int]:
        tree = ast.parse(src)
        a = sum(isinstance(n, ast.Assert) for n in ast.walk(tree))
        r = sum(isinstance(n, ast.Raise) for n in ast.walk(tree))
        nd = sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "need"
                 for n in ast.walk(tree))
        return a, r, nd, a + r + nd

    expected_totals = {
        "slicer_session_check.py": (1, 2, 39, 42),
        "slicer_implant_edit_check.py": (0, 2, 40, 42),
        "slicer_real_sample_check.py": (0, 15, 0, 15),
    }
    total = 0
    for name, exp in expected_totals.items():
        base_src = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"b3a5f13:scripts/{name}"],
            text=True,
            encoding="utf-8",
        )
        head_src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert _counts(base_src) == exp
        assert _counts(head_src) == exp
        total += exp[3]
    assert total == 99


@pytest.mark.parametrize("label,should_accept", [
    ("N\u1ea1p ca \u0111\u00e3 ch\u1ecdn", True),
    ("N\u1ea1p ca m\u1eabu \u0111\u00e3 ch\u1ecdn", True),
    ("N\u1ea1p ca", False),
    ("N\u1ea1p ca kh\u00e1c", False),
])
def test_slicer_real_sample_accepts_only_exact_two_load_labels(monkeypatch, label, should_accept):
    spec = importlib.util.spec_from_file_location("_audit_v219_real", ROOT / "scripts" / "slicer_real_sample_check.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _Btn:
        def __init__(self, text, enabled=True):
            self.text, self.enabled, self.checked = text, enabled, False

        def click(self):
            pass

        def setChecked(self, v):
            self.checked = bool(v)

    class _Combo:
        def __init__(self, keys):
            self._keys = keys
            self.currentIndex = 0

        def findData(self, k):
            return self._keys.index(k) if k in self._keys else -1

        def setCurrentIndex(self, i):
            self.currentIndex = i

    class _Gate:
        def missing_requirements(self, _step):
            return []

    class _Session:
        workflow_mode = "demo"
        demo_bundle = NS(case_key="real_lower")
        gate = _Gate()

        def step_available(self, _step):
            return True

    shell = NS(
        chairside=NS(advanced=_Btn("Nang cao")),
        session=_Session(),
        _demo_case_combo=_Combo(["real_lower", "real_upper"]),
        _load_btn=_Btn(label, enabled=True),
        _status_label=NS(text=""),
        _demo_warning_label=NS(text="NG\u01af\u1edcI TH\u1eacT"),
        _step_buttons={i: _Btn(f"{i}.") for i in range(1, 10)},
        set_workflow_mode=lambda m: setattr(_Session, "workflow_mode", m),
        _require_actor=lambda: "BAC-SI-TAI-MAY",
    )

    class _StopAfterLabelCheck(RuntimeError):
        pass

    shell._load_btn.click = Mock(side_effect=_StopAfterLabelCheck("label accepted"))

    fake_slicer = ModuleType("slicer")
    fake_slicer.app = NS(processEvents=lambda: None)
    fake_slicer.modules = NS(
        implantvn=NS(createNewWidgetRepresentation=lambda: NS(self=lambda: NS(shell_view=shell)))
    )
    fake_slicer.util = NS(getNodesByClass=lambda _cls: [])
    fake_qt = ModuleType("qt")
    fake_qt.QPushButton = _Btn

    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(ROOT / "outputs"))
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    expected_exc = _StopAfterLabelCheck if should_accept else AssertionError
    with pytest.raises(expected_exc):
        mod.main()

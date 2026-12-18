"""V2-55: DIBIX Studio Qt shell chrome, centralized branding, BatBadBut/symlink hardening, and Windows smoke bundle."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import gc
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))

from ImplantVNLib.branding import BrandConfig, DEFAULT_BRAND, get_brand  # noqa: E402
from ImplantVNLib.logic import real_segmentation as seg  # noqa: E402
from ImplantVNLib.logic.real_sample import RealSampleError, _sha256  # noqa: E402
from ImplantVNLib.ui import main_shell  # noqa: E402
from ImplantVNLib.ui import studio_chrome as chrome  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn import seg_runner  # noqa: E402
from scripts import launch_implantvn_chairside as chairside_launcher  # noqa: E402
from scripts import windows_smoke_bundle as smoke_bundle  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight fake Qt runtime for headless chrome tests (no Slicer required)
# ---------------------------------------------------------------------------
class _FakeSignal:
    def __init__(self) -> None:
        self._callbacks = []

    def connect(self, fn) -> None:
        self._callbacks.append(fn)

    def disconnect(self, fn) -> None:
        self._callbacks = [cb for cb in self._callbacks if cb is not fn and cb != fn]

    def emit(self, *args) -> None:
        for fn in list(self._callbacks):
            fn(*args)


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self._text = text
        self._object_name = ""
        self._tooltip = ""
        self._stylesheet = ""
        self._window_title = ""
        self._visible = True
        self._enabled = True
        self._checkable = False
        self._checked = False
        self._height = None
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()

    @property
    def text(self) -> str:
        return self._text

    @property
    def checked(self) -> bool:
        return self._checked

    @property
    def visible(self) -> bool:
        return self._visible

    @property
    def enabled(self) -> bool:
        return self._enabled

    def setText(self, text: str) -> None:
        self._text = str(text)

    def setObjectName(self, name: str) -> None:
        self._object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self._tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self._stylesheet = str(qss)

    def setWindowTitle(self, title: str) -> None:
        self._window_title = str(title)

    def setVisible(self, vis: bool) -> None:
        self._visible = bool(vis)

    def setEnabled(self, en: bool) -> None:
        self._enabled = bool(en)

    def setWordWrap(self, _flag: bool) -> None:
        pass

    def setFixedHeight(self, height: int) -> None:
        self._height = int(height)

    def setCheckable(self, flag: bool) -> None:
        self._checkable = bool(flag)

    def setChecked(self, flag: bool) -> None:
        new_val = bool(flag)
        if new_val != self._checked:
            self._checked = new_val
            self.toggled.emit(new_val)

    def click(self) -> None:
        if self._checkable:
            self.setChecked(not self._checked)
        self.clicked.emit(self._checked)


class _FakeLayout:
    def __init__(self, _parent=None) -> None:
        self.widgets = []

    def setContentsMargins(self, *_args) -> None:
        pass

    def setSpacing(self, _val: int) -> None:
        pass

    def addWidget(self, w, *_args) -> None:
        self.widgets.append(w)

    def addLayout(self, _layout) -> None:
        pass

    def addStretch(self, _stretch: int = 1) -> None:
        pass


def _fake_qt():
    return SimpleNamespace(
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )


def _fake_slicer():
    return SimpleNamespace(
        vtkMRMLLayoutNode=SimpleNamespace(
            SlicerLayoutFourUpView=3,
            SlicerLayoutOneUp3DView=4,
            SlicerLayoutConventionalView=2,
        )
    )


def _make_volume() -> Volume:
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] *= 0.5
    return Volume(
        data=np.ones((4, 4, 4), dtype=np.float32),
        affine=aff,
        spacing=(0.5, 0.5, 0.5),
        series_uid="SYNTH-V255-SERIES",
        provenance={"synthetic": True},
    )


# ---------------------------------------------------------------------------
# 1. Centralized branding (DITHABI / DIBIX Studio)
# ---------------------------------------------------------------------------
def test_brand_config_defaults_immutability_and_single_source() -> None:
    brand = get_brand()
    assert brand is DEFAULT_BRAND
    assert brand.publisher == "DITHABI"
    assert brand.studio_name == "DIBIX Studio"
    assert brand.implant_module == "DIBIX Implant"
    assert brand.ortho_module == "DIBIX Ortho"
    assert brand.guide_module == "DIBIX Guide"
    assert brand.cad_module == "DIBIX CAD"
    assert brand.ai_module == "DIBIX AI"
    assert brand.window_title == "DIBIX Studio — Implant"
    assert brand.tagline == "Digital Dentistry Suite"
    assert brand.internal_engine == "ImplantVN"
    assert brand.topbar_title == "DIBIX Studio · Implant"
    assert "DITHABI" in brand.research_badge_vi and "ESTIMATED" in brand.research_badge_vi
    assert chairside_launcher.TITLE == brand.window_title
    assert chairside_launcher.BRAND is brand
    with pytest.raises(FrozenInstanceError):
        brand.studio_name = "Other"  # type: ignore[misc]

    custom = BrandConfig(publisher="ACME", studio_name="ACME Dental", window_title="ACME Dental — Implant")
    assert custom.topbar_title == "ACME Dental · Implant"
    assert custom.window_title_for("Chưa mở ca") == "ACME Dental — Implant"
    assert custom.window_title_for("real_lower · Hàm dưới") == "ACME Dental — Implant · real_lower · Hàm dưới"


# ---------------------------------------------------------------------------
# 2. Level-A Branded Qt Shell Chrome (pure Python + fake Qt)
# ---------------------------------------------------------------------------
def test_studio_qss_dark_slate_has_no_important_and_keeps_contrast() -> None:
    qss = chrome.build_studio_qss(DEFAULT_BRAND)
    assert "!important" not in qss
    assert "#0f172a" in qss and "#1e293b" in qss and "#f1f5f9" in qss
    for selector in (
        "QWidget#DibixStudioWindow",
        "QFrame#DibixStudioTopBar",
        "QLabel#dibixResearchBadge",
        "QFrame#DibixWelcomeBanner",
        "QFrame#DibixStudioFooter",
        "QWidget#ImplantVNPanelRoot",
    ):
        assert selector in qss


def test_format_case_status_is_strictly_phi_safe() -> None:
    assert chrome.format_case_status(None) == "Chưa mở ca"
    assert chrome.format_case_status(SimpleNamespace(demo_bundle=None)) == "Chưa mở ca"

    lower = SimpleNamespace(
        demo_bundle=SimpleNamespace(case_key="real_lower", case_id="PRIVATE_NAME_1", pathway="mandible"),
        is_clinic_case=lambda: False,
    )
    assert chrome.format_case_status(lower) == "real_lower · Hàm dưới"
    assert "PRIVATE_NAME_1" not in chrome.format_case_status(lower)

    upper = SimpleNamespace(
        demo_bundle=SimpleNamespace(case_key="real_upper", case_id="PRIVATE_NAME_2", pathway="maxilla"),
        is_clinic_case=lambda: False,
    )
    assert chrome.format_case_status(upper) == "real_upper · Hàm trên"

    clinic = SimpleNamespace(
        demo_bundle=SimpleNamespace(
            case_key="NGUYEN_VAN_A_1980",
            case_id="CLINIC-PATIENT-SECRET-99",
            pathway="mandible",
            is_clinic=True,
        ),
        is_clinic_case=lambda: True,
    )
    clinic_label = chrome.format_case_status(clinic)
    assert clinic_label == "Ca phòng khám · Hàm dưới"
    assert "NGUYEN" not in clinic_label and "SECRET" not in clinic_label

    unknown = SimpleNamespace(
        demo_bundle=SimpleNamespace(case_key="PATIENT_X", case_id="PATIENT_Y", pathway="unknown"),
        is_clinic_case=lambda: False,
    )
    assert chrome.format_case_status(unknown) == "Ca phòng khám"


def test_apply_slicer_layout_switches_all_three_presets_safely() -> None:
    slicer_mod = _fake_slicer()
    applied_ids = []
    manager = SimpleNamespace(setLayout=applied_ids.append)

    assert chrome.apply_slicer_layout(manager, "FourUp", slicer_mod) is True
    assert chrome.apply_slicer_layout(manager, "OneUp3D", slicer_mod) is True
    assert chrome.apply_slicer_layout(manager, "Conventional", slicer_mod) is True
    assert applied_ids == [3, 4, 2]

    assert chrome.apply_slicer_layout(None, "FourUp", slicer_mod) is False
    assert chrome.apply_slicer_layout(manager, "FourUp", None) is False
    broken = SimpleNamespace(setLayout=Mock(side_effect=RuntimeError("disposed")))
    assert chrome.apply_slicer_layout(broken, "OneUp3D", slicer_mod) is False
    with pytest.raises(ValueError, match="Unknown studio layout preset"):
        chrome.apply_slicer_layout(manager, "InvalidLayout", slicer_mod)


def test_studio_chrome_wires_topbar_welcome_layout_mode_and_auto_hides_welcome() -> None:
    fake_qt = _fake_qt()
    fake_slicer = _fake_slicer()
    layouts = []
    events = []

    listeners = []
    session = SimpleNamespace(demo_bundle=None, is_clinic_case=lambda: False)
    advanced_btn = _FakeWidget("Nâng cao")
    advanced_btn.setCheckable(True)

    def open_case(key: str) -> None:
        events.append(("open_case", key))
        session.demo_bundle = SimpleNamespace(case_key=key, pathway="mandible")
        for cb in list(listeners):
            cb()

    def open_clinic() -> None:
        events.append(("open_clinic",))
        session.demo_bundle = SimpleNamespace(case_key="SECRET_PHI", pathway="maxilla", is_clinic=True)
        session.is_clinic_case = lambda: True
        for cb in list(listeners):
            cb()

    combo = SimpleNamespace(findData=lambda k: 0 if k in ("real_lower", "real_upper") else -1)
    shell = SimpleNamespace(
        session=session,
        chairside=SimpleNamespace(advanced=advanced_btn, _change_case=lambda: events.append(("change_case",))),
        open_case=open_case,
        open_clinic_case=open_clinic,
        _demo_case_combo=combo,
        add_refresh_listener=listeners.append,
        remove_refresh_listener=lambda cb: listeners.remove(cb) if cb in listeners else None,
    )
    win = _FakeWidget()
    manager = SimpleNamespace(setLayout=layouts.append)

    ctrl = chrome.StudioChrome(win, shell, manager, fake_slicer, brand=DEFAULT_BRAND, qt_module=fake_qt)
    state0 = ctrl.sync()
    assert state0.show_welcome is True
    assert ctrl.welcome.widget.visible is True
    assert ctrl.topbar.case_status_label.text == "Chưa mở ca"
    assert ctrl.topbar.research_badge.text == DEFAULT_BRAND.research_badge_vi
    assert win._window_title == "DIBIX Studio — Implant"
    assert "#0f172a" in win._stylesheet

    # 1-click layout switching
    ctrl.topbar.layout_buttons["OneUp3D"].click()
    assert layouts == [4] and ctrl.active_layout_key == "OneUp3D"
    assert ctrl.topbar.layout_buttons["OneUp3D"].checked is True
    assert ctrl.topbar.layout_buttons["FourUp"].checked is False
    ctrl.topbar.layout_buttons["Conventional"].click()
    assert layouts == [4, 2] and ctrl.active_layout_key == "Conventional"

    # Bidirectional 4-step <-> 9-step mode sync
    ctrl.topbar.mode_toggle_btn.click()
    assert advanced_btn.checked is True
    assert "9 bước" in ctrl.topbar.mode_toggle_btn.text
    advanced_btn.setChecked(False)
    assert ctrl.topbar.mode_toggle_btn.checked is False
    assert "4 bước" in ctrl.topbar.mode_toggle_btn.text

    # Case switch button triggers chairside._change_case
    ctrl.topbar.case_btn.click()
    assert ("change_case",) in events

    # Opening a case from WelcomeBanner immediately hides WelcomeBanner
    ctrl.welcome.open_lower_btn.click()
    assert ("open_case", "real_lower") in events
    assert ctrl.welcome.widget.visible is False
    assert ctrl.topbar.case_status_label.text == "real_lower · Hàm dưới"
    assert win._window_title == "DIBIX Studio — Implant · real_lower · Hàm dưới"

    # Clinic case never leaks PHI into topbar or window title
    ctrl.welcome.open_clinic_btn.click()
    assert ctrl.topbar.case_status_label.text == "Ca phòng khám · Hàm trên"
    assert "SECRET_PHI" not in win._window_title
    assert ctrl.welcome.widget.visible is False

    # Dispose unregisters refresh listener and toggled signal cleanly
    ctrl.dispose()
    assert ctrl._sync_cb not in listeners
    assert len(advanced_btn.toggled._callbacks) == 0


def test_studio_chrome_dispose_releases_real_main_shell_listeners_and_gc() -> None:
    """AUDIT-V255 P2-1: real ImplantVNShellView listener registry must not retain disposed StudioChrome."""
    fake_qt = _fake_qt()
    fake_slicer = _fake_slicer()

    view = object.__new__(main_shell.ImplantVNShellView)
    view._refresh_listeners = []
    view.session = SimpleNamespace(demo_bundle=None, is_clinic_case=lambda: False)
    advanced_btn = _FakeWidget("Nâng cao")
    advanced_btn.setCheckable(True)
    view.chairside = SimpleNamespace(advanced=advanced_btn, _change_case=lambda: None)
    view._demo_case_combo = SimpleNamespace(findData=lambda _k: 0)

    refs = []
    for _ in range(3):
        win = _FakeWidget()
        manager = SimpleNamespace(setLayout=lambda _lid: None)
        ctrl = chrome.StudioChrome(win, view, manager, fake_slicer, brand=DEFAULT_BRAND, qt_module=fake_qt)
        refs.append(weakref.ref(ctrl))
        assert len(view._refresh_listeners) == 1
        assert len(advanced_btn.toggled._callbacks) == 1
        ctrl.sync()
        ctrl.dispose()
        # Idempotent second dispose
        ctrl.dispose()
        assert len(view._refresh_listeners) == 0
        assert len(advanced_btn.toggled._callbacks) == 0
        del ctrl, win, manager

    gc.collect()
    assert all(ref() is None for ref in refs)
    assert view._refresh_listeners == []
    assert advanced_btn.toggled._callbacks == []


# ---------------------------------------------------------------------------
# 3A. AUDIT-V251 P2-2: Parent symlink & Windows NTFS junction hardening
# ---------------------------------------------------------------------------
@pytest.fixture
def seg_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("IVN_NNUNET_PREDICT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    root = tmp_path / "Phòng khám Hà Nội"
    (root / "nnUNet_results" / seg.SEG_DATASET).mkdir(parents=True)
    return root


def _make_launcher(folder: Path, ext: str = ".exe", *, executable: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("nnUNetv2_predict" + ext)
    path.write_bytes(b"stub")
    path.chmod(0o755 if executable else 0o644)
    return path


def _symlink_or_skip(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows user lacks symlink privilege")
        raise


@pytest.mark.parametrize("platform,subdir,ext", [
    ("win32", "Scripts", ".exe"),
    ("nt", "Scripts", ".cmd"),
    ("darwin", "bin", ""),
    ("linux", "bin", ""),
])
def test_parent_directory_symlinks_rejected_in_venv_path_and_override(
    seg_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    subdir: str,
    ext: str,
) -> None:
    attacker_dir = tmp_path / "attacker_real_dir"
    _make_launcher(attacker_dir, ext, executable=True)

    # 1. Symlinked venv/Scripts or venv/bin -> attacker_real_dir
    linked_subdir = seg_home / "venv" / subdir
    _symlink_or_skip(linked_subdir, attacker_dir)
    with pytest.raises(seg.SegmentationUnavailable):
        seg._segmentator_paths(seg_home, platform=platform)

    # 2. Symlinked parent directory via PATH (shutil.which)
    linked_parent = tmp_path / "linked_parent_dir"
    _symlink_or_skip(linked_parent, attacker_dir)
    candidate = linked_parent / ("nnUNetv2_predict" + ext)
    monkeypatch.setattr(seg.shutil, "which", Mock(return_value=str(candidate)))
    with pytest.raises(seg.SegmentationUnavailable):
        seg._segmentator_paths(seg_home, platform=platform)

    # 3. Symlinked ancestor (grandparent) via IVN_NNUNET_PREDICT
    nested_real = tmp_path / "deep_real" / "sub"
    _make_launcher(nested_real, ext, executable=True)
    linked_grandparent = tmp_path / "linked_grandparent"
    _symlink_or_skip(linked_grandparent, tmp_path / "deep_real")
    nested_candidate = linked_grandparent / "sub" / ("nnUNetv2_predict" + ext)
    monkeypatch.setenv("IVN_NNUNET_PREDICT", str(nested_candidate))
    with pytest.raises(seg.SegmentationUnavailable, match="IVN_NNUNET_PREDICT"):
        seg._segmentator_paths(seg_home, platform=platform)


def test_windows_ntfs_junction_reparse_tag_is_rejected_fail_closed(
    seg_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = _make_launcher(seg_home / "venv" / "Scripts", ".exe")
    venv_dir = seg_home / "venv"
    orig_lstat = Path.lstat

    def fake_lstat(self: Path):
        real_st = orig_lstat(self)
        if self == venv_dir:
            return SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=real_st.st_ino,
                st_dev=real_st.st_dev,
                st_nlink=real_st.st_nlink,
                st_size=real_st.st_size,
                st_file_attributes=0x410,
                st_reparse_tag=seg._IO_REPARSE_TAG_MOUNT_POINT,
            )
        return real_st

    monkeypatch.setattr(Path, "lstat", fake_lstat)
    assert seg._has_symlink_in_chain(exe) is True
    with pytest.raises(seg.SegmentationUnavailable):
        seg._segmentator_paths(seg_home, platform="win32")


@pytest.mark.parametrize("bad_token", ["&", "^", "%", "!", "(", ")", "'", "(())"])
@pytest.mark.parametrize("ext", [".cmd", ".bat"])
def test_real_segmentation_rejects_cmd_bat_launcher_with_win32_legal_metachars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_token: str,
    ext: str,
) -> None:
    """Only creates Win32-legal folder names on disk (AUDIT-V255 P1-1 & P1-3)."""
    monkeypatch.delenv("IVN_NNUNET_PREDICT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    home = tmp_path / f"Clinic{bad_token}Lab"
    (home / "nnUNet_results" / seg.SEG_DATASET).mkdir(parents=True)
    bad_batch = _make_launcher(home / "venv" / "Scripts", ext)
    assert seg._usable_predictor(bad_batch, windows=True) is False
    with pytest.raises(seg.SegmentationUnavailable):
        seg._segmentator_paths(home, platform="win32")
    # Native .exe in the same directory remains unaffected (does not go through cmd.exe)
    good_exe = _make_launcher(home / "venv" / "Scripts", ".exe")
    assert seg._usable_predictor(good_exe, windows=True) is True
    assert seg._segmentator_paths(home, platform="win32")["exe"] == good_exe


@pytest.mark.parametrize("bad_char", ["|", "<", ">", '"', "\r", "\n", "\x00"])
@pytest.mark.parametrize("ext", [".cmd", ".bat"])
def test_real_segmentation_rejects_win32_reserved_metachars_without_ntfs_mkdir(
    monkeypatch: pytest.MonkeyPatch,
    bad_char: str,
    ext: str,
) -> None:
    """Test characters illegal in Win32 NTFS filenames via pure path stubs (no illegal mkdir)."""
    monkeypatch.setattr(seg, "_has_symlink_in_chain", lambda _p: False)
    fake_path = SimpleNamespace(
        stem="nnUNetv2_predict",
        suffix=ext,
        name="nnUNetv2_predict" + ext,
        is_file=lambda: True,
        __str__=lambda self=None: f"C:\\Clinic{bad_char}Lab\\venv\\Scripts\\nnUNetv2_predict{ext}",
    )
    assert seg._usable_predictor(fake_path, windows=True) is False  # type: ignore[arg-type]


@pytest.mark.parametrize("weird_ext", [".cMd.", ".bat ", ".Bat. ", ".exe ", ".exe."])
def test_real_segmentation_rejects_trailing_dot_or_space_extensions(
    monkeypatch: pytest.MonkeyPatch,
    weird_ext: str,
) -> None:
    monkeypatch.setattr(seg, "_has_symlink_in_chain", lambda _p: False)
    fake_path = SimpleNamespace(
        stem="nnUNetv2_predict",
        suffix=weird_ext,
        name="nnUNetv2_predict" + weird_ext,
        is_file=lambda: True,
        __str__=lambda self=None: f"C:\\Clinic\\venv\\Scripts\\nnUNetv2_predict{weird_ext}",
    )
    assert seg._usable_predictor(fake_path, windows=True) is False  # type: ignore[arg-type]


def test_corrupt_seg_meta_json_raises_real_sample_error_without_path_leak(tmp_path: Path) -> None:
    secret_dir = tmp_path / "SECRET_CLINIC_DIR_991"
    secret_dir.mkdir()
    meta = {"case_id": "synthetic", "case_key": "real_lower", "info": {"dims_kji": [1, 1, 1]}}
    (secret_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (secret_dir / "arrays.npz").write_bytes(b"synthetic")
    np.savez(secret_dir / "seg.npz", mask__mandible=np.ones((1, 1, 1), dtype=bool))
    for bad_bytes in (b"{corrupt json", b"", b"\xff\xfe\x00"):
        (secret_dir / "seg_meta.json").write_bytes(bad_bytes)
        hashes = {n: _sha256(secret_dir / n) for n in ("meta.json", "arrays.npz", "seg.npz", "seg_meta.json")}
        (secret_dir / "manifest.json").write_text(json.dumps({"sha256": hashes}), encoding="utf-8")
        with pytest.raises(RealSampleError, match="seg_meta.json") as exc_info:
            seg.load_segmentation(secret_dir)
        assert str(secret_dir) not in str(exc_info.value)
        assert "SECRET_CLINIC_DIR_991" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3B. AUDIT-V251 P2-1 + AUDIT-V255 P1-1: CVE-2024-24576 (BatBadBut) in ivn/seg_runner.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("char", ["&", "|", "<", ">", "^", "%", "!", "(", ")", '"', "'", "\r", "\n", "\x00"])
@pytest.mark.parametrize("ext", [".cmd", ".bat", ".CMD", ".Bat"])
def test_validate_windows_batch_command_blocks_all_batbadbut_metachars(char: str, ext: str) -> None:
    safe_exe = f"C:\\Clinic\\venv\\Scripts\\nnUNetv2_predict{ext}"
    cmd = [safe_exe, "-i", f"C:\\Temp\\PATIENT_SECRET{char}calc", "-o", "C:\\Temp\\out"]
    with pytest.raises(seg_runner.SegmentationError, match="CVE-2024-24576") as exc_info:
        seg_runner.validate_windows_batch_command(cmd, platform_name="win32")
    assert "PATIENT_SECRET" not in str(exc_info.value)

    # Also rejected when the metacharacter is in the batch executable path itself
    bad_exe_cmd = [f"C:\\Clinic{char}Lab\\nnUNetv2_predict{ext}", "-i", "C:\\in", "-o", "C:\\out"]
    with pytest.raises(seg_runner.SegmentationError, match="CVE-2024-24576"):
        seg_runner.validate_windows_batch_command(bad_exe_cmd, platform_name="nt")


@pytest.mark.parametrize("weird_ext", [".cMd.", ".bat ", ".Bat. ", ".CMD.."])
@pytest.mark.parametrize("platform_name", ["win32", "nt"])
def test_abnormal_trailing_batch_extensions_rejected_even_with_clean_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    weird_ext: str,
    platform_name: str,
) -> None:
    """AUDIT-V255 P1-1: trailing dot/space batch extensions fail closed in build_command and runner."""
    cfg = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
        executable_path=PureWindowsPath(f"C:\\Clinic\\venv\\Scripts\\nnUNetv2_predict{weird_ext}"),
    )
    with pytest.raises(seg_runner.SegmentationError, match="trailing dots or spaces"):
        seg_runner.build_command(
            cfg,
            PureWindowsPath(r"C:\Clinic\in"),
            PureWindowsPath(r"C:\Clinic\out"),
            "cpu",
            platform_name=platform_name,
        )

    spy_run = Mock(side_effect=AssertionError("subprocess.run must never be called on abnormal batch ext"))
    monkeypatch.setattr(seg_runner.subprocess, "run", spy_run)
    monkeypatch.setattr(seg_runner.sys, "platform", platform_name)
    with pytest.raises(seg_runner.SegmentationError, match="trailing dots or spaces"):
        seg_runner._run_subprocess_backend(_make_volume(), "cpu", cfg)
    spy_run.assert_not_called()


@pytest.mark.parametrize("token", ["&", "|", "<", ">", "^", "%", "!", "(", ")", "(())", '"', "'", "\r", "\n"])
def test_build_command_and_subprocess_runner_block_batbadbut_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    token: str,
) -> None:
    cfg = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
        executable_path=PureWindowsPath(r"C:\Clinic Tools\venv\Scripts\nnUNetv2_predict.cmd"),
        extra_args=(f"--tag=ok{token}evil",),
    )
    with pytest.raises(seg_runner.SegmentationError, match="CVE-2024-24576"):
        seg_runner.build_command(
            cfg,
            PureWindowsPath(r"C:\Clinic Data\in"),
            PureWindowsPath(r"C:\Clinic Data\out"),
            "cpu",
            platform_name="win32",
        )

    # Subprocess backend MUST fail closed before subprocess.run is ever invoked
    spy_run = Mock(side_effect=AssertionError("subprocess.run must never be called on unsafe batch args"))
    monkeypatch.setattr(seg_runner.subprocess, "run", spy_run)
    monkeypatch.setattr(seg_runner.sys, "platform", "win32")
    vol = _make_volume()
    with pytest.raises(seg_runner.SegmentationError, match="CVE-2024-24576"):
        seg_runner._run_subprocess_backend(vol, "cpu", cfg)
    spy_run.assert_not_called()


def test_clean_windows_batch_and_native_exe_and_posix_remain_allowed(tmp_path: Path) -> None:
    # Clean .cmd with spaces & Unicode (no cmd.exe control chars) is allowed on Windows
    cfg_cmd = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
        executable_path=PureWindowsPath(r"C:\Phòng khám Hà Nội\venv\Scripts\nnUNetv2_predict.cmd"),
    )
    built = seg_runner.build_command(
        cfg_cmd,
        PureWindowsPath(r"C:\Phòng khám\input"),
        PureWindowsPath(r"C:\Phòng khám\output"),
        "cpu",
        platform_name="win32",
    )
    assert built[0].endswith(".cmd")

    # Native .exe is unaffected even with '&' or '(x86)' in a path (CreateProcessW does not spawn cmd.exe)
    cfg_exe = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
        executable_path=PureWindowsPath(r"C:\Program Files (x86)\Clinic&Lab\venv\Scripts\nnUNetv2_predict.exe"),
    )
    built_exe = seg_runner.build_command(
        cfg_exe,
        PureWindowsPath(r"C:\Clinic&Lab\in"),
        PureWindowsPath(r"C:\Clinic&Lab\out"),
        "cpu",
        platform_name="win32",
    )
    assert built_exe[0].endswith(".exe")

    # POSIX does not treat .cmd as cmd.exe batch
    seg_runner.validate_windows_batch_command(["/opt/tool.cmd", "a&b(c)"], platform_name="darwin")


# ---------------------------------------------------------------------------
# 4. 1-click Windows workstation smoke bundle (scripts/windows_smoke_bundle.py)
# ---------------------------------------------------------------------------
def test_windows_smoke_bundle_json_and_text_redacts_paths_and_phi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "PATIENT_PRIVATE_7788"
    fake_slicer = tmp_path / secret / "Slicer.exe"
    fake_slicer.parent.mkdir(parents=True)
    fake_slicer.write_bytes(b"exe")

    monkeypatch.setenv("PYTHONUTF8", "1")
    flags_copy = SimpleNamespace(
        **{k: getattr(sys.flags, k) for k in dir(sys.flags) if not k.startswith("_") and not callable(getattr(sys.flags, k))}
    )
    flags_copy.utf8_mode = 1
    monkeypatch.setattr(smoke_bundle.sys, "flags", flags_copy)
    monkeypatch.setattr(smoke_bundle.launcher, "find_slicer", lambda **kw: fake_slicer)
    monkeypatch.setattr(smoke_bundle.importlib.util, "find_spec", lambda name: object() if name == "pytest" else None)

    def fake_run(cmd, **kwargs):
        assert kwargs["env"]["PYTHONUTF8"] == "1"
        joined = " ".join(str(c) for c in cmd)
        if "clinic_preflight.py" in joined:
            payload = {
                "ok": True,
                "offline_ready": True,
                "runtime_ok": True,
                "utf8_ok": True,
                "slicer_found": True,
                "bundle_dir_found": True,
                "dental_segmentator": False,
                "local_predictor": True,
                "slicer_version": "5.8.1",
                "device": "cuda",
                "nvidia_visible": True,
                "platform": "Windows",
                "disk_free_gib": 120.5,
                "bundles": {"real_lower": "ready", "real_upper": "ready"},
                "leaked_field": secret,
            }
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr=secret)
        if "check_portability.py" in joined:
            return SimpleNamespace(returncode=0, stdout=json.dumps({"count": 0, "violations": []}), stderr=secret)
        if "check_windows_readiness.py" in joined:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"files": 260, "counts": {}, "findings": []}),
                stderr=secret,
            )
        if "-m pytest" in joined:
            return SimpleNamespace(returncode=0, stdout=f"42 passed in 1.2s {secret}", stderr=secret)
        if "--headless-smoke" in joined:
            return SimpleNamespace(
                returncode=0,
                stdout=f"{secret}\nChairside startup OK real_lower demo\nChairside scene closed OK\n",
                stderr=secret,
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(smoke_bundle.subprocess, "run", fake_run)
    monkeypatch.setattr(smoke_bundle.launcher, "run_tree", fake_run)  # Wave19: tree-kill runner

    # JSON mode with --with-slicer-smoke
    rc = smoke_bundle.main(["--json", "--with-slicer-smoke", "--case", "real_lower"])
    assert rc == 0
    out = capsys.readouterr()
    assert secret not in out.out + out.err
    report = json.loads(out.out)
    assert report["brand"] == "DIBIX Studio"
    assert report["publisher"] == "DITHABI"
    assert report["overall_ok"] is True
    assert report["checks"]["environment"]["status"] == "PASS"
    assert report["checks"]["environment"]["slicer_exe_name"] == "Slicer.exe"
    assert report["checks"]["clinic_preflight"]["status"] == "PASS"
    assert report["checks"]["clinic_preflight"]["nvidia_visible"] is True
    assert "leaked_field" not in report["checks"]["clinic_preflight"]
    assert report["checks"]["static_gates"]["portability_violations"] == 0
    assert report["checks"]["static_gates"]["windows_readiness_findings"] == 0
    assert report["checks"]["windows_pytest_smoke"]["passed"] == 42
    assert report["checks"]["slicer_studio_smoke"]["status"] == "PASS"
    assert report["checks"]["slicer_studio_smoke"]["startup_ok"] is True
    assert report["checks"]["slicer_studio_smoke"]["scene_closed_ok"] is True

    # Text table mode without --with-slicer-smoke
    rc_txt = smoke_bundle.main([])
    assert rc_txt == 0
    txt = capsys.readouterr()
    assert secret not in txt.out + txt.err
    assert "DIBIX Studio (DITHABI)" in txt.out
    assert "OVERALL: PASS" in txt.out
    assert "[SKIP] slicer_studio_smoke" in txt.out


def test_windows_smoke_bundle_handles_missing_pytest_and_failures(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PYTHONUTF8", "1")
    monkeypatch.setattr(smoke_bundle.launcher, "find_slicer", lambda **kw: None)
    monkeypatch.setattr(smoke_bundle.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(
        smoke_bundle.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr=""),
    )

    rc = smoke_bundle.main(["--json", "--skip-preflight"])
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["overall_ok"] is False
    assert report["checks"]["environment"]["status"] == "FAIL"
    assert report["checks"]["clinic_preflight"]["status"] == "SKIP"
    assert report["checks"]["static_gates"]["status"] == "FAIL"
    assert report["checks"]["windows_pytest_smoke"]["status"] == "SKIP"
    assert report["checks"]["windows_pytest_smoke"]["pytest_available"] is False


def test_windows_smoke_bundle_standalone_without_pythonpath_or_site(tmp_path: Path) -> None:
    """AUDIT-V255 P1-2: must run purely on stdlib without PYTHONPATH/numpy and never leak paths."""
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "windows_smoke_bundle.py"
    clean_env = {
        k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "SystemRoot", "WINDIR")
    }
    clean_env["PYTHONUTF8"] = "1"

    # 1. python -S --help (no site, no numpy, no PYTHONPATH)
    help_proc = subprocess.run(
        [sys.executable, "-S", str(script), "--help"],
        cwd=str(repo_root),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert help_proc.returncode == 0
    assert str(repo_root) not in help_proc.stderr
    assert "windows_smoke_bundle.py" in help_proc.stdout

    # 2. Clean env JSON run (no PYTHONPATH, -S disables site/venv packages)
    json_proc = subprocess.run(
        [sys.executable, "-S", str(script), "--json", "--skip-pytest", "--skip-preflight"],
        cwd=str(repo_root),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert json_proc.stderr == ""
    assert str(repo_root) not in json_proc.stdout + json_proc.stderr
    payload = json.loads(json_proc.stdout)
    assert payload["brand"] == "DIBIX Studio"
    assert payload["checks"]["static_gates"]["status"] == "PASS"
    assert payload["checks"]["static_gates"]["portability_violations"] == 0
    assert payload["checks"]["static_gates"]["windows_readiness_findings"] == 0

    # 3. Orphaned copy outside repo fails with fixed stderr and ZERO path/traceback leakage
    orphan_dir = tmp_path / "SECRET_ORPHAN_PATH_882"
    orphan_dir.mkdir()
    orphan_script = orphan_dir / "windows_smoke_bundle.py"
    orphan_script.write_text(script.read_text(encoding="utf-8"), encoding="utf-8")
    bad_proc = subprocess.run(
        [sys.executable, "-S", str(orphan_script), "--help"],
        cwd=str(orphan_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert bad_proc.returncode == 1
    assert "SECRET_ORPHAN_PATH_882" not in bad_proc.stdout + bad_proc.stderr
    assert "Traceback" not in bad_proc.stderr
    assert "Smoke bundle startup failed" in bad_proc.stderr

"""V2-51: clinic nnU-Net discovery, Slicer child environment and cache validation."""
from __future__ import annotations

import io
import json
import ntpath
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))

from ImplantVNLib.logic import clinic_case_import as clinic, real_segmentation as seg  # noqa: E402
from ImplantVNLib.logic.real_sample import RealSampleError, _sha256  # noqa: E402


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("IVN_NNUNET_PREDICT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    root = tmp_path / "Phòng khám Hà Nội"
    (root / "nnUNet_results" / seg.SEG_DATASET).mkdir(parents=True)
    return root


def _launcher(folder, ext="", *, executable=False):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("nnUNetv2_predict" + ext)
    path.write_bytes(b"test launcher")
    path.chmod(0o755 if executable else 0o644)
    return path


@pytest.mark.parametrize("platform,first", [("win32", 0), ("nt", 1), ("win32", 2), ("nt", 3)])
def test_windows_venv_precedence(home, monkeypatch, platform, first):
    order = [("Scripts", ".exe"), ("Scripts", ".cmd"), ("Scripts", ".bat"), ("bin", ".exe")]
    candidates = [_launcher(home / "venv" / folder, ext) for folder, ext in order[first:]]
    _launcher(home / "venv" / "bin", executable=True)
    monkeypatch.setattr(seg.shutil, "which", Mock(side_effect=AssertionError("venv takes priority")))
    assert seg._segmentator_paths(home, platform=platform) == {
        "exe": candidates[0], "results": home / "nnUNet_results",
    }


def test_windows_missing_launcher_fails_closed_in_vietnamese(home):
    _launcher(home / "venv" / "Scripts", ".ps1")
    (home / "venv" / "Scripts" / "nnUNetv2_predict.exe").mkdir()
    with pytest.raises(seg.SegmentationUnavailable, match=r"Chưa cài nnU-Net.*nnUNetv2_predict\.exe.*Windows"):
        seg._segmentator_paths(home, platform="win32")


def test_nul_in_home_never_reaches_path_search(home, monkeypatch):
    which = Mock()
    monkeypatch.setattr(seg.shutil, "which", which)
    with pytest.raises(seg.SegmentationUnavailable, match="không hợp lệ"):
        seg._segmentator_paths(Path(str(home) + "\x00junk"), platform="win32")
    which.assert_not_called()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_posix_prefers_executable_in_bin(home, monkeypatch, platform):
    local = _launcher(home / "venv" / "bin", executable=True)
    _launcher(home / "venv" / "Scripts", ".exe", executable=True)
    alternative = _launcher(home / "other", executable=True)
    monkeypatch.setenv("PATH", str(alternative.parent))
    assert seg._segmentator_paths(home, platform=platform)["exe"] == local
    if os.name != "nt":
        local.chmod(0o644)
        assert seg._segmentator_paths(home, platform=platform)["exe"] == alternative
        alternative.chmod(0o644)
        with pytest.raises(seg.SegmentationUnavailable, match="nnUNetv2_predict"):
            seg._segmentator_paths(home, platform=platform)


@pytest.mark.parametrize("ext", [".EXE", ".Cmd", ".BAT", ".com", ".exe.txt", ""])
def test_windows_path_result_is_checked(home, monkeypatch, ext):
    found = _launcher(home / "ngoài venv", ext)
    which = Mock(return_value=str(found))
    monkeypatch.setattr(seg.shutil, "which", which)
    if ext in (".EXE", ".Cmd", ".BAT"):
        assert seg._segmentator_paths(home, platform="win32")["exe"] == found
    else:
        with pytest.raises(seg.SegmentationUnavailable):
            seg._segmentator_paths(home, platform="win32")
    which.assert_called_once_with("nnUNetv2_predict")


@pytest.mark.parametrize("platform,ext", [("nt", ".exe"), ("linux", "")])
def test_explicit_override_wins_but_does_not_bypass_weights(home, tmp_path, monkeypatch, platform, ext):
    _launcher(home / "venv" / ("Scripts" if ext else "bin"), ext, executable=True)
    override = _launcher(home / "Bản riêng", ext, executable=True)
    monkeypatch.setenv("IVN_NNUNET_PREDICT", str(override))
    assert seg._segmentator_paths(home, platform=platform)["exe"] == override
    with pytest.raises(seg.SegmentationUnavailable, match="weights"):
        seg._segmentator_paths(tmp_path, platform=platform)


def test_invalid_override_never_falls_back_to_local_launcher(home, monkeypatch):
    exe = _launcher(home / "venv" / "Scripts", ".exe")
    bad = _launcher(home / "other", ".txt")
    unrelated = home / "other.exe"
    unrelated.write_bytes(b"unrelated")
    for value in ("", " ", exe.name, str(exe.parent), str(bad), str(unrelated), str(exe) + "\x00", str(home / exe.name)):
        # A real OS environment cannot contain NUL, inject it only in the reader.
        monkeypatch.setattr(seg, "os", SimpleNamespace(environ={"IVN_NNUNET_PREDICT": value}))
        with pytest.raises(seg.SegmentationUnavailable, match="IVN_NNUNET_PREDICT"):
            seg._segmentator_paths(home, platform="win32")


def test_symlink_rejected_in_venv_path_and_override(home, monkeypatch):
    target = _launcher(home / "external", ".exe")
    link = home / "venv" / "Scripts" / target.name
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(target)
    except OSError as exc:
        if os.name == "nt" and exc.winerror == 1314:
            pytest.skip("Windows user lacks symlink privilege")
        raise
    monkeypatch.setattr(seg.shutil, "which", Mock(return_value=str(link)))
    with pytest.raises(seg.SegmentationUnavailable):
        seg._segmentator_paths(home, platform="nt")
    monkeypatch.setenv("IVN_NNUNET_PREDICT", str(link))
    with pytest.raises(seg.SegmentationUnavailable, match="IVN_NNUNET_PREDICT"):
        seg._segmentator_paths(home, platform="nt")


def test_windows_clinic_preflight_preserves_unicode_and_child_paths(home, monkeypatch):
    _launcher(home / "venv" / "Scripts", ".exe")
    monkeypatch.setattr(seg, "sys", SimpleNamespace(platform="win32"))
    env = {"SLICER_HOME": str(home), "PYTHONPATH": r"C:\Thư viện;D:\Python Slicer"}
    monkeypatch.setattr(clinic, "os", SimpleNamespace(name="nt", pathsep=ntpath.pathsep, environ=env))
    monkeypatch.setattr(clinic, "_find_repo_root", lambda: home)
    child = MagicMock(returncode=0, stderr=io.BytesIO())
    child.__enter__.return_value = child
    child.poll.return_value = 0
    launch = Mock(return_value=child)
    monkeypatch.setattr(clinic.subprocess, "Popen", launch)
    clinic._run_segmentator("synthetic", home, None)
    argv = launch.call_args.args[0]
    assert argv[0] == str(home / "bin" / "python-real.exe")
    assert argv[4] == str(home)
    child_env = launch.call_args.kwargs["env"]
    assert child_env["PYTHONUTF8"] == "1"
    assert child_env["PYTHONPATH"] == ";".join([str(home), str(home / "slicer" / "ImplantVN"), env["PYTHONPATH"]])


@pytest.mark.parametrize("bad_meta", [{"review_status": "draft_ai", "model_version": "v1\x00x"}, [], None, "v1"])
def test_cache_metadata_fails_closed_before_legacy_or_bound_load(tmp_path, bad_meta):
    with pytest.raises(RealSampleError, match="model_version"):
        seg._legacy_cache(tmp_path, bad_meta)

    # The hashes and masks are valid, so a NUL in the bound metadata is the only fault.
    meta = {"case_id": "synthetic", "case_key": "real_lower", "info": {"dims_kji": [1, 1, 1]}}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path / "arrays.npz").write_bytes(b"synthetic")
    np.savez(tmp_path / "seg.npz", mask__mandible=np.ones((1, 1, 1), dtype=bool))
    hashes = {name: _sha256(tmp_path / name) for name in ("meta.json", "arrays.npz", "seg.npz")}
    manifest = {"sha256": hashes, "seg_input_sha256": "synthetic"}
    if isinstance(bad_meta, dict):
        bad_meta = dict(bad_meta, **seg._identity(tmp_path, manifest),
                        mask_sha256=hashes["seg.npz"], input_sha256="synthetic")
    (tmp_path / "seg_meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    hashes["seg_meta.json"] = _sha256(tmp_path / "seg_meta.json")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    expected_match = "model_version" if isinstance(bad_meta, dict) else "JSON object"
    with pytest.raises(RealSampleError, match=expected_match):
        seg.load_segmentation(tmp_path)

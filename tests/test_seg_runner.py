"""Unit tests for ivn.seg_runner (A2-02) — 100% synthetic/mock, zero Slicer or network calls."""
from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import gzip
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import struct
import subprocess
import time
from typing import Any, Callable

import numpy as np
import pytest

from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap, assert_affine_matches
from ivn import seg_runner
from ivn.seg_runner import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_MODEL_VERSION,
    DENTAL_SEGMENTATOR_LABELS,
    ISLAND_FILTER_EXCLUDED_LABELS,
    REVIEW_STATUS_DRAFT_AI,
    SegRunnerConfig,
    SegmentationError,
    SegmentationResult,
    build_command,
    build_subprocess_env,
    compute_volume_hash,
    resolve_device,
    run_segmentation,
)


# ---------------------------------------------------------------------------
# Helpers & synthetic fixtures
# ---------------------------------------------------------------------------
def _make_synthetic_volume(
    shape: tuple[int, int, int] = (6, 8, 10),
    spacing: tuple[float, float, float] = (0.4, 0.4, 0.5),
    origin: tuple[float, float, float] = (-20.0, -30.0, 10.0),
    rotated_deg: float = 0.0,
    dtype: Any = np.float32,
) -> Volume:
    nk, nj, ni = shape
    sx, sy, sz = spacing
    rng = np.random.default_rng(42)
    data = rng.normal(loc=500.0, scale=150.0, size=(nk, nj, ni)).astype(dtype)

    affine = np.eye(4, dtype=np.float64)
    affine[:3, 0] = np.array([sx, 0.0, 0.0])
    affine[:3, 1] = np.array([0.0, sy, 0.0])
    affine[:3, 2] = np.array([0.0, 0.0, sz])
    if rotated_deg != 0.0:
        th = math.radians(rotated_deg)
        rz = np.array(
            [
                [math.cos(th), -math.sin(th), 0.0],
                [math.sin(th), math.cos(th), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        affine[:3, :3] = rz @ affine[:3, :3]
    affine[:3, 3] = np.array(origin, dtype=np.float64)
    return Volume(
        data=data,
        affine=affine,
        spacing=spacing,
        series_uid="SYNTH-SERIES-A2-02",
        provenance={"synthetic": True},
    )


def _make_five_label_array(shape: tuple[int, int, int] = (6, 8, 10)) -> np.ndarray:
    raw = np.zeros(shape, dtype=np.int16)
    raw[0:2, 0:3, 0:4] = 1  # maxilla_upper_skull
    raw[2:4, 0:4, 0:5] = 2  # mandible
    raw[0:2, 4:7, 1:4] = 3  # upper_teeth
    raw[2:4, 4:7, 1:5] = 4  # lower_teeth
    raw[4:6, 2:5, 3:7] = 5  # mandibular_canal
    return raw


def _write_label_nifti_gz(
    raw_kji: np.ndarray,
    affine_lps: np.ndarray,
    out_path: Path,
    *,
    use_qform_only: bool = False,
) -> None:
    """Write an integer NIfTI-1 .nii.gz using LPS->RAS conversion via seg_runner helper."""
    affine_ras = seg_runner._ijk_lps_to_ras(affine_lps)
    nk, nj, ni = raw_kji.shape
    norms = np.linalg.norm(affine_ras[:3, :3], axis=0)
    rot = affine_ras[:3, :3] / norms
    qb, qc, qd = seg_runner._rotation_to_nifti_quaternion(rot)

    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, int(ni), int(nj), int(nk), 1, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, 2)   # DT_UINT8
    struct.pack_into("<h", hdr, 72, 8)   # bitpix
    struct.pack_into(
        "<8f",
        hdr,
        76,
        1.0,
        float(norms[0]),
        float(norms[1]),
        float(norms[2]),
        0.0,
        0.0,
        0.0,
        0.0,
    )
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<f", hdr, 112, 1.0)
    struct.pack_into("<f", hdr, 116, 0.0)
    hdr[123] = 2
    sform_code = 0 if use_qform_only else 1
    struct.pack_into("<hh", hdr, 252, 1, sform_code)
    struct.pack_into(
        "<6f",
        hdr,
        256,
        float(qb),
        float(qc),
        float(qd),
        float(affine_ras[0, 3]),
        float(affine_ras[1, 3]),
        float(affine_ras[2, 3]),
    )
    if not use_qform_only:
        struct.pack_into("<4f", hdr, 280, *(float(v) for v in affine_ras[0]))
        struct.pack_into("<4f", hdr, 296, *(float(v) for v in affine_ras[1]))
        struct.pack_into("<4f", hdr, 312, *(float(v) for v in affine_ras[2]))
    hdr[344:348] = b"n+1\x00"

    with gzip.open(out_path, "wb") as gz:
        gz.write(hdr)
        gz.write(np.ascontiguousarray(raw_kji, dtype=np.uint8).tobytes(order="C"))


# ---------------------------------------------------------------------------
# 1. Label schema & config validation
# ---------------------------------------------------------------------------
def test_dental_segmentator_label_schema() -> None:
    assert DENTAL_SEGMENTATOR_LABELS == {
        1: "maxilla_upper_skull",
        2: "mandible",
        3: "upper_teeth",
        4: "lower_teeth",
        5: "mandibular_canal",
    }
    assert "maxillary_sinus" not in DENTAL_SEGMENTATOR_LABELS.values()
    assert "sinus" not in DENTAL_SEGMENTATOR_LABELS.values()
    assert 5 in ISLAND_FILTER_EXCLUDED_LABELS


def test_config_validation_and_immutability(tmp_path: Path) -> None:
    cfg = SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version=DEFAULT_MODEL_VERSION,
    )
    assert cfg.cache_dir == tmp_path / "cache"
    assert cfg.timeout_seconds == 1800.0
    assert cfg.extra_args == ()
    with pytest.raises(FrozenInstanceError):
        cfg.device = "cpu"  # type: ignore[misc]

    # Invalid devices
    for bad_dev in ("", "gpu", "CUDA", "rocm", "tpu", None, 123):
        with pytest.raises(SegmentationError):
            SegRunnerConfig(
                device=bad_dev,  # type: ignore[arg-type]
                backend="nnunet_cli",
                cache_dir=tmp_path,
                model_version=DEFAULT_MODEL_VERSION,
            )

    # Invalid backend
    with pytest.raises(SegmentationError):
        SegRunnerConfig(
            device="cpu",
            backend="unknown_backend",
            cache_dir=tmp_path,
            model_version=DEFAULT_MODEL_VERSION,
        )

    # Invalid timeout_seconds
    for bad_timeout in (0.0, -5.0, float("nan"), float("inf"), True, "60"):
        with pytest.raises(SegmentationError):
            SegRunnerConfig(
                device="cpu",
                backend="nnunet_cli",
                cache_dir=tmp_path,
                model_version=DEFAULT_MODEL_VERSION,
                timeout_seconds=bad_timeout,  # type: ignore[arg-type]
            )

    # Invalid model_version / cache_dir / extra_args / step_size / folds
    with pytest.raises(SegmentationError):
        SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=tmp_path, model_version="   ")
    with pytest.raises(SegmentationError):
        SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir="", model_version="v1")  # type: ignore[arg-type]
    with pytest.raises(SegmentationError):
        SegRunnerConfig(
            device="cpu",
            backend="nnunet_cli",
            cache_dir=tmp_path,
            model_version="v1",
            extra_args=["--verbose"],  # type: ignore[arg-type]
        )
    with pytest.raises(SegmentationError):
        SegRunnerConfig(
            device="cpu",
            backend="nnunet_cli",
            cache_dir=tmp_path,
            model_version="v1",
            step_size=0.0,
        )
    with pytest.raises(SegmentationError):
        SegRunnerConfig(
            device="cpu",
            backend="nnunet_cli",
            cache_dir=tmp_path,
            model_version="v1",
            folds=(),
        )


def test_segmentation_result_blocks_approved_status() -> None:
    vol = _make_synthetic_volume()
    lm = LabelMap.from_volume(np.ones(vol.data.shape, dtype=bool), vol)
    with pytest.raises(SegmentationError, match="draft_ai"):
        SegmentationResult(
            labels={"mandible": lm},
            label_ids={2: "mandible"},
            model_version=DEFAULT_MODEL_VERSION,
            device_used="cpu",
            input_sha256="a" * 64,
            from_cache=False,
            runtime_seconds=0.1,
            metadata={"review_status": "approved"},
        )


# ---------------------------------------------------------------------------
# 2. Device resolution tests
# ---------------------------------------------------------------------------
def test_resolve_device_auto_and_explicit() -> None:
    # Auto prefers CUDA (Windows clinic workstation primary)
    assert resolve_device("auto", cuda_available=True, mps_available=False) == "cuda"
    assert resolve_device("auto", cuda_available=True, mps_available=True) == "cuda"
    # Auto falls back to CPU even when MPS is available unless opt-in
    assert resolve_device("auto", cuda_available=False, mps_available=True) == "cpu"
    assert resolve_device("auto", cuda_available=False, mps_available=False) == "cpu"
    # Opt-in MPS in auto
    assert resolve_device("auto", cuda_available=False, mps_available=True, allow_mps_auto=True) == "mps"
    # Explicit CPU always works
    assert resolve_device("cpu", cuda_available=False, mps_available=False) == "cpu"
    # Explicit CUDA succeeds when available, fails closed when unavailable
    assert resolve_device("cuda", cuda_available=True) == "cuda"
    with pytest.raises(SegmentationError, match="cuda"):
        resolve_device("cuda", cuda_available=False)
    # Explicit MPS succeeds when available, fails closed when unavailable
    assert resolve_device("mps", mps_available=True) == "mps"
    with pytest.raises(SegmentationError, match="mps"):
        resolve_device("mps", mps_available=False)
    # Callable probes work
    assert resolve_device("auto", cuda_available=lambda: True) == "cuda"
    assert resolve_device("auto", cuda_available=lambda: False) == "cpu"


def test_resolve_device_invalid_inputs_fail_closed() -> None:
    for bad in ("", "gpu", "CUDA", "metal", "xpu", None, 42):
        with pytest.raises(SegmentationError):
            resolve_device(bad)  # type: ignore[arg-type]

    with pytest.raises(SegmentationError):
        resolve_device("cuda", cuda_available=lambda: "yes")  # type: ignore[arg-type, return-value]

    def _boom() -> bool:
        raise RuntimeError("driver probe crashed")

    with pytest.raises(SegmentationError):
        resolve_device("cuda", cuda_available=_boom)


# ---------------------------------------------------------------------------
# 3. Command builder & subprocess env tests (Windows + macOS)
# ---------------------------------------------------------------------------
def test_build_command_nnunet_windows_and_darwin(tmp_path: Path) -> None:
    win_exe = PureWindowsPath("C:", "Program Files", "Slicer 5.10.0", "lib", "Python", "Scripts", "nnUNetv2_predict.exe")
    win_in = PureWindowsPath("D:", "work", "in dir")
    win_out = PureWindowsPath("D:", "work", "out dir")

    cfg_win = SegRunnerConfig(
        device="cuda",
        backend="nnunet_cli",
        cache_dir=tmp_path,
        model_version=DEFAULT_MODEL_VERSION,
        executable_path=win_exe,  # type: ignore[arg-type]
        extra_args=("--verbose",),
    )
    cmd_win = build_command(cfg_win, win_in, win_out, "cuda", platform_name="win32")
    assert isinstance(cmd_win, list)
    assert all(isinstance(tok, str) for tok in cmd_win)
    assert cmd_win[0] == str(win_exe)
    assert cmd_win[cmd_win.index("-i") + 1] == str(win_in)
    assert cmd_win[cmd_win.index("-o") + 1] == str(win_out)
    assert cmd_win[cmd_win.index("-device") + 1] == "cuda"
    assert cmd_win[cmd_win.index("-npp") + 1] == "1"
    assert cmd_win[cmd_win.index("-nps") + 1] == "1"
    assert "--disable_tta" in cmd_win
    assert cmd_win[-1] == "--verbose"

    # Default executable name on Windows vs macOS
    cfg_default = SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path,
        model_version=DEFAULT_MODEL_VERSION,
    )
    cmd_win_default = build_command(cfg_default, win_in, win_out, "cpu", platform_name="win32")
    assert cmd_win_default[0] == "nnUNetv2_predict.exe"
    assert cmd_win_default[cmd_win_default.index("-npp") + 1] == "1"

    # macOS darwin quirk from I009: -npp 0 -nps 0
    mac_in = PurePosixPath("/", "tmp", "ivn_in")
    mac_out = PurePosixPath("/", "tmp", "ivn_out")
    cmd_darwin = build_command(cfg_default, mac_in, mac_out, "cpu", platform_name="darwin")
    assert cmd_darwin[0] == "nnUNetv2_predict"
    assert cmd_darwin[cmd_darwin.index("-npp") + 1] == "0"
    assert cmd_darwin[cmd_darwin.index("-nps") + 1] == "0"
    assert cmd_darwin[cmd_darwin.index("-device") + 1] == "cpu"


def test_build_command_slicer_headless_windows_and_darwin(tmp_path: Path) -> None:
    win_slicer = PureWindowsPath("C:", "Program Files", "Slicer 5.10.0", "Slicer.exe")
    win_model = PureWindowsPath("C:", "Models", "DentalSegmentator")
    win_in = PureWindowsPath("D:", "tmp", "volume_0000.nii.gz")
    win_out = PureWindowsPath("D:", "tmp", "out")

    cfg_win = SegRunnerConfig(
        device="cuda",
        backend="slicer_headless",
        cache_dir=tmp_path,
        model_version=DEFAULT_MODEL_VERSION,
        executable_path=win_slicer,  # type: ignore[arg-type]
        model_dir=win_model,  # type: ignore[arg-type]
    )
    cmd_win = build_command(cfg_win, win_in, win_out, "cuda", platform_name="win32")
    assert cmd_win[0] == str(win_slicer)
    assert "--no-splash" in cmd_win
    assert "--no-main-window" in cmd_win
    assert "--python-script" in cmd_win
    assert cmd_win[cmd_win.index("-device") + 1] == "cuda"
    assert cmd_win[cmd_win.index("--model-dir") + 1] == str(win_model)
    assert cmd_win[cmd_win.index("--python-script") + 1].endswith("\\_run_dentalsegmentator.py")

    # macOS Slicer binary path
    mac_slicer = PurePosixPath("/", "opt", "slicer", "Slicer")
    mac_in = PurePosixPath("/", "tmp", "volume_0000.nii.gz")
    mac_out = PurePosixPath("/", "tmp", "out")
    cfg_mac = SegRunnerConfig(
        device="cpu",
        backend="slicer_headless",
        cache_dir=tmp_path,
        model_version=DEFAULT_MODEL_VERSION,
        executable_path=mac_slicer,  # type: ignore[arg-type]
    )
    cmd_mac = build_command(cfg_mac, mac_in, mac_out, "cpu", platform_name="darwin")
    assert cmd_mac[0] == str(mac_slicer)
    assert cmd_mac[cmd_mac.index("-device") + 1] == "cpu"
    assert cmd_mac[cmd_mac.index("--python-script") + 1].endswith("/_run_dentalsegmentator.py")

    # Reject unresolved "auto" device in build_command
    with pytest.raises(SegmentationError):
        build_command(cfg_mac, mac_in, mac_out, "auto", platform_name="darwin")


def test_build_subprocess_env_and_command_sanitization(tmp_path: Path) -> None:
    model_dir = tmp_path / "weights"
    cfg = SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version=DEFAULT_MODEL_VERSION,
        model_dir=model_dir,
    )
    env_cpu = build_subprocess_env(cfg, "cpu", base_env={"PATH": "x"})
    assert env_cpu["nnUNet_results"] == str(model_dir)
    assert env_cpu["nnUNet_raw"] == str(model_dir)
    assert env_cpu["nnUNet_preprocessed"] == str(model_dir)
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in env_cpu

    env_mps = build_subprocess_env(cfg, "mps", base_env={"PATH": "x"})
    assert env_mps["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"

    win_cmd = build_command(
        SegRunnerConfig(
            device="cuda",
            backend="nnunet_cli",
            cache_dir=tmp_path,
            model_version=DEFAULT_MODEL_VERSION,
            executable_path=PureWindowsPath("C:", "PatientSecretName", "nnUNetv2_predict.exe"),  # type: ignore[arg-type]
        ),
        PureWindowsPath("C:", "PatientSecretName", "in"),
        PureWindowsPath("C:", "PatientSecretName", "out"),
        "cuda",
        platform_name="win32",
    )
    sanitized = seg_runner._sanitize_command_for_metadata(win_cmd)
    assert sanitized[0] == "nnUNetv2_predict.exe"
    assert all("PatientSecretName" not in tok for tok in sanitized)
    assert sanitized[sanitized.index("-i") + 1] == "<input_path>"
    assert sanitized[sanitized.index("-o") + 1] == "<output_dir>"


# ---------------------------------------------------------------------------
# 4. End-to-end mock runner_fn & caching tests
# ---------------------------------------------------------------------------
def test_run_segmentation_mock_end_to_end_and_cache_hit(tmp_path: Path) -> None:
    vol = _make_synthetic_volume()
    raw_expected = _make_five_label_array(vol.data.shape)
    calls: list[str] = []

    def mock_runner(in_vol: Volume, device: str, cfg: SegRunnerConfig) -> np.ndarray:
        calls.append(device)
        assert in_vol is vol
        return raw_expected.copy()

    cfg = SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "seg_cache",
        model_version=DEFAULT_MODEL_VERSION,
    )

    res1 = run_segmentation(vol, cfg, runner_fn=mock_runner, cuda_available=False)
    assert res1.from_cache is False
    assert res1.device_used == "cpu"
    assert res1.model_version == DEFAULT_MODEL_VERSION
    assert len(calls) == 1
    assert set(res1.labels.keys()) == set(DENTAL_SEGMENTATOR_LABELS.values())
    assert len(res1.labels) == 5
    assert res1.label_ids == DENTAL_SEGMENTATOR_LABELS
    assert res1.metadata["review_status"] == REVIEW_STATUS_DRAFT_AI
    assert res1.metadata["review_status"] != "approved"
    assert res1.metadata["sinus_segmented"] is False
    assert any("sinus" in w.lower() for w in res1.metadata["warnings"])
    assert res1.metadata["island_filter_excluded_labels"] == [5]

    for lid, name in DENTAL_SEGMENTATOR_LABELS.items():
        lm = res1.labels[name]
        assert isinstance(lm, LabelMap)
        assert lm.shape == vol.data.shape
        assert_affine_matches(lm.affine, vol.affine, name=name)
        assert np.array_equal(lm.data, raw_expected == lid)

    # Verify cache files exist and JSON is UTF-8 valid
    npz_file = cfg.cache_dir / f"{res1.input_sha256}.npz"
    meta_file = cfg.cache_dir / f"{res1.input_sha256}.meta.json"
    assert npz_file.is_file()
    assert meta_file.is_file()
    meta_disk = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta_disk["review_status"] == "draft_ai"
    assert meta_disk["schema_version"] == CACHE_SCHEMA_VERSION

    # Second run must hit cache and NOT invoke mock_runner again
    res2 = run_segmentation(vol, cfg, runner_fn=mock_runner, cuda_available=False)
    assert res2.from_cache is True
    assert len(calls) == 1
    assert res2.input_sha256 == res1.input_sha256
    assert res2.metadata["review_status"] == "draft_ai"
    assert res2.metadata["loaded_from_cache"] is True
    for name in DENTAL_SEGMENTATOR_LABELS.values():
        assert np.array_equal(res2.labels[name].data, res1.labels[name].data)
        assert_affine_matches(res2.labels[name].affine, vol.affine, name=name)

    # Switching from CPU to CUDA on the identical volume + model_version shares semantic cache
    cfg_cuda = SegRunnerConfig(
        device="cuda",
        backend="nnunet_cli",
        cache_dir=cfg.cache_dir,
        model_version=DEFAULT_MODEL_VERSION,
    )
    res3 = run_segmentation(vol, cfg_cuda, runner_fn=mock_runner, cuda_available=True)
    assert res3.from_cache is True
    assert len(calls) == 1
    assert res3.metadata["cache_hit_device"] == "cuda"
    assert res3.metadata["review_status"] == "draft_ai"

    # Explicit CUDA still fails closed when unavailable even though cache exists
    with pytest.raises(SegmentationError, match="cuda"):
        run_segmentation(vol, cfg_cuda, runner_fn=mock_runner, cuda_available=False)


def test_run_segmentation_partial_fov_subset_labels(tmp_path: Path) -> None:
    vol = _make_synthetic_volume()
    raw = np.zeros(vol.data.shape, dtype=np.uint8)
    raw[1:4, 1:4, 1:4] = 2  # mandible
    raw[1:3, 4:6, 2:5] = 4  # lower_teeth
    raw[4:5, 2:5, 3:6] = 5  # mandibular_canal

    cfg = SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path,
        model_version=DEFAULT_MODEL_VERSION,
    )
    res = run_segmentation(vol, cfg, runner_fn=lambda v, d, c: raw)
    assert set(res.labels.keys()) == {"mandible", "lower_teeth", "mandibular_canal"}
    assert res.label_ids == {2: "mandible", 4: "lower_teeth", 5: "mandibular_canal"}
    assert set(res.metadata["missing_labels"]) == {"maxilla_upper_skull", "upper_teeth"}

    # Cache hit preserves partial subset cleanly
    res_hit = run_segmentation(vol, cfg, runner_fn=lambda v, d, c: (_ for _ in ()).throw(AssertionError("should not run")))
    assert res_hit.from_cache is True
    assert res_hit.label_ids == res.label_ids


# ---------------------------------------------------------------------------
# 5. Cache invalidation & hash determinism tests
# ---------------------------------------------------------------------------
def test_compute_volume_hash_determinism_and_invalidation(tmp_path: Path) -> None:
    vol = _make_synthetic_volume()
    h_base = compute_volume_hash(vol, model_version="DentalSegmentator@90e1ecc")
    assert len(h_base) == 64

    # Fortran-ordered copy with identical values & affine -> identical hash
    vol_fortran = Volume(
        data=np.asfortranarray(vol.data),
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid="OTHER-UID",
    )
    assert compute_volume_hash(vol_fortran, model_version="DentalSegmentator@90e1ecc") == h_base

    # Explicit device scoping in compute_volume_hash vs default device-agnostic
    h_cpu = compute_volume_hash(vol, model_version="DentalSegmentator@90e1ecc", device="cpu")
    h_cuda = compute_volume_hash(vol, model_version="DentalSegmentator@90e1ecc", device="cuda")
    assert h_cpu != h_cuda
    assert h_cpu != h_base

    # Modified voxel data invalidates hash & cache
    vol_mod_voxel = Volume(
        data=vol.data.copy(),
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid=vol.series_uid,
    )
    vol_mod_voxel.data[0, 0, 0] += 1.0
    assert compute_volume_hash(vol_mod_voxel, model_version="DentalSegmentator@90e1ecc") != h_base

    # Modified affine (0.5 voxel shift) invalidates hash & cache
    shifted_affine = vol.affine.copy()
    shifted_affine[0, 3] += 0.2
    vol_mod_affine = Volume(
        data=vol.data.copy(),
        affine=shifted_affine,
        spacing=vol.spacing,
        series_uid=vol.series_uid,
    )
    assert compute_volume_hash(vol_mod_affine, model_version="DentalSegmentator@90e1ecc") != h_base

    # Modified dtype invalidates hash
    vol_f64 = Volume(
        data=vol.data.astype(np.float64),
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid=vol.series_uid,
    )
    assert compute_volume_hash(vol_f64, model_version="DentalSegmentator@90e1ecc") != h_base

    # Modified model_version invalidates hash
    assert compute_volume_hash(vol, model_version="DentalSegmentator@v2") != h_base

    # Verify actual cache misses in run_segmentation
    call_count = 0
    raw = _make_five_label_array(vol.data.shape)

    def counter_runner(v: Volume, d: str, c: SegRunnerConfig) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return raw.copy()

    cfg_v1 = SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=tmp_path, model_version="v1")
    cfg_v2 = SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=tmp_path, model_version="v2")

    assert run_segmentation(vol, cfg_v1, runner_fn=counter_runner).from_cache is False
    assert run_segmentation(vol_mod_voxel, cfg_v1, runner_fn=counter_runner).from_cache is False
    assert run_segmentation(vol_mod_affine, cfg_v1, runner_fn=counter_runner).from_cache is False
    assert run_segmentation(vol, cfg_v2, runner_fn=counter_runner).from_cache is False
    assert call_count == 4


# ---------------------------------------------------------------------------
# 6. Fail-closed cache corruption & invalid runner/input tests
# ---------------------------------------------------------------------------
def test_corrupt_cache_and_mismatched_cached_affine_fail_closed(tmp_path: Path) -> None:
    vol = _make_synthetic_volume()
    raw = _make_five_label_array(vol.data.shape)
    cfg = SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version=DEFAULT_MODEL_VERSION,
    )
    res = run_segmentation(vol, cfg, runner_fn=lambda v, d, c: raw)
    npz_path = cfg.cache_dir / f"{res.input_sha256}.npz"
    meta_path = cfg.cache_dir / f"{res.input_sha256}.meta.json"
    orig_npz = npz_path.read_bytes()
    orig_meta = meta_path.read_text(encoding="utf-8")

    # 1. Corrupt .npz bytes
    npz_path.write_bytes(b"not-a-valid-npz-archive")
    with pytest.raises(SegmentationError, match="checksum|Corrupt"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: raw)

    # Restore & test corrupt .meta.json
    npz_path.write_bytes(orig_npz)
    meta_path.write_text("{invalid json", encoding="utf-8")
    with pytest.raises(SegmentationError, match="Corrupt"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: raw)

    # 2. Tampered review_status="approved" in cache metadata -> fail closed!
    meta_obj = json.loads(orig_meta)
    meta_obj["review_status"] = "approved"
    meta_path.write_text(json.dumps(meta_obj, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SegmentationError, match="draft_ai"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: raw)

    # 3. Validly re-hashed .npz containing a shifted affine -> caught by assert_affine_matches!
    bad_affine = vol.affine.copy()
    bad_affine[0, 3] += 0.25  # half-voxel drift
    with npz_path.open("wb") as fh:
        np.savez_compressed(fh, raw_labels=raw.astype(np.uint8), affine=bad_affine)
    tampered_meta = json.loads(orig_meta)
    tampered_meta["npz_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(tampered_meta, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SegmentationError, match="affine"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: raw)

    # 4. Partial cache (only .meta.json exists, .npz deleted) -> fail closed!
    npz_path.unlink()
    meta_path.write_text(orig_meta, encoding="utf-8")
    with pytest.raises(SegmentationError, match="Incomplete"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: raw)


def test_bad_runner_outputs_and_exceptions_fail_closed(tmp_path: Path) -> None:
    vol = _make_synthetic_volume()
    cfg = SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path,
        model_version=DEFAULT_MODEL_VERSION,
    )

    # Wrong shape
    with pytest.raises(SegmentationError, match="shape"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: np.ones((2, 2, 2), dtype=np.uint8))

    # Float dtype (must be integer)
    with pytest.raises(SegmentationError, match="integer"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: np.ones(vol.data.shape, dtype=np.float32))

    # Bool dtype (must be integer multi-label)
    with pytest.raises(SegmentationError, match="integer"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: np.ones(vol.data.shape, dtype=bool))

    # Unknown label ID (6 is not in DentalSegmentator)
    bad_ids = _make_five_label_array(vol.data.shape)
    bad_ids[0, 0, 0] = 6
    with pytest.raises(SegmentationError, match="unexpected label"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: bad_ids)

    # Negative label ID
    neg_ids = _make_five_label_array(vol.data.shape)
    neg_ids[0, 0, 0] = -1
    with pytest.raises(SegmentationError, match="unexpected label"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: neg_ids)

    # Empty all-zero segmentation
    with pytest.raises(SegmentationError, match="empty"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: np.zeros(vol.data.shape, dtype=np.uint8))

    # Runner returning mismatched affine tuple
    raw = _make_five_label_array(vol.data.shape)
    shifted = vol.affine.copy()
    shifted[2, 3] += 1.0
    with pytest.raises(SegmentationError, match="affine"):
        run_segmentation(vol, cfg, runner_fn=lambda v, d, c: (raw, shifted))

    # Runner raising arbitrary exception -> wrapped in SegmentationError
    def failing_runner(v: Volume, d: str, c: SegRunnerConfig) -> np.ndarray:
        raise RuntimeError("CUDA OOM")

    with pytest.raises(SegmentationError, match="CUDA OOM"):
        run_segmentation(vol, cfg, runner_fn=failing_runner)

    # Requested CUDA unavailable fails closed even before calling runner
    called = False

    def should_not_run(v: Volume, d: str, c: SegRunnerConfig) -> np.ndarray:
        nonlocal called
        called = True
        return raw

    cfg_cuda = SegRunnerConfig(
        device="cuda",
        backend="nnunet_cli",
        cache_dir=tmp_path,
        model_version=DEFAULT_MODEL_VERSION,
    )
    with pytest.raises(SegmentationError, match="cuda"):
        run_segmentation(vol, cfg_cuda, runner_fn=should_not_run, cuda_available=False)
    assert called is False


def test_invalid_volume_inputs_fail_closed(tmp_path: Path) -> None:
    cfg = SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path,
        model_version=DEFAULT_MODEL_VERSION,
    )
    raw = _make_five_label_array()

    # Non-Volume
    with pytest.raises(SegmentationError):
        run_segmentation(np.zeros((4, 4, 4)), cfg, runner_fn=lambda v, d, c: raw)  # type: ignore[arg-type]

    # Empty volume (zero dimension)
    empty_vol = Volume(
        data=np.zeros((0, 4, 4), dtype=np.float32),
        affine=np.eye(4),
        spacing=(1.0, 1.0, 1.0),
        series_uid="EMPTY",
    )
    with pytest.raises(SegmentationError):
        run_segmentation(empty_vol, cfg, runner_fn=lambda v, d, c: raw)

    # NaN in volume data
    nan_vol = _make_synthetic_volume()
    nan_vol.data[1, 1, 1] = np.nan
    with pytest.raises(SegmentationError, match="NaN|Inf"):
        run_segmentation(nan_vol, cfg, runner_fn=lambda v, d, c: raw)

    # Left-handed (reflection) affine
    lh_affine = np.diag([-0.5, 0.5, 0.5, 1.0])
    lh_vol = Volume(
        data=np.ones((4, 4, 4), dtype=np.float32),
        affine=lh_affine,
        spacing=(0.5, 0.5, 0.5),
        series_uid="LH",
    )
    with pytest.raises(SegmentationError, match="affine"):
        run_segmentation(lh_vol, cfg, runner_fn=lambda v, d, c: raw)


# ---------------------------------------------------------------------------
# 7. Subprocess backend tests (mocked subprocess.Popen, NIfTI-1 LPS<->RAS round-trip)
# ---------------------------------------------------------------------------
class _FakePopen:
    """Minimal Popen double compatible with _run_managed_subprocess."""

    def __init__(
        self,
        returncode: int = 0,
        stdout: bytes = b"",
        stderr: bytes = b"",
        *,
        on_poll: Callable[[], None] | None = None,
        hang: bool = False,
    ) -> None:
        self.pid = 0
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self._rc = returncode
        self._on_poll = on_poll
        self._hang = hang
        self._killed = False
        self.returncode: int | None = None if hang else returncode

    def poll(self) -> int | None:
        if self._on_poll is not None:
            self._on_poll()
        if self._hang and not self._killed:
            return None
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self._hang and not self._killed:
            if timeout is not None:
                time.sleep(min(timeout, 0.05))
                raise subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout)
            self._killed = True
        self.returncode = -9 if self._killed else self._rc
        return self.returncode

    def terminate(self) -> None:
        self._killed = True
        self.returncode = -15

    def kill(self) -> None:
        self._killed = True
        self.returncode = -9


def test_subprocess_nnunet_success_with_rotated_affine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vol = _make_synthetic_volume(rotated_deg=17.5, origin=(-45.25, 18.75, -12.5))
    raw_expected = _make_five_label_array(vol.data.shape)
    seen: dict[str, Any] = {}

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
        seen["cmd"] = list(cmd)
        seen["shell"] = kwargs.get("shell")
        seen["env"] = dict(kwargs.get("env") or {})
        seen["isolated_group"] = bool(kwargs.get("start_new_session") or kwargs.get("creationflags"))
        in_dir = Path(cmd[cmd.index("-i") + 1])
        out_dir = Path(cmd[cmd.index("-o") + 1])
        in_nifti = in_dir / "volume_0000.nii.gz"
        assert in_nifti.is_file()
        _write_label_nifti_gz(raw_expected, vol.affine, out_dir / "volume.nii.gz")
        return _FakePopen(0, stdout=b"done", stderr=b"")

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    cfg = SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version=DEFAULT_MODEL_VERSION,
        timeout_seconds=120.0,
    )
    res = run_segmentation(vol, cfg, cuda_available=False)
    assert seen["shell"] is False
    assert seen["isolated_group"] is True
    assert seen["env"]["PYTHONUTF8"] == "1"
    assert res.from_cache is False
    assert res.metadata["review_status"] == "draft_ai"
    assert res.metadata["command"][res.metadata["command"].index("-i") + 1] == "<input_path>"
    assert res.metadata["command"][res.metadata["command"].index("-o") + 1] == "<output_dir>"
    for lid, name in DENTAL_SEGMENTATOR_LABELS.items():
        assert np.array_equal(res.labels[name].data, raw_expected == lid)
        assert_affine_matches(res.labels[name].affine, vol.affine, name=name)


def test_subprocess_slicer_headless_and_qform_only_nifti(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vol = _make_synthetic_volume(rotated_deg=23.0)
    raw_expected = _make_five_label_array(vol.data.shape)

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
        assert kwargs.get("shell") is False
        assert "--no-splash" in cmd
        assert "--no-main-window" in cmd
        script_file = Path(cmd[cmd.index("--python-script") + 1])
        assert script_file.is_file()
        out_dir = Path(cmd[cmd.index("--output") + 1])
        _write_label_nifti_gz(
            raw_expected,
            vol.affine,
            out_dir / "volume.nii.gz",
            use_qform_only=True,
        )
        return _FakePopen(0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    cfg = SegRunnerConfig(
        device="cpu",
        backend="slicer_headless",
        cache_dir=tmp_path / "cache",
        model_version=DEFAULT_MODEL_VERSION,
    )
    res = run_segmentation(vol, cfg)
    assert res.from_cache is False
    assert len(res.labels) == 5
    for lid, name in DENTAL_SEGMENTATOR_LABELS.items():
        assert np.array_equal(res.labels[name].data, raw_expected == lid)


def test_subprocess_failures_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vol = _make_synthetic_volume()
    raw = _make_five_label_array(vol.data.shape)
    cfg = SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version=DEFAULT_MODEL_VERSION,
        timeout_seconds=0.25,
    )

    # 1. Non-zero exit code
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kw: _FakePopen(2, stdout=b"", stderr=b"nnUNet error"),
    )
    with pytest.raises(SegmentationError, match="exit code 2"):
        run_segmentation(vol, cfg)

    # 2. Timeout
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: _FakePopen(hang=True))
    with pytest.raises(SegmentationError, match="timed out"):
        run_segmentation(vol, cfg)

    # 3. Missing executable
    def raise_not_found(cmd: list[str], **kw: Any) -> Any:
        raise FileNotFoundError("executable not found")

    monkeypatch.setattr(subprocess, "Popen", raise_not_found)
    with pytest.raises(SegmentationError, match="Failed to launch"):
        run_segmentation(vol, cfg)

    # 4. Zero exit but no output file produced
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kw: _FakePopen(0, stdout=b"", stderr=b""),
    )
    with pytest.raises(SegmentationError, match="without producing"):
        run_segmentation(vol, cfg)

    # 5. Output NIfTI affine drifted by 0.5 mm -> fail closed
    def write_drifted_nifti(cmd: list[str], **kw: Any) -> _FakePopen:
        out_dir = Path(cmd[cmd.index("-o") + 1])
        drifted = vol.affine.copy()
        drifted[0, 3] += 0.5
        _write_label_nifti_gz(raw, drifted, out_dir / "volume.nii.gz")
        return _FakePopen(0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "Popen", write_drifted_nifti)
    with pytest.raises(SegmentationError, match="affine"):
        run_segmentation(vol, cfg)


def test_nifti_qform_and_sform_roundtrip_all_rotation_branches(tmp_path: Path) -> None:
    """Verify LPS<->RAS NIfTI-1 round-trip across 3D & 180-deg rotations (all quaternion branches)."""
    raw = _make_five_label_array((4, 5, 6))
    rotations = [
        np.eye(3),
        np.diag([1.0, -1.0, -1.0]),   # 180 deg around X (r00 largest)
        np.diag([-1.0, 1.0, -1.0]),   # 180 deg around Y (r11 largest)
        np.diag([-1.0, -1.0, 1.0]),   # 180 deg around Z (r22 largest)
    ]
    # General 3-axis rotation
    ax, ay, az = math.radians(15.0), math.radians(-22.0), math.radians(37.0)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(ax), -math.sin(ax)], [0.0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0.0, math.sin(ay)], [0.0, 1.0, 0.0], [-math.sin(ay), 0.0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]])
    rotations.append(rz @ ry @ rx)

    spacing = np.array([0.25, 0.35, 0.6], dtype=np.float64)
    for idx, rot in enumerate(rotations):
        affine_lps = np.eye(4, dtype=np.float64)
        affine_lps[:3, :3] = rot * spacing[np.newaxis, :]
        affine_lps[:3, 3] = np.array([-15.5, 22.25, -8.75])
        for qonly in (False, True):
            p = tmp_path / f"rot_{idx}_{int(qonly)}.nii.gz"
            _write_label_nifti_gz(raw, affine_lps, p, use_qform_only=qonly)
            out_arr, out_aff = seg_runner._read_nifti1_labelmap(p)
            assert np.array_equal(out_arr, raw)
            assert_affine_matches(out_aff, affine_lps, name=f"rot_{idx}", atol=1e-4)


# ---------------------------------------------------------------------------
# 8. Portability & Python 3.9 AST compliance check
# ---------------------------------------------------------------------------
def test_seg_runner_portability_and_py39_ast_clean() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    target = repo_root / "ivn" / "seg_runner.py"
    source = target.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(target), feature_version=(3, 9))

    # 1. Must start with `from __future__ import annotations`
    has_future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )
    assert has_future_annotations

    # 2. Must not use Python 3.10+ AST features or forbidden keywords
    match_cls = getattr(ast, "Match", None)
    for node in ast.walk(tree):
        if match_cls is not None:
            assert not isinstance(node, match_cls), "Python 3.10+ match/case forbidden"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "zip":
                assert all(kw.arg != "strict" for kw in node.keywords), "zip(strict=) requires Python 3.10+"
            if isinstance(node.func, ast.Name) and node.func.id == "dataclass":
                for kw in node.keywords:
                    assert kw.arg not in {"slots", "kw_only"}, "dataclass(slots/kw_only) requires Python 3.10+"
            if isinstance(node.func, ast.Name) and node.func.id in {"isinstance", "issubclass"}:
                if len(node.args) >= 2:
                    assert not isinstance(node.args[1], ast.BinOp), "isinstance(x, A | B) requires Python 3.10+"
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant):
                    assert kw.value.value is not True, "shell=True is forbidden"
        if isinstance(node, ast.Attribute) and node.attr == "UTC":
            raise AssertionError("datetime.UTC requires Python 3.11+; use datetime.timezone.utc")
        if isinstance(node, ast.ImportFrom) and node.module == "datetime":
            assert all(a.name != "UTC" for a in node.names), "from datetime import UTC requires Python 3.11+"

    # 3. Verify scripts/check_portability.py reports 0 violations on ivn/seg_runner.py
    from scripts.check_portability import scan_file

    violations = scan_file(target, display_root=repo_root)
    assert violations == [], f"Portability violations found: {[v.format() for v in violations]}"

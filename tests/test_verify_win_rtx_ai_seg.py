"""Offline unit & contract tests for scripts/verify_win_rtx_ai_seg.py (S3-AI-3, DoD #2).

Verification tier: synthetic / POSIX-emulated Windows RTX unit tests.
Does NOT claim real Windows RTX hardware execution (DoD #2 requires running
scripts/verify_win_rtx_ai_seg.py on Huy's real Windows RTX 3060/4070 workstation).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
EXT = ROOT / "slicer" / "ImplantVN"
for _p in (str(ROOT), str(EXT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import verify_win_rtx_ai_seg as verifier  # noqa: E402
from ivn.seg_runner import SegmentationOutOfMemory  # noqa: E402


SCRIPT_PATH = SCRIPTS / "verify_win_rtx_ai_seg.py"
TEST_PATH = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Helpers to build mocked Windows seg_home, weights, CUDA probe & runner
# ---------------------------------------------------------------------------


def _setup_mock_win_seg_home(
    base: Path,
    *,
    create_native_exe: bool = True,
    create_batch_cmd: bool = False,
    create_weights: bool = True,
    create_manifest: bool = True,
    tamper_manifest_hash: bool = False,
) -> Tuple[Path, Path]:
    seg_home = base / "seg_home_rtx"
    scripts_dir = seg_home / "venv" / "Scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    (scripts_dir / "python.exe").write_bytes(b"MZ-stub-python")
    if create_native_exe:
        (scripts_dir / "nnUNetv2_predict.exe").write_bytes(b"MZ-stub-nnunet")
    if create_batch_cmd:
        (scripts_dir / "nnUNetv2_predict.cmd").write_text("@echo off\n", encoding="utf-8")

    config_dir = (
        seg_home
        / "nnUNet_results"
        / verifier.DEFAULT_DATASET_NAME
        / f"{verifier.DEFAULT_TRAINER}__{verifier.DEFAULT_PLANS}__{verifier.DEFAULT_CONFIG}"
    )
    fold_dir = config_dir / verifier.DEFAULT_FOLD
    fold_dir.mkdir(parents=True, exist_ok=True)

    manifest_files: Dict[str, Dict[str, Any]] = {}
    if create_weights:
        payloads = {
            "checkpoint_final.pth": (fold_dir / "checkpoint_final.pth", b"stub-dentalsegmentator-checkpoint-bytes-v100"),
            "plans.json": (config_dir / "plans.json", b'{"dataset_name": "Dataset112_DentalSegmentator_v100"}\n'),
            "dataset.json": (config_dir / "dataset.json", b'{"labels": {"background": 0, "mandible": 2, "lower_teeth": 4}}\n'),
        }
        for fname, (fpath, content) in payloads.items():
            fpath.write_bytes(content)
            sha = hashlib.sha256(content).hexdigest()
            if tamper_manifest_hash and fname == "checkpoint_final.pth":
                sha = ("0" if sha[0] != "0" else "1") + sha[1:]
            manifest_files[fname] = {"sha256": sha, "bytes": len(content)}

    manifest_path = base / "dentalsegmentator_v100.json"
    if create_manifest:
        manifest_path.write_text(
            json.dumps(
                {
                    "schema": "implantvn.model_manifest/1",
                    "dataset_name": verifier.DEFAULT_DATASET_NAME,
                    "files": manifest_files,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return seg_home, manifest_path


def _ok_rtx_probe_runner(
    cmd: Sequence[str],
    env: Mapping[str, str],
    timeout_s: float,
) -> Tuple[int, str, str]:
    assert "PYTHONHOME" not in env
    assert "PYTHONPATH" not in env
    assert "PYTHONNOUSERSITE" not in env
    assert env.get("PYTHONUTF8") == "1"
    assert env.get("HF_HUB_OFFLINE") == "1"
    assert "-X" in cmd and "utf8" in cmd
    payload = {
        "torch_version": "2.5.1+cu124",
        "cuda_version": "12.4",
        "cudnn_version": "90100",
        "cuda_available": True,
        "gpu_arch_list": ["sm_75", "sm_80", "sm_86", "sm_89"],
        "device_capability": "sm_89",
        "device_capability_tuple": [8, 9],
        "total_vram_mib": 12288.0,
        "free_vram_mib_before": 11500.0,
        "fp16_matmul_ok": True,
        "nnunetv2_version": "2.5.1",
        "gpu_chip_raw": "NVIDIA GeForce RTX 4070",
    }
    return 0, json.dumps(payload), ""


def _fake_lower_runner_fn(vol: Any, device: str, _cfg: Any) -> np.ndarray:
    """Deterministic fake DentalSegmentator label volume matching synthetic_cbct."""
    time.sleep(0.01)
    labels = np.zeros(vol.data.shape, dtype=np.uint8)
    nk, nj, ni = vol.data.shape
    labels[nk // 5 : nk // 2, nj // 4 : (3 * nj) // 4, ni // 4 : (3 * ni) // 4] = 2  # mandible
    labels[nk // 2 : (2 * nk) // 3, nj // 3 : (2 * nj) // 3, ni // 3 : (2 * ni) // 3] = 4  # lower_teeth
    labels[nk // 3 : nk // 3 + 2, nj // 2 : nj // 2 + 2, ni // 3 : ni // 3 + 3] = 5  # mandibular_canal
    return labels


def _fake_vram_query() -> Tuple[float, float, float]:
    return (3456.0, 8832.0, 12288.0)


# ---------------------------------------------------------------------------
# 1. CLI parsing
# ---------------------------------------------------------------------------


def test_cli_arg_parser_accepts_all_required_flags() -> None:
    parser = verifier.build_arg_parser()
    args = parser.parse_args(
        [
            "--seg-home",
            "seg_dir_rel",
            "--case",
            "synthetic_cbct",
            "--out",
            "logs_out.json",
            "--device",
            "auto",
            "--require-gpu",
            "--no-cache",
            "--check-cancel",
            "--json",
        ]
    )
    assert args.seg_home == Path("seg_dir_rel")
    assert args.case == "synthetic_cbct"
    assert args.out == Path("logs_out.json")
    assert args.device == "auto"
    assert args.require_gpu is True
    assert args.no_cache is True
    assert args.check_cancel is True
    assert args.json is True


@pytest.mark.parametrize("case_val", ["real_lower", "real_upper", "synthetic_cbct"])
@pytest.mark.parametrize("dev_val", ["cuda", "auto", "cpu"])
def test_cli_arg_parser_valid_choices(case_val: str, dev_val: str) -> None:
    parser = verifier.build_arg_parser()
    args = parser.parse_args(["--case", case_val, "--device", dev_val])
    assert args.case == case_val
    assert args.device == dev_val


# ---------------------------------------------------------------------------
# 2. Non-Windows honest NON_WINDOWS_DEV gate
# ---------------------------------------------------------------------------


def test_non_windows_host_flags_non_windows_dev_and_never_passes(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path)
    # Create POSIX venv executables too so only the non-Windows gate prevents PASS.
    bin_dir = seg_home / "venv" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py_bin = bin_dir / "python"
    py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    pred_bin = bin_dir / "nnUNetv2_predict"
    pred_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    pred_bin.chmod(0o755)

    report = verifier.run_verification(
        seg_home=seg_home,
        case_name="synthetic_cbct",
        device="cuda",
        require_gpu=True,
        no_cache=True,
        weights_manifest=manifest,
        sys_platform="darwin",
        utf8_mode=True,
        synthetic_shape=(20, 24, 24),
        probe_runner=_ok_rtx_probe_runner,
        runner_fn=_fake_lower_runner_fn,
        vram_query_fn=_fake_vram_query,
    )
    assert report["schema"] == "implantvn.win_rtx_ai_seg_report/1"
    assert report["host"]["windows_host"] is False
    assert report["host"]["dod2_platform_eligible"] is False
    assert "NON_WINDOWS_DEV" in report["flags"]
    assert "NON_WINDOWS_DEV" in report["host"]["flags"]
    assert report["checks"]["windows_host"] is False
    assert report["overall_status"] == "FAIL"
    assert report["overall_ok"] is False


# ---------------------------------------------------------------------------
# 3. Mocked Windows RTX CUDA PASS report + S2-4 round-trip + atomic JSON write
# ---------------------------------------------------------------------------


def test_mocked_windows_rtx_cuda_pass_full_roundtrip_and_atomic_out(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path)

    def _cancel_aware_runner(vol: Any, device: str, _cfg: Any) -> np.ndarray:
        time.sleep(0.15)
        return _fake_lower_runner_fn(vol, device, _cfg)

    report = verifier.run_verification(
        seg_home=seg_home,
        case_name="synthetic_cbct",
        device="cuda",
        require_gpu=True,
        no_cache=True,
        check_cancel=True,
        weights_manifest=manifest,
        sys_platform="win32",
        utf8_mode=True,
        synthetic_shape=(20, 24, 24),
        probe_runner=_ok_rtx_probe_runner,
        runner_fn=_fake_lower_runner_fn,
        cancel_runner_fn=_cancel_aware_runner,
        cancel_delay_seconds=0.04,
        vram_query_fn=_fake_vram_query,
        pid_query_fn=lambda: frozenset({4242}),
    )

    assert report["schema"] == "implantvn.win_rtx_ai_seg_report/1"
    assert report["overall_status"] == "PASS", f"Unexpected failed checks: {report['checks']}"
    assert report["overall_ok"] is True
    assert report["host"]["windows_host"] is True
    assert report["cuda_probe"]["cuda_ok"] is True
    assert report["cuda_probe"]["fp16_matmul_ok"] is True
    assert report["cuda_probe"]["device_capability"] == "sm_89"
    assert report["cuda_probe"]["gpu_chip_model"] == "RTX 4070"
    assert report["cuda_probe"]["nnunetv2_version"] == "2.5.1"
    assert report["weights"]["weights_sha256_status"] == "PASS"
    assert report["telemetry"]["device_used"] == "cuda"
    assert report["telemetry"]["ladder_stage_reached"] == 0
    assert report["telemetry"]["nnunet_internal_results_on_cpu"] is False
    assert report["telemetry"]["from_cache"] is False
    assert report["telemetry"]["peak_vram_mib"] == 3456.0
    assert report["telemetry"]["total_vram_mib"] == 12288.0
    assert report["telemetry"]["cache_roundtrip_ok"] is True
    assert report["telemetry"]["voxels_per_label"]["mandible"] > 0
    assert report["telemetry"]["voxels_per_label"]["lower_teeth"] > 0
    assert report["telemetry"]["voxels_per_label"]["mandibular_canal"] > 0

    # S2-4 15-key seg_meta.json contract assertions
    s2_4 = report["s2_4_contract"]
    assert s2_4["s2_4_contract_ok"] is True
    assert s2_4["meta_key_count"] == 15
    assert s2_4["meta_keys_exact"] is True
    assert s2_4["allow_pickle_false_ok"] is True
    assert s2_4["bool_dtype_ok"] is True
    assert s2_4["shape_exact_ok"] is True
    assert s2_4["mask_sha256_ok"] is True
    assert s2_4["review_status_draft_ai"] is True
    assert s2_4["sinus_unsegmented_ok"] is True
    assert s2_4["load_segmentation_ok"] is True

    # Phase 7 cancel safety
    assert report["cancel_check"]["executed"] is True
    assert report["cancel_check"]["status"] == "PASS"
    assert report["cancel_check"]["cancelled_raised"] is True
    assert report["cancel_check"]["orphan_pids_count"] == 0

    # Atomic JSON write + zero path/PHI scrub
    out_file = tmp_path / "rtx_ai_seg_report.json"
    serialized = verifier.write_report_atomic(report, out_file, repo_root=ROOT, seg_home=seg_home)
    assert out_file.is_file()
    reloaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert reloaded["overall_status"] == "PASS"
    assert str(seg_home) not in serialized
    assert str(tmp_path) not in serialized


# ---------------------------------------------------------------------------
# 4. --require-gpu CPU-fallback FAIL (both unavailable CUDA and OOM fallback)
# ---------------------------------------------------------------------------


def test_require_gpu_fails_on_auto_cpu_fallback_when_cuda_unavailable(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path)

    def _no_cuda_probe(cmd: Sequence[str], env: Mapping[str, str], timeout_s: float) -> Tuple[int, str, str]:
        return (
            0,
            json.dumps(
                {
                    "torch_version": "2.5.1+cpu",
                    "cuda_version": None,
                    "cudnn_version": None,
                    "cuda_available": False,
                    "gpu_arch_list": [],
                    "device_capability": None,
                    "device_capability_tuple": None,
                    "total_vram_mib": None,
                    "free_vram_mib_before": None,
                    "fp16_matmul_ok": False,
                    "nnunetv2_version": "2.5.1",
                    "gpu_chip_raw": None,
                }
            ),
            "",
        )

    report = verifier.run_verification(
        seg_home=seg_home,
        case_name="synthetic_cbct",
        device="auto",
        require_gpu=True,
        no_cache=True,
        weights_manifest=manifest,
        sys_platform="win32",
        utf8_mode=True,
        synthetic_shape=(20, 24, 24),
        probe_runner=_no_cuda_probe,
        runner_fn=_fake_lower_runner_fn,
        cuda_available=False,
        vram_query_fn=lambda: None,
    )
    assert report["telemetry"]["device_used"] == "cpu"
    assert report["checks"]["gpu_execution_ok"] is False
    assert "REQUIRE_GPU_FAILED" in report["flags"]
    assert report["overall_status"] == "FAIL"


def test_require_gpu_fails_on_cuda_oom_fallback_to_cpu(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path)

    def _oom_on_cuda_runner(vol: Any, device: str, cfg: Any) -> np.ndarray:
        if device == "cuda":
            raise SegmentationOutOfMemory("CUDA out of memory")
        return _fake_lower_runner_fn(vol, device, cfg)

    report = verifier.run_verification(
        seg_home=seg_home,
        case_name="synthetic_cbct",
        device="auto",
        require_gpu=True,
        no_cache=True,
        weights_manifest=manifest,
        sys_platform="win32",
        utf8_mode=True,
        synthetic_shape=(20, 24, 24),
        probe_runner=_ok_rtx_probe_runner,
        runner_fn=_oom_on_cuda_runner,
        cuda_available=True,
        vram_query_fn=_fake_vram_query,
    )
    assert report["telemetry"]["device_used"] == "cpu"
    assert report["telemetry"]["cuda_oom_fallback"] is True
    assert report["telemetry"]["ladder_stage_reached"] == 2
    assert report["checks"]["gpu_execution_ok"] is False
    assert report["overall_status"] == "FAIL"


# ---------------------------------------------------------------------------
# 5. Native predictor .cmd/.bat rejection & isolated env stripping
# ---------------------------------------------------------------------------


def test_windows_batch_predictor_cmd_rejected(tmp_path: Path) -> None:
    seg_home, _manifest = _setup_mock_win_seg_home(
        tmp_path, create_native_exe=False, create_batch_cmd=True
    )
    probe, pred_path = verifier.probe_external_venv_cuda(
        seg_home,
        sys_platform="win32",
        probe_runner=_ok_rtx_probe_runner,
    )
    assert pred_path is None
    assert probe["native_predictor_exe_ok"] is False
    assert probe["predictor_error_code"] == "REJECTED_WINDOWS_BATCH_PREDICTOR"


def test_isolated_probe_env_strips_slicer_python_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONHOME", "should_be_stripped")
    monkeypatch.setenv("PYTHONPATH", "should_be_stripped")
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setenv("PYTHONOPTIMIZE", "2")
    monkeypatch.setenv("PYTHONSTARTUP", "should_be_stripped")
    env = verifier._build_isolated_probe_env()
    assert "PYTHONHOME" not in env
    assert "PYTHONPATH" not in env
    assert "PYTHONNOUSERSITE" not in env
    assert "PYTHONOPTIMIZE" not in env
    assert "PYTHONSTARTUP" not in env
    assert env["PYTHONUTF8"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1"


@pytest.mark.parametrize("bad_name", ["nnUNetv2_predict.bat", "nnUNetv2_predict.CMD", "nnUNetv2_predict.cMd.", "nnUNetv2_predict.exe."])
def test_windows_batch_and_trailing_dot_predictor_variants_rejected(tmp_path: Path, bad_name: str) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path, create_native_exe=False)
    scripts_dir = seg_home / "venv" / "Scripts"
    (scripts_dir / bad_name).write_text("@echo off\n", encoding="utf-8")
    probe, pred_path = verifier.probe_external_venv_cuda(
        seg_home,
        sys_platform="win32",
        probe_runner=_ok_rtx_probe_runner,
    )
    assert pred_path is None
    assert probe["native_predictor_exe_ok"] is False
    assert probe["predictor_error_code"] == "REJECTED_WINDOWS_BATCH_PREDICTOR"

    report = verifier.run_verification(
        seg_home=seg_home,
        case_name="synthetic_cbct",
        device="cuda",
        require_gpu=True,
        no_cache=True,
        weights_manifest=manifest,
        sys_platform="win32",
        utf8_mode=True,
        synthetic_shape=(20, 24, 24),
        probe_runner=_ok_rtx_probe_runner,
        runner_fn=_fake_lower_runner_fn,
        vram_query_fn=_fake_vram_query,
    )
    assert "REJECTED_WINDOWS_BATCH_PREDICTOR" in report["flags"]
    assert report["overall_status"] == "FAIL"


# ---------------------------------------------------------------------------
# 6. Weights integrity: UNPINNED, MISMATCH, MISSING, SYMLINK_REJECTED
# ---------------------------------------------------------------------------


def test_weights_unpinned_when_manifest_absent_never_guesses_hashes(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path, create_manifest=False)
    assert not manifest.exists()
    res = verifier.check_weights_integrity(seg_home, manifest_path=manifest)
    assert res["weights_sha256_status"] == "UNPINNED"
    assert res["files_present"] is True
    assert res["manifest_present"] is False
    assert set(res["files"].keys()) == set(verifier.REQUIRED_WEIGHT_FILES)

    # Full run must also fail overall_status when weights are UNPINNED.
    report = verifier.run_verification(
        seg_home=seg_home,
        case_name="synthetic_cbct",
        device="cuda",
        require_gpu=True,
        no_cache=True,
        weights_manifest=manifest,
        sys_platform="win32",
        utf8_mode=True,
        synthetic_shape=(20, 24, 24),
        probe_runner=_ok_rtx_probe_runner,
        runner_fn=_fake_lower_runner_fn,
        vram_query_fn=_fake_vram_query,
    )
    assert report["weights"]["weights_sha256_status"] == "UNPINNED"
    assert report["checks"]["weights_integrity_pass"] is False
    assert "WEIGHTS_UNPINNED" in report["flags"]
    assert report["overall_status"] == "FAIL"


def test_missing_seg_home_reports_missing_not_symlink(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist_seg_home"
    host = verifier.check_host_hygiene(missing, sys_platform="win32", utf8_mode=True)
    assert host["seg_home_exists"] is False
    assert host["seg_home_link_free"] is True
    assert "SEG_HOME_MISSING" in host["flags"]
    assert "SEG_HOME_SYMLINK_OR_REPARSE_REJECTED" not in host["flags"]

    probe, pred = verifier.probe_external_venv_cuda(missing, sys_platform="win32")
    assert pred is None
    assert probe["probe_error_code"] == "PROBE_VENV_PYTHON_MISSING"
    assert probe["predictor_error_code"] == "NATIVE_PREDICTOR_EXE_MISSING"


def test_venv_python_directory_not_mislabeled_as_symlink(tmp_path: Path) -> None:
    seg_home, _manifest = _setup_mock_win_seg_home(tmp_path)
    py_exe = seg_home / "venv" / "Scripts" / "python.exe"
    py_exe.unlink()
    py_exe.mkdir()
    probe, _pred = verifier.probe_external_venv_cuda(seg_home, sys_platform="win32")
    assert probe["venv_python_ok"] is False
    assert probe["probe_error_code"] == "PROBE_VENV_PYTHON_NOT_FILE"


def test_gpu_chip_and_version_sanitizers_reject_arbitrary_words() -> None:
    assert verifier._sanitize_gpu_chip("NVIDIA GeForce RTX 4070 Ti SUPER") == "RTX 4070 Ti SUPER"
    assert verifier._sanitize_gpu_chip("NVIDIA GeForce RTX 3060 Laptop GPU") == "RTX 3060 Laptop"
    assert verifier._sanitize_gpu_chip("NVIDIA RTX A4000") == "RTX A4000"
    assert verifier._sanitize_gpu_chip("NVIDIA A100-SXM4-80GB") == "A100"
    assert verifier._sanitize_gpu_chip("NVIDIA L40S") == "L40S"
    assert verifier._sanitize_gpu_chip("NVIDIA H100 PCIe") == "H100 PCIe"
    assert verifier._sanitize_gpu_chip("Alice HomeStudio HostileUser123") is None
    assert verifier._sanitize_version("2.5.1+cu124") == "2.5.1+cu124"
    assert verifier._sanitize_version("alice") is None


def test_probe_arch_supported_requires_cap_ge_75_and_in_arch_list(tmp_path: Path) -> None:
    seg_home, _manifest = _setup_mock_win_seg_home(tmp_path)

    def _old_arch_probe(cmd: Sequence[str], env: Mapping[str, str], timeout_s: float) -> Tuple[int, str, str]:
        return 0, json.dumps({
            "torch_version": "2.5.1+cu124",
            "cuda_version": "12.4",
            "cudnn_version": "90100",
            "cuda_available": True,
            "gpu_arch_list": ["sm_86", "sm_89"],
            "device_capability": "sm_61",
            "device_capability_tuple": [6, 1],
            "total_vram_mib": 8192.0,
            "free_vram_mib_before": 7800.0,
            "fp16_matmul_ok": True,
            "nnunetv2_version": "2.5.1",
            "gpu_chip_raw": "NVIDIA GeForce GTX 1070",
        }), ""

    probe, _pred = verifier.probe_external_venv_cuda(
        seg_home, sys_platform="win32", probe_runner=_old_arch_probe
    )
    assert probe["gpu_arch_supported"] is False


def test_vram_missing_and_cancel_pid_query_missing_fail_closed(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path)

    def _slow_runner(vol: Any, device: str, cfg: Any) -> np.ndarray:
        time.sleep(0.12)
        return _fake_lower_runner_fn(vol, device, cfg)

    report = verifier.run_verification(
        seg_home=seg_home,
        case_name="synthetic_cbct",
        device="cuda",
        require_gpu=True,
        no_cache=True,
        check_cancel=True,
        weights_manifest=manifest,
        sys_platform="win32",
        utf8_mode=True,
        synthetic_shape=(20, 24, 24),
        probe_runner=lambda cmd, env, t: (
            0,
            json.dumps({
                "torch_version": "2.5.1+cu124",
                "cuda_version": "12.4",
                "cudnn_version": "90100",
                "cuda_available": True,
                "gpu_arch_list": ["sm_89"],
                "device_capability": "sm_89",
                "device_capability_tuple": [8, 9],
                "total_vram_mib": 0.0,
                "free_vram_mib_before": 0.0,
                "fp16_matmul_ok": True,
                "nnunetv2_version": "2.5.1",
                "gpu_chip_raw": "NVIDIA GeForce RTX 4070",
            }),
            "",
        ),
        runner_fn=_fake_lower_runner_fn,
        cancel_runner_fn=_slow_runner,
        cancel_delay_seconds=0.03,
        vram_query_fn=lambda: None,
        pid_query_fn=lambda: None,
    )
    assert report["checks"]["vram_within_budget"] is False
    assert report["cancel_check"]["orphan_pids_count"] is None
    assert report["cancel_check"]["ok"] is False
    assert report["cancel_check"]["error_code"] == "CANCEL_ORPHAN_QUERY_UNAVAILABLE"
    assert report["overall_status"] == "FAIL"


def test_weights_rejects_old_fold0_layout_for_plans_and_dataset(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path)
    config_dir = (
        seg_home
        / "nnUNet_results"
        / verifier.DEFAULT_DATASET_NAME
        / f"{verifier.DEFAULT_TRAINER}__{verifier.DEFAULT_PLANS}__{verifier.DEFAULT_CONFIG}"
    )
    fold_dir = config_dir / verifier.DEFAULT_FOLD
    # Move plans.json and dataset.json into fold_0/ (the old incorrect layout).
    for fname in ("plans.json", "dataset.json"):
        src = config_dir / fname
        (fold_dir / fname).write_bytes(src.read_bytes())
        src.unlink()
    res = verifier.check_weights_integrity(seg_home, manifest_path=manifest)
    assert res["weights_sha256_status"] == "MISSING"
    assert res["missing_files"] == ["plans.json", "dataset.json"]
    assert "checkpoint_final.pth" in res["files"]


def test_ladder_stage_and_internal_cpu_results_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path)
    orig_run = verifier.seg_runner.run_segmentation

    def _stage1_run(vol: Any, cfg: Any, **kw: Any) -> Any:
        res = orig_run(vol, cfg, **kw)
        meta = dict(res.metadata)
        meta["ladder_stage_reached"] = 1
        meta["fallback_stage"] = "retry_not_on_device"
        meta["warnings"] = list(meta.get("warnings", [])) + [
            "Could not perform everything on device for /secret/host/path, retrying with results on CPU"
        ]
        return type(res)(
            labels=res.labels,
            label_ids=res.label_ids,
            model_version=res.model_version,
            device_used=res.device_used,
            input_sha256=res.input_sha256,
            from_cache=res.from_cache,
            runtime_seconds=res.runtime_seconds,
            metadata=meta,
        )

    monkeypatch.setattr(verifier.seg_runner, "run_segmentation", _stage1_run)
    rep1 = verifier.run_verification(
        seg_home=seg_home,
        case_name="synthetic_cbct",
        device="cuda",
        require_gpu=True,
        no_cache=True,
        weights_manifest=manifest,
        sys_platform="win32",
        utf8_mode=True,
        synthetic_shape=(20, 24, 24),
        probe_runner=_ok_rtx_probe_runner,
        runner_fn=_fake_lower_runner_fn,
        vram_query_fn=_fake_vram_query,
    )
    assert rep1["telemetry"]["ladder_stage_reached"] == 1
    assert rep1["telemetry"]["nnunet_internal_results_on_cpu"] is True
    assert "/secret/host/path" not in json.dumps(rep1)
    assert rep1["checks"]["gpu_execution_ok"] is True
    assert rep1["overall_status"] == "PASS"

    def _stage2_run(vol: Any, cfg: Any, **kw: Any) -> Any:
        res = orig_run(vol, cfg, **kw)
        meta = dict(res.metadata)
        meta["ladder_stage_reached"] = 2
        return type(res)(
            labels=res.labels,
            label_ids=res.label_ids,
            model_version=res.model_version,
            device_used=res.device_used,
            input_sha256=res.input_sha256,
            from_cache=res.from_cache,
            runtime_seconds=res.runtime_seconds,
            metadata=meta,
        )

    monkeypatch.setattr(verifier.seg_runner, "run_segmentation", _stage2_run)
    rep2 = verifier.run_verification(
        seg_home=seg_home,
        case_name="synthetic_cbct",
        device="cuda",
        require_gpu=True,
        no_cache=True,
        weights_manifest=manifest,
        sys_platform="win32",
        utf8_mode=True,
        synthetic_shape=(20, 24, 24),
        probe_runner=_ok_rtx_probe_runner,
        runner_fn=_fake_lower_runner_fn,
        vram_query_fn=_fake_vram_query,
    )
    assert rep2["telemetry"]["ladder_stage_reached"] == 2
    assert rep2["checks"]["gpu_execution_ok"] is False
    assert "REQUIRE_GPU_FAILED" in rep2["flags"]
    assert rep2["overall_status"] == "FAIL"


def test_manifest_conflict_and_invalid_byte_size_rejected(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path)
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    doc["sha256"] = {"checkpoint_final.pth": "a" * 64}
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    res = verifier.check_weights_integrity(seg_home, manifest_path=manifest)
    assert res["weights_sha256_status"] == "MISMATCH"
    assert "checkpoint_final.pth" in res["mismatched_files"]

    doc2 = json.loads(manifest.read_text(encoding="utf-8"))
    doc2.pop("sha256", None)
    doc2["files"]["plans.json"]["byte_size"] = -1
    manifest.write_text(json.dumps(doc2), encoding="utf-8")
    res2 = verifier.check_weights_integrity(seg_home, manifest_path=manifest)
    assert res2["weights_sha256_status"] == "MISMATCH"
    assert "plans.json" in res2["mismatched_files"]


def test_run_timed_inference_preserves_telemetry_on_segmentation_error(tmp_path: Path) -> None:
    seg_home, _manifest = _setup_mock_win_seg_home(tmp_path)
    prepared = verifier.prepare_input_case("synthetic_cbct", synthetic_shape=(16, 16, 16))

    def _boom_runner(_vol: Any, _dev: str, _cfg: Any) -> np.ndarray:
        time.sleep(0.02)
        raise SegmentationOutOfMemory("CUDA out of memory")

    inf, res, masks = verifier.run_timed_inference(
        prepared,
        seg_home=seg_home,
        predictor_path=seg_home / "venv" / "Scripts" / "nnUNetv2_predict.exe",
        device="cuda",
        require_gpu=True,
        no_cache=True,
        timeout_seconds=10.0,
        sys_platform="win32",
        runner_fn=_boom_runner,
        cuda_available=True,
        vram_query_fn=_fake_vram_query,
        probe_total_vram_mib=12288.0,
        probe_free_vram_mib=11500.0,
    )
    assert res is None and masks is None
    assert inf["error_code"] == "SEGMENTATION_ERROR_SegmentationOutOfMemory"
    assert inf["wall_seconds_inference"] is not None and inf["wall_seconds_inference"] > 0.0
    assert inf["peak_vram_mib"] == 3456.0


def test_weights_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path, tamper_manifest_hash=True)
    res = verifier.check_weights_integrity(seg_home, manifest_path=manifest)
    assert res["weights_sha256_status"] == "MISMATCH"
    assert "checkpoint_final.pth" in res["mismatched_files"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink creation without elevation")
def test_weights_and_seg_home_symlink_rejected(tmp_path: Path) -> None:
    seg_home, manifest = _setup_mock_win_seg_home(tmp_path)
    fold_dir = (
        seg_home
        / "nnUNet_results"
        / verifier.DEFAULT_DATASET_NAME
        / f"{verifier.DEFAULT_TRAINER}__{verifier.DEFAULT_PLANS}__{verifier.DEFAULT_CONFIG}"
        / verifier.DEFAULT_FOLD
    )
    real_ckpt = tmp_path / "external_ckpt.pth"
    real_ckpt.write_bytes(b"sneaky-symlink-target")
    ckpt_path = fold_dir / "checkpoint_final.pth"
    ckpt_path.unlink()
    ckpt_path.symlink_to(real_ckpt)

    res = verifier.check_weights_integrity(seg_home, manifest_path=manifest)
    assert res["weights_sha256_status"] == "SYMLINK_REJECTED"
    assert res["link_free"] is False

    # Also test symlinked seg_home root rejected in Phase 1.
    link_home = tmp_path / "seg_home_link"
    link_home.symlink_to(seg_home)
    host = verifier.check_host_hygiene(link_home, sys_platform="win32", utf8_mode=True)
    assert host["seg_home_link_free"] is False
    assert "SEG_HOME_SYMLINK_OR_REPARSE_REJECTED" in host["flags"]

    # Dangling symlink on weight file must report SYMLINK_REJECTED, never MISSING.
    ckpt_path.unlink()
    ckpt_path.symlink_to(tmp_path / "does_not_exist_target.pth")
    res_dangling = verifier.check_weights_integrity(seg_home, manifest_path=manifest)
    assert res_dangling["weights_sha256_status"] == "SYMLINK_REJECTED"
    assert res_dangling["link_free"] is False

    # Restore weight file and test dangling symlink manifest -> SYMLINK_REJECTED, never UNPINNED.
    ckpt_path.unlink()
    ckpt_path.write_bytes(b"stub-dentalsegmentator-checkpoint-bytes-v100")
    dangling_manifest = tmp_path / "dangling_manifest.json"
    dangling_manifest.symlink_to(tmp_path / "nonexistent_manifest.json")
    res_dangling_man = verifier.check_weights_integrity(seg_home, manifest_path=dangling_manifest)
    assert res_dangling_man["weights_sha256_status"] == "SYMLINK_REJECTED"
    assert res_dangling_man["link_free"] is False

    # Symlinked output report path refused by write_report_atomic.
    out_link = tmp_path / "out_report_link.json"
    out_link.symlink_to(tmp_path / "target_report.json")
    with pytest.raises(verifier.VerifyReportScrubError):
        verifier.write_report_atomic({"ok": False}, out_link, repo_root=ROOT, seg_home=seg_home)

    # Symlinked verify_cache rejected cleanly inside run_timed_inference (no uncaught crash).
    verify_cache = seg_home / "verify_cache"
    verify_cache.symlink_to(tmp_path / "outside_cache")
    prepared = verifier.prepare_input_case("synthetic_cbct", synthetic_shape=(16, 16, 16))
    inf, _res, _masks = verifier.run_timed_inference(
        prepared,
        seg_home=seg_home,
        predictor_path=seg_home / "venv" / "Scripts" / "nnUNetv2_predict.exe",
        device="cuda",
        require_gpu=True,
        no_cache=False,
        timeout_seconds=10.0,
        sys_platform="win32",
        runner_fn=_fake_lower_runner_fn,
        cuda_available=True,
        vram_query_fn=_fake_vram_query,
    )
    assert inf["error_code"] == "CACHE_SYMLINK_REJECTED"
    assert inf["ok"] is False


# ---------------------------------------------------------------------------
# 7. Cancel check detects orphan GPU PID
# ---------------------------------------------------------------------------


def test_cancel_check_fails_when_orphan_pid_remains(tmp_path: Path) -> None:
    seg_home, _manifest = _setup_mock_win_seg_home(tmp_path)
    calls = [0]

    def _pid_fn() -> frozenset[int]:
        calls[0] += 1
        return frozenset({100}) if calls[0] == 1 else frozenset({100, 9999})

    def _slow_runner(vol: Any, device: str, cfg: Any) -> np.ndarray:
        time.sleep(0.12)
        return _fake_lower_runner_fn(vol, device, cfg)

    res = verifier.run_cancel_safety_check(
        seg_home=seg_home,
        predictor_path=seg_home / "venv" / "Scripts" / "nnUNetv2_predict.exe",
        device="cuda",
        cancel_delay_seconds=0.03,
        sys_platform="win32",
        cancel_runner_fn=_slow_runner,
        cuda_available=True,
        pid_query_fn=_pid_fn,
    )
    assert res["cancelled_raised"] is True
    assert res["orphan_pids_count"] == 1
    assert res["ok"] is False
    assert res["status"] == "FAIL"


# ---------------------------------------------------------------------------
# 8. Zero host-path & PHI scrub gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"note": "/U" + "sers/alice/ImplantVN_seg"},
        {"note": "C:" + "\\Users\\doctor\\seg"},
        {"note": "~" + "/ImplantVN_seg"},
        {"note": "file" + ":///data/cbct"},
        {"note": "/" + "mnt/share/patient"},
        {"PatientName": "Nguyen Van A"},
        {"PatientAddress": "123 Clinic St"},
        {"SeriesInstanceUID": "1.2.3.4"},
        {"contact": "doctor@clinic-example.com"},
    ],
)
def test_zero_phi_and_path_scrub_rejects_leaks(tmp_path: Path, bad_payload: Dict[str, Any]) -> None:
    raw = json.dumps(bad_payload)
    with pytest.raises(verifier.VerifyReportScrubError):
        verifier.assert_zero_phi_and_path_leaks(raw, repo_root=ROOT, seg_home=tmp_path)


def test_zero_phi_scrub_rejects_leaked_seg_home_path(tmp_path: Path) -> None:
    seg_home = tmp_path / "clinic_secret_folder"
    seg_home.mkdir()
    raw = json.dumps({"note": str(seg_home)})
    with pytest.raises(verifier.VerifyReportScrubError):
        verifier.assert_zero_phi_and_path_leaks(raw, repo_root=ROOT, seg_home=seg_home)

    # Also catch JSON-escaped Windows backslash variant even without drive letter regex match.
    win_secret = "custom_folder\\clinic_secret_token"
    escaped = json.dumps({"note": win_secret})
    with pytest.raises(verifier.VerifyReportScrubError):
        verifier.assert_zero_phi_and_path_leaks(
            escaped, repo_root=ROOT, seg_home=tmp_path, extra_forbidden=(win_secret,)
        )


def test_main_rejects_empty_seg_home_and_scrub_error_hides_raw_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_empty = verifier.main(["--seg-home", "   "])
    assert rc_empty == 2
    assert capsys.readouterr().err.strip() == "[DIBIX Studio] FAIL: INVALID_SEG_HOME_ARG"

    def _leak_report(**_kw: Any) -> Dict[str, Any]:
        raise verifier.VerifyReportScrubError("secret_internal_token_do_not_echo")

    monkeypatch.setattr(verifier, "run_verification", _leak_report)
    rc_scrub = verifier.main(["--case", "synthetic_cbct"])
    assert rc_scrub == 2
    err = capsys.readouterr().err
    assert "SCRUB_OR_OUTPUT_PATH_REJECTED" in err
    assert "secret_internal_token_do_not_echo" not in err


def test_zero_disguised_except_noop_assignments() -> None:
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH), feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and len(node.body) == 1:
            stmt = node.body[0]
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                if isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Name):
                    assert stmt.targets[0].id != stmt.value.id, f"Self-assignment no-op in except at L{node.lineno}"


# ---------------------------------------------------------------------------
# 9. Static hygiene: Python 3.9 AST, zero bare except / except: pass, zero qt/slicer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", [SCRIPT_PATH, TEST_PATH])
def test_python39_ast_and_zero_bare_except_pass(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path), feature_version=(3, 9))

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"Bare except found in {path.name}:{node.lineno}"
            is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_only_pass, f"Silent 'except ...: pass' found in {path.name}:{node.lineno}"


def test_zero_qt_or_slicer_imports_at_module_load() -> None:
    probe_code = (
        "import sys; "
        f"sys.path.insert(0, {str(SCRIPTS)!r}); "
        "import verify_win_rtx_ai_seg; "
        "bad = [m for m in sys.modules if m.lower().split('.')[0] in ('qt', 'pyqt5', 'pyqt6', 'pyside2', 'pyside6', 'slicer', 'vtk', 'ctk')]; "
        "assert not bad, f'Forbidden GUI/Slicer modules loaded: {bad}'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", probe_code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


def test_windows_readiness_strict_zero_findings_and_explicit_utf8_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import check_windows_readiness

    findings = check_windows_readiness.scan_file(SCRIPT_PATH, ROOT)
    assert findings == [], [f.format() for f in findings]

    recorded: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded.append((list(cmd), dict(kwargs)))
        out = "100, 11900, 12000\n" if "--query-gpu=" in " ".join(cmd) else "1234\n"
        return subprocess.CompletedProcess(list(cmd), 0, stdout=out, stderr="")

    monkeypatch.setattr(verifier.subprocess, "run", fake_run)
    monkeypatch.setattr(verifier, "_resolve_nvidia_smi_exe", lambda sys_platform=None: "nvidia-smi")
    monkeypatch.setattr(verifier, "_subprocess_creationflags", lambda sys_platform=None: 0x08000000)

    probe_env = {"HF_HUB_OFFLINE": "1", "CUSTOM_KEY": "keep"}
    rc, stdout, stderr = verifier._default_probe_runner(["python", "-c", "pass"], probe_env, 12.0)
    assert (rc, stderr) == (0, "")
    assert stdout

    assert verifier._query_nvidia_smi_vram_mib(sys_platform="win32") == (100.0, 11900.0, 12000.0)
    assert verifier._query_gpu_compute_pids(sys_platform="win32") == frozenset({1234})

    assert len(recorded) == 3
    for _cmd, kw in recorded:
        assert kw["env"]["PYTHONUTF8"] == "1"
        assert kw["creationflags"] == 0x08000000
        assert kw["shell"] is False
        assert kw["check"] is False
    assert recorded[0][1]["env"]["HF_HUB_OFFLINE"] == "1"
    assert recorded[0][1]["env"]["CUSTOM_KEY"] == "keep"
    assert "PYTHONUTF8" not in probe_env
    assert recorded[0][1]["timeout"] == 12.0
    assert recorded[1][1]["timeout"] == 5.0
    assert recorded[2][1]["timeout"] == 5.0

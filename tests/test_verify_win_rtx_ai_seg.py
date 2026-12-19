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

    fold_dir = (
        seg_home
        / "nnUNet_results"
        / verifier.DEFAULT_DATASET_NAME
        / f"{verifier.DEFAULT_TRAINER}__{verifier.DEFAULT_PLANS}__{verifier.DEFAULT_CONFIG}"
        / verifier.DEFAULT_FOLD
    )
    fold_dir.mkdir(parents=True, exist_ok=True)

    manifest_files: Dict[str, Dict[str, Any]] = {}
    if create_weights:
        payloads = {
            "checkpoint_final.pth": b"stub-dentalsegmentator-checkpoint-bytes-v100",
            "plans.json": b'{"dataset_name": "Dataset112_DentalSegmentator_v100"}\n',
            "dataset.json": b'{"labels": {"background": 0, "mandible": 2, "lower_teeth": 4}}\n',
        }
        for fname, content in payloads.items():
            fpath = fold_dir / fname
            fpath.write_bytes(content)
            sha = hashlib.sha256(content).hexdigest()
            if tamper_manifest_hash and fname == "checkpoint_final.pth":
                sha = ("0" if sha[0] != "0" else "1") + sha[1:]
            manifest_files[fname] = {"sha256": sha, "byte_size": len(content)}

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
    env = verifier._build_isolated_probe_env()
    assert "PYTHONHOME" not in env
    assert "PYTHONPATH" not in env
    assert "PYTHONNOUSERSITE" not in env
    assert env["PYTHONUTF8"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1"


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
        {"PatientName": "Nguyen Van A"},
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

"""S3-AI-1 tests: Offline AI env locks, weights checksum manifest & verifier,
Windows CREATE_NO_WINDOW hardening in clinic_case_import, and setup_windows_nnunet_gpu.ps1
-WheelDir + nnunetv2==2.8.1 pin + CUDA fp16 matmul smoke probe (DoD #2, Opus Step 2 §A.2-A.4).
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "slicer" / "ImplantVN"
SCRIPTS = ROOT / "scripts"
for _p in (str(ROOT), str(EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import clinic_case_import as clinic  # noqa: E402
from ImplantVNLib.logic import real_segmentation as rseg  # noqa: E402
from ivn import mesh_io, seg_runner  # noqa: E402
from ivn.geom import phantom  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402

MANIFEST_JSON = ROOT / "config" / "models" / "dentalsegmentator_v100.json"
PS1_PATH = SCRIPTS / "setup_windows_nnunet_gpu.ps1"

S2_4_EXACT_15_KEYS = frozenset(
    {
        "case_id",
        "case_key",
        "volume_sha256",
        "meta_sha256",
        "input_sha256",
        "mask_sha256",
        "source",
        "review_status",
        "model_version",
        "device_used",
        "cuda_oom_fallback",
        "runtime_seconds",
        "voxels",
        "input_resampled_mm",
        "sinus",
    }
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _populate_dummy_weights(results_root: Path) -> dict[str, tuple[str, int]]:
    """Create canonical Dataset112_DentalSegmentator_v100 files and return {key: (sha256, bytes)}.

    Per Opus R-AI1-1: plans.json and dataset.json live in nnUNetTrainer__nnUNetPlans__3d_fullres/,
    NOT in fold_0/; ONLY checkpoint_final.pth lives in fold_0/.
    """
    ds_dir = results_root / "Dataset112_DentalSegmentator_v100"
    tr_dir = ds_dir / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    fold_dir = tr_dir / "fold_0"
    fold_dir.mkdir(parents=True, exist_ok=True)

    payloads: dict[str, tuple[Path, bytes]] = {
        "checkpoint_final.pth": (fold_dir / "checkpoint_final.pth", b"PT_WEIGHTS_BLOB_V100" * 16),
        "plans.json": (tr_dir / "plans.json", b'{"plans_name": "nnUNetPlans"}\n'),
        "dataset.json": (tr_dir / "dataset.json", b'{"labels": {"background": 0, "mandible": 2}}\n'),
    }
    digests: dict[str, tuple[str, int]] = {}
    for key, (target, raw) in payloads.items():
        target.write_bytes(raw)
        digests[key] = (hashlib.sha256(raw).hexdigest(), len(raw))
    return digests


def _write_pinned_manifest(
    manifest_out: Path,
    digests: dict[str, tuple[str, int]],
    *,
    pin_status: str | None = "PINNED",
) -> Path:
    doc = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    if pin_status is None:
        doc.pop("hash_pin_status", None)
    else:
        doc["hash_pin_status"] = pin_status
    for key, (sha_val, size_val) in digests.items():
        doc["files"][key]["sha256"] = sha_val
        doc["files"][key]["bytes"] = size_val
    manifest_out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return manifest_out


def _assert_no_secret_leaked(obj: Any, secrets: tuple[str, ...]) -> None:
    dumped = json.dumps(obj, ensure_ascii=False)
    for sec in secrets:
        assert sec not in dumped, f"Leaked sensitive host token {sec!r} in {dumped}"


# ---------------------------------------------------------------------------
# 1. Committed manifest schema & Opus §A.3-A.4 rulings (R-AI1-1, R-AI1-2, R-AI1-5)
# ---------------------------------------------------------------------------


def test_committed_dentalsegmentator_v100_manifest_matches_opus_rulings() -> None:
    assert MANIFEST_JSON.is_file()
    doc = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))

    # R-AI1-5: Both Zenodo concept record (10829674) and version record (10829675) stored & labelled
    assert doc["dataset_name"] == "Dataset112_DentalSegmentator_v100"
    assert doc["zenodo_concept_record"] == "10829674"
    assert doc["zenodo_version_record"] == "10829675"
    assert doc["zenodo_concept_doi"] == "10.5281/zenodo.10829674"
    assert doc["zenodo_version_doi"] == "10.5281/zenodo.10829675"

    # R-AI1-1: Canonical nnU-Net v2 layout + explicit dataset_fingerprint.json ignore note
    files = doc["files"]
    assert set(files) == {"checkpoint_final.pth", "plans.json", "dataset.json"}
    assert files["checkpoint_final.pth"]["relpath"] == (
        "nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth"
    )
    assert files["plans.json"]["relpath"] == "nnUNetTrainer__nnUNetPlans__3d_fullres/plans.json"
    assert files["dataset.json"]["relpath"] == "nnUNetTrainer__nnUNetPlans__3d_fullres/dataset.json"
    assert "fold_0" not in files["plans.json"]["relpath"]
    assert "fold_0" not in files["dataset.json"]["relpath"]
    assert "nnUNetTrainer__nnUNetPlans__3d_fullres/dataset_fingerprint.json" in doc["ignored_optional_files"]

    # §A.4 & R-AI1-2: Unverified against live Zenodo -> active sha256/bytes are null while
    # measured_local_copy records Opus's read-only Mac measurements verbatim (never guessed).
    assert doc["hash_pin_status"] == "MEASURED_LOCAL_COPY_UNVERIFIED_AGAINST_ZENODO"
    assert doc["zenodo_verified_by"] is None
    assert doc["zenodo_verified_at"] is None
    for key, entry in files.items():
        assert entry["sha256"] is None, f"{key} active sha256 must stay null until Zenodo MD5 cross-check"
        assert entry["bytes"] is None, f"{key} active bytes must stay null until Zenodo MD5 cross-check"

    arch_local = doc["archive"]["measured_local_copy"]
    assert arch_local["source_label"] == "measured_local_copy"
    assert arch_local["zenodo_md5_crosschecked"] is False
    assert arch_local["md5"] == "b71cd5230168d28a4f71b078265b76be"
    assert arch_local["md5"].startswith(doc["archive"]["third_party_md5_prefix"])
    assert arch_local["sha256"] == "bc5510cc93bc2100ab1faccb63512e09c1ca326c738b0a9939c074d82b38a4ac"
    assert arch_local["bytes"] == 229747861

    measured_files = doc["measured_local_copy"]["files"]
    assert measured_files["plans.json"]["sha256"] == (
        "74989aadef6110e9fda8bc4138fe4504eac038da9b2315cc25bfdf9e1f153767"
    )
    assert measured_files["plans.json"]["bytes"] == 11287
    assert measured_files["dataset.json"]["sha256"] == (
        "d2fdf28daef6da66a1ed8af68d27cef7ece76410a958f3827a3097ab6b787aa0"
    )
    assert measured_files["dataset.json"]["bytes"] == 283
    assert measured_files["checkpoint_final.pth"]["sha256"] == (
        "a3a91ae0f8d7ab403d8662e47d2f0bdf7fc51e7783b46632841274dff8266c32"
    )
    assert measured_files["checkpoint_final.pth"]["bytes"] == 247050939


# ---------------------------------------------------------------------------
# 2. build_subprocess_env offline & CUDA allocator locks + R-AI2-1 warning guard
# ---------------------------------------------------------------------------


def test_build_subprocess_env_sets_offline_locks_cuda_alloc_and_isolated_torch_home(
    tmp_path: Path,
) -> None:
    seg_home = tmp_path / "ImplantVN_seg"
    results_dir = seg_home / "nnUNet_results"
    cfg_seg = seg_runner.SegRunnerConfig(
        device="cuda",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version=seg_runner.DEFAULT_MODEL_VERSION,
        model_dir=results_dir,
    )
    dirty_base = {
        "PATH": "C:/Windows/System32",
        "PYTHONHOME": "C:/Slicer/lib/Python",
        "PYTHONPATH": "C:/Slicer/lib/Python/Lib",
        "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "0",
        "TORCH_HOME": "C:/Users/SharedGlobalTorch",
    }
    env_cuda = seg_runner.build_subprocess_env(cfg_seg, "cuda", base_env=dirty_base)
    assert env_cuda["PYTHONUTF8"] == "1"
    assert env_cuda["HF_HUB_OFFLINE"] == "1"
    assert env_cuda["TRANSFORMERS_OFFLINE"] == "1"
    assert env_cuda["NO_ALBUMENTATIONS_UPDATE"] == "1"
    assert env_cuda["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    # R-AI1-3: When model_dir is <seg_home>/nnUNet_results, TORCH_HOME resolves under seg_home
    assert env_cuda["TORCH_HOME"] == str(seg_home / "torch_cache")
    for stripped in ("PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE"):
        assert stripped not in env_cuda

    win_model = PureWindowsPath("D:", "ClinicModels", "weights_root")
    cfg_standalone = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache2",
        model_version=seg_runner.DEFAULT_MODEL_VERSION,
        model_dir=win_model,  # type: ignore[arg-type]
    )
    env_cpu = seg_runner.build_subprocess_env(cfg_standalone, "cpu", base_env={"PATH": "x"})
    assert env_cpu["HF_HUB_OFFLINE"] == "1"
    assert env_cpu["TRANSFORMERS_OFFLINE"] == "1"
    assert env_cpu["NO_ALBUMENTATIONS_UPDATE"] == "1"
    assert env_cpu["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert env_cpu["TORCH_HOME"] == str(win_model / "torch_cache")
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in env_cpu

    cfg_no_model = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache3",
        model_version=seg_runner.DEFAULT_MODEL_VERSION,
    )
    env_from_seghome = seg_runner.build_subprocess_env(
        cfg_no_model,
        "cpu",
        base_env={"PATH": "x", "IVN_SEG_HOME": str(seg_home)},
    )
    assert env_from_seghome["TORCH_HOME"] == str(seg_home / "torch_cache")

    env_minimal = seg_runner.build_subprocess_env(cfg_no_model, "mps", base_env={"PATH": "x"})
    assert "TORCH_HOME" not in env_minimal
    assert env_minimal["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
    assert env_minimal["HF_HUB_OFFLINE"] == "1"


def test_windows_pytorch_cuda_alloc_conf_warnings_never_trip_oom_classifiers() -> None:
    """Opus §A.2 item 4 / R-AI2-1 caveat: Windows allocator warnings must never trigger OOM."""
    win_warn_1 = "[W CUDACachingAllocator.cpp:312] Warning: expandable_segments not supported on this platform"
    win_warn_2 = (
        "UserWarning: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is ignored on Windows "
        "(used to mitigate CUDA out of memory / OOM fragmentation)"
    )

    # Non-OOM failures preceded by Windows allocator warnings must NOT classify as OOM
    assert seg_runner._failure_type(f"{win_warn_1}\n{win_warn_2}\nRuntimeError: invalid NIfTI header") is (
        seg_runner.SegmentationError
    )
    assert seg_runner._failure_type(f"{win_warn_2}\nRuntimeError: tensor dimension mismatch") is (
        seg_runner.SegmentationTensorError
    )

    diag_non_oom = clinic._segmentator_diagnostic(
        io.BytesIO(f"{win_warn_1}\n{win_warn_2}\nValueError: corrupt input\n".encode("utf-8"))
    )
    assert diag_non_oom == "Kiểm tra môi trường và bộ nhớ."

    diag_import_err = clinic._segmentator_diagnostic(
        io.BytesIO(f"{win_warn_2}\nModuleNotFoundError: No module named 'nnunetv2'\n".encode("utf-8"))
    )
    assert diag_import_err == "Thiếu hoặc không nạp được thư viện phụ thuộc."

    # Genuine PyTorch 2.4/2.5 OutOfMemoryError (which mentions PYTORCH_CUDA_ALLOC_CONF in its hint)
    # MUST still be classified as OOM!
    real_pytorch_oom = (
        f"{win_warn_1}\n"
        "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 512.00 MiB. "
        "GPU 0 has a total capacity of 8.00 GiB of which 42.00 MiB is free. "
        "If reserved memory is >> allocated memory try setting "
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation."
    )
    oom_cls = seg_runner._failure_type(real_pytorch_oom)
    assert oom_cls is seg_runner.SegmentationCudaOutOfMemory
    assert issubclass(oom_cls, seg_runner.SegmentationOutOfMemory)
    assert (
        clinic._segmentator_diagnostic(io.BytesIO(real_pytorch_oom.encode("utf-8")))
        == "Không đủ bộ nhớ (OOM)."
    )


# ---------------------------------------------------------------------------
# 3. verify_weights_manifest: PASS, UNPINNED, require_pinned, MISMATCH, MISSING, SYMLINK_REJECTED
# ---------------------------------------------------------------------------


def test_verify_weights_manifest_unpinned_and_unverified_rejected_when_require_pinned(
    tmp_path: Path,
) -> None:
    secret = "CLINIC_SECRET_HOST_USER_01"
    results_dir = tmp_path / secret / "nnUNet_results"
    digests = _populate_dummy_weights(results_dir)

    # Committed manifest (MEASURED_LOCAL_COPY_UNVERIFIED_AGAINST_ZENODO, null active hashes)
    rep_allow = seg_runner.verify_weights_manifest(results_dir, MANIFEST_JSON, require_pinned=False)
    assert rep_allow["status"] == "UNPINNED"
    assert rep_allow["ok"] is True
    assert rep_allow["pinned"] is False
    assert rep_allow["require_pinned"] is False
    assert set(rep_allow["files"]) == {"checkpoint_final.pth", "plans.json", "dataset.json"}
    _assert_no_secret_leaked(rep_allow, (secret, str(tmp_path)))

    rep_strict = seg_runner.verify_weights_manifest(results_dir, MANIFEST_JSON, require_pinned=True)
    assert rep_strict["status"] == "UNPINNED"
    assert rep_strict["ok"] is False
    assert rep_strict["pinned"] is False
    assert "UNPINNED_MANIFEST_REJECTED" in rep_strict["errors"]
    _assert_no_secret_leaked(rep_strict, (secret, str(tmp_path)))

    # Even if files[*].sha256 is populated, keeping hash_pin_status="MEASURED_LOCAL_COPY_UNVERIFIED_AGAINST_ZENODO"
    # keeps status="UNPINNED" (rejected under require_pinned=True for DoD #2) while STILL catching mismatches!
    unverified_with_hashes = _write_pinned_manifest(
        tmp_path / secret / "unverified_hashes.json",
        digests,
        pin_status="MEASURED_LOCAL_COPY_UNVERIFIED_AGAINST_ZENODO",
    )
    rep_unver = seg_runner.verify_weights_manifest(results_dir, unverified_with_hashes, require_pinned=True)
    assert rep_unver["status"] == "UNPINNED"
    assert rep_unver["ok"] is False
    assert rep_unver["pinned"] is False
    _assert_no_secret_leaked(rep_unver, (secret, str(tmp_path)))


def test_verify_weights_manifest_pass_mismatch_and_missing(tmp_path: Path) -> None:
    secret = "PRIVATE_DOCTOR_WORKSTATION_99"
    base = tmp_path / secret
    results_dir = base / "nnUNet_results"
    digests = _populate_dummy_weights(results_dir)
    pinned_manifest = _write_pinned_manifest(base / "pinned.json", digests, pin_status="PINNED")

    # 1. Exact SHA-256 + byte size match -> PASS (both via nnUNet_results and dataset subfolder)
    rep_pass = seg_runner.verify_weights_manifest(results_dir, pinned_manifest, require_pinned=True)
    assert rep_pass["status"] == "PASS"
    assert rep_pass["ok"] is True
    assert rep_pass["pinned"] is True
    assert rep_pass["errors"] == []
    _assert_no_secret_leaked(rep_pass, (secret, str(tmp_path)))

    rep_direct_ds = seg_runner.verify_weights_manifest(
        results_dir / "Dataset112_DentalSegmentator_v100",
        pinned_manifest,
        require_pinned=True,
    )
    assert rep_direct_ds["status"] == "PASS" and rep_direct_ds["ok"] is True

    # 2. Manifest with omitted hash_pin_status and real SHA-256s populated -> pinned PASS
    implicit_pinned = _write_pinned_manifest(base / "implicit_pinned.json", digests, pin_status=None)
    rep_implicit = seg_runner.verify_weights_manifest(results_dir, implicit_pinned, require_pinned=True)
    assert rep_implicit["status"] == "PASS" and rep_implicit["ok"] is True and rep_implicit["pinned"] is True

    # 3. Single-byte corruption (same byte length, wrong SHA-256) -> MISMATCH (fail closed)
    ckpt = (
        results_dir
        / "Dataset112_DentalSegmentator_v100"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres"
        / "fold_0"
        / "checkpoint_final.pth"
    )
    orig_bytes = ckpt.read_bytes()
    ckpt.write_bytes(b"X" + orig_bytes[1:])
    rep_bad_sha = seg_runner.verify_weights_manifest(results_dir, pinned_manifest, require_pinned=False)
    assert rep_bad_sha["status"] == "MISMATCH"
    assert rep_bad_sha["ok"] is False
    assert "SHA256_MISMATCH" in rep_bad_sha["errors"]
    assert rep_bad_sha["files"]["checkpoint_final.pth"]["status"] == "MISMATCH"
    _assert_no_secret_leaked(rep_bad_sha, (secret, str(tmp_path)))

    # 4. Byte-length mismatch -> MISMATCH (fail closed)
    ckpt.write_bytes(orig_bytes + b"EXTRA")
    rep_bad_size = seg_runner.verify_weights_manifest(results_dir, pinned_manifest, require_pinned=False)
    assert rep_bad_size["status"] == "MISMATCH"
    assert rep_bad_size["ok"] is False
    assert "BYTE_SIZE_MISMATCH" in rep_bad_size["errors"]
    _assert_no_secret_leaked(rep_bad_size, (secret, str(tmp_path)))

    # 5. Wrong layout trap (R-AI1-1): putting plans.json only in fold_0/ instead of trainer root -> MISSING
    ckpt.write_bytes(orig_bytes)
    plans_correct = (
        results_dir
        / "Dataset112_DentalSegmentator_v100"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres"
        / "plans.json"
    )
    plans_wrong = plans_correct.parent / "fold_0" / "plans.json"
    plans_wrong.write_bytes(plans_correct.read_bytes())
    plans_correct.unlink()
    rep_wrong_layout = seg_runner.verify_weights_manifest(results_dir, pinned_manifest, require_pinned=False)
    assert rep_wrong_layout["status"] == "MISSING"
    assert rep_wrong_layout["ok"] is False
    assert rep_wrong_layout["files"]["plans.json"]["status"] == "MISSING"
    _assert_no_secret_leaked(rep_wrong_layout, (secret, str(tmp_path)))

    # 6. Missing model_dir or missing manifest -> MISSING with zero path echo
    rep_missing_dir = seg_runner.verify_weights_manifest(base / "does_not_exist", pinned_manifest)
    assert rep_missing_dir["status"] == "MISSING" and rep_missing_dir["ok"] is False
    _assert_no_secret_leaked(rep_missing_dir, (secret, str(tmp_path)))

    rep_missing_man = seg_runner.verify_weights_manifest(results_dir, base / "no_manifest.json")
    assert rep_missing_man["status"] == "MISSING" and rep_missing_man["ok"] is False
    _assert_no_secret_leaked(rep_missing_man, (secret, str(tmp_path)))


def test_verify_weights_manifest_rejects_symlinks_and_ntfs_junctions_zero_path_echo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "SECRET_SYMLINK_CLINIC_HOST"
    real_root = tmp_path / secret / "real"
    results_dir = real_root / "nnUNet_results"
    digests = _populate_dummy_weights(results_dir)
    pinned_manifest = _write_pinned_manifest(real_root / "pinned.json", digests)

    def _mk_symlink(link: Path, target: Path, *, is_dir: bool = False) -> bool:
        try:
            link.symlink_to(target, target_is_directory=is_dir)
            return True
        except OSError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                return False
            raise

    link_model = tmp_path / secret / "linked_results"
    if _mk_symlink(link_model, results_dir, is_dir=True):
        rep = seg_runner.verify_weights_manifest(link_model, pinned_manifest)
        assert rep["status"] == "SYMLINK_REJECTED" and rep["ok"] is False
        _assert_no_secret_leaked(rep, (secret, str(tmp_path)))

    link_man = tmp_path / secret / "linked_manifest.json"
    if _mk_symlink(link_man, pinned_manifest, is_dir=False):
        rep = seg_runner.verify_weights_manifest(results_dir, link_man)
        assert rep["status"] == "SYMLINK_REJECTED" and rep["ok"] is False
        _assert_no_secret_leaked(rep, (secret, str(tmp_path)))

    isolated_results = tmp_path / secret / "leaf_link_results"
    _populate_dummy_weights(isolated_results)
    leaf_ckpt = (
        isolated_results
        / "Dataset112_DentalSegmentator_v100"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres"
        / "fold_0"
        / "checkpoint_final.pth"
    )
    outside_blob = tmp_path / secret / "outside_ckpt.pth"
    outside_blob.write_bytes(leaf_ckpt.read_bytes())
    leaf_ckpt.unlink()
    if _mk_symlink(leaf_ckpt, outside_blob, is_dir=False):
        rep = seg_runner.verify_weights_manifest(isolated_results, pinned_manifest)
        assert rep["status"] == "SYMLINK_REJECTED" and rep["ok"] is False
        _assert_no_secret_leaked(rep, (secret, str(tmp_path)))

    fold0 = (
        results_dir
        / "Dataset112_DentalSegmentator_v100"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres"
        / "fold_0"
    )
    orig_lstat = Path.lstat

    def fake_junction_lstat(self: Path):
        st = orig_lstat(self)
        if self == fold0:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_ino=st.st_ino,
                st_dev=st.st_dev,
                st_nlink=st.st_nlink,
                st_size=st.st_size,
                st_file_attributes=0x0410,
                st_reparse_tag=seg_runner._IO_REPARSE_TAG_MOUNT_POINT,
            )
        return st

    monkeypatch.setattr(Path, "lstat", fake_junction_lstat)
    rep_junc = seg_runner.verify_weights_manifest(results_dir, pinned_manifest)
    assert rep_junc["status"] == "SYMLINK_REJECTED" and rep_junc["ok"] is False
    _assert_no_secret_leaked(rep_junc, (secret, str(tmp_path)))


@pytest.mark.parametrize(
    "bad_manifest_text",
    [
        '{"hash_pin_status": "PINNED", "files": {"a.pth": {"sha256": null, "bytes": null}}}',
        '{"files": {"../escape.pth": {"sha256": null, "bytes": null}}}',
        '{"files": {"a.pth": {"relpath": "C:/Windows/win.ini", "sha256": null, "bytes": null}}}',
        '{"files": {"a.pth": {"sha256": "NOT_64_HEX", "bytes": 10}}}',
        '{"files": {"a.pth": {"sha256": null, "bytes": true}}}',
        '{"files": {}, "hash_pin_status": "UNPINNED"}',
        '{"files": {"a.pth": {"sha256": null, "bytes": null}}, "x": NaN}',
        '{"files": {"a.pth": {"sha256": null, "bytes": null}}, "dup": 1, "dup": 2}',
    ],
)
def test_verify_weights_manifest_rejects_malformed_schema_zero_path_echo(
    tmp_path: Path,
    bad_manifest_text: str,
) -> None:
    secret = "SECRET_MANIFEST_DIR_777"
    sub = tmp_path / secret
    sub.mkdir(parents=True, exist_ok=True)
    man = sub / "bad_manifest.json"
    man.write_text(bad_manifest_text, encoding="utf-8")
    with pytest.raises(seg_runner.SegmentationError) as exc_info:
        seg_runner.verify_weights_manifest(sub, man)
    assert secret not in str(exc_info.value)
    assert str(tmp_path) not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 4. real_segmentation wiring + strict S2-4 15-key seg_meta.json preservation
# ---------------------------------------------------------------------------


def test_real_segmentation_enforces_pinned_manifest_and_preserves_s2_4_15_key_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_cases"))
    dcm_dir = tmp_path / "dcm"
    phantom.write_phantom(
        dcm_dir,
        spacing=(2.0, 2.5, 3.0),
        noise_sd=0,
        row_dir=(0, 1, 0),
        col_dir=(-1, 0, 0),
    )
    ios_path = tmp_path / "arch.stl"
    v = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    mesh_io.write_mesh(ios_path, v, f)
    bundle = clinic.import_clinic_case(dcm_dir, ios_path, "lower", 46)

    secret = "SECRET_SEG_HOME_CLINIC"
    seg_home = tmp_path / secret
    digests = _populate_dummy_weights(seg_home / "nnUNet_results")
    pinned_manifest = _write_pinned_manifest(seg_home / "pinned_manifest.json", digests)

    def fake_runner(vol: Volume, _dev: str, _cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        out = np.zeros(vol.data.shape, dtype=np.uint8)
        out[vol.data == 1200] = 2  # mandible
        out[vol.data == 300] = 4   # lower_teeth
        return out

    # 1. Tampered weights fail closed BEFORE running segmentation, with zero path echo
    plans_file = (
        seg_home
        / "nnUNet_results"
        / "Dataset112_DentalSegmentator_v100"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres"
        / "plans.json"
    )
    orig_plans = plans_file.read_bytes()
    plans_file.write_bytes(b'{"tampered": true}\n')
    with pytest.raises(rseg.SegmentationUnavailable) as exc_mismatch:
        rseg.run_real_segmentation(
            bundle.case_key,
            seg_home=seg_home,
            runner_fn=fake_runner,
            manifest_path=pinned_manifest,
        )
    assert secret not in str(exc_mismatch.value)
    assert not (bundle.out_dir / "seg.npz").exists()

    # 2. Unpinned / unverified manifest rejected when require_pinned_weights=True
    plans_file.write_bytes(orig_plans)
    with pytest.raises(rseg.SegmentationUnavailable) as exc_unpinned:
        rseg.run_real_segmentation(
            bundle.case_key,
            seg_home=seg_home,
            runner_fn=fake_runner,
            manifest_path=MANIFEST_JSON,
            require_pinned_weights=True,
        )
    assert secret not in str(exc_unpinned.value)

    # 3. Valid pinned manifest passes and writes EXACT 15-key S2-4 seg_meta.json
    saved_meta = rseg.run_real_segmentation(
        bundle.case_key,
        seg_home=seg_home,
        runner_fn=fake_runner,
        manifest_path=pinned_manifest,
        require_pinned_weights=True,
    )
    assert set(saved_meta.keys()) == S2_4_EXACT_15_KEYS
    on_disk_meta = json.loads((bundle.out_dir / "seg_meta.json").read_text(encoding="utf-8"))
    assert set(on_disk_meta.keys()) == S2_4_EXACT_15_KEYS
    assert on_disk_meta["review_status"] == "draft_ai"


# ---------------------------------------------------------------------------
# 5. clinic_case_import Windows CREATE_NO_WINDOW hardening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("win_mode", ["sys_platform_win32", "os_name_nt"])
def test_clinic_case_import_spawns_slicer_python_with_create_no_window_on_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    win_mode: str,
) -> None:
    monkeypatch.setenv("SLICER_HOME", str(tmp_path / "Slicer 5.8.1"))
    monkeypatch.setattr(
        rseg,
        "_segmentator_paths",
        lambda _home: {"exe": tmp_path / "nnUNetv2_predict.exe", "results": tmp_path / "nnUNet_results"},
    )
    if win_mode == "sys_platform_win32":
        monkeypatch.setattr(clinic.sys, "platform", "win32")
    else:
        monkeypatch.setattr(
            clinic,
            "os",
            SimpleNamespace(
                name="nt",
                pathsep=";",
                environ=dict(os.environ),
            ),
        )

    captured: dict[str, Any] = {}

    class _FakeChild:
        pid = 9876
        returncode = 0

        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            captured["cmd"] = list(cmd)
            captured["kwargs"] = dict(kwargs)
            self.stderr = io.BytesIO(b"")

        def __enter__(self) -> _FakeChild:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(clinic.subprocess, "Popen", _FakeChild)
    clinic._run_segmentator("clinic_lower_" + "a" * 32, tmp_path / "seg_home", None)

    assert captured["cmd"][0].endswith("python-real.exe")
    kwargs = captured["kwargs"]
    assert "start_new_session" not in kwargs
    flags = kwargs["creationflags"]
    assert flags & 0x08000000, "CREATE_NO_WINDOW (0x08000000) must be set on Windows"
    assert flags & 0x00000200, "CREATE_NEW_PROCESS_GROUP (0x00000200) must be preserved for taskkill /T"


# ---------------------------------------------------------------------------
# 6. setup_windows_nnunet_gpu.ps1: -WheelDir, nnunetv2==2.8.1 pin, fp16 probe & ASCII/CRLF
# ---------------------------------------------------------------------------


def _extract_ps1_probe_code(ps_text: str) -> str:
    match = re.search(r"\$ProbeCode = @'\n(.*?)\n'@\n", ps_text, re.DOTALL)
    assert match is not None, "$ProbeCode must remain a single-quoted literal here-string"
    return match.group(1)


def _write_tensor_capable_stub_torch(root: Path) -> Path:
    pkg = root / "torch"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        textwrap.dedent(
            """
            import json
            import os

            __version__ = '2.5.1+cu124'
            float16 = 'float16'
            _cfg = json.loads(os.environ['IVN_STUB_TORCH_FP16'])

            class _Version:
                cuda = '12.4'

            version = _Version()

            class _Scalar:
                def __init__(self, val):
                    self._v = val

                def item(self):
                    return self._v

            class _Matrix:
                def __init__(self, rows, cols, fill):
                    self.rows = rows
                    self.cols = cols
                    self.fill = fill

                def __getitem__(self, idx):
                    return _Scalar(self.fill)

            def ones(shape, dtype=None, device=None):
                if device != 'cuda' or dtype != float16:
                    raise RuntimeError('expected fp16 cuda tensor')
                if _cfg.get('fail_alloc'):
                    raise RuntimeError('CUDA error: no kernel image is available for execution on the device')
                return _Matrix(shape[0], shape[1], 1.0)

            def matmul(lhs, rhs):
                if _cfg.get('fail_matmul'):
                    raise RuntimeError('CUBLAS_STATUS_EXECUTION_FAILED')
                val = float(_cfg.get('matmul_value', lhs.cols * lhs.fill * rhs.fill))
                return _Matrix(lhs.rows, rhs.cols, val)

            class cuda:
                @staticmethod
                def is_available():
                    return bool(_cfg['available'])

                @staticmethod
                def get_arch_list():
                    return list(_cfg['archs'])

                @staticmethod
                def get_device_capability(index=0):
                    return tuple(_cfg['cap'])

                @staticmethod
                def synchronize():
                    if _cfg.get('fail_sync'):
                        raise RuntimeError('CUDA kernel launch failed')
            """
        ),
        encoding="utf-8",
    )
    return root


def _exec_ps1_probe(stub_root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    ps_text = PS1_PATH.read_bytes().decode("ascii").replace("\r\n", "\n")
    code = _extract_ps1_probe_code(ps_text)
    assert '"' not in code, "Embedded double quotes are mangled by Windows PowerShell 5.1"
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        env={
            **os.environ,
            "PYTHONPATH": str(stub_root),
            "IVN_STUB_TORCH_FP16": json.dumps(cfg),
            "PYTHONUTF8": "1",
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_setup_windows_nnunet_gpu_ps1_wheeldir_nnunet_pin_fp16_probe_and_ascii_crlf_hygiene(
    tmp_path: Path,
) -> None:
    raw = PS1_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM breaks Windows PowerShell 5.1 / cmd"
    decoded = raw.decode("ascii")
    assert b"\r\n" in raw
    assert raw.replace(b"\r\n", b"").count(b"\n") == 0, "Must use strict CRLF line endings"
    assert raw.count(b"\r") == raw.count(b"\r\n")

    ps_text = decoded.replace("\r\n", "\n")
    for required in (
        '[string]$WheelDir = ""',
        '$NnUNetPackage = "nnunetv2==2.8.1"',
        "pip install nnunetv2==2.8.1",
        "--no-index --find-links $WheelDir $NnUNetPackage",
        "--no-index --find-links $WheelDir torch torchvision",
        '$env:PIP_NO_INDEX = "1"',
        "Test-ReparseInChain $WheelDir",
        '$env:HF_HUB_OFFLINE = "1"',
        '$env:TRANSFORMERS_OFFLINE = "1"',
        '$env:NO_ALBUMENTATIONS_UPDATE = "1"',
        '$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"',
        "fp16_matmul_ok",
        "$CheckFp16Ok",
    ):
        assert required in ps_text, f"Missing {required!r} in setup_windows_nnunet_gpu.ps1"

    # R-AI1-4: torch and torchvision must NOT have an invented version pin before Windows RTX run
    assert re.search(r"\btorch==\d", ps_text) is None
    assert re.search(r"\btorchvision==\d", ps_text) is None

    stub = _write_tensor_capable_stub_torch(tmp_path / "stub_torch")

    # 1. RTX 3060 (sm_86) with compiled arch + working fp16 matmul -> PASS
    rtx3060 = _exec_ps1_probe(
        stub,
        {"available": True, "cap": [8, 6], "archs": ["sm_75", "sm_80", "sm_86"]},
    )
    assert rtx3060["cuda_available"] is True
    assert rtx3060["device_arch"] == "sm_86"
    assert rtx3060["fp16_matmul_ok"] is True
    assert rtx3060["gpu_arch_supported"] is True

    # 2. RTX 4070 (sm_89) relying on PTX JIT (sm_89 omitted from arch list, fp16 kernel succeeds) -> PASS
    rtx4070_ptx = _exec_ps1_probe(
        stub,
        {"available": True, "cap": [8, 9], "archs": ["sm_75", "sm_80", "sm_86", "compute_86"]},
    )
    assert rtx4070_ptx["device_arch"] == "sm_89"
    assert rtx4070_ptx["fp16_matmul_ok"] is True
    assert rtx4070_ptx["gpu_arch_supported"] is True

    # 3. RTX 4070 where PTX/kernel execution fails at runtime -> FAIL CLOSED
    rtx4070_broken_ptx = _exec_ps1_probe(
        stub,
        {"available": True, "cap": [8, 9], "archs": ["sm_86", "sm_89"], "fail_alloc": True},
    )
    assert rtx4070_broken_ptx["fp16_matmul_ok"] is False
    assert rtx4070_broken_ptx["fp16_error"] == "RuntimeError"
    assert rtx4070_broken_ptx["gpu_arch_supported"] is False

    # 4. Pre-Turing GPU (sm_61 < 7.5) -> FAIL CLOSED
    pascal = _exec_ps1_probe(
        stub,
        {"available": True, "cap": [6, 1], "archs": ["sm_61", "sm_86"]},
    )
    assert pascal["fp16_matmul_ok"] is False
    assert pascal["gpu_arch_supported"] is False


# ---------------------------------------------------------------------------
# 7. Adversarial pre-audit regressions (hash_pin_status, traversal, dangling
#    symlinks, Windows Py3.9 reparse attr, taskkill CREATE_NO_WINDOW, env case)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status_val", ["DRAFT", "NOT_PINNED", "PENDING", "MEASURED_LOCAL_COPY", "pinned"])
def test_verify_weights_manifest_non_pinned_status_allowlist_never_reports_pass(
    tmp_path: Path,
    status_val: str,
) -> None:
    results_dir = tmp_path / "nnUNet_results"
    digests = _populate_dummy_weights(results_dir)
    man = _write_pinned_manifest(tmp_path / f"status_{status_val}.json", digests, pin_status=status_val)
    rep = seg_runner.verify_weights_manifest(results_dir, man, require_pinned=True)
    assert rep["status"] == "UNPINNED"
    assert rep["pinned"] is False
    assert rep["ok"] is False
    assert "UNPINNED_MANIFEST_REJECTED" in rep["errors"]
    assert all(entry["status"] == "UNPINNED" for entry in rep["files"].values())


def test_verify_weights_manifest_missing_bytes_with_sha_cannot_pass(tmp_path: Path) -> None:
    results_dir = tmp_path / "nnUNet_results"
    digests = _populate_dummy_weights(results_dir)
    man = _write_pinned_manifest(tmp_path / "no_bytes.json", digests, pin_status=None)
    doc = json.loads(man.read_text(encoding="utf-8"))
    doc["files"]["plans.json"]["bytes"] = None
    man.write_text(json.dumps(doc), encoding="utf-8")

    rep = seg_runner.verify_weights_manifest(results_dir, man, require_pinned=True)
    assert rep["status"] == "UNPINNED"
    assert rep["pinned"] is False
    assert rep["ok"] is False
    assert rep["files"]["plans.json"]["status"] == "UNPINNED"


@pytest.mark.parametrize(
    "bad_manifest_text",
    [
        '{"dataset_name": "..", "files": {"a.pth": {"sha256": null, "bytes": null}}}',
        '{"dataset_name": ".", "files": {"a.pth": {"sha256": null, "bytes": null}}}',
        '{"dataset_name": "C:evil", "files": {"a.pth": {"sha256": null, "bytes": null}}}',
        '{"files": {"a/b/": {"sha256": null, "bytes": null}}}',
        '{"files": {"plans.json.": {"sha256": null, "bytes": null}}}',
        '{"files": {"plans.json ": {"sha256": null, "bytes": null}}}',
        '{"files": {"a": {"relpath": "same.pth", "sha256": null, "bytes": null}, "b": {"relpath": "same.pth", "sha256": null, "bytes": null}}}',
    ],
)
def test_verify_weights_manifest_rejects_traversal_and_duplicate_relpaths(
    tmp_path: Path,
    bad_manifest_text: str,
) -> None:
    secret = "SECRET_TRAVERSAL_DIR_88"
    sub = tmp_path / secret
    sub.mkdir(parents=True, exist_ok=True)
    man = sub / "bad.json"
    man.write_text(bad_manifest_text, encoding="utf-8")
    with pytest.raises(seg_runner.SegmentationError) as exc_info:
        seg_runner.verify_weights_manifest(sub, man)
    assert secret not in str(exc_info.value)
    assert str(tmp_path) not in str(exc_info.value)


def test_verify_weights_manifest_rejects_oversized_manifest(tmp_path: Path) -> None:
    secret = "SECRET_OVERSIZED_99"
    sub = tmp_path / secret
    sub.mkdir(parents=True, exist_ok=True)
    man = sub / "huge.json"
    man.write_bytes(b" " * (seg_runner._MAX_WEIGHTS_MANIFEST_BYTES + 1))
    with pytest.raises(seg_runner.SegmentationError) as exc_info:
        seg_runner.verify_weights_manifest(sub, man)
    assert secret not in str(exc_info.value)


def test_symlink_before_dotdot_and_dangling_links_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "SECRET_DOTDOT_LINK"
    base = tmp_path / secret
    real_dir = base / "real"
    results_dir = real_dir / "nnUNet_results"
    digests = _populate_dummy_weights(results_dir)
    pinned = _write_pinned_manifest(base / "pinned.json", digests)
    evil_link = base / "evil_link"
    try:
        evil_link.symlink_to(real_dir, target_is_directory=True)
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable")
        raise

    via_dotdot = evil_link / ".." / "real" / "nnUNet_results"
    assert seg_runner._path_chain_has_symlink(via_dotdot) is True
    rep = seg_runner.verify_weights_manifest(via_dotdot, pinned)
    assert rep["status"] == "SYMLINK_REJECTED" and rep["ok"] is False
    _assert_no_secret_leaked(rep, (secret, str(tmp_path)))

    # Dangling symlink at DEFAULT_WEIGHTS_MANIFEST must fail closed, never return None
    dangling_man = base / "dangling_manifest.json"
    dangling_man.symlink_to(base / "does_not_exist.json")
    monkeypatch.setattr(rseg, "DEFAULT_WEIGHTS_MANIFEST", dangling_man)
    with pytest.raises(rseg.SegmentationUnavailable) as exc_man:
        rseg.check_weights_integrity(results_dir, manifest_path=None, require_pinned=False)
    assert "symlink" in str(exc_man.value).lower()
    assert secret not in str(exc_man.value)

    # Dangling symlink at seg_home / nnUNet_results must hit symlink rejection in _segmentator_paths
    dangling_seg = base / "dangling_seg_home"
    (dangling_seg / "venv" / "bin").mkdir(parents=True)
    fake_exe = dangling_seg / "venv" / "bin" / "nnUNetv2_predict"
    fake_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_exe.chmod(0o755)
    (dangling_seg / "nnUNet_results").symlink_to(base / "missing_results_target", target_is_directory=True)
    with pytest.raises(rseg.SegmentationUnavailable) as exc_seg:
        rseg._segmentator_paths(dangling_seg, platform="darwin")
    assert "symlink" in str(exc_seg.value).lower()
    assert secret not in str(exc_seg.value)


def test_real_segmentation_detects_win_py39_reparse_attribute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "junction_target"
    target.mkdir()
    orig_lstat = Path.lstat

    def fake_lstat(self: Path):
        st = orig_lstat(self)
        if self == target:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_file_attributes=0x0410,
                st_reparse_tag=0,
            )
        return st

    monkeypatch.setattr(rseg, "_IS_JUNCTION", None)
    monkeypatch.setattr(Path, "lstat", fake_lstat)
    assert rseg._is_symlink_or_junction(target) is True


def test_build_subprocess_env_strips_lowercase_offline_and_torch_home_keys(tmp_path: Path) -> None:
    cfg = seg_runner.SegRunnerConfig(
        device="cuda",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version=seg_runner.DEFAULT_MODEL_VERSION,
        model_dir=tmp_path / "ImplantVN_seg" / "nnUNet_results",
    )
    dirty = {
        "PATH": "C:/Windows/System32",
        "hf_hub_offline": "0",
        "transformers_offline": "0",
        "no_albumentations_update": "0",
        "pytorch_cuda_alloc_conf": "max_split_size_mb:16",
        "torch_home": "C:/Shared",
    }
    env = seg_runner.build_subprocess_env(cfg, "cuda", base_env=dirty)
    for low_key in ("hf_hub_offline", "transformers_offline", "no_albumentations_update", "pytorch_cuda_alloc_conf", "torch_home"):
        assert low_key not in env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["NO_ALBUMENTATIONS_UPDATE"] == "1"
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert env["TORCH_HOME"] == str(tmp_path / "ImplantVN_seg" / "torch_cache")


def test_terminate_process_tree_passes_create_no_window_to_taskkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured["cmd"] = list(cmd)
        captured["kwargs"] = dict(kwargs)
        return subprocess.CompletedProcess(cmd, 0)

    class _FakeProc:
        pid = 12345

        def kill(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(seg_runner.sys, "platform", "win32")
    monkeypatch.setattr(seg_runner.subprocess, "run", fake_run)
    seg_runner.terminate_process_tree(_FakeProc())  # type: ignore[arg-type]
    assert captured["kwargs"].get("creationflags", 0) & 0x08000000


def test_ps1_sets_torch_home_and_verifies_canonical_r_ai1_1_weights_layout() -> None:
    ps_text = PS1_PATH.read_bytes().decode("ascii").replace("\r\n", "\n")
    for required in (
        '$env:TORCH_HOME = Join-Path $SegHome "torch_cache"',
        '$TrainerDir = Join-Path $DatasetDir "nnUNetTrainer__nnUNetPlans__3d_fullres"',
        '$Fold0Dir = Join-Path $TrainerDir "fold_0"',
        '$PlansFile = Join-Path $TrainerDir "plans.json"',
        '$DatasetFile = Join-Path $TrainerDir "dataset.json"',
        '$CheckpointFile = Join-Path $Fold0Dir "checkpoint_final.pth"',
        "Test-IsReparsePoint $PlansFile",
        "Test-IsReparsePoint $DatasetFile",
        "Test-IsReparsePoint $CheckpointFile",
        "Test-IsReparsePoint $OfflinePipWheel.FullName",
    ):
        assert required in ps_text, f"Missing {required!r} in setup_windows_nnunet_gpu.ps1"


# ---------------------------------------------------------------------------
# 8. Python 3.9 AST compatibility & zero bare except / broad except: pass
# ---------------------------------------------------------------------------


def test_python39_ast_and_zero_bare_except_pass() -> None:
    targets = (
        "ivn/seg_runner.py",
        "slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py",
        "slicer/ImplantVN/ImplantVNLib/logic/clinic_case_import.py",
        "tests/test_s3_ai_1_weights_offline.py",
    )
    for rel in targets:
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"{rel}:{node.lineno} contains bare 'except:'"
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    exc_name = ast.unparse(node.type)
                    assert exc_name not in ("Exception", "BaseException"), (
                        f"{rel}:{node.lineno} contains broad 'except {exc_name}: pass'"
                    )

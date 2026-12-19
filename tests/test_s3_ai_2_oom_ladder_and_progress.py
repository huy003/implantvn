"""S3-AI-2 tests: Opus Step 2 3-rung CUDA OOM ladder (--not_on_device),
split Host vs CUDA OOM errors, inference_profile cache guard, sanitized progress_cb
+ progress.jsonl cleanup, and ChairsidePanel progress / cancelling UI (DoD #2, R-AI2-1..R-AI2-8).
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "slicer" / "ImplantVN"
for _p in (str(ROOT), str(EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import clinic_case_import as clinic  # noqa: E402
from ImplantVNLib.logic import real_sample as rs  # noqa: E402
from ImplantVNLib.logic import real_segmentation as rseg  # noqa: E402
from ImplantVNLib.ui import chairside_panel as cp  # noqa: E402
from ivn import mesh_io, seg_runner  # noqa: E402
from ivn.geom import phantom  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.geom.grid import assert_affine_matches  # noqa: E402
from tests.test_seg_runner import _write_label_nifti_gz  # noqa: E402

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


def _make_volume(series_uid: str = "IVN-S3-AI-2-SYNTH") -> Volume:
    data = np.zeros((10, 10, 10), dtype=np.float32)
    data[2:8, 2:8, 2:8] = 1200.0
    affine = np.array(
        [
            [0.5, 0.0, 0.0, -10.0],
            [0.0, 0.5, 0.0, -20.0],
            [0.0, 0.0, 0.5, -5.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return Volume(
        data=data,
        affine=affine,
        spacing=(0.5, 0.5, 0.5),
        series_uid=series_uid,
    )


def _make_labels_with_tiny_canal_and_island(shape: tuple[int, int, int]) -> np.ndarray:
    """Fixture containing:
    - label 2 (mandible): large block + tiny isolated 1-voxel island (removed by island filter)
    - label 5 (mandibular_canal): tiny isolated 2-voxel component (MUST survive island filter!)
    """
    raw = np.zeros(shape, dtype=np.uint8)
    raw[2:7, 2:7, 2:7] = 2  # 125 voxels * 0.125 mm^3 = 15.625 mm^3 (kept at min_vol=1.0)
    raw[0, 0, 0] = 2        # 1 voxel * 0.125 mm^3 = 0.125 mm^3 (removed at min_vol=1.0)
    raw[9, 9, 8:10] = 5     # 2 voxels * 0.125 mm^3 = 0.25 mm^3 (MUST survive!)
    raw[1, 8:10, 1:3] = 4   # 4 voxels lower_teeth (0.5 mm^3)
    return raw


def _make_clinic_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> rs.RealSampleBundle:
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic_store"))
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
    return clinic.import_clinic_case(dcm_dir, ios_path, "lower", 46)


def _assert_sanitized_event_strict(ev: dict[str, Any], forbidden_tokens: tuple[str, ...] = ()) -> None:
    assert set(ev.keys()) == {"stage", "pct", "elapsed_s"}
    assert type(ev["stage"]) is str and ev["stage"] in seg_runner.PROGRESS_STAGES
    if ev["pct"] is not None:
        assert type(ev["pct"]) is int and 0 <= ev["pct"] <= 100
    assert isinstance(ev["elapsed_s"], (int, float)) and not isinstance(ev["elapsed_s"], bool)
    assert np.isfinite(ev["elapsed_s"]) and ev["elapsed_s"] >= 0.0
    # Strictly zero string fields other than the fixed stage enum
    for k, val in ev.items():
        if k != "stage":
            assert not isinstance(val, (str, bytes)), f"Unexpected string field {k!r}={val!r}"
    blob = json.dumps(ev)
    for tok in forbidden_tokens:
        assert tok not in blob, f"Leaked {tok!r} in progress event {blob}"


# ---------------------------------------------------------------------------
# 1. R-AI2-1: Split CUDA vs Host RAM OOM errors + warning immunity
# ---------------------------------------------------------------------------


def test_r_ai2_1_split_oom_hierarchy_and_classifiers() -> None:
    assert issubclass(seg_runner.SegmentationCudaOutOfMemory, seg_runner.SegmentationOutOfMemory)
    assert issubclass(seg_runner.SegmentationHostOutOfMemory, seg_runner.SegmentationOutOfMemory)
    assert seg_runner.SegmentationCudaOutOfMemory is not seg_runner.SegmentationHostOutOfMemory

    cuda_msgs = (
        "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 256.00 MiB",
        "RuntimeError: CUDA out of memory",
        "RuntimeError: CUDA OOM",
        "RuntimeError: CUBLAS_STATUS_ALLOC_FAILED",
        "RuntimeError: CUDNN_STATUS_ALLOC_FAILED",
    )
    for msg in cuda_msgs:
        cls = seg_runner._failure_type(msg)
        assert cls is seg_runner.SegmentationCudaOutOfMemory, msg
        assert issubclass(cls, seg_runner.SegmentationOutOfMemory)

    host_msgs = (
        "MemoryError",
        "MemoryError: Unable to allocate 16.0 GiB for an array",
        "OSError: [Errno 12] Cannot allocate memory",
        "std::bad_alloc",
        "RuntimeError: Segmentation export worker died. It was likely killed by your OS because of insufficient available CPU RAM.",
        "RuntimeError: Out of memory",  # ambiguous non-CUDA OOM fails closed as host RAM
    )
    for msg in host_msgs:
        cls = seg_runner._failure_type(msg)
        assert cls is seg_runner.SegmentationHostOutOfMemory, msg
        assert issubclass(cls, seg_runner.SegmentationOutOfMemory)

    # Windows PYTORCH_CUDA_ALLOC_CONF warning text must NEVER trip either OOM classifier
    win_warn = (
        "UserWarning: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is ignored on Windows "
        "(used to mitigate CUDA out of memory / OOM fragmentation)\n"
        "RuntimeError: corrupt NIfTI magic"
    )
    assert seg_runner._failure_type(win_warn) is seg_runner.SegmentationError
    assert clinic._segmentator_diagnostic(io.BytesIO(win_warn.encode("utf-8"))) == (
        "Kiểm tra môi trường và bộ nhớ."
    )
    assert "RAM" in clinic._segmentator_diagnostic(io.BytesIO(b"OSError: Cannot allocate memory\n"))
    assert "OOM" in clinic._segmentator_diagnostic(io.BytesIO(b"MemoryError\n"))


@pytest.mark.parametrize(
    "exc",
    [
        MemoryError("host ram exhausted"),
        RuntimeError("MemoryError: unable to allocate array"),
        OSError(12, "Cannot allocate memory"),
        RuntimeError("Segmentation export worker died: insufficient available CPU RAM."),
    ],
)
def test_r_ai2_1_host_ram_oom_never_retries_not_on_device_or_cpu(
    tmp_path: Path, exc: BaseException
) -> None:
    vol = _make_volume("IVN-HOST-OOM")
    calls: list[tuple[str, tuple[str, ...]]] = []

    def fail_host(_vol: Volume, dev: str, cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        calls.append((dev, cfg.extra_args))
        raise exc

    cfg = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
    )
    with pytest.raises(seg_runner.SegmentationHostOutOfMemory) as err:
        seg_runner.run_segmentation(vol, cfg, runner_fn=fail_host, cuda_available=True)
    # Must fail closed on attempt 1 (NO --not_on_device retry, NO CPU retry!)
    assert calls == [("cuda", ())]
    assert "RAM" in str(err.value)
    assert "CPU" in str(err.value)


# ---------------------------------------------------------------------------
# 2. R-AI2-2, R-AI2-3, R-AI2-5: 3-rung ladder, -step_size 0.5, invariants & 15-key seg_meta
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("succeed_stage", [0, 1, 2])
def test_r_ai2_2_3_5_ladder_stages_0_1_2_invariants_and_argv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    succeed_stage: int,
) -> None:
    vol = _make_volume(f"IVN-LADDER-{succeed_stage}")
    raw = _make_labels_with_tiny_canal_and_island(vol.data.shape)
    seen_cmds: list[list[str]] = []
    events: list[dict[str, Any]] = []

    class _LadderProc:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            idx = len(seen_cmds)
            seen_cmds.append(list(cmd))
            self.pid = 0
            if idx < succeed_stage:
                self.returncode = 1
                self.stdout = io.BytesIO(b"")
                self.stderr = io.BytesIO(
                    b"torch.cuda.OutOfMemoryError: CUDA out of memory\n"
                )
            else:
                out_dir = Path(cmd[cmd.index("-o") + 1])
                _write_label_nifti_gz(raw, vol.affine, out_dir / "volume.nii.gz")
                self.returncode = 0
                out_msg = b"Predicting: 100%|####| 1/1\n"
                if idx == 0:
                    out_msg = (
                        seg_runner.NNUNET_INTERNAL_CPU_RESULTS_PHRASE.encode("utf-8")
                        + b" SECRET_USER_PATH=/Users/DrSecret/cbct.nii.gz\n"
                        + out_msg
                    )
                self.stdout = io.BytesIO(out_msg)
                self.stderr = io.BytesIO(b"")

        def poll(self) -> int:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode

    monkeypatch.setattr(seg_runner.subprocess, "Popen", _LadderProc)
    cfg = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / f"cache_{succeed_stage}",
        model_version="v1",
    )
    res = seg_runner.run_segmentation(
        vol,
        cfg,
        cuda_available=True,
        island_filter_min_volume_mm3=1.0,
        progress_cb=events.append,
    )

    assert len(seen_cmds) == succeed_stage + 1
    for idx, cmd in enumerate(seen_cmds):
        step_idx = cmd.index("-step_size")
        assert cmd[step_idx + 1] == "0.5", f"Attempt {idx} mutated -step_size: {cmd}"
        assert "--disable_tta" in cmd
        if idx == 0:
            assert cmd[cmd.index("-device") + 1] == "cuda"
            assert "--not_on_device" not in cmd
        elif idx == 1:
            assert cmd[cmd.index("-device") + 1] == "cuda"
            assert cmd.count("--not_on_device") == 1
        elif idx == 2:
            assert cmd[cmd.index("-device") + 1] == "cpu"
            assert "--not_on_device" not in cmd

    # Metadata invariants
    assert res.metadata["review_status"] == "draft_ai"
    assert res.metadata["ladder_stage_reached"] == succeed_stage
    assert res.metadata["sinus_segmented"] is False
    assert "sinus" not in res.labels
    assert res.metadata["cuda_oom_fallback"] is (succeed_stage == 2)
    assert res.device_used == ("cpu" if succeed_stage == 2 else "cuda")
    if succeed_stage == 0:
        assert res.metadata["nnunet_internal_results_on_cpu"] is True
        # Raw phrase / secret path must NEVER be echoed into warnings or metadata!
        assert "SECRET_USER_PATH" not in json.dumps(res.metadata)
        assert "DrSecret" not in json.dumps(res.metadata)
    else:
        assert res.metadata["nnunet_internal_results_on_cpu"] is False

    # Island filter invariants: label 5 (tiny isolated canal) MUST survive; mandible island removed
    assert np.array_equal(res.labels["mandibular_canal"].data, raw == 5)
    assert int(res.labels["mandibular_canal"].data.sum()) == 2
    assert bool(res.labels["mandible"].data[0, 0, 0]) is False
    assert int(res.labels["mandible"].data.sum()) == 125
    assert "mandibular_canal" not in res.metadata["island_filtered_labels"]
    for name, lm in res.labels.items():
        assert_affine_matches(lm.affine, vol.affine, name=name)

    # Progress event invariants
    stages_seen = [ev["stage"] for ev in events]
    for ev in events:
        _assert_sanitized_event_strict(ev, ("SECRET_USER_PATH", "DrSecret"))
    if succeed_stage >= 1:
        assert "retry_not_on_device" in stages_seen
    if succeed_stage == 2:
        assert "retry_cpu" in stages_seen


def test_r_ai2_2_explicit_cuda_stops_after_stage_1_never_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vol = _make_volume("IVN-EXPLICIT-CUDA")
    seen_cmds: list[list[str]] = []

    class _AlwaysCudaOomProc:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            seen_cmds.append(list(cmd))
            self.pid = 0
            self.returncode = 1
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"torch.cuda.OutOfMemoryError: CUDA out of memory")

        def poll(self) -> int:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode

    monkeypatch.setattr(seg_runner.subprocess, "Popen", _AlwaysCudaOomProc)
    cfg = seg_runner.SegRunnerConfig(
        device="cuda",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache_explicit",
        model_version="v1",
    )
    with pytest.raises(seg_runner.SegmentationCudaOutOfMemory):
        seg_runner.run_segmentation(vol, cfg, cuda_available=True)
    assert len(seen_cmds) == 2
    assert [c[c.index("-device") + 1] for c in seen_cmds] == ["cuda", "cuda"]
    assert "--not_on_device" not in seen_cmds[0]
    assert "--not_on_device" in seen_cmds[1]
    assert all(c[c.index("-step_size") + 1] == "0.5" for c in seen_cmds)


def test_r_ai2_5_hazard_label_names_excluded_from_island_filter() -> None:
    vol = _make_volume("IVN-HAZARD-NAME")
    from ivn.geom.grid import LabelMap

    tiny = np.zeros(vol.data.shape, dtype=bool)
    tiny[1, 1, 1] = True
    big = np.zeros(vol.data.shape, dtype=bool)
    big[2:6, 2:6, 2:6] = True
    big[0, 0, 0] = True
    res = seg_runner.SegmentationResult(
        labels={
            "mandible": LabelMap.from_volume(big, vol),
            "left_nerve_canal": LabelMap.from_volume(tiny, vol),
            "maxillary_sinus": LabelMap.from_volume(tiny, vol),
        },
        label_ids={2: "mandible", 6: "left_nerve_canal", 7: "maxillary_sinus"},
        model_version="v1",
        device_used="cpu",
        input_sha256="a" * 64,
        from_cache=False,
        runtime_seconds=0.1,
        metadata={"review_status": "draft_ai", "warnings": []},
    )
    filtered = seg_runner.apply_island_filter(res, min_volume_mm3=1.0)
    assert bool(filtered.labels["left_nerve_canal"].data[1, 1, 1]) is True
    assert bool(filtered.labels["maxillary_sinus"].data[1, 1, 1]) is True
    assert bool(filtered.labels["mandible"].data[0, 0, 0]) is False


def test_r_ai2_2_seg_meta_remains_exact_15_keys_after_ladder_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _make_clinic_bundle(tmp_path, monkeypatch)
    monkeypatch.setenv("IVN_SEG_DEVICE", "auto")
    monkeypatch.setattr(seg_runner, "_detect_cuda_available", lambda: True)
    attempts: list[tuple[str, bool]] = []

    def ladder_runner(vol: Volume, dev: str, cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        attempts.append((dev, "--not_on_device" in cfg.extra_args))
        if len(attempts) < 3:
            raise RuntimeError("CUDA out of memory")
        out = np.zeros(vol.data.shape, dtype=np.uint8)
        out[vol.data == 1200] = 2
        out[vol.data == 300] = 4
        return out

    saved = rseg.run_real_segmentation(
        bundle.case_key, seg_home=tmp_path, runner_fn=ladder_runner
    )
    assert attempts == [("cuda", False), ("cuda", True), ("cpu", False)]
    assert set(saved.keys()) == S2_4_EXACT_15_KEYS
    on_disk = json.loads((bundle.out_dir / "seg_meta.json").read_text(encoding="utf-8"))
    assert set(on_disk.keys()) == S2_4_EXACT_15_KEYS
    assert "ladder_stage_reached" not in on_disk
    assert "nnunet_internal_results_on_cpu" not in on_disk
    assert on_disk["cuda_oom_fallback"] is True
    assert on_disk["review_status"] == "draft_ai"


# ---------------------------------------------------------------------------
# 3. R-AI2-4: inference_profile cache digest (non-nominal never served to nominal)
# ---------------------------------------------------------------------------


def test_r_ai2_4_inference_profile_cache_guard_and_legacy_nominal_compat(tmp_path: Path) -> None:
    vol = _make_volume("IVN-CACHE-PROFILE")
    raw_degraded = _make_labels_with_tiny_canal_and_island(vol.data.shape)
    raw_nominal = np.zeros(vol.data.shape, dtype=np.uint8)
    raw_nominal[3:7, 3:7, 3:7] = 2

    cache_dir = tmp_path / "cache"
    base_hash = seg_runner.compute_volume_hash(vol, model_version="v1")

    # 1. Non-nominal profile (step_size=0.75) writes cache under SAME _volume_content_hash key
    cfg_degraded = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=cache_dir,
        model_version="v1",
        step_size=0.75,
    )
    res_deg = seg_runner.run_segmentation(
        vol, cfg_degraded, runner_fn=lambda v, d, c: raw_degraded.copy()
    )
    assert res_deg.input_sha256 == base_hash  # _volume_content_hash unchanged!
    meta_deg = json.loads((cache_dir / f"{base_hash}.meta.json").read_text(encoding="utf-8"))
    assert "inference_profile_digest" in meta_deg
    assert meta_deg["inference_profile"]["step_size"] == 0.75

    # 2. Nominal request MUST MISS the non-nominal cache entry and recompute!
    cfg_nominal = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=cache_dir,
        model_version="v1",
        step_size=0.5,
    )
    nom_calls = [0]

    def run_nom(v: Volume, d: str, c: seg_runner.SegRunnerConfig) -> np.ndarray:
        nom_calls[0] += 1
        return raw_nominal.copy()

    res_nom = seg_runner.run_segmentation(vol, cfg_nominal, runner_fn=run_nom)
    assert res_nom.from_cache is False
    assert nom_calls[0] == 1
    assert np.array_equal(res_nom.labels["mandible"].data, raw_nominal == 2)

    # 3. Different weights_sha256 -> cache MISS
    pinned_a = "a" * 64
    pinned_b = "b" * 64
    cfg_pin_a = seg_runner.SegRunnerConfig(
        device="cpu", backend="nnunet_cli", cache_dir=cache_dir, model_version="v1", weights_sha256=pinned_a
    )
    cfg_pin_b = seg_runner.SegRunnerConfig(
        device="cpu", backend="nnunet_cli", cache_dir=cache_dir, model_version="v1", weights_sha256=pinned_b
    )
    pin_calls = [0]

    def run_pin(v: Volume, d: str, c: seg_runner.SegRunnerConfig) -> np.ndarray:
        pin_calls[0] += 1
        return raw_nominal.copy()

    r_a = seg_runner.run_segmentation(vol, cfg_pin_a, runner_fn=run_pin)
    assert r_a.from_cache is False and pin_calls[0] == 1
    r_b = seg_runner.run_segmentation(vol, cfg_pin_b, runner_fn=run_pin)
    assert r_b.from_cache is False and pin_calls[0] == 2

    # 4. not_on_device is excluded from inference_profile (stage 1 cache hits stage 0 nominal!)
    cfg_nod = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache_nod",
        model_version="v1",
        weights_sha256=pinned_a,
    )
    nod_calls = [0]

    def run_nod(v: Volume, d: str, c: seg_runner.SegRunnerConfig) -> np.ndarray:
        nod_calls[0] += 1
        if nod_calls[0] == 1:
            raise RuntimeError("CUDA out of memory")
        return raw_nominal.copy()

    r_nod_1 = seg_runner.run_segmentation(vol, cfg_nod, runner_fn=run_nod, cuda_available=True)
    assert r_nod_1.metadata["ladder_stage_reached"] == 1
    assert nod_calls[0] == 2
    r_nod_2 = seg_runner.run_segmentation(vol, cfg_nod, runner_fn=run_nod, cuda_available=True)
    assert r_nod_2.from_cache is True and nod_calls[0] == 2

    # 5. Legacy cache entry with NO inference_profile is treated as nominal:
    #    nominal request hits, non-nominal request (disable_tta=False) misses!
    legacy_dir = tmp_path / "cache_legacy"
    res_l = seg_runner.run_segmentation(
        vol,
        seg_runner.SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=legacy_dir, model_version="v1"),
        runner_fn=lambda v, d, c: raw_nominal.copy(),
    )
    meta_path = legacy_dir / f"{res_l.input_sha256}.meta.json"
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_obj.pop("inference_profile", None)
    meta_obj.pop("inference_profile_digest", None)
    meta_path.write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")

    # Nominal hits legacy
    hit = seg_runner.run_segmentation(
        vol,
        seg_runner.SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=legacy_dir, model_version="v1"),
        runner_fn=lambda v, d, c: pytest.fail("Should hit legacy nominal cache"),
    )
    assert hit.from_cache is True

    # Non-nominal (disable_tta=False) misses legacy
    miss_calls = [0]

    def run_tta(v: Volume, d: str, c: seg_runner.SegRunnerConfig) -> np.ndarray:
        miss_calls[0] += 1
        return raw_degraded.copy()

    miss = seg_runner.run_segmentation(
        vol,
        seg_runner.SegRunnerConfig(
            device="cpu", backend="nnunet_cli", cache_dir=legacy_dir, model_version="v1", disable_tta=False
        ),
        runner_fn=run_tta,
    )
    assert miss.from_cache is False and miss_calls[0] == 1


# ---------------------------------------------------------------------------
# 4. R-AI2-6: Cancellation before rung & mid-rung stops ladder immediately
# ---------------------------------------------------------------------------


def test_r_ai2_6_cancel_mid_rung_kills_tree_and_stops_ladder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vol = _make_volume("IVN-CANCEL-LADDER")
    seen_calls: list[list[str]] = []
    cancel_flag = threading.Event()
    killed_pids: list[int] = []
    events: list[dict[str, Any]] = []

    class _SlowProc:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            seen_calls.append(list(cmd))
            self.pid = 99999
            self.returncode: int | None = None
            self.stdout = io.BytesIO(b"Predicting: 25%|##|\n")
            self.stderr = io.BytesIO(b"")

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            cancel_flag.set()
            if self.returncode is None:
                raise seg_runner.subprocess.TimeoutExpired("x", timeout or 0.1)
            return self.returncode

    def fake_kill(proc: Any, grace_seconds: float = 0.5) -> None:
        killed_pids.append(proc.pid)
        proc.returncode = -9

    monkeypatch.setattr(seg_runner.subprocess, "Popen", _SlowProc)
    monkeypatch.setattr(seg_runner, "terminate_process_tree", fake_kill)

    cfg = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache_cancel",
        model_version="v1",
    )
    with pytest.raises(seg_runner.SegmentationCancelled):
        seg_runner.run_segmentation(
            vol,
            cfg,
            cuda_available=True,
            cancel_requested=cancel_flag.is_set,
            progress_cb=events.append,
        )
    assert len(seen_calls) == 1  # Ladder stopped immediately!
    assert killed_pids == [99999]
    assert any(ev["stage"] == "cancelling" for ev in events)
    for ev in events:
        _assert_sanitized_event_strict(ev)


def test_r_ai2_6_cancel_before_retry_rung_stops_ladder(tmp_path: Path) -> None:
    vol = _make_volume("IVN-CANCEL-BETWEEN")
    cancel_flag = threading.Event()
    calls: list[str] = []

    def oom_and_cancel(_vol: Volume, dev: str, _cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        calls.append(dev)
        cancel_flag.set()
        raise RuntimeError("CUDA out of memory")

    cfg = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache_cancel_between",
        model_version="v1",
    )
    with pytest.raises(seg_runner.SegmentationCancelled):
        seg_runner.run_segmentation(
            vol,
            cfg,
            runner_fn=oom_and_cancel,
            cuda_available=True,
            cancel_requested=cancel_flag.is_set,
        )
    assert calls == ["cuda"]  # Never entered stage 1 or stage 2!


# ---------------------------------------------------------------------------
# 5. R-AI2-7 & R-AI2-8: Sanitized progress_cb, <= 4 Hz throttle, progress.jsonl deleted with tmp_dir
# ---------------------------------------------------------------------------


def test_r_ai2_7_progress_parser_zero_path_or_username_leak_and_rate_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_user = "SECRET_DR_NGUYEN_VAN_A"
    secret_posix = f"/Users/{secret_user}/Patients/Case42/scan_0000.nii.gz"
    secret_win = f"C:\\Users\\{secret_user}\\Patients\\Case42\\scan_0000.nii.gz"
    events: list[dict[str, Any]] = []

    # Flooding 500 tqdm lines in tight loop must stay <= 4 Hz (<= 1-2 emits)
    emitter = seg_runner._ProgressEmitter(events.append, min_interval_seconds=0.25)
    for pct in range(100):
        emitter.emit_from_stream_line(f"Predicting {secret_posix} {secret_win}: {pct}%|####| {pct}/100")
    assert 1 <= len(events) <= 2
    for ev in events:
        _assert_sanitized_event_strict(ev, (secret_user, "Patients", "Case42", "scan_0000", "C:\\"))

    # Pure path line emits nothing
    assert seg_runner.parse_progress_line(f"Loading {secret_posix} {secret_win}") is None
    assert seg_runner.parse_progress_line("999% impossible") is None
    assert seg_runner.parse_progress_line(f"preprocessing {secret_posix} 15%") == ("preprocess", 15)
    assert seg_runner.parse_progress_line(f"Segmentation export complete. {secret_win}") == ("export", None)
    # Path merely containing word "export" must NOT falsely trigger export stage
    assert seg_runner.parse_progress_line(f"/Users/{secret_user}/export/patient.nii.gz") is None

    # Bounded stream drain preserves head+tail & detects internal CPU phrase in >90 KiB output
    huge = (
        b"header line\n"
        + (b"x" * 30_000)
        + b"\n"
        + seg_runner.NNUNET_INTERNAL_CPU_RESULTS_PHRASE.encode("utf-8")
        + b"\n"
        + (b"y" * 70_000)
    )
    bucket: list[bytes] = []
    flag = [False]
    seg_runner._drain_stream(io.BytesIO(huge), bucket, internal_cpu_results_flag=flag)
    assert flag[0] is True
    assert sum(len(b) for b in bucket) <= seg_runner._MAX_STREAM_CAPTURE_BYTES + 64


def test_r_ai2_8_clinic_progress_jsonl_lives_and_dies_with_tmp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLICER_HOME", str(tmp_path / "Slicer 5.8.1"))
    monkeypatch.setattr(
        rseg,
        "_segmentator_paths",
        lambda _home: {"exe": tmp_path / "nnUNetv2_predict.exe", "results": tmp_path / "nnUNet_results"},
    )
    seen: dict[str, Any] = {}
    events: list[dict[str, Any]] = []

    class _FakeChild:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            env = kwargs["env"]
            pfile = Path(env["IVN_SEG_PROGRESS_FILE"])
            seen["cmd"] = list(cmd)
            seen["progress_file"] = pfile
            seen["tmp_root"] = pfile.parent
            # Verify progress.jsonl lives strictly inside tmp_dir and cmd[-1] stays stop_file
            assert pfile.name == "progress.jsonl"
            assert str(pfile.parent) in env["TMP"]
            assert cmd[-1].endswith("cancel")
            # Write one valid sanitized event and one forged poisoned event with a path
            clinic._append_progress_jsonl(
                pfile,
                {"stage": "predict", "pct": 55, "elapsed_s": 4.2, "extra": "/Users/SECRET/phi"},
            )
            with pfile.open("a", encoding="utf-8") as fh:
                fh.write('{"stage": "predict", "pct": 60, "elapsed_s": 5.0}\n')
            self.pid = 0
            self.returncode = 0
            self.stdout = None
            self.stderr = io.BytesIO(b"")

        def __enter__(self) -> "_FakeChild":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(clinic.subprocess, "Popen", _FakeChild)
    clinic._run_segmentator("clinic_lower_" + "a" * 32, tmp_path / "seg_home", None, progress_cb=events.append)

    assert not seen["tmp_root"].exists(), "tmp_dir must be deleted after run"
    assert not seen["progress_file"].exists(), "progress.jsonl must be deleted together with tmp_dir"
    assert len(events) >= 1
    assert events[-1] == {"stage": "predict", "pct": 60, "elapsed_s": 5.0}
    for ev in events:
        _assert_sanitized_event_strict(ev, ("SECRET", "phi"))


# ---------------------------------------------------------------------------
# 6. ChairsidePanel sanitized progress UI & transitional "Đang hủy…" state
# ---------------------------------------------------------------------------


def test_chairside_panel_progress_ui_and_cancelling_transition(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeBar:
        def __init__(self) -> None:
            self.visible = False
            self.range = (0, 100)
            self.value = 0

        def setRange(self, lo: int, hi: int) -> None:
            self.range = (lo, hi)

        def setValue(self, val: int) -> None:
            self.value = val

        def setVisible(self, flag: bool) -> None:
            self.visible = bool(flag)

    class _FakeLbl:
        def __init__(self) -> None:
            self.text = ""
            self.visible = False
            self.enabled = True

        def setText(self, val: str) -> None:
            self.text = str(val)

        def setVisible(self, flag: bool) -> None:
            self.visible = bool(flag)

        def setEnabled(self, flag: bool) -> None:
            self.enabled = bool(flag)

        def hide(self) -> None:
            self.visible = False

    monkeypatch.setenv("IVN_SEG_DEVICE", "cuda")
    assert cp.format_seg_progress_vi(
        {"stage": "predict", "pct": 42, "elapsed_s": 12.8, "path": "/Users/SECRET/p.dcm"}
    ) == "Đang dự đoán AI · 42% · 12s"
    assert cp.format_seg_progress_vi({"stage": "unknown_raw_path", "pct": 50, "elapsed_s": 1.0}) == ""

    started = threading.Event()
    release = threading.Event()

    def slow_run(case_key: str, *, seg_home: Path, cancel_requested=None, progress_cb=None):
        started.set()
        if progress_cb is not None:
            progress_cb({"stage": "predict", "pct": 42, "elapsed_s": 3.0})
        release.wait(timeout=5.0)
        raise seg_runner.SegmentationCancelled("cancelled")

    monkeypatch.setattr(rseg, "run_real_segmentation", slow_run)

    panel = object.__new__(cp.ChairsidePanel)
    panel.session = SimpleNamespace(
        demo_bundle=SimpleNamespace(case_key="real_lower", masks={}),
        demo_mode=True,
        is_clinic_case=lambda: False,
        is_real_case=lambda: True,
        layers=SimpleNamespace(mode="clinician"),
    )
    panel.shell = SimpleNamespace(
        guide_export_panel=SimpleNamespace(cancel_package=Mock(), _preview_future=None),
        _set_status=Mock(),
        refresh=Mock(),
    )
    panel._seg_job = None
    panel._seg_thread = None
    panel._seg_cancelling_thread = None
    panel._seg_cancelling = False
    panel._seg_started_at = None
    panel._seg_progress_event = None
    panel._seg_progress_lock = threading.Lock()
    panel._seg_timer = Mock()
    panel.seg_progress_bar = _FakeBar()
    panel.seg_progress_label = _FakeLbl()
    panel.seg_device_label = _FakeLbl()
    panel.cancel_btn = _FakeLbl()
    panel.message = _FakeLbl()
    panel.inline_status = _FakeLbl()
    panel.repair = _FakeLbl()
    panel.refresh = Mock()

    panel._segment()
    assert started.wait(timeout=2.0)
    time.sleep(0.05)
    panel._finish_segmentation()
    assert panel.seg_progress_bar.visible is True
    assert panel.seg_progress_bar.range == (0, 100)
    assert panel.seg_progress_bar.value == 42
    assert "42%" in panel.seg_progress_label.text
    assert "Thiết bị AI: cuda" in panel.seg_device_label.text
    assert panel.cancel_btn.text == "Hủy tác vụ"
    assert panel.cancel_btn.enabled is True

    # Clicking cancel transitions button to disabled "Đang hủy…" while thread finishes
    panel._cancel_clicked()
    assert panel._seg_cancelling is True
    assert panel.cancel_btn.text == "Đang hủy…"
    assert panel.cancel_btn.enabled is False
    assert "Đang hủy…" in panel.seg_progress_label.text

    # Once worker exits, timer poll clears transitional state cleanly
    worker = panel._seg_cancelling_thread
    release.set()
    assert worker is not None
    worker.join(timeout=2.0)
    panel._finish_segmentation()
    assert panel._seg_cancelling is False
    assert panel.seg_progress_bar.visible is False
    assert panel.cancel_btn.text == "Hủy tác vụ"
    assert panel.cancel_btn.enabled is True
    assert "Đã hủy" in panel.message.text


# ---------------------------------------------------------------------------
# 7. Adversarial pre-audit regression tests (R-AI2-1..8 + TOCTOU)
# ---------------------------------------------------------------------------


def test_preaudit_chained_cuda_then_host_ram_oom_never_retries_cpu(tmp_path: Path) -> None:
    chained_msgs = (
        (
            "torch.cuda.OutOfMemoryError: CUDA out of memory\n"
            "During handling of the above exception, another exception occurred:\n"
            "MemoryError: Unable to allocate 16.0 GiB for an array"
        ),
        (
            "torch.OutOfMemoryError: CUDA out of memory\n"
            "numpy.core._exceptions._ArrayMemoryError: Unable to allocate 8.0 GiB"
        ),
        (
            "torch.cuda.OutOfMemoryError: CUDA out of memory\n"
            "OSError: [Errno 12] Cannot allocate memory"
        ),
    )
    for msg in chained_msgs:
        assert seg_runner._failure_type(msg) is seg_runner.SegmentationHostOutOfMemory

    # PyTorch 2.4+ canonical torch.OutOfMemoryError (no host RAM error) stays CUDA OOM
    assert (
        seg_runner._failure_type("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 256 MiB")
        is seg_runner.SegmentationCudaOutOfMemory
    )

    vol = _make_volume("IVN-CHAINED-OOM")
    calls: list[str] = []

    def fail_chained(_vol: Volume, dev: str, _cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        calls.append(dev)
        raise RuntimeError(chained_msgs[0])

    cfg = seg_runner.SegRunnerConfig(
        device="auto", backend="nnunet_cli", cache_dir=tmp_path / "cache_chained", model_version="v1"
    )
    with pytest.raises(seg_runner.SegmentationHostOutOfMemory):
        seg_runner.run_segmentation(vol, cfg, runner_fn=fail_chained, cuda_available=True)
    assert calls == ["cuda"]

    # clinic_case_import diagnostic must detect SegmentationHostOutOfMemory and never downgrade it
    stderr_stream = io.BytesIO(
        (
            f"ivn.seg_runner.SegmentationHostOutOfMemory: {seg_runner.HOST_OOM_MESSAGE_VI}\n"
            "torch.cuda.OutOfMemoryError: CUDA out of memory\n"
            "ModuleNotFoundError: No module named 'foo'\n"
        ).encode("utf-8")
    )
    assert clinic._segmentator_diagnostic(stderr_stream) == "Không đủ bộ nhớ RAM hệ thống (OOM)."


@pytest.mark.parametrize(
    "bad_extra",
    [
        ("-step_size", "0.75"),
        ("--step_size=1.0",),
        ("-c", "2d"),
        ("--configuration=2d",),
        ("-f", "1"),
        ("-d", "Dataset999"),
        ("-device", "cpu"),
        ("--device=cpu",),
        ("--disable_tta",),
    ],
)
def test_preaudit_build_command_blocks_protected_nnunet_extra_args_override(
    tmp_path: Path, bad_extra: tuple[str, ...]
) -> None:
    cfg = seg_runner.SegRunnerConfig(
        device="cuda",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
        extra_args=bad_extra,
    )
    with pytest.raises(seg_runner.SegmentationError, match="protected nnU-Net flag"):
        seg_runner.build_command(cfg, tmp_path / "in", tmp_path / "out", "cuda")


def test_preaudit_presupplied_not_on_device_skips_redundant_stage_1(tmp_path: Path) -> None:
    vol = _make_volume("IVN-PRE-NOD")
    raw = _make_labels_with_tiny_canal_and_island(vol.data.shape)
    seen: list[tuple[str, tuple[str, ...]]] = []

    def runner(_vol: Volume, dev: str, cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        seen.append((dev, cfg.extra_args))
        if dev == "cuda":
            raise RuntimeError("CUDA out of memory")
        return raw.copy()

    cfg = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache_pre_nod",
        model_version="v1",
        extra_args=("--not_on_device",),
    )
    res = seg_runner.run_segmentation(vol, cfg, runner_fn=runner, cuda_available=True)
    assert seen == [("cuda", ("--not_on_device",)), ("cpu", ("--not_on_device",))]
    assert res.device_used == "cpu"
    assert res.metadata["cuda_oom_fallback"] is True
    assert res.metadata["ladder_stage_reached"] == 2


def test_preaudit_strict_4hz_emitter_and_pct_regex_boundaries() -> None:
    events: list[dict[str, Any]] = []
    emitter = seg_runner._ProgressEmitter(events.append, min_interval_seconds=0.25)
    assert emitter.emit("preprocess", None, force=False) is True
    # Stream line immediately after preprocess MUST obey <= 4 Hz throttle (no bypass)
    assert emitter.emit_from_stream_line("Predicting: 10%|#| 1/10") is False
    assert len(events) == 1

    # Bogus percentage tokens inside URL encodings, filenames, decimals, or negative numbers
    assert seg_runner.parse_progress_line("/Users/DrSecret/50%20scan.nii.gz") is None
    assert seg_runner.parse_progress_line("/Users/DrSecret/100%scan/a.nii.gz") is None
    assert seg_runner.parse_progress_line("drift 0.5% tolerance") is None
    assert seg_runner.parse_progress_line("delta -5%") is None
    assert seg_runner.parse_progress_line("Predicting: 42%|####| 42/100") == ("predict", 42)

    # format_seg_progress_vi must handle non-finite and bool elapsed_override_s safely
    ev = {"stage": "predict", "pct": 42, "elapsed_s": 7.0}
    assert cp.format_seg_progress_vi(ev, elapsed_override_s=float("nan")) == "Đang dự đoán AI · 42% · 7s"
    assert cp.format_seg_progress_vi(ev, elapsed_override_s=float("inf")) == "Đang dự đoán AI · 42% · 7s"
    assert cp.format_seg_progress_vi(ev, elapsed_override_s=True) == "Đang dự đoán AI · 42% · 7s"


def test_preaudit_double_cancel_keeps_cancelling_guard_and_clinic_host_oom_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeWidget:
        def __init__(self) -> None:
            self.text = ""
            self.visible = False
            self.enabled = True

        def setText(self, val: str) -> None:
            self.text = str(val)

        def setVisible(self, flag: bool) -> None:
            self.visible = bool(flag)

        def setEnabled(self, flag: bool) -> None:
            self.enabled = bool(flag)

        def setRange(self, _lo: int, _hi: int) -> None:
            return None

        def setValue(self, _val: int) -> None:
            return None

        def hide(self) -> None:
            self.visible = False

    started = threading.Event()
    release = threading.Event()

    def slow_run(_src: Any, *, seg_home: Path, cancel_requested=None, progress_cb=None):
        started.set()
        release.wait(timeout=5.0)
        raise seg_runner.SegmentationCancelled("cancelled")

    monkeypatch.setattr(rseg, "run_real_segmentation", slow_run)

    panel = object.__new__(cp.ChairsidePanel)
    panel.session = SimpleNamespace(
        demo_bundle=SimpleNamespace(case_key="real_lower", masks={}),
        demo_mode=True,
        is_clinic_case=lambda: False,
        is_real_case=lambda: True,
        layers=SimpleNamespace(mode="clinician"),
    )
    panel.shell = SimpleNamespace(
        guide_export_panel=SimpleNamespace(cancel_package=Mock(), _preview_future=None),
        _set_status=Mock(),
        refresh=Mock(),
    )
    panel._seg_job = None
    panel._seg_thread = None
    panel._seg_cancelling_thread = None
    panel._seg_cancelling = False
    panel._seg_started_at = None
    panel._seg_progress_event = None
    panel._seg_progress_lock = threading.Lock()
    panel._seg_timer = Mock()
    panel.seg_progress_bar = _FakeWidget()
    panel.seg_progress_label = _FakeWidget()
    panel.seg_device_label = _FakeWidget()
    panel.cancel_btn = _FakeWidget()
    panel.message = _FakeWidget()
    panel.inline_status = _FakeWidget()
    panel.repair = _FakeWidget()
    panel.refresh = Mock()

    panel._segment()
    assert started.wait(timeout=2.0)
    panel._cancel_clicked()
    worker = panel._seg_cancelling_thread
    assert worker is not None and worker.is_alive()

    # Second cancel while worker is still terminating MUST preserve _seg_cancelling_thread!
    panel.cancel(wait_seconds=0.0)
    assert panel._seg_cancelling_thread is worker
    assert panel._seg_cancelling is True
    # Duplicate _segment() must be blocked
    panel._segment()
    assert panel._seg_job is None

    release.set()
    worker.join(timeout=2.0)
    panel._finish_segmentation()
    assert panel._seg_cancelling is False
    assert panel._seg_cancelling_thread is None

    # Clinic mode in-process SegmentationHostOutOfMemory displays HOST_OOM_MESSAGE_VI
    from concurrent.futures import Future

    fut: Future = Future()
    fut.set_exception(seg_runner.SegmentationHostOutOfMemory(seg_runner.HOST_OOM_MESSAGE_VI))
    statuses: list[str] = []
    panel.session = SimpleNamespace(
        demo_bundle=SimpleNamespace(case_key="clinic_lower_" + "a" * 32, masks={}),
        demo_mode=False,
        is_clinic_case=lambda: True,
        is_real_case=lambda: True,
        layers=SimpleNamespace(mode="clinician"),
    )
    panel.shell._set_status = statuses.append
    panel._seg_job = (fut, threading.Event(), panel.session.demo_bundle)
    panel._finish_segmentation()
    assert len(statuses) == 1
    assert "RAM" in statuses[0] and "CPU" in statuses[0]


def test_preaudit_stream_sha256_detects_toctou_inode_swap(tmp_path: Path) -> None:
    target = tmp_path / "weights.bin"
    target.write_bytes(b"real weights bytes")
    other = tmp_path / "other.bin"
    other.write_bytes(b"other bytes")
    assert seg_runner._stream_sha256_and_size(target, expected_stat=target.lstat()) is not None
    # Simulated swap: expected_stat belongs to a different inode/file
    assert seg_runner._stream_sha256_and_size(target, expected_stat=other.lstat()) is None


# ---------------------------------------------------------------------------
# 8. Python 3.9 AST compatibility & zero bare except / broad except: pass
# ---------------------------------------------------------------------------


def test_s3_ai_2_python39_ast_and_zero_bare_except_pass() -> None:
    targets = (
        "ivn/seg_runner.py",
        "slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py",
        "slicer/ImplantVN/ImplantVNLib/logic/clinic_case_import.py",
        "slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py",
        "tests/test_s3_ai_2_oom_ladder_and_progress.py",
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

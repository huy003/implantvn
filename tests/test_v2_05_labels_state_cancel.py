"""Synthetic regressions for V2-05. All distances and thresholds are test inputs."""
from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ivn import frames, planner, seg_runner as seg
from ivn.fdi_assign import FdiAssignError, ImplantLabelCandidate as Node, assign_implant_label, tooth_neighbors
from ivn.geom.dicom_io import Volume
from ivn.nav_export import fdi_to_universal
from tests.test_planner import _make_catalog_meta, _make_grid, _make_measurement_cfg, r46_phantom

_EXT = Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"
if str(_EXT) not in sys.path:
    sys.path.insert(0, str(_EXT))

from ImplantVNLib.logic import implant_edit as edit, real_sample as rs, real_segmentation as real


@pytest.mark.parametrize("dpi", [96, 144, 192])
def test_release_reads_final_lps_even_between_redraws_and_undo(monkeypatch, dpi):
    base = edit.EditPose((2, 3, 4), (0, 0, -1), 4, 10)
    scene = edit.SlicerImplantScene(None, None, base)
    scene.attach = lambda editor: setattr(scene, "_editor", editor)
    scene._follow_platform = Mock()
    scene.show_pose = Mock()
    gate = Mock()
    gate.graph.a = {edit.ARTIFACT_ID: SimpleNamespace(version=1)}
    commits = []
    timer = Mock()
    monkeypatch.setattr(edit, "time", SimpleNamespace(monotonic=lambda: 1.0))
    monkeypatch.setattr(edit, "evaluate_pose", lambda ctx, pose: edit.SafetyReport(
        (), edit.UNKNOWN, {"clearance_mm": pose.apex_lps[2] + 10}, {}))
    editor = edit.PlacementEditor(None, gate, base, scene=scene, actor_provider=lambda: "SYNTH-1",
                                  step_available=lambda _: True, timer_factory=lambda: timer, on_commit=commits.append)
    matrix = np.eye(4)
    scene._matrix_lps = lambda: frames.ras_to_lps_matrix(frames.lps_to_ras_matrix(matrix))
    if dpi == 144:
        scene._on_pointer(None, "LeftButtonPressEvent")
    else:
        scene._on_interaction(None, "StartInteractionEvent")
    for mm in (0.5, 1.0):
        pixels = mm * dpi / 25.4
        matrix[2, 3] = -pixels * 25.4 / dpi
        scene._on_modified()
    assert scene._follow_platform.call_count == 1 and editor.pending and not commits
    matrix[2, 3] = -2
    if dpi == 144:
        scene._on_pointer(None, "LeftButtonReleaseEvent")
    else:
        scene._on_interaction(None, "EndInteractionEvent")
    target = base.replaced(platform_lps=(2, 3, 2))
    assert commits == [target] and editor.report_is_current
    assert editor.last_report.metrics["clearance_mm"] == 2
    scene.show_pose.assert_called_with(target, rebuild=False)
    assert editor.undo() and commits == [target, base]
    assert editor.report_is_current and editor.last_report.metrics["clearance_mm"] == 4
    scene.show_pose.assert_called_with(base, rebuild=True)
    editor.begin_drag()
    editor.on_scene_transform(matrix)
    assert editor.undo()
    timer.timeout.connect.call_args.args[0]()  # stale timer
    assert commits == [target, base] and editor.report_is_current and editor.current_pose == base
    editor.begin_drag()
    editor.on_scene_transform(matrix)
    matrix[0, 0] = 2
    scene._on_interaction(None, "EndInteractionEvent")
    assert editor.report_is_current and editor.current_pose == base and editor.last_error
    scene.show_pose.assert_called_with(base, rebuild=False)


def test_nonfinite_translation_rejected():
    m = np.eye(4)
    m[0, 3] = np.nan
    with pytest.raises(frames.FrameError):
        frames.assert_rigid(m)


@pytest.mark.parametrize("sign", [-1, 1])
def test_small_final_tilt_is_present_in_world_matrix(sign):
    base = edit.EditPose((10, 20, 30), (0, 0, 1), 4, 10)
    target = base.replaced(axis_lps=(5e-7, 0, sign))
    m = edit.transform_between(base, target)
    frames.assert_rigid(m)
    transformed = frames.apply(m, [base.platform_lps, base.apex_lps])
    np.testing.assert_allclose(transformed, [target.platform_lps, target.apex_lps], atol=1e-12, rtol=0)


@pytest.fixture
def volume():
    return Volume(np.zeros((4, 5, 6), np.float32), np.eye(4), (1, 1, 1), "SYNTH-1")


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("real_adapter", [True, False])
def test_cancel_before_or_after_inference_never_publishes(tmp_path, volume, before, real_adapter):
    cancelled = Event()
    if before:
        cancelled.set()

    def runner(v, device, cfg):
        assert not before
        cancelled.set()
        return np.ones(v.data.shape, np.uint8)

    if real_adapter:
        _bundle(tmp_path, volume)
    with pytest.raises(seg.SegmentationCancelled):
        if real_adapter:
            real.run_real_segmentation("real_lower", seg_home=tmp_path, runner_fn=runner,
                                       cancel_requested=cancelled.is_set)
        else:
            seg.run_segmentation(volume, _config(tmp_path), runner_fn=runner, cancel_requested=cancelled.is_set)
    assert not (tmp_path / "seg.npz").exists()
    assert not list(tmp_path.rglob("*.meta.json"))


def _config(tmp_path):
    return seg.SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=tmp_path, model_version="test")


@pytest.fixture(autouse=True)
def local_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(real, "real_bundle_dir", lambda _: tmp_path)


def _bundle(tmp_path, volume):
    bundle = rs.RealSampleBundle(
        case_key="real_lower", case_id=volume.series_uid, pathway="mandible", data_kind=rs.REAL_DATA_KIND,
        disclaimer_vi=rs.REAL_BANNER_VI, volume_data=volume.data, volume_affine_lps=volume.affine,
        meshes=[], meta={"meshes": [], "spacing_mm": volume.spacing, "dims_kji": volume.data.shape}, locks={},
    )
    rs.save_real_bundle(bundle, tmp_path)


@pytest.mark.parametrize("failure,kind", [
    (MemoryError(), seg.SegmentationHostOutOfMemory),
    (RuntimeError("CUDA OOM"), seg.SegmentationCudaOutOfMemory),
    (RuntimeError("CUDA out of memory allocating tensor"), seg.SegmentationCudaOutOfMemory),
    (RuntimeError("tensor shape mismatch"), seg.SegmentationTensorError),
    (RuntimeError("exit code 2"), seg.SegmentationError),
])
def test_failure_types_do_not_use_other_runner_codes(tmp_path, volume, failure, kind):
    with pytest.raises(seg.SegmentationError) as err:
        seg.run_segmentation(volume, _config(tmp_path), runner_fn=Mock(side_effect=failure))
    assert type(err.value) is kind


@pytest.mark.parametrize("detail,kind", [
    ("CUDA out of memory", seg.SegmentationCudaOutOfMemory),
    ("tensor size mismatch", seg.SegmentationTensorError),
    ("missing TensorBoard", seg.SegmentationError),
    ("cancel during process", seg.SegmentationCancelled),
])
def test_same_cli_exit_code_different_failures(monkeypatch, tmp_path, volume, detail, kind):
    import io

    cancelled = Event()

    class _Proc:
        def __init__(self, cmd, **kwargs):
            if kind is seg.SegmentationCancelled:
                cancelled.set()
            self.pid = 0
            self.returncode = 2
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(detail.encode("utf-8"))

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", _Proc)
    with pytest.raises(seg.SegmentationError) as err:
        seg.run_segmentation(volume, _config(tmp_path), cancel_requested=cancelled.is_set)
    assert type(err.value) is kind


def test_cached_cancel_and_wrong_series(tmp_path, volume):
    cfg = _config(tmp_path)
    runner = Mock(return_value=np.ones(volume.data.shape, np.uint8))
    seg.run_segmentation(volume, cfg, runner_fn=runner)
    with pytest.raises(seg.SegmentationCancelled):
        seg.run_segmentation(volume, cfg, runner_fn=runner, cancel_requested=lambda: True)
    volume.series_uid = "SYNTH-2"
    with pytest.raises(seg.SegmentationError, match="series"):
        seg.run_segmentation(volume, cfg, runner_fn=runner)
    assert runner.call_count == 1


def test_cancel_during_cache_read_and_final_publication(tmp_path, volume, monkeypatch):
    _bundle(tmp_path, volume)
    runner = Mock(return_value=np.ones(volume.data.shape, np.uint8))
    kwargs = dict(seg_home=tmp_path, runner_fn=runner)
    real.run_real_segmentation("real_lower", **kwargs)
    cancelled = Event()
    original = seg._load_from_cache

    def during_read(*args, **kw):
        result = original(*args, **kw)
        assert result.from_cache
        cancelled.set()
        return result

    with monkeypatch.context() as m:
        m.setattr(seg, "_load_from_cache", during_read)
        with pytest.raises(seg.SegmentationCancelled):
            real.run_real_segmentation("real_lower", cancel_requested=cancelled.is_set, **kwargs)
    cancelled.clear()
    previous = (tmp_path / "seg_meta.json").read_bytes()
    save = np.savez_compressed

    def during_save(*args, **kw):
        save(*args, **kw)
        cancelled.set()

    monkeypatch.setattr(np, "savez_compressed", during_save)
    with pytest.raises(seg.SegmentationCancelled):
        real.run_real_segmentation("real_lower", cancel_requested=cancelled.is_set, **kwargs)
    assert (tmp_path / "seg_meta.json").read_bytes() == previous and runner.call_count == 1
    with pytest.raises(seg.SegmentationCancelled):
        real.load_segmentation(tmp_path, cancel_requested=cancelled.is_set)


def test_mutated_input_never_cached(tmp_path, volume):
    def mutate(v, device, cfg):
        v.data[0, 0, 0] += 1
        return np.ones(v.data.shape, np.uint8)

    with pytest.raises(seg.SegmentationError, match="Volume changed"):
        seg.run_segmentation(volume, _config(tmp_path), runner_fn=mutate)
    assert not list(tmp_path.glob("*.npz"))


@pytest.mark.parametrize("change_id", [False, True])
def test_stale_bundle_with_valid_file_checksums(tmp_path, volume, change_id):
    _bundle(tmp_path, volume)
    runner = Mock(return_value=np.ones(volume.data.shape, np.uint8))
    real.run_real_segmentation("real_lower", seg_home=tmp_path, runner_fn=runner)
    assert real.load_segmentation(tmp_path)["meta"]["case_id"] == volume.series_uid
    man_path = tmp_path / "manifest.json"
    old = json.loads(man_path.read_text(encoding="utf-8"))
    if change_id:
        volume.series_uid = "SYNTH-2"
    else:
        volume.data[0, 0, 0] = 1
    _bundle(tmp_path, volume)
    new = json.loads(man_path.read_text(encoding="utf-8"))
    new["seg_input_sha256"] = old["seg_input_sha256"]
    new["sha256"].update({k: old["sha256"][k] for k in real.SEG_FILES})
    man_path.write_text(json.dumps(new), encoding="utf-8")
    with pytest.raises(rs.RealSampleError, match="phiên"):
        real.load_segmentation(tmp_path)


def test_label_order_and_strict_boundary():
    a, b, edge = Node(46, "FDI", 1), Node(29, "Universal", 2), Node(47, "FDI", 3)
    for nodes in itertools.permutations((a, b, edge)):
        result = assign_implant_label(nodes, threshold_mm=3, enabled=True)
        assert result.status == "ambiguous" and result.fdi is None and result.candidates == (a, b, edge)
        assert assign_implant_label(nodes, threshold_mm=3, enabled=False).status == "disabled"
    assert assign_implant_label((edge,), threshold_mm=3, enabled=True).status == "unassigned"
    assert assign_implant_label((edge, b), threshold_mm=3, enabled=True).fdi == 45
    assert assign_implant_label((a, a), threshold_mm=3, enabled=True).status == "ambiguous"
    with pytest.raises(FdiAssignError):
        Node(1, "instance", 0)


def test_planner_keeps_explicit_site_and_all_nodes(r46_phantom):
    p = r46_phantom
    nodes = (Node(46, "FDI", 1), Node(29, "Universal", 2), Node(47, "FDI", 3))
    for order in (nodes, nodes[::-1]):
        request = planner.PlannerInput(
            "IVN-SYNTH-R46-01", p["vol"], planner.AnatomyMasks(bone=p["bone_lm"]), p["prosthetic"],
            p["catalog"], _make_catalog_meta(), planner.PlannerConfig(
                search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)), measurement=_make_measurement_cfg()),
            implant_label_candidates=order, implant_label_threshold_mm=3,
        )
        info = planner.plan_with_diagnostics(request).provenance
        assert info["site_fdi"] == 46 and info["site_neighbors_fdi"] == {"first": [45, 47], "second": [44, 48]}
        label = info["implant_label"]
        assert label["status"] == "ambiguous" and label["fdi"] is None
        assert [n["distance_mm"] for n in label["candidates"]] == [1, 2, 3]
        assert replace(request, implant_label_threshold_mm=2).implant_label.fdi == 46
        assert replace(request, implant_label_enabled=False).implant_label.status == "disabled"


@pytest.mark.parametrize("n", range(1, 33))
def test_neighbors_each_jaw_and_both_lists(n):
    jaw = range(1, 17) if n <= 16 else range(17, 33)
    expected = tuple(tuple(m for m in jaw if abs(m - n) == gap) for gap in (1, 2))
    assert tooth_neighbors(n, system="Universal") == expected
    fdi = next(f for f in range(11, 49) if 1 <= f % 10 <= 8 and fdi_to_universal(f) == n)
    first, second = tooth_neighbors(fdi, system="FDI")
    assert len(set(first + second)) == len(first + second)
    assert tuple(tuple(map(fdi_to_universal, row)) for row in (first, second)) == expected


@pytest.mark.parametrize("number", [True, -1, 0, 33, 1.5, "17"])
def test_invalid_universal(number):
    with pytest.raises(FdiAssignError):
        tooth_neighbors(number, system="Universal")

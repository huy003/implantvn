"""Independent adversarial probes for AUDIT-V205 (reviewing team/V2-05 @ 8992520).

All test cases are 100% synthetic (no PHI, no real sample binaries in git).
"""
from __future__ import annotations

from concurrent.futures import CancelledError
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ivn import frames, planner, seg_runner as seg
from ivn.decision.model import Constraint
from ivn.fdi_assign import (
    FDI_ORDER,
    FdiAssignError,
    ImplantLabelCandidate as Node,
    assign_implant_label,
    tooth_neighbors,
)
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.nav_export import fdi_to_universal
from tests.test_k24_crown_axis import GOLDEN_SHA256, _digest, _run as _run_k24, r46 as k24_r46_fixture  # noqa: F401
from tests.test_planner import _make_catalog_meta, _make_grid, _make_measurement_cfg, r46_phantom  # noqa: F401

_EXT = Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"
if str(_EXT) not in sys.path:
    sys.path.insert(0, str(_EXT))

from ImplantVNLib.logic import implant_edit as edit, real_sample as rs, real_segmentation as real
from ImplantVNLib.logic.workflow_gate import WorkflowGate


# ---------------------------------------------------------------------------
# 1. Ambiguous / conflicting FDI & Universal labels (ivn/fdi_assign.py, planner.py)
# ---------------------------------------------------------------------------


def test_conflicting_close_implants_and_exact_boundary_all_permutations():
    c_near = Node(46, "FDI", 1.25)
    c_other_sys = Node(30, "Universal", 1.25)  # same anatomical tooth in Universal, equal distance
    c_adj = Node(45, "FDI", 2.0)
    c_boundary = Node(47, "FDI", 3.0)  # d == T must be excluded from hits

    for perm in itertools.permutations((c_near, c_other_sys, c_adj, c_boundary)):
        res = assign_implant_label(perm, threshold_mm=3.0, enabled=True)
        assert res.status == "ambiguous"
        assert res.fdi is None
        assert len(res.candidates) == 4
        # Deterministic sort order independent of tree/input order
        assert res.candidates[0] == c_near
        assert res.candidates[-1] == c_boundary

        disabled = assign_implant_label(perm, threshold_mm=3.0, enabled=False)
        assert disabled.status == "disabled"
        assert disabled.fdi is None
        assert disabled.candidates == res.candidates

    # Single hit strictly below T, plus boundary d == T kept in candidates
    res_single = assign_implant_label((c_boundary, c_adj), threshold_mm=3.0, enabled=True)
    assert res_single.status == "ok"
    assert res_single.fdi == 45
    assert res_single.candidates == (c_adj, c_boundary)

    # Strict < even when T == 0.0 and d == 0.0
    zero_node = Node(16, "Universal", 0.0)
    res_zero = assign_implant_label((zero_node,), threshold_mm=0.0, enabled=True)
    assert res_zero.status == "unassigned"
    assert res_zero.fdi is None


def test_universal_16_17_arch_boundary_and_midline_neighbors():
    # Universal 16 (FDI 28, upper-left 3rd molar) must NOT cross to lower jaw 17 (FDI 38)
    assert tooth_neighbors(16, system="Universal") == ((15,), (14,))
    assert tooth_neighbors(28, system="FDI") == ((27,), (26,))
    # Universal 17 (FDI 38, lower-left 3rd molar) must NOT cross to upper jaw 16 (FDI 28)
    assert tooth_neighbors(17, system="Universal") == ((18,), (19,))
    assert tooth_neighbors(38, system="FDI") == ((37,), (36,))
    # Universal 1 (FDI 18) and Universal 32 (FDI 48)
    assert tooth_neighbors(1, system="Universal") == ((2,), (3,))
    assert tooth_neighbors(32, system="Universal") == ((31,), (30,))
    # Midline within same jaw
    assert tooth_neighbors(11, system="FDI") == ((12, 21), (13, 22))
    assert tooth_neighbors(8, system="Universal") == ((7, 9), (6, 10))
    assert tooth_neighbors(31, system="FDI") == ((32, 41), (33, 42))
    assert tooth_neighbors(24, system="Universal") == ((23, 25), (22, 26))
    # Full 32-tooth bijection check against nav_export.fdi_to_universal
    for fdi in FDI_ORDER:
        u = fdi_to_universal(fdi)
        res = assign_implant_label((Node(u, "Universal", 0.5),), threshold_mm=1.0, enabled=True)
        assert res.fdi == fdi


@pytest.mark.parametrize(
    "bad_num,bad_sys",
    [
        (0, "Universal"),
        (33, "Universal"),
        (-5, "Universal"),
        (19, "FDI"),
        (20, "FDI"),
        (49, "FDI"),
        (51, "FDI"),
        (True, "Universal"),
        (False, "FDI"),
        (16.0, "Universal"),
        ("16", "Universal"),
        (16, "universal"),
        (16, "ToothSeg"),
    ],
)
def test_out_of_domain_numbers_and_systems_fail_closed(bad_num, bad_sys):
    with pytest.raises(FdiAssignError):
        tooth_neighbors(bad_num, system=bad_sys)
    with pytest.raises(FdiAssignError):
        Node(bad_num, bad_sys, 1.0)


def test_invalid_label_thresholds_and_candidates_fail_closed():
    with pytest.raises(FdiAssignError):
        Node(46, "FDI", -0.01)
    with pytest.raises(FdiAssignError):
        Node(46, "FDI", float("nan"))
    with pytest.raises(FdiAssignError):
        assign_implant_label((Node(46, "FDI", 1.0),), threshold_mm=-1.0, enabled=True)
    with pytest.raises(FdiAssignError):
        assign_implant_label((Node(46, "FDI", 1.0),), threshold_mm=float("inf"), enabled=True)
    with pytest.raises(FdiAssignError):
        assign_implant_label((Node(46, "FDI", 1.0),), threshold_mm=3.0, enabled=1)  # type: ignore[arg-type]
    with pytest.raises(FdiAssignError):
        assign_implant_label("46", threshold_mm=3.0, enabled=True)  # type: ignore[arg-type]


def test_planner_preserves_site_fdi_under_conflicting_or_ambiguous_suggestions(r46_phantom):
    p = r46_phantom
    cfg = planner.PlannerConfig(
        search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
        measurement=_make_measurement_cfg(),
    )
    baseline = planner.plan_with_diagnostics(
        planner.PlannerInput(
            "IVN-SYNTH-R46-01",
            p["vol"],
            planner.AnatomyMasks(bone=p["bone_lm"]),
            p["prosthetic"],
            p["catalog"],
            _make_catalog_meta(),
            cfg,
        )
    )
    # Conflicting suggestion (36) + ambiguous overlap (46 & 36 both < T=3)
    for nodes in (
        (Node(36, "FDI", 0.5),),
        (Node(46, "FDI", 1.0), Node(36, "FDI", 1.5)),
        (Node(36, "FDI", 1.5), Node(46, "FDI", 1.0)),
    ):
        req = planner.PlannerInput(
            "IVN-SYNTH-R46-01",
            p["vol"],
            planner.AnatomyMasks(bone=p["bone_lm"]),
            p["prosthetic"],
            p["catalog"],
            _make_catalog_meta(),
            cfg,
            implant_label_candidates=nodes,
            implant_label_threshold_mm=3.0,
        )
        out = planner.plan_with_diagnostics(req)
        assert out.provenance["site_fdi"] == 46
        assert out.provenance["site_neighbors_fdi"] == {"first": [45, 47], "second": [44, 48]}
        assert [(c.id, c.plan, c.metrics) for c in out.candidates] == [
            (c.id, c.plan, c.metrics) for c in baseline.candidates
        ]

    # Missing threshold when candidates provided -> PlannerError
    with pytest.raises(planner.PlannerError, match="implant_label_threshold_mm"):
        planner.PlannerInput(
            "IVN-SYNTH-R46-01",
            p["vol"],
            planner.AnatomyMasks(bone=p["bone_lm"]),
            p["prosthetic"],
            p["catalog"],
            _make_catalog_meta(),
            cfg,
            implant_label_candidates=(Node(46, "FDI", 1.0),),
        )


# ---------------------------------------------------------------------------
# 2. Implant drag / release / LPS axis / Undo sync & G1-G3 preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dpi", [96, 144, 192])
def test_rapid_drag_throttle_exact_release_and_undo_pre_vs_post(monkeypatch, dpi):
    base = edit.EditPose((2.0, 3.0, 4.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    scene = edit.SlicerImplantScene(None, None, base)
    scene.attach = lambda editor: setattr(scene, "_editor", editor)
    scene._follow_platform = Mock()
    scene.show_pose = Mock()

    gate = WorkflowGate(pathway="mandible")
    for s in range(1, 7):
        gate.approve_step(s, "SYNTHETIC-REVIEWER-1")

    commits = []
    timer = Mock()
    clock = [10.0]
    monkeypatch.setattr(edit, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def eval_pose(_ctx, pose):
        clr = float(pose.apex_lps[2] + 10.0)  # base apex z=-6 -> clr=4.0
        verdict = edit.PASS if clr >= 2.0 else edit.FAIL
        row = edit.CheckRow("clearance_canal_effective_mm", "Canal", clr, verdict, ">= 2.0 mm", "", True)
        return edit.SafetyReport((row,), verdict, {"clearance_canal_effective_mm": clr}, {})

    monkeypatch.setattr(edit, "evaluate_pose", eval_pose)
    editor = edit.PlacementEditor(
        None,
        gate,
        base,
        scene=scene,
        actor_provider=lambda: "SYNTH-DOC-1",
        step_available=lambda s: s <= 7,
        timer_factory=lambda: timer,
        on_commit=commits.append,
    )
    assert editor.last_report.verdict == edit.PASS
    assert editor.last_report.metrics["clearance_canal_effective_mm"] == pytest.approx(4.0)

    matrix = np.eye(4)
    scene._matrix_lps = lambda: frames.ras_to_lps_matrix(frames.lps_to_ras_matrix(matrix))

    # Rapid 50 drag events within 5ms (< 1/60s = 16.6ms)
    scene._on_pointer(None, "LeftButtonPressEvent")
    for k in range(1, 51):
        clock[0] += 0.0001
        px = (0.05 * k) * dpi / 25.4
        matrix[2, 3] = -px * 25.4 / dpi  # moves down toward canal
        scene._on_modified()

    # Slice follow was throttled to 1 redraw during drag; nothing committed yet; approval blocked!
    assert scene._follow_platform.call_count == 1
    assert editor.pending
    assert not editor.report_is_current
    assert editor.approval_blocker() is not None
    assert commits == []
    # Uncommitted preview must NOT overwrite last_report metrics
    assert editor.last_report.metrics["clearance_canal_effective_mm"] == pytest.approx(4.0)

    # Undo BEFORE release: discards preview, does NOT commit to gate or _history
    v_before = gate.graph.a[edit.ARTIFACT_ID].version
    assert editor.can_undo()
    assert editor.undo()
    assert not editor.pending
    assert editor.current_pose == base
    assert editor.report_is_current
    assert gate.graph.a[edit.ARTIFACT_ID].version == v_before
    assert commits == []
    assert not editor.can_undo()

    # Now drag to FAIL region (-3mm -> clearance=1.0 < 2.0) and release
    scene._on_pointer(None, "LeftButtonPressEvent")
    matrix[2, 3] = -1.0
    scene._on_modified()
    matrix[2, 3] = -3.0
    scene._on_pointer(None, "LeftButtonReleaseEvent")

    target_fail = base.replaced(platform_lps=(2.0, 3.0, 1.0))
    assert not editor.pending
    assert editor.report_is_current
    assert editor.current_pose == target_fail
    assert commits == [target_fail]
    assert editor.last_report.metrics["clearance_canal_effective_mm"] == pytest.approx(1.0)
    assert editor.last_report.verdict == edit.FAIL
    assert "FAIL" in (editor.approval_blocker() or "")

    # Debounced spinbox edit + Undo before timer fires + delayed timer firing
    editor.set_platform((2.0, 3.0, 0.0))
    assert editor.pending and not editor.report_is_current
    assert editor.undo()
    timer.timeout.connect.call_args.args[0]()  # delayed stale timer callback
    assert commits == [target_fail]
    assert editor.current_pose == target_fail
    assert editor.report_is_current

    # Undo AFTER release returns to base (PASS) and commits to gate
    assert editor.undo()
    assert editor.current_pose == base
    assert editor.last_report.verdict == edit.PASS
    assert editor.approval_blocker() is None
    assert commits == [target_fail, base]


@pytest.mark.parametrize(
    "a,b",
    [
        ((0.0, 0.0, -1.0), (5e-7, 0.0, -1.0)),  # near 0
        ((0.0, 0.0, 1.0), (5e-7, 0.0, 1.0)),    # near 0 (+z)
        ((0.0, 0.0, 1.0), (5e-7, 0.0, -1.0)),   # near pi
        ((0.0, 0.0, -1.0), (-5e-7, 0.0, 1.0)),  # near pi
        ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)),     # exact 0
        ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)),    # exact pi
    ],
)
def test_rotation_between_near_zero_and_pi_preserves_rigid_and_tip(a, b):
    base = edit.EditPose((10.0, -20.0, 30.0), a, 4.0, 10.0)
    target = base.replaced(axis_lps=b)
    m = edit.transform_between(base, target)
    frames.assert_rigid(m)
    mapped = frames.apply(m, [base.platform_lps, base.apex_lps])
    np.testing.assert_allclose(mapped, [target.platform_lps, target.apex_lps], atol=1e-12, rtol=0.0)


@pytest.mark.parametrize(
    "bad_patch",
    [
        ((0, 3), float("nan")),
        ((1, 3), float("inf")),
        ((2, 3), float("-inf")),
        ((0, 0), -1.0),  # reflection det=-1
        ((0, 0), 1.05),  # scale
    ],
)
def test_frames_assert_rigid_rejects_nonfinite_and_nonrigid(bad_patch):
    (r, c), val = bad_patch
    m = np.eye(4)
    m[r, c] = val
    with pytest.raises(frames.FrameError):
        frames.assert_rigid(m)


def test_g1_g3_wall_constraint_not_relaxed_in_edit_evaluation():
    shape = (40, 40, 40)
    aff = np.eye(4)
    vol = Volume(np.zeros(shape, np.float32), aff, (1.0, 1.0, 1.0), "SYNTH-G13")
    bone = np.ones(shape, dtype=bool)
    # Bone slab inside FOV and max_half_mm=15: x in [10, 22), center at x=20, r=2 -> +x wall=0mm, eff=-0.5mm
    bone[:, :, :10] = False
    bone[:, :, 22:] = False
    ctx = edit.EditContext(
        volume=vol,
        masks={"bone": LabelMap(bone, aff)},
        graft_bone=None,
        constraints=(Constraint("wall_g1", "min_bone_wall_effective_mm", ">=", 1.0, "SYNTHETIC-TEST"),),
        pathway="mandible",
        error_budget_mm=0.5,
        min_wall_mm=1.0,
        bl_dir_lps=(1.0, 0.0, 0.0),
    )
    pose = edit.EditPose((20.0, 20.0, 25.0), (0.0, 0.0, -1.0), 4.0, 8.0)
    rep = edit.evaluate_pose(ctx, pose)
    assert rep.verdict == edit.FAIL
    assert rep.metrics["min_bone_wall_effective_mm"] < 1.0


# ---------------------------------------------------------------------------
# 3. Segmentation session, cancellation, error typing & stale cache rejection
# ---------------------------------------------------------------------------


@pytest.fixture
def synth_vol():
    return Volume(np.zeros((4, 5, 6), np.float32), np.eye(4), (1.0, 1.0, 1.0), "SYNTH-SEG-1")


def _seg_cfg(cache_dir: Path) -> seg.SegRunnerConfig:
    return seg.SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=cache_dir, model_version="v1")


def _write_bundle(bundle_dir: Path, vol: Volume, *, case_key: str = "real_lower") -> None:
    bundle = rs.RealSampleBundle(
        case_key=case_key,
        case_id=vol.series_uid,
        pathway="mandible" if case_key == "real_lower" else "maxilla",
        data_kind=rs.REAL_DATA_KIND,
        disclaimer_vi=rs.REAL_BANNER_VI,
        volume_data=vol.data,
        volume_affine_lps=vol.affine,
        meshes=[],
        meta={"meshes": [], "spacing_mm": list(vol.spacing), "dims_kji": list(vol.data.shape)},
        locks={},
    )
    rs.save_real_bundle(bundle, bundle_dir)


def test_cancellation_at_every_boundary_leaves_no_artifacts(tmp_path, synth_vol, monkeypatch):
    cfg = _seg_cfg(tmp_path / "cache")

    # 1. CancelledError inside runner_fn
    def raise_cancelled(_v, _d, _c):
        raise CancelledError("future cancelled")

    with pytest.raises(seg.SegmentationCancelled):
        seg.run_segmentation(synth_vol, cfg, runner_fn=raise_cancelled)
    assert not (tmp_path / "cache").exists()

    # 2. Cancel during subprocess execution even if subprocess exits 0 (e.g., BSR 100/100 progress)
    import io

    cancelled = Event()

    class _FakeSubprocOk:
        def __init__(self, cmd, **kwargs):
            cancelled.set()
            self.pid = 0
            self.returncode = 0
            self.stdout = io.BytesIO(b"100/100")
            self.stderr = io.BytesIO(b"")

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    with monkeypatch.context() as m:
        m.setattr(subprocess, "Popen", _FakeSubprocOk)
        with pytest.raises(seg.SegmentationCancelled):
            seg.run_segmentation(synth_vol, cfg, cancel_requested=cancelled.is_set)
    assert not list((tmp_path / "cache").glob("*.npz"))

    # 3. Cancel right before atomic cache replace -> tmp files cleaned up, no cache published
    cancelled.clear()
    orig_replace = seg.os.replace

    def cancel_before_replace(src, dst):
        cancelled.set()
        seg.check_cancelled(cancelled.is_set)
        return orig_replace(src, dst)

    # Note: _write_cache_atomic checks cancel_requested right BEFORE os.replace, so trigger via json.dumps
    orig_dumps = seg.json.dumps

    def cancel_during_meta_dump(*args, **kwargs):
        cancelled.set()
        return orig_dumps(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(seg.json, "dumps", cancel_during_meta_dump)
        with pytest.raises(seg.SegmentationCancelled):
            seg.run_segmentation(
                synth_vol,
                cfg,
                runner_fn=lambda v, d, c: np.ones(v.data.shape, np.uint8),
                cancel_requested=cancelled.is_set,
            )
    assert not list((tmp_path / "cache").glob("*.npz"))
    assert not list((tmp_path / "cache").glob("*.tmp"))

    # 4. Cancel after island filter boundary
    cancelled.clear()
    orig_filter = seg.apply_island_filter

    def cancel_in_filter(*args, **kwargs):
        res = orig_filter(*args, **kwargs)
        cancelled.set()
        return res

    with monkeypatch.context() as m:
        m.setattr(seg, "apply_island_filter", cancel_in_filter)
        with pytest.raises(seg.SegmentationCancelled):
            seg.run_segmentation(
                synth_vol,
                cfg,
                runner_fn=lambda v, d, c: np.ones(v.data.shape, np.uint8),
                cancel_requested=cancelled.is_set,
                island_filter_min_volume_mm3=1.0,
            )


@pytest.mark.parametrize(
    "bad_output,expected_exc",
    [
        ([[[1]]], seg.SegmentationTensorError),
        (np.ones((4, 5, 6), dtype=bool), seg.SegmentationTensorError),
        (np.ones((4, 5, 6), dtype=np.float32), seg.SegmentationTensorError),
        (np.ones((4, 5, 5), dtype=np.uint8), seg.SegmentationTensorError),
        (np.ones((1, 4, 5, 6), dtype=np.uint8), seg.SegmentationTensorError),
        (np.full((4, 5, 6), 9, dtype=np.uint8), seg.SegmentationError),
        (np.zeros((4, 5, 6), dtype=np.uint8), seg.SegmentationError),
    ],
)
def test_invalid_tensor_and_label_outputs_fail_closed(tmp_path, synth_vol, bad_output, expected_exc):
    with pytest.raises(expected_exc):
        seg.run_segmentation(synth_vol, _seg_cfg(tmp_path), runner_fn=lambda _v, _d, _c: bad_output)


def test_spacing_and_uid_change_reject_stale_cache(tmp_path, synth_vol):
    cfg = _seg_cfg(tmp_path)
    runner = Mock(return_value=np.ones(synth_vol.data.shape, np.uint8))
    first = seg.run_segmentation(synth_vol, cfg, runner_fn=runner)
    assert not first.from_cache

    # Same volume + UID -> cache hit
    second = seg.run_segmentation(synth_vol, cfg, runner_fn=runner)
    assert second.from_cache and runner.call_count == 1

    # Changed series_uid -> fails closed on cache lookup
    diff_uid = Volume(synth_vol.data.copy(), synth_vol.affine.copy(), synth_vol.spacing, "SYNTH-OTHER")
    with pytest.raises(seg.SegmentationError, match="series"):
        seg.run_segmentation(diff_uid, cfg, runner_fn=runner)

    # Changed voxel spacing in affine -> new cache key, never reuses old cache
    diff_sp = Volume(synth_vol.data.copy(), np.diag([0.5, 0.5, 0.5, 1.0]), (0.5, 0.5, 0.5), "SYNTH-SEG-1")
    third = seg.run_segmentation(diff_sp, cfg, runner_fn=runner)
    assert not third.from_cache and runner.call_count == 2


def test_legacy_bundle_cache_rejects_uid_or_voxel_tampering(tmp_path, monkeypatch):
    bdir = tmp_path / "real_lower"
    dcm16 = "0123456789abcdef"
    uid = f"BLUESKY-LOWER-{dcm16[:8]}"
    vol = Volume(np.zeros((4, 5, 6), np.float32), np.eye(4), (1.0, 1.0, 1.0), uid)
    bundle = rs.RealSampleBundle(
        case_key="real_lower",
        case_id=uid,
        pathway="mandible",
        data_kind=rs.REAL_DATA_KIND,
        disclaimer_vi=rs.REAL_BANNER_VI,
        volume_data=vol.data,
        volume_affine_lps=vol.affine,
        meshes=[],
        meta={"meshes": [], "spacing_mm": [1.0, 1.0, 1.0], "dims_kji": [4, 5, 6], "dcm_sha256_16": dcm16},
        locks={},
    )
    rs.save_real_bundle(bundle, bdir)

    # Simulate legacy cache at bdir/seg_cache (without series_sha256) and legacy seg.npz/seg_meta.json
    cfg = seg.SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=bdir / "seg_cache", model_version="v1", dataset_name="Dataset112_DentalSegmentator_v100")
    res = seg.run_segmentation(vol, cfg, runner_fn=lambda v, d, c: np.ones(v.data.shape, np.uint8))
    cache_meta_path = bdir / "seg_cache" / f"{res.input_sha256}.meta.json"
    cmeta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
    cmeta.pop("series_sha256", None)
    cache_meta_path.write_text(json.dumps(cmeta), encoding="utf-8")

    np.savez_compressed(bdir / "seg.npz", mask__maxilla_skull=np.ones((4, 5, 6), dtype=bool))
    (bdir / "seg_meta.json").write_text(
        json.dumps({"review_status": "draft_ai", "model_version": "v1"}), encoding="utf-8"
    )
    man_path = bdir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    for name in real.SEG_FILES:
        man["sha256"][name] = rs._sha256(bdir / name)
    man_path.write_text(json.dumps(man), encoding="utf-8")

    # Valid legacy load succeeds
    loaded = real.load_segmentation(bdir)
    assert loaded is not None and loaded["meta"]["case_id"] == uid

    # Tamper 1: change case_id without matching dcm_sha256_16 (with updated manifest) -> rejected
    meta_json = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
    meta_json["case_id"] = "BLUESKY-LOWER-deadbeef"
    (bdir / "meta.json").write_text(json.dumps(meta_json), encoding="utf-8")
    man["sha256"]["meta.json"] = rs._sha256(bdir / "meta.json")
    man_path.write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(rs.RealSampleError, match="ID volume"):
        real.load_segmentation(bdir)

    # Restore case_id, tamper 2: change volume voxel in arrays.npz (with updated manifest) -> rejected
    meta_json["case_id"] = uid
    (bdir / "meta.json").write_text(json.dumps(meta_json), encoding="utf-8")
    man["sha256"]["meta.json"] = rs._sha256(bdir / "meta.json")
    arr = dict(np.load(bdir / "arrays.npz", allow_pickle=False))
    arr["volume_data"] = arr["volume_data"] + 5.0
    np.savez(bdir / "arrays.npz", **arr)
    man["sha256"]["arrays.npz"] = rs._sha256(bdir / "arrays.npz")
    man_path.write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(rs.RealSampleError, match="cache"):
        real.load_segmentation(bdir)


def test_new_bundle_save_cancelled_before_publish_preserves_sample(tmp_path, synth_vol, monkeypatch):
    bdir = tmp_path / "real_lower"
    _write_bundle(bdir, synth_vol)
    monkeypatch.setattr(real, "real_bundle_dir", lambda _: bdir)
    runner = Mock(return_value=np.ones(synth_vol.data.shape, np.uint8))
    real.run_real_segmentation("real_lower", seg_home=tmp_path, runner_fn=runner)
    before_npz = (bdir / "seg.npz").read_bytes()
    before_meta = (bdir / "seg_meta.json").read_bytes()
    before_man = (bdir / "manifest.json").read_bytes()

    cancelled = Event()
    orig_json_dumps = real.json.dumps

    def cancel_on_manifest(obj, *args, **kwargs):
        if isinstance(obj, dict) and "seg_input_sha256" in obj:
            cancelled.set()
        return orig_json_dumps(obj, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(real.json, "dumps", cancel_on_manifest)
        with pytest.raises(seg.SegmentationCancelled):
            real.save_segmentation(
                bdir,
                {"maxilla_skull": np.zeros(synth_vol.data.shape, dtype=bool)},
                json.loads(before_meta),
                cancel_requested=cancelled.is_set,
            )
    assert (bdir / "seg.npz").read_bytes() == before_npz
    assert (bdir / "seg_meta.json").read_bytes() == before_meta
    assert (bdir / "manifest.json").read_bytes() == before_man


# ---------------------------------------------------------------------------
# 4. Golden K24 compatibility with optional label metadata
# ---------------------------------------------------------------------------


def test_k24_golden_bit_identical_and_metadata_opt_in(k24_r46_fixture):  # noqa: F811
    baseline = _run_k24(k24_r46_fixture)
    assert _digest(baseline) == GOLDEN_SHA256
    assert "implant_label" not in baseline.provenance
    assert "site_neighbors_fdi" not in baseline.provenance

    meta = _make_catalog_meta()
    meas = _make_measurement_cfg()
    pro = planner.ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=(0.0, 0.0, 10.0),
        ideal_axis_lps=(0.0, 0.0, -1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
        prosthetic_space_mm=9.5,
    )
    grid = _make_grid(catalog_subset_refs=("SYNTH-3.0x10.0", "SYNTH-4.0x10.0"))
    inp = planner.PlannerInput(
        case_ref="IVN-SYNTH-K24-V205",
        volume=k24_r46_fixture["vol"],
        masks=planner.AnatomyMasks(bone=k24_r46_fixture["bone"], mandibular_canal=k24_r46_fixture["canal"]),
        prosthetic=pro,
        catalog=k24_r46_fixture["catalog"],
        catalog_meta=meta,
        config=planner.PlannerConfig(search_grid=grid, measurement=meas),
        implant_label_candidates=(Node(36, "FDI", 1.0), Node(46, "FDI", 2.0)),
        implant_label_threshold_mm=3.0,
    )
    out = planner.plan_with_diagnostics(inp)
    assert out.provenance["site_fdi"] == 46
    assert out.provenance["implant_label"]["status"] == "ambiguous"
    assert out.provenance["implant_label"]["fdi"] is None
    assert out.provenance["site_neighbors_fdi"] == {"first": [45, 47], "second": [44, 48]}

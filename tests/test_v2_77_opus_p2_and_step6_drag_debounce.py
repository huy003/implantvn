"""V2-77 regression & adversarial tests:
1. Opus 5.5 P2-3: multi-layer SE(3)-invariant arch preservation in reg_auto._filter_exposed_crown_mask
   blocking 6/14 fragments even when a corrupted bone mask swallows ~20% of the arch.
2. Opus 5.5 P2-4a: EditPose preserves real implant_kind through from_pose/replaced/to_plan/same_as
   and GuideWindowPanel._require_same_plan + chairside_export detect implant_kind changes.
3. Opus 5.5 Rec #2: reg_p2v.PointToVolumeResult & reg_step record finite PHI-free observability_ratio
   with clear headroom above _OBS_MIN_SV_RATIO (0.08), verified on synthetic & real_lower/real_upper.
4. Sonnet 5.5 AUDIT-V272 P2-2: ProstheticPanel Step 6 K21 drag coalescing/debounce (50-event storm -> <=1
   recompute), PointStart/EndInteractionEvent gating, explicit headless flush, 0 leaks & immutable ReviewGraph.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(SLICER_PKG), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import reg, reg_auto, reg_p2v  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.frames import lps_to_ras_points, ras_to_lps_points  # noqa: E402
from ImplantVNLib.logic import chairside_export, reg_step as step  # noqa: E402
from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    EditPose,
    PlacementEditError,
    apply_transform,
)
from ImplantVNLib.logic.prosthetic_step import ProstheticStepError  # noqa: E402
from ImplantVNLib.logic.real_sample import (  # noqa: E402
    CLINIC_DATA_KIND,
    attach_segmentation,
    load_real_bundle,
    real_bundle_dir,
)
from ImplantVNLib.logic.real_segmentation import load_segmentation  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGateError  # noqa: E402
from ImplantVNLib.ui import prosthetic_panel as panel_mod  # noqa: E402
from ImplantVNLib.ui.guide_window_panel import GuideWindowPanel  # noqa: E402
from tests.test_v2_62_autoreg_crown_band import (  # noqa: E402
    _build_synthetic_jaw_with_roots_and_bone,
    _make_bundle,
    _subset_ios_mesh,
)
from tests.test_v2_66_reg_p2v_p1_and_core_p2 import _register as _register_p2v_solid  # noqa: E402
from tests.test_v2_72_emergence_profile_and_margin_ux import (  # noqa: E402
    _FakeClosedCurveNode,
    _FakeScene,
    _open_ios_dome,
)


def _find_real_bundle_dir(key: str) -> Path | None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / key)
    candidates.append(real_bundle_dir(key))
    # Worktree sibling fallback (relative, portable across OSes)
    candidates.append(REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles" / key)
    for cand in candidates:
        if (cand / "manifest.json").is_file() and (cand / "seg.npz").is_file():
            return cand
    return None


def _fast_preset() -> step.RegistrationPreset:
    base = step.load_registration_preset()
    fast_cfg = dict(
        base.auto["config"],
        use_bsr_triplet=False,
        check_mirror=False,
        yaw_step_deg=10.0,
        n_stage_b=20,
        n_stage_c=3,
        coarse_ios_points=500,
        coarse_target_points=4000,
        final_ios_points=1600,
    )
    return step.RegistrationPreset(**{**base.__dict__, "auto": {**base.auto, "config": fast_cfg}})


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v, dtype=np.float64)
    for j in range(3):
        np.add.at(vn, f[:, j], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.where(ln > 1e-12, ln, 1.0)


def _swallow_teeth(ph: dict, indices: list[int]) -> np.ndarray:
    aff = ph["affine"]
    shape = ph["teeth_mask"].shape
    xs = aff[0, 3] + np.arange(shape[2]) * aff[0, 0]
    ys = aff[1, 3] + np.arange(shape[1]) * aff[1, 1]
    zs = aff[2, 3] + np.arange(shape[0]) * aff[2, 2]
    _zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    extra = np.zeros(shape, dtype=bool)
    for k in indices:
        th = -1.85 + k * (3.70 / 13.0)
        cx = (24.5 + (1.6 if k >= 7 else 0.0)) * math.sin(th)
        cy = -(22.0 + 0.28 * k) * math.cos(th)
        extra |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= 5.5 ** 2
    return ph["bone_mask"] | extra


@pytest.fixture(scope="module")
def mandible_ph():
    return _build_synthetic_jaw_with_roots_and_bone(pathway="mandible", sp=0.5)


@pytest.fixture(scope="module")
def maxilla_ph():
    return _build_synthetic_jaw_with_roots_and_bone(pathway="maxilla", sp=0.5)


@pytest.fixture(scope="module")
def fast_preset():
    return _fast_preset()


# =============================================================================
# 1. Opus 5.5 P2-3: Multi-layer crown-band guard blocks 6/14 + 20% bad bone mask
# =============================================================================


@pytest.mark.parametrize(
    "attack_kind",
    ["post_y0", "post_y2", "post_y5", "right_3teeth", "left_3teeth", "ant_3teeth", "split_3teeth"],
)
def test_opus_p2_3_bad_bone_mask_20pct_falls_back_and_blocks_6_of_14_on_all_metrics(
    mandible_ph, fast_preset, attack_kind: str
):
    aff = mandible_ph["affine"]
    shape = mandible_ph["teeth_mask"].shape
    ys = aff[1, 3] + np.arange(shape[1]) * aff[1, 1]
    if attack_kind == "post_y0":
        bad_bone = mandible_ph["bone_mask"] | np.broadcast_to(ys[None, :, None] > 0.0, shape)
        frag_teeth = [4, 5, 6, 7, 8, 9]
    elif attack_kind == "post_y2":
        bad_bone = mandible_ph["bone_mask"] | np.broadcast_to(ys[None, :, None] > 2.0, shape)
        frag_teeth = [4, 5, 6, 7, 8, 9]
    elif attack_kind == "post_y5":
        bad_bone = mandible_ph["bone_mask"] | np.broadcast_to(ys[None, :, None] > 5.0, shape)
        frag_teeth = [4, 5, 6, 7, 8, 9]
    elif attack_kind == "right_3teeth":
        bad_bone = _swallow_teeth(mandible_ph, [11, 12, 13])
        frag_teeth = [5, 6, 7, 8, 9, 10]
    elif attack_kind == "left_3teeth":
        bad_bone = _swallow_teeth(mandible_ph, [0, 1, 2])
        frag_teeth = [8, 9, 10, 11, 12, 13]
    elif attack_kind == "ant_3teeth":
        bad_bone = _swallow_teeth(mandible_ph, [5, 6, 7])
        frag_teeth = [8, 9, 10, 11, 12, 13]
    else:
        bad_bone = _swallow_teeth(mandible_ph, [0, 6, 13])
        frag_teeth = [7, 8, 9, 10, 11, 12]

    bundle = _make_bundle(mandible_ph, np.eye(4), include_bone=True, bone_override=bad_bone)
    pts, nrm, info = step.teeth_target_from_bundle(bundle, fast_preset, exposed_crowns_only=True)
    pts_full, _, _ = step.teeth_target_from_bundle(
        _make_bundle(mandible_ph, np.eye(4), include_bone=False), fast_preset, exposed_crowns_only=False
    )

    # Corrupted bone mask MUST trigger fallback to full teeth surface (defense in depth!)
    assert info["exposed_crown_filtered"] is False, (attack_kind, info)
    assert info["exposed_crown_reason"] == "arch_perimeter_truncated"
    assert len(pts) == len(pts_full)
    for k in (
        "arch_axis_retention",
        "arch_minor_axis_retention",
        "arch_footprint_retention",
        "arch_pca_footprint_retention",
        "arch_pca_proximity_retention",
        "arch_pca_extent_retention",
        "arch_pca_centroid_shift",
    ):
        assert math.isfinite(float(info[k])), (k, info[k])

    # All 4 coverage gates (cov, spatial, area, effective) MUST stay strictly < 0.50 for 6/14!
    cfg = reg_auto.AutoRegConfig(**fast_preset.auto["config"])
    v_frag, f_frag = _subset_ios_mesh(mandible_ph, frag_teeth, np.eye(4))
    vn = _vertex_normals(v_frag, f_frag)
    measured = reg_auto._measure(
        np.eye(4), v_frag, vn, cKDTree(pts), pts, nrm, 1.0, cfg, {}, full_dst_p=pts, full_dst_n=nrm
    )
    for metric_key in (
        "target_coverage",
        "spatial_target_coverage",
        "area_target_coverage",
        "effective_target_coverage",
    ):
        assert measured[metric_key] < 0.50, (attack_kind, metric_key, measured[metric_key])

    # End-to-end auto-registration MUST reject the 6/14 fragment as UNKNOWN
    if attack_kind in ("post_y0", "split_3teeth"):
        bundle.meshes = [NS(name="Mandibular_6of14", vertices_lps=v_frag, faces=f_frag)]
        prop = step.propose_auto_registration(bundle, 0, fast_preset)
        assert prop.status == reg_auto.STATUS_UNKNOWN
        assert prop.transform_ios_to_cbct is None
        for metric_key in (
            "target_coverage",
            "spatial_target_coverage",
            "area_target_coverage",
            "effective_target_coverage",
        ):
            assert prop.metrics[metric_key] < 0.50


@pytest.mark.parametrize("frag", [[0, 1, 2, 3], [0, 1, 2, 3, 4], [4, 5, 6, 7, 8, 9]])
def test_opus_p2_3_clean_bone_blocks_4_5_6_fragments_while_full_arch_stays_estimated(
    mandible_ph, maxilla_ph, fast_preset, frag: list[int]
):
    truth = np.eye(4)
    v_frag, f_frag = _subset_ios_mesh(mandible_ph, frag, truth)
    bundle = _make_bundle(mandible_ph, truth, include_bone=True)
    bundle.meshes = [NS(name="Mandibular_Frag", vertices_lps=v_frag, faces=f_frag)]
    prop = step.propose_auto_registration(bundle, 0, fast_preset)
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None
    assert prop.metrics["target_surface"]["exposed_crown_filtered"] is True
    for metric_key in (
        "target_coverage",
        "spatial_target_coverage",
        "area_target_coverage",
        "effective_target_coverage",
    ):
        assert prop.metrics[metric_key] < 0.50

    if len(frag) == 6:
        # Confirm both clean mandible and clean maxilla full arches stay ESTIMATED / draft_ai
        for ph in (mandible_ph, maxilla_ph):
            b_full = _make_bundle(ph, truth, include_bone=True)
            prop_full = step.propose_auto_registration(b_full, 0, fast_preset)
            assert prop_full.status == reg_auto.STATUS_ESTIMATED, prop_full.reasons
            assert prop_full.review_status == "draft_ai"
            assert prop_full.metrics["target_surface"]["exposed_crown_filtered"] is True


@pytest.mark.parametrize("corrupted", [False, True])
def test_opus_p2_3_crown_filter_strict_se3_invariance_1e_13_at_1000mm(
    mandible_ph, fast_preset, corrupted: bool
):
    aff0 = mandible_ph["affine"]
    shape = mandible_ph["teeth_mask"].shape
    ys = aff0[1, 3] + np.arange(shape[1]) * aff0[1, 1]
    bone = mandible_ph["bone_mask"] | np.broadcast_to(ys[None, :, None] > 0.0, shape) if corrupted else mandible_ph["bone_mask"]

    b0 = _make_bundle(mandible_ph, np.eye(4), include_bone=True, bone_override=bone)
    pts0, nrm0, info0 = step.teeth_target_from_bundle(b0, fast_preset, exposed_crowns_only=True)
    assert info0["exposed_crown_filtered"] is (not corrupted)

    r_se3 = Rotation.from_euler("xyz", [143.0, -52.0, 71.0], degrees=True).as_matrix()
    t_se3 = np.array([580.0, -610.0, 540.0], dtype=np.float64)
    t_se3 = t_se3 * (1000.0 / float(np.linalg.norm(t_se3)))
    t_world = np.eye(4)
    t_world[:3, :3] = r_se3
    t_world[:3, 3] = t_se3

    b1 = NS(
        pathway=b0.pathway,
        masks=b0.masks,
        volume_affine_lps=t_world @ b0.volume_affine_lps,
        meshes=b0.meshes,
    )
    pts1, nrm1, info1 = step.teeth_target_from_bundle(b1, fast_preset, exposed_crowns_only=True)
    assert info1["exposed_crown_filtered"] is info0["exposed_crown_filtered"]
    assert info1.get("exposed_crown_reason") == info0.get("exposed_crown_reason")
    assert len(pts1) == len(pts0)
    for k in (
        "arch_axis_retention",
        "arch_minor_axis_retention",
        "arch_footprint_retention",
        "arch_pca_footprint_retention",
        "arch_pca_proximity_retention",
        "arch_pca_extent_retention",
        "arch_pca_centroid_shift",
    ):
        assert abs(float(info1[k]) - float(info0[k])) <= 1e-13, (k, info0[k], info1[k])
    # World-frame coordinates at ||t||=1000 mm agree up to float64 ulp
    np.testing.assert_allclose(pts1, pts0 @ r_se3.T + t_se3, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(nrm1, nrm0 @ r_se3.T, atol=1e-13, rtol=0.0)


# =============================================================================
# 2. Opus 5.5 P2-4a: EditPose.implant_kind preserved through to_plan & _require_same_plan
# =============================================================================


def test_opus_p2_4a_edit_pose_preserves_implant_kind_and_require_same_plan_blocks_diff():
    # Legacy caller without implant_kind defaults cleanly to "custom" and keeps vars() clean
    base = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="REF-4010", graft_type="none")
    assert base.implant_kind == "custom"
    assert base.to_plan().implant_kind == "custom"
    assert "implant_kind" not in vars(base)
    assert tuple(f.name for f in fields(EditPose)) == (
        "platform_lps",
        "axis_lps",
        "diameter_mm",
        "length_mm",
        "catalog_ref",
        "graft_type",
    )

    # Real implant_kind preserved across constructor, from_pose, replaced, apply_transform, and to_plan()
    p_std = EditPose(
        (10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0,
        catalog_ref="REF-4010", graft_type="none", implant_kind="standard",
    )
    p_narrow = p_std.replaced(implant_kind="narrow")
    p_custom = p_std.replaced(implant_kind="custom")

    assert p_std.implant_kind == "standard"
    assert p_narrow.implant_kind == "narrow"
    assert p_custom.implant_kind == "custom"
    assert p_std.to_plan().implant_kind == "standard"
    assert p_narrow.to_plan().implant_kind == "narrow"
    assert p_custom.to_plan().implant_kind == "custom"
    assert p_std.to_plan(kind="short").implant_kind == "short"

    # replaced() and apply_transform() preserve implant_kind
    moved = p_std.replaced(platform_lps=(11.0, 20.0, 30.0))
    assert moved.implant_kind == "standard" and moved.to_plan().implant_kind == "standard"
    t_shift = np.eye(4)
    t_shift[:3, 3] = [0.5, -0.5, 1.0]
    assert apply_transform(t_shift, p_std).implant_kind == "standard"

    # from_pose() roundtrips ImplantPlan and EditPose preserving real implant_kind
    rt_std = EditPose.from_pose(p_std.to_plan())
    rt_narrow = EditPose.from_pose(p_narrow.to_plan())
    assert rt_std == p_std and rt_std.implant_kind == "standard"
    assert rt_narrow == p_narrow and rt_narrow.implant_kind == "narrow"
    assert p_std != p_narrow and hash(p_std) != hash(p_narrow)

    # same_as() detects implant_kind mismatch
    assert p_std.same_as(p_std) is True
    assert p_std.same_as(rt_std) is True
    assert p_std.same_as(p_narrow) is False
    assert p_std.same_as(p_custom) is False
    assert p_std.same_as(p_narrow.to_plan()) is False

    # GuideWindowPanel._require_same_plan MUST detect implant_kind diff on pose.to_plan()!
    GuideWindowPanel._require_same_plan(p_std.to_plan(), p_std.to_plan())
    with pytest.raises(WorkflowGateError):
        GuideWindowPanel._require_same_plan(p_std.to_plan(), p_narrow.to_plan())
    with pytest.raises(WorkflowGateError):
        GuideWindowPanel._require_same_plan(p_std.to_plan(), base.to_plan())
    with pytest.raises(WorkflowGateError):
        GuideWindowPanel._require_same_plan(p_std.to_plan(), p_custom.to_plan())

    # chairside_export.require_plan_matches_approved MUST reject implant_kind drift too!
    session_std = NS(
        demo_mode=False,
        demo_bundle=NS(data_kind=CLINIC_DATA_KIND),
        is_clinic_case=lambda: True,
        real_decision_pose=p_std,
        current_real_pose=lambda: p_std,
    )
    chairside_export.require_plan_matches_approved(session_std, p_std.to_plan())
    with pytest.raises(WorkflowGateError):
        chairside_export.require_plan_matches_approved(session_std, p_narrow.to_plan())
    with pytest.raises(WorkflowGateError):
        chairside_export.require_plan_matches_approved(session_std, base.to_plan())

    # Invalid implant_kind fails closed
    for bad in ("", "   ", True, False, 123):
        with pytest.raises(PlacementEditError):
            EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, implant_kind=bad)  # type: ignore[arg-type]
        with pytest.raises(PlacementEditError):
            base.to_plan(kind=bad)  # type: ignore[arg-type]


def test_opus_p2_4a_placement_editor_pick_catalog_and_set_size_propagate_implant_kind():
    from slicer.ImplantVN.tests.test_implant_edit import _editor

    ed, *_ = _editor()
    ed.ctx.catalog = (
        NS(ref="STD-4010", diameter_mm=4.0, length_mm=10.0, kind="standard"),
        NS(ref="NRW-3510", diameter_mm=3.5, length_mm=10.0, kind="narrow"),
    )
    ed.pick_catalog("STD-4010")
    assert ed.current_pose.implant_kind == "standard"
    assert ed.current_pose.to_plan().implant_kind == "standard"

    ed.set_size(3.5, 10.0)
    assert ed.current_pose.catalog_ref == "NRW-3510"
    assert ed.current_pose.implant_kind == "narrow"
    assert ed.current_pose.to_plan().implant_kind == "narrow"

    ed.set_size(4.2, 11.0)
    assert ed.current_pose.catalog_ref is None
    assert ed.current_pose.implant_kind == "custom"
    assert ed.current_pose.to_plan().implant_kind == "custom"


# =============================================================================
# 3. Opus 5.5 Rec #2: observability_ratio recorded in reg_p2v & reg_step
# =============================================================================


def test_p2v_observability_ratio_recorded_and_validated_synthetic():
    res, _truth = _register_p2v_solid("asymmetric")
    assert res.observability_ratio is not None
    assert math.isfinite(res.observability_ratio)
    assert res.observability_ratio > 2.0 * reg_p2v._OBS_MIN_SV_RATIO
    assert res.observability_threshold == pytest.approx(0.08, abs=0.0)
    assert res.observability_margin == pytest.approx(res.observability_ratio - 0.08, abs=1e-15)

    diag = step.p2v_diagnostics(res)
    encoded = json.dumps(diag, allow_nan=False)
    assert "observability_ratio" in encoded
    assert diag["observability_ratio"] == pytest.approx(res.observability_ratio, abs=0.0)
    assert diag["observability_threshold"] == pytest.approx(0.08, abs=0.0)
    assert diag["observability_margin"] > 0.08
    assert diag["observability_headroom_ratio"] > 2.0
    assert diag["status"] == "ESTIMATED"
    assert diag["frame"] == "CBCT_LPS"
    assert diag["requires_doctor_confirmation"] is True

    # Legacy 9-positional-arg PointToVolumeResult stays 100% backwards-compatible
    legacy = reg_p2v.PointToVolumeResult(
        np.eye(4), 0.1, 0.9, None, np.eye(6), np.zeros(3), 0.5, 3, None
    )
    assert legacy.observability_ratio is None
    assert legacy.observability_margin is None
    assert step.p2v_diagnostics(legacy)["observability_ratio"] is None

    # evaluate_registration propagates finite observability_ratio onto RegistrationQC and rejects bad values
    preset = step.load_registration_preset()
    tri_v = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    tri_f = np.array([[0, 1, 2]], dtype=np.int64)
    auto_surf = step.AutoSurface(points=tri_v.copy())
    qc_obs = step.evaluate_registration(
        (tri_v, tri_f), auto_surf, np.zeros((0, 3)), np.zeros((0, 3)),
        preset=preset, fixed_pose=np.eye(4), observability_ratio=res.observability_ratio,
    )
    assert qc_obs.observability_ratio == pytest.approx(res.observability_ratio, abs=0.0)
    qc_none = step.evaluate_registration(
        (tri_v, tri_f), auto_surf, np.zeros((0, 3)), np.zeros((0, 3)),
        preset=preset, fixed_pose=np.eye(4),
    )
    assert qc_none.observability_ratio is None

    # Bad observability_ratio fails closed in reg_step validation and evaluate_registration
    for bad in (float("nan"), float("inf"), float("-inf"), -0.01, True, "0.2"):
        with pytest.raises(reg.RegistrationError):
            step._checked_observability_ratio(bad)  # type: ignore[arg-type]
        with pytest.raises(reg.RegistrationError):
            step.evaluate_registration(
                (tri_v, tri_f), auto_surf, np.zeros((0, 3)), np.zeros((0, 3)),
                preset=preset, fixed_pose=np.eye(4), observability_ratio=bad,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_cases_preserve_v262_estimated_and_record_p2v_observability_ratio(case_key: str):
    bdir = _find_real_bundle_dir(case_key)
    if bdir is None:
        pytest.skip(f"Bundle {case_key} not present on this machine")
    preset = step.load_registration_preset()
    bundle = attach_segmentation(load_real_bundle(bdir), load_segmentation(bdir))
    idx = step.auto_mesh_index(bundle)
    assert idx >= 0

    prop = step.propose_auto_registration(bundle, idx, preset)
    assert prop.status == reg_auto.STATUS_ESTIMATED, (case_key, prop.reasons)
    assert prop.review_status == "draft_ai"
    assert prop.transform_ios_to_cbct is not None
    ts = prop.metrics["target_surface"]
    assert ts["exposed_crown_filtered"] is True
    assert ts["arch_pca_proximity_retention"] >= 0.90

    vol = step.volume_from_bundle(bundle)
    verts = np.asarray(bundle.meshes[idx].vertices_lps, dtype=np.float64)
    p2v = step.refine_p2v(verts, vol, prop.transform_ios_to_cbct, prop.transform_ios_to_cbct, preset)
    assert p2v.observability_ratio is not None
    assert math.isfinite(p2v.observability_ratio)
    assert p2v.observability_ratio > reg_p2v._OBS_MIN_SV_RATIO
    assert p2v.observability_margin is not None and p2v.observability_margin > 0.0

    diag = step.p2v_diagnostics(p2v)
    serialized = json.dumps(diag, allow_nan=False)
    assert "patient" not in serialized.lower()
    assert diag["observability_ratio"] == pytest.approx(p2v.observability_ratio, abs=0.0)
    assert diag["observability_headroom_ratio"] > 1.0


# =============================================================================
# 4. Sonnet 5.5 AUDIT-V272 P2-2: Step 6 drag coalescing / debounce & 0 leaks
# =============================================================================


class _FakeDragCurveNode(_FakeClosedCurveNode):
    """Extends _FakeClosedCurveNode with PointStartInteractionEvent & explicit event dispatch."""

    PointStartInteractionEvent = 1000

    def emit(self, event: int) -> None:
        for _, (reg_ev, cb_fn) in list(self.observers.items()):
            if reg_ev == event:
                cb_fn(self, event)


class _FakeCoalescingTimer:
    """Deterministic stand-in for qt.QTimer tracking start/stop/deleteLater & stale fires."""

    def __init__(self, registry: list["_FakeCoalescingTimer"]) -> None:
        self._cb = None
        self.single_shot = False
        self.started_ms: list[int] = []
        self.stopped = 0
        self.deleted = 0
        self.active = False
        self.timeout = NS(connect=self._connect)
        registry.append(self)

    def _connect(self, fn) -> None:
        self._cb = fn

    def setSingleShot(self, flag: bool) -> None:  # noqa: N802
        self.single_shot = bool(flag)

    def start(self, ms: int) -> None:
        self.started_ms.append(int(ms))
        self.active = True

    def stop(self) -> None:
        self.stopped += 1
        self.active = False

    def deleteLater(self) -> None:  # noqa: N802
        self.deleted += 1

    def fire_even_if_stopped(self) -> None:
        if self._cb is not None:
            self._cb()


def _setup_step6_margin_panel(monkeypatch, *, timer_registry: list[_FakeCoalescingTimer] | None):
    scene = _FakeScene()
    v, f = _open_ios_dome()
    ring_r = 2.0
    z_ring = 3.0 - 0.12 * ring_r * ring_r
    angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    ctrl_lps = np.column_stack([ring_r * np.cos(angles), ring_r * np.sin(angles), np.full(6, z_ring)])
    ctrl_node = _FakeDragCurveNode("MarginCtrl", lps_to_ras_points(ctrl_lps), scene=scene)

    created_curves: list[_FakeDragCurveNode] = []

    def fake_add_node(cls_name, name):
        assert cls_name == "vtkMRMLMarkupsClosedCurveNode"
        node = _FakeDragCurveNode(name=name, scene=scene)
        created_curves.append(node)
        return node

    monkeypatch.setitem(sys.modules, "slicer", NS(mrmlScene=NS(AddNewNodeByClass=fake_add_node)))
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkVector3d=lambda x, y, z: (x, y, z)))

    session = ShellSession(workflow_mode="audit")
    for step_idx in range(1, 5):
        session.gate.approve_step(step_idx, actor="SYNTHETIC-REVIEWER-1")
    session.select_step(6)
    graph = session.gate.graph
    snapshot = deepcopy((graph.a, graph.log))

    ios = Mock(key=1, TransformModifiedEvent=10, MeshModifiedEvent=11)
    ios.GetScene.return_value = scene
    ios.AddObserver.side_effect = [201, 202, 203, 204]
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda m: m.key if m is ios else None)
    monkeypatch.setattr("ImplantVNLib.logic.guide_export_step.mesh_from_model_node", lambda _m: (v, f))

    factory = (lambda: _FakeCoalescingTimer(timer_registry)) if timer_registry is not None else None
    panel = panel_mod.ProstheticPanel(
        session, lambda: "SYNTHETIC-REVIEWER-1", lambda: None, lambda: ios,
        margin_debounce_ms=120, margin_timer_factory=factory,
    )
    panel.combos["Điểm margin (markups, theo thứ tự quanh vòng)"] = NS(currentNode=lambda: ctrl_node)

    recompute_count = [0]
    orig_preview = panel.presenter.preview_margin_curve

    def counting_preview(*args, **kwargs):
        recompute_count[0] += 1
        return orig_preview(*args, **kwargs)

    monkeypatch.setattr(panel.presenter, "preview_margin_curve", counting_preview)
    return NS(
        scene=scene,
        ctrl=ctrl_node,
        created=created_curves,
        session=session,
        graph=graph,
        snapshot=snapshot,
        panel=panel,
        recompute_count=recompute_count,
    )


def test_step6_50_point_modified_storm_coalesces_to_single_recompute_and_gating(monkeypatch):
    timers: list[_FakeCoalescingTimer] = []
    rig = _setup_step6_margin_panel(monkeypatch, timer_registry=timers)
    panel, ctrl = rig.panel, rig.ctrl

    # 1. Initial preview computes once
    panel._on_margin_preview()
    assert rig.recompute_count[0] == 1
    assert len(rig.created) == 1

    # 2. Storm of 50 rapid PointModifiedEvent WITHOUT PointStartInteractionEvent -> 0 synchronous recomputes!
    for i in range(50):
        r = 2.0 + 1.1 * (i + 1) / 50.0
        pt_lps = np.array([[r, 0.0, 3.0 - 0.12 * r * r]])
        ctrl.move_point_ras(0, lps_to_ras_points(pt_lps)[0], event=ctrl.PointModifiedEvent)

    assert rig.recompute_count[0] == 1, "50 PointModifiedEvents must NOT synchronously recompute!"
    assert len(timers) == 50
    assert all(t.single_shot and t.started_ms == [120] for t in timers)
    # All 49 superseded timers were stopped + scheduled for deleteLater
    assert all(not t.active and t.stopped == 1 and t.deleted == 1 for t in timers[:-1])
    assert timers[-1].active is True

    # Firing any superseded timer callback MUST be a 0-op
    timers[0].fire_even_if_stopped()
    timers[25].fire_even_if_stopped()
    assert rig.recompute_count[0] == 1

    # Firing the latest timer coalesces all 50 drag ticks into EXACTLY 1 recompute!
    timers[-1].fire_even_if_stopped()
    assert rig.recompute_count[0] == 2
    assert panel._margin_timer is None and panel._margin_pending_sync is False
    # Re-firing same timer again is a 0-op
    timers[-1].fire_even_if_stopped()
    assert rig.recompute_count[0] == 2
    assert len(rig.created) == 1  # in-place curve update

    # 3. Interactive drag: PointStartInteractionEvent -> 50 PointModifiedEvent -> PointEndInteractionEvent
    ctrl.emit(ctrl.PointStartInteractionEvent)
    assert panel._margin_dragging is True
    n_timers_before_drag = len(timers)
    for i in range(50):
        r = 3.1 - 0.8 * (i + 1) / 50.0
        pt_lps = np.array([[r, 0.0, 3.0 - 0.12 * r * r]])
        ctrl.move_point_ras(0, lps_to_ras_points(pt_lps)[0], event=ctrl.PointModifiedEvent)
    assert rig.recompute_count[0] == 2  # 0 recomputes during active drag!
    assert len(timers) == n_timers_before_drag  # 0 timers churned while mouse button held!

    ctrl.emit(ctrl.PointEndInteractionEvent)
    assert panel._margin_dragging is False
    assert rig.recompute_count[0] == 3  # exactly 1 recompute on mouse release!

    # 4. Explicit headless flush works synchronously without Qt event loop
    r_flush = 2.8
    ctrl.points_ras[0] = list(lps_to_ras_points(np.array([[r_flush, 0.0, 3.0 - 0.12 * r_flush * r_flush]]))[0])
    res_flush = panel.flush_margin_preview()
    assert res_flush is not None
    assert rig.recompute_count[0] == 4
    assert panel._margin_timer is None

    # ReviewGraph 100% untouched throughout
    assert (rig.graph.a, rig.graph.log) == rig.snapshot

    # Clean dispose
    panel.dispose()
    assert panel._margin_observers == []
    assert ctrl.observers == {}
    assert panel._margin_timer is None
    assert panel._margin_preview_node is None
    assert (rig.graph.a, rig.graph.log) == rig.snapshot


@pytest.mark.parametrize("exit_mode", ["dispose", "leave_step"])
def test_step6_dispose_and_leave_step_cancel_inflight_timer_zero_callbacks_zero_leaks(
    monkeypatch, exit_mode: str
):
    timers: list[_FakeCoalescingTimer] = []
    rig = _setup_step6_margin_panel(monkeypatch, timer_registry=timers)
    panel, ctrl = rig.panel, rig.ctrl

    panel._on_margin_preview()
    assert rig.recompute_count[0] == 1

    # Queue a 50-event drag burst, leaving the last debounce timer active/pending
    for i in range(50):
        r = 2.0 + 0.9 * (i + 1) / 50.0
        pt_lps = np.array([[r, 0.0, 3.0 - 0.12 * r * r]])
        ctrl.move_point_ras(0, lps_to_ras_points(pt_lps)[0], event=ctrl.PointModifiedEvent)
    pending_timer = timers[-1]
    assert pending_timer.active is True
    assert panel._margin_pending_sync is True

    if exit_mode == "dispose":
        panel.dispose()
    else:
        rig.session.select_step(1)
        panel.refresh()

    # Timer stopped & scheduled for deletion; 0 observers, 0 preview nodes
    assert pending_timer.active is False
    assert pending_timer.stopped >= 1
    assert pending_timer.deleted >= 1
    assert panel._margin_timer is None
    assert panel._margin_pending_sync is False
    assert panel._margin_dragging is False
    assert panel._margin_observers == []
    assert ctrl.observers == {}
    assert panel._margin_preview_node is None
    assert rig.created[0].GetScene() is None

    # Late Qt timer firing AFTER dispose() / leaving Step 6 MUST execute 0 recomputations!
    pending_timer.fire_even_if_stopped()
    assert rig.recompute_count[0] == 1
    assert panel._margin_preview_node is None
    assert panel._margin_observers == []
    assert ctrl.observers == {}
    assert (rig.graph.a, rig.graph.log) == rig.snapshot


def test_step6_invalid_margin_debounce_ms_fails_closed():
    session = ShellSession(workflow_mode="audit")
    for bad in (-1, -100, True, False, 1.5, "120"):
        with pytest.raises(ProstheticStepError):
            panel_mod.ProstheticPanel(
                session, lambda: "SYNTHETIC-REVIEWER-1", lambda: None,
                margin_debounce_ms=bad,  # type: ignore[arg-type]
            )

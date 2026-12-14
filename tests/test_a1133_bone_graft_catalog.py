"""A11-33 analytical probes. All dimensions, signals and catalog entries are synthetic."""
from __future__ import annotations

import json
from dataclasses import replace
from math import hypot

import numpy as np
import pytest

from ivn.bone_audit import SocketAuditConfig
from ivn.bone_quality import BoneQualityError, implant_gray_profile
from ivn.catalog import CatalogError, load_fsp_catalog
from ivn.catalog_select import CatalogSelectError, compare_catalog_rankings
from ivn.frames import FrameError
from ivn.geom import phantom_sinus as ps
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.grid import LabelMap
from ivn.geom.phantom_crown import _build_subdivided_box_mesh
from ivn.graft_region import GraftRegionError, RidgeProbe, plan_graft_from_mesh
from ivn.sinus_lift import RidgeLiftPlanSpec, SinusLiftError, simulate_sinus_lift


@pytest.mark.parametrize("angle", [0.0, np.pi / 3, np.pi])
def test_gray_profile_axis_and_apical_ring(angle):
    frame = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    frame[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    frame[:3, 3] = (1, 2, 3)

    def sample(start, axis, depths):
        xyz = start + depths[:, None] * axis
        return np.sum(xyz ** 2, axis=1)

    profile = implant_gray_profile(frame, 10, 4, sample)
    expected = sample(frame[:3, 3], frame[:3, 2], np.arange(11))
    assert profile.depths_mm == tuple(range(11))
    assert profile.axis_gv == pytest.approx(expected)
    # Opposite offsets cancel the linear term in |p + offset|².
    assert profile.ring_mean_gv == pytest.approx(expected + 1.2**2)
    assert profile.ring_radius_mm == pytest.approx(1.2)


def test_gray_profile_refuses_missing_ring_and_nonrigid_pose():
    with pytest.raises(BoneQualityError):
        implant_gray_profile(np.eye(4), 10, 4, lambda p, a, t: t if not p.any() else t * np.nan)
    with pytest.raises(FrameError):
        implant_gray_profile(np.diag([1, 2, 1, 1]), 10, 4, lambda p, a, t: t)
    frame = np.eye(4)
    frame[0, 3] = np.inf
    with pytest.raises(BoneQualityError):
        implant_gray_profile(frame, 10, 4, lambda p, a, t: t)


def probe():
    config = SocketAuditConfig(probe_radius_mm=2, search_depth_mm=6, sample_step_mm=0.5,
                               min_bone_run_mm=1, cortical_cap_depth_mm=0.5,
                               min_capped_fraction=0.75, min_center_recess_mm=1,
                               peripheral_inner_radius_mm=1.5)
    return RidgeProbe(config, air_gv=-100, cancellous_gv=100)


SITE = (10, 10, 2)
AXIS = (0, 0, 1)


def ridge_phantom():
    data = np.zeros((21, 21, 21), dtype=float)
    data[4:] = 100
    data[4] = 170
    vol = Volume(data, np.eye(4), (1, 1, 1), "synthetic")
    return vol, LabelMap(data > 0, vol.affine)


def test_crest_ratio_equality_and_missing_cap_despite_deep_cortex():
    vol, bone = ridge_phantom()
    check = probe()
    # (170 - (-100)) / (100 - (-100)) = 1.35, inclusive.
    assert check.cortical_ratio == 1.35
    audit = check.audit(bone, vol, SITE, AXIS)
    assert audit.cortical_coverage_ratio == 1 and not audit.open_socket_suspected
    assert replace(check, cortical_ratio=1.36).audit(bone, vol, SITE, AXIS).missing_cortical_cap
    vol.data[4] = 169
    vol.data[6] = 250
    assert check.audit(bone, vol, SITE, AXIS).missing_cortical_cap
    with pytest.raises(GraftRegionError):
        replace(check, air_gv=100)
    with pytest.raises(GraftRegionError):
        check.audit(bone, vol, (1, 10, 2), AXIS)


def test_recessed_socket_label_flows_to_mesh_plan():
    vol, bone = ridge_phantom()
    bone.data[4:6, 10, 10] = False
    vol.data[6, 10, 10] = 170
    mesh = _build_subdivided_box_mesh((8, 12), (8, 12), (1, 5), nx=1, ny=1, nz=1)
    _, info = plan_graft_from_mesh(mesh, bone, vol, min_size_mm=1, max_size_mm=20,
                                   ridge=probe(), site_lps=SITE, axis_lps=AXIS)
    audit = info["ridge_audit"]
    assert audit["center_recess_mm"] == 2 and not audit["missing_cortical_cap"]
    assert audit["open_socket_suspected"] and "ổ nhổ răng" in info["review_note"]
    assert info["status"] == "ESTIMATED" and info["review_required"]


def test_ridge_audit_tracks_scan_gain_and_rotated_anisotropic_grid():
    vol, bone = ridge_phantom()
    affine = np.array([[0, 0, 1, 7], [0.5, 0, 0, 3], [0, 1, 0, 6], [0, 0, 0, 1.]])
    vol = Volume(3 * vol.data + 11, affine, (0.5, 1, 1), "synthetic")
    check = replace(probe(), air_gv=-289, cancellous_gv=311)
    audit = check.audit(LabelMap(bone.data, affine), vol, (9, 8, 16), (1, 0, 0))
    assert audit.cortical_coverage_ratio == 1 and not audit.open_socket_suspected
    assert audit.center_bone_depth_mm == 1.5


def test_lift_missing_cap_keeps_display_only_and_truncated_mask_refused(tmp_path):
    truth = ps.write_sinus_phantom(tmp_path, seed=11)
    vol = load_series(tmp_path)
    bone = LabelMap(truth["bone_mask"], vol.affine)
    sinus = LabelMap(truth["sinus_cavity_mask"], vol.affine)
    vol.data[bone.data] = 100
    spec = RidgeLiftPlanSpec((0, 0, 3), ps.AXIS_LPS, 2, 2, "crestal", ridge=probe())
    res = simulate_sinus_lift(bone, sinus, vol, spec, error_budget_mm=0.2)
    assert "thiếu vỏ" in res.note and "ESTIMATED" in res.note
    assert res.rbh_status == "UNKNOWN" and res.rbh_after_budget_mm is None
    assert res.rbh_lower_bound_mm is res.rbh_lower_bound_after_budget_mm is None
    assert res.residual_bone_height_mm is res.sinus_floor_lower_bound_point_lps is None
    assert res.residual_bone_height_display_mm == pytest.approx(ps.GT_RBH_MM, abs=vol.spacing[2])
    vol.data[bone.data] = 170
    capped = simulate_sinus_lift(bone, sinus, vol, spec, error_budget_mm=0.2)
    # The first voxel cell straddles the bone boundary. High GV cannot
    # certify a mixed cell or change the K11h mask decision.
    assert "thiếu vỏ" not in capped.note
    assert capped.rbh_status == "UNKNOWN" and capped.rbh_lower_bound_mm is None
    assert "ô hỗn hợp" in capped.rbh_unknown_reason
    assert capped.planned_volume_mm3 == res.planned_volume_mm3
    sinus.data[-1, 0, 0] = True
    with pytest.raises(SinusLiftError, match="chạm biên ảnh CBCT"):
        simulate_sinus_lift(bone, sinus, vol, spec, error_budget_mm=0.2)


def library(tmp_path, system="fixture", **edits):
    row = dict(D_top=4.5, D_base=3, L=10, Offset=9, Ring_OD=7, Ring_ID=5, Ring_H=3)
    sizes = {"4.5/10": dict(row, **edits), "4.4/11": dict(row, D_top=4.4, L=11)}
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(dict(Brand="SYNTHETIC", System=system, Sizes=sizes)),
                    encoding="utf-8")
    return path


META = dict(component="implant", units="mm", offset_reference="fixture origin",
            source_license="synthetic unit test")


def test_fsp_retains_taper_and_ring_and_separates_pins(tmp_path):
    item, _ = load_fsp_catalog(library(tmp_path), **META)
    other, _ = load_fsp_catalog(library(tmp_path, "other"), **META)
    pin, _ = load_fsp_catalog(library(tmp_path), **dict(META, component="fixation_pin"))
    assert len({item.ref, other.ref, pin.ref}) == 3
    assert (item.d_top_mm, item.d_base_mm, item.length_mm, item.offset_mm) == (4.5, 3, 10, 9)
    assert item.offset_reference == "fixture origin"
    assert (item.ring.outer_diameter_mm, item.ring.inner_diameter_mm, item.ring.height_mm) == (7, 5, 3)
    assert item.to_catalog_item(kind="fixture", platform="fixture").diameter_mm == 4.5
    with pytest.raises(CatalogError):
        pin.to_catalog_item(kind="fixture", platform="fixture")


@pytest.mark.parametrize("edits", [dict(Ring_OD=5), dict(Ring_H=False), dict(D_base=0),
                                   dict(L=11), dict(Offset=None), dict(D_top=float("inf"))])
def test_fsp_bad_geometry(tmp_path, edits):
    with pytest.raises(CatalogError):
        load_fsp_catalog(library(tmp_path, **edits), **META)


def test_fsp_bad_metadata_and_duplicate_keys(tmp_path):
    path = library(tmp_path)
    for key in ("offset_reference", "source_license", "units", "component"):
        with pytest.raises(CatalogError):
            load_fsp_catalog(path, **dict(META, **{key: ""}))
    raw = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(raw, component="fixation_pin")), encoding="utf-8")
    with pytest.raises(CatalogError):
        load_fsp_catalog(path, **META)
    path.write_text('{"Sizes":{"4/10":{}, "4/10":{}}}', encoding="utf-8")
    with pytest.raises(CatalogError, match="Trùng"):
        load_fsp_catalog(path, **META)


def test_a12_ranking_benchmark(tmp_path):
    items = load_fsp_catalog(library(tmp_path), **META)
    options = dict(rel_tol_d=0.2, rel_tol_l=0.2, allow_wider=True, allow_longer=True)
    ranks = compare_catalog_rankings(iter(items), 4, 10, **options)
    assert [m.score for m in ranks.bsr] == pytest.approx([0.125, hypot(0.1, 0.1)])
    assert [m.score for m in ranks.max_score] == pytest.approx([0.5, 0.625])
    assert not ranks.same_first and ranks.bsr[0].ref == items[0].ref
    ranks = compare_catalog_rankings(items, 4.5, 10, **options)
    assert ranks.same_first and ranks.bsr[0].score == 0
    with pytest.raises(CatalogSelectError):
        compare_catalog_rankings(items, 4, 10, **dict(options, allow_wider=False))

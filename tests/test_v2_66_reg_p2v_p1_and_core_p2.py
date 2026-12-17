"""V2-66: reg_p2v observability on voxelized solids (P1-1), guide_pipeline occlusal_axis degenerate
eigen-gap (Opus55 #64), Slicer pano preview window (Opus55 #63) and core safety P2 cluster.

100% SYNTHETIC. Thresholds exercised here are numerical screens, not clinical limits.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[1]
_EXT = _ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import decision, guide_pipeline as gp, guide_window as gw, nav_export as N, reg_p2v  # noqa: E402
from ivn import xnav_case_export as X  # noqa: E402
from ivn.decision import model as decision_model  # noqa: E402
from ivn.reg import RegistrationError  # noqa: E402

# ----------------------------------------------------------------------------- reg_p2v P1-1

_N, _SP = 72, 0.5
_ORG = np.array([-18., -18., -18.])
_AFF = np.diag([_SP, _SP, _SP, 1.])
_AFF[:3, 3] = _ORG
_K, _J, _I = np.meshgrid(np.arange(_N), np.arange(_N), np.arange(_N), indexing="ij")
_X, _Y, _Z = (_ORG[0] + _SP * _I, _ORG[1] + _SP * _J, _ORG[2] + _SP * _K)


def _ellipsoid(x, y, z, a=12., b=8., c=5.):
    return np.sqrt((x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2) - 1.0


def _bump(x, y, z):
    return np.sqrt((x - 9) ** 2 + (y - 5) ** 2 + (z - 3) ** 2) - 3.5


SOLIDS = {
    "asymmetric": lambda x, y, z: np.minimum(_ellipsoid(x, y, z), _bump(x, y, z)),
    "sphere": lambda x, y, z: np.sqrt(x ** 2 + y ** 2 + z ** 2) - 10.,
    "cylinder": lambda x, y, z: np.maximum(np.sqrt(x ** 2 + y ** 2) - 7., np.abs(z) - 13.),
}


def _voxelized(sdf):
    """Binary solid blurred with a Gaussian sigma=1 voxel: a lattice approximation, not an analytic field."""
    return gaussian_filter((sdf(_X, _Y, _Z) < 0).astype(np.float64) * 1000., 1.0)


def _surface_points(sdf, rng, n=2500):
    d = rng.normal(size=(n * 3, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    lo, hi = np.zeros(len(d)), np.full(len(d), 16.)
    for _ in range(40):
        mid = (lo + hi) / 2
        p = d * mid[:, None]
        inside = sdf(p[:, 0], p[:, 1], p[:, 2]) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    p = d * lo[:, None]
    return p[np.abs(sdf(p[:, 0], p[:, 1], p[:, 2])) < 1e-3][:n]


def _register(name, seed=11):
    rng = np.random.default_rng(seed)
    sdf = SOLIDS[name]
    volume = _voxelized(sdf)
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_rotvec(np.radians([3, -4, 5])).as_matrix()
    truth[:3, 3] = [1.2, -0.8, 0.9]
    inv = np.linalg.inv(truth)
    ios = _surface_points(sdf, rng) @ inv[:3, :3].T + inv[:3, 3] + rng.normal(size=(1, 3)) * 0
    ios = ios + rng.normal(size=ios.shape) * 0.03
    init = np.eye(4)
    init[:3, :3] = Rotation.from_rotvec(np.radians([1, 1, -1])).as_matrix() @ truth[:3, :3]
    init[:3, 3] = truth[:3, 3] + [0.5, 0.3, -0.4]
    return reg_p2v.register_points_to_volume(ios, volume, _AFF, init, iso_value=500.), truth


def test_voxelized_asymmetric_solid_is_observable_and_recovers_pose():
    result, truth = _register("asymmetric")
    delta = np.linalg.inv(truth) @ result.T_lps_from_ios
    assert np.degrees(np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec())) < 0.5
    assert np.linalg.norm(delta[:3, 3]) < 0.05


@pytest.mark.parametrize("name", ["sphere", "cylinder"])
def test_voxelized_symmetric_solids_raise_unobservable(name):
    with pytest.raises(RegistrationError, match="Unobservable"):
        _register(name)


def test_observability_screen_separates_solids_with_margin():
    """The calibrated ratio must sit well between the symmetric (<=0.03) and asymmetric (>=0.2) solids."""
    ratios = {}
    original = reg_p2v._DistanceField.check_observability

    def spy(self, points, normals):
        try:
            return original(self, points, normals)
        finally:
            ratios[spy.name] = self.last_observability_ratio

    reg_p2v._DistanceField.check_observability = spy
    try:
        for name in SOLIDS:
            spy.name = name
            try:
                _register(name)
            except RegistrationError:
                pass
    finally:
        reg_p2v._DistanceField.check_observability = original
    assert ratios["asymmetric"] > 2.0 * reg_p2v._OBS_MIN_SV_RATIO
    assert ratios["sphere"] < 0.5 * reg_p2v._OBS_MIN_SV_RATIO
    assert ratios["cylinder"] < 0.5 * reg_p2v._OBS_MIN_SV_RATIO


# ----------------------------------------------------------------------------- guide_pipeline #64


def _box(tilt_deg, seed=0, n=3000, dims=(25., 8., 8.)):
    rng = np.random.default_rng(seed)
    p = np.column_stack([rng.uniform(-d / 2, d / 2, n) for d in dims])
    p[:, 2] += dims[2] / 2
    t = math.radians(tilt_deg)
    rot = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    return p @ rot.T, rot @ np.array([0., 0., 1.])


@pytest.mark.parametrize("tilt", [0, 15, 25, 30])
@pytest.mark.parametrize("reference", [None, (0, 0, 1), (0.0, 0.0, 1.0)])
def test_square_prism_has_no_unique_occlusal_axis_even_with_default_pole(tilt, reference):
    """25x8x8 mm: w0 ~ w1, so in-plane rotation of the eigenvector is arbitrary and must not be accepted."""
    points, _ = _box(tilt)
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(points, "lower", reference_up_lps=reference)


def test_square_prism_rejected_across_seeds_while_long_anisotropic_hemi_arch_passes():
    for seed in range(20):
        pts, _ = _box(15, seed=seed, dims=(25., 8., 8.))
        with pytest.raises(gp.GuidePipelineError):
            gp.occlusal_axis(pts, "lower", reference_up_lps=(0, 0, 1))
    # Long hemi-arch aspect (52x12x9 mm): large w[2] must not mask real w[1]-vs-w[0] separation.
    pts_long, truth = _box(8, seed=7, dims=(52., 12., 9.))
    axis = gp.occlusal_axis(pts_long, "lower", reference_up_lps=(0, 0, 1))
    assert math.degrees(math.acos(min(1.0, float(abs(axis @ truth))))) < 2.0


@pytest.mark.parametrize("tilt", [0, 10])
def test_anisotropic_block_still_follows_reference_axis(tilt):
    points, truth = _box(tilt, dims=(30., 12., 5.))
    axis = gp.occlusal_axis(points, "lower", reference_up_lps=(0, 0, 1))
    assert math.degrees(math.acos(min(1.0, float(abs(axis @ truth))))) < 1.0
    assert axis @ np.array([0., 0., 1.]) > 0


# ----------------------------------------------------------------------------- pano preview #63


def _preview_volume(z0=-20.0, nz=140):
    from ivn.geom.dicom_io import Volume
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    aff[2, 3] = z0
    data = np.zeros((nz, 160, 160), np.float32)
    return Volume(data=data, affine=aff, spacing=(0.5, 0.5, 0.5), series_uid="v66"), aff


def _arch(z):
    th = np.linspace(0.15 * math.pi, 0.85 * math.pi, 7)
    return np.stack([40 - 25 * np.cos(th), 45 - 25 * np.sin(th), np.full(7, float(z))], 1)


@pytest.mark.parametrize("z", [-12.0, -5.0, 0.0, 3.0, 10.0, 25.0, 40.0])
def test_preview_window_is_expressed_relative_to_the_arch_height(z):
    from ImplantVNLib.logic.pano_step import _preview_config
    volume, aff = _preview_volume()
    vmin, vmax = aff[2, 3], aff[2, 3] + 0.5 * (volume.data.shape[0] - 1)
    cfg = _preview_config(volume, _arch(z), 10.0)
    assert cfg.z_min_mm <= 0.0 <= cfg.z_max_mm and cfg.z_min_mm < cfg.z_max_mm
    assert z + cfg.z_min_mm == pytest.approx(max(z - 24.0, vmin), abs=1e-9)
    assert z + cfg.z_max_mm == pytest.approx(min(z + 24.0, vmax), abs=1e-9)


@pytest.mark.parametrize("z", [-8.0, 10.0, 30.0])
def test_preview_render_marker_plane_has_zero_vertical_offset(z):
    from ivn import pano
    from ImplantVNLib.logic.pano_step import _preview_config
    volume, aff = _preview_volume()
    zz = aff[2, 3] + np.arange(volume.data.shape[0]) * 0.5
    volume.data[np.abs(zz - z) <= 0.26] = 1000.0
    pts = _arch(z)
    cfg = _preview_config(volume, pts, 10.0)
    arch = pano.fit_arch_curve(pts, config=cfg, arch_jaw="upper", volume=volume)
    image = np.asarray(pano.render_panoramic(volume, arch, config=cfg).image)
    rows = np.flatnonzero(np.nanmax(image, axis=1) > 500)
    assert len(rows)
    vmin, vmax = aff[2, 3], aff[2, 3] + 0.5 * (volume.data.shape[0] - 1)
    top = min(z + 24.0, vmax)
    expected = (top - z) / 0.4
    assert abs(float(rows.mean()) - expected) <= 1.5


def test_preview_window_rejects_arch_outside_volume():
    from ImplantVNLib.logic.pano_step import PanoStepError, _preview_config
    volume, _ = _preview_volume()
    with pytest.raises(PanoStepError):
        _preview_config(volume, _arch(500.0), 10.0)


# ----------------------------------------------------------------------------- nav export P2 cluster


def test_xnav_preset_rejects_bool_and_string_positions(tmp_path):
    def write(value):
        path = tmp_path / "preset.json"
        path.write_text(json.dumps({
            "preset_id": "nav_export_research", "preset_source": "ivn_assumption", "requires_doctor_confirmation": True,
            "values": {"xnav.image_position_mm": {"value": value, "source": "synthetic"}}}), encoding="utf-8")
        return path

    assert X.load_xnav_image_position(write([1.0, 2.0, 3.0]))[0] == (1.0, 2.0, 3.0)
    for bad in ([True, 0, 0], ["1", "2", "3"], [1, 2, None], [1, 2, 3, 4], "123", {"0": 1, "1": 2, "2": 3}):
        with pytest.raises(N.NavExportError):
            X.load_xnav_image_position(write(bad))


def test_xnav_roundtrip_rejects_bool_identifier_on_fdi_18():
    """FDI 18 maps to Universal 1, where Python True == 1 must still be rejected."""
    p, a = (10.0, 20.0, 30.0), (10.0, 20.0, 40.0)
    im = N.make_implant(id="i18", fdi=18, platform_lps=p, apex_lps=a, diameter_mm=4.0, length_mm=10.0)
    plan = N.make_plan(N.make_image(volume_sha256="0" * 64), [im], source="v2-66 synthetic")
    xnav = N.xnav_export_dict(plan, image_position=(0, 0, 0))
    assert xnav["implants"][0]["identifier"] == 1
    xnav["implants"][0]["identifier"] = True
    with pytest.raises(N.NavExportError):
        N.xnav_roundtrip_report(plan, xnav, image_position=(0, 0, 0))


def test_validate_se3_rejects_bool_and_wraps_frame_errors():
    with pytest.raises(N.NavExportError):
        N.validate_se3(np.eye(4, dtype=bool))
    with pytest.raises(N.NavExportError):
        N.validate_se3([[True, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    with pytest.raises(N.NavExportError):
        N.validate_se3(np.eye(4).tolist()[:3] + [["1", 0, 0, 1]])
    a = np.eye(4)
    a[3, 0] = 1e-12  # passes the 1e-9 SE(3) screen but not the exact inverse_rigid row check
    plan = _plan()
    nav = N.navident_research_dict(plan)
    nav["inverse_volume_transform_4x4"] = a.tolist()
    xnav = N.xnav_export_dict(plan, image_position=(0, 0, 0))
    with pytest.raises(N.NavExportError):
        N.xnav_roundtrip_report(plan, xnav, nav, image_position=(0, 0, 0))
    overflow = np.eye(4).astype(object)
    overflow[0, 0] = 10 ** 400  # int outside float64
    with pytest.raises(N.NavExportError):
        N.validate_se3(overflow)
    with pytest.raises(N.NavExportError):
        N.dicom_geometry_from_affine(overflow)


def _plan():
    p, a = (10.0, 20.0, 30.0), (10.0, 20.0, 40.0)
    im = N.make_implant(id="i1", fdi=36, platform_lps=p, apex_lps=a, diameter_mm=4.0, length_mm=10.0)
    img = N.make_image(volume_sha256="0" * 64)
    return N.make_plan(img, [im], source="v2-66 synthetic")


def test_verify_xnav_package_rejects_duplicate_json_keys(tmp_path):
    plan = _plan()
    vol = np.zeros((4, 5, 6), np.float32)
    paths = X.export_xnav_research(tmp_path, case_id="c", site_fdi=36, volume=vol, implant_id="i1",
                                   platform_lps=[10.0, 20.0, 30.0], axis_lps=[0, 0, 1], diameter_mm=4.0, length_mm=10.0)
    assert X.verify_xnav_research_package(tmp_path)["passed"] is True
    text = paths[X.XNAV_JSON_NAME].read_text(encoding="utf-8")
    paths[X.XNAV_JSON_NAME].write_text(text.replace('{', '{"approval": "approved", ', 1), encoding="utf-8")
    with pytest.raises(N.NavExportError):
        X.verify_xnav_research_package(tmp_path)
    paths[X.XNAV_JSON_NAME].write_text("[]", encoding="utf-8")
    with pytest.raises(N.NavExportError):
        X.verify_xnav_research_package(tmp_path)
    del plan


def test_export_rejects_bool_inputs(tmp_path):
    vol = np.zeros((4, 5, 6), np.float32)
    kwargs = dict(case_id="c", site_fdi=36, volume=vol, implant_id="i1", platform_lps=[10.0, 20.0, 30.0],
                  axis_lps=[0, 0, 1], diameter_mm=4.0, length_mm=10.0)
    with pytest.raises(N.NavExportError):
        X.export_xnav_research(tmp_path / "a", **{**kwargs, "platform_lps": [True, 20.0, 30.0]})
    with pytest.raises(N.NavExportError):
        X.export_xnav_research(tmp_path / "b", **{**kwargs, "length_mm": True})
    with pytest.raises(N.NavExportError):
        X.export_xnav_research(tmp_path / "c", **{**kwargs, "image_affine_lps": np.eye(4, dtype=bool)})
    with pytest.raises(N.NavExportError):
        X.export_xnav_research(tmp_path / "d", **{**kwargs, "site_fdi": "36"})
    with pytest.raises(N.NavExportError):
        X.export_xnav_research(tmp_path / "e", **{**kwargs, "volume": np.zeros((4, 5), np.float32), "image_affine_lps": np.eye(4)})


def test_affine_from_dicom_geometry_reorthonormalizes_rounded_iop():
    rot = Rotation.from_euler("xyz", [3.1, -2.2, 41.0], degrees=True).as_matrix()
    geom = {"image_position_patient_mm": [1.0, 2.0, 3.0],
            "image_orientation_patient": [round(float(v), 4) for v in np.concatenate([rot[:, 0], rot[:, 1]])],
            "pixel_spacing_mm": [0.3, 0.4], "slice_spacing_mm": 0.5}
    m = N.affine_from_dicom_geometry(geom)
    d = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
    np.testing.assert_allclose(d.T @ d, np.eye(3), atol=1e-14, rtol=0)
    assert abs(np.linalg.det(d) - 1.0) < 1e-14
    geom["image_orientation_patient"][0] += 5e-4
    with pytest.raises(N.NavExportError):
        N.affine_from_dicom_geometry(geom)


# ----------------------------------------------------------------------------- decision / guide_window P2


@pytest.mark.parametrize("who", [
    "Codex7", "codex7b", "CoDeX", "CLaUdE", "GeMiNi", "aI", "my_cOdEx2", "BácSĩCodex2",
    "ＡＩ", "c\u200blaude", "Chat\u200dGPT", "claudeOpus", "neon3", "ＳＹＳＴＥＭ", "Sub\u2010Agent",
    "A\u0130", "", "  ", None, 3, "Auto\u00a0Bot", "dr.claudette+codex2", "automated",
])
def test_decision_is_ai_matches_review_normalisation(who):
    from ivn import review
    assert decision_model._is_ai(who) is True
    assert review.is_ai_actor(who) is True


@pytest.mark.parametrize("who", ["Nguyễn Văn An", "Dr. Huy", "Lê Thị Hoa", "BS Trần Minh", "Dr. Claudette", "dr.claudette"])
def test_decision_is_ai_keeps_human_names(who):
    from ivn import review
    assert decision_model._is_ai(who) is False
    assert review.is_ai_actor(who) is False


def test_clip_aperture_z_tolerates_one_ulp_past_the_plane():
    depth = 3.0
    tri = np.array([[[0., 0., depth + 1e-13], [1., 0., depth], [0., 1., -depth - 1e-13]]])
    out = gw._clip_aperture_z(tri, depth)
    assert out.shape == (1, 3, 3)
    np.testing.assert_array_equal(out[0], tri[0])
    far = np.array([[[0., 0., depth + 1e-6], [1., 0., depth + 1e-6], [0., 1., depth + 1e-6]]])
    assert gw._clip_aperture_z(far, depth).shape[0] == 0


def _curve(**change):
    b = np.array([[x, 5.0, 0.0] for x in range(0, 40, 5)], float)
    l = b * [1, 0, 1] + [0, -5.0, 0]
    base = dict(fdi=[14, 15, 16, 17, 18, 18, 18, 18], buccal_lps=b, lingual_lps=l, site_fdi=16, mesial_teeth=1,
                distal_teeth=1, buccal_margin_mm=1.0, lingual_margin_mm=1.0, smoothing=0.0)
    base.update(change)
    return gw.GingivalCurve(**base)


@pytest.mark.parametrize("direction", [[1e308, 1e308, 1e308], ["a", "b", "c"], [[1, 2], [3]], None, "xyz"])
def test_suggest_guide_curve_wraps_numeric_errors(direction):
    with pytest.raises(gw.GuideWindowError):
        gw.suggest_guide_curve(_curve(), insertion_direction=direction)


def test_suggest_guide_curve_wraps_overflowing_landmarks():
    huge = np.full((8, 3), 1e308)
    with pytest.raises(gw.GuideWindowError):
        gw.suggest_guide_curve(_curve(buccal_lps=huge, lingual_lps=-huge), insertion_direction=[0, 0, 1])

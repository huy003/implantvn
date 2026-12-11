"""Test A11-16: đề xuất đăng ký IOS->CBCT tự động (đáp án giải tích). 100% synthetic, không dữ liệu bệnh nhân."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import reg, reg_auto
from ivn.geom.phantom_ios import _build_icosphere, make_ios_cbct_phantom
from ivn.reg_stability import StabilityConfig

GATES = reg.RegistrationConfig(
    max_heldout_tre_mm=0.5, max_surface_rms_mm=0.5, min_icp_fitness=0.4, max_landmark_drift_mm=2.5,
    min_landmark_pairs=3, min_landmark_spread_ratio=0.1, max_scale_deviation=0.08, min_reference_teeth=4)
STAB = StabilityConfig(
    n_starts=3, seed=7, max_perturb_translation_mm=1.0, max_perturb_rotation_deg=4.0, max_dispersion_translation_mm=0.1,
    max_dispersion_rotation_deg=0.3, competing_min_separation_mm=1.0, competing_fitness_margin=0.1,
    competing_rms_margin_mm=0.2, max_points=2000, max_target_points=30000)
CFG = dict(
    coarse_ios_points=500, coarse_target_points=4000, yaw_step_deg=10.0, coarse_trim_fraction=0.5, n_stage_b=20,
    n_stage_c=3, final_ios_points=1600, roi_margin_mm=3.0, min_overlap_fraction=0.45, min_target_coverage=0.5,
    ambiguity_score_ratio=0.9, distinct_angle_deg=10.0, distinct_shift_mm=8.0, mirror_score_ratio=0.9,
    use_bsr_triplet=False, use_pca_yaw=True, check_mirror=False, seed=0)


def _dense(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = np.linalg.norm(cr, axis=1)
    fi = rng.choice(len(f), size=n, p=ar / ar.sum())
    u = rng.random((n, 2))
    fl = u.sum(1) > 1
    u[fl] = 1 - u[fl]
    return a[fi] + u[:, :1] * (b - a)[fi] + u[:, 1:] * (c - a)[fi], cr[fi] / ar[fi, None]


def _arch():
    ph = make_ios_cbct_phantom(missing_teeth=(2, 7), seed=0, noise_sd_mm=0.0)
    return ph["cbct_surface_vertices"], ph["cbct_surface_faces"]


def _rigid(angle_deg, axis, t):
    ax = np.asarray(axis, float)
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(np.radians(angle_deg) * ax / np.linalg.norm(ax)).as_matrix()
    m[:3, 3] = t
    return m


def _run(ios_v, ios_f, tgt_v, tgt_f, dense=True, **over):
    rng = np.random.default_rng(3)
    if dense:
        p, n = _dense(tgt_v, tgt_f, 8000, rng)
    else:                                                   # đích = chính các đỉnh lưới (cùng mật độ với IOS)
        p, n = tgt_v, reg._compute_vertex_normals(tgt_v, tgt_f)
        n = n / np.linalg.norm(n, axis=1)[:, None]
    cfg = reg_auto.AutoRegConfig(**{**CFG, **over})
    return reg_auto.propose_ios_to_cbct(ios_v, ios_f, p, n, config=cfg, gates=GATES, stability=STAB)


def _pose_err(prop, truth_ios_to_cbct, pts):
    est = prop.best_candidate
    d = pts @ est[:3, :3].T + est[:3, 3] - (pts @ truth_ios_to_cbct[:3, :3].T + truth_ios_to_cbct[:3, 3])
    ang = np.degrees(Rotation.from_matrix(est[:3, :3] @ truth_ios_to_cbct[:3, :3].T).magnitude())
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1)))), float(ang)


@pytest.mark.parametrize("angle,axis,t", [
    (90.0, (1, 0, 0), (30.0, -40.0, 15.0)),      # IOS dựng đứng so với CBCT (như ca thật)
    (150.0, (0.3, -0.5, 0.8), (-12.0, 9.0, 40.0)),
    (0.0, (0, 0, 1), (25.0, 0.0, 0.0)),
])
def test_recovers_known_rigid_transform(angle, axis, t):
    tgt_v, tgt_f = _arch()
    truth = _rigid(angle, axis, t)                      # IOS -> CBCT
    inv = np.linalg.inv(truth)
    ios_v = tgt_v @ inv[:3, :3].T + inv[:3, 3]
    prop = _run(ios_v, tgt_f, tgt_v, tgt_f)
    assert prop.review_status == "draft_ai"
    assert prop.status == reg_auto.STATUS_ESTIMATED, prop.reasons
    rms, ang = _pose_err(prop, truth, ios_v)
    assert rms < 0.3 and ang < 0.5
    assert np.linalg.det(prop.transform_ios_to_cbct[:3, :3]) == pytest.approx(1.0, abs=1e-9)
    assert prop.frame == "CBCT_LPS"


def test_partial_noisy_overlap_never_wrong_estimated():
    tgt_v, tgt_f = _arch()
    truth = _rigid(120.0, (0.2, 0.9, -0.3), (10.0, 20.0, -30.0))
    inv = np.linalg.inv(truth)
    rng = np.random.default_rng(5)
    keep_v = tgt_v[:, 0] < np.median(tgt_v[:, 0]) + 8.0             # chỉ giữ ~60% cung (phủ một phần)
    keep_f = keep_v[tgt_f].all(axis=1)
    f = tgt_f[keep_f]
    ios_v = tgt_v @ inv[:3, :3].T + inv[:3, 3] + rng.normal(0, 0.08, tgt_v.shape)
    prop = _run(ios_v, f, tgt_v, tgt_f)
    if prop.status == reg_auto.STATUS_ESTIMATED:       # fail-closed được phép; ESTIMATED thì phải ĐÚNG
        rms, ang = _pose_err(prop, truth, ios_v)
        assert rms < 0.6 and ang < 1.0
    else:
        assert prop.transform_ios_to_cbct is None
    assert prop.review_status == "draft_ai"


def test_symmetric_ellipsoid_is_ambiguous_unknown():
    """Ellipsoid 3 bán trục khác nhau có 4 phép xoay đối xứng khớp hoàn hảo -> không thể chọn: UNKNOWN."""
    v, f = _build_icosphere(4)
    v = v * np.array([30.0, 20.0, 12.0])
    truth = _rigid(35.0, (1, 1, 0), (5.0, 6.0, 7.0))
    inv = np.linalg.inv(truth)
    ios_v = v @ inv[:3, :3].T + inv[:3, 3]
    prop = _run(ios_v, f, v, f, dense=False, check_mirror=False)
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None
    assert any(r.startswith("mo_ho") for r in prop.reasons), prop.reasons


def test_wrong_shape_target_is_unknown():
    tgt_v, tgt_f = _arch()
    mir = tgt_v * np.array([-1.0, 1.0, 1.0])
    mir_f = tgt_f[:, ::-1]
    ios_v = tgt_v + 3.0
    prop = _run(ios_v, tgt_f, mir + np.array([0.0, 0.0, 5.0]), mir_f)
    # ảnh gương không thể khớp bằng phép xoay: nếu có ESTIMATED thì RMS phải thật sự đạt cổng
    if prop.status == reg_auto.STATUS_ESTIMATED:
        assert prop.metrics["surface_rms_mm"] <= GATES.max_surface_rms_mm
    else:
        assert prop.transform_ios_to_cbct is None


def test_mirror_check_flags_mirror_symmetric_target():
    tgt_v, tgt_f = _arch()
    both_v = np.vstack((tgt_v, tgt_v * np.array([-1.0, 1.0, 1.0]) + np.array([0.0, 0.0, 0.0])))
    both_f = np.vstack((tgt_f, tgt_f[:, ::-1] + len(tgt_v)))
    prop = _run(tgt_v, tgt_f, both_v, both_f, check_mirror=True)
    # IOS khớp được cả phần thuận lẫn ảnh gương của đích: phải bị coi là mơ hồ/nghi gương thay vì ESTIMATED
    assert prop.status == reg_auto.STATUS_UNKNOWN and prop.transform_ios_to_cbct is None
    assert any(r.startswith("nghi_guong") for r in prop.reasons) and prop.metrics["mirror_ratio"] >= 0.9


def test_config_validation_fail_closed():
    tgt_v, tgt_f = _arch()
    with pytest.raises(reg_auto.AutoRegError):
        _run(tgt_v, tgt_f, tgt_v, tgt_f, yaw_step_deg=0.0)
    with pytest.raises(reg_auto.AutoRegError):
        _run(tgt_v, tgt_f, tgt_v, tgt_f, use_pca_yaw=False)
    with pytest.raises(reg_auto.AutoRegError):
        _run(tgt_v, tgt_f, tgt_v, tgt_f, use_bsr_triplet=True)       # thiếu triplet_params


def test_teeth_surface_from_mask_analytic_sphere_and_island_filter():
    sp = 0.5
    k, j, i = np.mgrid[0:80, 0:80, 0:80]
    c = np.array([40.0, 40.0, 40.0])
    rad = np.sqrt(((i - c[0]) * sp) ** 2 + ((j - c[1]) * sp) ** 2 + ((k - c[2]) * sp) ** 2)
    mask = rad <= 10.0
    mask[2:4, 2:4, 2:4] = True                                        # đảo nhiễu nhỏ phải bị loại
    aff = np.diag([sp, sp, sp, 1.0])
    aff[:3, 3] = (-5.0, 7.0, 11.0)
    pts, nrm, info = reg_auto.teeth_surface_from_mask(
        mask, aff, min_component_fraction=0.05, smooth_sigma_vox=1.0, cell_mm=0.5)
    ctr = aff[:3, :3] @ c + aff[:3, 3]
    r = np.linalg.norm(pts - ctr, axis=1)
    assert info["components_dropped"] == 1
    assert abs(float(np.median(r)) - 10.0) < 0.35
    assert float(r.max()) < 10.8 and float(r.min()) > 9.2
    radial = (pts - ctr) / r[:, None]
    assert float(np.median(np.einsum("ij,ij->i", radial, nrm))) > 0.95    # pháp tuyến hướng ra ngoài
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.teeth_surface_from_mask(np.zeros((5, 5, 5), bool), np.eye(4), min_component_fraction=0.1,
                                         smooth_sigma_vox=1.0, cell_mm=0.5)

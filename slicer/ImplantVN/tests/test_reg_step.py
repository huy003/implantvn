"""Unit tests for registration, using only synthetic landmarks, meshes and volumes."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic import reg_step as step  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import reg_panel  # noqa: E402
from ivn import frames, reg  # noqa: E402
from ivn.geom.phantom_ios import make_ios_cbct_phantom  # noqa: E402


@pytest.fixture(scope="module")
def preset():
    return step.load_registration_preset()


@pytest.fixture(scope="module")
def phantom():
    return make_ios_cbct_phantom(
        noise_sd_mm=0.0, missing_teeth=(2, 7), rotation_deg=(0.0, 0.0, 90.0),
        translation_mm=(3.0, -5.0, 7.0),
    )


def _evaluate(p, preset, **overrides):
    kwargs = dict(
        preset=preset, mode="landmark", reference_tooth_count=p["tooth_count"],
        eval_ios=p["eval_landmarks_ios"], eval_cbct=p["eval_landmarks_cbct"],
    )
    kwargs.update(overrides)
    return step.evaluate_registration(
        (p["ios_vertices"], p["ios_faces"]), (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        p["fit_landmarks_ios"], p["fit_landmarks_cbct"], **kwargs,
    )


def test_landmark_icp_known_rigid_transform(phantom, preset):
    qc = _evaluate(phantom, preset)
    expected = np.array([[0, -1, 0, 3], [1, 0, 0, -5], [0, 0, 1, 7], [0, 0, 0, 1]])
    pose = qc.registration.transform_ios_to_cbct
    frames.assert_rigid(pose)
    np.testing.assert_allclose(pose, expected, atol=1e-9)
    assert qc.registration.heldout_tre_mm == pytest.approx(0, abs=1e-9)
    assert qc.registration.surface_rms_mm == pytest.approx(0, abs=1e-9)
    assert qc.surface.rms_mm == pytest.approx(0, abs=1e-9)
    assert qc.requires_doctor_confirmation is True


def test_triplet_default_seed_is_used_by_icp(phantom, preset, monkeypatch):
    assert preset.default_mode == "triplet"
    before_icp = []
    run_icp = reg._run_dual_winding_icp

    def record_seed(*args, **kwargs):
        before_icp.append(kwargs["t_init"].copy())
        return run_icp(*args, **kwargs)

    monkeypatch.setattr(reg, "_run_dual_winding_icp", record_seed)
    expected = phantom["gt_transform_ios_to_cbct"]
    # Distinguish the seed even though the exact landmark solution also fits the phantom.
    candidate = expected.copy()
    candidate[:3, 3] += [0.1, 0.0, 0.0]
    monkeypatch.setattr(step.reg_init_triplet, "triplet_initial_pose",
                        lambda *a, **k: SimpleNamespace(ok=True, transform=candidate))
    qc = _evaluate(phantom, preset, mode=None)
    np.testing.assert_allclose(before_icp[0], candidate)
    np.testing.assert_allclose(qc.registration.transform_ios_to_cbct, expected, atol=1e-7)
    assert qc.registration.landmark_drift_mm == pytest.approx(0, abs=1e-7)


def test_bsr_triplet_full_path_recovers_phantom_pose(phantom, preset):
    qc = _evaluate(phantom, preset, mode=None)
    assert qc.status == "AWAITING_DOCTOR_CONFIRMATION"
    np.testing.assert_allclose(qc.registration.transform_ios_to_cbct,
                               phantom["gt_transform_ios_to_cbct"], atol=1e-8)


def test_crown_mode_reports_scope(phantom, preset):
    mask = np.ones(len(phantom["ios_vertices"]), dtype=bool)
    qc = _evaluate(phantom, preset, mode="crown", crown_vertex_mask=mask)
    assert qc.mode == "full_arch_equivalent"
    np.testing.assert_allclose(qc.registration.transform_ios_to_cbct, phantom["gt_transform_ios_to_cbct"], atol=1e-9)


def test_manual_six_dof_uses_fixed_lps_pivot_and_xyz_rotation_order():
    base = np.array([[0, -1, 0, 3], [1, 0, 0, -5], [0, 0, 1, 7], [0, 0, 0, 1]], dtype=float)
    points = np.array([[2, 3, 4], [0, 0, 0], [1, 2, 3]])
    # +90° X, +90° Y, +90° Z maps (x,y,z) to (z,y,-x), about pivot (2,3,5).
    manual = step.manual_transform(base, (4, -2, 3), (90, 90, 90), (2, 3, 5))
    np.testing.assert_allclose(frames.apply(manual, points), [[12, -5, 10], [8, -7, 7], [11, -6, 9]], atol=1e-12)


def test_manual_pose_rechecks_quality_without_applying_icp(phantom, preset):
    manual = step.manual_transform(phantom["gt_transform_ios_to_cbct"],
                                   (0.3, 0.4, 0), (0, 0, 0), (0, 0, 0))
    qc = _evaluate(phantom, preset, fixed_pose=manual)
    np.testing.assert_allclose(qc.registration.transform_ios_to_cbct, manual, atol=1e-12)
    assert qc.registration.heldout_tre_mm == pytest.approx(0.5, abs=1e-12)
    assert qc.fit_rms_mm == pytest.approx(0.5, abs=1e-12)
    assert qc.registration.landmark_drift_mm == pytest.approx(0.5, abs=1e-12)
    assert qc.registration.surface_rms_mm > 0
    assert qc.stability.n_starts == preset.stability.n_starts
    assert qc.registration.gate.metrics["icp_converged"] is None
    assert not qc.registration.gate.passed
    assert qc.user_edited and qc.requires_doctor_confirmation


@pytest.mark.parametrize("bad", [0.0, -1.0, 1.1, np.inf])
def test_manual_rejects_invalid_transform(bad):
    pose = np.eye(4)
    pose[0, 0] = bad
    with pytest.raises(frames.FrameError):
        step.manual_transform(pose, (0, 0, 0), (0, 0, 0), (0, 0, 0))


def test_manual_rejects_nonfinite_translation():
    pose = np.eye(4)
    pose[1, 3] = np.nan
    with pytest.raises(frames.FrameError):
        step.manual_transform(pose, (0, 0, 0), (0, 0, 0), (0, 0, 0))


@pytest.mark.parametrize("points", [
    [[0, 0, 0], [1, 0, 0]],
    [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 0]],
])
def test_fail_closed_before_registration_with_invalid_fit_landmarks(points, preset):
    with pytest.raises(reg.RegistrationError, match="Landmark khớp"):
        step.evaluate_registration(None, None, np.asarray(points), np.asarray(points), preset=preset)


def test_fail_closed_if_missing_mesh_or_volume(phantom, preset):
    with pytest.raises(reg.RegistrationError, match="Thiếu lưới"):
        step.evaluate_registration(None, None, phantom["fit_landmarks_ios"], phantom["fit_landmarks_cbct"], preset=preset)
    with pytest.raises(reg.RegistrationError, match="Thiếu volume"):
        step.volume_from_bundle(SimpleNamespace())


def test_no_heldout_landmarks_yields_missing_tre_and_blocked_review(phantom, preset):
    qc = _evaluate(phantom, preset, eval_ios=None, eval_cbct=None, reference_tooth_count=None)
    assert qc.registration.heldout_tre_mm is None
    assert "heldout_tre_mm" in qc.failed_checks
    assert qc.registration.gate.metrics["reference_tooth_count"] is None
    assert "reference_tooth_count" in qc.failed_checks
    session = ShellSession()
    session.load_real_bundle(SimpleNamespace(
        case_id="SYNTHETIC", site_fdi=46, pathway="mandible", is_real=True,
        locks={4: "legacy lock"}, meshes=[object()], volume_data=np.empty((3, 3, 3)),
    ))
    step.register_reg_step(session)
    from ImplantVNLib.logic import real_unlock as _ru  # A11-14: Bước 4 mở khi 10 ngưỡng đăng ký đã duyệt

    session._approved = _ru.ApprovedValues(values={k: 1.0 for k in _ru.STEP_KEYS[4]})
    assert session.step_lock_reason(4) is None
    session.registration_qc = qc
    assert session.approval_blocker(4)
    assert session.gate.graph.a["registration"].state == "draft_ai"


def test_failed_triplet_does_not_return_a_fallback_pose(phantom, preset, monkeypatch):
    monkeypatch.setattr(step.reg_init_triplet, "triplet_initial_pose",
                        lambda *a, **k: SimpleNamespace(ok=False, reason="mirror_competes"))
    with pytest.raises(reg.RegistrationError, match="mirror_competes"):
        _evaluate(phantom, preset, mode=None)


def test_offline_panel_hook_is_importable():
    assert callable(reg_panel.attach_reg_panel)


def test_vtk_cbct_surface_preserves_ijk_to_lps_affine():
    pytest.importorskip("vtk")
    k, j, i = np.indices((40, 40, 40))
    affine = np.array([[0, -0.4, 0, 10], [0.4, 0, 0, 30], [0, 0, 0.4, 50], [0, 0, 0, 1]])
    center = affine[:3, :3] @ [20, 20, 20] + affine[:3, 3]
    radius = 4.0
    mask = (i - 20)**2 + (j - 20)**2 + (k - 20)**2 <= (radius / 0.4)**2
    voxel_data = np.where(mask, 900.0, 100.0).astype(np.float32)
    volume = step.volume_from_bundle(SimpleNamespace(volume_data=voxel_data, volume_affine_lps=affine))
    points = center + radius * np.vstack([np.eye(3), -np.eye(3)])
    mesh = (points, np.array([[0, 1, 2], [3, 4, 5]]))
    vertices, faces = step.cbct_surface_from_volume(volume, mesh, points, points)
    assert faces.shape[1] == 3
    np.testing.assert_allclose(vertices.mean(axis=0), center, atol=1e-6)
    error = np.abs(np.linalg.norm(vertices - center, axis=1) - radius)
    assert error.max() <= 0.4
    probes = center + [[0, 0, 3.9], [0, 0, 5.2], [0, 0, 0]]
    projected = step.crown_mask_from_cbct(mask, volume, probes, np.eye(4), radius_mm=0.8)
    np.testing.assert_array_equal(projected, [True, False, True])


# --- A11-16: đề xuất đăng ký tự động từ mặt nạ răng AI (synthetic) ------------------------------------------

def _solid_arch_bundle(phantom, truth):
    from scipy.ndimage import binary_fill_holes

    rng = np.random.default_rng(0)
    v, f = phantom["cbct_surface_vertices"], phantom["cbct_surface_faces"]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    u = rng.random((len(f) * 12, 2))
    fl = u.sum(1) > 1
    u[fl] = 1 - u[fl]
    fi = np.repeat(np.arange(len(f)), 12)
    pts = a[fi] + u[:, :1] * (b - a)[fi] + u[:, 1:] * (c - a)[fi]
    lo = pts.min(axis=0) - 4.0
    sp = 0.5
    idx = np.floor((pts - lo) / sp).astype(int)
    shape = tuple(idx.max(axis=0)[::-1] + 6)
    mask = np.zeros(shape, bool)
    mask[idx[:, 2] + 2, idx[:, 1] + 2, idx[:, 0] + 2] = True
    from scipy.ndimage import binary_closing

    mask = binary_fill_holes(binary_closing(mask, iterations=2))
    affine = np.diag([sp, sp, sp, 1.0])
    affine[:3, 3] = lo - 2 * sp
    inv = np.linalg.inv(truth)
    ios_v = v @ inv[:3, :3].T + inv[:3, 3]
    mesh = SimpleNamespace(name="Mandibular_Jaw_Scan", vertices_lps=ios_v, faces=f)
    other = SimpleNamespace(name="Maxilla_Jaw_Scan", vertices_lps=ios_v, faces=f)
    return SimpleNamespace(pathway="mandible", masks={"lower_teeth": mask}, volume_affine_lps=affine,
                           meshes=[other, mesh]), ios_v


def test_auto_proposal_recovers_pose_from_teeth_mask(phantom, preset):
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_euler("xz", [90.0, 40.0], degrees=True).as_matrix()
    truth[:3, 3] = (12.0, -8.0, 20.0)
    bundle, ios_v = _solid_arch_bundle(phantom, truth)
    assert step.auto_mesh_index(bundle) == 1
    small = dict(preset.auto["config"], use_bsr_triplet=False, check_mirror=False, yaw_step_deg=10.0, n_stage_b=20,
                 coarse_target_points=4000, coarse_ios_points=500, final_ios_points=1600)
    p2 = step.RegistrationPreset(**{**preset.__dict__, "auto": {**preset.auto, "config": small}})
    prop = step.propose_auto_registration(bundle, 1, p2)
    assert prop.review_status == "draft_ai"
    assert prop.status == "ESTIMATED", prop.reasons
    pose = prop.transform_ios_to_cbct
    err = np.linalg.norm((ios_v @ pose[:3, :3].T + pose[:3, 3]) - (ios_v @ truth[:3, :3].T + truth[:3, 3]), axis=1)
    assert float(np.sqrt(np.mean(err ** 2))) < 0.6        # mặt nạ voxel 0,5 mm: sai số lượng tử hóa
    assert set(prop.seconds) >= {"teeth_surface", "coarse_pca_yaw", "icp_refine", "stability", "total"}


def test_auto_proposal_fails_closed_without_segmentation(preset):
    bundle = SimpleNamespace(pathway="mandible", masks={}, volume_affine_lps=np.eye(4), meshes=[])
    with pytest.raises(reg.RegistrationError):
        step.propose_auto_registration(bundle, 0, preset)
    two = SimpleNamespace(pathway="mandible", meshes=[SimpleNamespace(name="scan_a"), SimpleNamespace(name="scan_b")])
    assert step.auto_mesh_index(two) == -1            # không đoán hàm khi tên lưới không rõ

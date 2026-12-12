"""AUDIT-2728: probe độc lập cho A11-27 (vòng đời pose) và A11-28 (chốt an toàn). Dữ liệu synthetic.

``xfail(strict=True)`` = phát hiện còn mở trong docs/audit/AUDIT_A11_27_28.md. Khi sửa xong, gỡ marker.
Nhóm probe tự bỏ qua trên cây chưa merge nhánh tương ứng.
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "slicer" / "ImplantVN"))

from ivn import guide_pipeline, reg, sinus
from ivn.geom import geometry as geom
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import GeometryError, LabelMap

a27 = pytest.mark.skipif(not hasattr(guide_pipeline, "PreparedGuide"), reason="chưa có A11-27")
a28 = pytest.mark.skipif(not hasattr(reg, "landmark_enamel_support"), reason="chưa có A11-28")


# --------------------------------------------------------------------------- A11-28: FOV xoang/xương
def _slab():
    v = Volume(np.zeros((25, 25, 25), np.float32), np.eye(4), (1.0, 1.0, 1.0), "")
    bone = np.zeros(v.data.shape, bool)
    air = bone.copy()
    bone[5:12, 3:-3, 3:-3] = True
    air[12:19, 3:-3, 3:-3] = True
    return v, LabelMap(bone, v.affine), LabelMap(air, v.affine)


def _protrusion(v, bone, air):
    r = sinus.residual_bone_height(bone, air, v, site_lps=(12.0, 12.0, 3.0), axis_lps=(0, 0, 1),
                                   error_budget_mm=0.0)
    return sinus.implant_sinus_protrusion_mm(r, (12.0, 12.0, 3.0), (0, 0, 1), 12.0)


@a28
@pytest.mark.xfail(strict=True, reason="B1: mask xương hàm luôn chạm biên FOV (maxilla_skull ca thật), RBH bị tắt")
def test_bone_leaving_fov_away_from_site_keeps_height():
    v, bone, air = _slab()
    baseline = _protrusion(v, bone, air)
    assert baseline is not None and baseline > 0
    bone.data[5:12, 12, 0] = True  # xương hàm đi ra khỏi FOV, cách vị trí đo 12 mm
    assert _protrusion(v, bone, air) == pytest.approx(baseline)


@a28
def test_clipped_sinus_still_fails_closed_for_height():
    v, bone, air = _slab()
    air.data[-1, 12, 12] = True
    assert _protrusion(v, bone, air) is None
    with pytest.raises(GeometryError):
        geom.axial_height_to_structure(bone, air, v, geom.Implant((12, 12, 3), (12, 12, 7), 2.0),
                                       error_budget_mm=0, structure_name="sinus")


# --------------------------------------------------------------------------- A11-28: đứt ống
@a28
@pytest.mark.xfail(strict=True, raises=GeometryError, reason="A2: 3*0.1 > 0.3 do dấu phẩy động, từ chối đúng ngưỡng")
def test_canal_gap_exactly_at_limit_is_allowed():
    geom.CanalContinuity((1, 0, 0, 0, 1), 0.1, 2.0, 1, 5.0, 0.3).require_continuous()


@a28
def test_canal_gap_reversal_and_side_swap_invariant():
    sides = (1, 1, 0, -1, 0, 1, 1)
    base = geom.CanalContinuity(sides, 0.5, 1.0, 1, 12.0, 5.0)
    mirrored = replace(base, sides=tuple(-s for s in sides[::-1]), site_index=len(sides) - 2.0, site_side=-1)
    assert base.require_continuous() == mirrored.require_continuous() == pytest.approx(1.5)


@a28
@pytest.mark.xfail(strict=True, reason="A1: CanalContinuity chưa được đường chạy nào truyền vào")
def test_canal_continuity_is_wired_into_a_runtime_path():
    sources = [*(ROOT / "ivn").rglob("*.py"), *(ROOT / "slicer" / "ImplantVN" / "ImplantVNLib").rglob("*.py")]
    callers = [p.name for p in sources
               if p.name != "geometry.py" and "CanalContinuity(" in p.read_text(encoding="utf-8")]
    assert callers


# --------------------------------------------------------------------------- A11-28: SVD và mốc men
@a28
@pytest.mark.parametrize("points", [
    [(0, 0, 0), (10, 0, 0), (0, 7, 0)],
    [(-9, -4, 2), (10, -5, 2), (12, 6, 2), (-11, 5, 2)],
    [(0, 0, 0), (5, 0, 0), (10, 0, 0), (15, 0, 0)],
])
def test_reduced_svd_and_kabsch_on_degenerate_sets(points):
    src = np.asarray(points, float)
    centred = src - src.mean(0)
    full = np.linalg.svd(centred, full_matrices=True)[2]
    thin = np.linalg.svd(centred, full_matrices=False)[2]
    assert thin.shape == (3, 3)
    np.testing.assert_allclose(np.abs(full @ thin.T), np.eye(3), atol=1e-9)
    mirrored = src * [-1.0, 1.0, 1.0] + [3.0, -2.0, 1.0]
    assert np.linalg.det(reg._kabsch_se3(src, mirrored)[:3, :3]) == pytest.approx(1.0)


def _enamel_case(n_supported):
    from ivn.geom.phantom_ios import make_ios_cbct_phantom

    v = Volume(np.zeros((36, 64, 80), np.float32), np.diag([0.5, 0.5, 0.5, 1.0]), (0.5, 0.5, 0.5), "")
    ijk = [(10, 10, 8), (40, 10, 8), (10, 40, 8), (40, 40, 22)]
    for i, j, k in ijk[:n_supported]:
        v.data[k - 1:k + 2, j - 2:j + 3, i - 2:i + 3] = 900
    mesh = make_ios_cbct_phantom(seed=0)
    return v, v.index_to_lps(ijk), (mesh["cbct_surface_vertices"], mesh["cbct_surface_faces"])


@a28
@pytest.mark.parametrize("n_supported", [0, 1, 2])
def test_too_few_supported_landmarks_never_passes_or_crashes(n_supported):
    from tests.contracts.test_wp07_reg import SYNTH_REG_CONFIG

    v, points, (verts, faces) = _enamel_case(n_supported)
    try:
        result = reg.register_ios_to_cbct(verts, faces, (verts, faces), fit_landmarks_ios=points,
                                          fit_landmarks_cbct=points, config=SYNTH_REG_CONFIG,
                                          landmark_volume=v)
    except reg.RegistrationError:
        return
    assert not result.gate.passed and "landmark_pairs" in result.gate.failed_gates


@a28
@pytest.mark.xfail(strict=True, raises=reg.RegistrationError,
                   reason="A3: cổng tiền ICP nay ném 'không đủ mốc' thay vì trả QC_FAILED")
def test_low_tooth_count_reports_qc_failed_not_missing_landmarks():
    from ImplantVNLib.logic import reg_step
    from ivn.geom.phantom_ios import make_ios_cbct_phantom

    p = make_ios_cbct_phantom(noise_sd_mm=0, seed=4)
    qc = reg_step.evaluate_registration(
        (p["ios_vertices"], p["ios_faces"]), (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        p["fit_landmarks_ios"], p["fit_landmarks_cbct"], preset=reg_step.load_registration_preset(),
        reference_tooth_count=1,
    )
    assert qc.status == "QC_FAILED"


# --------------------------------------------------------------------------- A11-27
def _bundle(jaw):
    return NS(is_real=True, case_id=f"synthetic-{jaw}", case_key=f"real_{jaw}",
              site_fdi=46 if jaw == "lower" else 16, pathway="mandible" if jaw == "lower" else "maxilla",
              volume_data=np.zeros((21, 21, 21)), volume_affine_lps=np.eye(4), masks={})


def _session(mode="demo"):
    from ImplantVNLib.logic.shell_logic import ShellSession

    session = ShellSession(workflow_mode=mode)
    session.load_demo_bundle(_bundle("lower"))
    return session


@a27
def test_two_case_switches_while_worker_runs(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from ImplantVNLib.logic import prosthetic_step
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel

    session = _session()
    pose = EditPose((10, 10, 10), (0, 0, -1), 4, 6)
    matrix = NS(GetElement=lambda i, j: float(i == j))
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: matrix))
    model = Mock()
    model.GetID.return_value = "IOS"
    model.GetPolyData.return_value.GetMTime.return_value = 1
    model.GetParentTransformNode.return_value.GetMatrixTransformToWorld.return_value = True
    publish = Mock()
    monkeypatch.setattr(prosthetic_step, "publish_mesh", publish)

    panel = object.__new__(GuideExportPanel)
    panel.session, panel.step = session, NS(last_result=None, reset=lambda: None)
    panel.ios_provider = lambda: model
    panel._executor = ThreadPoolExecutor(max_workers=1)
    panel._preview_future = panel._preview_inputs = panel._preview_dir = None
    panel.preview_node = panel.last_preview = None
    panel._preview_timer, panel.preview_button, panel.status = Mock(), Mock(), Mock()
    panel._registered_mesh = lambda: (np.zeros((3, 3)), np.zeros((1, 3), int))
    panel._opt = lambda _key, default: default
    release, folders = threading.Event(), []

    def worker(bundle, plan, mesh, output_dir, undercut, eps):
        folders.append(output_dir.parent)
        release.wait(10)
        return NS(bundle=bundle, guide=NS(body=NS(vertices=[], faces=[])))

    panel._run_preview = worker
    for jaw in ("lower", "upper"):
        session.load_demo_bundle(_bundle(jaw))
        session.select_step(7)
        session.draft_implant_pose = pose
        panel.refresh()
        panel._on_preview()
        assert panel._preview_future is not None
    session.load_demo_bundle(_bundle("lower"))
    panel.refresh()
    assert panel._preview_future is None
    release.set()
    panel._executor.shutdown(wait=True)
    deadline = time.monotonic() + 5
    while any(f.exists() for f in folders) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not any(f.exists() for f in folders)
    publish.assert_not_called()
    assert panel.preview_node is panel.last_preview is None


@a27
def test_undo_after_restarted_debounce_returns_to_last_settled_pose():
    from ImplantVNLib.logic.implant_edit import EditPose, PlacementEditor

    session = _session()
    session.select_step(7)
    seen = []
    editor = PlacementEditor(None, session.gate, EditPose((10, 10, 10), (0, 0, -1), 4, 6),
                             actor_provider=lambda: "", step_available=session.step_available,
                             preview_only=True, timer_factory=Mock,
                             on_change=lambda: seen.append(editor.current_pose.platform_lps[0]))
    for x in (12, 14):
        editor.set_platform((x, 10, 10))
    assert editor.pending and editor.undo()
    assert editor.current_pose.platform_lps[0] == seen[-1] == 10
    editor._debounce._fire()  # timeout muộn của timer cũ không được hồi sinh pose
    assert editor.current_pose.platform_lps[0] == 10


@a27
@pytest.mark.xfail(strict=True, reason="A4: xác nhận FDI/đổi pose xóa cả margin, đáy mão làm tay (chế độ kiểm định)")
def test_manual_crown_bottom_survives_fdi_confirmation_in_audit_mode():
    from ImplantVNLib.ui.prosthetic_panel import ProstheticPanel

    session = _session("audit")
    panel = ProstheticPanel(session, lambda: "", lambda: None)
    bottom, presenter = Mock(), panel.presenter
    panel._nodes.append(bottom)
    session.real_fdi_confirmed = 46
    panel.refresh()
    assert panel.presenter is presenter and panel._nodes == [bottom]

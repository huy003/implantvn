"""Synthetic unit probes. Qt/MRML checks are in slicer_reg_fit_bite_check.py."""
from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic import reg_step as step
from ImplantVNLib.logic.real_sample import REAL_DATA_KIND
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.ui.reg_panel import RegistrationPanel, _PoseTimer
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter
from ivn import frames, reg
from ivn.geom.phantom_bite import make_clean_bite_phantom
from ivn.geom.phantom_ios import _build_icosphere, make_ios_cbct_phantom


@pytest.fixture(scope="module")
def preset():
    return step.load_registration_preset()


def test_retired_timeout_neither_rechecks_nor_consumes_a_new_edit(monkeypatch):
    monkeypatch.setitem(sys.modules, "qt", SimpleNamespace(QTimer=Mock(side_effect=lambda _: Mock())))
    timer = _PoseTimer(object())
    recheck, sync = Mock(), Mock()
    timer.timeout.connect(recheck)
    timer.timeout.connect(sync)

    def schedule():
        timer.start()
        pending = timer._pending
        assert timer.isActive()
        return pending.timeout.connect.call_args.args[0]

    first = schedule()
    second = schedule()
    timer.stop()  # same hook used by Undo/Open, refresh and scene cleanup
    second()
    fresh = schedule()
    first()
    second()
    assert timer.isActive()
    recheck.assert_not_called()
    sync.assert_not_called()
    fresh()
    first()
    fresh()
    assert not timer.isActive()
    recheck.assert_called_once_with()
    sync.assert_called_once_with()


@pytest.mark.parametrize("same_case", [False, True])
def test_inactive_recheck_preserves_new_preview_and_qc(same_case):
    panel = RegistrationPanel.__new__(RegistrationPanel)
    pose = panel._preview_pose = np.eye(4)
    panel._bundle = object()
    qc = object()
    panel.session = SimpleNamespace(demo_bundle=panel._bundle if same_case else object(), registration_qc=qc)
    panel._enabled = lambda: not same_case
    panel._evaluate = Mock()
    panel._recheck_pose()
    panel._evaluate.assert_not_called()
    assert panel._preview_pose is pose and panel.session.registration_qc is qc


@pytest.mark.parametrize("case", ["drag", "heldout", "fit", "audit", "clinic", "manual", "review", "downstream"])
def test_only_unfit_demo_preview_preserves_graph_on_session_sync(case):
    session = ShellSession(workflow_mode="audit" if case == "audit" else "demo")
    bundle = SimpleNamespace(case_id="synthetic", pathway="mandible", site_fdi=46,
                             is_real=True, data_kind=REAL_DATA_KIND)
    session.load_demo_bundle(bundle)
    panel = session.registration_panel = RegistrationPanel.__new__(RegistrationPanel)
    panel.session, panel._bundle, panel._mesh_index = session, bundle, 1
    panel._enabled = lambda: True
    panel._auto_pose = panel._preview_pose = np.eye(4)
    groups = [(), (), (), ()]
    panel._markup_nodes = []
    panel._points = groups.__getitem__
    adapter = ShellSessionAdapter(
        session, editor_provider=lambda: None, window_step_provider=lambda: None,
        actor_provider=lambda: "SYNTHETIC-REVIEWER", refresh=lambda: None, status=pytest.fail,
    )
    panel._history_provider = lambda: adapter
    graph = session.gate.graph
    if case == "review":
        graph.transition("registration", "under_review", by="SYNTHETIC-REVIEWER")
    if case == "downstream":
        graph.new_version("bone_measurements", by="SYNTHETIC-REVIEWER")
    adapter.bind_case()
    before = deepcopy(vars(graph))
    session.is_clinic_case = lambda: case == "clinic"
    if case == "manual":
        panel._auto_pose = None
    if case in ("fit", "heldout"):
        groups[0 if case == "fit" else 2] = ((3., 4., 5.),)
    panel._preview_pose = np.eye(4)
    panel._preview_pose[0, 3] = .25
    if case == "drag":
        adapter._sync_timer = Mock()
        adapter._sync_timer.isActive.return_value = False
        panel._record_demo_preview(dragging=True)
        assert not adapter.panel._stack.can_undo
        adapter._sync_timer.isActive.return_value = True
        panel._record_demo_preview(dragging=True)
    else:
        panel._record_demo_preview()
    adapter._sync_inputs()
    current = adapter.panel.current_cad
    assert adapter.panel._stack.can_undo and current.requires_doctor_confirmation
    assert current.registration_matrix_lps[0][3] == .25
    assert current.registration_landmarks_lps == tuple(groups)
    if case in ("drag", "heldout"):
        assert vars(graph) == before
    else:
        assert graph.a["registration"].version == before["a"]["registration"].version + 1


@pytest.mark.parametrize("angle", [23., -61.])
def test_heldout_errors_change_only_qc(angle, preset):
    p = make_ios_cbct_phantom(noise_sd_mm=0., rotation_deg=(11., -8., angle), seed=36)
    source = p["eval_landmarks_ios"][:2]
    target = p["eval_landmarks_cbct"][:2]

    def run(destination):
        return step.evaluate_registration(
            (p["ios_vertices"], p["ios_faces"]), (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
            p["fit_landmarks_ios"][:4], p["fit_landmarks_cbct"][:4], mode="landmark", preset=preset,
            eval_ios=source, eval_cbct=destination, reference_tooth_count=p["tooth_count"],
        )

    clean = run(target)
    changed = run(target + [[.3, .4, 0.], [0., 0., 1.5]])
    np.testing.assert_allclose(clean.registration.transform_ios_to_cbct, p["gt_transform_ios_to_cbct"], atol=1e-9)
    np.testing.assert_array_equal(clean.registration.transform_ios_to_cbct, changed.registration.transform_ios_to_cbct)
    assert clean.fit_rms_mm == changed.fit_rms_mm
    assert clean.rms_mm == pytest.approx(0., abs=1e-9)
    assert changed.heldout_tre_mm == changed.rms_mm == pytest.approx(np.sqrt(1.25), abs=1e-9)
    assert "heldout_tre_mm" in changed.failed_checks and not changed.registration.gate.passed


@pytest.mark.parametrize("invalid", ["ios", "cbct", "missing", "duplicate", "unequal"])
def test_bad_heldout_blocked_before_p2v_or_fit(invalid, preset):
    panel = RegistrationPanel.__new__(RegistrationPanel)
    panel._model = object()
    panel._preset = preset
    panel._bundle = SimpleNamespace(meshes=[SimpleNamespace(vertices_lps=None, faces=None)])
    panel._mesh_index = 1
    panel._auto_pose = None
    fit = np.vstack([np.eye(3), np.zeros(3)])
    source = fit[:2] + 8.
    target = fit[:2] + 9.
    if invalid == "ios":
        source[0] = fit[2]
    elif invalid == "cbct":
        target[1] = fit[0]
    elif invalid == "missing":
        target = np.empty((0, 3))
    elif invalid == "duplicate":
        source[0] = source[1]
    else:
        target = target[:1]
    panel._markup_nodes = [fit, fit, source, target]
    panel._points = panel._markup_nodes.__getitem__
    with pytest.raises(reg.RegistrationError, match="kiểm định"):
        panel._inputs()


def test_picked_surface_vertices_are_absent_from_icp_and_stability(monkeypatch, preset):
    p = make_ios_cbct_phantom(noise_sd_mm=0., seed=36)
    v, f = p["ios_vertices"], p["ios_faces"]
    dst, faces = p["cbct_surface_vertices"], p["cbct_surface_faces"]
    ids = [10, len(v) - 1]
    seen = []
    original = reg._run_dual_winding_icp

    def probe(src, src_normals, tgt, tgt_normals, **kw):
        seen.append(len(src))
        for held in frames.apply(kw["t_init"], v[ids]):
            assert np.linalg.norm(src - held, axis=1).min() > 1e-10
        for held in dst[ids]:
            assert np.linalg.norm(tgt - held, axis=1).min() > 1e-10
        return original(src, src_normals, tgt, tgt_normals, **kw)

    monkeypatch.setattr(reg, "_run_dual_winding_icp", probe)
    stability = Mock(wraps=step.reg_stability.check_registration_stability)
    monkeypatch.setattr(step.reg_stability, "check_registration_stability", stability)
    qc = step.evaluate_registration(
        (v, f), (dst, faces), p["fit_landmarks_ios"], p["fit_landmarks_cbct"],
        mode="crown", preset=preset, crown_vertex_mask=np.ones(len(v), bool),
        eval_ios=v[ids], eval_cbct=dst[ids], reference_tooth_count=p["tooth_count"],
    )
    assert seen == [len(v) - 2]
    assert len(stability.call_args.args[0]) == len(v) - 2
    assert len(stability.call_args.args[2]) == len(dst) - 2
    assert qc.rms_mm == pytest.approx(0., abs=1e-9)


def test_auto_retry_excludes_existing_picks_on_both_surfaces(monkeypatch, preset):
    v, faces = _build_icosphere(2)
    target = v + [1., 2., 3.]
    bundle = SimpleNamespace(meshes=[SimpleNamespace(vertices_lps=v, faces=faces)])
    monkeypatch.setattr(step, "teeth_target_from_bundle", lambda *_: (target, v, {}))
    proposal = Mock(return_value=SimpleNamespace(seconds={}, metrics={}))
    monkeypatch.setattr(step.reg_auto, "propose_ios_to_cbct", proposal)
    step.propose_auto_registration(bundle, 0, preset, eval_ios=v[:2], eval_cbct=target[:2])
    source, triangles, destination, normals = proposal.call_args.args
    np.testing.assert_array_equal(source, v[2:])
    np.testing.assert_array_equal(destination, target[2:])
    np.testing.assert_array_equal(normals, v[2:])
    np.testing.assert_array_equal(triangles, faces[(faces >= 2).all(axis=1)] - 2)


@pytest.mark.parametrize("kwargs", [{}, {"upper_rms_mm": 0.}, {"scanbody_rms_mm": np.nan},
                                    {"upper_rms_mm": np.inf, "lower_rms_mm": 0.}])
def test_bite_qc_never_estimates_missing_or_nonfinite_measurements(kwargs):
    assert step.BiteScanQC(**kwargs).status == "BLOCKED"


@pytest.mark.parametrize("indices,scanbody", [((0, -1, -1), False), ((0, 0, 0), True),
                                              ((0, 1, 1), False), ((0, 1, 2), False), ((0, 1, -1), True)])
def test_missing_scans_never_use_auto_registration(indices, scanbody, preset, monkeypatch):
    bundle = SimpleNamespace(meshes=[SimpleNamespace(name=n) for n in ("primary", "other")], meta={})
    monkeypatch.setattr(step.bite, "align_bite", lambda *a, **kw: pytest.fail("missing bite"))
    monkeypatch.setattr(step.reg_auto, "propose_ios_to_cbct", lambda *a, **kw: pytest.fail("missing SHOT"))
    qc = step.bite_scan_qc(bundle, *indices, scanbody=scanbody, pose=np.eye(4), preset=preset)
    assert qc.status == "BLOCKED" and "thiếu bite/SHOT" in qc.reason
    assert qc.requires_doctor_confirmation and qc.upper_rms_mm is qc.lower_rms_mm is qc.scanbody_rms_mm is None


def test_bite_qc_requires_upper_frame_and_explicit_config(preset):
    p = make_clean_bite_phantom(seed=13)
    meshes = [SimpleNamespace(name=k, vertices_lps=p[k + "_vertices"], faces=p[k + "_faces"])
              for k in ("upper_cbct", "lower_ios", "bite_ios")]
    bundle = SimpleNamespace(meshes=meshes, pathway="mandible", meta={})

    def check():
        return step.bite_scan_qc(bundle, 1, 0, 2, scanbody=False, pose=np.eye(4), preset=preset)

    assert check().status == "BLOCKED"
    bundle.meta["upper_to_cbct"] = {"upper_cbct": np.eye(4)}
    assert check().status == "BLOCKED"
    bundle.meta["bite_config"] = vars(step.bite.BiteConfig(.35, .35, .65, .65, .12, .12, .8, .03, .5, 15., 200.))
    qc = check()
    assert qc.status == "ESTIMATED" and qc.requires_doctor_confirmation, qc.reason
    np.testing.assert_allclose([qc.upper_rms_mm, qc.lower_rms_mm], 0., atol=1e-8)


@pytest.mark.parametrize("distortion,mirror_competes", [(.12, True), (.22, False)])
def test_scanbody_qc_requires_bound_shot_and_is_draft(preset, distortion, mirror_competes):
    vertices, faces = _build_icosphere(2)
    offsets = np.random.default_rng(72).uniform(-distortion, distortion, (len(vertices), 1))
    v = vertices * [8., 6., 5.] * (1 + offsets)
    shot = np.zeros((len(v), 361))
    np.fill_diagonal(shot, 1.)
    shot[:, 352:] = np.eye(3).ravel()
    meshes = [SimpleNamespace(name="ios", vertices_lps=v, faces=faces),
              SimpleNamespace(name="scan", vertices_lps=v + [1., 2., 3.], faces=faces)]
    data = dict(source="other", target="ios", source_shot=shot, target_shot=shot, descriptor_radius=.25)
    bundle = SimpleNamespace(meshes=meshes, meta={"scanbody": data})
    pose = step.manual_transform(np.eye(4), [19, -4, 8], [0., 0., 65.], [0., 0., 0.])

    def check():
        return step.bite_scan_qc(bundle, 0, 1, -1, scanbody=True, pose=pose, preset=preset)

    assert check().status == "BLOCKED"
    data["source"] = "scan"
    qc = check()
    if mirror_competes:
        assert qc.status == "BLOCKED" and "nghi_guong" in qc.reason
        return
    assert qc.status == "ESTIMATED" and qc.requires_doctor_confirmation, qc.reason
    assert qc.scanbody_rms_mm == pytest.approx(0., abs=1e-8)
    data["source_shot"] = shot[:-1]
    assert check().status == "BLOCKED"

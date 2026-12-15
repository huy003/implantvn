"""Counterexamples from the V2-15, V2-16, V2-23 and V2-36 audits."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from ivn import frames, real_setup, reg, reg_p2v
from ivn.decision.model import _is_ai
from ivn.geom.phantom_ios import make_ios_cbct_phantom
from tests.test_v2_16_real_setup import catalog_data, unlock_data
from tests.test_v2_23_reg_p2v import _problem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
from ImplantVNLib.logic import reg_step, workflow_gate


@pytest.mark.parametrize("actor", [
    None, "", "  ", 42, "AI", "ai-assistant", "Agent12", "bot", "codex", "openai",
    "gpt-4", "Claude", "GEMINI", "assistant", "llm", "system", "review/ChatGPT",
    "desk_agent", "localAssistant", "ai23",
])
def test_actor_blocked_before_any_workflow_transition(actor):
    assert workflow_gate.is_ai_actor(actor) is _is_ai(actor) is True
    gate = workflow_gate.WorkflowGate()
    before = list(gate.graph.log)
    with pytest.raises(workflow_gate.WorkflowGateError):
        gate.approve_step(1, actor)
    assert gate.graph.log == before and gate.step_status(1).state == "draft_ai"


@pytest.mark.parametrize("actor", ["desk_AgEnt", "codex2", "Assistant12"])
def test_numbered_or_mixed_case_agent(actor):
    assert workflow_gate.is_ai_actor(actor)


@pytest.mark.parametrize("actor", ["bs_nguyen_van_a", "dr.linh", "BS-01", "Bác sĩ Mai"])
def test_clinician_names_match_decision_model(actor):
    assert workflow_gate.is_ai_actor(actor) is _is_ai(actor) is False
    assert workflow_gate.assert_human_clinician(actor) == actor


@pytest.mark.parametrize("defect", ["scale", "reflection", "nan", "inf", "distributed"])
def test_bad_pose_fails_at_initialization(defect):
    pose = np.eye(4)
    if defect == "scale":
        pose[:3, :3] *= 1.2
    elif defect == "reflection":
        pose[0, 0] = -1.
    elif defect == "distributed":
        # Each diagonal error is below 1e-9, their Frobenius norm is larger.
        pose[:3, :3] *= 1. + 4e-10
    else:
        pose[1, 3] = float(defect)
    with pytest.raises(reg.RegistrationError):
        reg_p2v._initial(pose, None, None, .1)


@pytest.mark.parametrize("linear", [1.2 * np.eye(3), np.diag([-1., 1., 1.])])
def test_seed_pairs_cannot_hide_scale_or_reflection_in_kabsch(linear):
    points = np.vstack((np.eye(3), np.zeros(3)))
    with pytest.raises(reg.RegistrationError):
        reg_p2v._initial(None, points, points @ linear + [5., 3., 1.], .1)


@pytest.mark.parametrize("delta", [0., 5e-7, 1e-6])
def test_six_repeated_points_rejected_before_spread(monkeypatch, delta):
    points = np.repeat(np.vstack((np.eye(3), -np.eye(3))), 20, axis=0)
    # Perturb a zero component so the inclusive boundary is exactly representable.
    points[1::2] += delta * np.roll(points[1::2], 1, axis=1)
    monkeypatch.setattr(reg_p2v, "_spread", lambda *_: pytest.fail("insufficient distinct points"))
    with pytest.raises(reg.RegistrationError, match="distinct"):
        reg_p2v.register_points_to_volume(points, np.zeros((8, 8, 8)), np.eye(4),
                                          np.eye(4), iso_value=1.)


def test_coincident_samples_cannot_reweight_fit_or_misalign_normals():
    data = _problem(seed=51)
    rng = np.random.default_rng(44)
    data["normals_ios"] = rng.normal(size=data["points_ios_mm"].shape)
    clean = reg_p2v.register_points_to_volume(**data)
    indices = np.arange(len(data["points_ios_mm"]))
    idx = rng.permutation(np.r_[indices, indices[:150], indices[-150:]])
    for key in ("points_ios_mm", "normals_ios"):
        data[key] = data[key][idx]
    data["points_ios_mm"][np.flatnonzero(idx == 0)[1], 2] += 5e-7
    repeated = reg_p2v.register_points_to_volume(**data)
    np.testing.assert_array_equal(repeated.T_lps_from_ios, clean.T_lps_from_ios)
    np.testing.assert_array_equal(repeated.information_matrix, clean.information_matrix)
    assert repeated.normal_agreement_fraction == clean.normal_agreement_fraction
    assert repeated.inlier_fraction == clean.inlier_fraction


@pytest.mark.parametrize("existing_catalog", [True, False])
@pytest.mark.parametrize("failure", ["stage", "replace"])
def test_install_rolls_back_pair_across_directories(tmp_path, monkeypatch, existing_catalog, failure):
    cat, unlock = tmp_path / "a" / "catalog.json", tmp_path / "b" / "unlock.json"
    cat.parent.mkdir()
    unlock.parent.mkdir()
    if existing_catalog:
        cat.write_bytes(b'{"old": 1}\r\n')
    unlock.write_bytes(b'{"old": 2}\r\n')

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    replace, fsync = real_setup.os.replace, real_setup.os.fsync
    writes, syncs = [], []

    def sync(fd):
        syncs.append(fd)
        if failure == "stage" and len(syncs) == 2:
            raise OSError("stage")
        fsync(fd)

    def publish(src, dst):
        assert Path(src).parent == Path(dst).parent
        writes.append(dst)
        if failure == "replace" and dst == unlock:
            assert real_setup.read_json(cat)["catalog_version"] == "1"
            raise OSError("replace")
        replace(src, dst)

    monkeypatch.setattr(real_setup.os, "fsync", sync)
    monkeypatch.setattr(real_setup.os, "replace", publish)
    with pytest.raises(OSError, match=failure):
        real_setup.install(catalog=catalog_data(), unlock=unlock_data(),
                           catalog_file=cat, unlock_file=unlock)
    assert snapshot() == before
    if failure == "stage":
        assert not writes
    else:
        assert writes[:2] == [cat, unlock]


def test_install_restores_relative_link_on_second_replace_error(tmp_path, monkeypatch):
    cat, unlock = tmp_path / "catalog.json", tmp_path / "unlock.json"
    original = tmp_path / "old.json"
    original.write_bytes(b"old catalog")
    try:
        cat.symlink_to(original.name)
    except OSError:
        pytest.skip("Creating symlinks is unavailable on this filesystem")
    replace = real_setup.os.replace

    def publish(src, dst):
        if dst == unlock:
            raise OSError("locked")
        replace(src, dst)

    monkeypatch.setattr(real_setup.os, "replace", publish)
    with pytest.raises(OSError, match="locked"):
        real_setup.install(catalog=catalog_data(), unlock=unlock_data(),
                           catalog_file=cat, unlock_file=unlock)
    assert cat.is_symlink() and cat.readlink() == Path(original.name)
    assert cat.read_bytes() == b"old catalog" and set(tmp_path.iterdir()) == {cat, original}


def test_install_commits_both_files_and_removes_backups(tmp_path):
    cat, unlock = tmp_path / "catalog.json", tmp_path / "unlock.json"
    for path in (cat, unlock):
        path.write_bytes(b"old")
    outputs = real_setup.install(catalog=catalog_data(), unlock=unlock_data(),
                                 catalog_file=cat, unlock_file=unlock)
    assert outputs == [cat, unlock] and set(tmp_path.iterdir()) == set(outputs)
    assert real_setup.read_json(cat) == real_setup.validate_catalog(catalog_data())
    assert real_setup.read_json(unlock) == unlock_data()


def _rounded(points):
    return np.array(json.loads(json.dumps((points + [3e-7, 4e-7, 0.]).tolist())))


def test_exclusion_is_euclidean_and_inclusive():
    vertices = np.array([[0., 0., 0.], [1e-6, 0., 0.], [8e-7, 8e-7, 0.], [1.01e-6, 0., 0.]])
    np.testing.assert_array_equal(reg_step._unpicked(vertices, vertices[:1]), [False, False, True, True])


@pytest.mark.parametrize("side", ["ios", "cbct"])
def test_rounded_heldout_cannot_overlap_fit_landmarks(side):
    fit = np.eye(3)
    held = _rounded(fit[:1])
    other = held + 4.
    with pytest.raises(reg.RegistrationError, match="độc lập"):
        reg_step.heldout_pairs(fit, fit, held if side == "ios" else other,
                               held if side == "cbct" else other)


def test_rounded_heldout_excluded_from_icp_and_stability(monkeypatch):
    p = make_ios_cbct_phantom(noise_sd_mm=0., rotation_deg=(11., -8., 23.), seed=44)
    v, target = p["ios_vertices"], p["cbct_surface_vertices"]
    held, expected = _rounded(v[:2]), _rounded(target[:2])
    original = reg._run_dual_winding_icp
    checked = []

    def probe(src, src_normals, dst, dst_normals, **kw):
        for points, picks in ((src, frames.apply(kw["t_init"], held)), (dst, expected)):
            for point in picks:
                assert np.linalg.norm(points - point, axis=1).min() > 1e-6
        checked.append(True)
        return original(src, src_normals, dst, dst_normals, **kw)

    monkeypatch.setattr(reg, "_run_dual_winding_icp", probe)
    stability = Mock(wraps=reg_step.reg_stability.check_registration_stability)
    monkeypatch.setattr(reg_step.reg_stability, "check_registration_stability", stability)
    qc = reg_step.evaluate_registration(
        (v, p["ios_faces"]), (target, p["cbct_surface_faces"]),
        p["fit_landmarks_ios"], p["fit_landmarks_cbct"], mode="landmark",
        preset=reg_step.load_registration_preset(), eval_ios=held, eval_cbct=expected,
        reference_tooth_count=p["tooth_count"])
    assert checked
    np.testing.assert_array_equal(stability.call_args.args[0], v[2:])
    np.testing.assert_array_equal(stability.call_args.args[2], target[2:])
    np.testing.assert_allclose(qc.registration.transform_ios_to_cbct, p["gt_transform_ios_to_cbct"], atol=1e-9)


def test_rounded_heldout_absent_from_p2v_sample(monkeypatch):
    points = np.arange(36.).reshape(-1, 3)
    held = _rounded(points[:2])
    volume = reg_step.RegistrationVolume(np.zeros((3, 3, 3)), np.eye(4), (1., 1., 1.), "")
    solve = Mock()
    monkeypatch.setattr(reg_p2v, "register_points_to_volume", solve)
    reg_step.refine_p2v(points, volume, np.eye(4), np.eye(4), reg_step.load_registration_preset(),
                        landmark_iso=1., eval_ios=held, eval_cbct=held)
    sample = solve.call_args.args[0]
    np.testing.assert_array_equal(sample[np.argsort(sample[:, 0])], points[2:])
    np.testing.assert_array_equal(solve.call_args.kwargs["heldout_ios_mm"], held)

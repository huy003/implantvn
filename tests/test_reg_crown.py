"""Test K19 (`ivn/reg_crown.py`): đăng ký chỉ trên đỉnh thân răng, opt-in. 100% SYNTHETIC."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from ivn.frames import apply
from ivn.geom.phantom_ios import _compute_vertex_normals, make_ios_cbct_phantom
from ivn.reg import RegistrationError, register_ios_to_cbct
from ivn.reg_crown import crown_submesh, register_ios_to_cbct_crowns
from tests.contracts.test_wp07_reg import COARSE_INIT_REG_CONFIG

CROWN = dict(crown_min_icp_fitness=0.40, crown_max_surface_rms_mm=0.50)
ROOT = Path(__file__).resolve().parents[1]


def _case(seed=0, delta=1.0, frac=0.4):
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=1.2, missing_teeth=(6,), seed=seed)
    v, f = p["ios_vertices"], p["ios_faces"]
    n = _compute_vertex_normals(v, f)
    vc = apply(p["gt_transform_ios_to_cbct"], v)
    ging = vc[:, 2] < np.quantile(vc[:, 2], frac)
    v2 = v.copy()
    v2[ging] += delta * n[ging]
    kw = dict(
        fit_landmarks_ios=p["fit_landmarks_ios"], fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"], eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"], config=COARSE_INIT_REG_CONFIG,
    )
    surf = (p["cbct_surface_vertices"], p["cbct_surface_faces"])
    return v2, f, surf, ~ging, kw


def test_all_true_mask_is_bit_identical_to_default():
    v, f, surf, _, kw = _case()
    base = register_ios_to_cbct(v, f, surf, **kw)
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=np.ones(len(v), bool), min_crown_share=0.5, **CROWN, **kw)
    assert out.used_crown_mask is True and out.crown_share == 1.0
    assert out.provenance["registration_mode"] == "full_arch_equivalent"
    assert np.array_equal(out.result.transform_ios_to_cbct, base.transform_ios_to_cbct)
    assert out.result.gate.passed == base.gate.passed and out.result.gate.failed_gates == base.gate.failed_gates
    assert out.result.heldout_tre_mm == base.heldout_tre_mm


def test_share_below_min_falls_back_to_default_behaviour_and_gates():
    v, f, surf, mask, kw = _case()
    base = register_ios_to_cbct(v, f, surf, **kw)
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=0.99, **CROWN, **kw)
    assert out.used_crown_mask is False and out.fallback_reason == "crown_share_below_min"
    assert np.array_equal(out.result.transform_ios_to_cbct, base.transform_ios_to_cbct)
    assert out.result.gate.passed == base.gate.passed and out.result.gate.failed_gates == base.gate.failed_gates
    assert out.provenance["registration_mode"] == "full_arch_fallback"


def test_crown_only_removes_gingiva_bias_and_default_rejects_it():
    v, f, surf, mask, kw = _case(seed=1, delta=1.0, frac=0.4)
    base = register_ios_to_cbct(v, f, surf, **kw)
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=0.2, **CROWN, **kw)
    assert base.heldout_tre_mm > 0.4 and base.gate.passed is False
    assert out.used_crown_mask is True
    assert out.result.heldout_tre_mm < 0.05 and out.result.gate.passed is True


def test_inverted_mask_gingiva_only_fails_closed():
    v, f, surf, mask, kw = _case(seed=2, delta=1.0, frac=0.4)
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=~mask, min_crown_share=0.2, **CROWN, **kw)
    assert out.result.gate.passed is False
    assert out.result.heldout_tre_mm > 0.5


def test_crown_submesh_keeps_only_full_crown_triangles_and_reindexes():
    verts = np.arange(15, dtype=float).reshape(5, 3)
    faces = np.array([[0, 1, 2], [2, 3, 4], [1, 2, 3]])
    mask = np.array([True, True, True, False, True])
    sv, sf = crown_submesh(verts, faces, mask)
    assert sf.tolist() == [[0, 1, 2]]
    assert np.array_equal(sv, verts[:3])


def test_required_and_invalid_parameters_raise():
    v, f, surf, mask, kw = _case()
    with pytest.raises(TypeError):
        register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, **kw)  # thiếu min_crown_share
    for bad in (0.0, 1.5, float("nan"), True, None, "0.2"):
        with pytest.raises(RegistrationError):
            register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=bad, **CROWN, **kw)
    for bad_mask in (mask.astype(int), mask[:-1], mask.reshape(-1, 1)):
        with pytest.raises(RegistrationError):
            register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=bad_mask, min_crown_share=0.2, **CROWN, **kw)


def test_missing_or_invalid_crown_thresholds_raise():
    v, f, surf, mask, kw = _case()
    base = dict(crown_vertex_mask=mask, min_crown_share=0.2, **kw)
    with pytest.raises(TypeError):
        register_ios_to_cbct_crowns(v, f, surf, crown_max_surface_rms_mm=0.5, **base)
    with pytest.raises(TypeError):
        register_ios_to_cbct_crowns(v, f, surf, crown_min_icp_fitness=0.4, **base)
    for bad in (0.0, 1.5, float("nan"), True, None):
        with pytest.raises(RegistrationError):
            register_ios_to_cbct_crowns(v, f, surf, crown_min_icp_fitness=bad, crown_max_surface_rms_mm=0.5, **base)
    for bad in (0.0, -1.0, float("inf"), True, None):
        with pytest.raises(RegistrationError):
            register_ios_to_cbct_crowns(v, f, surf, crown_min_icp_fitness=0.4, crown_max_surface_rms_mm=bad, **base)


def test_provenance_records_crown_mode_and_wholearch_reported_not_gated():
    v, f, surf, mask, kw = _case(seed=1, delta=1.0, frac=0.4)
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=0.2, **CROWN, **kw)
    m = out.result.gate.metrics
    assert out.provenance["registration_mode"] == "crown_only" and m["registration_mode"] == "crown_only"
    assert m["wholearch_gated"] is False
    assert m["crown_fitness"] == out.result.icp_fitness
    assert m["wholearch_icp_fitness"] is not None and m["wholearch_icp_fitness"] < m["crown_fitness"]
    assert "THÂN RĂNG" in out.provenance["note"]
    # ngưỡng riêng thân răng được áp: đặt trần RMS bất khả -> bị chặn dù ngưỡng toàn cung trong config thấp
    strict = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=0.2,
                                         crown_min_icp_fitness=0.4, crown_max_surface_rms_mm=1e-6, **kw)
    assert strict.result.gate.passed is False and "surface_rms_mm" in strict.result.gate.failed_gates


def test_volume_input_reports_wholearch_stats(tmp_path):
    from ivn.geom.dicom_io import load_series

    p = make_ios_cbct_phantom(out_dir=tmp_path / "v", noise_sd_mm=0.05, landmark_noise_sd_mm=1.2,
                              missing_teeth=(6,), seed=3)
    vol = load_series(p["cbct_dicom_dir"])
    kw = dict(fit_landmarks_ios=p["fit_landmarks_ios"], fit_landmarks_cbct=p["fit_landmarks_cbct"],
              eval_landmarks_ios=p["eval_landmarks_ios"], eval_landmarks_cbct=p["eval_landmarks_cbct"],
              reference_tooth_count=p["tooth_count"], config=COARSE_INIT_REG_CONFIG)
    mask = np.ones(len(p["ios_vertices"]), bool)
    out = register_ios_to_cbct_crowns(p["ios_vertices"], p["ios_faces"], vol, crown_vertex_mask=mask,
                                      min_crown_share=0.5, **CROWN, **kw)
    m = out.result.gate.metrics
    assert m["registration_mode"] == "full_arch_equivalent"
    assert m["wholearch_error"] is None
    assert m["wholearch_icp_fitness"] is not None and m["wholearch_surface_rms_mm"] is not None


def test_p5_loose_crown_thresholds_looser_than_config_raise():
    v, f, surf, mask, kw = _case()
    base = dict(crown_vertex_mask=mask, min_crown_share=0.2, **kw)  # config: fitness 0.40, rms 0.50
    with pytest.raises(RegistrationError):
        register_ios_to_cbct_crowns(v, f, surf, crown_min_icp_fitness=0.05, crown_max_surface_rms_mm=0.5, **base)
    with pytest.raises(RegistrationError):
        register_ios_to_cbct_crowns(v, f, surf, crown_min_icp_fitness=0.4, crown_max_surface_rms_mm=2.0, **base)
    out = register_ios_to_cbct_crowns(v, f, surf, crown_min_icp_fitness=0.5, crown_max_surface_rms_mm=0.3, **base)
    m = out.result.gate.metrics
    assert m["applied_min_icp_fitness"] == 0.5 and m["applied_max_surface_rms_mm"] == 0.3
    assert m["config_min_icp_fitness"] == 0.40 and m["config_max_surface_rms_mm"] == 0.50


def test_nonfinite_vertex_outside_mask_raises():
    v, f, surf, mask, kw = _case()
    for bad in (np.nan, np.inf):
        v2 = v.copy()
        idx = int(np.flatnonzero(~mask)[0])
        v2[idx, 0] = bad
        with pytest.raises(RegistrationError):
            register_ios_to_cbct_crowns(v2, f, surf, crown_vertex_mask=mask, min_crown_share=0.2, **CROWN, **kw)


def test_wholearch_expected_error_recorded_unexpected_propagates(monkeypatch):
    import ivn.reg_crown as rc

    v, f, surf, mask, kw = _case()
    monkeypatch.setattr(rc, "_compute_vertex_normals", lambda *a, **k: (_ for _ in ()).throw(RegistrationError("x")))
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=0.2, **CROWN, **kw)
    assert out.result.gate.metrics["wholearch_error"].startswith("RegistrationError")
    assert out.result.gate.metrics["wholearch_icp_fitness"] is None
    monkeypatch.setattr(rc, "_compute_vertex_normals", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bug")))
    with pytest.raises(RuntimeError):
        register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=0.2, **CROWN, **kw)


def test_reg_py_untouched_by_module_and_sources_parse_py39():
    reg_src = (ROOT / "ivn" / "reg.py").read_text(encoding="utf-8")
    assert "reg_crown" not in reg_src
    for rel in ("ivn/reg_crown.py", "tests/test_reg_crown.py"):
        ast.parse((ROOT / rel).read_text(encoding="utf-8"), feature_version=(3, 9))

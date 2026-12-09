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
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=np.ones(len(v), bool), min_crown_share=0.5, **kw)
    assert out.used_crown_mask is True and out.crown_share == 1.0
    assert np.array_equal(out.result.transform_ios_to_cbct, base.transform_ios_to_cbct)
    assert out.result.gate == base.gate
    assert out.result.heldout_tre_mm == base.heldout_tre_mm


def test_share_below_min_falls_back_to_default_behaviour_and_gates():
    v, f, surf, mask, kw = _case()
    base = register_ios_to_cbct(v, f, surf, **kw)
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=0.99, **kw)
    assert out.used_crown_mask is False and out.fallback_reason == "crown_share_below_min"
    assert np.array_equal(out.result.transform_ios_to_cbct, base.transform_ios_to_cbct)
    assert out.result.gate == base.gate


def test_crown_only_removes_gingiva_bias_and_default_rejects_it():
    v, f, surf, mask, kw = _case(seed=1, delta=1.0, frac=0.4)
    base = register_ios_to_cbct(v, f, surf, **kw)
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=0.2, **kw)
    assert base.heldout_tre_mm > 0.4 and base.gate.passed is False
    assert out.used_crown_mask is True
    assert out.result.heldout_tre_mm < 0.05 and out.result.gate.passed is True


def test_inverted_mask_gingiva_only_fails_closed():
    v, f, surf, mask, kw = _case(seed=2, delta=1.0, frac=0.4)
    out = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=~mask, min_crown_share=0.2, **kw)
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
            register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=bad, **kw)
    for bad_mask in (mask.astype(int), mask[:-1], mask.reshape(-1, 1)):
        with pytest.raises(RegistrationError):
            register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=bad_mask, min_crown_share=0.2, **kw)


def test_reg_py_untouched_by_module_and_sources_parse_py39():
    reg_src = (ROOT / "ivn" / "reg.py").read_text(encoding="utf-8")
    assert "reg_crown" not in reg_src
    for rel in ("ivn/reg_crown.py", "tests/test_reg_crown.py"):
        ast.parse((ROOT / rel).read_text(encoding="utf-8"), feature_version=(3, 9))

"""Audit Lead 11/12 (sau P-01/P-02, chỉ thị a1b56b6): khi dùng mặc định BSR, luồng mặc định KHÔNG được mang theo
ba lỗi BSR đã xác minh. Mỗi test ghim một chỗ chặn:

1. ``CImplantValidator`` (K16): ca hai trục song song BSR trả khoảng cách trục-trục (không trừ bán kính).
   ImplantVN dùng GJK bề mặt; và từ 11/12 cổng an toàn tinh chỉnh (K6 + ``bsr_vns`` đổi được đường kính) chặn
   khoảng cách tới implant lân cận xấu đi.
2. ``CFaceHugger`` (K18): BSR làm trơn d' = d + (d.n) n (nhân đôi pháp tuyến); ImplantVN chiếu tiếp tuyến.
3. Margin Voronoi thuần (K21): BSR luôn dùng diện tích Voronoi (nhánh mixed-area chết); mặc định ImplantVN là Meyer
   mixed-area, preset trong repo không được chọn ``bsr_voronoi_only`` (hành vi tam giác tù: test_margin_line).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ivn.guide_hug import _unit_vertex_normals  # noqa: F401  (bảo đảm module tồn tại)
from ivn.multi_implant import ImplantSolid, implant_surface_distance_mm
from ivn.plan_refine import safety_guard_ok

REPO = Path(__file__).resolve().parents[1]


# --- 1. CImplantValidator song song -------------------------------------------------------------------------------
def test_parallel_implants_use_surface_distance_not_bsr_axis_distance():
    z = (0, 0, 1)
    a = ImplantSolid.cylinder("a", (0, 0, 0), z, 10, 4)  # r = 2
    b = ImplantSolid.cylinder("b", (5, 0, 0), z, 10, 4)  # trục cách 5 mm
    r = implant_surface_distance_mm(a, b)
    bsr_parallel_branch = 5.0  # CImplantValidator: ca song song trả khoảng cách trục-trục
    assert r.distance_mm == pytest.approx(1.0, abs=1e-9)
    assert r.distance_mm < bsr_parallel_branch


@pytest.fixture()
def cfg():
    # safety_guard_ok chỉ đọc ``absolute_floors`` của RefineConfig
    return SimpleNamespace(absolute_floors=())


def _base():
    return {"collision_canal": False, "collision_sinus": False, "collision_root": False,
            "clearance_canal_mm": 3.0}


def test_refine_gate_blocks_neighbor_implant_distance_getting_worse(cfg):
    seed = dict(_base(), pair_min_surface_distance_mm=3.0, pair_overlap=False, pair_violation_count=0)
    ok = dict(seed, pair_min_surface_distance_mm=3.2)
    worse = dict(seed, pair_min_surface_distance_mm=2.9)
    overlap = dict(seed, pair_overlap=True)
    more_viol = dict(seed, pair_violation_count=1)
    unmeasured = dict(seed, pair_min_surface_distance_mm=None)
    assert safety_guard_ok(ok, seed, cfg)
    assert not safety_guard_ok(worse, seed, cfg)
    assert not safety_guard_ok(overlap, seed, cfg)
    assert not safety_guard_ok(more_viol, seed, cfg)
    assert not safety_guard_ok(unmeasured, seed, cfg)


def test_refine_gate_blocks_drill_canal_getting_worse(cfg):
    seed = dict(_base(), clearance_drill_canal_mm=2.5, collision_drill_canal=False)
    assert safety_guard_ok(dict(seed, clearance_drill_canal_mm=2.6), seed, cfg)
    assert not safety_guard_ok(dict(seed, clearance_drill_canal_mm=2.4), seed, cfg)
    assert not safety_guard_ok(dict(seed, collision_drill_canal=None), seed, cfg)


def test_refine_gate_unchanged_when_optional_metrics_not_configured(cfg):
    seed = _base()
    assert safety_guard_ok(dict(seed, clearance_canal_mm=3.5), seed, cfg)


# --- 2. CFaceHugger nhân đôi pháp tuyến -----------------------------------------------------------------------------
def test_hug_smoothing_is_tangential_not_bsr_double_normal():
    src = (REPO / "ivn" / "guide_hug.py").read_text(encoding="utf-8")
    assert "d' = d - (d.n) n" in src  # hợp đồng tài liệu của bước làm trơn
    # hành vi: trên cầu, hugging về khe s vẫn hội tụ (test_guide_body::test_hug_sphere_converges_to_gap);
    # ở đây chỉ chặn việc mã quay về công thức BSR d + (d.n) n trong thân hàm.
    body = src.split("def hug_mesh(", 1)[1]
    compact = body.replace(" ", "")
    assert "d+dn" not in compact and "d+(d*n" not in compact


# --- 3. Margin Voronoi thuần ----------------------------------------------------------------------------------------
def test_no_repo_preset_selects_bsr_voronoi_only_margin():
    presets = REPO / "config" / "presets"
    if not presets.is_dir():
        pytest.skip("chưa có config/presets")
    for p in presets.glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "bsr_voronoi_only" not in json.dumps(data), p.name


def test_refine_gate_rejects_when_configured_optional_metric_unmeasurable(cfg):
    # audit Codex 11/12: mũi khoan ngắn hơn implant -> clearance_drill_canal_mm None ở seed lẫn ứng viên
    seed = dict(_base(), clearance_drill_canal_mm=None, clearance_canal_min_effective_mm=None)
    assert not safety_guard_ok(dict(seed), seed, cfg)


def test_iso_surface_rejects_geometry_cut_by_grid_boundary():
    from ivn.mesh_offset import MeshOffsetError, iso_surface

    ax = np.arange(9, dtype=np.float64)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    phi = (np.sqrt((X - 4) ** 2 + (Y - 4) ** 2 + (Z - 2.19999) ** 2) - 2.2).astype(np.float32)
    with pytest.raises(MeshOffsetError):
        iso_surface(phi, 1.0, (0.0, 0.0, 0.0), method="marching_tets")

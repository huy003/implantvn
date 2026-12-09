"""Test đáp án giải tích cho ivn/guide.py (K3). 100% SYNTHETIC."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from ivn.decision.model import ImplantPlan
from ivn.guide import (DrillKitSpec, GuideError, LipSpec, SleeveSpec, drill_depth_mm, mesh_volume_mm3,
                       place_sleeve, sleeve_clearance_to_mesh, sleeve_mesh, write_sleeve_stl)
from ivn.mesh_io import MeshIOError, load_mesh, write_stl_binary
from ivn.mesh_qc import check_mesh


def _plan(axis=(0.0, 0.0, 1.0), plat=(10.0, 20.0, 30.0), length=10.0):
    return ImplantPlan("standard", 4.0, length, plat, axis, "none")


def _sl(lip=None, off=3.0):
    return SleeveSpec(inner_diameter_mm=5.0, outer_diameter_mm=7.0, height_mm=4.0, offset_mm=off, lip=lip)


def test_place_axis_z():
    # axis +z (platform->apex): coronal là -z => sleeve nằm DƯỚI z platform theo số (z nhỏ hơn)
    pl = place_sleeve(_plan(), _sl())
    assert pl.bottom_center_lps == pytest.approx((10, 20, 27))
    assert pl.top_center_lps == pytest.approx((10, 20, 23))
    assert pl.reference_point_lps == pytest.approx((10, 20, 23))


def test_place_oblique_with_lip():
    ax = np.array([1.0, 2.0, 2.0]) / 3.0
    pl = place_sleeve(_plan(axis=tuple(ax)), _sl(LipSpec(9.0, 1.5)))
    p = np.array([10.0, 20.0, 30.0])
    assert pl.bottom_center_lps == pytest.approx(tuple(p - 3.0 * ax))
    assert pl.top_center_lps == pytest.approx(tuple(p - 7.0 * ax))
    assert pl.reference_point_lps == pytest.approx(tuple(p - 8.5 * ax))
    assert np.linalg.norm(np.array(pl.reference_point_lps) - p) == pytest.approx(8.5)


def test_drill_depth_decomposition_and_selection():
    sl = _sl(LipSpec(9.0, 1.5))
    kit = DrillKitSpec(0.5, (18.0, 20.0, 22.0))
    d = drill_depth_mm(_plan(), sl, kit)
    assert d.reference_to_platform_mm == pytest.approx(8.5)
    assert d.total_mm == pytest.approx(10 + 3 + 4 + 1.5 + 0.5)  # 19.0
    assert (d.status, d.selected_drill_length_mm) == ("selected", 20.0)
    assert d.spare_mm == pytest.approx(1.0)
    assert d.tip_point_lps == pytest.approx((10, 20, 30 + 10.5))


def test_drill_boundary_equal_and_short():
    sl = _sl()
    # tổng = 10+3+4+0.5 = 17.5
    eq = drill_depth_mm(_plan(), sl, DrillKitSpec(0.5, (17.5,)))
    assert eq.status == "selected" and eq.spare_mm == pytest.approx(0.0)
    short = drill_depth_mm(_plan(), sl, DrillKitSpec(0.5, (17.4999, 12.0)))
    assert short.status == "no_fit" and short.selected_drill_length_mm is None
    assert short.spare_mm is None and "17.5" in short.reason
    nl = drill_depth_mm(_plan(), sl, DrillKitSpec(0.0))
    assert nl.status == "no_list" and nl.selected_drill_length_mm is None and nl.total_mm == pytest.approx(17.0)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "3"])
def test_spec_rejects(bad):
    with pytest.raises(GuideError):
        SleeveSpec(bad, 7.0, 4.0, 3.0)
    with pytest.raises(GuideError):
        SleeveSpec(5.0, 7.0, bad, 3.0)


def test_spec_rejects_structure():
    with pytest.raises(GuideError):
        SleeveSpec(5.0, 5.0, 4.0, 3.0)
    with pytest.raises(GuideError):
        SleeveSpec(5.0, 7.0, 4.0, -0.1)
    with pytest.raises(GuideError):
        SleeveSpec(5.0, 7.0, 4.0, 3.0, LipSpec(7.0, 1.0))
    with pytest.raises(GuideError):
        DrillKitSpec(-1.0)
    with pytest.raises(GuideError):
        DrillKitSpec(0.5, ())
    with pytest.raises(GuideError):
        DrillKitSpec(0.5, (10.0, float("nan")))
    with pytest.raises(GuideError):
        drill_depth_mm("x", _sl(), DrillKitSpec(0.5))


# Sleeve trục z, bottom tại z=27 (axis +z => coronal -z): thân z in [23,27], lip z in [22,23] nếu có.
def _clr(pts, lip=None, faces=None, **kw):
    pl = place_sleeve(_plan(), _sl(lip))
    return sleeve_clearance_to_mesh(pl, np.asarray(pts, float), faces=faces, **kw)


def test_clearance_point_cylinder_analytic():
    c = np.array([10.0, 20.0])
    cases = [
        ((13.5 + 2.0, 20, 25), 2.0),            # ngoài thân bên hông
        ((10, 20, 27 + 1.5), 1.5),              # dưới mặt dưới (apical) trên trục
        ((13.5 + 3.0, 20, 27 + 4.0), 5.0),      # ngoài góc: sqrt(3^2+4^2)
        ((13.5, 20, 25), 0.0),                  # trên mặt trụ
        ((12.5, 20, 25), -1.0),                 # trong: gần thành nhất (thành 1.0)
        ((10, 20, 25), -2.0),                   # trên trục: gần mặt đáy/đỉnh 2.0 (< bán kính 3.5)
    ]
    for p, want in cases:
        assert _clr([p]).min_signed_mm == pytest.approx(want, abs=1e-12), p


def test_clearance_lip_analytic():
    lip = LipSpec(9.0, 1.0)  # bán kính 4.5, z in [22,23]
    assert _clr([(10 + 6.5, 20, 22.5)], lip).min_signed_mm == pytest.approx(2.0)   # ngoài lip
    assert _clr([(10 + 4.0, 20, 22.5)], lip).min_signed_mm == pytest.approx(-0.5)  # trong lip
    # điểm rho=4.0, t=3.0 (z=24) ngoài thân, dưới bậc lip: gần nhất là thành thân (0.5), bậc cách 1.0
    assert _clr([(14.0, 20, 24.0)], lip).min_signed_mm == pytest.approx(0.5)  


def test_clearance_oblique_matches_rotation():
    ax = np.array([1.0, 2.0, 2.0]) / 3.0
    pl = place_sleeve(_plan(axis=tuple(ax)), _sl())
    p = np.array([10.0, 20.0, 30.0])
    # vuông góc trục ở giữa thân: t=2 coronal
    u = np.cross(ax, [0, 0, 1.0]); u /= np.linalg.norm(u)
    pt = p - 5.0 * ax + (3.5 + 1.25) * u
    assert sleeve_clearance_to_mesh(pl, pt[None]).min_signed_mm == pytest.approx(1.25)


def test_clearance_faces_bounds_and_limit():
    # tam giác lớn cắt sleeve giữa hai đỉnh xa: chỉ-đỉnh báo an toàn sai, có faces thì phát hiện
    v = np.array([[10 - 30, 20, 25.0], [10 + 30, 20, 25.0], [10, 20 + 30, 25.0 + 1e-3]])
    f = np.array([[0, 1, 2]])
    only_v = sleeve_clearance_to_mesh(place_sleeve(_plan(), _sl()), v)
    assert only_v.min_signed_mm > 20 and only_v.lower_bound_mm is None
    r = sleeve_clearance_to_mesh(place_sleeve(_plan(), _sl()), v, faces=f, subdivisions=16)
    assert r.min_signed_mm < 0.0  # mẫu nằm trong thân
    assert r.lower_bound_mm <= r.min_signed_mm
    assert r.method == "vertices+faces"


def test_clearance_input_errors():
    pl = place_sleeve(_plan(), _sl())
    for bad in (np.zeros((0, 3)), np.zeros((3, 2)), np.array([[0, 0, np.nan]])):
        with pytest.raises(GuideError):
            sleeve_clearance_to_mesh(pl, bad)
    with pytest.raises(GuideError):
        sleeve_clearance_to_mesh(pl, np.zeros((3, 3)), faces=np.array([[0, 1, 5]]))
    with pytest.raises(GuideError):
        sleeve_clearance_to_mesh("x", np.zeros((3, 3)))


@pytest.mark.parametrize("n", [16, 64, 256])
def test_mesh_volume_and_stl_roundtrip(tmp_path, n):
    lip = LipSpec(9.0, 1.0)
    sl = _sl(lip)
    pl = place_sleeve(_plan(axis=(0.3, -0.2, 0.9)), sl)
    v, f = sleeve_mesh(pl, n)
    P = 6
    assert len(f) == 2 * n * P and len(v) == n * P
    k = 0.5 * n * math.sin(2 * math.pi / n)  # diện tích đa giác = k r^2
    exact_poly = k * ((3.5**2 - 2.5**2) * 4.0 + (4.5**2 - 2.5**2) * 1.0)
    ideal = math.pi * ((3.5**2 - 2.5**2) * 4.0 + (4.5**2 - 2.5**2) * 1.0)
    assert mesh_volume_mm3(v, f) == pytest.approx(exact_poly, rel=1e-9)
    assert abs(mesh_volume_mm3(v, f) - ideal) / ideal <= (2 * math.pi / n) ** 2 / 6 * 1.2 + 1e-12
    path = tmp_path / "s.stl"
    assert write_sleeve_stl(path, pl, n) == len(f)
    raw = path.read_bytes()
    assert raw[:36] == b"RESEARCH ONLY - NOT FOR CLINICAL USE"
    v2, f2 = load_mesh(path)
    assert len(f2) == len(f)
    assert mesh_volume_mm3(v2, f2) == pytest.approx(exact_poly, rel=1e-5)
    assert check_mesh(v2, f2) is not None


def test_mesh_without_lip_and_errors(tmp_path):
    pl = place_sleeve(_plan(), _sl())
    v, f = sleeve_mesh(pl, 32)
    assert len(f) == 2 * 32 * 4
    with pytest.raises(GuideError):
        sleeve_mesh(pl, 2)
    with pytest.raises(GuideError):
        sleeve_mesh(pl, True)
    with pytest.raises(MeshIOError):
        write_stl_binary(tmp_path / "x.stl", v, f + 10_000)
    with pytest.raises(MeshIOError):
        write_stl_binary(tmp_path / "x.stl", np.full((3, 3), np.nan), np.array([[0, 1, 2]]))
    with pytest.raises(MeshIOError):
        write_stl_binary(tmp_path, v, f)


def test_clearance_mesh_100k_runs_fast():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-30, 30, size=(100_000, 3)) + np.array([10.0, 20.0, 25.0])
    pl = place_sleeve(_plan(), _sl(LipSpec(9.0, 1.0)))
    t = time.perf_counter()
    r = sleeve_clearance_to_mesh(pl, pts)
    assert time.perf_counter() - t < 5.0
    assert np.isfinite(r.min_signed_mm)

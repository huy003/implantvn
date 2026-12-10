"""K23 - test ivn/crown_bottom.py với đáp án giải tích (trụ, côn, cầu, bảng §1.3). Synthetic, tất định."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from ivn.crown_bottom import (
    CrownBottomError,
    CrownBottomParams,
    MinThicknessParams,
    build_crown_bottom,
    crown_bottom_from_margin,
    gap_from_weight,
    geodesic_from_margin,
    rational_bias_s,
    smoothstep_s,
    transition_weight,
)
from tests.margin_line_meshes import revolve

A_, G_, L_, C_ = 0.2, 0.4, 0.4, -0.28


def cylinder(R=2.0, H=4.0, zm=2.0, nth=48, dz=0.25, slope=0.0):
    """Trụ/côn kín (bán kính r = R - slope*(z - zm)); trả V, F, vòng margin (đỉnh ở z = zm, sắp theo góc)."""
    zs = np.arange(0.0, H + 1e-9, dz)
    assert np.any(np.abs(zs - zm) < 1e-12)
    prof = [(0.0, 0.0)] + [(R - slope * (z - zm), z) for z in zs] + [(0.0, H)]
    V, F = revolve(np.array(prof, float), nth)
    ids = np.nonzero((np.abs(V[:, 2] - zm) < 1e-9) & (np.hypot(V[:, 0], V[:, 1]) > 1e-6))[0]
    ids = ids[np.argsort(np.arctan2(V[ids, 1], V[ids, 0]))]
    return V, F, ids


def params(**kw):
    base = dict(cement_spacer_mm=A_, no_cement_gap_mm=G_, transition_len_mm=L_, profile="bsr_rational", bias_c=C_,
                spacing_mm=0.08, geodesic_method="dijkstra_ks", gap_tol_mm=0.05, max_grid_to_gap_ratio=0.7,
                n_monotone_bins=5, max_penetration_mm=0.03, max_edge_to_transition_ratio=1.0,
                max_concave_dihedral_deg=60.0, min_margin_vertices=8, min_margin_perimeter_mm=1.0)
    base.update(kw)
    return CrownBottomParams(**base)


def analytic_gap(w, A=A_, g=G_, L=L_, c=C_, smooth=False):
    f = transition_weight(w, g, L)
    return gap_from_weight(f, A, "dentcraft_smoothstep" if smooth else "bsr_rational", None if smooth else c)


# ------------------------------------------------------------------ S(f) và bảng §1.3
def test_s_endpoints_and_symmetry():
    for c in (-0.28, 0.0, 0.3):
        assert rational_bias_s(0.0, c) == pytest.approx(0.0, abs=1e-15)
        assert rational_bias_s(1.0, c) == pytest.approx(1.0, abs=1e-15)
        assert rational_bias_s(0.5, c) == pytest.approx(0.5, abs=1e-15)
        f = np.linspace(0, 1, 21)
        assert np.allclose(rational_bias_s(f, c) + rational_bias_s(1 - f, c), 1.0, atol=1e-14)
    assert np.allclose(rational_bias_s(np.linspace(0, 1, 11), 0.0), np.linspace(0, 1, 11))  # c=0 -> tuyến tính


def test_s_matches_dossier_table_1_3():
    x = np.array([0, .05, .10, .15, .20, .25, .30, .35, .40, .45, .50])
    table = np.array([0, .062, .136, .229, .346, .5, .654, .771, .864, .938, 1.0])
    gap = 1.0 - rational_bias_s(1.0 - x / 0.5, -0.28)
    assert np.max(np.abs(gap - table)) < 6e-4


def test_rational_vs_smoothstep_max_difference():
    f = np.linspace(0, 1, 100001)
    d = np.abs(rational_bias_s(f, -0.28) - smoothstep_s(f))
    assert 0.036 < d.max() < 0.037  # cực đại thật 0.0364 A (dossier: 0.034 A tại x=0.05, 0.40)


def test_transition_weight_regions():
    w = np.array([0.0, G_, G_ + L_ / 2, G_ + L_, 9.0, np.inf, -1.0])
    f = transition_weight(w, G_, L_)
    assert np.allclose(f, [1, 1, 0.5, 0, 0, 0, 0])


# ------------------------------------------------------------------ trắc địa
@pytest.mark.parametrize("method", ["dijkstra", "dijkstra_ks"])
def test_geodesic_cylinder_exact(method):
    V, F, ids = cylinder()
    w = geodesic_from_margin(V, F, ids, cutoff_mm=1.0, method=method)
    ok = np.hypot(V[:, 0], V[:, 1]) > 1e-6
    expect = np.abs(V[:, 2] - 2.0)
    m = ok & (expect <= 1.0 + 1e-9)
    assert np.all(np.isfinite(w[m]))
    assert np.max(np.abs(w[m] - expect[m])) < 1e-9  # dọc đường sinh là cạnh lưới -> chính xác


def test_geodesic_cone_slant_distance():
    k = 0.3
    V, F, ids = cylinder(R=2.5, slope=k)
    w = geodesic_from_margin(V, F, ids, cutoff_mm=1.2, method="dijkstra_ks")
    side = np.hypot(V[:, 0], V[:, 1]) > 1e-6
    expect = np.abs(V[:, 2] - 2.0) * math.sqrt(1 + k * k)
    m = side & (expect <= 1.2)
    # mặt nón rời rạc có mặt phẳng: trắc địa trên lưới ngắn hơn nón trơn cỡ O(h^2) (đo 2.7e-4 mm)
    assert np.max(np.abs(w[m] - expect[m])) < 1e-3
    wd = geodesic_from_margin(V, F, ids, cutoff_mm=1.2, method="dijkstra")
    assert np.max(np.abs(wd[m] - expect[m])) < 1e-9  # đường sinh là cạnh lưới


def test_geodesic_sphere_uv_mesh():
    """Cầu UV (kinh tuyến là cạnh lưới): cả hai phương pháp sai < 2% so với R*|vĩ độ| (đáp án giải tích)."""
    R = 3.0
    lat = np.deg2rad(np.arange(-90, 90.1, 7.5))
    prof = np.stack([R * np.cos(lat), R * np.sin(lat)], axis=1)
    prof[0, 0] = 0.0
    prof[-1, 0] = 0.0
    V, F = revolve(prof, 48)
    ring = np.nonzero((np.abs(V[:, 2]) < 1e-9))[0]
    ang = np.arcsin(np.clip(V[:, 2] / R, -1, 1))
    expect = R * np.abs(ang)
    cut = R * np.deg2rad(60)
    for method in ("dijkstra", "dijkstra_ks"):
        w = geodesic_from_margin(V, F, ring, cutoff_mm=cut, method=method)
        m = np.isfinite(w) & (expect > 0.2) & (expect < cut)
        assert float(np.max(np.abs(w[m] - expect[m]) / expect[m])) < 0.02


def _plane_grid(n=41, h=0.1):
    xs = np.arange(n) * h
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel(), np.zeros(n * n)], axis=1)
    idx = np.arange(n * n).reshape(n, n)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            F += [(a, b, c), (a, c, d)]
    return V, np.array(F)


def test_geodesic_plane_oblique_line_seed_ks_removes_edge_path_bias():
    """Mặt phẳng, nguồn là đường chéo i=j (như vòng margin không thẳng hàng lưới): d = |x-y|/sqrt2 chính xác.
    Dijkstra trên cạnh (lưới 6 láng giềng) sai tới ~41%; cập nhật tam giác chính xác (trường tuyến tính)."""
    V, F = _plane_grid()
    seed = np.array([i * 41 + i for i in range(41)])
    exact = np.abs(V[:, 0] - V[:, 1]) / math.sqrt(2.0)
    m = (exact > 0.1) & (exact < 1.0)
    wd = geodesic_from_margin(V, F, seed, cutoff_mm=1.2, method="dijkstra")
    wk = geodesic_from_margin(V, F, seed, cutoff_mm=1.2, method="dijkstra_ks")
    assert np.max(np.abs(wd[m] - exact[m]) / exact[m]) > 0.3
    assert np.max(np.abs(wk[m] - exact[m]) / exact[m]) < 0.01


def test_geodesic_plane_point_seed_ks_improves_but_not_exact():
    """Một nguồn điểm: cập nhật tam giác nội suy tuyến tính dọc cạnh nên còn sai số gần nguồn (đo: <= 13%)."""
    V, F = _plane_grid()
    seed = np.array([20 * 41 + 20])
    exact = np.linalg.norm(V - V[seed[0]], axis=1)
    m = (exact > 0.3) & (exact < 1.9)
    wd = geodesic_from_margin(V, F, seed, cutoff_mm=2.0, method="dijkstra")
    wk = geodesic_from_margin(V, F, seed, cutoff_mm=2.0, method="dijkstra_ks")
    ed = np.max(np.abs(wd[m] - exact[m]) / exact[m])
    ek = np.max(np.abs(wk[m] - exact[m]) / exact[m])
    assert ek < ed and ek < 0.13


# ------------------------------------------------------------------ dựng mão
@pytest.fixture(scope="module")
def built():
    V, F, ids = cylinder()
    r = build_crown_bottom(V, F, ids, params())
    return V, F, ids, r


def _lateral(v, zlo, zhi):
    rr = np.hypot(v[:, 0], v[:, 1])
    return (v[:, 2] > zlo) & (v[:, 2] < zhi)


def test_cylinder_gap_profile_matches_analytic(built):
    V, F, ids, r = built
    v = r.vertices
    rr = np.hypot(v[:, 0], v[:, 1])
    m = _lateral(v, 0.7, 3.3)  # tránh hai nắp
    gap_meas = rr[m] - 2.0
    # đáp án: khe theo chiều cao (w = |z - zm|); sai số mặt chia nhỏ của trụ 40 cạnh cộng lưới
    sag = 2.0 * (1 - math.cos(math.pi / 40)) * 0  # bán kính lưới đỉnh = R chính xác; bỏ qua độ võng
    expect = analytic_gap(np.abs(v[m, 2] - 2.0)) + sag
    assert np.max(np.abs(gap_meas - expect)) < 0.04
    assert np.sqrt(np.mean((gap_meas - expect) ** 2)) < 0.015


def test_cylinder_seal_far_zone_and_monotone(built):
    V, F, ids, r = built
    v = r.vertices
    rr = np.hypot(v[:, 0], v[:, 1]) - 2.0
    z = np.abs(v[:, 2] - 2.0)
    m = _lateral(v, 0.7, 3.3)
    assert np.max(np.abs(rr[m & (z <= G_ - 0.05)])) < 0.03       # khe ~ 0 trong dải g
    far = m & (z >= G_ + L_ + 0.05)
    assert np.max(np.abs(rr[far] - A_)) < 0.03                    # = A ở vùng xa
    zz = np.linspace(G_ + 0.02, G_ + L_ - 0.02, 8)
    prof = []
    for k in range(len(zz) - 1):
        sel = m & (z >= zz[k]) & (z < zz[k + 1]) & (v[:, 2] > 2.0)
        prof.append(float(np.median(rr[sel])))
    assert all(prof[i + 1] >= prof[i] - 0.02 for i in range(len(prof) - 1))
    assert prof[-1] > prof[0] + 0.05


def test_verification_report_fields(built):
    r = built[3]
    ver = r.verification["intaglio"]
    assert ver["monotone_ok"] and ver["max_abs_gap_error_mm"] <= 0.05
    assert ver["max_gap_in_seal_zone_mm"] <= 0.05 and ver["n_seal_zone"] > 0
    assert r.provenance["geodesic_is_exact"] is False and r.provenance["synthetic_only"] is True


def test_deterministic(built):
    V, F, ids, r = built
    r2 = build_crown_bottom(V, F, ids, params())
    assert np.array_equal(r.vertices, r2.vertices) and np.array_equal(r.faces, r2.faces)


def test_smoothstep_profile_and_from_margin():
    V, F, ids = cylinder()
    p = params(profile="dentcraft_smoothstep", bias_c=None)
    mr = SimpleNamespace(V=V, F=F, vertex_ids=ids)
    r = crown_bottom_from_margin(mr, p)
    v = r.vertices
    m = _lateral(v, 0.7, 3.3)
    expect = analytic_gap(np.abs(v[m, 2] - 2.0), smooth=True)
    assert np.max(np.abs(np.hypot(v[m, 0], v[m, 1]) - 2.0 - expect)) < 0.04


def test_min_thickness_envelope_analytic():
    V, F, ids = cylinder(R=1.5, H=3.2, zm=1.6, nth=32, dz=0.2)
    a, T = 0.2, 0.6
    p = params(min_thickness=MinThicknessParams(a_mm=a, T_mm=T), spacing_mm=0.09, gap_tol_mm=0.08,
               max_grid_to_gap_ratio=1.3)
    r = build_crown_bottom(V, F, ids, p)
    assert r.envelope_vertices is not None
    v = r.envelope_vertices
    m = _lateral(v, 0.5, 2.7)
    w = np.abs(v[m, 2] - 1.6)
    delta = gap_from_weight(np.clip(1 - w / T, 0, 1), a, "bsr_rational", C_)
    expect = analytic_gap(w) + delta
    assert np.max(np.abs(np.hypot(v[m, 0], v[m, 1]) - 1.5 - expect)) < 0.07
    # tại margin: đường bao trùng mặt (khe 0 + độ dời 0); xa: A + a
    at = m & (np.abs(v[:, 2] - 1.6) < 0.04)
    assert np.max(np.abs(np.hypot(v[at, 0], v[at, 1]) - 1.5)) < 0.07
    far = m & (np.abs(v[:, 2] - 1.6) > 1.05)
    assert np.max(np.abs(np.hypot(v[far, 0], v[far, 1]) - 1.5 - (A_ + a))) < 0.07
    assert "envelope" in r.verification


# ------------------------------------------------------------------ fail closed
def test_fail_open_mesh():
    V, F, ids = cylinder()
    with pytest.raises(CrownBottomError):
        build_crown_bottom(V, F[3:], ids, params())


def test_fail_flipped_mesh():
    V, F, ids = cylinder()
    with pytest.raises(CrownBottomError):
        build_crown_bottom(V, F[:, ::-1], ids, params())


def test_fail_margin_not_on_mesh():
    V, F, ids = cylinder()
    with pytest.raises(CrownBottomError):
        build_crown_bottom(V, F, ids[::2], params())                  # không phải cạnh liên tiếp
    with pytest.raises(CrownBottomError):
        build_crown_bottom(V, F, np.array([0, 1, V.shape[0] + 5]), params())
    with pytest.raises(CrownBottomError):
        build_crown_bottom(V, F, ids[:2], params())
    with pytest.raises(CrownBottomError):
        build_crown_bottom(V, F, np.concatenate([ids, ids[:1]]), params())  # lặp đỉnh


def test_fail_nan_inputs():
    V, F, ids = cylinder()
    V2 = V.copy()
    V2[5, 0] = np.nan
    with pytest.raises(CrownBottomError):
        build_crown_bottom(V2, F, ids, params())
    for kw in (dict(cement_spacer_mm=float("nan")), dict(no_cement_gap_mm=float("inf")), dict(spacing_mm=float("nan"))):
        with pytest.raises(CrownBottomError):
            build_crown_bottom(V, F, ids, params(**kw))


def test_fail_negative_and_degenerate_params():
    V, F, ids = cylinder()
    for kw in (dict(cement_spacer_mm=-0.1), dict(cement_spacer_mm=0.0), dict(no_cement_gap_mm=-0.1),
               dict(transition_len_mm=0.0), dict(bias_c=1.0), dict(bias_c=None), dict(profile="x"),
               dict(profile="dentcraft_smoothstep"), dict(spacing_mm=0.0), dict(n_monotone_bins=1),
               dict(min_thickness=MinThicknessParams(-0.1, 0.5)), dict(min_thickness=MinThicknessParams(0.1, 0.0))):
        with pytest.raises(CrownBottomError):
            build_crown_bottom(V, F, ids, params(**kw))


def test_fail_grid_bound_vs_smallest_gap():
    V, F, ids = cylinder()
    with pytest.raises(CrownBottomError, match="cận lưới"):
        build_crown_bottom(V, F, ids, params(spacing_mm=0.2))
    with pytest.raises(CrownBottomError, match="cận lưới"):  # khe nhỏ nhất khác 0 là a
        build_crown_bottom(V, F, ids, params(min_thickness=MinThicknessParams(0.02, 0.5), gap_tol_mm=0.01))


def test_fail_when_remeasured_gap_off_tolerance():
    V, F, ids = cylinder()
    with pytest.raises(CrownBottomError, match="lệch"):
        build_crown_bottom(V, F, ids, params(gap_tol_mm=1e-5))


def test_fail_voxel_limit():
    V, F, ids = cylinder()
    with pytest.raises(CrownBottomError):
        build_crown_bottom(V, F, ids, params(max_voxels=1000))


# ------------------------------------------------------------------ K23R: các phát hiện kiểm toán
import ivn.crown_bottom as cb  # noqa: E402
from tests.crown_bottom_meshes import shoulder_profile, stagger_cyl  # noqa: E402


def test_k23r_h1_plain_dijkstra_not_allowed():
    V, F, ids = cylinder()
    with pytest.raises(CrownBottomError, match="dijkstra_ks"):
        build_crown_bottom(V, F, ids, params(geodesic_method="dijkstra"))


def test_k23r_h1_independent_euclid_check_catches_edge_path_bias(monkeypatch):
    """Trụ so-le: Dijkstra thuần sai 13-45% (đáp án = |z - zm|); cận dưới Euclid độc lập phải bắt (trước đây báo 0.012)."""
    zs = np.round(np.arange(0, 4.0 + 1e-9, 0.2), 9)
    V, F, rings = stagger_cyl(2.0, zs, 60, True)
    ids = np.array(rings[int(np.argmin(np.abs(zs - 2.0)))])
    w = geodesic_from_margin(V, F, ids, cutoff_mm=0.8, method="dijkstra")
    true = np.abs(V[:, 2] - 2.0)
    side = (np.hypot(V[:, 0], V[:, 1]) > 1e-6) & np.isfinite(w) & (true < 0.79) & (true > 0.05)
    assert np.max((w[side] - true[side]) / true[side]) > 0.1  # đáp án giải tích: sai > 10%
    monkeypatch.setattr(cb, "geodesic_from_margin", lambda V_, F_, ids_, cutoff_mm, method: geodesic_from_margin(
        V_, F_, ids_, cutoff_mm=cutoff_mm, method="dijkstra"))
    with pytest.raises(CrownBottomError, match="sai số trắc địa ước lượng"):
        build_crown_bottom(V, F, ids, params())


def test_k23r_h1_ks_on_staggered_cylinder_reports_estimate():
    zs = np.round(np.arange(0, 4.0 + 1e-9, 0.2), 9)
    V, F, rings = stagger_cyl(2.0, zs, 60, True)
    ids = np.array(rings[int(np.argmin(np.abs(zs - 2.0)))])
    r = build_crown_bottom(V, F, ids, params())
    ver = r.verification["intaglio"]
    assert ver["estimated_geodesic_error_mm"] < 0.01
    assert ver["estimated_gap_error_incl_geodesic_mm"] >= ver["max_abs_gap_error_mm"]
    assert "certified_gap_error_bound_mm" not in ver  # ước lượng, không tuyên bố cận (K23R2-1)
    assert r.provenance["label"].startswith("RESEARCH ONLY")


def test_k23r_h1_unreached_vertices_raise_not_gap_A(monkeypatch):
    V, F, ids = cylinder()
    def fake(V_, F_, ids_, cutoff_mm, method):
        w = np.full(V_.shape[0], np.inf)
        w[ids_] = 0.0
        return w
    monkeypatch.setattr(cb, "geodesic_from_margin", fake)
    with pytest.raises(CrownBottomError, match="không tới được"):
        build_crown_bottom(V, F, ids, params())


def test_k23r_h1_coarse_mesh_rejected():
    V, F, ids = cylinder(dz=1.0, zm=2.0, H=4.0)  # cạnh 1.0 mm >> L = g = 0.4
    with pytest.raises(CrownBottomError, match="cạnh mesh"):
        build_crown_bottom(V, F, ids, params())


def test_k23r_h2_gap_tol_must_be_below_half_gap():
    V, F, ids = cylinder()
    with pytest.raises(CrownBottomError, match="vô hiệu"):
        build_crown_bottom(V, F, ids, params(gap_tol_mm=5.0))
    with pytest.raises(CrownBottomError, match="vô hiệu"):
        build_crown_bottom(V, F, ids, params(gap_tol_mm=0.11))  # > 0.5 A


def test_k23r_h2_penetration_at_convex_corner_raises():
    """Trụ có vai, margin ở góc lồi: trước đây 'ok' dù mặt trong mão xuyên vào trụ 0.039 mm (khoảng cách có dấu)."""
    sp = shoulder_profile(r_up=1.8, dr=0.1)
    Vm, Fm = revolve(sp, 120)
    ids = np.nonzero((np.abs(np.hypot(Vm[:, 0], Vm[:, 1]) - 3.0) < 1e-6) & (np.abs(Vm[:, 2] - 2.0) < 1e-9))[0]
    ids = ids[np.argsort(np.arctan2(Vm[ids, 1], Vm[ids, 0]))]
    with pytest.raises(CrownBottomError, match="xuyên"):
        build_crown_bottom(Vm, Fm, ids, params())


def test_k23r_m3_min_thickness_deficit_raises():
    """a=0.3, T=0.6: bề dày thật thấp hơn a(1-S) tới ~0.066 mm (K23R); cận 0.05 phải raise đúng lý do bề dày."""
    V, F, ids = cylinder(R=1.5, H=3.2, zm=1.6, nth=32, dz=0.2)
    p = params(min_thickness=MinThicknessParams(a_mm=0.3, T_mm=0.6), spacing_mm=0.1, gap_tol_mm=0.05,
               max_grid_to_gap_ratio=1.5)
    with pytest.raises(CrownBottomError, match="bề dày thật"):
        build_crown_bottom(V, F, ids, p)


def test_k23r_m4_concave_corner_in_active_zone_raises():
    sp = shoulder_profile()
    Vs, Fs = revolve(sp, 120)
    ids = np.nonzero((np.abs(np.hypot(Vs[:, 0], Vs[:, 1]) - 2.5) < 1e-6) & (np.abs(Vs[:, 2] - 2.0) < 1e-9))[0]
    ids = ids[np.argsort(np.arctan2(Vs[ids, 1], Vs[ids, 0]))]
    with pytest.raises(CrownBottomError, match="cạnh lõm"):
        build_crown_bottom(Vs, Fs, ids, params())


def test_k23r_l5_small_margin_and_two_components_raise():
    V, F, ids = cylinder()
    tri = F[0]
    with pytest.raises(CrownBottomError, match="min_margin_vertices"):
        build_crown_bottom(V, F, tri, params())
    with pytest.raises(CrownBottomError, match="chu vi margin"):
        build_crown_bottom(V, F, ids, params(min_margin_perimeter_mm=1000.0))
    V2 = np.vstack([V, V + np.array([20.0, 0, 0])])
    F2 = np.vstack([F, F + V.shape[0]])
    with pytest.raises(CrownBottomError, match="thành phần"):
        build_crown_bottom(V2, F2, ids, params())


def test_k23r_l5_new_params_required_and_validated():
    V, F, ids = cylinder()
    for kw in (dict(max_penetration_mm=-1.0), dict(max_edge_to_transition_ratio=0.0), dict(max_concave_dihedral_deg=180.0),
               dict(min_margin_vertices=2), dict(min_margin_perimeter_mm=0.0)):
        with pytest.raises(CrownBottomError):
            build_crown_bottom(V, F, ids, params(**kw))


def test_k23r2_edge_ratio_capped_and_coarse_meshes_raise():
    V, F, ids = cylinder()
    with pytest.raises(CrownBottomError, match="max_edge_to_transition_ratio"):
        build_crown_bottom(V, F, ids, params(max_edge_to_transition_ratio=3.0))
    for dz, zm, H in ((0.5, 2.0, 4.0), (0.8, 1.6, 3.2), (1.0, 2.0, 4.0)):  # lưới thô: trước đây ratio 3-5 cho 'ok' với khe lệch
        Vc, Fc, idc = cylinder(dz=dz, zm=zm, H=H, nth=60)
        with pytest.raises(CrownBottomError, match="cạnh mesh"):
            build_crown_bottom(Vc, Fc, idc, params())

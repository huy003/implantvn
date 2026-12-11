"""WP-B (A11-06): mão trên Ti-base + kênh vít. 5 test giải tích của dossier R-03 §7 WP-B + fail-closed + preset.

Synthetic tất định; cận c = sqrt(3)/2 * spacing (cận đỉnh iso của ``mesh_offset``). Backend vtk_* bị bỏ qua khi thiếu VTK.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn.crown_tibase import (
    CARVE_DIFFERENCE,
    CARVE_UNION,
    CrownTiBaseError,
    ScrewChannelSpec,
    build_crown_on_tibase,
    carve_meshes,
    count_components,
    cylinder_mesh,
    load_crown_tibase_params,
)
from ivn.guide_body import min_wall_thickness
from ivn.mesh_offset import vtk_available
from tests.crown_tibase_meshes import params, uv_sphere, z_cylinder

S = 0.1
C = math.sqrt(3.0) / 2.0 * S
AXIS = dict(axis_lps=[0, 0, 1], axis_origin_lps=[0, 0, 0])


def _rad(v):
    return np.hypot(v[:, 0], v[:, 1])


@pytest.fixture(scope="module")
def sphere5():
    return uv_sphere(5.0, [0, 0, 2.0])


@pytest.fixture(scope="module")
def tibase():
    return z_cylinder(2.0, 0.0, 4.0)


@pytest.fixture(scope="module")
def chimney_result(sphere5, tibase):
    return build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=params())


# 1. lòng 2.05 trong [0, h]; phía trên là ống khói thẳng tới đỉnh mão, không undercut
def test_1_lumen_radius_and_straight_chimney(chimney_result):
    r = chimney_result
    v = r.vertices_lps
    rad = _rad(v)
    lumen = (rad < 2.4) & (v[:, 2] > 0.3) & (v[:, 2] < 6.9)  # lòng: từ sát đáy Ti-base tới đỉnh mão (z = 7)
    assert lumen.sum() > 1000
    assert np.all(np.abs(rad[lumen] - 2.05) <= C + 1e-9), (rad[lumen].min(), rad[lumen].max())
    # không có vật liệu mão trên các tia +z từ lòng: mọi đỉnh gần trục nằm dưới z = 0 (đáy lòng)
    inner = rad < 2.0
    assert np.all(v[inner, 2] <= 0.0 + C)
    assert r.closed and r.n_components == 1
    assert r.chimney["chimney_top_z"] == pytest.approx(8.0)
    assert r.chimney["cut_z"] == pytest.approx(3.95, abs=1e-5)
    assert (r.status, r.label, r.preset_source, r.requires_doctor_confirmation) == ("ESTIMATED", "RESEARCH ONLY", "bsr_observed", True)


# 2. kênh vít D = 2.5 dọc z (ống khói chỉ tới đỉnh Ti-base + 1): kênh cắt phần mão phía trên
def test_2_screw_channel_cylinder_and_volume(sphere5, tibase):
    ch = ScrewChannelSpec(2.5, 12.0, (0.0, 0.0, 6.0), (0.0, 0.0, 1.0))
    p0 = params(chimney_reach="tibase_top")
    p1 = params(chimney_reach="tibase_top", screw_channel_enabled=True)
    base = build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=p0)
    res = build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=p1, screw_channel=ch)
    v = res.vertices_lps
    rad = _rad(v)
    wall = (v[:, 2] > 5.2) & (v[:, 2] < 6.5) & (rad < 2.0)
    assert wall.sum() > 200
    assert np.all(np.abs(rad[wall] - 1.25) <= C + 1e-9)  # bán kính kênh 1.25 ± c
    assert not np.any((rad < 1.15) & (v[:, 2] > 5.1) & (v[:, 2] < 6.8))  # trục z trong mão rỗng
    # thể tích giảm = ∫ phần cầu nằm trong r < 1.25 và z > 5 (đáp án giải tích)
    rr = 1.25
    expect = 2.0 * math.pi * ((125.0 - (25.0 - rr * rr) ** 1.5) / 3.0 - 1.5 * rr * rr)
    dv = base.volume_mm3 - res.volume_mm3
    assert dv == pytest.approx(expect, rel=0.12), (dv, expect)
    assert res.removed_by_channel_mm3 > 0.0 and res.closed and res.n_components == 1


def test_2b_channel_inside_through_chimney_is_noop_on_volume(sphere5, tibase, chimney_result):
    ch = ScrewChannelSpec(2.5, 12.0, (0.0, 0.0, 6.0), (0.0, 0.0, 1.0))
    res = build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=params(screw_channel_enabled=True), screw_channel=ch)
    assert res.volume_mm3 == pytest.approx(chimney_result.volume_mm3, rel=1e-3)


# 3. min thickness: mão mỏng hơn t quanh Ti-base -> vỏ đảm bảo >= t - c (đo bằng K18 min_wall_thickness + trường)
def test_3_min_thickness_around_tibase(tibase):
    crown = uv_sphere(3.0, [0, 0, 2.0])  # bán kính cầu tại z=0 chỉ 2.24: thành 0.19 < 0.5 nếu không có vỏ
    res = build_crown_on_tibase(*crown, *tibase, **AXIS, params=params(chimney_reach="tibase_top"))
    v, f = res.vertices_lps, res.faces
    rad = _rad(v)
    mid = (v[:, 2] > 0.5) & (v[:, 2] < 3.5)
    lumen = mid & (rad < 2.3)
    outer = mid & (rad >= 2.3)
    assert np.all(np.abs(rad[lumen] - 2.05) <= C + 1e-9)
    assert rad[outer].min() >= 2.05 + 0.5 - C - 1e-9  # mặt ngoài >= lòng + t - c
    per = min_wall_thickness(v, f, cap_mm=1.5, spacing_mm=S)[1]
    assert per[lumen].min() >= 0.5 - C - 1e-6
    assert res.verification["min_wall_mm"] >= 0.5 - C
    assert not any(w.startswith("wall_below") for w in res.warnings)


# 4. kênh lệch trục cắt mép mão: kín, 1 thành phần, thành mỏng -> cảnh báo (không trả 0 / không im lặng)
def test_4_offaxis_channel_flags_thin_wall(sphere5):
    tb = z_cylinder(1.0, 0.0, 4.0)
    ch = ScrewChannelSpec(2.5, 12.0, (2.0, 0.0, 6.0), (0.0, 0.0, 1.0))
    res = build_crown_on_tibase(*sphere5, *tb, **AXIS, params=params(chimney_reach="tibase_top", screw_channel_enabled=True), screw_channel=ch)
    assert res.closed and res.n_components == 1 and res.volume_mm3 > 0.0
    assert res.removed_by_channel_mm3 > 1.0
    assert any(w.startswith("wall_below_min_thickness") for w in res.warnings), res.verification
    assert res.verification["min_wall_mm"] < 0.5 - C
    assert res.status == "ESTIMATED" and res.requires_doctor_confirmation


# 5. carve BSR: A-B rời nhau giữ nguyên A; A ∪ B rời nhau = hai thành phần; chồng nhau khớp thể tích lens
def test_5_carve_disjoint_and_overlap():
    a = uv_sphere(2.0, [0, 0, 0], 24, 48)
    b = uv_sphere(2.0, [6.0, 0, 0], 24, 48)
    d = carve_meshes(*a, *b, op=CARVE_DIFFERENCE, tolerance_mm=1.0, spacing_mm=0.1)
    assert d.disjoint and d.kept_original
    assert np.array_equal(d.vertices, a[0]) and np.array_equal(d.faces, a[1])
    u = carve_meshes(*a, *b, op=CARVE_UNION, tolerance_mm=1.0, spacing_mm=0.1)
    assert u.disjoint and u.n_components == 2 and u.closed and not u.kept_original
    assert u.vertices.shape[0] == a[0].shape[0] + b[0].shape[0]
    # trong dung sai nhưng không chạm (khoảng cách 0.5 < 1.0): vẫn là carve cục bộ, không "rời"
    b_near = uv_sphere(2.0, [4.5, 0, 0], 24, 48)
    n = carve_meshes(*a, *b_near, op=CARVE_UNION, tolerance_mm=1.0, spacing_mm=0.1)
    assert not n.disjoint and n.n_components == 2
    # chồng nhau: thể tích A-B = V_A - lens
    b_ov = uv_sphere(2.0, [2.0, 0, 0], 36, 72)
    a2 = uv_sphere(2.0, [0, 0, 0], 36, 72)
    r = carve_meshes(*a2, *b_ov, op=CARVE_DIFFERENCE, tolerance_mm=1.0, spacing_mm=0.1)
    R, dd = 2.0, 2.0
    lens = math.pi * (4 * R + dd) * (2 * R - dd) ** 2 / 12.0
    vol_a = 4.0 / 3.0 * math.pi * R ** 3
    v = r.vertices
    vol = float(np.einsum("ij,ij->", v[r.faces[:, 0]], np.cross(v[r.faces[:, 1]], v[r.faces[:, 2]])) / 6.0)
    assert not r.disjoint and r.n_components == 1 and r.closed
    assert vol == pytest.approx(vol_a - lens, rel=0.04)


# ---------------- fail closed ----------------
def test_fail_closed_inputs(sphere5, tibase):
    ok = params()
    with pytest.raises(CrownTiBaseError):
        build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=params(screw_channel_enabled=True))  # bật kênh nhưng thiếu spec
    for bad in (dict(gap_mm=0.0), dict(gap_mm=float("nan")), dict(min_thickness_mm=0.04), dict(min_thickness_mm=2.6),
                dict(spacing_mm=0.2), dict(chimney_reach="x"), dict(backend="foo"), dict(local_tolerance_mm=0.0),
                dict(screw_channel_enabled=1), dict(tibase_margin_mm=3.5)):
        with pytest.raises(CrownTiBaseError):
            build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=params(**bad))
    with pytest.raises(CrownTiBaseError):
        build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=None)
    v, f = sphere5
    with pytest.raises(CrownTiBaseError):
        build_crown_on_tibase(v, f[:-3], *tibase, **AXIS, params=ok)  # mão hở
    vn = v.copy()
    vn[0, 0] = np.nan
    with pytest.raises(CrownTiBaseError):
        build_crown_on_tibase(vn, f, *tibase, **AXIS, params=ok)
    with pytest.raises(CrownTiBaseError):
        build_crown_on_tibase(*sphere5, *tibase, axis_lps=[0, 0, 0], axis_origin_lps=[0, 0, 0], params=ok)
    ch = ScrewChannelSpec(-1.0, 5.0, (0, 0, 0), (0, 0, 1))
    with pytest.raises(CrownTiBaseError):
        build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=params(screw_channel_enabled=True), screw_channel=ch)


def test_tibase_outside_crown_fails_closed(sphere5):
    far = z_cylinder(1.0, 20.0, 24.0)
    with pytest.raises(CrownTiBaseError, match="rời mão|Ti-base"):
        build_crown_on_tibase(*sphere5, *far, **AXIS, params=params(), )


def test_carve_unsupported_op_and_params():
    a = uv_sphere(1.0, [0, 0, 0], 12, 24)
    with pytest.raises(CrownTiBaseError):
        carve_meshes(*a, *a, op=4, tolerance_mm=1.0, spacing_mm=0.1)
    with pytest.raises(CrownTiBaseError):
        carve_meshes(*a, *a, op=0, tolerance_mm=0.0, spacing_mm=0.1)


def test_vtk_backend_requires_vtk(sphere5, tibase):
    if vtk_available():
        pytest.skip("VTK có sẵn: nhánh thiếu VTK không kiểm được")
    with pytest.raises(CrownTiBaseError, match="vtk"):
        build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=params(backend="vtk_boolean"))


def test_preset_loading_and_labels():
    p = load_crown_tibase_params(gap_mm=0.05)
    assert (p.min_thickness_mm, p.chimney_cut_below_top_mm, p.chimney_extension_mm, p.local_tolerance_mm) == (0.5, 0.05, 1.0, 1.0)
    assert p.screw_channel_enabled is True and p.backend in ("sdf", "vtk_boolean", "vtk_loop")
    with pytest.raises(CrownTiBaseError):
        load_crown_tibase_params(gap_mm=0.0)
    with pytest.raises(CrownTiBaseError):
        load_crown_tibase_params("khong_ton_tai.json", gap_mm=0.05)


def test_cylinder_mesh_closed_and_volume():
    v, f = cylinder_mesh(1.25, 4.0, [1, 2, 3], [0, 1, 1], 100)
    assert count_components(f, v.shape[0]) == 1
    vol = float(np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) / 6.0)
    assert vol == pytest.approx(0.5 * 100 * 1.25 ** 2 * math.sin(2 * math.pi / 100) * 4.0, rel=1e-9)


@pytest.mark.skipif(not vtk_available(), reason="cần VTK (runtime Slicer)")
def test_vtk_backends_agree_with_sdf(sphere5, tibase):  # pragma: no cover - chạy trong Slicer
    ref = build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=params())
    for kind in ("vtk_boolean", "vtk_loop"):
        try:
            r = build_crown_on_tibase(*sphere5, *tibase, **AXIS, params=params(backend=kind))
        except CrownTiBaseError:
            continue  # fail closed là kết quả hợp lệ
        assert r.volume_mm3 == pytest.approx(ref.volume_mm3, rel=0.03)

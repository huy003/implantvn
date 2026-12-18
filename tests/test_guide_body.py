"""K18 - test ivn/guide_body.py, guide_hug.py, mesh_decimate.py, API mới của mesh_offset (đáp án giải tích).

100% SYNTHETIC. Hộp (răng) [-5,5]^2 x [0,10]; hướng chèn +z (đỉnh hộp z=0 là phía miệng). Seed cố định.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn.decision.model import ImplantPlan
from ivn.guide import GuideError, SleeveSpec, place_sleeve
from ivn.guide_body import (DecimateSpec, FootprintSpec, GuideBodyError, SmoothSpec, build_guide_body,
                            bsr_observed_taubin, min_wall_thickness, write_guide_body_stl)
from ivn.guide_hug import HugParams, Hugger, HuggingError, bsr_observed_hug_params, hug_mesh
from ivn.mesh_decimate import MeshDecimateError, decimate_quadric
from ivn.mesh_offset import closest_point_on_triangles, signed_distance_grid, unsigned_distance_to_mesh
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from tests.test_mesh_offset import box, icosphere

S = 0.25         # spacing (mm)
OFF = 0.4        # khe hở
THK = 2.0        # độ dày
BORE_GAP = 0.4
B = math.sqrt(3.0) / 2.0 * S   # cận lưới


def _tooth():
    v, f = box((5, 5, 5))
    return v + np.array([0.0, 0.0, 5.0]), f


def _fp(w=(-6.0, 6.0), half=8.0):
    return FootprintSpec([(-half, -half), (half, -half), (half, half), (-half, half)], (0, 0, 0), (0, 0, 1), w[0], w[1])


def _sleeve(x=10.5, inner=3.0, outer=8.0, z=4.0, height=6.0):
    plan = ImplantPlan("standard", 4.0, 10.0, (x, 0.0, z), (0.0, 0.0, 1.0), "none")
    return place_sleeve(plan, SleeveSpec(inner, outer, height, 0.0))


def _build(v=None, f=None, **kw):
    if v is None:
        v, f = _tooth()
    args = dict(footprint=_fp(), sleeves=[_sleeve()], thickness_mm=THK, offset_mm=OFF, spacing_mm=S,
                bore_gap_mm=BORE_GAP, undercut="none", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0)
    args.update(kw)
    return build_guide_body(v, f, **args)


@pytest.fixture(scope="module")
def body():
    return _build()


def winding(points, v, f):
    """Số quấn tổng quát (tổng góc đặc Van Oosterom)/4pi: 1 trong, 0 ngoài (mesh kín hướng ra)."""
    a, b, c = (v[f[:, i]] for i in range(3))
    out = []
    for p in np.atleast_2d(points):
        A, Bv, C = a - p, b - p, c - p
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (A, Bv, C))
        num = np.einsum("ij,ij->i", A, np.cross(Bv, C))
        den = la * lb * lc + np.einsum("ij,ij->i", A, Bv) * lc + np.einsum("ij,ij->i", Bv, C) * la \
            + np.einsum("ij,ij->i", C, A) * lb
        out.append(np.arctan2(num, den).sum() * 2.0 / (4.0 * math.pi))
    return np.array(out)


# ------------------------------------------------------------------ đáp án giải tích


def test_box_gap_and_thickness_analytic(body):
    v, f = body.vertices, body.faces
    # vùng nắp trên răng, xa ống và cạnh: lớp trong ở z = -OFF, lớp ngoài ở z = -(OFF+THK)
    m = (np.abs(v[:, 0]) < 4.0) & (np.abs(v[:, 1]) < 4.0) & (v[:, 2] < 0.5)
    z = v[m, 2]
    inner = z[z > -(OFF + THK / 2)]
    outer = z[z <= -(OFF + THK / 2)]
    assert inner.size and outer.size
    assert np.abs(inner + OFF).max() <= B + 1e-6          # khe hở đúng offset ± cận
    assert np.abs(outer + OFF + THK).max() <= B + 1e-6    # dày đúng thickness ± cận
    assert inner.max() - inner.min() <= 2 * B + 1e-6
    # thành bên: lớp trong ở x = ±(5+OFF), ngoài ở ±(5+OFF+THK)
    ms = (np.abs(v[:, 1]) < 4.0) & (v[:, 2] > 1.0) & (v[:, 2] < 4.0) & (v[:, 0] < 0)
    x = np.abs(v[ms, 0])
    assert np.abs(x[x < 5 + OFF + THK / 2] - (5 + OFF)).max() <= B + 1e-6
    assert np.abs(x[x >= 5 + OFF + THK / 2] - (5 + OFF + THK)).max() <= B + 1e-6
    c = body.checks
    assert c["min_gap_mm"] >= OFF - c["tolerance_mm"]
    assert abs(c["min_thickness_mm"] - THK) <= c["thickness_tolerance_mm"]
    assert c["tolerance_mm"] == pytest.approx(B, rel=5e-3)   # chưa hậu xử lý: cận = cận lưới (+ dời iso 1e-3 s)


def test_closed_manifold_outward_single_component(body):
    rep = mesh_topology_report(body.vertices, body.faces)
    assert rep.is_closed_manifold and rep.n_components == 1
    assert rep.signed_volume > 0.0                       # pháp tuyến hướng ra ngoài
    assert body.label.startswith("RESEARCH ONLY")
    # điểm giữa lớp vỏ: trong; trong răng và xa: ngoài
    pts = np.array([[0, 0, -1.4], [2, 2, -1.4], [0, 0, 5.0], [0, 0, -9.0], [30, 30, 0]])
    w = winding(pts, body.vertices, body.faces)
    assert np.round(w).tolist() == [1, 1, 0, 0, 0]
    # pháp tuyến ra ngoài: thể tích tích phân lớn hơn 0 và mọi pháp tuyến mặt trên cùng (z = outer) hướng -z
    a, b, c = (body.vertices[body.faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    top = (np.abs((a[:, 2] + b[:, 2] + c[:, 2]) / 3 + OFF + THK) < 0.05) & (np.abs(a[:, 0]) < 3) & (np.abs(a[:, 1]) < 3)
    assert top.any() and np.all(n[top, 2] < 0)


def test_bore_coaxial_diameter_and_clear(body):
    sp = _sleeve()
    r = 0.5 * (3.0 + BORE_GAP)
    ax = np.array(sp.axis_lps)
    p0 = np.array(sp.bottom_center_lps)
    d = body.vertices - p0
    rho = np.linalg.norm(d - (d @ ax)[:, None] * ax, axis=1)
    assert rho.min() >= r - B - 1e-6                      # không có mặt nào trong lỗ khoan
    wall = rho < r + 0.5 * S
    assert wall.sum() > 100
    assert np.abs(rho[wall] - r).max() <= B + 1e-6        # đường kính lỗ đúng ± cận
    z = body.vertices[wall, 2]
    assert z.min() < 0.0 and z.max() > 3.5                # lỗ chạy suốt thân ống (z từ -2 tới 4)
    # trục lỗ trống; thành ống đặc; (r + R_out)/2 nằm trong vật liệu
    pts = np.array([[10.5, 0, 1.0], [10.5, 0, -1.0], [10.5 + (r + 4.0) / 2, 0, 1.0], [10.5, 0, 3.0]])
    assert np.round(winding(pts, body.vertices, body.faces)).tolist() == [0, 0, 1, 0]
    # ống không bị thân lấp: toàn bộ trục sleeve từ -2 tới 4 (trong ống) ngoài vật liệu
    zs = np.linspace(-1.8, 3.8, 15)
    ww = winding(np.stack([np.full_like(zs, 10.5), np.zeros_like(zs), zs], axis=1), body.vertices, body.faces)
    assert np.all(np.abs(ww) < 0.01)


def test_deterministic_bitwise(body):
    b2 = _build()
    assert b2.vertices.tobytes() == body.vertices.tobytes() and b2.faces.tobytes() == body.faces.tobytes()


def test_parametric_offset_thickness():
    r = _build(thickness_mm=1.6, offset_mm=0.8, spacing_mm=0.25, sleeves=[_sleeve(outer=8.0, inner=3.0)])
    v = r.vertices
    m = (np.abs(v[:, 0]) < 4.0) & (np.abs(v[:, 1]) < 4.0) & (v[:, 2] < 0.5)
    z = v[m, 2]
    b = math.sqrt(3.0) / 2.0 * 0.25
    assert np.abs(z[z > -1.6] + 0.8).max() <= b + 1e-6
    assert np.abs(z[z <= -1.6] + 2.4).max() <= b + 1e-6


def test_sphere_curved_radii():
    v, f = icosphere(5.0, 4)
    fp = FootprintSpec([(-9, -9), (9, -9), (9, 9), (-9, 9)], (0, 0, 0), (0, 0, 1), -9.0, 0.0)
    sp = _sleeve(x=9.0, z=0.0, outer=7.0, inner=3.0, height=6.0)
    r = build_guide_body(v, f, footprint=fp, sleeves=[sp], thickness_mm=1.6, offset_mm=0.4, spacing_mm=0.25,
                         bore_gap_mm=0.4, undercut="none", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0)
    rad = np.linalg.norm(r.vertices, axis=1)
    m = (r.vertices[:, 0] < 3.0) & (r.vertices[:, 2] < -0.5)
    b = math.sqrt(3.0) / 2.0 * 0.25 + 0.02           # +0.02: icosphere nội tiếp (sai số mesh gốc)
    near = rad[m]
    assert np.abs(near[near < 5.4 + 0.8] - 5.4).max() <= b
    assert np.abs(near[near >= 5.4 + 0.8] - 7.0).max() <= b


# ------------------------------------------------------------------ undercut


def _mushroom():
    P = [(-5, 0), (5, 0), (5, 5), (3, 5), (3, 12), (-3, 12), (-3, 5), (-5, 5)]
    tri = [(0, 1, 2), (0, 2, 3), (0, 3, 6), (0, 6, 7), (3, 4, 5), (3, 5, 6)]
    n = len(P)
    y0, y1 = -5.0, 5.0
    V = np.array([(x, y0, z) for x, z in P] + [(x, y1, z) for x, z in P], float)
    F = []
    for a, b, c in tri:
        F.append((a, b, c))
        F.append((n + a, n + c, n + b))
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    F = [tuple(t) for t in F]
    # định hướng nhất quán bằng lan truyền qua cạnh chung, rồi lật toàn bộ nếu thể tích âm
    from collections import defaultdict
    edge = defaultdict(list)
    for i, t in enumerate(F):
        for k in range(3):
            edge[frozenset((t[k], t[(k + 1) % 3]))].append(i)
    seen = {0}
    stack = [0]
    while stack:
        i = stack.pop()
        t = F[i]
        for k in range(3):
            a_, b_ = t[k], t[(k + 1) % 3]
            for j in edge[frozenset((a_, b_))]:
                if j in seen:
                    continue
                u = F[j]
                same = any((u[m], u[(m + 1) % 3]) == (a_, b_) for m in range(3))
                if same:
                    F[j] = (u[0], u[2], u[1])
                seen.add(j)
                stack.append(j)
    F = np.array(F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if float(np.einsum("ij,ij->", a, np.cross(b, c))) < 0:
        F = F[:, ::-1].copy()
    return V, F


def test_undercut_block_vs_none():
    v, f = _mushroom()
    fp = FootprintSpec([(-9, -9), (9, -9), (9, 9), (-9, 9)], (0, 0, 0), (0, 0, 1), -5.0, 11.0)
    sp = _sleeve(x=10.5, z=4.0)
    kw = dict(footprint=fp, sleeves=[sp], thickness_mm=THK, offset_mm=OFF, spacing_mm=0.25, bore_gap_mm=BORE_GAP,
              axis_unit_tol=1e-6, max_grid_bound_fraction=1.0)
    none = build_guide_body(v, f, undercut="none", **kw)
    blk = build_guide_body(v, f, undercut="block", **kw)
    b = math.sqrt(3.0) / 2.0 * 0.25

    def under(r):  # đỉnh dưới mũ nấm (z > 5.5), trong cột |x| < 5 + OFF - cận, |y| < 4
        m = (r.vertices[:, 2] > 5.5) & (np.abs(r.vertices[:, 0]) < 5 + OFF - b - 1e-6) & (np.abs(r.vertices[:, 1]) < 4.0)
        return int(m.sum())

    assert under(none) > 100            # không xử lý: vỏ chui xuống dưới mũ (khóa chèn)
    assert under(blk) == 0              # block: không vật liệu trong bóng của giải phẫu quét theo +w
    # mọi tia thẳng theo +w từ đỉnh của máng không đâm vào giải phẫu: khoảng cách tới S_sw >= offset - cận
    assert blk.checks["min_gap_mm"] >= OFF - blk.checks["tolerance_mm"]
    assert blk.checks["min_thickness_mm"] >= THK - blk.checks["thickness_tolerance_mm"]
    # thành ngoài của block cách trục thân ~ 5 + OFF (S_sw là cột |x| <= 5), không phải 3 + OFF
    m = (blk.vertices[:, 2] > 7.0) & (np.abs(blk.vertices[:, 1]) < 3.0) & (blk.vertices[:, 0] < 0) & (blk.vertices[:, 0] > -9)
    assert np.abs(blk.vertices[m, 0]).min() >= 5 + OFF - b - 1e-6


# ------------------------------------------------------------------ fail closed


def test_missing_required_params():
    v, f = _tooth()
    with pytest.raises(TypeError):
        build_guide_body(v, f, footprint=_fp(), sleeves=[_sleeve()], offset_mm=OFF, spacing_mm=S, bore_gap_mm=0.4,
                         undercut="none")      # thiếu thickness
    with pytest.raises(TypeError):
        build_guide_body(v, f, footprint=_fp(), sleeves=[_sleeve()], thickness_mm=THK, offset_mm=OFF, spacing_mm=S,
                         bore_gap_mm=0.4, axis_unit_tol=1e-6, max_grid_bound_fraction=1.0)      # thiếu undercut
    for missing in ("axis_unit_tol", "max_grid_bound_fraction"):
        kw = dict(footprint=_fp(), sleeves=[_sleeve()], thickness_mm=THK, offset_mm=OFF, spacing_mm=S,
                  bore_gap_mm=0.4, undercut="none", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0)
        del kw[missing]
        with pytest.raises(TypeError):
            build_guide_body(v, f, **kw)


@pytest.mark.parametrize("kw,msg", [
    (dict(undercut="maybe"), "undercut"),
    (dict(thickness_mm=0.3), "thô"),
    (dict(thickness_mm=float("nan")), "hữu hạn"),
    (dict(spacing_mm=-1.0), "> 0"),
    (dict(offset_mm=-0.1), ">= 0"),
    (dict(bore_gap_mm=7.0), "bán kính"),
    (dict(max_voxels=1000), "giới hạn"),
    (dict(sleeves=[]), "không rỗng"),
])
def test_bad_params_fail_closed(kw, msg):
    with pytest.raises(GuideBodyError, match=msg):
        _build(**kw)


def test_bad_mesh_fail_closed():
    v, f = _tooth()
    v2 = v.copy()
    v2[0, 0] = np.nan
    with pytest.raises(GuideBodyError):
        _build(v2, f)
    with pytest.raises(GuideBodyError, match="kín"):
        _build(v, f[:-1])                  # mesh hở
    with pytest.raises(GuideBodyError):
        _build(v, f[:, ::-1].copy())       # pháp tuyến hướng vào


def test_sleeve_touching_tooth_fail_closed():
    with pytest.raises(GuideBodyError, match="chạm"):
        _build(sleeves=[_sleeve(x=7.0)])   # thân ống tới x = 3 (trong răng)


def test_drill_blocked_by_other_sleeve():
    with pytest.raises(GuideBodyError, match="chặn|chồng"):
        _build(sleeves=[_sleeve(x=10.5), _sleeve(x=11.0)])


def test_floating_sleeve_and_thin_wall_fail_closed():
    with pytest.raises(GuideBodyError, match="rời"):
        _build(sleeves=[_sleeve(x=16.0)])
    with pytest.raises(GuideBodyError, match="mỏng"):
        _build(sleeves=[_sleeve(x=9.3, inner=3.0, outer=5.0)])   # thành ống (5-3.4)/2 = 0.8 < thickness


def test_post_hugging_thinning_fail_closed():
    def thin(v, f, ctx):
        v = v.copy()
        m = v[:, 2] < -1.4 - 0.3
        v[m, 2] += 1.0            # kéo mặt ngoài vào trong: vỏ mỏng còn ~1 mm
        return v
    with pytest.raises(GuideBodyError, match="mỏng|chặn|hẹp|không phải|khe|cận đo"):
        _build(hugging=thin)


def test_stl_label(tmp_path, body):
    p = tmp_path / "g.stl"
    n = write_guide_body_stl(p, body)
    assert n == len(body.faces)
    assert p.read_bytes()[:80].startswith(b"RESEARCH ONLY - NOT FOR CLINICAL USE")


# ------------------------------------------------------------------ hugging


def _two_spheres(r_t=5.0, gap0=0.8, thk=2.0):
    vt, ft = icosphere(r_t, 4)
    vi, fi = icosphere(r_t + gap0, 3)
    vo, fo = icosphere(r_t + gap0 + thk, 3)
    return vt, ft, np.vstack([vi, vo]), np.vstack([fi[:, ::-1], fo + len(vi)]), len(vi)


def test_hug_sphere_converges_to_gap():
    vt, ft, v, f, ni = _two_spheres()
    p = bsr_observed_hug_params(4.0, 2.0, 0.2)
    p = HugParams(**{**p.__dict__, "reach_mm": 1.2})
    r = hug_mesh(v, f, vt, ft, params=p, locked=np.zeros(len(v), bool))
    rad = np.linalg.norm(r.vertices, axis=1)
    # mặt trong về r_target + s (icosphere nội tiếp: sai số mesh ~0.01); mặt ngoài không động
    assert np.abs(rad[:ni] - 5.2).max() <= 0.03
    assert np.abs(rad[ni:] - 7.8).max() < 1e-9
    assert r.exit_reason in ("good_enough", "stagnation") and r.iterations <= 15
    d = unsigned_distance_to_mesh(vt, ft, r.vertices[:ni])
    assert np.abs(d - 0.2).max() <= 0.03
    # khe hở lớn hơn reach: không bắt được -> thất bại
    vt2, ft2, v2, f2, _ = _two_spheres(gap0=2.5)
    with pytest.raises(HuggingError):
        hug_mesh(v2, f2, vt2, ft2, params=p, locked=np.zeros(len(v2), bool))


def test_hug_plane_and_locked_vertices():
    # đích: hộp lớn (mặt phẳng z = 0, pháp tuyến +z); thân: tấm z in [0.7, 2.7] chia lưới, mặt trong pháp tuyến -z
    vt, ft = box((20, 20, 5))
    vt = vt + np.array([0, 0, -5.0])
    n = 12
    xs = np.linspace(-6, 6, n + 1)
    V, F = [], []
    for zc, flip in ((0.7, True), (2.7, False)):
        base = len(V)
        for x in xs:
            for y in xs:
                V.append((x, y, zc))
        for i in range(n):
            for j in range(n):
                a = base + i * (n + 1) + j
                q = [(a, a + n + 1, a + n + 2), (a, a + n + 2, a + 1)]
                F += [t[::-1] if flip else t for t in q]
    # thành bên để thân kín không cần thiết cho hug_mesh (chỉ cần mesh tam giác)
    V, F = np.array(V, float), np.array(F)
    lock = np.zeros(len(V), bool)
    lock[0] = True                                  # đỉnh khóa không được dịch
    p = HugParams(reach_mm=1.5, target_gap_mm=0.2, max_iterations=15, tol_mm=0.01, angle0_rad=0.349066,
                  angle_end_ratio=0.33, step_cap_factor=1.1, smooth_a=0.5, smooth_b=0.3, pull_a=0.8, pull_b=0.2,
                  ramp_rings=3)
    r = hug_mesh(V, F, vt, ft, params=p, locked=lock)
    inner = np.arange((n + 1) ** 2)
    z = r.vertices[inner, 2]
    free = inner[1:]
    # đỉnh có w đầy đủ (cách biên >= 3 vòng) hội tụ về z = s = 0.2; đỉnh khóa giữ nguyên 0.7
    deep = [i * (n + 1) + j for i in range(4, n - 3) for j in range(4, n - 3)]
    assert np.abs(r.vertices[deep, 2] - 0.2).max() <= 0.02
    assert r.vertices[0, 2] == 0.7
    assert np.all(r.vertices[(n + 1) ** 2:, 2] == 2.7)    # mặt ngoài (nu ngược m): không bị kéo
    # làm trơn là TIẾP TUYẾN: dịch ngang nhỏ (lưới chéo không đối xứng), không phình theo pháp tuyến
    assert np.abs(r.vertices[deep, :2] - V[deep, :2]).max() < 0.05
    assert z[free].max() <= 0.7 + 1e-12


def test_hug_params_required_and_validated():
    with pytest.raises(TypeError):
        HugParams(reach_mm=1.0)
    with pytest.raises(HuggingError):
        HugParams(reach_mm=0.1, target_gap_mm=0.2, max_iterations=15, tol_mm=0.01, angle0_rad=0.3,
                  angle_end_ratio=0.3, step_cap_factor=1.1, smooth_a=0.5, smooth_b=0.3, pull_a=0.8, pull_b=0.2,
                  ramp_rings=3)
    p = bsr_observed_hug_params(12.0, 3.0, 0.2)
    assert p.reach_mm == pytest.approx(max(1.5 / 12.0, 0.45 * 3.0)) and p.max_iterations == 15


def test_hugging_in_pipeline_remeasures_thickness():
    h = Hugger(HugParams(reach_mm=0.5, target_gap_mm=OFF, max_iterations=15, tol_mm=0.01, angle0_rad=0.349066,
                         angle_end_ratio=0.33, step_cap_factor=1.1, smooth_a=0.5, smooth_b=0.3, pull_a=0.8,
                         pull_b=0.2, ramp_rings=3), require_converged=False)
    # A11-26 (W-2): SmoothSpec(4, 0.5, -0.53) đã GẬP mặt phantom này ngay cả khi không có hook (tự cắt), hugging không gỡ được
    # -> không còn bỏ hit ngắn nên cổng độ dày phải từ chối, thay vì bỏ qua giao điểm < 0.05*spacing như trước
    # V2-135 (6846a379): taubin_smooth tự chặn gập mặt (foldover) ngay ở bước làm mịn, trước cả hugging -> cổng mạnh hơn
    # bắt sớm hơn. Vẫn phải fail-closed; nhánh "hugging xong đo lại" được kiểm bằng hook gập mặt sau Hugger bên dưới.
    with pytest.raises(GuideBodyError, match="thân mỏng|foldover|gấp ngược"):
        _build(hugging=h, smooth=SmoothSpec(4, 0.5, -0.53))
    seen = []

    def spy(vw, fi, ctx):
        out = np.array(h(vw, fi, ctx), dtype=np.float64, copy=True)
        free = np.flatnonzero(~ctx.protected)
        k = free[np.argmin(out[free, 2])]                   # đáy mặt ngoài máng, xa ống
        out[k, 2] += ctx.thickness_mm + ctx.offset_mm + 1.0  # đâm xuyên mặt trong -> gập/tự cắt
        seen.append(self_intersections(out, fi, backend="numpy")[0])
        return out

    with pytest.raises(GuideBodyError, match="thân mỏng"):
        _build(hugging=spy)
    assert h.last is not None and h.last.iterations >= 1
    assert seen and seen[0] > 0


def test_hook_in_pipeline_remeasures_thickness():
    # đường nối hugging vào pipeline: hook không gập mặt (dịch cứng 0,05 mm) -> dựng được và độ dày được đo lại trên mesh cuối
    r = _build(hugging=lambda vw, fi, ctx: vw + np.array([0.0, 0.0, -0.05]))   # không Taubin: smooth trên gập mặt phantom
    assert r.checks["hugging"] is True
    assert r.checks["min_thickness_mm"] >= THK - r.checks["thickness_tolerance_mm"]
    assert r.checks["post_process_dev_mm"] > 0.0


# ------------------------------------------------------------------ hậu xử lý và API phụ


def test_smooth_decimate_pipeline_checks():
    # V2-135 (6846a379): taubin_smooth chặn mọi tam giác lật ở TỪNG vòng. Lát mỏng marching-tets của phantom này
    # lật ở vòng 0 với lịch BSR (7 mặt, hồi lại từ vòng 4) -> nay fail-closed; giữ nguyên cổng, kiểm decimate riêng.
    with pytest.raises(GuideBodyError, match="foldover|gấp ngược"):
        _build(smooth=bsr_observed_taubin(4.0), decimate=DecimateSpec(0.75, 0.05))
    r = _build(decimate=DecimateSpec(0.75, 0.05))
    c = r.checks
    assert c["decimation"]["faces_after"] <= 0.76 * c["decimation"]["faces_before"] or c["decimation"]["stopped_by"] != "target"
    assert c["post_process_dev_mm"] <= 0.2
    assert c["tolerance_mm"] == pytest.approx(B + c["post_process_dev_mm"], rel=5e-3)
    assert mesh_topology_report(r.vertices, r.faces).is_closed_manifold


def test_decimate_sphere_manifold_and_bound():
    v, f = icosphere(5.0, 4)
    r = decimate_quadric(v, f, keep_fraction=0.25, max_error_mm=0.5)
    rep = mesh_topology_report(r.vertices, r.faces)
    assert rep.is_closed_manifold and rep.euler_characteristic == 2
    assert r.faces_after <= 0.26 * len(f)
    assert np.abs(np.linalg.norm(r.vertices, axis=1) - 5.0).max() <= 0.03
    assert unsigned_distance_to_mesh(v, f, r.vertices).max() <= r.max_collapse_error_mm + 1e-9
    r2 = decimate_quadric(v, f, keep_fraction=0.1, max_error_mm=1e-4)   # cận quá chặt: dừng sớm, không lỗi
    assert r2.stopped_by in ("error_bound", "no_valid_collapse") and r2.faces_after > 0.5 * len(f)
    with pytest.raises(MeshDecimateError):
        decimate_quadric(v, f[:-1], keep_fraction=0.5, max_error_mm=0.1)


def test_min_wall_thickness_analytic():
    # vỏ cầu r in [5, 7]: độ dày = 2 tại mọi đỉnh (tia vào trong từ mặt ngoài; từ mặt trong tia hướng vào lõi: không thoát)
    vo, fo = icosphere(7.0, 3)
    vi, fi = icosphere(5.0, 3)
    v = np.vstack([vo, vi])
    f = np.vstack([fo, fi[:, ::-1] + len(vo)])
    t, per = min_wall_thickness(v, f, cap_mm=3.0, spacing_mm=0.2)
    assert t == pytest.approx(2.0, abs=0.05)
    t2, _ = min_wall_thickness(v, f, cap_mm=1.5, spacing_mm=0.2)
    assert t2 == pytest.approx(1.5)      # chặn ở cap


def test_signed_distance_grid_and_closest_point():
    v, f = icosphere(5.0, 4)
    o = np.array([-3.0, -3.0, 2.0])        # lưới chỉ phủ một phần cầu
    g = signed_distance_grid(v, f, origin=o, shape=(21, 21, 21), spacing_mm=0.3, band_mm=1.0)
    ax = [o[i] + 0.3 * np.arange(21) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    exact = np.linalg.norm(np.stack([X, Y, Z], axis=-1), axis=-1) - 5.0
    m = np.abs(exact) < 0.9
    assert m.sum() > 500
    assert np.abs(g.phi[m] - exact[m]).max() <= 0.02             # icosphere nội tiếp
    assert (g.phi[exact < -1.2] == pytest.approx(-1.0)) or np.all(g.phi[exact < -1.2] <= -0.99)
    with pytest.raises(Exception):
        signed_distance_grid(v, f, origin=o, shape=(2, 2, 2), spacing_mm=0.3, band_mm=1.0)
    # điểm gần nhất trên tam giác: đối chiếu hình học
    a = np.array([[0.0, 0, 0]]); b = np.array([[1.0, 0, 0]]); c = np.array([[0.0, 1, 0]])
    q = closest_point_on_triangles(np.array([[0.2, 0.2, 3.0]]), a, b, c)
    assert q[0] == pytest.approx([0.2, 0.2, 0.0])
    q = closest_point_on_triangles(np.array([[2.0, 2.0, 1.0]]), a, b, c)
    assert q[0] == pytest.approx([0.5, 0.5, 0.0])


# ------------------------------------------------------------------ audit K18R: F1, F2, F3, hugging hội tụ


def test_nonunit_axis_fail_closed_and_tolerance_is_parameter():
    import dataclasses
    base = _sleeve()
    for k in (0.5, 2.0):
        bad = dataclasses.replace(base, axis_lps=(0.0, 0.0, k))
        with pytest.raises(GuideBodyError, match="axis"):
            _build(sleeves=[bad])
    nan_ax = dataclasses.replace(base, axis_lps=(float("nan"), 0.0, 1.0))
    with pytest.raises(GuideBodyError, match="hữu hạn"):
        _build(sleeves=[nan_ax])
    # lệch 1e-3 bị từ chối khi tol 1e-6, được chấp nhận (và chuẩn hóa) khi tol 1e-2: tol là tham số
    slight = dataclasses.replace(base, axis_lps=(0.0, 0.0, 1.001))
    with pytest.raises(GuideBodyError, match="axis_unit_tol"):
        _build(sleeves=[slight])
    r = _build(sleeves=[slight], axis_unit_tol=1e-2)
    assert r.checks["axis_unit_tol"] == 1e-2


def test_independent_bore_probe_detects_material_on_axis():
    """Phép đo lỗ ĐỘC LẬP (số quấn, không dùng _rho): thân đặc quanh trục -> số quấn ~1; lỗ thông -> ~0."""
    from ivn.guide_body import _axis_probe_points, _winding_numbers
    sp = _sleeve()
    r = _build()
    probe = _axis_probe_points(sp, r.vertices, 0.5 * (r.checks["bore_radius_nominal_mm"][0] - r.checks["tolerance_mm"]), S)
    assert np.abs(_winding_numbers(probe, r.vertices, r.faces)).max() < 0.5          # lỗ thông
    v, f = _tooth()                                                                     # trục xuyên qua khối đặc
    import dataclasses
    through = dataclasses.replace(sp, bottom_center_lps=(0.0, 0.0, 4.0), axis_lps=(0.0, 0.0, 1.0))
    pr = _axis_probe_points(through, v, 0.5, S)
    assert np.abs(_winding_numbers(pr, v, f)).max() > 0.9                               # vật liệu trên trục bị bắt


def test_grid_bound_fraction_fail_closed():
    # cận lưới ~0.2175 mm; offset 0.4 -> tỉ lệ 0.54; thickness 2.0 -> 0.11
    with pytest.raises(GuideBodyError, match="max_grid_bound_fraction.*offset"):
        _build(max_grid_bound_fraction=0.25)
    with pytest.raises(GuideBodyError, match="max_grid_bound_fraction.*thickness"):
        _build(max_grid_bound_fraction=0.05, offset_mm=0.0)
    with pytest.raises(GuideBodyError, match="max_grid_bound_fraction"):
        _build(max_grid_bound_fraction=0.0)
    with pytest.raises(GuideBodyError, match="max_grid_bound_fraction"):
        _build(max_grid_bound_fraction=1.5)


def test_dense_sampling_not_worse_than_vertices_and_reported(small_result=None):
    # V2-135 per-iteration Taubin foldover gate refuses BSR smoothing on this phantom (see above): decimate only.
    r = _build(decimate=DecimateSpec(0.75, 0.05))
    c = r.checks
    assert c["n_dense_samples"] > 0
    assert c["min_gap_mm"] <= c["min_gap_vertices_only_mm"] + 1e-12     # mẫu dày đặc chỉ có thể giảm giá trị đo
    assert c["min_gap_mm"] >= OFF - c["tolerance_mm"]
    assert max(c["bore_axis_winding_max"]) <= 0.5


def test_surface_samples_dense_and_deterministic():
    from ivn.guide_body import _surface_samples
    V = np.array([[0.0, 0, 0], [4.0, 0, 0], [0, 4.0, 0]])
    F = np.array([[0, 1, 2]])
    p1, i1 = _surface_samples(V, F, 1.0)
    p2, _ = _surface_samples(V, F, 1.0)
    assert np.array_equal(p1, p2) and p1.shape[0] >= 9 and np.all(i1 == 0)
    # mọi điểm nằm trong tam giác, không trùng đỉnh
    assert np.all(p1[:, 2] == 0) and np.all(p1.sum(axis=1) <= 4.0 + 1e-12) and np.all(p1 >= -1e-12)
    for v in V:
        assert np.linalg.norm(p1 - v, axis=1).min() > 1e-9
    pc, _ = _surface_samples(V, F, 100.0)       # n=1 -> trọng tâm
    assert np.allclose(pc, V.mean(axis=0, keepdims=True))


def _hug_params(n_iter):
    return HugParams(reach_mm=0.5, target_gap_mm=OFF, max_iterations=n_iter, tol_mm=0.01, angle0_rad=0.349066,
                     angle_end_ratio=0.33, step_cap_factor=1.1, smooth_a=0.5, smooth_b=0.3, pull_a=0.8,
                     pull_b=0.2, ramp_rings=3)


def test_hugging_not_converged_flag_and_require_converged():
    # N=1: không thể hội tụ -> cờ converged=False, vẫn dựng được khi require_converged=False
    h = Hugger(_hug_params(1), require_converged=False)
    # V2-135 (6846a379): taubin_smooth tự chặn gập mặt trước hugging -> SmoothSpec gập phantom vẫn fail-closed.
    with pytest.raises(GuideBodyError, match="thân mỏng|foldover|gấp ngược"):
        _build(hugging=h, smooth=SmoothSpec(4, 0.5, -0.53))
    # Cờ hội tụ kiểm trên thân không qua làm mịn gập: hugging N=1 chạy thật, vẫn dựng được khi require_converged=False.
    r = _build(hugging=h)
    assert r.checks["hugging"]["converged"] is False and r.checks["hugging"]["exit_reason"] == "max_iterations"
    assert h.last.exit_reason == "max_iterations" and h.last.converged is False
    # require_converged=True -> fail closed
    h2 = Hugger(_hug_params(1), require_converged=True)
    with pytest.raises(GuideBodyError, match="hội tụ"):
        _build(hugging=h2)
    with pytest.raises(TypeError):
        Hugger(_hug_params(1))                       # require_converged bắt buộc
    with pytest.raises(HuggingError):
        Hugger(_hug_params(1), require_converged="yes")


# ------------------------------------------------------------------ K18c: vật mỏng hơn bước lưới lọt giữa hai lớp nút trong lòng lỗ


def _tri(*pts):
    return np.array(pts, float), np.array([[0, 1, 2]])


def test_min_rho_clipped_analytic():
    from ivn.guide_body import min_rho_clipped
    p0, u = np.zeros(3), np.array([0.0, 0.0, 1.0])
    v, f = _tri((-1, -1, 2), (1, -1, 2), (0, 1, 2))
    assert min_rho_clipped(v, f, p0, u, 0, 5) == 0.0                       # trục xuyên tam giác trong lát
    assert min_rho_clipped(v, f, p0, u, 3, 5) == np.inf                    # ngoài lát
    v, f = _tri((3, 0, 1), (4, 0, 1), (3, 1, 1))
    assert min_rho_clipped(v, f, p0, u, 0, 5) == pytest.approx(3.0)
    v, f = _tri((2, -1, -5), (2, 1, -5), (2, 0, 10))                       # tam giác dọc, cắt lát hai đầu
    assert min_rho_clipped(v, f, p0, u, 0, 5) == pytest.approx(2.0)
    v, f = _tri((1, 0, -1), (1, 0, 1), (5, 0, 1))                          # cắt mặt t=0
    assert min_rho_clipped(v, f, p0, u, 0, 5) == pytest.approx(1.0)


def _slab(c, half_xy, th):
    v, f = box((half_xy, half_xy, th / 2.0))
    return v + np.array(c, float), f


def _with_slab(c, half_xy, th):
    v, f = _tooth()
    sv, sf = _slab(c, half_xy, th)
    return np.vstack([v, sv]), np.vstack([f, sf + len(v)])


_FP_SLAB = lambda: FootprintSpec([(-8, -8), (7.5, -8), (7.5, 8), (-8, 8)], (0, 0, 0), (0, 0, 1), -6.0, 6.0)  # noqa: E731


@pytest.mark.parametrize("c,half,th,msg", [
    ((10.5, 0.0, 1.03), 0.5, 0.05, "giải phẫu chặn"),       # trên trục, dày 0.05 < spacing 0.25, lọt giữa hai lớp nút
    ((10.5, 0.0, 1.0), 0.5, 0.02, "giải phẫu chặn"),        # mỏng hơn nữa
    ((11.2, 0.0, 1.03), 0.4, 0.05, "giải phẫu chặn"),       # lệch trục nhưng nằm trong lòng lỗ
])
def test_thin_anatomy_phantom_in_bore_fail_closed(c, half, th, msg):
    v, f = _with_slab(c, half, th)
    with pytest.raises(GuideBodyError, match=msg):
        _build(v, f, footprint=_FP_SLAB())


def test_thin_phantom_outside_sleeve_segment_not_a_false_positive():
    # cùng tấm mỏng nhưng ở phía apex ngoài đoạn sleeve (z=7 > 4): lỗ khoan không bị chặn trong đoạn sleeve
    v, f = _with_slab((10.5, 0.0, 7.03), 0.5, 0.05)
    # kết quả có thể bị từ chối bởi lý do KHÁC (không phải lỗ khoan bị giải phẫu chặn) nhưng không phải thông báo này
    try:
        _build(v, f, footprint=_FP_SLAB())
    except GuideBodyError as exc:
        assert "giải phẫu chặn" not in str(exc)


def test_guide_bore_collapsed_by_postprocess_fail_closed():
    # hậu xử lý (hugging callable) kéo một vòng đỉnh thành lòng lỗ vào trục: phép đo liên tục/độc lập trên mesh guide bắt được
    sp = _sleeve()

    def collapse(vv, ff, ctx):
        out = vv.copy()
        m = (np.hypot(out[:, 0] - 10.5, out[:, 1]) < 3.0) & (np.abs(out[:, 2] - 1.0) < 0.2)
        out[m, 0] = 10.5 + 0.5 * (out[m, 0] - 10.5)       # co bán kính còn 1/2: lòng lỗ hẹp lại, không suy biến
        out[m, 1] = 0.5 * out[m, 1]
        return out

    with pytest.raises(GuideBodyError):          # bị chặn bởi cận độ lệch hậu xử lý hoặc phép đo lỗ: dù lý do nào cũng fail closed
        _build(sleeves=[sp], hugging=collapse)


# ------------------------------------------------------------------ K18c/R3: min_rho_clipped ở ca suy biến chính xác


def _ref_min_rho(tri, p0, u, t0, t1):
    """Tham chiếu độc lập: cắt đa giác theo lát (khoảng đóng) + khoảng cách đoạn-trục + xuyên trục."""
    def clip(poly, keep):
        out = []
        for i in range(len(poly)):
            A, B = poly[i], poly[(i + 1) % len(poly)]
            ta, tb = keep(A), keep(B)
            if ta >= 0:
                out.append(A)
            if (ta > 0 and tb < 0) or (ta < 0 and tb > 0):
                out.append(A + (B - A) * (ta / (ta - tb)))
        return out
    poly = [np.array(x, float) for x in tri]
    poly = clip(poly, lambda X: (X - p0) @ u - t0)
    if poly:
        poly = clip(poly, lambda X: t1 - (X - p0) @ u)
    if not poly:
        return np.inf

    def rho(P):
        w = P - p0
        return float(np.linalg.norm(w - (w @ u) * u))

    def seg(P, Q):
        d, w = Q - P, P - p0
        dp, wp = d - (d @ u) * u, w - (w @ u) * u
        den = dp @ dp
        lam = 0.0 if den == 0 else float(np.clip(-(wp @ dp) / den, 0, 1))
        return float(np.linalg.norm(wp + lam * dp))
    best = min(seg(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    nn = np.linalg.norm(n)
    if nn > 0 and abs((n / nn) @ u) > 1e-12:
        tau = ((n / nn) @ (tri[0] - p0)) / ((n / nn) @ u)
        if t0 - 1e-12 <= tau <= t1 + 1e-12:
            x = p0 + tau * u
            a, b, c = tri
            v0, v1, v2 = b - a, c - a, x - a
            d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
            D = d00 * d11 - d01 * d01
            if D != 0:
                bb, cc = (d11 * d20 - d01 * d21) / D, (d00 * d21 - d01 * d20) / D
                if bb >= -1e-12 and cc >= -1e-12 and bb + cc <= 1 + 1e-12:
                    return 0.0
    return best


def test_min_rho_clipped_vertex_on_slab_plane_and_coplanar():
    from ivn.guide_body import min_rho_clipped
    p0, u = np.zeros(3), np.array([0.0, 0.0, 1.0])
    # đỉnh nằm ĐÚNG trên mặt lát t=0 (ca fail-open của bản trước): tam giác (1,0,0),(3,0,2),(3,0,4) chạm lát [0,5] tại đỉnh/cạnh
    v, f = _tri((1, 0, 0), (3, 0, -2), (3, 0, -4))
    assert min_rho_clipped(v, f, p0, u, 0.0, 5.0) == pytest.approx(1.0)       # chỉ đỉnh (1,0,0) trong lát
    v, f = _tri((1, 0, 0), (3, 0, 2), (0.5, 1.0, -3))
    assert min_rho_clipped(v, f, p0, u, 0.0, 5.0) == pytest.approx(_ref_min_rho(v, p0, u, 0.0, 5.0))
    # tam giác đồng phẳng với mặt lát t=2 (nằm trọn trong mặt lát), trục xuyên / không xuyên
    v, f = _tri((-1, -1, 2), (2, -1, 2), (0, 2, 2))
    assert min_rho_clipped(v, f, p0, u, 2.0, 4.0) == 0.0
    v, f = _tri((2, 0, 2), (4, 0, 2), (2, 2, 2))
    assert min_rho_clipped(v, f, p0, u, 2.0, 4.0) == pytest.approx(2.0)
    assert min_rho_clipped(v, f, p0, u, 0.0, 2.0) == pytest.approx(2.0)       # mặt lát là biên trên
    assert min_rho_clipped(v, f, p0, u, 2.5, 4.0) == np.inf


def test_min_rho_clipped_lattice_fuzz_2000():
    from ivn.guide_body import min_rho_clipped
    rng = np.random.default_rng(20261210)
    nbad = 0
    n_diff = 0
    for _ in range(2000):
        tri = rng.integers(-3, 4, (3, 3)).astype(float)
        if np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) < 1e-9:
            continue
        u = rng.choice([-1, 0, 1], 3).astype(float)
        if not u.any():
            continue
        u /= np.linalg.norm(u)
        p0 = rng.integers(-2, 3, 3).astype(float)
        t0, t1 = sorted(rng.integers(-4, 5, 2) * 1.0)
        if t0 == t1:
            t1 += 1.0
        a = min_rho_clipped(tri, np.array([[0, 1, 2]]), p0, u, t0, t1)
        b = _ref_min_rho(tri, p0, u, t0, t1)
        # không được fail-open: a <= b (b là tham chiếu; ca đỉnh đúng trên mặt lát, tham chiếu có thể mất đỉnh vì nhiễu dấu phẩy động
        # 1e-17 nên a < b được phép và là hướng an toàn); a > b hoặc a = inf khi b hữu hạn = lỗi
        if np.isfinite(b) and (not np.isfinite(a) or a > b + 1e-9):
            nbad += 1
        if np.isfinite(a) and np.isfinite(b) and abs(a - b) > 1e-9 and a > b:
            nbad += 1
        if np.isfinite(a) != np.isfinite(b) or (np.isfinite(a) and abs(a - b) > 1e-9):
            n_diff += 1
    assert nbad == 0
    assert n_diff <= 20                  # khác biệt (hướng an toàn) chỉ ở ca chạm biên chính xác: hiếm


# ------------------------------------------------------------------ A11-26 (R-07 §3 W-1..W-4): độ dày chiếu vuông góc, không trả cap giả


def _plate(t, w=8.0, rot=None, shift=(0.0, 0.0, 0.0)):
    v = np.array([(x, y, z) for z in (-t / 2, t / 2) for y in (-w / 2, w / 2) for x in (-w / 2, w / 2)], dtype=np.float64)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    f = np.array([face for a, b, c, d in quads for face in ((a, b, c), (a, c, d))])
    if rot is not None:
        v = v @ rot.T
    return v + np.asarray(shift), f


def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = math.radians(deg)
    return np.eye(3) + math.sin(th) * k + (1 - math.cos(th)) * (k @ k)


def _measure(v, f, fail=2.6, **kw):
    st = {}
    t, per = min_wall_thickness(v, f, cap_mm=3.0, spacing_mm=0.25, fail_below_mm=fail, sample_spacing_mm=0.25, stats=st, **kw)
    return t, per, st


@pytest.mark.parametrize("t", [2.59, 0.4, 0.05, 0.0125, 0.01])
@pytest.mark.parametrize("fail", [2.6, None])
def test_thin_plate_and_membrane_exact(t, fail):
    v, f = _plate(t)
    m, per, st = _measure(v, f, fail)
    assert m == pytest.approx(t, abs=1e-9) and st["n_invalid"] == 0
    assert (st["n_sub_eps"] > 0) == (t < 0.05 * 0.25)        # màng mỏng hơn 0.05*spacing: đo thật, không bỏ hit


@pytest.mark.parametrize("deg", [30.0, 60.0])
@pytest.mark.parametrize("t", [0.01, 1.0, 2.59, 2.61])
def test_tilted_plate_perpendicular_thickness(deg, t):
    v, f = _plate(t, rot=_rot((1.0, 0.3, 0.0), deg), shift=(40.0, -30.0, 55.0))
    m, _, st = _measure(v, f)
    assert m == pytest.approx(t, abs=1e-9) and st["n_invalid"] == 0


@pytest.mark.parametrize("seed", range(8))
def test_random_pose_plate_both_gate_modes(seed):
    rng = np.random.default_rng(seed)
    t = float(rng.uniform(0.02, 2.95))
    v, f = _plate(t, w=float(rng.uniform(6.0, 14.0)), rot=_rot(rng.normal(size=3), float(rng.uniform(0, 180))),
                  shift=rng.uniform(-80, 80, 3))
    for fast in (False, True):
        m, _, st = _measure(v, f, fail_fast=fast)
        assert m == pytest.approx(t, abs=1e-8) and st["n_invalid"] == 0
        assert (m < 2.6) == (t < 2.6)


def test_inverted_surface_is_invalid_never_cap():
    v, f = _plate(1.0)
    m, per, st = _measure(v, f[:, ::-1])              # pháp tuyến hướng vào: mọi tia đi ra ngoài vật rắn
    assert st["n_invalid"] > 0 and m < 3.0 and not np.any(per >= 3.0)


def test_wedge_20_degrees_keeps_legacy_retry_and_counts_nothing_invalid():
    # lăng trụ nêm 20°: mặt xiên không phải "thành đối diện" (> 16°) nên vẫn được đo lại như K18, không khóa cứng số mỏng ở mép
    h = 8.0 * math.tan(math.radians(20.0))
    v = np.array([(0, 0, 0), (8, 0, 0), (8, 0, h), (0, 6, 0), (8, 6, 0), (8, 6, h)], float)
    f = np.array([(0, 1, 2), (3, 5, 4), (0, 3, 4), (0, 4, 1), (1, 4, 5), (1, 5, 2), (0, 2, 5), (0, 5, 3)])
    assert mesh_topology_report(v, f).is_closed_manifold
    st = {}
    m, _ = min_wall_thickness(v, f, cap_mm=3.0, spacing_mm=0.25, fail_below_mm=2.6, stats=st)      # chỉ đỉnh
    assert m >= 2.6 - 1e-9 and st["n_invalid"] == 0


@pytest.mark.parametrize("angle,spacing", [(0., .1), (35., .23), (79., .32)])
def test_rounded_housing_has_exact_end_planes_and_radial_allowance(angle, spacing):
    from ivn.guide_body import _housing_field

    rotation = _rot((1., 2., 3.), angle)
    up, radial = -rotation[:, 2], rotation[:, 0]
    plan = ImplantPlan("standard", 4., 10., (11., -8., 3.), tuple(-up), "none")
    sp = place_sleeve(plan, SleeveSpec(3., 10., 7., 1.))
    e = 1.1 * spacing
    r, h = 5., 7.
    # Quarter circle in a section through the axis. Flat annulus stays at
    # both design planes, and the outside wall grows by e only radially.
    q = e / math.sqrt(2.)
    samples = [(r, 0.), (r + q, e - q), (r + e, h/2), (r + q, h - e + q),
               (r, h), (r - e, h + e), (r - e, -e), (r, h/2)]
    p = np.array([sp.bottom_center_lps + x * radial + z * up for x, z in samples])
    np.testing.assert_allclose(_housing_field(p, sp, e), [0., 0., 0., 0., 0., e, e, -e], atol=1e-12)
    assert _housing_field(p[2:3], sp, 0.)[0] == pytest.approx(e)


def test_opening_smoothing_preserves_plane_and_rounds_fold():
    from ivn.guide_body import _smooth_opening

    s = .2
    x, y, z = np.mgrid[-9:10, -9:10, -9:10] * s
    for plane in (z, (x + z) / math.sqrt(2.)):
        smooth = _smooth_opening(plane, s)
        np.testing.assert_allclose(smooth[np.abs(plane) < 1e-12], 0., atol=1e-12)
    folded = z - np.abs(x)
    smooth = _smooth_opening(folded, s)
    # A symmetric right-angle crease has a jump of 2 in its x-derivative.
    assert abs(np.diff(smooth[8:11, 9, 9], n=2)[0]) < s
    assert smooth[9, 9, 9] < 0.

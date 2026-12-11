"""P-01 / B01: khớp bộ ba kiểu BSR (d^2, mọi hoán vị đỉnh, hai cặp pháp tuyến <= 45 độ). Đáp án giải tích; 100% synthetic."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.reg_init_triplet import (
    TripletInitError, _bsr_match, _kabsch_batch, _pair_ang, _triplet_descriptors, triplet_initial_pose,
)
from tests.test_reg_init_triplet import KW, _case, _mat_err

Z = np.array([0.0, 0.0, 1.0])
BIG = dict(min_e=1.0, max_e=1e6, ang_tol=45.0, k_cap=64)


def _tri(a, b, c):
    """Ba điểm có độ dài cạnh (v0v1, v1v2, v2v0) = (a, b, c): v0 ở gốc, v1 trên trục x."""
    x2 = (a * a + c * c - b * b) / (2 * a)
    y2 = np.sqrt(c * c - x2 * x2)
    return np.array([[0.0, 0.0, 0.0], [a, 0.0, 0.0], [x2, y2, 0.0]])


def _moved(p, seed=1):
    rot = Rotation.from_rotvec(np.array([0.4, -0.7, 0.5]) * (1.0 + seed)).as_matrix()
    return p @ rot.T + np.array([5.0, -2.0, 9.0]), rot


def _same_normals():
    return np.tile(Z, (3, 1))


def _n_matches(src, dst, tau, sn=None, dn=None, **kw):
    sn = _same_normals() if sn is None else sn
    dn = _same_normals() if dn is None else dn
    a = dict(BIG, **kw)
    out = _bsr_match(src, sn, dst, dn, tau, a["min_e"], a["max_e"], a["ang_tol"], a["k_cap"])
    return out


@pytest.mark.parametrize("sides,expected", [((30.0, 40.0, 50.0), 1),      # scalene: chỉ ánh xạ đồng nhất
                                            ((40.0, 40.0, 30.0), 2),       # cân: 2 ánh xạ (đổi hai đỉnh cạnh bằng nhau)
                                            ((40.0, 40.0, 40.0), 6)])      # đều: cả 6 hoán vị
def test_all_vertex_mappings_counted_by_triangle_symmetry(sides, expected):
    dst = _tri(*sides)
    src, _ = _moved(dst)
    a, b, n, _, why = _n_matches(src, dst, tau=1.0)
    assert why == "" and n == expected and a.shape == (expected, 3) and b.shape == (expected, 3)
    # Mỗi ánh xạ trả về là phép khớp ĐÚNG hình học (ba cạnh trùng khít) và nhận được bằng Kabsch với sai số ~0.
    for ai, bi in zip(a, b):
        rot, trn = _kabsch_batch(src[ai][None], dst[bi][None])
        assert np.allclose(rot[0] @ src[ai].T + trn[0][:, None], dst[bi].T, atol=1e-9)
    # Số ánh xạ phân biệt = expected (không lặp)
    assert len({tuple(r) for r in a}) == expected


def test_tau_is_tol_squared_on_d2_strict_less_than():
    # d2 đích = (9, 16, 25) (cạnh 3,4,5). Nguồn có d2 cạnh đầu = 9 + delta; tol=1 -> tau=1: khớp iff delta < 1 (nghiêm ngặt).
    dst = _tri(3.0, 4.0, 5.0)
    for delta, hit in ((0.9999, True), (1.0001, False), (-0.9999, True), (-1.0001, False)):
        src = _tri(np.sqrt(9.0 + delta), 4.0, 5.0)
        # nguồn không được biến đổi cứng ở đây (đã đủ: bất biến); chạy qua với min_e nhỏ
        n = _n_matches(src, dst, tau=1.0 ** 2, min_e=0.5)[2]
        assert (n >= 1) is hit, (delta, n)


def test_tolerance_is_on_squared_distance_not_linear():
    # tol=3 -> tau=9. Cạnh dài 30: d2 lệch ~ 2*30*dL. dL=0.1 -> 6.01 < 9 khớp; dL=0.2 -> 12.04 > 9 không khớp
    # (so tuyến tính với dung sai 3 mm thì CẢ HAI đều khớp: đây chính là khác biệt bsr_d2 vs ivn_edge).
    dst = _tri(30.0, 40.0, 50.0)
    assert _n_matches(_tri(30.1, 40.0, 50.0), dst, tau=9.0)[2] == 1
    assert _n_matches(_tri(30.2, 40.0, 50.0), dst, tau=9.0)[2] == 0
    # cạnh ngắn cùng dL=0.2 vẫn khớp (dung sai hiệu dụng tol^2/(2d) lớn hơn khi d nhỏ)
    short = _tri(3.0, 4.0, 5.0)
    assert _n_matches(_tri(3.2, 4.0, 5.0), short, tau=9.0, min_e=0.5)[2] >= 1


def test_normal_checks_use_exactly_two_pairs_and_45_degree_bound():
    dst = _tri(30.0, 40.0, 50.0)
    src, _ = _moved(dst)

    def normals(angles_deg):  # pháp tuyến quay quanh x theo từng góc
        return np.stack([Rotation.from_rotvec([np.radians(g), 0, 0]).apply(Z) for g in angles_deg])

    dn = normals([0.0, 0.0, 0.0])                       # mọi góc cặp = 0
    # nguồn: góc cặp (v0,v1)=40, (v1,v2)=40, (v2,v0)=80. Hai cặp đầu lệch 40 <= 45; cặp thứ ba lệch 80 KHÔNG được kiểm.
    sn = normals([0.0, 40.0, 80.0])
    assert _n_matches(src, dst, 1.0, sn=sn, dn=dn)[2] == 1
    # nâng cặp (v0,v1) lên 46: bị loại; 44: nhận (biên 45 độ)
    assert _n_matches(src, dst, 1.0, sn=normals([0.0, 46.0, 50.0]), dn=dn)[2] == 0
    assert _n_matches(src, dst, 1.0, sn=normals([0.0, 44.0, 50.0]), dn=dn)[2] == 1
    # cặp (v1,v2) lệch 46: loại
    assert _n_matches(src, dst, 1.0, sn=normals([0.0, 20.0, 66.0]), dn=dn)[2] == 0
    # Mô tả BSR chỉ có HAI cột góc (v0v1, v1v2); cặp thứ ba (v2v0) không tồn tại trong kiểm tra.
    assert _pair_ang(sn, np.array([[0, 1, 2]])).shape == (1, 2)
    assert _pair_ang(sn, np.array([[0, 1, 2]]))[0] == pytest.approx([40.0, 40.0])


def test_near_isosceles_one_mapping_misses_but_all_mappings_hit():
    # Tam giác gần đều (cạnh 40.0, 40.3, 39.8); nhiễu 0.4 mm ở nguồn đảo thứ tự cạnh khi sắp tăng dần.
    dst = _tri(40.0, 40.3, 39.8)
    noisy = dst + np.array([[0.0, 0.0, 0.0], [0.0, 0.4, 0.0], [0.3, -0.2, 0.0]])
    src, rot = _moved(noisy)
    # (1) Biến thể một ánh xạ: đỉnh đánh số theo cạnh đối diện tăng dần => tương ứng đỉnh-đỉnh SAI khi thứ tự cạnh đảo.
    sv, ss = _triplet_descriptors(src, 1.0, 1e6)
    dv, ds = _triplet_descriptors(dst, 1.0, 1e6)
    assert not np.array_equal(sv, dv), "ca dựng chưa đảo thứ tự cạnh: không phản ánh lỗi một-ánh-xạ"
    # (2) BSR: mọi hoán vị => trong các ánh xạ trả về có ánh xạ đúng (đồng nhất i -> i).
    a, b, n, _, why = _n_matches(src, dst, tau=60.0)   # tau = 60 mm^2 (tol ~ 7.7 mm)
    assert why == "" and n >= 1
    ident = [i for i in range(len(a)) if np.array_equal(a[i], b[i])]
    assert len(ident) == 1, "ánh xạ đúng (i -> i) phải có mặt đúng một lần"
    rr, tt = _kabsch_batch(src[a[ident[0]]][None], dst[b[ident[0]]][None])
    # Kabsch trên ánh xạ đúng khôi phục phép biến đổi nguồn->đích tới sai số nhiễu 0.4 mm
    back = src @ rr[0].T + tt[0]
    assert np.max(np.linalg.norm(back - dst, axis=1)) < 0.6
    # Ánh xạ của biến thể một-ánh-xạ (sv[0] <-> dv[0]) KHÔNG phải ánh xạ đúng:
    assert not np.array_equal(sv[0], dv[0])


def test_degenerate_and_empty_inputs_fail_closed():
    line = np.array([[0.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0]])
    n = _n_matches(line, line, tau=100.0)[2]
    assert n == 0                                         # thẳng hàng bị loại (bảo vệ ImplantVN)
    far = _n_matches(_tri(30, 40, 50), _tri(30, 40, 50), tau=1.0, min_e=500.0)
    assert far[2] == 0 and far[4] != ""


def test_public_api_requires_match_tol_and_known_method_and_default_is_bsr():
    src, sn, dst, dn, _, _ = _case(90.0)
    kw = {k: v for k, v in KW.items() if k != "method"}
    with pytest.raises(TripletInitError):
        triplet_initial_pose(src, sn, dst, dn, **kw)                      # mặc định bsr: thiếu match_tol_mm
    with pytest.raises(TripletInitError):
        triplet_initial_pose(src, sn, dst, dn, method="khong_co", match_tol_mm=10.0, **kw)
    with pytest.raises(TripletInitError):
        triplet_initial_pose(src, sn, dst, dn, match_tol_mm=-1.0, **kw)
    with pytest.raises(TripletInitError):
        triplet_initial_pose(src, sn, dst, dn, match_tol_mm=10.0, max_matches_per_triplet=0, **kw)
    r = triplet_initial_pose(src, sn, dst, dn, match_tol_mm=14.0, **kw)
    assert r.method == "bsr_d2_perm"


@pytest.mark.parametrize("angle", [60.0, 150.0])
def test_bsr_recovers_known_rigid_transform_on_phantom(angle):
    src, sn, dst, dn, r, t = _case(angle)
    kw = {k: v for k, v in KW.items() if k != "method"}
    res = triplet_initial_pose(src, sn, dst, dn, match_tol_mm=14.0, **kw)
    assert res.ok and res.method == "bsr_d2_perm"
    assert np.linalg.det(res.transform[:3, :3]) == pytest.approx(1.0, abs=1e-9)
    assert _mat_err(res, r, t) < 4.0
    again = triplet_initial_pose(src, sn, dst, dn, match_tol_mm=14.0, **kw)
    assert np.array_equal(again.transform, res.transform)                  # tất định
    old = triplet_initial_pose(src, sn, dst, dn, **KW)                     # biến thể cũ vẫn gọi được
    assert old.method == "ivn_edge_1map" and old.ok


def test_bsr_fail_closed_on_unrelated_clouds():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 30.0, (400, 3))
    b = rng.normal(0, 30.0, (400, 3)) * np.array([1.0, 2.0, 0.5])
    an = a / np.linalg.norm(a, axis=1, keepdims=True)
    bn = b / np.linalg.norm(b, axis=1, keepdims=True)
    kw = {k: v for k, v in KW.items() if k != "method"}
    res = triplet_initial_pose(a, an, b, bn, match_tol_mm=14.0, **kw)
    assert not res.ok and np.array_equal(res.transform, np.eye(4)) and res.candidates == ()

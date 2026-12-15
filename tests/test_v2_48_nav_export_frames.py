"""V2-48: kiểm chứng khung tọa độ / SE(3) / image_position / khứ hồi của xuất XNav + Navident NGHIÊN CỨU.

Dữ liệu SYNTHETIC (đáp án giải tích + ngẫu nhiên có seed). Hai ca thật ``real_lower``/``real_upper`` chỉ được đọc affine + kích thước
(nếu có bundle tại ``IMPLANTVN_DEMO_BUNDLE_DIR``) ở mức nhẹ; kiểm đầy đủ trên ca thật nằm ở ``scripts/slicer_nav_export_check.py``.
Dung sai 1e-6 mm / 1e-6 deg là dung sai khứ hồi số học, không phải ngưỡng lâm sàng.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import nav_export as nav
from ivn import xnav_case_export as xce
from ivn.review import Artifact, ReviewError, ReviewGraph

TOL_MM = 1e-6
TOL_DEG = 1e-6
IP_ANISO = (12.5, -340.25, 77.125)
SHA = "a" * 64


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _plan(p, a, *, fdi=46, iid="i1", extra=None):
    ims = [nav.make_implant(id=iid, fdi=fdi, platform_lps=tuple(p), apex_lps=tuple(a), diameter_mm=4.0)]
    if extra is not None:
        ims.append(nav.make_implant(id="i2", fdi=extra[0], platform_lps=tuple(extra[1]), apex_lps=tuple(extra[2]), diameter_mm=3.5))
    return nav.make_plan(nav.make_image(volume_sha256=SHA), ims, source="synthetic")


def _random_pose(rng):
    p = rng.uniform(-150, 150, 3)
    u = _unit(rng.normal(size=3))
    return p, p + u * rng.uniform(6.0, 18.0)


def _decode(x, ip, k=0):
    r = x["implants"][k]
    return nav.xnav_decode_matrix(r["transform"]["data"], image_position=ip, length_mm=r["length"])


# ------------------------------------------------------------------ SE(3) equivariance + roundtrip


@pytest.mark.parametrize("seed", [1, 48, 2026])
def test_se3_equivariance_of_export(seed):
    rng = np.random.default_rng(seed)
    ip = IP_ANISO
    for rot, t in zip(Rotation.random(12, random_state=rng), rng.uniform(-80, 80, (12, 3))):
        p, a = _random_pose(rng)
        x0 = nav.xnav_export_dict(_plan(p, a), image_position=ip)
        x1 = nav.xnav_export_dict(_plan(rot.apply(p) + t, rot.apply(a) + t), image_position=ip)
        d0, d1 = _decode(x0, ip), _decode(x1, ip)
        np.testing.assert_allclose(d1["platform_lps"], rot.apply(d0["platform_lps"]) + t, atol=1e-9, rtol=0)
        np.testing.assert_allclose(d1["apex_lps"], rot.apply(d0["apex_lps"]) + t, atol=1e-9, rtol=0)
        assert nav.axis_angle_deg(d1["axis_lps"], rot.apply(d0["axis_lps"])) <= TOL_DEG
        C0 = np.reshape(x0["implants"][0]["transform"]["data"], (4, 4))
        C1 = np.reshape(x1["implants"][0]["transform"]["data"], (4, 4))
        np.testing.assert_allclose(C1[:3, 2], rot.apply(C0[:3, 2]), atol=1e-12, rtol=0)     # trục z XNav = -axis
        np.testing.assert_allclose(C1[:3, 3] - ip, rot.apply(C0[:3, 3] - ip) + t, atol=1e-9, rtol=0)


def test_image_position_is_pure_translation_of_c():
    p, a = np.array([5.0, -7.0, 3.0]), np.array([9.0, -1.0, -8.0])
    c0 = np.reshape(nav.xnav_export_dict(_plan(p, a), image_position=(0, 0, 0))["implants"][0]["transform"]["data"], (4, 4))
    c1 = np.reshape(nav.xnav_export_dict(_plan(p, a), image_position=IP_ANISO)["implants"][0]["transform"]["data"], (4, 4))
    np.testing.assert_allclose(c1[:3, :3], c0[:3, :3], atol=0, rtol=0)
    np.testing.assert_allclose(c1[:3, 3] - c0[:3, 3], IP_ANISO, atol=1e-12, rtol=0)


_AXES = [(0, 1, 0), (0, -1, 0), (0.0, 0.95, 0.31225), (1, 0, 0), (0, 0, -1), (0, 0, 1), (1, 1, 1), (-0.3, 0.9, -0.1)]


@pytest.mark.parametrize("axis", _AXES)
@pytest.mark.parametrize("ip", [(0, 0, 0), IP_ANISO, (5e4, -5e4, 9.9e4)])
def test_roundtrip_platform_apex_axis_axes_and_image_positions(axis, ip):
    p = np.array([13.25, -4.5, 61.0])
    a = p + _unit(axis) * 11.5
    plan = _plan(p, a)
    xnav = nav.xnav_export_dict(plan, image_position=ip)       # đã tự kiểm khứ hồi bên trong
    ident = nav.navident_research_dict(plan)
    rep = nav.xnav_roundtrip_report(plan, xnav, ident, image_position=ip)
    assert rep["passed"] and rep["navident_checked"] and rep["status"] == "ESTIMATED"
    for k in ("platform_mm", "apex_mm", "navident_platform_mm", "navident_apex_mm"):
        assert rep[k] <= TOL_MM, k
    for k in ("axis_deg", "navident_axis_deg"):
        assert rep[k] <= TOL_DEG, k
    d = _decode(xnav, ip)
    assert np.linalg.norm(np.subtract(d["platform_lps"], p)) <= TOL_MM and np.linalg.norm(np.subtract(d["apex_lps"], a)) <= TOL_MM
    assert nav.axis_angle_deg(d["axis_lps"], a - p) <= TOL_DEG


@pytest.mark.parametrize("seed", [7, 48])
def test_roundtrip_random_two_implants(seed):
    rng = np.random.default_rng(seed)
    for _ in range(20):
        p1, a1 = _random_pose(rng)
        p2, a2 = _random_pose(rng)
        plan = _plan(p1, a1, extra=(36, p2, a2))
        ip = tuple(rng.uniform(-300, 300, 3))
        rep = nav.xnav_roundtrip_report(plan, nav.xnav_export_dict(plan, image_position=ip),
                                        nav.navident_research_dict(plan), image_position=ip)
        assert rep["n_implants"] == 2 and rep["platform_mm"] <= TOL_MM and rep["axis_deg"] <= TOL_DEG


def test_navident_collar_apex_analytic():
    # M = [x|y|z|t] với y = (0,0,1) (trục thân), t = (1,2,3): P1 = t + y, apex = t - y·L
    M = nav.bsp_matrix((1, 2, 3), (0, 0, 1), (1, 0, 0), (0, 0, 0))
    collar, apex = nav.navident_collar_apex(M, 10.0)
    assert collar == (1.0, 2.0, 3.0) and apex == (1.0, 2.0, -7.0)


def test_axis_angle_is_accurate_for_tiny_angles():
    u = np.array([0.0, 0.0, 1.0])
    ang = 3e-7
    v = np.array([np.sin(np.radians(ang)), 0.0, np.cos(np.radians(ang))])
    assert nav.axis_angle_deg(u, v) == pytest.approx(ang, rel=1e-9)
    assert nav.axis_angle_deg(u, -u) == pytest.approx(180.0)


# ------------------------------------------------------------------ fail-closed: SE(3)


def _good_M():
    return nav.bsp_matrix((1.0, 2.0, 3.0), (0, 1, 0), (0, 0, 1), (0, 0, 0))


def _reflect():
    m = _good_M()
    m[:3, 0] *= -1
    return m


def _scaled(s):
    m = _good_M()
    m[:3, :3] *= s
    return m


def _nan():
    m = _good_M()
    m[0, 3] = np.nan
    return m


def _inf():
    m = _good_M()
    m[1, 1] = np.inf
    return m


def _zero_col():
    m = _good_M()
    m[:3, 1] = 0
    return m


def _rank2():
    m = _good_M()
    m[:3, 0] = m[:3, 1]
    return m


def _shear():
    m = _good_M()
    m[:3, 0] += 1e-3 * m[:3, 1]
    return m


def _bad_last_row():
    m = _good_M()
    m[3, 0] = 1e-6
    return m


@pytest.mark.parametrize("make,match", [
    (_reflect, "det"), (lambda: _scaled(1.1), "scale"), (lambda: _scaled(0.9), "scale"), (_nan, "NaN"), (_inf, "NaN"),
    (_zero_col, "suy biến"), (_rank2, "suy biến"), (_shear, "trực chuẩn|scale"), (_bad_last_row, "hàng cuối"),
    (lambda: np.eye(3), "4x4"), (lambda: None, "4x4|số"), (lambda: [[1, 2], [3, 4]], "4x4"), (lambda: "abc", "số|4x4"),
])
def test_validate_se3_fail_closed(make, match):
    with pytest.raises(nav.NavExportError, match=match):
        nav.validate_se3(make(), "T")


def test_validate_se3_accepts_proper_rigid():
    rng = np.random.default_rng(3)
    for rot, t in zip(Rotation.random(20, random_state=rng), rng.uniform(-500, 500, (20, 3))):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = rot.as_matrix(), t
        np.testing.assert_array_equal(nav.validate_se3(m), m)


@pytest.mark.parametrize("make", [_reflect, lambda: _scaled(1.1), _nan, _inf, _zero_col, _rank2, _shear])
def test_xnav_decode_rejects_bad_transform(make):
    M = make()
    with np.errstate(all="ignore"):
        C = M @ np.asarray(nav.XNAV_AXIS_SWAP_B)
    with pytest.raises(nav.NavExportError):
        nav.xnav_decode_matrix(C.reshape(-1).tolist(), image_position=(0, 0, 0), length_mm=10.0)


@pytest.mark.parametrize("data,length", [
    (list(range(15)), 10.0), (list(range(17)), 10.0), (None, 10.0), ("x" * 16, 10.0),
    (np.eye(4).reshape(-1).tolist(), None), (np.eye(4).reshape(-1).tolist(), -1.0), (np.eye(4).reshape(-1).tolist(), float("nan")),
])
def test_xnav_decode_rejects_malformed_inputs(data, length):
    with pytest.raises(nav.NavExportError):
        nav.xnav_decode_matrix(data, image_position=(0, 0, 0), length_mm=length)


def _broken_implant(**changes):
    im = _plan((0.0, 0.0, 0.0), (0.0, 0.0, -10.0)).implants[0]
    return replace(im, **changes)


@pytest.mark.parametrize("changes", [
    {"matrix_4x4": None}, {"matrix_4x4": tuple(tuple(float("nan") for _ in range(4)) for _ in range(4))},
    {"matrix_4x4": tuple(tuple(1.1 * v if i == 1 and c < 3 else v for c, v in enumerate(r)) for i, r in
                         enumerate(_plan((0.0, 0.0, 0.0), (0.0, 0.0, -10.0)).implants[0].matrix_4x4))},   # scale cột y = 1.1
    {"axis_lps": (0.0, 0.0, -1.1)}, {"axis_lps": (float("nan"), 0.0, -1.0)}, {"axis_lps": (0.0, 0.0, 0.0)},
])
def test_xnav_implant_matrix_rejects_tampered_implant(changes):
    with pytest.raises(nav.NavExportError):
        nav.xnav_implant_matrix(_broken_implant(**changes), image_position=(0, 0, 0))


def test_xnav_implant_matrix_does_not_reject_valid_orthogonal_column():
    # cột y = (0,1,0) ⟂ trục (0,0,-1): vẫn là SE(3) hợp lệ, không được từ chối oan
    im = _broken_implant(matrix_4x4=tuple(tuple(r) for r in np.eye(4).tolist()))
    C = nav.xnav_implant_matrix(im, image_position=(0, 0, 0))
    assert C.shape == (4, 4) and abs(np.linalg.det(C[:3, :3]) - 1.0) < 1e-12


def test_xnav_implant_matrix_rejects_roll_column_parallel_to_axis():
    im = _broken_implant(matrix_4x4=tuple(tuple(r) for r in np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]]).tolist()))     # cột y = (0,0,1) // trục
    with pytest.raises(nav.NavExportError):
        nav.xnav_implant_matrix(im, image_position=(0, 0, 0))


# ------------------------------------------------------------------ fail-closed: image_position


@pytest.mark.parametrize("bad", [None, (float("nan"), 0, 0), (0, float("inf"), 0), (0, 0, float("-inf")), (1, 2), (1, 2, 3, 4),
                                 (True, 0, 0), ("a", "b", "c"), 5, (1e6, 0, 0), (0, -1.0000001e5, 0)])
def test_image_position_fail_closed(bad):
    with pytest.raises(nav.NavExportError):
        nav.validate_image_position(bad)
    plan = _plan((0.0, 0.0, 0.0), (0.0, 0.0, -10.0))
    with pytest.raises(nav.NavExportError):
        nav.xnav_export_dict(plan, image_position=bad)


def test_image_position_required_keyword_is_never_defaulted():
    plan = _plan((0.0, 0.0, 0.0), (0.0, 0.0, -10.0))
    with pytest.raises(TypeError):
        nav.xnav_export_dict(plan)
    assert nav.validate_image_position((1e5, -1e5, 0)) == (1e5, -1e5, 0.0)


def test_preset_with_nan_or_missing_position_is_rejected(tmp_path):
    good = json.loads(xce.PRESET_PATH.read_text(encoding="utf-8"))
    for name, value in (("nan", [float("nan"), 0, 0]), ("short", [1, 2]), ("huge", [1e9, 0, 0])):
        d = copy.deepcopy(good)
        d["values"]["xnav.image_position_mm"]["value"] = value
        f = tmp_path / f"{name}.json"
        f.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(nav.NavExportError):
            xce.load_xnav_image_position(f)
    d = copy.deepcopy(good)
    d["values"]["xnav.image_position_mm"].pop("value")
    (tmp_path / "missing.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(nav.NavExportError):
        xce.load_xnav_image_position(tmp_path / "missing.json")


# ------------------------------------------------------------------ DICOM geometry <-> CBCT_LPS


def _affine(spacing, rot, origin):
    m = np.eye(4)
    m[:3, :3] = rot @ np.diag(spacing)
    m[:3, 3] = origin
    return m


def _tilt_x(deg):
    return Rotation.from_euler("x", deg, degrees=True).as_matrix()


def test_dicom_geometry_gantry_tilt_analytic():
    th = np.radians(20.0)
    aff = _affine((0.25, 0.3, 0.5), _tilt_x(20.0), (-40.5, 10.25, 7.0))
    g = nav.dicom_geometry_from_affine(aff)
    np.testing.assert_allclose(g["image_orientation_patient"], [1, 0, 0, 0, np.cos(th), np.sin(th)], atol=1e-15)
    np.testing.assert_allclose(g["slice_normal_lps"], [0, -np.sin(th), np.cos(th)], atol=1e-15)
    np.testing.assert_allclose(g["pixel_spacing_mm"], [0.3, 0.25], atol=1e-15, rtol=0)
    assert g["slice_spacing_mm"] == pytest.approx(0.5, abs=1e-15) and g["image_position_patient_mm"] == [-40.5, 10.25, 7.0]
    assert g["normal_deviation"] < 1e-15


@pytest.mark.parametrize("seed", [0, 5, 48])
def test_dicom_geometry_roundtrip_voxel_corners(seed):
    rng = np.random.default_rng(seed)
    shape = np.array([640, 560, 320])
    for rot in Rotation.random(10, random_state=rng):
        aff = _affine(rng.uniform(0.1, 0.8, 3), rot.as_matrix(), rng.uniform(-200, 200, 3))
        aff2 = nav.affine_from_dicom_geometry(nav.dicom_geometry_from_affine(aff))
        corners = np.array([[i, j, k, 1.0] for i in (0, shape[0] - 1) for j in (0, shape[1] - 1) for k in (0, shape[2] - 1)])
        err = np.max(np.linalg.norm((aff @ corners.T - aff2 @ corners.T)[:3], axis=0))
        assert err <= TOL_MM, err


def _aff_ok():
    return _affine((0.3, 0.3, 0.3), np.eye(3), (0, 0, 0))


@pytest.mark.parametrize("make,match", [
    (lambda: _aff_ok() @ np.diag([1.0, 1.0, -1.0, 1.0]), "det"),
    (lambda: np.where(np.eye(4) == 1, np.nan, 0.0), "NaN"),
    (lambda: _affine((0.3, 0.0, 0.3), np.eye(3), (0, 0, 0)), "suy biến"),
    (lambda: np.vstack([_aff_ok()[:3], [0, 0, 0, 2.0]]), "hàng cuối"),
    (lambda: _aff_ok()[:3, :3], "4x4"),
])
def test_dicom_geometry_fail_closed(make, match):
    with pytest.raises(nav.NavExportError, match=match):
        nav.dicom_geometry_from_affine(make())


def test_dicom_geometry_rejects_shear_but_allows_dicom_text_precision():
    aff = _aff_ok()
    sheared = aff.copy()
    sheared[:3, 0] += 1e-3 * aff[:3, 1]
    with pytest.raises(nav.NavExportError, match="trực chuẩn"):
        nav.dicom_geometry_from_affine(sheared)
    noisy = _affine((0.3, 0.3, 0.3), _tilt_x(15.0), (0, 0, 0))
    noisy[:3, :3] += np.random.default_rng(1).normal(0, 1e-8, (3, 3))      # IOP in ra 8 chữ số
    assert nav.dicom_geometry_from_affine(noisy)["normal_deviation"] < 1e-6


def _export_kwargs(tmp_path, affine, p=(2.0, 3.0, 4.0), axis=(0.1, -0.2, -1.0), **kw):
    vol = np.zeros((6, 7, 8), np.int16)            # (k, j, i)
    return dict(dest_dir=tmp_path / "out", case_id="synthetic", site_fdi=46, volume=vol, implant_id="doctor-placed",
                platform_lps=p, axis_lps=axis, diameter_mm=4.1, length_mm=10.0, image_affine_lps=affine, **kw)


def test_export_gantry_tilt_package_roundtrips_from_disk(tmp_path):
    aff = _affine((0.25, 0.3, 0.5), _tilt_x(20.0), (-40.5, 10.25, 7.0))
    files = xce.export_xnav_research(**_export_kwargs(tmp_path, aff))
    rep = xce.verify_xnav_research_package(tmp_path / "out")
    assert rep["passed"] and rep["navident_checked"] and rep["platform_mm"] <= TOL_MM and rep["axis_deg"] <= TOL_DEG
    assert set(rep["tar_members"]) == {xce.NAV_PLAN_NAME, xce.XNAV_JSON_NAME, xce.LABEL_NAME}
    x = json.loads(files[xce.XNAV_JSON_NAME].read_text(encoding="utf-8"))
    assert x["approval"] == "not_approved" and x["frame_status"] == "ESTIMATED" and "RESEARCH ONLY" in x["label"]
    assert x["navident_research"]["calibration"] is None and "RESEARCH ONLY" in x["navident_research"]["label"]
    assert x["navident_research"]["frame_status"] == "ESTIMATED"
    g = x["image_geometry"]
    np.testing.assert_allclose(g["pixel_spacing_mm"], [0.3, 0.25], atol=1e-15, rtol=0)
    assert "ESTIMATED" in g["label"] and isinstance(g["implant_ends_inside_volume"], bool)
    assert x["roundtrip_check"]["passed"] is True and x["roundtrip_check"]["tol_mm"] == TOL_MM


@pytest.mark.parametrize("bad_affine", [
    np.diag([1.0, 1.0, -1.0, 1.0]), np.where(np.eye(4) == 1, np.nan, 0.0), np.zeros((4, 4)), np.eye(3), np.eye(4)[:, :3],
    _affine((0.3, 0.3, 0.3), np.eye(3), (0, 0, np.inf)),
])
def test_export_rejects_bad_affine_and_writes_nothing(tmp_path, bad_affine):
    kw = _export_kwargs(tmp_path, bad_affine)
    with pytest.raises(nav.NavExportError):
        xce.export_xnav_research(**kw)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("p,axis", [((float("nan"), 0, 0), (0, 0, -1)), ((0, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, float("inf"), 1)),
                                    ((0, 0), (0, 0, -1)), ((0, 0, 0), (0, 0))])
def test_export_rejects_bad_pose_and_writes_nothing(tmp_path, p, axis):
    with pytest.raises(nav.NavExportError):
        xce.export_xnav_research(**_export_kwargs(tmp_path, _aff_ok(), p=p, axis=axis))
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------------ tampering / labels / tolerance edges


def _pkg():
    p, a = np.array([1.0, 2.0, 3.0]), np.array([4.0, 2.0, -7.0])
    plan = _plan(p, a)
    return plan, nav.xnav_export_dict(plan, image_position=IP_ANISO), nav.navident_research_dict(plan)


def test_report_rejects_tampered_packages():
    plan, x, n = _pkg()

    def run(xx=None, nn=None):
        return nav.xnav_roundtrip_report(plan, xx or x, nn or n, image_position=IP_ANISO)
    assert run()["passed"]
    for k, v in (("label", "x"), ("frame_status", "VALID"), ("approval", "approved")):
        bad = copy.deepcopy(x)
        bad[k] = v
        with pytest.raises(nav.NavExportError):
            run(xx=bad)
        badn = copy.deepcopy(n)
        badn[k] = v
        with pytest.raises(nav.NavExportError):
            run(nn=badn)
    bad = copy.deepcopy(n)
    bad["calibration"] = {"device": "x"}
    with pytest.raises(nav.NavExportError):
        run(nn=bad)
    bad = copy.deepcopy(x)
    bad["implants"][0]["transform"]["data"][3] += 1e-5                  # lệch platform.x 1e-5 mm > 1e-6
    with pytest.raises(nav.NavExportError, match="vượt dung sai"):
        run(xx=bad)
    bad = copy.deepcopy(x)
    bad["implants"][0]["identifier"] = 31
    with pytest.raises(nav.NavExportError):
        run(xx=bad)
    bad = copy.deepcopy(x)
    bad["implants"][0]["length"] += 1e-5
    with pytest.raises(nav.NavExportError):
        run(xx=bad)
    bad = copy.deepcopy(x)
    bad["implants"].append(copy.deepcopy(bad["implants"][0]))
    with pytest.raises(nav.NavExportError):
        run(xx=bad)
    with pytest.raises(nav.NavExportError):
        nav.xnav_roundtrip_report(plan, x, n, image_position=(0, 0, 0))      # sai image_position -> lệch
    with pytest.raises(nav.NavExportError):
        nav.xnav_roundtrip_report(plan, x, n, image_position=IP_ANISO, tol_mm=0.0)


def test_report_tolerance_edges_mm_and_deg():
    plan, x, n = _pkg()
    ok = copy.deepcopy(n)
    ok["implants"][0]["apex_mm"][0] += 5e-8      # 5e-8 mm (góc ~2.7e-7 deg trong implant ~10 mm) < dung sai: qua
    assert nav.xnav_roundtrip_report(plan, x, ok, image_position=IP_ANISO)["navident_apex_mm"] == pytest.approx(5e-8, rel=1e-3)
    bad = copy.deepcopy(n)
    bad["implants"][0]["apex_mm"][0] += 5e-7       # 5e-7 mm < 1e-6 mm NHƯNG góc ~2.8e-6 deg > 1e-6 deg: phải chặn
    with pytest.raises(nav.NavExportError, match="vượt dung sai"):
        nav.xnav_roundtrip_report(plan, x, bad, image_position=IP_ANISO)
    bad = copy.deepcopy(n)
    bad["implants"][0]["apex_mm"][0] += 2e-6
    with pytest.raises(nav.NavExportError):
        nav.xnav_roundtrip_report(plan, x, bad, image_position=IP_ANISO)
    # xoay apex quanh platform 2e-6 deg: lệch vị trí ~ 4.6e-7 mm (< 1e-6) nhưng góc > 1e-6 deg
    im = plan.implants[0]
    p0, a0 = np.array(im.platform_lps), np.array(im.apex_lps)
    u = _unit(a0 - p0)
    perp = _unit(np.cross(u, [0, 0, 1.0]))
    v = u * np.cos(np.radians(2e-6)) + perp * np.sin(np.radians(2e-6))
    rotated = copy.deepcopy(n)
    rotated["implants"][0]["apex_mm"] = (p0 + v * im.length_mm + np.array(IP_ANISO)).tolist()
    with pytest.raises(nav.NavExportError, match="vượt dung sai"):
        nav.xnav_roundtrip_report(plan, x, rotated, image_position=IP_ANISO)


# ------------------------------------------------------------------ GPI marker + 70 descriptor fields


def _gpi_example(rot, t):
    pts = np.array([[1., 3., 2.], [8., 0., 4.], [2., 5., 9.], [3., 0., 0.]])
    ids = ["m1", "m2", "m3", "m4"]
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, t
    frame = {"source": "CBCT_LPS", "target": "GPI_MARKER", "unit": "mm", "matrix_4x4": m.tolist(), "marker_ids": ids}
    markers = [{"id": k, "lps_mm": pt.tolist(), "gpi_mm": (rot @ pt + t).tolist()} for k, pt in zip(ids, pts)]
    return frame, markers


@pytest.mark.parametrize("seed", [4, 8, 48])
def test_gpi_roundtrip_error_below_tolerance(seed):
    rng = np.random.default_rng(seed)
    p, a = np.array([2.0, 3.0, 5.0]), np.array([5.0, 7.0, -7.0])
    plan = _plan(p, a)
    for rot, t in zip(Rotation.random(10, random_state=rng), rng.uniform(-200, 200, (10, 3))):
        frame, markers = _gpi_example(rot.as_matrix(), t)
        text = nav.gpi_dumps(plan, frame=frame, markers=markers)
        assert nav.gpi_roundtrip_error_mm(text, plan=plan) <= TOL_MM
        d = json.loads(text)
        assert d["status"] == "ESTIMATED" and "RESEARCH ONLY" in d["label"] and d["calibration"] is None
        assert d["approval"] == "not_approved"
    frame, markers = _gpi_example(np.diag([1.0, 1.0, -1.0]), np.zeros(3))               # det = -1
    with pytest.raises(nav.NavExportError):
        nav.gpi_dumps(plan, frame=frame, markers=markers)
    frame, markers = _gpi_example(1.1 * np.eye(3), np.zeros(3))                           # scale 1.1
    with pytest.raises(nav.NavExportError):
        nav.gpi_dumps(plan, frame=frame, markers=markers)


def _string(key, value):
    raw = value if isinstance(value, bytes) else value.encode("ascii")
    assert len(raw) < 128
    return bytes([key, len(raw)]) + raw


def _descriptor_bytes(plan_message):
    # Độc lập với hàm pb_*: DescriptorProto tổng hợp (tên trường giả ngoài phạm vi kiểm).
    if plan_message:
        name, numbers = "PlanPB", [*range(1, 21), *range(22, 27), *range(28, 50)]
        specs = {5: ("implants", 3, 11, ".xnav.ImplantPB"), 9: ("fiducialData", 3, 11, ".xnav.FiducialsDataPB"),
                 12: ("protoVersion", 2, 17, ""), 49: ("activeQuadStripMaxilla", 1, 9, "")}
    else:
        name, numbers = "ImplantPB", list(range(1, 24))
        specs = {1: ("identifier", 1, 17, ""), 2: ("transform", 1, 11, ".xnav.RowMajorMatrixPB"), 3: ("length", 1, 1, ""),
                 4: ("apicalDiam", 1, 1, ""), 5: ("occlusalDiam", 1, 1, "")}
    data = _string(10, name)
    for n in numbers:
        label, card, kind, ref = specs.get(n, (f"example{n}", 1, 9, ""))
        field = _string(10, label) + bytes([24, n, 32, card, 40, kind]) + (_string(50, ref) if ref else b"")
        data += _string(18, field)
    return data


def test_seventy_descriptor_fields_and_export_matches_declared_implant_fields():
    iname, ifields = nav.read_xnav_descriptor(_descriptor_bytes(False))
    pname, pfields = nav.read_xnav_descriptor(_descriptor_bytes(True))
    assert (iname, len(ifields)) == ("ImplantPB", 23) and (pname, len(pfields)) == ("PlanPB", 47)
    assert len(ifields) + len(pfields) == 70
    plan, x, _n = _pkg()
    row = x["implants"][0]
    declared = {f.name for f in ifields.values()}
    assert {"identifier", "transform", "length"} <= declared          # ba trường xuất thực sự có trong khai báo
    assert set(x["not_populated"]).isdisjoint({"identifier", "transform", "length"})
    # payload tổng hợp độc lập: identifier (sint32 zigzag) + length (double) -> inspect đếm đúng trường có mặt
    payload = nav.pb_sint32(1, row["identifier"]) + nav.pb_double(3, row["length"])
    res = nav.inspect_xnav_payload(_descriptor_bytes(False), payload)
    assert res["emitted_counts"] == {1: 1, 3: 1} and res["doubles"] == {3: row["length"]}


# ------------------------------------------------------------------ ReviewGraph bất biến + nhãn


def _graph():
    g = ReviewGraph()
    g.add(Artifact("plan", "implant_plan"))
    g.add(Artifact("report", "report", depends_on=["plan"]))
    g.transition("plan", "under_review", by="BAC-SI-TAI-MAY")
    g.transition("plan", "approved", by="BAC-SI-TAI-MAY")
    return g


def _digest(g):
    return json.dumps({"a": {k: [v.version, v.state, v.depends_on] for k, v in sorted(g.a.items())}, "n_log": len(g.log),
                       "log": [(e["artifact"], e["from"], e["to"], e["by"]) for e in g.log]}, sort_keys=True)


def test_export_does_not_touch_review_graph_and_ai_still_cannot_approve(tmp_path):
    g = _graph()
    before = _digest(g)
    xce.export_xnav_research(**_export_kwargs(tmp_path, _aff_ok()))
    xce.verify_xnav_research_package(tmp_path / "out")
    assert _digest(g) == before
    for actor in ("ai", "agent-neon"):
        g2 = ReviewGraph()
        g2.add(Artifact("x", "k"))
        g2.transition("x", "under_review", by="BAC-SI")
        with pytest.raises(ReviewError):
            g2.transition("x", "approved", by=actor)
    assert g.a["report"].state == "draft_ai"           # xuất không làm 'report' đổi trạng thái


# ------------------------------------------------------------------ 2 ca thật (nhẹ: chỉ affine + kích thước, nếu có bundle)


def _real_dirs():
    root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "")
    return {k: Path(root) / k for k in ("real_lower", "real_upper")} if root else {}


@pytest.mark.parametrize("key", ["real_lower", "real_upper"])
def test_real_case_affine_geometry_and_pose_roundtrip(key):
    d = _real_dirs().get(key)
    if d is None or not (d / "arrays.npz").is_file():
        pytest.skip(f"không có bundle {key} (IMPLANTVN_DEMO_BUNDLE_DIR); script slicer_nav_export_check.py kiểm đầy đủ")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    dims_kji = meta["info"]["dims_kji"]
    with np.load(d / "arrays.npz", allow_pickle=False) as npz:
        aff = np.asarray(npz["volume_affine_lps"], float)
    geom = nav.dicom_geometry_from_affine(aff)
    back = nav.affine_from_dicom_geometry(geom)
    ks, js, is_ = (dims_kji[0] - 1, dims_kji[1] - 1, dims_kji[2] - 1)
    corners = np.array([[i, j, k, 1.0] for i in (0, is_) for j in (0, js) for k in (0, ks)])
    assert np.max(np.linalg.norm((aff @ corners.T - back @ corners.T)[:3], axis=0)) <= TOL_MM
    centre = (aff @ np.array([is_ / 2, js / 2, ks / 2, 1.0]))[:3]
    axis = aff[:3, 2] / np.linalg.norm(aff[:3, 2])
    plan = _plan(centre, centre + 11.0 * _unit(axis + np.array([0.1, -0.05, 0.0])))
    for ip in ((0, 0, 0), tuple(geom["image_position_patient_mm"])):
        rep = nav.xnav_roundtrip_report(plan, nav.xnav_export_dict(plan, image_position=ip),
                                        nav.navident_research_dict(plan), image_position=ip)
        assert rep["platform_mm"] <= TOL_MM and rep["apex_mm"] <= TOL_MM and rep["axis_deg"] <= TOL_DEG


# ------------------------------------------------------------------ Navident: R = A.M (A = inversevolumetransform), M khong co imageposition


def test_navident_does_not_depend_on_image_position_and_default_a_is_identity():
    p, a = np.array([3.0, -2.0, 9.0]), np.array([6.0, 1.0, -2.0])
    plan = _plan(p, a)
    n = nav.navident_research_dict(plan)
    assert n["inverse_volume_transform_4x4"] == np.eye(4).tolist() and n["calibration"] is None
    np.testing.assert_allclose(n["implants"][0]["collar_mm"], p, atol=1e-12, rtol=0)      # BSR: M khong cong imageposition
    np.testing.assert_allclose(n["implants"][0]["apex_mm"], a, atol=1e-12, rtol=0)
    x0, x1 = (nav.xnav_export_dict(plan, image_position=ip) for ip in ((0, 0, 0), IP_ANISO))
    assert x0["implants"][0]["transform"]["data"] != x1["implants"][0]["transform"]["data"]   # XNav thi co cong imageposition


@pytest.mark.parametrize("seed", [48, 480])
def test_navident_roundtrip_with_random_inverse_volume_transform(seed):
    rng = np.random.default_rng(seed)
    for rot, t in zip(Rotation.random(15, random_state=rng), rng.uniform(-300, 300, (15, 3))):
        A = np.eye(4)
        A[:3, :3], A[:3, 3] = rot.as_matrix(), t
        p, a = _random_pose(rng)
        plan = _plan(p, a)
        n = nav.navident_research_dict(plan, inverse_volume_transform=A)
        ip = tuple(rng.uniform(-50, 50, 3))
        rep = nav.xnav_roundtrip_report(plan, nav.xnav_export_dict(plan, image_position=ip), n, image_position=ip)
        assert rep["navident_platform_mm"] <= TOL_MM and rep["navident_apex_mm"] <= TOL_MM and rep["navident_axis_deg"] <= TOL_DEG
        # collar = A . platform (dap an giai tich)
        np.testing.assert_allclose(n["implants"][0]["collar_mm"], rot.apply(p) + t, atol=1e-9, rtol=0)
        np.testing.assert_allclose(n["implants"][0]["apex_mm"], rot.apply(a) + t, atol=1e-9, rtol=0)


@pytest.mark.parametrize("make", [lambda: np.diag([1.0, 1.0, -1.0, 1.0]), lambda: np.diag([1.1, 1.1, 1.1, 1.0]),
                                  lambda: np.where(np.eye(4) == 1, np.nan, 0.0), lambda: np.zeros((4, 4)), lambda: np.eye(3)])
def test_navident_rejects_bad_inverse_volume_transform(make):
    plan = _plan((0.0, 0.0, 0.0), (0.0, 0.0, -10.0))
    with pytest.raises(nav.NavExportError):
        nav.navident_research_dict(plan, inverse_volume_transform=make())
    _plan_, x, n = _pkg()
    bad = copy.deepcopy(n)
    bad["inverse_volume_transform_4x4"] = make().tolist()
    with pytest.raises(nav.NavExportError):
        nav.xnav_roundtrip_report(_plan_, x, bad, image_position=IP_ANISO)

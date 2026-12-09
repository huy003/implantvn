"""K22 - test ivn/nav_export.py. 100% SYNTHETIC. Đáp án giải tích cho ma trận, round-trip bit-identical, ca lỗi."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ivn import nav_export as ne



def _plan(**kw):
    vol = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    img = ne.make_image(volume_sha256=ne.volume_sha256(vol), modality="CBCT", shape_ijk=(2, 3, 4),
                        spacing_mm=(0.3, 0.3, 0.3), origin_lps_mm=(-10.0, 5.5, 0.25))
    a = ne.make_implant(id="i1", fdi=36, platform_lps=(1.0, 2.0, 3.0), apex_lps=(1.0, 2.0, -7.0), diameter_mm=4.1,
                        manufacturer="X", model="Y", drill={"diameter_mm": 2.0, "length_mm": 10.0},
                        sleeve={"inner_diameter_mm": 2.0, "outer_diameter_mm": 5.0, "height_mm": 5.0})
    b = ne.make_implant(id="i2", fdi=46, platform_lps=(20.0, 0.1, 3.3), apex_lps=(21.0, 1.1, -6.2), diameter_mm=4.0)
    return ne.make_plan(img, [a, b], source="synthetic", **kw)


def test_matrix_analytic_axis_down():
    # trục = -z (platform -> apex), y_hint mặc định (0,1,0): y=(0,1,0), x = y × z = (0,1,0)×(0,0,-1) = (-1,0,0)
    m = ne.implant_matrix((1, 2, 3), (0, 0, -1))
    exp = np.array([[-1, 0, 0, 1], [0, 1, 0, 2], [0, 0, -1, 3], [0, 0, 0, 1]], float)
    assert np.array_equal(m, exp)
    assert np.linalg.det(m[:3, :3]) == pytest.approx(1.0)


def test_matrix_analytic_axis_x_and_oblique():
    m = ne.implant_matrix((0, 0, 0), (1, 0, 0))     # z=(1,0,0), y=(0,1,0), x=y×z=(1*0-0*0, 0*1-0*0, 0*0-1*1)=(0,0,-1)
    assert np.array_equal(m[:3, :3], np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float))
    z = np.array([1.0, 1.0, 1.0]) / math.sqrt(3)
    m = ne.implant_matrix((5, 6, 7), z)
    R = m[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-15) and np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)
    assert np.allclose(R[:, 0], np.cross(R[:, 1], R[:, 2]), atol=1e-15)
    assert np.allclose(R[:, 2], z) and np.array_equal(m[:3, 3], [5, 6, 7])


def test_axis_is_apex_minus_platform_normalized():
    p = _plan()
    i = p.implants[1]
    d = np.array(i.apex_lps) - np.array(i.platform_lps)
    assert np.allclose(i.axis_lps, d / np.linalg.norm(d), atol=1e-15)
    assert i.length_mm == pytest.approx(float(np.linalg.norm(d)))


def test_roundtrip_bit_identical(tmp_path):
    p = _plan()
    f = tmp_path / "plan.json"
    ne.write_nav_plan(f, p)
    q = ne.read_nav_plan(f)
    assert q == p
    for a, b in zip(p.implants, q.implants):
        assert np.asarray(a.matrix_4x4, float).tobytes() == np.asarray(b.matrix_4x4, float).tobytes()
        assert np.asarray(a.axis_lps).tobytes() == np.asarray(b.axis_lps).tobytes()
    g = tmp_path / "plan2.json"
    ne.write_nav_plan(g, q)
    assert f.read_bytes() == g.read_bytes()


def test_labels_and_no_patient_fields():
    d = json.loads(ne.dumps(_plan()))
    assert d["label"] == ne.RESEARCH_LABEL and d["coordinate_system"] == "CBCT_LPS" and d["unit"] == "mm"
    assert d["provenance"]["approval"] == "not_approved"
    assert len(d["image"]["volume_sha256"]) == 64


def test_volume_hash_sensitive():
    v = np.zeros((2, 2, 2), np.float32)
    w = v.copy()
    w[0, 0, 0] = 1
    assert ne.volume_sha256(v) != ne.volume_sha256(w)
    assert ne.volume_sha256(v) != ne.volume_sha256(v.astype(np.float64))
    assert ne.volume_sha256(v) == ne.volume_sha256(v.copy())


def _mut(fn):
    d = json.loads(ne.dumps(_plan()))
    fn(d)
    return json.dumps(d)


@pytest.mark.parametrize("fn", [
    lambda d: d.__setitem__("coordinate_system", "RAS"),
    lambda d: d.__setitem__("unit", "cm"),
    lambda d: d.__setitem__("schema_version", "9.9.9"),
    lambda d: d.__setitem__("label", "x"),
    lambda d: d.__setitem__("extra", 1),
    lambda d: d["implants"][0].__setitem__("fdi", 19),
    lambda d: d["implants"][0].__setitem__("fdi", 0),
    lambda d: d["implants"][0].__setitem__("fdi", None),
    lambda d: d["implants"][0].__setitem__("fdi", 36.0),
    lambda d: d["implants"][1].__setitem__("fdi", 36),
    lambda d: d["implants"][0].__setitem__("axis_lps", [0.0, 0.0, 1.0]),
    lambda d: d["implants"][0].__setitem__("length_mm", 11.0),
    lambda d: d["implants"][0]["matrix_4x4"][0].__setitem__(0, 1.0),                # không trực chuẩn
    lambda d: d["implants"][0].__setitem__("matrix_4x4", [[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]),
    lambda d: d["implants"][0]["matrix_4x4"][0].__setitem__(3, 99.0),               # t != platform
    lambda d: d["implants"][0]["matrix_4x4"][3].__setitem__(0, 1.0),
    lambda d: d["provenance"].__setitem__("approval", "approved"),
    lambda d: d["image"].__setitem__("volume_sha256", "abc"),
    lambda d: d["implants"][0].__setitem__("diameter_mm", -1.0),
    lambda d: d["implants"].clear(),
])
def test_read_rejects(fn):
    with pytest.raises(ne.NavExportError):
        ne.loads(_mut(fn))


def test_reflection_matrix_rejected():
    # x -> -x : trực chuẩn nhưng det = -1 và x != y×z, cột z vẫn đúng
    def f(d):
        m = d["implants"][0]["matrix_4x4"]
        for r in range(3):
            m[r][0] = -m[r][0]
    with pytest.raises(ne.NavExportError, match="det|x"):
        ne.loads(_mut(f))


def test_nan_rejected_read_and_write():
    s = ne.dumps(_plan()).replace('"length_mm": 10.0', '"length_mm": NaN', 1)
    with pytest.raises(ne.NavExportError):
        ne.loads(s)
    with pytest.raises(ne.NavExportError):
        ne.make_implant(id="a", fdi=11, platform_lps=(float("nan"), 0, 0), apex_lps=(0, 0, 1), diameter_mm=4)
    with pytest.raises(ne.NavExportError):
        ne.make_implant(id="a", fdi=11, platform_lps=(0, 0, 0), apex_lps=(0, 0, 0), diameter_mm=4)
    with pytest.raises(ne.NavExportError):
        ne.make_implant(id="a", fdi=11, platform_lps=(0, 0, 0), apex_lps=(0, 0, 9), diameter_mm=4, length_mm=8)


def test_bad_json_and_file(tmp_path):
    with pytest.raises(ne.NavExportError):
        ne.loads("{not json")
    with pytest.raises(ne.NavExportError):
        ne.loads("[]")
    with pytest.raises(ne.NavExportError):
        ne.read_nav_plan(tmp_path / "missing.json")


def test_fdi_validate():
    for ok in (11, 18, 28, 36, 48):
        assert ne.validate_fdi(ok) == ok
    for bad in (0, 10, 19, 29, 50, 49, 100, -11, True, None, "36", 36.5):
        with pytest.raises(ne.NavExportError):
            ne.validate_fdi(bad)


def test_write_refuses_inconsistent(tmp_path):
    p = _plan()
    bad = ne.NavImplant(**{**p.implants[0].__dict__, "axis_lps": (0.0, 0.0, 1.0)})
    with pytest.raises(ne.NavExportError):
        ne.dumps(ne.NavPlan(p.image, (bad,), p.provenance))


def test_duplicate_keys_rejected():
    s = ne.dumps(_plan()).replace('"unit": "mm"', '"unit": "cm", "unit": "mm"', 1)
    with pytest.raises(ne.NavExportError, match="trùng"):
        ne.loads(s)


def test_resource_limits_and_overflow():
    with pytest.raises(ne.NavExportError):
        ne.loads("[" * 100000 + "]" * 100000)
    with pytest.raises(ne.NavExportError):
        ne.loads(ne.dumps(_plan()), max_bytes=100)
    with pytest.raises(ne.NavExportError):
        ne.loads('{"a": 1e999999999}'.replace("1e999999999", "9" * 5000))   # int quá lớn / ValueError
    s = ne.dumps(_plan()).replace('"length_mm": 10.0', '"length_mm": 1e999', 1)
    with pytest.raises(ne.NavExportError):
        ne.loads(s)


def test_dumps_validates_image_drill_sleeve():
    p = _plan()
    bad_img = ne.NavImage(volume_sha256=p.image.volume_sha256, shape_ijk=(0, 3, 4))
    with pytest.raises(ne.NavExportError):
        ne.dumps(ne.NavPlan(bad_img, p.implants, p.provenance))
    for kw in ({"drill": {"diameter_mm": -1.0}}, {"sleeve": {"inner_diameter_mm": 2.0, "outer_diameter_mm": 5.0}},
               {"sleeve": {"inner_diameter_mm": 5.0, "outer_diameter_mm": 2.0, "height_mm": 3.0}}):
        im = ne.NavImplant(**{**p.implants[0].__dict__, **kw})
        with pytest.raises(ne.NavExportError):
            ne.dumps(ne.NavPlan(p.image, (im,), p.provenance))

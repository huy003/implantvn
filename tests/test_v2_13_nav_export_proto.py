"""V2-13. Chỉ dùng điểm, pose, DescriptorProto và byte payload tổng hợp."""
from __future__ import annotations

import json
import struct
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames, nav_export as nav


_LPS = np.array([[1., 3., 2.], [8., 0., 4.], [2., 5., 9.], [3., 0., 0.]])
_ENDS = np.array([[2., 3., 5.], [5., 7., -7.]])


def _plan():
    implant = nav.make_implant(id="i", fdi=46, platform_lps=_ENDS[0], apex_lps=_ENDS[1], diameter_mm=4.)
    return nav.make_plan(nav.make_image(volume_sha256="a" * 64), [implant], source="synthetic")


def _example(rotation, translation):
    ids = ["m1", "m2", "m3", "m4"]
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rotation, translation
    frame = {"source": "CBCT_LPS", "target": "GPI_MARKER", "unit": "mm",
             "matrix_4x4": m.tolist(), "marker_ids": ids}
    markers = [{"id": key, "lps_mm": point.tolist(), "gpi_mm": (rotation @ point + translation).tolist()}
               for key, point in zip(ids, _LPS)]
    return frame, markers


def _read_ends(text):
    # Đọc độc lập với module navigation.
    d = json.loads(text)
    assert d["schema"] == "implantvn.gpi_research" and d["schema_version"] == "1.0.0"
    assert "RESEARCH ONLY" in d["label"] and d["status"] == "ESTIMATED"
    assert d["approval"] == "not_approved" and d["calibration"] is None
    f = d["frame"]
    assert (f["source"], f["target"], f["unit"]) == ("CBCT_LPS", "GPI_MARKER", "mm")
    m = np.asarray(f["matrix_4x4"])
    assert [p["id"] for p in d["markers"]] == f["marker_ids"]
    for marker in d["markers"]:
        recovered = np.linalg.solve(m, [*marker["gpi_mm"], 1.])
        np.testing.assert_allclose(recovered, [*marker["lps_mm"], 1.], atol=1e-12, rtol=0)
    im, = d["implants"]
    assert (im["id"], im["fdi"]) == ("i", 46)
    ends = np.array([im["cervical_gpi_mm"], im["apical_gpi_mm"]])
    return ends, np.linalg.solve(m[:3, :3], (ends - m[:3, 3]).T).T


@pytest.mark.parametrize("rotation,translation,answer", [
    ([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [10, -2, 7], [[7, 0, 12], [3, 3, 0]]),
    ([[1, 0, 0], [0, 0, -1], [0, 1, 0]], [-4, 1, 8], [[-2, -4, 11], [1, 8, 15]]),
])
def test_gpi_analytic(rotation, translation, answer):
    plan = _plan()
    frame, markers = _example(np.array(rotation), np.array(translation))
    text = nav.gpi_dumps(plan, frame=frame, markers=markers[::-1])
    actual, recovered = _read_ends(text)
    np.testing.assert_array_equal(actual, answer)
    np.testing.assert_array_equal(recovered, _ENDS)
    assert nav.gpi_loads(text.encode("utf-8"), plan=plan) == json.loads(text)
    assert nav.gpi_dumps(plan, frame=frame, markers=markers) == text
    with pytest.raises(nav.NavExportError):
        nav.loads(text)
    with pytest.raises(nav.NavExportError):
        nav.gpi_loads(nav.dumps(plan), plan=plan)


@pytest.mark.parametrize("seed", [13, 46, 205, 913])
def test_random_gpi_inverse_and_order(seed):
    plan = _plan()
    rng = np.random.default_rng(seed)
    for rot, t in zip(Rotation.random(16, random_state=rng), rng.uniform(-100, 100, (16, 3))):
        frame, markers = _example(rot.as_matrix(), t)
        text = nav.gpi_dumps(plan, frame=frame, markers=markers)
        actual, recovered = _read_ends(text)
        np.testing.assert_allclose(actual, rot.apply(_ENDS) + t, atol=1e-12, rtol=0)
        np.testing.assert_allclose(recovered, _ENDS, atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual[1] - actual[0], rot.apply(_ENDS[1] - _ENDS[0]), atol=1e-12, rtol=0)
        nav.gpi_loads(text, plan=plan)
        frame["matrix_4x4"] = frames.inverse_rigid(frame["matrix_4x4"]).tolist()
        with pytest.raises(nav.NavExportError):
            nav.gpi_dumps(plan, frame=frame, markers=markers)


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(frame=None),
    lambda d: d["frame"].pop("source"),
    lambda d: d["frame"].update(source="RAS"),
    lambda d: d["frame"].update(target="CBCT_LPS"),
    lambda d: d["frame"].update(unit="cm"),
    lambda d: d["frame"].pop("matrix_4x4"),
    lambda d: d["frame"].update(matrix_4x4=np.eye(3).tolist()),
    lambda d: d["frame"].update(matrix_4x4=np.diag([0, 1, 1, 1]).tolist()),
    lambda d: d["frame"].update(matrix_4x4=np.diag([-1, 1, 1, 1]).tolist()),
    lambda d: d["frame"].update(matrix_4x4=np.diag([1, 1.0000001, 1, 1]).tolist()),
    lambda d: d["frame"]["matrix_4x4"][3].__setitem__(0, 1e-12),
    lambda d: d["frame"]["matrix_4x4"][0].__setitem__(1, float("nan")),
    lambda d: d["frame"]["marker_ids"].__setitem__(0, "m2"),
    lambda d: d["frame"].update(marker_ids=[]),
    lambda d: d.update(markers=None),
    lambda d: d["markers"].pop(),
    lambda d: d["markers"][0].update(id="m2"),
    lambda d: d["markers"][0].update(id="unknown"),
    lambda d: d["markers"][0].pop("lps_mm"),
    lambda d: d["markers"][0].update(gpi_mm=d["markers"][1]["gpi_mm"]),
    lambda d: d["markers"][0].update(lps_mm=d["markers"][1]["lps_mm"]),
    lambda d: d["markers"][0].update(lps_mm=[0, True, 1]),
    lambda d: d["markers"][0].update(gpi_mm=[0, float("inf"), 1]),
    lambda d: d["markers"][0]["gpi_mm"].__setitem__(0, 1.000000002),
])
def test_gpi_rejects_on_both_paths(mutate):
    plan = _plan()
    frame, markers = _example(np.eye(3), np.zeros(3))
    d = json.loads(nav.gpi_dumps(plan, frame=frame, markers=markers))
    mutate(d)
    with pytest.raises(nav.NavExportError):
        nav.gpi_dumps(plan, frame=d["frame"], markers=d["markers"])
    with pytest.raises(nav.NavExportError):
        nav.gpi_loads(json.dumps(d), plan=plan)


@pytest.mark.parametrize("scale", [1., 1e8, 1e12])
def test_gpi_minimum_noncollinear_and_tolerance(scale):
    frame, markers = _example(np.eye(3), np.zeros(3))
    markers.pop()
    frame["marker_ids"].pop()
    markers[0]["gpi_mm"][0] += 0.5e-9
    nav.gpi_dumps(_plan(), frame=frame, markers=markers)
    for i, marker in enumerate(markers):
        point = [i * scale, 2 * i * scale, 3 * i * scale]
        marker.update(lps_mm=point, gpi_mm=point)
    with pytest.raises(nav.NavExportError, match="thẳng hàng"):
        nav.gpi_dumps(_plan(), frame=frame, markers=markers)
    markers.pop()
    frame["marker_ids"].pop()
    with pytest.raises(nav.NavExportError):
        nav.gpi_dumps(_plan(), frame=frame, markers=markers)


@pytest.mark.parametrize("broken", [
    {"axis_lps": (0., float("nan"), 1.)}, {"length_mm": float("nan")}, {"matrix_4x4": None},
    {"diameter_mm": float("inf")}, {"matrix_4x4": np.zeros((4, 4))},
])
def test_gpi_refuses_invalid_companion_even_for_direct_dataclass(broken):
    plan = _plan()
    frame, markers = _example(np.eye(3), np.zeros(3))
    text = nav.gpi_dumps(plan, frame=frame, markers=markers)
    bad_plan = replace(plan, implants=(replace(plan.implants[0], **broken),))
    with pytest.raises(nav.NavExportError):
        nav.gpi_dumps(bad_plan, frame=frame, markers=markers)
    with pytest.raises(nav.NavExportError):
        nav.gpi_loads(text, plan=bad_plan)


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("frame"),
    lambda d: d.pop("markers"),
    lambda d: d.update(label="GPI", approval="approved"),
    lambda d: d.update(status="VALID"),
    lambda d: d.update(calibration=True),
    lambda d: d.update(schema_version="2.0.0"),
    lambda d: d.update(volume_sha256="b" * 64),
    lambda d: d.update(extra=0),
    lambda d: d["implants"][0].update(apical_gpi_mm=_ENDS[0].tolist()),
    lambda d: d["implants"][0].update(fdi=16),
])
def test_gpi_companion_plan_and_labels(mutate):
    plan = _plan()
    frame, markers = _example(np.eye(3), np.zeros(3))
    d = json.loads(nav.gpi_dumps(plan, frame=frame, markers=markers))
    mutate(d)
    with pytest.raises(nav.NavExportError):
        nav.gpi_loads(json.dumps(d), plan=plan)


# Tạo DescriptorProto tổng hợp theo định dạng protobuf, độc lập với các hàm pb_*.
# Từng trường dưới 128 byte. Trường ngoài phạm vi kiểm giữ tên giả.
def _string(key, value):
    raw = value.encode("ascii") if isinstance(value, str) else value
    assert len(raw) < 128
    return bytes([key, len(raw)]) + raw


def _descriptor(plan=False, *, replace=None, extra=b""):
    if plan:
        name = "PlanPB"
        numbers = [*range(1, 21), *range(22, 27), *range(28, 50)]
        specs = {5: ("implants", 3, 11, ".xnav.ImplantPB"), 9: ("fiducialData", 3, 11, ".xnav.FiducialsDataPB"),
                 12: ("protoVersion", 2, 17, ""), 49: ("activeQuadStripMaxilla", 1, 9, "")}
    else:
        name = "ImplantPB"
        numbers = range(1, 24)
        specs = {1: ("identifier", 1, 17, ""), 2: ("transform", 1, 11, ".xnav.RowMajorMatrixPB"),
                 3: ("length", 1, 1, ""), 4: ("apicalDiam", 1, 1, ""), 5: ("occlusalDiam", 1, 1, "")}
    data = _string(10, name)
    for n in numbers:
        label, cardinality, kind, reference = specs.get(n, (f"example{n}", 1, 9, ""))
        field = _string(10, label) + bytes([24, n, 32, cardinality, 40, kind])
        if reference:
            field += _string(50, reference)
        if replace:
            field = replace(n, field)
        data += _string(18, field)
    return data + extra


def test_implant_declared_vs_emitted_doubles():
    descriptor = _descriptor()
    # Hai số mất chính xác nếu ép float32, một trường có mặt với giá trị 0.
    values = (10.0000000123, 3.125000002, 0.)
    payload = b"".join(nav.pb_double(tag, v) for tag, v in enumerate(values, 3))
    assert payload == struct.pack("<BdBdBd", 0x19, values[0], 0x21, values[1], 0x29, values[2])
    result = nav.inspect_xnav_payload(descriptor, payload)
    assert result["message"] == "ImplantPB" and set(result["declared"]) == set(range(1, 24))
    assert result["emitted_counts"] == {3: 1, 4: 1, 5: 1}
    assert result["doubles"] == dict(enumerate(values, 3))
    probe = nav.encode_implant_pb(30, np.eye(4).ravel(), packed_doubles=True, row_col_as_varint=True)
    actual = nav.inspect_xnav_payload(descriptor, probe)
    assert actual["emitted_counts"] == {1: 1, 2: 1} and actual["doubles"] == {}
    assert probe[5:9] == bytes([8, 4, 16, 4])  # Probe cũ ghi uint 4 → sint32 2.
    with pytest.raises(nav.XNavUndecodedError):
        nav.encode_implant_pb(30, np.eye(4).ravel())
    xnav = nav.xnav_export_dict(_plan(), image_position=(0, 0, 0))
    assert xnav["frame_status"] == "ESTIMATED" and xnav["approval"] == "not_approved"
    assert xnav["implants"][0]["length"] == 13
    assert {"apicalDiam", "occlusalDiam"} <= set(xnav["not_populated"])


def test_plan_descriptor_gaps_repeated_and_absent():
    desc = _descriptor(plan=True)
    # Phát tag 5 hai lần và tag 12. Tag 9 và 49 chỉ có trong khai báo.
    payload = b"\x2a\x02\x08\x02\x2a\x02\x08\x04\x60\x02"
    result = nav.inspect_xnav_payload(desc, payload)
    fields = result["declared"]
    assert result["message"] == "PlanPB" and len(fields) == 47 and max(fields) == 49
    assert set(range(1, 50)) - fields.keys() == {21, 27}
    assert result["emitted_counts"] == {5: 2, 12: 1}
    assert nav.inspect_xnav_payload(desc, payload + b"\x8a\x03\x01x")["emitted_counts"][49] == 1
    assert nav.inspect_xnav_payload(desc, b"\x60\x02\x4a\x00")["emitted_counts"] == {12: 1, 9: 1}


@pytest.mark.parametrize("payload", [
    b"\x1d" + struct.pack("<f", 1.), b"\x19" + struct.pack("<d", float("nan")),
    b"\x19" + bytes(7), b"\x29" + bytes(8) + b"\x29" + bytes(8), b"\x12\x02x",
    b"\x80", b"\xff" * 10, b"\x00\x00", b"\x08\xff\xff\xff\xff\x10",
])
def test_malformed_implant_payload(payload):
    with pytest.raises(nav.NavExportError):
        nav.inspect_xnav_payload(_descriptor(), payload)


@pytest.mark.parametrize("payload", [b"", b"\x60\x02\xaa\x01\x00", b"\x60\x02\xda\x01\x00", b"\x62\x00"])
def test_plan_missing_version_unknown_tag_or_wrong_wire(payload):
    with pytest.raises(nav.NavExportError):
        nav.inspect_xnav_payload(_descriptor(plan=True), payload)


@pytest.mark.parametrize("data", [
    _descriptor()[:-1],
    _descriptor(replace=lambda n, f: f[:-1] + b"\x02" if n == 4 else f),
    _descriptor(replace=lambda n, f: f + b"\x18\x05" if n == 5 else f),
    _descriptor(plan=True, replace=lambda n, f: f.replace(b"\x18\x14", b"\x18\x15") if n == 20 else f),
    _descriptor(plan=True, replace=lambda n, f: f.replace(b"\x20\x02", b"\x20\x01") if n == 12 else f),
    _descriptor(plan=True, extra=_string(10, "PlanPB")),
])
def test_malformed_descriptor(data):
    with pytest.raises(nav.NavExportError):
        nav.read_xnav_descriptor(data)

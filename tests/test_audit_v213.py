"""AUDIT-V213: thanh tra độc lập (Antigravity / Gemini) cho team/V2-13 (7ea7c2e).

Chỉ dùng dữ liệu điểm, pose, DescriptorProto và payload tổng hợp (không dùng ca bệnh nhân thật).
Tương thích Python 3.9+ (chạy được trên cả .venv và PythonSlicer 3.9.10).
"""
from __future__ import annotations

import importlib
import json
import math
import struct
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames, nav_export as nav
from ivn.review import Artifact, ReviewError, ReviewGraph
from ivn.safety_link import PairSafetyConfig, SafetyLinkError, require_constraints_for
from ivn.multi_implant import ImplantSolid


_LPS_MARKERS = np.array([
    [1.0, 3.0, 2.0],
    [8.0, 0.0, 4.0],
    [2.0, 5.0, 9.0],
    [3.0, 0.0, 0.0],
])
_ENDS_SINGLE = np.array([[2.0, 3.0, 5.0], [5.0, 7.0, -7.0]])
_ENDS_SECOND = np.array([[-6.0, 1.5, 4.0], [-4.0, 2.5, -5.0]])


def _synthetic_plan(*, multi: bool = False) -> nav.NavPlan:
    im1 = nav.make_implant(
        id="imp-46",
        fdi=46,
        platform_lps=_ENDS_SINGLE[0],
        apex_lps=_ENDS_SINGLE[1],
        diameter_mm=4.1,
    )
    implants = [im1]
    if multi:
        implants.append(
            nav.make_implant(
                id="imp-36",
                fdi=36,
                platform_lps=_ENDS_SECOND[0],
                apex_lps=_ENDS_SECOND[1],
                diameter_mm=4.0,
            )
        )
    return nav.make_plan(nav.make_image(volume_sha256="b" * 64), implants, source="synthetic-audit-v213")


def _make_gpi_inputs(rot: np.ndarray, trans: np.ndarray, *, count: int = 4):
    ids = [f"mk-{i + 1}" for i in range(count)]
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = trans
    frame = {
        "source": "CBCT_LPS",
        "target": "GPI_MARKER",
        "unit": "mm",
        "matrix_4x4": m.tolist(),
        "marker_ids": ids,
    }
    markers = [
        {
            "id": key,
            "lps_mm": pt.tolist(),
            "gpi_mm": (rot @ pt + trans).tolist(),
        }
        for key, pt in zip(ids, _LPS_MARKERS[:count])
    ]
    return frame, markers, m


# ------------------------------------------------------------------ R11-COORD-EXPORT


def test_v213_rejects_reflection_scale_bad_last_row_and_nonfinite():
    plan = _synthetic_plan()
    frame, markers, _ = _make_gpi_inputs(np.eye(3), np.zeros(3))

    # 1. Phản xạ det = -1: diag(-1,1,1), hoán trục det = -1, Householder.
    u = np.array([1.0, 2.0, -1.0])
    u = u / np.linalg.norm(u)
    householder = np.eye(3) - 2.0 * np.outer(u, u)
    perm_neg = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for bad_r in (np.diag([-1.0, 1.0, 1.0]), perm_neg, householder):
        assert np.linalg.det(bad_r) == pytest.approx(-1.0)
        f_bad, m_bad, mat_bad = _make_gpi_inputs(bad_r, np.array([1.0, -2.0, 3.0]))
        with pytest.raises(frames.FrameError):
            frames.assert_rigid(mat_bad)
        with pytest.raises(frames.FrameError):
            frames.inverse_rigid(mat_bad)
        with pytest.raises(nav.NavExportError):
            nav.gpi_dumps(plan, frame=f_bad, markers=m_bad)
        raw = json.loads(nav.gpi_dumps(plan, frame=frame, markers=markers))
        raw["frame"]["matrix_4x4"] = mat_bad.tolist()
        with pytest.raises(nav.NavExportError):
            nav.gpi_loads(json.dumps(raw), plan=plan)

    # 2. Scale lệch 1+1e-7, 1-1e-7, và shear 1e-7 (gpi_dumps/gpi_loads bắt ở ngưỡng 1e-9).
    for bad_r in (
        np.diag([1.0 + 1e-7, 1.0, 1.0]),
        np.diag([1.0 - 1e-7, 1.0, 1.0]),
        np.array([[1.0, 1e-7, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ):
        f_scale, m_scale, mat_scale = _make_gpi_inputs(bad_r, np.zeros(3))
        with pytest.raises(nav.NavExportError):
            nav.gpi_dumps(plan, frame=f_scale, markers=m_scale)
        raw = json.loads(nav.gpi_dumps(plan, frame=frame, markers=markers))
        raw["frame"]["matrix_4x4"] = mat_scale.tolist()
        with pytest.raises(nav.NavExportError):
            nav.gpi_loads(json.dumps(raw), plan=plan)

    # 3. Hàng cuối [0,0,0,1] sai.
    for row3 in ([1e-12, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0 + 1e-12], [0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0]):
        bad_m = np.eye(4)
        bad_m[3] = row3
        with pytest.raises(frames.FrameError):
            frames.inverse_rigid(bad_m)
        f_row = dict(frame, matrix_4x4=bad_m.tolist())
        with pytest.raises(nav.NavExportError):
            nav.gpi_dumps(plan, frame=f_row, markers=markers)
        raw = json.loads(nav.gpi_dumps(plan, frame=frame, markers=markers))
        raw["frame"]["matrix_4x4"] = bad_m.tolist()
        with pytest.raises(nav.NavExportError):
            nav.gpi_loads(json.dumps(raw), plan=plan)

    # 4. NaN / Inf / bool / tràn số trong frame, marker, JSON.
    for bad_val in (float("nan"), float("inf"), float("-inf"), True, "0"):
        f_nan = json.loads(json.dumps(frame))
        f_nan["matrix_4x4"][0][3] = bad_val
        with pytest.raises(nav.NavExportError):
            nav.gpi_dumps(plan, frame=f_nan, markers=markers)
        m_nan = json.loads(json.dumps(markers))
        m_nan[0]["lps_mm"][1] = bad_val
        with pytest.raises(nav.NavExportError):
            nav.gpi_dumps(plan, frame=frame, markers=m_nan)
    valid_text = nav.gpi_dumps(plan, frame=frame, markers=markers)
    for const_tok in ("NaN", "Infinity", "-Infinity", "1e999"):
        bad_text = valid_text.replace('"matrix_4x4": [[1.0,', f'"matrix_4x4": [[{const_tok},', 1)
        assert bad_text != valid_text
        with pytest.raises(nav.NavExportError):
            nav.gpi_loads(bad_text, plan=plan)


@pytest.mark.parametrize("scale", [1.0, 1e8, 1e12])
def test_v213_collinear_1e12_and_rank_boundaries(scale):
    plan = _synthetic_plan()
    rot = Rotation.from_euler("xyz", [37.0, -52.0, 19.0], degrees=True).as_matrix()
    t = np.array([15.0, -8.0, 22.0])
    # 3 và 4 điểm thẳng hàng dọc hướng chéo sau xoay + tịnh tiến ở thang 1e12.
    direction = np.array([1.0, 2.0, 3.0]) * scale
    for n_pts in (3, 4):
        ids = [f"mk-{i + 1}" for i in range(n_pts)]
        pts = np.array([(i + 1) * direction for i in range(n_pts)], dtype=float)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = rot, t
        frame = {
            "source": "CBCT_LPS",
            "target": "GPI_MARKER",
            "unit": "mm",
            "matrix_4x4": m.tolist(),
            "marker_ids": ids,
        }
        markers = [
            {"id": key, "lps_mm": p.tolist(), "gpi_mm": (rot @ p + t).tolist()}
            for key, p in zip(ids, pts)
        ]
        with pytest.raises(nav.NavExportError, match="thẳng hàng"):
            nav.gpi_dumps(plan, frame=frame, markers=markers)

    # 3 điểm thẳng hàng + 1 điểm lệch khỏi đường (tạo mặt phẳng, rank=2) -> hợp lệ.
    if scale == 1.0:
        ids = ["mk-1", "mk-2", "mk-3", "mk-4"]
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 5.0, 0.0]])
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = rot, t
        frame = {
            "source": "CBCT_LPS",
            "target": "GPI_MARKER",
            "unit": "mm",
            "matrix_4x4": m.tolist(),
            "marker_ids": ids,
        }
        markers = [
            {"id": key, "lps_mm": p.tolist(), "gpi_mm": (rot @ p + t).tolist()}
            for key, p in zip(ids, pts)
        ]
        out = nav.gpi_dumps(plan, frame=frame, markers=markers)
        assert nav.gpi_loads(out, plan=plan)["schema"] == "implantvn.gpi_research"


def test_v213_marker_tolerance_1e9_boundary_and_id_swaps():
    plan = _synthetic_plan()
    frame, markers, _ = _make_gpi_inputs(np.eye(3), np.zeros(3))

    # Lệch dưới ngưỡng 1e-9 mm (nextafter về 0 tại tọa độ 0.0) -> đạt.
    m_below = json.loads(json.dumps(markers))
    m_below[3]["gpi_mm"][1] += math.nextafter(1e-9, 0.0)
    text_ok = nav.gpi_dumps(plan, frame=frame, markers=m_below)
    nav.gpi_loads(text_ok, plan=plan)

    # Lệch vượt ngưỡng 1e-9 mm: 3.0 + 1e-9 (vượt > 1e-9 trong float64) và 0.0 + nextafter về +inf -> chặn cả 2 chiều.
    for idx, axis, delta in ((3, 0, 1e-9), (3, 1, math.nextafter(1e-9, math.inf)), (0, 0, -2e-9)):
        m_over = json.loads(json.dumps(markers))
        m_over[idx]["gpi_mm"][axis] += delta
        with pytest.raises(nav.NavExportError, match="không khớp"):
            nav.gpi_dumps(plan, frame=frame, markers=m_over)
        raw = json.loads(text_ok)
        raw["markers"] = m_over
        with pytest.raises(nav.NavExportError, match="không khớp"):
            nav.gpi_loads(json.dumps(raw), plan=plan)

    # Tráo ID marker giữa hai hệ (gán gpi_mm của mk-2 cho mk-1 và ngược lại).
    m_swap = json.loads(json.dumps(markers))
    m_swap[0]["gpi_mm"], m_swap[1]["gpi_mm"] = m_swap[1]["gpi_mm"], m_swap[0]["gpi_mm"]
    with pytest.raises(nav.NavExportError):
        nav.gpi_dumps(plan, frame=frame, markers=m_swap)
    raw = json.loads(text_ok)
    raw["markers"] = m_swap
    with pytest.raises(nav.NavExportError):
        nav.gpi_loads(json.dumps(raw), plan=plan)

    # Thiếu marker (<3), thiếu ID, khoảng trắng ở ID, trùng ID, lệch tập ID.
    for count in (0, 1, 2):
        f_short = dict(frame, marker_ids=frame["marker_ids"][:count])
        with pytest.raises(nav.NavExportError):
            nav.gpi_dumps(plan, frame=f_short, markers=markers[:count])

    m_missing_id = json.loads(json.dumps(markers))
    m_missing_id[0].pop("id")
    with pytest.raises(nav.NavExportError):
        nav.gpi_dumps(plan, frame=frame, markers=m_missing_id)

    for bad_id in ("", " mk-1", "mk-1 "):
        f_bad_id = json.loads(json.dumps(frame))
        f_bad_id["marker_ids"][0] = bad_id
        m_bad_id = json.loads(json.dumps(markers))
        m_bad_id[0]["id"] = bad_id
        with pytest.raises(nav.NavExportError):
            nav.gpi_dumps(plan, frame=f_bad_id, markers=m_bad_id)

    with pytest.raises(nav.NavExportError):
        nav.gpi_dumps(plan, frame=frame, markers=markers[:3])


@pytest.mark.parametrize("seed", [7, 101, 2026])
def test_v213_gpi_roundtrip_inverse_multi_implant_and_tampering(seed):
    plan = _synthetic_plan(multi=True)
    rng = np.random.default_rng(seed)
    for rot, t in zip(Rotation.random(6, random_state=rng), rng.uniform(-150.0, 150.0, (6, 3))):
        rmat = rot.as_matrix()
        frame, markers, mat = _make_gpi_inputs(rmat, t)
        text = nav.gpi_dumps(plan, frame=frame, markers=markers[::-1])
        loaded = nav.gpi_loads(text.encode("utf-8"), plan=plan)

        # Kiểm độc lập bằng np.linalg.solve và khứ hồi gpi_loads -> gpi_dumps.
        re_dumped = nav.gpi_dumps(plan, frame=loaded["frame"], markers=loaded["markers"][::-1])
        assert re_dumped == text
        for im_orig, im_out in zip(plan.implants, loaded["implants"]):
            recovered = np.array([
                np.linalg.solve(mat, [*im_out["cervical_gpi_mm"], 1.0])[:3],
                np.linalg.solve(mat, [*im_out["apical_gpi_mm"], 1.0])[:3],
            ])
            np.testing.assert_allclose(recovered, [im_orig.platform_lps, im_orig.apex_lps], atol=1e-12, rtol=0.0)

        # Xáo thứ tự implant trong JSON vẫn hợp lệ miễn đúng id/fdi/tọa độ.
        shuf = json.loads(text)
        shuf["implants"] = shuf["implants"][::-1]
        assert nav.gpi_loads(json.dumps(shuf), plan=plan)["implants"] == shuf["implants"]

        # Phá từng biến thể ở đường đọc gpi_loads.
        for tamper in (
            lambda d: d["implants"][0].update(fdi=16),
            lambda d: d["implants"][0].update(id="imp-99"),
            lambda d: d["implants"].pop(),
            lambda d: d["implants"].append(dict(d["implants"][0])),
            lambda d: d["implants"][0].update(cervical_gpi_mm=d["implants"][0]["apical_gpi_mm"]),
            lambda d: d.update(volume_sha256="c" * 64),
        ):
            bad = json.loads(text)
            tamper(bad)
            with pytest.raises(nav.NavExportError):
                nav.gpi_loads(json.dumps(bad), plan=plan)

    # Tịnh tiến quá lớn (1e16 mm, ULP = 2 mm) làm mất chính xác khứ hồi vượt quá 1e-9 mm -> fail closed.
    f_huge, m_huge, _ = _make_gpi_inputs(np.eye(3), np.array([1e16, 0.0, 0.0]))
    with pytest.raises(nav.NavExportError):
        nav.gpi_dumps(plan, frame=f_huge, markers=m_huge)


def test_v213_schema_labels_and_no_commercial_leak():
    plan = _synthetic_plan()
    frame, markers, _ = _make_gpi_inputs(np.eye(3), np.zeros(3))
    text = nav.gpi_dumps(plan, frame=frame, markers=markers)
    doc = json.loads(text)

    assert doc["schema"] == "implantvn.gpi_research"
    assert doc["schema_version"] == "1.0.0"
    assert doc["status"] == "ESTIMATED"
    assert "RESEARCH ONLY" in doc["label"]
    assert doc["approval"] == "not_approved"
    assert doc["calibration"] is None
    assert doc["frame"]["source"] == "CBCT_LPS"
    assert doc["frame"]["target"] == "GPI_MARKER"
    assert doc["frame"]["unit"] == "mm"

    for mut in (
        lambda d: d.update(status="CONFIRMED"),
        lambda d: d.update(approval="approved"),
        lambda d: d.update(label="PRODUCTION"),
        lambda d: d.update(calibration={"rms": 0.1}),
        lambda d: d.update(calibration=1.0),
        lambda d: d.update(schema="xnav.gpi"),
        lambda d: d.update(extra_key=1),
    ):
        bad = json.loads(text)
        mut(bad)
        with pytest.raises(nav.NavExportError):
            nav.gpi_loads(json.dumps(bad), plan=plan)

    # Chống rò rỉ JSON trùng khóa hoặc lồng quá sâu.
    dup_text = text.replace('"status": "ESTIMATED"', '"status": "VALID", "status": "ESTIMATED"', 1)
    with pytest.raises(nav.NavExportError, match="trùng"):
        nav.gpi_loads(dup_text, plan=plan)

    # Không rò xuất thương mại / giữ R-13-01/03/04, R-18-01..04.
    with pytest.raises(nav.XNavUndecodedError):
        nav.encode_row_major_matrix_pb(np.eye(4).ravel())
    with pytest.raises(nav.XNavUndecodedError):
        nav.encode_implant_pb(30, np.eye(4).ravel())
    with pytest.raises(nav.XNavUndecodedError):
        nav.mininavident_encrypted_tar({"plan.xml": b"<p/>"})
    with pytest.raises(TypeError):
        nav.xnav_export_dict(plan)  # bắt buộc image_position, không có frame CT mặc định
    xnav_doc = nav.xnav_export_dict(plan, image_position=(0.0, 0.0, 0.0))
    assert xnav_doc["frame_status"] == "ESTIMATED"
    assert xnav_doc["approval"] == "not_approved"
    assert "RESEARCH ONLY" in xnav_doc["label"]


# ------------------------------------------------------------------ R-13-02 (Protobuf wire oracle)


def _oracle_varint(n: int) -> bytes:
    buf = bytearray()
    while n >= 0x80:
        buf.append((n & 0x7F) | 0x80)
        n >>= 7
    buf.append(n)
    return bytes(buf)


def _oracle_ld(field_num: int, payload: bytes) -> bytes:
    return _oracle_varint((field_num << 3) | 2) + _oracle_varint(len(payload)) + payload


def _oracle_descriptor(
    msg_name: str,
    numbers,
    specs,
    *,
    default_values=None,
) -> bytes:
    default_values = default_values or {}
    out = _oracle_ld(1, msg_name.encode("utf-8"))
    for n in numbers:
        fname, label, ftype, type_name = specs.get(n, (f"auditField{n}", 1, 9, ""))
        fdesc = (
            _oracle_ld(1, fname.encode("utf-8"))
            + _oracle_varint((3 << 3) | 0) + _oracle_varint(n)
            + _oracle_varint((4 << 3) | 0) + _oracle_varint(label)
            + _oracle_varint((5 << 3) | 0) + _oracle_varint(ftype)
        )
        if type_name:
            fdesc += _oracle_ld(6, type_name.encode("utf-8"))
        if n in default_values:
            fdesc += _oracle_ld(7, default_values[n].encode("utf-8"))
        out += _oracle_ld(2, fdesc)
    return out


def _oracle_implant_desc(*, default_values=None) -> bytes:
    return _oracle_descriptor(
        "ImplantPB",
        range(1, 24),
        {
            1: ("identifier", 1, 17, ""),
            2: ("transform", 1, 11, ".xnav.RowMajorMatrixPB"),
            3: ("length", 1, 1, ""),
            4: ("apicalDiam", 1, 1, ""),
            5: ("occlusalDiam", 1, 1, ""),
            8: ("isLocked", 1, 8, ""),
            13: ("modelType", 1, 14, ".xnav.ModelTypePB"),
        },
        default_values=default_values,
    )


def _oracle_plan_desc() -> bytes:
    return _oracle_descriptor(
        "PlanPB",
        [n for n in range(1, 50) if n not in (21, 27)],
        {
            5: ("implants", 3, 11, ".xnav.ImplantPB"),
            9: ("fiducialData", 3, 11, ".xnav.FiducialsDataPB"),
            12: ("protoVersion", 2, 17, ""),
            49: ("activeQuadStripMaxilla", 1, 9, ""),
        },
    )


def _oracle_decode_wire(data: bytes):
    """Bộ giải mã wire thuần stdlib độc lập để đối chiếu ngược probe uint / sint32."""
    pos = 0
    items = []
    while pos < len(data):
        def read_v():
            nonlocal pos
            v, shift = 0, 0
            while True:
                b = data[pos]
                pos += 1
                v |= (b & 0x7F) << shift
                if b < 0x80:
                    return v
                shift += 7
        key = read_v()
        tag, wire = key >> 3, key & 7
        if wire == 0:
            items.append((tag, wire, read_v()))
        elif wire == 1:
            items.append((tag, wire, data[pos:pos + 8]))
            pos += 8
        elif wire == 2:
            ln = read_v()
            items.append((tag, wire, data[pos:pos + ln]))
            pos += ln
        else:
            raise AssertionError(f"unsupported wire {wire}")
    return items


def test_v213_independent_wire_oracle_matches_descriptors():
    imp_desc = _oracle_implant_desc()
    name_i, fields_i = nav.read_xnav_descriptor(imp_desc)
    assert name_i == "ImplantPB" and set(fields_i) == set(range(1, 24))
    assert (fields_i[1].kind, fields_i[2].kind, fields_i[3].kind, fields_i[4].kind, fields_i[5].kind) == (
        "sint32", "message", "double", "double", "double"
    )
    assert (fields_i[8].kind, fields_i[13].kind) == ("bool", "enum")

    plan_desc = _oracle_plan_desc()
    name_p, fields_p = nav.read_xnav_descriptor(plan_desc)
    assert name_p == "PlanPB" and len(fields_p) == 47
    assert set(range(1, 50)) - set(fields_p) == {21, 27}
    assert (fields_p[5].label, fields_p[9].label, fields_p[12].label, fields_p[49].kind) == (
        "repeated", "repeated", "required", "string"
    )

    # Đối chiếu thêm bằng google.protobuf nếu môi trường có cài (không skip phần oracle chính).
    try:
        dpb2 = importlib.import_module("google.protobuf.descriptor_pb2")
    except ImportError:
        dpb2 = None
    if dpb2 is not None:
        msg_i = dpb2.DescriptorProto()
        msg_i.ParseFromString(imp_desc)
        assert msg_i.name == "ImplantPB" and len(msg_i.field) == 23
        msg_p = dpb2.DescriptorProto()
        msg_p.ParseFromString(plan_desc)
        assert msg_p.name == "PlanPB" and len(msg_p.field) == 47


def test_v213_random_byte_truncation_and_fuzz_descriptors_and_payloads():
    imp_desc = _oracle_implant_desc()
    plan_desc = _oracle_plan_desc()
    imp_payload = b"".join(nav.pb_double(t, v) for t, v in ((3, 11.5), (4, 3.25), (5, 4.1)))
    plan_payload = _oracle_ld(5, b"\x08\x02") + _oracle_varint(12 << 3) + _oracle_varint(2) + _oracle_ld(49, b"ok")

    rng = np.random.default_rng(20261214)
    for blob in (imp_desc, plan_desc):
        cuts = sorted({0, 1, len(blob) // 2, len(blob) - 1} | set(int(i) for i in rng.integers(0, len(blob), 48)))
        for cut in cuts:
            with pytest.raises(nav.NavExportError):
                nav.read_xnav_descriptor(blob[:cut])

    # Cắt giữa trường trong payload (không rơi vào ranh giới hoàn chỉnh của trường tùy chọn) -> luôn lỗi.
    imp_valid_cuts = {0, 9, 18, len(imp_payload)}
    imp_bad_cuts = [i for i in range(1, len(imp_payload)) if i not in imp_valid_cuts]
    for cut in imp_bad_cuts:
        with pytest.raises(nav.NavExportError):
            nav.inspect_xnav_payload(imp_desc, imp_payload[:cut])

    # PlanPB mất tag 12 (required) hoặc bị cắt giữa trường đều phải từ chối; chỉ đoạn [tag5 + tag12] hoàn chỉnh là hợp lệ.
    plan_req_end = len(_oracle_ld(5, b"\x08\x02") + _oracle_varint(12 << 3) + _oracle_varint(2))
    plan_bad_cuts = [i for i in range(len(plan_payload)) if i != plan_req_end]
    for cut in plan_bad_cuts:
        with pytest.raises(nav.NavExportError):
            nav.inspect_xnav_payload(plan_desc, plan_payload[:cut])
    assert nav.inspect_xnav_payload(plan_desc, plan_payload[:plan_req_end])["emitted_counts"] == {5: 1, 12: 1}


def test_v213_varint_overflow_overlong_and_fake_wire_types():
    imp_desc = _oracle_implant_desc()
    plan_desc = _oracle_plan_desc()

    # Varint dài quá biên / tràn uint64 / tag giả / wire type giả (3,4,5,6,7).
    bad_payloads = [
        b"\x80",                                          # varint dở
        b"\xff" * 10,                                     # 10 byte varint tràn uint64
        b"\x08" + b"\x80" * 9 + b"\x02",                  # giá trị 1<<64 (tràn uint64)
        b"\x08" + b"\x80" * 10 + b"\x00",                 # 11 byte varint vượt 64 bit
        b"\x00\x00",                                      # tag 0
        _oracle_varint((1 << 29) << 3) + b"\x00",         # tag >= 2^29
        b"\x08" + _oracle_varint(1 << 32),                # sint32 vượt 32 bit
        _oracle_varint((8 << 3) | 0) + b"\x02",           # bool = 2 (>1)
        _oracle_varint((3 << 3) | 5) + struct.pack("<f", 1.0),  # float32 cho double
        _oracle_varint((3 << 3) | 0) + b"\x01",           # varint cho double
        _oracle_varint((3 << 3) | 3),                     # wire type 3 (start group)
        _oracle_varint((3 << 3) | 4),                     # wire type 4 (end group)
        _oracle_varint((3 << 3) | 6),                     # wire type 6
        _oracle_varint((3 << 3) | 7),                     # wire type 7
        _oracle_varint((1 << 3) | 2) + b"\x01\x00",       # wire 2 cho sint32
        _oracle_varint((2 << 3) | 0) + b"\x01",           # wire 0 cho message
        _oracle_varint((3 << 3) | 1) + struct.pack("<d", float("nan")),
        _oracle_varint((3 << 3) | 1) + struct.pack("<d", float("inf")),
        _oracle_varint((6 << 3) | 2) + b"\x02\xff\xfe",   # UTF-8 hỏng trong string
        _oracle_varint((2 << 3) | 2) + _oracle_varint(50) + b"abc",  # độ dài vượt biên
    ]
    for bad in bad_payloads:
        with pytest.raises(nav.NavExportError):
            nav.inspect_xnav_payload(imp_desc, bad)

    # Giới hạn > 1 MiB.
    with pytest.raises(nav.NavExportError):
        nav.inspect_xnav_payload(imp_desc, b"\x00" * ((1 << 20) + 1))

    # Sai wire type trên PlanPB (tag 49 string bị gửi wire 0).
    with pytest.raises(nav.NavExportError):
        nav.inspect_xnav_payload(plan_desc, _oracle_varint(12 << 3) + b"\x02" + _oracle_varint(49 << 3) + b"\x00")


def test_v213_repeated_absent_required_and_default_value():
    plan_desc = _oracle_plan_desc()
    req12 = _oracle_varint(12 << 3) + _oracle_varint(2)

    # Trường lặp 5 và 9 vắng mặt hoàn toàn (chỉ có 12 required) -> hợp lệ, không tự điền.
    res_min = nav.inspect_xnav_payload(plan_desc, req12)
    assert res_min["emitted_counts"] == {12: 1}
    assert res_min["doubles"] == {}

    # Trường lặp 5 (3 lần) và 9 (2 lần).
    rep = _oracle_ld(5, b"\x08\x02") * 3 + _oracle_ld(9, b"") * 2 + req12
    res_rep = nav.inspect_xnav_payload(plan_desc, rep)
    assert res_rep["emitted_counts"] == {5: 3, 9: 2, 12: 1}

    # Thiếu required 12 -> từ chối.
    with pytest.raises(nav.NavExportError, match="bắt buộc"):
        nav.inspect_xnav_payload(plan_desc, _oracle_ld(5, b"\x08\x02"))

    # Trường không lặp bị phát 2 lần (tag 12, tag 49 ở PlanPB; tag 3 ở ImplantPB).
    with pytest.raises(nav.NavExportError):
        nav.inspect_xnav_payload(plan_desc, req12 + req12)
    with pytest.raises(nav.NavExportError):
        nav.inspect_xnav_payload(plan_desc, req12 + _oracle_ld(49, b"a") + _oracle_ld(49, b"b"))

    imp_desc_with_default = _oracle_implant_desc(default_values={3: "13.0", 4: "4.0"})
    res_empty = nav.inspect_xnav_payload(imp_desc_with_default, b"")
    assert res_empty["emitted_counts"] == {} and res_empty["doubles"] == {}
    with pytest.raises(nav.NavExportError):
        nav.inspect_xnav_payload(imp_desc_with_default, nav.pb_double(3, 10.0) + nav.pb_double(3, 11.0))


def test_v213_r13_01_forced_uint_still_blocked_and_distinguishable():
    i4 = np.eye(4).ravel()
    with pytest.raises(nav.XNavUndecodedError):
        nav.encode_row_major_matrix_pb(i4)
    with pytest.raises(nav.XNavUndecodedError):
        nav.encode_row_major_matrix_pb(i4, packed_doubles=True)
    with pytest.raises(nav.XNavUndecodedError):
        nav.encode_row_major_matrix_pb(i4, row_col_as_varint=True)
    with pytest.raises(nav.XNavUndecodedError):
        nav.encode_implant_pb(30, i4, packed_doubles=True)

    # Nhánh ép uint vẫn chỉ là probe tổng hợp: ghi uint 4 (khi giải ZigZag sẽ thành 2 != 4).
    raw_mat = nav.encode_row_major_matrix_pb(i4, packed_doubles=True, row_col_as_varint=True)
    assert len(raw_mat) == 135
    decoded = _oracle_decode_wire(raw_mat)
    assert decoded[0] == (1, 0, 4) and decoded[1] == (2, 0, 4)
    # Nếu giải như sint32 ZigZag: (4 >> 1) ^ -(4 & 1) == 2 (sai so với 4).
    assert ((decoded[0][2] >> 1) ^ -(decoded[0][2] & 1)) == 2
    assert decoded[2][0] == 3 and decoded[2][1] == 2 and struct.unpack("<16d", decoded[2][2]) == tuple(i4)

    probe_imp = nav.encode_implant_pb(30, i4, packed_doubles=True, row_col_as_varint=True)
    inspected = nav.inspect_xnav_payload(_oracle_implant_desc(), probe_imp)
    assert inspected["emitted_counts"] == {1: 1, 2: 1} and inspected["doubles"] == {}


# ------------------------------------------------------------------ Safety & G1-G3 / ReviewGraph


def test_v213_safety_invariants_assert_rigid_review_graph_and_g1_g3():
    # 1. assert_rigid
    frames.assert_rigid(np.eye(4))
    for bad in (
        np.diag([-1.0, 1.0, 1.0, 1.0]),
        np.diag([2.0, 1.0, 1.0, 1.0]),
        np.array([[1.0, 0.0, 0.0, float("nan")], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 2.0]]),
    ):
        with pytest.raises(frames.FrameError):
            frames.assert_rigid(bad)

    # 2. ReviewGraph: AI/agent không bao giờ duyệt, không duyệt trước upstream, đổi bản làm superseded.
    g = ReviewGraph()
    g.add(Artifact("seg", "mask"))
    g.add(Artifact("plan", "implant_plan", depends_on=["seg"]))
    g.transition("seg", "under_review", by="dr_a")
    with pytest.raises(ReviewError):
        g.transition("seg", "approved", by="ai")
    with pytest.raises(ReviewError):
        g.transition("seg", "approved", by="agent-gemini")
    g.transition("plan", "under_review", by="dr_a")
    with pytest.raises(ReviewError):
        g.transition("plan", "approved", by="dr_a")
    g.transition("seg", "approved", by="dr_a")
    g.transition("plan", "approved", by="dr_a")
    assert g.can_render("plan")
    assert g.new_version("seg", by="dr_a") == ["plan"]
    assert not g.can_render("plan")

    # 3. Safety gates không có ngưỡng mặc định (fail-closed khi thiếu Constraint / PairSafetyConfig sai).
    with pytest.raises(SafetyLinkError):
        require_constraints_for(["clearance_canal_path_mm"], [])
    with pytest.raises(SafetyLinkError):
        PairSafetyConfig(others=(), min_surface_distance_mm=1.5, max_axis_angle_deg=15.0)
    solid = ImplantSolid("other", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 10.0, 4.0, 4.0)
    with pytest.raises(SafetyLinkError):
        PairSafetyConfig(others=(solid,), min_surface_distance_mm=-1.0, max_axis_angle_deg=15.0)

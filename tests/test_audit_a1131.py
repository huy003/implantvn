"""AUDIT-31: thanh tra độc lập A11-31 (RESEARCH ONLY, dữ liệu tổng hợp).

Test thường = tính chất phải giữ. ``xfail(strict=True)`` = lưu ý M* trong docs/audit/AUDIT_A11_31.md;
khi thợ sửa xong, XPASS sẽ báo để gỡ marker.
"""
from dataclasses import replace

import numpy as np
import pydicom
import pytest
from pydicom.encaps import encapsulate

crown = pytest.importorskip("ivn.crown")
if not hasattr(crown, "resolve_collisions_bsr"):
    pytest.skip("A11-31 chưa merge", allow_module_level=True)

from ivn.crown_eval import ThicknessProfile, audit_wall_thickness
from ivn.geom import dicom_io
from ivn.geom.dicom_write import write_dicom, write_multiframe_ct
from ivn.margin_line import MarginLineError
from ivn.mesh_io import MeshIOError, load_mesh, write_mesh
from tests.margin_line_meshes import stump_with_shoulder
from tests.test_crown_eval import box, config
from tests.test_margin_line import bsr_params, dc_params, dist_to_margin, trace

CROWN = box((-5, -5, -5), (5, 5, 5))
SETTINGS = crown.CollisionSettings([0, 0, 1], [[0, 0, 0]], config())


def _ct(tmp_path, bits_stored):
    frames = np.random.default_rng(31).integers(-2048, 2047, (3, 16, 16)).astype(np.int16)
    write_multiframe_ct(tmp_path / "a.dcm", frames, positions=[[1, 2, z] for z in range(3)],
                        pixel_spacing=(0.3, 0.5), slice_thickness=1, bits_stored=bits_stored,
                        per_frame_rescale=True, rescale_slope=[1, 2, 1], rescale_intercept=[0, -7, 3])
    return tmp_path / "a.dcm"


def _rle(path):
    ds = pydicom.dcmread(path)
    ds.compress(pydicom.uid.RLELossless)
    write_dicom(path, ds)
    return pydicom.dcmread(path)


@pytest.mark.parametrize("bits_stored", [12, 16])
def test_rle_signed_parity(tmp_path, bits_stored):
    path = _ct(tmp_path, bits_stored)
    ref = dicom_io.load_series(tmp_path)
    _rle(path)
    got = dicom_io.load_series(tmp_path)
    np.testing.assert_array_equal(got.data, ref.data)
    np.testing.assert_array_equal(got.affine, ref.affine)


@pytest.mark.parametrize("damage", ["short_payload", "missing_frame", "extra_frame"])
def test_rle_damage_never_returns_volume(tmp_path, damage):
    path = _ct(tmp_path, 16)
    ds = _rle(path)
    encaps = pydicom.encaps
    if hasattr(encaps, "generate_frames"):
        frames = list(encaps.generate_frames(ds.PixelData, number_of_frames=3))
    else:
        frames = list(encaps.generate_pixel_data_frame(ds.PixelData, 3))
    if damage == "short_payload":
        frames[1] = frames[1][:len(frames[1]) // 2 * 2 - 64]
    elif damage == "missing_frame":
        frames = frames[:2]
    else:
        frames.append(frames[0])
    ds.PixelData = encapsulate(frames)
    write_dicom(path, ds)
    with pytest.raises(dicom_io.IngestError):
        dicom_io.load_series(tmp_path)


def test_fallback_decoder_wrong_dtype_is_rejected(tmp_path, monkeypatch):
    path = _ct(tmp_path, 16)
    _rle(path)

    def missing(_):
        raise RuntimeError("no codec")

    monkeypatch.setattr(pydicom.dataset.Dataset, "pixel_array", property(missing))
    monkeypatch.setattr(dicom_io, "_decode_via_sitk", lambda _: np.zeros((3, 16, 16), np.uint16))
    with pytest.raises(dicom_io.IngestError, match="không khớp"):
        dicom_io.load_series(tmp_path)


@pytest.mark.parametrize("ext", ["ply", "obj"])
def test_mesh_truncated_or_all_degenerate_rejected(tmp_path, ext):
    path = tmp_path / ("a." + ext)
    with pytest.raises(MeshIOError):
        write_mesh(path, CROWN[0], np.zeros((2, 3), int), strict=False)
    with pytest.raises(MeshIOError):
        write_mesh(path, CROWN[0], CROWN[1].astype(float))
    write_mesh(path, *CROWN)
    path.write_bytes(path.read_bytes()[:-7])
    with pytest.raises(MeshIOError):
        load_mesh(path)


@pytest.mark.xfail(strict=True, reason="M3: PLY nhị phân thừa 1 newline cuối bị từ chối (bản trước nhận)")
def test_ply_trailing_newline_accepted(tmp_path):
    path = tmp_path / "a.ply"
    write_mesh(path, *CROWN)
    path.write_bytes(path.read_bytes() + b"\n")
    assert len(load_mesh(path)[1]) == len(CROWN[1])


@pytest.mark.xfail(strict=True, reason="M4: strict=True không áp dụng cho STL")
def test_stl_strict_rejects_degenerate(tmp_path):
    v = CROWN[0]
    triangles = v[CROWN[1]].tolist() + [[v[0], v[0], v[1]]]
    body = "".join(
        "facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {x} {y} {z}\n" for x, y, z in t)
        + "endloop\nendfacet\n" for t in triangles)
    path = tmp_path / "a.stl"
    path.write_text("solid a\n" + body + "endsolid a\n", encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(path, strict=True)


@pytest.mark.parametrize("noise", [0.0, 0.02])
@pytest.mark.parametrize("origin", [[0, 0, 0], [1, 0, 0]])
def test_top_click_off_axis_with_noise(noise, origin):
    v, f = stump_with_shoulder(0.2, 144, aligned=True, noise=noise)
    result = trace(v, f, [[1.5, 1, 7]], bsr_params(), axis_origin=origin)
    assert "dentcraft_propose_pass=ESTIMATED" in result.provenance["run_notes"]
    assert dist_to_margin(result.points).max() < 0.1


def test_shoulder_click_stays_on_bsr_route():
    v, f = stump_with_shoulder(0.2, 144, aligned=True)
    result = trace(v, f, [[5, 0, 3]], bsr_params())
    assert "dentcraft_propose_pass=ESTIMATED" not in result.provenance["run_notes"]
    assert dist_to_margin(result.points).max() < 1e-10


@pytest.mark.parametrize("points", [[[4, 0, 5]], [[5, 0, 3], [-5, 0, 3]]])
def test_dentcraft_without_proposal_fails_closed(points):
    v, f = stump_with_shoulder(0.2, 144, aligned=True)
    with pytest.raises(MarginLineError):
        trace(v, f, points, dc_params())


@pytest.mark.xfail(strict=True, reason="M2 (có từ trước): click mép mặt nhai trả vòng z=7, không phải bờ z=3")
def test_occlusal_rim_click_does_not_return_wrong_loop():
    v, f = stump_with_shoulder(0.2, 144, aligned=True)
    try:
        result = trace(v, f, [[4, 0, 7]], bsr_params())
    except MarginLineError:
        return
    assert dist_to_margin(result.points).max() < 0.5


def test_collision_failure_and_wall_loss_leave_input_untouched():
    before = CROWN[0].copy()
    opposing = box((-4, -4, 4.9), (4, 4, 7))
    near_wall = [[0, 0, 3.95]]  # thành 1,05 mm lúc đầu, 0,95 mm sau khi dời 0,1 mm; sàn 1,0 mm
    settings = replace(SETTINGS, inner_wall_lps=near_wall, config=config(min_wall_mm=1.0))
    with pytest.raises(crown.CrownError):
        crown.resolve_collisions_bsr(CROWN, [], opposing_mesh=opposing, settings=settings)
    np.testing.assert_array_equal(CROWN[0], before)


@pytest.mark.parametrize("wall", [np.empty((0, 3)), [[np.nan, 0, 0]], [[6, 0, 0]], None])
def test_missing_or_bad_intaglio_never_yields_candidate(wall):
    with pytest.raises(Exception) as info:
        crown.resolve_collisions_bsr(CROWN, [], opposing_mesh=box((-4, -4, 4.9), (4, 4, 7)),
                                     settings=replace(SETTINGS, inner_wall_lps=wall))
    assert type(info.value).__name__ in ("CrownError", "CrownEvalError")


def test_open_or_inverted_envelope_rejected():
    opposing = box((-4, -4, 4.9), (4, 4, 7))
    for faces in (CROWN[1][:-1], CROWN[1][:, ::-1]):
        with pytest.raises((crown.CrownError, Exception), match="closed|outward|watertight"):
            crown.resolve_collisions_bsr((CROWN[0], faces), [], opposing_mesh=opposing, settings=SETTINGS)


def test_static_analysis_without_settings_reports_penetration(tmp_path):
    a, b = tmp_path / "a.ply", tmp_path / "b.ply"
    write_mesh(a, *CROWN)
    write_mesh(b, *box((-2, -2, 4.9), (2, 2, 7)))
    result = crown.analyze_crown_contacts(a, b, contact_tolerance_mm=0, min_size_mm=0.01, max_size_mm=30)
    assert result.occlusal_contact.penetrating
    assert result.occlusal_contact.max_penetration_mm == pytest.approx(0.1, abs=1e-6)
    assert result.mesial_contact is None and "collision" not in result.qc_reports


@pytest.mark.xfail(strict=True, reason="M5: không có trần dời/co; co 80% bề rộng vẫn trả ESTIMATED")
def test_extreme_squeeze_is_rejected():
    left, right = box((-10, -5, -5), (-1, 5, 5)), box((1, -5, -5), (10, 5, 5))
    with pytest.raises(crown.CrownError):
        crown.resolve_collisions_bsr(CROWN, [left, right], settings=SETTINGS)


@pytest.mark.xfail(strict=True, reason="M6: yêu cầu bề dày phụ thuộc thứ tự mặt khi mẫu cách đều thành và mặt nhai")
def test_thickness_requirement_independent_of_face_order():
    ring = np.array([[5, -5, -5], [5, 5, -5], [-5, 5, -5], [-5, -5, -5]], float)
    profile = ThicknessProfile(ring, np.array([0, 0, 1]), 0.5, 1.0, 2.0, 1.0)
    verdicts = {
        audit_wall_thickness([[3.5, 0, 3.5]], (CROWN[0], np.roll(CROWN[1], k, axis=0)),
                             config=config(), profile=profile).below_minimum
        for k in range(len(CROWN[1]))
    }
    assert len(verdicts) == 1

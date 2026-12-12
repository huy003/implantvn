"""A11-31. Analytic geometry and compressed Enhanced CT regressions."""
from dataclasses import replace

import numpy as np
import pydicom
import pytest
from pydicom.encaps import encapsulate

from ivn.crown import (
    CollisionSettings, CrownError, analyze_crown_contacts, required_thickness,
    resolve_collisions_bsr,
)
from ivn.crown_eval import ThicknessProfile, audit_wall_thickness
from ivn.geom import dicom_io
from ivn.geom.dicom_write import write_dicom, write_multiframe_ct
from ivn.mesh_io import MeshIOError, load_mesh, write_mesh
from tests.margin_line_meshes import stump_with_shoulder
from tests.test_crown_eval import box, config
from tests.test_margin_line import bsr_params, dc_params, dist_to_margin, trace


def _enhanced(path):
    frames = np.arange(-96, 96, dtype=np.int16).reshape(3, 8, 8)
    write_multiframe_ct(path, frames, positions=[[3, 4, z] for z in (2, 1, 0)],
                        pixel_spacing=(0.4, 0.2), slice_thickness=1,
                        per_frame_rescale=True, rescale_slope=[1, 2, 3],
                        rescale_intercept=[-5, 10, 20])
    return frames


def test_rle_enhanced_native_and_broken_segments(tmp_path):
    path = tmp_path / "rle.dcm"
    _enhanced(path)
    ref = dicom_io.load_series(tmp_path)
    ds = pydicom.dcmread(path)
    ds.compress(pydicom.uid.RLELossless)
    write_dicom(path, ds)
    result = dicom_io.load_series(tmp_path)
    np.testing.assert_array_equal(result.data, ref.data)
    np.testing.assert_array_equal(result.affine, ref.affine)
    assert result.provenance["pixel_decoder"] == "pydicom"
    ds.PixelData = encapsulate([bytes(66)] * 3)
    write_dicom(path, ds)
    with pytest.raises(dicom_io.IngestError, match="RLE"):
        dicom_io.load_series(tmp_path)


@pytest.mark.parametrize("codec,start", [("90", b"\xff\x4f\xff\x51"), ("80", b"\xff\xd8")])
def test_missing_codec_fallback_retains_frame_order_and_rescale(tmp_path, monkeypatch, codec, start):
    path = tmp_path / "test.dcm"
    frames = _enhanced(path)
    ds = pydicom.dcmread(path)
    ds.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.4." + codec
    ds.PixelData = encapsulate([start + bytes(32) + b"\xff\xd9"] * 3)
    ds["PixelData"].VR = "OB"
    ds["PixelData"].is_undefined_length = True
    write_dicom(path, ds)

    def missing(_):
        raise RuntimeError("missing decoder")

    monkeypatch.setattr(pydicom.dataset.Dataset, "pixel_array", property(missing))
    monkeypatch.setattr(dicom_io, "_decode_via_sitk", lambda _: frames)
    result = dicom_io.load_series(tmp_path)
    assert result.provenance["pixel_decoder"] == "SimpleITK/GDCM"
    assert not result.provenance["lossy"]
    np.testing.assert_array_equal(result.data, [3 * frames[2] + 20, 2 * frames[1] + 10, frames[0] - 5])
    np.testing.assert_allclose(result.affine[:3, :3], np.diag([0.2, 0.4, 1]))
    monkeypatch.setattr(dicom_io, "_decode_via_sitk", lambda _: frames[:-1])
    with pytest.raises(dicom_io.IngestError, match="shape"):
        dicom_io.load_series(tmp_path)
    del ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing
    write_dicom(path, ds)
    with pytest.raises(dicom_io.IngestError, match="PixelSpacing"):
        dicom_io.load_series(tmp_path)


@pytest.mark.parametrize("extension", ["PLY", "obj"])
def test_indexed_mesh_roundtrip_and_rejection(tmp_path, extension):
    path = tmp_path / ("mão." + extension)
    v, f = box((-1, -2, -3), (np.pi, 2, 3))
    v = np.vstack((v, v[0]))  # Preserve even unused duplicate vertices.
    assert write_mesh(path, v, f) == len(f)
    a, b = load_mesh(path, strict=True)
    np.testing.assert_array_equal(a, v)
    np.testing.assert_array_equal(b, f)
    for bad in (np.nan, np.inf):
        invalid = v.copy()
        invalid[0, 0] = bad
        with pytest.raises(MeshIOError):
            write_mesh(path, invalid, f)
    with pytest.raises(MeshIOError):
        write_mesh(path, v, f[:0])
    f[0, 1] = f[0, 0]
    with pytest.raises(MeshIOError, match="degenerate"):
        write_mesh(path, v, f)
    with pytest.warns(RuntimeWarning, match="degenerate"):
        write_mesh(path, v, f, strict=False)
    with pytest.raises(MeshIOError, match="degenerate"):
        load_mesh(path, strict=True)
    path.write_bytes(b"")
    with pytest.raises(MeshIOError):
        load_mesh(path)


@pytest.mark.parametrize("params", [bsr_params(), dc_params()])
def test_top_click_finds_shoulder(params):
    v, f = stump_with_shoulder(0.2, 144, aligned=True)
    result = trace(v, f, [[0, 0, 7]], params)
    assert "dentcraft_propose_pass=ESTIMATED" in result.provenance["run_notes"]
    assert dist_to_margin(result.points).max() < 1e-10
    assert len(np.unique(result.vertex_ids)) == len(result.points) == 144


def test_smoothstep_targets_and_bad_inputs():
    params = dict(margin_mm=0.4, wall_mm=1.0, occlusal_mm=2.0, ramp_mm=2.0)
    np.testing.assert_allclose(
        required_thickness([0, 2, 3, 1, 2], [1, 0, 0.5, 0.25, -1], **params),
        [0.4, 1, 2, 0.95, 1],
    )
    for d, dot in ((-1, 0), (np.nan, 0), (1, np.inf), (1, 1.1), (True, 0)):
        with pytest.raises(CrownError):
            required_thickness(d, dot, **params)
    with pytest.raises(CrownError):
        required_thickness(1, 0, **dict(params, ramp_mm=0))


CROWN = box((-5, -5, -5), (5, 5, 5))
RIGHT = box((4.9, -5, -5), (10, 5, 5))
LEFT = box((-10, -5, -5), (-4.9, 5, 5))
SETTINGS = CollisionSettings([0, 0, 1], [[0, 0, 0]], config())


def test_collision_priority_and_translation():
    opposing = box((-4, -4, 4.999), (4, 4, 7))
    result = resolve_collisions_bsr(CROWN, [RIGHT], opposing_mesh=opposing, settings=SETTINGS)
    assert result.status == "ESTIMATED"
    assert result.modes == (0,) + (1,) * 20
    np.testing.assert_allclose(result.vertices_lps, CROWN[0] - [0.1, 0, 0.005])
    assert result.min_sampled_wall_mm == pytest.approx(4.9)


@pytest.mark.parametrize("x_axis", [0, 1])
def test_two_sided_squeeze_preserves_orientation(x_axis):
    def pose(mesh):
        return np.roll(mesh[0], x_axis, axis=1) + [10, -5, 2], mesh[1]

    settings = replace(SETTINGS, mesiodistal_lps=np.eye(3)[x_axis], inner_wall_lps=[[10, -5, 2]])
    result = resolve_collisions_bsr(pose(CROWN), [pose(LEFT), pose(RIGHT)], settings=settings)
    assert result.modes == (2,) * 5
    expected = np.full(3, 10.)
    expected[x_axis] *= 0.995 ** 5
    np.testing.assert_allclose(np.ptp(result.vertices_lps, axis=0), expected)
    np.testing.assert_array_equal(result.faces, CROWN[1])


def test_enclosed_neighbour_and_unresolved_collision_raise_without_mutation():
    original = CROWN[0].copy()
    hidden = box((2, -1, -1), (3, 1, 1))
    with pytest.raises(CrownError, match="did not converge"):
        resolve_collisions_bsr(CROWN, [hidden], settings=replace(SETTINGS, max_iterations=1))
    with pytest.raises(CrownError):
        resolve_collisions_bsr((CROWN[0], CROWN[1][:, ::-1]), [RIGHT], settings=SETTINGS)
    np.testing.assert_array_equal(CROWN[0], original)


def test_profile_and_material_floor_block_wall_loss():
    ring = np.array([[4, -1, -1], [4, 1, -1], [4, 1, 1], [4, -1, 1]])
    profile = ThicknessProfile(ring, np.array([0, 0, 1]), 0.2, 0.95, 1.5, 1)
    samples = [[4, 0, 0], [0, 0, 3.5]]
    assert not audit_wall_thickness(samples, CROWN, config=config(), profile=profile).below_minimum
    assert audit_wall_thickness([[4, 0, -1]], CROWN, config=config(min_wall_mm=1.01),
                                profile=profile).below_minimum
    with pytest.raises(CrownError, match="thickness"):
        resolve_collisions_bsr(CROWN, [RIGHT], settings=replace(SETTINGS, inner_wall_lps=samples, profile=profile))
    with pytest.raises(CrownError, match="leave"):
        resolve_collisions_bsr(CROWN, [RIGHT], settings=replace(SETTINGS, inner_wall_lps=[[6, 0, 0]]))


def test_analysis_uses_adjusted_mesh(tmp_path):
    crown, opposing = tmp_path / "outer.ply", tmp_path / "opp.obj"
    write_mesh(crown, *CROWN)
    write_mesh(opposing, *box((-2, -2, 4.998), (2, 2, 7)))
    result = analyze_crown_contacts(crown, opposing, contact_tolerance_mm=0,
                                    min_size_mm=0.01, max_size_mm=30, collision_settings=SETTINGS)
    assert result.qc_reports["collision"]["modes"] == (0,)
    np.testing.assert_allclose(result.crown_vertices, CROWN[0] - [0, 0, 0.005])


def test_tilted_proximal_contact_and_tiny_overlap():
    from scipy.spatial.transform import Rotation

    r = Rotation.from_rotvec([0.1, 0.3, 0.4]).as_matrix()
    settings = replace(SETTINGS, mesiodistal_lps=r[:, 0], direction_lps=r[:, 2])
    crown = (CROWN[0] @ r.T, CROWN[1])
    tooth = (RIGHT[0] @ r.T, RIGHT[1])
    result = resolve_collisions_bsr(crown, [tooth], settings=settings)
    assert result.modes == (1,) * 20
    np.testing.assert_allclose(result.vertices_lps, crown[0] - 0.1 * r[:, 0])
    slight = (tooth[0] + (0.1 - 1e-6) * r[:, 0], tooth[1])
    assert resolve_collisions_bsr(crown, [slight], settings=settings).modes == (1,)


def test_face_crossing_without_interior_vertices():
    cross = box((-6, -1, 4.992), (6, 1, 6))
    result = resolve_collisions_bsr(CROWN, [], opposing_mesh=cross, settings=SETTINGS)
    assert result.modes == (0, 0)

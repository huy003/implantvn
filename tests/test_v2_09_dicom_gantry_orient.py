"""V2-09 analytical probes. No patient data or external model required."""
import math

import numpy as np
import pydicom
import pytest
from scipy.ndimage import center_of_mass
from scipy.spatial.transform import Rotation

from ivn.geom.dicom_io import IngestError, Volume, load_series
from ivn.geom.dicom_write import write_dicom, write_multiframe_ct
from ivn.geom.grid import GeometryError, LabelMap
from ivn.geom.phantom import voxel_world, write_phantom
from ivn.pano import PanoConfig, assign_fdi_numbers, fit_arch_curve
from ivn.seg_post import SegPostError, arch_support_roi, slice_signal_seed
from ivn.seg_runner import SegmentationResult


def _tilted(folder, shift=(0.125, -0.25), *, fault=None):
    # Oblique IOP with a horizontal normal: sorting on LPS Z alone is wrong.
    x, y, z = np.array([[0.8, 0.6, 0], [0, 0, -1], [-0.6, 0.8, 0]])
    step = z + x * shift[0] + y * shift[1]
    pos = np.array([np.array([7, 9, 11]) + k * step for k in range(5)])
    data = np.zeros((5, 15, 19), dtype=np.int16)
    data[:, 7, 9] = np.arange(1, 6) * 100
    if fault == "nonlinear":
        pos[2] += 0.011 * y
    elif fault == "missing":
        pos[3:] += step
    elif fault == "duplicate":
        pos[2] = pos[1]
    path = folder / "oblique.dcm"
    write_multiframe_ct(path, data[::-1], positions=pos[::-1], orientation=[*x, *y],
                        pixel_spacing=(0.5, 0.25), slice_thickness=1,
                        rescale_slope=[5, 4, 3, 2, 1], per_frame_rescale=True,
                        rescale_intercept=[0] * 5, rescale_type="US")
    ds = pydicom.dcmread(path)
    angle = math.degrees(math.atan(math.hypot(*shift)))
    if fault != "absent":
        ds.GantryDetectorTilt = round(20 if fault == "angle" else angle, 9)
    write_dicom(path, ds)
    return pos + 9 * 0.25 * x + 7 * 0.5 * y


@pytest.mark.parametrize("shift", [(0.125, -0.25), (-0.0625, 0.125), (0, -0.15)])
def test_gantry_centroid_each_plane_and_rescale(tmp_path, shift):
    expected = _tilted(tmp_path, shift)
    vol = load_series(tmp_path)
    assert vol.spacing == pytest.approx((0.25, 0.5, 1))
    rot = vol.affine[:3, :3] / vol.spacing
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
    assert np.linalg.det(rot) == pytest.approx(1)
    for k, plane in enumerate(vol.data):
        j, i = center_of_mass(plane)
        np.testing.assert_allclose(vol.index_to_lps([i, j, k])[0], expected[k], atol=1e-6, rtol=0)
        assert plane.sum() == pytest.approx(100 * (k + 1)**2)
    assert vol.provenance["gantry_tilt"]["max_position_error_mm"] < 1e-9
    assert "GANTRY_TILT_RESAMPLED_COMMON_FOV" in vol.provenance["warnings"]
    assert vol.provenance["intensity_unit"] == "unknown"


@pytest.mark.parametrize("fault", ["absent", "angle", "nonlinear", "missing", "duplicate"])
def test_gantry_unverifiable(tmp_path, fault):
    _tilted(tmp_path, fault=fault)
    with pytest.raises(IngestError):
        load_series(tmp_path)


@pytest.mark.parametrize("shift", [(0, 0), (2, 0)])
def test_tag_alone_or_no_common_fov(tmp_path, shift):
    _tilted(tmp_path, shift, fault="angle" if not any(shift) else None)
    with pytest.raises(IngestError):
        load_series(tmp_path)


@pytest.mark.parametrize("shared", [True, False])
def test_enhanced_acquisition_details_and_conflicting_tags(tmp_path, shared):
    _tilted(tmp_path)
    path = tmp_path / "oblique.dcm"
    ds = pydicom.dcmread(path)
    angle = ds.GantryDetectorTilt
    del ds.GantryDetectorTilt
    groups = ds.SharedFunctionalGroupsSequence if shared else ds.PerFrameFunctionalGroupsSequence
    for group in groups:
        item = pydicom.Dataset()
        item.GantryDetectorTilt = angle
        group.CTAcquisitionDetailsSequence = [item]
    write_dicom(path, ds)
    assert load_series(tmp_path).data.shape == (5, 13, 17)
    ds.GantryDetectorTilt = 0
    write_dicom(path, ds)
    with pytest.raises(IngestError, match="GantryDetectorTilt"):
        load_series(tmp_path)


def test_classic_ct_linear_field_all_voxels_and_inconsistent_tag(tmp_path):
    grid = write_phantom(tmp_path, spacing=(0.25, 0.5, 1))
    for path in tmp_path.glob("*.dcm"):
        ds = pydicom.dcmread(path)
        k = grid["shape"][0] - int(ds.InstanceNumber)
        ds.GantryDetectorTilt = round(-math.degrees(math.atan(0.125)), 9)
        ds.ImagePositionPatient[1] -= k * 0.125
        x0, y0, z = map(float, ds.ImagePositionPatient)
        j, i = np.indices((ds.Rows, ds.Columns))
        field = 4 * (x0 + i * 0.25) + 8 * (y0 + j * 0.5) + 3 * z
        ds.PixelData = field.astype("<i2").tobytes()
        write_dicom(path, ds)
    vol = load_series(tmp_path)
    x, y, z = voxel_world(vol.affine, vol.data.shape)
    np.testing.assert_array_equal(vol.data, 4 * x + 8 * y + 3 * z)
    del ds.GantryDetectorTilt
    write_dicom(path, ds)
    with pytest.raises(IngestError, match="GantryDetectorTilt"):
        load_series(tmp_path)


def _jaw(angles, jaw):
    # Thick base below a U. Left and right arms have unequal widths.
    k, j, i = np.indices((32, 45, 65))
    u = (j <= 40) & (j >= 3) & ((i < 5) | (i > 56) | (j < 9))
    data = np.where(k < 21, True, u)
    if jaw == "upper":
        data = data[::-1].copy()
    affine = np.eye(4)
    affine[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    affine[:3, 3] = [12, 22, 32]
    arch = np.array([[2, 38, 25], [32, 6, 25], [61, 38, 25]])
    return LabelMap(data, affine), arch @ affine[:3, :3].T + affine[:3, 3]


@pytest.mark.parametrize("angles", [(0, 0, 0), (15, -22, 38), (-17, 14, -46)])
@pytest.mark.parametrize("jaw", ["upper", "lower"])
def test_base_crop_no_resampling_or_lr_swap(angles, jaw):
    lm, arch = _jaw(angles, jaw)
    original = lm.data.copy()
    roi, report = arch_support_roi(lm, jaw=jaw, arch_lps=arch, structure_role="support")
    assert report["status"] == "ESTIMATED" and 7 <= report["depth_mm"] < 11
    np.testing.assert_array_equal(lm.data, original)
    np.testing.assert_array_equal(roi.affine, lm.affine)
    depth = np.arange(32) if jaw == "upper" else np.arange(31, -1, -1)
    expected = original & (depth[:, None, None] <= report["depth_mm"])
    np.testing.assert_array_equal(roi.data, expected)
    k = 0 if jaw == "upper" else 31
    assert roi.data[k, 28, :32].sum() == 5
    assert roi.data[k, 28, 32:].sum() == 8
    with pytest.raises(SegPostError):
        arch_support_roi(lm, jaw=jaw, arch_lps=arch[::-1], structure_role="support")


def test_ambiguous_orientation_hazard_and_reflected_grid():
    lm, arch = _jaw((0, 0, 0), "lower")
    for points in (None, arch * [1, -1, 1]):
        roi, report = arch_support_roi(lm, jaw="lower", arch_lps=points, structure_role="support")
        assert report["status"] == "unchanged"
        np.testing.assert_array_equal(roi.data, lm.data)
    with pytest.raises(SegPostError):
        arch_support_roi(lm, jaw="lower", arch_lps=arch, structure_role="hazard")
    with pytest.raises(GeometryError):
        LabelMap(lm.data, lm.affine @ np.diag([-1, 1, 1, 1]))


def test_solid_base_and_proper_double_flip():
    lm, arch = _jaw((0, 0, 0), "lower")
    block = LabelMap(np.ones_like(lm.data), lm.affine)
    roi, report = arch_support_roi(block, jaw="lower", arch_lps=arch, structure_role="support")
    assert report["reason"] == "ambiguous_horseshoe" and roi.data.all()
    # Two reversed storage axes are legal if the affine compensates both.
    reverse = np.diag([-1, 1, -1, 1])
    reverse[:3, 3] = [64, 0, 31]
    flipped = LabelMap(lm.data[::-1, :, ::-1], lm.affine @ reverse)
    result, report = arch_support_roi(flipped, jaw="lower", arch_lps=arch, structure_role="support")
    assert report["status"] == "ESTIMATED"
    regular, _ = arch_support_roi(lm, jaw="lower", arch_lps=arch, structure_role="support")
    np.testing.assert_array_equal(result.data[::-1, :, ::-1], regular.data)
    np.testing.assert_array_equal(result.affine @ reverse, regular.affine)


def test_missing_teeth_remains_unresolved_with_support():
    lm, points = _jaw((0, 0, 0), "lower")
    seg = SegmentationResult({"mandible": lm}, {2: "mandible"}, "test", "cpu", "a" * 64,
                             False, 0, {"review_status": "draft_ai"})
    vol = Volume(np.zeros(lm.shape, np.float32), lm.affine, lm.spacing, "test")
    cfg = PanoConfig(3, 64, 1, 1, 2, 1, 32, 64, "mip", 1, 0.5, 1.5, 1, 20)
    arch = fit_arch_curve(points, config=cfg, arch_jaw="lower", volume=vol)
    result = assign_fdi_numbers(seg, vol, arch, config=cfg)
    assert result.status == "not_computable" and not result.present_fdi
    report = result.provenance["arch_support_comparison"]["lower"]
    assert report["roi_voxels"] < report["original_voxels"] == int(lm.data.sum())
    assert report["roi_seed_lps"] == (43, 25, 56)


def test_tensor_threshold_first_even_run_and_excluded_edges():
    at = np.float32(0.1)
    below, above = np.nextafter(at, np.float32(0)), np.nextafter(at, np.float32(1))
    # The last column would make the second run win. The last row is also ignored.
    signal = np.array([[below, above, above, at, above, above, 1], [1] * 7])
    assert slice_signal_seed(signal) == (1, 0)
    signal[0, 1:6] = at
    assert slice_signal_seed(signal) is None
    signal[0, -2] = above
    assert slice_signal_seed(signal) == (5, 0)


def test_row_sum_truncation_strict_max_and_raw_signal():
    values = np.array([[1.1, 0, 0, 0], [0, 0.9, 1, 100], [9] * 4])
    assert slice_signal_seed(values) == (0, 0)
    values[1, 1] = 1
    assert slice_signal_seed(values) == (1, 1)
    assert slice_signal_seed(np.zeros((0, 2), bool)) is None
    assert slice_signal_seed(np.zeros((2, 1), bool)) is None
    for invalid in (np.full((2, 2), np.nan), np.full((2, 2), np.inf),
                    np.array([[528, 588], [750, 810]], dtype=np.int16)):
        with pytest.raises(SegPostError):
            slice_signal_seed(invalid)

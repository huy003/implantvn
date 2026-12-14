"""AUDIT-V209 independent adversarial probes for team/V2-09 (ccc3469, base 01db266)."""
from __future__ import annotations

import math

import numpy as np
import pydicom
import pytest
from scipy.ndimage import center_of_mass
from scipy.spatial.transform import Rotation

from ivn.frames import FrameError, assert_rigid
from ivn.geom.dicom_io import IngestError, Volume, load_series
from ivn.geom.dicom_write import write_dicom, write_multiframe_ct
from ivn.geom.grid import GeometryError, LabelMap, validate_voxel_affine
from ivn.geom.phantom import write_phantom
from ivn.pano import PanoConfig, PanoError, assign_fdi_numbers, fit_arch_curve, render_panoramic
from ivn.seg_post import SegPostError, arch_support_roi, slice_signal_seed
from ivn.seg_runner import SegmentationResult


def _make_multiframe_tilted(
    folder,
    *,
    shift_ij=(0.125, -0.25),
    spacing_yxz=(0.5, 0.25, 1.0),
    shape_ji=(15, 19),
    n=5,
    iop=(0.8, 0.6, 0.0, 0.0, 0.0, -1.0),
    reverse_frames=False,
    angle_override=None,
    omit_angle=False,
    pos_perturb=None,
    fill_common_only=False,
):
    x = np.array(iop[:3], dtype=float)
    y = np.array(iop[3:], dtype=float)
    z = np.cross(x / np.linalg.norm(x), y / np.linalg.norm(y))
    sy, sx, sz = spacing_yxz
    step = sz * z + shift_ij[0] * sx * x + shift_ij[1] * sy * y
    pos = np.array([np.array([7.0, 9.0, 11.0]) + k * step for k in range(n)])
    if pos_perturb is not None:
        pos = pos + np.asarray(pos_perturb, dtype=float)

    data = np.zeros((n, *shape_ji), dtype=np.int16)
    if fill_common_only:
        data.fill(30000)
        drift_i = (n - 1) * shift_ij[0]
        drift_j = (n - 1) * shift_ij[1]
        start_i = int(math.ceil(max(drift_i, 0.0)))
        start_j = int(math.ceil(max(drift_j, 0.0)))
        size_i = shape_ji[1] - int(math.ceil(abs(drift_i)))
        size_j = shape_ji[0] - int(math.ceil(abs(drift_j)))
        for k in range(n):
            off_i = start_i - k * (drift_i / (n - 1))
            off_j = start_j - k * (drift_j / (n - 1))
            i0 = max(0, int(math.floor(off_i)))
            i1 = min(shape_ji[1] - 1, int(math.ceil(off_i + size_i - 1)))
            j0 = max(0, int(math.floor(off_j)))
            j1 = min(shape_ji[0] - 1, int(math.ceil(off_j + size_j - 1)))
            data[k, j0 : j1 + 1, i0 : i1 + 1] = 100
    else:
        data[:, shape_ji[0] // 2, shape_ji[1] // 2] = np.arange(1, n + 1) * 100

    frames = data[::-1] if reverse_frames else data
    positions = pos[::-1] if reverse_frames else pos
    slopes = [5, 4, 3, 2, 1][:n] if n <= 5 else [1.0] * n
    if reverse_frames and n <= 5:
        slopes = slopes[::-1]

    path = folder / "enh.dcm"
    write_multiframe_ct(
        path,
        frames,
        positions=positions,
        orientation=list(iop),
        pixel_spacing=(sy, sx),
        slice_thickness=sz,
        rescale_slope=slopes,
        per_frame_rescale=True,
        rescale_intercept=[0] * n,
        rescale_type="US",
    )
    ds = pydicom.dcmread(path)
    if not omit_angle:
        if angle_override is not None:
            ds.GantryDetectorTilt = angle_override
        else:
            tan_ang = math.hypot(shift_ij[0] * sx, shift_ij[1] * sy) / sz
            ds.GantryDetectorTilt = round(math.degrees(math.atan(tan_ang)), 9)
    write_dicom(path, ds)
    return path, pos


# --------------------------------------------------------------------------- 1. DICOM gantry tilt & Enhanced CT


@pytest.mark.parametrize("reverse_frames", [False, True])
@pytest.mark.parametrize("angle_sign", [1.0, -1.0])
def test_audit_enhanced_ct_order_and_extreme_tilt(tmp_path, reverse_frames, angle_sign):
    # Extreme 65 deg gantry tilt with anisotropic spacing (0.3, 0.7, 1.2) and sentinel outer border.
    tilt_deg = 65.0 * angle_sign
    sy, sx, sz = (0.7, 0.3, 1.2)
    shift_i_per_slice = math.tan(math.radians(tilt_deg)) * sz / sx
    sub = tmp_path / "extreme"
    sub.mkdir()
    _make_multiframe_tilted(
        sub,
        shift_ij=(shift_i_per_slice, 0.0),
        spacing_yxz=(sy, sx, sz),
        shape_ji=(12, 48),
        n=4,
        reverse_frames=reverse_frames,
        angle_override=round(tilt_deg, 9),
        fill_common_only=True,
    )
    vol = load_series(sub)
    assert vol.spacing == pytest.approx((sx, sy, sz))
    # Common FOV contains strictly 100.0 * slope (no 30000 outer border bleed / extrapolation).
    assert vol.data.shape[0] == 4
    assert vol.data.shape[2] >= 2
    for k in range(4):
        expected_val = 100.0 * (5 - k if not reverse_frames else 5 - k)
        # Note: sorting by IPP restores ascending k regardless of reverse_frames.
        np.testing.assert_allclose(vol.data[k], expected_val, atol=1e-4)


def test_audit_multifile_reversed_order_negative_tilt(tmp_path):
    grid = write_phantom(tmp_path, spacing=(0.5, 1.0, 2.0))
    tilt_deg = -20.0
    dy_per_slice = math.tan(math.radians(abs(tilt_deg))) * 2.0
    files = sorted(tmp_path.glob("*.dcm"))
    # Reorder files and negate IPP shift to test sorting by IPP.normal + negative tilt.
    for path in files:
        ds = pydicom.dcmread(path)
        k = grid["shape"][0] - int(ds.InstanceNumber)
        ds.GantryDetectorTilt = tilt_deg
        ds.ImagePositionPatient[1] -= k * dy_per_slice
        x0, y0, z = map(float, ds.ImagePositionPatient)
        j, i = np.indices((ds.Rows, ds.Columns))
        field = 2.0 * (x0 + i * 0.5) - 3.0 * (y0 + j * 1.0) + 5.0 * z
        ds.PixelData = np.rint(field).astype("<i2").tobytes()
        write_dicom(path, ds)
    vol = load_series(tmp_path)
    assert vol.provenance["gantry_tilt"]["angle_deg"] == pytest.approx(tilt_deg)
    assert vol.provenance["gantry_tilt"]["max_position_error_mm"] < 1e-9
    k_idx, j_idx, i_idx = np.indices(vol.data.shape)
    pts = np.column_stack([i_idx.ravel(), j_idx.ravel(), k_idx.ravel(), np.ones(vol.data.size)]) @ vol.affine.T
    expected = (2.0 * pts[:, 0] - 3.0 * pts[:, 1] + 5.0 * pts[:, 2]).reshape(vol.data.shape)
    np.testing.assert_allclose(vol.data, expected, atol=0.5)  # int16 rounding on source grid


@pytest.mark.parametrize("err_mm,should_pass", [(0.008, True), (0.012, False)])
def test_audit_tilt_ipp_discrepancy_boundary_0_01mm(tmp_path, err_mm, should_pass):
    # Nominal tilt matches tan(angle)*4*1.0 except for a transverse discrepancy on slice 2 (or endpoint).
    sub = tmp_path / "bound"
    sub.mkdir()
    perturb = np.zeros((5, 3))
    # Shift all slices linearly? No, shift slice 2 along y (col_dir = [0, 0, -1]) to test interior check.
    perturb[2, 2] = err_mm
    _make_multiframe_tilted(sub, shift_ij=(0.125, -0.25), pos_perturb=perturb)
    if should_pass:
        vol = load_series(sub)
        assert vol.provenance["gantry_tilt"]["max_position_error_mm"] == pytest.approx(err_mm, abs=1e-6)
    else:
        with pytest.raises(IngestError, match="sai số affine"):
            load_series(sub)


def test_audit_tilt_missing_tag_and_conflicting_fg_tags(tmp_path):
    # 1) Missing GantryDetectorTilt when shear is present -> IngestError
    sub1 = tmp_path / "missing_tag"
    sub1.mkdir()
    _make_multiframe_tilted(sub1, shift_ij=(0.125, 0.0), omit_angle=True)
    with pytest.raises(IngestError, match="gantry tilt"):
        load_series(sub1)

    # 2) Shared vs Per-frame CTAcquisitionDetailsSequence conflict -> IngestError
    sub2 = tmp_path / "fg_conflict"
    sub2.mkdir()
    path, _ = _make_multiframe_tilted(sub2, shift_ij=(0.125, 0.0))
    ds = pydicom.dcmread(path)
    angle = ds.GantryDetectorTilt
    del ds.GantryDetectorTilt
    sh_item = pydicom.Dataset()
    sh_item.GantryDetectorTilt = angle
    ds.SharedFunctionalGroupsSequence[0].CTAcquisitionDetailsSequence = [sh_item]
    pf_item = pydicom.Dataset()
    pf_item.GantryDetectorTilt = angle + 2.0
    ds.PerFrameFunctionalGroupsSequence[0].CTAcquisitionDetailsSequence = [pf_item]
    write_dicom(path, ds)
    with pytest.raises(IngestError, match="GantryDetectorTilt"):
        load_series(sub2)

    # 3) Partial per-frame CTAcquisitionDetailsSequence (one frame missing angle) -> IngestError
    sub3 = tmp_path / "fg_partial"
    sub3.mkdir()
    path3, _ = _make_multiframe_tilted(sub3, shift_ij=(0.125, 0.0))
    ds3 = pydicom.dcmread(path3)
    ang3 = ds3.GantryDetectorTilt
    del ds3.GantryDetectorTilt
    for f in range(4):
        it = pydicom.Dataset()
        it.GantryDetectorTilt = ang3
        ds3.PerFrameFunctionalGroupsSequence[f].CTAcquisitionDetailsSequence = [it]
    write_dicom(path3, ds3)
    with pytest.raises(IngestError, match="GantryDetectorTilt"):
        load_series(sub3)


@pytest.mark.parametrize("bad_angle", [90.0, -90.0, 95.0, float("nan"), float("inf")])
def test_audit_tilt_invalid_angle_domain(tmp_path, bad_angle):
    _make_multiframe_tilted(tmp_path, shift_ij=(0.125, 0.0), angle_override=bad_angle)
    with pytest.raises(IngestError):
        load_series(tmp_path)


def test_audit_duplicate_missing_nonorthogonal_iop_and_reflected_affine(tmp_path):
    # Non-orthogonal IOP -> IngestError
    sub1 = tmp_path / "nonortho"
    sub1.mkdir()
    _make_multiframe_tilted(sub1, iop=(1.0, 0.0, 0.0, 0.01, 1.0, 0.0))
    with pytest.raises(IngestError, match="trực giao"):
        load_series(sub1)

    # Duplicate slice -> IngestError
    sub2 = tmp_path / "dup"
    sub2.mkdir()
    _make_multiframe_tilted(sub2, pos_perturb=np.array([[0, 0, 0], [0, 0, 0], [0.6, -0.8, 0], [0, 0, 0], [0, 0, 0]]))
    with pytest.raises(IngestError):
        load_series(sub2)

    # Missing slice -> IngestError
    sub3 = tmp_path / "missing"
    sub3.mkdir()
    _make_multiframe_tilted(sub3, pos_perturb=np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [-0.6, 0.8, 0], [-0.6, 0.8, 0]]))
    with pytest.raises(IngestError):
        load_series(sub3)

    # Reflected affine det < 0 rejected by LabelMap, validate_voxel_affine, assert_rigid, and pano
    reflected = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(GeometryError):
        LabelMap(np.ones((3, 3, 3), dtype=bool), reflected)
    with pytest.raises(GeometryError):
        validate_voxel_affine(reflected)
    with pytest.raises(FrameError):
        assert_rigid(reflected)
    bad_vol = Volume(np.zeros((3, 3, 3), dtype=np.float32), reflected, (1.0, 1.0, 1.0), "u")
    cfg = PanoConfig(3, 16, 1, 1, 2, 1, 0, 2, "mip", 1, 0.5, 1.5, 1, 20)
    with pytest.raises(PanoError):
        fit_arch_curve(np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [2.0, 1.0, 1.0]]), config=cfg, arch_jaw="lower", volume=bad_vol)


# --------------------------------------------------------------------------- 2. Arch ROI crop & CBCT_LPS (R-15)


def _square_horseshoe(gap_width_deg: int, *, base_height=15, arch_height=10):
    data = np.zeros((base_height + arch_height, 200, 200), dtype=bool)
    j, i = np.indices((200, 200))
    dx, dy = i - 100.0, j - 100.0
    linf = np.maximum(np.abs(dx), np.abs(dy))
    ang = np.degrees(np.arctan2(dy, dx)) % 360.0
    bin_idx = np.floor(ang).astype(int) % 360
    start_empty = 90 - gap_width_deg // 2
    stop_empty = start_empty + gap_width_deg
    u = (linf >= 36.0) & (linf <= 40.0) & ~((bin_idx >= start_empty) & (bin_idx < stop_empty))
    data[base_height:, u] = True
    data[:base_height, 60:141, 60:141] = True
    lm = LabelMap(data, np.eye(4))
    z_top = float(base_height + arch_height - 2)
    arch = np.array([[60.0, 140.0, z_top], [100.0, 60.0, z_top], [140.0, 140.0, z_top]])
    return lm, arch


@pytest.mark.parametrize("gap_deg,expect_crop", [(59, False), (60, False), (61, True)])
def test_audit_horseshoe_posterior_gap_59_60_61(gap_deg, expect_crop):
    lm, arch = _square_horseshoe(gap_deg)
    roi, rep = arch_support_roi(lm, jaw="lower", arch_lps=arch, structure_role="support")
    if expect_crop:
        assert rep["status"] == "ESTIMATED"
        assert rep["roi_voxels"] < rep["original_voxels"]
    else:
        assert rep["status"] == "unchanged"
        assert rep["reason"] == "ambiguous_horseshoe"
        assert rep["roi_voxels"] == rep["original_voxels"]


def test_audit_bilateral_span_min_50mm_and_80_percent_and_ties():
    # Case A: span_x=80 (req=50), span_y=40 (req=32).
    # Base at k=0..3 (4mm), U-arch at k=4..24 (21mm) so trial<=20 stays strictly in U-arch.
    for arch_y_max, should_crop in [(32, True), (31, False)]:
        data = np.zeros((25, 60, 100), dtype=bool)
        data[:4, 10:51, 10:91] = True
        u = np.zeros((60, 100), dtype=bool)
        u[10 : 10 + arch_y_max + 1, 25:29] = True
        u[10 : 10 + arch_y_max + 1, 72:76] = True
        u[10:14, 25:76] = True
        data[4:, u] = True
        lm = LabelMap(data, np.eye(4))
        arch = np.array([[25.0, 40.0, 23.0], [50.0, 10.0, 23.0], [75.0, 40.0, 23.0]])
        roi, rep = arch_support_roi(lm, jaw="lower", arch_lps=arch, structure_role="support")
        if should_crop:
            assert rep["status"] == "ESTIMATED"
        else:
            assert rep["status"] == "unchanged"
            assert rep["reason"] == "insufficient_bilateral_span"

    # Equal-size disconnected left & right arms (component tie) -> fails bilateral span x_min < 0 < x_max
    data_tie = np.zeros((25, 60, 100), dtype=bool)
    data_tie[:4, 10:51, 10:91] = True
    data_tie[4:, 10:45, 10:20] = True
    data_tie[4:, 10:45, 80:90] = True
    lm_tie = LabelMap(data_tie, np.eye(4))
    arch_tie = np.array([[15.0, 42.0, 23.0], [50.0, 10.0, 23.0], [85.0, 42.0, 23.0]])
    roi_tie, rep_tie = arch_support_roi(lm_tie, jaw="lower", arch_lps=arch_tie, structure_role="support")
    assert rep_tie["status"] == "unchanged" and rep_tie["reason"] == "insufficient_bilateral_span"

    # Equal anterior + posterior gap tie (120 deg vs 120 deg) -> ambiguous_horseshoe
    data_gtie = np.zeros((25, 200, 200), dtype=bool)
    j, i = np.indices((200, 200))
    dx, dy = i - 100.0, j - 100.0
    linf = np.maximum(np.abs(dx), np.abs(dy))
    ang = np.degrees(np.arctan2(dy, dx)) % 360.0
    bin_idx = np.floor(ang).astype(int) % 360
    # Two equal 120-deg gaps around 90 (30..149) and 270 (210..329), with corners present via small dots
    keep = (linf >= 36.0) & (linf <= 40.0) & ~(((bin_idx >= 30) & (bin_idx < 150)) | ((bin_idx >= 210) & (bin_idx < 330)))
    data_gtie[15:, keep] = True
    data_gtie[:15, 60:141, 60:141] = True
    lm_gtie = LabelMap(data_gtie, np.eye(4))
    arch_gtie = np.array([[60.0, 140.0, 22.0], [100.0, 60.0, 22.0], [140.0, 140.0, 22.0]])
    _, rep_gtie = arch_support_roi(lm_gtie, jaw="lower", arch_lps=arch_gtie, structure_role="support")
    assert rep_gtie["status"] == "unchanged" and rep_gtie["reason"] == "ambiguous_horseshoe"


def test_audit_axis_permutation_det_positive_vs_reflection_and_hazard():
    lm, arch = _square_horseshoe(70)
    # Proper cyclic axis permutation (k, j, i) -> (j, i, k) with det = +1.
    # Original: p = [i, j, k, 1]. Permuted array data_p = transpose(data, (1, 2, 0)) has indices (k_p, j_p, i_p) = (j, i, k).
    # We want affine_p @ [i_p, j_p, k_p, 1] = [i, j, k, 1] => perm cols [k, i, j].
    # Wait: det([e_z, e_x, e_y]) = +1!
    data_p = np.transpose(lm.data, (1, 2, 0)).copy()  # axes: (j, i, k) => indices (j_new=i, i_new=k)
    # In data_p[k_p, j_p, i_p]: k_p=j, j_p=i, i_p=k -> [i, j, k] = [j_p, k_p, i_p]
    aff_p = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    lm_p = LabelMap(data_p, aff_p)
    roi_ref, rep_ref = arch_support_roi(lm, jaw="lower", arch_lps=arch, structure_role="support")
    roi_p, rep_p = arch_support_roi(lm_p, jaw="lower", arch_lps=arch, structure_role="support")
    assert rep_ref["status"] == "ESTIMATED" and rep_p["status"] == "ESTIMATED"
    assert rep_ref["roi_voxels"] == rep_p["roi_voxels"]
    np.testing.assert_array_equal(np.transpose(roi_ref.data, (1, 2, 0)), roi_p.data)
    np.testing.assert_array_equal(roi_p.affine, aff_p)

    # Single-axis reflection det = -1 must be rejected by LabelMap
    with pytest.raises(GeometryError):
        LabelMap(lm.data[:, :, ::-1], np.diag([-1.0, 1.0, 1.0, 1.0]))

    # Hazard role is strictly forbidden
    with pytest.raises(SegPostError, match="hazard"):
        arch_support_roi(lm, jaw="lower", arch_lps=arch, structure_role="hazard")


# --------------------------------------------------------------------------- 3. Pano signal & R33-02 / R31-02 isolation


def test_audit_slice_signal_seed_edge_cases_and_r31_isolation():
    at = np.float32(0.1)
    below = np.nextafter(at, np.float32(0.0))
    above = np.nextafter(at, np.float32(1.0))

    # Row-sum truncation: row 0 sum = -5 (clamped to 0), row 1 sum = 0.99 (int32 -> 0, ties 0 -> row 0 wins!).
    # Row 0 has no > 0.1f -> returns None even though row 1 has 0.99.
    sig_neg = np.array([[-5.0, 0.0, 0.0], [0.99, 0.0, 0.0], [99.0, 99.0, 99.0]], dtype=np.float32)
    assert slice_signal_seed(sig_neg) is None

    # Row 0 sum = 1.9 (int32 -> 1), row 1 sum = 1.1 (int32 -> 1, ties row 0 -> row 0 wins!)
    sig_tie = np.array([[1.9, 0.0, 0.0], [1.1, 0.0, 0.0], [99.0, 99.0, 99.0]], dtype=np.float32)
    assert slice_signal_seed(sig_tie) == (0, 0)

    # Excluded last row/col containing NaN/Inf must NOT raise, while interior NaN/Inf MUST raise.
    sig_outer_nan = np.array([[above, above, np.nan], [below, below, np.inf], [np.inf, np.nan, np.nan]], dtype=np.float32)
    assert slice_signal_seed(sig_outer_nan) == (0, 0)  # even run [0, 1] -> lower mid 0

    for bad in (
        np.array([[1.0, np.nan, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[1.0, np.inf, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[np.float32(2**31), 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[-np.float32(2**31) - 1024.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
    ):
        with pytest.raises(SegPostError):
            slice_signal_seed(bad)

    # 6 R31-02 int16 sequences must be rejected by slice_signal_seed (never confuse HU/int16 with mask signal)
    r31_sequences = [
        np.array([[528, 588, 0], [0, 0, 0]], dtype=np.int16),
        np.array([[750, 810, 0], [0, 0, 0]], dtype=np.int16),
        np.array([[750, 808, 0], [0, 0, 0]], dtype=np.int16),
        np.array([[528, 528, 0], [0, 0, 0]], dtype=np.int16),
        np.array([[750, 750, 810, 810, 0], [0, 0, 0, 0, 0]], dtype=np.int16),
        np.array([[100, 527, 749, 0], [0, 0, 0, 0]], dtype=np.int16),
    ]
    for seq in r31_sequences:
        with pytest.raises(SegPostError):
            slice_signal_seed(seq)


def test_audit_pano_mask_slice_tie_and_no_threshold_on_cbct():
    # Two slices k=1 and k=3 tie on max foreground voxels -> k=1 (first) wins deterministically.
    mask = np.zeros((5, 8, 10), dtype=bool)
    mask[1, 2, 1:5] = True  # 4 voxels on k=1, row 2, cols 1..4 (even len=4 -> mid=2)
    mask[3, 4, 3:7] = True  # 4 voxels on k=3, row 4, cols 3..6
    lm = LabelMap(mask, np.eye(4))
    seg = SegmentationResult({"lower_teeth": lm}, {4: "lower_teeth"}, "test", "cpu", "b" * 64, False, 0, {"review_status": "draft_ai"})

    # CBCT volume with values in [-1000, +1000] (including 0.05..0.09 < 0.1f) -> render_panoramic unaffected by 0.1f
    vol_data = np.full((5, 8, 10), 0.05, dtype=np.float32)
    vol_data[2, 3, 2:8] = -500.0
    vol = Volume(vol_data, np.eye(4), (1.0, 1.0, 1.0), "uid-tie")
    cfg = PanoConfig(3, 16, 1, 1, 2, 1, 0, 4, "mip", 1, 0.5, 1.5, 1, 20)
    arch = fit_arch_curve(np.array([[1.0, 5.0, 2.0], [5.0, 1.0, 2.0], [8.0, 5.0, 2.0]]), config=cfg, arch_jaw="lower", volume=vol)
    pano = render_panoramic(vol, arch, config=cfg)
    assert np.isclose(pano.image.max(), 0.05, atol=1e-5)

    res = assign_fdi_numbers(seg, vol, arch, config=cfg)
    assert res.provenance["mask_seeds_lps"]["lower"] == (2.0, 2.0, 1.0)

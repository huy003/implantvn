"""AUDIT-40: independent hostile probes for A11-40 (``2ad2df3``).

Plain tests pin behaviour the audit accepts, including fail-closed limits.
Strict xfails are open findings, see docs/audit/AUDIT_A11_40.md. All data is
synthetic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_audit_a1135 as base  # noqa: E402  (also puts slicer/ImplantVN on sys.path)

from ImplantVNLib.logic import sinus_step  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.sinus_lift import SinusFovError, require_connected_air_in_fov  # noqa: E402

N, C = 41, 20  # cube of voxels, centre index
ISO = (0.5, 0.5, 0.5)
ANISO = (0.4, 0.5, 0.6)
DIRECTIONS = [(axis, sign) for axis in (0, 1, 2) for sign in (-1, 1)]
IDS = [f"{'zyx'[a]}{s:+d}" for a, s in DIRECTIONS]


def _air(kind, axis, sign, n, *, off=False):
    """11-voxel chamber with an n x n passage leaving through one face (kji)."""
    air = np.zeros((N, N, N), bool)
    air[15:26, 15:26, 15:26] = True
    view = np.moveaxis(air, axis, 0)  # view[along, t1, t2]
    if sign < 0:
        view = view[::-1]
    lo = 15 if off else C - n // 2  # off: the passage hugs a chamber wall
    if kind == "neck":  # short passage into a second air space on the face
        view[26:30, lo:lo + n, lo:lo + n] = True
        view[30:, 15:26, 15:26] = True
    elif kind == "tunnel":
        view[26:, lo:lo + n, lo:lo + n] = True
    elif kind == "septum":  # one broad cut cavity, a partition with an n x n window
        view[26:, 15:26, 15:26] = True
        view[29, 15:26, 15:26] = False
        view[29, lo:lo + n, lo:lo + n] = True
    elif kind == "widen":  # 1x1, then 2x2, then 3x3 up to the face
        view[26:30, C, C] = True
        view[30:34, C:C + 2, C:C + 2] = True
        view[34:, C - 1:C + 2, C - 1:C + 2] = True
    return air


def _volume(air, spacing):
    data = np.where(air, base.AIR, base.SOFT).astype(np.int16)
    data[10:13, 10:30, 10:30] = np.where(air[10:13, 10:30, 10:30], base.AIR, base.BONE)
    affine = np.diag([*spacing, 1.0])
    affine[:3, 3] = [-C * s for s in spacing]
    return Volume(data, affine, spacing, "SYNTHETIC")


def _verdict(air, spacing=ISO, seed_voxels=(0, 0, 0), roi_voxels=32):
    """ROI is ``roi_voxels`` wide around the seed; it stops short of the faces at 32."""
    volume = _volume(air, spacing)
    seed = tuple(v * s for v, s in zip(seed_voxels, spacing))  # xyz
    preset = base._preset(tuple(roi_voxels * s for s in spacing))
    seg = sinus_step._seeded_segmentation(volume, seed, preset)
    try:
        warning = require_connected_air_in_fov(volume, seg)
    except SinusFovError as exc:
        return "BLOCK_MASK" if "Mặt nạ" in str(exc) else "BLOCK_AIR"
    return "INTERIOR" if warning is None else "WARN"


# --- E2: necks and tunnels ---------------------------------------------------

@pytest.mark.parametrize("spacing", [ISO, ANISO], ids=["iso", "aniso"])
@pytest.mark.parametrize("off", [False, True], ids=["centre", "offaxis"])
@pytest.mark.parametrize("width,expected", [(1, "WARN"), (2, "WARN"), (3, "BLOCK_AIR")])
@pytest.mark.parametrize("axis,sign", DIRECTIONS, ids=IDS)
def test_neck_to_a_second_air_space(axis, sign, width, expected, off, spacing):
    assert _verdict(_air("neck", axis, sign, width, off=off), spacing) == expected


@pytest.mark.parametrize("off", [False, True], ids=["centre", "offaxis"])
@pytest.mark.parametrize("width", [1, 2, 3, 5])
@pytest.mark.parametrize("axis,sign", DIRECTIONS, ids=IDS)
def test_a_tunnel_of_any_width_to_the_face_is_refused(axis, sign, width, off):
    assert _verdict(_air("tunnel", axis, sign, width, off=off)) == "BLOCK_AIR"


@pytest.mark.parametrize("axis,sign", DIRECTIONS, ids=IDS)
def test_known_limit_a_widening_tunnel_reads_as_a_second_air_space(axis, sign):
    # Accepted only as ESTIMATED with RBH UNKNOWN: the grid cannot tell it from an ostium.
    assert _verdict(_air("widen", axis, sign, 1)) == "WARN"


@pytest.mark.parametrize("width,expected", [(1, "WARN"), (2, "WARN"), (3, "BLOCK_AIR")])
def test_known_limit_a_cut_cavity_behind_a_septum_window(width, expected):
    assert _verdict(_air("septum", 2, 1, width)) == expected


@pytest.mark.parametrize("roi_voxels,expected", [(32, "WARN"), (38, "WARN"), (40, "BLOCK_MASK")])
def test_known_limit_the_ostium_allowance_needs_an_roi_short_of_the_face(roi_voxels, expected):
    assert _verdict(_air("neck", 2, 1, 2), roi_voxels=roi_voxels) == expected


# --- E2 / E1 end to end ------------------------------------------------------

ROI = (16.0, 16.0, 32.0)


def _necked(axis, sign, width):
    """A11-35 phantom with a lateral neck into a second chamber on the x or y face."""
    volume = base._phantom()
    z, y, x = np.meshgrid(base.Z, base.X, base.X, indexing="ij")
    along = (x if axis == "x" else y) * sign
    across = y if axis == "x" else x
    values = 0.5 * np.arange(width)  # 0, 0.5, 1.0 mm
    zs = 8.0 + values
    neck = (along > 3) & (along < 5) & np.isin(across, values) & np.isin(z, zs)
    far = (along >= 5) & (abs(across) <= 3) & (z >= 6) & (z <= 11)
    volume.data[neck | far] = base.AIR
    return volume


@pytest.mark.parametrize("axis,sign", [("x", -1), ("x", 1), ("y", -1), ("y", 1)])
@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("survey", [False, True], ids=["plain", "ridge"])
def test_neck_lift_is_estimated_or_refused_and_keeps_measurements(axis, sign, width, survey):
    volume = _necked(axis, sign, width)
    off = base._run(volume, None, ROI)
    on = base._run(volume, base._survey(3.0) if survey else base.PLAIN, ROI)
    assert not on.segmentation.air_mask[:, :, -1].any()
    assert on.rbh_display_uncertified_mm == off.rbh_display_uncertified_mm is not None
    assert on.protrusion_upper_bound_mm == off.protrusion_upper_bound_mm
    assert on.protrusion_error == off.protrusion_error
    assert on.rbh_status == "UNKNOWN"
    assert on.rbh_lower_bound_mm is on.rbh_lower_bound_after_budget_mm is None
    if width < 3:
        assert on.lift is not None, on.lift_error
        assert "ESTIMATED" in on.lift.note and "Cần kiểm tra lỗ thông" in on.lift.note
        assert on.lift.residual_bone_height_mm is on.lift.rbh_after_budget_mm is None
    else:
        assert on.lift is None and "Vùng khí liên thông chạm biên" in on.lift_error


@pytest.mark.parametrize("socket", [False, True])
@pytest.mark.parametrize("tunnel", [(n, s) for n in "xyz" for s in (-1, 1)],
                         ids=lambda t: f"{t[0]}{t[1]:+d}")
def test_e1_lift_switch_never_changes_the_implant_measurements(tunnel, socket):
    volume = base._phantom(tunnel=tunnel, socket=socket)
    off = base._run(volume, None, base.FULL_FOV)
    for spec in (base.PLAIN, base._survey(3.0)):
        on = base._run(volume, spec, base.FULL_FOV)
        assert on.lift is None and "chạm biên ảnh CBCT" in on.lift_error
        for name in ("rbh_display_uncertified_mm", "rbh_reason",
                     "protrusion_upper_bound_mm", "protrusion_error"):
            assert getattr(on, name) == getattr(off, name), name


# --- E3: socket warnings -----------------------------------------------------

def _socket(depth, radius):
    volume = base._phantom()
    z, y, x = np.meshgrid(base.Z, base.X, base.X, indexing="ij")
    volume.data[(z >= 0) & (z < depth) & (np.hypot(x, y) <= radius)] = base.SOFT
    return volume


@pytest.mark.parametrize("radius", [0.5, 1.0, 1.5])
@pytest.mark.parametrize("depth", [3.0, 3.5, 4.0])
def test_e3_socket_narrower_than_the_probe_disk_is_named(depth, radius):
    result = base._run(_socket(depth, radius), base._survey(3.0))
    assert result.lift is None and result.rbh_status == "UNKNOWN"
    assert "Cần kiểm tra ổ nhổ răng" in result.ridge_note
    assert "platform có thể nằm trong khoảng rỗng" in result.ridge_note


# --- Open findings -----------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="F1: the neck limit is two voxels, so it shrinks with voxel size")
def test_a_millimetre_ostium_is_allowed_on_a_fine_grid():
    # 5 voxels x 0.2 mm = 1 mm. The same opening on a 0.5 mm grid is allowed.
    spacing = (0.2, 0.2, 0.2)
    assert _verdict(_air("neck", 2, 1, 5), spacing) == "WARN"


@pytest.mark.xfail(strict=True, reason="F2: a seed on the sinus wall is not in the eroded core")
def test_verdict_does_not_depend_on_where_the_seed_sits_in_the_chamber():
    air = _air("neck", 2, 1, 2)
    assert _verdict(air) == "WARN"
    assert _verdict(air, seed_voxels=(-5, 0, 0), roi_voxels=24) == "WARN"


@pytest.mark.xfail(strict=True, reason="F3: a socket wider than the 2 mm probe disk raises no warning")
@pytest.mark.parametrize("depth,radius", [(3.0, 2.5), (3.0, 3.0), (3.5, 5.0)])
def test_platform_in_a_wide_socket_is_flagged(depth, radius):
    result = base._run(_socket(depth, radius), base._survey(3.0))
    text = base._text(result)
    assert "Cần kiểm tra ổ nhổ răng" in text or "khoảng rỗng" in text

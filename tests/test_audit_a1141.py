"""AUDIT-41: independent hostile probes for A11-41 (``13f1f64``).

Plain tests pin behaviour the audit accepts, including known limits. Strict
xfails are open findings, see docs/audit/AUDIT_A11_41.md. All data is synthetic.
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_audit_a1135 as base  # noqa: E402  (also puts slicer/ImplantVN on sys.path)
import test_audit_a1140 as prior  # noqa: E402

from ImplantVNLib.logic import sinus_step  # noqa: E402
from ivn import sinus, sinus_lift  # noqa: E402
from ivn.sinus_lift import SinusFovError, _separate_outlets  # noqa: E402


def _verdict(air, seed, spacing, width=1.0):
    """The production outlet test on the seed's 6-connected component, spacing in kji."""
    start = np.zeros_like(air)
    start[seed] = True
    connected = ndimage.binary_propagation(start, mask=air)
    faces = [(a, s) for a in range(3) for s in (0, -1) if np.moveaxis(connected, a, 0)[s].any()]
    if not faces:
        return "INTERIOR"
    try:
        return "WARN" if _separate_outlets(connected, seed, faces, spacing, width) else "BLOCK"
    except SinusFovError:
        return "BLOCK"


M = 61
GRID = np.indices((M, M, M)).astype(float)


def _cut_ball():
    """One chamber cut broadly by the k+ face: no neck and no second chamber."""
    k, j, i = GRID
    return ((k - 48) / 18) ** 2 + ((j - 30) / 16) ** 2 + ((i - 30) / 16) ** 2 <= 1


# Six single non-air voxels diagonal to the seed. The seed keeps its axis runs,
# each of its six neighbours loses one, so the seed is a core island.
SPECKLES = [(0, 1, 1), (0, -1, 1), (1, 0, 1), (1, 0, -1), (1, 1, 0), (-1, 1, 0)]


# --- P1: an isolated core fragment turns a cut sinus into "second chamber" -----

@pytest.mark.parametrize("step", [0.2, 0.5])
def test_broadly_cut_chamber_is_refused(step):
    assert _verdict(_cut_ball(), (44, 30, 30), (step,) * 3) == "BLOCK"


@pytest.mark.parametrize("step", [0.2, 0.5])
def test_six_noise_voxels_round_the_seed_do_not_open_a_cut_sinus(step):
    air, seed = _cut_ball(), (44, 30, 30)
    for offset in SPECKLES:
        air[tuple(np.add(seed, offset))] = False
    assert _verdict(air, seed, (step,) * 3) == "BLOCK"


def test_no_seed_in_a_rough_cut_cavity_reads_as_an_ostium():
    rng = np.random.default_rng(0)
    air = _cut_ball() & ~(rng.random((M, M, M)) < 0.10)
    labels, _ = ndimage.label(air)
    main = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    points = np.argwhere(main)
    points = points[rng.choice(len(points), 120, replace=False)]
    warned = [tuple(p) for p in points if _verdict(main, tuple(p), (0.2,) * 3) == "WARN"]
    assert not warned


def test_noise_round_the_seed_does_not_unlock_a_lift_on_a_cut_sinus():
    volume = base._phantom()
    z, y, x = np.ogrid[:len(base.Z), :len(base.X), :len(base.X)]
    volume.data[(base.Z[z] >= 6) & (base.Z[z] <= 11)
                & (abs(base.X[y]) <= 2) & (base.X[x] >= 3)] = base.AIR
    seed = tuple(np.floor(volume.lps_to_index(base.SEED)[0, ::-1] + 0.5).astype(int))
    for offset in SPECKLES:
        volume.data[tuple(np.add(seed, offset))] = base.SOFT
    result = base._run(volume, base.PLAIN, (16.0, 16.0, 32.0))
    assert result.lift is None, result.lift.note


def _oblique_tunnel(diameter, direction, step):
    """A chamber with one straight tube that leaves the image. No second chamber."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    rel = GRID - np.array([22.0, 30.0, 30.0])[:, None, None, None]
    along = np.tensordot(d, rel, 1)
    chamber = ((GRID[0] - 18) ** 2 + (GRID[1] - 30) ** 2 + (GRID[2] - 30) ** 2) <= 100
    return chamber | ((along >= 0) & ((rel ** 2).sum(0) - along ** 2 <= (diameter / 2 / step) ** 2))


@pytest.mark.parametrize("step,diameter", [(0.35, 1.0), (0.5, 1.4)])
def test_an_oblique_tunnel_to_the_face_is_refused(step, diameter):
    air = _oblique_tunnel(diameter, (1.0, 0.9, 0.3), step)
    assert _verdict(air, (18, 30, 30), (step,) * 3) == "BLOCK"


# --- P2: the 1.0 mm boundary and real spacing ----------------------------------

def _narrow_in_k():
    """A passage along i, 5 voxels in k (the narrow axis) and 9 in j."""
    air = np.zeros((M, M, M), bool)
    air[20:40, 20:40, 15:35] = True
    air[28:33, 26:35, 35:41] = True
    air[20:40, 20:40, 41:] = True
    return air


def test_five_voxels_of_exactly_02_mm_are_narrow():
    assert _verdict(_narrow_in_k(), (30, 30, 25), (0.2, 0.2, 0.2)) == "WARN"


def test_five_voxels_at_the_real_lower_z_spacing_are_narrow():
    spacing = (0.20000000000000107, 0.2, 0.2)
    assert _verdict(_narrow_in_k(), (30, 30, 25), spacing) == "WARN"


# --- F1: accepted behaviour ----------------------------------------------------

@pytest.mark.parametrize("axis,sign", prior.DIRECTIONS, ids=prior.IDS)
def test_anisotropic_neck_is_judged_in_millimetres_per_axis(axis, sign):
    spacing = (0.2, 0.4, 0.8)  # xyz
    step = spacing[::-1][axis - 1], spacing[::-1][axis - 2]  # the two cross axes (kji)
    limit = math.floor(1.0 / max(step))
    narrow = prior._air("neck", axis, sign, max(limit, 1))
    assert prior._verdict(narrow, spacing) == "WARN"
    wide = prior._air("neck", axis, sign, math.floor(1.0 / min(step)) + 1)
    assert prior._verdict(wide, spacing) == "BLOCK_AIR"


def test_without_a_width_every_outlet_is_refused():
    volume = prior._volume(prior._air("neck", 2, 1, 1), prior.ISO)
    preset = replace(base._preset((16.0,) * 3), max_outlet_width_mm=None)
    seg = sinus_step._seeded_segmentation(volume, (0.0, 0.0, 0.0), preset)
    with pytest.raises(SinusFovError):
        sinus_lift.require_connected_air_in_fov(volume, seg)


@pytest.mark.parametrize("width", [0.0, -1.0, float("nan"), float("inf"), True, "1"])
def test_preset_refuses_an_invalid_width(width):
    with pytest.raises(sinus.SinusError):
        replace(sinus_step.load_sinus_preset(), max_outlet_width_mm=width)


def test_known_limit_a_corner_only_bridge_is_not_followed():
    # 6-connectivity: air joined by a vertex alone counts as separate (A11-35 onwards).
    air = np.zeros((M, M, M), bool)
    air[20:30, 20:30, 20:30] = True
    air[30:, 30:40, 30:40] = True
    assert _verdict(air, (25, 25, 25), (0.5,) * 3) == "INTERIOR"


# --- F3: accepted behaviour ----------------------------------------------------

def _implant(z, axis=(0.0, 0.0, 1.0)):
    return SimpleNamespace(platform_lps=(0.0, 0.0, z), axis_lps=axis, length_mm=7.0, diameter_mm=2.0)


def _step(volume, implant, spec, size=(24.0, 24.0, 32.0)):
    if spec is not None:
        spec = replace(spec, site_lps=implant.platform_lps, axis_lps=implant.axis_lps)
    return sinus_step.run_sinus_step(
        volume, seed_lps=base.SEED, preset=base._preset(size), implant=implant, lift_spec=spec)


def _specs():
    return [None, base.PLAIN, base._survey(3.0)]


@pytest.fixture
def certified(monkeypatch):
    """Force certified K11 bounds, so that their removal is observable."""
    real = sinus.residual_bone_height

    def fake(*args, **kwargs):
        return replace(real(*args, **kwargs), rbh_lower_bound_mm=5.0, rbh_lower_bound_after_budget_mm=4.8)

    monkeypatch.setattr(sinus, "residual_bone_height", fake)
    monkeypatch.setattr(sinus_lift, "residual_bone_height", fake)


@pytest.mark.parametrize("spec_index", [0, 1, 2], ids=["off", "plain", "ridge"])
def test_platform_one_voxel_coronal_to_bone_drops_certified_bounds(certified, spec_index):
    result = _step(base._phantom(), _implant(-0.5), _specs()[spec_index])
    assert result.rbh_lower_bound_mm is result.rbh_lower_bound_after_budget_mm is None
    assert "khoảng rỗng" in base._text(result)
    if result.lift is not None:
        assert result.lift.residual_bone_height_mm is result.lift.rbh_after_budget_mm is None


def test_platform_in_bone_keeps_certified_bounds(certified):
    result = _step(base._phantom(), _implant(1.5), None)
    assert result.rbh_lower_bound_mm == 5.0 and "khoảng rỗng" not in base._text(result)


@pytest.mark.parametrize("degrees", [10, 20, 35])
def test_tilted_implant_above_the_crest_is_flagged(degrees):
    axis = (math.sin(math.radians(degrees)), 0.0, math.cos(math.radians(degrees)))
    result = _step(base._phantom(), _implant(-0.5, axis), None)
    assert "khoảng rỗng" in base._text(result) and result.rbh_lower_bound_mm is None


@pytest.mark.parametrize("z", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("spec_index", [0, 1, 2], ids=["off", "plain", "ridge"])
def test_void_between_the_platform_and_the_floor_gives_no_height(z, spec_index):
    volume = base._phantom()
    volume.data[(base.Z >= 2.5) & (base.Z <= 4.0)] = base.SOFT
    result = _step(volume, _implant(z), _specs()[spec_index])
    assert result.lift is None
    assert result.rbh_display_uncertified_mm is None and result.rbh_lower_bound_mm is None


def test_platform_voxel_outside_the_roi_is_an_error_not_a_void():
    # ROI z = 8 +/- 6.3 starts at 1.7: the point is inside, its voxel centre (1.5) is not.
    result = _step(base._phantom(), _implant(1.72), None, (24.0, 24.0, 12.6))
    assert "Mở rộng hộp ROI" in result.rbh_reason
    assert result.rbh_display_uncertified_mm is None and result.rbh_lower_bound_mm is None

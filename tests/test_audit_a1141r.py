"""AUDIT-41R: independent re-audit probes for the A11-41 fix (``3615fdf``).

Plain tests pin accepted behaviour, including one known limit. The strict xfail
is a P3 limit, see docs/audit/AUDIT_A11_41R.md. All data is synthetic.
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_audit_a1135 as base  # noqa: E402  (also puts slicer/ImplantVN on sys.path)
import test_audit_a1141 as prior  # noqa: E402

from ivn import sinus, sinus_lift  # noqa: E402

M, GRID = prior.M, prior.GRID


def _tube(air, origin, direction, radius, length):
    rel = GRID - np.asarray(origin, float)[:, None, None, None]
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    along = np.tensordot(d, rel, 1)
    return air | ((along >= 0) & (along <= length) & ((rel ** 2).sum(0) - along ** 2 <= radius ** 2))


def test_random_oblique_tunnels_with_dead_end_branches_never_warn():
    rng = np.random.default_rng(41)
    warned = []
    for n in range(80):
        step = (0.2, 0.25, 0.35, 0.5)[n % 4]
        direction = np.array([1.0, *rng.uniform(-1, 1, 2)])
        direction /= np.linalg.norm(direction)
        air = ((GRID - np.array([18, 30, 30])[:, None, None, None]) ** 2).sum(0) <= 100
        air = _tube(air, (22, 30, 30), direction, rng.uniform(0.4, 2.0) / 2 / step, 200)
        for _ in range(int(rng.integers(1, 6))):
            start = np.array([22, 30, 30]) + rng.uniform(5, 30) * direction
            air = _tube(air, start, rng.standard_normal(3),
                        rng.uniform(0.4, 2.0) / 2 / step, rng.uniform(3, 12))
        if prior._verdict(air, (18, 30, 30), (step,) * 3) == "WARN":
            warned.append(n)
    assert not warned


@pytest.mark.parametrize("radius", [5, 6, 7, 8])
def test_a_small_interior_recess_does_not_open_a_cut_sinus(radius):
    z = 29 - radius
    air = prior._cut_ball()
    air |= ((GRID - np.array([z, 30, 30])[:, None, None, None]) ** 2).sum(0) <= radius ** 2
    air[z + radius - 1:31, 30:32, 30:32] = True
    assert prior._verdict(air, (z, 30, 30), (0.2,) * 3) == "BLOCK"


def test_known_limit_a_septum_with_a_slot_reads_as_two_chambers():
    # Topologically the same as an ostium: the grid cannot tell them apart.
    air = prior._cut_ball()
    air[44] = False
    air[44, 30:32, 30:32] = True
    assert prior._verdict(air, (40, 30, 30), (0.2,) * 3) == "WARN"
    assert prior._verdict(air, (49, 30, 30), (0.2,) * 3) == "BLOCK"


@pytest.mark.xfail(strict=True, reason="AUDIT-41R P3: a one-layer grating cuts the width core")
def test_a_one_layer_grating_does_not_open_a_cut_sinus():
    air = prior._cut_ball()
    k, j, i = np.indices(air.shape)
    air &= ~((k == 46) & ((i + j) % 6 == 0))
    assert prior._verdict(air, (36, 31, 31), (0.2,) * 3) == "BLOCK"


@pytest.mark.parametrize("spacing", [0.05, 0.1, 0.0999999999999943, 0.19999999999998863,
                                     0.20000000000000107, 0.35000000000000053, 0.4])
@pytest.mark.parametrize("voxels", [1, 2, 5, 100, 1000])
def test_width_snap_keeps_integral_multiples(spacing, voxels):
    for width in (voxels * spacing, round(voxels * spacing, 9), sum([spacing] * voxels)):
        assert math.floor(width / spacing * (1 + 1e-12)) == voxels


@pytest.fixture
def certified(monkeypatch):
    real = sinus.residual_bone_height

    def fake(*args, **kwargs):
        return replace(real(*args, **kwargs), rbh_lower_bound_mm=5.0, rbh_lower_bound_after_budget_mm=4.8)

    monkeypatch.setattr(sinus, "residual_bone_height", fake)
    monkeypatch.setattr(sinus_lift, "residual_bone_height", fake)


@pytest.mark.parametrize("gv", [-1000, -401, -400, -399, 99, 100, 101, 599])
@pytest.mark.parametrize("spec_index", [0, 1, 2], ids=["off", "plain", "ridge"])
def test_no_bound_for_any_subthreshold_platform(certified, gv, spec_index):
    volume = base._phantom()
    i, j, k = np.floor(volume.lps_to_index(base.PLATFORM)[0] + 0.5).astype(int)
    volume.data[k, j, i] = gv
    result = prior._step(volume, prior._implant(base.PLATFORM[2]), prior._specs()[spec_index])
    assert result.rbh_lower_bound_mm is result.rbh_lower_bound_after_budget_mm is None
    if result.lift is not None:
        assert result.lift.residual_bone_height_mm is result.lift.rbh_after_budget_mm is None
    assert ("khoảng rỗng" in base._text(result)) == (gv <= 100)


@pytest.mark.parametrize("z", [-20.0, -10.0, 30.0])
def test_platform_outside_the_roi_gives_no_height(certified, z):
    result = prior._step(base._phantom(), prior._implant(z), None)
    assert result.rbh_lower_bound_mm is result.rbh_display_uncertified_mm is None
    assert "ROI" in result.rbh_reason

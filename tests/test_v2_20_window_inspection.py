"""Technical probes for V2-20. Analytic lid and adversarial cuts, in CBCT_LPS."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ivn.frames import assert_rigid
from ivn.guide_body import GuideBodyError, WindowSpec, write_guide_body_stl
from ivn.guide_window import GuideWindowError, check_window_clearance, measure_window_stl, window_matrix
from tests.test_guide_body import _build, _sleeve


def _window(angle=0, size=(4., 3., 10.)):
    a = np.radians(angle)
    return WindowSpec(window_matrix((0, 0, -1.4), (np.cos(a), np.sin(a), 0.),
                                    (-np.sin(a), np.cos(a), 0.)), size)


@pytest.mark.parametrize("angle", [0, 23, 90, -41])
def test_clearance_is_continuous_and_includes_tangent_contact(angle):
    win = _window(angle)
    x = win.matrix_lps[:3, 0]
    sp = _sleeve(outer=8.)
    translated = replace(sp, bottom_center_lps=tuple(7*x))
    assert check_window_clearance(win, (translated,), .9) == pytest.approx(1.)
    with pytest.raises(GuideWindowError, match="sleeve"):
        check_window_clearance(win, (translated,), .9, inflation_mm=[.2])
    # The whole sleeve axis crosses the box but all 8 corners clear the ring.
    with pytest.raises(GuideWindowError, match="sleeve"):
        check_window_clearance(_window(angle, (12., 12., 12.)), (_sleeve(x=0),), 0.)
    with pytest.raises(GuideWindowError, match="sleeve"):
        check_window_clearance(_window(), (_sleeve(x=6),), 0.)


@pytest.fixture(scope="module")
def lid(tmp_path_factory):
    win = _window(23)
    body = _build(windows=[win], spacing_mm=.3)
    path = tmp_path_factory.mktemp("inspection") / "guide.stl"
    write_guide_body_stl(path, body)
    return path, body, win


def test_stl_profile_is_measured_in_the_rotated_frame(lid):
    path, body, win = lid
    assert_rigid(win.matrix_lps)
    md = measure_window_stl(path, body, (win,), (_sleeve(),), minimum_clearance_mm=1., minimum_wall_mm=1.)
    assert md["n_windows"] == 1 and md["euler_characteristic"] == -2
    assert md["n_boundary_edges"] == md["self_intersections"] == 0
    m, = md["window_measurements"]
    tol = body.checks["tolerance_mm"]
    assert m["through"] and m["source"] == "STL"
    assert m["width_mm"] == pytest.approx(4., abs=2*tol)
    assert m["height_mm"] == pytest.approx(3., abs=2*tol)
    assert m["azimuth_deg"] == pytest.approx(23., abs=1.)
    np.testing.assert_allclose(win.local(m["corners_lps"])[:, :2],
                               [[-2., -1.5], [2., -1.5], [2., 1.5], [-2., 1.5]], atol=tol)
    assert md["min_wall_stl_mm"] >= md["required_wall_mm"]


def test_wrong_stl_and_thin_wall_blocked(lid, tmp_path):
    path, body, win = lid
    bad = tmp_path / "open.stl"
    write_guide_body_stl(bad, replace(body, faces=body.faces[1:]))
    with pytest.raises(GuideWindowError, match="Euler"):
        measure_window_stl(bad, body, [win], [_sleeve()], minimum_clearance_mm=.1, minimum_wall_mm=1.)
    for mismatch in (_window(23, (5., 3., 10.)), _window(23, (2., 2., 10.))):
        with pytest.raises(GuideWindowError):
            measure_window_stl(path, body, [mismatch], [_sleeve()], minimum_clearance_mm=.1, minimum_wall_mm=1.)
    with pytest.raises(GuideWindowError, match="mỏng"):
        measure_window_stl(path, body, [win], [_sleeve()], minimum_clearance_mm=.1, minimum_wall_mm=2.1)


def test_edge_notch_is_not_a_second_through_hole(tmp_path):
    # Cut from the lid through the entire side wall. The mesh is still
    # watertight, but only the sleeve contributes a handle (Euler = 0).
    notch = WindowSpec(window_matrix((0., 6., 0.), (1., 0., 0.), (0., 1., 0.)), (4., 6., 16.))
    # V2-121 P2-2: direct build_guide_body blocks exterior rim notches directly.
    with pytest.raises(GuideBodyError):
        _build(windows=[notch], spacing_mm=.3)
    # Downstream STL inspection still blocks any Euler=0 mesh passed with an inspection window.
    body = _build(windows=(), spacing_mm=.3)
    assert body.checks["closed_manifold"] and body.checks["n_components"] == 1
    path = tmp_path / "notch.stl"
    write_guide_body_stl(path, body)
    body_1w = replace(body, params={**body.params, "n_windows": 1}, checks={**body.checks, "n_windows": 1})
    with pytest.raises(GuideWindowError, match="Euler=0"):
        measure_window_stl(path, body_1w, [notch], [_sleeve()], minimum_clearance_mm=1., minimum_wall_mm=1.)


@pytest.mark.parametrize("gap", [-.1, np.nan, np.inf, True])
def test_bad_clearance_is_not_zero(gap):
    with pytest.raises(GuideWindowError):
        check_window_clearance(_window(), [_sleeve()], gap)

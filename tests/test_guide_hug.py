"""Synthetic checks for protecting the stepped housing during guide hugging."""
import numpy as np
import pytest

from ivn.guide_body import HuggingContext
from ivn.guide_hug import Hugger, bsr_observed_hug_params


@pytest.mark.parametrize("angle", [0.0, 0.67, 1.45])
def test_locked_annulus_stays_fixed_while_surrounding_plate_hugs_plane(angle):
    # Oppositely oriented parallel sheets. The locked ring represents a
    # shoulder around the channel, with an unrestricted patch outside it.
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    x, y = np.mgrid[-10:11, -10:11]
    xy = np.column_stack((x.ravel(), y.ravel()))
    origin = np.array([3., 7., -2.])
    v = np.column_stack((xy, np.full(len(xy), .6))) @ rotation.T + origin
    target = np.column_stack((xy, np.zeros(len(xy)))) @ rotation.T + origin
    i = np.arange(len(xy)).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack((np.column_stack((i, i+21, i+22)), np.column_stack((i, i+22, i+1))))
    radius = np.linalg.norm(xy, axis=1)
    locked = (radius >= 1.) & (radius <= 3.)
    ctx = HuggingContext(target, f, .2, 3., .25, locked)
    hug = Hugger(bsr_observed_hug_params(12., 3., .2), require_converged=False)
    out = hug(v, f[:, ::-1], ctx)
    np.testing.assert_array_equal(out[locked], v[locked])
    gap = (out - origin) @ rotation[:, 2]
    np.testing.assert_allclose(gap[(radius >= 8.) & (radius <= 9.)], .2, atol=.02)
    # A fold through 90 degrees would reverse a projected triangle.
    a, b, d = out[f.T]
    assert np.all(np.cross(b-a, d-a) @ rotation[:, 2] > 0.)

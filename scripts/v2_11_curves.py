"""Offline curve comparisons for R-21-01 and R31-01. No plan or margin output."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve1d


class CollapsedLoop(ValueError):
    """A pair of neighboring points became identical during smoothing."""


def smooth_loop(points, *, method, rounds, radius=None, sigma=None, project=None):
    """Simultaneous updates, including the HC residual (CAD!1801b7a50).

    Symmetric Gaussian, mu=0. No origin-dependent skip or in-place SMP update.
    DentCraft's cyclic 1:2:1 is included as a separate Jacobi baseline.
    """
    p = np.array(points, dtype=float, copy=True)
    if (p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all()
            or type(rounds) is not int or rounds < 1):
        raise ValueError("Expected a finite 3D loop and positive iteration count")
    if method == "jacobi":
        weights = np.array([0.25, 0.5, 0.25])
    elif method in ("hc", "gaussian"):
        if (type(radius) is not int or radius < 1 or len(p) < 2 * radius + 2
                or sigma is None or not np.isfinite(sigma) or sigma <= 0):
            raise ValueError("Invalid Gaussian kernel or too few points")
        weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        weights /= weights.sum()
    else:
        raise ValueError("Unknown smoothing method")
    for _ in range(rounds):
        q = convolve1d(p, weights, axis=0, mode="wrap")
        if method == "hc":
            q += convolve1d(p - q, weights, axis=0, mode="wrap")
        if project is not None:
            q = np.asarray(project(q), float)
        if q.shape != p.shape or not np.isfinite(q).all():
            raise ValueError("Invalid loop")
        if (q == np.roll(q, 1, axis=0)).all(axis=1).any():
            raise CollapsedLoop("Zero-length edge")
        p = q
    return p


def canal_reference(points, t, mode):
    """Uniform Hermite form independent of ivn.canal's recursive interpolation.

    slot12 = point, slot13 = normalized derivative, batch = raw parameter,
    clip = IVN reproduction policy, arch = repeated end controls (Viewer).
    """
    p, t = np.asarray(points, float), np.asarray(t, float)
    if (p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all()
            or t.ndim != 1 or not len(t) or not np.isfinite(t).all()):
        raise ValueError("Invalid control points or parameters")
    if mode in ("slot12", "slot13"):
        t = np.where(t <= 0, 1e-4, np.where(t >= 1, 0.9999, t))
    elif mode == "clip":
        t = t.clip(1e-4, 0.9999)
    elif mode in ("batch", "arch"):
        t = t.clip(0, 1)
    else:
        raise ValueError("Unknown spline policy")
    m = len(p) - 1
    i = np.minimum((m * t).astype(int), m - 1)
    u = (m * t - i)[:, None]
    slopes = np.zeros_like(p)
    slopes[1:-1] = (p[2:] - p[:-2]) / 2
    if mode == "arch":
        slopes[0], slopes[-1] = (p[1] - p[0]) / 2, (p[-1] - p[-2]) / 2
    delta = p[i + 1] - p[i]
    a = slopes[i]
    b = 3 * delta - 2 * a - slopes[i + 1]
    c = a + slopes[i + 1] - 2 * delta
    if mode == "slot13":
        tangent = a + u * (2*b + 3*c*u)
        norm = np.linalg.norm(tangent, axis=1, keepdims=True)
        return np.divide(tangent, norm, out=np.zeros_like(tangent), where=norm > 0)
    return p[i] + u * (a + u * (b + u*c))


def batch_parameters(count):
    """EXE!140aa2fc0 accumulates dt instead of recomputing i/(N-1)."""
    if type(count) is not int or count < 2:
        raise ValueError("At least two samples required")
    return np.r_[0., np.cumsum(np.full(count - 1, 1. / (count - 1)))]

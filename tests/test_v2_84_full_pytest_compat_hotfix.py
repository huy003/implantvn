"""V2-84 surgical compatibility hotfix regressions.

Covers the 3 full-repo pytest regressions introduced between V2-76/V2-77 and older tests
without relaxing any V2-76 or V2-77 clinical geometry or observability safety gates:
1. Uniform ``sample_s_mm`` validation runs before ``_validate_arch_arc_length_consistency``
   when ``require_uniform_s=True`` (used by ``canal_continuity_from_mask``), preserving
   both the ``A11-32`` ``"cách đều"`` error contract and ``V2-76`` forged-``s`` blocking.
2. ``reg_step.refine_p2v`` preserves backward compatibility with spy mocks returning
   ``None`` or bare ``Mock()`` and legacy 9-arg ``PointToVolumeResult`` (``observability_ratio=None``).
3. ``reg_step.refine_p2v`` strictly fails closed on invalid ``observability_ratio``
   (``NaN``/``±Inf``/``<0``/``bool``/``str``/non-numeric) for ``PointToVolumeResult`` and
   explicit duck-typed stubs.
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(SLICER_PKG), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import pano, reg, reg_p2v  # noqa: E402
from ivn.canal import canal_continuity_from_mask  # noqa: E402
from ivn.geom.grid import GeometryError, LabelMap  # noqa: E402
from ImplantVNLib.logic import reg_step  # noqa: E402


def _straight_arch_and_mask() -> tuple[LabelMap, pano.ArchCurve]:
    aff = np.diag([0.5, 1.0, 2.0, 1.0]).astype(np.float64)
    mask = np.zeros((4, 3, 21), dtype=bool)
    mask[1, 1, 1:20] = True
    s = np.arange(21, dtype=np.float64) * 0.5
    pts = np.column_stack((s, np.ones(21), np.full(21, 6.0)))
    arch = pano.ArchCurve(
        control_points_lps=pts.copy(),
        sample_s_mm=s,
        sample_points_lps=pts,
        sample_tangents_lps=np.tile([1.0, 0.0, 0.0], (21, 1)),
        sample_buccal_normals_lps=np.tile([0.0, -1.0, 0.0], (21, 1)),
        arc_length_mm=10.0,
        midline_s_mm=5.0,
        arch_jaw="lower",
    )
    return LabelMap(mask, aff), arch


def _curved_arch_from_xy(xy: np.ndarray, *, s_override: np.ndarray | None = None) -> pano.ArchCurve:
    pts = np.column_stack((xy[:, 0], xy[:, 1], np.zeros(len(xy), dtype=np.float64)))
    seg = np.diff(xy, axis=0)
    sl = np.linalg.norm(seg, axis=1)
    sd = seg / sl[:, None]
    t_xy = np.empty((len(xy), 2), dtype=np.float64)
    t_xy[0], t_xy[-1] = sd[0], sd[-1]
    avg = sd[:-1] + sd[1:]
    t_xy[1:-1] = avg / np.linalg.norm(avg, axis=1, keepdims=True)
    s_arr = np.concatenate(([0.0], np.cumsum(sl))) if s_override is None else s_override
    arc_len = float(s_arr[-1])
    return pano.ArchCurve(
        control_points_lps=pts.copy(),
        sample_s_mm=s_arr,
        sample_points_lps=pts,
        sample_tangents_lps=np.column_stack((t_xy, np.zeros(len(xy), dtype=np.float64))),
        sample_buccal_normals_lps=np.column_stack((t_xy[:, 1], -t_xy[:, 0], np.zeros(len(xy), dtype=np.float64))),
        arc_length_mm=arc_len,
        midline_s_mm=0.5 * arc_len,
        arch_jaw="lower",
    )


def _dummy_p2v_inputs() -> tuple[np.ndarray, reg_step.RegistrationVolume, reg_step.RegistrationPreset]:
    points = np.arange(36.0, dtype=np.float64).reshape(-1, 3)
    volume = reg_step.RegistrationVolume(np.zeros((3, 3, 3), dtype=np.float64), np.eye(4), (1.0, 1.0, 1.0), "")
    preset = reg_step.load_registration_preset()
    return points, volume, preset


def test_v284_uniform_s_precedes_arc_length_consistency_while_v276_forged_s_stays_blocked() -> None:
    mask, arch = _straight_arch_and_mask()
    bad_s = arch.sample_s_mm.copy()
    bad_s[1] += 0.2
    bad_arch = replace(arch, sample_s_mm=bad_s)

    with pytest.raises(pano.PanoError, match="cách đều"):
        pano._validate_arch_curve(bad_arch, allow_collinear=True, require_uniform_s=True)
    with pytest.raises(GeometryError, match="cách đều"):
        canal_continuity_from_mask(mask, bad_arch, site_s_mm=1.0, window_mm=0.0, max_gap_mm=1.0)

    # Non-uniform curved arch passes default pano validator (V2-76 clean_u) but fails canal uniform-s gate.
    theta = np.linspace(math.pi, 0.0, 41, dtype=np.float64)
    curved_nonuniform = _curved_arch_from_xy(np.column_stack((22.0 * np.cos(theta), -20.0 * np.sin(theta) + 8.0)))
    assert pano._validate_arch_curve(curved_nonuniform) is curved_nonuniform
    with pytest.raises(GeometryError, match="cách đều"):
        canal_continuity_from_mask(mask, curved_nonuniform, site_s_mm=5.0, window_mm=1.0, max_gap_mm=1.0)

    # V2-76 forged uniform-s 4.0 mm jump MUST remain blocked by _validate_arch_arc_length_consistency!
    forged_x = np.concatenate((np.arange(0, 11, dtype=np.float64) * 0.2, 6.0 + np.arange(0, 19, dtype=np.float64) * 0.2))
    s_forged = np.arange(len(forged_x), dtype=np.float64) * 0.2
    pts_forged = np.column_stack((forged_x, np.full(len(forged_x), 0.2), np.full(len(forged_x), 0.2)))
    forged_arch = pano.ArchCurve(
        control_points_lps=pts_forged.copy(),
        sample_s_mm=s_forged,
        sample_points_lps=pts_forged,
        sample_tangents_lps=np.tile([1.0, 0.0, 0.0], (len(forged_x), 1)),
        sample_buccal_normals_lps=np.tile([0.0, -1.0, 0.0], (len(forged_x), 1)),
        arc_length_mm=float(s_forged[-1]),
        midline_s_mm=0.05,
        arch_jaw="lower",
    )
    with pytest.raises(GeometryError, match="sample_s_mm"):
        canal_continuity_from_mask(mask, forged_arch, site_s_mm=s_forged[10] + 0.1, window_mm=1.0, max_gap_mm=1.0)


def test_v284_refine_p2v_preserves_spy_mock_and_legacy_9arg_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    points, volume, preset = _dummy_p2v_inputs()

    # 1) Void spy returning None (test_v2_27 contract)
    monkeypatch.setattr(reg_p2v, "register_points_to_volume", lambda *a, **kw: None)
    assert reg_step.refine_p2v(points, volume, np.eye(4), np.eye(4), preset, landmark_iso=1.0) is None

    # 2) Bare Mock() spy (test_v2_44 contract)
    spy = Mock()
    monkeypatch.setattr(reg_p2v, "register_points_to_volume", spy)
    out = reg_step.refine_p2v(points, volume, np.eye(4), np.eye(4), preset, landmark_iso=1.0)
    assert out is spy.return_value

    # 3) Legacy 9-positional-arg PointToVolumeResult (observability_ratio=None)
    legacy = reg_p2v.PointToVolumeResult(np.eye(4), 0.1, 0.9, None, np.eye(6), np.zeros(3), 0.5, 3, None)
    monkeypatch.setattr(reg_p2v, "register_points_to_volume", lambda *a, **kw: legacy)
    got_legacy = reg_step.refine_p2v(points, volume, np.eye(4), np.eye(4), preset, landmark_iso=1.0)
    assert got_legacy is legacy and got_legacy.observability_ratio is None

    # 4) Valid finite observability_ratio passes cleanly
    valid = reg_p2v.PointToVolumeResult(np.eye(4), 0.1, 0.9, None, np.eye(6), np.zeros(3), 0.5, 3, None, 0.42)
    monkeypatch.setattr(reg_p2v, "register_points_to_volume", lambda *a, **kw: valid)
    got_valid = reg_step.refine_p2v(points, volume, np.eye(4), np.eye(4), preset, landmark_iso=1.0)
    assert got_valid is valid and got_valid.observability_ratio == pytest.approx(0.42, abs=0.0)


@pytest.mark.parametrize(
    "bad_obs",
    [float("nan"), float("inf"), float("-inf"), -1e-6, -0.1, True, False, "0.2", object()],
)
def test_v284_refine_p2v_rejects_bad_observability_ratio_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    bad_obs: object,
) -> None:
    points, volume, preset = _dummy_p2v_inputs()

    bad_res = reg_p2v.PointToVolumeResult(
        np.eye(4), 0.1, 0.9, None, np.eye(6), np.zeros(3), 0.5, 3, None, bad_obs  # type: ignore[arg-type]
    )
    for fake_out in (bad_res, SimpleNamespace(observability_ratio=bad_obs), Mock(observability_ratio=bad_obs)):
        monkeypatch.setattr(reg_p2v, "register_points_to_volume", lambda *a, _r=fake_out, **kw: _r)
        with pytest.raises(reg.RegistrationError, match="observability_ratio"):
            reg_step.refine_p2v(points, volume, np.eye(4), np.eye(4), preset, landmark_iso=1.0)

"""AUDIT-V201R: probe độc lập cho e9aeff9 (team/V2-01). CBCT_LPS, mm.

``xfail(strict=True)`` = phần F3 còn mở (docs/audit/AUDIT_V201R.md, F3R); sửa xong thì gỡ marker.
Ca thẳng hàng ở đây là tịnh tiến cứng / lệch 1e-12 mm của chính fixture F3; main (896f0a3) đóng được 100 %.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from ivn import ios_close
sys.path.insert(0, str(Path(__file__).parent))
from test_audit_v201 import PARAMS, RECT, _assert_closed_prism, _prism, _rot


def _subdiv(poly, k):
    p = np.array(poly, float)
    return [tuple(a + (b - a) * j / k) for a, b in zip(p, np.roll(p, -1, axis=0)) for j in range(k)]


RIM = _subdiv([(0, 0), (1, 0), (1, .5), (0, .5)], 10)  # cạnh biên 0,1 / 0,05 mm, diện tích 0,5 mm²


def _close_all(xy, n, shift, jitter=0.0, volume=16.0, height=2.0):
    rng = np.random.default_rng(17)
    refused = []
    for i in range(n):
        q = np.array(xy, float) + rng.uniform(-jitter, jitter, (len(xy), 2))
        v, f = _prism(q, height)
        d = rng.normal(size=3)
        w = v @ _rot(rng).T + shift * d / np.linalg.norm(d)
        try:
            out_v, out_f, _ = ios_close.close_open_scan(w, f, params=PARAMS)
        except ios_close.IOSCloseError:
            refused.append(i)
            continue
        _assert_closed_prism(out_v - out_v.mean(axis=0), out_f, pytest.approx(volume, rel=1e-6))
    assert not refused, f"từ chối {len(refused)}/{n} tư thế"


def test_f3_fixture_near_origin_still_closes():
    _close_all(RECT, 30, 0.0)
    _close_all(RIM, 30, 0.0, volume=1.0)


@pytest.mark.parametrize("shift", [100.0, 500.0])
def test_f3r_translated_collinear_rim(shift):
    _close_all(RIM, 30, shift, volume=1.0)


def test_f3r_rim_off_by_1e12():
    _close_all(_subdiv([(0, 0), (4, 0), (4, 2), (0, 2)], 6), 30, 0.0, jitter=1e-12)

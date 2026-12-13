"""AUDIT-36: thanh tra độc lập A11-36 (RESEARCH ONLY, dữ liệu tổng hợp, CBCT_LPS mm).

``xfail(strict=True)`` = phát hiện N* trong docs/audit/AUDIT_A11_36.md; gỡ marker khi đã sửa.
"""
import numpy as np
import pytest

from ivn.crown import CollisionSettings, CrownError, resolve_collisions_bsr
from ivn.margin_line import MarginLineError
from ivn.prosthetic import DEFAULT_PRESET, _load_params
from tests.margin_line_meshes import revolve, stump_with_shoulder
from tests.test_audit_a1134 import _tilted_cap
from tests.test_crown_eval import box, config
from tests.test_margin_line import bsr_params, dist_to_margin, resample, trace


@pytest.mark.parametrize("azimuth", range(0, 360, 30))
@pytest.mark.parametrize("slope", [0.05, 0.1, 0.15, 0.2])
def test_tilted_rim_every_azimuth_returns_shoulder(slope, azimuth):
    v, f = _tilted_cap(slope)
    a = np.radians(azimuth)
    click = [4 * np.cos(a), 4 * np.sin(a), 7 + 4 * slope * np.cos(a)]
    assert dist_to_margin(trace(v, f, [click], bsr_params()).points).max() < 0.5


def _noisy_cylinder(noise):
    profile = np.array([[0, 0]] + [[5, z] for z in np.linspace(0, 8, 41)] + [[0, 8]], float)
    return revolve(profile, 96, noise, 3)


def _proximal(noise):
    inner = np.array([[4, 0, 1.5], [0, 4, 1.5], [-4, 0, 1.5], [0, -4, 1.6]], float)
    neighbour = box((4.97, -2, 4), (9, 2, 6))
    settings = CollisionSettings([0, 0, 1], inner, config(), mesiodistal_lps=[1, 0, 0])
    return resolve_collisions_bsr(_noisy_cylinder(noise), [neighbour], settings=settings)


def test_clean_wall_proximal_contact_resolves_without_profile():
    assert _proximal(0.0).max_margin_displacement_mm == 0


@pytest.mark.xfail(strict=True, raises=CrownError,
                   reason="N1 (hồi quy): nhiễu 2 µm làm ~96% vách bị khoá như mặt đáy, không dời được")
def test_micrometre_noise_does_not_freeze_axial_wall():
    _proximal(0.002)


@pytest.mark.xfail(strict=True, raises=MarginLineError,
                   reason="N2 (hồi quy): vai có thành trục 0,6 mm bị coi là chỏm, click đúng bờ bị từ chối")
def test_short_axial_wall_shoulder_click():
    v, f = stump_with_shoulder(0.2, 144, z_top=3.6, aligned=True)
    assert dist_to_margin(trace(v, f, [[5, 0, 3]], bsr_params()).points).max() < 0.1


@pytest.mark.xfail(strict=True, reason="N3: nhiễu 0,04 mm trả vòng sai >0,3 mm thay vì fail-closed")
def test_heavy_noise_never_returns_wrong_loop():
    v, f = stump_with_shoulder(0.35, 144, noise=0.04, seed=8, aligned=True)
    a = np.radians(73)
    try:
        result = trace(v, f, [[5 * np.cos(a), 5 * np.sin(a), 3]], bsr_params())
    except MarginLineError:
        return
    assert dist_to_margin(result.points).max() < 0.3


@pytest.mark.xfail(strict=True, reason="N4: click đáy hố nhai sâu 2,5 mm trả góc lõm r=4 (lệch 1 mm)")
def test_deep_fossa_click_never_returns_inner_corner():
    corners = np.array([[0, 0], [5, 0], [5, 3], [4, 3], [4, 7], [2, 7], [0, 4.5]], float)
    profile = np.vstack([resample(corners[i:i + 2], 0.2)[:-1 if i < len(corners) - 2 else None]
                         for i in range(len(corners) - 1)])
    v, f = revolve(profile, 144, 0, 0)
    params, _ = _load_params(DEFAULT_PRESET, 0.1)
    try:
        result = trace(v, f, [[0, 0, 4.5]], params)
    except MarginLineError:
        return
    assert dist_to_margin(result.points).max() < 0.5


@pytest.mark.xfail(strict=True, raises=CrownError,
                   reason="N1b: mẫu trần intaglio nâng mức khoá, tiếp xúc bên dưới trần không dời được")
def test_intaglio_ceiling_sample_does_not_freeze_proximal_contact():
    inner = np.array([[4, 0, 1.5], [0, 4, 1.5], [-4, 0, 1.5], [0, -4, 1.6], [0, 0, 7]], float)
    settings = CollisionSettings([0, 0, 1], inner, config(), mesiodistal_lps=[1, 0, 0])
    resolve_collisions_bsr(_noisy_cylinder(0.0), [box((4.97, -2, 4), (9, 2, 6))], settings=settings)

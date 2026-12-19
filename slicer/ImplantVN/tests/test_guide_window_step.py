"""A11-05: test offline (ngoài Slicer) cho logic.guide_window_step + panel không Qt. Phantom TỔNG HỢP."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EXT_DIR.parents[1]
for _p in (_EXT_DIR, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ImplantVNLib.logic.guide_window_step import (  # noqa: E402
    GuideWindowStep,
    GuideWindowStepError,
    synthetic_demo_context,
)
from ImplantVNLib.ui.guide_window_panel import GuideWindowPanel  # noqa: E402


@pytest.fixture()
def step():
    return GuideWindowStep()


def test_add_window_uses_bsr_observed_preset_size(step):
    d = step.add_window((0, 0, -1.4), x_axis_lps=(1, 0, 0), up_axis_lps=(0, 0, 1))
    assert d.size_mm == (10.0, 5.0, 10.0) and d.size_source == "bsr_observed_preset"
    assert step.preset.preset_source == "bsr_observed" and step.preset.requires_doctor_confirmation
    step.set_size(d.window_id, (4.0, 4.0, 10.0))
    assert d.size_mm == (4.0, 4.0, 10.0) and d.size_source == "user"
    labels = step.labels()
    assert {"ESTIMATED", "bsr_observed", "cần bác sĩ duyệt"} <= set(labels)


def test_fail_closed_bad_inputs(step):
    d = step.add_window((0, 0, 0), x_axis_lps=(1, 0, 0), up_axis_lps=(0, 0, 1), size_mm=(4, 4, 4))
    for bad in ((0.0, 4, 4), (4, 4, 1001.0), (4, -1, 4)):
        with pytest.raises(GuideWindowStepError):
            step.set_size(d.window_id, bad)
    assert d.size_mm == (4.0, 4.0, 4.0)          # giữ nguyên khi từ chối
    with pytest.raises(GuideWindowStepError):
        step.add_window((0, 0, 0), x_axis_lps=(0, 0, 1), up_axis_lps=(0, 0, 1))
    with pytest.raises(GuideWindowStepError):
        step.add_window((2000.0, 0, 0), x_axis_lps=(1, 0, 0), up_axis_lps=(0, 0, 1))
    with pytest.raises(GuideWindowStepError):
        step.remove_window(999)
    with pytest.raises(GuideWindowStepError):
        step.mark_approved("SYNTHETIC-REVIEWER-1")
    assert step.review_status == "draft"
    with pytest.raises(TypeError):
        step.add_window((0, 0, 0))                # trục bắt buộc


def test_auto_generate_every_3_teeth(step):
    ctx = synthetic_demo_context()
    out = step.auto_generate(ctx, start_index=0)
    assert len(out) == 1 and out[0].fdi == 46 and out[0].source == "auto"
    # BSP!0x140b540e0: w_t = 6, T = max(2.0, 0.5) = 2 -> (5.4, 8.0, 6.0)
    assert out[0].size_mm == pytest.approx((5.4, 8.0, 6.0))
    step.auto_generate(ctx, start_index=0)
    assert sum(w.source == "auto" for w in step.windows) == 1      # thay thế, không nhân đôi


def test_build_demo_draft_never_approved(step):
    ctx = synthetic_demo_context()
    step.add_window((0, 0, -1.4), x_axis_lps=(1, 0, 0), up_axis_lps=(0, 0, 1), size_mm=(4.0, 10.0, 4.0))  # Y dọc trục chèn
    res = step.build(ctx)
    assert res.review_status == "draft" and res.requires_doctor_confirmation
    assert "ESTIMATED" in res.labels and res.provenance["preset_source"] == "bsr_observed"
    b = res.body
    assert b.checks["windows"][0]["min_signed_distance_mm"] >= -b.checks["tolerance_mm"]
    assert b.checks["seats"][0]["opening_side"] == "coronal"
    assert b.label.startswith("RESEARCH ONLY")
    assert step.show_in_scene(res) is None           # ngoài Slicer: không có MRML
    assert any("NHÁP" in ln for ln in step.summary_lines(ctx))
    # cửa sổ làm hỏng máng (rơi ngoài lưới) -> fail closed, không giữ kết quả cũ
    step.add_window((300.0, 0, 0), x_axis_lps=(1, 0, 0), up_axis_lps=(0, 0, 1), size_mm=(4, 4, 4))
    with pytest.raises(GuideWindowStepError):
        step.build(ctx)
    assert step.last_result is None and step.last_error


def test_panel_without_qt_headless():
    panel = GuideWindowPanel()
    assert panel.widget is None
    msg = panel.on_add()
    assert "Đã thêm" in msg and len(panel.step.windows) == 1
    assert "Tự sinh" in panel.on_auto()
    assert "Đã xóa" in panel.on_remove()


def test_anchored_reference_and_legacy_warning(step):
    ctx = synthetic_demo_context()
    with pytest.warns(DeprecationWarning):
        step.auto_generate(ctx, start_index=0)
    ref = step.reference(47, 46, [(-2., 1., 0.), (2., 1., 0.)], (0., 0., -1.))
    generated = step.auto_generate(ref, implant_fdi=(47,), every_x_tooth=1)
    assert generated[0].fdi == 46 and generated[0].center_lps == (0., 1., 0.)
    assert step.last_auto.provenance["implant_fdi"] == (47,)
    assert step.last_auto.provenance["start_index"] is None
    assert generated[0].size_mm == pytest.approx((3.6, 9.5, 9.))
    for pair in ((47, 47), (47, 16), (47, 40)):
        with pytest.raises(GuideWindowStepError):
            step.reference(*pair, [(0, 0, 0), (1, 0, 0)], (0, 0, 1))
    with pytest.raises(GuideWindowStepError):
        step.auto_generate(ctx, implant_fdi=(47,), start_index=0)


def test_no_preview_when_window_overlaps_or_crowds_sleeve(step):
    ctx = synthetic_demo_context()
    draft = step.add_window((4., 0., -1.), x_axis_lps=(1, 0, 0), up_axis_lps=(0, 1, 0), size_mm=(4, 3, 8))
    with pytest.raises(GuideWindowStepError, match="sleeve"):
        step.build(ctx, minimum_clearance_mm=1.1)
    step.set_size(draft.window_id, (6, 3, 8))
    with pytest.raises(GuideWindowStepError, match="sleeve"):
        step.build(ctx)
    assert step.last_result is None and step.review_status == "draft"


@pytest.mark.parametrize("sign", [-1., 1.])
def test_longer_arch_keeps_original_support_and_covers_taller_tooth(step, monkeypatch, sign):
    from dataclasses import replace
    from ivn import guide_pipeline as gp

    up = np.array([0., 0., sign])
    surface = np.array([30., 0., 0.])
    teeth = np.tile([surface, -surface], (500, 1))
    # A second peak at arc length 14 is outside the original 11 mm half-arc.
    extra = np.array([30. * np.cos(14/30), 30. * np.sin(14/30), 0.])
    vertices = np.array([surface + 6 * up, extra + 7.5 * up])

    def closure(factory, normal, v, f, shell, params):
        site = factory(normal)
        pts, extent, levels = gp.footprint_with_levels(site, v, shell, params, crop_cap_h=4.)
        return gp.ResearchClosure(v, f, {}, None, site, 4., pts, extent, levels, [])

    monkeypatch.setattr(gp, "close_research_scan", closure)
    base = gp.default_arch_site_params()
    # Shallow ridges use h_apical = min(h_occ - shell/2, crop_cap_h + apical_margin_mm)
    # and h_mouth = max(h_occ + shell + 1.0, h_apical + 2 * shell) (S3-UX-9 crown-wrap fix).
    # base (h_occ=6.0): h_apical = min(4.4, 5.0) = 4.4, h_mouth = max(10.2, 10.8) = 10.8.
    # extended (h_occ=7.5): h_apical = min(5.9, 5.0) = 5.0, h_mouth = max(11.7, 11.4) = 11.7.
    ext_params = replace(base, arch_margin_mm=16.)
    ext_site = gp.site_from_pose(teeth, ext_params, up, surface)
    _, _, ext_levels = gp.footprint_with_levels(ext_site, vertices, 3.2, ext_params, crop_cap_h=4.)
    assert ext_levels["apical_end_h"] == pytest.approx(5.0)
    assert ext_levels["mouth_end_h"] == pytest.approx(11.7)
    for params, top in ((base, 10.8), (ext_params, 11.7)):
        support = step.inspection_support(vertices, None, teeth, up, surface, 3.2, params)
        mid = support.site.height_of(support.footprint_points_lps)
        np.testing.assert_allclose(mid - support.extension_mm, 4.4)
        np.testing.assert_allclose(mid + support.extension_mm, top)
        assert support.levels["apical_end_h"] == pytest.approx(4.4)
        assert support.levels["w_half_height_mm"] == pytest.approx((top - 4.4) / 2)


@pytest.mark.parametrize("buffer, expected_crops", [(15., 1), (5., 2)])
def test_extended_rim_checks_all_lateral_planes(step, monkeypatch, buffer, expected_crops):
    from dataclasses import replace
    from ivn import guide_pipeline as gp, ios_close

    # The outer radius is 37 mm. Extending the arc from 11 to 18 mm at
    # radius 30 moves the outer corners about 7.6 mm along the tangent.
    up = np.array([0., 0., 1.])
    surface = np.array([30., 0., 0.])
    teeth = np.tile([surface, -surface], (500, 1))
    vertices = np.array([surface + 6 * up])
    calls = []

    def close(factory, normal, v, f, shell, params):
        site = factory(normal)
        calls.append(params.arch_margin_mm)
        roi = ios_close.CropROI(tuple(normal), 6., site.footprint_points_lps, lateral_buffer_mm=buffer)
        points, extent, levels = gp.footprint_with_levels(site, v, shell, params, crop_cap_h=4.)
        return gp.ResearchClosure(v, f, {}, roi, site, 4., points, extent, levels, [])

    monkeypatch.setattr(gp, "close_research_scan", close)
    params = replace(gp.default_arch_site_params(), arch_margin_mm=16.)
    result = step.inspection_support(vertices, None, teeth, up, surface, 3.2, params)
    assert calls == [9., 16.][:expected_crops]
    np.testing.assert_allclose(result.footprint_points_lps[:, :2],
                               gp.site_from_pose(teeth, params, up, surface).footprint_points_lps[:, :2])

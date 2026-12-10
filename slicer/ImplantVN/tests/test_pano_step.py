"""Headless unit tests for Step 2 (F02 Panoramic Arch & FDI) in Slicer shell (A9-10).

100% SYNTHETIC — NOT patient data. Runs completely outside 3D Slicer via ``pytest``.
All numeric thresholds in ``SYNTH_PANO_CONFIG`` are synthetic ``THAM_SO_MO`` test
parameters only — NOT clinical thresholds.
"""
from __future__ import annotations

import ast
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any, List

import numpy as np
import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EXT_DIR.parents[1]
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ivn.frames import lps_to_ras_points  # noqa: E402
from ivn.geom import phantom_arch as PA  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.geom.grid import LabelMap  # noqa: E402
from ivn.pano import (  # noqa: E402
    FdiToothDetection,
    PanoConfig,
    PanoError,
)
from ImplantVNLib.logic.pano_step import (  # noqa: E402
    CBCT_DOMAIN_SHIFT_WARNING_VI,
    PANO_WIDTH_WARNING_VI,
    VALID_PERMANENT_FDI,
    PanoStepError,
    PanoStepPresenter,
    PanoStepWidget,
    convert_control_points_to_lps,
    extract_markups_control_points_lps,
)
from scripts.check_portability import scan_file  # noqa: E402

# Synthetic THAM_SO_MO configuration for tests ONLY (NOT clinical thresholds).
SYNTH_PANO_CONFIG = PanoConfig(
    min_control_points=5,
    curve_samples=512,
    pixel_spacing_s_mm=0.40,
    pixel_spacing_z_mm=0.40,
    slab_thickness_mm=16.0,
    slab_step_mm=0.50,
    z_min_mm=-24.0,
    z_max_mm=24.0,
    projection_mode="mip",
    min_tooth_voxels=25,
    min_confidence_threshold=0.60,
    missing_gap_ratio_threshold=1.55,
    midline_tolerance_mm=2.0,
    max_arch_offset_mm=8.0,
)


class _MockSlicerMarkupsCurveNode:
    """Minimal mock of vtkMRMLMarkupsCurveNode storing control points in Slicer RAS."""

    def __init__(self, points_ras: np.ndarray) -> None:
        self._pts_ras = np.asarray(points_ras, dtype=np.float64)

    def GetNumberOfControlPoints(self) -> int:
        return int(self._pts_ras.shape[0])

    def GetNthControlPointPositionWorld(self, idx: int, out_pos: List[float]) -> None:
        out_pos[0] = float(self._pts_ras[idx, 0])
        out_pos[1] = float(self._pts_ras[idx, 1])
        out_pos[2] = float(self._pts_ras[idx, 2])


@pytest.fixture(scope="module")
def phantom_missing_r46() -> dict[str, Any]:
    return PA.build_arch_phantom(scenario="missing_r46_no_wisdom", seed=1)


@pytest.fixture(scope="module")
def phantom_missing_r16() -> dict[str, Any]:
    return PA.build_arch_phantom(scenario="missing_r16_no_wisdom", seed=2)


@pytest.fixture(scope="module")
def phantom_full() -> dict[str, Any]:
    return PA.build_arch_phantom(scenario="full", seed=0)


def test_step_keeps_missing_mask_suggestion_pending(phantom_full: dict[str, Any]) -> None:
    state = PanoStepPresenter().run(
        phantom_full["control_points_lps"],
        phantom_full["volume"],
        None,
        config=SYNTH_PANO_CONFIG,
        render_cpr=False,
    )
    assert state.status == state.fdi_result.fdi_suggestion.status == "not_computable"
    assert state.fdi_result.fdi_suggestion.requires_doctor_confirmation is True
    assert state.suggested_target_fdi is None
    assert state.confirmed_target_fdi is None
    assert state.can_proceed is False


@pytest.fixture(scope="module")
def phantom_missing_r46_r36() -> dict[str, Any]:
    """Synthetic phantom missing both 46 and 36 (triggers multiple_missing_sites)."""
    aff, shape = PA.make_arch_grid()
    model = PA.HorseshoeArchModel(z_0=0.0, c_z=0.0)
    ctrl_info = model.sample_control_points(n_points=13, z_override=0.0)
    present_fdi = tuple(f for f in PA.PERMANENT_FDI_ALL if f not in {18, 28, 38, 48, 46, 36})

    crown = np.zeros(shape, dtype=bool)
    root = np.zeros(shape, dtype=bool)
    for fdi in present_fdi:
        spec = PA._tooth_analytic_spec(fdi, model, 0.0)
        PA._rasterize_tooth_into_masks(aff, shape, spec, crown, root)

    teeth = crown | root
    img = np.zeros(shape, dtype=np.float32)
    img[root] = PA.ROOT_VALUE
    img[crown] = PA.CROWN_VALUE
    vol = Volume(
        data=img,
        affine=aff,
        spacing=PA.DEFAULT_SPACING,
        series_uid="SYNTH-MULTI-46-36",
        provenance={"synthetic": True},
    )
    return {
        "volume": vol,
        "teeth_mask": LabelMap.from_volume(teeth, vol),
        "control_points_lps": ctrl_info["control_points_lps"],
    }


def _make_clean_lower_detections(exclude: tuple[int, ...] = (46,)) -> List[FdiToothDetection]:
    """Build clean ordered lower-arch detections (s_mm 0..150, midline at 75.0)."""
    lower_lr = (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)
    dets: List[FdiToothDetection] = []
    for idx, fdi in enumerate(lower_lr):
        if fdi in exclude:
            continue
        s_val = 10.0 + idx * 9.0
        # Ensure strict separation around midline 77.5
        if fdi >= 31 and fdi <= 38:
            s_val += 4.0
        dets.append(
            FdiToothDetection(
                fdi=fdi,
                quadrant=fdi // 10,
                centroid_lps=None,
                s_mm=s_val,
                confidence=0.95,
            )
        )
    return dets


# ---------------------------------------------------------------------------
# 1. Full F02 workflow: R46 & R16 in CBCT_LPS vs SLICER_RAS (zero L-R flip)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fixture_name", "expected_fdi"),
    [("phantom_missing_r46", 46), ("phantom_missing_r16", 16)],
)
def test_f02_step_r46_and_r16_lps_and_ras_identical_no_lr_flip(
    request: pytest.FixtureRequest,
    fixture_name: str,
    expected_fdi: int,
) -> None:
    ph = request.getfixturevalue(fixture_name)
    ctrl_lps = ph["control_points_lps"]
    ctrl_ras = lps_to_ras_points(ctrl_lps)
    markups_node = _MockSlicerMarkupsCurveNode(ctrl_ras)

    p_lps = PanoStepPresenter()
    st_lps = p_lps.run(
        ctrl_lps,
        ph["volume"],
        ph["teeth_mask"],
        config=SYNTH_PANO_CONFIG,
        input_frame="CBCT_LPS",
        arch_jaw=ph["arch_jaw"],
        pano_source="cbct_reconstruction",
    )

    p_ras = PanoStepPresenter()
    st_ras = p_ras.run(
        ctrl_ras,
        ph["volume"],
        ph["teeth_mask"],
        config=SYNTH_PANO_CONFIG,
        input_frame="SLICER_RAS",
        arch_jaw=ph["arch_jaw"],
        pano_source="cbct_reconstruction",
    )

    p_markups = PanoStepPresenter()
    st_mk = p_markups.run_from_markups_node(
        markups_node,
        ph["volume"],
        ph["teeth_mask"],
        config=SYNTH_PANO_CONFIG,
        arch_jaw=ph["arch_jaw"],
        pano_source="cbct_reconstruction",
    )

    for st in (st_lps, st_ras, st_mk):
        assert st.status == "ok"
        assert st.requires_manual_selection is False
        assert st.suggested_target_fdi == expected_fdi
        assert st.selected_target_fdi == expected_fdi
        # Draft AI only: must NOT be confirmed or approved until clinician acts
        assert st.confirmed_target_fdi is None
        assert st.step_confirmed is False
        assert st.can_proceed is False
        assert st.review_status == "draft_ai"
        assert st.frame == "CBCT_LPS"
        assert st.domain_shift_warning_vi == CBCT_DOMAIN_SHIFT_WARNING_VI
        assert st.pano_width_warning_vi == PANO_WIDTH_WARNING_VI
        assert st.pano_image is not None and st.pano_image.ndim == 2
        assert st.pano_metadata["review_status"] == "draft_ai"
        assert st.pano_metadata["pano_source"] == "cbct_reconstruction"
        assert st.third_molar_absent_info == ph["gt_absent_third_molars"]
        assert st.third_molar_absent_info == (18, 28, 38, 48)
        assert [c.fdi for c in st.missing_site_candidates] == [expected_fdi]
        assert len(st.fdi_table_rows) == len(st.fdi_result.detections)  # type: ignore[union-attr]
        assert all(row.fdi in VALID_PERMANENT_FDI for row in st.fdi_table_rows)

    # Zero Left-Right flip and exact numerical equivalence across LPS, RAS, and Markups node
    assert [r.fdi for r in st_lps.fdi_table_rows] == [r.fdi for r in st_ras.fdi_table_rows]
    assert [r.fdi for r in st_lps.fdi_table_rows] == [r.fdi for r in st_mk.fdi_table_rows]
    np.testing.assert_allclose(st_lps.pano_image, st_ras.pano_image, atol=1e-9)
    np.testing.assert_allclose(st_lps.pano_image, st_mk.pano_image, atol=1e-9)

    # Clinician explicitly confirms suggested site -> still draft_ai (never "approved")
    confirmed = p_ras.confirm_suggested_site(reviewer="SYNTHETIC-REVIEWER-1")
    assert confirmed.confirmed_target_fdi == expected_fdi
    assert confirmed.confirmed_by == "SYNTHETIC-REVIEWER-1"
    assert confirmed.step_confirmed is True
    assert confirmed.can_proceed is True
    assert confirmed.review_status == "draft_ai"


# ---------------------------------------------------------------------------
# 2. needs_manual_selection scenarios & fail-closed clinician selection
# ---------------------------------------------------------------------------


def test_needs_manual_selection_multiple_missing_sites(
    phantom_missing_r46_r36: dict[str, Any],
) -> None:
    p = PanoStepPresenter()
    st = p.run(
        phantom_missing_r46_r36["control_points_lps"],
        phantom_missing_r46_r36["volume"],
        phantom_missing_r46_r36["teeth_mask"],
        config=SYNTH_PANO_CONFIG,
        pano_source="cbct_reconstruction",
    )

    assert st.status == "needs_manual_selection"
    assert st.requires_manual_selection is True
    assert st.suggested_target_fdi is None
    assert st.selected_target_fdi is None
    assert st.confirmed_target_fdi is None
    assert st.step_confirmed is False
    assert st.can_proceed is False
    assert st.review_status == "draft_ai"
    assert st.manual_selection_warning_vi is not None
    assert "needs_manual_selection" in st.manual_selection_warning_vi
    assert "36" in st.manual_selection_warning_vi and "46" in st.manual_selection_warning_vi
    assert "cbct_reconstruction" in st.manual_selection_warning_vi
    assert [c.fdi for c in st.missing_site_candidates] == [36, 46]

    # Cannot auto-confirm when manual selection is required
    with pytest.raises(PanoStepError):
        p.confirm_suggested_site(reviewer="SYNTHETIC-REVIEWER-1")

    # Explicit clinician selection unblocks step while preserving draft_ai
    st2 = p.select_missing_site(46, reviewer="SYNTHETIC-REVIEWER-1")
    assert st2.selected_target_fdi == 46
    assert st2.confirmed_target_fdi == 46
    assert st2.step_confirmed is True
    assert st2.can_proceed is True
    assert st2.review_status == "draft_ai"


def test_needs_manual_selection_full_arch_zero_missing_sites(
    phantom_full: dict[str, Any],
) -> None:
    p = PanoStepPresenter()
    st = p.run(
        phantom_full["control_points_lps"],
        phantom_full["volume"],
        phantom_full["teeth_mask"],
        config=SYNTH_PANO_CONFIG,
    )
    assert st.requires_manual_selection is True
    assert st.status == "needs_manual_selection"
    assert st.selected_target_fdi is None
    assert st.confirmed_target_fdi is None
    assert st.can_proceed is False
    assert st.missing_site_candidates == ()
    assert st.manual_selection_warning_vi is not None
    assert "Không phát hiện khoảng mất răng ứng viên" in st.manual_selection_warning_vi


def test_needs_manual_selection_all_qc_flags_via_detections() -> None:
    p = PanoStepPresenter()

    # Duplicate FDI (two teeth labeled 45)
    dup_dets = _make_clean_lower_detections(exclude=(46,)) + [
        FdiToothDetection(fdi=45, quadrant=4, centroid_lps=None, s_mm=41.0, confidence=0.9)
    ]
    st_dup = p.run_from_detections(dup_dets, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert st_dup.requires_manual_selection is True
    assert st_dup.selected_target_fdi is None
    assert st_dup.can_proceed is False
    assert st_dup.domain_shift_warning_vi is None
    assert st_dup.manual_selection_warning_vi is not None
    assert "duplicate_fdi" in st_dup.manual_selection_warning_vi
    assert "45" in st_dup.manual_selection_warning_vi

    # Anatomical order violation (swap s_mm of 45 and 47)
    base_dets = _make_clean_lower_detections(exclude=(46,))
    swapped_dets = []
    for d in base_dets:
        if d.fdi == 47:
            swapped_dets.append(
                FdiToothDetection(fdi=47, quadrant=4, centroid_lps=None, s_mm=37.0, confidence=0.9)
            )
        elif d.fdi == 45:
            swapped_dets.append(
                FdiToothDetection(fdi=45, quadrant=4, centroid_lps=None, s_mm=19.0, confidence=0.9)
            )
        else:
            swapped_dets.append(d)
    st_ord = p.run_from_detections(swapped_dets, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert st_ord.requires_manual_selection is True
    assert st_ord.selected_target_fdi is None
    assert st_ord.can_proceed is False
    assert st_ord.manual_selection_warning_vi is not None
    assert "anatomy_order_violation" in st_ord.manual_selection_warning_vi

    # Partial FOV (unilateral Q4 only)
    partial_dets = [d for d in base_dets if d.quadrant == 4]
    st_fov = p.run_from_detections(partial_dets, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert st_fov.requires_manual_selection is True
    assert st_fov.selected_target_fdi is None
    assert st_fov.can_proceed is False
    assert st_fov.manual_selection_warning_vi is not None
    assert "partial_fov_suspected" in st_fov.manual_selection_warning_vi

    # Slot overflow flag
    overflow_dets = list(base_dets)
    overflow_dets[0] = FdiToothDetection(
        fdi=overflow_dets[0].fdi,
        quadrant=overflow_dets[0].quadrant,
        centroid_lps=None,
        s_mm=overflow_dets[0].s_mm,
        confidence=0.95,
        flags=("slot_overflow",),
    )
    st_ovf = p.run_from_detections(overflow_dets, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert st_ovf.requires_manual_selection is True
    assert st_ovf.selected_target_fdi is None
    assert st_ovf.can_proceed is False
    assert st_ovf.manual_selection_warning_vi is not None
    assert "slot_overflow" in st_ovf.manual_selection_warning_vi

    # Midline ambiguity (gap between 41 and 31 < midline_tolerance_mm=2.0)
    mid_dets = []
    for d in base_dets:
        if d.fdi == 31:
            s_41 = next(x.s_mm for x in base_dets if x.fdi == 41)
            mid_dets.append(
                FdiToothDetection(fdi=31, quadrant=3, centroid_lps=None, s_mm=s_41 + 1.0, confidence=0.95)
            )
        else:
            mid_dets.append(d)
    st_mid = p.run_from_detections(mid_dets, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert st_mid.requires_manual_selection is True
    assert st_mid.selected_target_fdi is None
    assert st_mid.can_proceed is False
    assert st_mid.manual_selection_warning_vi is not None
    assert "midline_ambiguous" in st_mid.manual_selection_warning_vi

    # Low-confidence detection must also force needs_manual_selection
    low_conf_dets = list(base_dets)
    low_conf_dets[2] = FdiToothDetection(
        fdi=low_conf_dets[2].fdi,
        quadrant=low_conf_dets[2].quadrant,
        centroid_lps=None,
        s_mm=low_conf_dets[2].s_mm,
        confidence=0.25,
    )
    st_low = p.run_from_detections(low_conf_dets, config=SYNTH_PANO_CONFIG, pano_source="radiograph")
    assert st_low.status == "needs_manual_selection"
    assert st_low.requires_manual_selection is True
    assert st_low.suggested_target_fdi is None
    assert st_low.selected_target_fdi is None
    assert st_low.can_proceed is False
    assert st_low.manual_selection_warning_vi is not None
    assert "low_confidence_detections" in st_low.manual_selection_warning_vi

    with pytest.raises(PanoStepError):
        p.confirm_suggested_site(reviewer="SYNTHETIC-REVIEWER-1")
    st_low_sel = p.select_missing_site(46, reviewer="SYNTHETIC-REVIEWER-1")
    assert st_low_sel.confirmed_target_fdi == 46
    assert st_low_sel.can_proceed is True


def test_select_missing_site_rejects_invalid_fdi_and_ai_reviewers(
    phantom_missing_r46: dict[str, Any],
    tmp_path: Path,
) -> None:
    p = PanoStepPresenter()
    p.run(
        phantom_missing_r46["control_points_lps"],
        phantom_missing_r46["volume"],
        phantom_missing_r46["teeth_mask"],
        config=SYNTH_PANO_CONFIG,
    )

    for bad_fdi in (0, 99, 10, 19, 49, -46, True, False, "46", None):
        with pytest.raises(PanoStepError):
            p.select_missing_site(bad_fdi, reviewer="SYNTHETIC-REVIEWER-1")

    for bad_actor in (
        "",
        "   ",
        "ai",
        "agent-01",
        "claude-3",
        "gpt-4",
        "gemini",
        "system",
        "unlisted_doctor",
        " SYNTHETIC-REVIEWER-1 ",
    ):
        with pytest.raises(PanoStepError):
            p.select_missing_site(46, reviewer=bad_actor)

    # Empty reviewers_path must fail closed (not resolve to Path("."))
    with pytest.raises(PanoStepError):
        p.select_missing_site(46, reviewer="SYNTHETIC-REVIEWER-1", reviewers_path="")

    # Corrupt reviewers.json must fail closed
    corrupt_cfg = tmp_path / "corrupt_reviewers.json"
    corrupt_cfg.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(PanoStepError):
        p.select_missing_site(46, reviewer="SYNTHETIC-REVIEWER-1", reviewers_path=corrupt_cfg)

    # Default reviewers_path=None validates against config/reviewers.json
    ok_default = p.select_missing_site(46, reviewer="SYNTHETIC-REVIEWER-1")
    assert ok_default.confirmed_target_fdi == 46
    assert ok_default.review_status == "draft_ai"

    # Custom tmp_path allowlist works and rejects unlisted reviewers
    custom_cfg = tmp_path / "custom_reviewers.json"
    custom_cfg.write_text(
        json.dumps({"schema_version": "1.0", "reviewers": ["BS. Nguyen Van A"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(PanoStepError):
        p.select_missing_site(46, reviewer="SYNTHETIC-REVIEWER-1", reviewers_path=custom_cfg)
    ok_custom = p.select_missing_site(46, reviewer="BS. Nguyen Van A", reviewers_path=custom_cfg)
    assert ok_custom.confirmed_target_fdi == 46
    assert ok_custom.confirmed_by == "BS. Nguyen Van A"
    assert ok_custom.review_status == "draft_ai"


def test_select_missing_site_wisdom_note_idempotent_and_cleared_on_switch(
    phantom_full: dict[str, Any],
) -> None:
    p = PanoStepPresenter()
    p.run(
        phantom_full["control_points_lps"],
        phantom_full["volume"],
        phantom_full["teeth_mask"],
        config=SYNTH_PANO_CONFIG,
    )
    base_warn = p.state.manual_selection_warning_vi
    assert base_warn is not None

    st1 = p.select_missing_site(48, reviewer="SYNTHETIC-REVIEWER-1")
    assert st1.manual_selection_warning_vi is not None
    assert st1.manual_selection_warning_vi.count("FDI 48") == 1

    st2 = p.select_missing_site(48, reviewer="SYNTHETIC-REVIEWER-1")
    assert st2.manual_selection_warning_vi == st1.manual_selection_warning_vi
    assert st2.manual_selection_warning_vi.count("FDI 48") == 1

    st3 = p.select_missing_site(46, reviewer="SYNTHETIC-REVIEWER-1")
    assert st3.manual_selection_warning_vi == base_warn
    assert "FDI 48" not in (st3.manual_selection_warning_vi or "")


# ---------------------------------------------------------------------------
# 3. Fail-closed invalid inputs & zero hardcoded thresholds
# ---------------------------------------------------------------------------


def test_fail_closed_missing_config_bad_frame_and_invalid_masks(
    phantom_missing_r46: dict[str, Any],
) -> None:
    p = PanoStepPresenter()

    with pytest.raises(PanoStepError):
        p.run(
            phantom_missing_r46["control_points_lps"],
            phantom_missing_r46["volume"],
            phantom_missing_r46["teeth_mask"],
            config=None,  # type: ignore[arg-type]
        )

    with pytest.raises(PanoStepError):
        convert_control_points_to_lps(phantom_missing_r46["control_points_lps"], input_frame="RAS")

    with pytest.raises(PanoStepError):
        extract_markups_control_points_lps(None)

    # Mixed bool + float control points must raise PanoStepError before float64 coercion
    with pytest.raises(PanoStepError):
        convert_control_points_to_lps([[True, 1.0, 2.0], [3.0, 4.0, 5.0]])

    class _NonCallableMarkups:
        GetNumberOfControlPoints = 5

    with pytest.raises(PanoStepError):
        extract_markups_control_points_lps(_NonCallableMarkups())

    class _BoolCountMarkups:
        def GetNumberOfControlPoints(self) -> bool:
            return True

    with pytest.raises(PanoStepError):
        extract_markups_control_points_lps(_BoolCountMarkups())

    class _BoolCoordMarkups:
        def GetNumberOfControlPoints(self) -> int:
            return 1

        def GetNthControlPointPositionWorld(self, _idx: int, out_pos: List[Any]) -> None:
            out_pos[0] = True
            out_pos[1] = 1.0
            out_pos[2] = 2.0

    with pytest.raises(PanoStepError):
        extract_markups_control_points_lps(_BoolCoordMarkups())

    # Bare ndarray mask without affine must fail closed inside ivn.pano
    with pytest.raises(PanoError):
        p.run(
            phantom_missing_r46["control_points_lps"],
            phantom_missing_r46["volume"],
            phantom_missing_r46["teeth_mask"].data.copy(),
            config=SYNTH_PANO_CONFIG,
        )

    # Empty teeth mask must fail closed inside ivn.pano
    empty_mask = LabelMap.from_volume(
        np.zeros_like(phantom_missing_r46["teeth_mask"].data),
        phantom_missing_r46["volume"],
    )
    with pytest.raises(PanoError):
        p.run(
            phantom_missing_r46["control_points_lps"],
            phantom_missing_r46["volume"],
            empty_mask,
            config=SYNTH_PANO_CONFIG,
        )


# ---------------------------------------------------------------------------
# 4. ImplantVN.py registration & zero duplicated math / portability AST checks
# ---------------------------------------------------------------------------


def test_implantvn_registers_f02_step_cleanly(
    phantom_missing_r46: dict[str, Any],
) -> None:
    mod = importlib.import_module("ImplantVN")
    assert 2 in mod.REGISTERED_STEPS
    assert mod.REGISTERED_STEPS[2]["f_code"] == "F02"
    assert mod.REGISTERED_STEPS[2]["artifact_id"] == "fdi_site"
    assert mod.REGISTERED_STEPS[2]["presenter_cls"] is PanoStepPresenter
    assert mod.REGISTERED_STEPS[2]["widget_cls"] is PanoStepWidget

    logic = mod.ImplantVNLogic()
    assert isinstance(logic.getStepPresenter(2), PanoStepPresenter)

    ctrl_ras = lps_to_ras_points(phantom_missing_r46["control_points_lps"])
    markups_node = _MockSlicerMarkupsCurveNode(ctrl_ras)
    pts_lps = logic.extractArchControlPoints(markups_node)
    np.testing.assert_allclose(pts_lps, phantom_missing_r46["control_points_lps"], atol=1e-9)

    st = logic.runPanoFdiStep(
        ctrl_ras,
        phantom_missing_r46["volume"],
        phantom_missing_r46["teeth_mask"],
        config=SYNTH_PANO_CONFIG,
        input_frame="SLICER_RAS",
    )
    assert st.suggested_target_fdi == 46
    assert st.confirmed_target_fdi is None
    assert st.review_status == "draft_ai"

    st_conf = logic.selectMissingSiteFdi(46, reviewer="SYNTHETIC-REVIEWER-1")
    assert st_conf.confirmed_target_fdi == 46
    assert st_conf.review_status == "draft_ai"

    widget = mod.ImplantVNWidget(parent=None)
    widget.setup()
    assert widget.pano_step_widget is not None
    custom_widget = PanoStepWidget(logic.pano_step, reviewers_path=_REPO_ROOT / "config" / "reviewers.json")
    assert custom_widget._reviewers_path == _REPO_ROOT / "config" / "reviewers.json"


def test_pano_step_delegates_to_ivn_pano_and_has_no_duplicated_math() -> None:
    pano_step_path = _EXT_DIR / "ImplantVNLib" / "logic" / "pano_step.py"
    implant_vn_path = _EXT_DIR / "ImplantVN.py"

    neg_one_pattern = re.compile(r"(?:\*\s*" + "-1" + r"\b|\b" + "-1" + r"\s*\*)")
    for target_path in (pano_step_path, implant_vn_path):
        src = target_path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(target_path), feature_version=(3, 9))
        assert not neg_one_pattern.search(src), f"Inline sign flip found in {target_path}"
        assert scan_file(target_path) == [], f"Portability violation in {target_path}"

    pano_src = pano_step_path.read_text(encoding="utf-8")
    tree = ast.parse(pano_src, filename=str(pano_step_path), feature_version=(3, 9))

    imported_from_ivn_pano = set()
    imported_from_ivn_frames = set()
    forbidden_modules = {"scipy", "CubicSpline", "ndimage"}
    forbidden_reviewer_helpers = {"_is_ai", "is_ai_actor", "assert_human_clinician"}
    called_names = set()
    called_attrs = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            assert mod_name.split(".")[0] not in forbidden_modules
            for alias in node.names:
                assert alias.name not in forbidden_reviewer_helpers
            if mod_name == "ivn.pano":
                imported_from_ivn_pano.update(a.name for a in node.names)
            elif mod_name == "ivn.frames":
                imported_from_ivn_frames.update(a.name for a in node.names)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_reviewer_helpers
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_reviewer_helpers
                called_attrs.add(node.func.attr)
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_reviewer_helpers

    expected_pano_calls = {
        "fit_arch_curve",
        "render_panoramic",
        "assign_fdi_numbers",
        "validate_pano_fdi_detections",
    }
    assert expected_pano_calls.issubset(imported_from_ivn_pano)
    assert expected_pano_calls.issubset(called_names)
    assert "ras_to_lps_points" in imported_from_ivn_frames
    assert "ras_to_lps_points" in called_names
    assert "_validate_reviewer" in called_attrs

"""V2-121 regression & adversarial suite closing ALL 6 GPT-6.3 Astra XA-CORE-GEO1 Guide P1 findings (#4–#9).

Reproduces every exact counterexample from XA_CORE_GEO1_ASTRA.md (lines 44–109):
  - #4 P1: Checked kit / sleeve paired with SleeveSeatSpec bore smaller than sleeve inner / kit pilot (r=0.784 vs Ø2.0) -> blocked.
  - #5 P1: Floating sleeve housing alone (empty clipped intaglio shell, gap 4.0 mm) -> blocked before union & after all cuts.
  - #6 P1: Zero-depth stepped socket (height == shoulder -> seat_radius_min_mm = +inf) -> blocked; finite continuous measurement required.
  - #7 P1: Exterior-breaching window notch (genus 1 instead of 2) on ordinary assembly path (thin_opening=False) -> blocked.
  - #8 P1: Drill-stop bearing raised ONLY inside C-collar's missing ±75° opening (0.5 mm gap on every solid sector) -> blocked.
  - #9 P1: In-place mutated or replaced shifted guide (+3 mm in X) reaching export_guide_preview -> read-only + digest + bore-recheck blocked.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_ROOT = _ROOT / "slicer" / "ImplantVN"
if str(_SLICER_ROOT) not in sys.path:
    sys.path.insert(0, str(_SLICER_ROOT))

from ivn.catalog import HandpiecePreset, review_catalog
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import DrillSpec, DrillStopSpec, ProtocolKitSpec, build_drilling_sequence
from ivn.guide import SleeveSpec, place_sleeve
from ivn.guide_body import (
    FootprintSpec,
    GuideBodyError,
    GuideBodyResult,
    SleeveSeatSpec,
    WindowSpec,
    build_guide_body,
)
from ivn.guide_pipeline import (
    GuidePipelineError,
    GuidePipelineSettings,
    PreparedGuide,
    SleeveInput,
    _export,
    _footprint,
    export_guide_preview,
    run_guide_pipeline,
)
from ivn.guide_window import (
    GuideWindowError,
    _check_window_pair_separation,
    build_guide_with_windows,
    check_drill_stop,
    drill_stop_pocket,
)
from ivn.mesh_io import STL_RESEARCH_LABEL
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ImplantVNLib.logic.guide_window_step import simulated_window_stop


# ---------------------------------------------------------------------------
# Exact Astra XA-CORE-GEO1 Shared Box Phantom (lines 46–109)
# ---------------------------------------------------------------------------


def _outward_box(height_mm: float = 10.0, half_xy: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """Outward-oriented box [-half_xy, half_xy]^2 x [0, height_mm] split along one diagonal per face."""
    hx, hy, h = float(half_xy), float(half_xy), float(height_mm)
    verts = np.array(
        [
            [-hx, -hy, 0.0],
            [hx, -hy, 0.0],
            [hx, hy, 0.0],
            [-hx, hy, 0.0],
            [-hx, -hy, h],
            [hx, -hy, h],
            [hx, hy, h],
            [-hx, hy, h],
        ],
        dtype=np.float64,
    )
    # Outward-facing CCW triangles (verified positive signed volume = 4 * hx * hy * h)
    faces = np.array(
        [
            # z = 0 (normal -Z)
            [0, 2, 1],
            [0, 3, 2],
            # z = h (normal +Z)
            [4, 5, 6],
            [4, 6, 7],
            # y = -hy (normal -Y)
            [0, 1, 5],
            [0, 5, 4],
            # y = +hy (normal +Y)
            [3, 7, 6],
            [3, 6, 2],
            # x = -hx (normal -X)
            [0, 4, 7],
            [0, 7, 3],
            # x = +hx (normal +X)
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _rect_rim(x_half: float = 8.0, y_half: float = 5.0, z_mm: float = 0.0) -> np.ndarray:
    """Rectangular rim in corner order starting at lower left."""
    return np.array(
        [
            [-x_half, -y_half, z_mm],
            [x_half, -y_half, z_mm],
            [x_half, y_half, z_mm],
            [-x_half, y_half, z_mm],
        ],
        dtype=np.float64,
    )


def _astra_settings(spacing_mm: float = 0.23) -> GuidePipelineSettings:
    return GuidePipelineSettings("upper", 0.2, 0.05, spacing_mm, 1e-6, 1.0)


# =============================================================================
# Finding #4 P1 · Checked kit / sleeve paired with undersized SleeveSeatSpec bore
# =============================================================================


def test_p1_04_undersized_seat_channel_blocked_without_and_with_catalog_kit(tmp_path: Path) -> None:
    v, f = _outward_box(height_mm=10.0)
    rim = _rect_rim(8.0, 5.0, 0.0)
    sleeve_spec = SleeveSpec(3.0, 12.0, 7.0, 1.3)
    bad_seat = SleeveSeatSpec(4.6, 1.6, "coronal", 3.0)

    # 1. Without catalog/kit: channel 1.6 < sleeve inner 3.0 -> MUST fail closed before CSG!
    plan_plain = ImplantPlan("standard", 4.0, 10.0, (2.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none")
    with pytest.raises(GuidePipelineError):
        run_guide_pipeline(
            v,
            f,
            footprint_points_lps=rim,
            sleeves=(SleeveInput(plan_plain, sleeve_spec, bad_seat),),
            settings=_astra_settings(),
            insertion_direction=(0.0, 0.0, 1.0),
            output_dir=tmp_path / "f4_plain",
            prepare_only=True,
        )

    # 2. Direct build_guide_body with channel 1.6 < sleeve inner 3.0 -> MUST also fail closed!
    fp = _footprint(rim, (0.0, 0.0, 1.0), 3.2)
    with pytest.raises(GuideBodyError):
        build_guide_body(
            v,
            f,
            footprint=fp,
            sleeves=(place_sleeve(plan_plain, sleeve_spec),),
            seats=(bad_seat,),
            thickness_mm=3.0,
            offset_mm=0.2,
            spacing_mm=0.23,
            bore_gap_mm=0.2,
            undercut="block",
            axis_unit_tol=1e-6,
            max_grid_bound_fraction=1.0,
        )

    # 3. Exact Astra catalog/kit variant: simulated V2-42 kit drills (2.0, 2.5, 2.8) + sleeve (3, 12, 7, 1.3)
    plan_cat = ImplantPlan("standard", 4.0, 10.0, (2.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none", catalog_ref="sim42-I")
    hp = HandpiecePreset("sim42-H", "sim42-K", 19.0, 31.0, "V2-121 synthetic kit")
    imp_rec = dict(component="implant", catalog_ref="sim42-I", diameter_mm=4.0, length_mm=10.0, apex_diameter_mm=3.0)
    slv_rec = dict(component="sleeve", catalog_ref="sim42-S", **asdict(sleeve_spec))
    saved = dict(
        schema_version=11,
        units="mm",
        catalog_version="simulation",
        components=[imp_rec, slv_rec],
        kit_ref=hp.kit_ref,
        handpiece=asdict(hp),
    )
    catalog = dict(
        units="mm",
        catalog_version="simulation",
        items=[dict(imp_rec, ref="sim42-I")],
        components=[dict(slv_rec, ref="sim42-S")],
    )
    review = review_catalog(saved, catalog)
    drills = (
        DrillSpec("sim42-P", "pilot", 2.0, 30.0),
        DrillSpec("sim42-T", "twist", 2.5, 30.0),
        DrillSpec("sim42-F", "final", 2.8, 30.0),
    )
    stop = DrillStopSpec(3.0, 7.5, 2.25, 150.0)
    kit = ProtocolKitSpec(
        0.7,
        (30.0,),
        hp.kit_ref,
        ("sim42-I",),
        hp,
        implant_ref="sim42-I",
        sleeve_ref="sim42-S",
        catalog_version="simulation",
        source="V2-121 synthetic kit",
        drills=drills,
        guidance_type="c_stop",
        drill_stop=stop,
    )
    seq = build_drilling_sequence(plan_cat, sleeve_spec, kit, review)
    assert [s.drill_diameter_mm for s in seq.steps] == [2.0, 2.5, 2.8]

    with pytest.raises(GuidePipelineError):
        run_guide_pipeline(
            v,
            f,
            footprint_points_lps=rim,
            sleeves=(SleeveInput(plan_cat, sleeve_spec, bad_seat, source="saved"),),
            catalog_review=review,
            kit=kit,
            settings=_astra_settings(),
            insertion_direction=(0.0, 0.0, 1.0),
            output_dir=tmp_path / "f4_kit_bad",
            prepare_only=True,
        )

    # 4. Control: valid matching seat (channel 3.2 >= sleeve 3.0 >= max_drill 2.8 + gap 0.2) PASSES!
    good_seat = SleeveSeatSpec(5.6, 3.2, "coronal", 3.5)
    prepared = run_guide_pipeline(
        v,
        f,
        footprint_points_lps=rim,
        sleeves=(SleeveInput(plan_cat, sleeve_spec, good_seat, source="saved"),),
        catalog_review=review,
        kit=kit,
        settings=_astra_settings(spacing_mm=0.23),
        insertion_direction=(0.0, 0.0, 1.0),
        output_dir=tmp_path / "f4_kit_good",
        prepare_only=True,
    )
    assert prepared.guide.body.checks["bore_rho_exact_min_mm"][0] > 0.5 * 2.8


# =============================================================================
# Finding #5 P1 · Floating sleeve alone rejected (empty clipped intaglio shell)
# =============================================================================


def test_p1_05_floating_sleeve_with_empty_clipped_shell_rejected(tmp_path: Path) -> None:
    # Exact Astra #5 repro: rim [-4, 4]^2 at z=3.15, x=0, sleeve offset=5 (housing z=-9..-4, empty shell!)
    v, f = _outward_box(height_mm=10.0)
    rim = _rect_rim(4.0, 4.0, 3.15)
    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none")
    sleeve_spec = SleeveSpec(3.0, 10.0, 5.0, 5.0)

    with pytest.raises(GuidePipelineError, match="vỏ máng rỗng|thân rỗng|vỏ tựa"):
        run_guide_pipeline(
            v,
            f,
            footprint_points_lps=rim,
            sleeves=(SleeveInput(plan, sleeve_spec),),
            settings=_astra_settings(),
            insertion_direction=(0.0, 0.0, 1.0),
            output_dir=tmp_path / "f5_float",
            prepare_only=True,
        )

    # Also fails closed on direct build_guide_body!
    fp = _footprint(rim, (0.0, 0.0, 1.0), 3.2)
    with pytest.raises(GuideBodyError, match="vỏ máng rỗng|vỏ tựa"):
        build_guide_body(
            v,
            f,
            footprint=fp,
            sleeves=(place_sleeve(plan, sleeve_spec),),
            thickness_mm=3.0,
            offset_mm=0.2,
            spacing_mm=0.23,
            bore_gap_mm=0.2,
            undercut="block",
            axis_unit_tol=1e-6,
            max_grid_bound_fraction=1.0,
        )


# =============================================================================
# Finding #6 P1 · Zero-depth stepped socket rejected (never seat_radius_min_mm = +inf)
# =============================================================================


@pytest.mark.parametrize(
    "bad_seat",
    [
        SleeveSeatSpec(4.4, 3.2, "coronal", 5.0),   # exact Astra #6 repro: height == shoulder -> depth 0
        SleeveSeatSpec(4.4, 3.2, "coronal", 4.85),  # unresolved sub-grid depth (0.15 < 2*0.23)
        SleeveSeatSpec(4.4, 3.2, "apical", 0.0),    # zero-depth apical socket
        SleeveSeatSpec(4.4, 3.2, "coronal", 0.0),   # zero-depth channel / missing shoulder
    ],
)
def test_p1_06_zero_or_unresolved_depth_stepped_socket_rejected(tmp_path: Path, bad_seat: SleeveSeatSpec) -> None:
    v, f = _outward_box(height_mm=6.0)
    rim = _rect_rim(8.0, 5.0, 0.0)
    plan = ImplantPlan("standard", 4.0, 10.0, (3.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none")
    sleeve_spec = SleeveSpec(3.0, 10.0, 5.0, 1.3)

    with pytest.raises(GuidePipelineError):
        run_guide_pipeline(
            v,
            f,
            footprint_points_lps=rim,
            sleeves=(SleeveInput(plan, sleeve_spec, bad_seat),),
            settings=_astra_settings(),
            insertion_direction=(0.0, 0.0, 1.0),
            output_dir=tmp_path / "f6_zero_depth",
            prepare_only=True,
        )


def test_p1_06_valid_stepped_socket_measures_finite_seat_radius_and_depth(tmp_path: Path) -> None:
    v, f = _outward_box(height_mm=6.0)
    rim = _rect_rim(8.0, 5.0, 0.0)
    plan = ImplantPlan("standard", 4.0, 10.0, (3.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none")
    sleeve_spec = SleeveSpec(3.0, 12.0, 7.0, 1.3)
    good_seat = SleeveSeatSpec(5.0, 3.2, "coronal", 3.5)

    prepared = run_guide_pipeline(
        v,
        f,
        footprint_points_lps=rim,
        sleeves=(SleeveInput(plan, sleeve_spec, good_seat),),
        settings=_astra_settings(spacing_mm=0.23),
        insertion_direction=(0.0, 0.0, 1.0),
        output_dir=tmp_path / "f6_valid",
        prepare_only=True,
    )
    sc = prepared.guide.body.checks["seats"][0]
    assert math.isfinite(sc["seat_radius_min_mm"])
    assert sc["seat_radius_min_mm"] >= 2.5 - prepared.guide.body.checks["tolerance_mm"]
    assert sc["usable_depth_mm"] == pytest.approx(3.5, abs=1e-9)


# =============================================================================
# Finding #7 P1 · Missing window rim (exterior notch) blocked on ordinary path
# =============================================================================


def test_p1_07_exterior_breaching_window_notch_rejected_without_thin_opening(tmp_path: Path) -> None:
    # Exact Astra #7 repro: rim [-9,9]x[-5,5], x=4, sleeve height 2.9, window at (-4,-4,-1.7) size (3,4,8)
    v, f = _outward_box(height_mm=10.0)
    rim = _rect_rim(9.0, 5.0, 0.0)
    plan = ImplantPlan("standard", 4.0, 10.0, (4.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none")
    sleeve_spec = SleeveSpec(3.0, 10.0, 2.9, 1.3)

    w_mat = np.eye(4, dtype=np.float64)
    w_mat[:3, 3] = (-4.0, -4.0, -1.7)
    notch_win = WindowSpec(w_mat, (3.0, 4.0, 8.0))

    # thin_opening=False (ordinary assembly path!) MUST reject genus=1 exterior notch!
    with pytest.raises(GuidePipelineError, match="lỗ xuyên|mép cửa sổ"):
        run_guide_pipeline(
            v,
            f,
            footprint_points_lps=rim,
            sleeves=(SleeveInput(plan, sleeve_spec),),
            windows=(notch_win,),
            settings=_astra_settings(spacing_mm=0.23),
            insertion_direction=(0.0, 0.0, 1.0),
            output_dir=tmp_path / "f7_notch",
            prepare_only=True,
        )

    # Control: closed interior window at (-4, 0, -1.7) size (3, 4, 8) (genus=2, 4 closed rim edges) PASSES!
    w_ok_mat = np.eye(4, dtype=np.float64)
    w_ok_mat[:3, 3] = (-4.0, 0.0, -1.7)
    ok_win = WindowSpec(w_ok_mat, (3.0, 4.0, 8.0))
    prepared = run_guide_pipeline(
        v,
        f,
        footprint_points_lps=rim,
        sleeves=(SleeveInput(plan, sleeve_spec),),
        windows=(ok_win,),
        settings=_astra_settings(spacing_mm=0.23),
        insertion_direction=(0.0, 0.0, 1.0),
        output_dir=tmp_path / "f7_ok",
        prepare_only=True,
    )
    assert prepared.guide.body.checks["genus"] == 2
    assert len(prepared.guide.provenance["window_profiles"]) == 1


# =============================================================================
# Finding #8 P1 · Drill-stop bearing raised ONLY in C-collar missing ±75° opening
# =============================================================================


def _build_astra_p8_tube_mesh(
    height_fn,
    *,
    n_sectors: int = 64,
    origin: Tuple[float, float, float] = (4.0, 0.0, -0.5),
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed 64-sector tube in basis (+X, -Y, -Z) around *origin* from XA_CORE_GEO1_ASTRA.md #8."""
    # Cyclic (radius, z_local) profile of 7 rings; local basis (+X, -Y, -Z) has det = +1.
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ey = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    ez = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    org = np.asarray(origin, dtype=np.float64)

    n_rings = 7
    verts = np.zeros((n_sectors, n_rings, 3), dtype=np.float64)
    for s in range(n_sectors):
        theta = (math.tau * s) / float(n_sectors)
        # Signed angle in (-pi, pi]
        ang = ((theta + math.pi) % math.tau) - math.pi
        h = float(height_fn(ang))
        profile = (
            (1.6, 0.0),
            (7.3, 0.0),
            (7.3, 8.8),
            (4.58, 8.8),
            (4.58, h),
            (2.6, h),
            (1.6, h),
        )
        ct, st = math.cos(theta), math.sin(theta)
        radial = ct * ex + st * ey
        for r_idx, (rad, z_loc) in enumerate(profile):
            verts[s, r_idx] = org + rad * radial + z_loc * ez

    v_flat = verts.reshape(-1, 3)
    faces_list: List[Tuple[int, int, int]] = []
    for s in range(n_sectors):
        s_next = (s + 1) % n_sectors
        for j in range(n_rings):
            j_next = (j + 1) % n_rings
            a = s * n_rings + j
            b = s_next * n_rings + j
            c = s_next * n_rings + j_next
            d = s * n_rings + j_next
            # Outward orientation (verified positive signed volume below)
            faces_list.append((a, b, c))
            faces_list.append((a, c, d))
    f_arr = np.asarray(faces_list, dtype=np.int64)
    topo = mesh_topology_report(v_flat, f_arr)
    if topo.signed_volume is not None and topo.signed_volume < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
        topo = mesh_topology_report(v_flat, f_arr)
    assert topo.is_closed_manifold and topo.n_components == 1 and topo.genus == 1
    assert topo.signed_volume is not None and topo.signed_volume > 0.0
    assert self_intersections(v_flat, f_arr)[0] == 0
    return v_flat, f_arr


def test_p1_08_drill_stop_bearing_only_in_missing_opening_sector_rejected() -> None:
    # Exact Astra #8 fixture: simulated_window_stop with opening ±75° about local +X.
    plan = ImplantPlan("standard", 4.0, 10.0, (4.0, 0.0, 10.0), (0.0, 0.0, 1.0), "none")
    request = simulated_window_stop(
        plan,
        np.array([[4.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
        0.3,
    )
    tube, seat, _ = drill_stop_pocket(request, 0.2, 0.3)

    def _fake_body(v_arr: np.ndarray, f_arr: np.ndarray) -> SimpleNamespace:
        return SimpleNamespace(
            vertices=v_arr,
            faces=f_arr,
            params={
                "bore_gap_mm": 0.2,
                "spacing_mm": 0.3,
                "n_windows": 0,
                "seats": [asdict(seat)],
            },
            checks={
                "genus": 1,
                "tolerance_mm": 0.2602,
                "min_thickness_mm": 2.5,
            },
        )

    # 1. Exact Astra #8 counterexample: h=2.995 ONLY within ±45° (inside missing ±75° opening),
    #    while every solid collar sector sits at h=2.5 (0.500 mm axial gap!) -> MUST FAIL CLOSED!
    v_bad, f_bad = _build_astra_p8_tube_mesh(
        lambda ang: 2.995 if abs(ang) <= math.radians(45.0) + 1e-12 else 2.5,
        origin=tube.bottom_center_lps,
    )
    with pytest.raises(GuideWindowError, match="vành cữ đặc|vai tựa"):
        check_drill_stop(request, _fake_body(v_bad, f_bad), (tube,), v_bad, f_bad)

    # 2. Sneaky tiny single-tab attack: raise only ±10° at the back spine (theta=180°) -> MUST FAIL CLOSED!
    v_tab, f_tab = _build_astra_p8_tube_mesh(
        lambda ang: 2.995 if abs(ang) >= math.radians(170.0) - 1e-12 else 2.5,
        origin=tube.bottom_center_lps,
    )
    with pytest.raises(GuideWindowError, match="diện tích|phân bố góc|vành cữ đặc"):
        check_drill_stop(request, _fake_body(v_tab, f_tab), (tube,), v_tab, f_tab)

    # 3. Control: full solid C-collar bearing (h=2.995 for |theta| >= 75°, even with opening lower) PASSES!
    v_ok, f_ok = _build_astra_p8_tube_mesh(
        lambda ang: 2.995 if abs(ang) >= math.radians(70.0) else 2.5,
        origin=tube.bottom_center_lps,
    )
    res_ok = check_drill_stop(request, _fake_body(v_ok, f_ok), (tube,), v_ok, f_ok)
    assert res_ok["shoulder_measured_mm"] == pytest.approx(2.995, abs=1e-6)
    assert res_ok["solid_angular_coverage"] >= 0.95


# =============================================================================
# Finding #9 P1 · Mutated / shifted PreparedGuide blocked before export_guide_preview
# =============================================================================


def test_p1_09_mutated_or_shifted_prepared_guide_blocked_before_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ivn.guide_pipeline as gp

    v, f = _outward_box(height_mm=6.0)
    rim = _rect_rim(8.0, 5.0, 0.0)
    plan = ImplantPlan("standard", 4.0, 10.0, (3.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none")
    sleeve_spec = SleeveSpec(3.0, 12.0, 7.0, 1.3)
    good_seat = SleeveSeatSpec(5.0, 3.2, "coronal", 3.5)

    prepared = run_guide_pipeline(
        v,
        f,
        footprint_points_lps=rim,
        sleeves=(SleeveInput(plan, sleeve_spec, good_seat),),
        settings=_astra_settings(spacing_mm=0.23),
        insertion_direction=(0.0, 0.0, 1.0),
        output_dir=tmp_path / "f9_prep",
        prepare_only=True,
    )

    # 1. Vertices and faces are strictly read-only -> direct in-place shift (+3, 0, 0) fails immediately!
    v_ref = prepared.guide.body.vertices
    assert not v_ref.flags.writeable
    assert not prepared.guide.body.faces.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        v_ref += np.array([3.0, 0.0, 0.0])

    # Intercept _export with an in-memory observer (exact Astra #9 harness)
    export_calls: List[Any] = []
    real_export = gp._export

    def _observer(output_dir: Path, guide: Any, metadata: dict, started: float):
        export_calls.append((output_dir, guide, metadata))
        return SimpleNamespace(guide=guide, stl_path=output_dir / "guide.stl", metadata_path=output_dir / "metadata.json", metadata=metadata)

    monkeypatch.setattr(gp, "_export", _observer)

    # 2. Clean unmodified prepared guide reaches _export cleanly!
    export_guide_preview(tmp_path / "ok_preview", prepared, label="draft", offset_source="test", started=0.0)
    assert len(export_calls) == 1

    # 3. Replacing guide body with a +3 mm X-shifted mesh (read-only copy!) -> MUST fail closed BEFORE _export!
    shifted_v = prepared.guide.body.vertices + np.array([3.0, 0.0, 0.0])
    shifted_body = replace(prepared.guide.body, vertices=shifted_v)
    shifted_guide = replace(prepared.guide, body=shifted_body)
    forged_prepared = replace(prepared, guide=shifted_guide)
    with pytest.raises(GuidePipelineError, match="thay đổi|dịch chuyển|lệch|chắn"):
        export_guide_preview(tmp_path / "bad_preview_1", forged_prepared, label="draft", offset_source="test", started=0.0)
    assert len(export_calls) == 1

    # 3b. Stripping _verify_submitted=None on a forged shifted PreparedGuide -> MUST ALSO fail closed!
    forged_stripped = replace(prepared, guide=shifted_guide, _verify_submitted=None)
    with pytest.raises(GuidePipelineError, match="xác thực|toàn vẹn"):
        export_guide_preview(tmp_path / "bad_preview_1b", forged_stripped, label="draft", offset_source="test", started=0.0)
    assert len(export_calls) == 1

    # 3c. Tampering clinical governance metadata on PreparedGuide -> MUST fail closed!
    tampered_meta = dict(prepared.metadata)
    tampered_meta["approval_implied"] = True
    with pytest.raises(GuidePipelineError, match="approval_implied"):
        export_guide_preview(
            tmp_path / "bad_preview_1c",
            replace(prepared, metadata=tampered_meta),
            label="draft",
            offset_source="test",
            started=0.0,
        )
    assert len(export_calls) == 1

    # 4. Forcing writeable flag on the original array and mutating in-place (+3, 0, 0) -> MUST ALSO fail closed!
    v_ref.setflags(write=True)
    v_ref += np.array([3.0, 0.0, 0.0])
    v_ref.setflags(write=False)
    with pytest.raises(GuidePipelineError, match="thay đổi|dịch chuyển|lệch|chắn"):
        export_guide_preview(tmp_path / "bad_preview_2", prepared, label="draft", offset_source="test", started=0.0)
    assert len(export_calls) == 1

    # Restore _export cleanly
    monkeypatch.setattr(gp, "_export", real_export)


# =============================================================================
# V2-121 R2 Regression Suite (AUDIT_V2121.md: P1-1, P1-2, P2-1, P2-2)
# =============================================================================


def test_r2_p1_1_export_guide_preview_governance_forgery_mutable_checks_and_duck_type_blocked(
    tmp_path: Path,
) -> None:
    """AUDIT-V2121 P1-1:
    (a) Popping/forging governance keys, approval claims, prepared_digest, or sleeves metadata
        MUST fail closed with 0 files written.
    (b) Mutating body.checks['mesh_sha256']=None or body.checks['min_thickness_mm']=999.0
        MUST fail closed in BOTH export_guide_preview and direct _export.
    (c) Duck-typed SimpleNamespace PreparedGuide with shifted STL + forged approval metadata
        MUST fail closed with 0 files written.
    """
    v, f = _outward_box(height_mm=6.0)
    rim = _rect_rim(8.0, 5.0, 0.0)
    plan = ImplantPlan("standard", 4.0, 10.0, (3.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none")
    sleeve_spec = SleeveSpec(3.0, 12.0, 7.0, 1.3)
    good_seat = SleeveSeatSpec(5.0, 3.2, "coronal", 3.5)

    prepared = run_guide_pipeline(
        v,
        f,
        footprint_points_lps=rim,
        sleeves=(SleeveInput(plan, sleeve_spec, good_seat),),
        settings=_astra_settings(spacing_mm=0.23),
        insertion_direction=(0.0, 0.0, 1.0),
        output_dir=tmp_path / "r2_prep",
        prepare_only=True,
    )

    # Control: clean real disk export succeeds with intact draft/research governance.
    ok_dir = tmp_path / "r2_ok_preview"
    ok_res = export_guide_preview(ok_dir, prepared, label="draft", offset_source="test", started=0.0)
    assert ok_res.stl_path.is_file() and ok_res.metadata_path.is_file()
    written_meta = json.loads(ok_res.metadata_path.read_text(encoding="utf-8"))
    assert written_meta["label"] == STL_RESEARCH_LABEL
    assert written_meta["approval_implied"] is False
    assert written_meta["review_status"] == "draft"
    assert written_meta["requires_doctor_confirmation"] is True

    # (a1) Combined exact AUDIT_V2121 repro: pop 5 governance keys + forge approval + sleeves + digest
    forged_all = copy.deepcopy(prepared.metadata)
    for k in ("approval_implied", "requires_doctor_confirmation", "review_status", "status", "mesh_sha256"):
        forged_all.pop(k, None)
    forged_all["label"] = "APPROVED FOR CLINICAL SURGERY"
    forged_all["approved"] = True
    forged_all["prepared_digest"] = "00000000deadbeef"
    forged_all["sleeves"][0]["platform_lps"] = [999.0, 999.0, 999.0]
    bad_a1 = tmp_path / "bad_a1"
    with pytest.raises(GuidePipelineError):
        export_guide_preview(bad_a1, replace(prepared, metadata=forged_all), label="draft", offset_source="test", started=0.0)
    assert not bad_a1.exists()

    # (a2) Popping ANY single mandatory governance key MUST fail closed
    for key in ("label", "approval_implied", "requires_doctor_confirmation", "review_status", "status", "mesh_sha256", "prepared_digest"):
        m_pop = copy.deepcopy(prepared.metadata)
        m_pop.pop(key)
        bad_pop = tmp_path / f"bad_pop_{key}"
        with pytest.raises(GuidePipelineError):
            export_guide_preview(bad_pop, replace(prepared, metadata=m_pop), label="draft", offset_source="test", started=0.0)
        assert not bad_pop.exists()

    # (a3) Adding truthy approval key OR mutating ONLY sleeves/prepared_digest MUST fail closed
    m_appr = copy.deepcopy(prepared.metadata)
    m_appr["approved"] = True
    bad_appr = tmp_path / "bad_appr"
    with pytest.raises(GuidePipelineError, match="phê duyệt|thay đổi"):
        export_guide_preview(bad_appr, replace(prepared, metadata=m_appr), label="draft", offset_source="test", started=0.0)
    assert not bad_appr.exists()

    m_slv = copy.deepcopy(prepared.metadata)
    m_slv["sleeves"][0]["platform_lps"] = [999.0, 999.0, 999.0]
    bad_slv = tmp_path / "bad_slv"
    with pytest.raises(GuidePipelineError, match="thay đổi"):
        export_guide_preview(bad_slv, replace(prepared, metadata=m_slv), label="draft", offset_source="test", started=0.0)
    assert not bad_slv.exists()

    m_dig = copy.deepcopy(prepared.metadata)
    m_dig["prepared_digest"] = "0" * 64
    bad_dig = tmp_path / "bad_dig"
    with pytest.raises(GuidePipelineError, match="prepared_digest|thay đổi"):
        export_guide_preview(bad_dig, replace(prepared, metadata=m_dig), label="draft", offset_source="test", started=0.0)
    assert not bad_dig.exists()

    # (b1) Mutating body.checks["min_thickness_mm"] = 999.0 -> blocked by bound_checks_sha!
    orig_checks = copy.deepcopy(prepared.guide.body.checks)
    try:
        prepared.guide.body.checks["min_thickness_mm"] = 999.0
        bad_b1 = tmp_path / "bad_b1"
        with pytest.raises(GuidePipelineError, match="body.checks|thay đổi"):
            export_guide_preview(bad_b1, prepared, label="draft", offset_source="test", started=0.0)
        assert not bad_b1.exists()

        # (b2) Mutating body.checks["mesh_sha256"] = None -> blocked in BOTH preview AND direct _export!
        prepared.guide.body.checks["mesh_sha256"] = None
        bad_b2 = tmp_path / "bad_b2"
        with pytest.raises(GuidePipelineError, match="mesh_sha256"):
            export_guide_preview(bad_b2, prepared, label="draft", offset_source="test", started=0.0)
        assert not bad_b2.exists()

        bad_b3 = tmp_path / "bad_b3"
        with pytest.raises(GuidePipelineError, match="mesh_sha256"):
            _export(bad_b3, prepared.guide, copy.deepcopy(prepared.metadata), 0.0)
        assert not bad_b3.exists()
    finally:
        prepared.guide.body.checks.clear()
        prepared.guide.body.checks.update(orig_checks)

    # (c) Duck-typed SimpleNamespace PreparedGuide with shifted STL + forged approval -> blocked!
    shifted_v = prepared.guide.body.vertices + np.array([3.0, 0.0, 0.0])
    duck = PreparedGuide(
        SimpleNamespace(body=SimpleNamespace(vertices=shifted_v, faces=prepared.guide.body.faces)),  # type: ignore[arg-type]
        {"label": "APPROVED FOR CLINICAL SURGERY", "timings_s": {}},
        None,
        None,
    )
    bad_c1 = tmp_path / "bad_c1"
    with pytest.raises(GuidePipelineError, match="GuideWindowResult|GuideBodyResult"):
        export_guide_preview(bad_c1, duck, label="draft", offset_source="test", started=0.0)
    assert not bad_c1.exists()

    bad_c2 = tmp_path / "bad_c2"
    with pytest.raises(GuidePipelineError, match="GuideWindowResult|GuideBodyResult"):
        _export(bad_c2, duck.guide, dict(duck.metadata), 0.0)
    assert not bad_c2.exists()


def _build_revolved_profile_tube(
    profile_rz: Sequence[Tuple[float, float]],
    *,
    n_sectors: int = 64,
    origin: Tuple[float, float, float] = (4.0, 0.0, -0.5),
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed genus-1 revolved tube in basis (+X, -Y, -Z) from an arbitrary simple closed (r, z) polygon."""
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ey = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    ez = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    org = np.asarray(origin, dtype=np.float64)

    n_rings = len(profile_rz)
    verts = np.zeros((n_sectors, n_rings, 3), dtype=np.float64)
    for s in range(n_sectors):
        theta = (math.tau * s) / float(n_sectors)
        radial = math.cos(theta) * ex + math.sin(theta) * ey
        for r_idx, (rad, z_loc) in enumerate(profile_rz):
            verts[s, r_idx] = org + rad * radial + z_loc * ez

    v_flat = verts.reshape(-1, 3)
    faces_list: List[Tuple[int, int, int]] = []
    for s in range(n_sectors):
        s_next = (s + 1) % n_sectors
        for j in range(n_rings):
            j_next = (j + 1) % n_rings
            a = s * n_rings + j
            b = s_next * n_rings + j
            c = s_next * n_rings + j_next
            d = s * n_rings + j_next
            faces_list.append((a, b, c))
            faces_list.append((a, c, d))
    f_arr = np.asarray(faces_list, dtype=np.int64)
    topo = mesh_topology_report(v_flat, f_arr)
    if topo.signed_volume is not None and topo.signed_volume < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
        topo = mesh_topology_report(v_flat, f_arr)
    assert topo.is_closed_manifold and topo.n_components == 1 and topo.genus == 1
    assert topo.signed_volume is not None and topo.signed_volume > 0.0
    assert self_intersections(v_flat, f_arr)[0] == 0
    return v_flat, f_arr


def test_r2_p1_2_check_drill_stop_rejects_slanted_sawtooth_corrugated_and_stacked_layers() -> None:
    """AUDIT-V2121 P1-2:
    1. 4 concentric 59°-sloped sawtooth knife-edge ridges (38.5% XY footprint, nz=0.52, 0 flat bearing) -> REJECTED.
    2. 42°-sloped corrugated ring (nz=0.74 >= 0.707, 42.8% XY footprint < 50%, 3D area 57.6% > 50%) -> REJECTED.
    3. 3-layer stacked flat horizontal overhang (nz=1.0, 34.2% XY footprint, 3x naive sum = 102.7%) -> REJECTED.
    4. Control flat horizontal shoulder across full solid C-collar -> PASSES.
    """
    plan = ImplantPlan("standard", 4.0, 10.0, (4.0, 0.0, 10.0), (0.0, 0.0, 1.0), "none")
    request = simulated_window_stop(
        plan,
        np.array([[4.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
        0.3,
    )
    tube, seat, _ = drill_stop_pocket(request, 0.2, 0.3)

    def _fake_body(v_arr: np.ndarray, f_arr: np.ndarray) -> SimpleNamespace:
        return SimpleNamespace(
            vertices=v_arr,
            faces=f_arr,
            params={
                "bore_gap_mm": 0.2,
                "spacing_mm": 0.3,
                "n_windows": 0,
                "seats": [asdict(seat)],
            },
            checks={
                "genus": 1,
                "tolerance_mm": 0.2602,
                "min_thickness_mm": 2.5,
            },
        )

    # 1. Exact AUDIT-V2121 59°-sloped sawtooth knife-edge ridges across r in [2.50, 3.10] (38.5% XY, nz≈0.517),
    #    strictly <= 2.995 < shoulder=3.000 so min_rho_clipped over [3.0, 8.8] clears collar walls cleanly.
    saw_prof: List[Tuple[float, float]] = [
        (1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8), (4.58, 2.50), (3.10, 2.50),
    ]
    r_cur = 3.10
    for _ in range(4):
        saw_prof.append((r_cur, 2.755))
        saw_prof.append((r_cur - 0.145, 2.995))  # 59° upward slope: dz=0.240, dr=0.145 -> nz=0.517
        r_cur -= 0.150
    saw_prof.extend([(2.50, 2.50), (1.60, 2.50)])
    v_saw, f_saw = _build_revolved_profile_tube(saw_prof, origin=tube.bottom_center_lps)
    with pytest.raises(GuideWindowError, match="(?i)vai tựa|diện tích"):
        check_drill_stop(request, _fake_body(v_saw, f_saw), (tube,), v_saw, f_saw)

    # 2. 42°-sloped corrugated ring (nz=0.743 >= 0.707!) across r in [2.45, 3.12] (42.8% XY < 50%, 3D area 57.6%)
    corr_prof: List[Tuple[float, float]] = [
        (1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8), (4.58, 2.50), (3.12, 2.50),
    ]
    r_cur = 3.12
    for _ in range(4):
        corr_prof.append((r_cur, 2.851))
        corr_prof.append((r_cur - 0.160, 2.995))  # 42° upward slope: dz=0.144, dr=0.160 -> nz=0.743 >= 0.707
        r_cur -= 0.1675
    corr_prof.extend([(2.45, 2.50), (1.60, 2.50)])
    v_corr, f_corr = _build_revolved_profile_tube(corr_prof, origin=tube.bottom_center_lps)
    with pytest.raises(GuideWindowError, match="(?i)diện tích"):
        check_drill_stop(request, _fake_body(v_corr, f_corr), (tube,), v_corr, f_corr)

    # 3. 3-layer stacked flat horizontal overhang (nz=1.0, each shelf 34.2% XY -> naive 102.7% > 50%, capped 34.2% < 50%)
    stack_prof: List[Tuple[float, float]] = [
        (1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8), (4.58, 2.50),
        (3.12, 2.50), (3.12, 2.995),
        (2.55, 2.995), (2.55, 2.965), (3.08, 2.965), (3.08, 2.895),
        (2.55, 2.895), (2.55, 2.865), (3.08, 2.865), (3.08, 2.795),
        (2.55, 2.795), (2.55, 2.50), (1.60, 2.50),
    ]
    v_stack, f_stack = _build_revolved_profile_tube(stack_prof, origin=tube.bottom_center_lps)
    with pytest.raises(GuideWindowError, match="(?i)diện tích"):
        check_drill_stop(request, _fake_body(v_stack, f_stack), (tube,), v_stack, f_stack)

    # 4. Control: full flat horizontal bearing at h=2.995 PASSES with projected XY area > 50%
    flat_prof = [
        (1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8), (4.58, 2.995), (2.60, 2.995), (1.60, 2.995),
    ]
    v_flat, f_flat = _build_revolved_profile_tube(flat_prof, origin=tube.bottom_center_lps)
    res_flat = check_drill_stop(request, _fake_body(v_flat, f_flat), (tube,), v_flat, f_flat)
    assert res_flat["solid_bearing_area_mm2"] > 15.0
    assert res_flat["solid_angular_coverage"] >= 0.95


def test_r2_p2_1_window_pair_separation_3d_sat_rejects_crossed_plus_and_skew_obbs() -> None:
    """AUDIT-V2121 P2-1: Exact 15-axis 3D SAT catches crossed '+'-shaped and 3D skew intersecting OBBs."""
    # Exact AUDIT-V2121 crossed '+' pair (neither box contains any corner or center of the other!)
    m_a = np.eye(4, dtype=np.float64)
    m_a[:3, 3] = (-3.5, 0.0, -1.7)
    w_a = WindowSpec(m_a, (5.0, 1.0, 8.0))

    m_b = np.eye(4, dtype=np.float64)
    m_b[:3, 3] = (-5.0, 1.5, -1.7)
    w_b = WindowSpec(m_b, (1.0, 5.0, 8.0))

    with pytest.raises(GuideWindowError, match="chồng lấn|ngăn cách"):
        _check_window_pair_separation((w_a, w_b), 0.0)

    # 3D rotated skew crossed pair (rotated 45° around Z and 35° around X)
    c45 = math.cos(math.radians(45.0))
    s45 = math.sin(math.radians(45.0))
    c35 = math.cos(math.radians(35.0))
    s35 = math.sin(math.radians(35.0))
    rz = np.array([[c45, -s45, 0.0], [s45, c45, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c35, -s35], [0.0, s35, c35]], dtype=np.float64)
    m_s1 = np.eye(4, dtype=np.float64)
    m_s1[:3, :3] = rz
    m_s2 = np.eye(4, dtype=np.float64)
    m_s2[:3, :3] = rx @ rz.T
    w_s1 = WindowSpec(m_s1, (6.0, 0.8, 0.8))
    w_s2 = WindowSpec(m_s2, (0.8, 6.0, 0.8))
    with pytest.raises(GuideWindowError, match="chồng lấn|ngăn cách"):
        _check_window_pair_separation((w_s1, w_s2), 0.0)

    # Separated pair: gap=1.0 mm passes at tol=0.25, fails at tol=1.0
    m_sep = np.eye(4, dtype=np.float64)
    m_sep[:3, 3] = (2.5, 0.0, -1.7)
    w_sep = WindowSpec(m_sep, (5.0, 1.0, 8.0))  # gap along X = (2.5 - (-3.5)) - (2.5 + 2.5) = 1.0 mm
    _check_window_pair_separation((w_a, w_sep), 0.25)
    with pytest.raises(GuideWindowError, match="chồng lấn|ngăn cách"):
        _check_window_pair_separation((w_a, w_sep), 1.0)


def test_r2_p2_2_direct_build_guide_body_rejects_exterior_rim_notch() -> None:
    """AUDIT-V2121 P2-2: Lower-level build_guide_body(..., windows=[notch_win]) rejects exterior rim notches directly."""
    v, f = _outward_box(height_mm=10.0)
    rim = _rect_rim(9.0, 5.0, 0.0)
    fp = _footprint(rim, (0.0, 0.0, 1.0), 3.2)
    plan = ImplantPlan("standard", 4.0, 10.0, (4.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none")
    sp = place_sleeve(plan, SleeveSpec(3.0, 10.0, 2.9, 1.3))

    # Exterior rim notch (genus=1 != 1+1=2) -> rejected directly by build_guide_body!
    w_mat = np.eye(4, dtype=np.float64)
    w_mat[:3, 3] = (-4.0, -4.0, -1.7)
    notch_win = WindowSpec(w_mat, (3.0, 4.0, 8.0))
    with pytest.raises(GuideBodyError, match="lỗ xuyên|mép ngoài"):
        build_guide_body(
            v,
            f,
            footprint=fp,
            sleeves=[sp],
            thickness_mm=3.0,
            offset_mm=0.2,
            spacing_mm=0.23,
            bore_gap_mm=0.2,
            undercut="none",
            axis_unit_tol=1e-6,
            max_grid_bound_fraction=1.0,
            windows=[notch_win],
        )

    # Control: closed interior window (-4, 0, -1.7) -> genus=2 PASSES directly in build_guide_body!
    w_ok_mat = np.eye(4, dtype=np.float64)
    w_ok_mat[:3, 3] = (-4.0, 0.0, -1.7)
    ok_win = WindowSpec(w_ok_mat, (3.0, 4.0, 8.0))
    body_ok = build_guide_body(
        v,
        f,
        footprint=fp,
        sleeves=[sp],
        thickness_mm=3.0,
        offset_mm=0.2,
        spacing_mm=0.23,
        bore_gap_mm=0.2,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
        windows=[ok_win],
    )
    assert body_ok.checks["genus"] == 2


# =============================================================================
# V2-121 R3 Regression Suite (AUDIT_V2121R.md: P1-1, P2-1, P2-2, P3-1, P3-2)
# =============================================================================


def test_r3_p1_1_polar_zbuffer_blocks_multilayer_overhangs_asymmetric_wing_and_preserves_se3_1000mm() -> None:
    """AUDIT-V2121R P1-1:
    (a) 12 narrow (0.042 mm) 3-layer stacked overhangs (31.7% true XY < 50%) -> REJECTED (zero bin-cap amplification).
    (b) 15 narrow (0.020 mm) 8-layer stacked overhangs (18.4% true XY < 50%) -> REJECTED (<= 100% union XY guaranteed).
    (c) Asymmetric 99.1%-dropped right wing at 0.50 mm gap with 0.02 mm wire -> REJECTED by per-wing & per-bin floors.
    (d) Steep 59° sawtooth roof (nz=0.517 < 0.707) occluding lower flat shelf -> REJECTED by max-Z surface normal.
    (e) Coarse-triangulated flat shoulder ((4.58, 2.995)->(1.60, 2.995)) -> exact 21.079 mm² & SE(3) ||t||=1000 mm invariant.
    """
    from scipy.spatial.transform import Rotation

    from ivn import frames

    plan = ImplantPlan("standard", 4.0, 10.0, (4.0, 0.0, 10.0), (0.0, 0.0, 1.0), "none")
    request = simulated_window_stop(
        plan,
        np.array([[4.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
        0.3,
    )
    tube, seat, _ = drill_stop_pocket(request, 0.2, 0.3)

    def _fake_body(v_arr: np.ndarray, f_arr: np.ndarray, seat_obj: SleeveSeatSpec = seat) -> SimpleNamespace:
        return SimpleNamespace(
            vertices=v_arr,
            faces=f_arr,
            params={
                "bore_gap_mm": 0.2,
                "spacing_mm": 0.3,
                "n_windows": 0,
                "seats": [asdict(seat_obj)],
            },
            checks={
                "genus": 1,
                "tolerance_mm": 0.2602,
                "min_thickness_mm": 2.5,
            },
        )

    r_edges_15 = np.linspace(1.60, 3.75, 16)

    # (a) 12 radial strips (0.042 mm wide), 3-layer flat stack inside [2.805, 2.995] (true XY = 5.073 mm² = 31.7% < 50%)
    prof_3layer: List[Tuple[float, float]] = [
        (1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8), (4.58, 2.50),
    ]
    for ir in range(13, 1, -1):
        rc = 0.5 * float(r_edges_15[ir] + r_edges_15[ir + 1])
        r_hi, r_lo, r_stem = rc + 0.021, rc - 0.021, rc - 0.016
        prof_3layer.extend([
            (r_hi, 2.50), (r_hi, 2.825), (r_stem, 2.825), (r_stem, 2.890),
            (r_hi, 2.890), (r_hi, 2.910), (r_stem, 2.910), (r_stem, 2.975),
            (r_hi, 2.975), (r_hi, 2.995), (r_lo, 2.995), (r_lo, 2.50),
        ])
    prof_3layer.append((1.60, 2.50))
    v_3l, f_3l = _build_revolved_profile_tube(prof_3layer, origin=tube.bottom_center_lps)
    with pytest.raises(GuideWindowError, match="(?i)diện tích"):
        check_drill_stop(request, _fake_body(v_3l, f_3l), (tube,), v_3l, f_3l)

    # (b) 15 radial strips (0.020 mm wide), 8-layer flat stack inside [2.775, 2.995] (true XY = 2.934 mm² = 18.4% < 50%)
    prof_8layer: List[Tuple[float, float]] = [
        (1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8), (4.58, 2.50),
    ]
    for ir in range(14, -1, -1):
        rc = 0.5 * float(r_edges_15[ir] + r_edges_15[ir + 1])
        r_hi, r_lo, r_stem = rc + 0.010, rc - 0.010, rc - 0.006
        prof_8layer.append((r_hi, 2.50))
        for layer_idx in range(8):
            z_hi = 2.785 + layer_idx * 0.030
            z_lo = z_hi - 0.012
            if layer_idx > 0:
                prof_8layer.extend([(r_stem, z_lo), (r_hi, z_lo)])
            prof_8layer.append((r_hi, z_hi))
            if layer_idx < 7:
                prof_8layer.append((r_stem, z_hi))
        prof_8layer.extend([(r_lo, 2.995), (r_lo, 2.50)])
    prof_8layer.append((1.60, 2.50))
    v_8l, f_8l = _build_revolved_profile_tube(prof_8layer, origin=tube.bottom_center_lps)
    with pytest.raises(GuideWindowError, match="(?i)diện tích"):
        check_drill_stop(request, _fake_body(v_8l, f_8l), (tube,), v_8l, f_8l)

    # (c) Asymmetric one-wing collapse: full left wing (+72°..+180° at h=2.995), right wing (-180°..-72° at h=2.50)
    #     except a 0.02 mm vertical-walled wire at r in [2.60, 2.62], h=2.995 (0.9% of right wing).
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ey = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    ez = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    org = np.asarray(tube.bottom_center_lps, dtype=np.float64)
    n_sec, n_rg = 128, 9
    verts_asym = np.zeros((n_sec, n_rg, 3), dtype=np.float64)
    for s in range(n_sec):
        th = (math.tau * s) / float(n_sec)
        # In collar frame (+X, -Y, -Z), collar_pose y_c aligns with ey=(-Y), so signed collar angle is th in (-pi, pi]
        ang = ((th + math.pi) % math.tau) - math.pi
        if ang >= math.radians(72.0):
            pr = [
                (1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8),
                (4.58, 2.995), (2.62, 2.995), (2.62, 2.9951), (2.60, 2.9951), (1.60, 2.995),
            ]
        else:
            pr = [
                (1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8),
                (4.58, 2.50), (2.62, 2.50), (2.62, 2.995), (2.60, 2.995), (1.60, 2.50),
            ]
        rad_v = math.cos(th) * ex + math.sin(th) * ey
        for ri, (rr, zz) in enumerate(pr):
            verts_asym[s, ri] = org + rr * rad_v + zz * ez
    v_asym = verts_asym.reshape(-1, 3)
    f_asym_list: List[Tuple[int, int, int]] = []
    for s in range(n_sec):
        sn = (s + 1) % n_sec
        for j in range(n_rg):
            jn = (j + 1) % n_rg
            a, b, c, d = s * n_rg + j, sn * n_rg + j, sn * n_rg + jn, s * n_rg + jn
            f_asym_list.extend([(a, b, c), (a, c, d)])
    f_asym = np.asarray(f_asym_list, dtype=np.int64)
    tp_asym = mesh_topology_report(v_asym, f_asym)
    if tp_asym.signed_volume is not None and tp_asym.signed_volume < 0.0:
        f_asym = f_asym[:, [0, 2, 1]]
        tp_asym = mesh_topology_report(v_asym, f_asym)
    assert tp_asym.is_closed_manifold and tp_asym.n_components == 1 and tp_asym.genus == 1
    assert self_intersections(v_asym, f_asym)[0] == 0
    with pytest.raises(GuideWindowError, match="(?i)không đối xứng|phân bố góc|diện tích"):
        check_drill_stop(request, _fake_body(v_asym, f_asym), (tube,), v_asym, f_asym)

    # (d) Steep 59° overhanging sawtooth roof (nz=0.514 < 0.707) sheltering a wide flat shelf at z=2.770:
    #     Without max-Z occlusion, the z=2.770 flat shelf (r in [1.80, 3.60], |2.770 - 3.0| = 0.230 <= tol_z)
    #     would contribute ~11.2 mm² (> 50%); with 2D polar Z-buffer max-Z occlusion, the 59° roof wins and rejects!
    prof_tent_over_flat: List[Tuple[float, float]] = [
        (1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8), (4.58, 2.50),
        (3.65, 2.50),
    ]
    r_c = 3.65
    for _ in range(15):
        prof_tent_over_flat.append((r_c, 2.820))
        prof_tent_over_flat.append((r_c - 0.105, 2.995))  # dz=0.175, dr=0.105 -> nz=0.514 < 0.707
        r_c -= 0.115
    prof_tent_over_flat.extend([
        (r_c, 2.820),
        (r_c, 2.800),
        (3.60, 2.800),
        (3.60, 2.770),
        (1.80, 2.770),
        (1.80, 2.50),
        (1.60, 2.50),
    ])
    v_tent, f_tent = _build_revolved_profile_tube(prof_tent_over_flat, origin=tube.bottom_center_lps)
    with pytest.raises(GuideWindowError, match="(?i)vai tựa|diện tích"):
        check_drill_stop(request, _fake_body(v_tent, f_tent), (tube,), v_tent, f_tent)

    # (e) Coarse-triangulated flat shoulder without intermediate radial vertex + SE(3) ||t||=1000 mm invariance
    coarse_flat = [(1.60, 0.0), (7.30, 0.0), (7.30, 8.8), (4.58, 8.8), (4.58, 2.995), (1.60, 2.995)]
    v_cf, f_cf = _build_revolved_profile_tube(coarse_flat, n_sectors=64, origin=tube.bottom_center_lps)
    res_cf = check_drill_stop(request, _fake_body(v_cf, f_cf), (tube,), v_cf, f_cf)
    exact_solid_area = 0.5 * (3.75 ** 2 - 1.60 ** 2) * math.radians(210.0)
    assert res_cf["solid_bearing_area_mm2"] <= exact_solid_area + 1e-9
    assert res_cf["solid_bearing_area_mm2"] == pytest.approx(exact_solid_area, abs=0.05)
    assert res_cf["solid_angular_coverage"] == pytest.approx(1.0, abs=1e-9)

    for seed in range(6):
        rng = np.random.default_rng(2121 + seed)
        rot = Rotation.random(random_state=2121 + seed).as_matrix()
        t_vec = rng.normal(size=3)
        t_vec = (t_vec / np.linalg.norm(t_vec)) * 1000.0
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot
        mat[:3, 3] = t_vec
        frames.assert_rigid(mat)
        plan_m = ImplantPlan(
            "standard",
            4.0,
            10.0,
            tuple(frames.apply(mat, (4.0, 0.0, 10.0))[0]),
            tuple(rot @ np.array([0.0, 0.0, 1.0])),
            "none",
        )
        req_m = simulated_window_stop(
            plan_m,
            frames.apply(mat, np.array([[4.0, 0.0, 0.0]])),
            frames.apply(mat, np.array([[0.0, 0.0, 0.0]])),
            0.3,
        )
        tube_m, seat_m, _ = drill_stop_pocket(req_m, 0.2, 0.3)
        v_mov = frames.apply(mat, v_cf)
        res_m = check_drill_stop(req_m, _fake_body(v_mov, f_cf, seat_m), (tube_m,), v_mov, f_cf)
        assert res_m["solid_bearing_area_mm2"] == pytest.approx(res_cf["solid_bearing_area_mm2"], abs=1e-9)
        assert res_m["shoulder_measured_mm"] == pytest.approx(res_cf["shoulder_measured_mm"], abs=1e-9)
        assert res_m["radial_clearance_mm"] == pytest.approx(res_cf["radial_clearance_mm"], abs=1e-9)


def test_r3_p2_1_and_p3_2_recheck_allowlist_recursive_approval_denylist_and_guide_governance_binding(
    tmp_path: Path,
) -> None:
    """AUDIT-V2121R P2-1 & P3-2:
    (a) Unbounded recheck_out keys, nested approval claims in recheck_out, and side-effect mutations inside recheck()
        MUST fail closed with 0 files written.
    (b) Forging GuideWindowResult / GuideBodyResult governance fields (body.label, review_status,
        requires_doctor_confirmation, labels, provenance) MUST fail closed.
    (c) Top-level and nested approval/clinical-ready keys in extra_metadata or metadata MUST fail closed recursively.
    (d) P3-2: PreparedGuide._verify_submitted 2-arg typing, strict dict check on body.checks, and GuidePipelineError on NaN label.
    """
    import typing

    from ivn.guide_pipeline import _validate_draft_governance_metadata

    v, f = _outward_box(height_mm=6.0)
    rim = _rect_rim(8.0, 5.0, 0.0)
    plan = ImplantPlan("standard", 4.0, 10.0, (3.0, 0.0, 1.0), (0.0, 0.0, 1.0), "none")
    sleeve_spec = SleeveSpec(3.0, 12.0, 7.0, 1.3)
    good_seat = SleeveSeatSpec(5.0, 3.2, "coronal", 3.5)

    # (c1) Fast fail-closed recursive check on extra_metadata before CAD export
    for idx_em, bad_extra in enumerate([
        {"is_approved": True},
        {"clinical_ready": True},
        {"nested": {"approved": True}},
        {"deep": [{"clinical_clearance": "APPROVED FOR CLINICAL SURGERY"}]},
        {"nested_flag": {"requires_doctor_confirmation": False}},
        {"nested_flag": {"approval_implied": True}},
        {"preview_only": False},
        ["not_a_dict"],  # type: ignore[list-item]
    ]):
        bad_em_dir = tmp_path / f"r3_bad_em_{idx_em}"
        with pytest.raises(GuidePipelineError):
            run_guide_pipeline(
                v,
                f,
                footprint_points_lps=rim,
                sleeves=(SleeveInput(plan, sleeve_spec, good_seat),),
                settings=_astra_settings(spacing_mm=0.23),
                insertion_direction=(0.0, 0.0, 1.0),
                output_dir=bad_em_dir,
                extra_metadata=bad_extra,  # type: ignore[arg-type]
                prepare_only=True,
            )
        assert not bad_em_dir.exists()

    prepared = run_guide_pipeline(
        v,
        f,
        footprint_points_lps=rim,
        sleeves=(SleeveInput(plan, sleeve_spec, good_seat),),
        settings=_astra_settings(spacing_mm=0.23),
        insertion_direction=(0.0, 0.0, 1.0),
        output_dir=tmp_path / "r3_prep",
        prepare_only=True,
    )

    # (a1) Exact AUDIT-V2121R P2-1(a) unbounded recheck_out overwrite payload
    evil_recheck_out = {
        "preview_only": False,
        "prepared_digest": "0" * 64,
        "sleeves": [{"platform_lps": [999.0, 999.0, 999.0]}],
        "min_thickness_mm": 999.0,
        "is_approved": True,
        "clinical_clearance": "APPROVED FOR CLINICAL SURGERY",
    }
    bad_ra1 = tmp_path / "r3_bad_ra1"
    with pytest.raises(GuidePipelineError, match="recheck"):
        export_guide_preview(
            bad_ra1,
            replace(prepared, recheck=lambda: evil_recheck_out),
            label="draft",
            offset_source="test",
            started=0.0,
        )
    assert not bad_ra1.exists()

    # (a2) Nested approval claim hidden inside an allowed recheck_out key
    bad_ra2 = tmp_path / "r3_bad_ra2"
    with pytest.raises(GuidePipelineError, match="phê duyệt"):
        export_guide_preview(
            bad_ra2,
            replace(prepared, recheck=lambda: {"jaw_orientation": {"is_approved": True}}),
            label="draft",
            offset_source="test",
            started=0.0,
        )
    assert not bad_ra2.exists()

    # (a3) recheck() mutating body.checks["min_thickness_mm"] = 999.0 as an in-place side effect
    orig_checks = copy.deepcopy(prepared.guide.body.checks)
    try:
        def _mutating_recheck() -> dict:
            prepared.guide.body.checks["min_thickness_mm"] = 999.0
            return {}

        bad_ra3 = tmp_path / "r3_bad_ra3"
        with pytest.raises(GuidePipelineError, match="body.checks|thay đổi"):
            export_guide_preview(
                bad_ra3,
                replace(prepared, recheck=_mutating_recheck),
                label="draft",
                offset_source="test",
                started=0.0,
            )
        assert not bad_ra3.exists()
    finally:
        prepared.guide.body.checks.clear()
        prepared.guide.body.checks.update(orig_checks)

    # (b) Exact AUDIT-V2121R P2-1(b) forged GuideWindowResult / GuideBodyResult governance fields
    forged_variants = [
        replace(
            prepared.guide,
            body=replace(prepared.guide.body, label="APPROVED FOR CLINICAL SURGERY"),
            review_status="approved",
            requires_doctor_confirmation=False,
            labels=("APPROVED FOR SURGERY",),
            provenance={**prepared.guide.provenance, "approved": True},
        ),
        replace(prepared.guide, body=replace(prepared.guide.body, label="APPROVED FOR CLINICAL SURGERY")),
        replace(prepared.guide, review_status="approved"),
        replace(prepared.guide, requires_doctor_confirmation=False),
        replace(prepared.guide, labels=("APPROVED FOR SURGERY",)),
        replace(prepared.guide, provenance={**prepared.guide.provenance, "approved": True}),
        replace(prepared.guide, provenance={**prepared.guide.provenance, "preset_source": "tampered"}),
    ]
    for idx_g, fg in enumerate(forged_variants):
        bad_gb = tmp_path / f"r3_bad_gb_{idx_g}"
        with pytest.raises(GuidePipelineError):
            export_guide_preview(
                bad_gb,
                replace(prepared, guide=fg),
                label="draft",
                offset_source="test",
                started=0.0,
            )
        assert not bad_gb.exists()

    # (c2) Nested approval key in direct _export / _validate_draft_governance_metadata
    nested_meta = copy.deepcopy(prepared.metadata)
    nested_meta["nested"] = {"approved": True}
    bad_exp = tmp_path / "r3_bad_nested_exp"
    with pytest.raises(GuidePipelineError, match="phê duyệt"):
        _export(bad_exp, prepared.guide, nested_meta, 0.0)
    assert not bad_exp.exists()

    # (d) P3-2: 2-arg _verify_submitted annotation, strict dict check on body.checks, and NaN label -> GuidePipelineError
    hints = typing.get_type_hints(PreparedGuide)
    verify_args = typing.get_args(hints["_verify_submitted"])[0]
    assert len(typing.get_args(verify_args)[0]) == 2

    class _ChecksSubDict(dict):
        pass

    sub_checks_guide = replace(
        prepared.guide,
        body=replace(prepared.guide.body, checks=_ChecksSubDict(prepared.guide.body.checks)),
    )
    with pytest.raises(GuidePipelineError, match="dict"):
        _validate_draft_governance_metadata(copy.deepcopy(prepared.metadata), sub_checks_guide)

    for idx_nan, bad_preview_kw in enumerate([
        {"label": float("nan"), "offset_source": "test", "started": 0.0},  # type: ignore[dict-item]
        {"label": "  ", "offset_source": "test", "started": 0.0},
        {"label": "draft", "offset_source": float("nan"), "started": 0.0},  # type: ignore[dict-item]
        {"label": "draft", "offset_source": "test", "started": float("nan")},
    ]):
        bad_p32 = tmp_path / f"r3_bad_p32_{idx_nan}"
        with pytest.raises(GuidePipelineError):
            export_guide_preview(bad_p32, prepared, **bad_preview_kw)  # type: ignore[arg-type]
        assert not bad_p32.exists()

    # Clean idempotent preview export still succeeds with intact governance
    clean_out = tmp_path / "r3_clean_preview"
    res_clean = export_guide_preview(clean_out, prepared, label="draft", offset_source="test", started=0.0)
    assert b"DRAFT PREVIEW 0.23 mm - DO NOT PRINT" in res_clean.stl_path.read_bytes()[:80]
    disk_meta = json.loads(res_clean.metadata_path.read_text(encoding="utf-8"))
    assert disk_meta["preview_only"] is True
    assert disk_meta["review_status"] == "draft"
    assert disk_meta["requires_doctor_confirmation"] is True
    assert res_clean.guide.review_status == "draft"
    assert res_clean.guide.requires_doctor_confirmation is True
    assert res_clean.guide.body.label == STL_RESEARCH_LABEL


def test_r3_p2_2_direct_build_guide_body_blocks_multi_window_genus_cancellation_and_enforces_f32_topology() -> None:
    """AUDIT-V2121R P2-2:
    (a) [w_two_walls (+2 genus), notch_rim2 (+0 genus)] global-genus cancellation -> REJECTED directly by build_guide_body.
    (b) [SLOT_WIN (hits housing), notch_edge] and [SLOT_WIN, notch_rim2] -> REJECTED directly by build_guide_body,
        while valid [SLOT_WIN] passes with float32 STL topology verified.
    """
    from tests.test_guide_body import _fp as _tb_fp, _sleeve as _tb_sleeve, _tooth as _tb_tooth
    from tests.test_guide_window import SLOT_WIN, _rotz

    vt, ft = _tb_tooth()
    common_kw = dict(
        footprint=_tb_fp(),
        sleeves=[_tb_sleeve()],
        thickness_mm=2.0,
        offset_mm=0.4,
        spacing_mm=0.3,
        bore_gap_mm=0.4,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
    )

    w_two_walls = WindowSpec(_rotz(0.0, (-2.0, 0.0, 2.5)), (2.0, 18.0, 2.0))
    notch_rim2 = WindowSpec(_rotz(0.0, (-6.5, 0.0, 5.5)), (4.0, 3.0, 3.0))
    notch_edge = WindowSpec(_rotz(0.0, (-6.5, 0.0, -1.4)), (4.0, 3.0, 10.0))

    with pytest.raises(GuideBodyError, match="lỗ xuyên|mép ngoài"):
        build_guide_body(vt, ft, windows=[w_two_walls, notch_rim2], **common_kw)

    with pytest.raises(GuideBodyError, match="lỗ xuyên|mép ngoài"):
        build_guide_body(vt, ft, windows=[SLOT_WIN, notch_rim2], **common_kw)

    with pytest.raises(GuideBodyError, match="lỗ xuyên|mép ngoài"):
        build_guide_body(vt, ft, windows=[SLOT_WIN, notch_edge], **common_kw)

    body_slot = build_guide_body(vt, ft, windows=[SLOT_WIN], **common_kw)
    topo32 = mesh_topology_report(body_slot.vertices.astype(np.float32).astype(np.float64), body_slot.faces)
    assert topo32.is_closed_manifold and topo32.n_components == 1 and topo32.genus == body_slot.checks["genus"] == 3


def test_r3_p3_1_obb_sat_exact_touching_at_900mm_and_nan_tol_rejected() -> None:
    """AUDIT-V2121R P3-1:
    1. 100 exact-touching (true gap == 0.0) rotated 3D OBB pairs at ||t|| = 900 mm -> 0/100 false separations at tol=0.0,
       and 100/100 separated when shifted apart by +1e-5 mm along the contact normal.
    2. Non-finite (NaN, ±Inf), negative, and non-numeric tol values fail closed with GuideWindowError.
    """
    from scipy.spatial.transform import Rotation

    from ivn.guide_window import _obb_sat_separated

    for seed in range(100):
        rng = np.random.default_rng(9000 + seed)
        r1 = Rotation.random(random_state=9000 + 2 * seed).as_matrix()
        r2 = Rotation.random(random_state=9000 + 2 * seed + 1).as_matrix()
        s1 = tuple(float(x) for x in rng.uniform(1.0, 6.0, size=3))
        s2 = tuple(float(x) for x in rng.uniform(1.0, 6.0, size=3))
        n_vec = r1[:, 0]
        p_loc1 = np.array(
            [0.5 * s1[0], rng.uniform(-0.8, 0.8) * 0.5 * s1[1], rng.uniform(-0.8, 0.8) * 0.5 * s1[2]],
            dtype=np.float64,
        )
        signs = -np.sign(r2.T @ n_vec)
        signs[signs == 0.0] = -1.0
        v2_loc = 0.5 * np.asarray(s2, dtype=np.float64) * signs
        base_t = rng.normal(size=3)
        base_t = (base_t / np.linalg.norm(base_t)) * 900.0
        p_contact = base_t + r1 @ p_loc1
        c2 = p_contact - r2 @ v2_loc

        m1 = np.eye(4, dtype=np.float64)
        m1[:3, :3] = r1
        m1[:3, 3] = base_t
        m2 = np.eye(4, dtype=np.float64)
        m2[:3, :3] = r2
        m2[:3, 3] = c2

        w1, w2 = WindowSpec(m1, s1), WindowSpec(m2, s2)
        assert _obb_sat_separated(w1, w2, 0.0) is False

        m2_sep = m2.copy()
        m2_sep[:3, 3] = c2 + 1e-5 * n_vec
        assert _obb_sat_separated(w1, WindowSpec(m2_sep, s2), 0.0) is True

    for bad_tol in (float("nan"), float("inf"), -float("inf"), -0.01, True, "0.0", None):
        with pytest.raises(GuideWindowError):
            _obb_sat_separated(w1, w2, bad_tol)  # type: ignore[arg-type]

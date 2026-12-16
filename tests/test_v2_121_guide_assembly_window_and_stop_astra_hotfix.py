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


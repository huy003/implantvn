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

from dataclasses import asdict, replace
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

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
    SleeveInput,
    _footprint,
    export_guide_preview,
    run_guide_pipeline,
)
from ivn.guide_window import (
    GuideWindowError,
    build_guide_with_windows,
    check_drill_stop,
    drill_stop_pocket,
)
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

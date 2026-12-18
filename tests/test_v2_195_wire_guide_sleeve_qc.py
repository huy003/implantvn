"""Wave 23 Slice B (#195): Live Step 7 guide sleeve bore/collar QC wiring tests.

Covers:
- config/presets/guide_sleeve_fit_qc_ivn.json (governance, zero-echo fail-closed loader, B-1/B-2/B-5/B-7/T-4/T-5)
- slicer/ImplantVN/ImplantVNLib/logic/guide_sleeve_qc_step.py (adapter, cross-checks, mesh-once SI, status formatter)
- slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py (worker thread safety, UI-thread ReviewGraph diagnostics,
  non-blocking sync static note, stale revision, clear_scene, zero-echo UNKNOWN, bare-instance compatibility)
- Python 3.9 AST & standalone import hygiene
"""
from __future__ import annotations

import ast
import copy
from concurrent.futures import Future, ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import threading
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _folder in (ROOT, ROOT / "slicer" / "ImplantVN"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from ivn.decision.model import ImplantPlan
from ivn.guide import SleeveSpec
from ivn.guide_body import GuideBodyResult, SleeveSeatSpec, _mesh_sha256
from ivn.guide_pipeline import (
    GuidePipelineResult,
    GuidePipelineSettings,
    SleeveInput,
    export_guide_preview,
    run_guide_pipeline,
)
from ivn.guide_window import GuideWindowResult, PRESET_PATH
from ivn.ios_close import default_preset_path as default_ios_close_preset_path
from ivn.mesh_io import STL_RESEARCH_LABEL
from ivn.review import ReviewGraph
from ivn.sleeve_fit_qc import (
    SleeveBoreFitQC,
    SleeveGeometrySpec,
    evaluate_guide_sleeve_bore_fit_qc,
)
from tests.test_mesh_offset import box as make_box

try:
    from ImplantVNLib.logic.guide_sleeve_qc_step import (
        DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET,
        GuideSleeveFitQCProfile,
        GuideSleeveFitQCPreset,
        GuideSleeveQCError,
        evaluate_guide_result_sleeve_qc,
        format_guide_sleeve_qc_status,
        load_guide_sleeve_fit_qc_preset,
        sleeve_bore_fit_diagnostics,
    )
except ModuleNotFoundError as _exc:  # pragma: no cover - fallback when pydicom absent in minimal sandbox
    if _exc.name != "pydicom":
        raise
    _mod_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_sleeve_qc_step.py"
    _spec = importlib.util.spec_from_file_location("guide_sleeve_qc_step_standalone", _mod_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET = _mod.DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET
    GuideSleeveFitQCProfile = _mod.GuideSleeveFitQCProfile
    GuideSleeveFitQCPreset = _mod.GuideSleeveFitQCPreset
    GuideSleeveQCError = _mod.GuideSleeveQCError
    evaluate_guide_result_sleeve_qc = _mod.evaluate_guide_result_sleeve_qc
    format_guide_sleeve_qc_status = _mod.format_guide_sleeve_qc_status
    load_guide_sleeve_fit_qc_preset = _mod.load_guide_sleeve_fit_qc_preset
    sleeve_bore_fit_diagnostics = _mod.sleeve_bore_fit_diagnostics


# ---------------------------------------------------------------------------
# Helpers: synthetic watertight guide / annular collar mesh builders
# ---------------------------------------------------------------------------


def _make_annular_collar(
    r_in: float,
    r_out: float,
    height: float,
    *,
    n_seg: int = 64,
    z0: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed, outward-oriented genus-1 annular sleeve collar along +Z."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False, dtype=np.float64)
    c, s = np.cos(angles), np.sin(angles)
    z1 = z0 + height

    v_in_bot = np.column_stack([r_in * c, r_in * s, np.full(n_seg, z0)])
    v_in_top = np.column_stack([r_in * c, r_in * s, np.full(n_seg, z1)])
    v_out_bot = np.column_stack([r_out * c, r_out * s, np.full(n_seg, z0)])
    v_out_top = np.column_stack([r_out * c, r_out * s, np.full(n_seg, z1)])
    verts = np.vstack([v_in_bot, v_in_top, v_out_bot, v_out_top])

    ib, it, ob, ot = 0, n_seg, 2 * n_seg, 3 * n_seg
    faces: List[Tuple[int, int, int]] = []
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        # Outer wall (outward +r)
        faces.append((ob + k, ob + kn, ot + kn))
        faces.append((ob + k, ot + kn, ot + k))
        # Inner bore wall (outward -r, pointing into bore)
        faces.append((ib + k, it + kn, ib + kn))
        faces.append((ib + k, it + k, it + kn))
        # Top annulus (outward +Z)
        faces.append((it + k, ot + k, ot + kn))
        faces.append((it + k, ot + kn, it + kn))
        # Bottom annulus (outward -Z)
        faces.append((ib + k, ob + kn, ob + k))
        faces.append((ib + k, ib + kn, ob + kn))
    return np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int64)


def _make_c_ring_collar(
    r_in: float,
    r_out: float,
    height: float,
    *,
    sweep_deg: float = 270.0,
    n_seg: int = 48,
    z0: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed, outward-oriented genus-0 C-ring collar with a missing azimuthal sector."""
    angles = np.linspace(0.0, np.deg2rad(sweep_deg), n_seg + 1, dtype=np.float64)
    c, s = np.cos(angles), np.sin(angles)
    z1 = z0 + height
    n = n_seg + 1

    v_in_bot = np.column_stack([r_in * c, r_in * s, np.full(n, z0)])
    v_in_top = np.column_stack([r_in * c, r_in * s, np.full(n, z1)])
    v_out_bot = np.column_stack([r_out * c, r_out * s, np.full(n, z0)])
    v_out_top = np.column_stack([r_out * c, r_out * s, np.full(n, z1)])
    verts = np.vstack([v_in_bot, v_in_top, v_out_bot, v_out_top])

    ib, it, ob, ot = 0, n, 2 * n, 3 * n
    faces: List[Tuple[int, int, int]] = []
    for k in range(n_seg):
        kn = k + 1
        faces.append((ob + k, ob + kn, ot + kn))
        faces.append((ob + k, ot + kn, ot + k))
        faces.append((ib + k, it + kn, ib + kn))
        faces.append((ib + k, it + k, it + kn))
        faces.append((it + k, ot + k, ot + kn))
        faces.append((it + k, ot + kn, it + kn))
        faces.append((ib + k, ob + kn, ob + k))
        faces.append((ib + k, ib + kn, ob + kn))
    # Cap start (k = 0, outward -theta)
    faces.append((ib + 0, ob + 0, ot + 0))
    faces.append((ib + 0, ot + 0, it + 0))
    # Cap end (k = n_seg, outward +theta)
    faces.append((ib + n_seg, ot + n_seg, ob + n_seg))
    faces.append((ib + n_seg, it + n_seg, ot + n_seg))
    return np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int64)


def _synthetic_result_from_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    seat: Optional[SleeveSeatSpec] = None,
    inner_d: float = 3.2,
    outer_d: float = 11.6,
    height_mm: float = 8.0,
    offset_mm: float = 3.5,
    bore_gap_mm: float = 0.2,
    spacing_mm: float = 0.23,
    axis_lps: Tuple[float, float, float] = (0.0, 0.0, -1.0),
    platform_lps: Tuple[float, float, float] = (0.0, 0.0, -3.5),
    bottom_center_lps: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    preview_only: bool = False,
    stl_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> GuidePipelineResult:
    """Build a schema-accurate GuidePipelineResult around a synthetic collar mesh."""
    v = np.ascontiguousarray(verts, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    msha = _mesh_sha256(v, f)
    seat_dict = (
        None
        if seat is None
        else {
            "seat_diameter_mm": seat.seat_diameter_mm,
            "channel_diameter_mm": seat.channel_diameter_mm,
            "opening_side": seat.opening_side,
            "shoulder_from_bottom_mm": seat.shoulder_from_bottom_mm,
        }
    )
    gp = {
        "thickness_mm": 3.0,
        "offset_mm": 0.2,
        "spacing_mm": spacing_mm,
        "bore_gap_mm": bore_gap_mm,
        "undercut": "none",
        "n_sleeves": 1,
        "n_windows": 0,
        "seats": [seat_dict],
    }
    body = GuideBodyResult(
        vertices=v,
        faces=f,
        label=STL_RESEARCH_LABEL,
        params=gp,
        grid_shape=(10, 10, 10),
        n_vertices_iso=len(v),
        n_faces_iso=len(f),
        checks={"mesh_sha256": msha},
    )
    gw = GuideWindowResult(body=body, windows=(), seats=(seat,), provenance={})
    top = tuple(float(b - height_mm * a) for b, a in zip(bottom_center_lps, axis_lps))
    md: Dict[str, Any] = {
        "label": STL_RESEARCH_LABEL,
        "status": "ESTIMATED",
        "review_status": "draft",
        "approval_implied": False,
        "requires_doctor_confirmation": True,
        "frame": "CBCT_LPS",
        "units": "mm",
        "mesh_sha256": msha,
        "prepared_digest": "0" * 64,
        "timings_s": {"total": 0.1, "build": 0.05},
        "guide_parameters": gp,
        "sleeves": [
            {
                "sleeve": {
                    "inner_diameter_mm": inner_d,
                    "outer_diameter_mm": outer_d,
                    "height_mm": height_mm,
                    "offset_mm": offset_mm,
                    "lip_height_mm": 0.0,
                },
                "axis_lps": list(axis_lps),
                "platform_lps": list(platform_lps),
                "bottom_center_lps": list(bottom_center_lps),
                "top_center_lps": list(top),
                "reference_point_lps": list(top),
            }
        ],
    }
    if preview_only:
        md["preview_only"] = True
    return GuidePipelineResult(
        guide=gw,
        stl_path=stl_path or Path("guide.stl"),
        metadata_path=metadata_path or Path("metadata.json"),
        metadata=md,
    )


def _build_real_synthetic_guide(
    tmp_path: Path,
    *,
    spacing_mm: float = 0.25,
    seat: Optional[SleeveSeatSpec] = None,
    preview_only: bool = False,
    n_sleeves: int = 1,
) -> GuidePipelineResult:
    """Build a genuine voxel-derived surgical guide mesh via run_guide_pipeline."""
    half_x = 12.0 if n_sleeves > 1 else 5.0
    vertices, faces = make_box((half_x, 4.0, 4.0))
    vertices[:, 2] += 4.0

    close_preset = tmp_path / f"ios_close_{spacing_mm}_{n_sleeves}_{preview_only}.json"
    close_cfg = json.loads(default_ios_close_preset_path().read_text(encoding="utf-8"))
    close_cfg["min_component_faces"] = 0
    close_preset.write_text(json.dumps(close_cfg), encoding="utf-8")

    guide_preset = tmp_path / f"guide_preset_{spacing_mm}_{n_sleeves}_{preview_only}.json"
    g_cfg = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
    g_cfg["values"]["guide.thickness_mm"].update(value=2.5, source="synthetic test")
    g_cfg["values"]["guide.offset_mm"].update(value=max(0.35, spacing_mm), source="synthetic test")
    guide_preset.write_text(json.dumps(g_cfg), encoding="utf-8")

    rim = np.array(
        [
            [-half_x - 3.0, -7.0, 0.0],
            [half_x + 3.0, -7.0, 0.0],
            [half_x + 3.0, 7.0, 0.0],
            [-half_x - 3.0, 7.0, 0.0],
        ]
    )
    sleeve_spec = SleeveSpec(3.0, 11.6, 8.0, 3.5)
    if n_sleeves == 1:
        plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 2.0), (0.0, 0.0, 1.0), "none")
        sleeves = (SleeveInput(plan, sleeve_spec, seat),)
    else:
        plan1 = ImplantPlan("standard", 4.0, 10.0, (-7.0, 0.0, 2.0), (0.0, 0.0, 1.0), "none")
        plan2 = ImplantPlan("standard", 4.0, 10.0, (7.0, 0.0, 2.0), (0.0, 0.0, 1.0), "none")
        sleeves = (SleeveInput(plan1, sleeve_spec, seat), SleeveInput(plan2, sleeve_spec, seat))

    settings = GuidePipelineSettings("upper", 0.0, 0.001, spacing_mm, 1e-6, 1.0)
    out_dir = tmp_path / f"out_{spacing_mm}_{n_sleeves}_{preview_only}_{seat.opening_side if seat else 'plain'}"
    if preview_only:
        prepared = run_guide_pipeline(
            vertices,
            faces,
            footprint_points_lps=rim,
            sleeves=sleeves,
            settings=settings,
            insertion_direction=(0.0, 0.0, 1.0),
            guide_preset_path=guide_preset,
            ios_close_preset_path=close_preset,
            output_dir=out_dir / "build",
            prepare_only=True,
        )
        return export_guide_preview(
            out_dir / "preview",
            prepared,
            label="PREVIEW_TEST",
            offset_source="synthetic preview",
            started=0.0,
        )
    return run_guide_pipeline(
        vertices,
        faces,
        footprint_points_lps=rim,
        sleeves=sleeves,
        settings=settings,
        insertion_direction=(0.0, 0.0, 1.0),
        guide_preset_path=guide_preset,
        ios_close_preset_path=close_preset,
        output_dir=out_dir,
    )


# ---------------------------------------------------------------------------
# 1. Preset Governance, B-1/B-2/B-5/B-7/T-4 & Zero-Echo Loader (T-5)
# ---------------------------------------------------------------------------


def test_default_preset_path_governance_and_spec_construction():
    # B-1: parents[4] resolves to repo config/presets/guide_sleeve_fit_qc_ivn.json
    assert DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET.is_file()
    assert DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET == (
        ROOT / "config" / "presets" / "guide_sleeve_fit_qc_ivn.json"
    )

    raw_json = json.loads(DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET.read_text(encoding="utf-8"))
    # T-4: trimmed knobs must NOT exist in preset JSON
    for dropped in ("min_nominal_ring_mm", "plain_bore_inner_ratio", "export_max_spacing_mm"):
        assert dropped not in raw_json.get("slab", {})
        assert dropped not in raw_json

    preset = load_guide_sleeve_fit_qc_preset()
    assert isinstance(preset, GuideSleeveFitQCPreset)
    assert preset.schema_version == 1
    assert preset.preset_source == "ivn_estimated"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    # B-5: honest clinical semantic in disclaimer_vi
    assert "đường bao vành lip" in preset.disclaimer_vi
    assert "ESTIMATED" in preset.disclaimer_vi
    # B-7: per-profile self-intersection toggles
    assert preset.export_profile.check_self_intersections is True
    assert preset.preview_profile.check_self_intersections is False

    # B-2: min_radial_fit_clearance_mm == 0.0 and real SleeveGeometrySpec builds from BOTH profiles
    for prof_name in ("export", "preview"):
        prof = preset.profile(prof_name)
        assert isinstance(prof, GuideSleeveFitQCProfile)
        assert prof.min_radial_fit_clearance_mm == 0.0
        assert prof.max_radial_fit_clearance_mm >= 0.10
        spec = SleeveGeometrySpec(
            sleeve_id=f"SLV-{prof_name}",
            center_lps=(0.0, 0.0, 3.0),
            axis_lps=(0.0, 0.0, 1.0),
            outer_diameter_mm=6.0,
            inner_diameter_mm=3.2,
            height_mm=4.0,
            radial_fit_clearance_mm=0.10,
            min_radial_fit_clearance_mm=prof.min_radial_fit_clearance_mm,
            max_radial_fit_clearance_mm=prof.max_radial_fit_clearance_mm,
            min_surrounding_wall_mm=prof.min_surrounding_wall_mm,
            max_axis_tilt_deg=prof.max_axis_tilt_deg,
            max_axial_offset_mm=prof.max_axial_offset_mm,
        )
        spec.validate()


def _valid_preset_dict() -> Dict[str, Any]:
    return json.loads(DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case_name",
    [
        "duplicate_key",
        "nan_value",
        "inf_value",
        "extra_top_key",
        "missing_slab_key",
        "trimmed_slab_knob",
        "bool_for_float",
        "negative_min_clearance",
        "inverted_clearance",
        "invalid_preset_id",
        "invalid_preset_source",
        "tampered_frame",
        "tampered_tier",
        "tampered_review_mode",
        "requires_doc_false",
        "f06_hu_disclaimer",
        "f06_d2_disclaimer",
        "phi_email_disclaimer",
        "control_char_disclaimer",
        "bidi_char_disclaimer",
        "oversized_file",
        "symlink_file",
    ],
)
def test_preset_loader_rejects_corrupt_adversarial_with_zero_echo(tmp_path: Path, case_name: str):
    canary = "SECRET_CANARY_99812"
    target = tmp_path / f"preset_{canary}_{case_name}.json"
    cfg = _valid_preset_dict()

    if case_name == "duplicate_key":
        target.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    elif case_name == "nan_value":
        raw = json.dumps(cfg).replace("0.45", "NaN", 1)
        target.write_text(raw, encoding="utf-8")
    elif case_name == "inf_value":
        raw = json.dumps(cfg).replace("0.45", "Infinity", 1)
        target.write_text(raw, encoding="utf-8")
    elif case_name == "extra_top_key":
        cfg[f"extra_{canary}"] = 1
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "missing_slab_key":
        del cfg["slab"]["min_eval_slab_height_mm"]
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "trimmed_slab_knob":
        cfg["slab"]["export_max_spacing_mm"] = 0.25
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "bool_for_float":
        cfg["profiles"]["export"]["min_surrounding_wall_mm"] = True
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "negative_min_clearance":
        cfg["profiles"]["export"]["min_radial_fit_clearance_mm"] = -0.15
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "inverted_clearance":
        cfg["profiles"]["export"]["min_radial_fit_clearance_mm"] = 0.5
        cfg["profiles"]["export"]["max_radial_fit_clearance_mm"] = 0.2
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "invalid_preset_id":
        cfg["preset_id"] = f"bad/{canary}"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "invalid_preset_source":
        cfg["preset_source"] = f"approved_{canary}"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "tampered_frame":
        cfg["frame"] = f"RAS_{canary}"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "tampered_tier":
        cfg["evidence_tier"] = f"CLINICAL_{canary}"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "tampered_review_mode":
        cfg["review_mode"] = "approved"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "requires_doc_false":
        cfg["requires_doctor_confirmation"] = False
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "f06_hu_disclaimer":
        cfg["disclaimer_vi"] = f"ESTIMATED {canary} 850 HU"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "f06_d2_disclaimer":
        cfg["disclaimer_vi"] = f"ESTIMATED {canary} bone D2"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "phi_email_disclaimer":
        cfg["disclaimer_vi"] = f"ESTIMATED {canary} doc@clinic.example"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "control_char_disclaimer":
        cfg["disclaimer_vi"] = f"ESTIMATED {canary}\x07"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "bidi_char_disclaimer":
        cfg["disclaimer_vi"] = f"ESTIMATED {canary}\u202e"
        target.write_text(json.dumps(cfg), encoding="utf-8")
    elif case_name == "oversized_file":
        target.write_text(" " * 70000 + json.dumps(cfg), encoding="utf-8")
    elif case_name == "symlink_file":
        real_p = tmp_path / "real_preset.json"
        real_p.write_text(json.dumps(cfg), encoding="utf-8")
        os.symlink(real_p, target)

    with pytest.raises(GuideSleeveQCError) as exc_info:
        load_guide_sleeve_fit_qc_preset(target)
    msg = str(exc_info.value)
    assert canary not in msg
    assert all(canary not in str(arg) for arg in exc_info.value.args)


# ---------------------------------------------------------------------------
# 2. Real Built Guide Mesh Parity, Seat/Sleeve Cross-Checks & Multi-Sleeve SI
# ---------------------------------------------------------------------------


def test_real_built_stepped_and_plain_guides_end_to_end_pass(tmp_path: Path):
    # (a) Coronal stepped seat at export resolution
    seat_cor = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    res_exp = _build_real_synthetic_guide(tmp_path, spacing_mm=0.25, seat=seat_cor, preview_only=False)
    assert not hasattr(res_exp.guide, "sleeves")  # B-3: result.guide.sleeves does NOT exist!
    bundle_exp = evaluate_guide_result_sleeve_qc(res_exp, case_tag="step7_exp_cor")
    assert bundle_exp["profile"] == "export"
    assert bundle_exp["self_intersection_scope"] == "mesh_once"
    assert bundle_exp["fit_reference_semantic"] == "cad_lip_envelope_estimated"
    qc_exp = bundle_exp["qc_items"][0]
    assert qc_exp.self_intersections_checked is True
    assert qc_exp.sleeve_spec.outer_diameter_mm == pytest.approx(6.0, abs=1e-12)
    assert qc_exp.sleeve_spec.inner_diameter_mm == pytest.approx(3.2, abs=1e-12)
    assert qc_exp.measured_axis_tilt_deg is not None and qc_exp.measured_axis_tilt_deg < 1e-9
    assert qc_exp.measured_axial_offset_error_mm is not None and qc_exp.measured_axial_offset_error_mm < 1e-9
    assert qc_exp.measured_lateral_offset_mm is not None and qc_exp.measured_lateral_offset_mm < 1e-9
    assert qc_exp.azimuthal_enclosure_deg == pytest.approx(360.0)
    assert bundle_exp["diagnostics"]["overall_status"] == "PASS"

    # (b) Coronal stepped seat with preview_only=True at 0.38 mm
    res_prev = _build_real_synthetic_guide(tmp_path, spacing_mm=0.38, seat=seat_cor, preview_only=True)
    bundle_prev = evaluate_guide_result_sleeve_qc(res_prev, case_tag="step7_prev_cor")
    assert bundle_prev["profile"] == "preview"
    assert bundle_prev["self_intersection_scope"] == "disabled"
    assert bundle_prev["qc_items"][0].self_intersections_checked is False
    assert bundle_prev["diagnostics"]["overall_status"] == "PASS"

    # (c) T-4: profile is strictly selected from preview_only (NOT spacing_mm)
    md_exp_coarse = copy.deepcopy(res_prev.metadata)
    md_exp_coarse["preview_only"] = False
    res_exp_coarse = GuidePipelineResult(res_prev.guide, res_prev.stl_path, res_prev.metadata_path, md_exp_coarse)
    bundle_exp_coarse = evaluate_guide_result_sleeve_qc(res_exp_coarse, case_tag="step7_t4_profile")
    assert bundle_exp_coarse["profile"] == "export"
    assert bundle_exp_coarse["qc_items"][0].self_intersections_checked is True

    # (d) Apical stepped seat
    seat_ap = SleeveSeatSpec(6.2, 3.2, "apical", 5.0)
    res_ap = _build_real_synthetic_guide(tmp_path, spacing_mm=0.25, seat=seat_ap, preview_only=False)
    bundle_ap = evaluate_guide_result_sleeve_qc(res_ap, case_tag="step7_exp_ap")
    assert bundle_ap["diagnostics"]["overall_status"] == "PASS"
    assert bundle_ap["qc_items"][0].measured_axial_offset_error_mm < 1e-9

    # (e) Plain unstepped bore (seat=None) -> inner_ref = 0.5 * outer_ref (T-4)
    res_plain = _build_real_synthetic_guide(tmp_path, spacing_mm=0.25, seat=None, preview_only=False)
    bundle_plain = evaluate_guide_result_sleeve_qc(res_plain, case_tag="step7_exp_plain")
    qc_plain = bundle_plain["qc_items"][0]
    assert qc_plain.sleeve_spec.outer_diameter_mm == pytest.approx(3.0, abs=1e-12)
    assert qc_plain.sleeve_spec.inner_diameter_mm == pytest.approx(1.5, abs=1e-12)
    assert bundle_plain["diagnostics"]["overall_status"] == "PASS"


def test_multi_sleeve_mesh_once_self_intersection_scope(tmp_path: Path):
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    res_two = _build_real_synthetic_guide(
        tmp_path, spacing_mm=0.30, seat=seat, preview_only=False, n_sleeves=2
    )
    bundle = evaluate_guide_result_sleeve_qc(res_two, case_tag="step7_multi_exp")
    assert len(bundle["qc_items"]) == 2
    assert bundle["self_intersection_scope"] == "mesh_once"
    assert bundle["qc_items"][0].self_intersections_checked is True
    assert bundle["qc_items"][1].self_intersections_checked is False
    assert bundle["diagnostics"]["overall_status"] == "PASS"

    md_prev = copy.deepcopy(res_two.metadata)
    md_prev["preview_only"] = True
    res_two_prev = GuidePipelineResult(res_two.guide, res_two.stl_path, res_two.metadata_path, md_prev)
    bundle_prev = evaluate_guide_result_sleeve_qc(res_two_prev, case_tag="step7_multi_prev")
    assert bundle_prev["self_intersection_scope"] == "disabled"
    assert bundle_prev["qc_items"][0].self_intersections_checked is False
    assert bundle_prev["qc_items"][1].self_intersections_checked is False


def test_seat_sleeve_and_metadata_cross_checks_fail_closed():
    v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    base = _synthetic_result_from_mesh(v, f, seat=seat)
    assert evaluate_guide_result_sleeve_qc(base)["diagnostics"]["overall_status"] == "PASS"

    # Missing spacing_mm -> fail closed (T-4)
    md = copy.deepcopy(base.metadata)
    del md["guide_parameters"]["spacing_mm"]
    with pytest.raises(GuideSleeveQCError):
        evaluate_guide_result_sleeve_qc(GuidePipelineResult(base.guide, base.stl_path, base.metadata_path, md))

    # Missing bore_gap_mm -> fail closed (B-3/B-4)
    md = copy.deepcopy(base.metadata)
    del md["guide_parameters"]["bore_gap_mm"]
    with pytest.raises(GuideSleeveQCError):
        evaluate_guide_result_sleeve_qc(GuidePipelineResult(base.guide, base.stl_path, base.metadata_path, md))

    # Mismatched seat_diameter_mm between guide.seats and metadata["guide_parameters"]["seats"] (B-4)
    md = copy.deepcopy(base.metadata)
    md["guide_parameters"]["seats"][0]["seat_diameter_mm"] = 6.5
    with pytest.raises(GuideSleeveQCError):
        evaluate_guide_result_sleeve_qc(GuidePipelineResult(base.guide, base.stl_path, base.metadata_path, md))

    # Mismatched None vs SleeveSeatSpec (B-4)
    md = copy.deepcopy(base.metadata)
    md["guide_parameters"]["seats"][0] = None
    with pytest.raises(GuideSleeveQCError):
        evaluate_guide_result_sleeve_qc(GuidePipelineResult(base.guide, base.stl_path, base.metadata_path, md))

    # Mismatched n_sleeves vs len(seats) (B-4)
    md = copy.deepcopy(base.metadata)
    md["guide_parameters"]["n_sleeves"] = 2
    with pytest.raises(GuideSleeveQCError):
        evaluate_guide_result_sleeve_qc(GuidePipelineResult(base.guide, base.stl_path, base.metadata_path, md))


# ---------------------------------------------------------------------------
# 3. Defect Detection (FAIL with Canonical Reasons) & Status Formatting
# ---------------------------------------------------------------------------


def test_defective_meshes_fail_closed_with_canonical_reasons():
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)

    # Constricted bore (r_in = 2.90 < r_outer = 3.00 -> clearance = -0.10 < 0.0)
    v, f = _make_annular_collar(r_in=2.90, r_out=5.80, height=8.0)
    b = evaluate_guide_result_sleeve_qc(_synthetic_result_from_mesh(v, f, seat=seat))
    assert b["diagnostics"]["overall_status"] == "FAIL"
    assert "BORE_INTERFERENCE" in b["diagnostics"]["failure_reasons"]

    # Oversized bore (r_in = 3.70 -> clearance = 0.70 > 0.45)
    v, f = _make_annular_collar(r_in=3.70, r_out=6.50, height=8.0)
    b = evaluate_guide_result_sleeve_qc(_synthetic_result_from_mesh(v, f, seat=seat))
    assert b["diagnostics"]["overall_status"] == "FAIL"
    assert "BORE_OVERSIZED_CLEARANCE" in b["diagnostics"]["failure_reasons"]

    # Breached collar (C-ring 270 deg < 360 deg)
    v, f = _make_c_ring_collar(r_in=3.10, r_out=5.80, height=8.0, sweep_deg=270.0)
    b = evaluate_guide_result_sleeve_qc(_synthetic_result_from_mesh(v, f, seat=seat))
    assert b["diagnostics"]["overall_status"] == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in b["diagnostics"]["failure_reasons"]

    # Thin surrounding collar wall (wall = 3.90 - 3.10 = 0.80 < 1.50)
    v, f = _make_annular_collar(r_in=3.10, r_out=3.90, height=8.0)
    b = evaluate_guide_result_sleeve_qc(_synthetic_result_from_mesh(v, f, seat=seat))
    assert b["diagnostics"]["overall_status"] == "FAIL"
    assert "SURROUNDING_WALL_THIN" in b["diagnostics"]["failure_reasons"]

    # Shifted platform (axial offset error = 2.0 mm > 0.5 mm)
    v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
    b = evaluate_guide_result_sleeve_qc(
        _synthetic_result_from_mesh(v, f, seat=seat, platform_lps=(0.0, 0.0, -5.5))
    )
    assert b["diagnostics"]["overall_status"] == "FAIL"
    assert "AXIAL_OFFSET_EXCEEDED" in b["diagnostics"]["failure_reasons"]

    # Open boundary mesh (dropped face -> MESH_TOPOLOGY_INVALID)
    v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
    b = evaluate_guide_result_sleeve_qc(_synthetic_result_from_mesh(v, f[:-1], seat=seat))
    assert b["diagnostics"]["overall_status"] == "FAIL"
    assert b["diagnostics"]["failure_reasons"] == ["MESH_TOPOLOGY_INVALID"]

    # Axis tilt exceeded (verified directly through SleeveGeometrySpec + diagnostics + formatter)
    preset = load_guide_sleeve_fit_qc_preset()
    prof = preset.export_profile
    spec = SleeveGeometrySpec(
        sleeve_id="SLV-1",
        center_lps=(0.0, 0.0, 3.5),
        axis_lps=(0.0, 0.0, 1.0),
        outer_diameter_mm=6.0,
        inner_diameter_mm=3.2,
        height_mm=4.0,
        radial_fit_clearance_mm=0.10,
        min_radial_fit_clearance_mm=prof.min_radial_fit_clearance_mm,
        max_radial_fit_clearance_mm=prof.max_radial_fit_clearance_mm,
        min_surrounding_wall_mm=prof.min_surrounding_wall_mm,
        max_axis_tilt_deg=prof.max_axis_tilt_deg,
        max_axial_offset_mm=prof.max_axial_offset_mm,
    )
    rad = np.deg2rad(6.0)
    tilted_axis = (float(np.sin(rad)), 0.0, -float(np.cos(rad)))
    qc_tilt = evaluate_guide_sleeve_bore_fit_qc(
        v, f, spec, planned_implant_axis_lps=tilted_axis, check_self_intersections=False
    )
    assert qc_tilt.status == "FAIL"
    assert "AXIS_TILT_EXCEEDED" in qc_tilt.failure_reasons
    diag_tilt = sleeve_bore_fit_diagnostics(qc_tilt, case_tag="step7_tilt")
    txt_tilt = format_guide_sleeve_qc_status(
        {
            "diagnostics": diag_tilt,
            "profile": "export",
            "preset_source": preset.preset_source,
            "disclaimer_vi": preset.disclaimer_vi,
        }
    )
    assert "AXIS_TILT_EXCEEDED" in txt_tilt
    assert "đường bao vành lip" in txt_tilt
    assert "ESTIMATED" in txt_tilt


def test_format_guide_sleeve_qc_status_semantics_and_zero_echo():
    v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    b_pass = evaluate_guide_result_sleeve_qc(_synthetic_result_from_mesh(v, f, seat=seat))
    txt = format_guide_sleeve_qc_status(b_pass)
    assert "độ khít hốc so với thiết kế CAD (đường bao vành lip)" in txt
    assert "[BẢN XUẤT]: PASS" in txt
    assert "ESTIMATED" in txt
    assert "draft_ai" in txt
    assert "cần bác sĩ xác nhận" in txt
    assert "KHÔNG khẳng định độ khít thân sleeve kim loại thực tế" in txt

    # Fail-closed static zero-echo UNKNOWN
    unk = format_guide_sleeve_qc_status(None, error_code="SECRET_ERR_4412")
    assert "UNKNOWN (QC_UNAVAILABLE)" in unk
    assert "SECRET_ERR_4412" not in unk
    assert "đường bao vành lip" in unk

    bad_bundle = dict(b_pass)
    bad_bundle["disclaimer_vi"] = "SECRET_LEAK_8812 900 HU"
    unk2 = format_guide_sleeve_qc_status(bad_bundle)
    assert "UNKNOWN (QC_UNAVAILABLE)" in unk2
    assert "SECRET_LEAK_8812" not in unk2


# ---------------------------------------------------------------------------
# 4. GuideExportPanel Thread Safety, Sync Static Note, Stale/Reset & Bare Safety
# ---------------------------------------------------------------------------


def _make_mock_panel_harness(monkeypatch, tmp_path: Path, *, with_qc_label: bool = True):
    from ImplantVNLib.logic import guide_export_step as ges
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui import guide_export_panel as gep

    session = ShellSession(workflow_mode="demo")
    bundle = NS(
        is_real=True,
        case_id="synthetic-lower",
        case_key="real_lower",
        data_kind="REAL_ANONYMIZED_CBCT",
        site_fdi=46,
        pathway="mandible",
        volume_data=np.zeros((5, 5, 5)),
        volume_affine_lps=np.eye(4),
        masks={},
        fdi_suggestion={"suggested_fdi": 46},
    )
    session.load_demo_bundle(bundle)
    session.select_step(7)
    pose = EditPose((0.0, 0.0, -3.5), (0.0, 0.0, -1.0), 4.0, 10.0)
    session.draft_implant_pose = pose
    session.export_draft_report = lambda folder: _write_stub_pdf(folder)

    matrix = np.eye(4)
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(matrix[i, j]))))
    monkeypatch.setitem(sys.modules, "qt", NS())

    model = Mock()
    model.GetID.return_value = "IOS"
    model.GetPolyData.return_value.GetMTime.return_value = 1
    model.GetParentTransformNode.return_value.GetMatrixTransformToWorld.return_value = True

    panel = object.__new__(gep.GuideExportPanel)
    panel.session = session
    panel.step = ges.register_guide_export_step(session)
    panel.pose_provider = session.current_real_pose
    panel.ios_provider = lambda: model
    panel.output_dir_provider = lambda: str(tmp_path)
    panel.actor_provider = lambda: "BS. Minh"
    panel._executor = ThreadPoolExecutor(max_workers=1)
    panel._preview_future = panel._preview_inputs = panel._preview_plan = panel._preview_dir = None
    panel.preview_node = panel.last_preview = None
    panel._package_job = panel._package_plan = None
    panel._preview_timer = Mock()
    panel._package_timer = Mock()
    panel.preview_button = Mock()
    panel.export_button = Mock()
    panel.status = Mock()
    panel._place = Mock()
    panel.ios = panel.rim = panel.implant_axis = panel.window = NS(currentNode=lambda: None)
    panel._registered_mesh = lambda: (np.zeros((3, 3)), np.zeros((1, 3), dtype=int))
    panel._opt = lambda _key, default: default
    if with_qc_label:
        panel.sleeve_fit_qc_status = Mock()
    panel.refresh()
    return gep, panel, session


def _write_stub_pdf(folder: Path) -> Path:
    pdf = folder / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF")
    return pdf


def _write_valid_package_artifacts(out_dir: Path, result: GuidePipelineResult) -> GuidePipelineResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    stl_p = out_dir / "guide.stl"
    md_p = out_dir / "metadata.json"
    n_tri = len(result.guide.body.faces)
    header = (STL_RESEARCH_LABEL + " | ESTIMATED").encode("ascii").ljust(80)
    stl_p.write_bytes(header + struct.pack("<I", n_tri) + bytes(50 * n_tri))
    md = dict(result.metadata)
    md["insertion"] = {"passed": True}
    md["guide_curve"] = {"source": "explicit"}
    md["triangles_written"] = n_tri
    md_p.write_text(json.dumps(md, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return GuidePipelineResult(result.guide, stl_p, md_p, md)


def test_panel_preview_and_package_worker_thread_safety_and_rg_readonly(monkeypatch, tmp_path: Path):
    from ImplantVNLib.logic import prosthetic_step

    gep, panel, session = _make_mock_panel_harness(monkeypatch, tmp_path)
    try:
        rg: ReviewGraph = session.gate.graph
        rg_states_before = {k: (a.version, a.state) for k, a in rg.a.items()}
        rg_log_before = list(rg.log)

        v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
        seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
        main_tid = threading.get_ident()
        eval_calls: List[Tuple[int, Any]] = []
        diag_calls: List[Tuple[int, Any]] = []

        orig_eval = gep.evaluate_guide_result_sleeve_qc
        orig_diag = gep.sleeve_bore_fit_diagnostics

        def spy_eval(*args, **kwargs):
            eval_calls.append((threading.get_ident(), kwargs.get("review_graph")))
            return orig_eval(*args, **kwargs)

        def spy_diag(*args, **kwargs):
            diag_calls.append((threading.get_ident(), kwargs.get("review_graph")))
            return orig_diag(*args, **kwargs)

        monkeypatch.setattr(gep, "evaluate_guide_result_sleeve_qc", spy_eval)
        monkeypatch.setattr(gep, "sleeve_bore_fit_diagnostics", spy_diag)
        monkeypatch.setattr(prosthetic_step, "publish_mesh", lambda *a, **kw: Mock())

        # 1) Preview path (_on_preview -> _run_preview_with_qc -> _finish_preview)
        prev_res = _synthetic_result_from_mesh(v, f, seat=seat, spacing_mm=0.38, preview_only=True)
        prev_md_before = copy.deepcopy(prev_res.metadata)
        panel._run_preview = lambda *_a, **_kw: prev_res
        panel._on_preview()
        assert panel._preview_future is not None
        panel._preview_future.result(timeout=10)
        panel._finish_preview()

        assert len(eval_calls) == 1
        assert eval_calls[0][0] != main_tid  # ran on background worker thread!
        assert eval_calls[0][1] is None  # B-6: NEVER pass ReviewGraph into worker!
        assert len(diag_calls) == 1
        assert diag_calls[0][0] == main_tid  # B-6: diagnostics with live RG ran on UI thread!
        assert diag_calls[0][1] is rg

        assert panel.last_sleeve_fit_qc is not None and len(panel.last_sleeve_fit_qc) == 1
        assert panel.last_sleeve_fit_diagnostics["overall_status"] == "PASS"
        assert panel.last_sleeve_fit_diagnostics["review_graph_checked"] is True
        assert panel.sleeve_fit_qc_error is None
        assert prev_res.metadata == prev_md_before  # B-10: metadata untouched!
        last_prev_text = panel.sleeve_fit_qc_status.setText.call_args.args[0]
        assert "[XEM TRƯỚC NHÁP]: PASS" in last_prev_text
        assert "đường bao vành lip" in last_prev_text

        # 2) Package path (start_package -> _run_package_with_qc -> _finish_package)
        pkg_res_holder: List[GuidePipelineResult] = []
        pkg_md_before: List[Dict[str, Any]] = []

        def fake_run_from_pose(_snap, _plan, _mesh, out_dir, *_a, **_kw):
            base = _synthetic_result_from_mesh(v, f, seat=seat, spacing_mm=0.23, preview_only=False)
            built = _write_valid_package_artifacts(out_dir, base)
            pkg_res_holder.append(built)
            pkg_md_before.append(copy.deepcopy(built.metadata))
            return built

        panel._run_from_pose = fake_run_from_pose
        panel.start_package("BS. Minh")
        assert panel._package_job is not None
        panel._package_job[0].result(timeout=10)
        panel._finish_package()

        assert len(eval_calls) == 2
        assert eval_calls[1][0] != main_tid
        assert eval_calls[1][1] is None
        assert len(diag_calls) == 2
        assert diag_calls[1][0] == main_tid
        assert diag_calls[1][1] is rg
        assert panel.last_sleeve_fit_diagnostics["overall_status"] == "PASS"
        assert panel.last_sleeve_fit_diagnostics["review_graph_checked"] is True
        assert pkg_res_holder[0].metadata == pkg_md_before[0]
        last_pkg_text = panel.sleeve_fit_qc_status.setText.call_args.args[0]
        assert "[BẢN XUẤT]: PASS" in last_pkg_text

        # Zero ReviewGraph mutation across both paths
        assert {k: (a.version, a.state) for k, a in rg.a.items()} == rg_states_before
        assert list(rg.log) == rg_log_before
    finally:
        panel._executor.shutdown(wait=True)


def test_panel_sync_exports_show_static_note_and_clear_stale_qc(monkeypatch, tmp_path: Path):
    gep, panel, session = _make_mock_panel_harness(monkeypatch, tmp_path)
    try:
        spy_eval = Mock(side_effect=AssertionError("sync export must NOT run QC on UI thread"))
        monkeypatch.setattr(gep, "evaluate_guide_result_sleeve_qc", spy_eval)

        # (a) Synchronous _export_from_pose
        panel.last_sleeve_fit_qc = ("stale",)
        panel.last_sleeve_fit_diagnostics = {"overall_status": "PASS"}
        panel.sleeve_fit_qc_error = "QC_UNAVAILABLE"
        panel._run_from_pose = Mock(
            return_value=NS(
                metadata={"timings_s": {"total": 0.5}, "guide_parameters": {"thickness_mm": 3.0}},
                stl_path=tmp_path / "research.stl",
            )
        )
        panel._export_from_pose(session.demo_bundle, actor="BS. Minh")
        spy_eval.assert_not_called()
        assert panel.last_sleeve_fit_qc is None
        assert panel.last_sleeve_fit_diagnostics is None
        assert panel.sleeve_fit_qc_error is None
        panel.sleeve_fit_qc_status.setText.assert_called_with("QC khít sleeve: chạy ở Xem trước/Gói")

        # (b) Synchronous manual _on_export
        panel.last_sleeve_fit_qc = ("stale_manual",)
        panel.last_sleeve_fit_diagnostics = {"overall_status": "PASS"}
        panel._auto_mode = lambda: False
        panel._using_suggestion = lambda: False
        panel.opening_side = NS(currentIndex=1)
        panel.fields = {
            "channel": (NS(text="3.2"), "ch"),
            "outer": (NS(text="11.6"), "out"),
            "height": (NS(text="8.0"), "h"),
            "offset": (NS(text="3.5"), "off"),
            "seat": (NS(text="6.2"), "seat"),
            "shoulder": (NS(text="3.0"), "sh"),
            "undercut": (NS(text="0.5"), "u"),
            "eps": (NS(text="0.001"), "e"),
            "spacing": (NS(text="0.23"), "s"),
        }
        ios_node = Mock()
        ios_node.GetID.return_value = "IOS_MAN"
        ios_node.GetMTime.return_value = 1
        ios_node.GetPolyData.return_value.GetMTime.return_value = 1
        ios_node.GetParentTransformNode.return_value = None
        rim_node = Mock()
        rim_node.GetID.return_value = "RIM_MAN"
        rim_node.GetMTime.return_value = 1
        rim_node.GetNumberOfControlPoints.return_value = 0
        rim_node.GetParentTransformNode.return_value = None
        panel.ios = NS(currentNode=lambda: ios_node)
        panel.rim = NS(currentNode=lambda: rim_node)
        monkeypatch.setattr(gep, "mesh_from_model_node", lambda _n: (np.zeros((3, 3)), np.zeros((1, 3), dtype=int)))
        monkeypatch.setattr(gep, "points_from_markups_node", lambda _n, **_kw: np.zeros((4, 3)))
        panel._options = lambda: NS(postprocess=lambda *_a, **_kw: {})
        panel.step.export = Mock(
            return_value=NS(
                metadata={"timings_s": {"total": 0.4}},
                stl_path=tmp_path / "manual.stl",
            )
        )
        panel._on_export()
        spy_eval.assert_not_called()
        assert panel.last_sleeve_fit_qc is None
        assert panel.last_sleeve_fit_diagnostics is None
        assert panel.sleeve_fit_qc_error is None
        panel.sleeve_fit_qc_status.setText.assert_called_with("QC khít sleeve: chạy ở Xem trước/Gói")
    finally:
        panel._executor.shutdown(wait=True)


def test_panel_stale_revision_clear_scene_corrupt_preset_zero_echo_and_bare_instance(
    monkeypatch, tmp_path: Path
):
    from ImplantVNLib.logic import prosthetic_step
    from ImplantVNLib.logic.implant_edit import EditPose

    gep, panel, session = _make_mock_panel_harness(monkeypatch, tmp_path)
    try:
        rg: ReviewGraph = session.gate.graph
        rg_states_before = {k: (a.version, a.state) for k, a in rg.a.items()}
        rg_log_before = list(rg.log)
        monkeypatch.setattr(prosthetic_step, "publish_mesh", lambda *a, **kw: Mock())

        # 1) Corrupted preset with secret canary -> QC_UNAVAILABLE, zero echo, zero RG mutation
        canary = "SECRET_CANARY_PRESET_5521"
        bad_preset = tmp_path / f"corrupt_{canary}.json"
        bad_preset.write_text('{"bad": NaN}', encoding="utf-8")
        panel._sleeve_fit_qc_preset_path = bad_preset

        v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
        seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
        prev_res = _synthetic_result_from_mesh(v, f, seat=seat, spacing_mm=0.38, preview_only=True)
        panel._run_preview = lambda *_a, **_kw: prev_res
        panel._on_preview()
        panel._preview_future.result(timeout=10)
        panel._finish_preview()

        assert panel.last_sleeve_fit_qc is None
        assert panel.last_sleeve_fit_diagnostics is None
        assert panel.sleeve_fit_qc_error == "QC_UNAVAILABLE"
        txt = panel.sleeve_fit_qc_status.setText.call_args.args[0]
        assert "UNKNOWN (QC_UNAVAILABLE)" in txt
        assert canary not in txt
        assert {k: (a.version, a.state) for k, a in rg.a.items()} == rg_states_before
        assert list(rg.log) == rg_log_before

        # 2) Stale revision discards late worker QC
        panel._sleeve_fit_qc_preset_path = None
        started_ev = threading.Event()
        gate_ev = threading.Event()

        def slow_preview(*_a, **_kw):
            started_ev.set()
            gate_ev.wait(5)
            return prev_res

        panel._run_preview = slow_preview
        panel._on_preview()
        fut = panel._preview_future
        assert fut is not None
        assert started_ev.wait(5)
        session.draft_implant_pose = EditPose((2.0, 0.0, -3.5), (0.0, 0.0, -1.0), 4.0, 10.0)
        panel.refresh()
        gate_ev.set()
        fut.result(timeout=10)
        panel._finish_preview()
        assert panel.last_sleeve_fit_qc is None
        assert panel.last_sleeve_fit_diagnostics is None

        # 3) clear_scene resets all QC state
        panel.last_sleeve_fit_qc = ("dummy",)
        panel.last_sleeve_fit_diagnostics = {"overall_status": "PASS"}
        panel.sleeve_fit_qc_error = "QC_UNAVAILABLE"
        panel.drill_box = NS(collapsed=False)
        panel._watched = ()
        panel._observers = []
        panel.clear_scene()
        assert panel.last_sleeve_fit_qc is None
        assert panel.last_sleeve_fit_diagnostics is None
        assert panel.sleeve_fit_qc_error is None
        panel.sleeve_fit_qc_status.setText.assert_called_with("")

        # 4) Bare-instance safety (object.__new__) + bare result in _finish_preview
        bare = object.__new__(gep.GuideExportPanel)
        assert bare.last_sleeve_fit_qc is None
        assert bare.last_sleeve_fit_diagnostics is None
        assert bare.sleeve_fit_qc_error is None
        assert bare._sleeve_fit_qc_preset_path is None
        called_args: List[tuple] = []
        bare._run_preview = lambda *a: (called_args.append(a), NS(guide=NS(body=NS(vertices=[], faces=[]))))[1]
        res_out, qc_out = bare._run_preview_with_qc("b", "p", "m", "d", 0.5, 0.05)
        assert len(called_args) == 1
        assert qc_out == ("QC_UNAVAILABLE", None)
        assert res_out is not None
        # _finish_preview accepting bare result without sleeve_fit_qc_status widget
        _, bare_panel, _ = _make_mock_panel_harness(monkeypatch, tmp_path, with_qc_label=False)
        try:
            bare_panel._preview_inputs = bare_panel._preview_key()
            bare_fut = Future()
            bare_fut.set_result(prev_res)
            bare_panel._preview_future = bare_fut
            bare_panel._finish_preview()
            assert bare_panel.last_preview is prev_res
            assert bare_panel.last_sleeve_fit_qc is None
        finally:
            bare_panel._executor.shutdown(wait=True)
    finally:
        panel._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 5. Python 3.9 AST, Standalone Load & Panel AST Invariants (B-9)
# ---------------------------------------------------------------------------


def test_py39_ast_standalone_load_and_panel_invariants():
    logic_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_sleeve_qc_step.py"
    panel_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "guide_export_panel.py"
    test_path = Path(__file__).resolve()

    for p in (logic_path, panel_path, test_path):
        src = p.read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src
        ast.parse(src, filename=str(p), feature_version=(3, 9))

    # guide_sleeve_qc_step.py: zero relative imports, zero pydicom, full __all__, standalone loadable
    logic_tree = ast.parse(logic_path.read_text(encoding="utf-8"), feature_version=(3, 9))
    for node in ast.walk(logic_tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Relative import forbidden in guide_sleeve_qc_step.py: {node.module}"
            assert not (node.module or "").startswith("pydicom")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pydicom")

    spec = importlib.util.spec_from_file_location("guide_sleeve_qc_step_ast_probe", logic_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for pub_name in (
        "DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET",
        "GuideSleeveFitQCProfile",
        "GuideSleeveFitQCPreset",
        "GuideSleeveQCError",
        "evaluate_guide_result_sleeve_qc",
        "format_guide_sleeve_qc_status",
        "load_guide_sleeve_fit_qc_preset",
        "sleeve_bore_fit_diagnostics",
    ):
        assert pub_name in mod.__all__
        assert hasattr(mod, pub_name)

    # guide_export_panel.py: first def __init__ is GuideExportPanel.__init__, all json.dumps pass allow_nan=False
    panel_src = panel_path.read_text(encoding="utf-8")
    panel_tree = ast.parse(panel_src, feature_version=(3, 9))
    first_init = next(
        n for n in ast.walk(panel_tree) if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    init_seg = ast.get_source_segment(panel_src, first_init) or ""
    assert "self.advanced.collapsed = True" in init_seg

    for node in ast.walk(panel_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dumps":
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "json":
                kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                assert "allow_nan" in kw
                assert isinstance(kw["allow_nan"], ast.Constant) and kw["allow_nan"].value is False

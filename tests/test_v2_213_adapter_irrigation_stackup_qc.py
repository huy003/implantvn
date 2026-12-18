"""Wave 26 Slice 8 (#213 ADAPTER-IRRIGATION-STACKUP-QC): Pure-Python chairside adapter,
hardened zero-echo preset loader & clinical-honesty status formatter for V2-152
surgical guide irrigation vent & guided-drill axial stack-up QC.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames, guide, guide_body, guide_pipeline as gp, guide_window  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.irrigation_drill_stackup_qc import (  # noqa: E402
    DrillStackupToleranceSpec,
    IrrigationDrillStackupQC,
    IrrigationStackupThresholds,
)
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import irrigation_drill_stackup_step as irr_step  # noqa: E402
from ImplantVNLib.logic import real_sample, reg_step  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _valid_preset_dict() -> dict:
    return json.loads(
        irr_step.DEFAULT_IRRIGATION_DRILL_STACKUP_QC_PRESET.read_text(encoding="utf-8")
    )


def _assert_clean_status(status_txt: str, *, expected_lines: int = 3) -> list[str]:
    assert "/" not in status_txt
    assert "\\" not in status_txt
    assert "\u00b5" not in status_txt
    assert "\u03bc" not in status_txt
    assert "calibrated" not in status_txt.lower()
    lines = status_txt.splitlines()
    assert len(lines) == expected_lines
    for line in lines:
        validate_clean_identifier(
            line,
            field_name="status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    return lines


def _se3_transforms_8() -> list:
    out = []
    rng = np.random.default_rng(2026213)
    for _ in range(8):
        rot = Rotation.random(random_state=int(rng.integers(1, 10**7))).as_matrix()
        t_dir = rng.normal(size=3)
        t_dir = t_dir / np.linalg.norm(t_dir)
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = rot
        tf[:3, 3] = t_dir * 1000.0
        frames.assert_rigid(tf)
        out.append(tf)
    return out


def _make_guide_result(
    *,
    platform_lps=(0.0, 0.0, 0.0),
    axis_lps=(0.0, 0.0, -1.0),
    inner_d=3.0,
    outer_d=11.6,
    height_mm=8.0,
    offset_mm=3.5,
    lip=None,
    seat=None,
    bore_gap_mm=0.2,
    sleeve_ref=None,
    lip_height_obj=None,
    ss_seat_override="AUTO",
    include_drill_stop_md=False,
    include_drill_stop_prov=False,
    include_bsr_windows=True,
    extra_sleeves=None,
):
    """Build a realistic GuidePipelineResult matching ivn.guide_pipeline metadata schema."""
    entries = [
        (
            platform_lps,
            axis_lps,
            inner_d,
            outer_d,
            height_mm,
            offset_mm,
            lip,
            seat,
            sleeve_ref,
            lip_height_obj,
            ss_seat_override,
        )
    ]
    if extra_sleeves:
        entries.extend(extra_sleeves)

    placements = []
    seats_list = []
    sleeve_sources = []
    for (
        plat,
        ax,
        d_in,
        d_out,
        h_mm,
        off_mm,
        lip_spec,
        seat_spec,
        s_ref,
        lh_obj,
        ss_ov,
    ) in entries:
        plan = ImplantPlan("standard", 4.0, 10.0, tuple(float(x) for x in plat), tuple(float(x) for x in ax), "none")
        slv_spec = guide.SleeveSpec(d_in, d_out, h_mm, off_mm, lip_spec)
        pl = guide.place_sleeve(plan, slv_spec)
        placements.append(pl)
        seats_list.append(seat_spec)
        ss_seat = None if (ss_ov is None) else (asdict(seat_spec) if seat_spec is not None else None)
        if ss_ov not in ("AUTO", None):
            ss_seat = ss_ov
        sleeve_sources.append(
            {
                "catalog_ref": None,
                "source": "research_stepped_seat" if seat_spec is not None else "saved",
                "sleeve_ref": s_ref,
                "lip_height": None if lh_obj is None else lh_obj.to_dict(),
                "seat": ss_seat,
            }
        )

    gp_params = {
        "thickness_mm": 3.0,
        "offset_mm": 0.15,
        "spacing_mm": 0.23,
        "bore_gap_mm": bore_gap_mm,
        "undercut": "none",
        "n_sleeves": len(placements),
        "n_windows": 1 if include_bsr_windows else 0,
        "seats": [None if st is None else asdict(st) for st in seats_list],
    }
    prov = {
        "preset_source": "bsr_observed",
        "verification": "ESTIMATED",
    }
    if include_drill_stop_prov:
        prov["drill_stop"] = {"kit_ref": "KIT_DS_1", "catalog_version": "1"}

    body_stub = SimpleNamespace(
        params=gp_params,
        checks={"min_thickness_mm": 2.6, "iso_method": "marching_cubes"},
    )
    guide_obj = guide_window.GuideWindowResult(
        body=body_stub,
        windows=(),
        seats=tuple(seats_list),
        provenance=prov,
    )
    windows_md = (
        [{"matrix_lps": np.eye(4).tolist(), "size_mm": (5.0, 3.0, 4.0)}]
        if include_bsr_windows
        else []
    )
    md = {
        "schema_version": 1,
        "mesh_sha256": "deadbeef" * 8,
        "prepared_digest": "cafebabe" * 8,
        "guide_preset": "/Users/secret/CANARY_PATH_LEAK/guide_bsr_observed.json",
        "footprint_points_lps": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 8.0, 0.0]],
        "min_thickness_mm": 2.6,
        "guide_parameters": gp_params,
        "sleeves": [asdict(pl) for pl in placements],
        "windows": windows_md,
        "sleeve_sources": sleeve_sources,
    }
    if include_drill_stop_md:
        md["drill_stop"] = {"kit_ref": "KIT_DS_1", "catalog_version": "1"}

    return gp.GuidePipelineResult(
        guide=guide_obj,
        stl_path=Path("dummy_guide.stl"),
        metadata_path=Path("dummy_meta.json"),
        metadata=md,
    )


def _research_seat() -> guide_body.SleeveSeatSpec:
    return guide_body.SleeveSeatSpec(
        seat_diameter_mm=6.2,
        channel_diameter_mm=3.2,
        opening_side="coronal",
        shoulder_from_bottom_mm=3.0,
    )


def _passing_stackup_dict(
    *,
    coronal_to_crest_mm: float = 11.5,
    planned_depth_mm: float = 10.0,
    bevel_mm: float = 0.4,
    key_h_mm: float = 2.0,
    radial_play_mm: float = 0.02,
    vital_clearance_mm: float = 2.6,
    guided_sleeve_height_mm: float | None = None,
    sleeve_inner_radius_mm: float | None = None,
) -> dict:
    # Stop-to-tip matches key + coronal_to_crest + depth + bevel exactly.
    d = {
        "planned_osteotomy_depth_mm": planned_depth_mm,
        "drill_stop_to_tip_mm": key_h_mm + coronal_to_crest_mm + planned_depth_mm + bevel_mm,
        "drill_key_height_mm": key_h_mm,
        "drill_tip_bevel_mm": bevel_mm,
        "guide_seating_axial_tol_mm": 0.20,
        "sleeve_bonding_axial_tol_mm": 0.10,
        "key_and_stop_machining_tol_mm": 0.10,
        "sleeve_radial_play_mm": radial_play_mm,
        "planned_apical_vital_clearance_mm": vital_clearance_mm,
    }
    if guided_sleeve_height_mm is not None:
        d["guided_sleeve_height_mm"] = guided_sleeve_height_mm
    if sleeve_inner_radius_mm is not None:
        d["sleeve_inner_radius_mm"] = sleeve_inner_radius_mm
    return d


def _passing_vent_dict(
    *,
    platform_lps=(0.0, 0.0, 0.0),
    axis_lps=(0.0, 0.0, -1.0),
    offset_mm: float = 3.5,
    r_out: float = 5.8,
    r_in: float = 1.6,
    radial_dir=(1.0, 0.0, 0.0),
    vent_width_mm: float = 3.0,
    vent_height_mm: float = 2.5,
    sleeve_wall_remaining_mm: float | None = None,
) -> dict:
    """Place a clear radial vent mid-corridor between sleeve apical exit and bone crest."""
    p = np.asarray(platform_lps, dtype=np.float64)
    u = np.asarray(axis_lps, dtype=np.float64)
    u = u / np.linalg.norm(u)
    r_vec = np.asarray(radial_dir, dtype=np.float64)
    r_vec = r_vec - float(np.dot(r_vec, u)) * u
    r_vec = r_vec / np.linalg.norm(r_vec)

    p_api = p - offset_mm * u
    mid_axial = 0.5 * offset_mm
    # Center halfway across radial wall (r_in..r_out), span covers full wall + 1 mm clearance
    rho = 0.5 * (r_in + r_out)
    span = (r_out - r_in) + 1.0
    v_ctr = p_api + mid_axial * u + rho * r_vec
    out = {
        "has_irrigation_vent": True,
        "vent_center_lps": tuple(float(x) for x in v_ctr),
        "vent_width_mm": vent_width_mm,
        "vent_height_mm": vent_height_mm,
        "vent_clear_radial_span_mm": span,
    }
    if sleeve_wall_remaining_mm is not None:
        out["sleeve_wall_remaining_mm"] = sleeve_wall_remaining_mm
    return out


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & Adversarial Zero-Echo Loader Tests (X-1, Trim 1/2/5)
# ---------------------------------------------------------------------------


def test_default_preset_schema_trim2_and_phi_clean():
    expected_path = _REPO_ROOT / "config" / "presets" / "irrigation_drill_stackup_qc_ivn.json"
    assert irr_step.DEFAULT_IRRIGATION_DRILL_STACKUP_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert raw["schema_version"] == 1
    assert raw["preset_id"] == "irrigation_drill_stackup_qc_ivn_v1"
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["frame"] == "CBCT_LPS"
    assert raw["units"] == "mm"
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["requires_doctor_confirmation"] is True
    # Trim 2: decorative constant knobs removed; only default_has_irrigation_vent: false pinned
    assert raw["assumptions"] == {"default_has_irrigation_vent": False}
    assert set(raw["parameters"].keys()) == irr_step._THR_FIELDS
    assert "/" not in raw["disclaimer_vi"]
    assert "\\" not in raw["disclaimer_vi"]
    assert "\u00b5" not in raw["disclaimer_vi"]
    assert "\u03bc" not in raw["disclaimer_vi"]
    assert "calibrated" not in raw["disclaimer_vi"].lower()

    cleaned = validate_clean_identifier(
        raw["disclaimer_vi"],
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )
    assert cleaned == raw["disclaimer_vi"]

    preset = irr_step.load_irrigation_drill_stackup_qc_preset()
    assert type(preset) is irr_step.IrrigationDrillStackupQCPreset
    assert type(preset.thresholds) is IrrigationStackupThresholds
    assert preset.default_has_irrigation_vent is False
    assert preset.thresholds.min_vent_height_mm == pytest.approx(1.5)
    assert preset.thresholds.min_vent_width_mm == pytest.approx(2.0)
    assert preset.thresholds.min_vent_open_area_mm2 == pytest.approx(3.0)
    assert preset.thresholds.max_vent_axial_offset_from_crest_mm == pytest.approx(2.5)
    assert preset.thresholds.min_sleeve_wall_around_vent_mm == pytest.approx(1.0)
    assert preset.thresholds.min_worst_case_vital_clearance_mm == pytest.approx(1.5)
    assert preset.thresholds.max_cumulative_axial_overshoot_mm == pytest.approx(1.0)
    assert preset.thresholds.max_angular_play_deg == pytest.approx(2.5)
    assert preset.thresholds.max_apical_lateral_play_mm == pytest.approx(0.75)


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return "   "


class _BadPathLikeBytes:
    def __fspath__(self) -> bytes:
        return b"/tmp/CANARY_BYTES_213.json"


class _BadPathLikeInt:
    def __fspath__(self):
        return 213


class _EvilStr(str):
    pass


@pytest.mark.parametrize(
    "bad_path,expected_code",
    [
        (True, "INVALID_PRESET_PATH"),
        (False, "INVALID_PRESET_PATH"),
        (213, "INVALID_PRESET_PATH"),
        (4.5, "INVALID_PRESET_PATH"),
        (b"/tmp/CANARY_213.json", "INVALID_PRESET_PATH"),
        (["a"], "INVALID_PRESET_PATH"),
        (_EvilStr("CANARY_EVIL_STR.json"), "INVALID_PRESET_PATH"),
        ("", "EMPTY_PRESET_PATH"),
        ("   ", "EMPTY_PRESET_PATH"),
        (_BadPathLikeEmpty(), "EMPTY_PRESET_PATH"),
        (_BadPathLikeBytes(), "INVALID_PRESET_PATH"),
        (_BadPathLikeInt(), "INVALID_PRESET_PATH"),
    ],
)
def test_preset_loader_rejects_bad_paths_zero_echo(bad_path, expected_code):
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_info:
        irr_step.load_irrigation_drill_stackup_qc_preset(bad_path)
    msg = str(exc_info.value)
    assert expected_code in msg
    assert "CANARY" not in msg
    assert exc_info.value.__cause__ is None


def test_preset_loader_filesystem_symlink_toctou_oversize_utf8_zero_echo(tmp_path, monkeypatch):
    # 1) Missing file
    canary = "SECRET_CASE_CANARY_213"
    missing = tmp_path / canary / "missing.json"
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_m:
        irr_step.load_irrigation_drill_stackup_qc_preset(missing)
    assert canary not in str(exc_m.value)
    assert str(tmp_path) not in str(exc_m.value)

    # 2) Directory
    dir_p = tmp_path / "CANARY_DIR"
    dir_p.mkdir()
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_d:
        irr_step.load_irrigation_drill_stackup_qc_preset(dir_p)
    assert "NOT_REGULAR_FILE" in str(exc_d.value)
    assert "CANARY_DIR" not in str(exc_d.value)

    # Valid target file for symlink / TOCTOU tests
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "preset.json"
    real_file.write_text(json.dumps(_valid_preset_dict()), encoding="utf-8")

    # 3) Symlink leaf
    link_leaf = tmp_path / "CANARY_LEAF_LINK.json"
    link_leaf.symlink_to(real_file)
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_sl:
        irr_step.load_irrigation_drill_stackup_qc_preset(link_leaf)
    assert "SYMLINK_PATH_REJECTED" in str(exc_sl.value)
    assert "CANARY" not in str(exc_sl.value)

    # 4) Symlink parent directory
    link_parent = tmp_path / "CANARY_PARENT_LINK"
    link_parent.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_sp:
        irr_step.load_irrigation_drill_stackup_qc_preset(link_parent / "preset.json")
    assert "SYMLINK_PATH_REJECTED" in str(exc_sp.value)
    assert "CANARY" not in str(exc_sp.value)

    # 5) Oversize > 65536 bytes
    big_file = tmp_path / "big.json"
    big_file.write_bytes(b" " * 65537)
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_big:
        irr_step.load_irrigation_drill_stackup_qc_preset(big_file)
    assert "PRESET_FILE_TOO_LARGE" in str(exc_big.value)

    # 6) Bad UTF-8
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_u:
        irr_step.load_irrigation_drill_stackup_qc_preset(bad_utf8)
    assert "INVALID_UTF8" in str(exc_u.value)

    # 7) Simulated TOCTOU st_ino mismatch on os.fstat
    orig_fstat = os.fstat

    def _fake_fstat(fd):
        st = orig_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_size=st.st_size,
            st_dev=st.st_dev,
            st_ino=st.st_ino + 1,
        )

    monkeypatch.setattr(os, "fstat", _fake_fstat)
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_toctou:
        irr_step.load_irrigation_drill_stackup_qc_preset(real_file)
    assert "INVALID_FILE_DESCRIPTOR" in str(exc_toctou.value)


def test_preset_loader_rejects_json_and_schema_and_disclaimer_tampering(tmp_path):
    # Non-finite JSON constants, -0.0, duplicate keys
    for idx, raw_txt in enumerate(
        [
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"schema_version": 1, "schema_version": 1}',
            "[1, 2, 3]",
            "{not_json",
        ]
    ):
        p = tmp_path / f"raw_{idx}.json"
        p.write_text(raw_txt, encoding="utf-8")
        with pytest.raises(irr_step.IrrigationDrillStackupStepError):
            irr_step.load_irrigation_drill_stackup_qc_preset(p)

    # Negative zero inside parameters
    neg_zero_txt = json.dumps(_valid_preset_dict()).replace("1.5", "-0.0", 1)
    p_nz = tmp_path / "neg_zero.json"
    p_nz.write_text(neg_zero_txt, encoding="utf-8")
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_nz:
        irr_step.load_irrigation_drill_stackup_qc_preset(p_nz)
    assert "NEGATIVE_ZERO_REJECTED" in str(exc_nz.value)

    # Schema mutations
    mutations = [
        lambda d: d.__setitem__("preset_source", "bsr_observed"),
        lambda d: d.__setitem__("schema_version", 2),
        lambda d: d.__setitem__("schema_version", True),
        lambda d: d.__setitem__("frame", "RAS"),
        lambda d: d.__setitem__("units", "cm"),
        lambda d: d.__setitem__("evidence_tier", "VERIFIED"),
        lambda d: d.__setitem__("review_mode", "approved"),
        lambda d: d.__setitem__("requires_doctor_confirmation", False),
        lambda d: d.__setitem__("extra_top_key", 1),
        lambda d: d.pop("units"),
        lambda d: d["assumptions"].__setitem__("default_has_irrigation_vent", True),
        lambda d: d["assumptions"].__setitem__("stepped_seat_wall_policy", "outer_minus_seat_radius"),
        lambda d: d["parameters"].__setitem__("max_angular_play_deg", 90.0),
        lambda d: d["parameters"].__setitem__("min_vent_height_mm", True),
        lambda d: d["parameters"].__setitem__("min_vent_height_mm", -1.0),
        lambda d: d["parameters"].__setitem__("extra_param", 1.0),
        lambda d: d["parameters"].pop("min_vent_height_mm"),
    ]
    for idx, fn in enumerate(mutations):
        d = _valid_preset_dict()
        fn(d)
        p = tmp_path / f"mut_{idx}.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(irr_step.IrrigationDrillStackupStepError):
            irr_step.load_irrigation_drill_stackup_qc_preset(p)

    # X-1 Load-time disclaimer_vi validation with canary zero-echo
    bad_disclaimers = [
        "CANARY_SLASH / test",
        "CANARY_BACK \\ test",
        "CANARY_MICRO \u00b5m",
        "CANARY_MU \u03bcm",
        "CANARY_CAL uncalibrated model",
        "CANARY_CAL2 calibrated model",
        "CANARY_HU 850 HU density",
        "CANARY_PHI bệnh nhân Nguyễn Văn A",
        "CANARY_NAME chu trình hấp 121 độ C",
        "   leading space CANARY   ",
        "",
    ]
    for idx, bad_disc in enumerate(bad_disclaimers):
        d = _valid_preset_dict()
        d["disclaimer_vi"] = bad_disc
        p = tmp_path / f"disc_{idx}.json"
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_disc:
            irr_step.load_irrigation_drill_stackup_qc_preset(p)
        msg = str(exc_disc.value)
        assert "INVALID_DISCLAIMER" in msg
        assert "CANARY" not in msg
        assert exc_disc.value.__cause__ is None


# ---------------------------------------------------------------------------
# 2. X-2 Nested Metadata, 213-4 Lip Consistency & X-7 Read-Only Immutability
# ---------------------------------------------------------------------------


def test_x2_nested_sleeve_paths_213_4_lip_and_x7_metadata_immutability():
    # Legitimate negative-local LipHeight metadata sentinel + real LipSpec on sleeve (213-4)
    lip = guide.LipSpec(diameter_mm=13.0, height_mm=1.2)
    lh_sentinel = guide.LipHeight(local_mm=-1.0, shared_mm=0.0, for_all=False)
    res = _make_guide_result(
        offset_mm=3.5,
        height_mm=8.0,
        lip=lip,
        seat=_research_seat(),
        lip_height_obj=lh_sentinel,
    )
    md_before = copy.deepcopy(res.metadata)
    # Total sleeve length = 8.0 + 1.2 = 9.2; coronal_to_crest = 9.2 + 3.5 = 12.7
    stack = _passing_stackup_dict(coronal_to_crest_mm=12.7)
    vent = _passing_vent_dict(offset_mm=3.5)

    rg = ReviewGraph()
    rg.add(Artifact(id="art-213", kind="guide_body", version=1, state="draft_ai"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    bundle = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [stack],
        irrigation_vents=[vent],
        bone_crest_entries_lps=[(0.0, 0.0, 0.0)],
        kit_stackup_verified=True,
        review_graph=rg,
    )
    assert bundle["status"] == "PASS"
    assert bundle["passed"] is True
    assert bundle["upstream_status"] == "PASS"
    assert bundle["qc_results"][0].sleeve_length_mm == pytest.approx(9.2, abs=1e-12)
    assert bundle["qc_results"][0].coronal_to_crest_mm == pytest.approx(12.7, abs=1e-12)
    assert bundle["qc_results"][0].vent_spec.sleeve_inner_radius_mm == pytest.approx(1.6, abs=1e-12)
    assert bundle["qc_results"][0].vent_spec.sleeve_outer_radius_mm == pytest.approx(5.8, abs=1e-12)
    assert bundle["qc_results"][0].vent_spec.sleeve_wall_remaining_mm == pytest.approx(2.7, abs=1e-12)
    assert bundle["qc_results"][0].stackup_spec.guided_sleeve_height_mm == pytest.approx(3.0, abs=1e-12)

    # X-7: result.metadata untouched & ZERO md subtrees echoed in bundle
    assert res.metadata == md_before
    assert (rg.a, rg.log) == rg_snap
    bundle_repr = repr(bundle)
    for forbidden in ("deadbeef", "cafebabe", "CANARY_PATH_LEAK", "footprint_points_lps"):
        assert forbidden not in bundle_repr

    # 213-4: Tampering |ref - top| vs lip.height_mm fails closed
    res_bad_ref = copy.deepcopy(res)
    res_bad_ref.metadata["sleeves"][0]["reference_point_lps"] = (0.0, 0.0, 12.9)  # off by 0.2 mm
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_ref:
        irr_step.evaluate_guide_result_irrigation_stackup_qc(res_bad_ref, [stack])
    assert "REFERENCE_TOP_LIP_MISMATCH" in str(exc_ref.value)

    # X-2: Flat top-level sleeve keys or tuple sleeves rejected
    res_flat = copy.deepcopy(res)
    res_flat.metadata["sleeves"][0]["inner_diameter_mm"] = 3.0
    with pytest.raises(irr_step.IrrigationDrillStackupStepError):
        irr_step.evaluate_guide_result_irrigation_stackup_qc(res_flat, [stack])

    res_tuple = copy.deepcopy(res)
    res_tuple.metadata["sleeves"] = tuple(res_tuple.metadata["sleeves"])
    with pytest.raises(irr_step.IrrigationDrillStackupStepError):
        irr_step.evaluate_guide_result_irrigation_stackup_qc(res_tuple, [stack])

    # ReviewGraph subclass rejected
    class _SubRG(ReviewGraph):
        pass

    with pytest.raises(irr_step.IrrigationDrillStackupStepError):
        irr_step.evaluate_guide_result_irrigation_stackup_qc(res, [stack], review_graph=_SubRG())


# ---------------------------------------------------------------------------
# 3. X-3 Drill-Stop Non-Raising UNKNOWN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["md_key", "seat_ss_none", "provenance_key"])
def test_x3_drill_stop_returns_non_raising_unknown_without_stale_geometry_eval(mode):
    seat = _research_seat()
    res = _make_guide_result(
        seat=seat,
        ss_seat_override=(None if mode == "seat_ss_none" else "AUTO"),
        include_drill_stop_md=(mode == "md_key"),
        include_drill_stop_prov=(mode == "provenance_key"),
    )
    # Intentionally corrupt reference_point_lps to prove drill-stop exits BEFORE computing p_cor/walls/guided_h
    res.metadata["sleeves"][0]["reference_point_lps"] = (999.0, 999.0, 999.0)
    md_before = copy.deepcopy(res.metadata)

    rg = ReviewGraph()
    rg.add(Artifact(id="ds-213", kind="guide_body", version=1, state="draft_ai"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    bundle = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [_passing_stackup_dict()],
        irrigation_vents=[_passing_vent_dict()],
        bone_crest_entries_lps=[(0.0, 0.0, 0.0)],
        kit_stackup_verified=True,
        review_graph=rg,
    )
    assert res.metadata == md_before
    assert (rg.a, rg.log) == rg_snap
    assert bundle["status"] == "UNKNOWN"
    assert bundle["passed"] is False
    assert bundle["upstream_status"] == "UNKNOWN"
    assert bundle["diagnostics"] is None
    assert bundle["qc_results"] == ()
    assert bundle["drill_stop_detected"] is True
    assert bundle["failure_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    assert bundle["adapter_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    assert bundle["review_mode"] == "draft_ai"
    assert bundle["requires_doctor_confirmation"] is True

    txt = irr_step.format_irrigation_drill_stackup_qc_status(bundle)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert "UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)" in lines[0]
    assert "DRILL_STOP_HOUSING_NOT_MODELED" in lines[1]


# ---------------------------------------------------------------------------
# 4. 213-1 Strict Stackup Types, 213-2 Metal Sleeve vs Stepped Seat,
#    213-3 Bone Crest Assumption, 213-5 Honest Vent Missing FAIL
# ---------------------------------------------------------------------------


def test_213_1_rejects_duck_typed_objects_and_missing_or_extra_keys():
    res = _make_guide_result(seat=_research_seat())
    base_d = _passing_stackup_dict()

    # Exact DrillStackupToleranceSpec accepted on sleeveless stepped seat
    spec_obj = DrillStackupToleranceSpec(guided_sleeve_height_mm=3.0, **base_d)
    b_spec = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [spec_obj],
        irrigation_vents=[_passing_vent_dict()],
        bone_crest_entries_lps=[(0.0, 0.0, 0.0)],
        kit_stackup_verified=True,
    )
    assert b_spec["status"] == "PASS"

    # Reject None / empty / wrong length
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_none:
        irr_step.evaluate_guide_result_irrigation_stackup_qc(res, None)
    assert "EXPLICIT_KIT_STACKUP_REQUIRED" in str(e_none.value)

    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_empty:
        irr_step.evaluate_guide_result_irrigation_stackup_qc(res, [])
    assert "EXPLICIT_KIT_STACKUP_REQUIRED" in str(e_empty.value)

    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_len:
        irr_step.evaluate_guide_result_irrigation_stackup_qc(res, [base_d, base_d])
    assert "SITE_COUNT_MISMATCH" in str(e_len.value)

    # Reject duck-typed SimpleNamespace, property-descriptor object, dict subclass
    duck_ns = SimpleNamespace(**base_d, guided_sleeve_height_mm=3.0)

    class _PropDescriptorDuck:
        @property
        def planned_osteotomy_depth_mm(self):
            raise AssertionError("Property descriptor must never be invoked!")

    class _SubDict(dict):
        pass

    for bad_entry in (duck_ns, _PropDescriptorDuck(), _SubDict(base_d), None, 42):
        with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_ty:
            irr_step.evaluate_guide_result_irrigation_stackup_qc(res, [bad_entry])
        assert "INVALID_STACKUP_ENTRY_TYPE" in str(e_ty.value)

    # Reject missing any of the 9 mandatory fields
    for k in list(base_d.keys()):
        partial = dict(base_d)
        partial.pop(k)
        with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_miss:
            irr_step.evaluate_guide_result_irrigation_stackup_qc(res, [partial])
        assert "EXPLICIT_KIT_STACKUP_REQUIRED" in str(e_miss.value)

    # Reject extra unknown key & EvilStr key
    extra = dict(base_d, fabricated_field=1.0)
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_ext:
        irr_step.evaluate_guide_result_irrigation_stackup_qc(res, [extra])
    assert "INVALID_STACKUP_KEYS" in str(e_ext.value)

    evil_dict = {_EvilStr(k) if k == "drill_tip_bevel_mm" else k: v for k, v in base_d.items()}
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_evil:
        irr_step.evaluate_guide_result_irrigation_stackup_qc(res, [evil_dict])
    assert "INVALID_STACKUP_KEYS" in str(e_evil.value)


def test_213_2_metal_sleeve_dimensions_and_sleeveless_guided_h_non_positive():
    # 1) Metal sleeve (sleeve_ref is not None): requires explicit guided_sleeve_height_mm & sleeve_inner_radius_mm
    res_metal = _make_guide_result(seat=_research_seat(), sleeve_ref="CATALOG_METAL_SLV_42")
    base_d = _passing_stackup_dict()

    for bad_st in (
        base_d,
        dict(base_d, guided_sleeve_height_mm=5.0),
        dict(base_d, sleeve_inner_radius_mm=2.0),
        DrillStackupToleranceSpec(guided_sleeve_height_mm=5.0, **base_d),
    ):
        with pytest.raises(irr_step.IrrigationDrillStackupStepError) as exc_m:
            irr_step.evaluate_guide_result_irrigation_stackup_qc(res_metal, [bad_st])
        assert "METAL_SLEEVE_DIMENSIONS_REQUIRED" in str(exc_m.value)

    # Supplying both explicit metal sleeve dims succeeds and uses exact r_in & guided_h
    metal_d = _passing_stackup_dict(guided_sleeve_height_mm=5.0, sleeve_inner_radius_mm=2.1)
    metal_vent = _passing_vent_dict(r_in=2.1, r_out=5.8)
    b_metal = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res_metal,
        [metal_d],
        irrigation_vents=[metal_vent],
        bone_crest_entries_lps=[(0.0, 0.0, 0.0)],
        kit_stackup_verified=True,
    )
    assert b_metal["status"] == "PASS"
    assert b_metal["qc_results"][0].vent_spec.sleeve_inner_radius_mm == pytest.approx(2.1, abs=1e-12)
    assert b_metal["qc_results"][0].stackup_spec.guided_sleeve_height_mm == pytest.approx(5.0, abs=1e-12)

    # 2) Sleeveless stepped seat apical opening: guided_h = sleeve_len - shoulder = 8.0 - 2.0 = 6.0
    apical_seat = guide_body.SleeveSeatSpec(6.2, 3.2, "apical", 2.0)
    res_apical = _make_guide_result(seat=apical_seat, height_mm=8.0)
    b_ap = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res_apical,
        [base_d],
        irrigation_vents=[_passing_vent_dict()],
        bone_crest_entries_lps=[(0.0, 0.0, 0.0)],
        kit_stackup_verified=True,
    )
    assert b_ap["status"] == "PASS"
    assert b_ap["qc_results"][0].stackup_spec.guided_sleeve_height_mm == pytest.approx(6.0, abs=1e-12)

    # 3) Sleeveless stepped seat with guided_h <= 0 -> non-raising UNKNOWN (never divide by 0!)
    for bad_seat in (
        guide_body.SleeveSeatSpec(6.2, 3.2, "coronal", 0.0),
        guide_body.SleeveSeatSpec(6.2, 3.2, "apical", 8.0),
        guide_body.SleeveSeatSpec(6.2, 3.2, "apical", 9.0),
    ):
        res_zero = _make_guide_result(seat=bad_seat, height_mm=8.0)
        b_unk = irr_step.evaluate_guide_result_irrigation_stackup_qc(
            res_zero,
            [base_d],
            irrigation_vents=[_passing_vent_dict()],
            bone_crest_entries_lps=[(0.0, 0.0, 0.0)],
            kit_stackup_verified=True,
        )
        assert b_unk["status"] == "UNKNOWN"
        assert b_unk["passed"] is False
        assert b_unk["diagnostics"] is None
        assert b_unk["failure_reasons"] == ("GUIDED_SLEEVE_HEIGHT_NON_POSITIVE",)
        txt_unk = irr_step.format_irrigation_drill_stackup_qc_status(b_unk)
        _assert_clean_status(txt_unk, expected_lines=3)
        assert "UNKNOWN (GUIDED_SLEEVE_HEIGHT_NON_POSITIVE)" in txt_unk


def test_213_3_bone_crest_assumed_downgrade_and_explicit_crest_projection():
    res = _make_guide_result(seat=_research_seat(), offset_mm=3.5, height_mm=8.0)
    vent = _passing_vent_dict(offset_mm=3.5)
    stack_plat = _passing_stackup_dict(coronal_to_crest_mm=11.5)

    # 1) Omitting bone_crest_entries_lps downgrades PASS -> UNKNOWN even when kit_stackup_verified=True
    b_assumed = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [stack_plat],
        irrigation_vents=[vent],
        bone_crest_entries_lps=None,
        kit_stackup_verified=True,
    )
    assert b_assumed["upstream_status"] == "PASS"
    assert b_assumed["diagnostics"]["status"] == "PASS"  # X-5: upstream diag dict untouched
    assert b_assumed["status"] == "UNKNOWN"
    assert b_assumed["passed"] is False
    assert b_assumed["bone_crest_assumed_at_platform"] is True
    assert b_assumed["adapter_reasons"] == ("BONE_CREST_ASSUMED_AT_PLATFORM",)
    assert b_assumed["failure_reasons"] == ("BONE_CREST_ASSUMED_AT_PLATFORM",)
    txt_a = irr_step.format_irrigation_drill_stackup_qc_status(b_assumed)
    _assert_clean_status(txt_a, expected_lines=3)
    assert "UNKNOWN (BONE_CREST_ASSUMED_AT_PLATFORM)" in txt_a

    # 2) Explicit subcrestal bone crest 1.0 mm coronal to platform (z = +1.0 -> coronal_to_crest = 10.5)
    stack_sub = _passing_stackup_dict(coronal_to_crest_mm=10.5)
    vent_sub = _passing_vent_dict(platform_lps=(0.0, 0.0, 1.0), offset_mm=2.5, r_in=1.6, r_out=5.8)
    b_sub = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [stack_sub],
        irrigation_vents=[vent_sub],
        bone_crest_entries_lps=[(0.0, 0.0, 1.0)],
        kit_stackup_verified=True,
    )
    assert b_sub["status"] == "PASS"
    assert b_sub["bone_crest_assumed_at_platform"] is False
    assert b_sub["qc_results"][0].coronal_to_crest_mm == pytest.approx(10.5, abs=1e-12)

    # 3) Off-axis bone crest rejected; coronal-to-sleeve-exit bone crest rejected
    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_off:
        irr_step.evaluate_guide_result_irrigation_stackup_qc(
            res, [stack_plat], bone_crest_entries_lps=[(0.5, 0.0, 0.0)]
        )
    assert "OFF_AXIS_BONE_CREST" in str(e_off.value)

    with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_cor:
        irr_step.evaluate_guide_result_irrigation_stackup_qc(
            res, [stack_plat], bone_crest_entries_lps=[(0.0, 0.0, 5.0)]  # above sleeve exit z=3.5
        )
    assert "BONE_CREST_CORONAL_TO_SLEEVE_EXIT" in str(e_cor.value)


def test_213_5_missing_vents_honest_fail_never_infers_from_bsr_windows():
    # md["windows"] has BSR inspection windows, yet irrigation_vents=None -> honest IRRIGATION_VENT_MISSING FAIL
    res = _make_guide_result(seat=_research_seat(), include_bsr_windows=True)
    assert len(res.metadata["windows"]) == 1
    stack = _passing_stackup_dict(coronal_to_crest_mm=11.5)

    b_fail = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [stack],
        irrigation_vents=None,
        bone_crest_entries_lps=None,
        kit_stackup_verified=False,
    )
    assert b_fail["upstream_status"] == "FAIL"
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert b_fail["has_any_irrigation_vent"] is False
    assert b_fail["all_sites_have_irrigation_vent"] is False
    assert b_fail["diagnostics"]["all_failure_reasons"] == ["IRRIGATION_VENT_MISSING"]
    assert b_fail["failure_reasons"] == (
        "IRRIGATION_VENT_MISSING",
        "DRILL_KIT_STACKUP_UNVERIFIED",
        "BONE_CREST_ASSUMED_AT_PLATFORM",
    )

    txt = irr_step.format_irrigation_drill_stackup_qc_status(b_fail)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert ": FAIL ·" in lines[0]
    assert "IRRIGATION_VENT_MISSING" in lines[1]
    assert "cửa sổ quan sát" in lines[2]


# ---------------------------------------------------------------------------
# 5. X-4 Flags, X-5 Truth Table, Analytical Math, SE(3) 1000 mm & Tamper Formatter
# ---------------------------------------------------------------------------


def test_x4_flag_type_and_x5_downgrade_truth_table_and_formatter_tamper():
    res = _make_guide_result(seat=_research_seat(), offset_mm=3.5, height_mm=8.0)
    stack = _passing_stackup_dict(coronal_to_crest_mm=11.5)
    vent = _passing_vent_dict(offset_mm=3.5)

    # X-4: Exact bool required for kit_stackup_verified
    for bad_flag in (1, 0, np.bool_(True), np.bool_(False), "true", None):
        with pytest.raises(irr_step.IrrigationDrillStackupStepError) as e_f:
            irr_step.evaluate_guide_result_irrigation_stackup_qc(
                res, [stack], kit_stackup_verified=bad_flag
            )
        assert "INVALID_FLAG_TYPE" in str(e_f.value)

    # Truth table (upstream PASS):
    # (kit_verified=False, crest=explicit) -> UNKNOWN (DRILL_KIT_STACKUP_UNVERIFIED)
    b_unv = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [stack],
        irrigation_vents=[vent],
        bone_crest_entries_lps=[(0.0, 0.0, 0.0)],
        kit_stackup_verified=False,
    )
    assert b_unv["status"] == "UNKNOWN"
    assert b_unv["passed"] is False
    assert b_unv["caller_attested_kit_stackup"] is False
    assert b_unv["adapter_reasons"] == ("DRILL_KIT_STACKUP_UNVERIFIED",)
    assert b_unv["failure_reasons"] == ("DRILL_KIT_STACKUP_UNVERIFIED",)
    assert b_unv["review_mode"] == "draft_ai"
    assert b_unv["requires_doctor_confirmation"] is True
    _assert_clean_status(irr_step.format_irrigation_drill_stackup_qc_status(b_unv), expected_lines=3)

    # (kit_verified=True, crest=explicit) -> PASS (governance remains draft_ai + requires_doctor_confirmation=True)
    b_pass = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [stack],
        irrigation_vents=[vent],
        bone_crest_entries_lps=[(0.0, 0.0, 0.0)],
        kit_stackup_verified=True,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["caller_attested_kit_stackup"] is True
    assert b_pass["adapter_reasons"] == ()
    assert b_pass["failure_reasons"] == ()
    assert b_pass["review_mode"] == "draft_ai"
    assert b_pass["requires_doctor_confirmation"] is True
    txt_p = irr_step.format_irrigation_drill_stackup_qc_status(b_pass)
    _assert_clean_status(txt_p, expected_lines=3)
    assert ": PASS ·" in txt_p

    # Exact analytical verification on b_pass
    qc0 = b_pass["qc_results"][0]
    exp_theta = math.atan2(2.0 * 0.02, 3.0)
    assert qc0.sleeve_length_mm == pytest.approx(8.0, abs=1e-12)
    assert qc0.coronal_to_crest_mm == pytest.approx(11.5, abs=1e-12)
    assert qc0.angular_play_deg == pytest.approx(math.degrees(exp_theta), abs=1e-12)
    assert qc0.cumulative_axial_overshoot_linear_mm == pytest.approx(0.8, abs=1e-12)
    assert qc0.cumulative_axial_overshoot_rss_mm == pytest.approx(
        0.4 + math.hypot(0.20, 0.10, 0.10), abs=1e-12
    )
    assert qc0.worst_case_vital_clearance_mm == pytest.approx(1.8, abs=1e-12)

    # Formatter fail-closed on None, error_code, and tampered bundles
    unk_str = irr_step._a213_UNKNOWN_QC_STATUS
    assert irr_step.format_irrigation_drill_stackup_qc_status(None) == unk_str
    assert irr_step.format_irrigation_drill_stackup_qc_status(b_pass, error_code="ERR") == unk_str

    tamper_cases = [
        lambda b: b.__setitem__("status", "PASS"),  # tamper b_unv to PASS
        lambda b: b.__setitem__("passed", True),
        lambda b: b.__setitem__("failure_reasons", ()),
        lambda b: b.__setitem__("adapter_reasons", ()),
        lambda b: b.__setitem__("caller_attested_kit_stackup", True),
        lambda b: b.__setitem__("bone_crest_assumed_at_platform", True),
        lambda b: b.__setitem__("has_any_irrigation_vent", False),
        lambda b: b.__setitem__("review_mode", "approved"),
        lambda b: b.__setitem__("requires_doctor_confirmation", False),
        lambda b: b.__setitem__("disclaimer_vi", "bad / slash"),
        lambda b: b.__setitem__("drill_stop_detected", True),
    ]
    for fn in tamper_cases:
        t_b = copy.deepcopy(b_unv)
        fn(t_b)
        assert irr_step.format_irrigation_drill_stackup_qc_status(t_b) == unk_str


def test_se3_1000mm_invariance_multi_site():
    # Two-site oblique guide with lip on site 1 and stepped seat on site 2
    lip1 = guide.LipSpec(diameter_mm=13.0, height_mm=1.0)
    seat2 = _research_seat()
    p1 = (0.0, 0.0, 0.0)
    a1 = (0.0, 0.0, -1.0)
    p2 = (14.0, -6.0, 1.5)
    a2 = (0.1, -0.05, -0.9937303457175896)
    a2 = tuple(float(x) for x in (np.asarray(a2) / np.linalg.norm(a2)))

    ref_res = _make_guide_result(
        platform_lps=p1,
        axis_lps=a1,
        inner_d=3.0,
        outer_d=11.6,
        height_mm=8.0,
        offset_mm=3.5,
        lip=lip1,
        seat=None,
        extra_sleeves=[(p2, a2, 3.0, 11.6, 8.0, 3.5, None, seat2, None, None, "AUTO")],
    )
    stacks = [
        _passing_stackup_dict(coronal_to_crest_mm=12.5),  # 8.0 + 1.0 + 3.5
        _passing_stackup_dict(coronal_to_crest_mm=11.5),  # 8.0 + 3.5
    ]
    vents = [
        _passing_vent_dict(platform_lps=p1, axis_lps=a1, offset_mm=3.5, r_in=1.5, r_out=5.8),
        _passing_vent_dict(platform_lps=p2, axis_lps=a2, offset_mm=3.5, r_in=1.6, r_out=5.8),
    ]
    crests = [p1, p2]

    ref_b = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        ref_res,
        stacks,
        irrigation_vents=vents,
        bone_crest_entries_lps=crests,
        kit_stackup_verified=True,
        site_ids=["FDI-46", "FDI-45"],
    )
    assert ref_b["status"] == "PASS"

    for tf in _se3_transforms_8():
        r_mat, t_vec = tf[:3, :3], tf[:3, 3]

        def _mv_pt(pt):
            v = r_mat @ np.asarray(pt, dtype=np.float64) + t_vec
            return (float(v[0]), float(v[1]), float(v[2]))

        def _mv_dir(d):
            v = r_mat @ np.asarray(d, dtype=np.float64)
            v = v / np.linalg.norm(v)
            return (float(v[0]), float(v[1]), float(v[2]))

        mov_res = _make_guide_result(
            platform_lps=_mv_pt(p1),
            axis_lps=_mv_dir(a1),
            inner_d=3.0,
            outer_d=11.6,
            height_mm=8.0,
            offset_mm=3.5,
            lip=lip1,
            seat=None,
            extra_sleeves=[
                (_mv_pt(p2), _mv_dir(a2), 3.0, 11.6, 8.0, 3.5, None, seat2, None, None, "AUTO")
            ],
        )
        mov_vents = [
            dict(v, vent_center_lps=_mv_pt(v["vent_center_lps"])) for v in vents
        ]
        mov_crests = [_mv_pt(c) for c in crests]

        mov_b = irr_step.evaluate_guide_result_irrigation_stackup_qc(
            mov_res,
            stacks,
            irrigation_vents=mov_vents,
            bone_crest_entries_lps=mov_crests,
            kit_stackup_verified=True,
            site_ids=["FDI-46", "FDI-45"],
        )
        assert mov_b["status"] == ref_b["status"]
        assert mov_b["failure_reasons"] == ref_b["failure_reasons"]
        for metric_key in (
            "min_worst_case_vital_clearance_mm",
            "max_cumulative_axial_overshoot_linear_mm",
            "max_cumulative_axial_overshoot_rss_mm",
            "max_angular_play_deg",
            "max_apical_lateral_play_mm",
        ):
            assert abs(mov_b["diagnostics"][metric_key] - ref_b["diagnostics"][metric_key]) < 1e-10


# ---------------------------------------------------------------------------
# 6. AST / Hygiene / Standalone Load / Post-Import Monkeypatch Resilience
# ---------------------------------------------------------------------------


def test_py39_ast_hygiene_standalone_load_and_monkeypatch_resilience(monkeypatch):
    step_path = (
        _REPO_ROOT
        / "slicer"
        / "ImplantVN"
        / "ImplantVNLib"
        / "logic"
        / "irrigation_drill_stackup_step.py"
    )
    src = step_path.read_text(encoding="utf-8")
    tree = ast.parse(src, feature_version=(3, 9))

    assert "import re" not in src
    assert "re.compile" not in src
    assert "re" not in irr_step.__dict__
    assert ("ce" + "ph" + "vn") not in src.lower()
    assert "calibrated" not in src.lower()

    forbidden_roots = {"re", "slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"}
    seen_defs = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert node.name not in seen_defs
            seen_defs.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
                if node.lineno > 658:
                    assert not alias.name.startswith("re")
                    if alias.asname:
                        assert not alias.asname.startswith("re")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert (node.module or "").split(".")[0] not in forbidden_roots
            if node.lineno > 658:
                for alias in node.names:
                    assert not alias.name.startswith("re")
                    if alias.asname:
                        assert not alias.asname.startswith("re")

    # Unregistered standalone importlib load (NO sys.modules[...] assignment!)
    unreg_name = "_standalone_unregistered_irr_step_213"
    assert unreg_name not in sys.modules
    spec = importlib.util.spec_from_file_location(unreg_name, step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    assert unreg_name not in sys.modules
    spec.loader.exec_module(mod)
    assert unreg_name not in sys.modules
    loaded = mod.load_irrigation_drill_stackup_qc_preset()
    loaded2 = mod.load_irrigation_drill_stackup_qc_preset()
    assert type(loaded) is mod.IrrigationDrillStackupQCPreset
    assert loaded.preset_source == "ivn_estimated_no_bsr_formula"
    assert loaded == loaded2
    assert hash(loaded) == hash(loaded2)
    assert "IrrigationDrillStackupQCPreset(" in repr(loaded)
    with pytest.raises(AttributeError):
        loaded.preset_id = "tampered"
    with pytest.raises(AttributeError):
        del loaded.preset_id

    # Post-import monkeypatch resilience
    import ivn.irrigation_drill_stackup_qc as core_mod
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(core_mod, "evaluate_irrigation_drill_stackup_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")

    res = _make_guide_result(seat=_research_seat())
    b = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [_passing_stackup_dict()],
        irrigation_vents=[_passing_vent_dict()],
        bone_crest_entries_lps=[(0.0, 0.0, 0.0)],
        kit_stackup_verified=True,
    )
    assert b["status"] == "PASS"
    with pytest.raises(irr_step.IrrigationDrillStackupStepError):
        irr_step.evaluate_guide_result_irrigation_stackup_qc(
            res, [_passing_stackup_dict()], case_tag="850 HU"
        )


# ---------------------------------------------------------------------------
# 7. Real Clinical Demo Bundles (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_key,axis_lps,site_id",
    [
        ("real_lower", (0.0, 0.0, -1.0), "FDI-46"),
        ("real_upper", (0.0, 0.0, 1.0), "FDI-26"),
    ],
)
def test_real_clinical_bundle_irrigation_stackup_qc(case_key, axis_lps, site_id):
    try:
        demo = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")

    midx = reg_step.auto_mesh_index(demo)
    verts = np.asarray(demo.meshes[midx].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 100

    # Anchor production research_stepped_seat sleeve geometry on the real CBCT_LPS arch centroid
    c = tuple(float(x) for x in np.mean(verts, axis=0))
    prm = gp.default_arch_site_params()
    g_preset = gp.load_guide_preset()
    g_val = float(g_preset.value("guide.tube_gap_g_mm"))
    lip_val = float(g_preset.value("guide.lip_width_mm"))
    wall_val = float(g_preset.value("guide.sw_tube_wall_mm"))
    seat = guide_body.seat_spec_bsr(
        prm.sleeve_seat_mm,
        prm.sleeve_channel_mm,
        g_val,
        lip_val,
        opening_side="coronal",
        shoulder_from_bottom_mm=prm.seat_shoulder_mm,
    )
    outer_d = seat.seat_diameter_mm + 2.0 * wall_val  # 6.2 + 5.4 = 11.6 mm
    offset_mm = 3.5

    res = _make_guide_result(
        platform_lps=c,
        axis_lps=axis_lps,
        inner_d=prm.sleeve_channel_mm,
        outer_d=outer_d,
        height_mm=prm.sleeve_height_mm,
        offset_mm=offset_mm,
        seat=seat,
        bore_gap_mm=g_val,
        include_bsr_windows=True,
    )
    md_before = copy.deepcopy(res.metadata)

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-irr-213", kind="guide_body", version=1, state="draft_ai"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    stack = _passing_stackup_dict(coronal_to_crest_mm=prm.sleeve_height_mm + offset_mm)

    # 1) Opus 213-5: Default irrigation_vents=None -> honest IRRIGATION_VENT_MISSING FAIL on real cases
    b_fail = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [stack],
        irrigation_vents=None,
        bone_crest_entries_lps=None,
        kit_stackup_verified=False,
        site_ids=[site_id],
        case_tag=f"irr-{case_key}",
        review_graph=rg,
    )
    assert res.metadata == md_before
    assert (rg.a, rg.log) == rg_snap
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert b_fail["upstream_status"] == "FAIL"
    assert "IRRIGATION_VENT_MISSING" in b_fail["failure_reasons"]
    assert "DRILL_KIT_STACKUP_UNVERIFIED" in b_fail["failure_reasons"]
    assert "BONE_CREST_ASSUMED_AT_PLATFORM" in b_fail["failure_reasons"]
    txt_fail = irr_step.format_irrigation_drill_stackup_qc_status(b_fail)
    lines_fail = _assert_clean_status(txt_fail, expected_lines=3)
    assert ": FAIL ·" in lines_fail[0]
    assert "cửa sổ quan sát" in lines_fail[2]

    # 2) Explicit cooling vent, unverified kit -> UNKNOWN (DRILL_KIT_STACKUP_UNVERIFIED)
    vent = _passing_vent_dict(
        platform_lps=c,
        axis_lps=axis_lps,
        offset_mm=offset_mm,
        r_in=0.5 * seat.channel_diameter_mm,
        r_out=0.5 * outer_d,
    )
    b_unk = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [stack],
        irrigation_vents=[vent],
        bone_crest_entries_lps=[c],
        kit_stackup_verified=False,
        site_ids=[site_id],
        case_tag=f"irr-{case_key}",
        review_graph=rg,
    )
    assert b_unk["upstream_status"] == "PASS"
    assert b_unk["status"] == "UNKNOWN"
    assert b_unk["passed"] is False
    assert b_unk["failure_reasons"] == ("DRILL_KIT_STACKUP_UNVERIFIED",)
    txt_unk = irr_step.format_irrigation_drill_stackup_qc_status(b_unk)
    _assert_clean_status(txt_unk, expected_lines=3)
    assert "UNKNOWN (DRILL_KIT_STACKUP_UNVERIFIED)" in txt_unk

    # 3) Explicit cooling vent + explicit crest + kit_stackup_verified=True -> PASS
    b_pass = irr_step.evaluate_guide_result_irrigation_stackup_qc(
        res,
        [stack],
        irrigation_vents=[vent],
        bone_crest_entries_lps=[c],
        kit_stackup_verified=True,
        site_ids=[site_id],
        case_tag=f"irr-{case_key}",
        review_graph=rg,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["review_mode"] == "draft_ai"
    assert b_pass["requires_doctor_confirmation"] is True
    assert (rg.a, rg.log) == rg_snap
    txt_pass = irr_step.format_irrigation_drill_stackup_qc_status(b_pass)
    _assert_clean_status(txt_pass, expected_lines=3)
    assert ": PASS ·" in txt_pass

"""Wave 26 Slice 6 (#211 ADAPTER-GUIDE-SHRINKAGE-QC): Pure-Python chairside adapter,
hardened zero-echo preset loader, strict ReviewGraph validator & clinical-honesty status
formatter for V2-123 SLA/DLP surgical guide resin shrinkage and ovality QC.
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

from ivn import frames  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.guide import LipSpec, SleeveSpec, place_sleeve  # noqa: E402
from ivn.guide_body import GuideBodyResult, SleeveSeatSpec  # noqa: E402
from ivn.guide_pipeline import GuidePipelineResult  # noqa: E402
from ivn.guide_shrinkage_qc import (  # noqa: E402
    GuidePrintToleranceThresholds,
    GuideResinShrinkageQC,
    ResinShrinkageModelSpec,
)
from ivn.guide_window import GuideWindowResult  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import guide_shrinkage_step as gs_step  # noqa: E402
from ImplantVNLib.logic import real_sample, reg_step  # noqa: E402

_STEP_PATH = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_shrinkage_step.py"
_PRESET_PATH = _REPO_ROOT / "config" / "presets" / "guide_shrinkage_qc_ivn.json"


def _valid_preset_dict() -> dict:
    return json.loads(_PRESET_PATH.read_text(encoding="utf-8"))


def _assert_clean_status(status_txt: str, *, expected_lines: int = 3) -> list[str]:
    assert "/" not in status_txt
    assert "\\" not in status_txt
    assert "\u00b5" not in status_txt
    assert "\u03bc" not in status_txt
    assert ("cali" + "brated") not in status_txt.lower()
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


def _make_guide_result(
    *,
    plans: list[ImplantPlan],
    sleeves: list[SleeveSpec],
    seats: list[SleeveSeatSpec | None],
    thickness_mm: float = 3.0,
    min_thickness_mm: float | None = 2.6,
    offset_mm: float = 0.05,
    spacing_mm: float = 0.25,
    bore_gap_mm: float = 0.2,
    insertion_dir: tuple[float, float, float] | None = (0.0, 0.0, -1.0),
    include_sleeve_sources: bool = True,
    drill_stop_key: bool = False,
    drill_stop_source_none: bool = False,
    extra_md: dict | None = None,
) -> GuidePipelineResult:
    assert len(plans) == len(sleeves) == len(seats)
    placements = [place_sleeve(p, s) for p, s in zip(plans, sleeves)]
    seat_tuple = tuple(seats)
    params = {
        "thickness_mm": thickness_mm,
        "offset_mm": offset_mm,
        "spacing_mm": spacing_mm,
        "bore_gap_mm": bore_gap_mm,
        "undercut": "block",
        "n_sleeves": len(plans),
        "n_windows": 0,
        "seats": [None if st is None else asdict(st) for st in seat_tuple],
    }
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    body = GuideBodyResult(
        vertices=verts,
        faces=faces,
        label="RESEARCH ONLY - NOT FOR CLINICAL USE",
        params=params,
        grid_shape=(4, 4, 4),
        n_vertices_iso=3,
        n_faces_iso=1,
        checks={"min_thickness_mm": thickness_mm if min_thickness_mm is None else min_thickness_mm},
    )
    gw = GuideWindowResult(
        body=body,
        windows=(),
        seats=seat_tuple,
        provenance={},
    )
    md: dict = {
        "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "status": "ESTIMATED",
        "frame": "CBCT_LPS",
        "units": "mm",
        "guide_parameters": copy.deepcopy(params),
        "sleeves": [asdict(pl) for pl in placements],
        "mesh_sha256": "a" * 64,
        "prepared_digest": "b" * 64,
        "guide_preset": "/secret/path/CANARY_PRESET_PATH_999.json",
        "footprint_points_lps": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
    }
    if min_thickness_mm is not None:
        md["min_thickness_mm"] = min_thickness_mm
    if insertion_dir is not None:
        md["insertion"] = {"direction": list(insertion_dir), "passed": True, "eps_mm": 0.05}
    if include_sleeve_sources:
        md["sleeve_sources"] = [
            {
                "catalog_ref": None,
                "source": "explicit",
                "sleeve_ref": None,
                "lip_height": None,
                "seat": None if (drill_stop_source_none or st is None) else asdict(st),
            }
            for st in seat_tuple
        ]
    if drill_stop_key:
        md["drill_stop"] = {"kit_ref": "KIT-DRILL-STOP-01", "catalog_version": "v1"}
    if extra_md:
        md.update(extra_md)
    return GuidePipelineResult(
        guide=gw,
        stl_path=Path("dummy_guide.stl"),
        metadata_path=Path("dummy_metadata.json"),
        metadata=md,
    )


def _two_sleeve_stepped_guide(
    *,
    tilt_deg: float = 0.0,
    min_thickness_mm: float = 2.6,
    insertion_dir: tuple[float, float, float] | None = (0.0, 0.0, -1.0),
    with_lip: bool = False,
) -> GuidePipelineResult:
    rad = math.radians(tilt_deg)
    ax1 = (math.sin(rad), 0.0, -math.cos(rad))
    ax2 = (-math.sin(rad), 0.0, -math.cos(rad))
    p1 = ImplantPlan("standard", 4.0, 10.0, (-12.0, 0.0, 0.0), ax1, "none")
    p2 = ImplantPlan("standard", 4.0, 10.0, (12.0, 0.0, 0.0), ax2, "none")
    lip = LipSpec(13.0, 1.0) if with_lip else None
    # Production research_stepped_seat dimensions (Opus verified facts)
    slv = SleeveSpec(inner_diameter_mm=3.0, outer_diameter_mm=11.6, height_mm=8.0, offset_mm=4.0, lip=lip)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    return _make_guide_result(
        plans=[p1, p2],
        sleeves=[slv, slv],
        seats=[seat, seat],
        min_thickness_mm=min_thickness_mm,
        insertion_dir=insertion_dir,
    )


def _one_sleeve_stepped_guide(
    *,
    drill_stop_key: bool = False,
    drill_stop_source_none: bool = False,
) -> GuidePipelineResult:
    p1 = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    slv = SleeveSpec(inner_diameter_mm=3.0, outer_diameter_mm=11.6, height_mm=8.0, offset_mm=4.0, lip=None)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    return _make_guide_result(
        plans=[p1],
        sleeves=[slv],
        seats=[seat],
        drill_stop_key=drill_stop_key,
        drill_stop_source_none=drill_stop_source_none,
    )


def _se3_transforms_4() -> list[np.ndarray]:
    out: list[np.ndarray] = []
    shifts = (
        (1000.0, -750.0, 620.0),
        (-1120.0, 840.0, -530.0),
        (510.0, 1080.0, -920.0),
        (-680.0, -950.0, 1150.0),
    )
    for seed, shift in zip((2111, 2112, 2113, 2114), shifts):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        out.append(tf)
    return out


def _transform_guide_result(base: GuidePipelineResult, tf: np.ndarray) -> GuidePipelineResult:
    r = tf[:3, :3]
    t = tf[:3, 3]
    md = copy.deepcopy(base.metadata)
    for s_md in md["sleeves"]:
        for pt_key in ("platform_lps", "bottom_center_lps", "top_center_lps", "reference_point_lps"):
            v = r @ np.asarray(s_md[pt_key], dtype=np.float64) + t
            s_md[pt_key] = tuple(float(c) for c in v)
        ax = r @ np.asarray(s_md["axis_lps"], dtype=np.float64)
        s_md["axis_lps"] = tuple(float(c) for c in ax)
    if "insertion" in md and md["insertion"] is not None and md["insertion"].get("direction") is not None:
        idir = r @ np.asarray(md["insertion"]["direction"], dtype=np.float64)
        md["insertion"]["direction"] = [float(c) for c in idir]
    return GuidePipelineResult(
        guide=base.guide,
        stl_path=base.stl_path,
        metadata_path=base.metadata_path,
        metadata=md,
    )


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & Adversarial Zero-Echo Loader Tests (X-1, Trims 1/2/5)
# ---------------------------------------------------------------------------


def test_default_shrinkage_preset_schema_honesty_and_phi_clean() -> None:
    assert gs_step.DEFAULT_GUIDE_SHRINKAGE_QC_PRESET == _PRESET_PATH
    assert _PRESET_PATH.is_file()

    raw_text = _PRESET_PATH.read_text(encoding="utf-8")
    assert ("cali" + "brated") not in raw_text.lower()
    assert ("ce" + "ph" + "vn") not in raw_text.lower()

    raw = _valid_preset_dict()
    assert set(raw.keys()) == gs_step._a211_PRESET_TOP_KEYS
    assert len(raw) == 11
    assert raw["schema_version"] == 1
    assert raw["preset_id"] == "guide_shrinkage_qc_ivn_v1"
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["frame"] == "CBCT_LPS"
    assert raw["units"] == "mm"
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["requires_doctor_confirmation"] is True

    # Trim 2: decorative *_verified_by_default keys removed
    assert set(raw["assumptions"].keys()) == gs_step._a211_PRESET_ASSUMPTIONS_KEYS
    assert "resin_ifu_lot_verified_by_default" not in raw["assumptions"]
    assert "printer_calibration_verified_by_default" not in raw["assumptions"]
    assert raw["assumptions"]["default_precompensated"] is False

    assert set(raw["parameters"].keys()) == gs_step._THRESHOLDS_FIELDS
    assert "/" not in raw["disclaimer_vi"]
    assert "\\" not in raw["disclaimer_vi"]
    assert "\u00b5" not in raw["disclaimer_vi"]
    assert "\u03bc" not in raw["disclaimer_vi"]

    cleaned = validate_clean_identifier(
        raw["disclaimer_vi"],
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )
    assert cleaned == raw["disclaimer_vi"]

    preset = gs_step.load_guide_shrinkage_qc_preset()
    assert type(preset) is gs_step.GuideShrinkageQCPreset
    assert type(preset.thresholds) is GuidePrintToleranceThresholds
    assert preset.resin_profile_id == "SLA_DLP_GUIDE_SHRINK_EST"
    assert preset.xy_shrinkage_percent == pytest.approx(0.4)
    assert preset.z_shrinkage_percent == pytest.approx(0.8)
    assert preset.xy_cure_bleed_mm == pytest.approx(0.02)
    assert preset.z_cure_bleed_mm == pytest.approx(0.03)
    assert preset.default_precompensated is False
    assert preset.thresholds.max_sleeve_bore_radial_error_mm == pytest.approx(0.06)
    assert preset.thresholds.max_sleeve_bore_ovality_mm == pytest.approx(0.05)
    assert preset.thresholds.max_cross_arch_span_drift_mm == pytest.approx(0.20)
    assert preset.thresholds.min_post_cure_wall_thickness_mm == pytest.approx(1.20)
    assert preset.thresholds.max_angular_axis_drift_deg == pytest.approx(0.50)


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return "   "


class _BadPathLikeBytes:
    def __fspath__(self) -> bytes:
        return b"/tmp/CANARY_BYTES_PATH_211.json"


class _BadPathLikeInt:
    def __fspath__(self):
        return 42


class _EvilStr(str):
    pass


@pytest.mark.parametrize(
    "bad_path,expected_code",
    [
        (True, "INVALID_PRESET_PATH"),
        (False, "INVALID_PRESET_PATH"),
        (123, "INVALID_PRESET_PATH"),
        (4.5, "INVALID_PRESET_PATH"),
        (b"/tmp/CANARY.json", "INVALID_PRESET_PATH"),
        (["a"], "INVALID_PRESET_PATH"),
        (_EvilStr("config/presets/guide_shrinkage_qc_ivn.json"), "INVALID_PRESET_PATH"),
        ("", "EMPTY_PRESET_PATH"),
        ("   ", "EMPTY_PRESET_PATH"),
        (_BadPathLikeEmpty(), "EMPTY_PRESET_PATH"),
        (_BadPathLikeBytes(), "INVALID_PRESET_PATH"),
        (_BadPathLikeInt(), "INVALID_PRESET_PATH"),
    ],
)
def test_preset_loader_rejects_bad_paths_zero_echo(bad_path, expected_code: str) -> None:
    with pytest.raises(gs_step.GuideShrinkageStepError) as exc_info:
        gs_step.load_guide_shrinkage_qc_preset(bad_path)
    msg = str(exc_info.value)
    assert expected_code in msg
    assert "CANARY" not in msg
    assert exc_info.value.__cause__ is None


def test_preset_loader_missing_dir_symlinks_size_utf8_and_toctou_zero_echo(tmp_path: Path, monkeypatch) -> None:
    canary = "SECRET_CASE_CANARY_2119"
    missing = tmp_path / canary / "missing_shrink_preset.json"
    with pytest.raises(gs_step.GuideShrinkageStepError) as exc_miss:
        gs_step.load_guide_shrinkage_qc_preset(missing)
    assert canary not in str(exc_miss.value)
    assert "missing_shrink_preset.json" not in str(exc_miss.value)
    assert exc_miss.value.__cause__ is None

    dir_target = tmp_path / "CANARY_DIR_211"
    dir_target.mkdir()
    with pytest.raises(gs_step.GuideShrinkageStepError) as exc_dir:
        gs_step.load_guide_shrinkage_qc_preset(dir_target)
    assert "CANARY_DIR_211" not in str(exc_dir.value)
    assert "NOT_REGULAR_FILE" in str(exc_dir.value)

    # Real preset copy for symlink & TOCTOU probes
    real_file = tmp_path / "valid.json"
    real_file.write_text(_PRESET_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    assert gs_step.load_guide_shrinkage_qc_preset(real_file).preset_id == "guide_shrinkage_qc_ivn_v1"

    # Symlink leaf
    sym_leaf = tmp_path / "CANARY_SYM_LEAF.json"
    sym_leaf.symlink_to(real_file)
    with pytest.raises(gs_step.GuideShrinkageStepError) as exc_sl:
        gs_step.load_guide_shrinkage_qc_preset(sym_leaf)
    assert "SYMLINK_PATH_REJECTED" in str(exc_sl.value)
    assert "CANARY_SYM_LEAF" not in str(exc_sl.value)

    # Symlink parent directory
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    nested = real_dir / "nested.json"
    nested.write_text(_PRESET_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    sym_dir = tmp_path / "CANARY_SYM_DIR"
    sym_dir.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(gs_step.GuideShrinkageStepError) as exc_sd:
        gs_step.load_guide_shrinkage_qc_preset(sym_dir / "nested.json")
    assert "SYMLINK_PATH_REJECTED" in str(exc_sd.value)
    assert "CANARY_SYM_DIR" not in str(exc_sd.value)

    # Oversized > 65536 bytes
    big_file = tmp_path / "CANARY_BIG.json"
    big_file.write_bytes(b" " * 65537)
    with pytest.raises(gs_step.GuideShrinkageStepError) as exc_big:
        gs_step.load_guide_shrinkage_qc_preset(big_file)
    assert "PRESET_FILE_TOO_LARGE" in str(exc_big.value)
    assert "CANARY_BIG" not in str(exc_big.value)

    # Bad UTF-8
    bad_utf8 = tmp_path / "CANARY_BAD_UTF8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(gs_step.GuideShrinkageStepError) as exc_u:
        gs_step.load_guide_shrinkage_qc_preset(bad_utf8)
    assert "INVALID_UTF8" in str(exc_u.value)
    assert "CANARY_BAD_UTF8" not in str(exc_u.value)

    # Simulated TOCTOU: fstat reports swapped inode (st_ino + 1)
    orig_fstat = os.fstat

    def _toctou_fstat(fd: int):
        st = orig_fstat(fd)
        return SimpleNamespace(st_mode=st.st_mode, st_size=st.st_size, st_dev=st.st_dev, st_ino=st.st_ino + 1)

    monkeypatch.setattr(gs_step._a211_os_mod, "fstat", _toctou_fstat)
    with pytest.raises(gs_step.GuideShrinkageStepError) as exc_toctou:
        gs_step.load_guide_shrinkage_qc_preset(real_file)
    assert "INVALID_FILE_DESCRIPTOR" in str(exc_toctou.value)


def test_preset_loader_rejects_json_numeric_schema_and_disclaimer_tampering_zero_echo(tmp_path: Path) -> None:
    # Raw JSON syntax, NaN, Inf, duplicate key, -0.0, non-object
    raw_bad_texts = [
        ("{broken json", "INVALID_JSON_SYNTAX"),
        ("[]", "EXPECTED_JSON_OBJECT"),
        (_PRESET_PATH.read_text(encoding="utf-8").replace("0.4,", "NaN,"), "NON_FINITE_JSON_CONSTANT"),
        (_PRESET_PATH.read_text(encoding="utf-8").replace("0.4,", "Infinity,"), "NON_FINITE_JSON_CONSTANT"),
        (_PRESET_PATH.read_text(encoding="utf-8").replace("0.4,", "-0.0,"), "NEGATIVE_ZERO_REJECTED"),
        (
            _PRESET_PATH.read_text(encoding="utf-8").replace(
                '"schema_version": 1,', '"schema_version": 1, "schema_version": 1,'
            ),
            "DUPLICATE_JSON_KEY",
        ),
    ]
    for idx, (text, code) in enumerate(raw_bad_texts):
        f = tmp_path / f"raw_bad_{idx}.json"
        f.write_text(text, encoding="utf-8")
        with pytest.raises(gs_step.GuideShrinkageStepError) as exc_info:
            gs_step.load_guide_shrinkage_qc_preset(f)
        assert code in str(exc_info.value)

    # Schema & domain mutations
    mutations = [
        ("bad_source", lambda d: d.__setitem__("preset_source", "bsr_observed"), "INVALID_PRESET_SOURCE"),
        ("bad_ver", lambda d: d.__setitem__("schema_version", 2), "UNSUPPORTED_SCHEMA_VERSION"),
        ("bool_ver", lambda d: d.__setitem__("schema_version", True), "UNSUPPORTED_SCHEMA_VERSION"),
        ("bad_frame", lambda d: d.__setitem__("frame", "RAS"), "FRAME_MUST_BE_CBCT_LPS"),
        ("bad_units", lambda d: d.__setitem__("units", "cm"), "UNITS_MUST_BE_MM"),
        ("bad_tier", lambda d: d.__setitem__("evidence_tier", "CLINICAL"), "EVIDENCE_TIER_MUST_BE_ESTIMATED"),
        ("bad_mode", lambda d: d.__setitem__("review_mode", "approved"), "REVIEW_MODE_MUST_BE_DRAFT_AI"),
        ("bad_confirm", lambda d: d.__setitem__("requires_doctor_confirmation", False), "CONFIRMATION_MUST_BE_TRUE"),
        ("extra_top", lambda d: d.__setitem__("extra", 1), "INVALID_TOP_LEVEL_KEYS"),
        ("missing_top", lambda d: d.pop("units"), "INVALID_TOP_LEVEL_KEYS"),
        ("extra_assump", lambda d: d["assumptions"].__setitem__("extra", 1), "INVALID_ASSUMPTIONS_SECTION"),
        ("extra_param", lambda d: d["parameters"].__setitem__("extra", 1), "INVALID_PARAMETERS_SECTION"),
        ("precomp_true", lambda d: d["assumptions"].__setitem__("default_precompensated", True), "DEFAULT_PRECOMPENSATED_MUST_BE_FALSE"),
        ("bool_shrink", lambda d: d["assumptions"].__setitem__("xy_shrinkage_percent", True), "INVALID_NUMERIC_PARAMETER"),
        ("shrink_20", lambda d: d["assumptions"].__setitem__("xy_shrinkage_percent", 20.0), "PARAMETER_OUT_OF_RANGE"),
        ("shrink_neg", lambda d: d["assumptions"].__setitem__("z_shrinkage_percent", -0.1), "PARAMETER_OUT_OF_RANGE"),
        ("bleed_low", lambda d: d["assumptions"].__setitem__("xy_cure_bleed_mm", -0.6), "PARAMETER_OUT_OF_RANGE"),
        ("bleed_high", lambda d: d["assumptions"].__setitem__("z_cure_bleed_mm", 1.1), "PARAMETER_OUT_OF_RANGE"),
        ("wall_zero", lambda d: d["parameters"].__setitem__("min_post_cure_wall_thickness_mm", 0.0), "PARAMETER_OUT_OF_RANGE"),
        ("ang_95", lambda d: d["parameters"].__setitem__("max_angular_axis_drift_deg", 95.0), "PARAMETER_OUT_OF_RANGE"),
        # X-1: Load-time disclaimer validation (zero slash, micro, F06, calibrated, PHI, canary)
        ("disc_slash", lambda d: d.__setitem__("disclaimer_vi", "CANARY SLA/DLP guide"), "INVALID_DISCLAIMER"),
        ("disc_backslash", lambda d: d.__setitem__("disclaimer_vi", "CANARY SLA\\DLP guide"), "INVALID_DISCLAIMER"),
        ("disc_micro_u00b5", lambda d: d.__setitem__("disclaimer_vi", "CANARY 50 \u00b5m guide"), "INVALID_DISCLAIMER"),
        ("disc_micro_u03bc", lambda d: d.__setitem__("disclaimer_vi", "CANARY 50 \u03bcm guide"), "INVALID_DISCLAIMER"),
        ("disc_f06_hu", lambda d: d.__setitem__("disclaimer_vi", "CANARY 850 HU bone"), "INVALID_DISCLAIMER"),
        ("disc_f06_cal", lambda d: d.__setitem__("disclaimer_vi", "CANARY printer " + "cali" + "brated"), "INVALID_DISCLAIMER"),
        ("disc_f06_uncal", lambda d: d.__setitem__("disclaimer_vi", "CANARY printer un" + "cali" + "brated"), "INVALID_DISCLAIMER"),
        ("disc_phi_email", lambda d: d.__setitem__("disclaimer_vi", "CANARY doc@clinic.org"), "INVALID_DISCLAIMER"),
        ("disc_too_long", lambda d: d.__setitem__("disclaimer_vi", "A" * 1025), "INVALID_DISCLAIMER"),
        ("disc_pad", lambda d: d.__setitem__("disclaimer_vi", "  ESTIMATED CANARY  "), "INVALID_DISCLAIMER"),
    ]
    for name, fn, expected_code in mutations:
        d = _valid_preset_dict()
        fn(d)
        f = tmp_path / f"mut_{name}.json"
        f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(gs_step.GuideShrinkageStepError) as exc_info:
            gs_step.load_guide_shrinkage_qc_preset(f)
        msg = str(exc_info.value)
        assert expected_code in msg, f"{name}: got {msg!r}"
        assert "CANARY" not in msg


# ---------------------------------------------------------------------------
# 2. Analytical Math, +-axis Invariance (211-2), SE(3) 1000 mm & X-2/X-7
# ---------------------------------------------------------------------------


def test_analytical_phantom_stepped_plain_lip_and_plus_minus_axis_invariance() -> None:
    # Stepped seat (seat=6.2 -> r0=3.1; outer=11.6 -> collar_wall=2.7; min_thickness=2.6 -> w0=2.6)
    res_stepped = _two_sleeve_stepped_guide(tilt_deg=20.0, min_thickness_mm=2.6, with_lip=True)
    md_before = copy.deepcopy(res_stepped.metadata)

    spec = ResinShrinkageModelSpec(
        resin_profile_id="FORM_SG_LOT_2026",
        xy_shrinkage_percent=0.4,
        z_shrinkage_percent=0.8,
        xy_cure_bleed_mm=0.02,
        z_cure_bleed_mm=0.03,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    b = gs_step.evaluate_guide_result_shrinkage_qc(
        res_stepped,
        verified_model_spec=spec,
        printer_calibration_verified=True,
        resin_ifu_lot_verified=True,
        build_normal_lps=(0.0, 0.0, 1.0),
        case_tag="phantom_211_stepped",
    )
    # X-7: result.metadata 100% untouched & zero metadata subtree leaks
    assert res_stepped.metadata == md_before
    dumped = json.dumps(b["diagnostics"], allow_nan=False, ensure_ascii=False)
    for forbidden_tok in ("CANARY_PRESET_PATH_999", "a" * 64, "b" * 64, "footprint_points_lps"):
        assert forbidden_tok not in dumped
        assert forbidden_tok not in repr(b)

    assert b["status"] == "PASS"
    assert b["passed"] is True
    assert b["upstream_status"] == "PASS"
    assert b["failure_reasons"] == ()
    assert b["adapter_reasons"] == ()
    assert b["qc"].printer_calibration_verified is False
    assert b["diagnostics"]["printer_calibration_verified"] is False
    assert b["caller_attested_printer_calibration"] is True
    assert b["caller_attested_resin_ifu_lot"] is True
    assert b["review_mode"] == "draft_ai"
    assert b["requires_doctor_confirmation"] is True

    # Analytical verification for tilted sleeve geometry & cross-arch span:
    # place_sleeve sets center = P - (offset + h/2) * a = P - 8.0 * a.
    # With P = (+-12, 0, 0) and a = (-+sin(20 deg), 0, -cos(20 deg)),
    # exact span = 24.0 + 16.0 * sin(20 deg) in XY plane (perp to build normal Z).
    qc: GuideResinShrinkageQC = b["qc"]
    assert qc.sleeves[0].nominal_bore_radius_mm == pytest.approx(3.1, abs=1e-12)
    assert qc.sleeves[0].nominal_wall_thickness_mm == pytest.approx(2.6, abs=1e-12)
    # 211-2: axis_lps stored as platform -> apex (z < 0), NOT negated!
    assert qc.sleeves[0].axis_lps[2] < 0.0
    assert qc.sleeves[0].axis_lps == pytest.approx(res_stepped.metadata["sleeves"][0]["axis_lps"], abs=1e-12)
    expected_span = 24.0 + 16.0 * math.sin(math.radians(20.0))
    expected_drift = expected_span * 0.004
    assert b["diagnostics"]["metrics"]["max_nominal_cross_arch_span_mm"] == pytest.approx(expected_span, abs=1e-12)
    assert b["diagnostics"]["metrics"]["max_cross_arch_span_drift_mm"] == pytest.approx(expected_drift, abs=1e-12)

    # 211-2: +-axis invariance test (flip axis_lps sign -> all scalar metrics identical!)
    res_flipped = copy.deepcopy(res_stepped)
    for s_md in res_flipped.metadata["sleeves"]:
        ax = s_md["axis_lps"]
        s_md["axis_lps"] = (-ax[0], -ax[1], -ax[2])
    b_flip = gs_step.evaluate_guide_result_shrinkage_qc(
        res_flipped,
        verified_model_spec=spec,
        printer_calibration_verified=True,
        resin_ifu_lot_verified=True,
        build_normal_lps=(0.0, 0.0, 1.0),
        case_tag="phantom_211_stepped",
    )
    assert b_flip["status"] == b["status"]
    for mk, mv in b["diagnostics"]["metrics"].items():
        assert b_flip["diagnostics"]["metrics"][mk] == pytest.approx(mv, abs=1e-13)
    for row_a, row_b in zip(b["diagnostics"]["per_sleeve"], b_flip["diagnostics"]["per_sleeve"]):
        for fk in (
            "tilt_to_build_normal_deg",
            "nominal_bore_radius_mm",
            "cured_bore_min_radius_mm",
            "cured_bore_max_radius_mm",
            "bore_radial_error_mm",
            "bore_ovality_mm",
            "nominal_wall_thickness_mm",
            "post_cure_min_wall_thickness_mm",
            "axis_angular_drift_deg",
        ):
            assert row_b[fk] == pytest.approx(row_a[fk], abs=1e-13)

    # Plain bore (seats = [None, None]): bore_d = inner_d + bore_gap = 3.0 + 0.2 = 3.2 -> r0 = 1.6
    # collar_wall = 0.5*(7.0 - 3.2) = 1.9; min_thickness_mm absent -> falls back to gp["thickness_mm"] = 3.0 -> w0 = 1.9
    p1 = ImplantPlan("standard", 4.0, 10.0, (-10.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    p2 = ImplantPlan("standard", 4.0, 10.0, (10.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    slv_plain = SleeveSpec(inner_diameter_mm=3.0, outer_diameter_mm=7.0, height_mm=6.0, offset_mm=3.0, lip=None)
    res_plain = _make_guide_result(
        plans=[p1, p2],
        sleeves=[slv_plain, slv_plain],
        seats=[None, None],
        thickness_mm=3.0,
        min_thickness_mm=None,
        bore_gap_mm=0.2,
    )
    b_plain = gs_step.evaluate_guide_result_shrinkage_qc(
        res_plain,
        verified_model_spec=spec,
        printer_calibration_verified=True,
        resin_ifu_lot_verified=True,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b_plain["qc"].sleeves[0].nominal_bore_radius_mm == pytest.approx(1.6, abs=1e-12)
    assert b_plain["qc"].sleeves[0].nominal_wall_thickness_mm == pytest.approx(1.9, abs=1e-12)
    assert b_plain["status"] == "PASS"


def test_se3_1000mm_invariance_explicit_and_assumed_build_normal() -> None:
    base = _two_sleeve_stepped_guide(tilt_deg=18.0, min_thickness_mm=2.5)
    base_no_ins = _two_sleeve_stepped_guide(tilt_deg=18.0, min_thickness_mm=2.5, insertion_dir=None)
    spec_base = ResinShrinkageModelSpec("SG_SE3_TEST", 0.4, 0.9, 0.02, 0.03, (0.0, 0.0, 1.0))

    ref_exp = gs_step.evaluate_guide_result_shrinkage_qc(
        base,
        verified_model_spec=spec_base,
        printer_calibration_verified=True,
        resin_ifu_lot_verified=True,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    ref_ins = gs_step.evaluate_guide_result_shrinkage_qc(base)
    ref_mean = gs_step.evaluate_guide_result_shrinkage_qc(base_no_ins)

    for tf in _se3_transforms_4():
        r = tf[:3, :3]
        bn_rot = tuple(float(c) for c in (r @ np.array([0.0, 0.0, 1.0])))
        spec_rot = ResinShrinkageModelSpec("SG_SE3_TEST", 0.4, 0.9, 0.02, 0.03, bn_rot)

        # 1) Explicit rotated build_normal_lps
        got_exp = gs_step.evaluate_guide_result_shrinkage_qc(
            _transform_guide_result(base, tf),
            verified_model_spec=spec_rot,
            printer_calibration_verified=True,
            resin_ifu_lot_verified=True,
            build_normal_lps=bn_rot,
        )
        assert got_exp["status"] == ref_exp["status"]
        for mk, mv in ref_exp["diagnostics"]["metrics"].items():
            assert abs(got_exp["diagnostics"]["metrics"][mk] - mv) < 1e-10

        # 2) Assumed build_normal_lps from -insertion.direction
        got_ins = gs_step.evaluate_guide_result_shrinkage_qc(_transform_guide_result(base, tf))
        assert got_ins["status"] == ref_ins["status"]
        for mk, mv in ref_ins["diagnostics"]["metrics"].items():
            assert abs(got_ins["diagnostics"]["metrics"][mk] - mv) < 1e-10

        # 3) Assumed build_normal_lps from mean(-axis_lps) when insertion absent
        got_mean = gs_step.evaluate_guide_result_shrinkage_qc(_transform_guide_result(base_no_ins, tf))
        assert got_mean["status"] == ref_mean["status"]
        for mk, mv in ref_mean["diagnostics"]["metrics"].items():
            assert abs(got_mean["diagnostics"]["metrics"][mk] - mv) < 1e-10


def test_x2_metadata_structure_and_degenerate_geometry_rejected() -> None:
    base = _two_sleeve_stepped_guide()

    # sleeves must be exact list (not tuple)
    r_tuple = copy.deepcopy(base)
    r_tuple.metadata["sleeves"] = tuple(r_tuple.metadata["sleeves"])
    with pytest.raises(gs_step.GuideShrinkageStepError, match="COUNT_OR_TYPE_MISMATCH"):
        gs_step.evaluate_guide_result_shrinkage_qc(r_tuple)

    # Extra key in md["sleeves"][0]
    r_extra = copy.deepcopy(base)
    r_extra.metadata["sleeves"][0]["inner_diameter_mm"] = 3.0
    with pytest.raises(gs_step.GuideShrinkageStepError, match="INVALID_PLACEMENT_ENTRY"):
        gs_step.evaluate_guide_result_shrinkage_qc(r_extra)

    # Missing nested sleeve key
    r_nested = copy.deepcopy(base)
    del r_nested.metadata["sleeves"][0]["sleeve"]["offset_mm"]
    with pytest.raises(gs_step.GuideShrinkageStepError, match="INVALID_SLEEVE_SPEC_ENTRY"):
        gs_step.evaluate_guide_result_shrinkage_qc(r_nested)

    # Mismatched seat_diameter_mm between guide.seats and gp["seats"]
    r_seat = copy.deepcopy(base)
    r_seat.metadata["guide_parameters"]["seats"][0]["seat_diameter_mm"] = 6.8
    with pytest.raises(gs_step.GuideShrinkageStepError, match="SEAT_PARAMETER_MISMATCH"):
        gs_step.evaluate_guide_result_shrinkage_qc(r_seat)

    # Non-positive collar wall (outer_diameter <= seat_diameter)
    r_wall = copy.deepcopy(base)
    r_wall.metadata["sleeves"][0]["sleeve"]["outer_diameter_mm"] = 6.2
    with pytest.raises(gs_step.GuideShrinkageStepError, match="NON_POSITIVE_COLLAR_WALL"):
        gs_step.evaluate_guide_result_shrinkage_qc(r_wall)

    # Coincident sleeve centers
    r_coin = copy.deepcopy(base)
    r_coin.metadata["sleeves"][1]["bottom_center_lps"] = r_coin.metadata["sleeves"][0]["bottom_center_lps"]
    r_coin.metadata["sleeves"][1]["top_center_lps"] = r_coin.metadata["sleeves"][0]["top_center_lps"]
    with pytest.raises(gs_step.GuideShrinkageStepError, match="COINCIDENT_SLEEVE_CENTERS"):
        gs_step.evaluate_guide_result_shrinkage_qc(r_coin)

    # Opposing sleeve axes with no insertion.direction -> mean norm == 0 < 1e-6 -> DEGENERATE_MEAN_AXIS
    p1 = ImplantPlan("standard", 4.0, 10.0, (-10.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    p2 = ImplantPlan("standard", 4.0, 10.0, (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none")
    slv = SleeveSpec(3.0, 11.6, 8.0, 4.0, None)
    r_opp = _make_guide_result(
        plans=[p1, p2], sleeves=[slv, slv], seats=[None, None], insertion_dir=None
    )
    with pytest.raises(gs_step.GuideShrinkageStepError, match="DEGENERATE_MEAN_AXIS"):
        gs_step.evaluate_guide_result_shrinkage_qc(r_opp)


# ---------------------------------------------------------------------------
# 3. Drill-Stop Non-Raising UNKNOWN (X-3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["drill_stop_key", "seat_source_none"])
def test_x3_drill_stop_returns_non_raising_unknown_and_formats_cleanly(mode: str) -> None:
    res = _one_sleeve_stepped_guide(
        drill_stop_key=(mode == "drill_stop_key"),
        drill_stop_source_none=(mode == "seat_source_none"),
    )
    md_before = copy.deepcopy(res.metadata)

    rg = ReviewGraph()
    rg.add(Artifact("guide_ds_211", "mesh"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    b = gs_step.evaluate_guide_result_shrinkage_qc(res, review_graph=rg)
    assert res.metadata == md_before
    assert (rg.a, rg.log) == rg_snap

    assert b["drill_stop_detected"] is True
    assert b["status"] == "UNKNOWN"
    assert b["passed"] is False
    assert b["upstream_status"] is None
    assert b["qc"] is None
    assert b["diagnostics"] is None
    assert b["failure_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    assert b["adapter_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    assert b["review_mode"] == "draft_ai"
    assert b["requires_doctor_confirmation"] is True
    assert b["review_graph_attached"] is True
    assert b["review_graph_mutated"] is False

    txt = gs_step.format_guide_shrinkage_qc_status(b)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert "UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)" in lines[0]
    assert "QC_UNAVAILABLE" not in txt

    # Tampered drill-stop bundle fails closed to UNKNOWN (QC_UNAVAILABLE)
    tampered = dict(b, status="PASS", passed=True)
    assert "UNKNOWN (QC_UNAVAILABLE)" in gs_step.format_guide_shrinkage_qc_status(tampered)

    # Spoofed ReviewGraph subclass MUST still be rejected even on drill-stop path!
    class _SpoofedRG(ReviewGraph):
        pass

    with pytest.raises(gs_step.GuideShrinkageStepError, match="review_graph"):
        gs_step.evaluate_guide_result_shrinkage_qc(res, review_graph=_SpoofedRG())


# ---------------------------------------------------------------------------
# 4. Rule 5 Clinical Honesty, Flags, Anti-Forgery, Single-Anchor, Formatter (X-4, X-5, 211-3, 211-4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_flag", [1, 0, np.bool_(True), np.bool_(False), "true", []])
def test_x4_strict_bool_flag_types_rejected(bad_flag) -> None:
    res = _two_sleeve_stepped_guide()
    spec = ResinShrinkageModelSpec("SG_FLAG", 0.3, 0.5, 0.01, 0.02, (0.0, 0.0, 1.0))

    with pytest.raises(gs_step.GuideShrinkageStepError, match="INVALID_FLAG_TYPE"):
        gs_step.evaluate_guide_result_shrinkage_qc(
            res, verified_model_spec=spec, printer_calibration_verified=bad_flag
        )
    with pytest.raises(gs_step.GuideShrinkageStepError, match="INVALID_FLAG_TYPE"):
        gs_step.evaluate_guide_result_shrinkage_qc(
            res, verified_model_spec=spec, resin_ifu_lot_verified=bad_flag
        )
    with pytest.raises(gs_step.GuideShrinkageStepError, match="INVALID_FLAG_TYPE"):
        gs_step.evaluate_guide_result_shrinkage_qc(
            res, verified_model_spec=spec, precompensated=bad_flag
        )


def test_rule5_anti_forgery_single_anchor_build_normal_precomp_and_fail_preservation() -> None:
    res_2 = _two_sleeve_stepped_guide(min_thickness_mm=2.6)
    res_1 = _one_sleeve_stepped_guide()
    good_spec = ResinShrinkageModelSpec("SG_VERIFIED_LOT_1", 0.3, 0.5, 0.01, 0.02, (0.0, 0.0, 1.0))
    bad_spec = ResinShrinkageModelSpec("SG_EXCESS_SHRINK", 3.0, 5.0, 0.08, 0.08, (0.0, 0.0, 1.0))

    # 211-3 & 211-4: Anti-forgery without verified_model_spec
    for kwargs in (
        {"printer_calibration_verified": True},
        {"resin_ifu_lot_verified": True},
        {"printer_calibration_verified": True, "resin_ifu_lot_verified": True},
        {"precompensated": True},
    ):
        with pytest.raises(gs_step.GuideShrinkageStepError, match="VERIFIED_MODEL_SPEC_REQUIRED"):
            gs_step.evaluate_guide_result_shrinkage_qc(res_2, **kwargs)

    # Subclass / bogus verified_model_spec rejected
    with pytest.raises(gs_step.GuideShrinkageStepError, match="INVALID_MODEL_SPEC"):
        gs_step.evaluate_guide_result_shrinkage_qc(
            res_2, verified_model_spec={"resin_profile_id": "X"}, printer_calibration_verified=True
        )

    # 211-3: 1-sleeve guide -> CROSS_ARCH_SPAN_SINGLE_ANCHOR downgrades PASS -> UNKNOWN even when flags True
    b_single = gs_step.evaluate_guide_result_shrinkage_qc(
        res_1,
        verified_model_spec=good_spec,
        printer_calibration_verified=True,
        resin_ifu_lot_verified=True,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b_single["upstream_status"] == "PASS"
    assert b_single["status"] == "UNKNOWN"
    assert b_single["passed"] is False
    assert b_single["failure_reasons"] == ("CROSS_ARCH_SPAN_SINGLE_ANCHOR",)
    assert b_single["adapter_reasons"] == ("CROSS_ARCH_SPAN_SINGLE_ANCHOR",)
    assert b_single["diagnostics"]["status"] == "PASS"  # upstream diag untouched!
    assert "UNKNOWN (CROSS_ARCH_SPAN_SINGLE_ANCHOR)" in gs_step.format_guide_shrinkage_qc_status(b_single)

    # 211-3: 2-sleeve guide with build_normal_lps=None -> BUILD_NORMAL_ASSUMED downgrades PASS -> UNKNOWN
    b_bn = gs_step.evaluate_guide_result_shrinkage_qc(
        res_2,
        verified_model_spec=good_spec,
        printer_calibration_verified=True,
        resin_ifu_lot_verified=True,
        build_normal_lps=None,
    )
    assert b_bn["upstream_status"] == "PASS"
    assert b_bn["status"] == "UNKNOWN"
    assert b_bn["passed"] is False
    assert b_bn["build_normal_assumed"] is True
    assert b_bn["failure_reasons"] == ("BUILD_NORMAL_ASSUMED",)
    assert "UNKNOWN (BUILD_NORMAL_ASSUMED)" in gs_step.format_guide_shrinkage_qc_status(b_bn)

    # 211-4: precompensated=True WITH verified_model_spec works and zeroes linear shrinkage drift
    b_pre = gs_step.evaluate_guide_result_shrinkage_qc(
        res_2,
        verified_model_spec=good_spec,
        precompensated=True,
        printer_calibration_verified=True,
        resin_ifu_lot_verified=True,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b_pre["precompensated"] is True
    assert b_pre["status"] == "PASS"
    assert b_pre["diagnostics"]["metrics"]["max_cross_arch_span_drift_mm"] == 0.0
    txt_pre = gs_step.format_guide_shrinkage_qc_status(b_pre)
    _assert_clean_status(txt_pre)
    assert "đã bù tỷ lệ trước in" in txt_pre

    # X-5: Upstream FAIL preserved + adapter reasons appended in order without rewriting diag
    b_fail_unver = gs_step.evaluate_guide_result_shrinkage_qc(
        res_2,
        verified_model_spec=bad_spec,
        printer_calibration_verified=False,
        resin_ifu_lot_verified=False,
        build_normal_lps=None,
    )
    assert b_fail_unver["upstream_status"] == "FAIL"
    assert b_fail_unver["status"] == "FAIL"
    assert b_fail_unver["passed"] is False
    assert b_fail_unver["diagnostics"]["status"] == "FAIL"
    assert "PRINTER_CALIBRATION_UNVERIFIED" not in b_fail_unver["diagnostics"]["failure_reasons"]
    assert b_fail_unver["failure_reasons"] == (
        *b_fail_unver["diagnostics"]["failure_reasons"],
        "PRINTER_CALIBRATION_UNVERIFIED",
        "RESIN_IFU_LOT_UNVERIFIED",
        "BUILD_NORMAL_ASSUMED",
    )
    txt_fail = gs_step.format_guide_shrinkage_qc_status(b_fail_unver)
    _assert_clean_status(txt_fail)
    assert ": FAIL ·" in txt_fail


def test_formatter_fail_closed_on_tampered_bundles_zero_echo() -> None:
    res_2 = _two_sleeve_stepped_guide()
    b_unk = gs_step.evaluate_guide_result_shrinkage_qc(res_2)
    assert "QC_UNAVAILABLE" not in gs_step.format_guide_shrinkage_qc_status(b_unk)

    # None & error_code
    for out in (
        gs_step.format_guide_shrinkage_qc_status(None),
        gs_step.format_guide_shrinkage_qc_status(b_unk, error_code="CANARY_ERR_999"),
    ):
        assert "UNKNOWN (QC_UNAVAILABLE)" in out
        assert "CANARY_ERR_999" not in out

    tamper_cases = [
        lambda b: b.update(status="PASS", passed=True, failure_reasons=(), adapter_reasons=()),
        lambda b: b.update(passed=True),
        lambda b: b.update(caller_attested_printer_calibration=True),
        lambda b: b.update(build_normal_assumed=False),
        lambda b: b.update(review_mode="approved"),
        lambda b: b.update(requires_doctor_confirmation=False),
        lambda b: b.update(disclaimer_vi="CANARY 850 HU"),
        lambda b: b.update(resin_profile_id="CANARY_BAD/SLASH"),
        lambda b: b["diagnostics"].__setitem__("printer_calibration_verified", True),
        lambda b: b["diagnostics"].__setitem__("status", "FAIL"),
        lambda b: b["diagnostics"]["metrics"].__setitem__("max_bore_radial_error_mm", float("nan")),
        lambda b: b.update(drill_stop_detected=True),
    ]
    for mutate in tamper_cases:
        cand = copy.deepcopy(b_unk)
        mutate(cand)
        out = gs_step.format_guide_shrinkage_qc_status(cand)
        assert "UNKNOWN (QC_UNAVAILABLE)" in out
        assert "CANARY" not in out


# ---------------------------------------------------------------------------
# 5. Strict ReviewGraph Validator (X-8, 211-1)
# ---------------------------------------------------------------------------


def test_strict_review_graph_validation_closes_subclass_and_layout_gaps() -> None:
    res = _two_sleeve_stepped_guide()
    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("guide_mesh", "mesh", depends_on=["cbct_vol"]))
    snap = copy.deepcopy((rg.a, rg.log))

    b = gs_step.evaluate_guide_result_shrinkage_qc(res, review_graph=rg)
    assert b["review_graph_attached"] is True
    assert b["review_graph_mutated"] is False
    assert b["diagnostics"]["review_graph_attached"] is True
    assert b["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap

    # Subclass spoof rejected (closes guide_shrinkage_step.py:395 isinstance gap!)
    class _SpoofedRG(ReviewGraph):
        pass

    with pytest.raises(gs_step.GuideShrinkageStepError, match="review_graph"):
        gs_step.evaluate_guide_result_shrinkage_qc(res, review_graph=_SpoofedRG())

    # Corrupted graph storage rejected
    bad_rg = ReviewGraph()
    object.__getattribute__(bad_rg, "__dict__")["_graph_nonce"] = "NOT_A_VALID_NONCE"
    with pytest.raises(gs_step.GuideShrinkageStepError, match="review_graph: INVALID_METADATA"):
        gs_step.evaluate_guide_result_shrinkage_qc(res, review_graph=bad_rg)

    # Class-layout tamper detected even when review_graph=None (Opus 211-1)
    setattr(ReviewGraph, "_evil_probe_attr_211", 123)
    try:
        with pytest.raises(gs_step.GuideShrinkageStepError, match="INVALID_CLASS_MEMBER"):
            gs_step.evaluate_guide_result_shrinkage_qc(res, review_graph=None)
    finally:
        delattr(ReviewGraph, "_evil_probe_attr_211")


# ---------------------------------------------------------------------------
# 6. Py3.9 AST, Hard re Lock (X-6), Standalone Load & Monkeypatch Resilience
# ---------------------------------------------------------------------------


def test_py39_ast_zero_re_lock_standalone_load_and_monkeypatch_resilience(monkeypatch) -> None:
    step_src = _STEP_PATH.read_text(encoding="utf-8")
    test_src = Path(__file__).resolve().read_text(encoding="utf-8")

    # Python 3.9 AST parse clean on both step module and test module
    step_tree = ast.parse(step_src, filename=str(_STEP_PATH), feature_version=(3, 9))
    ast.parse(test_src, filename=str(Path(__file__).resolve()), feature_version=(3, 9))

    # Hard locks (test_v2_123:1249-1253 & Opus X-6)
    assert "re" not in gs_step.__dict__
    assert "import re" not in step_src
    assert "re.compile" not in step_src
    assert "from ivn.phi_f06_guard import" in step_src
    assert ("ce" + "ph" + "vn") not in step_src.lower()
    appended_src = "\n".join(step_src.splitlines()[673:])
    assert ("cali" + "brated") not in appended_src.lower()

    # Zero duplicate top-level defs/classes
    top_names: list[str] = []
    for node in step_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_names.append(node.name)
    assert len(top_names) == len(set(top_names)), f"Duplicate top-level defs: {top_names}"

    # Zero imports starting with 're', zero relative imports, zero Slicer/Qt/VTK imports
    imported_roots: set[str] = set()
    for node in ast.walk(step_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imported_roots.add(root)
                assert not root.startswith("re")
                if alias.asname:
                    assert not alias.asname.startswith("re")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            if node.module:
                root = node.module.split(".")[0]
                imported_roots.add(root)
                assert not root.startswith("re")
            for alias in node.names:
                assert not alias.name.startswith("re")
                if alias.asname:
                    assert not alias.asname.startswith("re")
    assert "re" not in imported_roots
    assert imported_roots.isdisjoint({"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"})

    # All 5 new exports present in __all__
    for pub_name in (
        "DEFAULT_GUIDE_SHRINKAGE_QC_PRESET",
        "GuideShrinkageQCPreset",
        "load_guide_shrinkage_qc_preset",
        "evaluate_guide_result_shrinkage_qc",
        "format_guide_shrinkage_qc_status",
    ):
        assert pub_name in gs_step.__all__
        assert hasattr(gs_step, pub_name)

    # Standalone importlib load WITHOUT registering in sys.modules (pre-audit P1 fix:
    # from __future__ import annotations + @dataclass would crash on sys.modules[modname] is None)
    unreg_name = "_standalone_gs_211_unregistered"
    assert unreg_name not in sys.modules
    spec_il = importlib.util.spec_from_file_location(unreg_name, _STEP_PATH)
    assert spec_il is not None and spec_il.loader is not None
    mod = importlib.util.module_from_spec(spec_il)
    spec_il.loader.exec_module(mod)
    assert unreg_name not in sys.modules
    assert "re" not in mod.__dict__
    loaded_a = mod.load_guide_shrinkage_qc_preset()
    loaded_b = mod.load_guide_shrinkage_qc_preset()
    assert loaded_a.preset_id == "guide_shrinkage_qc_ivn_v1"
    assert loaded_a == loaded_b
    assert hash(loaded_a) == hash(loaded_b)
    assert loaded_a != object()
    assert "GuideShrinkageQCPreset(" in repr(loaded_a)
    assert not hasattr(loaded_a, "__dict__")
    with pytest.raises(AttributeError):
        loaded_a.preset_id = "mutated"
    with pytest.raises(AttributeError):
        del loaded_a.preset_id

    # Post-import monkeypatch resilience
    import ivn.guide_shrinkage_qc as gsqc_mod
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(gsqc_mod, "evaluate_guide_resin_shrinkage_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")

    res = _two_sleeve_stepped_guide()
    b_res = gs_step.evaluate_guide_result_shrinkage_qc(res)
    assert b_res["status"] == "UNKNOWN"
    with pytest.raises(gs_step.GuideShrinkageStepError):
        gs_step.evaluate_guide_result_shrinkage_qc(res, case_tag="850 HU")


# ---------------------------------------------------------------------------
# 7. Real Anonymized BlueSky Demo Bundles (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_key,axis_lps,build_normal_lps",
    [
        ("real_lower", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)),
        ("real_upper", (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)),
    ],
)
def test_real_clinical_bundle_shrinkage_qc_end_to_end(
    case_key: str,
    axis_lps: tuple[float, float, float],
    build_normal_lps: tuple[float, float, float],
) -> None:
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")

    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] >= 1000

    # Derive real CBCT_LPS arch-anchored bilateral platforms (2-sleeve) & single site (1-sleeve)
    c_left = tuple(float(v) for v in verts[int(np.argmin(verts[:, 0]))])
    c_right = tuple(float(v) for v in verts[int(np.argmax(verts[:, 0]))])
    span_mm = math.dist(c_left, c_right)
    assert span_mm > 20.0

    slv = SleeveSpec(inner_diameter_mm=3.0, outer_diameter_mm=11.6, height_mm=8.0, offset_mm=4.0, lip=None)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)

    # 1) Real-coordinate 2-sleeve stepped guide
    res_2 = _make_guide_result(
        plans=[
            ImplantPlan("standard", 4.0, 10.0, c_left, axis_lps, "none"),
            ImplantPlan("standard", 4.0, 10.0, c_right, axis_lps, "none"),
        ],
        sleeves=[slv, slv],
        seats=[seat, seat],
        min_thickness_mm=2.5,
        insertion_dir=axis_lps,
    )
    md2_before = copy.deepcopy(res_2.metadata)

    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}-guide-211", "mesh"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    # Default (unverified, assumed build normal) -> FAIL or UNKNOWN (never PASS!)
    b_def = gs_step.evaluate_guide_result_shrinkage_qc(
        res_2, case_tag=f"shrink-{case_key}", review_graph=rg
    )
    assert res_2.metadata == md2_before
    assert (rg.a, rg.log) == rg_snap
    assert b_def["passed"] is False
    assert b_def["status"] in ("UNKNOWN", "FAIL")
    assert "PRINTER_CALIBRATION_UNVERIFIED" in b_def["failure_reasons"]
    assert "RESIN_IFU_LOT_UNVERIFIED" in b_def["failure_reasons"]
    assert "BUILD_NORMAL_ASSUMED" in b_def["failure_reasons"]
    txt_def = gs_step.format_guide_shrinkage_qc_status(b_def)
    _assert_clean_status(txt_def)

    # Verified low-shrinkage resin with explicit build normal -> PASS
    low_spec = ResinShrinkageModelSpec(
        f"SG_LOT_{case_key.upper()}", 0.2, 0.3, 0.01, 0.01, build_normal_lps
    )
    b_pass = gs_step.evaluate_guide_result_shrinkage_qc(
        res_2,
        verified_model_spec=low_spec,
        printer_calibration_verified=True,
        resin_ifu_lot_verified=True,
        build_normal_lps=build_normal_lps,
        case_tag=f"shrink-{case_key}",
        review_graph=rg,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["qc"].printer_calibration_verified is False
    assert b_pass["diagnostics"]["metrics"]["max_nominal_cross_arch_span_mm"] == pytest.approx(span_mm, abs=1e-9)
    assert (rg.a, rg.log) == rg_snap
    txt_pass = gs_step.format_guide_shrinkage_qc_status(b_pass)
    _assert_clean_status(txt_pass)
    assert ": PASS ·" in txt_pass

    # 2) Single-implant stepped guide on real arch -> CROSS_ARCH_SPAN_SINGLE_ANCHOR even when verified
    res_1 = _make_guide_result(
        plans=[ImplantPlan("standard", 4.0, 10.0, c_left, axis_lps, "none")],
        sleeves=[slv],
        seats=[seat],
        min_thickness_mm=2.5,
        insertion_dir=axis_lps,
    )
    b_1 = gs_step.evaluate_guide_result_shrinkage_qc(
        res_1,
        verified_model_spec=low_spec,
        printer_calibration_verified=True,
        resin_ifu_lot_verified=True,
        build_normal_lps=build_normal_lps,
        case_tag=f"shrink-1-{case_key}",
    )
    assert b_1["status"] == "UNKNOWN"
    assert b_1["failure_reasons"] == ("CROSS_ARCH_SPAN_SINGLE_ANCHOR",)
    _assert_clean_status(gs_step.format_guide_shrinkage_qc_status(b_1))

    # 3) Drill-stop guide on real arch -> non-raising UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)
    res_ds = _make_guide_result(
        plans=[ImplantPlan("standard", 4.0, 10.0, c_left, axis_lps, "none")],
        sleeves=[slv],
        seats=[seat],
        min_thickness_mm=2.5,
        insertion_dir=axis_lps,
        drill_stop_key=True,
        drill_stop_source_none=True,
    )
    b_ds = gs_step.evaluate_guide_result_shrinkage_qc(res_ds, case_tag=f"shrink-ds-{case_key}")
    assert b_ds["status"] == "UNKNOWN"
    assert b_ds["failure_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    txt_ds = gs_step.format_guide_shrinkage_qc_status(b_ds)
    _assert_clean_status(txt_ds)
    assert "DRILL_STOP_HOUSING_NOT_MODELED" in txt_ds

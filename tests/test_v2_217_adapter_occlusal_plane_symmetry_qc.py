"""Wave 27 (#217 ADAPTER-OCCLUSAL-PLANE-SYMMETRY-QC) test suite.

Covers:
- Append-only / Py3.9 AST / zero raw ``import re`` / zero ``@dataclass`` locks (X-1).
- Unregistered ``spec_from_file_location`` standalone safety (X-1).
- Hardened zero-echo preset loader (symlinks, TOCTOU, size, UTF-8, NaN, -0.0, F06/PHI).
- Rule-5 downgrade matrix, FAIL preservation & assumption disclosure (X-5, 217-1, 217-2).
- Unbiased contralateral-pair origin vs AABB fallback (217-2) and maxilla/mandible s_sign (217-3).
- Closed reason display & verified-FAIL static fallback for all 9 upstream reasons (X-2).
- Formatter tamper verification, fabricated-midline ``chưa đo`` guard (X-4, 217-1), F06 cleanliness.
- ``ReviewGraph`` immutability, monkeypatch immunity, and ``real_lower`` / ``real_upper`` smoke.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pytest

from ivn.occlusal_plane_symmetry_qc import (
    ArchLandmarkPointSpec,
    CranialReferenceFrameSpec,
    DentalMidlineSpec,
    OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS,
    OcclusalPlaneSymmetryQC,
    OcclusalPlaneSymmetryThresholds,
    _check_identifier_markers,
)
from ivn.phi_f06_guard import validate_clean_identifier
from ivn.review import Artifact, ReviewGraph

import ImplantVNLib.logic.occlusal_plane_symmetry_step as step_mod
from ImplantVNLib.logic.occlusal_plane_symmetry_step import (
    DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET,
    OcclusalPlaneSymmetryQCPreset,
    OcclusalPlaneSymmetryStepError,
    evaluate_chairside_occlusal_plane_symmetry_qc,
    format_occlusal_plane_symmetry_qc_status,
    load_occlusal_plane_symmetry_qc_preset,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STEP_PATH = (
    _REPO_ROOT
    / "slicer"
    / "ImplantVN"
    / "ImplantVNLib"
    / "logic"
    / "occlusal_plane_symmetry_step.py"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _default_frame(
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> CranialReferenceFrameSpec:
    return CranialReferenceFrameSpec(
        facial_midline_origin_lps=origin,
        right_to_left_dir_lps=(1.0, 0.0, 0.0),
        posterior_to_anterior_dir_lps=(0.0, -1.0, 0.0),
        inferior_to_superior_dir_lps=(0.0, 0.0, 1.0),
    )


def _symmetric_arch_map(
    *,
    arch: str = "maxilla",
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    spee_depth_mm: float = 1.0,
) -> Tuple[Dict[int, Tuple[float, float, float]], DentalMidlineSpec]:
    """Build exact symmetric 8-landmark arch in CBCT_LPS (+X=L, -Y=A, +Z=S)."""
    ox, oy, oz = origin
    if arch == "maxilla":
        pairs = ((11, 21), (13, 23), (14, 24), (16, 26))
        s_sign = 1.0
    else:
        pairs = ((41, 31), (43, 33), (44, 34), (46, 36))
        s_sign = -1.0

    # (half_width_L, A_coord, S_offset); in CBCT_LPS, Y = -A.
    profile = (
        (4.0, 20.0, 0.0),
        (14.0, 12.0, -0.6 * spee_depth_mm),
        (18.0, 2.0, -1.0 * spee_depth_mm),
        (22.0, -10.0, 0.0),
    )
    pts: Dict[int, Tuple[float, float, float]] = {}
    for (r_fdi, l_fdi), (w, a_val, s_val) in zip(pairs, profile):
        pts[r_fdi] = (ox - w, oy - a_val, oz + s_val)
        pts[l_fdi] = (ox + w, oy - a_val, oz + s_val)

    inc = (ox, oy - 20.0, oz)
    gin = (ox, oy - 20.0, oz + s_sign * 8.0)
    return pts, DentalMidlineSpec(incisal_contact_lps=inc, gingival_zenith_mid_lps=gin)


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a_mat = rng.normal(size=(3, 3))
    q_mat, r_mat = np.linalg.qr(a_mat)
    q_mat = q_mat @ np.diag(np.sign(np.diag(r_mat)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    t_vec = rng.normal(size=3)
    t_vec = t_vec / np.linalg.norm(t_vec) * t_norm
    return q_mat, t_vec


def _apply_se3_pt(pt: Sequence[float], rot: np.ndarray, trans: np.ndarray) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _apply_se3_dir(vec: Sequence[float], rot: np.ndarray) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _assert_lines_f06_clean(text: str) -> List[str]:
    lines = text.splitlines()
    assert len(lines) >= 1
    for line in lines:
        assert "/" not in line and "\\" not in line
        assert "\u00b5" not in line and "\u03bc" not in line
        validate_clean_identifier(
            line,
            field_name="status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
        _check_identifier_markers(line, "status_line")
    return lines


def _default_preset_dict() -> Dict[str, Any]:
    return json.loads(DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. AST, Append-Only, Raw "import re" & X-1 Standalone Locks
# ---------------------------------------------------------------------------


def test_01_ast_py39_no_import_re_no_dataclass_and_no_duplicate_globals() -> None:
    src = _STEP_PATH.read_text(encoding="utf-8")
    assert "import re" not in src
    assert "from ivn.phi_f06_guard import" in src

    tree = ast.parse(src, feature_version=(3, 9))
    seen: Dict[str, int] = {}
    dups: List[Tuple[str, int, int]] = []
    for node in tree.body:
        names: List[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.append(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.append(alias.asname or alias.name.split(".")[0])
        for name in names:
            if name in seen and name != "__all__":
                dups.append((name, seen[name], node.lineno))
            seen[name] = node.lineno
            if node.lineno > 1111 and name.startswith("_") and name != "__all__":
                assert name.startswith("_a217_"), f"Unprefixed private symbol: {name}"
    assert dups == []

    # X-1 AST check: zero @dataclass decorator and zero dataclasses import in appended block.
    for node in ast.walk(tree):
        if getattr(node, "lineno", 0) > 1111:
            if isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    assert "dataclass" not in ast.dump(dec)
            if isinstance(node, ast.ImportFrom) and node.module == "dataclasses":
                pytest.fail("dataclasses import forbidden in appended block")
            if isinstance(node, ast.Import):
                assert all(a.name != "dataclasses" for a in node.names)

    expected_exports = {
        "DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET",
        "OcclusalPlaneSymmetryQCPreset",
        "load_occlusal_plane_symmetry_qc_preset",
        "evaluate_chairside_occlusal_plane_symmetry_qc",
        "format_occlusal_plane_symmetry_qc_status",
    }
    assert expected_exports.issubset(set(step_mod.__all__))


def test_02_x1_unregistered_spec_from_file_location_standalone_safety() -> None:
    dummy_name = "_unreg_217_standalone_module"
    assert dummy_name not in sys.modules
    spec = importlib.util.spec_from_file_location(dummy_name, str(_STEP_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert dummy_name not in sys.modules

    preset = mod.load_occlusal_plane_symmetry_qc_preset()
    preset2 = mod.OcclusalPlaneSymmetryQCPreset(
        schema_version=preset.schema_version,
        preset_id=preset.preset_id,
        preset_source=preset.preset_source,
        thresholds=preset.thresholds,
        assumed_right_to_left_dir_lps=preset.assumed_right_to_left_dir_lps,
        assumed_posterior_to_anterior_dir_lps=preset.assumed_posterior_to_anterior_dir_lps,
        assumed_inferior_to_superior_dir_lps=preset.assumed_inferior_to_superior_dir_lps,
        assumed_midline_zenith_offset_mm=preset.assumed_midline_zenith_offset_mm,
        disclaimer_vi=preset.disclaimer_vi,
    )
    assert preset == preset2
    assert hash(preset) == hash(preset2)
    assert "OcclusalPlaneSymmetryQCPreset" in repr(preset)

    with pytest.raises(AttributeError):
        preset.preset_id = "tampered"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del preset.preset_id  # type: ignore[misc]

    class _SubPreset(mod.OcclusalPlaneSymmetryQCPreset):
        __slots__ = ()

    with pytest.raises(mod.OcclusalPlaneSymmetryStepError, match="SUBCLASS_FORBIDDEN"):
        _SubPreset(
            schema_version=1,
            preset_id="x",
            preset_source="ivn_estimated_no_bsr_formula",
            thresholds=preset.thresholds,
            assumed_right_to_left_dir_lps=(1.0, 0.0, 0.0),
            assumed_posterior_to_anterior_dir_lps=(0.0, -1.0, 0.0),
            assumed_inferior_to_superior_dir_lps=(0.0, 0.0, 1.0),
            assumed_midline_zenith_offset_mm=8.0,
            disclaimer_vi=preset.disclaimer_vi,
        )

    pts, _ = _symmetric_arch_map(arch="maxilla")
    bundle = mod.evaluate_chairside_occlusal_plane_symmetry_qc(pts)
    assert bundle["status"] == "UNKNOWN"
    assert dummy_name not in sys.modules


# ---------------------------------------------------------------------------
# 2. Hardened Zero-Echo Preset Loader
# ---------------------------------------------------------------------------


def test_03_default_preset_loads_cleanly_via_all_valid_path_types() -> None:
    class _StrPathLike:
        def __fspath__(self) -> str:
            return str(DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET)

    p_none = load_occlusal_plane_symmetry_qc_preset()
    p_path = load_occlusal_plane_symmetry_qc_preset(DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET)
    p_str = load_occlusal_plane_symmetry_qc_preset(str(DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET))
    p_like = load_occlusal_plane_symmetry_qc_preset(_StrPathLike())
    assert p_none == p_path == p_str == p_like
    assert p_none.schema_version == 1
    assert p_none.preset_id == "occlusal_plane_symmetry_qc_ivn_v1"
    assert p_none.preset_source == "ivn_estimated_no_bsr_formula"
    assert p_none.frame == "CBCT_LPS"
    assert p_none.units == "mm"
    assert p_none.evidence_tier == "ESTIMATED"
    assert p_none.review_mode == "draft_ai"
    assert p_none.requires_doctor_confirmation is True
    assert p_none.assumed_right_to_left_dir_lps == (1.0, 0.0, 0.0)
    assert p_none.assumed_posterior_to_anterior_dir_lps == (0.0, -1.0, 0.0)
    assert p_none.assumed_inferior_to_superior_dir_lps == (0.0, 0.0, 1.0)
    assert p_none.assumed_midline_zenith_offset_mm == 8.0
    assert p_none.thresholds == OcclusalPlaneSymmetryThresholds(
        max_occlusal_cant_deg=3.0,
        max_occlusal_pitch_deg=12.0,
        max_midline_shift_mm=1.5,
        max_midline_cant_deg=3.0,
        min_curve_of_spee_depth_mm=0.0,
        max_curve_of_spee_depth_mm=2.5,
        max_bilateral_symmetry_rms_mm=1.5,
        max_plane_residual_rms_mm=1.2,
    )
    _assert_lines_f06_clean(p_none.disclaimer_vi)


@pytest.mark.parametrize(
    "case_kind",
    [
        "leaf_symlink",
        "parent_symlink",
        "relative_symlink",
        "directory",
        "missing_secret_path",
        "oversized",
        "invalid_utf8",
        "nan_constant",
        "inf_constant",
        "duplicate_key",
        "neg_zero_param",
        "neg_zero_dir",
        "bool_schema_version",
        "bool_param",
        "bytes_path",
        "bytes_pathlike",
        "empty_path",
        "str_subclass_path",
        "missing_top_key",
        "extra_top_key",
        "bad_preset_source",
        "confirm_false",
        "left_handed_basis",
        "non_orthogonal_basis",
        "non_unit_basis",
        "inverted_spee_bounds",
        "zenith_too_small",
        "disclaimer_slash",
        "disclaimer_micro",
        "disclaimer_f06_hu",
        "disclaimer_f06_d2",
        "disclaimer_f06_cort",
        "disclaimer_f06_calibrated",
        "disclaimer_phi_name",
    ],
)
def test_04_preset_loader_hardened_zero_echo_rejections(
    case_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "SecretPatientToken987"
    target_path: Any = tmp_path / "preset.json"
    base = _default_preset_dict()

    if case_kind == "leaf_symlink":
        real_f = tmp_path / "real.json"
        real_f.write_text(json.dumps(base), encoding="utf-8")
        link_f = tmp_path / f"{secret}_link.json"
        link_f.symlink_to(real_f)
        target_path = link_f
    elif case_kind == "parent_symlink":
        real_d = tmp_path / "real_dir"
        real_d.mkdir()
        (real_d / "p.json").write_text(json.dumps(base), encoding="utf-8")
        link_d = tmp_path / f"{secret}_dir"
        link_d.symlink_to(real_d, target_is_directory=True)
        target_path = link_d / "p.json"
    elif case_kind == "relative_symlink":
        real_f = tmp_path / "real.json"
        real_f.write_text(json.dumps(base), encoding="utf-8")
        link_f = tmp_path / "rel_link.json"
        link_f.symlink_to(real_f)
        monkeypatch.chdir(tmp_path)
        target_path = Path("rel_link.json")
    elif case_kind == "directory":
        target_path = tmp_path
    elif case_kind == "missing_secret_path":
        target_path = tmp_path / f"{secret}.json"
    elif case_kind == "oversized":
        target_path.write_bytes(b" " * 65537)
    elif case_kind == "invalid_utf8":
        target_path.write_bytes(b"\xff\xfe\xfd")
    elif case_kind == "nan_constant":
        raw = json.dumps(base).replace("3.0", "NaN", 1)
        target_path.write_text(raw, encoding="utf-8")
    elif case_kind == "inf_constant":
        raw = json.dumps(base).replace("3.0", "Infinity", 1)
        target_path.write_text(raw, encoding="utf-8")
    elif case_kind == "duplicate_key":
        raw = '{"schema_version": 1, "schema_version": 1}'
        target_path.write_text(raw, encoding="utf-8")
    elif case_kind == "neg_zero_param":
        raw = json.dumps(base).replace('"min_curve_of_spee_depth_mm": 0.0', '"min_curve_of_spee_depth_mm": -0.0')
        target_path.write_text(raw, encoding="utf-8")
    elif case_kind == "neg_zero_dir":
        raw = json.dumps(base).replace("[1.0, 0.0, 0.0]", "[1.0, -0.0, 0.0]")
        target_path.write_text(raw, encoding="utf-8")
    elif case_kind == "bool_schema_version":
        base["schema_version"] = True
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "bool_param":
        base["parameters"]["max_occlusal_cant_deg"] = False
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "bytes_path":
        target_path = str(DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET).encode("utf-8")
    elif case_kind == "bytes_pathlike":
        class _BytesPathLike:
            def __fspath__(self) -> bytes:
                return str(DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET).encode("utf-8")

        target_path = _BytesPathLike()
    elif case_kind == "empty_path":
        target_path = "   "
    elif case_kind == "str_subclass_path":
        class _SubStr(str):
            pass

        target_path = _SubStr(str(DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET))
    elif case_kind == "missing_top_key":
        del base["disclaimer_vi"]
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "extra_top_key":
        base[secret] = 1
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "bad_preset_source":
        base["preset_source"] = secret
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "confirm_false":
        base["requires_doctor_confirmation"] = False
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "left_handed_basis":
        base["assumptions"]["assumed_inferior_to_superior_dir_lps"] = [0.0, 0.0, -1.0]
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "non_orthogonal_basis":
        base["assumptions"]["assumed_right_to_left_dir_lps"] = [0.7071067811865475, -0.7071067811865475, 0.0]
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "non_unit_basis":
        base["assumptions"]["assumed_right_to_left_dir_lps"] = [2.0, 0.0, 0.0]
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "inverted_spee_bounds":
        base["parameters"]["min_curve_of_spee_depth_mm"] = 3.0
        base["parameters"]["max_curve_of_spee_depth_mm"] = 1.0
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "zenith_too_small":
        base["assumptions"]["assumed_midline_zenith_offset_mm"] = 0.2
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_slash":
        base["disclaimer_vi"] = f"ESTIMATED {secret} A/B"
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_micro":
        base["disclaimer_vi"] = f"ESTIMATED {secret} 10 \u00b5m"
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_f06_hu":
        base["disclaimer_vi"] = f"ESTIMATED {secret} 800 HU"
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_f06_d2":
        base["disclaimer_vi"] = f"ESTIMATED {secret} D2 bone"
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_f06_cort":
        base["disclaimer_vi"] = f"ESTIMATED {secret} cort thickness"
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_f06_calibrated":
        base["disclaimer_vi"] = f"ESTIMATED {secret} calibrated density"
        target_path.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_phi_name":
        base["disclaimer_vi"] = "ESTIMATED Nguyen Van An research"
        target_path.write_text(json.dumps(base), encoding="utf-8")

    with pytest.raises(OcclusalPlaneSymmetryStepError) as exc_info:
        load_occlusal_plane_symmetry_qc_preset(target_path)
    msg = str(exc_info.value)
    assert msg.startswith("occlusal_plane_symmetry_qc_preset: ")
    assert secret not in msg
    assert "Nguyen" not in msg
    assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# 3. Rule-5 Downgrade Matrix, FAIL Preservation & 217-1/217-2/217-3
# ---------------------------------------------------------------------------


def test_05_rule5_downgrade_matrix_and_fabricated_midline_guard() -> None:
    pts, dm = _symmetric_arch_map(arch="maxilla")
    cf = _default_frame()

    # 1) Both omitted -> UNKNOWN + midline_metrics_assumed=True
    b_none = evaluate_chairside_occlusal_plane_symmetry_qc(pts)
    assert b_none["upstream_status"] == "PASS"
    assert b_none["status"] == b_none["effective_status"] == "UNKNOWN"
    assert b_none["passed"] is False
    assert b_none["adapter_reasons"] == (
        "CRANIAL_FRAME_ASSUMED_FROM_CBCT_AXES",
        "DENTAL_MIDLINE_ZENITH_UNMEASURED",
    )
    assert b_none["failure_reasons"] == b_none["adapter_reasons"]
    assert b_none["cranial_frame_assumed"] is True
    assert b_none["dental_midline_assumed"] is True
    assert b_none["midline_metrics_assumed"] is True
    lines_none = _assert_lines_f06_clean(format_occlusal_plane_symmetry_qc_status(b_none))
    assert lines_none[0].startswith("UNKNOWN (")
    assert "Đường giữa răng: chưa đo" in lines_none[1]
    assert "(giả định)" in lines_none[1]

    # 2) Cranial frame supplied (dict), midline omitted -> still UNKNOWN + midline_metrics_assumed=True
    cf_dict = {
        "facial_midline_origin_lps": [0.0, 0.0, 0.0],
        "right_to_left_dir_lps": [1.0, 0.0, 0.0],
        "posterior_to_anterior_dir_lps": [0.0, -1.0, 0.0],
        "inferior_to_superior_dir_lps": [0.0, 0.0, 1.0],
    }
    b_cf_only = evaluate_chairside_occlusal_plane_symmetry_qc(pts, cranial_frame=cf_dict)
    assert b_cf_only["status"] == "UNKNOWN"
    assert b_cf_only["adapter_reasons"] == ("DENTAL_MIDLINE_ZENITH_UNMEASURED",)
    assert b_cf_only["cranial_frame_assumed"] is False
    assert b_cf_only["dental_midline_assumed"] is True
    assert b_cf_only["midline_metrics_assumed"] is True
    lines_cf = _assert_lines_f06_clean(format_occlusal_plane_symmetry_qc_status(b_cf_only))
    assert "Đường giữa răng: chưa đo" in lines_cf[1]
    assert "(giả định)" not in lines_cf[1]

    # 3) Midline supplied (dict), cranial frame omitted -> still UNKNOWN + midline_metrics_assumed=True
    dm_dict = {
        "incisal_contact_lps": list(dm.incisal_contact_lps),
        "gingival_zenith_mid_lps": list(dm.gingival_zenith_mid_lps),
    }
    b_dm_only = evaluate_chairside_occlusal_plane_symmetry_qc(pts, dental_midline=dm_dict)
    assert b_dm_only["status"] == "UNKNOWN"
    assert b_dm_only["adapter_reasons"] == ("CRANIAL_FRAME_ASSUMED_FROM_CBCT_AXES",)
    assert b_dm_only["cranial_frame_assumed"] is True
    assert b_dm_only["dental_midline_assumed"] is False
    assert b_dm_only["midline_metrics_assumed"] is True
    lines_dm = _assert_lines_f06_clean(format_occlusal_plane_symmetry_qc_status(b_dm_only))
    assert "Đường giữa răng: chưa đo" in lines_dm[1]

    # 4) Both supplied -> PASS + midline_metrics_assumed=False
    b_pass = evaluate_chairside_occlusal_plane_symmetry_qc(pts, cranial_frame=cf, dental_midline=dm)
    assert b_pass["upstream_status"] == "PASS"
    assert b_pass["status"] == b_pass["effective_status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["adapter_reasons"] == ()
    assert b_pass["failure_reasons"] == ()
    assert b_pass["midline_metrics_assumed"] is False
    assert b_pass["evidence_tier"] == "ESTIMATED"
    assert b_pass["review_mode"] == "draft_ai"
    assert b_pass["requires_doctor_confirmation"] is True
    lines_pass = _assert_lines_f06_clean(format_occlusal_plane_symmetry_qc_status(b_pass))
    assert lines_pass[0].startswith("PASS ")
    assert "Đường giữa răng: lệch 0.00 mm, nghiêng 0.00 độ" in lines_pass[1]


def test_06_rule5_fail_preservation_and_assumption_disclosure() -> None:
    pts, _ = _symmetric_arch_map(arch="maxilla")
    pts[16] = (-22.0, 10.0, 6.0)  # triggers cant, Spee, bilateral symmetry & nonplanarity

    bundle = evaluate_chairside_occlusal_plane_symmetry_qc(pts)
    assert bundle["upstream_status"] == "FAIL"
    assert bundle["status"] == bundle["effective_status"] == "FAIL"
    assert bundle["passed"] is False
    assert "OCCLUSAL_CANT_EXCEEDED" in bundle["failure_reasons"]
    assert "BILATERAL_ARCH_ASYMMETRY_EXCEEDED" in bundle["failure_reasons"]
    assert bundle["adapter_reasons"] == (
        "CRANIAL_FRAME_ASSUMED_FROM_CBCT_AXES",
        "DENTAL_MIDLINE_ZENITH_UNMEASURED",
    )
    assert tuple(bundle["diagnostics"]["blocking_reasons"]) + bundle["adapter_reasons"] == bundle["failure_reasons"]

    lines = _assert_lines_f06_clean(format_occlusal_plane_symmetry_qc_status(bundle))
    assert lines[0].startswith("FAIL (")
    assert "Đường giữa răng: chưa đo" in lines[1]
    assert "FAIL tính trên giá trị giả định" in lines[2]
    assert "OCCLUSAL_CANT_EXCEEDED" in lines[2]
    assert "BILATERAL_ARCH_ASYMMETRY_EXCEEDED" in lines[2]


def test_07_opus_217_2_unbiased_contralateral_pair_origin_and_aabb_fallback() -> None:
    # Asymmetric missing teeth: 3 right (11, 13, 16) + 1 left (21) on a perfectly symmetric arch.
    # AABB midpoint would be skewed to x = -9.0 mm (creating fake 9 mm midline shift & 18 mm asym).
    # Unbiased contralateral-pair origin uses pair (11, 21) midpoint -> exact x = 0.0 mm!
    full_pts, _ = _symmetric_arch_map(arch="maxilla", origin=(120.0, -50.0, 30.0))
    skewed_subset = {fdi: full_pts[fdi] for fdi in (11, 13, 16, 21)}

    b_pair = evaluate_chairside_occlusal_plane_symmetry_qc(skewed_subset)
    assert b_pair["cranial_origin_method"] == "contralateral_pair_midpoints"
    exp_origin = (
        0.5 * (full_pts[11][0] + full_pts[21][0]),
        0.5 * (full_pts[11][1] + full_pts[21][1]),
        0.5 * (full_pts[11][2] + full_pts[21][2]),
    )
    got_origin = b_pair["qc"].cranial_frame.facial_midline_origin_lps
    assert all(abs(g - e) < 1e-12 for g, e in zip(got_origin, exp_origin))
    assert abs(b_pair["qc"].dental_midline_shift_mm) < 1e-12
    assert abs(b_pair["qc"].bilateral_symmetry_rms_mm) < 1e-12
    assert "DENTAL_MIDLINE_SHIFT_EXCEEDED" not in b_pair["failure_reasons"]
    assert "BILATERAL_ARCH_ASYMMETRY_EXCEEDED" not in b_pair["failure_reasons"]

    # Zero bilateral pairs (only right teeth) -> AABB fallback + upstream MISSING_BILATERAL_PAIRS.
    unilateral = {fdi: full_pts[fdi] for fdi in (11, 13, 16)}
    b_aabb = evaluate_chairside_occlusal_plane_symmetry_qc(unilateral)
    assert b_aabb["cranial_origin_method"] == "landmark_aabb_fallback"
    assert b_aabb["status"] == "FAIL"
    assert "MISSING_BILATERAL_PAIRS" in b_aabb["failure_reasons"]
    lines_aabb = _assert_lines_f06_clean(format_occlusal_plane_symmetry_qc_status(b_aabb))
    assert lines_aabb[0].startswith("FAIL (")


def test_08_opus_217_3_maxilla_mandible_zenith_sign_and_se3_permutation_invariance() -> None:
    off_origin = (500.0, -400.0, 300.0)
    for arch, exp_sign in (("maxilla", 1.0), ("mandible", -1.0)):
        pts_zero, _ = _symmetric_arch_map(arch=arch, origin=(0.0, 0.0, 0.0))
        pts_off, _ = _symmetric_arch_map(arch=arch, origin=off_origin)
        b_zero = evaluate_chairside_occlusal_plane_symmetry_qc(pts_zero)
        b_off = evaluate_chairside_occlusal_plane_symmetry_qc(pts_off)
        dm = b_off["qc"].dental_midline
        dz = dm.gingival_zenith_mid_lps[2] - dm.incisal_contact_lps[2]
        assert abs(dz - exp_sign * 8.0) < 1e-12
        assert b_off["status"] == b_zero["status"] == "UNKNOWN"
        assert abs(b_off["qc"].occlusal_cant_deg - b_zero["qc"].occlusal_cant_deg) < 1e-11
        assert abs(b_off["qc"].occlusal_pitch_deg - b_zero["qc"].occlusal_pitch_deg) < 1e-11
        assert abs(b_off["qc"].bilateral_symmetry_rms_mm - b_zero["qc"].bilateral_symmetry_rms_mm) < 1e-11

    # Non-central-incisor fallback + permutation invariance.
    pts_max, dm_max = _symmetric_arch_map(arch="maxilla")
    no_central = {k: v for k, v in pts_max.items() if k not in (11, 21)}
    items_fwd = list(no_central.items())
    items_rev = list(reversed(items_fwd))
    b_fwd = evaluate_chairside_occlusal_plane_symmetry_qc(items_fwd)
    b_rev = evaluate_chairside_occlusal_plane_symmetry_qc(items_rev)
    assert b_fwd["qc"].dental_midline == b_rev["qc"].dental_midline
    assert b_fwd["qc"].cranial_frame == b_rev["qc"].cranial_frame

    # Full SE(3) 1000 mm invariance with explicit frame & midline AND with explicit frame + omitted midline.
    rot, trans = _random_se3(21708, t_norm=1000.0)
    cf0 = _default_frame()
    cf_t = CranialReferenceFrameSpec(
        facial_midline_origin_lps=_apply_se3_pt(cf0.facial_midline_origin_lps, rot, trans),
        right_to_left_dir_lps=_apply_se3_dir(cf0.right_to_left_dir_lps, rot),
        posterior_to_anterior_dir_lps=_apply_se3_dir(cf0.posterior_to_anterior_dir_lps, rot),
        inferior_to_superior_dir_lps=_apply_se3_dir(cf0.inferior_to_superior_dir_lps, rot),
    )
    dm_t = DentalMidlineSpec(
        incisal_contact_lps=_apply_se3_pt(dm_max.incisal_contact_lps, rot, trans),
        gingival_zenith_mid_lps=_apply_se3_pt(dm_max.gingival_zenith_mid_lps, rot, trans),
    )
    pts_t = {fdi: _apply_se3_pt(pt, rot, trans) for fdi, pt in pts_max.items()}

    b_base = evaluate_chairside_occlusal_plane_symmetry_qc(pts_max, cranial_frame=cf0, dental_midline=dm_max)
    b_se3 = evaluate_chairside_occlusal_plane_symmetry_qc(pts_t, cranial_frame=cf_t, dental_midline=dm_t)
    assert b_se3["status"] == b_base["status"] == "PASS"
    assert abs(b_se3["qc"].occlusal_cant_deg - b_base["qc"].occlusal_cant_deg) < 1e-11
    assert abs(b_se3["qc"].occlusal_pitch_deg - b_base["qc"].occlusal_pitch_deg) < 1e-11
    assert abs(b_se3["qc"].left_curve_of_spee_depth_mm - b_base["qc"].left_curve_of_spee_depth_mm) < 1e-11
    assert abs(b_se3["qc"].bilateral_symmetry_rms_mm - b_base["qc"].bilateral_symmetry_rms_mm) < 1e-11

    b_se3_no_dm = evaluate_chairside_occlusal_plane_symmetry_qc(pts_t, cranial_frame=cf_t)
    assert b_se3_no_dm["status"] == "UNKNOWN"
    assert b_se3_no_dm["midline_metrics_assumed"] is True


# ---------------------------------------------------------------------------
# 4. Landmark Input Formats & X-3 Fail-Closed Validation
# ---------------------------------------------------------------------------


def test_09_all_landmark_input_formats_agree() -> None:
    pts, dm = _symmetric_arch_map(arch="mandible")
    cf = _default_frame()

    b_map = evaluate_chairside_occlusal_plane_symmetry_qc(MappingProxyType(pts), cranial_frame=cf, dental_midline=dm)
    b_tuples = evaluate_chairside_occlusal_plane_symmetry_qc(
        [(fdi, np.asarray(pt, dtype=np.float64)) for fdi, pt in pts.items()],
        cranial_frame=cf,
        dental_midline=dm,
    )
    b_dicts = evaluate_chairside_occlusal_plane_symmetry_qc(
        [
            {
                "fdi_tooth": fdi,
                "cusp_point_lps": list(pt),
                "side": "right" if fdi // 10 == 4 else "left",
                "landmark_id": f"FDI-{fdi}",
            }
            for fdi, pt in pts.items()
        ],
        cranial_frame=cf,
        dental_midline=dm,
    )
    b_specs = evaluate_chairside_occlusal_plane_symmetry_qc(
        [
            ArchLandmarkPointSpec(f"FDI-{fdi}", "right" if fdi // 10 == 4 else "left", fdi, pt)
            for fdi, pt in pts.items()
        ],
        cranial_frame=cf,
        dental_midline=dm,
    )
    for other in (b_tuples, b_dicts, b_specs):
        assert other["status"] == b_map["status"] == "PASS"
        assert other["qc"].occlusal_cant_deg == b_map["qc"].occlusal_cant_deg
        assert other["qc"].bilateral_symmetry_rms_mm == b_map["qc"].bilateral_symmetry_rms_mm


def test_10_x3_invalid_inputs_rejected_zero_echo() -> None:
    pts, dm = _symmetric_arch_map(arch="maxilla")
    cf = _default_frame()
    secret = "Nguyen_Van_An_PHI"

    class _EvilMapping(Mapping):
        def __getitem__(self, key: Any) -> Any:
            raise KeyError(secret)

        def __iter__(self):
            raise RuntimeError(secret)

        def __len__(self) -> int:
            return 1

    class _DuckFrame:
        facial_midline_origin_lps = (0.0, 0.0, 0.0)
        right_to_left_dir_lps = (1.0, 0.0, 0.0)
        posterior_to_anterior_dir_lps = (0.0, -1.0, 0.0)
        inferior_to_superior_dir_lps = (0.0, 0.0, 1.0)

    bad_calls = [
        ((), {}),
        ({}, {}),
        ("not_landmarks", {}),
        (_EvilMapping(), {}),
        ([(11, (0.0, 0.0, 0.0)), (41, (1.0, 0.0, 0.0))], {}),  # mixed arch
        ([(11, (0.0, 0.0, 0.0)), (11, (1.0, 0.0, 0.0))], {}),  # duplicate FDI
        ([{"fdi_tooth": 11, "cusp_point_lps": (0.0, 0.0, 0.0), "side": "left"}], {}),  # side mismatch
        ([{"fdi_tooth": 11, "cusp_point_lps": (0.0, 0.0, 0.0), "landmark_id": secret}], {}),  # PHI ID
        ([{"fdi_tooth": 19, "cusp_point_lps": (0.0, 0.0, 0.0)}], {}),  # invalid FDI
        ([(True, (0.0, 0.0, 0.0))], {}),  # bool FDI
        ([(11, (True, 0.0, 0.0))], {}),  # bool coord
        ([(11, (float("nan"), 0.0, 0.0))], {}),  # NaN coord
        ([{"fdi_tooth": 11, "cusp_point_lps": (0.0, 0.0, 0.0), "extra": 1}], {}),  # extra key
        (pts, {"case_tag": secret}),
        (pts, {"cranial_frame": _DuckFrame()}),
        (pts, {"dental_midline": {"incisal_contact_lps": (0.0, 0.0, 0.0)}}),  # missing key
        (pts, {"cranial_frame": cf, "dental_midline": DentalMidlineSpec((0.0, 0.0, 0.0), (0.0, 0.0, -8.0))}),  # wrong zenith sign for maxilla
    ]
    for lm_arg, kw in bad_calls:
        with pytest.raises(OcclusalPlaneSymmetryStepError) as exc_info:
            evaluate_chairside_occlusal_plane_symmetry_qc(lm_arg, **kw)
        assert secret not in str(exc_info.value)
        assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# 5. X-2 Every Upstream FAIL Reason + Verified-FAIL Fallback & Formatter Tamper
# ---------------------------------------------------------------------------


def test_11_x2_every_upstream_reason_in_verified_fail_bundle_starts_with_fail() -> None:
    pts, dm = _symmetric_arch_map(arch="maxilla")
    cf = _default_frame()
    base = evaluate_chairside_occlusal_plane_symmetry_qc(pts, cranial_frame=cf, dental_midline=dm)

    assert len(OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS) == 9
    for reason in OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS:
        b = copy.deepcopy(base)
        b["diagnostics"]["status"] = "FAIL"
        b["diagnostics"]["overall_status"] = "FAIL"
        b["diagnostics"]["passed"] = False
        b["diagnostics"]["blocking_reasons"] = [reason]
        b["diagnostics"]["cases"][0]["status"] = "FAIL"
        b["diagnostics"]["cases"][0]["passed"] = False
        b["diagnostics"]["cases"][0]["failure_reasons"] = [reason]
        b["upstream_status"] = "FAIL"
        b["status"] = "FAIL"
        b["effective_status"] = "FAIL"
        b["passed"] = False
        b["failure_reasons"] = (reason,)

        text = format_occlusal_plane_symmetry_qc_status(b)
        lines = _assert_lines_f06_clean(text)
        assert lines[0].startswith("FAIL"), f"Reason {reason} did not render FAIL on line 1: {lines[0]}"
        assert reason in lines[0]
        assert "QC_UNAVAILABLE" not in text


def test_12_x2_verified_fail_display_fallback_preserves_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    pts, dm = _symmetric_arch_map(arch="maxilla")
    pts[16] = (-22.0, 10.0, 6.0)
    b_fail = evaluate_chairside_occlusal_plane_symmetry_qc(pts, cranial_frame=_default_frame(), dental_midline=dm)
    assert b_fail["status"] == "FAIL"

    # Simulate display sanitization failure AFTER bundle passed full tamper verification.
    monkeypatch.setattr(step_mod, "_a217_validate_status_lines", lambda _lines: None)
    fallback = format_occlusal_plane_symmetry_qc_status(b_fail)
    assert fallback == step_mod._a217_FAIL_QC_STATUS
    assert fallback.startswith("FAIL ")
    assert "QC_UNAVAILABLE" not in fallback


def test_13_formatter_tamper_detection_and_error_fallbacks() -> None:
    pts, dm = _symmetric_arch_map(arch="maxilla")
    cf = _default_frame()
    b_unk = evaluate_chairside_occlusal_plane_symmetry_qc(pts)
    b_pass = evaluate_chairside_occlusal_plane_symmetry_qc(pts, cranial_frame=cf, dental_midline=dm)

    assert format_occlusal_plane_symmetry_qc_status(None) == step_mod._a217_UNKNOWN_QC_STATUS
    assert format_occlusal_plane_symmetry_qc_status(b_pass, error_code="ERR") == step_mod._a217_UNKNOWN_QC_STATUS
    assert format_occlusal_plane_symmetry_qc_status("not_a_mapping") == step_mod._a217_UNKNOWN_QC_STATUS  # type: ignore[arg-type]

    tamper_mutations = [
        lambda d: d.update({"status": "PASS", "effective_status": "PASS", "passed": True}),
        lambda d: d.update({"effective_status": "PASS"}),
        lambda d: d.update({"midline_metrics_assumed": False}),
        lambda d: d.update({"cranial_origin_method": "caller_supplied"}),
        lambda d: d.update({"adapter_reasons": ()}),
        lambda d: d.update({"disclaimer_vi": "ESTIMATED A/B"}),
        lambda d: d.update({"disclaimer_vi": "ESTIMATED Nguyen Van An"}),
        lambda d: d["diagnostics"].update({"blocking_reasons": ["OCCLUSAL_CANT_EXCEEDED"]}),
        lambda d: d["diagnostics"]["cases"][0].update({"occlusal_cant_deg": float("nan")}),
    ]
    for mutate in tamper_mutations:
        bad = copy.deepcopy(b_unk)
        mutate(bad)
        assert format_occlusal_plane_symmetry_qc_status(bad) == step_mod._a217_UNKNOWN_QC_STATUS

    # Duplicate blocking reasons in tampered FAIL bundle also rejected.
    b_dup = copy.deepcopy(b_pass)
    b_dup["upstream_status"] = "FAIL"
    b_dup["status"] = "FAIL"
    b_dup["effective_status"] = "FAIL"
    b_dup["passed"] = False
    b_dup["failure_reasons"] = ("OCCLUSAL_CANT_EXCEEDED",)
    b_dup["diagnostics"]["status"] = "FAIL"
    b_dup["diagnostics"]["overall_status"] = "FAIL"
    b_dup["diagnostics"]["passed"] = False
    b_dup["diagnostics"]["blocking_reasons"] = ["OCCLUSAL_CANT_EXCEEDED", "OCCLUSAL_CANT_EXCEEDED"]
    b_dup["diagnostics"]["cases"][0]["status"] = "FAIL"
    b_dup["diagnostics"]["cases"][0]["passed"] = False
    b_dup["diagnostics"]["cases"][0]["failure_reasons"] = ["OCCLUSAL_CANT_EXCEEDED", "OCCLUSAL_CANT_EXCEEDED"]
    assert format_occlusal_plane_symmetry_qc_status(b_dup) == step_mod._a217_UNKNOWN_QC_STATUS


# ---------------------------------------------------------------------------
# 6. ReviewGraph Immutability & Monkeypatch Immunity
# ---------------------------------------------------------------------------


def test_14_review_graph_immutability_and_strict_rejection() -> None:
    graph = ReviewGraph()
    graph.add(Artifact(id="cbct_in", kind="cbct", state="draft_ai"))
    snap_a = {k: dataclasses.asdict(v) for k, v in graph.a.items()}
    snap_log = list(graph.log)

    pts, dm = _symmetric_arch_map(arch="maxilla")
    bundle = evaluate_chairside_occlusal_plane_symmetry_qc(
        pts, cranial_frame=_default_frame(), dental_midline=dm, review_graph=graph
    )
    assert bundle["status"] == "PASS"
    assert bundle["diagnostics"]["review_graph_attached"] is True
    assert bundle["diagnostics"]["review_graph_mutated"] is False
    assert {k: dataclasses.asdict(v) for k, v in graph.a.items()} == snap_a
    assert list(graph.log) == snap_log

    class _SubGraph(ReviewGraph):
        pass

    for bad_rg in (_SubGraph(), {"a": {}}, object()):
        with pytest.raises(OcclusalPlaneSymmetryStepError, match="review_graph"):
            evaluate_chairside_occlusal_plane_symmetry_qc(pts, review_graph=bad_rg)


def test_15_post_import_monkeypatch_immunity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ivn.phi_f06_guard as guard_mod

    bad_preset = _default_preset_dict()
    bad_preset["disclaimer_vi"] = "ESTIMATED 900 HU bone"
    p_file = tmp_path / "bad_f06.json"
    p_file.write_text(json.dumps(bad_preset), encoding="utf-8")

    monkeypatch.setattr(json, "loads", lambda *_a, **_kw: {"hijacked": True})
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda v, **_kw: v)
    monkeypatch.setattr(OcclusalPlaneSymmetryQC, "validate", lambda _self: None)

    # Preset loader still uses module-load-bound json.loads and F06 guard.
    preset = load_occlusal_plane_symmetry_qc_preset()
    assert preset.preset_id == "occlusal_plane_symmetry_qc_ivn_v1"

    with pytest.raises(OcclusalPlaneSymmetryStepError, match="DISCLAIMER_POLICY_REJECTED"):
        load_occlusal_plane_symmetry_qc_preset(p_file)

    pts, dm = _symmetric_arch_map(arch="maxilla")
    bundle = evaluate_chairside_occlusal_plane_symmetry_qc(
        pts, cranial_frame=_default_frame(), dental_midline=dm
    )
    assert bundle["status"] == "PASS"

    # Forged PASS QC still defeated even with OcclusalPlaneSymmetryQC.validate patched out.
    pts_fail = dict(pts)
    pts_fail[16] = (-22.0, 10.0, 6.0)
    b_fail = evaluate_chairside_occlusal_plane_symmetry_qc(
        pts_fail, cranial_frame=_default_frame(), dental_midline=dm
    )
    forged_qc = copy.copy(b_fail["qc"])
    object.__setattr__(forged_qc, "status", "PASS")
    object.__setattr__(forged_qc, "passed", True)
    object.__setattr__(forged_qc, "failure_reasons", ())
    with pytest.raises(OcclusalPlaneSymmetryStepError, match="MISMATCH_RECOMPUTED"):
        step_mod.occlusal_plane_symmetry_diagnostics((forged_qc,))


# ---------------------------------------------------------------------------
# 7. Real Anonymized BlueSky Demo Bundles Smoke (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_16_real_lower_and_real_upper_demo_bundles_honest_unknown_fail_and_pass(
    case_key: str,
) -> None:
    pytest.importorskip("pydicom")
    bundle_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR") or os.environ.get(
        "IVN_EXTERNAL_SAMPLES_DIR"
    )
    if not bundle_dir or not (Path(bundle_dir) / case_key).exists():
        pytest.skip(f"Local real demo bundle '{case_key}' unavailable")

    from ImplantVNLib.logic.real_sample import get_real_bundle

    real_bundle = get_real_bundle(case_key)
    ios_mesh = (
        real_bundle.meshes[0]
        if case_key == "real_lower"
        else max(real_bundle.meshes, key=lambda m: len(m.faces))
    )
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and len(verts) >= 1000

    x_mid = float(0.5 * (np.min(verts[:, 0]) + np.max(verts[:, 0])))
    y_mid = float(0.5 * (np.min(verts[:, 1]) + np.max(verts[:, 1])))
    z_mid = float(np.median(verts[:, 2]))

    if case_key == "real_lower":
        right_fdis = (41, 43, 44, 46)
        left_fdis = (31, 33, 34, 36)
        pick_occlusal = np.argmax
        arch_expected = "mandible"
    else:
        right_fdis = (11, 13, 14, 16)
        left_fdis = (21, 23, 24, 26)
        pick_occlusal = np.argmin
        arch_expected = "maxilla"

    y_edges = np.quantile(verts[:, 1], [0.05, 0.28, 0.52, 0.76, 0.95])
    real_landmarks: Dict[int, Tuple[float, float, float]] = {}
    for fdi_seq, side_mask in (
        (right_fdis, verts[:, 0] < x_mid),
        (left_fdis, verts[:, 0] >= x_mid),
    ):
        for band_idx, fdi in enumerate(fdi_seq):
            band = verts[
                side_mask
                & (verts[:, 1] >= float(y_edges[band_idx]))
                & (verts[:, 1] <= float(y_edges[band_idx + 1]))
            ]
            assert len(band) >= 10
            pt = band[int(pick_occlusal(band[:, 2]))]
            real_landmarks[fdi] = (float(pt[0]), float(pt[1]), float(pt[2]))

    # 1) Default chairside call on real CBCT_LPS IOS anatomy: NEVER a forged PASS!
    res_real = evaluate_chairside_occlusal_plane_symmetry_qc(
        real_landmarks, case_tag=f"real_{case_key}_qc"
    )
    assert res_real["arch"] == arch_expected
    assert res_real["n_landmarks"] == 8
    assert res_real["n_bilateral_pairs"] == 4
    assert res_real["cranial_origin_method"] == "contralateral_pair_midpoints"
    assert res_real["midline_metrics_assumed"] is True
    assert res_real["status"] in ("UNKNOWN", "FAIL")
    assert res_real["passed"] is False

    text_real = format_occlusal_plane_symmetry_qc_status(res_real)
    lines_real = _assert_lines_f06_clean(text_real)
    assert "QC_UNAVAILABLE" not in text_real
    assert "Đường giữa răng: chưa đo" in lines_real[1]
    if res_real["status"] == "FAIL":
        assert lines_real[0].startswith("FAIL (")
        assert "FAIL tính trên giá trị giả định" in lines_real[2]
    else:
        assert lines_real[0].startswith("UNKNOWN (")

    # 2) Real-anchored symmetric wax-up cusps + explicit frame & midline -> PASS (ESTIMATED/draft_ai).
    waxup_pts, waxup_dm = _symmetric_arch_map(
        arch=arch_expected, origin=(x_mid, y_mid, z_mid), spee_depth_mm=1.0
    )
    waxup_cf = _default_frame(origin=(x_mid, y_mid, z_mid))
    res_pass = evaluate_chairside_occlusal_plane_symmetry_qc(
        waxup_pts,
        cranial_frame=waxup_cf,
        dental_midline=waxup_dm,
        case_tag=f"waxup_{case_key}_qc",
    )
    assert res_pass["status"] == "PASS"
    assert res_pass["passed"] is True
    assert res_pass["midline_metrics_assumed"] is False
    assert res_pass["evidence_tier"] == "ESTIMATED"
    assert res_pass["review_mode"] == "draft_ai"
    assert res_pass["requires_doctor_confirmation"] is True
    lines_pass = _assert_lines_f06_clean(format_occlusal_plane_symmetry_qc_status(res_pass))
    assert lines_pass[0].startswith("PASS ")

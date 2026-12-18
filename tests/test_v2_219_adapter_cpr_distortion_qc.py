"""Wave 27 Slice 6 (#219 ADAPTER-CPR-DISTORTION-QC): Chairside adapter,
hardened zero-echo preset loader, anti-forgery attestation & tamper-evident
Vietnamese status formatter tests for V2-157 CPR distortion QC.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn.cpr_distortion_qc as cpr_qc_mod  # noqa: E402
import ivn.phi_f06_guard as phi_guard_mod  # noqa: E402
from ivn.cpr_distortion_qc import (  # noqa: E402
    CprArchCurveSpec,
    CprDistortionQC,
    CprDistortionThresholds,
    CprSliceSiteCheckSpec,
)
from ivn.pano import ArchCurve  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
import ImplantVNLib.logic.cpr_distortion_step as cpr_step  # noqa: E402
from ImplantVNLib.logic.cpr_distortion_step import (  # noqa: E402
    CprDistortionQCPreset,
    CprDistortionStepError,
    DEFAULT_CPR_DISTORTION_QC_PRESET,
    evaluate_chairside_cpr_distortion_qc,
    format_cpr_distortion_qc_status,
    load_cpr_distortion_qc_preset,
)

_STEP_PATH = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "cpr_distortion_step.py"
_PRESET_PATH = _REPO_ROOT / "config" / "presets" / "cpr_distortion_qc_ivn.json"
_BASE_1342_LINES_SHA256 = "91eb6c8cfb09060e9826984e5624f5d118aef550118ddb3e144cbe5f23f1009c"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_preset_dict() -> dict:
    return json.loads(_PRESET_PATH.read_text(encoding="utf-8"))


def _circular_arch_points(
    radius_mm: float = 20.0,
    n_points: int = 17,
    start_deg: float = 0.0,
    end_deg: float = 180.0,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[Tuple[float, float, float], ...]:
    pts: List[Tuple[float, float, float]] = []
    cx, cy, cz = center
    for i in range(n_points):
        ang = math.radians(start_deg + (end_deg - start_deg) * (float(i) / float(n_points - 1)))
        pts.append((cx + radius_mm * math.cos(ang), cy + radius_mm * math.sin(ang), cz))
    return tuple(pts)


def _orthogonal_site(radius_mm: float = 20.0, center: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
    cx, cy, cz = center
    return {
        "site_id": "SITE_ANT_31",
        "site_point_lps": (cx, cy + radius_mm, cz),
        "local_ridge_tangent_lps": (-1.0, 0.0, 0.0),
        "measured_buccolingual_width_mm": 6.2,
    }


def _oblique_site(
    angle_deg: float = 30.0,
    radius_mm: float = 20.0,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict:
    cx, cy, cz = center
    rad = math.radians(angle_deg)
    return {
        "site_id": "SITE_OBL_31",
        "site_point_lps": (cx, cy + radius_mm, cz),
        "local_ridge_tangent_lps": (-math.cos(rad), math.sin(rad), 0.0),
        "measured_buccolingual_width_mm": 6.5,
    }


def _make_pano_arch_curve(pts: np.ndarray, jaw: str = "lower") -> ArchCurve:
    n = pts.shape[0]
    segs = np.diff(pts, axis=0)
    lens = np.linalg.norm(segs, axis=1)
    cum_s = np.concatenate(([0.0], np.cumsum(lens)))
    tangents = np.zeros_like(pts)
    tangents[:-1] = segs / lens[:, None]
    tangents[-1] = tangents[-2]
    normals = np.column_stack((tangents[:, 1], -tangents[:, 0], np.zeros(n)))
    return ArchCurve(
        control_points_lps=pts,
        sample_s_mm=cum_s,
        sample_points_lps=pts.copy(),
        sample_tangents_lps=tangents,
        sample_buccal_normals_lps=normals,
        arc_length_mm=float(cum_s[-1]),
        midline_s_mm=float(0.5 * cum_s[-1]),
        arch_jaw=jaw,
        frame="CBCT_LPS",
        review_status="draft_ai",
    )


def _deterministic_se3(seed: int = 219) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    sgn = np.sign(np.diag(r))
    sgn[sgn == 0.0] = 1.0
    q = q * sgn
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * 1000.0
    return q, t


def _assert_clean_status(status_txt: str, *, expected_lines: int = 3) -> List[str]:
    assert "/" not in status_txt
    assert "\\" not in status_txt
    assert "\u00b5" not in status_txt
    assert "\u03bc" not in status_txt
    assert "dạng ảnh" not in status_txt.lower()
    assert ("cali" + "brated") not in status_txt.lower()
    lines = status_txt.splitlines()
    assert len(lines) == expected_lines, f"Expected {expected_lines} lines, got:\n{status_txt}"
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


def _top_level_ast_names(tree: ast.Module) -> List[str]:
    names: List[str] = []
    for node in tree.body:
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
    return names


# ---------------------------------------------------------------------------
# 1. Append-only byte-identity, Py3.9 AST hygiene, zero re/numpy, banned tokens
# ---------------------------------------------------------------------------


def test_01_append_only_ast39_no_re_numpy_no_dupes_and_banned_substrings() -> None:
    cur_bytes = _STEP_PATH.read_bytes()
    cur_lines = cur_bytes.splitlines(keepends=True)
    assert len(cur_lines) > 1342
    prefix_bytes = b"".join(cur_lines[:1342]).replace(b"\r\n", b"\n")
    assert hashlib.sha256(prefix_bytes).hexdigest() == _BASE_1342_LINES_SHA256

    src = cur_bytes.decode("utf-8")
    tree = ast.parse(src, filename=str(_STEP_PATH), feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in ("re", "numpy")
        elif isinstance(node, ast.ImportFrom):
            assert node.module not in ("re", "numpy")

    low = src.lower()
    for banned in ("orth" + "ovn", "brac" + "ket", "ceph" + "alo", "import re", "re.compile"):
        assert banned not in low

    old_names = _top_level_ast_names(ast.parse(prefix_bytes.decode("utf-8"), feature_version=(3, 9)))
    new_names = _top_level_ast_names(tree)
    assert len(old_names) == 159
    assert len(new_names) == len(set(new_names))
    assert set(old_names).issubset(set(new_names))

    # Pre-existing integrity guard must still pass on the registered module.
    cpr_step._assert_not_monkeypatched()
    for sym in (
        "CprDistortionStepError",
        "cpr_distortion_diagnostics",
        "DEFAULT_CPR_DISTORTION_QC_PRESET",
        "CprDistortionQCPreset",
        "load_cpr_distortion_qc_preset",
        "evaluate_chairside_cpr_distortion_qc",
        "format_cpr_distortion_qc_status",
    ):
        assert sym in cpr_step.__all__


# ---------------------------------------------------------------------------
# 2. Unregistered standalone split (X-2 / X-B / Opus 219-1)
# ---------------------------------------------------------------------------


def test_02_unregistered_standalone_split_and_preset_immutability() -> None:
    spec = importlib.util.spec_from_file_location("_unregistered_cpr_219_probe", str(_STEP_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Intentionally NOT inserting into sys.modules!
    spec.loader.exec_module(mod)

    preset = mod.load_cpr_distortion_qc_preset()
    assert type(preset) is mod.CprDistortionQCPreset
    assert preset.preset_id == "cpr_distortion_qc_ivn_v1"
    assert preset == mod.load_cpr_distortion_qc_preset()
    assert hash(preset) == hash(mod.load_cpr_distortion_qc_preset())
    assert "CprDistortionQCPreset(" in repr(preset)

    with pytest.raises(AttributeError):
        preset.preset_id = "mutated"
    with pytest.raises(AttributeError):
        del preset.preset_id
    with pytest.raises(TypeError):
        class _BadPresetSub(mod.CprDistortionQCPreset):
            pass

    # Opus 219-1: unregistered evaluate MUST fail closed with INTEGRITY_CHECK_FAILED (no AttributeError/TypeError).
    with pytest.raises(mod.CprDistortionStepError, match="INTEGRITY_CHECK_FAILED"):
        mod.evaluate_chairside_cpr_distortion_qc(
            _circular_arch_points(),
            superior_axis_lps=(0.0, 0.0, 1.0),
        )


# ---------------------------------------------------------------------------
# 3. Hardened zero-echo preset loader (X-1 / X-C)
# ---------------------------------------------------------------------------


def test_03_default_preset_load_and_loader_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    preset = load_cpr_distortion_qc_preset()
    assert DEFAULT_CPR_DISTORTION_QC_PRESET == _PRESET_PATH
    assert preset.schema_version == 1
    assert preset.preset_id == "cpr_distortion_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.assumed_half_slab_width_mm == 8.0
    assert preset.assumed_slice_thickness_mm == 1.0
    assert preset.thresholds == CprDistortionThresholds(
        min_caustic_safety_ratio=1.25,
        max_arch_kink_angle_deg=25.0,
        max_out_of_plane_deviation_mm=1.5,
        max_slice_obliquity_deg=15.0,
        max_width_exaggeration_pct=5.0,
        max_segment_length_ratio=2.5,
        min_total_arch_length_mm=30.0,
    )

    # Path type rejections (bytes, bytes-PathLike, empty) with zero path echo.
    class _BytesPath:
        def __fspath__(self) -> bytes:
            return b"/secret/patient_phi/preset.json"

    for bad_path in (b"/secret/patient.json", _BytesPath(), "", "   ", 123):
        with pytest.raises(CprDistortionStepError) as ei:
            load_cpr_distortion_qc_preset(bad_path)  # type: ignore[arg-type]
        assert "secret" not in str(ei.value).lower()
        assert "patient" not in str(ei.value).lower()

    # Leaf symlink & parent-directory symlink rejected with zero path echo.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "valid_secret_case.json"
    real_file.write_text(_PRESET_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    leaf_link = tmp_path / "leaf_secret_link.json"
    leaf_link.symlink_to(real_file)
    with pytest.raises(CprDistortionStepError, match="SYMLINK_PATH_REJECTED") as ei:
        load_cpr_distortion_qc_preset(leaf_link)
    assert "secret" not in str(ei.value)

    parent_link = tmp_path / "parent_secret_link"
    parent_link.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(CprDistortionStepError, match="SYMLINK_PATH_REJECTED") as ei:
        load_cpr_distortion_qc_preset(parent_link / "valid_secret_case.json")
    assert "secret" not in str(ei.value)

    # Size cap (> 65536 bytes) rejected.
    huge_file = tmp_path / "huge.json"
    huge_file.write_text("{" + " " * 65_600 + "}", encoding="utf-8")
    with pytest.raises(CprDistortionStepError, match="PRESET_FILE_TOO_LARGE"):
        load_cpr_distortion_qc_preset(huge_file)

    # TOCTOU inode swap (lstat vs fstat mismatch) -> INVALID_FILE_DESCRIPTOR.
    orig_fstat = os.fstat

    def _fake_fstat(fd: int):
        st = orig_fstat(fd)
        return os.stat_result(
            (st.st_mode, st.st_ino + 999999, st.st_dev, st.st_nlink, st.st_uid, st.st_gid, st.st_size, st.st_atime, st.st_mtime, st.st_ctime)
        )

    monkeypatch.setattr(cpr_step._a219_os_mod, "fstat", _fake_fstat)
    with pytest.raises(CprDistortionStepError, match="INVALID_FILE_DESCRIPTOR"):
        load_cpr_distortion_qc_preset(real_file)
    monkeypatch.undo()

    # Strict JSON parser: duplicate keys, NaN, bool numeric, -0.0, extra/missing keys, bad disclaimer.
    dup_file = tmp_path / "dup.json"
    dup_file.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(CprDistortionStepError, match="DUPLICATE_JSON_KEY"):
        load_cpr_distortion_qc_preset(dup_file)

    nan_file = tmp_path / "nan.json"
    nan_text = _PRESET_PATH.read_text(encoding="utf-8").replace("8.0", "NaN", 1)
    nan_file.write_text(nan_text, encoding="utf-8")
    with pytest.raises(CprDistortionStepError, match="NON_FINITE_JSON_CONSTANT"):
        load_cpr_distortion_qc_preset(nan_file)

    neg_zero_file = tmp_path / "neg_zero.json"
    neg_zero_text = _PRESET_PATH.read_text(encoding="utf-8").replace(": 5.0", ": -0.0", 1)
    neg_zero_file.write_text(neg_zero_text, encoding="utf-8")
    with pytest.raises(CprDistortionStepError, match="NEGATIVE_ZERO_REJECTED"):
        load_cpr_distortion_qc_preset(neg_zero_file)

    bad_bool = _valid_preset_dict()
    bad_bool["assumptions"]["assumed_half_slab_width_mm"] = True
    f_bool = tmp_path / "bad_bool.json"
    f_bool.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(CprDistortionStepError, match="INVALID_NUMERIC_PARAMETER"):
        load_cpr_distortion_qc_preset(f_bool)

    extra_key = _valid_preset_dict()
    extra_key["extra"] = 1
    f_extra = tmp_path / "extra.json"
    f_extra.write_text(json.dumps(extra_key), encoding="utf-8")
    with pytest.raises(CprDistortionStepError, match="INVALID_TOP_LEVEL_KEYS"):
        load_cpr_distortion_qc_preset(f_extra)

    # F06 / PHI disclaimer & preset_id rejections with zero echo.
    for poison in (
        "Ngưỡng 850 HU không hợp lệ",
        "Đơn vị 5 µm",
        "Cấm dấu / trong nhãn",
        "Cấm dấu \\ trong nhãn",
        "Đo mật độ xương",
        "Threshold calibrated value",
        "image_orientation_patient",
        "Nguyễn Văn Minh 0901234567",
    ):
        d_bad = _valid_preset_dict()
        d_bad["disclaimer_vi"] = poison
        fp = tmp_path / "poison_disclaimer.json"
        fp.write_text(json.dumps(d_bad, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(CprDistortionStepError, match="DISCLAIMER_POLICY_REJECTED") as ei:
            load_cpr_distortion_qc_preset(fp)
        assert poison not in str(ei.value)

    d_pid = _valid_preset_dict()
    d_pid["preset_id"] = "image_position_patient_mm"
    f_pid = tmp_path / "poison_pid.json"
    f_pid.write_text(json.dumps(d_pid), encoding="utf-8")
    with pytest.raises(CprDistortionStepError, match="INVALID_PRESET_ID"):
        load_cpr_distortion_qc_preset(f_pid)


# ---------------------------------------------------------------------------
# 4. Chairside UNKNOWN, Upstream FAIL, Anti-Forgery & Verified PASS
# ---------------------------------------------------------------------------


def test_04_unmeasured_unknown_upstream_fail_and_verified_pass() -> None:
    pts = _circular_arch_points(radius_mm=20.0, n_points=17)
    aff = np.diag([0.25, 0.25, 0.25, 1.0])

    # 1) Default unverified chairside call -> honest UNKNOWN (upstream PASS preserved verbatim).
    b_unk = evaluate_chairside_cpr_distortion_qc(pts, volume_affine_lps=aff)
    assert type(b_unk["qc"]) is CprDistortionQC
    assert b_unk["diagnostics"]["status"] == "PASS"
    assert b_unk["upstream_status"] == "PASS"
    assert b_unk["status"] == "UNKNOWN"
    assert b_unk["passed"] is False
    assert b_unk["adapter_reasons"] == (
        "ARCH_CURVE_TRACING_UNVERIFIED",
        "CPR_SUPERIOR_AXIS_FROM_VOLUME_AXIS",
        "CPR_SLAB_HALF_WIDTH_ASSUMED",
        "CPR_SITE_OBLIQUITY_CHECKS_ABSENT",
    )
    assert b_unk["failure_reasons"] == b_unk["adapter_reasons"]
    assert b_unk["slice_thickness_mm"] == pytest.approx(0.25)
    assert b_unk["slice_thickness_source"] == "volume_affine_spacing"
    json.dumps(b_unk["diagnostics"], allow_nan=False, ensure_ascii=False)
    lines_unk = _assert_clean_status(format_cpr_distortion_qc_status(b_unk))
    assert "UNKNOWN (ARCH_CURVE_TRACING_UNVERIFIED)" in lines_unk[0]

    # 2) Upstream FAIL preservation (exact CAUSTIC_SLICE_FOLDOVER_RISK + obliquity; X-A 3-line FAIL!).
    b_fail = evaluate_chairside_cpr_distortion_qc(
        pts,
        site_checks=[_oblique_site(angle_deg=30.0)],
        volume_affine_lps=aff,
        half_slab_width_mm=22.0,
    )
    assert b_fail["upstream_status"] == "FAIL"
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert "CAUSTIC_SLICE_FOLDOVER_RISK" in b_fail["failure_reasons"]
    assert "SLICE_OBLIQUITY_EXCEEDED" in b_fail["failure_reasons"]
    assert "RIDGE_WIDTH_EXAGGERATION_EXCEEDED" in b_fail["failure_reasons"]
    assert "ARCH_CURVE_TRACING_UNVERIFIED" in b_fail["adapter_reasons"]
    assert "CPR_SUPERIOR_AXIS_FROM_VOLUME_AXIS" in b_fail["adapter_reasons"]
    lines_fail = _assert_clean_status(format_cpr_distortion_qc_status(b_fail))
    assert lines_fail[0].startswith("QC biến dạng độ cong và độ xiên lát cắt CPR: FAIL ·")
    assert "CAUSTIC_SLICE_FOLDOVER_RISK" in lines_fail[1]
    assert "ma trận thể tích" in lines_fail[2]

    # 3) Verified chairside PASS (all 4 input forms: control_points, pano ArchCurve, CprArchCurveSpec, dict).
    arch_obj = _make_pano_arch_curve(np.asarray(pts, dtype=np.float64), jaw="lower")
    curve_spec = CprArchCurveSpec(
        curve_id="ARCH_VERIFIED",
        control_points_lps=pts,
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=8.0,
        slice_thickness_mm=0.5,
    )
    curve_dict = {
        "curve_id": "ARCH_DICT_01",
        "control_points_lps": np.asarray(pts, dtype=np.float64),
        "superior_axis_lps": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        "half_slab_width_mm": np.float64(8.0),
        "slice_thickness_mm": np.float64(0.5),
    }
    site_spec = CprSliceSiteCheckSpec(
        site_id="SITE_31",
        site_point_lps=(0.0, 20.0, 0.0),
        local_ridge_tangent_lps=(-1.0, 0.0, 0.0),
        measured_buccolingual_width_mm=6.2,
    )
    for inp, extra_kw in (
        (pts, {"superior_axis_lps": (0.0, 0.0, 1.0), "half_slab_width_mm": 8.0}),
        (arch_obj, {"superior_axis_lps": np.array([0.0, 0.0, 1.0]), "half_slab_width_mm": 8.0}),
        (curve_spec, {}),
        (curve_dict, {}),
    ):
        b_pass = evaluate_chairside_cpr_distortion_qc(
            inp,
            site_checks=[site_spec],
            arch_curve_verified=True,
            site_measurements_verified=True,
            **extra_kw,
        )
        assert b_pass["status"] == "PASS"
        assert b_pass["passed"] is True
        assert b_pass["adapter_reasons"] == ()
        assert b_pass["failure_reasons"] == ()
        assert b_pass["review_mode"] == "draft_ai"
        assert b_pass["evidence_tier"] == "ESTIMATED"
        assert b_pass["requires_doctor_confirmation"] is True
        lines_pass = _assert_clean_status(format_cpr_distortion_qc_status(b_pass))
        assert lines_pass[0].startswith("QC biến dạng độ cong và độ xiên lát cắt CPR: PASS ·")


# ---------------------------------------------------------------------------
# 5. Anti-forgery attestation (X-4 / Opus 219-3), affine sign-norm & limits (219-5)
# ---------------------------------------------------------------------------


def test_05_antiforgery_affine_sign_norm_limits_and_monkeypatch_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    pts = _circular_arch_points(radius_mm=20.0, n_points=17)
    aff_pos = np.diag([0.25, 0.25, 0.25, 1.0])
    # Right-handed affine with det=+1 whose k-column points along -Z (0, 0, -0.25):
    aff_flipped_k = np.diag([0.25, -0.25, -0.25, 1.0])

    # Non-bool attestation flags rejected.
    with pytest.raises(CprDistortionStepError, match="INVALID_BOOL"):
        evaluate_chairside_cpr_distortion_qc(pts, superior_axis_lps=(0, 0, 1), arch_curve_verified=1)  # type: ignore[arg-type]
    with pytest.raises(CprDistortionStepError, match="INVALID_BOOL"):
        evaluate_chairside_cpr_distortion_qc(pts, superior_axis_lps=(0, 0, 1), site_measurements_verified=1)  # type: ignore[arg-type]

    # Opus 219-3: arch_curve_verified=True rejects volume-derived superior axis and assumed half-slab.
    with pytest.raises(CprDistortionStepError, match="EXPLICIT_SUPERIOR_AXIS_REQUIRED_WHEN_VERIFIED"):
        evaluate_chairside_cpr_distortion_qc(
            pts,
            volume_affine_lps=aff_pos,
            half_slab_width_mm=8.0,
            arch_curve_verified=True,
        )
    with pytest.raises(CprDistortionStepError, match="EXPLICIT_SLAB_WIDTH_REQUIRED_WHEN_VERIFIED"):
        evaluate_chairside_cpr_distortion_qc(
            pts,
            superior_axis_lps=(0.0, 0.0, 1.0),
            arch_curve_verified=True,
        )

    # X-4: site_measurements_verified=True rejects None or empty site_checks.
    for empty_sites in (None, (), []):
        with pytest.raises(CprDistortionStepError, match="VERIFIED_SITE_CHECKS_REQUIRED"):
            evaluate_chairside_cpr_distortion_qc(
                pts,
                site_checks=empty_sites,
                superior_axis_lps=(0.0, 0.0, 1.0),
                half_slab_width_mm=8.0,
                site_measurements_verified=True,
            )

    # Opus 219-3: sign-normalize derived affine k-axis so dot(axis, (0, 0, 1)) > 0.
    b_flip = evaluate_chairside_cpr_distortion_qc(pts, volume_affine_lps=aff_flipped_k)
    sup_out = b_flip["diagnostics"]["curves"][0]["superior_axis_unit_lps"]
    assert sup_out == pytest.approx([0.0, 0.0, 1.0], abs=1e-12)
    assert "CPR_SUPERIOR_AXIS_FROM_VOLUME_AXIS" in b_flip["adapter_reasons"]

    # Missing both superior_axis_lps and volume_affine_lps -> fail closed.
    with pytest.raises(CprDistortionStepError, match="MISSING_SUPERIOR_AXIS_OR_AFFINE"):
        evaluate_chairside_cpr_distortion_qc(pts)

    # Conflicting superior_axis_lps vs volume_affine_lps -> fail closed.
    with pytest.raises(CprDistortionStepError, match="INCONSISTENT_SUPERIOR_AXIS"):
        evaluate_chairside_cpr_distortion_qc(
            pts,
            superior_axis_lps=(1.0, 0.0, 0.0),
            volume_affine_lps=aff_pos,
        )

    # Left-handed (det < 0) and sheared affines rejected.
    aff_lh = np.diag([0.25, 0.25, -0.25, 1.0])
    with pytest.raises(CprDistortionStepError, match="NON_RIGHT_HANDED_AFFINE"):
        evaluate_chairside_cpr_distortion_qc(pts, volume_affine_lps=aff_lh)

    aff_shear = np.array([[0.25, 0.05, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], [0.0, 0.0, 0.25, 0.0], [0.0, 0.0, 0.0, 1.0]])
    with pytest.raises(CprDistortionStepError, match="NON_ORTHONORMAL_AFFINE"):
        evaluate_chairside_cpr_distortion_qc(pts, volume_affine_lps=aff_shear)

    # NumPy bool scalar / bool array rejected (X-3).
    with pytest.raises(CprDistortionStepError, match="INVALID_NUMERIC_TYPE"):
        evaluate_chairside_cpr_distortion_qc(
            pts, superior_axis_lps=(0, 0, 1), half_slab_width_mm=np.bool_(True)  # type: ignore[arg-type]
        )
    with pytest.raises(CprDistortionStepError, match="INVALID_CONTROL_POINTS"):
        evaluate_chairside_cpr_distortion_qc(np.ones((5, 3), dtype=bool), superior_axis_lps=(0, 0, 1))

    # Opus 219-5: cap M at _MAX_CONTROL_POINTS = 1024 (1024 accepted, 1025 rejected).
    pts_1024 = np.asarray(_circular_arch_points(radius_mm=30.0, n_points=1024), dtype=np.float64)
    b_1024 = evaluate_chairside_cpr_distortion_qc(
        _make_pano_arch_curve(pts_1024),
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=8.0,
    )
    assert b_1024["diagnostics"]["curves"][0]["n_control_points"] == 1024

    pts_1025 = np.asarray(_circular_arch_points(radius_mm=30.0, n_points=1025), dtype=np.float64)
    with pytest.raises(CprDistortionStepError, match="INVALID_CONTROL_POINT_COUNT"):
        evaluate_chairside_cpr_distortion_qc(pts_1025, superior_axis_lps=(0.0, 0.0, 1.0))

    # Opus 219-2: monkeypatching globals fails closed via pinned integrity check.
    monkeypatch.setattr(cpr_step, "cpr_distortion_diagnostics", lambda *a, **k: {"status": "PASS"})
    with pytest.raises(CprDistortionStepError, match="MONKEYPATCH_DETECTED"):
        evaluate_chairside_cpr_distortion_qc(pts, superior_axis_lps=(0.0, 0.0, 1.0))
    monkeypatch.undo()

    monkeypatch.setattr(phi_guard_mod, "validate_clean_identifier", lambda v, **k: str(v))
    with pytest.raises(CprDistortionStepError, match="MONKEYPATCH_DETECTED"):
        evaluate_chairside_cpr_distortion_qc(pts, superior_axis_lps=(0.0, 0.0, 1.0))
    monkeypatch.undo()


# ---------------------------------------------------------------------------
# 6. SE(3) invariance, read-only ReviewGraph, zero-echo PHI, formatter tamper
# ---------------------------------------------------------------------------


def test_06_se3_invariance_review_graph_zero_echo_and_formatter_tamper() -> None:
    pts = _circular_arch_points(radius_mm=20.0, n_points=17)
    site = _orthogonal_site(radius_mm=20.0)
    rg = ReviewGraph()
    rg.add(Artifact(id="cpr-219-plan", kind="implant_plan", version=1, state="draft_ai"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    b0 = evaluate_chairside_cpr_distortion_qc(
        pts,
        site_checks=[site],
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=8.0,
        arch_curve_verified=True,
        site_measurements_verified=True,
        review_graph=rg,
    )
    assert (rg.a, rg.log) == rg_snap
    assert rg.a["cpr-219-plan"].state == "draft_ai"

    # SE(3) 1000 mm translation + SO(3) rotation invariance.
    rot, trans = _deterministic_se3(seed=219)
    pts_t = tuple(tuple((rot @ np.asarray(p) + trans).tolist()) for p in pts)
    sup_t = tuple((rot @ np.array([0.0, 0.0, 1.0])).tolist())
    site_t = {
        "site_id": site["site_id"],
        "site_point_lps": tuple((rot @ np.asarray(site["site_point_lps"]) + trans).tolist()),
        "local_ridge_tangent_lps": tuple((rot @ np.asarray(site["local_ridge_tangent_lps"])).tolist()),
        "measured_buccolingual_width_mm": site["measured_buccolingual_width_mm"],
    }
    b1 = evaluate_chairside_cpr_distortion_qc(
        pts_t,
        site_checks=[site_t],
        superior_axis_lps=sup_t,
        half_slab_width_mm=8.0,
        arch_curve_verified=True,
        site_measurements_verified=True,
    )
    assert b1["status"] == b0["status"] == "PASS"
    assert b1["failure_reasons"] == b0["failure_reasons"] == ()
    assert b1["adapter_reasons"] == b0["adapter_reasons"] == ()
    for k in (
        "min_radius_of_curvature_mm",
        "caustic_safety_ratio",
        "max_arch_kink_angle_deg",
        "max_out_of_plane_deviation_mm",
        "max_slice_obliquity_deg",
        "max_width_exaggeration_pct",
        "min_total_arch_length_mm",
    ):
        assert b1["diagnostics"]["summary"][k] == pytest.approx(b0["diagnostics"]["summary"][k], abs=1e-9)

    # Corrupted / subclass ReviewGraph rejected read-only.
    class _SubRG(ReviewGraph):
        pass

    with pytest.raises(CprDistortionStepError):
        evaluate_chairside_cpr_distortion_qc(pts, superior_axis_lps=(0, 0, 1), review_graph=_SubRG())

    # Zero-echo PHI error paths (__cause__ is None).
    secret = "Nguyen Van An 0912345678"
    with pytest.raises(CprDistortionStepError) as ei:
        evaluate_chairside_cpr_distortion_qc(pts, superior_axis_lps=(0, 0, 1), case_tag=secret)
    assert secret not in str(ei.value) and "0912345678" not in str(ei.value)
    assert ei.value.__cause__ is None

    # Formatter fallback & tamper fail-closed (Opus X-D).
    fallback_none = format_cpr_distortion_qc_status(None)
    fallback_err = format_cpr_distortion_qc_status(b0, error_code="SECRET_ERR_99")
    assert fallback_none == fallback_err
    assert "SECRET_ERR_99" not in fallback_err
    fb_lines = _assert_clean_status(fallback_none, expected_lines=1)
    assert "UNKNOWN (QC_UNAVAILABLE)" in fb_lines[0]

    # Sweep straight arch (min_r=None) and 90-degree singular site (max_exag=None).
    b_straight = evaluate_chairside_cpr_distortion_qc(
        [(0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (40.0, 0.0, 0.0)],
        site_checks=[
            {
                "site_id": "S_STR",
                "site_point_lps": (20.0, 0.0, 0.0),
                "local_ridge_tangent_lps": (1.0, 0.0, 0.0),
                "measured_buccolingual_width_mm": 5.5,
            }
        ],
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=8.0,
        arch_curve_verified=True,
        site_measurements_verified=True,
    )
    _assert_clean_status(format_cpr_distortion_qc_status(b_straight))

    b_sing = evaluate_chairside_cpr_distortion_qc(
        pts,
        site_checks=[_oblique_site(angle_deg=90.0)],
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=8.0,
        arch_curve_verified=True,
        site_measurements_verified=True,
    )
    assert b_sing["status"] == "FAIL"
    assert b_sing["diagnostics"]["summary"]["max_width_exaggeration_pct"] is None
    lines_sing = _assert_clean_status(format_cpr_distortion_qc_status(b_sing))
    assert lines_sing[0].startswith("QC biến dạng độ cong và độ xiên lát cắt CPR: FAIL ·")

    # Tamper attacks against an UNKNOWN bundle -> every single one forces static fallback!
    b_unk = evaluate_chairside_cpr_distortion_qc(pts, volume_affine_lps=np.diag([0.25, 0.25, 0.25, 1.0]))
    tamper_mutations = [
        lambda d: d.update({"status": "PASS", "passed": True}),
        lambda d: d.update({"adapter_reasons": (), "failure_reasons": (), "status": "PASS", "passed": True}),
        lambda d: d.update({"arch_curve_verified": True}),
        lambda d: d.update({"site_measurements_verified": True}),
        lambda d: d.update({"review_mode": "approved"}),
        lambda d: d["diagnostics"]["curves"][0].update({"n_sites": 1}),
        lambda d: d["diagnostics"]["curves"][0].update({"failure_reasons": ["ARCH_LENGTH_INSUFFICIENT"]}),
    ]
    for mutate in tamper_mutations:
        tampered = copy.deepcopy({k: v for k, v in b_unk.items() if k != "qc"})
        mutate(tampered)
        assert format_cpr_distortion_qc_status(tampered) == fallback_none


# ---------------------------------------------------------------------------
# 7. Mandatory real BlueSky demo bundles (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key,jaw", [("real_lower", "lower"), ("real_upper", "upper")])
def test_07_real_bluesky_bundles_cpr_distortion_adapter(case_key: str, jaw: str) -> None:
    """Synthetic arch curves anchored on real_lower / real_upper CBCT_LPS volume geometry."""
    from ImplantVNLib.logic import implant_edit, real_sample

    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")

    pose = implant_edit.estimated_view_pose(bundle)
    anchor = tuple(float(x) for x in pose.platform_lps)
    aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    # Center a smooth 22 mm dental arch anchored at the real bundle's CBCT_LPS platform height.
    arch_center = (anchor[0], anchor[1] - 22.0, anchor[2])
    pts_np = np.asarray(_circular_arch_points(radius_mm=22.0, n_points=19, center=arch_center), dtype=np.float64)
    pano_arch = _make_pano_arch_curve(pts_np, jaw=jaw)

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-cpr-219", kind="implant_plan", version=1, state="draft_ai"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    # 1) Unverified chairside call with real bundle.volume_affine_lps -> honest UNKNOWN.
    b_unk = evaluate_chairside_cpr_distortion_qc(
        pano_arch,
        volume_affine_lps=aff,
        case_tag=f"cpr-{case_key}",
        review_graph=rg,
    )
    assert b_unk["upstream_status"] == "PASS"
    assert b_unk["status"] == "UNKNOWN"
    assert b_unk["passed"] is False
    assert b_unk["adapter_reasons"] == (
        "ARCH_CURVE_TRACING_UNVERIFIED",
        "CPR_SUPERIOR_AXIS_FROM_VOLUME_AXIS",
        "CPR_SLAB_HALF_WIDTH_ASSUMED",
        "CPR_SITE_OBLIQUITY_CHECKS_ABSENT",
    )
    assert (rg.a, rg.log) == rg_snap
    lines_unk = _assert_clean_status(format_cpr_distortion_qc_status(b_unk))
    assert "UNKNOWN (" in lines_unk[0]

    # 2) Wide slab (half_slab_width_mm = R + 2 = 24 mm) + 30-deg oblique site -> FAIL preserved!
    b_fail = evaluate_chairside_cpr_distortion_qc(
        pano_arch,
        site_checks=[_oblique_site(angle_deg=30.0, radius_mm=22.0, center=arch_center)],
        volume_affine_lps=aff,
        half_slab_width_mm=24.0,
        case_tag=f"cpr-{case_key}",
        review_graph=rg,
    )
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert "CAUSTIC_SLICE_FOLDOVER_RISK" in b_fail["failure_reasons"]
    assert "SLICE_OBLIQUITY_EXCEEDED" in b_fail["failure_reasons"]
    assert "RIDGE_WIDTH_EXAGGERATION_EXCEEDED" in b_fail["failure_reasons"]
    lines_fail = _assert_clean_status(format_cpr_distortion_qc_status(b_fail))
    assert lines_fail[0].startswith("QC biến dạng độ cong và độ xiên lát cắt CPR: FAIL ·")

    # 3) Explicit superior axis + explicit slab + verified orthogonal site -> PASS (draft_ai, ESTIMATED).
    b_pass = evaluate_chairside_cpr_distortion_qc(
        pano_arch,
        site_checks=[_orthogonal_site(radius_mm=22.0, center=arch_center)],
        superior_axis_lps=(0.0, 0.0, 1.0),
        volume_affine_lps=aff,
        half_slab_width_mm=8.0,
        arch_curve_verified=True,
        site_measurements_verified=True,
        case_tag=f"cpr-{case_key}",
        review_graph=rg,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["adapter_reasons"] == ()
    assert b_pass["failure_reasons"] == ()
    assert b_pass["review_mode"] == "draft_ai"
    assert b_pass["requires_doctor_confirmation"] is True
    assert (rg.a, rg.log) == rg_snap
    lines_pass = _assert_clean_status(format_cpr_distortion_qc_status(b_pass))
    assert lines_pass[0].startswith("QC biến dạng độ cong và độ xiên lát cắt CPR: PASS ·")

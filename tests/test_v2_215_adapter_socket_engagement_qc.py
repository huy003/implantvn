"""V2-215 (ADAPTER-SOCKET-ENGAGEMENT-QC): Chairside preset, ROI crop & adapter tests.

Covers Wave 27 Slice 2 (#215) plus Opus Step 2 review gates (X-1..X-4, 215-1..215-3, T-1..T-4).
RESEARCH ONLY — synthetic analytic phantoms and local anonymized demo bundles; not clinical validation.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_LIB = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB))

import ivn.frames as ivn_frames
import ivn.phi_f06_guard as ivn_guard
from ivn.phi_f06_guard import validate_clean_identifier
from ivn.review import Artifact, ReviewGraph
from ivn.socket_engagement_qc import (
    ImmediateSocketEngagementQC,
    SOCKET_ENGAGEMENT_FAILURE_REASONS,
    SocketEngagementThresholds,
    SocketImplantSpec,
    evaluate_immediate_socket_engagement_qc,
)
from ImplantVNLib.logic.implant_edit import EditPose
import ImplantVNLib.logic.socket_engagement_step as step_mod
from ImplantVNLib.logic.socket_engagement_step import (
    DEFAULT_SOCKET_ENGAGEMENT_QC_PRESET,
    SocketEngagementQCPreset,
    SocketEngagementStepError,
    crop_socket_mask_roi_zyx,
    evaluate_chairside_socket_engagement_qc,
    format_socket_engagement_qc_status,
    immediate_socket_engagement_diagnostics,
    load_socket_engagement_qc_preset,
)

_STEP_PATH = _SLICER_LIB / "ImplantVNLib" / "logic" / "socket_engagement_step.py"
_PRESET_PATH = _REPO_ROOT / "config" / "presets" / "socket_engagement_qc_ivn.json"
_EXISTING_LINE_COUNT = 707


# --------------------------------------------------------------------------- helpers


def _rotation_matrix(axis: Tuple[float, float, float], angle_deg: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    ux, uy, uz = float(ax[0]), float(ax[1]), float(ax[2])
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(ax, ax)


def _make_affine(origin: np.ndarray, spacing: np.ndarray, direction: np.ndarray) -> np.ndarray:
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = direction * spacing[np.newaxis, :]
    aff[:3, 3] = origin
    return aff


def _make_passing_phantom(
    *,
    spacing_mm: float = 0.5,
    pad_mm: float = 12.0,
    void_y: Tuple[float, float] = (2.0, 3.2),
    void_z: Tuple[float, float] = (0.0, 5.0),
    bone_y: Tuple[float, float] = (-6.5, 6.5),
    bone_z: Tuple[float, float] = (-1.0, 14.0),
    bone_x: Tuple[float, float] = (-6.5, 6.5),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build analytic CBCT_LPS phantom centered around platform=(0,0,0), axis=(0,0,1), buccal=(0,1,0)."""
    sp = np.array([spacing_mm, spacing_mm, spacing_mm], dtype=np.float64)
    origin = np.array([-pad_mm, -pad_mm, -4.0], dtype=np.float64)
    direction = np.eye(3, dtype=np.float64)
    nx = int(round((2.0 * pad_mm) / spacing_mm)) + 1
    ny = int(round((2.0 * pad_mm) / spacing_mm)) + 1
    nz = int(round(22.0 / spacing_mm)) + 1
    iz, iy, ix = np.indices((nz, ny, nx), dtype=np.float64)
    x_mm = origin[0] + ix * sp[0]
    y_mm = origin[1] + iy * sp[1]
    z_mm = origin[2] + iz * sp[2]
    bone = (
        (x_mm >= bone_x[0]) & (x_mm <= bone_x[1])
        & (y_mm >= bone_y[0]) & (y_mm <= bone_y[1])
        & (z_mm >= bone_z[0]) & (z_mm <= bone_z[1])
    )
    void = (
        (np.abs(x_mm) <= 3.0)
        & (y_mm >= void_y[0]) & (y_mm <= void_y[1])
        & (z_mm >= void_z[0]) & (z_mm <= void_z[1])
    )
    return bone, void, origin, sp, direction


def _make_standard_pose(
    *,
    platform: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    diameter_mm: float = 4.0,
    length_mm: float = 10.0,
) -> EditPose:
    return EditPose(
        platform_lps=platform,
        axis_lps=axis,
        diameter_mm=diameter_mm,
        length_mm=length_mm,
    )


def _assert_lines_f06_clean(status_text: str) -> None:
    lines = status_text.splitlines()
    assert len(lines) == 3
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


def _resolve_demo_bundle_dir() -> Optional[Path]:
    candidates = []
    for env_var in ("IMPLANTVN_DEMO_BUNDLE_DIR", "IVN_EXTERNAL_SAMPLES_DIR"):
        val = os.environ.get(env_var, "").strip()
        if val:
            candidates.append(Path(val))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for c in candidates:
        if (c / "real_lower" / "manifest.json").is_file() and (c / "real_upper" / "manifest.json").is_file():
            return c
    return None


# --------------------------------------------------------------------------- 1. AST & hygiene (X-1)


def test_append_only_hygiene_py39_ast_and_no_duplicate_bindings() -> None:
    src = _STEP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_STEP_PATH), feature_version=(3, 9))

    # Zero case-insensitive legacy ortho branding across all 3 slice files
    banned = "".join(["ce", "ph", "vn"])
    for fp in (_STEP_PATH, _PRESET_PATH, Path(__file__).resolve()):
        assert banned not in fp.read_text(encoding="utf-8").lower()

    # Zero duplicate top-level bindings across whole file (exempting only __all__)
    seen: Dict[str, int] = {}
    appended_nodes = []
    for node in tree.body:
        names = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    names.append(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.append(alias.asname or alias.name.split(".")[0])
        for nm in names:
            if nm != "__all__":
                assert nm not in seen, f"Duplicate top-level binding {nm!r} at L{node.lineno} (prev L{seen[nm]})"
                seen[nm] = node.lineno
            if node.lineno > _EXISTING_LINE_COUNT and nm.startswith("_") and nm != "__all__":
                assert nm.startswith("_a215_"), f"Unprefixed private symbol {nm!r} at L{node.lineno}"
        if node.lineno > _EXISTING_LINE_COUNT:
            appended_nodes.append(node)

    # AST-based zero @dataclass and zero dataclasses/re imports in appended block (X-1)
    for node in appended_nodes:
        for sub in ast.walk(node):
            if isinstance(sub, ast.ClassDef):
                for dec in sub.decorator_list:
                    dec_text = ast.dump(dec)
                    assert "dataclass" not in dec_text.lower()
            elif isinstance(sub, ast.Import):
                for alias in sub.names:
                    assert alias.name != "dataclasses"
                    assert alias.name != "re"
            elif isinstance(sub, ast.ImportFrom):
                assert (sub.module or "") != "dataclasses"
                assert (sub.module or "") != "re"
                for alias in sub.names:
                    assert "dataclass" not in alias.name.lower()
                    assert not (alias.asname and "dataclass" in alias.asname.lower())


# --------------------------------------------------------------------------- 2. Unregistered load (X-1)


def test_unregistered_spec_from_file_location_and_frozen_preset() -> None:
    unreg_name = "_unreg_215_socket_engagement_step"
    assert unreg_name not in sys.modules
    spec = importlib.util.spec_from_file_location(unreg_name, _STEP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    assert unreg_name not in sys.modules
    spec.loader.exec_module(mod)
    assert unreg_name not in sys.modules

    p1 = mod.load_socket_engagement_qc_preset()
    p2 = mod.load_socket_engagement_qc_preset()
    assert type(p1) is mod.SocketEngagementQCPreset
    assert p1 == p2
    assert hash(p1) == hash(p2)
    assert "SocketEngagementQCPreset(" in repr(p1)
    assert (p1 == "other") is False

    with pytest.raises(AttributeError):
        p1.preset_id = "tampered"
    with pytest.raises(AttributeError):
        del p1.preset_id

    class _SubPreset(mod.SocketEngagementQCPreset):
        __slots__ = ()

    with pytest.raises(mod.SocketEngagementStepError, match="SUBCLASS_REJECTED"):
        _SubPreset(
            1, "id", "ivn_estimated_no_bsr_formula", p1.thresholds, 0.0, 6.0, 36, 32, p1.disclaimer_vi
        )

    bone, void, origin, spacing, direction = _make_passing_phantom()
    bundle = mod.evaluate_chairside_socket_engagement_qc(
        _make_standard_pose(),
        bone,
        socket_void_mask_zyx=void,
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
        buccal_dir_lps=(0.0, 1.0, 0.0),
        collar_height_mm=0.0,
        bone_geometry_certified=True,
    )
    assert bundle["status"] == "PASS"
    assert mod.format_socket_engagement_qc_status(bundle).startswith("PASS")
    assert unreg_name not in sys.modules


# --------------------------------------------------------------------------- 3. Preset default & hardening (T-3)


def test_default_preset_loads_and_passes_f06_guard() -> None:
    assert DEFAULT_SOCKET_ENGAGEMENT_QC_PRESET == _PRESET_PATH
    preset = load_socket_engagement_qc_preset()
    assert type(preset) is SocketEngagementQCPreset
    assert preset.schema_version == 1
    assert preset.preset_id == "socket_engagement_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.assumed_collar_height_mm == 0.0
    assert preset.default_probe_max_mm == 6.0
    assert preset.default_n_angles == 36
    assert preset.default_n_depths == 32
    assert preset.thresholds == SocketEngagementThresholds(
        min_apical_engagement_mm=4.0,
        min_circumferential_contact_deg=270.0,
        max_ungrafted_jumping_gap_mm=2.0,
        min_buccal_plate_mm=1.5,
        min_palatal_engagement_fraction=0.6,
    )
    validate_clean_identifier(
        preset.disclaimer_vi,
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )


class _BytesPathLike:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __fspath__(self) -> bytes:
        return self._payload


@pytest.mark.parametrize(
    "case_name",
    [
        "leaf_symlink",
        "parent_symlink",
        "relative_symlink",
        "directory",
        "too_large",
        "invalid_utf8",
        "nan_const",
        "inf_const",
        "duplicate_key",
        "negative_zero",
        "bool_as_int",
        "bool_as_float",
        "bytes_path",
        "bytes_pathlike",
        "empty_str",
        "whitespace_str",
        "missing_top_key",
        "extra_top_key",
        "nonzero_collar_assumption",
        "bad_n_angles",
        "bad_palatal_bound",
        "disclaimer_slash",
        "disclaimer_micro",
        "disclaimer_f06_hu",
        "disclaimer_f06_d2",
        "disclaimer_f06_cort",
        "disclaimer_f06_calibrated",
        "disclaimer_phi_name",
    ],
)
def test_preset_loader_zero_echo_hardening_parametrized(
    case_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_data = json.loads(_PRESET_PATH.read_text(encoding="utf-8"))
    secret_marker = "SECRET_ZERO_ECHO_TOKEN_991827"
    target: Any = tmp_path / f"{case_name}_{secret_marker}.json"

    def _write_json(obj: Any, path: Path = target) -> Path:
        path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        return path

    if case_name == "leaf_symlink":
        real_f = _write_json(base_data, tmp_path / "real.json")
        link_f = tmp_path / f"leaf_{secret_marker}.json"
        link_f.symlink_to(real_f)
        target = link_f
    elif case_name == "parent_symlink":
        real_d = tmp_path / "real_dir"
        real_d.mkdir()
        _write_json(base_data, real_d / "preset.json")
        link_d = tmp_path / f"dir_{secret_marker}"
        link_d.symlink_to(real_d, target_is_directory=True)
        target = link_d / "preset.json"
    elif case_name == "relative_symlink":
        real_f = _write_json(base_data, tmp_path / "real_rel.json")
        link_f = tmp_path / f"rel_{secret_marker}.json"
        link_f.symlink_to(real_f)
        monkeypatch.chdir(tmp_path)
        target = Path(link_f.name)
    elif case_name == "directory":
        target.mkdir()
    elif case_name == "too_large":
        target.write_bytes(b" " * 65537)
    elif case_name == "invalid_utf8":
        target.write_bytes(b"\xff\xfe\xfd" + secret_marker.encode("ascii"))
    elif case_name == "nan_const":
        raw_txt = json.dumps(base_data).replace("4.0", "NaN", 1)
        target.write_text(raw_txt, encoding="utf-8")
    elif case_name == "inf_const":
        raw_txt = json.dumps(base_data).replace("4.0", "Infinity", 1)
        target.write_text(raw_txt, encoding="utf-8")
    elif case_name == "duplicate_key":
        raw_txt = '{"schema_version": 1, "schema_version": 1}'
        target.write_text(raw_txt, encoding="utf-8")
    elif case_name == "negative_zero":
        raw_txt = json.dumps(base_data).replace('"assumed_collar_height_mm": 0.0', '"assumed_collar_height_mm": -0.0')
        target.write_text(raw_txt, encoding="utf-8")
    elif case_name == "bool_as_int":
        base_data["assumptions"]["default_n_angles"] = True
        _write_json(base_data)
    elif case_name == "bool_as_float":
        base_data["parameters"]["min_apical_engagement_mm"] = True
        _write_json(base_data)
    elif case_name == "bytes_path":
        target = f"/tmp/{secret_marker}.json".encode("utf-8")
    elif case_name == "bytes_pathlike":
        target = _BytesPathLike(f"/tmp/{secret_marker}.json".encode("utf-8"))
    elif case_name == "empty_str":
        target = ""
    elif case_name == "whitespace_str":
        target = "   \t  "
    elif case_name == "missing_top_key":
        del base_data["disclaimer_vi"]
        _write_json(base_data)
    elif case_name == "extra_top_key":
        base_data[secret_marker] = 1
        _write_json(base_data)
    elif case_name == "nonzero_collar_assumption":
        base_data["assumptions"]["assumed_collar_height_mm"] = 1.5
        _write_json(base_data)
    elif case_name == "bad_n_angles":
        base_data["assumptions"]["default_n_angles"] = 4
        _write_json(base_data)
    elif case_name == "bad_palatal_bound":
        base_data["parameters"]["min_palatal_engagement_fraction"] = 1.5
        _write_json(base_data)
    elif case_name == "disclaimer_slash":
        base_data["disclaimer_vi"] = f"ESTIMATED a/b {secret_marker}"
        _write_json(base_data)
    elif case_name == "disclaimer_micro":
        base_data["disclaimer_vi"] = f"ESTIMATED 5 \u00b5m {secret_marker}"
        _write_json(base_data)
    elif case_name == "disclaimer_f06_hu":
        base_data["disclaimer_vi"] = f"ESTIMATED 700 HU {secret_marker}"
        _write_json(base_data)
    elif case_name == "disclaimer_f06_d2":
        base_data["disclaimer_vi"] = f"ESTIMATED bone D2 {secret_marker}"
        _write_json(base_data)
    elif case_name == "disclaimer_f06_cort":
        base_data["disclaimer_vi"] = f"ESTIMATED cortical plate {secret_marker}"
        _write_json(base_data)
    elif case_name == "disclaimer_f06_calibrated":
        base_data["disclaimer_vi"] = f"ESTIMATED calibrated CBCT {secret_marker}"
        _write_json(base_data)
    elif case_name == "disclaimer_phi_name":
        base_data["disclaimer_vi"] = f"ESTIMATED Nguyen Van An {secret_marker}"
        _write_json(base_data)

    with pytest.raises(SocketEngagementStepError) as exc_info:
        load_socket_engagement_qc_preset(target)
    assert exc_info.value.__cause__ is None
    msg = str(exc_info.value)
    assert msg.startswith("socket_engagement_qc_preset: ")
    assert secret_marker not in msg


# --------------------------------------------------------------------------- 4. Rule-5 & 215-3


def test_rule5_uncertified_unknown_and_line3_no_threshold_comparison() -> None:
    bone, _void, origin, spacing, direction = _make_passing_phantom()
    bundle = evaluate_chairside_socket_engagement_qc(
        _make_standard_pose(),
        bone,
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
    )
    assert bundle["status"] == "UNKNOWN"
    assert bundle["effective_status"] == "UNKNOWN"
    assert bundle["upstream_status"] == "UNKNOWN"
    assert bundle["passed"] is False
    assert bundle["thresholds_evaluated"] is False
    assert bundle["caller_attested_bone_geometry_certified"] is False
    assert bundle["upstream_reasons"] == ("BONE_GEOMETRY_UNCERTIFIED",)
    assert bundle["adapter_reasons"] == (
        "SOCKET_VOID_MASK_UNSEGMENTED",
        "BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES",
        "IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED",
    )
    assert bundle["failure_reasons"] == (
        "BONE_GEOMETRY_UNCERTIFIED",
        "SOCKET_VOID_MASK_UNSEGMENTED",
        "BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES",
        "IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED",
    )
    status_txt = format_socket_engagement_qc_status(bundle)
    _assert_lines_f06_clean(status_txt)
    lines = status_txt.splitlines()
    assert lines[0].startswith("UNKNOWN (BONE_GEOMETRY_UNCERTIFIED)")
    assert "chưa được so sánh với ngưỡng" in lines[2]


def test_rule5_certified_partial_downgrade_and_full_pass() -> None:
    bone, void, origin, spacing, direction = _make_passing_phantom()
    pose = _make_standard_pose()
    common = dict(
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
        bone_geometry_certified=True,
    )

    # All 3 adapter inputs omitted -> UNKNOWN (3 adapter reasons)
    b0 = evaluate_chairside_socket_engagement_qc(pose, bone, **common)
    assert b0["upstream_status"] == "PASS"
    assert b0["status"] == "UNKNOWN"
    assert b0["passed"] is False
    assert b0["adapter_reasons"] == (
        "SOCKET_VOID_MASK_UNSEGMENTED",
        "BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES",
        "IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED",
    )

    # Supply socket void only -> clears only SOCKET_VOID_MASK_UNSEGMENTED
    b1 = evaluate_chairside_socket_engagement_qc(pose, bone, socket_void_mask_zyx=void, **common)
    assert b1["status"] == "UNKNOWN"
    assert b1["adapter_reasons"] == (
        "BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES",
        "IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED",
    )

    # Supply socket void + buccal_dir -> only collar remains unconfirmed
    b2 = evaluate_chairside_socket_engagement_qc(
        pose, bone, socket_void_mask_zyx=void, buccal_dir_lps=(0.0, 1.0, 0.0), **common
    )
    assert b2["status"] == "UNKNOWN"
    assert b2["adapter_reasons"] == ("IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED",)

    # Confirm collar_height_mm=0.0 (upstream default) -> PASS!
    b_pass = evaluate_chairside_socket_engagement_qc(
        pose,
        bone,
        socket_void_mask_zyx=void,
        buccal_dir_lps=(0.0, 1.0, 0.0),
        collar_height_mm=0.0,
        **common,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["effective_status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["adapter_reasons"] == ()
    assert b_pass["failure_reasons"] == ()
    assert b_pass["evidence_tier"] == "ESTIMATED"
    assert b_pass["review_mode"] == "draft_ai"
    assert b_pass["requires_doctor_confirmation"] is True
    txt = format_socket_engagement_qc_status(b_pass)
    _assert_lines_f06_clean(txt)
    assert txt.splitlines()[0].startswith("PASS")


def test_rule5_fail_preserved_with_assumed_inputs_and_line3_disclosure() -> None:
    # Bone ends at z=7.0 while implant length=10.0 -> guaranteed APEX_FENESTRATION_DETECTED + apical FAIL
    bone, _void, origin, spacing, direction = _make_passing_phantom(bone_z=(-1.0, 7.0))
    bundle = evaluate_chairside_socket_engagement_qc(
        _make_standard_pose(),
        bone,
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
        bone_geometry_certified=True,
    )
    assert bundle["upstream_status"] == "FAIL"
    assert bundle["status"] == "FAIL"
    assert bundle["passed"] is False
    assert "APEX_FENESTRATION_DETECTED" in bundle["upstream_reasons"]
    assert bundle["adapter_reasons"] == (
        "SOCKET_VOID_MASK_UNSEGMENTED",
        "BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES",
        "IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED",
    )
    assert bundle["failure_reasons"] == tuple(
        dict.fromkeys(bundle["upstream_reasons"] + bundle["adapter_reasons"])
    )
    txt = format_socket_engagement_qc_status(bundle)
    _assert_lines_f06_clean(txt)
    lines = txt.splitlines()
    assert lines[0].startswith("FAIL")
    assert "FAIL tính trên giá trị giả định" in lines[2]


# --------------------------------------------------------------------------- 5. X-2 FAIL display & fallback


def test_x2_every_upstream_fail_reason_renders_fail_and_display_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preset = load_socket_engagement_qc_preset()
    thr = preset.thresholds

    fail_cases = [
        ("APICAL_ENGAGEMENT_INSUFFICIENT", dict(apical=2.0, gap=1.0, plate=2.0, palatal=0.9, fen=False, graft=False)),
        ("BUCCAL_PLATE_THIN_OR_DEHISCENCE", dict(apical=5.0, gap=1.0, plate=0.5, palatal=0.9, fen=False, graft=False)),
        ("PALATAL_ENGAGEMENT_INSUFFICIENT", dict(apical=5.0, gap=1.0, plate=2.0, palatal=0.3, fen=False, graft=False)),
        ("APEX_FENESTRATION_DETECTED", dict(apical=5.0, gap=1.0, plate=2.0, palatal=0.9, fen=True, graft=False)),
        ("JUMPING_GAP_REQUIRES_GRAFT", dict(apical=5.0, gap=3.0, plate=2.0, palatal=0.9, fen=False, graft=True)),
    ]
    assert {r for r, _ in fail_cases} == set(SOCKET_ENGAGEMENT_FAILURE_REASONS) - {"BONE_GEOMETRY_UNCERTIFIED"}

    verified_fail_bundle = None
    for reason_code, m in fail_cases:
        qc = ImmediateSocketEngagementQC(
            site_id="FDI-46",
            implant_diameter_mm=4.0,
            implant_length_mm=10.0,
            probe_max_mm=6.0,
            n_angles=36,
            n_depths=32,
            apical_engagement_mm=m["apical"],
            buccal_jumping_gap_mm=m["gap"],
            min_buccal_plate_mm=m["plate"],
            palatal_engagement_fraction=m["palatal"],
            graft_recommended_for_jumping_gap=m["graft"],
            apex_fenestration_detected=m["fen"],
            bone_geometry_certified=True,
            thresholds=thr,
            status="FAIL",
            passed=False,
            failure_reasons=(reason_code,),
        )
        diag = immediate_socket_engagement_diagnostics(qc, case_tag="step4_socket_qc")
        bundle = {
            "qc": qc,
            "diagnostics": diag,
            "status": "FAIL",
            "effective_status": "FAIL",
            "upstream_status": "FAIL",
            "passed": False,
            "failure_reasons": (reason_code,),
            "upstream_reasons": (reason_code,),
            "adapter_reasons": (),
            "preset_id": preset.preset_id,
            "preset_source": preset.preset_source,
            "site_id": "FDI-46",
            "site_fdi": 46,
            "caller_attested_bone_geometry_certified": True,
            "socket_void_segmented": True,
            "buccal_direction_assumed": False,
            "collar_geometry_assumed": False,
            "buccal_plate_assumed": False,
            "buccal_jumping_gap_assumed": False,
            "palatal_engagement_assumed": False,
            "thresholds_evaluated": True,
            "evidence_tier": "ESTIMATED",
            "review_mode": "draft_ai",
            "requires_doctor_confirmation": True,
            "disclaimer_vi": preset.disclaimer_vi,
        }
        verified_fail_bundle = bundle
        txt = format_socket_engagement_qc_status(bundle)
        _assert_lines_f06_clean(txt)
        lines = txt.splitlines()
        assert lines[0].startswith("FAIL")
        assert reason_code in lines[1]

    # X-2 fallback: if display F06 check rejects a verified FAIL bundle, MUST return static FAIL (never UNKNOWN!)
    assert verified_fail_bundle is not None
    tampered_display_map = dict(step_mod._a215_REASON_DISPLAY)
    tampered_display_map["JUMPING_GAP_REQUIRES_GRAFT"] = "CORTEX_REJECTED_BY_F06"
    monkeypatch.setattr(step_mod, "_a215_REASON_DISPLAY", tampered_display_map)
    fallback_txt = format_socket_engagement_qc_status(verified_fail_bundle)
    assert fallback_txt == step_mod._a215_FAIL_QC_STATUS
    assert fallback_txt.startswith("FAIL")


# --------------------------------------------------------------------------- 6. X-4 assumed metrics & formatter tamper


def test_x4_assumed_metrics_flags_and_formatter_display() -> None:
    bone, void, origin, spacing, direction = _make_passing_phantom()
    pose = _make_standard_pose()

    b_assumed = evaluate_chairside_socket_engagement_qc(
        pose,
        bone,
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
        bone_geometry_certified=True,
    )
    assert b_assumed["buccal_direction_assumed"] is True
    assert b_assumed["buccal_plate_assumed"] is True
    assert b_assumed["buccal_jumping_gap_assumed"] is True
    assert b_assumed["palatal_engagement_assumed"] is True
    line2_assumed = format_socket_engagement_qc_status(b_assumed).splitlines()[1]
    assert "Bản xương ngoài: chưa đo (hướng mặt ngoài giả định)" in line2_assumed
    assert "Khoảng hở nhảy mặt ngoài: chưa đo (giả định)" in line2_assumed
    assert "Bám khẩu cái: chưa đo (hướng mặt ngoài giả định)" in line2_assumed

    b_measured = evaluate_chairside_socket_engagement_qc(
        pose,
        bone,
        socket_void_mask_zyx=void,
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
        buccal_dir_lps=(0.0, 1.0, 0.0),
        collar_height_mm=0.0,
        bone_geometry_certified=True,
    )
    assert b_measured["buccal_plate_assumed"] is False
    assert b_measured["buccal_jumping_gap_assumed"] is False
    assert b_measured["palatal_engagement_assumed"] is False
    line2_meas = format_socket_engagement_qc_status(b_measured).splitlines()[1]
    assert "Bản xương ngoài tối thiểu:" in line2_meas
    assert "Khoảng hở nhảy mặt ngoài:" in line2_meas
    assert "Bám khẩu cái: tỷ lệ" in line2_meas


def test_formatter_tamper_resistance_and_f06_cleanliness() -> None:
    bone, void, origin, spacing, direction = _make_passing_phantom()
    valid = evaluate_chairside_socket_engagement_qc(
        _make_standard_pose(),
        bone,
        socket_void_mask_zyx=void,
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
        buccal_dir_lps=(0.0, 1.0, 0.0),
        collar_height_mm=0.0,
        bone_geometry_certified=True,
    )
    assert format_socket_engagement_qc_status(None) == step_mod._a215_UNKNOWN_QC_STATUS
    assert format_socket_engagement_qc_status(valid, error_code="NO_BONE_IN_IMPLANT_ROI") == step_mod._a215_UNKNOWN_QC_STATUS

    # Forged PASS while socket_void_segmented=False
    t1 = copy.deepcopy(valid)
    t1["socket_void_segmented"] = False
    assert format_socket_engagement_qc_status(t1) == step_mod._a215_UNKNOWN_QC_STATUS

    # Tampered X-4 flag mismatch
    t2 = copy.deepcopy(valid)
    t2["buccal_plate_assumed"] = True
    assert format_socket_engagement_qc_status(t2) == step_mod._a215_UNKNOWN_QC_STATUS

    # Tampered thresholds_evaluated flag
    t3 = copy.deepcopy(valid)
    t3["thresholds_evaluated"] = False
    assert format_socket_engagement_qc_status(t3) == step_mod._a215_UNKNOWN_QC_STATUS

    # Tampered disclaimer with slash / PHI
    t4 = copy.deepcopy(valid)
    t4["disclaimer_vi"] = "ESTIMATED a/b"
    assert format_socket_engagement_qc_status(t4) == step_mod._a215_UNKNOWN_QC_STATUS

    # Tampered metric inside diagnostics without matching qc
    t5 = copy.deepcopy(valid)
    t5["diagnostics"]["sites"][0]["apical_engagement_mm"] = 1.0
    assert format_socket_engagement_qc_status(t5) == step_mod._a215_UNKNOWN_QC_STATUS


# --------------------------------------------------------------------------- 7. Geometry, axis sign, grid & ROI (215-1, 215-2)


def test_axis_not_negated_and_fdi_quadrant_buccal_mapping() -> None:
    # Bone exists ONLY at z in [0, 13] (positive axis_lps = platform -> apex)
    bone, void, origin, spacing, direction = _make_passing_phantom(bone_z=(0.0, 13.0))

    # Positive axis (0,0,1) penetrates bone -> PASS
    b_pos = evaluate_chairside_socket_engagement_qc(
        _make_standard_pose(axis=(0.0, 0.0, 1.0)),
        bone,
        socket_void_mask_zyx=void,
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
        buccal_dir_lps=(0.0, 1.0, 0.0),
        collar_height_mm=0.0,
        bone_geometry_certified=True,
    )
    assert b_pos["status"] == "PASS"

    # Opposite axis (0,0,-1) points into empty air (z in [-10, 0]) -> fails/fenestrates (not PASS!)
    b_neg = evaluate_chairside_socket_engagement_qc(
        _make_standard_pose(platform=(0.0, 0.0, 0.5), axis=(0.0, 0.0, -1.0)),
        bone,
        socket_void_mask_zyx=void,
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
        buccal_dir_lps=(0.0, 1.0, 0.0),
        collar_height_mm=0.0,
        bone_geometry_certified=True,
    )
    assert b_neg["status"] == "FAIL"
    assert "APEX_FENESTRATION_DETECTED" in b_neg["upstream_reasons"]

    # Check LPS FDI quadrant fallback mapping
    assert step_mod._a215_default_buccal_dir_lps(11) == (0.0, -1.0, 0.0)
    assert step_mod._a215_default_buccal_dir_lps(23) == (0.0, -1.0, 0.0)
    assert step_mod._a215_default_buccal_dir_lps(46) == (-1.0, 0.0, 0.0)
    assert step_mod._a215_default_buccal_dir_lps(16) == (-1.0, 0.0, 0.0)
    assert step_mod._a215_default_buccal_dir_lps(36) == (1.0, 0.0, 0.0)
    assert step_mod._a215_default_buccal_dir_lps(26) == (1.0, 0.0, 0.0)

    # Ambiguous site_fdi + site_id rejected
    with pytest.raises(SocketEngagementStepError, match="AMBIGUOUS_SITE_ID"):
        evaluate_chairside_socket_engagement_qc(
            _make_standard_pose(), bone, grid_origin_lps=origin, grid_spacing_mm=spacing,
            grid_direction_3x3=direction, site_fdi=46, site_id="IMP-46",
        )

    # Custom site_id without buccal_dir_lps rejected (even if duck-typed pose carries .fdi!)
    class _DuckPoseWithFdi:
        platform_lps = (0.0, 0.0, 0.0)
        axis_lps = (0.0, 0.0, 1.0)
        diameter_mm = 4.0
        length_mm = 10.0
        fdi = 46

    with pytest.raises(SocketEngagementStepError, match="MISSING_BUCCAL_DIRECTION"):
        evaluate_chairside_socket_engagement_qc(
            _DuckPoseWithFdi(), bone, grid_origin_lps=origin, grid_spacing_mm=spacing,
            grid_direction_3x3=direction, site_id="IMP-CUSTOM",
        )


def test_grid_geometry_affine_parity_and_left_handed_rejection() -> None:
    bone, void, origin, spacing, _ = _make_passing_phantom()
    rot = _rotation_matrix((0.3, -0.7, 0.6), 37.5)
    t_shift = np.array([120.0, -85.0, 42.0], dtype=np.float64)
    origin_r = rot @ origin + t_shift
    aff = _make_affine(origin_r, spacing, rot)

    pose_r = _make_standard_pose(
        platform=tuple((rot @ np.zeros(3) + t_shift).tolist()),
        axis=tuple((rot @ np.array([0.0, 0.0, 1.0])).tolist()),
    )
    buccal_r = tuple((rot @ np.array([0.0, 1.0, 0.0])).tolist())

    b_aff = evaluate_chairside_socket_engagement_qc(
        pose_r, bone, socket_void_mask_zyx=void, volume_affine_lps=aff,
        site_fdi=46, buccal_dir_lps=buccal_r, collar_height_mm=0.0, bone_geometry_certified=True,
    )
    b_tri = evaluate_chairside_socket_engagement_qc(
        pose_r, bone, socket_void_mask_zyx=void,
        grid_origin_lps=origin_r, grid_spacing_mm=spacing, grid_direction_3x3=rot,
        site_fdi=46, buccal_dir_lps=buccal_r, collar_height_mm=0.0, bone_geometry_certified=True,
    )
    assert b_aff["status"] == b_tri["status"] == "PASS"
    assert abs(b_aff["qc"].apical_engagement_mm - b_tri["qc"].apical_engagement_mm) <= 1e-12
    assert abs(b_aff["qc"].min_buccal_plate_mm - b_tri["qc"].min_buccal_plate_mm) <= 1e-12

    # Left-handed affine (det = -1) MUST be rejected with static code (NEVER flipped!)
    left_aff = aff.copy()
    left_aff[:3, 2] *= -1.0
    with pytest.raises(SocketEngagementStepError, match="LEFT_HANDED_AFFINE_REJECTED"):
        evaluate_chairside_socket_engagement_qc(
            pose_r, bone, volume_affine_lps=left_aff, site_fdi=46, buccal_dir_lps=buccal_r,
        )

    # Ambiguous & missing grid geometry rejected
    with pytest.raises(SocketEngagementStepError, match="AMBIGUOUS_GRID_GEOMETRY"):
        evaluate_chairside_socket_engagement_qc(
            pose_r, bone, volume_affine_lps=aff, grid_origin_lps=origin_r, site_fdi=46,
        )
    with pytest.raises(SocketEngagementStepError, match="MISSING_GRID_GEOMETRY"):
        evaluate_chairside_socket_engagement_qc(
            pose_r, bone, grid_origin_lps=origin_r, grid_spacing_mm=spacing, site_fdi=46,
        )


def test_roi_crop_parity_with_uncropped_and_empty_roi_fail_closed() -> None:
    # Larger padded mask so crop actually slices a strict interior subvolume
    bone, void, origin, spacing, direction = _make_passing_phantom(spacing_mm=0.5, pad_mm=20.0)
    pose = _make_standard_pose(diameter_mm=4.0, length_mm=10.0)
    preset = load_socket_engagement_qc_preset()

    spec = SocketImplantSpec(
        site_id="FDI-46",
        platform_lps=pose.platform_lps,
        axis_lps=pose.axis_lps,
        buccal_dir_lps=(0.0, 1.0, 0.0),
        implant_diameter_mm=4.0,
        implant_length_mm=10.0,
        collar_diameter_mm=4.8,
        collar_height_mm=2.0,
    )
    ref = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=preset.thresholds, bone_geometry_certified=True,
    )
    cropped = evaluate_chairside_socket_engagement_qc(
        pose, bone, socket_void_mask_zyx=void,
        grid_origin_lps=origin, grid_spacing_mm=spacing, grid_direction_3x3=direction,
        site_fdi=46, buccal_dir_lps=(0.0, 1.0, 0.0),
        collar_diameter_mm=4.8, collar_height_mm=2.0, bone_geometry_certified=True,
    )
    assert cropped["roi_shape_zyx"] != bone.shape
    assert cropped["qc"].status == ref.status
    assert cropped["qc"].failure_reasons == ref.failure_reasons
    assert abs(cropped["qc"].apical_engagement_mm - ref.apical_engagement_mm) <= 1e-9
    assert abs(cropped["qc"].buccal_jumping_gap_mm - ref.buccal_jumping_gap_mm) <= 1e-9
    assert abs(cropped["qc"].min_buccal_plate_mm - ref.min_buccal_plate_mm) <= 1e-9
    assert abs(cropped["qc"].palatal_engagement_fraction - ref.palatal_engagement_fraction) <= 1e-9

    # Empty ROI (bone exists far away, implant is in air) -> static NO_BONE_IN_IMPLANT_ROI (never expands slab!)
    air_pose = _make_standard_pose(platform=(19.0, 19.0, 0.0), axis=(0.0, 0.0, 1.0))
    with pytest.raises(SocketEngagementStepError, match="NO_BONE_IN_IMPLANT_ROI"):
        crop_socket_mask_roi_zyx(
            bone, None,
            grid_origin_lps=origin, grid_spacing_mm=spacing, grid_direction_3x3=direction,
            platform_lps=air_pose.platform_lps, axis_platform_to_apex_lps=air_pose.axis_lps,
            implant_length_mm=10.0, max_implant_radius_mm=2.0, probe_max_mm=6.0,
        )
    with pytest.raises(SocketEngagementStepError, match="NO_BONE_IN_IMPLANT_ROI"):
        evaluate_chairside_socket_engagement_qc(
            air_pose, bone,
            grid_origin_lps=origin, grid_spacing_mm=spacing, grid_direction_3x3=direction,
            site_fdi=46, bone_geometry_certified=True,
        )
    unknown_txt = format_socket_engagement_qc_status(None, error_code="NO_BONE_IN_IMPLANT_ROI")
    assert unknown_txt.startswith("UNKNOWN")


# --------------------------------------------------------------------------- 8. Collar, X-3 wrapping & SE(3)


def test_collar_validation_and_x3_exception_wrapping() -> None:
    bone, void, origin, spacing, direction = _make_passing_phantom()
    pose = _make_standard_pose()
    base = dict(
        socket_void_mask_zyx=void,
        grid_origin_lps=origin,
        grid_spacing_mm=spacing,
        grid_direction_3x3=direction,
        site_fdi=46,
        buccal_dir_lps=(0.0, 1.0, 0.0),
        bone_geometry_certified=True,
    )

    with pytest.raises(SocketEngagementStepError, match="INCOMPLETE_COLLAR_SPEC"):
        evaluate_chairside_socket_engagement_qc(pose, bone, collar_diameter_mm=4.8, **base)
    with pytest.raises(SocketEngagementStepError, match="INCOMPLETE_COLLAR_SPEC"):
        evaluate_chairside_socket_engagement_qc(pose, bone, collar_height_mm=2.0, **base)
    with pytest.raises(SocketEngagementStepError, match="INCOMPLETE_COLLAR_SPEC"):
        evaluate_chairside_socket_engagement_qc(pose, bone, collar_height_mm=0.0, collar_diameter_mm=5.0, **base)

    # Non-bool certified flag rejected
    with pytest.raises(SocketEngagementStepError, match="INVALID_FLAG_TYPE"):
        evaluate_chairside_socket_engagement_qc(
            pose, bone, grid_origin_lps=origin, grid_spacing_mm=spacing,
            grid_direction_3x3=direction, site_fdi=46, bone_geometry_certified=1,  # type: ignore[arg-type]
        )

    # Broken duck-typed pose raising AttributeError / RuntimeError -> wrapped cleanly with __cause__ is None
    class _ExplodingPose:
        @property
        def platform_lps(self):
            raise RuntimeError("SECRET_INTERNAL_TRACE_XYZ")

    with pytest.raises(SocketEngagementStepError) as exc_info:
        evaluate_chairside_socket_engagement_qc(
            _ExplodingPose(), bone, grid_origin_lps=origin, grid_spacing_mm=spacing,
            grid_direction_3x3=direction, site_fdi=46,
        )
    assert exc_info.value.__cause__ is None
    assert "SECRET_INTERNAL_TRACE_XYZ" not in str(exc_info.value)


def test_se3_1000mm_invariance() -> None:
    bone, void, origin, spacing, direction = _make_passing_phantom()
    pose = _make_standard_pose()
    b0 = evaluate_chairside_socket_engagement_qc(
        pose, bone, socket_void_mask_zyx=void,
        grid_origin_lps=origin, grid_spacing_mm=spacing, grid_direction_3x3=direction,
        site_fdi=46, buccal_dir_lps=(0.0, 1.0, 0.0), collar_height_mm=0.0, bone_geometry_certified=True,
    )
    rot = _rotation_matrix((-0.5, 0.4, 0.77), 113.2)
    shift = np.array([1040.0, -990.0, 1120.0], dtype=np.float64)
    aff_t = _make_affine(rot @ origin + shift, spacing, rot @ direction)
    pose_t = _make_standard_pose(
        platform=tuple((rot @ np.asarray(pose.platform_lps) + shift).tolist()),
        axis=tuple((rot @ np.asarray(pose.axis_lps)).tolist()),
    )
    buccal_t = tuple((rot @ np.array([0.0, 1.0, 0.0])).tolist())
    bt = evaluate_chairside_socket_engagement_qc(
        pose_t, bone, socket_void_mask_zyx=void,
        volume_affine_lps=aff_t, site_fdi=46, buccal_dir_lps=buccal_t,
        collar_height_mm=0.0, bone_geometry_certified=True,
    )
    assert bt["status"] == b0["status"] == "PASS"
    assert bt["failure_reasons"] == b0["failure_reasons"] == ()
    assert abs(bt["qc"].apical_engagement_mm - b0["qc"].apical_engagement_mm) <= 1e-9
    assert abs(bt["qc"].buccal_jumping_gap_mm - b0["qc"].buccal_jumping_gap_mm) <= 1e-9
    assert abs(bt["qc"].min_buccal_plate_mm - b0["qc"].min_buccal_plate_mm) <= 1e-9
    assert abs(bt["qc"].palatal_engagement_fraction - b0["qc"].palatal_engagement_fraction) <= 1e-9


# --------------------------------------------------------------------------- 9. ReviewGraph (T-2) & monkeypatch


def test_review_graph_strict_v2_138_immutability_and_tamper_rejection() -> None:
    bone, void, origin, spacing, direction = _make_passing_phantom()
    pose = _make_standard_pose()
    rg = ReviewGraph()
    rg.add(Artifact("seg_bone", "segmentation"))
    snap_a = copy.deepcopy(rg.a)
    snap_log = copy.deepcopy(rg.log)

    res = evaluate_chairside_socket_engagement_qc(
        pose, bone, socket_void_mask_zyx=void,
        grid_origin_lps=origin, grid_spacing_mm=spacing, grid_direction_3x3=direction,
        site_fdi=46, buccal_dir_lps=(0.0, 1.0, 0.0), collar_height_mm=0.0,
        bone_geometry_certified=True, review_graph=rg,
    )
    assert res["status"] == "PASS"
    assert rg.a == snap_a
    assert rg.log == snap_log

    # Subclass rejected
    class _EvilRG(ReviewGraph):
        pass

    with pytest.raises(SocketEngagementStepError, match="review_graph:"):
        evaluate_chairside_socket_engagement_qc(
            pose, bone, grid_origin_lps=origin, grid_spacing_mm=spacing,
            grid_direction_3x3=direction, site_fdi=46, review_graph=_EvilRG(),
        )

    # Corrupted nonce rejected
    rg_bad = ReviewGraph()
    rg_bad._graph_nonce = "not-a-valid-hex-nonce"
    with pytest.raises(SocketEngagementStepError, match="review_graph:"):
        evaluate_chairside_socket_engagement_qc(
            pose, bone, grid_origin_lps=origin, grid_spacing_mm=spacing,
            grid_direction_3x3=direction, site_fdi=46, review_graph=rg_bad,
        )

    # Log/events length mismatch rejected
    rg_len = ReviewGraph()
    rg_len.add(Artifact("seg_bone", "segmentation"))
    list.pop(rg_len._events)
    with pytest.raises(SocketEngagementStepError, match="review_graph:"):
        evaluate_chairside_socket_engagement_qc(
            pose, bone, grid_origin_lps=origin, grid_spacing_mm=spacing,
            grid_direction_3x3=direction, site_fdi=46, review_graph=rg_len,
        )


def test_post_import_monkeypatch_immunity(monkeypatch: pytest.MonkeyPatch) -> None:
    bone, void, origin, spacing, direction = _make_passing_phantom()
    pose = _make_standard_pose()

    monkeypatch.setattr(json, "loads", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("hijacked_json")))
    monkeypatch.setattr(ivn_guard, "validate_clean_identifier", lambda *a, **kw: "BYPASSED")
    monkeypatch.setattr(ivn_frames, "assert_rigid", lambda *a, **kw: None)
    monkeypatch.setattr(ImmediateSocketEngagementQC, "validate", lambda self: None)

    preset = load_socket_engagement_qc_preset()
    assert preset.preset_id == "socket_engagement_qc_ivn_v1"

    # Left-handed affine STILL rejected despite ivn.frames.assert_rigid monkeypatch!
    left_aff = _make_affine(origin, spacing, np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(SocketEngagementStepError, match="LEFT_HANDED_AFFINE_REJECTED"):
        evaluate_chairside_socket_engagement_qc(
            pose, bone, volume_affine_lps=left_aff, site_fdi=46, buccal_dir_lps=(0.0, 1.0, 0.0),
        )

    # Tampered PASS bundle STILL caught despite ImmediateSocketEngagementQC.validate & guard monkeypatches!
    valid = evaluate_chairside_socket_engagement_qc(
        pose, bone, socket_void_mask_zyx=void,
        grid_origin_lps=origin, grid_spacing_mm=spacing, grid_direction_3x3=direction,
        site_fdi=46, buccal_dir_lps=(0.0, 1.0, 0.0), collar_height_mm=0.0, bone_geometry_certified=True,
    )
    assert format_socket_engagement_qc_status(valid).startswith("PASS")
    tampered = copy.deepcopy(valid)
    tampered["disclaimer_vi"] = "ESTIMATED 800 HU"
    assert format_socket_engagement_qc_status(tampered) == step_mod._a215_UNKNOWN_QC_STATUS


# --------------------------------------------------------------------------- 10. Real demo bundles (215-1, 215-3, T-1)


@pytest.mark.parametrize(
    ("case_key", "mask_key", "fdi"),
    [
        ("real_lower", "mandible", 46),
        ("real_upper", "maxilla_skull", 16),
    ],
)
def test_real_cases_lower_136m_and_upper_via_seg_npz(
    case_key: str, mask_key: str, fdi: int
) -> None:
    demo_dir = _resolve_demo_bundle_dir()
    if demo_dir is None:
        pytest.skip("Real demo bundles (real_lower/real_upper) not available locally")

    try:
        from ImplantVNLib.logic.real_sample import attach_segmentation, load_real_bundle
        from ImplantVNLib.logic.real_segmentation import load_segmentation
    except ModuleNotFoundError as exc:
        if exc.name == "pydicom":
            pytest.skip("pydicom not installed in this environment")
        raise

    bdir = demo_dir / case_key
    bundle = attach_segmentation(load_real_bundle(bdir), load_segmentation(bdir))
    assert mask_key in bundle.masks, f"Expected {mask_key} in bundle.masks loaded from seg.npz"
    mask_layer = bundle.masks[mask_key]
    bone_mask = np.asarray(mask_layer.data if hasattr(mask_layer, "data") else mask_layer)
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)

    # Confirm real_lower truly exceeds upstream 64M cap (exercises ROI crop on authentic 136M voxels!)
    if case_key == "real_lower":
        assert bone_mask.size > 64_000_000

    # Locate an authentic bone voxel in the real segmented mask
    bone_coords = np.argwhere(bone_mask)
    assert len(bone_coords) > 0
    mid_zyx = bone_coords[len(bone_coords) // 2]
    ijk_mid = np.array([float(mid_zyx[2]), float(mid_zyx[1]), float(mid_zyx[0]), 1.0], dtype=np.float64)
    plat_lps = tuple((affine @ ijk_mid)[:3].tolist())
    axis_lps = (0.0, 0.0, -1.0) if case_key == "real_lower" else (0.0, 0.0, 1.0)
    pose_real = _make_standard_pose(platform=plat_lps, axis=axis_lps, diameter_mm=4.0, length_mm=10.0)

    # 1. Uncertified real mask + no separate socket void -> honest UNKNOWN (215-3)
    res_uncert = evaluate_chairside_socket_engagement_qc(
        pose_real,
        bone_mask,
        volume_affine_lps=affine,
        site_fdi=fdi,
        bone_geometry_certified=False,
        case_tag=f"{case_key}_uncert",
    )
    assert res_uncert["status"] == "UNKNOWN"
    assert res_uncert["thresholds_evaluated"] is False
    assert "BONE_GEOMETRY_UNCERTIFIED" in res_uncert["failure_reasons"]
    assert "SOCKET_VOID_MASK_UNSEGMENTED" in res_uncert["failure_reasons"]
    assert int(np.prod(res_uncert["roi_shape_zyx"])) < bone_mask.size
    txt_uncert = format_socket_engagement_qc_status(res_uncert)
    _assert_lines_f06_clean(txt_uncert)
    assert "chưa được so sánh với ngưỡng" in txt_uncert.splitlines()[2]

    # 2. Certified real mask WITHOUT separate socket void -> NEVER PASS (UNKNOWN or honest FAIL)
    res_cert_novoid = evaluate_chairside_socket_engagement_qc(
        pose_real,
        bone_mask,
        volume_affine_lps=affine,
        site_fdi=fdi,
        bone_geometry_certified=True,
        case_tag=f"{case_key}_cert_novoid",
    )
    assert res_cert_novoid["status"] in ("UNKNOWN", "FAIL")
    assert res_cert_novoid["passed"] is False
    assert "SOCKET_VOID_MASK_UNSEGMENTED" in res_cert_novoid["adapter_reasons"]
    txt_novoid = format_socket_engagement_qc_status(res_cert_novoid)
    _assert_lines_f06_clean(txt_novoid)

    # 3. Real ridge boundary fenestration pose (certified) -> honest FAIL preserved!
    edge_zyx = bone_coords[0]
    ijk_edge = np.array([float(edge_zyx[2]), float(edge_zyx[1]), float(edge_zyx[0]), 1.0], dtype=np.float64)
    plat_edge = tuple((affine @ ijk_edge)[:3].tolist())
    pose_edge = _make_standard_pose(platform=plat_edge, axis=(0.0, 0.0, -1.0), diameter_mm=4.0, length_mm=10.0)
    res_fail = evaluate_chairside_socket_engagement_qc(
        pose_edge,
        bone_mask,
        volume_affine_lps=affine,
        site_fdi=fdi,
        bone_geometry_certified=True,
        case_tag=f"{case_key}_edge_fail",
    )
    assert res_fail["status"] == "FAIL"
    assert res_fail["passed"] is False
    txt_fail = format_socket_engagement_qc_status(res_fail)
    _assert_lines_f06_clean(txt_fail)
    assert txt_fail.splitlines()[0].startswith("FAIL")
    assert "FAIL tính trên giá trị giả định" in txt_fail.splitlines()[2]

    # 4. Test-injected certified local bone+void ROI on authentic real CBCT spacing/affine -> PASS
    sp = np.linalg.norm(affine[:3, :3], axis=0)
    direction = affine[:3, :3] / sp
    local_bone, local_void, local_origin, _, _ = _make_passing_phantom(
        spacing_mm=float(sp[0]), pad_mm=14.0
    )
    local_aff = _make_affine(local_origin, np.array([sp[0], sp[0], sp[0]]), direction)
    res_pass = evaluate_chairside_socket_engagement_qc(
        _make_standard_pose(),
        local_bone,
        socket_void_mask_zyx=local_void,
        volume_affine_lps=local_aff,
        site_fdi=fdi,
        buccal_dir_lps=(0.0, 1.0, 0.0),
        collar_height_mm=0.0,
        bone_geometry_certified=True,
        case_tag=f"{case_key}_pass",
    )
    assert res_pass["status"] == "PASS"
    assert res_pass["passed"] is True
    assert format_socket_engagement_qc_status(res_pass).startswith("PASS")

"""Wave 25 Slice 5 (#202 WIRE-PAPILLA-PLATFORM-QC): Comprehensive unit, analytic phantom,
per-quadrant buccal honesty, ROI quantization precision band, dehiscence sphere-cap,
preset hardening, and decoupled MultiImplantPanel wiring tests.
"""
from __future__ import annotations

import ast
from concurrent.futures import Future
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.geom.grid import LabelMap
from ivn.papilla_platform_qc import _has_local_id_marker
from ivn.phi_f06_guard import validate_clean_identifier
from ivn.review import Artifact, ReviewGraph
from ImplantVNLib.logic import multi_implant_step as multi
from ImplantVNLib.logic import papilla_platform_step as pap
from ImplantVNLib.logic.implant_edit import EditPose
from ImplantVNLib.ui import multi_implant_panel as panel_mod
from ImplantVNLib.ui.multi_implant_panel import MultiImplantPanel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _closed_box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> Tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _pose(
    platform_lps: Tuple[float, float, float],
    axis_lps: Tuple[float, float, float] = (0.0, 0.0, -1.0),
    diameter_mm: float = 4.0,
    length_mm: float = 10.0,
) -> EditPose:
    return EditPose(platform_lps, axis_lps, diameter_mm, length_mm, "sim-I")


def _rotation_matrix_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return rz @ ry @ rx


def _assert_clean_status_lines(text: str) -> List[str]:
    lines = text.splitlines()
    assert len(lines) >= 1
    for ln in lines:
        assert "/" not in ln
        assert "\\" not in ln
        assert "insertion-frame" not in ln.lower()
        assert "khung hướng lắp" not in ln.lower()
        clean = validate_clean_identifier(
            ln,
            field_name="status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
        assert not _has_local_id_marker(clean)
    return lines


def _write_preset(tmp_path: Path, data: Dict[str, Any], name: str = "preset.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


def _base_preset_dict() -> Dict[str, Any]:
    return json.loads(pap.DEFAULT_PAPILLA_PLATFORM_QC_PRESET.read_text(encoding="utf-8"))


class _FakeLabel:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:
        self.text = str(text)

    def clear(self) -> None:
        self.text = ""


class _FakeReport:
    def __init__(self) -> None:
        self.plainText = ""

    def setPlainText(self, text: str) -> None:
        self.plainText = str(text)

    def toPlainText(self) -> str:
        return self.plainText

    def clear(self) -> None:
        self.plainText = ""


class _FakeTimer:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class _FakePreviewNode:
    def __init__(self, name: str = "Cầu ảo · ESTIMATED") -> None:
        self.name = name
        self.attrs: Dict[str, str] = {}
        self.save_with_scene = True

    def SetSaveWithScene(self, flag: bool) -> None:
        self.save_with_scene = bool(flag)

    def SetAttribute(self, k: str, v: str) -> None:
        self.attrs[str(k)] = str(v)

    def GetAttribute(self, k: str) -> Optional[str]:
        return self.attrs.get(str(k))

    def GetScene(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. AST, Import Hygiene, Standalone Load & _RG_NAMESPACES Preservation (202-10)
# ---------------------------------------------------------------------------


def test_python39_ast_zero_re_and_standalone_spec_load():
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "papilla_platform_step.py"
    panel_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "multi_implant_panel.py"
    test_path = Path(__file__).resolve()

    for p in (step_path, panel_path, test_path):
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p), feature_version=(3, 9))

    step_src = step_path.read_text(encoding="utf-8")
    assert "import re" not in step_src
    assert "re.compile" not in step_src

    tree = ast.parse(step_src, filename=str(step_path), feature_version=(3, 9))
    forbidden_mods = {"re", "slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden_mods, f"Forbidden import {alias.name}"
                assert not alias.name.startswith("re"), f"Forbidden re* import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports forbidden in standalone logic module"
            root = (node.module or "").split(".")[0]
            assert root not in forbidden_mods, f"Forbidden import from {node.module}"
            for alias in node.names:
                assert not alias.name.startswith("re"), f"Forbidden re* symbol {alias.name}"

    # Verify _RG_NAMESPACES preserved verbatim
    assert hasattr(pap, "_RG_NAMESPACES") and len(pap._RG_NAMESPACES) >= 3

    # Standalone spec_from_file_location load
    spec = importlib.util.spec_from_file_location("standalone_papilla_step_test", str(step_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        preset = mod.load_papilla_platform_qc_preset()
        assert preset.preset_id == "papilla_platform_qc_ivn_v1"
    finally:
        sys.modules.pop(spec.name, None)


# ---------------------------------------------------------------------------
# 2. Hardened Preset Loader (X-1, 202-7, 202-9, X-2)
# ---------------------------------------------------------------------------


def test_default_preset_loads_and_pins_flush_and_roi_bounds():
    preset = pap.load_papilla_platform_qc_preset()
    assert preset.schema_version == 1
    assert preset.preset_id == "papilla_platform_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.fixture_type == "bone_level"
    assert preset.abutment_to_platform_radius_ratio == 1.0
    assert preset.polished_collar_height_mm == 0.0
    assert preset.roi_radius_mm >= 6.0
    assert 0.20 <= preset.target_roi_voxel_mm <= 1.00
    assert preset.thresholds.min_platform_switch_offset_mm == 0.0
    assert preset.thresholds.min_implant_to_implant_crestal_mm == 3.0
    assert preset.thresholds.min_buccal_collar_wall_mm == 1.5
    assert "/" not in preset.disclaimer_vi and "\\" not in preset.disclaimer_vi
    validate_clean_identifier(
        preset.disclaimer_vi,
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )


def test_preset_loader_rejects_bad_paths_bytes_pathlike_symlinks_and_toctou(tmp_path, monkeypatch):
    class _BytesPathLike:
        def __fspath__(self) -> bytes:
            return b"/secret/patient/path.json"

    with pytest.raises(pap.PapillaPlatformStepError) as exc_b:
        pap.load_papilla_platform_qc_preset(_BytesPathLike())  # type: ignore[arg-type]
    assert "INVALID_PRESET_PATH" in str(exc_b.value)
    assert "secret" not in str(exc_b.value)

    for bad_path in (True, False, 123, 1.5, b"abc", ["x"], "", "   "):
        with pytest.raises(pap.PapillaPlatformStepError):
            pap.load_papilla_platform_qc_preset(bad_path)  # type: ignore[arg-type]

    # Symlink file rejected (zero-echo)
    real_file = _write_preset(tmp_path, _base_preset_dict(), "real_secret_token.json")
    sym_file = tmp_path / "sym_secret_token.json"
    sym_file.symlink_to(real_file)
    with pytest.raises(pap.PapillaPlatformStepError) as exc_s:
        pap.load_papilla_platform_qc_preset(sym_file)
    assert "SYMLINK_PATH_REJECTED" in str(exc_s.value)
    assert "secret_token" not in str(exc_s.value)

    # Parent symlink rejected
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    _write_preset(real_dir, _base_preset_dict(), "p.json")
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(pap.PapillaPlatformStepError, match="SYMLINK_PATH_REJECTED"):
        pap.load_papilla_platform_qc_preset(sym_dir / "p.json")

    # Directory rejected
    with pytest.raises(pap.PapillaPlatformStepError, match="NOT_REGULAR_FILE"):
        pap.load_papilla_platform_qc_preset(real_dir)

    # Oversized file (> 65536 bytes) rejected
    big = tmp_path / "big.json"
    big.write_bytes(b" " * 70000)
    with pytest.raises(pap.PapillaPlatformStepError, match="PRESET_FILE_TOO_LARGE"):
        pap.load_papilla_platform_qc_preset(big)

    # TOCTOU inode swap detection
    orig_fstat = os.fstat

    def _spoof_fstat(fd: int):
        st = orig_fstat(fd)
        return NS(
            st_mode=st.st_mode,
            st_size=st.st_size,
            st_dev=st.st_dev,
            st_ino=st.st_ino + 999999,
        )

    monkeypatch.setattr(os, "fstat", _spoof_fstat)
    with pytest.raises(pap.PapillaPlatformStepError, match="INVALID_FILE_DESCRIPTOR"):
        pap.load_papilla_platform_qc_preset(real_file)


@pytest.mark.parametrize(
    "mutator,expected_code",
    [
        (lambda d: d["assumptions"].__setitem__("roi_radius_mm", 5.5), "ROI_RADIUS_OUT_OF_RANGE"),
        (lambda d: d["assumptions"].__setitem__("abutment_to_platform_radius_ratio", 0.8), "FLUSH_ABUTMENT_RATIO_PINNED"),
        (lambda d: d["parameters"].__setitem__("min_platform_switch_offset_mm", 0.4), "PLATFORM_SWITCH_OFFSET_PINNED_ZERO"),
        (lambda d: d["assumptions"].__setitem__("fixture_type", "tissue_level"), "INVALID_FIXTURE_TYPE"),
        (lambda d: d.__setitem__("requires_doctor_confirmation", False), "CONFIRMATION_MUST_BE_TRUE"),
        (lambda d: d.__setitem__("disclaimer_vi", "Test/slash"), "DISCLAIMER_POLICY_REJECTED"),
        (lambda d: d.__setitem__("disclaimer_vi", "Test HU 500 cortical density"), "DISCLAIMER_POLICY_REJECTED"),
        (lambda d: d["parameters"].__setitem__("min_buccal_collar_wall_mm", True), "INVALID_NUMERIC_PARAMETER"),
        (lambda d: d.__setitem__("extra_key", 1), "INVALID_TOP_LEVEL_KEYS"),
    ],
)
def test_preset_loader_rejects_tampered_fields(tmp_path, mutator, expected_code):
    d = _base_preset_dict()
    mutator(d)
    p = _write_preset(tmp_path, d)
    with pytest.raises(pap.PapillaPlatformStepError, match=expected_code):
        pap.load_papilla_platform_qc_preset(p)


def test_preset_loader_rejects_duplicate_keys_nan_and_neg_zero(tmp_path):
    base_txt = pap.DEFAULT_PAPILLA_PLATFORM_QC_PRESET.read_text(encoding="utf-8")

    dup_p = tmp_path / "dup.json"
    dup_p.write_text(base_txt.replace('"schema_version": 1,', '"schema_version": 1, "schema_version": 1,'), encoding="utf-8")
    with pytest.raises(pap.PapillaPlatformStepError, match="DUPLICATE_JSON_KEY"):
        pap.load_papilla_platform_qc_preset(dup_p)

    nan_p = tmp_path / "nan.json"
    nan_p.write_text(base_txt.replace('"roi_radius_mm": 7.0', '"roi_radius_mm": NaN'), encoding="utf-8")
    with pytest.raises(pap.PapillaPlatformStepError, match="NON_FINITE_JSON_CONSTANT"):
        pap.load_papilla_platform_qc_preset(nan_p)

    nz_p = tmp_path / "negzero.json"
    nz_p.write_text(base_txt.replace('"polished_collar_height_mm": 0.0', '"polished_collar_height_mm": -0.0'), encoding="utf-8")
    with pytest.raises(pap.PapillaPlatformStepError, match="NEGATIVE_ZERO_REJECTED"):
        pap.load_papilla_platform_qc_preset(nz_p)


# ---------------------------------------------------------------------------
# 3. Analytic Oblique Anisotropic [k, j, i] Phantom (202-8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_voxel_mm,expected_stride", [(0.20, 1), (0.40, 2)])
def test_oblique_anisotropic_labelmap_kji_crest_accuracy(target_voxel_mm, expected_stride):
    # Anisotropic spacings (sx=0.20, sy=0.30, sz=0.25) with oblique 3D rotation (det=+1)
    sp = np.array([0.20, 0.30, 0.25], dtype=np.float64)
    rot = _rotation_matrix_zyx(0.37, -0.24, 0.19)
    origin = np.array([15.0, -22.0, 40.0], dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot @ np.diag(sp)
    affine[:3, 3] = origin

    # Grid shape [nk, nj, ni] = (80, 60, 70)
    nk, nj, ni = 80, 60, 70
    k_top = 45
    data = np.zeros((nk, nj, ni), dtype=bool)
    data[5 : k_top + 1, 5 : nj - 5, 5 : ni - 5] = True
    lm = LabelMap(data, affine)

    # Axis coronal = +k direction in LPS = rot[:, 2]; buccal = +j direction = rot[:, 1]
    u_cor = rot[:, 2]
    axis_lps = tuple(float(c) for c in (-u_cor))  # EditPose axis: platform -> apex
    buccal_lps = tuple(float(c) for c in rot[:, 1])

    # Place platform 1.0 mm apical to exact continuous slab top (k_top + 0.5)
    # Exact analytical slab crest at k = k_top + 0.5 -> s_crest_exact = (k_top + 0.5)*sz along u_cor
    center_ijk = np.array([35.0, 30.0, float(k_top) + 0.5 - (1.0 / sp[2])], dtype=np.float64)
    plat_lps = tuple(float(c) for c in (affine[:3, :3] @ center_ijk + origin))

    verts, faces, eff_step = pap.extract_closed_bone_roi_mesh_from_labelmap(
        lm,
        [plat_lps],
        roi_radius_mm=7.0,
        target_voxel_mm=target_voxel_mm,
    )
    assert eff_step == pytest.approx(float(np.max(sp)) * expected_stride, abs=1e-9)

    # Evaluate height of vertices directly above the platform rim along u_cor
    rel = verts - np.array(plat_lps, dtype=np.float64)
    h_axial = rel @ u_cor
    radial_sq = np.sum(rel * rel, axis=1) - h_axial * h_axial
    near_rim = radial_sq <= (2.5 * 2.5)
    assert bool(np.any(near_rim))
    measured_crest = float(np.max(h_axial[near_rim]))
    expected_sink = 1.0
    assert abs(measured_crest - expected_sink) <= eff_step / 2.0 + 1e-6

    # Also verify through full adapter -> exact sink matches within step/2 and PASSES cleanly!
    bundle = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose(plat_lps, axis_lps=axis_lps, diameter_mm=4.0))],
        bone_labelmap=lm,
        buccal_dir_lps=buccal_lps,
    )
    assert bundle is not None
    qc = bundle["qc"]
    assert qc is not None and qc.mesh_topology_valid is True and qc.has_crestal_bone_overlap is True
    assert abs(qc.min_bone_level_sink_mm - expected_sink) <= eff_step / 2.0 + 1e-6
    assert abs(qc.max_bone_level_sink_mm - expected_sink) <= eff_step / 2.0 + 1e-6
    if expected_stride == 2:
        # Margins: sink_min 1.0 - (-0.5) = 1.5, sink_max 2.5 - 1.0 = 1.5, buccal ~3.5 >> 0.60 -> PASS!
        assert bundle["status"] == "PASS"


# ---------------------------------------------------------------------------
# 4. ROI Sphere-Cap Guard & Dehiscence Phantom (202-7)
# ---------------------------------------------------------------------------


def test_roi_sphere_cap_auto_expands_and_dehiscence_never_forges_crest():
    # A) Auto-expand ROI radius for wide implant + coarse grid
    sp = 0.5
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] *= sp
    data = np.zeros((60, 60, 60), dtype=bool)
    data[5:36, 5:55, 5:55] = True  # z crest at 35.5 * 0.5 = 17.75 mm
    lm = LabelMap(data, aff)
    plat = (15.0, 15.0, 16.75)

    # Diameter 8.0 mm (r=4.0), min_buccal=1.5, step=0.5 -> req_min = 4.0 + 1.5 + 1.0 + 1.0 = 7.5 > 7.0!
    bundle_wide = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose(plat, diameter_mm=8.0))],
        bone_labelmap=lm,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert bundle_wide is not None
    assert bundle_wide["effective_roi_radius_mm"] >= 7.5 - 1e-9

    # B) Dehiscence phantom 1: severe crestal bone loss below platform rim -> PLATFORM_SINK_TOO_SHALLOW (FAIL)
    data_dehisc = np.zeros((60, 60, 60), dtype=bool)
    # Bone top at k=25 -> z = 25.5 * 0.5 = 12.75 mm (4.0 mm below platform z=16.75 -> inside 7.0 mm ROI, sink = -4.0 mm)
    data_dehisc[15:26, 15:45, 15:45] = True
    lm_low = LabelMap(data_dehisc, aff)
    b_low = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose(plat, diameter_mm=4.0))],
        bone_labelmap=lm_low,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b_low is not None
    assert b_low["status"] == "FAIL"
    assert "PLATFORM_SINK_TOO_SHALLOW" in b_low["effective_failure_reasons"]

    # C) Dehiscence phantom 2: lateral bone defect (no bone under rim at all, bone only at x >= 19 mm) -> NO_CRESTAL_BONE_OVERLAP!
    data_side = np.zeros((60, 60, 60), dtype=bool)
    data_side[10:45, 20:40, 38:50] = True  # x in [19..25] mm, platform at x=15 (r=2 -> rim x in [13..17])
    lm_side = LabelMap(data_side, aff)
    b_side = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose(plat, diameter_mm=4.0))],
        bone_labelmap=lm_side,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b_side is not None
    assert b_side["status"] == "UNKNOWN"
    assert "NO_CRESTAL_BONE_OVERLAP" in b_side["effective_failure_reasons"]

    # D) Dehiscence phantom 3a: rim-level buccal bone loss (bone absent for y < 13.75 inside rim y=13.0)
    #    -> NO_CRESTAL_BONE_OVERLAP (sphere-cap NEVER creates a fake crest!)
    data_bdef = np.zeros((60, 60, 60), dtype=bool)
    data_bdef[5:36, 28:52, 10:50] = True
    lm_bdef = LabelMap(data_bdef, aff)
    b_bdef = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose(plat, diameter_mm=4.0))],
        bone_labelmap=lm_bdef,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b_bdef is not None
    assert b_bdef["status"] == "UNKNOWN"
    assert "NO_CRESTAL_BONE_OVERLAP" in b_bdef["effective_failure_reasons"]

    # E) Dehiscence phantom 3b: thin buccal collar wall (y_min = 12.25 -> buccal wall = 0.75 mm < 1.5 mm) -> FAIL!
    data_thin = np.zeros((60, 60, 60), dtype=bool)
    data_thin[5:36, 25:52, 10:50] = True  # y_voxel=25 -> y_surface = 12.25; rim at y=13.0 -> wall = 0.75 mm
    lm_thin = LabelMap(data_thin, aff)
    b_thin = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose(plat, diameter_mm=4.0))],
        bone_labelmap=lm_thin,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b_thin is not None
    assert b_thin["status"] == "FAIL"
    assert "BUCCAL_COLLAR_WALL_TOO_THIN" in b_thin["effective_failure_reasons"]


# ---------------------------------------------------------------------------
# 5. ROI Quantization Precision Band & Honest Disclosures (202-6, 202-9)
# ---------------------------------------------------------------------------


def test_labelmap_precision_band_downgrades_marginal_pass_to_unknown_and_discloses_step():
    # 0.20 mm isotropic voxels -> stride=2 -> effective_step_mm = 0.40 mm
    sp = 0.20
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] *= sp
    data = np.zeros((120, 120, 120), dtype=bool)
    # Bone slab: k in [10..60] (z crest at ~12.1 mm), j in [20..100] (y min ~ 3.9 mm), i in [20..100]
    data[10:61, 20:101, 20:101] = True
    lm = LabelMap(data, aff)

    # Case A: Comfortable margins (> 1.0 mm on sink and buccal wall) -> PASS (n==1)
    # Platform at (12.0, 10.0, 11.1): sink ~ 1.0 mm (margins 1.5, 1.5), buccal (-y) wall ~ 10.0 - 3.9 - 2.0 = 4.1 mm (margin 2.6)
    b_pass = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose((12.0, 10.0, 11.1), diameter_mm=4.0))],
        bone_labelmap=lm,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b_pass is not None
    assert b_pass["effective_bone_grid_step_mm"] == pytest.approx(0.40, abs=1e-9)
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    txt_pass = pap.format_papilla_platform_qc_status(b_pass)
    lines_pass = _assert_clean_status_lines(txt_pass)
    assert len(lines_pass) == 3
    assert "PASS" in lines_pass[0]
    # Opus 202-9 & 202-6 disclosures mandatory even for n == 1 PASS!
    assert "bone_level" in lines_pass[2]
    assert "0.0 mm" in lines_pass[2]
    assert "phân đoạn AI" in lines_pass[2]
    assert "±0.40 mm" in lines_pass[2]

    # Case B: Marginal sink passing by ~0.20 mm < 0.40 mm -> downgraded to UNKNOWN (BONE_GRID_PRECISION_BAND)!
    # Crest ~ 12.1 mm; min_subcrestal_sink = -0.5 mm -> put platform at z = 12.40 mm -> sink ~ -0.30 mm (margin ~ 0.20 < 0.40)
    b_marg = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose((12.0, 10.0, 12.40), diameter_mm=4.0))],
        bone_labelmap=lm,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b_marg is not None
    assert b_marg["status"] == "UNKNOWN"
    assert b_marg["passed"] is False
    assert "BONE_GRID_PRECISION_BAND" in b_marg["effective_failure_reasons"]
    txt_marg = pap.format_papilla_platform_qc_status(b_marg)
    _assert_clean_status_lines(txt_marg)
    assert "BONE_GRID_PRECISION_BAND" in txt_marg


# ---------------------------------------------------------------------------
# 6. No Buccal Fallback (202-1) & Per-Quadrant Midline Scope (202-2)
# ---------------------------------------------------------------------------


def test_missing_buccal_never_passes_and_preserves_geometric_fail():
    bone = _closed_box_mesh(-30.0, 30.0, -10.0, 10.0, -20.0, 1.0)

    # A) Passing sink + single site, NO buccal markup -> UNKNOWN (BUCCAL_DIRECTION_UNVERIFIED), NEVER PASS!
    b_unk = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose((0.0, 0.0, 0.0), diameter_mm=4.0))],
        bone_mesh_lps=bone,
        buccal_dir_lps=None,
    )
    assert b_unk is not None
    assert b_unk["status"] == "UNKNOWN"
    assert b_unk["passed"] is False
    assert b_unk["buccal_verified"] is False
    assert b_unk["summary_metrics"]["min_buccal_collar_wall_mm"] is None
    assert "BUCCAL_DIRECTION_UNVERIFIED" in b_unk["effective_failure_reasons"]
    txt_unk = pap.format_papilla_platform_qc_status(b_unk)
    lines_unk = _assert_clean_status_lines(txt_unk)
    assert "UNKNOWN" in lines_unk[0]
    assert "BUCCAL_DIRECTION_UNVERIFIED" in lines_unk[1]
    assert "chưa có hướng má" in lines_unk[1]
    assert "chưa có 2 mốc hướng má ngoài" in lines_unk[2]

    # B) Failing inter-implant spacing (2.0 mm < 3.0 mm), NO buccal markup -> FAIL preserved + BUCCAL_DIRECTION_UNVERIFIED!
    b_fail = pap.evaluate_multi_implant_papilla_platform_qc(
        [
            (45, _pose((-3.0, 0.0, 0.0), diameter_mm=4.0)),
            (46, _pose((3.0, 0.0, 0.0), diameter_mm=4.0)),
        ],
        bone_mesh_lps=bone,
        buccal_dir_lps=None,
    )
    assert b_fail is not None
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert b_fail["summary_metrics"]["min_buccal_collar_wall_mm"] is None
    assert "INTER_IMPLANT_CRESTAL_SPACING_VIOLATION" in b_fail["effective_failure_reasons"]
    assert "BUCCAL_DIRECTION_UNVERIFIED" in b_fail["effective_failure_reasons"]
    txt_fail = pap.format_papilla_platform_qc_status(b_fail)
    _assert_clean_status_lines(txt_fail)
    assert "FAIL" in txt_fail


def test_per_quadrant_buccal_scope_and_cross_quadrant_midline_non_certification():
    bone = _closed_box_mesh(-30.0, 30.0, -10.0, 10.0, -20.0, 1.0)

    # A) Same quadrant (45, 46) with explicit buccal & valid pair contact -> PASS in 1 engine call
    b_same = pap.evaluate_multi_implant_papilla_platform_qc(
        [
            (45, _pose((-5.0, 0.0, 0.0), diameter_mm=4.0)),
            (46, _pose((5.0, 0.0, 0.0), diameter_mm=4.0)),
        ],
        bone_mesh_lps=bone,
        buccal_dir_lps=(0.0, -1.0, 0.0),
        pair_contacts_lps={("FDI-45", "FDI-46"): (0.0, 0.0, 4.0)},
    )
    assert b_same is not None
    assert len(b_same["quadrant_qcs"]) == 1
    assert b_same["cross_quadrant"] is False
    assert b_same["status"] == "PASS"
    assert b_same["passed"] is True

    # B) Cross-quadrant (41 in Q4, 31 in Q3) with ONE single global buccal_dir_lps ->
    #    runs 2 engine calls, NEVER applies single buccal across quadrants, forces UNKNOWN!
    b_cross_single = pap.evaluate_multi_implant_papilla_platform_qc(
        [
            (41, _pose((-5.0, 0.0, 0.0), diameter_mm=4.0)),
            (31, _pose((5.0, 0.0, 0.0), diameter_mm=4.0)),
        ],
        bone_mesh_lps=bone,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b_cross_single is not None
    assert len(b_cross_single["quadrant_qcs"]) == 2
    assert b_cross_single["qc"] is None
    assert b_cross_single["cross_quadrant"] is True
    assert b_cross_single["buccal_verified"] is False
    assert b_cross_single["status"] == "UNKNOWN"
    assert "CROSS_QUADRANT_MIDLINE_UNVERIFIED" in b_cross_single["effective_failure_reasons"]
    assert "BUCCAL_DIRECTION_UNVERIFIED" in b_cross_single["effective_failure_reasons"]
    txt_cs = pap.format_papilla_platform_qc_status(b_cross_single)
    lines_cs = _assert_clean_status_lines(txt_cs)
    assert "nhiều cung hàm" in lines_cs[2]

    # C) Cross-quadrant with per-quadrant buccal_dirs_by_quadrant={3: ..., 4: ...}:
    #    each quadrant's buccal wall IS verified, yet midline pair is NOT certified -> UNKNOWN!
    b_cross_pq = pap.evaluate_multi_implant_papilla_platform_qc(
        [
            (41, _pose((-5.0, 0.0, 0.0), diameter_mm=4.0)),
            (31, _pose((5.0, 0.0, 0.0), diameter_mm=4.0)),
        ],
        bone_mesh_lps=bone,
        buccal_dirs_by_quadrant={4: (0.0, -1.0, 0.0), 3: (0.0, -1.0, 0.0)},
    )
    assert b_cross_pq is not None
    assert len(b_cross_pq["quadrant_qcs"]) == 2
    assert b_cross_pq["buccal_verified"] is True
    assert b_cross_pq["summary_metrics"]["min_buccal_collar_wall_mm"] == pytest.approx(8.0, abs=1e-6)
    assert b_cross_pq["status"] == "UNKNOWN"
    assert b_cross_pq["effective_failure_reasons"] == ("CROSS_QUADRANT_MIDLINE_UNVERIFIED",)
    _assert_clean_status_lines(pap.format_papilla_platform_qc_status(b_cross_pq))

    # D) Cross-quadrant where Q3 FAILS buccal wall -> overall status is FAIL!
    #    Put Q3 implant near y = -7.0 so buccal (-y) wall = 3.0 - 2.0 = 1.0 < 1.5 mm -> FAIL!
    b_cross_fail = pap.evaluate_multi_implant_papilla_platform_qc(
        [
            (41, _pose((-5.0, 0.0, 0.0), diameter_mm=4.0)),
            (31, _pose((5.0, -7.0, 0.0), diameter_mm=4.0)),
        ],
        bone_mesh_lps=bone,
        buccal_dirs_by_quadrant={4: (0.0, -1.0, 0.0), 3: (0.0, -1.0, 0.0)},
    )
    assert b_cross_fail is not None
    assert b_cross_fail["status"] == "FAIL"
    assert "BUCCAL_COLLAR_WALL_TOO_THIN" in b_cross_fail["effective_failure_reasons"]
    assert "CROSS_QUADRANT_MIDLINE_UNVERIFIED" in b_cross_fail["effective_failure_reasons"]


def test_formatter_fail_closed_on_tampered_bundles():
    bone = _closed_box_mesh(-30.0, 30.0, -10.0, 10.0, -20.0, 1.0)
    b_ok = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose((0.0, 0.0, 0.0), diameter_mm=4.0))],
        bone_mesh_lps=bone,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b_ok is not None and b_ok["status"] == "PASS"

    # Error code or None -> static UNKNOWN
    assert pap.format_papilla_platform_qc_status(None) == pap._UNKNOWN_PAPILLA_QC_STATUS
    assert pap.format_papilla_platform_qc_status(b_ok, error_code="QC_UNAVAILABLE") == pap._UNKNOWN_PAPILLA_QC_STATUS

    # Forged PASS while buccal_verified=False -> static UNKNOWN
    tampered1 = dict(b_ok, buccal_verified=False)
    assert pap.format_papilla_platform_qc_status(tampered1) == pap._UNKNOWN_PAPILLA_QC_STATUS

    # Missing diagnostics (worker-only bundle without UI-thread attach) -> static UNKNOWN
    tampered2 = dict(b_ok, diagnostics=None, quadrant_diagnostics=None)
    assert pap.format_papilla_platform_qc_status(tampered2) == pap._UNKNOWN_PAPILLA_QC_STATUS

    # Forged review_mode="approved" inside diagnostics -> static UNKNOWN
    bad_diag = dict(b_ok["diagnostics"], review_mode="approved")
    tampered3 = dict(b_ok, diagnostics=bad_diag, quadrant_diagnostics=((4, bad_diag),))
    assert pap.format_papilla_platform_qc_status(tampered3) == pap._UNKNOWN_PAPILLA_QC_STATUS


# ---------------------------------------------------------------------------
# 7. MultiImplantPanel Decoupled UI, Resilience & ReviewGraph Thread Safety
#    (202-3, 202-4, 202-5)
# ---------------------------------------------------------------------------


def _make_panel_for_decouple_tests(graph: ReviewGraph, primary_result: Any) -> MultiImplantPanel:
    panel = MultiImplantPanel.__new__(MultiImplantPanel)
    panel._disposed = False
    panel._observers = []
    panel.bundle = NS(pathway="mandible")
    panel.mode = "demo"
    pose = _pose((0.0, 0.0, 0.0))
    panel.primary_pose = pose
    gate = NS(is_intake_blocked=False, graph=graph)
    panel.editor = NS(gate=gate, current_pose=pose, ctx=None, edit_blocker=lambda: None)
    panel.owner = NS(editor=panel.editor, multi_box=NS(collapsed=False))
    panel.session = NS(
        demo_bundle=panel.bundle,
        current_step=7,
        gate=gate,
        workflow_mode="demo",
        layers=NS(mode="clinician"),
        real_inputs={},
    )
    panel.kit = NS(currentData="simulation")
    panel.catalog = multi.simulation_catalog()
    panel.preview_node = None
    panel.report = _FakeReport()
    panel.status = _FakeLabel()
    panel.papilla_label = _FakeLabel()
    panel.timer = _FakeTimer()
    panel.editors = {}
    panel.add_button = Mock()
    panel.remove_button = Mock()
    panel.evaluate_button = Mock()
    panel.preview_button = Mock()
    panel.cancel_button = Mock()
    panel.confirm = NS(checked=False, blockSignals=Mock(), setChecked=Mock())
    panel._submitted_canal = None

    step_state = {"result": None, "future": object(), "primary_ready": True}

    def _collect():
        if not step_state["primary_ready"] or step_state["future"] is None:
            return None
        step_state["future"] = None
        step_state["result"] = primary_result
        panel.step.future = None
        panel.step.result = primary_result
        return primary_result

    panel.step = NS(
        future=step_state["future"],
        result=None,
        collect=_collect,
        invalidate=Mock(),
        dispose=Mock(),
    )
    panel._step_state = step_state
    return panel


def test_panel_decoupled_primary_publishes_while_papilla_still_running_and_reviewgraph_ui_only(monkeypatch):
    graph = ReviewGraph()
    graph.add(Artifact("plan_1", "implant_plan"))
    before = deepcopy(vars(graph))

    fake_primary = NS(
        bridge=None,
        bridge_qc=None,
        bridge_qc_error=None,
        blocked=False,
        path=NS(compatible=True, pairs=()),
    )
    monkeypatch.setattr(multi, "describe", lambda _res: "PRIMARY_REPORT_OK")

    panel = _make_panel_for_decouple_tests(graph, fake_primary)

    # Create a real worker bundle WITHOUT diagnostics (simulating background worker)
    bone = _closed_box_mesh(-30.0, 30.0, -10.0, 10.0, -20.0, 1.0)
    worker_bundle = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose((0.0, 0.0, 0.0), diameter_mm=4.0))],
        bone_mesh_lps=bone,
        buccal_dir_lps=(0.0, -1.0, 0.0),
        include_diagnostics=False,
        review_graph=None,
    )
    assert worker_bundle is not None
    assert worker_bundle["diagnostics"] is None and worker_bundle["quadrant_diagnostics"] is None

    # Papilla future NOT done yet!
    pf: Future = Future()
    panel._papilla_future = pf
    panel._papilla_cancel = Event()

    diag_calls: List[Any] = []
    orig_diag = pap.papilla_platform_diagnostics

    def _spy_diag(qc_obj, *, case_tag="case", review_graph=None):
        diag_calls.append((qc_obj, case_tag, review_graph))
        return orig_diag(qc_obj, case_tag=case_tag, review_graph=review_graph)

    monkeypatch.setattr(pap, "papilla_platform_diagnostics", _spy_diag)

    # Tick 1: Primary finishes while papilla is STILL pending -> primary MUST publish immediately, timer keeps running!
    panel._finish()
    assert panel.step.result is fake_primary
    assert "PRIMARY_REPORT_OK" in panel.report.plainText
    assert "ESTIMATED" in panel.status.text
    assert panel.timer.stopped is False  # Still waiting for papilla!
    assert len(diag_calls) == 0

    # Tick 2: Papilla completes -> UI thread attaches diagnostics ONCE with ReviewGraph, updates UI, stops timer!
    pf.set_result(worker_bundle)
    panel._finish()
    assert panel._papilla_future is None
    assert panel.timer.stopped is True
    assert len(diag_calls) == 1
    assert diag_calls[0][2] is graph
    assert panel.papilla_qc_bundle is not None
    assert panel.papilla_qc_bundle["status"] == "PASS"
    assert "QC mào xương và gai nướu liên trụ: PASS" in panel.papilla_label.text
    assert "PRIMARY_REPORT_OK" in panel.report.plainText
    assert "QC mào xương và gai nướu liên trụ: PASS" in panel.report.plainText
    assert vars(graph) == before


def test_panel_submit_spy_never_passes_reviewgraph_and_run_resilience(monkeypatch):
    graph = ReviewGraph()
    graph.add(Artifact("plan_1", "implant_plan"))

    submitted_calls: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

    def _spy_submit(fn, *args, **kwargs):
        # Opus 202-5: NO argument passed to _PAPILLA_EXECUTOR.submit may have type is ReviewGraph!
        for a in args:
            assert type(a) is not ReviewGraph
        for v in kwargs.values():
            assert type(v) is not ReviewGraph
        submitted_calls.append((args, kwargs))
        f: Future = Future()
        return f

    monkeypatch.setattr(panel_mod._PAPILLA_EXECUTOR, "submit", _spy_submit)

    sp = 0.5
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] *= sp
    data = np.ones((20, 20, 20), dtype=bool)
    bone_lm = LabelMap(data, aff)

    panel = MultiImplantPanel.__new__(MultiImplantPanel)
    panel.bundle = NS(pathway="mandible", is_real=False)
    panel.session = NS(gate=NS(graph=graph))
    panel.editors = {
        45: NS(current_pose=_pose((3.0, 5.0, 5.0))),
        46: NS(current_pose=_pose((8.0, 5.0, 5.0))),
    }
    panel.nodes = {"buccal": NS(currentNode=lambda: None)}
    panel.papilla_label = _FakeLabel()
    ctx = NS(pathway="mandible", masks={"bone": bone_lm})

    panel._start_papilla_qc(ctx)
    assert len(submitted_calls) == 1
    assert panel._papilla_future is not None
    assert panel._papilla_cancel is not None
    # Verify buccal_dir_lps is None when buccal node is unset (NO frame[:3, 1] fallback!)
    args0 = submitted_calls[0][0]
    assert args0[2] is None

    # Cancellation via _cancel_papilla / _reset_result / dispose sets cancel event & clears state
    cancel_ev = panel._papilla_cancel
    panel.timer = _FakeTimer()
    panel.step = NS(invalidate=Mock(), dispose=Mock())
    panel._observers = []
    panel.preview_node = None
    panel.report = _FakeReport()
    panel.status = _FakeLabel()
    panel._reset_result()
    assert cancel_ev.is_set() is True
    assert panel._papilla_future is None
    assert panel.papilla_qc_bundle is None
    assert panel.papilla_label.text == ""

    # Opus 202-4: Resilience — faulty buccal markup node raises -> caught cleanly, sets QC_UNAVAILABLE
    panel.nodes = {"buccal": NS(currentNode=lambda: object())}
    panel._points = Mock(side_effect=ValueError("only 1 buccal point"))
    panel._start_papilla_qc(ctx)
    assert panel._papilla_future is None
    assert panel.papilla_qc_error == "QC_UNAVAILABLE"
    assert panel.papilla_label.text == pap._UNKNOWN_PAPILLA_QC_STATUS


def test_bare_instance_publish_papilla_is_safe_noop():
    bare = object.__new__(MultiImplantPanel)
    assert bare._papilla_future is None
    assert bare._papilla_cancel is None
    assert bare.papilla_qc_bundle is None
    assert bare.papilla_qc_error is None
    assert bare.papilla_label is None
    # Must not raise on bare instance
    bare._publish_papilla()
    assert bare.papilla_qc_bundle is None
    assert bare.papilla_qc_error is None


def test_enclosed_marrow_void_filled_while_open_dehiscence_preserved():
    sp = 0.5
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] *= sp
    data = np.zeros((50, 50, 50), dtype=bool)
    # Solid bone block k in [10..34] (z crest at 17.25 mm), j in [10..40], i in [10..40]
    data[10:35, 10:41, 10:41] = True
    # Carve a strictly enclosed interior marrow cavity inside bone
    data[16:26, 18:32, 18:32] = False
    lm = LabelMap(data, aff)

    # Without hole filling, the enclosed cavity would emit a negative-volume shell -> MESH_TOPOLOGY_INVALID!
    b = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose((12.5, 12.5, 16.0), diameter_mm=4.0))],
        bone_labelmap=lm,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b is not None
    assert b["qc"] is not None
    assert b["qc"].mesh_topology_valid is True
    assert b["status"] == "PASS"

    # Now open the cavity to the buccal exterior (-y, j=0..24) -> open buccal dehiscence MUST NOT be filled!
    data_open = data.copy()
    data_open[16:35, 0:25, 18:32] = False
    lm_open = LabelMap(data_open, aff)
    b_open = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose((12.5, 12.5, 16.0), diameter_mm=4.0))],
        bone_labelmap=lm_open,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert b_open is not None
    assert b_open["qc"] is not None
    assert b_open["qc"].mesh_topology_valid is True
    assert b_open["status"] in ("FAIL", "UNKNOWN")
    assert b_open["passed"] is False
    assert (
        "NO_CRESTAL_BONE_OVERLAP" in b_open["effective_failure_reasons"]
        or "BUCCAL_COLLAR_WALL_TOO_THIN" in b_open["effective_failure_reasons"]
    )


def test_panel_reverse_order_papilla_first_and_worker_cancel_event(monkeypatch):
    # A) Worker cancel_event checkpoint returns None immediately
    bone = _closed_box_mesh(-30.0, 30.0, -10.0, 10.0, -20.0, 1.0)
    ev = Event()
    ev.set()
    res_cancelled = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose((0.0, 0.0, 0.0), diameter_mm=4.0))],
        bone_mesh_lps=bone,
        buccal_dir_lps=(0.0, -1.0, 0.0),
        include_diagnostics=False,
        review_graph=None,
        cancel_event=ev,
    )
    assert res_cancelled is None

    # B) Reverse order: papilla finishes BEFORE primary -> timer stays alive until primary finishes,
    #    then preview_node gets ImplantVN.PapillaPlatformQCStatus and report gets both once!
    graph = ReviewGraph()
    graph.add(Artifact("plan_1", "implant_plan"))
    fake_bridge = NS(
        vertices_lps=np.zeros((3, 3)),
        faces=np.zeros((1, 3), dtype=int),
        status="ESTIMATED",
        requires_doctor_confirmation=True,
    )
    fake_primary = NS(
        bridge=fake_bridge,
        bridge_qc=None,
        bridge_qc_error=None,
        blocked=False,
        path=NS(compatible=True, pairs=()),
    )
    monkeypatch.setattr(multi, "describe", lambda _res: "PRIMARY_BRIDGE_REPORT")
    monkeypatch.setattr(
        panel_mod,
        "model_node_from_mesh_lps",
        lambda _v, _f, name="", **_kw: _FakePreviewNode(name),
    )

    panel = _make_panel_for_decouple_tests(graph, fake_primary)
    panel._step_state["primary_ready"] = False

    worker_bundle = pap.evaluate_multi_implant_papilla_platform_qc(
        [(46, _pose((0.0, 0.0, 0.0), diameter_mm=4.0))],
        bone_mesh_lps=bone,
        buccal_dir_lps=(0.0, -1.0, 0.0),
        include_diagnostics=False,
        review_graph=None,
    )
    pf: Future = Future()
    pf.set_result(worker_bundle)
    panel._papilla_future = pf
    panel._papilla_cancel = Event()

    # Tick 1: Papilla finishes while primary still pending -> papilla_label updated, timer NOT stopped!
    panel._finish()
    assert panel._papilla_future is None
    assert panel.papilla_qc_bundle is not None
    assert "QC mào xương và gai nướu liên trụ: PASS" in panel.papilla_label.text
    assert panel.timer.stopped is False

    # Tick 2: Primary finishes -> preview_node tagged, report contains primary + papilla once, timer stops!
    panel._step_state["primary_ready"] = True
    panel._finish()
    assert panel.timer.stopped is True
    assert panel.preview_node is not None
    assert panel.preview_node.GetAttribute("ImplantVN.PapillaPlatformQCStatus") == "PASS"
    assert "PRIMARY_BRIDGE_REPORT" in panel.report.plainText
    assert panel.report.plainText.count("QC mào xương và gai nướu liên trụ: PASS") == 1

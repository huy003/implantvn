"""Wave 27 Slice 3 (#216 ADAPTER-GBR-TENTING-QC) — Hardened Chairside Adapter & Preset Tests.

Covers:
1. Append-only AST (Python 3.9+), zero duplicate top-level bindings (exempt __all__),
   zero @dataclass / dataclasses in appended block (X-1), zero numpy & zero raw "import re".
2. Unregistered spec_from_file_location + exec_module standalone execution (X-1 P1).
3. Default preset loading, F06 compliance, and parametrized zero-echo loader hardening (T-3).
4. Rule-5 downgrade matrix, partial-input progression, FAIL preservation with line3 disclosure.
5. X-2 / 216-1 F06 display map (APICAL_CORTEX_OVERPENETRATION -> APICAL_TIP_OVERPENETRATION)
   across ALL 9 upstream reasons + verified-FAIL static fallback.
6. Formatter tamper resistance (including X-4 *_assumed flags) and zero bone_mesh_sha256 leak.
7. Strict anti-forgery screw/target/obstacle container checks (Opus 213-1).
8. Planned-implant EditPose / duck-typed numpy coercion without axis negation, deterministic
   IMPLANT-{k} IDs, unclean raw_id zero-echo rejection, and Unicode uniqueness (216-2).
9. SE(3) 1000 mm invariance, X-3 exception wrapping, ReviewGraph immutability, monkeypatch
   immunity, and real anonymized BlueSky bundles (real_lower & real_upper).
"""
from __future__ import annotations

import ast
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

import ivn.phi_f06_guard as guard_mod
from ivn.gbr_tenting_qc import (
    DefectCoverageTargetSpec,
    GBR_TENTING_FAILURE_REASONS,
    GbrObstaclePolylineSpec,
    GbrTentingQC,
    GbrTentingThresholds,
    TentingScrewSpec,
)
from ivn.phi_f06_guard import validate_clean_identifier
from ivn.review import Artifact, ReviewGraph

import ImplantVNLib.logic.gbr_tenting_step as step_mod
from ImplantVNLib.logic.gbr_tenting_step import (
    DEFAULT_GBR_TENTING_QC_PRESET,
    GbrTentingQCPreset,
    GbrTentingStepError,
    evaluate_chairside_gbr_tenting_qc,
    format_gbr_tenting_qc_status,
    gbr_tenting_diagnostics,
    load_gbr_tenting_qc_preset,
)
from ImplantVNLib.logic.implant_edit import EditPose

_STEP_PATH = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "gbr_tenting_step.py"
_APPEND_START_LINE = 1143


# =============================================================================
# Analytic Ridge Box, SE(3), and Real Demo Bundle Helpers
# =============================================================================


def _make_box_mesh(
    x_bounds: Tuple[float, float] = (-10.0, 10.0),
    y_bounds: Tuple[float, float] = (-6.0, 0.0),
    z_bounds: Tuple[float, float] = (-5.0, 5.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight outward-oriented closed 2-manifold rectangular alveolar ridge box."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    z0, z1 = z_bounds
    verts = np.array(
        [
            [x0, y0, z0],  # 0
            [x1, y0, z0],  # 1
            [x1, y1, z0],  # 2
            [x0, y1, z0],  # 3
            [x0, y0, z1],  # 4
            [x1, y0, z1],  # 5
            [x1, y1, z1],  # 6
            [x0, y1, z1],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [3, 7, 6], [3, 6, 2],  # +Y (buccal face y=0)
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.int64,
    )
    return verts, faces


def _analytic_passing_inputs() -> Dict[str, Any]:
    """Analytic 2-screw horizontal GBR setup on y in [-6, 0] ridge box.

    Buccal surface is y = 0; screws start at y = +2.5 and run along (0, -1, 0):
    - standoff = 2.50 mm (within [1.5, 4.5])
    - total_length = 8.00 mm -> intraosseous purchase = 5.50 mm (>= 3.50), overpenetration = 0.00 mm
    - inter-screw span = 7.00 mm (<= 10.0), clearance = 7.0 - 1.5 = 5.50 mm (>= 2.0)
    - defect target at (0, 0, 0) achieves 2.50 mm graft thickness (>= 2.00)
    - tooth_root at x = +8.5 clears screw at x = +3.5 by 5.0 - 0.75 - 1.0 = 3.25 mm (>= 1.0)
    """
    verts, faces = _make_box_mesh()
    screw_dicts_partial = [
        {
            "screw_id": "TS-1",
            "head_center_lps": (-3.5, 2.5, 0.0),
            "axis_head_to_tip_lps": (0.0, -1.0, 0.0),
        },
        {
            "screw_id": "TS-2",
            "head_center_lps": (3.5, 2.5, 0.0),
            "axis_head_to_tip_lps": (0.0, -1.0, 0.0),
        },
    ]
    screw_specs_full = [
        TentingScrewSpec("TS-1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 8.0, 0.75, 1.75, 2.5),
        TentingScrewSpec("TS-2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 8.0, 0.75, 1.75, 2.5),
    ]
    target_dict_partial = [{"target_id": "DEH-1", "defect_point_lps": (0.0, 0.0, 0.0)}]
    target_specs_full = [DefectCoverageTargetSpec("DEH-1", (0.0, 0.0, 0.0), 2.0)]
    anat_obstacles = [
        GbrObstaclePolylineSpec(
            obstacle_id="ROOT-MESIAL",
            obstacle_kind="tooth_root",
            points_lps=((8.5, -3.0, 3.0), (8.5, -3.0, -5.0)),
            safety_radius_mm=1.0,
        )
    ]
    planned_implant = EditPose(
        platform_lps=(0.0, -3.0, 4.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=3.2,
        length_mm=8.0,
    )
    return {
        "verts": verts,
        "faces": faces,
        "screw_dicts_partial": screw_dicts_partial,
        "screw_specs_full": screw_specs_full,
        "target_dict_partial": target_dict_partial,
        "target_specs_full": target_specs_full,
        "anat_obstacles": anat_obstacles,
        "planned_implant": planned_implant,
    }


def _assert_lines_f06_clean(text: str) -> List[str]:
    lines = text.splitlines()
    assert len(lines) == 3
    for line in lines:
        assert "/" not in line and "\\" not in line and "\u00b5" not in line and "\u03bc" not in line
        validate_clean_identifier(
            line,
            field_name="status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    return lines


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    tv = rng.normal(size=3)
    tv = tv / np.linalg.norm(tv) * t_norm
    return q, tv


def _find_demo_bundles_dir() -> Optional[Path]:
    for env_key in ("IMPLANTVN_DEMO_BUNDLE_DIR", "IVN_EXTERNAL_SAMPLES_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            cand = Path(raw)
            if (cand / "real_lower").is_dir() and (cand / "real_upper").is_dir():
                return cand
    for cand in (
        _REPO_ROOT / "outputs" / "demo_bundles",
        _REPO_ROOT.parent / "implantvn" / "outputs" / "demo_bundles",
        Path("/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles"),
    ):
        if (cand / "real_lower").is_dir() and (cand / "real_upper").is_dir():
            return cand
    return None


def _build_real_ridge_roi(
    bundle: Any,
    case_key: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, EditPose, List[GbrObstaclePolylineSpec]]:
    """Extract a watertight CBCT_LPS ridge ROI mesh & real anatomical obstacles from demo bundle."""
    aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    bone_key = "mandible" if case_key == "real_lower" else "maxilla_skull"
    if bone_key in bundle.masks and np.any(bundle.masks[bone_key]):
        b_mask = np.asarray(bundle.masks[bone_key], dtype=bool)
        bk, bj, bi = np.nonzero(b_mask)
        step = max(1, len(bk) // 12000)
        ijk = np.column_stack((bi[::step], bj[::step], bk[::step])).astype(np.float64)
        bone_pts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
    else:
        ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
        bone_pts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)

    med = np.median(bone_pts, axis=0)
    post_mask = (bone_pts[:, 0] < med[0] - 6.0) & (bone_pts[:, 1] < med[1] + 10.0)
    roi_seed = bone_pts[post_mask] if int(np.count_nonzero(post_mask)) >= 50 else bone_pts
    occ_sign = 1.0 if case_key == "real_lower" else -1.0
    occ_axis = np.array([0.0, 0.0, occ_sign], dtype=np.float64)

    z_proj = roi_seed @ occ_axis
    z_q75 = float(np.percentile(z_proj, 75))
    band = roi_seed[np.abs(z_proj - z_q75) <= 3.0]
    anchor = np.median(band if len(band) >= 10 else roi_seed, axis=0)

    local_xy = roi_seed[np.linalg.norm(roi_seed[:, :2] - anchor[:2], axis=1) <= 16.0]
    if len(local_xy) < 20:
        local_xy = roi_seed
    centered_xy = local_xy[:, :2] - local_xy[:, :2].mean(axis=0)
    _, _, vt = np.linalg.svd(centered_xy, full_matrices=False)
    t_hat = np.array([float(vt[0, 0]), float(vt[0, 1]), 0.0], dtype=np.float64)
    t_hat /= np.linalg.norm(t_hat)
    b_hat = np.cross(occ_axis, t_hat)
    b_hat /= np.linalg.norm(b_hat)
    if float(np.dot(anchor - med, b_hat)) < 0.0:
        b_hat = -b_hat
        t_hat = -t_hat

    rel = local_xy - anchor
    u_t = rel @ t_hat
    u_b = rel @ b_hat
    u_z = rel @ occ_axis
    in_box = (np.abs(u_t) <= 8.0) & (u_z >= -8.0) & (u_z <= 3.0)
    sub_b = u_b[in_box] if int(np.count_nonzero(in_box)) >= 20 else u_b
    b_ling = float(np.clip(np.percentile(sub_b, 10), -11.0, -5.5))
    b_bucc = float(np.clip(np.percentile(sub_b, 85), -1.0, 2.0))
    if b_bucc - b_ling < 6.0:
        b_ling = b_bucc - 6.5

    s_stations = np.linspace(-7.5, 7.5, 5)
    sec_bz = [(b_ling, -7.0), (b_bucc, -7.0), (b_bucc, 1.0), (b_ling, 1.0)]
    n_sec = len(sec_bz)
    verts_list = [anchor + s_val * t_hat + bv * b_hat + zv * occ_axis for s_val in s_stations for bv, zv in sec_bz]
    v_ridge = np.asarray(verts_list, dtype=np.float64)

    rh_sign = float(np.dot(np.cross(t_hat, b_hat), occ_axis))
    faces_list: List[List[int]] = []
    m_st = len(s_stations)
    last_base = (m_st - 1) * n_sec
    if rh_sign > 0.0:
        faces_list.extend([[0, 2, 1], [0, 3, 2]])
        faces_list.extend([[last_base + 0, last_base + 1, last_base + 2], [last_base + 0, last_base + 2, last_base + 3]])
    else:
        faces_list.extend([[0, 1, 2], [0, 2, 3]])
        faces_list.extend([[last_base + 0, last_base + 2, last_base + 1], [last_base + 0, last_base + 3, last_base + 2]])
    for st_i in range(m_st - 1):
        base0, base1 = st_i * n_sec, (st_i + 1) * n_sec
        for k in range(n_sec):
            kn = (k + 1) % n_sec
            a0, b0, a1, b1 = base0 + k, base0 + kn, base1 + k, base1 + kn
            if rh_sign > 0.0:
                faces_list.extend([[a0, b0, b1], [a0, b1, a1]])
            else:
                faces_list.extend([[a0, b1, b0], [a0, a1, b1]])
    f_ridge = np.asarray(faces_list, dtype=np.int64)

    mid_b = 0.5 * (b_ling + b_bucc)
    planned_pose = EditPose(
        platform_lps=tuple(float(c) for c in (anchor + mid_b * b_hat + 1.0 * occ_axis)),
        axis_lps=tuple(float(c) for c in (-occ_axis)),
        diameter_mm=3.2,
        length_mm=7.5,
    )
    anat_obstacles: List[GbrObstaclePolylineSpec] = [
        GbrObstaclePolylineSpec(
            obstacle_id=f"ROOT_{case_key}",
            obstacle_kind="tooth_root",
            points_lps=(
                tuple(float(c) for c in (anchor + 7.2 * t_hat + mid_b * b_hat + 2.0 * occ_axis)),
                tuple(float(c) for c in (anchor + 7.2 * t_hat + mid_b * b_hat - 6.5 * occ_axis)),
            ),
            safety_radius_mm=1.0,
        ),
    ]
    if case_key == "real_lower" and "mandibular_canal" in bundle.masks and np.any(bundle.masks["mandibular_canal"]):
        anat_obstacles.append(
            GbrObstaclePolylineSpec(
                obstacle_id="IAN_REAL_LOWER",
                obstacle_kind="ian_canal",
                points_lps=(
                    tuple(float(c) for c in (anchor - 7.0 * t_hat + mid_b * b_hat - 9.5 * occ_axis)),
                    tuple(float(c) for c in (anchor + 7.0 * t_hat + mid_b * b_hat - 9.5 * occ_axis)),
                ),
                safety_radius_mm=1.5,
            )
        )

    buccal_surface_origin = anchor + b_bucc * b_hat - 2.5 * occ_axis
    ridge_w = float(b_bucc - b_ling)
    return v_ridge, f_ridge, buccal_surface_origin, t_hat, b_hat, ridge_w, planned_pose, anat_obstacles


class _BytesPathLike:
    def __init__(self, raw: bytes) -> None:
        self._raw = raw

    def __fspath__(self) -> bytes:
        return self._raw


class _EvilStr(str):
    pass


class _EvilDict(dict):
    pass


# =============================================================================
# 1. Static AST, Pure-Stdlib, Forbidden-Substring & Standalone Loader Tests
# =============================================================================


def test_01_append_only_ast_py39_pure_stdlib_and_zero_forbidden_locks() -> None:
    src = _STEP_PATH.read_text(encoding="utf-8")
    assert "re" not in step_mod.__dict__
    assert "import " + "re" not in src
    assert "from ivn.phi_f06_guard import" in src

    tree = ast.parse(src, filename=str(_STEP_PATH), feature_version=(3, 9))

    # Zero duplicate top-level bindings across the entire file (exempt ONLY __all__).
    seen: Dict[str, int] = {}
    dups: List[Tuple[str, int, int]] = []
    for node in tree.body:
        names: List[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.append(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.append(alias.asname or alias.name.split(".")[0])
        for name in names:
            if name in seen and name != "__all__":
                dups.append((name, seen[name], node.lineno))
            seen[name] = node.lineno
    assert dups == []

    # Pure stdlib (zero numpy / re anywhere) + X-1 zero @dataclass / dataclasses in appended block.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in ("numpy", "re")
                if node.lineno >= _APPEND_START_LINE:
                    assert top != "dataclasses"
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            assert top not in ("numpy", "re")
            if node.lineno >= _APPEND_START_LINE:
                assert top != "dataclasses"
                for alias in node.names:
                    assert "dataclass" not in alias.name and "dataclass" not in (alias.asname or "")
        elif isinstance(node, ast.ClassDef) and node.lineno >= _APPEND_START_LINE:
            for dec in node.decorator_list:
                assert "dataclass" not in ast.dump(dec)

    for expected in (
        "GbrTentingStepError",
        "gbr_tenting_diagnostics",
        "DEFAULT_GBR_TENTING_QC_PRESET",
        "GbrTentingQCPreset",
        "load_gbr_tenting_qc_preset",
        "evaluate_chairside_gbr_tenting_qc",
        "format_gbr_tenting_qc_status",
    ):
        assert expected in step_mod.__all__


def test_02_unregistered_spec_from_file_location_standalone_p1() -> None:
    dummy_name = "_unreg_216_standalone_probe"
    sys.modules.pop(dummy_name, None)
    assert dummy_name not in sys.modules

    spec = importlib.util.spec_from_file_location(dummy_name, _STEP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    assert dummy_name not in sys.modules
    spec.loader.exec_module(mod)
    assert dummy_name not in sys.modules

    preset = mod.load_gbr_tenting_qc_preset()
    assert type(preset) is mod.GbrTentingQCPreset
    with pytest.raises(AttributeError):
        preset.preset_id = "tampered"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del preset.preset_id  # type: ignore[misc]

    class _SubPreset(mod.GbrTentingQCPreset):
        pass

    with pytest.raises(mod.GbrTentingStepError, match="SUBCLASS_FORBIDDEN"):
        _SubPreset(
            1, "p", "ivn_estimated_no_bsr_formula", preset.thresholds, 8.0, 0.75, 1.75, 2.5, 2.0, preset.disclaimer_vi
        )

    preset2 = mod.load_gbr_tenting_qc_preset()
    assert preset == preset2 and hash(preset) == hash(preset2)
    assert "gbr_tenting_qc_ivn_v1" in repr(preset)

    fx = _analytic_passing_inputs()
    res = mod.evaluate_chairside_gbr_tenting_qc(
        fx["screw_specs_full"],
        fx["verts"],
        fx["faces"],
        defect_targets=fx["target_specs_full"],
        anatomical_obstacles=fx["anat_obstacles"],
    )
    assert res["status"] == "PASS" and res["passed"] is True
    text = mod.format_gbr_tenting_qc_status(res)
    assert text.splitlines()[0].startswith("PASS")


# =============================================================================
# 2. Preset Loading & Parametrized Zero-Echo Hardening (T-3)
# =============================================================================


def test_03_default_preset_loads_and_passes_f06() -> None:
    assert DEFAULT_GBR_TENTING_QC_PRESET.is_file()
    preset = load_gbr_tenting_qc_preset()
    assert preset.schema_version == 1
    assert preset.preset_id == "gbr_tenting_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.assumed_screw_total_length_mm == 8.0
    assert preset.assumed_screw_shaft_radius_mm == 0.75
    assert preset.assumed_screw_head_radius_mm == 1.75
    assert preset.assumed_target_tenting_standoff_mm == 2.5
    assert preset.assumed_required_graft_thickness_mm == 2.0
    assert preset.thresholds == GbrTentingThresholds(
        min_tenting_screws=2,
        min_intraosseous_purchase_mm=3.5,
        max_apical_overpenetration_mm=0.25,
        min_tenting_dome_height_mm=1.5,
        max_tenting_dome_height_mm=4.5,
        min_obstacle_clearance_mm=1.0,
        min_inter_screw_clearance_mm=2.0,
        max_inter_screw_span_mm=10.0,
    )
    validate_clean_identifier(
        preset.disclaimer_vi,
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )


@pytest.mark.parametrize(
    "case_kind",
    [
        "leaf_symlink",
        "parent_symlink",
        "relative_symlink",
        "directory",
        "oversized",
        "invalid_utf8",
        "bad_json",
        "nan_constant",
        "inf_constant",
        "duplicate_key",
        "neg_zero",
        "bool_as_int",
        "bool_as_float",
        "bytes_path",
        "bytes_pathlike",
        "empty_path",
        "whitespace_path",
        "int_path",
        "missing_top_key",
        "extra_top_key",
        "bad_schema_version",
        "bad_source",
        "confirmation_false",
        "shaft_gt_head",
        "standoff_ge_length",
        "max_dome_lt_min_dome",
        "disclaimer_slash",
        "disclaimer_micro",
        "disclaimer_f06_hu",
        "disclaimer_f06_d2",
        "disclaimer_f06_cort",
        "disclaimer_f06_calibrated",
        "disclaimer_phi_name",
    ],
)
def test_04_preset_loader_zero_echo_hardening(
    case_kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_data = json.loads(DEFAULT_GBR_TENTING_QC_PRESET.read_text(encoding="utf-8"))
    secret = "SECRET_MARKER_ZX987"
    target: Any

    if case_kind == "leaf_symlink":
        real_f = tmp_path / f"{secret}_real.json"
        real_f.write_text(json.dumps(base_data), encoding="utf-8")
        link_f = tmp_path / f"{secret}_link.json"
        link_f.symlink_to(real_f)
        target = link_f
    elif case_kind == "parent_symlink":
        real_dir = tmp_path / f"{secret}_dir"
        real_dir.mkdir()
        (real_dir / "p.json").write_text(json.dumps(base_data), encoding="utf-8")
        link_dir = tmp_path / f"{secret}_ldir"
        link_dir.symlink_to(real_dir)
        target = link_dir / "p.json"
    elif case_kind == "relative_symlink":
        real_f = tmp_path / f"{secret}_r.json"
        real_f.write_text(json.dumps(base_data), encoding="utf-8")
        link_f = tmp_path / f"{secret}_rel.json"
        link_f.symlink_to(real_f.name)
        monkeypatch.chdir(tmp_path)
        target = Path(link_f.name)
    elif case_kind == "directory":
        d = tmp_path / f"{secret}_subdir"
        d.mkdir()
        target = d
    elif case_kind == "oversized":
        f = tmp_path / f"{secret}_big.json"
        f.write_bytes(b" " * 65537)
        target = f
    elif case_kind == "invalid_utf8":
        f = tmp_path / f"{secret}_bin.json"
        f.write_bytes(b"\xff\xfe\xfd")
        target = f
    elif case_kind == "bad_json":
        f = tmp_path / f"{secret}_bad.json"
        f.write_text("{broken " + secret, encoding="utf-8")
        target = f
    elif case_kind in ("nan_constant", "inf_constant"):
        const_tok = "NaN" if case_kind == "nan_constant" else "Infinity"
        raw_txt = json.dumps(base_data).replace(
            '"assumed_screw_total_length_mm": 8.0',
            f'"assumed_screw_total_length_mm": {const_tok}',
            1,
        )
        assert const_tok in raw_txt
        f = tmp_path / f"{secret}_nf.json"
        f.write_text(raw_txt, encoding="utf-8")
        target = f
    elif case_kind == "duplicate_key":
        raw_txt = '{"schema_version": 1, "schema_version": 1}'
        f = tmp_path / f"{secret}_dup.json"
        f.write_text(raw_txt, encoding="utf-8")
        target = f
    elif case_kind == "neg_zero":
        raw_txt = json.dumps(base_data).replace('"max_apical_overpenetration_mm": 0.25', '"max_apical_overpenetration_mm": -0.0')
        f = tmp_path / f"{secret}_nz.json"
        f.write_text(raw_txt, encoding="utf-8")
        target = f
    elif case_kind == "bytes_path":
        target = f"/tmp/{secret}.json".encode("utf-8")
    elif case_kind == "bytes_pathlike":
        target = _BytesPathLike(f"/tmp/{secret}.json".encode("utf-8"))
    elif case_kind == "empty_path":
        target = ""
    elif case_kind == "whitespace_path":
        target = "   \t "
    elif case_kind == "int_path":
        target = 12345
    else:
        mut = deepcopy(base_data)
        if case_kind == "bool_as_int":
            mut["parameters"]["min_tenting_screws"] = True
        elif case_kind == "bool_as_float":
            mut["assumptions"]["assumed_screw_total_length_mm"] = True
        elif case_kind == "missing_top_key":
            del mut["disclaimer_vi"]
        elif case_kind == "extra_top_key":
            mut[secret] = 1
        elif case_kind == "bad_schema_version":
            mut["schema_version"] = 2
        elif case_kind == "bad_source":
            mut["preset_source"] = secret
        elif case_kind == "confirmation_false":
            mut["requires_doctor_confirmation"] = False
        elif case_kind == "shaft_gt_head":
            mut["assumptions"]["assumed_screw_shaft_radius_mm"] = 2.0
            mut["assumptions"]["assumed_screw_head_radius_mm"] = 1.5
        elif case_kind == "standoff_ge_length":
            mut["assumptions"]["assumed_target_tenting_standoff_mm"] = 8.0
        elif case_kind == "max_dome_lt_min_dome":
            mut["parameters"]["min_tenting_dome_height_mm"] = 5.0
            mut["parameters"]["max_tenting_dome_height_mm"] = 2.0
        elif case_kind == "disclaimer_slash":
            mut["disclaimer_vi"] = f"ESTIMATED {secret} A/B"
        elif case_kind == "disclaimer_micro":
            mut["disclaimer_vi"] = f"ESTIMATED {secret} 10 \u00b5m"
        elif case_kind == "disclaimer_f06_hu":
            mut["disclaimer_vi"] = f"ESTIMATED {secret} 600 HU"
        elif case_kind == "disclaimer_f06_d2":
            mut["disclaimer_vi"] = f"ESTIMATED {secret} bone D2"
        elif case_kind == "disclaimer_f06_cort":
            mut["disclaimer_vi"] = f"ESTIMATED {secret} cortical"
        elif case_kind == "disclaimer_f06_calibrated":
            mut["disclaimer_vi"] = f"ESTIMATED {secret} calibrated"
        elif case_kind == "disclaimer_phi_name":
            mut["disclaimer_vi"] = f"ESTIMATED {secret} Nguyen Van An"
        f = tmp_path / f"{secret}_mut.json"
        f.write_text(json.dumps(mut, ensure_ascii=False), encoding="utf-8")
        target = f

    with pytest.raises(GbrTentingStepError) as exc_info:
        load_gbr_tenting_qc_preset(target)
    assert exc_info.value.__cause__ is None
    assert secret not in str(exc_info.value)


# =============================================================================
# 3. Rule-5 Downgrade Matrix & FAIL Preservation
# =============================================================================


def test_05_rule5_engine_pass_defaults_downgrade_to_unknown() -> None:
    fx = _analytic_passing_inputs()
    res = evaluate_chairside_gbr_tenting_qc(
        fx["screw_dicts_partial"],
        fx["verts"],
        fx["faces"],
    )
    assert res["upstream_status"] == "PASS"
    assert res["status"] == "UNKNOWN"
    assert res["effective_status"] == "UNKNOWN"
    assert res["passed"] is False
    assert res["adapter_reasons"] == (
        "SCREW_CATALOG_DIMENSIONS_ASSUMED",
        "DEFECT_TARGETS_UNSPECIFIED",
        "ANATOMICAL_OBSTACLES_UNSPECIFIED",
    )
    assert res["failure_reasons"] == res["adapter_reasons"]
    assert res["screw_metrics_assumed"] is True
    assert res["defect_margin_assumed"] is True
    assert res["obstacle_clearance_assumed"] is True

    lines = _assert_lines_f06_clean(format_gbr_tenting_qc_status(res))
    assert lines[0].startswith("UNKNOWN (SCREW_CATALOG_DIMENSIONS_ASSUMED")
    assert "(giả định)" in lines[1] and "chưa đo" in lines[1]
    assert "không thể đạt PASS" in lines[2]


def test_06_rule5_partial_inputs_clear_one_by_one_to_pass() -> None:
    fx = _analytic_passing_inputs()

    # Step 1: Full screws + partial target dict (missing required_graft_thickness_mm) + no obstacles.
    r1 = evaluate_chairside_gbr_tenting_qc(
        fx["screw_specs_full"],
        fx["verts"],
        fx["faces"],
        defect_targets=fx["target_dict_partial"],
    )
    assert r1["status"] == "UNKNOWN" and r1["passed"] is False
    assert r1["adapter_reasons"] == ("DEFECT_GRAFT_THICKNESS_ASSUMED", "ANATOMICAL_OBSTACLES_UNSPECIFIED")
    assert r1["screw_metrics_assumed"] is False
    assert r1["defect_margin_assumed"] is True
    assert r1["obstacle_clearance_assumed"] is True
    lines1 = _assert_lines_f06_clean(format_gbr_tenting_qc_status(r1))
    assert "giả định" in lines1[1]

    # Step 2: Add planned_implants only — still missing non-implant anatomical obstacles!
    r2 = evaluate_chairside_gbr_tenting_qc(
        fx["screw_specs_full"],
        fx["verts"],
        fx["faces"],
        defect_targets=fx["target_specs_full"],
        planned_implants=[fx["planned_implant"]],
    )
    assert r2["status"] == "UNKNOWN" and r2["passed"] is False
    assert r2["adapter_reasons"] == ("ANATOMICAL_OBSTACLES_UNSPECIFIED",)
    assert r2["defect_margin_assumed"] is False
    assert r2["obstacle_clearance_assumed"] is True
    lines2 = _assert_lines_f06_clean(format_gbr_tenting_qc_status(r2))
    assert "chỉ implant dự kiến, giả định" in lines2[1]

    # Step 3: Supply non-implant anatomical obstacle -> reaches honest ESTIMATED PASS!
    r3 = evaluate_chairside_gbr_tenting_qc(
        fx["screw_specs_full"],
        fx["verts"],
        fx["faces"],
        defect_targets=fx["target_specs_full"],
        planned_implants=[fx["planned_implant"]],
        anatomical_obstacles=fx["anat_obstacles"],
    )
    assert r3["status"] == "PASS" and r3["effective_status"] == "PASS" and r3["passed"] is True
    assert r3["adapter_reasons"] == () and r3["failure_reasons"] == ()
    assert r3["evidence_tier"] == "ESTIMATED"
    assert r3["review_mode"] == "draft_ai"
    assert r3["requires_doctor_confirmation"] is True
    assert r3["screw_metrics_assumed"] is False
    assert r3["defect_margin_assumed"] is False
    assert r3["obstacle_clearance_assumed"] is False
    lines3 = _assert_lines_f06_clean(format_gbr_tenting_qc_status(r3))
    assert lines3[0].startswith("PASS")


def test_07_rule5_engine_fail_preserved_with_assumed_line3_disclosure() -> None:
    fx = _analytic_passing_inputs()
    # Over-long screw (10.0 mm across 6.0 mm box + 2.5 mm standoff => 1.5 mm apical overpenetration).
    screws_fail = [
        {
            "screw_id": "TS-1",
            "head_center_lps": (-3.5, 2.5, 0.0),
            "axis_head_to_tip_lps": (0.0, -1.0, 0.0),
            "total_length_mm": 10.0,
        },
        {
            "screw_id": "TS-2",
            "head_center_lps": (3.5, 2.5, 0.0),
            "axis_head_to_tip_lps": (0.0, -1.0, 0.0),
        },
    ]
    res = evaluate_chairside_gbr_tenting_qc(screws_fail, fx["verts"], fx["faces"])
    assert res["upstream_status"] == "FAIL"
    assert res["status"] == "FAIL" and res["effective_status"] == "FAIL" and res["passed"] is False
    assert "APICAL_CORTEX_OVERPENETRATION" in res["upstream_reasons"]
    assert res["failure_reasons"] == tuple(dict.fromkeys(res["upstream_reasons"] + res["adapter_reasons"]))

    text = format_gbr_tenting_qc_status(res)
    lines = _assert_lines_f06_clean(text)
    assert lines[0].startswith("FAIL (")
    assert "APICAL_TIP_OVERPENETRATION" in lines[0]
    assert "APICAL_CORTEX_OVERPENETRATION" not in text
    assert "FAIL tính trên giá trị giả định" in lines[2]


# =============================================================================
# 4. X-2 Display Map Across All 9 Upstream Reasons & Formatter Tamper Guards
# =============================================================================


def test_08_x2_all_upstream_reasons_display_fail_and_f06_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _analytic_passing_inputs()
    base_pass = evaluate_chairside_gbr_tenting_qc(
        fx["screw_specs_full"],
        fx["verts"],
        fx["faces"],
        defect_targets=fx["target_specs_full"],
        anatomical_obstacles=fx["anat_obstacles"],
    )

    for reason in GBR_TENTING_FAILURE_REASONS:
        b = deepcopy(base_pass)
        b["status"] = "FAIL"
        b["effective_status"] = "FAIL"
        b["upstream_status"] = "FAIL"
        b["passed"] = False
        b["upstream_reasons"] = (reason,)
        b["adapter_reasons"] = ()
        b["failure_reasons"] = (reason,)
        b["diagnostics"]["status"] = "FAIL"
        b["diagnostics"]["passed"] = False
        b["diagnostics"]["failure_reasons"] = [reason]
        if reason == "MESH_TOPOLOGY_INVALID":
            b["diagnostics"]["mesh_topology_valid"] = False
            b["diagnostics"]["metrics"] = {k: None for k in b["diagnostics"]["metrics"]}

        formatted = format_gbr_tenting_qc_status(b)
        lines = _assert_lines_f06_clean(formatted)
        assert lines[0].startswith("FAIL"), f"Expected FAIL line1 for {reason}, got: {lines[0]}"
        if reason == "APICAL_CORTEX_OVERPENETRATION":
            assert "APICAL_TIP_OVERPENETRATION" in lines[0]
            assert "APICAL_CORTEX_OVERPENETRATION" not in formatted
            assert b["failure_reasons"] == ("APICAL_CORTEX_OVERPENETRATION",)
        else:
            assert reason in lines[0]

    # X-2 fallback: if a verified FAIL bundle ever trips the display F06 check, emit static FAIL, NEVER UNKNOWN!
    b_fail = deepcopy(base_pass)
    b_fail["status"] = "FAIL"
    b_fail["effective_status"] = "FAIL"
    b_fail["upstream_status"] = "FAIL"
    b_fail["passed"] = False
    b_fail["upstream_reasons"] = ("INSUFFICIENT_SCREW_PURCHASE",)
    b_fail["failure_reasons"] = ("INSUFFICIENT_SCREW_PURCHASE",)
    b_fail["diagnostics"]["status"] = "FAIL"
    b_fail["diagnostics"]["passed"] = False
    b_fail["diagnostics"]["failure_reasons"] = ["INSUFFICIENT_SCREW_PURCHASE"]

    real_clean_id = step_mod._VALIDATE_CLEAN_ID

    def _trip_status_line(val: object, **kwargs: Any) -> str:
        if kwargs.get("field_name") == "status_line":
            raise guard_mod.PhiF06GuardError("forced_display_f06_trip")
        return real_clean_id(val, **kwargs)

    monkeypatch.setattr(step_mod, "_VALIDATE_CLEAN_ID", _trip_status_line)
    fallback = format_gbr_tenting_qc_status(b_fail)
    assert fallback.startswith("FAIL")
    assert "QC_UNAVAILABLE" not in fallback


@pytest.mark.parametrize(
    "tamper_kind",
    [
        "none_bundle",
        "error_code",
        "non_mapping",
        "forged_pass_with_assumed",
        "forged_pass_on_fail_diag",
        "forged_targets_flag_with_zero_targets",
        "forged_anat_flag_without_anat",
        "forged_screw_metrics_assumed",
        "forged_defect_margin_assumed",
        "forged_obs_clearance_assumed",
        "nan_metric",
        "unknown_reason",
        "phi_disclaimer",
        "slash_disclaimer",
    ],
)
def test_09_formatter_tamper_resistance(tamper_kind: str) -> None:
    fx = _analytic_passing_inputs()
    if tamper_kind == "none_bundle":
        assert format_gbr_tenting_qc_status(None) == step_mod._a216_UNKNOWN_QC_STATUS
        return
    if tamper_kind == "non_mapping":
        assert format_gbr_tenting_qc_status("not_a_bundle") == step_mod._a216_UNKNOWN_QC_STATUS  # type: ignore[arg-type]
        return

    base = evaluate_chairside_gbr_tenting_qc(
        fx["screw_dicts_partial"],
        fx["verts"],
        fx["faces"],
        planned_implants=[fx["planned_implant"]],
    )
    if tamper_kind == "error_code":
        assert format_gbr_tenting_qc_status(base, error_code="ERR") == step_mod._a216_UNKNOWN_QC_STATUS
        return

    b = deepcopy(base)
    if tamper_kind == "forged_pass_with_assumed":
        b["status"] = "PASS"
        b["effective_status"] = "PASS"
        b["passed"] = True
        b["failure_reasons"] = ()
        b["adapter_reasons"] = ()
    elif tamper_kind == "forged_pass_on_fail_diag":
        b["diagnostics"]["status"] = "FAIL"
        b["diagnostics"]["passed"] = False
        b["diagnostics"]["failure_reasons"] = ["INSUFFICIENT_SCREW_PURCHASE"]
    elif tamper_kind == "forged_targets_flag_with_zero_targets":
        b["defect_targets_unspecified"] = False
    elif tamper_kind == "forged_anat_flag_without_anat":
        b["anatomical_obstacles_unspecified"] = False
        b["obstacle_clearance_assumed"] = b["screw_catalog_dimensions_assumed"]
    elif tamper_kind == "forged_screw_metrics_assumed":
        b["screw_metrics_assumed"] = False
    elif tamper_kind == "forged_defect_margin_assumed":
        b["defect_margin_assumed"] = False
    elif tamper_kind == "forged_obs_clearance_assumed":
        b["obstacle_clearance_assumed"] = False
    elif tamper_kind == "nan_metric":
        b["diagnostics"]["metrics"]["min_intraosseous_purchase_mm"] = float("nan")
    elif tamper_kind == "unknown_reason":
        b["diagnostics"]["failure_reasons"] = ["MADE_UP_REASON"]
    elif tamper_kind == "phi_disclaimer":
        b["disclaimer_vi"] = "ESTIMATED Nguyen Van An"
    elif tamper_kind == "slash_disclaimer":
        b["disclaimer_vi"] = "ESTIMATED A/B"

    assert format_gbr_tenting_qc_status(b) == step_mod._a216_UNKNOWN_QC_STATUS


def test_10_formatter_never_leaks_bone_mesh_sha256_and_passes_f06() -> None:
    fx = _analytic_passing_inputs()
    res = evaluate_chairside_gbr_tenting_qc(
        fx["screw_specs_full"],
        fx["verts"],
        fx["faces"],
        defect_targets=fx["target_specs_full"],
        anatomical_obstacles=fx["anat_obstacles"],
    )
    sha = res["diagnostics"]["bone_mesh_sha256"]
    assert len(sha) == 64
    formatted = format_gbr_tenting_qc_status(res)
    _assert_lines_f06_clean(formatted)
    assert sha not in formatted and sha[:16] not in formatted


# =============================================================================
# 5. Anti-Forgery Coercion, Planned Implants (216-2), SE(3), X-3 & Governance
# =============================================================================


def test_11_strict_anti_forgery_screws_targets_and_obstacles() -> None:
    fx = _analytic_passing_inputs()

    # Duck-typed screw object MUST be rejected (Opus 213-1).
    duck_screw = SimpleNamespace(
        screw_id="TS-DUCK",
        head_center_lps=(-3.5, 2.5, 0.0),
        axis_head_to_tip_lps=(0.0, -1.0, 0.0),
        total_length_mm=8.0,
        shaft_radius_mm=0.75,
        head_radius_mm=1.75,
        target_tenting_standoff_mm=2.5,
    )
    with pytest.raises(GbrTentingStepError, match="EXPECTED_TENTING_SCREW_SPEC_OR_PLAIN_DICT"):
        evaluate_chairside_gbr_tenting_qc([duck_screw], fx["verts"], fx["faces"])

    # EvilDict, extra key, missing key, explicit None dim, bool dim -> rejected.
    bad_screw_dicts: List[Any] = [
        _EvilDict(fx["screw_dicts_partial"][0]),
        {**fx["screw_dicts_partial"][0], "extra_key": 1.0},
        {"screw_id": "TS-1", "head_center_lps": (-3.5, 2.5, 0.0)},
        {**fx["screw_dicts_partial"][0], "total_length_mm": None},
        {**fx["screw_dicts_partial"][0], "total_length_mm": True},
    ]
    for bad in bad_screw_dicts:
        with pytest.raises(GbrTentingStepError) as exc_info:
            evaluate_chairside_gbr_tenting_qc([bad], fx["verts"], fx["faces"])
        assert exc_info.value.__cause__ is None

    # Duck-typed defect target & non-exact obstacle rejected.
    duck_target = SimpleNamespace(target_id="D1", defect_point_lps=(0.0, 0.0, 0.0), required_graft_thickness_mm=2.0)
    with pytest.raises(GbrTentingStepError, match="EXPECTED_DEFECT_TARGET_SPEC_OR_PLAIN_DICT"):
        evaluate_chairside_gbr_tenting_qc(fx["screw_specs_full"], fx["verts"], fx["faces"], defect_targets=[duck_target])

    duck_obs = SimpleNamespace(
        obstacle_id="R1", obstacle_kind="tooth_root", points_lps=((8.5, -3.0, 3.0), (8.5, -3.0, -5.0)), safety_radius_mm=1.0
    )
    with pytest.raises(GbrTentingStepError, match="EXPECTED_GBR_OBSTACLE_POLYLINE_SPEC"):
        evaluate_chairside_gbr_tenting_qc(
            fx["screw_specs_full"], fx["verts"], fx["faces"], anatomical_obstacles=[duck_obs]
        )

    # NFC/NFD duplicate screw IDs rejected.
    nfc = unicodedata.normalize("NFC", "Vít-1")
    nfd = unicodedata.normalize("NFD", "Vít-1")
    dup_screws = [
        {**fx["screw_dicts_partial"][0], "screw_id": nfc},
        {**fx["screw_dicts_partial"][1], "screw_id": nfd},
    ]
    with pytest.raises(GbrTentingStepError, match="DUPLICATE_UNICODE_IDENTIFIER"):
        evaluate_chairside_gbr_tenting_qc(dup_screws, fx["verts"], fx["faces"])


def test_12_planned_implants_axis_no_negation_ids_and_uniqueness() -> None:
    fx = _analytic_passing_inputs()

    # Duck-typed pose with numpy float64 arrays/scalars (pure stdlib adapter duck-typing!).
    # Platform at (0, -3, 2), axis (0, 0, -1) -> segment runs from z=2 to z=-6 (platform -> apex).
    np_pose = SimpleNamespace(
        platform_lps=np.array([0.0, -3.0, 2.0], dtype=np.float64),
        axis_lps=np.array([0.0, 0.0, -2.0], dtype=np.float64),  # unnormalized -> normalized without negation
        diameter_mm=np.float64(4.0),
        length_mm=np.float64(8.0),
    )

    # 1. Screw passing through z = -2 (on the apical side platform + 4*axis) collides -> FAIL!
    screw_hit = [
        TentingScrewSpec("TS-1", (0.0, 2.5, -2.0), (0.0, -1.0, 0.0), 8.0, 0.75, 1.75, 2.5),
        TentingScrewSpec("TS-2", (4.5, 2.5, -2.0), (0.0, -1.0, 0.0), 8.0, 0.75, 1.75, 2.5),
    ]
    res_hit = evaluate_chairside_gbr_tenting_qc(
        screw_hit,
        fx["verts"],
        fx["faces"],
        defect_targets=fx["target_specs_full"],
        planned_implants=[np_pose],
        anatomical_obstacles=fx["anat_obstacles"],
    )
    assert res_hit["status"] == "FAIL"
    assert "OBSTACLE_CLEARANCE_VIOLATION" in res_hit["upstream_reasons"]
    imp_obs = res_hit["qc"].obstacles[0]
    assert imp_obs.obstacle_id == "IMPLANT-1"
    assert imp_obs.obstacle_kind == "planned_implant"
    assert imp_obs.safety_radius_mm == pytest.approx(2.0, abs=1e-12)
    assert imp_obs.points_lps == ((0.0, -3.0, 2.0), (0.0, -3.0, -6.0))

    # 2. Same pose shifted so implant lies below z=-3 (z=-3 to z=-11); screws at z=+2 (coronal side)
    #    would collide ONLY if axis were mistakenly negated! They must PASS cleanly.
    low_pose = EditPose((0.0, -3.0, -3.0), (0.0, 0.0, -1.0), 3.6, 8.0)
    screw_clear = [
        TentingScrewSpec("TS-1", (-3.5, 2.5, 2.0), (0.0, -1.0, 0.0), 8.0, 0.75, 1.75, 2.5),
        TentingScrewSpec("TS-2", (3.5, 2.5, 2.0), (0.0, -1.0, 0.0), 8.0, 0.75, 1.75, 2.5),
    ]
    target_z2 = [DefectCoverageTargetSpec("DEH-Z2", (0.0, 0.0, 2.0), 2.0)]
    res_clear = evaluate_chairside_gbr_tenting_qc(
        screw_clear,
        fx["verts"],
        fx["faces"],
        defect_targets=target_z2,
        planned_implants=[(46, low_pose)],
        anatomical_obstacles=fx["anat_obstacles"],
    )
    assert res_clear["status"] == "PASS"
    assert res_clear["qc"].obstacles[0].obstacle_id == "IMPLANT-FDI-46"

    # 3. Unclean raw_id rejected with static zero-echo error (216-2).
    for bad_id in ("Nguyen Van An", "HU_500", _EvilStr("IMP-1"), 99, True):
        with pytest.raises(GbrTentingStepError, match="INVALID_IMPLANT_ID") as exc_info:
            evaluate_chairside_gbr_tenting_qc(
                fx["screw_specs_full"],
                fx["verts"],
                fx["faces"],
                planned_implants=[(bad_id, low_pose)],
            )
        assert exc_info.value.__cause__ is None
        assert "Nguyen" not in str(exc_info.value) and "HU_500" not in str(exc_info.value)

    # 4. Duplicate ID between planned_implants and anatomical_obstacles rejected via _check_unique_unicode.
    colliding_anat = [
        GbrObstaclePolylineSpec(
            obstacle_id="IMPLANT-1",
            obstacle_kind="tooth_root",
            points_lps=((8.5, -3.0, 3.0), (8.5, -3.0, -5.0)),
            safety_radius_mm=1.0,
        )
    ]
    with pytest.raises(GbrTentingStepError, match="DUPLICATE_UNICODE_IDENTIFIER"):
        evaluate_chairside_gbr_tenting_qc(
            fx["screw_specs_full"],
            fx["verts"],
            fx["faces"],
            planned_implants=[low_pose],
            anatomical_obstacles=colliding_anat,
        )


def test_13_se3_1000mm_invariance() -> None:
    fx = _analytic_passing_inputs()
    rot, trans = _random_se3(2160, t_norm=1000.0)

    def _xform_pt(p: Tuple[float, float, float]) -> Tuple[float, float, float]:
        q = rot @ np.asarray(p, dtype=np.float64) + trans
        return (float(q[0]), float(q[1]), float(q[2]))

    def _xform_vec(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
        q = rot @ np.asarray(v, dtype=np.float64)
        return (float(q[0]), float(q[1]), float(q[2]))

    r0 = evaluate_chairside_gbr_tenting_qc(
        fx["screw_specs_full"],
        fx["verts"],
        fx["faces"],
        defect_targets=fx["target_specs_full"],
        planned_implants=[fx["planned_implant"]],
        anatomical_obstacles=fx["anat_obstacles"],
    )
    screws_t = [
        TentingScrewSpec(
            s.screw_id,
            _xform_pt(s.head_center_lps),
            _xform_vec(s.axis_head_to_tip_lps),
            s.total_length_mm,
            s.shaft_radius_mm,
            s.head_radius_mm,
            s.target_tenting_standoff_mm,
        )
        for s in fx["screw_specs_full"]
    ]
    targets_t = [
        DefectCoverageTargetSpec(t.target_id, _xform_pt(t.defect_point_lps), t.required_graft_thickness_mm)
        for t in fx["target_specs_full"]
    ]
    imp_t = EditPose(
        _xform_pt(fx["planned_implant"].platform_lps),
        _xform_vec(fx["planned_implant"].axis_lps),
        fx["planned_implant"].diameter_mm,
        fx["planned_implant"].length_mm,
    )
    anat_t = [
        GbrObstaclePolylineSpec(
            o.obstacle_id,
            o.obstacle_kind,
            tuple(_xform_pt(p) for p in o.points_lps),
            o.safety_radius_mm,
        )
        for o in fx["anat_obstacles"]
    ]
    r1 = evaluate_chairside_gbr_tenting_qc(
        screws_t,
        fx["verts"] @ rot.T + trans,
        fx["faces"],
        defect_targets=targets_t,
        planned_implants=[imp_t],
        anatomical_obstacles=anat_t,
    )
    assert r1["status"] == r0["status"] == "PASS"
    assert r1["failure_reasons"] == r0["failure_reasons"] == ()
    for k, v0 in r0["diagnostics"]["metrics"].items():
        v1 = r1["diagnostics"]["metrics"][k]
        assert (v0 is None) == (v1 is None)
        if v0 is not None:
            assert abs(v1 - v0) < 1e-11, f"SE(3) drift on {k}: {v0} vs {v1}"


def test_14_x3_exception_wrapping_zero_echo() -> None:
    fx = _analytic_passing_inputs()

    class _ExplodingPose:
        @property
        def platform_lps(self) -> Any:
            raise RuntimeError("SECRET_INTERNAL_BOOM")

        @property
        def axis_lps(self) -> Any:
            return (0.0, 0.0, -1.0)

        diameter_mm = 3.5
        length_mm = 10.0

    with pytest.raises(GbrTentingStepError, match="INVALID_IMPLANT_POSE") as exc_info:
        evaluate_chairside_gbr_tenting_qc(
            fx["screw_specs_full"],
            fx["verts"],
            fx["faces"],
            planned_implants=[_ExplodingPose()],
        )
    assert exc_info.value.__cause__ is None
    assert "SECRET_INTERNAL_BOOM" not in str(exc_info.value)

    # Missing attribute -> AttributeError wrapped cleanly.
    with pytest.raises(GbrTentingStepError, match="INVALID_IMPLANT_POSE") as exc_attr:
        evaluate_chairside_gbr_tenting_qc(
            fx["screw_specs_full"],
            fx["verts"],
            fx["faces"],
            planned_implants=[SimpleNamespace(platform_lps=(0.0, 0.0, 0.0))],
        )
    assert exc_attr.value.__cause__ is None

    # Invalid mesh -> wrapped cleanly with static code.
    with pytest.raises(GbrTentingStepError, match="EVALUATION_FAILED") as exc_mesh:
        evaluate_chairside_gbr_tenting_qc(fx["screw_specs_full"], None, None)
    assert exc_mesh.value.__cause__ is None


def test_15_review_graph_immutability_and_monkeypatch_immunity(monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _analytic_passing_inputs()
    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("gbr_plan_1", "plan", depends_on=["cbct_vol"]))
    before_log = list(rg.log)
    before_a = {k: (v.version, v.state) for k, v in rg.a.items()}

    res = evaluate_chairside_gbr_tenting_qc(
        fx["screw_specs_full"],
        fx["verts"],
        fx["faces"],
        defect_targets=fx["target_specs_full"],
        anatomical_obstacles=fx["anat_obstacles"],
        review_graph=rg,
    )
    assert res["status"] == "PASS"
    assert res["diagnostics"]["review_graph_attached"] is True
    assert res["diagnostics"]["review_graph_mutated"] is False
    assert list(rg.log) == before_log
    assert {k: (v.version, v.state) for k, v in rg.a.items()} == before_a

    # Subclassed ReviewGraph rejected.
    class _FakeRG(ReviewGraph):
        pass

    with pytest.raises(GbrTentingStepError, match="INVALID_REVIEW_GRAPH_TYPE"):
        evaluate_chairside_gbr_tenting_qc(
            fx["screw_specs_full"],
            fx["verts"],
            fx["faces"],
            review_graph=_FakeRG(),
        )

    # Post-import monkeypatching of json.loads, phi_f06_guard.validate_clean_identifier,
    # and GbrTentingQC.validate cannot break loader or diagnostics verification.
    monkeypatch.setattr(json, "loads", lambda *a, **kw: {"forged": True})
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda val, **kw: str(val))
    monkeypatch.setattr(GbrTentingQC, "validate", lambda self: {})

    preset = load_gbr_tenting_qc_preset()
    assert preset.preset_id == "gbr_tenting_qc_ivn_v1"
    with pytest.raises(GbrTentingStepError, match="INVALID_CASE_TAG"):
        evaluate_chairside_gbr_tenting_qc(
            fx["screw_specs_full"],
            fx["verts"],
            fx["faces"],
            case_tag="Nguyen Van An",
        )
    # Forged PASS QC still caught by independent re-verification inside gbr_tenting_diagnostics!
    qc_real = res["qc"]
    object.__setattr__(qc_real, "status", "FAIL")
    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(qc_real, bone_vertices_lps=fx["verts"], bone_faces=fx["faces"])


# =============================================================================
# 6. Real Anonymized BlueSky Demo Bundles (real_lower & real_upper) — 216-1
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_16_real_lower_and_real_upper_unknown_fail_and_pass(
    case_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in sandbox environment")

    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_root))
    from ImplantVNLib.logic.real_sample import RealSampleError, get_real_bundle

    try:
        bundle = get_real_bundle(case_key)
    except (RealSampleError, OSError) as exc:
        pytest.skip(f"get_real_bundle({case_key}) unavailable in current environment: {exc}")

    v_bone, f_bone, surf_orig, t_hat, b_hat, ridge_w, planned_pose, anat_obstacles = _build_real_ridge_roi(
        bundle, case_key
    )
    standoff_mm = 2.50
    purchase_mm = min(4.50, ridge_w - 1.20)
    total_len = standoff_mm + purchase_mm
    inward_ax = tuple(float(-c) for c in b_hat)
    h1 = tuple(float(c) for c in (surf_orig - 3.6 * t_hat + standoff_mm * b_hat))
    h2 = tuple(float(c) for c in (surf_orig + 3.6 * t_hat + standoff_mm * b_hat))
    deh_pt = tuple(float(c) for c in surf_orig)

    # Path A: Honest UNKNOWN when screw dims, defect targets, or anatomical obstacles omitted.
    partial_screws = [
        {"screw_id": f"TS_{case_key}_1", "head_center_lps": h1, "axis_head_to_tip_lps": inward_ax, "total_length_mm": total_len},
        {"screw_id": f"TS_{case_key}_2", "head_center_lps": h2, "axis_head_to_tip_lps": inward_ax, "total_length_mm": total_len},
    ]
    res_unk = evaluate_chairside_gbr_tenting_qc(partial_screws, v_bone, f_bone, case_tag=f"GBR_{case_key}_UNK")
    assert res_unk["upstream_status"] == "PASS"
    assert res_unk["status"] == "UNKNOWN" and res_unk["passed"] is False
    assert res_unk["adapter_reasons"] == (
        "SCREW_CATALOG_DIMENSIONS_ASSUMED",
        "DEFECT_TARGETS_UNSPECIFIED",
        "ANATOMICAL_OBSTACLES_UNSPECIFIED",
    )
    unk_lines = _assert_lines_f06_clean(format_gbr_tenting_qc_status(res_unk))
    assert unk_lines[0].startswith("UNKNOWN (")

    # Path B (Opus 216-1): Over-long bicortical screw perforating lingual/palatal cortex by +1.50 mm -> FAIL!
    over_len = standoff_mm + ridge_w + 1.50
    screws_over_partial = [
        {"screw_id": f"TS_{case_key}_1", "head_center_lps": h1, "axis_head_to_tip_lps": inward_ax, "total_length_mm": total_len},
        {"screw_id": f"TS_{case_key}_2", "head_center_lps": h2, "axis_head_to_tip_lps": inward_ax, "total_length_mm": over_len},
    ]
    res_fail = evaluate_chairside_gbr_tenting_qc(screws_over_partial, v_bone, f_bone, case_tag=f"GBR_{case_key}_FAIL")
    assert res_fail["status"] == "FAIL" and res_fail["effective_status"] == "FAIL" and res_fail["passed"] is False
    assert "APICAL_CORTEX_OVERPENETRATION" in res_fail["failure_reasons"]
    assert "APICAL_CORTEX_OVERPENETRATION" in res_fail["upstream_reasons"]
    assert res_fail["diagnostics"]["metrics"]["max_apical_overpenetration_mm"] == pytest.approx(1.50, abs=1e-9)

    fail_text = format_gbr_tenting_qc_status(res_fail)
    fail_lines = _assert_lines_f06_clean(fail_text)
    assert fail_lines[0].startswith("FAIL")
    assert "APICAL_TIP_OVERPENETRATION" in fail_lines[0]
    assert "APICAL_CORTEX_OVERPENETRATION" not in fail_text
    assert "FAIL tính trên giá trị giả định" in fail_lines[2]

    # Path C: Complete explicit specs + defect target + planned implant + real anatomical obstacles -> PASS!
    full_screws = [
        TentingScrewSpec(f"TS_{case_key}_1", h1, inward_ax, total_len, 0.70, 1.50, standoff_mm),
        TentingScrewSpec(f"TS_{case_key}_2", h2, inward_ax, total_len, 0.70, 1.50, standoff_mm),
    ]
    full_targets = [DefectCoverageTargetSpec(f"DEH_{case_key}", deh_pt, 2.00)]
    res_pass = evaluate_chairside_gbr_tenting_qc(
        full_screws,
        v_bone,
        f_bone,
        defect_targets=full_targets,
        planned_implants=[planned_pose],
        anatomical_obstacles=anat_obstacles,
        case_tag=f"GBR_{case_key}_PASS",
    )
    assert res_pass["status"] == "PASS" and res_pass["passed"] is True
    assert res_pass["failure_reasons"] == () and res_pass["adapter_reasons"] == ()
    assert res_pass["evidence_tier"] == "ESTIMATED"
    assert res_pass["review_mode"] == "draft_ai"
    assert res_pass["requires_doctor_confirmation"] is True
    pass_text = format_gbr_tenting_qc_status(res_pass)
    pass_lines = _assert_lines_f06_clean(pass_text)
    assert pass_lines[0].startswith("PASS")
    assert res_pass["diagnostics"]["bone_mesh_sha256"] not in pass_text

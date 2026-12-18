"""Wave 27 Slice 1 (#214 ADAPTER-ASC-EMERGENCE-QC): Hardened chairside adapter tests.

Covers:
- Append-only AST / Py3.9 / zero-numpy / zero-re / zero-@dataclass / zero-dup / zero-banned-words
- Unregistered ``importlib.util.spec_from_file_location`` standalone loading (Opus X-1)
- Zero-echo preset loader hardening (symlinks, size, UTF-8, NaN/Inf, dup keys, -0.0, bools, F06)
- Rule-5 downgrade matrix, Opus 214-1 (no pose.fdi/site_id), Opus 214-2 (ESTHETIC_ZONE_UNCONFIRMED),
  Opus 214-3 (axis negation + canine approximation), Opus X-2 (closed display map + FAIL fallback),
  Opus X-3 (exception wrapping, never catching MemoryError), Opus X-4 (no fabricated metrics)
- SE(3) 1000 mm invariance, ReviewGraph immutability, monkeypatch immunity, and real demo bundles
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG_DIR = REPO_ROOT / "slicer" / "ImplantVN"
STEP_FILE = SLICER_PKG_DIR / "ImplantVNLib" / "logic" / "asc_emergence_step.py"
PRESET_FILE = REPO_ROOT / "config" / "presets" / "asc_emergence_qc_ivn.json"

for _p in (str(REPO_ROOT), str(SLICER_PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.asc_emergence_qc import (  # noqa: E402
    ASC_FAILURE_REASONS_ORDER,
    AscEmergenceQC,
)
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
import ImplantVNLib.logic.asc_emergence_step as asc_step  # noqa: E402
from ImplantVNLib.logic.asc_emergence_step import (  # noqa: E402
    AscEmergenceQCPreset,
    AscEmergenceStepError,
    DEFAULT_ASC_EMERGENCE_QC_PRESET,
    asc_emergence_diagnostics,
    evaluate_chairside_asc_emergence_qc,
    format_asc_emergence_qc_status,
    load_asc_emergence_qc_preset,
)
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_closed_box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented 2-manifold box mesh in CBCT_LPS (mm)."""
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
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _default_pass_crown() -> Tuple[np.ndarray, np.ndarray]:
    """Box crown where coronal +Z straight channel from (0,0,0) passes all preset thresholds."""
    return _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0)


def _default_lower_pose(
    platform_lps: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis_lps: Tuple[float, float, float] = (0.0, 0.0, -1.0),
) -> EditPose:
    """Lower-arch EditPose: axis_lps points platform -> apex (-Z), so coronal is +Z."""
    return EditPose(
        platform_lps=platform_lps,
        axis_lps=axis_lps,
        diameter_mm=4.1,
        length_mm=10.0,
    )


def _snapshot_review_graph(g: ReviewGraph) -> Tuple[Any, ...]:
    state = object.__getattribute__(g, "__dict__")
    arts = {
        aid: dict(object.__getattribute__(art, "__dict__"))
        for aid, art in state["a"].items()
    }
    return (
        arts,
        dict(state["_artifact_specs"]),
        copy.deepcopy(state["_events"]),
        copy.deepcopy(list(state["_log_entries"])),
        dict(state["_chain_bindings"]),
        set(state["_retired_decision_seals"]),
        dict(state["_version_bump_ns"]),
        state["_graph_nonce"],
    )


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
    return lines


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] *= -1.0
    return Q


class _BytesPathLike:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __fspath__(self) -> bytes:
        return self._payload


class _RaisingPathLike:
    def __fspath__(self) -> str:
        raise RuntimeError("SECRET_PATHLIKE_LEAK_999")


# ---------------------------------------------------------------------------
# 1. Append-only, AST, Py3.9, pure-stdlib, zero-@dataclass, zero-dup, banned words
# ---------------------------------------------------------------------------


def test_01_append_only_ast_py39_pure_stdlib_no_dataclass_no_dups_no_banned_words() -> None:
    src = STEP_FILE.read_text(encoding="utf-8")
    preset_src = PRESET_FILE.read_text(encoding="utf-8")

    # Python 3.9 AST clean
    tree = ast.parse(src, filename=str(STEP_FILE), feature_version=(3, 9))

    # Zero numpy / re imports anywhere; zero dataclass ImportFrom alias anywhere (Opus X-1)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "numpy" and not alias.name.startswith("numpy.")
                assert alias.name != "re" and not alias.name.startswith("re.")
                assert alias.name != "dataclasses"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "numpy" and not mod.startswith("numpy.")
            assert mod != "re" and not mod.startswith("re.")
            for alias in node.names:
                assert alias.name != "dataclass"
                assert alias.asname != "dataclass"

    # Zero @dataclass decorator in appended block (lines >= 728, Opus X-1)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.lineno >= 728:
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                assert "dataclass" not in dec_src

    # Zero duplicate top-level AST bindings across entire file, exempting ONLY __all__
    seen: Dict[str, int] = {}
    for stmt in tree.body:
        names: List[str] = []
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    names.append(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.append(stmt.target.id)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                names.append(alias.asname or alias.name.split(".")[0])
        for nm in names:
            if nm == "__all__":
                continue
            assert nm not in seen, f"Duplicate top-level binding {nm!r} at L{stmt.lineno} (prev L{seen[nm]})"
            seen[nm] = stmt.lineno

    # Banned legacy substrings (case-insensitive) absent from both step file & preset
    banned = ("align" + "er", "brack" + "et", "orthod" + "ontic")
    for text in (src.lower(), preset_src.lower()):
        for term in banned:
            assert term not in text

    # Public exports intact + extended
    for sym in (
        "AscEmergenceStepError",
        "AscStepPhiF06Error",
        "asc_emergence_diagnostics",
        "DEFAULT_ASC_EMERGENCE_QC_PRESET",
        "AscEmergenceQCPreset",
        "load_asc_emergence_qc_preset",
        "evaluate_chairside_asc_emergence_qc",
        "format_asc_emergence_qc_status",
    ):
        assert sym in asc_step.__all__


# ---------------------------------------------------------------------------
# 2. Unregistered spec_from_file_location standalone test (Opus X-1)
# ---------------------------------------------------------------------------


def test_02_unregistered_spec_from_file_location_standalone_x1() -> None:
    dummy_name = "_unreg_214_asc_emergence_step"
    assert dummy_name not in sys.modules
    spec = importlib.util.spec_from_file_location(dummy_name, STEP_FILE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Intentionally DO NOT register mod in sys.modules before exec_module!
    spec.loader.exec_module(mod)
    assert dummy_name not in sys.modules

    preset_a = mod.load_asc_emergence_qc_preset()
    preset_b = mod.load_asc_emergence_qc_preset()
    assert type(preset_a) is mod.AscEmergenceQCPreset
    assert preset_a == preset_b
    assert hash(preset_a) == hash(preset_b)
    assert "AscEmergenceQCPreset(" in repr(preset_a)

    # Plain AttributeError on setattr / delattr (no dataclasses import)
    with pytest.raises(AttributeError):
        preset_a.preset_id = "tampered"
    with pytest.raises(AttributeError):
        del preset_a.preset_id

    # Subclassing blocked
    class _SubPreset(mod.AscEmergenceQCPreset):
        pass

    with pytest.raises(mod.AscEmergenceStepError):
        _SubPreset(
            schema_version=preset_a.schema_version,
            preset_id=preset_a.preset_id,
            preset_source=preset_a.preset_source,
            thresholds=preset_a.thresholds,
            assumed_screw_channel_radius_mm=preset_a.assumed_screw_channel_radius_mm,
            assumed_pivot_offset_coronal_mm=preset_a.assumed_pivot_offset_coronal_mm,
            assumed_asc_angle_deg=preset_a.assumed_asc_angle_deg,
            esthetic_zone_max_tooth_number=preset_a.esthetic_zone_max_tooth_number,
            disclaimer_vi=preset_a.disclaimer_vi,
        )

    v_box, f_box = _default_pass_crown()
    res = mod.evaluate_chairside_asc_emergence_qc(
        _default_lower_pose(),
        v_box,
        f_box,
        site_fdi=11,
    )
    assert res["status"] == "UNKNOWN"
    assert res["passed"] is False
    assert dummy_name not in sys.modules


# ---------------------------------------------------------------------------
# 3. Default preset & parametrized zero-echo hardening (Opus T-3)
# ---------------------------------------------------------------------------


def test_03_default_preset_loads_cleanly_and_passes_f06() -> None:
    assert DEFAULT_ASC_EMERGENCE_QC_PRESET == PRESET_FILE
    p = load_asc_emergence_qc_preset()
    assert type(p) is AscEmergenceQCPreset
    assert p.schema_version == 1
    assert p.preset_id == "asc_emergence_qc_ivn_v1"
    assert p.preset_source == "ivn_estimated_no_bsr_formula"
    assert p.frame == "CBCT_LPS"
    assert p.units == "mm"
    assert p.evidence_tier == "ESTIMATED"
    assert p.review_mode == "draft_ai"
    assert p.requires_doctor_confirmation is True
    assert p.assumed_screw_channel_radius_mm == pytest.approx(1.0)
    assert p.assumed_pivot_offset_coronal_mm == pytest.approx(1.2)
    assert p.assumed_asc_angle_deg == 0.0
    assert p.esthetic_zone_max_tooth_number == 5
    assert p.thresholds.max_allowed_asc_angle_deg == pytest.approx(25.0)
    assert p.thresholds.min_facial_margin_from_incisal_mm == pytest.approx(1.2)
    assert p.thresholds.min_ceramic_wall_thickness_mm == pytest.approx(0.8)
    assert p.thresholds.max_exit_facial_cos == pytest.approx(0.2)
    assert p.thresholds.min_channel_length_mm == pytest.approx(3.0)
    _assert_lines_f06_clean(p.disclaimer_vi)


@pytest.mark.parametrize(
    "case_kind",
    [
        "leaf_symlink",
        "parent_symlink",
        "relative_symlink",
        "directory",
        "oversized",
        "invalid_utf8",
        "nan_const",
        "inf_const",
        "dup_keys",
        "neg_zero",
        "bool_as_int",
        "bool_as_float",
        "bytes_path",
        "bytes_pathlike",
        "raising_pathlike",
        "empty_path",
        "non_path_obj",
        "missing_top_key",
        "extra_top_key",
        "bad_schema_version",
        "bad_preset_source",
        "confirm_false",
        "nonzero_assumed_angle",
        "bad_esthetic_cutoff",
        "angle_90",
        "disclaimer_slash",
        "disclaimer_micro",
        "disclaimer_f06_hu",
        "disclaimer_f06_d2",
        "disclaimer_f06_cort",
        "disclaimer_f06_calibrated",
        "disclaimer_phi_name",
    ],
)
def test_04_preset_loader_zero_echo_hardening_parametrized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_kind: str,
) -> None:
    base = json.loads(PRESET_FILE.read_text(encoding="utf-8"))
    secret = "SECRET_ZERO_ECHO_TOKEN_7741"
    target: Any = tmp_path / f"{secret}.json"

    if case_kind == "leaf_symlink":
        real_f = tmp_path / "real.json"
        real_f.write_text(json.dumps(base), encoding="utf-8")
        target = tmp_path / f"link_{secret}.json"
        target.symlink_to(real_f)
    elif case_kind == "parent_symlink":
        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        (real_dir / "p.json").write_text(json.dumps(base), encoding="utf-8")
        link_dir = tmp_path / f"dirlink_{secret}"
        link_dir.symlink_to(real_dir)
        target = link_dir / "p.json"
    elif case_kind == "relative_symlink":
        real_f = tmp_path / "real_rel.json"
        real_f.write_text(json.dumps(base), encoding="utf-8")
        rel_link = tmp_path / f"rel_{secret}.json"
        rel_link.symlink_to(real_f)
        monkeypatch.chdir(tmp_path)
        target = Path(rel_link.name)
    elif case_kind == "directory":
        target = tmp_path / f"dir_{secret}"
        target.mkdir()
    elif case_kind == "oversized":
        target.write_bytes(b"{" + b" " * 65536 + b"}")
    elif case_kind == "invalid_utf8":
        target.write_bytes(b"\xff\xfe" + secret.encode("ascii"))
    elif case_kind == "nan_const":
        txt = json.dumps(base).replace("25.0", "NaN")
        target.write_text(txt, encoding="utf-8")
    elif case_kind == "inf_const":
        txt = json.dumps(base).replace("25.0", "Infinity")
        target.write_text(txt, encoding="utf-8")
    elif case_kind == "dup_keys":
        raw = json.dumps(base)
        txt = raw[:-1] + ', "schema_version": 1}'
        target.write_text(txt, encoding="utf-8")
    elif case_kind == "neg_zero":
        txt = json.dumps(base).replace('"assumed_asc_angle_deg": 0.0', '"assumed_asc_angle_deg": -0.0')
        target.write_text(txt, encoding="utf-8")
    elif case_kind == "bool_as_int":
        base["assumptions"]["esthetic_zone_max_tooth_number"] = True
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "bool_as_float":
        base["assumptions"]["assumed_screw_channel_radius_mm"] = True
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "bytes_path":
        target = f"/tmp/{secret}.json".encode("utf-8")
    elif case_kind == "bytes_pathlike":
        target = _BytesPathLike(f"/tmp/{secret}.json".encode("utf-8"))
    elif case_kind == "raising_pathlike":
        target = _RaisingPathLike()
    elif case_kind == "empty_path":
        target = "   "
    elif case_kind == "non_path_obj":
        target = 12345
    elif case_kind == "missing_top_key":
        del base["disclaimer_vi"]
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "extra_top_key":
        base[secret] = 1
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "bad_schema_version":
        base["schema_version"] = 2
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "bad_preset_source":
        base["preset_source"] = secret
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "confirm_false":
        base["requires_doctor_confirmation"] = False
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "nonzero_assumed_angle":
        base["assumptions"]["assumed_asc_angle_deg"] = 5.0
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "bad_esthetic_cutoff":
        base["assumptions"]["esthetic_zone_max_tooth_number"] = 9
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "angle_90":
        base["parameters"]["max_allowed_asc_angle_deg"] = 90.0
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_slash":
        base["disclaimer_vi"] = f"ESTIMATED {secret} A/B"
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_micro":
        base["disclaimer_vi"] = f"ESTIMATED {secret} 10\u00b5m"
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_f06_hu":
        base["disclaimer_vi"] = f"ESTIMATED {secret} 600 HU"
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_f06_d2":
        base["disclaimer_vi"] = f"ESTIMATED {secret} bone D2"
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_f06_cort":
        base["disclaimer_vi"] = f"ESTIMATED {secret} cortical layer"
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_f06_calibrated":
        base["disclaimer_vi"] = f"ESTIMATED {secret} calibrated scan"
        target.write_text(json.dumps(base), encoding="utf-8")
    elif case_kind == "disclaimer_phi_name":
        base["disclaimer_vi"] = f"ESTIMATED {secret} Nguyen Van Minh"
        target.write_text(json.dumps(base), encoding="utf-8")
    else:
        raise AssertionError(f"Unhandled case_kind: {case_kind}")

    with pytest.raises(AscEmergenceStepError) as exc_info:
        load_asc_emergence_qc_preset(target)

    msg = str(exc_info.value)
    assert msg.startswith("asc_emergence_qc_preset: ")
    assert secret not in msg
    assert "SECRET_PATHLIKE_LEAK" not in msg
    assert "Nguyen" not in msg
    assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# 4. Rule-5 downgrade matrix, Opus 214-1, 214-2, 214-3
# ---------------------------------------------------------------------------


def test_05_rule5_default_all_unmeasured_downgrades_pass_to_unknown() -> None:
    v_box, f_box = _default_pass_crown()
    res = evaluate_chairside_asc_emergence_qc(
        _default_lower_pose(),
        v_box,
        f_box,
        site_fdi=11,
    )
    assert res["upstream_status"] == "PASS"
    assert res["status"] == "UNKNOWN"
    assert res["effective_status"] == "UNKNOWN"
    assert res["passed"] is False
    expected = (
        "CROWN_CAD_MESH_UNVERIFIED",
        "TIBASE_CHANNEL_GEOMETRY_ASSUMED",
        "ASC_CHANNEL_ANGLE_UNCONFIRMED",
        "FACIAL_NORMAL_ASSUMED_FROM_CBCT_AXES",
        "ESTHETIC_ZONE_UNCONFIRMED",
    )
    assert res["adapter_reasons"] == expected
    assert res["failure_reasons"] == expected
    assert res["exit_facial_cos_assumed"] is True
    assert res["facial_incisal_margin_assumed"] is True
    assert res["evidence_tier"] == "ESTIMATED"
    assert res["review_mode"] == "draft_ai"
    assert res["requires_doctor_confirmation"] is True

    text = format_asc_emergence_qc_status(res)
    lines = _assert_lines_f06_clean(text)
    assert "UNKNOWN (" in lines[0]
    assert "chưa đo (giả định)" in lines[1]


def test_06_rule5_partial_measurements_clear_one_by_one_and_full_reaches_pass() -> None:
    v_box, f_box = _default_pass_crown()
    pose = _default_lower_pose()

    # Providing only radius leaves TIBASE_CHANNEL_GEOMETRY_ASSUMED active
    r1 = evaluate_chairside_asc_emergence_qc(
        pose,
        v_box,
        f_box,
        site_fdi=11,
        crown_cad_verified=True,
        measured_screw_channel_radius_mm=1.0,
    )
    assert r1["status"] == "UNKNOWN"
    assert "CROWN_CAD_MESH_UNVERIFIED" not in r1["adapter_reasons"]
    assert "TIBASE_CHANNEL_GEOMETRY_ASSUMED" in r1["adapter_reasons"]

    # Adding pivot + asc_angle=0.0 + facial_normal leaves only ESTHETIC_ZONE_UNCONFIRMED
    r2 = evaluate_chairside_asc_emergence_qc(
        pose,
        v_box,
        f_box,
        site_fdi=11,
        crown_cad_verified=True,
        measured_screw_channel_radius_mm=1.0,
        measured_pivot_offset_coronal_mm=1.2,
        asc_angle_deg=0.0,
        facial_normal_lps=(0.0, -1.0, 0.0),
    )
    assert r2["status"] == "UNKNOWN"
    assert r2["adapter_reasons"] == ("ESTHETIC_ZONE_UNCONFIRMED",)
    assert r2["exit_facial_cos_assumed"] is False
    assert r2["facial_incisal_margin_assumed"] is False

    # Adding explicit is_esthetic_zone=True reaches PASS
    r_pass = evaluate_chairside_asc_emergence_qc(
        pose,
        v_box,
        f_box,
        site_fdi=11,
        crown_cad_verified=True,
        measured_screw_channel_radius_mm=1.0,
        measured_pivot_offset_coronal_mm=1.2,
        asc_angle_deg=0.0,
        facial_normal_lps=(0.0, -1.0, 0.0),
        is_esthetic_zone=True,
    )
    assert r_pass["upstream_status"] == "PASS"
    assert r_pass["status"] == "PASS"
    assert r_pass["effective_status"] == "PASS"
    assert r_pass["passed"] is True
    assert r_pass["adapter_reasons"] == ()
    assert r_pass["failure_reasons"] == ()
    assert r_pass["evidence_tier"] == "ESTIMATED"
    assert r_pass["review_mode"] == "draft_ai"
    assert r_pass["requires_doctor_confirmation"] is True

    lines = _assert_lines_f06_clean(format_asc_emergence_qc_status(r_pass))
    assert ": PASS · " in lines[0]
    assert "chưa đo (giả định)" not in lines[1]


def test_07_opus_214_2_esthetic_zone_unconfirmed_blocks_forged_pass_even_with_posterior_fdi() -> None:
    """Opus 214-2: ESTHETIC_ZONE_UNCONFIRMED must fire whenever is_esthetic_zone is None, even for FDI 16."""
    v_box, f_box = _default_pass_crown()
    pose = _default_lower_pose()

    r_unconfirmed = evaluate_chairside_asc_emergence_qc(
        pose,
        v_box,
        f_box,
        site_fdi=16,
        crown_cad_verified=True,
        measured_screw_channel_radius_mm=1.0,
        measured_pivot_offset_coronal_mm=1.2,
        asc_angle_deg=0.0,
        facial_normal_lps=(-1.0, 0.0, 0.0),
        is_esthetic_zone=None,
    )
    assert r_unconfirmed["is_esthetic_zone"] is False
    assert r_unconfirmed["esthetic_zone_confirmed"] is False
    assert r_unconfirmed["status"] == "UNKNOWN"
    assert r_unconfirmed["passed"] is False
    assert r_unconfirmed["adapter_reasons"] == ("ESTHETIC_ZONE_UNCONFIRMED",)

    r_confirmed = evaluate_chairside_asc_emergence_qc(
        pose,
        v_box,
        f_box,
        site_fdi=16,
        crown_cad_verified=True,
        measured_screw_channel_radius_mm=1.0,
        measured_pivot_offset_coronal_mm=1.2,
        asc_angle_deg=0.0,
        facial_normal_lps=(-1.0, 0.0, 0.0),
        is_esthetic_zone=False,
    )
    assert r_confirmed["status"] == "PASS"
    assert r_confirmed["passed"] is True
    assert r_confirmed["adapter_reasons"] == ()


def test_08_opus_214_1_ignores_pose_fdi_and_site_id_attributes() -> None:
    """Opus 214-1: never read pose.fdi or pose.site_id fallback."""
    v_box, f_box = _default_pass_crown()

    class _DuckPoseWithFakeId:
        platform_lps = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        axis_lps = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        fdi = 11
        site_id = "FDI-11"

    # Without site_fdi/site_id and without facial_normal_lps -> MISSING_FACIAL_NORMAL (pose.fdi ignored!)
    with pytest.raises(AscEmergenceStepError, match="MISSING_FACIAL_NORMAL"):
        evaluate_chairside_asc_emergence_qc(_DuckPoseWithFakeId(), v_box, f_box)

    # With explicit facial_normal_lps -> SITE-UNCONFIRMED (pose.site_id ignored!)
    res = evaluate_chairside_asc_emergence_qc(
        _DuckPoseWithFakeId(),
        v_box,
        f_box,
        facial_normal_lps=(0.0, -1.0, 0.0),
    )
    assert res["site_id"] == "SITE-UNCONFIRMED"
    assert res["site_fdi"] is None
    assert res["is_esthetic_zone"] is True
    assert "ESTHETIC_ZONE_UNCONFIRMED" in res["adapter_reasons"]

    # Ambiguous site_fdi + site_id rejected
    with pytest.raises(AscEmergenceStepError, match="AMBIGUOUS_SITE_ID"):
        evaluate_chairside_asc_emergence_qc(
            _default_lower_pose(),
            v_box,
            f_box,
            site_fdi=11,
            site_id="Site-11",
        )


def test_09_axis_negation_214_3_and_quadrant_facial_normals() -> None:
    """Opus 214-3: EditPose.axis_lps (platform->apex) is negated to coronal; LPS quadrant map verified."""
    v_box, f_box = _default_pass_crown()

    class _NumpyPose:
        platform_lps = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        axis_lps = np.array([0.0, 0.0, -2.5], dtype=np.float64)

    for fdi, exp_facial in (
        (11, (0.0, -1.0, 0.0)),
        (13, (0.0, -1.0, 0.0)),  # canine approximated as purely anterior
        (16, (-1.0, 0.0, 0.0)),
        (46, (-1.0, 0.0, 0.0)),
        (26, (1.0, 0.0, 0.0)),
        (36, (1.0, 0.0, 0.0)),
    ):
        res = evaluate_chairside_asc_emergence_qc(
            _NumpyPose(),
            v_box,
            f_box,
            site_fdi=fdi,
            measured_screw_channel_radius_mm=np.float64(1.0),
            measured_pivot_offset_coronal_mm=np.float32(1.2),
            asc_angle_deg=np.int64(0),
        )
        assert res["qc"].implant_axis_lps == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
        assert res["qc"].facial_normal_lps == pytest.approx(exp_facial, abs=1e-12)
        assert res["facial_normal_assumed"] is True


def test_10_asc_angle_zero_vs_positive_hex_azimuth_and_non_bool_flags() -> None:
    v_box, f_box = _default_pass_crown()
    pose = _default_lower_pose()

    # Positive ASC angle without asc_tilt_direction_lps -> ASC_HEX_AZIMUTH_UNCONFIRMED
    r_no_hex = evaluate_chairside_asc_emergence_qc(
        pose,
        v_box,
        f_box,
        site_fdi=11,
        facial_normal_lps=(0.0, -1.0, 0.0),
        measured_screw_channel_radius_mm=1.0,
        measured_pivot_offset_coronal_mm=1.2,
        asc_angle_deg=10.0,
        is_esthetic_zone=True,
        crown_cad_verified=True,
    )
    assert r_no_hex["status"] == "UNKNOWN"
    assert r_no_hex["adapter_reasons"] == ("ASC_HEX_AZIMUTH_UNCONFIRMED",)

    # Supplying explicit asc_tilt_direction_lps clears ASC_HEX_AZIMUTH_UNCONFIRMED -> PASS
    r_with_hex = evaluate_chairside_asc_emergence_qc(
        pose,
        v_box,
        f_box,
        site_fdi=11,
        facial_normal_lps=(0.0, -1.0, 0.0),
        measured_screw_channel_radius_mm=1.0,
        measured_pivot_offset_coronal_mm=1.2,
        asc_angle_deg=10.0,
        asc_tilt_direction_lps=(0.0, 1.0, 0.0),
        is_esthetic_zone=True,
        crown_cad_verified=True,
    )
    assert r_with_hex["status"] == "PASS"
    assert r_with_hex["passed"] is True
    assert r_with_hex["adapter_reasons"] == ()

    # Non-boolean flags rejected (int 1 and np.bool_)
    for bad_flag in (1, 0, np.bool_(True), "true"):
        with pytest.raises(AscEmergenceStepError, match="INVALID_FLAG_TYPE"):
            evaluate_chairside_asc_emergence_qc(
                pose, v_box, f_box, site_fdi=11, crown_cad_verified=bad_flag  # type: ignore[arg-type]
            )
        with pytest.raises(AscEmergenceStepError, match="INVALID_FLAG_TYPE"):
            evaluate_chairside_asc_emergence_qc(
                pose, v_box, f_box, site_fdi=11, is_esthetic_zone=bad_flag  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 5. FAIL preservation, Opus X-2 (every upstream reason + F06 fallback), X-4, tamper
# ---------------------------------------------------------------------------


def test_11_rule5_fail_preservation_with_assumed_inputs_and_x4_no_fabricated_metrics() -> None:
    v_thin, f_thin = _make_closed_box_mesh(-3.5, 3.5, -3.5, 1.4, 0.0, 10.0)
    res = evaluate_chairside_asc_emergence_qc(
        _default_lower_pose(),
        v_thin,
        f_thin,
        site_fdi=11,
    )
    assert res["upstream_status"] == "FAIL"
    assert res["status"] == "FAIL"
    assert res["effective_status"] == "FAIL"
    assert res["passed"] is False
    assert res["failure_reasons"][0] == "RESTORATIVE_WALL_TOO_THIN"
    assert set(res["adapter_reasons"]).issubset(set(res["failure_reasons"]))
    assert res["exit_facial_cos_assumed"] is True
    assert res["facial_incisal_margin_assumed"] is True

    text = format_asc_emergence_qc_status(res)
    lines = _assert_lines_f06_clean(text)
    assert lines[0].startswith("QC kênh vít bẻ góc (ASC) và vách sứ phục hình: FAIL")
    assert "Cos mặt ngoài: chưa đo (giả định)" in lines[1]
    assert "Lề thẩm mỹ rìa cắn: chưa đo (giả định)" in lines[1]
    assert "FAIL tính trên giá trị giả định" in lines[2]


def test_12_opus_x2_every_upstream_reason_fail_display_and_f06_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opus X-2: test EVERY upstream reason in verified FAIL bundles + F06 display fallback."""
    v_ok, f_ok = _default_pass_crown()
    pose = _default_lower_pose()

    # 1. ASC_ANGLE_EXCEEDED
    b_ang = evaluate_chairside_asc_emergence_qc(
        pose, v_ok, f_ok, site_fdi=11, asc_angle_deg=30.0
    )
    # 2. FACIAL_ESTHETIC_EXIT_VIOLATION (tilt implant 40 deg toward facial -Y so channel exits facial wall)
    tilt = math.radians(40.0)
    pose_labial = _default_lower_pose(axis_lps=(0.0, math.sin(tilt), -math.cos(tilt)))
    b_fac = evaluate_chairside_asc_emergence_qc(
        pose_labial, v_ok, f_ok, site_fdi=11, asc_angle_deg=0.0, is_esthetic_zone=True
    )
    # 3. RESTORATIVE_WALL_TOO_THIN
    v_thin, f_thin = _make_closed_box_mesh(-3.5, 3.5, -3.5, 1.4, 0.0, 10.0)
    b_wall = evaluate_chairside_asc_emergence_qc(pose, v_thin, f_thin, site_fdi=11)
    # 4. CHANNEL_BLIND_OR_NO_EXIT (crown shifted away from bore ray)
    v_miss, f_miss = _make_closed_box_mesh(20.0, 27.0, -3.5, 3.5, 0.0, 10.0)
    b_blind = evaluate_chairside_asc_emergence_qc(pose, v_miss, f_miss, site_fdi=11)
    # 5. CHANNEL_TOO_SHORT (height 2.0 mm < min 3.0 mm)
    v_short, f_short = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 2.0)
    b_short = evaluate_chairside_asc_emergence_qc(
        pose, v_short, f_short, site_fdi=11, measured_pivot_offset_coronal_mm=0.0
    )
    # 6. MESH_TOPOLOGY_INVALID (open box missing one triangle)
    b_topo = evaluate_chairside_asc_emergence_qc(pose, v_ok, f_ok[:-1], site_fdi=11)

    cases = [
        ("ASC_ANGLE_EXCEEDED", b_ang),
        ("FACIAL_ESTHETIC_EXIT_VIOLATION", b_fac),
        ("RESTORATIVE_WALL_TOO_THIN", b_wall),
        ("CHANNEL_BLIND_OR_NO_EXIT", b_blind),
        ("CHANNEL_TOO_SHORT", b_short),
        ("MESH_TOPOLOGY_INVALID", b_topo),
    ]
    assert tuple(r for r, _ in cases) == ASC_FAILURE_REASONS_ORDER

    for reason, bundle in cases:
        assert bundle["status"] == "FAIL"
        assert reason in bundle["failure_reasons"]
        out = format_asc_emergence_qc_status(bundle)
        lines = _assert_lines_f06_clean(out)
        assert lines[0].startswith("QC kênh vít bẻ góc (ASC) và vách sứ phục hình: FAIL")
        assert reason in lines[1]

    # Opus X-2: if display F06 check rejects a tamper-verified FAIL bundle, emit static FAIL (NOT UNKNOWN!)
    monkeypatch.setattr(asc_step, "_a214_validate_formatted_lines", lambda _lines: None)
    fallback_out = format_asc_emergence_qc_status(b_wall)
    assert fallback_out.startswith("QC kênh vít bẻ góc (ASC) và vách sứ phục hình: FAIL")
    assert "QC_UNAVAILABLE" not in fallback_out
    _assert_lines_f06_clean(fallback_out)


def test_13_formatter_tamper_detection_and_f06_cleanliness() -> None:
    v_box, f_box = _default_pass_crown()
    valid_unknown = evaluate_chairside_asc_emergence_qc(_default_lower_pose(), v_box, f_box, site_fdi=11)
    unk_static = asc_step._a214_UNKNOWN_QC_STATUS

    assert format_asc_emergence_qc_status(None) == unk_static
    assert format_asc_emergence_qc_status(valid_unknown, error_code="ANY_ERR") == unk_static
    assert format_asc_emergence_qc_status("not-a-mapping") == unk_static  # type: ignore[arg-type]

    # Tampered PASS while crown CAD unverified
    t1 = copy.deepcopy(valid_unknown)
    t1["status"] = "PASS"
    t1["effective_status"] = "PASS"
    t1["passed"] = True
    t1["adapter_reasons"] = ()
    t1["failure_reasons"] = ()
    assert format_asc_emergence_qc_status(t1) == unk_static

    # Opus X-4 tamper: exit_facial_cos_assumed flipped to False while facial_normal_assumed is True
    t2 = copy.deepcopy(valid_unknown)
    t2["exit_facial_cos_assumed"] = False
    assert format_asc_emergence_qc_status(t2) == unk_static

    # Tampered diagnostics status mismatch
    t3 = copy.deepcopy(valid_unknown)
    t3["diagnostics"]["status"] = "FAIL"
    assert format_asc_emergence_qc_status(t3) == unk_static

    # Injected slash / PHI into disclaimer_vi or site_id
    t4 = copy.deepcopy(valid_unknown)
    t4["disclaimer_vi"] = "ESTIMATED Nguyen Van Minh A/B"
    assert format_asc_emergence_qc_status(t4) == unk_static

    t5 = copy.deepcopy(valid_unknown)
    t5["site_id"] = "Site/11"
    assert format_asc_emergence_qc_status(t5) == unk_static


# ---------------------------------------------------------------------------
# 6. Exception wrapping (Opus X-3), SE(3) 1000 mm invariance, ReviewGraph & monkeypatch
# ---------------------------------------------------------------------------


def test_14_exception_wrapping_x3_zero_echo_and_never_swallows_memory_error() -> None:
    v_box, f_box = _default_pass_crown()
    secret = "SECRET_PHI_9981"

    class _ExplodingPose:
        @property
        def platform_lps(self) -> Tuple[float, float, float]:
            raise RuntimeError(f"boom {secret}")

        axis_lps = (0.0, 0.0, -1.0)

    with pytest.raises(AscEmergenceStepError) as exc_pose:
        evaluate_chairside_asc_emergence_qc(_ExplodingPose(), v_box, f_box, site_fdi=11)
    assert secret not in str(exc_pose.value)
    assert exc_pose.value.__cause__ is None

    # Malformed crown mesh wrapped with static zero-echo code
    with pytest.raises(AscEmergenceStepError) as exc_mesh:
        evaluate_chairside_asc_emergence_qc(
            _default_lower_pose(),
            [[float("nan"), 0.0, 0.0]],
            [[0, 0, 0]],
            site_fdi=11,
        )
    assert str(exc_mesh.value) == "asc_emergence_qc: EVALUATION_FAILED"
    assert exc_mesh.value.__cause__ is None

    # MemoryError MUST propagate (Opus X-3)
    class _OomPose:
        @property
        def platform_lps(self) -> Tuple[float, float, float]:
            raise MemoryError("oom")

        axis_lps = (0.0, 0.0, -1.0)

    with pytest.raises(MemoryError):
        evaluate_chairside_asc_emergence_qc(_OomPose(), v_box, f_box, site_fdi=11)


def test_15_se3_1000mm_invariance() -> None:
    v_box, f_box = _default_pass_crown()
    plat = np.array([1.0, -0.5, 0.0], dtype=np.float64)
    axis_apex = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    fac = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    tilt = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    r0 = evaluate_chairside_asc_emergence_qc(
        _default_lower_pose(tuple(plat.tolist()), tuple(axis_apex.tolist())),
        v_box,
        f_box,
        site_fdi=11,
        facial_normal_lps=tuple(fac.tolist()),
        measured_screw_channel_radius_mm=1.0,
        measured_pivot_offset_coronal_mm=1.2,
        asc_angle_deg=12.0,
        asc_tilt_direction_lps=tuple(tilt.tolist()),
        is_esthetic_zone=True,
        crown_cad_verified=True,
    )
    assert r0["status"] == "PASS"

    R = _random_so3(2141)
    t_shift = np.array([600.0, -700.0, 387.2983346207417], dtype=np.float64)
    assert float(np.linalg.norm(t_shift)) == pytest.approx(1000.0, abs=1e-9)

    r1 = evaluate_chairside_asc_emergence_qc(
        _default_lower_pose(
            tuple((R @ plat + t_shift).tolist()),
            tuple((R @ axis_apex).tolist()),
        ),
        (R @ v_box.T).T + t_shift,
        f_box,
        site_fdi=11,
        facial_normal_lps=tuple((R @ fac).tolist()),
        measured_screw_channel_radius_mm=1.0,
        measured_pivot_offset_coronal_mm=1.2,
        asc_angle_deg=12.0,
        asc_tilt_direction_lps=tuple((R @ tilt).tolist()),
        is_esthetic_zone=True,
        crown_cad_verified=True,
    )
    assert r1["status"] == r0["status"]
    assert r1["failure_reasons"] == r0["failure_reasons"]
    assert r1["adapter_reasons"] == r0["adapter_reasons"]
    assert r1["qc"].min_wall_thickness_mm == pytest.approx(r0["qc"].min_wall_thickness_mm, abs=1e-10)
    assert r1["qc"].exit_facial_cos == pytest.approx(r0["qc"].exit_facial_cos, abs=1e-10)
    assert r1["qc"].facial_incisal_margin_mm == pytest.approx(
        r0["qc"].facial_incisal_margin_mm, abs=1e-10
    )
    assert r1["qc"].channel_length_mm == pytest.approx(r0["qc"].channel_length_mm, abs=1e-10)


def test_16_review_graph_immutability_and_monkeypatch_immunity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v_box, f_box = _default_pass_crown()
    g = ReviewGraph()
    g.add(Artifact(id="seg", kind="segmentation"))
    g.add(Artifact(id="crown", kind="virtual_crown", depends_on=["seg"]))
    snap = _snapshot_review_graph(g)

    res = evaluate_chairside_asc_emergence_qc(
        _default_lower_pose(), v_box, f_box, site_fdi=11, review_graph=g
    )
    assert _snapshot_review_graph(g) == snap

    # Fake / subclass ReviewGraph rejected
    class _FakeGraph(ReviewGraph):
        pass

    with pytest.raises(AscEmergenceStepError, match="review_graph"):
        evaluate_chairside_asc_emergence_qc(
            _default_lower_pose(), v_box, f_box, site_fdi=11, review_graph=_FakeGraph()
        )
    assert _snapshot_review_graph(g) == snap

    # Post-import monkeypatch immunity: json.loads, phi_f06_guard.validate_clean_identifier, QC.validate
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(json, "loads", lambda *_a, **_kw: {"hijacked": True})
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **_kw: str(v))
    monkeypatch.setattr(AscEmergenceQC, "validate", lambda _self: None)

    # Preset loader still uses module-load-bound json.loads & F06 guard
    p = load_asc_emergence_qc_preset()
    assert p.preset_id == "asc_emergence_qc_ivn_v1"

    # Tampered AscEmergenceQC still rejected by asc_emergence_diagnostics despite QC.validate no-op
    tampered_qc = copy.copy(res["qc"])
    object.__setattr__(tampered_qc, "status", "FAIL")
    with pytest.raises(AscEmergenceStepError):
        asc_emergence_diagnostics((tampered_qc,))

    # Tampered bundle still caught by formatter despite monkeypatched phi guard
    bad_bundle = copy.deepcopy(res)
    bad_bundle["disclaimer_vi"] = "ESTIMATED Nguyen Van Minh"
    assert format_asc_emergence_qc_status(bad_bundle) == asc_step._a214_UNKNOWN_QC_STATUS


# ---------------------------------------------------------------------------
# 7. Real demo bundles (real_lower & real_upper) smoke test
# ---------------------------------------------------------------------------


def test_17_real_demo_bundles_real_lower_and_real_upper_smoke() -> None:
    try:
        from ImplantVNLib.logic.real_sample import get_real_bundle
        from ivn.crown import VirtualCrownSpec, generate_virtual_crown
    except ModuleNotFoundError as exc:
        if exc.name == "pydicom":
            pytest.skip("pydicom not installed in this environment")
        raise

    bundle_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR") or os.environ.get(
        "IVN_EXTERNAL_SAMPLES_DIR"
    )
    if not bundle_dir or not Path(bundle_dir).is_dir():
        pytest.skip("local demo bundle directory not available")

    g = ReviewGraph()
    g.add(Artifact(id="real_seg", kind="segmentation"))
    snap = _snapshot_review_graph(g)

    for case_key, jaw, fdi_num in (
        ("real_lower", "lower", 41),
        ("real_upper", "upper", 11),
    ):
        try:
            bundle = get_real_bundle(case_key)
        except Exception as exc:
            pytest.skip(f"real bundle {case_key} unavailable: {exc}")

        ios_v = np.asarray(bundle.meshes[0].vertices_lps, dtype=np.float64)
        coronal_hat = np.array([0.0, 0.0, 1.0 if jaw == "lower" else -1.0], dtype=np.float64)
        facial_hat = np.array([0.0, -1.0, 0.0], dtype=np.float64)

        y_p10 = float(np.percentile(ios_v[:, 1], 10.0))
        crest_lps = np.median(ios_v[ios_v[:, 1] <= y_p10], axis=0)

        crown_h = 9.5
        plat_lps = crest_lps - 2.0 * coronal_hat
        crown_center_lps = plat_lps + (0.5 * crown_h) * coronal_hat

        crown_v, crown_f = generate_virtual_crown(
            VirtualCrownSpec(
                site_fdi=fdi_num,
                center_lps=tuple(float(x) for x in crown_center_lps),
                axis_lps=tuple(float(x) for x in (-coronal_hat)),
                buccolingual_mm=7.4,
                mesiodistal_mm=8.0,
                height_mm=crown_h,
            )
        )

        # Labially tilted implant (16 deg toward facial_hat); EditPose.axis_lps points platform -> apex (-imp_coronal)
        tilt_rad = math.radians(16.0)
        imp_coronal = math.cos(tilt_rad) * coronal_hat + math.sin(tilt_rad) * facial_hat
        pose = EditPose(
            platform_lps=tuple(float(x) for x in plat_lps),
            axis_lps=tuple(float(x) for x in (-imp_coronal)),
            diameter_mm=4.1,
            length_mm=10.0,
        )

        # 1. Default 0 deg straight -> honest FAIL (FACIAL_ESTHETIC_EXIT_VIOLATION), disclosing assumed values
        res_fail = evaluate_chairside_asc_emergence_qc(
            pose, crown_v, crown_f, site_fdi=fdi_num, case_tag=bundle.case_id, review_graph=g
        )
        assert res_fail["upstream_status"] == "FAIL"
        assert res_fail["status"] == "FAIL"
        assert "FACIAL_ESTHETIC_EXIT_VIOLATION" in res_fail["failure_reasons"]
        fail_lines = _assert_lines_f06_clean(format_asc_emergence_qc_status(res_fail))
        assert fail_lines[0].startswith("QC kênh vít bẻ góc (ASC) và vách sứ phục hình: FAIL")
        assert "chưa đo (giả định)" in fail_lines[1]
        assert "FAIL tính trên giá trị giả định" in fail_lines[2]

        # 2. 18 deg ASC with unattested virtual crown & defaults -> honest UNKNOWN
        res_unk = evaluate_chairside_asc_emergence_qc(
            pose,
            crown_v,
            crown_f,
            site_fdi=fdi_num,
            asc_angle_deg=18.0,
            case_tag=bundle.case_id,
            review_graph=g,
        )
        assert res_unk["upstream_status"] == "PASS"
        assert res_unk["status"] == "UNKNOWN"
        assert res_unk["passed"] is False
        assert "CROWN_CAD_MESH_UNVERIFIED" in res_unk["adapter_reasons"]
        assert "ASC_HEX_AZIMUTH_UNCONFIRMED" in res_unk["adapter_reasons"]
        _assert_lines_f06_clean(format_asc_emergence_qc_status(res_unk))

        # 3. 18 deg ASC with explicit measurements + attested CAD -> PASS (ESTIMATED, draft_ai)
        res_pass = evaluate_chairside_asc_emergence_qc(
            pose,
            crown_v,
            crown_f,
            site_fdi=fdi_num,
            facial_normal_lps=tuple(float(x) for x in facial_hat),
            measured_screw_channel_radius_mm=0.95,
            measured_pivot_offset_coronal_mm=1.2,
            asc_angle_deg=18.0,
            asc_tilt_direction_lps=(0.0, 1.0, 0.0),
            is_esthetic_zone=True,
            crown_cad_verified=True,
            case_tag=bundle.case_id,
            review_graph=g,
        )
        assert res_pass["status"] == "PASS"
        assert res_pass["passed"] is True
        assert res_pass["adapter_reasons"] == ()
        assert res_pass["evidence_tier"] == "ESTIMATED"
        assert res_pass["review_mode"] == "draft_ai"
        assert res_pass["requires_doctor_confirmation"] is True
        pass_lines = _assert_lines_f06_clean(format_asc_emergence_qc_status(res_pass))
        assert ": PASS · " in pass_lines[0]

    assert _snapshot_review_graph(g) == snap

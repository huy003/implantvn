"""Wave 27 Slice 8 (#221 ADAPTER-FRENUM-PALATAL-EXTENSION-QC): Pure-stdlib chairside
adapter, hardened zero-echo preset loader & tamper-evident Vietnamese status formatter
for V2-160 frenum relief, mental-foramen clearance & posterior palatal vibrating-line QC.

Verification tier:
- Synthetic geometric/boundary/tamper/SE(3) unit tests + genuine ``run_guide_pipeline``
  voxel-derived mesh integration + real BlueSky demo bundles (``real_lower``, ``real_upper``)
  anchored in ``CBCT_LPS`` mm (not PythonSlicer UI and not clinical approval).
"""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.frenum_palatal_extension_qc import (  # noqa: E402
    AnatomicalReliefPolylineSpec,
    FrenumPalatalExtensionQC,
    FrenumPalatalThresholds,
    VibratingLinePlaneSpec,
)
from ivn.guide import SleeveSpec, place_sleeve  # noqa: E402
from ivn.guide_body import GuideBodyResult, SleeveSeatSpec  # noqa: E402
from ivn.guide_pipeline import (  # noqa: E402
    GuidePipelineResult,
    GuidePipelineSettings,
    SleeveInput,
    run_guide_pipeline,
)
from ivn.guide_window import PRESET_PATH as GUIDE_PRESET_PATH, GuideWindowResult  # noqa: E402
from ivn.ios_close import default_preset_path as ios_close_default_preset_path  # noqa: E402
from tests.test_mesh_offset import box  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import frenum_palatal_extension_step as fpe_step  # noqa: E402
from ImplantVNLib.logic import real_sample  # noqa: E402

_STEP_PATH = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "frenum_palatal_extension_step.py"
_PRESET_PATH = _REPO_ROOT / "config" / "presets" / "frenum_palatal_extension_qc_ivn.json"
_FROZEN_TITLE_PREFIX = (
    "QC khoảng hở phanh môi má lưỡi, lỗ cằm và giới hạn khẩu cái của máng hướng dẫn"
)


def _valid_preset_dict() -> dict:
    return json.loads(_PRESET_PATH.read_text(encoding="utf-8"))


def _closed_box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> tuple[np.ndarray, np.ndarray]:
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
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _assert_clean_status(status_txt: str, *, expected_lines: int = 3) -> list[str]:
    assert "/" not in status_txt
    assert "\\" not in status_txt
    assert "\u00b5" not in status_txt
    assert "\u03bc" not in status_txt
    assert ("cali" + "brated") not in status_txt.lower()
    lines = status_txt.splitlines()
    assert len(lines) == expected_lines
    assert lines[0].startswith(f"{_FROZEN_TITLE_PREFIX}: ")
    assert "ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận" in lines[0]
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
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    jaw_orientation: str | None = None,
    thickness_mm: float | None = 3.0,
    include_thickness_key: bool = True,
    seats: list[SleeveSeatSpec | None] | None = None,
    include_sleeve_sources: bool = True,
    drill_stop_md: bool = False,
    drill_stop_prov: bool = False,
    drill_stop_source_none: bool = False,
    plans: list[ImplantPlan] | None = None,
) -> GuidePipelineResult:
    if verts is None or faces is None:
        verts, faces = _closed_box_mesh(-10.0, 10.0, -5.0, 5.0, -2.0, 2.0)
    if plans is None:
        plans = [ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")]
    sleeves = [SleeveSpec(inner_diameter_mm=3.0, outer_diameter_mm=11.6, height_mm=8.0, offset_mm=4.0, lip=None) for _ in plans]
    placements = [place_sleeve(p, s) for p, s in zip(plans, sleeves)]
    if seats is None:
        seats = [SleeveSeatSpec(6.2, 3.2, "coronal", 3.0) for _ in plans]
    seat_tuple = tuple(seats)
    params: dict = {
        "offset_mm": 0.05,
        "spacing_mm": 0.25,
        "bore_gap_mm": 0.2,
        "undercut": "block",
        "n_sleeves": len(plans),
        "n_windows": 0,
        "seats": [None if st is None else asdict(st) for st in seat_tuple],
    }
    if include_thickness_key:
        params["thickness_mm"] = thickness_mm

    body = GuideBodyResult(
        vertices=verts,
        faces=faces,
        label="RESEARCH ONLY - NOT FOR CLINICAL USE",
        params=params,
        grid_shape=(8, 8, 8),
        n_vertices_iso=int(len(verts)),
        n_faces_iso=int(len(faces)),
        checks={"min_thickness_mm": 2.5 if thickness_mm is None else thickness_mm},
    )
    prov: dict = {}
    if drill_stop_prov:
        prov["drill_stop"] = {"enabled": True}
    gw = GuideWindowResult(body=body, windows=(), seats=seat_tuple, provenance=prov)
    md: dict = {
        "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "status": "ESTIMATED",
        "frame": "CBCT_LPS",
        "units": "mm",
        "guide_parameters": copy.deepcopy(params),
        "sleeves": [asdict(pl) for pl in placements],
        "mesh_sha256": "c" * 64,
        "prepared_digest": "d" * 64,
        "guide_preset": "/secret/path/CANARY_PRESET_221.json",
        "footprint_points_lps": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
    }
    if jaw_orientation is not None:
        md["jaw_orientation"] = {
            "jaw": jaw_orientation,
            "status": "CONSISTENT",
            "implant_fraction": 0.0 if jaw_orientation == "lower" else 1.0,
            "score": 0.0 if jaw_orientation == "lower" else 1.0,
            "source": "implant",
            "occlusal_up_lps": [0.0, 0.0, 1.0] if jaw_orientation == "lower" else [0.0, 0.0, -1.0],
            "warning": "",
        }
    if include_sleeve_sources:
        md["sleeve_sources"] = [
            {
                "catalog_ref": None,
                "source": "explicit",
                "sleeve_ref": None,
                "lip_height": None,
                "seat": None if (st is None or drill_stop_source_none) else asdict(st),
            }
            for st in seat_tuple
        ]
    if drill_stop_md:
        md["drill_stop"] = {"mode": "stepped"}
    return GuidePipelineResult(
        guide=gw,
        stl_path=Path("/tmp/canary_221_guide.stl"),
        metadata_path=Path("/tmp/canary_221_guide.json"),
        metadata=md,
    )


def _safe_frenum(rid: str = "FRN-LAB-1", y: float = -10.0) -> AnatomicalReliefPolylineSpec:
    return AnatomicalReliefPolylineSpec(
        relief_id=rid,
        anatomy_kind="labial_frenum",
        points_lps=((-2.0, y, 0.0), (2.0, y, 0.0)),
        required_clearance_mm=2.0,
    )


def _safe_mental(rid: str = "MNT-L-1", x: float = -16.0) -> AnatomicalReliefPolylineSpec:
    return AnatomicalReliefPolylineSpec(
        relief_id=rid,
        anatomy_kind="mental_nerve_emergence",
        points_lps=((x, -1.0, 0.0), (x, 1.0, 0.0)),
        required_clearance_mm=3.0,
    )


def _safe_vib(y: float = 8.0, enforce: bool = True) -> VibratingLinePlaneSpec:
    return VibratingLinePlaneSpec(
        plane_point_lps=(0.0, y, 0.0),
        anterior_normal_lps=(0.0, -1.0, 0.0),
        enforce_posterior_limit=enforce,
    )


def _top_level_ast_names(tree: ast.Module) -> list[str]:
    names: list[str] = []
    for node in tree.body:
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
    return names


# ---------------------------------------------------------------------------
# 1. Append-only prefix, Py3.9 AST hygiene, zero re/numpy, standalone X-B load
# ---------------------------------------------------------------------------


_BASE_LINE_COUNT = 1135
_EXPECTED_BASE_1135_SHA256 = "a352d051be152ac027569def34246e423e38801ff72e735557a69b589147c8de"


def test_01_append_only_ast_hygiene_and_exports() -> None:
    norm_bytes = _STEP_PATH.read_bytes().replace(b"\r\n", b"\n")
    norm_lines = norm_bytes.splitlines(keepends=True)
    assert len(norm_lines) > _BASE_LINE_COUNT
    prefix_bytes = b"".join(norm_lines[:_BASE_LINE_COUNT])
    assert len(norm_lines[:_BASE_LINE_COUNT]) == _BASE_LINE_COUNT
    assert prefix_bytes.count(b"\n") == _BASE_LINE_COUNT
    assert hashlib.sha256(prefix_bytes).hexdigest() == _EXPECTED_BASE_1135_SHA256

    src = norm_bytes.decode("utf-8")
    assert "import re" not in src
    assert "re.compile" not in src
    assert "import numpy" not in src
    assert "from numpy" not in src
    assert "re" not in fpe_step.__dict__
    assert "numpy" not in fpe_step.__dict__

    tree = ast.parse(src, filename=str(_STEP_PATH), feature_version=(3, 9))
    head_tree = ast.parse(prefix_bytes.decode("utf-8"), filename=str(_STEP_PATH), feature_version=(3, 9))
    old_names = _top_level_ast_names(head_tree)
    new_names = _top_level_ast_names(tree)
    assert len(new_names) == len(set(new_names)), "Duplicate top-level AST bindings found"
    assert set(old_names).issubset(set(new_names))

    for sym in (
        "DEFAULT_FRENUM_PALATAL_EXTENSION_QC_PRESET",
        "FrenumPalatalExtensionQCPreset",
        "load_frenum_palatal_extension_qc_preset",
        "evaluate_guide_result_frenum_palatal_qc",
        "format_frenum_palatal_extension_qc_status",
    ):
        assert sym in fpe_step.__all__
        assert hasattr(fpe_step, sym)


def test_02_unregistered_standalone_spec_load_and_frozen_preset() -> None:
    mod_name = "_unreg_frenum_step_221_standalone"
    assert mod_name not in sys.modules
    spec = importlib.util.spec_from_file_location(mod_name, str(_STEP_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod_name not in sys.modules
    assert "re" not in mod.__dict__
    assert "numpy" not in mod.__dict__

    preset = mod.load_frenum_palatal_extension_qc_preset()
    assert preset.preset_id == "frenum_palatal_extension_qc_ivn_v1"
    assert preset == mod.load_frenum_palatal_extension_qc_preset()
    assert hash(preset) == hash(mod.load_frenum_palatal_extension_qc_preset())
    assert "FrenumPalatalExtensionQCPreset(" in repr(preset)

    with pytest.raises(AttributeError):
        preset.preset_id = "tampered"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del preset.preset_id  # type: ignore[misc]
    with pytest.raises(TypeError):
        class _SubPreset(mod.FrenumPalatalExtensionQCPreset):
            pass

    res = _make_guide_result(jaw_orientation="lower")
    bundle = mod.evaluate_guide_result_frenum_palatal_qc(res)
    assert bundle["status"] == "UNKNOWN"
    txt = mod.format_frenum_palatal_extension_qc_status(bundle)
    _assert_clean_status(txt)


# ---------------------------------------------------------------------------
# 2. Hardened zero-echo preset loader (X-1)
# ---------------------------------------------------------------------------


def test_03_preset_loader_valid_and_security_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    preset = fpe_step.load_frenum_palatal_extension_qc_preset()
    assert preset.schema_version == 1
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.assumed_flange_edge_thickness_mm == 2.0
    assert preset.assumed_flange_extension_depth_mm == 4.0
    assert preset.thresholds == FrenumPalatalThresholds(0.0, 2.5, 0.0, 1.5, 8.0)

    # Path type & empty rejection
    class _BytesPathLike:
        def __fspath__(self) -> bytes:
            return b"/tmp/secret_bytes_221.json"

    for bad_path in (b"/tmp/secret.json", _BytesPathLike(), "", "   ", 123):
        with pytest.raises(fpe_step.FrenumPalatalExtensionStepError) as ei:
            fpe_step.load_frenum_palatal_extension_qc_preset(bad_path)  # type: ignore[arg-type]
        assert "secret" not in str(ei.value)

    # Leaf symlink & parent symlink rejection (zero path echo)
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "valid_secret_221.json"
    real_file.write_text(_PRESET_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    leaf_link = tmp_path / "leaf_secret_link.json"
    leaf_link.symlink_to(real_file)
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError) as ei:
        fpe_step.load_frenum_palatal_extension_qc_preset(leaf_link)
    assert "SYMLINK_PATH_REJECTED" in str(ei.value)
    assert "leaf_secret_link" not in str(ei.value)

    parent_link = tmp_path / "parent_secret_link"
    parent_link.symlink_to(real_dir)
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError) as ei:
        fpe_step.load_frenum_palatal_extension_qc_preset(parent_link / "valid_secret_221.json")
    assert "SYMLINK_PATH_REJECTED" in str(ei.value)
    assert "parent_secret_link" not in str(ei.value)

    # > 65536 byte cap
    big_file = tmp_path / "big_221.json"
    big_file.write_bytes(b" " * 65537)
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="PRESET_FILE_TOO_LARGE"):
        fpe_step.load_frenum_palatal_extension_qc_preset(big_file)

    # TOCTOU inode swap (lstat != fstat)
    real_fstat = os.fstat

    def _fake_fstat(fd: int):
        st = real_fstat(fd)
        return SimpleNamespace(st_mode=st.st_mode, st_size=st.st_size, st_dev=st.st_dev, st_ino=st.st_ino + 999)

    monkeypatch.setattr(fpe_step._a221_os_mod, "fstat", _fake_fstat)
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="INVALID_FILE_DESCRIPTOR"):
        fpe_step.load_frenum_palatal_extension_qc_preset(real_file)
    monkeypatch.undo()

    # Duplicate keys, NaN, bool numeric, -0.0, extra key, F06/PHI disclaimer/preset_id
    dup_p = tmp_path / "dup.json"
    dup_p.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="DUPLICATE_JSON_KEY"):
        fpe_step.load_frenum_palatal_extension_qc_preset(dup_p)

    nan_p = tmp_path / "nan.json"
    nan_p.write_text(
        _PRESET_PATH.read_text(encoding="utf-8").replace("2.0", "NaN", 1), encoding="utf-8"
    )
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="NON_FINITE_JSON_CONSTANT"):
        fpe_step.load_frenum_palatal_extension_qc_preset(nan_p)

    neg_zero_p = tmp_path / "neg0.json"
    neg_zero_p.write_text(
        _PRESET_PATH.read_text(encoding="utf-8").replace("0.0", "-0.0", 1), encoding="utf-8"
    )
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="NEGATIVE_ZERO_REJECTED"):
        fpe_step.load_frenum_palatal_extension_qc_preset(neg_zero_p)

    bad_bool = _valid_preset_dict()
    bad_bool["parameters"]["min_flange_edge_thickness_mm"] = True
    bp = tmp_path / "bool.json"
    bp.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="INVALID_NUMERIC_PARAMETER"):
        fpe_step.load_frenum_palatal_extension_qc_preset(bp)

    for poisoned in (
        "ESTIMATED / slash",
        "ESTIMATED \\ backslash",
        "ESTIMATED 5 \u00b5m",
        "ESTIMATED 5 \u03bcm",
        "ESTIMATED HU 500",
        "ESTIMATED GV 400",
        "ESTIMATED calibrated ok",
        "ESTIMATED mật độ cao",
        "ESTIMATED cort bone",
        "image_orientation_patient",
        "image_position_patient_mm",
        "Nguyen Van An",
    ):
        d = _valid_preset_dict()
        d["disclaimer_vi"] = poisoned
        pp = tmp_path / "poison_disc.json"
        pp.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="INVALID_DISCLAIMER") as ei:
            fpe_step.load_frenum_palatal_extension_qc_preset(pp)
        assert poisoned not in str(ei.value)

    d_id = _valid_preset_dict()
    d_id["preset_id"] = "image_orientation_patient"
    idp = tmp_path / "poison_id.json"
    idp.write_text(json.dumps(d_id), encoding="utf-8")
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="INVALID_PRESET_ID"):
        fpe_step.load_frenum_palatal_extension_qc_preset(idp)


# ---------------------------------------------------------------------------
# 3. Default UNKNOWN, 221-1 jaw forgery, 221-2 thickness fallback, 221-3 split
# ---------------------------------------------------------------------------


def test_04_default_unknown_and_ordered_adapter_reasons() -> None:
    # Unspecified jaw (neither kwarg nor md["jaw_orientation"])
    res_none = _make_guide_result(jaw_orientation=None, thickness_mm=3.0)
    md_before = copy.deepcopy(res_none.metadata)
    b = fpe_step.evaluate_guide_result_frenum_palatal_qc(res_none)
    assert res_none.metadata == md_before
    assert b["diagnostics"]["status"] == "PASS"
    assert b["upstream_status"] == "PASS"
    assert b["status"] == "UNKNOWN"
    assert b["passed"] is False
    assert b["jaw"] is None and b["jaw_source"] == "unspecified"
    assert b["adapter_reasons"] == (
        "JAW_ARCH_UNSPECIFIED",
        "FRENUM_RELIEF_STRUCTURES_UNSURVEYED",
        "VIBRATING_LINE_UNMEASURED",
        "FLANGE_EDGE_THICKNESS_ASSUMED",
        "FLANGE_EXTENSION_DEPTH_ASSUMED",
    )
    assert b["failure_reasons"] == b["adapter_reasons"]
    # Zero metadata echo
    for canary in ("c" * 64, "d" * 64, "CANARY_PRESET_221", "footprint_points_lps"):
        assert canary not in repr(b)
    json.dumps(b["diagnostics"], allow_nan=False, ensure_ascii=False)
    _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b))

    # 221-3 split: non-empty unverified relief -> FRENUM_RELIEF_SURVEY_UNVERIFIED
    res_low = _make_guide_result(jaw_orientation="lower", thickness_mm=3.0)
    b_unv = fpe_step.evaluate_guide_result_frenum_palatal_qc(
        res_low,
        relief_structures=[_safe_frenum()],
        relief_survey_verified=False,
    )
    assert b_unv["jaw"] == "lower" and b_unv["jaw_source"] == "pipeline"
    assert b_unv["adapter_reasons"] == (
        "FRENUM_RELIEF_SURVEY_UNVERIFIED",
        "MENTAL_EMERGENCE_LANDMARK_ABSENT",
        "FLANGE_EDGE_THICKNESS_ASSUMED",
        "FLANGE_EXTENSION_DEPTH_ASSUMED",
    )
    assert "FRENUM_RELIEF_STRUCTURES_UNSURVEYED" not in b_unv["adapter_reasons"]
    _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_unv))


def test_05_opus_221_1_jaw_forgery_and_221_2_thickness_masking() -> None:
    # 221-1: mismatching jaw vs md["jaw_orientation"]["jaw"] -> JAW_MISMATCH_WITH_PIPELINE
    res_up = _make_guide_result(jaw_orientation="upper", thickness_mm=3.0)
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="JAW_MISMATCH_WITH_PIPELINE"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(
            res_up, jaw="lower", relief_structures=[_safe_frenum(), _safe_mental()], relief_survey_verified=True
        )
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="INVALID_JAW"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(res_up, jaw="anterior")

    # 221-1: jaw=="upper" with mental_nerve_emergence -> JAW_LANDMARK_MISMATCH
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="JAW_LANDMARK_MISMATCH"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(res_up, relief_structures=[_safe_mental()])

    # 221-1: jaw=="lower" with enforcing vibrating_line -> JAW_LANDMARK_MISMATCH
    res_low = _make_guide_result(jaw_orientation="lower", thickness_mm=3.0)
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="JAW_LANDMARK_MISMATCH"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(res_low, vibrating_line=_safe_vib(enforce=True))

    # 221-2: thin nominal gp["thickness_mm"] = 1.2 < 1.5 with omitted flange_edge_thickness_mm -> honest FAIL!
    res_thin = _make_guide_result(jaw_orientation="lower", thickness_mm=1.2)
    b_thin = fpe_step.evaluate_guide_result_frenum_palatal_qc(res_thin)
    assert b_thin["upstream_status"] == "FAIL"
    assert b_thin["status"] == "FAIL"
    assert b_thin["passed"] is False
    assert b_thin["flange_edge_thickness_assumed"] is True
    assert b_thin["flange_edge_thickness_source"] == "guide_parameters_thickness_mm"
    assert b_thin["qc"].flange_edge_thickness_mm == pytest.approx(1.2, abs=1e-12)
    assert "FLANGE_EDGE_TOO_THIN" in b_thin["failure_reasons"]
    assert "FLANGE_EDGE_THICKNESS_ASSUMED" in b_thin["failure_reasons"]
    lines_thin = _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_thin))
    assert lines_thin[0].startswith(f"{_FROZEN_TITLE_PREFIX}: FAIL ·")
    assert "bề dày thân máng danh định" in lines_thin[2]

    # 221-2: when thickness_mm key is absent from gp -> fall back to preset 2.0 + FLANGE_EDGE_THICKNESS_ASSUMED
    res_no_t = _make_guide_result(jaw_orientation="lower", include_thickness_key=False)
    b_no_t = fpe_step.evaluate_guide_result_frenum_palatal_qc(res_no_t)
    assert b_no_t["status"] == "UNKNOWN"
    assert b_no_t["flange_edge_thickness_source"] == "preset_assumed"
    assert b_no_t["qc"].flange_edge_thickness_mm == pytest.approx(2.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Upstream FAIL preservation (X-A), Anti-forgery (X-4), Verified PASS,
#    Drill-stop (221-4), NumPy duck-typing, SE(3), ReviewGraph, PHI, Tamper
# ---------------------------------------------------------------------------


def test_06_upstream_fail_x_a_anti_forgery_and_verified_pass() -> None:
    res_up = _make_guide_result(jaw_orientation="upper", thickness_mm=3.0)

    # Real upstream FAIL (posterior vibrating-line overextension + frenum impingement) -> 3 lines FAIL on line 1
    b_fail = fpe_step.evaluate_guide_result_frenum_palatal_qc(
        res_up,
        relief_structures=[_safe_frenum(y=-5.5)],  # 0.5 mm < 2.0 mm required
        vibrating_line=_safe_vib(y=2.0, enforce=True),  # box extends to y=+5.0 -> 3.0 mm overextension
        relief_survey_verified=False,
        vibrating_line_verified=False,
    )
    assert b_fail["upstream_status"] == "FAIL"
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert "FRENUM_IMPINGEMENT_VIOLATION" in b_fail["failure_reasons"]
    assert "POSTERIOR_VIBRATING_LINE_OVEREXTENSION" in b_fail["failure_reasons"]
    assert "FLANGE_EDGE_THICKNESS_ASSUMED" in b_fail["failure_reasons"]
    lines_fail = _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_fail))
    assert lines_fail[0].startswith(f"{_FROZEN_TITLE_PREFIX}: FAIL ·")
    assert "QC_UNAVAILABLE" not in lines_fail[0]
    assert "chưa xác minh" in lines_fail[2]

    # Open mesh -> MESH_TOPOLOGY_INVALID -> 3 lines FAIL on line 1 (never fallback!)
    v_box, f_box = _closed_box_mesh(-10.0, 10.0, -5.0, 5.0, -2.0, 2.0)
    res_open = _make_guide_result(verts=v_box, faces=f_box[:-2], jaw_orientation="upper")
    b_open = fpe_step.evaluate_guide_result_frenum_palatal_qc(res_open)
    assert b_open["status"] == "FAIL"
    assert b_open["failure_reasons"][0] == "MESH_TOPOLOGY_INVALID"
    lines_open = _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_open))
    assert lines_open[0].startswith(f"{_FROZEN_TITLE_PREFIX}: FAIL ·")

    # Anti-forgery (X-4)
    for bad_flag in (1, 0, np.bool_(True)):
        with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="INVALID_FLAG_TYPE"):
            fpe_step.evaluate_guide_result_frenum_palatal_qc(res_up, relief_survey_verified=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="INVALID_FLAG_TYPE"):
            fpe_step.evaluate_guide_result_frenum_palatal_qc(res_up, vibrating_line_verified=bad_flag)  # type: ignore[arg-type]

    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="VERIFIED_RELIEF_SURVEY_REQUIRED"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(res_up, relief_structures=None, relief_survey_verified=True)
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="VERIFIED_RELIEF_SURVEY_REQUIRED"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(res_up, relief_structures=[], relief_survey_verified=True)
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="VERIFIED_VIBRATING_LINE_REQUIRED"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(res_up, vibrating_line=None, vibrating_line_verified=True)
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="VERIFIED_VIBRATING_LINE_REQUIRED"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(
            res_up, vibrating_line=_safe_vib(enforce=False), vibrating_line_verified=True
        )

    # Verified chairside PASS (upper with dict + NumPy duck-typing, and lower)
    frenum_dict_np = {
        "relief_id": "FRN-UP-NP",
        "anatomy_kind": "labial_frenum",
        "points_lps": np.array([[-2.0, -10.0, 0.0], [2.0, -10.0, 0.0]], dtype=np.float64),
        "required_clearance_mm": np.float64(2.0),
    }
    vib_dict_np = {
        "plane_point_lps": np.array([0.0, 8.0, 0.0], dtype=np.float64),
        "anterior_normal_lps": np.array([0.0, -1.0, 0.0], dtype=np.float64),
        "enforce_posterior_limit": True,
    }
    b_up_pass = fpe_step.evaluate_guide_result_frenum_palatal_qc(
        res_up,
        jaw="maxilla",
        relief_structures=[frenum_dict_np],
        vibrating_line=vib_dict_np,
        flange_edge_thickness_mm=np.float64(2.2),
        flange_extension_depth_mm=np.int64(5),
        relief_survey_verified=True,
        vibrating_line_verified=True,
    )
    assert b_up_pass["status"] == "PASS" and b_up_pass["passed"] is True
    assert b_up_pass["adapter_reasons"] == () and b_up_pass["failure_reasons"] == ()
    assert b_up_pass["review_mode"] == "draft_ai" and b_up_pass["requires_doctor_confirmation"] is True
    lines_pass = _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_up_pass))
    assert lines_pass[0].startswith(f"{_FROZEN_TITLE_PREFIX}: PASS ·")

    # Reject np.bool_ scalar & bool array
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="INVALID_NUMERIC_TYPE"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(res_up, flange_edge_thickness_mm=np.bool_(True))
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="INVALID_VEC3"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(
            res_up,
            vibrating_line={"plane_point_lps": np.array([True, False, True]), "anterior_normal_lps": [0.0, -1.0, 0.0]},
        )

    res_low = _make_guide_result(jaw_orientation="lower")
    b_low_pass = fpe_step.evaluate_guide_result_frenum_palatal_qc(
        res_low,
        jaw="mandible",
        relief_structures=[_safe_frenum(), _safe_mental()],
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=6.0,
        relief_survey_verified=True,
    )
    assert b_low_pass["status"] == "PASS" and b_low_pass["passed"] is True


def test_07_drill_stop_se3_review_graph_phi_and_formatter_tamper() -> None:
    # Drill-stop detection (all 3 triggers: md key, provenance key, seat-without-source-seat)
    for kwargs in (
        {"drill_stop_md": True},
        {"drill_stop_prov": True},
        {"drill_stop_source_none": True},
    ):
        res_ds = _make_guide_result(jaw_orientation="upper", **kwargs)
        b_ds = fpe_step.evaluate_guide_result_frenum_palatal_qc(res_ds)
        assert b_ds["qc"] is None
        assert b_ds["diagnostics"]["status"] == "UNKNOWN"
        assert b_ds["upstream_status"] == "UNKNOWN"
        assert b_ds["status"] == "UNKNOWN" and b_ds["passed"] is False
        assert b_ds["adapter_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
        assert b_ds["failure_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
        json.dumps(b_ds["diagnostics"], allow_nan=False, ensure_ascii=False)
        lines_ds = _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_ds))
        assert "UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)" in lines_ds[0]

    # SE(3) 1000 mm invariance
    v0, f0 = _closed_box_mesh(-10.0, 10.0, -5.0, 5.0, -2.0, 2.0)
    rot = Rotation.from_euler("xyz", [27.0, -41.0, 113.0], degrees=True).as_matrix()
    t = np.array([620.0, -540.0, 570.0], dtype=np.float64)
    assert math.hypot(*t) > 950.0
    v1 = (v0 @ rot.T) + t[None, :]

    def _xform_pt(pt: tuple[float, float, float]) -> tuple[float, float, float]:
        q = rot @ np.asarray(pt, dtype=np.float64) + t
        return (float(q[0]), float(q[1]), float(q[2]))

    def _xform_dir(vec: tuple[float, float, float]) -> tuple[float, float, float]:
        q = rot @ np.asarray(vec, dtype=np.float64)
        return (float(q[0]), float(q[1]), float(q[2]))

    fr0 = _safe_frenum()
    vb0 = _safe_vib(y=8.0, enforce=True)
    fr1 = AnatomicalReliefPolylineSpec(fr0.relief_id, fr0.anatomy_kind, tuple(_xform_pt(p) for p in fr0.points_lps), fr0.required_clearance_mm)
    vb1 = VibratingLinePlaneSpec(_xform_pt(vb0.plane_point_lps), _xform_dir(vb0.anterior_normal_lps), True)
    p0 = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none")
    p1 = ImplantPlan("standard", 4.0, 10.0, _xform_pt(p0.platform_lps), _xform_dir(p0.axis_lps), "none")

    b0 = fpe_step.evaluate_guide_result_frenum_palatal_qc(
        _make_guide_result(verts=v0, faces=f0, jaw_orientation="upper", plans=[p0]),
        relief_structures=[fr0], vibrating_line=vb0,
        flange_edge_thickness_mm=2.1, flange_extension_depth_mm=5.0,
        relief_survey_verified=True, vibrating_line_verified=True,
    )
    b1 = fpe_step.evaluate_guide_result_frenum_palatal_qc(
        _make_guide_result(verts=v1, faces=f0, jaw_orientation="upper", plans=[p1]),
        relief_structures=[fr1], vibrating_line=vb1,
        flange_edge_thickness_mm=2.1, flange_extension_depth_mm=5.0,
        relief_survey_verified=True, vibrating_line_verified=True,
    )
    assert b0["status"] == b1["status"] == "PASS"
    assert b0["failure_reasons"] == b1["failure_reasons"] == ()
    assert b0["adapter_reasons"] == b1["adapter_reasons"] == ()
    assert abs(b0["qc"].min_frenum_clearance_mm - b1["qc"].min_frenum_clearance_mm) <= 1e-9
    assert abs(b0["qc"].posterior_palatal_overextension_mm - b1["qc"].posterior_palatal_overextension_mm) <= 1e-9

    # Read-only ReviewGraph & subclass/corrupt rejection
    rg = ReviewGraph()
    rg.add(Artifact("guide-frenum-221", "mesh"))
    snap = copy.deepcopy((rg.a, rg.log))
    b_rg = fpe_step.evaluate_guide_result_frenum_palatal_qc(
        _make_guide_result(jaw_orientation="lower"), review_graph=rg
    )
    assert b_rg["review_graph_attached"] is True and b_rg["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap

    hook_fired = False

    class _EvilRG(ReviewGraph):
        @property
        def log(self):  # type: ignore[override]
            nonlocal hook_fired
            hook_fired = True
            return []

    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(
            _make_guide_result(jaw_orientation="lower"), review_graph=_EvilRG()
        )
    assert hook_fired is False

    # Zero-echo PHI error paths
    secret_phi = "Nguyen Van An 0912345678"
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError) as ei:
        fpe_step.evaluate_guide_result_frenum_palatal_qc(_make_guide_result(), case_tag=secret_phi)
    assert secret_phi not in str(ei.value) and "0912345678" not in str(ei.value) and ei.value.__cause__ is None

    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError) as ei:
        fpe_step.evaluate_guide_result_frenum_palatal_qc(
            _make_guide_result(),
            relief_structures=[{"relief_id": secret_phi, "anatomy_kind": "labial_frenum", "points_lps": [[0, 0, 0], [1, 0, 0]], "required_clearance_mm": 2.0}],
        )
    assert secret_phi not in str(ei.value) and ei.value.__cause__ is None

    # Formatter fallback & tamper fail-closed (X-D)
    fb = fpe_step.format_frenum_palatal_extension_qc_status(None)
    _assert_clean_status(fb, expected_lines=1)
    assert "UNKNOWN (QC_UNAVAILABLE)" in fb
    assert fpe_step.format_frenum_palatal_extension_qc_status(b0, error_code="ANY_ERR") == fb

    base_unk = fpe_step.evaluate_guide_result_frenum_palatal_qc(_make_guide_result(jaw_orientation="upper"))
    tamper_cases = [
        {"status": "PASS", "passed": True},
        {"adapter_reasons": (), "failure_reasons": ()},  # X-D: cleared reasons with flags still False
        {"caller_attested_relief_survey": True},  # attestation with n_relief == 0
        {"caller_attested_vibrating_line": True},  # attestation with vib_enforced == False
        {"disclaimer_vi": "ESTIMATED HU 999"},
        {"review_mode": "approved"},
    ]
    for patch in tamper_cases:
        bad = copy.deepcopy(base_unk)
        bad.update(patch)
        assert fpe_step.format_frenum_palatal_extension_qc_status(bad) == fb

    desync = copy.deepcopy(b0)
    desync["diagnostics"]["status"] = "FAIL"
    assert fpe_step.format_frenum_palatal_extension_qc_status(desync) == fb


# ---------------------------------------------------------------------------
# 5. Genuine run_guide_pipeline & Real BlueSky Bundles (real_lower, real_upper)
# ---------------------------------------------------------------------------


def test_08_genuine_run_guide_pipeline_integration(tmp_path: Path) -> None:
    """End-to-end check on a genuine voxel-derived GuidePipelineResult from run_guide_pipeline."""
    v, f = box((3.0, 3.0, 4.0))
    v[:, 2] += 4.0
    cap = np.all(v[f, 2] == 8.0, axis=1)
    cp = tmp_path / "ios_close.json"
    src = json.loads(ios_close_default_preset_path().read_text(encoding="utf-8"))
    src["min_component_faces"] = 0
    cp.write_text(json.dumps(src), encoding="utf-8")

    gp_p = tmp_path / "guide_preset.json"
    geom = json.loads(GUIDE_PRESET_PATH.read_text(encoding="utf-8"))
    for k, val in (("guide.thickness_mm", 2.5), ("guide.offset_mm", 0.4)):
        geom["values"][k].update(value=val, source="test_v2_221 box integration")
    gp_p.write_text(json.dumps(geom), encoding="utf-8")

    rim = np.array([[-6.5, -6.5, 0.0], [6.5, -6.5, 0.0], [6.5, 6.5, 0.0], [-6.5, 6.5, 0.0]])
    imp = ImplantPlan("standard", 4.0, 10.0, (9.5, 0.0, 2.0), (0.0, 0.0, 1.0), "none")
    slv = SleeveInput(imp, SleeveSpec(3.0, 11.6, 8.0, 1.0), SleeveSeatSpec(6.2, 3.2, "coronal", 3.0))
    res = run_guide_pipeline(
        v,
        f[~cap],
        footprint_points_lps=rim,
        sleeves=(slv,),
        windows=(),
        settings=GuidePipelineSettings("upper", 0.0, 0.001, 0.45, 1e-6, 1.0),
        insertion_direction=(0.0, 0.0, 1.0),
        guide_preset_path=gp_p,
        ios_close_preset_path=cp,
        output_dir=tmp_path / "guide_out",
    )

    md_before = copy.deepcopy(res.metadata)
    t0 = perf_counter()
    b = fpe_step.evaluate_guide_result_frenum_palatal_qc(res, case_tag="pipe_box_221")
    elapsed_s = perf_counter() - t0
    print(f"\n[V2-221 genuine run_guide_pipeline] faces={len(res.guide.body.faces)} wall_s={elapsed_s:.3f}s")
    assert res.metadata == md_before
    assert b["jaw"] == "upper" and b["jaw_source"] == "pipeline"
    assert b["qc"].mesh_topology_valid is True
    assert b["status"] == "UNKNOWN"
    assert b["flange_edge_thickness_source"] == "guide_parameters_thickness_mm"
    _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b))

    # Mismatching jaw="lower" on genuine upper pipeline result must raise JAW_MISMATCH_WITH_PIPELINE
    with pytest.raises(fpe_step.FrenumPalatalExtensionStepError, match="JAW_MISMATCH_WITH_PIPELINE"):
        fpe_step.evaluate_guide_result_frenum_palatal_qc(res, jaw="lower")


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_09_real_bluesky_bundles_lower_and_upper(case_key: str) -> None:
    """Real BlueSky CBCT_LPS demo bundles (unmocked meshes + wall-clock timing per Opus 221-5)."""
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")

    ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
    v_ios = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    f_ios = np.asarray(ios_mesh.faces, dtype=np.int64)
    assert len(v_ios) >= 1000 and len(f_ios) >= 1000

    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    axis = (0.0, 0.0, -1.0) if jaw == "lower" else (0.0, 0.0, 1.0)
    lo = v_ios.min(axis=0)
    hi = v_ios.max(axis=0)
    mid = 0.5 * (lo + hi)
    span_x = float(hi[0] - lo[0])
    span_y = float(hi[1] - lo[1])
    assert span_x > 20.0 and span_y > 15.0

    # 1) Real unmocked open IOS scan wrapped in GuidePipelineResult -> honest FAIL (MESH_TOPOLOGY_INVALID)
    res_open = _make_guide_result(
        verts=v_ios,
        faces=f_ios,
        jaw_orientation=jaw,
        thickness_mm=2.5,
        plans=[ImplantPlan("standard", 4.0, 10.0, tuple(float(c) for c in mid), axis, "none")],
    )
    t_open0 = perf_counter()
    b_open = fpe_step.evaluate_guide_result_frenum_palatal_qc(res_open, case_tag=f"frenum_open_{case_key}")
    t_open = perf_counter() - t_open0
    assert b_open["status"] == "FAIL" and b_open["passed"] is False
    assert b_open["failure_reasons"][0] == "MESH_TOPOLOGY_INVALID"
    lines_open = _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_open))
    assert lines_open[0].startswith(f"{_FROZEN_TITLE_PREFIX}: FAIL ·")

    # 2) Closed arch-conforming flange mesh anchored on real CBCT_LPS IOS bounds (unmocked BVH check)
    gx0, gx1 = float(lo[0] + 0.15 * span_x), float(hi[0] - 0.15 * span_x)
    gy0, gy1 = float(lo[1] + 0.10 * span_y), float(hi[1] - 0.15 * span_y)
    gz0, gz1 = float(mid[2] - 2.0), float(mid[2] + 2.0)
    vg, fg = _closed_box_mesh(gx0, gx1, gy0, gy1, gz0, gz1)

    res_closed = _make_guide_result(
        verts=vg,
        faces=fg,
        jaw_orientation=jaw,
        thickness_mm=2.6,
        plans=[ImplantPlan("standard", 4.0, 10.0, tuple(float(c) for c in mid), axis, "none")],
    )
    md_before = copy.deepcopy(res_closed.metadata)
    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}-frenum-221", "mesh"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    # 2a) Default unmeasured -> honest UNKNOWN with jaw auto-derived from pipeline
    t_def0 = perf_counter()
    b_def = fpe_step.evaluate_guide_result_frenum_palatal_qc(
        res_closed, case_tag=f"frenum_def_{case_key}", review_graph=rg
    )
    t_def = perf_counter() - t_def0
    assert res_closed.metadata == md_before
    assert (rg.a, rg.log) == rg_snap
    assert b_def["jaw"] == jaw and b_def["jaw_source"] == "pipeline"
    assert b_def["qc"].mesh_topology_valid is True
    assert b_def["status"] == "UNKNOWN" and b_def["passed"] is False
    assert "FRENUM_RELIEF_STRUCTURES_UNSURVEYED" in b_def["adapter_reasons"]
    _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_def))

    # 2b) Verified PASS on real CBCT_LPS arch coordinates
    labial_safe = AnatomicalReliefPolylineSpec(
        relief_id=f"{case_key}_LAB",
        anatomy_kind="labial_frenum",
        points_lps=((float(mid[0] - 2.0), gy0 - 4.0, float(mid[2])), (float(mid[0] + 2.0), gy0 - 4.0, float(mid[2]))),
        required_clearance_mm=2.0,
    )
    if jaw == "lower":
        extra_safe = AnatomicalReliefPolylineSpec(
            relief_id=f"{case_key}_MNT",
            anatomy_kind="mental_nerve_emergence",
            points_lps=((gx0 - 5.0, float(mid[1] - 2.0), float(mid[2])), (gx0 - 5.0, float(mid[1] + 2.0), float(mid[2]))),
            required_clearance_mm=3.0,
        )
        vib_safe = None
        vib_ver = False
    else:
        extra_safe = AnatomicalReliefPolylineSpec(
            relief_id=f"{case_key}_HAM",
            anatomy_kind="hamular_notch",
            points_lps=((gx1 + 4.0, gy1, gz0), (gx1 + 4.0, gy1, gz1)),
            required_clearance_mm=2.0,
        )
        vib_safe = VibratingLinePlaneSpec(
            plane_point_lps=(float(mid[0]), gy1 + 2.0, float(mid[2])),
            anterior_normal_lps=(0.0, -1.0, 0.0),
            enforce_posterior_limit=True,
        )
        vib_ver = True

    t_pass0 = perf_counter()
    b_pass = fpe_step.evaluate_guide_result_frenum_palatal_qc(
        res_closed,
        relief_structures=[labial_safe, extra_safe],
        vibrating_line=vib_safe,
        flange_edge_thickness_mm=2.2,
        flange_extension_depth_mm=6.0,
        relief_survey_verified=True,
        vibrating_line_verified=vib_ver,
        case_tag=f"frenum_pass_{case_key}",
        review_graph=rg,
    )
    t_pass = perf_counter() - t_pass0
    assert b_pass["status"] == "PASS" and b_pass["passed"] is True
    assert b_pass["qc"].min_frenum_clearance_mm == pytest.approx(4.0, abs=1e-9)
    assert (rg.a, rg.log) == rg_snap
    lines_pass = _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_pass))
    assert lines_pass[0].startswith(f"{_FROZEN_TITLE_PREFIX}: PASS ·")

    # 2c) Geometric FAIL preserved on real arch coordinates
    if jaw == "lower":
        mnt_bad = AnatomicalReliefPolylineSpec(
            relief_id=f"{case_key}_MNT_BAD",
            anatomy_kind="mental_nerve_emergence",
            points_lps=((gx0 - 1.0, float(mid[1] - 2.0), float(mid[2])), (gx0 - 1.0, float(mid[1] + 2.0), float(mid[2]))),
            required_clearance_mm=3.0,
        )
        b_bad = fpe_step.evaluate_guide_result_frenum_palatal_qc(
            res_closed, relief_structures=[labial_safe, mnt_bad], case_tag=f"frenum_bad_{case_key}"
        )
        assert b_bad["status"] == "FAIL" and "MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION" in b_bad["failure_reasons"]
    else:
        vib_bad = VibratingLinePlaneSpec(
            plane_point_lps=(float(mid[0]), gy1 - 3.0, float(mid[2])),
            anterior_normal_lps=(0.0, -1.0, 0.0),
            enforce_posterior_limit=True,
        )
        b_bad = fpe_step.evaluate_guide_result_frenum_palatal_qc(
            res_closed, relief_structures=[labial_safe, extra_safe], vibrating_line=vib_bad, case_tag=f"frenum_bad_{case_key}"
        )
        assert b_bad["status"] == "FAIL" and "POSTERIOR_VIBRATING_LINE_OVEREXTENSION" in b_bad["failure_reasons"]
    lines_bad = _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_bad))
    assert lines_bad[0].startswith(f"{_FROZEN_TITLE_PREFIX}: FAIL ·")

    # 2d) Drill-stop on real arch -> non-raising UNKNOWN
    res_ds = _make_guide_result(
        verts=vg, faces=fg, jaw_orientation=jaw, drill_stop_md=True, drill_stop_source_none=True,
        plans=[ImplantPlan("standard", 4.0, 10.0, tuple(float(c) for c in mid), axis, "none")],
    )
    b_ds = fpe_step.evaluate_guide_result_frenum_palatal_qc(res_ds, case_tag=f"frenum_ds_{case_key}")
    assert b_ds["status"] == "UNKNOWN" and b_ds["failure_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    _assert_clean_status(fpe_step.format_frenum_palatal_extension_qc_status(b_ds))

    print(
        f"\n[V2-221 {case_key}] ios_faces={len(f_ios)} open_ios_s={t_open:.3f}s "
        f"closed_def_s={t_def:.3f}s closed_pass_s={t_pass:.3f}s"
    )

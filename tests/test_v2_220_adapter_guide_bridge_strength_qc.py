"""Wave 27 Slice 7 (#220 ADAPTER-GUIDE-BRIDGE-STRENGTH-QC): Pure-Python chairside adapter,
hardened zero-echo preset loader, stepped-lip / stepped-seat / drill-stop safeguards &
Vietnamese status formatter for V2-167 surgical guide bridge strength & cantilever wing QC.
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
from ivn.guide_bridge_strength_qc import (  # noqa: E402
    DistalCantileverWingSpec,
    GuideBridgeStrengthThresholds,
    GuideResinMechanicsSpec,
)
from ivn.guide_pipeline import GuidePipelineResult  # noqa: E402
from ivn.guide_window import GuideWindowResult  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import guide_bridge_strength_step as gbs_step  # noqa: E402
from ImplantVNLib.logic import real_sample, reg_step  # noqa: E402

_STEP_PATH = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_bridge_strength_step.py"
_PRESET_PATH = _REPO_ROOT / "config" / "presets" / "guide_bridge_strength_qc_ivn.json"
_FROZEN_TITLE = "QC cầu nối nhựa giữa ống dẫn và cánh vươn tự do của máng hướng dẫn"
_FROZEN_TAIL = "ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận"


def _valid_preset_dict() -> dict:
    return json.loads(_PRESET_PATH.read_text(encoding="utf-8"))


def _verified_resin() -> GuideResinMechanicsSpec:
    return GuideResinMechanicsSpec("SG_RESIN_LOT_A1", 2600.0, 85.0)


def _compliant_wing(
    anchor: tuple[float, float, float] = (0.0, 0.0, 0.0),
    loaded: tuple[float, float, float] = (8.0, 0.0, 0.0),
) -> DistalCantileverWingSpec:
    return DistalCantileverWingSpec(
        wing_id="WING-DIST-1",
        anchor_fulcrum_lps=anchor,
        loaded_sleeve_lps=loaded,
        wing_width_mm=8.0,
        wing_thickness_mm=4.0,
        axial_drill_load_n=10.0,
        supporting_tooth_count=3,
        has_mucosa_stop_or_pin=False,
    )


def _failing_wing(
    anchor: tuple[float, float, float] = (0.0, 0.0, 0.0),
    loaded: tuple[float, float, float] = (18.0, 0.0, 0.0),
) -> DistalCantileverWingSpec:
    return DistalCantileverWingSpec(
        wing_id="WING-OVERLOAD-1",
        anchor_fulcrum_lps=anchor,
        loaded_sleeve_lps=loaded,
        wing_width_mm=5.0,
        wing_thickness_mm=2.0,
        axial_drill_load_n=35.0,
        supporting_tooth_count=1,
        has_mucosa_stop_or_pin=False,
    )


def _assert_clean_status(status_txt: str, *, expected_lines: int = 3) -> list[str]:
    assert "/" not in status_txt
    assert "\\" not in status_txt
    assert "\u00b5" not in status_txt
    assert "\u03bc" not in status_txt
    assert ("cali" + "brated") not in status_txt.lower()
    lines = status_txt.splitlines()
    assert len(lines) == expected_lines
    assert lines[0].startswith(f"{_FROZEN_TITLE}: ")
    assert lines[0].endswith(f" · {_FROZEN_TAIL}")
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
    offset_mm: float = 0.05,
    spacing_mm: float = 0.25,
    bore_gap_mm: float = 0.2,
    include_sleeve_sources: bool = True,
    drill_stop_key: bool = False,
    drill_stop_provenance: bool = False,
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
        checks={"min_thickness_mm": thickness_mm},
    )
    prov: dict = {}
    if drill_stop_provenance:
        prov["drill_stop"] = {"verified": True}
    gw = GuideWindowResult(body=body, windows=(), seats=seat_tuple, provenance=prov)
    md: dict = {
        "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "status": "ESTIMATED",
        "frame": "CBCT_LPS",
        "units": "mm",
        "guide_parameters": copy.deepcopy(params),
        "sleeves": [asdict(pl) for pl in placements],
        "mesh_sha256": "a" * 64,
        "prepared_digest": "b" * 64,
        "guide_preset": "/secret/path/CANARY_PRESET_220.json",
        "footprint_points_lps": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    }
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


def _two_sleeve_guide(
    *,
    center_dist_mm: float = 12.0,
    outer_d: float = 5.0,
    lip: LipSpec | None = None,
    seated: bool = False,
    drill_stop_key: bool = False,
    drill_stop_provenance: bool = False,
    drill_stop_source_none: bool = False,
) -> GuidePipelineResult:
    half = 0.5 * center_dist_mm
    p1 = ImplantPlan("standard", 4.0, 10.0, (-half, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    p2 = ImplantPlan("standard", 4.0, 10.0, (half, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    slv = SleeveSpec(
        inner_diameter_mm=3.0,
        outer_diameter_mm=outer_d,
        height_mm=5.0,
        offset_mm=4.0,
        lip=lip,
    )
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 2.0) if seated else None
    return _make_guide_result(
        plans=[p1, p2],
        sleeves=[slv, slv],
        seats=[seat, seat],
        drill_stop_key=drill_stop_key,
        drill_stop_provenance=drill_stop_provenance,
        drill_stop_source_none=drill_stop_source_none,
    )


def _one_sleeve_guide(
    *,
    seated: bool = False,
    drill_stop_key: bool = False,
    drill_stop_provenance: bool = False,
    drill_stop_source_none: bool = False,
) -> GuidePipelineResult:
    p1 = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    slv = SleeveSpec(inner_diameter_mm=3.0, outer_diameter_mm=5.0, height_mm=5.0, offset_mm=4.0, lip=None)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 2.0) if seated else None
    return _make_guide_result(
        plans=[p1],
        sleeves=[slv],
        seats=[seat],
        drill_stop_key=drill_stop_key,
        drill_stop_provenance=drill_stop_provenance,
        drill_stop_source_none=drill_stop_source_none,
    )


def _transform_guide_and_wings(
    base: GuidePipelineResult,
    wings: tuple[DistalCantileverWingSpec, ...],
    tf: np.ndarray,
) -> tuple[GuidePipelineResult, tuple[DistalCantileverWingSpec, ...]]:
    r = tf[:3, :3]
    t = tf[:3, 3]
    md = copy.deepcopy(base.metadata)
    for s_md in md["sleeves"]:
        for pt_key in ("platform_lps", "bottom_center_lps", "top_center_lps", "reference_point_lps"):
            v = r @ np.asarray(s_md[pt_key], dtype=np.float64) + t
            s_md[pt_key] = tuple(float(c) for c in v)
        ax = r @ np.asarray(s_md["axis_lps"], dtype=np.float64)
        s_md["axis_lps"] = tuple(float(c) for c in ax)
    res_tf = GuidePipelineResult(
        guide=base.guide,
        stl_path=base.stl_path,
        metadata_path=base.metadata_path,
        metadata=md,
    )
    wings_tf = tuple(
        DistalCantileverWingSpec(
            wing_id=w.wing_id,
            anchor_fulcrum_lps=tuple(float(c) for c in (r @ np.asarray(w.anchor_fulcrum_lps) + t)),
            loaded_sleeve_lps=tuple(float(c) for c in (r @ np.asarray(w.loaded_sleeve_lps) + t)),
            wing_width_mm=w.wing_width_mm,
            wing_thickness_mm=w.wing_thickness_mm,
            axial_drill_load_n=w.axial_drill_load_n,
            supporting_tooth_count=w.supporting_tooth_count,
            has_mucosa_stop_or_pin=w.has_mucosa_stop_or_pin,
        )
        for w in wings
    )
    return res_tf, wings_tf


def _collect_top_bindings(tree: ast.Module) -> list[str]:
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
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.append(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.append(alias.asname or alias.name)
    return names


# ---------------------------------------------------------------------------
# 1. Append-Only, Py3.9 AST Hygiene & Unregistered Standalone Load (X-2, X-3, X-B, T-1)
# ---------------------------------------------------------------------------


_BASE_1599_SHA256 = "eea24fa0fbe3b5d3240db9d3892bc25811b5ebf7f1cd5c987afebc44e8c4e2a9"


def test_append_only_ast_hygiene_and_unregistered_standalone_load(monkeypatch: pytest.MonkeyPatch) -> None:
    cur_bytes = _STEP_PATH.read_bytes().replace(b"\r\n", b"\n")
    lines = cur_bytes.splitlines(keepends=True)
    assert len(lines) > 1599
    base_bytes = b"".join(lines[:1599])
    assert hashlib.sha256(base_bytes).hexdigest() == _BASE_1599_SHA256, (
        "Lines 1..1599 MUST remain byte-identical to 876ea66b"
    )

    step_src = cur_bytes.decode("utf-8")
    base_src = base_bytes.decode("utf-8")
    appended_src = step_src[len(base_src) :]
    test_src = Path(__file__).resolve().read_text(encoding="utf-8")

    # Py3.9 AST clean
    step_tree = ast.parse(step_src, filename=str(_STEP_PATH), feature_version=(3, 9))
    base_tree = ast.parse(base_src, filename=str(_STEP_PATH), feature_version=(3, 9))
    ast.parse(test_src, filename=str(Path(__file__).resolve()), feature_version=(3, 9))

    # Hard raw-substring bans & no re in module dict
    assert "import re" not in step_src
    assert "re.compile" not in step_src
    assert "re" not in gbs_step.__dict__
    assert ("cali" + "brated") not in appended_src.lower()

    # T-1: Pre-existing top-level names subset of new names, 0 duplicate bindings, _a220_ prefix
    base_names = _collect_top_bindings(base_tree)
    cur_names = _collect_top_bindings(step_tree)
    assert len(cur_names) == len(set(cur_names)), "Duplicate top-level AST bindings found"
    assert set(base_names).issubset(set(cur_names))
    pub_exports = {
        "DEFAULT_GUIDE_BRIDGE_STRENGTH_QC_PRESET",
        "GuideBridgeStrengthQCPreset",
        "load_guide_bridge_strength_qc_preset",
        "evaluate_guide_result_bridge_strength_qc",
        "format_guide_bridge_strength_qc_status",
    }
    new_names = [n for n in cur_names if n not in set(base_names)]
    assert all(n in pub_exports or n.startswith("_a220_") for n in new_names)
    for pub in pub_exports:
        assert pub in gbs_step.__all__
        assert hasattr(gbs_step, pub)

    # Zero Slicer/Qt/VTK imports or re imports
    for node in ast.walk(step_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in {"re", "slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            if node.module:
                root = node.module.split(".")[0]
                assert root not in {"re", "slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"}

    # X-2 & X-B: Unregistered spec_from_file_location load (absent from sys.modules before & after)
    unreg_name = "_standalone_gbs_220_unregistered"
    assert unreg_name not in sys.modules
    spec_il = importlib.util.spec_from_file_location(unreg_name, _STEP_PATH)
    assert spec_il is not None and spec_il.loader is not None
    mod = importlib.util.module_from_spec(spec_il)
    spec_il.loader.exec_module(mod)
    assert unreg_name not in sys.modules
    assert "re" not in mod.__dict__

    p1 = mod.load_guide_bridge_strength_qc_preset()
    p2 = mod.load_guide_bridge_strength_qc_preset()
    assert p1.preset_id == "guide_bridge_strength_qc_ivn_v1"
    assert p1 == p2 and hash(p1) == hash(p2) and p1 != object()
    assert "GuideBridgeStrengthQCPreset(" in repr(p1)
    assert not hasattr(p1, "__dict__")
    with pytest.raises(AttributeError):
        p1.preset_id = "mutated"
    with pytest.raises(AttributeError):
        del p1.preset_id
    with pytest.raises(TypeError):
        type("SubPreset", (mod.GuideBridgeStrengthQCPreset,), {})

    res = _two_sleeve_guide()
    b_unreg = mod.evaluate_guide_result_bridge_strength_qc(res)
    assert b_unreg["status"] == "UNKNOWN"
    _assert_clean_status(mod.format_guide_bridge_strength_qc_status(b_unreg))

    # Post-import monkeypatch resilience
    import ivn.guide_bridge_strength_qc as core_mod
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(core_mod, "evaluate_guide_bridge_strength_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")
    b_mp = gbs_step.evaluate_guide_result_bridge_strength_qc(res)
    assert b_mp["status"] == "UNKNOWN"
    with pytest.raises(gbs_step.GuideBridgeStrengthStepError):
        gbs_step.evaluate_guide_result_bridge_strength_qc(res, case_tag="850 HU")


# ---------------------------------------------------------------------------
# 2. Preset Schema & Hardened Zero-Echo Loader (X-1, X-C)
# ---------------------------------------------------------------------------


def test_preset_schema_and_hardened_zero_echo_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert gbs_step.DEFAULT_GUIDE_BRIDGE_STRENGTH_QC_PRESET == _PRESET_PATH
    assert _PRESET_PATH.is_file()
    raw = _valid_preset_dict()
    assert len(raw) == 11
    assert set(raw.keys()) == gbs_step._a220_PRESET_TOP_KEYS

    preset = gbs_step.load_guide_bridge_strength_qc_preset()
    assert preset.schema_version == 1
    assert preset.preset_id == "guide_bridge_strength_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.thresholds == GuideBridgeStrengthThresholds(1.2, 12.0, 0.15, 0.50, 0.35, 2)
    assert preset.assumed_resin_code == "DRAFT_GUIDE_RESIN_UNVERIFIED"
    assert preset.assumed_flexural_modulus_mpa == 2200.0
    assert preset.assumed_flexural_strength_mpa == 75.0
    assert preset.assumed_implant_length_mm == 11.5

    # Reject bytes / bytes-PathLike / empty path
    class _BytesPath:
        def __fspath__(self) -> bytes:
            return b"/secret/bytes_canary.json"

    for bad_path, code in (
        (b"/secret/raw_bytes.json", "INVALID_PRESET_PATH"),
        (_BytesPath(), "INVALID_PRESET_PATH"),
        ("   ", "EMPTY_PRESET_PATH"),
        (123, "INVALID_PRESET_PATH"),
    ):
        with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc:
            gbs_step.load_guide_bridge_strength_qc_preset(bad_path)  # type: ignore[arg-type]
        assert code in str(exc.value)
        assert "secret" not in str(exc.value)

    # Leaf symlink & parent-directory symlink rejected with zero path echo
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "preset_canary_secret.json"
    real_file.write_text(json.dumps(raw), encoding="utf-8")

    leaf_link = tmp_path / "leaf_secret_link.json"
    leaf_link.symlink_to(real_file)
    with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc:
        gbs_step.load_guide_bridge_strength_qc_preset(leaf_link)
    assert "SYMLINK_PATH_REJECTED" in str(exc.value)
    assert "canary" not in str(exc.value) and "secret" not in str(exc.value)

    dir_link = tmp_path / "parent_secret_link"
    dir_link.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc:
        gbs_step.load_guide_bridge_strength_qc_preset(dir_link / "preset_canary_secret.json")
    assert "SYMLINK_PATH_REJECTED" in str(exc.value)
    assert "secret" not in str(exc.value)

    # Size cap > 65536 bytes
    big_file = tmp_path / "too_big.json"
    big_file.write_text(" " * 65537, encoding="utf-8")
    with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc:
        gbs_step.load_guide_bridge_strength_qc_preset(big_file)
    assert "PRESET_FILE_TOO_LARGE" in str(exc.value)

    # TOCTOU inode swap between lstat and fstat
    orig_fstat = os.fstat

    def _fake_fstat(fd: int) -> object:
        st = orig_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_size=st.st_size,
            st_dev=st.st_dev,
            st_ino=st.st_ino + 999999,
        )

    monkeypatch.setattr(os, "fstat", _fake_fstat)
    with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc:
        gbs_step.load_guide_bridge_strength_qc_preset(real_file)
    assert "INVALID_FILE_DESCRIPTOR" in str(exc.value)
    monkeypatch.undo()

    # Strict JSON parser: dup key, NaN, Infinity, bool, -0.0, float-for-int, extra key
    bad_json_texts = [
        '{"schema_version": 1, "schema_version": 1}',
        json.dumps(raw).replace("75.0", "NaN"),
        json.dumps(raw).replace("75.0", "Infinity"),
        json.dumps(raw).replace("75.0", "-0.0"),
    ]
    for idx, text in enumerate(bad_json_texts):
        p = tmp_path / f"bad_syntax_{idx}.json"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(gbs_step.GuideBridgeStrengthStepError):
            gbs_step.load_guide_bridge_strength_qc_preset(p)

    # Mutated structured payloads (bool numeric, float-for-int, extra key, F06/PHI disclaimer)
    bad_payloads: list[dict] = []
    d_bool = copy.deepcopy(raw)
    d_bool["parameters"]["min_inter_sleeve_bridge_wall_mm"] = True
    bad_payloads.append(d_bool)

    d_float_int = copy.deepcopy(raw)
    d_float_int["parameters"]["min_supporting_teeth_for_free_end"] = 2.0
    bad_payloads.append(d_float_int)

    d_extra = copy.deepcopy(raw)
    d_extra["bypass_flag"] = True
    bad_payloads.append(d_extra)

    for poison in (
        "Bad slash / here",
        "Bad backslash \\ here",
        "Micro \u00b5m",
        "Greek \u03bcm",
        "Value 850 HU",
        "Bone density GV 600",
        "Use " + "cali" + "brated resin",
        "mật độ xương D2",
        "PatientName Nguyen Van A",
        "StudyInstanceUID",
    ):
        d_disc = copy.deepcopy(raw)
        d_disc["disclaimer_vi"] = poison
        bad_payloads.append(d_disc)

    d_pid = copy.deepcopy(raw)
    d_pid["preset_id"] = "PatientName"
    bad_payloads.append(d_pid)

    for idx, payload in enumerate(bad_payloads):
        p = tmp_path / f"bad_struct_{idx}.json"
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc:
            gbs_step.load_guide_bridge_strength_qc_preset(p)
        assert exc.value.__cause__ is None
        assert "Nguyen Van A" not in str(exc.value)
        assert "StudyInstanceUID" not in str(exc.value)


# ---------------------------------------------------------------------------
# 3. Core Verdicts, Anti-Forgery, Rule-5 Downgrade & T-2 (X-4, X-5, T-2)
# ---------------------------------------------------------------------------


def test_default_unknown_antiforgery_verified_pass_and_t2() -> None:
    res = _two_sleeve_guide(center_dist_mm=12.0, outer_d=5.0, seated=False)
    md_before = copy.deepcopy(res.metadata)

    # Default unmeasured call -> honest UNKNOWN while upstream diagnostics PASS is preserved
    b_def = gbs_step.evaluate_guide_result_bridge_strength_qc(res)
    assert res.metadata == md_before
    assert b_def["upstream_status"] == "PASS"
    assert b_def["diagnostics"]["status"] == "PASS"
    assert b_def["status"] == "UNKNOWN"
    assert b_def["passed"] is False
    assert b_def["adapter_reasons"] == (
        "RESIN_MECHANICS_UNVERIFIED",
        "DRILL_REACH_TO_APEX_ASSUMED",
        "CANTILEVER_WINGS_UNSURVEYED",
    )
    assert b_def["failure_reasons"] == b_def["adapter_reasons"]
    json.dumps(b_def["diagnostics"], allow_nan=False, ensure_ascii=False)
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_def))

    # Zero metadata echo of sensitive keys
    serialized = json.dumps(
        {k: v for k, v in b_def.items() if k != "qc"}, allow_nan=False, ensure_ascii=False
    )
    for canary in ("a" * 64, "b" * 64, "CANARY_PRESET_220", "footprint_points_lps"):
        assert canary not in serialized

    # X-4 anti-forgery: non-bool flag & verified=True without verified_resin
    with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc_nb:
        gbs_step.evaluate_guide_result_bridge_strength_qc(
            res, verified_resin=_verified_resin(), resin_mechanics_verified=1  # type: ignore[arg-type]
        )
    assert "INVALID_FLAG_TYPE" in str(exc_nb.value)

    with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc_vf:
        gbs_step.evaluate_guide_result_bridge_strength_qc(res, resin_mechanics_verified=True)
    assert "VERIFIED_RESIN_SPEC_REQUIRED" in str(exc_vf.value)

    # T-2: Surveyed zero-wing guide (cantilever_wings=()) with implant_lengths_mm=None -> PASS!
    b_pass_zero_wing = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res,
        verified_resin={
            "resin_code": "SG_RESIN_DICT",
            "flexural_modulus_mpa": 2600.0,
            "flexural_strength_mpa": 85.0,
        },
        resin_mechanics_verified=True,
        cantilever_wings=(),
    )
    assert b_pass_zero_wing["status"] == "PASS"
    assert b_pass_zero_wing["passed"] is True
    assert b_pass_zero_wing["drill_reach_assumed"] is False
    assert b_pass_zero_wing["adapter_reasons"] == ()
    assert b_pass_zero_wing["failure_reasons"] == ()
    assert b_pass_zero_wing["review_mode"] == "draft_ai"
    assert b_pass_zero_wing["requires_doctor_confirmation"] is True
    assert b_pass_zero_wing["qc"].mechanical_test_verified is False
    lines_p = _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_pass_zero_wing))
    assert f"{_FROZEN_TITLE}: PASS ·" in lines_p[0]

    # T-2 converse: When a wing IS present and implant_lengths_mm=None -> DRILL_REACH_TO_APEX_ASSUMED
    wing = _compliant_wing()
    b_wing_assumed = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        cantilever_wings=[wing],
    )
    assert b_wing_assumed["status"] == "UNKNOWN"
    assert b_wing_assumed["drill_reach_assumed"] is True
    assert b_wing_assumed["adapter_reasons"] == ("DRILL_REACH_TO_APEX_ASSUMED",)

    # Providing explicit implant_lengths_mm with compliant wing -> PASS
    b_wing_pass = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        cantilever_wings=[asdict(wing)],
        implant_lengths_mm=[10.0, 10.0],
    )
    assert b_wing_pass["status"] == "PASS"
    assert b_wing_pass["passed"] is True
    assert b_wing_pass["adapter_reasons"] == ()
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_wing_pass))


# ---------------------------------------------------------------------------
# 4. Upstream FAIL Preservation, 220-1..220-4 & Single-Sleeve Safeguards
# ---------------------------------------------------------------------------


def test_upstream_fail_and_opus_220_1_to_220_4_rules() -> None:
    # X-A & X-5: Real upstream FAIL (crowded sleeves) -> FAIL preserved, 3 lines with FAIL on line 1
    res_crowded = _two_sleeve_guide(center_dist_mm=5.5, outer_d=5.0, seated=False)
    b_fail = gbs_step.evaluate_guide_result_bridge_strength_qc(res_crowded)
    assert b_fail["upstream_status"] == "FAIL"
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert "INTER_SLEEVE_BRIDGE_TOO_THIN" in b_fail["failure_reasons"]
    lines_fail = _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_fail), expected_lines=3)
    assert lines_fail[0].startswith(f"{_FROZEN_TITLE}: FAIL ·")
    assert "chưa xác minh cơ tính nhựa in" in lines_fail[2]

    # Overloaded distal wing -> FAIL preserved with 3 lines
    res_wide = _two_sleeve_guide(center_dist_mm=12.0, outer_d=5.0, seated=False)
    b_wing_fail = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_wide,
        cantilever_wings=[_failing_wing()],
    )
    assert b_wing_fail["status"] == "FAIL"
    assert "CANTILEVER_WING_SPAN_EXCEEDED" in b_wing_fail["failure_reasons"]
    lines_wf = _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_wing_fail), expected_lines=3)
    assert lines_wf[0].startswith(f"{_FROZEN_TITLE}: FAIL ·")

    # 220-1 (P1): 2 seated sleeves with body PASS -> UNKNOWN (STEPPED_SEAT_CAVITY_NOT_MODELED)
    res_seated_wide = _two_sleeve_guide(center_dist_mm=14.0, outer_d=5.0, seated=True)
    b_seated = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_seated_wide,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        cantilever_wings=(),
    )
    assert b_seated["upstream_status"] == "PASS"
    assert b_seated["status"] == "UNKNOWN"
    assert b_seated["passed"] is False
    assert b_seated["stepped_seat_detected"] is True
    assert b_seated["adapter_reasons"] == ("STEPPED_SEAT_CAVITY_NOT_MODELED",)
    assert b_seated["failure_reasons"] == ("STEPPED_SEAT_CAVITY_NOT_MODELED",)
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_seated))

    # 220-1: 2 seated sleeves with body FAIL -> FAIL preserved
    res_seated_close = _two_sleeve_guide(center_dist_mm=5.5, outer_d=5.0, seated=True)
    b_seated_fail = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_seated_close,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        cantilever_wings=(),
    )
    assert b_seated_fail["status"] == "FAIL"
    assert "INTER_SLEEVE_BRIDGE_TOO_THIN" in b_seated_fail["failure_reasons"]
    assert "STEPPED_SEAT_CAVITY_NOT_MODELED" in b_seated_fail["failure_reasons"]

    # 220-2: Stepped lip sandwich: body PASS (7.0-5.0=2.0 >= 1.2) + lip-bounding FAIL (7.0-7.0=0.0 < 1.2) -> UNKNOWN
    res_lip_ambig = _two_sleeve_guide(
        center_dist_mm=7.0, outer_d=5.0, lip=LipSpec(7.0, 1.0), seated=False
    )
    b_lip_unk = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_lip_ambig,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        cantilever_wings=(),
    )
    assert b_lip_unk["upstream_status"] == "PASS"
    assert b_lip_unk["status"] == "UNKNOWN"
    assert b_lip_unk["lip_clearance_ambiguous"] is True
    assert b_lip_unk["adapter_reasons"] == ("STEPPED_LIP_HOUSING_CLEARANCE_AMBIGUOUS",)
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_lip_unk))

    # 220-2 inverse: body FAIL + lip-bounding FAIL -> FAIL (NOT UNKNOWN!)
    res_lip_both_fail = _two_sleeve_guide(
        center_dist_mm=5.5, outer_d=5.0, lip=LipSpec(7.0, 1.0), seated=False
    )
    b_lip_fail = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_lip_both_fail,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        cantilever_wings=(),
    )
    assert b_lip_fail["upstream_status"] == "FAIL"
    assert b_lip_fail["status"] == "FAIL"
    assert b_lip_fail["lip_clearance_ambiguous"] is False
    assert "INTER_SLEEVE_BRIDGE_TOO_THIN" in b_lip_fail["failure_reasons"]

    # 220-3: n_sleeves > 32 rejected with static TOO_MANY_SLEEVES before construction
    plans_33 = [
        ImplantPlan("standard", 4.0, 10.0, (float(i * 10), 0.0, 0.0), (0.0, 0.0, -1.0), "none")
        for i in range(33)
    ]
    slv = SleeveSpec(3.0, 5.0, 5.0, 4.0, None)
    res_33 = _make_guide_result(plans=plans_33, sleeves=[slv] * 33, seats=[None] * 33)
    with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc_33:
        gbs_step.evaluate_guide_result_bridge_strength_qc(res_33)
    assert "TOO_MANY_SLEEVES" in str(exc_33.value)
    assert exc_33.value.__cause__ is None

    # 220-4: Drill-stop detector covers md["drill_stop"], guide.provenance["drill_stop"], & seat-without-source-seat
    for ds_res in (
        _two_sleeve_guide(seated=True, drill_stop_key=True),
        _two_sleeve_guide(seated=True, drill_stop_provenance=True),
        _two_sleeve_guide(seated=True, drill_stop_source_none=True),
    ):
        b_ds = gbs_step.evaluate_guide_result_bridge_strength_qc(ds_res)
        assert b_ds["status"] == "UNKNOWN"
        assert b_ds["passed"] is False
        assert b_ds["qc"] is None and b_ds["diagnostics"] is None
        assert b_ds["drill_stop_detected"] is True
        assert b_ds["failure_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
        lines_ds = _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_ds))
        assert "UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)" in lines_ds[0]

    # Single-sleeve zero-wing -> non-raising early UNKNOWN; single-sleeve WITH wing -> evaluated
    res_1 = _one_sleeve_guide(seated=False)
    b_1_unsurv = gbs_step.evaluate_guide_result_bridge_strength_qc(res_1)
    assert b_1_unsurv["status"] == "UNKNOWN"
    assert b_1_unsurv["qc"] is None and b_1_unsurv["diagnostics"] is None
    assert b_1_unsurv["failure_reasons"] == (
        "SINGLE_SLEEVE_NO_INTER_SLEEVE_BRIDGE",
        "CANTILEVER_WINGS_UNSURVEYED",
    )
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_1_unsurv))

    b_1_zero = gbs_step.evaluate_guide_result_bridge_strength_qc(res_1, cantilever_wings=())
    assert b_1_zero["status"] == "UNKNOWN"
    assert b_1_zero["failure_reasons"] == ("SINGLE_SLEEVE_NO_INTER_SLEEVE_BRIDGE",)
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_1_zero))

    b_1_wing = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_1,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        cantilever_wings=[_compliant_wing()],
        implant_lengths_mm=[10.0],
    )
    assert b_1_wing["status"] == "PASS"
    assert b_1_wing["passed"] is True
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_1_wing))

    # Endpoint consistency rejection
    res_bad_ep = _two_sleeve_guide()
    res_bad_ep.metadata["sleeves"][0]["top_center_lps"] = (0.0, 0.0, 99.0)
    with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc_ep:
        gbs_step.evaluate_guide_result_bridge_strength_qc(res_bad_ep)
    assert "INCONSISTENT_SLEEVE_ENDPOINTS" in str(exc_ep.value)


# ---------------------------------------------------------------------------
# 5. NumPy Duck-Typing, SE(3) Invariance, ReviewGraph & Zero-Echo PHI
# ---------------------------------------------------------------------------


def test_numpy_se3_invariance_review_graph_and_zero_echo_phi() -> None:
    res = _two_sleeve_guide(center_dist_mm=12.0, outer_d=5.0, seated=False)
    wing = _compliant_wing()

    # NumPy scalar & 1D ndarray duck-typing; reject np.bool_ / bool array
    b_np = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res,
        verified_resin={
            "resin_code": "SG_NP_RESIN",
            "flexural_modulus_mpa": np.float64(2600.0),
            "flexural_strength_mpa": np.float32(85.0),
        },
        resin_mechanics_verified=True,
        implant_lengths_mm=[np.float64(10.0), np.int64(10)],
        cantilever_wings=[
            {
                "wing_id": "WING-NP-1",
                "anchor_fulcrum_lps": np.array([0.0, 0.0, 0.0], dtype=np.float64),
                "loaded_sleeve_lps": np.array([8.0, 0.0, 0.0], dtype=np.float64),
                "wing_width_mm": np.float64(8.0),
                "wing_thickness_mm": np.float64(4.0),
                "axial_drill_load_n": np.float64(10.0),
                "supporting_tooth_count": np.int64(3),
                "has_mucosa_stop_or_pin": False,
            }
        ],
    )
    assert b_np["status"] == "PASS"

    with pytest.raises(gbs_step.GuideBridgeStrengthStepError):
        gbs_step.evaluate_guide_result_bridge_strength_qc(
            res, implant_lengths_mm=[np.bool_(True), 10.0]  # type: ignore[list-item]
        )
    with pytest.raises(gbs_step.GuideBridgeStrengthStepError):
        gbs_step.evaluate_guide_result_bridge_strength_qc(
            res,
            cantilever_wings=[
                {
                    "wing_id": "WING-BOOL",
                    "anchor_fulcrum_lps": np.array([True, False, False], dtype=bool),
                    "loaded_sleeve_lps": [8.0, 0.0, 0.0],
                    "wing_width_mm": 8.0,
                    "wing_thickness_mm": 4.0,
                    "axial_drill_load_n": 10.0,
                    "supporting_tooth_count": 3,
                    "has_mucosa_stop_or_pin": False,
                }
            ],
        )

    # SE(3) rigid-transform invariance (~1000 mm shift + rotation)
    b_ref = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        implant_lengths_mm=[10.0, 10.0],
        cantilever_wings=[wing],
    )
    m_ref = b_ref["diagnostics"]["cases"][0]["metrics"]
    for seed, shift in (
        (2201, (1000.0, -780.0, 610.0)),
        (2202, (-1150.0, 920.0, -540.0)),
    ):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        res_tf, wings_tf = _transform_guide_and_wings(res, (wing,), tf)
        b_tf = gbs_step.evaluate_guide_result_bridge_strength_qc(
            res_tf,
            verified_resin=_verified_resin(),
            resin_mechanics_verified=True,
            implant_lengths_mm=[10.0, 10.0],
            cantilever_wings=wings_tf,
        )
        m_tf = b_tf["diagnostics"]["cases"][0]["metrics"]
        assert b_tf["status"] == b_ref["status"]
        assert b_tf["failure_reasons"] == b_ref["failure_reasons"]
        assert b_tf["adapter_reasons"] == b_ref["adapter_reasons"]
        for key in (
            "min_inter_sleeve_bridge_wall_mm",
            "max_wing_deflection_mm",
            "max_induced_apical_error_mm",
        ):
            assert m_tf[key] == pytest.approx(m_ref[key], abs=1e-9, rel=1e-9)

    # Read-only ReviewGraph integrity & hostile subclasses/traps
    rg = ReviewGraph()
    rg.add(Artifact("guide-220", "mesh"))
    rg_snap = copy.deepcopy((rg.a, rg.log))
    b_rg = gbs_step.evaluate_guide_result_bridge_strength_qc(res, review_graph=rg)
    assert (rg.a, rg.log) == rg_snap
    assert b_rg["review_graph_attached"] is True and b_rg["review_graph_mutated"] is False
    assert rg.a["guide-220"].state != "approved"

    hook_called = False

    class _SubRG(ReviewGraph):
        @property
        def log(self):  # type: ignore[override]
            nonlocal hook_called
            hook_called = True
            return []

    for bad_rg in (_SubRG(), SimpleNamespace(a={}, log=[])):
        with pytest.raises(gbs_step.GuideBridgeStrengthStepError):
            gbs_step.evaluate_guide_result_bridge_strength_qc(res, review_graph=bad_rg)
    assert not hook_called

    # Zero-echo PHI errors
    secret = "patient_name=Nguyen Van A MRN-998877"
    for kwargs in (
        {"case_tag": secret},
        {"site_ids": [secret, "SLV-02"]},
        {
            "verified_resin": {
                "resin_code": secret,
                "flexural_modulus_mpa": 2600.0,
                "flexural_strength_mpa": 85.0,
            }
        },
        {
            "cantilever_wings": [
                {
                    "wing_id": secret,
                    "anchor_fulcrum_lps": [0.0, 0.0, 0.0],
                    "loaded_sleeve_lps": [8.0, 0.0, 0.0],
                    "wing_width_mm": 8.0,
                    "wing_thickness_mm": 4.0,
                    "axial_drill_load_n": 10.0,
                    "supporting_tooth_count": 3,
                    "has_mucosa_stop_or_pin": False,
                }
            ]
        },
    ):
        with pytest.raises(gbs_step.GuideBridgeStrengthStepError) as exc:
            gbs_step.evaluate_guide_result_bridge_strength_qc(res, **kwargs)
        assert exc.value.__cause__ is None
        assert "Nguyen" not in str(exc.value)
        assert "998877" not in str(exc.value)


# ---------------------------------------------------------------------------
# 6. Formatter Tamper Fail-Closed (X-A, X-D, X-5)
# ---------------------------------------------------------------------------


def test_formatter_tamper_fail_closed() -> None:
    fallback = gbs_step._a220_UNKNOWN_BRIDGE_QC_STATUS
    _assert_clean_status(fallback, expected_lines=1)
    assert gbs_step.format_guide_bridge_strength_qc_status(None) == fallback

    res = _two_sleeve_guide(center_dist_mm=12.0, outer_d=5.0, seated=False)
    b_unk = gbs_step.evaluate_guide_result_bridge_strength_qc(res)
    assert gbs_step.format_guide_bridge_strength_qc_status(b_unk, error_code="ERR") == fallback

    # Tamper 1: forge status=PASS & passed=True while keeping flags/reasons
    t1 = copy.deepcopy({k: v for k, v in b_unk.items() if k != "qc"})
    t1["status"] = "PASS"
    t1["passed"] = True
    assert gbs_step.format_guide_bridge_strength_qc_status(t1) == fallback

    # Tamper 2 (X-D): clear adapter_reasons & failure_reasons while keeping unverified flags
    t2 = copy.deepcopy({k: v for k, v in b_unk.items() if k != "qc"})
    t2["status"] = "PASS"
    t2["passed"] = True
    t2["adapter_reasons"] = ()
    t2["failure_reasons"] = ()
    assert gbs_step.format_guide_bridge_strength_qc_status(t2) == fallback

    # Tamper 3: flip drill_reach_assumed out of sync with implant_lengths_provided/wings
    t3 = copy.deepcopy({k: v for k, v in b_unk.items() if k != "qc"})
    t3["drill_reach_assumed"] = False
    assert gbs_step.format_guide_bridge_strength_qc_status(t3) == fallback

    # Tamper 4: desync diagnostics n_housings
    t4 = copy.deepcopy({k: v for k, v in b_unk.items() if k != "qc"})
    t4["diagnostics"]["cases"][0]["n_housings"] = 9
    assert gbs_step.format_guide_bridge_strength_qc_status(t4) == fallback

    # Tamper 5: forge governance field
    t5 = copy.deepcopy({k: v for k, v in b_unk.items() if k != "qc"})
    t5["review_mode"] = "approved"
    assert gbs_step.format_guide_bridge_strength_qc_status(t5) == fallback


# ---------------------------------------------------------------------------
# 7. Real Anonymized BlueSky Demo Bundles (real_lower & real_upper)
#    Verification tier: synthetic sleeves/wings anchored on real_lower/real_upper CBCT_LPS geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_key,axis_lps",
    [
        ("real_lower", (0.0, 0.0, -1.0)),
        ("real_upper", (0.0, 0.0, 1.0)),
    ],
)
def test_real_clinical_bundle_bridge_strength_qc_end_to_end(
    case_key: str,
    axis_lps: tuple[float, float, float],
) -> None:
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")

    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] >= 1000

    c_left = tuple(float(v) for v in verts[int(np.argmin(verts[:, 0]))])
    c_right = tuple(float(v) for v in verts[int(np.argmax(verts[:, 0]))])
    assert math.dist(c_left, c_right) > 20.0

    slv = SleeveSpec(inner_diameter_mm=3.0, outer_diameter_mm=5.0, height_mm=5.0, offset_mm=4.0, lip=None)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 2.0)

    # 1) Unseated 2-sleeve real-arch guide: default unverified -> UNKNOWN; verified zero-wing -> PASS
    res_2 = _make_guide_result(
        plans=[
            ImplantPlan("standard", 4.0, 10.0, c_left, axis_lps, "none"),
            ImplantPlan("standard", 4.0, 10.0, c_right, axis_lps, "none"),
        ],
        sleeves=[slv, slv],
        seats=[None, None],
    )
    md_before = copy.deepcopy(res_2.metadata)
    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}-guide-220", "mesh"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    b_def = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_2, case_tag=f"bridge-{case_key}", review_graph=rg
    )
    assert res_2.metadata == md_before
    assert (rg.a, rg.log) == rg_snap
    assert b_def["upstream_status"] == "PASS"
    assert b_def["status"] == "UNKNOWN"
    assert b_def["passed"] is False
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_def))

    b_pass = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_2,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        cantilever_wings=(),
        case_tag=f"bridge-{case_key}",
        review_graph=rg,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert (rg.a, rg.log) == rg_snap
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_pass))

    # 2) Seated 2-sleeve real-arch guide (220-1) -> UNKNOWN (STEPPED_SEAT_CAVITY_NOT_MODELED)
    res_seated = _make_guide_result(
        plans=[
            ImplantPlan("standard", 4.0, 10.0, c_left, axis_lps, "none"),
            ImplantPlan("standard", 4.0, 10.0, c_right, axis_lps, "none"),
        ],
        sleeves=[slv, slv],
        seats=[seat, seat],
    )
    b_seat = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_seated,
        verified_resin=_verified_resin(),
        resin_mechanics_verified=True,
        cantilever_wings=(),
        case_tag=f"bridge-seat-{case_key}",
    )
    assert b_seat["status"] == "UNKNOWN"
    assert b_seat["adapter_reasons"] == ("STEPPED_SEAT_CAVITY_NOT_MODELED",)
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_seat))

    # 3) Crowded 2-sleeve real-arch guide -> FAIL preserved, 3 lines with FAIL on line 1
    c_close = (c_left[0] + 5.5, c_left[1], c_left[2])
    res_fail = _make_guide_result(
        plans=[
            ImplantPlan("standard", 4.0, 10.0, c_left, axis_lps, "none"),
            ImplantPlan("standard", 4.0, 10.0, c_close, axis_lps, "none"),
        ],
        sleeves=[slv, slv],
        seats=[None, None],
    )
    b_fail = gbs_step.evaluate_guide_result_bridge_strength_qc(
        res_fail, case_tag=f"bridge-fail-{case_key}"
    )
    assert b_fail["status"] == "FAIL"
    assert "INTER_SLEEVE_BRIDGE_TOO_THIN" in b_fail["failure_reasons"]
    lines_f = _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_fail), expected_lines=3)
    assert lines_f[0].startswith(f"{_FROZEN_TITLE}: FAIL ·")

    # 4) Single-sleeve real-arch guide -> non-raising early UNKNOWN
    res_1 = _make_guide_result(
        plans=[ImplantPlan("standard", 4.0, 10.0, c_left, axis_lps, "none")],
        sleeves=[slv],
        seats=[None],
    )
    b_1 = gbs_step.evaluate_guide_result_bridge_strength_qc(res_1, case_tag=f"bridge-1-{case_key}")
    assert b_1["status"] == "UNKNOWN"
    assert b_1["failure_reasons"] == (
        "SINGLE_SLEEVE_NO_INTER_SLEEVE_BRIDGE",
        "CANTILEVER_WINGS_UNSURVEYED",
    )
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_1))

    # 5) Drill-stop real-arch guide -> non-raising UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)
    res_ds = _make_guide_result(
        plans=[ImplantPlan("standard", 4.0, 10.0, c_left, axis_lps, "none")],
        sleeves=[slv],
        seats=[seat],
        drill_stop_key=True,
        drill_stop_source_none=True,
    )
    b_ds = gbs_step.evaluate_guide_result_bridge_strength_qc(res_ds, case_tag=f"bridge-ds-{case_key}")
    assert b_ds["status"] == "UNKNOWN"
    assert b_ds["failure_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    _assert_clean_status(gbs_step.format_guide_bridge_strength_qc_status(b_ds))

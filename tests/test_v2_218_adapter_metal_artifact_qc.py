"""Wave 27 Slice 5 (#218 ADAPTER-METAL-ARTIFACT-QC): Pure-Python chairside adapter,
hardened zero-echo preset loader, read-only ReviewGraph validator & tamper-evident
status formatter for V2-146 CBCT metal-artifact scatter & streak-bridge QC.

Verification tier covered by this test suite:
- Synthetic analytical / adversarial / security / SE(3) unit tests; AND
- Synthetic targets & metal sources anchored on real anonymized BlueSky demo bundle
  ``real_lower`` and ``real_upper`` ``CBCT_LPS`` volume affines, shapes, and IOS arch
  geometry (NOT PythonSlicer GUI verification, NOT clinical approval).
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.metal_artifact_qc import (  # noqa: E402
    ArtifactTargetCorridorSpec,
    CbctScanAxisSpec,
    MetalArtifactThresholds,
    MetalSourceSpec,
)
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import metal_artifact_step as mar_step  # noqa: E402

_STEP_PATH = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "metal_artifact_step.py"
_PRESET_PATH = _REPO_ROOT / "config" / "presets" / "metal_artifact_qc_ivn.json"
_BASE_COMMIT = "876ea66b"
_BASE_LINE_COUNT = 1091
_FROZEN_LINE1_PREFIX = "QC vùng bóng nhiễu tán xạ và cầu vệt kim loại CBCT: "
_FROZEN_LINE1_TAIL = " · ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận"


def _valid_preset_dict() -> dict:
    return json.loads(_PRESET_PATH.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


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


def _default_affine() -> list[list[float]]:
    return [
        [0.2, 0.0, 0.0, -55.0],
        [0.0, 0.2, 0.0, -55.0],
        [0.0, 0.0, 0.2, -45.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _default_scan_axis() -> CbctScanAxisSpec:
    return CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 8.0)


def _default_targets_explicit() -> list[ArtifactTargetCorridorSpec]:
    return [
        ArtifactTargetCorridorSpec("IMP_36", "planned_implant", (0.0, 0.0, 3.0), (0.0, 0.0, -7.0), 2.0),
        ArtifactTargetCorridorSpec("FID_01", "fiducial_marker", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0),
    ]


def _default_targets_dict_no_radius() -> list[dict]:
    return [
        {
            "target_id": "IMP_36",
            "target_kind": "planned_implant",
            "start_lps": (0.0, 0.0, 3.0),
            "end_lps": (0.0, 0.0, -7.0),
        },
        {
            "target_id": "FID_01",
            "target_kind": "fiducial_marker",
            "start_lps": (0.0, 0.0, 0.0),
            "end_lps": (0.0, 0.0, 0.0),
        },
    ]


def _bridging_metal_sources() -> list[MetalSourceSpec]:
    # 36 mm canine/premolar span (<= 45.0 mm max_inter_metal_bridge_span_mm; Opus 218-3)
    return [
        MetalSourceSpec("CROWN_L", (-18.0, 0.0, 0.0), 4.0, 3.0, "metal_restoration"),
        MetalSourceSpec("CROWN_R", (18.0, 0.0, 0.0), 4.0, 3.0, "titanium_implant"),
    ]


def _top_level_bound_names(tree: ast.Module) -> list[str]:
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


def _find_demo_bundles_dir() -> Path | None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR") or os.environ.get("IVN_EXTERNAL_SAMPLES_DIR")
    candidates = [
        Path(env_dir) if env_dir else None,
        _REPO_ROOT / "outputs" / "demo_bundles",
        _REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles",
    ]
    for cand in candidates:
        if cand is not None and (cand / "real_lower").is_dir() and (cand / "real_upper").is_dir():
            return cand
    return None


# =============================================================================
# 1. Append-Only Byte Identity, Py3.9 AST Hygiene & Zero Global Rebinds (X-3, T-1)
# =============================================================================


def test_01_append_only_ast_hygiene_and_zero_rebinds() -> None:
    src = _STEP_PATH.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    assert len(lines) > _BASE_LINE_COUNT
    assert lines[_BASE_LINE_COUNT - 1].strip() == "return payload"

    # Byte-identity against pinned base commit 876ea66b
    proc = subprocess.run(
        ["git", "show", f"{_BASE_COMMIT}:slicer/ImplantVN/ImplantVNLib/logic/metal_artifact_step.py"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0:
        base_bytes = proc.stdout
        cur_prefix = "".join(lines[:_BASE_LINE_COUNT]).encode("utf-8")
        assert cur_prefix == base_bytes

        base_tree = ast.parse(base_bytes.decode("utf-8"), feature_version=(3, 9))
        base_names = _top_level_bound_names(base_tree)
        assert len(base_names) == len(set(base_names)) == 90
    else:
        base_names = []

    # Py3.9 AST clean, zero raw "import re", zero numpy/re imports
    assert ("import " + "re") not in src
    assert "re" not in mar_step.__dict__
    assert "numpy" not in mar_step.__dict__
    tree = ast.parse(src, feature_version=(3, 9))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "re" and not alias.name.startswith("numpy")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "re" and not mod.startswith("numpy")

    all_names = _top_level_bound_names(tree)
    assert len(all_names) == len(set(all_names)), "Duplicate top-level AST binding detected"
    if base_names:
        assert set(base_names).issubset(set(all_names))
        new_names = set(all_names) - set(base_names)
        expected_public = {
            "DEFAULT_METAL_ARTIFACT_QC_PRESET",
            "MetalArtifactQCPreset",
            "load_metal_artifact_qc_preset",
            "evaluate_cbct_metal_artifact_qc",
            "format_metal_artifact_qc_status",
        }
        assert expected_public.issubset(new_names)
        for name in new_names - expected_public:
            assert name.startswith("_a218_"), f"New private binding lacks _a218_ prefix: {name}"

    for sym in (
        "DEFAULT_METAL_ARTIFACT_QC_PRESET",
        "MetalArtifactQCPreset",
        "load_metal_artifact_qc_preset",
        "evaluate_cbct_metal_artifact_qc",
        "format_metal_artifact_qc_status",
    ):
        assert sym in mar_step.__all__


# =============================================================================
# 2. Unregistered Standalone Load & Frozen __slots__ Preset (X-2, X-B)
# =============================================================================


def test_02_unregistered_standalone_load_and_preset_immutability() -> None:
    mod_name = "_v2_218_unregistered_metal_step_probe"
    assert mod_name not in sys.modules
    spec = importlib.util.spec_from_file_location(mod_name, _STEP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Intentionally DO NOT register mod in sys.modules!
    spec.loader.exec_module(mod)
    assert mod_name not in sys.modules

    preset = mod.load_metal_artifact_qc_preset()
    assert type(preset) is mod.MetalArtifactQCPreset
    assert preset.preset_id == "metal_artifact_qc_ivn_v1"

    with pytest.raises(AttributeError):
        preset.preset_id = "tampered"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del preset.preset_id  # type: ignore[misc]
    with pytest.raises(TypeError):
        type("EvilPresetSub", (mod.MetalArtifactQCPreset,), {})

    preset2 = mod.load_metal_artifact_qc_preset()
    assert preset == preset2
    assert hash(preset) == hash(preset2)
    assert "MetalArtifactQCPreset(" in repr(preset)

    bundle = mod.evaluate_cbct_metal_artifact_qc(
        _default_targets_dict_no_radius(),
        volume_affine_lps=_default_affine(),
    )
    assert bundle["status"] == "UNKNOWN"
    status_txt = mod.format_metal_artifact_qc_status(bundle)
    lines = _assert_clean_status(status_txt, expected_lines=3)
    assert lines[0].startswith(_FROZEN_LINE1_PREFIX + "UNKNOWN (")
    assert mod_name not in sys.modules


# =============================================================================
# 3. Hardened Zero-Echo Preset Loader (X-1, X-C, X-7)
# =============================================================================


def test_03_default_preset_load_and_schema() -> None:
    raw = _valid_preset_dict()
    assert len(raw) == 11
    preset = mar_step.load_metal_artifact_qc_preset()
    assert preset.schema_version == 1
    assert preset.preset_id == "metal_artifact_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.assumed_cone_beam_half_angle_deg == 8.0
    assert preset.assumed_implant_corridor_radius_mm == 2.0
    assert preset.assumed_fiducial_radius_mm == 1.0
    assert preset.thresholds == MetalArtifactThresholds(1.5, 2.0, 0.20, 0, 45.0)
    validate_clean_identifier(
        preset.disclaimer_vi,
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )


def test_04_preset_loader_symlink_toctou_size_and_path_types(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_dir = tmp_path / "patient_secret_dir"
    secret_dir.mkdir()
    real_file = _write_json(secret_dir / "real_preset.json", _valid_preset_dict())

    # Leaf symlink
    leaf_link = tmp_path / "leaf_link.json"
    leaf_link.symlink_to(real_file)
    with pytest.raises(mar_step.MetalArtifactStepError) as exc_info:
        mar_step.load_metal_artifact_qc_preset(leaf_link)
    assert "SYMLINK_PATH_REJECTED" in str(exc_info.value)
    assert "patient_secret_dir" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    # Parent directory symlink
    parent_link = tmp_path / "parent_link"
    parent_link.symlink_to(secret_dir, target_is_directory=True)
    with pytest.raises(mar_step.MetalArtifactStepError) as exc_info2:
        mar_step.load_metal_artifact_qc_preset(parent_link / "real_preset.json")
    assert "SYMLINK_PATH_REJECTED" in str(exc_info2.value)
    assert "patient_secret_dir" not in str(exc_info2.value)

    # Oversized file (> 65536 bytes)
    big_file = tmp_path / "big.json"
    big_file.write_bytes(b" " * 70000)
    with pytest.raises(mar_step.MetalArtifactStepError) as exc_big:
        mar_step.load_metal_artifact_qc_preset(big_file)
    assert "PRESET_FILE_TOO_LARGE" in str(exc_big.value)

    # bytes & bytes-PathLike & empty paths
    class _BytesPathLike:
        def __fspath__(self) -> bytes:
            return str(real_file).encode("utf-8")

    for bad_path, code in (
        (str(real_file).encode("utf-8"), "INVALID_PRESET_PATH"),
        (_BytesPathLike(), "INVALID_PRESET_PATH"),
        (123, "INVALID_PRESET_PATH"),
        ("", "EMPTY_PRESET_PATH"),
        ("   ", "EMPTY_PRESET_PATH"),
    ):
        with pytest.raises(mar_step.MetalArtifactStepError) as exc_p:
            mar_step.load_metal_artifact_qc_preset(bad_path)  # type: ignore[arg-type]
        assert code in str(exc_p.value)

    # TOCTOU inode swap between lstat and fstat
    orig_fstat = mar_step._a218_os_mod.fstat

    class _FakeStat:
        def __init__(self, st: os.stat_result) -> None:
            self.st_mode = st.st_mode
            self.st_size = st.st_size
            self.st_dev = st.st_dev
            self.st_ino = st.st_ino + 99999

    monkeypatch.setattr(mar_step._a218_os_mod, "fstat", lambda fd: _FakeStat(orig_fstat(fd)))
    with pytest.raises(mar_step.MetalArtifactStepError) as exc_toctou:
        mar_step.load_metal_artifact_qc_preset(real_file)
    assert "INVALID_FILE_DESCRIPTOR" in str(exc_toctou.value)


def test_05_preset_loader_strict_json_and_f06_disclaimer_guard(tmp_path: Path) -> None:
    # Duplicate key
    dup_file = tmp_path / "dup.json"
    dup_file.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(mar_step.MetalArtifactStepError, match="DUPLICATE_JSON_KEY"):
        mar_step.load_metal_artifact_qc_preset(dup_file)

    # Non-finite constant
    nan_file = tmp_path / "nan.json"
    nan_file.write_text(_PRESET_PATH.read_text(encoding="utf-8").replace("8.0", "NaN"), encoding="utf-8")
    with pytest.raises(mar_step.MetalArtifactStepError, match="NON_FINITE_JSON_CONSTANT"):
        mar_step.load_metal_artifact_qc_preset(nan_file)

    # -0.0 rejected
    neg0_file = tmp_path / "neg0.json"
    neg0_file.write_text(_PRESET_PATH.read_text(encoding="utf-8").replace("1.5", "-0.0"), encoding="utf-8")
    with pytest.raises(mar_step.MetalArtifactStepError, match="NEGATIVE_ZERO_REJECTED"):
        mar_step.load_metal_artifact_qc_preset(neg0_file)

    # Structural & type rejections
    def _mutate(fn) -> Path:
        d = _valid_preset_dict()
        fn(d)
        return _write_json(tmp_path / "mut.json", d)

    for mutator, code in (
        (lambda d: d.__setitem__("extra", 1), "INVALID_TOP_LEVEL_KEYS"),
        (lambda d: d["assumptions"].__setitem__("assumed_cone_beam_half_angle_deg", True), "INVALID_NUMERIC_PARAMETER"),
        (lambda d: d["assumptions"].__setitem__("assumed_cone_beam_half_angle_deg", 45.0), "PARAMETER_OUT_OF_RANGE"),
        (lambda d: d["parameters"].__setitem__("max_fiducial_streak_contamination_count", 0.0), "INVALID_INT_PARAMETER"),
        (lambda d: d["parameters"].__setitem__("max_fiducial_streak_contamination_count", False), "INVALID_INT_PARAMETER"),
        (lambda d: d.__setitem__("requires_doctor_confirmation", False), "CONFIRMATION_MUST_BE_TRUE"),
        (lambda d: d.__setitem__("preset_source", "vendor_claimed"), "INVALID_PRESET_SOURCE"),
    ):
        with pytest.raises(mar_step.MetalArtifactStepError, match=code):
            mar_step.load_metal_artifact_qc_preset(_mutate(mutator))

    # F06 / PHI disclaimer & preset_id poison tests (zero echo!)
    for bad_text in (
        "ESTIMATED / slash",
        "ESTIMATED \\ backslash",
        "ESTIMATED 5 \u00b5m",
        "ESTIMATED 5 \u03bcm",
        "ESTIMATED 800 HU threshold",
        "ESTIMATED GV gray scale",
        "ESTIMATED cali" + "brated CBCT",
        "ESTIMATED mật độ xương",
        "ESTIMATED cort thickness",
        "ESTIMATED ImagePositionPatient",
        "ESTIMATED Nguyễn Văn An",
    ):
        p = _mutate(lambda d, t=bad_text: d.__setitem__("disclaimer_vi", t))
        with pytest.raises(mar_step.MetalArtifactStepError) as exc:
            mar_step.load_metal_artifact_qc_preset(p)
        assert "DISCLAIMER_POLICY_REJECTED" in str(exc.value)
        assert bad_text not in str(exc.value)
        assert exc.value.__cause__ is None


# =============================================================================
# 4. Chairside Adapter Verdict Precedence, Anti-Forgery & Boundaries (X-4, X-5, 218-1..4)
# =============================================================================


def test_06_default_unmeasured_unknown_and_ordered_adapter_reasons() -> None:
    bundle = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_dict_no_radius(),
        volume_affine_lps=_default_affine(),
        volume_shape_zyx=(450, 550, 550),
    )
    assert bundle["upstream_status"] == "PASS"
    assert bundle["diagnostics"]["status"] == "PASS"
    assert bundle["status"] == "UNKNOWN"
    assert bundle["passed"] is False
    expected_reasons = (
        "CBCT_SCAN_AXIS_CONE_ANGLE_ASSUMED",
        "METAL_SOURCES_UNSURVEYED",
        "TARGET_CORRIDOR_RADIUS_ASSUMED",
    )
    assert bundle["adapter_reasons"] == expected_reasons
    assert bundle["failure_reasons"] == expected_reasons

    # Explicit uncalibrated scan_axis + surveyed unverified metal_sources -> Opus 218-1 code name
    bundle2 = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_explicit(),
        metal_sources=(),
        scan_axis=_default_scan_axis(),
    )
    assert bundle2["upstream_status"] == "PASS"
    assert bundle2["status"] == "UNKNOWN"
    assert bundle2["passed"] is False
    assert bundle2["adapter_reasons"] == ("CBCT_SCAN_AXIS_UNVERIFIED", "METAL_SEGMENTATION_UNVERIFIED")
    assert "METAL_THRESHOLD_SCALE_UNVERIFIED" not in bundle2["adapter_reasons"]


def test_07_upstream_fail_preservation_and_frozen_line1_title() -> None:
    # Real upstream FAIL with active assumptions (affine + unverified metal + assumed radii)
    bundle = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_dict_no_radius(),
        metal_sources=_bridging_metal_sources(),
        volume_affine_lps=_default_affine(),
    )
    assert bundle["upstream_status"] == "FAIL"
    assert bundle["diagnostics"]["status"] == "FAIL"
    assert bundle["status"] == "FAIL"
    assert bundle["passed"] is False
    assert bundle["qc"].n_active_streak_bridges == 1
    for code in (
        "PLANNED_IMPLANT_IN_SCATTER_SLAB",
        "PLANNED_IMPLANT_IN_STREAK_BRIDGE",
        "FIDUCIAL_CONTAMINATED_BY_ARTIFACT",
        "CORRIDOR_SCATTER_OVERLAP_EXCEEDED",
        "CBCT_SCAN_AXIS_CONE_ANGLE_ASSUMED",
        "METAL_SEGMENTATION_UNVERIFIED",
        "TARGET_CORRIDOR_RADIUS_ASSUMED",
    ):
        assert code in bundle["failure_reasons"]

    # Opus X-A required test: real upstream FAIL formats 3 lines starting with FAIL (NOT fallback!)
    status_txt = mar_step.format_metal_artifact_qc_status(bundle)
    lines = _assert_clean_status(status_txt, expected_lines=3)
    assert lines[0] == _FROZEN_LINE1_PREFIX + "FAIL" + _FROZEN_LINE1_TAIL
    assert "QC_UNAVAILABLE" not in status_txt
    assert "Giả định:" in lines[2]


def test_08_anti_forgery_attestation_and_verified_pass() -> None:
    # Non-bool flags rejected
    with pytest.raises(mar_step.MetalArtifactStepError, match="INVALID_BOOL"):
        mar_step.evaluate_cbct_metal_artifact_qc(
            _default_targets_explicit(),
            scan_axis=_default_scan_axis(),
            scan_axis_calibrated=1,  # type: ignore[arg-type]
        )
    with pytest.raises(mar_step.MetalArtifactStepError, match="INVALID_BOOL"):
        mar_step.evaluate_cbct_metal_artifact_qc(
            _default_targets_explicit(),
            scan_axis=_default_scan_axis(),
            metal_segmentation_verified="true",  # type: ignore[arg-type]
        )

    # Anti-forgery: calibrated=True without explicit scan_axis
    with pytest.raises(mar_step.MetalArtifactStepError, match="VERIFIED_SCAN_AXIS_REQUIRED"):
        mar_step.evaluate_cbct_metal_artifact_qc(
            _default_targets_explicit(),
            volume_affine_lps=_default_affine(),
            scan_axis_calibrated=True,
        )

    # Anti-forgery: metal_segmentation_verified=True when metal_sources is None
    with pytest.raises(mar_step.MetalArtifactStepError, match="VERIFIED_METAL_SOURCES_REQUIRED"):
        mar_step.evaluate_cbct_metal_artifact_qc(
            _default_targets_explicit(),
            scan_axis=_default_scan_axis(),
            metal_sources=None,
            metal_segmentation_verified=True,
        )

    # Full verified chairside PASS
    distant_crown = [
        {
            "source_id": "DISTAL_CROWN",
            "center_lps": (0.0, 0.0, 40.0),
            "radius_mm": 3.0,
            "axial_half_height_mm": 2.0,
            "material_kind": "zirconia_crown",
        }
    ]
    bundle = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_explicit(),
        metal_sources=distant_crown,
        scan_axis={
            "scan_origin_lps": (0.0, 0.0, 0.0),
            "superior_axis_lps": (0.0, 0.0, 1.0),
            "cone_beam_half_angle_deg": 8.0,
        },
        scan_axis_calibrated=True,
        metal_segmentation_verified=True,
    )
    assert bundle["upstream_status"] == "PASS"
    assert bundle["status"] == "PASS"
    assert bundle["passed"] is True
    assert bundle["adapter_reasons"] == ()
    assert bundle["failure_reasons"] == ()
    assert bundle["review_mode"] == "draft_ai"
    assert bundle["requires_doctor_confirmation"] is True
    lines = _assert_clean_status(mar_step.format_metal_artifact_qc_status(bundle), expected_lines=3)
    assert lines[0] == _FROZEN_LINE1_PREFIX + "PASS" + _FROZEN_LINE1_TAIL


def test_09_boundary_validation_affine_shape_targets_numpy_and_se3() -> None:
    # Missing & ambiguous scan axis inputs
    with pytest.raises(mar_step.MetalArtifactStepError, match="MISSING_SCAN_AXIS_OR_AFFINE"):
        mar_step.evaluate_cbct_metal_artifact_qc(_default_targets_explicit())
    with pytest.raises(mar_step.MetalArtifactStepError, match="AMBIGUOUS_SCAN_AXIS_INPUTS"):
        mar_step.evaluate_cbct_metal_artifact_qc(
            _default_targets_explicit(),
            scan_axis=_default_scan_axis(),
            volume_affine_lps=_default_affine(),
        )

    # Sheared, left-handed, bad bottom row, bad spacing affines rejected
    sheared = [[0.2, 0.05, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0], [0.0, 0.0, 0.2, 0.0], [0.0, 0.0, 0.0, 1.0]]
    left_handed = [[-0.2, 0.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0], [0.0, 0.0, 0.2, 0.0], [0.0, 0.0, 0.0, 1.0]]
    bad_bottom = [[0.2, 0.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0], [0.0, 0.0, 0.2, 0.0], [0.0, 0.0, 1.0, 1.0]]
    huge_spacing = [[60.0, 0.0, 0.0, 0.0], [0.0, 60.0, 0.0, 0.0], [0.0, 0.0, 60.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    for bad_aff in (sheared, left_handed, bad_bottom, huge_spacing):
        with pytest.raises(mar_step.MetalArtifactStepError):
            mar_step.evaluate_cbct_metal_artifact_qc(_default_targets_explicit(), volume_affine_lps=bad_aff)

    # volume_shape_zyx rejects non-exact positive int (Opus 218-2) & skips shape-centre math (T-3)
    for bad_shape in ((450.0, 550, 550), (True, 550, 550), (0, 550, 550), (-1, 550, 550), (np.int64(10), 10, 10), (10, 10)):
        with pytest.raises(mar_step.MetalArtifactStepError, match="INVALID_VOLUME_SHAPE"):
            mar_step.evaluate_cbct_metal_artifact_qc(
                _default_targets_explicit(),
                volume_affine_lps=_default_affine(),
                volume_shape_zyx=bad_shape,
            )
    b_shape = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_explicit(),
        volume_affine_lps=_default_affine(),
        volume_shape_zyx=(450, 550, 550),
    )
    assert b_shape["qc"].scan_axis.scan_origin_lps == (-55.0, -55.0, -45.0)

    # vital_structure & guide_seating_zone require explicit radius_mm
    for kind in ("vital_structure", "guide_seating_zone"):
        with pytest.raises(mar_step.MetalArtifactStepError, match="EXPLICIT_RADIUS_REQUIRED"):
            mar_step.evaluate_cbct_metal_artifact_qc(
                [{"target_id": "V1", "target_kind": kind, "start_lps": (0.0, 0.0, 0.0), "end_lps": (0.0, 0.0, 5.0)}],
                scan_axis=_default_scan_axis(),
            )

    # NumPy duck-typing succeeds for numeric scalars/arrays and rejects bools (X-3)
    np_aff = np.asarray(_default_affine(), dtype=np.float64)
    np_targets = [
        {
            "target_id": "NP_IMP",
            "target_kind": "planned_implant",
            "start_lps": np.array([0.0, 0.0, 3.0], dtype=np.float64),
            "end_lps": np.array([0.0, 0.0, -7.0], dtype=np.float32),
            "radius_mm": np.float64(2.0),
        }
    ]
    b_np = mar_step.evaluate_cbct_metal_artifact_qc(np_targets, volume_affine_lps=np_aff)
    assert b_np["status"] == "UNKNOWN"

    with pytest.raises(mar_step.MetalArtifactStepError):
        mar_step.evaluate_cbct_metal_artifact_qc(
            [
                {
                    "target_id": "BAD_BOOL",
                    "target_kind": "planned_implant",
                    "start_lps": np.array([True, False, True], dtype=np.bool_),
                    "end_lps": (0.0, 0.0, -7.0),
                    "radius_mm": np.bool_(True),
                }
            ],
            volume_affine_lps=np_aff,
        )

    # SE(3) 1000 mm rigid-transform invariance
    rot = Rotation.from_euler("xyz", [23.0, -41.0, 67.0], degrees=True).as_matrix()
    trans = np.array([620.0, -540.0, 570.0], dtype=np.float64)
    aff_base = np.asarray(_default_affine(), dtype=np.float64)
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rot
    tf[:3, 3] = trans
    aff_rot = tf @ aff_base

    def _xform_pt(p: tuple[float, float, float]) -> tuple[float, float, float]:
        v = rot @ np.asarray(p, dtype=np.float64) + trans
        return (float(v[0]), float(v[1]), float(v[2]))

    b_ref = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_explicit(),
        metal_sources=_bridging_metal_sources(),
        volume_affine_lps=aff_base,
    )
    b_se3 = mar_step.evaluate_cbct_metal_artifact_qc(
        [
            ArtifactTargetCorridorSpec(t.target_id, t.target_kind, _xform_pt(t.start_lps), _xform_pt(t.end_lps), t.radius_mm)
            for t in _default_targets_explicit()
        ],
        metal_sources=[
            MetalSourceSpec(s.source_id, _xform_pt(s.center_lps), s.radius_mm, s.axial_half_height_mm, s.material_kind)
            for s in _bridging_metal_sources()
        ],
        volume_affine_lps=aff_rot,
    )
    assert b_se3["status"] == b_ref["status"] == "FAIL"
    assert b_se3["failure_reasons"] == b_ref["failure_reasons"]
    assert b_se3["adapter_reasons"] == b_ref["adapter_reasons"]
    assert abs(b_se3["qc"].min_scatter_slab_clearance_mm - b_ref["qc"].min_scatter_slab_clearance_mm) <= 1e-9
    assert abs(b_se3["qc"].min_streak_bridge_clearance_mm - b_ref["qc"].min_streak_bridge_clearance_mm) <= 1e-9


# =============================================================================
# 5. Read-Only ReviewGraph Integrity, Zero-Echo PHI & JSON Serializability (218-4)
# =============================================================================


def test_10_readonly_review_graph_zero_echo_phi_and_json_serializable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    snap = copy.deepcopy((rg.a, rg.log))

    bundle = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_explicit(),
        metal_sources=(),
        scan_axis=_default_scan_axis(),
        scan_axis_calibrated=True,
        metal_segmentation_verified=True,
        review_graph=rg,
    )
    assert (rg.a, rg.log) == snap
    assert rg.a["cbct_vol"].state == "draft_ai"
    assert bundle["diagnostics"]["review_graph_attached"] is True
    assert bundle["diagnostics"]["review_graph_mutated"] is False
    json.dumps(bundle["diagnostics"], allow_nan=False, ensure_ascii=False)

    # Subclass & duck-type rejected
    class _SubRG(ReviewGraph):
        pass

    class _DuckRG:
        a: dict = {}
        log: list = []

    for bad_rg in (_SubRG(), _DuckRG()):
        with pytest.raises(mar_step.MetalArtifactStepError, match="INVALID_REVIEW_GRAPH_TYPE"):
            mar_step.evaluate_cbct_metal_artifact_qc(
                _default_targets_explicit(),
                scan_axis=_default_scan_axis(),
                review_graph=bad_rg,
            )

    # Corrupted ReviewGraph internal state rejected
    corrupt_rg = ReviewGraph()
    object.__getattribute__(corrupt_rg, "__dict__")["a"] = "not_a_dict"
    with pytest.raises(mar_step.MetalArtifactStepError, match="MALFORMED_CONTAINERS"):
        mar_step.evaluate_cbct_metal_artifact_qc(
            _default_targets_explicit(),
            scan_axis=_default_scan_axis(),
            review_graph=corrupt_rg,
        )

    # Descriptor trap must fail closed WITHOUT firing the descriptor getter
    triggered = []

    class _TrapDesc:
        def __get__(self, obj, owner=None):
            triggered.append("fired")
            return {}

    monkeypatch.setattr(ReviewGraph, "a", _TrapDesc(), raising=False)
    with pytest.raises(mar_step.MetalArtifactStepError, match="DESCRIPTOR_SHADOWING_DETECTED"):
        mar_step.evaluate_cbct_metal_artifact_qc(
            _default_targets_explicit(),
            scan_axis=_default_scan_axis(),
            review_graph=rg,
        )
    assert triggered == []

    # Zero-echo PHI error paths
    secret = "Nguyen Van Minh 0912345678"
    with pytest.raises(mar_step.MetalArtifactStepError) as exc_ct:
        mar_step.evaluate_cbct_metal_artifact_qc(
            _default_targets_explicit(),
            scan_axis=_default_scan_axis(),
            case_tag=secret,
        )
    assert secret not in str(exc_ct.value) and exc_ct.value.__cause__ is None

    with pytest.raises(mar_step.MetalArtifactStepError) as exc_tid:
        mar_step.evaluate_cbct_metal_artifact_qc(
            [{"target_id": secret, "target_kind": "planned_implant", "start_lps": (0, 0, 0), "end_lps": (0, 0, 5), "radius_mm": 2.0}],
            scan_axis=_default_scan_axis(),
        )
    assert secret not in str(exc_tid.value) and exc_tid.value.__cause__ is None


# =============================================================================
# 6. Formatter F06 Sweep & Tamper-Evident Re-Verification (X-A, X-D, X-7)
# =============================================================================


def test_11_formatter_f06_sweep_and_tamper_reverification() -> None:
    fallback = _FROZEN_LINE1_PREFIX + "UNKNOWN (QC_UNAVAILABLE)" + _FROZEN_LINE1_TAIL
    assert mar_step.format_metal_artifact_qc_status(None) == fallback
    assert mar_step.format_metal_artifact_qc_status({}, error_code="ERR") == fallback
    _assert_clean_status(fallback, expected_lines=1)

    b_unk = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_dict_no_radius(),
        volume_affine_lps=_default_affine(),
    )
    b_pass = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_explicit(),
        metal_sources=(),
        scan_axis=_default_scan_axis(),
        scan_axis_calibrated=True,
        metal_segmentation_verified=True,
    )
    b_fail = mar_step.evaluate_cbct_metal_artifact_qc(
        _default_targets_explicit(),
        metal_sources=_bridging_metal_sources(),
        scan_axis=_default_scan_axis(),
        scan_axis_calibrated=True,
        metal_segmentation_verified=True,
    )
    for b, expected_badge in (
        (b_unk, "UNKNOWN (CBCT_SCAN_AXIS_CONE_ANGLE_ASSUMED, METAL_SOURCES_UNSURVEYED, TARGET_CORRIDOR_RADIUS_ASSUMED)"),
        (b_pass, "PASS"),
        (b_fail, "FAIL"),
    ):
        lines = _assert_clean_status(mar_step.format_metal_artifact_qc_status(b), expected_lines=3)
        assert lines[0] == _FROZEN_LINE1_PREFIX + expected_badge + _FROZEN_LINE1_TAIL

    # Tamper vectors (Opus X-D: clear reasons & keep flags MUST fall back!)
    def _tampered(base: dict, **edits) -> dict:
        out = dict(base)
        out["diagnostics"] = copy.deepcopy(base["diagnostics"])
        out.update(edits)
        return out

    # 1) Forge status="PASS" / passed=True on UNKNOWN
    assert mar_step.format_metal_artifact_qc_status(_tampered(b_unk, status="PASS", passed=True)) == fallback
    # 2) Clear adapter_reasons & failure_reasons while keeping unverified flags (Opus X-D!)
    assert (
        mar_step.format_metal_artifact_qc_status(
            _tampered(b_unk, status="PASS", passed=True, adapter_reasons=(), failure_reasons=())
        )
        == fallback
    )
    # 3) Impossible attestation combo: affine=True AND calibrated=True
    assert (
        mar_step.format_metal_artifact_qc_status(
            _tampered(b_unk, scan_axis_calibrated=True, adapter_reasons=("METAL_SOURCES_UNSURVEYED", "TARGET_CORRIDOR_RADIUS_ASSUMED"))
        )
        == fallback
    )
    # 4) Impossible attestation combo: surveyed=False AND segmentation_verified=True
    assert (
        mar_step.format_metal_artifact_qc_status(
            _tampered(b_unk, metal_segmentation_verified=True)
        )
        == fallback
    )
    # 5) Desync diagnostics status
    desync = _tampered(b_fail)
    desync["diagnostics"]["status"] = "PASS"
    assert mar_step.format_metal_artifact_qc_status(desync) == fallback
    # 6) Tamper governance flag
    assert mar_step.format_metal_artifact_qc_status(_tampered(b_pass, review_mode="approved")) == fallback
    assert mar_step.format_metal_artifact_qc_status(_tampered(b_pass, requires_doctor_confirmation=False)) == fallback


# =============================================================================
# 7. Real Anonymized BlueSky Demo Bundles (real_lower & real_upper; Opus 218-3)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_12_real_bluesky_bundles_real_lower_and_real_upper(
    case_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        from ImplantVNLib.logic.real_sample import RealSampleError, get_real_bundle
    except ModuleNotFoundError as exc:
        if exc.name == "pydicom":
            pytest.skip(f"{case_key} skipped without pydicom")
        raise

    bundle = None
    try:
        bundle = get_real_bundle(case_key)
    except (RealSampleError, OSError, PermissionError):
        bdir = _find_demo_bundles_dir()
        if bdir is not None:
            monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bdir))
            bundle = get_real_bundle(case_key)
    assert bundle is not None, f"{case_key} demo bundle unavailable"

    ios_mesh = bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    shape_zyx = bundle.volume_data.shape

    u_arr = affine[:3, 2] / float(np.linalg.norm(affine[:3, 2]))
    x_dir = affine[:3, 0] / float(np.linalg.norm(affine[:3, 0]))
    c_mid = 0.5 * (verts[int(np.argmin(verts[:, 0]))] + verts[int(np.argmax(verts[:, 0]))])

    imp_start = tuple(float(v) for v in (c_mid + 3.0 * u_arr))
    imp_end = tuple(float(v) for v in (c_mid - 7.0 * u_arr))
    fid_pt = tuple(float(v) for v in c_mid)

    # 1) Default chairside unverified call -> honest UNKNOWN
    b_unk = mar_step.evaluate_cbct_metal_artifact_qc(
        [
            {"target_id": f"{case_key}_IMP", "target_kind": "planned_implant", "start_lps": imp_start, "end_lps": imp_end},
            {"target_id": f"{case_key}_FID", "target_kind": "fiducial_marker", "start_lps": fid_pt, "end_lps": fid_pt},
        ],
        volume_affine_lps=affine,
        volume_shape_zyx=shape_zyx,
        case_tag=f"{case_key}_unk",
    )
    assert b_unk["upstream_status"] == "PASS"
    assert b_unk["status"] == "UNKNOWN"
    assert b_unk["passed"] is False
    assert b_unk["adapter_reasons"] == (
        "CBCT_SCAN_AXIS_CONE_ANGLE_ASSUMED",
        "METAL_SOURCES_UNSURVEYED",
        "TARGET_CORRIDOR_RADIUS_ASSUMED",
    )
    _assert_clean_status(mar_step.format_metal_artifact_qc_status(b_unk), expected_lines=3)

    # 2) Honest-FAIL inter-metal streak bridge at canine/premolar span (36 mm <= 45 mm; Opus 218-3)
    c_left = tuple(float(v) for v in (c_mid - 18.0 * x_dir))
    c_right = tuple(float(v) for v in (c_mid + 18.0 * x_dir))
    b_fail = mar_step.evaluate_cbct_metal_artifact_qc(
        [
            ArtifactTargetCorridorSpec(f"{case_key}_IMP", "planned_implant", imp_start, imp_end, 2.0),
            ArtifactTargetCorridorSpec(f"{case_key}_FID", "fiducial_marker", fid_pt, fid_pt, 1.0),
        ],
        metal_sources=[
            MetalSourceSpec(f"{case_key}_CROWN_L", c_left, 4.0, 3.0, "metal_restoration"),
            MetalSourceSpec(f"{case_key}_CROWN_R", c_right, 4.0, 3.0, "titanium_implant"),
        ],
        volume_affine_lps=affine,
        volume_shape_zyx=shape_zyx,
        case_tag=f"{case_key}_fail",
    )
    assert b_fail["upstream_status"] == "FAIL"
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert b_fail["qc"].n_active_streak_bridges == 1
    assert "PLANNED_IMPLANT_IN_SCATTER_SLAB" in b_fail["failure_reasons"]
    assert "PLANNED_IMPLANT_IN_STREAK_BRIDGE" in b_fail["failure_reasons"]
    assert "FIDUCIAL_CONTAMINATED_BY_ARTIFACT" in b_fail["failure_reasons"]
    assert "CORRIDOR_SCATTER_OVERLAP_EXCEEDED" in b_fail["failure_reasons"]
    fail_lines = _assert_clean_status(mar_step.format_metal_artifact_qc_status(b_fail), expected_lines=3)
    assert fail_lines[0] == _FROZEN_LINE1_PREFIX + "FAIL" + _FROZEN_LINE1_TAIL

    # 3) Verified chairside PASS
    origin = tuple(float(v) for v in affine[:3, 3])
    sup = tuple(float(v) for v in u_arr)
    b_pass = mar_step.evaluate_cbct_metal_artifact_qc(
        [
            ArtifactTargetCorridorSpec(f"{case_key}_IMP", "planned_implant", imp_start, imp_end, 2.0),
            ArtifactTargetCorridorSpec(f"{case_key}_FID", "fiducial_marker", fid_pt, fid_pt, 1.0),
        ],
        metal_sources=(),
        scan_axis=CbctScanAxisSpec(origin, sup, 8.0),
        scan_axis_calibrated=True,
        metal_segmentation_verified=True,
        case_tag=f"{case_key}_pass",
    )
    assert b_pass["upstream_status"] == "PASS"
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["adapter_reasons"] == ()
    assert b_pass["failure_reasons"] == ()
    assert b_pass["review_mode"] == "draft_ai"
    assert b_pass["requires_doctor_confirmation"] is True
    pass_lines = _assert_clean_status(mar_step.format_metal_artifact_qc_status(b_pass), expected_lines=3)
    assert pass_lines[0] == _FROZEN_LINE1_PREFIX + "PASS" + _FROZEN_LINE1_TAIL

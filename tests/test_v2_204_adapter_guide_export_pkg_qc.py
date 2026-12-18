"""Wave 25 Slice 7 (#204): Chairside adapter & hardened zero-echo preset for V2-156
Surgical Guide STL Print-Export Package Integrity, Embossed Tag & Sleeve-BOM QC.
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
import struct
import sys
from types import SimpleNamespace
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))

from ivn import frames  # noqa: E402
from ivn.guide_body import SleeveSeatSpec, bore_diameter_mm  # noqa: E402
from ivn.guide_export_package_qc import (  # noqa: E402
    EmbossedGuideLabelSpec,
    GuideExportPackageQC,
    GuideExportPackageThresholds,
    GuideSleeveBomEntry,
)
from ivn.guide_pipeline import GuidePipelineResult  # noqa: E402
from ivn.mesh_io import STL_RESEARCH_LABEL  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import guide_export_package_step as pkg_step  # noqa: E402


# ---------------------------------------------------------------------------
# Analytic watertight mesh fixtures (pure-Python/NumPy, exact radial bounds)
# ---------------------------------------------------------------------------


def _make_annular_cylinder_mesh(
    *,
    r_in: float,
    r_out: float,
    height: float,
    n_seg: int = 96,
    z_base: float = 0.0,
    center_xy: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed watertight hollow cylinder with exact inner bore radius ``r_in``."""
    cx, cy = center_xy
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    z0 = float(z_base)
    z1 = float(z_base + height)
    verts = np.zeros((4 * n_seg, 3), dtype=np.float64)
    # 0..n-1: outer bottom, n..2n-1: outer top, 2n..3n-1: inner bottom, 3n..4n-1: inner top
    verts[0:n_seg, 0] = cx + r_out * cos_a
    verts[0:n_seg, 1] = cy + r_out * sin_a
    verts[0:n_seg, 2] = z0

    verts[n_seg : 2 * n_seg, 0] = cx + r_out * cos_a
    verts[n_seg : 2 * n_seg, 1] = cy + r_out * sin_a
    verts[n_seg : 2 * n_seg, 2] = z1

    verts[2 * n_seg : 3 * n_seg, 0] = cx + r_in * cos_a
    verts[2 * n_seg : 3 * n_seg, 1] = cy + r_in * sin_a
    verts[2 * n_seg : 3 * n_seg, 2] = z0

    verts[3 * n_seg : 4 * n_seg, 0] = cx + r_in * cos_a
    verts[3 * n_seg : 4 * n_seg, 1] = cy + r_in * sin_a
    verts[3 * n_seg : 4 * n_seg, 2] = z1

    faces: List[Tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        ob0, ob1 = i, j
        ot0, ot1 = n_seg + i, n_seg + j
        ib0, ib1 = 2 * n_seg + i, 2 * n_seg + j
        it0, it1 = 3 * n_seg + i, 3 * n_seg + j
        # Outer wall (+radial normal)
        faces.append((ob0, ob1, ot1))
        faces.append((ob0, ot1, ot0))
        # Inner wall (-radial normal)
        faces.append((ib0, it1, ib1))
        faces.append((ib0, it0, it1))
        # Top cap (+z normal)
        faces.append((ot0, ot1, it1))
        faces.append((ot0, it1, it0))
        # Bottom cap (-z normal)
        faces.append((ob0, ib1, ob1))
        faces.append((ob0, ib0, ib1))
    return verts, np.asarray(faces, dtype=np.int64)


def _make_stepped_bore_cylinder_mesh(
    *,
    r_lower: float,
    r_upper: float,
    r_out: float,
    z_shoulder: float,
    height: float,
    n_seg: int = 96,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed watertight hollow cylinder with an internal stepped bore at ``z = z_shoulder``."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # 6 rings of n_seg vertices:
    # 0: outer bottom (z=0)
    # 1: outer top (z=height)
    # 2: inner bottom (z=0, r_lower)
    # 3: inner lower-shoulder (z=z_shoulder, r_lower)
    # 4: inner upper-shoulder (z=z_shoulder, r_upper)
    # 5: inner top (z=height, r_upper)
    rings = [
        (r_out, 0.0),
        (r_out, height),
        (r_lower, 0.0),
        (r_lower, z_shoulder),
        (r_upper, z_shoulder),
        (r_upper, height),
    ]
    verts = np.zeros((6 * n_seg, 3), dtype=np.float64)
    for r_idx, (rad, z_val) in enumerate(rings):
        sl = slice(r_idx * n_seg, (r_idx + 1) * n_seg)
        verts[sl, 0] = rad * cos_a
        verts[sl, 1] = rad * sin_a
        verts[sl, 2] = z_val

    faces: List[Tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        r0i, r0j = i, j
        r1i, r1j = n_seg + i, n_seg + j
        r2i, r2j = 2 * n_seg + i, 2 * n_seg + j
        r3i, r3j = 3 * n_seg + i, 3 * n_seg + j
        r4i, r4j = 4 * n_seg + i, 4 * n_seg + j
        r5i, r5j = 5 * n_seg + i, 5 * n_seg + j

        # Outer wall (+radial)
        faces.append((r0i, r0j, r1j))
        faces.append((r0i, r1j, r1i))
        # Top cap (+z)
        faces.append((r1i, r1j, r5j))
        faces.append((r1i, r5j, r5i))
        # Upper inner wall (-radial)
        faces.append((r4i, r5j, r4j))
        faces.append((r4i, r5i, r5j))
        # Horizontal shoulder step:
        # When r_upper > r_lower, r4 (outer) -> r3 (inner) with outward normal +z: (r4i, r4j, r3j), (r4i, r3j, r3i).
        # When r_upper < r_lower, r3 (outer) -> r4 (inner) with outward normal -z: (r3i, r4j, r3j), (r3i, r4i, r4j).
        if r_upper > r_lower:
            faces.append((r4i, r4j, r3j))
            faces.append((r4i, r3j, r3i))
        else:
            faces.append((r3i, r4j, r3j))
            faces.append((r3i, r4i, r4j))
        # Lower inner wall (-radial)
        faces.append((r2i, r3j, r2j))
        faces.append((r2i, r3i, r3j))
        # Bottom cap (-z)
        faces.append((r0i, r2j, r0j))
        faces.append((r0i, r2i, r2j))
    return verts, np.asarray(faces, dtype=np.int64)


def _merge_disjoint_meshes(
    meshes: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    v_list: List[np.ndarray] = []
    f_list: List[np.ndarray] = []
    offset = 0
    for v, f in meshes:
        v_list.append(v)
        f_list.append(f + offset)
        offset += int(v.shape[0])
    return np.vstack(v_list), np.vstack(f_list)


def _seat_to_dict(seat: Optional[SleeveSeatSpec]) -> Optional[dict]:
    if seat is None:
        return None
    return {
        "seat_diameter_mm": float(seat.seat_diameter_mm),
        "channel_diameter_mm": float(seat.channel_diameter_mm),
        "opening_side": str(seat.opening_side),
        "shoulder_from_bottom_mm": float(seat.shoulder_from_bottom_mm),
    }


def _make_synthetic_guide_result(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    sleeves_cfg: Optional[Sequence[dict]] = None,
    spacing_mm: float = 0.23,
    bore_gap_mm: float = 0.20,
    preview_only: Optional[bool] = False,
    include_preview_key: bool = True,
    sleeve_sources: Optional[List[dict]] = None,
    tmp_path: Optional[Path] = None,
) -> GuidePipelineResult:
    if sleeves_cfg is None:
        sleeves_cfg = [
            {
                "inner_diameter_mm": 3.0,
                "outer_diameter_mm": 6.95,
                "height_mm": 8.0,
                "offset_mm": 4.0,
                "axis_lps": (0.0, 0.0, -1.0),
                "bottom_center_lps": (0.0, 0.0, 0.0),
                "platform_lps": (0.0, 0.0, -4.0),
                "seat": None,
            }
        ]
    seats_objs: List[Optional[SleeveSeatSpec]] = []
    seats_md: List[Optional[dict]] = []
    sleeves_md: List[dict] = []
    for cfg in sleeves_cfg:
        seat = cfg.get("seat")
        seats_objs.append(seat)
        seats_md.append(_seat_to_dict(seat))
        h = float(cfg["height_mm"])
        ax = np.asarray(cfg["axis_lps"], dtype=np.float64)
        ax = ax / np.linalg.norm(ax)
        bot = np.asarray(cfg["bottom_center_lps"], dtype=np.float64)
        top = bot - h * ax
        sleeves_md.append(
            {
                "sleeve": {
                    "inner_diameter_mm": float(cfg["inner_diameter_mm"]),
                    "outer_diameter_mm": float(cfg["outer_diameter_mm"]),
                    "height_mm": h,
                    "offset_mm": float(cfg.get("offset_mm", 4.0)),
                },
                "axis_lps": [float(c) for c in ax],
                "platform_lps": [float(c) for c in cfg["platform_lps"]],
                "bottom_center_lps": [float(c) for c in bot],
                "top_center_lps": [float(c) for c in top],
                "reference_point_lps": [float(c) for c in bot],
            }
        )

    md: dict = {
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": "ESTIMATED",
        "approval_implied": False,
        "guide_parameters": {
            "spacing_mm": float(spacing_mm),
            "bore_gap_mm": float(bore_gap_mm),
            "n_sleeves": len(sleeves_cfg),
            "seats": seats_md,
        },
        "sleeves": sleeves_md,
    }
    if include_preview_key:
        md["preview_only"] = preview_only
    if sleeve_sources is not None:
        md["sleeve_sources"] = sleeve_sources

    guide_obj = SimpleNamespace(
        body=SimpleNamespace(vertices=verts, faces=faces),
        seats=tuple(seats_objs),
    )

    if tmp_path is not None:
        out_dir = tmp_path / "pkg_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        stl_p = out_dir / "guide.stl"
        md_p = out_dir / "metadata.json"
        n_tri = int(faces.shape[0])
        header = (STL_RESEARCH_LABEL + " | ESTIMATED").encode("ascii").ljust(80)
        stl_p.write_bytes(header + struct.pack("<I", n_tri) + bytes(50 * n_tri))
        md_p.write_text(json.dumps(md, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    else:
        stl_p = Path("/nonexistent/guide.stl")
        md_p = Path("/nonexistent/metadata.json")

    return GuidePipelineResult(guide_obj, stl_p, md_p, md)


def _valid_preset_dict() -> dict:
    return json.loads(pkg_step.DEFAULT_GUIDE_EXPORT_PACKAGE_QC_PRESET.read_text(encoding="utf-8"))


def _se3_transforms_4() -> List[np.ndarray]:
    shifts = (
        (1000.0, -750.0, 620.0),
        (-1120.0, 840.0, -530.0),
        (510.0, 1080.0, -920.0),
        (-680.0, -950.0, 1150.0),
    )
    out = []
    for seed, shift in zip((2041, 2042, 2043, 2044), shifts):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        out.append(tf)
    return out


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & Adversarial Zero-Echo Loader Tests (X-1, X-2)
# ---------------------------------------------------------------------------


def test_default_export_pkg_preset_schema_honesty_and_phi_clean():
    expected_path = _REPO_ROOT / "config" / "presets" / "guide_export_package_qc_ivn.json"
    assert pkg_step.DEFAULT_GUIDE_EXPORT_PACKAGE_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert raw["schema_version"] == 1
    assert raw["preset_id"] == "guide_export_package_qc_ivn_v1"
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["frame"] == "CBCT_LPS"
    assert raw["units"] == "mm"
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["requires_doctor_confirmation"] is True
    assert raw["printer_calibration_verified"] is False
    assert "/" not in raw["disclaimer_vi"]
    assert "\\" not in raw["disclaimer_vi"]

    cleaned = validate_clean_identifier(
        raw["disclaimer_vi"],
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )
    assert cleaned == raw["disclaimer_vi"]

    preset = pkg_step.load_guide_export_package_qc_preset()
    assert type(preset) is pkg_step.GuideExportPackageQCPreset
    assert preset.schema_version == 1
    assert preset.preset_id == "guide_export_package_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.requires_doctor_confirmation is True
    assert preset.printer_calibration_verified is False
    assert type(preset.export_profile) is GuideExportPackageThresholds
    assert type(preset.preview_profile) is GuideExportPackageThresholds
    assert preset.profile("export") is preset.export_profile
    assert preset.profile("preview") is preset.preview_profile
    assert preset.export_profile.max_bore_radius_error_mm < preset.preview_profile.max_bore_radius_error_mm
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="UNKNOWN_PROFILE"):
        preset.profile("clinical_bypass")


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return "   "


class _BadPathLikeBytes:
    def __fspath__(self) -> bytes:
        return b"/tmp/preset.json"


class _BadPathLikeRaises:
    def __fspath__(self) -> str:
        raise ValueError("SECRET_FSPATH_CANARY")


@pytest.mark.parametrize(
    "bad_path,expected_code",
    [
        (True, "INVALID_PRESET_PATH"),
        (False, "INVALID_PRESET_PATH"),
        (123, "INVALID_PRESET_PATH"),
        (4.5, "INVALID_PRESET_PATH"),
        (["a"], "INVALID_PRESET_PATH"),
        (b"/tmp/preset.json", "INVALID_PRESET_PATH"),
        (_BadPathLikeBytes(), "INVALID_PRESET_PATH"),
        (_BadPathLikeRaises(), "INVALID_PRESET_PATH"),
        ("", "EMPTY_PRESET_PATH"),
        ("   ", "EMPTY_PRESET_PATH"),
        (_BadPathLikeEmpty(), "EMPTY_PRESET_PATH"),
    ],
)
def test_preset_loader_rejects_bad_path_types_and_bytes_pathlike_zero_echo(bad_path, expected_code):
    with pytest.raises(pkg_step.GuideExportPackageStepError) as exc_info:
        pkg_step.load_guide_export_package_qc_preset(bad_path)
    msg = str(exc_info.value)
    assert expected_code in msg
    assert "SECRET_FSPATH_CANARY" not in msg
    assert exc_info.value.__cause__ is None


def test_preset_loader_filesystem_gates_symlink_size_utf8_toctou_zero_echo(tmp_path, monkeypatch):
    canary = "SECRET_PATIENT_CASE_CANARY_9914"
    # 1. Missing file zero-echo
    missing = tmp_path / canary / "missing_export_preset.json"
    with pytest.raises(pkg_step.GuideExportPackageStepError) as exc_miss:
        pkg_step.load_guide_export_package_qc_preset(missing)
    assert canary not in str(exc_miss.value)
    assert "missing_export_preset.json" not in str(exc_miss.value)
    assert str(tmp_path) not in str(exc_miss.value)
    assert exc_miss.value.__cause__ is None

    # 2. Directory (non-regular) rejected
    d = tmp_path / f"dir_{canary}"
    d.mkdir()
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="NOT_REGULAR_FILE") as exc_dir:
        pkg_step.load_guide_export_package_qc_preset(d)
    assert canary not in str(exc_dir.value)

    # 3. Symlink leaf & symlink parent rejected
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "preset.json"
    real_file.write_text(pkg_step.DEFAULT_GUIDE_EXPORT_PACKAGE_QC_PRESET.read_text(encoding="utf-8"), encoding="utf-8")

    sym_leaf = tmp_path / f"sym_leaf_{canary}.json"
    sym_leaf.symlink_to(real_file)
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="SYMLINK_PATH_REJECTED") as exc_sl:
        pkg_step.load_guide_export_package_qc_preset(sym_leaf)
    assert canary not in str(exc_sl.value)

    sym_parent = tmp_path / f"sym_parent_{canary}"
    sym_parent.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="SYMLINK_PATH_REJECTED") as exc_sp:
        pkg_step.load_guide_export_package_qc_preset(sym_parent / "preset.json")
    assert canary not in str(exc_sp.value)

    # 4. Oversized > 65536 bytes rejected
    big = tmp_path / f"big_{canary}.json"
    big.write_bytes(b" " * 65537)
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="PRESET_FILE_TOO_LARGE") as exc_big:
        pkg_step.load_guide_export_package_qc_preset(big)
    assert canary not in str(exc_big.value)

    # 5. Invalid UTF-8 rejected
    bad_utf8 = tmp_path / f"bad_utf8_{canary}.json"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="INVALID_UTF8") as exc_u8:
        pkg_step.load_guide_export_package_qc_preset(bad_utf8)
    assert canary not in str(exc_u8.value)

    # 6. Inode TOCTOU check catches swapped fd
    real_fstat = os.fstat

    def _spoof_fstat(fd: int):
        st = real_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_size=st.st_size,
            st_dev=st.st_dev,
            st_ino=st.st_ino + 999999,
        )

    monkeypatch.setattr(pkg_step._os, "fstat", _spoof_fstat)
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="INVALID_FILE_DESCRIPTOR"):
        pkg_step.load_guide_export_package_qc_preset(real_file)


def test_preset_loader_rejects_schema_and_policy_tampering_zero_echo(tmp_path):
    cases = [
        ("bsr_observed", lambda d: d.__setitem__("preset_source", "bsr_observed")),
        ("unknown_source", lambda d: d.__setitem__("preset_source", "CANARY_SRC_99")),
        ("bad_schema_ver", lambda d: d.__setitem__("schema_version", 2)),
        ("bool_schema_ver", lambda d: d.__setitem__("schema_version", True)),
        ("bad_frame", lambda d: d.__setitem__("frame", "RAS_CANARY")),
        ("bad_units", lambda d: d.__setitem__("units", "cm_CANARY")),
        ("bad_tier", lambda d: d.__setitem__("evidence_tier", "VERIFIED_CANARY")),
        ("bad_review_mode", lambda d: d.__setitem__("review_mode", "approved")),
        ("false_confirm", lambda d: d.__setitem__("requires_doctor_confirmation", False)),
        ("int_confirm", lambda d: d.__setitem__("requires_doctor_confirmation", 1)),
        ("true_printer_cal", lambda d: d.__setitem__("printer_calibration_verified", True)),
        ("int_printer_cal", lambda d: d.__setitem__("printer_calibration_verified", 0)),
        ("extra_top_key", lambda d: d.__setitem__("SECRET_TOP_CANARY", "VAL_1")),
        ("missing_slab", lambda d: d.pop("slab")),
        ("extra_slab_key", lambda d: d["slab"].__setitem__("SECRET_SLAB", 1.0)),
        ("zero_trim_voxels", lambda d: d["slab"].__setitem__("axial_end_trim_voxels", 0.0)),
        ("neg_min_trim", lambda d: d["slab"].__setitem__("min_axial_end_trim_mm", -0.1)),
        ("missing_def_lbl", lambda d: d.pop("default_embossed_label")),
        ("bad_lbl_prefix_token", lambda d: d["default_embossed_label"].__setitem__("label_prefix", "_CANARY_BAD")),
        ("f06_lbl_prefix", lambda d: d["default_embossed_label"].__setitem__("label_prefix", "LBL_850_HU")),
        ("extra_profile", lambda d: d["profiles"].__setitem__("clinical", dict(d["profiles"]["export"]))),
        ("missing_export_profile", lambda d: d["profiles"].pop("export")),
        ("extra_profile_key", lambda d: d["profiles"]["export"].__setitem__("SECRET_PROF", 1.0)),
        ("zero_bom_count", lambda d: d["profiles"]["export"].__setitem__("min_bom_sleeve_count", 0)),
        ("bool_bom_count", lambda d: d["profiles"]["export"].__setitem__("min_bom_sleeve_count", True)),
        ("inverted_vol", lambda d: d["profiles"]["export"].__setitem__("max_mesh_volume_mm3", 10.0)),
        ("inverted_relief", lambda d: d["profiles"]["preview"].__setitem__("max_emboss_relief_depth_mm", 0.2)),
        ("bool_bore_err", lambda d: d["profiles"]["export"].__setitem__("max_bore_radius_error_mm", False)),
        ("bad_preset_id", lambda d: d.__setitem__("preset_id", "_CANARY_LEAD")),
        ("f06_preset_id", lambda d: d.__setitem__("preset_id", "preset_850_HU")),
        ("slash_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Kiểm định C/I CANARY_SLASH")),
        ("f06_hu_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Giá trị 850 HU CANARY_F06")),
        ("f06_cort_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Đo cortical CANARY_CORT")),
        ("phi_email_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Liên hệ doctor@clinic.vn CANARY")),
        ("bidi_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "An toàn \u202e CANARY_BIDI")),
        ("ws_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "  CANARY_PAD  ")),
    ]
    for name, mutator in cases:
        data = _valid_preset_dict()
        mutator(data)
        p = tmp_path / f"bad_{name}_CANARYFILE.json"
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(pkg_step.GuideExportPackageStepError) as exc_info:
            pkg_step.load_guide_export_package_qc_preset(p)
        msg = str(exc_info.value)
        assert "CANARY" not in msg, f"canary leaked in {name}: {msg}"
        assert "doctor@clinic.vn" not in msg
        assert "850" not in msg
        assert str(tmp_path) not in msg
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize("bad_literal", ["NaN", "Infinity", "-Infinity"])
def test_preset_loader_rejects_non_finite_neg_zero_dup_keys_and_json_monkeypatch(tmp_path, monkeypatch, bad_literal):
    raw_text = pkg_step.DEFAULT_GUIDE_EXPORT_PACKAGE_QC_PRESET.read_text(encoding="utf-8")
    p = tmp_path / f"CANARY_{bad_literal}.json"
    p.write_text(raw_text.replace("50.0", bad_literal, 1), encoding="utf-8")
    with pytest.raises(pkg_step.GuideExportPackageStepError) as exc_info:
        pkg_step.load_guide_export_package_qc_preset(p)
    assert "CANARY" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    p_nz = tmp_path / "CANARY_negzero.json"
    p_nz.write_text(raw_text.replace('"min_axial_end_trim_mm": 0.3', '"min_axial_end_trim_mm": -0.0'), encoding="utf-8")
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="NEGATIVE_ZERO_REJECTED") as exc_nz:
        pkg_step.load_guide_export_package_qc_preset(p_nz)
    assert "CANARY" not in str(exc_nz.value)

    p_dup = tmp_path / "CANARY_dup.json"
    p_dup.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="DUPLICATE_JSON_KEY") as exc_dup:
        pkg_step.load_guide_export_package_qc_preset(p_dup)
    assert "CANARY" not in str(exc_dup.value)

    # Post-import monkeypatching of json.loads cannot hijack module-bound _JSON_LOADS
    monkeypatch.setattr(json, "loads", lambda *_a, **_kw: {"hijacked": True})
    loaded = pkg_step.load_guide_export_package_qc_preset()
    assert loaded.preset_id == "guide_export_package_qc_ivn_v1"


# ---------------------------------------------------------------------------
# 2. Adapter Geometry, Opus Overrides (204-1..204-5), Read-Only & SE(3) Tests
# ---------------------------------------------------------------------------


def test_adapter_plain_bore_exact_radius_and_trimmed_slab_height():
    # inner_d = 3.0, bore_gap = 0.20 => bore_diameter_mm(3.0, 0.20) = 3.20 => expected r = 1.60 mm
    exp_r = 0.5 * bore_diameter_mm(3.0, 0.20)
    assert exp_r == pytest.approx(1.60)
    v, f = _make_annular_cylinder_mesh(r_in=exp_r, r_out=5.0, height=8.0)
    res = _make_synthetic_guide_result(v, f, spacing_mm=0.23, bore_gap_mm=0.20, preview_only=False)

    bundle = pkg_step.evaluate_guide_result_export_package_qc(res)
    qc = bundle["qc"]
    assert type(qc) is GuideExportPackageQC
    assert bundle["profile"] == "export"
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.n_bom_sleeves == 1
    assert qc.n_open_matched_sleeves == 1
    assert qc.per_sleeve[0].expected_bore_radius_mm == pytest.approx(1.60)
    assert qc.max_bore_radius_error_mm is not None and qc.max_bore_radius_error_mm < 0.01

    # Verify trimmed slab height invariant (Trap 4): sleeve_height_mm == z1 - z0 == ||exit - entry||
    bom0 = qc.sleeve_bom[0]
    trim_mm = max(0.30, 1.5 * 0.23)
    expected_slab_h = (8.0 - trim_mm) - trim_mm
    assert bom0.sleeve_height_mm == pytest.approx(expected_slab_h, abs=1e-12)
    seg_len = float(np.linalg.norm(np.asarray(bom0.exit_lps) - np.asarray(bom0.entry_lps)))
    assert seg_len == pytest.approx(bom0.sleeve_height_mm, abs=1e-12)

    # Wrong bore radius fails cleanly with SLEEVE_BORE_RADIUS_MISMATCH
    v_bad, f_bad = _make_annular_cylinder_mesh(r_in=1.05, r_out=5.0, height=8.0)
    res_bad = _make_synthetic_guide_result(v_bad, f_bad, spacing_mm=0.23, bore_gap_mm=0.20, preview_only=False)
    b_bad = pkg_step.evaluate_guide_result_export_package_qc(res_bad)
    assert b_bad["qc"].status == "FAIL"
    assert "SLEEVE_BORE_RADIUS_MISMATCH" in b_bad["qc"].failure_reasons


@pytest.mark.parametrize("opening_side", ["coronal", "apical"])
def test_adapter_stepped_seat_uses_seat_diameter_without_adding_bore_gap(opening_side):
    # Opus 204-3: stepped seat carved radius is 0.5 * seat_diameter_mm (do NOT add bore_gap_mm!).
    # Use a large bore_gap_mm = 0.80 so mistakenly adding 0.5 * bore_gap_mm (+0.40 mm) would fail!
    # Keep r_chan = 2.85 > r_seat - max_bore_err_thr (3.10 - 0.35 = 2.75) so V2-156's extended
    # through-cylinder clearance gate (guide_export_package_qc.py:3087-3131) passes while proving
    # both the exact stepped-seat slab selection and exact r_seat = 3.10 mm radius.
    seat = SleeveSeatSpec(
        seat_diameter_mm=6.20,
        channel_diameter_mm=5.70,
        opening_side=opening_side,
        shoulder_from_bottom_mm=3.50,
    )
    if opening_side == "coronal":
        r_lower, r_upper = 2.85, 3.10
    else:
        r_lower, r_upper = 3.10, 2.85
    v, f = _make_stepped_bore_cylinder_mesh(
        r_lower=r_lower,
        r_upper=r_upper,
        r_out=5.80,
        z_shoulder=3.50,
        height=8.0,
    )
    res = _make_synthetic_guide_result(
        v,
        f,
        sleeves_cfg=[
            {
                "inner_diameter_mm": 3.0,
                "outer_diameter_mm": 6.95,
                "height_mm": 8.0,
                "offset_mm": 4.0,
                "axis_lps": (0.0, 0.0, -1.0),
                "bottom_center_lps": (0.0, 0.0, 0.0),
                "platform_lps": (0.0, 0.0, -4.0),
                "seat": seat,
            }
        ],
        spacing_mm=0.23,
        bore_gap_mm=0.80,
        preview_only=False,
    )
    bundle = pkg_step.evaluate_guide_result_export_package_qc(res)
    qc = bundle["qc"]
    assert qc.is_watertight_manifold is True
    assert qc.status == "PASS"
    assert qc.per_sleeve[0].expected_bore_radius_mm == pytest.approx(3.10, abs=1e-12)
    assert qc.max_bore_radius_error_mm is not None and qc.max_bore_radius_error_mm < 0.02

    bom0 = qc.sleeve_bom[0]
    trim_mm = max(0.30, 1.5 * 0.23)
    if opening_side == "coronal":
        assert bom0.exit_lps[2] == pytest.approx(3.50 + trim_mm, abs=1e-12)
        assert bom0.entry_lps[2] == pytest.approx(8.0 - trim_mm, abs=1e-12)
    else:
        assert bom0.exit_lps[2] == pytest.approx(trim_mm, abs=1e-12)
        assert bom0.entry_lps[2] == pytest.approx(3.50 - trim_mm, abs=1e-12)
    seg_len = float(np.linalg.norm(np.asarray(bom0.exit_lps) - np.asarray(bom0.entry_lps)))
    assert bom0.sleeve_height_mm == pytest.approx(seg_len, abs=1e-12)

    assert bundle["has_stepped_seat_engine_unsupported"] is False
    assert bundle["stepped_seat_engine_unsupported_sleeves"] == (False,)
    assert bundle["overall_status"] == "PASS"
    assert bundle["adapter_reasons"] == ()
    assert bundle["effective_failure_reasons"] == ()

    # P1-1 Option (a): Deep BSR stepped seat (6.2 / 3.2 mm -> r_chan = 1.60 < r_seat - thr = 2.75):
    # Raw frozen V2-156 qc is kept untouched, while the adapter detects engine incompatibility and
    # downgrades the effective verdict to UNKNOWN + STEPPED_SEAT_ENGINE_UNSUPPORTED (NEVER displaying
    # misleading FAIL / SLEEVE_BORE_MISSING_OR_OBSTRUCTED / "khớp 0 trên 1 ống").
    deep_seat = SleeveSeatSpec(6.20, 3.20, opening_side, 3.50)
    r_lo_d, r_hi_d = (1.60, 3.10) if opening_side == "coronal" else (3.10, 1.60)
    vd, fd = _make_stepped_bore_cylinder_mesh(
        r_lower=r_lo_d, r_upper=r_hi_d, r_out=5.80, z_shoulder=3.50, height=8.0
    )
    res_deep = _make_synthetic_guide_result(
        vd,
        fd,
        sleeves_cfg=[
            {
                "inner_diameter_mm": 3.0,
                "outer_diameter_mm": 6.95,
                "height_mm": 8.0,
                "offset_mm": 4.0,
                "axis_lps": (0.0, 0.0, -1.0),
                "bottom_center_lps": (0.0, 0.0, 0.0),
                "platform_lps": (0.0, 0.0, -4.0),
                "seat": deep_seat,
            }
        ],
        spacing_mm=0.23,
        bore_gap_mm=0.20,
        preview_only=False,
    )
    b_deep = pkg_step.evaluate_guide_result_export_package_qc(res_deep)
    # Raw engine qc preserved untouched
    assert b_deep["qc"].is_watertight_manifold is True
    assert b_deep["qc"].per_sleeve[0].expected_bore_radius_mm == pytest.approx(3.10, abs=1e-12)
    assert b_deep["qc"].status == "FAIL"
    assert b_deep["qc"].failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
    # Effective chairside verdict downgraded cleanly to UNKNOWN
    assert b_deep["has_stepped_seat_engine_unsupported"] is True
    assert b_deep["stepped_seat_engine_unsupported_sleeves"] == (True,)
    assert b_deep["overall_status"] == "UNKNOWN"
    assert b_deep["adapter_reasons"] == ("STEPPED_SEAT_ENGINE_UNSUPPORTED",)
    assert b_deep["effective_failure_reasons"] == ("STEPPED_SEAT_ENGINE_UNSUPPORTED",)

    txt_deep = pkg_step.format_guide_export_package_qc_status(b_deep)
    lines_deep = txt_deep.splitlines()
    assert len(lines_deep) == 3
    assert "[BẢN XUẤT]: UNKNOWN" in lines_deep[0]
    assert "FAIL" not in lines_deep[0]
    assert "STEPPED_SEAT_ENGINE_UNSUPPORTED" in lines_deep[1]
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" not in txt_deep
    assert "khớp 0 trên 1 ống" not in txt_deep
    assert (
        "máng hốc bậc thang: engine V2-156 chỉ mô hình lỗ trụ đơn nên không đánh giá lỗ bậc thang "
        "(dùng QC khít ống dẫn V2-107)"
    ) in lines_deep[2]
    assert "/" not in txt_deep and "\\" not in txt_deep
    for line in lines_deep:
        validate_clean_identifier(
            line,
            field_name="stepped_status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )


def test_adapter_stepped_seat_preserves_fail_on_real_defects_and_tamper_guards():
    # Production BSR stepped seat (6.2 / 3.2 mm, shoulder 3.0, height 8.0) on BOTH preview and export
    seat_bsr = SleeveSeatSpec(6.20, 3.20, "coronal", 3.0)
    v_bsr, f_bsr = _make_stepped_bore_cylinder_mesh(
        r_lower=1.60, r_upper=3.10, r_out=5.80, z_shoulder=3.0, height=8.0
    )
    cfg_bsr = [
        {
            "inner_diameter_mm": 3.0,
            "outer_diameter_mm": 6.95,
            "height_mm": 8.0,
            "offset_mm": 4.0,
            "axis_lps": (0.0, 0.0, -1.0),
            "bottom_center_lps": (0.0, 0.0, 0.0),
            "platform_lps": (0.0, 0.0, -4.0),
            "seat": seat_bsr,
        }
    ]

    # 1. Preview profile (0.38 mm, max_bore_err=0.75 -> 1.60 < 3.10 - 0.75 = 2.35): also UNKNOWN, not FAIL
    res_prev = _make_synthetic_guide_result(v_bsr, f_bsr, sleeves_cfg=cfg_bsr, spacing_mm=0.38, preview_only=True)
    b_prev = pkg_step.evaluate_guide_result_export_package_qc(res_prev)
    assert b_prev["has_stepped_seat_engine_unsupported"] is True
    assert b_prev["overall_status"] == "UNKNOWN"
    assert b_prev["effective_failure_reasons"] == ("STEPPED_SEAT_ENGINE_UNSUPPORTED",)
    txt_prev = pkg_step.format_guide_export_package_qc_status(b_prev)
    assert "[XEM TRƯỚC NHÁP]: UNKNOWN" in txt_prev
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" not in txt_prev
    assert "khớp 0 trên 1 ống" not in txt_prev

    # 2. Stepped seat + REAL embossed label defect -> MUST stay FAIL (never hide real defects!)
    res_exp = _make_synthetic_guide_result(v_bsr, f_bsr, sleeves_cfg=cfg_bsr, spacing_mm=0.23, preview_only=False)
    tiny_label = EmbossedGuideLabelSpec("IVN-TINY", 1.0, 0.6, 0.45)  # < min_emboss_char_height_mm (2.0)
    b_fail_lbl = pkg_step.evaluate_guide_result_export_package_qc(res_exp, embossed_label=tiny_label)
    assert b_fail_lbl["has_stepped_seat_engine_unsupported"] is True
    assert b_fail_lbl["overall_status"] == "FAIL"
    assert b_fail_lbl["adapter_reasons"] == ("STEPPED_SEAT_ENGINE_UNSUPPORTED",)
    assert b_fail_lbl["effective_failure_reasons"] == (
        "EMBOSS_CHARACTER_TOO_SMALL",
        "STEPPED_SEAT_ENGINE_UNSUPPORTED",
    )
    txt_lbl = pkg_step.format_guide_export_package_qc_status(b_fail_lbl)
    assert "[BẢN XUẤT]: FAIL" in txt_lbl
    assert "EMBOSS_CHARACTER_TOO_SMALL" in txt_lbl
    assert "STEPPED_SEAT_ENGINE_UNSUPPORTED" in txt_lbl
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" not in txt_lbl
    assert "dùng QC khít ống dẫn V2-107" in txt_lbl
    for line in txt_lbl.splitlines():
        validate_clean_identifier(
            line,
            field_name="stepped_fail_lbl_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )

    # 3. Stepped seat + REAL volume/bbox violation (> 80000 mm3 & extent > 140 mm) -> MUST stay FAIL!
    v_huge, f_huge = _make_stepped_bore_cylinder_mesh(
        r_lower=1.60, r_upper=3.10, r_out=75.0, z_shoulder=3.0, height=8.0
    )
    res_vol = _make_synthetic_guide_result(v_huge, f_huge, sleeves_cfg=cfg_bsr, spacing_mm=0.23, preview_only=False)
    b_fail_vol = pkg_step.evaluate_guide_result_export_package_qc(res_vol)
    assert b_fail_vol["has_stepped_seat_engine_unsupported"] is True
    assert b_fail_vol["overall_status"] == "FAIL"
    assert "MESH_VOLUME_OUT_OF_RANGE" in b_fail_vol["effective_failure_reasons"]
    assert "BOUNDING_BOX_EXCEEDED" in b_fail_vol["effective_failure_reasons"]
    assert "STEPPED_SEAT_ENGINE_UNSUPPORTED" in b_fail_vol["effective_failure_reasons"]
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" not in b_fail_vol["effective_failure_reasons"]

    # 4. Tamper-proofing in formatter: inconsistent stepped flags / forged status -> UNKNOWN (QC_UNAVAILABLE)
    unk = pkg_step.format_guide_export_package_qc_status(None)
    tampered_cases = [
        {**b_prev, "overall_status": "PASS"},
        {**b_prev, "has_stepped_seat_engine_unsupported": False},
        {**b_prev, "stepped_seat_engine_unsupported_sleeves": (False,)},
        {**b_prev, "stepped_seat_engine_unsupported_sleeves": (True, True)},
        {**b_prev, "adapter_reasons": ()},
        {**b_prev, "effective_failure_reasons": ()},
        {**b_fail_lbl, "overall_status": "UNKNOWN", "effective_failure_reasons": ("STEPPED_SEAT_ENGINE_UNSUPPORTED",)},
    ]
    for bad in tampered_cases:
        assert pkg_step.format_guide_export_package_qc_status(bad) == unk


@pytest.mark.parametrize("opening_side", ["coronal", "apical"])
def test_adapter_slab_validity_rejects_shoulder_in_lip_zone_and_thin_slab(opening_side):
    # Opus 204-3: shoulder > height_mm (in lip zone) must fail closed in BOTH opening directions!
    v, f = _make_annular_cylinder_mesh(r_in=3.10, r_out=5.80, height=8.0)
    seat_lip = SleeveSeatSpec(
        seat_diameter_mm=6.20,
        channel_diameter_mm=3.20,
        opening_side=opening_side,
        shoulder_from_bottom_mm=8.50,  # > height_mm (8.0)
    )
    res_lip = _make_synthetic_guide_result(
        v,
        f,
        sleeves_cfg=[
            {
                "inner_diameter_mm": 3.0,
                "outer_diameter_mm": 6.95,
                "height_mm": 8.0,
                "axis_lps": (0.0, 0.0, -1.0),
                "bottom_center_lps": (0.0, 0.0, 0.0),
                "platform_lps": (0.0, 0.0, -4.0),
                "seat": seat_lip,
            }
        ],
    )
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="SHOULDER_OUTSIDE_SLEEVE_HEIGHT"):
        pkg_step.evaluate_guide_result_export_package_qc(res_lip)

    # Thin slab (< min_eval_slab_height_mm = 0.80) fails closed
    seat_thin = SleeveSeatSpec(
        seat_diameter_mm=6.20,
        channel_diameter_mm=3.20,
        opening_side="coronal",
        shoulder_from_bottom_mm=7.00,  # z0 = 7.345, z1 = 7.655 => slab_h = 0.31 < 0.80
    )
    res_thin = _make_synthetic_guide_result(
        v,
        f,
        sleeves_cfg=[
            {
                "inner_diameter_mm": 3.0,
                "outer_diameter_mm": 6.95,
                "height_mm": 8.0,
                "axis_lps": (0.0, 0.0, -1.0),
                "bottom_center_lps": (0.0, 0.0, 0.0),
                "platform_lps": (0.0, 0.0, -4.0),
                "seat": seat_thin,
            }
        ],
    )
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="INVALID_SLEEVE_EVAL_SLAB"):
        pkg_step.evaluate_guide_result_export_package_qc(res_thin)


def test_adapter_seat_crosscheck_mismatch_fails_closed():
    v, f = _make_annular_cylinder_mesh(r_in=3.10, r_out=5.80, height=8.0)
    seat = SleeveSeatSpec(6.20, 3.20, "coronal", 3.0)
    res = _make_synthetic_guide_result(
        v,
        f,
        sleeves_cfg=[
            {
                "inner_diameter_mm": 3.0,
                "outer_diameter_mm": 6.95,
                "height_mm": 8.0,
                "axis_lps": (0.0, 0.0, -1.0),
                "bottom_center_lps": (0.0, 0.0, 0.0),
                "platform_lps": (0.0, 0.0, -4.0),
                "seat": seat,
            }
        ],
    )
    # Tamper metadata seat diameter while keeping guide.seats intact
    res.metadata["guide_parameters"]["seats"][0]["seat_diameter_mm"] = 6.50
    with pytest.raises(pkg_step.GuideExportPackageStepError, match="SEAT_PARAMETER_MISMATCH"):
        pkg_step.evaluate_guide_result_export_package_qc(res)


def test_adapter_catalog_ref_priority_and_phi_fallback_opus_204_1():
    v, f = _make_annular_cylinder_mesh(r_in=1.60, r_out=5.0, height=8.0)

    # Case 1: sleeve_sources[0]["sleeve_ref"] used (NOT nonexistent s_md["catalog_ref"])
    res_src = _make_synthetic_guide_result(
        v,
        f,
        sleeve_sources=[{"catalog_ref": "IMP-40", "source": "catalog", "sleeve_ref": "BSB-SLV-495"}],
    )
    # Even if a bogus key existed on sleeves[0], sleeve_sources["sleeve_ref"] wins
    res_src.metadata["sleeves"][0]["catalog_ref"] = "WRONG-KEY-IGNORED"
    b_src = pkg_step.evaluate_guide_result_export_package_qc(res_src)
    assert b_src["qc"].sleeve_bom[0].catalog_ref == "BSB-SLV-495"
    assert b_src["has_unspecified_sleeve_ref"] is False
    assert b_src["catalog_ref_sources"] == ("sleeve_sources",)
    txt_src = pkg_step.format_guide_export_package_qc_status(b_src)
    assert "UNSPECIFIED-SLEEVE" not in txt_src

    # Case 2: explicit caller catalog_refs overrides sleeve_sources
    b_caller = pkg_step.evaluate_guide_result_export_package_qc(res_src, catalog_refs=["CALLER-SLV-99"])
    assert b_caller["qc"].sleeve_bom[0].catalog_ref == "CALLER-SLV-99"
    assert b_caller["has_unspecified_sleeve_ref"] is False
    assert b_caller["catalog_ref_sources"] == ("caller",)

    # Case 3: sleeve_ref is None (typical pose-based guide without catalog review) -> UNSPECIFIED-SLEEVE + disclosure
    res_none = _make_synthetic_guide_result(
        v,
        f,
        sleeve_sources=[{"catalog_ref": None, "source": "pose", "sleeve_ref": None}],
    )
    b_none = pkg_step.evaluate_guide_result_export_package_qc(res_none)
    assert b_none["qc"].sleeve_bom[0].catalog_ref == "UNSPECIFIED-SLEEVE"
    assert b_none["has_unspecified_sleeve_ref"] is True
    assert b_none["catalog_ref_sources"] == ("unspecified_fallback",)
    txt_none = pkg_step.format_guide_export_package_qc_status(b_none)
    assert "UNSPECIFIED-SLEEVE" in txt_none

    # Case 4: sleeve_sources[0]["sleeve_ref"] rejected by _guard_id (PHI leak) -> UNSPECIFIED-SLEEVE + zero echo!
    res_phi = _make_synthetic_guide_result(
        v,
        f,
        sleeve_sources=[{"catalog_ref": None, "source": "catalog", "sleeve_ref": "PatientName-NguyenVanA"}],
    )
    b_phi = pkg_step.evaluate_guide_result_export_package_qc(res_phi)
    assert b_phi["qc"].sleeve_bom[0].catalog_ref == "UNSPECIFIED-SLEEVE"
    assert b_phi["has_unspecified_sleeve_ref"] is True
    txt_phi = pkg_step.format_guide_export_package_qc_status(b_phi)
    assert "PatientName" not in txt_phi
    assert "Nguyen" not in txt_phi
    assert "UNSPECIFIED-SLEEVE" in txt_phi

    # Case 5: explicit caller catalog_refs with PHI fails closed (does NOT silently fall back)
    with pytest.raises(pkg_step.GuideExportPackageStepError) as exc_phi:
        pkg_step.evaluate_guide_result_export_package_qc(res_none, catalog_refs=["PatientName-Leak"])
    assert "PatientName" not in str(exc_phi.value)


def test_adapter_profile_selection_missing_preview_only_selects_export_opus_204_4():
    # Use a bore error of 0.50 mm: passes preview (0.75 mm) but FAILS stricter export (0.35 mm)!
    v, f = _make_annular_cylinder_mesh(r_in=2.10, r_out=5.5, height=8.0)  # expected plain r = 1.60 -> err = 0.50 mm

    res_prev = _make_synthetic_guide_result(v, f, spacing_mm=0.38, bore_gap_mm=0.20, preview_only=True)
    b_prev = pkg_step.evaluate_guide_result_export_package_qc(res_prev)
    assert b_prev["profile"] == "preview"
    assert b_prev["qc"].status == "PASS"

    res_exp = _make_synthetic_guide_result(v, f, spacing_mm=0.23, bore_gap_mm=0.20, preview_only=False)
    b_exp = pkg_step.evaluate_guide_result_export_package_qc(res_exp)
    assert b_exp["profile"] == "export"
    assert b_exp["qc"].status == "FAIL"
    assert "SLEEVE_BORE_RADIUS_MISMATCH" in b_exp["qc"].failure_reasons

    # Missing preview_only key MUST select stricter "export" profile!
    res_missing = _make_synthetic_guide_result(
        v, f, spacing_mm=0.23, bore_gap_mm=0.20, include_preview_key=False
    )
    assert "preview_only" not in res_missing.metadata
    b_missing = pkg_step.evaluate_guide_result_export_package_qc(res_missing)
    assert b_missing["profile"] == "export"
    assert b_missing["qc"].status == "FAIL"
    assert "SLEEVE_BORE_RADIUS_MISMATCH" in b_missing["qc"].failure_reasons

    # Non-bool preview_only fails closed
    for bad_flag in (1, 0, "true", None):
        res_bad_flag = _make_synthetic_guide_result(v, f, preview_only=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(pkg_step.GuideExportPackageStepError, match="INVALID_PREVIEW_ONLY_FLAG"):
            pkg_step.evaluate_guide_result_export_package_qc(res_bad_flag)


def test_adapter_strictly_readonly_metadata_files_and_review_graph_opus_204_2(tmp_path):
    v, f = _make_annular_cylinder_mesh(r_in=1.60, r_out=5.0, height=8.0)
    res = _make_synthetic_guide_result(
        v,
        f,
        sleeve_sources=[{"catalog_ref": "IMP-40", "source": "catalog", "sleeve_ref": "SLV-REF-1"}],
        tmp_path=tmp_path,
    )
    md_before = copy.deepcopy(res.metadata)
    md_bytes_sha_before = hashlib.sha256(res.metadata_path.read_bytes()).hexdigest()
    stl_bytes_sha_before = hashlib.sha256(res.stl_path.read_bytes()).hexdigest()

    rg = ReviewGraph()
    rg.add(Artifact("g1", "guide"))
    rg_before = copy.deepcopy((rg.a, rg.log))

    bundle = pkg_step.evaluate_guide_result_export_package_qc(res, case_tag="STEP7-RO", review_graph=rg)

    assert res.metadata == md_before
    assert hashlib.sha256(res.metadata_path.read_bytes()).hexdigest() == md_bytes_sha_before
    assert hashlib.sha256(res.stl_path.read_bytes()).hexdigest() == stl_bytes_sha_before
    assert (rg.a, rg.log) == rg_before
    assert bundle["diagnostics"]["review_graph_attached"] is True
    assert bundle["diagnostics"]["review_graph_mutated"] is False


def test_adapter_se3_1000mm_invariance_and_multi_sleeve():
    v0, f0 = _make_annular_cylinder_mesh(r_in=1.60, r_out=5.0, height=8.0)
    res0 = _make_synthetic_guide_result(v0, f0)
    b0 = pkg_step.evaluate_guide_result_export_package_qc(res0)
    assert b0["qc"].status == "PASS"

    for tf in _se3_transforms_4():
        R = tf[:3, :3]
        t = tf[:3, 3]
        v_tf = (v0 @ R.T) + t[None, :]
        ax_tf = R @ np.array([0.0, 0.0, -1.0])
        bot_tf = t
        plat_tf = (R @ np.array([0.0, 0.0, -4.0])) + t
        res_tf = _make_synthetic_guide_result(
            v_tf,
            f0,
            sleeves_cfg=[
                {
                    "inner_diameter_mm": 3.0,
                    "outer_diameter_mm": 6.95,
                    "height_mm": 8.0,
                    "axis_lps": tuple(float(c) for c in ax_tf),
                    "bottom_center_lps": tuple(float(c) for c in bot_tf),
                    "platform_lps": tuple(float(c) for c in plat_tf),
                    "seat": None,
                }
            ],
        )
        b_tf = pkg_step.evaluate_guide_result_export_package_qc(res_tf)
        assert b_tf["qc"].status == "PASS"
        assert b_tf["qc"].mesh_volume_mm3 == pytest.approx(b0["qc"].mesh_volume_mm3, rel=1e-6)
        assert b_tf["qc"].max_bore_radius_error_mm == pytest.approx(b0["qc"].max_bore_radius_error_mm, abs=1e-6)

    # Multi-sleeve (2 distinct sleeves)
    va, fa = _make_annular_cylinder_mesh(r_in=1.60, r_out=4.5, height=8.0, center_xy=(-12.0, 0.0))
    vb, fb = _make_annular_cylinder_mesh(r_in=1.60, r_out=4.5, height=8.0, center_xy=(12.0, 0.0))
    v2, f2 = _merge_disjoint_meshes([(va, fa), (vb, fb)])
    res2 = _make_synthetic_guide_result(
        v2,
        f2,
        sleeves_cfg=[
            {
                "inner_diameter_mm": 3.0,
                "outer_diameter_mm": 6.95,
                "height_mm": 8.0,
                "axis_lps": (0.0, 0.0, -1.0),
                "bottom_center_lps": (-12.0, 0.0, 0.0),
                "platform_lps": (-12.0, 0.0, -4.0),
                "seat": None,
            },
            {
                "inner_diameter_mm": 3.0,
                "outer_diameter_mm": 6.95,
                "height_mm": 8.0,
                "axis_lps": (0.0, 0.0, -1.0),
                "bottom_center_lps": (12.0, 0.0, 0.0),
                "platform_lps": (12.0, 0.0, -4.0),
                "seat": None,
            },
        ],
        sleeve_sources=[
            {"catalog_ref": "IMP-1", "source": "catalog", "sleeve_ref": "SLV-A"},
            {"catalog_ref": "IMP-2", "source": "catalog", "sleeve_ref": "SLV-B"},
        ],
    )
    b2 = pkg_step.evaluate_guide_result_export_package_qc(res2)
    assert b2["qc"].status == "PASS"
    assert b2["qc"].n_bom_sleeves == 2
    assert b2["qc"].n_open_matched_sleeves == 2
    txt2 = pkg_step.format_guide_export_package_qc_status(b2)
    assert "khớp 2 trên 2 ống" in txt2


def test_adapter_evaluator_binding_immune_to_post_import_monkeypatch(monkeypatch):
    import ivn.guide_export_package_qc as core_mod

    v, f = _make_annular_cylinder_mesh(r_in=1.60, r_out=5.0, height=8.0)
    res = _make_synthetic_guide_result(v, f)
    monkeypatch.setattr(
        core_mod,
        "evaluate_guide_export_package_qc",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("HIJACKED")),
    )
    bundle = pkg_step.evaluate_guide_result_export_package_qc(res)
    assert bundle["qc"].status == "PASS"


# ---------------------------------------------------------------------------
# 3. Vietnamese Status Formatter, Trim 3 (No Hex SHA) & X-2 Guard Compliance
# ---------------------------------------------------------------------------


def test_format_guide_export_package_qc_status_trim3_phi_clean_and_zero_echo():
    v, f = _make_annular_cylinder_mesh(r_in=1.60, r_out=5.0, height=8.0)
    res_exp = _make_synthetic_guide_result(v, f, preview_only=False)
    b_exp = pkg_step.evaluate_guide_result_export_package_qc(res_exp, case_tag="EXP-46")

    txt_exp = pkg_step.format_guide_export_package_qc_status(b_exp)
    lines = txt_exp.splitlines()
    assert len(lines) == 3
    assert "[BẢN XUẤT]: PASS" in lines[0]
    assert "ESTIMATED" in lines[0]
    assert "draft_ai" in lines[0]
    assert "cần bác sĩ xác nhận" in lines[0]
    assert "khớp 1 trên 1 ống" in lines[1]
    assert "printer_calibration_verified=False" in lines[2]
    assert "chưa khắc hình học lên lưới" in lines[2]
    assert "UNSPECIFIED-SLEEVE" in lines[2]
    assert "/" not in txt_exp
    assert "\\" not in txt_exp
    # Trim 3: NO manifest_sha256 hex (neither full 64-hex nor 12-hex prefix) in prose!
    sha = b_exp["manifest_sha256"]
    assert len(sha) == 64
    assert sha not in txt_exp
    assert sha[:12] not in txt_exp

    # Preview badge & explicit caller embossed_label + catalog_refs
    res_prev = _make_synthetic_guide_result(v, f, spacing_mm=0.38, preview_only=True)
    lbl = EmbossedGuideLabelSpec("IVN-CASE-46", 2.6, 0.65, 0.50)
    b_prev = pkg_step.evaluate_guide_result_export_package_qc(
        res_prev, embossed_label=lbl, catalog_refs=["BSB-SLV-495"], case_tag="PREV-46"
    )
    txt_prev = pkg_step.format_guide_export_package_qc_status(b_prev)
    assert "[XEM TRƯỚC NHÁP]: PASS" in txt_prev
    assert "UNSPECIFIED-SLEEVE" not in txt_prev
    assert b_prev["manifest_sha256"][:12] not in txt_prev

    # FAIL case
    v_bad, f_bad = _make_annular_cylinder_mesh(r_in=1.0, r_out=5.0, height=8.0)
    b_fail = pkg_step.evaluate_guide_result_export_package_qc(_make_synthetic_guide_result(v_bad, f_bad))
    txt_fail = pkg_step.format_guide_export_package_qc_status(b_fail)
    assert "[BẢN XUẤT]: FAIL" in txt_fail
    assert "SLEEVE_BORE_RADIUS_MISMATCH" in txt_fail

    # Fail-closed static zero-echo UNKNOWN
    unk_err = pkg_step.format_guide_export_package_qc_status(None, error_code="SECRET_ERR_4412")
    assert "UNKNOWN (QC_UNAVAILABLE)" in unk_err
    assert "SECRET_ERR_4412" not in unk_err

    bad_cal = dict(b_exp)
    bad_cal["printer_calibration_verified"] = True
    assert pkg_step.format_guide_export_package_qc_status(bad_cal) == unk_err

    bad_disc = dict(b_exp)
    bad_disc["disclaimer_vi"] = "SECRET_LEAK_8812 900 HU"
    unk_disc = pkg_step.format_guide_export_package_qc_status(bad_disc)
    assert unk_disc == unk_err
    assert "SECRET_LEAK_8812" not in unk_disc

    # X-2: EVERY line across ALL statuses passes validate_clean_identifier!
    for text in (txt_exp, txt_prev, txt_fail, unk_err):
        assert "/" not in text
        for line in text.splitlines():
            validate_clean_identifier(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=1024,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )


# ---------------------------------------------------------------------------
# 4. Python 3.9 AST, Standalone Load, Zero New re.compile & Banned-Token Tests
# ---------------------------------------------------------------------------


def test_py39_ast_standalone_load_no_new_re_compile_and_zero_banned_token():
    logic_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_export_package_step.py"
    preset_path = _REPO_ROOT / "config" / "presets" / "guide_export_package_qc_ivn.json"
    test_path = Path(__file__).resolve()

    banned = "".join(["ce", "ph", "vn"])
    for p in (logic_path, preset_path, test_path):
        src = p.read_text(encoding="utf-8")
        assert banned not in src.lower(), f"Banned token found in {p.name}"

    for p in (logic_path, test_path):
        src = p.read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src
        ast.parse(src, filename=str(p), feature_version=(3, 9))

    logic_src = logic_path.read_text(encoding="utf-8")
    logic_tree = ast.parse(logic_src, filename=str(logic_path), feature_version=(3, 9))

    forbidden_roots = {"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6", "pydicom"}
    re_compile_count = 0
    for node in ast.walk(logic_tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Relative import forbidden: {node.module}"
            root = (node.module or "").split(".")[0]
            assert root not in forbidden_roots
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "compile"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "re"
        ):
            re_compile_count += 1
    # Opus 204-5: keep existing _HEX64_RE = re.compile(...) on line 126 ONLY; zero new re.compile!
    assert re_compile_count == 1

    # Standalone spec_from_file_location loadable
    mod_name = "guide_export_package_step_standalone_204"
    spec = importlib.util.spec_from_file_location(mod_name, logic_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        for pub_name in (
            "GuideExportPackageStepError",
            "guide_export_package_diagnostics",
            "DEFAULT_GUIDE_EXPORT_PACKAGE_QC_PRESET",
            "GuideExportPackageQCPreset",
            "load_guide_export_package_qc_preset",
            "evaluate_guide_result_export_package_qc",
            "format_guide_export_package_qc_status",
        ):
            assert pub_name in mod.__all__
            assert hasattr(mod, pub_name)
    finally:
        sys.modules.pop(mod_name, None)

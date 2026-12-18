"""Wave 25 Slice 1 (#198): Wire V2-137 Custom Ti-Base / Hybrid Abutment QC
into Step 6 ProstheticPanel._on_tibase with hardened zero-echo preset,
pure-NumPy gingival ROI crop, and strict clinical honesty disclosures.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))

from ivn import frames  # noqa: E402
from ivn.custom_abutment_qc import (  # noqa: E402
    CustomAbutmentQC,
    CustomAbutmentThresholds,
)
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import custom_abutment_step as abt_step  # noqa: E402
from ImplantVNLib.logic import prosthetic_step as ps  # noqa: E402
from ImplantVNLib.logic import real_sample, reg_step  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import prosthetic_panel as panel_mod  # noqa: E402


def _assert_clean_vi_lines(text: str) -> None:
    assert text and text.strip()
    assert "/" not in text, f"Forward slash forbidden by phi_f06_guard: {text!r}"
    for line in text.splitlines():
        cleaned = validate_clean_identifier(
            line,
            field_name="vi_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
        assert cleaned == line


def _valid_preset_dict() -> dict:
    return json.loads(abt_step.DEFAULT_CUSTOM_ABUTMENT_QC_PRESET.read_text(encoding="utf-8"))


def _make_flat_gingival_grid(
    *,
    z_height: float = 2.5,
    half_extent: float = 12.0,
    n_grid: int = 24,
    center_xy=(0.0, 0.0),
) -> tuple:
    """Create a clean manifold open gingival sheet z = z_height over [-half_extent, +half_extent]^2."""
    xs = np.linspace(center_xy[0] - half_extent, center_xy[0] + half_extent, n_grid, dtype=np.float64)
    ys = np.linspace(center_xy[1] - half_extent, center_xy[1] + half_extent, n_grid, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = np.full_like(gx, float(z_height))
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    faces = []
    for i in range(n_grid - 1):
        for j in range(n_grid - 1):
            a = i * n_grid + j
            b = (i + 1) * n_grid + j
            c = (i + 1) * n_grid + (j + 1)
            d = i * n_grid + (j + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    return verts, np.asarray(faces, dtype=np.int64)


def _make_tibase_mesh(
    *,
    radius_mm: float = 2.0,
    height_mm: float = 4.5,
    origin=(0.0, 0.0, 0.0),
    axis_coronal=(0.0, 0.0, 1.0),
) -> tuple:
    o = np.asarray(origin, dtype=np.float64)
    ax = np.asarray(axis_coronal, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    center = o + ax * (0.5 * height_mm)
    return ps.cylinder_mesh(radius_mm, height_mm, center, ax)


def _make_uv_sphere(radius: float, center, n_lat: int = 16, n_lon: int = 24) -> tuple:
    c = np.asarray(center, dtype=np.float64)
    verts = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            verts.append([radius * sp * math.cos(th), radius * sp * math.sin(th), radius * cp])
    verts.append([0.0, 0.0, -radius])
    v = np.asarray(verts, dtype=np.float64) + c[None, :]
    faces = []
    for j in range(n_lon):
        faces.append([0, 1 + j, 1 + (j + 1) % n_lon])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    south = len(v) - 1
    rl = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append([rl + j, south, rl + (j + 1) % n_lon])
    return v, np.asarray(faces, dtype=np.int64)


def _se3_transforms_4() -> list:
    out = []
    shifts = (
        (1000.0, -780.0, 610.0),
        (-1140.0, 820.0, -540.0),
        (530.0, 1060.0, -910.0),
        (-690.0, -940.0, 1130.0),
    )
    for seed, shift in zip((1981, 1982, 1983, 1984), shifts):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        out.append(tf)
    return out


class _FakeLabel:
    def __init__(self) -> None:
        self.text = ""
        self.style = ""

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = text

    def setStyleSheet(self, style: str) -> None:  # noqa: N802
        self.style = style

    def clear(self) -> None:
        self.text = ""


class _FakeText:
    def __init__(self) -> None:
        self.text = ""

    def setPlainText(self, text: str) -> None:  # noqa: N802
        self.text = text


class _FakeSpin:
    def __init__(self, value: float) -> None:
        self.value = float(value)


class _FakeCheck:
    def __init__(self, checked: bool) -> None:
        self._checked = bool(checked)

    def isChecked(self) -> bool:  # noqa: N802
        return self._checked


class _FakeCombo:
    def __init__(self, node=None, data: str = "") -> None:
        self._node = node
        self.currentData = data

    def currentNode(self):  # noqa: N802
        return self._node


class _FakePublishedNode:
    def __init__(self, *, fail_set_attr: bool = False) -> None:
        self.save_with_scene = True
        self.attrs = {}
        self._fail_set_attr = fail_set_attr
        self.scene = Mock()

    def SetSaveWithScene(self, flag: bool) -> None:  # noqa: N802
        self.save_with_scene = bool(flag)

    def SetAttribute(self, key: str, value: str) -> None:  # noqa: N802
        if self._fail_set_attr and key.startswith("ImplantVN.CustomAbutment"):
            raise RuntimeError("SECRET_MRML_ABUTMENT_BOOM_777")
        self.attrs[str(key)] = str(value)

    def GetScene(self):  # noqa: N802
        return self.scene


def _make_panel_for_tibase(
    monkeypatch,
    *,
    gingival_z: float = 2.5,
    tibase_height: float = 4.5,
    tibase_radius: float = 2.0,
    real_fdi_confirmed=46,
    demo_mode: bool = False,
    with_registered_ios: bool = True,
    ios_in_scene: bool = True,
    with_prep_mesh: bool = False,
    with_manual_axis: bool = True,
    pose=None,
    preset_path=None,
    fail_set_attr: bool = False,
    gingival_mesh_override=None,
):
    session = ShellSession()
    session.current_step = 6
    session.workflow_mode = "demo" if demo_mode else "verification"
    session.real_fdi_confirmed = real_fdi_confirmed
    session.demo_bundle = SimpleNamespace(pathway="mandible")
    monkeypatch.setattr(session, "is_real_case", lambda: bool(demo_mode))
    monkeypatch.setattr(session, "current_real_pose", lambda: pose)

    if gingival_mesh_override is not None:
        gv, gf = gingival_mesh_override
    else:
        gv, gf = _make_flat_gingival_grid(z_height=gingival_z, half_extent=12.0, n_grid=24)

    cv, cf = _make_uv_sphere(5.5, [0.0, 0.0, max(2.5, tibase_height * 0.6)])
    tv, tf = _make_tibase_mesh(radius_mm=tibase_radius, height_mm=tibase_height)
    prep_v, prep_f = _make_flat_gingival_grid(z_height=0.1, half_extent=8.0, n_grid=12)

    ios_scene = Mock() if ios_in_scene else None
    ios_node = SimpleNamespace(
        key=10 if with_registered_ios else None,
        GetScene=lambda: ios_scene,
        GetParentTransformNode=lambda: (Mock() if with_registered_ios else None),
        TransformModifiedEvent=10,
        MeshModifiedEvent=11,
        AddObserver=Mock(side_effect=[501, 502, 503, 504]),
        RemoveObserver=Mock(),
    )
    ios_provider = (lambda: ios_node) if (with_registered_ios or not ios_in_scene) else (lambda: None)
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda m: getattr(m, "key", None) if m is not None else None)

    import ImplantVNLib.logic.guide_export_step as ges

    monkeypatch.setattr(ges, "mesh_from_model_node", lambda m: (gv, gf))

    pan = panel_mod.ProstheticPanel(
        session,
        lambda: "SYNTHETIC-REVIEWER-1",
        lambda: None,
        ios_provider,
        custom_abutment_qc_preset_path=preset_path,
    )
    meshes = {"prep": (prep_v, prep_f), "crown": (cv, cf), "tb": (tv, tf)}
    pan.combos = {
        "Mesh trụ mài (model)": _FakeCombo("prep" if with_prep_mesh else None),
        "Điểm margin (markups, theo thứ tự quanh vòng)": _FakeCombo(None),
        "Trục (đường 2 điểm: gốc → hướng +)": _FakeCombo("axis" if with_manual_axis else None),
        "Mão ngoài (model kín)": _FakeCombo("crown"),
        "Ti-base (model kín)": _FakeCombo("tb"),
    }
    monkeypatch.setattr(panel_mod, "extract_mesh_from_model_node", lambda n: meshes[n])
    monkeypatch.setattr(
        panel_mod,
        "extract_points_from_markups",
        lambda n, min_points=1: np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.float64),
    )

    published_nodes = []

    def fake_publish(v, f, *, name, **_kwargs):
        nd = _FakePublishedNode(fail_set_attr=fail_set_attr)
        published_nodes.append(nd)
        return nd

    monkeypatch.setattr(panel_mod, "publish_mesh", fake_publish)
    pan.cement_spin = _FakeSpin(0.05)
    pan.min_thk_spin = _FakeSpin(0.5)
    pan.channel_check = _FakeCheck(True)
    pan.channel_d_spin = _FakeSpin(2.4)
    pan.emergence_check = _FakeCheck(False)
    pan.reach_combo = _FakeCombo(data="tibase_top")
    pan.backend_combo = _FakeCombo(data="sdf")
    pan.status_label = _FakeLabel()
    pan.custom_abutment_qc_label = _FakeLabel()
    pan.report_text = _FakeText()

    # Fast synthetic build_crown_tibase so panel wiring tests run in milliseconds
    def fake_build(cv_i, cf_i, tv_i, tf_i, **_kw):
        return SimpleNamespace(vertices_lps=cv_i, faces=cf_i, warnings=())

    monkeypatch.setattr(pan.presenter, "build_crown_tibase", fake_build)
    return pan, session, published_nodes, ios_node


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & Adversarial Zero-Echo Loader Tests
# ---------------------------------------------------------------------------


def test_default_custom_abutment_preset_schema_honesty_and_phi_clean():
    expected_path = _REPO_ROOT / "config" / "presets" / "custom_abutment_qc_ivn.json"
    assert abt_step.DEFAULT_CUSTOM_ABUTMENT_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert set(raw.keys()) == abt_step._PRESET_TOP_KEYS
    assert len(raw.keys()) == 11
    assert raw["schema_version"] == 1
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["frame"] == "CBCT_LPS"
    assert raw["units"] == "mm"
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["requires_doctor_confirmation"] is True

    assert set(raw["assumptions"].keys()) == {
        "nominal_gingival_cuff_height_mm",
        "default_indexing_geometry",
        "esthetic_zone_max_tooth_number",
        "gingival_roi_radial_padding_mm",
        "gingival_roi_axial_padding_mm",
    }
    assert "indexing_radial_clearance_mm" not in raw["assumptions"]
    assert raw["assumptions"]["default_indexing_geometry"] == "internal_hex"
    assert raw["assumptions"]["gingival_roi_radial_padding_mm"] >= 3.5
    assert set(raw["parameters"].keys()) == abt_step._THRESHOLDS_FIELDS
    assert len(raw["parameters"].keys()) == 7

    _assert_clean_vi_lines(raw["disclaimer_vi"])

    preset = abt_step.load_custom_abutment_qc_preset()
    assert type(preset) is abt_step.CustomAbutmentQCPreset
    assert preset.schema_version == 1
    assert preset.preset_id == "custom_abutment_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.nominal_gingival_cuff_height_mm == pytest.approx(1.5)
    assert preset.default_indexing_geometry == "internal_hex"
    assert preset.esthetic_zone_max_tooth_number == 5
    assert preset.gingival_roi_radial_padding_mm == pytest.approx(3.5)
    assert preset.gingival_roi_axial_padding_mm == pytest.approx(6.0)
    assert type(preset.thresholds) is CustomAbutmentThresholds
    assert preset.thresholds.max_subgingival_cement_depth_mm == pytest.approx(1.5)
    assert preset.thresholds.max_supragingival_margin_exposure_mm == pytest.approx(0.5)
    assert preset.thresholds.min_chimney_retention_height_mm == pytest.approx(4.0)
    assert preset.thresholds.max_emergence_flare_angle_deg == pytest.approx(45.0)
    assert preset.thresholds.min_indexing_clearance_mm == pytest.approx(0.01)
    assert preset.thresholds.max_indexing_clearance_mm == pytest.approx(0.05)
    assert preset.thresholds.max_soft_tissue_blanching_mm == pytest.approx(0.5)


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return ""


class _BadPathLikeBytes:
    def __fspath__(self) -> bytes:
        return b"/tmp/custom_abutment_preset.json"


@pytest.mark.parametrize(
    "bad_path",
    [True, False, 123, 4.5, ["a"], "", "   ", _BadPathLikeEmpty(), _BadPathLikeBytes()],
)
def test_preset_loader_rejects_bad_path_types_and_empty_zero_echo(bad_path):
    with pytest.raises(abt_step.CustomAbutmentStepError) as exc_info:
        abt_step.load_custom_abutment_qc_preset(bad_path)
    assert exc_info.value.__cause__ is None


def test_preset_loader_missing_file_zero_echo(tmp_path):
    canary = "SECRET_PATIENT_CASE_CANARY_9918"
    missing = tmp_path / canary / "missing_abutment_preset.json"
    with pytest.raises(abt_step.CustomAbutmentStepError) as exc_info:
        abt_step.load_custom_abutment_qc_preset(missing)
    msg = str(exc_info.value)
    assert canary not in msg
    assert "missing_abutment_preset.json" not in msg
    assert str(tmp_path) not in msg
    assert exc_info.value.__cause__ is None


def test_preset_loader_rejects_tampering_f06_and_non_engaging_zero_echo(tmp_path):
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
        ("extra_top_key", lambda d: d.__setitem__("SECRET_TOP_CANARY", "VAL_1")),
        ("missing_assumptions", lambda d: d.pop("assumptions")),
        ("extra_assumption_key", lambda d: d["assumptions"].__setitem__("indexing_radial_clearance_mm", 0.02)),
        ("non_engaging_idx", lambda d: d["assumptions"].__setitem__("default_indexing_geometry", "non_engaging")),
        ("bad_idx_enum", lambda d: d["assumptions"].__setitem__("default_indexing_geometry", "CANARY_HEX")),
        ("bool_est_tooth", lambda d: d["assumptions"].__setitem__("esthetic_zone_max_tooth_number", True)),
        ("float_est_tooth", lambda d: d["assumptions"].__setitem__("esthetic_zone_max_tooth_number", 5.0)),
        ("range_est_tooth", lambda d: d["assumptions"].__setitem__("esthetic_zone_max_tooth_number", 9)),
        ("small_rad_pad", lambda d: d["assumptions"].__setitem__("gingival_roi_radial_padding_mm", 3.4)),
        ("huge_rad_pad", lambda d: d["assumptions"].__setitem__("gingival_roi_radial_padding_mm", 55.0)),
        ("zero_ax_pad", lambda d: d["assumptions"].__setitem__("gingival_roi_axial_padding_mm", 0.0)),
        ("neg_cuff", lambda d: d["assumptions"].__setitem__("nominal_gingival_cuff_height_mm", -0.2)),
        ("extra_param_key", lambda d: d["parameters"].__setitem__("CANARY_PARAM", 1.0)),
        ("missing_param_key", lambda d: d["parameters"].pop("max_soft_tissue_blanching_mm")),
        ("bool_param", lambda d: d["parameters"].__setitem__("min_chimney_retention_height_mm", True)),
        ("flare_over_90", lambda d: d["parameters"].__setitem__("max_emergence_flare_angle_deg", 95.0)),
        ("idx_max_lt_min", lambda d: d["parameters"].__setitem__("max_indexing_clearance_mm", 0.005)),
        ("bad_preset_id", lambda d: d.__setitem__("preset_id", "_CANARY_BAD")),
        ("slash_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Trụ Ti-base/hybrid CANARY_SLASH")),
        ("f06_cort_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Xương cortical CANARY_CORT")),
        ("f06_density_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Bone density CANARY_DENS")),
        ("f06_mineral_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Bone mineral CANARY_MIN")),
        ("f06_bmd_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "BMD CANARY_BMD")),
        ("f06_cal_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Calibrated CANARY_CAL")),
        ("f06_matdo_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Mật độ xương CANARY_MD")),
        ("f06_hu_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Giá trị 850 HU CANARY_HU")),
        ("f06_d2_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Loại D2 CANARY_D2")),
        ("f06_gray_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Grey 120 CANARY_GR")),
        ("phi_email_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Liên hệ doctor@clinic.vn CANARY")),
        ("bidi_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "An toàn \u202e CANARY_BIDI")),
        ("ws_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "  CANARY_PAD  ")),
    ]
    for name, mutator in cases:
        data = _valid_preset_dict()
        mutator(data)
        p = tmp_path / f"bad_{name}_CANARYFILE.json"
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(abt_step.CustomAbutmentStepError) as exc_info:
            abt_step.load_custom_abutment_qc_preset(p)
        msg = str(exc_info.value)
        assert "CANARY" not in msg, f"canary leaked in {name}: {msg}"
        assert "doctor@clinic.vn" not in msg
        assert "850" not in msg
        assert str(tmp_path) not in msg
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize("bad_literal", ["NaN", "Infinity", "-Infinity"])
def test_preset_loader_rejects_non_finite_neg_zero_and_dup_keys(tmp_path, bad_literal):
    raw_text = abt_step.DEFAULT_CUSTOM_ABUTMENT_QC_PRESET.read_text(encoding="utf-8")
    p = tmp_path / f"CANARY_{bad_literal}.json"
    p.write_text(raw_text.replace("45.0", bad_literal), encoding="utf-8")
    with pytest.raises(abt_step.CustomAbutmentStepError) as exc_info:
        abt_step.load_custom_abutment_qc_preset(p)
    assert "CANARY" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    p_nz = tmp_path / "CANARY_negzero.json"
    p_nz.write_text(
        raw_text.replace('"nominal_gingival_cuff_height_mm": 1.5', '"nominal_gingival_cuff_height_mm": -0.0'),
        encoding="utf-8",
    )
    with pytest.raises(abt_step.CustomAbutmentStepError) as exc_nz:
        abt_step.load_custom_abutment_qc_preset(p_nz)
    assert "CANARY" not in str(exc_nz.value)
    assert exc_nz.value.__cause__ is None

    p_dup = tmp_path / "CANARY_dup.json"
    p_dup.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(abt_step.CustomAbutmentStepError) as exc_dup:
        abt_step.load_custom_abutment_qc_preset(p_dup)
    assert "CANARY" not in str(exc_dup.value)
    assert exc_dup.value.__cause__ is None


def test_preset_loader_rejects_oversized_invalid_utf8_and_symlinks(tmp_path, monkeypatch):
    p_big = tmp_path / "CANARY_BIG.json"
    p_big.write_bytes(b" " * (65536 + 10))
    with pytest.raises(abt_step.CustomAbutmentStepError) as exc_big:
        abt_step.load_custom_abutment_qc_preset(p_big)
    assert "CANARY_BIG" not in str(exc_big.value)
    assert exc_big.value.__cause__ is None

    p_bad_utf8 = tmp_path / "CANARY_UTF8.json"
    p_bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(abt_step.CustomAbutmentStepError) as exc_utf8:
        abt_step.load_custom_abutment_qc_preset(p_bad_utf8)
    assert "CANARY_UTF8" not in str(exc_utf8.value)
    assert exc_utf8.value.__cause__ is None

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "preset.json"
    real_file.write_text(
        abt_step.DEFAULT_CUSTOM_ABUTMENT_QC_PRESET.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    assert abt_step.load_custom_abutment_qc_preset(real_file).preset_id == "custom_abutment_qc_ivn_v1"

    leaf_link = tmp_path / "CANARY_LEAF.json"
    leaf_link.symlink_to(real_file)
    with pytest.raises(abt_step.CustomAbutmentStepError) as e_leaf:
        abt_step.load_custom_abutment_qc_preset(leaf_link)
    assert "CANARY_LEAF" not in str(e_leaf.value)

    parent_link = tmp_path / "CANARY_PARENT"
    parent_link.symlink_to(real_dir)
    with pytest.raises(abt_step.CustomAbutmentStepError) as e_par:
        abt_step.load_custom_abutment_qc_preset(parent_link / "preset.json")
    assert "CANARY_PARENT" not in str(e_par.value)

    monkeypatch.chdir(tmp_path)
    with pytest.raises(abt_step.CustomAbutmentStepError) as e_rel:
        abt_step.load_custom_abutment_qc_preset(Path("CANARY_PARENT") / ".." / "real_dir" / "preset.json")
    assert "CANARY_PARENT" not in str(e_rel.value)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy ROI Crop, Honesty (198-2/3/4/5/6), X-1 & 4x SE(3) Invariance
# ---------------------------------------------------------------------------


def test_roi_crop_all_3_vertices_rule_no_repair_and_padding_floor():
    # Single triangle inside + single straddling triangle (2 verts in, 1 vert out)
    v = np.array(
        [
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [0.0, 1.0, 2.0],
            [20.0, 0.0, 2.0],  # outside r_limit=5.5
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64)
    rv, rf = abt_step.crop_gingival_mesh_roi(
        v,
        f,
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=1.5,
        radial_padding_mm=3.5,
        axial_padding_mm=6.0,
    )
    assert rf.shape == (1, 3)
    assert rv.shape == (3, 3)

    # Radial padding below 3.5 mm rejected (198-5)
    with pytest.raises(abt_step.CustomAbutmentStepError):
        abt_step.crop_gingival_mesh_roi(
            v,
            f,
            platform_center_lps=(0.0, 0.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
            platform_radius_mm=2.0,
            gingival_cuff_height_mm=1.5,
            radial_padding_mm=3.49,
        )

    # Self-intersection INSIDE ROI is preserved (no repair!) and fails closed in evaluator
    gv, gf = _make_flat_gingival_grid(z_height=2.5, half_extent=10.0, n_grid=16)
    n0 = len(gv)
    # Add two intersecting triangles right at (0, 0, 2.5)
    cross_v = np.array(
        [
            [-1.0, 0.0, 1.5],
            [1.0, 0.0, 1.5],
            [0.0, 0.0, 3.5],
            [0.0, -1.0, 1.5],
            [0.0, 1.0, 1.5],
            [0.0, 0.0, 3.5],
        ],
        dtype=np.float64,
    )
    bad_v = np.vstack([gv, cross_v])
    bad_f = np.vstack([gf, np.array([[n0, n0 + 1, n0 + 2], [n0 + 3, n0 + 4, n0 + 5]], dtype=np.int64)])
    tv, _ = _make_tibase_mesh(radius_mm=2.0, height_mm=4.5)
    with pytest.raises(abt_step.CustomAbutmentStepError):
        abt_step.evaluate_draft_custom_abutment_qc(
            platform_center_lps=(0.0, 0.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
            tibase_vertices_lps=tv,
            gingival_vertices_lps=bad_v,
            gingival_faces=bad_f,
            platform_diameter_mm=4.0,
            site_fdi=46,
            fdi_confirmed=True,
        )

    # Identical self-intersection placed FAR OUTSIDE ROI (x = +30 mm) is cropped out cleanly
    far_v = np.vstack([gv, cross_v + np.array([[30.0, 0.0, 0.0]])])
    far_f = bad_f.copy()
    ok_res = abt_step.evaluate_draft_custom_abutment_qc(
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        tibase_vertices_lps=tv,
        gingival_vertices_lps=far_v,
        gingival_faces=far_f,
        platform_diameter_mm=4.0,
        site_fdi=46,
        fdi_confirmed=True,
    )
    assert ok_res["diagnostics"]["status"] == "UNKNOWN"
    assert ok_res["diagnostics"]["blocking_reasons"] == ["INDEXING_CLEARANCE_UNVERIFIED"]


def test_adapter_clinical_honesty_198_2_3_4_6_and_x1_validation():
    # 198-2 & 198-4 structural signature checks: no margin_curve_lps, no indexing_radial_clearance_mm
    sig = inspect.signature(abt_step.evaluate_draft_custom_abutment_qc)
    assert "margin_curve_lps" not in sig.parameters
    assert "indexing_radial_clearance_mm" not in sig.parameters
    assert "indexing_geometry" not in sig.parameters

    # 1) Gingiva at z = 2.5 mm, nominal cuff = 1.5 mm -> subgingival depth = 1.0 mm (<= 1.5 mm),
    # chimney = 4.5 mm (>= 4.0 mm), flare = 0 deg -> ONLY INDEXING_CLEARANCE_UNVERIFIED -> UNKNOWN!
    gv, gf = _make_flat_gingival_grid(z_height=2.5, half_extent=12.0, n_grid=24)
    tv, _ = _make_tibase_mesh(radius_mm=2.0, height_mm=4.5)
    b_ok = abt_step.evaluate_draft_custom_abutment_qc(
        platform_center_lps=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        axis_apical_to_coronal_lps=np.array([0.0, 0.0, 3.0], dtype=np.float64),
        tibase_vertices_lps=tv,
        gingival_vertices_lps=gv,
        gingival_faces=gf,
        platform_diameter_mm=np.float64(4.0),
        screw_channel_enabled=True,
        screw_channel_diameter_mm=np.float64(2.4),
        site_fdi=46,
        fdi_confirmed=True,
    )
    qc = b_ok["qc"]
    assert type(qc) is CustomAbutmentQC
    assert qc.used_explicit_margin_curve is False
    assert qc.abutment_spec.margin_curve_lps == ()
    assert type(qc.abutment_spec.platform_center_lps) is tuple
    assert all(type(x) is float for x in qc.abutment_spec.platform_center_lps)
    assert all(type(x) is float for x in qc.abutment_spec.axis_apical_to_coronal_lps)
    assert qc.indexing_geometry == "internal_hex"
    assert qc.indexing_radial_clearance_mm is None
    assert qc.status == "UNKNOWN"
    assert qc.failure_reasons == ("INDEXING_CLEARANCE_UNVERIFIED",)
    assert qc.max_subgingival_cement_depth_mm == pytest.approx(1.0, abs=1e-6)
    assert qc.max_supragingival_margin_exposure_mm == pytest.approx(0.0, abs=1e-6)
    assert b_ok["is_esthetic_zone"] is False
    txt_ok = abt_step.format_custom_abutment_qc_status(b_ok)
    _assert_clean_vi_lines(txt_ok)
    assert "khe chống xoay chưa đo" in txt_ok
    assert "cổ nướu danh định 1.5 mm" in txt_ok
    assert "FDI chưa xác nhận" not in txt_ok

    # 2) 198-3: Supragingival exposure (gingiva z = 0.5 mm < cuff 1.5 mm => 1.0 mm exposure > 0.5 mm)
    gv_low, gf_low = _make_flat_gingival_grid(z_height=0.5, half_extent=12.0, n_grid=24)
    # Confirmed molar 46 -> non-esthetic -> exposure NOT flagged -> UNKNOWN (only indexing)
    b_molar = abt_step.evaluate_draft_custom_abutment_qc(
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        tibase_vertices_lps=tv,
        gingival_vertices_lps=gv_low,
        gingival_faces=gf_low,
        platform_diameter_mm=4.0,
        site_fdi=46,
        fdi_confirmed=True,
    )
    assert b_molar["is_esthetic_zone"] is False
    assert b_molar["diagnostics"]["status"] == "UNKNOWN"
    assert "MARGIN_EXPOSED_SUPRAGINGIVAL" not in b_molar["diagnostics"]["blocking_reasons"]

    # Unconfirmed FDI (even with illustrative site_fdi=46 OR None) -> FORCES is_esthetic_zone=True -> FAIL!
    for unconf_fdi in (None, 46):
        b_unconf = abt_step.evaluate_draft_custom_abutment_qc(
            platform_center_lps=(0.0, 0.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
            tibase_vertices_lps=tv,
            gingival_vertices_lps=gv_low,
            gingival_faces=gf_low,
            platform_diameter_mm=4.0,
            site_fdi=unconf_fdi,
            fdi_confirmed=False,
        )
        assert b_unconf["is_esthetic_zone"] is True
        assert b_unconf["diagnostics"]["status"] == "FAIL"
        assert "MARGIN_EXPOSED_SUPRAGINGIVAL" in b_unconf["diagnostics"]["blocking_reasons"]
        assert "INDEXING_CLEARANCE_UNVERIFIED" in b_unconf["diagnostics"]["blocking_reasons"]
        txt_u = abt_step.format_custom_abutment_qc_status(b_unconf)
        _assert_clean_vi_lines(txt_u)
        assert "FDI chưa xác nhận" in txt_u

    # 3) 198-6: Manual axis (platform_diameter_mm=None, manual_axis_origin=True) derives radius from Ti-base base
    tv_wide, _ = _make_tibase_mesh(radius_mm=2.25, height_mm=3.2)  # short chimney -> FAIL
    b_man = abt_step.evaluate_draft_custom_abutment_qc(
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        tibase_vertices_lps=tv_wide,
        gingival_vertices_lps=gv,
        gingival_faces=gf,
        platform_diameter_mm=None,
        manual_axis_origin=True,
        site_fdi=None,
        fdi_confirmed=False,
    )
    assert b_man["qc"].abutment_spec.platform_radius_mm == pytest.approx(2.25, abs=1e-3)
    assert b_man["diagnostics"]["status"] == "FAIL"
    assert "CHIMNEY_RETENTION_TOO_SHORT" in b_man["diagnostics"]["blocking_reasons"]
    txt_man = abt_step.format_custom_abutment_qc_status(b_man)
    _assert_clean_vi_lines(txt_man)
    assert "tâm platform theo trục chọn tay" in txt_man

    # 4) Formatter fail-closed & static messages (X-1 verified)
    unk = abt_step.format_custom_abutment_qc_status(None, error_code="QC_UNAVAILABLE")
    assert "UNKNOWN (QC_UNAVAILABLE)" in unk
    _assert_clean_vi_lines(unk)

    miss_ios = abt_step.format_custom_abutment_qc_status(None, error_code="MISSING_REGISTERED_IOS")
    assert "UNKNOWN (QC_UNAVAILABLE)" in miss_ios
    assert "chưa có bề mặt nướu IOS đã ghép" in miss_ios
    _assert_clean_vi_lines(miss_ios)

    tampered = dict(b_ok)
    tampered["preset_source"] = "bsr_observed"
    assert abt_step.format_custom_abutment_qc_status(tampered) == unk


def test_adapter_se3_1000mm_invariance_4_transforms():
    gv0, gf0 = _make_flat_gingival_grid(z_height=2.4, half_extent=12.0, n_grid=20)
    tv0, _ = _make_tibase_mesh(radius_mm=2.0, height_mm=4.5)
    plat0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    axis0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    ref = abt_step.evaluate_draft_custom_abutment_qc(
        platform_center_lps=plat0,
        axis_apical_to_coronal_lps=axis0,
        tibase_vertices_lps=tv0,
        gingival_vertices_lps=gv0,
        gingival_faces=gf0,
        platform_diameter_mm=4.0,
        site_fdi=11,
        fdi_confirmed=True,
    )
    ref_site = ref["diagnostics"]["sites"][0]

    for tf in _se3_transforms_4():
        rot = tf[:3, :3]
        plat_t = frames.apply(tf, plat0[None, :])[0]
        axis_t = rot @ axis0
        tv_t = frames.apply(tf, tv0)
        gv_t = frames.apply(tf, gv0)
        got = abt_step.evaluate_draft_custom_abutment_qc(
            platform_center_lps=plat_t,
            axis_apical_to_coronal_lps=axis_t,
            tibase_vertices_lps=tv_t,
            gingival_vertices_lps=gv_t,
            gingival_faces=gf0,
            platform_diameter_mm=4.0,
            site_fdi=11,
            fdi_confirmed=True,
        )
        assert got["diagnostics"]["status"] == ref["diagnostics"]["status"]
        assert got["diagnostics"]["blocking_reasons"] == ref["diagnostics"]["blocking_reasons"]
        assert got["roi_face_count"] == ref["roi_face_count"]
        g_site = got["diagnostics"]["sites"][0]
        for key in (
            "max_subgingival_cement_depth_mm",
            "max_supragingival_margin_exposure_mm",
            "mean_cement_margin_depth_mm",
            "chimney_height_mm",
            "max_emergence_flare_angle_deg",
            "max_soft_tissue_blanching_mm",
        ):
            assert abs(g_site[key] - ref_site[key]) < 1e-9, f"SE(3) drift on {key}"


# ---------------------------------------------------------------------------
# 3. ProstheticPanel._on_tibase Live Wiring, 198-1..198-7 & Lifecycle
# ---------------------------------------------------------------------------


def test_panel_on_tibase_registered_ios_only_198_1_no_prep_fallback(monkeypatch):
    # Even when "Mesh trụ mài (model)" is populated, missing/unregistered/out-of-scene IOS -> MISSING_REGISTERED_IOS!
    for kwargs in (
        dict(with_registered_ios=False, ios_in_scene=True, with_prep_mesh=True),
        dict(with_registered_ios=True, ios_in_scene=False, with_prep_mesh=True),
    ):
        pan, _sess, nodes, _ios = _make_panel_for_tibase(monkeypatch, **kwargs)
        pan._on_tibase()
        assert pan._tibase_node is nodes[0]
        assert pan.last_custom_abutment_qc is None
        assert pan.last_custom_abutment_diagnostics is None
        assert pan.custom_abutment_qc_error == "QC_UNAVAILABLE"
        assert "UNKNOWN (QC_UNAVAILABLE)" in pan.custom_abutment_qc_label.text
        assert "chưa có bề mặt nướu IOS đã ghép" in pan.custom_abutment_qc_label.text
        _assert_clean_vi_lines(pan.custom_abutment_qc_label.text)
        assert nodes[0].attrs["ImplantVN.CustomAbutmentQCStatus"] == "UNKNOWN"
        assert nodes[0].attrs["ImplantVN.CustomAbutmentPresetSource"] == "unknown"


def test_panel_on_tibase_live_eval_198_2_3_4_6_and_review_graph_immutability(monkeypatch):
    # Live registered IOS + ReviewGraph + confirmed FDI + manual axis + populated margin preview (must be ignored!)
    pan, session, nodes, _ios = _make_panel_for_tibase(
        monkeypatch, gingival_z=2.5, tibase_height=4.5, real_fdi_confirmed=46, with_manual_axis=True
    )
    # Populate stale K21 margin state to prove 198-2 ignores it completely
    pan.presenter.state.margin = SimpleNamespace(points=np.array([[1, 0, -5], [0, 1, -5], [-1, 0, -5]], dtype=float))
    pan.last_margin_preview = SimpleNamespace(
        curve_points_lps=np.array([[1, 0, -5], [0, 1, -5], [-1, 0, -5]], dtype=float)
    )

    rg = session.gate.graph
    rg.add(Artifact(id="step6-abutment-test", kind="implant_plan", version=1, state="draft_ai"))
    before_a = copy.deepcopy(rg.a)
    before_log = copy.deepcopy(rg.log)

    pan._on_tibase()
    assert pan._tibase_node is nodes[0]
    assert type(pan.last_custom_abutment_qc) is CustomAbutmentQC
    assert pan.last_custom_abutment_qc.used_explicit_margin_curve is False
    assert pan.last_custom_abutment_qc.abutment_spec.margin_curve_lps == ()
    assert pan.last_custom_abutment_qc.indexing_radial_clearance_mm is None
    assert pan.last_custom_abutment_diagnostics["status"] == "UNKNOWN"
    assert pan.last_custom_abutment_diagnostics["blocking_reasons"] == ["INDEXING_CLEARANCE_UNVERIFIED"]
    assert pan.last_custom_abutment_diagnostics["review_graph_attached"] is True
    assert pan.last_custom_abutment_diagnostics["review_graph_mutated"] is False
    assert pan.custom_abutment_qc_error is None
    assert "tâm platform theo trục chọn tay" in pan.custom_abutment_qc_label.text
    assert "FDI chưa xác nhận" not in pan.custom_abutment_qc_label.text
    _assert_clean_vi_lines(pan.custom_abutment_qc_label.text)
    assert nodes[0].attrs["ImplantVN.CustomAbutmentQCStatus"] == "UNKNOWN"
    assert nodes[0].attrs["ImplantVN.CustomAbutmentPresetSource"] == "ivn_estimated_no_bsr_formula"
    assert rg.a == before_a
    assert rg.log == before_log

    # 198-3: Unconfirmed FDI (None or invalid 99) -> forces is_esthetic_zone=True on exposed margin (gingival_z=0.5)
    for bad_fdi in (None, 99):
        pan_u, _, nodes_u, _ = _make_panel_for_tibase(
            monkeypatch, gingival_z=0.5, tibase_height=4.5, real_fdi_confirmed=bad_fdi
        )
        pan_u._on_tibase()
        assert pan_u.last_custom_abutment_qc is not None
        assert pan_u.last_custom_abutment_qc.is_esthetic_zone is True
        assert pan_u.last_custom_abutment_diagnostics["status"] == "FAIL"
        assert "MARGIN_EXPOSED_SUPRAGINGIVAL" in pan_u.last_custom_abutment_diagnostics["blocking_reasons"]
        assert "FDI chưa xác nhận" in pan_u.custom_abutment_qc_label.text
        _assert_clean_vi_lines(pan_u.custom_abutment_qc_label.text)
        assert pan_u.status_label.style == panel_mod._ERR_STYLE
        assert nodes_u[0].attrs["ImplantVN.CustomAbutmentQCStatus"] == "FAIL"


def test_panel_on_tibase_isolates_corrupt_preset_mrml_boom_spoof_rg_and_missing_axis(tmp_path, monkeypatch):
    # 1) Corrupt preset -> QC_UNAVAILABLE, zero echo, _tibase_node preserved
    bad_preset = tmp_path / "SECRET_ABT_CANARY_404.json"
    bad_preset.write_text('{"corrupt": "SECRET_ABT_BODY"}', encoding="utf-8")
    pan, _, nodes, _ = _make_panel_for_tibase(monkeypatch, preset_path=bad_preset)
    pan._on_tibase()
    assert pan._tibase_node is nodes[0]
    assert pan.last_custom_abutment_qc is None
    assert pan.custom_abutment_qc_error == "QC_UNAVAILABLE"
    assert "UNKNOWN (QC_UNAVAILABLE)" in pan.custom_abutment_qc_label.text
    assert "SECRET_ABT_CANARY_404" not in pan.custom_abutment_qc_label.text
    assert "SECRET_ABT_BODY" not in pan.custom_abutment_qc_label.text
    _assert_clean_vi_lines(pan.custom_abutment_qc_label.text)

    # 2) MRML SetAttribute failure isolated cleanly
    pan_m, _, _nodes_m, _ = _make_panel_for_tibase(monkeypatch, fail_set_attr=True)
    pan_m._on_tibase()
    assert pan_m.last_custom_abutment_qc is not None
    assert "SECRET_MRML_ABUTMENT_BOOM_777" not in pan_m.status_label.text

    # 3) Spoofed ReviewGraph subclass ignored cleanly
    class _SpoofRG(ReviewGraph):
        pass

    class _FakeNameRG:
        pass

    _FakeNameRG.__name__ = "ReviewGraph"

    for fake_rg in (_SpoofRG(), _FakeNameRG()):
        pan_rg, sess_rg, _, _ = _make_panel_for_tibase(monkeypatch)
        sess_rg.gate = SimpleNamespace(graph=fake_rg)
        pan_rg._on_tibase()
        assert pan_rg.last_custom_abutment_diagnostics["review_graph_attached"] is False

    # 4) 198-6: Fail closed if presenter.state.axis_lps is None after build
    pan_ax, _, nodes_ax, _ = _make_panel_for_tibase(monkeypatch)
    orig_build = pan_ax.presenter.build_crown_tibase

    def wipe_axis_build(*a, **k):
        res = orig_build(*a, **k)
        pan_ax.presenter.state.axis_lps = None
        return res

    monkeypatch.setattr(pan_ax.presenter, "build_crown_tibase", wipe_axis_build)
    pan_ax._on_tibase()
    assert pan_ax._tibase_node is nodes_ax[0]
    assert pan_ax.last_custom_abutment_qc is None
    assert pan_ax.custom_abutment_qc_error == "QC_UNAVAILABLE"
    assert "UNKNOWN (QC_UNAVAILABLE)" in pan_ax.custom_abutment_qc_label.text


@pytest.mark.parametrize("trigger", ["pose", "fdi", "ios", "leave_step", "leave_step_error_only", "dispose"])
def test_panel_lifecycle_198_7_clears_custom_abutment_qc_and_preserves_tibase_watch(monkeypatch, trigger):
    pan, session, nodes, ios_node = _make_panel_for_tibase(monkeypatch, demo_mode=False)
    pan._on_tibase()
    assert pan.last_custom_abutment_qc is not None
    assert pan.last_custom_abutment_diagnostics is not None
    assert pan.custom_abutment_qc_label.text != ""

    if trigger == "leave_step_error_only":
        # Verify leaving_step OR-list triggers even if ONLY custom_abutment_qc_error is set
        pan.last_custom_abutment_qc = None
        pan.last_custom_abutment_diagnostics = None
        pan.custom_abutment_qc_error = "QC_UNAVAILABLE"
        pan.custom_abutment_qc_label.setText("STALE")
        session.current_step = 7
        pan.refresh()
    elif trigger == "leave_step":
        session.current_step = 7
        pan.refresh()
    elif trigger == "pose":
        monkeypatch.setattr(session, "current_real_pose", lambda: SimpleNamespace(platform_lps=(1, 2, 3)))
        pan.refresh()
    elif trigger == "fdi":
        session.real_fdi_confirmed = 36
        pan.refresh()
    elif trigger == "ios":
        ios_node.key += 1
        pan.refresh()
    elif trigger == "dispose":
        pan.dispose()

    assert pan.last_custom_abutment_qc is None
    assert pan.last_custom_abutment_diagnostics is None
    assert pan.custom_abutment_qc_error is None
    assert pan.custom_abutment_qc_label.text == ""
    if trigger != "dispose":
        # 198-7: NEVER touch _tibase_node when leaving step / changing inputs in non-demo mode!
        assert pan._tibase_node is nodes[0]
        nodes[0].scene.RemoveNode.assert_not_called()


def test_panel_demo_auto_tibase_watch_untouched_on_leave_step_and_bare_instance_safe(monkeypatch):
    pose = SimpleNamespace(
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
        replaced=lambda **kw: pose,
    )
    pan, session, nodes, ios_node = _make_panel_for_tibase(
        monkeypatch, demo_mode=True, with_manual_axis=False, pose=pose
    )
    pan._on_tibase()
    assert pan._tibase_auto is True
    assert len(pan._ios_observers) == 2
    assert pan.last_custom_abutment_qc is not None

    # Leaving step clears custom abutment QC while keeping _tibase_node & _ios_observers intact!
    session.current_step = 7
    pan.refresh()
    assert pan.last_custom_abutment_qc is None
    assert pan.last_custom_abutment_diagnostics is None
    assert pan.custom_abutment_qc_error is None
    assert pan.custom_abutment_qc_label.text == ""
    assert pan._tibase_node is nodes[0]
    assert pan._tibase_auto is True
    assert len(pan._ios_observers) == 2

    pan.dispose()
    assert pan._ios_observers == []
    assert pan._tibase_node is None
    assert pan._tibase_auto is False

    # Bare object.__new__ safety
    bare = object.__new__(panel_mod.ProstheticPanel)
    assert bare.last_custom_abutment_qc is None
    assert bare.last_custom_abutment_diagnostics is None
    assert bare.custom_abutment_qc_error is None
    assert bare._custom_abutment_qc_preset_path is None
    assert bare.custom_abutment_qc_label is None
    bare._drop_custom_abutment_qc()


# ---------------------------------------------------------------------------
# 4. Py3.9 AST, Raw Substring Bans (X-4), Standalone Load & Monkeypatch Safety
# ---------------------------------------------------------------------------


def test_ast_hygiene_x4_raw_substring_standalone_load_and_monkeypatch_resilience(monkeypatch):
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "custom_abutment_step.py"
    panel_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "prosthetic_panel.py"

    for p in (step_path, panel_path, Path(__file__)):
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p), feature_version=(3, 9))

    step_src = step_path.read_text(encoding="utf-8")
    assert "import re" not in step_src
    assert "re.compile" not in step_src
    assert "from ivn.phi_f06_guard import" in step_src

    tree = ast.parse(step_src, filename=str(step_path), feature_version=(3, 9))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports forbidden in custom_abutment_step.py"
            if node.module:
                imported.add(node.module.split(".")[0])
    assert "re" not in imported
    assert "ivn" in imported
    assert imported.isdisjoint({"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6", "pydicom"})

    # Standalone importlib load
    spec = importlib.util.spec_from_file_location("_standalone_abt_step_198", step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_standalone_abt_step_198"] = mod
    try:
        spec.loader.exec_module(mod)
        loaded = mod.load_custom_abutment_qc_preset()
        assert loaded.preset_source == "ivn_estimated_no_bsr_formula"
    finally:
        sys.modules.pop("_standalone_abt_step_198", None)

    # Post-import monkeypatch resilience on upstream ivn + json
    import ivn.custom_abutment_qc as abt_mod
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(abt_mod, "evaluate_custom_abutment_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")

    gv, gf = _make_flat_gingival_grid(z_height=2.5, half_extent=10.0, n_grid=16)
    tv, _ = _make_tibase_mesh(radius_mm=2.0, height_mm=4.5)
    b = abt_step.evaluate_draft_custom_abutment_qc(
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        tibase_vertices_lps=tv,
        gingival_vertices_lps=gv,
        gingival_faces=gf,
        platform_diameter_mm=4.0,
        site_fdi=46,
        fdi_confirmed=True,
    )
    assert b["diagnostics"]["status"] == "UNKNOWN"
    assert b["diagnostics"]["blocking_reasons"] == ["INDEXING_CLEARANCE_UNVERIFIED"]
    with pytest.raises(abt_step.CustomAbutmentStepError):
        abt_step.evaluate_draft_custom_abutment_qc(
            platform_center_lps=(0.0, 0.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
            tibase_vertices_lps=tv,
            gingival_vertices_lps=gv,
            gingival_faces=gf,
            platform_diameter_mm=4.0,
            site_fdi=46,
            fdi_confirmed=True,
            case_tag="850 HU",
        )


# ---------------------------------------------------------------------------
# 5. Real Clinical Demo Bundles (real_lower & real_upper) — 198-4 & 198-5
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_key,site_fdi,dx,dy",
    [
        ("real_lower", 46, 15.0, 0.0),
        ("real_upper", 16, 12.0, -8.0),
    ],
)
def test_real_clinical_bundles_custom_abutment_qc_wire_198_4_and_198_5(case_key, site_fdi, dx, dy):
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")

    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    faces = np.asarray(bundle.meshes[midx].faces, dtype=np.int64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and len(faces) > 10000

    centroid = np.mean(verts, axis=0)
    is_lower = case_key == "real_lower"
    axis_coronal = (0.0, 0.0, 1.0) if is_lower else (0.0, 0.0, -1.0)
    d2 = (verts[:, 0] - (centroid[0] + dx)) ** 2 + (verts[:, 1] - (centroid[1] + dy)) ** 2
    near = verts[np.argsort(d2)[:50]]
    z_crest = float(np.max(near[:, 2])) if is_lower else float(np.min(near[:, 2]))
    plat = (
        float(np.mean(near[:, 0])),
        float(np.mean(near[:, 1])),
        z_crest - 2.5 if is_lower else z_crest + 2.5,
    )
    tv, _ = _make_tibase_mesh(radius_mm=2.0, height_mm=4.5, origin=plat, axis_coronal=axis_coronal)

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-step6-abt", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    t0 = time.perf_counter()
    res = abt_step.evaluate_draft_custom_abutment_qc(
        platform_center_lps=plat,
        axis_apical_to_coronal_lps=axis_coronal,
        tibase_vertices_lps=tv,
        gingival_vertices_lps=verts,
        gingival_faces=faces,
        platform_diameter_mm=4.0,
        site_fdi=site_fdi,
        fdi_confirmed=True,
        review_graph=rg,
    )
    wall_s = time.perf_counter() - t0

    # 198-4: NEVER PASS; INDEXING_CLEARANCE_UNVERIFIED always present
    status = res["diagnostics"]["status"]
    reasons = res["diagnostics"]["blocking_reasons"]
    assert status != "PASS"
    assert "INDEXING_CLEARANCE_UNVERIFIED" in reasons
    assert res["indexing_radial_clearance_mm"] is None
    assert res["used_explicit_margin_curve"] is False

    # 198-5: ROI cropped down from full-arch (~347k-466k faces) and runs fast
    assert 0 < res["roi_face_count"] < len(faces) // 5
    assert wall_s < 5.0
    assert res["diagnostics"]["review_graph_attached"] is True
    assert res["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap

    status_txt = abt_step.format_custom_abutment_qc_status(res)
    _assert_clean_vi_lines(status_txt)
    assert "khe chống xoay chưa đo" in status_txt
    assert "cổ nướu danh định 1.5 mm" in status_txt


def test_real_upper_crop_induced_pinched_vertex_fails_closed_no_silent_retry():
    """198-5: Crop-induced PINCHED_NON_MANIFOLD_VERTEX on real_upper surfaces as error (QC_UNAVAILABLE)."""
    try:
        bundle = real_sample.get_real_bundle("real_upper")
    except Exception:
        pytest.skip("Demo bundle real_upper not mounted in this environment")

    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    faces = np.asarray(bundle.meshes[midx].faces, dtype=np.int64)
    centroid = np.mean(verts, axis=0)
    d2 = (verts[:, 0] - (centroid[0] + 15.0)) ** 2 + (verts[:, 1] - centroid[1]) ** 2
    near = verts[np.argsort(d2)[:50]]
    plat = (float(np.mean(near[:, 0])), float(np.mean(near[:, 1])), float(np.min(near[:, 2])) + 2.5)
    tv, _ = _make_tibase_mesh(radius_mm=2.0, height_mm=4.5, origin=plat, axis_coronal=(0.0, 0.0, -1.0))

    with pytest.raises(abt_step.CustomAbutmentStepError):
        abt_step.evaluate_draft_custom_abutment_qc(
            platform_center_lps=plat,
            axis_apical_to_coronal_lps=(0.0, 0.0, -1.0),
            tibase_vertices_lps=tv,
            gingival_vertices_lps=verts,
            gingival_faces=faces,
            platform_diameter_mm=4.0,
            site_fdi=16,
            fdi_confirmed=True,
        )

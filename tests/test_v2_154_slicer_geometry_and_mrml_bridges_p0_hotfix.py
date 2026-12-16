"""V2-154: Adversarial regression tests closing XA-SLICER-LOGIC2 P0/P1/P2 findings.

Covers:
  1. P0-2 (pano_step.py): Markups world-position bool return, PositionDefined status,
     NaN/Inf rejection, and refusing local-position fallback when parent transform exists.
  2. P0-3 & P2-2 (ios_close_step.py): Fail-closed is_open / close_bundle_meshes / cad_mesh_for
     on empty (0,3), 3-face non-manifold T-junction, 2-face zero-volume double sheet,
     OOB vertex indices (>= nv), bool/float faces, plus sanitized zero-path error echo.
  3. P0-4 (real_fdi.py): Reject mirrored/singular/NaN/bool affines; exact SE(3) yaw-invariant
     quadrant assignment on synthetic and real_lower/real_upper bundles (0°, 45°, 60°, 180°);
     fail-closed ambiguity (ok=False, suggested_fdi=None) on >=2 competing gaps or closed rings.
  4. P1-2 (mrml_bridge.py): Reject singular, mirrored (det < 0), and bool 4x4 affines in
     ijk_ras_to_ijk_lps / ijk_lps_to_ijk_ras; reject bool vertices & float faces in
     model_node_from_mesh_lps.
  5. P1-3 (real_segmentation.py, mesh_io_step.py, tooth_seg_step.py): Enforce allow_nan=False
     in save_segmentation, reject NaN/Inf & use None (not inf) for incomparable diffs in
     compare_roundtrip, and reject NaN/Inf/bool in tooth_measurements.
  6. P1-7 & P2-3 (canal_step.py): Non-dict JSON in load_canal_radius_mm -> CanalStepError;
     singular affine LinAlgError in _check_fov wrapped in GEOMETRY_ERRORS.
  7. P1-8 (mesh_io_step.py): Reject Windows reserved device stems with extensions
     ('CON.v1', 'NUL.backup', 'COM1.2') and trailing dots/spaces ('guide.', 'guide ').
  8. P2-1 & P1-6 (sinus_step.py): Never emit overall_status='PASS' when rbh_status != 'CERTIFIED'
     (including 'UNKNOWN'); reject bool inputs in _vec3, _positive, with_ridge_probe, run_sinus_step.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_ROOT = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_SLICER_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.frames import FrameError  # noqa: E402
from ivn.geom.grid import LabelMap  # noqa: E402
from ivn.mesh_qc import summarize_mesh_qc  # noqa: E402
from ivn.sinus import SinusError  # noqa: E402
from ivn.sinus_lift import SinusLiftPlanSpec, evaluate_sinus_membrane_tenting_qc  # noqa: E402
from ivn.tooth_isolate import ToothIsolation, ToothIsolationError  # noqa: E402
from ImplantVNLib.logic import (  # noqa: E402
    canal_step,
    ios_close_step,
    mesh_io_step,
    mrml_bridge,
    pano_step,
    real_fdi,
    real_segmentation,
    sinus_step,
    tooth_seg_step,
)
from ImplantVNLib.logic.demo_case import MeshData  # noqa: E402
from ImplantVNLib.logic.ios_close_step import IOSCloseError  # noqa: E402
from ImplantVNLib.logic.mesh_io_step import (  # noqa: E402
    MeshIOStepError,
    MeshQCResult,
    compare_roundtrip,
    validate_single_segment_stem,
)
from ImplantVNLib.logic.pano_step import (  # noqa: E402
    PanoStepError,
    extract_markups_control_points_lps,
)


# =============================================================================
# 1. P0-2 · pano_step.py markups control point extraction
# =============================================================================


class _MockMarkupsUndefinedBoolFalse:
    PositionUndefined = 0
    PositionPreview = 1
    PositionDefined = 2

    def GetNumberOfControlPoints(self) -> int:
        return 3

    def GetNthControlPointPositionWorld(self, i: int, pos: List[float]) -> bool:
        if i == 0:
            pos[:] = [10.0, 20.0, 5.0]
            return True
        if i == 1:
            pos[:] = [20.0, 20.0, 5.0]
            return True
        return False  # leaves pos untouched!


class _MockMarkupsStatusUndefined:
    PositionUndefined = 0
    PositionPreview = 1
    PositionDefined = 2

    def GetNumberOfControlPoints(self) -> int:
        return 2

    def GetNthControlPointPositionStatus(self, i: int) -> int:
        return self.PositionDefined if i == 0 else self.PositionUndefined

    def GetNthControlPointPositionWorld(self, i: int, pos: List[float]) -> bool:
        pos[:] = [float(i + 1) * 5.0, 10.0, 2.0]
        return True


class _MockMarkupsDefinedCountMismatch:
    def GetNumberOfControlPoints(self) -> int:
        return 3

    def GetNumberOfDefinedControlPoints(self) -> int:
        return 2

    def GetNthControlPointPositionWorld(self, i: int, pos: List[float]) -> bool:
        pos[:] = [float(i), 1.0, 2.0]
        return True


class _MockMarkupsNaN:
    def GetNumberOfControlPoints(self) -> int:
        return 1

    def GetNthControlPointPositionWorld(self, i: int, pos: List[float]) -> bool:
        pos[:] = [float("nan"), 1.0, 2.0]
        return True


class _MockMarkupsLocalOnlyWithParent:
    def GetNumberOfControlPoints(self) -> int:
        return 2

    def GetParentTransformNode(self) -> object:
        return object()  # non-None parent transform

    def GetNthControlPointPosition(self, i: int, pos: List[float]) -> bool:
        pos[:] = [5.0 + i, 6.0, 7.0]
        return True


class _MockMarkupsUntouchedPosNoneReturn:
    def GetNumberOfControlPoints(self) -> int:
        return 1

    def GetNthControlPointPositionWorld(self, i: int, pos: List[float]) -> None:
        return None  # leaves pos as [nan, nan, nan]


class _MockMarkupsValid:
    PositionDefined = 2

    def GetNumberOfControlPoints(self) -> int:
        return 2

    def GetNumberOfDefinedControlPoints(self) -> int:
        return 2

    def GetParentTransformNode(self) -> None:
        return None

    def GetNthControlPointPositionStatus(self, i: int) -> int:
        return self.PositionDefined

    def GetNthControlPointPositionWorld(self, i: int, pos: List[float]) -> bool:
        pos[:] = [10.0 * (i + 1), -20.0, 5.0]
        return True


@pytest.mark.parametrize(
    "node",
    [
        _MockMarkupsUndefinedBoolFalse(),
        _MockMarkupsStatusUndefined(),
        _MockMarkupsDefinedCountMismatch(),
        _MockMarkupsNaN(),
        _MockMarkupsLocalOnlyWithParent(),
        _MockMarkupsUntouchedPosNoneReturn(),
    ],
)
def test_p0_2_pano_markups_rejects_undefined_nan_and_untransformed_local(node: Any) -> None:
    with pytest.raises(PanoStepError):
        extract_markups_control_points_lps(node)


def test_p0_2_pano_markups_accepts_valid_world_defined_points() -> None:
    pts = extract_markups_control_points_lps(_MockMarkupsValid())
    assert pts.shape == (2, 3)
    np.testing.assert_allclose(pts, [[-10.0, 20.0, 5.0], [-20.0, 20.0, 5.0]])


# =============================================================================
# 2. P0-3 & P2-2 · ios_close_step.py fail-closed topology & sanitized errors
# =============================================================================


def _valid_closed_tetrahedron() -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        dtype=np.float64,
    )
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    return v, f


def _invalid_ios_cases() -> List[Tuple[str, Any, Any]]:
    v_tet = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0], [5.0, 5.0, -5.0]],
        dtype=np.float64,
    )
    # 3 faces sharing edge (0, 1) -> non-manifold T-junction
    f_nonmanifold = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    v_tri = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float64)
    # 2-face zero-volume double sheet
    f_sheet = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int64)
    return [
        ("empty", np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)),
        ("non_manifold_t_junction", v_tet, f_nonmanifold),
        ("zero_volume_double_sheet", v_tri, f_sheet),
        ("oob_vertex_index", np.zeros((4, 3), dtype=np.float64), np.array([[0, 5, 1], [1, 5, 0]], dtype=np.int64)),
        ("bool_vertices", np.ones((4, 3), dtype=bool), np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])),
        ("float_faces", v_tri, np.array([[0.1, 1.9, 2.2]], dtype=np.float64)),
    ]


@pytest.mark.parametrize("name,verts,faces", _invalid_ios_cases())
def test_p0_3_ios_close_step_fail_closed_on_invalid_meshes(name: str, verts: Any, faces: Any) -> None:
    with pytest.raises(IOSCloseError):
        ios_close_step.is_open(verts, faces)

    bundle = SimpleNamespace(meshes=[MeshData(name, verts, faces)], meta={}, cad_meshes={})
    info = ios_close_step.close_bundle_meshes(bundle)
    assert info[name]["status"] == "UNKNOWN"
    assert info[name]["status"] != "NOT_NEEDED"
    assert ios_close_step.cad_mesh_for(bundle, name) is None


def test_p0_3_ios_close_step_valid_closed_tetrahedron_stays_not_needed() -> None:
    v, f = _valid_closed_tetrahedron()
    assert ios_close_step.is_open(v, f) is False
    bundle = SimpleNamespace(meshes=[MeshData("tet", v, f)], meta={}, cad_meshes={})
    info = ios_close_step.close_bundle_meshes(bundle)
    assert info["tet"]["status"] == "NOT_NEEDED"
    assert ios_close_step.cad_mesh_for(bundle, "tet") is bundle.meshes[0]


def test_p2_2_ios_close_mesh_data_sanitizes_host_path_exception_echo(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_path = "/Users/secret_patient/NguyenVanA/preset.json"

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError(f"[Errno 2] No such file: '{secret_path}'")

    monkeypatch.setattr(ios_close_step.ios_close, "load_preset", _boom)
    v, f = _valid_closed_tetrahedron()
    res = ios_close_step.close_mesh_data(MeshData("scan", v, f))
    assert res["ok"] is False and res["status"] == "UNKNOWN"
    assert secret_path not in res["error"]
    assert "NguyenVanA" not in res["error"]
    assert "/Users/" not in res["error"]


# =============================================================================
# 3. P0-4 · real_fdi.py affine validation, SE(3) yaw invariance, multi-gap fail closed
# =============================================================================


def _make_horseshoe_mask(
    gaps_deg: Tuple[Tuple[float, float], ...] = (),
    shape: Tuple[int, int, int] = (30, 120, 120),
    sp: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    m = np.zeros(shape, dtype=bool)
    c = np.array([60.0, 40.0])
    for deg in np.arange(-110.0, 110.0, 0.1):
        if any(a <= deg <= b for a, b in gaps_deg):
            continue
        t = np.deg2rad(deg)
        for r in np.arange(36.0, 46.0, 0.5):
            i = int(round(c[0] + r * np.sin(t)))
            j = int(round(c[1] + 60.0 - r * np.cos(t)))
            m[10:16, j, i] = True
    aff = np.diag([sp, sp, sp, 1.0])
    return m, aff


def test_p0_4_real_fdi_rejects_mirrored_singular_nan_bool_affines() -> None:
    mask, aff = _make_horseshoe_mask(gaps_deg=((-62.0, -40.0),))
    mirrored = np.diag([-0.5, 0.5, 0.5, 1.0])
    singular = np.diag([0.5, 0.0, 0.5, 1.0])
    nan_aff = aff.copy()
    nan_aff[0, 3] = float("nan")
    bool_aff = np.eye(4, dtype=bool)

    for bad_aff in (mirrored, singular, nan_aff, bool_aff):
        with pytest.raises(ValueError):
            real_fdi.suggest_edentulous_site(mask, bad_aff, "lower")


def test_p0_4_real_fdi_yaw_and_translation_invariant_no_lr_flip() -> None:
    mask_q4, aff0 = _make_horseshoe_mask(gaps_deg=((-62.0, -40.0),))
    base = real_fdi.suggest_edentulous_site(mask_q4, aff0, "lower")
    assert base["ok"] is True
    assert base["ambiguous"] is False
    assert base["suggested_fdi"] is not None
    assert base["suggested_fdi"] // 10 == 4  # Right mandible (Q4), never Q3!

    for yaw_deg in (45.0, 60.0, 135.0, 180.0, 270.0):
        rad = np.deg2rad(yaw_deg)
        rot = np.eye(4, dtype=np.float64)
        rot[:3, :3] = np.array(
            [[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]]
        )
        rot[:3, 3] = [600.0, -800.0, 250.0]
        res = real_fdi.suggest_edentulous_site(mask_q4, rot @ aff0, "lower")
        assert res["ok"] is True
        assert res["suggested_fdi"] == base["suggested_fdi"]
        assert res["gaps"][0]["side"] == "right"


def test_p0_4_real_fdi_fails_closed_on_competing_multi_gaps_and_closed_ring() -> None:
    mask_2gap, aff = _make_horseshoe_mask(gaps_deg=((-62.0, -40.0), (40.0, 62.0)))
    res = real_fdi.suggest_edentulous_site(mask_2gap, aff, "lower")
    assert res["ok"] is False
    assert res["ambiguous"] is True
    assert res["suggested_fdi"] is None
    assert len([g for g in res["gaps"] if g["plausible_missing_tooth"]]) == 2

    # Full closed 360° ring has no anterior-posterior polarity -> must fail closed!
    ring = np.zeros((30, 120, 120), dtype=bool)
    for deg in np.arange(0.0, 360.0, 0.2):
        t = np.deg2rad(deg)
        for r in np.arange(36.0, 44.0, 0.5):
            ring[10:16, int(round(60.0 + r * math.sin(t))), int(round(60.0 + r * math.cos(t)))] = True
    res_ring = real_fdi.suggest_edentulous_site(ring, aff, "lower")
    assert res_ring["ok"] is False
    assert res_ring["suggested_fdi"] is None


def test_p0_4_real_fdi_real_bundles_yaw_invariance() -> None:
    bundles_root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    if not bundles_root or not (Path(bundles_root) / "real_lower" / "seg.npz").is_file():
        pytest.skip("real_lower/real_upper demo bundles not available")
    from ImplantVNLib.logic.real_sample import get_real_bundle

    for case_key, expected_quad in (("real_lower", 4), ("real_upper", 2)):
        b = get_real_bundle(case_key)
        jaw = "lower" if b.pathway == "mandible" else "upper"
        teeth = b.masks[f"{jaw}_teeth"]
        base = real_fdi.suggest_edentulous_site(teeth, b.volume_affine_lps, jaw)
        assert base["ok"] is True
        assert base["suggested_fdi"] is not None
        assert base["suggested_fdi"] // 10 == expected_quad
        for yaw_deg in (60.0, 180.0):
            rad = np.deg2rad(yaw_deg)
            rot = np.eye(4, dtype=np.float64)
            rot[:3, :3] = np.array(
                [[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]]
            )
            rot[:3, 3] = [1000.0, -500.0, 125.0]
            rot_res = real_fdi.suggest_edentulous_site(teeth, rot @ b.volume_affine_lps, jaw)
            assert rot_res["ok"] is True
            assert rot_res["suggested_fdi"] == base["suggested_fdi"]


# =============================================================================
# 4. P1-2 · mrml_bridge.py affine & mesh validation
# =============================================================================


def test_p1_2_mrml_bridge_rejects_singular_mirrored_bool_affines_and_bad_mesh() -> None:
    singular = np.diag([1.0, 0.0, 1.0, 1.0])
    mirrored = np.diag([-1.0, 1.0, 1.0, 1.0])
    bool_mat = np.eye(4, dtype=bool)
    nested_bool = [[True, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

    for bad in (singular, mirrored, bool_mat, nested_bool):
        with pytest.raises(FrameError):
            mrml_bridge.ijk_ras_to_ijk_lps(bad)
        with pytest.raises(FrameError):
            mrml_bridge.ijk_lps_to_ijk_ras(bad)

    v, f = _valid_closed_tetrahedron()
    with pytest.raises(FrameError):
        mrml_bridge.model_node_from_mesh_lps(np.ones((4, 3), dtype=bool), f, name="bool_v")
    with pytest.raises(FrameError):
        mrml_bridge.model_node_from_mesh_lps([[True, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]], name="bool_v2")
    with pytest.raises(FrameError):
        mrml_bridge.model_node_from_mesh_lps(v, np.array([[0.9, 1.9, 2.9]], dtype=np.float64), name="float_f")
    with pytest.raises(FrameError):
        mrml_bridge.model_node_from_mesh_lps(v, [[True, 1, 2]], name="bool_f")


# =============================================================================
# 5. P1-3 · Strict JSON (allow_nan=False) in real_segmentation, mesh_io_step, tooth_seg_step
# =============================================================================


def test_p1_3_save_segmentation_rejects_nan_strict_json(tmp_path: Path) -> None:
    arr_path = tmp_path / "arrays.npz"
    arr_path.write_bytes(b"synthetic-volume")
    import hashlib
    sha = hashlib.sha256(arr_path.read_bytes()).hexdigest()
    manifest = {"case_id": "SYNTH-1", "sha256": {"arrays.npz": sha}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    meta = {
        "case_id": "SYNTH-1",
        "volume_sha256": sha,
        "input_sha256": sha,
        "runtime_seconds": float("nan"),
    }
    with pytest.raises(ValueError):
        real_segmentation.save_segmentation(tmp_path, {"lower_teeth": np.zeros((2, 2, 2), dtype=bool)}, meta)
    assert not (tmp_path / "seg_meta.json").exists()


def test_p1_3_compare_roundtrip_strict_json_on_mismatched_counts_and_nan() -> None:
    v1, f1 = _valid_closed_tetrahedron()
    v2 = np.vstack([v1, [[5.0, 5.0, 5.0]]])
    f2 = np.vstack([f1, [[0, 1, 4]]])
    qc1 = MeshQCResult(
        source_name="tet1",
        file_path=None,
        format_ext=".ply",
        vertices_lps=v1,
        faces=f1,
        qc=summarize_mesh_qc(v1, f1, check_self_intersections=False),
        strict=False,
    )
    qc2 = MeshQCResult(
        source_name="tet2",
        file_path=None,
        format_ext=".ply",
        vertices_lps=v2,
        faces=f2,
        qc=summarize_mesh_qc(v2, f2, check_self_intersections=False),
        strict=False,
    )

    for ext in (".ply", ".stl"):
        rep = compare_roundtrip(qc1, qc2, ext)
        assert rep.passed is False
        assert rep.encoding_diff_mm is None
        assert rep.max_vertex_diff_mm is None
        payload = rep.as_dict()
        dumped = json.dumps(payload, allow_nan=False)
        assert "NaN" not in dumped and "Infinity" not in dumped

    v_nan = v1.copy()
    v_nan[0, 0] = float("nan")
    qc_nan = MeshQCResult(
        source_name="tet_nan",
        file_path=None,
        format_ext=".ply",
        vertices_lps=v_nan,
        faces=f1,
        qc=summarize_mesh_qc(v1, f1, check_self_intersections=False),
        strict=False,
    )
    with pytest.raises(MeshIOStepError):
        compare_roundtrip(qc_nan, qc1, ".ply")


def test_p1_3_tooth_measurements_rejects_nan_inf_and_bool() -> None:
    v, f = _valid_closed_tetrahedron()
    base = ToothIsolation(
        target_fdi=46,
        jaw="lower",
        mask=LabelMap(np.ones((2, 2, 2), dtype=bool), np.eye(4, dtype=np.float64)),
        vertices_lps=v,
        faces=f,
        volume_mm3=100.0,
        mesh_volume_mm3=99.0,
        enclosed_void_mm3=0.0,
        axis_lps=np.array([0.0, 0.0, 1.0]),
        apex_lps=np.array([0.0, 0.0, 0.0]),
        crown_tip_lps=np.array([0.0, 0.0, 10.0]),
        neck_lps=np.array([0.0, 0.0, 5.0]),
        neck_method="waist",
        mesh_method="marching_tets",
        n_components=1,
        euler_characteristic=2,
        self_intersections=0,
    )
    ok_dict = tooth_seg_step.tooth_measurements(base)
    json.dumps(ok_dict, allow_nan=False)

    for bad in (
        replace(base, volume_mm3=float("nan")),
        replace(base, mesh_volume_mm3=float("inf")),
        replace(base, axis_lps=np.array([float("nan"), 0.0, 1.0])),
        replace(base, neck_lps=np.array([0.0, float("-inf"), 5.0])),
        replace(base, volume_mm3=True),
    ):
        with pytest.raises(ToothIsolationError):
            tooth_seg_step.tooth_measurements(bad)


# =============================================================================
# 6. P1-7 & P2-3 · canal_step.py non-dict JSON & LinAlgError in GEOMETRY_ERRORS
# =============================================================================


def test_p1_7_canal_step_non_dict_json_and_singular_affine(tmp_path: Path) -> None:
    list_json = tmp_path / "list_preset.json"
    list_json.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(canal_step.CanalStepError):
        canal_step.load_canal_radius_mm(list_json)

    singular_aff = np.diag([0.5, 0.0, 0.5, 1.0])
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    with pytest.raises(canal_step.GEOMETRY_ERRORS):
        canal_step._check_fov(pts, singular_aff, [0, 10, 0, 10, 0, 10])


# =============================================================================
# 7. P1-8 · mesh_io_step.py Windows reserved stems with extensions & trailing dots
# =============================================================================


@pytest.mark.parametrize(
    "bad_stem",
    ["CON.v1", "NUL.backup", "COM1.2", "lpt9.tar.gz", "prn.txt", "AUX.", "guide.", "guide ", "CON .v1"],
)
def test_p1_8_validate_single_segment_stem_rejects_reserved_ext_and_trailing_dot(bad_stem: str) -> None:
    with pytest.raises(MeshIOStepError):
        validate_single_segment_stem(bad_stem)


def test_p1_8_validate_single_segment_stem_accepts_clean_stems() -> None:
    assert validate_single_segment_stem("guide_v1.2") == "guide_v1.2"
    assert validate_single_segment_stem("CONSTRUCT_01") == "CONSTRUCT_01"


# =============================================================================
# 8. P2-1 & P1-6 · sinus_step.py uncertified RBH never PASS & bool rejections
# =============================================================================


def test_p2_1_sinus_summary_never_emits_pass_on_unknown_or_uncertified_rbh() -> None:
    h = np.zeros((11, 11), dtype=np.float64)
    h[3:8, 3:8] = 2.0
    for uncert_status in ("UNKNOWN", "UNAVAILABLE", "UNCERTIFIED", "ESTIMATED"):
        qc = evaluate_sinus_membrane_tenting_qc(
            h,
            grid_spacing_u_mm=1.0,
            grid_spacing_v_mm=1.0,
            max_lift_height_mm=10.0,
            max_membrane_slope_deg=85.0,
            max_tenting_aspect_ratio=5.0,
            rbh_status=uncert_status,
            require_certified_rbh=False,
        )
        assert qc.status == "PASS"
        rep = sinus_step.sinus_and_graft_augmentation_summary(tenting_qc=qc)
        assert rep["overall_status"] == "UNKNOWN"
        assert rep["overall_status"] != "PASS"
        assert rep["rbh_certified"] is False

    qc_cert = evaluate_sinus_membrane_tenting_qc(
        h,
        grid_spacing_u_mm=1.0,
        grid_spacing_v_mm=1.0,
        max_lift_height_mm=10.0,
        max_membrane_slope_deg=85.0,
        max_tenting_aspect_ratio=5.0,
        rbh_status="CERTIFIED",
        require_certified_rbh=True,
    )
    rep_cert = sinus_step.sinus_and_graft_augmentation_summary(tenting_qc=qc_cert)
    assert rep_cert["overall_status"] == "PASS"
    assert rep_cert["rbh_certified"] is True


def test_p1_6_sinus_step_rejects_bool_inputs() -> None:
    with pytest.raises(SinusError):
        sinus_step._vec3([True, False, True], "p")
    with pytest.raises(SinusError):
        sinus_step._vec3(np.array([True, False, True], dtype=bool), "p")
    assert sinus_step._positive(True) is False
    assert sinus_step._positive(np.bool_(True)) is False
    assert sinus_step._positive(1.5) is True

    spec = SinusLiftPlanSpec(
        site_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        elevation_height_mm=4.0,
        lift_radius_mm=3.0,
        approach="crestal",
        shape="dome",
    )
    with pytest.raises(ValueError):
        sinus_step.with_ridge_probe(spec, object(), coronal_offset_mm=True, air_gv=-1000.0, cancellous_gv=200.0)
    with pytest.raises(ValueError):
        sinus_step.with_ridge_probe(spec, object(), coronal_offset_mm=2.0, air_gv=True, cancellous_gv=200.0)


# =============================================================================
# 9. AUDIT_V2154 Regression Suite: P0-1, P1-1..P1-3, P2-1..P2-6, P3-1..P3-3
# =============================================================================


def _se3_yaw_shift(yaw_deg: float, shift_mm: Tuple[float, float, float] = (1000.0, -750.0, 320.0)) -> np.ndarray:
    rad = np.deg2rad(yaw_deg)
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = np.array(
        [[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]]
    )
    t[:3, 3] = shift_mm
    return t


def _build_wheeler_14tooth_mandible_missing_46() -> Tuple[np.ndarray, np.ndarray]:
    """Discrete 14-tooth Wheeler mandible (47..41, 31..37) on circular arch r=22mm, missing ONLY FDI 46."""
    widths = (5.0, 5.5, 7.0, 7.0, 7.0, 11.0, 10.5)
    r_mm = 22.0
    mask = np.zeros((40, 140, 140), dtype=bool)
    for side_sgn in (-1.0, 1.0):  # -1 = patient right (Q4), +1 = patient left (Q3)
        s_cum = 0.0
        for idx, w in enumerate(widths):
            s_center = s_cum + 0.5 * w
            s_cum += w
            if side_sgn < 0.0 and idx == 5:  # missing ONLY right first molar FDI 46
                continue
            theta = side_sgn * (s_center / r_mm)
            cx = 35.0 + r_mm * math.sin(theta)
            cy = 40.0 - r_mm * math.cos(theta)
            bl = 5.5 if idx >= 5 else (4.0 if idx >= 3 else 3.2)
            md = 0.46 * w
            hz = 11.0 if idx >= 5 else 8.0
            i0, i1 = max(0, int((cx - 8.0) / 0.5)), min(140, int((cx + 8.0) / 0.5))
            j0, j1 = max(0, int((cy - 8.0) / 0.5)), min(140, int((cy + 8.0) / 0.5))
            ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="xy")
            xx, yy = ii * 0.5 - cx, jj * 0.5 - cy
            ur = xx * math.sin(theta) - yy * math.cos(theta)
            ut = xx * math.cos(theta) + yy * math.sin(theta)
            inside = (ur / (0.5 * bl)) ** 2 + (ut / md) ** 2 <= 1.0
            k_hi = 10 + int(round(hz / 0.5))
            mask[10:k_hi, j0:j1, i0:i1][:, inside] = True
    return mask, np.diag([0.5, 0.5, 0.5, 1.0])


def test_audit_p0_1_repro_a_thicker_molar_elliptical_mandible_no_q4_to_q3_flip() -> None:
    m = np.zeros((40, 120, 120), dtype=bool)
    for deg in np.arange(-105.0, 105.0, 0.15):
        if -85.0 <= deg <= -63.0:
            continue  # ONLY right Q4 missing molar (x < 0)
        t = np.deg2rad(deg)
        boost = 1.5 if abs(deg) > 50.0 else 1.0
        z_hi = 10 + int(round(6 * boost))
        for dr in np.arange(-4.0 * boost, 4.0 * boost, 0.5):
            i = int(round(60.0 + (32.0 + dr) * math.sin(t)))
            j = int(round(100.0 - (44.0 + dr) * math.cos(t)))
            m[10:z_hi, j, i] = True
    aff = np.diag([0.5, 0.5, 0.5, 1.0])

    r_ctrl = real_fdi.suggest_edentulous_site(m, aff, "lower", anterior_axis_lps=(0.0, -1.0, 0.0))
    assert r_ctrl["ok"] is True and r_ctrl["ambiguous"] is False
    assert r_ctrl["suggested_fdi"] is not None and r_ctrl["suggested_fdi"] // 10 == 4

    for yaw_deg in (0.0, 45.0, 60.0, 135.0, 180.0, 270.0):
        tf = _se3_yaw_shift(yaw_deg) if yaw_deg != 0.0 else np.eye(4, dtype=np.float64)
        r_auto = real_fdi.suggest_edentulous_site(m, tf @ aff, "lower")
        assert r_auto["ok"] is True
        assert r_auto["ambiguous"] is False
        assert r_auto["suggested_fdi"] == r_ctrl["suggested_fdi"]
        assert r_auto["suggested_fdi"] // 10 == 4  # Q4 right, NEVER contralateral 35/36!
        assert r_auto["gaps"][0]["side"] == "right"


def test_audit_p0_1_repro_b_discrete_14tooth_wheeler_mandible_missing_46_all_yaws() -> None:
    m46, aff = _build_wheeler_14tooth_mandible_missing_46()
    for yaw_deg in (0.0, 45.0, 60.0, 135.0, 180.0, 270.0):
        tf = _se3_yaw_shift(yaw_deg)
        res = real_fdi.suggest_edentulous_site(m46, tf @ aff, "lower")
        assert res["ok"] is True
        assert res["ambiguous"] is False
        assert res["suggested_fdi"] == 46  # exact FDI 46 (Q4), NEVER 35/36!
        assert res["gaps"][0]["side"] == "right"

    # Stray small noise speckle (12 voxels) inside posterior throat must not split void or flip side
    m_noisy = m46.copy()
    m_noisy[12:15, 108:110, 69:71] = True
    res_noisy = real_fdi.suggest_edentulous_site(m_noisy, aff, "lower")
    assert res_noisy["ok"] is True and res_noisy["suggested_fdi"] == 46


def test_audit_p0_1_uniform_arch_with_anterior_and_q4_gaps_fails_closed_ambiguous() -> None:
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    for ant_gap, q4_gap in (((-30.0, 30.0), (-85.0, -65.0)), ((-40.0, 40.0), (-105.0, -85.0))):
        m = np.zeros((30, 160, 160), dtype=bool)
        for deg in np.arange(-135.0, 135.0, 0.15):
            if (ant_gap[0] <= deg <= ant_gap[1]) or (q4_gap[0] <= deg <= q4_gap[1]):
                continue
            t = np.deg2rad(deg)
            for r in np.arange(36.0, 46.0, 0.5):
                i = int(round(80.0 + r * math.sin(t)))
                j = int(round(80.0 - r * math.cos(t)))
                m[10:16, j, i] = True
        for yaw_deg in (0.0, 90.0, 180.0):
            res = real_fdi.suggest_edentulous_site(m, _se3_yaw_shift(yaw_deg) @ aff, "lower")
            assert res["ok"] is False
            assert res["ambiguous"] is True
            assert res["suggested_fdi"] is None


def test_audit_p1_1_ios_is_open_rejects_inverted_and_mixed_orientation_closed_shells() -> None:
    v_pos, f_pos = _valid_closed_tetrahedron()  # +166.67 mm³
    f_inv = f_pos[:, [0, 2, 1]].copy()  # -166.67 mm³

    with pytest.raises(IOSCloseError):
        ios_close_step.is_open(v_pos, f_inv)
    b_inv = SimpleNamespace(meshes=[MeshData("inv", v_pos, f_inv)], meta={}, cad_meshes={})
    assert ios_close_step.close_bundle_meshes(b_inv)["inv"]["status"] == "UNKNOWN"
    assert ios_close_step.cad_mesh_for(b_inv, "inv") is None

    # Mixed-orientation 2-shell closed mesh: +1333.33 mm³ shell + -166.67 mm³ shell (net +1166.67 mm³)
    v_big = v_pos * 2.0 + np.array([50.0, 0.0, 0.0])  # +1333.33 mm³
    v_mix = np.vstack([v_big, v_pos])
    f_mix = np.vstack([f_pos, f_inv + len(v_big)])
    with pytest.raises(IOSCloseError):
        ios_close_step.is_open(v_mix, f_mix)
    b_mix = SimpleNamespace(meshes=[MeshData("mix", v_mix, f_mix)], meta={}, cad_meshes={})
    assert ios_close_step.close_bundle_meshes(b_mix)["mix"]["status"] == "UNKNOWN"
    assert ios_close_step.cad_mesh_for(b_mix, "mix") is None

    # Disjoint outward 2-shell closed mesh (+1333.33 mm³ and +166.67 mm³) stays valid closed
    f_two_pos = np.vstack([f_pos, f_pos + len(v_big)])
    assert ios_close_step.is_open(v_mix, f_two_pos) is False


def test_audit_p1_2_ios_is_open_rejects_unwelded_stl_soup_defects_and_zero_area() -> None:
    # Unwelded STL-soup 3-face non-manifold T-junction (exact and 5e-10*scale jittered)
    v_tj = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0], [5.0, 5.0, -5.0]])
    f_tj = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    v_tj_soup = v_tj[f_tj].reshape(-1, 3)
    f_tj_soup = np.arange(len(v_tj_soup), dtype=np.int64).reshape(-1, 3)
    v_tj_jitter = v_tj_soup.copy()
    v_tj_jitter[3] += np.array([2e-9, -1e-9, 1e-9])  # <= 1e-9 * max(1, 10) = 1e-8

    # Unwelded STL-soup 2-face zero-volume double sheet (opposite & identical winding)
    v_tri = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    f_ds_opp = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int64)
    v_ds_soup = v_tri[f_ds_opp].reshape(-1, 3)
    f_ds_soup = np.arange(len(v_ds_soup), dtype=np.int64).reshape(-1, 3)
    f_ds_same = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64)
    v_ds_same_soup = v_tri[f_ds_same].reshape(-1, 3)

    # 0-area collinear triangle
    v_col = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    f_col = np.array([[0, 1, 2]], dtype=np.int64)

    # Unwelded STL-soup closed tetrahedron (disconnected raw soup)
    v_tet, f_tet = _valid_closed_tetrahedron()
    v_tet_soup = v_tet[f_tet].reshape(-1, 3)
    f_tet_soup = np.arange(len(v_tet_soup), dtype=np.int64).reshape(-1, 3)

    for tag, vs, fs in (
        ("tj_soup", v_tj_soup, f_tj_soup),
        ("tj_jitter", v_tj_jitter, f_tj_soup),
        ("ds_opp_soup", v_ds_soup, f_ds_soup),
        ("ds_same_soup", v_ds_same_soup, f_ds_soup),
        ("collinear_0_area", v_col, f_col),
        ("closed_tet_soup", v_tet_soup, f_tet_soup),
    ):
        with pytest.raises(IOSCloseError, match="."):
            ios_close_step.is_open(vs, fs)
        b = SimpleNamespace(meshes=[MeshData(tag, vs, fs)], meta={}, cad_meshes={})
        assert ios_close_step.close_bundle_meshes(b)[tag]["status"] == "UNKNOWN"
        assert ios_close_step.cad_mesh_for(b, tag) is None


def test_audit_p1_3_tooth_measurements_rejects_mixed_python_bool_sequences() -> None:
    v, f = _valid_closed_tetrahedron()
    base = ToothIsolation(
        target_fdi=46,
        jaw="lower",
        mask=LabelMap(np.ones((2, 2, 2), dtype=bool), np.eye(4, dtype=np.float64)),
        vertices_lps=v,
        faces=f,
        volume_mm3=100.0,
        mesh_volume_mm3=99.0,
        enclosed_void_mm3=0.0,
        axis_lps=np.array([0.0, 0.0, 1.0]),
        apex_lps=np.array([0.0, 0.0, 0.0]),
        crown_tip_lps=np.array([0.0, 0.0, 10.0]),
        neck_lps=np.array([0.0, 0.0, 5.0]),
        neck_method="waist",
        mesh_method="marching_tets",
        n_components=1,
        euler_characteristic=2,
        self_intersections=0,
    )
    for bad in (
        replace(base, axis_lps=[True, 0.0, 1.0]),
        replace(base, axis_lps=[False, 0, 1]),
        replace(base, apex_lps=(True, 0.0, 1.0)),
        replace(base, crown_tip_lps=np.array([True, 0.0, 1.0], dtype=object)),
        replace(base, neck_lps=[0.0, False, 5.0]),
    ):
        with pytest.raises(ToothIsolationError):
            tooth_seg_step.tooth_measurements(bad)


def test_audit_p2_1_pano_markups_strict_status_without_attr_and_headless_parent_tf() -> None:
    for bad_status in (0, 1, 3, 4, None, "undefined", True, False):
        class _StatusNoDefinedAttr:
            def GetNumberOfControlPoints(self) -> int:
                return 1

            def GetNthControlPointPositionStatus(self, _i: int) -> Any:
                return bad_status

            def GetNthControlPointPositionWorld(self, _i: int, pos: List[float]) -> bool:
                pos[:] = [1.0, 2.0, 3.0]
                return True

        with pytest.raises(PanoStepError):
            extract_markups_control_points_lps(_StatusNoDefinedAttr())

    class _Status2NoAttrValid:
        def GetNumberOfControlPoints(self) -> int:
            return 1

        def GetNthControlPointPositionStatus(self, _i: int) -> int:
            return 2

        def GetNthControlPointPositionWorld(self, _i: int, pos: List[float]) -> bool:
            pos[:] = [4.0, -5.0, 6.0]
            return True

    np.testing.assert_allclose(extract_markups_control_points_lps(_Status2NoAttrValid()), [[-4.0, 5.0, 6.0]])

    class _NonlinearParent:
        def GetMatrixTransformToWorld(self, _mat: Any) -> bool:
            return False

    class _MirroredParent:
        def GetMatrixTransformToWorld(self, mat: Any) -> bool:
            mat.Identity()
            mat.SetElement(0, 0, -1.0)
            return True

    class _RigidParent:
        def GetMatrixTransformToWorld(self, mat: Any) -> bool:
            mat.Identity()
            mat.SetElement(0, 3, 12.0)
            return True

    for bad_parent in (_NonlinearParent(), _MirroredParent(), object()):
        class _NodeWithBadParent:
            def GetNumberOfControlPoints(self) -> int:
                return 1

            def GetParentTransformNode(self) -> Any:
                return bad_parent

            def GetNthControlPointPositionWorld(self, _i: int, pos: List[float]) -> bool:
                pos[:] = [1.0, 2.0, 3.0]
                return True

        with pytest.raises(PanoStepError):
            extract_markups_control_points_lps(_NodeWithBadParent())

    class _NodeWithRigidParent:
        def GetNumberOfControlPoints(self) -> int:
            return 1

        def GetParentTransformNode(self) -> Any:
            return _RigidParent()

        def GetNthControlPointPositionWorld(self, _i: int, pos: List[float]) -> bool:
            pos[:] = [13.0, 2.0, 3.0]
            return True

    np.testing.assert_allclose(extract_markups_control_points_lps(_NodeWithRigidParent()), [[-13.0, -2.0, 3.0]])


def test_audit_p2_2_ios_close_mesh_data_rejects_mixed_bool_and_float_faces() -> None:
    v_tet, f_tet = _valid_closed_tetrahedron()
    p0 = replace(ios_close_step.ios_close.load_preset(ios_close_step.ios_close.default_preset_path()), min_component_faces=0)
    mixed_bool_v = [[True, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    r_bool = ios_close_step.close_mesh_data(MeshData("mb", mixed_bool_v, f_tet), params=p0)
    assert r_bool["ok"] is False and r_bool["status"] == "UNKNOWN"

    r_ff = ios_close_step.close_mesh_data(MeshData("ff", v_tet, f_tet.astype(np.float64)), params=p0)
    assert r_ff["ok"] is False and r_ff["status"] == "UNKNOWN"


def test_audit_p2_3_mrml_bridge_rejects_bools_on_transforms_points_and_bad_colors() -> None:
    bool_4x4 = np.eye(4, dtype=bool)
    mixed_4x4 = [[True, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    for bad_m in (bool_4x4, mixed_4x4):
        with pytest.raises(FrameError):
            mrml_bridge.transform_ras_to_lps(bad_m)
        with pytest.raises(FrameError):
            mrml_bridge.transform_lps_to_ras(bad_m)

    for bad_pts in ([[True, False, True]], [True, 0.0, 1.0], np.ones((2, 3), dtype=bool)):
        with pytest.raises(FrameError):
            mrml_bridge.points_ras_to_lps(bad_pts)
        with pytest.raises(FrameError):
            mrml_bridge.points_lps_to_ras(bad_pts)

    # 1D (3,) and empty (0, 3) numeric points continue to work
    np.testing.assert_allclose(mrml_bridge.points_lps_to_ras((1.0, 2.0, 3.0)), [[-1.0, -2.0, 3.0]])
    assert mrml_bridge.points_ras_to_lps(np.empty((0, 3), dtype=float)).shape == (0, 3)

    v, f = _valid_closed_tetrahedron()
    with pytest.raises(FrameError):
        mrml_bridge.model_node_from_mesh_lps(v, f, name="bad_c", color_rgb=("r", "g", "b"))  # type: ignore[arg-type]
    with pytest.raises(FrameError):
        mrml_bridge.model_node_from_mesh_lps(v, f, name="bad_o", opacity="bad")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "illegal_stem",
    [
        "guide*1",
        "guide?1",
        "guide<1",
        "guide>1",
        "guide|1",
        'guide"1',
        "guide\n1",
        "guide\t1",
        "\tguide",
        "guide\x01",
        "guide\x7f",
        "COM\u00b9.stl",
    ],
)
def test_audit_p2_4_and_p3_1_mesh_io_stem_windows_illegal_chars_and_mrml_guards(
    illegal_stem: str, tmp_path: Path
) -> None:
    with pytest.raises(MeshIOStepError):
        validate_single_segment_stem(illegal_stem)
    v, f = _valid_closed_tetrahedron()
    with pytest.raises(MeshIOStepError):
        mesh_io_step.MeshIOStep().compare_formats(v, f, tmp_path, stem=illegal_stem, check_self_intersections=False)


def test_audit_p3_1_mesh_to_mrml_model_node_rejects_bool_and_float_faces() -> None:
    v, f = _valid_closed_tetrahedron()
    with pytest.raises(MeshIOStepError):
        mesh_io_step.mesh_to_mrml_model_node([[True, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])  # type: ignore[arg-type]
    with pytest.raises(MeshIOStepError):
        mesh_io_step.mesh_to_mrml_model_node(v, np.array([[0.9, 1.9, 2.9]], dtype=np.float64))


def test_audit_p2_5_and_p3_3_canal_step_check_fov_strict_affine_and_tube_radii() -> None:
    pts = np.array([[-1.0, 2.0, 3.0]], dtype=np.float64)
    for bad_aff in (
        np.diag([-0.5, 0.5, 0.5, 1.0]),  # mirrored det < 0
        np.eye(4, dtype=bool),  # bool affine
        np.diag([1.0, 1.0, 1.0, 2.0]),  # invalid homogeneous bottom row
    ):
        with pytest.raises(canal_step.CanalStepError):
            canal_step._check_fov(pts, bad_aff, [0, 10, 0, 10, 0, 10])

    draft = canal_step.build_canal_draft([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], 1.25, input_frame="CBCT_LPS")
    bad_path = SimpleNamespace(radii_mm=np.array([1.0, 2.0]), points=draft.path.points)
    with pytest.raises(canal_step.CanalStepError):
        canal_step.tube_polydata_ras(replace(draft, path=bad_path))  # type: ignore[arg-type]


def test_audit_p2_6_sinus_point_node_to_lps_strict_count_status_and_bool() -> None:
    class _TwoPointFirstUndefined:
        PositionDefined = 2

        def GetScene(self) -> object:
            return object()

        def GetParentTransformNode(self) -> None:
            return None

        def GetNumberOfDefinedControlPoints(self) -> int:
            return 1

        def GetNumberOfControlPoints(self) -> int:
            return 2

        def GetNthControlPointPositionStatus(self, i: int) -> int:
            return 0 if i == 0 else 2

        def GetNthControlPointPositionWorld(self, _i: int, ras: List[float]) -> bool:
            ras[:] = [0.0, 0.0, 0.0]
            return True

    class _StatusPreviewSinglePoint:
        def GetScene(self) -> object:
            return object()

        def GetParentTransformNode(self) -> None:
            return None

        def GetNumberOfDefinedControlPoints(self) -> int:
            return 1

        def GetNumberOfControlPoints(self) -> int:
            return 1

        def GetNthControlPointPositionStatus(self, _i: int) -> int:
            return 1  # PositionPreview

        def GetNthControlPointPositionWorld(self, _i: int, ras: List[float]) -> bool:
            ras[:] = [1.0, 2.0, 3.0]
            return True

    class _BoolCoordsPoint:
        PositionDefined = 2

        def GetScene(self) -> object:
            return object()

        def GetParentTransformNode(self) -> None:
            return None

        def GetNumberOfDefinedControlPoints(self) -> int:
            return 1

        def GetNumberOfControlPoints(self) -> int:
            return 1

        def GetNthControlPointPositionStatus(self, _i: int) -> int:
            return 2

        def GetNthControlPointPositionWorld(self, _i: int, ras: List[Any]) -> bool:
            ras[:] = [True, False, 1.0]
            return True

    for bad_node in (_TwoPointFirstUndefined(), _StatusPreviewSinglePoint(), _BoolCoordsPoint()):
        with pytest.raises(SinusError):
            sinus_step.point_node_to_lps(bad_node)


def test_audit_p3_2_load_segmentation_rejects_nan_json_constants(tmp_path: Path) -> None:
    import hashlib

    arr_bytes = b"synthetic-arrays"
    (tmp_path / "arrays.npz").write_bytes(arr_bytes)
    meta_bytes = json.dumps({"case_id": "C1", "case_key": "real_lower", "info": {"dims_kji": [2, 2, 2]}}).encode("utf-8")
    (tmp_path / "meta.json").write_bytes(meta_bytes)
    np.savez_compressed(tmp_path / "seg.npz", mask__lower_teeth=np.ones((2, 2, 2), dtype=bool))
    seg_bytes = (tmp_path / "seg.npz").read_bytes()
    seg_meta_raw = (
        '{"case_id":"C1","case_key":"real_lower","model_version":"v1","review_status":"draft_ai",'
        '"runtime_seconds":NaN}\n'
    ).encode("utf-8")
    (tmp_path / "seg_meta.json").write_bytes(seg_meta_raw)
    man = {
        "sha256": {
            "arrays.npz": hashlib.sha256(arr_bytes).hexdigest(),
            "meta.json": hashlib.sha256(meta_bytes).hexdigest(),
            "seg.npz": hashlib.sha256(seg_bytes).hexdigest(),
            "seg_meta.json": hashlib.sha256(seg_meta_raw).hexdigest(),
        }
    }
    (tmp_path / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(real_segmentation.RealSampleError):
        real_segmentation.load_segmentation(tmp_path)

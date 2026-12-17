"""V2-114: Independent regression tests closing ALL #102 & #104 findings from XA-W14B2 (Astra).

Covers all 10 findings (7 P1, 3 P2, 1 P3 across #102 X-Nav/FDI and #104 Printability/Decimation):
- P1-4 & P2-1: DICOM PS3.15 RequestedProcedureID/AdmissionID, 8-hex DICOM JSON tags & VR elements,
  and numeric F06 HU/GV labels (HUvalue850, HUmean500, GVvalue850) blocked with 0 echo while
  preserving clean IDs (IMP-46, QUAD_1, ID_1, CAD_2, SITE_ID_4, Vietnamese clean tags, IPP/IOP).
- P1-5: Contradictory native nav_export.make_plan payloads (6/6 mutations) FAIL in evaluator & summary.
- P1-6: Opposite-jaw implant tooth numbers (fdi=46, identifier=3) FAIL in evaluator & summary.
- P1-7: Reflected transforms under camelCase meta.implantTransform & PB envelope with extra keys FAIL.
- P2-2: Contradictory clinical/surgical approval text & camelCase isApproved keys FAIL.
- P2-3: Arch FDI decisions remain SE(3) 1000 mm invariant (midline FAIL, boundary spacing/mirror PASS,
  resolved 3.9999 violation FAIL).
- P1-10: Unwelded pinch vertex [0,1]^3 + [1,2]^3 & inter-shell face contact FAIL; 0.0001 disjoint PASS.
- P1-11: Lost 2x3 mm notch caught by exact bidirectional branch-and-bound (H ~ 1.0 mm -> FAIL, SE(3)
  invariant) + fail-closed UNKNOWN on exhausted budget.
- P1-12: Sorted per-shell Euler characteristics catch handle swap (-2, 2) -> (0, 0) (total Euler 0->0).
- P3-1: Unit cube min_edge=1.0 stays PASS under SE(3) 1000 mm while genuinely sub-limit 0.9999 FAILs.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_LIB = _ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB))

from ImplantVNLib.logic.ios_close_step import MeshPrintQCError, print_and_decimation_qc_summary
from ImplantVNLib.logic.real_fdi import FdiNavIntegrityError, fdi_and_xnav_integrity_summary

from ivn import nav_export as N
from ivn.fdi_assign import (
    ArchFdiConsistencyQC,
    FdiAssignError,
    _arch_check_clean_str,
    evaluate_arch_fdi_anatomical_ordering,
)
from ivn.mesh_decimate import (
    DecimationDeviationQC,
    MeshDecimateError,
    _DqcTargetSurface,
    _dqc_bnb_hausdorff_direction,
    evaluate_decimation_geometric_fidelity,
)
from ivn.mesh_qc import (
    GuidePrintabilityMeshQC,
    MeshError,
    evaluate_guide_printability_mesh_qc,
)
from ivn.review import Artifact, ReviewGraph
from ivn.xnav_case_export import (
    XNavExportIntegrityQC,
    verify_xnav_case_export_integrity,
)

_XNAV_KW = dict(
    min_implant_length_mm=6.0,
    max_implant_length_mm=18.0,
    min_implant_diameter_mm=3.0,
    max_implant_diameter_mm=6.0,
)


def _random_se3_1000mm(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q * d
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    t_dir = rng.standard_normal(3)
    t = 1000.0 * t_dir / float(np.linalg.norm(t_dir))
    return q, t


def _apply_se3_pts(pts: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    return np.asarray(pts, dtype=np.float64) @ rot.T + trans


def _make_valid_xnav_dict(
    *,
    length_mm: float = 10.0,
    diameter_mm: float = 4.0,
    matrix_4x4: Any = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    mat = (
        [[1.0, 0.0, 0.0, 12.5], [0.0, 1.0, 0.0, -8.0], [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]]
        if matrix_4x4 is None
        else matrix_4x4
    )
    payload: Dict[str, Any] = {
        "schema": "implantvn.xnav_fixture",
        "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "approval": "not_approved",
        "coordinate_system": "CBCT_LPS",
        "unit": "mm",
        "implants": [
            {
                "id": "IMP-46",
                "fdi": 46,
                "identifier": 30,
                "length_mm": length_mm,
                "diameter_mm": diameter_mm,
                "matrix_4x4": mat,
            }
        ],
    }
    if extra:
        payload.update(extra)
    return payload


def _box_mesh(
    sx: float,
    sy: float,
    sz: float,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    ox, oy, oz = origin
    v = np.array(
        [
            [ox, oy, oz],
            [ox + sx, oy, oz],
            [ox + sx, oy + sy, oz],
            [ox, oy + sy, oz],
            [ox, oy, oz + sz],
            [ox + sx, oy, oz + sz],
            [ox + sx, oy + sy, oz + sz],
            [ox, oy + sy, oz + sz],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _merge_meshes(
    *meshes: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    vs = []
    fs = []
    offset = 0
    for v, f in meshes:
        vs.append(np.asarray(v, dtype=np.float64))
        fs.append(np.asarray(f, dtype=np.int64) + offset)
        offset += len(v)
    return np.vstack(vs), np.vstack(fs)


def _extrude_2d_polygon_prism(
    poly_xy: Sequence[Tuple[float, float]],
    *,
    z0: float = 0.0,
    z1: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed CCW simple polygon prism via exact ear-clipping triangulation."""
    pts = [(float(x), float(y)) for x, y in poly_xy]
    n = len(pts)

    def _cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def _in_tri(p, a, b, c):
        c1 = _cross(a, b, p)
        c2 = _cross(b, c, p)
        c3 = _cross(c, a, p)
        return c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12

    idx = list(range(n))
    tris_2d: List[Tuple[int, int, int]] = []
    while len(idx) > 3:
        clipped = False
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            if _cross(pts[i0], pts[i1], pts[i2]) <= 1e-12:
                continue
            if any(_in_tri(pts[j], pts[i0], pts[i1], pts[i2]) for j in idx if j not in (i0, i1, i2)):
                continue
            tris_2d.append((i0, i1, i2))
            idx.pop(k)
            clipped = True
            break
        if not clipped:
            raise RuntimeError("ear-clipping failed")
    tris_2d.append((idx[0], idx[1], idx[2]))

    v_bot = np.array([[x, y, z0] for x, y in pts], dtype=np.float64)
    v_top = np.array([[x, y, z1] for x, y in pts], dtype=np.float64)
    verts = np.vstack((v_bot, v_top))
    faces: List[Tuple[int, int, int]] = []
    for a, b, c in tris_2d:
        faces.append((a, c, b))
        faces.append((n + a, n + b, n + c))
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j))
        faces.append((i, n + j, n + i))
    return verts, np.asarray(faces, dtype=np.int64)


def _voxel_grid_mesh(
    occupied: Sequence[Tuple[int, int, int]],
    *,
    cell_size: float = 0.2,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Build closed outward-oriented manifold mesh from unit voxel occupancy with shared vertices."""
    occ = set(occupied)
    ox, oy, oz = origin
    vert_map: Dict[Tuple[int, int, int], int] = {}
    verts: List[Tuple[float, float, float]] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        vid = vert_map.get(key)
        if vid is None:
            vid = len(verts)
            vert_map[key] = vid
            verts.append((ox + ix * cell_size, oy + iy * cell_size, oz + iz * cell_size))
        return vid

    # Outward-oriented face definitions: (neighbor delta, 4 CCW corners looking from outside)
    face_defs = [
        ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        ((+1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        ((0, +1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
        ((0, 0, +1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    ]
    tris: List[Tuple[int, int, int]] = []
    for cx, cy, cz in sorted(occ):
        for (dx, dy, dz), corners in face_defs:
            if (cx + dx, cy + dy, cz + dz) in occ:
                continue
            q = [_vid(cx + ax, cy + ay, cz + az) for ax, ay, az in corners]
            tris.append((q[0], q[1], q[2]))
            tris.append((q[0], q[2], q[3]))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


# =============================================================================
# 1. P1-4 & P2-1: DICOM PS3.15, 8-hex DICOM JSON tags, and numeric HU/GV F06
# =============================================================================


@pytest.mark.parametrize(
    ("payload", "secret"),
    [
        ("RequestedProcedureID-Q7", "RequestedProcedureID"),
        ("AdmissionID-Q7", "AdmissionID"),
        ("00100010", "00100010"),
        ("00401001", "00401001"),
        ("00380010", "00380010"),
        ("(0010,0010)", "0010,0010"),
        ("HUvalue850", "HUvalue850"),
        ("HUmean500", "HUmean500"),
        ("HUmin100", "HUmin100"),
        ("HUmax900", "HUmax900"),
        ("HUscore4", "HUscore4"),
        ("GVvalue850", "GVvalue850"),
        ("SITEHU_CALIBRATED", "SITEHU_CALIBRATED"),
    ],
)
def test_01_p1_4_and_p2_1_dicom_and_f06_blocked_zero_echo_all_entrypoints(payload: str, secret: str) -> None:
    # (a) X-Nav nested value & key
    for xpayload in (
        _make_valid_xnav_dict(extra={"nested": {"val": payload}}),
        _make_valid_xnav_dict(extra={"nested": {payload: "clean"}}),
    ):
        with pytest.raises(N.NavExportError) as exc_x:
            verify_xnav_case_export_integrity(xpayload, **_XNAV_KW)
        assert payload not in str(exc_x.value) and secret not in str(exc_x.value)
        assert exc_x.value.__cause__ is None

    # (b) FDI arch clean-str & summary case_tag
    with pytest.raises(FdiAssignError) as exc_a:
        _arch_check_clean_str(payload, "probe")
    assert payload not in str(exc_a.value) and secret not in str(exc_a.value)
    assert exc_a.value.__cause__ is None

    with pytest.raises(FdiNavIntegrityError) as exc_s:
        fdi_and_xnav_integrity_summary(case_tag=payload)
    assert payload not in str(exc_s.value) and secret not in str(exc_s.value)
    assert exc_s.value.__cause__ is None

    # (c) Printability part_id & summary part_id
    v, f = _box_mesh(10.0, 10.0, 10.0)
    with pytest.raises(MeshError) as exc_p:
        evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, part_id=payload
        )
    assert payload not in str(exc_p.value) and secret not in str(exc_p.value)
    assert exc_p.value.__cause__ is None

    with pytest.raises(MeshPrintQCError) as exc_ps:
        print_and_decimation_qc_summary(part_id=payload)
    assert payload not in str(exc_ps.value) and secret not in str(exc_ps.value)
    assert exc_ps.value.__cause__ is None


def test_02_p1_4_dicom_json_element_object_blocked_zero_echo() -> None:
    # Exact Astra P1-4 repro: meta={"00100010":{"vr":"PN","Value":[{"Alphabetic":"SYNTH^QA"}]}}
    for bad_meta in (
        {"00100010": {"vr": "PN", "Value": [{"Alphabetic": "SYNTH^QA"}]}},
        {"x": {"vr": "PN", "Value": [{"Alphabetic": "SYNTH^QA"}]}},
        {"00401001": {"vr": "SH", "Value": ["Q7"]}},
        {"00380010": {"vr": "LO", "Value": ["ADM-Q7"]}},
    ):
        with pytest.raises(N.NavExportError) as exc:
            verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"meta": bad_meta}), **_XNAV_KW)
        assert "SYNTH^QA" not in str(exc.value)
        assert "00100010" not in str(exc.value)
        assert "00401001" not in str(exc.value)
        assert "00380010" not in str(exc.value)
        assert exc.value.__cause__ is None


@pytest.mark.parametrize(
    "clean_id",
    [
        "IMP-46",
        "QUAD_1",
        "ID_1",
        "CAD_2",
        "SITE_ID_4",
        "huấn_luyện_mô_hình",
        "Hàm dưới: răng 46",
        "độ_nghiêng_30",
        "Hàm trên: răng 16",
        "Ha\u0300m tre\u0302n: ra\u0306ng 16",
        "GUIDED2",
        "CLOSED5",
        "guide_GUIDED2_A",
        "thu_nghiem_1",
        "guide_lower_36",
    ],
)
def test_03_p1_4_and_p2_1_clean_ids_and_technical_dicom_keys_preserved(clean_id: str) -> None:
    qc_x = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(
            extra={
                "note": clean_id,
                "image_position_patient_mm": [0.0, 0.0, 0.0],
                "image_orientation_patient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            }
        ),
        **_XNAV_KW,
    )
    assert qc_x.status == "PASS" and qc_x.phi_free is True
    sx = fdi_and_xnav_integrity_summary(xnav_qc=qc_x, case_tag=clean_id)
    assert sx["overall_status"] == "PASS" and sx["phi_free"] is True and sx["case_tag"] == clean_id
    assert _arch_check_clean_str(clean_id, "probe") == clean_id

    v, f = _box_mesh(10.0, 10.0, 10.0)
    qc_p = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, part_id=clean_id
    )
    assert qc_p.status == "PASS" and qc_p.part_id == clean_id
    sp = print_and_decimation_qc_summary(qc_p, part_id=clean_id)
    assert sp["overall_status"] == "PASS" and sp["part_id"] == clean_id and sp["phi_free"] is True


# =============================================================================
# 2. P1-5: Contradictory native nav_export.make_plan payloads (6/6 mutations FAIL)
# =============================================================================


def _make_native_plan_dict() -> Dict[str, Any]:
    img = N.make_image(volume_sha256="a" * 64, modality="CBCT")
    imp = N.make_implant(
        id="IMP-46",
        fdi=46,
        platform_lps=(0.0, 0.0, 0.0),
        apex_lps=(0.0, 0.0, 10.0),
        length_mm=10.0,
        diameter_mm=4.0,
    )
    plan = N.make_plan(img, [imp], source="v2_114_qa")
    return json.loads(N.dumps(plan))


def test_04_p1_5_valid_native_plan_passes_and_all_6_mutations_fail() -> None:
    base = _make_native_plan_dict()
    qc_ok = verify_xnav_case_export_integrity(base, **_XNAV_KW)
    assert qc_ok.status == "PASS" and qc_ok.passed is True
    s_ok = fdi_and_xnav_integrity_summary(xnav_qc=qc_ok)
    assert s_ok["overall_status"] == "PASS" and s_ok["passed"] is True

    mutations: List[Tuple[str, Any]] = [
        ("reverse_apex_z", lambda d: d["implants"][0].__setitem__("apex_lps", [0.0, 0.0, -10.0])),
        ("zero_axis", lambda d: d["implants"][0].__setitem__("axis_lps", [0.0, 0.0, 0.0])),
        ("matrix_I3", lambda d: d["implants"][0].__setitem__("matrix_4x4", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        ("unit_cm", lambda d: d.__setitem__("unit", "cm")),
        ("coord_RAS", lambda d: d.__setitem__("coordinate_system", "RAS")),
        ("handedness_left", lambda d: d.__setitem__("handedness", "left")),
    ]
    for name, mutate in mutations:
        bad = copy.deepcopy(base)
        mutate(bad)
        qc = verify_xnav_case_export_integrity(bad, **_XNAV_KW)
        assert qc.status == "FAIL" and qc.passed is False and qc.schema_passed is False, name
        s = fdi_and_xnav_integrity_summary(xnav_qc=qc)
        assert s["overall_status"] == "FAIL" and s["passed"] is False, name

    # Privacy scan MUST still execute BEFORE N.loads (0 echo on PHI inside invalid native plan)
    bad_phi = copy.deepcopy(base)
    bad_phi["unit"] = "cm"
    bad_phi["provenance"]["source"] = "PatientName:SecretAlice"
    with pytest.raises(N.NavExportError) as exc:
        verify_xnav_case_export_integrity(bad_phi, **_XNAV_KW)
    assert "SecretAlice" not in str(exc.value)
    assert exc.value.__cause__ is None


# =============================================================================
# 3. P1-6: Opposite jaws accepted for one implant (fdi=46, identifier=3 -> FAIL)
# =============================================================================


def test_05_p1_6_opposite_jaw_fdi_vs_universal_identifier_rejected() -> None:
    bad = _make_valid_xnav_dict()
    bad["implants"][0]["fdi"] = 46
    bad["implants"][0]["identifier"] = 3  # Universal 3 is tooth 16 (upper), NOT 46 (Universal 30)
    qc = verify_xnav_case_export_integrity(bad, **_XNAV_KW)
    assert qc.status == "FAIL" and qc.schema_passed is False
    assert "implant_tooth_number_mismatch" in qc.failure_reasons
    s = fdi_and_xnav_integrity_summary(xnav_qc=qc)
    assert s["overall_status"] == "FAIL" and s["passed"] is False
    assert "implant_tooth_number_mismatch" in s["blocking_reasons"]

    # Matching fdi=46 / identifier=30 passes
    good = _make_valid_xnav_dict()
    qc_ok = verify_xnav_case_export_integrity(good, **_XNAV_KW)
    assert qc_ok.status == "PASS"


# =============================================================================
# 4. P1-7: Reflected transforms under camelCase & PB envelope with extra keys
# =============================================================================


def test_06_p1_7_reflected_transforms_camelcase_and_pb_extra_keys_caught() -> None:
    refl_flat = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, -1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    for extra in (
        {"meta": {"implantTransform": refl_flat}},
        {"metadata": {"row": 4, "col": 4, "data": refl_flat, "units": "mm"}},
    ):
        qc = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra=extra), **_XNAV_KW)
        assert qc.status == "FAIL" and qc.frames_passed is False, extra
        assert qc.n_transforms_checked == 2 and qc.n_failed_transforms == 1, extra
        assert qc.min_matrix_det == pytest.approx(-1.0, abs=1e-12)
        s = fdi_and_xnav_integrity_summary(xnav_qc=qc)
        assert s["overall_status"] == "FAIL" and s["passed"] is False

    # Valid PB envelope with units="mm" passes; units="cm" fails schema
    id_flat = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    qc_pb_ok = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(extra={"metadata": {"row": 4, "col": 4, "data": id_flat, "units": "mm"}}), **_XNAV_KW
    )
    assert qc_pb_ok.status == "PASS" and qc_pb_ok.n_transforms_checked == 2

    qc_pb_cm = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(extra={"metadata": {"row": 4, "col": 4, "data": id_flat, "units": "cm"}}), **_XNAV_KW
    )
    assert qc_pb_cm.status == "FAIL" and "invalid_coordinate_frame_or_unit" in qc_pb_cm.failure_reasons


# =============================================================================
# 5. P2-2: Contradictory clinical/surgical approval text & camelCase flags
# =============================================================================


@pytest.mark.parametrize(
    ("extra", "expected_reason"),
    [
        ({"review_status": "approved_for_surgery"}, "approval_must_be_not_approved"),
        ({"reviewStatus": "approved_for_surgery"}, "approval_must_be_not_approved"),
        ({"review": {"isApproved": True}}, "approval_must_be_not_approved"),
        ({"review": {"isCleared": True}}, "approval_must_be_not_approved"),
        ({"label": "NOT RESEARCH ONLY - APPROVED FOR SURGERY"}, "invalid_clinical_label"),
        ({"label": "RESEARCH ONLY - APPROVED FOR SURGERY"}, "invalid_clinical_label"),
    ],
)
def test_07_p2_2_contradictory_clinical_approval_rejected(extra: Dict[str, Any], expected_reason: str) -> None:
    qc = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra=extra), **_XNAV_KW)
    assert qc.status == "FAIL" and qc.schema_passed is False
    assert expected_reason in qc.failure_reasons
    s = fdi_and_xnav_integrity_summary(xnav_qc=qc)
    assert s["overall_status"] == "FAIL" and s["passed"] is False
    assert s["review_status"] == "draft_ai" and s["requires_doctor_confirmation"] is True


# =============================================================================
# 6. P2-3: Arch FDI decisions SE(3) 1000 mm invariance (P0 & random seeds)
# =============================================================================


def test_08_p2_3_arch_fdi_se3_1000mm_boundary_and_midline_invariance() -> None:
    mid0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    occ0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ant0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    poses = [(np.eye(3), np.zeros(3))] + [_random_se3_1000mm(seed) for seed in (0, 1, 2, 7, 42)]

    for rot, t in poses:
        mid = tuple((rot @ mid0 + t).tolist())
        occ = tuple((rot @ occ0).tolist())
        ant = tuple((rot @ ant0).tolist())

        # (a) Exact midline tooth 41 at (0, -10, 0) MUST stay FAIL under P0 and all seeds
        p41_mid = tuple((rot @ np.array([0.0, -10.0, 0.0]) + t).tolist())
        qc_mid = evaluate_arch_fdi_anatomical_ordering(
            {41: p41_mid},
            jaw="lower",
            occlusal_axis_lps=occ,
            midline_lps=mid,
            anterior_dir_lps=ant,
            min_adjacent_spacing_mm=1.0,
            max_bilateral_asymmetry_mm=10.0,
        )
        assert qc_mid.status == "FAIL" and 41 in qc_mid.quadrant_side_violations
        assert fdi_and_xnav_integrity_summary(arch_qc=qc_mid)["overall_status"] == "FAIL"

        # (b) Exact boundary spacing=4.0 and mirror_err=0.0 MUST stay PASS under P0 and all seeds
        p41 = tuple((rot @ np.array([-2.0, -10.0, 0.0]) + t).tolist())
        p31 = tuple((rot @ np.array([+2.0, -10.0, 0.0]) + t).tolist())
        for lim_s, lim_a in ((4.0, 10.0), (1.0, 0.0)):
            qc_bnd = evaluate_arch_fdi_anatomical_ordering(
                {41: p41, 31: p31},
                jaw="lower",
                occlusal_axis_lps=occ,
                midline_lps=mid,
                anterior_dir_lps=ant,
                min_adjacent_spacing_mm=lim_s,
                max_bilateral_asymmetry_mm=lim_a,
            )
            assert qc_bnd.status == "PASS" and qc_bnd.passed is True
            assert fdi_and_xnav_integrity_summary(arch_qc=qc_bnd)["overall_status"] == "PASS"

        # (c) Resolved genuine violations (spacing=3.9999 < 4.0, mirror_err=1e-4 > 0.0) MUST stay FAIL
        p31_close = tuple((rot @ np.array([+1.9999, -10.0, 0.0]) + t).tolist())
        qc_viol_s = evaluate_arch_fdi_anatomical_ordering(
            {41: p41, 31: p31_close},
            jaw="lower",
            occlusal_axis_lps=occ,
            midline_lps=mid,
            anterior_dir_lps=ant,
            min_adjacent_spacing_mm=4.0,
            max_bilateral_asymmetry_mm=10.0,
        )
        assert qc_viol_s.status == "FAIL" and "adjacent_site_spacing_below_minimum" in qc_viol_s.failure_reasons
        qc_viol_a = evaluate_arch_fdi_anatomical_ordering(
            {41: p41, 31: p31_close},
            jaw="lower",
            occlusal_axis_lps=occ,
            midline_lps=mid,
            anterior_dir_lps=ant,
            min_adjacent_spacing_mm=1.0,
            max_bilateral_asymmetry_mm=0.0,
        )
        assert qc_viol_a.status == "FAIL" and "bilateral_mirror_asymmetry_exceeds_maximum" in qc_viol_a.failure_reasons

    # (d) Forging huge coord_ulp_tol_mm rejected in BOTH validate() and real_fdi summary
    qc_ref = evaluate_arch_fdi_anatomical_ordering(
        {41: (-2.0, -10.0, 0.0), 31: (2.0, -10.0, 0.0)},
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=0.0,
    )
    bad_d = dict(qc_ref.__dict__)
    bad_d["coord_ulp_tol_mm"] = 0.01
    with pytest.raises(FdiAssignError):
        ArchFdiConsistencyQC(**bad_d)


# =============================================================================
# 7. P1-10: Unwelded pinch vertex [0,1]^3 + [1,2]^3 & inter-shell contacts
# =============================================================================


def test_09_p1_10_unwelded_pinch_and_inter_shell_contact_rejected_disjoint_passes() -> None:
    v1, f1 = _box_mesh(1.0, 1.0, 1.0, origin=(0.0, 0.0, 0.0))
    v2, f2 = _box_mesh(1.0, 1.0, 1.0, origin=(1.0, 1.0, 1.0))
    v_pinch, f_pinch = _merge_meshes((v1, f1), (v2, f2))

    # Disjoint control offset by 0.0001 per axis
    v2_disj, f2_disj = _box_mesh(1.0, 1.0, 1.0, origin=(1.0001, 1.0001, 1.0001))
    v_disj, f_disj = _merge_meshes((v1, f1), (v2_disj, f2_disj))

    # Inter-shell face contact (cube 2 shifted by (1, 0.5, 0.5): touches face x=1 without sharing a vertex)
    v2_face, f2_face = _box_mesh(1.0, 1.0, 1.0, origin=(1.0, 0.5, 0.5))
    v_face_touch, f_face_touch = _merge_meshes((v1, f1), (v2_face, f2_face))

    p_kw = dict(min_edge_length_mm=0.001, max_aspect_ratio=1000.0, min_wall_volume_mm3=0.001)
    for rot, t in ((np.eye(3), np.zeros(3)), _random_se3_1000mm(0)):
        qc_pinch = evaluate_guide_printability_mesh_qc(_apply_se3_pts(v_pinch, rot, t), f_pinch, **p_kw)
        assert qc_pinch.status == "FAIL" and qc_pinch.passed is False
        assert qc_pinch.n_non_manifold_vertices == 1 and qc_pinch.volume_mm3 is None
        assert "NON_MANIFOLD_VERTICES_DETECTED" in qc_pinch.failure_reasons
        assert print_and_decimation_qc_summary(qc_pinch)["overall_status"] == "FAIL"

        qc_face = evaluate_guide_printability_mesh_qc(_apply_se3_pts(v_face_touch, rot, t), f_face_touch, **p_kw)
        assert qc_face.status == "FAIL" and qc_face.passed is False
        assert print_and_decimation_qc_summary(qc_face)["overall_status"] == "FAIL"

        qc_disj = evaluate_guide_printability_mesh_qc(_apply_se3_pts(v_disj, rot, t), f_disj, **p_kw)
        assert qc_disj.status == "PASS" and qc_disj.passed is True
        assert qc_disj.n_non_manifold_vertices == 0 and qc_disj.volume_mm3 == pytest.approx(2.0, abs=1e-9)
        assert print_and_decimation_qc_summary(qc_disj)["overall_status"] == "PASS"


# =============================================================================
# 8. P1-11: Lost 2x3 mm notch caught by exact bidirectional branch-and-bound
# =============================================================================


def test_10_p1_11_lost_2x3_notch_caught_bnb_se3_and_fail_closed_unknown() -> None:
    poly = [
        (0.0, 0.0),
        (41.5, 0.0),
        (41.5, 3.0),
        (43.5, 3.0),
        (43.5, 0.0),
        (100.0, 0.0),
        (100.0, 100.0),
        (0.0, 100.0),
    ]
    v_orig, f_orig = _extrude_2d_polygon_prism(poly, z0=0.0, z1=0.2)
    v_dec, f_dec = _box_mesh(100.0, 100.0, 0.2, origin=(0.0, 0.0, 0.0))
    assert len(f_orig) == 28 and len(f_dec) == 12

    qc_id = evaluate_decimation_geometric_fidelity(
        v_orig,
        f_orig,
        v_dec,
        f_dec,
        max_hausdorff_mm=0.5,
        max_rms_mm=0.25,
        max_volume_drift_pct=5.0,
        require_topology_preservation=True,
    )
    assert qc_id.status == "FAIL" and qc_id.passed is False
    assert qc_id.hausdorff_verified is True
    assert 0.99 <= qc_id.hausdorff_mm <= 1.0001
    assert "HAUSDORFF_EXCEEDED" in qc_id.failure_reasons
    s_id = print_and_decimation_qc_summary(decimation_qc=qc_id)
    assert s_id["overall_status"] == "FAIL" and "HAUSDORFF_EXCEEDED" in s_id["blocking_reasons"]

    # SE(3) 1000 mm invariance at P2
    rot, t = _random_se3_1000mm(2)
    qc_p2 = evaluate_decimation_geometric_fidelity(
        _apply_se3_pts(v_orig, rot, t),
        f_orig,
        _apply_se3_pts(v_dec, rot, t),
        f_dec,
        max_hausdorff_mm=0.5,
        max_rms_mm=0.25,
        max_volume_drift_pct=5.0,
        require_topology_preservation=True,
    )
    assert qc_p2.status == "FAIL"
    assert abs(qc_p2.hausdorff_mm - qc_id.hausdorff_mm) < 1e-11
    assert abs(qc_p2.rms_mm - qc_id.rms_mm) < 1e-11

    # Exhausted BnB budget -> fail-closed UNKNOWN in BOTH DecimationDeviationQC and summary
    surf = _DqcTargetSurface(v_orig, f_orig)
    lb_ex, ub_ex, ver_ex = _dqc_bnb_hausdorff_direction(
        v_dec, f_dec, surf, init_lb=0.0, max_hausdorff_mm=0.5, max_splits=1
    )
    assert ver_ex is False and lb_ex <= 0.5 < ub_ex

    v_b, f_b = _box_mesh(10.0, 10.0, 10.0)
    good = evaluate_decimation_geometric_fidelity(
        v_b, f_b, v_b, f_b, max_hausdorff_mm=0.5, max_rms_mm=0.25, max_volume_drift_pct=5.0
    )
    unk_d = dict(good.__dict__)
    unk_d["hausdorff_verified"] = False
    unk_d["hausdorff_upper_bound_mm"] = 0.8
    unk_d["status"] = "UNKNOWN"
    unk_d["passed"] = False
    unk_d["failure_reasons"] = ("HAUSDORFF_UPPER_BOUND_UNVERIFIED",)
    qc_unk = DecimationDeviationQC(**unk_d)
    assert qc_unk.status == "UNKNOWN" and qc_unk.passed is False
    s_unk = print_and_decimation_qc_summary(decimation_qc=qc_unk)
    assert s_unk["overall_status"] == "UNKNOWN" and s_unk["passed"] is False

    # Forging verified=True while upper_bound > max_hausdorff_mm rejected
    forged = dict(good.__dict__)
    forged["hausdorff_verified"] = True
    forged["hausdorff_upper_bound_mm"] = 0.8
    with pytest.raises(MeshDecimateError):
        DecimationDeviationQC(**forged)


# =============================================================================
# 9. P1-12: Sorted per-shell Euler characteristics catch (-2, 2) -> (0, 0)
# =============================================================================


def test_11_p1_12_per_shell_euler_catches_moved_handles() -> None:
    full_grid = [(x, y, 0) for x in range(5) for y in range(3)]
    grid1_two_holes = [c for c in full_grid if c not in {(1, 1, 0), (3, 1, 0)}]
    grid2_no_holes = list(full_grid)
    grid_one_hole = [c for c in full_grid if c != (1, 1, 0)]

    v_a1, f_a1 = _voxel_grid_mesh(grid1_two_holes, cell_size=0.2, origin=(0.0, 0.0, 0.0))
    v_a2, f_a2 = _voxel_grid_mesh(grid2_no_holes, cell_size=0.2, origin=(2.0, 0.0, 0.0))
    v_orig, f_orig = _merge_meshes((v_a1, f_a1), (v_a2, f_a2))

    v_b1, f_b1 = _voxel_grid_mesh(grid_one_hole, cell_size=0.2, origin=(0.0, 0.0, 0.0))
    v_b2, f_b2 = _voxel_grid_mesh(grid_one_hole, cell_size=0.2, origin=(2.0, 0.0, 0.0))
    v_dec, f_dec = _merge_meshes((v_b1, f_b1), (v_b2, f_b2))

    # Both inputs are clean printable closed manifolds with total Euler == 0
    p_kw = dict(min_edge_length_mm=0.001, max_aspect_ratio=1000.0, min_wall_volume_mm3=0.001)
    assert evaluate_guide_printability_mesh_qc(v_orig, f_orig, **p_kw).status == "PASS"
    assert evaluate_guide_printability_mesh_qc(v_dec, f_dec, **p_kw).status == "PASS"

    qc = evaluate_decimation_geometric_fidelity(
        v_orig,
        f_orig,
        v_dec,
        f_dec,
        max_hausdorff_mm=0.15,
        max_rms_mm=0.1,
        max_volume_drift_pct=1.0,
        require_topology_preservation=True,
    )
    assert qc.orig_euler == 0 and qc.dec_euler == 0
    assert qc.orig_component_eulers == (-2, 2)
    assert qc.dec_component_eulers == (0, 0)
    assert qc.topology_preserved is False
    assert qc.status == "FAIL" and "TOPOLOGY_NOT_PRESERVED" in qc.failure_reasons

    s = print_and_decimation_qc_summary(decimation_qc=qc)
    assert s["overall_status"] == "FAIL" and s["passed"] is False
    assert s["decimation_qc"]["orig_component_eulers"] == [-2, 2]
    assert s["decimation_qc"]["dec_component_eulers"] == [0, 0]

    # Forging topology_preserved=True rejected in both validators
    bad = dict(qc.__dict__)
    bad["topology_preserved"] = True
    bad["status"] = "PASS"
    bad["passed"] = True
    bad["failure_reasons"] = ()
    with pytest.raises(MeshDecimateError):
        DecimationDeviationQC(**bad)


# =============================================================================
# 10. P3-1: Unit cube min_edge=1.0 stays PASS under SE(3) 1000 mm
# =============================================================================


def test_12_p3_1_unit_cube_min_edge_1_stays_pass_under_se3_1000mm() -> None:
    v_unit, f_unit = _box_mesh(1.0, 1.0, 1.0)
    v_short, f_short = _box_mesh(0.9999, 1.0, 1.0)
    p_kw = dict(min_edge_length_mm=1.0, max_aspect_ratio=1000.0, min_wall_volume_mm3=0.001)

    for rot, t in [(np.eye(3), np.zeros(3))] + [_random_se3_1000mm(s) for s in (0, 1, 2, 7, 42)]:
        qc_ok = evaluate_guide_printability_mesh_qc(_apply_se3_pts(v_unit, rot, t), f_unit, **p_kw)
        assert qc_ok.status == "PASS" and qc_ok.passed is True
        assert print_and_decimation_qc_summary(qc_ok)["overall_status"] == "PASS"

        qc_bad = evaluate_guide_printability_mesh_qc(_apply_se3_pts(v_short, rot, t), f_short, **p_kw)
        assert qc_bad.status == "FAIL" and "MIN_EDGE_LENGTH_BELOW_THRESHOLD" in qc_bad.failure_reasons
        assert print_and_decimation_qc_summary(qc_bad)["overall_status"] == "FAIL"

    # Forged edge_length_ulp_tol_mm rejected
    qc_ref = evaluate_guide_printability_mesh_qc(v_unit, f_unit, **p_kw)
    forged = dict(qc_ref.__dict__)
    forged["edge_length_ulp_tol_mm"] = 0.001
    with pytest.raises(MeshError):
        GuidePrintabilityMeshQC(**forged)


# =============================================================================
# 11. ReviewGraph Immutability & Real Bundle Performance Check (< 4s)
# =============================================================================


def test_13_review_graph_immutable_and_real_bundles_fast() -> None:
    rg = ReviewGraph()
    rg.add(Artifact(id="xnav_export", kind="nav_export", state="draft_ai"))
    rg.add(Artifact(id="guide_stl", kind="surgical_guide", state="draft_ai"))
    snap_states = {k: (a.state, a.version, a.kind) for k, a in rg.a.items()}
    snap_log = copy.deepcopy(rg.log)

    qc_x = verify_xnav_case_export_integrity(_make_native_plan_dict(), **_XNAV_KW)
    s_x = fdi_and_xnav_integrity_summary(xnav_qc=qc_x, case_tag="QUAD_1")
    json.dumps(s_x, allow_nan=False)

    v, f = _box_mesh(10.0, 10.0, 10.0)
    qc_p = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=10.0, min_wall_volume_mm3=100.0, part_id="QUAD_1"
    )
    qc_d = evaluate_decimation_geometric_fidelity(
        v, f, v, f, max_hausdorff_mm=0.5, max_rms_mm=0.25, max_volume_drift_pct=5.0
    )
    s_p = print_and_decimation_qc_summary(qc_p, qc_d, part_id="QUAD_1")
    json.dumps(s_p, allow_nan=False)

    assert {k: (a.state, a.version, a.kind) for k, a in rg.a.items()} == snap_states
    assert rg.log == snap_log

    # Real bundles (real_lower / real_upper) decimation fidelity must stay < 4s
    bundle_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    if not bundle_dir:
        cand = _ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
        if cand.is_dir():
            bundle_dir = str(cand)
    if bundle_dir and (Path(bundle_dir) / "real_lower").is_dir():
        import dataclasses
        from ImplantVNLib.logic.real_sample import load_real_bundle
        from ivn import ios_close as ic
        from ivn.mesh_decimate import decimate_quadric

        for case, up_lps in (("real_lower", (0.0, 0.0, 1.0)), ("real_upper", (0.0, 0.0, 1.0))):
            bundle = load_real_bundle(Path(bundle_dir) / case)
            ios_mesh = bundle.meshes[0] if case == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
            v_raw = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
            f_raw = np.asarray(ios_mesh.faces, dtype=np.int64)
            up_v = np.asarray(up_lps, dtype=np.float64)
            cusp_ctr = v_raw[int(np.argmax(v_raw @ up_v))]
            p_close = dataclasses.replace(ic.load_preset(ic.default_preset_path()), check_self_intersections=False)
            roi = ic.CropROI(up_lps=up_lps, depth_mm=5.0, points_lps=cusp_ctr[None, :], buffer_mm=8.0, lateral_buffer_mm=6.0)
            v_closed, f_closed, _ = ic.close_open_scan(v_raw, f_raw, params=p_close, crop_roi=roi)
            dec = decimate_quadric(v_closed, f_closed, keep_fraction=0.75, max_error_mm=0.25)
            t0 = time.perf_counter()
            dqc = evaluate_decimation_geometric_fidelity(
                v_closed,
                f_closed,
                dec.vertices,
                dec.faces,
                max_hausdorff_mm=0.5,
                max_rms_mm=0.25,
                max_volume_drift_pct=5.0,
            )
            elapsed = time.perf_counter() - t0
            assert elapsed < 4.0, f"{case} took {elapsed:.2f}s"
            assert dqc.hausdorff_verified is True
            assert dqc.status == "PASS"
            s_real = print_and_decimation_qc_summary(decimation_qc=dqc, part_id=case)
            assert s_real["overall_status"] == "PASS"


# =============================================================================
# 12. V2-114 R2: Regression Tests Closing ALL 4 AUDIT-V2114 Findings (3 P1 · 1 P2)
# =============================================================================


@pytest.mark.parametrize(
    ("payload", "secret"),
    [
        # Cyrillic / Greek / IPA homoglyphs
        ("\u0420atientName-Q7", "atientName"),
        ("P\u0430tientID-Q7", "tientID"),
        ("\u0410dmissionID-Q7", "dmissionID"),
        ("\u041dUvalue850", "Uvalue850"),
        ("\u03a1atientName-Q7", "atientName"),
        ("\u0397Uvalue850", "Uvalue850"),
        ("P\u0251tientID-Q7", "tientID"),
        ("\u029cUvalue850", "Uvalue850"),
        # Forbidden Me / Mc / Zl / Zp Unicode marks
        ("P\u20ddatientName", "atientName"),
        ("H\u20ddU850", "U850"),
        ("IMP\u20dd46", "IMP"),
        ("P\u0903atientName", "atientName"),
        ("H\u0903U850", "U850"),
        ("IMP\u090346", "IMP"),
        ("IMP\u202846", "IMP"),
        ("IMP\u202946", "IMP"),
        # Unseparated raw F06, bone-density, middle-dot H·U, Vietnamese gray value
        ("HUraw", "HUraw"),
        ("GVraw", "GVraw"),
        ("SITEHUraw", "SITEHUraw"),
        ("SITEGVraw", "SITEGVraw"),
        ("BMD_120", "BMD_120"),
        ("cortical_1", "cortical_1"),
        ("850 H\u00b7U", "850"),
        ("Độ xám: 850", "850"),
        # All 17 DICOM PS3.15 Basic Profile tags previously leaking in mesh_qc/ios_close_step
        ("StudyDate-2026", "StudyDate"),
        ("SeriesDate-2026", "SeriesDate"),
        ("AcquisitionDate-2026", "AcquisitionDate"),
        ("ContentDate-2026", "ContentDate"),
        ("StudyTime-1200", "StudyTime"),
        ("DeviceSerialNumber-99", "DeviceSerialNumber"),
        ("StationName-CBCT1", "StationName"),
        ("MedicalRecordLocator-X1", "MedicalRecordLocator"),
        ("ReviewerName-DrX", "ReviewerName"),
        ("EthnicGroup-A", "EthnicGroup"),
        ("Occupation-Eng", "Occupation"),
        ("MilitaryRank-1", "MilitaryRank"),
        ("InstitutionAddress-123", "InstitutionAddress"),
        ("VerifyingObserver-DrX", "VerifyingObserver"),
        ("PersonName-QA", "PersonName"),
        ("AdmittingDiagnoses-Q7", "AdmittingDiagnoses"),
        ("VisitComments-OK", "VisitComments"),
        # AUDIT-V2114R P1-2R, including mixed clean/forbidden tokens.
        ("\u1d18atientName-Q7", "Q7"),
        ("\u029c\u1d1c_850", "850"),
        ("\u1d05\u1d0f\u0299_1990", "1990"),
        ("\u1d0d\u0280\u0274_8899", "8899"),
        ("\u1d04\u1d04\u1d04\u1d05_1234", "1234"),
        ("QA_\u0250_8899", "8899"),
        ("QA_\u02af_8899", "8899"),
        ("QA_\u1d00_8899", "8899"),
        ("QA_\u1dbf_8899", "8899"),
        ("QA_\ua730_8899", "8899"),
        ("GUIDE_😀", "😀"),
        ("ＡＢＣ", "ＡＢＣ"),
        ("Hàm_ＡＢＣ", "ＡＢＣ"),
        ("Hàm_４６", "４６"),
        ("Hàm dưới: răng 46😀", "😀"),
        ("GUIDED2_🏽", "🏽"),
        ("GUIDED2_🇻🇳", "🇻🇳"),
        ("độ_nghiêng_30_sitehu", "sitehu"),
        ("850 H=U", "850"),
        ("H=U_850", "850"),
        ("D=2", "D=2"),
        ("G=V_850", "850"),
        ("giá trị xám 850", "850"),
        ("chỉ số xám 850", "850"),
        ("sitehu", "sitehu"),
        ("sitehu_850", "850"),
        ("GUIDED2_sitehu", "sitehu"),
        ("GUIDED2_D=2", "D=2"),
        ("GUIDED2_PatientName-Q7", "Q7"),
        ("XGUIDED2", "XGUIDED2"),
        *((f"d{grade}bone", f"d{grade}bone") for grade in range(1, 6)),
        # Additional DICOM 8-hex groups
        ("00020010", "00020010"),
        ("30060020", "30060020"),
    ],
)
def test_14_r2_r3_homoglyphs_me_mc_raw_f06_and_ps315_blocked_zero_echo_all_5(payload: str, secret: str) -> None:
    for xpayload in (
        _make_valid_xnav_dict(extra={"nested": {"val": payload}}),
        _make_valid_xnav_dict(extra={"nested": {payload: "clean"}}),
    ):
        with pytest.raises(N.NavExportError) as exc_x:
            verify_xnav_case_export_integrity(xpayload, **_XNAV_KW)
        assert payload not in str(exc_x.value) and secret not in str(exc_x.value)
        assert exc_x.value.__cause__ is None

    with pytest.raises(FdiAssignError) as exc_a:
        _arch_check_clean_str(payload, "probe")
    assert payload not in str(exc_a.value) and secret not in str(exc_a.value)
    assert exc_a.value.__cause__ is None

    with pytest.raises(FdiNavIntegrityError) as exc_s:
        fdi_and_xnav_integrity_summary(case_tag=payload)
    assert payload not in str(exc_s.value) and secret not in str(exc_s.value)
    assert exc_s.value.__cause__ is None

    v, f = _box_mesh(10.0, 10.0, 10.0)
    with pytest.raises(MeshError) as exc_p:
        evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, part_id=payload
        )
    assert payload not in str(exc_p.value) and secret not in str(exc_p.value)
    assert exc_p.value.__cause__ is None

    with pytest.raises(MeshPrintQCError) as exc_ps:
        print_and_decimation_qc_summary(part_id=payload)
    assert payload not in str(exc_ps.value) and secret not in str(exc_ps.value)
    assert exc_ps.value.__cause__ is None


def test_15_r2_p1_1_lowercase_and_case_variant_dicom_json_blocked_zero_echo() -> None:
    for bad_meta in (
        {"x": {"vr": "PN", "value": [{"alphabetic": "SYNTH^QA"}]}},
        {"x": {"VR": "SH", "value": ["Q7"]}},
        {"x": {"vr": "OB", "inlineBinary": "QUJD"}},
        {"x": {"vr": "PN"}},
        {"x": {"alphabetic": "SYNTH^QA"}},
    ):
        with pytest.raises(N.NavExportError) as exc:
            verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"meta": bad_meta}), **_XNAV_KW)
        assert "SYNTH^QA" not in str(exc.value)
        assert "QUJD" not in str(exc.value)
        assert exc.value.__cause__ is None


def test_16_r2_p1_2_explicit_reversed_apex_without_axis_and_camelcase_frame_overrides_fail() -> None:
    # Reversed explicit-fixture apex (20 mm discrepancy vs matrix_4x4 +Z) WITHOUT axis_lps
    mat_id = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    rev_no_axis = _make_valid_xnav_dict()
    rev_no_axis["implants"][0].update(
        {"platform_lps": [0.0, 0.0, 0.0], "apex_lps": [0.0, 0.0, -10.0], "matrix_4x4": mat_id}
    )
    qc_rev = verify_xnav_case_export_integrity(rev_no_axis, **_XNAV_KW)
    assert qc_rev.status == "FAIL" and "implant_geometry_frame_inconsistent" in qc_rev.failure_reasons
    assert fdi_and_xnav_integrity_summary(xnav_qc=qc_rev)["overall_status"] == "FAIL"

    # Consistent explicit-fixture apex WITHOUT axis_lps still PASSES
    ok_no_axis = copy.deepcopy(rev_no_axis)
    ok_no_axis["implants"][0]["apex_lps"] = [0.0, 0.0, 10.0]
    qc_ok = verify_xnav_case_export_integrity(ok_no_axis, **_XNAV_KW)
    assert qc_ok.status == "PASS" and qc_ok.passed is True

    # CamelCase / plural unit, coordinate_system, and handedness overrides at top level & PB dict
    id_flat = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    for bad_extra in (
        {"units": "cm"},
        {"coordinateSystem": "RAS"},
        {"frameHandedness": "left"},
        {"metadata": {"row": 4, "col": 4, "data": id_flat, "coordinateSystem": "RAS"}},
        {"metadata": {"row": 4, "col": 4, "data": id_flat, "frameHandedness": "left"}},
    ):
        qc_bad = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra=bad_extra), **_XNAV_KW)
        assert qc_bad.status == "FAIL" and "invalid_coordinate_frame_or_unit" in qc_bad.failure_reasons, bad_extra
        assert fdi_and_xnav_integrity_summary(xnav_qc=qc_bad)["overall_status"] == "FAIL", bad_extra


def test_17_r2_p1_3_inter_shell_edge_to_edge_x_kiss_rejected_disjoint_passes() -> None:
    va = np.array(
        [
            [-1.0, -0.5, 0.0],
            [-1.0, 0.5, 0.0],
            [-1.0, 0.0, 1.0],
            [1.0, -0.5, 0.0],
            [1.0, 0.5, 0.0],
            [1.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    fa = np.array(
        [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]],
        dtype=np.int64,
    )
    vb = np.array(
        [
            [-0.5, -1.0, 2.0],
            [0.5, -1.0, 2.0],
            [0.0, -1.0, 1.0],
            [-0.5, 1.0, 2.0],
            [0.5, 1.0, 2.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    fb = np.array(
        [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]],
        dtype=np.int64,
    )
    p_kw = dict(min_edge_length_mm=0.001, max_aspect_ratio=1000.0, min_wall_volume_mm3=0.001)
    assert evaluate_guide_printability_mesh_qc(va, fa, **p_kw).status == "PASS"
    assert evaluate_guide_printability_mesh_qc(vb, fb, **p_kw).status == "PASS"

    v_kiss, f_kiss = _merge_meshes((va, fa), (vb, fb))
    vb_disj = vb + np.array([0.0, 0.0, 0.0001], dtype=np.float64)
    v_disj, f_disj = _merge_meshes((va, fa), (vb_disj, fb))

    for rot, t in ((np.eye(3), np.zeros(3)), _random_se3_1000mm(0), _random_se3_1000mm(7)):
        qc_kiss = evaluate_guide_printability_mesh_qc(_apply_se3_pts(v_kiss, rot, t), f_kiss, **p_kw)
        assert qc_kiss.status == "FAIL" and qc_kiss.passed is False
        assert qc_kiss.n_self_intersections is not None and qc_kiss.n_self_intersections >= 1
        assert "SELF_INTERSECTIONS_EXCEEDED" in qc_kiss.failure_reasons
        assert print_and_decimation_qc_summary(qc_kiss)["overall_status"] == "FAIL"

        qc_disj = evaluate_guide_printability_mesh_qc(_apply_se3_pts(v_disj, rot, t), f_disj, **p_kw)
        assert qc_disj.status == "PASS" and qc_disj.passed is True
        assert qc_disj.volume_mm3 == pytest.approx(2.0, abs=1e-9)
        assert print_and_decimation_qc_summary(qc_disj)["overall_status"] == "PASS"


@pytest.mark.parametrize(
    "bad_extra",
    [
        {"approvedForSurgery": True},
        {"readyForSurgery": True},
        {"clinicalUse": True},
        {"surgicalUse": True},
        {"clinicalClearance": "approved"},
        {"review_status": "not_unapproved"},
        {"review_status": "clinical_ready"},
        {"clinical_status": "ready"},
        {"meta": {"approvedForSurgery": True}},
    ],
)
def test_18_r2_p2_1_contradictory_surgical_clinical_approval_flags_and_double_negation_fail(
    bad_extra: Dict[str, Any],
) -> None:
    qc = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra=bad_extra), **_XNAV_KW)
    assert qc.status == "FAIL" and qc.schema_passed is False
    assert "approval_must_be_not_approved" in qc.failure_reasons
    s = fdi_and_xnav_integrity_summary(xnav_qc=qc)
    assert s["overall_status"] == "FAIL" and s["passed"] is False
    assert s["review_status"] == "draft_ai" and s["requires_doctor_confirmation"] is True


@pytest.mark.parametrize("key,format_name", [
    ("transform", "flat"), ("implantTransform", "rows"), ("pose_4x4", "flat"),
    ("transform", "pb"), ("other", "pb"), ("other", "rows"),
    ("transforms", "pb"), ("poses", "rows"), ("transforms", "flat"),
])
def test_r3_every_implant_transform_binds_endpoints_and_axis(key: str, format_name: str) -> None:
    def encode(matrix: np.ndarray) -> Any:
        if format_name == "rows":
            return matrix.tolist()
        flat = matrix.ravel().tolist()
        if format_name == "pb":
            return {"row": 4, "col": 4, "data": flat, "units": "mm"}
        return flat

    for seed in (None, 114):
        matrix = np.eye(4)
        if seed is not None:
            matrix[:3, :3], matrix[:3, 3] = _random_se3_1000mm(seed)
        origin, axis = matrix[:3, 3], matrix[:3, 2]
        valid = _make_valid_xnav_dict()
        imp = valid["implants"][0]
        del imp["matrix_4x4"]
        imp.update({key: encode(matrix), "platform_lps": origin.tolist(), "apex_lps": (origin + 10 * axis).tolist()})
        qc = verify_xnav_case_export_integrity(valid, **_XNAV_KW)
        assert qc.status == "PASS" and qc.n_transforms_checked == 1

        translated = matrix.copy()
        translated[0, 3] += 100
        for mutation in (
            {"apex_lps": (origin - 10 * axis).tolist()},
            {key: encode(translated)},
            {"axis_lps": (-axis).tolist(), "apex_lps": None},
            {key: encode(translated), "platform_lps": None},
            {"matrix_4x4": matrix.tolist(), key: encode(translated)},
        ):
            bad = copy.deepcopy(valid)
            bad["implants"][0].update(mutation)
            qc = verify_xnav_case_export_integrity(bad, **_XNAV_KW)
            assert qc.status == "FAIL" and "implant_geometry_frame_inconsistent" in qc.failure_reasons
            assert fdi_and_xnav_integrity_summary(xnav_qc=qc)["overall_status"] == "FAIL"


def test_r3_conflicting_implant_roll_even_without_endpoints_and_bare_frame() -> None:
    payload = _make_valid_xnav_dict(matrix_4x4=np.eye(4).tolist())
    imp = payload["implants"][0]
    imp["transform"] = np.eye(4).tolist()
    qc = verify_xnav_case_export_integrity(payload, **_XNAV_KW)
    assert qc.status == "PASS" and qc.n_transforms_checked == 2
    imp["transform"] = np.diag([-1.0, -1.0, 1.0, 1.0]).tolist()
    qc = verify_xnav_case_export_integrity(payload, **_XNAV_KW)
    assert qc.status == "FAIL" and "implant_geometry_frame_inconsistent" in qc.failure_reasons
    for frame in ("LPS", "CBCT_LPS", "RAS"):
        qc = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"frame": frame}), **_XNAV_KW)
        if frame == "RAS":
            assert qc.status == "FAIL" and "invalid_coordinate_frame_or_unit" in qc.failure_reasons
            assert fdi_and_xnav_integrity_summary(xnav_qc=qc)["overall_status"] == "FAIL"
        else:
            assert qc.status == "PASS"


def test_r3_navident_frame_description_is_scoped_and_guided_id_roundtrips(tmp_path: Path) -> None:
    from ivn import xnav_case_export as xnav

    files = xnav.export_xnav_research(
        tmp_path / "package", case_id="GUIDED2", implant_id="GUIDED2", site_fdi=46,
        volume=np.ones((4, 4, 4), dtype=np.int16), platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0), diameter_mm=4.0, length_mm=10.0,
    )
    assert xnav.verify_xnav_research_package(tmp_path / "package")["passed"]
    payload = json.loads(files[xnav.XNAV_JSON_NAME].read_text(encoding="utf-8"))
    assert verify_xnav_case_export_integrity(payload, **_XNAV_KW).status == "PASS"
    description = payload["navident_research"]["frame"]
    payload["navident_research"]["frame"] = "RAS"
    for bad in (payload, _make_valid_xnav_dict(extra={"frame": description})):
        qc = verify_xnav_case_export_integrity(bad, **_XNAV_KW)
        assert qc.status == "FAIL" and "invalid_coordinate_frame_or_unit" in qc.failure_reasons


@pytest.mark.parametrize("part_id", ["Hàm_ç", "Hàm_ñ", "Hàm_ä", "Hàm_@46"])
def test_r3_vietnamese_labels_do_not_exempt_arbitrary_unicode_part_ids(part_id: str) -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    with pytest.raises(MeshError) as exc:
        evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, part_id=part_id
        )
    assert part_id not in str(exc.value)
    with pytest.raises(MeshPrintQCError) as summary_exc:
        print_and_decimation_qc_summary(part_id=part_id)
    assert part_id not in str(summary_exc.value)

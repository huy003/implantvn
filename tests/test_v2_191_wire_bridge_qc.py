"""Wave 21 Slice B (#191 WIRE-V291-BRIDGE-QC) unit & integration tests.

Covers:
1. Fail-closed F06 zero-echo preset loader (`load_bridge_biomechanics_preset`) and
   `BridgeBiomechanicsLimits` validation.
2. Per-link `evaluate_multi_implant_plan(..., bridge_qc_limits=...)` on passing,
   undersized (FAIL -> blocked), and curved 3-unit bridges, plus legacy `None` compatibility.
3. Opus B1 & B2: `BridgeError` during per-link QC -> `bridge_qc == ()`,
   `bridge_qc_error == "bridge_qc_uncertifiable"`, `blocked is True`, `bridge is not None`,
   and clean `UNKNOWN` surfacing in `describe()` and `MultiImplantPanel._publish` without
   passing an empty tuple to `bridge_and_tibase_biomechanics_summary`.
4. Opus B3: adversarial dense mesh (>256 interior vertex planes, many non-minimum slope
   kinks + 1 real waist below `req_area`) -> `connector_status == "FAIL"`, `min_area` within
   `1e-6` of analytic area, zero `BridgeError`; plus passing dense mesh with >512 total
   kinks where `|must| <= 512`.
5. Governance: draft MRML attributes (`SaveWithScene=False`, `ImplantVN.BridgeQCStatus`,
   `ImplantVN.PresetSource`), tamper rejection before node creation, and `ReviewGraph`
   immutability.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = _ROOT / "slicer" / "ImplantVN"
if str(_SLICER_PKG) not in sys.path:
    sys.path.insert(0, str(_SLICER_PKG))

from ImplantVNLib.logic import multi_implant_step as multi
from ImplantVNLib.logic.implant_edit import EditPose
from ImplantVNLib.ui import multi_implant_panel as panel_mod
from ImplantVNLib.ui.multi_implant_panel import _CAD, _LIMITS, MultiImplantPanel
from ivn import planner
from ivn.bridge import (
    BridgeConnectorBiomechanics,
    BridgeError,
    BridgeResult,
    evaluate_bridge_connector_and_pontic_qc,
)
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.review import Artifact, ReviewGraph
from tests.test_crown_eval import box


def _valid_preset_dict() -> Dict[str, object]:
    return json.loads(multi.DEFAULT_BRIDGE_BIOMECHANICS_PRESET.read_text(encoding="utf-8"))


def _make_dense_variable_rect_beam(
    xs: np.ndarray,
    half_ws: np.ndarray,
    half_hs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-oriented manifold beam of rectangular rings along +X.

    Each ring k at x=xs[k] has width 2*half_ws[k] along Z and height 2*half_hs[k] along Y,
    with exact cross-sectional area A(x_k) = 4 * half_ws[k] * half_hs[k].
    """
    n_rings = len(xs)
    assert n_rings >= 2
    verts: List[Tuple[float, float, float]] = []
    for k in range(n_rings):
        x = float(xs[k])
        hw = float(half_ws[k])
        hh = float(half_hs[k])
        # Counter-clockwise around +X in (y, z): (-hh, -hw), (+hh, -hw), (+hh, +hw), (-hh, +hw)
        # Wait: verify outward normal with right-hand rule:
        # Side from ring k (x0) to ring k+1 (x1): let's orient explicitly and enforce +volume.
        verts.append((x, -hh, -hw))
        verts.append((x, +hh, -hw))
        verts.append((x, +hh, +hw))
        verts.append((x, -hh, +hw))

    faces: List[Tuple[int, int, int]] = []
    # Start cap at x = xs[0] (outward normal = -X)
    faces.append((0, 1, 2))
    faces.append((0, 2, 3))
    # Side quads between ring k and k+1
    for k in range(n_rings - 1):
        b0 = 4 * k
        b1 = 4 * (k + 1)
        for j in range(4):
            jn = (j + 1) % 4
            faces.append((b0 + j, b1 + j, b1 + jn))
            faces.append((b0 + j, b1 + jn, b0 + jn))
    # End cap at x = xs[-1] (outward normal = +X)
    e = 4 * (n_rings - 1)
    faces.append((e + 0, e + 2, e + 1))
    faces.append((e + 0, e + 3, e + 2))

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    # Verify positive signed volume (outward normals)
    v0 = v_arr[f_arr[:, 0]]
    v1 = v_arr[f_arr[:, 1]]
    v2 = v_arr[f_arr[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
    return v_arr, f_arr


def _bridge_request(
    *,
    centers: Optional[np.ndarray] = None,
    width: float = 3.0,
    link_height: float = 3.5,
    wall: float = 1.05,
    spacing: float = 0.35,
    margin: float = 0.35,
    upper: bool = False,
    bridge_qc_preset_path: Optional[Path] = None,
) -> multi.AssessmentRequest:
    """Build a self-contained 3-unit AssessmentRequest whose path & anatomy clearances pass."""
    affine = np.eye(4)
    affine[:3, 3] = (-40.0, -25.0, -20.0)
    volume = Volume(np.zeros((51, 51, 81), np.float32), affine, (1.0, 1.0, 1.0), "phantom")
    _, y, _ = np.indices(volume.data.shape)
    bone = LabelMap(np.abs(y - 25) < 12, affine)
    canal = LabelMap(y == 8, affine)
    sinus = LabelMap(y == 42, affine)
    masks = planner.AnatomyMasks(
        bone,
        mandibular_canal=None if upper else canal,
        maxillary_sinus=sinus if upper else None,
    )
    if centers is None:
        centers = np.array([[-7.0, 0.0, 0.0], [0.0, 0.0, 0.0], [7.0, 0.0, 0.0]], dtype=np.float64)
    else:
        centers = np.asarray(centers, dtype=np.float64)
    fdi_a, fdi_b = (11, 13) if upper else (41, 43)
    rows = (
        multi.Draft(
            fdi_a,
            EditPose((float(centers[0, 0]), float(centers[0, 1]), 4.0), (0.0, 0.0, 1.0), 4.0, 10.0, "sim-I"),
            "sim-kit",
            "sim-S",
        ),
        multi.Draft(
            fdi_b,
            EditPose((float(centers[-1, 0]), float(centers[-1, 1]), 4.0), (0.0, 0.0, 1.0), 4.0, 10.0, "sim-I"),
            "sim-kit",
            "sim-S",
        ),
    )
    values = {key: val for key, _, val in _LIMITS + _CAD}
    values["height"] = 5.0
    values["width"] = float(width)
    values["link_height"] = float(link_height)
    values["wall"] = float(wall)
    values["spacing"] = float(spacing)
    values["margin"] = float(margin)
    wax = multi.WaxUp(
        centers=centers,
        inner_samples=centers[::2],
        gingiva=box((-14.0, -8.0, 4.0), (14.0, 8.0, 5.0)),
        opposing=box((-14.0, -8.0, -5.0), (14.0, 8.0, -4.0)),
        neighbours=(),
        confirmed=True,
    )
    return multi.AssessmentRequest(
        "maxilla" if upper else "mandible",
        rows,
        multi.simulation_catalog(),
        np.eye(4),
        volume,
        masks,
        values,
        wax_up=wax,
        bridge_qc_preset_path=bridge_qc_preset_path,
    )


def _make_curved_three_unit_arch_mesh(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    half_w: float,
    half_h: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented V-shaped 3-unit rectangular arch in XY with height along Z."""
    d1 = p1 - p0
    d1 = d1 / np.linalg.norm(d1)
    d2 = p2 - p1
    d2 = d2 / np.linalg.norm(d2)
    n1 = np.array([-d1[1], d1[0], 0.0], dtype=np.float64)
    n2 = np.array([-d2[1], d2[0], 0.0], dtype=np.float64)
    nm = n1 + n2
    nm = nm / np.linalg.norm(nm)
    miter = 1.0 / float(np.dot(nm, n1))
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    rings = [
        (p0, n1 * half_w),
        (p1, nm * (half_w * miter)),
        (p2, n2 * half_w),
    ]
    verts: List[np.ndarray] = []
    for ctr, nv in rings:
        verts.append(ctr - nv - half_h * ez)
        verts.append(ctr + nv - half_h * ez)
        verts.append(ctr + nv + half_h * ez)
        verts.append(ctr - nv + half_h * ez)

    faces: List[Tuple[int, int, int]] = [
        (0, 1, 2),
        (0, 2, 3),
    ]
    for k in range(2):
        b0 = 4 * k
        b1 = 4 * (k + 1)
        for j in range(4):
            jn = (j + 1) % 4
            faces.append((b0 + j, b1 + j, b1 + jn))
            faces.append((b0 + j, b1 + jn, b0 + jn))
    faces.extend([(8, 10, 9), (8, 11, 10)])

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = v_arr[f_arr[:, 0]], v_arr[f_arr[:, 1]], v_arr[f_arr[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
    return v_arr, f_arr


class _FakePreviewNode:
    def __init__(self, name: str) -> None:
        self._name = name
        self._save = True
        self.attrs: Dict[str, str] = {}

    def SetSaveWithScene(self, flag: bool) -> None:
        self._save = bool(flag)

    def GetSaveWithScene(self) -> bool:
        return self._save

    def SetAttribute(self, key: str, value: str) -> None:
        self.attrs[key] = value

    def GetAttribute(self, key: str) -> Optional[str]:
        return self.attrs.get(key)


class _FakeLabel:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:
        self.text = text


class _FakeReport:
    def __init__(self) -> None:
        self.plainText = ""

    def setPlainText(self, text: str) -> None:
        self.plainText = text


class _FakeTimer:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


def _make_publish_panel(result: planner.MultiImplantAssessment, graph: ReviewGraph) -> MultiImplantPanel:
    panel = MultiImplantPanel.__new__(MultiImplantPanel)
    panel.step = SimpleNamespace(collect=lambda: result, future=None, result=result)
    panel.timer = _FakeTimer()
    panel.kit = SimpleNamespace(currentData="simulation")
    panel.catalog = multi.simulation_catalog()
    panel.preview_node = None
    panel.report = _FakeReport()
    panel.status = _FakeLabel()
    panel.session = SimpleNamespace(gate=SimpleNamespace(graph=graph))
    panel._sync = lambda: None
    return panel


# ---------------------------------------------------------------------------
# 1. Preset loader fail-closed & F06 zero-echo
# ---------------------------------------------------------------------------


def test_default_bridge_biomechanics_preset_loads_cleanly():
    limits = multi.load_bridge_biomechanics_preset()
    assert isinstance(limits, planner.BridgeBiomechanicsLimits)
    assert limits.source == "bridge_biomechanics_ivn"
    assert limits.preset_source == "ivn_estimated_no_bsr_formula"
    assert limits.evidence_tier == "ESTIMATED"
    assert limits.review_mode == "draft_ai"
    assert limits.requires_doctor_confirmation is True
    assert limits.min_connector_area_mm2 == 6.0
    assert limits.min_section_modulus_mm3 == 2.5
    assert limits.min_occluso_gingival_height_mm == 2.5
    assert limits.max_pontic_compression_mm == 0.0
    assert limits.n_stations == 21


def test_preset_loader_missing_file_fail_closed_zero_echo(tmp_path: Path):
    secret_path = tmp_path / "patient_NguyenVanA_secret_preset.json"
    with pytest.raises(ValueError) as exc_info:
        multi.load_bridge_biomechanics_preset(secret_path)
    msg = str(exc_info.value)
    assert "NguyenVanA" not in msg
    assert str(tmp_path) not in msg


@pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "-Infinity"])
def test_preset_loader_rejects_non_finite_json_constants_zero_echo(tmp_path: Path, bad_token: str):
    raw_text = multi.DEFAULT_BRIDGE_BIOMECHANICS_PRESET.read_text(encoding="utf-8")
    tampered = raw_text.replace("6.0", bad_token, 1)
    p = tmp_path / "nonfinite_canary_path.json"
    p.write_text(tampered, encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        multi.load_bridge_biomechanics_preset(p)
    msg = str(exc_info.value)
    assert "nonfinite_canary_path" not in msg
    assert bad_token not in msg


@pytest.mark.parametrize(
    "mutator,canary",
    [
        (lambda d: d.update({"requires_doctor_confirmation": False}), "False"),
        (lambda d: d.update({"requires_doctor_confirmation": "SECRET_TRUE_STR"}), "SECRET_TRUE_STR"),
        (lambda d: d.update({"evidence_tier": "APPROVED_SECRET"}), "APPROVED_SECRET"),
        (lambda d: d.update({"review_mode": "approved_secret"}), "approved_secret"),
        (lambda d: d.update({"preset_source": "bad/path/secret"}), "bad/path/secret"),
        (lambda d: d.update({"SECRET_UNKNOWN_KEY_99": 123}), "SECRET_UNKNOWN_KEY_99"),
        (lambda d: d.pop("preset_source"), ""),
        (lambda d: d["parameters"].update({"min_connector_area_mm2": True}), "True"),
        (lambda d: d["parameters"].update({"min_connector_area_mm2": -999.5}), "-999.5"),
        (lambda d: d["parameters"].update({"min_section_modulus_mm3": 0.0}), ""),
        (lambda d: d["parameters"].update({"max_pontic_compression_mm": -0.25}), "-0.25"),
        (lambda d: d["parameters"].update({"n_stations": True}), "True"),
        (lambda d: d["parameters"].update({"n_stations": 21.5}), "21.5"),
        (lambda d: d["parameters"].update({"n_stations": 2048}), "2048"),
        (lambda d: d["parameters"].update({"SECRET_PARAM_KEY": 1.0}), "SECRET_PARAM_KEY"),
        (lambda d: d["parameters"].pop("n_stations"), ""),
    ],
)
def test_preset_loader_validation_and_zero_echo(tmp_path: Path, mutator, canary: str):
    data = _valid_preset_dict()
    mutator(data)
    p = tmp_path / "secret_clinic_dir_file.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        multi.load_bridge_biomechanics_preset(p)
    msg = str(exc_info.value)
    assert "secret_clinic_dir_file" not in msg
    if canary:
        assert canary not in msg


def test_bridge_biomechanics_limits_post_init_validation():
    base = dict(
        source="bridge_biomechanics_ivn",
        preset_source="ivn_estimated_no_bsr_formula",
        min_connector_area_mm2=6.0,
        min_section_modulus_mm3=2.5,
        min_occluso_gingival_height_mm=2.5,
        max_pontic_compression_mm=0.0,
        n_stations=21,
    )
    ok = planner.BridgeBiomechanicsLimits(**base)
    assert ok.evidence_tier == "ESTIMATED"
    assert ok.review_mode == "draft_ai"
    assert ok.requires_doctor_confirmation is True

    bad_cases = [
        {"source": "   "},
        {"preset_source": ""},
        {"min_connector_area_mm2": True},
        {"min_connector_area_mm2": math.nan},
        {"min_connector_area_mm2": 0.0},
        {"min_section_modulus_mm3": math.inf},
        {"min_occluso_gingival_height_mm": -1.0},
        {"max_pontic_compression_mm": -0.01},
        {"n_stations": False},
        {"n_stations": 0},
        {"n_stations": 1025},
        {"n_stations": 21.0},
    ]
    for override in bad_cases:
        with pytest.raises(planner.PlannerError):
            planner.BridgeBiomechanicsLimits(**{**base, **override})


# ---------------------------------------------------------------------------
# 2. Per-link planner wiring: PASS, FAIL, curved 3-unit arch, legacy None
# ---------------------------------------------------------------------------


def test_per_link_bridge_qc_pass_end_to_end():
    req = _bridge_request(
        width=3.4,
        link_height=3.8,
        wall=2.1,
        spacing=0.7,
        margin=1.0,
        upper=False,
    )
    res = req.evaluate(Event())
    assert res.bridge is not None
    assert res.bridge_qc_error is None
    assert res.bridge_qc_preset_source == "ivn_estimated_no_bsr_formula"
    assert res.bridge_qc is not None and len(res.bridge_qc) == 2
    assert [q.bridge_id for q in res.bridge_qc] == ["R41_R42", "R42_R43"]
    assert all(q.overall_status == "PASS" for q in res.bridge_qc)
    assert res.blocked is False

    text = multi.describe(res)
    assert "QC cầu: PASS" in text
    assert "ivn_estimated_no_bsr_formula" in text
    assert "cần bác sĩ xác nhận" in text


def test_curved_three_unit_arch_per_link_catches_oblique_chord_inflation(monkeypatch):
    # Strongly curved V-arch: arms at angle theta = atan(6/7) ~ 40.6 deg to end-to-end chord.
    # 1. Passing curved arch: per-link evaluation returns exact orthogonal area/height & PASS.
    p0 = np.array([-7.0, -3.0, 0.0], dtype=np.float64)
    p1 = np.array([0.0, 3.0, 0.0], dtype=np.float64)
    p2 = np.array([7.0, -3.0, 0.0], dtype=np.float64)
    centers = np.vstack([p0, p1, p2])
    v_pass, f_pass = _make_curved_three_unit_arch_mesh(p0, p1, p2, half_w=1.6, half_h=1.8)

    fake_pass = BridgeResult(
        vertices_lps=v_pass,
        faces=f_pass,
        connectors=(),
        gingival_gap_mm=2.2,
        occlusal_gap_mm=2.2,
        proximal_gaps_mm=(),
        max_margin_gap_mm=0.1,
        min_sampled_wall_mm=1.2,
        n_components=1,
        euler_characteristic=2,
        self_intersections=0,
    )
    monkeypatch.setattr(planner, "build_bridge", lambda *_a, **_kw: fake_pass)

    req = _bridge_request(centers=centers, width=3.2, link_height=3.6, upper=False)
    res_pass = req.evaluate(Event())
    assert res_pass.bridge is fake_pass
    assert res_pass.bridge_qc_error is None
    assert res_pass.bridge_qc is not None and len(res_pass.bridge_qc) == 2
    assert [q.bridge_id for q in res_pass.bridge_qc] == ["R41_R42", "R42_R43"]
    assert all(q.overall_status == "PASS" for q in res_pass.bridge_qc)
    assert all(abs(q.min_area_mm2 - 11.52) < 1e-5 for q in res_pass.bridge_qc)
    assert all(abs(q.min_occluso_gingival_height_mm - 3.6) < 1e-6 for q in res_pass.bridge_qc)
    assert res_pass.blocked is False

    # 2. Single end-to-end chord (p0 -> p2) on the curved arch cuts the oblique end-caps and
    #    distorts min_area_mm2 far away from the true orthogonal 11.52 mm^2 (while per-link
    #    evaluation above matches 11.52 mm^2 to < 1e-5 mm^2).
    limits = multi.load_bridge_biomechanics_preset()
    chord_qc = evaluate_bridge_connector_and_pontic_qc(
        v_pass,
        f_pass,
        span_start_lps=p0,
        span_end_lps=p2,
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        min_connector_area_mm2=limits.min_connector_area_mm2,
        min_section_modulus_mm3=limits.min_section_modulus_mm3,
        min_occluso_gingival_height_mm=limits.min_occluso_gingival_height_mm,
    )
    assert abs(chord_qc.min_area_mm2 - 11.52) > 2.0

    # 3. Undersized curved arch (true orthogonal A = 1.5 * 3.6 = 5.40 mm^2 < 6.0 mm^2):
    #    per-link evaluation measures exact 5.40 mm^2 on both links and blocks the plan.
    v_thin, f_thin = _make_curved_three_unit_arch_mesh(p0, p1, p2, half_w=0.75, half_h=1.8)
    fake_thin = BridgeResult(
        vertices_lps=v_thin,
        faces=f_thin,
        connectors=(),
        gingival_gap_mm=2.2,
        occlusal_gap_mm=2.2,
        proximal_gaps_mm=(),
        max_margin_gap_mm=0.1,
        min_sampled_wall_mm=1.2,
        n_components=1,
        euler_characteristic=2,
        self_intersections=0,
    )
    monkeypatch.setattr(planner, "build_bridge", lambda *_a, **_kw: fake_thin)
    res_thin = req.evaluate(Event())
    assert res_thin.bridge_qc_error is None
    assert res_thin.bridge_qc is not None and len(res_thin.bridge_qc) == 2
    assert all(q.connector_status == "FAIL" for q in res_thin.bridge_qc)
    assert all("connector_area_below_min" in q.violations for q in res_thin.bridge_qc)
    assert all(abs(q.min_area_mm2 - 5.40) < 1e-5 for q in res_thin.bridge_qc)
    assert res_thin.blocked is True


def test_per_link_bridge_qc_undersized_connector_fails_and_blocks():
    # Undersized connector 2.0 x 2.0 mm -> analytic A = pi * 1 * 1 = 3.14 mm^2 < 6.0 mm^2 -> FAIL
    req = _bridge_request(width=2.0, link_height=2.0, upper=False)
    res = req.evaluate(Event())
    assert res.bridge is not None
    assert res.bridge_qc_error is None
    assert res.bridge_qc is not None and len(res.bridge_qc) == 2
    assert all(q.overall_status == "FAIL" for q in res.bridge_qc)
    assert all("connector_area_below_min" in q.violations for q in res.bridge_qc)
    assert res.blocked is True

    text = multi.describe(res)
    assert "BLOCKED" in text
    assert "QC cầu: FAIL" in text
    assert "Vi phạm QC cầu:" in text
    assert "connector_area_below_min" in text


def test_legacy_planner_call_without_bridge_qc_limits_unaffected():
    req = _bridge_request(width=2.0, link_height=2.0, upper=False)
    v = req.values
    limits = planner.MultiImplantLimits(
        "legacy", v["surface"], v["angle"], v["sleeve"], v["canal"], v["sinus"], v["bone"], v["budget"]
    )
    fdis = tuple(r.fdi for r in req.rows)
    teeth = multi.span(req.pathway, fdis)
    sites, review, kit = multi.checked_sites(req.rows, req.catalog, v["correction"])
    design, settings = req.wax_up.prepare(req.frame, teeth, fdis, v)
    out = planner.evaluate_multi_implant_plan(
        sites,
        catalog_review=review,
        kit=kit,
        insertion_pose_lps=req.frame,
        volume=req.volume,
        masks=req.masks,
        limits=limits,
        bridge_design=design,
        collision_settings=settings,
    )
    assert out.bridge is not None
    assert out.bridge_qc is None
    assert out.bridge_qc_preset_source is None
    assert out.bridge_qc_error is None
    assert out.blocked is False

    with pytest.raises(planner.PlannerError):
        planner.evaluate_multi_implant_plan(
            sites,
            catalog_review=review,
            kit=kit,
            insertion_pose_lps=req.frame,
            volume=req.volume,
            masks=req.masks,
            limits=limits,
            bridge_design=design,
            collision_settings=settings,
            bridge_qc_limits="not_limits",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 3. Opus B1 & B2: BridgeError inside QC -> UNKNOWN, preview preserved, no crash
# ---------------------------------------------------------------------------


def test_bridge_error_in_qc_fails_closed_to_unknown_and_preserves_preview(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise BridgeError("INTERNAL_SECRET_DIAGNOSTIC_DO_NOT_ECHO")

    monkeypatch.setattr(planner, "evaluate_bridge_connector_and_pontic_qc", _boom)

    req = _bridge_request(width=3.2, link_height=3.6, upper=False)
    res = req.evaluate(Event())
    assert res.bridge is not None
    assert res.bridge_qc == ()
    assert res.bridge_qc_error == "bridge_qc_uncertifiable"
    assert res.bridge_qc_preset_source == "ivn_estimated_no_bsr_formula"
    assert res.blocked is True

    text = multi.describe(res)
    assert "BLOCKED" in text
    assert "QC cầu: UNKNOWN (không chứng nhận được)" in text
    assert "cần bác sĩ xác nhận" in text
    assert "INTERNAL_SECRET_DIAGNOSTIC_DO_NOT_ECHO" not in text

    # Also verify _publish handles UNKNOWN cleanly without passing () to summary
    graph = ReviewGraph()
    graph.add(Artifact("plan_1", "implant_plan"))
    before = {k: (a.state, a.version) for k, a in graph.a.items()}
    monkeypatch.setattr(
        panel_mod,
        "model_node_from_mesh_lps",
        lambda _v, _f, name="", **_kw: _FakePreviewNode(name),
    )
    panel = _make_publish_panel(res, graph)
    panel._publish()
    assert panel.preview_node is not None
    assert panel.preview_node.GetSaveWithScene() is False
    assert panel.preview_node.GetAttribute("ImplantVN.Blocked") == "True"
    assert panel.preview_node.GetAttribute("ImplantVN.BridgeQCStatus") == "UNKNOWN"
    assert panel.preview_node.GetAttribute("ImplantVN.PresetSource") == "ivn_estimated_no_bsr_formula"
    assert "BLOCKED" in panel.status.text
    assert "QC cầu: UNKNOWN (không chứng nhận được)" in panel.status.text
    assert "QC cầu: UNKNOWN (không chứng nhận được)" in panel.report.plainText
    assert {k: (a.state, a.version) for k, a in graph.a.items()} == before


# ---------------------------------------------------------------------------
# 4. Panel _publish governance, draft MRML attributes & ReviewGraph immutability
# ---------------------------------------------------------------------------


def test_panel_publish_pass_fail_and_tamper_rejection(monkeypatch):
    monkeypatch.setattr(
        panel_mod,
        "model_node_from_mesh_lps",
        lambda _v, _f, name="", **_kw: _FakePreviewNode(name),
    )

    # PASS case
    res_pass = _bridge_request(
        width=3.4,
        link_height=3.8,
        wall=2.1,
        spacing=0.7,
        margin=1.0,
        upper=False,
    ).evaluate(Event())
    assert res_pass.blocked is False and res_pass.bridge_qc is not None
    graph = ReviewGraph()
    graph.add(Artifact("plan_1", "implant_plan"))
    before = {k: (a.state, a.version) for k, a in graph.a.items()}

    panel = _make_publish_panel(res_pass, graph)
    panel._publish()
    assert panel.preview_node is not None
    assert panel.preview_node.GetSaveWithScene() is False
    assert panel.preview_node.GetAttribute("ImplantVN.Status") == "ESTIMATED"
    assert panel.preview_node.GetAttribute("ImplantVN.Blocked") == "False"
    assert panel.preview_node.GetAttribute("ImplantVN.BridgeQCStatus") == "PASS"
    assert panel.preview_node.GetAttribute("ImplantVN.PresetSource") == "ivn_estimated_no_bsr_formula"
    assert "QC cầu: PASS" in panel.status.text
    assert "BLOCKED" not in panel.status.text
    assert {k: (a.state, a.version) for k, a in graph.a.items()} == before

    # FAIL case
    res_fail = _bridge_request(width=2.0, link_height=2.0, upper=False).evaluate(Event())
    assert res_fail.blocked is True
    panel_fail = _make_publish_panel(res_fail, graph)
    panel_fail._publish()
    assert panel_fail.preview_node is not None
    assert panel_fail.preview_node.GetSaveWithScene() is False
    assert panel_fail.preview_node.GetAttribute("ImplantVN.Blocked") == "True"
    assert panel_fail.preview_node.GetAttribute("ImplantVN.BridgeQCStatus") == "FAIL"
    assert "BLOCKED" in panel_fail.status.text and "QC cầu: FAIL" in panel_fail.status.text
    assert {k: (a.state, a.version) for k, a in graph.a.items()} == before

    # Tampered governance metadata on BridgeConnectorBiomechanics -> rejected before creating node
    tampered_item = replace(res_pass.bridge_qc[0])
    object.__setattr__(tampered_item, "review_status", "approved")
    tampered_res = replace(res_pass, bridge_qc=(tampered_item, res_pass.bridge_qc[1]))
    panel_bad = _make_publish_panel(tampered_res, graph)
    with pytest.raises(ValueError):
        panel_bad._publish()
    assert panel_bad.preview_node is None
    assert {k: (a.state, a.version) for k, a in graph.a.items()} == before


# ---------------------------------------------------------------------------
# 5. Opus B3 adversarial dense-mesh tests (>256 planes, many slope kinks)
# ---------------------------------------------------------------------------


def test_b3_dense_mesh_many_slope_kinks_plus_single_waist_fails_accurately():
    # Build >600 interior vertex planes along x in [0, 12] with piecewise monotone
    # stepped-slope jitter (creating >550 slope-change kinks in aux_crit without
    # creating spurious local minima!) plus ONE exact analytical narrow waist at x=6.0.
    n_left = 310
    n_right = 310
    xs_left = np.linspace(0.0, 5.9, n_left, dtype=np.float64)
    xs_right = np.linspace(6.1, 12.0, n_right, dtype=np.float64)
    xs = np.concatenate([xs_left, np.array([6.0], dtype=np.float64), xs_right])

    # Strictly decreasing on left ramp (Alternating steep/shallow steps -> huge slope changes!)
    # Strictly increasing on right ramp -> zero spurious local minima, hundreds of kinks!
    left_hw = np.empty(n_left, dtype=np.float64)
    cur = 2.60
    for k in range(n_left):
        left_hw[k] = cur
        cur -= 0.0025 if (k % 2 == 0) else 0.0002
    right_hw = left_hw[::-1].copy()

    # Exact waist at x = 6.0: half_w = 1.0, half_h = 1.15 -> A_waist = 4 * 1.0 * 1.15 = 4.60 mm^2 < 6.0
    waist_hw = 1.0
    waist_hh = 1.15
    expected_waist_area = 4.0 * waist_hw * waist_hh

    half_ws = np.concatenate([left_hw, np.array([waist_hw]), right_hw])
    half_hs = np.concatenate([
        np.full(n_left, 1.8, dtype=np.float64),
        np.array([waist_hh]),
        np.full(n_right, 1.8, dtype=np.float64),
    ])

    verts, faces = _make_dense_variable_rect_beam(xs, half_ws, half_hs)
    qc = evaluate_bridge_connector_and_pontic_qc(
        verts,
        faces,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=6.0,
        min_section_modulus_mm3=2.5,
        min_occluso_gingival_height_mm=2.5,
        n_stations=21,
        bridge_id="R41_R42",
    )
    assert qc.connector_status == "FAIL"
    assert qc.overall_status == "FAIL"
    assert "connector_area_below_min" in qc.violations
    assert abs(qc.min_area_mm2 - expected_waist_area) <= 1e-6


def test_b3_dense_mesh_many_kinks_passing_certifies_pass_without_budget_crash():
    # Same >600 interior vertex planes with >550 non-minimum slope kinks,
    # but minimum cross-section safely passes all thresholds (A = 4*1.5*1.8 = 10.8 mm^2).
    n_left = 310
    n_right = 310
    xs_left = np.linspace(0.0, 5.9, n_left, dtype=np.float64)
    xs_right = np.linspace(6.1, 12.0, n_right, dtype=np.float64)
    xs = np.concatenate([xs_left, np.array([6.0], dtype=np.float64), xs_right])

    left_hw = np.empty(n_left, dtype=np.float64)
    cur = 2.60
    for k in range(n_left):
        left_hw[k] = cur
        cur -= 0.0025 if (k % 2 == 0) else 0.0002
    right_hw = left_hw[::-1].copy()

    waist_hw = 1.5
    waist_hh = 1.8
    expected_area = 4.0 * waist_hw * waist_hh

    half_ws = np.concatenate([left_hw, np.array([waist_hw]), right_hw])
    half_hs = np.full(len(xs), waist_hh, dtype=np.float64)

    verts, faces = _make_dense_variable_rect_beam(xs, half_ws, half_hs)
    qc = evaluate_bridge_connector_and_pontic_qc(
        verts,
        faces,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=6.0,
        min_section_modulus_mm3=2.5,
        min_occluso_gingival_height_mm=2.5,
        n_stations=21,
        bridge_id="R41_R42",
    )
    assert qc.connector_status == "PASS"
    assert qc.overall_status == "PASS"
    assert abs(qc.min_area_mm2 - expected_area) <= 1e-6

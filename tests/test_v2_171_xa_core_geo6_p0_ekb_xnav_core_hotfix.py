"""Regression tests for V2-171-P0-EKB-XNAV-CORE (XA-CORE-GEO6 P0-4, P0-5 + P1/P2/P3).

100% synthetic attack fixtures; zero real patient data. Compatible with Python 3.9+.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import os
import struct
import sys
import types
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pytest

# Bare-Python sandbox fallback when pydicom is not installed (no-op in .venv / PythonSlicer).
if importlib.util.find_spec("pydicom") is None:  # pragma: no cover
    _pd = types.ModuleType("pydicom")
    _pd_err = types.ModuleType("pydicom.errors")
    _pd_mv = types.ModuleType("pydicom.multival")
    _pd_ds = types.ModuleType("pydicom.dataset")

    class _InvalidDicomError(Exception):
        pass

    class _MultiValue(list):
        pass

    class _Dataset(dict):
        pass

    class _FileMetaDataset(_Dataset):
        pass

    _pd_err.InvalidDicomError = _InvalidDicomError  # type: ignore[attr-defined]
    _pd_mv.MultiValue = _MultiValue  # type: ignore[attr-defined]
    _pd_ds.Dataset = _Dataset  # type: ignore[attr-defined]
    _pd_ds.FileMetaDataset = _FileMetaDataset  # type: ignore[attr-defined]
    _pd.errors = _pd_err  # type: ignore[attr-defined]
    _pd.multival = _pd_mv  # type: ignore[attr-defined]
    _pd.dataset = _pd_ds  # type: ignore[attr-defined]
    sys.modules.setdefault("pydicom", _pd)
    sys.modules.setdefault("pydicom.errors", _pd_err)
    sys.modules.setdefault("pydicom.multival", _pd_mv)
    sys.modules.setdefault("pydicom.dataset", _pd_ds)

from ivn import atomic_io, ios_crop, mesh_decimate, mesh_qc, real_setup, reg_init_triplet, sdf_vtk, seg_runner
from ivn import xnav_case_export as xce
from ivn.decision import Candidate, Constraint, DecisionConfig, DecisionError, ImplantPlan, Objective, decide
from ivn.fdi_assign import (
    FdiAssignConfig,
    FdiAssignError,
    ImplantLabelCandidate,
    ToothInstance,
    assign_fdi_mincost,
    assign_implant_label,
    estimate_missing_teeth,
)
from ivn.geom.dicom_io import Volume
from ivn.ios_close import IOSCloseError
from ivn.knowledge import KnowledgeBase, KnowledgeError, PlanTolerance, plan_deltas
from ivn.knowledge.corrections import angle_deg, changed_fields
from ivn.knowledge.evaluation import correction_magnitude, evaluation_report, planning_time
from ivn.knowledge.store import _hash as _ekb_hash
from ivn.nav_export import NavExportError

REVIEWER = "SYNTHETIC-REVIEWER-1"

HOSTILE_PHI_DICOM_F06_VECTORS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Nguyen Van A", ("Nguyen", "Van A")),
    ("Nguyễn Văn A", ("Nguyễn", "Văn A")),
    ("0901234567", ("0901234567", "901234")),
    ("CCCD_079090012345", ("079090012345", "CCCD")),
    ("patient.secret@clinic.vn", ("patient.secret", "clinic.vn")),
    ("P\u0430tientName", ("P\u0430tientName", "\u0430tient")),
    ("P\u0430tient_Nguyen", ("P\u0430tient_Nguyen", "Nguyen")),
    ("850 HU Misch D2", ("850", "Misch")),
    ("850 H\u00b7U", ("850", "H\u00b7U")),
    ("850 H*U", ("850", "H*U")),
    ("D\u20222", ("D\u20222", "\u20222")),
    ("Độ xám: 850", ("Độ xám", "850")),
    ("00100010", ("00100010",)),
    ("(0010,0010)", ("0010,0010", "0010")),
    ("D O B", ("D O B",)),
    ("BMD_120", ("BMD", "120")),
)


def _assert_zero_echo(exc_info: pytest.ExceptionInfo[BaseException], secrets: Tuple[str, ...]) -> None:
    msg = str(exc_info.value)
    cause_msg = str(exc_info.value.__cause__ or "")
    for sec in secrets:
        assert sec not in msg, f"Raw PHI/F06 token {sec!r} leaked in error: {msg!r}"
        assert sec not in cause_msg, f"Raw PHI/F06 token {sec!r} leaked in __cause__: {cause_msg!r}"


def _make_symlink_or_skip(link: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if os.name == "nt":
            pytest.skip(f"Windows symlink privilege unavailable: {exc}")
        raise


def _sample_decision_bundle() -> Tuple[list[Candidate], DecisionConfig]:
    cfg = DecisionConfig(
        version="SYNTH-V2171",
        approved_by=REVIEWER,
        constraints=(
            Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        ),
        objectives=(
            Objective("cost_mvnd", "min"),
            Objective("invasiveness", "min"),
        ),
    )
    p = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none", None)
    cands = [Candidate("A", p, {"cost_mvnd": 15.0, "invasiveness": 1.0, "clearance_ian_mm": 3.0, "in_catalog": True})]
    return cands, cfg


def _icosphere_closed(radius: float = 10.0, subdiv: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int64,
    )
    for _ in range(subdiv):
        edge_mid: dict[Tuple[int, int], int] = {}
        v_list = verts.tolist()
        new_faces = []
        for a, b, c in faces.tolist():
            mids = []
            for u, w in ((a, b), (b, c), (c, a)):
                key = (min(u, w), max(u, w))
                idx = edge_mid.get(key)
                if idx is None:
                    pm = 0.5 * ( np.asarray(v_list[u]) + np.asarray(v_list[w]) )
                    pm = pm / float(np.linalg.norm(pm))
                    idx = len(v_list)
                    v_list.append(pm.tolist())
                    edge_mid[key] = idx
                mids.append(idx)
            ab, bc, ca = mids
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)
    # Perturb radius deterministically so triangles are non-coplanar with varied quadric costs
    r_mod = radius * (1.0 + 0.08 * verts[:, 0] * verts[:, 1] + 0.05 * verts[:, 2])
    verts = verts * r_mod[:, None]
    vol6 = float(np.sum(np.einsum("ij,ij->i", verts[faces[:, 0]], np.cross(verts[faces[:, 1]], verts[faces[:, 2]]))))
    if vol6 < 0.0:
        faces = faces[:, ::-1].copy()
    return verts, faces


# =============================================================================
# 1. P0-4 + P2-1 + P3-1: EKB store.py / evaluation.py / corrections.py
# =============================================================================


@pytest.mark.parametrize(("attack", "secrets"), HOSTILE_PHI_DICOM_F06_VECTORS)
def test_p0_4_ekb_blocks_phi_dicom_f06_in_keys_and_nested_values_zero_echo(
    tmp_path: Path, attack: str, secrets: Tuple[str, ...]
) -> None:
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)

    # 1) case_ref value
    with pytest.raises(KnowledgeError) as exc1:
        kb.record_proposal(case_ref=attack, site_fdi=46, candidates=cands, result=res, config=cfg)
    _assert_zero_echo(exc1, secrets)

    rid = kb.record_proposal(case_ref="SYN-CLEAN-01", site_fdi=46, candidates=cands, result=res, config=cfg)
    moved = ImplantPlan("standard", 4.0, 10.0, (0.5, 0.0, 0.0), (0.0, 0.0, -1.0), "none", None)

    # 2) Nested review reason text value
    with pytest.raises(KnowledgeError) as exc2:
        kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="edited",
            base_candidate_id="A",
            approved_plan=moved,
            reasons={
                "platform_shift_mm": {"code": "soft_tissue", "text": attack},
                "apex_shift_mm": {"code": "soft_tissue", "text": "dời trục phục hình"},
            },
        )
    _assert_zero_echo(exc2, secrets)

    # 3) Review reason dict key
    with pytest.raises(KnowledgeError) as exc3:
        kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="edited",
            base_candidate_id="A",
            approved_plan=moved,
            reasons={
                attack: {"code": "soft_tissue", "text": "ghi chú sạch"},
                "platform_shift_mm": {"code": "soft_tissue", "text": "ghi chú sạch"},
                "apex_shift_mm": {"code": "soft_tissue", "text": "ghi chú sạch"},
            },
        )
    _assert_zero_echo(exc3, secrets)

    # Valid review including allowlisted REASON_CODES "patient_preference"
    kb.record_review(
        rid,
        reviewer=REVIEWER,
        verdict="edited",
        base_candidate_id="A",
        approved_plan=moved,
        reasons={
            "platform_shift_mm": {"code": "patient_preference", "text": "điều chỉnh theo khoảng phục hình"},
            "apex_shift_mm": {"code": "soft_tissue", "text": "tăng mô mềm mặt ngoài"},
        },
    )

    # 4) Nested followup outcome key & deeply nested string value
    for bad_outcome in (
        {attack: "clean_val"},
        {"nested": [{"deep_list": [attack]}]},
    ):
        with pytest.raises(KnowledgeError) as exc4:
            kb.record_followup(rid, by=REVIEWER, date="2026-12-17", outcome=bad_outcome)
        _assert_zero_echo(exc4, secrets)

    # 5) Rehashed on-disk ekb.jsonl tampering with nested PHI value or key must fail verify() with 0 echo
    orig_lines = kb.path.read_text(encoding="utf-8").splitlines()
    ev_last = json.loads(orig_lines[-1])
    ev_tampered = {
        "schema": 1,
        "seq": len(orig_lines) + 1,
        "type": "followup",
        "record_id": rid,
        "t": "2026-12-17T02:00:00+00:00",
        "data": {"by": REVIEWER, "date": "2026-12-18", "outcome": {"nested": [attack]}},
        "prev": ev_last["hash"],
    }
    ev_tampered["hash"] = _ekb_hash(ev_tampered)
    tampered_path = tmp_path / "tampered_ekb.jsonl"
    tampered_path.write_text(
        "\n".join(orig_lines + [json.dumps(ev_tampered, sort_keys=True, ensure_ascii=False, separators=(",", ":"))])
        + "\n",
        encoding="utf-8",
    )
    kb_tampered = KnowledgeBase(tampered_path)
    with pytest.raises(KnowledgeError) as exc5:
        kb_tampered.verify()
    _assert_zero_echo(exc5, secrets)


def test_p0_4_p2_1_p3_1_ekb_symlinks_dup_keys_nan_bool_minutes_and_overflow(tmp_path: Path) -> None:
    real_file = tmp_path / "real_target.jsonl"
    real_file.write_text("", encoding="utf-8")
    sym_file = tmp_path / "sym_ekb.jsonl"
    _make_symlink_or_skip(sym_file, real_file)

    with pytest.raises(KnowledgeError):
        KnowledgeBase(sym_file)

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    _make_symlink_or_skip(sym_dir, real_dir, target_is_directory=True)
    with pytest.raises(KnowledgeError):
        KnowledgeBase(sym_dir / "ekb.jsonl")

    # TOCTOU: replace clean kb path with symlink after init -> verify/record_proposal must reject!
    p = tmp_path / "live_ekb.jsonl"
    kb = KnowledgeBase(p)
    cands, cfg = _sample_decision_bundle()
    kb.record_proposal(case_ref="SYN-01", site_fdi=46, candidates=cands, result=decide(cands, cfg), config=cfg)
    p.unlink()
    _make_symlink_or_skip(p, real_file)
    with pytest.raises(KnowledgeError):
        kb.verify()
    with pytest.raises(KnowledgeError):
        kb.record_proposal(case_ref="SYN-02", site_fdi=46, candidates=cands, result=decide(cands, cfg), config=cfg)

    # Duplicate JSON keys, NaN, Infinity, -Infinity, and 10**400 in JSONL rejected with 0 echo
    for bad_line in (
        '{"PatientName":"NguyenVanA","PatientName":"Clean","schema":1}\n',
        '{"schema":1,"x":NaN}\n',
        '{"schema":1,"x":Infinity}\n',
        '{"schema":1,"x":-Infinity}\n',
        '{"schema":1,"x":' + ("9" * 401) + "}\n",
    ):
        bad_p = tmp_path / "bad_json.jsonl"
        bad_p.write_text(bad_line, encoding="utf-8")
        with pytest.raises(KnowledgeError) as exc_bad:
            KnowledgeBase(bad_p).verify()
        assert "NguyenVanA" not in str(exc_bad.value)
        assert "PatientName" not in str(exc_bad.value)

    # P2-1: evaluation.py rejects bool / NaN / Inf / <=0 / 10**400 in planning_minutes & baseline_minutes
    for bad_min in (True, False, np.bool_(True), float("nan"), float("inf"), 0.0, -5.0, 10**400):
        rec_pm = [{"proposal": {"x": 1}, "review": {"planning_minutes": bad_min, "baseline_minutes": 30.0}}]
        rec_bm = [{"proposal": {"x": 1}, "review": {"planning_minutes": 10.0, "baseline_minutes": bad_min}}]
        with pytest.raises(KnowledgeError):
            planning_time(rec_pm)
        with pytest.raises(KnowledgeError):
            planning_time(rec_bm)

    for bad_delta in (True, float("nan"), float("inf"), 10**400):
        rec_cm = [
            {
                "proposal": {"x": 1},
                "review": {
                    "deltas": {
                        "platform_shift_mm": bad_delta,
                        "apex_shift_mm": 0.0,
                        "axis_angle_deg": 0.0,
                        "diameter_mm": 0.0,
                        "length_mm": 0.0,
                    }
                },
            }
        ]
        with pytest.raises(KnowledgeError):
            correction_magnitude(rec_cm)

    # P3-1: corrections.py catches 10**400 cleanly without raw OverflowError
    with pytest.raises(DecisionError):
        PlanTolerance(10**400, 1.0, 0.0, 0.0, approved_by=REVIEWER)
    with pytest.raises(ValueError):
        angle_deg((10**400, 0.0, 0.0), (0.0, 0.0, -1.0))
    with pytest.raises(ValueError):
        changed_fields({"platform_shift_mm": 10**400})
    with pytest.raises(ValueError):
        changed_fields({"platform_shift_mm": float("nan")})


# =============================================================================
# 2. P0-5 + P1-2 + P2-4: xnav_case_export.py & mesh_qc.py
# =============================================================================


@pytest.mark.parametrize(("attack", "secrets"), HOSTILE_PHI_DICOM_F06_VECTORS)
def test_p0_5_p1_2_xnav_and_mesh_qc_canonical_phi_f06_guard_zero_echo(
    tmp_path: Path, attack: str, secrets: Tuple[str, ...]
) -> None:
    vol = np.ones((4, 4, 4), dtype=np.int16)

    # 1) export_xnav_research rejects PHI/DICOM/F06 in case_id, implant_id, catalog_ref without writing files
    for idx, kw_override in enumerate(
        (
            {"case_id": attack},
            {"implant_id": attack},
            {"catalog_ref": attack},
        )
    ):
        out_dir = tmp_path / f"xnav_reject_{idx}"
        base_kw: dict[str, Any] = dict(
            case_id="SYN-CASE-01",
            site_fdi=46,
            volume=vol,
            implant_id="IMP-46",
            platform_lps=(1.0, 2.0, 3.0),
            axis_lps=(0.0, 0.0, -1.0),
            diameter_mm=4.0,
            length_mm=10.0,
            catalog_ref="CAT-4010",
        )
        base_kw.update(kw_override)
        with pytest.raises(NavExportError) as exc_exp:
            xce.export_xnav_research(out_dir, **base_kw)
        _assert_zero_echo(exc_exp, secrets)
        assert not out_dir.exists()

    # 2) verify_xnav_research_package rejects tampered PHI/DICOM/F06 on disk with 0 echo
    clean_dir = tmp_path / "xnav_clean"
    files = xce.export_xnav_research(
        clean_dir,
        case_id="SYN-CASE-01",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
        catalog_ref="CAT-4010",
    )
    pkg_rep = xce.verify_xnav_research_package(clean_dir)
    assert pkg_rep["navident_checked"] is True and xce.XNAV_JSON_NAME in pkg_rep["tar_members"]

    xnav_obj = json.loads(files[xce.XNAV_JSON_NAME].read_text(encoding="utf-8"))
    xnav_obj["extra_audit"] = {"nested": [attack]}
    files[xce.XNAV_JSON_NAME].write_text(json.dumps(xnav_obj, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(NavExportError) as exc_pkg:
        xce.verify_xnav_research_package(clean_dir)
    _assert_zero_echo(exc_pkg, secrets)

    # 3) verify_xnav_case_export_integrity rejects attack in both key and value with 0 echo
    valid_payload = {
        "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "approval": "not_approved",
        "implants": [
            {
                "id": "IMP-46",
                "fdi": 46,
                "length_mm": 10.0,
                "diameter_mm": 4.0,
                "matrix_4x4": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            }
        ],
    }
    for injected in (
        {**valid_payload, "meta": {"v": attack}},
        {**valid_payload, "meta": {attack: "ok"}},
    ):
        with pytest.raises(NavExportError) as exc_qc:
            xce.verify_xnav_case_export_integrity(
                injected,
                min_implant_length_mm=6.0,
                max_implant_length_mm=18.0,
                min_implant_diameter_mm=3.0,
                max_implant_diameter_mm=6.0,
            )
        _assert_zero_echo(exc_qc, secrets)

    # 4) P1-2: evaluate_guide_printability_mesh_qc(part_id=...) rejects attack with 0 echo
    vb, fb = _icosphere_closed(8.0, 1)
    with pytest.raises(mesh_qc.MeshError) as exc_pqc:
        mesh_qc.evaluate_guide_printability_mesh_qc(
            vb,
            fb,
            min_edge_length_mm=0.5,
            max_aspect_ratio=10.0,
            min_wall_volume_mm3=10.0,
            part_id=attack,
        )
    _assert_zero_echo(exc_pqc, secrets)


def test_p0_5_p2_4_xnav_symlink_protection_and_1e60_matrix_fail_closed(tmp_path: Path) -> None:
    vol = np.ones((4, 4, 4), dtype=np.int16)
    victim = tmp_path / "victim_secret.txt"
    victim.write_bytes(b"DO_NOT_OVERWRITE")

    # Symlink destination directory rejected
    real_sub = tmp_path / "real_sub"
    real_sub.mkdir()
    sym_dir = tmp_path / "sym_out"
    _make_symlink_or_skip(sym_dir, real_sub, target_is_directory=True)
    with pytest.raises(NavExportError):
        xce.export_xnav_research(
            sym_dir,
            case_id="SYN-01",
            site_fdi=46,
            volume=vol,
            implant_id="IMP-46",
            platform_lps=(0.0, 0.0, 0.0),
            axis_lps=(0.0, 0.0, -1.0),
            diameter_mm=4.0,
            length_mm=10.0,
        )

    # Symlink target file inside real directory rejected without touching victim
    out_dir = tmp_path / "real_export"
    out_dir.mkdir()
    _make_symlink_or_skip(out_dir / xce.XNAV_JSON_NAME, victim)
    with pytest.raises(NavExportError):
        xce.export_xnav_research(
            out_dir,
            case_id="SYN-01",
            site_fdi=46,
            volume=vol,
            implant_id="IMP-46",
            platform_lps=(0.0, 0.0, 0.0),
            axis_lps=(0.0, 0.0, -1.0),
            diameter_mm=4.0,
            length_mm=10.0,
        )
    assert victim.read_bytes() == b"DO_NOT_OVERWRITE"

    # P2-4: Finite 1e60 (and 1e95) matrix entries must fail closed (status="FAIL") without crashing validate()
    for scale in (1.0e60, -1.0e60, 1.0e95):
        for mat in (
            [[scale, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            [[scale, 0.0, 0.0, 0.0], [0.0, scale, 0.0, 0.0], [0.0, 0.0, scale, 0.0], [0.0, 0.0, 0.0, 1.0]],
        ):
            payload = {
                "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
                "approval": "not_approved",
                "implants": [
                    {
                        "id": "IMP-46",
                        "fdi": 46,
                        "length_mm": 10.0,
                        "diameter_mm": 4.0,
                        "matrix_4x4": mat,
                    }
                ],
            }
            qc = xce.verify_xnav_case_export_integrity(
                payload,
                min_implant_length_mm=6.0,
                max_implant_length_mm=18.0,
                min_implant_diameter_mm=3.0,
                max_implant_diameter_mm=6.0,
            )
            qc.validate()
            assert qc.status == "FAIL"
            assert qc.passed is False
            assert qc.frames_passed is False
            assert "transform_orthogonality_error_exceeds_tolerance" in qc.failure_reasons


# =============================================================================
# 3. P1-3: seg_runner.py NIfTI float32 overflow, cache NaN/Inf, symlinks, 10**400
# =============================================================================


def test_p1_3_seg_runner_nifti_f32_overflow_cache_nan_symlink_and_config_overflow(tmp_path: Path) -> None:
    cache_dir = tmp_path / "seg_cache"
    for bad_num in (10**400, -10**400):
        with pytest.raises(seg_runner.SegmentationError):
            seg_runner.SegRunnerConfig(
                device="cpu",
                backend="nnunet_cli",
                cache_dir=cache_dir,
                model_version="SYNTH-M1",
                timeout_seconds=bad_num,  # type: ignore[arg-type]
            )
        with pytest.raises(seg_runner.SegmentationError):
            seg_runner.SegRunnerConfig(
                device="cpu",
                backend="nnunet_cli",
                cache_dir=cache_dir,
                model_version="SYNTH-M1",
                step_size=bad_num,  # type: ignore[arg-type]
            )

    # Symlink cache_dir rejected at SegRunnerConfig construction
    real_c = tmp_path / "real_c"
    real_c.mkdir()
    sym_c = tmp_path / "sym_c"
    _make_symlink_or_skip(sym_c, real_c, target_is_directory=True)
    with pytest.raises(seg_runner.SegmentationError):
        seg_runner.SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=sym_c, model_version="SYNTH-M1")

    # _write_nifti1_gz rejects float64 > 3.4e38 without writing silent <f4 Inf
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    data_over = np.zeros((3, 4, 5), dtype=np.float64)
    data_over[1, 2, 3] = 4.0e38
    vol_over = Volume(data=data_over, affine=aff, spacing=(0.5, 0.5, 0.5), series_uid="1.2.826.0.1.3680043.10.1")
    nii_over = tmp_path / "overflow.nii.gz"
    with pytest.raises(seg_runner.SegmentationError):
        seg_runner._write_nifti1_gz(vol_over, nii_over)
    assert not nii_over.exists()

    # Valid float64 within float32 range writes finite <f4 voxels
    data_ok = np.full((2, 3, 4), 250.0, dtype=np.float64)
    vol_ok = Volume(data=data_ok, affine=aff, spacing=(0.5, 0.5, 0.5), series_uid="1.2.826.0.1.3680043.10.2")
    nii_ok = tmp_path / "valid.nii.gz"
    seg_runner._write_nifti1_gz(vol_ok, nii_ok)
    with gzip.open(nii_ok, "rb") as gz:
        blob = gz.read()
    vox = np.frombuffer(blob[352:], dtype=np.dtype("<f4"))
    assert bool(np.all(np.isfinite(vox))) and float(vox[0]) == pytest.approx(250.0)

    # _write_cache_atomic rejects NaN/Inf in metadata (allow_nan=False) & symlink cache targets
    raw_lbl = np.ones((2, 3, 4), dtype=np.uint8)
    sha = seg_runner.compute_volume_hash(vol_ok, model_version="SYNTH-M1")
    with pytest.raises(seg_runner.SegmentationError):
        seg_runner._write_cache_atomic(cache_dir, sha, raw_lbl, aff, {"bad_metric": float("nan")})

    # Write clean cache, then inject NaN / Infinity into .meta.json -> _load_from_cache must reject!
    cfg = seg_runner.SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=cache_dir, model_version="SYNTH-M1")
    res = seg_runner.run_segmentation(vol_ok, cfg, runner_fn=lambda _v, _d, _c: raw_lbl)
    assert res.from_cache is False
    meta_path = cache_dir / f"{sha}.meta.json"
    clean_meta_text = meta_path.read_text(encoding="utf-8")
    for bad_const in ("NaN", "Infinity", "-Infinity"):
        meta_path.write_text(clean_meta_text.rstrip().rstrip("}") + f', "poison": {bad_const}}}\n', encoding="utf-8")
        with pytest.raises(seg_runner.SegmentationError):
            seg_runner._load_from_cache(vol_ok, cfg, sha, "cpu", 0.0)

    # Symlinked .meta.json target rejected in both _load_from_cache and _write_cache_atomic
    victim = tmp_path / "victim_meta.json"
    victim.write_text(clean_meta_text, encoding="utf-8")
    meta_path.unlink()
    _make_symlink_or_skip(meta_path, victim)
    with pytest.raises(seg_runner.SegmentationError):
        seg_runner._load_from_cache(vol_ok, cfg, sha, "cpu", 0.0)
    with pytest.raises(seg_runner.SegmentationError):
        seg_runner._write_cache_atomic(cache_dir, sha, raw_lbl, aff, {"schema_version": "seg_runner.v1"})


# =============================================================================
# 4. P1-5 & P1-6: mesh_decimate.py (T=1e6 recenter) & mesh_qc.py (3-sheet weld)
# =============================================================================


def test_p1_5_mesh_decimate_recentered_quadrics_invariant_at_1e6_and_bool_overflow() -> None:
    v0, f0 = _icosphere_closed(12.0, 3)
    shift = np.array([1.0e6, -1.0e6, 5.0e5], dtype=np.float64)
    vt = v0 + shift

    r0 = mesh_decimate.decimate_quadric(v0, f0, keep_fraction=0.5, max_error_mm=2.0)
    rt = mesh_decimate.decimate_quadric(vt, f0, keep_fraction=0.5, max_error_mm=2.0)

    assert rt.n_collapses > 0
    assert rt.faces_after == r0.faces_after
    assert rt.n_collapses == r0.n_collapses
    assert rt.max_collapse_error_mm == pytest.approx(r0.max_collapse_error_mm, abs=1e-8)
    assert rt.volume_mm3 == pytest.approx(r0.volume_mm3, rel=1e-9)
    assert float(np.max(np.abs((rt.vertices - shift) - r0.vertices))) <= 1e-7

    # Reject bool vertices/faces and 10**400
    with pytest.raises(mesh_decimate.MeshDecimateError):
        mesh_decimate.decimate_quadric(np.ones_like(v0, dtype=bool), f0, keep_fraction=0.5, max_error_mm=0.5)
    v_mixed_bool = v0.tolist()
    v_mixed_bool[0][0] = True  # type: ignore[call-overload]
    with pytest.raises(mesh_decimate.MeshDecimateError):
        mesh_decimate.decimate_quadric(v_mixed_bool, f0, keep_fraction=0.5, max_error_mm=0.5)
    with pytest.raises(mesh_decimate.MeshDecimateError):
        mesh_decimate.decimate_quadric(v0, f0, keep_fraction=10**400, max_error_mm=0.5)
    with pytest.raises(mesh_decimate.MeshDecimateError):
        mesh_decimate.decimate_quadric(v0, f0, keep_fraction=0.5, max_error_mm=10**400)


def test_p1_6_mesh_qc_bool_rejection_and_unwelded_3_sheet_tjunction_stl_soup() -> None:
    # Unwelded 3-sheet T-junction STL triangle soup: 3 sheets sharing edge (0,0,0)-(20,0,0) with duplicated vertices
    for offset in (0.0, 5000.0):
        scale = max(1.0, offset + 20.0)
        eps = 0.5e-9 * scale  # strictly <= 1e-9 * max(1, scale)
        v_soup = (
            np.array(
                [
                    # Sheet 1
                    [0.0, 0.0, 0.0],
                    [20.0, 0.0, 0.0],
                    [10.0, 15.0, 0.0],
                    # Sheet 2 (near-coincident within <= 1e-9 * max(1, scale))
                    [eps, 0.0, 0.0],
                    [20.0 - eps, 0.0, 0.0],
                    [10.0, -15.0, 0.0],
                    # Sheet 3 (perpendicular T-fin)
                    [0.0, eps, 0.0],
                    [20.0, -eps, 0.0],
                    [10.0, 0.0, 15.0],
                ],
                dtype=np.float64,
            )
            + offset
        )
        f_soup = np.array([[0, 1, 2], [4, 3, 5], [6, 7, 8]], dtype=np.int64)
        rep = mesh_qc.check_mesh(v_soup, f_soup)
        assert rep["n_vertices"] == 9
        assert rep["non_manifold_edges"] == 1
        assert rep["ok"] is False

    # Reject bool bounds/tolerances, 10**400, and mixed-bool vertex/face lists
    v_clean = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 30.0, 0.0]], dtype=np.float64)
    f_clean = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(mesh_qc.MeshError):
        mesh_qc.check_units(v_clean, min_extent_mm=True)  # type: ignore[arg-type]
    with pytest.raises(mesh_qc.MeshError):
        mesh_qc.check_units(v_clean, max_extent_mm=True)  # type: ignore[arg-type]
    with pytest.raises(mesh_qc.MeshError):
        mesh_qc.check_units(v_clean, max_extent_mm=10**400)
    with pytest.raises(mesh_qc.MeshError):
        mesh_qc.check_mesh(v_clean, f_clean, area_tol_mm2=False)  # type: ignore[arg-type]
    with pytest.raises(mesh_qc.MeshError):
        mesh_qc.check_mesh(v_clean, f_clean, area_tol_mm2=10**400)
    with pytest.raises(mesh_qc.MeshError):
        mesh_qc.check_units([[0.0, 0.0, 0.0], [True, 30.0, 0.0]])  # type: ignore[arg-type]
    with pytest.raises(mesh_qc.MeshError):
        mesh_qc.check_mesh([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, True, 0.0]], f_clean)  # type: ignore[arg-type]
    with pytest.raises(mesh_qc.MeshError):
        mesh_qc.check_mesh(v_clean, [[0, 1, True]])  # type: ignore[arg-type]


# =============================================================================
# 5. P1-7: reg_init_triplet.py bool clouds, zero normals, bool sign, 1e200/10**400
# =============================================================================


def test_p1_7_triplet_init_rejects_bool_zero_normals_and_overflow() -> None:
    pts, _ = _icosphere_closed(15.0, 1)
    nrm = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    base_kw: dict[str, Any] = dict(
        edge_tol_mm=0.5,
        inlier_tol_mm=0.5,
        min_edge_mm=3.0,
        max_edge_mm=35.0,
        min_inlier_fraction=0.5,
        ambiguity_score_ratio=0.9,
        distinct_angle_deg=10.0,
        distinct_shift_mm=2.0,
        mirror_score_ratio=0.9,
        n_keypoints=12,
        match_tol_mm=1.0,
    )

    # Bool clouds & mixed-bool lists
    with pytest.raises(reg_init_triplet.TripletInitError):
        reg_init_triplet.triplet_initial_pose(np.ones((12, 3), dtype=bool), nrm, pts, nrm, **base_kw)
    pts_mixed = pts.tolist()
    pts_mixed[0][1] = True  # type: ignore[call-overload]
    with pytest.raises(reg_init_triplet.TripletInitError):
        reg_init_triplet.triplet_initial_pose(pts_mixed, nrm, pts, nrm, **base_kw)  # type: ignore[arg-type]

    # Zero normals (0, 0, 0)
    bad_nrm = nrm.copy()
    bad_nrm[2] = [0.0, 0.0, 0.0]
    with pytest.raises(reg_init_triplet.TripletInitError):
        reg_init_triplet.triplet_initial_pose(pts, bad_nrm, pts, nrm, **base_kw)
    with pytest.raises(reg_init_triplet.TripletInitError):
        reg_init_triplet.triplet_initial_pose(pts, nrm, pts, bad_nrm, **base_kw)

    # Bool normals_sign (True == 1.0, False == 0.0 in Python!) & bool seed
    for bad_sign in (True, False, np.bool_(True)):
        with pytest.raises(reg_init_triplet.TripletInitError):
            reg_init_triplet.triplet_initial_pose(pts, nrm, pts, nrm, normals_sign=bad_sign, **base_kw)  # type: ignore[arg-type]
    with pytest.raises(reg_init_triplet.TripletInitError):
        reg_init_triplet.triplet_initial_pose(pts, nrm, pts, nrm, seed=True, **base_kw)  # type: ignore[arg-type]

    # match_tol_mm = 1e200 (** 2 overflow) & 10**400
    for bad_tol in (1.0e200, 10**400):
        kw_bad = dict(base_kw, match_tol_mm=bad_tol)
        with pytest.raises(reg_init_triplet.TripletInitError):
            reg_init_triplet.triplet_initial_pose(pts, nrm, pts, nrm, **kw_bad)


# =============================================================================
# 6. P1-8: real_setup.py inverted sinus thresholds, PHI/F06, ISO fractional/naive
# =============================================================================


def _make_unlock_fixture(approved_at: str = "2026-01-01T10:00:00.12345Z") -> dict[str, Any]:
    tpl = real_setup.read_json(real_setup.TEMPLATE)
    overrides = {
        "registration.min_icp_fitness": 0.5,
        "registration.min_landmark_pairs": 3,
        "registration.min_landmark_spread_ratio": 0.2,
        "registration.max_scale_deviation": 0.05,
        "registration.min_reference_teeth": 2,
        "sinus.air_threshold": -400.0,
        "sinus.bone_threshold": 300.0,
        "decision.bone_containment_ratio_min": 0.9,
    }
    rows = []
    for spec in tpl["thresholds"]:
        k = spec["key"]
        rows.append(
            {
                "key": k,
                "unit": spec["unit"],
                "defined_at": spec.get("defined_at"),
                "proposed": spec.get("proposed"),
                "approved_value": overrides.get(k, 1.5),
                "approved_at": approved_at,
                "approved_by": "BAC-SI-TAI-MAY",
            }
        )
    return {"preset_source": real_setup.APPROVED_SOURCE, "thresholds": rows}


def test_p1_8_real_setup_sinus_inversion_iso_timestamps_and_phi_f06_guard() -> None:
    # Fractional 5-digit ISO-8601 UTC timestamp ("2026-01-01T10:00:00.12345Z") accepted consistently
    for valid_ts in (
        "2026-01-01",
        "2026-01-01T10:00:00Z",
        "2026-01-01T10:00:00.1Z",
        "2026-01-01T10:00:00.12345Z",
        "2026-01-01T10:00:00.123456789+07:00",
    ):
        u_ok = _make_unlock_fixture(approved_at=valid_ts)
        assert real_setup.validate_unlock(u_ok) is u_ok

    # Naive timestamps (no timezone) & invalid calendar dates rejected
    for naive_or_bad_ts in (
        "2026-01-01T10:00:00",
        "2026-01-01 10:00:00",
        "2026-01-01T10:00:00.12345",
        "2026-01-01T10:00",
        "2026-02-29T10:00:00Z",
        "2026-01-01T25:00:00Z",
        "2026-01-01T10:00:00+25:00",
    ):
        u_bad_ts = _make_unlock_fixture(approved_at=naive_or_bad_ts)
        with pytest.raises(real_setup.SetupError):
            real_setup.validate_unlock(u_bad_ts)

    # Inverted sinus thresholds (air_threshold > bone_threshold) & equal thresholds rejected
    for air_v, bone_v in ((400.0, -200.0), (100.0, 100.0)):
        u_inv = _make_unlock_fixture()
        for r in u_inv["thresholds"]:
            if r["key"] == "sinus.air_threshold":
                r["approved_value"] = air_v
            elif r["key"] == "sinus.bone_threshold":
                r["approved_value"] = bone_v
        with pytest.raises(real_setup.SetupError):
            real_setup.validate_unlock(u_inv)

    # Raw PHI / DICOM / F06 in validate_unlock rejected with 0 echo
    for attack, secrets in HOSTILE_PHI_DICOM_F06_VECTORS:
        u_phi_val = _make_unlock_fixture()
        u_phi_val["clinic_note"] = attack
        with pytest.raises(real_setup.SetupError) as exc_v:
            real_setup.validate_unlock(u_phi_val)
        _assert_zero_echo(exc_v, secrets)

        u_phi_key = _make_unlock_fixture()
        u_phi_key[attack] = "clean"
        with pytest.raises(real_setup.SetupError) as exc_k:
            real_setup.validate_unlock(u_phi_key)
        _assert_zero_echo(exc_k, secrets)


# =============================================================================
# 7. P1-9: ios_crop.py bool, depth_step_mm <= 0 infinite-loop guard, JSON NaN/dup
# =============================================================================


def test_p1_9_ios_crop_bool_zero_step_infinite_loop_and_strict_json(tmp_path: Path) -> None:
    # Reject depth_step_mm <= 0 / bool / NaN / Inf / 10**400 / tiny step in CropPreset & depth_sweep
    for bad_step in (0.0, -0.5, True, False, float("nan"), float("inf"), 10**400, 1e-50):
        with pytest.raises(IOSCloseError):
            ios_crop.CropPreset(
                preset_source="ivn_default",
                requires_doctor_confirmation=True,
                status="ESTIMATED",
                depth_mm=10.0,
                height_window_buffer_mm=4.0,
                lateral_buffer_mm=None,
                path="test.json",
                depth_min_mm=8.0,
                depth_max_mm=12.0,
                depth_step_mm=bad_step,  # type: ignore[arg-type]
            )

    # Even if a frozen CropPreset is bypassed via object.__setattr__, depth_sweep must fail closed immediately
    pr_clean = ios_crop.CropPreset("ivn_default", True, "ESTIMATED", 10.0, 4.0, None, "test.json", 8.0, 12.0, 1.0)
    assert ios_crop.depth_sweep(pr_clean) == [10.0, 9.0, 11.0, 8.0, 12.0]
    object.__setattr__(pr_clean, "depth_step_mm", 0.0)
    with pytest.raises(IOSCloseError):
        ios_crop.depth_sweep(pr_clean)
    object.__setattr__(pr_clean, "depth_step_mm", -1.0)
    with pytest.raises(IOSCloseError):
        ios_crop.depth_sweep(pr_clean)

    # load_crop_preset rejects NaN, Infinity, duplicate keys, and bool in depth_sweep_mm
    for idx, raw_json in enumerate(
        (
            '{"preset_source":"ivn","requires_doctor_confirmation":true,"depth_mm":NaN,"height_window_buffer_mm":4.0}',
            '{"preset_source":"ivn","requires_doctor_confirmation":true,"depth_mm":Infinity,"height_window_buffer_mm":4.0}',
            '{"preset_source":"ivn","preset_source":"dup","requires_doctor_confirmation":true,"depth_mm":10.0,"height_window_buffer_mm":4.0}',
            '{"preset_source":"ivn","requires_doctor_confirmation":true,"depth_mm":10.0,"height_window_buffer_mm":4.0,"depth_sweep_mm":{"min":true,"max":12.0,"step":1.0}}',
            '{"preset_source":"ivn","requires_doctor_confirmation":true,"depth_mm":10.0,"height_window_buffer_mm":4.0,"depth_sweep_mm":{"min":8.0,"max":12.0,"step":0.0}}',
        )
    ):
        p = tmp_path / f"bad_crop_{idx}.json"
        p.write_text(raw_json, encoding="utf-8")
        with pytest.raises(IOSCloseError):
            ios_crop.load_crop_preset(p)

    # derive_crop_roi rejects bool vectors / mixed-bool point lists / 10**400
    pts_ok = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    with pytest.raises(IOSCloseError):
        ios_crop.derive_crop_roi([False, False, True], pts_ok)  # type: ignore[list-item]
    with pytest.raises(IOSCloseError):
        ios_crop.derive_crop_roi([0.0, 0.0, -1.0], [[0.0, True, 0.0]])
    with pytest.raises(IOSCloseError):
        ios_crop.derive_crop_roi([0.0, 0.0, -1.0], [[10**400, 0.0, 0.0]])


# =============================================================================
# 8. P1-10 & P1-11: fdi_assign.py, atomic_io.py, sdf_vtk.py
# =============================================================================


def test_p1_10_fdi_assign_rejects_bool_probs_overflow_and_fixes_midline_zero_tie_bias() -> None:
    centers = (4.25, 11.75, 18.75, 26.0, 32.75, 41.0, 50.5, 59.25)
    cfg0 = FdiAssignConfig(
        slot_centers_mm=centers,
        pitch_sigma_mm=1.0,
        scale_grid=(1.0,),
        missing_cost=3.0,
        reject_cost=8.0,
        prob_weight=1.0,
        prob_floor=1e-3,
        min_margin=0.5,
        prob_sum_tol=0.01,
        midline_tolerance_mm=0.0,
    )

    # Exact s == mid with midline_tolerance_mm == 0.0 MUST abstain as midline_ambiguous (never bias to Q2/Q3)
    for jaw in ("upper", "lower"):
        res_tie = assign_fdi_mincost([ToothInstance(100.0, jaw)], midline_s_mm=100.0, config=cfg0)
        assert res_tie.ambiguous is True and res_tie.status == "ambiguous"
        assert res_tie.assignments[0].fdi is None
        assert res_tie.assignments[0].quadrant is None
        assert "midline_ambiguous" in res_tie.assignments[0].flags

    # Symmetric +/- delta around midline maps cleanly to Right (Q1=11) and Left (Q2=21)
    r_right = assign_fdi_mincost([ToothInstance(100.0 - 4.25, "upper")], midline_s_mm=100.0, config=cfg0)
    r_left = assign_fdi_mincost([ToothInstance(100.0 + 4.25, "upper")], midline_s_mm=100.0, config=cfg0)
    assert r_right.assignments[0].fdi == 11 and r_left.assignments[0].fdi == 21

    # Reject bool class_probs (bool ndarray, bool list, mixed-bool list, object array) & 10**400
    mixed_probs: list[Any] = [1.0 / 32.0] * 32
    mixed_probs[0] = False
    obj_probs = np.array([1.0 / 32.0] * 32, dtype=object)
    obj_probs[1] = np.bool_(True)
    for bad_probs in (
        np.zeros(32, dtype=bool),
        [True] + [False] * 31,
        mixed_probs,
        obj_probs,
        [10**400] + [0.0] * 31,
    ):
        with pytest.raises(FdiAssignError):
            assign_fdi_mincost([ToothInstance(95.75, "upper", bad_probs)], midline_s_mm=100.0, config=cfg0)

    # Direct _fin callers also catch 10**400 as FdiAssignError (never raw OverflowError)
    with pytest.raises(FdiAssignError):
        estimate_missing_teeth(46, 10**400)
    with pytest.raises(FdiAssignError):
        ImplantLabelCandidate(46, "FDI", 10**400)
    with pytest.raises(FdiAssignError):
        assign_implant_label([], threshold_mm=10**400, enabled=True)


def test_p1_11_atomic_io_delay_validation_and_sdf_vtk_1voxel_axis_and_max_edge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("ok", encoding="utf-8")

    for bad_delay in (float("nan"), float("inf"), float("-inf"), -0.01, True, False, np.bool_(False), 10**400):
        with pytest.raises(ValueError):
            atomic_io.atomic_replace_with_retry(src, dst, delay_seconds=bad_delay)  # type: ignore[arg-type]

    assert atomic_io.atomic_replace_with_retry(src, dst, delay_seconds=0.0) == dst
    assert dst.read_text(encoding="utf-8") == "ok"

    # refine_long_triangles validates max_edge > 0 / finite / non-bool / non-10**400
    v_tri = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float64)
    f_tri = np.array([[0, 1, 2]], dtype=np.int64)
    for bad_edge in (0.0, -1.0, float("nan"), float("inf"), True, False, 10**400):
        with pytest.raises(sdf_vtk.SdfBackendError):
            sdf_vtk.refine_long_triangles(v_tri, f_tri, bad_edge)  # type: ignore[arg-type]

    # Test ipd_block_distance on 1-voxel axes ((1, 9, 9), (9, 1, 9), (9, 9, 1), (1, 1, 1))
    # Uses real VTK when available in PythonSlicer, or an exact analytic point-plane/sphere mock in bare Python.
    from ivn.mesh_offset import _point_tri_dist2

    v_box = np.array(
        [
            [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    f_box = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )

    if not sdf_vtk.available():
        class _MockNS:
            @staticmethod
            def numpy_to_vtk(arr: np.ndarray, deep: bool = True) -> np.ndarray:
                return arr.copy() if deep else arr

            @staticmethod
            def numpy_to_vtkIdTypeArray(arr: np.ndarray, deep: bool = True) -> np.ndarray:
                return arr.copy() if deep else arr

            @staticmethod
            def vtk_to_numpy(arr: np.ndarray) -> np.ndarray:
                return arr

        class _MockPoints:
            def SetData(self, d: np.ndarray) -> None:
                self.data = d

        class _MockCells:
            def SetCells(self, n: int, c: np.ndarray) -> None:
                self.faces = c.reshape(n, 4)[:, 1:]

        class _MockPoly:
            def SetPoints(self, p: _MockPoints) -> None:
                self.v = p.data

            def SetPolys(self, c: _MockCells) -> None:
                self.f = c.faces

        class _MockIPD:
            def SetInput(self, poly: _MockPoly) -> None:
                self.poly = poly

            def SetTolerance(self, _tol: float) -> None:
                pass

        class _MockSampleFn:
            def SetImplicitFunction(self, imp: _MockIPD) -> None:
                self.imp = imp

            def SetModelBounds(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> None:
                self.bounds = (x0, x1, y0, y1, z0, z1)

            def SetSampleDimensions(self, nx: int, ny: int, nz: int) -> None:
                if min(nx, ny, nz) < 2:
                    raise AssertionError("vtkSampleFunction requires >= 2 samples per axis")
                self.dims = (nx, ny, nz)

            def ComputeNormalsOff(self) -> None:
                pass

            def CappingOff(self) -> None:
                pass

            def SetOutputScalarTypeToFloat(self) -> None:
                pass

            def Update(self) -> None:
                nx, ny, nz = self.dims
                x0, x1, y0, y1, z0, z1 = self.bounds
                xs = np.linspace(x0, x1, nx)
                ys = np.linspace(y0, y1, ny)
                zs = np.linspace(z0, z1, nz)
                gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
                pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
                pv, pf = self.imp.poly.v, self.imp.poly.f
                qi = np.repeat(np.arange(len(pts)), len(pf))
                ti = np.tile(np.arange(len(pf)), len(pts))
                d2 = _point_tri_dist2(pts[qi], pv[pf[ti, 0]], pv[pf[ti, 1]], pv[pf[ti, 2]]).reshape(len(pts), len(pf))
                self._scalars = np.sqrt(np.maximum(d2.min(axis=1), 0.0)).reshape((nx, ny, nz)).ravel(order="F").astype(np.float32)

            def GetOutput(self) -> Any:
                sc = self._scalars
                return types.SimpleNamespace(GetPointData=lambda: types.SimpleNamespace(GetScalars=lambda: sc))

        monkeypatch.setattr(
            sdf_vtk,
            "_mods",
            lambda: (_MockNS, _MockPoints, _MockCells, _MockPoly, _MockIPD, _MockSampleFn),
        )

    origin = np.array([2.0, 0.0, 0.0], dtype=np.float64)  # distance to [-1,1]^3 box at (2,0,0) is exact 1.0 mm
    for shape_1vox in ((1, 9, 9), (9, 1, 9), (9, 9, 1), (1, 1, 1)):
        mask = np.ones(shape_1vox, dtype=bool)
        d_blk, evaluated = sdf_vtk.ipd_block_distance(v_box, f_box, origin, 0.25, shape_1vox, 3.0, mask, block=4)
        assert d_blk.shape == shape_1vox
        assert evaluated >= 1
        assert float(d_blk[0, 0, 0]) == pytest.approx(1.0, abs=1e-5)

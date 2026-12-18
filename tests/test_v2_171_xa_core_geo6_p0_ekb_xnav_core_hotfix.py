"""Regression tests for V2-171-P0-EKB-XNAV-CORE (XA-CORE-GEO6 P0-4, P0-5 + P1/P2/P3).

100% synthetic attack fixtures; zero real patient data. Compatible with Python 3.9+.
"""
from __future__ import annotations

import gzip
import importlib.util
import io
import json
import math
import os
import struct
import sys
import tarfile
import time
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
        seg_runner._write_cache_atomic(cache_dir, sha, raw_lbl, aff, {"schema_version": seg_runner.CACHE_SCHEMA_VERSION})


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
        # Wave20 P1-4: weld tolerance is translation-invariant 1e-9 * max(1, bbox extent) on recentred
        # coordinates (extent = 30 mm here), no longer scaled by the absolute offset.
        scale = 30.0
        eps = 0.5e-9 * scale  # strictly <= 1e-9 * max(1, extent)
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


# =============================================================================
# R2 Regression Suite — Closes ALL 20 AUDIT_V2171 Findings (5 P0, 9 P1, 4 P2, 2 P3)
# =============================================================================

AUDIT_V2171_P0_5_VECTORS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("P\u1d00tientName", ("P\u1d00tientName", "tientName")),
    ("850 H\u1d1c", ("850", "H\u1d1c")),
    ("\u1d052", ("\u1d052",)),
    ("D\u1d0fB", ("D\u1d0fB",)),
    ("\u1d0disch", ("\u1d0disch", "isch")),
    ("Nguye\u0274 Van A", ("Nguye\u0274", "Van A")),
    ("850 H\u2094U", ("850", "H\u2094U")),
    ("D\u2094O\u2094B", ("D\u2094O\u2094B",)),
    ("D    O    B", ("D    O    B",)),
    ("C    C    C    D", ("C    C    C    D",)),
    ("850 H    U", ("850", "H    U")),
    ("D     2", ("D     2",)),
    ("0010.0020", ("0010.0020",)),
    ("pham minh tuan", ("pham", "minh tuan")),
    ("hoang van minh", ("hoang", "van minh")),
)

CLEAN_VIETNAMESE_TECHNICAL_LABELS: Tuple[str, ...] = (
    "Đường bao máng hướng dẫn",
    "Độ lệch góc trục răng 46",
    "Phản ánh hình học vỏ kín",
    "Lưu thành tệp mẫu",
    "Mài đỉnh múi",
    "Trần xoang hàm trên",
    "Tỉ lệ thu nhỏ ổn định",
)


def _r2_cube_mesh(lo: Tuple[float, float, float], hi: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def test_r2_p0_1_p1_4_p3_1_ekb_zero_echo_reviewer_toctou_nofollow_and_linear_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ivn.knowledge import store as kb_store

    kb_path = tmp_path / "ekb.jsonl"
    kb = KnowledgeBase(kb_path)
    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)
    rid = kb.record_proposal(case_ref="SYN-R2-01", site_fdi=46, candidates=cands, result=res, config=cfg)

    # P0-1a: record_review rejects PHI/F06/AI+PHI reviewers with ZERO echo before _validate_reviewer
    for atk, secs in (
        ("Nguyen Van A", ("Nguyen", "Van A")),
        ("0901234567", ("0901234567",)),
        ("patient.secret@clinic.vn", ("patient.secret", "clinic.vn")),
        ("850 HU Misch D2", ("850", "Misch")),
        ("AI Nguyen Van A", ("Nguyen", "Van A")),
    ):
        with pytest.raises(KnowledgeError) as exc_rev:
            kb.record_review(
                rid,
                reviewer=atk,
                verdict="accepted",
                base_candidate_id="A",
                approved_plan=cands[0].plan,
                reasons={},
            )
        _assert_zero_echo(exc_rev, secs)

    # Clean AI name still rejected with "AI" contract message and 0 echo
    with pytest.raises(KnowledgeError, match="AI") as exc_ai:
        kb.record_review(
            rid,
            reviewer="agent-carbon",
            verdict="accepted",
            base_candidate_id="A",
            approved_plan=cands[0].plan,
            reasons={},
        )
    assert "agent-carbon" not in str(exc_ai.value)

    # P0-1b: missing PHI reviewers_path never echoes filename/path; symlinked reviewers_path never followed
    missing_phi_path = tmp_path / "NguyenVanA_0901234567_missing.json"
    with pytest.raises(KnowledgeError) as exc_miss:
        kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="accepted",
            base_candidate_id="A",
            approved_plan=cands[0].plan,
            reasons={},
            reviewers_path=missing_phi_path,
        )
    _assert_zero_echo(exc_miss, ("NguyenVanA", "0901234567", missing_phi_path.name))

    real_bad_rev = tmp_path / "real_bad_rev.json"
    real_bad_rev.write_text("NOT_JSON", encoding="utf-8")
    sym_rev = tmp_path / "sym_reviewers.json"
    _make_symlink_or_skip(sym_rev, real_bad_rev)
    with pytest.raises(KnowledgeError, match="symlink") as exc_sym:
        kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="accepted",
            base_candidate_id="A",
            approved_plan=cands[0].plan,
            reasons={},
            reviewers_path=sym_rev,
        )
    _assert_zero_echo(exc_sym, ("NOT_JSON", "real_bad_rev"))

    # Valid review so we can test record_followup zero-echo
    kb.record_review(
        rid,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="A",
        approved_plan=cands[0].plan,
        reasons={},
    )
    for atk, secs in (
        ("0901234567", ("0901234567",)),
        ("Nguyen Van A", ("Nguyen", "Van A")),
        ("850 HU Misch D2", ("850", "Misch")),
        ("AI Nguyen Van A", ("Nguyen", "Van A")),
    ):
        with pytest.raises(KnowledgeError) as exc_fu:
            kb.record_followup(rid, by=atk, date="2026-12-17", outcome={"ok": True})
        _assert_zero_echo(exc_fu, secs)

    # Non-ASCII digits in followup date rejected
    with pytest.raises(KnowledgeError):
        kb.record_followup(rid, by=REVIEWER, date="\u0662\u0660\u0662\u0666-\u0661\u0662-\u0661\u0667", outcome={"ok": True})

    # P1-4: TOCTOU dangling symlink swap immediately before os.open in _append MUST NOT create victim
    if hasattr(os, "O_NOFOLLOW"):
        toctou_dir = tmp_path / "toctou"
        toctou_dir.mkdir()
        kp = toctou_dir / "kb.jsonl"
        victim = toctou_dir / "victim_should_not_exist.txt"
        kb_t = KnowledgeBase(kp)
        orig_ensure = kb_store._ensure_safe_kb_path
        calls = {"n": 0}

        def _swap_before_open(p: Path, *, create_parent: bool) -> None:
            orig_ensure(p, create_parent=create_parent)
            if p == kp:
                calls["n"] += 1
                if calls["n"] == 3 and not kp.exists():
                    kp.symlink_to(victim)

        monkeypatch.setattr(kb_store, "_ensure_safe_kb_path", _swap_before_open)
        with pytest.raises(KnowledgeError, match="symlink"):
            kb_t.record_proposal(case_ref="SYN-TOCTOU-1", site_fdi=46, candidates=cands, result=res, config=cfg)
        monkeypatch.setattr(kb_store, "_ensure_safe_kb_path", orig_ensure)
        assert not victim.exists(), "Dangling symlink target was created by _append!"

    # P3-1: 25-case batch (50 events) runs linearly (not O(N^2)) and still catches mid-file tampering
    batch_kb = KnowledgeBase(tmp_path / "batch_ekb.jsonl")
    t0 = time.monotonic()
    for idx in range(25):
        r_i = batch_kb.record_proposal(
            case_ref=f"SYN-BATCH-{idx:02d}", site_fdi=46, candidates=cands, result=res, config=cfg
        )
        batch_kb.record_review(
            r_i,
            reviewer=REVIEWER,
            verdict="accepted",
            base_candidate_id="A",
            approved_plan=cands[0].plan,
            reasons={},
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 15.0, f"50-event batch took too long ({elapsed:.2f}s)"
    n_ev, last_h = batch_kb.verify()
    assert n_ev == 50 and last_h is not None

    # Tamper one byte in line 1 -> both records() (cached instance) and verify() fail closed
    raw_lines = batch_kb.path.read_text(encoding="utf-8").splitlines(keepends=True)
    raw_lines[0] = raw_lines[0].replace("SYN-BATCH-00", "SYN-BATCH-99", 1)
    batch_kb.path.write_text("".join(raw_lines), encoding="utf-8")
    with pytest.raises(KnowledgeError):
        batch_kb.records()
    with pytest.raises(KnowledgeError):
        batch_kb.verify()


def test_r2_p0_2_p0_3_p1_9_xnav_created_utc_dup_tar_tampered_label_and_preset_phi(tmp_path: Path) -> None:
    from ivn import nav_export as nav_mod

    vol = np.ones((4, 4, 4), dtype=np.int16)
    base_dir = tmp_path / "xnav_base"
    files = xce.export_xnav_research(
        base_dir,
        case_id="SYN-R2-XNAV",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
        catalog_ref="CAT-4010",
    )
    assert xce.verify_xnav_research_package(base_dir)["passed"] is True

    valid_payload = json.loads(files[xce.XNAV_JSON_NAME].read_text(encoding="utf-8"))

    # P0-2a: verify_xnav_case_export_integrity rejects arbitrary non-ISO strings in provenance.created_utc
    for bad_ts in (
        "Nguyen Van A",
        "(0010,0010)",
        "00100010",
        "D O B",
        "850 H*U",
        "2026-02-30T00:00:00Z",
        "2026-01-01T10:00:00+07:00",
        "\u0662\u0660\u0662\u0666-\u0660\u0661-\u0660\u0661T\u0660\u0660:\u0660\u0660:\u0660\u0660Z",
    ):
        with pytest.raises(NavExportError) as exc_bad_ts:
            xce.verify_xnav_case_export_integrity(
                {**valid_payload, "provenance": {"created_utc": bad_ts}},
                min_implant_length_mm=6.0,
                max_implant_length_mm=18.0,
                min_implant_diameter_mm=3.0,
                max_implant_diameter_mm=6.0,
            )
        _assert_zero_echo(exc_bad_ts, (bad_ts,))
        with pytest.raises(NavExportError) as exc_nophi:
            xce.verify_xnav_case_export_integrity(
                {**valid_payload, "provenance": {"created_utc": bad_ts}},
                min_implant_length_mm=6.0,
                max_implant_length_mm=18.0,
                min_implant_diameter_mm=3.0,
                max_implant_diameter_mm=6.0,
                require_phi_free=False,
            )
        _assert_zero_echo(exc_nophi, (bad_ts,))

    # Valid strict ISO-8601 UTC passes created_utc check
    qc_ok = xce.verify_xnav_case_export_integrity(
        {**valid_payload, "provenance": {"created_utc": "2026-12-16T21:42:32.123456Z"}},
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    assert qc_ok.status == "PASS" and qc_ok.phi_free is True

    # P0-2b: On-disk nav_plan provenance.created_utc PHI tamper rejected with 0 echo
    d_ts = tmp_path / "xnav_bad_ts"
    f_ts = xce.export_xnav_research(
        d_ts,
        case_id="SYN-R2-XNAV",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
    )
    nav_obj = json.loads(f_ts[xce.NAV_PLAN_NAME].read_text(encoding="utf-8"))
    nav_obj["provenance"]["created_utc"] = "Nguyen Van A"
    nav_bytes_bad = (json.dumps(nav_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    f_ts[xce.NAV_PLAN_NAME].write_bytes(nav_bytes_bad)
    xnav_bytes = f_ts[xce.XNAV_JSON_NAME].read_bytes()
    f_ts[xce.XNAV_TAR_NAME].write_bytes(
        nav_mod.mininavident_style_tar({xce.NAV_PLAN_NAME: nav_bytes_bad, xce.XNAV_JSON_NAME: xnav_bytes})
    )
    with pytest.raises(NavExportError) as exc_ts:
        xce.verify_xnav_research_package(d_ts)
    _assert_zero_echo(exc_ts, ("Nguyen", "Van A"))

    # P0-3: Duplicate tar member smuggling (poisoned PHI member overwritten by clean member) rejected
    d_dup = tmp_path / "xnav_dup_tar"
    f_dup = xce.export_xnav_research(
        d_dup,
        case_id="SYN-R2-XNAV",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
    )
    buf = io.BytesIO()
    poison = b'{"PatientName":"Nguyen Van A","phone":"0901234567"}\n'
    clean_nav = f_dup[xce.NAV_PLAN_NAME].read_bytes()
    clean_xnav = f_dup[xce.XNAV_JSON_NAME].read_bytes()
    clean_lbl = (nav_mod.XNAV_RESEARCH_LABEL + "\n").encode("ascii")
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for nm, payload in (
            (xce.XNAV_JSON_NAME, poison),
            (xce.NAV_PLAN_NAME, clean_nav),
            (xce.XNAV_JSON_NAME, clean_xnav),
            (xce.LABEL_NAME, clean_lbl),
        ):
            ti = tarfile.TarInfo(nm)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
    f_dup[xce.XNAV_TAR_NAME].write_bytes(buf.getvalue())
    with pytest.raises(NavExportError) as exc_dup:
        xce.verify_xnav_research_package(d_dup)
    _assert_zero_echo(exc_dup, ("Nguyen", "0901234567"))

    # P1-9a: Tampered RESEARCH_ONLY.txt claiming clinical approval (both disk and tar) rejected
    d_lbl = tmp_path / "xnav_bad_lbl"
    f_lbl = xce.export_xnav_research(
        d_lbl,
        case_id="SYN-R2-XNAV",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
    )
    bad_lbl = ("APPROVED FOR CLINICAL SURGERY\n" + nav_mod.XNAV_RESEARCH_LABEL + "\n").encode("utf-8")
    f_lbl[xce.LABEL_NAME].write_bytes(bad_lbl)
    buf2 = io.BytesIO()
    with tarfile.open(fileobj=buf2, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for nm, payload in (
            (xce.NAV_PLAN_NAME, f_lbl[xce.NAV_PLAN_NAME].read_bytes()),
            (xce.XNAV_JSON_NAME, f_lbl[xce.XNAV_JSON_NAME].read_bytes()),
            (xce.LABEL_NAME, bad_lbl),
        ):
            ti = tarfile.TarInfo(nm)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
    f_lbl[xce.XNAV_TAR_NAME].write_bytes(buf2.getvalue())
    with pytest.raises(NavExportError) as exc_lbl:
        xce.verify_xnav_research_package(d_lbl)
    _assert_zero_echo(exc_lbl, ("APPROVED FOR CLINICAL SURGERY",))

    # P1-9b: load_xnav_image_position rejects preset PHI, 1e400, 10**400, and tampered disclaimer_vi
    shipped_pos, _shipped_meta = xce.load_xnav_image_position()
    assert shipped_pos == (0.0, 0.0, 0.0)
    base_preset = json.loads(xce.PRESET_PATH.read_text(encoding="utf-8"))

    p_phi = tmp_path / "preset_phi.json"
    bad_p1 = {**base_preset, "PatientName": "Nguyen Van A", "phone": "0901234567"}
    p_phi.write_text(json.dumps(bad_p1), encoding="utf-8")
    with pytest.raises(NavExportError) as exc_p1:
        xce.load_xnav_image_position(p_phi)
    _assert_zero_echo(exc_p1, ("Nguyen", "0901234567"))

    p_inf = tmp_path / "preset_1e400.json"
    p_inf.write_text(
        '{"preset_id":"t","preset_source":"t","requires_doctor_confirmation":true,'
        '"extra_inf":1e400,"values":{"xnav.image_position_mm":{"value":[0,0,0],"source":"synthetic"}}}',
        encoding="utf-8",
    )
    with pytest.raises(NavExportError):
        xce.load_xnav_image_position(p_inf)

    p_big = tmp_path / "preset_big_int.json"
    p_big.write_text(
        '{"preset_id":"t","preset_source":"t","requires_doctor_confirmation":true,'
        '"extra_big":' + ("9" * 400) + ',"values":{"xnav.image_position_mm":{"value":[0,0,0],"source":"synthetic"}}}',
        encoding="utf-8",
    )
    with pytest.raises(NavExportError):
        xce.load_xnav_image_position(p_big)

    p_disc = tmp_path / "preset_tampered_disc.json"
    bad_p2 = {**base_preset, "disclaimer_vi": base_preset["disclaimer_vi"] + " Nguyen Van A"}
    p_disc.write_text(json.dumps(bad_p2), encoding="utf-8")
    with pytest.raises(NavExportError) as exc_p2:
        xce.load_xnav_image_position(p_disc)
    _assert_zero_echo(exc_p2, ("Nguyen", "Van A"))


def test_r2_p0_4_p1_7_real_setup_tuple_bytes_unicode_digits_and_unlock_checks_sinus(tmp_path: Path) -> None:
    # P0-4: tuple / bytes / set bypass blocked fail-closed and never written to disk
    u_tup = _make_unlock_fixture()
    u_tup["clinic_meta"] = ("Nguyen Van A", "0901234567", "patient.secret@clinic.vn", "850 HU Misch D2", "(0010,0010)")
    with pytest.raises(real_setup.SetupError) as exc_t:
        real_setup.validate_unlock(u_tup)
    _assert_zero_echo(exc_t, ("Nguyen", "0901234567", "Misch"))

    out_p = tmp_path / "unlock_should_not_write.local.json"
    with pytest.raises(real_setup.SetupError):
        real_setup.save_unlock(u_tup, path=out_p)
    assert not out_p.exists()

    u_bytes = _make_unlock_fixture()
    u_bytes["raw_phi"] = b"PatientName: Nguyen Van A"
    with pytest.raises(real_setup.SetupError) as exc_b:
        real_setup.validate_unlock(u_bytes)
    _assert_zero_echo(exc_b, ("Nguyen", "PatientName"))

    u_set = _make_unlock_fixture()
    u_set["raw_set"] = {"Nguyen Van A"}
    with pytest.raises(real_setup.SetupError):
        real_setup.validate_unlock(u_set)

    # P1-7a: Arabic-Indic & Fullwidth Unicode digits in approved_at rejected by both unlock_checks & validate_unlock
    for bad_dt in (
        "\u0662\u0660\u0662\u0666-\u0660\u0661-\u0660\u0661T\u0661\u0660:\u0660\u0660:\u0660\u0660Z",
        "\uff12\uff10\uff12\uff16-\uff10\uff11-\uff10\uff11",
    ):
        u_uni = _make_unlock_fixture(approved_at=bad_dt)
        chks_uni = real_setup.unlock_checks(u_uni)
        assert any(c.status != "Hợp lệ" for c in chks_uni)
        with pytest.raises(real_setup.SetupError):
            real_setup.validate_unlock(u_uni)

    # P1-7b: unlock_checks emits failed Check for inverted/equal sinus thresholds
    for air_v, bone_v in ((400.0, -200.0), (100.0, 100.0)):
        u_inv = _make_unlock_fixture()
        for row in u_inv["thresholds"]:
            if row["key"] == "sinus.air_threshold":
                row["approved_value"] = air_v
            elif row["key"] == "sinus.bone_threshold":
                row["approved_value"] = bone_v
        chks_inv = real_setup.unlock_checks(u_inv)
        failed = [c for c in chks_inv if c.status != "Hợp lệ"]
        assert any(c.key == "sinus.threshold_order" and c.status == "Lỗi" for c in failed)
        with pytest.raises(real_setup.SetupError):
            real_setup.validate_unlock(u_inv)


@pytest.mark.parametrize(("attack", "secrets"), AUDIT_V2171_P0_5_VECTORS)
def test_r2_p0_5_cross_module_small_caps_lm_padding_dotted_dicom_lowercase_vn(
    tmp_path: Path, attack: str, secrets: Tuple[str, ...]
) -> None:
    # 1) ivn/knowledge/store.py
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)
    rid = kb.record_proposal(case_ref="SYN-P05", site_fdi=46, candidates=cands, result=res, config=cfg)
    kb.record_review(
        rid, reviewer=REVIEWER, verdict="accepted", base_candidate_id="A", approved_plan=cands[0].plan, reasons={}
    )
    with pytest.raises(KnowledgeError) as exc_kb:
        kb.record_followup(rid, by=REVIEWER, date="2026-12-17", outcome={"note": attack})
    _assert_zero_echo(exc_kb, secrets)

    # 2) ivn/real_setup.py
    u = _make_unlock_fixture()
    u["clinic_note"] = attack
    with pytest.raises(real_setup.SetupError) as exc_u:
        real_setup.validate_unlock(u)
    _assert_zero_echo(exc_u, secrets)

    # 3) ivn/xnav_case_export.py
    vol = np.ones((4, 4, 4), dtype=np.int16)
    with pytest.raises(NavExportError) as exc_x:
        xce.export_xnav_research(
            tmp_path / "xnav_out",
            case_id=attack,
            site_fdi=46,
            volume=vol,
            implant_id="IMP-46",
            platform_lps=(1.0, 2.0, 3.0),
            axis_lps=(0.0, 0.0, -1.0),
            diameter_mm=4.0,
            length_mm=10.0,
        )
    _assert_zero_echo(exc_x, secrets)

    # 4) ivn/mesh_qc.py
    v_box, f_box = _r2_cube_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    with pytest.raises(mesh_qc.MeshError) as exc_m:
        mesh_qc.evaluate_guide_printability_mesh_qc(
            v_box,
            f_box,
            min_edge_length_mm=0.5,
            max_aspect_ratio=10.0,
            min_wall_volume_mm3=10.0,
            check_self_intersections=False,
            part_id=attack,
        )
    _assert_zero_echo(exc_m, secrets)


def test_r2_p0_5_clean_vietnamese_technical_labels_preserved(tmp_path: Path) -> None:
    kb = KnowledgeBase(tmp_path / "ekb_clean_vi.jsonl")
    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)
    rid = kb.record_proposal(case_ref="SYN-VI-OK", site_fdi=46, candidates=cands, result=res, config=cfg)
    kb.record_review(
        rid, reviewer=REVIEWER, verdict="accepted", base_candidate_id="A", approved_plan=cands[0].plan, reasons={}
    )
    for idx, label in enumerate(CLEAN_VIETNAMESE_TECHNICAL_LABELS):
        kb.record_followup(rid, by=REVIEWER, date="2026-12-17", outcome={f"note_{idx}": label})
        u = _make_unlock_fixture()
        u["clinic_note"] = label
        real_setup.validate_unlock(u)
        assert xce._xnav_text_has_phi_or_f06(label, is_key=False) is None
    assert kb.verify()[0] == 2 + len(CLEAN_VIETNAMESE_TECHNICAL_LABELS)


def test_r2_p1_1_p1_2_p1_3_mesh_qc_touching_nested_unwelded_nm_and_1e308_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P1-1a: Nested closed shell touching 1 outer vertex (0,0,0) MUST FAIL
    vo, fo = _r2_cube_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vi_tet = np.array([[0.0, 0.0, 0.0], [3.0, 1.0, 1.0], [1.0, 3.0, 1.0], [1.0, 1.0, 3.0]], dtype=np.float64)
    fi_tet = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
    v_nest_v = np.vstack([vo, vi_tet])
    f_nest_v = np.vstack([fo, fi_tet + 8])
    qc_v = mesh_qc.evaluate_guide_printability_mesh_qc(
        v_nest_v,
        f_nest_v,
        min_edge_length_mm=0.5,
        max_aspect_ratio=10.0,
        min_wall_volume_mm3=10.0,
        check_self_intersections=True,
    )
    assert qc_v.status == "FAIL"
    assert qc_v.n_non_manifold_vertices >= 1 or qc_v.n_nested_shell_pairs >= 1
    # Direct nested helper on unwelded pair also detects vertex-touching nesting
    assert mesh_qc._pqc_count_nested_shell_pairs(v_nest_v, [fo, fi_tet + 8]) == 1

    # P1-1b: Nested closed shell touching outer FACE interior (5,5,0) (no shared vertex!) -> NESTED_CLOSED_SHELLS
    vi_face = np.array([[5.0, 5.0, 0.0], [5.0, 3.0, 3.0], [7.0, 6.0, 3.0], [3.0, 6.0, 3.0]], dtype=np.float64)
    fi_face = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64)
    qc_f = mesh_qc.evaluate_guide_printability_mesh_qc(
        np.vstack([vo, vi_face]),
        np.vstack([fo, fi_face + 8]),
        min_edge_length_mm=0.5,
        max_aspect_ratio=10.0,
        min_wall_volume_mm3=10.0,
        check_self_intersections=False,
    )
    assert qc_f.status == "FAIL"
    assert qc_f.n_nested_shell_pairs == 1
    assert "NESTED_CLOSED_SHELLS" in qc_f.failure_reasons

    # P1-1c: Externally touching cube sharing z=0 face must NOT be flagged as nested
    v_ext, f_ext = _r2_cube_mesh((2.0, 2.0, -5.0), (8.0, 8.0, 0.0))
    assert mesh_qc._pqc_count_nested_shell_pairs(np.vstack([vo, v_ext]), [fo, f_ext + 8]) == 0

    # P1-2: Unwelded cubes sharing edge (10,10,0)-(10,10,10) detected as non-manifold in evaluate_guide_printability_mesh_qc
    v1, f1 = _r2_cube_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v2, f2 = _r2_cube_mesh((10.0, 10.0, 0.0), (20.0, 20.0, 10.0))
    v_both, f_both = np.vstack([v1, v2]), np.vstack([f1, f2 + 8])
    qc_nm = mesh_qc.evaluate_guide_printability_mesh_qc(
        v_both,
        f_both,
        min_edge_length_mm=1.0,
        max_aspect_ratio=10.0,
        min_wall_volume_mm3=10.0,
        check_self_intersections=False,
    )
    assert qc_nm.status == "FAIL"
    assert qc_nm.n_non_manifold_edges == 1
    assert "NON_MANIFOLD_EDGES_EXCEEDED" in qc_nm.failure_reasons

    # P1-3: Extreme finite vertices (1e160, 1e308) raise MeshError under BOTH SciPy and Pure-NumPy fallback
    for scale in (1e160, 1e308):
        v_huge = np.array([[-scale, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]], dtype=np.float64)
        f_huge = np.array([[0, 1, 2]], dtype=np.int64)
        with pytest.raises(mesh_qc.MeshError):
            mesh_qc.check_mesh(v_huge, f_huge)

    # Simulate Pure-NumPy fallback (scipy.spatial unavailable)
    import builtins

    real_import = builtins.__import__

    def _no_scipy_spatial(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "scipy.spatial":
            raise ImportError("simulated missing scipy.spatial")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_scipy_spatial)
    v_huge308 = np.array([[-1e308, 0.0, 0.0], [1e308, 0.0, 0.0], [0.0, 1e308, 0.0]], dtype=np.float64)
    with pytest.raises(mesh_qc.MeshError):
        mesh_qc.check_mesh(v_huge308, np.array([[0, 1, 2]], dtype=np.int64))
    # Also verify valid 1e90 mesh does not overflow areas
    v_90 = np.array([[0.0, 0.0, 0.0], [1e90, 0.0, 0.0], [0.0, 1e90, 0.0]], dtype=np.float64)
    r_90 = mesh_qc.check_mesh(v_90, np.array([[0, 1, 2]], dtype=np.int64))
    assert r_90["ok"] is True and all(math.isfinite(x) for x in r_90["bbox_mm"]["size"])


def test_r2_p1_5_p2_2_evaluation_median_overflow_and_corrections_bool_delta() -> None:
    # P1-5: overflow-safe median/p90 on 1e308 values
    recs = [
        {
            "proposal": {"x": 1},
            "review": {
                "planning_minutes": 1e308,
                "baseline_minutes": 1e308,
                "deltas": {
                    "platform_shift_mm": 1e308,
                    "apex_shift_mm": 0.0,
                    "axis_angle_deg": 0.0,
                    "diameter_mm": 0.0,
                    "length_mm": 0.0,
                },
            },
        },
        {
            "proposal": {"x": 1},
            "review": {
                "planning_minutes": 1e308,
                "baseline_minutes": 1e308,
                "deltas": {
                    "platform_shift_mm": 1e308,
                    "apex_shift_mm": 0.0,
                    "axis_angle_deg": 0.0,
                    "diameter_mm": 0.0,
                    "length_mm": 0.0,
                },
            },
        },
    ]
    pt = planning_time(recs)
    assert math.isfinite(pt["median_engine_min"]) and pt["median_engine_min"] == 1e308
    assert math.isfinite(pt["median_baseline_min"]) and pt["median_baseline_min"] == 1e308
    assert math.isfinite(pt["median_ratio"]) and pt["median_ratio"] == pytest.approx(1.0)

    cm = correction_magnitude(recs)
    assert math.isfinite(cm["platform_shift_mm"]["median"]) and cm["platform_shift_mm"]["median"] == 1e308
    assert math.isfinite(cm["platform_shift_mm"]["p90"]) and cm["platform_shift_mm"]["p90"] == 1e308

    # P2-2: changed_fields rejects bool on numeric delta keys, allows bool on *_changed keys
    for bad_key in ("platform_shift_mm", "apex_shift_mm", "axis_angle_deg", "diameter_mm", "length_mm"):
        with pytest.raises(ValueError):
            changed_fields({bad_key: True})
        with pytest.raises(ValueError):
            changed_fields({bad_key: np.bool_(True)})
    assert changed_fields({"implant_kind_changed": True, "platform_shift_mm": 0.0}) == ["implant_kind_changed"]


def test_r2_p1_6_p3_2_sdf_vtk_mixed_bool_lists_and_w_float32_overflow() -> None:
    v_t = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float64)
    f_t = np.array([[0, 1, 2]], dtype=np.int64)

    # P1-6: Mixed-bool lists in V, F, and pure/mixed-bool origin rejected
    with pytest.raises(sdf_vtk.SdfBackendError):
        sdf_vtk.refine_long_triangles([[0.0, 0.0, 0.0], [True, 0.0, 0.0], [0.0, 3.0, 0.0]], [[0, 1, 2]], 10.0)  # type: ignore[arg-type]
    with pytest.raises(sdf_vtk.SdfBackendError):
        sdf_vtk.refine_long_triangles([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 0.0]], [[0, 1, True]], 10.0)  # type: ignore[arg-type]
    with pytest.raises(sdf_vtk.SdfBackendError):
        sdf_vtk.ipd_full_distance(v_t, f_t, [True, False, True], 0.5, (1, 1, 1), 3.0)  # type: ignore[arg-type]
    with pytest.raises(sdf_vtk.SdfBackendError):
        sdf_vtk.ipd_full_distance(v_t, f_t, [True, 0.0, 0.0], 0.5, (1, 1, 1), 3.0)  # type: ignore[arg-type]
    with pytest.raises(sdf_vtk.SdfBackendError):
        sdf_vtk.ipd_block_distance(
            v_t, f_t, [True, 0.0, 0.0], 0.5, (1, 1, 1), 3.0, np.ones((1, 1, 1), dtype=bool), block=1  # type: ignore[arg-type]
        )

    # P3-2: w exceeding float32 max (e.g. 1e40) fails closed before creating inf fill arrays
    with pytest.raises(sdf_vtk.SdfBackendError):
        sdf_vtk.ipd_full_distance(v_t, f_t, np.zeros(3), 0.5, (1, 1, 1), 1e40)
    with pytest.raises(sdf_vtk.SdfBackendError):
        sdf_vtk.ipd_block_distance(v_t, f_t, np.zeros(3), 0.5, (1, 1, 1), 1e40, np.ones((1, 1, 1), dtype=bool), block=1)
    with pytest.raises(sdf_vtk.SdfBackendError):
        sdf_vtk.modeller_distance(v_t, f_t, np.zeros(3), 0.5, (2, 2, 2), 1e40)


def test_r2_p1_8_p2_4_ios_crop_equal_bounds_subulp_step_and_rim_up_bounds() -> None:
    # P1-8: lo == d0 == hi with sub-ULP / tiny depth_step_mm rejected; valid step returns exact [d0]
    for bad_st in (1e-50, 1e-12, 1e-7):
        with pytest.raises(IOSCloseError):
            ios_crop.CropPreset("ivn_default", True, "ESTIMATED", 10.0, 4.0, None, "t.json", 10.0, 10.0, bad_st)

    pr_eq = ios_crop.CropPreset("ivn_default", True, "ESTIMATED", 10.0, 4.0, None, "t.json", 10.0, 10.0, 1.0)
    assert ios_crop.depth_sweep(pr_eq) == [10.0]

    # Even if frozen CropPreset is bypassed via object.__setattr__, depth_sweep rejects tiny step
    object.__setattr__(pr_eq, "depth_step_mm", 1e-12)
    with pytest.raises(IOSCloseError):
        ios_crop.depth_sweep(pr_eq)

    # P2-4: rim_up validates faces shape (M, 3) and vertex bounds [0, len(v))
    v_tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    for bad_faces in ([[0, 1, 999]], [[-1, 0, 1]], [[0, 1]], [0, 1, 2]):
        with pytest.raises(IOSCloseError):
            ios_crop.rim_up(v_tri, bad_faces, [0.0, 0.0, 1.0])


def test_r2_p2_1_p2_3_seg_runner_hazard_only_nifti_vox_offset_and_triplet_seed_heron(tmp_path: Path) -> None:
    # P2-1a: apply_island_filter validates min_volume_mm3 and connectivity even on hazard-only results
    from ivn.geom.grid import LabelMap

    hazard_lm = LabelMap(np.ones((4, 4, 4), dtype=bool), np.eye(4, dtype=np.float64))
    hazard_res = seg_runner.SegmentationResult(
        labels={"mandibular_canal": hazard_lm},
        label_ids={5: "mandibular_canal"},
        model_version="v1",
        device_used="cpu",
        input_sha256="0" * 64,
        from_cache=False,
        runtime_seconds=0.1,
        metadata={"review_status": seg_runner.REVIEW_STATUS_DRAFT_AI},
    )
    ok_res = seg_runner.apply_island_filter(hazard_res, min_volume_mm3=10.0, connectivity=26)
    assert ok_res.metadata["island_filter_params"] == {"min_volume_mm3": 10.0, "connectivity": 26}
    assert ok_res.metadata["island_filtered_labels"] == []
    for bad_vol in (True, False, float("nan"), float("inf"), -5.0, 0.0, 10**400):
        with pytest.raises(seg_runner.SegmentationError):
            seg_runner.apply_island_filter(hazard_res, min_volume_mm3=bad_vol)  # type: ignore[arg-type]
    for bad_conn in (True, False, 0, 12, 99):
        with pytest.raises(seg_runner.SegmentationError):
            seg_runner.apply_island_filter(hazard_res, min_volume_mm3=10.0, connectivity=bad_conn)  # type: ignore[arg-type]

    # P2-1b: _read_nifti1_labelmap rejects NaN / Inf vox_offset with SegmentationError
    for bad_vox_off in (float("nan"), float("inf"), float("-inf")):
        hdr = bytearray(352)
        struct.pack_into("<i", hdr, 0, 348)
        struct.pack_into("<8h", hdr, 40, 3, 2, 2, 2, 1, 1, 1, 1)
        struct.pack_into("<h", hdr, 70, 2)  # uint8
        struct.pack_into("<8f", hdr, 76, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
        struct.pack_into("<f", hdr, 108, bad_vox_off)
        struct.pack_into("<2h", hdr, 252, 0, 1)
        struct.pack_into("<4f", hdr, 280, 1.0, 0.0, 0.0, 0.0)
        struct.pack_into("<4f", hdr, 296, 0.0, 1.0, 0.0, 0.0)
        struct.pack_into("<4f", hdr, 312, 0.0, 0.0, 1.0, 0.0)
        hdr[344:348] = b"n+1\x00"
        nii_p = tmp_path / f"bad_vox_{bad_vox_off}.nii"
        nii_p.write_bytes(bytes(hdr) + b"\x00" * 8)
        with pytest.raises(seg_runner.SegmentationError):
            seg_runner._read_nifti1_labelmap(nii_p)

    # P2-3a: negative seed rejected with TripletInitError
    rng = np.random.default_rng(7)
    pts = rng.normal(0.0, 10.0, size=(12, 3))
    nrm = np.tile(np.array([[0.0, 0.0, 1.0]]), (12, 1))
    with pytest.raises(reg_init_triplet.TripletInitError):
        reg_init_triplet.triplet_initial_pose(
            pts,
            nrm,
            pts,
            nrm,
            edge_tol_mm=0.5,
            inlier_tol_mm=0.5,
            min_edge_mm=2.0,
            max_edge_mm=50.0,
            min_inlier_fraction=0.5,
            ambiguity_score_ratio=0.9,
            distinct_angle_deg=15.0,
            distinct_shift_mm=5.0,
            mirror_score_ratio=0.9,
            match_tol_mm=1.0,
            n_keypoints=8,
            seed=-1,
        )

    # P2-3b: Heron scaling prevents O(L^4) float64 overflow at scale 1e80 on nearly-collinear triplets (h/L=0.025 < 0.15)
    for sc in (1.0, 1e80):
        col_pts = np.array([[0.0, 0.0, 0.0], [sc, 0.0, 0.0], [0.5 * sc, 0.025 * sc, 0.0]], dtype=np.float64)
        assert len(reg_init_triplet._valid_combos(col_pts, 0.1 * sc, 2.0 * sc)) == 0
        verts_d, _sides_d = reg_init_triplet._triplet_descriptors(col_pts, 0.1 * sc, 2.0 * sc)
        assert len(verts_d) == 0
        well_pts = np.array([[0.0, 0.0, 0.0], [sc, 0.0, 0.0], [0.5 * sc, 0.8 * sc, 0.0]], dtype=np.float64)
        assert len(reg_init_triplet._valid_combos(well_pts, 0.1 * sc, 2.0 * sc)) == 1
        verts_ok, _ = reg_init_triplet._triplet_descriptors(well_pts, 0.1 * sc, 2.0 * sc)
        assert len(verts_ok) == 1


# =============================================================================
# R3 Regression Suite — Closes ALL 10 AUDIT_V2171R Findings (2 P0, 5 P1, 2 P2, 1 P3)
# =============================================================================

AUDIT_V2171R_P0_1_VECTORS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Nguyen^Van^A", ("Nguyen", "Van", "Nguyen^Van^A")),
    ("NGUYEN^VAN^A", ("NGUYEN", "VAN")),
    ("nguyen^gia^a", ("nguyen", "gia")),
    ("Smith^John", ("Smith", "John")),
    ("Nguyen^", ("Nguyen^",)),
    ("0010|0010", ("0010|0010",)),
    ("0008|0050", ("0008|0050",)),
    ("case0010|0010", ("0010|0010",)),
    ("nguyen gia a", ("nguyen", "gia")),
    ("tran gia b", ("tran", "gia")),
    ("nguyen_gia_a1", ("nguyen", "gia")),
    ("john smith", ("john", "smith")),
    ("jane doe", ("jane", "doe")),
    ("doe, john", ("doe", "john")),
)


@pytest.mark.parametrize(("attack", "secrets"), AUDIT_V2171R_P0_1_VECTORS)
def test_r3_p0_1_centralized_phi_guard_dicom_pn_sitk_and_lowercase_names_zero_echo(
    tmp_path: Path, attack: str, secrets: Tuple[str, ...]
) -> None:
    # 1) EKB store.py
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)
    rid = kb.record_proposal(case_ref="SYN-R3-01", site_fdi=46, candidates=cands, result=res, config=cfg)
    kb.record_review(
        rid, reviewer=REVIEWER, verdict="accepted", base_candidate_id="A", approved_plan=cands[0].plan, reasons={}
    )
    with pytest.raises(KnowledgeError) as exc_kb:
        kb.record_followup(rid, by=REVIEWER, date="2026-12-17", outcome={"note": attack})
    _assert_zero_echo(exc_kb, secrets)
    assert kb.verify()[0] == 2

    # 2) real_setup.py
    u = _make_unlock_fixture()
    u["clinic_note"] = attack
    out_u = tmp_path / "unlock.local.json"
    with pytest.raises(real_setup.SetupError) as exc_u:
        real_setup.save_unlock(u, path=out_u)
    _assert_zero_echo(exc_u, secrets)
    assert not out_u.exists()

    # 3) xnav_case_export.py (export + standalone QC + disk verifier)
    vol = np.ones((4, 4, 4), dtype=np.int16)
    out_x = tmp_path / "xnav_bad"
    with pytest.raises(NavExportError) as exc_x:
        xce.export_xnav_research(
            out_x,
            case_id="SYN-R3-01",
            site_fdi=46,
            volume=vol,
            implant_id=attack,
            platform_lps=(1.0, 2.0, 3.0),
            axis_lps=(0.0, 0.0, -1.0),
            diameter_mm=4.0,
            length_mm=10.0,
        )
    _assert_zero_echo(exc_x, secrets)
    assert not out_x.exists()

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
        "meta": {"note": attack},
    }
    with pytest.raises(NavExportError) as exc_qc:
        xce.verify_xnav_case_export_integrity(
            valid_payload,
            min_implant_length_mm=6.0,
            max_implant_length_mm=18.0,
            min_implant_diameter_mm=3.0,
            max_implant_diameter_mm=6.0,
        )
    _assert_zero_echo(exc_qc, secrets)
    qc_soft = xce.verify_xnav_case_export_integrity(
        valid_payload,
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
        require_phi_free=False,
    )
    assert qc_soft.phi_free is False and qc_soft.n_phi_findings >= 1

    # 4) mesh_qc.py
    v_box, f_box = _r2_cube_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    with pytest.raises(mesh_qc.MeshError) as exc_m:
        mesh_qc.evaluate_guide_printability_mesh_qc(
            v_box,
            f_box,
            min_edge_length_mm=0.5,
            max_aspect_ratio=10.0,
            min_wall_volume_mm3=10.0,
            check_self_intersections=False,
            part_id=attack,
        )
    _assert_zero_echo(exc_m, secrets)


def test_r3_p0_2_xnav_tar_header_metadata_and_deterministic_bytes_enforced(tmp_path: Path) -> None:
    vol = np.ones((4, 4, 4), dtype=np.int16)
    pkg_dir = tmp_path / "pkg"
    files = xce.export_xnav_research(
        pkg_dir,
        case_id="SYN-R3-TAR",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
    )
    assert xce.verify_xnav_research_package(pkg_dir)["passed"] is True
    tar_path = files[xce.XNAV_TAR_NAME]
    orig_tar = tar_path.read_bytes()

    # Repack with identifying uname / gname / non-zero uid / gid / mtime / mode -> ALL rejected with 0 echo
    mutations = [
        ("uname", "Nguyen Van A"),
        ("gname", "ClinicStaff"),
        ("uid", 501),
        ("gid", 20),
        ("mtime", 1700000000),
        ("mode", 0o755),
    ]
    for field_name, bad_val in mutations:
        alt_buf = io.BytesIO()
        with tarfile.open(fileobj=io.BytesIO(orig_tar), mode="r") as src, tarfile.open(
            fileobj=alt_buf, mode="w", format=tarfile.USTAR_FORMAT
        ) as dst:
            for m in src.getmembers():
                payload = src.extractfile(m).read()  # type: ignore[union-attr]
                setattr(m, field_name, bad_val)
                dst.addfile(m, io.BytesIO(payload))
        tar_path.write_bytes(alt_buf.getvalue())
        with pytest.raises(NavExportError) as exc_tar:
            xce.verify_xnav_research_package(pkg_dir)
        _assert_zero_echo(exc_tar, ("Nguyen", "Van A", "ClinicStaff"))

    # Trailing smuggled bytes appended after valid USTAR tar -> rejected
    tar_path.write_bytes(orig_tar + b"Nguyen Van A" + b"\x00" * 500)
    with pytest.raises(NavExportError) as exc_trail:
        xce.verify_xnav_research_package(pkg_dir)
    _assert_zero_echo(exc_trail, ("Nguyen", "Van A"))

    # Restoring exact deterministic tar passes again
    tar_path.write_bytes(orig_tar)
    assert xce.verify_xnav_research_package(pkg_dir)["passed"] is True


def test_r3_p1_1_seg_runner_nifti1_single_file_min_vox_offset_352(tmp_path: Path) -> None:
    raw = np.zeros((6, 6, 6), dtype=np.uint8)
    raw[1:3, 1:3, 1:3] = 1
    raw[3:5, 1:3, 1:3] = 2
    raw[1:3, 3:5, 1:3] = 3
    raw[3:5, 3:5, 1:3] = 4
    raw[2:4, 2:5, 3:7] = 5  # 18-voxel mandibular canal
    aff = np.eye(4, dtype=np.float64)
    vol = Volume(data=np.zeros(raw.shape, dtype=np.float32), affine=aff, spacing=(1.0, 1.0, 1.0), series_uid="SYN-R3")

    def _build_nii(vox_offset: float, extra_ext: bytes = b"") -> Path:
        hdr = bytearray(352)
        struct.pack_into("<i", hdr, 0, 348)
        struct.pack_into("<8h", hdr, 40, 3, raw.shape[2], raw.shape[1], raw.shape[0], 1, 1, 1, 1)
        struct.pack_into("<h", hdr, 70, 2)  # uint8
        struct.pack_into("<8f", hdr, 76, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
        struct.pack_into("<f", hdr, 108, vox_offset)
        struct.pack_into("<2h", hdr, 252, 0, 1)
        # LPS -> RAS (flip x, y) so _read_nifti1_labelmap maps back to identity LPS
        struct.pack_into("<4f", hdr, 280, -1.0, 0.0, 0.0, 0.0)
        struct.pack_into("<4f", hdr, 296, 0.0, -1.0, 0.0, 0.0)
        struct.pack_into("<4f", hdr, 312, 0.0, 0.0, 1.0, 0.0)
        hdr[344:348] = b"n+1\x00"
        out_p = tmp_path / f"vox_{str(vox_offset).replace('.', '_')}_{len(extra_ext)}.nii"
        out_p.write_bytes(bytes(hdr) + extra_ext + raw.tobytes(order="C"))
        return out_p

    # Reject single-file NIfTI-1 vox_offset < 352 and fractional offsets BEFORE reading or caching!
    for bad_off in (348.0, 351.0, 0.0, -4.0, 352.5):
        bad_p = _build_nii(bad_off)
        cache_bad = tmp_path / f"cache_bad_{bad_off}"
        conf_bad = seg_runner.SegRunnerConfig("cpu", "nnunet_cli", cache_bad, "SYN-R3")
        with pytest.raises(seg_runner.SegmentationError):
            seg_runner.run_segmentation(vol, conf_bad, runner_fn=lambda *_: seg_runner._read_nifti1_labelmap(bad_p)[0])
        assert not any(cache_bad.glob("*.npz")) if cache_bad.exists() else True

    # Valid vox_offset == 352 and vox_offset == 368 (with 16-byte NIfTI extension) match reference with 0 differing voxels
    for ok_off, ext in ((352.0, b""), (368.0, b"\x00" * 16)):
        ok_p = _build_nii(ok_off, ext)
        cache_ok = tmp_path / f"cache_ok_{int(ok_off)}"
        conf_ok = seg_runner.SegRunnerConfig("cpu", "nnunet_cli", cache_ok, "SYN-R3")
        res1 = seg_runner.run_segmentation(vol, conf_ok, runner_fn=lambda *_: seg_runner._read_nifti1_labelmap(ok_p)[0])
        canal = res1.labels["mandibular_canal"].data
        assert int(np.count_nonzero(canal != (raw == 5))) == 0
        assert seg_runner.run_segmentation(vol, conf_ok).from_cache is True


def test_r3_p1_2_ekb_single_snapshot_allowlist_blocks_toctou_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ivn.knowledge import store as kb_store

    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)
    kb = KnowledgeBase(tmp_path / "ekb_toctou.jsonl")
    rid = kb.record_proposal(case_ref="SYN-R3-TOCTOU", site_fdi=46, candidates=cands, result=res, config=cfg)

    other = "SYNTHETIC-REVIEWER-2"
    old = tmp_path / "allow.json"
    new = tmp_path / "new.json"
    old_bytes = json.dumps({"reviewers": [REVIEWER]}).encode("utf-8")
    old.write_bytes(old_bytes)
    new.write_bytes(json.dumps({"reviewers": [other]}).encode("utf-8"))
    link = tmp_path / "rotated.json"
    _make_symlink_or_skip(link, new)

    # Swap file to symlink IMMEDIATELY after single guarded read returns: authorization MUST still use hashed snapshot!
    orig_read = kb_store._read_regular_file_no_follow

    def _rotate_after_read(path: Path, *args: Any, **kwargs: Any) -> Any:
        out = orig_read(path, *args, **kwargs)
        if path == old and link.is_symlink():
            link.replace(old)
        return out

    monkeypatch.setattr(kb_store, "_read_regular_file_no_follow", _rotate_after_read)
    with pytest.raises(KnowledgeError):
        kb.record_review(
            rid,
            reviewer=other,
            reviewers_path=old,
            verdict="rejected_all",
            base_candidate_id=None,
            approved_plan=None,
            reasons={"_overall": {"code": "other", "text": "synthetic"}},
        )
    monkeypatch.setattr(kb_store, "_read_regular_file_no_follow", orig_read)
    assert kb.verify()[0] == 1

    # Fresh clean file: swapping AFTER single read while reviewer IS in original snapshot stores exact original hash
    old2 = tmp_path / "allow2.json"
    old2.write_bytes(old_bytes)
    link2 = tmp_path / "rotated2.json"
    _make_symlink_or_skip(link2, new)

    def _rotate_after_read2(path: Path, *args: Any, **kwargs: Any) -> Any:
        out = orig_read(path, *args, **kwargs)
        if path == old2 and link2.is_symlink():
            link2.replace(old2)
        return out

    monkeypatch.setattr(kb_store, "_read_regular_file_no_follow", _rotate_after_read2)
    kb.record_review(
        rid,
        reviewer=REVIEWER,
        reviewers_path=old2,
        verdict="rejected_all",
        base_candidate_id=None,
        approved_plan=None,
        reasons={"_overall": {"code": "other", "text": "synthetic"}},
    )
    monkeypatch.setattr(kb_store, "_read_regular_file_no_follow", orig_read)
    import hashlib

    row = kb.records()[-1]["review"]
    assert row["reviewer"] == REVIEWER
    assert row["reviewers_allowlist_path"] == "allow2.json"
    assert row["reviewers_allowlist_sha256"] == hashlib.sha256(old_bytes).hexdigest()
    assert kb.verify()[0] == 2


def test_r3_p1_3_ekb_rejects_unicode_line_separators_before_strip_and_splits_lf_only(tmp_path: Path) -> None:
    from ivn.knowledge import store as kb_store

    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)
    kb = KnowledgeBase(tmp_path / "ekb_ls.jsonl")
    rid = kb.record_proposal(case_ref="SYN-R3-LS", site_fdi=46, candidates=cands, result=res, config=cfg)
    kb.record_review(
        rid, reviewer=REVIEWER, verdict="accepted", base_candidate_id="A", approved_plan=cands[0].plan, reasons={}
    )

    for bad_note in ("check\u2028", "check\u2029", "\u2028check", "a\u2028b", "check\u0085", "check\r"):
        with pytest.raises(KnowledgeError):
            kb.record_followup(rid, by=REVIEWER, date="2026-12-17", outcome={"note": bad_note})

    # Ledger remains 100% intact and readable by both verify() and a fresh reader
    assert kb.verify()[0] == 2
    assert len(KnowledgeBase(kb.path).records()) == 1

    # Strict LF-only splitter never splits on U+2028 / U+2029
    lines = kb_store._split_jsonl_strict_lf('{"a":"x\u2028y"}\n{"b":"z\u2029w"}\n')
    assert lines == ['{"a":"x\u2028y"}', '{"b":"z\u2029w"}']


def test_r3_p1_4_p1_5_p2_1_p2_2_xnav_governance_units_pinned_preset_and_created_utc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ivn import nav_export as nav_mod

    vol = np.ones((4, 4, 4), dtype=np.int16)
    pkg_dir = tmp_path / "pkg"
    files = xce.export_xnav_research(
        pkg_dir,
        case_id="SYN-R3-XNAV",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
    )
    j_path = files[xce.XNAV_JSON_NAME]
    t_path = files[xce.XNAV_TAR_NAME]
    n_path = files[xce.NAV_PLAN_NAME]
    base = json.loads(j_path.read_text(encoding="utf-8"))
    bounds = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )

    def _repack(obj: dict[str, Any]) -> None:
        raw_j = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        j_path.write_bytes(raw_j)
        t_path.write_bytes(nav_mod.mininavident_style_tar({n_path.name: n_path.read_bytes(), j_path.name: raw_j}))

    # P1-4a: Contradictory clinical claim in preset source rejected BEFORE write
    claim = "APPROVED FOR CLINICAL SURGERY"
    p_claim = tmp_path / "preset_claim.json"
    preset_obj = json.loads(xce.PRESET_PATH.read_text(encoding="utf-8"))
    preset_obj["values"]["xnav.image_position_mm"]["source"] = claim
    p_claim.write_text(json.dumps(preset_obj), encoding="utf-8")
    bad_out = tmp_path / "should_not_write"
    with pytest.raises(NavExportError) as exc_claim:
        xce.export_xnav_research(
            bad_out,
            case_id="SYN-R3-XNAV",
            site_fdi=46,
            volume=vol,
            implant_id="IMP-46",
            platform_lps=(1.0, 2.0, 3.0),
            axis_lps=(0.0, 0.0, -1.0),
            diameter_mm=4.0,
            length_mm=10.0,
            preset_path=p_claim,
        )
    _assert_zero_echo(exc_claim, (claim,))
    assert not bad_out.exists()

    # P1-4b: Falsifying assumption, roundtrip_check.label, or requires_doctor_confirmation fails BOTH verifiers
    import copy as _copy

    for mut_obj, mut_key, mut_val in (
        ("image_position_assumption", "assumption", claim),
        ("image_position_assumption", "requires_doctor_confirmation", False),
        ("roundtrip_check", "label", claim),
    ):
        x_bad = _copy.deepcopy(base)
        x_bad[mut_obj][mut_key] = mut_val
        _repack(x_bad)
        with pytest.raises(NavExportError):
            xce.verify_xnav_research_package(pkg_dir)
        assert xce.verify_xnav_case_export_integrity(x_bad, **bounds).status == "FAIL"

    # P1-5: Wrong/missing unit ("cm", None, True, deleted) fails BOTH verifiers AND nav_export.xnav_roundtrip_report
    plan = nav_mod.read_nav_plan(n_path)
    for bad_unit in ("cm", "in", "MM", None, True, 1):
        x_unit = _copy.deepcopy(base)
        x_unit["navident_research"]["unit"] = bad_unit
        _repack(x_unit)
        with pytest.raises(NavExportError):
            xce.verify_xnav_research_package(pkg_dir)
        with pytest.raises(NavExportError):
            xce.verify_xnav_case_export_integrity(x_unit, **bounds)
        with pytest.raises(NavExportError):
            nav_mod.xnav_roundtrip_report(
                plan, x_unit, x_unit["navident_research"], image_position=x_unit["image_position_mm"]
            )
    x_del_unit = _copy.deepcopy(base)
    del x_del_unit["navident_research"]["unit"]
    _repack(x_del_unit)
    with pytest.raises(NavExportError):
        xce.verify_xnav_research_package(pkg_dir)
    with pytest.raises(NavExportError):
        xce.verify_xnav_case_export_integrity(x_del_unit, **bounds)

    # P2-1: Pinned boilerplate independent of mutable PRESET_PATH
    p_dossier = tmp_path / "preset_bad_dossier.json"
    bad_dossier = dict(json.loads(xce.PRESET_PATH.read_text(encoding="utf-8")), dossier="Nguyen Van A")
    p_dossier.write_text(json.dumps(bad_dossier), encoding="utf-8")
    with pytest.raises(NavExportError) as exc_cust:
        xce.load_xnav_image_position(p_dossier)
    _assert_zero_echo(exc_cust, ("Nguyen", "Van A"))
    monkeypatch.setattr(xce, "PRESET_PATH", p_dossier)
    with pytest.raises(NavExportError) as exc_def:
        xce.load_xnav_image_position()
    _assert_zero_echo(exc_def, ("Nguyen", "Van A"))

    # P2-2: Non-string created_utc rejected in standalone QC while None and valid UTC strings pass
    assert xce.verify_xnav_case_export_integrity(
        {**base, "provenance": {"created_utc": None}}, **bounds
    ).status == "PASS"
    assert xce.verify_xnav_case_export_integrity(
        {**base, "provenance": {"created_utc": "2024-02-29T00:00:00Z"}}, **bounds
    ).status == "PASS"
    for bad_utc in (False, True, 20102010, 3.14, ["2024-02-29T00:00:00Z"], {"ts": "2024-02-29T00:00:00Z"}):
        with pytest.raises(NavExportError):
            xce.verify_xnav_case_export_integrity({**base, "provenance": {"created_utc": bad_utc}}, **bounds)
        with pytest.raises(NavExportError):
            xce.verify_xnav_case_export_integrity(
                {**base, "provenance": {"created_utc": bad_utc}}, **bounds, require_phi_free=False
            )


def test_r3_p3_1_ekb_append_o1_fast_path_zero_quadratic_copies_and_tamper_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy as _copy
    from ivn.knowledge import store as kb_store

    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)

    # Assert ZERO quadratic event list deep-copies during sequential appends (8 and 16 proposals)
    for count in (8, 16):
        kb = KnowledgeBase(tmp_path / f"linear_{count}.jsonl")
        list_copies: list[int] = []
        real_deepcopy = _copy.deepcopy

        def _track_deepcopy(obj: Any, *args: Any, **kwargs: Any) -> Any:
            if type(obj) is list:
                list_copies.append(len(obj))
            return real_deepcopy(obj, *args, **kwargs)

        monkeypatch.setattr(kb_store.copy, "deepcopy", _track_deepcopy)
        for idx in range(count):
            kb.record_proposal(
                case_ref=f"SYN-LIN-{idx:02d}", site_fdi=46, candidates=cands, result=res, config=cfg
            )
        monkeypatch.setattr(kb_store.copy, "deepcopy", real_deepcopy)
        assert sum(list_copies) == 0, f"Expected 0 event copies on append, got {sum(list_copies)}"
        assert kb.verify()[0] == count

    # Independent verify(), records(), AND subsequent append still catch external 1-byte mid-file tampering
    kb_t = KnowledgeBase(tmp_path / "linear_16.jsonl")
    raw_lines = kb_t.path.read_text(encoding="utf-8").split("\n")
    raw_lines[0] = raw_lines[0].replace("SYN-LIN-00", "SYN-LIN-99", 1)
    kb_t.path.write_text("\n".join(raw_lines), encoding="utf-8")
    with pytest.raises(KnowledgeError):
        kb_t.verify()
    with pytest.raises(KnowledgeError):
        kb_t.records()
    with pytest.raises(KnowledgeError):
        kb_t.record_proposal(case_ref="SYN-LIN-AFTER", site_fdi=46, candidates=cands, result=res, config=cfg)


# =============================================================================
# R4 Regression Suite — Closes ALL 5 AUDIT_V2171R2 Findings (1 P0, 2 P1, 2 P2)
# =============================================================================

AUDIT_V2171R2_P0_1_NOTE_VECTORS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("đường dẫn duong van a", ("duong van a", "van a")),
    ("đường dẫn DuongVanA", ("DuongVanA",)),
    ("Đường bao máng duong van a", ("duong van a",)),
    ("Mài đỉnh múi mai dinh a", ("mai dinh a",)),
    ("01nguyen_gia_a", ("01nguyen_gia_a", "nguyen", "gia")),
    ("nguyen_quynh_a", ("nguyen_quynh_a", "nguyen", "quynh")),
    ("01nguyen_quynh_a", ("01nguyen_quynh_a", "nguyen", "quynh")),
    ("01nguyengiaa", ("01nguyengiaa", "nguyengiaa")),
    ("nguyenquynha", ("nguyenquynha",)),
    ("^John", ("^John", "John")),
    ("John^", ("John^", "John")),
    ("A^B", ("A^B",)),
    ("ghi chú ^John", ("^John", "John")),
    ("do thi lan", ("do thi lan", "lan")),
    ("le thu ha", ("le thu ha",)),
)

AUDIT_V2171R2_P0_1_ID_VECTORS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("01nguyen_gia_a", ("01nguyen_gia_a", "nguyen", "gia")),
    ("nguyen_quynh_a", ("nguyen_quynh_a", "nguyen", "quynh")),
    ("01nguyen_quynh_a", ("01nguyen_quynh_a", "nguyen", "quynh")),
    ("01nguyengiaa", ("01nguyengiaa",)),
    ("nguyenquynha", ("nguyenquynha",)),
    ("^John", ("^John", "John")),
    ("John^", ("John^", "John")),
    ("A^B", ("A^B",)),
)


AUDIT_V2171R3_JOINED_NAMES = tuple(
    (token, (token, "nguyen", "nguyễn"))
    for token in (
        "nguyengia_a", "01nguyenquynh_a", "nguyen_vana", "01nguyennhunga", "nguyễnnhunga",
        "NguyễnNhung-A", "01nguye\u0302\u0303n_nhu\u031bnga", "LEQUYNH_A", "phạm.nhunga", "bùihoàiAn",
        "01nguyengia", "01nguyenquynh", "01nguyenvan", "nguyengia01a", "nguyenvan_01",
        "01tranvan", "01phamthi",
    )
)


@pytest.mark.parametrize(("attack", "secrets"), AUDIT_V2171R2_P0_1_NOTE_VECTORS + AUDIT_V2171R3_JOINED_NAMES)
def test_r4_p0_1_scoped_vn_exemption_digit_prefix_surname_variants_and_caret_in_notes(
    tmp_path: Path, attack: str, secrets: Tuple[str, ...]
) -> None:
    # 1) EKB store.py (note + verify)
    kb = KnowledgeBase(tmp_path / "ekb_r4.jsonl")
    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)
    rid = kb.record_proposal(case_ref="SYN-R4-01", site_fdi=46, candidates=cands, result=res, config=cfg)
    kb.record_review(
        rid, reviewer=REVIEWER, verdict="accepted", base_candidate_id="A", approved_plan=cands[0].plan, reasons={}
    )
    with pytest.raises(KnowledgeError) as exc_kb:
        kb.record_followup(rid, by=REVIEWER, date="2026-12-17", outcome={"note": attack})
    _assert_zero_echo(exc_kb, secrets)
    assert kb.verify()[0] == 2

    # 2) real_setup.py (unlock JSON)
    u = _make_unlock_fixture()
    u["clinic_note"] = attack
    out_u = tmp_path / "unlock_r4.local.json"
    with pytest.raises(real_setup.SetupError) as exc_u:
        real_setup.save_unlock(u, path=out_u)
    _assert_zero_echo(exc_u, secrets)
    assert not out_u.exists()

    # 3) xnav_case_export.py (standalone QC + disk verifier)
    vol = np.ones((4, 4, 4), dtype=np.int16)
    pkg_dir = tmp_path / "pkg_r4"
    files = xce.export_xnav_research(
        pkg_dir,
        case_id="SYN-R4-01",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
    )
    xnav_obj = json.loads(files[xce.XNAV_JSON_NAME].read_text(encoding="utf-8"))
    xnav_obj["audit_note"] = attack
    bounds = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    with pytest.raises(NavExportError) as exc_qc:
        xce.verify_xnav_case_export_integrity(xnav_obj, **bounds)
    _assert_zero_echo(exc_qc, secrets)
    qc_soft = xce.verify_xnav_case_export_integrity(xnav_obj, **bounds, require_phi_free=False)
    assert qc_soft.phi_free is False and qc_soft.n_phi_findings >= 1

    from ivn import nav_export as nav_mod

    raw_j = (json.dumps(xnav_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    files[xce.XNAV_JSON_NAME].write_bytes(raw_j)
    files[xce.XNAV_TAR_NAME].write_bytes(
        nav_mod.mininavident_style_tar({xce.NAV_PLAN_NAME: files[xce.NAV_PLAN_NAME].read_bytes(), xce.XNAV_JSON_NAME: raw_j})
    )
    with pytest.raises(NavExportError) as exc_disk:
        xce.verify_xnav_research_package(pkg_dir)
    _assert_zero_echo(exc_disk, secrets)


@pytest.mark.parametrize(("attack", "secrets"), AUDIT_V2171R2_P0_1_ID_VECTORS + AUDIT_V2171R3_JOINED_NAMES)
def test_r4_p0_1_identifiers_blocked_across_ekb_xnav_and_mesh_qc_zero_echo(
    tmp_path: Path, attack: str, secrets: Tuple[str, ...]
) -> None:
    # 1) EKB case_ref
    kb = KnowledgeBase(tmp_path / "ekb_id.jsonl")
    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)
    with pytest.raises(KnowledgeError) as exc_kb:
        kb.record_proposal(case_ref=attack, site_fdi=46, candidates=cands, result=res, config=cfg)
    _assert_zero_echo(exc_kb, secrets)

    # 2) xnav_case_export case_id / implant_id
    vol = np.ones((4, 4, 4), dtype=np.int16)
    for idx, ov in enumerate(({"case_id": attack}, {"implant_id": attack})):
        out_dir = tmp_path / f"xnav_id_{idx}"
        kw: dict[str, Any] = dict(
            case_id="SYN-R4-ID",
            site_fdi=46,
            volume=vol,
            implant_id="IMP-46",
            platform_lps=(1.0, 2.0, 3.0),
            axis_lps=(0.0, 0.0, -1.0),
            diameter_mm=4.0,
            length_mm=10.0,
        )
        kw.update(ov)
        with pytest.raises(NavExportError) as exc_x:
            xce.export_xnav_research(out_dir, **kw)
        _assert_zero_echo(exc_x, secrets)
        assert not out_dir.exists()

    # 3) mesh_qc part_id
    v_box, f_box = _r2_cube_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    with pytest.raises(mesh_qc.MeshError) as exc_m:
        mesh_qc.evaluate_guide_printability_mesh_qc(
            v_box,
            f_box,
            min_edge_length_mm=0.5,
            max_aspect_ratio=10.0,
            min_wall_volume_mm3=10.0,
            check_self_intersections=False,
            part_id=attack,
        )
    _assert_zero_echo(exc_m, secrets)


def test_r4_p0_1_preserves_clean_pseudonymous_ids_and_vietnamese_technical_phrases() -> None:
    from ivn.phi_f06_guard import validate_clean_identifier, validate_pseudonymous_id

    for clean_id in ("CASE-001", "IMP-46-A", "IVN-2026-001", "R46", "FDI46", "IMP-46", "duong_kinh_mm", "QUAD_1", "SITE_ID_4"):
        assert validate_pseudonymous_id(clean_id, field_name="case_id") == clean_id
    for clean_note in (
        "đường dẫn mẫu",
        "Đường bao máng hướng dẫn",
        "Độ lệch góc trục răng 46",
        "Phản ánh hình học vỏ kín",
        "Lưu thành tệp mẫu",
        "Mài đỉnh múi",
        "Trần xoang hàm trên",
        "Tỉ lệ thu nhỏ ổn định",
        "bo sung do luong the tich ghep",
        "chuẩn",
        "chuẩn hóa tọa độ",
        "phản ánh",
        "domain",
        "out of valid domain",
        "phân đoạn CBCT",
        "đoạn xương hàm dưới",
        "hoàn thành kiểm tra",
        "chuyển đổi tọa độ",
        "phân giải lưới",
        "kiểm tra nghiêm ngặt",
        "lean mesh",
    ):
        assert validate_clean_identifier(clean_note, field_name="note") == clean_note


@pytest.mark.parametrize("relabel_v1", [False, True])
def test_r5_p1_1_seg_runner_upgrade_invalidates_stale_v1_shifted_cache(tmp_path: Path, relabel_v1: bool) -> None:
    assert seg_runner.CACHE_SCHEMA_VERSION == "seg_runner.v2"

    # Five-label fixture with 24-voxel mandibular canal (matching AUDIT_V2171R2 P1-1 repro)
    raw_ref = np.zeros((6, 6, 8), dtype=np.uint8)
    raw_ref[1:3, 1:3, 1:3] = 1
    raw_ref[3:5, 1:3, 1:3] = 2
    raw_ref[1:3, 3:5, 1:3] = 3
    raw_ref[3:5, 3:5, 1:3] = 4
    raw_ref[2:4, 2:5, 3:7] = 5  # 2 * 3 * 4 = 24 canal voxels
    assert int(np.count_nonzero(raw_ref == 5)) == 24

    aff = np.eye(4, dtype=np.float64)
    vol = Volume(data=np.zeros(raw_ref.shape, dtype=np.float32), affine=aff, spacing=(1.0, 1.0, 1.0), series_uid="SYN-R4-P11")

    # Simulate stale pre-fix seg_runner.v1 cache entry decoded from vox_offset=348 (4-byte shift -> 48 differing canal voxels!)
    shifted_raw = np.frombuffer(b"\x00\x00\x00\x00" + raw_ref.tobytes(order="C")[:-4], dtype=np.uint8).reshape(raw_ref.shape)
    assert int(np.count_nonzero((shifted_raw == 5) != (raw_ref == 5))) == 48

    cache_dir = tmp_path / "upgrade_cache"
    cfg = seg_runner.SegRunnerConfig("cpu", "nnunet_cli", cache_dir, "SYN-R4-P11")
    sha = seg_runner.compute_volume_hash(vol, model_version=cfg.model_version)
    v1_meta = {
        "schema_version": "seg_runner.v1",
        "review_status": seg_runner.REVIEW_STATUS_DRAFT_AI,
        "backend": cfg.backend,
        "model_version": cfg.model_version,
        "device_requested": "cpu",
        "device_used": "cpu",
        "input_sha256": sha,
        "series_sha256": seg_runner._series_hash(vol),
        "shape_kji": list(vol.data.shape),
        "label_ids": {str(k): v for k, v in seg_runner.DENTAL_SEGMENTATOR_LABELS.items()},
    }
    seg_runner._write_cache_atomic(cache_dir, sha, shifted_raw, aff, v1_meta)

    def _build_nii(vox_offset: float) -> Path:
        hdr = bytearray(352)
        struct.pack_into("<i", hdr, 0, 348)
        struct.pack_into("<8h", hdr, 40, 3, raw_ref.shape[2], raw_ref.shape[1], raw_ref.shape[0], 1, 1, 1, 1)
        struct.pack_into("<h", hdr, 70, 2)
        struct.pack_into("<8f", hdr, 76, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
        struct.pack_into("<f", hdr, 108, vox_offset)
        struct.pack_into("<2h", hdr, 252, 0, 1)
        struct.pack_into("<4f", hdr, 280, -1.0, 0.0, 0.0, 0.0)
        struct.pack_into("<4f", hdr, 296, 0.0, -1.0, 0.0, 0.0)
        struct.pack_into("<4f", hdr, 312, 0.0, 0.0, 1.0, 0.0)
        hdr[344:348] = b"n+1\x00"
        out_p = tmp_path / f"r4_vox_{int(vox_offset)}.nii"
        out_p.write_bytes(bytes(hdr) + raw_ref.tobytes(order="C"))
        return out_p

    # 1) Uncorrected offset=348 MUST invalidate stale v1 cache and fail closed (never return shifted v1!)
    nii_348 = _build_nii(348.0)
    with pytest.raises(seg_runner.SegmentationError):
        seg_runner.run_segmentation(vol, cfg, runner_fn=lambda *_: seg_runner._read_nifti1_labelmap(nii_348)[0])

    # 2) Corrected offset=352 invalidates stale v1 cache, recomputes with 0 differing canal voxels, and upgrades to v2!
    nii_352 = _build_nii(352.0)
    meta_p = cache_dir / f"{sha}.meta.json"
    if relabel_v1:
        # Even at the current key a metadata edit alone cannot promote a shifted archive.
        stale = json.loads(meta_p.read_text(encoding="utf-8"))
        stale["schema_version"] = "seg_runner.v2"
        meta_p.write_text(json.dumps(stale), encoding="utf-8")
        with pytest.raises(seg_runner.SegmentationError):
            seg_runner.run_segmentation(vol, cfg, runner_fn=lambda *_: seg_runner._read_nifti1_labelmap(nii_352)[0])
        stale["schema_version"] = "seg_runner.v1"
        meta_p.write_text(json.dumps(stale), encoding="utf-8")
    res_upgraded = seg_runner.run_segmentation(
        vol, cfg, runner_fn=lambda *_: seg_runner._read_nifti1_labelmap(nii_352)[0]
    )
    assert res_upgraded.from_cache is False
    assert res_upgraded.metadata["schema_version"] == "seg_runner.v2"
    assert set(res_upgraded.label_ids.keys()) == {1, 2, 3, 4, 5}
    assert int(np.count_nonzero(res_upgraded.labels["mandibular_canal"].data != (raw_ref == 5))) == 0

    # 3) Subsequent call hits upgraded v2 cache with 0 differing canal voxels
    res_hit = seg_runner.run_segmentation(
        vol, cfg, runner_fn=lambda *_: (_ for _ in ()).throw(AssertionError("v2 cache should hit"))
    )
    assert res_hit.from_cache is True
    assert res_hit.metadata["schema_version"] == "seg_runner.v2"
    assert int(np.count_nonzero(res_hit.labels["mandibular_canal"].data != (raw_ref == 5))) == 0

    # 4) Unknown/forged schema_version still fails closed
    bad_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    for version in ("seg_runner.v999", [], {}, None, True):
        meta_p.write_text(json.dumps(dict(bad_meta, schema_version=version)), encoding="utf-8")
        with pytest.raises(seg_runner.SegmentationError, match="schema_version"):
            seg_runner.run_segmentation(vol, cfg, runner_fn=lambda *_: raw_ref)
    for key in ("decoder_revision", "cache_sha256"):
        meta_p.write_text(json.dumps({**bad_meta, key: "0" * 64}), encoding="utf-8")
        with pytest.raises(seg_runner.SegmentationError):
            seg_runner.run_segmentation(vol, cfg, runner_fn=lambda *_: raw_ref)

    # 5) Stale 21b72d55 pre-revision-key cache relabeled to seg_runner.v2 MUST miss & recompute cleanly (0 diffs),
    # and a v2 cache whose .npz omits decoder_revision MUST fail closed even if meta digests are recomputed.
    legacy_dir = tmp_path / "legacy_21b72d55_cache"
    legacy_cfg = seg_runner.SegRunnerConfig("cpu", "nnunet_cli", legacy_dir, "SYN-R4-P11")
    legacy_key = seg_runner._volume_content_hash(vol, model_version=legacy_cfg.model_version)
    assert legacy_key != sha
    seg_runner._write_cache_atomic(
        legacy_dir,
        legacy_key,
        shifted_raw,
        aff,
        {**v1_meta, "input_sha256": legacy_key},
    )
    legacy_meta_p = legacy_dir / f"{legacy_key}.meta.json"
    relabeled_legacy = json.loads(legacy_meta_p.read_text(encoding="utf-8"))
    relabeled_legacy["schema_version"] = "seg_runner.v2"
    legacy_meta_p.write_text(json.dumps(relabeled_legacy), encoding="utf-8")
    res_from_legacy = seg_runner.run_segmentation(
        vol, legacy_cfg, runner_fn=lambda *_: seg_runner._read_nifti1_labelmap(nii_352)[0]
    )
    assert res_from_legacy.from_cache is False
    assert int(np.count_nonzero(res_from_legacy.labels["mandibular_canal"].data != (raw_ref == 5))) == 0

    # Tamper .npz on upgraded v2 entry to drop decoder_revision while re-signing meta digests -> fail closed!
    npz_v2 = legacy_dir / f"{res_from_legacy.input_sha256}.npz"
    meta_v2 = legacy_dir / f"{res_from_legacy.input_sha256}.meta.json"
    with npz_v2.open("wb") as fh:
        np.savez_compressed(fh, raw_labels=shifted_raw.astype(np.uint8), affine=aff)
    m_forged = json.loads(meta_v2.read_text(encoding="utf-8"))
    m_forged["npz_sha256"] = seg_runner._sha256_bytes(npz_v2.read_bytes())
    m_forged["raw_labels_sha256"] = seg_runner._sha256_array_le(shifted_raw.astype(np.uint8))
    m_forged["cache_sha256"] = seg_runner._cache_digest(
        "integrity", res_from_legacy.input_sha256, m_forged["npz_sha256"], m_forged["raw_labels_sha256"]
    )
    meta_v2.write_text(json.dumps(m_forged), encoding="utf-8")
    with pytest.raises(seg_runner.SegmentationError, match="decoder_revision"):
        seg_runner.run_segmentation(vol, legacy_cfg, runner_fn=lambda *_: raw_ref)


def test_r4_p1_4_xnav_controlled_assumption_and_shared_required_field_checks(tmp_path: Path) -> None:
    import copy as _copy
    from ivn import nav_export as nav_mod

    vol = np.ones((4, 4, 4), dtype=np.int16)
    base_preset = json.loads(xce.PRESET_PATH.read_text(encoding="utf-8"))

    # 1) Block "APPROVED FOR SURGERY", "CLINICALLY APPROVED", and case/phrase variants in preset source BEFORE write
    for bad_claim in (
        "APPROVED FOR SURGERY",
        "CLINICALLY APPROVED",
        "approved for surgery",
        "clinically approved",
        "CLEARED FOR SURGERY",
        "SURGICAL USE",
        "FDA CLEARED",
        "Clinical approval granted",
        "Surgical approval granted",
        "Surgical clearance granted",
        "Clinically ready",
    ):
        p_bad = tmp_path / f"preset_{abs(hash(bad_claim))}.json"
        obj = _copy.deepcopy(base_preset)
        obj["values"]["xnav.image_position_mm"]["source"] = bad_claim
        p_bad.write_text(json.dumps(obj), encoding="utf-8")
        out_dir = tmp_path / f"out_{abs(hash(bad_claim))}"
        with pytest.raises(NavExportError) as exc_cl:
            xce.export_xnav_research(
                out_dir,
                case_id="SYN-R4-P14",
                site_fdi=46,
                volume=vol,
                implant_id="IMP-46",
                platform_lps=(1.0, 2.0, 3.0),
                axis_lps=(0.0, 0.0, -1.0),
                diameter_mm=4.0,
                length_mm=10.0,
                preset_path=p_bad,
            )
        _assert_zero_echo(exc_cl, (bad_claim,))
        assert not out_dir.exists()

    # 2) Controlled research-only assumption text is emitted even when custom preset has arbitrary clean source prose
    p_custom = tmp_path / "preset_custom.json"
    obj_c = _copy.deepcopy(base_preset)
    obj_c["values"]["xnav.image_position_mm"]["source"] = "custom synthetic note"
    p_custom.write_text(json.dumps(obj_c), encoding="utf-8")
    pkg_dir = tmp_path / "pkg_controlled"
    files = xce.export_xnav_research(
        pkg_dir,
        case_id="SYN-R4-P14",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
        preset_path=p_custom,
    )
    assert xce.verify_xnav_research_package(pkg_dir)["passed"] is True
    base = json.loads(files[xce.XNAV_JSON_NAME].read_text(encoding="utf-8"))
    assert base["image_position_assumption"]["assumption"] == xce.IMAGE_POSITION_ASSUMPTION_TEXT
    assert "custom synthetic note" not in files[xce.XNAV_JSON_NAME].read_text(encoding="utf-8")
    assert b"custom synthetic note" not in files[xce.XNAV_TAR_NAME].read_bytes()

    bounds = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    assert xce.verify_xnav_case_export_integrity(base, **bounds).status == "PASS"

    def _repack(obj: dict[str, Any]) -> None:
        raw_j = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        files[xce.XNAV_JSON_NAME].write_bytes(raw_j)
        files[xce.XNAV_TAR_NAME].write_bytes(
            nav_mod.mininavident_style_tar(
                {xce.NAV_PLAN_NAME: files[xce.NAV_PLAN_NAME].read_bytes(), xce.XNAV_JSON_NAME: raw_j}
            )
        )

    # 3) Shared required-field checks: removing/tampering roundtrip_check.label, assumption, or confirmation fails BOTH verifiers!
    mutations = [
        lambda d: d["roundtrip_check"].pop("label"),
        lambda d: d["image_position_assumption"].pop("assumption"),
        lambda d: d["image_position_assumption"].__setitem__("assumption", ""),
        lambda d: d["image_position_assumption"].__setitem__("assumption", "APPROVED FOR SURGERY"),
        lambda d: d["image_position_assumption"].__setitem__("assumption", "CLINICALLY APPROVED"),
        lambda d: d["image_position_assumption"].__setitem__("assumption", "unmarked text"),
        lambda d: d["image_position_assumption"].pop("requires_doctor_confirmation"),
        lambda d: d["image_position_assumption"].__setitem__("requires_doctor_confirmation", False),
        lambda d: d.pop("roundtrip_check"),
        lambda d: d.pop("image_position_assumption"),
    ]
    for mutate in mutations:
        mut = _copy.deepcopy(base)
        mutate(mut)
        _repack(mut)
        with pytest.raises(NavExportError):
            xce.verify_xnav_research_package(pkg_dir)
        qc_mut = xce.verify_xnav_case_export_integrity(mut, **bounds)
        assert qc_mut.status == "FAIL" and qc_mut.schema_passed is False


@pytest.mark.parametrize("claim", ["Clinical approval granted", "Surgical approval granted"])
def test_r5_rejects_untrusted_preset_provenance(tmp_path: Path, claim: str) -> None:
    preset = json.loads(xce.PRESET_PATH.read_text(encoding="utf-8"))
    path = tmp_path / "preset.json"
    for source in (claim, {"label": "RESEARCH ONLY - " + claim}, {"label": "ESTIMATED"}, "unissued"):
        path.write_text(json.dumps(dict(preset, preset_source=source)), encoding="utf-8")
        with pytest.raises(NavExportError) as err:
            xce.load_xnav_image_position(path)
        _assert_zero_echo(err, (claim,))


@pytest.mark.parametrize("path,value", [
    ("label", None), ("image_position_mm", None), ("frame_status", None),
    ("implants", None),
    ("navident_research.label", None), ("navident_research.frame_status", None),
    ("navident_research.approval", None), ("navident_research.calibration", None),
    ("navident_research.calibration", {"device": "x"}), ("navident_research.implants", None),
    ("approval", None),
    ("roundtrip_check.status", None), ("roundtrip_check.passed", None),
    ("image_position_assumption.preset_source", None),
    ("image_position_assumption.preset_id", None),
    ("image_position_mm", [1, 2]), ("frame_status", "UNKNOWN"),
    ("image_position_assumption.assumption", "ESTIMATED - Clinical approval granted"),
    ("image_position_assumption.assumption", "ESTIMATED - Surgical approval granted"),
    ("image_position_assumption.assumption", "ESTIMATED - changed"),
    ("image_position_assumption.preset_source", "Clinical approval granted"),
    ("image_position_assumption.preset_source", "Surgical approval granted"),
    ("image_position_assumption.preset_source", {"label": "RESEARCH ONLY - Clinical approval granted"}),
    ("extra", [{"label": "ESTIMATED - Surgical clearance granted"}]),
    ("extra", {"metadata": ["Clinical approval granted"]}),
    ("extra", {"metadata": ["Surgery ready"]}),
    ("extra", {"note": "NOT FOR CLINICAL USE approved"}),
])
def test_r5_full_package_schema_at_all_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, value: Any
) -> None:
    params = dict(
        case_id="CASE-001", site_fdi=46, volume=np.ones((4, 4, 4), dtype=np.int16),
        implant_id="IMP-46-A", platform_lps=(1.0, 2.0, 3.0), axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0, length_mm=10.0,
    )
    dest = tmp_path / "package"
    files = xce.export_xnav_research(dest, **params)
    obj = json.loads(files[xce.XNAV_JSON_NAME].read_text(encoding="utf-8"))

    def mutate(payload: dict[str, Any]) -> None:
        *parents, key = path.split(".")
        for parent in parents:
            payload = payload[parent]
        if value is None:
            del payload[key]
        else:
            payload[key] = value

    mutate(obj)
    qc = xce.verify_xnav_case_export_integrity(
        obj, min_implant_length_mm=6, max_implant_length_mm=18,
        min_implant_diameter_mm=3, max_implant_diameter_mm=6,
    )
    assert qc.status == "FAIL" and not qc.schema_passed
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    files[xce.XNAV_JSON_NAME].write_bytes(raw)
    files[xce.XNAV_TAR_NAME].write_bytes(xce.N.mininavident_style_tar({
        xce.NAV_PLAN_NAME: files[xce.NAV_PLAN_NAME].read_bytes(), xce.XNAV_JSON_NAME: raw,
    }))
    with pytest.raises(NavExportError):
        xce.verify_xnav_research_package(dest)

    original = xce._xnav_assert_clean_payload
    injected = False

    def inject(payload: Any, **kwargs: Any) -> int:
        nonlocal injected
        if not injected and type(payload) is dict and "navident_research" in payload:
            mutate(payload)
            injected = True
        return original(payload, **kwargs)

    monkeypatch.setattr(xce, "_xnav_assert_clean_payload", inject)
    with pytest.raises(NavExportError):
        xce.export_xnav_research(tmp_path / "blocked", **params)
    assert injected and not (tmp_path / "blocked").exists()


def test_r4_p2_1_ekb_allowlist_provenance_path_bound_to_same_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from ivn.knowledge import store as kb_store

    cands, cfg = _sample_decision_bundle()
    res = decide(cands, cfg)
    kb = KnowledgeBase(tmp_path / "ekb_prov.jsonl")
    rid = kb.record_proposal(case_ref="SYN-R4-P21", site_fdi=46, candidates=cands, result=res, config=cfg)

    orig_allow = tmp_path / "original_allow.json"
    repl_allow = tmp_path / "replacement.json"
    orig_bytes = json.dumps({"reviewers": [REVIEWER]}).encode("utf-8")
    orig_allow.write_bytes(orig_bytes)
    repl_allow.write_bytes(json.dumps({"reviewers": ["SYNTHETIC-REVIEWER-OTHER"]}).encode("utf-8"))
    swap_link = tmp_path / "swap_link.json"
    _make_symlink_or_skip(swap_link, repl_allow)

    orig_read = kb_store._read_regular_file_no_follow

    def _swap_immediately_after_read(path: Path, *args: Any, **kwargs: Any) -> Any:
        out = orig_read(path, *args, **kwargs)
        if path == orig_allow and swap_link.is_symlink():
            swap_link.replace(orig_allow)
        return out

    monkeypatch.setattr(kb_store, "_read_regular_file_no_follow", _swap_immediately_after_read)
    kb.record_review(
        rid,
        reviewer=REVIEWER,
        reviewers_path=orig_allow,
        verdict="rejected_all",
        base_candidate_id=None,
        approved_plan=None,
        reasons={"_overall": {"code": "other", "text": "synthetic"}},
    )
    monkeypatch.setattr(kb_store, "_read_regular_file_no_follow", orig_read)

    row = kb.records()[-1]["review"]
    assert row["reviewers_allowlist_path"] == "original_allow.json"
    assert "replacement.json" not in row["reviewers_allowlist_path"]
    assert row["reviewers_allowlist_sha256"] == hashlib.sha256(orig_bytes).hexdigest()
    assert kb.verify()[0] == 2


def test_r4_p2_2_xnav_created_utc_validated_independently_of_require_phi_free(tmp_path: Path) -> None:
    vol = np.ones((4, 4, 4), dtype=np.int16)
    files = xce.export_xnav_research(
        tmp_path / "pkg_utc",
        case_id="SYN-R4-UTC",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(1.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
    )
    base = json.loads(files[xce.XNAV_JSON_NAME].read_text(encoding="utf-8"))
    bounds = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )

    # Invalid calendar date (2026-02-29), non-UTC offsets (+01:00, +07:00), naive, PHI, and non-strings
    # MUST be rejected unconditionally even when require_phi_free=False!
    for bad_utc in (
        "2026-02-29T12:00:00Z",
        "2026-02-28T12:00:00+01:00",
        "2026-01-01T10:00:00+07:00",
        "2026-02-30T00:00:00Z",
        "2026-02-28T12:00:00",
        "Nguyen Van A",
        False,
        12345,
        ["2026-02-28T12:00:00Z"],
        {"t": "2026-02-28T12:00:00Z"},
    ):
        for req_phi in (True, False):
            with pytest.raises(NavExportError) as exc_u:
                xce.verify_xnav_case_export_integrity(
                    {**base, "provenance": {"created_utc": bad_utc}},
                    **bounds,
                    require_phi_free=req_phi,
                )
            if isinstance(bad_utc, str):
                _assert_zero_echo(exc_u, (bad_utc,))

    # Valid strict UTC (Z and +00:00, including leap day 2024-02-29) and None pass under both policies
    for ok_utc in (None, "2024-02-29T12:00:00Z", "2026-02-28T12:00:00+00:00", "2026-12-17T03:00:00.123456Z"):
        for req_phi in (True, False):
            qc_ok = xce.verify_xnav_case_export_integrity(
                {**base, "provenance": {"created_utc": ok_utc}},
                **bounds,
                require_phi_free=req_phi,
            )
            assert qc_ok.status == "PASS" and qc_ok.schema_passed is True and qc_ok.phi_free is True

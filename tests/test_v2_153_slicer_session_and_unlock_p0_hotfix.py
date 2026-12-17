"""V2-153 regression & adversarial counterexample tests (XA-SLICER-LOGIC2, AUDIT_V2153 & AUDIT_V2153R).

Verifies all P0/P1/P2/P3 hotfixes cleanly on both `.venv` Python 3.14.6 and headless `PythonSlicer` 3.9.10:
- P0-5 & P3-2R2 (`real_unlock.py`): strict closed pathway enum, non-bool valid step index (`1..9`),
  and strict `RealFacts.__post_init__` field types (`set`/`frozenset`, `bool`, `str`).
- P0-6, P2-2R & P2-2R2 (`session_state.py`): `CADCommandStack.record(..., applied=True)`, `undo()`/`redo()`,
  and `save_session`/`load_session` keep `ReviewGraph` versions synchronized, reject reserved log notes
  (`"create"`, `"new version N"`, `"upstream X vN"`) on non-version transitions, and inspect version-bump
  provenance so clinician edits can NEVER bypass `user_edited=True, requires_doctor_confirmation=True`.
- P1-1, P1-1R, P2-1R & P2-1R2 (`session_state.py`, `real_unlock.py`, `real_unlock_editor.py`): strict 100%
  identical Python 3.9 & 3.14 ISO-8601 parsing (including catalog-only `RealUnlockEditor.save()` against
  existing `.12345Z`/`z` unlock files on disk).
- P1-4, P1-2R, P1-1R2 & P1-2R2 (`real_unlock.py`, `real_unlock_editor.py`, `session_state.py`): zero-echo
  multi-segment `_bundle_path` validation (`" "` and `"_"` joins), structural Vietnamese/ASCII Latin
  homoglyph blocking (`Ð`, `Ɖ`, `Ħ`, `Ʉ`, `Ⱨ`, `Ƥ`, etc.), punctuation F06 separators (`* ; ( ) [ ] { } = :`),
  and DICOM PS3.15 UIDs (`FrameOfReferenceUID`, `ClinicalTrialSubjectID`, `ClinicalTrialSubjectReadingID`).
- P1-3R & P1-3R2 (`real_unlock.py`): `OverflowError` on `10**400`, strict duplicate-key & non-finite JSON
  rejection (`object_pairs_hook` + `parse_constant` + `parse_float`), and symlink/`_TEMPLATE` rejection.
- P2-3R2 & P3-1R2 (`session_state.py`): non-clinic `manifest.json` symlink rejection, pre-strip `max_len`
  whitespace-padding defense, and `_number`/`_decode` `OverflowError` wrapping.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_EXT = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(REPO_ROOT), str(SLICER_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn  # noqa: E402
from ivn import real_setup as setup  # noqa: E402

import ImplantVNLib  # noqa: E402
from ImplantVNLib.logic import real_unlock as ru  # noqa: E402
from ImplantVNLib.logic import real_unlock_editor as rue  # noqa: E402
from ImplantVNLib.logic import session_state as ss  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402

ACTOR = "BAC-SI-TAI-MAY"
POSE_0 = EditPose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 10.0, None, "none")
POSE_1 = EditPose((5.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 10.0, None, "none")
POSE_2 = EditPose((8.0, 1.0, 0.0), (0.0, 0.0, 1.0), 4.0, 10.0, None, "none")


class _EvilStr(str):
    pass


class _EvilInt(int):
    pass


def _approved_sample() -> ru.ApprovedValues:
    keys = (
        "safety.min_implant_nerve_distance_mm",
        "safety.min_adjacent_tooth_distance_mm",
        "decision.min_bone_wall_effective_mm",
        "decision.bone_containment_ratio_min",
    )
    return ru.ApprovedValues(
        values={
            "safety.min_implant_nerve_distance_mm": 2.0,
            "safety.min_adjacent_tooth_distance_mm": 1.5,
            "decision.min_bone_wall_effective_mm": 1.5,
            "decision.bone_containment_ratio_min": 0.8,
        },
        provenance={k: {"approved_by": ACTOR, "approved_at": "2026-01-01T00:00:00Z"} for k in keys},
    )


def _session_fixture(tmp_path: Path) -> tuple[Path, Path]:
    bdir = tmp_path / "b1"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "manifest.json").write_text('{"sha256":{}}', encoding="utf-8")
    return bdir, tmp_path / "case.ivnsess.json"


# =============================================================================
# 0. In-worktree import & Python 3.9 AST hygiene
# =============================================================================


def test_in_worktree_imports_and_py39_ast() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(REPO_ROOT)
    for rel in (
        "slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py",
        "slicer/ImplantVN/ImplantVNLib/logic/real_unlock_editor.py",
        "slicer/ImplantVN/ImplantVNLib/logic/session_state.py",
        "tests/test_v2_153_slicer_session_and_unlock_p0_hotfix.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 9))


# =============================================================================
# 1. P0-5 (`real_unlock.py`): strict pathway & non-bool valid step index
# =============================================================================


@pytest.mark.parametrize(
    "bad_pathway",
    ["Mandible", "MAXILLA", "lower", "upper", "mandibl", "", " mandible", None, 1, True, _EvilStr("mandible")],
)
def test_p0_5_invalid_pathway_fails_closed_everywhere(bad_pathway: Any) -> None:
    ap = _approved_sample()
    with pytest.raises(ValueError):
        ru.keys_for_step(7, bad_pathway)
    with pytest.raises(ValueError):
        ru.constraints_from_approved(ap, bad_pathway)
    with pytest.raises(ValueError):
        ru.RealFacts(pathway=bad_pathway)
    # Even if a caller mutates facts.pathway after construction, missing_for_step still fails closed.
    facts = ru.RealFacts(pathway="mandible")
    facts.pathway = bad_pathway
    with pytest.raises(ValueError):
        ru.missing_for_step(7, ap, facts)


@pytest.mark.parametrize(
    "bad_step",
    [0, -1, 10, 99, True, False, "7", 4.0, None, _EvilInt(7)],
)
def test_p0_5_invalid_or_bool_step_fails_closed(bad_step: Any) -> None:
    ap = _approved_sample()
    facts = ru.RealFacts(pathway="mandible")
    with pytest.raises(ValueError):
        ru.keys_for_step(bad_step, "mandible")
    with pytest.raises(ValueError):
        ru.missing_for_step(bad_step, ap, facts)


def test_p0_5_valid_pathways_preserve_nerve_and_containment_gates() -> None:
    ap = _approved_sample()
    assert "safety.min_implant_nerve_distance_mm" in ru.keys_for_step(7, "mandible")
    assert "safety.min_implant_nerve_distance_mm" not in ru.keys_for_step(7, "maxilla")
    assert "decision.bone_containment_ratio_min" in ru.keys_for_step(8, "maxilla")
    assert "decision.bone_containment_ratio_min" not in ru.keys_for_step(8, "mandible")
    assert [c.id for c in ru.constraints_from_approved(ap, "mandible")] == [
        "C-NERVE-EFF",
        "C-ROOT-EFF",
        "C-WALL-EFF",
    ]
    assert [c.id for c in ru.constraints_from_approved(ap, "maxilla")] == [
        "C-ROOT-EFF",
        "C-WALL-EFF",
        "C-CONTAINMENT",
    ]
    # Valid pre-unlock steps 1..3 remain allowed with empty missing list.
    for s in (1, 2, 3):
        assert ru.missing_for_step(s, ap, ru.RealFacts(pathway="mandible")) == []


def test_p0_5_realfacts_rejects_bool_canal_points_and_approved_steps() -> None:
    with pytest.raises(ValueError):
        ru.RealFacts(canal_points=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ru.RealFacts(approved_steps=frozenset({True}))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ru.RealFacts(approved_steps=frozenset({10}))


# =============================================================================
# 2. P0-6 (`session_state.py`): ReviewGraph sync on applied=True & undo()/redo()
# =============================================================================


def test_p0_6_record_applied_true_invalidates_approved_implant_and_supersedes_downstream() -> None:
    gate = WorkflowGate(pathway="mandible")
    for step_idx in range(1, 10):
        gate.approve_step(step_idx, actor=ACTOR)
    assert gate.graph.a["implant_candidates"].state == "approved"
    assert gate.graph.a["implant_candidates"].version == 1

    stack = ss.CADCommandStack(ss.CADState(implant_pose=POSE_0), gate)
    updated = stack.record(ss.CADState(implant_pose=POSE_1), actor=ACTOR, applied=True)
    assert updated.implant_pose == POSE_1
    assert updated.user_edited is True
    assert updated.requires_doctor_confirmation is True
    assert gate.graph.a["implant_candidates"].state == "edited_by_clinician"
    assert gate.graph.a["implant_candidates"].version == 2
    for downstream in ("augmentation_plan", "approved_plan", "report_bundle"):
        assert gate.graph.a[downstream].state == "superseded"
    assert not gate.can_export_report()

    # A second unversioned applied=True mutation must ALSO advance version (2 -> 3).
    stack.record(ss.CADState(implant_pose=POSE_2), actor=ACTOR, applied=True)
    assert gate.graph.a["implant_candidates"].state == "edited_by_clinician"
    assert gate.graph.a["implant_candidates"].version == 3


def test_p0_6_record_applied_true_does_not_double_version_when_editor_already_versioned() -> None:
    gate = WorkflowGate(pathway="mandible")
    for step_idx in range(1, 8):
        gate.approve_step(step_idx, actor=ACTOR)
    stack = ss.CADCommandStack(ss.CADState(implant_pose=POSE_0), gate)

    # Simulate PlacementEditor versioning ReviewGraph before record(..., applied=True)
    gate.record_placement_edit("implant_candidates", ACTOR)
    assert gate.graph.a["implant_candidates"].version == 2
    stack.record(ss.CADState(implant_pose=POSE_1), actor=ACTOR, applied=True)
    assert gate.graph.a["implant_candidates"].state == "edited_by_clinician"
    assert gate.graph.a["implant_candidates"].version == 2  # no duplicate bump


def test_p0_6_undo_and_redo_never_clear_doctor_confirmation_or_user_edited() -> None:
    gate = WorkflowGate(pathway="mandible")
    base = ss.CADState(implant_pose=POSE_0, user_edited=False, requires_doctor_confirmation=False)
    stack = ss.CADCommandStack(base, gate)
    stack.record(ss.CADState(implant_pose=POSE_1), actor=ACTOR, applied=False)

    undone = stack.undo(actor=ACTOR)
    assert undone is not None
    assert undone.implant_pose == POSE_0
    assert undone.user_edited is True
    assert undone.requires_doctor_confirmation is True
    assert gate.graph.a["implant_candidates"].state == "edited_by_clinician"
    assert gate.graph.a["implant_candidates"].version == 3

    redone = stack.redo(actor=ACTOR)
    assert redone is not None
    assert redone.implant_pose == POSE_1
    assert redone.user_edited is True
    assert redone.requires_doctor_confirmation is True
    assert gate.graph.a["implant_candidates"].version == 4


# =============================================================================
# 3. P1-1 (`session_state.py`, `real_unlock.py`): Python 3.9/3.14 ISO-8601 parity
# =============================================================================


@pytest.mark.parametrize(
    "ts",
    [
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:00:00z",
        "2026-01-01T12:00:00.1Z",
        "2026-01-01T12:00:00.12345Z",
        "2026-01-01T12:00:00.123456789+07:00",
        "2026-12-16T17:45:41.123456+00:00",
    ],
)
def test_p1_1_iso_z_and_fractional_timestamps_accepted_on_py39_and_py314(ts: str) -> None:
    ev = ss._event(
        {
            "t": ts,
            "artifact": "case_intake",
            "from": None,
            "to": "draft_ai",
            "by": "system",
            "note": "create",
        }
    )
    assert ev["t"] == ts
    assert ru._parse_when(ts) is True


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-01-01T00:00:00",        # missing timezone
        "2026-02-29T00:00:00Z",       # non-leap year Feb 29
        "2026-13-01T00:00:00Z",       # invalid month
        "20260101T000000Z",           # compact basic ISO
        "not-a-timestamp",
        "",
    ],
)
def test_p1_1_session_event_rejects_invalid_or_naive_timestamps(bad_ts: str) -> None:
    with pytest.raises(ss.SessionStateError):
        ss._event(
            {
                "t": bad_ts,
                "artifact": "case_intake",
                "from": None,
                "to": "draft_ai",
                "by": "system",
                "note": "create",
            }
        )


@pytest.mark.parametrize(
    "bad_when",
    [None, "", "   ", True, 20261214, "20261214", "2026-02-29", "2026-13-01", "2026/12/14", "not-ISO", _EvilStr("2026-01-01")],
)
def test_p1_1_real_unlock_parse_when_rejects_malformed(bad_when: Any) -> None:
    assert ru._parse_when(bad_when) is False


def test_p1_1_real_unlock_parse_when_accepts_date_and_z_datetime() -> None:
    for ok in ("2026-01-01", "2026-01-01T12:00:00", "2026-01-01T12:00:00Z", "2026-01-01T12:00:00.12345Z"):
        assert ru._parse_when(ok) is True


def test_p1_1_load_session_end_to_end_with_z_timestamps(tmp_path: Path) -> None:
    _bdir, out_p = _session_fixture(tmp_path)
    gate = WorkflowGate(pathway="mandible")
    gate.approve_step(1, actor=ACTOR)
    ss.save_session(
        out_p,
        ss.SessionState(
            case_id="IVN-Z-TS-001",
            data_kind="REAL_ANONYMIZED_CBCT",
            bundle_ref="b1",
            gate=gate,
            cad=ss.CADState(),
        ),
    )
    raw = json.loads(out_p.read_text(encoding="utf-8"))
    del raw["content_sha256"]
    for idx, ev in enumerate(raw["gate"]["log"]):
        ev["t"] = "2026-01-01T00:00:00Z" if idx % 2 == 0 else "2026-01-01T12:00:00.12345Z"
    encoded = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raw["content_sha256"] = hashlib.sha256(encoded).hexdigest()
    out_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    reloaded = ss.load_session(out_p)
    assert reloaded.case_id == "IVN-Z-TS-001"
    assert reloaded.gate.graph.log[0]["t"] == "2026-01-01T00:00:00Z"
    assert reloaded.gate.graph.a["case_intake"].state == "approved"


# =============================================================================
# 4. P1-4 (`real_unlock`, `real_unlock_editor`, `session_state`): 0-echo PHI/F06/path
# =============================================================================


def test_p1_4_real_unlock_zero_echo_phi_and_paths_while_preserving_clean_reviewer_id(tmp_path: Path) -> None:
    win_path = "C:" + chr(92) + "Patients" + chr(92) + "Nguyen.json"
    p_unl = tmp_path / "real_case_unlock.local.json"
    p_unl.write_text(
        json.dumps(
            {
                "preset_source": "REAL_CASE_UNLOCK_APPROVED",
                "thresholds": [
                    {"key": "PatientName=NguyenVanA", "approved_value": 2.0},
                    {
                        "key": "safety.min_implant_nerve_distance_mm",
                        "approved_value": 2.0,
                        "approved_by": "Patient: Nguyen Van A",
                        "approved_at": "2026-01-01T00:00:00Z",
                    },
                    {
                        "key": "safety.min_adjacent_tooth_distance_mm",
                        "approved_value": 1.5,
                        "approved_by": win_path,
                        "approved_at": "2026-01-01T00:00:00Z",
                    },
                    {
                        "key": "measurement.min_wall_mm",
                        "approved_value": 1.5,
                        "approved_by": "Dr-Khong-Co",
                        "approved_at": "2026-01-01T00:00:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = ru.load_approved_values(p_unl)
    dump = json.dumps(loaded.rejected, ensure_ascii=False)
    for secret in ("PatientName", "NguyenVanA", "Nguyen Van A", "Patients", "Nguyen.json"):
        assert secret not in dump
    assert "Dr-Khong-Co" in loaded.rejected["measurement.min_wall_mm"]


def test_p1_4_price_list_status_does_not_echo_raw_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad_price = tmp_path / "price_Patient_NguyenVanA.json"
    bad_price.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setenv(ru.ENV_PRICE_FILE, str(bad_price))
    res, reason = ru.price_list_status()
    assert res is None
    assert "JSONDecodeError" in reason
    assert str(tmp_path) not in reason
    assert "NguyenVanA" not in reason


def test_p1_4_real_unlock_editor_hides_host_paths_and_phi_in_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(tmp_path / "targets" / "cat.json"))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(tmp_path / "targets" / "unlock.json"))
    ed = rue.RealUnlockEditor()

    # 1. Directory passed -> OSError (IsADirectoryError) must NEVER echo full host path
    ed.load("unlock", tmp_path)
    details_os = " ".join(c.detail for c in ed._checks["unlock"])
    assert str(tmp_path) not in details_os
    assert "IsADirectoryError" in details_os

    # 2. Malicious approved_by PHI -> must NEVER echo 'Patient: Nguyen Van A'
    tpl = json.loads(setup.TEMPLATE.read_text(encoding="utf-8"))
    tpl["preset_source"] = "REAL_CASE_UNLOCK_APPROVED"
    for row in tpl["thresholds"]:
        row["approved_value"] = (
            3
            if row["key"] in ("registration.min_landmark_pairs", "registration.min_reference_teeth")
            else (0.5 if ru._KIND[row["key"]] == "ratio" else 2.0)
        )
        row["approved_at"] = "2026-01-01T00:00:00Z"
        row["approved_by"] = "Patient: Nguyen Van A"
    p_phi = tmp_path / "u_phi.json"
    p_phi.write_text(json.dumps(tpl), encoding="utf-8")
    ed.load("unlock", p_phi)
    details_phi = " ".join(c.detail for c in ed._checks["unlock"])
    assert "Patient" not in details_phi
    assert "Nguyen Van A" not in details_phi
    assert not ed.can_save()


def test_p1_4_session_state_blocks_phi_case_id_and_sanitizes_phi_f06_notes(tmp_path: Path) -> None:
    _bdir, out_p = _session_fixture(tmp_path)
    g = WorkflowGate(pathway="mandible")
    g.approve_step(1, actor=ACTOR, note="Patient Nguyen Van A, 850 HU, D2 cortical, Độ xám 850")
    g.set_intake_blocked(["MRN: 88991 · C:" + chr(92) + "Patients" + chr(92) + "case1"])

    # 1. PHI/F06 in case_id MUST fail closed (0 files written, 0 echo in exception)
    for bad_case_id in ("PatientName_NguyenVanA_MRN88991", "CASE_HU_850", "CASE_D2_BONE", "CASE_DO_XAM_850"):
        st_bad = ss.SessionState(
            case_id=bad_case_id,
            data_kind="REAL_ANONYMIZED_CBCT",
            bundle_ref="b1",
            gate=g,
            cad=ss.CADState(),
        )
        with pytest.raises(ss.SessionStateError) as exc_info:
            ss.save_session(out_p, st_bad)
        assert bad_case_id not in str(exc_info.value)
    assert not out_p.exists()

    # 2. Clean case_id saves cleanly AND redacts PHI/F06/path notes & intake reasons in persisted JSON
    st_ok = ss.SessionState(
        case_id="IVN-REAL-LOWER-001",
        data_kind="REAL_ANONYMIZED_CBCT",
        bundle_ref="b1",
        gate=g,
        cad=ss.CADState(),
    )
    ss.save_session(out_p, st_ok)
    saved_txt = out_p.read_text(encoding="utf-8")
    for secret in ("Nguyen Van A", "850 HU", "cortical", "Độ xám", "MRN", "88991", "Patients"):
        assert secret not in saved_txt

    # 3. Reloading verifies checksum and preserves intake block + approved step 1
    reloaded = ss.load_session(out_p)
    assert reloaded.case_id == "IVN-REAL-LOWER-001"
    assert reloaded.gate.is_intake_blocked
    assert reloaded.gate.graph.a["case_intake"].state == "approved"

    # 4. Tampered JSON with re-hashed PHI note must be rejected fail-closed on load_session
    raw = json.loads(saved_txt)
    del raw["content_sha256"]
    raw["gate"]["log"][-1]["note"] = "Patient Nguyen Van A 850 H\u00b7U"
    encoded = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raw["content_sha256"] = hashlib.sha256(encoded).hexdigest()
    out_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ss.SessionStateError):
        ss.load_session(out_p)


# =============================================================================
# 5. AUDIT_V2153 P1-1R, P1-2R, P1-3R, P2-1R, P2-2R regression counterexamples
# =============================================================================


@pytest.mark.parametrize(
    "bad_iso",
    [
        "2026-01-01T24:00:00Z",          # hour 24 (accepted on raw Py3.14, rejected on Py3.9)
        "2026-01-01T12:00.123Z",         # fractional minutes without :SS (accepted on raw Py3.9, rejected on Py3.14)
        "2026-01-01T12:00Z",             # missing :SS
        "2026-01-01T00:00:00+00:60",     # invalid tz offset minute 60
        "2026-01-01T00:00:00-00:60",     # invalid negative tz offset minute 60
        "2026-01-01T00:00:00+24:00",     # invalid tz offset hour 24
        "2026-01-01T00:60:00Z",          # invalid minute 60
        "2026-01-01T00:00:60Z",          # invalid second 60
        "\xa02026-01-01T00:00:00Z",      # leading NBSP
        "2026-01-01T00:00:00Z\xa0",      # trailing NBSP
        " 2026-01-01T00:00:00Z",         # leading ASCII space
        "2026-01-01T00:00:00Z ",         # trailing ASCII space
        "\t2026-01-01T00:00:00Z",        # leading tab
        "2026-01-01T00:00:00Z\n",        # trailing newline
        "2026-01-01 00:00:00Z",          # space separator instead of T
        "\u0662\u0660\u0662\u0666-01-01T00:00:00Z",  # non-ASCII Arabic-Indic digits
        _EvilStr("2026-01-01T00:00:00Z"),
    ],
)
def test_p1_1r_strict_iso_rejects_py39_py314_divergences_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_iso: Any
) -> None:
    with pytest.raises(ss.SessionStateError):
        ss._parse_iso_tz_timestamp(bad_iso)
    assert ru._parse_when(bad_iso) is False

    # Also verify load_approved_values and RealUnlockEditor both reject bad_iso deterministically
    if type(bad_iso) is str:
        monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(tmp_path / "t" / "cat.local.json"))
        monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(tmp_path / "t" / "unlock.local.json"))
        tpl = json.loads(setup.TEMPLATE.read_text(encoding="utf-8"))
        tpl["preset_source"] = "REAL_CASE_UNLOCK_APPROVED"
        for row in tpl["thresholds"]:
            row["approved_value"] = (
                3
                if row["key"] in ("registration.min_landmark_pairs", "registration.min_reference_teeth")
                else (
                    -400.0
                    if row["key"] == "sinus.air_threshold"
                    else (0.5 if ru._KIND[row["key"]] == "ratio" else 2.0)
                )
            )
            row["approved_at"] = bad_iso
            row["approved_by"] = ACTOR
        p_unl = tmp_path / "bad_iso_unlock.local.json"
        p_unl.write_text(json.dumps(tpl, ensure_ascii=False), encoding="utf-8")

        loaded = ru.load_approved_values(p_unl)
        assert loaded.values == {}
        assert len(loaded.rejected) == len(ru.KNOWN_KEYS)
        assert all("approved_at" in why for why in loaded.rejected.values())

        ed = rue.RealUnlockEditor()
        ed.load("unlock", p_unl)
        assert all(c.status == "Lỗi" and "approved_at" in c.detail for c in ed._checks["unlock"])
        assert not ed.can_save()


@pytest.mark.parametrize(
    "bad_bundle_ref",
    [
        "PatientName_NguyenVanA_MRN88991",
        "bundles/PatientName_NguyenVanA_MRN88991",
        "RequestedProcedureID-Q7",
        "AdmissionID-Q7",
        "chi_so_xam_850",
        "do_xam_850",
        "CASE_HU_850",
        "CASE_D2_BONE",
    ],
)
def test_p1_2r_bundle_ref_blocks_phi_and_f06_with_zero_echo(tmp_path: Path, bad_bundle_ref: str) -> None:
    # Create matching directory on disk to prove _bundle_path rejects on metadata guard, not missing dir
    bad_dir = tmp_path / bad_bundle_ref
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "manifest.json").write_text('{"sha256":{}}', encoding="utf-8")
    out_p = tmp_path / "phi_ref.ivnsess.json"

    with pytest.raises(ss.SessionStateError) as exc_ref:
        ss.bundle_reference(out_p, bad_dir)
    leaf = bad_bundle_ref.split("/")[-1]
    assert leaf not in str(exc_ref.value)

    st_bad = ss.SessionState(
        case_id="IVN-CLEAN-001",
        data_kind="REAL_ANONYMIZED_CBCT",
        bundle_ref=bad_bundle_ref,
        gate=WorkflowGate(pathway="mandible"),
        cad=ss.CADState(),
    )
    with pytest.raises(ss.SessionStateError) as exc_save:
        ss.save_session(out_p, st_bad)
    assert leaf not in str(exc_save.value)
    assert not out_p.exists()

    # Also verify tampered + re-hashed session file with PHI bundle_ref fails closed on load_session
    clean_dir = tmp_path / "b_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / "manifest.json").write_text('{"sha256":{}}', encoding="utf-8")
    ss.save_session(out_p, replace(st_bad, bundle_ref="b_clean"))
    raw = json.loads(out_p.read_text(encoding="utf-8"))
    del raw["content_sha256"]
    raw["bundle_ref"] = bad_bundle_ref
    raw["content_sha256"] = hashlib.sha256(
        json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    out_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ss.SessionStateError) as exc_load:
        ss.load_session(out_p)
    assert leaf not in str(exc_load.value)


@pytest.mark.parametrize(
    ("secret_payload", "forbidden_marker"),
    [
        ("RequestedProcedureID-Q7", "RequestedProcedureID"),
        ("AdmissionID-Q7", "AdmissionID"),
        ("Độ xám 850", "xám"),
        ("giá trị xám 850", "xám"),
        ("chỉ số xám 850", "xám"),
        ("chi_so_xam_850", "chi_so_xam"),
        ("850 H=U", "H=U"),
        ("H=U_850", "H=U"),
        ("D=2", "D=2"),
        ("G=V_850", "G=V"),
        ("\u1d18atientName-Q7", "\u1d18atientName"),
        ("\u029c\u1d1c_850", "\u029c\u1d1c"),
        ("\u1d05\u1d0f\u0299_1990", "\u1d05\u1d0f\u0299"),
    ],
)
def test_p1_2r_all_13_phi_f06_smallcaps_equals_leaks_blocked_zero_echo(
    tmp_path: Path, secret_payload: str, forbidden_marker: str
) -> None:
    # 1. session_state._is_clean_metadata_text & _portable_text
    assert ss._is_clean_metadata_text(secret_payload) is False
    redacted_meta = ss._portable_text(secret_payload)
    assert secret_payload not in redacted_meta
    assert forbidden_marker not in redacted_meta

    # 2. real_unlock._is_safe_technical_token & load_approved_values
    assert ru._is_safe_technical_token(secret_payload) is False
    p_unl = tmp_path / "probe_unlock.local.json"
    p_unl.write_text(
        json.dumps(
            {
                "preset_source": "REAL_CASE_UNLOCK_APPROVED",
                "thresholds": [
                    {
                        "key": "safety.min_implant_nerve_distance_mm",
                        "approved_value": 2.0,
                        "approved_by": secret_payload,
                        "approved_at": "2026-01-01T00:00:00Z",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = ru.load_approved_values(p_unl)
    reject_msg = loaded.rejected["safety.min_implant_nerve_distance_mm"]
    assert secret_payload not in reject_msg
    assert forbidden_marker not in reject_msg

    # 3. real_unlock_editor._sanitize_ui_detail (both unquoted & quoted)
    for ui_msg in (
        secret_payload,
        f"Lỗi cấu hình: {secret_payload}",
        f"người duyệt '{secret_payload}' không có trong danh sách người duyệt (config/reviewers.json)",
    ):
        sanitized = rue._sanitize_ui_detail(ui_msg)
        assert secret_payload not in sanitized
        assert forbidden_marker not in sanitized


def test_p1_2r_clean_vietnamese_and_technical_tokens_still_pass() -> None:
    clean_vn = "Hàm dưới: răng 46"
    assert ss._is_clean_metadata_text(clean_vn) is True
    assert ss._text(clean_vn) == clean_vn
    assert ss._portable_text(clean_vn) == clean_vn
    assert rue._sanitize_ui_detail(clean_vn) == clean_vn
    assert rue._sanitize_ui_detail("Đơn vị phải là xám") == "Đơn vị phải là xám"
    assert ru._is_safe_technical_token("Dr-Khong-Co") is True
    assert ss._identifier("BLT.2-std_v1") == "BLT.2-std_v1"


def test_p1_3r_overflow_approved_value_fails_closed_without_crash(tmp_path: Path) -> None:
    huge_pos = 10**400
    huge_neg = -(10**400)
    for key in ru.KNOWN_KEYS:
        assert ru._check_value(key, huge_pos) == (None, "approved_value phải hữu hạn")
        assert ru._check_value(key, huge_neg) == (None, "approved_value phải hữu hạn")

    p_unl = tmp_path / "overflow_unlock.local.json"
    p_unl.write_text(
        json.dumps(
            {
                "preset_source": "REAL_CASE_UNLOCK_APPROVED",
                "thresholds": [
                    {
                        "key": "safety.min_implant_nerve_distance_mm",
                        "approved_value": huge_pos,
                        "approved_by": ACTOR,
                        "approved_at": "2026-01-01T00:00:00Z",
                    },
                    {
                        "key": "sinus.air_threshold",
                        "approved_value": huge_neg,
                        "approved_by": ACTOR,
                        "approved_at": "2026-01-01T00:00:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = ru.load_approved_values(p_unl)
    assert loaded.error == ""
    assert loaded.values == {}
    assert loaded.rejected["safety.min_implant_nerve_distance_mm"] == "approved_value phải hữu hạn"
    assert loaded.rejected["sinus.air_threshold"] == "approved_value phải hữu hạn"


@pytest.mark.parametrize(
    "frac_ts",
    [
        "2026-01-01T12:00:00.12345Z",
        "2026-01-01T12:00:00.1Z",
        "2026-01-01T12:00:00.123456789Z",
        "2026-01-01T12:00:00.12345z",
    ],
)
def test_p2_1r_real_unlock_editor_accepts_5_digit_fractional_z_on_py39_and_py314(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frac_ts: str
) -> None:
    cat_target = tmp_path / "local" / "real_catalog.local.json"
    unl_target = tmp_path / "local" / "real_case_unlock.local.json"
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(cat_target))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(unl_target))

    cat_payload = {
        "manufacturer": "Fixture",
        "system": "A",
        "source_note": "Tài liệu thử",
        "units": "mm",
        "catalog_version": "1",
        "items": [
            {
                "manufacturer": "Fixture",
                "model": "M",
                "ref": "I",
                "kind": "standard",
                "platform": "P",
                "diameter_mm": 4.0,
                "length_mm": 10.0,
                "apex_diameter_mm": 3.0,
            }
        ],
        "components": [
            {
                "component": "drill_sleeve",
                "ref": "S",
                "inner_diameter_mm": 4.0,
                "outer_diameter_mm": 5.0,
                "height_mm": 3.0,
                "offset_mm": 0.0,
            }
        ],
        "drill_kit": {
            "kit_ref": "K",
            "compatible_implant_refs": ["I"],
            "drill_tip_length_mm": 1.25,
            "available_drill_lengths_mm": [18.0, 26.0],
            "handpiece": {"kit_ref": "K", "ref": "H", "short_mm": 10.0, "long_mm": 12.0, "source": "Fixture"},
        },
    }
    overrides = {
        "registration.min_icp_fitness": 0.55,
        "registration.min_landmark_pairs": 4,
        "registration.min_landmark_spread_ratio": 0.12,
        "registration.max_scale_deviation": 0.05,
        "registration.min_reference_teeth": 3,
        "sinus.air_threshold": -400.0,
        "sinus.bone_threshold": 0.0,
        "safety.drill_tip_length_mm": 1.25,
        "decision.bone_containment_ratio_min": 0.9,
    }
    unl_payload = {
        "preset_source": setup.APPROVED_SOURCE,
        "thresholds": [
            {
                "key": key,
                "approved_value": overrides.get(key, 1.5),
                "approved_at": frac_ts,
                "approved_by": ACTOR,
            }
            for key in ru.KNOWN_KEYS
        ],
    }
    cat_src = tmp_path / "src_cat.json"
    unl_src = tmp_path / "src_unl.json"
    cat_src.write_text(json.dumps(cat_payload, ensure_ascii=False), encoding="utf-8")
    unl_src.write_text(json.dumps(unl_payload, ensure_ascii=False), encoding="utf-8")

    ed = rue.RealUnlockEditor()
    ed.load("catalog", cat_src)
    ed.load("unlock", unl_src)
    assert all(c.status == "Hợp lệ" for c in ed.checks())
    assert ed.can_save() is True
    ed.save()

    loaded = ru.load_approved_values(unl_target)
    assert loaded.error == ""
    assert loaded.rejected == {}
    assert len(loaded.values) == len(ru.KNOWN_KEYS)


@pytest.mark.parametrize(
    ("user_edited", "requires_doc"),
    [
        (False, False),
        (True, False),
        (False, True),
    ],
)
def test_p2_2r_edited_by_clinician_requires_user_edited_and_doctor_confirmation_on_save_and_load(
    tmp_path: Path, user_edited: bool, requires_doc: bool
) -> None:
    _bdir, out_p = _session_fixture(tmp_path)
    gate = WorkflowGate(pathway="mandible")
    gate.mark_clinician_edited("implant_candidates", ACTOR, note="Hàm dưới: răng 46")
    assert gate.graph.a["implant_candidates"].state == "edited_by_clinician"

    # 1. save_session with missing CAD confirmation flags MUST fail closed (0 files written)
    bad_state = ss.SessionState(
        case_id="IVN-P2-2R-001",
        data_kind="REAL_ANONYMIZED_CBCT",
        bundle_ref="b1",
        gate=gate,
        cad=ss.CADState(implant_pose=POSE_1, user_edited=user_edited, requires_doctor_confirmation=requires_doc),
    )
    with pytest.raises(ss.SessionStateError):
        ss.save_session(out_p, bad_state)
    assert not out_p.exists()

    # 2. Valid flags save cleanly
    good_state = replace(
        bad_state,
        cad=ss.CADState(implant_pose=POSE_1, user_edited=True, requires_doctor_confirmation=True),
    )
    ss.save_session(out_p, good_state)
    loaded = ss.load_session(out_p)
    assert loaded.cad.user_edited is True
    assert loaded.cad.requires_doctor_confirmation is True

    # 3. Tampered + re-hashed session file clearing either flag MUST fail closed on load_session
    raw = json.loads(out_p.read_text(encoding="utf-8"))
    del raw["content_sha256"]
    raw["cad"]["user_edited"] = user_edited
    raw["cad"]["requires_doctor_confirmation"] = requires_doc
    raw["content_sha256"] = hashlib.sha256(
        json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    out_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ss.SessionStateError):
        ss.load_session(out_p)
    out_p.unlink()


# =============================================================================
# 6. AUDIT_V2153R P1-1R2..P1-3R2, P2-1R2..P2-3R2, P3-1R2..P3-2R2 regressions
# =============================================================================


@pytest.mark.parametrize(
    "multi_seg_ref",
    [
        "benh/nhan/NguyenVanA",
        "ho/va/ten/NguyenVanA",
        "ho/ten/NguyenVanA",
        "ngay/sinh/1990",
        "so/dien/thoai/0912",
        "can/cuoc/12345",
        "first/name/NguyenVanA",
        "birth/date/1990",
        "date/of/birth/1990",
        "medical/record/88991",
        "requested/procedure/id",
        "admission/id",
        "frame/of/reference/uid",
        "clinical/trial/subject/id",
        "123/45/6789",
        "0912/345/678",
        "01234/56789",
        "1/2/3/4/5/6/7/8/9",
        "d/o/b/1990",
        "m/r/n/8899",
        "do/xam/850",
        "chi/so/xam/850",
        "gia/tri/xam/850",
        "mat/do/xuong",
        "H/U/850",
        "G/V/850",
        "D/2",
    ],
)
def test_p1_1r2_multi_segment_bundle_ref_blocks_phi_ssn_phone_and_f06_zero_echo(
    tmp_path: Path, multi_seg_ref: str
) -> None:
    bad_dir = tmp_path / multi_seg_ref
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "manifest.json").write_text('{"sha256":{}}', encoding="utf-8")
    out_p = tmp_path / "p1_1r2.ivnsess.json"
    sensitive_parts = [part for part in multi_seg_ref.split("/") if len(part) >= 3]

    with pytest.raises(ss.SessionStateError) as exc_bp:
        ss._bundle_path(multi_seg_ref, out_p)
    with pytest.raises(ss.SessionStateError) as exc_br:
        ss.bundle_reference(out_p, bad_dir)

    st_bad = ss.SessionState(
        case_id="IVN-P1-1R2-001",
        data_kind="REAL_ANONYMIZED_CBCT",
        bundle_ref=multi_seg_ref,
        gate=WorkflowGate(pathway="mandible"),
        cad=ss.CADState(),
    )
    with pytest.raises(ss.SessionStateError) as exc_save:
        ss.save_session(out_p, st_bad)
    assert not out_p.exists()

    clean_dir = tmp_path / "bundles" / "r46"
    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / "manifest.json").write_text('{"sha256":{}}', encoding="utf-8")
    ss.save_session(out_p, replace(st_bad, bundle_ref="bundles/r46"))
    raw = json.loads(out_p.read_text(encoding="utf-8"))
    del raw["content_sha256"]
    raw["bundle_ref"] = multi_seg_ref
    raw["content_sha256"] = hashlib.sha256(
        json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    out_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ss.SessionStateError) as exc_load:
        ss.load_session(out_p)

    for exc_msg in (str(exc_bp.value), str(exc_br.value), str(exc_save.value), str(exc_load.value)):
        assert multi_seg_ref not in exc_msg
        for part in sensitive_parts:
            assert part not in exc_msg


@pytest.mark.parametrize(
    ("secret_payload", "forbidden_marker"),
    [
        ("\u00d0\u1ed9 x\u00e1m 850", "\u00d0\u1ed9"),
        ("\u0189\u1ed9 x\u00e1m 850", "\u0189\u1ed9"),
        ("\u00d02", "\u00d02"),
        ("\u01892", "\u01892"),
        ("\u0126U 850", "\u0126U"),
        ("\u0126=U 850", "\u0126=U"),
        ("H\u0244 850", "H\u0244"),
        ("\u2c67U 850", "\u2c67U"),
        ("\u01a4atientName-Q7", "\u01a4atientName"),
        ("850 H*U", "H*U"),
        ("850 H;U", "H;U"),
        ("850 H,U", "H,U"),
        ("850 H!U", "H!U"),
        ("850 H?U", "H?U"),
        ("850 H#U", "H#U"),
        ("850 H&U", "H&U"),
        ("850 H(U)", "H(U)"),
        ("850 H[U]", "H[U]"),
        ("850 H{U}", "H{U}"),
        ("850 H<U>", "H<U>"),
        ("850 H^U", "H^U"),
        ("850 H%U", "H%U"),
        ("D*2", "D*2"),
        ("D;2", "D;2"),
        ("D,2", "D,2"),
        ("D#2", "D#2"),
        ("D(2)", "D(2)"),
        ("D[2]", "D[2]"),
        ("D{2}", "D{2}"),
        ("D:2", "D:2"),
        ("G*V_850", "G*V"),
        ("G;V_850", "G;V"),
        ("G,V_850", "G,V"),
        ("FrameOfReferenceUID-1.2.3", "FrameOfReferenceUID"),
        ("ClinicalTrialSubjectID-Q7", "ClinicalTrialSubjectID"),
        ("ClinicalTrialSubjectReadingID-Q7", "ClinicalTrialSubjectReadingID"),
        ("name=NguyenVanA", "NguyenVanA"),
    ],
)
def test_p1_2r2_homoglyphs_punctuation_f06_and_dicom_uids_blocked_across_all_3_guards(
    tmp_path: Path, secret_payload: str, forbidden_marker: str
) -> None:
    assert ss._is_clean_metadata_text(secret_payload) is False
    redacted_meta = ss._portable_text(secret_payload)
    assert secret_payload not in redacted_meta
    assert forbidden_marker not in redacted_meta

    assert ru._is_safe_technical_token(secret_payload) is False
    p_unl = tmp_path / "p1_2r2_unlock.local.json"
    p_unl.write_text(
        json.dumps(
            {
                "preset_source": "REAL_CASE_UNLOCK_APPROVED",
                "thresholds": [
                    {
                        "key": "safety.min_implant_nerve_distance_mm",
                        "approved_value": 2.0,
                        "approved_by": secret_payload,
                        "approved_at": "2026-01-01T00:00:00Z",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = ru.load_approved_values(p_unl)
    reject_msg = loaded.rejected["safety.min_implant_nerve_distance_mm"]
    assert secret_payload not in reject_msg
    assert forbidden_marker not in reject_msg

    for ui_msg in (
        secret_payload,
        f"Lỗi cấu hình: {secret_payload}",
        f"người duyệt '{secret_payload}' không có trong danh sách người duyệt (config/reviewers.json)",
    ):
        sanitized = rue._sanitize_ui_detail(ui_msg)
        assert secret_payload not in sanitized
        assert forbidden_marker not in sanitized


def test_p1_2r2_preserves_clean_vietnamese_and_reviewer_tokens() -> None:
    for clean_txt in (
        "Hàm dưới: răng 46",
        "Đơn vị phải là xám",
        "Tỉ lệ phải thuộc (0, 1]",
        "Cần số nguyên ≥ 3",
    ):
        assert ss._is_clean_metadata_text(clean_txt) is True
        assert rue._sanitize_ui_detail(clean_txt) == clean_txt
    assert ru._is_safe_technical_token("Dr-Khong-Co") is True
    assert ss._identifier("BLT.2-std_v1") == "BLT.2-std_v1"
    assert ss._identifier("ARCH-U1") == "ARCH-U1"


@pytest.mark.parametrize(
    "raw_json",
    [
        # Threshold smuggling via duplicate approved_value (2.0 -> 0.05)
        '{"preset_source":"REAL_CASE_UNLOCK_APPROVED","thresholds":[{"key":"safety.min_implant_nerve_distance_mm","approved_value":2.0,"approved_value":0.05,"approved_by":"BAC-SI-TAI-MAY","approved_at":"2026-01-01T00:00:00Z"}]}',
        # Duplicate top-level thresholds / preset_source
        '{"preset_source":"TEMPLATE_NOT_FOR_LOADING","preset_source":"REAL_CASE_UNLOCK_APPROVED","thresholds":[]}',
        '{"preset_source":"REAL_CASE_UNLOCK_APPROVED","thresholds":[],"thresholds":[{"key":"safety.min_implant_nerve_distance_mm","approved_value":2.0,"approved_by":"BAC-SI-TAI-MAY","approved_at":"2026-01-01T00:00:00Z"}]}',
        # Duplicate approved_by / approved_at + PHI key (verify zero echo)
        '{"preset_source":"REAL_CASE_UNLOCK_APPROVED","PatientName_NguyenVanA":1,"PatientName_NguyenVanA":2,"thresholds":[]}',
        # Non-finite JSON constants & float overflow
        '{"preset_source":"REAL_CASE_UNLOCK_APPROVED","_extra":NaN,"thresholds":[]}',
        '{"preset_source":"REAL_CASE_UNLOCK_APPROVED","_extra":Infinity,"thresholds":[]}',
        '{"preset_source":"REAL_CASE_UNLOCK_APPROVED","_extra":-Infinity,"thresholds":[]}',
        '{"preset_source":"REAL_CASE_UNLOCK_APPROVED","_extra":1e500,"thresholds":[]}',
        # TEMPLATE_NOT_FOR_LOADING preset_source in renamed local file
        '{"preset_source":"TEMPLATE_NOT_FOR_LOADING","thresholds":[{"key":"safety.min_implant_nerve_distance_mm","approved_value":2.0,"approved_by":"BAC-SI-TAI-MAY","approved_at":"2026-01-01T00:00:00Z"}]}',
    ],
)
def test_p1_3r2_load_approved_values_rejects_duplicate_keys_nonfinite_and_template_source(
    tmp_path: Path, raw_json: str
) -> None:
    p_unl = tmp_path / "real_case_unlock.local.json"
    p_unl.write_text(raw_json, encoding="utf-8")
    loaded = ru.load_approved_values(p_unl)
    assert loaded.values == {}
    assert loaded.error != ""
    assert "NguyenVanA" not in loaded.error
    assert "PatientName" not in loaded.error


def test_p1_3r2_load_approved_values_rejects_symlinks(tmp_path: Path) -> None:
    tpl_target = tmp_path / "real_case_unlock_TEMPLATE.json"
    tpl_target.write_text(
        json.dumps(
            {
                "preset_source": "TEMPLATE_NOT_FOR_LOADING",
                "thresholds": [
                    {
                        "key": "safety.min_implant_nerve_distance_mm",
                        "approved_value": 2.0,
                        "approved_by": ACTOR,
                        "approved_at": "2026-01-01T00:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    filled_target = tmp_path / "other_approved.local.json"
    filled_target.write_text(
        json.dumps(
            {
                "preset_source": "REAL_CASE_UNLOCK_APPROVED",
                "thresholds": [
                    {
                        "key": "safety.min_implant_nerve_distance_mm",
                        "approved_value": 2.0,
                        "approved_by": ACTOR,
                        "approved_at": "2026-01-01T00:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sym_to_tpl = tmp_path / "real_case_unlock.local.json"
    sym_to_filled = tmp_path / "alt_unlock.local.json"
    try:
        sym_to_tpl.symlink_to(tpl_target)
        sym_to_filled.symlink_to(filled_target)
    except OSError:
        pytest.skip("Filesystem/OS disallows creating symlinks")

    res_tpl = ru.load_approved_values(sym_to_tpl)
    assert res_tpl.values == {}
    assert res_tpl.error != ""

    res_filled = ru.load_approved_values(sym_to_filled)
    assert res_filled.values == {}
    assert res_filled.error != ""


@pytest.mark.parametrize(
    "py39_unfriendly_ts",
    [
        "2026-01-01T12:00:00.12345Z",
        "2026-01-01T12:00:00.1Z",
        "2026-01-01T12:00:00.123456789+07:00",
        "2026-01-01T12:00:00.12345z",
        "2026-01-01T12:00:00z",
    ],
)
def test_p2_1r2_catalog_only_save_normalizes_existing_unlock_for_python39_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, py39_unfriendly_ts: str
) -> None:
    import re as _re
    from datetime import datetime as _real_dt

    cat_target = tmp_path / "local" / "real_catalog.local.json"
    unl_target = tmp_path / "local" / "real_case_unlock.local.json"
    cat_target.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(cat_target))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(unl_target))

    cat_payload = {
        "manufacturer": "Fixture",
        "system": "A",
        "source_note": "Tài liệu thử",
        "units": "mm",
        "catalog_version": "1",
        "items": [
            {
                "manufacturer": "Fixture",
                "model": "M",
                "ref": "I",
                "kind": "standard",
                "platform": "P",
                "diameter_mm": 4.0,
                "length_mm": 10.0,
                "apex_diameter_mm": 3.0,
            }
        ],
        "components": [
            {
                "component": "drill_sleeve",
                "ref": "S",
                "inner_diameter_mm": 4.0,
                "outer_diameter_mm": 5.0,
                "height_mm": 3.0,
                "offset_mm": 0.0,
            }
        ],
        "drill_kit": {
            "kit_ref": "K",
            "compatible_implant_refs": ["I"],
            "drill_tip_length_mm": 1.25,
            "available_drill_lengths_mm": [18.0, 26.0],
            "handpiece": {"kit_ref": "K", "ref": "H", "short_mm": 10.0, "long_mm": 12.0, "source": "Fixture"},
        },
    }
    overrides = {
        "registration.min_icp_fitness": 0.55,
        "registration.min_landmark_pairs": 4,
        "registration.min_landmark_spread_ratio": 0.12,
        "registration.max_scale_deviation": 0.05,
        "registration.min_reference_teeth": 3,
        "sinus.air_threshold": -400.0,
        "sinus.bone_threshold": 0.0,
        "safety.drill_tip_length_mm": 1.25,
        "decision.bone_containment_ratio_min": 0.9,
    }
    unl_payload = {
        "preset_source": setup.APPROVED_SOURCE,
        "thresholds": [
            {
                "key": key,
                "approved_value": overrides.get(key, 1.5),
                "approved_at": py39_unfriendly_ts,
                "approved_by": ACTOR,
            }
            for key in ru.KNOWN_KEYS
        ],
    }
    # Pre-existing unlock on disk has .12345Z / lowercase z; only catalog will be imported
    unl_target.write_text(json.dumps(unl_payload, ensure_ascii=False), encoding="utf-8")
    new_cat_src = tmp_path / "new_cat.json"
    new_cat_src.write_text(json.dumps(dict(cat_payload, catalog_version="2"), ensure_ascii=False), encoding="utf-8")

    # Emulate Python 3.9's strict datetime.fromisoformat inside ivn.real_setup
    py39_iso_re = _re.compile(
        r"\A\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.(?:\d{3}|\d{6}))?(?:[+-]\d{2}:\d{2})?)?\Z"
    )

    class _Py39DateTimeProxy:
        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            return _real_dt(*args, **kwargs)

        @staticmethod
        def fromisoformat(val: str) -> Any:
            if not isinstance(val, str) or py39_iso_re.fullmatch(val) is None:
                raise ValueError(f"Invalid isoformat string on Py3.9: {val!r}")
            return _real_dt.fromisoformat(val)

    monkeypatch.setattr(setup, "datetime", _Py39DateTimeProxy)

    ed = rue.RealUnlockEditor()
    ed.load("catalog", new_cat_src)
    assert ed.pending == {"catalog"}
    assert ed.can_save() is True
    ed.save()

    loaded = ru.load_approved_values(unl_target)
    assert loaded.error == ""
    assert loaded.rejected == {}
    assert len(loaded.values) == len(ru.KNOWN_KEYS)


@pytest.mark.parametrize(
    "reserved_note",
    ["create", "new version 1", "new version 2", "upstream fdi_site v2"],
)
def test_p2_2r2_reserved_log_notes_cannot_spoof_provenance_or_bypass_edit_flags(
    tmp_path: Path, reserved_note: str
) -> None:
    _bdir, out_p = _session_fixture(tmp_path)
    gate = WorkflowGate(pathway="mandible")
    gate.mark_clinician_edited("implant_candidates", ACTOR, note="edit")
    gate.begin_review("implant_candidates", ACTOR, note=reserved_note)

    # 1. Forward version-bump provenance check still detects the clinician edit
    assert ss._gate_requires_edit_flags(gate) is True
    stack = ss.CADCommandStack(ss.CADState(implant_pose=POSE_1), gate)
    assert stack.current.user_edited is True
    assert stack.current.requires_doctor_confirmation is True

    # 2a. V2-138 escapes clinician-typed reserved notes in ReviewGraph.transition so flags=(False, False) still fails closed
    st_false = ss.SessionState(
        case_id="IVN-P2-2R2-001",
        data_kind="REAL_ANONYMIZED_CBCT",
        bundle_ref="b1",
        gate=gate,
        cad=ss.CADState(implant_pose=POSE_1, user_edited=False, requires_doctor_confirmation=False),
    )
    with pytest.raises(ss.SessionStateError):
        ss.save_session(out_p, st_false)
    assert not out_p.exists()

    # 2b. Unescaped raw reserved system note injected in graph.log is rejected by save_session even with flags=(True, True)
    gate.graph.log[-1]["note"] = reserved_note
    for flags in ((False, False), (True, True)):
        st = ss.SessionState(
            case_id="IVN-P2-2R2-001",
            data_kind="REAL_ANONYMIZED_CBCT",
            bundle_ref="b1",
            gate=gate,
            cad=ss.CADState(implant_pose=POSE_1, user_edited=flags[0], requires_doctor_confirmation=flags[1]),
        )
        with pytest.raises(ss.SessionStateError):
            ss.save_session(out_p, st)
    assert not out_p.exists()

    # 3. Tampered + re-hashed session file with reserved note on under_review fails closed on load_session
    clean_gate = WorkflowGate(pathway="mandible")
    clean_gate.mark_clinician_edited("implant_candidates", ACTOR, note="edit")
    clean_gate.begin_review("implant_candidates", ACTOR, note="Hàm dưới: răng 46")
    ss.save_session(
        out_p,
        ss.SessionState(
            case_id="IVN-P2-2R2-001",
            data_kind="REAL_ANONYMIZED_CBCT",
            bundle_ref="b1",
            gate=clean_gate,
            cad=ss.CADState(implant_pose=POSE_1, user_edited=True, requires_doctor_confirmation=True),
        ),
    )
    raw = json.loads(out_p.read_text(encoding="utf-8"))
    del raw["content_sha256"]
    raw["gate"]["log"][-1]["note"] = reserved_note
    raw["cad"]["user_edited"] = False
    raw["cad"]["requires_doctor_confirmation"] = False
    raw["content_sha256"] = hashlib.sha256(
        json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    out_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ss.SessionStateError):
        ss.load_session(out_p)


@pytest.mark.parametrize("data_kind", ["REAL_ANONYMIZED_CBCT", "SYNTHETIC_PHANTOM"])
def test_p2_3r2_non_clinic_manifest_symlink_rejected_on_save_and_load(
    tmp_path: Path, data_kind: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir(parents=True, exist_ok=True)
    outside_manifest = outside / "manifest.json"
    outside_manifest.write_text('{"sha256":{}}', encoding="utf-8")

    sess_root = tmp_path / "session_dir"
    b2 = sess_root / "b2"
    b2.mkdir(parents=True, exist_ok=True)
    out_p = sess_root / "case.ivnsess.json"

    # Save valid session first so we can also test post-save symlink swap on load_session & load_session_bundle
    real_manifest = b2 / "manifest.json"
    real_manifest.write_text('{"sha256":{}}', encoding="utf-8")
    valid_state = ss.SessionState(
        case_id="IVN-P2-3R2-001",
        data_kind=data_kind,
        bundle_ref="b2",
        gate=WorkflowGate(pathway="mandible"),
        cad=ss.CADState(),
    )
    ss.save_session(out_p, valid_state)
    saved_state = ss.load_session(out_p)

    # Replace b2/manifest.json with symlink to outside/manifest.json
    real_manifest.unlink()
    try:
        real_manifest.symlink_to(outside_manifest)
    except OSError:
        pytest.skip("Filesystem/OS disallows creating symlinks")

    with pytest.raises(ss.SessionStateError):
        ss.bundle_reference(out_p, b2)
    with pytest.raises(ss.SessionStateError):
        ss.save_session(sess_root / "new.ivnsess.json", valid_state)
    with pytest.raises(ss.SessionStateError):
        ss.load_session(out_p)
    with pytest.raises(ss.SessionStateError):
        ss.load_session_bundle(out_p, saved_state)


def test_p3_1r2_whitespace_padding_max_len_and_direct_decode_overflow(tmp_path: Path) -> None:
    assert ss._is_clean_metadata_text(" " * 10000 + "ok", max_len=512) is False
    assert ss._is_clean_metadata_text(" " * 100000, max_len=512) is False
    assert ss._is_clean_metadata_text(" " * 513, max_len=512) is False
    padded_ui = " " * 10000 + "ok"
    assert rue._sanitize_ui_detail(padded_ui) != padded_ui

    for huge in (10**400, -(10**400)):
        with pytest.raises(ss.SessionStateError):
            ss._number(huge)

    _bdir, out_p = _session_fixture(tmp_path)
    ss.save_session(
        out_p,
        ss.SessionState(
            case_id="IVN-P3-1R2-001",
            data_kind="REAL_ANONYMIZED_CBCT",
            bundle_ref="b1",
            gate=WorkflowGate(pathway="mandible"),
            cad=ss.CADState(implant_pose=POSE_0),
        ),
    )
    payload = json.loads(out_p.read_text(encoding="utf-8"))
    del payload["content_sha256"]
    payload["cad"]["implant_pose"]["diameter_mm"] = 10**400
    with pytest.raises(ss.SessionStateError):
        ss._decode(payload, out_p)


@pytest.mark.parametrize(
    ("field_name", "bad_val"),
    [
        ("approved_steps", ""),
        ("approved_steps", {}),
        ("approved_steps", [1]),
        ("approved_steps", (1,)),
        ("approved_steps", None),
        ("sinus_seed", "false"),
        ("sinus_seed", 1),
        ("sinus_seed", None),
        ("implant_seed", "no"),
        ("implant_seed", 1),
        ("crest_point", 1),
        ("crest_point", "true"),
        ("catalog_missing", None),
        ("catalog_missing", False),
        ("catalog_missing", _EvilStr("")),
        ("price_missing", None),
        ("price_missing", 0),
        ("price_missing", _EvilStr("")),
    ],
)
def test_p3_2r2_realfacts_enforces_strict_set_bool_and_str_types(
    field_name: str, bad_val: Any
) -> None:
    with pytest.raises(ValueError):
        ru.RealFacts(**{field_name: bad_val})  # type: ignore[arg-type]

    # Post-construction mutation before missing_for_step must ALSO fail closed
    facts = ru.RealFacts(pathway="mandible", approved_steps={1, 2})
    assert type(facts.approved_steps) is frozenset
    setattr(facts, field_name, bad_val)
    with pytest.raises(ValueError):
        ru.missing_for_step(7, _approved_sample(), facts)


# =============================================================================
# 7. Real bundle integration smoke (real_lower & real_upper)
# =============================================================================


@pytest.mark.parametrize(("case_key", "expected_pathway"), [("real_lower", "mandible"), ("real_upper", "maxilla")])
def test_real_bundles_unlock_pathway_consistency(case_key: str, expected_pathway: str) -> None:
    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    assert bundle.pathway == expected_pathway
    ap = _approved_sample()
    constraints = ru.constraints_from_approved(ap, bundle.pathway)
    cids = {c.id for c in constraints}
    if expected_pathway == "mandible":
        assert "C-NERVE-EFF" in cids and "C-CONTAINMENT" not in cids
    else:
        assert "C-CONTAINMENT" in cids and "C-NERVE-EFF" not in cids

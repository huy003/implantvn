"""Unit, crash/corruption, security, migration, diff & zero-PHI tests for ivn.session_autosave (DoD #7)."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import stat
from types import SimpleNamespace
from typing import Any, Dict

import pytest

from ivn import phi_f06_guard
from ivn import session_autosave as sa


def _canonical_sha(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _make_v1_session(
    *,
    case_id: str = "IVN-" + "0123456789ABCDEF" * 2,
    bundle_ref: str = "bundles/r46",
    platform_lps: list[float] | None = None,
    axis_lps: list[float] | None = None,
    length_mm: float = 10.0,
    diameter_mm: float = 4.0,
    catalog_ref: str | None = "straumann_blx_40_10",
    site_fdi: int | None = 36,
    user_edited: bool = True,
    requires_doctor_confirmation: bool = True,
    include_implant_kind: bool = True,
    guide_windows: list[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    pose: Dict[str, Any] = {
        "platform_lps": [1.0, 2.0, 3.0] if platform_lps is None else list(platform_lps),
        "axis_lps": [0.0, 0.0, -1.0] if axis_lps is None else list(axis_lps),
        "diameter_mm": diameter_mm,
        "length_mm": length_mm,
        "catalog_ref": catalog_ref,
        "graft_type": "none",
    }
    if include_implant_kind:
        pose["implant_kind"] = "bone_level"

    payload: Dict[str, Any] = {
        "format": "implantvn-session",
        "version": 1,
        "frame": "CBCT_LPS",
        "case_id": case_id,
        "data_kind": "REAL_ANONYMIZED_CBCT",
        "bundle_ref": bundle_ref,
        "gate": {
            "pathway": "mandible",
            "artifacts": {
                "anatomy_canal": {
                    "id": "anatomy_canal",
                    "kind": "anatomy",
                    "version": 1,
                    "state": "draft_ai",
                    "depends_on": [],
                },
                "implant_candidates": {
                    "id": "implant_candidates",
                    "kind": "planning",
                    "version": 2,
                    "state": "edited_by_clinician",
                    "depends_on": ["anatomy_canal"],
                },
                "approved_plan": {
                    "id": "approved_plan",
                    "kind": "decision",
                    "version": 1,
                    "state": "superseded",
                    "depends_on": ["implant_candidates"],
                },
            },
            "log": [
                {
                    "t": "2026-12-19T03:00:00Z",
                    "artifact": "anatomy_canal",
                    "from": None,
                    "to": "draft_ai",
                    "by": "system",
                    "note": "create",
                },
                {
                    "t": "2026-12-19T03:05:00+00:00",
                    "artifact": "implant_candidates",
                    "from": "draft_ai",
                    "to": "edited_by_clinician",
                    "by": "reviewer-" + "0123456789abcdef" * 4,
                    "note": "new version 2",
                },
            ],
            "intake_block_reasons": ["Hồ sơ đang khóa QC tại máy."],
        },
        "cad": {
            "implant_pose": pose,
            "canal_points_lps": [[0.0, 0.0, -10.0], [1.0, 0.0, -11.0]],
            "canal_radius_mm": 1.5,
            "registration_matrix_lps": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "registration_mesh_index": 0,
            "registration_landmarks_lps": [[], [], [], []],
            "guide_windows": [] if guide_windows is None else guide_windows,
            "user_edited": user_edited,
            "requires_doctor_confirmation": requires_doctor_confirmation,
        },
        "current_step": 7,
        "site_fdi": site_fdi,
        "real_fdi_confirmed_by": "reviewer-" + "0123456789abcdef" * 4,
        "bundle_manifest_sha256": "0123456789abcdef" * 4,
    }
    payload["content_sha256"] = _canonical_sha(payload)
    return payload


def _read_raw_envelope(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class _EvilStr(str):
    pass


class _EvilDict(dict):
    pass


class _EvilList(list):
    pass


class _EvilFloat(float):
    pass


# ---------------------------------------------------------------------------
# AST & Dependency Hygiene
# ---------------------------------------------------------------------------


def test_module_is_py39_ast_clean_stdlib_only_no_bare_except() -> None:
    module_path = Path(sa.__file__)
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(module_path), feature_version=(3, 9))

    forbidden_tops = {
        "qt",
        "Qt",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "vtk",
        "slicer",
        "ctk",
        "numpy",
        "scipy",
        "socket",
        "http",
        "urllib",
        "requests",
        "ssl",
        "ftplib",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top not in forbidden_tops, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            assert top not in forbidden_tops, f"Forbidden from-import: {node.module}"
            assert not (node.module == "datetime" and any(a.name == "UTC" for a in node.names))
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "Bare except is forbidden"
            is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_only_pass, "except: pass is forbidden"


# ---------------------------------------------------------------------------
# Rolling Atomic Journal & Envelope Verification
# ---------------------------------------------------------------------------


def test_rolling_snapshots_rotate_and_match_envelope_schema(tmp_path: Path) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "autosave")
    assert mgr.max_slots == 3
    case_key = "clinic_lower_" + "0123456789abcdef" * 2

    snaps = []
    for step in range(1, 5):
        p = _make_v1_session(platform_lps=[float(step), 0.0, 0.0])
        p["current_step"] = step
        p.pop("content_sha256", None)
        p["content_sha256"] = _canonical_sha(p)
        snap = mgr.save_snapshot(case_key, p, saved_utc=f"2026-12-19T04:0{step}:00Z")
        snaps.append(snap)
        # Mutating caller input must not leak into returned snapshot.
        p["current_step"] = 999

    assert snaps[-1].payload["current_step"] == 4
    s0 = tmp_path / "autosave" / "autosave_0.ivnsess.json"
    s1 = tmp_path / "autosave" / "autosave_1.ivnsess.json"
    s2 = tmp_path / "autosave" / "autosave_2.ivnsess.json"
    assert s0.is_file() and s1.is_file() and s2.is_file()
    assert not (tmp_path / "autosave" / "autosave_3.ivnsess.json").exists()

    env0 = _read_raw_envelope(s0)
    assert set(env0.keys()) == {
        "schema",
        "payload_schema_version",
        "saved_utc",
        "case_key",
        "payload_sha256",
        "payload",
    }
    assert env0["schema"] == "dibix.session_autosave.v1"
    assert env0["payload_schema_version"] == 1
    assert env0["case_key"] == case_key
    assert env0["payload_sha256"] == _canonical_sha(env0["payload"])

    assert mgr.read_slot(0).payload["current_step"] == 4
    assert mgr.read_slot(1).payload["current_step"] == 3
    assert mgr.read_slot(2).payload["current_step"] == 2


def test_atomic_replace_with_retry_used_and_tmp_cleaned_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, Path]] = []
    real_replace = sa.atomic_replace_with_retry

    def spy_replace(src: Any, dst: Any, **kwargs: Any) -> Path:
        calls.append((Path(src), Path(dst)))
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(sa, "atomic_replace_with_retry", spy_replace)
    mgr = sa.SessionAutosaveManager(tmp_path / "as_dir")
    mgr.save_snapshot("CASE-01", _make_v1_session())
    assert any(dst.name == "autosave_0.ivnsess.json" for _, dst in calls)
    assert any(dst.name == sa.SENTINEL_FILENAME for _, dst in calls)

    def failing_replace(src: Any, dst: Any, **kwargs: Any) -> Path:
        raise OSError("disk locked")

    monkeypatch.setattr(sa, "atomic_replace_with_retry", failing_replace)
    with pytest.raises(sa.SessionAutosaveError, match="ATOMIC_WRITE_FAILED"):
        mgr.save_snapshot("CASE-01", _make_v1_session(platform_lps=[9.0, 0.0, 0.0]))
    leftovers = list((tmp_path / "as_dir").glob("*.tmp"))
    assert leftovers == []


@pytest.mark.parametrize("bad_slots", [0, -1, True, False, 1.5, "3", 17])
def test_invalid_max_slots_rejected(tmp_path: Path, bad_slots: Any) -> None:
    with pytest.raises(sa.SessionAutosaveError):
        sa.SessionAutosaveManager(tmp_path / "as", max_slots=bad_slots)


@pytest.mark.parametrize("bad_bytes", [0, -10, True, 16 * 1024 * 1024 + 1])
def test_invalid_max_payload_bytes_rejected(tmp_path: Path, bad_bytes: Any) -> None:
    with pytest.raises(sa.SessionAutosaveError):
        sa.SessionAutosaveManager(tmp_path / "as", max_payload_bytes=bad_bytes)


def test_canonical_sha_tolerates_pretty_print_reformat_but_rejects_tamper(tmp_path: Path) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as")
    mgr.save_snapshot("CASE-01", _make_v1_session())
    s0 = mgr.slot_path(0)
    env = _read_raw_envelope(s0)
    # Reformat with indent and shuffled keys -> canonical SHA-256 still matches.
    s0.write_text(json.dumps(env, indent=4, sort_keys=False), encoding="utf-8")
    assert mgr.read_slot(0).case_key == "CASE-01"

    # Flip 1 field value without recomputing SHA-256 -> integrity error.
    env["payload"]["current_step"] = 2
    s0.write_text(json.dumps(env), encoding="utf-8")
    with pytest.raises(sa.SessionIntegrityError, match="PAYLOAD_SHA256_MISMATCH"):
        mgr.read_slot(0)


# ---------------------------------------------------------------------------
# Corrupt-Slot Fallback Recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "corrupt_mode",
    [
        "truncated",
        "bad_sha256",
        "duplicate_key",
        "nan_constant",
        "infinity_constant",
        "float_overflow",
        "bad_utf8",
        "wrong_schema",
        "extra_key",
        "future_version",
        "version_mismatch",
    ],
)
def test_corrupt_slot_0_warns_and_falls_back_to_intact_slot_1(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, corrupt_mode: str
) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as")
    p1 = _make_v1_session(platform_lps=[1.0, 0.0, 0.0])
    p2 = _make_v1_session(platform_lps=[2.0, 0.0, 0.0])
    mgr.save_snapshot("CASE-FB", p1, saved_utc="2026-12-19T04:01:00Z")
    mgr.save_snapshot("CASE-FB", p2, saved_utc="2026-12-19T04:02:00Z")

    s0 = mgr.slot_path(0)
    raw_env = _read_raw_envelope(s0)
    if corrupt_mode == "truncated":
        s0.write_text(s0.read_text(encoding="utf-8")[:40], encoding="utf-8")
    elif corrupt_mode == "bad_sha256":
        raw_env["payload"]["current_step"] = 3
        s0.write_text(json.dumps(raw_env), encoding="utf-8")
    elif corrupt_mode == "duplicate_key":
        s0.write_text('{"schema":"dibix.session_autosave.v1","schema":"x"}', encoding="utf-8")
    elif corrupt_mode == "nan_constant":
        raw_env["payload"]["current_step"] = 1
        s0.write_text(json.dumps(raw_env).replace('"current_step": 1', '"current_step": NaN'), encoding="utf-8")
    elif corrupt_mode == "infinity_constant":
        s0.write_text(json.dumps(raw_env).replace('"current_step": 7', '"current_step": Infinity'), encoding="utf-8")
    elif corrupt_mode == "float_overflow":
        s0.write_text(json.dumps(raw_env).replace('"current_step": 7', '"current_step": 1e309'), encoding="utf-8")
    elif corrupt_mode == "bad_utf8":
        s0.write_bytes(b"\xff\xfe\x00bad")
    elif corrupt_mode == "wrong_schema":
        raw_env["schema"] = "unknown.schema.v9"
        s0.write_text(json.dumps(raw_env), encoding="utf-8")
    elif corrupt_mode == "extra_key":
        raw_env["unexpected"] = True
        s0.write_text(json.dumps(raw_env), encoding="utf-8")
    elif corrupt_mode == "future_version":
        raw_env["payload_schema_version"] = 3
        s0.write_text(json.dumps(raw_env), encoding="utf-8")
    elif corrupt_mode == "version_mismatch":
        raw_env["payload_schema_version"] = 2
        s0.write_text(json.dumps(raw_env), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="ivn.session_autosave"):
        recovered = mgr.find_latest_recoverable_snapshot("CASE-FB")

    assert recovered is not None
    assert recovered.slot_index == 1
    assert recovered.payload["cad"]["implant_pose"]["platform_lps"] == [1.0, 0.0, 0.0]
    assert any("Autosave slot 0 rejected" in rec.message for rec in caplog.records)
    assert all(str(tmp_path) not in rec.message for rec in caplog.records)


def test_fallback_reaches_slot_2_and_corrupt_slot_0_is_not_rotated_over_intact_slot_1(tmp_path: Path) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as", max_slots=3)
    for x in (1.0, 2.0, 3.0):
        mgr.save_snapshot("CASE-R", _make_v1_session(platform_lps=[x, 0.0, 0.0]))

    mgr.slot_path(0).write_text("{corrupt", encoding="utf-8")
    mgr.slot_path(1).write_text("{also corrupt", encoding="utf-8")
    recovered = mgr.find_latest_recoverable_snapshot("CASE-R")
    assert recovered is not None
    assert recovered.slot_index == 2
    assert recovered.payload["cad"]["implant_pose"]["platform_lps"] == [1.0, 0.0, 0.0]

    # Saving a new snapshot when slot 0 is corrupt must not rotate corrupt bytes into slot 1.
    mgr.slot_path(1).unlink(missing_ok=True)
    mgr.save_snapshot("CASE-R", _make_v1_session(platform_lps=[4.0, 0.0, 0.0]))
    assert mgr.read_slot(0).payload["cad"]["implant_pose"]["platform_lps"] == [4.0, 0.0, 0.0]
    assert mgr.read_slot(2).payload["cad"]["implant_pose"]["platform_lps"] == [1.0, 0.0, 0.0]


def test_multi_case_filtering_and_all_corrupt_returns_none(tmp_path: Path) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as")
    mgr.save_snapshot("CASE-A", _make_v1_session(platform_lps=[1.0, 0.0, 0.0]))
    mgr.save_snapshot("CASE-B", _make_v1_session(platform_lps=[2.0, 0.0, 0.0]))

    snap_a = mgr.find_latest_recoverable_snapshot("CASE-A")
    assert snap_a is not None and snap_a.slot_index == 1
    assert mgr.find_latest_recoverable_snapshot("CASE-C") is None

    for i in range(3):
        p = mgr.slot_path(i)
        if p.exists():
            p.write_text("garbage", encoding="utf-8")
    assert mgr.find_latest_recoverable_snapshot("CASE-A") is None
    assert mgr.has_unrecovered_crash("CASE-A") is False


# ---------------------------------------------------------------------------
# Crash Detection & Clean Shutdown Sentinel
# ---------------------------------------------------------------------------


def test_has_unrecovered_crash_and_clean_shutdown_lifecycle(tmp_path: Path) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as")
    assert mgr.has_unrecovered_crash("CASE-1") is False

    mgr.save_snapshot("CASE-1", _make_v1_session(), saved_utc="2026-12-19T05:00:00Z")
    assert mgr.has_unrecovered_crash("CASE-1") is True
    assert mgr.has_unrecovered_crash("CASE-2") is False
    assert mgr.has_unrecovered_crash("CASE-1", last_saved_utc="2026-12-19T04:59:59Z") is True
    assert mgr.has_unrecovered_crash("CASE-1", last_saved_utc="2026-12-19T05:00:00Z") is False
    assert mgr.has_unrecovered_crash("CASE-1", last_saved_utc="2026-12-19T05:00:01Z") is False

    mgr.mark_clean_shutdown("CASE-1", shutdown_utc="2026-12-19T05:00:00Z")
    assert mgr.has_unrecovered_crash("CASE-1", last_saved_utc="2026-12-19T00:00:00Z") is False

    # Same-timestamp new snapshot clears clean_shutdown -> crash must be reported.
    mgr.save_snapshot(
        "CASE-1",
        _make_v1_session(platform_lps=[5.0, 0.0, 0.0]),
        saved_utc="2026-12-19T05:00:00Z",
    )
    assert mgr.has_unrecovered_crash("CASE-1") is True

    # mark_session_saved clears dirty flag.
    mgr.mark_session_saved("CASE-1", saved_utc="2026-12-19T05:00:00Z")
    assert mgr.has_unrecovered_crash("CASE-1") is False

    # Simulate crash mid-save: autosave_0 replaced with newer timestamp while sentinel stays stale clean.
    mgr.mark_clean_shutdown("CASE-1", shutdown_utc="2026-12-19T05:00:00Z")
    stale_sentinel = json.loads(mgr.sentinel_path().read_text(encoding="utf-8"))
    mgr.save_snapshot(
        "CASE-1",
        _make_v1_session(platform_lps=[8.0, 0.0, 0.0]),
        saved_utc="2026-12-19T05:01:00Z",
    )
    mgr.sentinel_path().write_text(json.dumps(stale_sentinel), encoding="utf-8")
    assert mgr.has_unrecovered_crash("CASE-1") is True

    # Corrupt sentinel fails safe toward alerting clinician.
    mgr.sentinel_path().write_text("{broken", encoding="utf-8")
    assert mgr.has_unrecovered_crash("CASE-1") is True


# ---------------------------------------------------------------------------
# Zero-PHI, F06, Size Limits & Symlink/Reparse Hardening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        " ",
        "../escape",
        "dir/case",
        "dir\\case",
        "CON",
        "case.1",
        "NguyenVanA",
        "PatientName",
        "0901234567",
        "HU_850",
        "case\x00id",
        "cáse",
    ],
)
def test_bad_or_phi_case_key_rejected_zero_echo(tmp_path: Path, bad_key: str) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as")
    with pytest.raises(sa.SessionSecurityError) as exc_info:
        mgr.save_snapshot(bad_key, _make_v1_session())
    msg = str(exc_info.value)
    if len(bad_key.strip()) >= 3:
        assert bad_key not in msg


@pytest.mark.parametrize(
    "field,secret_value",
    [
        ("note", "Nguyen Van A"),
        ("note", "John Smith"),
        ("note", "doctor@clinic.example"),
        ("note", "0901234567"),
        ("note", "123-45-6789"),
        ("note", "(0010,0010)"),
        ("note", "0010|0020"),
        ("note", "PatientName"),
        ("note", "/" + "Users/alice/patient_cbct"),
        ("note", "C:" + "\\Users\\bob\\scan.dcm"),
        ("note", "~" + "/secret_clinic"),
        ("note", "file:///tmp/patient"),
        ("note", "HU 850"),
        ("note", "D2 bone"),
        ("bundle_ref", "../escape"),
        ("bundle_ref", "bundles/../secret"),
        ("bundle_ref", "Users/alice/scan"),
        ("bundle_ref", "bundles\\r46"),
        ("bundle_ref", "d/o/b/1990"),
    ],
)
def test_payload_phi_dicom_path_f06_rejected_zero_echo(
    tmp_path: Path, field: str, secret_value: str
) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as")
    payload = _make_v1_session()
    payload[field] = secret_value
    with pytest.raises(sa.SessionSecurityError) as exc_info:
        mgr.save_snapshot("CASE-PHI", payload)
    msg = str(exc_info.value)
    assert secret_value not in msg
    assert "PHI_OR_GUARD_VIOLATION:" in msg


def test_rehashed_phi_slot_fails_closed_on_recovery(tmp_path: Path) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as")
    mgr.save_snapshot("CASE-PHI", _make_v1_session())
    s0 = mgr.slot_path(0)
    env = _read_raw_envelope(s0)
    secret = "Nguyen Van An"
    env["payload"]["note"] = secret
    env["payload_sha256"] = _canonical_sha(env["payload"])
    s0.write_text(json.dumps(env), encoding="utf-8")

    with pytest.raises(sa.SessionSecurityError) as exc_info:
        mgr.find_latest_recoverable_snapshot("CASE-PHI")
    assert secret not in str(exc_info.value)


def test_phi_key_and_non_finite_and_subclass_types_rejected(tmp_path: Path) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as")

    bad_key_payload = _make_v1_session()
    bad_key_payload["PatientName"] = "X"
    with pytest.raises(sa.SessionSecurityError) as exc_info:
        mgr.save_snapshot("CASE-1", bad_key_payload)
    assert "PatientName" not in str(exc_info.value)

    for bad_float in (math.nan, math.inf, -math.inf):
        p = _make_v1_session()
        p["cad"]["canal_radius_mm"] = bad_float
        with pytest.raises(sa.SessionIntegrityError, match="NON_FINITE_NUMBER"):
            mgr.save_snapshot("CASE-1", p)

    assert not _try_save(mgr, _EvilDict(_make_v1_session()))
    p_evil_str = _make_v1_session()
    p_evil_str["note"] = _EvilStr("clean")
    assert not _try_save(mgr, p_evil_str)
    p_evil_list = _make_v1_session()
    p_evil_list["cad"]["guide_windows"] = _EvilList([])
    assert not _try_save(mgr, p_evil_list)
    p_evil_float = _make_v1_session()
    p_evil_float["cad"]["canal_radius_mm"] = _EvilFloat(1.5)
    assert not _try_save(mgr, p_evil_float)

    nested: Dict[str, Any] = {}
    cur = nested
    for i in range(40):
        nxt: Dict[str, Any] = {}
        cur[f"k{i}"] = nxt
        cur = nxt
    p_deep = _make_v1_session()
    p_deep["extra"] = nested
    with pytest.raises(sa.SessionSecurityError, match="PAYLOAD_MAX_DEPTH_EXCEEDED"):
        mgr.save_snapshot("CASE-1", p_deep)


def _try_save(mgr: sa.SessionAutosaveManager, payload: Any) -> bool:
    try:
        mgr.save_snapshot("CASE-1", payload)
        return True
    except sa.SessionAutosaveError:
        return False


def test_oversized_payload_rejected_on_write_and_read(tmp_path: Path) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as", max_payload_bytes=2048)
    big_payload = _make_v1_session()
    big_payload["extra_pts"] = [[1.0, 2.0, 3.0]] * 200
    with pytest.raises(sa.SessionSecurityError, match="PAYLOAD_TOO_LARGE"):
        mgr.save_snapshot("CASE-1", big_payload)

    # Also test full 16 MiB cap directly on disk read.
    full_mgr = sa.SessionAutosaveManager(tmp_path / "as_full")
    full_mgr.save_snapshot("CASE-1", _make_v1_session())
    with full_mgr.slot_path(0).open("wb") as fh:
        fh.seek(sa.MAX_PAYLOAD_BYTES)
        fh.write(b"x")
    with pytest.raises(sa.SessionSecurityError, match="PAYLOAD_TOO_LARGE"):
        full_mgr.read_slot(0)


def test_symlink_and_uncollapsed_traversal_and_reparse_point_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    target_dir = tmp_path / "target_dir"
    target_dir.mkdir()

    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)

    # Direct symlink directory.
    with pytest.raises(sa.SessionSecurityError, match="SYMLINK_OR_REPARSE_DETECTED"):
        sa.SessionAutosaveManager(sym_dir)

    # Uncollapsed symlink/../target bypass!
    with pytest.raises(sa.SessionSecurityError, match="SYMLINK_OR_REPARSE_DETECTED"):
        sa.SessionAutosaveManager(os.path.join(str(sym_dir), "..", "target_dir"))

    # Missing segment followed by '..' cannot be verified.
    with pytest.raises(sa.SessionSecurityError, match="PATH_TRAVERSAL_DETECTED"):
        sa.SessionAutosaveManager(os.path.join(str(tmp_path), "missing_seg", "..", "target_dir"))

    # Existing regular file where autosave_dir expected.
    reg_file = tmp_path / "not_a_dir"
    reg_file.write_text("x", encoding="utf-8")
    with pytest.raises(sa.SessionSecurityError, match="AUTOSAVE_PATH_NOT_DIRECTORY"):
        sa.SessionAutosaveManager(reg_file)

    # Symlink slot file and symlink sentinel file inside clean dir.
    mgr = sa.SessionAutosaveManager(real_dir)
    dummy = tmp_path / "dummy.json"
    dummy.write_text("{}", encoding="utf-8")
    (real_dir / "autosave_0.ivnsess.json").symlink_to(dummy)
    with pytest.raises(sa.SessionSecurityError, match="SYMLINK_OR_REPARSE_DETECTED"):
        mgr.find_latest_recoverable_snapshot("CASE-1")
    (real_dir / "autosave_0.ivnsess.json").unlink()

    (real_dir / sa.SENTINEL_FILENAME).symlink_to(dummy)
    with pytest.raises(sa.SessionSecurityError, match="SYMLINK_OR_REPARSE_DETECTED"):
        mgr.mark_clean_shutdown("CASE-1")
    (real_dir / sa.SENTINEL_FILENAME).unlink()

    # Simulated Windows NTFS reparse point (FILE_ATTRIBUTE_REPARSE_POINT = 0x0400).
    real_lstat = os.lstat

    def fake_lstat_reparse(path: Any, *args: Any, **kwargs: Any) -> Any:
        st = real_lstat(path, *args, **kwargs)
        if Path(path) == target_dir:
            return SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o755,
                st_file_attributes=0x0400,
                st_reparse_tag=0xA0000003,
            )
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat_reparse)
    with pytest.raises(sa.SessionSecurityError, match="SYMLINK_OR_REPARSE_DETECTED"):
        sa.SessionAutosaveManager(target_dir)


# ---------------------------------------------------------------------------
# Deterministic Schema Migration (v1 -> v2)
# ---------------------------------------------------------------------------


def test_migrate_v1_to_v2_is_pure_idempotent_and_preserves_review_graph_locks() -> None:
    v1 = _make_v1_session(include_implant_kind=False)
    snapshot_orig = copy.deepcopy(v1)
    orig_sha = v1["content_sha256"]

    m1 = sa.migrate_session_payload(v1)
    m2 = sa.migrate_session_payload(m1)
    m1_repeat = sa.migrate_session_payload(v1)

    # Non-mutating, deterministic, idempotent.
    assert v1 == snapshot_orig
    assert m1 == m1_repeat
    assert m1 == m2

    assert m1["version"] == sa.CURRENT_SCHEMA_VERSION == 2
    assert m1["source_content_sha256"] == orig_sha
    assert m1["content_sha256"] != orig_sha
    assert m1["schema_migrations"] == [
        {"from_version": 1, "to_version": 2, "policy": sa.MIGRATION_POLICY_TAG}
    ]
    assert m1["autosave_meta"] == {"recovery_capable": True, "migrated_from_version": 1}

    # ReviewGraph audit trail and clinical locks preserved 100% untouched.
    assert m1["gate"] == v1["gate"]
    assert m1["gate"]["artifacts"]["anatomy_canal"]["state"] == "draft_ai"
    assert m1["gate"]["artifacts"]["implant_candidates"]["state"] == "edited_by_clinician"
    assert m1["gate"]["artifacts"]["approved_plan"]["state"] == "superseded"
    assert m1["cad"]["user_edited"] is True
    assert m1["cad"]["requires_doctor_confirmation"] is True
    # Legacy 6-field pose without implant_kind must NOT have implant_kind fabricated.
    assert "implant_kind" not in m1["cad"]["implant_pose"]


@pytest.mark.parametrize("bad_version", [0, -1, 3, 99, True, "1", 1.0, None])
def test_migrate_rejects_unknown_future_and_invalid_versions(bad_version: Any) -> None:
    p = _make_v1_session()
    p["version"] = bad_version
    with pytest.raises(sa.SessionMigrationError):
        sa.migrate_session_payload(p)


def test_migrate_fails_closed_on_bad_frame_format_and_inconsistent_lock() -> None:
    p_frame = _make_v1_session()
    p_frame["frame"] = "CBCT_RAS"
    with pytest.raises(sa.SessionMigrationError, match="UNSUPPORTED_COORDINATE_FRAME"):
        sa.migrate_session_payload(p_frame)

    p_no_frame = _make_v1_session()
    del p_no_frame["frame"]
    with pytest.raises(sa.SessionMigrationError, match="MISSING_FRAME_DECLARATION"):
        sa.migrate_session_payload(p_no_frame)

    p_fmt = _make_v1_session()
    p_fmt["format"] = "other-format"
    with pytest.raises(sa.SessionMigrationError, match="UNSUPPORTED_SESSION_FORMAT"):
        sa.migrate_session_payload(p_fmt)

    p_lock = _make_v1_session(user_edited=True, requires_doctor_confirmation=False)
    with pytest.raises(sa.SessionMigrationError, match="CLINICAL_LOCK_INCONSISTENT"):
        sa.migrate_session_payload(p_lock)

    p_nan = _make_v1_session()
    p_nan["cad"]["canal_radius_mm"] = math.nan
    with pytest.raises(sa.SessionIntegrityError, match="NON_FINITE_NUMBER"):
        sa.migrate_session_payload(p_nan)

    p_phi = _make_v1_session()
    p_phi["note"] = "Nguyen Van A"
    with pytest.raises(sa.SessionSecurityError) as exc_info:
        sa.migrate_session_payload(p_phi)
    assert "Nguyen Van A" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Clinician Recovery Diff Summary
# ---------------------------------------------------------------------------


def test_diff_identical_and_int_float_equivalence_zero_phi() -> None:
    base = _make_v1_session(platform_lps=[1, 2, 3])
    same = _make_v1_session(platform_lps=[1.0, 2.0, 3.0])
    diff = sa.compute_session_recovery_diff(base, same)
    assert diff.added_implants == ()
    assert diff.removed_implants == ()
    assert diff.moved_implants_mm == {}
    assert diff.sleeve_or_kit_changed is False
    assert diff.guide_options_changed is False
    assert "Không phát hiện thay đổi" in diff.summary_vi
    phi_f06_guard.validate_clean_identifier(diff.summary_vi, field_name="summary_vi", max_len=512)


def test_diff_detects_translate_tilt_length_add_remove_sleeve_and_guide() -> None:
    base = _make_v1_session(platform_lps=[0.0, 0.0, 0.0], axis_lps=[0.0, 0.0, -1.0], length_mm=10.0)
    moved = _make_v1_session(platform_lps=[3.0, 4.0, 0.0], axis_lps=[0.0, 0.0, -1.0], length_mm=10.0)
    d_move = sa.compute_session_recovery_diff(base, moved)
    assert d_move.moved_implants_mm == {"FDI-36": pytest.approx(5.0)}
    assert "FDI-36: 5.00 mm" in d_move.summary_vi
    assert d_move.sleeve_or_kit_changed is False
    assert d_move.guide_options_changed is False

    # Pure tilt (platform fixed, axis rotated 90 deg, length 10 mm -> apex delta = 10*sqrt(2)).
    tilted = _make_v1_session(platform_lps=[0.0, 0.0, 0.0], axis_lps=[1.0, 0.0, 0.0], length_mm=10.0)
    d_tilt = sa.compute_session_recovery_diff(base, tilted)
    assert d_tilt.moved_implants_mm["FDI-36"] == pytest.approx(round(10.0 * math.sqrt(2.0), 3))

    # Pure length change (platform fixed, axis fixed, length 10 -> 12 mm).
    longer = _make_v1_session(platform_lps=[0.0, 0.0, 0.0], axis_lps=[0.0, 0.0, -1.0], length_mm=12.0)
    d_len = sa.compute_session_recovery_diff(base, longer)
    assert d_len.moved_implants_mm["FDI-36"] == pytest.approx(2.0)

    # Sleeve/kit + guide window changes.
    changed_sk_guide = _make_v1_session(
        platform_lps=[0.0, 0.0, 0.0],
        catalog_ref="nobel_active_43_10",
        guide_windows=[
            {
                "window_id": 1,
                "center_lps": [1.0, 1.0, 1.0],
                "x_axis_lps": [1.0, 0.0, 0.0],
                "up_axis_lps": [0.0, 1.0, 0.0],
                "size_mm": [4.0, 4.0, 4.0],
                "source": "manual",
                "size_source": "user",
                "fdi": 36,
            }
        ],
    )
    d_sk = sa.compute_session_recovery_diff(base, changed_sk_guide)
    assert d_sk.sleeve_or_kit_changed is True
    assert d_sk.guide_options_changed is True
    assert "sleeve hoặc bộ kit" in d_sk.summary_vi
    assert "tùy chọn máng hướng dẫn" in d_sk.summary_vi
    phi_f06_guard.validate_clean_identifier(d_sk.summary_vi, field_name="summary_vi", max_len=512)

    # Added from None (crash before first manual save).
    d_add_first = sa.compute_session_recovery_diff(None, base)
    assert d_add_first.added_implants == ("FDI-36",)
    assert d_add_first.removed_implants == ()
    assert d_add_first.sleeve_or_kit_changed is False


def test_diff_multi_implant_dict_and_list_and_error_cases() -> None:
    saved = {
        "cad": {
            "implants": {
                "impl_36": {"platform_lps": [0.0, 0.0, 0.0], "sleeve_id": "slv_5mm"},
                "impl_37": {"platform_lps": [10.0, 0.0, 0.0]},
            },
            "guide_thickness_mm": 2.5,
        }
    }
    auto = {
        "cad": {
            "implants": {
                "impl_36": {"platform_lps": [0.0, 1.25, 0.0], "sleeve_id": "slv_6mm"},
                "impl_46": {"platform_lps": [20.0, 0.0, 0.0]},
            },
            "guide_thickness_mm": 3.0,
        }
    }
    diff = sa.compute_session_recovery_diff(saved, auto)
    assert diff.added_implants == ("impl_46",)
    assert diff.removed_implants == ("impl_37",)
    assert diff.moved_implants_mm == {"impl_36": pytest.approx(1.25)}
    assert diff.sleeve_or_kit_changed is True
    assert diff.guide_options_changed is True
    phi_f06_guard.validate_clean_identifier(diff.summary_vi, field_name="summary_vi", max_len=512)

    # Multi-implant list format with FDI key.
    list_diff = sa.compute_session_recovery_diff(
        {"cad": {"implants": [{"fdi": 36, "platform_lps": [0.0, 0.0, 0.0]}]}},
        {
            "cad": {
                "implants": [
                    {"fdi": 36, "platform_lps": [0.0, 0.0, 2.0]},
                    {"fdi": 46, "platform_lps": [5.0, 0.0, 0.0]},
                ]
            }
        },
    )
    assert list_diff.added_implants == ("FDI-46",)
    assert list_diff.removed_implants == ()
    assert list_diff.moved_implants_mm == {"FDI-36": pytest.approx(2.0)}

    # Invalid vector / negative length / PHI in implant id must fail closed.
    with pytest.raises(sa.SessionAutosaveError):
        sa.compute_session_recovery_diff(
            {"cad": {"implants": {"impl_1": {"platform_lps": [0.0, 0.0]}}}},
            {"cad": {"implants": {"impl_1": {"platform_lps": [1.0, 0.0, 0.0]}}}},
        )
    with pytest.raises(sa.SessionAutosaveError, match="INVALID_IMPLANT_LENGTH"):
        sa.compute_session_recovery_diff(
            _make_v1_session(length_mm=10.0),
            _make_v1_session(length_mm=-2.0),
        )
    with pytest.raises(sa.SessionSecurityError) as exc_info:
        sa.compute_session_recovery_diff(
            {},
            {"cad": {"implants": {"Nguyen Van A": {"platform_lps": [0.0, 0.0, 0.0]}}}},
        )
    assert "Nguyen Van A" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Adversarial Pre-Audit Regression Tests (P1/P2 Fixes)
# ---------------------------------------------------------------------------


def test_real_clinic_session_with_empty_audit_note_roundtrips(tmp_path: Path) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "clinic_as")
    case_key = "clinic_lower_" + "a" * 32
    payload = _make_v1_session(
        case_id="IVN-" + "A" * 32,
        bundle_ref=case_key,
    )
    payload["data_kind"] = "LOCAL_CLINIC_CBCT"
    payload["real_fdi_confirmed_by"] = "BAC-SI-TAI-MAY"
    payload["gate"]["log"].append(
        {
            "t": "2026-12-19T03:10:00Z",
            "artifact": "approved_plan",
            "from": "superseded",
            "to": "under_review",
            "by": "BAC-SI-TAI-MAY",
            "note": "",
        }
    )
    payload.pop("content_sha256", None)
    payload["content_sha256"] = _canonical_sha(payload)

    snap = mgr.save_snapshot(case_key, payload, saved_utc="2026-12-19T04:10:00Z")
    rec = mgr.find_latest_recoverable_snapshot(case_key)
    assert rec is not None and rec.payload_sha256 == snap.payload_sha256
    migrated = sa.migrate_session_payload(rec.payload)
    assert migrated["version"] == 2
    assert migrated["gate"]["log"][-1]["note"] == ""
    diff = sa.compute_session_recovery_diff(payload, migrated)
    assert diff.moved_implants_mm == {}

    # Whitespace-only note and empty bundle_ref must still fail closed.
    bad_note = copy.deepcopy(payload)
    bad_note["gate"]["log"][-1]["note"] = "   "
    with pytest.raises(sa.SessionSecurityError):
        mgr.save_snapshot(case_key, bad_note)
    bad_ref = copy.deepcopy(payload)
    bad_ref["bundle_ref"] = ""
    with pytest.raises(sa.SessionSecurityError):
        mgr.save_snapshot(case_key, bad_ref)


def test_corrupt_slot_1_does_not_overwrite_intact_slot_2_and_staging_failure_preserves_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as_rot", max_slots=3)
    for x in (1.0, 2.0, 3.0):
        mgr.save_snapshot("CASE-ROT", _make_v1_session(platform_lps=[x, 0.0, 0.0]))

    # Corrupt intermediate slot 1 -> saving v4 must keep intact v1 in slot 2!
    mgr.slot_path(1).write_text("{corrupt_slot_1", encoding="utf-8")
    mgr.save_snapshot("CASE-ROT", _make_v1_session(platform_lps=[4.0, 0.0, 0.0]))
    assert mgr.read_slot(0).payload["cad"]["implant_pose"]["platform_lps"] == [4.0, 0.0, 0.0]
    assert mgr.read_slot(1).payload["cad"]["implant_pose"]["platform_lps"] == [3.0, 0.0, 0.0]
    assert mgr.read_slot(2).payload["cad"]["implant_pose"]["platform_lps"] == [1.0, 0.0, 0.0]

    # Simulate ENOSPC during temp staging -> all 3 existing slots remain untouched!
    def fail_stage(*args: Any, **kwargs: Any) -> Path:
        raise sa.SessionAutosaveError("ATOMIC_WRITE_FAILED")

    monkeypatch.setattr(sa, "_stage_temp_bytes", fail_stage)
    with pytest.raises(sa.SessionAutosaveError, match="ATOMIC_WRITE_FAILED"):
        mgr.save_snapshot("CASE-ROT", _make_v1_session(platform_lps=[5.0, 0.0, 0.0]))
    assert mgr.read_slot(0).payload["cad"]["implant_pose"]["platform_lps"] == [4.0, 0.0, 0.0]
    assert mgr.read_slot(1).payload["cad"]["implant_pose"]["platform_lps"] == [3.0, 0.0, 0.0]
    assert mgr.read_slot(2).payload["cad"]["implant_pose"]["platform_lps"] == [1.0, 0.0, 0.0]
    assert list((tmp_path / "as_rot").glob("*.tmp")) == []

    # Simulate mid-rotation failure (slot 1 -> slot 2 succeeds, slot 0 -> slot 1 fails):
    # latest snapshot (slot 0) and slot 1 remain intact with zero temp leftovers.
    real_replace = sa.atomic_replace_with_retry

    def fail_on_slot1(src: Any, dst: Any, **kwargs: Any) -> Path:
        if Path(dst).name == "autosave_1.ivnsess.json":
            raise OSError("mid-rotation failure")
        return real_replace(src, dst, **kwargs)

    monkeypatch.undo()
    monkeypatch.setattr(sa, "atomic_replace_with_retry", fail_on_slot1)
    with pytest.raises(sa.SessionAutosaveError, match="ATOMIC_WRITE_FAILED"):
        mgr.save_snapshot("CASE-ROT", _make_v1_session(platform_lps=[5.0, 0.0, 0.0]))
    assert mgr.read_slot(0).payload["cad"]["implant_pose"]["platform_lps"] == [4.0, 0.0, 0.0]
    assert mgr.read_slot(1).payload["cad"]["implant_pose"]["platform_lps"] == [3.0, 0.0, 0.0]
    assert list((tmp_path / "as_rot").glob("*.tmp")) == []


def test_io_error_on_slot_0_falls_back_and_read_error_is_zero_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as_io")
    mgr.save_snapshot("CASE-IO", _make_v1_session(platform_lps=[1.0, 0.0, 0.0]))
    mgr.save_snapshot("CASE-IO", _make_v1_session(platform_lps=[2.0, 0.0, 0.0]))

    real_open = os.open

    def fail_open_slot0(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path).name == "autosave_0.ivnsess.json":
            raise OSError(5, "Input/output error", "/Users/secret/patient.dcm")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail_open_slot0)
    rec = mgr.find_latest_recoverable_snapshot("CASE-IO")
    assert rec is not None and rec.slot_index == 1
    assert rec.payload["cad"]["implant_pose"]["platform_lps"] == [1.0, 0.0, 0.0]

    monkeypatch.setattr(os, "open", real_open)

    def fail_read(fd: int, n: int) -> bytes:
        raise OSError(5, "disk read failed", "/Users/secret/patient.dcm")

    monkeypatch.setattr(os, "read", fail_read)
    with pytest.raises(sa.SessionIntegrityError, match="FILE_READ_FAILED") as exc_info:
        mgr.read_slot(0)
    assert "secret" not in str(exc_info.value)
    assert "patient" not in str(exc_info.value)


def test_hmac_compare_digest_used_and_depth_node_dos_guarded_before_canonicalize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as_dos")
    mgr.save_snapshot("CASE-DOS", _make_v1_session())

    seen: list[tuple[str, str]] = []
    real_cmp = sa.hmac.compare_digest

    def spy_cmp(a: str, b: str) -> bool:
        seen.append((a, b))
        return real_cmp(a, b)

    monkeypatch.setattr(sa.hmac, "compare_digest", spy_cmp)
    snap = mgr.read_slot(0)
    assert len(seen) == 1 and seen[0] == (snap.payload_sha256, snap.payload_sha256)

    # Depth 400 and 100,050-node payloads must hit DoS limits BEFORE _canonical_json_bytes runs.
    deep_raw = (
        '{"schema":"dibix.session_autosave.v1","payload_schema_version":2,'
        '"saved_utc":"2026-12-19T04:00:00Z","case_key":"CASE-DOS",'
        '"payload_sha256":"' + "0" * 64 + '","payload":{"a":' + "[" * 400 + "]" * 400 + "}}"
    )
    mgr.slot_path(0).write_text(deep_raw, encoding="utf-8")
    with pytest.raises(sa.SessionSecurityError, match="PAYLOAD_MAX_DEPTH_EXCEEDED"):
        mgr.read_slot(0)

    many_raw = (
        '{"schema":"dibix.session_autosave.v1","payload_schema_version":2,'
        '"saved_utc":"2026-12-19T04:00:00Z","case_key":"CASE-DOS",'
        '"payload_sha256":"' + "0" * 64 + '","payload":{"x":[' + ",".join("0" for _ in range(100_050)) + "]}}"
    )
    mgr.slot_path(0).write_text(many_raw, encoding="utf-8")
    with pytest.raises(sa.SessionSecurityError, match="PAYLOAD_MAX_NODES_EXCEEDED"):
        mgr.read_slot(0)

    # Oversized write rejects with PAYLOAD_TOO_LARGE before PHI scanning.
    with pytest.raises(sa.SessionSecurityError, match="PAYLOAD_TOO_LARGE"):
        mgr.save_snapshot("CASE-DOS", {"version": 2, "pad": "a" * sa.MAX_PAYLOAD_BYTES})


def test_migration_rejects_omitted_lock_ai_approval_unlogged_approval_and_future_migration_record() -> None:
    p_missing = _make_v1_session(user_edited=True, requires_doctor_confirmation=True)
    del p_missing["cad"]["requires_doctor_confirmation"]
    with pytest.raises(sa.SessionMigrationError, match="CLINICAL_LOCK_INCONSISTENT"):
        sa.migrate_session_payload(p_missing)

    p_gate_edited = _make_v1_session(user_edited=False, requires_doctor_confirmation=False)
    with pytest.raises(sa.SessionMigrationError, match="CLINICAL_LOCK_INCONSISTENT"):
        sa.migrate_session_payload(p_gate_edited)

    p_under_review_edited = _make_v1_session(user_edited=False, requires_doctor_confirmation=False)
    p_under_review_edited["gate"]["artifacts"]["implant_candidates"]["state"] = "under_review"
    p_under_review_edited["gate"]["log"].append(
        {
            "t": "2026-12-19T03:06:00Z",
            "artifact": "implant_candidates",
            "from": "edited_by_clinician",
            "to": "under_review",
            "by": "reviewer-" + "0123456789abcdef" * 4,
            "note": "submit",
        }
    )
    with pytest.raises(sa.SessionMigrationError, match="CLINICAL_LOCK_INCONSISTENT"):
        sa.migrate_session_payload(p_under_review_edited)

    p_ai_approve = _make_v1_session()
    p_ai_approve["gate"]["artifacts"]["approved_plan"]["state"] = "approved"
    p_ai_approve["gate"]["log"].append(
        {
            "t": "2026-12-19T03:10:00Z",
            "artifact": "approved_plan",
            "from": "under_review",
            "to": "approved",
            "by": "A.I.",
            "note": "auto",
        }
    )
    with pytest.raises(sa.SessionMigrationError, match="AI_AUTO_APPROVE_FORBIDDEN"):
        sa.migrate_session_payload(p_ai_approve)

    p_ai_edit = _make_v1_session()
    p_ai_edit["gate"]["log"].append(
        {
            "t": "2026-12-19T03:10:00Z",
            "artifact": "implant_candidates",
            "from": "draft_ai",
            "to": "edited_by_clinician",
            "by": "claude",
            "note": "edit",
        }
    )
    with pytest.raises(sa.SessionMigrationError, match="AI_CLINICAL_ACTION_FORBIDDEN"):
        sa.migrate_session_payload(p_ai_edit)

    p_unlogged_approve = _make_v1_session()
    p_unlogged_approve["gate"]["artifacts"]["approved_plan"]["state"] = "approved"
    with pytest.raises(sa.SessionMigrationError, match="UNLOGGED_APPROVAL_STATE"):
        sa.migrate_session_payload(p_unlogged_approve)

    p_missing_log_approve = copy.deepcopy(p_unlogged_approve)
    del p_missing_log_approve["gate"]["log"]
    with pytest.raises(sa.SessionMigrationError, match="UNLOGGED_APPROVAL_STATE"):
        sa.migrate_session_payload(p_missing_log_approve)

    p_future_mig = sa.migrate_session_payload(_make_v1_session())
    p_future_mig["schema_migrations"].append({"from_version": 2, "to_version": 3, "policy": "future"})
    with pytest.raises(sa.SessionMigrationError, match="UNSUPPORTED_SCHEMA_MIGRATION_RECORD"):
        sa.migrate_session_payload(p_future_mig)


def test_sentinel_rejects_phi_timestamp_and_reparse_tag_only_junction_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = sa.SessionAutosaveManager(tmp_path / "as_sent")
    mgr.save_snapshot("CASE-S", _make_v1_session(), saved_utc="2026-12-19T05:00:00Z")
    mgr.sentinel_path().write_text(
        json.dumps(
            {
                "schema": sa.STATE_SCHEMA,
                "cases": {"CASE-S": {"dirty": False, "last_autosave_utc": "Nguyen Van A"}},
            }
        ),
        encoding="utf-8",
    )
    assert mgr.has_unrecovered_crash("CASE-S") is True

    # Uncollapsed junction/../target with st_reparse_tag only (st_file_attributes=0)
    junction_dir = tmp_path / "junc_dir"
    junction_dir.mkdir()
    target_dir = tmp_path / "junc_target"
    target_dir.mkdir()
    real_lstat = os.lstat

    def fake_lstat_tag_only(path: Any, *args: Any, **kwargs: Any) -> Any:
        st = real_lstat(path, *args, **kwargs)
        if Path(path) == junction_dir:
            return SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o755,
                st_file_attributes=0,
                st_reparse_tag=0xA0000003,
            )
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat_tag_only)
    with pytest.raises(sa.SessionSecurityError, match="SYMLINK_OR_REPARSE_DETECTED"):
        sa.SessionAutosaveManager(os.path.join(str(junction_dir), "..", "junc_target"))


def test_diff_edge_cases_duplicates_length_only_zero_axis_submicron_and_empty_windows() -> None:
    # Duplicate implant IDs fail closed instead of silently overwriting.
    with pytest.raises(sa.SessionAutosaveError, match="DUPLICATE_IMPLANT_ID"):
        sa.compute_session_recovery_diff(
            {},
            {
                "cad": {
                    "implants": [
                        {"fdi": 36, "platform_lps": [0.0, 0.0, 0.0]},
                        {"fdi": 36, "platform_lps": [5.0, 0.0, 0.0]},
                    ]
                }
            },
        )
    with pytest.raises(sa.SessionAutosaveError, match="DUPLICATE_IMPLANT_ID"):
        sa.compute_session_recovery_diff(
            {},
            {
                "cad": {"implants": {"impl_1": {"platform_lps": [0.0, 0.0, 0.0]}}},
                "implants": {"impl_1": {"platform_lps": [2.0, 0.0, 0.0]}},
            },
        )

    # Length change with axis_lps omitted still reports apical displacement.
    d_len_no_axis = sa.compute_session_recovery_diff(
        {"site_fdi": 36, "cad": {"implant_pose": {"platform_lps": [0.0, 0.0, 0.0], "length_mm": 10.0}}},
        {"site_fdi": 36, "cad": {"implant_pose": {"platform_lps": [0.0, 0.0, 0.0], "length_mm": 12.0}}},
    )
    assert d_len_no_axis.moved_implants_mm == {"FDI-36": pytest.approx(2.0)}

    # Degenerate zero axis fails closed.
    with pytest.raises(sa.SessionAutosaveError, match="INVALID_IMPLANT_AXIS"):
        sa.compute_session_recovery_diff(
            {"site_fdi": 36, "cad": {"implant_pose": {"platform_lps": [0.0, 0.0, 0.0], "axis_lps": [0.0, 0.0, 0.0], "length_mm": 10.0}}},
            {"site_fdi": 36, "cad": {"implant_pose": {"platform_lps": [0.0, 0.0, 0.0], "axis_lps": [0.0, 0.0, -1.0], "length_mm": 10.0}}},
        )

    # Sub-micron noise does not emit bogus "0.00 mm"; 0.004 mm renders with 3 decimals.
    d_sub = sa.compute_session_recovery_diff(
        {"site_fdi": 36, "cad": {"implant_pose": {"platform_lps": [0.0, 0.0, 0.0]}}},
        {"site_fdi": 36, "cad": {"implant_pose": {"platform_lps": [0.0002, 0.0, 0.0]}}},
    )
    assert d_sub.moved_implants_mm == {}
    d_tiny = sa.compute_session_recovery_diff(
        {"site_fdi": 36, "cad": {"implant_pose": {"platform_lps": [0.0, 0.0, 0.0]}}},
        {"site_fdi": 36, "cad": {"implant_pose": {"platform_lps": [0.004, 0.0, 0.0]}}},
    )
    assert d_tiny.moved_implants_mm == {"FDI-36": pytest.approx(0.004)}
    assert "FDI-36: 0.004 mm" in d_tiny.summary_vi

    # Empty guide_windows list vs None produces no spurious guide change.
    d_empty = sa.compute_session_recovery_diff(None, _make_v1_session(guide_windows=[]))
    assert d_empty.guide_options_changed is False
    assert d_empty.sleeve_or_kit_changed is False


# ---------------------------------------------------------------------------
# 4-Archive BSR + OSS Parity Verification Regression Tests
# ---------------------------------------------------------------------------


def test_provenance_hashes_with_digit_runs_roundtrip_and_zero_phi_remains_strict(tmp_path: Path) -> None:
    h_digits = "ab" + "0123456789" + "0" * 52
    h_phone = "0901234567" + "abcdef" * 9
    h16_digits = "1234567890abcdef"
    h_alt = "f" * 64

    payload = _make_v1_session()
    payload["bundle_manifest_sha256"] = h_digits
    payload["dcm_sha256_16"] = h16_digits
    payload["source_hashes"] = {
        "arrays.npz": h_digits,
        "meta.json": h_phone,
        "seg.npz": h_digits,
        "seg_meta.json": h_phone,
        "ios.stl": h_digits,
    }
    payload["provenance"] = {
        "cbct_sha256": h_digits,
        "dcm_sha256": h_phone,
        "ios_sha256": h_digits,
        "volume_sha256": h_digits,
        "meta_sha256": h_phone,
        "mask_sha256": h_digits,
        "input_sha256": h_phone,
        "seg_input_sha256": h_digits,
    }
    payload.pop("content_sha256", None)
    payload["content_sha256"] = _canonical_sha(payload)

    mgr = sa.SessionAutosaveManager(tmp_path / "as_prov")
    snap = mgr.save_snapshot("CASE-PROV", payload, saved_utc="2026-12-19T06:00:00Z")
    rec = mgr.find_latest_recoverable_snapshot("CASE-PROV")
    assert rec is not None and rec.payload_sha256 == snap.payload_sha256
    assert rec.payload["source_hashes"]["arrays.npz"] == h_digits
    assert rec.payload["provenance"]["ios_sha256"] == h_digits

    migrated = sa.migrate_session_payload(rec.payload)
    assert migrated["source_hashes"] == payload["source_hashes"]
    assert migrated["provenance"] == payload["provenance"]
    assert migrated["dcm_sha256_16"] == h16_digits
    assert sa.compute_session_recovery_diff(payload, migrated).provenance_changed is False

    # Changing CBCT/IOS provenance hash must be flagged in recovery diff.
    changed = copy.deepcopy(payload)
    changed["source_hashes"]["ios.stl"] = h_alt
    diff = sa.compute_session_recovery_diff(payload, changed)
    assert diff.provenance_changed is True
    assert "CBCT hoặc IOS" in diff.summary_vi
    phi_f06_guard.validate_clean_identifier(diff.summary_vi, field_name="summary_vi", max_len=512)

    # Zero-PHI stays strict on bad keys, malformed hashes, and free-text notes.
    for bad_key in ("PatientName.json", "NguyenVanA.stl", "HU850.npz"):
        bad = _make_v1_session()
        bad["source_hashes"] = {bad_key: h_digits}
        with pytest.raises(sa.SessionSecurityError) as exc_info:
            mgr.save_snapshot("CASE-PROV", bad)
        assert bad_key not in str(exc_info.value)

    for bad_hash in (h_digits[:-1], h_digits + "a", h_digits.upper(), "g" + h_digits[1:]):
        bad = _make_v1_session()
        bad["provenance"] = {"cbct_sha256": bad_hash}
        with pytest.raises(sa.SessionSecurityError):
            mgr.save_snapshot("CASE-PROV", bad)

    bad_16 = _make_v1_session()
    bad_16["dcm_sha256_16"] = h16_digits[:-1]
    with pytest.raises(sa.SessionSecurityError):
        mgr.save_snapshot("CASE-PROV", bad_16)

    bad_note = _make_v1_session()
    bad_note["note"] = h_phone
    with pytest.raises(sa.SessionSecurityError) as exc_info:
        mgr.save_snapshot("CASE-PROV", bad_note)
    assert h_phone not in str(exc_info.value)


def test_registration_rigid_transform_and_rms_qc_enforced_and_diffed(tmp_path: Path) -> None:
    rigid_mat = [
        [0.0, -1.0, 0.0, 12.5],
        [1.0, 0.0, 0.0, -4.0],
        [0.0, 0.0, 1.0, 3.25],
        [0.0, 0.0, 0.0, 1.0],
    ]
    qc = {
        "surface_rms_mm": 0.3547,
        "heldout_tre_mm": 0.42,
        "fit_rms_mm": 0.28,
        "icp_fitness": 0.71,
        "observability_ratio": 0.4822,
        "failed_checks": [],
        "mode": "triplet",
        "preset_source": "bsr_observed",
        "requires_doctor_confirmation": True,
        "estimated": False,
    }
    payload = _make_v1_session()
    payload["cad"]["registration_matrix_lps"] = rigid_mat
    payload["registration_qc"] = qc
    payload.pop("content_sha256", None)
    payload["content_sha256"] = _canonical_sha(payload)

    mgr = sa.SessionAutosaveManager(tmp_path / "as_reg")
    mgr.save_snapshot("CASE-REG", payload, saved_utc="2026-12-19T06:05:00Z")
    rec = mgr.find_latest_recoverable_snapshot("CASE-REG")
    assert rec is not None
    assert rec.payload["cad"]["registration_matrix_lps"] == rigid_mat
    assert rec.payload["registration_qc"] == qc

    migrated = sa.migrate_session_payload(rec.payload)
    assert migrated["cad"]["registration_matrix_lps"] == rigid_mat
    assert migrated["registration_qc"] == qc

    # Fail-closed null RMS/TRE values remain accepted without coercing to 0.0.
    p_null_rms = copy.deepcopy(payload)
    p_null_rms["registration_qc"]["surface_rms_mm"] = None
    p_null_rms["registration_qc"]["heldout_tre_mm"] = None
    assert mgr.save_snapshot("CASE-REG", p_null_rms).payload["registration_qc"]["surface_rms_mm"] is None

    # Diff flags RMS-only and matrix-only changes.
    p_rms = copy.deepcopy(payload)
    p_rms["registration_qc"]["surface_rms_mm"] = 0.62
    d_rms = sa.compute_session_recovery_diff(payload, p_rms)
    assert d_rms.registration_changed is True
    assert "RMS" in d_rms.summary_vi
    phi_f06_guard.validate_clean_identifier(d_rms.summary_vi, field_name="summary_vi", max_len=512)

    p_mat = copy.deepcopy(payload)
    p_mat["cad"]["registration_matrix_lps"][0][3] = 15.0
    assert sa.compute_session_recovery_diff(payload, p_mat).registration_changed is True

    # Non-rigid / reflected / scaled / bool / wrong-shape matrices must fail closed everywhere.
    bad_matrices = [
        [[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[1.0, 0.2, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 2.0]],
        [[True, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ]
    for bad_m in bad_matrices:
        bad = copy.deepcopy(payload)
        bad["cad"]["registration_matrix_lps"] = bad_m
        with pytest.raises(sa.SessionMigrationError, match="NON_RIGID_REGISTRATION_TRANSFORM"):
            mgr.save_snapshot("CASE-REG", bad)
        with pytest.raises(sa.SessionMigrationError, match="NON_RIGID_REGISTRATION_TRANSFORM"):
            sa.migrate_session_payload(bad)
        with pytest.raises(sa.SessionMigrationError, match="NON_RIGID_REGISTRATION_TRANSFORM"):
            sa.compute_session_recovery_diff(payload, bad)

    # Rehashed non-rigid matrix on disk must fail closed on recovery.
    s0 = mgr.slot_path(0)
    env = _read_raw_envelope(s0)
    env["payload"]["cad"]["registration_matrix_lps"] = bad_matrices[0]
    env["payload_sha256"] = _canonical_sha(env["payload"])
    s0.write_text(json.dumps(env), encoding="utf-8")
    with pytest.raises(sa.SessionMigrationError, match="NON_RIGID_REGISTRATION_TRANSFORM"):
        mgr.find_latest_recoverable_snapshot("CASE-REG")

    # Invalid RMS / fitness / registration_qc types fail closed.
    for bad_qc in (
        {"surface_rms_mm": -0.1},
        {"icp_fitness": 1.2},
        {"heldout_tre_mm": True},
        {"failed_checks": [123]},
        "not_a_dict",
    ):
        bad = copy.deepcopy(payload)
        bad["registration_qc"] = bad_qc
        with pytest.raises(sa.SessionIntegrityError):
            mgr.save_snapshot("CASE-REG", bad)


def test_bsr_observed_sleeve_kit_guide_canal_and_review_lock_diff() -> None:
    base = _make_v1_session()

    for key, new_val in (
        ("kit_ref", "straumann_blx_kit_v2"),
        ("catalog_version", "2026.12"),
        ("sleeve_inner_diameter_mm", 4.95),
        ("driver_length_mm", 21.107),
    ):
        changed = copy.deepcopy(base)
        changed["cad"][key] = new_val
        assert sa.compute_session_recovery_diff(base, changed).sleeve_or_kit_changed is True

    p_diam = copy.deepcopy(base)
    p_diam["cad"]["implant_pose"]["diameter_mm"] = 4.5
    assert sa.compute_session_recovery_diff(base, p_diam).sleeve_or_kit_changed is True

    for key, new_val in (
        ("endo_thickness_mm", 0.5),
        ("tube_gap_g_mm", 0.2),
        ("lip_width_mm", 0.5),
        ("sw_tube_wall_mm", 2.7),
        ("handpiece_head_diameter_mm", 9.0),
        ("insertion_axis_lps", [0.0, 0.0, 1.0]),
        ("undercut", "blockout"),
        ("drill_stop", {"min_thickness_mm": 2.25, "opening_angle_deg": 150.0}),
        ("gingival_curve", [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        ("edited_rim", [[0.0, 0.0, 1.0], [5.0, 0.0, 1.0]]),
    ):
        changed = copy.deepcopy(base)
        changed["cad"][key] = new_val
        assert sa.compute_session_recovery_diff(base, changed).guide_options_changed is True

    p_canal = copy.deepcopy(base)
    p_canal["cad"]["canal_radius_mm"] = 1.75
    d_canal = sa.compute_session_recovery_diff(base, p_canal)
    assert d_canal.canal_changed is True
    assert "ống thần kinh" in d_canal.summary_vi

    p_lock = copy.deepcopy(base)
    p_lock["gate"]["intake_block_reasons"] = ["Hồ sơ đang tạm khóa QC."]
    d_lock = sa.compute_session_recovery_diff(base, p_lock)
    assert d_lock.review_lock_changed is True
    assert "ReviewGraph" in d_lock.summary_vi

    # All-flags-changed summary stays <= 512 chars and clean through phi_f06_guard.
    all_changed = copy.deepcopy(base)
    all_changed["site_fdi"] = 46
    all_changed["bundle_manifest_sha256"] = "f" * 64
    all_changed["cad"]["registration_matrix_lps"][0][3] = 2.0
    all_changed["cad"]["canal_radius_mm"] = 2.0
    all_changed["cad"]["kit_ref"] = "nobel_kit"
    all_changed["cad"]["sw_tube_wall_mm"] = 3.0
    all_changed["gate"]["intake_block_reasons"] = ["Khóa mới."]
    d_all = sa.compute_session_recovery_diff(base, all_changed)
    assert d_all.added_implants == ("FDI-46",)
    assert d_all.removed_implants == ("FDI-36",)
    assert d_all.sleeve_or_kit_changed is True
    assert d_all.guide_options_changed is True
    assert d_all.provenance_changed is True
    assert d_all.registration_changed is True
    assert d_all.canal_changed is True
    assert d_all.review_lock_changed is True
    assert len(d_all.summary_vi) <= 512
    phi_f06_guard.validate_clean_identifier(d_all.summary_vi, field_name="summary_vi", max_len=512)


def test_review_graph_stale_v1_approval_upstream_cycle_and_save_snapshot_cs2_locks(
    tmp_path: Path,
) -> None:
    reviewer = "reviewer-" + "0123456789abcdef" * 4

    # Stale v1 human approval followed by new version 2 without v2 human approval fails closed.
    p_stale = _make_v1_session()
    p_stale["gate"]["artifacts"]["anatomy_canal"]["version"] = 2
    p_stale["gate"]["artifacts"]["anatomy_canal"]["state"] = "approved"
    p_stale["gate"]["log"].extend(
        [
            {
                "t": "2026-12-19T03:01:00Z",
                "artifact": "anatomy_canal",
                "from": "draft_ai",
                "to": "under_review",
                "by": reviewer,
                "note": "review v1",
            },
            {
                "t": "2026-12-19T03:02:00Z",
                "artifact": "anatomy_canal",
                "from": "under_review",
                "to": "approved",
                "by": reviewer,
                "note": "approve v1",
            },
            {
                "t": "2026-12-19T03:03:00Z",
                "artifact": "anatomy_canal",
                "from": "approved",
                "to": "draft_ai",
                "by": "system",
                "note": "new version 2",
            },
        ]
    )
    with pytest.raises(sa.SessionMigrationError, match="UNLOGGED_APPROVAL_STATE"):
        sa.migrate_session_payload(p_stale)

    # Proper v2 re-approval passes cleanly.
    p_valid_v2 = copy.deepcopy(p_stale)
    p_valid_v2["gate"]["log"].extend(
        [
            {
                "t": "2026-12-19T03:04:00Z",
                "artifact": "anatomy_canal",
                "from": "draft_ai",
                "to": "under_review",
                "by": reviewer,
                "note": "review v2",
            },
            {
                "t": "2026-12-19T03:05:00Z",
                "artifact": "anatomy_canal",
                "from": "under_review",
                "to": "approved",
                "by": reviewer,
                "note": "approve v2",
            },
        ]
    )
    assert sa.migrate_session_payload(p_valid_v2)["version"] == 2

    # Approved artifact with unapproved upstream fails closed.
    p_bad_up = _make_v1_session()
    p_bad_up["gate"]["artifacts"]["implant_candidates"]["state"] = "approved"
    p_bad_up["gate"]["log"].append(
        {
            "t": "2026-12-19T03:06:00Z",
            "artifact": "implant_candidates",
            "from": "edited_by_clinician",
            "to": "approved",
            "by": reviewer,
            "note": "skip upstream",
        }
    )
    with pytest.raises(sa.SessionMigrationError, match="UPSTREAM_NOT_APPROVED"):
        sa.migrate_session_payload(p_bad_up)

    # Initial from=None -> approved fails closed.
    p_init_app = _make_v1_session()
    p_init_app["gate"]["log"][0]["to"] = "approved"
    p_init_app["gate"]["log"][0]["by"] = reviewer
    with pytest.raises(sa.SessionMigrationError, match="INVALID_INITIAL_APPROVAL_STATE"):
        sa.migrate_session_payload(p_init_app)

    # Missing dep, self dep, cycle, bool version fail closed.
    p_missing_dep = _make_v1_session()
    p_missing_dep["gate"]["artifacts"]["anatomy_canal"]["depends_on"] = ["nonexistent"]
    with pytest.raises(sa.SessionMigrationError, match="INVALID_GATE_DEPENDENCY"):
        sa.migrate_session_payload(p_missing_dep)

    p_self_dep = _make_v1_session()
    p_self_dep["gate"]["artifacts"]["anatomy_canal"]["depends_on"] = ["anatomy_canal"]
    with pytest.raises(sa.SessionMigrationError, match="INVALID_GATE_DEPENDENCY"):
        sa.migrate_session_payload(p_self_dep)

    p_cycle = _make_v1_session()
    p_cycle["gate"]["artifacts"]["anatomy_canal"]["depends_on"] = ["implant_candidates"]
    with pytest.raises(sa.SessionMigrationError, match="INVALID_GATE_CYCLE"):
        sa.migrate_session_payload(p_cycle)

    p_bool_ver = _make_v1_session()
    p_bool_ver["gate"]["artifacts"]["anatomy_canal"]["version"] = True
    with pytest.raises(sa.SessionMigrationError, match="INVALID_GATE_ARTIFACT_VERSION"):
        sa.migrate_session_payload(p_bool_ver)

    # save_snapshot AND rehashed recovery enforce frame, AI approval, and CS-2 lock invariants.
    mgr = sa.SessionAutosaveManager(tmp_path / "as_cs2")
    p_ras = _make_v1_session()
    p_ras["frame"] = "CBCT_RAS"
    with pytest.raises(sa.SessionMigrationError, match="UNSUPPORTED_COORDINATE_FRAME"):
        mgr.save_snapshot("CASE-CS2", p_ras)

    p_unlock = _make_v1_session(user_edited=True, requires_doctor_confirmation=False)
    with pytest.raises(sa.SessionMigrationError, match="CLINICAL_LOCK_INCONSISTENT"):
        mgr.save_snapshot("CASE-CS2", p_unlock)

    p_ai = _make_v1_session()
    p_ai["gate"]["log"].append(
        {
            "t": "2026-12-19T03:09:00Z",
            "artifact": "approved_plan",
            "from": "under_review",
            "to": "approved",
            "by": "claude",
            "note": "auto",
        }
    )
    with pytest.raises(sa.SessionMigrationError, match="AI_AUTO_APPROVE_FORBIDDEN"):
        mgr.save_snapshot("CASE-CS2", p_ai)

    # Valid save, then rehashed CS-2 lock violation on disk -> fail closed on recovery.
    mgr.save_snapshot("CASE-CS2", _make_v1_session())
    s0 = mgr.slot_path(0)
    env = _read_raw_envelope(s0)
    env["payload"]["cad"]["requires_doctor_confirmation"] = False
    env["payload_sha256"] = _canonical_sha(env["payload"])
    s0.write_text(json.dumps(env), encoding="utf-8")
    with pytest.raises(sa.SessionMigrationError, match="CLINICAL_LOCK_INCONSISTENT"):
        mgr.find_latest_recoverable_snapshot("CASE-CS2")

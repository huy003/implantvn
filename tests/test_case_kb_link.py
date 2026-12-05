"""Unit & integration tests cho A8-02: salt bí mật theo ca và nối KnowledgeBase với cases/<id>/plan/.

100% SYNTHETIC — không dữ liệu bệnh nhân. Tương thích Python 3.9+ & Windows/macOS.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import stat
from pathlib import Path

import pytest

from ivn.case_store import (
    CASE_SALT_FILENAME,
    CaseError,
    case_knowledge_base_path,
    compute_original_name_hash,
    create_case,
    register_source,
    verify_integrity,
)
from ivn.decision import Candidate, Constraint, DecisionConfig, ImplantPlan, Objective, decide
from ivn.geom import phantom as P
from ivn.knowledge import KnowledgeBase, KnowledgeError

REVIEWER = "SYNTHETIC-REVIEWER-1"
AX = (0.0, 0.0, -1.0)


def _synthetic_config() -> DecisionConfig:
    return DecisionConfig(
        version="SYNTH-A8-02",
        approved_by=REVIEWER,
        constraints=(
            Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        ),
        objectives=(
            Objective("cost_mvnd", "min"),
            Objective("invasiveness", "min"),
            Objective("prosthetic_axis_dev_deg", "min"),
        ),
    )


def _synthetic_candidates() -> list[Candidate]:
    return [
        Candidate(
            "A",
            ImplantPlan("short", 4.0, 6.0, (0.0, 0.0, 0.0), AX, "none", None),
            {
                "cost_mvnd": 15.0,
                "invasiveness": 1.0,
                "prosthetic_axis_dev_deg": 15.0,
                "clearance_ian_mm": 3.0,
                "in_catalog": True,
            },
        ),
        Candidate(
            "C",
            ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), AX, "gbr", 200.0),
            {
                "cost_mvnd": 22.0,
                "invasiveness": 2.0,
                "prosthetic_axis_dev_deg": 5.0,
                "clearance_ian_mm": 3.0,
                "in_catalog": True,
            },
        ),
    ]


def _make_symlink_or_skip(link_path: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link_path.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if os.name == "nt":
            pytest.skip(f"Symlink creation unavailable on Windows without privilege: {exc}")
        raise


# ---------------------------------------------------------------------------
# 1. Per-case secret salt for original_name_sha256
# ---------------------------------------------------------------------------


def test_create_case_generates_secret_salt_outside_manifest_and_audit(tmp_path):
    case_dir = create_case(tmp_path, "IVN-SYNTH-046")
    salt_path = case_dir / CASE_SALT_FILENAME

    assert salt_path.is_file()
    raw_bytes = salt_path.read_bytes()
    assert b"\r" not in raw_bytes
    assert raw_bytes.endswith(b"\n")

    salt_hex = raw_bytes.decode("utf-8").strip()
    assert len(salt_hex) == 64
    assert len(bytes.fromhex(salt_hex)) == 32

    if os.name == "posix":
        assert stat.S_IMODE(salt_path.stat().st_mode) == 0o600

    manifest_text = (case_dir / "raw" / "manifest.json").read_text(encoding="utf-8")
    audit_text = (case_dir / "audit.log").read_text(encoding="utf-8")
    assert salt_hex not in manifest_text
    assert salt_hex not in audit_text
    assert CASE_SALT_FILENAME not in manifest_text
    assert CASE_SALT_FILENAME not in audit_text


def test_salted_original_name_hash_distinct_per_case_and_never_leaks_salt(tmp_path):
    case_a = create_case(tmp_path, "IVN-SYNTH-046")
    case_b = create_case(tmp_path, "IVN-SYNTH-047")

    salt_a = (case_a / CASE_SALT_FILENAME).read_text(encoding="utf-8").strip()
    salt_b = (case_b / CASE_SALT_FILENAME).read_text(encoding="utf-8").strip()
    assert salt_a != salt_b

    src = tmp_path / "Nguyen_Van_A_upper.stl"
    src.write_bytes(b"solid synth\nendsolid synth\n")

    rec_a = register_source(case_a, "ios_upper", src)
    rec_b = register_source(case_b, "ios_upper", src)

    unsalted = hashlib.sha256("Nguyen_Van_A_upper.stl".encode("utf-8")).hexdigest()
    expected_a = hmac.new(bytes.fromhex(salt_a), b"Nguyen_Van_A_upper.stl", hashlib.sha256).hexdigest()
    expected_b = hmac.new(bytes.fromhex(salt_b), b"Nguyen_Van_A_upper.stl", hashlib.sha256).hexdigest()

    assert len(rec_a["original_name_sha256"]) == 64
    assert len(rec_b["original_name_sha256"]) == 64
    assert rec_a["original_name_sha256"] == expected_a == compute_original_name_hash(case_a, src.name)
    assert rec_b["original_name_sha256"] == expected_b == compute_original_name_hash(case_b, src.name)
    assert rec_a["original_name_sha256"] != rec_b["original_name_sha256"]
    assert rec_a["original_name_sha256"] != unsalted
    assert rec_b["original_name_sha256"] != unsalted

    for cdir, salt_hex in ((case_a, salt_a), (case_b, salt_b)):
        manifest_text = (cdir / "raw" / "manifest.json").read_text(encoding="utf-8")
        audit_text = (cdir / "audit.log").read_text(encoding="utf-8")
        assert salt_hex not in manifest_text
        assert salt_hex not in audit_text
        assert "Nguyen_Van_A" not in manifest_text
        assert "Nguyen_Van_A" not in audit_text
        verify_integrity(cdir)


def test_salted_original_name_hash_for_dicom_directory_and_slice_entries(tmp_path):
    case_a = create_case(tmp_path, "IVN-SYNTH-048")
    case_b = create_case(tmp_path, "IVN-SYNTH-049")

    dcm_dir = tmp_path / "Nguyen_Van_A_cbct"
    P.write_phantom(dcm_dir)
    first_slice = sorted(dcm_dir.iterdir())[0]
    renamed_slice = dcm_dir / "Nguyen_Van_A_001.dcm"
    first_slice.rename(renamed_slice)

    rec_a = register_source(case_a, "cbct_dicom", dcm_dir)
    rec_b = register_source(case_b, "cbct_dicom", dcm_dir)

    unsalted_dir = hashlib.sha256("Nguyen_Van_A_cbct".encode("utf-8")).hexdigest()
    unsalted_slice = hashlib.sha256("Nguyen_Van_A_001.dcm".encode("utf-8")).hexdigest()

    assert rec_a["original_name_sha256"] == compute_original_name_hash(case_a, "Nguyen_Van_A_cbct")
    assert rec_b["original_name_sha256"] == compute_original_name_hash(case_b, "Nguyen_Van_A_cbct")
    assert rec_a["original_name_sha256"] != rec_b["original_name_sha256"]
    assert rec_a["original_name_sha256"] != unsalted_dir

    slice_hashes_a = {item["original_name_sha256"] for item in rec_a["files"]}
    slice_hashes_b = {item["original_name_sha256"] for item in rec_b["files"]}
    expected_slice_a = compute_original_name_hash(case_a, "Nguyen_Van_A_001.dcm")
    expected_slice_b = compute_original_name_hash(case_b, "Nguyen_Van_A_001.dcm")
    assert expected_slice_a in slice_hashes_a
    assert expected_slice_b in slice_hashes_b
    assert expected_slice_a != expected_slice_b
    assert unsalted_slice not in slice_hashes_a
    assert unsalted_slice not in slice_hashes_b

    for cdir in (case_a, case_b):
        salt_hex = (cdir / CASE_SALT_FILENAME).read_text(encoding="utf-8").strip()
        assert salt_hex not in (cdir / "raw" / "manifest.json").read_text(encoding="utf-8")
        assert salt_hex not in (cdir / "audit.log").read_text(encoding="utf-8")
        verify_integrity(cdir)


@pytest.mark.parametrize(
    "corrupt_mode",
    [
        "missing",
        "empty",
        "whitespace",
        "too_short",
        "non_hex",
        "non_utf8",
        "oversized",
        "directory",
    ],
)
def test_missing_or_corrupt_case_salt_fails_closed_without_mutating_case(tmp_path, corrupt_mode):
    case_dir = create_case(tmp_path, "IVN-SYNTH-050")
    salt_path = case_dir / CASE_SALT_FILENAME
    src = tmp_path / "Nguyen_Van_A_upper.stl"
    src.write_bytes(b"solid x\nendsolid x\n")

    manifest_before = (case_dir / "raw" / "manifest.json").read_bytes()
    audit_before = (case_dir / "audit.log").read_bytes()

    salt_path.unlink()
    if corrupt_mode == "empty":
        salt_path.write_bytes(b"")
    elif corrupt_mode == "whitespace":
        salt_path.write_text("   \n", encoding="utf-8")
    elif corrupt_mode == "too_short":
        salt_path.write_text("deadbeef\n", encoding="utf-8")
    elif corrupt_mode == "non_hex":
        salt_path.write_text("z" * 64 + "\n", encoding="utf-8")
    elif corrupt_mode == "non_utf8":
        salt_path.write_bytes(b"\xff\xfe\x00\x80\n")
    elif corrupt_mode == "oversized":
        salt_path.write_text("a" * 512 + "\n", encoding="utf-8")
    elif corrupt_mode == "directory":
        salt_path.mkdir()

    with pytest.raises(CaseError):
        register_source(case_dir, "ios_upper", src)
    with pytest.raises(CaseError):
        compute_original_name_hash(case_dir, src.name)

    # Fail closed: no files copied into raw/ios_upper and no manifest/audit mutation
    assert not (case_dir / "raw" / "ios_upper").exists()
    assert (case_dir / "raw" / "manifest.json").read_bytes() == manifest_before
    assert (case_dir / "audit.log").read_bytes() == audit_before


def test_symlink_case_salt_rejected(tmp_path):
    case_dir = create_case(tmp_path, "IVN-SYNTH-051")
    external_salt = tmp_path / "external_salt.txt"
    external_salt.write_text("a" * 64 + "\n", encoding="utf-8")
    salt_path = case_dir / CASE_SALT_FILENAME
    salt_path.unlink()
    _make_symlink_or_skip(salt_path, external_salt)

    src = tmp_path / "upper.stl"
    src.write_bytes(b"solid s\nendsolid s\n")
    with pytest.raises(CaseError):
        register_source(case_dir, "ios_upper", src)
    with pytest.raises(CaseError):
        compute_original_name_hash(case_dir, "upper.stl")


def test_compute_original_name_hash_validates_inputs(tmp_path):
    case_dir = create_case(tmp_path, "IVN-SYNTH-052")
    for bad_name in ("", None, 123):
        with pytest.raises(CaseError):
            compute_original_name_hash(case_dir, bad_name)  # type: ignore[arg-type]
    for bad_dir in ("", "   ", None, 123, tmp_path / "IVN-DOES-NOT-EXIST"):
        with pytest.raises(CaseError):
            compute_original_name_hash(bad_dir, "upper.stl")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Link KnowledgeBase to cases/<id>/plan/ + End-to-end synthetic flow
# ---------------------------------------------------------------------------


def test_end_to_end_case_store_and_knowledge_base_link(tmp_path):
    case_id = "IVN-SYNTH-046"
    case_dir = create_case(tmp_path, case_id)

    # Register source with patient-like filename
    src = tmp_path / "Nguyen_Van_A_upper.stl"
    src.write_bytes(b"solid upper\nendsolid upper\n")
    rec = register_source(case_dir, "ios_upper", src)
    assert rec["original_name_sha256"] == compute_original_name_hash(case_dir, "Nguyen_Van_A_upper.stl")
    assert rec["original_name_sha256"] != hashlib.sha256(b"Nguyen_Van_A_upper.stl").hexdigest()
    verify_integrity(case_dir)

    # Link KnowledgeBase to cases/IVN-SYNTH-046/plan/ekb.jsonl
    expected_kb_path = case_dir / "plan" / "ekb.jsonl"
    assert case_knowledge_base_path(case_dir) == expected_kb_path

    kb = KnowledgeBase.for_case(case_dir)
    assert kb.path == expected_kb_path
    assert kb.verify() == (0, None)

    # Record proposal -> review (edited) -> followup using case_id directly as case_ref
    cfg = _synthetic_config()
    cands = _synthetic_candidates()
    result = decide(cands, cfg)

    rid = kb.record_proposal(
        case_ref=case_id,
        site_fdi=46,
        candidates=cands,
        result=result,
        config=cfg,
    )
    assert expected_kb_path.is_file()

    base = cands[1].plan  # C
    moved = ImplantPlan(
        base.implant_kind,
        base.diameter_mm,
        base.length_mm,
        (0.0, 1.0, 0.0),
        base.axis_lps,
        base.graft_type,
        base.graft_volume_mm3,
    )
    why = {"code": "prosthetic_axis", "text": "canh truc phuc hinh synthetic"}
    out = kb.record_review(
        rid,
        reviewer=REVIEWER,
        verdict="edited",
        base_candidate_id="C",
        approved_plan=moved,
        reasons={"platform_shift_mm": why, "apex_shift_mm": why},
        planning_minutes=12.0,
        baseline_minutes=30.0,
    )
    assert set(out["changed"]) == {"platform_shift_mm", "apex_shift_mm"}

    kb.record_followup(
        rid,
        by=REVIEWER,
        date="2027-03-01",
        outcome={"osseointegration": "ok_synthetic"},
    )

    n_events, last_hash = kb.verify()
    assert n_events == 3
    assert isinstance(last_hash, str) and len(last_hash) == 64

    # Re-open from case directory (also accepting str path) and verify persistence
    kb_reloaded = KnowledgeBase.for_case(str(case_dir))
    assert kb_reloaded.verify() == (3, last_hash)
    records = kb_reloaded.records()
    assert len(records) == 1
    assert records[0]["proposal"]["case_ref"] == case_id
    assert records[0]["review"]["verdict"] == "edited"
    assert len(records[0]["followups"]) == 1

    # No patient filename or secret salt anywhere in KB, manifest, or audit log
    salt_hex = (case_dir / CASE_SALT_FILENAME).read_text(encoding="utf-8").strip()
    kb_text = expected_kb_path.read_text(encoding="utf-8")
    manifest_text = (case_dir / "raw" / "manifest.json").read_text(encoding="utf-8")
    audit_text = (case_dir / "audit.log").read_text(encoding="utf-8")
    for text in (kb_text, manifest_text, audit_text):
        assert salt_hex not in text
        assert "Nguyen_Van_A" not in text

    # Case raw integrity remains intact after KB writes inside plan/
    verify_integrity(case_dir)


def test_for_case_supports_custom_safe_filename_inside_plan(tmp_path):
    case_dir = create_case(tmp_path, "IVN-SYNTH-053")
    kb_path = case_knowledge_base_path(case_dir, filename="ekb_r46.jsonl")
    kb = KnowledgeBase.for_case(case_dir, filename="ekb_r46.jsonl")
    assert kb.path == kb_path == case_dir / "plan" / "ekb_r46.jsonl"
    assert kb.verify() == (0, None)


@pytest.mark.parametrize(
    "bad_dir_name",
    [
        "Nguyen Van A",
        "ivn-synth-046",
        "SYN-001",
        "IVN-",
        "IVN--046",
        "IVN-" + "A" * 65,
    ],
)
def test_for_case_and_helper_reject_invalid_case_id_without_leaking_name(tmp_path, bad_dir_name):
    bad_dir = tmp_path / bad_dir_name
    (bad_dir / "plan").mkdir(parents=True)

    with pytest.raises(CaseError) as exc_case:
        case_knowledge_base_path(bad_dir)
    with pytest.raises(KnowledgeError) as exc_kb:
        KnowledgeBase.for_case(bad_dir)

    if bad_dir_name == "Nguyen Van A":
        assert "Nguyen Van A" not in str(exc_case.value)
        assert "Nguyen Van A" not in str(exc_kb.value)


def test_for_case_and_helper_fail_closed_on_missing_plan_or_bad_case_dir(tmp_path):
    # Missing case_dir
    missing_dir = tmp_path / "IVN-SYNTH-404"
    with pytest.raises(CaseError):
        case_knowledge_base_path(missing_dir)
    with pytest.raises(KnowledgeError):
        KnowledgeBase.for_case(missing_dir)

    # Case dir without plan/ subdir
    no_plan = tmp_path / "IVN-SYNTH-054"
    no_plan.mkdir()
    with pytest.raises(CaseError):
        case_knowledge_base_path(no_plan)
    with pytest.raises(KnowledgeError):
        KnowledgeBase.for_case(no_plan)

    # plan is a regular file, not a directory
    plan_file_case = tmp_path / "IVN-SYNTH-055"
    plan_file_case.mkdir()
    (plan_file_case / "plan").write_text("not a dir", encoding="utf-8")
    with pytest.raises(CaseError):
        case_knowledge_base_path(plan_file_case)
    with pytest.raises(KnowledgeError):
        KnowledgeBase.for_case(plan_file_case)

    # Empty string / non-path types
    for bad in ("", "   ", None, 123):
        with pytest.raises(CaseError):
            case_knowledge_base_path(bad)  # type: ignore[arg-type]
        with pytest.raises(KnowledgeError):
            KnowledgeBase.for_case(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_filename",
    [
        "../raw/evil.jsonl",
        "..\\raw\\evil.jsonl",
        "../../outside.jsonl",
        "/tmp/evil.jsonl",
        "C" + ":\\temp\\evil.jsonl",
        "sub/ekb.jsonl",
        "sub\\ekb.jsonl",
        ".",
        "..",
        "",
        "   ",
        ".case_salt",
        ".hidden.jsonl",
        "Nguyen Van A.jsonl",
        "ekb.jsonl\n",
        None,
        123,
    ],
)
def test_for_case_and_helper_reject_path_traversal_and_bad_filenames(tmp_path, bad_filename):
    case_dir = create_case(tmp_path, "IVN-SYNTH-056")

    with pytest.raises(CaseError):
        case_knowledge_base_path(case_dir, filename=bad_filename)  # type: ignore[arg-type]
    with pytest.raises(KnowledgeError):
        KnowledgeBase.for_case(case_dir, filename=bad_filename)  # type: ignore[arg-type]


def test_for_case_and_helper_reject_symlinks_and_dir_target(tmp_path):
    case_dir = create_case(tmp_path, "IVN-SYNTH-057")

    # Target ekb.jsonl is a directory
    (case_dir / "plan" / "ekb.jsonl").mkdir()
    with pytest.raises(CaseError):
        case_knowledge_base_path(case_dir)
    with pytest.raises(KnowledgeError):
        KnowledgeBase.for_case(case_dir)
    (case_dir / "plan" / "ekb.jsonl").rmdir()

    # Target ekb.jsonl is a symlink pointing outside plan/
    outside_file = tmp_path / "outside.jsonl"
    outside_file.write_text("", encoding="utf-8")
    _make_symlink_or_skip(case_dir / "plan" / "ekb.jsonl", outside_file)
    with pytest.raises(CaseError):
        case_knowledge_base_path(case_dir)
    with pytest.raises(KnowledgeError):
        KnowledgeBase.for_case(case_dir)
    (case_dir / "plan" / "ekb.jsonl").unlink()

    # plan/ itself is a symlink
    outside_dir = tmp_path / "outside_plan"
    outside_dir.mkdir()
    (case_dir / "plan").rmdir()
    _make_symlink_or_skip(case_dir / "plan", outside_dir, target_is_directory=True)
    with pytest.raises(CaseError):
        case_knowledge_base_path(case_dir)
    with pytest.raises(KnowledgeError):
        KnowledgeBase.for_case(case_dir)

    # case_dir itself is a symlink to a patient-named dir
    patient_dir = tmp_path / "Nguyen Van A"
    (patient_dir / "plan").mkdir(parents=True)
    link_case = tmp_path / "IVN-SYNTH-058"
    _make_symlink_or_skip(link_case, patient_dir, target_is_directory=True)
    with pytest.raises(CaseError):
        case_knowledge_base_path(link_case)
    with pytest.raises(KnowledgeError):
        KnowledgeBase.for_case(link_case)

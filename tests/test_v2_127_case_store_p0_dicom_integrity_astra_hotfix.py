"""V2-127 regression & adversarial test suite for XA-CORE-GEO3 Astra P0/P1 findings in ivn/case_store.py.

Reproduces and closes ALL 4 Astra counterexamples (`#07 P0`, `#08 P0`, `#11 P1`, `#13 P1`):
- #07 P0: `scan_dicom_identifiers` PS3.15 numeric tag-action table (`(0010,2155)` PatientTelecomInformation,
  nested `(0040,A123)` PersonName in ContentSequence, curve/overlay/file_meta/VR PN), full sequence recursion,
  and scanning through EOF past Pixel Data `(7FE0,0010)` to catch trailing private tags `(8001,0010)/(8001,1001)`.
- #08 P0: `verify_integrity` strict `case_id == case_dir.name`, full `raw/` on-disk inventory reconciliation
  (blocking vanished sources / orphaned files / duplicate stored_paths), `.case_salt` HMAC manifest sealing,
  `audit.log` binding, and external `expected_manifest_sha256` pinning while preserving empty new cases.
- #11 P1: `assert_purpose` strict JSON bool validation for `revoked` (rejecting `1`, `"true"`, `0`, `None`, etc.)
  and blocking `revoked is True` before checking `purposes_allowed`.
- #13 P1: Whitelisted format extensions (blocking `scan.TESTID` -> `raw/ios_upper/ios_upper.bin`, zero `.testid`
  leakage) and opaque indexed file labels (`file_0001`) in `scan_dicom_identifiers` (zero `1234567890.dcm` echo).

100% SYNTHETIC — zero real patient data. Python 3.9+ AST clean.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
import pytest

import ivn.case_store as cs
from ivn.case_store import (
    CASE_SALT_FILENAME,
    CaseError,
    assert_purpose,
    compute_manifest_sha256,
    create_case,
    register_source,
    scan_dicom_identifiers,
    verify_integrity,
)
from ivn.phi_f06_guard import DICOM_FORBIDDEN_IDENTIFIER_TAGS


class _EvilStr(str):
    pass


def _make_base_dicom_dataset() -> Dataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = "2.25.1"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = "2.25.1"
    return ds


def _serialize_dicom(ds: Dataset) -> bytes:
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, write_like_original=False)
    return buf.getvalue()


def _make_symlink_or_skip(link_path: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link_path.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if os.name == "nt":
            pytest.skip(f"Symlink unavailable on Windows without privilege: {exc}")
        raise


# =============================================================================
# 1. Worktree hygiene, Python 3.9 AST, zero legacy ortho branding & guard sync
# =============================================================================


def test_01_worktree_hygiene_ast39_and_ps315_guard_sync() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert Path(cs.__file__).resolve().is_relative_to(repo_root)

    forbidden_legacy = "".join(["ce", "ph", "vn"])
    for path in (repo_root / "ivn" / "case_store.py", Path(__file__).resolve()):
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path), feature_version=(3, 9))
        assert forbidden_legacy not in src.lower()

    # Keep existing _FORBIDDEN_IDENTIFIER_TAGS / _CASE_ID_MATCH_TAGS synced with phi_f06_guard.
    expected = cs._FORBIDDEN_IDENTIFIER_TAGS | cs._CASE_ID_MATCH_TAGS
    assert expected.issubset(DICOM_FORBIDDEN_IDENTIFIER_TAGS)
    # Numeric PS3.15 table explicitly covers Astra #07 tags.
    assert (0x0010, 0x2155) in cs._PS315_NUMERIC_TAG_ACTIONS
    assert (0x0040, 0xA123) in cs._PS315_NUMERIC_TAG_ACTIONS


# =============================================================================
# 2. Finding #07 (P0) — DICOM PS3.15 numeric tags, nested SR, trailing privates
# =============================================================================


def test_02_astra_07_exact_counterexamples_on_disk_and_bytesio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cid = "IVN-TEST"

    # Control: clean minimal DICOM with bulky pixel data -> []
    ds_clean = _make_base_dicom_dataset()
    ds_clean.add_new(0x7FE00010, "OB", b"\x00" * 150_000)
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "slice_0001.dcm").write_bytes(_serialize_dicom(ds_clean))
    assert scan_dicom_identifiers(clean_dir, cid) == []

    # Row 1: PatientName="TEST^ONLY"
    ds_pn = _make_base_dicom_dataset()
    ds_pn.PatientName = "TEST^ONLY"

    # Row 2: (0010,2155) LT PatientTelecomInformation = "test@example.invalid"
    ds_tel = _make_base_dicom_dataset()
    ds_tel.add_new(0x00102155, "LT", "test@example.invalid")

    # Row 3: ContentSequence=[n] with nested (0040,A123) PN PersonName = "TEST^ONLY"
    ds_sr = _make_base_dicom_dataset()
    item = Dataset()
    item.add_new(0x0040A123, "PN", "TEST^ONLY")
    ds_sr.ContentSequence = [item]

    # Row 4a & 4b: OB Pixel Data (both small b"00" AND bulky 150 KB deferred payload),
    # followed by trailing private tags (8001,0010)="SYNTHETIC" and (8001,1001)="TEST"
    ds_trail_small = _make_base_dicom_dataset()
    ds_trail_small.add_new(0x7FE00010, "OB", b"00")
    ds_trail_small.add_new(0x80010010, "LO", "SYNTHETIC")
    ds_trail_small.add_new(0x80011001, "LO", "TEST")

    ds_trail_bulky = _make_base_dicom_dataset()
    ds_trail_bulky.add_new(0x7FE00010, "OB", b"\x00" * 150_000)
    ds_trail_bulky.add_new(0x80010010, "LO", "SYNTHETIC")
    ds_trail_bulky.add_new(0x80011001, "LO", "TEST")

    cases = [
        ("row1_pn", ds_pn, {"PatientName"}, ("TEST^ONLY",)),
        ("row2_telecom", ds_tel, {"PatientTelecomInformation"}, ("test@example.invalid",)),
        ("row3_nested_sr", ds_sr, {"PersonName"}, ("TEST^ONLY",)),
        (
            "row4_trail_small",
            ds_trail_small,
            {"Private((8001,0010))", "Private((8001,1001))"},
            ("SYNTHETIC", "TEST"),
        ),
        (
            "row4_trail_bulky",
            ds_trail_bulky,
            {"Private((8001,0010))", "Private((8001,1001))"},
            ("SYNTHETIC", "TEST"),
        ),
    ]

    # 2a) Full on-disk round-trip verification
    for name, ds_obj, expected_tags, forbidden_secrets in cases:
        sub = tmp_path / name
        sub.mkdir()
        (sub / "slice_0001.dcm").write_bytes(_serialize_dicom(ds_obj))
        findings = scan_dicom_identifiers(sub, cid)
        tags = {f["tag"] for f in findings}
        for exp in expected_tags:
            assert any(exp.lower() == t.lower() for t in tags), f"{name}: missing {exp} in {tags}"
        serialized = json.dumps(findings, ensure_ascii=False)
        for secret in forbidden_secrets:
            assert secret not in serialized
        # Opaque indexed label only
        assert all(f["file"] == "file_0001" for f in findings)
        assert "slice_0001.dcm" not in serialized

    # 2b) Exact Astra BytesIO harness (redirecting pydicom.dcmread while preserving **kw)
    orig_dcmread = pydicom.dcmread
    for name, ds_obj, expected_tags, forbidden_secrets in cases:
        raw_bytes = _serialize_dicom(ds_obj)
        sub = tmp_path / f"mem_{name}"
        sub.mkdir()
        (sub / "slice_0001.dcm").write_bytes(b"placeholder")

        def _fake_dcmread(_path: Any, _raw: bytes = raw_bytes, **kw: Any) -> Dataset:
            return orig_dcmread(io.BytesIO(_raw), **kw)

        monkeypatch.setattr(cs.pydicom, "dcmread", _fake_dcmread)
        findings = scan_dicom_identifiers(sub, cid)
        tags = {f["tag"] for f in findings}
        for exp in expected_tags:
            assert any(exp.lower() == t.lower() for t in tags), f"mem_{name}: missing {exp} in {tags}"
        serialized = json.dumps(findings, ensure_ascii=False)
        for secret in forbidden_secrets:
            assert secret not in serialized


def test_03_astra_07_deep_sequences_file_meta_curve_overlay_vr_pn_and_symlink(tmp_path: Path) -> None:
    cid = "IVN-TEST"
    ds = _make_base_dicom_dataset()
    ds.file_meta.SourceApplicationEntityTitle = "CLINIC_SCAN_AET"

    # 2-level nested ContentSequence containing PersonName + nested private tag
    inner = Dataset()
    inner.add_new(0x0040A123, "PN", "DEEP^PERSON")
    inner.add_new(0x00190010, "LO", "NESTED_PRIV")
    outer = Dataset()
    outer.ContentSequence = [inner]
    ds.ContentSequence = [outer]

    # OriginalAttributesSequence (0400,0561) + arbitrary VR PN + Curve/Overlay
    orig_attr = Dataset()
    orig_attr.PatientName = "ORIGINAL^PHI"
    ds.add_new(0x04000561, "SQ", [orig_attr])
    ds.add_new(0x00404037, "PN", "PERFORMER^NAME")
    ds.add_new(0x50003000, "OB", b"\x01\x02")
    ds.add_new(0x60004000, "LT", "OVERLAY_SECRET_TEXT")

    sub = tmp_path / "deep"
    sub.mkdir()
    (sub / "slice_0001.dcm").write_bytes(_serialize_dicom(ds))

    findings = scan_dicom_identifiers(sub, cid)
    tags = {f["tag"] for f in findings}
    assert "SourceApplicationEntityTitle" in tags
    assert "PersonName" in tags
    assert "OriginalAttributesSequence" in tags
    assert "PatientName" in tags
    assert "HumanPerformerName" in tags
    assert any(t.startswith("Private(") for t in tags)
    assert any("5000" in f["reason"].upper() or "Curve" in f["tag"] for f in findings)
    assert any("6000" in f["reason"].upper() or "Overlay" in f["tag"] for f in findings)

    serialized = json.dumps(findings, ensure_ascii=False)
    for secret in ("CLINIC_SCAN_AET", "DEEP^PERSON", "NESTED_PRIV", "ORIGINAL^PHI", "PERFORMER^NAME", "OVERLAY_SECRET_TEXT"):
        assert secret not in serialized

    # Opt-in explicit de-identification evidence check (PS3.15 (0012,0062)+(0012,0063))
    clean_no_ev = tmp_path / "no_deid_ev"
    clean_no_ev.mkdir()
    (clean_no_ev / "slice_0001.dcm").write_bytes(_serialize_dicom(_make_base_dicom_dataset()))
    assert scan_dicom_identifiers(clean_no_ev, cid) == []
    ev_findings = scan_dicom_identifiers(clean_no_ev, cid, require_deid_evidence=True)
    assert any(f["tag"] == "PatientIdentityRemoved" for f in ev_findings)

    ds_with_ev = _make_base_dicom_dataset()
    ds_with_ev.PatientIdentityRemoved = "YES"
    ds_with_ev.DeidentificationMethod = "PS3.15 Basic Profile"
    clean_ev = tmp_path / "with_deid_ev"
    clean_ev.mkdir()
    (clean_ev / "slice_0001.dcm").write_bytes(_serialize_dicom(ds_with_ev))
    assert scan_dicom_identifiers(clean_ev, cid, require_deid_evidence=True) == []

    # Symlink inside DICOM directory fails closed
    sym_dir = tmp_path / "sym_dcm"
    sym_dir.mkdir()
    _make_symlink_or_skip(sym_dir / "slice_0001.dcm", sub / "slice_0001.dcm")
    with pytest.raises(CaseError):
        scan_dicom_identifiers(sym_dir, cid)


# =============================================================================
# 3. Finding #08 (P0) — Manifest substitution, case_id mismatch, vanished source
# =============================================================================


def test_04_astra_08_exact_counterexamples_integrity_and_external_digest(tmp_path: Path) -> None:
    case_dir = create_case(tmp_path, "IVN-SYNTH")
    src = tmp_path / "upper.stl"
    src.write_bytes(b"good")
    rec = register_source(case_dir, "ios_upper", src)
    assert rec["stored_path"] == "raw/ios_upper/ios_upper.stl"

    # Baseline passes (with and without external expected_manifest_sha256)
    trusted_digest = compute_manifest_sha256(case_dir)
    assert len(trusted_digest) == 64
    verify_integrity(case_dir)
    verify_integrity(case_dir, expected_manifest_sha256=trusted_digest)

    manifest_path = case_dir / "raw" / "manifest.json"
    orig_manifest_text = manifest_path.read_text(encoding="utf-8")
    orig_audit_text = (case_dir / "audit.log").read_text(encoding="utf-8")
    stored_file = case_dir / rec["stored_path"]

    # Control: changed bytes b"edit" with original manifest -> raises CaseError
    stored_file.write_bytes(b"edit")
    with pytest.raises(CaseError):
        verify_integrity(case_dir)
    stored_file.write_bytes(b"good")
    verify_integrity(case_dir)

    # Counterexample 1: Only case_id becomes "IVN-OTHER", original bytes -> MUST FAIL
    m1 = json.loads(orig_manifest_text)
    m1["case_id"] = "IVN-OTHER"
    manifest_path.write_text(json.dumps(m1, indent=2), encoding="utf-8")
    with pytest.raises(CaseError):
        verify_integrity(case_dir)

    # Even if attacker had .case_salt and re-signed case_id="IVN-OTHER" -> STILL FAILS case_id == dir.name!
    salt = bytes.fromhex((case_dir / CASE_SALT_FILENAME).read_text(encoding="utf-8").strip())
    m1_resigned, _, _ = cs._seal_manifest(m1, salt)
    manifest_path.write_text(json.dumps(m1_resigned, indent=2), encoding="utf-8")
    with pytest.raises(CaseError):
        verify_integrity(case_dir)
    manifest_path.write_text(orig_manifest_text, encoding="utf-8")

    # Counterexample 2: Previously registered source disappears (sources=[]), edited bytes remain -> MUST FAIL
    stored_file.write_bytes(b"edit")
    m2 = json.loads(orig_manifest_text)
    m2["sources"] = []
    manifest_path.write_text(json.dumps(m2, indent=2), encoding="utf-8")
    with pytest.raises(CaseError):
        verify_integrity(case_dir)

    # Even if attacker re-signed empty sources=[] with .case_salt -> on-disk raw/ reconciliation STILL FAILS!
    m2_resigned, _, _ = cs._seal_manifest(m2, salt)
    manifest_path.write_text(json.dumps(m2_resigned, indent=2), encoding="utf-8")
    with pytest.raises(CaseError):
        verify_integrity(case_dir)

    # Counterexample 3: Replace bytes b"edit" AND matching SHA-256 digest in manifest together -> MUST FAIL
    m3 = json.loads(orig_manifest_text)
    m3["sources"][0]["sha256"] = hashlib.sha256(b"edit").hexdigest()
    m3["sources"][0]["size_bytes"] = 4
    manifest_path.write_text(json.dumps(m3, indent=2), encoding="utf-8")
    with pytest.raises(CaseError):
        verify_integrity(case_dir)

    # Stripping manifest_hmac_sha256 (unsigned substituted manifest) -> MUST FAIL
    m3_unsigned = {k: v for k, v in m3.items() if k != cs._MANIFEST_HMAC_FIELD}
    manifest_path.write_text(json.dumps(m3_unsigned, indent=2), encoding="utf-8")
    with pytest.raises(CaseError):
        verify_integrity(case_dir)

    # Counterexample 4: Even if attacker compromises .case_salt AND rewrites audit.log + manifest.json,
    # external expected_manifest_sha256 trust anchor STILL catches substitution!
    m3_resigned, m3_sha, m3_hmac = cs._seal_manifest(m3, salt)
    manifest_path.write_text(json.dumps(m3_resigned, indent=2), encoding="utf-8")
    audit_lines = [json.loads(ln) for ln in orig_audit_text.splitlines() if ln.strip()]
    audit_lines[-1]["sha256"] = hashlib.sha256(b"edit").hexdigest()
    audit_lines[-1]["manifest_sha256"] = m3_sha
    audit_lines[-1]["manifest_hmac_sha256"] = m3_hmac
    (case_dir / "audit.log").write_text(
        "\n".join(json.dumps(e) for e in audit_lines) + "\n", encoding="utf-8"
    )
    with pytest.raises(CaseError):
        verify_integrity(case_dir, expected_manifest_sha256=trusted_digest)

    # Restore original -> PASSES again
    stored_file.write_bytes(b"good")
    manifest_path.write_text(orig_manifest_text, encoding="utf-8")
    (case_dir / "audit.log").write_text(orig_audit_text, encoding="utf-8")
    verify_integrity(case_dir, expected_manifest_sha256=trusted_digest)


def test_05_astra_08_empty_new_case_orphans_duplicates_and_tampered_prereg_rejected(tmp_path: Path) -> None:
    # Legitimate empty newly created case passes verify_integrity cleanly
    empty_case = create_case(tmp_path, "IVN-EMPTY-01")
    verify_integrity(empty_case)
    verify_integrity(empty_case, expected_manifest_sha256=compute_manifest_sha256(empty_case))

    # Unlisted orphan file dropped into raw/ fails closed
    orphan = empty_case / "raw" / "unlisted.stl"
    orphan.write_bytes(b"stray")
    with pytest.raises(CaseError):
        verify_integrity(empty_case)
    orphan.unlink()
    verify_integrity(empty_case)

    # Duplicate stored_path in manifest rejected
    case_dup = create_case(tmp_path, "IVN-DUP-01")
    src = tmp_path / "m.stl"
    src.write_bytes(b"solid a\nendsolid a\n")
    register_source(case_dup, "ios_upper", src)
    mp = case_dup / "raw" / "manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["sources"].append(dict(m["sources"][0]))
    salt = bytes.fromhex((case_dup / CASE_SALT_FILENAME).read_text(encoding="utf-8").strip())
    m_sealed, _, _ = cs._seal_manifest(m, salt)
    mp.write_text(json.dumps(m_sealed, indent=2), encoding="utf-8")
    with pytest.raises(CaseError):
        verify_integrity(case_dup)

    # Tampered manifest cannot be silently re-sealed by a later register_source
    case_t = create_case(tmp_path, "IVN-TAMPER-01")
    register_source(case_t, "ios_upper", src)
    mp_t = case_t / "raw" / "manifest.json"
    mt = json.loads(mp_t.read_text(encoding="utf-8"))
    mt["sources"][0]["sha256"] = "0" * 64
    mp_t.write_text(json.dumps(mt, indent=2), encoding="utf-8")
    src2 = tmp_path / "lower.stl"
    src2.write_bytes(b"solid b\nendsolid b\n")
    with pytest.raises(CaseError):
        register_source(case_t, "ios_lower", src2)

    # Bad expected_manifest_sha256 rejected
    for bad_digest in ("", "abc", "z" * 64, 123, True):
        with pytest.raises(CaseError):
            verify_integrity(empty_case, expected_manifest_sha256=bad_digest)  # type: ignore[arg-type]


# =============================================================================
# 4. Finding #11 (P1) — Malformed `revoked` field in assert_purpose
# =============================================================================


@pytest.mark.parametrize("bad_revoked", [1, 0, "true", "false", "True", "", None, [], {}, 1.0])
def test_06_astra_11_malformed_revoked_refused_and_true_blocks_before_purpose(
    tmp_path: Path, bad_revoked: Any
) -> None:
    case_dir = create_case(tmp_path, "IVN-CONSENT-01")
    consent = case_dir / "consent_and_rights.json"
    consent.write_text(
        json.dumps({"purposes_allowed": ["internal_dev"], "revoked": bad_revoked}),
        encoding="utf-8",
    )
    with pytest.raises(CaseError):
        assert_purpose(case_dir, "internal_dev")


def test_07_astra_11_revoked_bool_semantics_and_evil_purpose(tmp_path: Path) -> None:
    case_dir = create_case(tmp_path, "IVN-CONSENT-02")
    consent = case_dir / "consent_and_rights.json"

    # revoked=True blocks BEFORE checking purposes_allowed (even when purposes_allowed is absent!)
    consent.write_text(json.dumps({"revoked": True}), encoding="utf-8")
    with pytest.raises(CaseError, match="thu hồi"):
        assert_purpose(case_dir, "internal_dev")

    # revoked=False allows listed purpose and blocks unlisted purpose
    consent.write_text(
        json.dumps({"purposes_allowed": ["internal_dev"], "revoked": False}),
        encoding="utf-8",
    )
    assert_purpose(case_dir, "internal_dev")
    with pytest.raises(CaseError):
        assert_purpose(case_dir, "investor_demo")

    # Absent revoked remains valid (WP-01c contract)
    consent.write_text(json.dumps({"purposes_allowed": ["internal_dev"]}), encoding="utf-8")
    assert_purpose(case_dir, "internal_dev")

    # EvilStr purpose rejected
    with pytest.raises(CaseError):
        assert_purpose(case_dir, _EvilStr("internal_dev"))

    # Symlink consent_and_rights.json rejected
    ext_consent = tmp_path / "ext_consent.json"
    ext_consent.write_text(json.dumps({"purposes_allowed": ["internal_dev"]}), encoding="utf-8")
    consent.unlink()
    _make_symlink_or_skip(consent, ext_consent)
    with pytest.raises(CaseError):
        assert_purpose(case_dir, "internal_dev")


# =============================================================================
# 5. Finding #13 (P1) — Filename extension whitelist & opaque scanner labels
# =============================================================================


def test_08_astra_13_unrecognized_suffix_normalized_to_bin_zero_leak(tmp_path: Path) -> None:
    case_dir = create_case(tmp_path, "IVN-EXT-01")

    # Exact Astra #13 counterexample: scan.TESTID -> raw/ios_upper/ios_upper.bin (NEVER .testid!)
    src_testid = tmp_path / "scan.TESTID"
    src_testid.write_bytes(b"solid test\nendsolid test\n")
    rec1 = register_source(case_dir, "ios_upper", src_testid)
    assert rec1["stored_path"] == "raw/ios_upper/ios_upper.bin"
    assert (case_dir / "raw" / "ios_upper" / "ios_upper.bin").is_file()

    # Additional identifier-like unrecognized suffixes (name, numeric ID, tar.gz) -> .bin
    src_phi_ext = tmp_path / "scan.NGUYEN"
    src_phi_ext.write_bytes(b"solid test2\nendsolid test2\n")
    rec2 = register_source(case_dir, "ios_upper", src_phi_ext)
    assert rec2["stored_path"] == "raw/ios_upper/ios_upper_2.bin"

    src_num_ext = tmp_path / "scan.1234567890"
    src_num_ext.write_bytes(b"solid test3\nendsolid test3\n")
    rec3 = register_source(case_dir, "ios_lower", src_num_ext)
    assert rec3["stored_path"] == "raw/ios_lower/ios_lower.bin"

    # Recognized whitelist extensions & no-extension still preserved cleanly
    src_ply = tmp_path / "patient_secret.PLY"
    src_ply.write_bytes(b"ply\n")
    rec_ply = register_source(case_dir, "bite", src_ply)
    assert rec_ply["stored_path"] == "raw/bite/bite.ply"

    manifest_text = (case_dir / "raw" / "manifest.json").read_text(encoding="utf-8")
    audit_text = (case_dir / "audit.log").read_text(encoding="utf-8")
    raw_names = " ".join(p.name for p in (case_dir / "raw").rglob("*"))
    for secret in ("TESTID", "testid", "NGUYEN", "nguyen", "1234567890", "patient_secret"):
        assert secret not in manifest_text
        assert secret not in audit_text
        assert secret not in raw_names

    verify_integrity(case_dir)


def test_09_astra_13_scanner_never_echoes_numeric_or_raw_filenames(tmp_path: Path) -> None:
    cid = "IVN-TEST"
    ds = _make_base_dicom_dataset()
    ds.PatientName = "TEST^ONLY"

    # Exact Astra #13 scanner counterexample: 1234567890.dcm must NEVER appear in findings!
    dcm_dir = tmp_path / "num_dcm"
    dcm_dir.mkdir()
    (dcm_dir / "1234567890.dcm").write_bytes(_serialize_dicom(ds))

    findings = scan_dicom_identifiers(dcm_dir, cid)
    tags = {f["tag"] for f in findings}
    assert "PatientName" in tags
    assert "Filename" in tags
    assert all(f["file"] == "file_0001" for f in findings)
    serialized = json.dumps(findings, ensure_ascii=False)
    assert "1234567890" not in serialized
    assert "TEST^ONLY" not in serialized

    # Corrupt file error message also uses opaque label only (zero filename echo!)
    bad_dir = tmp_path / "corrupt_dcm"
    bad_dir.mkdir()
    (bad_dir / "1234567890_SECRET_NAME.dcm").write_bytes(b"not valid dicom")
    with pytest.raises(CaseError) as exc_info:
        scan_dicom_identifiers(bad_dir, cid)
    assert "1234567890" not in str(exc_info.value)
    assert "SECRET_NAME" not in str(exc_info.value)
    assert "file_0001" in str(exc_info.value)

    # Directory registration also replaces unrecognized DICOM slice suffix with .bin
    case_dir = create_case(tmp_path, "IVN-EXT-02")
    raw_src_dir = tmp_path / "src_cbct"
    raw_src_dir.mkdir()
    (raw_src_dir / "patient_slice.TESTID").write_bytes(_serialize_dicom(_make_base_dicom_dataset()))
    rec = register_source(case_dir, "cbct_dicom", raw_src_dir)
    assert rec["files"][0]["rel_path"] == "slice_0001.bin"
    assert rec["files"][0]["filename_warning"] is True
    assert "testid" not in (case_dir / "raw" / "manifest.json").read_text(encoding="utf-8").lower()
    verify_integrity(case_dir)

"""Tests for S3-CAT-2: Audited vendor implant & drill-kit catalog importer CLI & templates (DoD #8).

All test fixtures use 100% synthetic/disposable data — zero real vendor dimensions and zero PHI.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import catalog as cat_mod  # noqa: E402
from ivn import real_setup as setup_mod  # noqa: E402
import check_l6_data_readiness as l6_harness  # noqa: E402
import import_vendor_catalog as importer  # noqa: E402

TEMPLATES_DIR = REPO_ROOT / "config" / "catalogs" / "templates"


# ---------------------------------------------------------------------------
# Synthetic disposable fixture helpers (zero real vendor data, zero PHI)
# ---------------------------------------------------------------------------

def _write_synthetic_pdf(path: Path, body: bytes = b"Fixture IFU p.1-12 synthetic content") -> Tuple[Path, str, int]:
    payload = b"%PDF-1.4\n%FixtureTest\n" + body + b"\n%%EOF\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest().lower()
    return path, digest, len(payload)


def _write_csv(path: Path, header: Tuple[str, ...], rows: list[list[str]], *, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=encoding, newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(header))
        for row in rows:
            writer.writerow(row)
    return path


def _populate_valid_staging(
    staging_dir: Path,
    pdf_path: Path,
    *,
    human_verified: bool = False,
    verified_by: Any = None,
    verified_at: Any = None,
    meta_overrides: Dict[str, Any] | None = None,
    prov_overrides: Dict[str, Any] | None = None,
    csv_encoding: str = "utf-8",
) -> Dict[str, Path]:
    """Initialize from real templates, then fill 100% synthetic disposable fixture data."""
    assert importer.main(["init-templates", "--out", str(staging_dir)]) == 0
    meta_file = staging_dir / "vendor_bundle.json"
    imp_file = staging_dir / "vendor_implants.csv"
    slv_file = staging_dir / "vendor_sleeves.csv"
    drl_file = staging_dir / "vendor_drill_steps.csv"

    meta = {
        "is_template": False,
        "not_real_clinical_products": False,
        "units": "mm",
        "manufacturer": "AcmeFixtureDental",
        "system": "AcmeGuidedOne",
        "catalog_version": "2026.12-acme-rev1",
        "source_note": "AcmeFixtureDental Guided Manual Rev 1 (test fixture)",
        "provenance": {
            "manufacturer_pdf_url": "https://docs.acmefixture.example/ifu/acme-guided-rev1.pdf",
            "document_code": "IFU-ACME-001",
            "revision": "Rev. 01",
            "publication_date": "2026-05-15",
            "pdf_sha256": "",
            "pdf_byte_size": 0,
            "transcribed_by": "BAC-SI-TAI-MAY",
            "human_verified": human_verified,
            "verified_by": verified_by,
            "verified_at": verified_at,
        },
        "drill_kit": {
            "kit_ref": "ACME-KIT-01",
            "drill_tip_length_mm": 0.7,
            "available_drill_lengths_mm": [22.0, 26.0],
            "handpiece": {
                "ref": "ACME-HP-01",
                "kit_ref": "ACME-KIT-01",
                "short_mm": 12.0,
                "long_mm": 21.0,
                "source": "AcmeFixtureDental IFU p.4",
            },
            "drill_stop": {
                "inner_diameter_mm": 4.6,
                "outer_diameter_mm": 6.2,
                "min_wall_mm": 0.5,
                "opening_angle_deg": 150.0,
            },
        },
    }
    if prov_overrides:
        meta["provenance"].update(prov_overrides)
    if meta_overrides:
        meta.update(meta_overrides)
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Geometry stack-up:
    # implant length 10.0 + sleeve offset 5.0 + sleeve height 4.0 + lip height 0.8 + drill tip 0.7 = 20.5 mm
    # working_length_mm = 22.0 -> collar_height_mm = 1.5 mm (exact in Fraction)
    _write_csv(
        imp_file,
        importer.IMPLANT_CSV_COLUMNS,
        [
            ["ACME-IMP-4010", "AcmeTaper", "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"],
        ],
        encoding=csv_encoding,
    )
    _write_csv(
        slv_file,
        importer.SLEEVE_CSV_COLUMNS,
        [
            ["ACME-SLV-50", "5.0", "6.0", "4.0", "5.0", "0.4", "6.2", "0.8", "6.8", "0.8", "7"],
        ],
        encoding=csv_encoding,
    )
    _write_csv(
        drl_file,
        importer.DRILL_STEP_CSV_COLUMNS,
        [
            ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50", "1", "ACME-DRL-20", "pilot", "2.0", "22.0", "1.5", "", "9"],
            ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50", "2", "ACME-DRL-30", "twist", "3.0", "22.0", "1.5", "", "9"],
            ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50", "3", "ACME-DRL-38", "final", "3.8", "22.0", "1.5", "0.7", "10"],
        ],
        encoding=csv_encoding,
    )
    return {
        "meta": meta_file,
        "implants": imp_file,
        "sleeves": slv_file,
        "drills": drl_file,
        "pdf": pdf_path,
    }


def _read_report(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Committed template integrity & zero-fabrication guards
# ---------------------------------------------------------------------------

def test_committed_templates_are_non_clinical_and_blocked_from_unlock() -> None:
    bundle_tpl = TEMPLATES_DIR / "vendor_bundle_TEMPLATE.json"
    imp_tpl = TEMPLATES_DIR / "vendor_implants_TEMPLATE.csv"
    slv_tpl = TEMPLATES_DIR / "vendor_sleeves_TEMPLATE.csv"
    drl_tpl = TEMPLATES_DIR / "vendor_drill_steps_TEMPLATE.csv"
    readme = TEMPLATES_DIR / "README_VENDOR_ONBOARDING.md"

    for p in (bundle_tpl, imp_tpl, slv_tpl, drl_tpl, readme):
        assert p.is_file(), f"Missing committed template file: {p.name}"

    data = json.loads(bundle_tpl.read_text(encoding="utf-8"))
    assert data["is_template"] is True
    assert data["not_real_clinical_products"] is True
    assert data["provenance"]["human_verified"] is False
    assert data["provenance"]["verified_by"] is None
    assert data["provenance"]["verified_at"] is None
    assert "TEMPLATE_PLACEHOLDER_NOT_CLINICAL" in bundle_tpl.read_text(encoding="utf-8")

    # Zero real vendor brand specs inside the 4 data templates.
    for tpl_file in (bundle_tpl, imp_tpl, slv_tpl, drl_tpl):
        raw_low = tpl_file.read_text(encoding="utf-8").casefold()
        for brand in ("osstem", "dentium", "straumann", "nobel", "megagen"):
            assert brand not in raw_low

    # Exact CSV headers matching spec §2.3 & zero fabricated numeric dimensions.
    for csv_path, expected_cols in (
        (imp_tpl, importer.IMPLANT_CSV_COLUMNS),
        (slv_tpl, importer.SLEEVE_CSV_COLUMNS),
        (drl_tpl, importer.DRILL_STEP_CSV_COLUMNS),
    ):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
        assert tuple(rows[0]) == expected_cols
        assert len(rows) == 2
        assert "TEMPLATE_PLACEHOLDER_NOT_CLINICAL" in rows[1][0]
        for cell in rows[1]:
            if cell and "TEMPLATE_PLACEHOLDER_NOT_CLINICAL" not in cell:
                # Only role/kind tokens ("standard", "pilot") allowed — zero numeric values.
                assert not any(ch.isdigit() for ch in cell), f"Unexpected numeric cell in template: {cell!r}"

    # Commercial bundle validator MUST block the template from clinic unlock.
    val_report = cat_mod.validate_commercial_catalog_bundle(bundle_tpl)
    assert val_report["valid"] is False
    assert val_report["clinic_unlock_allowed"] is False
    assert val_report["is_placeholder"] is True


# ---------------------------------------------------------------------------
# 2. End-to-end init-templates -> build -> verify --strict-provenance & L6 Group A
# ---------------------------------------------------------------------------

def test_e2e_init_build_verify_strict_provenance_and_l6_group_a(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    pdf_path, pdf_sha, pdf_size = _write_synthetic_pdf(tmp_path / "pdfs" / "acme_ifu.pdf")
    out_catalog = tmp_path / "out" / "acme_guided.local.json"
    build_report_path = tmp_path / "reports" / "build_report.json"
    verify_report_path = tmp_path / "reports" / "verify_report.json"

    # init-templates refuses overwrite without --overwrite, succeeds with --overwrite.
    assert importer.main(["init-templates", "--out", str(staging)]) == 0
    assert importer.main(["init-templates", "--out", str(staging)]) == 1
    assert importer.main(["init-templates", "--out", str(staging), "--overwrite"]) == 0

    # Unmodified templates MUST fail closed on build and NEVER write --out.
    rc_tpl = importer.main([
        "build",
        "--meta", str(staging / "vendor_bundle.json"),
        "--implants", str(staging / "vendor_implants.csv"),
        "--sleeves", str(staging / "vendor_sleeves.csv"),
        "--drills", str(staging / "vendor_drill_steps.csv"),
        "--pdf", str(pdf_path),
        "--out", str(out_catalog),
        "--report", str(build_report_path),
    ])
    assert rc_tpl == 1
    assert not out_catalog.exists()
    tpl_rep = _read_report(build_report_path)
    assert tpl_rep["valid"] is False
    assert "PLACEHOLDER_NOT_ALLOWED" in tpl_rep["summary"]["error_codes"]

    # Fill synthetic staging data (using UTF-8 BOM CSV to verify utf-8-sig handling).
    staging2 = tmp_path / "staging2"
    files = _populate_valid_staging(staging2, pdf_path, human_verified=False, csv_encoding="utf-8-sig")

    rc_build = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_catalog),
        "--report", str(build_report_path),
    ])
    assert rc_build == 0
    assert out_catalog.is_file()

    built = json.loads(out_catalog.read_text(encoding="utf-8"))
    # Verify exact SHA-256 & byte size computed from disk, and NEVER auto-verified!
    assert built["provenance"]["pdf_sha256"] == pdf_sha
    assert built["provenance"]["pdf_byte_size"] == pdf_size
    assert built["provenance"]["human_verified"] is False
    assert built["provenance"]["verified_by"] is None
    assert built["provenance"]["verified_at"] is None
    assert built["is_template"] is False
    assert built["not_real_clinical_products"] is False

    # Passes commercial validator (READY_FOR_L6), real_setup.validate_catalog, and L6 Group A!
    comm = cat_mod.validate_commercial_catalog_bundle(out_catalog)
    assert comm["valid"] is True
    assert comm["status"] == "READY_FOR_L6"
    assert comm["clinic_unlock_allowed"] is True

    setup_mod.validate_catalog(built)

    group_a = l6_harness.evaluate_group_a_catalog(out_catalog)
    assert group_a["status"] == "READY_FOR_L6"
    assert group_a["reason_code"] == "OK"
    assert group_a["metrics"]["clinic_unlock_allowed"] is True
    assert group_a["metrics"]["implant_count"] == 1
    assert group_a["metrics"]["sleeve_count"] == 1
    assert group_a["metrics"]["drill_protocol_count"] == 1
    assert group_a["metrics"]["drill_step_count"] == 3

    # verify (non-strict) passes, while verify --strict-provenance FAILS while human_verified=False!
    assert importer.main(["verify", "--catalog", str(out_catalog), "--pdf", str(pdf_path)]) == 0
    rc_strict_fail = importer.main([
        "verify",
        "--catalog", str(out_catalog),
        "--pdf", str(pdf_path),
        "--strict-provenance",
        "--report", str(verify_report_path),
    ])
    assert rc_strict_fail == 1
    rep_strict_fail = _read_report(verify_report_path)
    assert rep_strict_fail["valid"] is False
    assert "PROVENANCE_NOT_HUMAN_VERIFIED" in rep_strict_fail["summary"]["error_codes"]

    # Human clinician signs off manually -> verify --strict-provenance PASSES!
    built["provenance"]["human_verified"] = True
    built["provenance"]["verified_by"] = "BAC-SI-TAI-MAY"
    built["provenance"]["verified_at"] = "2026-12-19T09:00:00+07:00"
    out_catalog.write_text(json.dumps(built, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rc_strict_ok = importer.main([
        "verify",
        "--catalog", str(out_catalog),
        "--pdf", str(pdf_path),
        "--strict-provenance",
        "--report", str(verify_report_path),
    ])
    assert rc_strict_ok == 0
    rep_strict_ok = _read_report(verify_report_path)
    assert rep_strict_ok["valid"] is True
    assert rep_strict_ok["status"] == "PASS"
    assert rep_strict_ok["commercial_status"] == "READY_FOR_L6"
    assert rep_strict_ok["strict_provenance_passed"] is True
    assert rep_strict_ok["real_setup_valid"] is True
    assert rep_strict_ok["pdf_sha256"] == pdf_sha
    assert rep_strict_ok["pdf_byte_size"] == pdf_size

    # Also still passes L6 Group A after human sign-off!
    group_a_signed = l6_harness.evaluate_group_a_catalog(out_catalog)
    assert group_a_signed["status"] == "READY_FOR_L6"


# ---------------------------------------------------------------------------
# 3. Adversarial CSV & PDF tests (fail-closed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_value",
    ["=SUM(A1:A2)", "+CMD|' /C calc'!A0", "-1+1", "@SUM(1,1)", " =SUM(A1)"],
)
def test_csv_formula_injection_rejected(tmp_path: Path, bad_value: str) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    _write_csv(
        files["implants"],
        importer.IMPLANT_CSV_COLUMNS,
        [["ACME-IMP-4010", bad_value, "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"]],
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "CSV_FORMULA_INJECTION" in _read_report(rep_path)["summary"]["error_codes"]


def test_csv_comma_decimal_rejected(tmp_path: Path) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    _write_csv(
        files["implants"],
        importer.IMPLANT_CSV_COLUMNS,
        [["ACME-IMP-4010", "AcmeTaper", "ACME-RP", "standard", "4,0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"]],
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "CSV_COMMA_DECIMAL" in _read_report(rep_path)["summary"]["error_codes"]


def test_csv_blank_required_numeric_cell_never_fills_zero(tmp_path: Path) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    # Leave offset_mm blank in sleeves CSV (required cell, must NOT default to 0.0!).
    _write_csv(
        files["sleeves"],
        importer.SLEEVE_CSV_COLUMNS,
        [["ACME-SLV-50", "5.0", "6.0", "4.0", "", "0.4", "6.2", "0.8", "6.8", "0.8", "7"]],
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "CSV_EMPTY_REQUIRED_CELL" in _read_report(rep_path)["summary"]["error_codes"]


@pytest.mark.parametrize("bad_num", ["NaN", "Inf", "-Infinity"])
def test_csv_nan_inf_rejected(tmp_path: Path, bad_num: str) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    _write_csv(
        files["implants"],
        importer.IMPLANT_CSV_COLUMNS,
        [["ACME-IMP-4010", "AcmeTaper", "ACME-RP", "standard", bad_num, "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"]],
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "CSV_NON_FINITE_NUMBER" in _read_report(rep_path)["summary"]["error_codes"]


def test_csv_duplicate_ref_and_invalid_pdf_page_rejected(tmp_path: Path) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    _write_csv(
        files["implants"],
        importer.IMPLANT_CSV_COLUMNS,
        [
            ["ACME-IMP-4010", "AcmeTaper", "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"],
            ["ACME-IMP-4010", "AcmeTaper", "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "0"],
        ],
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    codes = _read_report(rep_path)["summary"]["error_codes"]
    assert "CSV_DUPLICATE_REF" in codes
    assert "CSV_INVALID_PDF_PAGE" in codes


def test_csv_header_mismatch_rejected(tmp_path: Path) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    bad_cols = list(importer.IMPLANT_CSV_COLUMNS)
    bad_cols[-1] = "page_number"
    _write_csv(
        files["implants"],
        tuple(bad_cols),
        [["ACME-IMP-4010", "AcmeTaper", "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"]],
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "CSV_HEADER_MISMATCH" in _read_report(rep_path)["summary"]["error_codes"]


def test_non_pdf_magic_bytes_rejected(tmp_path: Path) -> None:
    fake_pdf = tmp_path / "not_really.pdf"
    fake_pdf.write_bytes(b"HTML_NOT_A_PDF_DOCUMENT_12345")
    files = _populate_valid_staging(tmp_path / "staging", fake_pdf)
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(fake_pdf),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "PDF_INVALID_MAGIC" in _read_report(rep_path)["summary"]["error_codes"]


def test_symlink_pdf_rejected(tmp_path: Path) -> None:
    real_pdf, _, _ = _write_synthetic_pdf(tmp_path / "real.pdf")
    link_pdf = tmp_path / "symlink.pdf"
    try:
        os.symlink(real_pdf, link_pdf)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation requires elevated privileges on this platform")

    files = _populate_valid_staging(tmp_path / "staging", link_pdf)
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(link_pdf),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "PDF_SYMLINK_REJECTED" in _read_report(rep_path)["summary"]["error_codes"]


def test_wrong_pdf_hash_rejected_in_build_and_verify(tmp_path: Path) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf", body=b"Version A")
    wrong_sha = "0" * 64
    files = _populate_valid_staging(
        tmp_path / "staging_bad_hash",
        pdf_path,
        prov_overrides={"pdf_sha256": wrong_sha},
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc_build = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc_build == 1
    assert not out_cat.exists()
    assert "PDF_SHA256_MISMATCH" in _read_report(rep_path)["summary"]["error_codes"]

    # Build cleanly, then tamper with PDF bytes -> verify MUST catch hash mismatch!
    files_ok = _populate_valid_staging(tmp_path / "staging_ok", pdf_path)
    assert importer.main([
        "build",
        "--meta", str(files_ok["meta"]),
        "--implants", str(files_ok["implants"]),
        "--sleeves", str(files_ok["sleeves"]),
        "--drills", str(files_ok["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
    ]) == 0
    _write_synthetic_pdf(pdf_path, body=b"Version B tampered")
    rc_verify = importer.main([
        "verify",
        "--catalog", str(out_cat),
        "--pdf", str(pdf_path),
        "--report", str(rep_path),
    ])
    assert rc_verify == 1
    assert "PDF_SHA256_MISMATCH" in _read_report(rep_path)["summary"]["error_codes"]


# ---------------------------------------------------------------------------
# 4. Provenance, URL, AI reviewer, PHI/Hangul, and zero host-path report tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_url",
    [
        "http://docs.acmefixture.example/ifu.pdf",
        "file:///Users/victim/Desktop/ifu.pdf",
        "ftp://docs.acmefixture.example/ifu.pdf",
    ],
)
def test_non_https_urls_rejected(tmp_path: Path, bad_url: str) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(
        tmp_path / "staging",
        pdf_path,
        prov_overrides={"manufacturer_pdf_url": bad_url},
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "PROVENANCE_URL_NOT_HTTPS" in _read_report(rep_path)["summary"]["error_codes"]


@pytest.mark.parametrize(
    "ai_reviewer",
    ["claude-opus", "ai", "gemini", "gpt", "codex", "agent", "bot", "Claude_Sonnet"],
)
def test_ai_reviewer_rejected_strict_provenance(tmp_path: Path, ai_reviewer: str) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    out_cat = tmp_path / "out.json"
    assert importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
    ]) == 0

    built = json.loads(out_cat.read_text(encoding="utf-8"))
    built["provenance"]["human_verified"] = True
    built["provenance"]["verified_by"] = ai_reviewer
    built["provenance"]["verified_at"] = "2026-12-19T09:00:00+07:00"
    out_cat.write_text(json.dumps(built, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rep_path = tmp_path / "verify_ai_report.json"
    rc = importer.main([
        "verify",
        "--catalog", str(out_cat),
        "--pdf", str(pdf_path),
        "--strict-provenance",
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert "PROVENANCE_AI_REVIEWER_REJECTED" in _read_report(rep_path)["summary"]["error_codes"]


@pytest.mark.parametrize("bad_ts", ["2026-12-19T09:00:00", "2026-12-19", "not-a-timestamp"])
def test_naive_or_invalid_verified_at_rejected(tmp_path: Path, bad_ts: str) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    out_cat = tmp_path / "out.json"
    assert importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
    ]) == 0

    built = json.loads(out_cat.read_text(encoding="utf-8"))
    built["provenance"]["human_verified"] = True
    built["provenance"]["verified_by"] = "BAC-SI-TAI-MAY"
    built["provenance"]["verified_at"] = bad_ts
    out_cat.write_text(json.dumps(built, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rep_path = tmp_path / "verify_ts_report.json"
    rc = importer.main([
        "verify",
        "--catalog", str(out_cat),
        "--pdf", str(pdf_path),
        "--strict-provenance",
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert "PROVENANCE_INVALID_VERIFIED_AT" in _read_report(rep_path)["summary"]["error_codes"]


def test_korean_hangul_phi_unicode_rejected_without_echo(tmp_path: Path) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    hangul_marker = "AcmeGuide 한글 테스트"
    files = _populate_valid_staging(
        tmp_path / "staging",
        pdf_path,
        meta_overrides={"source_note": hangul_marker},
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "report_hangul.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    raw_report = rep_path.read_text(encoding="utf-8")
    report = json.loads(raw_report)
    assert "PHI_FORBIDDEN_UNICODE" in report["summary"]["error_codes"]
    assert "한글" not in raw_report


def test_zero_host_path_and_zero_phi_echo_in_report(tmp_path: Path) -> None:
    secret_dir = tmp_path / "secret_clinic_host_xyz987"
    pdf_path, _, _ = _write_synthetic_pdf(secret_dir / "PrivateClinic_Official_IFU.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    out_cat = tmp_path / "out.json"
    rep_ok = tmp_path / "report_ok.json"

    assert importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_ok),
    ]) == 0

    raw_ok = rep_ok.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_ok
    assert "secret_clinic_host_xyz987" not in raw_ok
    assert "PrivateClinic_Official_IFU.pdf" not in raw_ok
    assert cat_mod.scan_catalog_phi(json.loads(raw_ok), target="report") == []

    # Also verify FAIL report redacts PHI/paths even if placed in document_code!
    files_bad = _populate_valid_staging(
        tmp_path / "staging_bad_doc",
        pdf_path,
        prov_overrides={"document_code": "patient@clinic.example"},
    )
    rep_fail = tmp_path / "report_fail.json"
    rc_fail = importer.main([
        "build",
        "--meta", str(files_bad["meta"]),
        "--implants", str(files_bad["implants"]),
        "--sleeves", str(files_bad["sleeves"]),
        "--drills", str(files_bad["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(tmp_path / "should_not_exist.json"),
        "--report", str(rep_fail),
    ])
    assert rc_fail == 1
    raw_fail = rep_fail.read_text(encoding="utf-8")
    parsed_fail = json.loads(raw_fail)
    assert parsed_fail["document_code"] == "<redacted>"
    assert "PHI_EMAIL" in parsed_fail["summary"]["error_codes"]
    assert "patient@clinic.example" not in raw_fail
    assert "secret_clinic_host_xyz987" not in raw_fail
    assert "PrivateClinic_Official_IFU.pdf" not in raw_fail
    assert str(tmp_path) not in raw_fail
    meta_only = {k: v for k, v in parsed_fail.items() if k not in ("errors", "warnings", "summary")}
    assert cat_mod.scan_catalog_phi(meta_only, target="report") == []


def test_build_never_flips_safety_flags_and_rejects_bad_date_lip_and_stackup(tmp_path: Path) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    out_cat = tmp_path / "should_not_exist.json"
    rep_path = tmp_path / "report.json"

    # 1. is_template=True or not_real_clinical_products=True NEVER flipped by build.
    for flag in ("is_template", "not_real_clinical_products"):
        files = _populate_valid_staging(tmp_path / f"st_{flag}", pdf_path, meta_overrides={flag: True})
        rc = importer.main([
            "build",
            "--meta", str(files["meta"]),
            "--implants", str(files["implants"]),
            "--sleeves", str(files["sleeves"]),
            "--drills", str(files["drills"]),
            "--pdf", str(pdf_path),
            "--out", str(out_cat),
            "--report", str(rep_path),
        ])
        assert rc == 1
        assert not out_cat.exists()
        assert "PLACEHOLDER_NOT_ALLOWED" in _read_report(rep_path)["summary"]["error_codes"]

    # 2. Invalid calendar publication_date ("2026-02-30") rejected.
    files_date = _populate_valid_staging(
        tmp_path / "st_date",
        pdf_path,
        prov_overrides={"publication_date": "2026-02-30"},
    )
    rc_date = importer.main([
        "build",
        "--meta", str(files_date["meta"]),
        "--implants", str(files_date["implants"]),
        "--sleeves", str(files_date["sleeves"]),
        "--drills", str(files_date["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc_date == 1
    assert "PROVENANCE_INVALID_PUBLICATION_DATE" in _read_report(rep_path)["summary"]["error_codes"]

    # 3. Incomplete sleeve lip (only lip_diameter_mm provided) rejected.
    files_lip = _populate_valid_staging(tmp_path / "st_lip", pdf_path)
    _write_csv(
        files_lip["sleeves"],
        importer.SLEEVE_CSV_COLUMNS,
        [["ACME-SLV-50", "5.0", "6.0", "4.0", "5.0", "0.4", "6.2", "0.8", "6.8", "", "7"]],
    )
    rc_lip = importer.main([
        "build",
        "--meta", str(files_lip["meta"]),
        "--implants", str(files_lip["implants"]),
        "--sleeves", str(files_lip["sleeves"]),
        "--drills", str(files_lip["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc_lip == 1
    assert "CSV_INCOMPLETE_SLEEVE_LIP" in _read_report(rep_path)["summary"]["error_codes"]

    # 4. Exact Fraction drill stack-up mismatch caught (collar_height_mm=1.4 instead of 1.5).
    files_stack = _populate_valid_staging(tmp_path / "st_stack", pdf_path)
    _write_csv(
        files_stack["drills"],
        importer.DRILL_STEP_CSV_COLUMNS,
        [
            ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50", "1", "ACME-DRL-20", "pilot", "2.0", "22.0", "1.4", "", "9"],
            ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50", "2", "ACME-DRL-30", "twist", "3.0", "22.0", "1.5", "", "9"],
            ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50", "3", "ACME-DRL-38", "final", "3.8", "22.0", "1.5", "", "10"],
        ],
    )
    rc_stack = importer.main([
        "build",
        "--meta", str(files_stack["meta"]),
        "--implants", str(files_stack["implants"]),
        "--sleeves", str(files_stack["sleeves"]),
        "--drills", str(files_stack["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc_stack == 1
    assert "DRILL_COLLAR_HEIGHT_MISMATCH" in _read_report(rep_path)["summary"]["error_codes"]

    # 5. Omitted is_template / not_real_clinical_products rejected under --strict-provenance.
    files_ok = _populate_valid_staging(tmp_path / "st_ok", pdf_path)
    built_path = tmp_path / "built_ok.json"
    assert importer.main([
        "build",
        "--meta", str(files_ok["meta"]),
        "--implants", str(files_ok["implants"]),
        "--sleeves", str(files_ok["sleeves"]),
        "--drills", str(files_ok["drills"]),
        "--pdf", str(pdf_path),
        "--out", str(built_path),
    ]) == 0
    built_data = json.loads(built_path.read_text(encoding="utf-8"))
    built_data.pop("is_template", None)
    built_data.pop("not_real_clinical_products", None)
    built_data["provenance"]["human_verified"] = True
    built_data["provenance"]["verified_by"] = "BAC-SI-TAI-MAY"
    built_data["provenance"]["verified_at"] = "2026-12-19T09:00:00Z"
    built_path.write_text(json.dumps(built_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rc_omit = importer.main([
        "verify",
        "--catalog", str(built_path),
        "--pdf", str(pdf_path),
        "--strict-provenance",
        "--report", str(rep_path),
    ])
    assert rc_omit == 1
    omit_codes = _read_report(rep_path)["summary"]["error_codes"]
    assert "PROVENANCE_TEMPLATE_FLAG_INVALID" in omit_codes
    assert "PROVENANCE_NON_CLINICAL_FLAG_INVALID" in omit_codes


# ---------------------------------------------------------------------------
# 5. Python 3.9 AST, zero qt/slicer imports, zero bare except: pass
# ---------------------------------------------------------------------------

def test_python39_ast_zero_gui_imports_and_zero_bare_except_pass() -> None:
    importer_src = (SCRIPTS_DIR / "import_vendor_catalog.py").read_text(encoding="utf-8")
    test_src = Path(__file__).read_text(encoding="utf-8")

    # Python 3.9 syntax compliance
    importer_tree = ast.parse(importer_src, filename="import_vendor_catalog.py", feature_version=(3, 9))
    ast.parse(test_src, filename="test_import_vendor_catalog.py", feature_version=(3, 9))

    # Zero qt / slicer / vtk imports in importer CLI
    forbidden_roots = {"qt", "PySide2", "PySide6", "PyQt5", "PyQt6", "slicer", "vtk", "SimpleITK"}
    for node in ast.walk(importer_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                assert root_pkg not in forbidden_roots, f"Forbidden GUI/Slicer import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            assert root_pkg not in forbidden_roots, f"Forbidden GUI/Slicer import: {node.module}"
        elif isinstance(node, ast.ExceptHandler):
            # Zero bare except: and zero except ...: pass
            assert node.type is not None, "Bare except: is prohibited"
            is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_only_pass, "except ...: pass is prohibited"

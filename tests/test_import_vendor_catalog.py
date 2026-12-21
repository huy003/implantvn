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
            "guidance_type": "c_stop",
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

    # Commercial bundle validator MUST block the template from clinic unlock (without false PHI hit).
    val_report = cat_mod.validate_commercial_catalog_bundle(bundle_tpl)
    assert val_report["valid"] is False
    assert val_report["clinic_unlock_allowed"] is False
    assert val_report["is_placeholder"] is True
    assert val_report["phi_detected"] is False


@pytest.mark.parametrize("mode", ["c_stop", "sleeve_in_sleeve", "integrated_collar"])
@pytest.mark.parametrize("two_steps", [False, True], ids=["standard", "audited-two-step"])
def test_vendor_template_guidance_modes(tmp_path: Path, mode: str, two_steps: bool) -> None:
    pdf, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "fixture", pdf)
    fixture = json.loads(files["meta"].read_text(encoding="utf-8"))
    values = fixture.pop("drill_kit")
    stop = values.pop("drill_stop")

    # Fill a fresh copy of the shipped template, retaining its kit fields and audit defaults.
    staging = tmp_path / "staging"
    assert importer.main(["init-templates", "--out", str(staging)]) == 0
    files["meta"] = staging / "vendor_bundle.json"
    meta = json.loads(files["meta"].read_text(encoding="utf-8"))
    del meta["template_status"], meta["verification_status"]
    meta.update(fixture)
    kit = meta["drill_kit"]
    assert kit["guidance_type"] is None
    assert kit["allow_two_step_protocol"] is False and kit["two_step_rationale"] is None
    kit.update(values)
    kit["guidance_type"] = mode
    example = meta["_guidance_examples"][mode]
    with files["drills"].open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    if mode == "c_stop":
        assert example.keys() == {"drill_stop"}
        assert example["drill_stop"].keys() == stop.keys()
        example["drill_stop"].update(stop)
    elif mode == "sleeve_in_sleeve":
        assert example.keys() == {"key_id_mm", "key_od_mm", "key_height_mm"}
        example.update(key_id_mm=4.0, key_od_mm=4.6, key_height_mm=1.0)
        # The extra 1 mm of key height reduces the fixture's 1.5 mm collar to 0.5 mm.
        for row in rows:
            row[header.index("collar_height_mm")] = "0.5"
    else:
        assert example.keys() == {"stopper_diameter_mm"}
        example["stopper_diameter_mm"] = 6.0
    kit.update(example)
    if two_steps:
        rows.pop(1)  # pilot -> final, with contiguous indices
        rows[1][header.index("step_index")] = "2"
        kit.update(allow_two_step_protocol=True, two_step_rationale="Fixture IFU p. 9 specifies pilot and final.")
    _write_csv(files["drills"], importer.DRILL_STEP_CSV_COLUMNS, rows)
    files["meta"].write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    out = tmp_path / "catalog.local.json"
    args = [arg for name, path in files.items() for arg in ("--" + name, str(path))]
    assert importer.main(["build", *args, "--out", str(out)]) == 0
    report = cat_mod.validate_commercial_catalog_bundle(out)
    assert report["valid"] is True, report["errors"]
    built = json.loads(out.read_text(encoding="utf-8"))
    assert "_guidance_examples" not in built
    assert built["provenance"]["human_verified"] is False
    result = built["drill_kit"]
    assert result["guidance_type"] == mode
    assert ("drill_stop" in result) == (mode == "c_stop")
    assert all(result[key] == value for key, value in example.items())
    assert "allow_two_step_protocol" not in result and "two_step_rationale" not in result
    protocol = result["drill_protocol"][0]
    assert len(protocol["steps"]) == (2 if two_steps else 3)
    assert protocol["allow_two_step_protocol"] is two_steps
    assert protocol["two_step_rationale"] == kit["two_step_rationale"]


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
    assert rep_strict_ok["document_code"] == "IFU-ACME-001"
    assert rep_strict_ok["revision"] == "Rev. 01"
    assert "pdf_byte_size" not in rep_strict_ok
    assert "pdf_basename" not in rep_strict_ok
    assert pdf_path.name not in verify_report_path.read_text(encoding="utf-8")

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
# 5. Ruthless adversarial pre-audit regression tests (S3-CAT-2)
# ---------------------------------------------------------------------------

def test_adversarial_symlink_dotdot_traversal_rejected(tmp_path: Path) -> None:
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    secret_pdf, _, _ = _write_synthetic_pdf(tmp_path / "secret.pdf")
    safe_dir = tmp_path / "safe_dir"
    safe_dir.mkdir()
    link_sub = safe_dir / "link_sub"
    try:
        os.symlink(real_dir, link_sub)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation requires elevated privileges on this platform")

    traversal = link_sub / ".." / "secret.pdf"
    assert traversal.exists()
    assert importer._path_chain_has_symlink(traversal) is True

    files = _populate_valid_staging(tmp_path / "staging", traversal)
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "rep.json"
    rc = importer.main([
        "build",
        "--meta", str(files["meta"]),
        "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]),
        "--drills", str(files["drills"]),
        "--pdf", str(traversal),
        "--out", str(out_cat),
        "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "PDF_SYMLINK_REJECTED" in _read_report(rep_path)["summary"]["error_codes"]
    assert str(secret_pdf) not in rep_path.read_text(encoding="utf-8")


def test_adversarial_verify_uses_in_memory_dict_and_rejects_flat_protocol_gaps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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

    # Verify must not re-open catalog from disk via validate_commercial_catalog_bundle (TOCTOU closed).
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("cmd_verify must validate already-loaded catalog_raw, not re-open disk")

    monkeypatch.setattr(cat_mod, "validate_commercial_catalog_bundle", _boom)
    assert importer.main(["verify", "--catalog", str(out_cat), "--pdf", str(pdf_path)]) == 0

    # Flat drill_protocol missing pdf_page & having mismatched tip_length_mm must fail provenance.
    data = json.loads(out_cat.read_text(encoding="utf-8"))
    flat_steps = []
    for step in data["drill_kit"]["drill_protocol"][0]["steps"]:
        s = dict(step)
        s.pop("pdf_page", None)
        s["tip_length_mm"] = 2.5  # contradicts kit drill_tip_length_mm=0.7
        flat_steps.append(s)
    data["drill_kit"]["drill_protocol"] = flat_steps
    out_cat.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rep_path = tmp_path / "verify_flat.json"
    rc = importer.main(["verify", "--catalog", str(out_cat), "--pdf", str(pdf_path), "--report", str(rep_path)])
    assert rc == 1
    codes = _read_report(rep_path)["summary"]["error_codes"]
    assert "PROVENANCE_INVALID_PDF_PAGE" in codes
    assert "DRILL_TIP_LENGTH_MISMATCH" in codes


@pytest.mark.parametrize(
    "bad_formula",
    ["\uff1dSUM(1,1)", "\uff0bCMD", "\uff0d1+1", "\uff20SUM(1,1)", "\u22121+1", "\u00a0\uff1dSUM(1)"],
)
def test_adversarial_fullwidth_and_unicode_minus_formula_injection_rejected(tmp_path: Path, bad_formula: str) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    _write_csv(
        files["implants"],
        importer.IMPLANT_CSV_COLUMNS,
        [["ACME-IMP-4010", bad_formula, "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"]],
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "rep.json"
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


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://docs.acmefixture.example:abc/ifu.pdf",
        "https://docs.acmefixture.example:99999/ifu.pdf",
        "https://docs.acmefixture.example:/ifu.pdf",
        "https://docs.acmefixture.example/a\\b.pdf",
        "https://vendor.invalid/ifu.pdf",
        "https://vendor.localhost/ifu.pdf",
        "https://printer.local/ifu.pdf",
    ],
)
def test_adversarial_malformed_https_urls_rejected(tmp_path: Path, bad_url: str) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path, prov_overrides={"manufacturer_pdf_url": bad_url})
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "rep.json"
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
    assert "PROVENANCE_INVALID_URL" in _read_report(rep_path)["summary"]["error_codes"]


def test_adversarial_report_zero_phi_proto_id_and_host_path_patterns(tmp_path: Path) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    _write_csv(
        files["drills"],
        importer.DRILL_STEP_CSV_COLUMNS,
        [
            ["patient@clinic.example", "ACME-IMP-4010", "ACME-SLV-50", "2", "D1", "pilot", "2.0", "22.0", "1.5", "", "9"],
            ["patient@clinic.example", "ACME-IMP-4010", "ACME-SLV-50", "1", "D2", "twist", "3.0", "22.0", "1.5", "", "9"],
        ],
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "rep.json"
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
    raw = rep_path.read_text(encoding="utf-8")
    assert "patient@clinic.example" not in raw
    assert "CSV_BAD_STEP_ORDER" in json.loads(raw)["summary"]["error_codes"]

    assert importer._HOST_PATH_RE.search("/etc/passwd") is not None
    assert importer._HOST_PATH_RE.search("~/Desktop/ifu.pdf") is not None
    assert importer._HOST_PATH_RE.search("https://docs.acmefixture.example/~docs/ifu.pdf") is None


def test_adversarial_build_hardening_crashes_tip_hash_quotes_and_io_conflicts(tmp_path: Path) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "rep.json"

    # 1. Unhashable compatible_implant_refs ([{}]) must fail closed without TypeError crash.
    files_uh = _populate_valid_staging(tmp_path / "st_uh", pdf_path)
    m_uh = json.loads(files_uh["meta"].read_text(encoding="utf-8"))
    m_uh["drill_kit"]["compatible_implant_refs"] = [{}]
    files_uh["meta"].write_text(json.dumps(m_uh), encoding="utf-8")
    assert importer.main([
        "build", "--meta", str(files_uh["meta"]), "--implants", str(files_uh["implants"]),
        "--sleeves", str(files_uh["sleeves"]), "--drills", str(files_uh["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
    ]) == 1
    assert "KIT_IMPLANT_REF_MISMATCH" in _read_report(rep_path)["summary"]["error_codes"]

    # 2. Explicit null compatible_implant_refs rejected.
    m_uh["drill_kit"]["compatible_implant_refs"] = None
    files_uh["meta"].write_text(json.dumps(m_uh), encoding="utf-8")
    assert importer.main([
        "build", "--meta", str(files_uh["meta"]), "--implants", str(files_uh["implants"]),
        "--sleeves", str(files_uh["sleeves"]), "--drills", str(files_uh["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
    ]) == 1
    assert "KIT_IMPLANT_REF_MISMATCH" in _read_report(rep_path)["summary"]["error_codes"]

    # 3. 5000-digit pdf_page (and 5000 zeros) must not crash with int_max_str_digits ValueError.
    for huge_page in ("9" * 5000, "0" * 5000):
        files_hp = _populate_valid_staging(tmp_path / f"st_hp_{huge_page[0]}", pdf_path)
        _write_csv(
            files_hp["implants"],
            importer.IMPLANT_CSV_COLUMNS,
            [["ACME-IMP-4010", "AcmeTaper", "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", huge_page]],
        )
        assert importer.main([
            "build", "--meta", str(files_hp["meta"]), "--implants", str(files_hp["implants"]),
            "--sleeves", str(files_hp["sleeves"]), "--drills", str(files_hp["drills"]),
            "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
        ]) == 1
        assert "CSV_INVALID_PDF_PAGE" in _read_report(rep_path)["summary"]["error_codes"]

    # 4. Malformed CSV quoting (strict=True) rejected (trailing chars after quote & unclosed quote).
    hdr = ",".join(importer.IMPLANT_CSV_COLUMNS)
    for bad_idx, bad_line in enumerate((
        hdr + '\nACME-IMP-4010,"Ac"meTaper,ACME-RP,standard,4.0,3.2,10.0,4.0,0.5,0.4,4.2,5\n',
        hdr + '\nACME-IMP-4010,"AcmeTaper,ACME-RP,standard,4.0,3.2,10.0,4.0,0.5,0.4,4.2,5\n',
    )):
        files_q = _populate_valid_staging(tmp_path / f"st_q_{bad_idx}", pdf_path)
        files_q["implants"].write_text(bad_line, encoding="utf-8")
        assert importer.main([
            "build", "--meta", str(files_q["meta"]), "--implants", str(files_q["implants"]),
            "--sleeves", str(files_q["sleeves"]), "--drills", str(files_q["drills"]),
            "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
        ]) == 1
        assert "CSV_PARSE_ERROR" in _read_report(rep_path)["summary"]["error_codes"]

    # 5. Step tip_length_mm contradiction rejected.
    files_tip = _populate_valid_staging(tmp_path / "st_tip", pdf_path)
    _write_csv(
        files_tip["drills"],
        importer.DRILL_STEP_CSV_COLUMNS,
        [
            ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50", "1", "ACME-DRL-20", "pilot", "2.0", "22.0", "1.5", "9999", "9"],
            ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50", "2", "ACME-DRL-30", "twist", "3.0", "22.0", "1.5", "2.5", "9"],
            ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50", "3", "ACME-DRL-38", "final", "3.8", "22.0", "1.5", "0.7", "10"],
        ],
    )
    assert importer.main([
        "build", "--meta", str(files_tip["meta"]), "--implants", str(files_tip["implants"]),
        "--sleeves", str(files_tip["sleeves"]), "--drills", str(files_tip["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
    ]) == 1
    tip_codes = _read_report(rep_path)["summary"]["error_codes"]
    assert "INVALID_DRILL_TIP_LENGTH" in tip_codes
    assert "DRILL_TIP_LENGTH_MISMATCH" in tip_codes

    # 6. Pre-verified meta (even with matching hash/size/reviewer/timestamp) blocked on build (R-CAT1-12);
    #    human_verified=False with reviewer blocked.
    _, pdf_sha_full, pdf_size_full = _write_synthetic_pdf(tmp_path / "ifu_preverified.pdf")
    files_pv = _populate_valid_staging(
        tmp_path / "st_pv", tmp_path / "ifu_preverified.pdf",
        human_verified=True, verified_by="BAC-SI-TAI-MAY", verified_at="2026-12-19T09:00:00+07:00",
        prov_overrides={"pdf_sha256": pdf_sha_full, "pdf_byte_size": pdf_size_full},
    )
    assert importer.main([
        "build", "--meta", str(files_pv["meta"]), "--implants", str(files_pv["implants"]),
        "--sleeves", str(files_pv["sleeves"]), "--drills", str(files_pv["drills"]),
        "--pdf", str(tmp_path / "ifu_preverified.pdf"), "--out", str(out_cat), "--report", str(rep_path),
    ]) == 1
    assert not out_cat.exists()
    assert "PROVENANCE_BUILD_REQUIRES_UNVERIFIED" in _read_report(rep_path)["summary"]["error_codes"]

    files_inc = _populate_valid_staging(
        tmp_path / "st_inc", pdf_path,
        human_verified=False, verified_by="BAC-SI-TAI-MAY", verified_at=None,
    )
    assert importer.main([
        "build", "--meta", str(files_inc["meta"]), "--implants", str(files_inc["implants"]),
        "--sleeves", str(files_inc["sleeves"]), "--drills", str(files_inc["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
    ]) == 1
    assert "PROVENANCE_INCONSISTENT_VERIFICATION" in _read_report(rep_path)["summary"]["error_codes"]

    # 7. Duplicate JSON key rejected before assembly (returns None).
    files_dk = _populate_valid_staging(tmp_path / "st_dk", pdf_path)
    raw_dk = files_dk["meta"].read_text(encoding="utf-8").replace(
        '"is_template": false,', '"is_template": true,\n  "is_template": false,'
    )
    files_dk["meta"].write_text(raw_dk, encoding="utf-8")
    loaded_dk, dk_errs = importer._load_strict_json(files_dk["meta"], target="meta")
    assert loaded_dk is None
    assert any(e["code"] == "DUPLICATE_JSON_KEY" for e in dk_errs)

    # 8. Underscore comment PHI key & duplicate meta.items / meta.drill_kit.drill_protocol rejected.
    files_us = _populate_valid_staging(
        tmp_path / "st_us", pdf_path,
        meta_overrides={"_patient_name": "patient@clinic.example", "items": []},
    )
    m_us = json.loads(files_us["meta"].read_text(encoding="utf-8"))
    m_us["drill_kit"]["drill_protocol"] = []
    files_us["meta"].write_text(json.dumps(m_us), encoding="utf-8")
    assert importer.main([
        "build", "--meta", str(files_us["meta"]), "--implants", str(files_us["implants"]),
        "--sleeves", str(files_us["sleeves"]), "--drills", str(files_us["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
    ]) == 1
    us_codes = _read_report(rep_path)["summary"]["error_codes"]
    assert "PHI_EMAIL" in us_codes
    assert "DUPLICATE_IMPLANTS_SOURCE" in us_codes
    assert "DUPLICATE_DRILL_PROTOCOL_SOURCE" in us_codes

    # 9. --out being a directory, --out matching input, and --report matching --out fail cleanly.
    out_dir = tmp_path / "out_is_dir"
    out_dir.mkdir()
    files_io = _populate_valid_staging(tmp_path / "st_io", pdf_path)
    assert importer.main([
        "build", "--meta", str(files_io["meta"]), "--implants", str(files_io["implants"]),
        "--sleeves", str(files_io["sleeves"]), "--drills", str(files_io["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_dir), "--report", str(rep_path),
    ]) == 1
    assert "OUTPUT_NOT_REGULAR_FILE" in _read_report(rep_path)["summary"]["error_codes"]
    assert str(out_dir) not in rep_path.read_text(encoding="utf-8")

    assert importer.main([
        "build", "--meta", str(files_io["meta"]), "--implants", str(files_io["implants"]),
        "--sleeves", str(files_io["sleeves"]), "--drills", str(files_io["drills"]),
        "--pdf", str(pdf_path), "--out", str(files_io["meta"]), "--report", str(rep_path),
    ]) == 1
    assert "OUTPUT_CONFLICTS_WITH_INPUT" in _read_report(rep_path)["summary"]["error_codes"]

    assert importer.main([
        "build", "--meta", str(files_io["meta"]), "--implants", str(files_io["implants"]),
        "--sleeves", str(files_io["sleeves"]), "--drills", str(files_io["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(out_cat),
    ]) == 1
    assert not out_cat.exists()

    # 10. NFC/NFD visually identical duplicate implant ref rejected.
    files_nfc = _populate_valid_staging(tmp_path / "st_nfc", pdf_path)
    _write_csv(
        files_nfc["implants"],
        importer.IMPLANT_CSV_COLUMNS,
        [
            ["ACME-\u00c9-1", "AcmeTaper", "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"],
            ["ACME-E\u0301-1", "AcmeTaper", "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"],
        ],
    )
    assert importer.main([
        "build", "--meta", str(files_nfc["meta"]), "--implants", str(files_nfc["implants"]),
        "--sleeves", str(files_nfc["sleeves"]), "--drills", str(files_nfc["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
    ]) == 1
    assert "CSV_DUPLICATE_REF" in _read_report(rep_path)["summary"]["error_codes"]


# ---------------------------------------------------------------------------
# 6. Opus Step 2 ruling (§B.5-B.6) & R-CAT1-12 tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "synth_reviewer",
    [
        "SYNTHETIC-REVIEWER-1",
        "synthetic_tester",
        "SyntheticDoc",
        "\u200bSYNTHETIC-REVIEWER-1",
        "\uff33\uff39\uff2e\uff34\uff28\uff25\uff34\uff29\uff23-1",
    ],
)
def test_opus_b5_synthetic_reviewer_rejected_while_bac_si_allowed(tmp_path: Path, synth_reviewer: str) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    out_cat = tmp_path / "out.json"
    assert importer.main([
        "build", "--meta", str(files["meta"]), "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]), "--drills", str(files["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat),
    ]) == 0

    built = json.loads(out_cat.read_text(encoding="utf-8"))
    built["provenance"]["human_verified"] = True
    built["provenance"]["verified_by"] = synth_reviewer
    built["provenance"]["verified_at"] = "2026-12-19T09:00:00+07:00"
    out_cat.write_text(json.dumps(built, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rep_path = tmp_path / "rep_synth.json"
    rc = importer.main([
        "verify", "--catalog", str(out_cat), "--pdf", str(pdf_path),
        "--strict-provenance", "--report", str(rep_path),
    ])
    assert rc == 1
    assert "PROVENANCE_SYNTHETIC_REVIEWER_REJECTED" in _read_report(rep_path)["summary"]["error_codes"]

    built["provenance"]["verified_by"] = "BAC-SI-TAI-MAY"
    out_cat.write_text(json.dumps(built, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert importer.main([
        "verify", "--catalog", str(out_cat), "--pdf", str(pdf_path), "--strict-provenance",
    ]) == 0


@pytest.mark.parametrize(
    "bad_url, expected_code",
    [
        ("data:application/pdf;base64,JVBERi0=", "PROVENANCE_URL_NOT_HTTPS"),
        ("javascript:alert(1)", "PROVENANCE_URL_NOT_HTTPS"),
        ("file:///etc/passwd", "PROVENANCE_URL_NOT_HTTPS"),
        ("https://user:pass@docs.acmefixture.example/ifu.pdf", "PROVENANCE_INVALID_URL"),
        ("https://docs.acmefixture.example/ifu.pdf?token=secret", "PROVENANCE_INVALID_URL"),
        ("https://docs.acmefixture.example/ifu.pdf?", "PROVENANCE_INVALID_URL"),
        ("https://docs.acmefixture.example/ifu.pdf#page=3", "PROVENANCE_INVALID_URL"),
        ("https://docs.acmefixture.example/ifu.pdf#", "PROVENANCE_INVALID_URL"),
        ("https://127.0.0.1/ifu.pdf", "PROVENANCE_INVALID_URL"),
        ("https://[::1]/ifu.pdf", "PROVENANCE_INVALID_URL"),
        ("https://docs.acmefixture.example/tai-lieu-\u0111.pdf", "PROVENANCE_INVALID_URL"),
        ("https://docs.acmefixture.example/" + ("a" * 500) + ".pdf", "PROVENANCE_INVALID_URL"),
    ],
)
def test_opus_b5_strict_url_validator_and_no_phi_carveout(tmp_path: Path, bad_url: str, expected_code: str) -> None:
    err = importer._validate_https_url(bad_url)
    assert err is not None
    assert err[0] == expected_code

    # Confirm NO carve-out in scan_catalog_phi: >=9-digit run in URL path is still blocked.
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    digit_url = "https://docs.acmefixture.example/doc/123456789/ifu.pdf"
    assert importer._validate_https_url(digit_url) is None
    files = _populate_valid_staging(
        tmp_path / "staging_phi_url", pdf_path, prov_overrides={"manufacturer_pdf_url": digit_url}
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "rep_phi_url.json"
    rc = importer.main([
        "build", "--meta", str(files["meta"]), "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]), "--drills", str(files["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
    ])
    assert rc == 1
    assert not out_cat.exists()
    assert "PHI_NATIONAL_ID" in _read_report(rep_path)["summary"]["error_codes"]


@pytest.mark.parametrize("bad_text", ["\t=SUM(1)", "\r=SUM(1)", "\tAcme", "\rAcme"])
def test_opus_b6_csv_tab_cr_formula_and_strict_decimal_numeric(tmp_path: Path, bad_text: str) -> None:
    pdf_path, _, _ = _write_synthetic_pdf(tmp_path / "ifu.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf_path)
    _write_csv(
        files["implants"],
        importer.IMPLANT_CSV_COLUMNS,
        [["ACME-IMP-4010", bad_text, "ACME-RP", "standard", "4.0", "3.2", "10.0", "4.0", "0.5", "0.4", "4.2", "5"]],
    )
    out_cat = tmp_path / "out.json"
    rep_path = tmp_path / "rep.json"
    rc = importer.main([
        "build", "--meta", str(files["meta"]), "--implants", str(files["implants"]),
        "--sleeves", str(files["sleeves"]), "--drills", str(files["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
    ])
    assert rc == 1
    assert "CSV_FORMULA_INJECTION" in _read_report(rep_path)["summary"]["error_codes"]

    for bad_num in ("-0.2", "+4.0", "1e2", "4,0", "4.", ".5", "0." + ("0" * 80) + "1"):
        errs: list[dict[str, str]] = []
        assert importer._parse_csv_float(
            bad_num, required=True, allow_zero=False, target="implants_csv", field_path="row[2].diameter_mm", errors=errs
        ) is None
        assert errs, f"Expected rejection for {bad_num!r}"


def test_r_cat1_12_build_output_always_human_verified_false_and_report_fields(tmp_path: Path) -> None:
    pdf_path, pdf_sha, pdf_size = _write_synthetic_pdf(tmp_path / "UniqueSecretVendorFile_777.pdf")
    files_ok = _populate_valid_staging(tmp_path / "st_ok", pdf_path, human_verified=False)
    out_cat = tmp_path / "built.json"
    rep_path = tmp_path / "build_rep.json"
    assert importer.main([
        "build", "--meta", str(files_ok["meta"]), "--implants", str(files_ok["implants"]),
        "--sleeves", str(files_ok["sleeves"]), "--drills", str(files_ok["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_cat), "--report", str(rep_path),
    ]) == 0
    built = json.loads(out_cat.read_text(encoding="utf-8"))
    assert built["provenance"]["human_verified"] is False
    assert built["provenance"]["verified_by"] is None
    assert built["provenance"]["verified_at"] is None

    raw_rep = rep_path.read_text(encoding="utf-8")
    rep = json.loads(raw_rep)
    assert rep["pdf_sha256"] == pdf_sha
    assert rep["document_code"] == "IFU-ACME-001"
    assert rep["revision"] == "Rev. 01"
    assert "pdf_byte_size" not in rep
    assert "UniqueSecretVendorFile_777.pdf" not in raw_rep

    # Even with fully valid pre-bound hash/size/reviewer/timestamp, build refuses human_verified=True.
    files_pv = _populate_valid_staging(
        tmp_path / "st_pv_full", pdf_path,
        human_verified=True, verified_by="BAC-SI-TAI-MAY", verified_at="2026-12-19T09:00:00+07:00",
        prov_overrides={"pdf_sha256": pdf_sha, "pdf_byte_size": pdf_size},
    )
    out_blocked = tmp_path / "must_not_exist.json"
    rc_pv = importer.main([
        "build", "--meta", str(files_pv["meta"]), "--implants", str(files_pv["implants"]),
        "--sleeves", str(files_pv["sleeves"]), "--drills", str(files_pv["drills"]),
        "--pdf", str(pdf_path), "--out", str(out_blocked), "--report", str(rep_path),
    ])
    assert rc_pv == 1
    assert not out_blocked.exists()
    assert "PROVENANCE_BUILD_REQUIRES_UNVERIFIED" in _read_report(rep_path)["summary"]["error_codes"]


# ---------------------------------------------------------------------------
# 7. Python 3.9 AST, zero qt/slicer imports, zero bare except: pass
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

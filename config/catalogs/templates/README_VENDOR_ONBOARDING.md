# Audited Vendor Implant & Drill Kit Onboarding Guide (DoD #8)

> **STRICT ZERO-FABRICATION POLICY:** The templates in this directory contain **zero** real manufacturer dimensions and **zero** real product specifications (no Osstem, Dentium, Straumann, or any other brand figures). Every template carries `is_template: true`, `not_real_clinical_products: true`, `human_verified: false`, and `TEMPLATE_PLACEHOLDER_NOT_CLINICAL` markers so it can **never** pass clinic unlock.
>
> Research/planning support prototype only — **not** cleared for unsupervised clinical treatment.

---

## 1. Template Files in This Directory

| File | Purpose |
|---|---|
| `vendor_bundle_TEMPLATE.json` | Catalog metadata, PDF provenance, handpiece and drill kit, guidance fields for three modes, and the two-step protocol audit. |
| `vendor_implants_TEMPLATE.csv` | Implant matrix (`ref`, `model`, `platform`, `kind`, `diameter_mm`, `apex_diameter_mm`, `length_mm`, optional coronal/apical/seat dimensions, `pdf_page`). |
| `vendor_sleeves_TEMPLATE.csv` | Surgical guide sleeves (`ref`, `inner_diameter_mm`, `outer_diameter_mm`, `height_mm`, `offset_mm`, optional wall/seat/collar/lip dimensions, `pdf_page`). |
| `vendor_drill_steps_TEMPLATE.csv` | Per-`(implant_ref, sleeve_ref)` ordered drilling sequence (`protocol_id`, `implant_ref`, `sleeve_ref`, `step_index`, `drill_ref`, `role`, `diameter_mm`, `working_length_mm`, optional `collar_height_mm`, optional `tip_length_mm_optional`, `pdf_page`). |

**Keep local vendor files private & uncommitted:** Store downloaded official manufacturer PDFs in a local (non-committed) directory (e.g., `config/catalogs/pdfs/`) and generated vendor catalogs as `*.local.json` (e.g., `config/catalogs/real_catalog.local.json`).

---

## 2. Step-by-Step Onboarding Workflow (< 1 Hour per System)

### Step 1 — Initialize a staging workspace from templates
```bash
# macOS / Linux
python -X utf8 scripts/import_vendor_catalog.py init-templates --out config/catalogs/staging/my_vendor

# Windows (PowerShell)
.\.venv\Scripts\python.exe -X utf8 scripts\import_vendor_catalog.py init-templates --out config\catalogs\staging\my_vendor
```
*(Refuses to overwrite existing files unless `--overwrite` is explicitly passed.)*

### Step 2 — Place the official manufacturer IFU/PDF locally & transcribe strictly from the PDF
1. Save the official manufacturer PDF locally (must be a regular file — symlinks and Windows NTFS junctions are rejected).
2. Edit the generated `vendor_bundle.json`, `vendor_implants.csv`, `vendor_sleeves.csv`, and `vendor_drill_steps.csv` strictly from the official PDF:
   - Remove `template_status` and `verification_status`. Replace all remaining placeholder strings with values from the source.
   - Set `"is_template": false` and `"not_real_clinical_products": false` on your local working copy.
   - Fill `provenance.manufacturer_pdf_url` (strictly `https://`), `document_code`, `revision`, `publication_date` (`YYYY-MM-DD`), and `transcribed_by` (human operator ID).
   - Leave `provenance.pdf_sha256` as `""` (or `TEMPLATE_PLACEHOLDER_NOT_CLINICAL`) and `pdf_byte_size` as `0` so `build` computes the exact values from `--pdf` on disk.
   - Leave `provenance.human_verified` as `false`, `verified_by` as `null`, and `verified_at` as `null` until Step 4 human review.

#### Select one guidance mode

Set `drill_kit.guidance_type` to one of the three values below. Copy only the fields inside the matching `_guidance_examples` entry into `drill_kit` and fill in the values from the IFU. The importer discards the top-level examples. When changing modes, remove the previous mode's fields first.

| Mode | Fields to copy | Checks for every linked sleeve |
|---|---|---|
| `c_stop` | `drill_stop` object with `inner_diameter_mm`, `outer_diameter_mm`, `min_wall_mm`, `opening_angle_deg` | The stop's inner diameter must exceed every drill diameter and be smaller than the sleeve contact diameter. Its outer diameter must exceed the sleeve bore. Wall thickness must meet `min_wall_mm`. |
| `sleeve_in_sleeve` | `key_id_mm`, `key_od_mm`, `key_height_mm` | Each drill diameter must be smaller than the key ID. The key ID must be smaller than the key OD, which must be smaller than the sleeve bore. Key height must be positive. |
| `integrated_collar` | `stopper_diameter_mm` | The stopper diameter must exceed the sleeve bore. |

Omit `drill_stop` entirely for both mechanical modes. Even an empty object triggers `CONFLICTING_GUIDANCE_FIELDS`.

#### Document any two-step exception

Use at least three steps per protocol by default. Keep `allow_two_step_protocol` set to `false` and `two_step_rationale` set to `null`. If the IFU specifies exactly two steps, the first must be `initial` or `pilot` and the second must be `final`. Set the flag to `true` and enter a rationale of 10–500 characters citing the IFU. The importer moves these two fields from `drill_kit` to **each** generated protocol. Only use the exception for a batch covered by that rationale.

### Step 3 — Build, hash the PDF, and run fail-closed geometric + PHI validation
```bash
python -X utf8 scripts/import_vendor_catalog.py build \
  --meta config/catalogs/staging/my_vendor/vendor_bundle.json \
  --implants config/catalogs/staging/my_vendor/vendor_implants.csv \
  --sleeves config/catalogs/staging/my_vendor/vendor_sleeves.csv \
  --drills config/catalogs/staging/my_vendor/vendor_drill_steps.csv \
  --pdf config/catalogs/pdfs/Official_Vendor_IFU.pdf \
  --out config/catalogs/real_catalog.local.json \
  --report logs/vendor_catalog_build_report.json
```
`build` computes `pdf_sha256` and `pdf_byte_size` directly from `--pdf`, verifies `%PDF-` magic bytes, parses all CSVs strictly, runs `ivn.catalog.validate_commercial_catalog_bundle` (`Fraction` drill stack-up, PHI/F06/placeholder scans) and `ivn.real_setup.validate_catalog`. It **never** sets `human_verified=true` or flips safety flags automatically.

### Step 4 — Human clinician page-by-page verification & sign-off
1. A human clinician compares every implant, sleeve, drill step, and kit parameter in the built JSON against the cited `pdf_page` in the official PDF.
2. Only after verifying all numbers, the human edits the built JSON to set:
   - `"human_verified": true`
   - `"verified_by": "BAC-SI-TAI-MAY"` *(must be a human reviewer listed in `config/reviewers.json`; AI/agent IDs are strictly blocked)*
   - `"verified_at": "2026-12-19T09:00:00+07:00"` *(timezone-aware ISO-8601 timestamp with `Z` or `±HH:MM`)*
3. Run strict provenance verification and L6 Group A readiness check:
```bash
python -X utf8 scripts/import_vendor_catalog.py verify \
  --catalog config/catalogs/real_catalog.local.json \
  --pdf config/catalogs/pdfs/Official_Vendor_IFU.pdf \
  --strict-provenance \
  --report logs/vendor_catalog_verify_report.json

python -X utf8 scripts/check_l6_data_readiness.py \
  --catalog config/catalogs/real_catalog.local.json
```

---

## 3. Strict Data-Entry & Safety Rules (Fail-Closed)

1. **Units & Decimals:** All physical dimensions are strictly in millimetres (`mm`) parsed via strict unsigned `Decimal` matching `^\d+(\.\d+)?$` (e.g., `4.0`, `10.5`). Comma decimals (`4,0`), negative numbers, exponents, `NaN`/`Inf`, and empty required cells are rejected — missing cells are **never** defaulted to `0.0`.
2. **Exact CSV Headers, Strict Quoting & No Formulas:** Do not rename, reorder, add, or drop CSV columns. Malformed CSV quoting is rejected (`strict=True`). Text cells starting with `=`, `+`, `-`, `@`, `\t`, `\r`, Unicode minus `−`, or fullwidth equivalents (`＝`, `＋`, `－`, `＠`) are rejected (CSV formula injection guard).
3. **PDF Page Citations:** Every implant, sleeve, and drill step row must include `pdf_page` as an integer `>= 1`.
4. **ASCII / Latin-Vietnamese Text Only:** Transcribe bilingual manufacturer PDFs (e.g., Korean/Japanese/Chinese/Russian sections) into English/Latin-Vietnamese text only — non-Latin script characters trigger `PHI_FORBIDDEN_UNICODE`. Standard dental diameter prefix `Ø` before digits (e.g., `Ø4.0`) and `®`/`™` are permitted.
5. **Zero PHI & Zero F06 Claims:** Never include patient names, emails, phone numbers, `>= 9`-digit numeric IDs, DICOM tags, local filesystem paths, or quantitative bone-density / HU / Misch (`D1`–`D4`) claims.
6. **Zero Host-Path Reports:** Validation JSON reports emitted via `--report` never echo host file paths, PDF basenames, or PHI; they store only `pdf_sha256`, clean `document_code`/`revision`, status, counts, and error codes (no PDF basename or byte size).
7. **Drill sequence** — Follow stage order (`initial` or `lance`, `pilot`, `twist`, `shaping`, `tap` or `final`). Start with `initial`, `lance` or `pilot` and end with `shaping`, `tap` or `final`. Partial-depth roles (`cortical`, `countersink`) block validation. Diameters must increase strictly, stay within the implant diameter and remain smaller than the sleeve bore.
8. **Working length** — Choose a value listed in `available_drill_lengths_mm`. Required reach equals implant length plus sleeve offset, sleeve height, lip height and the step's tip length. A blank `tip_length_mm_optional` uses `drill_tip_length_mm`. An explicit tip length cannot exceed that value. Add `key_height_mm` only for `sleeve_in_sleeve`. Working length must exceed reach for `c_stop`. Both mechanical modes also allow equality with a blank or zero `collar_height_mm`. If given, the collar height must match working length minus reach.

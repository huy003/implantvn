# AUDIT — S3-CAT-2 Vendor Implant & Drill-Kit Catalog Importer (DoD #8)

| Field | Value |
|---|---|
| Audited SHA | `49ad0852` (`49ad08520e31a10a5d76d34a65f3583c89bb2b10`), branch `team/S3-CAT-2-VENDOR-IMPORTER` |
| Base | `f5403e46` (`main`) |
| Auditor | `Claude Opus 5.5 High · max5x` (independent, cross-ecosystem Step 5) |
| Date | 2026-12-19 |
| Implementer / hardener | Gemini 4 Neon High / Gemini Helium (XHigh) |

**VERDICT: PASS** (0 P0, 0 P1)

**P0: 0 | P1: 0 | P2: 2 | P3: 4**

Verification level: synthetic fixtures + `.venv` pytest + an independent adversarial probe that I wrote (`/tmp`, not committed). This is not a `PythonSlicer` run on `real_lower`/`real_upper` and has no clinical sign-off. Neither is needed for this WP: it is a CLI and data importer with no geometry, UI or Slicer surface.

---

## 1. Exact SHA and scope hygiene: PASS

- `git rev-parse HEAD` returns `49ad0852…`. There are three commits on top of `f5403e46`: `0539c012` → `304f1f5e` → `49ad0852`.
- `git diff --stat f5403e46..HEAD` shows **exactly 7 new files** with 3907 insertions. No existing file is modified (`ivn/catalog.py`, `ivn/decision/model.py` and `config/reviewers.json` are untouched):
  - `config/catalogs/templates/{README_VENDOR_ONBOARDING.md, vendor_bundle_TEMPLATE.json, vendor_implants_TEMPLATE.csv, vendor_sleeves_TEMPLATE.csv, vendor_drill_steps_TEMPLATE.csv}`
  - `scripts/import_vendor_catalog.py` (2347 lines)
  - `tests/test_import_vendor_catalog.py` (1428 lines)
- **Templates contain no fabricated vendor specs.** Every numeric cell in the CSVs is blank. In the JSON template every number is `null`, `[]` or `0`. All identifiers are `TEMPLATE_PLACEHOLDER_NOT_CLINICAL*`. The template sets `is_template=true`, `not_real_clinical_products=true` and `human_verified=false`, and its URL uses the reserved `.invalid` TLD. The README names brands only inside the "no … figures" disclaimer. An unmodified template fails `build` with `PLACEHOLDER_NOT_ALLOWED` (e2e test).
- The script has **no `qt`/`slicer` imports**. Its imports are stdlib plus `ivn.atomic_io`, `ivn.catalog`, `ivn.decision.model` and `ivn.real_setup`.
- **Python 3.9 AST is clean.** I checked both files with `ast.parse(..., feature_version=(3,9))`.
- **There is no bare `except:` and no `except …: pass`.** Every handler either appends a finding, re-raises, or is a scoped `contextlib.suppress` used for temp-file cleanup.

## 2. Opus Step 2 rulings (§B.5–B.6, R-CAT1-8..12): all satisfied

### 2.1 `verified_by` checks (SYNTHETIC, AI blocklist, `BAC-SI-TAI-MAY`): PASS
`validate_provenance` applies these checks in order:
1. `_is_ai_actor`: `ivn.decision.model._is_ai` plus an explicit token set, after NFKC normalization and Cf stripping.
2. `_is_synthetic_reviewer`: NFKC, strip Cf, strip, then `\Asynthetic` with IGNORECASE.
3. `_is_clean_trimmed_str`.
4. `_decision_validate_reviewer`: **exact-match** allowlist against `config/reviewers.json`.

Probe results:

| Input | Result |
|---|---|
| `SYNTHETIC-REVIEWER-1`, lowercase, `​`-prefixed, fullwidth `Ｓ`, soft-hyphen `S­Y…`, leading space | rejected (`synth=True`) |
| `Claude`, `codex2`, `Bac-Si-Bot` | rejected (AI) |
| `BAC-SI-TAI-MAY` | accepted; e2e `verify --strict-provenance` gives rc 0 |
| Cyrillic `ЅYNTHETIC-REVIEWER-1` | gets past the SYNTHETIC regex, but the exact-match allowlist rejects it. See P3-1. |

`config/reviewers.json` still lists `SYNTHETIC-REVIEWER-1`, so the importer-side SYNTHETIC block is the only control stopping it, and that control works.

### 2.2 HTTPS-only URL validator, no PHI carve-out: PASS
`_validate_https_url` is separate from the PHI scan. It enforces:
- ASCII only, at most 512 characters, no whitespace and no `\`
- scheme `https` and the literal prefix `https://`
- no userinfo or `@`, no `?` or query, no `#` or fragment, no empty or out-of-range port
- no IP literal (v4 and v6), and a host matching a strict DNS-label regex, which also rejects `0x7f000001`, `2130706433` and `localhost`
- no `.invalid`, `.local` or `.localhost` TLD
- no host-path pattern

`http:`, `file:`, `data:` and `javascript:` all fail.

There is **no carve-out**. The importer never excludes `manufacturer_pdf_url` from `scan_catalog_phi`. My probe confirms it: `https://vendor.example/nguyen.van.a@gmail.com.pdf` fails with `PHI_EMAIL`, and `…/ifu-0912345678.pdf` fails with `PHI_PHONE`. The template's `.invalid` URL is rejected.

### 2.3 CSV formula injection and strict decimals: PASS
- **Text columns** reject a leading `= + - @ \t \r −`. The check runs on the raw cell, the stripped cell and the NFKC-normalized cell. Probe: `=cmd`, `\tAcme`, ` @x`, fullwidth `＝cmd` and `-Acme` are all rejected with `CSV_FORMULA_INJECTION`.
- **Numeric columns** require `\A[0-9]+(?:\.[0-9]+)?\Z` (ASCII digits only), then `Decimal`, then a finite check and a `> 0` check.
  - Rejected: blank cells (never defaulted to 0.0), comma decimals, `NaN`/`Inf`/`±Infinity`, `+4.0`, `1e1`, `4.`, `0x4`, `4_0`, fullwidth digits, embedded `\t`.
- **Duplicates:** duplicate refs (`CSV_DUPLICATE_REF`), duplicate protocol IDs, protocol pairs and step indexes are all rejected. Duplicate JSON keys are rejected through `object_pairs_hook`.

### 2.4 Symlinks, junctions, PDF magic, SHA-256 and size: PASS
`audit_pdf_file` works in this order:
1. Walks the ancestor chain for symlinks and junctions, including the Windows reparse tags `0xA0000003` and `0xA000000C`. Only the Darwin `/var`, `/tmp` and `/etc` root links are allowed.
2. `lstat` and `S_ISREG`.
3. Opens the file `O_NOFOLLOW`, with an ELOOP fallback.
4. Streams SHA-256 and byte size from disk, and requires the `%PDF-` header and a non-empty file.

Provenance `pdf_sha256` must be exactly 64 lowercase hex characters, and both the hash and `pdf_byte_size` must match the on-disk values. Probe: a PDF under a symlinked parent directory gives `PDF_SYMLINK_REJECTED`, with no output written.

### 2.5 `build` never flips `human_verified`: PASS (R-CAT1-12)
`_assemble_catalog_from_inputs` rejects `human_verified=true` with `PROVENANCE_BUILD_REQUIRES_UNVERIFIED` and never sets `human_verified`, `verified_by` or `verified_at`. `is_template` and `not_real_clinical_products` are copied verbatim.

Probe:

| Case | Result |
|---|---|
| valid build | output has `human_verified=False`, `verified_by=None`, `verified_at=None` |
| `human_verified` missing | `PROVENANCE_INVALID_HUMAN_VERIFIED` |
| `human_verified="false"` | `PROVENANCE_INVALID_HUMAN_VERIFIED` |
| `human_verified=true` | `PROVENANCE_BUILD_REQUIRES_UNVERIFIED` |
| `verified_by` set while `human_verified=false` | `PROVENANCE_INCONSISTENT_VERIFICATION` |

`--strict-provenance` on `verify` is the only path that accepts `human_verified=true`, and it requires an allowlisted non-AI, non-SYNTHETIC reviewer plus a timezone-aware timestamp.

### 2.6 Report JSON: PASS
- **Keys emitted:** `schema`, `command`, `strict_provenance`, `valid`, `status`, `commercial_status`, `clinic_unlock_allowed`, `provenance_valid`, `strict_provenance_passed`, `real_setup_valid`, `pdf_sha256`, `document_code`, `revision`, plus `summary`, `errors` and `warnings`.
- **Keys not emitted:** PDF basename, `pdf_byte_size`, host paths.
- **Sanitizing:** `document_code` and `revision` pass through `_safe_report_text`, which redacts PHI, F06 content and paths. Serialization ends with a PHI scan and a host-path scan.
- **Probe:** I put PHI-like strings in the temp directory name and the PDF name (`Nguyen_Van_A_*`, `Patient_Tran_Thi_B_0912345678.pdf`). No report contained the directory, the name or the phone number. A `document_code` containing PHI fails closed with `PHI_PHONE`.

## 3. Independent `.venv` verification: PASS

```
PYTHONPATH="$PWD:$PWD/slicer/ImplantVN:$PWD/scripts" \
  /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts="" -q tests/test_import_vendor_catalog.py
74 passed in 37.98s
```

The e2e test also shows the built catalog passing `ivn.catalog.validate_commercial_catalog_bundle` (`READY_FOR_L6`), `real_setup.validate_catalog` and L6 Group A.

---

## 4. Findings

### P2-1: A malformed numeric cell makes the error message trip the path-leak guard, so no report is written and the error is misleading
- **Where:** `scripts/import_vendor_catalog.py:945` (the message text) together with `_HOST_PATH_RE` at `:162-170` and the guard at `:1830-1832`.
- **What happens:** The `CSV_INVALID_NUMBER` message contains the literal `^\d+(\.\d+)?$`. After `json.dumps` it becomes `^\\d+(\\.\\d+)?$`, which matches the UNC-path branch `\\\\[A-Za-z0-9._-]+\\[^\s"']+`. `_build_sanitized_report` then raises `ImporterError("REPORT_PATH_LEAK_BLOCKED")`.
- **Reproduce:** Put `1e1`, `4.`, `0x4`, `4_0`, fullwidth `０4.0` or any non-decimal text in a numeric implant cell.
  - The CLI prints `FAIL [REPORT_PATH_LEAK_BLOCKED] … host path` with rc 1.
  - **The `--report` file is not written.** The operator is told there was a host-path leak instead of being told which cell is bad.
- **Why only P2:** The importer still fails closed. No `--out` is written and nothing unsafe is emitted. The cost is diagnostics and usability during real vendor transcription.
- **Fix:** Reword the message without backslashes (for example, "plain unsigned decimal, ASCII digits with optional '.' fraction"). Add a test that runs `build --report` with an `abc`/`1e1` cell and asserts the report exists with `CSV_INVALID_NUMBER`.

### P2-2: A non-strict `build`/`verify` report says `clinic_unlock_allowed: true` while `human_verified=false`
- **Where:** `scripts/import_vendor_catalog.py:1798`, `"clinic_unlock_allowed": bool(overall_valid and commercial_valid)`.
- **What happens:** On a non-strict run, the value is independent of `strict_provenance_passed` and of `provenance.human_verified`.
- **Reproduce:** A valid build of unverified fixture data gives a report with `clinic_unlock_allowed: true`. The e2e test also shows the unverified built catalog reaching `READY_FOR_L6` and `clinic_unlock_allowed=True` in `ivn.catalog`/L6 Group A, because `ivn/catalog.py` (unchanged, existing behavior) does not read `provenance.human_verified`.
- **Why only P2:** The importer never flips the flag (the R-CAT1-12 requirement holds). `ReviewGraph == approved` stays the final clinical gate.
- **Risk:** The report and the L6 status can mislead an operator into treating a catalog that no human has verified as cleared.
- **Fix:** Emit `clinic_unlock_allowed = overall_valid and strict_provenance_passed`, or add an explicit `human_verified` field to the report. Open a follow-up WP so `validate_commercial_catalog_bundle`/L6 Group A downgrade catalogs that have a `provenance` block with `human_verified != true`. That WP is out of scope here.

### P3-1: The SYNTHETIC regex does not cover cross-script homoglyphs
`ЅYNTHETIC-REVIEWER-1` (Cyrillic U+0405) is not caught by `_is_synthetic_reviewer`. The exact-match `config/reviewers.json` allowlist still rejects it, so it cannot be exploited today. Defense-in-depth option: require `verified_by.isascii()`, or apply a confusables skeleton.

### P3-2: The URL host-path heuristic rejects legitimate vendor URLs
`https://vendor.example/tmp/ifu.pdf` (and any path starting with `/var/`, `/opt/`, `/etc/`, `/Users/` and similar) is rejected with `PROVENANCE_URL_NOT_HTTPS`, and the message is misleading. Fails closed. Consider applying `_HOST_PATH_RE` to the URL only before `https://` parsing, or only to non-URL fields.

### P3-3: Path parameters and NBSP are allowed through
- `https://vendor.example/a.pdf;jsessionid=abc` passes. A `;` path parameter can carry session tokens, so consider rejecting `;`.
- A numeric cell with a trailing NBSP (`4.0 `) is accepted after `strip()`. It is harmless, but it is inconsistent with the "hidden Unicode" stance on text cells.

### P3-4: Duplicate refs are compared case-sensitively
`ACME-IMP-4010` and `acme-imp-4010` are not reported as `CSV_DUPLICATE_REF`. In my probe the build was still rejected, but for another reason (`MISSING_DRILL_PROTOCOL_COVERAGE`). Consider a `casefold()`/NFKC uniqueness key.

---

## 5. Conclusion
All of the Step 2 requirements (§B.5–B.6, R-CAT1-8..12) are implemented and hold under adversarial probing:
- SYNTHETIC and AI reviewers are rejected, and `BAC-SI-TAI-MAY` is allowed.
- The HTTPS-only validator works and the PHI scan has no carve-out.
- CSV formula injection and strict-decimal rules are enforced.
- Symlinks are rejected, and the PDF magic, SHA-256 and size checks work.
- `build` always outputs `human_verified=false`.
- The report contains no PDF basename, host path or PHI.

Scope hygiene is clean: 7 new files, no GUI imports, Python 3.9 compatible, no bare `except`/`pass`, and no fabricated specs. 74/74 tests pass in `.venv`.

**VERDICT: PASS (P0 0 · P1 0 · P2 2 · P3 4).** I recommend fixing P2-1 before real vendor onboarding, because it hides the diagnostic for the most common transcription mistake. P2-2 should go to a follow-up WP on the downstream catalog gate.

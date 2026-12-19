VERDICT: PASS
Audited Commit SHA: d6b9baff (base `main @ cd031e90`)
Finding Counts: P0: 0 | P1: 0 | P2: 1 | P3: 5
Verification tier: synthetic `%PDF-1.4` fixtures + independent probes, run under both the `.venv` Python (arm64) and Rosetta `PythonSlicer 3.9.10`. I did not use a real vendor PDF. Windows was checked statically only and was not run. This is not a clinical acceptance. `real_lower`/`real_upper` do not apply because the change touches catalog tooling and no geometry.

# S3-CAT-4 · Independent Step 5 audit (Opus 5.5 High)

**PASS to merge.** The change stays inside its four files. The importer change keeps provenance failing closed: explicit invalid values survive into validation, it never sets `human_verified`, and `verify` never synthesizes anything. The extractor uses no shell, decompresses with a size cap, rejects symlinks and junctions, and keeps host paths out of the JSON it writes.

There is one P2. A malformed ToUnicode CMap makes the pure-Python backend crash with an uncaught `OverflowError` and a traceback. The run still fails closed (rc=1, no JSON written). However, the run bypasses the sanitized `FAIL [CODE]` contract and prints the script's host path to stderr. Fix it before the first real vendor-PDF onboarding run.

## 1. Scope and diff hygiene

- `git diff cd031e90..HEAD --name-only` lists only `.gitignore`, `scripts/extract_pdf_text_pages.py`, `scripts/import_vendor_catalog.py` and `tests/test_s3_cat_4_pdf_extract_and_gitignore.py`.
- No file under `ivn/*` or `tests/contracts/*` changed. No PDF and nothing under `config/catalogs/*` was added. A grep of the diff for `/Users/`, `/home/` and `C:\` found nothing. No vendor dimensions appear.
- `.gitignore`: `git check-ignore` confirms that `config/catalogs/pdfs/a.pdf`, `config/catalogs/staging/x.csv`, `config/catalogs/foo.local.json` and `outputs/catalog_onboarding/r.json` are ignored. Committed catalogs such as `config/catalogs/real_catalog.json` (not `.local`) are still tracked, as intended.

## 2. `scripts/import_vendor_catalog.py` · `_derive_pdf_page_refs`

I read every line (`:1917-1947` and the call site at `:2021-2026`). I also ran a direct probe of `_assemble_catalog_from_inputs`:

| Input `provenance.pdf_page_refs` | Emitted | `human_verified` | Caller `meta_raw` mutated |
|---|---|---|---|
| omitted, items pages `[5,3,True,"2",0]`, sleeve 7, steps `[12,-1]` | `{"implants":3,"sleeves":7,"drill_protocol":12}` | false | no |
| `{}` | `{}` (validator rejects it as `INVALID_PROVENANCE_PAGE_REFS`) | false | no |
| `None` | `None` (rejected) | false | no |
| `{"implants":0}` / `{"implants":"3"}` / `{"implants":True}` | unchanged (rejected) | false | no |
| omitted, only invalid pages | key stays absent (rejected) | false | no |
| `human_verified: true` | `PROVENANCE_BUILD_REQUIRES_UNVERIFIED` is still raised | true (rejected) | no |

- The guard is `"pdf_page_refs" not in prov`, so the function only fills a key that is missing. Page values must have `type(...) is int` and be `>= 1`, which excludes bool. The code works on `prov = dict(prov_in)`, so the caller's metadata is never mutated.
- Only `cmd_build` (`:2185`) calls `_assemble_catalog_from_inputs`. `cmd_verify` validates the catalog JSON as stored and synthesizes nothing. The PHI, F06, `Fraction` stack-up, `verified_by` allowlist and strict-provenance gates are unchanged.
- **Pre-existing failures:** extracting `cd031e90` into a clean directory gives `tests/test_import_vendor_catalog.py` → **22 failed, 52 passed**. On HEAD it is 74/74. The failures came from the S3-CAT-1 (`07383077`) `INVALID_PROVENANCE_PAGE_REFS` requirement, which the build path never satisfied when the metadata omitted the key.

## 3. `scripts/extract_pdf_text_pages.py`: security and fail-closed review

I read every line. The following hold:

- **Symlinks and junctions:** every raw path component (including `link/..`) and every ancestor of the cwd is checked with `lstat`, plus `S_ISLNK`, `os.path.isjunction`, `st_reparse_tag` and `FILE_ATTRIBUTE_REPARSE_POINT`. An `lstat` error other than file-not-found counts as a link, so it fails closed. Only the macOS `/var`, `/tmp` and `/etc` root links are allowed, and only after `readlink` confirms the expected target. The open itself uses `O_NOFOLLOW` and checks `fstat` for `S_ISREG`. The output path is checked before and after `mkdir`. Writes are atomic through a temp file and `atomic_replace_with_retry`. The tool refuses to write over its own input.
- **Magic and empty files:** 0 bytes gives `PDF_EMPTY_FILE`, and a missing `%PDF-` header gives `PDF_INVALID_MAGIC`. Both are tested.
- **Subprocess:** `swift` and `pdftotext` run with list argv, `shell=False`, `timeout=120` and `check=False`, so there is no command injection. The Swift script is a constant and the PDF path reaches it only as `CommandLine.arguments[1]`. Probe: `swift -e` runs on this host and returns `PDFKIT_OPEN_FAILED` (rc=3) on a synthetic PDF with no xref table, which correctly falls back to the next backend.
- **No host path in the JSON:** the payload holds only the schema, backend, SHA-256, size, counts and page text. A `_HOST_PATH_RE` guard checks the metadata fields again before the payload is returned. Error codes are sanitized, and backend failures report only the exception type name.
- **Bombs and recursion:** the probe confirms that `_decompress_limited` blocks a 40 MiB zero bomb at the 32 MiB cap. The page-tree walk is limited to depth 64 and tracks visited nodes. The string readers are iterative and stay within bounds. Python 3.9 AST: the test parses the file with `feature_version=(3,9)` and finds no bare `except` and no network imports. The file also imports and runs under PythonSlicer 3.9.10.

## 4. Findings

### P2-01 · An uncaught `OverflowError` in the ToUnicode bfrange parser breaks the sanitized fail-closed contract
`scripts/extract_pdf_text_pages.py:557-558,567` (and the backend loop's `except` tuple at `:946`)

`(lo_val+offset).to_bytes(width)` and `(dst_start+offset).to_bytes(dst_width)` raise `OverflowError` when a range crosses its byte width. Two examples are `<FF> <0100> <0041>` and `<00> <01> <FFFF>`. `OverflowError` is an `ArithmeticError`, and the backend loop does not catch that class.

Probe: I built a synthetic 6-object PDF with that CMap. With `--backend pure`, and with `--backend auto` on this host (no pypdf, no pdftotext, PDFKit rejects the file), the run printed a raw traceback (rc=1). stderr contained the absolute host path of the script. No `FAIL [CODE]` line was printed. No JSON was written, so the run still failed closed.

The same class of bug exists at `:429`: `data.get` raises `AttributeError` if the Swift backend returns a non-object JSON value. That is unlikely, because the script is a constant. **Fix:** skip any bfrange entry whose `lo + offset` or `dst + offset` overflows its width, and add `ArithmeticError` and `AttributeError` to the `except` tuple at `:946`. Add a regression fixture.

### P3-01 · Argv-option ambiguity for PDF paths that start with `-`
`:417,445`. `--pdf=-x.pdf` is passed to `pdftotext`/`swift` as a bare `-x.pdf`, which the tool may parse as an option. This is not a shell injection, and the user controls the path locally. Pass `os.path.abspath(pdf_path)` instead.

### P3-02 · The hash is taken on one read and extraction does a second open (TOCTOU)
`:396,417,445`. `pdf_sha256` comes from the bytes read in `audit_and_read_pdf`. The pypdf, PDFKit and pdftotext backends then open the path again, only the final component is protected by `O_NOFOLLOW`, and ancestors are not checked again. If the file is replaced in between, the hash and the extracted text would describe different files. Fix this by feeding the verified bytes to every backend: pass `io.BytesIO(pdf_bytes)` to pypdf, and write a private 0600 temp copy for the CLIs.

### P3-03 · Repeated ToUnicode decompression costs CPU
`:603`. Each ToUnicode stream is decompressed again for every page and is not cached. A crafted file with many pages that all point at one 32 MiB-capped stream multiplies CPU time, while memory stays bounded. Cache the decoded CMaps by object number.

### P3-04 · Test coverage gaps
Only the pure backend is exercised. The following have no tests: the pdftotext and PDFKit subprocess paths and their fallback, the decompression cap, malformed CMaps (P2-01), and the importer cases where explicit invalid `pdf_page_refs` must be kept. I probed those importer cases independently (§2) and they behave correctly. One test is skipped under Rosetta PythonSlicer: the `git check-ignore` subprocess fails there with a libxcrun error, but it passes under the `.venv` Python.

### P3-05 · Derived `pdf_page_refs` cannot be told apart from human-declared ones
`:2023-2026`. The synthesized refs are the minimum CSV page for each section. The output has no marker showing they were derived, so a reviewer signing `human_verified` cannot tell them from refs a person declared. Consider an advisory `provenance.pdf_page_refs_source = "derived_from_csv_min_page"` if the schema allows it, or a note in the build report. This does not loosen any gate, because human sign-off is still required.

## 5. Commands run

| Check | Result |
|---|---|
| `.venv/bin/python -X utf8 -m pytest -o addopts="" tests/test_s3_cat_4_pdf_extract_and_gitignore.py tests/test_import_vendor_catalog.py tests/test_s3_cat_3_multi_catalog_t24.py -q` | **111 passed** |
| Rosetta `PythonSlicer` (3.9.10), `PYTHONUTF8=1`, cached `PYTHONPATH`: cat_4 + importer tests | **79 passed, 1 skipped** (libxcrun Rosetta skip, see P3-04) |
| Base `cd031e90`, `tests/test_import_vendor_catalog.py` | 22 failed, 52 passed (the failures were already on `main`) |
| `scripts/check_windows_readiness.py --strict` | 372 files, 0 findings |
| `scripts/check_portability.py` | 0 violations |
| `scripts/check_wp_gate.py --wp S3-CAT-4` | OK |
| Independent probes (`/tmp/s3cat4_probe`, outside the repo, `python -I`) | bomb blocked; P2-01 reproduced; importer table in §2 |

I did not modify any product code and made no commit.

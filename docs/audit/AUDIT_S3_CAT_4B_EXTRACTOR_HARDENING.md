# AUDIT S3-CAT-4B — PDF extractor hardening (closing Opus #122 findings)

- Auditor: Opus 5.5 (independent Step 5, separate session; did not write the code), 2026-12-20
- Target: `AUDIT-S3-CAT-4B @ 79c8c808`, base `main @ 4cb87b32`
- **VERDICT: PASS** — **P0 0 / P1 0 / P2 0 / P3 3** (all P3s are non-blocking; 2 were already in the base code)

## 1. Scope
`git diff 4cb87b32..HEAD --name-only` returns exactly 3 files:
`scripts/extract_pdf_text_pages.py`, `tests/test_s3_cat_4_pdf_extract_and_gitignore.py`, `tests/test_s3_cat_3_multi_catalog_t24.py`.
There are **0** edits to `ivn/*`, `slicer/*`, `tests/contracts/*`, `.gitignore`, or `scripts/import_vendor_catalog.py`. All 3 files are in scope.

## 2. Independent probes (my own probe script in `/tmp`, loading both base `4cb87b32` and HEAD)
| Probe | Base 4cb87b32 | HEAD 79c8c808 | Expected (analytic) |
|---|---|---|---|
| `bfrange <00> <01> <FFFF>` (dst overflow) | `OverflowError` | `{00: U+FFFF}` | 1 entry, stops before 0x10000 ✔ |
| `bfrange <FF> <0100> <0041>` (src overflow) | `OverflowError` | `{FF: "A"}` | 1 entry, stops at 0x100 ✔ |
| `bfrange <FF> <0100> [<0041> <0042>]` (array form) | `OverflowError` | `{FF: "A"}` | ✔ |
| Bomb: zero FlateDecode stream of 32 MiB+1, CLI `--backend pure` | — | rc=1, `FAIL [PDF_DECOMPRESSION_LIMIT] PDF stream exceeds safe decompression limit.` | no traceback, no `/Users/` ✔ |
| Boundary: stream of exactly 32 MiB, `--backend pure` | — | rc=0 `OK [PDF_EXTRACT] backend=pure-python-zlib` | limit inclusive ✔ |
| CMap cache: 2 pages share ToUnicode `8 0 R` | texts `["A","AA"]` | texts `["A","AA"]`, CMap decoded **1×** | output identical to uncached ✔ |
| `_write_verified_temp_pdf` | — | file `0o600`, dir `0o700`, name `input.pdf`, bytes identical; 0 leftover files after a normal exit, after an exception inside the block, and after both backends ran | ✔ |
| TOCTOU: file swapped to `b"garbage"` after hashing | — | `pure` → `["A","AA"]`; real `pdfkit` (`/usr/bin/swift`) → 2 pages, so it read the verified bytes, not the swapped file | ✔ |
| Host-path leak on stdout/stderr (4 CLI runs) | — | none | ✔ |

Code review notes:
- `PdfExtractError` (a subclass of `ValueError`) is re-raised before the generic `except` clause, so it is not caught as `ValueError`.
- `failures` records only `type(exc).__name__`, so it never leaks a temp path.
- `--` is placed before the input in `pdftotext`; poppler/xpdf `parseArgs` both honour `--`. The temp name is always `input.pdf` with an absolute path, so the leading-dash case can no longer occur.
- The Swift JSON non-dict guard is correct.
- `test_s3_cat_3`: `IVN_REAL_UNLOCK_FILE` → `tmp_path`, which matches the reader at `ivn/real_setup.py:120`. No assertion was weakened.

## 3. Test runs and gates
- `.venv` Python 3.14.6, `import ivn` → this worktree. `pytest -o addopts="" -q` on 3 files (`test_s3_cat_4_*`, `test_import_vendor_catalog`, `test_s3_cat_3_*`): **122 passed, 0 skipped, 21.2 s**. The gitignore `check-ignore` test actually ran here; the DONE mail had reported it as skipped.
- Rosetta `PythonSlicer 3.9.10 x86_64` (`~/Applications/Slicer.app`, `PYTHONPATH=$PWD:$PY_CACHED`, UTF-8): `test_s3_cat_4_pdf_extract_and_gitignore.py` **16 passed, 1 skipped**. The skip is the existing `git check-ignore` test: an x86_64 subprocess cannot load arm64 `libxcrun`. It was skipped before this change and ran under `.venv`.
- `check_windows_readiness.py --strict`: 372 files, 0 findings. `check_portability.py`: 0 violations. `check_wp_gate.py --wp S3-CAT-4B`: **OK**.
- Verification level: synthetic `%PDF-1.4` fixtures plus mocks plus real Swift PDFKit on the macOS host. No real vendor PDF was used, and Windows was checked statically only. `real_lower`/`real_upper` do not apply to catalog tooling.

## 4. Findings (non-blocking)
- **P3-01 (already in base; same family as P2-01): wide source code in `bfrange` amplifies memory roughly 1000×.** `width = len(lo_hex)//2` has no upper bound, so up to 4097 keys of `width` bytes are created per range. Measured: a 200 KB CMap stream produced 205 MB of keys (maxrss ≈ 298 MB). A ToUnicode stream near the 32 MiB cap can drive the process out of memory. Suggested fix: cap `width` and `dst_width` at ≤4 bytes (PDF CMap codes are 1–4 bytes) and skip the range otherwise.
- **P3-02 (scope/consistency, already in base): the 32 MiB decompression cap is enforced only in the `pure` backend.** With `--backend auto`, the same 32 MiB+1 bomb returns `OK backend=pdfkit-swift`, because PDFKit, pypdf and pdftotext apply their own limits. This is not a regression, but the claim "fails closed on a bomb" holds only for `--backend pure`. Document this in the help text or the DONE mail.
- **P3-03 (nit): `_TOUNICODE_REF_RE` now captures the generation (group 2) but never uses it.** The cache key is the stored object's `gen_num` rather than the generation in the reference. Results are unaffected because `objs` is keyed by object number and is immutable for each document. Either use group 2 or drop the capture.
- Process note (not counted): `outputs/agent_mailbox/to_claude/S3-CAT-4B_DONE.md` is still untracked, and the mail says "uncommitted" even though the code is already committed at `79c8c808`.

## 5. Conclusion
All of Opus #122's P2-01 and P3-01..P3-04 findings are closed and confirmed with independent probes against both the base and HEAD code. Scope is clean, the tests and gates pass, and no product code outside the 3 files changed. **PASS**. The P3 items above can go into a later hardening WP.

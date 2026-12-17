VERDICT: FAIL
Audited Commit SHA: dab5381d
P0: 0 | P1: 1 | P2: 2 | P3: 0

**Hold merge.** Commit `dab5381d` closes 8 of 9 `AUDIT_V2144` P1 findings and the P2 finding (80/80 pytest passing on both runtimes), but **P1-3 remains open** due to an overfit local F06 label check that still lets sibling lowercase HU labels and DICOM tag pairs echo into strict JSON with `phi_free=True`. Two P2 hardening gaps also remain.

## Open Findings

1. **P1 — Overfit local F06/DICOM guard allows sibling lowercase HU labels and DICOM tags into strict JSON (`phi_free=True`).**
   - Locations: `ivn/papilla_platform_qc.py:167-185`, `slicer/ImplantVN/ImplantVNLib/logic/papilla_platform_step.py:38,127-140`.
   - Root cause: `_has_local_f06_label` hardcodes only `"sitehu"` and `"d1bone"`..`"d5bone"` instead of guarding generic glued `<prefix>hu` density markers and DICOM tag pairs.
   - Repro (verified on both Python 3.14.6 and headless PythonSlicer 3.9.10):
     - `papilla_platform_diagnostics(q, case_tag=tok)` and `evaluate_papilla_platform_qc(..., case_id=tok)` pass and echo `tok` with `phi_free=True` for `jawhu_850`, `jawhu`, `jawhu=850`, `cresthu_850`, `ridgehu_850`, `archhu_850`, `toothhu_850`, `maxillahu_850`, `mandiblehu_850`, `0x0002|0x0003`, `0x3006,0x0024`, `(0002,0003)`, `(3006,0024)`, `0002,0003`, and `3006,0024`.
     - `PlatformFixtureSpec(tok, ...)` and `AdjacentToothRefSpec(tok, ...)` also accept `jawhu_850`, `0x0002|0x0003`, and `0x3006,0x0024`.
   - Note: `sitehu`, `sitehu_850`, `sitehu=850`, `x.a.m_850`, `R46Xam850`, `0x0010|0x0020`, and `d1bone`..`d5bone` are rejected with zero echo; clean Vietnamese controls (`Răng-46`, `Vị-trí-11`, `Hàm-dưới-ca-01`, `Ca-cấy-ghép-36`, `BS-Ái-01`) pass.
   - Required fix: Generalize the HU and DICOM tag rejection (without breaking clean Vietnamese clinical identifiers) at all identifier boundaries (`case_tag`, `case_id`, `site_id`, `tooth_id`, `pair_contacts_lps` keys) with zero-echo errors.

2. **P2 — `#134` `ReviewGraph` non-container nonce and internal container consistency are unverified.**
   - Location: `slicer/ImplantVN/ImplantVNLib/logic/papilla_platform_step.py:273-290`.
   - Detail: MRO/namespace pinning, exact 8-field raw `__dict__` checks, `{"_owner"}` plain-`str` check, Python 3.9.10 `object.__getattribute__(logs, "__dict__")` compatibility, and zero-callback descriptor rejection all pass. However, `_inspect_review_graph_readonly` still accepts non-hex/whitespace `_graph_nonce` (`"z"*32`, `" "*32`), desynced `_events` vs `_log_entries` (`g._events.clear()`), corrupted non-dict elements in `_log_entries` (`list.append(g._log_entries, 123)`), and non-`str`/malformed entries inside `_artifact_specs`, `_version_bump_ns`, and `_retired_decision_seals`.
   - Recommended fix: Enforce 32-char lowercase hex `_graph_nonce`, `list.__len__(logs) == list.__len__(events)` using built-in `list.__len__`/`list.__iter__`, plain-`dict` elements in `_log_entries`/`_events`, and plain-`str` key/element checks across remaining containers without invoking untrusted callbacks.

3. **P2 — Provenance verifier resolves mutable `hmac`/`os` module attributes at call time.**
   - Location: `ivn/papilla_platform_qc.py:686-704`.
   - Detail: Process-local HMAC-SHA256 closes coordinated edits (`dataclasses.replace`, `object.__new__` forgery, and patched `PapillaPlatformQC.validate`/`_verify_provenance`), but `_verify_provenance` calls `hmac.new`, `hmac.compare_digest`, and `os.getpid` via module globals; patching `hmac.compare_digest` alongside `PapillaPlatformQC.validate` lets forged reports pass `papilla_platform_diagnostics`.
   - Recommended fix: Capture private import-time bindings (`_HMAC_NEW`, `_HMAC_COMPARE_DIGEST`, `_SHA256`, `_OS_GETPID`, `_PROVENANCE_PAYLOAD`) consistent with the module's monkeypatch-proof contract.

## Closure Summary of `AUDIT_V2144` Findings

| Prior Finding | Status | Verification Evidence (Both Runtimes) |
|---|---|---|
| P1-1 `#134` ReviewGraph compat & shape | Closed (P2 residual) | Valid empty/populated `ReviewGraph` PASS; legacy list, foreign log, extra/missing fields, `EvilStr` keys rejected; P2 open on non-hex nonce & internal container checks. |
| P1-2 Read-only inspection callbacks | Closed | Patched `ReviewGraph.log`, `_AuditLogList._owner`/`__iter__`/`__len__`, and `EvilStr` keys rejected with 0 callbacks and 0 mutations. |
| P1-3 F06/PHI/DICOM strict JSON | **Open (P1)** | `sitehu` closed, but `jawhu_850`, sibling `*hu` labels, and `0x0002\|0x0003` / `0x3006,0x0024` still pass with `phi_free=True`. |
| P1-4 Incomplete 360° rim coverage | Closed | 120° gap (`xmin=-1.0`) and rotated sliver (`xmin=-1.99`) return `UNKNOWN` (`NO_CRESTAL_BONE_OVERLAP`, `has_crestal_bone_overlap=False`). |
| P1-5 SE(3) coplanar buccal wall | Closed | `0/32` flips across seeds 0–15 at 1000 & 5000 mm; max drift `4.19e-13 mm` (bone-level) and `2.26e-13 mm` (tissue-level). |
| P1-6 Missing wall at `wall=0` | Closed | `run(bottom=-0.5, wall=0.)` yields `buccal_collar_wall_mm=None`, `BUCCAL_COLLAR_WALL_UNAVAILABLE`, `UNKNOWN`. |
| P1-7 Inter-implant papilla height | Closed | Missing contact -> `UNKNOWN`; 5 mm -> `PASS`; 6 mm -> `FAIL`; out-of-mesh/inverted -> `UNKNOWN`; spacing violation + missing contact -> `FAIL`. |
| P1-8 Absent/unsupported/inverted tooth contact | Closed | `None`, `(0,16,4)`, `(0,4,-6)`, and below-CEJ contacts all return `UNKNOWN`; 5.0 mm `PASS`; `5.0+1e-5 mm` `FAIL`. |
| P1-9 Coordinated edit provenance | Closed (P2 residual) | `replace()`, `object.__new__` forgery, and patched `.validate()`/`_verify_provenance` rejected; P2 open on dynamic `hmac.compare_digest` lookup. |
| P2-1 Impossible topology counts | Closed | `n_bone_vertices=3, n_bone_faces=1` with `topo_ok=True` rejected in both validators even with `.validate()` patched. |

## Verification Record

- Worktree: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2144` (HEAD `89f890c5`, audited R2 commit `dab5381d`, 4 files changed vs `main...dab5381d`, `0` edits in `tests/contracts/`).
- Runtime env: `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` -> `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`; both runtimes resolved `ivn.__file__` inside `AUDIT-V2144`.
- `.venv` Python 3.14.6: `pytest -q -n 1 --tb=short -p no:cacheprovider tests/test_v2_144_papilla_and_crestal_platform_qc.py` -> **80 passed in 13.89s** (0 skips).
- Headless `PythonSlicer` 3.9.10 (cached uv archive packages on `PYTHONPATH`, zero installs; `xdist` absent from cache so serial `-q`): **80 passed in 29.22s** (0 skips).
- Static & WP gates: Python 3.9 AST parse OK on all 3 changed `.py` files; `check_portability.py ivn slicer scripts` (0 violations); `check_windows_readiness.py ivn slicer scripts` (318 files, 0 findings); `check_wp_gate.py --wp V2-144 --base main` (OK); `git diff --check` clean.
- **Verification tier**: Synthetic analytical probes and local macOS headless demo IOS smoke only — no Slicer GUI, Windows workstation, segmented CBCT bone, or clinical validation.

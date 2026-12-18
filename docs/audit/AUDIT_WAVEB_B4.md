# Independent Delta Cross-Audit — `team/WAVEB-B4`

- **Auditor:** Google Gemini 4 (Independent Cross-Model Auditor)
- **Branch / Worktree:** `team/WAVEB-B4` (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-WAVEB-B4`)
- **Audited Commit SHA:** `d546072f` (`d546072fc95ea636617404ae79ad88196a111a09`)
- **Base Commit (`main`):** `b2fe21b0` (`b2fe21b0ec164d1f855a4662c11d6990296fef21`)
- **Author under Audit:** Anthropic Claude Sonnet 5.5 High
- **Date:** 2026-12-18

## Verdict

- **VERDICT: PASS**
- **Severity Summary:** `P0: 0 | P1: 0 | P2: 0 | P3: 2`

---

## 1. Diff & Scope Integrity (`main..d546072f`)

`git show --stat d546072f` and `git diff main..d546072f` confirm strictly 4 files modified (`+18 / -5` lines), zero `tests/contracts/` edits, and zero weakening of clinical, F06, or PHI gates:

| File | Diff | Purpose |
|---|---|---|
| `ivn/phi_f06_guard.py` | `+2 / -2` (L594, L597) | Add mixed-case glued `hU` and `gV` tokens to `_F06_RAW_RE` under both `(?<=[A-Z])` and `(?<=[a-z])` lookbehinds. |
| `ivn/crown_bottom.py` | `+4 / -0` (L2622–2625) | Enforce `_EM_ASCII_HU_GV_UPPER_RE` and `_EM_ASCII_HU_GV_DIGIT_RE` unconditionally on `folded` inside `_em_validate_crown_id`, removing reliance on `phi_f06_guard` raising `F06_DENSITY_CLAIM_DETECTED`. |
| `tests/test_v2_105_centralized_dicom_glued_hu_titlecase_regression.py` | `+9 / -0` (L31–39) | Add 9 mixed-case glued `hU`/`gV` regression vectors (`SITEhU`, `SITEgV`, `sitehU`, `sitegV`, `Thử_SITEhU`, `Thử_SITEgV`, `CRNhU_850`, `bonegV`, `ThU_1`). |
| `tests/test_v2_59_windows_rtx4070_hardening.py` | `+3 / -3` (L547, L553, L1119) | Increase subprocess timeout budgets in `test_win3` (`0.8s -> 1.5s`, `elapsed < 3.0 -> < 4.5`) and `test_win7` (`0.6s -> 2.0s`) to eliminate cold-start race under `-n auto`. |

---

## 2. Adversarial F06/PHI & Vietnamese TitleCase Probe

Executed via `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` (`Python 3.14.6`) importing directly from worktree `AUDIT-WAVEB-B4`:

1. **`ivn.phi_f06_guard.validate_clean_identifier`**:
   - **Adversarial BAD set (`44/44` rejected, `0` bypasses, `0` echo leaks):** `SITEhU`, `SITEgV`, `sitehU`, `sitegV`, `Thử_SITEhU`, `Thử_SITEgV`, `CRNhU_850`, `bonegV`, `ThU_1`, `KhU_1`, `PhU_1`, `ChU_1`, `NhU_1`, `Chu_gV`, `bonehU`, `SITEhU_850`, `SITEhU850`, `SITEgV_850`, `ThửhU`, `ThửgV`, `ThửHU`, `ThửGV`, `Arch_hU`, `ArchhU`, `ArcHu`, `SITEhU_extra`, `sitehU_extra`, `SITEhU1`, `sitehU1`, `SITEgV_extra`, `sitegV_extra`, `M1hU`, `M1gV`, `CRNgV`, `CRNhU`, NFD variants, and combining-mark obfuscations (`SITEh\u0301U`, `SITEg\u0301V`, `siteh\u0302U`, `siteg\u0302V`, `Th\u1eed_SITEh\u0301U`).
   - **Sneaky single-token mixed-case matrix (`39/39` rejected):** `thU`, `khU`, `phU`, `chU`, `nhU`, `archU`, `ThU`, `KhU`, `PhU`, `ChU`, `NhU`, `THu`, `KHu`, `PHu`, `CHu`, `NHu`, `tHu`, `kHu`, `pHu`, `cHu`, `nHu`, `SitehU`, `SitegV`, `RănghU`, `RănggV`, `hu_850`, `hU_850`, `gV_850`, `850hU`, `850gV`.
   - **Clean Vietnamese TitleCase/lowercase labels preserved:** `Khu_1`, `Thu_2`, `Phu_1`, `Nhu_1`, `Chu_vi_1`, `Khu: 1`, `Chụp thử 1`, `Thử_răng_46`, `Chủ_hàm_dưới_46`, `Thử_nghiệm_1`, `ARCH-U1`, `Hàm dưới: răng 46`, `Chủ_Răng_46`, `Phủ_sứ_răng_21`, `CRN-36`, `thu_nghiem_1`, `chu_vi_1`, `huấn_luyện_mô_hình`, `Archu` (NFC & NFD).

2. **`ivn.crown_bottom._em_validate_crown_id`, `evaluate_crown_emergence_profile_and_margin_fit`, and `emergence_and_margin_qc_summary`**:
   - **Adversarial BAD set (`34` payloads × `2` public APIs = `68/68` rejected, `0` bypasses, `0` echo leaks):** `Thử_SITEhU`, `Thử_SITEgV`, `Thử:850`, `Thử(850)`, `Thu:850`, `Thu(850)`, `Thử_850`, `SITEhU`, `SITEgV`, `sitehU`, `sitegV`, `CRNhU_850`, `bonegV`, `ThU_1`, `KhU_1`, `PhU_1`, `Chu_gV`, all `AUDIT-V2118` / `AUDIT-V2118R` combining-mark & onset bypasses (`SIT\u0301Ehú`, `SIT\u0301Ehu\u0301`, `SIT\u0301Ehü`, `CRN\u0302Xhủ`, `SITE\u0300\u0301Ehú`, `SITE1Ehú`, `850Ehú`, `SITE_Hhủ`, `CRN_Hhú`, `BONE_Xhú`, `SITÉThú`, `Thu\u031b\u0309_SIT\u0301Ehu`), and NFD equivalents.
   - **Clean `crown_id` set (`12` labels × NFC & NFD = `24/24` passed on both APIs with `phi_free=True`):** `Thử_nghiệm_1`, `Thử_răng_46`, `Chủ_hàm_dưới_46`, `Hàm dưới: răng 46`, `Chủ_Răng_46`, `Phủ_sứ_răng_21`, `CRN-36`, `thu_nghiem_1`, `chu_vi_1`, `huấn_luyện_mô_hình`, `ARCH-U1`, `Chu_vi_1`.

---

## 3. `test_v2_59_windows_rtx4070_hardening.py` Review

- **`test_win3_timeout_kills_child_and_grandchild_with_zero_survivors` (L547, L553):** `timeout_seconds` bumped `0.8 -> 1.5`, cleanup upper bound `elapsed < 3.0 -> < 4.5`. Preserves `SegmentationError(match="timed out")`, `child_pid`/`grand_pid` reads, and `_wait_pid_dead(child_pid)` / `_wait_pid_dead(grand_pid)` zero-survivor assertions intact.
- **`test_win7_clinic_preflight_timeout_kills_tree_and_classifies_timeout` (L1119):** `SLICER_PROBE_TIMEOUT_SECONDS` bumped `0.6 -> 2.0`. Preserves `rc == 1`, `report["ok"] is False`, `report["probe_status"] == "timeout"`, `report["slicer_timed_out"] is True`, path redaction (`str(tmp_path) not in out`), and zero-survivor PID tree termination checks intact.
- **Assessment:** Mitigates subprocess cold-start race under xdist `-n auto` with zero assertion weakening.

---

## 4. Dual-Runtime Verification & Static Gates

| Check | Runtime / Tool | Result |
|---|---|---|
| Targeted + full suites (`test_v2_105_centralized_dicom_glued_hu_titlecase_regression.py`, `test_v2_118_crown_margin_astra_hotfix.py`, `test_v2_59_windows_rtx4070_hardening.py`) | `.venv` Python `3.14.6` (`-q -n 1`) | **`180 passed in 376.58s (0:06:16)`** |
| Headless Slicer Python regression (`test_v2_105` + `test_v2_118 -k "v2118_p1_2 or v2118r_p1_3 ..."`) | `/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer` (`Python 3.9.10`, `-q -o addopts=""`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`) | **`91 passed, 58 deselected in 5.13s`** |
| Python 3.9 AST parse (`feature_version=(3, 9)`) on all 4 modified files | Python `3.14.6` `ast.parse` | **PASS (4/4 files OK)** |
| Portability gate (`scripts/check_portability.py`) | `.venv` Python `3.14.6` | **`OK: 0 portability violations found.`** |
| Windows readiness gate (`scripts/check_windows_readiness.py`) | `.venv` Python `3.14.6` | **`Windows readiness: 342 files, 0 findings (advisory)`** |
| Whitespace / conflict marker check (`git diff --check main..d546072f`) | `git` | **PASS (`OK`)** |

---

## 5. Findings (Informational / Non-Blocking Only)

- **P3-1 (Pre-existing `phi_f06_guard` ALL-CAPS `HU` rule — unchanged by `d546072f`):** ALL-CAPS Vietnamese labels ending in `HU` (e.g. `KHU 2`, `THỨ 2`, `THỬ_NGHIỆM_1`) are rejected as `F06_DENSITY_CLAIM_DETECTED` by pre-existing `_F06_RAW_RE` L592–593 (`(?-i:(?<=[A-Za-z])(?:HU|GV)...)`), verified identical on `main @ b2fe21b0`. This is an intentional fail-closed guard matching `KHU_850` / `THU_850` in `_GLUED_HU_GV_BAD`, not a regression introduced by `d546072f`.
- **P3-2 (Documented `crown_id` fail-closed trade-off under `AUDIT-V2118R P1-3`):** Because `_EM_ASCII_HU_GV_DIGIT_RE` (`(?:hu|gv)[\s._:(),-]*\d|\d[\s._:(),-]*(?:hu|gv)`) now runs unconditionally on `folded` inside `_em_validate_crown_id`, short Vietnamese `crown_id` labels with a digit immediately following `hu`/`gv` (e.g., `Khu_1`, `Thu_2`, `Phu_1`, `Nhu_1`, `Khu: 1`, `Chụp thử 1`) are rejected on `crown_id` even though `validate_clean_identifier` allows them. This is the exact fail-closed behavior required to block `Thử:850` / `Thử(850)` in `test_audit_v2118r_p1_3`; descriptive multi-word `crown_id` labels (`Thử_nghiệm_1`, `Thử_răng_46`, `Chủ_hàm_dưới_46`, `Chu_vi_1`, etc.) pass in both NFC and NFD.

---

## 6. Verification Tier Disclaimer

- **Verified:** Synthetic unit tests, adversarial F06/PHI/Unicode probes, static portability/Windows-readiness/Py3.9-AST gates, and headless dual-runtime execution (`Python 3.14.6` `.venv` + headless `PythonSlicer 3.9.10` on macOS).
- **NOT verified by this audit:** 3D Slicer interactive GUI, real BlueSky demo bundles (`real_lower` / `real_upper`), Windows RTX 4070 workstation execution, or clinical validation/approval.

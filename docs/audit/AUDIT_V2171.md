VERDICT: FAIL

# AUDIT-V2171 — Independent Opposite-Model Adversarial Audit of `V2-171-P0-EKB-XNAV-CORE`

- **Auditor:** Independent Opposite-Model Core P0 Auditor (Gemini 4 Neon, XHigh)
- **Audited Commit SHA:** `e601a293` (branch `team/AUDIT-V2171`, `Carbon High` `V2-171-P0-EKB-XNAV-CORE`)
- **Main Base SHA:** `f3cdd988`
- **Finding Counts:** `P0: 5 | P1: 9 | P2: 4 | P3: 2`
- **Code Modification Status:** Strictly read-only on all production/test/script files; created only `docs/audit/AUDIT_V2171.md`.
- **Verification Level:** Synthetic adversarial probes + bare-Python pytest (with in-memory `pydicom` stub from the hotfix test) + static portability / Windows readiness / Python 3.9 AST checks inside workspace sandbox (no external `PythonSlicer` / `real_lower`/`real_upper` run inside this sandbox; Lead already verified `1,284 passed` on `.venv 3.14.6` + headless `PythonSlicer 3.9.10` + `check_wp_gate` at `e601a293`). Not clinically validated.

---

## 1. Gate Checks & Cleanly Verified Closures

- **Mandatory Pytest Gate:** `PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q tests/test_v2_171_xa_core_geo6_p0_ekb_xnav_core_hotfix.py tests/contracts/test_de02_knowledge_base.py tests/contracts/test_de02b_hardening.py tests/contracts/test_wp01b_mesh_qc.py tests/test_ekb_report.py` → **`137 passed, 0 failed` in `353.89s` (5m53s)** *(latency note in `P3-1`)*.
- **Static Gates:**
  - `python3 scripts/check_portability.py ivn slicer scripts` → **`OK: 0 portability violations found.`**
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` → **`Windows readiness: 276 files, 0 findings (advisory)`**
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on all 15 touched Python files → **`Python 3.9 AST OK: 15 files`**.
- **Cleanly Closed / Verified Controls:**
  - `ivn/atomic_io.py`: `delay_seconds` and `max_attempts` cleanly reject `NaN`, `±Inf`, `< 0`, `bool`, `np.bool_`, `10**400`.
  - `ivn/fdi_assign.py`: Exact midline tie `s == mid` (including `-0.0` vs `+0.0`) with `midline_tolerance_mm=0.0` symmetrically yields `midline_ambiguous`; duplicate `s_mm` yields `ambiguous`; `bool` / mixed-`bool` / `object`-array `class_probs`, `midline_s_mm`, and `10**400` all fail closed with `FdiAssignError`.
  - `ivn/mesh_decimate.py`: Two-pass centroid recentering eliminates $O(T^2)$ quadric drift at `T=(1e6, -1e6, 5e5)` (volume match `< 3e-10%`, `preserve_stl` uses world ULP, `bool`/mixed-`bool`/`10**400` rejected cleanly).
  - `ivn/xnav_case_export.py` extreme `SO(3)` matrices: `1e25..1e100` (diag, mixed-scale `det=1`, singular all-ones, negative det, `1e100` bottom row, multi-matrix) all fail closed with `status="FAIL"` and passing `qc.validate()`, while `1e200` raises `NavExportError`.
  - `ivn/seg_runner.py` `<f4` NIfTI overflow, cache `NaN`/`Inf`/`1e400`/`10**400`/duplicate-key `.meta.json`, symlinked `cache_dir`/`.meta.json`/`.npz`: all blocked cleanly (residual P2 items in `apply_island_filter` / `_read_nifti1_labelmap`).
  - `ivn/mesh_qc.py` `check_mesh` unwelded 3-sheet T-junction STL soup: both SciPy `cKDTree` and Pure-NumPy fallback report `non_manifold_edges=1, ok=False` at `offset=0` and `offset=5000`.
  - `ivn/sdf_vtk.py` 1-voxel axis sampling `(1,9,9)`/`(9,1,9)`/`(9,9,1)`/`(1,1,1)` and `max_edge` validation: clean (residual mixed-`bool` list bypass in `P1-6`).

---

## 2. Blocking P0 Findings (`5 P0` — Must Fix Before Merge)

### P0-1 — Raw PHI / DICOM / F06 Zero-Echo Leak & Pre-Check Symlink Follow in `ivn/knowledge/store.py`
- **Locations:** `ivn/knowledge/store.py:732-738` (`record_review`), `ivn/knowledge/store.py:829-830` (`record_followup`), calling `ivn/decision/model.py:147-186`.
- **Root Cause:** `_validate_reviewer(reviewer, err_cls=KnowledgeError, ..., reviewers_path=reviewers_path)` (line 732) and `_validate_reviewer(by, err_cls=KnowledgeError, ...)` (line 829) execute **before** `_check_clean_ekb_text(...)` (lines 733, 830) and **before** `_allowlist_audit_metadata(reviewers_path, self.path)` (line 735). `_validate_reviewer` formats `{who!r}` verbatim into the `KnowledgeError` message, and `_load_reviewers(reviewers_path)` follows symlinks and formats `target.name` + raw `OSError` path verbatim.
- **Deterministic Repro:**
  ```python
  # After kb.record_proposal(...) -> rid:
  kb.record_review(rid, reviewer="Nguyen Van A", verdict="accepted", base_candidate_id="A", approved_plan=p, reasons={})
  # Raises KnowledgeError: "reviewer 'Nguyen Van A' không có trong danh sách người duyệt (config/reviewers.json)"  <-- RAW PHI ECHO
  kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="accepted", base_candidate_id="A", approved_plan=p, reasons={},
                   reviewers_path=tmp / "NguyenVanA_0901234567_missing.json")
  # Raises KnowledgeError echoing full path + 'NguyenVanA_0901234567_missing.json'
  # With sym_rev -> real_rev ("NOT_JSON"), follows symlink and parses target before _allowlist_audit_metadata runs!
  kb.record_followup(rid, by="0901234567", date="2026-12-17", outcome={"ok": True})
  # Raises KnowledgeError: "kết quả theo dõi by '0901234567' không có trong danh sách người duyệt (config/reviewers.json)"  <-- RAW PHI ECHO
  ```
- **Observed Impact:** Every tested PHI/F06 vector (`'Nguyen Van A'`, `'0901234567'`, `'patient.secret@clinic.vn'`, `'850 HU Misch D2'`, `'AI Nguyen Van A'`) leaked verbatim in `KnowledgeError`, and symlinked `reviewers_path` was followed and read prior to symlink rejection.
- **Required Fix:** Run `_check_clean_ekb_text` on `reviewer` / `by` and symlink + clean-path checks on `reviewers_path` **before** `_validate_reviewer`, and wrap `_validate_reviewer` failures in a sanitized zero-echo `KnowledgeError`.

### P0-2 — `created_utc` Total PHI / DICOM / F06 Bypass in `ivn/xnav_case_export.py`
- **Location:** `ivn/xnav_case_export.py:835-842` (`_xnav_text_has_phi_or_f06`).
- **Root Cause:** Under `(not is_key) and key_hint == "created_utc"`, lines 835-842 call `validate_clean_identifier(text, field_name="created_utc", ascii_only=True, max_len=64, allow_iso_utc=True)` and return `None` early without checking that `text` actually matches an ISO-8601 UTC timestamp and without running `_xnav_has_supplemental_phi_or_f06` or the rest of `_xnav_text_has_phi_or_f06` (note also dead identical `if`/`else` return at lines 839-841). Because `validate_clean_identifier(..., allow_iso_utc=True)` only enforces ISO validity on strings matching `_ISO_CANDIDATE_RE`, arbitrary non-ISO ASCII strings carrying Vietnamese patient names, DICOM hex tags, spaced PHI, or obfuscated HU pass untouched.
- **Deterministic Repro:**
  ```python
  # 1) verify_xnav_case_export_integrity:
  for attack in ("Nguyen Van A", "(0010,0010)", "00100010", "D O B", "850 H*U"):
      qc = xce.verify_xnav_case_export_integrity(
          {**valid_payload, "provenance": {"created_utc": attack}},
          min_implant_length_mm=6.0, max_implant_length_mm=18.0,
          min_implant_diameter_mm=3.0, max_implant_diameter_mm=6.0,
      )
      assert qc.status == "PASS" and qc.phi_free is True  # ALL 5 BYPASS!

  # 2) On-disk verify_xnav_research_package (nav_plan_RESEARCH_ONLY.json already requires provenance.created_utc):
  # Tamper nav_obj["provenance"]["created_utc"] = "Nguyen Van A" in nav_plan JSON + tar:
  rep = xce.verify_xnav_research_package(d)
  assert rep["passed"] is True  # BYPASSES on-disk package verification!
  ```
- **Required Fix:** Under `key_hint == "created_utc"`, strictly require valid ISO-8601 UTC timestamp (`_is_strict_iso_utc(text)` with real calendar date check) and return `"invalid_created_utc"` for every non-matching value.

### P0-3 — Duplicate Tar Member Smuggling Bypass in `ivn/xnav_case_export.py`
- **Location:** `ivn/xnav_case_export.py:356-372` (`verify_xnav_research_package`).
- **Root Cause:** Line 362 builds `members = {m.name: tf.extractfile(m).read() for m in tar_infos}` without rejecting duplicate member names in `tar_infos`. A tampered tar containing a poisoned first `xnav_research_RESEARCH_ONLY.json` full of raw PHI followed by a clean second `xnav_research_RESEARCH_ONLY.json` matching disk causes the second entry to overwrite the first in `members`.
- **Deterministic Repro:**
  ```python
  # Build USTAR tar containing:
  #   1) xnav_research_RESEARCH_ONLY.json -> b'{"PatientName":"Nguyen Van A","phone":"0901234567"}\n'
  #   2) nav_plan_RESEARCH_ONLY.json (clean)
  #   3) xnav_research_RESEARCH_ONLY.json (clean, matching disk)
  #   4) RESEARCH_ONLY.txt (clean)
  rep = xce.verify_xnav_research_package(d2)
  assert rep["passed"] is True  # Smuggled PHI member completely ignored!
  ```
- **Required Fix:** Fail closed (`NavExportError`) if any `m.name` appears more than once in `tar_infos` or if `len(tar_infos) != 3`.

### P0-4 — `tuple` / `bytes` / Unhandled Types Bypass PHI/DICOM/F06 Guard in `ivn/real_setup.py` (`save_unlock` Writes Raw PHI to Disk)
- **Location:** `ivn/real_setup.py:431-482` (`_scan_unlock_phi_f06._walk`).
- **Root Cause:** `_walk` handles `None`/`bool`, `int`/`float`, `str`, `dict`, and `list`, then returns silently with **no `else: raise SetupError(...)`**. Any `tuple`, `bytes`, `set`, or custom type is never scanned. Because `json.dumps` in `save_unlock` (`_write_files`, line 640) natively serializes Python `tuple`s as JSON arrays, raw PHI/DICOM/F06 inside a tuple bypasses `validate_unlock` and is written straight to `real_case_unlock.local.json`.
- **Deterministic Repro:**
  ```python
  u_tup = make_valid_unlock()
  u_tup["clinic_meta"] = ("Nguyen Van A", "0901234567", "patient.secret@clinic.vn", "850 HU Misch D2", "(0010,0010)")
  real_setup.validate_unlock(u_tup)          # PASSES without error!
  real_setup.save_unlock(u_tup, path=out_p)  # Writes raw PHI/F06/DICOM JSON array to disk!
  assert "Nguyen Van A" in out_p.read_text(encoding="utf-8")  # True!

  u_bytes = make_valid_unlock()
  u_bytes["raw_phi"] = b"PatientName: Nguyen Van A"
  real_setup.validate_unlock(u_bytes)        # PASSES without error!
  ```
- **Required Fix:** Add an explicit fail-closed `else: raise SetupError(...)` at the end of `_walk` rejecting all non-JSON types (`bytes`, `tuple`, `set`, subclasses) — or recursively scan `tuple` too and reject all non-JSON types.

### P0-5 — Cross-Module PHI / DICOM / F06 Bypasses via Latin Small Capitals, `Lm` Schwa (`ₔ`), 4+-Space Acronym Padding, Dot-Separated DICOM Tags & Lowercase Vietnamese Names
- **Locations:**
  - `ivn/knowledge/store.py:164-224, 277-306, 319-362` (and shared `ivn/phi_f06_guard.py:108-136, 335-350`)
  - `ivn/xnav_case_export.py:726-811, 857-905`
  - `ivn/real_setup.py:263-305, 355-413`
  - `ivn/mesh_qc.py:799-843, 854-919`
- **Root Cause:**
  1. `phi_f06_guard._has_non_latin_script_letter` only blocks letters without `"LATIN"` in their Unicode name, allowing Latin Small Capitals (`U+1D00..U+1D25`, `U+0274`, etc.) and all 20 Latin `Lm` subscript/superscript letters (including `U+2094` `ₔ`, which NFKC-folds to `ə`), none of which are mapped in `_CONFUSABLE_MAP`.
  2. Duplicated supplemental regexes across all 4 modules cap separator runs at `{1,3}` / `{0,4}`, omit `.` from `0010[\s_:-]?[0-9a-f]{4}`, and restrict lowercase Vietnamese names to 4 surnames + 2 middles.
- **Deterministic Repro (all passed cleanly and persisted/verified with zero error):**
  - `ivn/knowledge/store.py` (`record_followup` + `verify()`): `"P\u1d00tientName"`, `"850 H\u1d1c"`, `"\u1d052"`, `"D\u1d0fB"`, `"\u1d0disch"`, `"Nguye\u0274 Van A"`, `"850 H\u2094U"`, `"D\u2094O\u2094B"`, `"D    O    B"`, `"C    C    C    D"`, `"850 H    U"`, `"D     2"`, `"0010.0020"`, `"pham minh tuan"`, `"hoang van minh"`.
  - `ivn/real_setup.py` (`validate_unlock`): `"P\u1d00tientName"`, `"850 H\u1d1c"`, `"850 H\u2094U"`, `"D    O    B"`, `"0010.0020"`, `"pham minh tuan"`.
  - `ivn/mesh_qc.py` (`evaluate_guide_printability_mesh_qc(part_id=...)`, ASCII-only): `"D    O    B"`, `"C    C    C    D"`, `"0010.0020"`, `"pham minh tuan"` all return `status="PASS"`.
- **Required Fix:** Centralize all PHI/DICOM/F06 scanning into `ivn/phi_f06_guard.py`; reject `Lm` and non-standard Latin phonetic/small-cap codepoints (allowlist ASCII + Vietnamese NFC/NFD Latin blocks only, or map all small-cap/IPA confusables); remove `{1,3}` cap in favor of `[\W_]+` (or match collapsed whitespace/separators); include `.` in DICOM hex tag separator class; expand lowercase Vietnamese full-name matching.

---

## 3. Blocking P1 Findings (`9 P1` — Must Fix Before Merge)

### P1-1 — Nested Closed Shell Touching 1 Outer Vertex Gets `status="PASS"` in `ivn/mesh_qc.py`
- **Location:** `ivn/mesh_qc.py:1148-1269` (`_pqc_winding_number`, `_pqc_all_centroids_strictly_inside`, `_pqc_count_nested_shell_pairs`).
- **Root Cause:** `_pqc_count_nested_shell_pairs` merges vertices + face centroids into `all_probe_pts` and demands `abs(W) > 0.5` for **every** point. When an inner closed shell sits completely inside an outer closed shell while touching 1 outer vertex (distinct vertex indices), `la == 0.0` at line 1156 / 1214 returns `0.0` / `False`, aborting nesting detection (`n_nested_shell_pairs=0`), while single-vertex kissing registers `n_self_intersections=0`.
- **Deterministic Repro:**
  ```python
  vo, fo = cube((0,0,0), (10,10,10))  # outward closed cube
  vi_tet = np.array([[0.,0.,0.], [3.,1.,1.], [1.,3.,1.], [1.,1.,3.]], float)  # nested inside vo, touches (0,0,0)
  fi_tet = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]], int)
  qc = mesh_qc.evaluate_guide_printability_mesh_qc(
      np.vstack([vo, vi_tet]), np.vstack([fo, fi_tet + 8]),
      min_edge_length_mm=0.5, max_aspect_ratio=10.0, min_wall_volume_mm3=10.0, check_self_intersections=True,
  )
  assert qc.status == "PASS" and qc.n_nested_shell_pairs == 0 and qc.n_self_intersections == 0  # FALSE PASS!
  ```
- **Required Fix:** Evaluate nesting on strictly interior face centroids (and/or detect coincident vertices across distinct closed components as non-manifold/touching shells) so boundary-kissing nested shells cannot escape `NESTED_CLOSED_SHELLS`.

### P1-2 — `evaluate_guide_printability_mesh_qc` Omits Coincident-Vertex Welding Before Non-Manifold Edge Count
- **Location:** `ivn/mesh_qc.py:1585-1591` (contrast with `check_mesh` at `ivn/mesh_qc.py:314, 329`).
- **Root Cause:** `evaluate_guide_printability_mesh_qc` runs `_build_edge_table(f_used, n_referenced)` directly on unwelded indices without `_weld_coincident_vertices_for_topology`.
- **Deterministic Repro:**
  ```python
  v1, f1 = cube((0,0,0), (10,10,10))
  v2, f2 = cube((10,10,0), (20,20,10))  # shares edge (10,10,0)-(10,10,10) via duplicated vertices
  v_both, f_both = np.vstack([v1, v2]), np.vstack([f1, f2 + 8])
  assert mesh_qc.check_mesh(v_both, f_both)["non_manifold_edges"] == 1
  qc_no_si = mesh_qc.evaluate_guide_printability_mesh_qc(
      v_both, f_both, min_edge_length_mm=1.0, max_aspect_ratio=10.0, min_wall_volume_mm3=10.0, check_self_intersections=False
  )
  assert qc_no_si.status == "PASS" and qc_no_si.n_non_manifold_edges == 0  # Missed 4-face non-manifold edge!
  ```
- **Required Fix:** Weld coincident vertices (`<= 1e-9 * max(1, scale)`) before edge-table construction (or cross-check welded non-manifold edges/vertices) in `evaluate_guide_printability_mesh_qc`.

### P1-3 — `check_mesh` Crashes with Unhandled Raw `ValueError` (SciPy) or Returns `ok=True` with `NaN`-Area / `Inf`-BBox (Pure-NumPy Fallback) on Extreme Finite Vertices
- **Location:** `ivn/mesh_qc.py:170, 326, 333`.
- **Root Cause:** `_weld_coincident_vertices_for_topology` invokes `cKDTree(uniq_v).query_pairs` without overflow protection, raising raw `ValueError: Encountering floating point overflow` at `1e160` and `1e308` instead of `MeshError`. Under the Pure-NumPy fallback (when `scipy` is absent), `v1 - v0` and `np.cross` overflow to `inf`/`nan` at `1e308`, `nan <= tol_f` evaluates `False`, and `check_mesh` returns `{'degenerate_faces': 0, 'non_manifold_edges': 0, 'bbox_mm': {'size': [inf, 1e+308, 0.0]}, 'ok': True}`.
- **Deterministic Repro:**
  ```python
  v_huge = np.array([[-1e308, 0.0, 0.0], [1e308, 0.0, 0.0], [0.0, 1e308, 0.0]], float)
  f_huge = np.array([[0, 1, 2]], int)
  mesh_qc.check_mesh(v_huge, f_huge)  # SciPy -> raw ValueError; Pure-NumPy fallback -> ok=True, size=[inf, 1e308, 0.0]!
  ```
- **Required Fix:** Reject coordinates exceeding a safe magnitude bound (e.g. `1e100`, consistent with `_PQC_MAX_ABS_COORD`) or scale-normalize differences and assert finiteness of `areas` and `v_size`, raising `MeshError` on any non-finite intermediate.

### P1-4 — Symlink TOCTOU Window in `ivn/knowledge/store.py` (`_append` Creates Arbitrary Target via Dangling Symlink; `_events`/`_allowlist_audit_metadata` Lack `O_NOFOLLOW`)
- **Location:** `ivn/knowledge/store.py:577-580, 860-864, 950-960`.
- **Root Cause:** `_append` calls `self.path.open("a", ...)` without `os.O_NOFOLLOW` and only runs `os.lstat`/`os.fstat` **after** `open("a")`. If `self.path` is swapped to a dangling symlink between line 950 and line 951, `open("a")` follows the symlink and creates the arbitrary target file on disk before `lstat` detects `S_ISLNK`. Similarly, `_events` (`self.path.read_bytes()`) and `_allowlist_audit_metadata` (`p.read_bytes()`) have no `O_NOFOLLOW` or `fstat`-vs-`lstat` guard.
- **Deterministic Repro:** Injecting `kp.symlink_to(victim)` immediately after `_ensure_safe_kb_path` on the 3rd call (right before line 951) causes `kb.record_proposal(...)` to raise `KnowledgeError('từ chối ghi kho tri thức qua symlink')` **after** creating `victim` on disk (`victim.exists() == True`).
- **Required Fix:** Open descriptors via `os.open(..., flags | getattr(os, "O_NOFOLLOW", 0), 0o600)` (for both append and read paths) combined with `os.fstat(fd)` regular-file validation.

### P1-5 — `ivn/knowledge/evaluation.py` Silently Returns `inf` in `planning_time` and `correction_magnitude`
- **Location:** `ivn/knowledge/evaluation.py:117` (`correction_magnitude`), `ivn/knowledge/evaluation.py:137-138` (`planning_time`).
- **Root Cause:** `np.median([1e308, 1e308])` overflows `(a + b) / 2.0` to `inf` without checking `math.isfinite` on the output metrics.
- **Deterministic Repro:**
  ```python
  recs = [
      {"proposal": {"x": 1}, "review": {"planning_minutes": 1e308, "baseline_minutes": 1e308,
       "deltas": {"platform_shift_mm": 1e308, "apex_shift_mm": 0.0, "axis_angle_deg": 0.0, "diameter_mm": 0.0, "length_mm": 0.0}}},
      {"proposal": {"x": 1}, "review": {"planning_minutes": 1e308, "baseline_minutes": 1e308,
       "deltas": {"platform_shift_mm": 1e308, "apex_shift_mm": 0.0, "axis_angle_deg": 0.0, "diameter_mm": 0.0, "length_mm": 0.0}}},
  ]
  planning_time(recs)       # {'n': 2, 'median_engine_min': inf, 'median_baseline_min': inf, 'median_ratio': 1.0}
  correction_magnitude(recs)["platform_shift_mm"]  # {'n': 2, 'median': inf, 'p90': 1e+308}
  ```
- **Required Fix:** Compute overflow-safe medians/percentiles (e.g., `lo + (hi - lo) * t` or scaled) and fail closed (`KnowledgeError`) if any summary metric is non-finite.

### P1-6 — `ivn/sdf_vtk.py` Silently Accepts Mixed-`bool` Python Lists in `V`, `F`, and `origin` (and Pure-`bool` `origin` in `ipd_full_distance`)
- **Location:** `ivn/sdf_vtk.py:92-105` (`_sdf_validate_mesh`), `ivn/sdf_vtk.py:227` (`ipd_full_distance`), `ivn/sdf_vtk.py:248-251` (`ipd_block_distance`).
- **Root Cause:** `np.asarray` is invoked prior to checking nested Python `bool` items, silently promoting `[[0.0, 0.0, 0.0], [True, 0.0, 0.0], [0.0, 3.0, 0.0]]` to `float64` (`True -> 1.0`) and `[[0, 1, True]]` to `int64` (`True -> 1`). Additionally, `ipd_full_distance` line 227 converts `origin` directly via `np.asarray(origin, dtype=np.float64)` with zero `bool` rejection.
- **Deterministic Repro:**
  ```python
  sdf_vtk.refine_long_triangles([[0.0, 0.0, 0.0], [True, 0.0, 0.0], [0.0, 3.0, 0.0]], [[0, 1, 2]], 10.0)  # Succeeds! V[1]=[1.,0.,0.]
  sdf_vtk.refine_long_triangles([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 0.0]], [[0, 1, True]], 10.0)  # Succeeds! F=[[0,1,1]]
  sdf_vtk.ipd_full_distance(v_t, f_t, [True, False, True], 0.5, (1, 1, 1), 3.0)  # Succeeds!
  sdf_vtk.ipd_block_distance(v_t, f_t, [True, 0.0, 0.0], 0.5, (1, 1, 1), 3.0, np.ones((1, 1, 1), bool), block=1)  # Succeeds!
  ```
- **Required Fix:** Add recursive non-array `bool`/`np.bool_` scanning (mirroring `mesh_qc._seq_has_bool_or_bad_container`) for `V`, `F`, and `origin` across `_sdf_validate_mesh`, `ipd_full_distance`, and `ipd_block_distance`.

### P1-7 — `ivn/real_setup.py` Accepts Non-ASCII Unicode Digits in `approved_at` & `unlock_checks` Marks Inverted Sinus Thresholds `"Hợp lệ"`
- **Locations:** `ivn/real_setup.py:253-258, 308-352, 450` (`_parse_iso_approved_at`) and `ivn/real_setup.py:527-557` (`unlock_checks`).
- **Root Cause:**
  1. `_ISO_DATE_ONLY_RE` and `_ISO_AWARE_DT_RE` use `\d` without `re.ASCII`, so Arabic-Indic (`"٢٠٢٦-٠١-٠١T١٠:٠٠:٠٠Z"`) and Fullwidth (`"２０２６-０１-０１"`) digits pass `_parse_iso_approved_at` and bypass `_check_clean_unlock_text` at line 450.
  2. Public `unlock_checks(data)` does not cross-check `sinus.air_threshold < sinus.bone_threshold`, reporting `"Hợp lệ"` on all 29 checks even for inverted thresholds (`air=400.0, bone=-200.0`).
- **Deterministic Repro:**
  ```python
  real_setup.validate_unlock(make_u(approved_at="\u0662\u0660\u0662\u0666-\u0660\u0661-\u0660\u0661T\u0661\u0660:\u0660\u0660:\u0660\u0660Z"))  # PASSES!
  real_setup.validate_unlock(make_u(approved_at="\uff12\uff10\uff12\uff16-\uff10\uff11-\uff10\uff11"))  # PASSES!
  chks = {c.key: c.status for c in real_setup.unlock_checks(u_inverted_sinus)}
  assert chks["sinus.air_threshold"] == "Hợp lệ" and chks["sinus.bone_threshold"] == "Hợp lệ"  # All 29 valid!
  ```
- **Required Fix:** Compile `_ISO_DATE_ONLY_RE` and `_ISO_AWARE_DT_RE` with `re.ASCII` (or `[0-9]`), and emit a failed `Check` in `unlock_checks` when `sinus.air_threshold >= sinus.bone_threshold`.

### P1-8 — `ivn/ios_crop.py` `CropPreset` Accepts `lo == d0 == hi` with Sub-ULP `depth_step_mm`, Causing `depth_sweep` Crash / Duplicate Flood
- **Locations:** `ivn/ios_crop.py:173-178` (`CropPreset.__post_init__`), `ivn/ios_crop.py:294-307` (`depth_sweep`).
- **Root Cause:** When `lo == d0 == hi`, `(hi - lo) / st == 0.0 <= 10_000` bypasses the step-count bound for arbitrarily tiny `st` (e.g., `1e-50`, `1e-12`). Then `depth_sweep` iterates `k = 1..10001` comparing `lo - 1e-9 <= d0 ± k * st <= hi + 1e-9`, emitting 2,001 duplicates for `st=1e-12` or looping 10,001 times (20,003 entries) before raising `IOSCloseError` for `st=1e-50` on a valid `CropPreset`.
- **Deterministic Repro:**
  ```python
  pr1 = ios_crop.CropPreset("ivn_default", True, "ESTIMATED", 10.0, 4.0, None, "t.json", 10.0, 10.0, 1e-50)
  ios_crop.depth_sweep(pr1)  # Raises IOSCloseError after 10,001 iterations!
  pr2 = ios_crop.CropPreset("ivn_default", True, "ESTIMATED", 10.0, 4.0, None, "t.json", 10.0, 10.0, 1e-12)
  assert len(ios_crop.depth_sweep(pr2)) == 2001  # 2001 near-duplicate depths for a single point!
  ```
- **Required Fix:** Enforce a minimum positive step (e.g., `st >= 1e-6` or `((hi - lo) + 2e-9) / st <= _MAX_DEPTH_SWEEP_STEPS`) in both `CropPreset.__post_init__` and `depth_sweep`, and short-circuit `if lo == hi: return [d0]`.

### P1-9 — `ivn/xnav_case_export.py` Accepts Tampered `RESEARCH_ONLY.txt` Claiming Clinical Approval & Ignores Preset PHI / `1e400` Outside 4 Metadata Keys
- **Locations:** `ivn/xnav_case_export.py:179-201` (`load_xnav_image_position`), `ivn/xnav_case_export.py:342-348, 377-383` (`verify_xnav_research_package`).
- **Root Cause:**
  1. `verify_xnav_research_package` checks only `N.XNAV_RESEARCH_LABEL in label_text` and PHI on extra lines — never forbidding clinical-approval claims (`_xnav_label_has_forbidden_clinical`) or enforcing exact expected label lines.
  2. `load_xnav_image_position` omits `parse_float`/`parse_int` and scans only the 4-key `meta` subset instead of the full loaded JSON `data`, silently accepting preset files containing `"PatientName": "Nguyen Van A"`, `"phone": "0901234567"`, and `"extra_inf": 1e400`.
- **Deterministic Repro:**
  ```python
  # 1) Tamper RESEARCH_ONLY.txt (disk + tar) to "APPROVED FOR CLINICAL SURGERY\n" + N.XNAV_RESEARCH_LABEL + "\n":
  assert xce.verify_xnav_research_package(d)["passed"] is True  # Accepted!
  # 2) Preset JSON containing "PatientName":"Nguyen Van A", "phone":"0901234567", "extra_inf":1e400:
  pos, meta = xce.load_xnav_image_position(preset_p)  # Succeeds!
  ```
- **Required Fix:** Enforce exact expected lines (or reject forbidden clinical-approval text) on `RESEARCH_ONLY.txt` in `verify_xnav_research_package`; apply strict `parse_float`/`parse_int` and `_xnav_assert_clean_payload(data)` over the entire preset object in `load_xnav_image_position`.

---

## 4. Non-Blocking P2 & P3 Findings (`4 P2 · 2 P3`)

- **P2-1 (`ivn/seg_runner.py:1681, 2429-2449`):** On a hazard-only segmentation result (e.g., only label 5 `mandibular_canal`), `apply_island_filter` skips `filter_islands` and never validates `min_volume_mm3`, accepting `True`, `float("nan")`, and `-5.0` into `metadata["island_filter_params"]` and crashing with raw `OverflowError` on `10**400`. Separately, `_read_nifti1_labelmap` line 1681 runs `int(struct.unpack_from(endian + "f", blob, 108)[0])` without checking `math.isfinite`, raising raw `ValueError` instead of `SegmentationError` when `vox_offset` is `NaN`. *Fix:* validate `min_volume_mm3` via `_coerce_finite_float` (`> 0`) and `connectivity` upfront in `apply_island_filter`; check `math.isfinite` on `vox_offset` in `_read_nifti1_labelmap`.
- **P2-2 (`ivn/knowledge/corrections.py:159-162`):** `changed_fields` explicitly rejects `bool` only for `graft_volume_mm3`, while lines 159-161 silently accept `bool` on numeric delta keys (`changed_fields({"platform_shift_mm": True}) == ["platform_shift_mm"]`). *Fix:* allow `bool` only on `*_changed` keys and reject `bool` on numeric delta keys with `ValueError`.
- **P2-3 (`ivn/reg_init_triplet.py:224, 262, 385, 569-571`):** Negative `seed=-1` passes line 569 and crashes with unhandled `ValueError: expected non-negative integer` in `np.random.default_rng(-1)` when `len(ai) > max_candidates`. Separately, while `_require_pts` allows coordinates up to `1e150`, Heron's $O(L^4)$ formula overflows float64 to `inf` at scale `1e80`, causing `_valid_combos` to accept nearly-collinear triplets (`h/L=0.025 < 0.15` → `len=0` at scale `1`, `len=1` at scale `1e80`). *Fix:* require `seed >= 0` (raising `TripletInitError`) and scale triangle edge lengths by `max_edge` before Heron's formula.
- **P2-4 (`ivn/ios_crop.py:322-335`):** `rim_up` validates `faces` integer dtype but never checks shape `(M, 3)` or vertex bounds `0 <= f < len(v)`, crashing with raw `IndexError` inside `_weld_exact` on out-of-range faces (`[[0, 1, 999]]`). *Fix:* validate `f_in.ndim == 2 and f_in.shape[1] == 3` and index bounds, raising `IOSCloseError`.
- **P3-1 (`ivn/knowledge/store.py:883-921, 943`):** Every `_append` re-runs full `validate_clean_identifier` + `bone_quality.reject_quantitative_density` on every string/key of every prior event ($O(N^2)$), pushing the 5-file pytest gate to **`353.89s` (~6 min)** (`~6s` per 25-case batch in `test_de02b_hardening.py`). Consider caching verified prefix hashes/offsets or hoisting the `bone_quality` import out of the inner string loop.
- **P3-2 (`ivn/sdf_vtk.py:233, 266, 284`):** `_sdf_pos_float` accepts finite float64 `w` up to `1.79e308`, then casts `np.float32(w_f)` without checking float32 max (`3.4028235e38`), silently producing `inf` fill/clamp arrays when `w = 1e40`.

---

## 5. Verdict

**`VERDICT: FAIL`** (`P0: 5 | P1: 9 | P2: 4 | P3: 2`).

Do **NOT** merge `V2-171-P0-EKB-XNAV-CORE` (`e601a293`) into `main` until all **5 P0** and **9 P1** blocking findings (plus recommended **4 P2** fixes) are resolved with targeted regression tests and re-audited.

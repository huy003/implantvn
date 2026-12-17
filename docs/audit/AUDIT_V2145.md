VERDICT: FAIL
Audited Commit SHA: f89ee748
Main Base SHA: f5840c54
Finding Counts: P0: 2 | P1: 3 | P2: 2 | P3: 1
Verification Tier: local macOS synthetic + real_lower/real_upper smoke; NOT clinical validation

# AUDIT_V2145 — Independent Opposite-Model Adversarial Audit of `V2-145` (`BSP-M6-08`)

**Hold merge — targeted remediation required.** All static/portability/Windows/AST-3.9/WP gates and the 45-case baseline suite (`tests/test_v2_145_fixation_pin_trajectory_and_safety_qc.py`, including live `real_lower` and `real_upper` smoke) pass on both `.venv` (`Python 3.14.6 / NumPy 2.5.5`) and headless `PythonSlicer` (`Python 3.9.10 / NumPy 1.26.4`), `0` files in `tests/contracts/` were touched, `git merge-tree --write-tree main HEAD` is textually clean (`0245e58c7641a93d22da240f2e26672658ed5d33`), clinical thresholds have zero hardcoded defaults, exception chains are 100% zero-echo (`229/229` raises use `from None` with no input interpolation), and canonical `ivn.phi_f06_guard` reuse is clean (`0` duplicated regexes).

However, independent dual-runtime adversarial geometry, numerical, security, and live-`main` integration torture testing uncovered **2 `P0`**, **3 `P1`**, **2 `P2`**, and **1 `P3`** defects reproduced identically on both `.venv 3.14.6` and headless `PythonSlicer 3.9.10`:

- **`P0-1`**: Merging `f89ee748` onto `main @ f5840c54` immediately crashes `fixation_pin_diagnostics(..., review_graph=rg)` (and breaks `V2-145`'s own `test_12` and `test_13` `real_lower`/`real_upper` tests) due to 3 stacked incompatibilities in `_validate_review_graph_strict` against `main` `#134 V2-138`'s `@property log`, 8-key `ReviewGraph.__dict__`, and `_AuditLogList`.
- **`P0-2`**: `_compute_pin_bone_metrics` suffers from a non-monotonic multi-interval lingual perforation collapse (`lingual_protrusion_mm` drops from `9.9 mm FAIL` to **`0.0 mm PASS`** when a drill perforates `10.0 mm` across a sublingual fossa / horseshoe arch and grazes `0.1 mm` of a second cortical wall), ignores `pin_radius_mm` completely against the bone mesh (`1D` zero-radius centerline ray passes pins with `0.99 mm` / ~50% shaft exposed outside bone), accepts guide sleeves buried deep inside cortical bone (`t_entry < 0` via `mode="line"`), and measures `pin_spread_span_mm` at mid-air `sleeve_to_bone_offset_mm` rather than actual cortical entry (`30.59 mm PASS` when true cortical bone anchor span is `6.32 mm < 20.0 mm`).
- **`P1-1`**: `entry_skive_angle_deg=None` with `has_bone_entry=True` **fails open to `PASS`** even when `max_entry_skive_angle_deg=10.0`, and neither `FixationPinQC.validate()` nor `fixation_pin_diagnostics()` binds bone-mesh provenance/digest, allowing a pin `50 mm` in mid-air (`FAIL`) to be forged into `status="PASS"`.
- **`P1-2`**: 3D skew GJK stall + single end-cap Alternating-Projection initialization (`p1_list[0]`) misses physically penetrating skew pin-vs-implant and inter-pin collisions up to `1.0 µm` (`1,000,000×` `_CONTACT_TOL_MM = 1e-12 mm`), returning `implant_collision=False` and `status="PASS"`.
- **`P1-3`**: Boundary-grazing trajectories on triangulated cortical faces violate `SE(3) 1000–5000 mm` invariance (`abs(winding) > 0.5` + diagonal rounding), producing 12 distinct `bone_engagement_mm` values (`0.0..8.0 mm`) and flipping **`8/20` poses from `FAIL` to `PASS`**.
- **`P2-1` / `P2-2` / `P3-1`**: `NFC`-only duplicate-ID normalization misses `NFKC`, Unicode dashes, case-folding, and IPA confusables (`9/9` duplicate pairs accepted); marching-cubes sliver triangles (`area = 3e-4 mm² >> 1e-12 mm²`) flip skive verdicts `20/20` poses under `SE(3) 5000 mm`; and `VitalPolylineObstacleSpec` accepts `0.0 mm` zero-arc-length degenerate polylines.

---

## 1. Scope, Gates & Dual-Runtime Baseline Verification

- **Audited commit & diff scope:**
  - `git rev-parse HEAD` -> `f89ee748880c9091497e0e3cc6befce078842b86` (`f89ee748`, branched from `6dcec70`).
  - `git rev-parse --short main` -> `f5840c54`.
  - `git merge-tree --write-tree main HEAD` -> `0245e58c7641a93d22da240f2e26672658ed5d33` (exit `0`, `0` textual conflicts).
  - `git diff --name-status main...HEAD` -> strictly 4 added files, `0` edits to `tests/contracts/` or pre-existing files:
    1. `A` [ivn/fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py) (`2,087` lines)
    2. `A` [slicer/ImplantVN/ImplantVNLib/logic/fixation_pin_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/slicer/ImplantVN/ImplantVNLib/logic/fixation_pin_step.py) (`1,102` lines)
    3. `A` [tests/test_v2_145_fixation_pin_trajectory_and_safety_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/tests/test_v2_145_fixation_pin_trajectory_and_safety_qc.py) (`1,138` lines)
    4. `A` [outputs/agent_mailbox/to_claude/V2-145_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/outputs/agent_mailbox/to_claude/V2-145_DONE.md) (`14` lines)
- **Static & governance gates:**
  - `ast.parse(..., feature_version=(3, 9))` across all 3 `.py` files -> `AST_39_OK 3`.
  - `scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`
  - `scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 276 files, 0 findings (advisory)`.
  - `scripts/check_wp_gate.py --wp V2-145 --base main` -> `OK: WP V2-145 passed anti-shortcut & anti-overfit gate.`
  - `git diff --check main...HEAD` -> clean (`0` whitespace/conflict issues).
- **Dual-runtime baseline suite & live BlueSky demo bundle smoke (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`; both `ivn.__file__` and `ImplantVNLib.__file__` verified inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145`):**
  - **`.venv` (`Python 3.14.6`, `NumPy 2.5.5`):** `pytest -q -n 1 --tb=short -p no:cacheprovider -rs tests/test_v2_145_fixation_pin_trajectory_and_safety_qc.py` -> **`45 passed in 11.67s`** (`0` skipped, `0` failed). Note: `resource_guard.py` was attempted first; sandbox blocked `/usr/bin/top` (`PermissionError: [Errno 1] Operation not permitted: 'top'`), so runs executed directly with `-n 1` per audit ground rules.
  - **Headless `PythonSlicer` (`Python 3.9.10`, `NumPy 1.26.4`, zero GUI):** Executed all `45/45` parametrized test cases + `real_lower`/`real_upper` telemetry -> **`PYTHONSLICER_39_SUITE_PASSED 3.9.10 45`**:
    - `real_lower`: `status=PASS`, `eng=10.00 mm`, `skive=0.00 deg`, `imp=22.34 mm`, `vit=42.08 mm`, `span=36.38 mm`.
    - `real_upper`: `status=PASS`, `eng=10.00 mm`, `skive=0.00 deg`, `imp=35.72 mm`, `vit=55.76 mm`, `span=47.60 mm`.
- **Verified positive controls:**
  - **Zero hardcoded clinical thresholds:** Every field of `FixationPinThresholds` (`min_pin_count`, `min_bone_engagement_mm`, `max_lingual_protrusion_mm`, `max_entry_skive_angle_deg`, `min_implant_clearance_mm`, `min_vital_structure_clearance_mm`, `min_inter_pin_clearance_mm`, `min_pin_spread_span_mm`) and every geometric dimension of `FixationPinSpec` / `PlannedImplantObstacleSpec` / `VitalPolylineObstacleSpec` (except neutral `drill_tip_overextend_mm=0.0`) is strictly required without defaults.
  - **Canonical `ivn.phi_f06_guard` reuse & Vietnamese preservation:** Both modules bind `ivn.phi_f06_guard` functions at import time with `0` local regexes (`import re` absent in both files). When loaded against `main @ f5840c54`'s upgraded `ivn/phi_f06_guard.py` (`#140 V2-171` + `9c45f006`), `9/9` extended DICOM numeric/PN/VN-name/F06 payloads (`"00100010"`, `"(0010,0010)"`, `"0010|0020"`, `"Nguyen^Van^A"`, `"Nguyen_Van_A"`, `"H=U"`, `"G=V"`, `"giá trị xám"`, `"ʜᴜ_850"`) are blocked with zero echo while all `9/9` clean ASCII & Vietnamese labels (`"PIN-ALLON4"`, `"Hàm dưới: răng 46"`, `"QUAD_1"`, `"SITE_ID_4"`, `"BUILD_1"`, `"thu_nghiem_1"`, `"chu_vi_1"`, `"huấn_luyện_mô_hình"`, `"chốt_cố_định_máng_1"`) pass end-to-end. *(Note: on pre-rebase `HEAD @ f89ee748`, those 9 post-`V2-171` strings pass only because `team/V2-145` branched from `6dcec70` prior to `#140 V2-171`; rebasing onto `main @ f5840c54` automatically upgrades `ivn.phi_f06_guard`.)*

---

## 2. Blocking Findings (`P0`: 2, `P1`: 3)

### `P0-1` ([fixation_pin_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/slicer/ImplantVN/ImplantVNLib/logic/fixation_pin_step.py#L166-L194)) — Immediate Post-Merge Crash on `main @ f5840c54` `ReviewGraph` (`#134 V2-138` `@property log`, 8-Key `__dict__`, and `_AuditLogList`)

- **Root Cause:** `team/V2-145` branched from `6dcec70` before `#134 V2-138` upgraded `ivn.review.ReviewGraph` on `main`. `_validate_review_graph_strict` hardcodes three assumptions from the obsolete 2-field `ReviewGraph` that all fail on `main @ f5840c54`:
  1. **Lines 178–181:** Rejects any descriptor (`__get__`/`__set__`/`__delete__`) on `"log"` in `ReviewGraph.__dict__`, crashing immediately because `main`'s `ReviewGraph` defines `@property def log(self)` + `@log.setter`.
  2. **Lines 190–191:** Enforces `set(rg_dict.keys()) == {"a", "log"}`, whereas `main`'s `ReviewGraph.__dict__` keys are `{'_artifact_specs', '_chain_bindings', '_events', '_graph_nonce', '_log_entries', '_retired_decision_seals', '_version_bump_ns', 'a'}` (`"log"` is not an instance key).
  3. **Lines 192–193:** Enforces `type(rg_dict["log"]) is list`, whereas `main`'s `self._log_entries` (and `rg.log`) has exact runtime type `_AuditLogList` (a `list` subclass).
  - Merging `f89ee748` into `main` without fixing `_validate_review_graph_strict` immediately breaks `test_12_review_graph_immutability_closed_enum_and_zero_regex_duplication`, `test_13_real_lower_and_real_upper_fixation_pin_qc_via_get_real_bundle` (`real_lower` and `real_upper`), and every Slicer chairside call passing `review_graph=ReviewGraph()`.
- **Dual-Runtime Reproducer (`.venv 3.14.6` & `PythonSlicer 3.9.10` with `main @ f5840c54` `ivn/review.py`):**
  ```python
  rg = ReviewGraph()
  rg.add(Artifact("cbct_vol", "volume"))
  fixation_pin_diagnostics(qc_ok, case_tag="rg_main", review_graph=rg)
  # Raises on BOTH Python 3.14.6 and PythonSlicer 3.9.10:
  # FixationPinStepError: review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR
  ```
- **Required Fix:** Rebase onto `main` and update `_validate_review_graph_strict` to support `main`'s canonical `ReviewGraph` schema cleanly:
  - Keep `type(review_graph) is ReviewGraph`, `__dict__` descriptor hygiene (`getset_descriptor` / `member_descriptor`), plain `type(rg_dict) is dict`, and `all(type(k) is str for k in rg_dict.keys())` (preserving `EvilStr` key rejection and subclass rejection).
  - Allow `ReviewGraph.log` only when it is the exact canonical `property` on `ReviewGraph` (rejecting any monkeypatched descriptor on `"a"` or `_log_entries`, or replacement of `ReviewGraph.log` with a non-canonical descriptor if desired via module-load binding `_CANONICAL_RG_LOG_PROP = ReviewGraph.__dict__.get("log")`).
  - Validate `rg_dict["a"]` (`type(...) is dict`) and either legacy `rg_dict["log"]` (`type(...) is list`) or `main` `V2-138` fields (`{"a", "_events", "_log_entries", "_artifact_specs", "_chain_bindings", "_retired_decision_seals", "_version_bump_ns", "_graph_nonce"}` with `isinstance(rg_dict["_log_entries"], list)` / exact `_AuditLogList` and `type(rg_dict["_events"]) is list`), without mutating `review_graph`.

---

### `P0-2` ([fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L1327-L1388), [fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L1805-L1816)) — Concave Mandible / Sublingual-Fossa Perforation Collapses to `0.0 mm PASS`, `pin_radius_mm` Ignored Against Bone, Buried Sleeve (`t_entry < 0`) & Mid-Air Span Bypass

- **Root Cause:** Four coupled 3D clinical geometry flaws in `_compute_pin_bone_metrics` and `_pin_pair_clearance_and_span`:
  1. **Multi-interval lingual perforation collapse (`lines 1358-1370`):** `engaged_full` collects every bone interval `(a_k, b_k)` overlapping `[t_start, t_end]`, sums all pieces into `bone_eng`, and computes `b_exit = max(b for _a, b in engaged_full)` -> `lingual_protr = max(0.0, t_end - b_exit)`. Any soft-tissue / floor-of-mouth perforation gap `(b_1, a_2)` between the primary pierced cortex `(a_1, b_1)` and a second cortical contact `(a_2, b_2)` (sublingual fossa undercut, mylohyoid ridge concavity, lingual torus, or contralateral horseshoe arch) is **completely erased**! Worse, `lingual_protrusion_mm` is non-monotonic: drilling deeper across the tongue space until the drill tip grazes `0.1 mm` of an opposite bone wall drops `lingual_protrusion_mm` from `9.9 mm` (`FAIL`) to **`0.0 mm` (`PASS`)**.
  2. **Zero-radius 1D centerline ray (`lines 1335-1370`):** `pin_radius_mm` is never used against the bone mesh. A `2.0 mm`-diameter pin (`pin_radius_mm = 1.0 mm`) whose centerline sits `0.01 mm` inside a crest or lingual wall (leaving `0.99 mm` of its cross-section completely exposed outside bone) reports full `bone_engagement_mm = 8.0 mm`, `lingual_protrusion_mm = 0.0 mm`, and `status = "PASS"`.
  3. **Unbounded backward line (`mode="line"`, `line 1341`):** Intersecting over `t in (-inf, +inf)` allows `entry_point_lps` (the guide sleeve outer face) to be buried inside solid cortical bone (`t_entry < 0`), evaluating `entry_skive_angle_deg` on the cortex *behind* the sleeve and returning `status = "PASS"`.
  4. **Mid-air `entry_span_mm` (`lines 1812-1814` & `fixation_pin_step.py:557-559`):** `anchor = p0 + sleeve_to_bone_offset_mm * u` trusts the nominal offset parameter even when actual cortical bone entry occurs much deeper (`t_entry >> sleeve_to_bone_offset_mm`), allowing converging pins with `30.59 mm` mid-air separation to pass `min_pin_spread_span_mm = 20.0 mm` when their actual cortical anchor span is only `6.32 mm`.
- **Dual-Runtime Reproducer (`.venv 3.14.6` & `PythonSlicer 3.9.10` — identical on both):**
  - **Single-component genus-0 C-shaped mandible with `10.0 mm` sublingual fossa (`y in [0, 5]` alveolar ridge, `y in (5, 15)` floor-of-mouth concavity, `y in [15, 17]` lingual border, connected inferiorly at `z in [-14, -9]`; `max_lingual_protrusion_mm = 1.0 mm`):**
    - `FixationPinSpec("P_149", (0, -2, -2), (0, 1, 0), 0.75, 2.0, 14.9, 0.0)` (`9.9 mm` into tongue space) -> `FAIL`, `max_lingual_protrusion_mm = 9.9 mm`, `('LINGUAL_CORTEX_OVERPENETRATION',)`.
    - `FixationPinSpec("P_151", (0, -2, -2), (0, 1, 0), 0.75, 2.0, 15.1, 0.0)` (**drilling `0.2 mm` deeper**, crossing all `10.0 mm` of tongue space + `0.1 mm` of opposite wall!) -> **`PASS`**, `min_bone_engagement_mm = 5.1 mm`, `max_entry_skive_angle_deg = 0.0`, **`max_lingual_protrusion_mm = 0.0 mm`**, `failure_reasons = ()`.
  - **Crestal/lingual cortical fenestration (`z = 1.99 mm` on `z = 2.0 mm` crest, `pin_radius_mm = 1.0 mm`):** -> **`PASS`**, `eng = 8.0 mm`, `protr = 0.0 mm` despite `0.99 mm` lateral extrusion outside bone.
  - **Sleeve buried `2.0 mm` inside solid bone (`entry_point_lps = (0, 2, -4)` inside `y in [0, 10]`):** -> **`PASS`**, `eng = 6.0 mm`, `skive = 0.0`.
  - **Mid-air converging span (`p0` at `y = -20`, `x = ±15`, `offset = 0`, entering `y = 0` at `x = ∓1`, `Δz = 6` -> actual cortical bone entry span `6.32 mm < 20.0 mm`):** -> **`PASS`**, `pin_spread_span_mm = 30.594 mm`.
- **Required Fix:**
  1. **Primary-cortex exit & concavity perforation accounting:** Anchor purchase strictly to the **first forward cortical bone interval** `[a_0, b_0]` entered at `a_0 >= 0` (rejecting/failing closed when `ray_o` at `t = 0` is already inside bone `winding(ray_o) > 0.5` so buried sleeves never pass!). Measure continuous primary-cortex purchase `max(0.0, min(t_end, b_0) - max(t_start, a_0))` and define distal/lingual over-penetration from the **first lingual exit `b_0`** as `max(0.0, t_end - b_0)` so any perforation out of the primary lingual plate into a lingual fossa / floor of the mouth is strictly flagged regardless of re-entry into distal/contralateral bone.
  2. **Volumetric cylinder circumference bone check (`pin_radius_mm`):** Cast a deterministic `SE(3)`-invariant radial ring of parallel rays around `u` at radius `pin_radius_mm` (or verify signed bone-mesh distance along the engaged `[max(t_start, a_0), min(t_end, b_0)]` cylinder shaft >= `pin_radius_mm`, or take `min` engagement / `max` protrusion across centerline + radial peripheral rays constructed via canonical minimal-twist / worst-case cross-sectional ring, ensuring strict `SE(3)` invariance — e.g. exact cylinder-to-bone-triangle surface clearance along the engaged cortical segment!). *Tip:* Checking exact cylinder-to-mesh-boundary distance (or `min` over invariant critical azimuths) guarantees `SE(3)` invariance without azimuth discretization drift!
  3. **Actual cortical entry span (or offset validation):** Verify `a_0 >= 0` and measure `entry_span_mm` between actual cortical bone entry points `p0 + a_0 * u` (or fail closed when `t_start` / cortical entry diverges beyond tolerance, keeping `FixationPinQC.validate()` and `fixation_pin_diagnostics()` consistent by storing validated `cortical_entry_point_lps` or `bone_entry_t_mm` in `FixationPinMeasurement`).

---

### `P1-1` ([fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L454-L463), [fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L758-L1044); [fixation_pin_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/slicer/ImplantVN/ImplantVNLib/logic/fixation_pin_step.py#L579-L583), [fixation_pin_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/slicer/ImplantVN/ImplantVNLib/logic/fixation_pin_step.py#L887-L955)) — Fail-Open `entry_skive_angle_deg=None` Gate & Unbound Forged Bone-Purchase `PASS`

- **Root Cause:**
  1. Both `_derive_pin_reasons` (`fixation_pin_qc.py:1030`) and `_derive_pin_reasons_mirror` (`fixation_pin_step.py:579`) evaluate `if skive_deg is not None and (skive_deg > th["max_entry_skive_angle_deg"] + ...):`, while `_validate_pin_measurement_raw` (`line 459`) and `fixation_pin_diagnostics` (`line 899`) allow `has_bone_entry=True` with `entry_skive_angle_deg=None`. Thus an unknown/`None` skive angle **fails open to `PASS`** even when `max_entry_skive_angle_deg < 90.0` (violating `AGENTS.md` Hard Rule #5: *"Không tính được ở cổng an toàn thì raise hoặc trả null, không bao giờ trả 0 hay 'an toàn'"*).
  2. Unlike implant, vital, and inter-pin clearances (which are recomputed from specs in `FixationPinQC.validate()` and `fixation_pin_diagnostics()`), `bone_engagement_mm`, `lingual_protrusion_mm`, and `entry_skive_angle_deg` have **no provenance seal or mesh binding**. Any pin completely missing the bone can be wrapped in `FixationPinQC` with forged `has_bone_entry=True, bone_engagement_mm=8.0, lingual_protrusion_mm=0.0, entry_skive_angle_deg=None, status="PASS", passed=True`.
- **Dual-Runtime Reproducer (`.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  ```python
  pin_miss = FixationPinSpec("P_MISS", (0.0, -50.0, 50.0), (1.0, 0.0, 0.0), 0.75, 2.0, 8.0, 0.0)
  # True evaluate_fixation_pin_qc -> FAIL ('INSUFFICIENT_BONE_ENGAGEMENT',)
  forged_pm = FixationPinMeasurement(
      "P_MISS", (1.0, 0.0, 0.0), 0.75, 2.0, 8.0, 0.0,
      True, 8.0, 0.0, None, None, False, None, False, (), True,
  )
  forged_qc = FixationPinQC(
      "FORGED_BONE_PASS", FixationPinThresholds(1, 6.0, 0.5, 10.0, 2.0, 2.0, 2.0, 0.0),
      (pin_miss,), (), (), (forged_pm,), (), 1, 0, 0, 0, True,
      8.0, 0.0, None, None, None, None, 0.0, "PASS", True, (),
  )
  diag = fixation_pin_diagnostics(forged_qc, case_tag="forged_bone")
  # Both succeed with qc.status == "PASS", diag["status"] == "PASS", max_entry_skive_angle_deg == None!
  ```
- **Required Fix:**
  1. Require a finite `float` `0.0 <= entry_skive_angle_deg <= 90.0` whenever `has_bone_entry is True` (rejecting `entry_skive_angle_deg=None` when `has_bone_entry=True` in `_validate_pin_measurement_raw` and `fixation_pin_diagnostics`, and failing closed with `ENTRY_SKIVE_ANGLE_EXCEEDED` if `_compute_pin_bone_metrics` ever encounters an unresolvable entry normal).
  2. Bind an internal per-process HMAC provenance seal (as done in `V2-138` / `V2-174`, covering `case_id`, canonicalized bone mesh digest + bone metric outputs + pin specs + thresholds) inside `evaluate_fixation_pin_qc` and verify it in `FixationPinQC.validate()` and `fixation_pin_diagnostics()`, or pass/retain welded bone surface facets needed to re-verify bone ray/cylinder intervals so forged bone metrics cannot mint an unverified `"PASS"`.

---

### `P1-2` ([fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L1585-L1633); [fixation_pin_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/slicer/ImplantVN/ImplantVNLib/logic/fixation_pin_step.py#L375-L423)) — 3D Skew GJK Stall + Single End-Cap Alternating-Projection Seed Misses Penetrating Pin/Implant Collisions (`<= 1.0 µm`)

- **Root Cause:**
  1. `_frustum_support_local` (`lines 1436-1447`) returns support points exclusively on the two end-cap circles (`t = 0` or `t = L`). When two 3D skew cylinders/frustums (e.g., tilted by `theta in [1e-6, 1e-1] rad` = `0.00006°..5.73°`) intersect or graze near mid-shaft with penetration up to `1e-6 mm` (`1,000,000×` `_CONTACT_TOL_MM = 1e-12 mm`), the GJK 3-simplex spanning `40 mm` end caps becomes a flat sliver (`~1e-6 mm` thick) and breaks early at line 1594 (`vv >= prev_vv * (1.0 - 1e-15)`) before building a 4-simplex enclosing the origin.
  2. At line 1614 (`cur_p1, cur_p2 = p1_list[0].copy(), p2_list[0].copy()`), the fallback Alternating Projections loop discards the GJK simplex barycentric weights and starts from a **single end-cap support point** (`8–32 mm` away from the mid-shaft collision!). Because each POCS step between lines tilted by `theta` contracts axial error by only `1 - cos^2(theta) = theta^2` (`1e-4` per step at `theta = 1e-2 rad`), 256 iterations move `< 2.6%` of the shaft length and never reach the collision, returning `best_dist = nv ~ 1e-6 mm > _CONTACT_TOL_MM` and `collision = False`.
- **Dual-Runtime Reproducer (`.venv 3.14.6` & `PythonSlicer 3.9.10` — identical on both):**
  ```python
  # Pin along +y from (0, -2, 0) to (0, 18, 0), r=1.0; skew implant tilted 0.57 deg (theta=1e-2)
  # penetrating the pin shaft by 1e-7 mm (100x _CONTACT_TOL_MM), with min_implant_clearance_mm=0.0:
  theta = 1e-2
  u2 = (0.0, math.cos(theta), math.sin(theta))
  pin = FixationPinSpec("P_SKEW", (0.0, -2.0, 0.0), (0.0, 1.0, 0.0), 1.0, 2.0, 18.0, 0.0)
  s0 = np.array([2.0 - 1e-7, 10.0, 0.0]) - 4.0 * np.array(u2)
  s1 = s0 + 12.0 * np.array(u2)
  imp = PlannedImplantObstacleSpec("IMP_SKEW", tuple(s0), tuple(s1), 1.0, 1.0)
  qc = evaluate_fixation_pin_qc([pin], bone_vertices_lps=bv, bone_faces=bf, planned_implants=[imp],
                                thresholds=FixationPinThresholds(1, 5.0, 5.0, 45.0, 0.0, 0.0, 0.0, 0.0))
  # Actual on BOTH runtimes: qc.status == "PASS", implant_collision == False, min_implant_clearance_mm == 3.50668e-07!
  ```
- **Required Fix:** In both `_frustum_pair_distance` (`ivn/fixation_pin_qc.py`) and `_frustum_pair_mirror` (`fixation_pin_step.py`):
  1. Return barycentric weights `lambdas` from `_cp_segment_origin`, `_cp_triangle_origin`, and `_cp_tetra_origin` so GJK initializes `cur_p1 = sum(w * p for w, p in zip(lambdas, p1_list))` and `cur_p2 = sum(w * p for w, p in zip(lambdas, p2_list))` at the actual GJK closest point instead of `p1_list[0]`.
  2. Additionally seed a second candidate start from the exact closed-form 3D centerline segment-to-segment closest point `(s1*, s2*)` (or optimize 1D axial coordinate `t1 in [0, L1]` via Brent over point-to-frustum signed distance / accelerated Over-Relaxed POCS), immediately resolving skew mid-shaft overlaps and grazing contacts to `< 1e-13 mm` across all angles `theta in (0, π/2]`.

---

### `P1-3` ([fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L1343-L1355)) — Boundary-Grazing Trajectory Flips `FAIL (0.0 mm) <-> PASS (6.48–8.00 mm)` Across `8/20` `SE(3) 3000 mm` Poses

- **Root Cause:** When a trajectory lies on or within `~1e-12 mm` of a triangulated cortical face/crest (e.g., `z = 2.0` on box `[-20, 20] × [0, 10] × [-10, 2]`):
  1. Exact solid angle on a smooth flat boundary face is `2π` (`winding = 0.5`), so `abs(_solid_angle_winding_number(q_mid, ...)) > 0.5` (`line 1352`) flips randomly on `±1e-16` floating-point rounding.
  2. Under rigid `SE(3)` rotation + `1000–3000 mm` translation, the two coplanar triangles sharing the face diagonal tilt by `~1e-13` relative to the ray, producing spurious mid-chord diagonal hits `t` and arbitrary sub-interval engagement lengths (`0.0` up to `8.0 mm`).
- **Dual-Runtime Reproducer (`.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  - `FixationPinSpec("P_GRAZE", (0.0, -2.0, 2.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0)` on box `[-20, 20] × [0, 10] × [-10, 2]` (`min_bone_engagement_mm = 5.0 mm`):
    - Origin pose: `status='FAIL'`, `min_bone_engagement_mm = 0.0 mm`.
    - Across `20` random `SE(3) 3000 mm` poses (`seeds 1..20`): produces **12 distinct engagement values** (`0.0, 0.17, 0.854, 1.321, 1.715, 3.487, 5.825, 6.479, 6.515, 6.791, 7.594, 8.0 mm`) and flips **`8/20` poses to `PASS`**.
- **Required Fix:** Enforce conservative interior bone containment (`winding >= 0.5 + 1e-6` AND point-to-bone-surface distance along the engaged segment `>= pin_radius_mm` or `>= _BOUNDARY_SURFACE_EPS_MM = 1e-7 * max(1.0, scale)`—matching `ivn/guide.py:1055-1071`'s conservative grazed-boundary rejection so boundary-grazing trajectories consistently fail closed with `0.0 mm` across all `SE(3)` poses).

---

## 3. Non-Blocking Findings (`P2`: 2, `P3`: 1)

### `P2-1` ([fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L171-L173), [fixation_pin_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/slicer/ImplantVN/ImplantVNLib/logic/fixation_pin_step.py#L99-L101)) — `NFC`-Only Duplicate-ID Normalization Misses `NFKC`, Unicode-Dash, Case-Fold, and IPA-Confusable Collisions

- **Dual-Runtime Repro:** `_norm_id_key` / `_norm_key` uses only `unicodedata.normalize("NFC", identifier)`. All `9/9` collision pairs pass `evaluate_fixation_pin_qc` and `fixation_pin_diagnostics` as `2` distinct pins (`status="PASS", n_pins=2`):
  - Case collisions: `('PIN_1', 'pin_1')`, `('Chốt_1', 'chốt_1')` (unsafe for case-insensitive Windows exports/tables per `ENVIRONMENT.md` §2.1).
  - Unicode dashes: `('PIN-1', 'PIN\u20101')`, `('PIN-1', 'PIN\u20131')`, `('PIN-1', 'PIN\u22121')`.
  - `NFKC` compatibility equivalents: `('PIN_1', 'ＰＩＮ_１')`, `('PIN_1', 'PIN_¹')`, `('fix_1', '\ufb01x_1')`.
  - IPA/Latin confusables: `('pin_g1', 'pin_\u02611')`.
- **Required Fix:** Normalize duplicate-detection keys in both modules via confusable mapping (`ivn.phi_f06_guard._CONFUSABLE_MAP` + `_DASH_MAP`) -> `unicodedata.normalize("NFKC", ...)` -> `unicodedata.normalize("NFC", ...)` -> `.casefold().replace("i\u0307", "i")` across `pins`, `planned_implants`, `vital_structures`, and `FixationPinPairMeasurement`.

---

### `P2-2` ([fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L1208-L1217), [fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L1965-L1970)) — High-Aspect-Ratio Sliver Triangles Pass Mesh Gate and Flip Skive Verdict `20/20` Poses Under `SE(3) 5000 mm`

- **Dual-Runtime Repro:** `_validate_closed_bone_mesh` checks `twice_area <= 2.0 * 1e-12` (`area <= 1e-12 mm²`) without checking minimum triangle altitude (`twice_area / max_edge`). A conformal watertight box with a needle triangle on `y = 0` (`base = 60 mm, altitude = 1e-5 mm, area = 3e-4 mm²`) passes at origin (`status="PASS", skive=0.0°` with `max_entry_skive_angle_deg=0.0`), while `SE(3) 5000 mm` perturbs the sliver unit normal by `2.198e-6 deg >> _boundary_tol(0.0) = 1e-9 deg`, flipping **`20/20` poses to `FAIL ('ENTRY_SKIVE_ANGLE_EXCEEDED',)`**.
- **Required Fix:** Reject extreme aspect-ratio sliver triangles in `_validate_closed_bone_mesh` (e.g., minimum altitude `twice_area / max_edge <= 1e-6 * max(1.0, scale)` -> `_MeshTopologyInvalid("SLIVER_TRIANGLE")`) or scale-weight skive tolerance by local facet altitude conditioning.

---

### `P3-1` ([fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L365-L389), [fixation_pin_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2145/ivn/fixation_pin_qc.py#L588-L633)) — `VitalPolylineObstacleSpec` Accepts Zero-Length Degenerate Polylines

- **Dual-Runtime Repro:** Unlike `PlannedImplantObstacleSpec` (which rejects `seg_len <= 1e-9 mm`), `VitalPolylineObstacleSpec("IAN_ZERO", "ian_canal", ((0.0, 5.0, -11.0),) * 3, 1.5)` constructs cleanly (`total arc length = 0.0 mm`) and evaluates to `status="PASS"` in both modules.
- **Required Fix:** Validate in `_validate_vital_obstacle_raw` and `fixation_pin_diagnostics` that total polyline arc length `sum(||pts[i+1] - pts[i]||) > 1e-9 mm` (raising `FixationPinError` / `FixationPinStepError` on degenerate zero-length curves).

---

## 4. Verification Tier & Audit Limits

- **Verification tier:** `local macOS synthetic + real_lower/real_upper smoke; NOT clinical validation`.
- Executed headless on macOS ARM64 (`.venv` Python `3.14.6` / NumPy `2.5.5` and headless `PythonSlicer` `3.9.10` / NumPy `1.26.4`); no Slicer GUI launched, no Windows clinic workstation validation, and no clinician approval (`evidence_tier="ESTIMATED"`, `review_mode="draft_ai"`, `requires_doctor_confirmation=True`).

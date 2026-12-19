# Independent audit — S3-WIRE-4 AI anatomy / canal / sinus UI

**VERDICT: PASS (0 P0, 0 P1)**

## Scope and checkout

- Audited `ca4c657fc983fdee4f785c95112d96dc337abe17` (`ca4c657f`), the requested HEAD.
- Compared with `c89d7d09`: exactly `slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py`, `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py`, and `tests/test_s3_wire_4_ai_anatomy_canal_sinus_ui.py` changed. No changes to `main_shell.py`, `ivn/*`, or `tests/contracts/*`; worktree was clean before writing this report. `git diff --check` passed.
- The independent scope review checked the existing BSR dossiers `x/kb/K2_canal_dossier.md` and `x/kb/K5_sinus_graft_bone_dossier.md`, plus OSS implementation `opensource/dentistry-implant-planner/dentistry/ridge.py`. This WP wires existing extractors/simulators into UI; it does not change those algorithms.

## Findings

### P1 — Canal AI extraction blocks on the required real-lower bundle

With `PythonSlicer 3.9.10`, `CanalPanel.extract_ai_canal()` on `real_lower` returns `BLOCKED`: the canal component bounding box is **5,971,680 voxels**, above the extractor's default `max_bbox_voxels=4,000,000`. The panel calls the extractor without overriding this limit ([canal_panel.py](/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-S3-WIRE-4/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py:982), [ai_anatomy_extractors.py](/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-S3-WIRE-4/ivn/ai_anatomy_extractors.py:1557)). Retrying the pure extractor with a 7,000,000-voxel limit returned two draft canals in 2.72 s, showing the local sample is processable with a different limit; the shipped panel path still blocks. This is the outstanding P1.

The `real_upper` bundle is ineligible for the mandibular-only canal panel, so its panel method returns `BLOCKED` by the existing pathway/edit gate; the backend extractor itself returned two draft canals when called directly on that bundle. The sinus panel returned `UNKNOWN` for `real_lower` because it is a mandible case. For `real_upper`, after the existing seeded sinus segmentation step, the panel method returned a draft profile with **0/1 measured stations**, `min_rbh_mm=None`, and `no_subantral_bone_detected`; it did not invent an RBH value. These are safe fail-closed/unsupported outcomes, but they do not remedy the real-lower canal failure.

## Checks that passed

- Focused suite, run sequentially with the requested `PYTHONPATH` and no xdist: **58 passed in 9.83s**.
- Re-run under the supplied `PythonSlicer 3.9.10` and sample-bundle environment: **58 passed in 17.09s**.
- `scripts/check_portability.py`: **0 portability violations**.
- `scripts/check_windows_readiness.py --strict`: **369 files, 0 findings**.
- Python 3.9 AST parse passed for both panels and the audit test; zero bare `except` handlers and no coordinate `* -1` in the panels.
- Source scan found no hardcoded host paths or PHI tokens in either production panel. The test's synthetic path/name is a sanitizer input; assertions verify it is not rendered.
- Tests cover draft-only behavior (no CS-2 auto-approval), explicit clinician confirmation, apply rollback on MRML faults, UNKNOWN/empty warning retention, and standard/crestal/lateral RBH badges and thresholds. PythonQt property- and method-style access and ctk default-collapsed behavior are covered by fakes; a full embedded Slicer Qt click-through was not run.

## Exact commands and results

```text
PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_wire_4_ai_anatomy_canal_sinus_ui.py tests/test_s3_ai_10*.py tests/test_s3_dod4*.py
58 passed in 9.83s

/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.

/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py --strict
Windows readiness: 369 files, 0 findings (strict)

LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts:/Users/dinhphuhuy/.cache/uv/archive-v0/_EbTQQIrKCDbDSUz:/Users/dinhphuhuy/.cache/uv/archive-v0/d6hExLYHlrdyLeTZ:/Users/dinhphuhuy/.cache/uv/archive-v0/1WCQ5UVKNI5IBNJ5:/Users/dinhphuhuy/.cache/uv/archive-v0/TkI_V-tGLR3v_T2S:/Users/dinhphuhuy/.cache/uv/archive-v0/t2QNJfHKc6xwmbBJ:/Users/dinhphuhuy/.cache/uv/archive-v0/QcOwJlvHPmwdhnou:/Users/dinhphuhuy/.cache/uv/archive-v0/I4kj68EmG9q9DnEa" /Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer -m pytest -o addopts='' -q tests/test_s3_wire_4_ai_anatomy_canal_sinus_ui.py tests/test_s3_ai_10*.py tests/test_s3_dod4*.py
58 passed in 17.09s
```

Verification level: PythonSlicer 3.9.10 loaded and exercised both local bundles through the panel methods using test Qt/MRML doubles; the upper sinus path used a seeded `sinus_step` mask. The real-lower canal panel failure is reported above. No full embedded Slicer GUI click-through or clinical acceptance is claimed.

## R2 delta re-audit — `ca4c657f..55f77dca`

**R2 VERDICT: PASS (0 P0, 0 P1).** This re-audit supersedes the prior P1 finding above for HEAD `55f77dcaea7875e8e5db35eac5a92ff9aa32542d`.

- Delta scope is exactly `slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py` and `tests/test_s3_wire_4_ai_anatomy_canal_sinus_ui.py`; no delta edits to `main_shell.py`, `ivn/*`, or `tests/contracts/*`. `git diff --check ca4c657f..HEAD` passed.
- The panel now passes `_CANAL_AI_MAX_BBOX_VOXELS = 16_000_000` to the extractor. The added regression test verifies a ~6.22M-voxel synthetic bbox succeeds, a ~17.15M-voxel bbox returns no report and displays `BLOCKED` with `max_bbox_voxels=16000000`, and the configured `real_lower` bundle returns **2 draft canals**, with no approval.
- Focused suite under the shared `.venv` (Python 3.14.6): **59 passed in 12.80s**. `ivn.__file__` resolved inside this worktree.
- Focused suite under `PythonSlicer 3.9.10` with the provided UTF-8 and demo-bundle environment: **59 passed in 25.77s**. `ivn.__file__` resolved inside this worktree.
- The targeted bbox / real-lower regression passed separately in `.venv` (**1 passed in 6.90s**) and `PythonSlicer 3.9.10` (**1 passed in 13.83s**). Each run covered both the real-lower two-canal draft assertion and the oversized fail-closed assertion.
- Only this audit report was written during the re-audit; no source or test files were modified.

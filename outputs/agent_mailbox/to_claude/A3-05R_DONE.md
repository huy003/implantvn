# A3-05R DONE — Carbon adversarial cross-review of A3-05 (PASS)
- Verdict: **PASS** | Branch: `wp/A3-05` (`73a1bfe`, re-check `e66eca2..73a1bfe`) | Model/Role: `Carbon / pro` | Verification: `synthetic/unit`
- Remaining blockers: **0** (all 3 blockers + 1 should-fix from round 1 fixed cleanly at `73a1bfe`; zero untracked files).
- Contract & diff audit: strictly 4 allowed files (`ivn/bite.py`, `tests/test_bite_extra.py`, `tests/contracts/test_wp07c_bite.py`, `A3-05_DONE.md` 14L); `test_wp07c_bite.py` ONLY removed `_XFAIL_A3_05` (-25L, 0 assertion edits); `ivn/reg.py` untouched.
- Architecture & hygiene: reuses `ivn.frames`, `ivn.mesh_qc`, `ivn.reg`, `ivn.crown`; 0 public numeric constants (`THAM_SO_MO` in `BiteConfig`), `review_status="draft_ai"`, `frame="CBCT_LPS"`, 0 inline `* -1` flips, 0 `phantom_bite` imports.
- Adversarial probes (single-arch & tiny overlap): `upper_only_bite` & `lower_only_bite` (normal & `LOOSE_RES` 5/10 mm), `insufficient_overlap` (`s=24,777,999`), and `single_tooth_patch` all fail closed (`passed=False`).
- Adversarial probes (scale): `1.15x/0.85x/1.06x/0.94x/1.04x/0.96x` isotropic and `(1.12,1,1)/(1,1.12,1)/(1,1,1.12)` anisotropic on lower & bite all fail closed (`passed=False`) even under `LOOSE_RES`.
- Adversarial probes (mirror `det=-1`): `reflect_upper` (`s=0,1,23,889`, `LOOSE_RES`/`VERY_LOOSE`), `reflect_bite` (both `det_u=det_l=-1`), and 3-anchor planar `reflect_lower` (`s=61`) all fail closed with `det=-1.0` & rigid returned matrices.
- Shifted world & unseen seeds: `(+500,-400,+300)` & `(-600,+450,-350)` mm rotated world frames (bilateral+unilateral) pass with `lTRE<=1.32e-13` mm, `clr=0.250000` mm; noisy unseen seeds `777,888,999` pass (`lTRE=0.028–0.105` mm); object/list bool inputs raise `BiteError`.
- Pytest (main venv): `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q tests/contracts/test_wp07c_bite.py tests/test_bite_extra.py` -> `73 passed in 133.85s (0:02:13)`.
- Portability & Py3.9: `scripts/check_portability.py ivn/bite.py` -> `OK: 0 portability violations found.`; `scripts/test_py39.py` (Py3.9.6 + numpy 1.26.4) -> `73 passed in 142.37s (0:02:22)`.
TIẾP: Claude review & merge wp/A3-05.

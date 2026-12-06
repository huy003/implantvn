# A3-05 DONE — FIX cross-platform global pose robustness in `ivn/bite.py`
- Branch: `wp/A3-05` | Model/Role: `Neon / inherit` | Verification: `synthetic/unit + real Py3.9/numpy 1.26.4 on Mac` (chưa ca thật)
- Files: `ivn/bite.py`, `tests/test_bite_extra.py`, `outputs/agent_mailbox/to_claude/A3-05_DONE.md` (không sửa contract/`BiteConfig`/`ivn/reg.py`)
- Root cause (`seed=2` Linux aarch64): (1) 4608/6936 (66%) `_dense_surface_samples` were exact-duplicate shared-edge midpoints with conflicting triangle normals (`dot` down to `0.615`), flipping `cKDTree` normal gating across BLAS/face order (`sc 46.72->46.22`); (2) only `chosen[7]` (last slot of 8) converged while `chosen[0]` trapped in 1-tooth local min (`u_res=2.75, l_res=2.08, p95=6.5, u_ov=0.22`) under narrow `4 mm` ICP; (3) unstable `np.argpartition` on 17/50 tied PPF refs + flat-triangle crease limit cycle (`~1.1e-3 mm` perm drift) in `_icp_tri_refine`.
- Fix: unique edge-deduplicated `_dense_surface_samples` (area-weighted normals), canonical tie-broken `_fps_indices`, circular alpha-NMS + stable `np.lexsort`/`kind="stable"` PPF (`a_bins=12, N_ref=65`), dual-scale (`2.0/4.5 mm`) coarse scoring, wider `(8,4,2,1) mm` 2-stage KD-ICP funnel (14 coarse -> 3 fine -> competitive Tri-ICP) + automatic half-bin-shifted Pass-2 fallback, edge-continuous monotone damped `_icp_tri_refine`.
| Kiểm tra hình học & A3-05 FIX (`CBCT_LPS`) | Yêu cầu / Đáp án giải tích | Đo được | Trạng thái |
|---|---|---|---|
| Clean 5 poses / Shifted `(+500,-400,+300)` / Gap `1.5/0.25/0` | `TRE≤0.25`, `clr=exact` | `u/l_res≤1.7e-14`, `lTRE<1e-6`, `clr=exact` | PASS |
| Noisy `0.15 mm` bilat sweep `0–39` (+ extra `40–99`) | `40/40 passed`, `lTRE≤0.40` | `40/40` (`44.95s`, max `0.0712` mm); `60/60` (`40–99`, max `0.0798` mm) | PASS |
| `1e-9 mm` noise + random vert/face perm (`s=2,3,0,18` + adv) | Same `passed`, `ΔlTRE≤1e-3` | `100%` match, max `ΔlTRE=3.93e-10 mm` (`VECLIB/OPENBLAS=1` PASS) | PASS |
| A3-05R adversarial (`refl_u/l/b/3anc`, `1.06/0.94/aniso`, bool) | Fail closed (`det=-1` / `scale=None`) | `100%` intact (`det=-1/-1`, `scale=None`, `0` regressions) | PASS |
- Portability/AST/Targeted: `check_portability.py ivn/bite.py` `0` violations, Py3.9 AST OK; `pytest -q tests/contracts/test_wp07c_bite.py tests/test_bite_extra.py` -> `80 passed in 326.88s (0:05:26)` (0 failed, 0 xfailed, 0 warnings).
- Full pytest: `PYTHONPATH=. python -m pytest -q` -> `1305 passed, 22 xfailed in 396.34s (0:06:36)` (chỉ 22 xfail `test_wp02_pano.py`).
- Py3.9 full: `PYTHONPATH=. python scripts/test_py39.py` -> `1370 passed, 22 xfailed, 14 warnings in 469.19s (0:07:49)` (Py3.9.6 + numpy 1.26.4 + scipy 1.13.1 + pydicom 2.4.4).
TIẾP: Carbon kiểm A3-05R2.

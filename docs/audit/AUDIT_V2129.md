VERDICT: PASS
P0 / P1 / P2 / P3 = 0 / 0 / 2 / 0
Audited commit SHA: 20c7091 (20c7091afa843ba37e9e1867b742e5d60d3a4328)
Main base SHA: a698c91 (a698c915fce69d04496550e0a3b2b0ac3c351c5d)

# AUDIT-V2129 — Independent Adversarial Audit (`Carbon High` vs `Neon Extra`)
- **Scope & Gates:** Exact 3 allowed files (`ivn/crown.py`, `tests/test_v2_129_crown_selfint_edge_contact_se3_astra_hotfix.py`, `outputs/agent_mailbox/to_claude/V2-129_DONE.md`), `0` `tests/contracts/` edits, `0` legacy ortho branding, clean `git merge-tree --write-tree main HEAD`, `AST_39_OK`, `check_portability.py` (`0`), `check_windows_readiness.py` (`270 files, 0`), `check_wp_gate.py --wp V2-129 --base main` (`OK`).
- **Pytest (`.venv 3.14.6`, `-q -n 1 --tb=short -p no:cacheprovider`):** `199 passed, 0 failed` (`test_v2_129*`, `contracts/test_wp08_crown.py`, `test_crown_extra.py`, `test_v2_88*`).
- **Dual-Runtime Import Isolation:** Both `.venv 3.14.6` (NumPy 2.5.5) & headless `PythonSlicer 3.9.10` (NumPy 1.26.4) resolved `ivn.__file__` strictly inside `AUDIT-V2129/ivn/__init__.py`.

## Astra `XA_CORE_GEO3_ASTRA.md` Crown Closures (3.14.6 / PythonSlicer 3.9.10)
- **#14 (P1 — CLOSED):** Folded box `v[6]=[0.1,0.2,-1.5]` (`5` self-int pairs) rejected across crown/other/`pose((17,31,53))+1000mm`; flat coplanar fold, micro-pokes `1e-5..1e-8 mm`, unwelded STL soup, crossing boxes & coplanar-touching boxes all raise `CrownError` in both runtimes.
- **#16 (P2 — CLOSED):** Touching tetrahedra (`slope=5e-7, 1e-8, 1e-9, 1e-10, 0.0`), 20x random `SE(3)+1000mm`, 100x asymmetric crossing, micro-gaps `+1e-6/+1e-7`, micro-pens `-1e-6..-1e-8` -> exact `0.0`/exact signed depths in both runtimes (`0` indeterminate-penetration failures).
- **#17 (P2 — CLOSED):** Astra `0.002x0.002` penetrating patch `tol=0`: `4.000000001e-6 / 3.999999995e-6 / 4.000000000e-6 mm^2` (orig / fan / `SE(3)+1000mm`) in both runtimes; wide T-tooth `tol=0` exact `4.000000e-6 mm^2`.
- **#18 (P2 — CLOSED):** `ConvexHull` Euclidean diameter (`3.4641 mm` for `[-1,1]^3`) gives `0` admission flips under `pose((0,0,45))+1000mm` across `[0.1,2.5], [2.5,4.0], [0.1,3.46], [0.1,3.47], [3.46,5.0], [3.47,5.0]` in both runtimes.
- **#22 (P3 — CLOSED):** Tied witness equivariance `< 2e-13 mm` on Astra box gap (15 poses `1.14e-13 / 1.71e-13`), tied box penetration (10 poses `1.61e-13 / 1.15e-13`), wedge-ridge penetration (10 poses `1.30e-13 / 1.63e-13`).
- **8x9x7 Crown & Real Cases:** `generate_virtual_crown` `vol=446.286143`, `SE(3)+1000mm` max err `1.14e-13 / 0.0`, `32.5 ms / 195.0 ms`; `real_lower` & `real_upper` contact `d=0.200000`, `area=1.161698`, `witness_drift=0.0` in both runtimes.

## Non-Blocking Residual Findings (`2 P2`)
1. **P2-1 (`ivn/crown.py:401-438`, `_validate_closed_outward_mesh`):** Strictly-nested disjoint outward genus-0 shells (`[-2,2]^3 U [-0.5,0.5]^3`, `0` crossings, interior `winding=+2`) are accepted; against `[-0.2,0.2]^3` penetration reports `-0.30` instead of `-1.80` (`penetrating=True` still holds). Fix: reject any shell component with sample `winding > 0.5` inside another component.
2. **P2-2 (`ivn/crown.py:2125-2172`, `_compute_contact_area_mm2` `tol > 0`):** On a wide `10x10` flat roof at `z=0.005` (`0.004 mm` above `tol=0.001`) with a `0.002x0.002` post hovering at `z=+0.0005` (`sd=+0.0005 <= tol`), `_CONTACT_MAX_ACTIVE_TRIS=32768` saturates and `np.argpartition` drops the post (`orig_area=0.0`, fan `1.46e-4 / 1.58e-4`, NumPy tie-order drift; `tol=0` and penetrating exact solid-overlap floor stay intact). Fix: prioritize closest-witness leaves & deterministic tie-breaks.

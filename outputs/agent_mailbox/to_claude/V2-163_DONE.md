# V2-163 DONE — Immediate All-on-X Provisional Denture-Conversion Pick-Up Cylinder QC (BSP-M7-16)
BASE_SHA: 34ed38875ab3dada90ee68eaa36bb67b52f91376
BRANCH: team/V2-163
FILES: ivn/provisional_pickup_qc.py, slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py, tests/test_v2_163_provisional_pickup_cylinder_qc.py, outputs/agent_mailbox/to_claude/V2-163_DONE.md (4 NEW files, 0 existing edits, 0 contracts edits, 0 legacy ortho branding)
BSR_READ: docs/knowledge/K18.md (BSP!0x140b13140/0x140df85f0 cylinder/sleeve geometry, SP!0x1400036c0 minimal wall thickness), docs/knowledge/K14.md (BSP!0x1407c15d0 abutment/cylinder height fields), docs/knowledge/K24.md (screw-channel emergence vs occlusal axis).
OSS_READ: opensource/Dental-CBCT-Viewer/src/core/safety.ts (3D segment-to-segment cylinder clearance), opensource/DentCraft/crates/dentcraft-design/src/axis.rs & margin_overhang.rs (axis projection & overhang conventions), ivn/phi_f06_guard.py (canonical zero-echo guard).
BSR_VS_OSS: Adopted exact closed-form 3D tilted-rim opposing occlusal clearance (-dot(delta,u_occ) - r*||axis x u_occ||), buccolingual acrylic wall projection (half_width - r - h*|dot(axis, labial_perp)|), cross-product-stabilized 3D segment-to-segment inter-cylinder clearance, and Kahan atan2 labial emergence angle with zero hardcoded clinical defaults (all restorative limits caller-supplied).
GENERALIZATION: Arbitrary 1..64 multi-unit pick-up cylinders on mandibular or maxillary arches under full SE(3) 1000 mm invariance (<1e-11), 24x permutation invariance, scale-aware ULP boundary stability, 1e200/1e-320 scaled-norm axis safety, NFC/NFD/NFKC/casefold duplicate rejection, and module-load-bound ivn.phi_f06_guard reuse (0 duplicated regexes) immune to post-import monkeypatching, EvilStr keys, and @property shadowing.
REAL_CASES: Verified real_lower & real_upper via ImplantVNLib.logic.real_sample.get_real_bundle on BOTH .venv Python 3.14.6 (pytest) and headless PythonSlicer 3.9.10 (ivn.__file__ inside V2-163, PASS, ReviewGraph immutable, allow_nan=False).
CHECKS:
- pytest (3.14.6): 15 passed, 0 failed, 0 skipped (tests/test_v2_163_provisional_pickup_cylinder_qc.py)
- PythonSlicer (3.9.10): PYTHONSLICER_39_OK (real_lower + real_upper + 1e200/1e-320 + Vietnamese + ReviewGraph immutability)
- Static gates: AST_39_OK, check_portability 0 violations, check_windows_readiness 0 findings, check_wp_gate V2-163 OK

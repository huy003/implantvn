from __future__ import annotations

from pathlib import Path

from scripts.check_wp_gate import validate_wp_gate


def _write_done(repo: Path, wp: str, body: str) -> None:
    p = repo / "outputs" / "agent_mailbox" / "to_claude" / f"{wp}_DONE.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body.strip() + "\n", encoding="utf-8")


def test_blocks_hemisphere_mock_and_missing_real_cases(tmp_path: Path) -> None:
    _write_done(
        tmp_path,
        "A11-99",
        """
# A11-99 DONE
BSR_READ: BSP!0x140df77c0, x/kb/K3_guide_dossier.md
OSS_READ: DentCraft/crates/dentcraft-mesh/src/bvh.rs
BSR_VS_OSS: Kept BSR voxel rules with DentCraft BVH bounds
REAL_CASES: hai IOS ban cau giai tich passed Qt mock
""",
    )
    ok, errs = validate_wp_gate(
        tmp_path, "A11-99", changed_files=["slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py"]
    )
    assert not ok
    assert any("real_lower" in e for e in errs)
    assert any("synthetic-only" in e or "analytic hemispheres" in e for e in errs)


def test_blocks_cxm_without_3layer_exhausted_proof(tmp_path: Path) -> None:
    doc = tmp_path / "docs" / "research" / "R-99.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("narrowCurved detail [CXM]\n", encoding="utf-8")
    _write_done(
        tmp_path,
        "R-99",
        """
# R-99 DONE
BSR_READ: x/tech/functions.sqlite BSP!0x140b532d0
OSS_READ: Dental-CBCT-Viewer/src/core/guideGeom.ts
BSR_VS_OSS: DentCraft BVH bounds prevent missed self-intersections
CXM_EXHAUSTED: khong doc them duoc trong WP nay
""",
    )
    ok, errs = validate_wp_gate(tmp_path, "R-99", changed_files=["docs/research/R-99.md"])
    assert not ok
    assert any("CXM_EXHAUSTED" in e for e in errs)


def test_passes_complete_ui_and_algo_evidence(tmp_path: Path) -> None:
    _write_done(
        tmp_path,
        "A11-26",
        """
# A11-26 DONE
BSR_READ: BSP!0x140df77c0, BSP_CAD.dll!0x18013ec50
OSS_READ: DentCraft/crates/dentcraft-mesh/src/bvh.rs, CrownBench/evaluators.py
BSR_VS_OSS: Adopted DentCraft edge/vertex projection to eliminate oblique wall overestimate
REAL_CASES: PythonSlicer real_lower PASS (STL 14132 faces), real_upper PASS (STL 17892 faces)
""",
    )
    ok, errs = validate_wp_gate(
        tmp_path,
        "A11-26",
        changed_files=[
            "ivn/guide_body.py",
            "slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py",
        ],
    )
    assert ok, errs

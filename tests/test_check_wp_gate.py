from __future__ import annotations

import json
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


def test_exempts_pure_infra_modules_from_fake_bsr_checklist(tmp_path: Path) -> None:
    _write_done(
        tmp_path,
        "A11-98",
        """
# A11-98 DONE
Fixed currency rounding and report guard placeholder formatting. pytest 42 passed.
""",
    )
    ok, errs = validate_wp_gate(
        tmp_path, "A11-98", changed_files=["ivn/cost.py", "ivn/report_guard.py"]
    )
    assert ok, errs


def test_blocks_missing_generalization_on_algo_changes(tmp_path: Path) -> None:
    _write_done(
        tmp_path,
        "A11-97",
        """
# A11-97 DONE
BSR_READ: BSP!0x140df77c0
OSS_READ: DentCraft/crates/dentcraft-mesh/src/bvh.rs
BSR_VS_OSS: Edge projection for thin wall thickness
REAL_CASES: PythonSlicer bench real_lower PASS 2.59mm, real_upper PASS 2.60mm
""",
    )
    ok, errs = validate_wp_gate(tmp_path, "A11-97", changed_files=["ivn/guide_body.py"])
    assert not ok
    assert any("GENERALIZATION" in e for e in errs)


def test_requires_tracker_update_for_research_wp(tmp_path: Path) -> None:
    tracker = tmp_path / "docs" / "research" / "BSR_OSS_EXHAUSTION_TRACKER.json"
    tracker.parent.mkdir(parents=True, exist_ok=True)
    tracker.write_text(
        json.dumps({"items": [{"id": "BSR-SINUS-GRAFT", "status": "OPEN"}]}),
        encoding="utf-8",
    )
    _write_done(
        tmp_path,
        "R-08",
        """
# R-08 DONE
BSR_READ: x/tech/functions.sqlite Maxill/Antrum
OSS_READ: dentistry-implant-planner/dentistry/ridge.py
BSR_VS_OSS: Kept ridge.py socket rule with BSR sinus bounds
TRACKER_IDS: BSR-SINUS-GRAFT
""",
    )
    ok, errs = validate_wp_gate(tmp_path, "R-08", changed_files=["docs/research/R-08.md"])
    assert not ok
    assert any("still has status 'OPEN'" in e for e in errs)

    tracker.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "BSR-SINUS-GRAFT",
                        "status": "DECODED_L3",
                        "evidence_doc": "docs/research/R-08.md",
                        "decision": "HYBRID",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ok2, errs2 = validate_wp_gate(tmp_path, "R-08", changed_files=["docs/research/R-08.md"])
    assert ok2, errs2


def test_passes_complete_ui_and_algo_evidence(tmp_path: Path) -> None:
    _write_done(
        tmp_path,
        "A11-26",
        """
# A11-26 DONE
BSR_READ: BSP!0x140df77c0, BSP_CAD.dll!0x18013ec50
OSS_READ: DentCraft/crates/dentcraft-mesh/src/bvh.rs, CrownBench/evaluators.py
BSR_VS_OSS: Adopted DentCraft edge/vertex projection to eliminate oblique wall overestimate
GENERALIZATION: Analytic 2.59mm thin box + 64 random rigid poses + 255-face 1e-6mm probe PASS
REAL_CASES: PythonSlicer bench real_lower PASS (STL 14132 faces), real_upper PASS (STL 17892 faces)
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

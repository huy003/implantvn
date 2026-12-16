"""Full-chain E2E integration tests for ImplantVN Demo V1 (F01-F14).

100% SYNTHETIC — NO patient data.
All clinical thresholds, search grids, price catalogs, and tolerances in this test
are explicit SYNTHETIC TEST INPUTS (not clinical defaults).

Full pipeline covered across R46 (mandibular molar + canal + GBR), R16 (maxillary
sinus + thickened mucosa + lateral sinus lift), and an adversarial mirrored-bite
fail-closed stop:
  1. F02 (`ivn.pano`): synthetic curved arch phantom (`phantom_arch`) ->
     `fit_arch_curve` -> `render_panoramic` -> `assign_fdi_numbers`, verifying
     zero L/R flip, `review_status == "draft_ai"`, and missing FDI discovery
     (`46` for R46, `16` for R16).
  2. F07 (`ivn.reg` + `ivn.bite`):
     - `register_ios_to_cbct` on synthetic IOS+CBCT (`phantom_ios` DICOMS + mesh),
       verifying `gate.passed is True`, `SE(3)` rigidity, and held-out TRE.
     - `align_bite` on synthetic upper/lower/bite meshes (`phantom_bite`) registered
       into `CaseStore`, verifying `passed is True`, `SE(3)` rigidity, and valid
       `occlusal_clearance_mm` / `interpenetration_mm`.
  3. Pre-planning fail-closed pipeline gate: if `pano`, `reg`, or `bite` fails
     (e.g. mirrored bite `det_rotation_bite == -1.0`), aborts fail-closed BEFORE
     planning, decision, KB recording, or PDF generation (`ReviewGraph.can_render()`
     remains `False` and no passing/approved PDF is written).
  4. F01/F05/F09/F11/F12/F13/F14: `CaseStore` ingestion (`tmp_path`), `plan_candidates`
     using `fdi_detected` discovered by `ivn.pano`, planner <-> `ivn.decision.adapter`
     metric parity, `decide`, `ivn.options` + `ReviewGraph` approval gates + `ivn.cost`,
     `KnowledgeBase.for_case` + `kb.verify()`, `scripts/ekb_report.py` subprocess,
     `ivn.explain` + `ivn.report_guard`, and Vietnamese PDF via `ivn.report_pdf`.
  5. Strict binary PDF verification via shared `/Length`-aware `parse_pdf_objects` /
     `extract_pdf_stream` from `tests/test_report_pdf.py`: verifies `%PDF-`/`%%EOF`,
     missing FDI code in extracted PDF matches `pano_result.target_site_fdi`, intact
     unsplit option codes, and 100% numeric grounding against source JSON.
"""
from __future__ import annotations

import ast
import csv
import json
import math
import os
import re
import struct
import subprocess
import sys
import warnings
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_report_pdf import extract_pdf_stream, parse_pdf_objects  # noqa: E402

from ivn.bite import BiteAlignmentResult, BiteConfig, align_bite  # noqa: E402
from ivn.bone_quality import FIXED_INDICATORS  # noqa: E402
from ivn.case_store import (  # noqa: E402
    CASE_SALT_FILENAME,
    CaseError,
    assert_purpose,
    case_knowledge_base_path,
    compute_original_name_hash,
    create_case,
    register_source,
    verify_integrity,
)
from ivn.catalog import CatalogItem, load_catalog  # noqa: E402
from ivn.cost import (  # noqa: E402
    load_price_catalog,
    present_options as cost_present_options,
    price_option,
)
from ivn.decision import (  # noqa: E402
    Candidate,
    Constraint,
    DecisionConfig,
    DecisionResult,
    ImplantPlan,
    Objective,
    decide,
)
from ivn.decision.adapter import (  # noqa: E402
    CANONICAL_METRIC_NAMES as ADAPTER_CANONICAL_METRIC_NAMES,
    AdapterMeasurementConfig,
    build_candidate,
)
from ivn.explain import explain_case  # noqa: E402
from ivn.frames import assert_rigid  # noqa: E402
from ivn.geom import phantom as P  # noqa: E402
from ivn.geom import phantom_arch as PA  # noqa: E402
from ivn.geom import phantom_bite as PB  # noqa: E402
from ivn.geom import phantom_ios as PI  # noqa: E402
from ivn.geom import phantom_sinus as PS  # noqa: E402
from ivn.geom.dicom_io import Volume, load_series  # noqa: E402
from ivn.geom.geometry import (  # noqa: E402
    Implant,
    planned_augmentation,
    rasterize_occupancy,
    width_deficit,
    width_profile,
)
from ivn.geom.grid import LabelMap  # noqa: E402
from ivn.fdi_assign import FdiAssignConfig  # noqa: E402
from ivn.knowledge import KnowledgeBase  # noqa: E402
from ivn.mesh_io import load_and_qc_mesh  # noqa: E402
from ivn.options import (  # noqa: E402
    NO_BEST_DISCLAIMER,
    OptionsError,
    build_option_presentation,
    export_approved_options_for_cost,
)
from ivn.pano import (  # noqa: E402
    ArchCurve,
    FdiNumberingResult,
    PanoConfig,
    PanoramicResult,
    assign_fdi_numbers,
    fit_arch_curve,
    render_panoramic,
)
from ivn.planner import (  # noqa: E402
    CANONICAL_METRIC_NAMES as PLANNER_CANONICAL_METRIC_NAMES,
    AnatomyMasks,
    CatalogMetadata,
    CostInputs,
    GraftScenario,
    MeasurementConfig,
    PlannerConfig,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    plan_candidates,
)
from ivn.plan_default import load_planning_presets, plan_default, planned_size_for_fdi  # noqa: E402
from ivn.reg import RegistrationConfig, RegistrationResult, register_ios_to_cbct  # noqa: E402
from ivn.report_guard import check_text as guard_check_text  # noqa: E402
from ivn.report_pdf import (  # noqa: E402
    AUGMENTATION_WATERMARK,
    REPORT_DISCLAIMER,
    ReportPDFError,
    generate_report_pdf_from_file,
)
from ivn.review import Artifact, ReviewError, ReviewGraph  # noqa: E402
from ivn.schema_validate import validate_case_file  # noqa: E402
from ivn.seg_runner import SegRunnerConfig, run_segmentation  # noqa: E402
from ivn.sinus import implant_sinus_protrusion_mm, residual_bone_height  # noqa: E402

REVIEWERS_JSON_PATH = REPO_ROOT / "config" / "reviewers.json"
SYNTHETIC_CATALOG_PATH = REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json"
EKB_REPORT_SCRIPT = REPO_ROOT / "scripts" / "ekb_report.py"

# ---------------------------------------------------------------------------
# Explicit SYNTHETIC TEST INPUTS (NOT clinical defaults)
# ---------------------------------------------------------------------------
SYNTH_REVIEWER = "SYNTHETIC-REVIEWER-1"
SYNTH_TODAY_ISO = "2026-12-05"
SYNTH_CREATED_AT = "2026-12-05T09:00:00Z"
SYNTH_APPROVED_AT = "2026-12-05T09:30:00Z"
SYNTH_FOLLOWUP_DATE = "2026-12-05"

SYNTH_MIN_WALL_MM = 1.0
SYNTH_ERROR_BUDGET_MM = 0.20
SYNTH_MIN_CANAL_CLR_EFF_MM = 2.0
SYNTH_MIN_WALL_EFF_MM = 0.25
SYNTH_MIN_CONTAINMENT_RATIO = 0.95
SYNTH_BUDGET_VND = 22_000_000

SYNTH_PANO_CONFIG = PanoConfig(
    min_control_points=5,
    curve_samples=512,
    pixel_spacing_s_mm=0.40,
    pixel_spacing_z_mm=0.40,
    slab_thickness_mm=16.0,
    slab_step_mm=0.50,
    z_min_mm=-24.0,
    z_max_mm=24.0,
    projection_mode="mip",
    min_tooth_voxels=25,
    min_confidence_threshold=0.60,
    missing_gap_ratio_threshold=1.55,
    midline_tolerance_mm=2.0,
    max_arch_offset_mm=8.0,
)

# Existing K20 benchmark geometry config. Used only for synthetic cases.
SYNTH_FDI_CONFIG = FdiAssignConfig(
    slot_centers_mm=(4.25, 11.75, 18.75, 26.0, 32.75, 41.0, 50.5, 59.25),
    pitch_sigma_mm=1.0,
    scale_grid=(0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25),
    missing_cost=3.0,
    reject_cost=6.0,
    prob_weight=0.0,
    prob_floor=1e-3,
    min_margin=1.0,
    prob_sum_tol=0.01,
    midline_tolerance_mm=0.5,
)

SYNTH_REG_CONFIG = RegistrationConfig(
    max_heldout_tre_mm=0.50,
    max_surface_rms_mm=0.50,
    min_icp_fitness=0.40,
    max_landmark_drift_mm=2.50,
    min_landmark_pairs=4,
    min_landmark_spread_ratio=0.10,
    max_scale_deviation=0.08,
    min_reference_teeth=4,
)

SYNTH_BITE_CONFIG = BiteConfig(
    max_upper_residual_mm=0.45,
    max_lower_residual_mm=0.45,
    max_upper_p95_residual_mm=0.80,
    max_lower_p95_residual_mm=0.80,
    min_overlap_ratio_upper=0.12,
    min_overlap_ratio_lower=0.12,
    inlier_distance_mm=0.80,
    max_scale_deviation=0.03,
    max_interpenetration_mm=0.50,
    min_unit_extent_mm=15.0,
    max_unit_extent_mm=200.0,
)

FORBIDDEN_OPTION_KEY_SUBSTRINGS = (
    "best",
    "recommended",
    "top_pick",
    "weight",
    "composite_score",
    "rank_score",
    "tốt nhất",
)

_FIXED_PDF_TEXTS_ALLOWLIST = frozenset({
    "HỒ SƠ CA DIBIX STUDIO — BÁO CÁO HỖ TRỢ QUYẾT ĐỊNH",
    REPORT_DISCLAIMER,
    AUGMENTATION_WATERMARK,
    "1. Hồ sơ ca & Cảnh báo sử dụng",
    "2. Số đo giải phẫu & Bề rộng sống hàm",
    "3. Đánh giá chất lượng xương định tính",
    "4. Kế hoạch Implant & Mô phỏng ghép xương",
    "5. Phương án Pareto & Chi phí tất định (VND)",
    "6. Giải thích & Tóm tắt hỗ trợ tư vấn",
})
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(-?\d{1,3}(?:\.\d{3})+(?=\s*(?:VND|đ)\b)|-?\d{1,3}(?:\.\d{3}){2,}|-?\d+(?:\.\d+)?)"
)


# K11b: analytic bound of the RBH lower-bound shortfall (2*||spacing||) / lift overshoot (4*rho = 2*||spacing||) of the default synthetic grid
_K11B_SPN = (0.30 ** 2 + 0.25 ** 2 + 0.40 ** 2) ** 0.5


class FullChainGateError(RuntimeError):
    """Raised fail-closed when F02 or F07 quality gates abort the pipeline before planning."""


@dataclass(frozen=True)
class _FullChainSpec:
    case_id: str
    arch_scenario: str
    bite_mode: str  # "clean_r46" | "noisy_r16" | "reflect_bite"
    src_patient_prefix: str
    seed: int


def _load_verified_synthetic_reviewer() -> str:
    payload = json.loads(REVIEWERS_JSON_PATH.read_text(encoding="utf-8"))
    reviewers = payload.get("reviewers", [])
    assert SYNTH_REVIEWER in reviewers, (
        f"Expected {SYNTH_REVIEWER!r} in {REVIEWERS_JSON_PATH}"
    )
    return SYNTH_REVIEWER


def _make_synthetic_price_catalog() -> dict[str, Any]:
    return {
        "version": "PRICE-SYNTH-E2E-2026",
        "currency": "VND",
        "valid_from": "2026-01-01",
        "valid_to": "2027-12-31",
        "items": {
            "SYNTH-3.0x10.0": 11_000_000,
            "SYNTH-3.5x8.5": 11_500_000,
            "SYNTH-4.0x3.5": 11_800_000,
            "SYNTH-4.0x6.0": 12_000_000,
            "SYNTH-4.0x8.5": 12_500_000,
            "SYNTH-4.0x10.0": 13_000_000,
            "SYNTH-4.0x11.5": 13_500_000,
            "SYNTH-4.5x10.0": 14_000_000,
            "SYNTH-5.0x10.0": 15_000_000,
            "abutment_std": 2_000_000,
            "crown_zirconia": 4_000_000,
            "gbr_membrane": 3_000_000,
            "sinus_lift_lateral_fee": 8_000_000,
            "bone_graft_per_0_5cc": 2_500_000,
        },
    }


def _make_catalog_meta() -> CatalogMetadata:
    return CatalogMetadata(
        catalog_id="SYNTH-CAT-E2E",
        version="2026.1-synth",
        approved_by=SYNTH_REVIEWER,
        source="config/catalogs/SYNTHETIC.json",
    )


def _make_measurement_cfg() -> MeasurementConfig:
    return MeasurementConfig(
        config_version="MEAS-SYNTH-E2E-1",
        approved_by=SYNTH_REVIEWER,
        min_wall_mm=SYNTH_MIN_WALL_MM,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        roi_padding_mm=15.0,
    )


def _make_cost_inputs(price_catalog: dict[str, Any]) -> CostInputs:
    return CostInputs(
        price_catalog=price_catalog,
        today_iso=SYNTH_TODAY_ISO,
        base_items=("abutment_std", "crown_zirconia"),
        graft_items_by_type={
            "gbr": ("gbr_membrane",),
            "sinus_lift_lateral": ("sinus_lift_lateral_fee",),
        },
    )


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _write_grayscale_png(path: Path, image: np.ndarray) -> Path:
    """Write a deterministic 8-bit grayscale PNG using stdlib zlib/struct only."""
    arr = np.asarray(image, dtype=np.float64)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi > lo:
        scaled = np.clip(np.round((arr - lo) * (255.0 / (hi - lo))), 0, 255).astype(np.uint8)
    else:
        scaled = np.zeros(arr.shape, dtype=np.uint8)
    h, w = scaled.shape
    raw_rows = b"".join(b"\x00" + scaled[r].tobytes() for r in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)
    return path


def _write_ascii_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, *, name: str) -> Path:
    lines = [
        "ply",
        "format ascii 1.0",
        f"comment 100% SYNTHETIC {name} - NOT patient data",
        f"element vertex {len(vertices)}",
        "property double x",
        "property double y",
        "property double z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for v in vertices:
        lines.append(f"{float(v[0]):.9f} {float(v[1]):.9f} {float(v[2]):.9f}")
    for f in faces:
        lines.append(f"3 {int(f[0])} {int(f[1])} {int(f[2])}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _create_case_with_consent(cases_root: Path, case_id: str) -> Path:
    case_dir = create_case(cases_root, case_id)
    with pytest.raises(CaseError):
        assert_purpose(case_dir, "synthetic_e2e")
    (case_dir / "consent_and_rights.json").write_text(
        json.dumps(
            {
                "case_id": case_id,
                "data_kind": "SYNTHETIC_PHANTOM",
                "purposes_allowed": ["internal_dev", "synthetic_e2e"],
                "revoked": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    assert_purpose(case_dir, "synthetic_e2e")
    salt_hex = (case_dir / CASE_SALT_FILENAME).read_text(encoding="utf-8").strip()
    assert len(salt_hex) == 64
    return case_dir


def _build_full_chain_review_graph() -> ReviewGraph:
    g = ReviewGraph()
    g.add(Artifact("pano_fdi", "pano"))
    g.add(Artifact("ios_registration", "registration"))
    g.add(Artifact("bite_alignment", "bite", depends_on=["ios_registration"]))
    g.add(
        Artifact(
            "segmentation_masks",
            "segmentation",
            depends_on=["pano_fdi", "bite_alignment"],
        )
    )
    g.add(
        Artifact(
            "implant_candidates",
            "decision_proposal",
            depends_on=["segmentation_masks"],
        )
    )
    g.add(
        Artifact(
            "approved_plan",
            "decision_approved",
            depends_on=["implant_candidates"],
        )
    )
    g.add(Artifact("report_bundle", "report", depends_on=["approved_plan"]))
    return g


def _run_f02_pano_stage(
    *,
    tmp_path: Path,
    case_dir: Path,
    arch_scenario: str,
    seed: int,
) -> tuple[ArchCurve, PanoramicResult, FdiNumberingResult, tuple[int, ...], dict[str, Any]]:
    """Run F02 (arch fit -> panoramic CPR -> FDI numbering), verify zero L/R flip, register source."""
    ph = PA.build_arch_phantom(scenario=arch_scenario, seed=seed)
    volume = ph["volume"]

    def synthetic_segmenter(vol, _device, _config):
        # This axial phantom has upper and lower teeth on opposite sides of its occlusal plane.
        z_mm = vol.affine[2, 3] + vol.affine[2, 2] * np.arange(vol.data.shape[0])
        jaw_labels = np.where(z_mm > ph["z_shift_mm"], np.uint8(3), np.uint8(4))
        return ph["teeth_mask"].data * jaw_labels[:, None, None]

    segmentation = run_segmentation(
        volume,
        SegRunnerConfig(
            device="cpu", backend="nnunet_cli", cache_dir=tmp_path / "segmentation-cache",
            model_version="synthetic-arch",
        ),
        runner_fn=synthetic_segmenter,
    )
    arch = fit_arch_curve(
        ph["control_points_lps"],
        config=SYNTH_PANO_CONFIG,
        arch_jaw=ph["arch_jaw"],
        volume=ph["volume"],
    )
    assert arch.frame == "CBCT_LPS"
    assert arch.review_status == "draft_ai"

    pano_res = render_panoramic(ph["volume"], arch, config=SYNTH_PANO_CONFIG)
    assert pano_res.frame == "CBCT_LPS"
    assert pano_res.review_status == "draft_ai"
    assert pano_res.pano_source == "cbct_reconstruction"
    assert pano_res.domain_shift_warning == "cbct_reconstruction"

    fdi_res = assign_fdi_numbers(
        segmentation,
        ph["volume"],
        arch,
        config=SYNTH_PANO_CONFIG,
        fdi_config=SYNTH_FDI_CONFIG,
        panoramic=pano_res,
        pano_source="cbct_reconstruction",
    )
    assert fdi_res.frame == "CBCT_LPS"
    assert fdi_res.review_status == "draft_ai"

    # Verify zero Left/Right flip in CBCT_LPS (+X=Left Q2/Q3, -X=Right Q1/Q4).
    for det in fdi_res.detections:
        assert det.centroid_lps is not None
        if det.quadrant in (1, 4):
            assert det.s_mm < arch.midline_s_mm
            assert det.centroid_lps[0] < 0.0
        else:
            assert det.s_mm > arch.midline_s_mm
            assert det.centroid_lps[0] > 0.0

    pano_png = _write_grayscale_png(tmp_path / "staging" / "pano_cpr.png", pano_res.image)
    pano_rec = register_source(
        case_dir, "pano", pano_png, pano_source=pano_res.pano_source
    )
    return arch, pano_res, fdi_res, ph["gt_missing_implant_sites"], pano_rec


def _run_f07_reg_and_bite_stage(
    *,
    tmp_path: Path,
    case_dir: Path,
    bite_mode: str,
    seed: int,
    trace: dict[str, Any] | None = None,
) -> tuple[
    RegistrationResult,
    BiteAlignmentResult,
    dict[str, dict[str, Any]],
    bool,
]:
    """Run F07 (`ivn.reg.register_ios_to_cbct` + `ivn.bite.align_bite`) with CaseStore round-trip."""
    # 1. IOS-to-CBCT registration on synthetic DICOM Volume + missing molar phantom.
    reg_cbct_dir = tmp_path / "staging" / "reg_cbct"
    p_ios = PI.make_ios_cbct_phantom(
        out_dir=reg_cbct_dir,
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=1.2,
        missing_teeth=(6,),
        seed=seed,
    )
    reg_vol = load_series(p_ios["cbct_dicom_dir"])
    reg_res = register_ios_to_cbct(
        p_ios["ios_vertices"],
        p_ios["ios_faces"],
        reg_vol,
        fit_landmarks_ios=p_ios["fit_landmarks_ios"],
        fit_landmarks_cbct=p_ios["fit_landmarks_cbct"],
        eval_landmarks_ios=p_ios["eval_landmarks_ios"],
        eval_landmarks_cbct=p_ios["eval_landmarks_cbct"],
        reference_tooth_count=p_ios["tooth_count"],
        config=SYNTH_REG_CONFIG,
    )
    if trace is not None:
        trace["ios_mesh"] = {
            "vertices": np.asarray(p_ios["ios_vertices"], dtype=float).copy(),
            "faces": np.asarray(p_ios["ios_faces"], dtype=np.int64).copy(),
        }
    assert reg_res.frame == "CBCT_LPS"
    assert_rigid(reg_res.transform_ios_to_cbct, name="reg.transform_ios_to_cbct")
    assert float(np.linalg.det(reg_res.transform_ios_to_cbct[:3, :3])) == pytest.approx(1.0, abs=1e-6)
    assert reg_res.gate.passed is True
    assert reg_res.gate.failed_gates == ()
    assert reg_res.heldout_tre_mm is not None
    assert reg_res.heldout_tre_mm <= SYNTH_REG_CONFIG.max_heldout_tre_mm

    # 2. Upper / lower / bite mesh generation -> CaseStore -> load_and_qc_mesh.
    bite_stage_dir = tmp_path / "staging" / f"bite_{bite_mode}"
    if bite_mode == "clean_r46":
        pb = PB.make_clean_bite_phantom(
            out_dir=bite_stage_dir,
            upper_rotation_deg=(12.0, -8.0, 25.0),
            upper_translation_mm=(15.0, -10.0, 8.0),
            occlusal_gap_mm=0.25,
            fmt="ply",
            seed=seed,
        )
    elif bite_mode == "noisy_r16":
        pb = PB.make_bite_phantom(
            out_dir=bite_stage_dir,
            upper_rotation_deg=(-14.0, 9.0, -22.0),
            upper_translation_mm=(-12.0, 14.0, -6.0),
            occlusal_gap_mm=0.25,
            missing_upper_teeth=(1,),
            missing_lower_teeth=(),
            bite_noise_sd_mm=0.05,
            arch_noise_sd_mm=0.02,
            fmt="ply",
            seed=seed,
        )
    elif bite_mode == "reflect_bite":
        pb = PB.make_adversarial_bite_phantom("reflect_bite", seed=seed)
        pb["upper_path"] = _write_ascii_ply(
            bite_stage_dir / "upper_ios.ply",
            pb["upper_ios_vertices"],
            pb["upper_ios_faces"],
            name="upper_ios",
        )
        pb["lower_path"] = _write_ascii_ply(
            bite_stage_dir / "lower_ios.ply",
            pb["lower_ios_vertices"],
            pb["lower_ios_faces"],
            name="lower_ios",
        )
        pb["bite_path"] = _write_ascii_ply(
            bite_stage_dir / "bite_ios.ply",
            pb["bite_ios_vertices"],
            pb["bite_ios_faces"],
            name="bite_ios",
        )
    else:
        raise ValueError(f"Unsupported bite_mode: {bite_mode!r}")

    rec_u = register_source(case_dir, "ios_upper", pb["upper_path"])
    rec_l = register_source(case_dir, "ios_lower", pb["lower_path"])
    rec_b = register_source(case_dir, "bite", pb["bite_path"])
    verify_integrity(case_dir)

    u_v, u_f, qc_u = load_and_qc_mesh(case_dir / rec_u["stored_path"])
    l_v, l_f, qc_l = load_and_qc_mesh(case_dir / rec_l["stored_path"])
    b_v, b_f, qc_b = load_and_qc_mesh(case_dir / rec_b["stored_path"])
    mesh_qc_ok = bool(qc_u["ok"] and qc_l["ok"] and qc_b["ok"])
    assert mesh_qc_ok is True

    # Connect upper IOS registration into align_bite via T_upper_to_cbct uniformly across all modes.
    n_v = len(pb["upper_cbct_vertices"])
    fit_idx = np.linspace(5, n_v - 10, 6, dtype=int)
    eval_idx = np.linspace(15, n_v - 5, 5, dtype=int)
    rng = np.random.default_rng(seed)
    reg_u = register_ios_to_cbct(
        u_v,
        u_f,
        (pb["upper_cbct_vertices"], pb["upper_cbct_faces"]),
        fit_landmarks_ios=u_v[fit_idx] + rng.normal(0.0, 0.4, size=(len(fit_idx), 3)),
        fit_landmarks_cbct=pb["upper_cbct_vertices"][fit_idx],
        eval_landmarks_ios=u_v[eval_idx],
        eval_landmarks_cbct=pb["upper_cbct_vertices"][eval_idx],
        reference_tooth_count=pb["upper_tooth_count"],
        config=SYNTH_REG_CONFIG,
    )
    assert reg_u.gate.passed is True
    assert_rigid(reg_u.transform_ios_to_cbct, name="reg_upper_ios_to_cbct")

    bite_res = align_bite(
        u_v,
        u_f,
        l_v,
        l_f,
        b_v,
        b_f,
        T_upper_to_cbct=reg_u.transform_ios_to_cbct,
        config=SYNTH_BITE_CONFIG,
    )
    assert bite_res.frame == "CBCT_LPS"
    assert bite_res.review_status == "draft_ai"
    assert_rigid(bite_res.T_lower_to_cbct, name="bite.T_lower_to_cbct")
    assert_rigid(bite_res.T_bite_to_cbct, name="bite.T_bite_to_cbct")

    return reg_res, bite_res, {"ios_upper": rec_u, "ios_lower": rec_l, "bite": rec_b}, mesh_qc_ok


def _planner_outputs_to_decision_candidates(evaluated_plans: Sequence[Any]) -> list[Candidate]:
    out: list[Candidate] = []
    for item in evaluated_plans:
        raw_plan = item.plan
        plan = ImplantPlan(
            implant_kind=str(raw_plan.implant_kind),
            diameter_mm=float(raw_plan.diameter_mm),
            length_mm=float(raw_plan.length_mm),
            platform_lps=tuple(float(v) for v in raw_plan.platform_lps),
            axis_lps=tuple(float(v) for v in raw_plan.axis_lps),
            graft_type=str(raw_plan.graft_type),
            graft_volume_mm3=(
                None if raw_plan.graft_volume_mm3 is None else float(raw_plan.graft_volume_mm3)
            ),
            catalog_ref=None if raw_plan.catalog_ref is None else str(raw_plan.catalog_ref),
        )
        out.append(Candidate(id=str(item.id), plan=plan, metrics=dict(item.metrics)))
    return out


def _assert_planner_adapter_parity(
    planner_cand: Candidate,
    *,
    vol: Volume,
    masks_for_adapter: dict[str, Any],
    meas_cfg: MeasurementConfig,
    price_catalog: dict[str, Any],
    cost_inputs: CostInputs,
    prosthetic: ProstheticTarget,
    site_fdi: int,
) -> None:
    """Verify `ivn.decision.adapter.build_candidate` matches `ivn.planner` verbatim."""
    n_depth = int(math.floor(planner_cand.plan.length_mm / meas_cfg.depth_sample_step_mm))
    depths = [
        i * meas_cfg.depth_sample_step_mm
        for i in range(n_depth + 1)
        if i * meas_cfg.depth_sample_step_mm < planner_cand.plan.length_mm - 1e-9
    ]
    depths.append(float(planner_cand.plan.length_mm))

    acfg = AdapterMeasurementConfig(
        error_budget_mm=meas_cfg.error_budget_mm,
        min_wall_mm=meas_cfg.min_wall_mm,
        bl_dir_lps=prosthetic.buccolingual_dir_lps,
        depths_mm=tuple(depths),
    )
    ref = planner_cand.plan.catalog_ref
    assert ref is not None
    adapter_cost = {
        "price_catalog": price_catalog,
        "today_iso": cost_inputs.today_iso,
        "base_items": cost_inputs.base_items,
        "items_by_catalog_ref": {ref: (ref,)},
        "graft_items_by_type": cost_inputs.graft_items_by_type,
    }
    shared_metrics = tuple(sorted(ADAPTER_CANONICAL_METRIC_NAMES))
    adapted = build_candidate(
        planner_cand.id,
        planner_cand.plan,
        vol,
        masks_for_adapter,
        metric_names=shared_metrics,
        config=acfg,
        cost_inputs=adapter_cost,
        ideal_axis_lps=prosthetic.ideal_axis_lps,
        ideal_entry_lps=prosthetic.ideal_platform_lps,
        site_fdi=site_fdi,
    )
    for k in shared_metrics:
        if k not in planner_cand.metrics:
            continue
        # On grafted scenarios planner evaluates width_profile on effective (augmented) bone
        # while adapter evaluates native bone per DE-03 contract.
        if planner_cand.plan.graft_type != "none" and k in (
            "min_ridge_width_mm",
            "max_width_deficit_mm",
        ):
            continue
        actual = adapted.metrics[k]
        expected = planner_cand.metrics[k]
        if expected is None:
            assert actual is None, f"{planner_cand.id}.{k}: expected None, got {actual!r}"
        elif isinstance(expected, bool):
            assert actual is expected, f"{planner_cand.id}.{k}: {actual!r} != {expected!r}"
        elif isinstance(expected, int):
            assert actual == expected, f"{planner_cand.id}.{k}: {actual!r} != {expected!r}"
        else:
            assert actual == pytest.approx(expected, abs=1e-6), (
                f"{planner_cand.id}.{k}: adapter={actual!r} != planner={expected!r}"
            )


def _assert_no_weights_or_best_labels(obj: Any, *, allow_disclaimer: bool = True) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            for bad in FORBIDDEN_OPTION_KEY_SUBSTRINGS:
                assert bad not in kl, f"Forbidden key substring {bad!r} in {k!r}"
            if allow_disclaimer and k == "disclaimer":
                assert v == NO_BEST_DISCLAIMER
                continue
            _assert_no_weights_or_best_labels(v, allow_disclaimer=allow_disclaimer)
    elif isinstance(obj, (list, tuple)):
        for elem in obj:
            _assert_no_weights_or_best_labels(elem, allow_disclaimer=allow_disclaimer)
    elif isinstance(obj, str):
        vl = obj.lower()
        assert "tốt nhất" not in vl
        assert not re.search(r"\bbest\b", vl)


def _advance_options_and_cost_through_review_graph(
    review_graph: ReviewGraph,
    result: DecisionResult,
    candidates: list[Candidate],
    cand_by_id: dict[str, Candidate],
    cost_inputs: CostInputs,
    validated_price_catalog: dict[str, Any],
    *,
    reviewer: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    clin_bundle = build_option_presentation(
        result, candidates, review_graph, artifact_id="implant_candidates", mode="clinician"
    )
    assert clin_bundle.ordering_rule == result.to_dict()["ordering_rule"]
    assert clin_bundle.presented_order == tuple(result.presented)
    _assert_no_weights_or_best_labels(clin_bundle.to_dict())

    # Patient view and cost export MUST fail closed before human approval.
    assert review_graph.can_render("implant_candidates") is False
    assert review_graph.can_render("approved_plan") is False
    assert review_graph.can_render("report_bundle") is False
    with pytest.raises(OptionsError):
        build_option_presentation(
            result, candidates, review_graph, artifact_id="implant_candidates", mode="patient"
        )
    with pytest.raises(OptionsError):
        export_approved_options_for_cost(clin_bundle, review_graph, artifact_id="approved_plan")

    # Approve implant_candidates -> patient view succeeds.
    review_graph.transition("implant_candidates", "under_review", by=reviewer)
    review_graph.transition("implant_candidates", "approved", by=reviewer, note="Pareto options approved")
    patient_bundle = build_option_presentation(
        result, candidates, review_graph, artifact_id="implant_candidates", mode="patient"
    )
    assert patient_bundle.rejected_options == ()
    _assert_no_weights_or_best_labels(patient_bundle.to_dict())

    with pytest.raises(OptionsError):
        export_approved_options_for_cost(patient_bundle, review_graph, artifact_id="approved_plan")

    review_graph.transition("approved_plan", "under_review", by=reviewer)
    review_graph.transition("approved_plan", "approved", by=reviewer, note="Plan approved")
    review_graph.transition("report_bundle", "under_review", by=reviewer)
    review_graph.transition("report_bundle", "approved", by=reviewer, note="Report approved")
    assert review_graph.can_render("report_bundle") is True

    exported = export_approved_options_for_cost(
        patient_bundle, review_graph, artifact_id="approved_plan"
    )

    priced: list[dict[str, Any]] = []
    for entry in exported:
        cid = entry["id"]
        cand = cand_by_id[cid]
        ref = entry["plan"]["catalog_ref"]
        graft_type = entry["plan"]["graft_type"]
        items = [ref, *cost_inputs.base_items, *cost_inputs.graft_items_by_type.get(graft_type, ())]
        priced_entry = price_option({**entry, "items": items}, validated_price_catalog)
        assert priced_entry["total_vnd"] == cand.metrics["estimated_cost_vnd"]
        priced.append(priced_entry)

    presented_cost = cost_present_options(priced, budget_vnd=SYNTH_BUDGET_VND)
    return exported, priced, presented_cost


def _run_ekb_report_cli(
    kb_path: Path,
    tol_path: Path,
    out_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(EKB_REPORT_SCRIPT),
            "--kb",
            str(kb_path),
            "--tolerance",
            str(tol_path),
            "--out",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"ekb_report failed ({proc.returncode}): {proc.stderr}"
    assert "BÁO CÁO ĐÁNH GIÁ DECISION ENGINE" in proc.stdout
    report_json = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    with (out_dir / "corrections.csv").open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    return report_json, csv_rows


# ---------------------------------------------------------------------------
# PDF stream decoder & numeric / FDI / option-code grounding helpers
# ---------------------------------------------------------------------------


def _parse_tounicode_cmap(cmap_bytes: bytes) -> dict[int, str]:
    text = cmap_bytes.decode("latin1")
    mapping: dict[int, str] = {}
    for bm in re.finditer(r"beginbfrange\s*(.*?)\s*endbfrange", text, re.S):
        for line in bm.group(1).splitlines():
            m_arr = re.match(r"\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*\[(.*)\]\s*$", line)
            if m_arr:
                start = int(m_arr.group(1), 16)
                for off, hv in enumerate(re.findall(r"<([0-9a-fA-F]+)>", m_arr.group(3))):
                    mapping[start + off] = "".join(
                        chr(int(hv[i : i + 4], 16)) for i in range(0, len(hv), 4)
                    )
                continue
            m_rng = re.match(
                r"\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*$",
                line,
            )
            if m_rng:
                start = int(m_rng.group(1), 16)
                end = int(m_rng.group(2), 16)
                dst = int(m_rng.group(3), 16)
                for off in range(end - start + 1):
                    mapping[start + off] = chr(dst + off)
    for bm in re.finditer(r"beginbfchar\s*(.*?)\s*endbfchar", text, re.S):
        for m_ch in re.finditer(r"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>", bm.group(1)):
            hv = m_ch.group(2)
            mapping[int(m_ch.group(1), 16)] = "".join(
                chr(int(hv[i : i + 4], 16)) for i in range(0, len(hv), 4)
            )
    return mapping


def _read_pdf_literal_string(stream_bytes: bytes, start_idx: int) -> tuple[bytes, int]:
    assert stream_bytes[start_idx : start_idx + 1] == b"("
    out = bytearray()
    depth = 1
    i = start_idx + 1
    n = len(stream_bytes)
    simple_escapes = {
        ord("n"): 10,
        ord("r"): 13,
        ord("t"): 9,
        ord("b"): 8,
        ord("f"): 12,
        ord("("): 40,
        ord(")"): 41,
        ord("\\"): 92,
    }
    while i < n and depth > 0:
        b = stream_bytes[i]
        if b == 92 and i + 1 < n:
            nxt = stream_bytes[i + 1]
            if nxt in simple_escapes:
                out.append(simple_escapes[nxt])
                i += 2
            elif 48 <= nxt <= 55:
                oct_digits = []
                j = i + 1
                while j < n and len(oct_digits) < 3 and 48 <= stream_bytes[j] <= 55:
                    oct_digits.append(chr(stream_bytes[j]))
                    j += 1
                out.append(int("".join(oct_digits), 8))
                i = j
            elif nxt in (10, 13):
                i += 2
                if nxt == 13 and i < n and stream_bytes[i] == 10:
                    i += 1
            else:
                out.append(nxt)
                i += 2
        elif b == 40:
            depth += 1
            out.append(b)
            i += 1
        elif b == 41:
            depth -= 1
            if depth > 0:
                out.append(b)
            i += 1
        else:
            out.append(b)
            i += 1
    return bytes(out), i


def _extract_pdf_text_lines_from_bytes(pdf_bytes: bytes) -> tuple[list[str], int]:
    """Decode every BT..ET text run directly using shared `/Length`-aware helpers."""
    objs = parse_pdf_objects(pdf_bytes)
    pages = sorted(
        (oid, body)
        for oid, body in objs.items()
        if b"/Type /Page" in body and b"/Contents" in body
    )
    lines: list[str] = []
    tf_re = re.compile(rb"\s*/(F\d+)\s+[\d.]+\s+Tf\b")

    for _, body in pages:
        res_m = re.search(rb"/Resources\s+(\d+)\s+0\s+R", body)
        res_body = objs[int(res_m.group(1))] if res_m else body
        font_dict_m = re.search(rb"/Font\s+(\d+)\s+0\s+R", res_body)
        font_body = objs[int(font_dict_m.group(1))] if font_dict_m else res_body
        font_cmaps: dict[str, dict[int, str]] = {}
        for fm_m in re.finditer(rb"/(F\d+)\s+(\d+)\s+0\s+R", font_body):
            tu_m = re.search(rb"/ToUnicode\s+(\d+)\s+0\s+R", objs[int(fm_m.group(2))])
            if tu_m:
                font_cmaps[fm_m.group(1).decode("ascii")] = _parse_tounicode_cmap(
                    extract_pdf_stream(objs, int(tu_m.group(1)))
                )

        cont_m = re.search(rb"/Contents\s+(\d+)\s+0\s+R", body)
        stream_bytes = extract_pdf_stream(objs, int(cont_m.group(1)))

        for bt in re.finditer(rb"\bBT\b(.*?)\bET\b", stream_bytes, re.S):
            block = bt.group(1)
            cur_font: str | None = None
            buf: list[str] = []
            pos = 0
            n_blk = len(block)
            while pos < n_blk:
                m_tf = tf_re.match(block, pos)
                if m_tf:
                    cur_font = m_tf.group(1).decode("ascii")
                    pos = m_tf.end()
                    continue
                if block[pos] == 40 and cur_font in font_cmaps:
                    raw_bs, next_pos = _read_pdf_literal_string(block, pos)
                    cmap = font_cmaps[cur_font]
                    if len(raw_bs) % 2 == 0:
                        for j in range(0, len(raw_bs), 2):
                            buf.append(cmap.get((raw_bs[j] << 8) | raw_bs[j + 1], "?"))
                    else:
                        for b_val in raw_bs:
                            buf.append(cmap.get(b_val, chr(b_val)))
                    pos = next_pos
                    continue
                pos += 1
            if buf:
                lines.append("".join(buf))
    return lines, len(pages)


def _collect_json_numbers_and_strings(obj: Any) -> tuple[list[float], set[str]]:
    nums: list[float] = []
    strs: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            nums.append(float(x))
        elif isinstance(x, str):
            s = x.strip()
            if s:
                strs.add(s)
        elif isinstance(x, dict):
            for k, v in x.items():
                strs.add(str(k))
                walk(v)
        elif isinstance(x, (list, tuple)):
            for item in x:
                walk(item)

    walk(obj)
    return nums, strs


def _number_matches_source_json(
    token: str,
    json_nums: list[float],
    *,
    is_vnd_grouped: bool = False,
) -> bool:
    if is_vnd_grouped or re.fullmatch(r"-?\d{1,3}(?:\.\d{3}){2,}", token):
        val = float(token.replace(".", ""))
    else:
        val = float(token)
    for src in json_nums:
        if abs(val - src) <= 5e-7:
            return True
        if abs(val - round(src, 2)) <= 1e-9:
            return True
        if abs(val - round(src, 6)) <= 1e-9:
            return True
        # K14: khoảng cách an toàn hiển thị cắt xuống (floor) / góc cắt lên (ceil) 2 chữ số: vẫn là số suy ra
        # trực tiếp từ giá trị nguồn, không phải số bịa.
        if abs(val - math.floor(src * 100 + 1e-9) / 100) <= 1e-9 or abs(val - math.ceil(src * 100 - 1e-9) / 100) <= 1e-9:
            return True
    return False


def _strip_allowed_non_data_tokens(text: str, json_strs: set[str], page_count: int) -> str:
    if text in _FIXED_PDF_TEXTS_ALLOWLIST:
        return ""
    for p in range(1, page_count + 1):
        if text == f"Trang {p}/{page_count}":
            return ""
    cleaned = text
    for hdr in _FIXED_PDF_TEXTS_ALLOWLIST:
        cleaned = cleaned.replace(hdr, " ")
    cleaned = re.sub(r"\bTầng \d+:", " ", cleaned)
    cleaned = re.sub(r"\b(?:mm3|cm3)\b", " ", cleaned)
    for s in sorted(json_strs, key=len, reverse=True):
        if any(ch.isdigit() for ch in s):
            cleaned = cleaned.replace(s, " ")
    cleaned = re.sub(r"DIBIX Studio \| [^|]* \| Không dùng điều trị thật", " ", cleaned)
    return cleaned


def _check_text_numbers_against_json(
    text: str,
    json_nums: list[float],
    json_strs: set[str],
    page_count: int,
    *,
    source_label: str,
) -> None:
    stripped = _strip_allowed_non_data_tokens(text, json_strs, page_count)
    for m in _NUMERIC_TOKEN_RE.finditer(stripped):
        tok = m.group(1)
        trailing = stripped[m.end() :]
        is_vnd = bool(re.match(r"^\s*(?:VND|đ)\b", trailing))
        assert _number_matches_source_json(tok, json_nums, is_vnd_grouped=is_vnd), (
            f"Ungrounded number {tok!r} in {source_label} {text!r}"
        )


def _assert_pdf_grounded_and_matches_pano_fdi(
    pdf_path: Path,
    captured_texts: list[str],
    case_data: dict[str, Any],
    *,
    pano_target_fdi: int,
    expected_option_codes: Sequence[str],
    expected_present_tokens: Sequence[str] = (),
) -> None:
    """Assert binary PDF structure, FDI match with `ivn.pano`, intact option codes, and 100% numeric grounding."""
    assert pdf_path.is_file()
    raw = pdf_path.read_bytes()
    assert len(raw) > 2048
    assert raw.startswith(b"%PDF-")
    assert raw.rstrip(b"\r\n").endswith(b"%%EOF")
    assert b"DejaVuSans" in raw
    assert b"/FontDescriptor" in raw
    assert b"/FontFile2" in raw

    decoded_lines, page_count = _extract_pdf_text_lines_from_bytes(raw)
    assert page_count >= 1
    assert len(decoded_lines) > 0
    assert len(captured_texts) > 0

    decoded_joined = "".join(re.sub(r"\s+", "", ln) for ln in decoded_lines)
    captured_joined = "".join(re.sub(r"\s+", "", txt) for txt in captured_texts)
    assert decoded_joined == captured_joined

    # 1. Verify missing FDI tooth code in extracted PDF header & text matches pano_result.target_site_fdi.
    fdi_label_idx = decoded_lines.index("Vị trí răng (FDI):")
    assert decoded_lines[fdi_label_idx + 1].strip() == str(pano_target_fdi)
    decoded_full_text = "\n".join(decoded_lines)
    assert f"răng {pano_target_fdi}" in decoded_full_text
    assert f"R{pano_target_fdi}" in decoded_full_text
    for expected_tok in expected_present_tokens:
        assert expected_tok in decoded_full_text, (
            f"Expected grounded token {expected_tok!r} missing from rendered PDF text"
        )

    # 2. Verify zero split option codes anywhere in decoded PDF lines.
    for code in expected_option_codes:
        assert any(code in ln for ln in decoded_lines), (
            f"Option code {code!r} was split or missing in decoded PDF lines"
        )

    # 3. Verify every rendered number in draw calls and PDF streams exists in source JSON.
    json_nums, json_strs = _collect_json_numbers_and_strings(case_data)
    for txt in captured_texts:
        _check_text_numbers_against_json(
            txt, json_nums, json_strs, page_count, source_label="matplotlib draw call"
        )
    for ln in decoded_lines:
        if ln in _FIXED_PDF_TEXTS_ALLOWLIST or re.fullmatch(r"Trang \d+/\d+", ln):
            continue
        ln_compact = re.sub(r"\s+", "", ln)
        if len(ln_compact) >= 4 and any(
            len(re.sub(r"\s+", "", s)) > 12 and ln_compact in re.sub(r"\s+", "", s)
            for s in json_strs
            if any(ch.isdigit() for ch in s)
        ):
            continue
        _check_text_numbers_against_json(
            ln, json_nums, json_strs, page_count, source_label="decoded PDF stream line"
        )


def _generate_pdf_with_draw_capture(
    case_json_path: Path,
    pdf_path: Path,
    *,
    require_approved: bool,
    narrative_text: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, list[str]]:
    from matplotlib.backends.backend_pdf import PdfPages

    captured_texts: list[str] = []
    orig_savefig = PdfPages.savefig

    def _spy_savefig(self_pdf: PdfPages, figure=None, *args: Any, **kwargs: Any) -> Any:
        if figure is not None:
            for ax in figure.axes:
                for text_obj in ax.texts:
                    captured_texts.append(text_obj.get_text())
        return orig_savefig(self_pdf, figure, *args, **kwargs)

    monkeypatch.setattr(PdfPages, "savefig", _spy_savefig)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = generate_report_pdf_from_file(
            case_json_path,
            pdf_path,
            require_approved=require_approved,
            narrative_text=narrative_text,
        )
    font_warnings = [
        str(w.message)
        for w in caught
        if "glyph" in str(w.message).lower() or "font" in str(w.message).lower()
    ]
    assert font_warnings == []
    return out, captured_texts


def _build_full_chain_case_json(
    *,
    case_id: str,
    site_fdi: int,
    vol: Volume,
    cbct_rec: dict[str, Any],
    pano_rec: dict[str, Any],
    mesh_recs: dict[str, dict[str, Any]],
    reg_tre_mm: float,
    mesh_qc_ok: bool,
    selected_cand: Candidate,
    approved_plan: ImplantPlan,
    decision_cfg: DecisionConfig,
    decision_res: DecisionResult,
    exported_options: list[dict[str, Any]],
    priced_options: list[dict[str, Any]],
    presented_cost_options: list[dict[str, Any]],
    selected_priced: dict[str, Any],
    selected_presented_cost: dict[str, Any],
    measurements: list[dict[str, Any]],
    width_before: list[dict[str, Any]],
    width_after_target: list[dict[str, Any]],
    aug_info: dict[str, Any],
    graft_type: str,
    review_graph: ReviewGraph,
    bone_quality_note: str,
    kb_summary_note: str,
    reviewer: str,
    price_catalog_version: str,
) -> dict[str, Any]:
    priced_by_id = {p["id"]: p for p in presented_cost_options}
    priced_raw_by_id = {p["id"]: p for p in priced_options}

    schema_options: list[dict[str, Any]] = []
    for exp in exported_options:
        cid = exp["id"]
        schema_options.append({
            "id": cid,
            "review_status": "approved",
            "approved": True,
            "plan": exp["plan"],
            "metrics": exp["metrics"],
            "items": [
                c["item"]
                for c in priced_raw_by_id[cid]["components"]
                if c["item"] != "bone_graft_per_0_5cc"
            ],
            "graft_volume_cm3": exp["graft_volume_cm3"],
            "cost_summary": priced_by_id[cid],
        })

    artifacts = [
        {
            "id": art.id,
            "kind": art.kind,
            "version": art.version,
            "state": art.state,
            "depends_on": list(art.depends_on),
        }
        for art in review_graph.a.values()
    ]

    return {
        "schema_version": "1.0.0",
        "case_id": case_id,
        "created_at": SYNTH_CREATED_AT,
        "updated_at": SYNTH_APPROVED_AT,
        "data_kind": "SYNTHETIC_PHANTOM",
        "site_fdi": site_fdi,
        "units": {
            "length": "mm",
            "volume": "mm3",
            "angle": "deg",
            "currency": "VND",
        },
        "coordinate_frame": "CBCT_LPS",
        "review_status": "approved",
        "source": {
            "cbct": vol.series_uid,
            "pano": str(pano_rec["stored_path"]),
            "pano_source": str(pano_rec["pano_source"]),
            "ios_upper": str(mesh_recs["ios_upper"]["stored_path"]),
            "ios_lower": str(mesh_recs["ios_lower"]["stored_path"]),
            "bite": str(mesh_recs["bite"]["stored_path"]),
            "manifest_sha256": str(cbct_rec["sha256"]),
        },
        "qc": {
            "input_ok": True,
            "registration_ok": True,
            "risk_structures_reviewed": True,
            "registration_tre_mm": round(float(reg_tre_mm), 4),
            "mesh_qc_ok": bool(mesh_qc_ok),
        },
        "volume": {
            "spacing_mm": [float(s) for s in vol.spacing],
            "shape_kji": [int(d) for d in vol.data.shape],
            "n_slices": int(vol.provenance["n_slices"]),
            "frame": str(vol.provenance["frame"]),
            "sorted_by": str(vol.provenance["sorted_by"]),
            "gray_values": str(vol.provenance["gray_values"]),
        },
        "config": {
            "min_wall_mm": SYNTH_MIN_WALL_MM,
            "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
            "config_source": "synthetic-full-chain-e2e-config",
            "approved_by": reviewer,
        },
        "measurements": measurements,
        "width_before": width_before,
        "width_after_target": width_after_target,
        "implant": {
            "review_status": "approved",
            "catalog_ref": approved_plan.catalog_ref,
            "implant_kind": approved_plan.implant_kind,
            "diameter_mm": approved_plan.diameter_mm,
            "length_mm": approved_plan.length_mm,
            "platform_lps": list(approved_plan.platform_lps),
            "apex_lps": list(approved_plan.apex_lps),
            "axis_lps": list(approved_plan.axis_lps),
            "graft_type": approved_plan.graft_type,
            "graft_volume_mm3": approved_plan.graft_volume_mm3,
        },
        "augmentation": {
            "review_status": "approved",
            "clinician_indicated": True,
            "type": graft_type,
            "target_bone_version": f"{case_id}-target-v1",
            "planned_volume_mm3": float(aug_info["planned_volume_mm3"]),
            "planned_volume_cm3": float(aug_info["planned_volume_cm3"]),
            "discretization_uncertainty_mm3": float(aug_info["discretization_uncertainty_mm3"]),
            "voxel_count": int(aug_info["voxel_count"]),
            "voxel_volume_mm3": float(aug_info["voxel_volume_mm3"]),
            "target_removes_existing_bone_voxels": int(
                aug_info["target_removes_existing_bone_voxels"]
            ),
            "not_a_biological_prediction": True,
            "note": str(aug_info["note"]),
        },
        "bone_quality": {
            "review_status": "approved",
            "indicators": {
                "morphology_assessable": True,
                "quantitative_density_validated": False,
                "primary_stability_claimed_from_image": False,
            },
            "cortical": "Vỏ xương liên tục theo quan sát lát cắt ngang tổng hợp.",
            "trabecular": "Mạng bè xương quan sát rõ trên dữ liệu phantom tổng hợp.",
            "defect": bone_quality_note,
            "note": (
                f"Đánh giá định tính giả lập bởi chuyên gia ({FIXED_INDICATORS['quantitative_density_status']})."
            ),
            "evaluated_by": reviewer,
            "evaluated_at": SYNTH_APPROVED_AT,
        },
        "options": schema_options,
        "decision": {
            "review_status": "approved",
            "engine_version": decision_res.engine_version,
            "config_version": decision_cfg.version,
            "config_approved_by": decision_cfg.approved_by,
            "ordering_rule": decision_res.to_dict()["ordering_rule"],
            "objectives": list(decision_res.objectives),
            "rejected": dict(decision_res.rejected),
            "fronts": [list(f) for f in decision_res.fronts],
            "dominated_by": dict(decision_res.dominated_by),
            "presented": list(decision_res.presented),
            "selected_option_id": selected_cand.id,
            "selected_by": reviewer,
        },
        "cost": {
            "review_status": "approved",
            "currency": "VND",
            "catalog_version": price_catalog_version,
            "option_id": selected_cand.id,
            "approved": True,
            "components": list(selected_priced["components"]),
            "total_vnd": int(selected_priced["total_vnd"]),
            "has_uncertain_components": bool(selected_priced["has_uncertain_components"]),
            "budget_vnd": SYNTH_BUDGET_VND,
            "within_budget": selected_presented_cost["within_budget"],
            "options": list(presented_cost_options),
        },
        "clinician_approval": {
            "status": "approved",
            "approved_by": reviewer,
            "approved_at": SYNTH_APPROVED_AT,
            "note": f"Đã rà soát F02 (R{site_fdi}), F07 và toàn chuỗi lâm sàng trên dữ liệu tổng hợp.",
        },
        "price_catalog_version": price_catalog_version,
        "report_id": f"RPT-{case_id}",
        "artifacts": artifacts,
        "notes": kb_summary_note,
    }


def _run_full_chain_pipeline(
    spec: _FullChainSpec,
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    review_graph: ReviewGraph | None = None,
    trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the full ImplantVN pipeline F01-F14 for one case specification."""
    reviewer = _load_verified_synthetic_reviewer()
    cases_root = tmp_path / "cases"
    case_dir = _create_case_with_consent(cases_root, spec.case_id)
    if review_graph is None:
        review_graph = _build_full_chain_review_graph()
    state: dict[str, Any] = trace if trace is not None else {}
    state["case_dir"] = case_dir
    state["review_graph"] = review_graph

    # Stage 1: F02 (ivn.pano) discovers missing implant site FDI from dental arch phantom.
    _arch_curve, pano_res, pano_fdi, expected_sites, pano_rec = _run_f02_pano_stage(
        tmp_path=tmp_path,
        case_dir=case_dir,
        arch_scenario=spec.arch_scenario,
        seed=spec.seed,
    )
    state["pano_res"] = pano_res
    state["pano_fdi"] = pano_fdi
    state["fdi_suggestion"] = pano_fdi.fdi_suggestion
    proposed_site_fdi = pano_fdi.target_site_fdi
    if pano_fdi.status != "ok" or proposed_site_fdi is None:
        raise FullChainGateError(f"F02 requires clinician selection: {pano_fdi.status} {pano_fdi.flags}")

    # The registered synthetic reviewer simulates the clinician gate for this fixture.
    if expected_sites != (proposed_site_fdi,):
        raise FullChainGateError("F02 draft site does not match the analytic phantom site")
    (verified_site_fdi,) = expected_sites
    review_graph.transition("pano_fdi", "under_review", by=reviewer)
    with pytest.raises(ReviewError):
        review_graph.transition("pano_fdi", "approved", by="ai")
    review_graph.transition("pano_fdi", "approved", by=reviewer, note=f"F02 verified R{verified_site_fdi}")
    fdi_detected = verified_site_fdi
    state["fdi_detected"] = fdi_detected

    # Stage 2: F07 (ivn.reg + ivn.bite).
    reg_res, bite_res, mesh_recs, mesh_qc_ok = _run_f07_reg_and_bite_stage(
        tmp_path=tmp_path,
        case_dir=case_dir,
        bite_mode=spec.bite_mode,
        seed=spec.seed,
        trace=state,
    )
    state["reg_res"] = reg_res
    state["bite_res"] = bite_res

    # Fail-closed gate BEFORE planning, decision, KB recording, or PDF generation.
    if not reg_res.gate.passed:
        review_graph.transition("ios_registration", "under_review", by=reviewer)
        review_graph.transition(
            "ios_registration",
            "rejected",
            by=reviewer,
            note=",".join(reg_res.gate.failed_gates),
        )
        raise FullChainGateError(f"F07 registration gate failed: {reg_res.gate.failed_gates}")

    review_graph.transition("ios_registration", "under_review", by=reviewer)
    review_graph.transition("ios_registration", "approved", by=reviewer, note="F07 IOS-CBCT ok")

    if not bite_res.passed:
        review_graph.transition("bite_alignment", "under_review", by=reviewer)
        review_graph.transition(
            "bite_alignment",
            "rejected",
            by=reviewer,
            note=",".join(bite_res.reasons),
        )
        raise FullChainGateError(f"F07 bite alignment gate failed: {bite_res.reasons}")

    review_graph.transition("bite_alignment", "under_review", by=reviewer)
    review_graph.transition("bite_alignment", "approved", by=reviewer, note="F07 bite alignment ok")
    review_graph.transition("segmentation_masks", "under_review", by=reviewer)
    review_graph.transition("segmentation_masks", "approved", by=reviewer, note="Synthetic masks ok")

    # Stage 3: CBCT DICOM ingestion -> Masks -> Planner (dispatched & driven by `fdi_detected`).
    cbct_src = tmp_path / "staging" / f"{spec.src_patient_prefix}_R{fdi_detected}_CBCT"
    meas_cfg = _make_measurement_cfg()
    price_catalog_raw = _make_synthetic_price_catalog()
    validated_price_catalog = load_price_catalog(price_catalog_raw, SYNTH_TODAY_ISO)
    cost_inputs = _make_cost_inputs(price_catalog_raw)
    base_catalog = load_catalog(SYNTHETIC_CATALOG_PATH)

    if fdi_detected == 46:
        P.write_phantom(cbct_src, noise_sd=0.0, seed=spec.seed)
        cbct_rec = register_source(case_dir, "cbct_dicom", cbct_src)
        verify_integrity(case_dir)
        assert compute_original_name_hash(case_dir, cbct_src.name) == cbct_rec["original_name_sha256"]
        assert spec.src_patient_prefix not in (case_dir / "raw" / "manifest.json").read_text(encoding="utf-8")
        vol = load_series(case_dir / cbct_rec["stored_path"])

        x, y, z = P.voxel_world(vol.affine, vol.data.shape)
        bone_lm = LabelMap.from_volume(P.bone_fn(x, y, z), vol)
        canal_lm = LabelMap.from_volume(P.canal_fn(x, y, z), vol)
        roots = (
            (((x ** 2) + ((y - 7.0) ** 2) <= 2.0 ** 2) | ((x ** 2) + ((y + 7.0) ** 2) <= 2.0 ** 2))
            & (z >= -35.0)
            & (z <= P.CREST_Z)
        )
        roots_lm = LabelMap.from_volume(roots, vol)

        occ_r46 = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=5)
        target_occ = occ_r46.union_with(bone_lm)
        aug_mask, aug_info = planned_augmentation(target_occ, bone_lm, vol)
        eff_bone_arr = bone_lm.data.copy()
        eff_bone_arr[aug_mask.bbox_slices] |= aug_mask.data
        eff_bone_lm = LabelMap(eff_bone_arr, bone_lm.affine)

        prosthetic = ProstheticTarget(
            site_fdi=fdi_detected,
            ideal_platform_lps=(0.0, 0.0, P.CREST_Z),
            ideal_axis_lps=(0.0, 0.0, -1.0),
            buccolingual_dir_lps=(1.0, 0.0, 0.0),
            prosthetic_space_mm=9.5,
        )
        graft_scenario = GraftScenario(
            graft_type="gbr",
            indicated_by=reviewer,
            target_bone=target_occ,
            scenario_note="Synthetic GBR widening crest from 4.0 mm to 7.0 mm",
        )
        planner_input = PlannerInput(
            case_ref=spec.case_id,
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm, adjacent_roots=roots_lm),
            prosthetic=prosthetic,
            catalog=base_catalog,
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                search_grid=SearchGridConfig(
                    apical_offsets_mm=(0.0, 4.0),
                    buccolingual_offsets_mm=(0.0,),
                    mesiodistal_offsets_mm=(0.0,),
                    tilt_angles_deg=(0.0, 10.0),
                    tilt_azimuths_deg=(0.0,),
                    max_candidates=200,
                    catalog_subset_refs=(
                        "SYNTH-3.0x10.0",
                        "SYNTH-4.0x10.0",
                        "SYNTH-4.0x11.5",
                        "SYNTH-5.0x10.0",
                    ),
                ),
                measurement=meas_cfg,
                cost_inputs=cost_inputs,
            ),
            graft_scenarios=(graft_scenario,),
        )
        decision_cfg = DecisionConfig(
            version="SYNTH-FULL-R46-DEC-1",
            approved_by=reviewer,
            constraints=(
                Constraint("C-CANAL-CLR", "clearance_canal_effective_mm", ">=", SYNTH_MIN_CANAL_CLR_EFF_MM, source="synthetic-full-e2e"),
                Constraint("C-CANAL-COL", "collision_canal", "==", False, source="synthetic-full-e2e"),
                Constraint("C-ROOT-COL", "collision_root", "==", False, source="synthetic-full-e2e"),
                Constraint("C-WALL-EFF", "min_bone_wall_effective_mm", ">=", SYNTH_MIN_WALL_EFF_MM, source="synthetic-full-e2e"),
                Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-full-e2e"),
            ),
            objectives=(
                Objective("estimated_cost_vnd", "min"),
                Objective("intervention_level", "min"),
                Objective("max_width_deficit_mm", "min"),
                Objective("prosthetic_angle_deg", "min"),
            ),
        )
        graft_type = "gbr"
        bone_quality_note = f"Khuyết nhẹ mặt ngoài vùng mào xương trên phantom tổng hợp R{fdi_detected}."
        adapter_base_masks: dict[str, Any] = {
            "bone": bone_lm,
            "mandibular_canal": canal_lm,
            "adjacent_roots": roots_lm,
        }
        adapter_graft_target = target_occ
    elif fdi_detected == 16:
        meta_r16 = PS.write_sinus_phantom(cbct_src, mucosa_thickness_mm=3.0, noise_sd=0.0, seed=spec.seed)
        cbct_rec = register_source(case_dir, "cbct_dicom", cbct_src)
        verify_integrity(case_dir)
        assert compute_original_name_hash(case_dir, cbct_src.name) == cbct_rec["original_name_sha256"]
        vol = load_series(case_dir / cbct_rec["stored_path"])

        bone_lm = LabelMap.from_volume(meta_r16["bone_mask"], vol)
        cavity_lm = LabelMap.from_volume(meta_r16["sinus_cavity_mask"], vol)
        mucosa_lm = LabelMap.from_volume(meta_r16["mucosa_mask"], vol)
        x, y, z = P.voxel_world(vol.affine, vol.data.shape)
        lift_box = (
            (np.abs(x) <= PS.SINUS_HALF_W_X)
            & (np.abs(y) <= 6.0)
            & (z >= PS.SINUS_FLOOR_Z)
            & (z <= PS.SINUS_FLOOR_Z + 5.5)
        )
        target_lift_lm = LabelMap.from_volume(bone_lm.data | lift_box, vol)
        aug_mask, aug_info = planned_augmentation(target_lift_lm, bone_lm, vol)
        eff_bone_arr = bone_lm.data.copy()
        eff_bone_arr[aug_mask.bbox_slices] |= aug_mask.data
        eff_bone_lm = LabelMap(eff_bone_arr, bone_lm.affine)

        r16_catalog = [
            CatalogItem("SYNTHETIC_MFG", "SYNTH-Line", "SYNTH-4.0x3.5", 4.0, 3.5, "short", "SYNTH-RP-4.0"),
            *[
                it
                for it in base_catalog
                if it.ref in {"SYNTH-3.5x8.5", "SYNTH-4.0x8.5", "SYNTH-4.0x10.0", "SYNTH-4.0x11.5"}
            ],
        ]
        prosthetic = ProstheticTarget(
            site_fdi=fdi_detected,
            ideal_platform_lps=(0.0, 0.0, 5.3),
            ideal_axis_lps=(0.0, 0.0, 1.0),
            buccolingual_dir_lps=(1.0, 0.0, 0.0),
            prosthetic_space_mm=10.0,
        )
        # Leave planned_sinus_elevation_mm=None so planner uses canonical implant_sinus_protrusion_mm.
        graft_scenario = GraftScenario(
            graft_type="sinus_lift_lateral",
            indicated_by=reviewer,
            target_bone=target_lift_lm,
            scenario_note="Synthetic lateral sinus floor elevation via canonical protrusion",
        )
        planner_input = PlannerInput(
            case_ref=spec.case_id,
            volume=vol,
            masks=AnatomyMasks(
                bone=bone_lm,
                mandibular_canal=None,
                maxillary_sinus=cavity_lm,
                sinus_mucosa=mucosa_lm,
            ),
            prosthetic=prosthetic,
            catalog=r16_catalog,
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                search_grid=SearchGridConfig(
                    apical_offsets_mm=(0.0,),
                    buccolingual_offsets_mm=(0.0, 0.5),
                    mesiodistal_offsets_mm=(0.0,),
                    tilt_angles_deg=(0.0, 10.0),
                    tilt_azimuths_deg=(0.0,),
                    max_candidates=200,
                ),
                measurement=meas_cfg,
                cost_inputs=cost_inputs,
            ),
            graft_scenarios=(graft_scenario,),
        )
        decision_cfg = DecisionConfig(
            version="SYNTH-FULL-R16-DEC-1",
            approved_by=reviewer,
            constraints=(
                Constraint("C-RBH-POS", "residual_bone_height_mm", ">", 0.0, source="synthetic-full-e2e"),
                Constraint("C-WALL-EFF", "min_bone_wall_effective_mm", ">=", SYNTH_MIN_WALL_EFF_MM, source="synthetic-full-e2e"),
                Constraint("C-CONTAINMENT", "bone_containment_ratio", ">=", SYNTH_MIN_CONTAINMENT_RATIO, source="synthetic-full-e2e"),
                Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-full-e2e"),
            ),
            objectives=(
                Objective("estimated_cost_vnd", "min"),
                Objective("intervention_level", "min"),
                Objective("min_bone_wall_effective_mm", "max"),
                Objective("platform_offset_mm", "min"),
                Objective("prosthetic_angle_deg", "min"),
            ),
        )
        graft_type = "sinus_lift_lateral"
        bone_quality_note = f"Mào xương dưới xoang chiều cao hạn chế kèm dày niêm mạc xoang tổng hợp R{fdi_detected}."
        adapter_base_masks = {
            "bone": bone_lm,
            "maxillary_sinus": cavity_lm,
        }
        adapter_graft_target = target_lift_lm
    else:
        raise ValueError(f"Unsupported fdi_detected from ivn.pano: {fdi_detected!r}")

    # A11-12: đường MẶC ĐỊNH = lưới planner + chọn catalog BSR (A12) + tinh chỉnh VNS BSR (A06), tham số từ preset có nhãn.
    _presets = load_planning_presets()
    _plan_res = plan_default(
        planner_input,
        planned_size=planned_size_for_fdi(_presets, fdi_detected),
        presets=_presets,
    )
    evaluated_plans = list(_plan_res.candidates)
    state["planning_provenance"] = _plan_res.provenance
    for c in evaluated_plans:
        assert set(c.metrics.keys()) == set(PLANNER_CANONICAL_METRIC_NAMES)

    decision_candidates = _planner_outputs_to_decision_candidates(evaluated_plans)
    cand_by_id = {c.id: c for c in decision_candidates}
    dec_res = decide(decision_candidates, decision_cfg)
    rbh_unknown = fdi_detected == 16 and any(
        c.metrics.get("residual_bone_height_mm") is None for c in decision_candidates
    )
    if rbh_unknown:
        # K11h (Owner A 10/12): RBH not certified (mixed cells) -> UNKNOWN. The safety gate
        # (C-RBH-POS) stays CLOSED: nothing passes automatically. For the demo, options are shown
        # in a separate REVIEW configuration (no RBH constraint) whose version says so; every
        # option needs clinician confirmation. The display RBH is never used as a gate value.
        assert dec_res.no_feasible
        assert all(
            any("residual_bone_height_mm" in str(r) for r in reasons)
            for reasons in dec_res.rejected.values()
        )
        decision_cfg = DecisionConfig(
            version=decision_cfg.version + "-REVIEW-RBH-UNKNOWN",
            approved_by=decision_cfg.approved_by,
            constraints=tuple(c for c in decision_cfg.constraints if c.id != "C-RBH-POS"),
            objectives=decision_cfg.objectives,
        )
        dec_res = decide(decision_candidates, decision_cfg)
    assert not dec_res.no_feasible
    assert len(dec_res.pareto) >= 2

    if fdi_detected == 46:
        selected_id = "SYNTH-3.0x10.0__p0000__gbr_0"
        baseline_id = "SYNTH-3.0x10.0__p0000__none"
        assert selected_id in dec_res.pareto
    else:
        selected_id = "SYNTH-3.5x8.5__p0000__sinus_lift_lateral_0"
        baseline_id = "SYNTH-4.0x3.5__p0000__none"
        assert selected_id in dec_res.pareto
        assert baseline_id in dec_res.pareto
    selected_cand = cand_by_id[selected_id]
    baseline_cand = cand_by_id[baseline_id]

    # Verify Planner -> Adapter consistency on top selected candidate AND non-graft baseline.
    for check_cand in (selected_cand, baseline_cand):
        masks_arg = dict(adapter_base_masks)
        if check_cand.plan.graft_type != "none":
            masks_arg["target_bone"] = adapter_graft_target
        _assert_planner_adapter_parity(
            check_cand,
            vol=vol,
            masks_for_adapter=masks_arg,
            meas_cfg=meas_cfg,
            price_catalog=price_catalog_raw,
            cost_inputs=cost_inputs,
            prosthetic=prosthetic,
            site_fdi=fdi_detected,
        )

    if fdi_detected == 16:
        rbh_check = residual_bone_height(
            bone_lm,
            cavity_lm,
            vol,
            site_lps=selected_cand.plan.platform_lps,
            axis_lps=selected_cand.plan.axis_lps,
            error_budget_mm=meas_cfg.error_budget_mm,
        )
        expected_protrusion = implant_sinus_protrusion_mm(
            rbh_check,
            selected_cand.plan.platform_lps,
            selected_cand.plan.axis_lps,
            selected_cand.plan.length_mm,
        )
        # K11h: the lift bound is proven (>= truth) or fails closed to L; never below the exact value.
        assert selected_cand.metrics["sinus_lift_mm"] >= (expected_protrusion or 0.0) - 1e-6
        assert selected_cand.metrics["sinus_lift_mm"] <= selected_cand.plan.length_mm + 1e-6
        lb_sel = selected_cand.metrics["residual_bone_height_mm"]
        if lb_sel is None:
            assert rbh_unknown and rbh_check.provenance["rbh_status"] == "UNKNOWN"
        else:
            assert lb_sel <= PS.GT_RBH_MM + 1e-6

    # Stage 4: Options + ReviewGraph + Cost.
    exported, priced, presented_cost = _advance_options_and_cost_through_review_graph(
        review_graph,
        dec_res,
        decision_candidates,
        cand_by_id,
        cost_inputs,
        validated_price_catalog,
        reviewer=reviewer,
    )
    selected_priced = next(p for p in priced if p["id"] == selected_id)
    selected_presented_cost = next(p for p in presented_cost if p["id"] == selected_id)

    # Stage 5: KnowledgeBase linked to case_dir + ekb_report subprocess.
    expected_kb_path = case_knowledge_base_path(case_dir)
    kb = KnowledgeBase.for_case(case_dir)
    assert kb.path == expected_kb_path
    rid = kb.record_proposal(
        case_ref=spec.case_id,
        site_fdi=fdi_detected,
        candidates=decision_candidates,
        result=dec_res,
        config=decision_cfg,
    )

    if fdi_detected == 46:
        approved_plan = selected_cand.plan
        rev_out = kb.record_review(
            rid,
            reviewer=reviewer,
            verdict="accepted",
            base_candidate_id=selected_id,
            approved_plan=approved_plan,
            reasons={},
            flagged_violation_ids=[],
            planning_minutes=10.0,
            baseline_minutes=40.0,
        )
        assert rev_out["changed"] == []
    else:
        approved_plan = ImplantPlan(
            implant_kind=selected_cand.plan.implant_kind,
            diameter_mm=selected_cand.plan.diameter_mm,
            length_mm=selected_cand.plan.length_mm,
            platform_lps=(
                selected_cand.plan.platform_lps[0],
                selected_cand.plan.platform_lps[1] + 0.25,
                selected_cand.plan.platform_lps[2],
            ),
            axis_lps=selected_cand.plan.axis_lps,
            graft_type=selected_cand.plan.graft_type,
            graft_volume_mm3=selected_cand.plan.graft_volume_mm3,
            catalog_ref=selected_cand.plan.catalog_ref,
        )
        rev_out = kb.record_review(
            rid,
            reviewer=reviewer,
            verdict="edited",
            base_candidate_id=selected_id,
            approved_plan=approved_plan,
            reasons={
                "platform_shift_mm": {"code": "prosthetic_axis", "text": "Synthetic 0.25 mm centering"},
                "apex_shift_mm": {"code": "prosthetic_axis", "text": "Translated parallel"},
            },
            flagged_violation_ids=[],
            planning_minutes=15.0,
            baseline_minutes=60.0,
        )
        assert set(rev_out["changed"]) == {"platform_shift_mm", "apex_shift_mm"}

    kb.record_followup(
        rid,
        by=reviewer,
        date=SYNTH_FOLLOWUP_DATE,
        outcome={"status": "synthetic_ok", "stability_note": "synthetic_followup_recorded"},
    )
    n_events, last_hash = kb.verify()
    assert n_events == 3
    assert last_hash is not None and len(last_hash) == 64

    tol_path = tmp_path / f"r{fdi_detected}_tolerance.json"
    tol_path.write_text(
        json.dumps(
            {
                "position_mm": 0.5,
                "angle_deg": 3.0,
                "diameter_mm": 0.0,
                "length_mm": 0.0,
                "approved_by": reviewer,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    ekb_report_json, csv_rows = _run_ekb_report_cli(
        expected_kb_path, tol_path, case_dir / "exports" / "ekb_report"
    )
    assert ekb_report_json["n_proposals"] == 1
    assert ekb_report_json["n_reviewed"] == 1
    assert ekb_report_json["kb_records_verified"] == 3
    assert ekb_report_json["last_hash"] == last_hash
    assert len(csv_rows) == 1
    assert csv_rows[0]["site_fdi"] == str(fdi_detected)

    # Stage 6: Measurements + Case JSON + explain + report_guard + PDF + strict PDF grounding.
    selected_imp = Implant(
        entry_lps=selected_cand.plan.platform_lps,
        apex_lps=selected_cand.plan.apex_lps,
        diameter_mm=selected_cand.plan.diameter_mm,
        catalog_ref=selected_cand.plan.catalog_ref,
    )
    depths = (
        [float(i) for i in range(int(selected_cand.plan.length_mm) + 1)]
        if fdi_detected == 46
        else [0.0, 2.0, 4.0, 6.0, 8.5]
    )
    prof_before = width_profile(bone_lm, vol, selected_imp, prosthetic.buccolingual_dir_lps, depths)
    prof_after = width_profile(eff_bone_lm, vol, selected_imp, prosthetic.buccolingual_dir_lps, depths)
    width_before = width_deficit(prof_before, selected_cand.plan.diameter_mm, SYNTH_MIN_WALL_MM)
    width_after = width_deficit(prof_after, selected_cand.plan.diameter_mm, SYNTH_MIN_WALL_MM)

    if fdi_detected == 46:
        measurements = [
            {
                "id": "m-r46-canal",
                "type": "clearance_mandibular_canal",
                "review_status": "approved",
                "unit": "mm",
                "value_mm": selected_cand.metrics["clearance_canal_mm"],
                "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
                "value_after_budget_mm": selected_cand.metrics["clearance_canal_effective_mm"],
                "discretization_mm": selected_cand.metrics["discretization_uncertainty_mm"],
                "collision": selected_cand.metrics["collision_canal"],
            },
            {
                "id": "m-r46-min-wall",
                "type": "min_bone_wall",
                "review_status": "approved",
                "unit": "mm",
                "value_mm": selected_cand.metrics["min_bone_wall_mm"],
                "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
                "value_after_budget_mm": selected_cand.metrics["min_bone_wall_effective_mm"],
            },
        ]
    else:
        _rbh_raw = selected_cand.metrics["residual_bone_height_mm"]
        # K11h: UNKNOWN -> the clinician measures by hand (synthetic stand-in = phantom truth) and
        # approves; the note says the algorithm did NOT certify it. Never a certified-looking number.
        rbh_manual_note = None
        if _rbh_raw is None:
            rbh_val = float(PS.GT_RBH_MM)
            rbh_manual_note = (
                "UNKNOWN: chưa chứng nhận (ô hỗn hợp), cần bác sĩ đo tay xác nhận; "
                "giá trị là đo tay MÔ PHỎNG (synthetic, lấy từ phantom, reviewer tổng hợp), không phải cận chứng nhận của thuật toán"
            )
        else:
            rbh_val = float(_rbh_raw)
        measurements = [
            {
                "id": (
                    "m-r16-rbh" if not (rbh_manual_note is not None) else "m-r16-rbh đo tay mô phỏng (synthetic, reviewer tổng hợp), KHÔNG phải số chứng nhận"
                ),
                "type": "residual_bone_height",
                # K11h: UNKNOWN -> no number is invented; clinician must measure/confirm.
                "review_status": "approved",
                **({"note": rbh_manual_note} if rbh_manual_note else {}),
                "unit": "mm",
                "value_mm": rbh_val,
                "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
                "value_after_budget_mm": round(rbh_val - SYNTH_ERROR_BUDGET_MM, 6),
                "discretization_mm": selected_cand.metrics["discretization_uncertainty_mm"],
            },
            {
                "id": "m-r16-sinus-clr",
                "type": "clearance_maxillary_sinus",
                "review_status": "approved",
                "unit": "mm",
                "value_mm": selected_cand.metrics["clearance_sinus_mm"],
                "error_budget_mm": SYNTH_ERROR_BUDGET_MM,
                "value_after_budget_mm": selected_cand.metrics["clearance_sinus_effective_mm"],
                "discretization_mm": selected_cand.metrics["discretization_uncertainty_mm"],
                "collision": selected_cand.metrics["collision_sinus"],
            },
        ]

    case_data = _build_full_chain_case_json(
        case_id=spec.case_id,
        site_fdi=fdi_detected,
        vol=vol,
        cbct_rec=cbct_rec,
        pano_rec=pano_rec,
        mesh_recs=mesh_recs,
        reg_tre_mm=float(reg_res.heldout_tre_mm),
        mesh_qc_ok=mesh_qc_ok,
        selected_cand=selected_cand,
        approved_plan=approved_plan,
        decision_cfg=decision_cfg,
        decision_res=dec_res,
        exported_options=exported,
        priced_options=priced,
        presented_cost_options=presented_cost,
        selected_priced=selected_priced,
        selected_presented_cost=selected_presented_cost,
        measurements=measurements,
        width_before=width_before,
        width_after_target=width_after,
        aug_info=aug_info,
        graft_type=graft_type,
        review_graph=review_graph,
        bone_quality_note=bone_quality_note,
        kb_summary_note=(
            f"F02_FDI={fdi_detected}, F07_BiteClr={round(float(bite_res.occlusal_clearance_mm), 3)}, "
            f"EKB_events={n_events}, last_hash={last_hash}"
        ),
        reviewer=reviewer,
        price_catalog_version=validated_price_catalog["version"],
    )

    # Draft PDF MUST fail closed before export.
    draft_case = {
        **case_data,
        "review_status": "draft_ai",
        "clinician_approval": {**case_data["clinician_approval"], "status": "draft_ai"},
        "cost": {
            **case_data["cost"],
            "review_status": "draft_ai",
            "approved": False,
            "options": [],
        },
        "options": [
            {
                **opt,
                "review_status": "draft_ai",
                "approved": False,
                **({"cost_summary": None} if "cost_summary" in opt else {}),
            }
            for opt in case_data["options"]
        ],
    }
    draft_json_path = case_dir / "exports" / f"draft_r{fdi_detected}.json"
    draft_json_path.write_text(
        json.dumps(draft_case, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    blocked_pdf = case_dir / "exports" / f"blocked_r{fdi_detected}.pdf"
    with pytest.raises(ReportPDFError, match="require_approved"):
        generate_report_pdf_from_file(draft_json_path, blocked_pdf, require_approved=True)
    assert not blocked_pdf.exists()

    case_json_path = case_dir / "exports" / f"case_r{fdi_detected}.json"
    case_json_path.write_text(
        json.dumps(case_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    validated = validate_case_file(case_json_path)

    expl = explain_case(validated, audience="patient", require_approved_for_patient=True)
    assert expl.used_fallback is False
    assert guard_check_text(expl.text, validated) == []

    bad_expl = explain_case(
        validated,
        llm_fn=lambda _p: "Số đo bịa đặt 99.99 mm, mật độ 750 HU.",
        audience="patient",
        provider_name="mock-bad-llm",
    )
    assert bad_expl.used_fallback is True
    assert "99.99" not in bad_expl.text

    pdf_path = case_dir / "exports" / f"bao_cao_r{fdi_detected}.pdf"
    out_pdf, captured_texts = _generate_pdf_with_draw_capture(
        case_json_path,
        pdf_path,
        require_approved=True,
        narrative_text=expl.text,
        monkeypatch=monkeypatch,
    )
    assert out_pdf == pdf_path

    total_vnd_str = f"{selected_priced['total_vnd']:,}".replace(",", ".") + " VND"
    _assert_pdf_grounded_and_matches_pano_fdi(
        pdf_path,
        captured_texts,
        validated,
        pano_target_fdi=int(pano_fdi.target_site_fdi),
        expected_option_codes=[opt["id"] for opt in validated["options"]],
        expected_present_tokens=[
            spec.case_id,
            total_vnd_str,
            "không đo được",
            *(["UNKNOWN", "đo tay", "mô phỏng", "synthetic", "KHÔNG phải số chứng nhận"] if rbh_unknown else []),  # K11h: label must be in the PDF
        ],
    )

    # Dữ liệu bổ sung cho cảnh demo trong Slicer (scripts/run_demo.py -> demo_case).
    state.update(
        {
            "volume": vol,
            "masks": dict(adapter_base_masks),
            "effective_bone": eff_bone_lm,
            "prosthetic": prosthetic,
            "approved_plan": approved_plan,
            "candidates": decision_candidates,
            "decision_result": dec_res,
            "decision_config": decision_cfg,
            "exported_options": exported,
            "priced_options": priced,
            "presented_cost_options": presented_cost,
            "measurements": measurements,
            "case_json_path": case_json_path,
            "case_data": validated,
            "reviewer": reviewer,
        }
    )

    return {
        "case_dir": case_dir,
        "pano_res": pano_res,
        "pano_fdi": pano_fdi,
        "fdi_suggestion": pano_fdi.fdi_suggestion,
        "fdi_detected": fdi_detected,
        "reg_res": reg_res,
        "bite_res": bite_res,
        "selected_cand": selected_cand,
        "kb_verify": (n_events, last_hash),
        "pdf_path": pdf_path,
    }


# ---------------------------------------------------------------------------
# Required Full-Chain E2E Tests
# ---------------------------------------------------------------------------


def test_e2e_full_chain_r46_pano_reg_bite_to_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full-chain R46: F02 pano -> F07 reg+bite -> planner -> adapter -> decide -> options -> KB -> ekb_report -> PDF."""
    out = _run_full_chain_pipeline(
        _FullChainSpec(
            case_id="IVN-FULL-R46-001",
            arch_scenario="missing_r46",
            bite_mode="clean_r46",
            src_patient_prefix="Nguyen_Van_A",
            seed=46,
        ),
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    assert out["pano_fdi"].target_site_fdi == 46
    assert out["fdi_detected"] == 46
    assert 46 in {c.fdi for c in out["pano_fdi"].missing_site_candidates}
    assert 36 in out["pano_fdi"].present_fdi
    suggestion = out["fdi_suggestion"]
    assert suggestion is out["pano_fdi"].fdi_suggestion
    assert suggestion.status == "ok"
    assert suggestion.review_status == "draft_ai"
    assert suggestion.requires_doctor_confirmation is True
    assert len(suggestion.teeth) == 31
    assert {tooth.fdi for tooth in suggestion.teeth} == set(PA.PERMANENT_FDI_ALL) - {46}
    assert out["reg_res"].gate.passed is True
    assert out["bite_res"].passed is True
    assert out["bite_res"].occlusal_clearance_mm == pytest.approx(0.25, abs=0.10)
    assert out["bite_res"].interpenetration_mm <= 0.05
    assert out["pdf_path"].is_file()


def test_e2e_full_chain_r16_pano_reg_bite_to_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full-chain R16: F02 pano -> F07 reg+bite -> sinus planner -> adapter -> decide -> options -> KB -> ekb_report -> PDF."""
    out = _run_full_chain_pipeline(
        _FullChainSpec(
            case_id="IVN-FULL-R16-001",
            arch_scenario="missing_r16",
            bite_mode="noisy_r16",
            src_patient_prefix="Tran_Thi_B",
            seed=16,
        ),
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    assert out["pano_fdi"].target_site_fdi == 16
    assert out["fdi_detected"] == 16
    assert 16 in {c.fdi for c in out["pano_fdi"].missing_site_candidates}
    assert 26 in out["pano_fdi"].present_fdi
    suggestion = out["fdi_suggestion"]
    assert len(suggestion.teeth) == 31
    assert {tooth.fdi for tooth in suggestion.teeth} == set(PA.PERMANENT_FDI_ALL) - {16}
    assert out["reg_res"].gate.passed is True
    assert out["bite_res"].passed is True
    assert out["bite_res"].occlusal_clearance_mm is not None
    assert out["bite_res"].occlusal_clearance_mm == pytest.approx(0.25, abs=0.15)
    assert out["bite_res"].interpenetration_mm is not None
    assert out["bite_res"].interpenetration_mm <= 0.05
    assert out["selected_cand"].metrics["sinus_lift_mm"] > 0.0
    assert out["pdf_path"].is_file()


def test_pano_numbering_abstains_when_segmented_teeth_are_missing_or_ambiguous(tmp_path: Path) -> None:
    ph = PA.build_arch_phantom(scenario="upper_only_full")
    volume = ph["volume"]
    arch = fit_arch_curve(
        ph["control_points_lps"], config=SYNTH_PANO_CONFIG, arch_jaw="upper", volume=volume,
    )
    seg_config = SegRunnerConfig(
        device="cpu", backend="nnunet_cli", cache_dir=tmp_path / "cache", model_version="synthetic-arch",
    )
    missing = run_segmentation(
        volume, seg_config, runner_fn=lambda *_: ph["bone_mask"].data.astype(np.uint8)
    )
    missing_result = assign_fdi_numbers(
        missing, volume, arch, config=SYNTH_PANO_CONFIG, fdi_config=SYNTH_FDI_CONFIG,
    )
    assert missing_result.status == missing_result.fdi_suggestion.status == "not_computable"
    assert missing_result.fdi_suggestion.reason == "missing_teeth_mask"
    assert missing_result.fdi_suggestion.teeth == ()
    assert missing_result.target_site_fdi is None

    # The original synthetic tooth labels are masked as unresolved by the existing
    # midline gate. The solver must not replace either incisor with a guessed label.
    segmentation = run_segmentation(
        volume, replace(seg_config, model_version="synthetic-teeth"),
        runner_fn=lambda *_: ph["teeth_mask"].data.astype(np.uint8) * 3,
    )
    config = replace(SYNTH_PANO_CONFIG, midline_tolerance_mm=5.0)
    result = assign_fdi_numbers(segmentation, volume, arch, config=config, fdi_config=SYNTH_FDI_CONFIG)
    suggestion = result.fdi_suggestion
    assert result.status == suggestion.status == "not_computable"
    assert suggestion.reason == "unresolved_tooth_labels"
    assert suggestion.review_status == "draft_ai"
    assert suggestion.requires_doctor_confirmation is True
    assert len(suggestion.teeth) == 16
    assert [tooth.fdi for tooth in suggestion.teeth if "midline_ambiguous" in tooth.flags] == [None, None]
    assert {tooth.fdi for tooth in suggestion.teeth if tooth.fdi is not None} == set(range(12, 19)) | set(range(22, 29))
    assert result.target_site_fdi is None
    assert result.missing_site_candidates == ()


def test_e2e_full_chain_mirrored_bite_stops_fail_closed_no_passing_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adversarial mirrored bite (det=-1) MUST abort fail-closed before planning, decision, and PDF export."""
    reviewer = _load_verified_synthetic_reviewer()
    review_graph = _build_full_chain_review_graph()
    trace: dict[str, Any] = {}

    # Track downstream stages to prove `_run_full_chain_pipeline` aborts BEFORE planning/decision/PDF run.
    downstream_calls = {"planner": 0, "decide": 0, "pdf": 0}
    orig_plan = plan_candidates
    orig_decide = decide
    orig_pdf = generate_report_pdf_from_file

    def _spy_plan(*args: Any, **kwargs: Any) -> Any:
        downstream_calls["planner"] += 1
        return orig_plan(*args, **kwargs)

    def _spy_decide(*args: Any, **kwargs: Any) -> Any:
        downstream_calls["decide"] += 1
        return orig_decide(*args, **kwargs)

    def _spy_pdf(*args: Any, **kwargs: Any) -> Any:
        downstream_calls["pdf"] += 1
        return orig_pdf(*args, **kwargs)

    monkeypatch.setattr(sys.modules[__name__], "plan_candidates", _spy_plan)
    monkeypatch.setattr(sys.modules[__name__], "decide", _spy_decide)
    monkeypatch.setattr(sys.modules[__name__], "generate_report_pdf_from_file", _spy_pdf)

    with pytest.raises(FullChainGateError, match="bite alignment gate failed"):
        _run_full_chain_pipeline(
            _FullChainSpec(
                case_id="IVN-FULL-MIRROR-001",
                arch_scenario="missing_r46",
                bite_mode="reflect_bite",
                src_patient_prefix="Le_Van_C",
                seed=23,
            ),
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            review_graph=review_graph,
            trace=trace,
        )

    assert trace["pano_fdi"].target_site_fdi == 46
    assert trace["fdi_detected"] == 46
    assert trace["reg_res"].gate.passed is True
    assert trace["bite_res"].passed is False
    assert trace["bite_res"].det_rotation_bite == pytest.approx(-1.0, abs=1e-4)
    assert len(trace["bite_res"].reasons) >= 1
    assert "det_rotation_bite" in trace["bite_res"].reasons

    # Downstream stages NEVER ran, ReviewGraph stays fail-closed, KB is empty, NO PDF exists.
    assert downstream_calls == {"planner": 0, "decide": 0, "pdf": 0}
    assert review_graph.can_render("bite_alignment") is False
    assert review_graph.can_render("segmentation_masks") is False
    assert review_graph.can_render("implant_candidates") is False
    assert review_graph.can_render("approved_plan") is False
    assert review_graph.can_render("report_bundle") is False
    with pytest.raises(ReviewError):
        review_graph.transition("segmentation_masks", "approved", by=reviewer)

    kb = KnowledgeBase.for_case(trace["case_dir"])
    assert kb.verify() == (0, None)
    assert list(tmp_path.rglob("*.pdf")) == []


def test_e2e_full_chain_file_is_python39_compatible() -> None:
    src_path = Path(__file__).resolve()
    ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path), feature_version=(3, 9))

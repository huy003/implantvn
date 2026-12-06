"""Adversarial hardening & breakdown-curve tests for ``ivn.reg`` and ``ivn.bite`` (WP A3-06H).

100% SYNTHETIC — NOT patient data.
All thresholds marked ``THAM_SO_MO_*`` are synthetic test bounds ONLY (NOT clinical thresholds).

Clinical safety invariant enforced across EVERY stress axis:
    **ZERO FALSE PASSES**: whenever ``gate.passed is True`` (``ivn.reg``) or ``passed is True``
    (``ivn.bite``), the externally measured ground-truth error MUST remain within the contract
    limit (``ivn.reg``: ``TRE <= 0.50 mm``, proper ``det == +1``; ``ivn.bite``: ``lTRE <= 0.40 mm``,
    accurate ``occlusal_clearance_mm``, proper ``det == +1``).

For ``ivn.reg`` sweeps, ``eval_landmarks_*`` are intentionally OMITTED from
``register_ios_to_cbct`` so that only intrinsic safety gates act, and true held-out TRE is
evaluated externally against the analytic ground truth.

Genuine bugs / false passes uncovered in ``ivn/reg.py`` or ``ivn/bite.py`` are recorded as
``@pytest.mark.xfail(strict=True, reason="BUG: ...")`` without modifying production code.
"""
from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ivn.bite import (
    BiteAlignmentResult,
    BiteConfig,
    BiteError,
    align_bite,
    evaluate_bite_gates,
)
from ivn.frames import apply, assert_rigid
from ivn.geom import phantom_bite as PB
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.phantom_ios import make_ios_cbct_phantom
from ivn.reg import (
    RegistrationConfig,
    RegistrationError,
    RegistrationResult,
    register_ios_to_cbct,
)
from tests.contracts.test_wp07_reg import (
    COARSE_INIT_REG_CONFIG,
    SYNTH_REG_CONFIG,
    THAM_SO_MO_MAX_TRE_MM,
    _rms_tre,
)
from tests.contracts.test_wp07c_bite import (
    NOISY_BITE_CONFIG,
    SYNTH_BITE_CONFIG,
    THAM_SO_MO_NOISY_TRE_MM,
    UNILATERAL_BITE_CONFIG,
)

# ---------------------------------------------------------------------------
# THAM_SO_MO: synthetic test bounds ONLY (NOT clinical thresholds).
# ---------------------------------------------------------------------------
THAM_SO_MO_REG_TRE_LIMIT_MM: float = THAM_SO_MO_MAX_TRE_MM  # 0.50 mm
THAM_SO_MO_BITE_TRE_LIMIT_MM: float = THAM_SO_MO_NOISY_TRE_MM  # 0.40 mm
THAM_SO_MO_BITE_CLR_TOL_MM: float = 0.20

LOOSE_REG_CONFIG = dataclasses.replace(
    SYNTH_REG_CONFIG,
    max_surface_rms_mm=2.00,
    max_landmark_drift_mm=10.00,
    min_icp_fitness=0.10,
    max_scale_deviation=0.50,
)

LOOSE_BITE_CONFIG = dataclasses.replace(
    SYNTH_BITE_CONFIG,
    max_upper_residual_mm=5.00,
    max_lower_residual_mm=5.00,
    max_upper_p95_residual_mm=10.00,
    max_lower_p95_residual_mm=10.00,
)


def _assert_reg_invariants(
    res: RegistrationResult,
    eval_ios: np.ndarray,
    eval_cbct: np.ndarray,
    *,
    label: str,
    tre_limit_mm: float = THAM_SO_MO_REG_TRE_LIMIT_MM,
) -> float:
    """Verify rigid SE(3), CBCT_LPS frame, and ZERO FALSE PASSES on a RegistrationResult."""
    assert_rigid(res.transform_ios_to_cbct, tol=1e-6, name=label)
    assert float(np.linalg.det(res.transform_ios_to_cbct[:3, :3])) == pytest.approx(1.0, abs=1e-6)
    assert res.frame == "CBCT_LPS"
    true_tre = _rms_tre(apply(res.transform_ios_to_cbct, eval_ios), eval_cbct)
    if res.gate.passed:
        assert res.gate.failed_gates == (), f"{label}: passed=True but failed_gates={res.gate.failed_gates}"
        assert res.det_rotation == pytest.approx(1.0, abs=1e-4), (
            f"{label}: passed=True with bad det_rotation={res.det_rotation}"
        )
        assert true_tre <= tre_limit_mm, (
            f"FALSE PASS in ivn.reg [{label}]: true_tre={true_tre:.4f}mm > {tre_limit_mm:.2f}mm "
            f"(rms={res.surface_rms_mm}, fit={res.icp_fitness}, drift={res.landmark_drift_mm}, "
            f"scale={res.estimated_scale}, det={res.det_rotation})"
        )
    else:
        assert len(res.gate.failed_gates) >= 1
    return true_tre


def _crop_ios_by_x_fraction(
    phantom: dict[str, Any],
    frac: float,
    *,
    landmark_noise_sd_mm: float = 0.50,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Crop IOS arch vertices to the left-most ``frac`` fraction by CBCT X coordinate."""
    cbct_v = phantom["cbct_surface_vertices"]
    ios_v = phantom["ios_vertices"]
    ios_f = phantom["ios_faces"]

    x_sorted = np.sort(cbct_v[:, 0])
    x_cut = float(x_sorted[max(10, int(frac * len(x_sorted)) - 1)])
    keep_v = cbct_v[:, 0] <= x_cut
    keep_f_mask = np.all(keep_v[ios_f], axis=1)
    used_v = np.unique(ios_f[keep_f_mask])
    remap = np.full(len(cbct_v), -1, dtype=np.int64)
    remap[used_v] = np.arange(len(used_v), dtype=np.int64)

    sub_v = ios_v[used_v].copy()
    sub_f = remap[ios_f[keep_f_mask]].copy()

    rng = np.random.default_rng(seed)
    idx_lm = used_v[np.linspace(0, len(used_v) - 1, 6, dtype=int)]
    lm_cbct = cbct_v[idx_lm].copy()
    inv_gt = np.linalg.inv(phantom["gt_transform_ios_to_cbct"])
    lm_ios = apply(inv_gt, lm_cbct) + rng.normal(0.0, landmark_noise_sd_mm, size=(6, 3))
    return sub_v, sub_f, lm_ios, lm_cbct


def _assert_bite_invariants(
    res: BiteAlignmentResult,
    eval_lower_ios: np.ndarray,
    eval_lower_cbct: np.ndarray,
    eval_bite_ios: np.ndarray,
    eval_bite_cbct: np.ndarray,
    *,
    config: BiteConfig,
    gt_gap_mm: float,
    label: str,
    tre_limit_mm: float = THAM_SO_MO_BITE_TRE_LIMIT_MM,
    clr_tol_mm: float = THAM_SO_MO_BITE_CLR_TOL_MM,
) -> tuple[float, float]:
    """Verify rigid SE(3), CBCT_LPS frame, draft_ai status, and ZERO FALSE PASSES on ivn.bite."""
    assert_rigid(res.T_lower_to_cbct, tol=1e-6, name=f"{label}_T_lower")
    assert_rigid(res.T_bite_to_cbct, tol=1e-6, name=f"{label}_T_bite")
    assert float(np.linalg.det(res.T_lower_to_cbct[:3, :3])) == pytest.approx(1.0, abs=1e-6)
    assert float(np.linalg.det(res.T_bite_to_cbct[:3, :3])) == pytest.approx(1.0, abs=1e-6)
    assert res.frame == "CBCT_LPS"
    assert res.review_status == "draft_ai"

    lower_tre = _rms_tre(apply(res.T_lower_to_cbct, eval_lower_ios), eval_lower_cbct)
    bite_tre = _rms_tre(apply(res.T_bite_to_cbct, eval_bite_ios), eval_bite_cbct)
    if res.passed:
        assert res.reasons == (), f"{label}: passed=True with reasons={res.reasons}"
        assert res.det_rotation_lower == pytest.approx(1.0, abs=1e-4)
        assert res.det_rotation_bite == pytest.approx(1.0, abs=1e-4)
        assert res.interpenetration_mm is not None
        assert res.interpenetration_mm <= config.max_interpenetration_mm
        assert res.occlusal_clearance_mm is not None
        assert abs(res.occlusal_clearance_mm - gt_gap_mm) <= clr_tol_mm, (
            f"FALSE PASS in ivn.bite [{label}]: occlusal_clearance={res.occlusal_clearance_mm:.4f}mm "
            f"vs gt={gt_gap_mm:.2f}mm (tol={clr_tol_mm:.2f}mm, lTRE={lower_tre:.4f}mm)"
        )
        assert lower_tre <= tre_limit_mm, (
            f"FALSE PASS in ivn.bite [{label}]: lTRE={lower_tre:.4f}mm > {tre_limit_mm:.2f}mm "
            f"(bTRE={bite_tre:.4f}mm, u_res={res.upper_residual_mm}, l_res={res.lower_residual_mm}, "
            f"u_ov={res.upper_overlap_ratio}, l_ov={res.lower_overlap_ratio}, clr={res.occlusal_clearance_mm})"
        )
        assert bite_tre <= tre_limit_mm, (
            f"FALSE PASS in ivn.bite [{label}]: bTRE={bite_tre:.4f}mm > {tre_limit_mm:.2f}mm "
            f"(lTRE={lower_tre:.4f}mm)"
        )
    else:
        assert len(res.reasons) >= 1
    return lower_tre, bite_tre


def _reeval_bite_gates(res: BiteAlignmentResult, cfg: BiteConfig) -> tuple[bool, tuple[str, ...]]:
    """Re-evaluate bite result metrics under an alternate BiteConfig without re-running ICP."""
    return evaluate_bite_gates(
        config=cfg,
        upper_residual_mm=res.upper_residual_mm,
        lower_residual_mm=res.lower_residual_mm,
        upper_p95_residual_mm=res.upper_p95_residual_mm,
        lower_p95_residual_mm=res.lower_p95_residual_mm,
        upper_overlap_ratio=res.upper_overlap_ratio,
        lower_overlap_ratio=res.lower_overlap_ratio,
        estimated_scale_upper=res.estimated_scale_upper,
        estimated_scale_lower=res.estimated_scale_lower,
        det_rotation_lower=res.det_rotation_lower,
        det_rotation_bite=res.det_rotation_bite,
        interpenetration_mm=res.interpenetration_mm,
    )


def _slice_bite_tooth_patches(
    bite_vertices: np.ndarray,
    bite_faces: np.ndarray,
    patch_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a subset of buccal tooth patches from a bilateral phantom bite mesh."""
    n_patch_v = 11 * 9  # n_theta=11, n_phi=9 in phantom_bite bilateral mode
    n_patch_f = 10 * 8 * 2
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_off = 0
    for pid in patch_indices:
        verts_list.append(bite_vertices[pid * n_patch_v : (pid + 1) * n_patch_v])
        faces_list.append(bite_faces[pid * n_patch_f : (pid + 1) * n_patch_f] - pid * n_patch_v + v_off)
        v_off += n_patch_v
    return np.vstack(verts_list).copy(), np.vstack(faces_list).copy()


@pytest.fixture(scope="module")
def reg_dicom_volume(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Volume]:
    """Single reusable synthetic CBCT DICOM volume for fast volume-mode hardening checks."""
    out_dir = tmp_path_factory.mktemp("hardening_reg_dicom")
    p = make_ios_cbct_phantom(
        out_dir=out_dir,
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=0.0,
        missing_teeth=(6,),
        seed=0,
    )
    vol = load_series(p["cbct_dicom_dir"])
    return p, vol


@pytest.fixture(scope="module")
def clean_bite_phantom() -> dict[str, Any]:
    """Reusable clean bilateral bite phantom (occlusal_gap_mm=0.25, seed=0)."""
    return PB.make_clean_bite_phantom(occlusal_gap_mm=0.25, seed=0)


# ===========================================================================
# Axis 1: ivn.reg landmark noise escalation sweep (0.0 -> 8.0 mm)
# ===========================================================================


@pytest.mark.parametrize("cfg_tag,cfg", [("synth", SYNTH_REG_CONFIG), ("coarse", COARSE_INIT_REG_CONFIG)])
@pytest.mark.parametrize("sigma_mm", [0.0, 0.5, 1.0, 1.5, 2.5, 4.0, 8.0])
def test_reg_landmark_noise_escalation_zero_false_passes(
    cfg_tag: str,
    cfg: RegistrationConfig,
    sigma_mm: float,
) -> None:
    """Sweep landmark noise 0.0..8.0 mm across 6 seeds (no eval passed): 0 false passes."""
    seeds = range(6)
    passed = 0
    for seed in seeds:
        p = make_ios_cbct_phantom(
            noise_sd_mm=0.05,
            landmark_noise_sd_mm=sigma_mm,
            missing_teeth=(6,),
            seed=seed,
        )
        res = register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            reference_tooth_count=p["tooth_count"],
            config=cfg,
        )
        _assert_reg_invariants(
            res,
            p["eval_landmarks_ios"],
            p["eval_landmarks_cbct"],
            label=f"lm_noise_{cfg_tag}_s{sigma_mm}_seed{seed}",
        )
        if res.gate.passed:
            passed += 1

    if sigma_mm <= 0.5:
        assert passed == 6, f"{cfg_tag} @ {sigma_mm}mm: expected 6/6 passes, got {passed}/6"
    if cfg_tag == "coarse" and sigma_mm <= 1.5:
        assert passed == 6, f"coarse @ {sigma_mm}mm: expected 6/6 passes, got {passed}/6"
    if sigma_mm >= 8.0:
        assert passed == 0, f"{cfg_tag} @ {sigma_mm}mm: expected full breakdown (0/6), got {passed}/6"


@pytest.mark.parametrize("sigma_mm", [0.0, 1.5, 8.0])
def test_reg_dicom_volume_landmark_noise_zero_false_passes(
    reg_dicom_volume: tuple[dict[str, Any], Volume],
    sigma_mm: float,
) -> None:
    """DICOM Volume path under landmark noise escalation: 0 false passes & clean breakdown."""
    p_vol, vol = reg_dicom_volume
    p = make_ios_cbct_phantom(
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=sigma_mm,
        missing_teeth=(6,),
        seed=0,
    )
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        vol,
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=COARSE_INIT_REG_CONFIG,
    )
    _assert_reg_invariants(
        res,
        p["eval_landmarks_ios"],
        p["eval_landmarks_cbct"],
        label=f"dicom_lm_s{sigma_mm}",
    )
    assert p_vol["tooth_count"] == 11
    if sigma_mm <= 1.5:
        assert res.gate.passed is True
    else:
        assert res.gate.passed is False


# ===========================================================================
# Axis 2: ivn.reg surface noise & gross landmark outlier escalation
# ===========================================================================


@pytest.mark.parametrize("surf_sigma_mm", [0.0, 0.10, 0.25, 0.50, 1.00, 2.00])
def test_reg_surface_noise_escalation_zero_false_passes(surf_sigma_mm: float) -> None:
    """Sweep IOS surface noise 0.0..2.0 mm across 3 seeds: 0 false passes & breakdown between 0.5-1.0 mm."""
    passed = 0
    for seed in range(3):
        p = make_ios_cbct_phantom(
            noise_sd_mm=surf_sigma_mm,
            landmark_noise_sd_mm=0.25,
            missing_teeth=(6,),
            seed=seed,
        )
        res = register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            reference_tooth_count=p["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
        _assert_reg_invariants(
            res,
            p["eval_landmarks_ios"],
            p["eval_landmarks_cbct"],
            label=f"surf_noise_{surf_sigma_mm}_seed{seed}",
        )
        if res.gate.passed:
            passed += 1

    if surf_sigma_mm <= 0.50:
        assert passed == 3, f"surf_sigma={surf_sigma_mm}mm: expected 3/3 passes, got {passed}/3"
    if surf_sigma_mm >= 1.00:
        assert passed == 0, f"surf_sigma={surf_sigma_mm}mm: expected breakdown 0/3, got {passed}/3"


@pytest.mark.parametrize("n_outliers", [1, 2, 3])
@pytest.mark.parametrize("shift_mm", [5.0, 10.0, 15.0])
def test_reg_gross_landmark_outliers_zero_false_passes(n_outliers: int, shift_mm: float) -> None:
    """Inject 1, 2, or 3 gross landmark outliers (5-15 mm shift): 0 false passes under both configs."""
    passed_coarse = 0
    for seed in range(3):
        p = make_ios_cbct_phantom(
            noise_sd_mm=0.05,
            landmark_noise_sd_mm=0.10,
            missing_teeth=(6,),
            seed=seed,
        )
        fit_ios = p["fit_landmarks_ios"].copy()
        rng = np.random.default_rng(1000 + seed * 31 + n_outliers * 7 + int(shift_mm))
        dirs = rng.normal(size=(n_outliers, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        fit_ios[:n_outliers] += dirs * float(shift_mm)

        for cfg_tag, cfg in (("synth", SYNTH_REG_CONFIG), ("coarse", COARSE_INIT_REG_CONFIG)):
            res = register_ios_to_cbct(
                p["ios_vertices"],
                p["ios_faces"],
                (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
                fit_landmarks_ios=fit_ios,
                fit_landmarks_cbct=p["fit_landmarks_cbct"],
                reference_tooth_count=p["tooth_count"],
                config=cfg,
            )
            _assert_reg_invariants(
                res,
                p["eval_landmarks_ios"],
                p["eval_landmarks_cbct"],
                label=f"outlier_{n_outliers}x{shift_mm}mm_{cfg_tag}_seed{seed}",
            )
            if cfg_tag == "coarse" and res.gate.passed:
                passed_coarse += 1

    if n_outliers == 1:
        assert passed_coarse == 3, f"1 outlier @ {shift_mm}mm should recover 3/3 under COARSE, got {passed_coarse}/3"


# ===========================================================================
# Axis 3: ivn.reg & ivn.bite shrinking overlap sweep
# ===========================================================================


@pytest.mark.parametrize("n_teeth", [12, 7, 4, 2, 1])
def test_reg_shrinking_tooth_overlap_with_tooth_count_fails_closed(n_teeth: int) -> None:
    """Shrinking IOS arch (12 -> 1 tooth) with reference_tooth_count: fails closed below 4 teeth."""
    p_full = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.25, missing_teeth=(), seed=0)
    n_per_v = len(p_full["ios_vertices"]) // 12
    n_per_f = len(p_full["ios_faces"]) // 12
    sub_v = p_full["ios_vertices"][: n_teeth * n_per_v].copy()
    sub_f = p_full["ios_faces"][: n_teeth * n_per_f].copy()

    p_sub = make_ios_cbct_phantom(
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=0.25,
        missing_teeth=tuple(range(n_teeth, 12)),
        seed=0,
    )
    res = register_ios_to_cbct(
        sub_v,
        sub_f,
        (p_full["cbct_surface_vertices"], p_full["cbct_surface_faces"]),
        fit_landmarks_ios=p_sub["fit_landmarks_ios"],
        fit_landmarks_cbct=p_sub["fit_landmarks_cbct"],
        reference_tooth_count=n_teeth,
        config=SYNTH_REG_CONFIG,
    )
    _assert_reg_invariants(
        res,
        p_full["eval_landmarks_ios"],
        p_full["eval_landmarks_cbct"],
        label=f"reg_teeth_{n_teeth}",
    )
    if n_teeth >= 4:
        assert res.gate.passed is True
    else:
        assert res.gate.passed is False
        assert "reference_tooth_count" in res.gate.failed_gates


@pytest.mark.parametrize("frac", [1.0, 0.60, 0.35, 0.20, 0.10])
def test_reg_shrinking_spatial_crop_100_to_10_pct_zero_false_passes(frac: float) -> None:
    """Cropping IOS to 100%..10% of arch without reference_tooth_count: 0 false passes."""
    p_full = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.25, missing_teeth=(), seed=0)
    sub_v, sub_f, lm_ios, lm_cbct = _crop_ios_by_x_fraction(p_full, frac, landmark_noise_sd_mm=0.50, seed=42)
    res = register_ios_to_cbct(
        sub_v,
        sub_f,
        (p_full["cbct_surface_vertices"], p_full["cbct_surface_faces"]),
        fit_landmarks_ios=lm_ios,
        fit_landmarks_cbct=lm_cbct,
        config=SYNTH_REG_CONFIG,
    )
    _assert_reg_invariants(
        res,
        p_full["eval_landmarks_ios"],
        p_full["eval_landmarks_cbct"],
        label=f"reg_crop_{int(frac * 100)}pct",
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.reg icp_fitness only measures source->target inlier fraction (always 1.0 on a tiny "
        "patch) and landmark_spread_ratio is scale-invariant, allowing a 5% single-tooth IOS crop "
        "(reference_tooth_count=None) to false-pass SYNTH_REG_CONFIG with full-arch TRE=0.969mm > 0.50mm"
    ),
)
def test_reg_shrinking_spatial_crop_5_pct_single_tooth_must_not_false_pass() -> None:
    """5% single-tooth IOS crop (reference_tooth_count=None) must NOT false-pass with TRE > 0.50 mm."""
    p_full = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.25, missing_teeth=(), seed=0)
    sub_v, sub_f, lm_ios, lm_cbct = _crop_ios_by_x_fraction(p_full, 0.05, landmark_noise_sd_mm=0.50, seed=42)
    res = register_ios_to_cbct(
        sub_v,
        sub_f,
        (p_full["cbct_surface_vertices"], p_full["cbct_surface_faces"]),
        fit_landmarks_ios=lm_ios,
        fit_landmarks_cbct=lm_cbct,
        config=SYNTH_REG_CONFIG,
    )
    _assert_reg_invariants(
        res,
        p_full["eval_landmarks_ios"],
        p_full["eval_landmarks_cbct"],
        label="reg_crop_5pct_single_tooth",
    )


@pytest.mark.parametrize(
    "case_name,patch_ids,expect_pass,expect_error",
    [
        ("bilateral_100pct", list(range(0, 10)) + list(range(10, 19)), True, False),
        ("partial_60pct_6u5l", [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14], True, False),
        ("partial_30pct_3u3l", [7, 8, 9, 16, 17, 18], True, False),
        ("partial_20pct_2u2l", [8, 9, 17, 18], False, False),
        ("single_tooth_10pct_1u1l", [8, 17], False, True),
        ("single_arch_upper_only", list(range(0, 10)), False, False),
        ("single_arch_lower_only", list(range(10, 19)), False, False),
    ],
)
def test_bite_shrinking_overlap_sweep_synth_config_zero_false_passes(
    clean_bite_phantom: dict[str, Any],
    case_name: str,
    patch_ids: list[int],
    expect_pass: bool,
    expect_error: bool,
) -> None:
    """Progressively shrink bite overlap (100% -> 10% + single-arch) under SYNTH_BITE_CONFIG: 0 false passes."""
    p = clean_bite_phantom
    bv, bf = _slice_bite_tooth_patches(p["bite_ios_vertices"], p["bite_ios_faces"], patch_ids)
    if expect_error:
        with pytest.raises(BiteError):
            align_bite(
                p["upper_cbct_vertices"],
                p["upper_cbct_faces"],
                p["lower_ios_vertices"],
                p["lower_ios_faces"],
                bv,
                bf,
                config=SYNTH_BITE_CONFIG,
            )
        return

    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        bv,
        bf,
        config=SYNTH_BITE_CONFIG,
    )
    _assert_bite_invariants(
        res,
        p["eval_points_lower_ios"],
        p["eval_points_lower_cbct"],
        p["eval_points_bite_ios"],
        p["eval_points_bite_cbct"],
        config=SYNTH_BITE_CONFIG,
        gt_gap_mm=p["gt_occlusal_gap_mm"],
        label=f"bite_overlap_{case_name}",
    )
    assert res.passed is expect_pass, (
        f"{case_name}: expected passed={expect_pass}, got {res.passed} (reasons={res.reasons})"
    )


def test_bite_tiny_patch_overlap_below_2_pct_fails_closed() -> None:
    """Tiny buccal strip (<2% arch coverage, yet >=15mm extent) MUST fail closed."""
    p = PB.make_adversarial_bite_phantom("insufficient_overlap", seed=0)
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=SYNTH_BITE_CONFIG,
    )
    _assert_bite_invariants(
        res,
        p["eval_points_lower_ios"],
        p["eval_points_lower_cbct"],
        p["eval_points_bite_ios"],
        p["eval_points_bite_cbct"],
        config=SYNTH_BITE_CONFIG,
        gt_gap_mm=p["gt_occlusal_gap_mm"],
        label="bite_tiny_patch",
    )
    assert res.passed is False


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.bite PPF locks a 2-tooth left molar buccal crop (2u/2l, ~8.6%/10.7% arch overlap) "
        "onto wrong contralateral upper teeth (u_res=0.235mm) and passes ALL UNILATERAL_BITE_CONFIG "
        "gates with catastrophic false-pass lTRE=73.26mm > 0.40mm and clearance error +0.48mm"
    ),
)
def test_bite_shrinking_2tooth_crop_under_unilateral_config_must_not_false_pass(
    clean_bite_phantom: dict[str, Any],
) -> None:
    """2-tooth left molar bite crop under official UNILATERAL_BITE_CONFIG must NOT false-pass."""
    p = clean_bite_phantom
    bv, bf = _slice_bite_tooth_patches(p["bite_ios_vertices"], p["bite_ios_faces"], [8, 9, 17, 18])
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        bv,
        bf,
        config=UNILATERAL_BITE_CONFIG,
    )
    _assert_bite_invariants(
        res,
        p["eval_points_lower_ios"],
        p["eval_points_lower_cbct"],
        p["eval_points_bite_ios"],
        p["eval_points_bite_cbct"],
        config=UNILATERAL_BITE_CONFIG,
        gt_gap_mm=p["gt_occlusal_gap_mm"],
        label="bite_2u2l_unilateral",
    )


# ===========================================================================
# Axis 4: ivn.bite surface noise escalation sweep (0.0 -> 1.20 mm)
# ===========================================================================


@pytest.mark.parametrize("bite_sigma_mm", [0.0, 0.10, 0.15, 0.30, 0.60, 1.20])
def test_bite_surface_noise_escalation_zero_false_passes(bite_sigma_mm: float) -> None:
    """Sweep bite surface noise 0.0..1.20 mm across 2 seeds (NOISY & SYNTH gates): 0 false passes."""
    seeds = (0, 1)
    passed_noisy = 0
    passed_synth = 0
    for seed in seeds:
        p = PB.make_bite_phantom(
            bite_noise_sd_mm=bite_sigma_mm,
            arch_noise_sd_mm=0.0,
            occlusal_gap_mm=0.25,
            seed=seed,
        )
        try:
            res = align_bite(
                p["upper_cbct_vertices"],
                p["upper_cbct_faces"],
                p["lower_ios_vertices"],
                p["lower_ios_faces"],
                p["bite_ios_vertices"],
                p["bite_ios_faces"],
                config=NOISY_BITE_CONFIG,
            )
        except BiteError:
            continue
        ltre, _ = _assert_bite_invariants(
            res,
            p["eval_points_lower_ios"],
            p["eval_points_lower_cbct"],
            p["eval_points_bite_ios"],
            p["eval_points_bite_cbct"],
            config=NOISY_BITE_CONFIG,
            gt_gap_mm=p["gt_occlusal_gap_mm"],
            label=f"bite_noise_{bite_sigma_mm}_seed{seed}",
        )
        if res.passed:
            passed_noisy += 1
        synth_ok, _ = _reeval_bite_gates(res, SYNTH_BITE_CONFIG)
        if synth_ok:
            passed_synth += 1
            assert ltre <= THAM_SO_MO_BITE_TRE_LIMIT_MM

    if bite_sigma_mm <= 0.30:
        assert passed_noisy == len(seeds), f"NOISY @ {bite_sigma_mm}mm: expected 2/2, got {passed_noisy}/2"
        assert passed_synth == len(seeds), f"SYNTH @ {bite_sigma_mm}mm: expected 2/2, got {passed_synth}/2"
    if bite_sigma_mm >= 0.60:
        assert passed_noisy == 0, f"NOISY @ {bite_sigma_mm}mm: expected breakdown 0/2, got {passed_noisy}/2"
        assert passed_synth == 0, f"SYNTH @ {bite_sigma_mm}mm: expected breakdown 0/2, got {passed_synth}/2"


# ===========================================================================
# Axis 5: Corrupt / adversarial mesh topology (ivn.reg & ivn.bite)
# ===========================================================================


@pytest.mark.parametrize(
    "variant",
    [
        "holed_10pct",
        "holed_25pct",
        "holed_40pct",
        "dup_unref_verts",
        "stl_non_welded_soup",
        "dup_faces_partial",
        "dup_faces_all",
        "few_zero_area_tris",
        "all_zero_area_tris",
        "nan_vertex",
        "inf_vertex",
        "empty_mesh",
        "bad_face_index",
    ],
)
def test_reg_corrupt_and_adversarial_mesh_topology_zero_false_passes(variant: str) -> None:
    """Adversarial mesh topology in ivn.reg: either accurate pass (TRE<=0.50) or clean fail-closed, 0 crashes."""
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.25, missing_teeth=(6,), seed=0)
    v_ios = p["ios_vertices"].copy()
    f_ios = p["ios_faces"].copy()
    rng = np.random.default_rng(77)

    must_raise = False
    if variant == "holed_10pct":
        f_ios = f_ios[rng.random(len(f_ios)) >= 0.10]
    elif variant == "holed_25pct":
        f_ios = f_ios[rng.random(len(f_ios)) >= 0.25]
    elif variant == "holed_40pct":
        f_ios = f_ios[rng.random(len(f_ios)) >= 0.40]
    elif variant == "dup_unref_verts":
        v_ios = np.vstack([v_ios, v_ios[:200]])
    elif variant == "stl_non_welded_soup":
        v_ios = v_ios[f_ios.ravel()].copy()
        f_ios = np.arange(len(v_ios), dtype=np.int64).reshape(-1, 3)
    elif variant == "dup_faces_partial":
        f_ios = np.vstack([f_ios, f_ios[:100]])
    elif variant == "dup_faces_all":
        f_ios = np.vstack([f_ios, f_ios])
    elif variant == "few_zero_area_tris":
        mid = 0.5 * (v_ios[int(f_ios[0, 0])] + v_ios[int(f_ios[0, 1])])
        v_ios = np.vstack([v_ios, mid])
        f_ios = np.vstack(
            [
                f_ios,
                np.array(
                    [[int(f_ios[0, 0]), int(f_ios[0, 1]), len(v_ios) - 1], [0, 0, 1]],
                    dtype=np.int64,
                ),
            ]
        )
    elif variant == "all_zero_area_tris":
        f_ios = np.column_stack(
            [
                np.zeros(len(f_ios), dtype=np.int64),
                np.zeros(len(f_ios), dtype=np.int64),
                np.ones(len(f_ios), dtype=np.int64),
            ]
        )
        must_raise = True
    elif variant == "nan_vertex":
        v_ios[5, 1] = float("nan")
        must_raise = True
    elif variant == "inf_vertex":
        v_ios[5, 2] = float("-inf")
        must_raise = True
    elif variant == "empty_mesh":
        v_ios = np.empty((0, 3), dtype=np.float64)
        f_ios = np.empty((0, 3), dtype=np.int64)
        must_raise = True
    elif variant == "bad_face_index":
        f_ios[0, 0] = len(v_ios) + 3
        must_raise = True

    if must_raise:
        with pytest.raises(RegistrationError):
            register_ios_to_cbct(
                v_ios,
                f_ios,
                (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
                fit_landmarks_ios=p["fit_landmarks_ios"],
                fit_landmarks_cbct=p["fit_landmarks_cbct"],
                reference_tooth_count=p["tooth_count"],
                config=SYNTH_REG_CONFIG,
            )
        return

    try:
        res = register_ios_to_cbct(
            v_ios,
            f_ios,
            (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            reference_tooth_count=p["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
    except RegistrationError:
        return

    _assert_reg_invariants(
        res,
        p["eval_landmarks_ios"],
        p["eval_landmarks_cbct"],
        label=f"reg_topo_{variant}",
    )


@pytest.mark.parametrize(
    "variant,must_raise",
    [
        ("holed_bite_30pct", False),
        ("holed_lower_25pct", False),
        ("holed_both_arches_40pct", False),
        ("dup_unref_bite_verts", False),
        ("stl_soup_bite", False),
        ("stl_soup_lower", False),
        ("dup_faces_bite", True),
        ("dup_faces_lower", True),
        ("zero_area_collinear_bite", True),
        ("zero_area_dup_idx_lower", True),
        ("nan_bite", True),
        ("inf_lower", True),
        ("empty_upper", True),
        ("bad_face_index_bite", True),
    ],
)
def test_bite_corrupt_and_adversarial_mesh_topology_zero_false_passes(
    clean_bite_phantom: dict[str, Any],
    variant: str,
    must_raise: bool,
) -> None:
    """Adversarial mesh topology in ivn.bite: accurate pass OR clean fail-closed, 0 crashes, 0 false passes."""
    p = clean_bite_phantom
    u_v, u_f = p["upper_cbct_vertices"].copy(), p["upper_cbct_faces"].copy()
    l_v, l_f = p["lower_ios_vertices"].copy(), p["lower_ios_faces"].copy()
    b_v, b_f = p["bite_ios_vertices"].copy(), p["bite_ios_faces"].copy()
    rng = np.random.default_rng(123)

    if variant == "holed_bite_30pct":
        b_f = b_f[rng.random(len(b_f)) >= 0.30]
    elif variant == "holed_lower_25pct":
        l_f = l_f[rng.random(len(l_f)) >= 0.25]
    elif variant == "holed_both_arches_40pct":
        u_f = u_f[rng.random(len(u_f)) >= 0.40]
        l_f = l_f[rng.random(len(l_f)) >= 0.40]
    elif variant == "dup_unref_bite_verts":
        b_v = np.vstack([b_v, b_v[:200]])
    elif variant == "stl_soup_bite":
        b_v = b_v[b_f.ravel()].copy()
        b_f = np.arange(len(b_v), dtype=np.int64).reshape(-1, 3)
    elif variant == "stl_soup_lower":
        l_v = l_v[l_f.ravel()].copy()
        l_f = np.arange(len(l_v), dtype=np.int64).reshape(-1, 3)
    elif variant == "dup_faces_bite":
        b_f = np.vstack([b_f, b_f[:50]])
    elif variant == "dup_faces_lower":
        l_f = np.vstack([l_f, l_f[:50]])
    elif variant == "zero_area_collinear_bite":
        mid = 0.5 * (b_v[int(b_f[0, 0])] + b_v[int(b_f[0, 1])])
        b_v = np.vstack([b_v, mid])
        b_f = np.vstack([b_f, np.array([[int(b_f[0, 0]), int(b_f[0, 1]), len(b_v) - 1]], dtype=np.int64)])
    elif variant == "zero_area_dup_idx_lower":
        l_f = np.vstack([l_f, np.array([[0, 0, 1]], dtype=np.int64)])
    elif variant == "nan_bite":
        b_v[3, 0] = float("nan")
    elif variant == "inf_lower":
        l_v[3, 1] = float("inf")
    elif variant == "empty_upper":
        u_v = np.empty((0, 3), dtype=np.float64)
        u_f = np.empty((0, 3), dtype=np.int64)
    elif variant == "bad_face_index_bite":
        b_f[0, 2] = len(b_v) + 10

    if must_raise:
        with pytest.raises(BiteError):
            align_bite(u_v, u_f, l_v, l_f, b_v, b_f, config=SYNTH_BITE_CONFIG)
        return

    try:
        res = align_bite(u_v, u_f, l_v, l_f, b_v, b_f, config=SYNTH_BITE_CONFIG)
    except BiteError:
        return

    _assert_bite_invariants(
        res,
        p["eval_points_lower_ios"],
        p["eval_points_lower_cbct"],
        p["eval_points_bite_ios"],
        p["eval_points_bite_cbct"],
        config=SYNTH_BITE_CONFIG,
        gt_gap_mm=p["gt_occlusal_gap_mm"],
        label=f"bite_topo_{variant}",
    )


# ===========================================================================
# Axis 6: Unit confusion (mm <-> m, cm, um) & isotropic/anisotropic scale
# ===========================================================================


@pytest.mark.parametrize(
    "unit_name,scale_factor",
    [
        ("mm_to_m", 0.001),
        ("mm_to_cm", 0.1),
        ("mm_to_um", 1000.0),
        ("mm_to_inch", 1.0 / 25.4),
    ],
)
@pytest.mark.parametrize("mesh_only", [False, True])
def test_reg_unit_confusion_fails_closed(unit_name: str, scale_factor: float, mesh_only: bool) -> None:
    """Unit confusion (m/cm/um/inch) on ivn.reg (full or mesh-only) MUST fail closed, 0 false passes."""
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.05, missing_teeth=(6,), seed=0)
    ios_v = p["ios_vertices"] * float(scale_factor)
    fit_ios = p["fit_landmarks_ios"] if mesh_only else (p["fit_landmarks_ios"] * float(scale_factor))
    eval_ios = p["eval_landmarks_ios"] if mesh_only else (p["eval_landmarks_ios"] * float(scale_factor))
    try:
        res = register_ios_to_cbct(
            ios_v,
            p["ios_faces"],
            (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
            fit_landmarks_ios=fit_ios,
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            reference_tooth_count=p["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
    except RegistrationError:
        return

    _assert_reg_invariants(res, eval_ios, p["eval_landmarks_cbct"], label=f"reg_unit_{unit_name}_mo{mesh_only}")
    assert res.gate.passed is False
    assert len(res.gate.failed_gates) >= 1


@pytest.mark.parametrize("target", ["upper", "lower", "bite"])
@pytest.mark.parametrize(
    "unit_name,scale_factor",
    [
        ("mm_to_m", 0.001),
        ("mm_to_cm", 0.1),
        ("mm_to_um", 1000.0),
        ("mm_to_inch", 1.0 / 25.4),
    ],
)
def test_bite_unit_confusion_raises_bite_error(
    clean_bite_phantom: dict[str, Any],
    target: str,
    unit_name: str,
    scale_factor: float,
) -> None:
    """Wrong physical units (m/cm/um/inch) on upper, lower, or bite MUST raise BiteError."""
    p = clean_bite_phantom
    u_v = p["upper_cbct_vertices"] * (scale_factor if target == "upper" else 1.0)
    l_v = p["lower_ios_vertices"] * (scale_factor if target == "lower" else 1.0)
    b_v = p["bite_ios_vertices"] * (scale_factor if target == "bite" else 1.0)
    with pytest.raises(BiteError):
        align_bite(
            u_v,
            p["upper_cbct_faces"],
            l_v,
            p["lower_ios_faces"],
            b_v,
            p["bite_ios_faces"],
            config=SYNTH_BITE_CONFIG,
        )


@pytest.mark.parametrize(
    "scale_name,scale_vec",
    [
        ("iso_0.85", (0.85, 0.85, 0.85)),
        ("iso_0.94", (0.94, 0.94, 0.94)),
        ("iso_1.06", (1.06, 1.06, 1.06)),
        ("iso_1.15", (1.15, 1.15, 1.15)),
        ("aniso_1.12_1_1", (1.12, 1.0, 1.0)),
        ("aniso_1.06_0.94_1", (1.06, 0.94, 1.0)),
    ],
)
def test_reg_isotropic_and_anisotropic_scale_fail_closed(
    scale_name: str,
    scale_vec: tuple[float, float, float],
) -> None:
    """Isotropic (0.85x-1.15x) & anisotropic ((1.12,1,1), (1.06,0.94,1)) scale on ivn.reg MUST fail closed."""
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.05, missing_teeth=(6,), seed=0)
    sv = np.asarray(scale_vec, dtype=np.float64)[None, :]
    for cfg_tag, cfg in (("synth", SYNTH_REG_CONFIG), ("coarse", COARSE_INIT_REG_CONFIG)):
        res = register_ios_to_cbct(
            p["ios_vertices"] * sv,
            p["ios_faces"],
            (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
            fit_landmarks_ios=p["fit_landmarks_ios"] * sv,
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            reference_tooth_count=p["tooth_count"],
            config=cfg,
        )
        _assert_reg_invariants(
            res,
            p["eval_landmarks_ios"] * sv,
            p["eval_landmarks_cbct"],
            label=f"reg_{scale_name}_{cfg_tag}",
        )
        assert res.gate.passed is False, f"reg {scale_name} ({cfg_tag}) unexpectedly passed"


@pytest.mark.parametrize(
    "target,scale_name,scale_vec",
    [
        ("lower", "iso_0.85", (0.85, 0.85, 0.85)),
        ("lower", "iso_0.94", (0.94, 0.94, 0.94)),
        ("lower", "iso_1.06", (1.06, 1.06, 1.06)),
        ("lower", "iso_1.15", (1.15, 1.15, 1.15)),
        ("lower", "aniso_1.12_1_1", (1.12, 1.0, 1.0)),
        ("bite", "iso_0.94", (0.94, 0.94, 0.94)),
        ("bite", "iso_1.06", (1.06, 1.06, 1.06)),
    ],
)
def test_bite_isotropic_and_anisotropic_scale_fail_closed(
    clean_bite_phantom: dict[str, Any],
    target: str,
    scale_name: str,
    scale_vec: tuple[float, float, float],
) -> None:
    """Isotropic (0.85x-1.15x) & anisotropic ((1.12,1,1)) scale on ivn.bite MUST fail closed."""
    p = clean_bite_phantom
    sv = np.asarray(scale_vec, dtype=np.float64)[None, :]
    l_v = p["lower_ios_vertices"] * sv if target == "lower" else p["lower_ios_vertices"]
    b_v = p["bite_ios_vertices"] * sv if target == "bite" else p["bite_ios_vertices"]
    eval_l = p["eval_points_lower_ios"] * sv if target == "lower" else p["eval_points_lower_ios"]
    eval_b = p["eval_points_bite_ios"] * sv if target == "bite" else p["eval_points_bite_ios"]

    try:
        res = align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            l_v,
            p["lower_ios_faces"],
            b_v,
            p["bite_ios_faces"],
            config=SYNTH_BITE_CONFIG,
        )
    except BiteError:
        return

    _assert_bite_invariants(
        res,
        eval_l,
        p["eval_points_lower_cbct"],
        eval_b,
        p["eval_points_bite_cbct"],
        config=SYNTH_BITE_CONFIG,
        gt_gap_mm=p["gt_occlusal_gap_mm"],
        label=f"bite_{target}_{scale_name}",
    )
    assert res.passed is False, f"bite {target} {scale_name} unexpectedly passed"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.reg estimates scalar isotropic scale only; opposite-sign anisotropic distortion "
        "(1.03, 0.97, 1.0) cancels to estimated_scale=0.984 (dev 1.65% <= 2%) and false-passes "
        "SYNTH_REG_CONFIG with TRE=0.619mm > 0.50mm"
    ),
)
def test_reg_trace_preserving_anisotropic_scale_must_not_false_pass() -> None:
    """Opposite-sign anisotropic distortion (1.03, 0.97, 1.0) must NOT false-pass ivn.reg."""
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.05, missing_teeth=(6,), seed=0)
    sv = np.array([[1.03, 0.97, 1.0]], dtype=np.float64)
    res = register_ios_to_cbct(
        p["ios_vertices"] * sv,
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=p["fit_landmarks_ios"] * sv,
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=SYNTH_REG_CONFIG,
    )
    _assert_reg_invariants(
        res,
        p["eval_landmarks_ios"] * sv,
        p["eval_landmarks_cbct"],
        label="reg_aniso_1.03_0.97_1.0",
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.bite estimates scalar isotropic scale only; opposite-sign anisotropic distortion "
        "(1.03, 0.97, 1.0) cancels to estimated_scale~0.99-1.00 and false-passes SYNTH_BITE_CONFIG "
        "with lTRE=0.545mm (lower) / 0.662mm (bite) > 0.40mm"
    ),
)
@pytest.mark.parametrize("target", ["lower", "bite"])
def test_bite_trace_preserving_anisotropic_scale_must_not_false_pass(
    clean_bite_phantom: dict[str, Any],
    target: str,
) -> None:
    """Opposite-sign anisotropic distortion (1.03, 0.97, 1.0) must NOT false-pass ivn.bite."""
    p = clean_bite_phantom
    sv = np.array([[1.03, 0.97, 1.0]], dtype=np.float64)
    l_v = p["lower_ios_vertices"] * sv if target == "lower" else p["lower_ios_vertices"]
    b_v = p["bite_ios_vertices"] * sv if target == "bite" else p["bite_ios_vertices"]
    eval_l = p["eval_points_lower_ios"] * sv if target == "lower" else p["eval_points_lower_ios"]
    eval_b = p["eval_points_bite_ios"] * sv if target == "bite" else p["eval_points_bite_ios"]
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        l_v,
        p["lower_ios_faces"],
        b_v,
        p["bite_ios_faces"],
        config=SYNTH_BITE_CONFIG,
    )
    _assert_bite_invariants(
        res,
        eval_l,
        p["eval_points_lower_cbct"],
        eval_b,
        p["eval_points_bite_cbct"],
        config=SYNTH_BITE_CONFIG,
        gt_gap_mm=p["gt_occlusal_gap_mm"],
        label=f"bite_{target}_aniso_1.03_0.97_1.0",
    )


# ===========================================================================
# Axis 7: Mirror / reflection chirality (det = -1) under strict & loose gates
# ===========================================================================


@pytest.mark.parametrize("seed", [0, 3, 7])
@pytest.mark.parametrize("cfg_tag,cfg", [("synth", SYNTH_REG_CONFIG), ("loose", LOOSE_REG_CONFIG)])
def test_reg_mirror_reflection_3d_landmarks_always_fails_chirality(
    seed: int,
    cfg_tag: str,
    cfg: RegistrationConfig,
) -> None:
    """Reflected IOS (det=-1) with 3D landmarks MUST fail det_rotation even under loose thresholds."""
    p = make_ios_cbct_phantom(reflect=True, noise_sd_mm=0.05, landmark_noise_sd_mm=0.05, seed=seed)
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=cfg,
    )
    _assert_reg_invariants(
        res,
        p["eval_landmarks_ios"],
        p["eval_landmarks_cbct"],
        label=f"reg_mirror_{cfg_tag}_s{seed}",
    )
    assert res.gate.passed is False
    assert res.det_rotation < -0.99
    assert "det_rotation" in res.gate.failed_gates


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.reg _analyze_landmarks forces det_unc=1.0 on coplanar/3-point landmarks and "
        "lacks a post-ICP 3D surface chirality check, causing mirror-reflected IOS to false-pass "
        "with det_rotation=+1.0 and TRE=6.26mm (even under SYNTH_REG_CONFIG)"
    ),
)
@pytest.mark.parametrize("mode", ["synth_coplanar", "loose_coplanar"])
def test_reg_mirror_reflection_coplanar_landmarks_must_fail_chirality(mode: str) -> None:
    """Reflected IOS with coplanar occlusal-plane landmarks must NOT false-pass with det_rotation=+1.0."""
    p_ref = make_ios_cbct_phantom(reflect=True, noise_sd_mm=0.05, landmark_noise_sd_mm=0.0, seed=3)
    cbct_copl = np.array(
        [[-20.0, -10.0, -15.0], [20.0, -10.0, -15.0], [15.0, 12.0, -15.0], [-15.0, 12.0, -15.0]],
        dtype=np.float64,
    )
    inv_gt = np.linalg.inv(p_ref["gt_transform_ios_to_cbct"])
    ios_copl_raw = apply(inv_gt, cbct_copl) * np.array([-1.0, 1.0, 1.0], dtype=np.float64)

    if mode == "loose_coplanar":
        ios_copl = ios_copl_raw
        cfg = LOOSE_REG_CONFIG
    else:
        probe = register_ios_to_cbct(
            p_ref["ios_vertices"],
            p_ref["ios_faces"],
            (p_ref["cbct_surface_vertices"], p_ref["cbct_surface_faces"]),
            fit_landmarks_ios=ios_copl_raw,
            fit_landmarks_cbct=cbct_copl,
            reference_tooth_count=p_ref["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
        ios_copl = apply(np.linalg.inv(probe.transform_ios_to_cbct), cbct_copl)
        cfg = SYNTH_REG_CONFIG

    res = register_ios_to_cbct(
        p_ref["ios_vertices"],
        p_ref["ios_faces"],
        (p_ref["cbct_surface_vertices"], p_ref["cbct_surface_faces"]),
        fit_landmarks_ios=ios_copl,
        fit_landmarks_cbct=cbct_copl,
        reference_tooth_count=p_ref["tooth_count"],
        config=cfg,
    )
    _assert_reg_invariants(
        res,
        p_ref["eval_landmarks_ios"],
        p_ref["eval_landmarks_cbct"],
        label=f"reg_mirror_{mode}",
    )
    assert res.gate.passed is False
    assert res.det_rotation < -0.99


@pytest.mark.parametrize("reflected_mesh", ["upper", "lower", "bite"])
def test_bite_mirror_reflection_all_meshes_always_fail_chirality(
    clean_bite_phantom: dict[str, Any],
    reflected_mesh: str,
) -> None:
    """Reflected upper, lower, or bite (det=-1) MUST fail chirality under both loose and strict gates."""
    p = clean_bite_phantom
    u_v, u_f = p["upper_cbct_vertices"].copy(), p["upper_cbct_faces"].copy()
    l_v, l_f = p["lower_ios_vertices"].copy(), p["lower_ios_faces"].copy()
    b_v, b_f = p["bite_ios_vertices"].copy(), p["bite_ios_faces"].copy()
    eval_l = p["eval_points_lower_ios"].copy()
    eval_b = p["eval_points_bite_ios"].copy()

    mirror = np.array([-1.0, 1.0, 1.0], dtype=np.float64)[None, :]
    if reflected_mesh == "upper":
        u_v *= mirror
        u_f = u_f[:, [0, 2, 1]]
    elif reflected_mesh == "lower":
        l_v *= mirror
        eval_l *= mirror
        l_f = l_f[:, [0, 2, 1]]
    else:
        b_v *= mirror
        eval_b *= mirror
        b_f = b_f[:, [0, 2, 1]]

    res = align_bite(u_v, u_f, l_v, l_f, b_v, b_f, config=LOOSE_BITE_CONFIG)
    _assert_bite_invariants(
        res,
        eval_l,
        p["eval_points_lower_cbct"],
        eval_b,
        p["eval_points_bite_cbct"],
        config=LOOSE_BITE_CONFIG,
        gt_gap_mm=p["gt_occlusal_gap_mm"],
        label=f"bite_mirror_{reflected_mesh}_loose",
    )
    assert res.passed is False
    synth_ok, synth_reasons = _reeval_bite_gates(res, SYNTH_BITE_CONFIG)
    assert synth_ok is False

    if reflected_mesh == "upper":
        assert res.det_rotation_bite < -0.99
        assert "det_rotation_bite" in res.reasons and "det_rotation_bite" in synth_reasons
    elif reflected_mesh == "lower":
        assert res.det_rotation_lower < -0.99
        assert "det_rotation_lower" in res.reasons and "det_rotation_lower" in synth_reasons
    else:
        assert res.det_rotation_bite < -0.99
        assert res.det_rotation_lower < -0.99
        assert "det_rotation_bite" in res.reasons and "det_rotation_lower" in res.reasons
        assert "det_rotation_bite" in synth_reasons and "det_rotation_lower" in synth_reasons


def test_hardening_file_is_py39_ast_compatible() -> None:
    """Verify this hardening test module parses cleanly under Python 3.9 AST."""
    src_path = Path(__file__)
    source = src_path.read_text(encoding="utf-8")
    if sys.version_info >= (3, 9):
        ast.parse(source, filename=str(src_path), feature_version=(3, 9))

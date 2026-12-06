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

from ivn.bite import BiteAlignmentResult, BiteConfig, BiteError, align_bite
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
    """Sweep landmark noise 0.0..8.0 mm across 10 seeds (no eval passed): 0 false passes."""
    seeds = range(10)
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

    # Breakdown-curve boundary assertions
    if sigma_mm <= 0.5:
        assert passed >= 9, f"{cfg_tag} @ {sigma_mm}mm: expected >=9/10 passes, got {passed}/10"
    if cfg_tag == "coarse" and sigma_mm <= 1.5:
        assert passed >= 9, f"coarse @ {sigma_mm}mm: expected >=9/10 passes, got {passed}/10"
    if sigma_mm >= 8.0:
        assert passed == 0, f"{cfg_tag} @ {sigma_mm}mm: expected full breakdown (0/10), got {passed}/10"


@pytest.mark.parametrize("sigma_mm", [0.0, 1.0, 2.5, 8.0])
def test_reg_dicom_volume_landmark_noise_zero_false_passes(
    reg_dicom_volume: tuple[dict[str, Any], Volume],
    sigma_mm: float,
) -> None:
    """DICOM Volume path under landmark noise escalation: 0 false passes & clean breakdown."""
    p_vol, vol = reg_dicom_volume
    passed = 0
    for seed in (0, 1):
        p = make_ios_cbct_phantom(
            noise_sd_mm=0.05,
            landmark_noise_sd_mm=sigma_mm,
            missing_teeth=(6,),
            seed=seed,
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
            label=f"dicom_lm_s{sigma_mm}_seed{seed}",
        )
        if res.gate.passed:
            passed += 1
    assert p_vol["tooth_count"] == 11
    if sigma_mm <= 1.0:
        assert passed == 2
    if sigma_mm >= 8.0:
        assert passed == 0


# ===========================================================================
# Axis 2: ivn.reg surface noise & gross landmark outlier escalation
# ===========================================================================


@pytest.mark.parametrize("surf_sigma_mm", [0.0, 0.10, 0.25, 0.50, 0.70, 1.00, 2.00])
def test_reg_surface_noise_escalation_zero_false_passes(surf_sigma_mm: float) -> None:
    """Sweep IOS surface noise 0.0..2.0 mm across 5 seeds: 0 false passes & breakdown at ~0.70 mm."""
    passed = 0
    for seed in range(5):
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
        assert passed == 5, f"surf_sigma={surf_sigma_mm}mm: expected 5/5 passes, got {passed}/5"
    if surf_sigma_mm >= 1.00:
        assert passed == 0, f"surf_sigma={surf_sigma_mm}mm: expected breakdown 0/5, got {passed}/5"


@pytest.mark.parametrize("n_outliers", [1, 2, 3])
@pytest.mark.parametrize("shift_mm", [5.0, 10.0, 15.0])
def test_reg_gross_landmark_outliers_zero_false_passes(n_outliers: int, shift_mm: float) -> None:
    """Inject 1, 2, or 3 gross landmark outliers (5-15 mm shift): 0 false passes under both configs."""
    passed_coarse = 0
    for seed in range(5):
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

    # Single gross outlier MUST be recovered cleanly by LOO Kabsch + ICP under COARSE config
    if n_outliers == 1:
        assert passed_coarse == 5, f"1 outlier @ {shift_mm}mm should recover 5/5 under COARSE, got {passed_coarse}/5"


# ===========================================================================
# Axis 3a: ivn.reg shrinking overlap sweep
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

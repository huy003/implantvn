"""Contract WP-07b / A3-03b (Carbon step 1; Step 2 Neon fixes ``ivn/reg.py``).

100% SYNTHETIC — KHÔNG phải dữ liệu bệnh nhân.
Các hằng số ``THAM_SO_MO_*`` dưới đây chỉ là tham số kiểm thử synthetic cho contract
test — KHÔNG phải ngưỡng lâm sàng thật (chờ bác sĩ và Technical Lead chốt).

Các test hiện còn thiếu trên ``ivn/reg.py`` nền ``f67f7da`` được gắn
``@pytest.mark.xfail(strict=True, reason="WP A3-03b step 2 not implemented yet")``;
ở Bước 2, Neon gỡ các marker ``xfail`` này khi toàn bộ test đã pass, đồng thời
giữ nguyên 100% contract cũ trong ``test_wp07_reg.py``.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Callable

import pytest

from ivn.frames import apply, assert_rigid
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

# ---------------------------------------------------------------------------
# THAM_SO_MO: tham số synthetic CHỈ dùng cho contract test (KHÔNG phải ngưỡng lâm sàng).
# ---------------------------------------------------------------------------
SURFACE_SEEDS: tuple[int, ...] = tuple(range(20))
DICOM_SEEDS: tuple[int, ...] = tuple(range(5))
ARCH_MISSING_VARIANTS: tuple[tuple[int, ...], ...] = ((), (6,))
NOISE_LEVELS_MM: tuple[float, ...] = (0.5, 1.0, 1.5)

# Chứng minh oracle chi_6 cho nhiễu landmark 3D đẳng hướng sigma = 1.0 mm:
# - Độ lệch chuẩn bán kính mỗi mốc 3D = sqrt(3) * 1.0 = 1.732 mm.
# - Monte Carlo trên 20 seed (0..19) của make_ios_cbct_phantom(missing_teeth=(),
#   noise_sd_mm=0.05, landmark_noise_sd_mm=1.0) cho thấy ngay cả với ORACLE
#   T_final == T_gt (TRE = 0.000 mm), độ trôi RMS(||T_gt(L_ios) - T_kabsch(L_ios)||)
#   có trung vị 0.823 mm, p90 = 1.179 mm, max = 1.447 mm — chỉ 11/20 (55%) đạt <= 1.00 mm
#   trong khi 20/20 (100%) đạt <= 1.50 mm (với missing_teeth=(6,): max = 1.574 mm, 20/20 <= 1.80 mm).
# - Ngược lại, max_scale_deviation = 0.02 (2%) VẪN GIỮ NGHIÊM NGẶT để chứng minh ước lượng
#   tỷ lệ trên bề mặt dày đặc sau ICP (hoặc tiền lọc bền) hoạt động chính xác ở mức nhiễu 1.0 mm.
THAM_SO_MO_DRIFT_1MM = 1.80
REG_CONFIG_1MM = dataclasses.replace(
    SYNTH_REG_CONFIG,
    max_landmark_drift_mm=THAM_SO_MO_DRIFT_1MM,
)

CONFIGS_BY_NOISE_MM: dict[float, tuple[tuple[str, RegistrationConfig], ...]] = {
    0.5: (("synth", SYNTH_REG_CONFIG), ("drift_1mm", REG_CONFIG_1MM)),
    1.0: (("synth", SYNTH_REG_CONFIG), ("drift_1mm", REG_CONFIG_1MM)),
    1.5: (("synth", SYNTH_REG_CONFIG), ("coarse", COARSE_INIT_REG_CONFIG)),
}

_XFAIL_A3_03B = pytest.mark.xfail(
    strict=True,
    reason="WP A3-03b step 2 not implemented yet",
)


def _format_failure_summary(records: list[tuple[int, RegistrationResult]]) -> str:
    """Tóm tắt nguyên nhân lỗi gate để thông báo assertion ngắn gọn, dễ chẩn đoán."""
    gate_counts: dict[str, int] = {}
    worst_tre = 0.0
    for _, res in records:
        if res.heldout_tre_mm is not None:
            worst_tre = max(worst_tre, res.heldout_tre_mm)
        for gate_name in res.gate.failed_gates:
            gate_counts[gate_name] = gate_counts.get(gate_name, 0) + 1
    return f"worst_tre={worst_tre:.3f}mm, failed_gates={gate_counts}"


def _summarize_sweep(
    records: list[tuple[int, RegistrationResult]],
) -> tuple[int, int, int, list[tuple[int, float, tuple[str, ...]]]]:
    """Tổng hợp (total, gate_passed, tre_ok, false_passes) từ danh sách kết quả theo seed."""
    total = len(records)
    gate_passed = 0
    tre_ok = 0
    false_passes: list[tuple[int, float, tuple[str, ...]]] = []

    for seed, res in records:
        assert res.heldout_tre_mm is not None
        if res.heldout_tre_mm <= THAM_SO_MO_MAX_TRE_MM:
            tre_ok += 1
        if res.gate.passed:
            gate_passed += 1
            if res.heldout_tre_mm > THAM_SO_MO_MAX_TRE_MM:
                false_passes.append((seed, res.heldout_tre_mm, res.gate.failed_gates))

    return total, gate_passed, tre_ok, false_passes


@pytest.fixture(scope="module")
def dicom_volumes(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[tuple[tuple[int, ...], int], Volume]:
    """Sinh và nạp 10 chuỗi DICOM synthetic dùng lại xuyên suốt module để giữ runtime gọn."""
    base_dir = tmp_path_factory.mktemp("wp07b_dicom")
    volumes: dict[tuple[tuple[int, ...], int], Volume] = {}
    for missing_teeth in ARCH_MISSING_VARIANTS:
        tag_m = "full" if not missing_teeth else "m6"
        for seed in DICOM_SEEDS:
            phantom = make_ios_cbct_phantom(
                out_dir=base_dir / f"{tag_m}_s{seed}",
                noise_sd_mm=0.05,
                landmark_noise_sd_mm=0.5,
                missing_teeth=missing_teeth,
                seed=seed,
            )
            volumes[(missing_teeth, seed)] = load_series(phantom["cbct_dicom_dir"])
    return volumes


@pytest.fixture(scope="module")
def sweep_runner(
    dicom_volumes: dict[tuple[tuple[int, ...], int], Volume],
) -> Callable[[str, tuple[int, ...], float, str], list[tuple[int, RegistrationResult]]]:
    """Bộ chạy quét seed có nhớ kết quả theo (modality, missing_teeth, noise_mm, config_tag)."""
    cache: dict[tuple[str, tuple[int, ...], float, str], list[tuple[int, RegistrationResult]]] = {}

    def _run(
        modality: str,
        missing_teeth: tuple[int, ...],
        noise_mm: float,
        config_tag: str,
    ) -> list[tuple[int, RegistrationResult]]:
        key = (modality, missing_teeth, float(noise_mm), config_tag)
        if key in cache:
            return cache[key]

        config_map = dict(CONFIGS_BY_NOISE_MM[float(noise_mm)])
        config = config_map[config_tag]
        seeds = SURFACE_SEEDS if modality == "surface" else DICOM_SEEDS

        records: list[tuple[int, RegistrationResult]] = []
        for seed in seeds:
            p = make_ios_cbct_phantom(
                noise_sd_mm=0.05,
                landmark_noise_sd_mm=noise_mm,
                missing_teeth=missing_teeth,
                seed=seed,
            )
            cbct_input = (
                (p["cbct_surface_vertices"], p["cbct_surface_faces"])
                if modality == "surface"
                else dicom_volumes[(missing_teeth, seed)]
            )
            res = register_ios_to_cbct(
                p["ios_vertices"],
                p["ios_faces"],
                cbct_input,
                fit_landmarks_ios=p["fit_landmarks_ios"],
                fit_landmarks_cbct=p["fit_landmarks_cbct"],
                eval_landmarks_ios=p["eval_landmarks_ios"],
                eval_landmarks_cbct=p["eval_landmarks_cbct"],
                reference_tooth_count=p["tooth_count"],
                config=config,
            )
            assert_rigid(res.transform_ios_to_cbct, name=f"{modality}_{config_tag}_s{seed}")
            assert res.frame == "CBCT_LPS"
            assert res.heldout_tre_mm is not None
            expected_tre = _rms_tre(
                apply(res.transform_ios_to_cbct, p["eval_landmarks_ios"]),
                p["eval_landmarks_cbct"],
            )
            assert res.heldout_tre_mm == pytest.approx(expected_tre, abs=1e-4)
            records.append((seed, res))

        cache[key] = records
        return records

    return _run


# ===========================================================================
# 1. Bất biến 0 báo đạt sai (NON-XFAIL): bắt buộc trên mọi mức nhiễu & cấu hình
# ===========================================================================


@pytest.mark.parametrize("modality", ["surface", "dicom"])
@pytest.mark.parametrize("noise_mm", NOISE_LEVELS_MM)
def test_contract_zero_false_passes_across_all_noise_levels(
    sweep_runner: Callable[[str, tuple[int, ...], float, str], list[tuple[int, RegistrationResult]]],
    modality: str,
    noise_mm: float,
) -> None:
    """Nếu ``gate.passed`` là True thì ``heldout_tre_mm <= THAM_SO_MO_MAX_TRE_MM`` phải luôn đúng."""
    for missing_teeth in ARCH_MISSING_VARIANTS:
        for cfg_tag, _ in CONFIGS_BY_NOISE_MM[noise_mm]:
            records = sweep_runner(modality, missing_teeth, noise_mm, cfg_tag)
            _, _, _, false_passes = _summarize_sweep(records)
            assert false_passes == [], (
                f"Phát hiện báo đạt sai ({modality}, missing={missing_teeth}, "
                f"noise={noise_mm}mm, cfg={cfg_tag}): {false_passes}"
            )


# ===========================================================================
# 2. Nhiễu 0.5 mm dưới đúng SYNTH_REG_CONFIG (NON-XFAIL: đã đạt trên baseline)
# ===========================================================================


@pytest.mark.parametrize("modality", ["surface", "dicom"])
@pytest.mark.parametrize("missing_teeth", ARCH_MISSING_VARIANTS)
def test_contract_0_5mm_noise_passes_strict_synth_config(
    sweep_runner: Callable[[str, tuple[int, ...], float, str], list[tuple[int, RegistrationResult]]],
    modality: str,
    missing_teeth: tuple[int, ...],
) -> None:
    records = sweep_runner(modality, missing_teeth, 0.5, "synth")
    total, gate_passed, tre_ok, false_passes = _summarize_sweep(records)
    min_needed = math.ceil(0.95 * total)
    summary = _format_failure_summary(records)

    assert false_passes == []
    assert gate_passed >= min_needed, (
        f"0.5mm {modality} missing={missing_teeth}: gate pass {gate_passed}/{total} < {min_needed}; {summary}"
    )
    assert tre_ok >= min_needed, (
        f"0.5mm {modality} missing={missing_teeth}: TRE<={THAM_SO_MO_MAX_TRE_MM} "
        f"{tre_ok}/{total} < {min_needed}; {summary}"
    )


# ===========================================================================
# 3. Nhiễu 1.0 mm: scale giữ chặt 2%, drift <= 1.80 mm & TRE dưới SYNTH_REG_CONFIG
# ===========================================================================


@_XFAIL_A3_03B
@pytest.mark.parametrize("missing_teeth", ARCH_MISSING_VARIANTS)
def test_contract_1mm_noise_surface_robustness(
    sweep_runner: Callable[[str, tuple[int, ...], float, str], list[tuple[int, RegistrationResult]]],
    missing_teeth: tuple[int, ...],
) -> None:
    # 3a. Cấu hình giữ scale nghiêm ngặt 2% (max_scale_deviation=0.02) và drift=1.80 mm
    rec_adj = sweep_runner("surface", missing_teeth, 1.0, "drift_1mm")
    total, gate_passed, tre_ok_adj, fp_adj = _summarize_sweep(rec_adj)
    min_needed = math.ceil(0.95 * total)
    assert fp_adj == []
    assert gate_passed >= min_needed, (
        f"1.0mm surface REG_CONFIG_1MM missing={missing_teeth}: "
        f"gate pass {gate_passed}/{total} < {min_needed}; {_format_failure_summary(rec_adj)}"
    )
    assert tre_ok_adj >= min_needed, (
        f"1.0mm surface REG_CONFIG_1MM missing={missing_teeth}: "
        f"TRE<={THAM_SO_MO_MAX_TRE_MM} {tre_ok_adj}/{total} < {min_needed}; {_format_failure_summary(rec_adj)}"
    )

    # 3b. Dưới đúng SYNTH_REG_CONFIG trên cùng 20 seed: 0 báo đạt sai và >= 95% đạt TRE <= 0.50 mm
    rec_synth = sweep_runner("surface", missing_teeth, 1.0, "synth")
    total_s, _, tre_ok_synth, fp_synth = _summarize_sweep(rec_synth)
    assert fp_synth == []
    assert tre_ok_synth >= min_needed, (
        f"1.0mm surface SYNTH_REG_CONFIG missing={missing_teeth}: "
        f"TRE<={THAM_SO_MO_MAX_TRE_MM} {tre_ok_synth}/{total_s} < {min_needed}; {_format_failure_summary(rec_synth)}"
    )


@_XFAIL_A3_03B
def test_contract_1mm_noise_dicom_robustness(
    sweep_runner: Callable[[str, tuple[int, ...], float, str], list[tuple[int, RegistrationResult]]],
) -> None:
    min_per_variant = math.ceil(0.95 * len(DICOM_SEEDS))
    for missing_teeth in ARCH_MISSING_VARIANTS:
        rec_adj = sweep_runner("dicom", missing_teeth, 1.0, "drift_1mm")
        total, gate_passed, tre_ok_adj, fp_adj = _summarize_sweep(rec_adj)
        assert fp_adj == []
        assert gate_passed >= min_per_variant, (
            f"1.0mm DICOM REG_CONFIG_1MM missing={missing_teeth}: "
            f"gate pass {gate_passed}/{total} < {min_per_variant}; {_format_failure_summary(rec_adj)}"
        )
        assert tre_ok_adj >= min_per_variant, (
            f"1.0mm DICOM REG_CONFIG_1MM missing={missing_teeth}: "
            f"TRE<={THAM_SO_MO_MAX_TRE_MM} {tre_ok_adj}/{total} < {min_per_variant}; {_format_failure_summary(rec_adj)}"
        )

        rec_synth = sweep_runner("dicom", missing_teeth, 1.0, "synth")
        total_s, _, tre_ok_synth, fp_synth = _summarize_sweep(rec_synth)
        assert fp_synth == []
        assert tre_ok_synth >= min_per_variant, (
            f"1.0mm DICOM SYNTH_REG_CONFIG missing={missing_teeth}: "
            f"TRE<={THAM_SO_MO_MAX_TRE_MM} {tre_ok_synth}/{total_s} < {min_per_variant}; "
            f"{_format_failure_summary(rec_synth)}"
        )


# ===========================================================================
# 4. Nhiễu 1.5 mm: hội tụ ICP TRE <= 0.50 mm >= 80% và 0 báo đạt sai
# ===========================================================================


@_XFAIL_A3_03B
@pytest.mark.parametrize("modality", ["surface", "dicom"])
@pytest.mark.parametrize("missing_teeth", ARCH_MISSING_VARIANTS)
def test_contract_1_5mm_noise_tre_convergence_and_safety(
    sweep_runner: Callable[[str, tuple[int, ...], float, str], list[tuple[int, RegistrationResult]]],
    modality: str,
    missing_teeth: tuple[int, ...],
) -> None:
    for cfg_tag in ("synth", "coarse"):
        records = sweep_runner(modality, missing_teeth, 1.5, cfg_tag)
        total, _, tre_ok, false_passes = _summarize_sweep(records)
        min_needed = math.ceil(0.80 * total)
        assert false_passes == []
        assert tre_ok >= min_needed, (
            f"1.5mm {modality} cfg={cfg_tag} missing={missing_teeth}: "
            f"TRE<={THAM_SO_MO_MAX_TRE_MM} {tre_ok}/{total} < {min_needed}; {_format_failure_summary(records)}"
        )


# ===========================================================================
# 5. Chống hồi quy an toàn fail-closed dưới cả nhiễu 0.05 mm và 1.0 mm (NON-XFAIL)
# ===========================================================================


@pytest.mark.parametrize("landmark_noise_mm", [0.05, 1.0])
@pytest.mark.parametrize(
    "case_name,phantom_kwargs",
    [
        ("reflect", {"reflect": True}),
        ("scale_1.15", {"scale_factor": 1.15}),
        ("scale_0.87", {"scale_factor": 0.87}),
        ("unit_m_to_mm_1000", {"scale_factor": 1000.0}),
        ("unit_inch_to_mm", {"scale_factor": 1.0 / 25.4}),
    ],
)
def test_contract_adversarial_transforms_never_false_pass(
    landmark_noise_mm: float,
    case_name: str,
    phantom_kwargs: dict[str, object],
) -> None:
    """Phản chiếu, méo tỷ lệ (1.15, 0.87) và lệch đơn vị phải luôn bị chặn (0 false pass)."""
    configs = (
        ("synth", SYNTH_REG_CONFIG),
        ("drift_1mm", REG_CONFIG_1MM),
    )
    for missing_teeth in ARCH_MISSING_VARIANTS:
        for seed in DICOM_SEEDS:
            p = make_ios_cbct_phantom(
                noise_sd_mm=0.05,
                landmark_noise_sd_mm=landmark_noise_mm,
                missing_teeth=missing_teeth,
                seed=seed,
                **phantom_kwargs,
            )
            surf = (p["cbct_surface_vertices"], p["cbct_surface_faces"])
            for cfg_tag, cfg in configs:
                try:
                    res = register_ios_to_cbct(
                        p["ios_vertices"],
                        p["ios_faces"],
                        surf,
                        fit_landmarks_ios=p["fit_landmarks_ios"],
                        fit_landmarks_cbct=p["fit_landmarks_cbct"],
                        eval_landmarks_ios=p["eval_landmarks_ios"],
                        eval_landmarks_cbct=p["eval_landmarks_cbct"],
                        reference_tooth_count=p["tooth_count"],
                        config=cfg,
                    )
                except RegistrationError:
                    continue

                assert_rigid(
                    res.transform_ios_to_cbct,
                    name=f"{case_name}_n{landmark_noise_mm}_s{seed}",
                )
                assert res.gate.passed is False, (
                    f"False pass trên ca đối nghịch {case_name} (noise={landmark_noise_mm}, "
                    f"missing={missing_teeth}, seed={seed}, cfg={cfg_tag}): metrics={res.gate.metrics}"
                )
                assert len(res.gate.failed_gates) >= 1
                if case_name == "reflect":
                    assert res.det_rotation < 0.0

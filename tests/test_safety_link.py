"""K10 — nối canal / multi_implant / guide vào planner -> adapter (opt-in).

100% SYNTHETIC. Mọi con số dưới đây là THAM_SO_MO của test, KHÔNG phải ngưỡng lâm sàng.
Đáp án giải tích: ống thẳng/cong biết trước, hai implant song song/nghiêng, mũi khoan dài hơn implant.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn.canal import CanalPath
from ivn.catalog import load_catalog
from ivn.decision import Constraint
from ivn.decision.adapter import (
    CANONICAL_METRIC_NAMES as ADAPTER_CANONICAL,
    AdapterError,
    AdapterMeasurementConfig,
    build_candidate,
)
from ivn.decision.constraints import filter_feasible
from ivn.decision.model import ImplantPlan
from ivn.geom import phantom as P
from ivn.geom.dicom_io import load_series
from ivn.geom.grid import LabelMap
from ivn.guide import DrillKitSpec, SleeveSpec
from ivn.multi_implant import ImplantSolid
from ivn.planner import (
    AnatomyMasks,
    CatalogMetadata,
    MeasurementConfig,
    PlannerConfig,
    PlannerError,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    plan_with_diagnostics,
)
from ivn.safety_link import (
    OPTIONAL_SAFETY_METRIC_NAMES,
    CanalSafetyConfig,
    DrillSafetyConfig,
    PairSafetyConfig,
    SafetyLinkConfig,
    SafetyLinkError,
    drill_tip_extent_mm,
    measure_safety,
    require_constraints_for,
)

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_CATALOG_PATH = REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json"
REVIEWER = "SYNTHETIC-REVIEWER-1"
BUDGET = 0.2  # THAM_SO_MO


def _plan(platform=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), length=10.0, diameter=4.0):
    return ImplantPlan(
        implant_kind="standard",
        diameter_mm=diameter,
        length_mm=length,
        platform_lps=platform,
        axis_lps=axis,
        graft_type="none",
        catalog_ref="SYNTH-TEST",
    )


def _straight_canal(z=14.0, r=1.0):
    return CanalPath(points=np.array([[-20.0, 0.0, z], [20.0, 0.0, z]]), radii_mm=r)


def _arc_canal(radius=20.0, centre_z=34.0, r=1.0):
    th = np.radians(np.linspace(-60.0, 60.0, 41))
    pts = np.stack([radius * np.sin(th), np.zeros_like(th), centre_z - radius * np.cos(th)], axis=1)
    return CanalPath(points=pts, radii_mm=r)


SLEEVE = SleeveSpec(inner_diameter_mm=2.0, outer_diameter_mm=4.0, height_mm=5.0, offset_mm=2.0)


def _measure(plan, cfg, **kw):
    kw.setdefault("error_budget_mm", BUDGET)
    return measure_safety(plan, cfg, **kw)


# ---------------------------------------------------------------------------
# 1. Thân implant ↔ ống (đáp án giải tích)
# ---------------------------------------------------------------------------
def test_straight_canal_clearance_analytic():
    # đầu apex (0,0,10) tới đường ống z=14: 4; trừ r_implant 2 và r_ống 1 -> 1.0
    m = _measure(_plan(), SafetyLinkConfig(canal=CanalSafetyConfig(_straight_canal()))).metrics
    assert m["clearance_canal_path_mm"] == pytest.approx(1.0, abs=1e-6)
    assert m["clearance_canal_path_effective_mm"] == pytest.approx(1.0 - BUDGET, abs=1e-6)
    assert m["collision_canal_path"] is False
    assert m["clearance_canal_min_effective_mm"] == m["clearance_canal_path_effective_mm"]
    assert "clearance_drill_canal_mm" not in m  # không bật mũi khoan -> không có metric


def test_curved_canal_clearance_is_conservative_and_close():
    # cung tròn R=20 tâm (0,0,34): điểm gần apex nhất cách 4 -> đáp án giải tích 1.0
    m = _measure(_plan(), SafetyLinkConfig(canal=CanalSafetyConfig(_arc_canal()))).metrics
    v = m["clearance_canal_path_mm"]
    assert v <= 1.0 + 1e-9  # cận dưới bảo thủ, không vượt đáp án
    assert v >= 1.0 - 0.05


def test_penetrating_canal_is_negative_and_flagged():
    m = _measure(_plan(), SafetyLinkConfig(canal=CanalSafetyConfig(_straight_canal(z=8.0)))).metrics
    assert m["collision_canal_path"] is True
    assert m["clearance_canal_path_mm"] < 0.0  # giữ độ xuyên có dấu, không kẹp về 0


def test_path_value_is_conservative_bound_not_estimate():
    """Quyết định dùng clearance_mm (cận dưới), không dùng clearance_estimate_mm."""
    from ivn.canal import implant_canal_clearance_from_implant
    from ivn.geom.geometry import Implant

    plan = _plan()
    cp = CanalPath(
        points=np.array([[-20.0, 0.0, 14.0], [0.0, 1.0, 14.0], [20.0, 0.0, 14.0]]),
        radii_mm=1.0, radii_upper_mm=1.6, axis_error_mm=0.3,
    )
    res = implant_canal_clearance_from_implant(
        cp, Implant(entry_lps=plan.platform_lps, apex_lps=plan.apex_lps, diameter_mm=4.0)
    )
    assert res.clearance_estimate_mm > res.clearance_mm  # giả thiết của bài test
    m = _measure(plan, SafetyLinkConfig(canal=CanalSafetyConfig(cp))).metrics
    assert m["clearance_canal_path_mm"] == res.clearance_mm


# ---------------------------------------------------------------------------
# 2. Mũi khoan ↔ ống: rủi ro mà thân implant bỏ qua
# ---------------------------------------------------------------------------
def test_drill_tip_reaches_canal_while_implant_body_does_not():
    # thân: clearance +1.0. Mũi khoan: L + tip(3) = 13 nhô qua platform -> đầu mũi (0,0,13), cách ống 1
    # -> 1 - 2 - 1 = -2.0: va chạm.
    cfg = SafetyLinkConfig(canal=CanalSafetyConfig(
        _straight_canal(), DrillSafetyConfig(SLEEVE, DrillKitSpec(drill_tip_length_mm=3.0))))
    m = _measure(_plan(), cfg).metrics
    assert m["collision_canal_path"] is False
    assert m["clearance_canal_path_mm"] == pytest.approx(1.0, abs=1e-6)
    assert m["collision_drill_canal"] is True
    assert m["clearance_drill_canal_mm"] == pytest.approx(-2.0, abs=1e-6)
    assert m["clearance_drill_canal_effective_mm"] == pytest.approx(-2.0 - BUDGET, abs=1e-6)
    # giá trị quyết định = min các nguồn -> theo mũi khoan
    assert m["clearance_canal_min_effective_mm"] == m["clearance_drill_canal_effective_mm"]

    # Constraint của người dùng (ngưỡng test) cờ mũi khoan, không cờ thân
    from ivn.decision.model import Candidate

    cand = Candidate("c", _plan(), m)
    ok, rej = filter_feasible([cand], [Constraint("BODY", "clearance_canal_path_effective_mm", ">=", 0.5, source="synthetic-test")])
    assert ok and not rej
    ok, rej = filter_feasible([cand], [Constraint("DRILL", "clearance_drill_canal_effective_mm", ">=", 0.5, source="synthetic-test")])
    assert rej and not ok


def test_drill_extent_uses_selected_drill_length_overdrill():
    # tổng = 10 + 2 + 5 + 0 + 3 = 20; mũi chọn 22.5 (spare 2.5) khoan hết cỡ -> sâu thêm 2.5
    kit = DrillKitSpec(3.0, (20.0, 22.5, 30.0))
    plan = _plan()
    ext, _ = drill_tip_extent_mm(plan, DrillSafetyConfig(SLEEVE, kit))
    assert ext == pytest.approx(13.0, abs=1e-9)  # mũi 20.0 đủ dài (>= 20) -> nhô 20 - 7
    kit2 = DrillKitSpec(3.0, (22.5, 30.0))
    ext2, _ = drill_tip_extent_mm(plan, DrillSafetyConfig(SLEEVE, kit2))
    assert ext2 == pytest.approx(15.5, abs=1e-9)  # mũi dư 2.5 mm: đầu mũi sâu hơn danh định
    m = _measure(plan, SafetyLinkConfig(canal=CanalSafetyConfig(_straight_canal(), DrillSafetyConfig(SLEEVE, kit2)))).metrics
    # đoạn khoan (0,0,0)->(0,0,15.5) cắt đường ống z=14: khoảng cách trục 0 -> 0 - 2 - 1 = -3
    assert m["clearance_drill_canal_mm"] == pytest.approx(-3.0, abs=1e-6)


def test_drill_diameter_override_and_default():
    base = SafetyLinkConfig(canal=CanalSafetyConfig(
        _straight_canal(), DrillSafetyConfig(SLEEVE, DrillKitSpec(3.0), drill_diameter_mm=1.0)))
    m = _measure(_plan(), base).metrics
    assert m["clearance_drill_canal_mm"] == pytest.approx(1.0 - 0.5 - 1.0, abs=1e-6)  # r_drill = 0.5


def test_drill_no_fit_is_none_with_reason_and_poisons_combined():
    cfg = SafetyLinkConfig(canal=CanalSafetyConfig(
        _straight_canal(), DrillSafetyConfig(SLEEVE, DrillKitSpec(3.0, (12.0,)))))
    sm = _measure(_plan(), cfg)
    assert sm.metrics["clearance_drill_canal_mm"] is None
    assert sm.metrics["collision_drill_canal"] is None
    assert "clearance_drill_canal_mm" in sm.reasons and sm.reasons["clearance_drill_canal_mm"]
    # nguồn đã cấp mà không đo được -> tổng hợp cũng None (không lờ nguồn hỏng)
    assert sm.metrics["clearance_canal_min_effective_mm"] is None
    # thân vẫn đo được
    assert sm.metrics["clearance_canal_path_mm"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Quan hệ mask (K7) ↔ đường ống: lấy min
# ---------------------------------------------------------------------------
def test_combined_takes_smaller_of_mask_and_path():
    cfg = SafetyLinkConfig(canal=CanalSafetyConfig(_straight_canal()))
    path_eff = 1.0 - BUDGET
    lo = _measure(_plan(), cfg, mask_canal_supplied=True, mask_canal_effective_mm=0.3).metrics
    assert lo["clearance_canal_min_effective_mm"] == pytest.approx(0.3)
    hi = _measure(_plan(), cfg, mask_canal_supplied=True, mask_canal_effective_mm=5.0).metrics
    assert hi["clearance_canal_min_effective_mm"] == pytest.approx(path_eff, abs=1e-6)
    # có mask nhưng mask không đo được -> None, không lấy riêng đường ống
    bad = _measure(_plan(), cfg, mask_canal_supplied=True, mask_canal_effective_mm=None).metrics
    assert bad["clearance_canal_min_effective_mm"] is None
    # không có mask -> chỉ đường ống
    none = _measure(_plan(), cfg).metrics
    assert none["clearance_canal_min_effective_mm"] == pytest.approx(path_eff, abs=1e-6)


# ---------------------------------------------------------------------------
# 4. Cặp implant
# ---------------------------------------------------------------------------
def _solid(i, platform, axis=(0.0, 0.0, 1.0), length=10.0, d=4.0):
    return ImplantSolid.cylinder(i, platform, axis, length, d)


def test_pairs_parallel_analytic_and_violation_codes():
    cfg = SafetyLinkConfig(pairs=PairSafetyConfig(
        (_solid("n1", (10.0, 0.0, 0.0)),), min_surface_distance_mm=7.0, max_axis_angle_deg=20.0))
    m = _measure(_plan(), cfg).metrics
    assert m["pair_min_surface_distance_mm"] == pytest.approx(6.0, abs=1e-6)  # 10 - 2 - 2
    assert m["pair_max_axis_angle_deg"] == pytest.approx(0.0, abs=1e-9)
    assert m["pair_violation_count"] == 1  # too_close (6 < 7)
    assert m["pair_overlap"] is False


def test_pairs_tilted_analytic_distance_and_angle():
    t = math.radians(30.0)
    other = _solid("n1", (10.0, 0.0, 0.0), axis=(math.sin(t), 0.0, math.cos(t)))
    cfg = SafetyLinkConfig(pairs=PairSafetyConfig((other,), min_surface_distance_mm=1.0, max_axis_angle_deg=20.0))
    m = _measure(_plan(), cfg).metrics
    # rìm đầu platform của implant nghiêng gần nhất: 10 - 2cos30 - 2
    assert m["pair_min_surface_distance_mm"] == pytest.approx(8.0 - 2.0 * math.cos(t), abs=1e-6)
    assert m["pair_max_axis_angle_deg"] == pytest.approx(30.0, abs=1e-9)
    assert m["pair_violation_count"] == 1  # angle_exceeded (30 > 20)


def test_pairs_overlap_and_aggregation_over_several_others():
    others = (_solid("far", (20.0, 0.0, 0.0)), _solid("near", (3.0, 0.0, 0.0)))
    cfg = SafetyLinkConfig(pairs=PairSafetyConfig(others, 1.0, 20.0))
    m = _measure(_plan(), cfg).metrics
    assert m["pair_overlap"] is True
    assert m["pair_min_surface_distance_mm"] == 0.0  # chạm/chồng lấn: quy ước của check_implant_pairs
    assert m["pair_violation_count"] >= 2  # overlap + too_close của 'near'
    assert isinstance(m["pair_violation_count"], int)


def test_pairs_conforming_has_no_violation():
    cfg = SafetyLinkConfig(pairs=PairSafetyConfig((_solid("n", (12.0, 0.0, 0.0)),), 3.0, 20.0))
    m = _measure(_plan(), cfg).metrics
    assert m["pair_violation_count"] == 0 and m["pair_overlap"] is False
    assert m["pair_min_surface_distance_mm"] == pytest.approx(8.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 5. Fail closed: thiếu ngưỡng / cấu hình sai -> raise
# ---------------------------------------------------------------------------
def test_pair_config_requires_thresholds():
    s = (_solid("n", (10.0, 0.0, 0.0)),)
    with pytest.raises(TypeError):
        PairSafetyConfig(s)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        PairSafetyConfig(s, min_surface_distance_mm=1.0)  # type: ignore[call-arg]
    for bad in (None, True, -1.0, float("nan"), float("inf"), "3"):
        with pytest.raises(SafetyLinkError):
            PairSafetyConfig(s, min_surface_distance_mm=bad, max_axis_angle_deg=10.0)  # type: ignore[arg-type]
        with pytest.raises(SafetyLinkError):
            PairSafetyConfig(s, min_surface_distance_mm=1.0, max_axis_angle_deg=bad)  # type: ignore[arg-type]
    with pytest.raises(SafetyLinkError):
        PairSafetyConfig((), 1.0, 10.0)  # không cặp nào -> không được báo "an toàn"
    with pytest.raises(SafetyLinkError):
        PairSafetyConfig((s[0], s[0]), 1.0, 10.0)  # id trùng


def test_other_config_type_errors():
    with pytest.raises(SafetyLinkError):
        CanalSafetyConfig("not-a-path")  # type: ignore[arg-type]
    with pytest.raises(SafetyLinkError):
        DrillSafetyConfig(SLEEVE, "kit")  # type: ignore[arg-type]
    with pytest.raises(SafetyLinkError):
        DrillSafetyConfig(SLEEVE, DrillKitSpec(1.0), drill_diameter_mm=0.0)
    with pytest.raises(SafetyLinkError):
        SafetyLinkConfig(canal=_straight_canal())  # type: ignore[arg-type]
    with pytest.raises(SafetyLinkError):
        measure_safety(_plan(), SafetyLinkConfig(), error_budget_mm=-1.0)
    with pytest.raises(SafetyLinkError):
        measure_safety(_plan(), SafetyLinkConfig(), error_budget_mm=True)  # type: ignore[arg-type]


def test_require_constraints_for_missing_threshold_raises():
    cfg = SafetyLinkConfig(
        canal=CanalSafetyConfig(_straight_canal(), DrillSafetyConfig(SLEEVE, DrillKitSpec(3.0))),
        pairs=PairSafetyConfig((_solid("n", (10.0, 0.0, 0.0)),), 1.0, 20.0),
    )
    names = cfg.enabled_metric_names()
    assert set(names) <= OPTIONAL_SAFETY_METRIC_NAMES
    cons = [Constraint("A", "clearance_canal_path_effective_mm", ">=", 0.5, source="synthetic-test")]
    with pytest.raises(SafetyLinkError) as ei:
        require_constraints_for(names, cons)
    assert "clearance_drill_canal_effective_mm" in str(ei.value)
    assert "pair_violation_count" in str(ei.value)
    full = cons + [
        Constraint("B", "clearance_canal_path_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("C", "clearance_drill_canal_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("D", "clearance_drill_canal_effective_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("E", "clearance_canal_min_effective_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("F", "pair_violation_count", "==", 0, source="synthetic-test"),
    ]
    require_constraints_for(names, full)  # đủ -> không raise


def test_planner_config_rejects_wrong_safety_type():
    with pytest.raises(PlannerError):
        PlannerConfig(
            search_grid=SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (), 10),
            measurement=MeasurementConfig("M", REVIEWER, 1.5, 1.0),
            safety="nope",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 6. Tích hợp planner <-> adapter trên phantom R46 (ống nằm ở z=-37, bán kính 1.25 dọc trục y)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def r46(tmp_path_factory):
    d = tmp_path_factory.mktemp("k10_r46")
    P.write_phantom(d, noise_sd=0.0, seed=0)
    vol = load_series(d)
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    masks = AnatomyMasks(
        bone=LabelMap.from_volume(P.bone_fn(x, y, z), vol),
        mandibular_canal=LabelMap.from_volume(P.canal_fn(x, y, z), vol),
    )
    catalog = load_catalog(SYNTHETIC_CATALOG_PATH)
    prosthetic = ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=(0.0, 0.0, P.CREST_Z),
        ideal_axis_lps=(0.0, 0.0, -1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
        prosthetic_space_mm=9.5,
    )
    return vol, masks, catalog, prosthetic


def _planner_input(r46, safety):
    vol, masks, catalog, prosthetic = r46
    grid = SearchGridConfig(
        apical_offsets_mm=(0.0, 1.0),
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0, 10.0),
        tilt_azimuths_deg=(30.0,),
        max_candidates=100,
        catalog_subset_refs=("SYNTH-4.0x10.0",),
    )
    return PlannerInput(
        case_ref="K10-R46",
        volume=vol,
        masks=masks,
        prosthetic=prosthetic,
        catalog=catalog,
        catalog_meta=CatalogMetadata("SYNTH-K10", "2026.1-synth", REVIEWER, "config/catalogs/SYNTHETIC.json"),
        config=PlannerConfig(
            search_grid=grid,
            measurement=MeasurementConfig("MEAS-K10", REVIEWER, 1.5, 1.0),
            safety=safety,
        ),
    )


def _r46_safety():
    canal = CanalPath(points=np.array([[0.0, -20.0, P.CANAL_Z], [0.0, 20.0, P.CANAL_Z]]), radii_mm=P.CANAL_R)
    drill = DrillSafetyConfig(SLEEVE, DrillKitSpec(drill_tip_length_mm=4.0))
    others = (ImplantSolid.cylinder("neighbour", (0.0, 9.0, P.CREST_Z), (0.0, 0.0, -1.0), 10.0, 4.0),)
    return SafetyLinkConfig(
        canal=CanalSafetyConfig(canal, drill),
        pairs=PairSafetyConfig(others, min_surface_distance_mm=1.0, max_axis_angle_deg=15.0),
    )


def test_optout_is_bit_identical(r46):
    base = plan_with_diagnostics(_planner_input(r46, None))
    empty = plan_with_diagnostics(_planner_input(r46, SafetyLinkConfig()))
    on = plan_with_diagnostics(_planner_input(r46, _r46_safety()))
    assert [c.id for c in base.candidates] == [c.id for c in empty.candidates] == [c.id for c in on.candidates]
    for a, b, c in zip(base.candidates, empty.candidates, on.candidates):
        assert a.metrics == b.metrics and a.plan == b.plan  # so sánh chính xác, không dung sai
        assert set(c.metrics) - set(a.metrics) == set(_r46_safety().enabled_metric_names())
        for k, v in a.metrics.items():  # bật opt-in không làm đổi bất kỳ metric cũ nào
            assert c.metrics[k] == v
    assert "safety_link_metrics" not in base.provenance
    assert "safety_link_metrics" in on.provenance


def test_planner_values_analytic_on_phantom(r46):
    out = plan_with_diagnostics(_planner_input(r46, _r46_safety()))
    vertical = [c for c in out.candidates if c.id.endswith("__p0000__none")][0]
    m = vertical.metrics
    # platform z=-21, apex z=-31 (L=10), r=2; ống z=-37, r=1.25: 6 - 2 - 1.25 = 2.75
    assert m["clearance_canal_path_mm"] == pytest.approx(2.75, abs=1e-6)
    assert m["collision_canal_path"] is False
    # mũi khoan: L + tip 4 = 14 -> đầu mũi z=-35, cách ống 2 -> 2 - 2 - 1.25 = -1.25 (va chạm)
    assert m["clearance_drill_canal_mm"] == pytest.approx(-1.25, abs=1e-6)
    assert m["collision_drill_canal"] is True
    # min các nguồn (mask EDT K7, đường ống, mũi khoan), đã trừ budget 1.0
    assert m["clearance_canal_min_effective_mm"] == pytest.approx(-1.25 - 1.0, abs=1e-6)
    assert m["clearance_canal_min_effective_mm"] <= m["clearance_canal_effective_mm"]
    # hàng xóm cách 9: 9 - 2 - 2 = 5, song song
    assert m["pair_min_surface_distance_mm"] == pytest.approx(5.0, abs=1e-6)
    assert m["pair_violation_count"] == 0


def test_planner_adapter_parity_all_safety_metrics(r46):
    vol, masks, _, prosthetic = r46
    safety = _r46_safety()
    out = plan_with_diagnostics(_planner_input(r46, safety))
    names = tuple(safety.enabled_metric_names())
    cfg = AdapterMeasurementConfig(error_budget_mm=1.0, min_wall_mm=1.5, bl_dir_lps=(1.0, 0.0, 0.0), depths_mm=(0.0, 5.0))
    masks_arg = {"bone": masks.bone, "mandibular_canal": masks.mandibular_canal}
    assert len(out.candidates) == 4
    for pc in out.candidates:
        ac = build_candidate(pc.id, pc.plan, vol, masks_arg, metric_names=names, config=cfg, safety=safety)
        for k in names:
            pv, av = pc.metrics[k], ac.metrics[k]
            if isinstance(pv, float):
                assert av == pytest.approx(pv, abs=1e-9), k
            else:
                assert av == pv and type(av) is type(pv), k


def test_decision_boundary_parity_planner_vs_adapter(r46):
    """Cùng Constraint -> cùng quyết định ở biên (ngưỡng đúng bằng giá trị đo)."""
    vol, masks, _, _ = r46
    safety = _r46_safety()
    out = plan_with_diagnostics(_planner_input(r46, safety))
    names = ("clearance_canal_min_effective_mm", "clearance_drill_canal_mm", "pair_violation_count")
    cfg = AdapterMeasurementConfig(error_budget_mm=1.0, min_wall_mm=1.5, bl_dir_lps=(1.0, 0.0, 0.0), depths_mm=(0.0,))
    masks_arg = {"bone": masks.bone, "mandibular_canal": masks.mandibular_canal}
    for pc in out.candidates:
        ac = build_candidate(pc.id, pc.plan, vol, masks_arg, metric_names=names, config=cfg, safety=safety)
        for metric, op in (("clearance_canal_min_effective_mm", ">="), ("clearance_drill_canal_mm", ">=")):
            thr = pc.metrics[metric]
            for delta in (-1e-9, 0.0, 1e-9):
                con = Constraint("T", metric, op, thr + delta, source="synthetic-test")
                a, _ = filter_feasible([pc], [con])
                b, _ = filter_feasible([ac], [con])
                assert bool(a) == bool(b)


def test_adapter_fail_closed_when_safety_metric_requested_without_config(r46):
    vol, masks, _, _ = r46
    cfg = AdapterMeasurementConfig(error_budget_mm=1.0, min_wall_mm=1.5, bl_dir_lps=(1.0, 0.0, 0.0), depths_mm=(0.0,))
    plan = _plan(platform=(0.0, 0.0, -21.0), axis=(0.0, 0.0, -1.0))
    margs = {"bone": masks.bone, "mandibular_canal": masks.mandibular_canal}
    with pytest.raises(AdapterError):
        build_candidate("c", plan, vol, margs, metric_names=("clearance_canal_path_mm",), config=cfg)
    only_canal = SafetyLinkConfig(canal=CanalSafetyConfig(_straight_canal()))
    with pytest.raises(AdapterError):  # pair metric nhưng chỉ bật canal
        build_candidate("c", plan, vol, margs, metric_names=("pair_violation_count",), config=cfg, safety=only_canal)
    with pytest.raises(AdapterError):  # mũi khoan chưa cấu hình
        build_candidate("c", plan, vol, margs, metric_names=("clearance_drill_canal_mm",), config=cfg, safety=only_canal)
    with pytest.raises(AdapterError):
        build_candidate("c", plan, vol, margs, metric_names=("in_catalog",), config=cfg, safety="x")  # type: ignore[arg-type]


def test_adapter_optout_unchanged_and_canonical_names_untouched(r46):
    vol, masks, _, _ = r46
    assert not (OPTIONAL_SAFETY_METRIC_NAMES & ADAPTER_CANONICAL)
    cfg = AdapterMeasurementConfig(error_budget_mm=1.0, min_wall_mm=1.5, bl_dir_lps=(1.0, 0.0, 0.0), depths_mm=(0.0, 5.0))
    plan = _plan(platform=(0.0, 0.0, -21.0), axis=(0.0, 0.0, -1.0))
    margs = {"bone": masks.bone, "mandibular_canal": masks.mandibular_canal}
    names = tuple(sorted(ADAPTER_CANONICAL))
    a = build_candidate("c", plan, vol, margs, metric_names=names, config=cfg)
    b = build_candidate("c", plan, vol, margs, metric_names=names, config=cfg, safety=_r46_safety())
    assert a.metrics == b.metrics


def test_adapter_mask_missing_makes_combined_none(r46):
    vol, masks, _, _ = r46
    cfg = AdapterMeasurementConfig(error_budget_mm=1.0, min_wall_mm=1.5, bl_dir_lps=(1.0, 0.0, 0.0), depths_mm=(0.0,))
    plan = _plan(platform=(0.0, 0.0, -21.0), axis=(0.0, 0.0, -1.0))
    empty_canal = LabelMap.from_volume(np.zeros(vol.data.shape, dtype=bool), vol)
    safety = SafetyLinkConfig(canal=CanalSafetyConfig(_straight_canal(z=-37.0)))
    c = build_candidate(
        "c", plan, vol, {"bone": masks.bone, "mandibular_canal": empty_canal},
        metric_names=("clearance_canal_min_effective_mm", "clearance_canal_path_mm"), config=cfg, safety=safety,
    )
    assert c.metrics["clearance_canal_min_effective_mm"] is None  # mask đã cấp nhưng rỗng: không báo an toàn
    assert c.metrics["clearance_canal_path_mm"] is not None


# ---------------------------------------------------------------------------
# 7. K10R: M1 (decide fail closed khi thiếu Constraint) và L1 (mask effective không hợp lệ)
# ---------------------------------------------------------------------------
def _decide_with(metrics_cfg, constraints):
    """Đường thật: planner -> decide (không gọi require_constraints_for trực tiếp)."""
    from ivn.decision import DecisionConfig, Objective, decide
    from ivn.decision.model import Candidate

    cand = Candidate("c1", _plan(), _measure(_plan(), metrics_cfg).metrics)
    cfg = DecisionConfig(
        version="K10-TEST",
        constraints=tuple(constraints),
        objectives=(Objective("clearance_canal_path_mm", "max"),),
        approved_by=REVIEWER,
    )
    return decide([cand], cfg)


def test_decide_raises_when_enabled_safety_metrics_have_no_constraint():
    from ivn.decision.model import DecisionError

    canal = SafetyLinkConfig(canal=CanalSafetyConfig(_straight_canal()))
    other = [Constraint("X", "in_catalog", "==", True, source="synthetic-test")]
    with pytest.raises(DecisionError):
        _decide_with(canal, other)
    drill = SafetyLinkConfig(canal=CanalSafetyConfig(
        _straight_canal(), DrillSafetyConfig(SLEEVE, DrillKitSpec(3.0))))
    only_body = [
        Constraint("B", "clearance_canal_path_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("B2", "clearance_canal_path_effective_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("M", "clearance_canal_min_effective_mm", ">=", 0.5, source="synthetic-test"),
    ]
    with pytest.raises(DecisionError) as ei:
        _decide_with(drill, only_body)  # thiếu Constraint mũi khoan
    assert "clearance_drill_canal" in str(ei.value)
    pairs = SafetyLinkConfig(pairs=PairSafetyConfig((_solid("n", (12.0, 0.0, 0.0)),), 3.0, 20.0))
    with pytest.raises(DecisionError):
        _decide_with(pairs, other)
    # đủ Constraint -> chạy được
    full = only_body + [
        Constraint("D1", "clearance_drill_canal_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("D2", "clearance_drill_canal_effective_mm", ">=", 0.5, source="synthetic-test"),
    ]
    res = _decide_with(drill, full)
    assert "c1" in res.rejected  # mũi khoan va chạm -> bị loại bởi Constraint


def test_decide_unchanged_without_safety_metrics():
    from ivn.decision import DecisionConfig, Objective, decide
    from ivn.decision.model import Candidate

    cand = Candidate("c1", _plan(), {"in_catalog": True, "estimated_cost_vnd": 1})
    cfg = DecisionConfig(
        version="K10-TEST",
        constraints=(Constraint("X", "in_catalog", "==", True, source="synthetic-test"),),
        objectives=(Objective("estimated_cost_vnd", "min"),),
        approved_by=REVIEWER,
    )
    assert decide([cand], cfg).presented == ["c1"]


def test_mask_effective_validation():
    cfg = SafetyLinkConfig(canal=CanalSafetyConfig(_straight_canal()))
    for bad in (True, "1.0", [1.0]):
        with pytest.raises(SafetyLinkError):
            _measure(_plan(), cfg, mask_canal_supplied=True, mask_canal_effective_mm=bad)
    for nf in (float("nan"), float("inf"), float("-inf")):
        m = _measure(_plan(), cfg, mask_canal_supplied=True, mask_canal_effective_mm=nf).metrics
        assert m["clearance_canal_min_effective_mm"] is None  # không để NaN/inf chui vào min
    ok = _measure(_plan(), cfg, mask_canal_supplied=True, mask_canal_effective_mm=np.float64(0.3)).metrics
    assert ok["clearance_canal_min_effective_mm"] == pytest.approx(0.3)

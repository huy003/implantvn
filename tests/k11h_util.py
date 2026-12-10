"""K11h (Owner A, 10/12): shared assertions for an RBH lower bound that may be UNKNOWN (None).

A certified number must stay <= ground truth (one-sided). ``None`` is the explicit UNKNOWN state:
the decision path must then NOT pass the candidate automatically (hard RBH constraint rejects it).
"""
from __future__ import annotations

from ivn.decision import Candidate, Constraint, DecisionConfig, Objective, decide
from ivn.decision.model import ImplantPlan


def rbh_safe_or_unknown(value, gt, spn=None, *, lower_slack=None) -> bool:
    """True if ``value`` is a certified number (checked <= gt); False if UNKNOWN (None)."""
    if value is None:
        return False
    assert value <= gt + 1e-6
    if lower_slack is not None:
        assert value >= gt - lower_slack - 1e-6
    return True


def assert_unknown_not_auto_pass(cand, *, threshold=0.0, reviewer="SYNTHETIC-REVIEWER-1") -> None:
    """An UNKNOWN-RBH candidate must be rejected by a hard RBH constraint (never auto-PASS)."""
    assert cand.metrics["residual_bone_height_mm"] is None
    if not isinstance(cand, Candidate):  # planner output -> decision candidate
        rp = cand.plan
        cand = Candidate(
            id=str(cand.id),
            plan=ImplantPlan(
                implant_kind=str(rp.implant_kind), diameter_mm=float(rp.diameter_mm),
                length_mm=float(rp.length_mm),
                platform_lps=tuple(float(v) for v in rp.platform_lps),
                axis_lps=tuple(float(v) for v in rp.axis_lps),
                graft_type=str(rp.graft_type),
                graft_volume_mm3=None if rp.graft_volume_mm3 is None else float(rp.graft_volume_mm3),
                catalog_ref=None if rp.catalog_ref is None else str(rp.catalog_ref),
            ),
            metrics=dict(cand.metrics),
        )
    cfg = DecisionConfig(
        version="K11H-UNKNOWN-GATE",
        approved_by=reviewer,
        constraints=(
            Constraint("C-RBH", "residual_bone_height_mm", ">", threshold, source="synthetic-test"),
        ),
        objectives=(Objective("residual_bone_height_mm", "max"),),
    )
    res = decide([cand], cfg)
    assert res.no_feasible and cand.id in res.rejected
    assert "C-RBH" in res.rejected[cand.id][0]

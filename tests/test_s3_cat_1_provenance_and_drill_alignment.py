"""S3-CAT-1 (DoD #8): drill_protocol/catalog role & strict-flush alignment, structured
provenance schema, and real_unlock two-gate enforcement.

All fixtures are 100% disposable test brands (zero real vendor data, zero patient PHI).
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(SLICER_PKG), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import real_unlock  # noqa: E402
from ivn import catalog as cat_mod  # noqa: E402
from ivn import drill_protocol as dp_mod  # noqa: E402
from ivn.catalog import (  # noqa: E402
    CatalogError,
    HandpiecePreset,
    review_catalog,
    validate_commercial_catalog_bundle,
)
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.drill_protocol import (  # noqa: E402
    DrillSpec,
    DrillStopSpec,
    ProtocolKitSpec,
    build_drilling_sequence,
)
from ivn.guide import GuideError, LipSpec, SleeveSpec  # noqa: E402

_VALID_SHA256 = "0123456789abcdef" * 4
_PARTIAL_DEPTH_MSG = "Bước cortical/countersink chỉ tới mào xương — chưa mô hình hoá độ sâu từng phần"


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _valid_provenance(
    *,
    human_verified: bool = True,
    verified_by: str | None = "BAC-SI-TAI-MAY",
    verified_at: str | None = None,
    publication_date: str = "2026-06-15",
    source_url: str | None = "https://docs.testdental.example/ifu/guided-kit.pdf",
) -> dict:
    if verified_at is None and human_verified:
        verified_at = (datetime.now(timezone.utc) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    prov: dict = {
        "document_code": "TDC-IFU-2026-01",
        "revision": "Rev B",
        "pdf_sha256": _VALID_SHA256,
        "publication_date": publication_date,
        "pdf_page_refs": {"implants": 3, "sleeves": 7, "drill_protocol": 12},
        "human_verified": human_verified,
        "transcribed_by": "Nguyen Van Minh",
    }
    if source_url is not None:
        prov["source_url"] = source_url
    if verified_by is not None:
        prov["verified_by"] = verified_by
    if verified_at is not None:
        prov["verified_at"] = verified_at
    return prov


def _valid_bundle_dict(*, with_provenance: bool = True) -> dict:
    # Total nominal + tip = length(10.0) + offset(5.0) + height(4.0) + lip(0.8) + tip(0.7) = 20.5 mm.
    # Working length 22.0 mm -> collar_height_mm = 1.5 mm.
    bundle: dict = {
        "units": "mm",
        "catalog_version": "2026.12-r1",
        "manufacturer": "TestDentalCorp",
        "system": "TestGuidedSys",
        "source_note": "Vendor IFU rev B verified at workstation",
        "not_real_clinical_products": False,
        "is_template": False,
        "items": [
            {
                "id": "TDC-IMP-1",
                "manufacturer": "TestDentalCorp",
                "system": "TestGuidedSys",
                "model": "TDTaper",
                "ref": "TDC-4010",
                "kind": "standard",
                "platform": "TDC-RP",
                "diameter_mm": 4.0,
                "apex_diameter_mm": 3.2,
                "length_mm": 10.0,
                "seat_diameter_mm": 4.2,
                "collar_height_mm": 0.5,
            }
        ],
        "components": [
            {
                "id": "TDC-SLV-1",
                "component": "sleeve",
                "ref": "TDC-SLV-50",
                "inner_diameter_mm": 5.0,
                "outer_diameter_mm": 6.0,
                "min_wall_mm": 0.4,
                "seat_diameter_mm": 6.2,
                "height_mm": 4.0,
                "collar_height_mm": 0.8,
                "offset_mm": 5.0,
                "lip": {"diameter_mm": 6.8, "height_mm": 0.8},
            }
        ],
        "drill_kit": {
            "units": "mm",
            "catalog_version": "2026.12-r1",
            "kit_ref": "TDC-KIT-1",
            "compatible_implant_refs": ["TDC-4010"],
            "drill_tip_length_mm": 0.7,
            "available_drill_lengths_mm": [20.5, 20.6, 22.0, 26.0],
            "handpiece": {
                "ref": "TDC-HP-1",
                "kit_ref": "TDC-KIT-1",
                "short_mm": 12.0,
                "long_mm": 21.0,
                "source": "TestDentalCorp IFU p.7",
            },
            "guidance_type": "c_stop",
            "drill_stop": {
                "inner_diameter_mm": 4.6,
                "outer_diameter_mm": 6.2,
                "min_wall_mm": 0.5,
                "opening_angle_deg": 150.0,
            },
            "drill_protocol": [
                {
                    "protocol_id": "PROTO-TDC-4010",
                    "implant_ref": "TDC-4010",
                    "sleeve_ref": "TDC-SLV-50",
                    "steps": [
                        {
                            "step_index": 1,
                            "drill_ref": "TDC-DRL-20",
                            "role": "pilot",
                            "diameter_mm": 2.0,
                            "working_length_mm": 22.0,
                            "collar_height_mm": 1.5,
                        },
                        {
                            "step_index": 2,
                            "drill_ref": "TDC-DRL-30",
                            "role": "twist",
                            "diameter_mm": 3.0,
                            "working_length_mm": 22.0,
                            "collar_height_mm": 1.5,
                        },
                        {
                            "step_index": 3,
                            "drill_ref": "TDC-DRL-38",
                            "role": "final",
                            "diameter_mm": 3.8,
                            "working_length_mm": 22.0,
                            "collar_height_mm": 1.5,
                        },
                    ],
                }
            ],
        },
    }
    if with_provenance:
        bundle["provenance"] = _valid_provenance()
    return bundle


def _build_sequence_from_bundle(bundle: dict, protocol_index: int = 0):
    """Project a commercial bundle record into ProtocolKitSpec + CatalogReview and run build_drilling_sequence."""
    kit_d = bundle["drill_kit"]
    proto = kit_d["drill_protocol"][protocol_index]
    item = next(it for it in bundle["items"] if it["ref"] == proto["implant_ref"])
    slv_row = next(c for c in bundle["components"] if c["ref"] == proto["sleeve_ref"])
    lip_row = slv_row.get("lip")
    lip = LipSpec(lip_row["diameter_mm"], lip_row["height_mm"]) if lip_row else None
    sleeve = SleeveSpec(
        slv_row["inner_diameter_mm"],
        slv_row["outer_diameter_mm"],
        slv_row["height_mm"],
        slv_row["offset_mm"],
        lip,
    )
    plan = ImplantPlan(
        item["kind"],
        item["diameter_mm"],
        item["length_mm"],
        (10.0, 20.0, 30.0),
        (0.0, 0.0, 1.0),
        "none",
        catalog_ref=item["ref"],
    )
    hp_d = kit_d["handpiece"]
    hp = HandpiecePreset(hp_d["ref"], hp_d["kit_ref"], hp_d["short_mm"], hp_d["long_mm"], hp_d["source"])
    stop_d = kit_d.get("drill_stop")
    stop = (
        DrillStopSpec(
            stop_d["inner_diameter_mm"],
            stop_d["outer_diameter_mm"],
            stop_d["min_wall_mm"],
            stop_d["opening_angle_deg"],
        )
        if stop_d is not None
        else None
    )
    drills = tuple(
        DrillSpec(
            st["drill_ref"],
            st["role"],
            st["diameter_mm"],
            st["working_length_mm"],
            step_index=st.get("step_index"),
        )
        for st in proto["steps"]
    )
    avail_raw = kit_d.get("available_drill_lengths_mm")
    kit = ProtocolKitSpec(
        kit_d["drill_tip_length_mm"],
        tuple(avail_raw) if avail_raw is not None else None,
        kit_d["kit_ref"],
        tuple(kit_d["compatible_implant_refs"]),
        hp,
        implant_ref=proto["implant_ref"],
        sleeve_ref=proto["sleeve_ref"],
        catalog_version=bundle["catalog_version"],
        source=bundle["source_note"],
        drills=drills,
        guidance_type="c_stop",
        drill_stop=stop,
        enforce_declared_order=True,
    )
    slv_saved = {
        "catalog_ref": slv_row["ref"],
        "component": "sleeve",
        "inner_diameter_mm": sleeve.inner_diameter_mm,
        "outer_diameter_mm": sleeve.outer_diameter_mm,
        "height_mm": sleeve.height_mm,
        "offset_mm": sleeve.offset_mm,
        "lip": {"diameter_mm": lip.diameter_mm, "height_mm": lip.height_mm} if lip else None,
    }
    saved = {
        "schema_version": 11,
        "catalog_version": bundle["catalog_version"],
        "units": "mm",
        "kit_ref": kit_d["kit_ref"],
        "handpiece": {
            "ref": hp.ref,
            "kit_ref": hp.kit_ref,
            "short_mm": hp.short_mm,
            "long_mm": hp.long_mm,
            "source": hp.source,
        },
        "components": [
            {
                "catalog_ref": item["ref"],
                "component": "implant",
                "diameter_mm": item["diameter_mm"],
                "length_mm": item["length_mm"],
                "apex_diameter_mm": item["apex_diameter_mm"],
            },
            slv_saved,
        ],
    }
    current = {
        "units": "mm",
        "catalog_version": bundle["catalog_version"],
        "items": [dict(saved["components"][0], ref=item["ref"])],
        "components": [dict(slv_saved, ref=slv_row["ref"])],
    }
    return build_drilling_sequence(plan, sleeve, kit, review_catalog(saved, current))


# ---------------------------------------------------------------------------
# R-CAT1-1: Single source of truth for drill roles & stages
# ---------------------------------------------------------------------------

def test_role_tables_are_single_source_of_truth() -> None:
    assert dp_mod._ALLOWED_DRILL_ROLES is cat_mod._ALLOWED_DRILL_ROLES
    assert dp_mod._DRILL_ROLE_STAGE is cat_mod._DRILL_ROLE_STAGE
    assert dp_mod._PARTIAL_DEPTH_DRILL_ROLES is cat_mod._PARTIAL_DEPTH_DRILL_ROLES
    assert dp_mod._PARTIAL_DEPTH_DRILL_ROLES == frozenset({"cortical", "countersink"})


# ---------------------------------------------------------------------------
# R-CAT1-2, R-CAT1-3, R-CAT1-4, R-CAT1-5: Parity & role/partial-depth rules
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "roles",
    [
        ("pilot", "twist", "final"),
        ("pilot", "twist", "shaping"),
        ("pilot", "twist", "shaping", "final"),
        ("initial", "twist", "final"),
        ("lance", "pilot", "final"),
        ("initial", "lance", "pilot", "twist", "tap", "final"),
        ("pilot", "twist", "tap"),
        ("pilot", "twist", "final", "tap"),
        ("pilot", "twist", "twist", "final"),
    ],
)
def test_ready_for_l6_all_7_allowed_role_patterns_succeed_in_both(tmp_path: Path, roles: tuple[str, ...]) -> None:
    bundle = _valid_bundle_dict()
    diams = [round(1.6 + 0.35 * i, 2) for i in range(len(roles))]
    bundle["drill_kit"]["drill_protocol"][0]["steps"] = [
        {
            "step_index": i + 1,
            "drill_ref": f"TDC-DRL-{i + 1}",
            "role": role,
            "diameter_mm": diams[i],
            "working_length_mm": 22.0,
            "collar_height_mm": 1.5,
        }
        for i, role in enumerate(roles)
    ]
    rep = validate_commercial_catalog_bundle(
        _write_json(tmp_path / "cat.json", bundle),
        strict_provenance=True,
    )
    assert rep["valid"] is True and rep["status"] == "READY_FOR_L6", rep["errors"]
    seq = _build_sequence_from_bundle(bundle)
    assert [s.role for s in seq.steps] == list(roles)
    assert [s.collar_height_mm for s in seq.steps] == [1.5] * len(roles)
    assert [s.tip_depth_mm for s in seq.steps] == [20.5] * len(roles)


@pytest.mark.parametrize("bad_role", ["cortical", "countersink"])
@pytest.mark.parametrize("pos", [0, 1, 2])
def test_partial_depth_roles_blocked_with_exact_message_and_code(
    tmp_path: Path, bad_role: str, pos: int
) -> None:
    bundle = _valid_bundle_dict()
    steps = bundle["drill_kit"]["drill_protocol"][0]["steps"]
    steps[pos]["role"] = bad_role
    # Even if flush/short length is also present, drill_protocol must emit the partial-depth message.
    steps[pos]["working_length_mm"] = 20.5
    steps[pos]["collar_height_mm"] = 0.0

    rep = validate_commercial_catalog_bundle(
        _write_json(tmp_path / "cat.json", bundle),
        strict_provenance=True,
    )
    assert rep["valid"] is False
    assert rep["status"] != "READY_FOR_L6"
    assert "DRILL_PARTIAL_DEPTH_ROLE_UNMODELLED" in rep["summary"]["error_codes"]
    assert "F06_DENSITY_CLAIM_DETECTED" not in rep["summary"]["error_codes"]

    with pytest.raises(GuideError, match=_PARTIAL_DEPTH_MSG):
        _build_sequence_from_bundle(bundle)


@pytest.mark.parametrize(
    "mutator,expected_code",
    [
        # Short protocol (< 3 steps) elevated to error
        (
            lambda b: b["drill_kit"]["drill_protocol"][0].__setitem__(
                "steps",
                [b["drill_kit"]["drill_protocol"][0]["steps"][0], dict(b["drill_kit"]["drill_protocol"][0]["steps"][2], step_index=2)],
            ),
            "SHORT_DRILL_PROTOCOL",
        ),
        # Flush shoulder (exact == 20.5 -> collar 0)
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][0].update(
                {"working_length_mm": 20.5, "collar_height_mm": 0.0}
            ),
            "DRILL_FLUSH_SHOULDER_NO_COLLAR",
        ),
        # Non-monotonic stage (final before shaping)
        (
            lambda b: (
                b["drill_kit"]["drill_protocol"][0]["steps"][1].update({"role": "final"}),
                b["drill_kit"]["drill_protocol"][0]["steps"][2].update({"role": "shaping"}),
            ),
            "DRILL_PROTOCOL_BAD_ROLE_ORDER",
        ),
        # First step stage > 1 (starts at twist)
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][0].update({"role": "twist"}),
            "DRILL_PROTOCOL_BAD_ROLE_ORDER",
        ),
        # Last step stage < 3 (ends at twist)
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][2].update({"role": "twist"}),
            "DRILL_PROTOCOL_BAD_ROLE_ORDER",
        ),
        # Duplicate pilot role
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][1].update({"role": "pilot"}),
            "DRILL_PROTOCOL_BAD_ROLE_ORDER",
        ),
        # Non-increasing diameter
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][1].update({"diameter_mm": 2.0}),
            "DRILL_PROTOCOL_NON_INCREASING_DIAMETER",
        ),
        # Reversed diameter order in declared table
        (
            lambda b: (
                b["drill_kit"]["drill_protocol"][0]["steps"][1].update({"diameter_mm": 3.8}),
                b["drill_kit"]["drill_protocol"][0]["steps"][2].update({"diameter_mm": 3.0}),
            ),
            "DRILL_PROTOCOL_NON_INCREASING_DIAMETER",
        ),
        # Out-of-order step_index
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][0].update({"step_index": 2}),
            "DRILL_PROTOCOL_BAD_STEP_ORDER",
        ),
        # Unsupported role
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][1].update({"role": "reamer"}),
            "INVALID_DRILL_ROLE",
        ),
        # Diameter exceeds implant / sleeve / stop
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][2].update({"diameter_mm": 4.2}),
            "DRILL_EXCEEDS_IMPLANT_DIAMETER",
        ),
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][2].update({"diameter_mm": 5.0}),
            "DRILL_EXCEEDS_SLEEVE_BORE",
        ),
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][2].update({"diameter_mm": 4.6}),
            "DRILL_EXCEEDS_STOP_BORE",
        ),
        # Working length not listed in kit
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][0].update({"working_length_mm": 24.0}),
            "DRILL_LENGTH_NOT_IN_KIT",
        ),
        # Partial step_index (R-CAT1-5/6 parity)
        (
            lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][1].pop("step_index"),
            "DRILL_PROTOCOL_BAD_STEP_ORDER",
        ),
        # Missing available_drill_lengths_mm (R-CAT1-5 parity)
        (
            lambda b: b["drill_kit"].pop("available_drill_lengths_mm"),
            "INVALID_DRILL_LENGTHS",
        ),
        # Missing drill_stop (R-CAT1-5 parity)
        (
            lambda b: b["drill_kit"].pop("drill_stop"),
            "INVALID_DRILL_STOP",
        ),
        # drill_stop bore >= sleeve contact diameter (R-CAT1-5 parity)
        (
            lambda b: b["drill_kit"]["drill_stop"].update({"inner_diameter_mm": 6.8, "outer_diameter_mm": 8.0}),
            "INVALID_DRILL_STOP",
        ),
        # drill_stop outer <= sleeve inner diameter (R-CAT1-5 parity)
        (
            lambda b: b["drill_kit"]["drill_stop"].update({"inner_diameter_mm": 2.0, "outer_diameter_mm": 5.0}),
            "INVALID_DRILL_STOP",
        ),
    ],
)
def test_contract_parity_rejections_match_guide_error(
    tmp_path: Path, mutator, expected_code: str
) -> None:
    bundle = _valid_bundle_dict()
    mutator(bundle)
    rep = validate_commercial_catalog_bundle(
        _write_json(tmp_path / "cat.json", bundle),
        strict_provenance=True,
    )
    assert rep["valid"] is False
    assert rep["status"] != "READY_FOR_L6"
    assert expected_code in rep["summary"]["error_codes"]
    if expected_code == "SHORT_DRILL_PROTOCOL":
        assert all(w["code"] != "SHORT_DRILL_PROTOCOL" for w in rep["warnings"])

    with pytest.raises(GuideError):
        _build_sequence_from_bundle(bundle)


# ---------------------------------------------------------------------------
# R-CAT1-6: Declared order must match strictly increasing diameter order
# ---------------------------------------------------------------------------

def test_declared_order_mismatch_and_step_index_guards_fail_closed() -> None:
    bundle = _valid_bundle_dict()
    # Build valid sequence baseline first.
    assert len(_build_sequence_from_bundle(bundle).steps) == 3

    # Swap step 2 and step 3 (keeping step_index 1, 2, 3) -> GuideError (no silent re-sort).
    swapped = deepcopy(bundle)
    s = swapped["drill_kit"]["drill_protocol"][0]["steps"]
    s[1], s[2] = dict(s[2], step_index=2), dict(s[1], step_index=3)
    with pytest.raises(GuideError):
        _build_sequence_from_bundle(swapped)

    # Partial step_index -> GuideError.
    partial = deepcopy(bundle)
    del partial["drill_kit"]["drill_protocol"][0]["steps"][1]["step_index"]
    with pytest.raises(GuideError):
        _build_sequence_from_bundle(partial)

    # Bool step_index -> GuideError.
    bool_idx = deepcopy(bundle)
    bool_idx["drill_kit"]["drill_protocol"][0]["steps"][0]["step_index"] = True
    with pytest.raises(GuideError):
        _build_sequence_from_bundle(bool_idx)

    # enforce_declared_order=True without step_index rejects unsorted drills.
    no_idx = deepcopy(bundle)
    steps = no_idx["drill_kit"]["drill_protocol"][0]["steps"]
    for st in steps:
        st.pop("step_index", None)
    steps[0], steps[1] = steps[1], steps[0]
    with pytest.raises(GuideError):
        _build_sequence_from_bundle(no_idx)

    # Non-bool enforce_declared_order rejected.
    plan = ImplantPlan("standard", 4.0, 10.0, (10.0, 20.0, 30.0), (0.0, 0.0, 1.0), "none", catalog_ref="TDC-4010")
    sleeve = SleeveSpec(5.0, 6.0, 4.0, 5.0, LipSpec(6.8, 0.8))
    hp = HandpiecePreset("TDC-HP-1", "TDC-KIT-1", 12.0, 21.0, "src")
    saved = {
        "schema_version": 11,
        "catalog_version": "2026.12-r1",
        "units": "mm",
        "kit_ref": "TDC-KIT-1",
        "handpiece": {"ref": hp.ref, "kit_ref": hp.kit_ref, "short_mm": hp.short_mm, "long_mm": hp.long_mm, "source": hp.source},
        "components": [
            {"catalog_ref": "TDC-4010", "component": "implant", "diameter_mm": 4.0, "length_mm": 10.0, "apex_diameter_mm": 3.2},
            {"catalog_ref": "TDC-SLV-50", "component": "sleeve", "inner_diameter_mm": 5.0, "outer_diameter_mm": 6.0, "height_mm": 4.0, "offset_mm": 5.0, "lip": {"diameter_mm": 6.8, "height_mm": 0.8}},
        ],
    }
    current = {
        "units": "mm",
        "catalog_version": "2026.12-r1",
        "items": [dict(saved["components"][0], ref="TDC-4010")],
        "components": [dict(saved["components"][1], ref="TDC-SLV-50")],
    }
    kit_bad_flag = ProtocolKitSpec(
        0.7, (22.0,), "TDC-KIT-1", ("TDC-4010",), hp,
        implant_ref="TDC-4010", sleeve_ref="TDC-SLV-50", catalog_version="2026.12-r1", source="src",
        drills=(
            DrillSpec("D1", "pilot", 2.0, 22.0),
            DrillSpec("D2", "twist", 3.0, 22.0),
            DrillSpec("D3", "final", 3.8, 22.0),
        ),
        guidance_type="c_stop",
        drill_stop=DrillStopSpec(4.6, 6.2, 0.5, 150.0),
        enforce_declared_order=1,  # type: ignore[arg-type]
    )
    with pytest.raises(GuideError):
        build_drilling_sequence(plan, sleeve, kit_bad_flag, review_catalog(saved, current))


# ---------------------------------------------------------------------------
# R-CAT1-7: Exact Fraction flush shoulder, -1 ULP, and +0.1 mm boundaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "height,offset,lip_h,tip,exact_total",
    [
        # IEEE 754 round-down case: 10.0 + 0.1 + 3.1 + 0.1 + 0.7 == 13.999999999999998 < 14.0
        (3.1, 0.1, 0.1, 0.7, 14.0),
        # IEEE 754 round-up case: 10.0 + 0.1 + 2.2 + 0.3 + 0.4 == 13.000000000000002 > 13.0
        (2.2, 0.1, 0.3, 0.4, 13.0),
    ],
)
def test_exact_fraction_flush_minus_1ulp_and_plus_01_boundaries(
    tmp_path: Path, height: float, offset: float, lip_h: float, tip: float, exact_total: float
) -> None:
    def _make(wl: float, collar: float) -> dict:
        b = _valid_bundle_dict()
        b["components"][0]["height_mm"] = height
        b["components"][0]["offset_mm"] = offset
        b["components"][0]["lip"]["height_mm"] = lip_h
        b["drill_kit"]["drill_tip_length_mm"] = tip
        b["drill_kit"]["available_drill_lengths_mm"] = [wl, exact_total + 1.0]
        for st in b["drill_kit"]["drill_protocol"][0]["steps"]:
            st["working_length_mm"] = wl
            st["collar_height_mm"] = collar
        return b

    # 1. Exact flush -> DRILL_FLUSH_SHOULDER_NO_COLLAR & GuideError
    flush_b = _make(exact_total, 0.0)
    rep_flush = validate_commercial_catalog_bundle(
        _write_json(tmp_path / "flush.json", flush_b),
        strict_provenance=True,
    )
    assert rep_flush["valid"] is False
    assert "DRILL_FLUSH_SHOULDER_NO_COLLAR" in rep_flush["summary"]["error_codes"]
    with pytest.raises(GuideError):
        _build_sequence_from_bundle(flush_b)

    # 2. -1 ULP -> DRILL_WORKING_LENGTH_INSUFFICIENT & GuideError
    wl_m1 = float(np.nextafter(exact_total, 0.0))
    short_b = _make(wl_m1, 0.0)
    rep_short = validate_commercial_catalog_bundle(
        _write_json(tmp_path / "short.json", short_b),
        strict_provenance=True,
    )
    assert rep_short["valid"] is False
    assert "DRILL_WORKING_LENGTH_INSUFFICIENT" in rep_short["summary"]["error_codes"]
    with pytest.raises(GuideError):
        _build_sequence_from_bundle(short_b)

    # 3. +0.1 mm -> READY_FOR_L6 & exact collar_height_mm == 0.1
    ok_wl = round(exact_total + 0.1, 1)
    ok_b = _make(ok_wl, 0.1)
    rep_ok = validate_commercial_catalog_bundle(
        _write_json(tmp_path / "ok.json", ok_b),
        strict_provenance=True,
    )
    assert rep_ok["valid"] is True and rep_ok["status"] == "READY_FOR_L6", rep_ok["errors"]
    seq = _build_sequence_from_bundle(ok_b)
    assert all(s.tip_depth_mm == exact_total for s in seq.steps)
    assert all(s.collar_height_mm == 0.1 for s in seq.steps)

    # 4. Contradictory collar_height_mm == 0.0 on sub-micron non-flush drill -> rejected
    sub_wl = exact_total + 5e-7
    zero_collar_b = _make(sub_wl, 0.0)
    rep_zc = validate_commercial_catalog_bundle(
        _write_json(tmp_path / "zero_collar.json", zero_collar_b),
        strict_provenance=True,
    )
    assert rep_zc["valid"] is False
    assert "DRILL_COLLAR_HEIGHT_MISMATCH" in rep_zc["summary"]["error_codes"]


# ---------------------------------------------------------------------------
# R-CAT1-8..12: Structured provenance block & NO URL carve-out in scan_catalog_phi
# ---------------------------------------------------------------------------

def test_valid_strict_provenance_and_empty_url_accepted(tmp_path: Path) -> None:
    b1 = _valid_bundle_dict()
    rep1 = validate_commercial_catalog_bundle(_write_json(tmp_path / "p1.json", b1), strict_provenance=True)
    assert rep1["valid"] is True and rep1["status"] == "READY_FOR_L6", rep1["errors"]

    for empty_url in ("", None):
        b2 = _valid_bundle_dict()
        if empty_url is None:
            b2["provenance"].pop("source_url")
        else:
            b2["provenance"]["source_url"] = ""
        rep2 = validate_commercial_catalog_bundle(_write_json(tmp_path / "p2.json", b2), strict_provenance=True)
        assert rep2["valid"] is True and rep2["status"] == "READY_FOR_L6", rep2["errors"]

    # Same-day UTC+7 morning verification (local date == publication_date)
    b3 = _valid_bundle_dict()
    today_vn = datetime.now(timezone(timedelta(hours=7)))
    b3["provenance"]["publication_date"] = today_vn.date().isoformat()
    b3["provenance"]["verified_at"] = (today_vn.replace(hour=0, minute=1, second=0, microsecond=0)).isoformat()
    rep3 = validate_commercial_catalog_bundle(_write_json(tmp_path / "p3.json", b3), strict_provenance=True)
    assert rep3["valid"] is True, rep3["errors"]

    # strict_provenance must be exact bool
    with pytest.raises(CatalogError):
        validate_commercial_catalog_bundle(tmp_path / "p1.json", strict_provenance=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://docs.testdental.example/ifu.pdf",
        "HTTPS://docs.testdental.example/ifu.pdf",
        "file:///etc/passwd",
        "data:text/html,hi",
        "javascript:alert(1)",
        "https://user:pass@docs.testdental.example/ifu.pdf",
        "https://user@docs.testdental.example/ifu.pdf",
        "https://docs.testdental.example/ifu.pdf?token=abc",
        "https://docs.testdental.example/ifu.pdf?",
        "https://docs.testdental.example/ifu.pdf#page=2",
        "https://docs.testdental.example/ifu.pdf#",
        "https://127.0.0.1/ifu.pdf",
        "https://[::1]/ifu.pdf",
        "https://2130706433/ifu.pdf",
        "https://localhost/ifu.pdf",
        "https://docs.testdental.example/" + "a" * 500,
        "https://docs.testdental.example/caf\u00e9.pdf",
        "https://docs.testdental.example/a b.pdf",
        "https://docs.testdental.example\\ifu.pdf",
        "https://docs.testdental.example:99999/ifu.pdf",
        "   ",
        123,
    ],
)
def test_provenance_url_validator_rejects_unsafe_urls_zero_echo(tmp_path: Path, bad_url) -> None:
    b = _valid_bundle_dict()
    b["provenance"]["source_url"] = bad_url
    rep = validate_commercial_catalog_bundle(_write_json(tmp_path / "u.json", b), strict_provenance=True)
    assert rep["valid"] is False
    assert "INVALID_PROVENANCE_URL" in rep["summary"]["error_codes"]
    if isinstance(bad_url, str) and len(bad_url) >= 6:
        assert bad_url not in json.dumps(rep, ensure_ascii=False)


def test_scan_catalog_phi_has_no_url_carve_out(tmp_path: Path) -> None:
    secret_id = "079099123456"
    b = _valid_bundle_dict()
    b["provenance"]["source_url"] = f"https://docs.testdental.example/doc/{secret_id}.pdf"
    rep = validate_commercial_catalog_bundle(_write_json(tmp_path / "phi_url.json", b), strict_provenance=True)
    assert rep["valid"] is False
    assert rep["phi_detected"] is True
    assert "PHI_NATIONAL_ID" in rep["summary"]["error_codes"]
    assert secret_id not in json.dumps(rep, ensure_ascii=False)


@pytest.mark.parametrize(
    "mutator,expected_code,secret",
    [
        # pdf_sha256
        (lambda p: p.update({"pdf_sha256": _VALID_SHA256.upper()}), "INVALID_PROVENANCE_SHA256", None),
        (lambda p: p.update({"pdf_sha256": _VALID_SHA256[:-1]}), "INVALID_PROVENANCE_SHA256", None),
        (lambda p: p.update({"pdf_sha256": _VALID_SHA256 + "a"}), "INVALID_PROVENANCE_SHA256", None),
        (lambda p: p.update({"pdf_sha256": "g" * 64}), "INVALID_PROVENANCE_SHA256", None),
        (lambda p: p.update({"pdf_sha256": "0x" + _VALID_SHA256}), "INVALID_PROVENANCE_SHA256", None),
        # publication_date
        (lambda p: p.update({"publication_date": "2026-02-30"}), "INVALID_PROVENANCE_DATE", None),
        (lambda p: p.update({"publication_date": "2026-13-01"}), "INVALID_PROVENANCE_DATE", None),
        (lambda p: p.update({"publication_date": "20260615"}), "INVALID_PROVENANCE_DATE", None),
        (lambda p: p.update({"publication_date": "2026-6-15"}), "INVALID_PROVENANCE_DATE", None),
        # verified_at
        (lambda p: p.update({"verified_at": "2026-06-20T10:00:00"}), "INVALID_PROVENANCE_VERIFIED_AT", None),
        (lambda p: p.update({"verified_at": "2026-06-20"}), "INVALID_PROVENANCE_VERIFIED_AT", None),
        (
            lambda p: p.update({"verified_at": (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")}),
            "INVALID_PROVENANCE_VERIFIED_AT",
            None,
        ),
        (lambda p: p.update({"verified_at": "2026-06-14T23:59:59Z"}), "INVALID_PROVENANCE_VERIFIED_AT", None),
        # pdf_page_refs
        (lambda p: p.update({"pdf_page_refs": {}}), "INVALID_PROVENANCE_PAGE_REFS", None),
        (lambda p: p.update({"pdf_page_refs": {"implants": 0}}), "INVALID_PROVENANCE_PAGE_REFS", None),
        (lambda p: p.update({"pdf_page_refs": {"implants": -2}}), "INVALID_PROVENANCE_PAGE_REFS", None),
        (lambda p: p.update({"pdf_page_refs": {"implants": True}}), "INVALID_PROVENANCE_PAGE_REFS", None),
        (lambda p: p.update({"pdf_page_refs": {"implants": 1.5}}), "INVALID_PROVENANCE_PAGE_REFS", None),
        (lambda p: p.update({"pdf_page_refs": {"implants": "3"}}), "INVALID_PROVENANCE_PAGE_REFS", None),
        # human_verified strict bool
        (lambda p: p.update({"human_verified": 1}), "INVALID_PROVENANCE_HUMAN_VERIFIED", None),
        (lambda p: p.update({"human_verified": 0}), "INVALID_PROVENANCE_HUMAN_VERIFIED", None),
        (lambda p: p.update({"human_verified": "true"}), "INVALID_PROVENANCE_HUMAN_VERIFIED", None),
        (lambda p: p.update({"human_verified": None}), "INVALID_PROVENANCE_HUMAN_VERIFIED", None),
        # verified_by: reject SYNTHETIC*, zero-width spoof, AI agents, unlisted reviewers
        (lambda p: p.update({"verified_by": "SYNTHETIC-REVIEWER-1"}), "INVALID_PROVENANCE_REVIEWER", "SYNTHETIC-REVIEWER-1"),
        (lambda p: p.update({"verified_by": "\u200bSYNTHETIC-REVIEWER-1"}), "INVALID_PROVENANCE_REVIEWER", "SYNTHETIC-REVIEWER-1"),
        (lambda p: p.update({"verified_by": "claude"}), "INVALID_PROVENANCE_REVIEWER", "claude"),
        (lambda p: p.update({"verified_by": "codex2"}), "INVALID_PROVENANCE_REVIEWER", "codex2"),
        (lambda p: p.update({"verified_by": "Dr-Unlisted-Person"}), "INVALID_PROVENANCE_REVIEWER", "Dr-Unlisted-Person"),
        # transcribed_by: reject AI/agents
        (lambda p: p.update({"transcribed_by": "claude"}), "INVALID_PROVENANCE_TRANSCRIBER", "claude"),
        (lambda p: p.update({"transcribed_by": "GPT-5"}), "INVALID_PROVENANCE_TRANSCRIBER", "GPT-5"),
        (lambda p: p.update({"transcribed_by": "agent-1"}), "INVALID_PROVENANCE_TRANSCRIBER", "agent-1"),
    ],
)
def test_provenance_field_negative_cases_zero_echo(
    tmp_path: Path, mutator, expected_code: str, secret: str | None
) -> None:
    b = _valid_bundle_dict()
    mutator(b["provenance"])
    rep = validate_commercial_catalog_bundle(_write_json(tmp_path / "neg.json", b), strict_provenance=True)
    assert rep["valid"] is False
    assert expected_code in rep["summary"]["error_codes"]
    if secret is not None:
        assert secret not in json.dumps(rep, ensure_ascii=False)


def test_strict_provenance_blocks_missing_unverified_and_template_flags(tmp_path: Path) -> None:
    # Missing provenance block
    b_miss = _valid_bundle_dict(with_provenance=False)
    rep_miss = validate_commercial_catalog_bundle(_write_json(tmp_path / "miss.json", b_miss), strict_provenance=True)
    assert rep_miss["valid"] is False
    assert "MISSING_PROVENANCE" in rep_miss["summary"]["error_codes"]

    # human_verified=False passes non-strict, fails strict
    b_unv = _valid_bundle_dict()
    b_unv["provenance"] = _valid_provenance(human_verified=False, verified_by=None, verified_at=None)
    p_unv = _write_json(tmp_path / "unv.json", b_unv)
    assert validate_commercial_catalog_bundle(p_unv, strict_provenance=False)["valid"] is True
    rep_unv_strict = validate_commercial_catalog_bundle(p_unv, strict_provenance=True)
    assert rep_unv_strict["valid"] is False
    assert "PROVENANCE_NOT_HUMAN_VERIFIED" in rep_unv_strict["summary"]["error_codes"]

    # not_real_clinical_products=True / is_template=True blocked
    for flag in ("not_real_clinical_products", "is_template"):
        b_flag = _valid_bundle_dict()
        b_flag[flag] = True
        rep_flag = validate_commercial_catalog_bundle(
            _write_json(tmp_path / f"{flag}.json", b_flag),
            strict_provenance=True,
        )
        assert rep_flag["valid"] is False
        assert "PLACEHOLDER_NOT_ALLOWED" in rep_flag["summary"]["error_codes"]


# ---------------------------------------------------------------------------
# R-CAT1-13: Two-gate real_unlock enforcement (zero echo)
# ---------------------------------------------------------------------------

def test_real_unlock_two_gate_enforcement_and_zero_echo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cat_path = tmp_path / "real_catalog.local.json"
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(cat_path))

    # 1. Implant-only clean catalog: planning PASSES, guide export FAILS.
    implant_only = {
        "units": "mm",
        "catalog_version": "2026.12-r1",
        "manufacturer": "TestDentalCorp",
        "system": "TestGuidedSys",
        "source_note": "Vendor datasheet rev 1",
        "items": _valid_bundle_dict()["items"],
    }
    _write_json(cat_path, implant_only)
    items, why = real_unlock.real_catalog_status()
    assert len(items) == 1 and why == ""
    g_items, g_why = real_unlock.real_catalog_guide_export_status()
    assert g_items == () and "MISSING_DRILL_KIT" in g_why

    # 2. READY_FOR_L6 catalog WITHOUT provenance: planning PASSES, guide export FAILS.
    no_prov = _valid_bundle_dict(with_provenance=False)
    _write_json(cat_path, no_prov)
    items, why = real_unlock.real_catalog_status()
    assert len(items) == 1 and why == ""
    g_items, g_why = real_unlock.real_catalog_guide_export_status()
    assert g_items == () and "MISSING_PROVENANCE" in g_why

    # 3. READY_FOR_L6 catalog WITH human_verified=False: planning PASSES, guide export FAILS.
    unverified = _valid_bundle_dict()
    unverified["provenance"] = _valid_provenance(human_verified=False, verified_by=None, verified_at=None)
    _write_json(cat_path, unverified)
    items, why = real_unlock.real_catalog_status()
    assert len(items) == 1 and why == ""
    g_items, g_why = real_unlock.real_catalog_status(require_guide_ready=True)
    assert g_items == () and "PROVENANCE_NOT_HUMAN_VERIFIED" in g_why

    # 4. READY_FOR_L6 catalog WITH strict provenance: BOTH gates PASS.
    full_ok = _valid_bundle_dict(with_provenance=True)
    _write_json(cat_path, full_ok)
    items, why = real_unlock.real_catalog_status()
    assert len(items) == 1 and why == ""
    g_items, g_why = real_unlock.real_catalog_guide_export_status()
    assert len(g_items) == 1 and g_why == ""

    # 5. PHI, F06, placeholder, bad implant geometry -> BOTH gates FAIL with codes/paths only, zero echo.
    bad_cases = [
        (lambda d: d.update({"source_note": "secret.patient@clinic.vn"}), "PHI_EMAIL", "secret.patient@clinic.vn"),
        (lambda d: d.update({"source_note": "Measured 850 HU cortical bone"}), "F06_DENSITY_CLAIM_DETECTED", "850 HU"),
        (lambda d: d.update({"source_note": "UNVERIFIED_EXAMPLE draft"}), "PLACEHOLDER_NOT_ALLOWED", "UNVERIFIED_EXAMPLE"),
        (lambda d: d["items"][0].update({"apex_diameter_mm": 4.9}), "IMPLANT_APEX_EXCEEDS_DIAMETER", None),
    ]
    for idx, (mutator, code, secret) in enumerate(bad_cases):
        bad = deepcopy(full_ok)
        mutator(bad)
        _write_json(cat_path, bad)
        p_items, p_why = real_unlock.real_catalog_status()
        g_items, g_why = real_unlock.real_catalog_guide_export_status()
        assert p_items == () and code in p_why, f"case {idx}: {p_why}"
        assert g_items == () and code in g_why, f"case {idx}: {g_why}"
        if secret is not None:
            assert secret not in p_why and secret not in g_why

    # 6. Non-bool require_guide_ready fails closed.
    bad_items, bad_why = real_unlock.real_catalog_status(require_guide_ready="yes")  # type: ignore[arg-type]
    assert bad_items == () and bad_why


# ---------------------------------------------------------------------------
# R-CAT1-14: Bind document revision & pdf_sha256 into drill export records
# ---------------------------------------------------------------------------

def test_provenance_revision_and_pdf_sha256_bound_in_export_records(tmp_path: Path) -> None:
    from ivn.report_data import build_drill_protocol_section, build_drill_protocol_table

    bundle = _valid_bundle_dict(with_provenance=True)
    rep = validate_commercial_catalog_bundle(
        _write_json(tmp_path / "bound.json", bundle),
        strict_provenance=True,
    )
    assert rep["valid"] is True and rep["status"] == "READY_FOR_L6"
    prov_summary = rep["provenance_summary"]
    assert prov_summary == {
        "document_code": "TDC-IFU-2026-01",
        "revision": "Rev B",
        "pdf_sha256": _VALID_SHA256,
    }

    # Failing/PHI/placeholder bundles must NOT leak provenance_summary.
    bad_b = _valid_bundle_dict(with_provenance=True)
    bad_b["source_note"] = "secret.patient@clinic.vn"
    bad_rep = validate_commercial_catalog_bundle(
        _write_json(tmp_path / "bound_bad.json", bad_b),
        strict_provenance=True,
    )
    assert bad_rep["valid"] is False
    assert "provenance_summary" not in bad_rep

    # Attach provenance_summary to ProtocolKitSpec -> emitted in table & section.
    base_seq = _build_sequence_from_bundle(bundle)
    bound_kit = replace(
        base_seq.kit,
        document_revision=prov_summary["revision"],
        document_pdf_sha256=prov_summary["pdf_sha256"],
    )
    bound_seq = build_drilling_sequence(base_seq.plan, base_seq.sleeve, bound_kit, base_seq.catalog_review)
    table = build_drill_protocol_table(bound_seq)
    assert table["document_revision"] == "Rev B"
    assert table["document_pdf_sha256"] == _VALID_SHA256
    section = build_drill_protocol_section(bound_seq, site_fdi=46)
    assert any(
        it["label"] == "Tài liệu hãng (phiên bản / SHA-256 PDF)"
        and "Rev B" in it["value"]
        and _VALID_SHA256 in it["value"]
        for it in section["items"]
    )

    # Unpaired or malformed revision / pdf_sha256 must fail closed.
    for bad_kwargs in (
        {"document_revision": "Rev B", "document_pdf_sha256": None},
        {"document_revision": None, "document_pdf_sha256": _VALID_SHA256},
        {"document_revision": " ", "document_pdf_sha256": _VALID_SHA256},
        {"document_revision": "Rev B", "document_pdf_sha256": _VALID_SHA256.upper()},
        {"document_revision": "Rev B", "document_pdf_sha256": "deadbeef"},
    ):
        with pytest.raises(GuideError):
            build_drilling_sequence(
                base_seq.plan,
                base_seq.sleeve,
                replace(base_seq.kit, **bad_kwargs),
                base_seq.catalog_review,
            )


def test_commercial_kit_template_field_guide_matches_s3_cat_1(tmp_path: Path) -> None:
    created = cat_mod.generate_commercial_catalog_template(tmp_path)
    kit_tpl = json.loads(created["kit_template"].read_text(encoding="utf-8"))
    dp_guide = kit_tpl["_FIELD_GUIDE"]["drill_protocol"]
    assert ">= 3 steps" in dp_guide
    assert "strictly >" in dp_guide
    assert "partial-depth crestal drill roles are disallowed" in dp_guide
    assert ">= 2 steps" not in dp_guide
    rep = validate_commercial_catalog_bundle(created["catalog_template"], created["kit_template"])
    assert rep["status"] == "PLACEHOLDER_ONLY"
    assert "F06_DENSITY_CLAIM_DETECTED" not in rep["summary"]["error_codes"]


# ---------------------------------------------------------------------------
# Static hygiene: Python 3.9 AST & zero bare except / except: pass
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rel_path",
    [
        "ivn/catalog.py",
        "ivn/drill_protocol.py",
        "ivn/report_data.py",
        "slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py",
    ],
)
def test_modified_sources_py39_ast_and_no_bare_except_pass(rel_path: str) -> None:
    src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path, feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"Bare except in {rel_path}:{node.lineno}"
            is_pass_only = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_pass_only, f"Silent except: pass in {rel_path}:{node.lineno}"

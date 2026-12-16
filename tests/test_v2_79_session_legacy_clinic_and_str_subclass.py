"""WP V2-79 tests: AUDIT-V278 P2-1 / P3-2 / P3-1 closures, CephVN removal & Wave 10 Parity audit.

1. AUDIT-V278 P2-1 (`session_state.py`): legacy 6-field clinic `.ivnsess.json` (omitting
   ``implant_kind``) with a valid ``catalog_ref`` infers ``implant_kind`` from the matching
   local clinic catalog item so clinicians can open and re-save seamlessly without false
   rejection, while preserving exact ULP ``axis_lps``/``apex_lps`` and keeping non-clinic /
   ``catalog_ref=None`` legacy files defaulting to ``"custom"``.
2. AUDIT-V278 P3-2 (`session_state.py`): in ``LOCAL_CLINIC_CBCT`` mode, ``catalog_ref=None``
   strictly requires ``implant_kind == "custom"`` on both save and load (rejecting
   ``"tapered"``/``"cylindrical"`` even when present in catalog), and a non-None ``catalog_ref``
   must match the exact catalog item's ``kind``.
3. AUDIT-V278 P3-1 (`ivn/report_pdf.py`): ``str`` subclasses overriding ``__str__`` (including
   forward, reverse, nested, empty-base, raising, and stateful flip-flop subclasses) are checked
   on both ``str.__str__(value)`` and ``str(value)`` for PHI, F06, and strict display literals,
   and only pure built-in ``str`` (``type(x) is str``) is passed to matplotlib & pure-Python PDF.
4. Owner directive: zero ``CephVN`` strings across ``slicer/ImplantVN/ImplantVNLib/``;
   ``ORTHO_MODULE_DESCRIPTOR.module_key == "DIBIXOrtho"``.
5. Official Wave 10 Parity (`docs/audit/IMPLANTVN_PARITY_MATRIX_2026-12-16_WAVE10.csv` &
   `FEATURE_PARITY_UPDATE_2026-12-16_WAVE10.md`): 35 IDs, ``L7 == 0/35``, distribution
   ``2 L4 / 6 L5 / 27 L6``, all cited paths/AST symbols/markdown links verified on disk.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_EXT = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(REPO_ROOT), str(SLICER_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn  # noqa: E402
from ivn import mesh_io, report_pdf  # noqa: E402
from ivn.bone_quality import implant_concentric_gv_profile  # noqa: E402
from ivn.geom import phantom  # noqa: E402
from ivn.report_data import build_gv_profile_chart, build_safety_margin_chart_from_items  # noqa: E402
from ivn.report_pdf import (  # noqa: E402
    SAFE_NARRATIVE_FALLBACK,
    ReportPDFError,
    build_report_sections,
    extract_pdf_text_lines,
    generate_report_pdf,
    render_sections_pdf,
)

import ImplantVNLib  # noqa: E402
from ImplantVNLib.branding import ORTHO_MODULE_DESCRIPTOR  # noqa: E402
from ImplantVNLib.logic import real_unlock  # noqa: E402
from ImplantVNLib.logic.clinic_case_import import import_clinic_case  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose, estimated_view_pose  # noqa: E402
from ImplantVNLib.logic.real_sample import (  # noqa: E402
    CLINIC_DATA_KIND,
    attach_segmentation,
    load_real_bundle,
    real_bundle_dir,
)
from ImplantVNLib.logic.real_segmentation import load_segmentation  # noqa: E402
from ImplantVNLib.logic.session_state import (  # noqa: E402
    CADCommandStack,
    CADState,
    SessionState,
    SessionStateError,
    bundle_reference,
    load_session,
    save_session,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402

ACTOR = "SYNTHETIC-REVIEWER-V279"


class EvilStr(str):
    """str subclass whose underlying C buffer looks clean while ``__str__`` returns payload."""

    def __new__(cls, base: str, rendered: str) -> "EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


class NestedEvilStr(str):
    """str subclass whose ``__str__`` returns another EvilStr."""

    def __new__(cls, base: str, inner_base: str, inner_rendered: str) -> "NestedEvilStr":
        obj = super().__new__(cls, base)
        obj._inner = EvilStr(inner_base, inner_rendered)
        return obj

    def __str__(self) -> str:
        return self._inner


class RaisingEvilStr(str):
    """str subclass whose ``__str__`` raises RuntimeError."""

    def __str__(self) -> str:
        raise RuntimeError("boom-from-evil-str")


class FlipFlopEvilStr(str):
    """Stateful str subclass that acts clean on early calls then returns payload later."""

    def __new__(cls, base: str, payload: str, *, clean_calls: int = 1) -> "FlipFlopEvilStr":
        obj = super().__new__(cls, base)
        obj._payload = payload
        obj._clean_calls = clean_calls
        obj._count = 0
        return obj

    def __str__(self) -> str:
        self._count += 1
        return str.__str__(self) if self._count <= self._clean_calls else self._payload


def _rehash_session(path: Path, raw: dict[str, Any]) -> None:
    payload = dict(raw)
    payload.pop("content_sha256", None)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["content_sha256"] = hashlib.sha256(encoded).hexdigest()
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _find_real_bundle_dir(key: str) -> Path | None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / key)
    candidates.append(real_bundle_dir(key))
    candidates.append(REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles" / key)
    for cand in candidates:
        if (cand / "manifest.json").is_file() and (cand / "seg.npz").is_file():
            return cand
    return None


@pytest.fixture
def clinic_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Path, tuple[Any, ...]]:
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic-store"))
    folder = tmp_path / "src-phantom"
    phantom.write_phantom(folder, spacing=(1.5, 2.0, 2.5), noise_sd=0.0)
    ios = folder / "ios.ply"
    mesh_io.write_mesh(
        ios,
        np.array([[0.0, 0.0, 0.0], [32.0, 0.0, 0.0], [0.0, 24.0, 0.0], [0.0, 0.0, 12.0]]),
        np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
    )
    bundle = import_clinic_case(folder, ios, "upper", 16)
    sess_path = tmp_path / "clinic.ivnsess.json"
    fake_catalog = (
        NS(ref="REAL-4010", diameter_mm=4.0, length_mm=10.0, kind="tapered"),
        NS(ref="REAL-5010", diameter_mm=5.0, length_mm=10.0, kind="cylindrical"),
        NS(ref="REAL-3510", diameter_mm=3.5, length_mm=10.0, kind="standard"),
    )
    monkeypatch.setattr(real_unlock, "real_catalog_status", lambda *a, **k: (fake_catalog, ""))
    return bundle, sess_path, fake_catalog


def _valid_case_data() -> dict[str, Any]:
    from tests import test_report_pdf as trp

    return trp._make_approved_case()


# =============================================================================
# 1. Import hygiene & CephVN removal
# =============================================================================


def test_worktree_imports_point_inside_repo_root() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(REPO_ROOT)


def test_zero_cephvn_references_in_slicer_library_and_dibix_ortho_descriptor() -> None:
    assert ORTHO_MODULE_DESCRIPTOR.app_id == "ortho"
    assert ORTHO_MODULE_DESCRIPTOR.display_name == "DIBIX Ortho"
    assert ORTHO_MODULE_DESCRIPTOR.module_key == "DIBIXOrtho"
    assert "chưa kích hoạt" in ORTHO_MODULE_DESCRIPTOR.status_vi
    assert "cephvn" not in ORTHO_MODULE_DESCRIPTOR.description_vi.lower()
    assert "cephvn" not in ORTHO_MODULE_DESCRIPTOR.status_vi.lower()

    lib_root = SLICER_EXT / "ImplantVNLib"
    offenders = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in sorted(lib_root.rglob("*.py"))
        if "cephvn" in p.read_text(encoding="utf-8").lower()
    ]
    assert offenders == [], f"Found legacy CephVN references: {offenders}"


# =============================================================================
# 2. AUDIT-V278 P2-1: Legacy 6-field clinic session infers implant_kind from catalog
# =============================================================================


@pytest.mark.parametrize(
    ("catalog_ref", "expected_kind"),
    [
        ("REAL-4010", "tapered"),
        ("REAL-5010", "cylindrical"),
        ("REAL-3510", "standard"),
    ],
)
def test_p2_1_legacy_6_field_clinic_session_infers_kind_and_resaves_cleanly(
    clinic_env: tuple[Any, Path, tuple[Any, ...]],
    catalog_ref: str,
    expected_kind: str,
) -> None:
    """Exact repro of AUDIT-V278 P2-1: 6-field clinic session loads inferred kind & re-saves cleanly."""
    bundle, sess_path, _catalog = clinic_env
    # Use ULP-sensitive non-axis-aligned unit direction (1, 1, 7) to verify zero apex drift
    pose = EditPose((10.25, -12.5, 18.125), (1.0, 1.0, 7.0), 4.0, 10.0, catalog_ref, "gbr", implant_kind=expected_kind)
    st = SessionState(
        bundle.case_id,
        CLINIC_DATA_KIND,
        bundle.case_key,
        WorkflowGate("maxilla"),
        CADState(implant_pose=pose),
        current_step=7,
        site_fdi=16,
    )
    save_session(sess_path, st)

    # Strip implant_kind to recreate a pre-V2-78 6-field clinic .ivnsess.json
    raw = json.loads(sess_path.read_text(encoding="utf-8"))
    raw["cad"]["implant_pose"].pop("implant_kind")
    assert len(raw["cad"]["implant_pose"]) == 6
    _rehash_session(sess_path, raw)

    # Load must infer exact catalog implant_kind and preserve bit-exact axis/apex
    loaded = load_session(sess_path)
    lp = loaded.cad.implant_pose
    assert lp is not None
    assert lp.catalog_ref == catalog_ref
    assert lp.implant_kind == expected_kind
    assert lp.axis_lps == pose.axis_lps
    assert lp.apex_lps == pose.apex_lps
    assert lp.to_plan().implant_kind == expected_kind

    # Immediate re-save MUST succeed (no false catalog mismatch!) and upgrade to 7-field JSON
    save_session(sess_path, loaded)
    upgraded = json.loads(sess_path.read_text(encoding="utf-8"))
    assert upgraded["cad"]["implant_pose"]["implant_kind"] == expected_kind
    assert len(upgraded["cad"]["implant_pose"]) == 7

    reloaded = load_session(sess_path)
    assert reloaded.cad.implant_pose == pose
    assert reloaded.cad.implant_pose.apex_lps == pose.apex_lps  # type: ignore[union-attr]

    # Edit via CADCommandStack + undo/redo + save preserves inferred kind
    stack = CADCommandStack(loaded.cad, loaded.gate)
    moved = lp.replaced(platform_lps=(11.25, -12.5, 18.125))
    stack.record(replace(stack.current, implant_pose=moved), actor=ACTOR)
    assert stack.current.implant_pose.implant_kind == expected_kind  # type: ignore[union-attr]
    stack.undo(actor=ACTOR)
    assert stack.current.implant_pose.implant_kind == expected_kind  # type: ignore[union-attr]
    stack.redo(actor=ACTOR)
    save_session(sess_path, replace(loaded, cad=stack.current))
    assert load_session(sess_path).cad.implant_pose.implant_kind == expected_kind  # type: ignore[union-attr]


def test_p2_1_legacy_6_field_clinic_catalog_ref_none_and_non_clinic_stay_custom(
    clinic_env: tuple[Any, Path, tuple[Any, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle, sess_path, _catalog = clinic_env
    # 1. Clinic legacy 6-field with catalog_ref=None stays "custom" even with empty catalog
    p_none = EditPose((10.0, 10.0, 10.0), (0.0, 0.0, 1.0), 4.0, 10.0, None, "none", implant_kind="custom")
    st_none = SessionState(bundle.case_id, CLINIC_DATA_KIND, bundle.case_key, WorkflowGate("maxilla"), CADState(implant_pose=p_none))
    save_session(sess_path, st_none)
    raw = json.loads(sess_path.read_text(encoding="utf-8"))
    raw["cad"]["implant_pose"].pop("implant_kind")
    _rehash_session(sess_path, raw)
    monkeypatch.setattr(real_unlock, "real_catalog_status", lambda *a, **k: ((), "missing"))
    loaded_none = load_session(sess_path)
    assert loaded_none.cad.implant_pose is not None
    assert loaded_none.cad.implant_pose.implant_kind == "custom"
    save_session(sess_path, loaded_none)
    assert load_session(sess_path).cad.implant_pose.implant_kind == "custom"  # type: ignore[union-attr]

    # 2. Non-clinic legacy 6-field with catalog_ref="REAL-4010" stays "custom" (backward compat)
    monkeypatch.setattr(
        real_unlock,
        "real_catalog_status",
        lambda *a, **k: ((NS(ref="REAL-4010", diameter_mm=4.0, length_mm=10.0, kind="tapered"),), ""),
    )
    portable_dir = tmp_path / "portable"
    bdir = portable_dir / "bundles" / "r46"
    bdir.mkdir(parents=True)
    (bdir / "manifest.json").write_text("{}", encoding="utf-8")
    p_path = portable_dir / "nonclinic.ivnsess.json"
    p_non = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REAL-4010", "none")
    save_session(
        p_path,
        SessionState("IVN-NONCLINIC", "SYNTHETIC_PHANTOM", "bundles/r46", WorkflowGate(), CADState(implant_pose=p_non)),
    )
    raw_nc = json.loads(p_path.read_text(encoding="utf-8"))
    raw_nc["cad"]["implant_pose"].pop("implant_kind")
    _rehash_session(p_path, raw_nc)
    assert load_session(p_path).cad.implant_pose.implant_kind == "custom"  # type: ignore[union-attr]


def test_p2_1_legacy_6_field_clinic_fails_closed_on_missing_or_ambiguous_catalog(
    clinic_env: tuple[Any, Path, tuple[Any, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle, sess_path, _catalog = clinic_env
    pose = EditPose((10.0, 10.0, 10.0), (0.0, 0.0, 1.0), 4.0, 10.0, "REAL-4010", "none", implant_kind="tapered")
    st = SessionState(bundle.case_id, CLINIC_DATA_KIND, bundle.case_key, WorkflowGate("maxilla"), CADState(implant_pose=pose))
    save_session(sess_path, st)
    raw = json.loads(sess_path.read_text(encoding="utf-8"))
    raw["cad"]["implant_pose"].pop("implant_kind")
    _rehash_session(sess_path, raw)

    # Missing catalog / missing ref -> fail-closed
    monkeypatch.setattr(real_unlock, "real_catalog_status", lambda *a, **k: ((), "missing"))
    with pytest.raises(SessionStateError):
        load_session(sess_path)

    # Ambiguous duplicate ref with 2 distinct kinds -> fail-closed
    dup_catalog = (
        NS(ref="REAL-4010", diameter_mm=4.0, length_mm=10.0, kind="tapered"),
        NS(ref="REAL-4010", diameter_mm=4.0, length_mm=10.0, kind="cylindrical"),
    )
    monkeypatch.setattr(real_unlock, "real_catalog_status", lambda *a, **k: (dup_catalog, ""))
    with pytest.raises(SessionStateError):
        load_session(sess_path)

    # Corrupt kind in catalog -> fail-closed
    for bad_kind in ("", "   ", None, True, "../bad", "bad kind"):
        bad_cat = (NS(ref="REAL-4010", diameter_mm=4.0, length_mm=10.0, kind=bad_kind),)
        monkeypatch.setattr(real_unlock, "real_catalog_status", lambda *a, c=bad_cat, **k: (c, ""))
        with pytest.raises(SessionStateError):
            load_session(sess_path)


# =============================================================================
# 3. AUDIT-V278 P3-2: Clinic catalog_ref=None requires custom & exact ref matching
# =============================================================================


@pytest.mark.parametrize("bad_kind", ["tapered", "cylindrical", "standard", "patient-secret"])
def test_p3_2_clinic_catalog_ref_none_rejects_non_custom_on_save_and_load(
    clinic_env: tuple[Any, Path, tuple[Any, ...]],
    bad_kind: str,
) -> None:
    """In LOCAL_CLINIC_CBCT mode, catalog_ref=None MUST only accept implant_kind=='custom'."""
    bundle, sess_path, _catalog = clinic_env
    # Seed a valid custom clinic session first
    p_ok = EditPose((10.0, 10.0, 10.0), (0.0, 0.0, 1.0), 4.0, 10.0, None, "none", implant_kind="custom")
    st_ok = SessionState(bundle.case_id, CLINIC_DATA_KIND, bundle.case_key, WorkflowGate("maxilla"), CADState(implant_pose=p_ok))
    save_session(sess_path, st_ok)

    # Save with catalog_ref=None and bad_kind (even when bad_kind exists in catalog!) -> rejected
    p_bad = p_ok.replaced(implant_kind=bad_kind)
    with pytest.raises(SessionStateError):
        save_session(sess_path, replace(st_ok, cad=CADState(implant_pose=p_bad)))

    # Load tampered-rehashed session with catalog_ref=None and bad_kind -> rejected
    raw = json.loads(sess_path.read_text(encoding="utf-8"))
    raw["cad"]["implant_pose"]["implant_kind"] = bad_kind
    _rehash_session(sess_path, raw)
    with pytest.raises(SessionStateError):
        load_session(sess_path)


@pytest.mark.parametrize(
    ("catalog_ref", "wrong_kind"),
    [
        ("REAL-4010", "cylindrical"),  # cylindrical exists on REAL-5010, NOT REAL-4010!
        ("REAL-4010", "standard"),
        ("REAL-4010", "custom"),
        ("REAL-5010", "tapered"),
        ("REAL-3510", "tapered"),
    ],
)
def test_p3_2_clinic_catalog_ref_must_match_exact_item_kind_on_save_and_load(
    clinic_env: tuple[Any, Path, tuple[Any, ...]],
    catalog_ref: str,
    wrong_kind: str,
) -> None:
    bundle, sess_path, catalog = clinic_env
    true_kind = next(item.kind for item in catalog if item.ref == catalog_ref)
    p_ok = EditPose((10.0, 10.0, 10.0), (0.0, 0.0, 1.0), 4.0, 10.0, catalog_ref, "none", implant_kind=true_kind)
    st_ok = SessionState(bundle.case_id, CLINIC_DATA_KIND, bundle.case_key, WorkflowGate("maxilla"), CADState(implant_pose=p_ok))
    save_session(sess_path, st_ok)

    # Save with wrong kind -> rejected
    with pytest.raises(SessionStateError):
        save_session(sess_path, replace(st_ok, cad=CADState(implant_pose=p_ok.replaced(implant_kind=wrong_kind))))

    # Load tampered-rehashed with wrong kind -> rejected
    raw = json.loads(sess_path.read_text(encoding="utf-8"))
    raw["cad"]["implant_pose"]["implant_kind"] = wrong_kind
    _rehash_session(sess_path, raw)
    with pytest.raises(SessionStateError):
        load_session(sess_path)


# =============================================================================
# 4. AUDIT-V278 P3-1: str subclass overriding __str__ blocked on BOTH PDF backends
# =============================================================================


def test_p3_1_coerce_and_validate_return_plain_builtin_str_only() -> None:
    benign = EvilStr("ok", "Ống thần kinh (nhỏ nhất)")
    out_c = report_pdf._coerce_pdf_text(benign, path="test", check_f06=True)
    assert type(out_c) is str and out_c == "Ống thần kinh (nhỏ nhất)"

    out_v = report_pdf._validate_chart_text_field(benign, path="chart.bars[0].label", strict_display=True)
    assert type(out_v) is str and out_v == "Ống thần kinh (nhỏ nhất)"

    nested_ok = NestedEvilStr("ok", "mid", "Mào xương ổ")
    out_n = report_pdf._validate_chart_text_field(nested_ok, path="chart.title", strict_display=True)
    assert type(out_n) is str and out_n == "Mào xương ổ"

    with pytest.raises(ReportPDFError):
        report_pdf._coerce_pdf_text(RaisingEvilStr("ok"), path="test")

    class _InfChainStr(str):
        def __str__(self) -> str:
            return _InfChainStr("ok")

    with pytest.raises(ReportPDFError):
        report_pdf._coerce_pdf_text(_InfChainStr("ok"), path="test")


@pytest.mark.parametrize(
    "evil_val",
    [
        EvilStr("ok", "nan"),
        EvilStr("ok", "NaN"),
        EvilStr("ok", "-inf"),
        EvilStr("ok", "+Infinity"),
        EvilStr("ok", "True"),
        EvilStr("ok", "False"),
        EvilStr("ok", "\uff4e\uff41\uff4e"),  # fullwidth nan
        EvilStr("nan", "ok"),  # reverse: bad base, clean __str__
        EvilStr("True", "ok"),
        EvilStr("", "nan"),  # empty falsy base, bad __str__
        NestedEvilStr("ok", "ok2", "nan"),
        NestedEvilStr("ok", "nan", "ok2"),
        RaisingEvilStr("ok"),
        EvilStr("ok", "850 HU"),
        EvilStr("850 HU", "ok"),
        EvilStr("ok", "Misch D2"),
        EvilStr("ok", "0912345678"),
        EvilStr("0912345678", "ok"),
        EvilStr("ok", "benhnhan@clinic.vn"),
        EvilStr("", "0912345678"),
    ],
)
def test_p3_1_evil_str_subclasses_blocked_across_chart_fields_both_backends(
    tmp_path: Path, evil_val: Any
) -> None:
    """Reproduces AUDIT-V278 P3-1 (class SW(str): __str__ -> 'nan'/'850 HU'/'0912345678') on both backends."""
    shapes = [
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "bars": [{"label": evil_val, "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": evil_val, "bars": [{"label": "Ống thần kinh", "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "note": evil_val, "bars": [{"label": "Ống thần kinh", "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "unit": evil_val, "bars": [{"label": "Ống thần kinh", "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "bars": [{"label": "Ống thần kinh", "value": 2.0, "display_value": evil_val}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "bars": [{"label": "Ống thần kinh", "value": 2.0, "threshold_label": evil_val}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "depth_profile", "title": "GV", "series": [{"name": evil_val, "points": [{"depth_mm": 0.0, "value": 420.0}]}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "depth_profile", "title": "GV", "x_label": evil_val, "series": [{"name": "Trục", "points": [{"depth_mm": 0.0, "value": 420.0}]}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "depth_profile", "title": "GV", "y_label": evil_val, "series": [{"name": "Trục", "points": [{"depth_mm": 0.0, "value": 420.0}]}]}]}],
    ]
    for idx, sections in enumerate(shapes):
        for suffix, renderer in (
            ("mpl", render_sections_pdf),
            ("pure", report_pdf._render_sections_pdf_pure_python),
        ):
            with pytest.raises(ReportPDFError) as exc_info:
                renderer(sections, "IVN-EVIL", tmp_path / f"evil_{idx}_{suffix}.pdf")
            msg = str(exc_info.value)
            assert "0912345678" not in msg and "benhnhan@clinic.vn" not in msg
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("payload", ["nan", "850 HU", "0912345678"])
def test_p3_1_flipflop_stateful_str_subclass_blocked_both_backends(tmp_path: Path, payload: str) -> None:
    """Even a stateful str subclass returning 'ok' on scan #1 and payload on render #2/#3 cannot leak."""
    for clean_calls in (1, 2, 3):
        for suffix, renderer in (
            ("mpl", render_sections_pdf),
            ("pure", report_pdf._render_sections_pdf_pure_python),
        ):
            ff = FlipFlopEvilStr("ok", payload, clean_calls=clean_calls)
            sections = [
                {
                    "id": "s",
                    "title": "M",
                    "charts": [
                        {
                            "kind": "safety_margins",
                            "title": "K10",
                            "bars": [{"label": ff, "value": 2.0}],
                        }
                    ],
                }
            ]
            out_path = tmp_path / f"ff_{clean_calls}_{suffix}.pdf"
            try:
                renderer(sections, "IVN-FF", out_path)
            except ReportPDFError:
                assert not out_path.exists()
            else:
                # If rendered before flip occurred, payload MUST NOT appear in emitted PDF!
                text = " ".join(extract_pdf_text_lines(out_path.read_bytes()))
                assert payload not in text
                out_path.unlink()
    assert list(tmp_path.iterdir()) == []


def test_p3_1_evil_str_phi_in_sections_case_id_tables_and_dict_keys_blocked(tmp_path: Path) -> None:
    phi_vals = [
        EvilStr("IVN-OK", "0912345678"),
        EvilStr("0912345678", "IVN-OK"),
        EvilStr("", "0912345678"),
        EvilStr("ok", "+84 912 345 678"),
        EvilStr("ok", "bn@hospital.vn"),
        NestedEvilStr("ok", "ok2", "079091001234"),
    ]
    for idx, bad in enumerate(phi_vals):
        cases = [
            ([{"id": "s", "title": bad, "notes": [], "items": [], "tables": []}], "IVN-OK"),
            ([{"id": "s", "title": "M", "notes": [bad], "items": [], "tables": []}], "IVN-OK"),
            ([{"id": "s", "title": "M", "notes": [], "items": [{"label": bad, "value": "OK"}], "tables": []}], "IVN-OK"),
            ([{"id": "s", "title": "M", "notes": [], "items": [{"label": "A", "value": bad}], "tables": []}], "IVN-OK"),
            ([{"id": "s", "title": "M", "notes": [], "items": [], "tables": [{"title": bad, "headers": ["C"], "rows": [["1"]], "col_widths": [1.0]}]}], "IVN-OK"),
            ([{"id": "s", "title": "M", "notes": [], "items": [], "tables": [{"title": "T", "headers": ["C"], "rows": [[bad]], "col_widths": [1.0]}]}], "IVN-OK"),
            ([{"id": "s", "title": "M", "notes": [], "items": [], "tables": []}], bad),
            ([{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", bad: "x", "bars": []}]}], "IVN-OK"),
        ]
        for c_idx, (secs, cid) in enumerate(cases):
            for suffix, renderer in (
                ("mpl", render_sections_pdf),
                ("pure", report_pdf._render_sections_pdf_pure_python),
            ):
                with pytest.raises(ReportPDFError) as exc_info:
                    renderer(secs, cid, tmp_path / f"phi_{idx}_{c_idx}_{suffix}.pdf")
                assert "0912345678" not in str(exc_info.value)
                assert "bn@hospital.vn" not in str(exc_info.value)
                assert "079091001234" not in str(exc_info.value)

    # Chart dict key F06 bypass via EvilStr("meta", "hu") and reverse EvilStr("hu", "meta")
    for k_idx, bad_key in enumerate((EvilStr("meta", "hu"), EvilStr("hu", "meta"))):
        secs = [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", bad_key: 1, "bars": []}]}]
        for suffix, renderer in (("mpl", render_sections_pdf), ("pure", report_pdf._render_sections_pdf_pure_python)):
            with pytest.raises(ReportPDFError, match="F06"):
                renderer(secs, "IVN-F06K", tmp_path / f"f06k_{k_idx}_{suffix}.pdf")

    assert list(tmp_path.iterdir()) == []


def test_p3_1_evil_str_in_case_data_bone_quality_and_narrative_handled_safely(tmp_path: Path) -> None:
    # 1. EvilStr F06 in narrative_text -> replaced by SAFE_NARRATIVE_FALLBACK
    case_ok = _valid_case_data()
    for bad_narr in (EvilStr("Tóm tắt sạch", "Mật độ 850 HU"), EvilStr("Mật độ 850 HU", "Tóm tắt sạch"), EvilStr("", "850 HU")):
        secs = build_report_sections(case_ok, narrative_text=bad_narr)
        narr_sec = next(s for s in secs if s["id"] == "narrative")
        assert narr_sec["fallback_used"] is True
        assert narr_sec["notes"] == [SAFE_NARRATIVE_FALLBACK]
        assert type(narr_sec["notes"][0]) is str

    # 2. EvilStr PHI in narrative_text -> ReportPDFError
    with pytest.raises(ReportPDFError):
        build_report_sections(case_ok, narrative_text=EvilStr("Tóm tắt sạch", "Liên hệ 0912345678"))

    # 3. EvilStr F06 in case_data.bone_quality.note -> ReportPDFError (0 PDF files)
    case_bq = json.loads(json.dumps(case_ok))
    case_bq["bone_quality"]["note"] = EvilStr("Hình thái rõ", "850 HU Misch D2")
    with pytest.raises(ReportPDFError, match="F06"):
        generate_report_pdf(case_bq, tmp_path / "bq_evil.pdf")
    assert list(tmp_path.iterdir()) == []


def test_p3_1_benign_str_subclass_renders_pure_str_on_both_backends(tmp_path: Path) -> None:
    sections = [
        {
            "id": "s",
            "title": EvilStr("base", "1. Kiểm tra lớp con chuỗi hợp lệ"),
            "notes": [EvilStr("base", "Ghi chú nghiên cứu không chứa PHI.")],
            "items": [{"label": EvilStr("base", "Nhãn"), "value": EvilStr("base", "Giá trị hợp lệ")}],
            "tables": [],
            "charts": [
                {
                    "kind": "safety_margins",
                    "title": EvilStr("base", "Biên độ an toàn K10"),
                    "note": EvilStr("base", "Cận dưới bảo thủ"),
                    "unit": EvilStr("base", "mm"),
                    "bars": [{"label": EvilStr("base", "Ống thần kinh"), "value": 2.4, "threshold": 2.0}],
                }
            ],
        }
    ]
    out_m = render_sections_pdf(sections, EvilStr("base", "IVN-SAFE-SUB"), tmp_path / "benign_mpl.pdf")
    out_p = report_pdf._render_sections_pdf_pure_python(sections, EvilStr("base", "IVN-SAFE-SUB"), tmp_path / "benign_pure.pdf")
    for p in (out_m, out_p):
        assert p.is_file() and p.stat().st_size > 1000
        txt = " ".join(extract_pdf_text_lines(p.read_bytes()))
        assert "IVN-SAFE-SUB" in txt
        assert "base" not in txt


# =============================================================================
# 5. Wave 10 Official Parity CSV & Markdown consistency audit
# =============================================================================


def test_wave10_parity_csv_and_markdown_are_complete_honest_and_disk_verified() -> None:
    prev_csv = REPO_ROOT / "docs" / "audit" / "IMPLANTVN_PARITY_MATRIX_2026-12-15_FINAL.csv"
    wave10_csv = REPO_ROOT / "docs" / "audit" / "IMPLANTVN_PARITY_MATRIX_2026-12-16_WAVE10.csv"
    wave10_md = REPO_ROOT / "docs" / "audit" / "FEATURE_PARITY_UPDATE_2026-12-16_WAVE10.md"

    assert wave10_csv.is_file() and wave10_md.is_file()
    with prev_csv.open(encoding="utf-8", newline="") as f:
        old_rows = list(csv.DictReader(f))
    with wave10_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(old_rows) == len(rows) == 35
    by_id = {r["feature_id"]: r for r in rows}
    assert len(by_id) == 35

    # Exact distribution & strict L7 == 0
    dist = Counter(r["maturity_level"] for r in rows)
    assert dist == {"L4": 2, "L5": 6, "L6": 27}
    assert dist.get("L7", 0) == 0

    upgraded: dict[str, tuple[str, str]] = {}
    for before, row in zip(old_rows, rows):
        assert all(v and v != "—" for v in row.values()), row["feature_id"]
        for col in ("feature_id", "module", "feature_name", "old_level_10_12", "old_level_12_12", "old_level_14_12", "old_level_15_12"):
            assert row[col] == before[col]
        assert row["old_level_15_12_final"] == before["new_level_15_12_final"]
        assert row["new_level_16_12_wave10"] == row["maturity_level"]
        lvl = row["maturity_level"]
        assert row["wired_in_pipeline"].startswith("Có — ") == (lvl >= "L4")
        assert row["has_slicer_ui"].startswith("Có — ") == (lvl >= "L5")
        assert row["tested_on_real_data"].startswith("Có — ") == (lvl >= "L6")
        if lvl != row["old_level_15_12_final"]:
            upgraded[row["feature_id"]] = (row["old_level_15_12_final"], lvl)

    assert upgraded == {
        "BSP-M5-03": ("L5", "L6"),
        "BSP-M5-04": ("L5", "L6"),
        "BSP-M9-01": ("L5", "L6"),
        "BSP-M9-03": ("L5", "L6"),
    }

    # Verify EVERY cited file path and AST symbol exists on disk
    sym_re = re.compile(r"((?:ivn|slicer|scripts)/[\w./-]+\.py):([A-Za-z_][\w.]*)")
    sym_cache: dict[str, set[str]] = {}
    for row in rows:
        for field in ("ivn_files", "evidence_docs", "ivn_commits_and_tests"):
            for tok in re.split(r"[,;]\s*", row[field]):
                if field == "ivn_commits_and_tests" and re.fullmatch(r"[0-9a-f]{7,40}", tok):
                    continue
                assert (REPO_ROOT / tok).is_file(), f"Missing file in {row['feature_id']}.{field}: {tok}"
        for rel, sym in sym_re.findall(row["wired_in_pipeline"]):
            fpath = REPO_ROOT / rel
            assert fpath.is_file(), f"Missing wired file: {rel}"
            if rel not in sym_cache:
                tree = ast.parse(fpath.read_text(encoding="utf-8"))
                defined: set[str] = set()
                for n in tree.body:
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        defined.add(n.name)
                    elif isinstance(n, ast.ClassDef):
                        defined.add(n.name)
                        for m in n.body:
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                defined.add(f"{n.name}.{m.name}")
                sym_cache[rel] = defined
            assert sym in sym_cache[rel], f"Missing AST symbol {rel}:{sym} in {row['feature_id']}"

    # Verify Markdown report consistency, relative links, cumulative table, checklist & direction
    md_text = wave10_md.read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)#]+)\)", md_text):
        if link.startswith(("http://", "https://")):
            continue
        assert (wave10_md.parent / link).is_file(), f"Broken markdown link: {link}"

    for i in range(8):
        label = f"L{i}+" if i < 7 else "L7"
        (line,) = [ln for ln in md_text.splitlines() if ln.startswith(f"| {label} |")]
        cells = [c.strip().strip("*") for c in line.split("|")]
        n_w10 = sum(r["maturity_level"] >= f"L{i}" for r in rows)
        expected_cell = f"{n_w10}/35 ({100 * n_w10 / 35:.1f}%)".replace(".", ",")
        assert cells[6] == expected_cell, (label, cells[6], expected_cell)

    for marker in (
        "d123d19",
        "27/35 (77,1%)",
        "0/35 (0,0%)",
        "BSP-M5-03",
        "BSP-M5-04",
        "BSP-M9-01",
        "BSP-M9-03",
        "DIBIXOrtho",
        "BlueSkyPlan",
        "RTX 3060 / 4070",
        "setup_windows.ps1",
        "setup_windows_nnunet_gpu.ps1",
        "run_release_gate.py",
    ):
        assert marker in md_text, f"Missing expected marker in Wave 10 report: {marker}"
    # Verify 8 numbered checklist steps exist
    for step_num in range(1, 9):
        assert re.search(rf"^{step_num}\.\s+\*\*`\[", md_text, re.MULTILINE), f"Missing Windows checklist step {step_num}"


# =============================================================================
# 6. Real anonymized cases (`real_lower` & `real_upper`): EvilStr blocked + roundtrip
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_cases_evil_str_blocked_and_benign_pdf_succeeds(tmp_path: Path, case_key: str) -> None:
    bdir = _find_real_bundle_dir(case_key)
    if bdir is None:
        pytest.skip(f"Real demo bundle '{case_key}' not available in this workspace")

    bundle = attach_segmentation(load_real_bundle(bdir), load_segmentation(bdir))
    pose = estimated_view_pose(bundle).replaced(implant_kind="tapered")
    affine = np.asarray(bundle.volume_affine_lps, dtype=float)
    frame = np.eye(4, dtype=float)
    axis = np.asarray(pose.axis_lps, dtype=float)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - axis * float(np.dot(ref, axis))
    u /= np.linalg.norm(u)
    frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = u, np.cross(axis, u), axis, np.asarray(pose.platform_lps)

    cgp = implant_concentric_gv_profile(
        np.asarray(bundle.volume_data, dtype=np.float32), affine, frame, pose.length_mm, pose.diameter_mm, n_depths=11
    )
    gv_chart = build_gv_profile_chart(
        {"depths_mm": list(cgp.depths_mm), "axis_gv": list(cgp.axis_gv), "ring_mean_gv": list(cgp.mid_ring_gv)}
    )
    safety_chart = build_safety_margin_chart_from_items(
        [{"label": "Ống thần kinh", "value_mm": 2.3, "threshold_mm": 2.0, "threshold_op": ">="}]
    )

    # Inject EvilStr into real-bundle chart -> MUST fail closed on both backends (0 files)
    for bad_payload in ("nan", "850 HU", "0912345678"):
        bad_chart = dict(safety_chart)
        bad_chart["bars"] = [dict(safety_chart["bars"][0], label=EvilStr("Ống thần kinh", bad_payload))]
        secs_bad = [{"id": "real", "title": f"Ca mẫu {case_key}", "charts": [bad_chart, gv_chart]}]
        for suffix, renderer in (("mpl", render_sections_pdf), ("pure", report_pdf._render_sections_pdf_pure_python)):
            with pytest.raises(ReportPDFError):
                renderer(secs_bad, bundle.case_id, tmp_path / f"{case_key}_{bad_payload}_{suffix}.pdf")
    assert list(tmp_path.iterdir()) == []

    # Clean real-bundle charts with benign str subclass render cleanly on both backends
    ok_chart = dict(safety_chart)
    ok_chart["title"] = EvilStr("base", "Biên độ an toàn K10")
    secs_ok = [{"id": "real", "title": f"Ca mẫu {case_key}", "charts": [ok_chart, gv_chart]}]
    for suffix, renderer in (("mpl", render_sections_pdf), ("pure", report_pdf._render_sections_pdf_pure_python)):
        out = renderer(secs_ok, bundle.case_id, tmp_path / f"{case_key}_ok_{suffix}.pdf")
        assert out.is_file() and out.stat().st_size > 1000

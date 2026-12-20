"""S3-CAT-4-EXPORT-GATE-WIRING (DoD #8): Opus Cluster D P2-1, P3-1, and P3-4.

Verifies:
1. Unified single-file and multi-vendor ``CatalogRegistry`` lookup in ``real_unlock``
   (registry priority, active kit selection, clean fallback when no registry exists,
   fail-closed on empty/ambiguous/tampered/symlinked/SYNTHETIC registries).
2. ``main_shell.build_verified_drilling_sequence_for_session`` enforces
   ``real_catalog_guide_export_status()`` (``READY_FOR_L6`` + ``strict_provenance=True``),
   passes ``step_index`` + ``enforce_declared_order=True``, and binds verified
   ``document_revision`` & ``document_pdf_sha256`` into ``ProtocolKitSpec`` and
   ``ivn.report_data`` outputs.
3. ``real_plan._verify_real_catalog_match`` enforces the same unified registry +
   ``READY_FOR_L6`` + provenance + declared-order contract on detached sequences.
4. All fixtures are fictional disposable test brands (zero real vendor data, zero PHI).
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, Dict, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(SLICER_PKG), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import real_plan, real_unlock  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.ui import main_shell  # noqa: E402
from ivn import real_setup as setup  # noqa: E402
from ivn.report_data import build_drill_protocol_section, build_drill_protocol_table  # noqa: E402

_SHA_ALPHA = hashlib.sha256(b"alpha-vendor-ifu-rev-b").hexdigest()
_SHA_BETA = hashlib.sha256(b"beta-vendor-ifu-rev-c").hexdigest()


def _write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _make_provenance(
    *,
    document_code: str = "ALP-IFU-2026-01",
    revision: str = "Rev B",
    pdf_sha256: str = _SHA_ALPHA,
    human_verified: bool = True,
    verified_by: Optional[str] = "BAC-SI-TAI-MAY",
    verified_at: Optional[str] = None,
) -> Dict[str, Any]:
    if verified_at is None and human_verified:
        verified_at = (datetime.now(timezone.utc) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    prov: Dict[str, Any] = {
        "document_code": document_code,
        "revision": revision,
        "pdf_sha256": pdf_sha256,
        "publication_date": "2026-06-15",
        "pdf_page_refs": {"implants": 3, "sleeves": 7, "drill_protocol": 12},
        "human_verified": human_verified,
        "transcribed_by": "Nguyen Van Minh",
    }
    if verified_by is not None:
        prov["verified_by"] = verified_by
    if verified_at is not None:
        prov["verified_at"] = verified_at
    return prov


def _make_ready_bundle(
    *,
    manufacturer: str = "AlphaDentalTest",
    system: str = "AlphaGuided",
    source_note: str = "AlphaDentalTest IFU rev B verified at workstation",
    catalog_version: str = "2026.12-r1",
    implant_ref: str = "ALP-4010",
    sleeve_ref: str = "ALP-SLV-50",
    sleeve_component: str = "sleeve",
    kit_ref: str = "ALP-KIT-1",
    revision: str = "Rev B",
    pdf_sha256: str = _SHA_ALPHA,
    with_provenance: bool = True,
    human_verified: bool = True,
    verified_by: Optional[str] = "BAC-SI-TAI-MAY",
    flat_protocol: bool = False,
    with_step_index: bool = True,
    hp_source: Optional[str] = None,
) -> Dict[str, Any]:
    # Total nominal + tip = length(10.0) + offset(5.0) + height(4.0) + lip(0.8) + tip(0.7) = 20.5 mm.
    # Working length 22.0 mm -> collar_height_mm = 1.5 mm.
    steps = [
        {
            "drill_ref": f"{kit_ref}-DRL-20",
            "role": "pilot",
            "diameter_mm": 2.0,
            "working_length_mm": 22.0,
            "collar_height_mm": 1.5,
        },
        {
            "drill_ref": f"{kit_ref}-DRL-30",
            "role": "twist",
            "diameter_mm": 3.0,
            "working_length_mm": 22.0,
            "collar_height_mm": 1.5,
        },
        {
            "drill_ref": f"{kit_ref}-DRL-38",
            "role": "final",
            "diameter_mm": 3.8,
            "working_length_mm": 22.0,
            "collar_height_mm": 1.5,
        },
    ]
    if with_step_index:
        for idx, step in enumerate(steps, start=1):
            step["step_index"] = idx

    protocol_obj: Any = (
        steps
        if flat_protocol
        else [
            {
                "protocol_id": f"PROTO-{implant_ref}",
                "implant_ref": implant_ref,
                "sleeve_ref": sleeve_ref,
                "steps": steps,
            }
        ]
    )
    bundle: Dict[str, Any] = {
        "units": "mm",
        "catalog_version": catalog_version,
        "manufacturer": manufacturer,
        "system": system,
        "source_note": source_note,
        "not_real_clinical_products": False,
        "is_template": False,
        "items": [
            {
                "manufacturer": manufacturer,
                "system": system,
                "model": f"{system}Taper",
                "ref": implant_ref,
                "kind": "standard",
                "platform": f"{kit_ref}-RP",
                "diameter_mm": 4.0,
                "apex_diameter_mm": 3.2,
                "length_mm": 10.0,
            }
        ],
        "components": [
            {
                "component": sleeve_component,
                "ref": sleeve_ref,
                "inner_diameter_mm": 5.0,
                "outer_diameter_mm": 6.0,
                "min_wall_mm": 0.4,
                "height_mm": 4.0,
                "offset_mm": 5.0,
                "lip": {"diameter_mm": 6.8, "height_mm": 0.8},
            }
        ],
        "drill_kit": {
            "units": "mm",
            "catalog_version": catalog_version,
            "kit_ref": kit_ref,
            "compatible_implant_refs": [implant_ref],
            "drill_tip_length_mm": 0.7,
            "available_drill_lengths_mm": [20.5, 22.0, 26.0],
            "handpiece": {
                "ref": f"{kit_ref}-HP",
                "kit_ref": kit_ref,
                "short_mm": 12.0,
                "long_mm": 21.0,
                "source": hp_source if hp_source is not None else f"{manufacturer} IFU p.7",
            },
            "guidance_type": "c_stop",
            "drill_stop": {
                "inner_diameter_mm": 4.6,
                "outer_diameter_mm": 6.2,
                "min_wall_mm": 0.5,
                "opening_angle_deg": 150.0,
            },
            "drill_protocol": protocol_obj,
        },
    }
    if with_provenance:
        bundle["provenance"] = _make_provenance(
            document_code=f"{kit_ref}-IFU",
            revision=revision,
            pdf_sha256=pdf_sha256,
            human_verified=human_verified,
            verified_by=verified_by,
        )
    return bundle


def _fake_session(
    *,
    catalog_ref: Optional[str] = "ALP-4010",
    diameter_mm: float = 4.0,
    length_mm: float = 10.0,
    is_real: bool = True,
    with_pose: bool = True,
) -> Any:
    pose = (
        EditPose(
            (10.0, 20.0, 30.0),
            (0.0, 0.0, 1.0),
            diameter_mm,
            length_mm,
            catalog_ref=catalog_ref,
            graft_type="none",
        )
        if with_pose
        else None
    )
    return NS(
        is_real_case=lambda: is_real,
        current_real_pose=lambda: pose,
    )


def _symlink_or_skip(link: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on this filesystem: {exc}")


# ---------------------------------------------------------------------------
# 1. P3-4: Unified registry & single-file lookup in real_unlock
# ---------------------------------------------------------------------------

def test_real_unlock_unifies_default_registry_and_single_file_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(real_unlock.ENV_CATALOG_DIR, raising=False)
    monkeypatch.delenv(real_unlock.ENV_CATALOG_FILE, raising=False)

    fake_repo = tmp_path / "repo"
    single_path = fake_repo / "config" / "catalogs" / real_unlock.DEFAULT_CATALOG_NAME
    reg_path = fake_repo / "config" / "catalogs" / "local" / real_unlock.DEFAULT_REGISTRY_NAME

    single_cat = _make_ready_bundle(implant_ref="SINGLE-4010", kit_ref="KIT-SINGLE")
    _write_json(single_path, single_cat)

    # No registry -> falls back cleanly to real_catalog.local.json.
    resolved_p, kind, err = real_unlock.resolve_active_catalog_path(repo_root=fake_repo)
    assert err == "" and kind == "single_file" and resolved_p == single_path
    items, why = real_unlock.real_catalog_guide_export_status(repo_root=fake_repo)
    assert why == "" and [i.ref for i in items] == ["SINGLE-4010"]

    # Registry exists -> takes priority over single file and respects active_kit_ref.
    cat_a = _make_ready_bundle(
        manufacturer="AlphaMed", system="SysA", implant_ref="ALP-4010",
        kit_ref="KIT-ALPHA", revision="Rev 1", pdf_sha256=_SHA_ALPHA,
    )
    cat_b = _make_ready_bundle(
        manufacturer="BetaMed", system="SysB", implant_ref="BET-4010",
        kit_ref="KIT-BETA", revision="Rev 2", pdf_sha256=_SHA_BETA,
        human_verified=False, verified_by=None,
    )
    setup.register_catalog(cat_a, registry_file=reg_path, set_active=True)
    setup.register_catalog(cat_b, registry_file=reg_path, set_active=False)

    resolved_p, kind, err = real_unlock.resolve_active_catalog_path(repo_root=fake_repo)
    assert err == "" and kind == "registry" and resolved_p is not None and resolved_p.parent == reg_path.parent
    g_items, g_why = real_unlock.real_catalog_guide_export_status(repo_root=fake_repo)
    assert g_why == "" and [i.ref for i in g_items] == ["ALP-4010"]

    # Unverified secondary kit passes planning subset, FAILS guide export gate.
    p_beta, p_beta_why = real_unlock.real_catalog_status(repo_root=fake_repo, kit_ref="KIT-BETA")
    assert p_beta_why == "" and [i.ref for i in p_beta] == ["BET-4010"]
    g_beta, g_beta_why = real_unlock.real_catalog_guide_export_status(repo_root=fake_repo, kit_ref="KIT-BETA")
    assert g_beta == () and "PROVENANCE_NOT_HUMAN_VERIFIED" in g_beta_why

    # Unknown / invalid / sentinel kit_ref fails closed with zero fallback to single file.
    for bad_ref in ("KIT-UNKNOWN", "", "   ", "per_catalog", "all", "*", "SYNTHETIC-KIT", True):
        r_items, r_why = real_unlock.real_catalog_guide_export_status(
            repo_root=fake_repo,
            kit_ref=bad_ref,  # type: ignore[arg-type]
        )
        assert r_items == () and r_why != "", f"accepted {bad_ref!r}"


def test_real_unlock_registry_fail_closed_no_single_file_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg_dir = tmp_path / "reg_dir"
    reg_dir.mkdir()
    reg_path = reg_dir / setup.CATALOG_REGISTRY_FILENAME
    fallback_single = tmp_path / "real_catalog.local.json"
    _write_json(fallback_single, _make_ready_bundle(implant_ref="FALLBACK-4010", kit_ref="KIT-FALLBACK"))

    monkeypatch.setenv(real_unlock.ENV_CATALOG_DIR, str(reg_dir))
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(fallback_single))

    # 1. IVN_REAL_CATALOG_DIR set with NO registry file yet + IVN_REAL_CATALOG_FILE set -> single-file fallback.
    items, why = real_unlock.real_catalog_guide_export_status()
    assert why == "" and [i.ref for i in items] == ["FALLBACK-4010"]

    # 2. IVN_REAL_CATALOG_DIR set with NO registry file and NO IVN_REAL_CATALOG_FILE -> fails closed (no repo default fallback).
    monkeypatch.delenv(real_unlock.ENV_CATALOG_FILE, raising=False)
    items, why = real_unlock.real_catalog_guide_export_status()
    assert items == () and why != ""

    # 3. Empty registry file present -> fails closed; MUST NOT fall through to IVN_REAL_CATALOG_FILE.
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(fallback_single))
    _write_json(reg_path, {"schema_version": 1, "catalogs": []})
    items, why = real_unlock.real_catalog_status()
    assert items == () and why != ""
    g_items, g_why = real_unlock.real_catalog_guide_export_status()
    assert g_items == () and g_why != ""

    # 4. Two registered kits with active_kit_ref omitted -> fails closed; zero fallback.
    cat_a = _make_ready_bundle(manufacturer="AlphaMed", system="SysA", implant_ref="ALP-4010", kit_ref="KIT-A")
    cat_b = _make_ready_bundle(manufacturer="BetaMed", system="SysB", implant_ref="BET-4010", kit_ref="KIT-B", pdf_sha256=_SHA_BETA)
    ea = setup.register_catalog(cat_a, registry_file=reg_path, set_active=False)
    eb = setup.register_catalog(cat_b, registry_file=reg_path, set_active=False)
    _write_json(
        reg_path,
        {
            "schema_version": 1,
            "catalogs": [
                {"kit_ref": ea.kit_ref, "path": ea.path.name, "sha256": ea.sha256},
                {"kit_ref": eb.kit_ref, "path": eb.path.name, "sha256": eb.sha256},
            ],
        },
    )
    items, why = real_unlock.real_catalog_guide_export_status()
    assert items == () and "active_kit_ref" in why

    # 5. Tampered SHA-256 on registered catalog -> fails closed with zero raw path echo.
    _write_json(
        reg_path,
        {
            "schema_version": 1,
            "active_kit_ref": "KIT-A",
            "catalogs": [
                {"kit_ref": ea.kit_ref, "path": ea.path.name, "sha256": ea.sha256},
                {"kit_ref": eb.kit_ref, "path": eb.path.name, "sha256": eb.sha256},
            ],
        },
    )
    tampered = deepcopy(cat_b)
    tampered["source_note"] = "Tampered after registration"
    _write_json(eb.path, tampered)
    items, why = real_unlock.real_catalog_status()
    assert items == () and "SHA-256" in why
    assert str(eb.path) not in why
    assert str(tmp_path) not in why


def test_real_unlock_rejects_symlinked_registry_and_synthetic_single_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_dir = tmp_path / "real_reg"
    reg_file = real_dir / setup.CATALOG_REGISTRY_FILENAME
    setup.register_catalog(
        _make_ready_bundle(implant_ref="ALP-4010", kit_ref="KIT-A"),
        registry_file=reg_file,
        set_active=True,
    )
    sym_dir = tmp_path / "sym_reg"
    sym_dir.mkdir()
    _symlink_or_skip(sym_dir / setup.CATALOG_REGISTRY_FILENAME, reg_file)
    monkeypatch.setenv(real_unlock.ENV_CATALOG_DIR, str(sym_dir))
    monkeypatch.delenv(real_unlock.ENV_CATALOG_FILE, raising=False)

    items, why = real_unlock.real_catalog_guide_export_status()
    assert items == () and "symlink" in why.casefold()
    assert str(reg_file) not in why

    # Dangling symlink for registry fails closed too.
    dangling_dir = tmp_path / "dangling_reg"
    dangling_dir.mkdir()
    _symlink_or_skip(dangling_dir / setup.CATALOG_REGISTRY_FILENAME, tmp_path / "missing.json")
    monkeypatch.setenv(real_unlock.ENV_CATALOG_DIR, str(dangling_dir))
    items, why = real_unlock.real_catalog_status()
    assert items == () and "symlink" in why.casefold()

    # Single-file synthetic / template flags blocked with zero fallback.
    monkeypatch.delenv(real_unlock.ENV_CATALOG_DIR, raising=False)
    single = tmp_path / "real_catalog.local.json"
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(single))
    for mut in (
        lambda d: d.update({"not_real_clinical_products": True}),
        lambda d: d.update({"is_template": True}),
        lambda d: d.update({"catalog_kind": "SYNTHETIC_FIXTURE"}),
    ):
        bad = _make_ready_bundle()
        mut(bad)
        _write_json(single, bad)
        assert real_unlock.real_catalog_status()[0] == ()
        assert real_unlock.real_catalog_guide_export_status()[0] == ()


def test_real_unlock_rejects_synthetic_template_and_phi_registries_zero_echo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_email = "nguyen.van.secret@clinic.vn"
    secret_hu = "850 HU cortical bone"
    base = _make_ready_bundle(implant_ref="ALP-4010", kit_ref="KIT-A")

    cases = [
        ("synthetic_flag", lambda d: d.update({"not_real_clinical_products": True}), "SYNTHETIC"),
        ("is_template", lambda d: d.update({"is_template": True}), "TEMPLATE"),
        ("synthetic_note", lambda d: d.update({"source_note": "SYNTHETIC demo fixture"}), "SYNTHETIC"),
        ("placeholder_note", lambda d: d.update({"source_note": "UNVERIFIED_EXAMPLE draft"}), "placeholder"),
        ("phi_email", lambda d: d.update({"source_note": secret_email}), "PHI"),
        ("phi_f06_hu", lambda d: d.update({"source_note": secret_hu}), "PHI"),
    ]
    for label, mutate, expected_kw in cases:
        case_dir = tmp_path / label
        reg_dir = case_dir / "reg"
        reg_dir.mkdir(parents=True)
        cat_file = reg_dir / "kit_a.json"
        bad = deepcopy(base)
        mutate(bad)
        _write_json(cat_file, bad)
        sha = hashlib.sha256(cat_file.read_bytes()).hexdigest()
        reg_path = reg_dir / setup.CATALOG_REGISTRY_FILENAME
        _write_json(
            reg_path,
            {
                "schema_version": 1,
                "active_kit_ref": "KIT-A",
                "catalogs": [{"kit_ref": "KIT-A", "path": cat_file.name, "sha256": sha}],
            },
        )
        monkeypatch.setenv(real_unlock.ENV_CATALOG_DIR, str(reg_dir))
        monkeypatch.delenv(real_unlock.ENV_CATALOG_FILE, raising=False)

        p, kind, err = real_unlock.resolve_active_catalog_path()
        assert p is None and kind == "" and expected_kw.casefold() in err.casefold(), f"{label}: {err!r}"
        assert real_unlock.real_catalog_status() == ((), err)
        assert real_unlock.real_catalog_guide_export_status() == ((), err)
        for forbidden in (str(tmp_path), str(cat_file), secret_email, secret_hu, "UNVERIFIED_EXAMPLE"):
            assert forbidden not in err, f"{label} echoed {forbidden!r}: {err!r}"


def test_real_unlock_toctou_and_registry_sha_swap_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ivn import catalog as ivn_catalog

    reg_dir = tmp_path / "reg"
    reg_path = reg_dir / setup.CATALOG_REGISTRY_FILENAME
    monkeypatch.setenv(real_unlock.ENV_CATALOG_DIR, str(reg_dir))
    monkeypatch.delenv(real_unlock.ENV_CATALOG_FILE, raising=False)

    cat_a = _make_ready_bundle(implant_ref="ALP-4010", kit_ref="KIT-ALPHA", revision="Rev 1", pdf_sha256=_SHA_ALPHA)
    entry = setup.register_catalog(cat_a, registry_file=reg_path, set_active=True)

    # 1. File swapped immediately after _resolve_active_catalog_entry SHA-256 verification.
    orig_resolve = real_unlock._resolve_active_catalog_entry
    tampered = deepcopy(cat_a)
    tampered["source_note"] = "Swapped right after registry SHA check"

    def _swap_after_resolve(*args: Any, **kwargs: Any) -> Any:
        res = orig_resolve(*args, **kwargs)
        _write_json(entry.path, tampered)
        return res

    monkeypatch.setattr(real_unlock, "_resolve_active_catalog_entry", _swap_after_resolve)
    items, why = real_unlock.real_catalog_guide_export_status()
    assert items == () and "SHA-256" in why
    assert str(entry.path) not in why

    # Restore file and test mid-validation TOCTOU mutation.
    monkeypatch.setattr(real_unlock, "_resolve_active_catalog_entry", orig_resolve)
    _write_json(entry.path, cat_a)
    expected_sha = hashlib.sha256(entry.path.read_bytes()).hexdigest()
    _write_json(
        reg_path,
        {
            "schema_version": 1,
            "active_kit_ref": "KIT-ALPHA",
            "catalogs": [{"kit_ref": "KIT-ALPHA", "path": entry.path.name, "sha256": expected_sha}],
        },
    )
    orig_validate = ivn_catalog.validate_commercial_catalog_bundle

    def _mutate_during_validate(path: Path, *args: Any, **kwargs: Any) -> Any:
        rep = orig_validate(path, *args, **kwargs)
        _write_json(path, tampered)
        return rep

    monkeypatch.setattr(ivn_catalog, "validate_commercial_catalog_bundle", _mutate_during_validate)
    items, why = real_unlock.real_catalog_guide_export_status()
    assert items == () and why != ""
    assert str(entry.path) not in why

    # Restore and verify main_shell also catches TOCTOU between validate and load_catalog_metadata.
    _write_json(entry.path, cat_a)
    expected_sha = hashlib.sha256(entry.path.read_bytes()).hexdigest()
    _write_json(
        reg_path,
        {
            "schema_version": 1,
            "active_kit_ref": "KIT-ALPHA",
            "catalogs": [{"kit_ref": "KIT-ALPHA", "path": entry.path.name, "sha256": expected_sha}],
        },
    )
    session = _fake_session(catalog_ref="ALP-4010")
    orig_load_meta = ivn_catalog.load_catalog_metadata
    armed = {"mutate": False}

    def _mutate_during_main_shell_meta(path: Path) -> Any:
        meta = orig_load_meta(path)
        if armed["mutate"]:
            armed["mutate"] = False
            _write_json(path, tampered)
        return meta

    monkeypatch.setattr(ivn_catalog, "validate_commercial_catalog_bundle", orig_validate)
    monkeypatch.setattr(ivn_catalog, "load_catalog_metadata", _mutate_during_main_shell_meta)
    # Arm only after real_catalog_guide_export_status passes so we exercise main_shell's own bracket.
    orig_export_status = real_unlock.real_catalog_guide_export_status

    def _arm_after_gate(*args: Any, **kwargs: Any) -> Any:
        res = orig_export_status(*args, **kwargs)
        armed["mutate"] = True
        return res

    monkeypatch.setattr(real_unlock, "real_catalog_guide_export_status", _arm_after_gate)
    assert main_shell.build_verified_drilling_sequence_for_session(session) is None

    # Restore and verify real_plan._verify_real_catalog_match catches mid-check TOCTOU.
    monkeypatch.setattr(real_unlock, "real_catalog_guide_export_status", orig_export_status)
    monkeypatch.setattr(ivn_catalog, "load_catalog_metadata", orig_load_meta)
    _write_json(entry.path, cat_a)
    expected_sha = hashlib.sha256(entry.path.read_bytes()).hexdigest()
    _write_json(
        reg_path,
        {
            "schema_version": 1,
            "active_kit_ref": "KIT-ALPHA",
            "catalogs": [{"kit_ref": "KIT-ALPHA", "path": entry.path.name, "sha256": expected_sha}],
        },
    )
    valid_seq = main_shell.build_verified_drilling_sequence_for_session(session)
    assert valid_seq is not None

    def _mutate_during_plan_validate(path: Path, *args: Any, **kwargs: Any) -> Any:
        rep = orig_validate(path, *args, **kwargs)
        _write_json(path, tampered)
        return rep

    monkeypatch.setattr(ivn_catalog, "validate_commercial_catalog_bundle", _mutate_during_plan_validate)
    err = real_plan._verify_real_catalog_match(session.current_real_pose(), valid_seq)
    assert err is not None and err.strip() != ""


# ---------------------------------------------------------------------------
# 2. P2-1 + P3-1 + P3-4: Export gate, step_index, enforce_declared_order, provenance binding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sleeve_component,flat_protocol",
    [
        ("sleeve", False),
        ("drill_sleeve", False),
        ("sleeve", True),
    ],
)
def test_build_verified_drilling_sequence_ready_for_l6_binds_order_and_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sleeve_component: str,
    flat_protocol: bool,
) -> None:
    cat_path = tmp_path / "real_catalog.local.json"
    monkeypatch.delenv(real_unlock.ENV_CATALOG_DIR, raising=False)
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(cat_path))
    _write_json(
        cat_path,
        _make_ready_bundle(
            sleeve_component=sleeve_component,
            flat_protocol=flat_protocol,
            revision="Rev B",
            pdf_sha256=_SHA_ALPHA,
        ),
    )

    session = _fake_session(catalog_ref="ALP-4010")
    seq = main_shell.build_verified_drilling_sequence_for_session(session)
    assert seq is not None
    assert seq.kit.enforce_declared_order is True
    assert [d.step_index for d in seq.kit.drills] == [1, 2, 3]
    assert [s.step_index for s in seq.steps] == [1, 2, 3]
    assert seq.kit.document_revision == "Rev B"
    assert seq.kit.document_pdf_sha256 == _SHA_ALPHA

    table = build_drill_protocol_table(seq)
    assert table["document_revision"] == "Rev B"
    assert table["document_pdf_sha256"] == _SHA_ALPHA

    section = build_drill_protocol_section(seq, site_fdi=46)
    assert any(
        item["label"] == "Tài liệu hãng (phiên bản / SHA-256 PDF)"
        and "Rev B" in item["value"]
        and _SHA_ALPHA in item["value"]
        for item in section["items"]
    )
    assert real_plan._verify_real_catalog_match(session.current_real_pose(), seq) is None


def test_build_verified_drilling_sequence_multi_vendor_registry_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg_dir = tmp_path / "registry"
    reg_path = reg_dir / setup.CATALOG_REGISTRY_FILENAME
    monkeypatch.setenv(real_unlock.ENV_CATALOG_DIR, str(reg_dir))
    monkeypatch.delenv(real_unlock.ENV_CATALOG_FILE, raising=False)

    cat_a = _make_ready_bundle(
        manufacturer="AlphaMed", system="SysA", implant_ref="ALP-4010",
        kit_ref="KIT-ALPHA", revision="Rev 1.4", pdf_sha256=_SHA_ALPHA,
    )
    cat_b = _make_ready_bundle(
        manufacturer="BetaDental", system="SysB", implant_ref="BET-4010",
        kit_ref="KIT-BETA", revision="Rev 3.2", pdf_sha256=_SHA_BETA,
    )
    setup.register_catalog(cat_a, registry_file=reg_path, set_active=True)
    setup.register_catalog(cat_b, registry_file=reg_path, set_active=False)

    # Default resolves active KIT-ALPHA.
    sess_a = _fake_session(catalog_ref="ALP-4010")
    seq_a = main_shell.build_verified_drilling_sequence_for_session(sess_a)
    assert seq_a is not None
    assert seq_a.kit.kit_ref == "KIT-ALPHA"
    assert seq_a.kit.document_revision == "Rev 1.4"
    assert seq_a.kit.document_pdf_sha256 == _SHA_ALPHA
    assert real_plan._verify_real_catalog_match(sess_a.current_real_pose(), seq_a) is None

    # Explicit selected_kit_ref="KIT-BETA" resolves KIT-BETA and binds its provenance.
    sess_b = _fake_session(catalog_ref="BET-4010")
    assert main_shell.build_verified_drilling_sequence_for_session(sess_b) is None
    seq_b = main_shell.build_verified_drilling_sequence_for_session(sess_b, selected_kit_ref="KIT-BETA")
    assert seq_b is not None
    assert seq_b.kit.kit_ref == "KIT-BETA"
    assert seq_b.kit.document_revision == "Rev 3.2"
    assert seq_b.kit.document_pdf_sha256 == _SHA_BETA
    assert real_plan._verify_real_catalog_match(sess_b.current_real_pose(), seq_b) is None

    # Cross-kit mismatch or unknown kit_ref fails closed.
    assert main_shell.build_verified_drilling_sequence_for_session(sess_a, selected_kit_ref="KIT-BETA") is None
    assert main_shell.build_verified_drilling_sequence_for_session(sess_a, selected_kit_ref="KIT-NONE") is None
    assert main_shell.build_verified_drilling_sequence_for_session(sess_a, selected_kit_ref=" KIT-ALPHA ") is None

    # Unverified secondary kit in registry is blocked even when explicitly selected.
    cat_u = _make_ready_bundle(
        manufacturer="GammaMed", system="SysG", implant_ref="GAM-4010",
        kit_ref="KIT-GAMMA", revision="Rev 0.9", pdf_sha256=hashlib.sha256(b"gamma").hexdigest(),
        human_verified=False, verified_by=None,
    )
    setup.register_catalog(cat_u, registry_file=reg_path, set_active=False)
    sess_g = _fake_session(catalog_ref="GAM-4010")
    assert main_shell.build_verified_drilling_sequence_for_session(sess_g, selected_kit_ref="KIT-GAMMA") is None
    # Active verified KIT-ALPHA remains usable.
    assert main_shell.build_verified_drilling_sequence_for_session(sess_a) is not None

    # Multi-kit registry with active_kit_ref omitted:
    # default (selected_kit_ref=None) fails closed, explicit selected_kit_ref="KIT-BETA" succeeds.
    entries_ab = []
    for kref, cat_obj in (("KIT-ALPHA", cat_a), ("KIT-BETA", cat_b)):
        p_file = reg_dir / f"{kref.lower()}.json"
        _write_json(p_file, cat_obj)
        entries_ab.append(
            {"kit_ref": kref, "path": p_file.name, "sha256": hashlib.sha256(p_file.read_bytes()).hexdigest()}
        )
    _write_json(reg_path, {"schema_version": 1, "catalogs": entries_ab})
    assert main_shell.build_verified_drilling_sequence_for_session(sess_b) is None
    seq_b_no_active = main_shell.build_verified_drilling_sequence_for_session(sess_b, selected_kit_ref="KIT-BETA")
    assert seq_b_no_active is not None
    assert seq_b_no_active.kit.kit_ref == "KIT-BETA"
    assert seq_b_no_active.kit.document_revision == "Rev 3.2"
    assert seq_b_no_active.kit.document_pdf_sha256 == _SHA_BETA
    assert real_plan._verify_real_catalog_match(sess_b.current_real_pose(), seq_b_no_active) is None
    assert real_plan._verify_real_catalog_match(sess_a.current_real_pose(), seq_b_no_active) is not None


def test_build_verified_drilling_sequence_blocks_non_l6_unverified_reordered_and_bad_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cat_path = tmp_path / "real_catalog.local.json"
    monkeypatch.delenv(real_unlock.ENV_CATALOG_DIR, raising=False)
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(cat_path))
    base = _make_ready_bundle()
    session = _fake_session(catalog_ref="ALP-4010")

    def _swap_diameters(d: Dict[str, Any]) -> None:
        steps = d["drill_kit"]["drill_protocol"][0]["steps"]
        steps[0]["diameter_mm"], steps[1]["diameter_mm"] = steps[1]["diameter_mm"], steps[0]["diameter_mm"]

    def _swap_diameters_no_step_index(d: Dict[str, Any]) -> None:
        steps = d["drill_kit"]["drill_protocol"][0]["steps"]
        for s in steps:
            s.pop("step_index", None)
        steps[0]["diameter_mm"], steps[1]["diameter_mm"] = steps[1]["diameter_mm"], steps[0]["diameter_mm"]

    def _partial_step_index(d: Dict[str, Any]) -> None:
        d["drill_kit"]["drill_protocol"][0]["steps"][1].pop("step_index", None)

    def _bad_step_index_order(d: Dict[str, Any]) -> None:
        steps = d["drill_kit"]["drill_protocol"][0]["steps"]
        steps[0]["step_index"], steps[1]["step_index"] = 2, 1

    def _drop_drill_stop(d: Dict[str, Any]) -> None:
        d["drill_kit"].pop("drill_stop", None)

    def _short_protocol(d: Dict[str, Any]) -> None:
        d["drill_kit"]["drill_protocol"][0]["steps"] = d["drill_kit"]["drill_protocol"][0]["steps"][:2]

    def _partial_depth_role(d: Dict[str, Any]) -> None:
        d["drill_kit"]["drill_protocol"][0]["steps"][2]["role"] = "countersink"

    def _exact_flush_shoulder(d: Dict[str, Any]) -> None:
        step = d["drill_kit"]["drill_protocol"][0]["steps"][0]
        step["working_length_mm"] = 20.5
        step["collar_height_mm"] = 0.0

    def _legacy_drill_kits_only(d: Dict[str, Any]) -> None:
        d.pop("drill_kit", None)
        d["drill_kits"] = [
            {
                "kit_ref": "ALP-KIT-1",
                "implant_ref": "ALP-4010",
                "sleeve_ref": "ALP-SLV-50",
                "source": "AlphaDentalTest IFU rev B verified at workstation",
                "catalog_version": "2026.12-r1",
                "drill_tip_length_mm": 0.7,
                "available_drill_lengths_mm": [20.5, 22.0, 26.0],
                "handpiece": base["drill_kit"]["handpiece"],
                "guidance_type": "c_stop",
                "drill_stop": base["drill_kit"]["drill_stop"],
                "drills": [
                    {
                        "ref": s["drill_ref"],
                        "role": s["role"],
                        "diameter_mm": s["diameter_mm"],
                        "working_length_mm": s["working_length_mm"],
                    }
                    for s in base["drill_kit"]["drill_protocol"][0]["steps"]
                ],
            }
        ]

    negative_cases = [
        ("missing_provenance", lambda d: d.pop("provenance", None)),
        ("human_verified_false", lambda d: d["provenance"].update({"human_verified": False, "verified_by": None, "verified_at": None})),
        ("ai_verified_by", lambda d: d["provenance"].update({"verified_by": "claude"})),
        ("synthetic_reviewer", lambda d: d["provenance"].update({"verified_by": "SYNTHETIC-REVIEWER-1"})),
        ("missing_revision", lambda d: d["provenance"].update({"revision": "   "})),
        ("uppercase_pdf_sha256", lambda d: d["provenance"].update({"pdf_sha256": _SHA_ALPHA.upper()})),
        ("short_pdf_sha256", lambda d: d["provenance"].update({"pdf_sha256": "deadbeef"})),
        ("implant_only_no_kit", lambda d: d.pop("drill_kit", None)),
        ("legacy_drill_kits_only", _legacy_drill_kits_only),
        ("missing_drill_stop", _drop_drill_stop),
        ("short_protocol_2_steps", _short_protocol),
        ("partial_depth_countersink", _partial_depth_role),
        ("exact_flush_shoulder", _exact_flush_shoulder),
        ("reordered_diameters_with_step_index", _swap_diameters),
        ("reordered_diameters_no_step_index", _swap_diameters_no_step_index),
        ("partial_step_index", _partial_step_index),
        ("reordered_step_index", _bad_step_index_order),
        ("not_real_clinical_products", lambda d: d.update({"not_real_clinical_products": True})),
        ("is_template", lambda d: d.update({"is_template": True})),
        ("placeholder_source", lambda d: d.update({"source_note": "UNVERIFIED_EXAMPLE draft"})),
        ("simulated_source", lambda d: d.update({"source_note": "simulated V2-03"})),
        ("simulated_handpiece", lambda d: d["drill_kit"]["handpiece"].update({"source": "simulated V2-03"})),
        ("phi_in_source_note", lambda d: d.update({"source_note": "patient.secret@clinic.vn"})),
    ]
    for label, mutate in negative_cases:
        bad = deepcopy(base)
        mutate(bad)
        _write_json(cat_path, bad)
        got = main_shell.build_verified_drilling_sequence_for_session(session)
        assert got is None, f"Case {label!r} bypassed export gate!"

    # Restore valid catalog and check detached-sequence tampering & session guards.
    _write_json(cat_path, base)
    assert main_shell.build_verified_drilling_sequence_for_session(None) is None
    assert main_shell.build_verified_drilling_sequence_for_session(_fake_session(is_real=False)) is None
    assert main_shell.build_verified_drilling_sequence_for_session(_fake_session(with_pose=False)) is None
    assert main_shell.build_verified_drilling_sequence_for_session(_fake_session(catalog_ref="")) is None

    valid_seq = main_shell.build_verified_drilling_sequence_for_session(session)
    assert valid_seq is not None
    pose = session.current_real_pose()

    # Stripping/tampering provenance or enforce_declared_order MUST fail _verify_real_catalog_match.
    tampered_kits = [
        replace(valid_seq.kit, document_revision=None, document_pdf_sha256=None),
        replace(valid_seq.kit, document_revision="Rev Z"),
        replace(valid_seq.kit, document_pdf_sha256=_SHA_BETA),
        replace(valid_seq.kit, enforce_declared_order=False),
    ]
    for t_kit in tampered_kits:
        t_seq = replace(valid_seq, kit=t_kit)
        err = real_plan._verify_real_catalog_match(pose, t_seq)
        assert err is not None and err.strip() != ""

    # Downgrading catalog on disk to human_verified=False invalidates even a previously built sequence.
    downgraded = deepcopy(base)
    downgraded["provenance"]["human_verified"] = False
    downgraded["provenance"]["verified_by"] = None
    downgraded["provenance"]["verified_at"] = None
    _write_json(cat_path, downgraded)
    assert real_plan._verify_real_catalog_match(pose, valid_seq) is not None


def test_verify_real_catalog_match_blocks_hybrid_downgrade_bool_step_index_and_canonical_mismatches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cat_path = tmp_path / "real_catalog.local.json"
    monkeypatch.delenv(real_unlock.ENV_CATALOG_DIR, raising=False)
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(cat_path))
    base = _make_ready_bundle()
    _write_json(cat_path, base)

    session = _fake_session(catalog_ref="ALP-4010")
    pose = session.current_real_pose()
    valid_seq = main_shell.build_verified_drilling_sequence_for_session(session)
    assert valid_seq is not None

    legacy_kits = [
        {
            "kit_ref": "ALP-KIT-1",
            "implant_ref": "ALP-4010",
            "sleeve_ref": "ALP-SLV-50",
            "source": "AlphaDentalTest IFU rev B verified at workstation",
            "catalog_version": "2026.12-r1",
            "drill_tip_length_mm": 0.7,
            "available_drill_lengths_mm": [20.5, 22.0, 26.0],
            "handpiece": base["drill_kit"]["handpiece"],
            "guidance_type": "c_stop",
            "drill_stop": base["drill_kit"]["drill_stop"],
            "drills": [
                {
                    "ref": s["drill_ref"],
                    "role": s["role"],
                    "diameter_mm": s["diameter_mm"],
                    "working_length_mm": s["working_length_mm"],
                }
                for s in base["drill_kit"]["drill_protocol"][0]["steps"]
            ],
        }
    ]

    # 1. Hybrid schema downgrade: drill_kit (with or without drill_protocol) + legacy drill_kits MUST fail.
    hybrid_no_proto = deepcopy(base)
    hybrid_no_proto["drill_kit"].pop("drill_protocol", None)
    hybrid_no_proto["drill_kits"] = deepcopy(legacy_kits)
    hybrid_no_proto.pop("provenance", None)
    _write_json(cat_path, hybrid_no_proto)
    assert real_plan._verify_real_catalog_match(pose, valid_seq) is not None

    hybrid_both = deepcopy(base)
    hybrid_both["drill_kits"] = deepcopy(legacy_kits)
    _write_json(cat_path, hybrid_both)
    assert real_plan._verify_real_catalog_match(pose, valid_seq) is not None

    # 2. Legacy drill_kits carrying unverified provenance MUST fail closed.
    legacy_unverified_prov = deepcopy(base)
    legacy_unverified_prov.pop("drill_kit", None)
    legacy_unverified_prov["drill_kits"] = deepcopy(legacy_kits)
    legacy_unverified_prov["provenance"]["human_verified"] = False
    legacy_unverified_prov["provenance"]["verified_by"] = None
    legacy_unverified_prov["provenance"]["verified_at"] = None
    _write_json(cat_path, legacy_unverified_prov)
    assert real_plan._verify_real_catalog_match(pose, valid_seq) is not None

    # 3. Pure legacy drill_kits MUST reject detached sequence claiming provenance binding.
    pure_legacy = deepcopy(base)
    pure_legacy.pop("drill_kit", None)
    pure_legacy.pop("provenance", None)
    pure_legacy["drill_kits"] = deepcopy(legacy_kits)
    _write_json(cat_path, pure_legacy)
    assert real_plan._verify_real_catalog_match(pose, valid_seq) is not None

    # Restore valid canonical catalog for detached sequence tampering checks.
    _write_json(cat_path, base)
    assert real_plan._verify_real_catalog_match(pose, valid_seq) is None

    # 4. bool step_index=True pretending to be int 1 MUST fail closed.
    bool_drills = (replace(valid_seq.kit.drills[0], step_index=True),) + valid_seq.kit.drills[1:]  # type: ignore[arg-type]
    bool_step_seq = replace(valid_seq, kit=replace(valid_seq.kit, drills=bool_drills))
    assert real_plan._verify_real_catalog_match(pose, bool_step_seq) is not None

    bool_steps = (replace(valid_seq.steps[0], step_index=True),) + valid_seq.steps[1:]  # type: ignore[arg-type]
    assert real_plan._verify_real_catalog_match(pose, replace(valid_seq, steps=bool_steps)) is not None

    # 5. str subclass spoofing __eq__ on document_revision / document_pdf_sha256 MUST fail closed.
    class _EvilStr(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __hash__(self) -> int:
            return super().__hash__()

    assert real_plan._verify_real_catalog_match(
        pose, replace(valid_seq, kit=replace(valid_seq.kit, document_revision=_EvilStr("WRONG")))
    ) is not None
    assert real_plan._verify_real_catalog_match(
        pose, replace(valid_seq, kit=replace(valid_seq.kit, document_pdf_sha256=_EvilStr("0" * 64)))
    ) is not None

    # 6. Canonical diameter / length / handpiece / drill_stop / sleeve / kit_ref mismatches MUST fail closed.
    bad_drills_diam = (replace(valid_seq.kit.drills[0], diameter_mm=2.1),) + valid_seq.kit.drills[1:]
    bad_drills_len = (replace(valid_seq.kit.drills[0], working_length_mm=26.0),) + valid_seq.kit.drills[1:]
    tampered_seqs = [
        replace(
            valid_seq,
            kit=replace(
                valid_seq.kit,
                kit_ref="OTHER-KIT",
                handpiece=replace(valid_seq.kit.handpiece, kit_ref="OTHER-KIT"),
            ),
        ),
        replace(valid_seq, kit=replace(valid_seq.kit, available_drill_lengths_mm=(20.5, 22.0, 28.0))),
        replace(valid_seq, kit=replace(valid_seq.kit, handpiece=replace(valid_seq.kit.handpiece, long_mm=22.0))),
        replace(valid_seq, kit=replace(valid_seq.kit, drill_stop=replace(valid_seq.kit.drill_stop, outer_diameter_mm=6.4))),
        replace(valid_seq, sleeve=replace(valid_seq.sleeve, offset_mm=5.5)),
        replace(valid_seq, sleeve=replace(valid_seq.sleeve, lip=None)),
        replace(valid_seq, kit=replace(valid_seq.kit, drills=bad_drills_diam)),
        replace(valid_seq, kit=replace(valid_seq.kit, drills=bad_drills_len)),
    ]
    for idx, t_seq in enumerate(tampered_seqs):
        assert real_plan._verify_real_catalog_match(pose, t_seq) is not None, f"tamper {idx} bypassed!"
    # Pose diameter / length mismatch MUST fail closed.
    assert real_plan._verify_real_catalog_match(pose.replaced(diameter_mm=4.5), valid_seq) is not None
    assert real_plan._verify_real_catalog_match(pose.replaced(length_mm=12.0), valid_seq) is not None


# ---------------------------------------------------------------------------
# 3. Static hygiene: Python 3.9 AST & zero bare except / silent except: pass
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rel_path",
    [
        "slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py",
        "slicer/ImplantVN/ImplantVNLib/logic/real_plan.py",
        "slicer/ImplantVN/ImplantVNLib/ui/main_shell.py",
        "tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py",
        "tests/test_s3_cat_4_export_gate_wiring.py",
    ],
)
def test_s3_cat_4_sources_py39_ast_and_no_bare_except_pass(rel_path: str) -> None:
    src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path, feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"Bare except in {rel_path}:{node.lineno}"
            is_pass_only = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_pass_only, f"Silent except: pass in {rel_path}:{node.lineno}"

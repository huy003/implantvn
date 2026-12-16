"""WP V2-78 tests: closing remaining Sonnet 5.5 P2 items cleanly.

1. AUDIT-V274R P2-1 (`ivn/report_pdf.py`): `_is_bool_like` detects both Python `bool`
   and NumPy 1.x/2.x `np.bool_` (`np.True_`/`np.False_`), blocking `label=np.True_`
   and all chart bool fields on both `matplotlib` and pure-Python backends (0 PDF files).
2. AUDIT-V274R P2-2 (`ivn/report_pdf.py`): renderer enforces strict display-text gate
   on bar `label`, series `name`, and chart text metadata (blocking `"nan"`, `"inf"`,
   `"-inf"`, `"infinity"`, `"True"`, `"False"`, fullwidth variants, and non-str wrappers)
   while preserving `None -> UNKNOWN`, 0 FP on `sha256[:16]`, and valid Vietnamese labels.
3. AUDIT-V277 P2-B (`session_state.py` & `implant_edit.py` compatibility): `.ivnsess.json`
   save/load and `CADCommandStack` preserve `implant_kind` (`"tapered"`, `"cylindrical"`,
   `"standard"`, `"custom"`, ...), stay 100% backward-compatible with legacy 6-field files
   (defaulting to explicit `"custom"`), fail closed on corrupt `implant_kind`, enforce
   `LOCAL_CLINIC_CBCT` catalog integrity, and preserve `EditPose.same_as` legacy contracts.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path, PurePosixPath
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
from ivn import report_pdf  # noqa: E402
from ivn.bone_quality import implant_concentric_gv_profile, reject_quantitative_density  # noqa: E402
from ivn.report_data import (  # noqa: E402
    build_gv_profile_chart,
    build_safety_margin_chart_from_items,
)
from ivn.report_pdf import (  # noqa: E402
    ReportPDFError,
    extract_pdf_text_lines,
    format_value,
    render_sections_pdf,
)

import ImplantVNLib  # noqa: E402
from ImplantVNLib.logic import chairside_export, real_unlock  # noqa: E402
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
    load_session_bundle,
    save_session,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError  # noqa: E402
from ImplantVNLib.ui.guide_window_panel import GuideWindowPanel  # noqa: E402

ACTOR = "SYNTHETIC-REVIEWER-V278"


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


def _rehash_session(path: Path, raw: dict[str, Any]) -> None:
    payload = dict(raw)
    payload.pop("content_sha256", None)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["content_sha256"] = hashlib.sha256(encoded).hexdigest()
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class _CustomStr:
    def __init__(self, text: str) -> None:
        self._text = text

    def __str__(self) -> str:
        return self._text


# =============================================================================
# 1. Import hygiene
# =============================================================================


def test_worktree_imports_point_inside_repo_root() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(REPO_ROOT)


# =============================================================================
# 2. AUDIT-V274R P2-1: NumPy 1.x / 2.x `_is_bool_like` & zero-file rejection
# =============================================================================


def test_p2_1_is_bool_like_handles_python_numpy1_and_numpy2_bools() -> None:
    fake_np2_bool = type("bool", (), {"__module__": "numpy"})()
    fake_np2_core_bool = type("bool", (), {"__module__": "numpy._core.numerictypes"})()
    fake_np1_bool = type("bool_", (), {"__module__": "numpy"})()
    unrelated_bool = type("bool", (), {"__module__": "custom_app"})()

    for val in (True, False, np.True_, np.False_, np.bool_(True), np.bool_(False),
                fake_np2_bool, fake_np2_core_bool, fake_np1_bool):
        assert report_pdf._is_bool_like(val) is True, f"Expected bool-like: {val!r}"

    for val in (0, 1, 0.0, 1.0, np.int64(1), np.float32(1.0), "True", "False", None, unrelated_bool):
        assert report_pdf._is_bool_like(val) is False, f"Expected non-bool-like: {val!r}"

    assert format_value(np.True_) == "Có"
    assert format_value(np.False_) == "Không"


@pytest.mark.parametrize("np_flag", [np.True_, np.False_, np.bool_(True), np.bool_(False)])
def test_p2_1_numpy_bool_in_chart_labels_and_fields_blocked_both_backends(
    tmp_path: Path, np_flag: Any
) -> None:
    """Reproduces AUDIT-V274R P2-1 (`label=np.True_`) and verifies 0 files on both backends."""
    payloads = [
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "bars": [{"label": np_flag, "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": np_flag, "bars": [{"label": "Ống thần kinh", "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "note": np_flag, "bars": [{"label": "Ống thần kinh", "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "unit": np_flag, "bars": [{"label": "Ống thần kinh", "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "bars": [{"label": "Ống thần kinh", "value": 2.0, "display_value": np_flag}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "bars": [{"label": "Ống thần kinh", "value": 2.0, "threshold_label": np_flag}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "depth_profile", "title": "GV", "series": [{"name": np_flag, "points": [{"depth_mm": 0.0, "value": 400.0}]}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "depth_profile", "title": "GV", "x_label": np_flag, "series": [{"name": "Trục", "points": [{"depth_mm": 0.0, "value": 400.0}]}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "depth_profile", "title": "GV", "y_label": np_flag, "series": [{"name": "Trục", "points": [{"depth_mm": 0.0, "value": 400.0}]}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "depth_profile", "title": "GV", "series": [{"name": "Trục", "points": [{"depth_mm": np_flag, "value": 400.0}]}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "depth_profile", "title": "GV", "series": [{"name": "Trục", "points": [{"depth_mm": 0.0, "value": np_flag}]}]}]}],
    ]
    for idx, sections in enumerate(payloads):
        for suffix, renderer in (
            ("mpl", render_sections_pdf),
            ("pure", report_pdf._render_sections_pdf_pure_python),
        ):
            with pytest.raises(ReportPDFError):
                renderer(sections, "IVN-NPBOOL", tmp_path / f"npbool_{idx}_{suffix}.pdf")
    assert list(tmp_path.iterdir()) == []


# =============================================================================
# 3. AUDIT-V274R P2-2: Renderer blocks forbidden display literals in label/name
# =============================================================================


@pytest.mark.parametrize(
    "bad_text",
    [
        "nan",
        "NaN",
        "-nan",
        "inf",
        "-inf",
        "+inf",
        "infinity",
        "-Infinity",
        "True",
        "False",
        " true ",
        "Khoảng cách nan",
        "Giá trị -inf mm",
        "\uff4e\uff41\uff4e",  # fullwidth "nan"
        "\uff34\uff52\uff55\uff45",  # fullwidth "True"
        b"nan",
        PurePosixPath("inf"),
        _CustomStr("False"),
    ],
)
def test_p2_2_renderer_blocks_forbidden_literals_in_bar_label_series_name_and_chart_meta(
    tmp_path: Path, bad_text: Any
) -> None:
    """Reproduces AUDIT-V274R P2-2 across bar label, series name, and chart metadata on both backends."""
    shapes = [
        [{"id": "s", "title": "T", "charts": [{"kind": "safety_margins", "title": "K10", "bars": [{"label": bad_text, "value": 1.0}]}]}],
        [{"id": "s", "title": "T", "charts": [{"kind": "depth_profile", "title": "GV", "series": [{"name": bad_text, "points": [{"depth_mm": 0.0, "value": 350.0}]}]}]}],
        [{"id": "s", "title": "T", "charts": [{"kind": "safety_margins", "title": bad_text, "bars": [{"label": "Ống thần kinh", "value": 1.0}]}]}],
        [{"id": "s", "title": "T", "charts": [{"kind": "safety_margins", "title": "K10", "note": bad_text, "bars": [{"label": "Ống thần kinh", "value": 1.0}]}]}],
        [{"id": "s", "title": "T", "charts": [{"kind": "depth_profile", "title": "GV", "x_label": bad_text, "series": [{"name": "Trục", "points": [{"depth_mm": 0.0, "value": 350.0}]}]}]}],
        [{"id": "s", "title": "T", "charts": [{"kind": "depth_profile", "title": "GV", "y_label": bad_text, "series": [{"name": "Trục", "points": [{"depth_mm": 0.0, "value": 350.0}]}]}]}],
    ]
    for idx, sections in enumerate(shapes):
        for suffix, renderer in (
            ("mpl", render_sections_pdf),
            ("pure", report_pdf._render_sections_pdf_pure_python),
        ):
            with pytest.raises(ReportPDFError):
                renderer(sections, "IVN-LIT", tmp_path / f"lit_{idx}_{suffix}.pdf")
    assert list(tmp_path.iterdir()) == []


def test_p2_2_valid_vietnamese_labels_none_unknown_and_sha256_16_zero_fp(tmp_path: Path) -> None:
    """Valid Vietnamese labels (including substrings like 'Nang'/'Inferior'), None->UNKNOWN, and sha256[:16] stay intact."""
    sections = [
        {
            "id": "k10",
            "title": "Biểu đồ an toàn & hồ sơ GV",
            "charts": [
                {
                    "kind": "safety_margins",
                    "title": "Biên độ an toàn K10",
                    "note": "Cận dưới bảo thủ; UNKNOWN khi chưa đo được.",
                    "unit": "mm",
                    "bars": [
                        {"label": "Ống thần kinh (nhỏ nhất)", "value": 2.35, "threshold": 2.0, "threshold_op": ">="},
                        {"label": "Nang chân răng (Inferior)", "value": None, "threshold": 1.5},
                        {"label": None, "value": 1.8},
                    ],
                },
                {
                    "kind": "depth_profile",
                    "profile_type": "gv_uncalibrated",
                    "title": "Hồ sơ GV chưa hiệu chuẩn theo độ sâu",
                    "x_label": "Độ sâu dọc trục (mm)",
                    "y_label": "GV chưa hiệu chuẩn",
                    "series": [
                        {"name": "GV chưa hiệu chuẩn (trục)", "points": [{"depth_mm": 0.0, "value": 420.0}, {"depth_mm": 5.0, "value": None}]},
                        {"name": None, "points": [{"depth_mm": 0.0, "value": 410.0}, {"depth_mm": 5.0, "value": 460.0}]},
                    ],
                },
            ],
        }
    ]
    out_m = render_sections_pdf(sections, "IVN-OK-VI", tmp_path / "ok_mpl.pdf")
    out_p = report_pdf._render_sections_pdf_pure_python(sections, "IVN-OK-VI", tmp_path / "ok_pure.pdf")
    for p in (out_m, out_p):
        assert p.is_file() and p.stat().st_size > 1000
        txt = " ".join(extract_pdf_text_lines(p.read_bytes()))
        assert "DIBIX Studio" in txt
        assert "ImplantVN" not in txt
        assert "UNKNOWN" in txt
        assert "Mục #3" in txt or "Muc #3" in txt
        assert "Chuỗi #2" in txt or "Chuoi #2" in txt

    # sha256[:16] zero false positives on PHI scanner
    fps = 0
    for i in range(1000):
        tok = hashlib.sha256(f"v278-probe-{i}".encode("utf-8")).hexdigest()[:16]
        if report_pdf._phi_value_kind(tok) is not None:
            fps += 1
    assert fps == 0


# =============================================================================
# 4. AUDIT-V277 P2-B: `.ivnsess.json` & CADCommandStack preserve `implant_kind`
# =============================================================================


@pytest.fixture
def portable_session_path(tmp_path: Path) -> Path:
    case_dir = tmp_path / "portable"
    bundle_dir = case_dir / "bundles" / "r46"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "manifest.json").write_text("{}", encoding="utf-8")
    return case_dir / "case.ivnsess.json"


@pytest.mark.parametrize("kind", ["tapered", "cylindrical", "standard", "narrow", "short", "custom", "BLT.2-std_v1"])
def test_p2_b_session_roundtrip_and_repeated_saves_preserve_implant_kind(
    portable_session_path: Path, kind: str
) -> None:
    gate = WorkflowGate()
    pose = EditPose((10.25, -20.5, 32.125), (1.0, 1.0, 7.0), 4.1, 10.0, "REF-4110", "gbr", implant_kind=kind)
    state = SessionState(
        "IVN-V278-001", "SYNTHETIC_PHANTOM", "bundles/r46", gate, CADState(implant_pose=pose),
        current_step=7, site_fdi=46,
    )
    for _ in range(4):
        save_session(portable_session_path, state)
        raw = json.loads(portable_session_path.read_text(encoding="utf-8"))
        assert raw["cad"]["implant_pose"]["implant_kind"] == kind
        state = load_session(portable_session_path)
        assert state.cad.implant_pose is not None
        assert state.cad.implant_pose.implant_kind == kind
        assert state.cad.implant_pose == pose
        assert state.cad.implant_pose.apex_lps == pose.apex_lps
        assert state.cad.implant_pose.to_plan().implant_kind == kind

    if kind != "custom":
        custom_pose = pose.replaced(implant_kind="custom")
        assert state.cad.implant_pose.same_as(custom_pose) is False
        with pytest.raises(WorkflowGateError):
            GuideWindowPanel._require_same_plan(state.cad.implant_pose.to_plan(), custom_pose.to_plan())
        session_stub = NS(
            demo_mode=False,
            demo_bundle=NS(data_kind=CLINIC_DATA_KIND),
            is_clinic_case=lambda: True,
            real_decision_pose=state.cad.implant_pose,
            current_real_pose=lambda: state.cad.implant_pose,
        )
        chairside_export.require_plan_matches_approved(session_stub, state.cad.implant_pose.to_plan())
        with pytest.raises(WorkflowGateError):
            chairside_export.require_plan_matches_approved(session_stub, custom_pose.to_plan())


def test_p2_b_cad_command_stack_preserves_and_tracks_implant_kind_changes() -> None:
    gate = WorkflowGate()
    p_tapered = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none", implant_kind="tapered")
    p_cyl = p_tapered.replaced(implant_kind="cylindrical")
    stack = CADCommandStack(CADState(implant_pose=p_tapered), gate)
    assert stack.current.implant_pose is not None
    assert stack.current.implant_pose.implant_kind == "tapered"

    v0 = gate.graph.a["implant_candidates"].version
    updated = stack.record(replace(stack.current, implant_pose=p_cyl), actor=ACTOR)
    assert updated.implant_pose is not None and updated.implant_pose.implant_kind == "cylindrical"
    assert gate.graph.a["implant_candidates"].version == v0 + 1
    assert stack.can_undo

    undone = stack.undo(actor=ACTOR)
    assert undone is not None and undone.implant_pose is not None
    assert undone.implant_pose.implant_kind == "tapered"
    redone = stack.redo(actor=ACTOR)
    assert redone is not None and redone.implant_pose is not None
    assert redone.implant_pose.implant_kind == "cylindrical"


def test_p2_b_legacy_6_field_session_loads_as_explicit_custom_and_blocks_tapered_mismatch(
    portable_session_path: Path,
) -> None:
    gate = WorkflowGate()
    legacy_pose = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    save_session(
        portable_session_path,
        SessionState("IVN-LEGACY-001", "SYNTHETIC_PHANTOM", "bundles/r46", gate, CADState(implant_pose=legacy_pose)),
    )
    # Strip implant_kind to simulate a pre-V2-78 6-field .ivnsess.json file
    raw = json.loads(portable_session_path.read_text(encoding="utf-8"))
    raw["cad"]["implant_pose"].pop("implant_kind")
    assert len(raw["cad"]["implant_pose"]) == 6
    _rehash_session(portable_session_path, raw)

    restored = load_session(portable_session_path)
    rp = restored.cad.implant_pose
    assert rp is not None
    assert rp.implant_kind == "custom"
    assert rp == legacy_pose
    assert rp.same_as(legacy_pose) is True
    assert legacy_pose.same_as(rp) is True

    # Fail-closed against a tapered pose after loading legacy session
    tapered = legacy_pose.replaced(implant_kind="tapered")
    assert rp.same_as(tapered) is False
    assert tapered.same_as(rp) is False
    with pytest.raises(WorkflowGateError):
        GuideWindowPanel._require_same_plan(rp.to_plan(), tapered.to_plan())

    # Re-saving upgrades to 7-field format cleanly
    save_session(portable_session_path, restored)
    upgraded = json.loads(portable_session_path.read_text(encoding="utf-8"))
    assert upgraded["cad"]["implant_pose"]["implant_kind"] == "custom"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.update(implant_kind=True),
        lambda p: p.update(implant_kind=False),
        lambda p: p.update(implant_kind=None),
        lambda p: p.update(implant_kind=0),
        lambda p: p.update(implant_kind=123),
        lambda p: p.update(implant_kind=1.5),
        lambda p: p.update(implant_kind=[]),
        lambda p: p.update(implant_kind={}),
        lambda p: p.update(implant_kind=""),
        lambda p: p.update(implant_kind="   "),
        lambda p: p.update(implant_kind=" tapered "),
        lambda p: p.update(implant_kind="../secret"),
        lambda p: p.update(implant_kind="/etc/passwd"),
        lambda p: p.update(implant_kind="Nguyen Van A"),
        lambda p: p.update(implant_kind="a" * 200),
        lambda p: p.update(extra_unknown="x"),
        lambda p: (p.pop("graft_type"), p.update(implant_kind="tapered")),
    ],
)
def test_p2_b_corrupt_implant_kind_or_pose_keys_fail_closed(
    portable_session_path: Path, mutator: Any
) -> None:
    gate = WorkflowGate()
    pose = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none", implant_kind="tapered")
    save_session(
        portable_session_path,
        SessionState("IVN-BAD-KIND", "SYNTHETIC_PHANTOM", "bundles/r46", gate, CADState(implant_pose=pose)),
    )
    raw = json.loads(portable_session_path.read_text(encoding="utf-8"))
    mutator(raw["cad"]["implant_pose"])
    _rehash_session(portable_session_path, raw)

    with pytest.raises(SessionStateError):
        load_session(portable_session_path)


def test_p2_b_clinic_session_enforces_catalog_implant_kind_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ivn import mesh_io
    from ivn.geom import phantom
    from ImplantVNLib.logic.clinic_case_import import import_clinic_case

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

    fake_catalog = (NS(ref="REAL-4010", diameter_mm=4.0, length_mm=10.0, kind="tapered"),)
    monkeypatch.setattr(real_unlock, "real_catalog_status", lambda *a, **k: (fake_catalog, ""))

    # 1. Valid catalog_ref + matching implant_kind="tapered" roundtrips cleanly
    p_ok = EditPose((10.0, 10.0, 10.0), (0.0, 0.0, 1.0), 4.0, 10.0, "REAL-4010", "none", implant_kind="tapered")
    st_ok = SessionState(bundle.case_id, CLINIC_DATA_KIND, bundle.case_key, WorkflowGate("maxilla"), CADState(implant_pose=p_ok))
    save_session(sess_path, st_ok)
    loaded = load_session(sess_path)
    assert loaded.cad.implant_pose is not None and loaded.cad.implant_pose.implant_kind == "tapered"

    # 2. Mismatched implant_kind for catalog_ref rejected fail-closed
    p_mismatch = p_ok.replaced(implant_kind="custom")
    with pytest.raises(SessionStateError):
        save_session(sess_path, replace(st_ok, cad=CADState(implant_pose=p_mismatch)))

    # 3. Unstructured/arbitrary implant_kind with catalog_ref=None rejected in clinic mode
    p_free = EditPose((10.0, 10.0, 10.0), (0.0, 0.0, 1.0), 4.0, 10.0, None, "none", implant_kind="patient-secret")
    with pytest.raises(SessionStateError):
        save_session(sess_path, replace(st_ok, cad=CADState(implant_pose=p_free)))

    # 4. catalog_ref=None with implant_kind="custom" succeeds
    p_custom = EditPose((10.0, 10.0, 10.0), (0.0, 0.0, 1.0), 4.0, 10.0, None, "none", implant_kind="custom")
    save_session(sess_path, replace(st_ok, cad=CADState(implant_pose=p_custom)))
    assert load_session(sess_path).cad.implant_pose.implant_kind == "custom"  # type: ignore[union-attr]


def test_p2_b_edit_pose_same_as_legacy_compat_and_gate_fail_closed() -> None:
    """Confirms V2-61/V2-73 legacy same_as compatibility while clinical gates block BOTH directions."""
    legacy = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="REF-4010", graft_type="none")
    tapered = legacy.replaced(implant_kind="tapered")

    # Preserves documented V2-61/V2-73 legacy same_as contract (unspecified _implant_kind stays tolerant)
    assert legacy.same_as(tapered.to_plan()) is True
    assert legacy.same_as(NS(**vars(legacy), implant_kind="standard")) is True

    # Clinical gates MUST block mismatch in BOTH directions (legacy vs tapered AND tapered vs legacy)
    with pytest.raises(WorkflowGateError):
        GuideWindowPanel._require_same_plan(legacy.to_plan(), tapered.to_plan())
    with pytest.raises(WorkflowGateError):
        GuideWindowPanel._require_same_plan(tapered.to_plan(), legacy.to_plan())

    for decided, plan in ((legacy, tapered.to_plan()), (tapered, legacy.to_plan())):
        sess = NS(
            demo_mode=False,
            demo_bundle=NS(data_kind=CLINIC_DATA_KIND),
            is_clinic_case=lambda: True,
            real_decision_pose=decided,
            current_real_pose=lambda: decided,
        )
        with pytest.raises(WorkflowGateError):
            chairside_export.require_plan_matches_approved(sess, plan)


# =============================================================================
# 5. Real cases (`real_lower` & `real_upper`): PDF charts + session roundtrip
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_cases_pdf_charts_and_tapered_session_roundtrip(tmp_path: Path, case_key: str) -> None:
    bdir = _find_real_bundle_dir(case_key)
    if bdir is None:
        pytest.skip(f"Real demo bundle '{case_key}' not available in this workspace")

    bundle = attach_segmentation(load_real_bundle(bdir), load_segmentation(bdir))
    pose = estimated_view_pose(bundle).replaced(implant_kind="tapered")
    assert pose.implant_kind == "tapered"

    # 1. Real volume uncalibrated GV profile + K10 safety margin chart (with None -> UNKNOWN)
    affine = np.asarray(bundle.volume_affine_lps, dtype=float)
    frame = np.eye(4, dtype=float)
    axis = np.asarray(pose.axis_lps, dtype=float)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - axis * float(np.dot(ref, axis))
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    frame[:3, 0] = u
    frame[:3, 1] = v
    frame[:3, 2] = axis
    frame[:3, 3] = np.asarray(pose.platform_lps, dtype=float)

    cgp = implant_concentric_gv_profile(
        np.asarray(bundle.volume_data, dtype=np.float32),
        affine,
        frame,
        pose.length_mm,
        pose.diameter_mm,
        n_depths=11,
    )
    gv_chart = build_gv_profile_chart(
        {"depths_mm": list(cgp.depths_mm), "axis_gv": list(cgp.axis_gv), "ring_mean_gv": list(cgp.mid_ring_gv)}
    )
    safety_chart = build_safety_margin_chart_from_items(
        [
            {"label": "Ống thần kinh (nhỏ nhất)", "value_mm": 2.4, "threshold_mm": 2.0, "threshold_op": ">="},
            {"label": "Xoang hàm", "value_mm": None, "threshold_mm": 1.5, "threshold_op": ">="},
            {"label": "Vỏ xương tối thiểu", "value_mm": 1.65, "threshold_mm": 1.5, "threshold_op": ">="},
        ]
    )
    reject_quantitative_density(gv_chart)
    reject_quantitative_density(safety_chart)

    sections = [
        {
            "id": "real-charts",
            "title": f"Biểu đồ ca mẫu {case_key}",
            "charts": [safety_chart, gv_chart],
        }
    ]
    out_m = render_sections_pdf(sections, bundle.case_id, tmp_path / f"{case_key}_mpl.pdf")
    out_p = report_pdf._render_sections_pdf_pure_python(sections, bundle.case_id, tmp_path / f"{case_key}_pure.pdf")
    for p in (out_m, out_p):
        assert p.is_file() and p.stat().st_size > 1000
        txt = " ".join(extract_pdf_text_lines(p.read_bytes()))
        assert "DIBIX Studio" in txt
        assert "ImplantVN" not in txt
        assert "UNKNOWN" in txt
        assert "GV chưa hiệu chuẩn" in txt or "GV chua hieu chuan" in txt

    # 2. Session roundtrip referencing real bundle preserves implant_kind="tapered"
    sess_path = bdir.parent / f"v278_probe_{case_key}.ivnsess.json"
    # Keep all temp session files strictly inside tmp_path via a manifest-copied bundle mirror
    mirror_dir = tmp_path / case_key
    mirror_dir.mkdir()
    (mirror_dir / "manifest.json").write_bytes((bdir / "manifest.json").read_bytes())
    sess_path = tmp_path / f"{case_key}.ivnsess.json"
    gate = WorkflowGate(pathway=bundle.pathway)
    ref = bundle_reference(sess_path, mirror_dir)
    state = SessionState(
        bundle.case_id,
        "REAL_ANONYMIZED_CBCT",
        ref,
        gate,
        CADState(implant_pose=pose),
        current_step=7,
        site_fdi=46 if bundle.pathway == "mandible" else 16,
    )
    save_session(sess_path, state)
    restored = load_session(sess_path)
    assert restored.cad.implant_pose is not None
    assert restored.cad.implant_pose.implant_kind == "tapered"
    assert restored.cad.implant_pose == pose
    assert restored.cad.implant_pose.to_plan().implant_kind == "tapered"

    # Also verify load_session_bundle against the real bundle directory without mutating bdir
    real_sess_path = bdir.parent / f"_v278_inmem_{case_key}.ivnsess.json"
    loaded_bundle = load_session_bundle(real_sess_path, replace(restored, bundle_ref=bdir.name))
    assert loaded_bundle.case_id == bundle.case_id
    assert loaded_bundle.pathway == bundle.pathway

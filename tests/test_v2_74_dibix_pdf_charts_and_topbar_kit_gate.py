"""WP V2-74 tests: Vietnamese clinical charts in DIBIX Studio PDF (matplotlib + pure-Python),
F06/report_guard/PHI compliance, AUDIT-V264R P2-3 strict 16-hex mask, AUDIT-V265 P3-1
StudioTopBar early kit gate, and GuideWindowPanel stub-qt standalone compatibility.

100% synthetic fixtures (no PHI, no hardcoded machine paths, no Slicer GUI required).
"""
from __future__ import annotations

import builtins
from collections import UserList, deque
import copy
from dataclasses import replace as _dc_replace
import hashlib
import importlib
import random
import re
import sys
import types
import uuid
import warnings
import zlib
from concurrent.futures import Future
from pathlib import Path, PurePosixPath
from types import SimpleNamespace as NS
from typing import Any, List

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn.report_data as rd  # noqa: E402
import ivn.report_pdf as report_pdf  # noqa: E402
from ivn.bone_quality import (  # noqa: E402
    BoneQualityError,
    GRAY_VALUE_LABEL,
    implant_gray_profile,
    reject_quantitative_density,
)
from ivn.drill_protocol import (  # noqa: E402
    DrillSpec,
    DrillStopSpec,
    ProtocolKitSpec,
    build_drilling_sequence,
)
from ivn.guide import SleeveSpec  # noqa: E402
from ivn.catalog import HandpiecePreset  # noqa: E402
from ivn.report_pdf import (  # noqa: E402
    ReportPDFError,
    build_gv_profile_chart,
    build_report_sections,
    build_safety_margin_chart,
    build_safety_margin_chart_from_items,
    build_width_profile_chart,
    extract_pdf_text_lines,
    generate_report_pdf,
    render_sections_pdf,
)
from tests.test_report_pdf import _make_approved_case, _make_partial_unstarted_case  # noqa: E402
from tests.test_v2_65_topbar_drill_pdf_and_ortho_hook import (  # noqa: E402
    CLINIC_DATA_KIND,
    DOCTOR,
    REAL_DATA_KIND,
    _FakeWidget,
    _fake_qt,
    _make_session,
    _make_shell_for_chrome,
    _write_vendor_catalog_and_sequence,
)
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.ui import studio_chrome as chrome  # noqa: E402


def _decompress_pdf_streams(pdf_bytes: bytes) -> bytes:
    objs = report_pdf._parse_pdf_objects(pdf_bytes)
    chunks: list[bytes] = []
    for oid in sorted(objs):
        if b"/Contents" in objs[oid] and b"/Type /Page" in objs[oid]:
            m = re.search(rb"/Contents\s+(\d+)\s+0\s+R", objs[oid])
            if m and int(m.group(1)) in objs:
                chunks.append(report_pdf._extract_pdf_stream(objs, int(m.group(1))))
    return b"\n".join(chunks)


def _block_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("matplotlib intentionally blocked for pure-Python fallback test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)


def _sample_gray_profile():
    frame = np.eye(4, dtype=float)
    frame[:3, 3] = [10.0, 20.0, -5.0]

    def _sampler(_origin: np.ndarray, _axis: np.ndarray, depths: np.ndarray) -> List[float]:
        return [float(320.0 + 18.0 * d - 0.9 * d * d) for d in depths]

    return implant_gray_profile(frame, 10.0, 4.0, _sampler)


def _make_chart_rich_case() -> dict[str, Any]:
    case = _make_approved_case()
    case["options"][0]["metrics"] = {
        "clearance_canal_min_effective_mm": 1.999,
        "clearance_sinus_effective_mm": None,
        "clearance_root_effective_mm": 2.45,
        "min_bone_wall_effective_mm": 1.80,
    }
    case["decision"]["constraints"] = [
        {"id": "C1", "metric": "clearance_canal_min_effective_mm", "op": ">=", "value": 2.0, "source": "synth-clin"},
        {"id": "C2", "metric": "clearance_sinus_effective_mm", "op": ">=", "value": 1.0, "source": "synth-clin"},
        {"id": "C3", "metric": "clearance_root_effective_mm", "op": ">=", "value": 1.5, "source": "synth-clin"},
    ]
    case["width_before"] = [
        {"depth_mm": 0.0, "axis_in_bone": True, "width_mm": 4.2, "required_mm": 7.0, "deficit_mm": 2.8},
        {"depth_mm": 3.0, "axis_in_bone": True, "width_mm": 5.6, "required_mm": 7.0, "deficit_mm": 1.4},
        {"depth_mm": 6.0, "axis_in_bone": True, "width_mm": None, "required_mm": 7.0, "deficit_mm": None},
        {"depth_mm": 10.0, "axis_in_bone": True, "width_mm": 7.8, "required_mm": 7.0, "deficit_mm": 0.0},
    ]
    case["width_after_target"] = [
        {"depth_mm": 0.0, "axis_in_bone": True, "width_mm": 7.2, "required_mm": 7.0, "deficit_mm": 0.0},
        {"depth_mm": 10.0, "axis_in_bone": True, "width_mm": 8.1, "required_mm": 7.0, "deficit_mm": 0.0},
    ]
    return case


# ---------------------------------------------------------------------------
# 1. Vietnamese clinical charts: K10 safety margins + bone width + GV profile
# ---------------------------------------------------------------------------
def test_safety_margin_chart_covers_all_four_structures_thresholds_and_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _make_chart_rich_case()
    chart = build_safety_margin_chart(case)
    assert chart is not None
    assert chart["kind"] == rd.CHART_KIND_SAFETY_MARGINS
    by_metric = {b["metric"]: b for b in chart["bars"]}
    assert by_metric["clearance_canal_min_effective_mm"]["status"] == "VIOLATION"
    assert by_metric["clearance_canal_min_effective_mm"]["display_value"] == "1.99 mm"
    assert by_metric["clearance_sinus_effective_mm"]["status"] == "UNKNOWN"
    assert by_metric["clearance_sinus_effective_mm"]["value"] is None
    assert by_metric["clearance_sinus_effective_mm"]["display_value"] == "UNKNOWN"
    assert by_metric["clearance_root_effective_mm"]["status"] == "WITHIN_THRESHOLD"
    assert by_metric["min_bone_wall_effective_mm"]["status"] == "NO_THRESHOLD"
    assert "chưa có ngưỡng" in by_metric["min_bone_wall_effective_mm"]["threshold_label"]

    # 1A. Matplotlib renderer (0 font/glyph warnings)
    sections = build_report_sections(case)
    out_mpl = tmp_path / "safety_mpl.pdf"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render_sections_pdf(sections, case["case_id"], out_mpl)
    font_warns = [str(w.message) for w in caught if "glyph" in str(w.message).lower() or "font" in str(w.message).lower()]
    assert font_warns == []
    raw_mpl = out_mpl.read_bytes()
    assert raw_mpl.startswith(b"%PDF-") and raw_mpl.rstrip().endswith(b"%%EOF")
    txt_mpl = " ".join(extract_pdf_text_lines(raw_mpl))
    for marker in (
        "DIBIX Studio",
        "Biểu đồ: Biên độ an toàn K10 so với ngưỡng duyệt (mm)",
        "Ống thần kinh",
        "Xoang hàm",
        "Răng kế cận",
        "Vỏ xương tối thiểu",
        "1.99 mm",
        "UNKNOWN",
        "2.45 mm",
        "1.80 mm",
        "ngưỡng >= 2 mm [C1]",
    ):
        assert marker in txt_mpl, f"Missing {marker!r} in matplotlib PDF"

    # 1B. Pure-Python fallback renderer (with matplotlib blocked!)
    _block_matplotlib(monkeypatch)
    out_fb = tmp_path / "safety_fallback.pdf"
    render_sections_pdf(sections, case["case_id"], out_fb, allow_fallback=True)
    raw_fb = out_fb.read_bytes()
    assert raw_fb.startswith(b"%PDF-") and raw_fb.rstrip().endswith(b"%%EOF")
    txt_fb = " ".join(extract_pdf_text_lines(raw_fb))
    for marker in (
        "DIBIX Studio",
        "Biểu đồ: Biên độ an toàn K10 so với ngưỡng duyệt (mm)",
        "Ống thần kinh",
        "Xoang hàm",
        "Răng kế cận",
        "Vỏ xương tối thiểu",
        "1.99 mm",
        "UNKNOWN",
        "2.45 mm",
        "1.80 mm",
    ):
        assert marker in txt_fb, f"Missing {marker!r} in pure-Python PDF"

    # Verify real PDF vector bar & dashed threshold operators are present in pure-Python stream
    stream_fb = _decompress_pdf_streams(raw_fb)
    assert b" re f" in stream_fb
    assert b" re B" in stream_fb
    assert b"[3 2] 0 d" in stream_fb
    assert b" l S" in stream_fb


def test_width_and_uncalibrated_gv_depth_profile_charts_both_renderers_and_f06(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _make_chart_rich_case()
    gp = _sample_gray_profile()
    w_chart = build_width_profile_chart(case)
    gv_chart = build_gv_profile_chart(gp)
    assert w_chart is not None and w_chart["kind"] == rd.CHART_KIND_DEPTH_PROFILE
    assert gv_chart["kind"] == rd.CHART_KIND_DEPTH_PROFILE
    assert gv_chart["profile_type"] == "gv_uncalibrated"
    assert "GV chưa hiệu chuẩn" in gv_chart["title"]
    assert "GV chưa hiệu chuẩn" in gv_chart["note"]
    assert len(gv_chart["series"]) == 2
    reject_quantitative_density(w_chart)
    reject_quantitative_density(gv_chart)

    # Matplotlib PDF with both width profile and GV profile
    out_mpl = tmp_path / "profiles_mpl.pdf"
    generate_report_pdf(case, out_mpl, require_approved=True, gray_profile=gp)
    txt_mpl = "\n".join(extract_pdf_text_lines(out_mpl.read_bytes()))
    for marker in (
        "Biểu đồ: Độ rộng xương sống hàm theo độ sâu (mm)",
        "Biểu đồ: Hồ sơ GV chưa hiệu chuẩn theo độ sâu",
        "GV chưa hiệu chuẩn",
        "Trước ghép",
        "Yêu cầu",
        "Sau mục tiêu",
    ):
        assert marker in txt_mpl, f"Missing {marker!r} in matplotlib PDF"

    # Strict F06 contract: 0 occurrences of HU / Hounsfield / Misch / D1..D4 in rendered text
    reject_quantitative_density(txt_mpl)
    assert not re.search(r"(?<![^\W\d_])(?:hu|hounsfield|misch|lekholm|zarb)(?![^\W\d_])", txt_mpl, re.I)
    assert not re.search(r"(?<![^\W_])d[\s_-]?[1-4](?![^\W\d_0-9])", txt_mpl, re.I)

    # Pure-Python PDF fallback with both width profile & GV profile
    sections = build_report_sections(case, require_approved=True, gray_profile=gp)
    _block_matplotlib(monkeypatch)
    out_fb = tmp_path / "profiles_fb.pdf"
    render_sections_pdf(sections, case["case_id"], out_fb, allow_fallback=True)
    raw_fb = out_fb.read_bytes()
    txt_fb = "\n".join(extract_pdf_text_lines(raw_fb))
    for marker in (
        "Biểu đồ: Độ rộng xương sống hàm theo độ sâu (mm)",
        "Biểu đồ: Hồ sơ GV chưa hiệu chuẩn theo độ sâu",
        "GV chưa hiệu chuẩn",
        "Độ sâu dọc trục (mm)",
    ):
        assert marker in txt_fb, f"Missing {marker!r} in pure-Python PDF"
    reject_quantitative_density(txt_fb)
    stream_fb = _decompress_pdf_streams(raw_fb)
    assert b" m " in stream_fb and b" l " in stream_fb and b" S Q" in stream_fb


@pytest.mark.parametrize(
    "bad_chart",
    [
        {
            "kind": "depth_profile",
            "title": "Hồ sơ 850 HU theo độ sâu",
            "series": [{"name": "Trục", "points": [{"depth_mm": 0.0, "value": 500.0}]}],
        },
        {
            "kind": "depth_profile",
            "title": "Hồ sơ xương",
            "note": "Phân loại Hounsfield và Misch D2",
            "series": [{"name": "Trục", "points": [{"depth_mm": 0.0, "value": 500.0}]}],
        },
        {
            "kind": "safety_margins",
            "title": "Biên độ an toàn K10",
            "bars": [{"label": "Xương loại D3", "value": 2.0}],
        },
        {
            "kind": "depth_profile",
            "title": "Hồ sơ D\u200b1 lách luật",
            "series": [{"name": "GV", "points": [{"depth_mm": 0.0, "value": 400.0}]}],
        },
        {
            "kind": "depth_profile",
            "title": "Hồ sơ GV",
            "bone_density": 700,
            "series": [{"name": "GV", "points": [{"depth_mm": 0.0, "value": 400.0}]}],
        },
    ],
)
def test_f06_forbidden_terms_in_charts_blocked_fail_closed_zero_files(
    tmp_path: Path, bad_chart: dict[str, Any]
) -> None:
    sections = [{"id": "custom", "title": "Mục biểu đồ", "notes": [], "items": [], "tables": [], "charts": [bad_chart]}]
    for fn, name in (
        (lambda p: render_sections_pdf(sections, "IVN-F06-TEST", p), "mpl.pdf"),
        (lambda p: report_pdf._render_sections_pdf_pure_python(sections, "IVN-F06-TEST", p), "fb.pdf"),
    ):
        out = tmp_path / name
        with pytest.raises(ReportPDFError, match="F06"):
            fn(out)
        assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_build_gv_profile_chart_rejects_f06_keys_and_values() -> None:
    with pytest.raises(BoneQualityError):
        build_gv_profile_chart({"depths_mm": [0.0, 5.0], "axis_gv": [400.0, 500.0], "gray_values": [1, 2]})
    with pytest.raises(BoneQualityError):
        build_gv_profile_chart(
            {"depths_mm": [0.0, 5.0], "axis_gv": [400.0, 500.0]},
            title="Hồ sơ Hounsfield",
        )
    with pytest.raises(BoneQualityError):
        build_gv_profile_chart(
            {"depths_mm": [0.0, 5.0], "axis_gv": [400.0, 500.0]},
            note="Misch D4",
        )


@pytest.mark.parametrize(
    "where,secret",
    [
        ("title", "benhnhan.secret@gmail.com"),
        ("note", "Liên hệ 0912 345 678"),
        ("bar_label", "Ống thần kinh cccd079123456789a"),
        ("series_name", "+84 912.345.678"),
        ("non_str_value", 912345678),
    ],
)
def test_phi_in_chart_fields_blocked_without_echo_and_zero_files(
    tmp_path: Path, where: str, secret: Any
) -> None:
    if where in ("title", "note", "bar_label"):
        chart: dict[str, Any] = {
            "kind": "safety_margins",
            "title": secret if where == "title" else "Biểu đồ biên độ an toàn K10",
            "note": secret if where == "note" else "Ghi chú sạch",
            "bars": [
                {
                    "label": secret if where == "bar_label" else "Ống thần kinh",
                    "value": 3.5,
                    "threshold": 2.0,
                }
            ],
        }
    else:
        chart = {
            "kind": "depth_profile",
            "title": "Biểu đồ: Hồ sơ GV chưa hiệu chuẩn theo độ sâu",
            "note": GRAY_VALUE_LABEL,
            "series": [
                {
                    "name": secret if where == "series_name" else "GV chưa hiệu chuẩn (trục)",
                    "points": [{"depth_mm": 0.0, "value": secret if where == "non_str_value" else 420.0}],
                }
            ],
        }

    sections = [{"id": "c", "title": "Biểu đồ", "notes": [], "items": [], "tables": [], "charts": [chart]}]
    for fn, fname in (
        (lambda p: render_sections_pdf(sections, "IVN-PHI-CHART", p), "mpl.pdf"),
        (lambda p: report_pdf._render_sections_pdf_pure_python(sections, "IVN-PHI-CHART", p), "fb.pdf"),
    ):
        out = tmp_path / fname
        with pytest.raises(ReportPDFError) as excinfo:
            fn(out)
        msg = str(excinfo.value)
        assert str(secret) not in msg
        assert "benhnhan" not in msg and "0912" not in msg and "079123456789" not in msg
        assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_backward_compat_legacy_sections_and_all_none_unknown_charts(tmp_path: Path) -> None:
    # 1. Legacy sections dict without "charts" key renders cleanly on both engines
    legacy = [
        {"id": "legacy", "title": "Mục cũ không có charts", "notes": ["Ghi chú"], "items": [{"label": "K", "value": "V"}], "tables": []}
    ]
    assert render_sections_pdf(legacy, "IVN-LEGACY", tmp_path / "leg_mpl.pdf").is_file()
    assert report_pdf._render_sections_pdf_pure_python(legacy, "IVN-LEGACY", tmp_path / "leg_fb.pdf").is_file()

    # 2. All-None partial case never fabricates 0.0 in charts
    partial = _make_partial_unstarted_case()
    secs = build_report_sections(partial)
    by_id = {s["id"]: s for s in secs}
    assert by_id["measurements"]["charts"]
    assert by_id["implant_sites"]["charts"]
    out_p = tmp_path / "partial_charts.pdf"
    render_sections_pdf(secs, partial["case_id"], out_p)
    txt = " ".join(extract_pdf_text_lines(out_p.read_bytes()))
    assert "UNKNOWN" in txt

    # 3. include_charts=False disables auto charts cleanly
    secs_no_charts = build_report_sections(_make_chart_rich_case(), include_charts=False)
    assert all(not s.get("charts") for s in secs_no_charts)

    # 4. build_safety_margin_chart_from_items handles negative clearance, thresholds & UNKNOWN cleanly
    direct_chart = build_safety_margin_chart_from_items(
        [
            {"label": "Ống thần kinh", "value_mm": -0.25, "threshold_mm": 2.0, "threshold_id": "C-IAN"},
            {"label": "Xoang hàm", "value_mm": None, "threshold_mm": 1.0, "threshold_id": "C-SIN"},
            {"label": "Răng kế cận", "value_mm": 1.85, "threshold_mm": 1.5, "threshold_id": "C-ROOT"},
            {"label": "Vỏ xương", "value_mm": 1.40},
        ]
    )
    assert direct_chart["bars"][0]["status"] == "VIOLATION"
    assert direct_chart["bars"][0]["display_value"] == "-0.25 mm"
    assert direct_chart["bars"][1]["status"] == "UNKNOWN"
    assert direct_chart["bars"][1]["display_value"] == "UNKNOWN"
    assert direct_chart["bars"][2]["status"] == "WITHIN_THRESHOLD"
    assert direct_chart["bars"][3]["status"] == "NO_THRESHOLD"
    secs_direct = [{"id": "s", "title": "An toàn", "notes": [], "items": [], "tables": [], "charts": [direct_chart]}]
    out_dm = render_sections_pdf(secs_direct, "IVN-DIRECT", tmp_path / "direct_mpl.pdf")
    out_df = report_pdf._render_sections_pdf_pure_python(secs_direct, "IVN-DIRECT", tmp_path / "direct_fb.pdf")
    for p in (out_dm, out_df):
        txt_d = " ".join(extract_pdf_text_lines(p.read_bytes()))
        assert "-0.25 mm" in txt_d and "UNKNOWN" in txt_d and "1.85 mm" in txt_d and "1.40 mm" in txt_d


# ---------------------------------------------------------------------------
# 2. AUDIT-V264R P2-3: Strict 16-hex lowercase mask + cccd079123456789a block
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "phi_token",
    [
        "cccd079123456789a",       # exact 17-char synthetic bypass from AUDIT-V264R P2-3
        "cccd079123456789",        # 16-char cccd + 12 digits
        "079123456789cccd",        # 16-char 12 digits + cccd
        "CCCD079123456789",        # 16-char uppercase
        "cccd0912345678ab",        # 16-char cccd + 10-digit phone + ab
        "a079123456789abcd",       # 17-char hex containing 12-digit CCCD
        "A1B20912345678CD",        # 16-char uppercase hex containing 10-digit phone
        "0x0912345678abcdef",      # 0x prefix + 16 hex
        "0x0912345678abcd",        # 0x prefix + 14 hex
        "abcde079123456789abc",    # 20-char hex (<32) wrapping 12-digit CCCD
    ],
)
def test_p2_3_blocks_cccd079123456789a_and_short_hex_bypass_variants(tmp_path: Path, phi_token: str) -> None:
    assert report_pdf._phi_value_kind(phi_token) is not None, f"Failed to block {phi_token!r}"
    out = tmp_path / "blocked.pdf"
    sections = [{"title": "T", "items": [{"label": "Ghi chú", "value": f"Mã: {phi_token}"}]}]
    with pytest.raises(ReportPDFError) as excinfo:
        render_sections_pdf(sections, "IVN-P23", out)
    assert phi_token not in str(excinfo.value)
    assert not out.exists()


def test_p2_3_zero_false_positives_60k_sha256_60k_sha16_and_15k_uuid() -> None:
    bad: list[str] = []
    for i in range(60_000):
        h = hashlib.sha256(f"v274-p23-probe-{i}".encode("utf-8")).hexdigest()
        if report_pdf._phi_value_kind(h) is not None or report_pdf._phi_value_kind(f"last_hash={h}") is not None:
            bad.append(h)
        h16 = h[:16]
        if (
            report_pdf._phi_value_kind(h16) is not None
            or report_pdf._phi_value_kind(f"source_sha256_16={h16}") is not None
        ):
            bad.append(h16)
    rng = random.Random(20261274)
    for _ in range(15_000):
        u = str(uuid.UUID(int=rng.getrandbits(128), version=4))
        if report_pdf._phi_value_kind(u) is not None or report_pdf._phi_value_kind(u.upper()) is not None:
            bad.append(u)
    assert report_pdf._phi_value_kind("0912345678901234") is None  # 16 pure digits sha256[:16]
    assert report_pdf._phi_value_kind("6efd066d3a23466b") is None  # real_plan.py:517 example
    assert not bad, f"{len(bad)} false positives: {bad[:5]}"


# ---------------------------------------------------------------------------
# 3. AUDIT-V265 P3-1: TopBar early kit gate for clinic & audit cases
# ---------------------------------------------------------------------------
def _make_simulated_sequence(pose: EditPose, vendor_seq: Any):
    sim_kit = _dc_replace(vendor_seq.kit, source="simulated")
    return build_drilling_sequence(pose.to_plan(), vendor_seq.sleeve, sim_kit, vendor_seq.catalog_review)


@pytest.mark.parametrize(
    "data_kind,workflow_mode",
    [
        (CLINIC_DATA_KIND, "audit"),
        (CLINIC_DATA_KIND, "demo"),
        (REAL_DATA_KIND, "audit"),
    ],
)
def test_p3_1_topbar_locks_early_when_missing_or_simulated_kit_and_unlocks_with_vendor_kit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_kind: str, workflow_mode: str
) -> None:
    fake_qt = _fake_qt()
    session, pose = _make_session(
        jaw="lower",
        data_kind=data_kind,
        workflow_mode=workflow_mode,
        approve_steps=9,
        set_decision_pose=True,
        catalog_ref="VEND-4010",
    )
    assert pose is not None
    _cat, vendor_seq = _write_vendor_catalog_and_sequence(tmp_path, pose, monkeypatch)
    monkeypatch.setattr(session, "real_missing", lambda _step: [])

    # Backward compatibility: legacy direct call without kit kwargs still works
    legacy_state = chrome.compute_pdf_action_state(session, actor=DOCTOR)
    assert legacy_state.enabled is True

    # Explicit drilling_sequence_ready=False -> locked early with MISSING_KIT
    st_ready_false = chrome.compute_pdf_action_state(session, actor=DOCTOR, drilling_sequence_ready=False)
    assert st_ready_false.enabled is False
    assert "MISSING_KIT" in st_ready_false.tooltip_vi
    assert "MISSING_KIT" in st_ready_false.block_reason_vi

    # Explicit drilling_sequence_provider=None / returns None / raises -> locked early with MISSING_KIT
    for bad_prov in (None, lambda: None, lambda: (_ for _ in ()).throw(RuntimeError("io err"))):
        st = chrome.compute_pdf_action_state(session, actor=DOCTOR, drilling_sequence_provider=bad_prov)
        assert st.enabled is False
        assert "MISSING_KIT" in st.tooltip_vi

    # Simulated kit -> locked early with SIMULATED_KIT_FORBIDDEN
    sim_seq = _make_simulated_sequence(pose, vendor_seq)
    st_sim = chrome.compute_pdf_action_state(session, actor=DOCTOR, drilling_sequence_provider=lambda: sim_seq)
    assert st_sim.enabled is False
    assert "SIMULATED_KIT_FORBIDDEN" in st_sim.tooltip_vi

    # Pose-mismatched vendor sequence -> locked early with POSE_MISMATCH
    shifted_pose = EditPose(
        (pose.platform_lps[0] + 1.0, pose.platform_lps[1], pose.platform_lps[2]),
        pose.axis_lps,
        pose.diameter_mm,
        pose.length_mm,
        pose.catalog_ref,
        pose.graft_type,
    )
    bad_pose_seq = build_drilling_sequence(
        shifted_pose.to_plan(), vendor_seq.sleeve, vendor_seq.kit, vendor_seq.catalog_review
    )
    st_mismatch = chrome.compute_pdf_action_state(session, actor=DOCTOR, drilling_sequence_provider=lambda: bad_pose_seq)
    assert st_mismatch.enabled is False
    assert "POSE_MISMATCH" in st_mismatch.tooltip_vi or "INVALID_KIT" in st_mismatch.tooltip_vi

    # StudioChrome locks TopBar button on sync() BEFORE click when kit is missing -> 0 PDF
    out_dir = tmp_path / f"out_{data_kind}_{workflow_mode}"
    out_dir.mkdir()
    shell = _make_shell_for_chrome(session, out_dir, actor=DOCTOR, drilling_sequence_provider=None)
    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    state_missing = ctrl.sync()
    assert state_missing.pdf_enabled is False
    assert ctrl.topbar.pdf_btn.enabled is False
    assert "MISSING_KIT" in state_missing.pdf_tooltip
    assert ctrl.export_pdf() is None
    assert list(out_dir.iterdir()) == []

    # Attaching valid vendor kit unlocks button & exports 1 official PDF
    shell.drilling_sequence_provider = lambda: vendor_seq
    state_ok = ctrl.sync()
    assert state_ok.pdf_enabled is True, f"unexpected block: {state_ok.pdf_block_reason!r}"
    assert ctrl.topbar.pdf_btn.enabled is True
    ctrl.topbar.pdf_btn.click()
    pdfs = list(out_dir.glob("*.pdf"))
    assert len(pdfs) == 1

    # Missing gate stub fails closed (AUDIT-V265 P3-1 gate=None hardening)
    stub_no_gate = NS(
        demo_bundle=session.demo_bundle,
        demo_mode=True,
        layers=NS(mode="clinician"),
        gate=None,
        is_real_case=lambda: True,
        is_clinic_case=lambda: False,
        current_real_pose=lambda: pose,
    )
    assert chrome.compute_pdf_action_state(stub_no_gate, actor=DOCTOR).enabled is False


def test_p3_1_preserves_cs2_unapproved_clinic_blocked_even_with_valid_vendor_kit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, pose = _make_session(
        jaw="lower",
        data_kind=CLINIC_DATA_KIND,
        workflow_mode="audit",
        approve_steps=8,  # Step 9 NOT approved
        set_decision_pose=True,
        catalog_ref="VEND-4010",
    )
    assert pose is not None
    _cat, vendor_seq = _write_vendor_catalog_and_sequence(tmp_path, pose, monkeypatch)
    out_dir = tmp_path / "unapproved"
    out_dir.mkdir()
    shell = _make_shell_for_chrome(session, out_dir, actor=DOCTOR, drilling_sequence_provider=lambda: vendor_seq)
    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=_fake_qt())
    state = ctrl.sync()
    assert state.pdf_enabled is False
    assert ctrl.topbar.pdf_btn.enabled is False
    assert ctrl.export_pdf() is None
    assert list(out_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 4. GuideWindowPanel: _HAS_QT = hasattr(qt, "QGroupBox") standalone PythonSlicer fix
# ---------------------------------------------------------------------------
def test_guide_window_panel_stub_qt_without_qgroupbox_and_m58_cs2_zero_stl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ImplantVNLib.ui.guide_window_panel as gwp

    src = Path(gwp.__file__).read_text(encoding="utf-8")
    assert '_HAS_QT = hasattr(qt, "QGroupBox")' in src

    # Simulate standalone PythonSlicer where `import qt` succeeds with a stub lacking QGroupBox
    stub_qt = types.ModuleType("qt")
    monkeypatch.setitem(sys.modules, "qt", stub_qt)
    reloaded = importlib.reload(gwp)
    try:
        assert reloaded._HAS_QT is False

        # Exact M58_probe_window.py CS-2 scenario: unapproved LOCAL_CLINIC_CBCT -> 0 STL
        pose = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, 1.0), 4.0, 10.0, None, "none")
        gate = NS(is_intake_blocked=False, can_export_report=lambda: False)
        session = NS(
            demo_bundle=NS(data_kind=CLINIC_DATA_KIND, is_real=True, pathway="mandible"),
            demo_mode=False,
            layers=NS(mode="clinician"),
            gate=gate,
            is_real_case=lambda: True,
            is_clinic_case=lambda: True,
            current_real_pose=lambda: pose,
            real_decision_pose=None,
            real_inputs={},
            plan_edit=None,
            real_missing=lambda _i: [],
        )

        class _Exec:
            def submit(self, fn: Any, *a: Any, **k: Any) -> Future:
                fut: Future = Future()
                fut.set_result(fn(*a, **k))
                return fut

        class _Draft:
            def write(self, directory: Path) -> dict[str, bool]:
                directory.mkdir()
                (directory / "guide.stl").write_text("solid probe\nendsolid\n", encoding="utf-8")
                return {"ok": True}

        guide = NS(session=session, _executor=_Exec())
        panel = reloaded.GuideWindowPanel(guide_provider=lambda: guide)
        assert panel.widget is None
        panel.export_btn = panel.build_btn = _FakeWidget()
        panel._key = lambda _g: "K"
        panel._preview_key = "K"
        panel._draft = _Draft()
        panel.output_dir_provider = lambda: str(tmp_path)

        res = panel.on_export()
        assert isinstance(res, str) and "Không thể tạo máng có cửa sổ" in res
        panel._poll()
        assert list(tmp_path.rglob("*.stl")) == []
        assert panel.last_directory is None

        # dispose() remains idempotent under stub qt
        panel.dispose()
        panel.dispose()
    finally:
        monkeypatch.undo()
        importlib.reload(gwp)


# ---------------------------------------------------------------------------
# 5. AUDIT-V274 R2 regressions: P1-1 (non-str F06/PHI + non-list sections)
#    and P1-2 (NaN / ±Inf / bool fail-closed in charts & GV profile)
# ---------------------------------------------------------------------------
class _CustomStrObj:
    def __init__(self, text: str) -> None:
        self._text = text

    def __str__(self) -> str:
        return self._text


class _StatefulF06ToctouObj:
    def __init__(self) -> None:
        self.calls = 0

    def __str__(self) -> str:
        self.calls += 1
        return "Biểu đồ biên độ an toàn K10" if self.calls == 1 else "Mật độ 850 HU / Misch D2"


class _CustomIterableWrapper:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def __iter__(self):
        return iter(self._items)


@pytest.mark.parametrize(
    "bad_leaf",
    [
        memoryview(b"Mat do 850 HU"),
        bytearray(b"Phan loai Misch D2"),
        b"Hounsfield 650",
        "850 HU".encode("utf-16"),
        PurePosixPath("Misch_D2"),
        Path("xuong_loai_D3"),
        _CustomStrObj("Misch D1 / 850 HU"),
    ],
)
def test_r2_p1_1_non_str_f06_leaves_in_charts_blocked_both_backends_zero_files(
    tmp_path: Path, bad_leaf: Any
) -> None:
    shapes = [
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": bad_leaf, "bars": [{"label": "A", "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "bars": [{"label": bad_leaf, "value": 2.0}]}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "note": bad_leaf, "bars": []}]}],
        [{"id": "s", "title": "M", "charts": [{"kind": "depth_profile", "title": "GV", "series": [{"name": bad_leaf, "points": [{"depth_mm": 0.0, "value": 400.0}]}]}]}],
    ]
    for idx, sections in enumerate(shapes):
        for fn, name in (
            (lambda s=sections, p=tmp_path / f"m_{idx}.pdf": render_sections_pdf(s, "IVN-R2", p), "mpl"),
            (lambda s=sections, p=tmp_path / f"f_{idx}.pdf": report_pdf._render_sections_pdf_pure_python(s, "IVN-R2", p), "fb"),
        ):
            with pytest.raises(ReportPDFError, match="F06"):
                fn()
    assert list(tmp_path.iterdir()) == []


def test_r2_p1_1_stateful_toctou_f06_and_phi_in_charts_blocked_zero_files(tmp_path: Path) -> None:
    for idx, renderer in enumerate(
        (
            lambda s, p: render_sections_pdf(s, "IVN-TOCTOU", p),
            lambda s, p: report_pdf._render_sections_pdf_pure_python(s, "IVN-TOCTOU", p),
        )
    ):
        secs = [
            {
                "id": "s",
                "title": "Biểu đồ",
                "charts": [
                    {
                        "kind": "safety_margins",
                        "title": _StatefulF06ToctouObj(),
                        "bars": [{"label": "Ống thần kinh", "value": 3.0}],
                    }
                ],
            }
        ]
        with pytest.raises(ReportPDFError, match="F06"):
            renderer(secs, tmp_path / f"toctou_{idx}.pdf")
    assert list(tmp_path.iterdir()) == []


def test_r2_p1_1_non_list_sections_userlist_deque_generator_and_custom_iterable(tmp_path: Path) -> None:
    f06_sec = {
        "id": "s",
        "title": "M",
        "charts": [{"kind": "safety_margins", "title": "Mật độ 850 HU", "bars": []}],
    }
    phi_sec = {
        "id": "s",
        "title": "M",
        "charts": [{"kind": "safety_margins", "title": "LH 0912345678 / 850 HU", "bars": []}],
    }
    clean_sec = {
        "id": "s",
        "title": "M",
        "charts": [{"kind": "safety_margins", "title": "Biên độ an toàn K10", "bars": [{"label": "Ống thần kinh", "value": 3.2}]}],
    }

    # 1. UserList & deque with F06/PHI must be blocked on both backends (0 files, 0 echo)
    for wrapper in (UserList, deque):
        for payload in (f06_sec, phi_sec):
            for renderer in (
                lambda s, p: render_sections_pdf(s, "IVN-SEQ", p),
                lambda s, p: report_pdf._render_sections_pdf_pure_python(s, "IVN-SEQ", p),
            ):
                with pytest.raises(ReportPDFError) as excinfo:
                    renderer(wrapper([payload]), tmp_path / "blocked_seq.pdf")
                assert "0912345678" not in str(excinfo.value)

    # 2. Clean UserList & deque render cleanly on both backends
    for idx, wrapper in enumerate((UserList, deque)):
        out_m = render_sections_pdf(wrapper([clean_sec]), "IVN-SEQ-OK", tmp_path / f"ok_m_{idx}.pdf")
        out_f = report_pdf._render_sections_pdf_pure_python(wrapper([clean_sec]), "IVN-SEQ-OK", tmp_path / f"ok_f_{idx}.pdf")
        assert out_m.is_file() and out_f.is_file()
        out_m.unlink()
        out_f.unlink()

    # 3. Generators / iterators / custom non-Sequence iterables (top-level or nested) fail closed (0 files)
    bad_containers = [
        lambda: (s for s in [phi_sec]),
        lambda: iter([f06_sec]),
        lambda: _CustomIterableWrapper([phi_sec]),
        lambda: "not-a-section-list",
        lambda: b"not-a-section-list",
        lambda: [{"id": "s", "title": "M", "charts": (c for c in [{"kind": "safety_margins", "title": "850 HU", "bars": []}])}],
        lambda: [{"id": "s", "title": "M", "notes": (n for n in ["0912345678"])}],
        lambda: [{"id": "s", "title": "M", "charts": [{"kind": "safety_margins", "title": "K10", "bars": (b for b in [{"label": "A", "value": 2.0}])}]}],
    ]
    for factory in bad_containers:
        for renderer in (
            lambda s, p: render_sections_pdf(s, "IVN-ITER", p),
            lambda s, p: report_pdf._render_sections_pdf_pure_python(s, "IVN-ITER", p),
        ):
            with pytest.raises(ReportPDFError) as excinfo:
                renderer(factory(), tmp_path / "blocked_iter.pdf")
            assert "0912345678" not in str(excinfo.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad_bar",
    [
        {"label": "A", "value": float("nan")},
        {"label": "A", "value": float("inf")},
        {"label": "A", "value": float("-inf")},
        {"label": "A", "value": True},
        {"label": "A", "value": False},
        {"label": "A", "value": np.bool_(True)},
        {"label": "A", "value": 2.0, "threshold": float("nan")},
        {"label": "A", "value": 2.0, "threshold": float("inf")},
        {"label": "A", "value": 2.0, "threshold": False},
        {"label": "A", "value": None, "display_value": float("nan")},
        {"label": "A", "value": None, "display_value": False},
        {"label": "A", "value": None, "display_value": True},
        {"label": "A", "value": None, "display_value": "nan"},
        {"label": "A", "value": None, "display_value": "Inf"},
        {"label": "A", "value": None, "display_value": "False"},
        {"label": "A", "value": 2.0, "threshold_label": float("nan")},
        {"label": "A", "value": 2.0, "threshold_label": False},
        {"label": "A", "value": 2.0, "threshold_label": "ngưỡng >= nan mm"},
        {"label": float("nan"), "value": 2.0},
        {"label": False, "value": 2.0},
    ],
)
def test_r2_p1_2_safety_chart_rejects_nan_inf_bool_and_literal_labels_both_backends(
    tmp_path: Path, bad_bar: dict[str, Any]
) -> None:
    sections = [
        {
            "id": "s",
            "title": "M",
            "charts": [{"kind": "safety_margins", "title": "K10", "bars": [bad_bar]}],
        }
    ]
    for fn in (
        lambda p: render_sections_pdf(sections, "IVN-NAN", p),
        lambda p: report_pdf._render_sections_pdf_pure_python(sections, "IVN-NAN", p),
    ):
        with pytest.raises(ReportPDFError):
            fn(tmp_path / "bad_bar.pdf")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad_item",
    [
        {"label": "A", "value_mm": float("nan")},
        {"label": "A", "value_mm": float("inf")},
        {"label": "A", "value_mm": float("-inf")},
        {"label": "A", "value_mm": True},
        {"label": "A", "value_mm": False},
        {"label": "A", "value_mm": 2.0, "threshold_mm": float("nan")},
        {"label": "A", "value_mm": 2.0, "threshold_mm": True},
        {"label": "A", "value_mm": None, "display_value": False},
    ],
)
def test_r2_p1_2_build_safety_margin_chart_from_items_rejects_nan_inf_bool(bad_item: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        build_safety_margin_chart_from_items([bad_item])


@pytest.mark.parametrize(
    "bad_profile",
    [
        {"depths_mm": [float("nan"), 5.0], "axis_gv": [300.0, 400.0]},
        {"depths_mm": [0.0, float("inf")], "axis_gv": [300.0, 400.0]},
        {"depths_mm": [0.0, True], "axis_gv": [300.0, 400.0]},
        {"depths_mm": [0.0, None], "axis_gv": [300.0, 400.0]},
        {"depths_mm": [0.0, 5.0], "axis_gv": [300.0, float("nan")]},
        {"depths_mm": [0.0, 5.0], "axis_gv": [float("-inf"), 400.0]},
        {"depths_mm": [0.0, 5.0], "axis_gv": [True, 400.0]},
        {"depths_mm": [0.0, 5.0], "axis_gv": [False, np.bool_(True)]},
        {"depths_mm": [0.0, 5.0], "axis_gv": [300.0, 400.0], "ring_mean_gv": [310.0, float("nan")]},
        {"depths_mm": [0.0, 5.0], "axis_gv": [300.0, 400.0], "ring_mean_gv": [False, 390.0]},
    ],
)
def test_r2_p1_2_build_gv_profile_chart_rejects_nan_inf_bool(bad_profile: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        build_gv_profile_chart(bad_profile)


def test_r2_p1_2_depth_profile_renderer_rejects_nan_inf_bool_and_preserves_none_unknown(tmp_path: Path) -> None:
    bad_points_list = [
        [{"depth_mm": float("nan"), "value": 4.0}],
        [{"depth_mm": True, "value": 4.0}],
        [{"depth_mm": None, "value": 4.0}],
        [{"depth_mm": 0.0, "value": float("inf")}],
        [{"depth_mm": 0.0, "value": False}],
    ]
    for pts in bad_points_list:
        secs = [
            {
                "id": "s",
                "title": "M",
                "charts": [
                    {
                        "kind": "depth_profile",
                        "title": "Độ rộng xương",
                        "series": [{"name": "Trước ghép", "points": pts}],
                    }
                ],
            }
        ]
        for fn in (
            lambda p: render_sections_pdf(secs, "IVN-DP-NAN", p),
            lambda p: report_pdf._render_sections_pdf_pure_python(secs, "IVN-DP-NAN", p),
        ):
            with pytest.raises(ReportPDFError):
                fn(tmp_path / "bad_dp.pdf")
    assert list(tmp_path.iterdir()) == []

    # None in value remains valid and renders UNKNOWN cleanly without 0.0 fabrication
    ok_gv = build_gv_profile_chart({"depths_mm": [0.0, 5.0], "axis_gv": [None, None]})
    assert len(ok_gv["series"][0]["points"]) == 2
    secs_ok = [{"id": "s", "title": "M", "charts": [ok_gv]}]
    out_m = render_sections_pdf(secs_ok, "IVN-GV-UNK", tmp_path / "gv_unk_m.pdf")
    out_f = report_pdf._render_sections_pdf_pure_python(secs_ok, "IVN-GV-UNK", tmp_path / "gv_unk_f.pdf")
    for p in (out_m, out_f):
        txt = " ".join(extract_pdf_text_lines(p.read_bytes()))
        assert "UNKNOWN" in txt and "nan" not in txt.lower() and "false" not in txt.lower()

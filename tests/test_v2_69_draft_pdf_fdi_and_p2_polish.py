"""WP V2-69 — Mini-Polish regression & adversarial tests.

Covers all 4 targets:
1. ``shell_logic.export_draft_report`` with ``real_fdi_confirmed = 46`` (``int``) across
   matplotlib, Qt ``QPrinter``, pure-Python PDF 1.4 fallback, and 1-Click ``StudioTopBar``,
   plus non-``str`` leaf resilience in ``ivn.report_pdf``.
2. ``AUDIT-V264R P2-2``: non-``str`` leaf PHI scanning at ``_reject_phi_in_sections`` /
   ``render_sections_pdf`` / ``_render_sections_pdf_pure_python`` / ``_render_draft_pdf``
   (integers >= 9 digits, UTF-8/UTF-16 bytes, custom/stateful/broken ``__str__``) without
   blocking valid numeric measurements, hashes, UUIDs, or ``case_data`` VND integers.
3. ``AUDIT-V264R P2-1``: tight-parentheses, mixed-separator, and ``/`` phone detection
   with 0 false positives across 60k SHA-256, 60k ``sha256[:16]``, 15k UUID v4, and
   technical strings.
4. ``AUDIT-V266 P2-3``: ``suggest_guide_curve`` / ``_suggest_guide_curve`` rejects
   overflowing landmarks (``±1e308``, ``±1e200``, ``1e155``) fail-closed with ``GuideWindowError``
   and strictly ``0`` ``RuntimeWarning``.
"""
from __future__ import annotations

import hashlib
import random
import sys
import uuid
import warnings
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from ivn import guide_window as gw
from ivn import report_pdf
from ivn.report_pdf import (
    ReportPDFError,
    _normalize_fallback_text,
    _reject_phi_in_sections,
    _render_sections_pdf_pure_python,
    _wrap_to_em_budget,
    extract_pdf_text_lines,
    generate_report_pdf,
    render_sections_pdf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG_DIR = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(SLICER_PKG_DIR))

from ImplantVNLib.logic import real_unlock, shell_logic  # noqa: E402
from ImplantVNLib.logic.demo_case import MeshData  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import REAL_DATA_KIND, RealSampleBundle  # noqa: E402
from tests.test_report_pdf import _make_approved_case  # noqa: E402


def _synthetic_real_demo_bundle(jaw: str = "lower", *, include_teeth: bool = True) -> RealSampleBundle:
    lower = jaw == "lower"
    key = "real_lower" if lower else "real_upper"
    fdi = 46 if lower else 16
    shape = (32, 32, 32)
    vol = np.zeros(shape, dtype=np.int16)
    vol[6:26, 6:26, 6:26] = 700
    bone = np.ones(shape, dtype=bool)
    teeth = np.zeros(shape, dtype=bool)
    teeth[18:24, 10:22, 10:22] = True
    vital = np.zeros(shape, dtype=bool)
    vital[8:24, 8:24, 14:18] = True
    verts = np.array(
        [[8.0, 8.0, 18.0], [24.0, 8.0, 18.0], [24.0, 24.0, 18.0], [8.0, 24.0, 18.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    masks = {
        "mandible" if lower else "maxilla_skull": bone,
        "mandibular_canal" if lower else "maxillary_sinus": vital,
    }
    if include_teeth:
        masks[f"{jaw}_teeth"] = teeth
    return RealSampleBundle(
        case_key=key,
        case_id=f"SYNTH-V269-{jaw.upper()}",
        pathway="mandible" if lower else "maxilla",
        data_kind=REAL_DATA_KIND,
        disclaimer_vi="DỮ LIỆU MẪU ẨN DANH — KHÔNG DÙNG LÂM SÀNG",
        volume_data=vol,
        volume_affine_lps=np.eye(4, dtype=float),
        meshes=[MeshData(name=f"IOS_{jaw}", vertices_lps=verts, faces=faces)],
        locks={},
        meta={
            "dims_kji": list(shape),
            "spacing_mm": [1.0, 1.0, 1.0],
            "source_kind": "synthetic",
            "meshes": [f"IOS_{jaw}"],
        },
        masks=masks,
        fdi_suggestion={"suggested_fdi": [fdi], "arch": jaw},
    )


def _graph_snap(session: shell_logic.ShellSession):
    return (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        len(session.gate.graph.log),
    )


# ---------------------------------------------------------------------------
# 1. V2-65 int FDI crash fix in shell_logic.export_draft_report + report_pdf
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("jaw,fdi_int", [("lower", 46), ("upper", 16)])
def test_export_draft_report_with_int_fdi_succeeds_across_all_three_renderers(
    jaw: str, fdi_int: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "missing_price.json"))
    session = shell_logic.ShellSession(workflow_mode="demo")
    session.load_real_bundle(_synthetic_real_demo_bundle(jaw))
    confirmed = session.confirm_real_fdi(fdi_int, "BAC-SI-TAI-MAY")
    assert confirmed == fdi_int and isinstance(session.real_fdi_confirmed, int)

    pose = EditPose((16.0, 16.0, 16.0), (0.0, 0.0, -1.0 if jaw == "lower" else 1.0), 4.0, 10.0)
    session.draft_implant_pose = pose
    snap_before = _graph_snap(session)

    # Verify section leaf produced by shell_logic.py:883 is explicitly str(fdi).
    captured_sections: list = []
    orig_render = shell_logic._render_draft_pdf

    def _spy_render(sections, case_id, target):
        captured_sections.append(sections)
        return orig_render(sections, case_id, target)

    monkeypatch.setattr(shell_logic, "_render_draft_pdf", _spy_render)

    # A. Matplotlib renderer (qt absent)
    monkeypatch.setitem(sys.modules, "qt", NS())
    out_mpl = session.export_draft_report(tmp_path / "mpl")
    assert out_mpl.is_file()
    raw_mpl = out_mpl.read_bytes()
    assert raw_mpl.startswith(b"%PDF-") and raw_mpl.rstrip().endswith(b"%%EOF")
    fdi_items = [it for it in captured_sections[-1][0]["items"] if it["label"] == "FDI đã xác nhận"]
    assert fdi_items == [{"label": "FDI đã xác nhận", "value": str(fdi_int)}]
    txt_mpl = "\n".join(extract_pdf_text_lines(raw_mpl))
    assert str(fdi_int) in txt_mpl and "DIBIX Studio" in txt_mpl

    # B. Qt QPrinter HTML renderer
    printer, doc = Mock(), Mock()
    printer.setOutputFileName.side_effect = lambda name: Path(name).write_bytes(b"%PDF-1.4\n%%EOF")
    monkeypatch.setitem(
        sys.modules,
        "qt",
        NS(QPrinter=Mock(return_value=printer), QTextDocument=lambda: doc, QFont=Mock()),
    )
    out_qt = session.export_draft_report(tmp_path / "qt")
    assert out_qt.is_file()
    html_out = doc.setHtml.call_args.args[0]
    assert f"<b>FDI đã xác nhận</b> · {fdi_int}" in html_out

    # C. Pure-Python PDF 1.4 fallback (qt absent + matplotlib absent, as in PythonSlicer)
    monkeypatch.setitem(sys.modules, "qt", NS())
    for mod_name in list(sys.modules):
        if mod_name == "matplotlib" or mod_name.startswith("matplotlib."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    out_fb = session.export_draft_report(tmp_path / "fallback")
    assert out_fb.is_file()
    raw_fb = out_fb.read_bytes()
    assert raw_fb.startswith(b"%PDF-1.4") and raw_fb.rstrip().endswith(b"%%EOF")
    txt_fb = "\n".join(extract_pdf_text_lines(raw_fb))
    assert f"FDI đã xác nhận: {fdi_int}" in txt_fb
    assert _graph_snap(session) == snap_before

    # D. Bundle without {jaw}_teeth mask still exports clean MISSING_KIT draft PDF (no uncaught RegistrationError)
    session_no_teeth = shell_logic.ShellSession(workflow_mode="demo")
    session_no_teeth.load_real_bundle(_synthetic_real_demo_bundle(jaw, include_teeth=False))
    session_no_teeth.confirm_real_fdi(fdi_int, "BAC-SI-TAI-MAY")
    session_no_teeth.draft_implant_pose = pose
    out_nt = session_no_teeth.export_draft_report(tmp_path / "no_teeth")
    assert out_nt.is_file()
    assert f"FDI đã xác nhận: {fdi_int}" in "\n".join(extract_pdf_text_lines(out_nt.read_bytes()))


def test_topbar_one_click_pdf_demo_with_confirmed_int_fdi_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_v2_65_topbar_drill_pdf_and_ortho_hook import (
        _FakeWidget,
        _fake_qt,
        _make_session,
        _make_shell_for_chrome,
    )
    from ImplantVNLib.ui import studio_chrome as chrome

    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "no_price.json"))
    session, _pose = _make_session(jaw="lower", data_kind=REAL_DATA_KIND, workflow_mode="demo")
    session.real_fdi_confirmed = 46  # exact int state that crashed in V2-65
    shell = _make_shell_for_chrome(session, tmp_path)
    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=_fake_qt())
    ctrl.sync()

    # Test both pure-Python fallback and matplotlib paths through 1-Click button
    ctrl.topbar.pdf_btn.click()
    expected = tmp_path / "report_real_lower_DRAFT.pdf"
    assert expected.is_file(), f"status={shell._status_label.text!r}"
    txt = "\n".join(extract_pdf_text_lines(expected.read_bytes()))
    assert "46" in txt


def test_report_pdf_defends_clean_non_str_leaves_in_both_renderers(tmp_path: Path) -> None:
    class _CleanMeasure:
        def __str__(self) -> str:
            return "Ø4.0 × 10.0 mm"

    uid = uuid.UUID("550e8400-e29b-41d4-a716-446655440000")
    sections = [
        {
            "title": b"M\xe1\xbb\xa5c ki\xe1\xbb\x83m tra l\xc3\xa1 phi-str",
            "notes": [46, 12.5, True, None, _CleanMeasure()],
            "items": [
                {"label": "FDI int", "value": 46},
                {"label": "Chiều dài float", "value": 12.5},
                {"label": "Đường kính Decimal", "value": Decimal("3.5")},
                {"label": "Cờ bool", "value": False},
                {"label": "Trống None", "value": None},
                {"label": b"Nh\xc3\xa3n bytes", "value": b"6efd066d3a23466b"},
                {"label": "UUID object", "value": uid},
                {"label": "Custom object", "value": _CleanMeasure()},
            ],
            "tables": [
                {
                    "title": 2026,
                    "headers": ["Bước", b"M\xc5\xa9i", "Đường kính (mm)", "Độ sâu (mm)"],
                    "col_widths": [0.15, 0.35, 0.25, 0.25],
                    "rows": [
                        [1, b"sim-P", 2.0, 12.5],
                        [2, _CleanMeasure(), 3.5, 46],
                    ],
                }
            ],
        }
    ]
    assert _normalize_fallback_text(46) == "46"
    assert _normalize_fallback_text(3.5) == "3.5"
    assert _wrap_to_em_budget(46, target_em=20.0, max_em=30.0) == ["46"]

    out_mpl = render_sections_pdf(sections, 46, tmp_path / "non_str_mpl.pdf")
    out_fb = _render_sections_pdf_pure_python(sections, 46, tmp_path / "non_str_fb.pdf")
    for out_file in (out_mpl, out_fb):
        assert out_file.is_file()
        joined = "\n".join(extract_pdf_text_lines(out_file.read_bytes()))
        for token in ("46", "12.5", "3.5", "6efd066d3a23466b", "550e8400-e29b-41d4-a716-446655440000", "sim-P"):
            assert token in joined


# ---------------------------------------------------------------------------
# 2. AUDIT-V264R P2-2: Non-str PHI leaf scanning at sections gate
# ---------------------------------------------------------------------------
class _CustomPhiObj:
    def __init__(self, text: str) -> None:
        self._text = text

    def __str__(self) -> str:
        return self._text


class _BrokenPhiObj:
    def __str__(self) -> str:
        raise RuntimeError("secret benhnhan.leak@gmail.com 0912345678")


class _StatefulToctouObj:
    def __init__(self) -> None:
        self.calls = 0

    def __str__(self) -> str:
        self.calls += 1
        return "FDI 46" if self.calls == 1 else "Liên hệ (091)234-5678"


@pytest.mark.parametrize(
    "bad_leaf,forbidden_substrings",
    [
        (912345678, ("912345678",)),
        (-912345678, ("912345678",)),
        (79099001234, ("79099001234", "790990")),
        (790990012345, ("790990012345", "790990")),
        (84912345678, ("84912345678", "912345678")),
        (8613800138000, ("8613800138000", "1380013")),
        (np.int64(912345678), ("912345678",)),
        (b"0912345678", ("0912345678", "912345678")),
        (b"benhnhan.secret@gmail.com", ("benhnhan", "gmail.com")),
        ("Gọi (028)3822-1234".encode("utf-8"), ("3822", "1234")),
        (bytearray(b"0912/345/678"), ("0912", "678")),
        (memoryview(b"079099001234"), ("079099",)),
        ("0912345678".encode("utf-16"), ("0912", "912345678")),
        (_CustomPhiObj("Liên hệ: (+84)912 345678"), ("912", "345678")),
        (_CustomPhiObj("bn.custom@clinic.vn"), ("bn.custom", "clinic.vn")),
        (Decimal("0912345678"), ("912345678",)),
        (_BrokenPhiObj(), ("benhnhan", "912345678", "gmail")),
    ],
)
def test_p2_2_non_str_phi_leaves_blocked_without_echo_or_files(
    bad_leaf, forbidden_substrings: tuple[str, ...], tmp_path: Path
) -> None:
    shapes = [
        ([{"title": "Mục", "items": [{"label": "Trường", "value": bad_leaf}]}], "IVN-SAFE-01"),
        ([{"title": "Mục", "notes": [bad_leaf], "items": []}], "IVN-SAFE-01"),
        (
            [
                {
                    "title": "Mục",
                    "items": [],
                    "tables": [
                        {
                            "title": "Bảng",
                            "headers": ["Cột 1", "Cột 2"],
                            "col_widths": [0.4, 0.6],
                            "rows": [["OK", bad_leaf]],
                        }
                    ],
                }
            ],
            "IVN-SAFE-01",
        ),
        ([{"title": "Mục", "items": [{"label": "K", "value": "V"}]}], bad_leaf),
    ]
    for idx, (sections, cid) in enumerate(shapes):
        for fn_idx, fn in enumerate(
            (
                lambda s=sections, c=cid, p=tmp_path / f"m_{idx}.pdf": render_sections_pdf(s, c, p),
                lambda s=sections, c=cid, p=tmp_path / f"f_{idx}.pdf": _render_sections_pdf_pure_python(s, c, p),
            )
        ):
            with pytest.raises(ReportPDFError) as excinfo:
                fn()
            msg = str(excinfo.value)
            cause_msg = str(excinfo.value.__cause__ or "")
            for secret in forbidden_substrings:
                assert secret not in msg, f"Leaked {secret!r} in error {msg!r} (fn={fn_idx})"
                assert secret not in cause_msg, f"Leaked {secret!r} in __cause__ {cause_msg!r}"
    assert list(tmp_path.iterdir()) == []


def test_p2_2_stateful_toctou_str_and_qt_draft_gate_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stateful __str__ returning clean text on scan #1 and PHI on render #2 must still fail closed.
    for idx, renderer in enumerate(
        (
            lambda s, p: render_sections_pdf(s, "IVN-1", p),
            lambda s, p: _render_sections_pdf_pure_python(s, "IVN-1", p),
        )
    ):
        sec = [{"title": "T", "items": [{"label": "L", "value": _StatefulToctouObj()}]}]
        with pytest.raises(ReportPDFError) as excinfo:
            renderer(sec, tmp_path / f"toctou_{idx}.pdf")
        assert "234-5678" not in str(excinfo.value)

    # Qt QPrinter draft path also rejects non-str PHI leaves before creating any PDF.
    printer, doc = Mock(), Mock()
    printer.setOutputFileName.side_effect = lambda name: Path(name).write_bytes(b"%PDF-1.4\n%%EOF")
    monkeypatch.setitem(
        sys.modules,
        "qt",
        NS(QPrinter=Mock(return_value=printer), QTextDocument=lambda: doc, QFont=Mock()),
    )
    with pytest.raises(ReportPDFError) as excinfo:
        shell_logic._render_draft_pdf(
            [{"title": "T", "items": [{"label": "SĐT", "value": 912345678}]}],
            "IVN-1",
            tmp_path / "qt_blocked.pdf",
        )
    assert "912345678" not in str(excinfo.value)
    assert list(tmp_path.iterdir()) == []


def test_p2_2_case_data_valid_large_integers_not_falsely_blocked(tmp_path: Path) -> None:
    case = _make_approved_case()
    # 9- and 10-digit VND cost integers inside case_data are valid clinical cost numbers, not PHI!
    bump = 150_000_000
    comp0 = case["cost"]["components"][0]
    comp0["unit_price_vnd"] += bump
    comp0["subtotal_vnd"] += bump
    case["cost"]["total_vnd"] += bump
    case["cost"]["budget_vnd"] = 1_250_000_000
    case["cost"]["within_budget"] = True
    report_pdf._reject_phi_values(case)
    out = generate_report_pdf(case, tmp_path / "valid_cost.pdf")
    assert out.is_file()


# ---------------------------------------------------------------------------
# 3. AUDIT-V264R P2-1: Tight parens, mixed space/dot, and '/' phone variants + 0 FP
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "phone_text",
    [
        "(028)3822-1234",
        "(091)234-5678",
        "(+84)912 345678",
        "(+1)415-555-2671",
        "+84 912.345.678",
        "0912 345.678",
        "0912/345/678",
        "(028)38221234",
        "(091)234.5678",
        "(091)234/5678",
        "(+84)912.345.678",
        "(+84)912/345/678",
        "(+84)912345678",
        "(+1)(415)555-2671",
        "+1 (415)555-2671",
        "+84 912 345.678",
        "+84/912/345/678",
        "+84 912/345/678",
        "028/3822/1234",
        "0912.345 678",
        "（０２８）３８２２－１２３４",
        "０９１２／３４５／６７８",
        "(091)\u200b234-5678",
    ],
)
def test_p2_1_tight_parens_mixed_dot_and_slash_phones_blocked(phone_text: str) -> None:
    assert report_pdf._phi_value_kind(phone_text) == "số điện thoại", phone_text
    assert report_pdf._phi_value_kind(f"Liên hệ bác sĩ / hồ sơ: {phone_text} ngay") == "số điện thoại"


@pytest.mark.parametrize(
    "safe_text",
    [
        "width@4.0mm",
        "depth@3.5mm",
        "node@1.0.2",
        "+12.345 67.890",
        "+12 34.567 89.012",
        "+12 345.678",
        "+12.345/67.890",
        "-12.345 45.678 7.9",
        "1.250.000.000 VND",
        "150.000.000 VND",
        "2.25.329800735698586629295641978511506172918",
        "2.25.1234567890",
        "1.2.826.0.1.3680043.8.498.10001",
        "2026-12-16",
        "2026-12-16T08:38:27.123456789+07:00",
        "2026/12/16 08:38:27",
        "16/12/2026 08:38:27",
        "05/12/2026 08:38:27",
        "0/60000",
        "0/10000000",
        "0.25/0.30/0.35",
        "Trang 1/12",
        "202612160838",
        "20261216083827",
        "0912345678901234",  # 16-digit pure numeric sha256[:16] slice
    ],
)
def test_p2_1_technical_values_have_zero_false_positives(safe_text: str) -> None:
    assert report_pdf._phi_value_kind(safe_text) is None, safe_text
    _reject_phi_in_sections([{"title": "T", "items": [{"label": "K", "value": safe_text}]}], "IVN-1")


def test_p2_1_zero_false_positive_on_60k_sha256_60k_sha16_and_15k_uuid() -> None:
    bad: list[str] = []
    for i in range(60_000):
        h = hashlib.sha256(f"v269-probe-{i}".encode("utf-8")).hexdigest()
        if report_pdf._phi_value_kind(h) is not None or report_pdf._phi_value_kind(f"last_hash={h}") is not None:
            bad.append(h)
        h16 = h[:16]
        if (
            report_pdf._phi_value_kind(h16) is not None
            or report_pdf._phi_value_kind(f"source_sha256_16={h16}") is not None
        ):
            bad.append(h16)
    rng = random.Random(20261216)
    for _ in range(15_000):
        u = str(uuid.UUID(int=rng.getrandbits(128), version=4))
        if report_pdf._phi_value_kind(u) is not None or report_pdf._phi_value_kind(u.upper()) is not None:
            bad.append(u)
    assert report_pdf._phi_value_kind("550e8400-e29b-41d4-a716-091234567890") is None
    assert not bad, f"{len(bad)} false positives: {bad[:5]}"


# ---------------------------------------------------------------------------
# 4. AUDIT-V266 P2-3: Zero RuntimeWarning on overflowing landmarks in guide_window
# ---------------------------------------------------------------------------
def _base_curve(**overrides) -> gw.GingivalCurve:
    b = np.array([[x, 5.0, 0.0] for x in range(0, 40, 5)], dtype=float)
    l = np.array([[x, -5.0, 0.0] for x in range(0, 40, 5)], dtype=float)
    params = dict(
        fdi=[14, 15, 16, 17, 18, 18, 18, 18],
        buccal_lps=b,
        lingual_lps=l,
        site_fdi=16,
        mesial_teeth=1,
        distal_teeth=1,
        buccal_margin_mm=1.0,
        lingual_margin_mm=1.0,
        smoothing=0.25,
    )
    params.update(overrides)
    return gw.GingivalCurve(**params)


@pytest.mark.parametrize(
    "curve_kwargs,direction",
    [
        ({"buccal_lps": np.full((8, 3), 1e308), "lingual_lps": np.full((8, 3), -1e308)}, [0.0, 0.0, 1.0]),
        ({"buccal_lps": np.full((8, 3), -1e308), "lingual_lps": np.full((8, 3), 1e308)}, [0.0, 0.0, 1.0]),
        ({"buccal_lps": np.full((8, 3), 1e200), "lingual_lps": np.full((8, 3), -1e200)}, [0.0, 0.0, 1.0]),
        (
            {
                "buccal_lps": np.array([[i * 1e155, 5.0, 0.0] for i in range(8)], dtype=float),
                "lingual_lps": np.array([[i * 1e155, -5.0, 0.0] for i in range(8)], dtype=float),
            },
            [0.0, 0.0, 1.0],
        ),
        ({"buccal_margin_mm": 1e308}, [0.0, 0.0, 1.0]),
        ({"lingual_margin_mm": 1e308}, [0.0, 0.0, 1.0]),
        ({}, [1e308, 1e308, 1e308]),
    ],
)
def test_p2_3_suggest_guide_curve_overflow_emits_zero_warnings_and_fails_closed(
    curve_kwargs: dict, direction: list[float]
) -> None:
    curve = _base_curve(**curve_kwargs)
    for fn in (gw.suggest_guide_curve, gw._suggest_guide_curve):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(gw.GuideWindowError):
                fn(curve, insertion_direction=direction)
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert runtime_warns == [], f"{fn.__name__} emitted RuntimeWarning: {runtime_warns}"


def test_p2_3_suggest_guide_curve_valid_se3_poses_remain_exact_and_warning_free() -> None:
    curve0 = _base_curve(smoothing=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ring0, info0 = gw.suggest_guide_curve(curve0, insertion_direction=[0.0, 0.0, 1.0])
    assert caught == []
    assert info0["status"] == "ESTIMATED" and ring0.shape[1] == 3

    # SE(3) rigid invariance across rotations & large clinical translations (±500 mm)
    theta = 0.63
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    shift = np.array([350.0, -420.0, 185.0], dtype=float)
    curve_se3 = _base_curve(
        smoothing=0.0,
        buccal_lps=curve0.buccal_lps @ rot.T + shift,
        lingual_lps=curve0.lingual_lps @ rot.T + shift,
    )
    with warnings.catch_warnings(record=True) as caught_se3:
        warnings.simplefilter("always")
        ring_se3, _ = gw.suggest_guide_curve(curve_se3, insertion_direction=(np.array([0.0, 0.0, 1.0]) @ rot.T))
    assert caught_se3 == []
    np.testing.assert_allclose(ring_se3, ring0 @ rot.T + shift, atol=1e-11, rtol=0.0)

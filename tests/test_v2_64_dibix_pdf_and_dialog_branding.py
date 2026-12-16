"""V2-64 — DIBIX Studio (DITHABI) end-user branding on PDF/dialogs + PHI value scan (P2-1).

100% SYNTHETIC data. Technical identifiers (``ivn/``, ``slicer.modules.implantvn``,
``.ivnsess``) must remain untouched.
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR), str(Path(__file__).parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_report_pdf import _extract_pdf_text_lines, _make_approved_case  # noqa: E402

import ivn.report_pdf as report_pdf  # noqa: E402
from ImplantVNLib.logic import shell_logic  # noqa: E402
from ImplantVNLib.ui.session_panel import SessionPanel  # noqa: E402
from ImplantVNLib.logic.session_state import SESSION_SUFFIX  # noqa: E402
from ivn.explain import render_template_explanation  # noqa: E402
from ivn.report_pdf import ReportPDFError, build_report_sections, generate_report_pdf  # noqa: E402

BANNER = "HỒ SƠ CA DIBIX STUDIO — BÁO CÁO HỖ TRỢ QUYẾT ĐỊNH"
OLD_BANNER_RE = re.compile(r"implantvn", re.IGNORECASE)


def _joined(lines: list[str]) -> str:
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 1. Branding
# --------------------------------------------------------------------------- #
def test_official_pdf_carries_dibix_brand_and_no_implantvn(tmp_path: Path):
    out = generate_report_pdf(_make_approved_case(), tmp_path / "official.pdf")
    data = out.read_bytes()
    text = _joined(_extract_pdf_text_lines(data))
    assert BANNER in text
    assert "DIBIX Studio | " in text  # footer / running header
    assert not OLD_BANNER_RE.search(text)
    # /Title and /Creator metadata (UTF-16BE or ASCII) are rebranded as well
    assert "DIBIX Studio".encode("utf-16-be") in data or b"DIBIX Studio" in data
    assert "ImplantVN".encode("utf-16-be") not in data and b"ImplantVN" not in data


def test_pure_python_fallback_pdf_carries_dibix_brand(tmp_path: Path, monkeypatch):
    for mod_name in list(sys.modules):
        if mod_name == "matplotlib" or mod_name.startswith("matplotlib."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    sections = build_report_sections(_make_approved_case())
    out = report_pdf.render_sections_pdf(
        sections, "IVN-SYNTH-PDF-001", tmp_path / "fb.pdf", allow_fallback=True
    )
    data = out.read_bytes()
    text = _joined(report_pdf.extract_pdf_text_lines(data))
    assert "DIBIX STUDIO" in text.upper()
    assert "DIBIX Studio | IVN-SYNTH-PDF-001 | " in text
    assert b"DIBIX Studio (DITHABI)" in data  # /Creator literal
    assert not OLD_BANNER_RE.search(text)
    assert b"ImplantVN" not in data and "ImplantVN".encode("utf-16-be").hex().upper().encode() not in data


def test_qt_draft_pdf_html_heading_is_dibix(tmp_path: Path, monkeypatch):
    printer, doc = Mock(), Mock()
    printer.setOutputFileName.side_effect = lambda name: Path(name).write_bytes(b"%PDF-1.4\n%%EOF")
    monkeypatch.setitem(
        sys.modules,
        "qt",
        NS(QPrinter=Mock(return_value=printer), QTextDocument=lambda: doc, QFont=Mock()),
    )
    shell_logic._render_draft_pdf(
        [{"title": "T", "items": [{"label": "K", "value": "V"}]}], "IVN-1", tmp_path / "draft.pdf"
    )
    html_text = doc.setHtml.call_args.args[0]
    assert "DIBIX Studio · Báo cáo ca mẫu" in html_text
    assert not OLD_BANNER_RE.search(html_text)


def test_explain_title_is_dibix_and_without_implantvn():
    text = render_template_explanation(_make_approved_case())
    assert "Tóm tắt hỗ trợ quyết định lâm sàng (DIBIX Studio)" in text
    assert not OLD_BANNER_RE.search(text)


def test_session_dialog_filter_branded_but_suffix_preserved(monkeypatch):
    captured: dict[str, str] = {}

    def _fake_dialog(_parent, _title, _dir, flt):
        captured["filter"] = flt
        return ""

    for name in ("getSaveFileName", "getOpenFileName"):
        captured.clear()
        fake_qt = NS(QFileDialog=NS(getSaveFileName=_fake_dialog, getOpenFileName=_fake_dialog))
        monkeypatch.setitem(sys.modules, "qt", fake_qt)
        SessionPanel._file_dialog(NS(widget=None), saving=(name == "getSaveFileName"))
        assert captured["filter"] == f"Phiên DIBIX Studio (*{SESSION_SUFFIX})"
    assert SESSION_SUFFIX == ".ivnsess.json"
    assert not OLD_BANNER_RE.search(captured["filter"].replace(SESSION_SUFFIX, ""))


def test_slicer_module_title_rebranded_technical_ids_intact():
    src = (_EXT_DIR / "ImplantVN.py").read_text(encoding="utf-8")
    assert 'self.parent.title = _("DIBIX Implant")' in src
    assert "class ImplantVN(ScriptedLoadableModule):" in src
    assert 'self.parent.title = _("ImplantVN")' not in src
    assert (_REPO_ROOT / "ivn" / "__init__.py").is_file()


# --------------------------------------------------------------------------- #
# 2. PHI value scan (P2-1)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "field, value, kind",
    [
        ("approved_by", "BS A 0912345678", "số điện thoại"),
        ("approved_by", "BS B +84912345678", "số điện thoại"),
        ("note", "Gọi 0912 345 678 để xác nhận", "số điện thoại"),
        ("note", "CCCD 079099001234", "CCCD"),
        ("note", "CMND 012345678", "CCCD"),
        ("note", "benhnhan@gmail.com", "email"),
        ("approved_by", "bs.nguyen@clinic.vn", "email"),
    ],
)
def test_phi_values_fail_closed_without_echo_and_without_pdf(tmp_path: Path, field, value, kind):
    case = _make_approved_case()
    case["clinician_approval"][field] = value
    out = tmp_path / "phi.pdf"
    with pytest.raises(ReportPDFError) as excinfo:
        generate_report_pdf(case, out)
    msg = str(excinfo.value)
    assert kind in msg
    assert f"clinician_approval.{field}" in msg
    for token in re.findall(r"[0-9@+]\S{5,}", value):
        assert token not in msg
    assert "@" not in msg
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []  # not even a temp file
    with pytest.raises(ReportPDFError):
        build_report_sections(case)


@pytest.mark.parametrize("value", ["bs@x.vn", "Gọi 0912.345.678", "ID 123456789012"])
def test_phi_scan_covers_notes_and_bone_note_and_config_approver(value):
    base = _make_approved_case()
    for mutate in (
        lambda c: c.__setitem__("notes", [value]),
        lambda c: c["bone_quality"].__setitem__("note", value),
        lambda c: c["decision"].__setitem__("config_approved_by", value),
    ):
        case = copy.deepcopy(base)
        mutate(case)
        with pytest.raises(ReportPDFError) as excinfo:
            report_pdf._reject_phi_values(case)
        assert value not in str(excinfo.value)


def test_clean_values_pass_phi_scan_and_render(tmp_path: Path):
    case = _make_approved_case()
    sha = "ab12" * 16
    assert len(sha) == 64
    case["clinician_approval"]["approved_by"] = "dr_local_01"
    case["clinician_approval"]["approved_at"] = "2026-12-16T08:38:27+07:00"
    case["clinician_approval"]["note"] = f"Đã rà soát, offset 4.0 mm, ngày 2026-12-16, manifest {sha}"
    case["case_id"] = "IVN-R46-2026"
    report_pdf._reject_phi_values(case)  # must not raise
    out = generate_report_pdf(case, tmp_path / "clean.pdf")
    assert out.is_file()
    for ok in ("Dr. Test", "BS. Nguyen", "LOCAL_CLINICIAN_ID", "dr_local_01", "case_r46_2026"):
        assert report_pdf._phi_value_kind(ok) is None
    # compact 14-digit timestamp and long hex are not 9–12 digit ids
    assert report_pdf._phi_value_kind("20261216083827") is None
    assert report_pdf._phi_value_kind(sha) is None
    assert report_pdf._phi_value_kind("0123456789abcdef" * 4) is None
    assert report_pdf._phi_value_kind("1.500.000 VND; 4.0 mm; 2026-12-16") is None


def test_case_id_technical_digits_not_blocked_but_phone_in_case_id_is():
    assert report_pdf._phi_value_kind("IVN-202612160838", allow_id_number=False) is None
    assert report_pdf._phi_value_kind("IVN-0912345678", allow_id_number=False) == "số điện thoại"


def test_docstring_states_trust_boundary_honestly():
    doc = report_pdf.__doc__ or ""
    assert "tamper-evidence" in doc
    assert "KHÔNG phải HMAC" in doc
    assert "ReviewGraph" in doc and "render_sections_pdf" in doc

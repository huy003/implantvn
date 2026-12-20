"""V2-64 — DIBIX Studio (DITHABI) end-user branding on PDF/dialogs + PHI value scan (P2-1).

100% SYNTHETIC data. Technical identifiers (``ivn/``, ``slicer.modules.implantvn``,
``.ivnsess``) must remain untouched.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import uuid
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


def test_session_dialog_filter_branded_but_suffix_preserved(monkeypatch, tmp_path):
    captured: dict[str, str] = {}
    panel = object.__new__(SessionPanel)
    panel.widget = None
    panel._default_dir_provider = lambda: tmp_path

    def _fake_dialog(_parent, _title, _dir, flt):
        assert _dir == str(tmp_path)
        captured["filter"] = flt
        return ""

    for name in ("getSaveFileName", "getOpenFileName"):
        captured.clear()
        fake_qt = NS(QFileDialog=NS(getSaveFileName=_fake_dialog, getOpenFileName=_fake_dialog))
        monkeypatch.setitem(sys.modules, "qt", fake_qt)
        panel._file_dialog(saving=(name == "getSaveFileName"))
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
# 2. PHI value scan (P2-1 + AUDIT-V264 P1-1..P1-4, P2-1)
# --------------------------------------------------------------------------- #
PHI_PAYLOADS = ("benhnhan.secret@gmail.com", "0912345678", "079099001234")


def _assert_no_echo(msg: str, value: str) -> None:
    assert value not in msg
    for token in re.findall(r"[A-Za-z0-9.+@_-]{5,}", value):
        assert token not in msg
    assert "@" not in msg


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
    _assert_no_echo(msg, value)
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []  # not even a temp file
    with pytest.raises(ReportPDFError):
        build_report_sections(case)


# P1-1: 9 trường schema bị sót + các trường đã có, mỗi payload phải bị chặn end-to-end.
def _set_path(case, path, value):
    cur = case
    for part in path[:-1]:
        cur = cur[part]
    cur[path[-1]] = value


_NINE_FIELDS = [
    ("bone_quality", "evaluated_by"),
    ("augmentation", "note"),
    ("decision", "selected_by"),
    ("report_id",),
    ("measurements", 0, "id"),
    ("measurements", 0, "type"),
    ("cost", "components", 0, "item"),
    ("options", 0, "metrics", "clearance_canal_mm"),  # chuỗi thay số: vẫn phải bị quét
    ("clinician_approval", "approved_by"),
    ("clinician_approval", "note"),
    ("bone_quality", "cortical"),
    ("decision", "config_approved_by"),
    ("notes",),
    ("decision", "constraints", 0, "source"),
    ("qc", "registration_stability", "reasons"),
]


@pytest.mark.parametrize("path", _NINE_FIELDS, ids=lambda p: ".".join(map(str, p)))
@pytest.mark.parametrize("payload", PHI_PAYLOADS)
def test_p1_1_every_text_field_recursively_scanned(tmp_path: Path, path, payload):
    case = _make_approved_case()
    if path[0] == "decision" and path[1] == "constraints":
        case["decision"]["constraints"] = [{"source": "ok"}]
    if path[0] == "qc" and path[1] == "registration_stability":
        case["qc"]["registration_stability"] = {"reasons": ["ok"]}
    leaf = ["ghi chú an toàn", payload] if path[-1] == "reasons" else payload
    _set_path(case, path, leaf)
    out = tmp_path / "p11.pdf"
    with pytest.raises(ReportPDFError) as excinfo:
        generate_report_pdf(case, out)
    _assert_no_echo(str(excinfo.value), payload)
    assert not out.exists() and list(tmp_path.iterdir()) == []


def test_p1_1_nested_dict_and_keys_are_scanned_without_echo():
    with pytest.raises(ReportPDFError):
        report_pdf._reject_phi_values({"a": {"b": [{"c": "bn@gmail.com"}]}})
    with pytest.raises(ReportPDFError) as excinfo:
        report_pdf._reject_phi_values({"benhnhan.secret@gmail.com": 1})
    _assert_no_echo(str(excinfo.value), "benhnhan.secret@gmail.com")
    deep: dict = {}
    cur = deep
    for _ in range(60):
        cur["k"] = {}
        cur = cur["k"]
    with pytest.raises(ReportPDFError):
        report_pdf._reject_phi_values(deep)  # lồng quá sâu -> fail closed, không RecursionError
    # set container trong sections + top-level non-dict case_data + tham số drill_protocol_* không echo
    with pytest.raises(ReportPDFError) as exc_set:
        report_pdf.render_sections_pdf(
            [{"id": "s", "title": "T", "notes": {"benhnhan.secret@gmail.com"}, "items": [], "tables": []}],
            "IVN-SYNTH-001",
            Path("/nonexistent/out.pdf"),
        )
    _assert_no_echo(str(exc_set.value), "benhnhan.secret@gmail.com")
    with pytest.raises(ReportPDFError) as exc_list:
        build_report_sections(["benhnhan.secret@gmail.com"])  # type: ignore[arg-type]
    _assert_no_echo(str(exc_list.value), "benhnhan.secret@gmail.com")
    with pytest.raises(ReportPDFError) as exc_drill:
        build_report_sections(_make_approved_case(), drill_protocol_status_code="benhnhan.secret@gmail.com")
    _assert_no_echo(str(exc_drill.value), "benhnhan.secret@gmail.com")


def test_p1_1_narrative_email_without_digits_is_blocked(tmp_path: Path):
    out = tmp_path / "narr.pdf"
    text = "Bác sĩ liên hệ benhnhan.secret@gmail.com để xác nhận kế hoạch."
    with pytest.raises(ReportPDFError) as excinfo:
        generate_report_pdf(_make_approved_case(), out, narrative_text=text)
    _assert_no_echo(str(excinfo.value), "benhnhan.secret@gmail.com")
    assert not out.exists() and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize(
    "where, value",
    [
        ("item", "benhnhan.secret@gmail.com"),
        ("item", "Gọi 0912345678"),
        ("note", "CCCD 079099001234"),
        ("table", "+84 912 345 678"),
        ("title", "bn@clinic.vn"),
        ("case_id", "IVN-0912345678"),
        ("case_id", "benhnhan.secret@gmail.com"),
    ],
)
def test_p1_1_render_sections_pdf_production_gate(tmp_path: Path, monkeypatch, fallback, where, value):
    if fallback:
        for mod_name in list(sys.modules):
            if mod_name == "matplotlib" or mod_name.startswith("matplotlib."):
                monkeypatch.setitem(sys.modules, mod_name, None)
        monkeypatch.setitem(sys.modules, "matplotlib", None)
    section = {
        "id": "x",
        "title": "Mục",
        "notes": ["ghi chú"],
        "items": [{"label": "Bác sĩ", "value": "dr_local_01"}],
        "tables": [{"title": "T", "headers": ["a"], "rows": [["1"]]}],
    }
    case_id = "IVN-SYNTH-001"
    if where == "item":
        section["items"][0]["value"] = value
    elif where == "note":
        section["notes"] = [value]
    elif where == "table":
        section["tables"][0]["rows"] = [[value]]
    elif where == "title":
        section["title"] = value
    else:
        case_id = value
    out = tmp_path / "sections.pdf"
    with pytest.raises(ReportPDFError) as excinfo:
        report_pdf.render_sections_pdf([section], case_id, out, allow_fallback=fallback)
    _assert_no_echo(str(excinfo.value), value)
    assert not out.exists() and list(tmp_path.iterdir()) == []
    with pytest.raises(ReportPDFError):
        report_pdf._render_sections_pdf_pure_python([section], case_id, out)
    assert not out.exists() and list(tmp_path.iterdir()) == []


def test_p1_1_render_sections_pdf_accepts_ekb_hash_uuid_and_dicom_uid(tmp_path: Path):
    sha = hashlib.sha256(b"case-110").hexdigest()
    sections = [
        {
            "id": "ekb",
            "title": "EKB",
            "notes": [f"last_hash={sha}", "uuid 550e8400-e29b-41d4-a716-446655440000"],
            "items": [{"label": "cbct", "value": "1.2.826.0.1.3680043.8.498.10001"}],
            "tables": [{"title": "t", "headers": ["h"], "col_widths": [1.0], "rows": [[sha], ["2026-12-16 08:38"]]}],
        }
    ]
    out = report_pdf.render_sections_pdf(sections, "IVN-202612160838", tmp_path / "ok.pdf")
    assert out.is_file()
    out_fb = report_pdf._render_sections_pdf_pure_python(sections, "IVN-202612160838", tmp_path / "ok_fb.pdf")
    assert out_fb.is_file()


# P1-2: 0 false-positive trên SHA-256 và UUID.
def test_p1_2_no_false_positive_on_100k_sha256_and_10k_uuid():
    bad = []
    specials = [hashlib.sha256(b"case-110").hexdigest(), hashlib.sha256(b"861").hexdigest()]
    for h in specials:
        if report_pdf._phi_value_kind(h) or report_pdf._phi_value_kind(f"last_hash={h}"):
            bad.append(h)
    for i in range(100_000):
        h = hashlib.sha256(str(i).encode()).hexdigest()
        if report_pdf._phi_value_kind(f"last_hash={h}") is not None:
            bad.append(h)
        if report_pdf._phi_value_kind(h[:16]) is not None:  # sha256[:16] ở real_plan.py:517
            bad.append(h[:16])
    assert not bad, f"{len(bad)} sha256/sha256[:16] bị chặn nhầm"
    rng = random.Random(264)
    for _ in range(10_000):
        u = str(uuid.UUID(int=rng.getrandbits(128), version=4))
        if report_pdf._phi_value_kind(u) is not None or report_pdf._phi_value_kind(u.upper()) is not None:
            bad.append(u)
    assert report_pdf._phi_value_kind("550e8400-e29b-41d4-a716-446655440000") is None
    assert not bad, f"{len(bad)} sha256/uuid bị chặn nhầm"


# P1-3: biến thể SĐT / CCCD / Unicode.
@pytest.mark.parametrize(
    "value",
    [
        "+84 912 345 678", "+84-912-345-678", "(+84) 912 345 678", "+84912345678",
        "+84 912 345678", "+84 912345678", "+84.912.345.678", "+84 (0) 912 345 678",
        "090 1234 567", "0912 345678", "0912-345678", "0912 34 56 78", "0912.345.678",
        "028 3822 1234", "(028) 3822-1234",
        "0912–345–678", "0912—345—678", "0912\u2212345\u2212678",
        "0912\u200b345678", "0912\u200b 345 678",
        "+1-415-555-2671", "+1 (415) 555-2671", "+44 20 7946 0958", "+81 3-1234-5678",
        "+14155552671", "+8613800138000",
        "０９１２３４５６７８",  # full-width digits (NFKC)
    ],
)
def test_p1_3_phone_variants_blocked(value):
    assert report_pdf._phi_value_kind(value) == "số điện thoại", value


@pytest.mark.parametrize(
    "value",
    [
        "CCCD079099001234", "CMND012345678", "id079099001234", "079099001234a",
        "079099\u200b001234", "079099001234", "079 099 001 234", "012-345-678",
    ],
)
def test_p1_3_id_number_variants_blocked(value):
    assert report_pdf._phi_value_kind(value) is not None, value


@pytest.mark.parametrize(
    "value",
    [
        "4.0 mm", "Ø4.0 x 10.0 mm", "TRE 0.28 mm", "[0.0, 0.0, -31.0]", "-12.345 45.678 7.9",
        "+12.345 67.890", "1.0912345678", "1.2345678901", "1.250.000.000 VND",
        "2026-12-16", "2026-12-16T08:38:27+07:00", "2026-12-05T03:30:00Z", "16/12/2026 08:38",
        "1.2.826.0.1.3680043.8.498.10001", "1.500.000 VND", "v1.2.3", "version 0.1.0",
        "IVN-202612160838", "IVN-SYNTH-PDF-001", "20261216083827", "FDI 46",
        "dr_local_01", "Dr. Test", "BS. Nguyen", "LOCAL_CLINICIAN_ID", "case_r46_2026",
        "width@4.0mm", "depth@3.5mm", "node@1.0.2",
        "550e8400-e29b-41d4-a716-446655440000", "ab12" * 16, "0123456789abcdef" * 4,
        "Đã rà soát đầy đủ cấu trúc giải phẫu.",
    ],
)
def test_p1_3_technical_values_not_blocked(value):
    assert report_pdf._phi_value_kind(value) is None, value


# P1-4: chạy TRƯỚC validate_case -> không echo PHI ở case_id.
@pytest.mark.parametrize("bad_id", ["benhnhan.secret@gmail.com", "+84912345678", "IVN-0912345678"])
def test_p1_4_case_id_phi_blocked_before_schema_without_echo(tmp_path: Path, bad_id):
    case = _make_approved_case()
    case["case_id"] = bad_id
    out = tmp_path / "id.pdf"
    for call in (
        lambda: generate_report_pdf(case, out),
        lambda: build_report_sections(case),
    ):
        with pytest.raises(ReportPDFError) as excinfo:
            call()
        msg = str(excinfo.value)
        _assert_no_echo(msg, bad_id)
        assert "benhnhan" not in msg and "912345678" not in msg
        assert "phải là mã ca ẩn danh" not in msg  # thông báo schema (có echo) không được chạy trước
    assert list(tmp_path.iterdir()) == []


def test_p1_4_from_file_does_not_echo_phi_from_schema_error(tmp_path: Path):
    case = _make_approved_case()
    case["case_id"] = "benhnhan.secret@gmail.com"
    src = tmp_path / "case.json"
    src.write_text(json.dumps(case), encoding="utf-8")
    out = tmp_path / "out" / "r.pdf"
    with pytest.raises(ReportPDFError) as excinfo:
        report_pdf.generate_report_pdf_from_file(src, out)
    _assert_no_echo(str(excinfo.value), "benhnhan.secret@gmail.com")
    assert not out.exists()


# P2-1: email regex đòi TLD chữ + chữ cái ở domain; test schema-hợp lệ cho notes.
@pytest.mark.parametrize(
    "value, blocked",
    [
        ("width@4.0mm", False), ("depth@3.5mm", False), ("node@1.0.2", False), ("x@4.com", False),
        ("bn@gmail.com", True), ("a.b+c@sub.clinic.vn", True), ("benhnhan.secret@gmail.com.", True),
    ],
)
def test_p2_1_email_regex_precision(value, blocked):
    assert (report_pdf._phi_value_kind(value) == "email") is blocked


@pytest.mark.parametrize("value", ["bs@x.vn", "Gọi 0912.345.678", "ID 123456789012"])
def test_notes_string_schema_shape_scanned_and_bone_and_config_approver(value):
    base = _make_approved_case()
    for mutate in (
        lambda c: c.__setitem__("notes", value),  # schema: notes là string | null
        lambda c: c["bone_quality"].__setitem__("note", value),
        lambda c: c["decision"].__setitem__("config_approved_by", value),
    ):
        case = copy.deepcopy(base)
        mutate(case)
        with pytest.raises(ReportPDFError) as excinfo:
            report_pdf._reject_phi_values(case)
        assert value not in str(excinfo.value)


def test_clean_case_still_renders_with_hash_notes(tmp_path: Path):
    case = _make_approved_case()
    sha = hashlib.sha256(b"case-110").hexdigest()
    case["clinician_approval"]["approved_by"] = "dr_local_01"
    case["clinician_approval"]["approved_at"] = "2026-12-16T08:38:27+07:00"
    case["clinician_approval"]["note"] = f"Đã rà soát, offset 4.0 mm, ngày 2026-12-16, last_hash={sha}"
    case["case_id"] = "IVN-R46-2026"
    report_pdf._reject_phi_values(case)  # must not raise
    out = generate_report_pdf(case, tmp_path / "clean.pdf")
    assert out.is_file()


def test_docstring_states_trust_boundary_honestly():
    doc = report_pdf.__doc__ or ""
    assert "tamper-evidence" in doc
    assert "KHÔNG phải HMAC" in doc
    assert "ReviewGraph" in doc and "render_sections_pdf" in doc

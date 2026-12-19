"""Tests for S3-CAT-4: clean-room PDF page text extractor and .gitignore safeguards.

All fixtures are 100% synthetic minimal valid %PDF-1.4 files generated inside ``tmp_path``.
Zero real vendor PDFs, zero vendor names/specs, and zero PHI are stored in this test module.
"""
from __future__ import annotations

import ast
import copy
import fnmatch
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
import zlib

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import extract_pdf_text_pages as extractor  # noqa: E402
import import_vendor_catalog as importer  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal valid synthetic %PDF-1.4 builders
# ---------------------------------------------------------------------------

def _assemble_pdf(objects: List[bytes]) -> bytes:
    """Assemble 1-indexed indirect PDF objects into a valid %PDF-1.4 byte buffer."""
    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: List[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(body)
        if not body.endswith(b"\n"):
            buf.extend(b"\n")
        buf.extend(b"endobj\n")

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


def _stream_obj(content: bytes, *, compress: bool = False) -> bytes:
    if compress:
        raw = zlib.compress(content)
        header = f"<< /Length {len(raw)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
        return header + raw + b"\nendstream"
    header = f"<< /Length {len(content)} >>\nstream\n".encode("ascii")
    return header + content + b"\nendstream"


def _build_two_page_synthetic_pdf(
    path: Path,
    *,
    compress: bool = False,
    with_tounicode: bool = False,
    cross_backend_ascii: bool = False,
) -> Tuple[Path, str, int]:
    """Create a valid 2-page synthetic %PDF-1.4 file with optional FlateDecode and ToUnicode."""
    pages_dict = b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /MediaBox [0 0 612 792] >>"
    if with_tounicode:
        # Map 2-byte glyph codes <0001> -> 'A', <0002> -> 'B', <0003> -> '4', <0004> -> '.', <0005> -> '5'
        cmap = (
            b"/CIDInit /ProcSet findresource begin\n"
            b"12 dict begin\n"
            b"begincmap\n"
            b"1 beginbfchar\n"
            b"<0001> <0041>\n"
            b"endbfchar\n"
            b"1 beginbfrange\n"
            b"<0002> <0005> [<0042> <0034> <002E> <0035>]\n"
            b"endbfrange\n"
            b"endcmap\n"
        )
        p1_stream = b"BT /F1 12 Tf 72 720 Td <00010002000300040005> Tj ET"
        p2_stream = b"BT /F1 12 Tf 72 720 Td (Page two \\(plain\\)) Tj ET"
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            pages_dict,
            b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>",
            b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>",
            b"<< /Type /Font /Subtype /Type0 /BaseFont /SyntheticFont /ToUnicode 8 0 R >>",
            _stream_obj(p1_stream, compress=compress),
            _stream_obj(p2_stream, compress=compress),
            _stream_obj(cmap, compress=compress),
        ]
    elif cross_backend_ascii:
        # Standard Type1 Helvetica + WinAnsiEncoding + MediaBox: decodable identically by
        # Quartz PDFKit, pypdf, pdftotext, and the pure-Python stream parser.
        p1_stream = (
            b"BT /F1 12 Tf 72 720 Td (Alpha Spec 4.2 mm \\(rev 1\\)) Tj "
            b"0 -16 Td (Beta 10.5 mm) Tj ET"
        )
        p2_stream = b"BT /F1 12 Tf 72 720 Td (Page two \\(plain\\)) Tj ET"
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            pages_dict,
            b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>",
            b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            _stream_obj(p1_stream, compress=compress),
            _stream_obj(p2_stream, compress=compress),
        ]
    else:
        p1_stream = (
            b"BT /F1 12 Tf 72 720 Td (Alpha Spec 4.2 mm \\(rev 1\\)) Tj "
            b"0 -16 Td [(Beta) -200 (10.5) -200 (mm)] TJ ET"
        )
        p2_stream = (
            b"BT /F1 12 Tf 72 720 Td <FEFF00550054004600310036> Tj "
            b"T* (Escaped octal \\061\\062\\063) Tj ET"
        )
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            pages_dict,
            b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>",
            b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            _stream_obj(p1_stream, compress=compress),
            _stream_obj(p2_stream, compress=compress),
        ]

    payload = _assemble_pdf(objects)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest().lower(), len(payload)


def _symlink_or_skip(link: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on this OS/filesystem: {exc}")


# ---------------------------------------------------------------------------
# 1. Extraction correctness, SHA-256 binding, and zero host path leakage
# ---------------------------------------------------------------------------

def test_extract_pure_python_uncompressed_and_flate_and_zero_path_leak(tmp_path: Path) -> None:
    for compress in (False, True):
        pdf_path, sha256, byte_size = _build_two_page_synthetic_pdf(
            tmp_path / f"SecretLocalName_{compress}.pdf",
            compress=compress,
        )
        out_json = tmp_path / f"out_{compress}.json"

        rc = extractor.main([
            "--pdf", str(pdf_path),
            "--out", str(out_json),
            "--backend", "pure",
        ])
        assert rc == 0
        raw_text = out_json.read_text(encoding="utf-8")
        data = json.loads(raw_text)

        assert data["schema"] == extractor.EXTRACT_SCHEMA
        assert data["backend"] == "pure-python-zlib"
        assert data["pdf_sha256"] == sha256
        assert data["pdf_byte_size"] == byte_size
        assert data["page_count"] == 2
        assert data["non_empty_pages"] == 2
        assert [p["page"] for p in data["pages"]] == [1, 2]
        assert "Alpha Spec 4.2 mm (rev 1)" in data["pages"][0]["text"]
        assert "Beta 10.5 mm" in data["pages"][0]["text"]
        assert "UTF16" in data["pages"][1]["text"]
        assert "Escaped octal 123" in data["pages"][1]["text"]

        # Zero host path, directory, or filename leakage anywhere in JSON output.
        for forbidden in (str(tmp_path), str(pdf_path), pdf_path.name, str(out_json)):
            assert forbidden not in raw_text


def test_extract_pure_python_tounicode_cmap_and_auto_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Minimal Type0/ToUnicode font lacks FontDescriptor/DescendantFonts, so test it
    # specifically with the pure-Python ToUnicode CMap parser.
    cmap_pdf, cmap_sha, _cmap_size = _build_two_page_synthetic_pdf(
        tmp_path / "cmap_fixture.pdf",
        compress=True,
        with_tounicode=True,
    )
    rc_pure = extractor.main(["--pdf", str(cmap_pdf), "--backend", "pure"])
    assert rc_pure == 0
    pure_data = json.loads(capsys.readouterr().out)
    assert pure_data["pdf_sha256"] == cmap_sha
    assert pure_data["page_count"] == 2
    assert pure_data["non_empty_pages"] == 2
    assert "AB4.5" in pure_data["pages"][0]["text"]
    assert "Page two (plain)" in pure_data["pages"][1]["text"]
    assert cmap_pdf.name not in json.dumps(pure_data)

    # Cross-backend standard Type1 Helvetica PDF (WinAnsiEncoding + MediaBox):
    # auto mode (pypdf / macOS Quartz PDFKit / pdftotext / pure) and pure mode must both decode cleanly.
    std_pdf, std_sha, _std_size = _build_two_page_synthetic_pdf(
        tmp_path / "standard_helvetica.pdf",
        compress=True,
        cross_backend_ascii=True,
    )
    for backend in ("pure", "auto"):
        rc = extractor.main(["--pdf", str(std_pdf), "--backend", backend])
        assert rc == 0
        raw_out = capsys.readouterr().out
        data = json.loads(raw_out)
        assert data["pdf_sha256"] == std_sha
        assert data["page_count"] == 2
        assert data["non_empty_pages"] == 2
        assert "Alpha Spec 4.2 mm (rev 1)" in data["pages"][0]["text"]
        assert "Beta 10.5 mm" in data["pages"][0]["text"]
        assert "Page two (plain)" in data["pages"][1]["text"]
        assert str(tmp_path) not in raw_out
        assert std_pdf.name not in raw_out


# ---------------------------------------------------------------------------
# 2. Fail-closed security & input validation guards
# ---------------------------------------------------------------------------

def test_rejects_symlinks_dangling_links_and_output_conflicts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_dir = tmp_path / "real"
    pdf_path, _sha, _sz = _build_two_page_synthetic_pdf(real_dir / "valid.pdf")

    # Symlink to PDF file
    sym_pdf = tmp_path / "sym.pdf"
    _symlink_or_skip(sym_pdf, pdf_path)
    assert extractor.main(["--pdf", str(sym_pdf), "--backend", "pure"]) == 1
    assert "PDF_SYMLINK_REJECTED" in capsys.readouterr().err

    # Dangling symlink
    dangling = tmp_path / "dangling.pdf"
    _symlink_or_skip(dangling, tmp_path / "missing_target.pdf")
    assert extractor.main(["--pdf", str(dangling), "--backend", "pure"]) == 1
    assert "PDF_SYMLINK_REJECTED" in capsys.readouterr().err

    # Symlinked parent directory
    sym_dir = tmp_path / "sym_dir"
    _symlink_or_skip(sym_dir, real_dir, target_is_directory=True)
    assert extractor.main(["--pdf", str(sym_dir / "valid.pdf"), "--backend", "pure"]) == 1
    assert "PDF_SYMLINK_REJECTED" in capsys.readouterr().err

    # Symlinked output path
    out_target = tmp_path / "target.json"
    sym_out = tmp_path / "sym_out.json"
    _symlink_or_skip(sym_out, out_target)
    assert extractor.main(["--pdf", str(pdf_path), "--out", str(sym_out), "--backend", "pure"]) == 1
    assert "OUTPUT_SYMLINK_REJECTED" in capsys.readouterr().err

    # Output conflicting with input PDF
    assert extractor.main(["--pdf", str(pdf_path), "--out", str(pdf_path), "--backend", "pure"]) == 1
    assert "OUTPUT_CONFLICTS_WITH_INPUT" in capsys.readouterr().err


def test_rejects_non_pdf_empty_missing_and_directory(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Missing file
    assert extractor.main(["--pdf", str(tmp_path / "nope.pdf"), "--backend", "pure"]) == 1
    assert "PDF_FILE_NOT_FOUND" in capsys.readouterr().err

    # Directory instead of file
    sub = tmp_path / "folder.pdf"
    sub.mkdir()
    assert extractor.main(["--pdf", str(sub), "--backend", "pure"]) == 1
    assert "PDF_NOT_REGULAR_FILE" in capsys.readouterr().err

    # Empty 0-byte file
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    assert extractor.main(["--pdf", str(empty_pdf), "--backend", "pure"]) == 1
    assert "PDF_EMPTY_FILE" in capsys.readouterr().err

    # Non-PDF bytes (plain text & PNG magic)
    fake_txt = tmp_path / "fake.pdf"
    fake_txt.write_text("not a pdf document", encoding="utf-8")
    assert extractor.main(["--pdf", str(fake_txt), "--backend", "pure"]) == 1
    assert "PDF_INVALID_MAGIC" in capsys.readouterr().err

    fake_png = tmp_path / "img.pdf"
    fake_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    assert extractor.main(["--pdf", str(fake_png), "--backend", "pure"]) == 1
    assert "PDF_INVALID_MAGIC" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 3. .gitignore rules & static clean-room checks (Python 3.9 AST, zero network)
# ---------------------------------------------------------------------------

def _matches_gitignore_rule(rule: str, rel_path: str) -> bool:
    if rule.endswith("/"):
        return rel_path.startswith(rule)
    return fnmatch.fnmatch(rel_path, rule)


def test_gitignore_covers_all_local_vendor_paths() -> None:
    gitignore_path = REPO_ROOT / ".gitignore"
    lines = [
        ln.strip()
        for ln in gitignore_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    required_rules = (
        "config/catalogs/pdfs/",
        "config/catalogs/staging/",
        "config/catalogs/*.local.json",
        "outputs/catalog_onboarding/",
    )
    for rule in required_rules:
        assert rule in lines, f"Missing required .gitignore rule: {rule}"

    sample_paths = (
        "config/catalogs/pdfs/sample_manual.pdf",
        "config/catalogs/staging/vendor_a/vendor_implants.csv",
        "config/catalogs/vendor_a_real_catalog.local.json",
        "outputs/catalog_onboarding/HUMAN_VERIFICATION_CHECKLIST.md",
    )
    for rel in sample_paths:
        assert any(_matches_gitignore_rule(r, rel) for r in lines), f"Not matched by .gitignore rules: {rel}"

    git_bin = shutil.which("git")
    if git_bin is None:
        pytest.skip("git CLI not available")
    proc = subprocess.run(
        [git_bin, "-C", str(REPO_ROOT), "check-ignore", *sample_paths],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1"},
        check=False,
    )
    if proc.returncode == 128 and "gitconfig" in proc.stderr.lower():
        pytest.skip("git user config unreadable inside restricted sandbox")
    if proc.returncode != 0 and "libxcrun" in proc.stderr.lower():
        pytest.skip("macOS Rosetta x86_64 subprocess cannot load arm64-only libxcrun")
    assert proc.returncode == 0, f"git check-ignore failed: {proc.stderr}"
    ignored = {ln.strip().replace("\\", "/") for ln in proc.stdout.splitlines() if ln.strip()}
    for rel in sample_paths:
        assert rel in ignored, f"Path not ignored by git check-ignore: {rel}"


def test_python39_ast_zero_bare_except_and_zero_network_imports() -> None:
    forbidden_modules = frozenset({
        "urllib", "urllib3", "http", "https", "socket", "requests", "httpx", "ssl", "ftplib",
    })
    script_path = REPO_ROOT / "scripts" / "extract_pdf_text_pages.py"
    this_test = Path(__file__).resolve()

    for path in (script_path, this_test):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=path.name, feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {path.name}:{node.lineno}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in forbidden_modules, f"Network import {alias.name} in {path.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in forbidden_modules, f"Network import {node.module} in {path.name}"


# ---------------------------------------------------------------------------
# 4. S3-CAT-4B hardening regression tests (Opus #122 P2-01 & P3-01..P3-04)
# ---------------------------------------------------------------------------

def _build_custom_cmap_pdf(path: Path, cmap: bytes, text_hex: bytes) -> Path:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type0 /BaseFont /SyntheticFont /ToUnicode 6 0 R >>",
        _stream_obj(b"BT /F1 12 Tf 72 720 Td <" + text_hex + b"> Tj ET", compress=True),
        _stream_obj(cmap, compress=True),
    ]
    path.write_bytes(_assemble_pdf(objects))
    return path


def _build_simple_text_pdf(path: Path, text: str) -> Tuple[Path, str]:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        _stream_obj(b"BT /F1 12 Tf 72 720 Td (" + escaped + b") Tj ET", compress=True),
    ]
    payload = _assemble_pdf(objects)
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest().lower()


def test_malformed_overflowing_bfrange_cmap_no_traceback_no_path_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases = (
        (
            "dst_overflow",
            (
                b"begincmap\n"
                b"1 beginbfrange\n"
                b"<00> <01> <FFFF>\n"
                b"endbfrange\n"
                b"1 beginbfchar\n"
                b"<02> <0042>\n"
                b"endbfchar\n"
                b"endcmap\n"
            ),
            b"000102",
            b"\x00",
            "\uffff",
            b"\x01",
            "B",
        ),
        (
            "src_overflow",
            (
                b"begincmap\n"
                b"1 beginbfrange\n"
                b"<FF> <0100> <0041>\n"
                b"endbfrange\n"
                b"endcmap\n"
            ),
            b"FF",
            b"\xff",
            "A",
            b"\x01\x00",
            "A",
        ),
        (
            "array_src_overflow",
            (
                b"begincmap\n"
                b"1 beginbfrange\n"
                b"<FF> <0100> [<0041> <0042>]\n"
                b"endbfrange\n"
                b"endcmap\n"
            ),
            b"FF",
            b"\xff",
            "A",
            b"\x01\x00",
            "A",
        ),
    )

    for name, cmap, text_hex, expected_key, expected_val, skipped_key, expected_substr in cases:
        parsed = extractor._parse_tounicode_cmap(cmap)
        assert parsed.get(expected_key) == expected_val
        assert skipped_key not in parsed

        pdf_path = _build_custom_cmap_pdf(tmp_path / f"{name}.pdf", cmap, text_hex)
        rc = extractor.main(["--pdf", str(pdf_path), "--backend", "pure"])
        captured = capsys.readouterr()
        assert rc == 0
        assert "Traceback" not in captured.err
        assert str(tmp_path) not in captured.err
        assert str(REPO_ROOT) not in captured.err
        payload = json.loads(captured.out)
        assert payload["backend"] == "pure-python-zlib"
        assert expected_substr in payload["pages"][0]["text"]
        assert str(tmp_path) not in captured.out

    # Also verify ArithmeticError and AttributeError inside backends follow sanitized FAIL [CODE].
    std_pdf, _sha = _build_simple_text_pdf(tmp_path / "err_guard.pdf", "Guard test")

    def _raise_overflow(_data: bytes) -> Tuple[str, List[str]]:
        raise OverflowError("simulated bfrange overflow")

    monkeypatch.setattr(extractor, "_extract_with_pure_python", _raise_overflow)
    assert extractor.main(["--pdf", str(std_pdf), "--backend", "pure"]) == 1
    err_ovf = capsys.readouterr().err
    assert "FAIL [NO_PDF_BACKEND_AVAILABLE]" in err_ovf
    assert "pure:OverflowError" in err_ovf
    assert "Traceback" not in err_ovf
    assert str(tmp_path) not in err_ovf
    assert str(REPO_ROOT) not in err_ovf

    def _raise_attr(_data: bytes) -> Tuple[str, List[str]]:
        raise AttributeError("simulated non-dict json")

    monkeypatch.setattr(extractor, "_extract_with_pdfkit_swift", _raise_attr)
    assert extractor.main(["--pdf", str(std_pdf), "--backend", "pdfkit"]) == 1
    err_attr = capsys.readouterr().err
    assert "FAIL [NO_PDF_BACKEND_AVAILABLE]" in err_attr
    assert "pdfkit:AttributeError" in err_attr
    assert "Traceback" not in err_attr
    assert str(tmp_path) not in err_attr
    assert str(REPO_ROOT) not in err_attr


def test_decompression_bomb_cap_blocked_with_sanitized_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bomb_raw = b"\x00" * (33 * 1024 * 1024)
    bomb_compressed = zlib.compress(bomb_raw)
    with pytest.raises(RuntimeError, match="decompression limit"):
        extractor._decompress_limited(bomb_compressed)

    header = f"<< /Length {len(bomb_compressed)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
    bomb_stream_obj = header + bomb_compressed + b"\nendstream"
    bomb_pdf = tmp_path / "bomb_content.pdf"
    bomb_pdf.write_bytes(_assemble_pdf([
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << >> /Contents 4 0 R >>",
        bomb_stream_obj,
    ]))

    rc = extractor.main(["--pdf", str(bomb_pdf), "--backend", "pure"])
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "FAIL [PDF_DECOMPRESSION_LIMIT]" in captured.err
    assert "Traceback" not in captured.err
    assert str(tmp_path) not in captured.err
    assert str(REPO_ROOT) not in captured.err

    # Also verify bomb placed in a shared ToUnicode stream fails closed cleanly.
    bomb_cmap_pdf = tmp_path / "bomb_cmap.pdf"
    bomb_cmap_pdf.write_bytes(_assemble_pdf([
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /MediaBox [0 0 612 792] >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>",
        b"<< /Type /Font /Subtype /Type0 /BaseFont /SyntheticFont /ToUnicode 8 0 R >>",
        _stream_obj(b"BT /F1 12 Tf 72 720 Td <0001> Tj ET", compress=True),
        _stream_obj(b"BT /F1 12 Tf 72 720 Td <0001> Tj ET", compress=True),
        bomb_stream_obj,
    ]))
    rc_cmap = extractor.main(["--pdf", str(bomb_cmap_pdf), "--backend", "pure"])
    cap_cmap = capsys.readouterr()
    assert rc_cmap == 1
    assert cap_cmap.out == ""
    assert "FAIL [PDF_DECOMPRESSION_LIMIT]" in cap_cmap.err
    assert "Traceback" not in cap_cmap.err
    assert str(tmp_path) not in cap_cmap.err


def test_tounicode_cmap_cached_by_obj_and_gen_across_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cmap = (
        b"begincmap\n"
        b"1 beginbfchar\n"
        b"<0001> <0041>\n"
        b"endbfchar\n"
        b"1 beginbfrange\n"
        b"<0002> <0005> [<0042> <0034> <002E> <0035>]\n"
        b"endbfrange\n"
        b"endcmap\n"
    )
    cmap_compressed = zlib.compress(cmap)
    p_stream = b"BT /F1 12 Tf 72 720 Td <00010002000300040005> Tj ET"
    pdf_path = tmp_path / "shared_cmap_3pages.pdf"
    pdf_path.write_bytes(_assemble_pdf([
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 /MediaBox [0 0 612 792] >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 6 0 R >> >> /Contents 7 0 R >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 6 0 R >> >> /Contents 7 0 R >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 6 0 R >> >> /Contents 7 0 R >>",
        b"<< /Type /Font /Subtype /Type0 /BaseFont /SyntheticFont /ToUnicode 8 0 R >>",
        _stream_obj(p_stream, compress=True),
        _stream_obj(cmap, compress=True),
    ]))

    real_decode = extractor._decode_stream
    cmap_decode_calls = 0

    def _spy_decode(obj: extractor.PdfObj) -> Optional[bytes]:
        nonlocal cmap_decode_calls
        if obj.stream_bytes == cmap_compressed:
            cmap_decode_calls += 1
        return real_decode(obj)

    monkeypatch.setattr(extractor, "_decode_stream", _spy_decode)
    payload = extractor.extract_pdf_pages(pdf_path, backend="pure")
    assert payload["page_count"] == 3
    assert [p["text"] for p in payload["pages"]] == ["AB4.5", "AB4.5", "AB4.5"]
    assert cmap_decode_calls == 1

    # Confirm cache key distinguishes (obj_num, gen_num).
    cmap_gen0 = b"begincmap\n1 beginbfchar\n<0001> <0041>\nendbfchar\nendcmap\n"
    cmap_gen1 = b"begincmap\n1 beginbfchar\n<0001> <005A>\nendbfchar\nendcmap\n"
    page_dict = b"<< /Resources << /Font << /F1 6 0 R >> >> >>"
    cache: Dict[Tuple[int, int], Optional[Dict[bytes, str]]] = {}

    objs_g0 = {
        6: extractor.PdfObj(dict_bytes=b"<< /ToUnicode 8 0 R >>", stream_bytes=None, gen_num=0),
        8: extractor.PdfObj(dict_bytes=b"<< >>", stream_bytes=cmap_gen0, gen_num=0),
    }
    objs_g1 = {
        6: extractor.PdfObj(dict_bytes=b"<< /ToUnicode 8 1 R >>", stream_bytes=None, gen_num=0),
        8: extractor.PdfObj(dict_bytes=b"<< >>", stream_bytes=cmap_gen1, gen_num=1),
    }
    assert extractor._collect_page_font_cmaps(objs_g0, page_dict, cmap_cache=cache)[b"F1"][b"\x00\x01"] == "A"
    assert extractor._collect_page_font_cmaps(objs_g1, page_dict, cmap_cache=cache)[b"F1"][b"\x00\x01"] == "Z"
    assert set(cache.keys()) == {(8, 0), (8, 1)}


def test_leading_dash_filename_handled_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dash_pdf, dash_sha = _build_simple_text_pdf(tmp_path / "-weird.pdf", "Dash filename OK")
    monkeypatch.chdir(tmp_path)

    rc_pure = extractor.main(["--pdf=-weird.pdf", "--backend", "pure"])
    out_pure = capsys.readouterr().out
    assert rc_pure == 0
    data_pure = json.loads(out_pure)
    assert data_pure["pdf_sha256"] == dash_sha
    assert "Dash filename OK" in data_pure["pages"][0]["text"]
    assert "-weird.pdf" not in out_pure
    assert str(tmp_path) not in out_pure

    captured_cmds: List[List[str]] = []

    def _fake_which(name: str) -> Optional[str]:
        if name == "pdftotext":
            return "/mock/bin/pdftotext"
        if name == "swift":
            return "/mock/bin/swift"
        return None

    def _fake_run(cmd: List[str], **_kwargs: Any) -> SimpleNamespace:
        captured_cmds.append(list(cmd))
        if cmd[0] == "/mock/bin/pdftotext":
            return SimpleNamespace(returncode=0, stdout=b"From pdftotext\f", stderr=b"")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"page_count": 1, "pages": [{"page": 1, "text": "From swift"}]}),
            stderr="",
        )

    monkeypatch.setattr(extractor.shutil, "which", _fake_which)
    monkeypatch.setattr(extractor.subprocess, "run", _fake_run)
    monkeypatch.setattr(extractor.sys, "platform", "darwin")

    rc_pt = extractor.main(["--pdf=-weird.pdf", "--backend", "pdftotext"])
    out_pt = capsys.readouterr().out
    assert rc_pt == 0
    pt_cmd = captured_cmds[0]
    assert "--" in pt_cmd
    dd_idx = pt_cmd.index("--")
    pt_arg = pt_cmd[dd_idx + 1]
    assert os.path.isabs(pt_arg)
    assert not pt_arg.startswith("-")
    assert pt_cmd[dd_idx + 2] == "-"
    assert "-weird.pdf" not in pt_arg
    assert json.loads(out_pt)["backend"] == "pdftotext"

    rc_sw = extractor.main(["--pdf=-weird.pdf", "--backend", "pdfkit"])
    out_sw = capsys.readouterr().out
    assert rc_sw == 0
    sw_arg = captured_cmds[1][3]
    assert os.path.isabs(sw_arg)
    assert not sw_arg.startswith("-")
    assert "-weird.pdf" not in sw_arg
    assert json.loads(out_sw)["backend"] == "pdfkit-swift"

    # Non-dict JSON from Swift backend must fail cleanly without AttributeError traceback.
    def _fake_run_nondict(_cmd: List[str], **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout="[]", stderr="")

    monkeypatch.setattr(extractor.subprocess, "run", _fake_run_nondict)
    assert extractor.main(["--pdf", str(dash_pdf), "--backend", "pdfkit"]) == 1
    err_nd = capsys.readouterr().err
    assert "FAIL [NO_PDF_BACKEND_AVAILABLE]" in err_nd
    assert "pdfkit:RuntimeError" in err_nd
    assert "Traceback" not in err_nd
    assert str(tmp_path) not in err_nd


def test_verified_bytes_toctou_isolation_across_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_a, sha_a = _build_simple_text_pdf(tmp_path / "target.pdf", "Original Alpha")
    bytes_a = pdf_a.read_bytes()
    pdf_b, _sha_b = _build_simple_text_pdf(tmp_path / "evil.pdf", "Swapped Evil")
    bytes_b = pdf_b.read_bytes()
    assert bytes_a != bytes_b

    # 1. pypdf receives io.BytesIO(verified_bytes) even if disk file changes during extraction.
    seen_streams: List[Any] = []

    class _FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class _FakeReader:
        def __init__(self, stream: Any) -> None:
            seen_streams.append(stream)
            assert isinstance(stream, io.BytesIO)
            raw = stream.getvalue()
            assert raw == bytes_a
            # Simulate attacker swapping the source file after audit_and_read_pdf.
            pdf_a.write_bytes(bytes_b)
            self.pages = [_FakePage("Original Alpha")]

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=_FakeReader))
    monkeypatch.setitem(sys.modules, "PyPDF2", None)
    res_pypdf = extractor.extract_pdf_pages(pdf_a, backend="pypdf")
    assert len(seen_streams) == 1
    assert res_pypdf["backend"] == "pypdf"
    assert res_pypdf["pdf_sha256"] == sha_a
    assert res_pypdf["pages"][0]["text"] == "Original Alpha"

    # 2. pdftotext & swift receive private 0o600 temp copies of verified bytes and clean them up.
    for backend_name, bin_name, arg_index in (("pdftotext", "pdftotext", 4), ("pdfkit", "swift", 3)):
        pdf_a.write_bytes(bytes_a)
        seen_paths: List[Path] = []

        monkeypatch.setattr(extractor.sys, "platform", "darwin")
        monkeypatch.setattr(
            extractor.shutil,
            "which",
            lambda name, _b=bin_name: f"/mock/bin/{name}" if name == _b else None,
        )

        def _fake_cli_run(cmd: List[str], _idx: int = arg_index, _b: str = bin_name, **_kw: Any) -> SimpleNamespace:
            tmp_pdf_path = Path(cmd[_idx])
            seen_paths.append(tmp_pdf_path)
            assert tmp_pdf_path != pdf_a
            assert tmp_pdf_path.is_file()
            assert tmp_pdf_path.read_bytes() == bytes_a
            if os.name != "nt":
                assert stat.S_IMODE(tmp_pdf_path.stat().st_mode) == 0o600
            pdf_a.write_bytes(bytes_b)
            if _b == "pdftotext":
                return SimpleNamespace(returncode=0, stdout=b"Original Alpha\f", stderr=b"")
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"page_count": 1, "pages": [{"page": 1, "text": "Original Alpha"}]}),
                stderr="",
            )

        monkeypatch.setattr(extractor.subprocess, "run", _fake_cli_run)
        res = extractor.extract_pdf_pages(pdf_a, backend=backend_name)
        assert len(seen_paths) == 1
        assert not seen_paths[0].exists()
        assert not seen_paths[0].parent.exists()
        assert res["pdf_sha256"] == sha_a
        assert res["pages"][0]["text"] == "Original Alpha"
        assert str(seen_paths[0]) not in json.dumps(res)


def test_mocked_swift_and_pdftotext_failure_fallback_to_pure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pdf_path, sha256 = _build_simple_text_pdf(tmp_path / "fallback.pdf", "Fallback Pure OK")
    monkeypatch.setitem(sys.modules, "pypdf", None)
    monkeypatch.setitem(sys.modules, "PyPDF2", None)
    monkeypatch.setattr(extractor.sys, "platform", "darwin")
    monkeypatch.setattr(
        extractor.shutil,
        "which",
        lambda name: f"/mock/bin/{name}" if name in ("swift", "pdftotext") else None,
    )

    attempted: List[str] = []

    def _failing_run(cmd: List[str], **_kwargs: Any) -> SimpleNamespace:
        attempted.append(Path(cmd[0]).name)
        if Path(cmd[0]).name == "swift":
            return SimpleNamespace(returncode=3, stdout="", stderr="PDFKIT_OPEN_FAILED\n")
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"pdftotext failed\n")

    monkeypatch.setattr(extractor.subprocess, "run", _failing_run)
    rc = extractor.main(["--pdf", str(pdf_path), "--backend", "auto"])
    captured = capsys.readouterr()
    assert rc == 0
    assert attempted == ["swift", "pdftotext"]
    data = json.loads(captured.out)
    assert data["backend"] == "pure-python-zlib"
    assert data["pdf_sha256"] == sha256
    assert "Fallback Pure OK" in data["pages"][0]["text"]
    assert str(tmp_path) not in captured.out
    assert str(tmp_path) not in captured.err


@pytest.mark.parametrize(
    "bad_refs",
    [
        {},
        None,
        {"implants": 0},
        {"implants": "3"},
        {"implants": True},
    ],
    ids=["empty_dict", "none", "zero_page", "string_page", "bool_page"],
)
def test_importer_preserves_and_rejects_explicit_invalid_pdf_page_refs(bad_refs: Any) -> None:
    pdf_sha = hashlib.sha256(b"%PDF-1.4\nsynthetic\n%%EOF\n").hexdigest()
    audit = importer.PdfAuditResult(sha256=pdf_sha, byte_size=26)
    meta_raw: Dict[str, Any] = {
        "is_template": False,
        "not_real_clinical_products": False,
        "units": "mm",
        "manufacturer": "SyntheticFixture",
        "system": "FixtureOne",
        "catalog_version": "2026.12-fix1",
        "source_note": "Synthetic fixture manual",
        "provenance": {
            "manufacturer_pdf_url": "https://docs.fixture.example/ifu.pdf",
            "document_code": "IFU-FIX-01",
            "revision": "Rev 1",
            "publication_date": "2026-05-01",
            "pdf_sha256": pdf_sha,
            "pdf_byte_size": 26,
            "transcribed_by": "BAC-SI-TAI-MAY",
            "human_verified": False,
            "verified_by": None,
            "verified_at": None,
            "pdf_page_refs": copy.deepcopy(bad_refs),
        },
        "drill_kit": {
            "kit_ref": "FIX-KIT-01",
            "drill_tip_length_mm": 0.5,
            "available_drill_lengths_mm": [20.0],
            "handpiece": {
                "ref": "FIX-HP-01",
                "kit_ref": "FIX-KIT-01",
                "short_mm": 12.0,
                "long_mm": 20.0,
                "source": "Synthetic fixture manual p.7",
            },
        },
    }
    meta_snapshot = copy.deepcopy(meta_raw)
    items = [
        {
            "manufacturer": "SyntheticFixture",
            "system": "FixtureOne",
            "model": "Fixture Standard",
            "ref": "FIX-IMP-01",
            "kind": "standard",
            "platform": "RP",
            "diameter_mm": 4.0,
            "apex_diameter_mm": 3.5,
            "length_mm": 10.0,
            "pdf_page": 3,
        }
    ]
    sleeves = [
        {
            "component": "sleeve",
            "ref": "FIX-SLV-01",
            "inner_diameter_mm": 4.2,
            "outer_diameter_mm": 5.2,
            "height_mm": 4.0,
            "offset_mm": 4.0,
            "pdf_page": 5,
        }
    ]
    protocols = [
        {
            "protocol_id": "FIX-PROT-01",
            "compatible_implant_refs": ["FIX-IMP-01"],
            "steps": [{"step_order": 1, "drill_ref": "FIX-D1", "diameter_mm": 2.0, "pdf_page": 7}],
        }
    ]
    errors: List[Dict[str, str]] = []
    assembled = importer._assemble_catalog_from_inputs(
        meta_raw=meta_raw,
        items=items,
        sleeves=sleeves,
        protocols=protocols,
        pdf_audit=audit,
        errors=errors,
    )
    assert meta_raw == meta_snapshot
    assert assembled["provenance"]["human_verified"] is False
    assert "pdf_page_refs" in assembled["provenance"]
    got_refs = assembled["provenance"]["pdf_page_refs"]
    assert type(got_refs) is type(bad_refs)
    assert got_refs == bad_refs
    if isinstance(bad_refs, dict) and "implants" in bad_refs:
        assert type(got_refs["implants"]) is type(bad_refs["implants"])

    report = importer._validate_commercial_dicts(
        assembled,
        None,
        bundle_mode="combined",
        catalog_provided=True,
        kit_provided=False,
    )
    assert report["valid"] is False
    assert "INVALID_PROVENANCE_PAGE_REFS" in report["summary"]["error_codes"]

    # Control: when pdf_page_refs is omitted, derive strictly from CSV integer pdf_page values.
    meta_omitted = copy.deepcopy(meta_raw)
    del meta_omitted["provenance"]["pdf_page_refs"]
    assembled_derived = importer._assemble_catalog_from_inputs(
        meta_raw=meta_omitted,
        items=items,
        sleeves=sleeves,
        protocols=protocols,
        pdf_audit=audit,
        errors=[],
    )
    assert assembled_derived["provenance"]["pdf_page_refs"] == {
        "implants": 3,
        "sleeves": 5,
        "drill_protocol": 7,
    }
    assert assembled_derived["provenance"]["human_verified"] is False

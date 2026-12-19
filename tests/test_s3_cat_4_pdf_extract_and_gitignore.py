"""Tests for S3-CAT-4: clean-room PDF page text extractor and .gitignore safeguards.

All fixtures are 100% synthetic minimal valid %PDF-1.4 files generated inside ``tmp_path``.
Zero real vendor PDFs, zero vendor names/specs, and zero PHI are stored in this test module.
"""
from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple
import zlib

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import extract_pdf_text_pages as extractor  # noqa: E402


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

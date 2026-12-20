"""Extract page-by-page text and SHA-256 from a local PDF file (clean-room, fail-closed).

Supports cross-platform onboarding verification of local manufacturer manuals/catalogs:
- Rejects symlinks, dangling links, and Windows NTFS junctions/reparse points on input & output.
- Verifies non-empty regular file and leading '%PDF-' magic bytes before parsing.
- Emits zero host paths, filenames, or basenames in JSON output (only schema, backend,
  pdf_sha256, pdf_byte_size, page_count, non_empty_pages, and page-indexed text).
- Zero network imports and zero third-party hard dependencies.

Backend chain (``--backend auto``):
1. ``pypdf`` or ``PyPDF2`` if installed in the current Python environment.
2. macOS native ``PDFKit`` via ``swift`` when running on ``darwin`` (if available).
3. ``pdftotext`` CLI if available on ``PATH``.
4. Pure-Python ``zlib`` PDF content-stream parser (FlateDecode/uncompressed streams,
   page-tree ordering, literal/hex/UTF-16BE strings, basic ToUnicode CMaps).

Explicit ``--ocr`` or ``--backend vision-ocr`` runs local macOS Vision on up to
50 pages. Selected results keep the document's original 1-based page numbers.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import errno
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, BinaryIO, Dict, Iterator, List, Optional, Sequence, Set, Tuple
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ivn.atomic_io import atomic_replace_with_retry

EXTRACT_SCHEMA = "implantvn.pdf_text_pages/1"
_PDF_MAGIC = b"%PDF-"
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_LINK_REPARSE_TAGS = frozenset({0xA0000003, 0xA000000C})
_IS_JUNCTION = getattr(os.path, "isjunction", None)
_MAX_DECOMPRESSED_STREAM_BYTES = 32 * 1024 * 1024
_MAX_PAGES_DEPTH = 64
_ALLOWED_OS_ROOT_SYMLINKS: Dict[str, Dict[str, str]] = {
    "darwin": {
        "/var": "private/var",
        "/tmp": "private/tmp",
        "/etc": "private/etc",
    },
}

_HOST_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|private|var|tmp|Volumes|opt|srv|mnt|Applications|etc)[/][^\s\"']+"
    r"|(?<![A-Za-z0-9_/])~[/\\][^\s\"']+"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"']+"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']+"
    r"|file:[/]{2,}[^\s\"']+"
    r")",
    re.IGNORECASE,
)

_OBJ_RE = re.compile(rb"(?<![0-9A-Za-z])(\d+)\s+(\d+)\s+obj\b")
_REF_RE = re.compile(rb"\b(\d+)\s+(\d+)\s+R\b")
_STREAM_KW_RE = re.compile(rb"\bstream(?:\r\n|\n|\r)")
_ENDSTREAM_KW_RE = re.compile(rb"endstream\b")
_LENGTH_INT_RE = re.compile(rb"/Length\s+(\d+)(?!\s+\d+\s+R)\b")
_FILTER_RE = re.compile(rb"/Filter\s*(/FlateDecode|\[\s*/FlateDecode\s*\])")
_TYPE_PAGE_RE = re.compile(rb"/Type\s*/Page(?![A-Za-z0-9])")
_TYPE_PAGES_RE = re.compile(rb"/Type\s*/Pages(?![A-Za-z0-9])")
_TYPE_CATALOG_RE = re.compile(rb"/Type\s*/Catalog(?![A-Za-z0-9])")
_PAGES_REF_RE = re.compile(rb"/Pages\s+(\d+)\s+\d+\s+R\b")
_KIDS_ARRAY_RE = re.compile(rb"/Kids\s*\[([^\]]*)\]", re.DOTALL)
_CONTENTS_REF_RE = re.compile(rb"/Contents\s+(\d+)\s+\d+\s+R\b")
_CONTENTS_ARR_RE = re.compile(rb"/Contents\s*\[([^\]]*)\]", re.DOTALL)
_RESOURCES_REF_RE = re.compile(rb"/Resources\s+(\d+)\s+\d+\s+R\b")
_FONT_REF_RE = re.compile(rb"/Font\s+(\d+)\s+\d+\s+R\b")
_FONT_DICT_RE = re.compile(rb"/Font\s*<<(.*?)>>", re.DOTALL)
_FONT_ENTRY_RE = re.compile(rb"/([A-Za-z0-9_.+-]+)\s+(\d+)\s+\d+\s+R\b")
_TOUNICODE_REF_RE = re.compile(rb"/ToUnicode\s+(\d+)\s+(\d+)\s+R\b")
_BT_ET_RE = re.compile(rb"\bBT\b(.*?)\bET\b", re.DOTALL)
_BFCHAR_BLOCK_RE = re.compile(rb"beginbfchar(.*?)endbfchar", re.DOTALL)
_BFCHAR_PAIR_RE = re.compile(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>")
_BFRANGE_BLOCK_RE = re.compile(rb"beginbfrange(.*?)endbfrange", re.DOTALL)
_BFRANGE_LINE_RE = re.compile(
    rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:<([0-9A-Fa-f]+)>|\[([^\]]*)\])",
    re.DOTALL,
)
_HEX_TOKEN_RE = re.compile(rb"<([0-9A-Fa-f]+)>")

_PDFKIT_SWIFT_SCRIPT = """
import Foundation
import PDFKit

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("MISSING_PDF_ARG\\n", stderr)
    exit(2)
}
let url = URL(fileURLWithPath: args[1])
guard let doc = PDFDocument(url: url) else {
    fputs("PDFKIT_OPEN_FAILED\\n", stderr)
    exit(3)
}
var pages: [[String: Any]] = []
let count = doc.pageCount
pages.reserveCapacity(count)
for i in 0..<count {
    let text = doc.page(at: i)?.string ?? ""
    pages.append(["page": i + 1, "text": text])
}
let payload: [String: Any] = ["page_count": count, "pages": pages]
let data = try JSONSerialization.data(withJSONObject: payload, options: [])
FileHandle.standardOutput.write(data)
"""


class PdfExtractError(ValueError):
    """Fail-closed PDF extraction error with sanitized code and zero host-path echo."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PdfAudit:
    sha256: str
    byte_size: int


@dataclass(frozen=True)
class PdfObj:
    dict_bytes: bytes
    stream_bytes: Optional[bytes]
    gen_num: int = 0


def _configure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 so Windows cp1252 consoles do not fail."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            with suppress(OSError, ValueError):
                reconf(encoding="utf-8", errors="replace")


def _is_allowed_os_root_symlink(path: Path) -> bool:
    """Permit verified OS root symlinks (e.g. macOS /var -> private/var) only."""
    allowed = _ALLOWED_OS_ROOT_SYMLINKS.get(sys.platform)
    if not allowed:
        return False
    expected = allowed.get(path.as_posix())
    if expected is None:
        return False
    try:
        target = os.readlink(os.fspath(path))
    except OSError:
        return False
    return str(target).lstrip("/") == expected


def _is_existing_symlink_or_junction(path: Path) -> bool:
    """Return True if *path* exists (including dangling links) and is a symlink or NTFS junction."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    try:
        if path.is_symlink():
            return True
        if callable(_IS_JUNCTION) and _IS_JUNCTION(path):
            return True
    except (OSError, ValueError):
        return True
    if getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS:
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _ancestor_chain_has_symlink(path: Path) -> bool:
    cur = path
    while True:
        parent = cur.parent
        if parent == cur:
            break
        if _is_existing_symlink_or_junction(cur) and not _is_allowed_os_root_symlink(cur):
            return True
        cur = parent
    return False


def _path_chain_has_symlink(path: Path) -> bool:
    """Inspect raw path components (catching ``link/..`` traversals) and ancestors."""
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        return True
    p = Path(raw)
    if p.is_absolute():
        cur = Path(p.anchor)
        rem_parts = p.parts[1:]
    elif p.drive and not p.root:
        base = Path(os.path.abspath(p.drive))
        if _ancestor_chain_has_symlink(base):
            return True
        cur = base
        rem_parts = p.parts[1:]
    else:
        try:
            cwd = Path(os.getcwd())
        except OSError:
            return True
        if _ancestor_chain_has_symlink(cwd):
            return True
        cur = cwd
        rem_parts = p.parts

    for part in rem_parts:
        if part in ("", "."):
            continue
        candidate = cur / part
        if _is_existing_symlink_or_junction(candidate) and not _is_allowed_os_root_symlink(candidate):
            return True
        cur = cur.parent if part == ".." else candidate
    return False


def _open_regular_nofollow_binary(path: Path) -> BinaryIO:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            if stat.S_ISDIR(st.st_mode):
                raise IsADirectoryError(errno.EISDIR, "NOT_REGULAR_FILE")
            raise OSError(errno.EINVAL, "NOT_REGULAR_FILE")
        return os.fdopen(fd, "rb")
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        raise


def _paths_conflict(a: Path, b: Path) -> bool:
    a_abs = os.path.normcase(os.path.abspath(os.fspath(a)))
    b_abs = os.path.normcase(os.path.abspath(os.fspath(b)))
    if a_abs == b_abs:
        return True
    if _path_chain_has_symlink(a) or _path_chain_has_symlink(b):
        return False
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _validate_output_path(path: Path) -> None:
    if _path_chain_has_symlink(path):
        raise PdfExtractError(
            "OUTPUT_SYMLINK_REJECTED",
            "Target output path or parent directory contains a symlink or junction.",
        )
    try:
        st = path.lstat()
    except FileNotFoundError:
        st = None
    except NotADirectoryError:
        raise PdfExtractError(
            "OUTPUT_NOT_DIRECTORY",
            "Parent component of target output path is not a directory.",
        ) from None
    except OSError:
        raise PdfExtractError("OUTPUT_WRITE_ERROR", "Unable to inspect target output path.") from None
    if st is not None and not stat.S_ISREG(st.st_mode):
        raise PdfExtractError(
            "OUTPUT_NOT_REGULAR_FILE",
            "Target output path exists and is not a regular file.",
        )
    parent = path.parent
    try:
        parent_st = parent.lstat()
    except FileNotFoundError:
        return
    except OSError:
        raise PdfExtractError(
            "OUTPUT_NOT_DIRECTORY",
            "Unable to inspect parent directory of target output path.",
        ) from None
    if not stat.S_ISDIR(parent_st.st_mode):
        raise PdfExtractError(
            "OUTPUT_NOT_DIRECTORY",
            "Parent component of target output path is not a directory.",
        )


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    _validate_output_path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise PdfExtractError(
            "OUTPUT_WRITE_ERROR",
            "Unable to create parent directory for output JSON.",
        ) from None
    _validate_output_path(path)
    encoded = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ivn-pdf-", suffix=".tmp", delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(encoded)
            tmp.flush()
            os.fsync(tmp.fileno())
        atomic_replace_with_retry(tmp_path, path)
    except OSError:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise PdfExtractError("OUTPUT_WRITE_ERROR", "Failed to atomically write output JSON.") from None
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def audit_and_read_pdf(pdf_path: Path) -> Tuple[PdfAudit, bytes]:
    """Validate *pdf_path* fail-closed (no symlinks, regular file, %PDF- magic) and return bytes."""
    raw_str = os.fspath(pdf_path)
    if not isinstance(raw_str, str) or not raw_str.strip() or "\x00" in raw_str:
        raise PdfExtractError("PDF_INVALID_PATH", "Invalid PDF path argument.")
    if _path_chain_has_symlink(pdf_path):
        raise PdfExtractError(
            "PDF_SYMLINK_REJECTED",
            "PDF path or parent directory is a symlink or junction (rejected fail-closed).",
        )
    try:
        st = pdf_path.lstat()
    except FileNotFoundError:
        raise PdfExtractError("PDF_FILE_NOT_FOUND", "Specified PDF file does not exist.") from None
    except OSError:
        raise PdfExtractError("PDF_READ_ERROR", "Unable to inspect specified PDF file.") from None
    if not stat.S_ISREG(st.st_mode):
        raise PdfExtractError("PDF_NOT_REGULAR_FILE", "Specified PDF path is not a regular file.")

    chunks: List[bytes] = []
    hasher = hashlib.sha256()
    byte_size = 0
    try:
        with _open_regular_nofollow_binary(pdf_path) as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                hasher.update(chunk)
                byte_size += len(chunk)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PdfExtractError("PDF_SYMLINK_REJECTED", "PDF path is a symlink (rejected fail-closed).") from None
        if str(exc.strerror) == "NOT_REGULAR_FILE":
            raise PdfExtractError("PDF_NOT_REGULAR_FILE", "Specified PDF path is not a regular file.") from None
        raise PdfExtractError("PDF_READ_ERROR", "Unable to read specified PDF file.") from None

    if byte_size == 0:
        raise PdfExtractError("PDF_EMPTY_FILE", "PDF file is empty (0 bytes).")
    data = b"".join(chunks)
    if not data.startswith(_PDF_MAGIC):
        raise PdfExtractError(
            "PDF_INVALID_MAGIC",
            "PDF file does not begin with required '%PDF-' magic header.",
        )
    return PdfAudit(sha256=hasher.hexdigest().lower(), byte_size=byte_size), data


@contextmanager
def _write_verified_temp_pdf(pdf_bytes: bytes) -> Iterator[Path]:
    """Write already-hashed PDF bytes to a private 0o600 temp file and remove it on exit."""
    with tempfile.TemporaryDirectory(prefix="ivn-pdf-") as tmp_dir:
        with suppress(OSError):
            os.chmod(tmp_dir, 0o700)
        tmp_path = Path(tmp_dir) / "input.pdf"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(os.fspath(tmp_path), flags, 0o600)
        try:
            fchmod = getattr(os, "fchmod", None)
            if callable(fchmod):
                with suppress(OSError):
                    fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fd = -1
                fh.write(pdf_bytes)
                fh.flush()
        finally:
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)
        try:
            yield tmp_path
        finally:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _extract_with_pypdf(pdf_bytes: bytes) -> Tuple[str, List[str]]:
    last_err: Optional[str] = None
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        reader_cls = getattr(mod, "PdfReader", None)
        if reader_cls is None:
            continue
        try:
            with io.BytesIO(pdf_bytes) as bio:
                reader = reader_cls(bio)
                texts: List[str] = []
                for page in reader.pages:
                    extracted = page.extract_text() or ""
                    texts.append(str(extracted))
                return mod_name, texts
        except Exception as exc:
            last_err = f"{mod_name}:{type(exc).__name__}"
    if last_err is not None:
        raise RuntimeError(last_err)
    raise LookupError("pypdf/PyPDF2 not installed")


def _extract_with_pdfkit_swift(pdf_bytes: bytes) -> Tuple[str, List[str]]:
    if sys.platform != "darwin":
        raise LookupError("PDFKit backend is available on macOS (darwin) only")
    swift_bin = shutil.which("swift")
    if not swift_bin:
        raise LookupError("swift binary not found on PATH")
    with _write_verified_temp_pdf(pdf_bytes) as tmp_pdf:
        abs_pdf = os.path.abspath(os.fspath(tmp_pdf))
        proc = subprocess.run(
            [swift_bin, "-e", _PDFKIT_SWIFT_SCRIPT, abs_pdf],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            env={**os.environ, "PYTHONUTF8": "1"},
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"swift-pdfkit exit={proc.returncode}")
    data = json.loads(proc.stdout)
    if not isinstance(data, dict):
        raise RuntimeError("swift-pdfkit invalid JSON payload")
    raw_pages = data.get("pages")
    if not isinstance(raw_pages, list):
        raise RuntimeError("swift-pdfkit invalid JSON pages payload")
    texts: List[str] = []
    for entry in raw_pages:
        if not isinstance(entry, dict):
            raise RuntimeError("swift-pdfkit invalid page entry")
        texts.append(str(entry.get("text", "")))
    return "pdfkit-swift", texts


_VISION_OCR_SWIFT_SCRIPT = r"""
import Foundation
import CoreGraphics
import Vision

let args = CommandLine.arguments
guard args.count == 4, let doc = CGPDFDocument(URL(fileURLWithPath: args[1]) as CFURL),
      !doc.isEncrypted || doc.isUnlocked, doc.numberOfPages > 0,
      let dpi = Int(args[2]), (72...400).contains(dpi) else { exit(1) }
let numbers: [Int]
if args[3] == "all" {
    guard doc.numberOfPages <= 50 else { exit(51) }
    numbers = Array(1...doc.numberOfPages)
} else {
    numbers = args[3].split(separator: ",").map { Int($0) ?? 0 }
}
guard !numbers.isEmpty, numbers.allSatisfy({ (1...doc.numberOfPages).contains($0) }) else { exit(52) }
guard numbers.count <= 50 else { exit(51) }
let scale = CGFloat(dpi) / 72
var pages = [[String: Any]]()
for number in numbers {
    autoreleasepool {
        guard let page = doc.page(at: number) else { exit(52) }
        let rect = page.getBoxRect(.cropBox)
        let rotated = page.rotationAngle % 180 != 0
        let w = ceil((rotated ? rect.height : rect.width) * scale)
        let h = ceil((rotated ? rect.width : rect.height) * scale)
        guard w.isFinite, h.isFinite, w > 0, h > 0, w <= 6000, h <= 6000,
              w * h <= 36_000_000 else { exit(53) }
        guard let ctx = CGContext(data: nil, width: Int(w), height: Int(h), bitsPerComponent: 8,
                                  bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { exit(1) }
        let bounds = CGRect(x: 0, y: 0, width: w, height: h)
        ctx.setFillColor(gray: 1, alpha: 1)
        ctx.fill(bounds)
        ctx.concatenate(page.getDrawingTransform(.cropBox, rect: bounds, rotate: 0, preserveAspectRatio: true))
        ctx.drawPDFPage(page)
        guard let image = ctx.makeImage() else { exit(1) }
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = false
        do {
            try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
        } catch { exit(1) }
        guard let results = request.results else { exit(1) }
        let lines = results.compactMap { $0.topCandidates(1).first?.string }
        pages.append(["page": number, "text": lines.joined(separator: "\n")])
    }
}
let output = try JSONSerialization.data(withJSONObject: ["pages": pages])
FileHandle.standardOutput.write(output)
"""


def _parse_ocr_pages(value: Optional[str]) -> Optional[List[int]]:
    if value is None:
        return None
    error = PdfExtractError("INVALID_OCR_PAGES", "Use unique 1-based page numbers or ascending ranges.")
    if type(value) is not str or not value.strip():
        raise error
    selected: Set[int] = set()
    for part in value.split(","):
        match = re.fullmatch(r"([1-9][0-9]{0,8})(?:-([1-9][0-9]{0,8}))?", part.strip())
        if not match:
            raise error
        first, last = int(match[1]), int(match[2] or match[1])
        if last < first:
            raise error
        if last - first + 1 + len(selected) > 50:
            raise PdfExtractError("OCR_PAGE_LIMIT", "Select at most 50 pages for OCR.")
        for number in range(first, last + 1):
            if number in selected:
                raise error
            selected.add(number)
    return sorted(selected)


def _extract_with_vision_ocr_swift(
    pdf_bytes: bytes, *, ocr_pages: Optional[List[int]], ocr_dpi: int
) -> Tuple[List[int], List[str]]:
    unavailable = PdfExtractError("VISION_OCR_UNAVAILABLE", "Local macOS Vision text recognition failed or is unavailable.")
    swift_bin = shutil.which("swift") if sys.platform == "darwin" else None
    if not swift_bin:
        raise unavailable
    selection = "all" if ocr_pages is None else ",".join(map(str, ocr_pages))
    try:
        with _write_verified_temp_pdf(pdf_bytes) as tmp_pdf:
            proc = subprocess.run(
                [swift_bin, "-e", _VISION_OCR_SWIFT_SCRIPT, os.fspath(tmp_pdf), str(ocr_dpi), selection],
                shell=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=300, env={**os.environ, "PYTHONUTF8": "1"}, check=False,
            )
    except subprocess.TimeoutExpired:
        raise PdfExtractError("OCR_TIMEOUT", "Vision OCR timed out.") from None
    except (OSError, subprocess.SubprocessError):
        raise unavailable from None
    if proc.returncode == 51:
        raise PdfExtractError("OCR_PAGE_LIMIT", "Select at most 50 pages for OCR.")
    if proc.returncode == 52:
        raise PdfExtractError("INVALID_OCR_PAGES", "OCR page selection is outside the document.")
    if proc.returncode == 53:
        raise PdfExtractError("OCR_PAGE_TOO_LARGE", "OCR raster exceeds 6000 pixels per side or 36 megapixels.")
    if proc.returncode:
        raise unavailable
    try:
        pages = json.loads(proc.stdout)["pages"]
    except (TypeError, ValueError, KeyError, RecursionError):
        raise unavailable from None
    if not isinstance(pages, list) or not pages:
        raise unavailable
    if len(pages) > 50:
        raise PdfExtractError("OCR_PAGE_LIMIT", "Select at most 50 pages for OCR.")
    expected = ocr_pages if ocr_pages is not None else list(range(1, len(pages) + 1))
    if len(pages) != len(expected) or any(
        not isinstance(p, dict) or type(p.get("page")) is not int or p["page"] != n
        or type(p.get("text")) is not str for n, p in zip(expected, pages)
    ):
        raise unavailable
    return expected, [p["text"] for p in pages]


def _extract_with_pdftotext(pdf_bytes: bytes) -> Tuple[str, List[str]]:
    bin_path = shutil.which("pdftotext")
    if not bin_path:
        raise LookupError("pdftotext not found on PATH")
    with _write_verified_temp_pdf(pdf_bytes) as tmp_pdf:
        abs_pdf = os.path.abspath(os.fspath(tmp_pdf))
        proc = subprocess.run(
            [bin_path, "-enc", "UTF-8", "--", abs_pdf, "-"],
            capture_output=True,
            timeout=120,
            env={**os.environ, "PYTHONUTF8": "1"},
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"pdftotext exit={proc.returncode}")
    text = proc.stdout.decode("utf-8", errors="replace")
    parts = text.split("\f")
    if parts and parts[-1] == "":
        parts.pop()
    return "pdftotext", parts


# ---------------------------------------------------------------------------
# Pure-Python PDF text stream parser (FlateDecode + ToUnicode + BT/ET)
# ---------------------------------------------------------------------------

def _decompress_limited(raw: bytes) -> bytes:
    decomp = zlib.decompressobj()
    out = decomp.decompress(raw, _MAX_DECOMPRESSED_STREAM_BYTES + 1)
    if len(out) > _MAX_DECOMPRESSED_STREAM_BYTES or decomp.unconsumed_tail:
        raise RuntimeError("PDF stream exceeds safe decompression limit")
    out += decomp.flush()
    if len(out) > _MAX_DECOMPRESSED_STREAM_BYTES:
        raise RuntimeError("PDF stream exceeds safe decompression limit")
    return out


def _parse_pdf_objects(data: bytes) -> Dict[int, PdfObj]:
    objs: Dict[int, PdfObj] = {}
    for m in _OBJ_RE.finditer(data):
        obj_num = int(m.group(1))
        gen_num = int(m.group(2))
        body_start = m.end()
        # Locate stream or endobj boundary.
        endobj_pos = data.find(b"endobj", body_start)
        if endobj_pos == -1:
            continue
        stream_match = _STREAM_KW_RE.search(data, body_start, endobj_pos)
        if stream_match is None:
            objs[obj_num] = PdfObj(dict_bytes=data[body_start:endobj_pos], stream_bytes=None, gen_num=gen_num)
            continue
        dict_bytes = data[body_start:stream_match.start()]
        stream_start = stream_match.end()
        len_match = _LENGTH_INT_RE.search(dict_bytes)
        stream_raw: Optional[bytes] = None
        if len_match is not None:
            declared_len = int(len_match.group(1))
            if stream_start + declared_len <= len(data):
                after = data[stream_start + declared_len : stream_start + declared_len + 32]
                if b"endstream" in after:
                    stream_raw = data[stream_start : stream_start + declared_len]
        if stream_raw is None:
            endstream_match = _ENDSTREAM_KW_RE.search(data, stream_start, endobj_pos)
            if endstream_match is None:
                continue
            raw_slice = data[stream_start:endstream_match.start()]
            if raw_slice.endswith(b"\r\n"):
                raw_slice = raw_slice[:-2]
            elif raw_slice.endswith((b"\n", b"\r")):
                raw_slice = raw_slice[:-1]
            stream_raw = raw_slice
        objs[obj_num] = PdfObj(dict_bytes=dict_bytes, stream_bytes=stream_raw, gen_num=gen_num)
    return objs


def _decode_stream(obj: PdfObj) -> Optional[bytes]:
    if obj.stream_bytes is None:
        return None
    if _FILTER_RE.search(obj.dict_bytes):
        try:
            return _decompress_limited(obj.stream_bytes)
        except zlib.error:
            return None
        except RuntimeError:
            raise PdfExtractError(
                "PDF_DECOMPRESSION_LIMIT",
                "PDF stream exceeds safe decompression limit.",
            ) from None
    if b"/Filter" in obj.dict_bytes:
        return None
    return obj.stream_bytes


def _parse_tounicode_cmap(cmap_bytes: bytes) -> Dict[bytes, str]:
    mapping: Dict[bytes, str] = {}
    for blk in _BFCHAR_BLOCK_RE.finditer(cmap_bytes):
        for pair in _BFCHAR_PAIR_RE.finditer(blk.group(1)):
            src_hex = pair.group(1)
            dst_hex = pair.group(2)
            if len(src_hex) % 2 == 1:
                src_hex = b"0" + src_hex
            if len(dst_hex) % 2 == 1:
                dst_hex = b"0" + dst_hex
            src_b = bytes.fromhex(src_hex.decode("ascii"))
            dst_b = bytes.fromhex(dst_hex.decode("ascii"))
            mapping[src_b] = dst_b.decode("utf-16-be", errors="replace")
    for blk in _BFRANGE_BLOCK_RE.finditer(cmap_bytes):
        for rng in _BFRANGE_LINE_RE.finditer(blk.group(1)):
            lo_hex, hi_hex = rng.group(1), rng.group(2)
            if len(lo_hex) % 2 == 1:
                lo_hex = b"0" + lo_hex
            if len(hi_hex) % 2 == 1:
                hi_hex = b"0" + hi_hex
            width = len(lo_hex) // 2
            src_limit = 1 << (8 * width)
            lo_val = int(lo_hex, 16)
            hi_val = int(hi_hex, 16)
            if hi_val < lo_val or (hi_val - lo_val) > 4096:
                continue
            if rng.group(3) is not None:
                dst_hex = rng.group(3)
                if len(dst_hex) % 2 == 1:
                    dst_hex = b"0" + dst_hex
                dst_width = len(dst_hex) // 2
                dst_limit = 1 << (8 * dst_width)
                dst_start = int(dst_hex, 16)
                for offset in range(hi_val - lo_val + 1):
                    src_val = lo_val + offset
                    dst_val = dst_start + offset
                    if src_val >= src_limit or dst_val >= dst_limit:
                        break
                    src_b = src_val.to_bytes(width, "big")
                    dst_b = dst_val.to_bytes(dst_width, "big")
                    mapping[src_b] = dst_b.decode("utf-16-be", errors="replace")
            elif rng.group(4) is not None:
                arr_items = _HEX_TOKEN_RE.findall(rng.group(4))
                for offset, dst_hex in enumerate(arr_items):
                    src_val = lo_val + offset
                    if src_val > hi_val or src_val >= src_limit:
                        break
                    if len(dst_hex) % 2 == 1:
                        dst_hex = b"0" + dst_hex
                    src_b = src_val.to_bytes(width, "big")
                    dst_b = bytes.fromhex(dst_hex.decode("ascii"))
                    mapping[src_b] = dst_b.decode("utf-16-be", errors="replace")
    return mapping


def _collect_page_font_cmaps(
    objs: Dict[int, PdfObj],
    page_dict: bytes,
    cmap_cache: Optional[Dict[Tuple[int, int], Optional[Dict[bytes, str]]]] = None,
) -> Dict[bytes, Dict[bytes, str]]:
    res_bytes = page_dict
    res_ref = _RESOURCES_REF_RE.search(page_dict)
    if res_ref is not None and int(res_ref.group(1)) in objs:
        res_bytes = objs[int(res_ref.group(1))].dict_bytes

    font_bytes: Optional[bytes] = None
    f_ref = _FONT_REF_RE.search(res_bytes)
    if f_ref is not None and int(f_ref.group(1)) in objs:
        font_bytes = objs[int(f_ref.group(1))].dict_bytes
    else:
        f_dict = _FONT_DICT_RE.search(res_bytes)
        if f_dict is not None:
            font_bytes = f_dict.group(1)
    if not font_bytes:
        return {}

    cmaps: Dict[bytes, Dict[bytes, str]] = {}
    for fm in _FONT_ENTRY_RE.finditer(font_bytes):
        font_name = fm.group(1)
        font_obj_num = int(fm.group(2))
        font_obj = objs.get(font_obj_num)
        if font_obj is None:
            continue
        tu_ref = _TOUNICODE_REF_RE.search(font_obj.dict_bytes)
        if tu_ref is None:
            continue
        tu_obj_num = int(tu_ref.group(1))
        tu_obj = objs.get(tu_obj_num)
        if tu_obj is None:
            continue
        cache_key = (tu_obj_num, tu_obj.gen_num)
        if cmap_cache is not None and cache_key in cmap_cache:
            cached = cmap_cache[cache_key]
        else:
            decoded = _decode_stream(tu_obj)
            parsed = _parse_tounicode_cmap(decoded) if decoded else None
            cached = parsed if parsed else None
            if cmap_cache is not None:
                cmap_cache[cache_key] = cached
        if cached:
            cmaps[font_name] = cached
    return cmaps


def _decode_pdf_bytes_with_cmap(raw: bytes, cmap: Optional[Dict[bytes, str]]) -> str:
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    if cmap:
        key_lens = sorted({len(k) for k in cmap}, reverse=True)
        out: List[str] = []
        idx = 0
        matched_any = False
        while idx < len(raw):
            hit = False
            for klen in key_lens:
                if idx + klen <= len(raw):
                    sub = raw[idx : idx + klen]
                    if sub in cmap:
                        out.append(cmap[sub])
                        idx += klen
                        hit = True
                        matched_any = True
                        break
            if not hit:
                out.append(chr(raw[idx]))
                idx += 1
        if matched_any:
            return "".join(out)
    return raw.decode("latin-1", errors="replace")


def _read_literal_string(buf: bytes, start_idx: int) -> Tuple[bytes, int]:
    """Read a PDF literal string starting right after ``(``; return ``(bytes, next_idx)``."""
    out = bytearray()
    depth = 1
    i = start_idx
    n = len(buf)
    escape_map = {
        ord("n"): ord("\n"),
        ord("r"): ord("\r"),
        ord("t"): ord("\t"),
        ord("b"): ord("\b"),
        ord("f"): ord("\f"),
        ord("("): ord("("),
        ord(")"): ord(")"),
        ord("\\"): ord("\\"),
    }
    while i < n and depth > 0:
        b = buf[i]
        if b == ord("\\"):
            i += 1
            if i >= n:
                break
            nb = buf[i]
            if nb in (ord("\r"), ord("\n")):
                if nb == ord("\r") and i + 1 < n and buf[i + 1] == ord("\n"):
                    i += 1
            elif ord("0") <= nb <= ord("7"):
                oct_digits = [nb]
                j = i + 1
                while j < n and len(oct_digits) < 3 and ord("0") <= buf[j] <= ord("7"):
                    oct_digits.append(buf[j])
                    j += 1
                out.append(int(bytes(oct_digits), 8) & 0xFF)
                i = j - 1
            else:
                out.append(escape_map.get(nb, nb))
        elif b == ord("("):
            depth += 1
            out.append(b)
        elif b == ord(")"):
            depth -= 1
            if depth > 0:
                out.append(b)
        else:
            out.append(b)
        i += 1
    return bytes(out), i


def _read_hex_string(buf: bytes, start_idx: int) -> Tuple[bytes, int]:
    """Read a PDF hex string starting right after ``<``; return ``(bytes, next_idx)``."""
    end_idx = buf.find(b">", start_idx)
    if end_idx == -1:
        return b"", len(buf)
    cleaned = re.sub(rb"\s+", b"", buf[start_idx:end_idx])
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    try:
        raw = bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        raw = b""
    return raw, end_idx + 1


def _extract_text_from_content_stream(
    content: bytes,
    font_cmaps: Dict[bytes, Dict[bytes, str]],
) -> str:
    lines: List[str] = []
    for bt_match in _BT_ET_RE.finditer(content):
        block = bt_match.group(1)
        cur_font: Optional[bytes] = None
        pending_tokens: List[Tuple[str, Any]] = []
        cur_line: List[str] = []
        last_tm_y: Optional[float] = None
        i = 0
        n = len(block)

        def _flush_line() -> None:
            if cur_line:
                lines.append("".join(cur_line))
                cur_line.clear()

        while i < n:
            b = block[i]
            if b in (0, 9, 10, 12, 13, 32):
                i += 1
                continue
            if b == ord("%"):
                nl = block.find(b"\n", i)
                i = n if nl == -1 else nl + 1
                continue
            if b == ord("("):
                s_bytes, i = _read_literal_string(block, i + 1)
                pending_tokens.append(("str", s_bytes))
                continue
            if b == ord("<"):
                if i + 1 < n and block[i + 1] == ord("<"):
                    end_d = block.find(b">>", i + 2)
                    i = n if end_d == -1 else end_d + 2
                    pending_tokens.clear()
                    continue
                h_bytes, i = _read_hex_string(block, i + 1)
                pending_tokens.append(("str", h_bytes))
                continue
            if b == ord("["):
                arr_items: List[Tuple[str, Any]] = []
                i += 1
                while i < n:
                    ab = block[i]
                    if ab in (0, 9, 10, 12, 13, 32):
                        i += 1
                        continue
                    if ab == ord("]"):
                        i += 1
                        break
                    if ab == ord("("):
                        s_bytes, i = _read_literal_string(block, i + 1)
                        arr_items.append(("str", s_bytes))
                        continue
                    if ab == ord("<"):
                        h_bytes, i = _read_hex_string(block, i + 1)
                        arr_items.append(("str", h_bytes))
                        continue
                    j = i
                    while j < n and block[j] not in (0, 9, 10, 12, 13, 32, ord("]"), ord("("), ord("<")):
                        j += 1
                    tok = block[i:j]
                    try:
                        arr_items.append(("num", float(tok)))
                    except ValueError:
                        pass
                    i = j
                pending_tokens.append(("arr", arr_items))
                continue
            if b == ord("/"):
                j = i + 1
                while j < n and block[j] not in (0, 9, 10, 12, 13, 32, ord("/"), ord("("), ord("["), ord("<")):
                    j += 1
                pending_tokens.append(("name", block[i + 1 : j]))
                i = j
                continue

            j = i
            while j < n and block[j] not in (0, 9, 10, 12, 13, 32, ord("/"), ord("("), ord("["), ord("<"), ord("%")):
                j += 1
            word = block[i:j]
            i = j

            if word == b"Tf":
                for kind, val in pending_tokens:
                    if kind == "name":
                        cur_font = val
                pending_tokens.clear()
            elif word == b"Tj":
                cmap = font_cmaps.get(cur_font) if cur_font is not None else None
                for kind, val in pending_tokens:
                    if kind == "str":
                        cur_line.append(_decode_pdf_bytes_with_cmap(val, cmap))
                pending_tokens.clear()
            elif word == b"TJ":
                cmap = font_cmaps.get(cur_font) if cur_font is not None else None
                for kind, val in pending_tokens:
                    if kind == "arr":
                        for item_kind, item_val in val:
                            if item_kind == "str":
                                cur_line.append(_decode_pdf_bytes_with_cmap(item_val, cmap))
                            elif item_kind == "num" and item_val <= -120.0:
                                cur_line.append(" ")
                pending_tokens.clear()
            elif word in (b"'", b'"'):
                _flush_line()
                cmap = font_cmaps.get(cur_font) if cur_font is not None else None
                for kind, val in pending_tokens:
                    if kind == "str":
                        cur_line.append(_decode_pdf_bytes_with_cmap(val, cmap))
                pending_tokens.clear()
            elif word == b"T*":
                _flush_line()
                pending_tokens.clear()
            elif word in (b"Td", b"TD"):
                nums = [float(v) for k, v in pending_tokens if k == "num"]
                if len(nums) >= 2 and abs(nums[-1]) > 0.1:
                    _flush_line()
                elif len(nums) >= 2 and nums[-2] > 1.0 and cur_line and not cur_line[-1].endswith(" "):
                    cur_line.append(" ")
                pending_tokens.clear()
            elif word == b"Tm":
                nums = [float(v) for k, v in pending_tokens if k == "num"]
                if len(nums) >= 6:
                    y_val = nums[5]
                    if last_tm_y is not None and abs(y_val - last_tm_y) > 0.5:
                        _flush_line()
                    last_tm_y = y_val
                pending_tokens.clear()
            else:
                try:
                    pending_tokens.append(("num", float(word)))
                except ValueError:
                    pending_tokens.clear()

        _flush_line()
    return "\n".join(line.strip() for line in lines if line.strip())


def _collect_page_order(objs: Dict[int, PdfObj]) -> List[int]:
    pages_root: Optional[int] = None
    for obj in objs.values():
        if _TYPE_CATALOG_RE.search(obj.dict_bytes):
            pm = _PAGES_REF_RE.search(obj.dict_bytes)
            if pm is not None:
                pages_root = int(pm.group(1))
                break

    ordered: List[int] = []
    visited: Set[int] = set()

    def _walk_pages(obj_num: int, depth: int) -> None:
        if depth > _MAX_PAGES_DEPTH or obj_num in visited:
            return
        visited.add(obj_num)
        node = objs.get(obj_num)
        if node is None:
            return
        if _TYPE_PAGES_RE.search(node.dict_bytes) or _KIDS_ARRAY_RE.search(node.dict_bytes):
            kids_m = _KIDS_ARRAY_RE.search(node.dict_bytes)
            if kids_m is None:
                return
            for rm in _REF_RE.finditer(kids_m.group(1)):
                _walk_pages(int(rm.group(1)), depth + 1)
        elif _TYPE_PAGE_RE.search(node.dict_bytes):
            ordered.append(obj_num)

    if pages_root is not None:
        _walk_pages(pages_root, 0)

    if not ordered:
        for obj_num in sorted(objs):
            if _TYPE_PAGE_RE.search(objs[obj_num].dict_bytes):
                ordered.append(obj_num)
    return ordered


def _extract_with_pure_python(data: bytes) -> Tuple[str, List[str]]:
    objs = _parse_pdf_objects(data)
    if not objs:
        raise RuntimeError("No indirect PDF objects found")
    page_ids = _collect_page_order(objs)
    if not page_ids:
        raise RuntimeError("No PDF /Page objects found")

    cmap_cache: Dict[Tuple[int, int], Optional[Dict[bytes, str]]] = {}
    texts: List[str] = []
    for page_id in page_ids:
        page_obj = objs[page_id]
        content_refs: List[int] = []
        arr_m = _CONTENTS_ARR_RE.search(page_obj.dict_bytes)
        if arr_m is not None:
            content_refs = [int(rm.group(1)) for rm in _REF_RE.finditer(arr_m.group(1))]
        else:
            single_m = _CONTENTS_REF_RE.search(page_obj.dict_bytes)
            if single_m is not None:
                content_refs = [int(single_m.group(1))]

        cmaps = _collect_page_font_cmaps(objs, page_obj.dict_bytes, cmap_cache=cmap_cache)
        chunks: List[str] = []
        for cref in content_refs:
            cobj = objs.get(cref)
            if cobj is None:
                continue
            decoded = _decode_stream(cobj)
            if decoded is not None:
                page_chunk = _extract_text_from_content_stream(decoded, cmaps)
                if page_chunk:
                    chunks.append(page_chunk)
        texts.append("\n".join(chunks))
    return "pure-python-zlib", texts


def extract_pdf_pages(
    pdf_path: Path,
    *,
    backend: str = "auto",
    ocr: bool = False,
    ocr_pages: Optional[str] = None,
    ocr_dpi: int = 200,
) -> Dict[str, Any]:
    """Audit *pdf_path*, extract page-indexed text, and return a zero-host-path payload."""
    audit, pdf_bytes = audit_and_read_pdf(pdf_path)

    selected_pages = _parse_ocr_pages(ocr_pages)
    if type(ocr_dpi) is not int or not 72 <= ocr_dpi <= 400:
        raise PdfExtractError("INVALID_OCR_DPI", "OCR resolution must be an integer from 72 to 400 dpi.")
    if ocr is True or backend == "vision-ocr":
        order = ("vision-ocr",)
    elif backend == "auto":
        order = ("pypdf", "pdfkit", "pdftotext", "pure")
    elif backend in ("pypdf", "pdfkit", "pdftotext", "pure"):
        order = (backend,)
    else:
        raise PdfExtractError("INVALID_BACKEND", "Unsupported PDF extraction backend requested.")

    used_backend: Optional[str] = None
    page_texts: Optional[List[str]] = None
    failures: List[str] = []

    for candidate in order:
        try:
            if candidate == "vision-ocr":
                selected_pages, page_texts = _extract_with_vision_ocr_swift(
                    pdf_bytes, ocr_pages=selected_pages, ocr_dpi=ocr_dpi)
                used_backend = "macos-vision-ocr"
            elif candidate == "pypdf":
                used_backend, page_texts = _extract_with_pypdf(pdf_bytes)
            elif candidate == "pdfkit":
                used_backend, page_texts = _extract_with_pdfkit_swift(pdf_bytes)
            elif candidate == "pdftotext":
                used_backend, page_texts = _extract_with_pdftotext(pdf_bytes)
            elif candidate == "pure":
                used_backend, page_texts = _extract_with_pure_python(pdf_bytes)
            break
        except PdfExtractError:
            raise
        except (
            LookupError,
            RuntimeError,
            OSError,
            subprocess.SubprocessError,
            ValueError,
            ArithmeticError,
            AttributeError,
        ) as exc:
            failures.append(f"{candidate}:{type(exc).__name__}")

    if used_backend is None or page_texts is None:
        summary = ", ".join(failures) or "no backend succeeded"
        raise PdfExtractError(
            "NO_PDF_BACKEND_AVAILABLE",
            f"Unable to extract PDF text ({summary}). Install pypdf, add pdftotext to PATH, "
            "or run on macOS host with Swift PDFKit.",
        )

    pages_payload: List[Dict[str, Any]] = []
    non_empty = 0
    is_ocr = used_backend == "macos-vision-ocr"
    for idx, text in enumerate(page_texts, start=1):
        clean_text = text.replace("\r\n", "\n").replace("\r", "\n")
        if is_ocr and selected_pages is not None:
            idx = selected_pages[idx - 1]
            if _HOST_PATH_RE.search(clean_text):
                raise PdfExtractError("OUTPUT_PATH_LEAK_BLOCKED", "Blocked OCR text containing a host path.")
        if clean_text.strip():
            non_empty += 1
        pages_payload.append({"page": idx, "text": clean_text})

    result: Dict[str, Any] = {
        "schema": EXTRACT_SCHEMA,
        "backend": used_backend,
        "pdf_sha256": audit.sha256,
        "pdf_byte_size": audit.byte_size,
        "page_count": len(pages_payload),
        "non_empty_pages": non_empty,
        "pages": pages_payload,
    }
    if is_ocr:
        result["ocr_pages"] = selected_pages
    meta_probe = {k: v for k, v in result.items() if k != "pages"}
    if _HOST_PATH_RE.search(json.dumps(meta_probe, ensure_ascii=False, allow_nan=False)):
        raise PdfExtractError(
            "OUTPUT_PATH_LEAK_BLOCKED",
            "Blocked extraction output containing a host filesystem path.",
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="extract_pdf_text_pages.py",
        description="Extract page-by-page text and SHA-256 from a local PDF file (zero host paths in JSON).",
    )
    parser.add_argument("--pdf", type=Path, required=True, help="Local regular PDF file path.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON output file path (writes to stdout when omitted).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "pypdf", "pdfkit", "pdftotext", "pure", "vision-ocr"),
        default="auto",
        help="PDF extraction backend selection (default: auto).",
    )
    parser.add_argument("--ocr", action="store_true", help="Explicitly run local macOS Vision OCR.")
    parser.add_argument("--ocr-pages", help="1-based pages and ranges, e.g. 1,3-5 (default all, up to 50).")
    parser.add_argument("--ocr-dpi", default=200,
                        type=lambda raw: int(raw) if re.fullmatch(r"[0-9]{2,3}", raw) else None,
                        help="Raster resolution in dpi (72 to 400, default 200).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.out is not None:
            _validate_output_path(args.out)
            if _paths_conflict(args.pdf, args.out):
                raise PdfExtractError(
                    "OUTPUT_CONFLICTS_WITH_INPUT",
                    "Target --out path must not match --pdf input path.",
                )
        payload = extract_pdf_pages(args.pdf, backend=args.backend, ocr=args.ocr,
                                    ocr_pages=args.ocr_pages, ocr_dpi=args.ocr_dpi)
        if args.out is not None:
            _atomic_write_json(args.out, payload)
            print(
                f"OK [PDF_EXTRACT] backend={payload['backend']} "
                f"pages={payload['page_count']} non_empty={payload['non_empty_pages']} "
                f"pdf_sha256={payload['pdf_sha256']}"
            )
        else:
            sys.stdout.write(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        return 0
    except PdfExtractError as exc:
        print(f"FAIL [{exc.code}] {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

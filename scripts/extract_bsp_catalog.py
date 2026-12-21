#!/usr/bin/env python
"""S3-CAT-6: trích danh mục implant / ống dẫn (sleeve) / bộ khoan từ gói cài BlueSky Plan 4
thành DỮ LIỆU THAM CHIẾU NỘI BỘ (cột nguồn trung tính ``source`` = BlueSky).

Giới hạn cứng (không được vượt):
- Không giải mã, không vượt DRM/giấy phép/kích hoạt, không đăng nhập hay tải từ máy chủ.
- Chỉ đọc bản sao trong RAM của tệp ``catalog_*.bsc`` có chữ ký bản ghi ZIP bị đổi
  (4 byte đầu mỗi local-file-header = 4 byte đầu của tệp). Dữ liệu vẫn là deflate thô.
- Che trường password trong INSERT trước khi giải mã SQL, bỏ cột trước khi thực thi.
  Không ghi log, lưu bản sao .bsc hoặc ghi dump ra đĩa.
- Không đụng vào tệp thực thi.

Đầu ra (ngoài repo, mặc định ``<Desktop>/implant/bsr_catalog_extract``):
  raw/…                         handpieces.xml và các mục cho phép sau giải nén
  manifest.json                 sha256 của archive và mọi tệp trích/giải nén
  bsp_catalog.sqlite            CSDL chỉ-đọc, KHÔNG có cột password
  staging/<vendor>/*.csv        bố cục cột S3-CAT-5 + ``source`` + ``source_detail``

Chỉ dùng để đối chiếu nội bộ. Loader không tự chặn theo nguồn BlueSky.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from import_vendor_catalog import (  # noqa: E402
    DRILL_STEP_CSV_COLUMNS,
    IMPLANT_CSV_COLUMNS,
    SLEEVE_CSV_COLUMNS,
)

SOURCE_NAME = "BlueSky"
ARCHIVE_CATALOG_DIR = "BlueSkyPlan/BlueSkyPlan4/catalog"
ARCHIVE_MEMBERS = (
    ARCHIVE_CATALOG_DIR + "/catalog_8_10.bsc",
    "BlueSkyPlan/BlueSkyPlan4/handpieces.xml",
)
MAIN_BSC_NAME = "catalog_8_10.bsc"
DUMP_MEMBER = "data/dbdump.sql"
# Chỉ các tệp này được ghi ra đĩa sau giải nén (tên khác chỉ được kiểm CRC rồi bỏ).
# dbdump.sql chỉ đi qua bộ lọc INSERT, không ghi ra đĩa.
WRITE_MEMBERS = ("data/create.sql", "version.txt", "packages.txt", "supportedKits.xml")
DEFAULT_VENDORS = ("OSSTEM", "Dentium", "Straumann")
PASSWORD_COLUMN = "password"

STAGING_EXTRA_COLUMNS = ("source", "source_detail")

_ALLOWED_STATEMENT_PREFIXES = (
    "BEGIN",
    "COMMIT",
    "CREATE TABLE",
    "CREATE INDEX",
    "CREATE UNIQUE INDEX",
    "INSERT INTO",
)


class BscError(ValueError):
    """Lỗi đọc .bsc / dump; thông điệp không bao giờ chứa giá trị dữ liệu."""


class OutPathError(ValueError):
    """Đường dẫn đầu ra không hợp lệ (ví dụ nằm trong repo)."""


# --------------------------------------------------------------------------------------
# Hạ tầng chung
# --------------------------------------------------------------------------------------

def default_out_dir() -> Path:
    return Path.home() / "Desktop" / "implant" / "bsr_catalog_extract"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_path(directory: Path, flag: str) -> Optional[Path]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        proc = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", flag], capture_output=True,
            env={**env, "PYTHONUTF8": "1"},
        )
    except FileNotFoundError:
        return None  # Portable installations may have no Git executable.
    if proc.returncode or not proc.stdout.strip():
        return None
    return (directory / os.fsdecode(proc.stdout.rstrip(b"\r\n"))).resolve()


def validate_out_dir(out: Path, *, repo_root: Path = REPO_ROOT) -> Path:
    """Từ chối mọi đường dẫn nằm trong repo (dữ liệu BlueSky không được vào git)."""
    resolved = out.resolve()
    repo = repo_root.resolve()
    ancestors = (resolved, *resolved.parents)
    existing = next((p for p in ancestors if p.is_dir()), None)
    if existing is None:
        raise OutPathError("Không xác định được thư mục cha của đầu ra.")
    checkout = _git_path(existing, "--show-toplevel")
    common = _git_path(repo, "--git-common-dir")
    roots = [repo]
    if common is not None and common.name == ".git":
        roots.append(common.parent)
    # samefile also catches APFS case aliases, including a missing leaf under
    # an existing differently cased directory. A .git file marks linked trees.
    def inside(root: Path) -> bool:
        return resolved.is_relative_to(root) or (
            root.exists() and any(p.exists() and p.samefile(root) for p in ancestors)
        )

    if checkout is not None or any((p / ".git").exists() for p in ancestors) or any(map(inside, roots)):
        raise OutPathError("Từ chối: thư mục đầu ra nằm trong repo; dữ liệu BlueSky phải ở ngoài repo.")
    return resolved


def output_path(out: Path, *parts: str) -> Path:
    """Keep generated files below the checked root even on a reused output tree."""
    root = out.resolve()
    path = out.joinpath(*parts)
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
        raise OutPathError("Từ chối liên kết chuyển hướng đầu ra.")
    for directory in (resolved, *resolved.parents):
        if (directory / ".git").exists():
            raise OutPathError("Thư mục đầu ra chứa checkout Git.")
        if directory == root:
            break
    return path


# --------------------------------------------------------------------------------------
# Đọc .bsc (ZIP có chữ ký local header bị đổi)
# --------------------------------------------------------------------------------------

_LOCAL_STRUCT = struct.Struct("<HHHHHIIIHH")
_DD_SIG = b"PK\x07\x08"


def _inflate(data: memoryview) -> Iterator[Tuple[int, bytes]]:
    """Yield compressed offset and output chunk. Never inflate the full dump at once."""
    decoder = zlib.decompressobj(-15)
    for start in range(0, len(data), 16384):
        block = data[start:start + 16384]
        try:
            chunk = decoder.decompress(block)
        except zlib.error:
            raise BscError("Dữ liệu deflate hỏng.") from None
        yield start + len(block) - len(decoder.unused_data), chunk
        if decoder.eof:
            return
    raise BscError("Luồng deflate không kết thúc.")


def _dump_statements(data: memoryview) -> Iterator[bytearray]:
    """Split the dump at unquoted semicolons, including across deflate blocks."""
    pending = bytearray()
    quoted = False
    for _, chunk in _inflate(data):
        start = 0
        for token in re.finditer(rb"[';]", chunk):
            if token[0] == b"'":
                quoted = not quoted  # Escaped '' toggles twice.
            elif not quoted:
                pending.extend(chunk[start:token.end()])
                yield pending
                pending = bytearray()
                start = token.end()
        pending.extend(chunk[start:])
    if pending.strip():
        raise BscError("Dump kết thúc giữa một câu lệnh.")


def _dump_lines(data: memoryview) -> Iterator[str]:
    """Mask a password by byte offsets before producing any SQL text."""
    layouts: Dict[str, Tuple[int, Optional[int]]] = {"sqlite_sequence": (2, None)}
    try:
        for raw in _dump_statements(data):
            if raw.startswith(b"\xef\xbb\xbf"):
                del raw[:3]
            if raw.lstrip()[:6].upper() == b"INSERT":
                insert = _INSERT_BYTES_RE.fullmatch(raw)
                if not insert:
                    raise BscError("Không phân tích được INSERT.")
                table = insert[1].decode("ascii").lower()
                if table not in layouts:
                    raise BscError("INSERT thiếu khai báo bảng.")
                count, password = layouts[table]
                if password is not None:
                    start, end = insert.span(2)
                    spans = list(_field_spans(memoryview(raw)[start:end]))
                    if len(spans) != count:
                        raise BscError("Số trường INSERT không khớp CREATE.")
                    left, right = spans[password]
                    raw[start + left:start + right] = b"NULL"
            stmt = raw.decode("utf-8").strip()
            if stmt.upper().startswith("CREATE TABLE"):
                table, count, password, _ = _table_layout(stmt)
                layouts[table] = count, password
            yield stmt + "\n"
    except UnicodeDecodeError:
        raise BscError("Dump không phải UTF-8.") from None


def read_bsc(data: bytes, *, hashes: Optional[Dict[str, str]] = None) -> Dict[str, Union[bytes, Iterator[str]]]:
    """Verify the entire archive before exposing the SQL dump as a line iterator.

    Chữ ký local header = 4 byte đầu tệp. Kích thước trong local header = 0 (data descriptor),
    nên giải nén deflate thô từ đầu dữ liệu và lấy ``unused_data`` làm ranh giới.
    """
    if len(data) < 34:
        raise BscError("Tệp .bsc quá ngắn.")
    sig = bytes(data[:4])
    out: Dict[str, Union[bytes, Iterator[str]]] = {}
    pos = 0
    n = len(data)
    view = memoryview(data)
    while pos + 30 <= n and bytes(view[pos:pos + 4]) == sig:
        _ver, flag, method, _t, _d, crc_h, csize_h, usize_h, namelen, extralen = _LOCAL_STRUCT.unpack(
            bytes(view[pos + 4:pos + 30])
        )
        name_end = pos + 30 + namelen
        data_start = name_end + extralen
        if data_start > n:
            raise BscError("Header cắt cụt.")
        raw_name = bytes(view[pos + 30:name_end])
        try:
            name = raw_name.decode("utf-8")
        except UnicodeDecodeError:
            raise BscError("Tên mục không phải UTF-8.")
        if method != 8:
            raise BscError("Phương thức nén không phải deflate (8).")
        has_dd = bool(flag & 0x0008)
        digest = hashlib.sha256()
        payload = bytearray()
        crc_actual = size = 0
        for consumed, chunk in _inflate(view[data_start:]):
            crc_actual = zlib.crc32(chunk, crc_actual)
            size += len(chunk)
            digest.update(chunk)
            if name != DUMP_MEMBER:
                payload.extend(chunk)
        nxt = data_start + consumed
        if has_dd:
            if bytes(view[nxt:nxt + 4]) != _DD_SIG or nxt + 16 > n:
                raise BscError("Thiếu data descriptor.")
            crc_d, csize_d, usize_d = struct.unpack("<III", bytes(view[nxt + 4:nxt + 16]))
            if csize_d != consumed or usize_d != size:
                raise BscError("Kích thước trong data descriptor không khớp.")
            expected = crc_d
            pos = nxt + 16
        else:
            expected = crc_h
            if csize_h != consumed or usize_h != size:
                raise BscError("Kích thước trong local header không khớp.")
            pos = nxt
        if crc_actual != expected:
            raise BscError("CRC32 không khớp (tệp bị loại hoàn toàn).")
        if name in out:
            raise BscError("Tên mục trùng lặp.")
        if not name.endswith("/"):
            if hashes is not None:
                hashes[name] = digest.hexdigest()
            out[name] = _dump_lines(view[data_start:nxt]) if name == DUMP_MEMBER else bytes(payload)
    if not out:
        raise BscError("Không đọc được mục nào.")
    return out


# --------------------------------------------------------------------------------------
# Dump SQL -> SQLite (không password)
# --------------------------------------------------------------------------------------

def _field_spans(text: Union[str, memoryview]) -> Iterator[Tuple[int, int]]:
    """Locate top-level fields without copying or decoding their contents."""
    depth = 0
    in_q = False
    start = 0
    quote, opening, closing, comma = "'()," if isinstance(text, str) else b"'(),"
    for i, c in enumerate(text):
        if c == quote:
            in_q = not in_q
        elif in_q:
            continue
        elif c == opening:
            depth += 1
        elif c == closing:
            depth -= 1
            if depth < 0:
                raise BscError("Dư dấu đóng ngoặc trong câu lệnh SQL.")
        elif c == comma and depth == 0:
            yield start, i
            start = i + 1
    if in_q or depth != 0:
        raise BscError("Câu lệnh SQL không cân (ngoặc/nháy).")
    yield start, len(text)


SqlInput = Union[str, Iterable[str]]


def iter_sql_statements(text: SqlInput) -> Iterator[str]:
    buf: List[str] = []
    lines = io.StringIO(text) if isinstance(text, str) else text
    for index, line in enumerate(lines):
        if index == 0:
            line = line.lstrip("\ufeff")
        buf.append(line)
        if line.rstrip().endswith(";"):
            stmt = "".join(buf)
            if sqlite3.complete_statement(stmt):
                yield stmt.strip()
                buf = []
    if "".join(buf).strip():
        raise BscError("Dump kết thúc giữa một câu lệnh.")


_CREATE_RE = re.compile(r'^CREATE TABLE\s+(?:IF NOT EXISTS\s+)?["`\[]?(\w+)["`\]]?\s*\((.*)\)\s*;?\s*$', re.DOTALL | re.IGNORECASE)
_INSERT_RE = re.compile(r'^INSERT INTO\s+["`\[]?(\w+)["`\]]?\s+VALUES\s*\((.*)\)\s*;\s*$', re.DOTALL | re.IGNORECASE)
_INSERT_BYTES_RE = re.compile(rb"^\s*" + _INSERT_RE.pattern[1:].encode("ascii"), re.DOTALL | re.IGNORECASE)
_CONSTRAINT_WORDS = ("PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "CONSTRAINT")


def _column_name(item: str) -> Optional[str]:
    tok = item.strip()
    if not tok:
        return None
    if tok[0] in "'\"`[":
        close = "]" if tok[0] == "[" else tok[0]
        end = tok.find(close, 1)
        return tok[1:end] if end > 0 else None
    first = tok.split(None, 1)[0]
    return None if first.upper() in _CONSTRAINT_WORDS else first


def _has_table(db: sqlite3.Connection, name: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None


def _table_layout(stmt: str) -> Tuple[str, int, Optional[int], List[str]]:
    match = _CREATE_RE.fullmatch(stmt)
    if not match:
        raise BscError("Không phân tích được CREATE TABLE.")
    body = match[2]
    keep = []
    count = 0
    password = None
    for start, end in _field_spans(body):
        item = body[start:end]
        name = _column_name(item)
        if name is not None and name.lower() == PASSWORD_COLUMN:
            if password is not None:
                raise BscError("Cột password trùng lặp.")
            password = count
        else:
            keep.append(item)
        if name is not None:
            count += 1
    return match[1].lower(), count, password, keep


def load_dump_without_password(sql_text: SqlInput, db: sqlite3.Connection) -> Dict[str, Any]:
    """Thực thi dump vào ``db`` sau khi bỏ cột password; trả thống kê (không chứa giá trị)."""
    password_idx: Dict[str, int] = {}
    ncols: Dict[str, int] = {}
    rows_per_table: Dict[str, int] = {}
    stmts = 0
    db.isolation_level = None
    db.execute("BEGIN")
    for stmt in iter_sql_statements(sql_text):
        up = stmt[:len('DELETE FROM "SQLITE_SEQUENCE";')].upper()
        if up.rstrip(";").strip() == 'DELETE FROM "SQLITE_SEQUENCE"':
            db.execute('DELETE FROM "sqlite_sequence";') if _has_table(db, "sqlite_sequence") else None
            continue
        if not up.startswith(_ALLOWED_STATEMENT_PREFIXES):
            raise BscError("Câu lệnh ngoài danh sách cho phép.")
        if up.startswith(("BEGIN", "COMMIT")):
            continue
        if up.startswith("CREATE TABLE"):
            tname, count, password, keep = _table_layout(stmt)
            ncols[tname] = count
            if password is not None:
                password_idx[tname] = password
                stmt = 'CREATE TABLE "%s" (%s);' % (tname, ",".join(keep))
        elif up.startswith("INSERT INTO"):
            m = _INSERT_RE.match(stmt)
            if not m:
                raise BscError("Không phân tích được INSERT.")
            tname = m.group(1).lower()
            rows_per_table[tname] = rows_per_table.get(tname, 0) + 1
            if tname in password_idx:
                # Only single-row INSERTs are supported. Reject extra tuples
                # before removing the field to avoid passing any unfiltered row.
                body = m[2]
                spans = list(_field_spans(body))
                if len(spans) != ncols.get(tname, -1):
                    raise BscError("Số trường INSERT không khớp CREATE (bảng %s)." % tname)
                del spans[password_idx[tname]]
                vals = [body[start:end] for start, end in spans]
                stmt = 'INSERT INTO "%s" VALUES(%s);' % (tname, ",".join(vals))
        try:
            db.execute(stmt)
        except sqlite3.Error as exc:
            raise BscError("SQLite từ chối một câu lệnh (%s)." % type(exc).__name__) from None
        if up.startswith("CREATE TABLE"):
            # Reject any column spelling the parser missed before the first INSERT.
            _check_table_columns(db, tname)
        stmts += 1
    db.execute("COMMIT")
    return {"statements": stmts, "rows_per_table": rows_per_table, "password_columns_dropped": sorted(password_idx)}


def _check_table_columns(db: sqlite3.Connection, tname: str) -> None:
    for col in db.execute('PRAGMA table_info("%s")' % tname.replace('"', '""')):
        if str(col[1]).lower() == PASSWORD_COLUMN:
            raise BscError("CSDL đầu ra vẫn còn cột password.")


def assert_no_password_column(db: sqlite3.Connection) -> None:
    for (tname,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        _check_table_columns(db, tname)


def _check_catalog_schema(db: sqlite3.Connection, vendors_spec: str) -> None:
    """Require columns used by staging and crosswalk before replacing any file."""
    required = {
        "implants": "implantID vendor_name length occlusal_diameter appical_diameter",
        "implant_platforms": "implantID platformID",
        "platforms": "platformID platform_name",
        "kits": "kit_name vendor_name is_old_kit is_default_old_kit is_custom",
        "implant_kits": "implantID kit_name metal_cylinderID offset",
        "metal_cylinders": "metal_cylinderID bsb_part_id height outer_diameter inner_diameter lip_height",
        "drills": "drillID length",
        "drill_sequences": "implantID kit_name sequence_no ord drillID",
    }
    for table, columns in required.items():
        actual = {r[1].lower() for r in db.execute(f'PRAGMA table_info("{table}")')}
        if not set(columns.lower().split()) <= actual:
            raise BscError(f"Catalog thiếu bảng hoặc cột bắt buộc trong {table}.")
    if not select_vendors(db, vendors_spec):
        raise BscError("Catalog không có hãng implant để trích.")


def build_sqlite(sql_text: SqlInput, db_path: Path, *, vendors_spec: str = "all") -> Dict[str, Any]:
    """Dựng ``bsp_catalog.sqlite`` (ghi tệp tạm rồi đổi tên, chmod chỉ-đọc)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=db_path.parent) as work:
        tmp = Path(work) / db_path.name
        conn = sqlite3.connect(str(tmp))
        try:
            stats = load_dump_without_password(sql_text, conn)
            assert_no_password_column(conn)
            _check_catalog_schema(conn, vendors_spec)
        finally:
            conn.close()
        tmp.chmod(0o444)
        # Windows refuses replacement of a read-only destination.
        old_mode = db_path.stat().st_mode if os.name == "nt" and db_path.exists() else None
        if old_mode is not None:
            db_path.chmod(0o644)
        try:
            os.replace(tmp, db_path)
        except OSError:
            if old_mode is not None:
                db_path.chmod(old_mode)
            raise
        return stats


# --------------------------------------------------------------------------------------
# Trích từ archive
# --------------------------------------------------------------------------------------

def _read_archive_member(archive: Path, member: str) -> bytes:
    """Read one member via stdout. Never persist the compressed database."""
    cmd = ["tar", "-xOf", str(archive), member]
    proc = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={**os.environ, "PYTHONUTF8": "1"})
    if proc.returncode != 0:
        raise BscError("tar không giải nén được archive (mã %d)." % proc.returncode)
    if not proc.stdout:
        raise BscError("Archive thiếu mục: " + member)
    return proc.stdout


# --------------------------------------------------------------------------------------
# Staging CSV (bố cục S3-CAT-5 + cột nguồn trung tính)
# --------------------------------------------------------------------------------------

def fmt_num(value: Any) -> str:
    if value is None or value == "":
        return ""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return ""
    s = ("%.6f" % f).rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def safe_dirname(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
    return cleaned or "vendor"


def vendor_kits(db: sqlite3.Connection, vendor: str) -> List[str]:
    return [r[0] for r in db.execute("SELECT kit_name FROM kits WHERE vendor_name=? ORDER BY kit_name", (vendor,))]


def select_vendors(db: sqlite3.Connection, spec: str) -> List[str]:
    existing = [r[0] for r in db.execute(
        "SELECT DISTINCT vendor_name FROM implants WHERE vendor_name IS NOT NULL ORDER BY vendor_name")]
    if spec.strip().lower() == "all":
        return existing
    wanted = [v.strip() for v in spec.split(",") if v.strip()]
    lower = {v.lower(): v for v in existing}
    out: List[str] = []
    for w in wanted:
        if w.lower() not in lower:
            raise BscError("Không có nhà sản xuất trong catalog: " + w)
        out.append(lower[w.lower()])
    return out


def _write_csv(path: Path, columns: Sequence[str], rows: List[Dict[str, str]]) -> None:
    output_path(path.parent, path.name)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([r.get(c, "") for c in columns])


def write_staging(db: sqlite3.Connection, vendor: str, out_dir: Path, source_detail: str) -> Dict[str, int]:
    """Ghi 3 CSV cho một nhà sản xuất. Trường BlueSky không có -> để trống (không đoán)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = {"source": SOURCE_NAME, "source_detail": source_detail}

    plats: Dict[str, List[str]] = {}
    for iid, pname in db.execute(
        "SELECT ip.implantID, p.platform_name FROM implant_platforms ip JOIN platforms p USING(platformID) "
        "JOIN implants i USING(implantID) WHERE i.vendor_name=? ORDER BY ip.implantID, p.platform_name", (vendor,)
    ):
        plats.setdefault(iid, []).append(str(pname))
    implant_rows: List[Dict[str, str]] = []
    for iid, length, occ, app in db.execute(
        "SELECT implantID, length, occlusal_diameter, appical_diameter FROM implants WHERE vendor_name=? ORDER BY implantID",
        (vendor,),
    ):
        row = {c: "" for c in IMPLANT_CSV_COLUMNS}
        row.update(ref=iid, platform="|".join(plats.get(iid, [])), diameter_mm=fmt_num(occ),
                   apex_diameter_mm=fmt_num(app), length_mm=fmt_num(length))
        row.update(extra)
        implant_rows.append(row)
    cols_impl = tuple(IMPLANT_CSV_COLUMNS) + STAGING_EXTRA_COLUMNS
    _write_csv(out_dir / "vendor_implants.csv", cols_impl, implant_rows)

    # Sleeve: các metal_cylinder được nối qua bộ kit CỦA CHÍNH nhà sản xuất (implant_kits).
    sleeve_rows: List[Dict[str, str]] = []
    for mid, part, h, od, idia, lip_h in db.execute(
        "SELECT DISTINCT m.metal_cylinderID, m.bsb_part_id, m.height, m.outer_diameter, m.inner_diameter, m.lip_height "
        "FROM implant_kits ik JOIN kits k USING(kit_name) JOIN metal_cylinders m USING(metal_cylinderID) "
        "WHERE k.vendor_name=? ORDER BY m.metal_cylinderID", (vendor,)
    ):
        row = {c: "" for c in SLEEVE_CSV_COLUMNS}
        row.update(ref=part if part else str(mid), inner_diameter_mm=fmt_num(idia),
                   outer_diameter_mm=fmt_num(od), height_mm=fmt_num(h), lip_height_mm=fmt_num(lip_h))
        row.update(extra)
        sleeve_rows.append(row)
    cols_sl = tuple(SLEEVE_CSV_COLUMNS) + STAGING_EXTRA_COLUMNS
    _write_csv(out_dir / "vendor_sleeves.csv", cols_sl, sleeve_rows)

    step_rows: List[Dict[str, str]] = []
    for kit, iid, seq, ordv, drill, part in db.execute(
        "SELECT s.kit_name, s.implantID, s.sequence_no, s.ord, s.drillID, m.bsb_part_id "
        "FROM drill_sequences s JOIN kits k USING(kit_name) JOIN implants i ON i.implantID=s.implantID "
        "LEFT JOIN implant_kits ik ON ik.implantID=s.implantID AND ik.kit_name=s.kit_name "
        "LEFT JOIN metal_cylinders m ON m.metal_cylinderID=ik.metal_cylinderID "
        "WHERE k.vendor_name=? AND i.vendor_name=? ORDER BY s.kit_name, s.implantID, s.sequence_no, s.ord",
        (vendor, vendor),
    ):
        row = {c: "" for c in DRILL_STEP_CSV_COLUMNS}
        row.update(protocol_id="%s|%s|seq%s" % (kit, iid, seq), implant_ref=iid, sleeve_ref=part or "",
                   step_index=str(int(ordv) + 1), drill_ref=drill or "")
        row.update(extra)
        step_rows.append(row)
    cols_st = tuple(DRILL_STEP_CSV_COLUMNS) + STAGING_EXTRA_COLUMNS
    _write_csv(out_dir / "vendor_drill_steps.csv", cols_st, step_rows)
    return {"implants": len(implant_rows), "sleeves": len(sleeve_rows), "drill_steps": len(step_rows)}


# --------------------------------------------------------------------------------------
# Điều phối
# --------------------------------------------------------------------------------------

def run_extraction(archive: Path, out: Path, vendors_spec: str = ",".join(DEFAULT_VENDORS),
                   *, repo_root: Path = REPO_ROOT, bsc_override: Optional[Path] = None) -> Dict[str, Any]:
    """Chạy toàn bộ quy trình. ``bsc_override`` (dùng cho test) bỏ qua bước tar và đọc thẳng bản sao .bsc."""
    t0 = time.time()
    out = validate_out_dir(out, repo_root=repo_root)
    manifest: Dict[str, Any] = {"schema": "implantvn.bsp_catalog_extract_manifest/1", "source": SOURCE_NAME,
                                "files": {}, "timings_s": {}}
    if bsc_override is None:
        manifest["archive"] = {"name": archive.name, "size": archive.stat().st_size, "sha256": sha256_file(archive)}
        manifest["timings_s"]["sha256_archive"] = round(time.time() - t0, 2)
        t1 = time.time()
        bsc_data = _read_archive_member(archive, ARCHIVE_MEMBERS[0])
        handpieces = _read_archive_member(archive, ARCHIVE_MEMBERS[1])
        manifest["timings_s"]["tar_extract"] = round(time.time() - t1, 2)
        target = output_path(out, "raw", ARCHIVE_MEMBERS[1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(handpieces)
        manifest["files"][target.relative_to(out).as_posix()] = {
            "sha256": sha256_bytes(handpieces), "size": len(handpieces)}
    else:
        bsc_data = bsc_override.read_bytes()
    manifest["catalog"] = {"name": MAIN_BSC_NAME, "sha256": sha256_bytes(bsc_data), "size": len(bsc_data)}

    t2 = time.time()
    hashes: Dict[str, str] = {}
    members = read_bsc(bsc_data, hashes=hashes)
    for name in WRITE_MEMBERS:
        if name in members:
            target = output_path(out, "raw", "decompressed", name)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = members[name]
            if not isinstance(payload, bytes):
                raise BscError("Không được ghi dump.")
            target.write_bytes(payload)
            manifest["files"][str(target.relative_to(out).as_posix())] = {
                "sha256": hashes[name], "size": len(payload)}
    # sha256 của MỌI mục đã giải nén (kể cả mục không ghi ra đĩa), để đối chiếu.
    manifest["bsc_members"] = hashes
    manifest["timings_s"]["read_bsc"] = round(time.time() - t2, 2)
    dump = members.get(DUMP_MEMBER)
    if dump is None or isinstance(dump, bytes):
        raise BscError("Thiếu data/dbdump.sql trong catalog.")
    version_txt = members.get("version.txt", b"")
    version = version_txt.decode("utf-8", "replace").strip().split() if isinstance(version_txt, bytes) else []
    detail = "catalog %s (%s)" % (version[0], version[1]) if len(version) == 2 else "catalog (không rõ phiên bản)"
    manifest["version_txt"] = " ".join(version)

    t3 = time.time()
    db_path = output_path(out, "bsp_catalog.sqlite")
    stats = build_sqlite(dump, db_path, vendors_spec=vendors_spec)
    manifest["timings_s"]["build_sqlite"] = round(time.time() - t3, 2)
    manifest["sqlite"] = {"sha256": sha256_file(db_path), "rows_per_table": stats["rows_per_table"],
                          "password_columns_dropped": stats["password_columns_dropped"]}

    t4 = time.time()
    conn = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)
    try:
        counts: Dict[str, Dict[str, int]] = {}
        for v in select_vendors(conn, vendors_spec):
            counts[v] = write_staging(conn, v, output_path(out, "staging", safe_dirname(v)), detail)
    finally:
        conn.close()
    manifest["staging_counts"] = counts
    manifest["timings_s"]["staging"] = round(time.time() - t4, 2)
    manifest["timings_s"]["total"] = round(time.time() - t0, 2)
    output_path(out, "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Trích catalog BlueSky Plan 4 thành dữ liệu tham chiếu nội bộ (S3-CAT-6).")
    p.add_argument("--archive", type=Path, required=True, help="Đường dẫn archive 7z cài đặt BlueSky Plan 4.")
    p.add_argument("--out", type=Path, default=None, help="Thư mục đầu ra (ngoài repo).")
    p.add_argument("--vendors", default=",".join(DEFAULT_VENDORS), help="Danh sách hãng, phân tách bằng dấu phẩy, hoặc 'all'.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    out = args.out if args.out is not None else default_out_dir()
    try:
        manifest = run_extraction(args.archive, out, args.vendors)
    except (OutPathError, BscError) as exc:
        print("LỖI: %s" % exc, file=sys.stderr)
        return 2
    print(json.dumps({"staging_counts": manifest["staging_counts"], "timings_s": manifest["timings_s"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

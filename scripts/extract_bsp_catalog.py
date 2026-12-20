#!/usr/bin/env python
"""S3-CAT-6: trích danh mục implant / ống dẫn (sleeve) / bộ khoan từ gói cài BlueSky Plan 4
thành DỮ LIỆU THAM CHIẾU NỘI BỘ (cột nguồn trung tính ``source`` = BlueSky).

Giới hạn cứng (không được vượt):
- Không giải mã, không vượt DRM/giấy phép/kích hoạt, không đăng nhập hay tải từ máy chủ.
- Chỉ đọc BẢN SAO của tệp ``catalog_*.bsc`` sau khi khôi phục chữ ký bản ghi ZIP bị đổi
  (4 byte đầu mỗi local-file-header = 4 byte đầu của tệp). Dữ liệu vẫn là deflate thô.
- Không bao giờ đọc/in/lưu giá trị cột ``vendors.password``: câu CREATE/INSERT của bảng có
  cột ``password`` bị viết lại (bỏ cột) TRƯỚC khi thực thi và không được ghi log.
- Không đụng vào tệp thực thi.

Đầu ra (ngoài repo, mặc định ``<Desktop>/implant/bsr_catalog_extract``):
  raw/…                         bản sao tệp catalog + bản giải nén (sha256 trong manifest.json)
  manifest.json                 sha256 của archive và mọi tệp trích/giải nén
  bsp_catalog.sqlite            CSDL chỉ-đọc, KHÔNG có cột password
  staging/<vendor>/*.csv        bố cục cột S3-CAT-5 + ``source`` + ``source_detail``

Dữ liệu này KHÔNG được đưa vào catalog có chữ ký bác sĩ: cổng ở ``ivn/catalog.py`` từ chối
mọi bản ghi/bundle có nguồn BlueSky.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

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
# KHÔNG ghi dbdump.sql ra đĩa: nó chứa cột password dạng rõ; chỉ nạp trong bộ nhớ đã bỏ cột.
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


def _is_inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_out_dir(out: Path, *, repo_root: Path = REPO_ROOT) -> Path:
    """Từ chối mọi đường dẫn nằm trong repo (dữ liệu BlueSky không được vào git)."""
    resolved = Path(os.path.realpath(str(out)))
    repo = Path(os.path.realpath(str(repo_root)))
    if resolved == repo or _is_inside(resolved, repo):
        raise OutPathError("Từ chối: thư mục đầu ra nằm trong repo; dữ liệu BlueSky phải ở ngoài repo.")
    return resolved


# --------------------------------------------------------------------------------------
# Đọc .bsc (ZIP có chữ ký local header bị đổi)
# --------------------------------------------------------------------------------------

_LOCAL_STRUCT = struct.Struct("<HHHHHIIIHH")
_DD_SIG = b"PK\x07\x08"


def read_bsc(data: bytes) -> Dict[str, bytes]:
    """Đọc bản sao .bsc trong bộ nhớ; trả {tên: nội dung}. Sai CRC/cấu trúc → BscError (cả tệp bị loại).

    Chữ ký local header = 4 byte đầu tệp. Kích thước trong local header = 0 (data descriptor),
    nên giải nén deflate thô từ đầu dữ liệu và lấy ``unused_data`` làm ranh giới.
    """
    if len(data) < 34:
        raise BscError("Tệp .bsc quá ngắn.")
    sig = bytes(data[:4])
    out: Dict[str, bytes] = {}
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
        dobj = zlib.decompressobj(-15)
        try:
            payload = dobj.decompress(view[data_start:])
        except zlib.error:
            raise BscError("Dữ liệu deflate hỏng.")
        if not dobj.eof:
            raise BscError("Luồng deflate không kết thúc.")
        consumed = (n - data_start) - len(dobj.unused_data)
        nxt = data_start + consumed
        crc_actual = zlib.crc32(payload) & 0xFFFFFFFF
        if has_dd:
            if bytes(view[nxt:nxt + 4]) != _DD_SIG or nxt + 16 > n:
                raise BscError("Thiếu data descriptor.")
            crc_d, csize_d, usize_d = struct.unpack("<III", bytes(view[nxt + 4:nxt + 16]))
            if csize_d != consumed or usize_d != len(payload):
                raise BscError("Kích thước trong data descriptor không khớp.")
            expected = crc_d
            pos = nxt + 16
        else:
            expected = crc_h
            if csize_h != consumed or usize_h != len(payload):
                raise BscError("Kích thước trong local header không khớp.")
            pos = nxt
        if crc_actual != expected:
            raise BscError("CRC32 không khớp (tệp bị loại hoàn toàn).")
        if name in out:
            raise BscError("Tên mục trùng lặp.")
        if not name.endswith("/"):
            out[name] = payload
    if not out:
        raise BscError("Không đọc được mục nào.")
    return out


# --------------------------------------------------------------------------------------
# Dump SQL -> SQLite (không password)
# --------------------------------------------------------------------------------------

def _split_top_level(text: str) -> List[str]:
    """Tách theo dấu phẩy ở mức ngoài cùng (tôn trọng '...' với '' và ngoặc)."""
    parts: List[str] = []
    depth = 0
    in_q = False
    start = 0
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if in_q:
            if c == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 1
                else:
                    in_q = False
        else:
            if c == "'":
                in_q = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == "," and depth == 0:
                parts.append(text[start:i])
                start = i + 1
        i += 1
    if in_q or depth != 0:
        raise BscError("Câu lệnh SQL không cân (ngoặc/nháy).")
    parts.append(text[start:])
    return parts


def iter_sql_statements(text: str) -> Iterator[str]:
    buf: List[str] = []
    for line in text.splitlines(keepends=True):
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
_CONSTRAINT_WORDS = ("PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "CONSTRAINT")


def _column_name(item: str) -> Optional[str]:
    tok = item.strip()
    if not tok:
        return None
    if tok[0] in "\"`[":
        close = {'"': '"', "`": "`", "[": "]"}[tok[0]]
        end = tok.find(close, 1)
        return tok[1:end] if end > 0 else None
    first = tok.split(None, 1)[0]
    return None if first.upper() in _CONSTRAINT_WORDS else first


def _has_table(db: sqlite3.Connection, name: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None


def load_dump_without_password(sql_text: str, db: sqlite3.Connection) -> Dict[str, Any]:
    """Thực thi dump vào ``db`` sau khi bỏ cột password; trả thống kê (không chứa giá trị)."""
    if sql_text.startswith("﻿"):
        sql_text = sql_text[1:]
    password_idx: Dict[str, int] = {}
    ncols: Dict[str, int] = {}
    rows_per_table: Dict[str, int] = {}
    stmts = 0
    db.isolation_level = None
    db.execute("BEGIN")
    for stmt in iter_sql_statements(sql_text):
        up = stmt.lstrip().upper()
        if up.rstrip(";").strip() == 'DELETE FROM "SQLITE_SEQUENCE"':
            db.execute('DELETE FROM "sqlite_sequence";') if _has_table(db, "sqlite_sequence") else None
            continue
        if not up.startswith(_ALLOWED_STATEMENT_PREFIXES):
            raise BscError("Câu lệnh ngoài danh sách cho phép: " + up.split(None, 1)[0][:20])
        if up.startswith(("BEGIN", "COMMIT")):
            continue
        if up.startswith("CREATE TABLE"):
            m = _CREATE_RE.match(stmt)
            if not m:
                raise BscError("Không phân tích được CREATE TABLE.")
            tname, body = m.group(1), m.group(2)
            items = _split_top_level(body)
            cols: List[Optional[str]] = []
            keep: List[str] = []
            col_pos = -1
            for it in items:
                cname = _column_name(it)
                if cname is None:
                    keep.append(it)
                    continue
                col_pos += 1
                cols.append(cname)
                if cname.lower() == PASSWORD_COLUMN:
                    password_idx[tname] = col_pos
                    continue
                keep.append(it)
            ncols[tname] = len(cols)
            if tname in password_idx:
                stmt = 'CREATE TABLE "%s" (%s);' % (tname, ",".join(keep))
        elif up.startswith("INSERT INTO"):
            m = _INSERT_RE.match(stmt)
            if not m:
                raise BscError("Không phân tích được INSERT.")
            tname = m.group(1)
            rows_per_table[tname] = rows_per_table.get(tname, 0) + 1
            if tname in password_idx:
                vals = _split_top_level(m.group(2))
                if len(vals) != ncols.get(tname, -1):
                    raise BscError("Số trường INSERT không khớp CREATE (bảng %s)." % tname)
                del vals[password_idx[tname]]
                stmt = 'INSERT INTO "%s" VALUES(%s);' % (tname, ",".join(vals))
        try:
            db.execute(stmt)
        except sqlite3.Error as exc:
            raise BscError("SQLite từ chối một câu lệnh (%s)." % type(exc).__name__)
        stmts += 1
    db.execute("COMMIT")
    return {"statements": stmts, "rows_per_table": rows_per_table, "password_columns_dropped": sorted(password_idx)}


def assert_no_password_column(db: sqlite3.Connection) -> None:
    for (tname,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        for col in db.execute('PRAGMA table_info("%s")' % tname.replace('"', '""')).fetchall():
            if str(col[1]).lower() == PASSWORD_COLUMN:
                raise BscError("CSDL đầu ra vẫn còn cột password.")


def build_sqlite(sql_text: str, db_path: Path) -> Dict[str, Any]:
    """Dựng ``bsp_catalog.sqlite`` (ghi tệp tạm rồi đổi tên, chmod chỉ-đọc)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_name(db_path.name + ".tmp")
    for p in (tmp, db_path):
        if p.exists():
            p.chmod(0o644)
            p.unlink()
    conn = sqlite3.connect(str(tmp))
    try:
        stats = load_dump_without_password(sql_text, conn)
        assert_no_password_column(conn)
    except BaseException:
        conn.close()
        tmp.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(str(tmp), str(db_path))
    db_path.chmod(0o444)
    return stats


# --------------------------------------------------------------------------------------
# Trích từ archive
# --------------------------------------------------------------------------------------

def extract_catalog_files(archive: Path, dest: Path) -> List[Path]:
    """Giải nén BẢN SAO các tệp catalog bằng tar (bsdtar) vào ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["tar", "-xf", str(archive), "-C", str(dest), *ARCHIVE_MEMBERS]
    proc = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={**os.environ, "PYTHONUTF8": "1"})
    if proc.returncode != 0:
        raise BscError("tar không giải nén được archive (mã %d)." % proc.returncode)
    files = [dest / m for m in ARCHIVE_MEMBERS]
    for f in files:
        if not f.is_file():
            raise BscError("Archive thiếu mục: " + f.name)
    return files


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
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {"schema": "implantvn.bsp_catalog_extract_manifest/1", "source": SOURCE_NAME,
                                "files": {}, "timings_s": {}}
    if bsc_override is None:
        manifest["archive"] = {"name": archive.name, "size": archive.stat().st_size, "sha256": sha256_file(archive)}
        manifest["timings_s"]["sha256_archive"] = round(time.time() - t0, 2)
        t1 = time.time()
        extracted = extract_catalog_files(archive, raw_dir)
        manifest["timings_s"]["tar_extract"] = round(time.time() - t1, 2)
        bsc_path = raw_dir / ARCHIVE_MEMBERS[0]
    else:
        bsc_path = raw_dir / MAIN_BSC_NAME
        bsc_path.write_bytes(Path(bsc_override).read_bytes())
        extracted = [bsc_path]
    for f in extracted:
        manifest["files"][str(f.relative_to(out).as_posix())] = {"sha256": sha256_file(f), "size": f.stat().st_size}

    t2 = time.time()
    members = read_bsc(bsc_path.read_bytes())   # CRC sai -> BscError, không ghi gì thêm
    dec_dir = raw_dir / "decompressed"
    dec_dir.mkdir(parents=True, exist_ok=True)
    for name in WRITE_MEMBERS:
        if name in members:
            target = dec_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(members[name])
            manifest["files"][str(target.relative_to(out).as_posix())] = {
                "sha256": sha256_bytes(members[name]), "size": len(members[name])}
    # sha256 của MỌI mục đã giải nén (kể cả mục không ghi ra đĩa), để đối chiếu.
    manifest["bsc_members"] = {n: sha256_bytes(b) for n, b in sorted(members.items())}
    manifest["timings_s"]["read_bsc"] = round(time.time() - t2, 2)
    if DUMP_MEMBER not in members:
        raise BscError("Thiếu data/dbdump.sql trong catalog.")
    version = members.get("version.txt", b"").decode("utf-8", "replace").strip().split()
    detail = "catalog %s (%s)" % (version[0], version[1]) if len(version) == 2 else "catalog (không rõ phiên bản)"
    manifest["version_txt"] = " ".join(version)

    t3 = time.time()
    db_path = out / "bsp_catalog.sqlite"
    stats = build_sqlite(members[DUMP_MEMBER].decode("utf-8"), db_path)
    manifest["timings_s"]["build_sqlite"] = round(time.time() - t3, 2)
    manifest["sqlite"] = {"sha256": sha256_file(db_path), "rows_per_table": stats["rows_per_table"],
                          "password_columns_dropped": stats["password_columns_dropped"]}

    t4 = time.time()
    conn = sqlite3.connect("file:%s?mode=ro" % db_path.as_posix(), uri=True)
    try:
        counts: Dict[str, Dict[str, int]] = {}
        for v in select_vendors(conn, vendors_spec):
            counts[v] = write_staging(conn, v, out / "staging" / safe_dirname(v), detail)
    finally:
        conn.close()
    manifest["staging_counts"] = counts
    manifest["timings_s"]["staging"] = round(time.time() - t4, 2)
    manifest["timings_s"]["total"] = round(time.time() - t0, 2)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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

"""S3-CAT-6: test trích danh mục BlueSky + đối chiếu phiếu, CHỈ dùng dữ liệu tổng hợp dựng trong test."""
from __future__ import annotations

import csv
import json
import sqlite3
import struct
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bsp_crosswalk_report as cw  # noqa: E402
import extract_bsp_catalog as ex  # noqa: E402
from import_vendor_catalog import IMPLANT_CSV_COLUMNS  # noqa: E402

FAKE_PW = "SENTINEL_PW_VALUE_123"

DUMP = """BEGIN TRANSACTION;
CREATE TABLE vendors (vendor_name TEXT PRIMARY KEY UNIQUE NOT NULL, isHidden BOOLEAN NOT NULL, password TEXT);
INSERT INTO "vendors" VALUES('Acme',0,'%(pw)s');
INSERT INTO "vendors" VALUES('Blue Sky Bio',0,'it''s; (x), y');
CREATE TABLE implants (implantID TEXT PRIMARY KEY, vendor_name TEXT, length DOUBLE, occlusal_diameter DOUBLE, appical_diameter DOUBLE, model TEXT, implant_guideID INTEGER);
INSERT INTO "implants" VALUES('AB-100',  'Acme',10.0,4.1,3.3,'m1',NULL);
INSERT INTO "implants" VALUES('ZZ9','Acme',12.0,4.8,4.0,'m2',NULL);
CREATE TABLE platforms (platformID INTEGER PRIMARY KEY, platform_name TEXT, vendor_name TEXT);
INSERT INTO "platforms" VALUES(1,'4.8','Acme');
CREATE TABLE implant_platforms (implantID TEXT, platformID INTEGER);
INSERT INTO "implant_platforms" VALUES('AB-100',1);
CREATE TABLE kits (kit_name TEXT PRIMARY KEY, vendor_name TEXT, is_old_kit BOOLEAN, is_default_old_kit BOOLEAN, is_custom BOOLEAN);
INSERT INTO "kits" VALUES('Acme Kit','Acme',0,0,0);
CREATE TABLE metal_cylinders (metal_cylinderID INTEGER PRIMARY KEY, vendor_name TEXT, bsb_part_id TEXT, height DOUBLE, outer_diameter DOUBLE, inner_diameter DOUBLE, lip_height DOUBLE, lip_width DOUBLE, packs INTEGER);
INSERT INTO "metal_cylinders" VALUES(1,'Acme','SLV35',3.5,6.0,5.0,0.5,0.5,NULL);
CREATE TABLE implant_kits (implantID TEXT, kit_name TEXT, metal_cylinderID INTEGER, offset DOUBLE);
INSERT INTO "implant_kits" VALUES('AB-100','Acme Kit',1,9.0);
CREATE TABLE drills (drillID TEXT PRIMARY KEY, vendor_name TEXT, length DOUBLE);
INSERT INTO "drills" VALUES('D1 (RED)','Acme',20.0);
CREATE TABLE drill_sequences (implantID TEXT, kit_name TEXT, sequence_no INTEGER, ord INTEGER, drillID TEXT);
INSERT INTO "drill_sequences" VALUES('AB-100','Acme Kit',0,0,'D1 (RED)');
DELETE FROM "sqlite_sequence";
COMMIT;
""" % {"pw": FAKE_PW}


def make_bsc(members, *, sig=b"a\\\x14\x15", corrupt_crc=False):
    """Dựng .bsc tổng hợp: local header bị đổi chữ ký, deflate thô, flag 0x0808, data descriptor PK\\x07\\x08."""
    out = bytearray()
    for name, data in members.items():
        co = zlib.compressobj(9, zlib.DEFLATED, -15)
        comp = co.compress(data) + co.flush()
        crc = zlib.crc32(data) & 0xFFFFFFFF
        nb = name.encode("utf-8")
        out += sig + struct.pack("<HHHHHIIIHH", 20, 0x0808, 8, 0, 0, 0, 0, 0, len(nb), 0) + nb + comp
        out += b"PK\x07\x08" + struct.pack("<III", (crc ^ 1) if corrupt_crc else crc, len(comp), len(data))
    out += b"\x00\x01\x02\x03central-dir-altered"
    return bytes(out)


def synthetic_bsc(**kw):
    return make_bsc({"data/dbdump.sql": b"\xef\xbb\xbf" + DUMP.encode("utf-8"),
                     "data/create.sql": b"-- x", "version.txt": b"8.10\n20260925", "extra.bin": b"zz"}, **kw)


def test_read_bsc_altered_signature():
    members = ex.read_bsc(synthetic_bsc())
    assert members["version.txt"] == b"8.10\n20260925"
    assert set(members) == {"data/dbdump.sql", "data/create.sql", "version.txt", "extra.bin"}


def test_read_bsc_crc_mismatch_rejects_whole_file():
    with pytest.raises(ex.BscError):
        ex.read_bsc(synthetic_bsc(corrupt_crc=True))


def test_read_bsc_truncated_rejects():
    with pytest.raises(ex.BscError):
        ex.read_bsc(synthetic_bsc()[:60])


def test_out_inside_repo_refused(tmp_path):
    with pytest.raises(ex.OutPathError):
        ex.validate_out_dir(ROOT / "outputs" / "x")
    with pytest.raises(ex.OutPathError):
        ex.validate_out_dir(ROOT)
    assert ex.validate_out_dir(tmp_path / "ok") == Path(str(tmp_path.resolve())) / "ok"
    # --out nằm trong repo giả định
    with pytest.raises(ex.OutPathError):
        ex.validate_out_dir(tmp_path / "repo" / "sub", repo_root=tmp_path / "repo")


def test_main_refuses_out_inside_repo(tmp_path, capsys):
    rc = ex.main(["--archive", str(tmp_path / "none.7z"), "--out", str(ROOT / "outputs" / "bsp_x")])
    assert rc == 2
    assert not (ROOT / "outputs" / "bsp_x").exists()


def test_build_sqlite_has_no_password(tmp_path):
    db = tmp_path / "c.sqlite"
    stats = ex.build_sqlite(DUMP, db)
    assert stats["password_columns_dropped"] == ["vendors"]
    conn = sqlite3.connect(str(db))
    cols = [r[1].lower() for r in conn.execute("PRAGMA table_info(vendors)")]
    assert "password" not in cols and cols == ["vendor_name", "ishidden"]
    assert conn.execute("SELECT COUNT(*) FROM vendors").fetchone()[0] == 2
    blob = b"".join(r[0].encode() for r in conn.execute("SELECT vendor_name FROM vendors"))
    conn.close()
    assert FAKE_PW.encode() not in db.read_bytes() and FAKE_PW.encode() not in blob
    assert not (db.stat().st_mode & 0o222)  # chỉ đọc


def test_vendors_insert_field_count_mismatch_fails_closed(tmp_path):
    bad = DUMP.replace("VALUES('Acme',0,'%s')" % FAKE_PW, "VALUES('Acme',0)")
    with pytest.raises(ex.BscError):
        ex.build_sqlite(bad, tmp_path / "c.sqlite")
    assert not (tmp_path / "c.sqlite").exists()


def test_disallowed_statement_rejected(tmp_path):
    with pytest.raises(ex.BscError):
        ex.build_sqlite(DUMP.replace("COMMIT;", "ATTACH DATABASE 'x' AS y;\nCOMMIT;"), tmp_path / "c.sqlite")


def test_run_extraction_end_to_end(tmp_path):
    bsc = tmp_path / "in.bsc"
    bsc.write_bytes(synthetic_bsc())
    out = tmp_path / "out"
    man = ex.run_extraction(Path("unused.7z"), out, "Acme", bsc_override=bsc)
    assert man["version_txt"] == "8.10 20260925"
    assert (out / "bsp_catalog.sqlite").is_file() and (out / "manifest.json").is_file()
    assert not list(out.rglob("dbdump.sql"))  # dump chứa password không ghi ra đĩa
    for rel, info in man["files"].items():
        assert len(info["sha256"]) == 64
    assert "data/dbdump.sql" in man["bsc_members"]
    for f in out.rglob("*"):
        if f.is_file() and f.name != "bsp_catalog.sqlite":
            assert FAKE_PW.encode() not in f.read_bytes() or f.suffix == ".bsc"
    d = out / "staging" / "Acme"
    rows = list(csv.DictReader(open(d / "vendor_implants.csv", encoding="utf-8")))
    assert list(rows[0].keys()) == list(IMPLANT_CSV_COLUMNS) + ["source", "source_detail"]
    r = {x["ref"]: x for x in rows}["AB-100"]
    assert (r["diameter_mm"], r["apex_diameter_mm"], r["length_mm"], r["platform"]) == ("4.1", "3.3", "10", "4.8")
    assert r["source"] == "BlueSky" and r["source_detail"] == "catalog 8.10 (20260925)"
    assert r["model"] == "" and r["kind"] == "" and r["pdf_page"] == ""
    sl = list(csv.DictReader(open(d / "vendor_sleeves.csv", encoding="utf-8")))
    assert sl[0]["ref"] == "SLV35" and sl[0]["height_mm"] == "3.5" and sl[0]["offset_mm"] == ""
    st = list(csv.DictReader(open(d / "vendor_drill_steps.csv", encoding="utf-8")))
    assert st[0]["drill_ref"] == "D1 (RED)" and st[0]["diameter_mm"] == "" and st[0]["working_length_mm"] == ""
    # nhãn cấm trong dữ liệu
    text = "".join(p.read_text(encoding="utf-8") for p in d.glob("*.csv"))
    assert "RESEARCH ONLY" not in text.upper() and "NGHIÊN CỨU" not in text.upper()


def test_run_extraction_crc_mismatch_leaves_no_db(tmp_path):
    bsc = tmp_path / "in.bsc"
    bsc.write_bytes(synthetic_bsc(corrupt_crc=True))
    with pytest.raises(ex.BscError):
        ex.run_extraction(Path("unused.7z"), tmp_path / "out", "Acme", bsc_override=bsc)
    assert not (tmp_path / "out" / "bsp_catalog.sqlite").exists()


WORKSHEET = """# t
### 3.3. Implants

| `ref` | Model | Platform (PDF) | `kind` | `diameter_mm` (nominal D) | `length_mm` (L) | `apex_diameter_mm` | `pdf_page` | KQ | Tick |
|---|---|---|---|---:|---:|---|---:|---|:---:|
| `AB 100` | M | P | n | 4.1 | 10 | `MISSING_IN_PDF` | 1 | x | ☐ |
| `QQ 1` | M | P | n | 9.9 | 9 | `MISSING_IN_PDF` | 1 | x | ☐ |
| `XX 2` | M | P | n | 4.8 | 12 | `MISSING_IN_PDF` | 1 | x | ☐ |
| `AB 101` | M | P | n | 4.5 | 10 | `MISSING_IN_PDF` | 1 | x | ☐ |

### 3.4. Sleeves

| `ref` | `height_mm` (PDF) | `inner_diameter_mm` | `outer_diameter_mm` | `offset_mm` | `lip_diameter_mm` / `lip_height_mm` | `pdf_page` | KQ | Tick |
|---|---:|---|---|---|---:|---:|---|:---:|
| `SLV35S` | 3.5 | `MISSING_IN_PDF` | `MISSING_IN_PDF` | `MISSING_IN_PDF` | `MISSING_IN_PDF` | 1 | x | ☐ |

### 3.5. Drill

| `protocol_id` | `implant_ref` | `sleeve_ref` | `step` | `drill_ref` | `role` | `diameter_mm` | `working_length_mm` | `tip_length_mm` | `pdf_page` | KQ | Tick |
|---|---|---|---:|---|---|---:|---|---:|---:|---|:---:|
| `P1` | `AB100` | `SLV35S` | 1 | `D1` | initial | `MISSING_IN_PDF` | `MISSING_IN_PDF` | `MISSING_IN_PDF` | 1 | x | ☐ |
| `P1` | `AB100` | `SLV35S` | 2 | `D9` | final | `MISSING_IN_PDF` | `MISSING_IN_PDF` | `MISSING_IN_PDF` | 1 | x | ☐ |
"""


def test_crosswalk_states(tmp_path):
    ws = tmp_path / "w.md"
    ws.write_text(WORKSHEET, encoding="utf-8")
    before = ws.read_bytes()
    db = tmp_path / "c.sqlite"
    ex.build_sqlite(DUMP, db)
    parsed = cw.parse_worksheet(ws)
    assert {k: len(v) for k, v in parsed.items()} == {"3.3": 4, "3.4": 1, "3.5": 2}
    conn = sqlite3.connect("file:%s?mode=ro" % db.as_posix(), uri=True)
    bsp = cw.Bsp(conn)
    imp, mp, _ = cw.match_implants(parsed["3.3"], "Acme", "Osstem", "3.3", bsp)
    st = {r["ws_ref"] or r["bsp_ref"]: r for r in imp}
    assert st["AB 100"]["state"] == cw.ST_MATCH and st["AB 100"]["basis"] == cw.BASIS_CODE
    assert st["AB 100"]["bsp_fill_values"] == "apex_diameter_mm=3.3" and st["AB 100"]["bsp_fill_source"] == "BlueSky"
    assert st["QQ 1"]["state"] == cw.ST_PDF
    assert st["XX 2"]["state"] == cw.ST_MATCH and st["XX 2"]["basis"].startswith(cw.BASIS_SIZE)  # ZZ9 theo kích thước
    assert st["AB 101"]["state"] == cw.ST_PDF
    assert not [r for r in imp if r["state"] == cw.ST_BSP]
    sl = cw.match_sleeves(parsed["3.4"], "Acme", "Osstem", "3.4", bsp)
    assert sl[0]["state"] == cw.ST_DIFF and sl[0]["basis"] == cw.BASIS_SUFFIX
    assert "sleeve" in sl[0]["differences"] and not sl[0]["bsp_fill_values"]
    steps = cw.match_steps(parsed["3.5"], "Acme", "Osstem", "3.5", bsp, mp)
    assert [s["state"] for s in steps] == [cw.ST_DIFF, cw.ST_PDF]
    assert "sleeve" in steps[0]["differences"] and not steps[0]["bsp_fill_values"]
    for row in parsed["3.5"]:
        row["sleeve"] = "SLV35"
    steps = cw.match_steps(parsed["3.5"], "Acme", "Osstem", "3.5", bsp, mp)
    assert [s["state"] for s in steps] == [cw.ST_MATCH, cw.ST_PDF]
    assert "drills.length" in steps[0]["bsp_fill_values"] and steps[0]["bsp_fill_ambiguous_count"] == 1
    # lệch: đổi đường kính PDF
    parsed["3.3"][0]["diameter"] = 4.2
    imp2, _, _ = cw.match_implants(parsed["3.3"][:1], "Acme", "Osstem", "3.3", bsp)
    assert imp2[0]["state"] == cw.ST_DIFF and "PDF=4.2 | BlueSky=4.1" in imp2[0]["differences"]
    conn.close()
    assert ws.read_bytes() == before


def test_crosswalk_normalization():
    assert cw.norm_code("FX 45-10.swc") == "FX4510SWC"
    assert cw.norm_drill("OGID2206I (BLACK)") == "OGID2206I"


def test_crosswalk_main_refuses_repo_out(capsys):
    assert cw.main(["--out", str(ROOT / "outputs" / "cw_x")]) == 2

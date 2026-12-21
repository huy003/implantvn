"""Regression tests for catalog extraction and worksheet pairing. Synthetic inputs only."""
import csv
import hashlib
from pathlib import Path
import sqlite3
import subprocess

import pytest

from tests.test_bsp_catalog_extract import DUMP, FAKE_PW, WORKSHEET, cw, ex, make_bsc, synthetic_bsc


def test_checkout_guard_resolves_ancestors_and_case(tmp_path, monkeypatch):
    root = tmp_path / "MixedCase"
    root.mkdir()
    other = tmp_path / "other"
    subprocess.run(["git", "init", "--quiet", str(other)], check=True)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "wrong"))
    for path in (root, root / "missing", other / "missing" / "dir", ex.REPO_ROOT / "outputs"):
        with pytest.raises(ex.OutPathError):
            ex.validate_out_dir(path, repo_root=root)
    alias = root.with_name(root.name.lower())
    if alias.exists() and alias.samefile(root):
        with pytest.raises(ex.OutPathError):
            ex.validate_out_dir(alias / "missing", repo_root=root)
    else:
        assert ex.validate_out_dir(alias, repo_root=root) == alias.resolve()
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / ".git").write_text("gitdir: unavailable\n", encoding="utf-8")
    with pytest.raises(ex.OutPathError):
        ex.validate_out_dir(linked / "missing", repo_root=root)
    assert not (other / "missing").exists()


def test_reused_output_rejects_redirected_subdirectory(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    try:
        (out / "crosswalk").symlink_to(ex.REPO_ROOT, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    with pytest.raises(ex.OutPathError):
        ex.validate_out_dir(out / "crosswalk" / "missing")
    with pytest.raises(ex.OutPathError):
        cw.build_report(tmp_path / "unused", tmp_path / "unused", out)


def test_atomic_database_replacement_keeps_old_on_both_failures(tmp_path, monkeypatch):
    db = tmp_path / "catalog.sqlite"
    ex.build_sqlite(DUMP, db)
    original = db.read_bytes()
    with pytest.raises(ex.BscError):
        ex.build_sqlite("CREATE TABLE other (id INTEGER);\nINSERT INTO other", db)
    assert db.read_bytes() == original
    changed = DUMP.replace("AB-100", "AB-200")
    with monkeypatch.context() as m:
        def refuse_replace(src, dst):
            assert Path(dst).read_bytes() == original and Path(src).is_file()
            raise PermissionError("busy")
        m.setattr(ex.os, "replace", refuse_replace)
        with pytest.raises(PermissionError):
            ex.build_sqlite(changed, db)
    assert db.read_bytes() == original and not db.stat().st_mode & 0o222
    assert list(tmp_path.iterdir()) == [db]
    ex.build_sqlite(changed, db)
    assert db.read_bytes() != original and not db.stat().st_mode & 0o222


@pytest.mark.parametrize("bad_dump", [
    "", "BEGIN;\nCOMMIT;", "CREATE TABLE other (id INT);", DUMP.replace("implants", "old_implants"),
    DUMP.replace("appical_diameter", "wrong_column"), DUMP.replace("kit_name", "wrong_kit"),
    DUMP.replace("Acme", "NoRequestedVendor"),
])
def test_crc_valid_unusable_dump_never_replaces_catalog(tmp_path, bad_dump, monkeypatch):
    db = tmp_path / "bsp_catalog.sqlite"
    ex.build_sqlite(DUMP, db)
    original = db.read_bytes()
    archive = tmp_path / "input.bsc"
    archive.write_bytes(make_bsc({ex.DUMP_MEMBER: bad_dump.encode("utf-8")}))
    monkeypatch.setattr(ex.os, "replace", lambda *_: pytest.fail("replaced the previous SQLite"))
    with pytest.raises(ex.BscError):
        ex.run_extraction(archive, tmp_path, "Acme", bsc_override=archive)
    assert db.read_bytes() == original and not db.stat().st_mode & 0o222


def test_streaming_dump_filters_each_insert_and_keeps_crc(tmp_path, capsys):
    # The multi-line quoted value spans several deflate blocks.
    sentinel = FAKE_PW + "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(1600))
    sql = ('CREATE TABLE Vendors (name TEXT, "PassWord" TEXT, other INT);\n'
           'INSERT INTO "VENDORS" VALUES(\'A\',\'' + sentinel + ";\nĐ''x,y',2);\n")
    raw = sql.encode("utf-8")
    hashes = {}
    lines = ex.read_bsc(make_bsc({ex.DUMP_MEMBER: raw}), hashes=hashes)[ex.DUMP_MEMBER]
    assert iter(lines) is lines
    assert hashes[ex.DUMP_MEMBER] == hashlib.sha256(raw).hexdigest()
    lines = list(lines)
    assert all(FAKE_PW not in line for line in lines)
    db = sqlite3.connect(":memory:")
    traced = []
    db.set_trace_callback(traced.append)
    try:
        ex.load_dump_without_password(lines, db)
        assert db.execute("SELECT * FROM vendors").fetchall() == [("A", 2)]
        assert not any(FAKE_PW in stmt for stmt in traced)
    finally:
        db.close()
    bad = sql.replace(",2);", ",2),('B','" + FAKE_PW + "',3);")
    with pytest.raises(ex.BscError) as err:
        ex.build_sqlite(bad, tmp_path / "bad.db")
    captured = capsys.readouterr()
    assert FAKE_PW not in str(err.value) + captured.out + captured.err


def test_password_bytes_discarded_before_utf8_decoding():
    raw = (b'CREATE TABLE T ([password] TEXT, id INT);\n'
           b"INSERT INTO T VALUES('invalid utf8 \xff;\n''x,y',42);")
    lines = list(ex.read_bsc(make_bsc({ex.DUMP_MEMBER: raw}))[ex.DUMP_MEMBER])
    assert not any("invalid utf8" in line for line in lines)
    db = sqlite3.connect(":memory:")
    try:
        assert ex.load_dump_without_password(lines, db)["password_columns_dropped"] == ["t"]
        assert db.execute("SELECT * FROM t").fetchall() == [(42,)]
    finally:
        db.close()


def test_archive_never_persists_bsc_and_uris_are_literal(tmp_path, monkeypatch, capsys):
    archive = tmp_path / "input.7z"
    archive.write_bytes(b"fixture")
    out = tmp_path / "%2e #catalog"
    worksheet = tmp_path / "sheet.md"
    worksheet.write_text(WORKSHEET, encoding="utf-8")
    original_run = subprocess.run

    def fake_tar(cmd, **kwargs):
        if cmd[0] != "tar":
            return original_run(cmd, **kwargs)
        assert "-xOf" in cmd and kwargs["stdout"] == subprocess.PIPE
        payload = synthetic_bsc() if cmd[-1] == ex.ARCHIVE_MEMBERS[0] else b"<xml/>"
        return subprocess.CompletedProcess(cmd, 0, stdout=payload)

    monkeypatch.setattr(subprocess, "run", fake_tar)
    ex.run_extraction(archive, out, "Acme")
    assert not list(out.rglob("*.bsc")) and not list(out.rglob("dbdump.sql"))
    assert all(FAKE_PW.encode() not in f.read_bytes() for f in out.rglob("*") if f.is_file())
    captured = capsys.readouterr()
    assert FAKE_PW not in captured.out + captured.err
    # No Acme rows can match an Osstem worksheet. All missing fields survive.
    summary = cw.build_report(worksheet, out / "bsp_catalog.sqlite", out)
    assert summary["rows_with_missing_cells"] == 7
    assert summary["missing_cells_total"] == WORKSHEET.count("MISSING_IN_PDF")
    with (out / "crosswalk" / "crosswalk.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert all(row["state"] == cw.ST_PDF for row in rows)
    assert rows[-1]["missing_cells_in_pdf"] == "diameter_mm,working_length_mm,tip_length_mm"


@pytest.fixture
def bsp(tmp_path):
    ws = tmp_path / "worksheet.md"
    ws.write_text(WORKSHEET, encoding="utf-8")
    db = sqlite3.connect(":memory:")
    try:
        ex.load_dump_without_password(DUMP, db)
        yield cw.Bsp(db), cw.parse_worksheet(ws)
    finally:
        db.close()


@pytest.mark.parametrize("new_apex,ambiguous", [(4.0, False), (4.00001, True), (None, True)])
def test_distinct_apices_are_never_certain(bsp, new_apex, ambiguous):
    source, ws = bsp
    source.db.execute("INSERT INTO implants VALUES('EXTRA','Acme',12,4.8,?,'m3',NULL)", (new_apex,))
    rows, _, _ = cw.match_implants(ws["3.3"], "Acme", "Vendor", "3.3", source)
    row = rows[2]
    assert row["bsp_fill_count"] == int(not ambiguous)
    assert row["bsp_fill_ambiguous_count"] == int(ambiguous)
    assert "4.0" in row["bsp_fill_values"]
    if new_apex == 4.00001:
        assert "4.00001" in row["bsp_fill_values"] and "mơ hồ" in row["bsp_fill_values"]


def test_protocol_uses_one_kit_and_counts_all_unpaired_steps(bsp):
    source, ws = bsp
    for row in ws["3.5"]:
        row["sleeve"] = "SLV35"
    source.db.executescript("""
        INSERT INTO kits VALUES('Other','Acme',0,0,0);
        INSERT INTO metal_cylinders VALUES(2,'Acme','SLV350',4,6,5,0.5,0.5,NULL);
        INSERT INTO implant_kits VALUES('AB-100','Other',2,9);
        INSERT INTO drill_sequences VALUES('AB-100','Acme Kit',0,1,'D2');
        INSERT INTO drill_sequences VALUES('AB-100','Other',0,0,'D1');
        INSERT INTO drill_sequences VALUES('AB-100','Other',0,1,'D9');
        INSERT INTO drill_sequences VALUES('ZZ9','Other',0,0,'D1');
    """)

    def match():
        return cw.match_steps(ws["3.5"], "Acme", "Vendor", "3.5", source, {})

    rows = match()
    assert [r["state"] for r in rows[:2]] == [cw.ST_MATCH, cw.ST_DIFF]
    assert all("Acme Kit" in row["bsp_ref"] for row in rows[:2])
    assert cw.summarize(rows, {})["unmatched_bsp_steps"] == 3
    assert any("ZZ9" in row["bsp_ref"] for row in rows[2:])
    for r in ws["3.5"]:
        r["kit"] = "Other"
    rows = match()
    assert all(r["state"] == cw.ST_DIFF and "sleeve" in r["differences"] for r in rows[:2])
    assert not any(r["bsp_fill_values"] for r in rows)
    for r in ws["3.5"]:
        r.update(kit="Absent", sleeve="SLV350")
    assert all("kit PDF" in r["differences"] for r in match()[:2])


@pytest.mark.parametrize("want,have", [("Q7", "Q7S"), ("Q7S", "Q7")])
def test_different_sleeves_never_match_or_supply_lengths(bsp, want, have):
    source, ws = bsp
    source.db.execute("UPDATE metal_cylinders SET bsb_part_id=?", (have,))
    ws["3.4"][0]["ref"] = want
    ws["3.5"][0]["sleeve"] = want
    sleeve = cw.match_sleeves(ws["3.4"], "Acme", "Vendor", "3.4", source)[0]
    step = cw.match_steps(ws["3.5"], "Acme", "Vendor", "3.5", source, {})[0]
    for row in (sleeve, step):
        assert row["state"] == cw.ST_DIFF and not row["bsp_fill_values"]
        assert f"sleeve PDF={want} | BlueSky={have}" in row["differences"]


def test_normalized_implant_collision_preserves_raw_size_matches(bsp):
    source, ws = bsp
    source.db.executescript("""
        INSERT INTO implants VALUES('BT1','Acme',9,4,3,'m3',NULL);
        INSERT INTO implants VALUES('BT2','Acme',8,3,2,'m4',NULL);
        INSERT INTO drills VALUES('X1 (RED)','Acme',18);
        INSERT INTO drills VALUES('X1 (BLUE)','Acme',24);
        INSERT INTO implant_kits VALUES('BT1','Acme Kit',1,9);
        INSERT INTO implant_kits VALUES('BT2','Acme Kit',1,9);
        INSERT INTO drill_sequences VALUES('BT1','Acme Kit',0,0,'X1 (RED)');
        INSERT INTO drill_sequences VALUES('BT2','Acme Kit',0,0,'X1 (BLUE)');
    """)
    implants = [dict(ref="A-1", diameter=4, length=9), dict(ref="A1", diameter=3, length=8)]
    for order in (implants, implants[::-1]):
        _, mapping, _ = cw.match_implants(order, "Acme", "Vendor", "3.3", source)
        for ref, label, length in (("A-1", "1", 18), ("A1", "2", 24), ("A 1", "1", None)):
            step = dict(ws["3.5"][0], implant=ref, drill="X1", sleeve="SLV35")
            row = cw.match_steps([step], "Acme", "Vendor", "3.5", source, mapping)[0]
            if length is None:
                assert row["state"] == cw.ST_PDF and "mơ hồ" in row["note"]
                assert not row["bsp_fill_values"]
            else:
                assert row["state"] == cw.ST_MATCH and row["bsp_ref"].startswith("BT" + label)
                assert f"working_length_mm={length} " in row["bsp_fill_values"]


def test_tied_kits_and_missing_steps_cannot_supply_fills(bsp):
    source, ws = bsp
    source.db.executescript("""
        INSERT INTO kits VALUES('Twin','Acme',0,0,0);
        INSERT INTO implant_kits VALUES('AB-100','Twin',1,9);
        INSERT INTO drill_sequences VALUES('AB-100','Twin',0,0,'D1');
    """)
    rows = cw.match_steps(ws["3.5"], "Acme", "Vendor", "3.5", source, {})
    assert all(r["state"] == cw.ST_PDF and not r["bsp_fill_values"] for r in rows[:2])
    assert cw.summarize(rows, {})["unmatched_bsp_steps"] == 2
    source.db.execute("DELETE FROM drill_sequences")
    rows = cw.match_steps(ws["3.5"], "Acme", "Vendor", "3.5", source, {})
    assert cw.summarize(rows, {})["missing_cells_total"] == 6

#!/usr/bin/env python
"""S3-CAT-6: đối chiếu phiếu ký duyệt (worksheet Markdown) với danh mục BlueSky đã trích.

Đọc (chỉ đọc, KHÔNG sửa): phiếu ``VENDOR_SIGN_OFF_WORKSHEET_VI.md`` (205 dòng dữ liệu) và
``bsp_catalog.sqlite`` do ``extract_bsp_catalog.py`` tạo. Ghi ``<out>/crosswalk/crosswalk.md`` và
``crosswalk.csv`` (ngoài repo). Mỗi dòng phiếu có đúng một trạng thái:
KHỚP / LỆCH (hiện cả hai giá trị) / CHỈ PDF; thêm các dòng CHỈ BSP (có ở BlueSky, không có trong phiếu).
Giá trị BlueSky cho các ô ``MISSING_IN_PDF`` nằm ở cột riêng, nguồn BlueSky, không bao giờ ghi vào phiếu.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from extract_bsp_catalog import (  # noqa: E402
    OutPathError,
    default_out_dir,
    output_path,
    validate_out_dir,
)

SOURCE = "BlueSky"
TOL = 0.001
ST_MATCH, ST_DIFF, ST_PDF, ST_BSP = "KHỚP", "LỆCH", "CHỈ PDF", "CHỈ BSP"
BASIS_CODE = "ghép theo mã"
BASIS_SUFFIX = "ghép theo mã (khác hậu tố 1 ký tự)"
BASIS_SIZE = "ghép theo kích thước"

# (số mục phiếu) -> (hãng phiếu, loại, hãng BlueSky)
SECTIONS = {
    "3.3": ("Osstem", "implant", "OSSTEM"), "3.4": ("Osstem", "sleeve", "OSSTEM"), "3.5": ("Osstem", "step", "OSSTEM"),
    "4.4": ("Dentium", "implant", "Dentium"), "4.5": ("Dentium", "sleeve", "Dentium"), "4.6": ("Dentium", "step", "Dentium"),
    "5.3": ("Straumann", "implant", "Straumann"), "5.4": ("Straumann", "sleeve", "Straumann"),
    "5.5": ("Straumann", "step", "Straumann"),
}
EXPECTED_ROWS = {"3.3": 44, "3.4": 9, "3.5": 14, "4.4": 68, "4.5": 4, "4.6": 12, "5.3": 36, "5.4": 9, "5.5": 9}

_NUM_RE = re.compile(r"^\s*[`*]*\s*(-?\d+(?:\.\d+)?)")
_MISSING = "MISSING_IN_PDF"
_FIELD_NAMES = {
    "apex": "apex_diameter_mm", "diameter": "diameter_mm", "length": "length_mm",
    "inner": "inner_diameter_mm", "outer": "outer_diameter_mm", "height": "height_mm",
    "offset": "offset_mm", "lip": "lip_height_mm", "wl": "working_length_mm", "tip": "tip_length_mm",
}


def norm_code(text: str) -> str:
    return re.sub(r"[\s\-.]", "", text or "").upper()


def norm_drill(text: str) -> str:
    return norm_code(re.sub(r"\([^)]*\)", "", text or ""))


def fnum(value: Optional[float]) -> str:
    if value is None:
        return ""
    s = ("%.4f" % value).rstrip("0").rstrip(".")
    return s or "0"


def close(a: Optional[float], b: Optional[float]) -> bool:
    return a is not None and b is not None and abs(a - b) <= TOL


# --------------------------------------------------------------------------------------
# Đọc phiếu
# --------------------------------------------------------------------------------------

def _cells(line: str) -> List[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _plain(cell: str) -> str:
    return cell.replace("`", "").replace("*", "").strip()


def parse_value(cell: str) -> Tuple[Optional[float], bool, str]:
    """-> (số hoặc None, là MISSING_IN_PDF, chuỗi thô sạch)."""
    raw = _plain(cell)
    if _MISSING in cell:
        return None, True, raw
    m = _NUM_RE.match(cell)
    return (float(m.group(1)) if m else None), False, raw


def _find_col(headers: List[str], *needles: str, exclude: Sequence[str] = (), startswith: Sequence[str] = ()) -> Optional[int]:
    for i, h in enumerate(headers):
        hl = _plain(h).lower()
        if any(x in hl for x in exclude):
            continue
        if any(n in hl for n in needles) or any(hl.startswith(p) for p in startswith):
            return i
    return None


def parse_worksheet(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    text = path.read_text(encoding="utf-8")
    result: Dict[str, List[Dict[str, Any]]] = {}
    section: Optional[str] = None
    headers: Optional[List[str]] = None
    cols: Dict[str, Optional[int]] = {}
    for line in text.splitlines():
        m = re.match(r"^###\s+(\d\.\d)\.", line)
        if m:
            section = m.group(1) if m.group(1) in SECTIONS else None
            headers = None
            continue
        if line.startswith("## "):
            section = None
            headers = None
            continue
        if section is None or not line.startswith("|"):
            continue
        cells = _cells(line)
        if headers is None:
            if cells and _plain(cells[0]).lower() in ("ref", "ref (csv)", "protocol_id"):
                headers = cells
                kind = SECTIONS[section][1]
                cols = {"ref": 0}
                if kind == "implant":
                    cols.update(
                        model=_find_col(headers, "model"),
                        platform=_find_col(headers, startswith=("platform (",)),
                        diameter=_find_col(headers, "diameter_mm", exclude=("apex", "platform_diameter")),
                        length=_find_col(headers, "length_mm"),
                        apex=_find_col(headers, "apex_diameter_mm"),
                    )
                elif kind == "sleeve":
                    cols.update(
                        inner=_find_col(headers, "inner_diameter", startswith=("id ",)),
                        outer=_find_col(headers, "outer_diameter", startswith=("od ",)),
                        height=_find_col(headers, "height_mm"),
                        offset=_find_col(headers, "offset_mm"),
                        lip=_find_col(headers, "lip_h", "lip_height"),
                    )
                else:
                    cols.update(
                        implant=_find_col(headers, "implant_ref"), sleeve=_find_col(headers, "sleeve_ref"),
                        kit=_find_col(headers, "kit_ref", "kit_name", "kit_id"),
                        step=_find_col(headers, startswith=("step",)), drill=_find_col(headers, "drill_ref"),
                        diameter=_find_col(headers, "diameter_mm"), wl=_find_col(headers, "working_length"),
                        tip=_find_col(headers, "tip_length"),
                    )
            continue
        if set(_plain(cells[0])) <= set("-: ") or not cells[0].startswith("`"):
            continue
        if len(cells) < len(headers) - 1:
            continue
        row: Dict[str, Any] = {"section": section, "raw_cells": cells}
        # Count source cells even when no BSP candidate can be paired.
        labels = {idx: _FIELD_NAMES.get(key, key) for key, idx in cols.items() if idx is not None}
        row["missing_cells"] = [labels.get(i, "column_%d" % (i + 1))
                                for i, cell in enumerate(cells) if _MISSING in cell]
        for key, idx in cols.items():
            if idx is None or idx >= len(cells):
                continue
            if key in ("ref", "model", "platform", "implant", "sleeve", "drill", "kit"):
                row[key] = _plain(cells[idx])
            elif key == "step":
                row[key] = int(float(_NUM_RE.match(cells[idx]).group(1))) if _NUM_RE.match(cells[idx]) else None
            else:
                val, missing, raw = parse_value(cells[idx])
                row[key] = val
                row[key + "_missing"] = missing
                row[key + "_raw"] = raw
        if SECTIONS[section][1] == "step":
            row["ref"] = "%s#%s" % (row.get("implant", ""), row.get("step"))
            row["protocol_id"] = _plain(cells[0])
        result.setdefault(section, []).append(row)
    return result


# --------------------------------------------------------------------------------------
# Truy vấn BlueSky
# --------------------------------------------------------------------------------------

class Bsp:
    def __init__(self, db: sqlite3.Connection):
        self.db = db

    def implants(self, vendor: str) -> List[Dict[str, Any]]:
        return [dict(implantID=r[0], length=r[1], occ=r[2], apex=r[3]) for r in self.db.execute(
            "SELECT implantID, length, occlusal_diameter, appical_diameter FROM implants WHERE vendor_name=? ORDER BY implantID",
            (vendor,))]

    def cylinders(self, vendor: str) -> List[Dict[str, Any]]:
        out = []
        for mid, part, h, od, idia, lip in self.db.execute(
            "SELECT DISTINCT m.metal_cylinderID, m.bsb_part_id, m.height, m.outer_diameter, m.inner_diameter, m.lip_height "
            "FROM implant_kits ik JOIN kits k USING(kit_name) JOIN metal_cylinders m USING(metal_cylinderID) "
            "WHERE k.vendor_name=? ORDER BY m.metal_cylinderID", (vendor,)):
            kits = [r[0] for r in self.db.execute(
                "SELECT DISTINCT ik.kit_name FROM implant_kits ik JOIN kits k USING(kit_name) "
                "WHERE k.vendor_name=? AND ik.metal_cylinderID=? ORDER BY 1", (vendor, mid))]
            offs = sorted({r[0] for r in self.db.execute(
                "SELECT ik.offset FROM implant_kits ik JOIN kits k USING(kit_name) "
                "WHERE k.vendor_name=? AND ik.metal_cylinderID=?", (vendor, mid))})
            out.append(dict(id=mid, code=part or str(mid), height=h, outer=od, inner=idia, lip=lip, kits=kits, offsets=offs))
        return out

    def vendor_steps(self, vendor: str) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """All vendor implant/kit pairs, including those absent from the worksheet."""
        res: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for implant, kit, seq, ordv, drill, dlen, part in self.db.execute(
            "SELECT s.implantID, s.kit_name, s.sequence_no, s.ord, s.drillID, d.length, m.bsb_part_id "
            "FROM drill_sequences s JOIN kits k USING(kit_name) JOIN implants i ON i.implantID=s.implantID "
            "LEFT JOIN drills d ON d.drillID=s.drillID "
            "LEFT JOIN implant_kits ik ON ik.implantID=s.implantID AND ik.kit_name=s.kit_name "
            "LEFT JOIN metal_cylinders m ON m.metal_cylinderID=ik.metal_cylinderID "
            "WHERE i.vendor_name=? AND k.vendor_name=? ORDER BY s.implantID, s.kit_name, s.sequence_no, s.ord",
            (vendor, vendor)):
            lst = res.setdefault(implant, {}).setdefault(kit, [])
            lst.append(dict(pos=len(lst) + 1, seq=seq, ord=ordv, drill=drill or "", length=dlen, sleeve=part or ""))
        return res

    def steps(self, implant: str, vendor: str) -> Dict[str, List[Dict[str, Any]]]:
        return self.vendor_steps(vendor).get(implant, {})


# --------------------------------------------------------------------------------------
# Đối chiếu
# --------------------------------------------------------------------------------------

def _out(row: Optional[Dict[str, Any]] = None, **kw: Any) -> Dict[str, Any]:
    base = dict(section="", vendor="", kind="", ws_ref="", bsp_ref="", basis="", state="", ws_values="",
                bsp_values="", differences="", missing_cells_in_pdf="", bsp_fill_values="", bsp_fill_source="",
                bsp_fill_count=0, bsp_fill_ambiguous_count=0, note="")
    base.update(kw)
    if row is not None:
        missing = row.get("missing_cells")
        if missing is None:
            missing = [name for key, name in _FIELD_NAMES.items() if row.get(key + "_missing")]
        base["missing_cells_in_pdf"] = ",".join(missing)
    return base


def _kv(pairs: Sequence[Tuple[str, Optional[float]]]) -> str:
    return "; ".join("%s=%s" % (k, fnum(v)) for k, v in pairs if v is not None)


def match_implants(rows: List[Dict[str, Any]], vendor: str, ws_vendor: str, section: str, bsp: Bsp,
                   ) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]], set]:
    cands = bsp.implants(vendor)
    by_norm: Dict[str, List[Dict[str, Any]]] = {}
    for c in cands:
        by_norm.setdefault(norm_code(c["implantID"]), []).append(c)
    used: set = set()
    mapping: Dict[str, List[str]] = {}
    out: List[Dict[str, Any]] = []
    for r in rows:
        o = _out(r, section=section, vendor=ws_vendor, kind="implant", ws_ref=r["ref"])
        ws_d, ws_l = r.get("diameter"), r.get("length")
        o["ws_values"] = _kv([("Ø", ws_d), ("L", ws_l)])
        hit = by_norm.get(norm_code(r["ref"]))
        group: List[Dict[str, Any]] = []
        if hit is not None:
            group, basis = hit, BASIS_CODE
        else:
            group = [c for c in cands if close(c["occ"], ws_d) and close(c["length"], ws_l)]
            basis = BASIS_SIZE
        if not group:
            o.update(state=ST_PDF, note="Không có mã/kích thước tương ứng trong BlueSky")
            out.append(o)
            continue
        ids = [g["implantID"] for g in group]
        used.update(ids)
        mapping[r["ref"]] = sorted(set(mapping.get(r["ref"], ())).union(ids))
        o["bsp_ref"] = ";".join(ids)
        o["basis"] = basis if len(ids) == 1 or basis == BASIS_CODE else "%s (%d ứng viên)" % (basis, len(ids))
        o["bsp_values"] = "; ".join("%s: Ø=%s, L=%s" % (g["implantID"], fnum(g["occ"]), fnum(g["length"])) for g in group[:6])
        diffs = []
        if basis == BASIS_CODE:
            for candidate in group:
                if not close(candidate["occ"], ws_d):
                    diffs.append("Ø PDF=%s | BlueSky=%s" % (fnum(ws_d), fnum(candidate["occ"])))
                if not close(candidate["length"], ws_l):
                    diffs.append("L PDF=%s | BlueSky=%s" % (fnum(ws_l), fnum(candidate["length"])))
        o["differences"] = "; ".join(diffs)
        o["state"] = ST_DIFF if diffs else ST_MATCH
        if r.get("apex_missing"):
            vals = sorted({g["apex"] for g in group if g["apex"] is not None})
            if vals:
                ambiguous = len(vals) > 1 or any(g["apex"] is None for g in group)
                values = "/".join(str(v) for v in vals)
                o.update(bsp_fill_values="apex_diameter_mm=" + values + (" (mơ hồ)" if ambiguous else ""),
                         bsp_fill_source=SOURCE, bsp_fill_count=int(not ambiguous),
                         bsp_fill_ambiguous_count=int(ambiguous))
        if basis == BASIS_SIZE:
            o["note"] = "Mã khác hệ; kích thước (Ø=occlusal_diameter, L=length) trùng"
        out.append(o)
    only = [c for c in cands if c["implantID"] not in used]
    for c in only:
        out.append(_out(section=section, vendor=ws_vendor, kind="implant", bsp_ref=c["implantID"], state=ST_BSP,
                        bsp_values="Ø=%s; L=%s; apex=%s" % (fnum(c["occ"]), fnum(c["length"]), fnum(c["apex"]))))
    return out, mapping, used


def match_sleeves(rows: List[Dict[str, Any]], vendor: str, ws_vendor: str, section: str, bsp: Bsp) -> List[Dict[str, Any]]:
    cyl = bsp.cylinders(vendor)
    used: set = set()
    out: List[Dict[str, Any]] = []
    for r in rows:
        o = _out(r, section=section, vendor=ws_vendor, kind="sleeve", ws_ref=r["ref"])
        o["ws_values"] = _kv([("H", r.get("height")), ("ID", r.get("inner")), ("OD", r.get("outer")),
                              ("offset", r.get("offset"))])
        nr = norm_code(r["ref"])
        pick, basis = None, ""
        for c in cyl:
            if _same_sleeve(r["ref"], c["code"]):
                pick, basis = c, BASIS_CODE
                break
        if pick is None:
            for c in cyl:
                nc = norm_code(c["code"])
                if nc and abs(len(nc) - len(nr)) == 1 and (nr.startswith(nc) or nc.startswith(nr)):
                    pick, basis = c, BASIS_SUFFIX
                    break
        if pick is None:
            same_h = [c for c in cyl if c["id"] not in used and close(c["height"], r.get("height"))]
            if len(same_h) == 1:
                pick, basis = same_h[0], BASIS_SIZE
        if pick is None:
            o.update(state=ST_PDF, note="Không có ống dẫn BlueSky cùng mã hoặc cùng chiều cao duy nhất")
            out.append(o)
            continue
        used.add(pick["id"])
        o["bsp_ref"], o["basis"] = pick["code"], basis
        o["bsp_values"] = _kv([("H", pick["height"]), ("ID", pick["inner"]), ("OD", pick["outer"]),
                               ("lip_h", pick["lip"])]) + " | bộ kit: " + "; ".join(pick["kits"])
        diffs = []
        if basis != BASIS_CODE:
            diffs.append("sleeve PDF=%s | BlueSky=%s" % (r["ref"], pick["code"]))
        for lab, k, w in (("H", "height", "height"), ("ID", "inner", "inner"), ("OD", "outer", "outer")):
            wv = r.get(w)
            if wv is not None and not close(wv, pick[k]):
                diffs.append("%s PDF=%s | BlueSky=%s" % (lab, fnum(wv), fnum(pick[k])))
        o["differences"] = "; ".join(diffs)
        o["state"] = ST_DIFF if diffs else ST_MATCH
        if basis != BASIS_CODE:
            o["note"] = "Mã ống khác nhau, chỉ đối chiếu kích thước. Không dùng để điền ô thiếu."
            out.append(o)
            continue
        fills, amb = [], 0
        for key in ("inner", "outer", "height", "lip"):
            if r.get(key + "_missing") and pick[key] is not None:
                fills.append("%s=%s" % (_FIELD_NAMES[key], fnum(pick[key])))
        if r.get("offset_missing") and pick["offsets"]:
            fills.append("offset_mm=%s (ý nghĩa offset theo từng cặp implant-kit; chưa xác định)" % "/".join(fnum(x) for x in pick["offsets"]))
            amb += 1
        if fills:
            o.update(bsp_fill_values="; ".join(fills), bsp_fill_source=SOURCE, bsp_fill_count=len(fills) - amb,
                     bsp_fill_ambiguous_count=amb)
        out.append(o)
    for c in cyl:
        if c["id"] not in used:
            out.append(_out(section=section, vendor=ws_vendor, kind="sleeve", bsp_ref=c["code"], state=ST_BSP,
                            bsp_values=_kv([("H", c["height"]), ("ID", c["inner"]), ("OD", c["outer"])]) +
                            " | bộ kit: " + "; ".join(c["kits"])))
    return out


def _same_sleeve(requested: Optional[str], actual: str) -> bool:
    """No manufacturer equivalence table is available for sleeve codes."""
    return bool(requested) and requested == actual


def _step_at(steps: List[Dict[str, Any]], row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    pos = row.get("step") or 0
    return steps[pos - 1] if 1 <= pos <= len(steps) else None


def _protocol_score(rows: List[Dict[str, Any]], kit: str, steps: List[Dict[str, Any]]) -> Tuple[int, ...]:
    # Drill codes shared by different kits must not override the kit or sleeve.
    kit_hits = sleeve_hits = drill_hits = present = 0
    for row in rows:
        kit_hits += int(norm_code(row.get("kit")) == norm_code(kit))
        step = _step_at(steps, row)
        if step is not None:
            present += 1
            sleeve_hits += int(_same_sleeve(row.get("sleeve"), step["sleeve"]))
            want = norm_drill(row.get("drill"))
            drill_hits += int(bool(want) and want == norm_drill(step["drill"]))
    return kit_hits, sleeve_hits, drill_hits, present


def _step_values(step: Dict[str, Any]) -> str:
    return "drill=%s; sleeve=%s; drill_length=%s" % (step["drill"], step["sleeve"], fnum(step["length"]))


def match_steps(rows: List[Dict[str, Any]], vendor: str, ws_vendor: str, section: str, bsp: Bsp,
                impl_map: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    by_implant = bsp.vendor_steps(vendor)
    by_code: Dict[str, List[str]] = {}
    for c in bsp.implants(vendor):
        by_code.setdefault(norm_code(c["implantID"]), []).append(c["implantID"])
    # Keep the original worksheet keys. A-1 and A1 can have different sizes.
    aliases: Dict[str, List[str]] = {}
    for ref in impl_map:
        aliases.setdefault(norm_code(ref), []).append(ref)
    protocols: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        protocols.setdefault(row["protocol_id"], []).append(row)

    out: List[Dict[str, Any]] = []
    covered = set()
    for protocol, group in protocols.items():
        refs = {r.get("implant") or "" for r in group}
        raw = next(iter(refs)) if len(refs) == 1 else ""
        ref = norm_code(raw)
        keys = [raw] if raw in impl_map else aliases.get(ref, [])
        ids = by_code.get(ref, [])
        basis = BASIS_CODE if ids else BASIS_SIZE
        if not ids and len(keys) == 1:
            ids = impl_map[keys[0]]
        scores = {(impl, kit): _protocol_score(group, kit, steps)
                  for impl in ids for kit, steps in by_implant.get(impl, {}).items()}
        best_score = max(scores.values(), default=None)
        best = [pair for pair, score in scores.items() if score == best_score]
        for r in group:
            pos = r.get("step") or 0
            o = _out(r, section=section, vendor=ws_vendor, kind="step", state=ST_PDF,
                     ws_ref="%s | bước %s | %s" % (r.get("implant"), pos, r.get("drill")))
            o["ws_values"] = "protocol=%s; sleeve=%s; drill=%s" % (protocol, r.get("sleeve"), r.get("drill"))
            if r.get("kit"):
                o["ws_values"] += "; kit=" + r["kit"]
            out.append(o)
            if len(refs) != 1:
                o["note"] = "Protocol có nhiều mã implant khác nhau"
                continue
            if len(keys) > 1:
                o["note"] = "Mã implant mơ hồ sau chuẩn hóa: " + ", ".join(sorted(keys))
                continue
            if not ids:
                o["note"] = "Implant không có trong BlueSky (mã và kích thước)"
                continue
            o["basis"] = basis
            if not best:
                o.update(bsp_ref=";".join(ids), note="BlueSky không có chuỗi khoan của hãng cho implant này")
                continue
            if len(best) != 1:
                o["note"] = "Không chọn được một bộ kit duy nhất: " + "; ".join("%s | %s" % p for p in best)
                continue
            impl, kit = best[0]
            steps = by_implant[impl][kit]
            at = _step_at(steps, r)
            o["bsp_ref"] = "%s | %s | bước %s" % (impl, kit, pos)
            if at is None:
                o["note"] = "Bộ kit có %d bước, không có bước %s" % (len(steps), pos)
                continue
            covered.add((impl, kit, pos))
            o["bsp_values"] = _step_values(at)
            diffs = []
            if r.get("kit") and norm_code(r["kit"]) != norm_code(kit):
                diffs.append("kit PDF=%s | BlueSky=%s" % (r["kit"], kit))
            if not _same_sleeve(r.get("sleeve"), at["sleeve"]):
                diffs.append("sleeve PDF=%s | BlueSky=%s" % (r.get("sleeve"), at["sleeve"]))
            want = norm_drill(r.get("drill"))
            if not want or norm_drill(at["drill"]) != want:
                diffs.append("mũi khoan PDF=%s | BlueSky=%s" % (r.get("drill"), at["drill"]))
                elsewhere = [s["pos"] for s in steps if want and norm_drill(s["drill"]) == want]
                if elsewhere:
                    o["note"] = "Mũi khoan PDF có ở bước %s của BlueSky" % ",".join(map(str, elsewhere))
            o.update(state=ST_DIFF if diffs else ST_MATCH, differences="; ".join(diffs))
            if not diffs and r.get("wl_missing") and at["length"] is not None:
                o.update(bsp_fill_values="working_length_mm=%s (drills.length; ý nghĩa chưa xác định)" % fnum(at["length"]),
                         bsp_fill_source=SOURCE, bsp_fill_ambiguous_count=1)

    for impl, kits in by_implant.items():
        for kit, steps in kits.items():
            for step in steps:
                if (impl, kit, step["pos"]) not in covered:
                    out.append(_out(section=section, vendor=ws_vendor, kind="step", state=ST_BSP,
                                    bsp_ref="%s | %s | bước %s" % (impl, kit, step["pos"]),
                                    bsp_values=_step_values(step)))
    return out


def kit_generation_notes(db: sqlite3.Connection, ws_vendors: Sequence[Tuple[str, str]]) -> List[str]:
    notes: List[str] = []
    ver = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE name='version'")]
    for ws_name, vendor in ws_vendors:
        kits = db.execute("SELECT kit_name, is_old_kit, is_default_old_kit, is_custom FROM kits WHERE vendor_name=? ORDER BY 1",
                          (vendor,)).fetchall()
        old = [k[0] for k in kits if k[1] or k[2]]
        notes.append("- %s (BlueSky `%s`): %d bộ kit riêng của hãng; cờ is_old_kit/is_default_old_kit đặt cho %d bộ%s. "
                     "Tên bộ kit: %s." % (ws_name, vendor, len(kits), len(old), (" (" + "; ".join(old) + ")") if old else "",
                                         "; ".join(k[0] for k in kits)))
    notes.append("- Cột cờ is_old_kit chỉ cho biết BlueSky tự đánh dấu thế hệ cũ nội bộ; catalog BlueSky không ghi số ấn bản/"
                 "năm của catalog hãng nên KHÔNG đủ để khẳng định bộ kit BlueSky và bộ kit trong PDF (EU Catalog 2025/26, "
                 "PN2433/PN3043-2, NAMLIT1006) cùng thế hệ.")
    notes.append("- Dấu hiệu khác biệt quan sát được: Straumann trong BlueSky chỉ có bộ `Straumann Large` với 1 bước khoan "
                 "(mũi 'Medium/Long Drill' + tay cầm), trong khi phiếu liệt kê 2–4 bước mã 034.2xx; Osstem trong BlueSky có 8 "
                 "biến thể (4 kiểu trụ × sleeve BSB/OSSTEM) so với 1 bộ OOGK trong phiếu; Dentium có 'Full Kit'/'Simple Kit' "
                 "(tên gợi XGSFK/XGSSK nhưng phiếu không ghi tên bộ nào tương ứng).")
    return notes


def build_report(worksheet: Path, db_path: Path, out_dir: Path) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = validate_out_dir(out_dir)
    cw = output_path(out_dir, "crosswalk")
    ws = parse_worksheet(worksheet)
    counts = {s: len(ws.get(s, [])) for s in SECTIONS}
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        bsp = Bsp(conn)
        all_rows: List[Dict[str, Any]] = []
        for vendor_ws, vendor in (("Osstem", "OSSTEM"), ("Dentium", "Dentium"), ("Straumann", "Straumann")):
            secs = {k: v[1] for k, v in SECTIONS.items() if v[0] == vendor_ws}
            sec_of = {kind: s for s, kind in secs.items()}
            r_imp, impl_map, _ = match_implants(ws.get(sec_of["implant"], []), vendor, vendor_ws, sec_of["implant"], bsp)
            all_rows += r_imp
            all_rows += match_sleeves(ws.get(sec_of["sleeve"], []), vendor, vendor_ws, sec_of["sleeve"], bsp)
            all_rows += match_steps(ws.get(sec_of["step"], []), vendor, vendor_ws, sec_of["step"], bsp, impl_map)
        notes = kit_generation_notes(conn, (("Osstem", "OSSTEM"), ("Dentium", "Dentium"), ("Straumann", "Straumann")))
    finally:
        conn.close()
    cw.mkdir(parents=True, exist_ok=True)
    cols = list(_out().keys())
    with open(output_path(cw, "crosswalk.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)
    summary = summarize(all_rows, counts)
    output_path(cw, "crosswalk.md").write_text(render_md(all_rows, summary, notes), encoding="utf-8")
    summary["elapsed_s"] = round(time.time() - t0, 2)
    output_path(cw, "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def summarize(rows: List[Dict[str, Any]], ws_counts: Dict[str, int]) -> Dict[str, Any]:
    states: Dict[str, Dict[str, int]] = {}
    for r in rows:
        key = "%s/%s" % (r["vendor"], r["kind"])
        d = states.setdefault(key, {ST_MATCH: 0, ST_DIFF: 0, ST_PDF: 0, ST_BSP: 0})
        d[r["state"]] += 1
    ws_rows = [r for r in rows if r["state"] != ST_BSP]
    return {
        "worksheet_rows_per_section": ws_counts,
        "worksheet_rows_total": sum(ws_counts.values()),
        "states_per_vendor_kind": states,
        "states_worksheet_total": {s: sum(1 for r in ws_rows if r["state"] == s) for s in (ST_MATCH, ST_DIFF, ST_PDF)},
        "only_bsp_total": sum(1 for r in rows if r["state"] == ST_BSP),
        "unmatched_bsp_steps": sum(1 for r in rows if r["kind"] == "step" and r["state"] == ST_BSP),
        "rows_with_missing_cells": sum(1 for r in ws_rows if r["missing_cells_in_pdf"]),
        "missing_cells_total": sum(len(r["missing_cells_in_pdf"].split(",")) for r in ws_rows if r["missing_cells_in_pdf"]),
        "bsp_fill_cells_certain": sum(r["bsp_fill_count"] for r in ws_rows),
        "bsp_fill_cells_ambiguous": sum(r["bsp_fill_ambiguous_count"] for r in ws_rows),
        "size_fallback_rows": sum(1 for r in ws_rows if r["basis"].startswith(BASIS_SIZE)),
    }


def _md(s: Any) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_md(rows: List[Dict[str, Any]], summary: Dict[str, Any], notes: List[str]) -> str:
    L: List[str] = ["# Đối chiếu phiếu ký duyệt với danh mục BlueSky (S3-CAT-6)", "",
                    "Nguồn dữ liệu BlueSky: cột `source` = BlueSky, catalog 8.10 (20260925). Phiếu không bị sửa; giá trị BlueSky "
                    "cho ô `MISSING_IN_PDF` nằm ở cột riêng.", "",
                    "Tổng dòng phiếu đọc được: %d (kỳ vọng 205)." % summary["worksheet_rows_total"], "",
                    "## Tổng hợp trạng thái", "", "| Hãng/loại | KHỚP | LỆCH | CHỈ PDF | CHỈ BSP |", "|---|---:|---:|---:|---:|"]
    for k, d in summary["states_per_vendor_kind"].items():
        L.append("| %s | %d | %d | %d | %d |" % (k, d[ST_MATCH], d[ST_DIFF], d[ST_PDF], d[ST_BSP]))
    t = summary["states_worksheet_total"]
    L += ["", "Dòng phiếu: KHỚP %d, LỆCH %d, CHỈ PDF %d; dòng CHỈ BSP: %d." % (t[ST_MATCH], t[ST_DIFF], t[ST_PDF], summary["only_bsp_total"]),
          "Có %d bước BlueSky chưa ghép với phiếu. Mỗi protocol ghép với tối đa một kit. "
          "Bước đã ghép được tính là LỆCH nếu mã ống không trùng nguyên văn (kể cả hậu tố S), "
          "mã mũi khác sau chuẩn hóa hoặc mã kit ghi trên phiếu khác sau chuẩn hóa. "
          "Không điền ô thiếu từ ống khác mã hay từ bước LỆCH." % summary["unmatched_bsp_steps"],
          "Ghép theo kích thước %d dòng. Có %d ô MISSING_IN_PDF trên %d dòng. "
          "BlueSky cung cấp %d ô chắc chắn và %d ô mơ hồ." % (
              summary["size_fallback_rows"], summary["missing_cells_total"], summary["rows_with_missing_cells"],
              summary["bsp_fill_cells_certain"], summary["bsp_fill_cells_ambiguous"]), "",
          "## Ghi chú thế hệ bộ kit", ""] + notes + ["", "## Điểm chưa rõ", "",
          "- Đơn vị BlueSky giả định mm (không có cột đơn vị).",
          "- `implant_guides.drill_short_length/drill_long_length` và `hole_diameter`: không gắn với implant nào của 3 hãng (implant_guideID rỗng); không dùng.",
          "- `drills.length` chưa rõ là chiều dài tổng hay chiều dài làm việc; chỉ hiện như ô mơ hồ.",
          "- `metal_cylinders` nối với implant qua `implant_kits` (mỗi cặp implant-bộ kit có `offset` riêng); không có quan hệ nào với `implant_guides`.",
          "- Mã drill BlueSky không có cột đường kính; không suy từ chữ số trong mã.", ""]
    for sec, (vendor, kind, _) in SECTIONS.items():
        sub = [r for r in rows if r["section"] == sec]
        L += ["## §%s %s – %s" % (sec, vendor, kind), ""]
        main = [r for r in sub if r["state"] != ST_BSP]
        L += ["| Mục phiếu | BlueSky | Cơ sở ghép | Trạng thái | Giá trị phiếu | Giá trị BlueSky | Lệch | Ô MISSING | Điền từ BlueSky | Ghi chú |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in main:
            L.append("| %s |" % " | ".join(_md(r[c]) for c in (
                "ws_ref", "bsp_ref", "basis", "state", "ws_values", "bsp_values", "differences",
                "missing_cells_in_pdf", "bsp_fill_values", "note")))
        only = [r for r in sub if r["state"] == ST_BSP]
        if only:
            L += ["", "CHỈ BSP (%d): %s" % (len(only), "; ".join(_md(r["bsp_ref"]) for r in only[:60]) +
                                            (" …" if len(only) > 60 else "") + " (đầy đủ trong crosswalk.csv)")]
        L.append("")
    return "\n".join(L) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Đối chiếu phiếu ký duyệt với danh mục BlueSky (S3-CAT-6).")
    p.add_argument("--out", type=Path, default=None, help="Thư mục đầu ra (ngoài repo); chứa bsp_catalog.sqlite.")
    p.add_argument("--worksheet", type=Path, default=None, help="Phiếu Markdown (chỉ đọc).")
    return p


def default_worksheet() -> Path:
    return (Path.home() / "Desktop" / "implant" / "backups" / "catalog_review_worksheets"
            / "VENDOR_SIGN_OFF_WORKSHEET_VI.md")


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        out = validate_out_dir(args.out if args.out is not None else default_out_dir())
    except OutPathError as exc:
        print("LỖI: %s" % exc, file=sys.stderr)
        return 2
    db = out / "bsp_catalog.sqlite"
    ws = args.worksheet if args.worksheet is not None else default_worksheet()
    if not db.is_file() or not ws.is_file():
        print("LỖI: thiếu bsp_catalog.sqlite hoặc phiếu.", file=sys.stderr)
        return 2
    summary = build_report(ws, db, out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

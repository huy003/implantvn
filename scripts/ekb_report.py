"""Báo cáo đánh giá Decision Engine từ Expert Knowledge Base (WP A8-01 / I015).

Đọc kho tri thức JSONL (`ivn.knowledge.KnowledgeBase`), xác thực chuỗi hash
fail-closed trước tiên, tính chỉ số đánh giá qua `ivn.knowledge.evaluation`,
xuất `report.json` + `corrections.csv` (khi có `--out`) và in bảng tóm tắt
tiếng Việt ra màn hình.

Quy tắc:
- Fail-closed: kho thiếu/hỏng/bị sửa, tolerance thiếu/sai hoặc người duyệt
  không hợp lệ -> báo lỗi ra stderr, thoát mã khác 0, KHÔNG ghi file nào.
- Không ngưỡng lâm sàng mặc định: `--tolerance` bắt buộc và phải có `approved_by`
  hợp lệ trong `config/reviewers.json`.
- Giá trị `None` hiển thị thống nhất bằng `"—"` (em-dash) trong cả bảng tóm tắt
  tiếng Việt và `corrections.csv`, KHÔNG BAO GIỜ thay bằng `0` hay `0.0`.
- `corrections.csv` chỉ chứa các cột phi định danh và mã lý do chuẩn hóa
  (`REASON_CODES`), tuyệt đối không xuất ghi chú tự do (`reasons.*.text`) hay PHI.
- Đồng thuận giữa chuyên gia là mốc tham chiếu, không phải trần của engine.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ivn.decision.model import DecisionError, ImplantPlan  # noqa: E402
from ivn.knowledge import KnowledgeBase, KnowledgeError, PlanTolerance, REASON_CODES  # noqa: E402
from ivn.knowledge.evaluation import evaluation_report  # noqa: E402

MISSING_DISPLAY = "—"

REQUIRED_TOLERANCE_FIELDS: tuple[str, ...] = (
    "position_mm",
    "angle_deg",
    "diameter_mm",
    "length_mm",
    "approved_by",
)

CSV_COLUMNS: tuple[str, ...] = (
    "record_id",
    "case_ref",
    "site_fdi",
    "verdict",
    "base_candidate_id",
    "override_of_rejected",
    "platform_shift_mm",
    "apex_shift_mm",
    "axis_angle_deg",
    "diameter_mm",
    "length_mm",
    "graft_volume_mm3",
    "implant_kind_changed",
    "graft_type_changed",
    "catalog_ref_changed",
    "reason_codes",
    "planning_minutes",
    "baseline_minutes",
)

_REASON_CODE_SET = frozenset(REASON_CODES)


class ReportError(Exception):
    """Lỗi đầu vào, toàn vẹn dữ liệu, hoặc định dạng khi tạo báo cáo EKB."""


def _configure_utf8_stdio() -> None:
    """Đảm bảo stdout/stderr in được tiếng Việt và '—' trên console Windows."""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc == "utf8":
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _reject_json_constant(token: str) -> Any:
    raise ReportError(f"JSON chứa hằng số không hợp lệ (không hữu hạn): {token!r}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ReportError(f"JSON chứa khóa trùng lặp: {k!r}")
        out[k] = v
    return out


def _load_json_strict(path: Path, label: str) -> Any:
    if not path.exists():
        raise ReportError(f"Không tìm thấy file {label}: {path}")
    if not path.is_file():
        raise ReportError(f"Đường dẫn {label} không phải file hợp lệ: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReportError(f"Không đọc được file {label} dạng UTF-8 ({path}): {exc}") from exc
    try:
        return json.loads(
            raw_text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ReportError(f"File {label} có JSON không hợp lệ ({path}): {exc}") from exc


def load_verified_kb(path: Path) -> tuple[list[dict[str, Any]], int, str | None]:
    """Xác thực chuỗi hash kho tri thức trước tiên (fail-closed) rồi đọc các bản ghi."""
    if not path.exists():
        raise ReportError(f"Không tìm thấy file kho tri thức (--kb): {path}")
    if not path.is_file():
        raise ReportError(f"Đường dẫn kho tri thức (--kb) không phải file hợp lệ: {path}")
    kb = KnowledgeBase(path)
    n_events, last_hash = kb.verify()
    records = kb.records()
    return records, n_events, last_hash


def load_tolerance(path: Path) -> PlanTolerance:
    """Đọc PlanTolerance từ JSON UTF-8; không có giá trị mặc định, bắt buộc approved_by hợp lệ."""
    raw = _load_json_strict(path, "tolerance (--tolerance)")
    if not isinstance(raw, dict):
        raise ReportError("File tolerance (--tolerance) phải là JSON object")
    missing = [k for k in REQUIRED_TOLERANCE_FIELDS if k not in raw]
    if missing:
        raise ReportError(f"File tolerance thiếu trường bắt buộc: {', '.join(missing)}")
    return PlanTolerance(
        position_mm=raw["position_mm"],
        angle_deg=raw["angle_deg"],
        diameter_mm=raw["diameter_mm"],
        length_mm=raw["length_mm"],
        approved_by=raw["approved_by"],
    )


def load_expert_pairs(path: Path) -> list[tuple[ImplantPlan, ImplantPlan]]:
    """Đọc danh sách cặp [plan_a_dict, plan_b_dict] cho mốc tham chiếu liên chuyên gia."""
    raw = _load_json_strict(path, "expert-pairs (--expert-pairs)")
    if not isinstance(raw, list):
        raise ReportError("File --expert-pairs phải là JSON array gồm các cặp [plan_a, plan_b]")
    pairs: list[tuple[ImplantPlan, ImplantPlan]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, list) or len(item) != 2:
            raise ReportError(f"Phần tử thứ {idx} trong --expert-pairs phải là danh sách đúng 2 phương án [plan_a, plan_b]")
        if not isinstance(item[0], dict) or not isinstance(item[1], dict):
            raise ReportError(f"Phần tử thứ {idx} trong --expert-pairs phải gồm 2 JSON object ImplantPlan")
        try:
            plan_a = ImplantPlan.from_dict(item[0])
            plan_b = ImplantPlan.from_dict(item[1])
        except DecisionError as exc:
            raise ReportError(f"Cặp chuyên gia thứ {idx} không hợp lệ: {exc}") from exc
        pairs.append((plan_a, plan_b))
    return pairs


def build_report_payload(
    records: list[dict[str, Any]],
    tol: PlanTolerance,
    *,
    n_events: int,
    last_hash: str | None,
    expert_pairs: list[tuple[ImplantPlan, ImplantPlan]] | None = None,
) -> dict[str, Any]:
    """Tính kết quả evaluation_report và gắn metadata xác thực kho/ngưỡng."""
    try:
        rep = evaluation_report(records, tol, expert_pairs=expert_pairs)
    except (DecisionError, KnowledgeError, KeyError, TypeError, ValueError) as exc:
        raise ReportError(f"Không tính được chỉ số đánh giá từ kho tri thức: {exc}") from exc

    n_proposals = sum(1 for r in records if r.get("proposal") is not None)
    payload: dict[str, Any] = dict(rep)
    if isinstance(payload.get("tolerance"), dict):
        payload["tolerance"] = dict(payload["tolerance"])
    payload["n_proposals"] = n_proposals
    payload["kb_records_verified"] = n_events
    payload["last_hash"] = last_hash
    payload["tolerance_approved_by"] = tol.approved_by
    return payload


def extract_reason_codes(reasons: Any) -> str:
    """Trích chỉ mã lý do chuẩn hóa (REASON_CODES), nối bằng ';'. Không bao giờ đọc reasons.text."""
    if reasons is None:
        return MISSING_DISPLAY
    if not isinstance(reasons, dict):
        raise ReportError("Trường reasons trong review không phải dict hợp lệ")
    codes: set[str] = set()
    for field_key, entry in reasons.items():
        if not isinstance(entry, dict):
            raise ReportError(f"Mục lý do cho {field_key!r} không phải dict hợp lệ")
        code = entry.get("code")
        if not isinstance(code, str) or code not in _REASON_CODE_SET:
            raise ReportError(f"Mã lý do không thuộc REASON_CODES: {code!r}")
        codes.add(code)
    if not codes:
        return MISSING_DISPLAY
    return ";".join(sorted(codes))


def _csv_cell(value: Any) -> str:
    """Định dạng ô CSV; None luôn xuất '—', bool xuất 'true'/'false', số giữ chính xác."""
    if value is None:
        return MISSING_DISPLAY
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return MISSING_DISPLAY
        rounded = round(value, 6)
        if rounded == 0.0:
            rounded = 0.0
        return str(rounded)
    return str(value)


def build_correction_rows(records: list[dict[str, Any]]) -> list[list[str]]:
    """Tạo danh sách dòng CSV phi định danh theo đúng thứ tự CSV_COLUMNS."""
    rows: list[list[str]] = []
    for rec in records:
        if not isinstance(rec, dict):
            raise ReportError("Bản ghi kho tri thức không hợp lệ")
        prop = rec.get("proposal")
        if not isinstance(prop, dict):
            raise ReportError(f"Bản ghi {rec.get('record_id')!r} thiếu proposal hợp lệ")
        rev = rec.get("review")
        if rev is not None and not isinstance(rev, dict):
            raise ReportError(f"Bản ghi {rec.get('record_id')!r} có review không hợp lệ")

        deltas: dict[str, Any] = {}
        if rev is not None:
            raw_deltas = rev.get("deltas")
            if raw_deltas is not None:
                if not isinstance(raw_deltas, dict):
                    raise ReportError(f"Bản ghi {rec.get('record_id')!r} có deltas không hợp lệ")
                deltas = raw_deltas

        row_values: list[Any] = [
            rec.get("record_id"),
            prop.get("case_ref"),
            prop.get("site_fdi"),
            rev.get("verdict") if rev is not None else None,
            rev.get("base_candidate_id") if rev is not None else None,
            rev.get("override_of_rejected") if rev is not None else None,
            deltas.get("platform_shift_mm"),
            deltas.get("apex_shift_mm"),
            deltas.get("axis_angle_deg"),
            deltas.get("diameter_mm"),
            deltas.get("length_mm"),
            deltas.get("graft_volume_mm3"),
            deltas.get("implant_kind_changed"),
            deltas.get("graft_type_changed"),
            deltas.get("catalog_ref_changed"),
            extract_reason_codes(rev.get("reasons")) if rev is not None else MISSING_DISPLAY,
            rev.get("planning_minutes") if rev is not None else None,
            rev.get("baseline_minutes") if rev is not None else None,
        ]
        rows.append([_csv_cell(v) for v in row_values])
    return rows


def _fmt_rate(entry: dict[str, Any]) -> str:
    rate = entry.get("rate")
    count = entry.get("count", 0)
    n = entry.get("n", 0)
    if rate is None:
        return f"{MISSING_DISPLAY} (n={n})"
    pct = float(rate) * 100.0
    if pct == 0.0:
        pct = 0.0
    return f"{pct:.1f}% ({count}/{n})"


def _fmt_mag(val: Any, unit: str) -> str:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return MISSING_DISPLAY
    fval = float(val)
    if fval == 0.0:
        fval = 0.0
    return f"{fval:.2f}{unit}"


def _fmt_minutes(val: Any) -> str:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return MISSING_DISPLAY
    fval = float(val)
    if fval == 0.0:
        fval = 0.0
    return f"{fval:.1f} phút"


def _fmt_ratio(val: Any) -> str:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return MISSING_DISPLAY
    fval = float(val)
    if fval == 0.0:
        fval = 0.0
    return f"{fval:.3f}"


def _fmt_time_saved(pt: dict[str, Any]) -> str:
    ratio = pt.get("median_ratio")
    eng = pt.get("median_engine_min")
    base = pt.get("median_baseline_min")
    if ratio is None or eng is None or base is None:
        return MISSING_DISPLAY
    saved_pct = (1.0 - float(ratio)) * 100.0
    if saved_pct == 0.0:
        saved_pct = 0.0
    diff_min = float(base) - float(eng)
    if diff_min == 0.0:
        diff_min = 0.0
    return f"{saved_pct:.1f}% (chênh trung vị: {diff_min:+.1f} phút)"


def _fmt_tol_num(val: Any) -> str:
    fval = float(val)
    if fval == 0.0:
        fval = 0.0
    return f"{fval:g}"


def format_vietnamese_summary(payload: dict[str, Any]) -> str:
    """Tạo bảng tóm tắt tiếng Việt in ra màn hình. Mọi giá trị None in '—', không in 0."""
    tol = payload["tolerance"]
    agr = payload["agreement"]
    cv = payload["constraint_violation"]
    acc = payload["acceptance"]
    corr = payload["correction"]
    pt = payload["planning_time"]
    last_hash = payload.get("last_hash")
    hash_disp = MISSING_DISPLAY if last_hash is None else str(last_hash)

    lines: list[str] = [
        "=" * 74,
        "BÁO CÁO ĐÁNH GIÁ DECISION ENGINE — EXPERT KNOWLEDGE BASE (ImplantVN)",
        "=" * 74,
        f"Tổng số đề xuất (proposals)          : {payload['n_proposals']}",
        f"Số ca đã được chuyên gia duyệt       : {payload['n_reviewed']}",
        f"Số sự kiện kho đã xác thực chuỗi hash: {payload['kb_records_verified']}",
        f"Hash cuối chuỗi                      : {hash_disp}",
        f"Người duyệt ngưỡng (PlanTolerance)   : {payload['tolerance_approved_by']}",
        (
            "Ngưỡng so khớp (vị trí mm / góc ° / Ø mm / dài mm): "
            f"{_fmt_tol_num(tol['position_mm'])} / "
            f"{_fmt_tol_num(tol['angle_deg'])} / "
            f"{_fmt_tol_num(tol['diameter_mm'])} / "
            f"{_fmt_tol_num(tol['length_mm'])}"
        ),
        "",
        "--- 1. ĐỒNG THUẬN & VI PHẠM RÀNG BUỘC ---",
        f"{'Chỉ số':<38} | Kết quả",
        f"{'-' * 38}-+-{'-' * 33}",
        f"{'Top-1 agreement':<38} | {_fmt_rate(agr['top1'])}",
        f"{'Top-3 agreement':<38} | {_fmt_rate(agr['top3'])}",
        f"{'Tỷ lệ vi phạm ràng buộc':<38} | {_fmt_rate(cv)}",
        "",
        "--- 2. TỶ LỆ CHẤP NHẬN / HIỆU CHỈNH / BÁC BỎ ---",
        f"{'Chỉ số':<38} | Kết quả",
        f"{'-' * 38}-+-{'-' * 33}",
        f"{'Chấp nhận nguyên phương án (accepted)':<38} | {_fmt_rate(acc['accepted'])}",
        f"{'Hiệu chỉnh phương án (edited)':<38} | {_fmt_rate(acc['edited'])}",
        f"{'Bác bỏ tất cả (rejected_all)':<38} | {_fmt_rate(acc['rejected_all'])}",
        f"{'Chọn phương án bị loại (override)':<38} | {_fmt_rate(acc['override_of_rejected'])}",
        "",
        "--- 3. MỨC HIỆU CHỈNH (TRUNG VỊ & P90) ---",
        f"{'Thông số':<36} | {'n':>4} | {'Trung vị':<13} | P90",
        f"{'-' * 36}-+-{'-' * 4}-+-{'-' * 13}-+-{'-' * 12}",
    ]

    corr_rows = (
        ("Độ dời platform (mm)", "platform_shift_mm", " mm"),
        ("Độ dời apex (mm)", "apex_shift_mm", " mm"),
        ("Độ lệch góc trục (°)", "axis_angle_deg", "°"),
        ("Thay đổi đường kính (mm)", "diameter_mm", " mm"),
        ("Thay đổi chiều dài (mm)", "length_mm", " mm"),
    )
    for label, key, unit in corr_rows:
        entry = corr[key]
        med_str = _fmt_mag(entry["median"], unit)
        p90_str = _fmt_mag(entry["p90"], unit)
        lines.append(f"{label:<36} | {entry['n']:>4} | {med_str:<13} | {p90_str}")

    lines.extend([
        "",
        "--- 4. THỜI GIAN LẬP KẾ HOẠCH ---",
        f"{'Chỉ số':<38} | Kết quả",
        f"{'-' * 38}-+-{'-' * 33}",
        f"{'Số ca có cả engine & baseline (n)':<38} | {pt['n']}",
        f"{'Trung vị có engine':<38} | {_fmt_minutes(pt['median_engine_min'])}",
        f"{'Trung vị thông thường (baseline)':<38} | {_fmt_minutes(pt['median_baseline_min'])}",
        f"{'Tỷ số thời gian (engine / baseline)':<38} | {_fmt_ratio(pt['median_ratio'])}",
        f"{'Thời gian tiết kiệm (1 - tỷ số)':<38} | {_fmt_time_saved(pt)}",
        "",
        "--- 5. ĐỒNG THUẬN GIỮA CHUYÊN GIA (mốc tham chiếu, không phải trần) ---",
    ])

    inter = payload.get("inter_expert_reference")
    if inter is None:
        inter_disp = f"{MISSING_DISPLAY} (chưa cung cấp --expert-pairs)"
    else:
        inter_disp = f"{_fmt_rate(inter)} (mốc tham chiếu, không phải trần)"
    lines.append(f"{'Đồng thuận liên chuyên gia':<38} | {inter_disp}")
    lines.extend([
        "",
        "Ghi chú: Đồng thuận giữa chuyên gia là mốc tham chiếu, không phải trần.",
        "         Lưu dữ liệu hiệu chỉnh không đồng nghĩa AI đã học.",
        "=" * 74,
    ])
    return "\n".join(lines)


def write_outputs(out_dir: Path, payload: dict[str, Any], csv_rows: list[list[str]]) -> tuple[Path, Path]:
    """Ghi report.json và corrections.csv (UTF-8, LF). Chỉ tạo thư mục sau khi chuẩn bị xong dữ liệu."""
    if out_dir.exists() and not out_dir.is_dir():
        raise ReportError(f"Đường dẫn --out đã tồn tại và không phải thư mục: {out_dir}")
    try:
        report_json_text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    except (TypeError, ValueError) as exc:
        raise ReportError(f"Không thể tuần tự hóa report.json hợp lệ: {exc}") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    csv_path = out_dir / "corrections.csv"

    with report_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(report_json_text)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        writer.writerows(csv_rows)

    return report_path, csv_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sinh báo cáo đánh giá Decision Engine từ Expert Knowledge Base "
            "(report.json, corrections.csv và bảng tóm tắt tiếng Việt)."
        )
    )
    parser.add_argument(
        "--kb",
        required=True,
        help="Đường dẫn file kho tri thức JSONL (bắt buộc; được kiểm tra verify() trước tiên).",
    )
    parser.add_argument(
        "--tolerance",
        required=True,
        help="Đường dẫn file JSON cấu hình PlanTolerance đã được người duyệt ký (bắt buộc, không mặc định).",
    )
    parser.add_argument(
        "--expert-pairs",
        default=None,
        help="Đường dẫn file JSON danh sách cặp [plan_a, plan_b] tính mốc tham chiếu liên chuyên gia (tùy chọn).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Thư mục xuất report.json và corrections.csv (tùy chọn; bỏ qua để chỉ in tóm tắt ra màn hình).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        # 1. Fail-closed: xác thực chuỗi hash KB trước tiên.
        records, n_events, last_hash = load_verified_kb(Path(args.kb))
        # 2. Đọc ngưỡng PlanTolerance có người duyệt (không có giá trị mặc định).
        tol = load_tolerance(Path(args.tolerance))
        # 3. Đọc cặp liên chuyên gia nếu có.
        expert_pairs = load_expert_pairs(Path(args.expert_pairs)) if args.expert_pairs is not None else None
        # 4. Tính toàn bộ dữ liệu báo cáo & dòng CSV trong bộ nhớ trước khi ghi đĩa.
        payload = build_report_payload(
            records,
            tol,
            n_events=n_events,
            last_hash=last_hash,
            expert_pairs=expert_pairs,
        )
        csv_rows = build_correction_rows(records)
        summary = format_vietnamese_summary(payload)
        # 5. Chỉ ghi file khi toàn bộ bước xác thực và tính toán đều thành công.
        if args.out is not None:
            write_outputs(Path(args.out), payload, csv_rows)
    except (ReportError, KnowledgeError, DecisionError, OSError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1

    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Nội dung hiển thị (tiếng Việt, thuần chuỗi) cho từng bước của ca demo phantom.

Không tính toán: chỉ định dạng số liệu đã có trong :class:`DemoCaseBundle`.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ivn.plan_default import provenance_summary_vi

from .demo_case import SEGMENT_SPECS, DemoCaseBundle

UNAVAILABLE_VI = "không tính được"
_GRAFT_VI = {
    "none": "không ghép",
    "gbr": "ghép xương GBR",
    "sinus_lift_crestal": "nâng xoang kín",
    "sinus_lift_lateral": "nâng xoang hở",
}


def _fmt(value: Optional[float], unit: str = "mm", digits: int = 2) -> str:
    if value is None:
        return UNAVAILABLE_VI
    return f"{value:.{digits}f} {unit}".strip()


def _fmt_vnd(amount: Optional[int]) -> str:
    if amount is None:
        return UNAVAILABLE_VI
    return f"{amount:,}".replace(",", ".") + " VND"


def _measure_value(row: Dict[str, Any]) -> str:
    if row["unit"] == "bool":
        if row["value"] is None:
            return UNAVAILABLE_VI
        return "CÓ" if row["value"] else "không"
    return _fmt(row["value"], row["unit"])


def _manual_rbh_lines(bundle: DemoCaseBundle) -> List[str]:
    """RBH chứng nhận = UNKNOWN (K11h) + số đo tay MÔ PHỎNG lấy từ case JSON (nếu có)."""
    try:
        data = json.loads(bundle.case_json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    lines: List[str] = []
    for m in data.get("measurements", []):
        if "UNKNOWN" in str(m.get("note") or ""):
            val = m.get("value_mm")
            lines.append("- RBH chứng nhận: UNKNOWN (chưa chứng nhận, ô hỗn hợp)")
            if val is not None:
                lines.append(
                    f"- RBH đo tay MÔ PHỎNG (synthetic, reviewer tổng hợp): {float(val):.2f} mm — "
                    "KHÔNG phải số chứng nhận; thực tế cần bác sĩ đo tay xác nhận"
                )
    return lines


def step_lines(bundle: DemoCaseBundle, step_idx: int) -> List[str]:
    """Các dòng nội dung cho Bước *step_idx* (1..9)."""
    head = [bundle.disclaimer_vi]
    if step_idx == 1:
        return head + [
            f"Mã ca: {bundle.case_id}",
            f"Loại dữ liệu: {bundle.data_kind}",
            f"Vị trí mất răng (FDI): {bundle.site_fdi}",
            f"Đường quy trình: {'hàm dưới (ống thần kinh)' if bundle.pathway == 'mandible' else 'hàm trên (xoang)'}",
            f"CBCT phantom: {bundle.volume_data.shape[2]}x{bundle.volume_data.shape[1]}x{bundle.volume_data.shape[0]} voxel",
        ] + bundle.notes
    if step_idx == 3:
        lines = head + ["Segmentation (màu cố định):"]
        for key, mask in bundle.masks.items():
            spec = SEGMENT_SPECS[key]
            lines.append(f"- {spec.name_vi}: {mask.voxel_count} voxel")
        return lines
    if step_idx == 4:
        r, b = bundle.registration, bundle.bite
        return head + [
            f"TRE giữ lại (held-out): {_fmt(r['tre_mm'], 'mm', 3)}",
            f"ICP fitness: {_fmt(r['icp_fitness'], '', 3)}",
            f"Sai số bề mặt RMS: {_fmt(r['surface_rms_mm'], 'mm', 3)}",
            f"Độ trôi landmark: {_fmt(r['landmark_drift_mm'], 'mm', 3)}",
            f"Tỷ lệ kích thước ước lượng: {_fmt(r['estimated_scale'], '', 4)}; det(R)={r['det_rotation']:.4f}",
            f"Cổng ghép IOS-CBCT: {'ĐẠT' if r['gate_passed'] else 'KHÔNG ĐẠT: ' + ', '.join(r['failed_gates'])}",
            f"Bite: {'ĐẠT' if b['passed'] else 'KHÔNG ĐẠT'}; khe cắn {_fmt(b['occlusal_clearance_mm'], 'mm', 3)}; "
            f"xuyên lún {_fmt(b['interpenetration_mm'], 'mm', 3)}",
        ]
    if step_idx == 5:
        lines = head + [f"Số đo cho phương án tham chiếu của pipeline ({bundle.selected_option_id}):"]
        lines.extend(_manual_rbh_lines(bundle))
        for row in bundle.measurement_rows:
            if row["key"] == "residual_bone_height_mm" and row["value"] is None and len(lines) > 2:
                continue  # đã hiện dòng RBH UNKNOWN / đo tay mô phỏng ở trên
            flag = "  <-- CỜ" if row["flag"] else ""
            lines.append(f"- {row['label_vi']}: {_measure_value(row)}{flag}")
        return lines
    if step_idx == 6:
        return head + [
            f"Mão ảo răng {bundle.site_fdi}: {bundle.crown_mesh.vertices_lps.shape[0]} đỉnh, "
            f"{bundle.crown_mesh.faces.shape[0]} mặt (kích thước minh họa theo tham số demo).",
            f"Khe cắn đối kháng (bite): {_fmt(bundle.bite['occlusal_clearance_mm'], 'mm', 3)}; "
            "tiếp xúc tĩnh, không đại diện khớp cắn động.",
        ]
    if step_idx == 7:
        lines = head + [
            f"{len(bundle.options)} phương án ứng viên (không xếp hạng, không có nhãn 'tốt nhất'):"
        ]
        for opt in bundle.options:
            mark = " [dùng cho báo cáo demo]" if opt.is_pipeline_selected else ""
            lines.append(
                f"- {opt.option_id}: D{opt.diameter_mm:g} x L{opt.length_mm:g} mm, "
                f"{_GRAFT_VI.get(opt.graft_type, opt.graft_type)}, {_fmt_vnd(opt.total_vnd)}{mark}"
            )
        lines.extend(provenance_summary_vi(bundle.planning_provenance))  # A11-12: ref catalog chọn + provenance VNS
        return lines
    if step_idx == 8:
        return head + ["Dùng bảng quyết định (Pareto, bị loại kèm lý do, chi phí) bên dưới; bác sĩ tự duyệt."]
    if step_idx == 9:
        return head + [
            f"Chi phí phương án báo cáo: {_fmt_vnd(bundle.cost['total_vnd'])} "
            f"(bảng giá {bundle.cost['catalog_version']})",
            f"PDF tiếng Việt: {bundle.pdf_path}",
            "Chỉ xuất khi Bước 9 đã được bác sĩ duyệt (cổng báo cáo).",
        ]
    return head

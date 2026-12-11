"""A11-12 (G02/G05): xuất gói XNav NGHIÊN CỨU từ kế hoạch implant của một ca. RESEARCH ONLY, không dùng dẫn đường.

Ghép ``ivn.nav_export`` (JSON trung lập ``implantvn.nav_plan``, danh sách implant kiểu XNav ``xnav_export_dict``, gói tar ustar
KHÔNG mã hóa) và ghi vào một thư mục. Mọi tệp mang nhãn ``RESEARCH_ONLY`` trong tên và nội dung; ``approval`` luôn
``not_approved``. ``image_position`` đến từ preset ``config/presets/nav_export_research.json`` (giả định có nhãn: tương đương
hệ tọa độ BSP <-> CBCT_LPS chưa giải mã); thiếu preset -> ``NavExportError`` (UNKNOWN, không đoán 0).

Cổng duyệt (bác sĩ, không phải AI, Bước 9 đã duyệt) do lớp gọi (``ShellSession.export_xnav_research``) bảo đảm, giống xuất PDF.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from . import nav_export as N

PRESET_PATH = Path(__file__).resolve().parents[1] / "config" / "presets" / "nav_export_research.json"
NAV_PLAN_NAME = "nav_plan_RESEARCH_ONLY.json"
XNAV_JSON_NAME = "xnav_research_RESEARCH_ONLY.json"
XNAV_TAR_NAME = "xnav_research_RESEARCH_ONLY.tar"
LABEL_NAME = "RESEARCH_ONLY.txt"


def load_xnav_image_position(path: "Optional[Path | str]" = None) -> Tuple[Tuple[float, float, float], Dict[str, Any]]:
    p = Path(path) if path is not None else PRESET_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        rec = data["values"]["xnav.image_position_mm"]
        pos = tuple(float(v) for v in rec["value"])
        if len(pos) != 3 or not rec.get("source"):
            raise ValueError("image_position_mm cần 3 số và nguồn")
        if data.get("requires_doctor_confirmation") is not True:
            raise ValueError("preset phải requires_doctor_confirmation=true")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise N.NavExportError(f"preset XNav thiếu/hỏng ({p.name}): {exc}") from exc
    return pos, {"preset_id": data.get("preset_id"), "preset_source": data.get("preset_source"),
                 "requires_doctor_confirmation": True, "assumption": rec["source"]}


def export_xnav_research(
    dest_dir: "Path | str", *, case_id: str, site_fdi: int, volume: Any, implant_id: str,
    platform_lps: Sequence[float], axis_lps: Sequence[float], diameter_mm: float, length_mm: float,
    catalog_ref: Optional[str] = None, image_affine_lps: Optional[Any] = None, preset_path: "Optional[Path | str]" = None,
) -> Dict[str, Path]:
    """Ghi ``nav_plan``/``xnav`` JSON + tar + nhãn vào ``dest_dir``; trả {tên: đường dẫn}. Không chứa tên/ID bệnh nhân."""
    pos, preset_meta = load_xnav_image_position(preset_path)
    plat = np.asarray(platform_lps, dtype=float)
    ax = np.asarray(axis_lps, dtype=float)
    n = float(np.linalg.norm(ax))
    if ax.shape != (3,) or not np.isfinite(n) or n <= 1e-12:
        raise N.NavExportError("axis_lps không hợp lệ")
    apex = plat + (ax / n) * float(length_mm)
    im = N.make_implant(id=str(implant_id), fdi=int(site_fdi), platform_lps=tuple(plat), apex_lps=tuple(apex),
                        diameter_mm=float(diameter_mm), length_mm=float(length_mm), model=catalog_ref)
    arr = np.asarray(volume)
    aff = None if image_affine_lps is None else np.asarray(image_affine_lps, dtype=float)
    img = N.make_image(
        volume_sha256=N.volume_sha256(arr), shape_ijk=tuple(int(v) for v in arr.shape[::-1]),
        spacing_mm=None if aff is None else tuple(float(np.linalg.norm(aff[:3, i])) for i in range(3)),
    )
    plan = N.make_plan(img, [im], source="ivn.xnav_case_export (draft_ai, not approved)")
    xnav = N.xnav_export_dict(plan, image_position=pos)
    xnav["image_position_mm"] = list(pos)
    xnav["image_position_assumption"] = preset_meta
    xnav["approval"] = "not_approved"
    nav_text = N.dumps(plan)
    xnav_text = json.dumps(xnav, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tar_bytes = N.mininavident_style_tar({NAV_PLAN_NAME: nav_text.encode("utf-8"), XNAV_JSON_NAME: xnav_text.encode("utf-8")})
    d = Path(dest_dir)
    d.mkdir(parents=True, exist_ok=True)
    out = {NAV_PLAN_NAME: d / NAV_PLAN_NAME, XNAV_JSON_NAME: d / XNAV_JSON_NAME, XNAV_TAR_NAME: d / XNAV_TAR_NAME,
           LABEL_NAME: d / LABEL_NAME}
    out[NAV_PLAN_NAME].write_text(nav_text, encoding="utf-8")
    out[XNAV_JSON_NAME].write_text(xnav_text, encoding="utf-8")
    out[XNAV_TAR_NAME].write_bytes(tar_bytes)
    out[LABEL_NAME].write_text(N.XNAV_RESEARCH_LABEL + "\n" + N.RESEARCH_LABEL + "\n", encoding="utf-8")
    return out


__all__ = ["export_xnav_research", "load_xnav_image_position", "NAV_PLAN_NAME", "XNAV_JSON_NAME", "XNAV_TAR_NAME", "LABEL_NAME"]

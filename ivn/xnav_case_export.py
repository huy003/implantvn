"""A11-12 (G02/G05): xuất gói XNav NGHIÊN CỨU từ kế hoạch implant của một ca. RESEARCH ONLY, không dùng dẫn đường.

Ghép ``ivn.nav_export`` (JSON trung lập ``implantvn.nav_plan``, danh sách implant kiểu XNav ``xnav_export_dict``, gói tar ustar
KHÔNG mã hóa) và ghi vào một thư mục. Mọi tệp mang nhãn ``RESEARCH_ONLY`` trong tên và nội dung; ``approval`` luôn
``not_approved``. ``image_position`` đến từ preset ``config/presets/nav_export_research.json`` (giả định có nhãn: tương đương
hệ tọa độ BSP <-> CBCT_LPS chưa giải mã); thiếu preset -> ``NavExportError`` (UNKNOWN, không đoán 0).

V2-48: mọi kiểm tra chạy TRƯỚC khi ghi bất kỳ tệp nào (fail closed, không để lại thư mục dở dang): ``image_position`` hữu hạn,
affine ảnh (hình học DICOM: IPP/IOP/PixelSpacing) hợp lệ, ma trận implant SE(3) (det > 0, scale = 1), và khứ hồi ngược
platform/apex/trục (XNav + Navident, đi qua JSON đã tuần tự hóa) <= 1e-6 mm / 1e-6 deg. Gói luôn mang ``ESTIMATED`` (chưa hiệu
chuẩn thiết bị đích) và ``RESEARCH ONLY``. Việc xuất KHÔNG chạm ``ReviewGraph``.

Cổng duyệt (bác sĩ, không phải AI, Bước 9 đã duyệt) do lớp gọi (``ShellSession.export_xnav_research``) bảo đảm, giống xuất PDF.
"""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from . import nav_export as N
from . import frames

PRESET_PATH = Path(__file__).resolve().parents[1] / "config" / "presets" / "nav_export_research.json"
NAV_PLAN_NAME = "nav_plan_RESEARCH_ONLY.json"
XNAV_JSON_NAME = "xnav_research_RESEARCH_ONLY.json"
XNAV_TAR_NAME = "xnav_research_RESEARCH_ONLY.tar"
LABEL_NAME = "RESEARCH_ONLY.txt"
IMAGE_GEOMETRY_LABEL = "ESTIMATED - hình học ảnh suy từ affine của bundle; không phải thông số DICOM gốc của thiết bị"


def load_xnav_image_position(path: "Optional[Path | str]" = None) -> Tuple[Tuple[float, float, float], Dict[str, Any]]:
    p = Path(path) if path is not None else PRESET_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_no_const, object_pairs_hook=N._no_dup)
        if not isinstance(data, dict):
            raise ValueError("preset phải là JSON object")
        rec = data["values"]["xnav.image_position_mm"]
        if not isinstance(rec, dict) or not isinstance(rec.get("value"), list):
            raise ValueError("image_position_mm phải là danh sách 3 số")
        pos = N.validate_image_position(rec["value"], "preset image_position_mm")
        if not rec.get("source"):
            raise ValueError("image_position_mm cần nguồn")
        if data.get("requires_doctor_confirmation") is not True:
            raise ValueError("preset phải requires_doctor_confirmation=true")
    except N.NavExportError:
        raise
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise N.NavExportError(f"preset XNav thiếu/hỏng ({p.name}): {exc}") from exc
    return pos, {"preset_id": data.get("preset_id"), "preset_source": data.get("preset_source"),
                 "requires_doctor_confirmation": True, "assumption": rec["source"]}


def _image_geometry(aff: np.ndarray, arr_shape: Tuple[int, ...], platform: np.ndarray, apex: np.ndarray) -> Dict[str, Any]:
    """Hình học DICOM suy từ affine + vị trí hai đầu implant theo chỉ số ijk (thông tin, không chặn)."""
    geom = N.dicom_geometry_from_affine(aff)
    inv = np.linalg.inv(aff)
    ijk = {}
    inside = True
    shape_ijk = np.asarray(arr_shape[::-1], dtype=float)
    for key, pt in (("platform_ijk", platform), ("apex_ijk", apex)):
        v = (inv @ np.append(pt, 1.0))[:3]
        ijk[key] = [float(x) for x in v]
        inside = inside and bool(np.all(v >= -0.5) and np.all(v <= shape_ijk - 0.5))
    return {"label": IMAGE_GEOMETRY_LABEL, **geom, **ijk, "implant_ends_inside_volume": inside}


def export_xnav_research(
    dest_dir: "Path | str", *, case_id: str, site_fdi: int, volume: Any, implant_id: str,
    platform_lps: Sequence[float], axis_lps: Sequence[float], diameter_mm: float, length_mm: float,
    catalog_ref: Optional[str] = None, image_affine_lps: Optional[Any] = None, preset_path: "Optional[Path | str]" = None,
) -> Dict[str, Path]:
    """Ghi ``nav_plan``/``xnav`` JSON + tar + nhãn vào ``dest_dir``; trả {tên: đường dẫn}. Không chứa tên/ID bệnh nhân."""
    pos, preset_meta = load_xnav_image_position(preset_path)
    try:
        return _export_xnav_research(
            dest_dir, pos, preset_meta, case_id=case_id, site_fdi=site_fdi, volume=volume, implant_id=implant_id,
            platform_lps=platform_lps, axis_lps=axis_lps, diameter_mm=diameter_mm, length_mm=length_mm,
            catalog_ref=catalog_ref, image_affine_lps=image_affine_lps)
    except N.NavExportError:
        raise
    except (frames.FrameError, OverflowError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise N.NavExportError(f"xuất XNav nghiên cứu thất bại: {exc}") from exc


def _export_xnav_research(
    dest_dir: "Path | str", pos: Tuple[float, float, float], preset_meta: Dict[str, Any], *, case_id: str,
    site_fdi: int, volume: Any, implant_id: str, platform_lps: Sequence[float], axis_lps: Sequence[float],
    diameter_mm: float, length_mm: float, catalog_ref: Optional[str], image_affine_lps: Optional[Any],
) -> Dict[str, Path]:
    plat = N._float_array(platform_lps, "platform_lps")
    ax = N._float_array(axis_lps, "axis_lps")
    diameter = N._num(diameter_mm, "diameter_mm", positive=True)
    length = N._num(length_mm, "length_mm", positive=True)
    if plat.shape != (3,) or ax.shape != (3,) or not (np.all(np.isfinite(plat)) and np.all(np.isfinite(ax))):
        raise N.NavExportError("platform_lps/axis_lps cần đúng 3 số hữu hạn")
    n = float(np.linalg.norm(ax))
    if not np.isfinite(n) or n <= 1e-12:
        raise N.NavExportError("axis_lps không hợp lệ")
    apex = plat + (ax / n) * length
    im = N.make_implant(id=str(implant_id), fdi=N.validate_fdi(site_fdi), platform_lps=tuple(plat), apex_lps=tuple(apex),
                        diameter_mm=diameter, length_mm=length, model=catalog_ref)
    try:
        arr = np.asarray(volume)
    except (TypeError, ValueError) as exc:
        raise N.NavExportError(f"volume không hợp lệ: {exc}") from exc
    vol_sha = N.volume_sha256(arr)
    aff = None if image_affine_lps is None else N._float_array(image_affine_lps, "image_affine_lps")
    geometry = None if aff is None else _image_geometry(aff, arr.shape, plat, apex)
    img = N.make_image(
        volume_sha256=vol_sha, shape_ijk=tuple(int(v) for v in arr.shape[::-1]),
        spacing_mm=None if geometry is None else tuple(geometry["spacing_ijk_mm"]),
    )
    plan = N.make_plan(img, [im], source="ivn.xnav_case_export (draft_ai, not approved)")
    xnav = N.xnav_export_dict(plan, image_position=pos)
    navident = N.navident_research_dict(plan)
    # Khứ hồi trên bản ĐÃ tuần tự hóa (đúng thứ sẽ ghi ra đĩa), không trên đối tượng trong bộ nhớ.
    wire = json.loads(json.dumps({"xnav": xnav, "navident": navident}, allow_nan=False))
    report = N.xnav_roundtrip_report(plan, wire["xnav"], wire["navident"], image_position=pos)
    xnav["image_position_mm"] = list(pos)
    xnav["image_position_assumption"] = preset_meta
    xnav["approval"] = "not_approved"
    xnav["navident_research"] = navident
    xnav["roundtrip_check"] = report
    if geometry is not None:
        xnav["image_geometry"] = geometry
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


def _no_const(tok: str) -> Any:
    raise N.NavExportError(f"JSON chứa hằng không hợp lệ {tok}")


def verify_xnav_research_package(dest_dir: "Path | str") -> Dict[str, Any]:
    """Đọc lại gói đã ghi (nav_plan + xnav JSON + tar + nhãn), tái tạo platform/apex/trục từ tệp trên đĩa và so với kế hoạch.

    Fail closed (``NavExportError``) khi thiếu tệp, tar không khớp byte, thiếu nhãn, hoặc khứ hồi > 1e-6 mm / 1e-6 deg.
    """
    d = Path(dest_dir)
    try:
        plan = N.read_nav_plan(d / NAV_PLAN_NAME)
        raw = {n: (d / n).read_bytes() for n in (XNAV_JSON_NAME, XNAV_TAR_NAME, LABEL_NAME)}
        xnav = json.loads(raw[XNAV_JSON_NAME].decode("utf-8"), parse_constant=_no_const, object_pairs_hook=N._no_dup)
    except (OSError, ValueError, UnicodeDecodeError, RecursionError, OverflowError) as exc:
        if isinstance(exc, N.NavExportError):
            raise
        raise N.NavExportError(f"không đọc được gói XNav nghiên cứu: {exc}") from exc
    if not isinstance(xnav, dict):
        raise N.NavExportError("xnav JSON phải là object")
    if N.XNAV_RESEARCH_LABEL not in raw[LABEL_NAME].decode("utf-8", "replace"):
        raise N.NavExportError("RESEARCH_ONLY.txt thiếu nhãn")
    try:
        with tarfile.open(fileobj=io.BytesIO(raw[XNAV_TAR_NAME])) as tf:
            members = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    except (tarfile.TarError, AttributeError) as exc:
        raise N.NavExportError(f"tar hỏng: {exc}") from exc
    if (members.get(XNAV_JSON_NAME) != raw[XNAV_JSON_NAME] or members.get(NAV_PLAN_NAME) != (d / NAV_PLAN_NAME).read_bytes()
            or N.XNAV_RESEARCH_LABEL not in members.get(LABEL_NAME, b"").decode("utf-8", "replace")):
        raise N.NavExportError("tar không khớp tệp rời hoặc thiếu nhãn")
    pos = N.validate_image_position(xnav.get("image_position_mm"), "image_position_mm trong gói")
    report = N.xnav_roundtrip_report(plan, xnav, xnav.get("navident_research"), image_position=pos)
    if not report["navident_checked"]:
        raise N.NavExportError("gói thiếu navident_research")
    return {**report, "tar_members": sorted(members)}


__all__ = ["export_xnav_research", "load_xnav_image_position", "verify_xnav_research_package", "NAV_PLAN_NAME",
           "XNAV_JSON_NAME", "XNAV_TAR_NAME", "LABEL_NAME"]

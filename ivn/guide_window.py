"""A11-05 (WP-A, dossier R-02): điều phối thân máng có cửa sổ kiểm tra + hốc sleeve bậc thang.

NGHIÊN CỨU, KHÔNG DÙNG LÀM MÁNG PHẪU THUẬT. Kết quả luôn là NHÁP (``review_status == "draft"``) cần bác sĩ duyệt;
module này KHÔNG có đường nào đánh dấu approved (cổng duyệt ``ReviewGraph``/``WorkflowGate`` giữ quyền đó).

Thành phần (sát BSR, ``docs/research/R-02_R-03_bsr_dossier.md``):
- :func:`build_guide_with_windows` — gọi ``guide_body.build_guide_body`` với ``windows``/``seats`` (cửa sổ = hộp có hướng
  trừ ở mức trường, ``guide::CBoxGenerator``; hốc = trụ trừ cứng ``+0x4e8``), backend iso FlyingEdges VTK khi có.
  Drill-stop (``BSP!0x140b595d0``) chưa đủ dữ liệu (f₄₀₀ [CXM], H_ds/D_ds [S]) -> truyền ``drill_stop`` = FAIL CLOSED.
- :func:`bsr_window_auto_size` — kích thước cửa sổ tự sinh ``BSP!0x140b540e0`` [L3]: X = 0.9·w_t, Y = 1.5·T + 5.0,
  Z = max(2.0, 3.0·T), T = max(endo, guide thickness) (``BSP!0x140279680``).
- :func:`auto_window_specs` — "mỗi X răng" (``GuideWindowGeneratedEveryXTooth``, quan sát 3). Chỗ chưa giải mã:
  chỉ số răng bắt đầu (``0x140b532d0``, [CXM]) -> tham số ``start_index`` BẮT BUỘC; vị trí/hướng hộp (tịnh tiến 1.0/1.5
  theo nhóm răng {3,4,11,12}, [P] nghĩa [S]) KHÔNG tái hiện: tâm = trung điểm hai mốc răng, X dọc mốc gần→xa, Y dọc
  ``up_axis_lps`` (hướng chèn), Z = X×Y — mọi cửa sổ tự sinh gắn nhãn ESTIMATED, cần bác sĩ chỉnh/duyệt.
- :func:`load_guide_preset` — preset quan sát ``config/presets/guide_bsr_observed.json`` (``preset_source="bsr_observed"``,
  ``requires_doctor_confirmation=true``); preset sai nhãn -> lỗi.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.guide_body import (GuideBodyError, GuideBodyResult, SleeveSeatSpec, WindowSpec, build_guide_body,
                            seat_spec_bsr)

__all__ = [
    "GuideWindowError", "GuidePreset", "ToothLandmarks", "AutoWindowResult", "GuideWindowResult",
    "PRESET_PATH", "REVIEW_STATUS_DRAFT", "STATUS_LABELS", "load_guide_preset", "bsr_window_auto_size",
    "window_matrix", "auto_window_specs", "build_guide_with_windows", "seat_spec_bsr",
]

PRESET_PATH = Path(__file__).resolve().parents[1] / "config" / "presets" / "guide_bsr_observed.json"
REVIEW_STATUS_DRAFT = "draft"
STATUS_LABELS = ("ESTIMATED", "bsr_observed", "cần bác sĩ duyệt", "RESEARCH ONLY")
_DBL_MIN = 2.2250738585072014e-308   # BSP!0x140b540e0: w_t^2 < DBL_MIN -> vector rỗng


class GuideWindowError(GuideBodyError):
    """Đầu vào cửa sổ/hốc/preset không hợp lệ hoặc tính năng chưa đủ dữ liệu BSR (fail closed)."""


# ---------------------------------------------------------------------------- preset


@dataclass(frozen=True)
class GuidePreset:
    """Preset quan sát BSR (đã kiểm nhãn). ``values[key]["value"]`` + ``["source"]`` (địa chỉ nhị phân)."""

    values: Dict[str, Dict[str, Any]]
    preset_source: str
    requires_doctor_confirmation: bool
    path: str

    def value(self, key: str) -> Any:
        if key not in self.values or "value" not in self.values[key]:
            raise GuideWindowError(f"preset thiếu khóa {key!r}")
        return self.values[key]["value"]

    def source(self, key: str) -> str:
        return str(self.values.get(key, {}).get("source", ""))

    def window_default_size(self) -> Tuple[float, float, float]:
        v = self.value("guide.window.default_size_mm")
        return (float(v[0]), float(v[1]), float(v[2]))


def load_guide_preset(path: Optional[Path] = None) -> GuidePreset:
    p = Path(path) if path is not None else PRESET_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GuideWindowError(f"không đọc được preset {p.name}: {exc}") from exc
    if data.get("preset_source") != "bsr_observed":
        raise GuideWindowError("preset phải có preset_source='bsr_observed'")
    if data.get("requires_doctor_confirmation") is not True:
        raise GuideWindowError("preset phải có requires_doctor_confirmation=true")
    vals = data.get("values")
    if not isinstance(vals, dict) or not vals:
        raise GuideWindowError("preset thiếu 'values'")
    for k, rec in vals.items():
        if not isinstance(rec, dict) or "value" not in rec or not rec.get("source"):
            raise GuideWindowError(f"preset: khóa {k!r} thiếu value/source (mọi giá trị phải kèm địa chỉ nguồn)")
    return GuidePreset(vals, "bsr_observed", True, p.name)


# ---------------------------------------------------------------------------- cửa sổ tự sinh


def _pos(x: Any, name: str) -> float:
    if isinstance(x, (bool, str, bytes)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise GuideWindowError(f"{name}: {x!r} phải là số")
    v = float(x)
    if not math.isfinite(v) or v <= 0.0:
        raise GuideWindowError(f"{name}: {v} phải hữu hạn > 0")
    return v


def bsr_window_auto_size(tooth_width_mm: float, guide_thickness_mm: float,
                         endo_thickness_mm: float) -> Tuple[float, float, float]:
    """``BSP!0x140b540e0``: (0.9·w_t, 1.5·T + 5.0, max(2.0, 3.0·T)), T = max(endo, guide). Tham số bắt buộc."""
    w = _pos(tooth_width_mm, "tooth_width_mm")
    T = max(_pos(guide_thickness_mm, "guide_thickness_mm"), _pos(endo_thickness_mm, "endo_thickness_mm"))
    return (0.9 * w, 1.5 * T + 5.0, max(2.0, 3.0 * T))


def window_matrix(center_lps: Any, x_axis_lps: Any, up_axis_lps: Any) -> np.ndarray:
    """Ma trận cứng 4x4: X = x_axis chuẩn hóa, Y = up chiếu vuông góc X, Z = X × Y, tâm = center."""
    c = np.asarray(center_lps, dtype=np.float64).reshape(-1)
    x = np.asarray(x_axis_lps, dtype=np.float64).reshape(-1)
    up = np.asarray(up_axis_lps, dtype=np.float64).reshape(-1)
    if c.shape != (3,) or x.shape != (3,) or up.shape != (3,) or not (np.all(np.isfinite(c)) and np.all(np.isfinite(x))
                                                                      and np.all(np.isfinite(up))):
        raise GuideWindowError("window_matrix: cần 3 vector 3 số hữu hạn")
    nx = float(np.linalg.norm(x))
    if nx <= 1e-9:
        raise GuideWindowError("window_matrix: trục X suy biến")
    x = x / nx
    y = up - (up @ x) * x
    ny = float(np.linalg.norm(y))
    if ny <= 1e-6 * max(1.0, float(np.linalg.norm(up))):
        raise GuideWindowError("window_matrix: up_axis song song trục X")
    y = y / ny
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, np.cross(x, y), c
    return m


@dataclass(frozen=True)
class ToothLandmarks:
    """Răng có hai điểm mốc (BSR: hai vector 3D ``+0xc0..+0xe8`` của bản ghi răng; [S] gần–xa). LPS mm."""

    fdi: int
    mesial_lps: Any
    distal_lps: Any


@dataclass(frozen=True)
class AutoWindowResult:
    windows: Tuple[WindowSpec, ...]
    selected_fdi: Tuple[int, ...]
    skipped: Tuple[Tuple[int, str], ...]
    provenance: Dict[str, Any]
    labels: Tuple[str, ...] = STATUS_LABELS


def auto_window_specs(teeth: Sequence[ToothLandmarks], *, guide_thickness_mm: float, endo_thickness_mm: float,
                      every_x_tooth: int, start_index: int, up_axis_lps: Any) -> AutoWindowResult:
    """Cửa sổ tự sinh mỗi ``every_x_tooth`` răng theo THỨ TỰ CUNG người gọi đưa vào (chỉ số start_index, +X, +2X...).

    ``start_index`` BẮT BUỘC (quy tắc chọn răng của BSR ``0x140b532d0`` mới L2 [CXM]). Răng có w_t² < DBL_MIN bị bỏ
    (như BSR trả vector rỗng) và ghi vào ``skipped``. Không chọn được răng nào -> ``GuideWindowError`` (fail closed).
    """
    if isinstance(teeth, (str, bytes)) or not hasattr(teeth, "__len__") or len(teeth) == 0:
        raise GuideWindowError("teeth: cần dãy ToothLandmarks không rỗng")
    if isinstance(every_x_tooth, bool) or not isinstance(every_x_tooth, (int, np.integer)) or every_x_tooth < 1:
        raise GuideWindowError("every_x_tooth phải là số nguyên >= 1")
    if isinstance(start_index, bool) or not isinstance(start_index, (int, np.integer)) or not 0 <= start_index < len(teeth):
        raise GuideWindowError(f"start_index phải là số nguyên trong [0, {len(teeth) - 1}]")
    wins: List[WindowSpec] = []
    sel: List[int] = []
    skipped: List[Tuple[int, str]] = []
    for idx in range(int(start_index), len(teeth), int(every_x_tooth)):
        t = teeth[idx]
        if not isinstance(t, ToothLandmarks):
            raise GuideWindowError(f"teeth[{idx}]: phải là ToothLandmarks")
        a = np.asarray(t.mesial_lps, dtype=np.float64).reshape(-1)
        b = np.asarray(t.distal_lps, dtype=np.float64).reshape(-1)
        if a.shape != (3,) or b.shape != (3,) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise GuideWindowError(f"răng {t.fdi}: mốc phải là 3 số hữu hạn")
        d = b - a
        w2 = float(d @ d)
        if w2 < _DBL_MIN:
            skipped.append((int(t.fdi), "w_t^2 < DBL_MIN (BSP!0x140b540e0 trả rỗng)"))
            continue
        size = bsr_window_auto_size(math.sqrt(w2), guide_thickness_mm, endo_thickness_mm)
        wins.append(WindowSpec(window_matrix(0.5 * (a + b), d, up_axis_lps), size))
        sel.append(int(t.fdi))
    if not wins:
        raise GuideWindowError("không sinh được cửa sổ nào (mọi răng được chọn đều suy biến)")
    prov = {"size_formula": "BSP!0x140b540e0 (L3)", "every_x_tooth_source": "GuideWindowGeneratedEveryXTooth BSP!0x140279680",
            "selection_rule": "start_index do người gọi chọn — quy tắc BSR 0x140b532d0 [CXM]",
            "placement": "tâm = trung điểm mốc, X dọc mốc, Y dọc up_axis — tịnh tiến 1.0/1.5 của BSR chưa tái hiện [CXM]",
            "every_x_tooth": int(every_x_tooth), "start_index": int(start_index)}
    return AutoWindowResult(tuple(wins), tuple(sel), tuple(skipped), prov)


# ---------------------------------------------------------------------------- điều phối


@dataclass(frozen=True)
class GuideWindowResult:
    body: GuideBodyResult
    windows: Tuple[WindowSpec, ...]
    seats: Tuple[Optional[SleeveSeatSpec], ...]
    provenance: Dict[str, Any]
    labels: Tuple[str, ...] = STATUS_LABELS
    review_status: str = REVIEW_STATUS_DRAFT
    requires_doctor_confirmation: bool = True
    timings_s: Dict[str, float] = field(default_factory=dict)


def build_guide_with_windows(vertices: Any, faces: Any, *, footprint: Any, sleeves: Sequence[Any],
                             seats: Optional[Sequence[Optional[SleeveSeatSpec]]], windows: Sequence[WindowSpec],
                             thickness_mm: float, offset_mm: float, spacing_mm: float, bore_gap_mm: float,
                             undercut: str, axis_unit_tol: float, max_grid_bound_fraction: float,
                             drill_stop: Any = None, iso_method: Optional[str] = None,
                             **post: Any) -> GuideWindowResult:
    """Đường dựng máng mặc định khi có sleeve/cửa sổ. Mọi tham số hình học bắt buộc (``seats``/``windows`` phải được
    truyền tường minh: None/[] nghĩa là "không có", không có giá trị ngầm). ``post``: smooth/decimate/hugging/max_voxels/
    max_pair_evals chuyển thẳng cho ``build_guide_body``. Kết quả là NHÁP cần bác sĩ duyệt.
    """
    if drill_stop is not None:
        raise GuideWindowError("drill-stop (BSP!0x140b595d0) chưa hỗ trợ: đường kính hốc 2·f₄₀₀ + d₁ có f₄₀₀ chưa tìm nơi ghi "
                               "[CXM], H_ds/D_ds mới [S] — fail closed, không tự chế")
    if windows is None or isinstance(windows, (str, bytes)):
        raise GuideWindowError("windows: bắt buộc (dùng [] khi không có cửa sổ)")
    wins = tuple(windows)
    allowed = {"smooth", "decimate", "hugging", "max_voxels", "max_pair_evals", "opening_radius_mm", "final_opening"}
    bad = set(post) - allowed
    if bad:
        raise GuideWindowError(f"tham số lạ: {sorted(bad)}")
    body = build_guide_body(vertices, faces, footprint=footprint, sleeves=sleeves, thickness_mm=thickness_mm,
                            offset_mm=offset_mm, spacing_mm=spacing_mm, bore_gap_mm=bore_gap_mm, undercut=undercut,
                            axis_unit_tol=axis_unit_tol, max_grid_bound_fraction=max_grid_bound_fraction,
                            windows=list(wins), seats=seats, iso_method=iso_method, **post)
    seat_t = tuple(seats) if seats is not None else tuple(None for _ in sleeves)
    prov = {"window_csg": "trừ ở mức trường trước iso (guide::CBoxGenerator, BSP!0x140b14680 slot 17; BSP!0x140df77c0 bước 2)",
            "seat_csg": "trụ trừ cứng +0x4e8 (BSP!0x140df77c0 bước 1; BSP!0x140b13140)",
            "iso_method": body.checks.get("iso_method"), "sdf_backend": body.checks.get("sdf_backend"), "preset_source": "bsr_observed",
            "verification": "SYNTHETIC/ESTIMATED — chưa chạy ca thật, chưa so trực tiếp BlueSky"}
    return GuideWindowResult(body, wins, seat_t, prov, timings_s=dict(body.timings_s))

"""RESEARCH ONLY - KHÔNG DÙNG ĐIỀU TRỊ. WP-B (A11-06): mão trên Ti-base + kênh vít (lớp CAD), bám logic BlueSky đã giải mã.

Nguồn: ``docs/research/R-02_R-03_bsr_dossier.md`` §4 (``CAD!0x18013ec50`` pipeline "Crown on Ti-base"; ``CAD!0x18027fca0`` ống
khói; carve ``CAD!0x1800577a0`` / bọc ``CAD!0x1801c9a80``), §6 (preset), §7 WP-B (test giải tích). Mọi giá trị số là THAM SỐ BẮT
BUỘC (preset quan sát ``config/presets/crown_tibase_bsr_observed.json``, nhãn ``bsr_observed``, cần bác sĩ xác nhận).

Thứ tự (khớp BSR §4.1) trong khung cục bộ có +Z = trục abutment:

1. Ti-base (mesh kín).
2. "Ống khói": cắt Ti-base bằng mặt phẳng ngang ở ``h - 0.05`` (giữ phần dưới), lấy tiết diện, đùn thẳng +Z tới đỉnh mão (hoặc
   đỉnh Ti-base, tùy ``chimney_reach``) + 1.0 mm  => vật rắn ống khói không có undercut. Khoảng cách tới ống khói tính CHÍNH XÁC
   (tới các tam giác đã cắt, tới tường lăng trụ của tiết diện 2D), không phải ``max(phi, z - z0)``.
3. Offset: ``M_gap`` = ống khói + khe (khe xi măng ``+0x3f0``); ``M_thk`` = ống khói + khe + min thickness.
4. mão ∪ M_thk (op 0)  => quanh Ti-base luôn có >= min thickness vật liệu.
5. mão - M_gap (op 2)  => lòng gắn Ti-base có khe.
6. mão - kênh vít trụ (op 2, D, trục abutment), chỉ khi bật cờ kênh vít (BSR mặc định bật).

Hai backend CSG (đã đo, ``scripts/bench_a11_06_tibase.py``):
* ``sdf``: CSG trên trường khoảng cách có dấu (min/max) + MỘT lần trích iso (``mesh_offset.iso_surface``; FlyingEdges khi có VTK).
* ``vtk_boolean`` / ``vtk_loop``: ``vtkBooleanOperationPolyDataFilter`` / ``vtkLoopBooleanPolyDataFilter`` trên mesh (M_gap, M_thk
  trích iso từ cùng trường ống khói). Cần VTK (runtime Slicer); thiếu VTK -> lỗi rõ ràng, không rơi âm thầm.

Hành vi carve BSR (§4.2, tolerance ``local_tolerance_mm`` = 1.0): khi A, B rời nhau (khoảng cách > tolerance): op 0 Union = ghép
hai thành phần (``disjoint=True``, báo rõ), op khác (A-B) = GIỮ NGUYÊN A. Ở cấp pipeline, lòng Ti-base rời mão = lỗi (fail closed).

CHỖ CÒN L2 (không tự chế; ghi ở ``CrownTiBaseResult.unresolved_l2`` và ``UNRESOLVED_L2``):
* công thức offset M_gap/M_thk trong ``CAD!0x18027fca0`` sau bước đùn: dùng offset khoảng cách Euclid khe và khe+t (theo §7);
* hình phụ trợ ``CAD!0x1802582e0`` (bước "Merge crown": M_thk A-B hình phụ): ImplantVN thay bằng cắt M_thk trong [đáy, đỉnh] mão theo
  trục để lớp vỏ min thickness không nhô ra ngoài mão (khai báo ``min_thickness_shell_clip``, [S]);
* ``tibase_margin_mm`` ("Titanium base margin" = 1.0): còn bắt buộc/ghi nhận nhưng chưa rõ chỗ dùng -> chưa tác động hình học;
* hệ số simplify 0.5 (``0x180e23030``): không áp (ta trích iso từ trường).
Dossier §4.1 viết đùn "quá đỉnh Ti-base 1.0 mm", brief WP-B/§7 viết "tới đỉnh mão + 1.0": cả hai có trong ``chimney_reach``.

Chỉ dùng numpy + scipy (+ VTK tùy chọn cho backend vtk_*); tương thích Python 3.9 / numpy 1.26.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ivn.frames import FrameError, assert_rigid
from ivn.mesh_offset import (
    MAX_PAIR_EVALS_DEFAULT,
    MAX_VOXELS_DEFAULT,
    MeshOffsetError,
    _closed_manifold_stats,
    iso_surface,
    signed_distance_grid,
    unsigned_distance_grid,
    validate_closed_mesh,
    vtk_available,
)
from ivn.mesh_qc import MeshError
from ivn.mesh_ops import mesh_topology_report
from ivn.crown import (
    CrownError, _MeshQueryAccel, _contains_shell, _faces_inside, _overlaps, _surface_crossing, _surface_distance_mm,
)

__all__ = [
    "CrownTiBaseError",
    "ScrewChannelSpec",
    "EmergenceProfileSpec",
    "CrownTiBaseParams",
    "CrownTiBaseResult",
    "CarveResult",
    "CARVE_UNION",
    "CARVE_INTERSECTION",
    "CARVE_DIFFERENCE",
    "CARVE_REVERSE_DIFFERENCE",
    "BACKENDS",
    "UNRESOLVED_L2",
    "DEFAULT_TIBASE_PRESET",
    "BSR_EMERGENCE_BEVEL_H_MM",
    "BSR_EMERGENCE_MARGIN_Z_MM",
    "BSR_EMERGENCE_BEVEL_FACTOR",
    "BSR_EMERGENCE_OUTER_SCALE",
    "BSR_EMERGENCE_SIDES",
    "load_crown_tibase_params",
    "emergence_profile_rz",
    "emergence_profile_cutter_mesh",
    "carve_meshes",
    "build_crown_on_tibase",
    "cylinder_mesh",
    "count_components",
]

DEFAULT_TIBASE_PRESET = Path(__file__).resolve().parents[1] / "config" / "presets" / "crown_tibase_bsr_observed.json"
PRESET_SOURCE = "bsr_observed"
BACKENDS = ("sdf", "vtk_boolean", "vtk_loop")
CHIMNEY_REACHES = ("crown_top", "tibase_top")

# Hằng số quan sát BSR (R-08 §4.3, CAD!0x1802582e0) cho dụng cụ cắt thoát cổ vát 45°; không phải ngưỡng lâm sàng.
BSR_EMERGENCE_BEVEL_H_MM = 0.3
BSR_EMERGENCE_MARGIN_Z_MM = 0.01
BSR_EMERGENCE_BEVEL_FACTOR = 1.5
BSR_EMERGENCE_OUTER_SCALE = 4.0
BSR_EMERGENCE_SIDES = 200

# Mã op carve BSR (CAD!0x1800577a0): 0 Union, 1 Intersection, 2 A-B, 3 B-A (4, 5 chưa hỗ trợ).
CARVE_UNION, CARVE_INTERSECTION, CARVE_DIFFERENCE, CARVE_REVERSE_DIFFERENCE = 0, 1, 2, 3

UNRESOLVED_L2: Tuple[str, ...] = (
    "RESOLVED_L3(R-07 §4.1, CAD!0x18027fca0/0x18027f1e0/0x18027f6f0): offset Euclid g và g+t_min khớp SDF",
    "RESOLVED_L3(R-08 §4.3, CAD!0x1802582e0): dụng cụ cắt vát 45° khả dụng qua EmergenceProfileSpec (opt-in); mặc định giữ min_thickness_shell_clip tương thích ngược",
    "tibase_margin_mm('Titanium base margin'): ghi nhận, chưa rõ chỗ dùng -> chưa tác động hình học",
    "simplify_0.5(0x180e23030): không áp dụng (iso-surface trực tiếp từ trường SDF)",
    "chimney_reach: dossier §4.1 'quá đỉnh Ti-base 1.0 mm' khác brief/§7 'tới đỉnh mão + 1.0': cả hai được hỗ trợ, bác sĩ/Lead chọn",
)

_JITTER = (0.3141592653589793, 0.2718281828459045, 0.1618033988749895)  # theo bước lưới: tránh nút trùng đúng mặt/cạnh
_SQRT3_2 = math.sqrt(3.0) / 2.0
_Z_NUDGE = 1e-6


class CrownTiBaseError(MeshError):
    """Đầu vào/tham số không hợp lệ hoặc kết quả không qua kiểm tra (fail closed)."""


# --------------------------------------------------------------------------------------------------
# Tham số / kết quả
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ScrewChannelSpec:
    """Trụ kênh vít (BSR: trụ kín N = 100 cạnh, r = D/2, z in [-L/2, L/2] trong khung label = trục abutment).

    Mọi trường bắt buộc: ``center_lps`` (tâm đoạn trụ) và ``direction_lps`` (trục) trong cùng hệ với mesh (CBCT_LPS).
    """

    diameter_mm: float
    length_mm: float
    center_lps: Tuple[float, float, float]
    direction_lps: Tuple[float, float, float]
    sides: int = 100


@dataclass(frozen=True)
class EmergenceProfileSpec:
    """Biên dạng dụng cụ cắt thoát cổ Ti-base/abutment vát 45° BSR (``CAD!0x1802582e0``, R-08 §4.3).

    Profile kín ``(r, z)`` quay 360° quanh trục Z cục bộ (``r0 = 0.5 * tibase_diameter_mm``, ``R = r0 + bevel_factor * h``):
    ``(0, z0) -> (r0, z0) -> (R, z0 - 1.5*h) -> (4*R, z0 - 1.5*h) -> (4*R, 4*R + z0) -> (r0, 4*R + z0) -> (0, 4*R + z0)``.
    Với hằng quan sát BSR (``h = 0.3 mm``, ``z0 = 0.01 mm``, ``bevel_factor = 1.5``, ``outer_scale = 4.0``, ``sides = 200``):
    vát 45° từ ``(r0, 0.01)`` tới ``(r0 + 0.45, -0.44)``.
    """

    tibase_diameter_mm: float
    bevel_height_h_mm: float = BSR_EMERGENCE_BEVEL_H_MM
    margin_z_offset_mm: float = BSR_EMERGENCE_MARGIN_Z_MM
    bevel_factor: float = BSR_EMERGENCE_BEVEL_FACTOR
    outer_scale: float = BSR_EMERGENCE_OUTER_SCALE
    sides: int = BSR_EMERGENCE_SIDES

    def validate(self) -> None:
        def num(name: str, v: Any) -> float:
            if isinstance(v, (bool, np.bool_, str, bytes)) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise CrownTiBaseError(f"emergence_profile.{name}: cần số thực, nhận {v!r}")
            x = float(v)
            if not math.isfinite(x):
                raise CrownTiBaseError(f"emergence_profile.{name}: phải hữu hạn, nhận {v!r}")
            return x

        d = num("tibase_diameter_mm", self.tibase_diameter_mm)
        if d <= 0.0:
            raise CrownTiBaseError(f"emergence_profile.tibase_diameter_mm phải > 0, nhận {d}")
        h = num("bevel_height_h_mm", self.bevel_height_h_mm)
        if h <= 0.0:
            raise CrownTiBaseError(f"emergence_profile.bevel_height_h_mm phải > 0, nhận {h}")
        z0 = num("margin_z_offset_mm", self.margin_z_offset_mm)
        if z0 < 0.0:
            raise CrownTiBaseError(f"emergence_profile.margin_z_offset_mm phải >= 0, nhận {z0}")
        bf = num("bevel_factor", self.bevel_factor)
        if bf <= 0.0:
            raise CrownTiBaseError(f"emergence_profile.bevel_factor phải > 0, nhận {bf}")
        os_ = num("outer_scale", self.outer_scale)
        if os_ <= 1.0:
            raise CrownTiBaseError(f"emergence_profile.outer_scale phải > 1, nhận {os_}")
        if isinstance(self.sides, (bool, np.bool_)) or not isinstance(self.sides, (int, np.integer)) or int(self.sides) < 3:
            raise CrownTiBaseError(f"emergence_profile.sides phải là số nguyên >= 3, nhận {self.sides!r}")
        r0 = 0.5 * d
        bevel = bf * h
        r_bev = r0 + bevel
        r_out = os_ * r_bev
        z_bev = z0 - bevel
        z_top = os_ * r_bev + z0
        if not (math.isfinite(r_out) and math.isfinite(z_bev) and math.isfinite(z_top)
                and 0.0 < r0 < r_bev < r_out and z_bev < z0 < z_top):
            raise CrownTiBaseError("emergence_profile: kích thước không hợp lệ hoặc tràn số")

    @property
    def r0_mm(self) -> float:
        return 0.5 * float(self.tibase_diameter_mm)

    @property
    def bevel_mm(self) -> float:
        return float(self.bevel_factor) * float(self.bevel_height_h_mm)

    @property
    def bevel_outer_radius_mm(self) -> float:
        return self.r0_mm + self.bevel_mm

    @property
    def bevel_bottom_z_mm(self) -> float:
        return float(self.margin_z_offset_mm) - self.bevel_mm

    @property
    def outer_radius_mm(self) -> float:
        return float(self.outer_scale) * self.bevel_outer_radius_mm

    @property
    def top_z_mm(self) -> float:
        return float(self.outer_scale) * self.bevel_outer_radius_mm + float(self.margin_z_offset_mm)


@dataclass(frozen=True)
class CrownTiBaseParams:
    """Tham số BẮT BUỘC (không có mặc định lâm sàng). Giá trị quan sát BSR nằm ở preset, không ở đây."""

    gap_mm: float                       # khe xi măng của ca (> 0; R-08 §4.3 đính chính +0x3f0 là Minimal thickness)
    min_thickness_mm: float             # BSR quan sát (+0x3f0 Minimal thickness; miền [0.05, 2.5])
    tibase_margin_mm: float             # BSR 1.0, miền [-3, 3]; L2: chưa tác động hình học
    chimney_cut_below_top_mm: float     # BSR 0.05: cắt ở h - delta
    chimney_extension_mm: float         # BSR 1.0: đùn quá đích
    chimney_reach: str                  # "crown_top" (brief/§7) | "tibase_top" (§4.1 nguyên văn)
    local_tolerance_mm: float           # BSR 1.0: vùng lân cận carve
    screw_channel_enabled: bool         # BSR mặc định True
    spacing_mm: float                   # bước lưới SDF (ImplantVN); <= min_thickness / 3
    backend: str                        # "sdf" | "vtk_boolean" | "vtk_loop"
    min_thickness_shell_clip: bool      # [S] cắt vỏ M_thk trong [đáy, đỉnh] mão
    iso_method: Optional[str] = None    # None = tự động (FlyingEdges khi có VTK)
    max_voxels: int = MAX_VOXELS_DEFAULT
    max_pair_evals: int = MAX_PAIR_EVALS_DEFAULT
    sdf_backend: Optional[str] = None   # A11-08: None = tự động (vtk_band khi có VTK, ngược lại numpy); xem mesh_offset.SDF_BACKENDS
    emergence_profile: Optional[EmergenceProfileSpec] = None  # V2-72 opt-in: dụng cụ cắt vát 45° BSR CAD!0x1802582e0

    def validate(self) -> None:
        def num(name: str, v: Any) -> float:
            if isinstance(v, (bool, np.bool_, str, bytes)) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise CrownTiBaseError(f"{name}: cần số thực, nhận {v!r}")
            x = float(v)
            if not math.isfinite(x):
                raise CrownTiBaseError(f"{name}: phải hữu hạn, nhận {v!r}")
            return x

        if num("gap_mm", self.gap_mm) <= 0.0:
            raise CrownTiBaseError("gap_mm phải > 0 (khe xi măng bắt buộc, không mặc định)")
        t = num("min_thickness_mm", self.min_thickness_mm)
        if not 0.05 <= t <= 2.5:
            raise CrownTiBaseError(f"min_thickness_mm phải trong [0.05, 2.5] (miền BSR), nhận {t}")
        if not -3.0 <= num("tibase_margin_mm", self.tibase_margin_mm) <= 3.0:
            raise CrownTiBaseError("tibase_margin_mm phải trong [-3, 3] (miền BSR)")
        if num("chimney_cut_below_top_mm", self.chimney_cut_below_top_mm) <= 0.0:
            raise CrownTiBaseError("chimney_cut_below_top_mm phải > 0")
        if num("chimney_extension_mm", self.chimney_extension_mm) <= 0.0:
            raise CrownTiBaseError("chimney_extension_mm phải > 0")
        if self.chimney_reach not in CHIMNEY_REACHES:
            raise CrownTiBaseError(f"chimney_reach phải thuộc {CHIMNEY_REACHES}, nhận {self.chimney_reach!r}")
        if num("local_tolerance_mm", self.local_tolerance_mm) <= 0.0:
            raise CrownTiBaseError("local_tolerance_mm phải > 0")
        if not isinstance(self.screw_channel_enabled, (bool, np.bool_)):
            raise CrownTiBaseError("screw_channel_enabled phải là bool")
        if not isinstance(self.min_thickness_shell_clip, (bool, np.bool_)):
            raise CrownTiBaseError("min_thickness_shell_clip phải là bool")
        s = num("spacing_mm", self.spacing_mm)
        if s <= 0.0:
            raise CrownTiBaseError("spacing_mm phải > 0")
        if s > t / 3.0 + 1e-12:
            raise CrownTiBaseError(
                f"spacing_mm={s} quá thô so với min_thickness_mm={t}: cần spacing <= t/3 để kiểm được độ dày còn lại (fail closed)"
            )
        if self.backend not in BACKENDS:
            raise CrownTiBaseError(f"backend phải thuộc {BACKENDS}, nhận {self.backend!r}")
        if self.emergence_profile is not None:
            if not isinstance(self.emergence_profile, EmergenceProfileSpec):
                raise CrownTiBaseError("emergence_profile phải là EmergenceProfileSpec hoặc None")
            self.emergence_profile.validate()


@dataclass(frozen=True)
class CarveResult:
    vertices: np.ndarray
    faces: np.ndarray
    op: int
    backend: str
    disjoint: bool            # A, B rời nhau (khoảng cách > tolerance)
    kept_original: bool       # trả nguyên A (A-B rời nhau)
    n_components: int
    closed: bool
    seconds: float
    euler: int
    volume_mm3: float
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CrownTiBaseResult:
    vertices_lps: np.ndarray
    faces: np.ndarray
    backend: str
    iso_method: str
    spacing_mm: float
    n_components: int
    closed: bool
    euler: int
    volume_mm3: float
    crown_volume_mm3: float
    removed_by_channel_mm3: float
    chimney: Dict[str, float]
    ops: Tuple[Dict[str, Any], ...]
    verification: Dict[str, Any]
    warnings: Tuple[str, ...]
    timings_s: Dict[str, float]
    unresolved_l2: Tuple[str, ...] = UNRESOLVED_L2
    status: str = field(init=False, default="ESTIMATED")
    label: str = field(init=False, default="RESEARCH ONLY")
    preset_source: str = field(init=False, default=PRESET_SOURCE)
    requires_doctor_confirmation: bool = field(init=False, default=True)
    review_status: str = field(init=False, default="draft")
    frame: str = field(init=False, default="CBCT_LPS")


def load_crown_tibase_params(preset_path: Path = DEFAULT_TIBASE_PRESET, *, gap_mm: float, backend: Optional[str] = None,
                             chimney_reach: Optional[str] = None, min_thickness_mm: Optional[float] = None,
                             screw_channel_enabled: Optional[bool] = None,
                             emergence_profile: Optional[EmergenceProfileSpec] = None,
                             tibase_diameter_mm: Optional[float] = None) -> CrownTiBaseParams:
    """Nạp preset ``bsr_observed``; ``gap_mm`` (khe xi măng của ca) bắt buộc. Tham số ghi đè chỉ để UI/A-B (có ghi nhận)."""
    if emergence_profile is not None and tibase_diameter_mm is not None:
        raise CrownTiBaseError("chỉ chọn một trong emergence_profile hoặc tibase_diameter_mm")
    try:
        preset = json.loads(Path(preset_path).read_text(encoding="utf-8"))
        if preset["preset_source"] != PRESET_SOURCE or preset["requires_doctor_confirmation"] is not True:
            raise ValueError("preset_source='bsr_observed' và requires_doctor_confirmation=true là bắt buộc")
        tb_obs = preset["bsr_observations"]["crown_tibase"]
        obs = {k: v["value"] for k, v in tb_obs["parameters"].items()}
        ivn = preset["ivn_parameters"]["crown_tibase"]["parameters"]
        ep_spec = emergence_profile
        if ep_spec is None and tibase_diameter_mm is not None:
            ep_raw = tb_obs.get("emergence_profile", {}).get("parameters", {})
            ep_spec = EmergenceProfileSpec(
                tibase_diameter_mm=tibase_diameter_mm,
                bevel_height_h_mm=ep_raw.get("bevel_height_h_mm", {}).get("value", BSR_EMERGENCE_BEVEL_H_MM),
                margin_z_offset_mm=ep_raw.get("margin_z_offset_mm", {}).get("value", BSR_EMERGENCE_MARGIN_Z_MM),
                bevel_factor=ep_raw.get("bevel_factor", {}).get("value", BSR_EMERGENCE_BEVEL_FACTOR),
                outer_scale=ep_raw.get("outer_scale", {}).get("value", BSR_EMERGENCE_OUTER_SCALE),
                sides=ep_raw.get("sides", {}).get("value", BSR_EMERGENCE_SIDES),
            )
        params = CrownTiBaseParams(
            gap_mm=gap_mm,
            min_thickness_mm=obs["min_thickness_mm"] if min_thickness_mm is None else min_thickness_mm,
            tibase_margin_mm=obs["tibase_margin_mm"],
            chimney_cut_below_top_mm=obs["chimney_cut_below_top_mm"],
            chimney_extension_mm=obs["chimney_extension_mm"],
            local_tolerance_mm=obs["local_tolerance_mm"],
            screw_channel_enabled=obs["screw_channel_enabled"] if screw_channel_enabled is None else screw_channel_enabled,
            chimney_reach=ivn["chimney_reach"] if chimney_reach is None else chimney_reach,
            spacing_mm=ivn["spacing_mm"],
            backend=ivn["backend"] if backend is None else backend,
            min_thickness_shell_clip=ivn["min_thickness_shell_clip"],
            iso_method=ivn.get("iso_method"),
            emergence_profile=ep_spec,
        )
        params.validate()
    except (OSError, KeyError, TypeError, ValueError, MeshError) as exc:
        raise CrownTiBaseError(f"Tham số mão-Ti-base không nạp được từ {preset_path}: {exc}") from exc
    return params


# --------------------------------------------------------------------------------------------------
# Tiện ích mesh / khung
# --------------------------------------------------------------------------------------------------
def _closed(v: Any, f: Any, name: str) -> Tuple[np.ndarray, np.ndarray, float]:
    try:
        return validate_closed_mesh(v, f)
    except MeshError as exc:
        raise CrownTiBaseError(f"{name}: mesh phải kín, đa tạp, hướng ngoài: {exc}") from exc


def _unit(a: Any, name: str) -> np.ndarray:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    if x.shape != (3,) or not np.all(np.isfinite(x)) or np.linalg.norm(x) < 1e-9:
        raise CrownTiBaseError(f"{name}: cần vectơ 3 số hữu hạn khác 0")
    return x / np.linalg.norm(x)


def _rotation(axis: np.ndarray) -> np.ndarray:
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(helper, axis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    return np.stack([u, v, axis], axis=1)  # cột = (u, v, trục); det = +1


def count_components(faces: np.ndarray, n_vertices: int) -> int:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    f = np.asarray(faces, dtype=np.int64)
    if f.shape[0] == 0:
        return 0
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    g = coo_matrix((np.ones(e.shape[0], dtype=np.int8), (e[:, 0], e[:, 1])), shape=(n_vertices, n_vertices))
    _, lab = connected_components(g, directed=False)
    return int(np.unique(lab[np.unique(f)]).shape[0])


def _volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


def cylinder_mesh(radius: float, length: float, center: Any, direction: Any, sides: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """Trụ kín ``sides`` cạnh, bán kính ngoại tiếp ``radius``, dài ``length`` quanh ``center``, trục ``direction``; pháp tuyến ra ngoài."""
    if sides < 3:
        raise CrownTiBaseError("sides phải >= 3")
    d = _unit(direction, "direction")
    R = _rotation(d)
    ang = np.arange(sides) * (2.0 * math.pi / sides)
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)
    lo = np.concatenate([ring, np.full((sides, 1), -length / 2.0)], axis=1)
    hi = np.concatenate([ring, np.full((sides, 1), length / 2.0)], axis=1)
    verts = np.concatenate([lo, hi, [[0.0, 0.0, -length / 2.0], [0.0, 0.0, length / 2.0]]])
    faces = []
    for i in range(sides):
        j = (i + 1) % sides
        faces.append([i, j, sides + j])
        faces.append([i, sides + j, sides + i])
        faces.append([2 * sides, j, i])
        faces.append([2 * sides + 1, sides + i, sides + j])
    verts = verts @ R.T + np.asarray(center, dtype=np.float64)
    return verts, np.asarray(faces, dtype=np.int64)


def emergence_profile_rz(spec: EmergenceProfileSpec) -> np.ndarray:
    """Trả 7 đỉnh ``(r, z)`` của biên dạng dụng cụ cắt vát 45° BSR ``CAD!0x1802582e0`` (mm)."""
    if not isinstance(spec, EmergenceProfileSpec):
        raise CrownTiBaseError("spec phải là EmergenceProfileSpec")
    spec.validate()
    r0 = spec.r0_mm
    r_bev = spec.bevel_outer_radius_mm
    r_out = spec.outer_radius_mm
    z0 = float(spec.margin_z_offset_mm)
    z_bev = spec.bevel_bottom_z_mm
    z_top = spec.top_z_mm
    return np.array(
        [
            [0.0, z0],
            [r0, z0],
            [r_bev, z_bev],
            [r_out, z_bev],
            [r_out, z_top],
            [r0, z_top],
            [0.0, z_top],
        ],
        dtype=np.float64,
    )


def emergence_profile_cutter_mesh(
    spec: EmergenceProfileSpec,
    *,
    origin_lps: Any = (0.0, 0.0, 0.0),
    axis_lps: Any = (0.0, 0.0, 1.0),
    transform_lps: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lưới kín đa tạp (``Euler = 2``, ``0`` tự cắt, pháp tuyến hướng ngoài, bất biến ``SE(3)``)
    cho dụng cụ cắt thoát cổ Ti-base vát 45° BSR ``CAD!0x1802582e0`` (R-08 §4.3).

    Trong khung cục bộ ``(r, z)``, tại ``z = 0.01 mm`` bán kính đúng ``r0 = 0.5 * tibase_diameter_mm``
    và tại ``z = 0.01 - 1.5*h`` (``-0.44 mm`` với ``h = 0.3 mm``) bán kính đúng ``r0 + 1.5*h``.
    """
    profile = emergence_profile_rz(spec)
    sides = int(spec.sides)
    if transform_lps is not None:
        try:
            mat = np.asarray(transform_lps, dtype=np.float64)
            assert_rigid(mat, name="transform_lps")
        except (FrameError, TypeError, ValueError) as exc:
            raise CrownTiBaseError(f"transform_lps không phải ma trận cứng SE(3): {exc}") from exc
        rot = mat[:3, :3]
        origin = mat[:3, 3]
    else:
        origin = np.asarray(origin_lps, dtype=np.float64).reshape(-1)
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            raise CrownTiBaseError("origin_lps: cần 3 số hữu hạn")
        ax = _unit(axis_lps, "axis_lps")
        rot = np.eye(3, dtype=np.float64) if float(ax[2]) >= 1.0 - 1e-12 else _rotation(ax)

    ang = np.arange(sides, dtype=np.float64) * (2.0 * math.pi / sides)
    ca = np.cos(ang)
    sa = np.sin(ang)

    # 2 cực trục + 5 vòng bán kính > 0 (profile[1..5]) => V = 2 + 5*sides, F = 10*sides, chi = 2.
    rings = [
        np.column_stack((profile[k, 0] * ca, profile[k, 0] * sa, np.full(sides, profile[k, 1], dtype=np.float64)))
        for k in range(1, 6)
    ]
    bot_pole = np.array([[0.0, 0.0, profile[0, 1]]], dtype=np.float64)
    top_pole = np.array([[0.0, 0.0, profile[6, 1]]], dtype=np.float64)
    verts_local = np.vstack([bot_pole, *rings, top_pole])

    idx = np.arange(sides, dtype=np.int64)
    nxt = (idx + 1) % sides
    face_blocks: List[np.ndarray] = [
        # Đáy tại z = z0: pháp tuyến hướng -Z (ra ngoài)
        np.column_stack((np.zeros(sides, dtype=np.int64), 1 + nxt, 1 + idx)),
    ]
    for k in range(4):
        base0 = 1 + k * sides
        base1 = 1 + (k + 1) * sides
        a, b = base0 + idx, base0 + nxt
        c, d = base1 + nxt, base1 + idx
        face_blocks.append(np.column_stack((a, b, c)))
        face_blocks.append(np.column_stack((a, c, d)))
    top_idx = 1 + 5 * sides
    top_ring = 1 + 4 * sides
    face_blocks.append(np.column_stack((np.full(sides, top_idx, dtype=np.int64), top_ring + idx, top_ring + nxt)))
    faces = np.vstack(face_blocks).astype(np.int64, copy=False)
    verts_lps = verts_local @ rot.T + origin
    return verts_lps, faces


def _emergence_cutter_field(origin: np.ndarray, s: float, shape, spec: EmergenceProfileSpec,
                            z_seat: float, w: float) -> np.ndarray:
    """SDF float32 chính xác của dụng cụ cắt thoát cổ vát 45° BSR đặt tại ``z_seat`` (hướng cắt về phía chóp -Z).

    Trong tọa độ ``z_bsr = -(z_local - z_seat)``, mặt bờ nằm ở ``z_local = z_seat - z0`` (bán kính ``r0``)
    và đáy vát 45° nằm ở ``z_local = z_seat + (bevel - z0)`` (bán kính ``r0 + bevel``).
    """
    prof = emergence_profile_rz(spec)
    r0 = spec.r0_mm
    r_out = spec.outer_radius_mm
    z0 = float(spec.margin_z_offset_mm)
    z_bev = spec.bevel_bottom_z_mm
    z_top = spec.top_z_mm
    segs = [(prof[k], prof[k + 1]) for k in range(6)]

    xs, ys, zs = _axes(origin, s, shape)
    r2d = np.hypot(xs[:, None], ys[None, :]).astype(np.float64)
    z_bsr = -(zs - float(z_seat))
    out = np.empty(shape, dtype=np.float32)

    for k in range(len(zs)):
        zb = float(z_bsr[k])
        d2 = np.full_like(r2d, np.inf)
        for p0, p1 in segs:
            dr = float(p1[0] - p0[0])
            dz = float(p1[1] - p0[1])
            l2 = dr * dr + dz * dz
            pr = r2d - float(p0[0])
            pz = zb - float(p0[1])
            t = np.clip((pr * dr + pz * dz) / l2, 0.0, 1.0)
            er = pr - t * dr
            ez = pz - t * dz
            np.minimum(d2, er * er + ez * ez, out=d2)
        dist = np.sqrt(d2)
        if zb > z_top or zb < z_bev:
            inside = np.zeros(r2d.shape, dtype=bool)
        elif zb >= z0:
            inside = r2d <= r_out
        else:
            r_cut = r0 + (z0 - zb)
            inside = (r2d >= r_cut) & (r2d <= r_out)
        signed = np.where(inside, -dist, dist)
        out[:, :, k] = np.clip(signed, -w, w).astype(np.float32)
    return out


def _grid(lo: np.ndarray, hi: np.ndarray, s: float, max_voxels: int):
    shape_f = np.ceil((hi - lo) / s) + 1.0
    n = float(np.prod(shape_f))
    if not math.isfinite(n) or n > float(max_voxels):
        raise CrownTiBaseError(f"lưới {n:.3g} nút vượt giới hạn {int(max_voxels)}: tăng spacing_mm")
    origin = lo - np.asarray(_JITTER) * s
    return origin, tuple(int(x) for x in shape_f)


def _axes(origin: np.ndarray, s: float, shape) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(origin[i] + np.arange(shape[i], dtype=np.float64) * s for i in range(3))  # type: ignore[return-value]


# --------------------------------------------------------------------------------------------------
# Ống khói: trường khoảng cách có dấu CHÍNH XÁC tới (Ti-base cắt ở z0) ∪ (lăng trụ tiết diện z0..ztop)
# --------------------------------------------------------------------------------------------------
def _clip_below(tri: np.ndarray, z0: float):
    """Cắt tam giác theo z <= z0. Trả (tam giác giữ lại (M,3,3), đoạn tiết diện (S,2,2) trong xy)."""
    if not np.isfinite(z0) or not np.isfinite(tri).all():
        raise CrownTiBaseError("PlaneCut: nonfinite input")
    zr = tri[:, :, 2] - z0
    below = zr <= 0.0
    cnt = below.sum(axis=1)
    out = [tri[cnt == 3]]
    segs: List[np.ndarray] = []

    def cut(p, q, zp, zq):
        t = (zp / (zp - zq))[:, None]
        return p + (q - p) * t

    one = np.flatnonzero(cnt == 1)
    if one.size:
        idx = np.argmax(below[one], axis=1)
        order = (idx[:, None] + np.arange(3)[None, :]) % 3
        t3 = np.take_along_axis(tri[one], order[:, :, None], axis=1)
        z3 = np.take_along_axis(zr[one], order, axis=1)
        pab = cut(t3[:, 0], t3[:, 1], z3[:, 0], z3[:, 1])
        pac = cut(t3[:, 0], t3[:, 2], z3[:, 0], z3[:, 2])
        out.append(np.stack([t3[:, 0], pab, pac], axis=1))
        segs.append(np.stack([pab[:, :2], pac[:, :2]], axis=1))
    two = np.flatnonzero(cnt == 2)
    if two.size:
        idx = np.argmax(~below[two], axis=1)  # đỉnh nằm trên
        order = (idx[:, None] + np.arange(3)[None, :]) % 3
        t3 = np.take_along_axis(tri[two], order[:, :, None], axis=1)  # [trên, dưới1, dưới2]
        z3 = np.take_along_axis(zr[two], order, axis=1)
        p1 = cut(t3[:, 1], t3[:, 0], z3[:, 1], z3[:, 0])
        p2 = cut(t3[:, 2], t3[:, 0], z3[:, 2], z3[:, 0])
        out.append(np.stack([t3[:, 1], t3[:, 2], p2], axis=1))
        out.append(np.stack([t3[:, 1], p2, p1], axis=1))
        segs.append(np.stack([p1[:, :2], p2[:, :2]], axis=1))
    soup = np.concatenate(out) if out else np.empty((0, 3, 3))
    seg = np.concatenate(segs) if segs else np.empty((0, 2, 2))
    # At a vertex on the cutting plane a clipped polygon may have
    # collapsed to a point or line. Never pass these to the distance grid.
    normal = np.cross(soup[:, 1] - soup[:, 0], soup[:, 2] - soup[:, 0])
    soup = soup[np.any(normal != 0, axis=1)]
    seg = seg[np.any(seg[:, 0] != seg[:, 1], axis=1)]
    return soup, seg


def _section_dist_inside(segs: np.ndarray, xs: np.ndarray, ys: np.ndarray, budget: int = 3_000_000):
    """Khoảng cách 2D chính xác tới tiết diện (tập đoạn) và dấu trong/ngoài (chẵn lẻ), cho lưới xy."""
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    a, b = segs[:, 0, :], segs[:, 1, :]
    ab = b - a
    ab2 = np.einsum("ij,ij->i", ab, ab)
    inv_ab2 = np.where(ab2 > 0, 1.0 / np.where(ab2 > 0, ab2, 1.0), 0.0)
    dy = b[:, 1] - a[:, 1]
    safe_dy = np.where(dy != 0, dy, 1.0)
    m = max(1, budget // max(1, segs.shape[0]))
    d2 = np.empty(pts.shape[0])
    inside = np.empty(pts.shape[0], dtype=bool)
    for s0 in range(0, pts.shape[0], m):
        p = pts[s0:s0 + m]
        pa = p[:, None, :] - a[None, :, :]
        t = np.clip(np.einsum("ijk,jk->ij", pa, ab) * inv_ab2[None, :], 0.0, 1.0)
        diff = pa - t[:, :, None] * ab[None, :, :]
        d2[s0:s0 + m] = np.min(np.einsum("ijk,ijk->ij", diff, diff), axis=1)
        py = p[:, 1][:, None]
        cond = (a[None, :, 1] > py) != (b[None, :, 1] > py)
        xint = a[None, :, 0] + (py - a[None, :, 1]) * ab[None, :, 0] / safe_dy[None, :]
        inside[s0:s0 + m] = (np.sum(cond & (p[:, 0][:, None] < xint), axis=1) % 2) == 1
    return np.sqrt(d2).reshape(len(xs), len(ys)), inside.reshape(len(xs), len(ys))


def _chimney_field(tb_v: np.ndarray, tb_f: np.ndarray, z0: float, ztop: float, origin: np.ndarray, s: float, shape,
                   w: float, max_pair_evals: int, sdf_backend: Optional[str] = None,
                   used: Optional[list] = None) -> np.ndarray:
    """phi float32 của ống khói (âm = trong), chính xác trong dải ``w`` quanh mặt (xa hơn: giữ ±w)."""
    tri = tb_v[tb_f]
    soup, segs = _clip_below(tri, z0)
    if segs.shape[0] == 0 or soup.shape[0] == 0:
        raise CrownTiBaseError("PlaneCut: mặt phẳng cắt h - 0.05 không cắt Ti-base (tiết diện rỗng): kiểm tra Ti-base/trục")
    xs, ys, zs = _axes(origin, s, shape)
    d2d, in2d = _section_dist_inside(segs, xs, ys)
    sd = signed_distance_grid(tb_v, tb_f, origin=origin, shape=shape, spacing_mm=s, band_mm=w, max_voxels=int(np.prod(shape)) + 1,
                              max_pair_evals=max_pair_evals, backend=sdf_backend)
    z = zs[None, None, :]
    inside_lower = (sd.phi < 0.0) & (z <= z0)
    sd_backend = sd.backend
    del sd
    dist, _, soup_backend = unsigned_distance_grid(soup.reshape(-1, 3), np.arange(soup.shape[0] * 3, dtype=np.int64).reshape(-1, 3),
                                                   origin=origin, shape=shape, spacing_mm=s, band_mm=w, backend=sdf_backend, max_pair_evals=max_pair_evals)
    if used is not None:
        used.extend([sd_backend, soup_backend])
    dist = dist.astype(np.float32)
    dz = np.maximum(np.maximum(z0 - z, z - ztop), 0.0)
    dwall = np.sqrt(d2d[:, :, None] ** 2 + dz ** 2).astype(np.float32)
    np.minimum(dist, dwall, out=dist)
    dtop = np.where(in2d[:, :, None], np.abs(z - ztop), np.inf).astype(np.float32)
    np.minimum(dist, dtop, out=dist)
    np.minimum(dist, np.float32(w), out=dist)
    inside = inside_lower | (in2d[:, :, None] & (z > z0) & (z <= ztop))
    return np.where(inside, -dist, dist).astype(np.float32)


def _cylinder_field(origin, s, shape, radius: float, length: float, center: np.ndarray, d: np.ndarray, w: float) -> np.ndarray:
    xs, ys, zs = _axes(origin, s, shape)
    qx = (xs - center[0])[:, None, None]
    qy = (ys - center[1])[None, :, None]
    qz = (zs - center[2])[None, None, :]
    ax = qx * d[0] + qy * d[1] + qz * d[2]
    rx, ry, rz = qx - ax * d[0], qy - ax * d[1], qz - ax * d[2]
    rad = np.sqrt(rx * rx + ry * ry + rz * rz)
    dx = np.abs(ax) - length / 2.0
    dr = rad - radius
    out = np.hypot(np.maximum(dx, 0.0), np.maximum(dr, 0.0)) + np.minimum(np.maximum(dx, dr), 0.0)
    return np.clip(out, -w, w).astype(np.float32)


def _near(phi_a: np.ndarray, phi_b: np.ndarray, tol: float) -> bool:
    """Có điểm trong A mà cách B <= tol (tức A có phần lân cận B trong dung sai carve BSR)."""
    return bool(np.any((phi_a <= 0.0) & (phi_b <= tol)))


# --------------------------------------------------------------------------------------------------
# VTK backend (boolean trên mesh)
# --------------------------------------------------------------------------------------------------
def _vtk_mods():
    try:
        from vtkmodules.util import numpy_support
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkTriangleFilter
        from vtkmodules.vtkFiltersGeneral import vtkBooleanOperationPolyDataFilter, vtkLoopBooleanPolyDataFilter
    except Exception as exc:  # noqa: BLE001
        raise CrownTiBaseError(f"backend vtk_* cần vtk (runtime Slicer); import lỗi: {exc}") from exc
    return numpy_support, vtkPoints, vtkCellArray, vtkPolyData, vtkCleanPolyData, vtkTriangleFilter, \
        vtkBooleanOperationPolyDataFilter, vtkLoopBooleanPolyDataFilter


def _to_pd(v: np.ndarray, f: np.ndarray):
    ns, vtkPoints, vtkCellArray, vtkPolyData, *_ = _vtk_mods()
    pts = vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(v, dtype=np.float64), deep=True))
    cells = np.hstack([np.full((f.shape[0], 1), 3, dtype=np.int64), f.astype(np.int64)]).ravel()
    ca = vtkCellArray()
    ca.SetCells(f.shape[0], ns.numpy_to_vtkIdTypeArray(np.ascontiguousarray(cells), deep=True))
    pd = vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(ca)
    return pd


def _from_pd(pd) -> Tuple[np.ndarray, np.ndarray]:
    ns, _p, _c, _pd, vtkClean, vtkTri, *_ = _vtk_mods()
    tri = vtkTri()
    tri.SetInputData(pd)
    tri.Update()
    cl = vtkClean()
    cl.SetInputData(tri.GetOutput())
    cl.ConvertPolysToLinesOff()
    cl.Update()
    out = cl.GetOutput()
    if out.GetNumberOfPoints() == 0 or out.GetNumberOfPolys() == 0:
        raise CrownTiBaseError("boolean VTK trả mesh rỗng")
    v = ns.vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    f = ns.vtk_to_numpy(out.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    return v, f


def _vtk_boolean(av, af, bv, bf, op: int, kind: str) -> Tuple[np.ndarray, np.ndarray]:
    # Use a stable input order for commutative filters, never for subtraction.
    if op in (CARVE_UNION, CARVE_INTERSECTION) and (av.tobytes(), af.tobytes()) > (bv.tobytes(), bf.tobytes()):
        av, af, bv, bf = bv, bf, av, af
    mods = _vtk_mods()
    Bool, Loop = mods[-2], mods[-1]
    if op not in (CARVE_UNION, CARVE_INTERSECTION, CARVE_DIFFERENCE):
        raise CrownTiBaseError(f"op {op} chưa hỗ trợ ở backend vtk_*")
    if kind == "vtk_loop":
        # Loop can silently drop a cavity or a disconnected shell while
        # still returning a closed, positive-volume mesh. Bypass the filter
        # only when shell containment can determine the exact result.
        if count_components(af, len(av)) > 1 or count_components(bf, len(bv)) > 1:
            return _nested_result(av, af, bv, bf, op, backend=kind)
        flt = Loop()
        {CARVE_UNION: flt.SetOperationToUnion, CARVE_INTERSECTION: flt.SetOperationToIntersection,
         CARVE_DIFFERENCE: flt.SetOperationToDifference}[op]()
    else:
        flt = Bool()
        {CARVE_UNION: flt.SetOperationToUnion, CARVE_INTERSECTION: flt.SetOperationToIntersection,
         CARVE_DIFFERENCE: flt.SetOperationToDifference}[op]()
    flt.SetInputData(0, _to_pd(av, af))
    flt.SetInputData(1, _to_pd(bv, bf))
    flt.Update()
    if flt.GetOutput().GetNumberOfPolys() == 0:
        # Bộ lọc không có giao tuyến (lồng nhau hoặc rời nhau): xử lý theo tô-pô, báo ở ``_NESTED_NOTES``.
        return _nested_result(av, af, bv, bf, op)
    v, f = _from_pd(flt.GetOutput())
    closed, _ = _closed_manifold_stats(f, v.shape[0])
    if not closed:
        raise CrownTiBaseError(f"{kind}: kết quả boolean không kín/không đa tạp (từ chối, fail closed)")
    if _volume(v, f) <= 0.0:
        raise CrownTiBaseError(f"{kind}: kết quả boolean có thể tích <= 0")
    return v, f


def _nested_result(av, af, bv, bf, op: int, *, backend=None) -> Tuple[np.ndarray, np.ndarray]:
    """Only use shell containment after certifying no surface intersection."""
    a, b = _MeshQueryAccel(av, af), _MeshQueryAccel(bv, bf)
    if _surface_crossing(a, b, include_touch=True):
        if backend == "vtk_loop":
            raise CrownTiBaseError("vtk_loop: không hỗ trợ toán hạng nhiều vỏ có giao tuyến")
        raise CrownTiBaseError("MeshCut: cannot classify empty filter output as nested")
    return _combine_shells(a, b, _faces_inside(a, b), _faces_inside(b, a), op)


def _combine_shells(a, b, inside_b, inside_a, op):
    """Keep whole boundary components according to the opposite solid's winding."""
    if op == CARVE_UNION:
        keep_a, keep_b = ~inside_b, ~inside_a
    elif op == CARVE_INTERSECTION:
        keep_a, keep_b = inside_b, inside_a
    elif op == CARVE_DIFFERENCE:
        keep_a, keep_b = ~inside_b, inside_a
    elif op == CARVE_REVERSE_DIFFERENCE:
        return _combine_shells(b, a, inside_a, inside_b, CARVE_DIFFERENCE)
    else:
        raise CrownTiBaseError("Boolean: unsupported operation")
    if not keep_a.any() and not keep_b.any():
        raise CrownTiBaseError("Boolean: empty result (rỗng)")
    # Each retained boundary of the subtrahend bounds a void. Reversing
    # it also restores outward normals on any island inside a cavity.
    bf = b.faces[keep_b]
    if op == CARVE_DIFFERENCE:
        bf = bf[:, ::-1]
    faces = np.vstack((a.faces[keep_a], bf + len(a.vertices)))
    used = np.unique(faces)
    return np.vstack((a.vertices, b.vertices))[used], np.searchsorted(used, faces)


def _vtk_near(av, af, bv, bf, tol: float) -> bool:
    a, b = _MeshQueryAccel(av, af), _MeshQueryAccel(bv, bf)
    return (_surface_distance_mm(a, b) <= tol or _contains_shell(a, b) or _contains_shell(b, a))


# --------------------------------------------------------------------------------------------------
# Carve nguyên thủy (cho A/B và test BSR §4.2)
# --------------------------------------------------------------------------------------------------
def carve_meshes(a_vertices: Any, a_faces: Any, b_vertices: Any, b_faces: Any, *, op: int, tolerance_mm: float,
                 spacing_mm: float, backend: str = "sdf", iso_method: Optional[str] = None,
                 max_voxels: int = MAX_VOXELS_DEFAULT) -> CarveResult:
    """Carve BSR (§4.2) giữa hai mesh kín. op 0 Union, 1 Intersection, 2 A-B, 3 B-A.

    A, B rời nhau (khoảng cách > ``tolerance_mm``): op 0 -> ghép hai thành phần (``disjoint=True``); op 2 -> trả NGUYÊN A.
    """
    t0 = time.perf_counter()
    if backend not in BACKENDS:
        raise CrownTiBaseError(f"backend phải thuộc {BACKENDS}")
    if op not in (0, 1, 2, 3):
        raise CrownTiBaseError(f"op {op}: chưa hỗ trợ (chỉ 0 Union, 1 Intersection, 2 A-B, 3 B-A)")
    if not (isinstance(tolerance_mm, (int, float)) and math.isfinite(tolerance_mm) and tolerance_mm > 0):
        raise CrownTiBaseError("tolerance_mm phải > 0")
    if not (isinstance(spacing_mm, (int, float)) and math.isfinite(spacing_mm) and spacing_mm > 0):
        raise CrownTiBaseError("spacing_mm phải > 0")
    av, af, _ = _closed(a_vertices, a_faces, "A")
    bv, bf, _ = _closed(b_vertices, b_faces, "B")
    if op in (CARVE_UNION, CARVE_INTERSECTION) and (av.tobytes(), af.tobytes()) > (bv.tobytes(), bf.tobytes()):
        av, af, bv, bf = bv, bf, av, af
    s = float(spacing_mm)
    w = float(tolerance_mm) + 3.0 * s
    lo_gap = np.maximum(bv.min(0) - av.max(0), av.min(0) - bv.max(0))
    bbox_far = float(np.max(lo_gap)) > tolerance_mm
    notes: List[str] = []

    def finish(v, f, disjoint, kept):
        report = mesh_topology_report(v, f)
        if (not report.is_closed_manifold or report.n_zero_area_faces or report.n_duplicate_vertices
                or not np.isfinite(report.signed_volume) or report.signed_volume <= 0):
            raise CrownTiBaseError("Boolean output: invalid manifold or volume")
        return CarveResult(v, f, op, backend, disjoint, kept, report.n_components, True,
                           time.perf_counter() - t0, report.euler_characteristic, report.signed_volume, tuple(notes))

    def disjoint_result():
        notes.append("A, B rời nhau (> tolerance)")
        if op == CARVE_UNION:
            notes.append("Union rời nhau: ghép hai thành phần (không hòa trộn)")
            return finish(np.concatenate([av, bv]), np.concatenate([af, bf + av.shape[0]]), True, False)
        if op == CARVE_DIFFERENCE:
            return finish(av.copy(), af.copy(), True, True)
        if op == CARVE_REVERSE_DIFFERENCE:
            return finish(bv.copy(), bf.copy(), True, False)
        raise CrownTiBaseError("Boolean: giao của hai mesh rời nhau là rỗng")

    if bbox_far:
        return disjoint_result()
    if np.array_equal(av, bv) and np.array_equal(af, bf):
        if op in (CARVE_DIFFERENCE, CARVE_REVERSE_DIFFERENCE):
            raise CrownTiBaseError("Boolean: identical operands give empty difference")
        return finish(av.copy(), af.copy(), False, True)
    a, b = _MeshQueryAccel(av, af), _MeshQueryAccel(bv, bf)
    try:
        if not _surface_crossing(a, b, include_touch=True):
            inside_b, inside_a = _faces_inside(a, b), _faces_inside(b, a)
            if not (inside_b.any() or inside_a.any()) and _surface_distance_mm(a, b) > tolerance_mm:
                return disjoint_result()
            notes.append("MeshCut: separate boundaries, exact shell classification")
            v, f = _combine_shells(a, b, inside_b, inside_a, op)
            return finish(v, f, False, False)
        elif not _overlaps(a, b, ()):
            if op in (CARVE_UNION, CARVE_INTERSECTION):
                raise CrownTiBaseError("MeshCut: tangential or coplanar contact without shared interior")
            if op == CARVE_DIFFERENCE:
                return finish(av.copy(), af.copy(), False, True)
            return finish(bv.copy(), bf.copy(), False, False)
    except CrownError as exc:
        raise CrownTiBaseError(f"MeshCut: {exc}") from exc

    if backend != "sdf":
        if op == CARVE_REVERSE_DIFFERENCE:
            v, f = _vtk_boolean(bv, bf, av, af, CARVE_DIFFERENCE, backend)
        else:
            v, f = _vtk_boolean(av, af, bv, bf, op, backend)
        return finish(v, f, False, False)

    lo = np.minimum(av.min(0), bv.min(0)) - (w + 2.0 * s)
    hi = np.maximum(av.max(0), bv.max(0)) + (w + 2.0 * s)
    origin, shape = _grid(lo, hi, s, max_voxels)
    pa = signed_distance_grid(av, af, origin=origin, shape=shape, spacing_mm=s, band_mm=w, max_voxels=max_voxels).phi
    pb = signed_distance_grid(bv, bf, origin=origin, shape=shape, spacing_mm=s, band_mm=w, max_voxels=max_voxels).phi
    phi = {CARVE_UNION: np.minimum(pa, pb), CARVE_INTERSECTION: np.maximum(pa, pb),
           CARVE_DIFFERENCE: np.maximum(pa, -pb), CARVE_REVERSE_DIFFERENCE: np.maximum(pb, -pa)}[op]
    try:
        iso = iso_surface(phi, s, origin, method=iso_method, empty_msg="kết quả carve rỗng")
    except MeshOffsetError as exc:
        raise CrownTiBaseError(f"carve SDF thất bại: {exc}") from exc
    notes.append(f"iso={iso.method}")
    return finish(iso.vertices, iso.faces, False, False)


# --------------------------------------------------------------------------------------------------
# Pipeline Crown on Ti-base
# --------------------------------------------------------------------------------------------------
def _interp(field_: np.ndarray, pts: np.ndarray, origin: np.ndarray, s: float) -> np.ndarray:
    from scipy.ndimage import map_coordinates

    idx = ((pts - origin) / s).T
    return map_coordinates(field_, idx, order=1, mode="nearest")


def build_crown_on_tibase(crown_vertices: Any, crown_faces: Any, tibase_vertices: Any, tibase_faces: Any, *,
                          axis_lps: Any, axis_origin_lps: Any, params: CrownTiBaseParams,
                          screw_channel: Optional[ScrewChannelSpec] = None) -> CrownTiBaseResult:
    """Mão trên Ti-base + kênh vít (nháp nghiên cứu). Mọi mesh kín, hướng ngoài, cùng hệ (CBCT_LPS, mm)."""
    if not isinstance(params, CrownTiBaseParams):
        raise CrownTiBaseError("CrownTiBaseParams là bắt buộc")
    params.validate()
    timings: Dict[str, float] = {}
    t_all = time.perf_counter()
    cv, cf, crown_vol = _closed(crown_vertices, crown_faces, "mão")
    tv, tf, _ = _closed(tibase_vertices, tibase_faces, "Ti-base")
    axis = _unit(axis_lps, "axis_lps")
    o = np.asarray(axis_origin_lps, dtype=np.float64).reshape(-1)
    if o.shape != (3,) or not np.all(np.isfinite(o)):
        raise CrownTiBaseError("axis_origin_lps: cần 3 số hữu hạn")
    R = _rotation(axis)

    def loc(p):
        return (np.asarray(p, dtype=np.float64) - o) @ R

    def wld(q):
        return np.asarray(q, dtype=np.float64) @ R.T + o

    cv_l, tv_l = loc(cv), loc(tv)

    ch_spec: Optional[Tuple[float, float, np.ndarray, np.ndarray]] = None
    if params.screw_channel_enabled:
        if screw_channel is None:
            raise CrownTiBaseError("kênh vít đang bật (mặc định BSR) nhưng thiếu ScrewChannelSpec (đường kính, dài, tâm, trục)")
        D, L = float(screw_channel.diameter_mm), float(screw_channel.length_mm)
        if not (math.isfinite(D) and D > 0 and math.isfinite(L) and L > 0):
            raise CrownTiBaseError("kênh vít: diameter_mm, length_mm phải > 0")
        if int(screw_channel.sides) < 3:
            raise CrownTiBaseError("kênh vít: sides >= 3")
        cd = loc(np.asarray(screw_channel.center_lps, dtype=np.float64))
        dd = _unit(screw_channel.direction_lps, "screw_channel.direction_lps")
        dd_l = dd @ R
        ch_spec = (D / 2.0, L, cd, dd_l / np.linalg.norm(dd_l))

    s = float(params.spacing_mm)
    t_min = float(params.min_thickness_mm)
    gap = float(params.gap_mm)
    tol = float(params.local_tolerance_mm)
    h = float(tv_l[:, 2].max())
    z0 = h - float(params.chimney_cut_below_top_mm)
    if float(np.min(np.abs(tv_l[:, 2] - z0))) < 1e-9:
        z0 += _Z_NUDGE  # tránh đỉnh nằm đúng mặt phẳng cắt
    if z0 <= float(tv_l[:, 2].min()):
        raise CrownTiBaseError("mặt phẳng cắt nằm dưới đáy Ti-base")
    crown_top, crown_bot = float(cv_l[:, 2].max()), float(cv_l[:, 2].min())
    reach_z = max(crown_top, h) if params.chimney_reach == "crown_top" else h
    ztop = reach_z + float(params.chimney_extension_mm)
    chimney_info = {"tibase_top_z": h, "cut_z": z0, "chimney_top_z": ztop, "crown_top_z": crown_top, "crown_bottom_z": crown_bot,
                    "reach": params.chimney_reach}
    w = max(gap + t_min + 3.0 * s, tol + 2.0 * s)
    margin = w + 2.0 * s
    warnings: List[str] = []
    ops: List[Dict[str, Any]] = []

    # ---- lưới ----
    if params.backend == "sdf":
        lo = np.minimum(cv_l.min(0), tv_l.min(0)) - margin
        hi = np.maximum(cv_l.max(0), tv_l.max(0)) - 0.0 + margin
        hi[2] = max(hi[2], ztop + margin)
        if ch_spec is not None:
            ext = ch_spec[0] + ch_spec[1] / 2.0
            lo = np.minimum(lo, ch_spec[2] - ext - s)
            hi = np.maximum(hi, ch_spec[2] + ext + s)
    else:
        lo = np.array([tv_l[:, 0].min() - margin, tv_l[:, 1].min() - margin, min(tv_l[:, 2].min(), crown_bot) - margin])
        hi = np.array([tv_l[:, 0].max() + margin, tv_l[:, 1].max() + margin, ztop + margin])
    origin, shape = _grid(lo, hi, s, params.max_voxels)

    t = time.perf_counter()
    try:
        sdf_used: list = []
        phi_ch = _chimney_field(tv_l, tf, z0, ztop, origin, s, shape, w, params.max_pair_evals, params.sdf_backend, sdf_used)
    except MeshOffsetError as exc:
        raise CrownTiBaseError(f"ống khói: {exc}") from exc
    timings["chimney_field"] = time.perf_counter() - t

    xs, ys, zs = _axes(origin, s, shape)
    phi_gap = phi_ch - np.float32(gap)
    phi_thk = np.float32(1.0) * (phi_ch - np.float32(gap + t_min))
    tb_bot = float(tv_l[:, 2].min())
    if params.emergence_profile is not None:
        t = time.perf_counter()
        phi_em = _emergence_cutter_field(origin, s, shape, params.emergence_profile, tb_bot, w)
        np.maximum(phi_thk, -phi_em, out=phi_thk)  # BSR "Merge crown": M_thk <- M_thk A - B cutter
        del phi_em
        timings["emergence_profile"] = time.perf_counter() - t
        ops.append({
            "step": "merge_crown_emergence_profile",
            "op": CARVE_DIFFERENCE,
            "r0_mm": params.emergence_profile.r0_mm,
            "bevel_outer_radius_mm": params.emergence_profile.bevel_outer_radius_mm,
            "bevel_bottom_z_mm": params.emergence_profile.bevel_bottom_z_mm,
            "z_seat_local_mm": tb_bot,
        })
    if params.min_thickness_shell_clip:
        zc = zs[None, None, :]
        np.maximum(phi_thk, (zc - crown_top).astype(np.float32), out=phi_thk)
        np.maximum(phi_thk, (crown_bot - zc).astype(np.float32), out=phi_thk)
    del phi_ch

    verification: Dict[str, Any] = {}
    if params.emergence_profile is not None:
        ep = params.emergence_profile
        verification["emergence_profile"] = {
            "source": "CAD!0x1802582e0 (R-08 §4.3)",
            "tibase_diameter_mm": float(ep.tibase_diameter_mm),
            "r0_mm": ep.r0_mm,
            "bevel_height_h_mm": float(ep.bevel_height_h_mm),
            "bevel_mm": ep.bevel_mm,
            "margin_z_offset_mm": float(ep.margin_z_offset_mm),
            "bevel_bottom_z_mm": ep.bevel_bottom_z_mm,
            "bevel_outer_radius_mm": ep.bevel_outer_radius_mm,
            "z_seat_local_mm": tb_bot,
        }
    crown_vol_out = crown_vol
    removed_channel = 0.0

    if params.backend == "sdf":
        t = time.perf_counter()
        try:
            sdg_crown = signed_distance_grid(cv_l, cf, origin=origin, shape=shape, spacing_mm=s, band_mm=3.0 * s,
                                             max_voxels=params.max_voxels, max_pair_evals=params.max_pair_evals,
                                             backend=params.sdf_backend)
            phi_crown = sdg_crown.phi
            sdf_used.append(sdg_crown.backend)
        except MeshOffsetError as exc:
            raise CrownTiBaseError(f"SDF mão: {exc}") from exc
        timings["crown_sdf"] = time.perf_counter() - t
        t = time.perf_counter()
        near_thk = _near(phi_crown, phi_thk, tol) or _near(phi_thk, phi_crown, tol)
        c1 = np.minimum(phi_crown, phi_thk)  # 4. mão ∪ M_thk (op 0)
        ops.append({"step": "apply_minimal_thickness", "op": CARVE_UNION, "disjoint": not near_thk})
        if not near_thk:
            warnings.append("union_disjoint_two_components: vỏ min thickness rời mão (hai thành phần, không hòa trộn)")
        del phi_crown, phi_thk
        near_gap = _near(c1, phi_gap, tol)
        ops.append({"step": "subtract_titanium_base", "op": CARVE_DIFFERENCE, "disjoint": not near_gap})
        if not near_gap:
            raise CrownTiBaseError("lòng Ti-base (M_gap) rời mão (> tolerance): Ti-base nằm ngoài mão; không carve (fail closed)")
        c2 = np.maximum(c1, -phi_gap)  # 5. mão − M_gap (op 2)
        void = phi_gap
        if ch_spec is not None:
            phi_cyl = _cylinder_field(origin, s, shape, ch_spec[0], ch_spec[1], ch_spec[2], ch_spec[3], w)
            near_ch = _near(c2, phi_cyl, tol)
            ops.append({"step": "screw_channel", "op": CARVE_DIFFERENCE, "disjoint": not near_ch})
            if near_ch:
                c3 = np.maximum(c2, -phi_cyl)  # 6. mão − kênh (op 2)
                void = np.minimum(phi_gap, phi_cyl)
            else:
                c3 = c2
                warnings.append("screw_channel_disjoint_keep_A: kênh vít rời mão, giữ nguyên mão (BSR A-B rời nhau)")
            del phi_cyl
        else:
            c3 = c2
            ops.append({"step": "screw_channel", "op": CARVE_DIFFERENCE, "disabled": True})
        timings["field_csg"] = time.perf_counter() - t
        t = time.perf_counter()
        phi_out = c3.copy()
        try:
            iso = iso_surface(phi_out, s, origin, method=params.iso_method,
                              empty_msg="mão sau CSG rỗng (lòng/kênh nuốt hết mão)")
        except MeshOffsetError as exc:
            raise CrownTiBaseError(f"trích iso mão thất bại (fail closed): {exc}") from exc
        timings["iso_extract"] = time.perf_counter() - t
        verts_l, faces, iso_name = iso.vertices, iso.faces, iso.method
        # độ dày còn lại: khoảng cách tới mặt ngoài (c1, đã gồm vỏ min thickness) tại đỉnh nằm trên mặt lòng/kênh
        t = time.perf_counter()
        pv = _interp(void, verts_l, origin, s)
        on_void = np.abs(pv) < 0.75 * s
        dist_out = -_interp(c1, verts_l, origin, s)
        excl = 1.5 * s
        cand = np.flatnonzero(on_void & (dist_out >= excl))
        n_open = int(np.count_nonzero(on_void & (dist_out < excl)))
        min_wall = _ray_wall(c1, void, verts_l[cand], origin, s, cap=2.0 * t_min + 3.0 * s) if cand.size else None
        wall_tol = _SQRT3_2 * s
        verification.update({
            "min_wall_mm": min_wall, "min_wall_required_mm": t_min, "wall_tolerance_mm": wall_tol,
            "wall_vertices_measured": int(cand.size), "opening_rim_vertices_excluded": n_open,
            "opening_rim_exclusion_mm": excl,
            "wall_method": "tia theo pháp tuyến lòng/kênh (hướng vào vật liệu) tới mặt ngoài của (mão ∪ vỏ); đỉnh sát mép mở (< 1.5 s) loại",
        })
        if min_wall is not None and min_wall < t_min - wall_tol:
            warnings.append(f"wall_below_min_thickness: thành còn lại {min_wall:.3f} mm < {t_min} mm - {wall_tol:.3f}; cần bác sĩ duyệt")
        if min_wall is None:
            warnings.append("wall_unmeasured: không có đỉnh nào đo được độ dày thành")
        timings["wall_check"] = time.perf_counter() - t
        # thể tích kênh bị cắt (so với trước kênh): đo bằng đếm nút trong (xấp xỉ) -> lấy từ mesh trung gian không có; dùng đếm nút
        if ch_spec is not None and near_ch:
            removed_channel = float(np.count_nonzero((c2 < 0.0) & (c3 >= 0.0))) * s ** 3
    else:
        t = time.perf_counter()
        try:
            iso_gap = iso_surface(phi_gap.copy(), s, origin, method=params.iso_method, empty_msg="M_gap rỗng")
            iso_thk = iso_surface(phi_thk.copy(), s, origin, method=params.iso_method, empty_msg="M_thk rỗng")
        except MeshOffsetError as exc:
            raise CrownTiBaseError(f"M_gap/M_thk: {exc}") from exc
        timings["offset_meshes"] = time.perf_counter() - t
        iso_name = iso_gap.method
        kind = params.backend
        t = time.perf_counter()
        near_thk = (not _bbox_far(cv_l, iso_thk.vertices, tol)) and _vtk_near(cv_l, cf, iso_thk.vertices, iso_thk.faces, tol)
        ops.append({"step": "apply_minimal_thickness", "op": CARVE_UNION, "disjoint": not near_thk})
        if not near_thk:
            warnings.append("union_disjoint_two_components: vỏ min thickness rời mão (hai thành phần, không hòa trộn)")
            v1, f1 = np.concatenate([cv_l, iso_thk.vertices]), np.concatenate([cf, iso_thk.faces + cv_l.shape[0]])
        else:
            v1, f1 = _vtk_boolean(cv_l, cf, iso_thk.vertices, iso_thk.faces, CARVE_UNION, kind)
        near_gap = (not _bbox_far(v1, iso_gap.vertices, tol)) and _vtk_near(v1, f1, iso_gap.vertices, iso_gap.faces, tol)
        ops.append({"step": "subtract_titanium_base", "op": CARVE_DIFFERENCE, "disjoint": not near_gap})
        if not near_gap:
            raise CrownTiBaseError("lòng Ti-base (M_gap) rời mão (> tolerance): Ti-base nằm ngoài mão; không carve (fail closed)")
        v2, f2 = _vtk_boolean(v1, f1, iso_gap.vertices, iso_gap.faces, CARVE_DIFFERENCE, kind)
        v3, f3 = v2, f2
        if ch_spec is not None:
            cyl_v, cyl_f = cylinder_mesh(ch_spec[0], ch_spec[1], ch_spec[2], ch_spec[3], int(screw_channel.sides))  # type: ignore[union-attr]
            near_ch = (not _bbox_far(v2, cyl_v, tol)) and _vtk_near(v2, f2, cyl_v, cyl_f, tol)
            ops.append({"step": "screw_channel", "op": CARVE_DIFFERENCE, "disjoint": not near_ch})
            if near_ch:
                v3, f3 = _vtk_boolean(v2, f2, cyl_v, cyl_f, CARVE_DIFFERENCE, kind)
                removed_channel = max(0.0, _volume(v2, f2) - _volume(v3, f3))
            else:
                warnings.append("screw_channel_disjoint_keep_A: kênh vít rời mão, giữ nguyên mão (BSR A-B rời nhau)")
        else:
            ops.append({"step": "screw_channel", "op": CARVE_DIFFERENCE, "disabled": True})
        timings["vtk_csg"] = time.perf_counter() - t
        verts_l, faces = v3, f3
        verification.update({"min_wall_mm": None, "wall_method": "chưa đo ở backend vtk_* (chỉ backend sdf có trường)"})
        warnings.append("wall_unmeasured: backend vtk_* chưa đo độ dày thành")

    closed, euler = _closed_manifold_stats(faces, verts_l.shape[0])
    if not closed:
        raise CrownTiBaseError("mão kết quả không kín/không đa tạp: từ chối (fail closed)")
    vol = _volume(verts_l, faces)
    if vol <= 0.0:
        raise CrownTiBaseError("mão kết quả có thể tích <= 0: từ chối")
    ncomp = count_components(faces, verts_l.shape[0])
    if ncomp > 1:
        warnings.append(f"n_components={ncomp}: kết quả nhiều thành phần (cần bác sĩ duyệt)")
    verification.update({"closed": closed, "euler": euler, "n_components": ncomp})
    if params.backend == "sdf":
        verification["sdf_backend"] = ",".join(sorted(set(sdf_used)))  # provenance (A11-08)
    timings["total"] = time.perf_counter() - t_all
    return CrownTiBaseResult(
        vertices_lps=wld(verts_l), faces=np.asarray(faces, dtype=np.int64), backend=params.backend, iso_method=iso_name,
        spacing_mm=s, n_components=ncomp, closed=closed, euler=euler, volume_mm3=vol, crown_volume_mm3=crown_vol_out,
        removed_by_channel_mm3=removed_channel, chimney=chimney_info, ops=tuple(ops), verification=verification,
        warnings=tuple(warnings), timings_s=timings,
    )


def _ray_wall(outer: np.ndarray, void: np.ndarray, pts: np.ndarray, origin: np.ndarray, s: float, cap: float) -> float:
    """Độ dày tối thiểu: từ mỗi điểm trên mặt lòng/kênh, tia theo gradient ``void`` (hướng vào vật liệu) tới khi ``outer`` đổi dấu."""
    h = 0.5 * s
    g = np.stack([_interp(void, pts + h * e, origin, s) - _interp(void, pts - h * e, origin, s) for e in np.eye(3)], axis=1)
    nrm = np.linalg.norm(g, axis=1)
    ok = nrm > 1e-9
    pts, g, nrm = pts[ok], g[ok], nrm[ok]
    if pts.shape[0] == 0:
        return float(cap)
    d = g / nrm[:, None]
    step = 0.5 * s
    best = np.full(pts.shape[0], float(cap))
    prev = _interp(outer, pts, origin, s)
    for k in range(1, int(math.ceil(cap / step)) + 1):
        cur = _interp(outer, pts + d * (k * step), origin, s)
        cross = (prev < 0.0) & (cur >= 0.0) & (best >= cap)
        if np.any(cross):
            frac = -prev[cross] / (cur[cross] - prev[cross])
            best[cross] = (k - 1 + frac) * step
        prev = cur
    return float(best.min())


def _bbox_far(av: np.ndarray, bv: np.ndarray, tol: float) -> bool:
    gap = np.maximum(bv.min(0) - av.max(0), av.min(0) - bv.max(0))
    return bool(np.max(gap) > tol)

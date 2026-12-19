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

from collections import deque as _deque
from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

import numpy as np

from ivn.bone_quality import reject_quantitative_density
from ivn.phi_f06_guard import (
    DICOM_FORBIDDEN_IDENTIFIER_TAGS as _GUARD_DICOM_TAGS,
    PhiF06GuardError as _PhiF06GuardError,
    _CONFUSABLE_MAP as _GUARD_CONFUSABLE_MAP,
    _FORBIDDEN_UNICODE_CATS as _GUARD_FORBIDDEN_CATS,
    _has_non_latin_script_letter as _guard_has_non_latin_letter,
    validate_clean_identifier as _guard_validate_clean_identifier,
)
from ivn.frames import FrameError, assert_rigid
from ivn.mesh_offset import (
    MAX_PAIR_EVALS_DEFAULT,
    MAX_VOXELS_DEFAULT,
    MeshOffsetError,
    _closed_manifold_stats,
    _expanded_ranges,
    _inside_by_winding,
    iso_surface,
    resolve_sdf_backend,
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
    "DraftTiBasePrism",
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
    "TiBaseSeatingQC",
    "verify_tibase_axial_seating_and_chimney_clearance",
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

# S3-PERF-2 (R2-1..R2-6): pure-performance SDF fast-path constants (performance-only choice between
# already-accepted exact A11-08 SDF backends; zero clinical/safety threshold relaxation).
_TIBASE_VTK_BAND_MAX_EDGE_MM = 0.5
_TIBASE_VTK_BAND_BLOCK = 8
_CROWN_NUMPY_MAX_FACES = 1024
_CROWN_NUMPY_MAX_EDGE_MM = 4.0
_CROWN_NUMPY_MAX_PAIR_EVALS = 8_000_000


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

    def validate(self) -> Tuple[float, float, np.ndarray, np.ndarray, int]:
        """Kiểm tra chặt đầu vào kênh vít (từ chối bool/NaN/Inf/10**400/hình dạng sai; chuẩn hóa tỷ lệ cho 1e200)."""
        d = _strict_real_tb(self.diameter_mm, "screw_channel.diameter_mm", positive=True, max_abs=1e6)
        length = _strict_real_tb(self.length_mm, "screw_channel.length_mm", positive=True, max_abs=1e6)
        sides = _strict_int_tb(self.sides, "screw_channel.sides", min_val=3, max_val=10000)
        center = _strict_vec3_tb(self.center_lps, "screw_channel.center_lps", max_abs=1e100)
        direction = _unit(self.direction_lps, "screw_channel.direction_lps")
        return d, length, center, direction, sides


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
        d = _strict_real_tb(self.tibase_diameter_mm, "emergence_profile.tibase_diameter_mm", positive=True, max_abs=1e6)
        h = _strict_real_tb(self.bevel_height_h_mm, "emergence_profile.bevel_height_h_mm", positive=True, max_abs=1e6)
        z0 = _strict_real_tb(
            self.margin_z_offset_mm, "emergence_profile.margin_z_offset_mm", non_negative=True, max_abs=1e6
        )
        bf = _strict_real_tb(self.bevel_factor, "emergence_profile.bevel_factor", positive=True, max_abs=1e6)
        os_ = _strict_real_tb(self.outer_scale, "emergence_profile.outer_scale", max_abs=1e6)
        if os_ <= 1.0:
            raise CrownTiBaseError(f"emergence_profile.outer_scale phải > 1, nhận {os_}")
        _strict_int_tb(self.sides, "emergence_profile.sides", min_val=3, max_val=100000)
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
    sdf_backend: Optional[str] = None   # A11-08 / S3-PERF-15: None = tự động (native_bvh khi sẵn có, ngược lại vtk_full/vtk_band khi có VTK, ngược lại numpy); xem mesh_offset.SDF_BACKENDS
    emergence_profile: Optional[EmergenceProfileSpec] = None  # V2-72 opt-in: dụng cụ cắt vát 45° BSR CAD!0x1802582e0

    def validate(self) -> None:
        _strict_int_tb(self.max_voxels, "max_voxels", min_val=1, max_val=1 << 62)
        _strict_int_tb(self.max_pair_evals, "max_pair_evals", min_val=1, max_val=1 << 62)
        _strict_real_tb(self.gap_mm, "gap_mm", positive=True, max_abs=1e6)
        t = _strict_real_tb(self.min_thickness_mm, "min_thickness_mm", max_abs=1e6)
        if not 0.05 <= t <= 2.5:
            raise CrownTiBaseError(f"min_thickness_mm phải trong [0.05, 2.5] (miền BSR), nhận {t}")
        tm = _strict_real_tb(self.tibase_margin_mm, "tibase_margin_mm", max_abs=1e6)
        if not -3.0 <= tm <= 3.0:
            raise CrownTiBaseError("tibase_margin_mm phải trong [-3, 3] (miền BSR)")
        _strict_real_tb(self.chimney_cut_below_top_mm, "chimney_cut_below_top_mm", positive=True, max_abs=1e6)
        _strict_real_tb(self.chimney_extension_mm, "chimney_extension_mm", positive=True, max_abs=1e6)
        if type(self.chimney_reach) is not str or self.chimney_reach not in CHIMNEY_REACHES:
            raise CrownTiBaseError(
                f"chimney_reach phải thuộc {CHIMNEY_REACHES}, nhận {_safe_repr_tb(self.chimney_reach)}"
            )
        _strict_real_tb(self.local_tolerance_mm, "local_tolerance_mm", positive=True, max_abs=1e6)
        if not isinstance(self.screw_channel_enabled, (bool, np.bool_)):
            raise CrownTiBaseError("screw_channel_enabled phải là bool")
        if not isinstance(self.min_thickness_shell_clip, (bool, np.bool_)):
            raise CrownTiBaseError("min_thickness_shell_clip phải là bool")
        s = _strict_real_tb(self.spacing_mm, "spacing_mm", positive=True, max_abs=1e6)
        if s > t / 3.0 + 1e-12:
            raise CrownTiBaseError(
                f"spacing_mm={s} quá thô so với min_thickness_mm={t}: cần spacing <= t/3 để kiểm được độ dày còn lại (fail closed)"
            )
        if type(self.backend) is not str or self.backend not in BACKENDS:
            raise CrownTiBaseError(f"backend phải thuộc {BACKENDS}, nhận {_safe_repr_tb(self.backend)}")
        if self.iso_method is not None and type(self.iso_method) is not str:
            raise CrownTiBaseError("iso_method phải là str hoặc None")
        if self.sdf_backend is not None and type(self.sdf_backend) is not str:
            raise CrownTiBaseError("sdf_backend phải là str hoặc None")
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
    except (OSError, KeyError, TypeError, ValueError, OverflowError, MeshError) as exc:
        raise CrownTiBaseError(f"Tham số mão-Ti-base không nạp được từ {preset_path}: {exc}") from exc
    return params


# --------------------------------------------------------------------------------------------------
# Tiện ích mesh / khung
# --------------------------------------------------------------------------------------------------
_TB_INT_SCALAR_TYPES = frozenset({
    int, np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.uint16, np.uint32, np.uint64,
    np.intc, np.uintc, np.longlong, np.ulonglong,
})
_TB_REAL_SCALAR_TYPES = frozenset(set(_TB_INT_SCALAR_TYPES) | {float, np.float16, np.float32, np.float64})


def _strict_real_tb(
    v: Any,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
    max_abs: Optional[float] = None,
) -> float:
    """Chấp nhận số thực hữu hạn (int/float/NumPy scalar); từ chối bool/np.bool_/NaN/Inf/10**400/chuỗi."""
    if v is None or isinstance(v, (bool, np.bool_)):
        raise CrownTiBaseError(f"{name}: cần số thực hữu hạn (không nhận bool)")
    if isinstance(v, np.ndarray):
        if v.ndim != 0 or v.dtype == bool or v.dtype.kind == "b":
            raise CrownTiBaseError(f"{name}: cần số thực vô hướng (không nhận bool/mảng nhiều chiều)")
        v = v.item()
        if isinstance(v, (bool, np.bool_)):
            raise CrownTiBaseError(f"{name}: cần số thực hữu hạn (không nhận bool)")
    if type(v) not in _TB_REAL_SCALAR_TYPES:
        raise CrownTiBaseError(f"{name}: kiểu số không hợp lệ ({type(v).__name__})")
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        raise CrownTiBaseError(f"{name}: tràn float64 hoặc không phải số thực") from None
    if not math.isfinite(x):
        raise CrownTiBaseError(f"{name}: phải hữu hạn")
    if max_abs is not None and abs(x) > max_abs:
        raise CrownTiBaseError(f"{name}: vượt quá giới hạn an toàn")
    if positive and x <= 0.0:
        raise CrownTiBaseError(f"{name}: phải > 0")
    if non_negative and x < 0.0:
        raise CrownTiBaseError(f"{name}: phải >= 0")
    return 0.0 if x == 0.0 else x


def _strict_int_tb(v: Any, name: str, *, min_val: int = 0, max_val: Optional[int] = None) -> int:
    if v is None or isinstance(v, (bool, np.bool_)):
        raise CrownTiBaseError(f"{name}: cần số nguyên (không nhận bool)")
    if isinstance(v, np.ndarray):
        if v.ndim != 0 or v.dtype == bool or v.dtype.kind == "b":
            raise CrownTiBaseError(f"{name}: cần số nguyên vô hướng")
        v = v.item()
        if isinstance(v, (bool, np.bool_)):
            raise CrownTiBaseError(f"{name}: cần số nguyên (không nhận bool)")
    if type(v) not in _TB_INT_SCALAR_TYPES:
        raise CrownTiBaseError(f"{name}: cần số nguyên chính xác ({type(v).__name__})")
    try:
        iv = int(v)
    except (TypeError, ValueError, OverflowError):
        raise CrownTiBaseError(f"{name}: số nguyên không hợp lệ") from None
    if iv < min_val or (max_val is not None and iv > max_val):
        raise CrownTiBaseError(f"{name}: số nguyên ngoài miền hợp lệ")
    return iv


def _strict_vec3_tb(a: Any, name: str, *, max_abs: Optional[float] = 1e100) -> np.ndarray:
    """Kiểm tra vectơ 3D 1 chiều gồm 3 số thực hữu hạn (từ chối bool/2D/UserList/deque/NaN/Inf/10**400)."""
    if a is None or isinstance(a, (bool, np.bool_, str, bytes, bytearray, _AbcMapping, set, frozenset)):
        raise CrownTiBaseError(f"{name}: cần vectơ 3 số thực (không nhận bool/chuỗi)")
    if isinstance(a, np.ndarray):
        if a.dtype == bool or a.dtype.kind == "b" or a.ndim != 1 or a.shape[0] != 3:
            raise CrownTiBaseError(f"{name}: cần mảng 1D độ dài 3 (không nhận bool hoặc sai hình dạng)")
        if a.dtype == object:
            vals = [_strict_real_tb(v, f"{name}[{i}]", max_abs=max_abs) for i, v in enumerate(a)]
        elif a.dtype.kind in "iuf":
            vals = [_strict_real_tb(v, f"{name}[{i}]", max_abs=max_abs) for i, v in enumerate(a.tolist())]
        else:
            raise CrownTiBaseError(f"{name}: cần mảng số thực")
        return np.array(vals, dtype=np.float64)
    if type(a) not in (tuple, list):
        # V2-130 P3-2: kiểm kiểu container TRƯỚC, không bao giờ duyệt iterable lạ (``__iter__`` hỏng không rò lỗi thô).
        raise CrownTiBaseError(f"{name}: cần tuple/list/ndarray 1D độ dài 3 (nhận {type(a).__name__})")
    if len(a) != 3:
        raise CrownTiBaseError(f"{name}: cần đúng 3 thành phần số thực")
    vals = [_strict_real_tb(a[i], f"{name}[{i}]", max_abs=max_abs) for i in range(3)]
    return np.array(vals, dtype=np.float64)


def _safe_repr_tb(v: Any) -> str:
    if isinstance(v, int) and not isinstance(v, bool) and abs(v) > 10**100:
        return f"<{type(v).__name__}:overflow>"
    try:
        s = repr(v)
    except Exception:  # noqa: BLE001
        return f"<{type(v).__name__}>"
    return s if len(s) <= 256 else s[:253] + "..."


def _reject_nested_bool_tb(raw: Any, name: str) -> None:
    """Từ chối bool/np.bool_ trước khi np.asarray ép kiểu ngầm (kể cả list lồng nhau trộn số và bool)."""
    if isinstance(raw, (bool, np.bool_)):
        raise CrownTiBaseError(f"{name}: không nhận giá trị bool")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise CrownTiBaseError(f"{name}: không nhận mảng bool")
        if raw.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in raw.ravel().tolist()):
            raise CrownTiBaseError(f"{name}: không nhận phần tử bool")
        return
    if isinstance(raw, (list, tuple)):
        for row in raw:
            if isinstance(row, (bool, np.bool_)):
                raise CrownTiBaseError(f"{name}: không nhận phần tử bool")
            if isinstance(row, np.ndarray):
                _reject_nested_bool_tb(row, name)
            elif isinstance(row, (list, tuple)):
                for elem in row:
                    if isinstance(elem, (bool, np.bool_)):
                        raise CrownTiBaseError(f"{name}: không nhận phần tử bool")


def _closed(v: Any, f: Any, name: str) -> Tuple[np.ndarray, np.ndarray, float]:
    _reject_nested_bool_tb(v, f"{name}.vertices")
    _reject_nested_bool_tb(f, f"{name}.faces")
    try:
        return validate_closed_mesh(v, f)
    except (MeshError, TypeError, ValueError, OverflowError) as exc:
        raise CrownTiBaseError(f"{name}: mesh phải kín, đa tạp, hướng ngoài: {exc}") from exc


def _unit(a: Any, name: str) -> np.ndarray:
    """Chuẩn hóa đơn vị an toàn tràn/tiệm cận (``frexp``/``ldexp``, chịu được ``1e200`` và ``1e-320``; cấm bool)."""
    x = _strict_vec3_tb(a, name, max_abs=None)
    ax, ay, az = float(x[0]), float(x[1]), float(x[2])
    scale = max(abs(ax), abs(ay), abs(az))
    if not math.isfinite(scale) or scale == 0.0:
        raise CrownTiBaseError(f"{name}: cần vectơ 3 số hữu hạn khác 0")
    _, exp = math.frexp(scale)
    sx = math.ldexp(ax, -exp)
    sy = math.ldexp(ay, -exp)
    sz = math.ldexp(az, -exp)
    nrm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(nrm) or nrm <= 0.0:
        raise CrownTiBaseError(f"{name}: chuẩn hóa vectơ đơn vị thất bại")
    u = np.array([sx / nrm, sy / nrm, sz / nrm], dtype=np.float64)
    u[u == 0.0] = 0.0
    if not np.all(np.isfinite(u)):
        raise CrownTiBaseError(f"{name}: kết quả chuẩn hóa không hữu hạn")
    u_nrm = math.hypot(float(u[0]), float(u[1]), float(u[2]))
    if not math.isfinite(u_nrm) or abs(u_nrm - 1.0) > 1e-9:
        raise CrownTiBaseError(f"{name}: hậu điều kiện vectơ đơn vị thất bại")
    return u


def _rotation(axis: np.ndarray) -> np.ndarray:
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(helper, axis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    return np.stack([u, v, axis], axis=1)  # cột = (u, v, trục); det = +1


def count_components(faces: np.ndarray, n_vertices: int) -> int:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_v = _strict_int_tb(n_vertices, "n_vertices", min_val=0, max_val=1 << 62)
    _reject_nested_bool_tb(faces, "faces")
    try:
        raw_f = np.asarray(faces)
        if raw_f.size > 0 and raw_f.dtype.kind not in "iu":
            if raw_f.dtype == object:
                for x in raw_f.ravel().tolist():
                    _strict_int_tb(x, "faces", min_val=0)
            else:
                raise CrownTiBaseError("faces: cần mảng số nguyên")
        f = np.asarray(faces, dtype=np.int64)
    except CrownTiBaseError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownTiBaseError(f"faces không hợp lệ: {exc}") from exc
    if f.ndim != 2 or (f.shape[0] > 0 and f.shape[1] != 3):
        raise CrownTiBaseError("faces: cần mảng 2D hình dạng (M, 3)")
    if f.shape[0] == 0:
        return 0
    if int(f.min()) < 0 or int(f.max()) >= n_v:
        raise CrownTiBaseError("faces: chỉ số đỉnh ngoài phạm vi [0, n_vertices)")
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    g = coo_matrix((np.ones(e.shape[0], dtype=np.int8), (e[:, 0], e[:, 1])), shape=(n_v, n_v))
    _, lab = connected_components(g, directed=False)
    return int(np.unique(lab[np.unique(f)]).shape[0])


def _volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


def cylinder_mesh(radius: float, length: float, center: Any, direction: Any, sides: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """Trụ kín ``sides`` cạnh, bán kính ngoại tiếp ``radius``, dài ``length`` quanh ``center``, trục ``direction``; pháp tuyến ra ngoài."""
    r = _strict_real_tb(radius, "radius", positive=True, max_abs=1e6)
    length_v = _strict_real_tb(length, "length", positive=True, max_abs=1e6)
    n_sides = _strict_int_tb(sides, "sides", min_val=3, max_val=10000)
    ctr = _strict_vec3_tb(center, "center", max_abs=1e100)
    d = _unit(direction, "direction")
    R = _rotation(d)
    ang = np.arange(n_sides) * (2.0 * math.pi / n_sides)
    ring = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)
    lo = np.concatenate([ring, np.full((n_sides, 1), -length_v / 2.0)], axis=1)
    hi = np.concatenate([ring, np.full((n_sides, 1), length_v / 2.0)], axis=1)
    verts = np.concatenate([lo, hi, [[0.0, 0.0, -length_v / 2.0], [0.0, 0.0, length_v / 2.0]]])
    faces = []
    for i in range(n_sides):
        j = (i + 1) % n_sides
        faces.append([i, j, n_sides + j])
        faces.append([i, n_sides + j, n_sides + i])
        faces.append([2 * n_sides, j, i])
        faces.append([2 * n_sides + 1, n_sides + i, n_sides + j])
    verts = verts @ R.T + ctr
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
            _reject_nested_bool_tb(transform_lps, "transform_lps")
            raw = np.asarray(transform_lps)
            if raw.dtype.kind == "b" or (
                raw.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in raw.ravel().tolist())
            ):
                raise TypeError("không nhận phần tử bool")
            mat = np.asarray(transform_lps, dtype=np.float64)
            assert_rigid(mat, name="transform_lps")
        except CrownTiBaseError:
            raise
        except (FrameError, TypeError, ValueError, OverflowError) as exc:
            raise CrownTiBaseError(f"transform_lps không phải ma trận cứng SE(3): {exc}") from exc
        rot = mat[:3, :3]
        origin = mat[:3, 3]
    else:
        origin = _strict_vec3_tb(origin_lps, "origin_lps", max_abs=1e100)  # V2-130 P2-1: cấm bool/10**400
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


@dataclass(frozen=True)
class DraftTiBasePrism:
    """Typed provenance token for a regular N-gon draft Ti-base prism generated by ``cylinder_mesh``.

    R2-1/R2-2 (S3-PERF-2): ``build_crown_on_tibase(..., _analytic_tibase=token)`` accepts ONLY this exact
    frozen class and only after bit-identical ``cylinder_mesh`` regeneration (``np.array_equal`` on vertices
    and faces). Clinician-imported STLs never receive a token and always run the exact arbitrary-mesh SDF path.
    """

    radius: float
    length: float
    center: Tuple[float, float, float]
    direction: Tuple[float, float, float]
    sides: int = 100


@dataclass(frozen=True)
class _LocalPrismSpec:
    """Verified regular N-gon prism mapped into ``build_crown_on_tibase`` local frame (+Z = abutment axis)."""

    radius: float
    length: float
    center_local: np.ndarray        # (3,) float64
    rot_local_to_prism: np.ndarray  # (3, 3) float64 orthogonal: q_prism = (p_local - center_local) @ rot_local_to_prism
    sides: int


def _prism_is_aligned(R_pl: np.ndarray) -> bool:
    """Return True iff the prism axis matches local ±Z to <= 1e-9 rad (avoids lossy 1 - cos(theta) check)."""
    return math.hypot(float(R_pl[2, 0]), float(R_pl[2, 1])) <= 1e-9


def _verify_draft_tibase_prism(
    token: Any,
    tv_wld: np.ndarray,
    tf: np.ndarray,
    o: np.ndarray,
    R: np.ndarray,
) -> Optional[_LocalPrismSpec]:
    """R2-2 provenance gate: require exact ``DraftTiBasePrism`` type and bit-identical ``cylinder_mesh`` match."""
    if type(token) is not DraftTiBasePrism:
        return None
    try:
        r = _strict_real_tb(token.radius, "radius", positive=True, max_abs=1e6)
        length = _strict_real_tb(token.length, "length", positive=True, max_abs=1e6)
        sides = _strict_int_tb(token.sides, "sides", min_val=3, max_val=10000)
        ctr_wld = _strict_vec3_tb(token.center, "center", max_abs=1e100)
        d_raw = _strict_vec3_tb(token.direction, "direction", max_abs=None)
        ctr_tuple = (float(ctr_wld[0]), float(ctr_wld[1]), float(ctr_wld[2]))
        dir_tuple = (float(d_raw[0]), float(d_raw[1]), float(d_raw[2]))
        d_wld = _unit(dir_tuple, "direction")
        regen_v, regen_f = cylinder_mesh(r, length, ctr_tuple, dir_tuple, sides)
    except CrownTiBaseError:
        return None
    if not (np.array_equal(tv_wld, regen_v) and np.array_equal(tf, regen_f)):
        return None
    R_p = _rotation(d_wld)
    c_l = (ctr_wld - o) @ R
    R_pl = R.T @ R_p
    return _LocalPrismSpec(radius=r, length=length, center_local=c_l, rot_local_to_prism=R_pl, sides=sides)


def _regular_ngon_d2d(u: np.ndarray, v: np.ndarray, radius: float, n_sides: int) -> np.ndarray:
    """Exact 2D signed distance (float64, negative inside) to the regular ``n_sides``-gon of ``cylinder_mesh``.

    Uses the exact ``cylinder_mesh`` vertex phase ``ang_k = k * 2*pi / n_sides`` (edge 0 midpoint at ``pi / n_sides``).
    """
    alpha = math.pi / int(n_sides)
    two_alpha = 2.0 * alpha
    rho = np.hypot(u, v)
    ang = np.arctan2(v, u) - alpha
    phi_ang = np.abs(np.mod(ang + alpha, two_alpha) - alpha)
    pu = rho * np.cos(phi_ang)
    pv = rho * np.sin(phi_ang)
    du = pu - float(radius) * math.cos(alpha)
    dv = np.maximum(pv - float(radius) * math.sin(alpha), 0.0)
    return np.where(du >= 0.0, np.hypot(du, dv), du)


def _prism_sdf_f64(
    origin: np.ndarray,
    s: float,
    shape: Tuple[int, int, int],
    prism: _LocalPrismSpec,
) -> np.ndarray:
    """Exact unclamped float64 Euclidean SDF (negative inside) of ``prism`` in its own frame (aligned or tilted)."""
    xs, ys, zs = _axes(origin, s, shape)
    c = prism.center_local
    R_pl = prism.rot_local_to_prism
    half_len = 0.5 * prism.length
    dx = xs[:, None] - float(c[0])
    dy = ys[None, :] - float(c[1])
    u_xy = dx * R_pl[0, 0] + dy * R_pl[1, 0]
    v_xy = dx * R_pl[0, 1] + dy * R_pl[1, 1]
    w_xy = dx * R_pl[0, 2] + dy * R_pl[1, 2]
    out = np.empty(shape, dtype=np.float64)
    if _prism_is_aligned(R_pl):
        d2d = _regular_ngon_d2d(u_xy, v_xy, prism.radius, prism.sides)
        pos_2d = np.maximum(d2d, 0.0)
        z_bot = float(c[2]) - half_len
        z_top = float(c[2]) + half_len
        dz = np.maximum(z_bot - zs, zs - z_top)
        for k, z_val in enumerate(dz.tolist()):
            if z_val <= 0.0:
                out[:, :, k] = np.maximum(d2d, z_val)
            else:
                out[:, :, k] = np.hypot(pos_2d, z_val)
        return out
    for k, z_k in enumerate(zs.tolist()):
        dz_k = z_k - float(c[2])
        u_p = u_xy + dz_k * R_pl[2, 0]
        v_p = v_xy + dz_k * R_pl[2, 1]
        w_p = w_xy + dz_k * R_pl[2, 2]
        d2d = _regular_ngon_d2d(u_p, v_p, prism.radius, prism.sides)
        dw = np.abs(w_p) - half_len
        out[:, :, k] = np.hypot(np.maximum(d2d, 0.0), np.maximum(dw, 0.0)) + np.minimum(np.maximum(d2d, dw), 0.0)
    return out


def _aligned_prism_chimney_sdf(
    origin: np.ndarray,
    s: float,
    shape: Tuple[int, int, int],
    prism: _LocalPrismSpec,
    z_bot: float,
    ztop: float,
    w: float,
) -> np.ndarray:
    """Exact float32 clamped SDF of an axis-aligned regular N-gon prism extruded from ``z_bot`` to ``ztop``."""
    xs, ys, zs = _axes(origin, s, shape)
    c = prism.center_local
    R_pl = prism.rot_local_to_prism
    dx = xs[:, None] - float(c[0])
    dy = ys[None, :] - float(c[1])
    u_p = dx * R_pl[0, 0] + dy * R_pl[1, 0]
    v_p = dx * R_pl[0, 1] + dy * R_pl[1, 1]
    d2d = _regular_ngon_d2d(u_p, v_p, prism.radius, prism.sides)
    pos_2d = np.maximum(d2d, 0.0)
    dz = np.maximum(float(z_bot) - zs, zs - float(ztop))
    w_f = float(w)
    w_f32 = np.float32(w_f)
    out = np.empty(shape, dtype=np.float32)
    for k, z_val in enumerate(dz.tolist()):
        if z_val >= w_f:
            out[:, :, k] = w_f32
        elif z_val <= 0.0:
            out[:, :, k] = np.clip(np.maximum(d2d, z_val), -w_f, w_f).astype(np.float32)
        else:
            out[:, :, k] = np.minimum(np.hypot(pos_2d, z_val), w_f).astype(np.float32)
    return out


def _prism_inside_below_z0(
    origin: np.ndarray,
    s: float,
    shape: Tuple[int, int, int],
    prism: _LocalPrismSpec,
    z0: float,
) -> np.ndarray:
    """Exact boolean inside mask ``(sd_prism < 0) & (z <= z0)`` evaluated in the prism's own frame (tilted case)."""
    xs, ys, zs = _axes(origin, s, shape)
    c = prism.center_local
    R_pl = prism.rot_local_to_prism
    dx = xs[:, None] - float(c[0])
    dy = ys[None, :] - float(c[1])
    u_xy = dx * R_pl[0, 0] + dy * R_pl[1, 0]
    v_xy = dx * R_pl[0, 1] + dy * R_pl[1, 1]
    w_xy = dx * R_pl[0, 2] + dy * R_pl[1, 2]
    alpha = math.pi / int(prism.sides)
    two_alpha = 2.0 * alpha
    apothem = prism.radius * math.cos(alpha)
    half_len = 0.5 * prism.length
    inside = np.zeros(shape, dtype=bool)
    for k, z_k in enumerate(zs.tolist()):
        if z_k > z0:
            continue
        dz_k = z_k - float(c[2])
        w_p = w_xy + dz_k * R_pl[2, 2]
        in_z = np.abs(w_p) < half_len
        if not bool(np.any(in_z)):
            continue
        u_p = u_xy[in_z] + dz_k * R_pl[2, 0]
        v_p = v_xy[in_z] + dz_k * R_pl[2, 1]
        rho = np.hypot(u_p, v_p)
        ang = np.arctan2(v_p, u_p) - alpha
        phi_ang = np.abs(np.mod(ang + alpha, two_alpha) - alpha)
        sl = np.zeros((len(xs), len(ys)), dtype=bool)
        sl[in_z] = (rho * np.cos(phi_ang)) < apothem
        inside[:, :, k] = sl
    return inside


def _vtk_band_abs_distance(
    v: np.ndarray,
    f: np.ndarray,
    origin: np.ndarray,
    s: float,
    shape: Tuple[int, int, int],
    w: float,
    max_pair_evals: int,
    *,
    max_edge_mm: float = _TIBASE_VTK_BAND_MAX_EDGE_MM,
    block: int = _TIBASE_VTK_BAND_BLOCK,
) -> Tuple[np.ndarray, int]:
    """|d| float32 (clamped at ``w``) via per-call VTK ``vtk_band`` with ``max_edge=0.5, block=8`` (R2-5)."""
    from ivn import sdf_vtk

    try:
        v2, f2 = sdf_vtk.refine_long_triangles(v, f, max(float(max_edge_mm), 2.0 * s))
        mask = sdf_vtk.near_mask(v2, f2, origin, s, shape, w)
        if int(np.count_nonzero(mask)) > int(max_pair_evals):
            raise MeshOffsetError("số nút VTK vượt max_pair_evals")
        d, evaluated = sdf_vtk.ipd_block_distance(v, f, origin, s, shape, w, mask, block=int(block))
        if evaluated > int(max_pair_evals):
            raise MeshOffsetError("số nút VTK vượt max_pair_evals")
        return d, evaluated
    except sdf_vtk.SdfBackendError as exc:
        raise MeshOffsetError(f"sdf backend vtk_band: {exc}") from exc


def _vtk_band_signed_field(
    v: np.ndarray,
    f: np.ndarray,
    origin: np.ndarray,
    s: float,
    shape: Tuple[int, int, int],
    w: float,
    max_pair_evals: int,
) -> np.ndarray:
    """Exact SDF via per-call VTK ``vtk_band(max_edge=0.5, block=8)`` + 3-axis winding sign (same contract as ``signed_distance_grid``)."""
    d, _ = _vtk_band_abs_distance(v, f, origin, s, shape, w, max_pair_evals)
    d2 = d * d
    inside = _inside_by_winding(v[f], origin, s, shape, d2)
    phi = d.copy()
    phi[inside] *= -1.0
    return phi


def _is_compact_crown_for_numpy(
    v: np.ndarray,
    f: np.ndarray,
    origin: np.ndarray,
    s: float,
    shape: Tuple[int, int, int],
    w: float,
    max_pair_evals: int,
) -> bool:
    """Performance-only selector (R2-4) between exact A11-08 SDF backends (``numpy`` vs ``vtk_band``) for compact crowns."""
    if f.shape[0] == 0 or f.shape[0] > _CROWN_NUMPY_MAX_FACES:
        return False
    tri = v[f]
    e0 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    e1 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    e2 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
    max_edge = float(max(float(e0.max()), float(e1.max()), float(e2.max())))
    if not math.isfinite(max_edge) or max_edge > _CROWN_NUMPY_MAX_EDGE_MM:
        return False
    _, cnt = _expanded_ranges(tri.min(axis=1), tri.max(axis=1), origin, s, shape, w)
    total_pairs = int((cnt[:, 0] * cnt[:, 1] * cnt[:, 2]).sum())
    return total_pairs <= min(int(max_pair_evals), _CROWN_NUMPY_MAX_PAIR_EVALS)


def _chimney_field(tb_v: np.ndarray, tb_f: np.ndarray, z0: float, ztop: float, origin: np.ndarray, s: float, shape,
                   w: float, max_pair_evals: int, sdf_backend: Optional[str] = None,
                   used: Optional[list] = None,
                   verified_prism: Optional[_LocalPrismSpec] = None) -> np.ndarray:
    """phi float32 của ống khói (âm = trong), chính xác trong dải ``w`` quanh mặt (xa hơn: giữ ±w)."""
    n_nodes = int(np.prod(shape, dtype=np.int64))
    resolved = resolve_sdf_backend(sdf_backend, n_nodes)
    # S3-PERF-2 (R2-1/R2-2/R2-4): analytic regular N-gon prism fast path ONLY when sdf_backend is None AND
    # verified by bit-identical DraftTiBasePrism token regeneration (never geometric detection on imported STLs).
    if sdf_backend is None and verified_prism is not None:
        if _prism_is_aligned(verified_prism.rot_local_to_prism):
            z_bot = float(verified_prism.center_local[2]) - 0.5 * verified_prism.length
            z_top = float(verified_prism.center_local[2]) + 0.5 * verified_prism.length
            if z_bot < z0 < z_top and ztop > z0:
                phi = _aligned_prism_chimney_sdf(origin, s, shape, verified_prism, z_bot, ztop, w)
                if used is not None:
                    used.append("analytic_prism")
                return phi

    tri = tb_v[tb_f]
    soup, segs = _clip_below(tri, z0)
    if segs.shape[0] == 0 or soup.shape[0] == 0:
        raise CrownTiBaseError("PlaneCut: mặt phẳng cắt h - 0.05 không cắt Ti-base (tiết diện rỗng): kiểm tra Ti-base/trục")
    xs, ys, zs = _axes(origin, s, shape)
    d2d, in2d = _section_dist_inside(segs, xs, ys)
    z = zs[None, None, :]
    if sdf_backend is None and verified_prism is not None:
        # Tilted manual-axis auto prism (R2-1): evaluate exact prism sign mask in prism's own frame;
        # compute exact unsigned distance to obliquely clipped open soup via resolved exact mesh backend.
        inside_lower = _prism_inside_below_z0(origin, s, shape, verified_prism, z0)
        sd_backend = "analytic_prism"
        if resolved == "vtk_band":
            soup_v = soup.reshape(-1, 3)
            soup_f = np.arange(soup.shape[0] * 3, dtype=np.int64).reshape(-1, 3)
            dist, _ = _vtk_band_abs_distance(soup_v, soup_f, origin, s, shape, w, max_pair_evals)
            soup_backend = "vtk_band"
        else:
            dist, _, soup_backend = unsigned_distance_grid(
                soup.reshape(-1, 3), np.arange(soup.shape[0] * 3, dtype=np.int64).reshape(-1, 3),
                origin=origin, shape=shape, spacing_mm=s, band_mm=w, backend=resolved, max_pair_evals=max_pair_evals,
            )
    elif resolved == "vtk_band":
        phi_tb = _vtk_band_signed_field(tb_v, tb_f, origin, s, shape, w, max_pair_evals)
        inside_lower = (phi_tb < 0.0) & (z <= z0)
        sd_backend = "vtk_band"
        del phi_tb
        soup_v = soup.reshape(-1, 3)
        soup_f = np.arange(soup.shape[0] * 3, dtype=np.int64).reshape(-1, 3)
        dist, _ = _vtk_band_abs_distance(soup_v, soup_f, origin, s, shape, w, max_pair_evals)
        soup_backend = "vtk_band"
    else:
        sd = signed_distance_grid(
            tb_v, tb_f, origin=origin, shape=shape, spacing_mm=s, band_mm=w,
            max_voxels=n_nodes + 1, max_pair_evals=max_pair_evals, backend=resolved,
        )
        inside_lower = (sd.phi < 0.0) & (z <= z0)
        sd_backend = sd.backend
        del sd
        dist, _, soup_backend = unsigned_distance_grid(
            soup.reshape(-1, 3), np.arange(soup.shape[0] * 3, dtype=np.int64).reshape(-1, 3),
            origin=origin, shape=shape, spacing_mm=s, band_mm=w, backend=resolved, max_pair_evals=max_pair_evals,
        )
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
    if not isinstance(backend, str) or backend not in BACKENDS:
        raise CrownTiBaseError(f"backend phải thuộc {BACKENDS}")
    # V2-130 P2-1: cấm bool (op=True từng chạy ngầm Intersection) và 10**400 (OverflowError thô).
    try:
        op = _strict_int_tb(op, "op", min_val=0, max_val=3)
    except CrownTiBaseError as exc:
        raise CrownTiBaseError(
            f"op {_safe_repr_tb(op)}: chưa hỗ trợ (chỉ 0 Union, 1 Intersection, 2 A-B, 3 B-A): {exc}"
        ) from None
    tolerance_mm = _strict_real_tb(tolerance_mm, "tolerance_mm", positive=True, max_abs=1e6)
    spacing_mm = _strict_real_tb(spacing_mm, "spacing_mm", positive=True, max_abs=1e6)
    max_voxels = _strict_int_tb(max_voxels, "max_voxels", min_val=1, max_val=1 << 62)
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
                          screw_channel: Optional[ScrewChannelSpec] = None,
                          _analytic_tibase: Optional[DraftTiBasePrism] = None) -> CrownTiBaseResult:
    """Mão trên Ti-base + kênh vít (nháp nghiên cứu). Mọi mesh kín, hướng ngoài, cùng hệ (CBCT_LPS, mm)."""
    if not isinstance(params, CrownTiBaseParams):
        raise CrownTiBaseError("CrownTiBaseParams là bắt buộc")
    params.validate()
    timings: Dict[str, float] = {}
    t_all = time.perf_counter()
    cv, cf, crown_vol = _closed(crown_vertices, crown_faces, "mão")
    tv, tf, _ = _closed(tibase_vertices, tibase_faces, "Ti-base")
    axis = _unit(axis_lps, "axis_lps")
    o = _strict_vec3_tb(axis_origin_lps, "axis_origin_lps", max_abs=1e100)
    R = _rotation(axis)
    verified_prism = (
        _verify_draft_tibase_prism(_analytic_tibase, tv, tf, o, R)
        if (params.sdf_backend is None and _analytic_tibase is not None)
        else None
    )

    def loc(p):
        return (np.asarray(p, dtype=np.float64) - o) @ R

    def wld(q):
        return np.asarray(q, dtype=np.float64) @ R.T + o

    cv_l, tv_l = loc(cv), loc(tv)

    ch_spec: Optional[Tuple[float, float, np.ndarray, np.ndarray, int]] = None
    if params.screw_channel_enabled:
        if screw_channel is None:
            raise CrownTiBaseError("kênh vít đang bật (mặc định BSR) nhưng thiếu ScrewChannelSpec (đường kính, dài, tâm, trục)")
        if not isinstance(screw_channel, ScrewChannelSpec):
            raise CrownTiBaseError("screw_channel phải là ScrewChannelSpec")
        D, L, c_wld, dd, n_sides = screw_channel.validate()
        cd = loc(c_wld)
        dd_l = _unit(dd @ R, "screw_channel.direction_lps")
        ch_spec = (D / 2.0, L, cd, dd_l, n_sides)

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
        phi_ch = _chimney_field(
            tv_l, tf, z0, ztop, origin, s, shape, w, params.max_pair_evals, params.sdf_backend, sdf_used,
            verified_prism=verified_prism,
        )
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
            n_nodes = int(np.prod(shape, dtype=np.int64))
            crown_band = 3.0 * s
            crown_backend = resolve_sdf_backend(params.sdf_backend, n_nodes)
            # R2-4: performance-only choice between already-accepted exact A11-08 SDF backends,
            # applied strictly when params.sdf_backend is None (never overrides explicit backend).
            if params.sdf_backend is None and crown_backend != "numpy":
                if _is_compact_crown_for_numpy(cv_l, cf, origin, s, shape, crown_band, params.max_pair_evals):
                    crown_backend = "numpy"
            if crown_backend == "vtk_band":
                phi_crown = _vtk_band_signed_field(cv_l, cf, origin, s, shape, crown_band, params.max_pair_evals)
                sdf_used.append("vtk_band")
            else:
                sdg_crown = signed_distance_grid(
                    cv_l, cf, origin=origin, shape=shape, spacing_mm=s, band_mm=crown_band,
                    max_voxels=params.max_voxels, max_pair_evals=params.max_pair_evals,
                    backend=crown_backend,
                )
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
            cyl_v, cyl_f = cylinder_mesh(ch_spec[0], ch_spec[1], ch_spec[2], ch_spec[3], ch_spec[4])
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

    # Validate connected socket-to-exterior screw-channel clearance over the required passage disk
    # on the FINAL carved solid (catches blind/incomplete channels even when subtraction removes material).
    if ch_spec is not None:
        t_ch_chk = time.perf_counter()
        ch_qc = _verify_screw_channel_through_passage(
            verts_l,
            np.asarray(faces, dtype=np.int64),
            ch_radius=ch_spec[0],
            ch_length=ch_spec[1],
            ch_center_local=ch_spec[2],
            ch_dir_local=ch_spec[3],
            # V2-130 P1-1: the REAL socket cavity field (phi_gap is computed for every backend; M_gap on vtk_* is its
            # iso-surface), never a bounding-radius cylinder; exact Ti-base mesh kept as secondary evidence.
            socket_phi_gap=phi_gap,
            socket_origin=origin,
            socket_spacing=s,
            tibase_verts_local=tv_l,
            tibase_gap_mm=gap,
            tibase_top_z=h,
            chimney_top_z=ztop,
            channel_disjoint=not near_ch,
            euler=euler,
            tibase_faces_local=tf,
            n_components=ncomp,
            ch_sides=None if params.backend == "sdf" else int(ch_spec[4]),
        )
        verification.update(ch_qc)
        if not ch_qc["screw_channel_through"]:
            blk = float(ch_qc["screw_channel_blocking_thickness_mm"])
            mcr = ch_qc["screw_channel_min_clearance_radius_mm"]
            mcr_txt = "n/a" if mcr is None else f"{float(mcr):.3f}"
            warnings.append(
                f"screw_channel_blind_or_incomplete: kênh vít bị bịt/không thông từ lòng Ti-base ra mặt ngoài "
                f"(vật liệu chặn {blk:.3f} mm, tia bị chặn {ch_qc['screw_channel_disk_rays_blocked']}/"
                f"{ch_qc['screw_channel_disk_rays_total']}, bán kính thông tối thiểu {mcr_txt} mm / yêu cầu "
                f"{ch_qc['screw_channel_disk_radius_checked_mm']:.3f} mm, nối lòng Ti-base="
                f"{ch_qc['screw_channel_socket_connected']}, euler={euler}, lý do="
                f"{','.join(ch_qc['screw_channel_block_reasons'])}); cần bác sĩ duyệt"
            )
        timings["screw_channel_check"] = time.perf_counter() - t_ch_chk

    verification.update({"closed": closed, "euler": euler, "n_components": ncomp})
    if params.backend == "sdf":
        verification["sdf_backend"] = ",".join(sorted(set(sdf_used)))  # provenance (A11-08)
    timings["total"] = time.perf_counter() - t_all
    out_v = np.array(wld(verts_l), dtype=np.float64, copy=True)
    out_f = np.array(faces, dtype=np.int64, copy=True)
    out_v.setflags(write=False)
    out_f.setflags(write=False)
    return CrownTiBaseResult(
        vertices_lps=out_v, faces=out_f, backend=params.backend, iso_method=iso_name,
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


def _ray_solid_intervals_in_frame(
    u0: np.ndarray,
    v0: np.ndarray,
    t0: np.ndarray,
    u1: np.ndarray,
    v1: np.ndarray,
    t1: np.ndarray,
    u2: np.ndarray,
    v2: np.ndarray,
    t2: np.ndarray,
    umin: np.ndarray,
    umax: np.ndarray,
    vmin: np.ndarray,
    vmax: np.ndarray,
    ru: float,
    rv: float,
    jitter_scale: float,
) -> Optional[List[Tuple[float, float]]]:
    """Exact solid intervals ``[(t_enter, t_exit), ...]`` along ray ``(ru, rv, t)`` through closed outward mesh.

    Returns ``None`` (fail closed, never an empty "clear" list) when every deterministic micro-jitter still yields an
    unbalanced / negative-depth crossing parity, so callers can never silently drop an unclosed solid interval.
    """
    offsets = (
        (0.0, 0.0),
        (1.13e-6 * jitter_scale, 1.71e-6 * jitter_scale),
        (-1.97e-6 * jitter_scale, 1.31e-6 * jitter_scale),
        (2.41e-6 * jitter_scale, -1.63e-6 * jitter_scale),
    )
    for k_off, (du_j, dv_j) in enumerate(offsets):
        last = k_off == len(offsets) - 1
        qu = ru + du_j
        qv = rv + dv_j
        cand = np.flatnonzero((umin <= qu) & (umax >= qu) & (vmin <= qv) & (vmax >= qv))
        if cand.size == 0:
            return []
        cu0, cv0, ct0 = u0[cand], v0[cand], t0[cand]
        cu1, cv1, ct1 = u1[cand], v1[cand], t1[cand]
        cu2, cv2, ct2 = u2[cand], v2[cand], t2[cand]
        e0 = (cu1 - cu0) * (qv - cv0) - (cv1 - cv0) * (qu - cu0)
        e1 = (cu2 - cu1) * (qv - cv1) - (cv2 - cv1) * (qu - cu1)
        e2 = (cu0 - cu2) * (qv - cv2) - (cv0 - cv2) * (qu - cu2)
        area2 = e0 + e1 + e2
        non_vert = np.abs(area2) > 1e-14
        if not np.any(non_vert):
            return []
        e0, e1, e2, area2 = e0[non_vert], e1[non_vert], e2[non_vert], area2[non_vert]
        ct0, ct1, ct2 = ct0[non_vert], ct1[non_vert], ct2[non_vert]
        # Check if any candidate ray hit grazes a triangle edge/vertex -> retry with deterministic micro-jitter.
        edge_tol = 1e-11 * np.abs(area2)
        pos_hit = (area2 > 0.0) & (e0 >= -edge_tol) & (e1 >= -edge_tol) & (e2 >= -edge_tol)
        neg_hit = (area2 < 0.0) & (e0 <= edge_tol) & (e1 <= edge_tol) & (e2 <= edge_tol)
        any_hit = pos_hit | neg_hit
        if not np.any(any_hit):
            return []
        he0, he1, he2, ha2 = e0[any_hit], e1[any_hit], e2[any_hit], area2[any_hit]
        min_edge = np.minimum(np.minimum(np.abs(he0), np.abs(he1)), np.abs(he2))
        if np.any(min_edge <= 1e-11 * np.abs(ha2)) and not last:
            continue
        ht0, ht1, ht2 = ct0[any_hit], ct1[any_hit], ct2[any_hit]
        t_hits = (he1 * ht0 + he2 * ht1 + he0 * ht2) / ha2
        # area2 < 0 => n . d_ch < 0 (entering solid, +1); area2 > 0 => n . d_ch > 0 (exiting solid, -1).
        deltas = np.where(ha2 < 0.0, 1, -1)
        order = np.argsort(t_hits, kind="mergesort")
        t_sorted = t_hits[order]
        d_sorted = deltas[order]
        depth_path = np.cumsum(d_sorted)
        if int(np.sum(d_sorted)) != 0 or (depth_path.size and int(depth_path.min()) < 0):
            if last:
                return None  # V2-130 P1-2: unresolved parity -> fail closed (never drop an unclosed solid interval)
            continue
        intervals: List[Tuple[float, float]] = []
        depth = 0
        t_start = 0.0
        for tk, dk in zip(t_sorted.tolist(), d_sorted.tolist()):
            prev = depth
            depth += dk
            if prev <= 0 and depth > 0:
                t_start = tk
            elif prev > 0 and depth <= 0:
                if tk > t_start:
                    intervals.append((t_start, tk))
        return intervals
    return None


def _seg_origin_dist_2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from the 2D origin to segments ``[a_i, b_i]`` (``(n, 2)`` arrays)."""
    d = b - a
    dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
    num = -(a[:, 0] * d[:, 0] + a[:, 1] * d[:, 1])
    safe = dd > 0.0
    tau = np.zeros_like(dd)
    tau[safe] = np.clip(num[safe] / dd[safe], 0.0, 1.0)
    qx = a[:, 0] + tau * d[:, 0]
    qy = a[:, 1] + tau * d[:, 1]
    return np.hypot(qx, qy)


def _tri_slab_min_axis_distance(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, t_lo: float, t_hi: float) -> np.ndarray:
    """Exact minimum distance from the ``t`` axis (``u = v = 0``) to ``triangle ∩ {t_lo <= t <= t_hi}``.

    ``p0, p1, p2`` are ``(n, 3)`` vertex arrays in an orthonormal channel frame ``(u, v, t)``. The clipped triangle is a
    convex polygon whose boundary consists of the slab-clipped triangle edges plus the triangle's cross-sections on the
    planes ``t = t_lo`` / ``t = t_hi``; its projection contains the origin iff the axis line hits the triangle inside the
    slab. Basis-free (SO(3)-invariant about the axis): no sampling, no ray stencil. Returns ``+inf`` where empty.
    """
    n = int(p0.shape[0])
    best = np.full(n, np.inf, dtype=np.float64)
    if n == 0:
        return best
    verts = (p0, p1, p2)
    edges = ((0, 1), (1, 2), (2, 0))
    scale = max(1.0, abs(float(t_lo)), abs(float(t_hi)))
    flat_tol = 1e-15 * scale
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # (1) slab-clipped triangle edges
        for i, j in edges:
            a, b = verts[i], verts[j]
            ta, tb = a[:, 2], b[:, 2]
            dt = tb - ta
            flat = np.abs(dt) <= flat_tol
            dts = np.where(flat, 1.0, dt)
            s1 = (t_lo - ta) / dts
            s2 = (t_hi - ta) / dts
            lo = np.where(flat, 0.0, np.maximum(0.0, np.minimum(s1, s2)))
            hi = np.where(flat, 1.0, np.minimum(1.0, np.maximum(s1, s2)))
            valid = np.where(flat, (ta >= t_lo) & (ta <= t_hi), lo <= hi)
            if not np.any(valid):
                continue
            ab = b[:, :2] - a[:, :2]
            q0 = a[:, :2] + lo[:, None] * ab
            q1 = a[:, :2] + hi[:, None] * ab
            dist = _seg_origin_dist_2d(q0, q1)
            best = np.where(valid, np.minimum(best, dist), best)
        # (2) triangle cross-sections on the slab planes
        for c in (float(t_lo), float(t_hi)):
            pts: List[np.ndarray] = []
            oks: List[np.ndarray] = []
            for i, j in edges:
                a, b = verts[i], verts[j]
                ta, tb = a[:, 2], b[:, 2]
                dt = tb - ta
                nonflat = np.abs(dt) > flat_tol
                s = np.where(nonflat, (c - ta) / np.where(nonflat, dt, 1.0), -1.0)
                ok = nonflat & (s >= 0.0) & (s <= 1.0)
                s = np.where(ok, s, 0.0)
                pts.append(a[:, :2] + s[:, None] * (b[:, :2] - a[:, :2]))
                oks.append(ok)
            for ia, ib in edges:
                ok = oks[ia] & oks[ib]
                if np.any(ok):
                    dist = _seg_origin_dist_2d(pts[ia], pts[ib])
                    best = np.where(ok, np.minimum(best, dist), best)
            for ia in range(3):
                ok = oks[ia]
                if np.any(ok):
                    dist = np.hypot(pts[ia][:, 0], pts[ia][:, 1])
                    best = np.where(ok, np.minimum(best, dist), best)
        # (3) axis line piercing the triangle inside the slab (origin inside projected polygon)
        e1 = p1[:, :2] - p0[:, :2]
        e2 = p2[:, :2] - p0[:, :2]
        area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        nrm2 = (e1 * e1).sum(axis=1) + (e2 * e2).sum(axis=1)
        nondeg = np.abs(area) > 1e-14 * np.maximum(nrm2, 1e-300)
        area_s = np.where(nondeg, area, 1.0)
        wx = -p0[:, 0]
        wy = -p0[:, 1]
        l1 = (wx * e2[:, 1] - wy * e2[:, 0]) / area_s
        l2 = (e1[:, 0] * wy - e1[:, 1] * wx) / area_s
        l0 = 1.0 - l1 - l2
        btol = 1e-12
        inside = nondeg & (l0 >= -btol) & (l1 >= -btol) & (l2 >= -btol)
        th = l0 * p0[:, 2] + l1 * p1[:, 2] + l2 * p2[:, 2]
        hit = inside & (th >= t_lo) & (th <= t_hi)
        best = np.where(hit, 0.0, best)
    return best


_CH_RAY_RINGS = ((0.25, 8), (0.5, 16), (0.75, 24), (1.0, 32))  # báo cáo độ dày chặn (không dùng để quyết định)
_CH_LANDING_RINGS = ((1.0 / 3.0, 16), (2.0 / 3.0, 32), (1.0, 72))
_CH_MAX_T_SAMPLES = 4097


def _pts_in_chimney_lumen_2d(xy_pts: np.ndarray, segs: np.ndarray, margin_r: float) -> np.ndarray:
    """Exact 2D chimney-lumen membership (inside polygon OR within ``margin_r`` of boundary) for ``(M, 2)`` points."""
    a, b = segs[:, 0, :], segs[:, 1, :]
    ab = b - a
    ab2 = np.einsum("ij,ij->i", ab, ab)
    inv_ab2 = np.where(ab2 > 0.0, 1.0 / np.where(ab2 > 0.0, ab2, 1.0), 0.0)
    dy = b[:, 1] - a[:, 1]
    safe_dy = np.where(dy != 0.0, dy, 1.0)
    m_pts = int(xy_pts.shape[0])
    out = np.empty(m_pts, dtype=bool)
    r2_lim = max(float(margin_r), 0.0) ** 2
    chunk = max(1, 500_000 // max(1, int(segs.shape[0])))
    for s0 in range(0, m_pts, chunk):
        p = xy_pts[s0:s0 + chunk]
        pa = p[:, None, :] - a[None, :, :]
        t = np.clip(np.einsum("ijk,jk->ij", pa, ab) * inv_ab2[None, :], 0.0, 1.0)
        diff = pa - t[:, :, None] * ab[None, :, :]
        d2 = np.min(np.einsum("ijk,ijk->ij", diff, diff), axis=1)
        py = p[:, 1][:, None]
        cond = (a[None, :, 1] > py) != (b[None, :, 1] > py)
        xint = a[None, :, 0] + (py - a[None, :, 1]) * ab[None, :, 0] / safe_dy[None, :]
        inside = (np.sum(cond & (p[:, 0][:, None] < xint), axis=1) % 2) == 1
        out[s0:s0 + chunk] = inside | (d2 <= r2_lim)
    return out


def _verify_screw_channel_through_passage(
    verts_local: np.ndarray,
    faces: np.ndarray,
    *,
    ch_radius: float,
    ch_length: float,
    ch_center_local: np.ndarray,
    ch_dir_local: np.ndarray,
    socket_phi_gap: Optional[np.ndarray],
    socket_origin: np.ndarray,
    socket_spacing: float,
    tibase_verts_local: np.ndarray,
    tibase_gap_mm: float,
    tibase_top_z: float,
    chimney_top_z: float,
    channel_disjoint: bool,
    euler: int,
    tibase_faces_local: Optional[np.ndarray] = None,
    n_components: Optional[int] = None,
    ch_sides: Optional[int] = None,
) -> Dict[str, Any]:
    """Certify an unobstructed straight screwdriver passage from the Ti-base socket cavity to the coronal exterior.

    V2-130 (AUDIT_V2130 P1-1/P1-2). ``screw_channel_through=True`` only when ALL hold (fail closed otherwise):

    1. the channel is not disjoint from the crown;
    2. the full required clearance disk (radius ``r_clear``) lies inside the REAL Ti-base socket cavity at some level
       ``t_start`` along the channel axis (``phi_gap < 0`` on the SDF grid, or exact Ti-base mesh ray intervals; never a
       bounding-radius cylinder): unseated / half-offset / fringe-grazing / off-socket channels fail;
    3. EXACT triangle-cylinder test: no final-crown triangle meets the cylinder ``{u^2 + v^2 < r_clear^2,
       t_start <= t <= t_top}`` with ``t_top`` above the whole mesh (SO(3)-invariant about the axis; no ray stencil, no
       thickness tolerance): membranes of any thickness, sloped-cusp overhangs and inter-ring blocks fail;
    4. every reporting ray has a resolved crossing parity;
    5. topological genus >= 1 (``euler <= 2 * n_components - 2``): a sealed genus-0 crown cannot have a through hole.
    """
    reasons: List[str] = []
    s = float(socket_spacing)
    if not (math.isfinite(s) and s > 0.0):
        raise CrownTiBaseError("screw-channel QC: socket_spacing phải > 0")
    v_loc = np.asarray(verts_local, dtype=np.float64)
    f_loc = np.asarray(faces, dtype=np.int64)
    d_ch = np.asarray(ch_dir_local, dtype=np.float64)
    if float(d_ch[2]) < 0.0:
        d_ch = -d_ch
    R_ch = _rotation(d_ch)
    u_ch = R_ch[:, 0]
    v_ch = R_ch[:, 1]
    c_ch = np.asarray(ch_center_local, dtype=np.float64)

    rel = v_loc - c_ch[None, :]
    pu = rel @ u_ch
    pv = rel @ v_ch
    pt = rel @ d_ch
    u0, u1, u2 = pu[f_loc[:, 0]], pu[f_loc[:, 1]], pu[f_loc[:, 2]]
    v0, v1, v2 = pv[f_loc[:, 0]], pv[f_loc[:, 1]], pv[f_loc[:, 2]]
    t0, t1, t2 = pt[f_loc[:, 0]], pt[f_loc[:, 1]], pt[f_loc[:, 2]]
    umin = np.minimum(np.minimum(u0, u1), u2)
    umax = np.maximum(np.maximum(u0, u1), u2)
    vmin = np.minimum(np.minimum(v0, v1), v2)
    vmax = np.maximum(np.maximum(v0, v1), v2)
    tmin_f = np.minimum(np.minimum(t0, t1), t2)
    tmax_f = np.maximum(np.maximum(t0, t1), t2)
    t_mesh_min = float(np.min(pt))
    t_mesh_max = float(np.max(pt))

    # Required clearance radius: inscribed radius of the cut (polygonal on vtk_*), minus the iso-surface chord-sag
    # budget of the SDF grid. Quantization margin only (<< 1.5 s used before); never a blocking-thickness tolerance.
    r_nom = float(ch_radius) * (math.cos(math.pi / float(ch_sides)) if ch_sides else 1.0)
    tol_r = max(0.25 * s, 0.02 * r_nom, 1e-4)
    r_clear = r_nom - tol_r
    if not (r_clear > 0.0):
        reasons.append("clearance_radius_nonpositive")
        r_clear = max(r_nom * 0.5, 1e-6)

    # Topology (P1-2): a through hole needs genus >= 1.
    n_comp = int(n_components) if n_components is not None else int(count_components(f_loc, v_loc.shape[0]))
    genus_total = (2 * n_comp - int(euler)) // 2
    if int(euler) > 2 * n_comp - 2:
        reasons.append("genus_zero_no_through_hole")
    if channel_disjoint:
        reasons.append("channel_disjoint")

    # ---- (2) landing: full clearance disk inside the real Ti-base socket cavity -----------------------------------
    land_uv: List[Tuple[float, float]] = [(0.0, 0.0)]
    for frac, n_ang in _CH_LANDING_RINGS:
        rr = frac * r_clear
        for k in range(n_ang):
            ang = (2.0 * math.pi * k) / float(n_ang)
            land_uv.append((rr * math.cos(ang), rr * math.sin(ang)))
    land_uv_a = np.asarray(land_uv, dtype=np.float64)
    t_lo_s = t_mesh_min - s
    t_hi_s = t_mesh_max + s
    step = 0.25 * s
    n_t = int(math.ceil((t_hi_s - t_lo_s) / step)) + 1
    n_t = max(16, min(_CH_MAX_T_SAMPLES, n_t))
    ts = np.linspace(t_lo_s, t_hi_s, n_t)
    tb_v_a = np.asarray(tibase_verts_local, dtype=np.float64)
    tb_z_min = float(np.min(tb_v_a[:, 2])) - float(tibase_gap_mm)
    chimney_segs: Optional[np.ndarray] = None
    z_cut_ch = float(tibase_top_z) - 0.05
    if tibase_faces_local is not None:
        tf_l = np.asarray(tibase_faces_local, dtype=np.int64)
        if float(np.min(np.abs(tb_v_a[:, 2] - z_cut_ch))) < 1e-9:
            z_cut_ch += _Z_NUDGE
        if z_cut_ch > float(np.min(tb_v_a[:, 2])):
            _, segs_cand = _clip_below(tb_v_a[tf_l], z_cut_ch)
            if segs_cand.shape[0] > 0:
                chimney_segs = segs_cand

    base = c_ch[None, :] + land_uv_a[:, 0:1] * u_ch[None, :] + land_uv_a[:, 1:2] * v_ch[None, :]
    pts = base[None, :, :] + ts[:, None, None] * d_ch[None, None, :]
    flat_pts = pts.reshape(-1, 3)
    gap_eff = max(0.0, float(tibase_gap_mm) - 0.25 * s)
    z_sock_hi = float(chimney_top_z) + gap_eff

    in_sock: Optional[np.ndarray] = None
    method = "none"
    if socket_phi_gap is not None:
        method = "phi_gap"
        org = np.asarray(socket_origin, dtype=np.float64)
        shp = np.asarray(socket_phi_gap.shape, dtype=np.float64)
        idx = (flat_pts - org[None, :]) / s
        in_grid = np.all((idx >= 0.0) & (idx <= (shp - 1.0)[None, :]), axis=1)
        g_vals = _interp(socket_phi_gap, flat_pts, org, s)
        ok = in_grid & (g_vals < -0.25 * s) & (flat_pts[:, 2] >= tb_z_min) & (flat_pts[:, 2] <= z_sock_hi)
        if chimney_segs is not None:
            # Exclude wide basal emergence flanges outside the Ti-base chimney bore cross-section.
            ok = ok & _pts_in_chimney_lumen_2d(flat_pts[:, :2], chimney_segs, gap_eff)
        in_sock = ok.reshape(n_t, land_uv_a.shape[0])
    elif tibase_faces_local is not None:
        method = "tibase_mesh_intervals"
        tf_l = np.asarray(tibase_faces_local, dtype=np.int64)
        trel = tb_v_a - c_ch[None, :]
        qu, qv, qt = trel @ u_ch, trel @ v_ch, trel @ d_ch
        a0, a1, a2 = qu[tf_l[:, 0]], qu[tf_l[:, 1]], qu[tf_l[:, 2]]
        b0, b1, b2 = qv[tf_l[:, 0]], qv[tf_l[:, 1]], qv[tf_l[:, 2]]
        c0, c1, c2 = qt[tf_l[:, 0]], qt[tf_l[:, 1]], qt[tf_l[:, 2]]
        aumin, aumax = np.minimum(np.minimum(a0, a1), a2), np.maximum(np.maximum(a0, a1), a2)
        avmin, avmax = np.minimum(np.minimum(b0, b1), b2), np.maximum(np.maximum(b0, b1), b2)
        in_sock = np.zeros((n_t, land_uv_a.shape[0]), dtype=bool)
        for k_r, (ru, rv) in enumerate(land_uv):
            ivs_tb = _ray_solid_intervals_in_frame(a0, b0, c0, a1, b1, c1, a2, b2, c2, aumin, aumax, avmin, avmax,
                                                   ru, rv, max(r_clear, 0.01))
            if not ivs_tb:
                continue
            col = np.zeros(n_t, dtype=bool)
            for t_en, t_ex in ivs_tb:
                col |= (ts >= t_en) & (ts <= t_ex)
            in_sock[:, k_r] = col
        if chimney_segs is not None:
            in_lumen = _pts_in_chimney_lumen_2d(flat_pts[:, :2], chimney_segs, gap_eff).reshape(
                n_t, land_uv_a.shape[0]
            )
            pts_z = pts[:, :, 2]
            in_extruded = in_lumen & (pts_z >= z_cut_ch) & (pts_z <= z_sock_hi)
            in_sock = (in_sock & in_lumen) | in_extruded
    else:
        reasons.append("socket_unverifiable")

    half_l = 0.5 * float(ch_length)
    t_start: Optional[float] = None
    t_sock_any: Optional[float] = None
    if in_sock is not None:
        all_in = np.all(in_sock, axis=1)
        if np.any(all_in):
            t_sock_any = float(ts[int(np.flatnonzero(all_in)[-1])])
        in_reach = all_in & (ts >= -half_l - 1.5 * s) & (ts <= half_l + 1.5 * s)
        if np.any(in_reach):
            t_start = float(ts[int(np.flatnonzero(in_reach)[-1])])
        else:
            reasons.append("socket_not_reached")
    socket_connected = t_start is not None

    # ---- (3) exact triangle / clearance-cylinder intersection ---------------------------------------------------
    t_top = t_mesh_max + max(1.0, 10.0 * s)
    t_pass_lo = t_start if t_start is not None else (t_sock_any if t_sock_any is not None else t_mesh_min - s)
    r_report = r_nom + max(s, 0.25 * r_nom)
    dxb = np.maximum(np.maximum(umin, -umax), 0.0)
    dyb = np.maximum(np.maximum(vmin, -vmax), 0.0)
    cand = np.flatnonzero((tmax_f >= t_pass_lo) & (tmin_f <= t_top) & (np.hypot(dxb, dyb) < r_report))
    min_clear: Optional[float] = None
    n_intruding = 0
    if cand.size:
        P0 = np.stack([u0[cand], v0[cand], t0[cand]], axis=1)
        P1 = np.stack([u1[cand], v1[cand], t1[cand]], axis=1)
        P2 = np.stack([u2[cand], v2[cand], t2[cand]], axis=1)
        dist = _tri_slab_min_axis_distance(P0, P1, P2, t_pass_lo, t_top)
        finite = np.isfinite(dist)
        if np.any(finite):
            min_clear = float(np.min(dist[finite]))
            n_intruding = int(np.count_nonzero(dist < r_clear))
    obstructed = n_intruding > 0
    if obstructed:
        reasons.append("clearance_cylinder_obstructed")

    # ---- (4) dense reporting rays (blocking thickness) + parity fail-closed -------------------------------------
    ray_uv: List[Tuple[float, float]] = [(0.0, 0.0)]
    for frac, n_ang in _CH_RAY_RINGS:
        rr = frac * r_clear
        for k in range(n_ang):
            ang = (2.0 * math.pi * k) / float(n_ang)
            ray_uv.append((rr * math.cos(ang), rr * math.sin(ang)))
    jitter_scale = max(r_clear, 0.01)
    rays_blocked = 0
    max_blocking_mm = 0.0
    parity_unresolved = 0
    for ru, rv in ray_uv:
        ivs = _ray_solid_intervals_in_frame(u0, v0, t0, u1, v1, t1, u2, v2, t2, umin, umax, vmin, vmax, ru, rv,
                                            jitter_scale)
        if ivs is None:
            parity_unresolved += 1
            rays_blocked += 1
            continue
        blocked_len = 0.0
        for t_en, t_ex in ivs:
            seg_lo = max(t_en, t_pass_lo)
            if t_ex > seg_lo:
                blocked_len += t_ex - seg_lo
        if blocked_len > 1e-6:
            rays_blocked += 1
            max_blocking_mm = max(max_blocking_mm, blocked_len)
    if parity_unresolved:
        reasons.append("ray_parity_unresolved")
    if rays_blocked and not obstructed and socket_connected and not parity_unresolved:
        reasons.append("clearance_ray_obstructed")

    through_ok = not reasons
    intrusion = 0.0 if (min_clear is None or not obstructed) else max(0.0, r_nom - float(min_clear))
    return {
        "screw_channel_through": bool(through_ok),
        "screw_channel_blind": bool(not through_ok),
        "screw_channel_blocking_thickness_mm": float(max_blocking_mm),
        "screw_channel_disk_radius_checked_mm": float(r_clear),
        "screw_channel_disk_rays_blocked": int(rays_blocked),
        "screw_channel_disk_rays_total": int(len(ray_uv)),
        "screw_channel_socket_connected": bool(socket_connected),
        "screw_channel_clearance_radius_nominal_mm": float(r_nom),
        "screw_channel_min_clearance_radius_mm": min_clear,
        "screw_channel_intrusion_depth_mm": float(intrusion),
        "screw_channel_intruding_faces": int(n_intruding),
        "screw_channel_passage_t_start_mm": t_start,
        "screw_channel_genus": int(genus_total),
        "screw_channel_socket_method": method,
        "screw_channel_block_reasons": tuple(reasons),
        "screw_channel_method": "exact_triangle_cylinder_intersection(SO3-invariant)+socket_landing+genus>=1",
    }


# --------------------------------------------------------------------------------------------------
# V2-91 (BSP-M7-04/05): Ti-Base Axial Seating & Chimney Wall / Occlusal Cap Clearance QC
# --------------------------------------------------------------------------------------------------

_TB_V291_MAX_ITER_ROWS = 500_000
_TB_V291_N_SLICES = 21
_TB_V291_SEATING_TOL_MM = 1e-6
_TB_V291_MAX_GEOM_MAG_MM = 1e12

_TB_PHI_EMAIL_RE = re.compile(r"[\w.+-]+@(?P<dom>(?:[\w-]+\.)+[A-Za-z]{2,})(?![\w-])")
_TB_PHI_MASK_RES = (
    re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"),
    re.compile(r"(?<![0-9a-zA-Z])(?:0[xX])?[0-9a-fA-F]{32,}(?![0-9a-zA-Z])"),
    re.compile(
        r"(?<![0-9a-zA-Z])"
        r"(?!cccd\d{9,12})"
        r"(?!\d{9,12}cccd(?![0-9a-zA-Z]))"
        r"(?=[0-9]{0,15}[a-f])[0-9a-f]{16}(?![0-9a-zA-Z])"
    ),
    re.compile(r"(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"),
    re.compile(r"(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d)"),
    re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}[-./](?:0[1-9]|1[0-2])[-./](?:0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<![\d])\d{1,2}[-./]\d{1,2}[-./]\d{4}(?!\d)"),
)
_TB_PHI_SEP_NON_DOT = r"(?:\s*[-/]\s*|\s+)"
_TB_PHI_SEP_GROUP = r"(?:\s*[-./]\s*|\s+)"
_TB_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+[1-9]\d{7,14}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
_TB_PHI_PHONE_INTL_RES = (
    re.compile(r"(?<![\d.])\+\d{1,3}(?:\.\d{2,9}){2,4}(?!\d)(?!\.\d)"),
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _TB_PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
_TB_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _TB_PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _TB_PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_TB_PHI_ID_GROUPED_RE = re.compile(r"(?<![\d.])\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?(?!\d)(?!\.\d)")
_TB_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,12}(?!\d)(?!\.\d)")
_TB_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?:^|[^\w]|_)(?:"
    r"patient(?:[\s_-]*(?:name|id))?"
    r"|b[eệ]nh[\s_-]*nh[aâ]n"
    r"|h[oọ][\s_-]*(?:v[aà][\s_-]*)?t[eê]n"
    r"|ng[aà]y[\s_-]*sinh"
    r"|dob"
    r"|bn|mrn|cccd|cmnd|s[dđ]t"
    r")\s*[:=](?:\s*\S|\s*$)",
    re.IGNORECASE,
)
# Character classes prevent false positives in static portability path scanners.
_TB_PHI_USER_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc)[/][^\s\"']+"
    r"|(?<!\w)~[/\\][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:[\\/](?:Users|Documents|Desktop|Downloads|home|Temp|AppData|Program|Patients)[^\s\"']*"
    r"|(?<!\w)[A-Za-z]:[\\/][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:(?=$|[\s\"'])"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r")",
    re.IGNORECASE,
)
_TB_PHI_PATH_TOKEN_RE = re.compile(
    r"(?:[/\\]|(?<!\w)[A-Za-z]:|file:[/]{2,}|~[/\\])",
    re.IGNORECASE,
)
_TB_FORBIDDEN_LITERAL_RE = re.compile(
    r"\b(?:nan|inf|infinity|true|false|none|null)\b",
    re.IGNORECASE,
)
_TB_PHI_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_TB_PHI_COLON_SLASH_MAP: Dict[int, str] = {
    0x02D0: ":",
    0x02F8: ":",
    0x0589: ":",
    0x05C3: ":",
    0x1365: ":",
    0x1366: ":",
    0x1804: ":",
    0x205A: ":",
    0x205D: ":",
    0x2236: ":",
    0x2982: ":",
    0x2AF6: ":",
    0xA789: ":",
    0xFE13: ":",
    0xFE55: ":",
    0xFF1A: ":",
    0x2044: "/",
    0x2215: "/",
    0x29F8: "/",
    0x2216: "\\",
    0x29F5: "\\",
    0x29F9: "\\",
}
_TB_CONFUSABLE_MAP: Dict[int, int] = {
    **_GUARD_CONFUSABLE_MAP,
    **str.maketrans(
        {
            "\u019f": "O",
            "\u0250": "a",
            "\u0262": "G",
            "\u0274": "N",
            "\u028f": "Y",
            "\u1d00": "A",
            "\u1d04": "C",
            "\u1d05": "D",
            "\u1d07": "E",
            "\u1d0a": "J",
            "\u1d0b": "K",
            "\u1d0c": "L",
            "\u1d0d": "M",
            "\u1d0f": "O",
            "\u1d18": "P",
            "\u1d1b": "T",
            "\u1d1c": "U",
            "\u1d20": "V",
            "\u1d21": "W",
            "\u1d22": "Z",
        }
    ),
}


def _tb_looks_like_compact_ts(run: str) -> bool:
    if len(run) not in (10, 12, 14) or run[:2] not in ("19", "20"):
        return False
    month, day, hour = int(run[4:6]), int(run[6:8]), int(run[8:10])
    if not (1 <= month <= 12 and 1 <= day <= 31 and hour <= 23):
        return False
    if len(run) >= 12 and int(run[10:12]) > 59:
        return False
    if len(run) == 14 and int(run[12:14]) > 59:
        return False
    return True


_TB_EXTRA_DICOM_ALTS = "|".join(re.escape(t.lower()) for t in sorted(_GUARD_DICOM_TAGS))
_TB_PHI_COMPACT_RE = re.compile(
    r"(?:"
    + _TB_EXTRA_DICOM_ALTS
    + r"|patient|mrn|dob|birthdate|birthtime|dateofbirth|"
    r"fullname|firstname|lastname|givenname|familyname|surname|nationalid|passport|"
    r"accessionnumber|accessionnum|accession|studyid|studyinstanceuid|"
    r"seriesinstanceuid|sopinstanceuid|issuerofpatientid|"
    r"referringphysician|performingphysician|institutionname|medicalrecord|"
    r"operatorsname|operatorname|deviceserialnumber|"
    r"requestedprocedureid|scheduledprocedurestepid|performedprocedurestepid|"
    r"procedurestepid|scheduledprocedurestep|performedprocedurestep|admissionid|"
    r"ngaysinh|hovaten|hoten|benhnhan|tenbn|sobenhan|benhan|sohoso|"
    r"sodienthoai|dienthoai|diachi|cancuoc|chungminh|bhyt|"
    r"cccd|cmnd|sdt|ssn|phone|email|address|bn\d+)",
    re.ASCII,
)
_TB_PHI_DATE_RE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d{2}[-_./\s](?:0?[1-9]|1[0-2])[-_./\s](?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])[-_./\s](?:0?[1-9]|1[0-2])[-_./\s](?:19|20)\d{2})(?!\d)",
    re.ASCII,
)
_TB_DICOM_TAG_RE = re.compile(
    r"(?<![0-9])(?:0008|0010|0012|0018|0020|0028|0032|0038|0040|0042)[,:._\-/\s]{0,2}[0-9a-f]{4}(?![0-9a-f])",
    re.IGNORECASE | re.ASCII,
)
_TB_F06_COMPACT_RE = re.compile(
    r"(?:hounsfield|misch|lekholm|zarb|calibrated|bonedensity|matdoxuong|tytrongxuong|"
    r"giatrixam|giatridoxam|giatrianhxam|trungbinhxam|anhxam|dosangxam|"
    r"doxam|mucxam|mucdoxam|thangxam|thangdoxam|cuongdoxam|chisoxam|matdoxam|"
    r"matdodinhluong|donvihu|giatrihu|chisohu|"
    r"density[0-9]+|"
    r"(?:gray|grey)scale[0-9]*|(?:gray|grey)[0-9]+|[0-9]+(?:gray|grey)(?![a-z])|"
    r"(?:gray|grey)(?:value|val|mean|min|max|std|median|avg|score|raw)[0-9]*|"
    r"(?:hu|gv)(?:value|val|mean|min|max|std|median|avg|score|raw)[0-9]*|"
    r"(?:value|val|mean|min|max|std|median|avg|score|raw)(?:hu|gv)[0-9]*|"
    r"(?:hu|gv)[0-9]+|[0-9]+(?:hu|gv)(?![a-z]))",
    re.ASCII,
)
_TB_F06_FOLDED_RE = re.compile(
    r"(?:^|[^A-Za-z])(?:hu|gv)(?![A-Za-z])|h[-_.]+u(?![A-Za-z])"
    r"|(?:^|[^A-Za-z0-9])xam[-_.\s]*[0-9]+"
    r"|(?:^|[^A-Za-z0-9])d[-_.\s]*[1-5](?![A-Za-z0-9])|(?<![0-9])d[1-5](?![A-Za-z0-9])",
    re.IGNORECASE | re.ASCII,
)


def _tb_fold_unicode_digits(text: str) -> str:
    out: List[str] = []
    for ch in text:
        if not ch.isascii() and unicodedata.category(ch) == "Nd":
            out.append(str(unicodedata.decimal(ch)))
        else:
            out.append(ch)
    return "".join(out)


def _tb_fold_ascii(text: str) -> str:
    mapped = text.translate(_TB_CONFUSABLE_MAP).translate(_TB_PHI_COLON_SLASH_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfkc = "".join(ch for ch in nfkc if unicodedata.category(ch) not in ("Cf", "Mc", "Me"))
    nfkc = _tb_fold_unicode_digits(nfkc)
    nfkc = nfkc.translate(_TB_PHI_DASH_MAP).translate(_TB_PHI_COLON_SLASH_MAP).replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", nfkc)
    return "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me")).replace("đ", "d").replace("Đ", "D")


def _tb_phi_kind(text: str) -> Optional[str]:
    mapped = text.translate(_TB_CONFUSABLE_MAP).translate(_TB_PHI_COLON_SLASH_MAP)
    cleaned = unicodedata.normalize("NFKC", mapped)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    cleaned = _tb_fold_unicode_digits(cleaned)
    cleaned = cleaned.translate(_TB_PHI_DASH_MAP).translate(_TB_PHI_COLON_SLASH_MAP)
    if _TB_PHI_PATIENT_MARKER_RE.search(cleaned):
        return "patient_marker"
    ascii_folded = _tb_fold_ascii(text)
    compact = re.sub(r"[^A-Za-z0-9]+", "", ascii_folded).lower()
    if _TB_PHI_COMPACT_RE.search(compact):
        return "patient_marker"
    if _TB_DICOM_TAG_RE.search(ascii_folded):
        return "patient_marker"
    if _TB_PHI_DATE_RE.search(ascii_folded):
        return "birth_date"
    if re.search(r"\d{9,}", compact):
        return "national_id"
    if _TB_PHI_USER_PATH_RE.search(cleaned):
        return "user_path"
    if _TB_PHI_PATH_TOKEN_RE.search(cleaned):
        return "path_token"
    if _TB_PHI_EMAIL_RE.search(cleaned) or _TB_PHI_EMAIL_RE.search(ascii_folded):
        return "email"
    for rx in _TB_PHI_MASK_RES:
        cleaned = rx.sub(" ", cleaned)
    if any(rx.search(cleaned) for rx in _TB_PHI_PHONE_CONTIGUOUS_RES):
        return "phone"
    for rx in _TB_PHI_PHONE_INTL_RES:
        for m in rx.finditer(cleaned):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "phone"
    for rx in _TB_PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "phone"
    if _TB_PHI_ID_GROUPED_RE.search(cleaned):
        return "national_id"
    for m in _TB_PHI_ID_RUN_RE.finditer(cleaned):
        if not _tb_looks_like_compact_ts(m.group(0)):
            return "national_id"
    return None


def _tb_validate_clean_id(value: Any, field_name: str) -> str:
    if type(value) is not str:
        raise CrownTiBaseError(f"{field_name} must be an exact plain str")
    if not value.strip() or len(value) > 128:
        raise CrownTiBaseError(f"{field_name} must be a non-empty identifier (<= 128 chars)")
    if any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _GUARD_FORBIDDEN_CATS for ch in value):
        raise CrownTiBaseError(f"{field_name} contains disallowed control or format characters")
    if any(ch in value for ch in ('"', "'", "=")):
        raise CrownTiBaseError(f"{field_name} contains disallowed delimiter characters")
    phi_kind = _tb_phi_kind(value)
    if phi_kind is not None:
        raise CrownTiBaseError(f"{field_name} rejected: suspected PHI or file path ({phi_kind})")
    norm = unicodedata.normalize("NFKC", value.translate(_TB_CONFUSABLE_MAP))
    if any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _GUARD_FORBIDDEN_CATS for ch in norm):
        raise CrownTiBaseError(f"{field_name} contains disallowed control or format characters")
    if _TB_FORBIDDEN_LITERAL_RE.search(norm):
        raise CrownTiBaseError(f"{field_name} contains forbidden literal token")
    ascii_folded = _tb_fold_ascii(value)
    compact = re.sub(r"[^A-Za-z0-9]+", "", ascii_folded).lower()
    if _TB_F06_COMPACT_RE.search(compact) or _TB_F06_FOLDED_RE.search(ascii_folded):
        raise CrownTiBaseError(f"{field_name} rejected: disallowed quantitative bone density label")
    try:
        reject_quantitative_density(value, _path=field_name)
        reject_quantitative_density(ascii_folded, _path=field_name)
    except Exception:
        raise CrownTiBaseError(f"{field_name} rejected: disallowed quantitative bone density label") from None
    raw_nfkc = unicodedata.normalize("NFKC", value)
    raw_nfd = unicodedata.normalize("NFD", raw_nfkc)
    raw_folded = "".join(
        ch for ch in raw_nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me")
    ).replace("đ", "d").replace("Đ", "D")
    if (
        _guard_has_non_latin_letter(value)
        or _guard_has_non_latin_letter(raw_nfkc)
        or any(unicodedata.category(ch).startswith("L") and not ch.isascii() for ch in raw_folded)
    ):
        raise CrownTiBaseError(f"{field_name} rejected: disallowed non-ASCII Unicode letter or homoglyph")
    if any(unicodedata.category(ch) == "Nd" and not ch.isascii() for ch in value) or any(
        unicodedata.category(ch).startswith("N") and not ch.isascii() for ch in raw_nfkc
    ):
        raise CrownTiBaseError(f"{field_name} rejected: disallowed non-ASCII Unicode digit or numeric character")
    if any(ord(ch) in _TB_PHI_COLON_SLASH_MAP for ch in value) or any(
        ord(ch) in _TB_PHI_COLON_SLASH_MAP for ch in raw_nfkc
    ):
        raise CrownTiBaseError(f"{field_name} rejected: disallowed Unicode delimiter homoglyph")
    try:
        _guard_validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PhiF06GuardError:
        raise CrownTiBaseError(f"{field_name} rejected: suspected PHI, path, or disallowed label") from None
    return value


def _tb_strict_real(
    value: Any,
    label: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise CrownTiBaseError(f"{label} must be a finite real number, not bool")
    if isinstance(value, (complex, np.complexfloating, str, bytes, bytearray)):
        raise CrownTiBaseError(f"{label} must be a finite real number")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise CrownTiBaseError(f"{label} must be a finite real number")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownTiBaseError(f"{label} is out of finite float range") from exc
    if not math.isfinite(out):
        raise CrownTiBaseError(f"{label} must be finite")
    if not allow_negative and out < 0.0:
        raise CrownTiBaseError(f"{label} must be non-negative")
    if not allow_zero and out == 0.0:
        raise CrownTiBaseError(f"{label} must be strictly positive")
    return out


def _tb_validate_vec3(raw: Any, label: str) -> np.ndarray:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, _AbcMapping, set, frozenset)):
        raise CrownTiBaseError(f"{label} must be a 3-element finite real vector")
    if isinstance(raw, np.ndarray):
        if raw.dtype.kind == "b" or np.iscomplexobj(raw):
            raise CrownTiBaseError(f"{label} must not contain bool or complex values")
        if raw.ndim != 1 or raw.shape != (3,):
            raise CrownTiBaseError(f"{label} must have shape (3,)")
        if raw.dtype.kind == "O":
            vals = [_tb_strict_real(raw[i], f"{label}[{i}]", allow_zero=True, allow_negative=True) for i in range(3)]
            return np.array(vals, dtype=np.float64)
        if raw.dtype.kind not in ("f", "i", "u"):
            raise CrownTiBaseError(f"{label} must have real numeric dtype")
        arr = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise CrownTiBaseError(f"{label} must contain finite numbers")
        return arr.copy()
    if not isinstance(raw, _AbcIterable):
        raise CrownTiBaseError(f"{label} must be a 3-element iterable")
    vals: List[float] = []
    for item in raw:
        if len(vals) >= 3:
            raise CrownTiBaseError(f"{label} must have exactly 3 elements")
        vals.append(_tb_strict_real(item, f"{label}[{len(vals)}]", allow_zero=True, allow_negative=True))
    if len(vals) != 3:
        raise CrownTiBaseError(f"{label} must have exactly 3 elements")
    return np.array(vals, dtype=np.float64)


def _tb_validate_closed_crown_mesh(raw_v: Any, raw_f: Any) -> Tuple[np.ndarray, np.ndarray]:
    for arr_raw, sub in ((raw_v, "vertices"), (raw_f, "faces")):
        if arr_raw is None or isinstance(
            arr_raw, (bool, np.bool_, str, bytes, bytearray, _AbcMapping, set, frozenset)
        ):
            raise CrownTiBaseError(f"crown {sub} must be a 2D numeric array or sequence of triples")

    if isinstance(raw_v, np.ndarray):
        if raw_v.dtype.kind == "b" or np.iscomplexobj(raw_v):
            raise CrownTiBaseError("crown vertices must not contain bool or complex values")
        if raw_v.ndim != 2 or raw_v.shape[1] != 3 or raw_v.shape[0] < 4:
            raise CrownTiBaseError("crown vertices must have shape (N >= 4, 3)")
        if raw_v.dtype.kind == "O":
            if raw_v.shape[0] > _TB_V291_MAX_ITER_ROWS:
                raise CrownTiBaseError("crown object vertex array exceeds bound")
            rows_v = [
                [
                    _tb_strict_real(raw_v[i, j], f"crown.vertices[{i},{j}]", allow_zero=True, allow_negative=True)
                    for j in range(3)
                ]
                for i in range(raw_v.shape[0])
            ]
            verts = np.asarray(rows_v, dtype=np.float64)
        elif raw_v.dtype.kind in ("f", "i", "u"):
            verts = np.asarray(raw_v, dtype=np.float64)
            if not np.all(np.isfinite(verts)):
                raise CrownTiBaseError("crown vertices must be finite")
            verts = verts.copy()
        else:
            raise CrownTiBaseError("crown vertices have unsupported dtype")
    else:
        if not isinstance(raw_v, _AbcIterable):
            raise CrownTiBaseError("crown vertices must be iterable")
        rows_v_list: List[np.ndarray] = []
        for idx, row in enumerate(raw_v):
            if idx >= _TB_V291_MAX_ITER_ROWS:
                raise CrownTiBaseError("crown vertices iterable exceeds safety bound")
            rows_v_list.append(_tb_validate_vec3(row, f"crown.vertices[{idx}]"))
        if len(rows_v_list) < 4:
            raise CrownTiBaseError("crown requires at least 4 vertices")
        verts = np.vstack(rows_v_list).astype(np.float64, copy=False)

    n_verts = int(verts.shape[0])

    def _strict_idx(x: Any, where: str) -> int:
        if isinstance(x, (bool, np.bool_)):
            raise CrownTiBaseError(f"{where} must be an integer index, not bool")
        if not isinstance(x, (int, np.integer)):
            raise CrownTiBaseError(f"{where} must be an integer vertex index")
        try:
            iv = int(x)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CrownTiBaseError(f"{where} invalid integer index") from exc
        if iv < 0 or iv >= n_verts:
            raise CrownTiBaseError(f"{where} vertex index out of range")
        return iv

    if isinstance(raw_f, np.ndarray):
        if raw_f.dtype.kind == "b" or np.iscomplexobj(raw_f):
            raise CrownTiBaseError("crown faces must not contain bool or complex values")
        if raw_f.ndim != 2 or raw_f.shape[1] != 3 or raw_f.shape[0] < 4:
            raise CrownTiBaseError("crown faces must have shape (M >= 4, 3)")
        if raw_f.dtype.kind == "O":
            if raw_f.shape[0] > _TB_V291_MAX_ITER_ROWS * 2:
                raise CrownTiBaseError("crown object face array exceeds bound")
            rows_f = [
                [_strict_idx(raw_f[i, j], f"crown.faces[{i},{j}]") for j in range(3)]
                for i in range(raw_f.shape[0])
            ]
            faces = np.asarray(rows_f, dtype=np.int64)
        elif raw_f.dtype.kind in ("i", "u"):
            if int(raw_f.min()) < 0 or int(raw_f.max()) >= n_verts:
                raise CrownTiBaseError("crown face indices out of range")
            faces = np.asarray(raw_f, dtype=np.int64).copy()
        else:
            raise CrownTiBaseError("crown faces must have integer dtype")
    else:
        if not isinstance(raw_f, _AbcIterable):
            raise CrownTiBaseError("crown faces must be iterable")
        rows_f_list: List[Tuple[int, int, int]] = []
        for idx, row in enumerate(raw_f):
            if idx >= _TB_V291_MAX_ITER_ROWS * 2:
                raise CrownTiBaseError("crown faces iterable exceeds safety bound")
            if row is None or isinstance(
                row, (bool, np.bool_, str, bytes, bytearray, _AbcMapping, set, frozenset)
            ):
                raise CrownTiBaseError(f"crown.faces[{idx}] must be a 3-index triple")
            if isinstance(row, np.ndarray):
                if row.dtype.kind == "b" or np.iscomplexobj(row) or row.ndim != 1 or row.shape != (3,):
                    raise CrownTiBaseError(f"crown.faces[{idx}] must have 3 integer indices")
                triple = tuple(_strict_idx(row[j], f"crown.faces[{idx},{j}]") for j in range(3))
            elif isinstance(row, _AbcIterable):
                items_f: List[int] = []
                for elem in row:
                    if len(items_f) >= 3:
                        raise CrownTiBaseError(f"crown.faces[{idx}] must have exactly 3 indices")
                    items_f.append(_strict_idx(elem, f"crown.faces[{idx},{len(items_f)}]"))
                if len(items_f) != 3:
                    raise CrownTiBaseError(f"crown.faces[{idx}] must have exactly 3 indices")
                triple = (items_f[0], items_f[1], items_f[2])
            else:
                raise CrownTiBaseError(f"crown.faces[{idx}] must be iterable")
            rows_f_list.append(triple)
        if len(rows_f_list) < 4:
            raise CrownTiBaseError("crown requires at least 4 faces")
        faces = np.asarray(rows_f_list, dtype=np.int64)

    if np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])):
        raise CrownTiBaseError("crown contains index-degenerate triangles")

    with np.errstate(over="ignore", invalid="ignore"):
        e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
        e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
        cross = np.cross(e1, e2)
        if not (np.all(np.isfinite(e1)) and np.all(np.isfinite(e2)) and np.all(np.isfinite(cross))):
            raise CrownTiBaseError("crown triangle geometry overflows finite float64 range")
        area2 = np.linalg.norm(cross, axis=1)
        if not np.all(np.isfinite(area2)) or float(np.max(area2)) <= 1e-18:
            raise CrownTiBaseError("crown has degenerate zero-area geometry")

    try:
        v_centered = verts - np.mean(verts, axis=0, keepdims=True)
        if not np.all(np.isfinite(v_centered)):
            raise CrownTiBaseError("crown centered coordinates overflow")
        report = mesh_topology_report(v_centered, faces)
    except CrownTiBaseError:
        raise
    except Exception as exc:
        raise CrownTiBaseError("crown failed topology validation") from exc
    if (
        not report.is_closed_manifold
        or report.n_index_degenerate_faces != 0
        or report.signed_volume is None
        or not math.isfinite(report.signed_volume)
        or report.signed_volume <= 0.0
    ):
        raise CrownTiBaseError("crown must be a closed outward-oriented manifold mesh with positive volume")
    return verts, faces


def _tb_point_in_loop_2d(p_xy: np.ndarray, q_xy: np.ndarray, px: float, py: float) -> bool:
    ax = p_xy[:, 0] - px
    ay = p_xy[:, 1] - py
    bx = q_xy[:, 0] - px
    by = q_xy[:, 1] - py
    crosses = (ay > 0.0) != (by > 0.0)
    det = ax * by - bx * ay
    return bool(np.count_nonzero(crosses & (det * (by - ay) > 0.0)) % 2 == 1)


def _tb_min_dist_origin_segments_2d_info(
    p_xy: np.ndarray,
    q_xy: np.ndarray,
) -> Tuple[float, np.ndarray, int]:
    d = q_xy - p_xy
    with np.errstate(over="ignore", invalid="ignore"):
        dd = np.sum(d * d, axis=1)
        safe = dd > 1e-24
        t = np.where(safe, np.clip(-np.sum(p_xy * d, axis=1) / np.where(safe, dd, 1.0), 0.0, 1.0), 0.0)
        proj = p_xy + t[:, None] * d
        dists = np.linalg.norm(proj, axis=1)
    if not np.all(np.isfinite(dists)):
        raise CrownTiBaseError("Non-finite 2D segment distance")
    idx = int(np.argmin(dists))
    return float(dists[idx]), proj[idx].copy(), idx


def _tb_min_dist_origin_segments_2d(p_xy: np.ndarray, q_xy: np.ndarray) -> float:
    dist, _, _ = _tb_min_dist_origin_segments_2d_info(p_xy, q_xy)
    return dist


def _tb_outer_radial_hit_at_az(
    s_level: float,
    r_hat: np.ndarray,
    s_verts: np.ndarray,
    r_vecs: np.ndarray,
    faces: np.ndarray,
    axis: np.ndarray,
) -> Optional[float]:
    """Exact maximum radial crossing r > 0 along horizontal ray +r_hat at axial height s_level."""
    s_tri = s_verts[faces]
    active = faces[(s_tri.min(axis=1) < s_level) & (s_tri.max(axis=1) >= s_level)]
    if active.shape[0] == 0:
        return None
    before = s_verts[active] < s_level
    after = np.roll(before, -1, axis=1)
    t_hat = np.cross(axis, r_hat)

    def _cross_pts(mask: np.ndarray, reverse: bool) -> np.ndarray:
        i, j = np.nonzero(mask)
        low, high = active[i, j], active[i, (j + 1) % 3]
        if reverse:
            low, high = high, low
        s_a, s_b = s_verts[low], s_verts[high]
        denom = s_b - s_a
        t = (s_level - s_a) / denom
        return r_vecs[low] + t[:, None] * (r_vecs[high] - r_vecs[low])

    p3 = _cross_pts(before & ~after, False)
    q3 = _cross_pts(~before & after, True)
    if p3.shape[0] == 0 or p3.shape[0] != q3.shape[0]:
        return None

    up = p3 @ r_hat
    wp = p3 @ t_hat
    uq = q3 @ r_hat
    wq = q3 @ t_hat

    # Segments straddling w = 0 along ray +r_hat (u > 0).
    tol_w = 1e-11
    straddle = ((wp <= tol_w) & (wq >= -tol_w)) | ((wq <= tol_w) & (wp >= -tol_w))
    if not np.any(straddle):
        return None
    up_s, wp_s = up[straddle], wp[straddle]
    uq_s, wq_s = uq[straddle], wq[straddle]
    dw = wq_s - wp_s
    non_col = np.abs(dw) > 1e-14
    t_hit = np.where(non_col, np.clip(-wp_s / np.where(non_col, dw, 1.0), 0.0, 1.0), 0.5)
    u_hits = np.where(non_col, up_s + t_hit * (uq_s - up_s), np.maximum(up_s, uq_s))
    pos_hits = u_hits[np.isfinite(u_hits) & (u_hits > 0.0)]
    if pos_hits.size == 0:
        return None
    return float(np.max(pos_hits))


def _tb_hole_interior_point_in_disk(
    hole: Dict[str, Any],
    ch_rad: float,
) -> Optional[Tuple[float, float]]:
    """Return a 2D point (x, y) strictly inside both hole_loop and disk r <= ch_rad, if any."""
    p_xy = hole["p"]
    q_xy = hole["q"]
    if _tb_point_in_loop_2d(p_xy, q_xy, 0.0, 0.0):
        return (0.0, 0.0)
    d_min, p_near, seg_idx = _tb_min_dist_origin_segments_2d_info(p_xy, q_xy)
    if d_min > ch_rad + 1e-9:
        return None
    hx, hy = hole["centroid_xy"]
    if math.hypot(hx, hy) <= ch_rad and _tb_point_in_loop_2d(p_xy, q_xy, hx, hy):
        return (hx, hy)

    # Walk slightly inward from p_near along left normal of hole edge (CCW in (e1, e2)) and toward centroid.
    seg_d = q_xy[seg_idx] - p_xy[seg_idx]
    seg_len = float(np.linalg.norm(seg_d))
    c_vec = np.array([hx, hy], dtype=np.float64) - p_near
    c_norm = float(np.linalg.norm(c_vec))
    dirs: List[np.ndarray] = []
    if seg_len > 1e-12:
        # Hole loops have area_out < 0 -> CCW in (e1, e2), so interior lies to the left (-dy, dx).
        dirs.append(np.array([-seg_d[1] / seg_len, seg_d[0] / seg_len], dtype=np.float64))
        dirs.append(np.array([seg_d[1] / seg_len, -seg_d[0] / seg_len], dtype=np.float64))
    if c_norm > 1e-12:
        dirs.append(c_vec / c_norm)

    base_pts = [p_near, 0.5 * (p_xy[seg_idx] + q_xy[seg_idx])]
    for base in base_pts:
        for direction in dirs:
            for step in (1e-4, 1e-3, 1e-2, 5e-2, 0.15):
                cand = base + step * direction
                cx, cy = float(cand[0]), float(cand[1])
                if math.hypot(cx, cy) <= ch_rad + 1e-9 and _tb_point_in_loop_2d(p_xy, q_xy, cx, cy):
                    return (cx, cy)
    # Fallback: if hole touches the disk boundary right at p_near
    nx, ny = float(p_near[0]), float(p_near[1])
    if math.hypot(nx, ny) <= ch_rad + 1e-9:
        return (nx, ny)
    return None


def _tb_outer_exterior_probes_in_disk(
    outer_loop: Dict[str, Any],
    ch_rad: float,
) -> List[Tuple[float, float]]:
    """Basis-free exterior probe points shifted outward from outer_loop segments inside r < ch_rad.

    In `_tb_slice_horizontal_loops`, outer loops have area_out > 0 (CW directed p -> q in (e1, e2)),
    so the 2D exterior lies to the LEFT (-dy, +dx) of each segment. Catches narrow open-side vertical
    notches/slots SE(3)-invariantly without any azimuthal polar grid.
    """
    p_xy = outer_loop["p"]
    q_xy = outer_loop["q"]
    d = q_xy - p_xy
    with np.errstate(over="ignore", invalid="ignore"):
        dd = np.sum(d * d, axis=1)
        safe = dd > 1e-24
        t = np.where(safe, np.clip(-np.sum(p_xy * d, axis=1) / np.where(safe, dd, 1.0), 0.0, 1.0), 0.0)
        proj = p_xy + t[:, None] * d
        dists = np.linalg.norm(proj, axis=1)
    if not np.all(np.isfinite(dists)):
        raise CrownTiBaseError("Non-finite outer loop distance")

    intruding = np.flatnonzero(dists < ch_rad - 1e-7)
    if intruding.size == 0:
        return []

    probes: List[Tuple[float, float]] = []
    for seg_idx in intruding.tolist():
        seg_d = d[seg_idx]
        seg_len = float(np.linalg.norm(seg_d))
        if seg_len <= 1e-12:
            continue
        # Outward unit normal for CW outer loop is left normal (-dy, dx) / len.
        n_out = np.array([-seg_d[1] / seg_len, seg_d[0] / seg_len], dtype=np.float64)
        p_proj = proj[seg_idx]
        base_cands = [p_proj]
        mid_pt = 0.5 * (p_xy[seg_idx] + q_xy[seg_idx])
        if float(np.linalg.norm(mid_pt)) < ch_rad - 1e-7 and float(np.linalg.norm(mid_pt - p_proj)) > 1e-4:
            base_cands.append(mid_pt)
        if (
            float(np.linalg.norm(p_xy[seg_idx])) < ch_rad - 1e-7
            and float(np.linalg.norm(p_xy[seg_idx] - p_proj)) > 1e-4
            and float(np.linalg.norm(p_xy[seg_idx] - mid_pt)) > 1e-4
        ):
            base_cands.append(p_xy[seg_idx])

        for base in base_cands:
            b_norm = float(np.linalg.norm(base))
            margin = ch_rad - b_norm
            if margin <= 1e-7:
                continue
            for step_raw in (1e-4, 1e-5, 1e-6):
                step = min(step_raw, 0.25 * margin)
                if step <= 1e-9:
                    continue
                cand = base + step * n_out
                cx, cy = float(cand[0]), float(cand[1])
                if math.hypot(cx, cy) <= ch_rad - 1e-7 and not _tb_point_in_loop_2d(p_xy, q_xy, cx, cy):
                    probes.append((cx, cy))
                    break
    return probes


def _tb_socket_connects_to_exterior_above(
    s_verts: np.ndarray,
    r_xy_verts: np.ndarray,
    faces: np.ndarray,
    ch_rad: float,
    ch_h: float,
    s_crown_min: float,
    s_crown_max: float,
    dn_idx: np.ndarray,
    dn_r0: np.ndarray,
    dn_r1: np.ndarray,
    dn_r2: np.ndarray,
    dn_s0: np.ndarray,
    dn_s1: np.ndarray,
    dn_s2: np.ndarray,
    up_r0: np.ndarray,
    up_r1: np.ndarray,
    up_r2: np.ndarray,
    up_s0: np.ndarray,
    up_s1: np.ndarray,
    up_s2: np.ndarray,
    up_area2: np.ndarray,
    up_xmin: np.ndarray,
    up_xmax: np.ndarray,
    up_ymin: np.ndarray,
    up_ymax: np.ndarray,
    dn_area2: np.ndarray,
    dn_xmin: np.ndarray,
    dn_xmax: np.ndarray,
    dn_ymin: np.ndarray,
    dn_ymax: np.ndarray,
    axis: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    tol_s: float,
) -> bool:
    """Exact O(F) SE(3)-invariant topological BFS in s > s_cut detecting open screw-access channels.

    On any sealed carved crown (no through-channel), the inner intaglio socket above s_cut is
    topologically disconnected from the exterior crown shell (they meet only at the cervical rim
    below s_cut). Any open straight/angled/counterbored ASC or open-side slot piercing from the
    Ti-base socket to the crown exterior forms a continuous triangle-edge path in s > s_cut.
    """
    s_cut = ch_h - 1e-4 * ch_h
    if s_crown_min >= s_cut or s_crown_max <= ch_h + 1e-7:
        return False

    sliced = _tb_slice_horizontal_loops(s_verts, r_xy_verts, faces, float(s_cut))
    if sliced is None:
        return False
    cut_outer, cut_holes = sliced
    cut_outer_enc = [lp for lp in cut_outer if _tb_point_in_loop_2d(lp["p"], lp["q"], 0.0, 0.0)]
    if not cut_outer_enc:
        return False
    outer_ring_cut = max(cut_outer_enc, key=lambda rec: rec["area_out"])

    s_tri_max = s_verts[faces].max(axis=1)
    above_mask = s_tri_max > s_cut
    above_faces = np.flatnonzero(above_mask)
    if above_faces.size == 0:
        return False
    above_set = set(above_faces.tolist())

    # Outer exterior target faces in s > s_cut: outer shell at s_cut + crown occlusal crest.
    outer_targets = {f for f in outer_ring_cut["face_indices"] if f in above_set}
    top_faces = np.flatnonzero(above_mask & (s_tri_max >= s_crown_max - 1e-4))
    outer_targets.update(top_faces.tolist())
    if not outer_targets:
        return False

    # Inner Ti-base socket seed faces in s > s_cut:
    # (1) Inner socket wall faces crossing s_cut inside outer_ring_cut around the chimney.
    seed_faces: set = set()
    socket_holes: List[Dict[str, Any]] = []
    for hl in cut_holes:
        hx0, hy0 = float(hl["p"][0, 0]), float(hl["p"][0, 1])
        if not _tb_point_in_loop_2d(outer_ring_cut["p"], outer_ring_cut["q"], hx0, hy0):
            continue
        if _tb_point_in_loop_2d(hl["p"], hl["q"], 0.0, 0.0) or _tb_min_dist_origin_segments_2d(hl["p"], hl["q"]) <= ch_rad + 0.5:
            socket_holes.append(hl)
            for f_id in hl["face_indices"]:
                if f_id in above_set:
                    seed_faces.add(f_id)

    # (2) Downward-facing internal cavity roof faces strictly inside outer_ring_cut (and inside
    #     socket_holes when present, excluding exterior emergence flares!) above s_cut with zero
    #     solid interval beneath s_mid down to s_lo.
    s_lo = 1e-6 * ch_h
    cav_r_lim = ch_rad + 0.25
    for k_d in range(len(dn_idx)):
        f_id = int(dn_idx[k_d])
        if f_id not in above_set or f_id in seed_faces or f_id in outer_targets:
            continue
        s_mid = (float(dn_s0[k_d]) + float(dn_s1[k_d]) + float(dn_s2[k_d])) / 3.0
        if s_mid <= s_cut:
            continue
        r_mid = (dn_r0[k_d] + dn_r1[k_d] + dn_r2[k_d]) / 3.0
        r_mid_norm = float(np.linalg.norm(r_mid))
        if r_mid_norm > cav_r_lim:
            continue
        rx = float(np.dot(r_mid, e1))
        ry = float(np.dot(r_mid, e2))
        if not _tb_point_in_loop_2d(outer_ring_cut["p"], outer_ring_cut["q"], rx, ry):
            continue
        if socket_holes and not any(_tb_point_in_loop_2d(hl["p"], hl["q"], rx, ry) for hl in socket_holes):
            continue
        if not socket_holes and r_mid_norm > ch_rad + 1e-6:
            continue
        ivs = _tb_vertical_solid_intervals(
            r_mid, rx, ry,
            up_r0, up_r1, up_r2, up_s0, up_s1, up_s2, up_area2, up_xmin, up_xmax, up_ymin, up_ymax,
            dn_r0, dn_r1, dn_r2, dn_s0, dn_s1, dn_s2, dn_area2, dn_xmin, dn_xmax, dn_ymin, dn_ymax,
            axis, tol_s,
        )
        has_solid_below = any(s_en < s_mid - tol_s and s_ex > s_lo for s_en, s_ex in ivs)
        if not has_solid_below:
            seed_faces.add(f_id)

    if not seed_faces:
        return False
    if seed_faces & outer_targets:
        return True

    # Build O(F) undirected edge adjacency over faces in s > s_cut, keeping only shared edges
    # whose endpoints satisfy max(s_u, s_v) > s_cut (severs the cervical bottom rim cleanly).
    edge_to_faces: Dict[Tuple[int, int], List[int]] = {}
    for f_id in above_faces.tolist():
        i0, i1, i2 = int(faces[f_id, 0]), int(faces[f_id, 1]), int(faces[f_id, 2])
        s0, s1, s2 = float(s_verts[i0]), float(s_verts[i1]), float(s_verts[i2])
        for (u, su), (v, sv) in (((i0, s0), (i1, s1)), ((i1, s1), (i2, s2)), ((i2, s2), (i0, s0))):
            if max(su, sv) <= s_cut:
                continue
            key = (u, v) if u < v else (v, u)
            lst = edge_to_faces.get(key)
            if lst is None:
                edge_to_faces[key] = [f_id]
            else:
                lst.append(f_id)

    adj: Dict[int, List[int]] = {}
    for flist in edge_to_faces.values():
        if len(flist) < 2:
            continue
        for idx_a in range(len(flist)):
            fa = flist[idx_a]
            nbrs_a = adj.setdefault(fa, [])
            for idx_b in range(len(flist)):
                if idx_a != idx_b:
                    nbrs_a.append(flist[idx_b])

    visited = set(seed_faces)
    queue = _deque(seed_faces)
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt in outer_targets:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def _tb_vertical_solid_intervals(
    r_cand: np.ndarray,
    rx: float,
    ry: float,
    up_r0: np.ndarray,
    up_r1: np.ndarray,
    up_r2: np.ndarray,
    up_s0: np.ndarray,
    up_s1: np.ndarray,
    up_s2: np.ndarray,
    up_area2: np.ndarray,
    up_xmin: np.ndarray,
    up_xmax: np.ndarray,
    up_ymin: np.ndarray,
    up_ymax: np.ndarray,
    dn_r0: np.ndarray,
    dn_r1: np.ndarray,
    dn_r2: np.ndarray,
    dn_s0: np.ndarray,
    dn_s1: np.ndarray,
    dn_s2: np.ndarray,
    dn_area2: np.ndarray,
    dn_xmin: np.ndarray,
    dn_xmax: np.ndarray,
    dn_ymin: np.ndarray,
    dn_ymax: np.ndarray,
    axis: np.ndarray,
    tol_s: float,
) -> List[Tuple[float, float]]:
    """Exact 1D solid intervals [(s_enter, s_exit), ...] along vertical line at r_cand.

    Uses a strict superset 2D AABB prefilter in (e1, e2) followed by exact basis-free 3D
    barycentric intersection on the matching subset (bit-for-bit identical, >100x faster on dense meshes).
    """
    def _hits(
        r0: np.ndarray,
        r1: np.ndarray,
        r2: np.ndarray,
        s0: np.ndarray,
        s1: np.ndarray,
        s2: np.ndarray,
        area2: np.ndarray,
        xmin: np.ndarray,
        xmax: np.ndarray,
        ymin: np.ndarray,
        ymax: np.ndarray,
        sign_dir: float,
    ) -> List[float]:
        if r0.shape[0] == 0:
            return []
        cand_idx = np.flatnonzero((xmin <= rx) & (xmax >= rx) & (ymin <= ry) & (ymax >= ry))
        if cand_idx.size == 0:
            return []
        cr0 = r0[cand_idx]
        cr1 = r1[cand_idx]
        cr2 = r2[cand_idx]
        c_area2 = area2[cand_idx]
        w0 = (np.einsum("ij,j->i", np.cross(cr1 - r_cand[None, :], cr2 - r_cand[None, :]), axis) * sign_dir) / c_area2
        w1 = (np.einsum("ij,j->i", np.cross(cr2 - r_cand[None, :], cr0 - r_cand[None, :]), axis) * sign_dir) / c_area2
        w2 = 1.0 - w0 - w1
        hit = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not np.any(hit):
            return []
        h_idx = cand_idx[hit]
        cs0 = s0[h_idx]
        vals = cs0 + w1[hit] * (s1[h_idx] - cs0) + w2[hit] * (s2[h_idx] - cs0)
        if not np.all(np.isfinite(vals)):
            raise CrownTiBaseError("Non-finite vertical solid ray intersection")
        vals = np.sort(vals)
        # Deduplicate coincident shared-vertex / shared-edge fan hits within tol_s.
        clustered: List[float] = [float(vals[0])]
        for v in vals[1:]:
            fv = float(v)
            if fv - clustered[-1] > tol_s:
                clustered.append(fv)
        return clustered

    exits = _hits(up_r0, up_r1, up_r2, up_s0, up_s1, up_s2, up_area2, up_xmin, up_xmax, up_ymin, up_ymax, 1.0)
    enters = _hits(dn_r0, dn_r1, dn_r2, dn_s0, dn_s1, dn_s2, dn_area2, dn_xmin, dn_xmax, dn_ymin, dn_ymax, -1.0)
    if not exits and not enters:
        return []

    events: List[Tuple[float, int]] = [(s, -1) for s in enters] + [(s, 1) for s in exits]
    events.sort(key=lambda item: (item[0], item[1]))

    intervals: List[Tuple[float, float]] = []
    in_solid = False
    cur_enter = 0.0
    for s_val, ev in events:
        if ev == -1:
            if not in_solid:
                in_solid = True
                cur_enter = s_val
        else:
            if in_solid:
                if s_val >= cur_enter - tol_s:
                    intervals.append((cur_enter, max(cur_enter, s_val)))
                in_solid = False
    return intervals


def _tb_occlusal_cap_from_intervals(
    intervals: List[Tuple[float, float]],
    ch_h: float,
) -> Tuple[bool, Optional[float]]:
    """Evaluate occlusal cap coverage & contiguous thickness above chimney top s = ch_h.

    - If a solid body starting below ch_h terminates strictly below ch_h (even beneath a higher
      overhanging cusp separated by air), the chimney has perforated the roof -> (False, s_exit - ch_h).
    - Otherwise uses the FIRST solid interval reaching >= ch_h: cap = s_exit - max(ch_h, s_enter).
    """
    if not intervals:
        return False, None
    # Detect perforation where the lower crown body ends strictly below ch_h (air gap at s = ch_h).
    for s_enter, s_exit in intervals:
        if s_enter < ch_h - 1e-9 and s_exit < ch_h - 1e-9:
            return False, float(s_exit - ch_h)
    for s_enter, s_exit in intervals:
        if s_exit >= ch_h - 1e-9:
            return True, float(s_exit - max(ch_h, s_enter))
    max_exit = max(s_exit for _, s_exit in intervals)
    return False, float(max_exit - ch_h)


def _tb_slice_horizontal_loops(
    s_verts: np.ndarray,
    r_xy_verts: np.ndarray,
    faces: np.ndarray,
    s_level: float,
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Exact half-open slice of closed crown mesh at axial height s = s_level.

    Returns (outer_loops, hole_loops) or None if the plane misses the mesh completely.
    Raises CrownTiBaseError if the slice is open or non-manifold.
    """
    s_tri = s_verts[faces]
    lo = s_tri.min(axis=1)
    hi = s_tri.max(axis=1)
    active_idx = np.flatnonzero((lo < s_level) & (hi >= s_level))
    active = faces[active_idx]
    if active.shape[0] == 0:
        return None
    if active.shape[0] < 3:
        raise CrownTiBaseError("Degenerate horizontal crown slice around Ti-base chimney")

    before = s_verts[active] < s_level
    after = np.roll(before, -1, axis=1)
    n_verts = int(s_verts.shape[0])

    def _cross(mask: np.ndarray, reverse: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        i, j = np.nonzero(mask)
        low, high = active[i, j], active[i, (j + 1) % 3]
        if reverse:
            low, high = high, low
        s_a, s_b = s_verts[low], s_verts[high]
        denom = s_b - s_a
        if np.any(denom <= 0.0) or not np.all(np.isfinite(denom)):
            raise CrownTiBaseError("Degenerate horizontal crown slice crossing")
        t = (s_level - s_a) / denom
        pts = r_xy_verts[low] + t[:, None] * (r_xy_verts[high] - r_xy_verts[low])
        if not np.all(np.isfinite(pts)):
            raise CrownTiBaseError("Non-finite horizontal crown slice point")
        keys = low.astype(np.int64) * n_verts + high.astype(np.int64)
        return pts, keys, active_idx[i]

    p_xy, start_keys, face_ids_p = _cross(before & ~after, False)
    q_xy, end_keys, _ = _cross(~before & after, True)
    if len(p_xy) < 3 or len(p_xy) != len(q_xy):
        raise CrownTiBaseError("Open horizontal crown slice around Ti-base chimney")

    edges: Dict[int, int] = {}
    for idx_e, k in enumerate(start_keys.tolist()):
        if k in edges:
            raise CrownTiBaseError("Branched non-manifold horizontal crown slice")
        edges[k] = idx_e
    if set(edges.keys()) != set(end_keys.tolist()):
        raise CrownTiBaseError("Unclosed horizontal crown slice")

    loops: List[List[int]] = []
    max_steps = len(edges) + 1
    steps = 0
    while edges:
        steps += 1
        if steps > max_steps:
            raise CrownTiBaseError("Horizontal crown slice loop bound exceeded")
        key = next(iter(edges))
        start_key = key
        loop: List[int] = []
        while key in edges:
            e_idx = edges.pop(key)
            loop.append(e_idx)
            key = int(end_keys[e_idx])
        if key != start_key or len(loop) < 3:
            raise CrownTiBaseError("Open or degenerate horizontal crown loop")
        loops.append(loop)

    outer_loops: List[Dict[str, Any]] = []
    hole_loops: List[Dict[str, Any]] = []
    for ids in loops:
        idx_arr = np.asarray(ids, dtype=np.int64)
        lp = p_xy[idx_arr]
        lq = q_xy[idx_arr]
        c0 = np.mean(lp, axis=0)
        ap = lp - c0[None, :]
        aq = lq - c0[None, :]
        # For outward-oriented closed manifold sliced by z < s_level, outer boundary has
        # area_out = 0.5 * sum(aq_x * ap_y - ap_x * aq_y) > 0; inner cavity hole has < 0.
        cross = aq[:, 0] * ap[:, 1] - ap[:, 0] * aq[:, 1]
        area_out = 0.5 * float(np.sum(cross))
        if not math.isfinite(area_out) or abs(area_out) <= 1e-12:
            continue
        mu = float(np.sum((ap[:, 0] + aq[:, 0]) * cross)) / (6.0 * area_out)
        mv = float(np.sum((ap[:, 1] + aq[:, 1]) * cross)) / (6.0 * area_out)
        rec = {
            "p": lp,
            "q": lq,
            "area_out": area_out,
            "centroid_xy": (float(c0[0] + mu), float(c0[1] + mv)),
            "face_indices": face_ids_p[idx_arr].tolist(),
        }
        if area_out > 0.0:
            outer_loops.append(rec)
        else:
            hole_loops.append(rec)
    return outer_loops, hole_loops


def _tb_clip_polygon_scalar_slab(
    pts_s: List[Tuple[np.ndarray, float]],
    s_lo: float,
    s_hi: float,
) -> List[Tuple[np.ndarray, float]]:
    """Exact Sutherland-Hodgman clip of 3D polygon vertices (r_vec, s) to s in [s_lo, s_hi]."""
    def _clip_half(
        poly: List[Tuple[np.ndarray, float]],
        bound: float,
        keep_ge: bool,
    ) -> List[Tuple[np.ndarray, float]]:
        if not poly:
            return []
        out: List[Tuple[np.ndarray, float]] = []
        n = len(poly)
        for i in range(n):
            r_a, s_a = poly[i]
            r_b, s_b = poly[(i + 1) % n]
            in_a = (s_a >= bound) if keep_ge else (s_a <= bound)
            in_b = (s_b >= bound) if keep_ge else (s_b <= bound)
            if in_a and in_b:
                out.append((r_b, s_b))
            elif in_a and not in_b:
                t = (bound - s_a) / (s_b - s_a)
                out.append((r_a + t * (r_b - r_a), bound))
            elif not in_a and in_b:
                t = (bound - s_a) / (s_b - s_a)
                out.append((r_a + t * (r_b - r_a), bound))
                out.append((r_b, s_b))
        return out

    clipped = _clip_half(pts_s, s_lo, True)
    clipped = _clip_half(clipped, s_hi, False)
    return clipped


def _tb_min_dist_origin_convex_poly_3d(poly_r: List[np.ndarray], axis: np.ndarray) -> float:
    """Exact minimum Euclidean distance from 0 to a convex polygon in the plane orthogonal to axis."""
    m = len(poly_r)
    if m == 0:
        return math.inf
    # Check if origin lies inside the convex polygon via consistent cross-product signs along axis.
    pos = False
    neg = False
    min_d = math.inf
    for i in range(m):
        qa = poly_r[i]
        qb = poly_r[(i + 1) % m]
        cz = float(np.dot(np.cross(qa, qb), axis))
        if cz > 1e-12:
            pos = True
        elif cz < -1e-12:
            neg = True
        d = qb - qa
        dd = float(np.dot(d, d))
        if dd <= 1e-24:
            dist = float(np.linalg.norm(qa))
        else:
            t = max(0.0, min(1.0, -float(np.dot(qa, d)) / dd))
            dist = float(np.linalg.norm(qa + t * d))
        if dist < min_d:
            min_d = dist
    if m >= 3 and not (pos and neg) and (pos or neg):
        return 0.0
    return min_d


def _tb_point_in_projected_tri_s(
    r_cand: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    s0: float,
    s1: float,
    s2: float,
    axis: np.ndarray,
    area2: float,
) -> Optional[float]:
    w0 = float(np.dot(np.cross(q1 - r_cand, q2 - r_cand), axis)) / area2
    w1 = float(np.dot(np.cross(q2 - r_cand, q0 - r_cand), axis)) / area2
    w2 = 1.0 - w0 - w1
    if w0 >= -1e-10 and w1 >= -1e-10 and w2 >= -1e-10:
        return float(s0 + w1 * (s1 - s0) + w2 * (s2 - s0))
    return None


def _tb_outer_occlusal_s_at_point(
    r_cand: np.ndarray,
    up_r0: np.ndarray,
    up_r1: np.ndarray,
    up_r2: np.ndarray,
    up_s0: np.ndarray,
    up_s1: np.ndarray,
    up_s2: np.ndarray,
    up_area2: np.ndarray,
    axis: np.ndarray,
) -> Optional[float]:
    """Highest axial s among all upward-facing (n . axis > 0) triangles covering r_cand."""
    if up_r0.shape[0] == 0:
        return None
    w0 = np.einsum("ij,j->i", np.cross(up_r1 - r_cand[None, :], up_r2 - r_cand[None, :]), axis) / up_area2
    w1 = np.einsum("ij,j->i", np.cross(up_r2 - r_cand[None, :], up_r0 - r_cand[None, :]), axis) / up_area2
    w2 = 1.0 - w0 - w1
    hit = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
    if not np.any(hit):
        return None
    s_vals = w0[hit] * up_s0[hit] + w1[hit] * up_s1[hit] + w2[hit] * up_s2[hit]
    if not np.all(np.isfinite(s_vals)):
        raise CrownTiBaseError("Non-finite occlusal height intersection")
    return float(np.max(s_vals))


@dataclass(frozen=True)
class TiBaseSeatingQC:
    """SE(3)-invariant Ti-base axial seating & chimney wall/occlusal clearance QC (ESTIMATED)."""

    chimney_radius_mm: float
    chimney_height_mm: float
    min_radial_distance_mm: float
    min_radial_wall_mm_measured: float
    min_occlusal_cap_mm_measured: float
    axial_seating_gap_mm: float
    required_radial_wall_mm: float
    required_occlusal_cap_mm: float
    axial_seated: bool
    occlusal_disk_covered: bool
    chimney_perforated: bool
    radial_wall_ok: bool
    occlusal_cap_ok: bool
    overall_status: str
    violations: Tuple[str, ...]
    crown_id: Optional[str] = None
    socket_radial_interference_mm: float = 0.0
    frame: str = "CBCT_LPS"
    status: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        TiBaseSeatingQC.validate(self)

    def validate(self) -> None:
        if type(self) is not TiBaseSeatingQC:
            raise CrownTiBaseError("Subclasses of TiBaseSeatingQC are not allowed")
        for fname in ("chimney_radius_mm", "chimney_height_mm"):
            val = object.__getattribute__(self, fname)
            if type(val) is not float or not math.isfinite(val) or val <= 0.0:
                raise CrownTiBaseError(f"{fname} must be a positive finite float")
        for fname in (
            "required_radial_wall_mm",
            "required_occlusal_cap_mm",
            "axial_seating_gap_mm",
            "socket_radial_interference_mm",
        ):
            val = object.__getattribute__(self, fname)
            if type(val) is not float or not math.isfinite(val) or val < 0.0:
                raise CrownTiBaseError(f"{fname} must be a non-negative finite float")
        for fname in ("min_radial_distance_mm", "min_radial_wall_mm_measured", "min_occlusal_cap_mm_measured"):
            val = object.__getattribute__(self, fname)
            if type(val) is not float or not math.isfinite(val):
                raise CrownTiBaseError(f"{fname} must be a finite float")

        ch_rad = object.__getattribute__(self, "chimney_radius_mm")
        ch_h = object.__getattribute__(self, "chimney_height_mm")
        min_r = object.__getattribute__(self, "min_radial_distance_mm")
        min_rad_wall = object.__getattribute__(self, "min_radial_wall_mm_measured")
        min_occ_cap = object.__getattribute__(self, "min_occlusal_cap_mm_measured")
        seat_gap = object.__getattribute__(self, "axial_seating_gap_mm")
        rad_interf = object.__getattribute__(self, "socket_radial_interference_mm")
        req_rad = object.__getattribute__(self, "required_radial_wall_mm")
        req_occ = object.__getattribute__(self, "required_occlusal_cap_mm")

        # Pure-Fraction exact arithmetic verification (zero OverflowError at +-1e308,
        # zero abs_tol=1e-12 sign-flip or threshold-verdict forgery).
        f_diff = Fraction(min_r) - Fraction(ch_rad)
        f_wall = Fraction(min_rad_wall)
        f_req = Fraction(req_rad)
        f_tol = max(Fraction(1, 10**12) * max(abs(f_wall), abs(f_diff)), Fraction(1, 10**12))
        if abs(f_wall - f_diff) > f_tol:
            raise CrownTiBaseError("min_radial_wall_mm_measured inconsistent with min_radial_distance_mm - chimney_radius_mm")
        if (f_diff < 0) != (min_rad_wall < 0.0):
            raise CrownTiBaseError("min_radial_wall_mm_measured sign inconsistent with min_radial_distance_mm < chimney_radius_mm")
        if (f_diff >= f_req) != (f_wall >= f_req):
            raise CrownTiBaseError("min_radial_wall_mm_measured threshold verdict inconsistent with min_radial_distance_mm - chimney_radius_mm")

        for bname in (
            "axial_seated",
            "occlusal_disk_covered",
            "chimney_perforated",
            "radial_wall_ok",
            "occlusal_cap_ok",
            "requires_doctor_confirmation",
        ):
            if type(object.__getattribute__(self, bname)) is not bool:
                raise CrownTiBaseError(f"{bname} must be an exact bool")

        exp_rad_interf = rad_interf > _TB_V291_SEATING_TOL_MM
        exp_seat_gap = seat_gap > _TB_V291_SEATING_TOL_MM
        exp_seated = (not exp_seat_gap) and (not exp_rad_interf)
        occ_cov = object.__getattribute__(self, "occlusal_disk_covered")
        exp_rad_perf = min_rad_wall < 0.0
        exp_occ_perf = (min_occ_cap < 0.0) or (not occ_cov)
        exp_perf = exp_rad_perf or exp_occ_perf
        exp_rad_ok = (not exp_rad_perf) and (min_rad_wall >= req_rad)
        exp_occ_ok = (not exp_occ_perf) and (min_occ_cap >= req_occ)

        # Physical consistency: a crown floating completely above chimney_height_mm cannot be unperforated.
        if seat_gap > ch_h and not exp_perf:
            raise CrownTiBaseError("axial_seating_gap_mm > chimney_height_mm requires chimney_perforated=True")

        if object.__getattribute__(self, "axial_seated") is not exp_seated:
            raise CrownTiBaseError("axial_seated inconsistent with seating gap and socket interference")
        if object.__getattribute__(self, "chimney_perforated") is not exp_perf:
            raise CrownTiBaseError("chimney_perforated inconsistent with wall/occlusal measurements")
        if object.__getattribute__(self, "radial_wall_ok") is not exp_rad_ok:
            raise CrownTiBaseError("radial_wall_ok inconsistent with radial wall and threshold")
        if object.__getattribute__(self, "occlusal_cap_ok") is not exp_occ_ok:
            raise CrownTiBaseError("occlusal_cap_ok inconsistent with occlusal cap and threshold")

        exp_violations: List[str] = []
        if exp_seat_gap:
            exp_violations.append("axial_seating_gap")
        if exp_rad_interf:
            exp_violations.append("socket_radial_interference")
        if exp_rad_perf:
            exp_violations.append("chimney_radial_perforation")
        elif not exp_rad_ok:
            exp_violations.append("radial_wall_below_min")
        if exp_occ_perf:
            exp_violations.append("chimney_occlusal_perforation")
        elif not exp_occ_ok:
            exp_violations.append("occlusal_cap_below_min")

        exp_overall = "PASS" if (exp_seated and not exp_perf and exp_rad_ok and exp_occ_ok) else "FAIL"
        overall = object.__getattribute__(self, "overall_status")
        if type(overall) is not str or overall != exp_overall:
            raise CrownTiBaseError("overall_status inconsistent with seating & chimney checks")

        violations = object.__getattribute__(self, "violations")
        if type(violations) is not tuple or any(type(v) is not str for v in violations):
            raise CrownTiBaseError("violations must be a tuple of plain str")
        if violations != tuple(exp_violations):
            raise CrownTiBaseError("violations tuple inconsistent with failed checks")

        cid = object.__getattribute__(self, "crown_id")
        if cid is not None:
            _tb_validate_clean_id(cid, "crown_id")

        if (
            type(object.__getattribute__(self, "frame")) is not str
            or object.__getattribute__(self, "frame") != "CBCT_LPS"
            or type(object.__getattribute__(self, "status")) is not str
            or object.__getattribute__(self, "status") != "ESTIMATED"
            or type(object.__getattribute__(self, "review_status")) is not str
            or object.__getattribute__(self, "review_status") != "draft_ai"
            or object.__getattribute__(self, "requires_doctor_confirmation") is not True
        ):
            raise CrownTiBaseError("Invalid clinical metadata on TiBaseSeatingQC")


def verify_tibase_axial_seating_and_chimney_clearance(
    crown_vertices_lps: Any,
    crown_faces: Any,
    *,
    tibase_platform_lps: Any,
    tibase_axis_lps: Any,
    chimney_radius_mm: float,
    chimney_height_mm: float,
    min_radial_wall_mm: float,
    min_occlusal_cap_mm: float,
    crown_id: Optional[str] = None,
) -> TiBaseSeatingQC:
    """Deterministic SE(3)-1000mm invariant Ti-base axial seating & chimney wall/occlusal QC.

    Verifies that the outer crown surface surrounding the Ti-base chimney
    (``0 <= s <= chimney_height_mm``) maintains ``radial_distance - chimney_radius_mm >= min_radial_wall_mm``
    (flagging chimney perforation ``< 0``) and occlusal thickness above the chimney top disk
    (``r <= chimney_radius_mm``, ``s = chimney_height_mm``) maintains ``>= min_occlusal_cap_mm``.
    All clinical limits must be provided explicitly by the caller (zero hardcoded thresholds).
    """
    ch_rad = _tb_strict_real(chimney_radius_mm, "chimney_radius_mm", allow_zero=False, allow_negative=False)
    ch_h = _tb_strict_real(chimney_height_mm, "chimney_height_mm", allow_zero=False, allow_negative=False)
    req_rad_wall = _tb_strict_real(min_radial_wall_mm, "min_radial_wall_mm", allow_zero=True, allow_negative=False)
    req_occ_cap = _tb_strict_real(min_occlusal_cap_mm, "min_occlusal_cap_mm", allow_zero=True, allow_negative=False)
    if (
        ch_rad > _TB_V291_MAX_GEOM_MAG_MM
        or ch_h > _TB_V291_MAX_GEOM_MAG_MM
        or req_rad_wall > _TB_V291_MAX_GEOM_MAG_MM
        or req_occ_cap > _TB_V291_MAX_GEOM_MAG_MM
    ):
        raise CrownTiBaseError("Ti-base chimney dimensions exceed finite geometric magnitude bound")
    clean_cid = _tb_validate_clean_id(crown_id, "crown_id") if crown_id is not None else None

    platform = _tb_validate_vec3(tibase_platform_lps, "tibase_platform_lps")
    axis_raw = _tb_validate_vec3(tibase_axis_lps, "tibase_axis_lps")
    if float(np.max(np.abs(platform))) > _TB_V291_MAX_GEOM_MAG_MM:
        raise CrownTiBaseError("tibase_platform_lps exceeds finite geometric magnitude bound")
    with localcontext() as ctx:
        ctx.prec = 50
        d_ax = [Decimal(float(x)) for x in axis_raw]
        d_n_sq = sum(c * c for c in d_ax)
        if d_n_sq <= Decimal(0):
            raise CrownTiBaseError("tibase_axis_lps must be a non-zero bounded finite vector")
        d_n = d_n_sq.sqrt()
        axis_norm = float(d_n)
        if not math.isfinite(axis_norm) or axis_norm <= 1e-9 or axis_norm > _TB_V291_MAX_GEOM_MAG_MM:
            raise CrownTiBaseError("tibase_axis_lps must be a non-zero bounded finite vector")
        axis = np.array([float(c / d_n) for c in d_ax], dtype=np.float64)

    cv, cf = _tb_validate_closed_crown_mesh(crown_vertices_lps, crown_faces)

    # Subtract platform origin BEFORE dot/projection for exact SE(3)-1000mm invariance.
    with np.errstate(over="ignore", invalid="ignore"):
        rel = cv - platform[None, :]
        s_verts = rel @ axis
        r_vecs = rel - s_verts[:, None] * axis[None, :]
    if (
        not (np.all(np.isfinite(rel)) and np.all(np.isfinite(s_verts)) and np.all(np.isfinite(r_vecs)))
        or float(np.max(np.abs(rel))) > _TB_V291_MAX_GEOM_MAG_MM
    ):
        raise CrownTiBaseError("Crown coordinates overflow local Ti-base cylindrical frame")

    s_crown_min = float(np.min(s_verts))
    s_crown_max = float(np.max(s_verts))
    seating_gap = max(0.0, s_crown_min)
    socket_radial_interference = 0.0

    # Temporary orthonormal basis (e1, e2) with e1 x e2 = +axis solely for 2D slice loop area & point-in-loop.
    # Signed area and origin-to-segment distances are strictly invariant under arbitrary SO(2) spin of (e1, e2).
    rot_m = _rotation(axis)
    e1 = rot_m[:, 0]
    e2 = rot_m[:, 1]
    r_xy_verts = np.column_stack((r_vecs @ e1, r_vecs @ e2))

    # Step A: Exact horizontal slices along the chimney span (s_lo, chimney_height_mm - s_lo).
    s_lo = 1e-6 * ch_h
    s_hi = ch_h - s_lo
    slice_levels = np.linspace(s_lo, s_hi, _TB_V291_N_SLICES, dtype=np.float64)

    min_radial_dist = math.inf
    axis_enclosed_all = True
    top_slice_encloses_disk = True

    for idx_sl, s_lv in enumerate(slice_levels):
        sliced = _tb_slice_horizontal_loops(s_verts, r_xy_verts, cf, float(s_lv))
        if sliced is None:
            axis_enclosed_all = False
            min_radial_dist = min(min_radial_dist, 0.0)
            if idx_sl == _TB_V291_N_SLICES - 1:
                top_slice_encloses_disk = False
            continue
        outer_loops, hole_loops = sliced
        enclosing = [lp for lp in outer_loops if _tb_point_in_loop_2d(lp["p"], lp["q"], 0.0, 0.0)]
        if not enclosing:
            axis_enclosed_all = False
            if idx_sl == _TB_V291_N_SLICES - 1:
                top_slice_encloses_disk = False
            if outer_loops:
                d_out = min(_tb_min_dist_origin_segments_2d(lp["p"], lp["q"]) for lp in outer_loops)
                min_radial_dist = min(min_radial_dist, -d_out)
            else:
                min_radial_dist = min(min_radial_dist, 0.0)
        else:
            # Outermost outer loop enclosing the Ti-base axis gives the outer crown wall boundary.
            outer_ring = max(enclosing, key=lambda rec: rec["area_out"])
            d_ring = _tb_min_dist_origin_segments_2d(outer_ring["p"], outer_ring["q"])
            min_radial_dist = min(min_radial_dist, d_ring)
            if idx_sl == _TB_V291_N_SLICES - 1 and d_ring < ch_rad - 1e-9:
                top_slice_encloses_disk = False

            # P1-1: Validate internal cavity hole_loops inside outer_ring:
            # every socket cavity wall around the chimney must clear r >= ch_rad.
            for hl in hole_loops:
                hx0, hy0 = float(hl["p"][0, 0]), float(hl["p"][0, 1])
                if not _tb_point_in_loop_2d(outer_ring["p"], outer_ring["q"], hx0, hy0):
                    continue
                d_hl = _tb_min_dist_origin_segments_2d(hl["p"], hl["q"])
                if d_hl < ch_rad - 1e-9:
                    interf = float(ch_rad - d_hl)
                    if interf > socket_radial_interference:
                        socket_radial_interference = interf

    # Compute face outward normals and slab intersections.
    v0 = cv[cf[:, 0]]
    v1 = cv[cf[:, 1]]
    v2 = cv[cf[:, 2]]
    cross_f = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.linalg.norm(cross_f, axis=1)
    valid_f = fn_norm > 1e-18
    if not np.any(valid_f):
        raise CrownTiBaseError("Crown mesh has no non-degenerate faces")
    unit_n = np.zeros_like(cross_f)
    unit_n[valid_f] = cross_f[valid_f] / fn_norm[valid_f, None]

    # Step B: Exact 3D triangle-to-axis distance over ALL triangles intersecting [s_lo, ch_h].
    # - For outer lateral walls, verifies against outermost contour at (s_cand, r_hat) (P2-2: inner
    #   anti-rotation keyways with r_in >= ch_rad inside r_out are NOT misclassified as thin outer walls!).
    # - For inward-facing internal socket walls, checks between-slice radial socket interference (P1-1).
    if axis_enclosed_all:
        s_tri = s_verts[cf]
        in_slab = valid_f & (s_tri.max(axis=1) > s_lo) & (s_tri.min(axis=1) < ch_h)
        for f_idx in np.flatnonzero(in_slab):
            i0, i1, i2 = int(cf[f_idx, 0]), int(cf[f_idx, 1]), int(cf[f_idx, 2])
            poly_in = [
                (r_vecs[i0], float(s_verts[i0])),
                (r_vecs[i1], float(s_verts[i1])),
                (r_vecs[i2], float(s_verts[i2])),
            ]
            clipped = _tb_clip_polygon_scalar_slab(poly_in, s_lo, ch_h)
            if len(clipped) < 3:
                continue
            r_poly = [item[0] for item in clipped]
            s_poly = [item[1] for item in clipped]
            r_mid = sum(r_poly) / float(len(r_poly))
            s_mid = sum(s_poly) / float(len(s_poly))
            r_mid_norm = float(np.linalg.norm(r_mid))
            n_f = unit_n[f_idx]
            n_dot_r = float(np.dot(n_f, r_mid)) if r_mid_norm > 1e-12 else 0.0
            d_tri = _tb_min_dist_origin_convex_poly_3d(r_poly, axis)
            if not math.isfinite(d_tri):
                raise CrownTiBaseError("Non-finite 3D triangle-to-axis distance")

            if r_mid_norm > 1e-12 and n_dot_r < -1e-12 * r_mid_norm:
                # Inward-facing internal cavity wall: check radial socket interference against ch_rad.
                if d_tri < ch_rad - 1e-9:
                    r_hat = r_mid / r_mid_norm
                    r_outer_az = _tb_outer_radial_hit_at_az(s_mid, r_hat, s_verts, r_vecs, cf, axis)
                    if r_outer_az is not None and r_outer_az > d_tri + 1e-6:
                        interf = float(ch_rad - d_tri)
                        if interf > socket_radial_interference:
                            socket_radial_interference = interf
                continue

            if r_mid_norm > 1e-12 and n_dot_r <= 1e-12 * r_mid_norm:
                continue

            if d_tri < min_radial_dist:
                # P2-2: Classify whether triangle f_idx lies inside an enclosing outer wall (e.g. an
                # inner anti-rotation keyway flank) by shooting +r_mid from its own centroid (r_mid, s_mid).
                # If r_outer_az > r_mid_norm + 1e-5, this face is strictly interior -> skip it;
                # otherwise it is genuinely on the outer surface -> record exact 3D d_tri!
                is_interior_face = False
                if r_mid_norm > 1e-12:
                    r_hat_mid = r_mid / r_mid_norm
                    r_outer_az = _tb_outer_radial_hit_at_az(s_mid, r_hat_mid, s_verts, r_vecs, cf, axis)
                    if r_outer_az is not None and r_outer_az > r_mid_norm + 1e-5:
                        is_interior_face = True
                if not is_interior_face and d_tri < min_radial_dist:
                    min_radial_dist = d_tri

    if not math.isfinite(min_radial_dist):
        raise CrownTiBaseError("Non-finite minimum radial distance")

    # Step C: Upward-facing (n . axis > 0) and downward-facing (n . axis < 0) triangle tables
    # for exact 1D solid-interval ray-tracing, P1-1 internal cavity roof axial hangup check,
    # and P1-2 full 2D chimney disk coverage & unmasked occlusal cap thickness.
    n_dot_a = unit_n @ axis

    up_idx = np.flatnonzero(valid_f & (n_dot_a > 1e-9))
    up_r0 = r_vecs[cf[up_idx, 0]]
    up_r1 = r_vecs[cf[up_idx, 1]]
    up_r2 = r_vecs[cf[up_idx, 2]]
    up_s0 = s_verts[cf[up_idx, 0]]
    up_s1 = s_verts[cf[up_idx, 1]]
    up_s2 = s_verts[cf[up_idx, 2]]
    up_area2 = np.einsum("ij,j->i", np.cross(up_r1 - up_r0, up_r2 - up_r0), axis)
    good_up = up_area2 > 1e-14
    up_idx = up_idx[good_up]
    up_r0, up_r1, up_r2 = up_r0[good_up], up_r1[good_up], up_r2[good_up]
    up_s0, up_s1, up_s2 = up_s0[good_up], up_s1[good_up], up_s2[good_up]
    up_area2 = up_area2[good_up]
    tol_bb = 1e-5 * max(1.0, ch_rad)
    r_disk_bb = ch_rad + 0.5 + tol_bb
    up_xy = r_xy_verts[cf[up_idx]]
    up_xmin = up_xy[:, :, 0].min(axis=1) - tol_bb
    up_xmax = up_xy[:, :, 0].max(axis=1) + tol_bb
    up_ymin = up_xy[:, :, 1].min(axis=1) - tol_bb
    up_ymax = up_xy[:, :, 1].max(axis=1) + tol_bb
    up_near = (up_xmax >= -r_disk_bb) & (up_xmin <= r_disk_bb) & (up_ymax >= -r_disk_bb) & (up_ymin <= r_disk_bb)
    up_idx = up_idx[up_near]
    up_r0, up_r1, up_r2 = up_r0[up_near], up_r1[up_near], up_r2[up_near]
    up_s0, up_s1, up_s2 = up_s0[up_near], up_s1[up_near], up_s2[up_near]
    up_area2 = up_area2[up_near]
    up_xy = up_xy[up_near]
    up_xmin, up_xmax = up_xmin[up_near], up_xmax[up_near]
    up_ymin, up_ymax = up_ymin[up_near], up_ymax[up_near]

    dn_idx = np.flatnonzero(valid_f & (n_dot_a < -1e-9))
    dn_r0 = r_vecs[cf[dn_idx, 0]]
    dn_r1 = r_vecs[cf[dn_idx, 1]]
    dn_r2 = r_vecs[cf[dn_idx, 2]]
    dn_s0 = s_verts[cf[dn_idx, 0]]
    dn_s1 = s_verts[cf[dn_idx, 1]]
    dn_s2 = s_verts[cf[dn_idx, 2]]
    dn_area2 = -np.einsum("ij,j->i", np.cross(dn_r1 - dn_r0, dn_r2 - dn_r0), axis)
    good_dn = dn_area2 > 1e-14
    dn_idx = dn_idx[good_dn]
    dn_r0, dn_r1, dn_r2 = dn_r0[good_dn], dn_r1[good_dn], dn_r2[good_dn]
    dn_s0, dn_s1, dn_s2 = dn_s0[good_dn], dn_s1[good_dn], dn_s2[good_dn]
    dn_area2 = dn_area2[good_dn]
    dn_xy = r_xy_verts[cf[dn_idx]]
    dn_xmin = dn_xy[:, :, 0].min(axis=1) - tol_bb
    dn_xmax = dn_xy[:, :, 0].max(axis=1) + tol_bb
    dn_ymin = dn_xy[:, :, 1].min(axis=1) - tol_bb
    dn_ymax = dn_xy[:, :, 1].max(axis=1) + tol_bb
    dn_near = (dn_xmax >= -r_disk_bb) & (dn_xmin <= r_disk_bb) & (dn_ymax >= -r_disk_bb) & (dn_ymin <= r_disk_bb)
    dn_idx = dn_idx[dn_near]
    dn_r0, dn_r1, dn_r2 = dn_r0[dn_near], dn_r1[dn_near], dn_r2[dn_near]
    dn_s0, dn_s1, dn_s2 = dn_s0[dn_near], dn_s1[dn_near], dn_s2[dn_near]
    dn_area2 = dn_area2[dn_near]
    dn_xy = dn_xy[dn_near]
    dn_xmin, dn_xmax = dn_xmin[dn_near], dn_xmax[dn_near]
    dn_ymin, dn_ymax = dn_ymin[dn_near], dn_ymax[dn_near]

    ch_rad_sq = ch_rad * ch_rad
    rad_tol_sq = (ch_rad + 1e-9) ** 2
    if not (math.isfinite(ch_rad_sq) and math.isfinite(rad_tol_sq)):
        raise CrownTiBaseError("chimney_radius_mm squared overflow")
    tol_s = 1e-7 * max(1.0, ch_h)

    # P1-1: Check downward-facing internal cavity roof triangles (n . axis < -1e-9) overlapping
    # disk r <= ch_rad strictly ABOVE the crown cervical base (s_cav > max(s_lo, s_crown_min + s_lo))
    # and strictly below ch_h -> premature axial hangup!
    cav_s_floor = max(s_lo, s_crown_min + s_lo)
    origin_zero = np.zeros(3, dtype=np.float64)
    for k_d in range(len(dn_idx)):
        q0, q1, q2 = dn_r0[k_d], dn_r1[k_d], dn_r2[k_d]
        s0_d, s1_d, s2_d = float(dn_s0[k_d]), float(dn_s1[k_d]), float(dn_s2[k_d])
        if max(s0_d, s1_d, s2_d) <= cav_s_floor or min(s0_d, s1_d, s2_d) >= ch_h - 1e-9:
            continue
        if (
            min(float(np.dot(q0, q0)), float(np.dot(q1, q1)), float(np.dot(q2, q2))) > rad_tol_sq
            and _tb_min_dist_origin_convex_poly_3d([q0, q1, q2], axis) > ch_rad + 1e-9
        ):
            continue
        area2_d = float(dn_area2[k_d])
        dn_cands: List[float] = []
        # Origin inside triangle
        s_orig = _tb_point_in_projected_tri_s(origin_zero, q0, q1, q2, s0_d, s1_d, s2_d, -axis, area2_d)
        if s_orig is not None:
            dn_cands.append(s_orig)
        # Vertices inside D
        for q_v, s_v in ((q0, s0_d), (q1, s1_d), (q2, s2_d)):
            if float(np.dot(q_v, q_v)) <= rad_tol_sq:
                dn_cands.append(s_v)
        # Edge-circle intersections
        for (qa, sa), (qb, sb) in (((q0, s0_d), (q1, s1_d)), ((q1, s1_d), (q2, s2_d)), ((q2, s2_d), (q0, s0_d))):
            d = qb - qa
            a_coef = float(np.dot(d, d))
            if a_coef <= 1e-24:
                continue
            b_coef = 2.0 * float(np.dot(qa, d))
            c_coef = float(np.dot(qa, qa)) - ch_rad_sq
            disc = b_coef * b_coef - 4.0 * a_coef * c_coef
            if disc >= 0.0:
                sq = math.sqrt(disc)
                for root in ((-b_coef - sq) / (2.0 * a_coef), (-b_coef + sq) / (2.0 * a_coef)):
                    if -1e-10 <= root <= 1.0 + 1e-10:
                        t_c = max(0.0, min(1.0, root))
                        dn_cands.append(sa + t_c * (sb - sa))
        # Exact circle-boundary minimizer for downward-facing plane: r* = -ch_rad * n_perp / ||n_perp||
        f_orig_d = int(dn_idx[k_d])
        n_f_d = unit_n[f_orig_d]
        n_perp_d = n_f_d - float(np.dot(n_f_d, axis)) * axis
        np_norm_d = float(np.linalg.norm(n_perp_d))
        if np_norm_d > 1e-12:
            r_star_d = -(ch_rad / np_norm_d) * n_perp_d
            s_star_d = _tb_point_in_projected_tri_s(r_star_d, q0, q1, q2, s0_d, s1_d, s2_d, -axis, area2_d)
            if s_star_d is not None:
                dn_cands.append(s_star_d)
        for s_cav in dn_cands:
            if cav_s_floor < s_cav < ch_h - 1e-9:
                hangup = float(ch_h - s_cav)
                if hangup > seating_gap:
                    seating_gap = hangup

    # P1-2: Exact 1D solid-interval occlusal cap & full 2D chimney disk coverage check.
    occlusal_disk_covered = bool(top_slice_encloses_disk)
    min_occlusal_cap = math.inf

    def _eval_occlusal_ray(r_pt: np.ndarray) -> List[Tuple[float, float]]:
        nonlocal occlusal_disk_covered, min_occlusal_cap
        rx_pt = float(np.dot(r_pt, e1))
        ry_pt = float(np.dot(r_pt, e2))
        intervals = _tb_vertical_solid_intervals(
            r_pt, rx_pt, ry_pt,
            up_r0, up_r1, up_r2, up_s0, up_s1, up_s2, up_area2, up_xmin, up_xmax, up_ymin, up_ymax,
            dn_r0, dn_r1, dn_r2, dn_s0, dn_s1, dn_s2, dn_area2, dn_xmin, dn_xmax, dn_ymin, dn_ymax,
            axis, tol_s,
        )
        cov, cap_val = _tb_occlusal_cap_from_intervals(intervals, ch_h)
        if not cov:
            occlusal_disk_covered = False
        if cap_val is not None and math.isfinite(cap_val) and cap_val < min_occlusal_cap:
            min_occlusal_cap = cap_val
        return intervals

    # 1. Center chimney axis ray (r = 0, basis-free & exact).
    _eval_occlusal_ray(origin_zero)

    # 2. Multi-level horizontal slice check across (ch_h, s_crown_max) checking BOTH:
    #    (a) up_holes overlapping r <= ch_rad (off-center cap holes & ASCs), and
    #    (b) up_outer failing to enclose r <= ch_rad (P1-2: open-side vertical cap notches/slots,
    #        SE(3)-invariantly probing 1e-5 mm into the exterior of intruding outer edges while
    #        preserving healthy domed crowns!).
    if s_crown_max > ch_h + 2e-5:
        eps_top = min(1e-4 * max(1.0, ch_h), 0.1 * (s_crown_max - ch_h))
        lo_up = ch_h + eps_top
        hi_up = s_crown_max - eps_top
        level_cands: List[float] = np.linspace(lo_up, hi_up, _TB_V291_N_SLICES, dtype=np.float64).tolist()
        # Also include midpoints between distinct mesh vertex s-levels in (ch_h, s_crown_max)
        # so narrow vertical slots between uniform stations are never missed.
        v_in_cap = np.sort(s_verts[(s_verts > ch_h + 1e-7) & (s_verts < s_crown_max - 1e-7)])
        uniq_v_s: List[float] = [float(ch_h)]
        for sv in v_in_cap.tolist():
            if sv - uniq_v_s[-1] > 1e-6:
                uniq_v_s.append(float(sv))
        if s_crown_max - uniq_v_s[-1] > 1e-6:
            uniq_v_s.append(float(s_crown_max))
        if len(uniq_v_s) >= 2:
            mids = [0.5 * (uniq_v_s[i] + uniq_v_s[i + 1]) for i in range(len(uniq_v_s) - 1)]
            if len(mids) > 32:
                step_m = np.linspace(0, len(mids) - 1, 16, dtype=np.int64)
                mids = [mids[int(k)] for k in step_m]
            level_cands.extend(m for m in mids if lo_up <= m <= hi_up)
        level_cands.sort()
        upper_levels: List[float] = [level_cands[0]]
        for lv in level_cands[1:]:
            if lv - upper_levels[-1] > 1e-7:
                upper_levels.append(lv)

        for s_up in upper_levels:
            up_sliced = _tb_slice_horizontal_loops(s_verts, r_xy_verts, cf, float(s_up))
            if up_sliced is None:
                continue
            up_outer, up_holes = up_sliced
            for hl in up_holes:
                p_in_hole = _tb_hole_interior_point_in_disk(hl, ch_rad)
                if p_in_hole is None:
                    continue
                r_hole = p_in_hole[0] * e1 + p_in_hole[1] * e2
                _eval_occlusal_ray(r_hole)

            up_outer_enc = [lp for lp in up_outer if _tb_point_in_loop_2d(lp["p"], lp["q"], 0.0, 0.0)]
            if up_outer_enc:
                active_up_out = max(up_outer_enc, key=lambda rec: rec["area_out"])
                for px_ext, py_ext in _tb_outer_exterior_probes_in_disk(active_up_out, ch_rad):
                    _eval_occlusal_ray(px_ext * e1 + py_ext * e2)
            else:
                for lp_out in up_outer:
                    for px_ext, py_ext in _tb_outer_exterior_probes_in_disk(lp_out, ch_rad):
                        _eval_occlusal_ray(px_ext * e1 + py_ext * e2)

    # 3. Exact basis-free analytical critical candidates across EVERY upward-facing triangle
    #    overlapping D = {r <= ch_rad} (checks ALL vertices/edge-circle intersections/gradient
    #    minimizer/clipped centroid so an overhanging cusp NEVER masks an exposed thin/perforated region!).
    for k_u in range(len(up_idx)):
        q0, q1, q2 = up_r0[k_u], up_r1[k_u], up_r2[k_u]
        s0_u, s1_u, s2_u = float(up_s0[k_u]), float(up_s1[k_u]), float(up_s2[k_u])
        if (
            min(float(np.dot(q0, q0)), float(np.dot(q1, q1)), float(np.dot(q2, q2))) > rad_tol_sq
            and _tb_min_dist_origin_convex_poly_3d([q0, q1, q2], axis) > ch_rad + 1e-9
        ):
            continue

        cand_pts: List[np.ndarray] = []
        # Vertices inside D
        for q_v in (q0, q1, q2):
            if float(np.dot(q_v, q_v)) <= rad_tol_sq:
                cand_pts.append(q_v)
        # Edge intersections with circle ||r|| = ch_rad
        for qa, qb in ((q0, q1), (q1, q2), (q2, q0)):
            d = qb - qa
            a_coef = float(np.dot(d, d))
            if a_coef <= 1e-24:
                continue
            b_coef = 2.0 * float(np.dot(qa, d))
            c_coef = float(np.dot(qa, qa)) - ch_rad_sq
            disc = b_coef * b_coef - 4.0 * a_coef * c_coef
            if disc >= 0.0:
                sq = math.sqrt(disc)
                for root in ((-b_coef - sq) / (2.0 * a_coef), (-b_coef + sq) / (2.0 * a_coef)):
                    if -1e-10 <= root <= 1.0 + 1e-10:
                        t_c = max(0.0, min(1.0, root))
                        cand_pts.append(qa + t_c * d)
        # Exact gradient minimizer on circle boundary r* = +ch_rad * n_perp / ||n_perp||
        f_orig = int(up_idx[k_u])
        n_f = unit_n[f_orig]
        n_perp = n_f - float(np.dot(n_f, axis)) * axis
        np_norm = float(np.linalg.norm(n_perp))
        if np_norm > 1e-12:
            r_star = (ch_rad / np_norm) * n_perp
            if _tb_point_in_projected_tri_s(
                r_star, q0, q1, q2, s0_u, s1_u, s2_u, axis, float(up_area2[k_u])
            ) is not None:
                cand_pts.append(r_star)
        if not cand_pts:
            continue
        # Add centroid of clipped candidate set to sample exposed interior away from overhang seams.
        cand_mean = sum(cand_pts) / float(len(cand_pts))
        if float(np.dot(cand_mean, cand_mean)) <= rad_tol_sq:
            cand_pts.append(cand_mean)
        for r_c in cand_pts:
            _eval_occlusal_ray(r_c)

    # 3b (P1-04). Exact basis-free analytical critical candidates across EVERY downward-facing
    #     inner-roof triangle overlapping D = {r <= ch_rad} above cav_s_floor (catches raised inner
    #     cavity peaks/ridges hiding a thin occlusal cap!).
    dn_roof_indices: List[int] = []
    for k_d in range(len(dn_idx)):
        q0, q1, q2 = dn_r0[k_d], dn_r1[k_d], dn_r2[k_d]
        s0_d, s1_d, s2_d = float(dn_s0[k_d]), float(dn_s1[k_d]), float(dn_s2[k_d])
        if max(s0_d, s1_d, s2_d) <= cav_s_floor:
            continue
        if (
            min(float(np.dot(q0, q0)), float(np.dot(q1, q1)), float(np.dot(q2, q2))) > rad_tol_sq
            and _tb_min_dist_origin_convex_poly_3d([q0, q1, q2], axis) > ch_rad + 1e-9
        ):
            continue
        if max(s0_d, s1_d, s2_d) > ch_h - 1e-6:
            dn_roof_indices.append(k_d)

        dn_cands_r: List[np.ndarray] = []
        for q_v in (q0, q1, q2):
            if float(np.dot(q_v, q_v)) <= rad_tol_sq:
                dn_cands_r.append(q_v)
        for qa, qb in ((q0, q1), (q1, q2), (q2, q0)):
            d = qb - qa
            a_coef = float(np.dot(d, d))
            if a_coef <= 1e-24:
                continue
            b_coef = 2.0 * float(np.dot(qa, d))
            c_coef = float(np.dot(qa, qa)) - ch_rad_sq
            disc = b_coef * b_coef - 4.0 * a_coef * c_coef
            if disc >= 0.0:
                sq = math.sqrt(disc)
                for root in ((-b_coef - sq) / (2.0 * a_coef), (-b_coef + sq) / (2.0 * a_coef)):
                    if -1e-10 <= root <= 1.0 + 1e-10:
                        t_c = max(0.0, min(1.0, root))
                        dn_cands_r.append(qa + t_c * d)
        # Exact circle-boundary maximizer of s_d on ||r|| = ch_rad: for n_d . axis < 0,
        # grad_r(s_d) = -n_perp_d / (n_d . axis) points along +n_perp_d.
        f_orig_d = int(dn_idx[k_d])
        n_f_d = unit_n[f_orig_d]
        n_perp_d = n_f_d - float(np.dot(n_f_d, axis)) * axis
        np_norm_d = float(np.linalg.norm(n_perp_d))
        if np_norm_d > 1e-12:
            r_star_max = (ch_rad / np_norm_d) * n_perp_d
            if _tb_point_in_projected_tri_s(
                r_star_max, q0, q1, q2, s0_d, s1_d, s2_d, -axis, float(dn_area2[k_d])
            ) is not None:
                dn_cands_r.append(r_star_max)
        for r_c in dn_cands_r:
            _eval_occlusal_ray(r_c)

    # 3c (P1-04). Exact projected 2-D overlay of entry (dn_roof) and exit (up) triangles clipped to
    #     D = {r <= ch_rad}: evaluates all edge-edge crossings and circle-boundary difference minimizers
    #     for pairs whose lower bound can improve min_occlusal_cap.
    if dn_roof_indices and len(up_idx) > 0:
        up_s_min_arr = np.minimum(np.minimum(up_s0, up_s1), up_s2)
        up_s_max_arr = np.maximum(np.maximum(up_s0, up_s1), up_s2)
        dn_s_max_arr = np.maximum(np.maximum(dn_s0, dn_s1), dn_s2)
        for k_u in range(len(up_idx)):
            if float(up_s_max_arr[k_u]) <= ch_h - 1e-6:
                continue
            u_smin = float(up_s_min_arr[k_u])
            u_xmin, u_xmax = float(up_xmin[k_u]), float(up_xmax[k_u])
            u_ymin, u_ymax = float(up_ymin[k_u]), float(up_ymax[k_u])
            u_xy = up_xy[k_u]
            u_edges = (
                (float(u_xy[0, 0]), float(u_xy[0, 1]), float(u_xy[1, 0]), float(u_xy[1, 1])),
                (float(u_xy[1, 0]), float(u_xy[1, 1]), float(u_xy[2, 0]), float(u_xy[2, 1])),
                (float(u_xy[2, 0]), float(u_xy[2, 1]), float(u_xy[0, 0]), float(u_xy[0, 1])),
            )
            f_u = int(up_idx[k_u])
            nu = unit_n[f_u]
            nu_a = float(np.dot(nu, axis))
            g_u = -(nu - nu_a * axis) / nu_a
            uq0, uq1, uq2 = up_r0[k_u], up_r1[k_u], up_r2[k_u]
            us0, us1, us2, ua2 = float(up_s0[k_u]), float(up_s1[k_u]), float(up_s2[k_u]), float(up_area2[k_u])
            for k_d in dn_roof_indices:
                if u_smin - max(ch_h, float(dn_s_max_arr[k_d])) >= min_occlusal_cap - 1e-9:
                    continue
                if (
                    u_xmax < float(dn_xmin[k_d])
                    or float(dn_xmax[k_d]) < u_xmin
                    or u_ymax < float(dn_ymin[k_d])
                    or float(dn_ymax[k_d]) < u_ymin
                ):
                    continue
                d_xy = dn_xy[k_d]
                d_edges = (
                    (float(d_xy[0, 0]), float(d_xy[0, 1]), float(d_xy[1, 0]), float(d_xy[1, 1])),
                    (float(d_xy[1, 0]), float(d_xy[1, 1]), float(d_xy[2, 0]), float(d_xy[2, 1])),
                    (float(d_xy[2, 0]), float(d_xy[2, 1]), float(d_xy[0, 0]), float(d_xy[0, 1])),
                )
                for ax, ay, bx, by in u_edges:
                    abx, aby = bx - ax, by - ay
                    for cx, cy, dx, dy in d_edges:
                        cdx, cdy = dx - cx, dy - cy
                        denom_e = abx * cdy - aby * cdx
                        if abs(denom_e) <= 1e-18:
                            continue
                        acx, acy = cx - ax, cy - ay
                        t_e = (acx * cdy - acy * cdx) / denom_e
                        u_e = (acx * aby - acy * abx) / denom_e
                        if -1e-9 <= t_e <= 1.0 + 1e-9 and -1e-9 <= u_e <= 1.0 + 1e-9:
                            t_cl = max(0.0, min(1.0, t_e))
                            ix = ax + t_cl * abx
                            iy = ay + t_cl * aby
                            if ix * ix + iy * iy <= rad_tol_sq:
                                _eval_occlusal_ray(ix * e1 + iy * e2)
                # Circle-boundary minimizer of affine thickness (s_u(r) - s_d(r)) on ||r|| = ch_rad.
                f_d = int(dn_idx[k_d])
                nd = unit_n[f_d]
                nd_a = float(np.dot(nd, axis))
                g_d = -(nd - nd_a * axis) / nd_a
                g_diff = g_u - g_d
                gd_norm = float(np.linalg.norm(g_diff))
                if gd_norm > 1e-12:
                    r_star_ov = -(ch_rad / gd_norm) * g_diff
                    if (
                        _tb_point_in_projected_tri_s(r_star_ov, uq0, uq1, uq2, us0, us1, us2, axis, ua2) is not None
                        and _tb_point_in_projected_tri_s(
                            r_star_ov, dn_r0[k_d], dn_r1[k_d], dn_r2[k_d],
                            float(dn_s0[k_d]), float(dn_s1[k_d]), float(dn_s2[k_d]),
                            -axis, float(dn_area2[k_d]),
                        ) is not None
                    ):
                        _eval_occlusal_ray(r_star_ov)

    # 4. Exact O(F) SE(3)-invariant topological BFS in s > ch_h (P1-1: catches ANY open screw-access
    #    channel — straight, angled, or counterbored ASC — piercing from the carved Ti-base socket
    #    to the crown exterior, even when every vertical ray intersects solid wall!).
    if _tb_socket_connects_to_exterior_above(
        s_verts, r_xy_verts, cf, ch_rad, ch_h, s_crown_min, s_crown_max,
        dn_idx, dn_r0, dn_r1, dn_r2, dn_s0, dn_s1, dn_s2,
        up_r0, up_r1, up_r2, up_s0, up_s1, up_s2, up_area2, up_xmin, up_xmax, up_ymin, up_ymax,
        dn_area2, dn_xmin, dn_xmax, dn_ymin, dn_ymax,
        axis, e1, e2, tol_s,
    ):
        occlusal_disk_covered = False
        min_occlusal_cap = min(min_occlusal_cap, 0.0)

    if not math.isfinite(min_occlusal_cap):
        occlusal_disk_covered = False
        min_occlusal_cap = -ch_h
    elif not occlusal_disk_covered and min_occlusal_cap > 0.0:
        min_occlusal_cap = 0.0

    # P2-08 / P2-30: Directional axis-projected float64 ULP roundoff policy so translating along
    # an unrelated/orthogonal coordinate (e.g. y=+1000 for z-axis cap) cannot relax sub-limit thresholds.
    world_mag = np.maximum(np.max(np.abs(cv), axis=0), np.abs(platform))
    radial_proj = np.sqrt(np.maximum(0.0, 1.0 - axis * axis))
    scale_radial = max(1.0, float(np.dot(world_mag, radial_proj)), ch_rad)
    scale_axial = max(1.0, float(np.dot(world_mag, np.abs(axis))), ch_h)
    eps_rad = 2.5 * sys.float_info.epsilon * scale_radial
    eps_ax = 2.5 * sys.float_info.epsilon * scale_axial
    if 0.0 < ch_rad - min_radial_dist <= eps_rad:
        min_radial_dist = float(ch_rad)
    f_target_rad = Fraction(ch_rad) + Fraction(req_rad_wall)
    target_rad_dist = float(f_target_rad)
    if Fraction(target_rad_dist) < f_target_rad:
        target_rad_dist = math.nextafter(target_rad_dist, math.inf)
    if 0.0 < target_rad_dist - min_radial_dist <= eps_rad:
        min_radial_dist = target_rad_dist
    min_radial_wall = float(Fraction(min_radial_dist) - Fraction(ch_rad))
    if min_radial_dist == target_rad_dist and min_radial_wall > req_rad_wall and min_radial_wall - req_rad_wall <= eps_rad:
        min_radial_wall = float(req_rad_wall)

    if occlusal_disk_covered:
        if 0.0 < -min_occlusal_cap <= eps_ax:
            min_occlusal_cap = 0.0
        if 0.0 < req_occ_cap - min_occlusal_cap <= eps_ax:
            min_occlusal_cap = float(req_occ_cap)

    # Guard finiteness BEFORE every classification so NaN/Inf can never enter PASS.
    for val in (min_radial_dist, min_radial_wall, min_occlusal_cap, seating_gap, socket_radial_interference):
        if not math.isfinite(val):
            raise CrownTiBaseError("Non-finite Ti-base seating QC metric")

    has_seat_gap = bool(seating_gap > _TB_V291_SEATING_TOL_MM)
    has_rad_interf = bool(socket_radial_interference > _TB_V291_SEATING_TOL_MM)
    axial_seated = bool((not has_seat_gap) and (not has_rad_interf))
    rad_perf = bool(min_radial_wall < 0.0)
    occ_perf = bool((min_occlusal_cap < 0.0) or (not occlusal_disk_covered))
    chimney_perforated = bool(rad_perf or occ_perf)
    radial_wall_ok = bool((not rad_perf) and (min_radial_wall >= req_rad_wall))
    occlusal_cap_ok = bool((not occ_perf) and (min_occlusal_cap >= req_occ_cap))

    violations: List[str] = []
    if has_seat_gap:
        violations.append("axial_seating_gap")
    if has_rad_interf:
        violations.append("socket_radial_interference")
    if rad_perf:
        violations.append("chimney_radial_perforation")
    elif not radial_wall_ok:
        violations.append("radial_wall_below_min")
    if occ_perf:
        violations.append("chimney_occlusal_perforation")
    elif not occlusal_cap_ok:
        violations.append("occlusal_cap_below_min")

    overall_status = "PASS" if (axial_seated and not chimney_perforated and radial_wall_ok and occlusal_cap_ok) else "FAIL"

    return TiBaseSeatingQC(
        chimney_radius_mm=float(ch_rad),
        chimney_height_mm=float(ch_h),
        min_radial_distance_mm=float(min_radial_dist),
        min_radial_wall_mm_measured=float(min_radial_wall),
        min_occlusal_cap_mm_measured=float(min_occlusal_cap),
        axial_seating_gap_mm=float(seating_gap),
        required_radial_wall_mm=float(req_rad_wall),
        required_occlusal_cap_mm=float(req_occ_cap),
        axial_seated=axial_seated,
        occlusal_disk_covered=occlusal_disk_covered,
        chimney_perforated=chimney_perforated,
        radial_wall_ok=radial_wall_ok,
        occlusal_cap_ok=occlusal_cap_ok,
        overall_status=overall_status,
        violations=tuple(violations),
        crown_id=clean_cid,
        socket_radial_interference_mm=float(socket_radial_interference),
    )

"""Geometry core: clearance, ridge width, deficit, planned augmentation volume.

Nguyên tắc:
- Đầu vào là mask nhị phân trên CÙNG lưới với Volume (cùng shape + affine).
- Tọa độ implant là LPS mm. Không có hằng số lâm sàng mặc định: độ dày thành
  xương tối thiểu và ngân sách sai số là tham số BẮT BUỘC do bác sĩ cấu hình.
- Kết quả luôn mang theo định nghĩa phép đo và sai số rời rạc hóa.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .dicom_io import Volume
from .grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine


@dataclass(frozen=True)
class Implant:
    entry_lps: tuple[float, float, float]   # tâm platform
    apex_lps: tuple[float, float, float]    # tâm đáy
    diameter_mm: float
    catalog_ref: str | None = None          # None = không thuộc catalog thật -> không được đề xuất

    @property
    def length_mm(self) -> float:
        return float(np.linalg.norm(np.subtract(self.apex_lps, self.entry_lps)))

    @property
    def axis(self) -> np.ndarray:
        v = np.subtract(self.apex_lps, self.entry_lps)
        return v / np.linalg.norm(v)


def _unpack_mask(
    mask: LabelMap | np.ndarray,
    vol: Volume,
    name: str,
    mask_affine: np.ndarray | None = None,
    *,
    require_bool: bool = True,
) -> np.ndarray:
    """Giải gói mask (``LabelMap`` hoặc ``ndarray`` + ``mask_affine``) và xác thực lưới.

    - Nếu ``mask`` là ``LabelMap``: kiểm tra ``mask.affine`` khớp ``vol.affine`` (và nếu
      ``mask_affine`` cũng được truyền thì phải hợp lệ và khớp ``mask.affine``).
    - Nếu ``mask`` là ``np.ndarray`` trần và có ``mask_affine``: kiểm tra ``mask_affine``
      hợp lệ và khớp ``vol.affine``.
    - Nếu ``mask`` là ``np.ndarray`` trần không kèm ``mask_affine``: đường tương thích ngược
      (phát ``DeprecationWarning``), vẫn kiểm tra ``vol.affine``, shape và dtype.
    """
    if isinstance(mask, LabelMap):
        if mask_affine is not None:
            assert_affine_matches(mask_affine, mask.affine, f"{name} (mask_affine vs LabelMap)")
        assert_affine_matches(mask.affine, vol.affine, name)
        arr = mask.data
    else:
        if not isinstance(mask, np.ndarray):
            raise GeometryError(
                f"{name}: phải là LabelMap hoặc numpy.ndarray, nhận {type(mask).__name__}"
            )
        if mask_affine is not None:
            assert_affine_matches(mask_affine, vol.affine, name)
        else:
            validate_voxel_affine(vol.affine, name="volume.affine")
            warnings.warn(
                f"{name}: truyền ndarray trần không kèm affine đã lỗi thời; "
                "hãy bọc bằng LabelMap hoặc truyền *_affine tường minh.",
                DeprecationWarning,
                stacklevel=3,
            )
        arr = mask

    if arr.shape != vol.data.shape:
        raise GeometryError(f"{name}: shape {arr.shape} khác volume {vol.data.shape}")
    if require_bool and arr.dtype != np.dtype(bool):
        raise GeometryError(f"{name}: phải là mask bool, nhận {arr.dtype}")
    return arr


def _orthonormal(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def implant_surface_points(imp: Implant, step_mm: float = 0.1) -> np.ndarray:
    """Điểm mẫu trên bề mặt khối trụ bao (envelope) của implant: thân + đáy + mặt trên."""
    e, a, r = np.array(imp.entry_lps), np.array(imp.apex_lps), imp.diameter_mm / 2
    u, w = _orthonormal(imp.axis)
    n_ang = max(24, int(2 * np.pi * r / step_mm))
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w
    ts = np.linspace(0, 1, max(2, int(imp.length_mm / step_mm) + 1))
    side = (e + ts[:, None, None] * (a - e)) + r * ring[None]
    radii = np.linspace(0, r, max(2, int(r / step_mm) + 1))
    disk = radii[:, None, None] * ring[None]
    caps = np.concatenate([(a + disk).reshape(-1, 3), (e + disk).reshape(-1, 3)])
    return np.concatenate([side.reshape(-1, 3), caps])


def clearance_to_structure(
    imp: Implant,
    structure: LabelMap | np.ndarray,
    vol: Volume,
    *,
    error_budget_mm: float,
    structure_name: str,
    mask_affine: np.ndarray | None = None,
) -> dict:
    """Khoảng cách nhỏ nhất từ bề mặt implant tới bề mặt cấu trúc (mm).

    ``structure`` nên là ``LabelMap`` (hoặc ``ndarray`` bool kèm ``mask_affine``) trên cùng
    lưới (shape + affine) với ``vol``. Lệch affine hoặc shape sẽ raise ``GeometryError``.
    distance field = EDT (mm, theo spacing thật) tới tâm voxel thuộc cấu trúc;
    trừ nửa voxel để xấp xỉ bề mặt mask. error_budget_mm là bắt buộc — báo cáo cả
    giá trị đo và giá trị sau khi trừ ngân sách sai số.
    """
    struct_mask = _unpack_mask(
        structure, vol, structure_name, mask_affine=mask_affine, require_bool=True
    )
    if not struct_mask.any():
        raise GeometryError(f"{structure_name}: mask rỗng — không thể đo, không được báo 'an toàn'")
    sx, sy, sz = vol.spacing
    dist = ndimage.distance_transform_edt(~struct_mask, sampling=(sz, sy, sx))
    pts = implant_surface_points(imp)
    ijk = vol.lps_to_index(pts)
    shape = np.array(vol.data.shape)[::-1]  # (ni, nj, nk)
    if np.any(ijk < 0) or np.any(ijk > shape - 1):
        raise GeometryError("Implant nằm (một phần) ngoài FOV — không đo")
    d = ndimage.map_coordinates(dist, ijk[:, ::-1].T, order=1)
    surface_hit = ndimage.map_coordinates(struct_mask.astype(np.uint8), ijk[:, ::-1].T, order=0).any()
    interior_hit = _structure_inside_implant(imp, struct_mask, vol)
    collision = bool(surface_hit or interior_hit)
    half_voxel = 0.5 * max(vol.spacing)
    measured = 0.0 if collision else max(0.0, float(d.min() - half_voxel))
    k = int(np.argmin(d))
    return {
        "type": f"clearance_{structure_name}",
        "definition": "min distance implant envelope surface -> structure mask surface (EDT, LPS mm)",
        "value_mm": round(measured, 3),
        "collision": collision,
        "interior_overlap": bool(interior_hit),
        "contact_within_discretization": (not collision) and measured < half_voxel,
        "error_budget_mm": error_budget_mm,
        "value_after_budget_mm": round(measured - error_budget_mm, 3),
        "discretization_mm": round(half_voxel, 3),
        "closest_implant_point_lps": [round(float(x), 3) for x in pts[k]],
    }


def _structure_inside_implant(imp: Implant, structure: np.ndarray, vol: Volume) -> bool:
    """Có voxel cấu trúc nào nằm TRONG khối trụ implant không (bắt ca cấu trúc nhỏ nằm gọn trong thân,
    mà lấy mẫu bề mặt bỏ sót)."""
    e, a, r = np.array(imp.entry_lps), np.array(imp.apex_lps), imp.diameter_mm / 2
    corners = np.array([[x, y, z] for x in (min(e[0], a[0]) - r, max(e[0], a[0]) + r)
                        for y in (min(e[1], a[1]) - r, max(e[1], a[1]) + r)
                        for z in (min(e[2], a[2]) - r, max(e[2], a[2]) + r)])
    ijk = vol.lps_to_index(corners)
    lo = np.clip(np.floor(ijk.min(0)).astype(int) - 1, 0, None)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, np.array(structure.shape)[::-1])
    sub = structure[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    kk, jj, ii = np.nonzero(sub)
    if kk.size == 0:
        return False
    pts = vol.index_to_lps(np.c_[ii + lo[0], jj + lo[1], kk + lo[2]])
    ax = imp.axis
    t = (pts - e) @ ax
    radial = np.linalg.norm((pts - e) - np.outer(t, ax), axis=1)
    return bool(np.any((t >= 0) & (t <= imp.length_mm) & (radial <= r)))


def width_profile(
    bone: LabelMap | np.ndarray,
    vol: Volume,
    imp: Implant,
    bl_dir_lps,
    depths_mm,
    *,
    step_mm: float = 0.05,
    max_half_mm: float = 15.0,
    mask_affine: np.ndarray | None = None,
) -> list[dict]:
    """Chiều rộng xương theo hướng ngoài–trong (bl_dir), trực giao trục implant, tại nhiều độ sâu.

    ``bone`` nên là ``LabelMap`` (hoặc ``ndarray`` bool kèm ``mask_affine``) trùng lưới ``vol``.
    Fail closed: khi điểm trục tại một độ sâu nằm ngoài xương, trả ``width_mm=None`` và
    ``axis_in_bone=False`` (không bao giờ trả 0.0).
    """
    bone_mask = _unpack_mask(bone, vol, "bone", mask_affine=mask_affine, require_bool=True)
    bl = np.asarray(bl_dir_lps, float)
    bl = bl - np.dot(bl, imp.axis) * imp.axis   # chiếu về mặt phẳng trực giao trục
    norm_bl = float(np.linalg.norm(bl))
    if not np.isfinite(norm_bl) or norm_bl <= 1e-9:
        raise GeometryError("bl_dir_lps không hợp lệ hoặc song song trục implant")
    bl /= norm_bl
    bone_u8 = bone_mask.astype(np.uint8)
    ts = np.arange(-max_half_mm, max_half_mm + step_mm / 2, step_mm)
    out = []
    for dep in depths_mm:
        c = np.array(imp.entry_lps) + dep * imp.axis
        pts = c + ts[:, None] * bl
        ijk = vol.lps_to_index(pts)
        vals = ndimage.map_coordinates(bone_u8, ijk[:, ::-1].T, order=0, cval=0)
        mid = len(ts) // 2
        if not vals[mid]:
            out.append({"depth_mm": dep, "width_mm": None, "axis_in_bone": False})
            continue
        lo = mid
        while lo > 0 and vals[lo - 1]:
            lo -= 1
        hi = mid
        while hi < len(vals) - 1 and vals[hi + 1]:
            hi += 1
        if lo == 0 or hi == len(vals) - 1:
            raise GeometryError("Đường đo chạm biên — tăng max_half_mm hoặc kiểm tra mask")
        out.append({"depth_mm": dep, "width_mm": round((hi - lo + 1) * step_mm, 3), "axis_in_bone": True})
    return out


def width_deficit(profile: list[dict], implant_diameter_mm: float, min_wall_mm: float) -> list[dict]:
    """Thiếu bao nhiêu mm chiều rộng so với yêu cầu hình học D + 2*wall.

    min_wall_mm KHÔNG có mặc định: phải do bác sĩ cấu hình theo hãng trụ/ca.
    Đây là thiếu hụt hình học so với một phương án, không phải chỉ định ghép.
    Fail closed: nếu ``width_mm`` là ``None`` thì ``deficit_mm`` là ``None``.
    """
    req = implant_diameter_mm + 2 * min_wall_mm
    out = []
    for p in profile:
        w = p["width_mm"]
        deficit = None if (w is None or p.get("axis_in_bone") is False) else round(max(0.0, req - w), 3)
        out.append({**p, "required_mm": req, "deficit_mm": deficit})
    return out


def rasterize_occupancy(region_fn, vol: Volume, bbox_lps, supersample: int = 5) -> np.ndarray:
    """Tỷ lệ chiếm chỗ [0,1] của một vùng (hàm LPS -> bool) trong từng voxel, lấy mẫu s^3 điểm/voxel.

    Dùng cho vùng bác sĩ vẽ (target graft). Đếm voxel nhị phân theo tâm voxel gây lỗi
    'fencepost' lớn khi vùng mỏng chỉ vài voxel — đã đo được +22% trên phantom 72 mm³.
    bbox_lps: ((xmin,ymin,zmin),(xmax,ymax,zmax)) bao vùng — BẮT BUỘC; chỉ tính trong khối con
    (CBCT thật ~10^8 voxel: tính toàn lưới sẽ hết RAM trên máy 16 GB).
    """
    shape = vol.data.shape
    occ = np.zeros(shape, np.float32)
    (x0, y0, z0), (x1, y1, z1) = bbox_lps
    corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    ijk = vol.lps_to_index(corners)
    lo = np.clip(np.floor(ijk.min(0)).astype(int) - 1, 0, None)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, np.array(shape)[::-1])
    if np.any(hi <= lo):
        raise GeometryError("bbox vùng ghép nằm ngoài volume")
    k, j, i = np.meshgrid(np.arange(lo[2], hi[2], dtype=float), np.arange(lo[1], hi[1], dtype=float),
                          np.arange(lo[0], hi[0], dtype=float), indexing="ij")
    block = np.zeros(k.shape, np.float32)
    offs = (np.arange(supersample) + 0.5) / supersample - 0.5
    A = vol.affine
    for oi in offs:
        for oj in offs:
            for ok in offs:
                ii, jj, kk = i + oi, j + oj, k + ok
                x = A[0, 0] * ii + A[0, 1] * jj + A[0, 2] * kk + A[0, 3]
                y = A[1, 0] * ii + A[1, 1] * jj + A[1, 2] * kk + A[1, 3]
                z = A[2, 0] * ii + A[2, 1] * jj + A[2, 2] * kk + A[2, 3]
                block += region_fn(x, y, z)
    occ[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] = block / supersample ** 3
    return occ


def planned_augmentation(
    target_bone: LabelMap | np.ndarray,
    current_bone: LabelMap | np.ndarray,
    vol: Volume,
    roi: LabelMap | np.ndarray | None = None,
    *,
    target_affine: np.ndarray | None = None,
    current_affine: np.ndarray | None = None,
    roi_affine: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """PlannedAugmentation = TargetBone \\ CurrentBone (trong ROI).

    ``target_bone``: ``LabelMap`` bool HOẶC occupancy float [0, 1] kèm ``target_affine``
    (khuyến nghị — xem ``rasterize_occupancy``).
    ``current_bone``: ``LabelMap`` bool (hoặc ``ndarray`` bool kèm ``current_affine``) từ
    segmentation đã duyệt.
    ``roi``: tùy chọn, ``LabelMap`` bool (hoặc ``ndarray`` bool kèm ``roi_affine``).
    """
    curr_mask = _unpack_mask(
        current_bone, vol, "current_bone", mask_affine=current_affine, require_bool=True
    )
    target_arr = _unpack_mask(
        target_bone, vol, "target_bone", mask_affine=target_affine, require_bool=False
    )
    if not (
        target_arr.dtype == np.dtype(bool)
        or np.issubdtype(target_arr.dtype, np.floating)
        or np.issubdtype(target_arr.dtype, np.integer)
    ):
        raise GeometryError(
            f"target_bone: phải là mask bool hoặc occupancy số thực [0, 1], nhận {target_arr.dtype}"
        )
    tgt = target_arr.astype(np.float32)
    if not np.all(np.isfinite(tgt)) or tgt.min() < 0 or tgt.max() > 1:
        raise GeometryError("target_bone occupancy ngoài [0,1]")
    frac = tgt * (~curr_mask)
    roi_mask: np.ndarray | None = None
    if roi is not None:
        roi_mask = _unpack_mask(roi, vol, "roi", mask_affine=roi_affine, require_bool=True)
        frac = frac * roi_mask
    elif roi_affine is not None:
        raise GeometryError("roi_affine được truyền nhưng roi là None")
    removed = curr_mask & (tgt < 0.5)
    if roi_mask is not None:
        removed &= roi_mask
    sx, sy, sz = vol.spacing
    vv = sx * sy * sz
    aug = frac >= 0.5
    mm3 = float(frac.sum()) * vv
    # Biên bất định: mặt tiếp giáp với xương hiện hữu (mask nhị phân) lệch tới ±1/2 voxel.
    edge = aug & ndimage.binary_dilation(curr_mask)
    unc = 0.5 * float(edge.sum()) * vv
    return aug, {
        "voxel_count": int(aug.sum()),
        "voxel_volume_mm3": vv,
        "planned_volume_mm3": round(mm3, 3),
        "planned_volume_cm3": round(mm3 / 1000.0, 6),
        "discretization_uncertainty_mm3": round(unc, 3),
        "target_removes_existing_bone_voxels": int(removed.sum()),
        "not_a_biological_prediction": True,
        "note": "Thể tích hình học dự kiến; không phải lượng vật liệu, không dự đoán tiêu/tái tạo xương.",
    }

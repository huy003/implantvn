"""Synthetic IOS + CBCT dental arch phantom in CBCT_LPS (mm) with analytic ground truth.

100% SYNTHETIC — KHÔNG phải dữ liệu bệnh nhân.
Mô phỏng một hàm dưới tổng hợp (12 răng bất đối xứng dọc cung hình chữ U trong CBCT_LPS):
- +X = Left (trái bệnh nhân), +Y = Posterior (sau), +Z = Superior (trên).
- Mỗi răng là một khối 3D tham số có đỉnh múi răng và rãnh nhai bất đối xứng (không có
  đối xứng gương trái–phải hay đối xứng xoay trụ), tách làm bề mặt mão răng chuẩn
  (vertices/faces với pháp tuyến hướng ra ngoài) và volume CBCT DICOM (tùy chọn).
- Hỗ trợ các kịch bản lỗi/thử thách thực tế của AREG_IOSCBCT (xem I008):
  - `missing_teeth`: khuyết răng (mặc định 1 răng, hoặc chỉ giữ 2 răng để test ít răng)
  - `reflect`: phản chiếu gương (det(R) = -1)
  - `scale_factor`: sai tỷ lệ / sai đơn vị (×1000, ÷25.4, ×1.15)
  - `metal_artifact`: chụp/mão kim loại (>3000 HU) + tia nhiễu trên 1 răng không phải đích
  - `invert_winding`: đảo chiều cuốn tam giác trên lưới IOS (pháp tuyến hướng vào trong)
- Tách bạch `fit_landmarks_*` (dùng cho bước khởi tạo) và `eval_landmarks_*` (giữ lại,
  không nhiễu, chỉ dùng để đo Target Registration Error - TRE giải tích).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
from scipy.spatial.transform import Rotation

from ivn.frames import apply, assert_rigid

# Vùng bao chuẩn cho volume CBCT tổng hợp (CBCT_LPS, mm)
ARCH_BOX_MIN = np.array([-36.0, -28.0, -32.0], dtype=float)
ARCH_BOX_MAX = np.array([36.0, 28.0, -4.0], dtype=float)
DEFAULT_CBCT_SPACING = (0.35, 0.35, 0.40)  # (sx, sy, sz) mm — bất đẳng hướng như CBCT thật

# Cường độ giả lập (không phải HU chuẩn hiệu chuẩn, chỉ giữ phân tách tương đối như CBCT)
AIR_INTENSITY = -1000.0
SOFT_TISSUE_INTENSITY = 50.0
ALVEOLAR_BONE_INTENSITY = 1050.0
ENAMEL_INTENSITY = 2500.0
METAL_CORE_INTENSITY = 12000.0
METAL_STREAK_BRIGHT = 5500.0
METAL_STREAK_DARK = -800.0


@dataclass(frozen=True)
class _ToothSpec:
    tooth_id: int
    u_param: float
    center_lps: np.ndarray
    axes_local_to_lps: np.ndarray  # 3x3 cột [buccal_dir, mesiodistal_dir, occlusal_dir], det=+1
    semi_axes_mm: tuple[float, float, float]  # (rx_buccolingual, ry_mesiodistal, rz_occlusal)
    cusp_coeffs: tuple[float, float, float, float]  # (a1, a2, a3, a4) phá đối xứng gương


def _build_icosphere(subdivisions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Tạo lưới cầu đơn vị đóng kín đều tam giác (không suy biến cực, 2-manifold)."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int64,
    )

    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}
        vert_list = verts.tolist()
        new_faces = []

        def _midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            pa = vert_list[a]
            pb = vert_list[b]
            pm = np.array([(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5])
            pm /= np.linalg.norm(pm)
            idx = len(vert_list)
            vert_list.append(pm.tolist())
            mid_cache[key] = idx
            return idx

        for i0, i1, i2 in faces:
            m01 = _midpoint(int(i0), int(i1))
            m12 = _midpoint(int(i1), int(i2))
            m20 = _midpoint(int(i2), int(i0))
            new_faces.extend(
                [
                    [int(i0), m01, m20],
                    [int(i1), m12, m01],
                    [int(i2), m20, m12],
                    [m01, m12, m20],
                ]
            )
        verts = np.asarray(vert_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)

    # Bảo đảm chiều cuốn hướng ra ngoài
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    flip = np.sum(cross * centers, axis=1) < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return verts, faces


def _arch_centerline(u: float) -> tuple[np.ndarray, np.ndarray]:
    """Đường tâm cung răng hàm dưới bất đối xứng trong CBCT_LPS (mm) và vector tiếp tuyến."""
    angle = 1.50 * u
    x = 27.5 * np.sin(angle) + 0.90 * (u ** 2)
    y = -21.5 + 48.0 * (1.0 - np.cos(angle)) * 0.68 + 1.45 * u
    z = -17.0 + 1.5 * u + 1.2 * (u ** 2)

    dx = 27.5 * 1.50 * np.cos(angle) + 1.80 * u
    dy = 48.0 * 0.68 * 1.50 * np.sin(angle) + 1.45
    dz = 1.5 + 2.4 * u
    tangent = np.array([dx, dy, dz], dtype=np.float64)
    tangent /= np.linalg.norm(tangent)
    return np.array([x, y, z], dtype=np.float64), tangent


def _build_arch_specs() -> list[_ToothSpec]:
    """Định nghĩa 12 răng bất đối xứng dọc cung hàm dưới (chỉ số 0..11), tuyệt đối không giao cắt."""
    # Khoảng cách u không đối xứng hai bên cung răng (đảm bảo khe hở giữa mọi cặp răng kề)
    u_vals = (-0.98, -0.81, -0.64, -0.47, -0.29, -0.10, 0.10, 0.29, 0.47, 0.65, 0.82, 1.00)
    # Kích thước (buccolingual, mesiodistal, occlusal_half_height) thực tế, không chồng lấn
    semi_axes_table = (
        (4.1, 3.4, 3.9),  # 0: răng cối lớn bên phải
        (4.3, 3.5, 4.1),  # 1: răng cối lớn kế (cũng dùng cho metal_artifact khi bật)
        (3.6, 2.9, 4.3),  # 2: tiền cối 2 phải
        (3.4, 2.7, 4.5),  # 3: tiền cối 1 phải
        (3.1, 2.6, 4.9),  # 4: nanh phải
        (2.6, 2.3, 4.5),  # 5: cửa phải
        (2.8, 2.4, 4.4),  # 6: vùng mất răng mặc định (missing_teeth=(6,))
        (3.3, 2.7, 4.7),  # 7: nanh trái
        (3.6, 2.9, 4.3),  # 8: tiền cối 1 trái
        (3.8, 3.0, 4.2),  # 9: tiền cối 2 trái
        (4.4, 3.6, 3.8),  # 10: cối lớn 1 trái
        (4.2, 3.4, 3.6),  # 11: cối lớn 2 trái
    )
    # Hệ số điều biến múi răng bất đối xứng (a1..a4) cho từng răng
    cusp_table = (
        (0.18, 0.11, -0.08, 0.12),
        (0.20, -0.10, 0.09, -0.13),
        (0.16, 0.13, 0.07, 0.11),
        (0.15, 0.12, -0.09, -0.10),
        (0.10, 0.16, 0.06, 0.12),
        (0.08, 0.11, -0.06, -0.08),
        (0.09, -0.13, 0.08, 0.11),
        (0.12, -0.15, -0.07, -0.12),
        (0.17, -0.12, 0.09, 0.12),
        (0.19, 0.10, -0.10, -0.11),
        (0.21, -0.14, 0.09, 0.14),
        (0.19, 0.12, 0.10, -0.13),
    )

    specs: list[_ToothSpec] = []
    for idx, (u, semi_axes, cusps) in enumerate(zip(u_vals, semi_axes_table, cusp_table)):
        center, tangent = _arch_centerline(u)
        # Hướng buccal hướng ra ngoài cung (trong mặt phẳng XY) + nghiêng nhẹ bất đối xứng
        up_approx = np.array([0.06 * np.sin(2.5 * u), 0.04 * u, 1.0], dtype=np.float64)
        up_approx /= np.linalg.norm(up_approx)
        buccal = np.cross(tangent, up_approx)
        buccal /= np.linalg.norm(buccal)
        # Đảo dấu nếu vector chỉ vào tâm cung; nếu cần đảo cả tangent để occlusal luôn hướng +Z
        if np.dot(buccal[:2], center[:2] - np.array([0.0, 2.0])) < 0.0:
            buccal = -buccal
        if np.dot(np.cross(buccal, tangent), up_approx) < 0.0:
            tangent = -tangent
        occlusal = np.cross(buccal, tangent)
        occlusal /= np.linalg.norm(occlusal)
        tangent = np.cross(occlusal, buccal)
        tangent /= np.linalg.norm(tangent)
        rot = np.column_stack([buccal, tangent, occlusal])
        specs.append(
            _ToothSpec(
                tooth_id=idx,
                u_param=u,
                center_lps=center,
                axes_local_to_lps=rot,
                semi_axes_mm=semi_axes,
                cusp_coeffs=cusps,
            )
        )
    return specs


_ARCH_SPECS = _build_arch_specs()


def _tooth_radial_scale(u_dir: np.ndarray, cusp_coeffs: tuple[float, float, float, float]) -> np.ndarray:
    """Hệ số bán kính hình sao rho(u) tạo múi răng và rãnh nhai bất đối xứng."""
    ux = u_dir[..., 0]
    uy = u_dir[..., 1]
    uz = u_dir[..., 2]
    uz_pos = np.maximum(uz, 0.0)
    a1, a2, a3, a4 = cusp_coeffs
    cusp = (
        a1 * (ux ** 2 - uy ** 2) * (uz_pos ** 2)
        + a2 * ux * (uz_pos ** 2)
        + a3 * uy * (uz_pos ** 2)
        + a4 * ux * uy * uz_pos
    )
    fossa = -0.18 * (uz_pos ** 4)
    return 1.0 + cusp + fossa


def _eval_tooth_surface_point(spec: _ToothSpec, local_dir: tuple[float, float, float]) -> np.ndarray:
    """Tính chính xác điểm trên bề mặt giải tích của răng trong CBCT_LPS (mm)."""
    u = np.asarray(local_dir, dtype=np.float64)
    u = u / np.linalg.norm(u)
    rho = float(_tooth_radial_scale(u, spec.cusp_coeffs))
    rx, ry, rz = spec.semi_axes_mm
    p_local = np.array([rx * rho * u[0], ry * rho * u[1], rz * rho * u[2]], dtype=np.float64)
    return spec.center_lps + spec.axes_local_to_lps @ p_local


def _build_tooth_mesh(spec: _ToothSpec, unit_verts: np.ndarray, unit_faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sinh lưới mão răng kín trong CBCT_LPS từ cầu đơn vị."""
    rho = _tooth_radial_scale(unit_verts, spec.cusp_coeffs)
    rx, ry, rz = spec.semi_axes_mm
    local_pts = np.column_stack(
        [
            rx * rho * unit_verts[:, 0],
            ry * rho * unit_verts[:, 1],
            rz * rho * unit_verts[:, 2],
        ]
    )
    world_pts = spec.center_lps[None, :] + local_pts @ spec.axes_local_to_lps.T
    return world_pts, unit_faces.copy()


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Tính pháp tuyến đỉnh có trọng số diện tích tam giác (thuần numpy)."""
    normals = np.zeros_like(vertices, dtype=np.float64)
    if len(faces) == 0 or len(vertices) == 0:
        return normals
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], face_n)
    np.add.at(normals, faces[:, 1], face_n)
    np.add.at(normals, faces[:, 2], face_n)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = norms > 1e-12
    normals[safe[:, 0]] /= norms[safe[:, 0]]
    return normals


def _make_grid_for_arch(spacing: tuple[float, float, float]) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Dựng affine voxel->CBCT_LPS và kích thước [k, j, i] phủ toàn cung răng."""
    sx, sy, sz = (float(s) for s in spacing)
    ext = ARCH_BOX_MAX - ARCH_BOX_MIN
    ni = int(round(ext[0] / sx)) + 1
    nj = int(round(ext[1] / sy)) + 1
    nk = int(round(ext[2] / sz)) + 1
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0] = sx
    aff[1, 1] = sy
    aff[2, 2] = sz
    aff[:3, 3] = ARCH_BOX_MIN
    return aff, (nk, nj, ni)


def _write_cbct_dicom_series(
    out_dir: Path,
    present_specs: list[_ToothSpec],
    *,
    metal_tooth_id: int | None,
    spacing: tuple[float, float, float],
    seed: int,
) -> dict:
    """Sinh và ghi chuỗi DICOM CBCT tổng hợp nhất quán với lưới bề mặt răng trong CBCT_LPS."""
    out_dir.mkdir(parents=True, exist_ok=True)
    aff, shape = _make_grid_for_arch(spacing)
    nk, nj, ni = shape
    sx, sy, sz = spacing
    x0, y0, z0 = ARCH_BOX_MIN

    xs = x0 + np.arange(ni, dtype=np.float64) * sx
    ys = y0 + np.arange(nj, dtype=np.float64) * sy
    zs = z0 + np.arange(nk, dtype=np.float64) * sz

    img = np.full(shape, AIR_INTENSITY, dtype=np.float32)

    # Lớp mô mềm bao quanh cung hàm (cung cấp voxel trong SOFT_TISSUE_BAND = [-300, 300])
    # và nền xương ổ hàm dưới bên dưới cổ răng (ALVEOLAR_BONE_INTENSITY = 1050 < enamel 2500).
    u_samples = np.linspace(-1.05, 1.05, 80)
    arch_pts = np.array([_arch_centerline(float(u))[0] for u in u_samples])  # (80, 3)

    gy, gx = np.meshgrid(ys, xs, indexing="ij")  # (nj, ni)
    dist2_xy = (
        (gx[:, :, None] - arch_pts[None, None, :, 0]) ** 2
        + (gy[:, :, None] - arch_pts[None, None, :, 1]) ** 2
    )
    min_dist_xy = np.sqrt(dist2_xy.min(axis=2))  # (nj, ni)
    soft_xy = min_dist_xy <= 11.5
    bone_xy = min_dist_xy <= 4.4

    soft_z = (zs >= -29.5) & (zs <= -9.0)
    bone_z = (zs >= -29.0) & (zs <= -20.5)
    img[soft_z] = np.where(soft_xy[None, :, :], SOFT_TISSUE_INTENSITY, AIR_INTENSITY)
    for k_idx in np.flatnonzero(bone_z):
        img[k_idx, bone_xy] = ALVEOLAR_BONE_INTENSITY

    # Raster hóa chính xác từng răng theo giải tích bên trong hộp bao cục bộ của răng đó
    for spec in present_specs:
        rx, ry, rz = spec.semi_axes_mm
        pad = 1.45 * max(rx, ry, rz) + 0.5
        i_min = max(0, int(np.floor((spec.center_lps[0] - pad - x0) / sx)))
        i_max = min(ni, int(np.ceil((spec.center_lps[0] + pad - x0) / sx)) + 1)
        j_min = max(0, int(np.floor((spec.center_lps[1] - pad - y0) / sy)))
        j_max = min(nj, int(np.ceil((spec.center_lps[1] + pad - y0) / sy)) + 1)
        k_min = max(0, int(np.floor((spec.center_lps[2] - pad - z0) / sz)))
        k_max = min(nk, int(np.ceil((spec.center_lps[2] + pad - z0) / sz)) + 1)
        if i_min >= i_max or j_min >= j_max or k_min >= k_max:
            continue

        zk, yj, xi = np.meshgrid(zs[k_min:k_max], ys[j_min:j_max], xs[i_min:i_max], indexing="ij")
        d_lps = np.stack(
            [xi - spec.center_lps[0], yj - spec.center_lps[1], zk - spec.center_lps[2]],
            axis=-1,
        )
        local = d_lps @ spec.axes_local_to_lps
        q = np.stack([local[..., 0] / rx, local[..., 1] / ry, local[..., 2] / rz], axis=-1)
        r = np.linalg.norm(q, axis=-1)
        safe_r = np.maximum(r, 1e-12)
        u_dir = q / safe_r[..., None]
        rho = _tooth_radial_scale(u_dir, spec.cusp_coeffs)
        # Chuyển r - rho về khoảng cách xuyên tâm xấp xỉ theo mm để tạo chuyển tiếp partial-volume
        # đúng tại biên r == rho -> mức nửa cực đại 0.5*(ENAMEL + SOFT_TISSUE) nằm chính xác trên mặt răng.
        ray_scale = np.sqrt((rx * u_dir[..., 0]) ** 2 + (ry * u_dir[..., 1]) ** 2 + (rz * u_dir[..., 2]) ** 2)
        radial_diff_mm = (r - rho) * ray_scale
        half_band_mm = 0.35
        alpha = np.clip(0.5 - 0.5 * radial_diff_mm / half_band_mm, 0.0, 1.0).astype(np.float32)
        target_val = (
            METAL_CORE_INTENSITY
            if (metal_tooth_id is not None and spec.tooth_id == metal_tooth_id)
            else ENAMEL_INTENSITY
        )
        sub = img[k_min:k_max, j_min:j_max, i_min:i_max]
        mask = alpha > 0.0
        sub[mask] = np.maximum(sub[mask], sub[mask] + alpha[mask] * (float(target_val) - sub[mask]))

    # Nhiễu kim loại dạng tia sáng/tối xuyên tâm quanh răng mang mão kim loại
    if metal_tooth_id is not None:
        m_spec = next((s for s in present_specs if s.tooth_id == metal_tooth_id), None)
        if m_spec is not None:
            mx, my, mz = m_spec.center_lps
            dx_grid = gx - mx
            dy_grid = gy - my
            r_xy = np.hypot(dx_grid, dy_grid)
            ang = np.arctan2(dy_grid, dx_grid)
            ray_mask = (r_xy > 3.0) & (r_xy <= 18.0)
            streak_pattern = np.cos(7.0 * ang + 0.4)
            bright_rays = ray_mask & (streak_pattern > 0.88)
            dark_rays = ray_mask & (streak_pattern < -0.88)
            decay = np.exp(-np.maximum(r_xy - 3.0, 0.0) / 8.0).astype(np.float32)
            z_band = np.abs(zs - mz) <= (m_spec.semi_axes_mm[2] + 1.0)
            for k_idx in np.flatnonzero(z_band):
                sl = img[k_idx]
                sl[bright_rays] = np.maximum(sl[bright_rays], METAL_STREAK_BRIGHT * decay[bright_rays])
                sl[dark_rays] = np.minimum(sl[dark_rays], METAL_STREAK_DARK * decay[dark_rays])

    rng = np.random.default_rng(seed + 101)
    img = img + rng.normal(0.0, 25.0, size=shape).astype(np.float32)
    pix = np.clip(np.round(img), -1024, 25000).astype(np.int16)

    series_uid, study_uid, for_uid = generate_uid(), generate_uid(), generate_uid()
    row_dir = (1.0, 0.0, 0.0)
    col_dir = (0.0, 1.0, 0.0)
    for k in range(nk):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.PatientName, ds.PatientID = "SYNTHETIC^IOS_CBCT_PHANTOM", "IVN-SYNTH-IOS-001"
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, for_uid
        ds.SeriesDescription = "SYNTHETIC PHANTOM - NOT PATIENT DATA"
        ds.InstanceNumber = int(nk - k)  # cố tình đảo để chứng minh ingest sắp theo vị trí vật lý
        ds.ImageOrientationPatient = [float(v) for v in (*row_dir, *col_dir)]
        ds.ImagePositionPatient = [float(v) for v in (aff @ np.array([0.0, 0.0, float(k), 1.0]))[:3]]
        ds.PixelSpacing = [sy, sx]
        ds.SliceThickness = sz
        ds.Rows, ds.Columns = nj, ni
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = 1, 0
        ds.PixelData = pix[k].tobytes()
        pydicom.dcmwrite(out_dir / f"{uuid.uuid4().hex}.dcm", ds, enforce_file_format=True)

    return {"affine": aff, "shape": shape, "spacing": spacing}


def _select_fit_and_eval_landmarks(present_specs: list[_ToothSpec]) -> tuple[np.ndarray, np.ndarray]:
    """Sinh hai tập landmark tách biệt tuyệt đối: fit_landmarks (khởi tạo) và eval_landmarks (giữ lại)."""
    fit_dirs = [
        (0.92, 0.18, -0.15),
        (0.65, -0.25, 0.72),
        (-0.92, -0.18, -0.15),
        (-0.65, 0.25, 0.72),
        (0.30, 0.82, 0.49),
        (-0.30, -0.82, -0.10),
    ]
    eval_dirs = [
        (-0.55, 0.45, 0.70),
        (0.55, -0.45, 0.70),
        (0.25, 0.62, 0.74),
        (-0.25, -0.62, 0.74),
        (0.70, 0.10, 0.71),
    ]

    n = len(present_specs)
    if n >= 6:
        fit_indices = sorted({int(round(i * (n - 1) / 5.0)) for i in range(6)})
        fit_pts = [
            _eval_tooth_surface_point(present_specs[ti], fit_dirs[k % len(fit_dirs)])
            for k, ti in enumerate(fit_indices)
        ]
        # Ưu tiên đặt eval landmarks trên các răng khác (hoặc múi hoàn toàn khác) để tách biệt
        other_indices = [i for i in range(n) if i not in fit_indices]
        if len(other_indices) >= 4:
            eval_indices = [other_indices[int(round(k * (len(other_indices) - 1) / 3.0))] for k in range(4)]
        else:
            eval_indices = [i % n for i in range(4)]
        eval_pts = [
            _eval_tooth_surface_point(present_specs[ti], eval_dirs[k % len(eval_dirs)])
            for k, ti in enumerate(eval_indices)
        ]
    else:
        # Trường hợp ít răng (vd còn 2 răng): lấy nhiều điểm múi phân biệt trên các răng còn lại
        fit_pts = [
            _eval_tooth_surface_point(present_specs[k % n], fit_dirs[k % len(fit_dirs)])
            for k in range(4)
        ]
        eval_pts = [
            _eval_tooth_surface_point(present_specs[k % n], eval_dirs[k % len(eval_dirs)])
            for k in range(4)
        ]

    return np.asarray(fit_pts, dtype=np.float64), np.asarray(eval_pts, dtype=np.float64)


def make_ios_cbct_phantom(
    out_dir: str | Path | None = None,
    *,
    rotation_deg: tuple[float, float, float] = (12.0, -8.0, 25.0),
    translation_mm: tuple[float, float, float] = (15.0, -10.0, 8.0),
    noise_sd_mm: float = 0.05,
    landmark_noise_sd_mm: float | None = None,
    missing_teeth: tuple[int, ...] = (6,),
    reflect: bool = False,
    scale_factor: float = 1.0,
    metal_artifact: bool = False,
    invert_winding: bool = False,
    seed: int = 0,
) -> dict:
    """Tạo phantom cung răng IOS–CBCT tổng hợp trong hệ tọa độ chuẩn CBCT_LPS (mm).

    Ma trận đáp án giải tích ``gt_transform_ios_to_cbct`` là phép biến đổi cứng SE(3)
    biến điểm từ hệ IOS về hệ ``CBCT_LPS``: ``p_cbct = apply(gt_transform_ios_to_cbct, p_ios)``.
    Theo đó (trong ca chuẩn ``reflect=False, scale_factor=1.0``):
    - ``eval_landmarks_ios`` KHÔNG cộng nhiễu để kiểm tra TRE giải tích chính xác (< 1e-9 mm).
    - ``ios_vertices`` có nhiễu bề mặt Gaussian theo ``noise_sd_mm``.
    - ``fit_landmarks_ios`` có nhiễu Gaussian theo ``landmark_noise_sd_mm`` (mặc định
      bằng ``noise_sd_mm`` nếu ``None``; đặt 1.2–1.5 mm để buộc tinh chỉnh ICP).
    - Khi ``reflect=True``, hình học IOS bị lật gương theo trục X cục bộ (chiếu phản xạ
      có ``det = -1``), trong khi ``gt_transform_ios_to_cbct`` vẫn là ma trận SE(3) chuẩn.
    - Khi ``scale_factor != 1.0``, toàn bộ tọa độ IOS (đỉnh và landmark) bị nhân hệ số
      ``scale_factor`` (mô phỏng sai đơn vị m/mm, inch/mm, hoặc biến dạng tỷ lệ).
    """
    if scale_factor <= 0.0 or not np.isfinite(scale_factor):
        raise ValueError(f"scale_factor phải hữu hạn và > 0, nhận {scale_factor!r}")
    if noise_sd_mm < 0.0 or not np.isfinite(noise_sd_mm):
        raise ValueError(f"noise_sd_mm phải hữu hạn và >= 0, nhận {noise_sd_mm!r}")
    eff_lm_noise_mm = float(noise_sd_mm) if landmark_noise_sd_mm is None else float(landmark_noise_sd_mm)
    if eff_lm_noise_mm < 0.0 or not np.isfinite(eff_lm_noise_mm):
        raise ValueError(f"landmark_noise_sd_mm phải hữu hạn và >= 0, nhận {landmark_noise_sd_mm!r}")

    missing_set = {int(t) for t in missing_teeth}
    valid_ids = {s.tooth_id for s in _ARCH_SPECS}
    invalid_ids = missing_set - valid_ids
    if invalid_ids:
        raise ValueError(f"Chỉ số răng không hợp lệ {sorted(invalid_ids)}; hợp lệ trong [0, {len(_ARCH_SPECS) - 1}]")
    present_specs = [s for s in _ARCH_SPECS if s.tooth_id not in missing_set]
    if not present_specs:
        raise ValueError("Phải còn ít nhất 1 răng để tạo phantom cung răng")

    unit_verts, unit_faces = _build_icosphere(subdivisions=2)
    all_verts = []
    all_faces = []
    v_offset = 0
    for spec in present_specs:
        tv, tf = _build_tooth_mesh(spec, unit_verts, unit_faces)
        all_verts.append(tv)
        all_faces.append(tf + v_offset)
        v_offset += len(tv)

    cbct_vertices = np.vstack(all_verts).astype(np.float64)
    cbct_faces = np.vstack(all_faces).astype(np.int64)
    cbct_normals = _compute_vertex_normals(cbct_vertices, cbct_faces)

    fit_cbct, eval_cbct = _select_fit_and_eval_landmarks(present_specs)

    rot = Rotation.from_euler("xyz", rotation_deg, degrees=True).as_matrix()
    t_vec = np.asarray(translation_mm, dtype=np.float64)
    if t_vec.shape != (3,) or not np.all(np.isfinite(t_vec)):
        raise ValueError(f"translation_mm phải gồm 3 số hữu hạn, nhận {translation_mm!r}")

    gt_ios_to_cbct = np.eye(4, dtype=np.float64)
    gt_ios_to_cbct[:3, :3] = rot
    gt_ios_to_cbct[:3, 3] = t_vec
    assert_rigid(gt_ios_to_cbct, name="gt_transform_ios_to_cbct")

    inv_gt = np.linalg.inv(gt_ios_to_cbct)
    assert_rigid(inv_gt, name="inv_gt_cbct_to_ios")

    rng = np.random.default_rng(seed)

    # Đưa bề mặt CBCT về hệ IOS và cộng nhiễu bề mặt dọc theo pháp tuyến
    ios_verts_clean = apply(inv_gt, cbct_vertices)
    ios_normals_clean = _compute_vertex_normals(ios_verts_clean, cbct_faces)
    if noise_sd_mm > 0.0:
        surf_noise = rng.normal(0.0, noise_sd_mm, size=(len(ios_verts_clean), 1)) * ios_normals_clean
        ios_vertices = ios_verts_clean + surf_noise
    else:
        ios_vertices = ios_verts_clean.copy()

    if eff_lm_noise_mm > 0.0:
        fit_noise = rng.normal(0.0, eff_lm_noise_mm, size=fit_cbct.shape)
    else:
        fit_noise = np.zeros_like(fit_cbct)

    fit_ios = apply(inv_gt, fit_cbct) + fit_noise
    eval_ios = apply(inv_gt, eval_cbct)  # không nhiễu để kiểm tra TRE giải tích chính xác
    ios_faces = cbct_faces.copy()

    if reflect:
        mirror = np.array([-1.0, 1.0, 1.0], dtype=np.float64)
        ios_vertices = ios_vertices * mirror
        fit_ios = fit_ios * mirror
        eval_ios = eval_ios * mirror
        # Giữ pháp tuyến hướng ra ngoài trên lưới đã lật gương (trừ khi invert_winding=True đảo lại)
        ios_faces = ios_faces[:, [0, 2, 1]]

    if scale_factor != 1.0:
        ios_vertices = ios_vertices * float(scale_factor)
        fit_ios = fit_ios * float(scale_factor)
        eval_ios = eval_ios * float(scale_factor)

    if invert_winding:
        ios_faces = ios_faces[:, [0, 2, 1]]

    ios_normals = _compute_vertex_normals(ios_vertices, ios_faces)

    # Chọn răng không phải đích để gắn mão kim loại khi metal_artifact=True
    metal_tooth_id: int | None = None
    if metal_artifact:
        preferred = [s.tooth_id for s in present_specs if s.tooth_id == 1]
        if preferred:
            metal_tooth_id = preferred[0]
        else:
            # Tránh răng kề sát vùng khuyết nếu có thể bằng cách chọn răng đầu tiên còn lại
            metal_tooth_id = present_specs[0].tooth_id

    dicom_dir: Path | None = None
    dicom_meta: dict | None = None
    if out_dir is not None:
        dicom_dir = Path(out_dir)
        dicom_meta = _write_cbct_dicom_series(
            dicom_dir,
            present_specs,
            metal_tooth_id=metal_tooth_id,
            spacing=DEFAULT_CBCT_SPACING,
            seed=seed,
        )

    return {
        "gt_transform_ios_to_cbct": gt_ios_to_cbct,
        "ios_vertices": ios_vertices,
        "ios_faces": ios_faces,
        "ios_normals": ios_normals,
        "cbct_surface_vertices": cbct_vertices,
        "cbct_surface_faces": cbct_faces,
        "cbct_surface_normals": cbct_normals,
        "fit_landmarks_ios": fit_ios,
        "fit_landmarks_cbct": fit_cbct,
        "eval_landmarks_ios": eval_ios,
        "eval_landmarks_cbct": eval_cbct,
        "cbct_dicom_dir": dicom_dir,
        "tooth_count": len(present_specs),
        "params": {
            "frame": "CBCT_LPS",
            "total_arch_teeth": len(_ARCH_SPECS),
            "present_tooth_ids": tuple(s.tooth_id for s in present_specs),
            "missing_teeth": tuple(sorted(missing_set)),
            "rotation_deg": tuple(float(x) for x in rotation_deg),
            "translation_mm": tuple(float(x) for x in translation_mm),
            "noise_sd_mm": float(noise_sd_mm),
            "landmark_noise_sd_mm": float(eff_lm_noise_mm),
            "reflect": bool(reflect),
            "scale_factor": float(scale_factor),
            "metal_artifact": bool(metal_artifact),
            "metal_tooth_id": metal_tooth_id,
            "invert_winding": bool(invert_winding),
            "seed": int(seed),
            "chirality_det": -1.0 if reflect else 1.0,
            "dicom_meta": dicom_meta,
        },
    }

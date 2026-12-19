"""Nhập CBCT + IOS tại máy. Không lưu đường dẫn, tên gốc hay thẻ định danh DICOM."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO, Callable, Optional
from uuid import uuid4

import numpy as np

from ivn import bone_quality, frames, mesh_io, mesh_qc
from ivn.geom import dicom_io
from ivn.geom.grid import validate_voxel_affine
from ivn.mesh_ops import mesh_topology_report

from . import real_sample as rs
from .demo_case import MeshData, _find_repo_root
from .pano_step import PanoStepError, _validate_fdi_choice

_PATHWAYS = {"lower": "mandible", "upper": "maxilla"}
CLINIC_IOS_SUFFIXES: tuple[str, ...] = (".stl", ".ply", ".obj")
_DASHBOARD_SAFE_REASON_MAP: dict[str, str] = {
    "MISSING_OR_NON_HU_RESCALE_TYPE": "CBCT_UNCALIBRATED_DEFAULT",
    "CT_HU_TAG_CONFIRMED": "CT_TAG_CONFIRMED",
}
_CLEAN_SEG_MODEL_VERSION_RE = re.compile(r"^[A-Za-z0-9._@:+-]{1,128}$")
_CLEAN_SEG_SHA_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_ALLOWED_SEG_DEVICES = frozenset({"cpu", "cuda", "mps", "precomputed"})
_LOGGER = logging.getLogger(__name__)
_PROGRESS_ENV_KEY = "IVN_SEG_PROGRESS_FILE"
_PROGRESS_TAIL_READ_BYTES = 4096
_CANCEL_GRACE_SECONDS = 1.5
_TMP_CLEANUP_RETRIES = 3
_TMP_CLEANUP_DELAY_SECONDS = 0.2


def _cleanup_dir_with_retry(
    path: Path,
    *,
    max_attempts: int = _TMP_CLEANUP_RETRIES,
    delay_seconds: float = _TMP_CLEANUP_DELAY_SECONDS,
) -> None:
    """Remove temporary workspace retrying transient Windows file locks."""
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        if not path.exists():
            return
        try:
            shutil.rmtree(path)
            return
        except (PermissionError, OSError):
            if attempt + 1 < attempts:
                time.sleep(delay_seconds)
    shutil.rmtree(path, ignore_errors=True)


class ClinicImportError(rs.RealSampleError):
    """Message safe for the UI even when a path or DICOM tag contains an identifier."""


def _check_site(jaw, fdi):
    if not isinstance(jaw, str) or jaw not in _PATHWAYS:
        raise ClinicImportError("Cần chọn rõ hàm dưới (lower) hoặc hàm trên (upper).")
    if fdi is None:
        return None
    try:
        value = _validate_fdi_choice(fdi)
    except PanoStepError:
        raise ClinicImportError("Mã FDI răng vĩnh viễn không hợp lệ.") from None
    if (value // 10 in (1, 2)) != (jaw == "upper"):
        raise ClinicImportError("Mã FDI không thuộc hàm đã chọn.")
    return value


def validate_clinic_identity(bundle: rs.RealSampleBundle) -> None:
    match = rs._CLINIC_KEY.fullmatch(bundle.case_key)
    jaw = bundle.meta.get("jaw")
    _check_site(jaw, bundle.meta.get("requested_fdi"))
    if (not match or match[1] != jaw or bundle.pathway != _PATHWAYS[jaw]
            or bundle.data_kind != rs.CLINIC_DATA_KIND or bundle.out_dir != rs.real_bundle_dir(bundle.case_key)
            or bundle.case_id != "IVN-" + bundle.case_key[-32:].upper()
            or [m.name for m in bundle.meshes] != [f"IOS_{jaw}"]):
        raise ClinicImportError("Ca, hàm hoặc IOS đã thay đổi. Cần nhập lại ca.")
    if bundle.masks:
        _validate_segmentation(bundle, bundle.masks, bundle.seg_meta)


def _validate_segmentation(bundle, masks, meta):
    if (meta.get("case_key") != bundle.case_key or meta.get("case_id") != bundle.case_id
            or meta.get("review_status") != "draft_ai"
            or not bundle.source_hashes.get("arrays.npz") or not bundle.source_hashes.get("meta.json")
            or meta.get("volume_sha256") != bundle.source_hashes["arrays.npz"]
            or meta.get("meta_sha256") != bundle.source_hashes["meta.json"]):
        raise ClinicImportError("Phân đoạn không khớp dữ liệu của ca đang mở.")
    jaw = bundle.meta["jaw"]
    for label in (f"{jaw}_teeth", "mandible" if jaw == "lower" else "maxilla_skull"):
        mask = masks.get(label)
        if mask is None or mask.dtype != np.bool_ or mask.shape != bundle.volume_data.shape or not mask.any():
            raise ClinicImportError("Thiếu phân đoạn xương hoặc răng của hàm đã chọn.")


def _read_cbct(folder):
    try:
        if not folder or not Path(folder).is_dir():
            raise ClinicImportError("Cần chọn thư mục DICOM CBCT.")
        vol = dicom_io.load_series(Path(folder))
        affine = validate_voxel_affine(vol.affine)
        spacing = np.asarray(vol.spacing, float)
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ClinicImportError("Khoảng cách voxel CBCT không hợp lệ.")
        direction = affine.copy()
        direction[:3, :3] /= spacing
        frames.assert_rigid(direction, name="CBCT_LPS")
        data = vol.data
        if data.ndim != 3 or min(data.shape) < 1 or not all(np.isfinite(s).all() for s in data):
            raise ClinicImportError("CBCT rỗng hoặc có giá trị NaN/Inf.")
        # Keep fractional rescaled values. For integer scans use the same
        # lossless storage as the samples, checking one slice at a time.
        limits = np.iinfo(np.int16)
        if (limits.min <= data.min() and data.max() <= limits.max
                and all(np.array_equal(s, np.rint(s)) for s in data)):
            vol.data = data.astype(np.int16, copy=False)
    except ClinicImportError:
        raise
    except Exception:
        raise ClinicImportError("Không đọc được CBCT. Kiểm tra một series DICOM đầy đủ, "
                                "hướng lát, gantry tilt và affine.") from None
    return vol, affine


def _read_ios(path, jaw):
    try:
        if Path(path).suffix.lower() not in CLINIC_IOS_SUFFIXES:
            raise ClinicImportError("Chọn một tệp IOS .stl, .ply hoặc .obj.")
        vertices, faces = mesh_io.load_mesh(path, strict=True)
        mesh_qc.check_units(vertices)
        if not mesh_qc.check_mesh(vertices, faces)["ok"]:
            raise ClinicImportError("IOS có mặt suy biến hoặc cạnh không hợp lệ.")
        topology = mesh_topology_report(vertices, faces)
        if not topology.is_oriented or topology.n_nonmanifold_vertices:
            raise ClinicImportError("Hướng mặt hoặc liên kết đỉnh của IOS không hợp lệ.")
        # Open scans have no signed volume. Never flip coordinates or infer
        # laterality from the file name. Registration must verify chirality.
        volume = topology.signed_volume
        if volume is not None and (not np.isfinite(volume) or volume <= 0):
            raise ClinicImportError("IOS kín có thể bị phản chiếu hoặc đảo hướng mặt.")
        return MeshData(f"IOS_{jaw}", vertices, faces)
    except ClinicImportError:
        raise
    except Exception:
        raise ClinicImportError("Không đọc được IOS. Kiểm tra STL/PLY/OBJ, tọa độ hữu hạn và đơn vị mm.") from None


def _inspect_measured_dicom_qc(dicom_dir: Optional[Path], vol: dicom_io.Volume, affine: np.ndarray) -> Optional[dict[str, Any]]:
    """Measure real DICOM geometry/F06 QC from slice headers via inspect_dicom_geometry_and_calibration."""
    if dicom_dir is None:
        return None
    folder = Path(dicom_dir)
    if not folder.is_dir():
        return None
    try:
        import pydicom
    except ImportError:
        return None
    datasets = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=False)
        except Exception:  # noqa: BLE001
            continue
        if vol.series_uid and str(ds.get("SeriesInstanceUID", "") or "") != str(vol.series_uid):
            continue
        datasets.append(ds)
    if not datasets:
        return None
    try:
        qc = dicom_io.inspect_dicom_geometry_and_calibration(datasets, max_spacing_rel_tol=0.05)
    except Exception:  # noqa: BLE001
        return None
    if qc.n_slices != int(vol.data.shape[0]):
        return None
    if not np.allclose(qc.affine, affine, atol=1e-3, rtol=1e-3):
        return None
    return dicom_geometry_qc_summary(qc)


def _build_clinic_dicom_qc_summary(
    vol: dicom_io.Volume,
    affine: np.ndarray,
    *,
    dicom_dir: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    """Build a plain PHI-free DICOM geometry + F06 QC dict compatible with CaseQcDashboard.

    Uses real measured values from ``dicom_io.inspect_dicom_geometry_and_calibration`` when
    available. Any geometry metric that was not directly measured is reported as ``None``
    (never fabricated as ``0.0`` or ``False``).
    """
    summary = _inspect_measured_dicom_qc(dicom_dir, vol, affine)
    if summary is None:
        prov = vol.provenance if isinstance(vol.provenance, dict) else {}
        n_raw = prov.get("n_slices", vol.data.shape[0])
        n_slices = (
            int(n_raw)
            if not isinstance(n_raw, (bool, np.bool_)) and isinstance(n_raw, (int, np.integer))
            else int(vol.data.shape[0])
        )
        if n_slices < 2:
            return None
        spacing = [float(s) for s in vol.spacing]
        r_u = affine[:3, 0] / spacing[0]
        c_u = affine[:3, 1] / spacing[1]
        n_u = affine[:3, 2] / spacing[2]
        rot3 = np.column_stack((r_u, c_u, n_u))
        aff_det = float(np.linalg.det(affine[:3, :3]))
        rot_det = float(np.linalg.det(rot3))
        ortho_err = float(
            max(
                abs(float(np.linalg.norm(r_u)) - 1.0),
                abs(float(np.linalg.norm(c_u)) - 1.0),
                abs(float(np.dot(r_u, c_u))),
            )
        )
        gantry = prov.get("gantry_tilt") if isinstance(prov.get("gantry_tilt"), dict) else {}
        raw_tilt = gantry.get("angle_deg")
        tilt_deg = (
            float(raw_tilt)
            if (raw_tilt is not None and not isinstance(raw_tilt, (bool, np.bool_))
                and isinstance(raw_tilt, (int, float, np.integer, np.floating))
                and math.isfinite(float(raw_tilt)))
            else None
        )
        rescale = prov.get("rescale") if isinstance(prov.get("rescale"), dict) else {}
        slope_range = None
        if "slope_min" in rescale and "slope_max" in rescale:
            s_lo, s_hi = float(rescale["slope_min"]), float(rescale["slope_max"])
            if math.isfinite(s_lo) and math.isfinite(s_hi) and s_lo > 0.0 and s_hi >= s_lo:
                slope_range = [s_lo, s_hi]
        icpt_range = None
        if "intercept_min" in rescale and "intercept_max" in rescale:
            i_lo, i_hi = float(rescale["intercept_min"]), float(rescale["intercept_max"])
            if math.isfinite(i_lo) and math.isfinite(i_hi) and i_hi >= i_lo:
                icpt_range = [i_lo, i_hi]
        raw_r_all = rescale.get("present_on_all_slices")
        rescale_all = raw_r_all if type(raw_r_all) is bool else None

        cal_dict = prov.get("calibration_provenance") if isinstance(prov.get("calibration_provenance"), dict) else {}
        raw_mod = cal_dict.get("modality") or prov.get("modality") or "UNKNOWN"
        modality = raw_mod if raw_mod in bone_quality.ALLOWED_CALIBRATION_MODALITIES else "UNKNOWN"
        raw_rt = cal_dict.get("rescale_type")
        rescale_type = raw_rt if raw_rt in bone_quality.ALLOWED_RESCALE_TYPES else None
        raw_vendor = cal_dict.get("vendor_family") or prov.get("vendor_family") or "unknown"
        vendor_family = raw_vendor if raw_vendor in bone_quality.ALLOWED_VENDOR_FAMILIES else "unknown"
        raw_unit = cal_dict.get("intensity_unit") or bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED
        intensity_unit = (
            raw_unit
            if raw_unit in bone_quality.VALID_CALIBRATION_INTENSITY_UNITS
            else bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED
        )
        allows_misch = bool(cal_dict.get("allows_misch_hu_classification", False))
        req_disc = bool(cal_dict.get("requires_cbct_gv_disclaimer", True))
        raw_reason = cal_dict.get("reason_code")
        reason_code = (
            raw_reason
            if raw_reason in bone_quality.ALLOWED_CALIBRATION_REASON_CODES
            else "CBCT_VENDOR_UNCALIBRATED"
        )
        if intensity_unit == bone_quality.INTENSITY_UNIT_HU_CALIBRATED_CT:
            if not (
                modality == "CT"
                and vendor_family == "unknown"
                and rescale_type == "HU"
                and rescale_all is True
                and allows_misch
                and not req_disc
                and reason_code == "CT_HU_TAG_CONFIRMED"
            ):
                intensity_unit = bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED
                allows_misch = False
                req_disc = True
                reason_code = "MISSING_OR_NON_HU_RESCALE_TYPE"
        else:
            allows_misch = False
            req_disc = True
            if reason_code in ("CT_HU_TAG_CONFIRMED", "CT_PHANTOM_CALIBRATED"):
                reason_code = "MISSING_OR_NON_HU_RESCALE_TYPE"

        f06_disclaimer = (
            bone_quality.GRAY_VALUE_LABEL
            if intensity_unit == bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED
            else ""
        )
        summary = {
            "frame": "CBCT_LPS",
            "n_slices": n_slices,
            "spacing_mm": spacing,
            "origin_lps_mm": [float(affine[0, 3]), float(affine[1, 3]), float(affine[2, 3])],
            "slice_normal_lps": [float(n_u[0]), float(n_u[1]), float(n_u[2])],
            "affine_det": aff_det,
            "rotation_det": rot_det,
            "right_handed_lps": True,
            "orthonormality_error": ortho_err,
            "gantry_tilt_deg": tilt_deg,
            "max_shear_cos": None,
            "max_lateral_drift_mm": None,
            "spacing_rel_jitter": None,
            "was_reordered": None,
            "was_reversed": None,
            "rescale_slope_range": slope_range,
            "rescale_intercept_range": icpt_range,
            "rescale_present_all_slices": rescale_all,
            "modality": modality,
            "rescale_type": rescale_type,
            "vendor_family": vendor_family,
            "intensity_unit": intensity_unit,
            "allows_misch_hu_classification": allows_misch,
            "requires_cbct_gv_disclaimer": req_disc,
            "phantom_calibrated": False,
            "calibration_reason_code": reason_code,
            "f06_disclaimer_vi": f06_disclaimer,
            "review_status": "draft_ai",
            "requires_doctor_confirmation": True,
        }

    dashboard_summary = dict(summary)
    rc = dashboard_summary.get("calibration_reason_code")
    if rc in _DASHBOARD_SAFE_REASON_MAP:
        dashboard_summary["calibration_reason_code"] = _DASHBOARD_SAFE_REASON_MAP[rc]
    json.dumps(dashboard_summary, allow_nan=False)
    return dashboard_summary


def import_clinic_case(dicom_dir: Path, ios_path: Path, jaw: str,
                       fdi: Optional[int] = None) -> rs.RealSampleBundle:
    """Validate both sources before publishing a new local bundle with no approvals or masks."""
    requested = _check_site(jaw, fdi)
    vol, affine = _read_cbct(dicom_dir)
    mesh = _read_ios(ios_path, jaw)
    frame = rs.mesh_frame_report(mesh.vertices_lps, vol.data, affine)
    frames_info = {mesh.name: frame}
    token = uuid4().hex
    key = f"clinic_{jaw}_{token}"
    dest = rs.real_bundle_dir(key)
    cal_prov_meta = vol.provenance.get("calibration_provenance")
    meta_intensity_unit = vol.provenance["intensity_unit"]
    if (
        isinstance(cal_prov_meta, dict)
        and cal_prov_meta.get("intensity_unit") == bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED
        and (
            bool(cal_prov_meta.get("is_cbct_device"))
            or cal_prov_meta.get("reason_code") in (
                "NON_ASCII_MANUFACTURER_UNVERIFIED",
                "NON_CT_MODALITY",
            )
            or meta_intensity_unit == "HU"
        )
    ):
        meta_intensity_unit = bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED
    try:
        dicom_qc = _build_clinic_dicom_qc_summary(vol, affine, dicom_dir=Path(dicom_dir))
    except Exception:  # noqa: BLE001
        dicom_qc = None
    meta = {
        "jaw": jaw, "requested_fdi": requested, "frame": "CBCT_LPS",
        "dims_kji": list(vol.data.shape), "spacing_mm": list(vol.spacing),
        "gray_min": float(vol.data.min()), "gray_max": float(vol.data.max()),
        "intensity_unit": meta_intensity_unit, "source_kind": vol.provenance["source_kind"],
        "warnings": vol.provenance.get("warnings", []),
        "meshes": [{"name": mesh.name, "n_vertices": len(mesh.vertices_lps),
                    "n_faces": len(mesh.faces), "qc_ok": True, **frame}],
        "dicom_qc_summary": dicom_qc,
    }
    bundle = rs.RealSampleBundle(
        case_key=key, case_id="IVN-" + token.upper(), pathway=_PATHWAYS[jaw],
        data_kind=rs.CLINIC_DATA_KIND, disclaimer_vi=rs.CLINIC_BANNER_VI,
        volume_data=vol.data, volume_affine_lps=affine, meshes=[mesh], meta=meta,
        locks=rs._locks_for(key, frames_info), frames=frames_info, out_dir=dest,
    )
    try:
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            staging = Path(tmp) / key
            staging.mkdir(mode=0o700)
            rs.save_real_bundle(bundle, staging)
            staging.rename(dest)
    except (OSError, ValueError):
        raise ClinicImportError("Không lưu được ca tại máy. Kiểm tra quyền ghi và dung lượng.") from None
    return bundle


def _summary_strict_float(
    value: Any,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ClinicImportError(f"Trường số QC không hợp lệ ({name}): từ chối bool/np.bool_.")
    if isinstance(value, (complex, np.complexfloating)):
        raise ClinicImportError(f"Trường số QC không hợp lệ ({name}): từ chối số phức.")
    if not isinstance(value, (int, float, Decimal, np.integer, np.floating)):
        raise ClinicImportError(f"Trường số QC không hợp lệ ({name}).")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ClinicImportError(f"Trường số QC không hợp lệ ({name}).") from None
    if not math.isfinite(out):
        raise ClinicImportError(f"Trường số QC chứa NaN/Inf ({name}).")
    if strictly_positive and out <= 0.0:
        raise ClinicImportError(f"Trường số QC phải dương ({name}).")
    if non_negative and out < 0.0:
        raise ClinicImportError(f"Trường số QC không được âm ({name}).")
    return out


def _summary_strict_vec3(value: Any, name: str, *, strictly_positive: bool = False) -> list[float]:
    if value is None or isinstance(value, (str, bytes, bytearray, dict, bool, np.bool_)):
        raise ClinicImportError(f"Trường vector QC không hợp lệ ({name}).")
    try:
        items = list(value)
    except TypeError:
        raise ClinicImportError(f"Trường vector QC không hợp lệ ({name}).") from None
    if len(items) != 3:
        raise ClinicImportError(f"Trường vector QC phải có 3 phần tử ({name}).")
    return [
        _summary_strict_float(items[i], f"{name}[{i}]", strictly_positive=strictly_positive)
        for i in range(3)
    ]


def _summary_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ClinicImportError(f"Trường cờ QC phải là bool thuần ({name}).")
    return value


def _summary_strict_enum(
    value: Any,
    name: str,
    allowed: frozenset[str],
    *,
    allow_none: bool = False,
) -> Optional[str]:
    if value is None:
        if allow_none:
            return None
        raise ClinicImportError(f"Thiếu trường phân loại QC ({name}).")
    if type(value) is not str or value not in allowed:
        raise ClinicImportError(f"Trường phân loại QC không thuộc danh mục cho phép ({name}).")
    return value


def dicom_geometry_qc_summary(
    qc: dicom_io.DicomGeometryQC,
    calibration: Optional[bone_quality.CalibrationProvenance] = None,
) -> dict[str, Any]:
    """Xuất tóm tắt chẩn đoán hình học DICOM và hiệu chuẩn F06 sạch PHI (allow_nan=False).

    Chỉ trả số thực hữu hạn và mã enum thuộc danh mục cho phép; tuyệt đối không chứa
    PatientName, PatientID, UID hay đường dẫn tệp, không bao giờ thay đổi ``ReviewGraph``,
    luôn gắn ``review_status="draft_ai"`` và ``requires_doctor_confirmation=True``.
    """
    if type(qc) is not dicom_io.DicomGeometryQC:
        raise ClinicImportError("Cần đối tượng DicomGeometryQC hợp lệ để tạo tóm tắt QC.")

    try:
        validated_qc = dicom_io.validate_dicom_geometry_qc(qc)
    except dicom_io.DicomError:
        raise ClinicImportError(
            "Vi phạm F06 hoặc hình học trên DicomGeometryQC: dữ liệu QC không hợp lệ hoặc bị sửa đổi."
        ) from None

    n_slices = validated_qc["n_slices"]
    spacing_mm = list(validated_qc["spacing_mm"])
    origin_lps_mm = list(validated_qc["origin_lps_mm"])
    slice_normal_lps = list(validated_qc["slice_normal_lps"])
    normal_len = math.sqrt(sum(c * c for c in slice_normal_lps))
    if not math.isfinite(normal_len) or abs(normal_len - 1.0) > 1e-3:
        raise ClinicImportError("Pháp tuyến lát cắt QC không phải vector đơn vị.")

    try:
        aff = validate_voxel_affine(validated_qc["affine"], name="dicom_geometry_qc")
    except Exception:
        raise ClinicImportError("Ma trận affine QC không hợp lệ hoặc không thuận tay phải.") from None
    aff_det_calc = float(np.linalg.det(aff[:3, :3]))
    if not math.isfinite(aff_det_calc) or aff_det_calc <= 0.0:
        raise ClinicImportError("Định thức affine QC phải dương (thuận tay phải LPS).")

    affine_det = _summary_strict_float(validated_qc["affine_det"], "affine_det", strictly_positive=True)
    if not math.isclose(affine_det, aff_det_calc, rel_tol=1e-4, abs_tol=1e-9):
        raise ClinicImportError("Định thức affine QC không khớp ma trận affine.")
    rotation_det = _summary_strict_float(validated_qc["rotation_det"], "rotation_det", strictly_positive=True)
    if rotation_det <= 0.999:
        raise ClinicImportError("Ma trận hướng QC không thuận tay phải.")

    ortho_err = _summary_strict_float(validated_qc["orthonormality_error"], "orthonormality_error", non_negative=True)
    gantry_tilt_deg = _summary_strict_float(validated_qc["gantry_tilt_deg"], "gantry_tilt_deg")
    if abs(gantry_tilt_deg) >= 90.0:
        raise ClinicImportError("Góc gantry tilt QC ngoài miền hợp lệ.")
    max_shear_cos = _summary_strict_float(validated_qc["max_shear_cos"], "max_shear_cos", non_negative=True)
    max_lateral_drift_mm = _summary_strict_float(
        validated_qc["max_lateral_drift_mm"], "max_lateral_drift_mm", non_negative=True
    )
    spacing_rel_jitter = _summary_strict_float(
        validated_qc["spacing_rel_jitter"], "spacing_rel_jitter", non_negative=True
    )
    slope_min = _summary_strict_float(validated_qc["rescale_slope_min"], "rescale_slope_min", strictly_positive=True)
    slope_max = _summary_strict_float(validated_qc["rescale_slope_max"], "rescale_slope_max", strictly_positive=True)
    if slope_max < slope_min:
        raise ClinicImportError("Khoảng RescaleSlope QC không hợp lệ.")
    icpt_min = _summary_strict_float(validated_qc["rescale_intercept_min"], "rescale_intercept_min")
    icpt_max = _summary_strict_float(validated_qc["rescale_intercept_max"], "rescale_intercept_max")
    if icpt_max < icpt_min:
        raise ClinicImportError("Khoảng RescaleIntercept QC không hợp lệ.")

    was_reordered = _summary_strict_bool(qc.was_reordered, "was_reordered")
    was_reversed = _summary_strict_bool(qc.was_reversed, "was_reversed")
    expected_reordered = qc.slice_order != tuple(range(n_slices))
    expected_reversed = qc.slice_order == tuple(range(n_slices - 1, -1, -1))
    if was_reordered is not expected_reordered or was_reversed is not expected_reversed:
        raise ClinicImportError("Cờ was_reordered/was_reversed của DicomGeometryQC mâu thuẫn với slice_order.")
    rescale_present_all = _summary_strict_bool(qc.rescale_present_all_slices, "rescale_present_all_slices")
    if _summary_strict_bool(qc.right_handed_lps, "right_handed_lps") is not True:
        raise ClinicImportError("Cờ thuận tay phải LPS không hợp lệ.")
    if _summary_strict_bool(qc.requires_doctor_confirmation, "requires_doctor_confirmation") is not True:
        raise ClinicImportError("Cờ xác nhận bác sĩ bắt buộc phải True.")
    if type(qc.review_status) is not str or qc.review_status != "draft_ai":
        raise ClinicImportError("Trạng thái duyệt QC bắt buộc là draft_ai.")

    qc_modality = _summary_strict_enum(
        qc.modality, "modality", bone_quality.ALLOWED_CALIBRATION_MODALITIES
    )
    qc_rescale_type = _summary_strict_enum(
        qc.rescale_type, "rescale_type", bone_quality.ALLOWED_RESCALE_TYPES, allow_none=True
    )
    qc_vendor = _summary_strict_enum(
        qc.vendor_family, "vendor_family", bone_quality.ALLOWED_VENDOR_FAMILIES
    )
    qc_unit = _summary_strict_enum(
        qc.intensity_unit, "intensity_unit", bone_quality.VALID_CALIBRATION_INTENSITY_UNITS
    )
    qc_reason = _summary_strict_enum(
        qc.calibration_reason_code, "calibration_reason_code", bone_quality.ALLOWED_CALIBRATION_REASON_CODES
    )
    qc_allows_misch = _summary_strict_bool(qc.allows_misch_hu_classification, "allows_misch_hu_classification")
    qc_req_disc = _summary_strict_bool(qc.requires_cbct_gv_disclaimer, "requires_cbct_gv_disclaimer")

    if calibration is not None:
        if type(calibration) is not bone_quality.CalibrationProvenance:
            raise ClinicImportError("Vi phạm F06: calibration phải là CalibrationProvenance chính xác.")
        try:
            bone_quality._validate_calibration_provenance(calibration)
        except bone_quality.BoneQualityError:
            raise ClinicImportError(
                "Vi phạm F06: CalibrationProvenance không hợp lệ hoặc vi phạm bất biến hiệu chuẩn."
            ) from None

        cal_unit = _summary_strict_enum(
            calibration.intensity_unit, "calibration.intensity_unit", bone_quality.VALID_CALIBRATION_INTENSITY_UNITS
        )
        cal_modality = _summary_strict_enum(
            calibration.modality, "calibration.modality", bone_quality.ALLOWED_CALIBRATION_MODALITIES
        )
        cal_rescale_type = _summary_strict_enum(
            calibration.rescale_type, "calibration.rescale_type", bone_quality.ALLOWED_RESCALE_TYPES, allow_none=True
        )
        cal_vendor = _summary_strict_enum(
            calibration.vendor_family, "calibration.vendor_family", bone_quality.ALLOWED_VENDOR_FAMILIES
        )
        cal_reason = _summary_strict_enum(
            calibration.reason_code,
            "calibration.reason_code",
            bone_quality.ALLOWED_CALIBRATION_REASON_CODES,
        )
        cal_allows_misch = _summary_strict_bool(
            calibration.allows_misch_hu_classification, "calibration.allows_misch_hu_classification"
        )
        cal_req_disc = _summary_strict_bool(
            calibration.requires_cbct_gv_disclaimer, "calibration.requires_cbct_gv_disclaimer"
        )
        cal_is_cbct = _summary_strict_bool(calibration.is_cbct_device, "calibration.is_cbct_device")
        cal_phantom = _summary_strict_bool(calibration.phantom_calibrated, "calibration.phantom_calibrated")
        cal_slope = _summary_strict_float(
            calibration.rescale_slope, "calibration.rescale_slope", strictly_positive=True
        )
        cal_icpt = _summary_strict_float(calibration.rescale_intercept, "calibration.rescale_intercept")

        # Cross-validate calibration against DicomGeometryQC (reject modality/vendor/rescale_type/provenance conflict)
        if cal_modality != qc_modality:
            raise ClinicImportError(
                "Vi phạm F06: modality của calibration xung đột với DicomGeometryQC."
            )
        if cal_vendor != qc_vendor:
            raise ClinicImportError(
                "Vi phạm F06: vendor_family của calibration xung đột với DicomGeometryQC."
            )
        if cal_rescale_type != qc_rescale_type:
            raise ClinicImportError(
                "Vi phạm F06: rescale_type của calibration xung đột với DicomGeometryQC."
            )

        # Unverified non-ASCII manufacturer cannot be upgraded to HU_calibrated_CT
        if qc_reason == "NON_ASCII_MANUFACTURER_UNVERIFIED":
            if (
                cal_unit != bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED
                or cal_allows_misch
                or not cal_req_disc
                or cal_reason != "NON_ASCII_MANUFACTURER_UNVERIFIED"
            ):
                raise ClinicImportError(
                    "Vi phạm F06: không được nâng cấp nhà sản xuất non-ASCII chưa xác minh sang HU_calibrated_CT."
                )

        # Without explicit phantom calibration, calibration MUST NOT contradict DicomGeometryQC's F06 classification
        if not cal_phantom:
            if (
                cal_unit != qc_unit
                or cal_allows_misch != qc_allows_misch
                or cal_req_disc != qc_req_disc
                or cal_reason != qc_reason
            ):
                raise ClinicImportError(
                    "Vi phạm F06: calibration không có hiệu chuẩn phantom mâu thuẫn với phân loại F06 của DicomGeometryQC."
                )

        # Cross-verify joint per-frame (RescaleSlope, RescaleIntercept) provenance against calibration.
        # A single calibration pair cannot cover multiple distinct per-slice transforms or nonexistent Cartesian pairs.
        cal_has_explicit_rescale = (
            not math.isclose(cal_slope, 1.0, rel_tol=0.0, abs_tol=1e-9)
            or not math.isclose(cal_icpt, 0.0, rel_tol=0.0, abs_tol=1e-9)
        )
        slope_tol = 1e-6 * max(1.0, abs(slope_min), abs(slope_max))
        icpt_tol = 1e-6 * max(1.0, abs(icpt_min), abs(icpt_max))
        raw_qc_pairs = getattr(qc, "rescale_pairs", ())
        if raw_qc_pairs:
            qc_pairs = tuple((float(p[0]), float(p[1])) for p in raw_qc_pairs)
        elif math.isclose(slope_min, slope_max, rel_tol=0.0, abs_tol=slope_tol) and math.isclose(
            icpt_min, icpt_max, rel_tol=0.0, abs_tol=icpt_tol
        ):
            qc_pairs = ((slope_min, icpt_min),)
        else:
            qc_pairs = ()
        rescale_varies = (
            len(qc_pairs) != 1
            or not math.isclose(slope_min, slope_max, rel_tol=0.0, abs_tol=slope_tol)
            or not math.isclose(icpt_min, icpt_max, rel_tol=0.0, abs_tol=icpt_tol)
        )

        if cal_unit == bone_quality.INTENSITY_UNIT_HU_CALIBRATED_CT:
            if rescale_varies:
                raise ClinicImportError(
                    "Vi phạm F06: không thể chứng nhận HU_calibrated_CT bằng một cặp hiệu chuẩn đơn lẻ "
                    "khi series có nhiều cặp (RescaleSlope, RescaleIntercept) khác nhau giữa các lát."
                )
            s0, i0 = qc_pairs[0]
            if cal_has_explicit_rescale or not cal_phantom:
                if abs(cal_slope - s0) > slope_tol:
                    raise ClinicImportError(
                        "Vi phạm F06: rescale_slope của calibration xung đột với DicomGeometryQC."
                    )
                if abs(cal_icpt - i0) > icpt_tol:
                    raise ClinicImportError(
                        "Vi phạm F06: rescale_intercept của calibration xung đột với DicomGeometryQC."
                    )
            else:
                if abs(cal_slope - s0) > slope_tol:
                    raise ClinicImportError(
                        "Vi phạm F06: rescale_slope của calibration xung đột với DicomGeometryQC."
                    )
        elif cal_has_explicit_rescale:
            if qc_pairs:
                if not any(
                    abs(cal_slope - ps_v) <= slope_tol and abs(cal_icpt - pi_v) <= icpt_tol
                    for ps_v, pi_v in qc_pairs
                ):
                    raise ClinicImportError(
                        "Vi phạm F06: cặp (rescale_slope, rescale_intercept) của calibration không tồn tại trên lát cắt nào."
                    )
            else:
                if not (slope_min - slope_tol <= cal_slope <= slope_max + slope_tol):
                    raise ClinicImportError(
                        "Vi phạm F06: rescale_slope của calibration xung đột với DicomGeometryQC."
                    )
                if not (icpt_min - icpt_tol <= cal_icpt <= icpt_max + icpt_tol):
                    raise ClinicImportError(
                        "Vi phạm F06: rescale_intercept của calibration xung đột với DicomGeometryQC."
                    )

        if cal_unit == bone_quality.INTENSITY_UNIT_HU_CALIBRATED_CT:
            if (
                qc_modality != "CT"
                or qc_vendor != "unknown"
                or cal_vendor != "unknown"
                or cal_is_cbct
                or not rescale_present_all
                or (not cal_phantom and qc_rescale_type != "HU")
            ):
                raise ClinicImportError(
                    "Vi phạm F06: không được gắn HU_calibrated_CT cho dữ liệu CBCT hoặc thiếu bằng chứng HU."
                )
            try:
                bone_quality.guard_hu_calibration_claim(calibration)
            except bone_quality.BoneQualityError:
                raise ClinicImportError("Vi phạm F06: bằng chứng hiệu chuẩn HU không đạt.") from None
            if not cal_allows_misch or cal_req_disc:
                raise ClinicImportError("Cờ F06 của calibration không nhất quán.")
        else:
            if cal_allows_misch or not cal_req_disc:
                raise ClinicImportError("Cờ F06 của calibration GV chưa hiệu chuẩn không nhất quán.")

        modality_out = cal_modality
        rescale_type_out = cal_rescale_type
        vendor_out = qc_vendor
        intensity_unit_out = cal_unit
        allows_misch_out = cal_allows_misch
        req_disc_out = cal_req_disc
        reason_out = cal_reason
        phantom_cal_out = cal_phantom
    else:
        if qc_unit == bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED and (qc_allows_misch or not qc_req_disc):
            raise ClinicImportError("Cờ F06 trên DicomGeometryQC không nhất quán.")
        if qc_unit == bone_quality.INTENSITY_UNIT_HU_CALIBRATED_CT and (
            qc_modality != "CT"
            or qc_vendor != "unknown"
            or qc_rescale_type != "HU"
            or not rescale_present_all
            or not qc_allows_misch
            or qc_req_disc
            or qc_reason != "CT_HU_TAG_CONFIRMED"
        ):
            raise ClinicImportError("Vi phạm F06: cờ HU_calibrated_CT trên DicomGeometryQC không nhất quán.")
        modality_out = qc_modality
        rescale_type_out = qc_rescale_type
        vendor_out = qc_vendor
        intensity_unit_out = qc_unit
        allows_misch_out = qc_allows_misch
        req_disc_out = qc_req_disc
        reason_out = qc_reason
        phantom_cal_out = False

    f06_disclaimer = (
        bone_quality.GRAY_VALUE_LABEL
        if intensity_unit_out == bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED
        else ""
    )

    summary: dict[str, Any] = {
        "frame": "CBCT_LPS",
        "n_slices": n_slices,
        "spacing_mm": spacing_mm,
        "origin_lps_mm": origin_lps_mm,
        "slice_normal_lps": slice_normal_lps,
        "affine_det": affine_det,
        "rotation_det": rotation_det,
        "right_handed_lps": True,
        "orthonormality_error": ortho_err,
        "gantry_tilt_deg": gantry_tilt_deg,
        "max_shear_cos": max_shear_cos,
        "max_lateral_drift_mm": max_lateral_drift_mm,
        "spacing_rel_jitter": spacing_rel_jitter,
        "was_reordered": was_reordered,
        "was_reversed": was_reversed,
        "rescale_slope_range": [slope_min, slope_max],
        "rescale_intercept_range": [icpt_min, icpt_max],
        "rescale_present_all_slices": rescale_present_all,
        "modality": modality_out,
        "rescale_type": rescale_type_out,
        "vendor_family": vendor_out,
        "intensity_unit": intensity_unit_out,
        "allows_misch_hu_classification": allows_misch_out,
        "requires_cbct_gv_disclaimer": req_disc_out,
        "phantom_calibrated": phantom_cal_out,
        "calibration_reason_code": reason_out,
        "f06_disclaimer_vi": f06_disclaimer,
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
    }
    try:
        json.dumps(summary, allow_nan=False)
    except (TypeError, ValueError):
        raise ClinicImportError("Không tuần tự hóa được tóm tắt QC sang JSON không NaN.") from None
    return summary


_HOST_RAM_OOM_REASON = "Không đủ bộ nhớ RAM hệ thống (OOM)."


def _classify_segmentator_diag_line(line: bytes, current_reason: str) -> str:
    low = line.lower()
    if (
        (b"pytorch_cuda_alloc_conf" in low or b"expandable_segments" in low)
        and not re.search(
            rb"outofmemoryerror|memoryerror|bad_alloc|tried to allocate|insufficient available cpu ram",
            low,
        )
    ):
        return current_reason
    # Never let a later generic OOM / import line downgrade a confirmed host RAM OOM diagnosis.
    if current_reason == _HOST_RAM_OOM_REASON:
        return current_reason
    if re.search(
        rb"\bmemoryerror\b|arraymemoryerror|cannot allocate memory|bad_alloc|defaultcpuallocator[^\r\n]{0,256}not enough memory|insufficient available cpu ram|segmentationhostoutofmemory",
        low,
    ):
        return _HOST_RAM_OOM_REASON
    if re.search(rb"\boom\b|out of memory|outofmemory|cublas_status_alloc_failed|cudnn_status_alloc_failed", low):
        return "Không đủ bộ nhớ (OOM)."
    if re.search(rb"modulenotfounderror|no module named|importerror|dll load failed", low):
        return "Thiếu hoặc không nạp được thư viện phụ thuộc."
    return current_reason


def _append_progress_jsonl(progress_path: Path, event: Any) -> None:
    """Append a strictly sanitized progress JSONL event inside tmp_dir (no paths/PHI)."""
    from ivn.seg_runner import sanitize_progress_event
    from .real_segmentation import _has_symlink_in_chain

    clean = sanitize_progress_event(event)
    if clean is None:
        return
    try:
        if progress_path.is_symlink() or _has_symlink_in_chain(progress_path.parent):
            return
        line = (json.dumps(clean, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(os.fspath(progress_path), flags, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except OSError as exc:
        _LOGGER.debug("clinic_case_import: progress write skipped (%s)", type(exc).__name__)


def _read_latest_progress_jsonl(progress_path: Path) -> Optional[dict[str, Any]]:
    """Read and validate the latest sanitized event from progress.jsonl in bounded memory."""
    from ivn.seg_runner import _is_existing_symlink_or_junction, _path_chain_has_symlink, sanitize_progress_event

    try:
        if _is_existing_symlink_or_junction(progress_path) or _path_chain_has_symlink(progress_path):
            return None
        if not progress_path.is_file():
            return None
        size = progress_path.stat().st_size
        if size <= 0:
            return None
        with progress_path.open("rb") as fh:
            if size > _PROGRESS_TAIL_READ_BYTES:
                fh.seek(size - _PROGRESS_TAIL_READ_BYTES)
            raw = fh.read(_PROGRESS_TAIL_READ_BYTES)
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        if not lines:
            return None
        parsed = json.loads(lines[-1].decode("utf-8"))
        return sanitize_progress_event(parsed)
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _forward_progress_event(
    progress_cb: Optional[Callable[[dict[str, Any]], None]],
    event: Any,
) -> None:
    from ivn.seg_runner import sanitize_progress_event

    if progress_cb is None:
        return
    clean = sanitize_progress_event(event)
    if clean is None:
        return
    try:
        progress_cb(clean)
    except Exception as exc:  # noqa: BLE001 - UI callback must never abort inference
        _LOGGER.debug("clinic_case_import: progress callback failed (%s)", type(exc).__name__)


def _segmentator_diagnostic(stream: Optional[BinaryIO]) -> str:
    """Drain stderr even after a match. Only fixed messages may leave this reader."""
    reason = "Kiểm tra môi trường và bộ nhớ."
    if stream is None:
        return reason
    pending = b""
    while chunk := stream.read(4096):
        buf = pending + chunk
        parts = re.split(rb"[\r\n]+", buf)
        for completed in parts[:-1]:
            if completed:
                reason = _classify_segmentator_diag_line(completed, reason)
        tail = parts[-1]
        if len(tail) > 4096:
            reason = _classify_segmentator_diag_line(tail, reason)
            pending = tail[-128:]
        else:
            pending = tail
    if pending:
        reason = _classify_segmentator_diag_line(pending, reason)
    return reason


def _run_segmentator(key, seg_home, cancel_requested, progress_cb=None):
    from ivn.seg_runner import check_cancelled, terminate_process_tree
    from .real_segmentation import _segmentator_paths, run_real_segmentation

    home = os.environ.get("SLICER_HOME")
    if not home:
        if progress_cb is not None:
            return run_real_segmentation(
                key, seg_home=seg_home, cancel_requested=cancel_requested, progress_cb=progress_cb
            )
        return run_real_segmentation(key, seg_home=seg_home, cancel_requested=cancel_requested)

    # Slicer sets PYTHONHOME and PYTHONPATH to its own standard library.
    # The external nnU-Net venv may run another Python version. Isolate the
    # runner so no thread ever changes the environment of the Slicer UI.
    check_cancelled(cancel_requested)
    _segmentator_paths(seg_home)
    is_win = sys.platform == "win32" or os.name == "nt"
    python = Path(home) / "bin" / ("python-real.exe" if is_win else "python-real")
    root = _find_repo_root()
    paths = [str(root), str(root / "slicer" / "ImplantVN")]
    paths.extend(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)
    extra_popen = {}
    if is_win:
        extra_popen["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
    else:
        extra_popen["start_new_session"] = True
    tmp_dir = Path(tempfile.mkdtemp(prefix="ivn_seg_parent_"))
    try:
        seg_tmp = tmp_dir / "seg_tmp"
        seg_tmp.mkdir(parents=True, exist_ok=True)
        stop = tmp_dir / "cancel"
        progress_file = tmp_dir / "progress.jsonl"
        # Keep stop_file as cmd[-1] (backwards compatible); pass progress.jsonl inside tmp_dir via env.
        cmd = [str(python), "-m", __name__, key, str(seg_home), str(stop)]
        try:
            child = subprocess.Popen(
                cmd,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(paths),
                    "TMP": str(seg_tmp),
                    "TEMP": str(seg_tmp),
                    "TMPDIR": str(seg_tmp),
                    "IVN_IN_ISOLATED_PGROUP": "1",
                    _PROGRESS_ENV_KEY: str(progress_file),
                    "PYTHONUTF8": "1",
                },
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                **extra_popen,
            )
        except OSError:
            raise ClinicImportError("Không khởi chạy được DentalSegmentator. Kiểm tra Python của Slicer.") from None
        with child as proc, ThreadPoolExecutor(max_workers=1) as reader:
            # Drain concurrently so a full pipe cannot block cancellation or child exit.
            diagnostic = reader.submit(_segmentator_diagnostic, getattr(proc, "stderr", None))
            cancel_started = None
            last_progress = None
            emitted_cancelling = False
            run_started = time.monotonic()
            try:
                while proc.poll() is None:
                    if cancel_requested and cancel_requested():
                        if not emitted_cancelling:
                            emitted_cancelling = True
                            _forward_progress_event(
                                progress_cb,
                                {
                                    "stage": "cancelling",
                                    "pct": None,
                                    "elapsed_s": max(0.0, time.monotonic() - run_started),
                                },
                            )
                        if not stop.exists():
                            # Let the runner clean up temporary volumes and refuse publication.
                            stop.touch()
                            cancel_started = time.monotonic()
                        elif cancel_started is not None and (time.monotonic() - cancel_started) >= _CANCEL_GRACE_SECONDS:
                            terminate_process_tree(proc)
                            break
                    elif progress_cb is not None:
                        latest = _read_latest_progress_jsonl(progress_file)
                        if latest is not None and latest != last_progress:
                            last_progress = latest
                            _forward_progress_event(progress_cb, latest)
                    try:
                        proc.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                if proc.poll() is None:
                    terminate_process_tree(proc)
                raise
            if progress_cb is not None and not emitted_cancelling:
                latest = _read_latest_progress_jsonl(progress_file)
                if latest is not None and latest != last_progress:
                    _forward_progress_event(progress_cb, latest)
        check_cancelled(cancel_requested)
        if proc.returncode:
            raise ClinicImportError(f"DentalSegmentator dừng với mã thoát {proc.returncode}. {diagnostic.result()}")
    finally:
        _cleanup_dir_with_retry(tmp_dir)


def _check_safe_seg_path(path: Path) -> None:
    from .real_segmentation import _has_symlink_in_chain

    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise ClinicImportError("Đường dẫn thư mục phân đoạn không hợp lệ.")
    if _has_symlink_in_chain(path):
        raise ClinicImportError("Từ chối liên kết tượng trưng (symlink/junction) ở tệp hoặc thư mục phân đoạn.")
    if not path.is_absolute():
        if _has_symlink_in_chain(Path.cwd() / path):
            raise ClinicImportError("Từ chối liên kết tượng trưng (symlink/junction) ở tệp hoặc thư mục phân đoạn.")


def attach_precomputed_segmentation(
    bundle: rs.RealSampleBundle,
    seg_dir: Any,
) -> rs.RealSampleBundle:
    """Gắn phân đoạn IVN đã chạy sẵn (seg.npz + seg_meta.json) cho đúng bundle hiện tại.

    Chỉ chấp nhận sản phẩm từ ``segment_clinic_case`` (``review_status == 'draft_ai'``),
    khớp chính xác ``case_key``, ``case_id``, ``volume_sha256``, ``meta_sha256`` và kích thước volume.
    Tuyệt đối không mở symlink/junction, không lặp lại đường dẫn trong thông báo lỗi,
    không sửa ``bundle`` gốc tại chỗ và không bao giờ tự duyệt ``anatomy_*``.
    """
    from .real_segmentation import (
        LABEL_TO_MASK_KEY,
        SEG_SOURCE_VI,
        _loads_strict_json,
        _model_version,
        save_segmentation,
    )

    if not isinstance(bundle, rs.RealSampleBundle):
        raise ClinicImportError("Cần gói ca phòng khám hợp lệ.")
    validate_clinic_identity(bundle)

    if seg_dir is None or isinstance(seg_dir, bool):
        raise ClinicImportError("Cần chọn thư mục chứa seg.npz và seg_meta.json.")
    try:
        raw_str = os.fspath(seg_dir)
    except TypeError:
        raise ClinicImportError("Đường dẫn thư mục phân đoạn không hợp lệ.") from None
    if not isinstance(raw_str, str) or not raw_str.strip() or "\x00" in raw_str:
        raise ClinicImportError("Đường dẫn thư mục phân đoạn không hợp lệ.")

    src_dir = Path(raw_str)
    _check_safe_seg_path(src_dir)
    if not src_dir.is_dir():
        raise ClinicImportError("Không tìm thấy thư mục phân đoạn hợp lệ.")

    npz_path = src_dir / "seg.npz"
    meta_path = src_dir / "seg_meta.json"
    _check_safe_seg_path(npz_path)
    _check_safe_seg_path(meta_path)
    if not npz_path.is_file() or not meta_path.is_file():
        raise ClinicImportError("Thiếu tệp seg.npz hoặc seg_meta.json trong thư mục phân đoạn.")

    try:
        npz_bytes = npz_path.read_bytes()
        meta_bytes = meta_path.read_bytes()
    except OSError:
        raise ClinicImportError("Không đọc được tệp phân đoạn.") from None

    try:
        meta = _loads_strict_json(meta_bytes, "seg_meta.json")
        model_ver = _model_version(meta)
    except rs.RealSampleError:
        raise ClinicImportError("Siêu dữ liệu phân đoạn không hợp lệ.") from None

    if type(model_ver) is not str or not _CLEAN_SEG_MODEL_VERSION_RE.fullmatch(model_ver):
        raise ClinicImportError("Siêu dữ liệu phân đoạn có model_version không hợp lệ.")
    if type(meta.get("review_status")) is not str or meta.get("review_status") != "draft_ai":
        raise ClinicImportError("Phân đoạn bắt buộc ở trạng thái draft_ai.")
    input_sha = meta.get("input_sha256")
    if type(input_sha) is not str or not _CLEAN_SEG_SHA_RE.fullmatch(input_sha):
        raise ClinicImportError("Siêu dữ liệu phân đoạn thiếu hoặc sai input_sha256.")
    actual_mask_sha = hashlib.sha256(npz_bytes).hexdigest()
    expected_mask_sha = meta.get("mask_sha256")
    if type(expected_mask_sha) is not str or expected_mask_sha != actual_mask_sha:
        raise ClinicImportError("Mã băm mask_sha256 của seg.npz không khớp.")

    allowed_keys = tuple(LABEL_TO_MASK_KEY.values())
    masks: dict[str, np.ndarray] = {}
    try:
        with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as npz:
            for key in allowed_keys:
                field = f"mask__{key}"
                if field not in npz.files:
                    continue
                arr = npz[field]
                if not isinstance(arr, np.ndarray) or arr.dtype != np.bool_ or arr.shape != bundle.volume_data.shape:
                    raise ClinicImportError("Sai kiểu hoặc kích thước mặt nạ phân đoạn.")
                masks[key] = arr
            if not masks or len(masks) != len(npz.files):
                raise ClinicImportError("Tệp seg.npz chứa nhãn phân đoạn không hợp lệ.")
    except ClinicImportError:
        raise
    except Exception:
        raise ClinicImportError("Không đọc được tệp seg.npz hợp lệ.") from None

    _validate_segmentation(bundle, masks, meta)

    # Rebuild seg_meta strictly from an explicit allowlist (strips foreign/untrusted keys & free-text).
    raw_device = meta.get("device_used")
    device_used = raw_device if (type(raw_device) is str and raw_device in _ALLOWED_SEG_DEVICES) else "precomputed"
    raw_oom = meta.get("cuda_oom_fallback")
    cuda_oom = raw_oom if type(raw_oom) is bool else False
    raw_rt_sec = meta.get("runtime_seconds")
    runtime_sec = (
        float(raw_rt_sec)
        if (not isinstance(raw_rt_sec, (bool, np.bool_))
            and isinstance(raw_rt_sec, (int, float, np.integer, np.floating))
            and math.isfinite(float(raw_rt_sec)) and float(raw_rt_sec) >= 0.0)
        else None
    )
    raw_resamp = meta.get("input_resampled_mm")
    resampled_mm = (
        float(raw_resamp)
        if (not isinstance(raw_resamp, (bool, np.bool_))
            and isinstance(raw_resamp, (int, float, np.integer, np.floating))
            and math.isfinite(float(raw_resamp)) and float(raw_resamp) > 0.0)
        else None
    )
    sanitized_meta: dict[str, Any] = {
        "case_id": bundle.case_id,
        "case_key": bundle.case_key,
        "volume_sha256": bundle.source_hashes["arrays.npz"],
        "meta_sha256": bundle.source_hashes["meta.json"],
        "input_sha256": input_sha,
        "mask_sha256": actual_mask_sha,
        "source": SEG_SOURCE_VI,
        "review_status": "draft_ai",
        "model_version": model_ver,
        "device_used": device_used,
        "cuda_oom_fallback": cuda_oom,
        "runtime_seconds": runtime_sec,
        "voxels": {k: int(v.sum()) for k, v in masks.items()},
        "input_resampled_mm": resampled_mm,
        "sinus": "KHÔNG có (DentalSegmentator không phân đoạn xoang) — RBH chứng nhận = UNKNOWN",
    }
    try:
        json.dumps(sanitized_meta, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        raise ClinicImportError("Siêu dữ liệu phân đoạn chứa giá trị không hợp chuẩn JSON.") from None

    _check_safe_seg_path(bundle.out_dir)
    if not (bundle.out_dir / "manifest.json").is_file():
        raise ClinicImportError("Thiếu tệp manifest.json của ca đang mở.")
    try:
        bound_meta = save_segmentation(bundle.out_dir, masks, sanitized_meta)
    except (OSError, rs.RealSampleError):
        raise ClinicImportError("Không lưu được phân đoạn vào ca tại máy.") from None

    attached = rs.attach_segmentation(replace(bundle), {"masks": masks, "meta": bound_meta})
    validate_clinic_identity(attached)
    return attached


def segment_clinic_case(
    bundle: rs.RealSampleBundle,
    *,
    seg_home: Path,
    cancel_requested=None,
    progress_cb=None,
):
    """Run off the UI thread. Never mutate the live bundle or reuse a demo mask."""
    from .real_segmentation import load_segmentation

    validate_clinic_identity(bundle)
    if progress_cb is not None:
        _run_segmentator(bundle.case_key, seg_home, cancel_requested, progress_cb=progress_cb)
    else:
        _run_segmentator(bundle.case_key, seg_home, cancel_requested)
    seg = load_segmentation(bundle.out_dir, cancel_requested=cancel_requested)
    validate_clinic_identity(bundle)
    if seg is None:
        raise ClinicImportError("Thiếu kết quả phân đoạn.")
    _validate_segmentation(bundle, seg["masks"], seg["meta"])
    return rs.attach_segmentation(replace(bundle), seg)


if __name__ == "__main__":
    # The child has imported Slicer's runtime. Its external model must use
    # the interpreter and libraries supplied by the model environment.
    from .real_segmentation import run_real_segmentation

    for variable in ("PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE"):
        os.environ.pop(variable, None)
    raw_progress_path = os.environ.pop(_PROGRESS_ENV_KEY, None)
    case_key, model_home, stop_file = sys.argv[1:4]
    progress_cb = None
    if raw_progress_path and "\x00" not in raw_progress_path:
        progress_target = Path(raw_progress_path)
        if progress_target.is_absolute():
            progress_cb = lambda ev, _p=progress_target: _append_progress_jsonl(_p, ev)
    if progress_cb is not None:
        run_real_segmentation(
            case_key,
            seg_home=Path(model_home),
            cancel_requested=Path(stop_file).exists,
            progress_cb=progress_cb,
        )
    else:
        run_real_segmentation(case_key, seg_home=Path(model_home), cancel_requested=Path(stop_file).exists)

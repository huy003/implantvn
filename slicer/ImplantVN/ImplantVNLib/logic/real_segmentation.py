"""Buoc 3 cho ca THAT: DentalSegmentator (AI) qua ``ivn.seg_runner``, luu mask vao bundle.

Chay NGOAI Slicer (can torch + nnunetv2 + weights CC BY 4.0), ket qua doc lai o UI qua
``seg.npz`` trong thu muc bundle (cung manifest sha256). Mask luon la ``draft_ai`` -> can bac si duyet.
Khong co xoang (DentalSegmentator khong phan doan xoang): RBH chung nhan = UNKNOWN (K11h, phuong an A).
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from ivn.atomic_io import atomic_replace_with_retry
from ivn.seg_runner import (
    SegRunnerConfig,
    SegmentationError,
    WINDOWS_CMD_METACHARS,
    _path_chain_has_symlink,
    check_cancelled,
    compute_volume_hash,
    get_configured_device,
    run_segmentation,
    sanitize_progress_event,
    verify_weights_manifest,
)
from .real_sample import RealSampleBundle, RealSampleError, _SUBDIR, _sha256, load_real_bundle, real_bundle_dir

SEG_SOURCE_VI = "DentalSegmentator (AI, cần bác sĩ duyệt)"
SEG_DATASET = "Dataset112_DentalSegmentator_v100"
SEG_FILES = ("seg.npz", "seg_meta.json")
DEFAULT_WEIGHTS_MANIFEST = (
    Path(__file__).resolve().parents[4] / "config" / "models" / "dentalsegmentator_v100.json"
)
_PREDICTOR = "nnUNetv2_predict"
# Native PE .exe is preferred on Windows; .cmd/.bat are allowed only after
# strict cmd.exe metacharacter rejection (shared with ivn.seg_runner).
_WINDOWS_EXTENSIONS = (".exe", ".cmd", ".bat")
_WINDOWS_BATCH_EXTENSIONS = (".cmd", ".bat")
_WINDOWS_CMD_METACHARS = WINDOWS_CMD_METACHARS
_IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
_IO_REPARSE_TAG_SYMLINK = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
_LINK_REPARSE_TAGS = (_IO_REPARSE_TAG_MOUNT_POINT, _IO_REPARSE_TAG_SYMLINK)
_IS_JUNCTION = getattr(os.path, "isjunction", None)
_HOST_PLATFORM = sys.platform
_ALLOWED_OS_ROOT_SYMLINKS: Dict[str, Dict[str, str]] = {
    "darwin": {"/var": "private/var", "/tmp": "private/tmp", "/etc": "private/etc"},
    "linux": {"/bin": "usr/bin", "/sbin": "usr/sbin", "/lib": "usr/lib", "/lib64": "usr/lib64"},
}
# nhan DentalSegmentator -> khoa mask trong bundle (khop SEGMENT_SPECS cua demo_case)
LABEL_TO_MASK_KEY: Dict[str, str] = {
    "maxilla_upper_skull": "maxilla_skull",
    "mandible": "mandible",
    "upper_teeth": "upper_teeth",
    "lower_teeth": "lower_teeth",
    "mandibular_canal": "mandibular_canal",
}


# Giới hạn bộ nhớ (không phải ngưỡng lâm sàng): CBCT > 20 triệu voxel làm nnU-Net bị OOM trên máy 16 GB dùng chung.
# Weights DentalSegmentator vốn chạy ở ~0.43/0.31/0.43 mm nên hạ về 0.4 mm đẳng hướng gần với bước gốc của mô hình.
MAX_DIRECT_VOXELS = 20_000_000
RESAMPLE_SPACING_MM = 0.4


_EXACT_BLOCK_FACTORS = (1, 2, 4)
_EXACT_INT_DOWNSAMPLE_DTYPES = (np.dtype(np.int8), np.dtype(np.uint8), np.dtype(np.int16), np.dtype(np.uint16))


def _exact_repeat_factors(src_shape: Tuple[int, ...], dst_shape: Tuple[int, ...]) -> Optional[Tuple[int, ...]]:
    """Return power-of-2 integer upsample factors in ``(1, 2, 4)`` when exact, else ``None``."""
    if len(src_shape) != len(dst_shape):
        return None
    factors = []
    for n, o in zip(src_shape, dst_shape):
        if n <= 0 or o < n or o % n != 0:
            return None
        k = o // n
        if k not in _EXACT_BLOCK_FACTORS:
            return None
        factors.append(k)
    return tuple(factors)


def _downsample_volume(vol: Any, target_mm: float):
    from scipy import ndimage
    from ivn.geom.dicom_io import Volume

    shape = vol.data.shape
    sp_kji = (float(vol.spacing[2]), float(vol.spacing[1]), float(vol.spacing[0]))
    new_shape = tuple(max(2, int(round(n * s / target_mm))) for n, s in zip(shape, sp_kji))
    raw_data = np.asarray(vol.data)
    if (
        raw_data.ndim == 3
        and raw_data.dtype in _EXACT_INT_DOWNSAMPLE_DTYPES
        and all(n % 2 == 0 and n // 2 == m for n, m in zip(shape, new_shape))
    ):
        # Exact IEEE-754 proof: sum of 8 int16/uint16 values <= 8*65535 < 2^19,
        # and * 0.125 is exact (2^-3), so float32 equals SciPy float64 trilinear zoom bit-for-bit.
        data = raw_data[0::2, 0::2, 0::2].astype(np.float32, copy=True)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    if dz or dy or dx:
                        data += raw_data[dz::2, dy::2, dx::2]
        data *= np.float32(0.125)
    else:
        data = ndimage.zoom(raw_data, [m / n for m, n in zip(new_shape, shape)],
                            output=np.float32, order=1, grid_mode=True, mode="nearest")
    aff = np.array(vol.affine, float)
    new_aff = aff.copy()
    # grid_mode=True: mép voxel căn nhau -> bước mới = bước cũ x f, gốc dịch (f-1)/2 voxel cũ
    for ax_ijk, ax_kji in ((0, 2), (1, 1), (2, 0)):
        f = shape[ax_kji] / data.shape[ax_kji]
        new_aff[:3, ax_ijk] = aff[:3, ax_ijk] * f
        new_aff[:3, 3] = new_aff[:3, 3] + aff[:3, ax_ijk] * (f - 1.0) * 0.5
    sp_new = tuple(float(np.linalg.norm(new_aff[:3, i])) for i in range(3))
    nv = Volume(data=data, affine=new_aff, spacing=sp_new, series_uid=vol.series_uid,
                provenance={"source": "real_sample_bundle", "resampled_for_memory_mm": target_mm})
    return nv, shape


def _normalize_target_shape(shape_orig: Any) -> Tuple[int, ...]:
    raw = tuple(shape_orig)
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in raw):
        raise SegmentationUnavailable(f"Kích thước đích phóng lại mask không hợp lệ: {raw!r}")
    return tuple(int(x) for x in raw)


def _canonical_bool_array(mask: np.ndarray) -> np.ndarray:
    mask_b = np.asarray(mask, dtype=bool)
    if mask_b.size > 0 and int(mask_b.view(np.uint8).max()) > 1:
        return mask_b.view(np.uint8) != 0
    return mask_b


def _upsample_mask(mask: np.ndarray, shape_orig) -> np.ndarray:
    mask_b = _canonical_bool_array(mask)
    target = _normalize_target_shape(shape_orig)
    factors = _exact_repeat_factors(mask_b.shape, target)
    if factors is not None:
        out = mask_b.copy() if all(k == 1 for k in factors) else mask_b
        for axis, k in enumerate(factors):
            if k > 1:
                out = np.repeat(out, k, axis=axis)
        return out
    from scipy import ndimage

    if mask_b.ndim == 3 and len(target) == 3 and all(n > 0 and o > 0 for n, o in zip(mask_b.shape, target)):
        # Separable nearest-neighbor zoom using SciPy's exact 1D index mapping per axis.
        idxs = [
            ndimage.zoom(np.arange(n, dtype=np.intp), o / n, order=0, grid_mode=True, mode="nearest")
            for n, o in zip(mask_b.shape, target)
        ]
        got_shape = tuple(len(ax) for ax in idxs)
        if got_shape != target:
            raise SegmentationUnavailable(f"Phóng lại mask sai kích thước {got_shape} != {target}")
        out_u8 = np.ascontiguousarray(mask_b, dtype=bool).view(np.uint8)
        for axis in (2, 1, 0):
            out_u8 = np.take(out_u8, idxs[axis], axis=axis)
        return out_u8.view(np.bool_)

    out = ndimage.zoom(mask_b.astype(np.uint8), [o / n for o, n in zip(target, mask_b.shape)],
                       order=0, grid_mode=True, mode="nearest")
    if out.shape != target:
        raise SegmentationUnavailable(f"Phóng lại mask sai kích thước {out.shape} != {target}")
    return out.astype(bool)


def _mask_matches_upsampled(mask: np.ndarray, low_res_mask: np.ndarray, shape_orig: Optional[Tuple[int, ...]]) -> bool:
    """Return True iff *mask* matches nearest-neighbor upsampling of *low_res_mask* without allocating full-res copies."""
    low_b = _canonical_bool_array(low_res_mask)
    if shape_orig is None:
        if mask.shape != low_b.shape:
            return False
        if mask.dtype == np.bool_:
            return bool((mask.view(np.uint8) == low_b.view(np.uint8)).all())
        return bool(np.array_equal(mask, low_b))
    target = _normalize_target_shape(shape_orig)
    if mask.shape != target:
        return False
    if mask.dtype != np.bool_:
        expected = _upsample_mask(low_b, target)
        return bool(np.array_equal(mask, expected))
    factors = _exact_repeat_factors(low_b.shape, target)
    if factors is not None and low_b.ndim == 3 and mask.flags.c_contiguous:
        n0, n1, n2 = low_b.shape
        k0, k1, k2 = factors
        low_u8 = low_b.view(np.uint8)
        mv_u8 = mask.view(np.uint8).reshape(n0, k0, n1, k1, n2, k2)
        for d0 in range(k0):
            for d1 in range(k1):
                for d2 in range(k2):
                    if not bool((mv_u8[:, d0, :, d1, :, d2] == low_u8).all()):
                        return False
        return True
    expected = _upsample_mask(low_b, target)
    return bool((mask.view(np.uint8) == expected.view(np.uint8)).all())


class SegmentationUnavailable(RealSampleError):
    """Thieu may phan doan / weights: Buoc 3 giu khoa (fail-closed)."""


def _is_allowed_os_root_symlink(path: Path) -> bool:
    """Allow only verified canonical OS root aliases (e.g. macOS /var -> private/var)."""
    allowed = _ALLOWED_OS_ROOT_SYMLINKS.get(_HOST_PLATFORM)
    if not allowed:
        return False
    expected = allowed.get(path.as_posix())
    if expected is None:
        return False
    try:
        target = path.readlink()
    except (OSError, AttributeError):
        return False
    return str(target).lstrip("/") == expected


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True for POSIX/Windows symlinks or Windows NTFS directory junctions."""
    try:
        st = path.lstat()
        if stat.S_ISLNK(st.st_mode):
            return True
        if path.is_symlink():
            return True
        if callable(_IS_JUNCTION) and _IS_JUNCTION(path):
            return True
    except (OSError, ValueError):
        return True
    if getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS:
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & 0x0400)


def _has_symlink_in_chain(path: Path) -> bool:
    """Check the leaf and every ancestor directory up to root for symlinks/junctions (AUDIT-V251 P2-2)."""
    cur = path
    while True:
        parent = cur.parent
        if parent == cur:
            break
        if _is_symlink_or_junction(cur) and not _is_allowed_os_root_symlink(cur):
            return True
        cur = parent
    return False


def _usable_predictor(path: Path, *, windows: bool) -> bool:
    # Check the leaf AND full parent directory chain before following any link with is_file().
    try:
        raw = str(path)
        if "\x00" in raw or _has_symlink_in_chain(path) or not path.is_file():
            return False
        if windows:
            if raw != raw.rstrip(" ."):
                return False
            suffix = path.suffix.lower()
            if path.stem.lower() != _PREDICTOR.lower() or suffix not in _WINDOWS_EXTENSIONS:
                return False
            if suffix in _WINDOWS_BATCH_EXTENSIONS and any(ch in WINDOWS_CMD_METACHARS for ch in raw):
                return False
            return True
        return path.name == _PREDICTOR and os.access(path, os.X_OK)
    except (OSError, ValueError):
        return False


def _resolve_nnunet_predict(venv: Path, *, platform: Optional[str] = None) -> Path:
    """Use an explicit absolute IVN_NNUNET_PREDICT, then the local venv, then PATH."""
    windows = (sys.platform if platform is None else platform) in ("win32", "nt")
    override = os.environ.get("IVN_NNUNET_PREDICT")
    if override is not None:
        exe = Path(override)
        if exe.is_absolute() and _usable_predictor(exe, windows=windows):
            return exe
        raise SegmentationUnavailable(
            "IVN_NNUNET_PREDICT không hợp lệ. Cần đường dẫn tuyệt đối tới tệp thực thi "
            "nnUNetv2_predict, không dùng liên kết tượng trưng.")

    if windows:
        candidates = [venv / "Scripts" / (_PREDICTOR + ext) for ext in _WINDOWS_EXTENSIONS]
        candidates.append(venv / "bin" / (_PREDICTOR + ".exe"))
    else:
        candidates = [venv / "bin" / _PREDICTOR]
    for exe in candidates:
        if _usable_predictor(exe, windows=windows):
            return exe

    found = shutil.which(_PREDICTOR)
    if found:
        exe = Path(found)
        if exe.is_absolute() and _usable_predictor(exe, windows=windows):
            return exe
    expected = "venv\\Scripts\\nnUNetv2_predict.exe trên Windows" if windows else "venv/bin/nnUNetv2_predict"
    raise SegmentationUnavailable(
        f"Chưa cài nnU-Net hoặc tệp không chạy được. Kiểm tra {expected} và PATH "
        "(xem docs/RUNBOOK_SLICER.md, mục DentalSegmentator).")


def check_weights_integrity(
    results_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    require_pinned: bool = False,
) -> Optional[Dict[str, Any]]:
    """Verify offline DentalSegmentator weights against checksum manifest (zero path echo).

    - Always fails closed on symlinks/junctions or any SHA-256 / byte-size mismatch.
    - When the manifest is pinned (or ``require_pinned=True``), fails closed on
      missing files or unpinned status.
    - When the manifest is ``UNPINNED`` and ``require_pinned=False``, proceeds
      non-breakingly after confirming zero symlinks/mismatches.
    """
    chosen = DEFAULT_WEIGHTS_MANIFEST if manifest_path is None else Path(manifest_path)
    try:
        report = verify_weights_manifest(
            Path(results_dir),
            chosen,
            require_pinned=require_pinned,
        )
    except SegmentationError:
        raise SegmentationUnavailable(
            "Manifest kiểm tra mã băm weights DentalSegmentator không hợp lệ (fail-closed)."
        ) from None
    status = report.get("status")
    errors = report.get("errors", ())
    if status == "MISSING" and "MANIFEST_NOT_FOUND" in errors:
        if manifest_path is None and not require_pinned:
            return None
        raise SegmentationUnavailable(
            "Thiếu tệp manifest kiểm tra mã băm weights DentalSegmentator."
        )
    if status == "SYMLINK_REJECTED":
        raise SegmentationUnavailable(
            "Từ chối liên kết tượng trưng (symlink/junction) ở thư mục hoặc tệp weights DentalSegmentator."
        )
    if status == "MISMATCH":
        raise SegmentationUnavailable(
            "Mã băm SHA-256 hoặc kích thước tệp weights DentalSegmentator không khớp manifest (fail-closed)."
        )
    if report.get("pinned") and status != "PASS":
        raise SegmentationUnavailable(
            f"Thiếu hoặc không đọc được tệp weights {SEG_DATASET} theo manifest đã khóa mã băm."
        )
    if require_pinned and not report.get("ok"):
        raise SegmentationUnavailable(
            "Manifest weights DentalSegmentator chưa khóa mã băm SHA-256 (UNPINNED)."
        )
    return report


_LOGGER = logging.getLogger(__name__)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _weights_profile_sha256(report: Optional[Dict[str, Any]]) -> Optional[str]:
    """Derive a deterministic combined SHA-256 digest from a pinned PASS weights report."""
    if not isinstance(report, dict):
        return None
    if report.get("status") != "PASS" or report.get("pinned") is not True:
        return None
    files = report.get("files")
    if not isinstance(files, dict) or not files:
        return None
    pairs = []
    for key in sorted(files):
        entry = files.get(key)
        sha = entry.get("actual_sha256") if isinstance(entry, dict) else None
        if type(sha) is not str or not _SHA256_HEX_RE.fullmatch(sha):
            return None
        pairs.append((str(key), sha))
    canonical = json.dumps(pairs, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _emit_sanitized_progress(
    progress_cb: Optional[Callable[[Dict[str, Any]], None]],
    stage: str,
    pct: Optional[int],
    start_monotonic: float,
) -> None:
    if progress_cb is None:
        return
    clean = sanitize_progress_event(
        {"stage": stage, "pct": pct, "elapsed_s": max(0.0, time.monotonic() - start_monotonic)}
    )
    if clean is None:
        return
    try:
        progress_cb(clean)
    except Exception as exc:  # noqa: BLE001 - UI callback must never abort inference
        _LOGGER.debug("real_segmentation: progress callback failed (%s)", type(exc).__name__)


def _segmentator_paths_and_report(
    seg_home: Path,
    *,
    platform: Optional[str] = None,
    manifest_path: Optional[Path] = None,
    require_pinned_weights: bool = False,
) -> Tuple[Dict[str, Path], Optional[Dict[str, Any]]]:
    if "\x00" in str(seg_home):
        raise SegmentationUnavailable("Đường dẫn thư mục DentalSegmentator không hợp lệ.")
    exe = _resolve_nnunet_predict(Path(seg_home) / "venv", platform=platform)
    results = Path(seg_home) / "nnUNet_results"
    ds_dir = results / SEG_DATASET
    if _path_chain_has_symlink(ds_dir):
        raise SegmentationUnavailable(
            "Từ chối liên kết tượng trưng (symlink/junction) ở thư mục hoặc tệp weights DentalSegmentator."
        )
    if not ds_dir.is_dir():
        raise SegmentationUnavailable(
            f"Chưa có weights {SEG_DATASET} trong IVN_SEG_HOME/nnUNet_results (Zenodo 10829675, CC BY 4.0)."
        )
    report = check_weights_integrity(
        results,
        manifest_path=manifest_path,
        require_pinned=require_pinned_weights,
    )
    return {"exe": exe, "results": results}, report


def _segmentator_paths(
    seg_home: Path,
    *,
    platform: Optional[str] = None,
    manifest_path: Optional[Path] = None,
    require_pinned_weights: bool = False,
) -> Dict[str, Path]:
    paths, _ = _segmentator_paths_and_report(
        seg_home,
        platform=platform,
        manifest_path=manifest_path,
        require_pinned_weights=require_pinned_weights,
    )
    return paths


_DEFAULT_SEGMENTATOR_PATHS = _segmentator_paths


def _input_volume(bundle: RealSampleBundle):
    from ivn.geom.dicom_io import Volume

    big = bundle.volume_data.size > MAX_DIRECT_VOXELS
    vol = Volume(
        data=bundle.volume_data if big else np.asarray(bundle.volume_data, dtype=np.float32),
        affine=np.asarray(bundle.volume_affine_lps, float),
        spacing=tuple(float(s) for s in bundle.meta["spacing_mm"]), series_uid=bundle.case_id,
        provenance={"source": "real_sample_bundle"},
    )
    if big:
        return _downsample_volume(vol, RESAMPLE_SPACING_MM)
    return vol, None


def _reject_json_constant(_token: str) -> Any:
    raise RealSampleError("JSON chứa hằng số không hợp chuẩn (NaN/Infinity).")


def _strict_json_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise RealSampleError("JSON chứa số thực vượt phạm vi hữu hạn.")
    return val


def _reject_duplicate_json_keys(pairs: list) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise RealSampleError("JSON chứa khóa trùng lặp không hợp lệ.")
        out[key] = val
    return out


def _loads_strict_json(raw: Any, label: str) -> Dict[str, Any]:
    if isinstance(raw, (bytes, bytearray)):
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RealSampleError(f"Tệp JSON {label} không phải UTF-8 hợp lệ.") from exc
    elif isinstance(raw, str):
        text = raw
    else:
        raise RealSampleError(f"Tệp JSON {label} không hợp lệ.")
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_json_constant,
            parse_float=_strict_json_float,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except RealSampleError:
        raise
    except RecursionError as exc:
        raise RealSampleError(f"Tệp JSON {label} lồng nhau vượt giới hạn an toàn.") from exc
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        raise RealSampleError(f"Tệp JSON {label} không hợp lệ.") from exc
    if not isinstance(parsed, dict):
        raise RealSampleError(f"Tệp JSON {label} phải là JSON object.")
    return parsed


def _sha256_fileobj(fh: Any, *, chunk_bytes: int = 1 << 22) -> str:
    h = hashlib.sha256()
    while True:
        chunk = fh.read(chunk_bytes)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def _identity_and_meta(d: Path, man: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, Any]]:
    hashes = man.get("sha256")
    if not isinstance(hashes, dict):
        raise RealSampleError("manifest.json thiếu hoặc sai kiểu trường sha256")
    meta_bytes = (d / "meta.json").read_bytes()
    if hashes.get("meta.json") != hashlib.sha256(meta_bytes).hexdigest():
        raise RealSampleError("Sai sha256 volume ở meta.json")
    with open(d / "arrays.npz", "rb") as fh:
        arrays_sha = _sha256_fileobj(fh)
    if hashes.get("arrays.npz") != arrays_sha:
        raise RealSampleError("Sai sha256 volume ở arrays.npz")
    info = _loads_strict_json(meta_bytes, "meta.json")
    if not info.get("case_id") or not info.get("case_key"):
        raise RealSampleError("Thiếu ID ca")
    identity = {
        "case_id": info["case_id"],
        "case_key": info["case_key"],
        "volume_sha256": hashes["arrays.npz"],
        "meta_sha256": hashes["meta.json"],
    }
    return identity, info


def _identity(d: Path, man: Dict[str, Any]) -> Dict[str, str]:
    identity, _ = _identity_and_meta(d, man)
    return identity


def run_real_segmentation(
    case_key: str, *, seg_home: Path, device: Optional[str] = None, runner_fn: Any = None,
    cancel_requested: Optional[Callable[[], bool]] = None,
    manifest_path: Optional[Path] = None,
    require_pinned_weights: bool = False,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    start_monotonic = time.monotonic()
    check_cancelled(cancel_requested)
    requested_device = get_configured_device(device)
    bdir = real_bundle_dir(case_key)
    man = _loads_strict_json((bdir / "manifest.json").read_text(encoding="utf-8"), "manifest.json")
    identity = _identity(bdir, man)
    bundle = load_real_bundle(bdir)
    if bundle.case_key != case_key or bundle.case_id != identity["case_id"]:
        raise RealSampleError("Sai phiên volume")
    # Different full-resolution volumes can yield identical resampled tensors.
    cache = bdir / "seg_cache" / identity["volume_sha256"]
    weights_sha256: Optional[str] = None
    if runner_fn is None:
        if _segmentator_paths is _DEFAULT_SEGMENTATOR_PATHS:
            paths, w_report = _segmentator_paths_and_report(
                Path(seg_home),
                manifest_path=manifest_path,
                require_pinned_weights=require_pinned_weights,
            )
            weights_sha256 = _weights_profile_sha256(w_report)
        else:
            paths = _segmentator_paths(
                Path(seg_home),
                manifest_path=manifest_path,
                require_pinned_weights=require_pinned_weights,
            )
        cfg = SegRunnerConfig(
            device=requested_device, backend="nnunet_cli", cache_dir=cache,
            model_version="DentalSegmentator@Zenodo10829675-v100",
            executable_path=paths["exe"], model_dir=paths["results"], dataset_name=SEG_DATASET,
            timeout_seconds=6 * 3600.0,
            weights_sha256=weights_sha256,
        )
    else:  # test: runner giả
        if manifest_path is not None or require_pinned_weights:
            w_report = check_weights_integrity(
                Path(seg_home) / "nnUNet_results",
                manifest_path=manifest_path,
                require_pinned=require_pinned_weights,
            )
            weights_sha256 = _weights_profile_sha256(w_report)
        cfg = SegRunnerConfig(
            device=requested_device, backend="nnunet_cli", cache_dir=cache,
            model_version="fake", dataset_name=SEG_DATASET,
            weights_sha256=weights_sha256,
        )
    run_vol, shape_orig = _input_volume(bundle)
    check_cancelled(cancel_requested)
    res = run_segmentation(
        run_vol,
        cfg,
        runner_fn=runner_fn,
        cancel_requested=cancel_requested,
        progress_cb=progress_cb,
    )
    check_cancelled(cancel_requested)
    if (res.model_version != cfg.model_version or res.metadata.get("review_status") != "draft_ai"
            or res.metadata.get("series_sha256") != hashlib.sha256(bundle.case_id.encode("utf-8")).hexdigest()
            or res.input_sha256 != res.metadata.get("input_sha256")
            or res.input_sha256 != compute_volume_hash(run_vol, model_version=cfg.model_version)):
        raise SegmentationUnavailable("Kết quả phân đoạn sai phiên hoặc mô hình")
    masks = {}
    if shape_orig is not None:
        _emit_sanitized_progress(progress_cb, "upsample", None, start_monotonic)
    for name, lm in res.labels.items():
        check_cancelled(cancel_requested)
        key = LABEL_TO_MASK_KEY.get(name)
        if key is None:
            raise SegmentationUnavailable(f"Nhãn lạ từ DentalSegmentator: {name!r} (từ chối, không đoán).")
        m = np.asarray(lm.data, dtype=bool)
        masks[key] = _upsample_mask(m, shape_orig) if shape_orig is not None else m
    # S2-4 locked 15-key allowlist (14 keys here + mask_sha256 added in save_segmentation).
    # Ladder telemetry (ladder_stage_reached, nnunet_internal_results_on_cpu) stays strictly
    # in SegmentationResult.metadata / telemetry reports — NEVER added to seg_meta.json.
    meta = {
        **identity, "input_sha256": res.input_sha256,
        "source": SEG_SOURCE_VI, "review_status": "draft_ai", "model_version": res.model_version,
        "device_used": res.device_used,
        "cuda_oom_fallback": bool(res.metadata.get("cuda_oom_fallback", False)),
        "runtime_seconds": res.runtime_seconds,
        "voxels": {k: int(v.sum()) for k, v in masks.items()},
        "input_resampled_mm": RESAMPLE_SPACING_MM if shape_orig is not None else None,
        "sinus": "KHÔNG có (DentalSegmentator không phân đoạn xoang) — RBH chứng nhận = UNKNOWN",
    }
    return save_segmentation(bdir, masks, meta, cancel_requested=cancel_requested)


def save_segmentation(
    bundle_dir: Path, masks: Dict[str, np.ndarray], meta: Dict[str, Any], *,
    cancel_requested: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Stage files, snapshot .bak copies, and publish transactionally with rollback on error."""
    d = Path(bundle_dir)
    check_cancelled(cancel_requested)
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        stage = Path(tmp)
        np.savez_compressed(stage / "seg.npz", **{f"mask__{k}": np.asarray(v, bool) for k, v in masks.items()})
        bound = dict(meta, mask_sha256=_sha256(stage / "seg.npz"))
        (stage / "seg_meta.json").write_text(
            json.dumps(bound, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        man = _loads_strict_json((d / "manifest.json").read_text(encoding="utf-8"), "manifest.json")
        if any(meta.get(k) != v for k, v in _identity(d, man).items()):
            raise RealSampleError("Volume thay đổi trong khi phân đoạn")
        man["seg_input_sha256"] = meta["input_sha256"]
        for name in SEG_FILES:
            man["sha256"][name] = _sha256(stage / name)
        (stage / "manifest.json").write_text(
            json.dumps(man, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        check_cancelled(cancel_requested)
        publish_order = (*SEG_FILES, "manifest.json")
        backups: Dict[str, Path] = {}
        for name in publish_order:
            existing = d / name
            if existing.is_file():
                bak = stage / f"{name}.bak"
                shutil.copy2(existing, bak)
                backups[name] = bak
        replaced = []
        try:
            for name in publish_order:
                atomic_replace_with_retry(stage / name, d / name)
                replaced.append(name)
        except BaseException:
            for name in reversed(replaced):
                target = d / name
                bak = backups.get(name)
                try:
                    if bak is not None and bak.is_file():
                        atomic_replace_with_retry(bak, target)
                    else:
                        target.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
    return bound


def _model_version(meta: Any) -> str:
    """Fail closed on metadata without a usable model identifier (never KeyError, never trust the cache)."""
    value = meta.get("model_version") if isinstance(meta, dict) else None
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise RealSampleError(
            "Siêu dữ liệu phân đoạn thiếu hoặc sai model_version: coi cache là không hợp lệ, "
            "cần chạy lại phân đoạn.")
    return value


def _load_legacy_volume_bundle(
    d: Path,
    man: Dict[str, Any],
    meta_doc: Dict[str, Any],
    arrays_fh: Any,
) -> RealSampleBundle:
    """Construct a minimal verified ``RealSampleBundle`` from an already-hashed open ``arrays.npz`` handle."""
    from .real_sample import BUNDLE_FORMAT, CLINIC_DATA_KIND, REAL_DATA_KIND, _CLINIC_KEY

    if man.get("format") != BUNDLE_FORMAT:
        raise RealSampleError(f"Bundle ca thật: định dạng không hỗ trợ {man.get('format')!r}")
    clinic = meta_doc.get("data_kind") == CLINIC_DATA_KIND
    if not clinic and meta_doc.get("data_kind") != REAL_DATA_KIND:
        raise RealSampleError(f"Bundle ca thật: data_kind không phải {REAL_DATA_KIND}")
    case_key = meta_doc.get("case_key")
    if not isinstance(case_key, str) or clinic != bool(_CLINIC_KEY.fullmatch(case_key)):
        raise RealSampleError("Mã ca không khớp loại dữ liệu.")
    if clinic:
        raise RealSampleError("Không xác thực được ID volume cũ")
    info_block = meta_doc.get("info")
    if not isinstance(info_block, dict):
        raise RealSampleError("meta.json thiếu hoặc sai kiểu trường info")
    arrays_fh.seek(0)
    with np.load(arrays_fh, allow_pickle=False) as npz:
        volume_data = npz["volume_data"]
        volume_affine_lps = npz["volume_affine_lps"]
    return RealSampleBundle(
        case_key=case_key,
        case_id=meta_doc["case_id"],
        pathway=meta_doc["pathway"],
        data_kind=meta_doc["data_kind"],
        disclaimer_vi=meta_doc["disclaimer_vi"],
        volume_data=volume_data,
        volume_affine_lps=volume_affine_lps,
        meshes=[],
        meta=info_block,
        locks={},
        out_dir=d,
        source_hashes={n: man["sha256"][n] for n in ("arrays.npz", "meta.json")},
    )


def _legacy_cache(
    d: Path,
    meta: Dict[str, Any],
    *,
    _verified_bundle: Optional[RealSampleBundle] = None,
):
    """Old exports lack source fields. Validate the case and recompute the cache key first."""
    from ivn.seg_runner import _load_from_cache

    model_version = _model_version(meta)
    bundle = _verified_bundle if _verified_bundle is not None else load_real_bundle(d)
    source = bundle.meta.get("dcm_sha256_16")
    if (not source or bundle.case_key != d.name or bundle.case_key not in _SUBDIR or
            bundle.case_id != f"BLUESKY-{_SUBDIR[bundle.case_key].upper()}-{source[:8]}"):
        raise RealSampleError("Không xác thực được ID volume cũ")
    vol, shape = _input_volume(bundle)
    cfg = SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=d / "seg_cache",
                          model_version=model_version, dataset_name=SEG_DATASET)
    digest = compute_volume_hash(vol, model_version=cfg.model_version)
    try:
        cached = _load_from_cache(vol, cfg, digest, "cpu", time.perf_counter(), legacy=True)
    except SegmentationError as exc:
        raise RealSampleError("Cache cũ không hợp lệ") from exc
    if cached is None:
        raise RealSampleError("Không có cache khớp volume cũ")
    return cached, shape


def load_segmentation(
    bundle_dir: Path, *, cancel_requested: Optional[Callable[[], bool]] = None,
) -> Optional[Dict[str, Any]]:
    check_cancelled(cancel_requested)
    d = Path(bundle_dir)
    seg_path = d / "seg.npz"
    if not os.path.lexists(seg_path):
        return None
    if _is_symlink_or_junction(seg_path):
        raise RealSampleError("Từ chối liên kết tượng trưng (symlink/junction) ở seg.npz")
    if not seg_path.is_file():
        raise RealSampleError("Tệp bundle không phải tệp thường: seg.npz")
    for name in ("manifest.json", "meta.json", "arrays.npz", "seg_meta.json"):
        fpath = d / name
        if not os.path.lexists(fpath):
            raise RealSampleError(f"Thiếu tệp bundle: {name}")
        if _is_symlink_or_junction(fpath):
            raise RealSampleError(f"Từ chối liên kết tượng trưng (symlink/junction) ở {name}")
        if not fpath.is_file():
            raise RealSampleError(f"Tệp bundle không phải tệp thường: {name}")
    man = _loads_strict_json((d / "manifest.json").read_text(encoding="utf-8"), "manifest.json")
    hashes = man.get("sha256")
    if not isinstance(hashes, dict):
        raise RealSampleError("manifest.json thiếu hoặc sai kiểu trường sha256")
    meta_bytes = (d / "meta.json").read_bytes()
    if hashes.get("meta.json") != hashlib.sha256(meta_bytes).hexdigest():
        raise RealSampleError("Sai sha256 volume ở meta.json")
    meta_doc = _loads_strict_json(meta_bytes, "meta.json")
    case_id = meta_doc.get("case_id")
    case_key = meta_doc.get("case_key")
    if not isinstance(case_id, str) or not case_id.strip() or not isinstance(case_key, str) or not case_key.strip():
        raise RealSampleError("Thiếu ID ca")
    legacy_bundle: Optional[RealSampleBundle] = None
    is_legacy = False
    with open(d / "arrays.npz", "rb") as arrays_fh:
        arrays_sha = _sha256_fileobj(arrays_fh)
        if hashes.get("arrays.npz") != arrays_sha:
            raise RealSampleError("Sai sha256 volume ở arrays.npz")
        identity = {
            "case_id": case_id,
            "case_key": case_key,
            "volume_sha256": hashes["arrays.npz"],
            "meta_sha256": hashes["meta.json"],
        }
        payload = {name: (d / name).read_bytes() for name in SEG_FILES}
        for name, data in payload.items():
            if hashes.get(name) != hashlib.sha256(data).hexdigest():
                raise RealSampleError(f"Phân đoạn ca thật: sai sha256 ở {name}")
        meta = _loads_strict_json(payload["seg_meta.json"], "seg_meta.json")
        _model_version(meta)
        if meta.get("review_status") != "draft_ai":
            raise RealSampleError("Phân đoạn phải ở trạng thái draft_ai")
        source_fields = set(identity) | {"mask_sha256", "input_sha256"}
        if "seg_input_sha256" not in man and source_fields.isdisjoint(meta):
            # Reuse the already-verified open file descriptor (zero TOCTOU, zero re-hash, skip meshes).
            legacy_bundle = _load_legacy_volume_bundle(d, man, meta_doc, arrays_fh)
            is_legacy = True
        elif (any(meta.get(k) != v for k, v in identity.items())
              or not meta.get("input_sha256") or meta["input_sha256"] != man.get("seg_input_sha256")
              or meta.get("mask_sha256") != hashes["seg.npz"]):
            raise RealSampleError("Phân đoạn sai phiên volume hoặc mask")
    cached = None
    shape = None
    if is_legacy:
        cached, shape = _legacy_cache(d, meta, _verified_bundle=legacy_bundle)
        meta.update(identity, input_sha256=cached.input_sha256, mask_sha256=hashes["seg.npz"])
    check_cancelled(cancel_requested)
    masks = {}
    info_block = meta_doc.get("info")
    if not isinstance(info_block, dict):
        raise RealSampleError("meta.json thiếu hoặc sai kiểu trường info")
    dims = info_block.get("dims_kji")
    if (
        not isinstance(dims, (list, tuple))
        or len(dims) != 3
        or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in dims)
    ):
        raise RealSampleError("meta.json thiếu hoặc sai kiểu trường info.dims_kji")
    with np.load(io.BytesIO(payload["seg.npz"]), allow_pickle=False) as npz:
        for name, key in LABEL_TO_MASK_KEY.items():
            field = f"mask__{key}"
            if field not in npz.files:
                continue
            check_cancelled(cancel_requested)
            mask = npz[field]
            if mask.dtype != np.bool_ or mask.shape != tuple(dims):
                raise RealSampleError("Sai kiểu hoặc kích thước mask")
            if cached is not None:
                if name not in cached.labels:
                    raise RealSampleError("Nhãn không có trong cache")
                data = cached.labels[name].data
                if not _mask_matches_upsampled(mask, data, shape):
                    raise RealSampleError("Mask cũ khác cache của volume")
            masks[key] = mask
        if not masks or len(masks) != len(npz.files) or (cached is not None and len(masks) != len(cached.labels)):
            raise RealSampleError("Danh sách mask không khớp")
    check_cancelled(cancel_requested)
    try:
        json.dumps(meta, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RealSampleError("Siêu dữ liệu phân đoạn chứa giá trị số không hữu hạn hoặc không hợp chuẩn JSON.") from exc
    return {"masks": masks, "meta": meta}

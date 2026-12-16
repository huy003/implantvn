"""Nhập CBCT + IOS tại máy. Không lưu đường dẫn, tên gốc hay thẻ định danh DICOM."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Optional
from uuid import uuid4

import numpy as np

from ivn import frames, mesh_io, mesh_qc
from ivn.geom import dicom_io
from ivn.geom.grid import validate_voxel_affine
from ivn.mesh_ops import mesh_topology_report

from . import real_sample as rs
from .demo_case import MeshData, _find_repo_root
from .pano_step import PanoStepError, _validate_fdi_choice

_PATHWAYS = {"lower": "mandible", "upper": "maxilla"}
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
        if Path(path).suffix.lower() not in (".stl", ".ply"):
            raise ClinicImportError("Chọn một tệp IOS .stl hoặc .ply.")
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
        raise ClinicImportError("Không đọc được IOS. Kiểm tra STL/PLY, tọa độ hữu hạn và đơn vị mm.") from None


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
    meta = {
        "jaw": jaw, "requested_fdi": requested, "frame": "CBCT_LPS",
        "dims_kji": list(vol.data.shape), "spacing_mm": list(vol.spacing),
        "gray_min": float(vol.data.min()), "gray_max": float(vol.data.max()),
        "intensity_unit": vol.provenance["intensity_unit"], "source_kind": vol.provenance["source_kind"],
        "warnings": vol.provenance.get("warnings", []),
        "meshes": [{"name": mesh.name, "n_vertices": len(mesh.vertices_lps),
                    "n_faces": len(mesh.faces), "qc_ok": True, **frame}],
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


def _segmentator_diagnostic(stream: Optional[BinaryIO]) -> str:
    """Drain stderr even after a match. Only fixed messages may leave this reader."""
    reason = "Kiểm tra môi trường và bộ nhớ."
    if stream is None:
        return reason
    overlap = b""
    while chunk := stream.read(4096):
        data = overlap + chunk.lower()
        if re.search(rb"\boom\b|out of memory|outofmemory|memoryerror|cannot allocate memory|bad_alloc", data):
            reason = "Không đủ bộ nhớ (OOM)."
        elif re.search(rb"modulenotfounderror|no module named|importerror|dll load failed", data):
            reason = "Thiếu hoặc không nạp được thư viện phụ thuộc."
        overlap = data[-64:]  # A diagnostic may straddle two reads.
    return reason


def _run_segmentator(key, seg_home, cancel_requested):
    from ivn.seg_runner import check_cancelled, terminate_process_tree
    from .real_segmentation import _segmentator_paths, run_real_segmentation

    home = os.environ.get("SLICER_HOME")
    if not home:
        return run_real_segmentation(key, seg_home=seg_home, cancel_requested=cancel_requested)

    # Slicer sets PYTHONHOME and PYTHONPATH to its own standard library.
    # The external nnU-Net venv may run another Python version. Isolate the
    # runner so no thread ever changes the environment of the Slicer UI.
    check_cancelled(cancel_requested)
    _segmentator_paths(seg_home)
    python = Path(home) / "bin" / ("python-real.exe" if os.name == "nt" else "python-real")
    root = _find_repo_root()
    paths = [str(root), str(root / "slicer" / "ImplantVN")]
    paths.extend(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)
    extra_popen = {}
    if sys.platform == "win32" or os.name == "nt":
        extra_popen["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    else:
        extra_popen["start_new_session"] = True
    tmp_dir = Path(tempfile.mkdtemp(prefix="ivn_seg_parent_"))
    try:
        seg_tmp = tmp_dir / "seg_tmp"
        seg_tmp.mkdir(parents=True, exist_ok=True)
        stop = tmp_dir / "cancel"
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
            try:
                while proc.poll() is None:
                    if cancel_requested and cancel_requested():
                        if not stop.exists():
                            # Let the runner clean up temporary volumes and refuse publication.
                            stop.touch()
                            cancel_started = time.monotonic()
                        elif cancel_started is not None and (time.monotonic() - cancel_started) >= _CANCEL_GRACE_SECONDS:
                            terminate_process_tree(proc)
                            break
                    try:
                        proc.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                if proc.poll() is None:
                    terminate_process_tree(proc)
                raise
        check_cancelled(cancel_requested)
        if proc.returncode:
            raise ClinicImportError(f"DentalSegmentator dừng với mã thoát {proc.returncode}. {diagnostic.result()}")
    finally:
        _cleanup_dir_with_retry(tmp_dir)


def segment_clinic_case(bundle: rs.RealSampleBundle, *, seg_home: Path, cancel_requested=None):
    """Run off the UI thread. Never mutate the live bundle or reuse a demo mask."""
    from .real_segmentation import load_segmentation

    validate_clinic_identity(bundle)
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
    case_key, model_home, stop_file = sys.argv[1:]
    run_real_segmentation(case_key, seg_home=Path(model_home), cancel_requested=Path(stop_file).exists)

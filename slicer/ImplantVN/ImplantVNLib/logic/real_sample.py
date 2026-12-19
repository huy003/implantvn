"""Bundle CBCT và IOS. Ca mẫu BlueSky và ca nhập tại máy có mã và nơi lưu riêng.

Thuan Python (khong cham slicer/qt). Du lieu doc tu thu muc ngoai repo
(``$IVN_EXTERNAL_SAMPLES_DIR`` hoac ``config/external_samples.local.json`` da gitignore) va CHI
ghi ca mẫu vao ``outputs/demo_bundles/`` (gitignored). Khong bao gio commit du lieu that.

Nguyen tac fail-closed: moi buoc can du lieu chua co (phan doat AI, vi tri FDI, nguong xam da
duyet, dang ky IOS-CBCT) bi KHOA kem ly do tieng Viet; khong ha nguong, khong tu dat mac dinh.
File la du lieu khong tin cay: chi doc bang ``ivn.geom.dicom_io`` / ``ivn.mesh_io``, khong chay
bat ky file thuc thi nao, khong mo .bsp (chi dua dung 1 file .dcm vao bo doc qua thu muc tam).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .demo_case import DemoCaseError, MeshData, _find_repo_root, default_bundle_root

ENV_VAR = "IVN_EXTERNAL_SAMPLES_DIR"
LOCAL_CONFIG_NAME = "external_samples.local.json"
REAL_DATA_KIND = "REAL_ANONYMIZED_CBCT"
CLINIC_DATA_KIND = "LOCAL_CLINIC_CBCT"
CLINIC_BANNER_VI = "CA PHÒNG KHÁM · CHỈ LƯU TẠI MÁY · NGHIÊN CỨU, KHÔNG DÙNG LÂM SÀNG"
_CLINIC_KEY = re.compile(r"clinic_(lower|upper)_[0-9a-f]{32}")
REAL_BANNER_VI = "DỮ LIỆU MẪU NGƯỜI THẬT ĐÃ ẨN DANH – CHỈ NỘI BỘ – KHÔNG DÙNG LÂM SÀNG"
REAL_CASE_KEYS: Tuple[str, ...] = ("real_lower", "real_upper")
REAL_COMBO_LABELS: Dict[str, str] = {
    "real_lower": "Ca mẫu thật – hàm dưới (BlueSky, ẩn danh – chỉ nội bộ)",
    "real_upper": "Ca mẫu thật – hàm trên (BlueSky, ẩn danh – chỉ nội bộ)",
}
_SUBDIR = {"real_lower": "lower", "real_upper": "upper"}
_PATHWAY = {"real_lower": "mandible", "real_upper": "maxilla"}
BUILD_REAL_HINT = "python scripts/build_real_sample_bundles.py"
BUNDLE_FORMAT = "implantvn-real-sample-bundle/1"
_FILES = ("arrays.npz", "meta.json")


class RealSampleError(DemoCaseError):
    """Lỗi fail-closed khi nạp ca mẫu thật."""


def is_real_key(key: Any) -> bool:
    return str(key).lower() in REAL_CASE_KEYS


def external_samples_dir() -> Optional[Path]:
    """Thư mục dữ liệu mẫu ngoài repo: biến môi trường, rồi config cục bộ (gitignore); None nếu không có."""
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        return Path(env).expanduser()
    try:
        cfg = _find_repo_root() / "config" / LOCAL_CONFIG_NAME
        if cfg.is_file():
            val = str(json.loads(cfg.read_text(encoding="utf-8-sig")).get("dir", "")).strip()
            if val:
                return Path(val).expanduser()
    except (OSError, ValueError, DemoCaseError):
        return None
    return None


def real_bundle_dir(key: str) -> Path:
    if _CLINIC_KEY.fullmatch(key):
        # The segmentation runner also resolves its input by key. Never put a
        # clinic volume under the shared BlueSky demo root or in the checkout.
        root = os.environ.get("IVN_CLINIC_CASE_DIR") or Path.home() / "ImplantVN" / "cases"
        return Path(root).expanduser().resolve() / key
    return default_bundle_root() / key.lower()


def real_samples_available() -> bool:
    """Có thư mục dữ liệu ngoài hoặc bundle dựng sẵn -> UI mới hiện mục ca thật."""
    root = external_samples_dir()
    if root is not None and root.is_dir():
        return True
    return any((real_bundle_dir(k) / "manifest.json").is_file() for k in REAL_CASE_KEYS)


@dataclass
class RealSampleBundle:
    """Gói ca thật: CBCT + lưới + số liệu thật đo được + danh sách bước bị khóa (kèm lý do)."""

    case_key: str
    case_id: str
    pathway: str
    data_kind: str
    disclaimer_vi: str
    volume_data: np.ndarray
    volume_affine_lps: np.ndarray
    meshes: List[MeshData]
    meta: Dict[str, Any]
    locks: Dict[int, str]
    site_fdi: Optional[int] = None
    is_real: bool = True
    masks: Dict[str, Any] = field(default_factory=dict)
    out_dir: Path = Path(".")
    seg_meta: Dict[str, Any] = field(default_factory=dict)
    fdi_suggestion: Dict[str, Any] = field(default_factory=dict)
    frames: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    cad_meshes: Dict[str, MeshData] = field(default_factory=dict)  # A11-07: lưới IOS đã đóng cho CAD (ESTIMATED)
    source_hashes: Dict[str, str] = field(default_factory=dict)

    @property
    def title_vi(self) -> str:
        return f"{self.case_id} ({self.disclaimer_vi})"


# --------------------------------------------------------------------------- tim file


def find_case_files(root: Path, key: str) -> Dict[str, Any]:
    """Tìm đúng 1 file .dcm và các lưới .ply/.stl trong ``<root>/cases/<lower|upper>``."""
    if key not in _SUBDIR:
        raise RealSampleError(f"Mã ca thật không hợp lệ: {key!r} (chỉ hỗ trợ {REAL_CASE_KEYS})")
    base = Path(root) / "cases" / _SUBDIR[key]
    if not base.is_dir():
        base = Path(root) / _SUBDIR[key]
    if not base.is_dir():
        raise RealSampleError(f"Không thấy thư mục ca mẫu thật: {base} (kiểm tra {ENV_VAR}).")
    dcms = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() == ".dcm")
    if len(dcms) != 1:
        raise RealSampleError(f"Cần đúng 1 file .dcm trong {base}, tìm thấy {len(dcms)} (không đoán).")
    meshes = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in (".ply", ".stl"))
    return {"dcm": dcms[0], "meshes": meshes}


# --------------------------------------------------------------------------- dung bundle


def mesh_frame_report(vertices_lps: np.ndarray, vol_data: np.ndarray, affine: np.ndarray) -> Dict[str, Any]:
    """Tỉ lệ đỉnh lưới nằm trong FOV CBCT khi coi lưới ở cùng hệ CBCT_LPS (chỉ để cảnh báo, KHÔNG đăng ký)."""
    ijk = np.rint((np.linalg.inv(affine) @ np.c_[vertices_lps, np.ones(len(vertices_lps))].T).T[:, :3]).astype(int)
    kji = ijk[:, ::-1]
    ok = (kji >= 0).all(axis=1) & (kji < np.array(vol_data.shape)).all(axis=1)
    return {"inside_fov_fraction": float(ok.mean())}


def _locks_for(key: str, frames: Dict[str, Dict[str, Any]], has_seg: bool = False) -> Dict[int, str]:
    # A11-14: Bước 4–9 KHÔNG còn chuỗi khóa cố định; khóa tính theo dữ liệu ở logic/real_unlock.py (ShellSession).
    # frame_note chỉ là ghi chú hiển thị ở Bước 1/4.
    locks: Dict[int, str] = {}
    if not has_seg:
        if _CLINIC_KEY.fullmatch(key):
            message = "Chưa có phân đoạn hợp lệ. Kiểm tra DentalSegmentator và chạy lại ở Bước 1."
            return {2: message, 3: message}
        locks[2] = ("Chưa có phân đoạn răng để gợi ý vị trí mất răng (FDI): chạy `python scripts/run_real_segmentation.py "
                    f"--case {key}` (DentalSegmentator). Hệ thống không tự đoán FDI.")
        locks[3] = ("Chưa có phân đoạn xương/răng/ống thần kinh: thiếu DentalSegmentator (nnU-Net + PyTorch + weights); "
                    "không tự đặt ngưỡng xám (CBCT chưa hiệu chuẩn HU).")
    return locks


def _freeze_mask_array(value: Any) -> Any:
    """Make plain segmentation mask arrays strictly read-only (zero-copy when owning) for cache safety."""
    if type(value) is not np.ndarray:
        return value
    if not value.flags.writeable:
        return value
    if value.base is None:
        value.setflags(write=False)
        return value
    ro = value.copy()
    ro.setflags(write=False)
    return ro


def attach_segmentation(bundle: "RealSampleBundle", seg: Optional[Dict[str, Any]]) -> "RealSampleBundle":
    """Gắn mask AI (draft_ai) + gợi ý FDI; mở khóa Bước 2/3 nếu có phân đoạn. Các khóa còn lại giữ nguyên."""
    if seg is None:
        return bundle
    from .real_fdi import suggest_edentulous_site

    bundle.masks = {k: _freeze_mask_array(v) for k, v in seg["masks"].items()}
    bundle.seg_meta = dict(seg["meta"])
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    teeth = bundle.masks.get(f"{jaw}_teeth")
    bundle.fdi_suggestion = (
        suggest_edentulous_site(teeth, bundle.volume_affine_lps, jaw)
        if teeth is not None
        else {"ok": False, "suggested_fdi": None, "gaps": [], "evidence_vi": "Thiếu mask răng: không gợi ý FDI."}
    )
    bundle.locks = _locks_for(bundle.case_key, bundle.frames, has_seg=True)
    return bundle


def build_real_sample_bundle(key: str, root: Optional[Path] = None) -> RealSampleBundle:
    """Đọc CBCT + lưới qua ``ivn`` (không tin dữ liệu), tính số liệu thật; mọi lỗi -> RealSampleError."""
    key = key.lower()
    base = Path(root) if root is not None else external_samples_dir()
    if base is None:
        raise RealSampleError(f"Chưa cấu hình dữ liệu mẫu thật: đặt biến môi trường {ENV_VAR} hoặc config/{LOCAL_CONFIG_NAME}.")
    files = find_case_files(base, key)
    from ivn.geom import dicom_io
    from ivn.mesh_io import load_mesh
    from ivn.mesh_qc import check_mesh

    try:
        with tempfile.TemporaryDirectory(prefix="ivn_real_dcm_") as tmp:
            os.symlink(files["dcm"], Path(tmp) / "scan.dcm")  # chỉ đưa 1 file .dcm vào bộ đọc
            vol = dicom_io.load_series(tmp)
    except Exception as exc:  # noqa: BLE001
        raise RealSampleError(f"Không đọc được CBCT {key}: {type(exc).__name__}: {exc}") from exc
    data = np.asarray(vol.data)
    if not np.all(np.isfinite(data)):
        raise RealSampleError("CBCT có giá trị không hữu hạn: từ chối.")
    if np.array_equal(data, np.rint(data)) and data.min() >= -32768 and data.max() <= 32767:
        data = data.astype(np.int16)
    prov = vol.provenance
    meshes: List[MeshData] = []
    mesh_info: List[Dict[str, Any]] = []
    frames: Dict[str, Dict[str, Any]] = {}
    for mp in files["meshes"]:
        try:
            v, f = load_mesh(mp)
            qc = check_mesh(v, f)
        except Exception as exc:  # noqa: BLE001
            mesh_info.append({"name": mp.name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        name = mp.stem
        meshes.append(MeshData(name=name, vertices_lps=np.asarray(v, float), faces=np.asarray(f, np.int64)))
        fr = mesh_frame_report(v, data, vol.affine)
        frames[name] = fr
        mesh_info.append(
            {"name": name, "n_vertices": int(len(v)), "n_faces": int(len(f)), "qc_ok": bool(qc.get("ok")),
             "bbox_lps": {"min": np.min(v, 0).round(2).tolist(), "max": np.max(v, 0).round(2).tolist()}, **fr}
        )
    lo = np.asarray(vol.index_to_lps(np.array([0, 0, 0])))[0]
    hi = np.asarray(vol.index_to_lps(np.array(data.shape[::-1]) - 1))[0]
    meta: Dict[str, Any] = {
        "dims_kji": list(data.shape),
        "spacing_mm": [float(s) for s in vol.spacing],
        "origin_lps": np.asarray(vol.affine)[:3, 3].round(3).tolist(),
        "fov_lps_min": np.minimum(lo, hi).round(2).tolist(),
        "fov_lps_max": np.maximum(lo, hi).round(2).tolist(),
        "gray_min": float(data.min()),
        "gray_max": float(data.max()),
        "gray_p1_p50_p99": [float(x) for x in np.percentile(data, [1, 50, 99])],
        "intensity_unit": str(prov.get("intensity_unit")),
        "intensity_unit_basis": str(prov.get("intensity_unit_basis")),
        "source_kind": str(prov.get("source_kind")),
        "meshes": mesh_info,
        "dcm_sha256_16": _sha256_16(files["dcm"]),
    }
    bundle = RealSampleBundle(
        case_key=key,
        case_id=f"BLUESKY-{_SUBDIR[key].upper()}-{meta['dcm_sha256_16'][:8]}",
        pathway=_PATHWAY[key],
        data_kind=REAL_DATA_KIND,
        disclaimer_vi=REAL_BANNER_VI,
        volume_data=data,
        volume_affine_lps=np.asarray(vol.affine, float),
        meshes=meshes,
        meta=meta,
        locks=_locks_for(key, frames),
        frames=frames,
    )
    # A11-07: lưới IOS hở được đóng ở lớp CAD (ESTIMATED) trước mọi phép CAD; lỗi chỉ ghi nhãn UNKNOWN, không chặn nạp ca.
    from .ios_close_step import close_bundle_meshes

    close_bundle_meshes(bundle)
    return bundle


def _sha256_16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- luu / nap (khong pickle)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def save_real_bundle(bundle: RealSampleBundle, dest_dir: Path) -> Path:
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {
        "volume_data": bundle.volume_data,
        "volume_affine_lps": bundle.volume_affine_lps,
    }
    dtype = np.float64 if bundle.data_kind == CLINIC_DATA_KIND else np.float32
    for i, m in enumerate(bundle.meshes):
        arrays[f"mesh{i}_vertices"] = np.asarray(m.vertices_lps, dtype)
        arrays[f"mesh{i}_faces"] = np.asarray(m.faces, np.int32)
    np.savez(dest / "arrays.npz", **arrays)
    meta = {
        "format": BUNDLE_FORMAT,
        "case_key": bundle.case_key,
        "case_id": bundle.case_id,
        "pathway": bundle.pathway,
        "data_kind": bundle.data_kind,
        "disclaimer_vi": bundle.disclaimer_vi,
        "mesh_names": [m.name for m in bundle.meshes],
        "locks": {str(k): v for k, v in bundle.locks.items()},
        "info": bundle.meta,
    }
    (dest / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    man = {"format": BUNDLE_FORMAT, "sha256": {n: _sha256(dest / n) for n in _FILES}}
    (dest / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    bundle.source_hashes = man["sha256"]
    return dest


def load_real_bundle(bundle_dir: Path) -> RealSampleBundle:
    root = Path(bundle_dir)
    try:
        man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        hashes = man["sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RealSampleError(f"Bundle ca thật: thiếu/hỏng manifest.json ({type(exc).__name__})") from exc
    if man.get("format") != BUNDLE_FORMAT:
        raise RealSampleError(f"Bundle ca thật: định dạng không hỗ trợ {man.get('format')!r}")
    for n in _FILES:
        f = root / n
        if n not in hashes or not f.is_file() or _sha256(f) != hashes[n]:
            raise RealSampleError(f"Bundle ca thật: thiếu hoặc sai sha256 ở {n}")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    clinic = meta.get("data_kind") == CLINIC_DATA_KIND
    if not clinic and meta.get("data_kind") != REAL_DATA_KIND:
        raise RealSampleError(f"Bundle ca thật: data_kind không phải {REAL_DATA_KIND}")
    if clinic != bool(_CLINIC_KEY.fullmatch(meta["case_key"])):
        raise RealSampleError("Mã ca không khớp loại dữ liệu.")
    with np.load(root / "arrays.npz", allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    meshes = [
        MeshData(name=n, vertices_lps=arrays[f"mesh{i}_vertices"].astype(float), faces=arrays[f"mesh{i}_faces"].astype(np.int64))
        for i, n in enumerate(meta["mesh_names"])
    ]
    bundle = RealSampleBundle(
        case_key=meta["case_key"],
        case_id=meta["case_id"],
        pathway=meta["pathway"],
        data_kind=meta["data_kind"],
        disclaimer_vi=meta["disclaimer_vi"],
        volume_data=arrays["volume_data"],
        volume_affine_lps=arrays["volume_affine_lps"],
        meshes=meshes,
        meta=meta["info"],
        locks={int(k): v for k, v in meta["locks"].items()},
        out_dir=root,
        source_hashes={n: hashes[n] for n in _FILES},
        frames={m["name"]: {"inside_fov_fraction": m["inside_fov_fraction"]} for m in meta["info"]["meshes"] if "error" not in m},
    )
    if clinic:
        from .clinic_case_import import validate_clinic_identity

        validate_clinic_identity(bundle)
        bundle.locks = _locks_for(bundle.case_key, bundle.frames)
    return bundle


def get_real_bundle(key: str) -> RealSampleBundle:
    """Bundle hợp lệ -> dựng từ thư mục ngoài (nếu có) -> lỗi tiếng Việt. Sai hash thì raise."""
    key = key.lower()
    if key not in REAL_CASE_KEYS:
        raise RealSampleError(f"Mã ca thật không hợp lệ: {key!r}")
    bdir = real_bundle_dir(key)
    if (bdir / "manifest.json").is_file():
        from .real_segmentation import load_segmentation

        bundle = load_real_bundle(bdir)
        if bundle.case_key != key:
            raise RealSampleError("Bundle không khớp ca mẫu đã chọn.")
        return attach_segmentation(bundle, load_segmentation(bdir))
    root = external_samples_dir()
    if root is None or not root.is_dir():
        raise RealSampleError(
            f"Chưa có bundle ca thật {key} và chưa cấu hình {ENV_VAR}. Dựng bundle bằng `{BUILD_REAL_HINT}` rồi nạp lại."
        )
    try:
        bundle = build_real_sample_bundle(key, root)
    except ImportError as exc:
        raise RealSampleError(
            f"Python của Slicer thiếu thư viện để đọc DICOM ({exc}). Dựng bundle bên ngoài Slicer bằng `{BUILD_REAL_HINT}` "
            "(hệ thống không tự cài gói vào Slicer)."
        ) from exc
    save_real_bundle(bundle, bdir)
    return bundle


# --------------------------------------------------------------------------- noi dung tung buoc


def step_lines(bundle: RealSampleBundle, step_idx: int) -> List[str]:
    m = bundle.meta
    head = [bundle.disclaimer_vi]
    if step_idx == 1:
        dims = m["dims_kji"]
        lines = head + [
            f"Ca: {bundle.case_id} (đường hàm: {'dưới' if bundle.pathway == 'mandible' else 'trên'})",
            f"CBCT: {dims[2]}×{dims[1]}×{dims[0]} voxel, bước {m['spacing_mm'][0]:.3f} mm, nguồn {m['source_kind']}",
            f"Giá trị xám: {m['gray_min']:.0f} … {m['gray_max']:.0f} (đơn vị: {m['intensity_unit']}; "
            "chưa chứng minh hiệu chuẩn HU — không dùng làm ngưỡng lâm sàng)",
        ]
        if bundle.data_kind == CLINIC_DATA_KIND:
            lines.append("Kiểm tra đúng hàm và chiều trái/phải của IOS trước khi đăng ký.")
            if m.get("requested_fdi") is not None:
                lines.append(f"FDI nhập ban đầu: {m['requested_fdi']} (chưa xác nhận).")
            lines.extend(m.get("warnings", []))
        for mi in m["meshes"]:
            if "error" in mi:
                lines.append(f"- Lưới {mi['name']}: KHÔNG ĐỌC ĐƯỢC ({mi['error']})")
            else:
                lines.append(
                    f"- Lưới {mi['name']}: {mi['n_vertices']} đỉnh, QC hình học {'đạt' if mi['qc_ok'] else 'KHÔNG đạt'}, "
                    f"{mi['inside_fov_fraction'] * 100:.0f}% đỉnh trong FOV CBCT (chưa đăng ký)"
                )
        return lines + ["Bác sĩ rà soát và duyệt Bước 1 (nhập hồ sơ & QC đầu vào) để tiếp tục."]
    if step_idx == 2 and bundle.fdi_suggestion:
        fs = bundle.fdi_suggestion
        lines = head + [f"Nguồn: {bundle.seg_meta.get('source', '')}", fs.get("evidence_vi", "")]
        for g in fs.get("gaps", []):
            lines.append(f"- khe {g['width_mm']} mm cách đường giữa {g['distance_from_midline_mm']} mm "
                         f"({'phải' if g['side'] == 'right' else 'trái'}) -> FDI {g['suggested_fdi']}")
        return lines + ["Bác sĩ chọn mã FDI ở ô bên dưới và bấm 'Xác nhận vị trí mất răng' trước khi duyệt Bước 2."]
    if step_idx == 3 and bundle.seg_meta:
        sm = bundle.seg_meta
        lines = head + [f"Nguồn: {sm.get('source')} (review_status={sm.get('review_status')})", str(sm.get("sinus", ""))]
        lines += [f"- {k}: {v} voxel" for k, v in sorted(sm.get("voxels", {}).items())]
        return lines + ["AI chỉ là bản nháp: bác sĩ rà soát từng cấu trúc rồi mới duyệt Bước 3."]
    reason = bundle.locks.get(step_idx) if step_idx in (2, 3) else None  # chỉ Bước 2/3 (thiếu phân đoạn); Bước 4–9 do ShellSession tính từ dữ liệu
    if reason:
        return head + [f"BƯỚC {step_idx} ĐANG KHÓA: {reason}"]
    return head


__all__ = [
    "BUILD_REAL_HINT", "ENV_VAR", "REAL_BANNER_VI", "REAL_CASE_KEYS", "REAL_COMBO_LABELS", "REAL_DATA_KIND",
    "RealSampleBundle", "RealSampleError", "attach_segmentation", "build_real_sample_bundle", "external_samples_dir", "find_case_files",
    "get_real_bundle", "is_real_key", "load_real_bundle", "real_bundle_dir", "real_samples_available",
    "save_real_bundle", "step_lines",
]

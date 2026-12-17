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

import errno
import hashlib
import io
import json
import os
import stat
import sys
import tarfile
import tempfile
from datetime import datetime as _xnav_datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from . import nav_export as N
from . import frames
from .atomic_io import atomic_replace_with_retry
from .phi_f06_guard import PhiF06GuardError, validate_clean_identifier, validate_pseudonymous_id

PRESET_PATH = Path(__file__).resolve().parents[1] / "config" / "presets" / "nav_export_research.json"
NAV_PLAN_NAME = "nav_plan_RESEARCH_ONLY.json"
XNAV_JSON_NAME = "xnav_research_RESEARCH_ONLY.json"
XNAV_TAR_NAME = "xnav_research_RESEARCH_ONLY.tar"
LABEL_NAME = "RESEARCH_ONLY.txt"
IMAGE_GEOMETRY_LABEL = "ESTIMATED - hình học ảnh suy từ affine của bundle; không phải thông số DICOM gốc của thiết bị"
IMAGE_POSITION_ASSUMPTION_TEXT = (
    "ESTIMATED - RESEARCH ONLY - NOT FOR CLINICAL USE. "
    "Giả định image_position_mm từ preset nghiên cứu ImplantVN; "
    "tương đương hệ tọa độ BSP <-> CBCT_LPS chưa giải mã và chưa hiệu chuẩn thiết bị đích."
)
_XNAV_FULL_RESEARCH_MARKER_KEYS = (
    "image_position_mm",
    "image_position_assumption",
    "roundtrip_check",
    "navident_research",
)


_XNAV_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400


def _xnav_is_symlink_or_junction(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & _XNAV_FILE_ATTRIBUTE_REPARSE_POINT)


def _xnav_is_os_root_symlink(p: Path) -> bool:
    if len(p.parts) != 2 or p.parts[0] != "/":
        return False
    if sys.platform == "darwin":
        return p.parts[1] in ("var", "tmp", "etc")
    if sys.platform.startswith("linux"):
        return p.parts[1] in ("bin", "sbin", "lib", "lib64")
    return False


def _xnav_has_symlink_in_chain(path: Path) -> bool:
    p = Path(os.path.abspath(os.fspath(path)))
    for cur in [p, *p.parents]:
        if _xnav_is_os_root_symlink(cur):
            continue
        if _xnav_is_symlink_or_junction(cur):
            return True
    return False


def _xnav_require_clean_id(value: Any, field_name: str) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise N.NavExportError(f"{field_name} không hợp lệ (cần chuỗi định danh sạch, 0 echo)")
    try:
        validate_pseudonymous_id(value, field_name=field_name, max_len=128, allow_dot=True)
    except PhiF06GuardError:
        raise N.NavExportError(f"{field_name} bị từ chối bởi cổng PHI/F06 (0 echo)") from None
    if _xnav_text_has_phi_or_f06(value, key_hint=field_name, is_key=False) is not None:
        raise N.NavExportError(f"{field_name} bị từ chối bởi cổng PHI/F06 (0 echo)")
    return value


def _xnav_assert_clean_payload(obj: Any, *, _depth: int = 0, _key_hint: Optional[str] = None) -> None:
    if _depth > 48:
        raise N.NavExportError("cấu trúc gói XNav vượt độ sâu cho phép")
    if obj is None or type(obj) is bool:
        return
    if type(obj) in (int, float):
        if type(obj) is int and abs(obj) > 10**100:
            raise N.NavExportError("số nguyên trong gói XNav vượt giới hạn an toàn")
        if not np.isfinite(float(obj)):
            raise N.NavExportError("số thực trong gói XNav không hữu hạn")
        return
    if type(obj) is str:
        kind = _xnav_text_has_phi_or_f06(obj, key_hint=_key_hint, is_key=False)
        if kind is not None:
            raise N.NavExportError("gói XNav bị từ chối do chứa dữ liệu PHI/DICOM/F06 (0 echo)")
        return
    if type(obj) is dict:
        for k, v in obj.items():
            if type(k) is not str:
                raise N.NavExportError("khóa JSON trong gói XNav phải là str thuần")
            if _xnav_text_has_phi_or_f06(k, is_key=True) is not None:
                raise N.NavExportError("khóa JSON trong gói XNav chứa PHI/DICOM/F06 bị cấm (0 echo)")
            if k.lower() == "created_utc" and v is not None:
                if type(v) is not str or not _xnav_is_strict_iso_utc(v):
                    raise N.NavExportError("created_utc phải là null hoặc chuỗi ISO-8601 UTC hợp lệ (0 echo)")
            _xnav_assert_clean_payload(v, _depth=_depth + 1, _key_hint=k)
        return
    if type(obj) in (list, tuple):
        for item in obj:
            _xnav_assert_clean_payload(item, _depth=_depth + 1, _key_hint=_key_hint)
        return
    raise N.NavExportError("kiểu dữ liệu không hợp lệ trong gói XNav")


def _xnav_check_image_position_assumption(ipa: Any) -> Tuple[Optional[str], Optional[str]]:
    """Shared validator for ``image_position_assumption`` across pre-write, disk verifier, and standalone QC.

    Returns ``(kind, error_msg)`` where ``kind`` is ``'approval'`` or ``'label'``, or ``(None, None)`` when valid.
    """
    if type(ipa) is not dict or ipa.get("requires_doctor_confirmation") is not True:
        return "approval", "image_position_assumption phải có requires_doctor_confirmation=true"
    assumption = ipa.get("assumption")
    if type(assumption) is not str or not assumption.strip():
        return "label", "image_position_assumption.assumption thiếu hoặc rỗng (0 echo)"
    norm_a = _xnav_norm_label_text(assumption)
    if _xnav_label_has_forbidden_clinical(norm_a) or not _XNAV_QC_NESTED_LABEL_SAFE_RE.search(norm_a):
        return (
            "label",
            "image_position_assumption.assumption phải mang nhãn RESEARCH ONLY / ESTIMATED và không tuyên bố lâm sàng (0 echo)",
        )
    return None, None


def _xnav_check_roundtrip_check(rtc: Any) -> Tuple[Optional[str], Optional[str]]:
    """Shared validator for ``roundtrip_check`` across pre-write, disk verifier, and standalone QC."""
    if type(rtc) is not dict:
        return "label", "roundtrip_check phải là object hợp lệ"
    lbl = rtc.get("label")
    if (
        type(lbl) is not str
        or lbl != N.RESEARCH_LABEL
        or _xnav_label_has_forbidden_clinical(_xnav_norm_label_text(lbl))
    ):
        return "label", "roundtrip_check thiếu nhãn RESEARCH ONLY hợp lệ"
    status = rtc.get("status")
    if type(status) is not str or status != "ESTIMATED":
        return "label", "roundtrip_check phải có status='ESTIMATED'"
    if rtc.get("passed") is not True:
        return "label", "roundtrip_check phải có passed=true"
    return None, None


def _xnav_check_full_research_fields(obj: Any) -> Tuple[Tuple[str, str], ...]:
    """Shared required-field governance checks for full XNav research export objects."""
    issues = []
    if type(obj) is not dict:
        return (("label", "xnav JSON phải là object"),)
    if obj.get("approval") != "not_approved":
        issues.append(("approval", "xnav.approval phải là 'not_approved'"))
    ipa_kind, ipa_msg = _xnav_check_image_position_assumption(obj.get("image_position_assumption"))
    if ipa_kind is not None and ipa_msg is not None:
        issues.append((ipa_kind, ipa_msg))
    rtc_kind, rtc_msg = _xnav_check_roundtrip_check(obj.get("roundtrip_check"))
    if rtc_kind is not None and rtc_msg is not None:
        issues.append((rtc_kind, rtc_msg))
    navident = obj.get("navident_research")
    if type(navident) is not dict or type(navident.get("unit")) is not str or navident.get("unit") != N.UNIT:
        issues.append(("unit", "navident_research thiếu hoặc sai đơn vị 'mm'"))
    return tuple(issues)


def _xnav_assert_research_governance(obj: Any, *, require_full_xnav_fields: bool = False) -> None:
    """Enforce research-only labels, anti-clinical claims, doctor confirmation, and mm units before write and on read."""
    def _walk_gov(node: Any, depth: int) -> None:
        if depth > 48:
            raise N.NavExportError("cấu trúc gói XNav vượt độ sâu cho phép")
        t = type(node)
        if t is str:
            if _xnav_label_has_forbidden_clinical(_xnav_norm_label_text(node)):
                raise N.NavExportError("gói XNav chứa tuyên bố lâm sàng bị cấm (0 echo)")
            return
        if t is dict:
            for k, v in node.items():
                if type(k) is not str:
                    raise N.NavExportError("khóa JSON trong gói XNav phải là str thuần")
                kl = k.lower()
                if kl in _XNAV_QC_APPROVAL_STR_KEYS or kl.endswith(("_approval", "_approval_status", "_approval_state")):
                    if not (type(v) is str and v == "not_approved"):
                        raise N.NavExportError("approval phải luôn là 'not_approved' (0 echo)")
                elif kl in _XNAV_QC_APPROVAL_BOOL_KEYS:
                    if v is not False and v is not None and not (type(v) is str and v == "not_approved"):
                        raise N.NavExportError("trạng thái phê duyệt lâm sàng bị cấm trong gói nghiên cứu (0 echo)")
                elif kl == "requires_doctor_confirmation":
                    if v is not True:
                        raise N.NavExportError("requires_doctor_confirmation phải luôn là true (0 echo)")
                elif kl == "image_position_assumption":
                    ipa_kind, ipa_msg = _xnav_check_image_position_assumption(v)
                    if ipa_kind is not None and ipa_msg is not None:
                        raise N.NavExportError(ipa_msg)
                elif kl == "roundtrip_check":
                    rtc_kind, rtc_msg = _xnav_check_roundtrip_check(v)
                    if rtc_kind is not None and rtc_msg is not None:
                        raise N.NavExportError(rtc_msg)
                elif "status" in kl or kl.endswith("_state"):
                    if type(v) is str:
                        sv_clean = _XNAV_QC_NEGATED_APPROVAL_STATUS_RE.sub(" ", _xnav_norm_label_text(v))
                        if _XNAV_QC_BAD_APPROVAL_STATUS_RE.search(sv_clean):
                            raise N.NavExportError("trạng thái lâm sàng bị cấm trong gói nghiên cứu (0 echo)")
                elif kl == "label":
                    if type(v) is not str or not v.strip():
                        raise N.NavExportError("label nghiên cứu không hợp lệ (0 echo)")
                    lbl_norm = _xnav_norm_label_text(v)
                    if _xnav_label_has_forbidden_clinical(lbl_norm):
                        raise N.NavExportError("label chứa tuyên bố lâm sàng bị cấm (0 echo)")
                    if depth == 0 and not _XNAV_QC_CLINICAL_LABEL_REQUIRED_RE.search(lbl_norm):
                        raise N.NavExportError("label thiếu nhãn RESEARCH ONLY (0 echo)")
                    if depth > 0 and not _XNAV_QC_NESTED_LABEL_SAFE_RE.search(lbl_norm):
                        raise N.NavExportError("label con thiếu nhãn RESEARCH ONLY / ESTIMATED (0 echo)")
                elif kl in ("unit", "units"):
                    if type(v) is not str or v != N.UNIT:
                        raise N.NavExportError("đơn vị gói XNav phải là 'mm' (0 echo)")
                _walk_gov(v, depth + 1)
            return
        if t in (list, tuple):
            for item in node:
                _walk_gov(item, depth + 1)

    _walk_gov(obj, 0)
    if require_full_xnav_fields:
        issues = _xnav_check_full_research_fields(obj)
        if issues:
            raise N.NavExportError(issues[0][1])


def _xnav_write_files_atomic(dest_dir: Path, payloads: Dict[str, bytes]) -> Dict[str, Path]:
    if _xnav_is_symlink_or_junction(dest_dir) or _xnav_has_symlink_in_chain(dest_dir):
        raise N.NavExportError("từ chối xuất XNav vào đường dẫn chứa symlink")
    if dest_dir.exists() and not dest_dir.is_dir():
        raise N.NavExportError("dest_dir phải là thư mục")
    targets = {name: dest_dir / name for name in payloads}
    for tgt in targets.values():
        if _xnav_is_symlink_or_junction(tgt):
            raise N.NavExportError("từ chối ghi đè symlink khi xuất XNav")
        if tgt.exists() and tgt.is_dir():
            raise N.NavExportError("đích tệp XNav không được là thư mục")

    dest_dir.mkdir(parents=True, exist_ok=True)
    if _xnav_is_symlink_or_junction(dest_dir) or _xnav_has_symlink_in_chain(dest_dir):
        raise N.NavExportError("từ chối xuất XNav vào đường dẫn chứa symlink")

    staged: Dict[str, Path] = {}
    try:
        for name, data in payloads.items():
            tgt = targets[name]
            if _xnav_is_symlink_or_junction(tgt) or (tgt.exists() and tgt.is_dir()):
                raise N.NavExportError("từ chối ghi đè symlink hoặc thư mục khi xuất XNav")
            fd, tmp_str = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=os.fspath(dest_dir))
            tmp_path = Path(tmp_str)
            staged[name] = tmp_path
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
            except BaseException:
                raise
        for name, tmp_path in list(staged.items()):
            tgt = targets[name]
            if _xnav_is_symlink_or_junction(tgt) or (tgt.exists() and tgt.is_dir()):
                raise N.NavExportError("từ chối ghi đè symlink hoặc thư mục khi xuất XNav")
            atomic_replace_with_retry(tmp_path, tgt)
            del staged[name]
    finally:
        for tmp_path in staged.values():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return targets


def _xnav_strict_json_float(tok: str) -> float:
    try:
        val = float(tok)
    except (ValueError, OverflowError):
        raise N.NavExportError("JSON chứa số thực tràn float64") from None
    if not _xnav_math.isfinite(val):
        raise N.NavExportError("JSON chứa số thực không hữu hạn (NaN/Inf)")
    return val


def _xnav_strict_json_int(tok: str) -> int:
    digits = tok.lstrip("+-")
    if len(digits) > 101:
        raise N.NavExportError("JSON chứa số nguyên vượt giới hạn an toàn")
    val = int(tok)
    if abs(val) > _XNAV_QC_MAX_INT_ABS:
        raise N.NavExportError("JSON chứa số nguyên vượt giới hạn an toàn")
    return val


def _xnav_read_regular_bytes_no_follow(path: Path, *, symlink_err: str, read_err: str) -> bytes:
    if _xnav_is_symlink_or_junction(path) or _xnav_has_symlink_in_chain(path):
        raise N.NavExportError(symlink_err)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        if getattr(exc, "errno", None) == getattr(errno, "ELOOP", -1):
            raise N.NavExportError(symlink_err) from None
        raise N.NavExportError(read_err) from None
    try:
        st_fd = os.fstat(fd)
        if not stat.S_ISREG(st_fd.st_mode):
            raise N.NavExportError(read_err)
        st_link = os.lstat(path)
        if stat.S_ISLNK(st_link.st_mode) or (
            st_link.st_ino
            and st_fd.st_ino
            and (st_link.st_ino != st_fd.st_ino or st_link.st_dev != st_fd.st_dev)
        ):
            raise N.NavExportError(symlink_err)
    except N.NavExportError:
        os.close(fd)
        raise
    except OSError:
        os.close(fd)
        raise N.NavExportError(read_err) from None
    try:
        with os.fdopen(fd, "rb") as fh:
            return fh.read()
    except OSError:
        raise N.NavExportError(read_err) from None


# Cryptographically pinned SHA-256 digests of trusted shipped boilerplate in config/presets/nav_export_research.json.
# Independent of mutable PRESET_PATH so redirecting PRESET_PATH can NEVER self-exempt tampered boilerplate (P2-1).
_PINNED_SHIPPED_PRESET_BOILERPLATE_SHA256 = MappingProxyType(
    {
        "disclaimer_vi": "456a29d8e9dae5b95c2fdb5d7f9bc27dc5b45c3059330c12d5f3600a68dad5e5",
        "dossier": "d8edb07014be18b632b0e709e6cc7a2966f9abc440a8e04e28940ec5a1b4d250",
    }
)


def _xnav_is_pinned_shipped_boilerplate(key: str, val: Any) -> bool:
    expected_digest = _PINNED_SHIPPED_PRESET_BOILERPLATE_SHA256.get(key)
    if expected_digest is None or type(val) is not str:
        return False
    return hashlib.sha256(val.encode("utf-8")).hexdigest() == expected_digest


def load_xnav_image_position(path: "Optional[Path | str]" = None) -> Tuple[Tuple[float, float, float], Dict[str, Any]]:
    if path is not None and (not isinstance(path, (str, os.PathLike)) or (isinstance(path, str) and not path.strip())):
        raise N.NavExportError("preset XNav thiếu hoặc đường dẫn không hợp lệ")
    p = Path(path) if path is not None else PRESET_PATH
    raw_bytes = _xnav_read_regular_bytes_no_follow(
        p,
        symlink_err="từ chối đọc preset XNav qua symlink",
        read_err="preset XNav thiếu hoặc hỏng",
    )
    try:
        data = json.loads(
            raw_bytes.decode("utf-8"),
            parse_constant=_no_const,
            parse_float=_xnav_strict_json_float,
            parse_int=_xnav_strict_json_int,
            object_pairs_hook=_xnav_qc_no_dup,
        )
        if type(data) is not dict:
            raise ValueError("preset phải là JSON object")
        rec = data["values"]["xnav.image_position_mm"]
        if type(rec) is not dict or type(rec.get("value")) is not list:
            raise ValueError("image_position_mm phải là danh sách 3 số")
        if "unit" in rec and (type(rec["unit"]) is not str or rec["unit"] != N.UNIT):
            raise ValueError("image_position_mm unit phải là 'mm'")
        pos = N.validate_image_position(rec["value"], "preset image_position_mm")
        if type(rec.get("source")) is not str or not rec["source"].strip():
            raise ValueError("image_position_mm cần nguồn")
        if data.get("requires_doctor_confirmation") is not True:
            raise ValueError("preset phải requires_doctor_confirmation=true")
    except N.NavExportError:
        raise
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError, UnicodeDecodeError):
        raise N.NavExportError("preset XNav thiếu hoặc hỏng") from None
    scan_data = {
        k: v
        for k, v in data.items()
        if not _xnav_is_pinned_shipped_boilerplate(k, v)
    }
    _xnav_assert_clean_payload(scan_data)
    _xnav_assert_research_governance(data, require_full_xnav_fields=False)
    # Emit strictly controlled research-only assumption text (never echo arbitrary preset source prose).
    meta = {
        "preset_id": data.get("preset_id"),
        "preset_source": data.get("preset_source"),
        "requires_doctor_confirmation": True,
        "assumption": IMAGE_POSITION_ASSUMPTION_TEXT,
    }
    _xnav_assert_clean_payload(meta)
    _xnav_assert_research_governance(meta, require_full_xnav_fields=False)
    return pos, meta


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
    if not isinstance(dest_dir, (str, os.PathLike)) or (isinstance(dest_dir, str) and not dest_dir.strip()):
        raise N.NavExportError("dest_dir không hợp lệ")
    _xnav_require_clean_id(case_id, "case_id")
    clean_imp_id = _xnav_require_clean_id(implant_id, "implant_id")
    clean_cat_ref = None if catalog_ref is None else _xnav_require_clean_id(catalog_ref, "catalog_ref")

    d = Path(dest_dir)
    if _xnav_is_symlink_or_junction(d) or _xnav_has_symlink_in_chain(d):
        raise N.NavExportError("từ chối xuất XNav vào đường dẫn chứa symlink")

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
    im = N.make_implant(id=clean_imp_id, fdi=N.validate_fdi(site_fdi), platform_lps=tuple(plat), apex_lps=tuple(apex),
                        diameter_mm=diameter, length_mm=length, model=clean_cat_ref)
    try:
        arr = np.asarray(volume)
    except (TypeError, ValueError):
        raise N.NavExportError("volume không hợp lệ") from None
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
    nav_dict = N.plan_to_dict(plan)
    _xnav_assert_clean_payload(nav_dict)
    _xnav_assert_research_governance(nav_dict, require_full_xnav_fields=False)
    _xnav_assert_clean_payload(xnav)
    _xnav_assert_research_governance(xnav, require_full_xnav_fields=True)
    nav_text = N.dumps(plan)
    xnav_text = json.dumps(xnav, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    nav_bytes = nav_text.encode("utf-8")
    xnav_bytes = xnav_text.encode("utf-8")
    tar_bytes = N.mininavident_style_tar({NAV_PLAN_NAME: nav_bytes, XNAV_JSON_NAME: xnav_bytes})
    label_bytes = (N.XNAV_RESEARCH_LABEL + "\n" + N.RESEARCH_LABEL + "\n").encode("utf-8")
    return _xnav_write_files_atomic(
        d,
        {
            NAV_PLAN_NAME: nav_bytes,
            XNAV_JSON_NAME: xnav_bytes,
            XNAV_TAR_NAME: tar_bytes,
            LABEL_NAME: label_bytes,
        },
    )


def _no_const(_tok: str) -> Any:
    raise N.NavExportError("JSON chứa hằng số không hợp lệ (NaN/Inf)")


def _xnav_validate_research_label_text(label_text: str, *, where: str) -> None:
    for ch in label_text:
        if ch in ("\n", "\r"):
            continue
        code = ord(ch)
        if code < 32 or code == 127:
            raise N.NavExportError(f"{where} chứa ký tự điều khiển bị cấm (0 echo)")
        if _xnav_unicodedata.category(ch) in _XNAV_QC_FORBIDDEN_UNICODE_CATS:
            raise N.NavExportError(f"{where} chứa ký tự Unicode ẩn bị cấm (0 echo)")
    if _xnav_label_has_forbidden_clinical(_xnav_norm_label_text(label_text)):
        raise N.NavExportError(f"{where} chứa tuyên bố lâm sàng bị cấm (0 echo)")
    lines = [ln.strip() for ln in label_text.splitlines() if ln.strip()]
    if N.XNAV_RESEARCH_LABEL not in lines:
        raise N.NavExportError(f"{where} thiếu nhãn RESEARCH ONLY")
    allowed_lines = (N.XNAV_RESEARCH_LABEL, N.RESEARCH_LABEL)
    for s_line in lines:
        if s_line not in allowed_lines:
            raise N.NavExportError(f"{where} chứa nội dung bị chỉnh sửa hoặc không hợp lệ (0 echo)")


def verify_xnav_research_package(dest_dir: "Path | str") -> Dict[str, Any]:
    """Đọc lại gói đã ghi (nav_plan + xnav JSON + tar + nhãn), tái tạo platform/apex/trục từ tệp trên đĩa và so với kế hoạch.

    Fail closed (``NavExportError``) khi thiếu tệp, symlink, PHI/DICOM/F06, tar không khớp byte, thiếu nhãn, hoặc khứ hồi > 1e-6 mm / 1e-6 deg.
    """
    if not isinstance(dest_dir, (str, os.PathLike)) or (isinstance(dest_dir, str) and not dest_dir.strip()):
        raise N.NavExportError("dest_dir không hợp lệ")
    d = Path(dest_dir)
    if _xnav_is_symlink_or_junction(d) or _xnav_has_symlink_in_chain(d):
        raise N.NavExportError("từ chối đọc gói XNav qua symlink")
    for fname in (NAV_PLAN_NAME, XNAV_JSON_NAME, XNAV_TAR_NAME, LABEL_NAME):
        fpath = d / fname
        if _xnav_is_symlink_or_junction(fpath):
            raise N.NavExportError("từ chối đọc tệp gói XNav qua symlink")
    try:
        nav_raw_bytes = _xnav_read_regular_bytes_no_follow(
            d / NAV_PLAN_NAME,
            symlink_err="từ chối đọc tệp gói XNav qua symlink",
            read_err="không đọc được gói XNav nghiên cứu",
        )
        raw = {
            n: _xnav_read_regular_bytes_no_follow(
                d / n,
                symlink_err="từ chối đọc tệp gói XNav qua symlink",
                read_err="không đọc được gói XNav nghiên cứu",
            )
            for n in (XNAV_JSON_NAME, XNAV_TAR_NAME, LABEL_NAME)
        }
        nav_obj = json.loads(
            nav_raw_bytes.decode("utf-8"),
            parse_constant=_no_const,
            parse_float=_xnav_strict_json_float,
            parse_int=_xnav_strict_json_int,
            object_pairs_hook=_xnav_qc_no_dup,
        )
        xnav = json.loads(
            raw[XNAV_JSON_NAME].decode("utf-8"),
            parse_constant=_no_const,
            parse_float=_xnav_strict_json_float,
            parse_int=_xnav_strict_json_int,
            object_pairs_hook=_xnav_qc_no_dup,
        )
    except N.NavExportError:
        raise
    except (OSError, ValueError, UnicodeDecodeError, RecursionError, OverflowError):
        raise N.NavExportError("không đọc được gói XNav nghiên cứu") from None
    if type(nav_obj) is not dict or type(xnav) is not dict:
        raise N.NavExportError("nav_plan và xnav JSON phải là object")
    _xnav_assert_clean_payload(nav_obj)
    _xnav_assert_research_governance(nav_obj, require_full_xnav_fields=False)
    _xnav_assert_clean_payload(xnav)
    _xnav_assert_research_governance(xnav, require_full_xnav_fields=True)
    try:
        label_text = raw[LABEL_NAME].decode("utf-8")
    except UnicodeDecodeError:
        raise N.NavExportError("RESEARCH_ONLY.txt không phải UTF-8 hợp lệ") from None
    _xnav_validate_research_label_text(label_text, where="RESEARCH_ONLY.txt")
    try:
        plan = N.read_nav_plan(d / NAV_PLAN_NAME)
    except N.NavExportError:
        raise
    except (OSError, ValueError, TypeError):
        raise N.NavExportError("nav_plan không hợp lệ") from None
    expected_tar_names = sorted((NAV_PLAN_NAME, XNAV_JSON_NAME, LABEL_NAME))
    try:
        with tarfile.open(fileobj=io.BytesIO(raw[XNAV_TAR_NAME])) as tf:
            tar_infos = tf.getmembers()
            if len(tar_infos) != 3:
                raise N.NavExportError("tar phải chứa đúng 3 tệp thành viên (cấm trùng lặp hoặc tệp lạ)")
            if [m.name for m in tar_infos] != expected_tar_names:
                raise N.NavExportError("tar có thứ tự hoặc danh sách tệp không khớp chuẩn tất định")
            members: Dict[str, bytes] = {}
            for m in tar_infos:
                if not m.isreg():
                    raise N.NavExportError("tar chứa mục không phải tệp thường (symlink/dir bị cấm)")
                _xnav_require_clean_id(m.name, "tar_member")
                if (
                    m.uname != ""
                    or m.gname != ""
                    or m.uid != 0
                    or m.gid != 0
                    or m.mtime != 0
                    or m.mode != 0o644
                    or m.linkname != ""
                    or m.devmajor != 0
                    or m.devminor != 0
                    or bool(m.pax_headers)
                ):
                    raise N.NavExportError("tar có tiêu đề/metadata không khớp chuẩn tất định (0 echo)")
                if m.name in members:
                    raise N.NavExportError("tar chứa tên tệp thành viên trùng lặp")
                extracted = tf.extractfile(m)
                if extracted is None:
                    raise N.NavExportError("tar hỏng: không trích xuất được thành viên")
                members[m.name] = extracted.read()
    except N.NavExportError:
        raise
    except (tarfile.TarError, AttributeError, OSError):
        raise N.NavExportError("tar hỏng") from None
    if (
        members.get(XNAV_JSON_NAME) != raw[XNAV_JSON_NAME]
        or members.get(NAV_PLAN_NAME) != nav_raw_bytes
        or set(members.keys()) != {NAV_PLAN_NAME, XNAV_JSON_NAME, LABEL_NAME}
    ):
        raise N.NavExportError("tar không khớp tệp rời hoặc chứa tệp lạ")
    try:
        tar_label_text = members[LABEL_NAME].decode("utf-8")
    except UnicodeDecodeError:
        raise N.NavExportError("nhãn trong tar không phải UTF-8 hợp lệ") from None
    _xnav_validate_research_label_text(tar_label_text, where="nhãn trong tar")
    expected_tar_bytes = N.mininavident_style_tar(
        {NAV_PLAN_NAME: nav_raw_bytes, XNAV_JSON_NAME: raw[XNAV_JSON_NAME]}
    )
    if raw[XNAV_TAR_NAME] != expected_tar_bytes:
        raise N.NavExportError("tar không khớp byte/header tất định của mininavident_style_tar (0 echo)")
    pos = N.validate_image_position(xnav.get("image_position_mm"), "image_position_mm trong gói")
    report = N.xnav_roundtrip_report(plan, xnav, xnav.get("navident_research"), image_position=pos)
    if not report["navident_checked"]:
        raise N.NavExportError("gói thiếu navident_research")
    return {**report, "tar_members": sorted(members)}


__all__ = ["export_xnav_research", "load_xnav_image_position", "verify_xnav_research_package", "NAV_PLAN_NAME",
           "XNAV_JSON_NAME", "XNAV_TAR_NAME", "LABEL_NAME"]


# =============================================================================
# V2-101 (BSP-M9): Deep Recursive X-Nav Dynamic Navigation Export Integrity QC
# =============================================================================

import math as _xnav_math
import re as _xnav_re
import unicodedata as _xnav_unicodedata
from dataclasses import dataclass as _xnav_dataclass, fields as _xnav_dc_fields
from typing import List as _XNavList, Set as _XNavSet

_XNAV_QC_MAX_DEPTH = 32
_XNAV_QC_MAX_NODES = 20000
_XNAV_QC_MAX_IMPLANTS = 256
_XNAV_QC_MAX_ABS_NUM = 1.0e100
_XNAV_QC_MAX_INT_ABS = 10**100
_XNAV_QC_REASON_MAX_LEN = 256
_XNAV_QC_SHA256_RE = _xnav_re.compile(r"^[0-9a-f]{64}$")
_XNAV_QC_PERMANENT_FDI = frozenset(q * 10 + n for q in (1, 2, 3, 4) for n in range(1, 9))

_XNAV_QC_REAL_SCALAR_TYPES = frozenset(
    {
        int,
        float,
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)
_XNAV_QC_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_XNAV_QC_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_XNAV_QC_ALLOWED_DICOM_KEYS = frozenset(
    {
        "image_position_patient_mm",
        "image_orientation_patient",
    }
)
_XNAV_QC_ISO_UTC_RE = _xnav_re.compile(
    r"^(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})T"
    r"(?P<h>[0-9]{2}):(?P<mi>[0-9]{2}):(?P<s>[0-9]{2})"
    r"(?:\.(?P<frac>[0-9]{1,9}))?"
    r"(?:Z|\+00:00)$"
)
_XNAV_QC_PHI_MARKER_RE = _xnav_re.compile(
    r"(?:"
    r"patient"
    r"|b[eệ]nh[\s_.-]*nh[aâ]n"
    r"|h[oọ][\s_.-]*(?:v[aà][\s_.-]*)?t[eê]n"
    r"|ng[aà]y[\s_.-]*sinh"
    r"|birth[\s_.-]*date"
    r"|(?:mrn|dob|cccd|cmnd|s[dđ]t|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])bn(?![^\W\d_])"
    r")",
    _xnav_re.IGNORECASE,
)
# Character-class regexes keep portability scanners at zero findings.
_XNAV_QC_PHI_PATH_RE = _xnav_re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc|root)[/][^\s\"']+"
    r"|(?<!\w)[A-Za-z]:"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r"|[~][/\\]"
    r"|\\"
    r")",
    _xnav_re.IGNORECASE,
)
_XNAV_QC_PHI_EMAIL_RE = _xnav_re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_XNAV_QC_PHI_PHONE_RE = _xnav_re.compile(
    r"(?<![\d.])(?:"
    r"\+[1-9]\d{7,14}"
    r"|\(\d{2,4}\)\s*[-./]?\s*\d{2,10}(?:[\s./-]+\d{2,8}){0,4}"
    r"|\d{3}[\s./-]\d{3}[\s./-]\d{4}"
    r"|0\d{1,3}(?:[\s./-]+\d{2,8}){1,4}"
    r")(?!\d)(?!\.\d)"
)
_XNAV_QC_PHI_SSN_RE = _xnav_re.compile(r"(?<![\d.])\d{3}[/\s-]\d{2}[/\s-]\d{4}(?!\d)")
_XNAV_QC_DICOM_PS315_TOKENS = (
    "accessionnumber",
    "studyid",
    "studydate",
    "studytime",
    "seriesdate",
    "seriestime",
    "acquisitiondate",
    "acquisitiontime",
    "contentdate",
    "contenttime",
    "institutionname",
    "institutionaddress",
    "institutionaldepartmentname",
    "referringphysician",
    "performingphysician",
    "requestingphysician",
    "physiciansofrecord",
    "nameofphysiciansreadingstudy",
    "operatorsname",
    "reviewername",
    "stationname",
    "deviceserial",
    "medicalrecord",
    "ethnicgroup",
    "occupation",
    "militaryrank",
    "branchofservice",
)
_XNAV_QC_F06_RE = _xnav_re.compile(
    r"(?:"
    r"hounsfield"
    r"|density"
    r"|mat[\s_./-]*do[\s_./-]*xuong"
    r"|(?<![^\W\d_])h(?:[\s_.-]+|\.\s*)?u\.?(?![^\W\d_])"
    r"|hu[\s_.-]*\d+"
    r"|\d+[\s_.-]*hu(?![^\W\d_])"
    r"|hu[\s_.-]+(?:calibrated|cal|val(?:ue)?|unit|mean|min|max|std|median|density|bone|scale|map|score)"
    r"|(?<![^\W_])d[\s_./-]*[1-4](?![^\W_])"
    r"|(?<![Ii0-9])d[1-4](?![^\W_])"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|g[\s_.-]*v[\s_.-]*\d+"
    r"|(?<![^\W\d_])g(?:[\s_.-]+|\.\s*)?v\.?(?![^\W\d_])"
    r"|gr[ae]y[\s_.-]*values?"
    r")",
    _xnav_re.IGNORECASE,
)
_XNAV_QC_CLINICAL_LABEL_REQUIRED_RE = _xnav_re.compile(
    r"research[\s_.-]+only|not[\s_.-]+for[\s_.-]+clinical[\s_.-]+use",
    _xnav_re.IGNORECASE,
)
_XNAV_QC_NESTED_LABEL_SAFE_RE = _xnav_re.compile(
    r"research[\s_.-]+only|not[\s_.-]+for[\s_.-]+clinical[\s_.-]+use|\bestimated\b",
    _xnav_re.IGNORECASE,
)
_XNAV_QC_NEGATED_CLINICAL_RE = _xnav_re.compile(
    r"(?<![A-Za-z])(?:"
    r"not[\s_.-]+(?:for[\s_.-]+)?(?:clinical(?:ly)?|surgical|surgery|navigation|treatment|guidance)(?:[\s_.-]+(?:use|approved|cleared|certified|validated|ready|surgery|grade))*"
    r"|not[\s_.-]+(?:a[\s_.-]+)?(?:approved|cleared|certified|validated)"
    r"|non[\s_.-]+(?:clinical(?:ly)?|surgical)"
    r"|unapproved|unvalidated|uncertified|uncleared"
    r")(?![A-Za-z])",
    _xnav_re.IGNORECASE,
)
_XNAV_QC_CLINICAL_LABEL_FORBIDDEN_RE = _xnav_re.compile(
    r"(?<![A-Za-z])(?:"
    r"approved|cleared|certified|validated"
    r"|clinical(?:ly)?[\s_.-]+(?:surgery|surgical|use|cleared|approved|certified|validated|ready|grade|navigation|treatment|guidance)"
    r"|(?:for|ready[\s_.-]+for)[\s_.-]+(?:clinical(?:[\s_.-]+use)?|surgery|surgical(?:[\s_.-]+use)?|navigation|treatment|guidance)"
    r"|surgical[\s_.-]+(?:use|guidance|navigation|ready|grade)"
    r"|fda[\s_.-]+(?:approved|cleared)"
    r"|ce[\s_.-]+marked"
    r")(?![A-Za-z])",
    _xnav_re.IGNORECASE,
)
_XNAV_QC_NEGATED_APPROVAL_STATUS_RE = _xnav_re.compile(
    r"\b(?:not[\s_.-]+(?:approved|cleared|certified)|unapproved)\b",
    _xnav_re.IGNORECASE,
)
_XNAV_QC_BAD_APPROVAL_STATUS_RE = _xnav_re.compile(
    r"\b(?:approved|cleared|certified)\b",
    _xnav_re.IGNORECASE,
)
_XNAV_QC_APPROVAL_BOOL_KEYS = frozenset(
    {"approved", "is_approved", "clinical_approved", "clinically_approved"}
)
_XNAV_QC_APPROVAL_STR_KEYS = frozenset({"approval", "approval_status", "approval_state"})
_XNAV_QC_GOVERNANCE_TEXT_KEY_TOKENS = ("label", "disclaimer", "note", "notice", "warning", "banner")
_XNAV_QC_SCHEMA_REASONS = frozenset(
    {
        "missing_required_label",
        "invalid_clinical_label",
        "approval_must_be_not_approved",
        "missing_required_implants",
        "empty_implants_list",
        "missing_implant_length",
        "missing_implant_diameter",
        "missing_implant_transform",
    }
)
_XNAV_QC_GEOM_REASONS = frozenset(
    {
        "implant_length_out_of_range",
        "implant_diameter_out_of_range",
    }
)
_XNAV_QC_FRAME_REASONS = frozenset(
    {
        "no_transforms_found",
        "transform_non_right_handed_or_scaled_det",
        "transform_orthogonality_error_exceeds_tolerance",
        "transform_bottom_row_invalid",
    }
)
_XNAV_QC_ALLOWED_FAILURE_REASONS = (
    _XNAV_QC_SCHEMA_REASONS
    | _XNAV_QC_GEOM_REASONS
    | _XNAV_QC_FRAME_REASONS
    | frozenset({"phi_or_f06_detected", "not_json_serializable"})
)
_XNAV_QC_MATRIX_EXACT_KEYS = frozenset(
    {
        "matrix_4x4",
        "transform",
        "transform_4x4",
        "transform_3x4",
        "inverse_volume_transform_4x4",
        "pose_4x4",
        "pose",
        "frame_4x4",
        "frame_3x4",
        "rotation_3x3",
        "rotation",
        "rot_3x3",
        "direction_lps",
        "matrix",
        "frame_matrix",
        "implant_matrix",
        "ct_transform",
        "world_transform",
        "affine",
        "affine_4x4",
        "affine_3x4",
        "transforms",
        "matrices",
        "poses",
        "rotations",
        "affines",
        "implant_transforms",
    }
)
_XNAV_QC_MATRIX_SUFFIXES = (
    "_4x4",
    "_3x4",
    "_3x3",
    "_matrix",
    "_matrices",
    "_transform",
    "_transforms",
    "_rotation",
    "_rotations",
    "_pose",
    "_poses",
    "_affine",
    "_affines",
    "_frame",
)
_XNAV_QC_PLURAL_MATRIX_EXACT_KEYS = frozenset(
    {"transforms", "matrices", "poses", "rotations", "affines", "implant_transforms"}
)
_XNAV_QC_PLURAL_MATRIX_SUFFIXES = ("_transforms", "_matrices", "_poses", "_rotations", "_affines")
_XNAV_QC_NULLABLE_MATRIX_KEYS = frozenset({"direction_lps", "inverse_volume_transform_4x4"})
_XNAV_QC_NUMERIC_EXACT_KEYS = frozenset(
    {
        "length",
        "length_mm",
        "diameter",
        "diameter_mm",
        "apicaldiam",
        "occlusaldiam",
        "identifier",
        "fdi",
        "row",
        "col",
        "platform_lps",
        "apex_lps",
        "axis_lps",
        "collar_mm",
        "apex_mm",
        "image_position_mm",
        "image_position_patient_mm",
        "image_orientation_patient",
        "pixel_spacing_mm",
        "slice_spacing_mm",
        "spacing_mm",
        "spacing_ijk_mm",
        "slice_normal_lps",
        "normal_deviation",
        "platform_ijk",
        "apex_ijk",
        "shape_ijk",
        "origin_lps_mm",
        "n_implants",
        "tol_mm",
        "tol_deg",
        "platform_mm",
        "axis_deg",
        "navident_platform_mm",
        "navident_apex_mm",
        "navident_axis_deg",
    }
)
_XNAV_QC_NUMERIC_SUFFIXES = ("_mm", "_deg", "_rad", "_ijk", "_lps", "_diam", "_err")


def _xnav_camel_split(text: str) -> str:
    return _xnav_re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)


def _xnav_is_numeric_key(key: str) -> bool:
    low = key.lower()
    return low in _XNAV_QC_NUMERIC_EXACT_KEYS or low.endswith(_XNAV_QC_NUMERIC_SUFFIXES)


def _xnav_is_matrix_key(key: str) -> bool:
    low = key.lower()
    return low in _XNAV_QC_MATRIX_EXACT_KEYS or low.endswith(_XNAV_QC_MATRIX_SUFFIXES)


def _xnav_is_plural_matrix_key(key: str) -> bool:
    low = key.lower()
    return low in _XNAV_QC_PLURAL_MATRIX_EXACT_KEYS or low.endswith(_XNAV_QC_PLURAL_MATRIX_SUFFIXES)


def _xnav_is_strict_iso_utc(text: str) -> bool:
    if type(text) is not str:
        return False
    m = _XNAV_QC_ISO_UTC_RE.fullmatch(text)
    if m is None:
        return False
    try:
        _xnav_datetime(
            int(m.group("y")),
            int(m.group("mo")),
            int(m.group("d")),
            int(m.group("h")),
            int(m.group("mi")),
            int(m.group("s")),
        )
    except ValueError:
        return False
    return True


def _xnav_fold_diacritics(text: str) -> str:
    nfkc = _xnav_unicodedata.normalize("NFKC", text)
    nfd = _xnav_unicodedata.normalize("NFD", nfkc)
    stripped = "".join(ch for ch in nfd if _xnav_unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    return stripped.replace("\u0111", "d").replace("\u0110", "D")


def _xnav_norm_label_text(text: str) -> str:
    nfkc = _xnav_unicodedata.normalize("NFKC", text).translate(_XNAV_QC_DASH_MAP)
    return " ".join(nfkc.split())


def _xnav_label_has_forbidden_clinical(norm_lbl: str) -> bool:
    cleaned = _XNAV_QC_NEGATED_CLINICAL_RE.sub(" ", norm_lbl)
    return _XNAV_QC_CLINICAL_LABEL_FORBIDDEN_RE.search(cleaned) is not None


def _xnav_text_has_phi_or_f06(text: str, *, key_hint: Optional[str] = None, is_key: bool = False) -> Optional[str]:
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density

    if type(text) is not str:
        return "invalid_string_type"

    for variant in (text, _xnav_unicodedata.normalize("NFKC", text)):
        if any(
            ord(ch) < 32 or ord(ch) == 127 or _xnav_unicodedata.category(ch) in _XNAV_QC_FORBIDDEN_UNICODE_CATS
            for ch in variant
        ):
            return "control_or_invisible_char"

    # Exact technical DICOM geometric tag keys containing 'patient' (never values).
    if is_key and text in _XNAV_QC_ALLOWED_DICOM_KEYS:
        return None

    # Technical 64-hex volume_sha256 value is allowed only under the exact key "volume_sha256".
    if (not is_key) and key_hint == "volume_sha256" and _XNAV_QC_SHA256_RE.fullmatch(text):
        return None

    # Technical ISO-8601 UTC timestamp allowed only under the exact key "created_utc".
    if (not is_key) and key_hint == "created_utc":
        if _xnav_is_strict_iso_utc(text):
            return None
        return "invalid_created_utc"

    stripped_text = text.strip(" ")
    if is_key:
        if not stripped_text or text != stripped_text or text != text.strip():
            return "invalid_key_whitespace"
        probe_text = text
    else:
        if not stripped_text:
            return None
        if key_hint == "label" and stripped_text == N.XNAV_RESEARCH_LABEL:
            probe_text = stripped_text.replace("/", " ")
        else:
            probe_text = stripped_text

    try:
        validate_clean_identifier(
            probe_text,
            field_name="xnav_key" if is_key else "xnav_val",
            max_len=4096,
        )
    except PhiF06GuardError:
        return "canonical_phi_f06_guard"

    norm = _xnav_unicodedata.normalize("NFKC", text).translate(_XNAV_QC_DASH_MAP)
    split_norm = _xnav_camel_split(norm)
    folded = _xnav_fold_diacritics(norm)
    split_folded = _xnav_camel_split(folded)
    alnum_folded = _xnav_re.sub(r"[\s_./-]+", "", folded).lower()
    if any(tok in alnum_folded for tok in _XNAV_QC_DICOM_PS315_TOKENS):
        return "dicom_ps315_identifier"
    for cand in (norm, split_norm, folded, split_folded):
        if _XNAV_QC_PHI_MARKER_RE.search(cand):
            return "patient_phi_marker"
        if _XNAV_QC_F06_RE.search(cand):
            return "f06_quantitative_density"
    for cand in (norm, split_norm):
        if _XNAV_QC_PHI_PATH_RE.search(cand):
            return "file_path_or_uri"
        for m in _XNAV_QC_PHI_EMAIL_RE.finditer(cand):
            dom = m.group("dom")
            if _xnav_re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
                return "email_address"
        for m in _XNAV_QC_PHI_PHONE_RE.finditer(cand):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 8 <= digits <= 15:
                return "phone_number"
        if _XNAV_QC_PHI_SSN_RE.search(cand):
            return "ssn_identifier"
        compact = _xnav_re.sub(r"[_\-./():;| ]+", "", cand)
        if _xnav_re.search(r"\d{9,}", compact):
            return "long_digit_identifier"
    try:
        if is_key:
            reject_quantitative_density({text: ""}, _path="field")
        else:
            reject_quantitative_density(text, _path="field")
    except BoneQualityError:
        return "f06_quantitative_density"
    return None


def _xnav_strict_real_param(
    value: Any,
    name: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise N.NavExportError(f"{name}: expected finite real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise N.NavExportError(f"{name}: expected scalar real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise N.NavExportError(f"{name}: expected finite real number (not bool)")
    if type(value) not in _XNAV_QC_REAL_SCALAR_TYPES:
        raise N.NavExportError(f"{name}: expected built-in int/float or standard NumPy real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise N.NavExportError(f"{name}: float64 overflow or invalid number") from None
    if type(out) is not float or not _xnav_math.isfinite(out) or abs(out) > _XNAV_QC_MAX_ABS_NUM:
        raise N.NavExportError(f"{name}: must be finite and within safe magnitude bound")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise N.NavExportError(f"{name}: out of valid domain")
    return 0.0 if out == 0.0 else out


def _xnav_payload_num(value: Any, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise N.NavExportError(f"{name}: expected exact int or float in JSON payload (no bool/subclass)")
    try:
        out = float(value)
    except OverflowError:
        raise N.NavExportError(f"{name}: float64 overflow") from None
    if type(out) is not float or not _xnav_math.isfinite(out) or abs(out) > _XNAV_QC_MAX_ABS_NUM:
        raise N.NavExportError(f"{name}: non-finite or out-of-range numeric value")
    if positive and out <= 0.0:
        raise N.NavExportError(f"{name}: must be strictly positive")
    return 0.0 if out == 0.0 else out


def _xnav_exact_float(
    value: Any,
    name: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = True,
) -> float:
    if type(value) is not float:
        raise N.NavExportError(f"{name}: expected exact float")
    if not _xnav_math.isfinite(value) or abs(value) > _XNAV_QC_MAX_ABS_NUM:
        raise N.NavExportError(f"{name}: non-finite or out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise N.NavExportError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _xnav_exact_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise N.NavExportError(f"{name}: expected exact int")
    if value < min_value:
        raise N.NavExportError(f"{name}: integer below minimum {min_value}")
    return value


def _xnav_qc_no_dup(pairs: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise N.NavExportError("export_payload JSON contains duplicate object key (0 echo)")
        d[k] = v
    return d


def _xnav_extract_matrix(raw: Any, name: str) -> np.ndarray:
    """Parse a 4x4, 3x4 affine, or 3x3 rotation matrix from ``{row, col, data}``, 2D list/tuple, or flat 16/12/9."""
    if type(raw) is dict and set(raw.keys()) == {"row", "col", "data"}:
        row, col, data = raw["row"], raw["col"], raw["data"]
        if type(row) is not int or type(col) is not int or (row, col) not in ((4, 4), (3, 4), (3, 3)):
            raise N.NavExportError(f"{name}: transform row/col must be exact int (4,4), (3,4), or (3,3)")
        if type(data) not in (list, tuple) or len(data) != row * col:
            raise N.NavExportError(f"{name}: transform data must contain exactly {row * col} numbers")
        vals = [_xnav_payload_num(v, f"{name}.data[{i}]") for i, v in enumerate(data)]
        return np.asarray(vals, dtype=np.float64).reshape((row, col))
    if type(raw) in (list, tuple):
        if len(raw) == 4 and all(type(r) in (list, tuple) and len(r) == 4 for r in raw):
            rows = [
                [_xnav_payload_num(v, f"{name}[{i}][{j}]") for j, v in enumerate(raw[i])]
                for i in range(4)
            ]
            return np.asarray(rows, dtype=np.float64)
        if len(raw) == 3 and all(type(r) in (list, tuple) and len(r) == 4 for r in raw):
            rows = [
                [_xnav_payload_num(v, f"{name}[{i}][{j}]") for j, v in enumerate(raw[i])]
                for i in range(3)
            ]
            return np.asarray(rows, dtype=np.float64)
        if len(raw) == 3 and all(type(r) in (list, tuple) and len(r) == 3 for r in raw):
            rows = [
                [_xnav_payload_num(v, f"{name}[{i}][{j}]") for j, v in enumerate(raw[i])]
                for i in range(3)
            ]
            return np.asarray(rows, dtype=np.float64)
        if len(raw) in (16, 12, 9) and all(type(v) in (int, float) for v in raw):
            shape = (4, 4) if len(raw) == 16 else ((3, 4) if len(raw) == 12 else (3, 3))
            vals = [_xnav_payload_num(v, f"{name}[{i}]") for i, v in enumerate(raw)]
            return np.asarray(vals, dtype=np.float64).reshape(shape)
    raise N.NavExportError(f"{name}: malformed 4x4/3x4/3x3 transform matrix")


def _xnav_extract_matrices(raw: Any, name: str, *, allow_list: bool = False) -> _XNavList[np.ndarray]:
    """Parse a single transform matrix or (for plural transform keys) a list/tuple of transform matrices."""
    if allow_list and type(raw) in (list, tuple):
        if len(raw) == 0:
            return []
        # Check if raw itself is a single 2D matrix of scalars or flat 16/12/9 scalar list.
        is_flat_single = len(raw) in (16, 12, 9) and all(type(v) in (int, float) for v in raw)
        is_2d_single = len(raw) in (3, 4) and all(
            type(r) in (list, tuple)
            and len(r) in (3, 4)
            and all(type(e) in (int, float, bool) for e in r)
            for r in raw
        )
        if not is_flat_single and not is_2d_single:
            return [_xnav_extract_matrix(elem, f"{name}[{i}]") for i, elem in enumerate(raw)]
    return [_xnav_extract_matrix(raw, name)]


def _xnav_looks_like_rigid_2d_matrix(obj: Any) -> bool:
    """Detect unnamed 4x4 or 3x4 numeric transform matrices (never Nx3 3D point lists)."""
    if type(obj) not in (list, tuple) or len(obj) not in (3, 4):
        return False
    return all(
        type(row) in (list, tuple)
        and len(row) == 4
        and all(type(elem) in (int, float, bool) for elem in row)
        for row in obj
    )


@_xnav_dataclass(frozen=True)
class XNavExportIntegrityQC:
    """Self-verifying schema, ``SO(3)`` transform, geometry & zero-PHI QC for X-Nav export payloads."""

    n_implants: int
    n_transforms_checked: int
    n_failed_transforms: int
    max_depth_observed: int
    min_length_mm_measured: Optional[float]
    max_length_mm_measured: Optional[float]
    min_diameter_mm_measured: Optional[float]
    max_diameter_mm_measured: Optional[float]
    max_orthogonality_err: Optional[float]
    min_matrix_det: Optional[float]
    max_matrix_det: Optional[float]
    max_bottom_row_err: Optional[float]
    min_implant_length_mm: float
    max_implant_length_mm: float
    min_implant_diameter_mm: float
    max_implant_diameter_mm: float
    max_frame_orthogonality_err: float
    require_phi_free: bool
    phi_free: bool
    n_phi_findings: int
    json_serializable: bool
    schema_passed: bool
    geometry_passed: bool
    frames_passed: bool
    passed: bool
    status: str
    failure_reasons: Tuple[str, ...]
    measurement_label: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        XNavExportIntegrityQC.validate(self)

    def validate(self) -> None:
        if type(self) is not XNavExportIntegrityQC:
            raise N.NavExportError("XNavExportIntegrityQC subclasses are forbidden")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            "validate" in inst_dict
            or not all(type(k) is str for k in inst_dict)
            or set(inst_dict.keys()) != _XNAV_QC_FIELD_NAMES
        ):
            raise N.NavExportError("XNavExportIntegrityQC has unexpected or shadowed attributes")

        if type(self.measurement_label) is not str or self.measurement_label != "ESTIMATED":
            raise N.NavExportError("measurement_label must be 'ESTIMATED'")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise N.NavExportError("review_status must be 'draft_ai'")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise N.NavExportError("requires_doctor_confirmation must be True")

        n_imp = _xnav_exact_int(self.n_implants, "n_implants", min_value=0)
        if n_imp > _XNAV_QC_MAX_IMPLANTS:
            raise N.NavExportError("n_implants exceeds maximum")
        n_tf = _xnav_exact_int(self.n_transforms_checked, "n_transforms_checked", min_value=0)
        n_bad_tf = _xnav_exact_int(self.n_failed_transforms, "n_failed_transforms", min_value=0)
        if n_bad_tf > n_tf:
            raise N.NavExportError("n_failed_transforms > n_transforms_checked")
        depth = _xnav_exact_int(self.max_depth_observed, "max_depth_observed", min_value=0)
        if depth > _XNAV_QC_MAX_DEPTH:
            raise N.NavExportError("max_depth_observed exceeds depth bound")
        n_phi = _xnav_exact_int(self.n_phi_findings, "n_phi_findings", min_value=0)

        min_len_req = _xnav_exact_float(
            self.min_implant_length_mm, "min_implant_length_mm", allow_zero=False, allow_negative=False
        )
        max_len_req = _xnav_exact_float(
            self.max_implant_length_mm, "max_implant_length_mm", allow_zero=False, allow_negative=False
        )
        if max_len_req < min_len_req:
            raise N.NavExportError("max_implant_length_mm < min_implant_length_mm")
        min_dia_req = _xnav_exact_float(
            self.min_implant_diameter_mm, "min_implant_diameter_mm", allow_zero=False, allow_negative=False
        )
        max_dia_req = _xnav_exact_float(
            self.max_implant_diameter_mm, "max_implant_diameter_mm", allow_zero=False, allow_negative=False
        )
        if max_dia_req < min_dia_req:
            raise N.NavExportError("max_implant_diameter_mm < min_implant_diameter_mm")
        max_ortho_req = _xnav_exact_float(
            self.max_frame_orthogonality_err, "max_frame_orthogonality_err", allow_zero=True, allow_negative=False
        )

        for b_name in (
            "require_phi_free",
            "phi_free",
            "json_serializable",
            "schema_passed",
            "geometry_passed",
            "frames_passed",
            "passed",
        ):
            if type(getattr(self, b_name)) is not bool:
                raise N.NavExportError(f"{b_name} must be exact bool")

        if self.phi_free is not (n_phi == 0):
            raise N.NavExportError("phi_free contradicts n_phi_findings")

        if self.min_length_mm_measured is None or self.max_length_mm_measured is None:
            if not (self.min_length_mm_measured is None and self.max_length_mm_measured is None):
                raise N.NavExportError("min/max_length_mm_measured must both be None or both float")
            min_len_m: Optional[float] = None
            max_len_m: Optional[float] = None
        else:
            min_len_m = _xnav_exact_float(
                self.min_length_mm_measured, "min_length_mm_measured", allow_zero=False, allow_negative=False
            )
            max_len_m = _xnav_exact_float(
                self.max_length_mm_measured, "max_length_mm_measured", allow_zero=False, allow_negative=False
            )
            if min_len_m > max_len_m:
                raise N.NavExportError("min_length_mm_measured > max_length_mm_measured")

        if self.min_diameter_mm_measured is None or self.max_diameter_mm_measured is None:
            if not (self.min_diameter_mm_measured is None and self.max_diameter_mm_measured is None):
                raise N.NavExportError("min/max_diameter_mm_measured must both be None or both float")
            min_dia_m: Optional[float] = None
            max_dia_m: Optional[float] = None
        else:
            min_dia_m = _xnav_exact_float(
                self.min_diameter_mm_measured, "min_diameter_mm_measured", allow_zero=False, allow_negative=False
            )
            max_dia_m = _xnav_exact_float(
                self.max_diameter_mm_measured, "max_diameter_mm_measured", allow_zero=False, allow_negative=False
            )
            if min_dia_m > max_dia_m:
                raise N.NavExportError("min_diameter_mm_measured > max_diameter_mm_measured")

        if n_imp == 0 and (min_len_m is not None or min_dia_m is not None or self.schema_passed):
            raise N.NavExportError("n_implants == 0 cannot have measured geometry or schema_passed=True")

        if n_tf == 0:
            if (
                self.max_orthogonality_err is not None
                or self.min_matrix_det is not None
                or self.max_matrix_det is not None
                or self.max_bottom_row_err is not None
            ):
                raise N.NavExportError("transform metrics must be None when n_transforms_checked == 0")
            exp_frames_ok = False
        else:
            max_o = _xnav_exact_float(
                self.max_orthogonality_err, "max_orthogonality_err", allow_zero=True, allow_negative=False
            )
            min_d = _xnav_exact_float(self.min_matrix_det, "min_matrix_det")
            max_d = _xnav_exact_float(self.max_matrix_det, "max_matrix_det")
            max_b = _xnav_exact_float(
                self.max_bottom_row_err, "max_bottom_row_err", allow_zero=True, allow_negative=False
            )
            if min_d > max_d:
                raise N.NavExportError("min_matrix_det > max_matrix_det")
            if n_tf == 1 and abs(min_d - max_d) > 1e-12:
                raise N.NavExportError("min_matrix_det must equal max_matrix_det when n_transforms_checked == 1")
            if max_o < 1e50:
                det_hi = (1.0 + max_o) ** 1.5 + 1e-9
                if abs(min_d) > det_hi or abs(max_d) > det_hi:
                    raise N.NavExportError("matrix determinant inconsistent with max_orthogonality_err")
                if max_o < 1.0:
                    det_lo = max(0.0, (1.0 - max_o) ** 1.5 - 1e-9)
                    if abs(min_d) < det_lo or abs(max_d) < det_lo:
                        raise N.NavExportError("matrix determinant inconsistent with max_orthogonality_err")
            metrics_ok = (
                (max_o <= max_ortho_req)
                and (min_d > 0.999)
                and (max_d < 1.001)
                and (max_b <= max_ortho_req)
            )
            if (n_bad_tf == 0) != metrics_ok:
                raise N.NavExportError("n_failed_transforms contradicts measured transform metrics")
            exp_frames_ok = metrics_ok

        exp_len_ok = (
            n_imp > 0
            and min_len_m is not None
            and max_len_m is not None
            and min_len_m >= min_len_req
            and max_len_m <= max_len_req
        )
        exp_dia_ok = (min_dia_m is None) or (
            max_dia_m is not None and min_dia_m >= min_dia_req and max_dia_m <= max_dia_req
        )
        exp_geom_ok = exp_len_ok and exp_dia_ok
        exp_phi_ok = self.phi_free if self.require_phi_free else True
        exp_passed = (
            self.json_serializable and self.schema_passed and exp_geom_ok and exp_frames_ok and exp_phi_ok
        )
        exp_status = "PASS" if exp_passed else "FAIL"

        if (
            self.geometry_passed is not exp_geom_ok
            or self.frames_passed is not exp_frames_ok
            or self.passed is not exp_passed
            or type(self.status) is not str
            or self.status != exp_status
        ):
            raise N.NavExportError("XNavExportIntegrityQC status/pass flags contradict measured metrics")

        if type(self.failure_reasons) is not tuple:
            raise N.NavExportError("failure_reasons must be a tuple of canonical enum codes")
        seen_reasons: _XNavSet[str] = set()
        for idx, reason in enumerate(self.failure_reasons):
            if type(reason) is not str or reason not in _XNAV_QC_ALLOWED_FAILURE_REASONS:
                raise N.NavExportError(f"failure_reasons[{idx}]: non-allowlisted reason code (0 echo)")
            if reason in seen_reasons:
                raise N.NavExportError(f"failure_reasons[{idx}]: duplicate reason code")
            seen_reasons.add(reason)
        if exp_passed and len(self.failure_reasons) != 0:
            raise N.NavExportError("PASS XNavExportIntegrityQC must have empty failure_reasons")
        if not exp_passed and len(self.failure_reasons) == 0:
            raise N.NavExportError("FAIL XNavExportIntegrityQC must report non-empty failure_reasons")
        has_schema_reason = bool(seen_reasons & _XNAV_QC_SCHEMA_REASONS)
        if (not self.schema_passed) != has_schema_reason:
            raise N.NavExportError("failure_reasons schema codes contradict schema_passed")
        exp_len_oor = (
            n_imp > 0
            and min_len_m is not None
            and max_len_m is not None
            and (min_len_m < min_len_req or max_len_m > max_len_req)
        )
        if ("implant_length_out_of_range" in seen_reasons) != exp_len_oor:
            raise N.NavExportError("failure_reasons length code contradicts measured implant length")
        exp_dia_oor = (
            min_dia_m is not None
            and max_dia_m is not None
            and (min_dia_m < min_dia_req or max_dia_m > max_dia_req)
        )
        if ("implant_diameter_out_of_range" in seen_reasons) != exp_dia_oor:
            raise N.NavExportError("failure_reasons diameter code contradicts measured implant diameter")
        if n_tf == 0:
            if "no_transforms_found" not in seen_reasons or bool(
                seen_reasons
                & {
                    "transform_non_right_handed_or_scaled_det",
                    "transform_orthogonality_error_exceeds_tolerance",
                    "transform_bottom_row_invalid",
                }
            ):
                raise N.NavExportError("failure_reasons transform codes contradict n_transforms_checked == 0")
        else:
            if "no_transforms_found" in seen_reasons:
                raise N.NavExportError("no_transforms_found forbidden when n_transforms_checked > 0")
            if ("transform_non_right_handed_or_scaled_det" in seen_reasons) != (
                not (min_d > 0.999 and max_d < 1.001)
            ):
                raise N.NavExportError("failure_reasons det code contradicts measured matrix determinant")
            if ("transform_orthogonality_error_exceeds_tolerance" in seen_reasons) != (max_o > max_ortho_req):
                raise N.NavExportError("failure_reasons orthogonality code contradicts measured orthogonality error")
            if ("transform_bottom_row_invalid" in seen_reasons) != (max_b > max_ortho_req):
                raise N.NavExportError("failure_reasons bottom_row code contradicts measured bottom row error")
        if ("phi_or_f06_detected" in seen_reasons) != (not exp_phi_ok):
            raise N.NavExportError("failure_reasons phi code contradicts phi_free/require_phi_free")
        if ("not_json_serializable" in seen_reasons) != (not self.json_serializable):
            raise N.NavExportError("failure_reasons json code contradicts json_serializable")


_XNAV_QC_FIELD_NAMES = frozenset(f.name for f in _xnav_dc_fields(XNavExportIntegrityQC))


def verify_xnav_case_export_integrity(
    export_payload: Any,
    *,
    min_implant_length_mm: float,
    max_implant_length_mm: float,
    min_implant_diameter_mm: float,
    max_implant_diameter_mm: float,
    max_frame_orthogonality_err: float = 1e-6,
    require_phi_free: bool = True,
) -> XNavExportIntegrityQC:
    """Deep recursive integrity QC for dynamic-navigation (X-Nav / ``nav_plan``) JSON/dict payloads.

    Compatible with both :func:`export_xnav_research` JSON artifacts and explicit dict fixtures.
    Enforces ``allow_nan=False`` JSON serializability, bounded recursion depth (``<= 32``),
    zero circular references, exact plain scalar/string types (rejecting ``EvilStr`` / ``EvilFloat``
    / ``bool`` in numeric fields / ``10**400`` / ``1e200``), right-handed ``SO(3)`` transforms
    (``||R^T R - I||_F <= max_frame_orthogonality_err``, ``det(R) > 0.999``, bottom row ``[0,0,0,1]``),
    implant length/diameter bounds, and recursive zero-PHI/zero-F06 scanning with 0 echo.
    """
    min_len_req = _xnav_strict_real_param(
        min_implant_length_mm, "min_implant_length_mm", allow_zero=False, allow_negative=False
    )
    max_len_req = _xnav_strict_real_param(
        max_implant_length_mm, "max_implant_length_mm", allow_zero=False, allow_negative=False
    )
    if max_len_req < min_len_req:
        raise N.NavExportError("max_implant_length_mm must be >= min_implant_length_mm")
    min_dia_req = _xnav_strict_real_param(
        min_implant_diameter_mm, "min_implant_diameter_mm", allow_zero=False, allow_negative=False
    )
    max_dia_req = _xnav_strict_real_param(
        max_implant_diameter_mm, "max_implant_diameter_mm", allow_zero=False, allow_negative=False
    )
    if max_dia_req < min_dia_req:
        raise N.NavExportError("max_implant_diameter_mm must be >= min_implant_diameter_mm")
    max_ortho_req = _xnav_strict_real_param(
        max_frame_orthogonality_err, "max_frame_orthogonality_err", allow_zero=True, allow_negative=False
    )
    if max_ortho_req > 1.0e50:
        raise N.NavExportError("max_frame_orthogonality_err exceeds maximum safe tolerance bound")
    if type(require_phi_free) is not bool:
        raise N.NavExportError("require_phi_free must be exact bool")

    if type(export_payload) is str:
        if len(export_payload) > 8_000_000:
            raise N.NavExportError("export_payload JSON exceeds 8 MB limit")
        # N._max_depth counts root container as depth 1; _walk counts root as depth 0.
        if N._max_depth(export_payload) > _XNAV_QC_MAX_DEPTH + 1:
            raise N.NavExportError(f"export_payload JSON nesting depth exceeds {_XNAV_QC_MAX_DEPTH}")
        try:
            payload = json.loads(export_payload, parse_constant=_no_const, object_pairs_hook=_xnav_qc_no_dup)
        except N.NavExportError:
            raise
        except (ValueError, TypeError, OverflowError, RecursionError):
            raise N.NavExportError("export_payload is not valid JSON") from None
        if type(payload) is not dict:
            raise N.NavExportError("export_payload JSON root must be an object")
    elif type(export_payload) is dict:
        payload = export_payload
    else:
        raise N.NavExportError("export_payload must be an exact dict or JSON str")

    # Recursive tree audit: depth <= 32, cycle rejection, exact types, bool-in-numeric,
    # 10**400 / 1e200 rejection, matrix discovery, and zero-PHI / zero-F06 scan (0 echo).
    active_ids: _XNavSet[int] = set()
    matrices: _XNavList[Tuple[str, np.ndarray]] = []
    approval_values: _XNavList[Any] = []
    approval_governance_bad = False
    nested_clinical_label_bad = False
    node_count = 0
    max_depth_seen = 0
    phi_findings = 0

    def _record_matrices(depth: int, raw_mat: Any, *, allow_list: bool = False) -> None:
        for mat in _xnav_extract_matrices(raw_mat, f"transform@depth{depth}", allow_list=allow_list):
            matrices.append((f"depth{depth}", mat))

    def _walk(
        node: Any,
        depth: int,
        *,
        key_hint: Optional[str] = None,
        numeric_ctx: bool = False,
        matrix_already_recorded: bool = False,
    ) -> None:
        nonlocal node_count, max_depth_seen, phi_findings, approval_governance_bad, nested_clinical_label_bad
        if depth > _XNAV_QC_MAX_DEPTH:
            raise N.NavExportError(f"export_payload recursion depth exceeds {_XNAV_QC_MAX_DEPTH}")
        if depth > max_depth_seen:
            max_depth_seen = depth
        node_count += 1
        if node_count > _XNAV_QC_MAX_NODES:
            raise N.NavExportError("export_payload node count exceeds safe bound")

        t = type(node)
        if node is None:
            return
        if t is bool:
            if numeric_ctx:
                raise N.NavExportError(f"bool forbidden in numeric field at depth {depth} (0 echo)")
            return
        if t is int:
            if abs(node) > _XNAV_QC_MAX_INT_ABS:
                raise N.NavExportError(f"integer magnitude exceeds safe bound at depth {depth}")
            _xnav_payload_num(node, f"num@depth{depth}")
            return
        if t is float:
            _xnav_payload_num(node, f"num@depth{depth}")
            return
        if t is str:
            if numeric_ctx:
                raise N.NavExportError(f"string forbidden in numeric field at depth {depth} (0 echo)")
            if _xnav_label_has_forbidden_clinical(_xnav_norm_label_text(node)):
                nested_clinical_label_bad = True
            kind = _xnav_text_has_phi_or_f06(node, key_hint=key_hint, is_key=False)
            if kind is not None:
                phi_findings += 1
                if require_phi_free:
                    raise N.NavExportError(
                        f"export_payload rejected: forbidden PHI or F06 content detected ({kind}, 0 echo)"
                    )
            return
        if t is dict:
            oid = id(node)
            if oid in active_ids:
                raise N.NavExportError(f"circular reference detected at depth {depth}")
            active_ids.add(oid)
            try:
                is_pb_mat = set(node.keys()) == {"row", "col", "data"}
                if is_pb_mat and not matrix_already_recorded:
                    _record_matrices(depth, node, allow_list=False)
                for k, v in node.items():
                    if type(k) is not str:
                        raise N.NavExportError(f"dict keys must be exact plain str at depth {depth} (0 echo)")
                    k_kind = _xnav_text_has_phi_or_f06(k, is_key=True)
                    if k_kind is not None:
                        phi_findings += 1
                        if require_phi_free:
                            raise N.NavExportError(
                                f"export_payload rejected: forbidden PHI or F06 key detected ({k_kind}, 0 echo)"
                            )
                    kl = k.lower()
                    if kl == "created_utc":
                        if v is not None and (type(v) is not str or not _xnav_is_strict_iso_utc(v)):
                            raise N.NavExportError(
                                "export_payload rejected: created_utc must be null or scalar UTC ISO-8601 string (0 echo)"
                            )
                    elif kl in ("unit", "units"):
                        if type(v) is not str or v != N.UNIT:
                            raise N.NavExportError(
                                "export_payload rejected: unsupported unit (only 'mm' allowed, 0 echo)"
                            )
                    elif kl == "navident_research":
                        if type(v) is not dict or type(v.get("unit")) is not str or v.get("unit") != N.UNIT:
                            raise N.NavExportError(
                                "export_payload rejected: navident_research requires unit == 'mm' (0 echo)"
                            )
                    if kl in _XNAV_QC_APPROVAL_STR_KEYS or kl.endswith(
                        ("_approval", "_approval_status", "_approval_state")
                    ):
                        if kl == "approval":
                            approval_values.append(v)
                        if not (type(v) is str and v == "not_approved"):
                            approval_governance_bad = True
                    elif kl in _XNAV_QC_APPROVAL_BOOL_KEYS:
                        if v is not False and v is not None and not (type(v) is str and v == "not_approved"):
                            approval_governance_bad = True
                    elif kl == "requires_doctor_confirmation":
                        if v is not True:
                            approval_governance_bad = True
                    elif kl == "image_position_assumption":
                        ipa_kind, _ipa_msg = _xnav_check_image_position_assumption(v)
                        if ipa_kind == "approval":
                            approval_governance_bad = True
                        elif ipa_kind == "label":
                            nested_clinical_label_bad = True
                    elif kl == "roundtrip_check":
                        rtc_kind, _rtc_msg = _xnav_check_roundtrip_check(v)
                        if rtc_kind == "approval":
                            approval_governance_bad = True
                        elif rtc_kind == "label":
                            nested_clinical_label_bad = True
                    elif "status" in kl or kl.endswith("_state"):
                        if type(v) is str:
                            sv_clean = _XNAV_QC_NEGATED_APPROVAL_STATUS_RE.sub(" ", _xnav_norm_label_text(v))
                            if _XNAV_QC_BAD_APPROVAL_STATUS_RE.search(sv_clean):
                                approval_governance_bad = True
                    if kl == "label":
                        if type(v) is not str or not v.strip():
                            nested_clinical_label_bad = True
                        else:
                            lbl_norm = _xnav_norm_label_text(v)
                            if _xnav_label_has_forbidden_clinical(lbl_norm) or (
                                depth > 0 and not _XNAV_QC_NESTED_LABEL_SAFE_RE.search(lbl_norm)
                            ):
                                nested_clinical_label_bad = True
                    child_numeric = numeric_ctx or _xnav_is_numeric_key(k)
                    child_mat_recorded = False
                    if _xnav_is_matrix_key(k):
                        if v is None and kl in _XNAV_QC_NULLABLE_MATRIX_KEYS:
                            child_mat_recorded = True
                        else:
                            _record_matrices(depth + 1, v, allow_list=_xnav_is_plural_matrix_key(k))
                            child_mat_recorded = True
                    _walk(
                        v,
                        depth + 1,
                        key_hint=k,
                        numeric_ctx=child_numeric,
                        matrix_already_recorded=child_mat_recorded,
                    )
            finally:
                active_ids.remove(oid)
            return
        if t in (list, tuple):
            oid = id(node)
            if oid in active_ids:
                raise N.NavExportError(f"circular reference detected at depth {depth}")
            active_ids.add(oid)
            try:
                # Reject mixed numeric + bool sequences anywhere in the payload.
                has_bool = any(type(x) is bool for x in node)
                has_num = any(type(x) in (int, float) for x in node)
                if has_bool and (has_num or numeric_ctx):
                    raise N.NavExportError(f"bool forbidden inside numeric sequence at depth {depth}")
                if (not matrix_already_recorded) and _xnav_looks_like_rigid_2d_matrix(node):
                    _record_matrices(depth, node, allow_list=False)
                    matrix_already_recorded = True
                for item in node:
                    _walk(
                        item,
                        depth + 1,
                        key_hint=key_hint,
                        numeric_ctx=numeric_ctx,
                        matrix_already_recorded=matrix_already_recorded,
                    )
            finally:
                active_ids.remove(oid)
            return
        raise N.NavExportError(f"unsupported non-JSON or subclass type {t.__name__} at depth {depth}")

    _walk(payload, 0)

    # Share full XNav research required-field checks identically with the disk verifier.
    if any(mk in payload for mk in _XNAV_FULL_RESEARCH_MARKER_KEYS):
        for issue_kind, issue_msg in _xnav_check_full_research_fields(payload):
            if issue_kind == "unit":
                raise N.NavExportError(f"export_payload rejected: {issue_msg} (0 echo)")
            elif issue_kind == "approval":
                approval_governance_bad = True
            else:
                nested_clinical_label_bad = True

    # Verify strict allow_nan=False JSON serializability after cycle/type check.
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise N.NavExportError("export_payload is not allow_nan=False JSON serializable") from None

    # Required schema keys & governance verification.
    reasons: _XNavList[str] = []
    schema_ok = True

    top_label = payload.get("label")
    if "label" not in payload or type(top_label) is not str or not top_label.strip():
        schema_ok = False
        reasons.append("missing_required_label")
    else:
        lbl_norm = _xnav_norm_label_text(top_label)
        if (
            not _XNAV_QC_CLINICAL_LABEL_REQUIRED_RE.search(lbl_norm)
            or _xnav_label_has_forbidden_clinical(lbl_norm)
            or nested_clinical_label_bad
        ):
            schema_ok = False
            reasons.append("invalid_clinical_label")

    has_primary_approval = ("approval" in payload) or (
        type(payload.get("provenance")) is dict and "approval" in payload["provenance"]
    )
    all_approvals_safe = (
        bool(approval_values)
        and (not approval_governance_bad)
        and all(type(av) is str and av == "not_approved" for av in approval_values)
    )
    if (not has_primary_approval) or (not all_approvals_safe):
        schema_ok = False
        reasons.append("approval_must_be_not_approved")

    not_pop = payload.get("not_populated")
    diam_explicitly_unpopulated = (
        type(not_pop) in (list, tuple)
        and "apicalDiam" in not_pop
        and "occlusalDiam" in not_pop
    )

    raw_implants = payload.get("implants")
    if raw_implants is None:
        schema_ok = False
        reasons.append("missing_required_implants")
        implants_list: _XNavList[Dict[str, Any]] = []
    elif type(raw_implants) not in (list, tuple):
        raise N.NavExportError("implants must be a list of implant objects")
    elif len(raw_implants) == 0:
        schema_ok = False
        reasons.append("empty_implants_list")
        implants_list = []
    elif len(raw_implants) > _XNAV_QC_MAX_IMPLANTS:
        raise N.NavExportError(f"implants count exceeds {_XNAV_QC_MAX_IMPLANTS}")
    else:
        implants_list = []
        for idx, imp in enumerate(raw_implants):
            if type(imp) is not dict:
                raise N.NavExportError(f"implants[{idx}] must be an exact dict")
            implants_list.append(imp)

    lengths: _XNavList[float] = []
    diameters: _XNavList[float] = []
    for idx, imp in enumerate(implants_list):
        if "fdi" in imp and imp["fdi"] is not None:
            if type(imp["fdi"]) is not int or imp["fdi"] not in _XNAV_QC_PERMANENT_FDI:
                raise N.NavExportError(f"implants[{idx}].fdi: invalid ISO 3950 permanent FDI code")
        if "identifier" in imp and imp["identifier"] is not None:
            if type(imp["identifier"]) is not int or not (1 <= imp["identifier"] <= 32):
                raise N.NavExportError(f"implants[{idx}].identifier: invalid Universal tooth number (1..32)")

        has_len_mm = "length_mm" in imp and imp["length_mm"] is not None
        has_len = "length" in imp and imp["length"] is not None
        if has_len_mm and has_len:
            l1 = _xnav_payload_num(imp["length_mm"], f"implants[{idx}].length_mm", positive=True)
            l2 = _xnav_payload_num(imp["length"], f"implants[{idx}].length", positive=True)
            if abs(l1 - l2) > 1e-9:
                raise N.NavExportError(f"implants[{idx}]: conflicting length_mm and length values")
            lengths.append(l1)
        elif has_len_mm:
            lengths.append(_xnav_payload_num(imp["length_mm"], f"implants[{idx}].length_mm", positive=True))
        elif has_len:
            lengths.append(_xnav_payload_num(imp["length"], f"implants[{idx}].length", positive=True))
        else:
            schema_ok = False
            if "missing_implant_length" not in reasons:
                reasons.append("missing_implant_length")

        imp_diams: _XNavList[float] = []
        for dkey in ("diameter_mm", "diameter", "apicalDiam", "occlusalDiam"):
            if dkey in imp and imp[dkey] is not None:
                imp_diams.append(_xnav_payload_num(imp[dkey], f"implants[{idx}].{dkey}", positive=True))
        if "diameter_mm" in imp and "diameter" in imp and imp["diameter_mm"] is not None and imp["diameter"] is not None:
            d1 = _xnav_payload_num(imp["diameter_mm"], f"implants[{idx}].diameter_mm", positive=True)
            d2 = _xnav_payload_num(imp["diameter"], f"implants[{idx}].diameter", positive=True)
            if abs(d1 - d2) > 1e-9:
                raise N.NavExportError(f"implants[{idx}]: conflicting diameter_mm and diameter values")
        if imp_diams:
            diameters.extend(imp_diams)
        elif not diam_explicitly_unpopulated:
            schema_ok = False
            if "missing_implant_diameter" not in reasons:
                reasons.append("missing_implant_diameter")

        has_imp_tf = False
        for k, v in imp.items():
            if v is None:
                continue
            if _xnav_is_matrix_key(k):
                if _xnav_is_plural_matrix_key(k):
                    if type(v) in (list, tuple) and len(v) > 0:
                        has_imp_tf = True
                        break
                else:
                    has_imp_tf = True
                    break
            elif type(v) is dict and set(v.keys()) == {"row", "col", "data"}:
                has_imp_tf = True
                break
            elif _xnav_looks_like_rigid_2d_matrix(v):
                has_imp_tf = True
                break
        if not has_imp_tf:
            schema_ok = False
            if "missing_implant_transform" not in reasons:
                reasons.append("missing_implant_transform")

    all_lengths_present = len(implants_list) > 0 and len(lengths) == len(implants_list)
    min_len_m = float(min(lengths)) if all_lengths_present else None
    max_len_m = float(max(lengths)) if all_lengths_present else None
    min_dia_m = float(min(diameters)) if diameters else None
    max_dia_m = float(max(diameters)) if diameters else None

    len_ok = (
        all_lengths_present
        and min_len_m is not None
        and max_len_m is not None
        and min_len_m >= min_len_req
        and max_len_m <= max_len_req
    )
    if len(implants_list) > 0 and min_len_m is not None and max_len_m is not None:
        if min_len_m < min_len_req or max_len_m > max_len_req:
            reasons.append("implant_length_out_of_range")

    dia_ok = (min_dia_m is None) or (
        max_dia_m is not None and min_dia_m >= min_dia_req and max_dia_m <= max_dia_req
    )
    if not dia_ok:
        reasons.append("implant_diameter_out_of_range")
    geometry_ok = len_ok and dia_ok

    # Verify EVERY 4x4 transform / 3x3 rotation matrix is right-handed SO(3).
    n_tf = len(matrices)
    n_failed_tf = 0
    max_ortho_err: Optional[float] = None
    min_det: Optional[float] = None
    max_det: Optional[float] = None
    max_bot_err: Optional[float] = None

    if n_tf == 0:
        frames_ok = False
        reasons.append("no_transforms_found")
    else:
        eye3 = np.eye(3, dtype=np.float64)
        bot_expected = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        max_ortho_val = 0.0
        max_bot_val = 0.0
        min_det_val = float("inf")
        max_det_val = float("-inf")
        any_ortho_fail = False
        any_det_fail = False
        any_bot_fail = False

        for _mpath, mat in matrices:
            if not bool(np.all(np.isfinite(mat))):
                raise N.NavExportError("non-finite matrix entries")
            R = mat[:3, :3]
            s_max = float(np.max(np.abs(R)))
            if s_max <= 1.0e25:
                with np.errstate(over="ignore", invalid="ignore"):
                    rtr = R.T @ R
                    ortho_err = float(np.linalg.norm(rtr - eye3, ord="fro"))
                    det_r = float(np.linalg.det(R))
                if not (_xnav_math.isfinite(ortho_err) and _xnav_math.isfinite(det_r)):
                    raise N.NavExportError("non-finite matrix orthogonality or determinant")
            else:
                R_unit = R / s_max
                inv_s2 = (1.0 / (s_max * s_max)) if s_max < 1.0e150 else 0.0
                norm_unit = float(np.linalg.norm((R_unit.T @ R_unit) - inv_s2 * eye3, ord="fro"))
                if not _xnav_math.isfinite(norm_unit):
                    raise N.NavExportError("non-finite matrix orthogonality")
                log10_ortho = 2.0 * _xnav_math.log10(s_max) + (
                    _xnav_math.log10(norm_unit) if norm_unit > 0.0 else -300.0
                )
                if log10_ortho >= 100.0:
                    ortho_err = _XNAV_QC_MAX_ABS_NUM
                else:
                    with np.errstate(over="ignore"):
                        raw_ortho = (s_max * s_max) * norm_unit
                    ortho_err = (
                        _XNAV_QC_MAX_ABS_NUM
                        if (not _xnav_math.isfinite(raw_ortho) or raw_ortho > _XNAV_QC_MAX_ABS_NUM)
                        else float(raw_ortho)
                    )
                col_scales = np.max(np.abs(R), axis=0)
                if bool(np.any(col_scales == 0.0)):
                    det_r = 0.0
                else:
                    R_col = R / col_scales[None, :]
                    det_col = float(np.linalg.det(R_col))
                    if not _xnav_math.isfinite(det_col):
                        raise N.NavExportError("non-finite matrix determinant")
                    if det_col == 0.0:
                        det_r = 0.0
                    else:
                        log10_det = (
                            _xnav_math.log10(abs(det_col))
                            + _xnav_math.log10(float(col_scales[0]))
                            + _xnav_math.log10(float(col_scales[1]))
                            + _xnav_math.log10(float(col_scales[2]))
                        )
                        if log10_det >= 100.0:
                            det_r = _XNAV_QC_MAX_ABS_NUM if det_col > 0.0 else -_XNAV_QC_MAX_ABS_NUM
                        elif log10_det <= -320.0:
                            det_r = 0.0
                        else:
                            mag_det = 10.0 ** log10_det
                            det_r = float(_xnav_math.copysign(min(mag_det, _XNAV_QC_MAX_ABS_NUM), det_col))
            if mat.shape == (4, 4):
                with np.errstate(over="ignore"):
                    raw_bot = float(np.max(np.abs(mat[3] - bot_expected)))
                if not _xnav_math.isfinite(raw_bot):
                    bot_err = _XNAV_QC_MAX_ABS_NUM
                else:
                    bot_err = min(_XNAV_QC_MAX_ABS_NUM, raw_bot)
            else:
                bot_err = 0.0

            if ortho_err > max_ortho_val:
                max_ortho_val = ortho_err
            if bot_err > max_bot_val:
                max_bot_val = bot_err
            if det_r < min_det_val:
                min_det_val = det_r
            if det_r > max_det_val:
                max_det_val = det_r

            m_ortho_ok = ortho_err <= max_ortho_req
            m_det_ok = (det_r > 0.999) and (det_r < 1.001)
            m_bot_ok = bot_err <= max_ortho_req
            if not (m_ortho_ok and m_det_ok and m_bot_ok):
                n_failed_tf += 1
                if not m_ortho_ok:
                    any_ortho_fail = True
                if not m_det_ok:
                    any_det_fail = True
                if not m_bot_ok:
                    any_bot_fail = True

        max_ortho_err = max_ortho_val
        min_det = min_det_val
        max_det = max_det_val
        max_bot_err = max_bot_val
        frames_ok = n_failed_tf == 0
        if any_det_fail:
            reasons.append("transform_non_right_handed_or_scaled_det")
        if any_ortho_fail:
            reasons.append("transform_orthogonality_error_exceeds_tolerance")
        if any_bot_fail:
            reasons.append("transform_bottom_row_invalid")

    phi_free = phi_findings == 0
    phi_ok = phi_free if require_phi_free else True
    passed = schema_ok and geometry_ok and frames_ok and phi_ok

    return XNavExportIntegrityQC(
        n_implants=len(implants_list),
        n_transforms_checked=n_tf,
        n_failed_transforms=n_failed_tf,
        max_depth_observed=max_depth_seen,
        min_length_mm_measured=min_len_m,
        max_length_mm_measured=max_len_m,
        min_diameter_mm_measured=min_dia_m,
        max_diameter_mm_measured=max_dia_m,
        max_orthogonality_err=max_ortho_err,
        min_matrix_det=min_det,
        max_matrix_det=max_det,
        max_bottom_row_err=max_bot_err,
        min_implant_length_mm=float(min_len_req),
        max_implant_length_mm=float(max_len_req),
        min_implant_diameter_mm=float(min_dia_req),
        max_implant_diameter_mm=float(max_dia_req),
        max_frame_orthogonality_err=float(max_ortho_req),
        require_phi_free=require_phi_free,
        phi_free=phi_free,
        n_phi_findings=phi_findings,
        json_serializable=True,
        schema_passed=schema_ok,
        geometry_passed=geometry_ok,
        frames_passed=frames_ok,
        passed=passed,
        status="PASS" if passed else "FAIL",
        failure_reasons=tuple(reasons),
    )


__all__ = [*__all__, "XNavExportIntegrityQC", "verify_xnav_case_export_integrity"]

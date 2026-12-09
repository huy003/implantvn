"""K22 - xuất/đọc kế hoạch navigation TRUNG LẬP (JSON có schema version), RESEARCH ONLY.

NGHIÊN CỨU, KHÔNG DÙNG ĐỂ DẪN ĐƯỜNG PHẪU THUẬT. Không tái tạo định dạng độc quyền (XNav/Navident/...): đây là
định dạng của ImplantVN, tự mô tả, để một công cụ khác (hoặc người) đọc lại và kiểm tra.

Quy ước (khai báo trong file, và đọc lại bị kiểm):
- Hệ tọa độ ``CBCT_LPS``, đơn vị mm (``ivn.frames``); tay phải. File ghi RAS hoặc đơn vị khác -> từ chối.
- Mỗi implant: ``platform_lps`` (tâm mặt nền, đầu coronal) và ``apex_lps`` (chóp); trục đơn vị
  ``axis_lps = (apex - platform) / |apex - platform|`` (platform -> apex, cùng ``ImplantPlan``).
- ``matrix_4x4`` (hàng chính, ánh xạ tọa độ cục bộ implant -> CBCT_LPS): các CỘT là (x, y, z, t) với z = axis_lps,
  y = hướng vuông góc z (mặc định chọn tất định từ ``y_hint``), x = y × z (nên x × y = z, tay phải, det = +1),
  t = platform. Cột là trực chuẩn.
- Hash thể tích nguồn: SHA-256 của (dtype, shape, byte C-liền) của mảng voxel — KHÔNG chứa dữ liệu bệnh nhân,
  không tên/ID/ngày. Trường ảnh chỉ là whitelist kỹ thuật.
- Provenance + nhãn RESEARCH ONLY + ``approval = "not_approved"`` bất biến (AI không bao giờ duyệt; AGENTS.md luật 7).

Fail closed (``NavExportError``) khi ghi và khi đọc: NaN/Inf, ma trận không trực chuẩn / det != +1 / x != y × z /
cột z != axis / t != platform, axis != chuẩn hóa(apex - platform), length_mm != |apex - platform|, hệ tọa độ hoặc
đơn vị sai, FDI không hợp lệ, khóa lạ, phiên bản schema lạ, trùng id/FDI.

Dung sai số học (``NavTolerances``) là dung sai làm tròn số thực, KHÔNG phải ngưỡng lâm sàng.
Đọc lại -> ghi lại là bit-identical (JSON float64 repr khứ hồi chính xác; thứ tự khóa cố định).

Python 3.9, numpy; không GPU.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn import frames

SCHEMA_NAME = "implantvn.nav_plan"
SCHEMA_VERSION = "1.0.0"
RESEARCH_LABEL = "RESEARCH ONLY - NOT FOR CLINICAL USE"
COORDINATE_SYSTEM = "CBCT_LPS"
UNIT = "mm"
GENERATOR = "ivn.nav_export"

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_TOP_KEYS = {"schema", "schema_version", "label", "coordinate_system", "unit", "handedness", "image", "implants",
             "provenance"}
_IMAGE_KEYS = {"modality", "volume_sha256", "shape_ijk", "spacing_mm", "origin_lps_mm", "direction_lps"}
_IMPLANT_KEYS = {"id", "fdi", "platform_lps", "apex_lps", "axis_lps", "matrix_4x4", "length_mm", "diameter_mm",
                 "manufacturer", "model", "drill", "sleeve"}
_DRILL_KEYS = {"diameter_mm", "length_mm", "depth_from_platform_mm"}
_SLEEVE_KEYS = {"inner_diameter_mm", "outer_diameter_mm", "height_mm", "offset_from_platform_mm"}
_PROV_KEYS = {"generator", "generator_version", "created_utc", "source", "approval"}
_PERMANENT_FDI = frozenset(q * 10 + n for q in (1, 2, 3, 4) for n in range(1, 9))


class NavExportError(ValueError):
    """Dữ liệu kế hoạch navigation không hợp lệ (fail closed)."""


@dataclass(frozen=True)
class NavTolerances:
    """Dung sai làm tròn số thực (không lâm sàng)."""

    ortho: float = 1e-9        # |R^T R - I|, |x - y×z|, |z - axis|, |det - 1|
    axis: float = 1e-9         # |axis - chuẩn hóa(apex - platform)|
    translation_mm: float = 1e-9
    length_mm: float = 1e-6    # |length_mm - |apex - platform||


@dataclass(frozen=True)
class NavImage:
    volume_sha256: str
    modality: Optional[str] = None
    shape_ijk: Optional[Tuple[int, int, int]] = None
    spacing_mm: Optional[Tuple[float, float, float]] = None
    origin_lps_mm: Optional[Tuple[float, float, float]] = None
    direction_lps: Optional[Tuple[Tuple[float, ...], ...]] = None


@dataclass(frozen=True)
class NavImplant:
    id: str
    fdi: int
    platform_lps: Tuple[float, float, float]
    apex_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    matrix_4x4: Tuple[Tuple[float, ...], ...]
    length_mm: float
    diameter_mm: float
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    drill: Optional[Dict[str, float]] = None
    sleeve: Optional[Dict[str, float]] = None


@dataclass(frozen=True)
class NavPlan:
    image: NavImage
    implants: Tuple[NavImplant, ...]
    provenance: Dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ helpers


def _fail(msg: str) -> "NavExportError":
    return NavExportError(msg)


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _num(x: Any, name: str, *, positive: bool = False) -> float:
    if not _is_num(x):
        raise _fail(f"{name}: {x!r} phải là số")
    v = float(x)
    if not math.isfinite(v):
        raise _fail(f"{name}: NaN/Inf")
    if positive and v <= 0.0:
        raise _fail(f"{name}: phải > 0")
    return v


def _vec3(x: Any, name: str) -> Tuple[float, float, float]:
    try:
        seq = list(x)
    except TypeError as exc:
        raise _fail(f"{name}: cần 3 số") from exc
    if len(seq) != 3:
        raise _fail(f"{name}: cần 3 số")
    return (_num(seq[0], name), _num(seq[1], name), _num(seq[2], name))


def _str(x: Any, name: str) -> str:
    if not isinstance(x, str) or not x or len(x) > 128 or any(ord(c) < 32 for c in x):
        raise _fail(f"{name}: cần chuỗi không rỗng, <= 128 ký tự, không ký tự điều khiển")
    return x


def validate_fdi(fdi: Any) -> int:
    """FDI răng vĩnh viễn 11-18, 21-28, 31-38, 41-48. Không nhận 0, None, bool, số thực lẻ."""
    if isinstance(fdi, (bool, np.bool_)) or not isinstance(fdi, (int, np.integer)):
        raise _fail(f"fdi: {fdi!r} phải là số nguyên")
    v = int(fdi)
    if v not in _PERMANENT_FDI:
        raise _fail(f"fdi: {v} không phải FDI răng vĩnh viễn hợp lệ")
    return v


def volume_sha256(volume: Any) -> str:
    """SHA-256 của mảng voxel (dtype + shape + byte C-liền). Không chứa metadata bệnh nhân."""
    a = np.ascontiguousarray(np.asarray(volume))
    if a.dtype.kind not in "iuf" or a.ndim != 3 or a.size == 0:
        raise _fail("volume: cần mảng 3D số không rỗng")
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{','.join(str(s) for s in a.shape)}|".encode("ascii"))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def implant_matrix(platform_lps: Any, axis_lps: Any, y_hint: Any = None) -> np.ndarray:
    """Ma trận 4x4 (cột x, y, z, t): z = trục, y ⟂ z (từ ``y_hint``), x = y × z, t = platform."""
    p = np.asarray(_vec3(platform_lps, "platform_lps"), float)
    z = np.asarray(_vec3(axis_lps, "axis_lps"), float)
    nz = float(np.linalg.norm(z))
    if nz <= 1e-12:
        raise _fail("axis_lps: vector 0")
    z = z / nz
    if y_hint is None:
        y_hint = (0.0, 1.0, 0.0) if abs(z[1]) < 0.9 else (1.0, 0.0, 0.0)
    h = np.asarray(_vec3(y_hint, "y_hint"), float)
    y = h - (h @ z) * z
    ny = float(np.linalg.norm(y))
    if ny <= 1e-9:
        raise _fail("y_hint song song trục implant")
    y = y / ny
    x = np.cross(y, z)
    x = x / np.linalg.norm(x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, p
    return m


def _mat4(x: Any, name: str) -> Tuple[Tuple[float, ...], ...]:
    try:
        rows = [list(r) for r in x]
    except TypeError as exc:
        raise _fail(f"{name}: cần 4x4") from exc
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise _fail(f"{name}: cần 4x4")
    return tuple(tuple(_num(v, name) for v in r) for r in rows)


def _check_implant(im: NavImplant, tol: NavTolerances) -> None:
    p = np.asarray(im.platform_lps, float)
    a = np.asarray(im.apex_lps, float)
    z = np.asarray(im.axis_lps, float)
    d = a - p
    n = float(np.linalg.norm(d))
    if n <= 1e-9:
        raise _fail(f"implant {im.id}: platform trùng apex")
    if abs(float(np.linalg.norm(z)) - 1.0) > tol.axis:
        raise _fail(f"implant {im.id}: axis không đơn vị")
    if float(np.max(np.abs(z - d / n))) > tol.axis:
        raise _fail(f"implant {im.id}: axis != chuẩn hóa(apex - platform)")
    if abs(im.length_mm - n) > tol.length_mm:
        raise _fail(f"implant {im.id}: length_mm {im.length_mm} != |apex - platform| {n}")
    m = np.asarray(im.matrix_4x4, float)
    if not np.allclose(m[3], [0, 0, 0, 1], atol=0.0, rtol=0.0):
        raise _fail(f"implant {im.id}: hàng cuối ma trận phải là (0,0,0,1)")
    R = m[:3, :3]
    if float(np.max(np.abs(R.T @ R - np.eye(3)))) > tol.ortho:
        raise _fail(f"implant {im.id}: ma trận không trực chuẩn")
    det = float(np.linalg.det(R))
    if abs(det - 1.0) > tol.ortho:
        raise _fail(f"implant {im.id}: det = {det!r} != +1 (phản chiếu hoặc scale)")
    cx, cy, cz = R[:, 0], R[:, 1], R[:, 2]
    if float(np.max(np.abs(cx - np.cross(cy, cz)))) > tol.ortho:
        raise _fail(f"implant {im.id}: x != y × z")
    if float(np.max(np.abs(cz - z))) > tol.ortho:
        raise _fail(f"implant {im.id}: cột z != axis")
    if float(np.max(np.abs(m[:3, 3] - p))) > tol.translation_mm:
        raise _fail(f"implant {im.id}: tịnh tiến != platform")
    if im.sleeve is not None and not im.sleeve["outer_diameter_mm"] > im.sleeve["inner_diameter_mm"]:
        raise _fail(f"implant {im.id}: sleeve outer_diameter_mm phải > inner_diameter_mm")
    try:
        frames.assert_rigid(m, name=f"implant {im.id}")
    except frames.FrameError as exc:
        raise _fail(str(exc)) from exc


def _opt_dict(x: Any, keys: set, name: str, required: Sequence[str]) -> Optional[Dict[str, float]]:
    if x is None:
        return None
    if not isinstance(x, dict):
        raise _fail(f"{name}: cần object")
    extra = set(x) - keys
    if extra:
        raise _fail(f"{name}: khóa lạ {sorted(extra)}")
    for k in required:
        if k not in x:
            raise _fail(f"{name}: thiếu {k}")
    out = {}
    for k in sorted(x):
        out[k] = _num(x[k], f"{name}.{k}", positive=True)
    return out


# ------------------------------------------------------------------ build / export


def make_implant(*, id: str, fdi: int, platform_lps: Any, apex_lps: Any, diameter_mm: float,
                 length_mm: Optional[float] = None, manufacturer: Optional[str] = None, model: Optional[str] = None,
                 drill: Optional[Dict[str, float]] = None, sleeve: Optional[Dict[str, float]] = None,
                 y_hint: Any = None, tol: NavTolerances = NavTolerances()) -> NavImplant:
    """Tạo ``NavImplant`` nhất quán từ platform/apex (axis, ma trận, length suy ra). ``length_mm`` nếu cho phải khớp."""
    p = _vec3(platform_lps, "platform_lps")
    a = _vec3(apex_lps, "apex_lps")
    d = np.asarray(a) - np.asarray(p)
    n = float(np.linalg.norm(d))
    if n <= 1e-9:
        raise _fail("platform trùng apex")
    axis = d / n
    ln = n if length_mm is None else _num(length_mm, "length_mm", positive=True)
    m = implant_matrix(p, axis, y_hint)
    im = NavImplant(
        id=_str(id, "id"), fdi=validate_fdi(fdi), platform_lps=p, apex_lps=a,
        axis_lps=(float(axis[0]), float(axis[1]), float(axis[2])),
        matrix_4x4=tuple(tuple(float(v) for v in r) for r in m),
        length_mm=ln, diameter_mm=_num(diameter_mm, "diameter_mm", positive=True),
        manufacturer=None if manufacturer is None else _str(manufacturer, "manufacturer"),
        model=None if model is None else _str(model, "model"),
        drill=_opt_dict(drill, _DRILL_KEYS, "drill", ("diameter_mm",)),
        sleeve=_opt_dict(sleeve, _SLEEVE_KEYS, "sleeve", ("inner_diameter_mm", "outer_diameter_mm", "height_mm")),
    )
    _check_implant(im, tol)
    return im


def make_image(*, volume_sha256: str, modality: Optional[str] = None, shape_ijk: Any = None, spacing_mm: Any = None,
               origin_lps_mm: Any = None, direction_lps: Any = None) -> NavImage:
    if not isinstance(volume_sha256, str) or not _SHA_RE.match(volume_sha256):
        raise _fail("volume_sha256: cần 64 ký tự hex thường")
    shp = None
    if shape_ijk is not None:
        s = list(shape_ijk)
        if len(s) != 3 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0
                              for v in s):
            raise _fail("shape_ijk: cần 3 số nguyên dương")
        shp = (int(s[0]), int(s[1]), int(s[2]))
    sp = None if spacing_mm is None else _vec3(spacing_mm, "spacing_mm")
    if sp is not None and min(sp) <= 0:
        raise _fail("spacing_mm: phải > 0")
    org = None if origin_lps_mm is None else _vec3(origin_lps_mm, "origin_lps_mm")
    dirm = None
    if direction_lps is not None:
        rows = [list(r) for r in direction_lps]
        if len(rows) != 3 or any(len(r) != 3 for r in rows):
            raise _fail("direction_lps: cần 3x3")
        dirm = tuple(tuple(_num(v, "direction_lps") for v in r) for r in rows)
        D = np.asarray(dirm)
        if float(np.max(np.abs(D.T @ D - np.eye(3)))) > 1e-6 or abs(float(np.linalg.det(D)) - 1.0) > 1e-6:
            raise _fail("direction_lps: không phải ma trận xoay (trực chuẩn, det +1)")
    return NavImage(volume_sha256, None if modality is None else _str(modality, "modality"), shp, sp, org, dirm)


def make_plan(image: NavImage, implants: Sequence[NavImplant], *, source: Optional[str] = None,
              created_utc: Optional[str] = None, generator_version: str = SCHEMA_VERSION,
              tol: NavTolerances = NavTolerances()) -> NavPlan:
    prov = {"generator": GENERATOR, "generator_version": _str(generator_version, "generator_version"),
            "created_utc": None if created_utc is None else _str(created_utc, "created_utc"),
            "source": None if source is None else _str(source, "source"), "approval": "not_approved"}
    plan = NavPlan(image, tuple(implants), prov)
    _check_plan(plan, tol)
    return plan


def _check_plan(plan: NavPlan, tol: NavTolerances) -> None:
    if not isinstance(plan.image, NavImage) or not _SHA_RE.match(plan.image.volume_sha256):
        raise _fail("image: thiếu hash thể tích hợp lệ")
    if len(plan.implants) == 0:
        raise _fail("implants: rỗng")
    ids, fdis = set(), set()
    for im in plan.implants:
        _check_implant(im, tol)
        validate_fdi(im.fdi)
        if im.id in ids:
            raise _fail(f"trùng id {im.id}")
        if im.fdi in fdis:
            raise _fail(f"trùng FDI {im.fdi}")
        ids.add(im.id)
        fdis.add(im.fdi)
    if plan.provenance.get("approval") != "not_approved":
        raise _fail("provenance.approval phải là 'not_approved' (AI không duyệt)")


def _f(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_f(x) for x in v]
    return v


def plan_to_dict(plan: NavPlan) -> Dict[str, Any]:
    im = plan.image
    img = {"modality": im.modality, "volume_sha256": im.volume_sha256, "shape_ijk": _f(im.shape_ijk),
           "spacing_mm": _f(im.spacing_mm), "origin_lps_mm": _f(im.origin_lps_mm),
           "direction_lps": _f(im.direction_lps)}
    imps = []
    for i in plan.implants:
        imps.append({"id": i.id, "fdi": i.fdi, "platform_lps": _f(i.platform_lps), "apex_lps": _f(i.apex_lps),
                     "axis_lps": _f(i.axis_lps), "matrix_4x4": _f(i.matrix_4x4), "length_mm": i.length_mm,
                     "diameter_mm": i.diameter_mm, "manufacturer": i.manufacturer, "model": i.model,
                     "drill": None if i.drill is None else dict(sorted(i.drill.items())),
                     "sleeve": None if i.sleeve is None else dict(sorted(i.sleeve.items()))})
    return {"schema": SCHEMA_NAME, "schema_version": SCHEMA_VERSION, "label": RESEARCH_LABEL,
            "coordinate_system": COORDINATE_SYSTEM, "unit": UNIT, "handedness": "right", "image": img,
            "implants": imps, "provenance": {k: plan.provenance[k] for k in sorted(plan.provenance)}}


def dumps(plan: NavPlan, *, tol: NavTolerances = NavTolerances()) -> str:
    """Tuần tự hóa tất định (thứ tự khóa cố định, float64 repr khứ hồi chính xác). Kiểm nhất quán trước khi ghi."""
    _check_plan(plan, tol)
    try:
        text = json.dumps(plan_to_dict(plan), indent=2, allow_nan=False) + "\n"
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise _fail(f"không tuần tự hóa được: {exc}") from exc
    loads(text, tol=tol)   # cùng kiểm tra như khi đọc (image, drill, sleeve, kiểu dữ liệu): không ghi thứ đọc không lọt
    return text


def write_nav_plan(path: "str | Path", plan: NavPlan, *, tol: NavTolerances = NavTolerances()) -> int:
    text = dumps(plan, tol=tol)
    data = text.encode("utf-8")
    Path(path).write_bytes(data)
    return len(data)


# ------------------------------------------------------------------ read


def _no_const(tok: str) -> Any:
    raise _fail(f"JSON chứa hằng không hợp lệ {tok}")


def _no_dup(pairs: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise _fail(f"khóa JSON trùng {k!r}")
        d[k] = v
    return d


def _max_depth(text: str) -> int:
    depth = best = 0
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
            best = max(best, depth)
        elif ch in "]}":
            depth -= 1
    return best


def loads(text: "str | bytes", *, tol: NavTolerances = NavTolerances(), max_bytes: int = 8_000_000,
          max_depth: int = 16) -> NavPlan:
    """Đọc + kiểm. ``max_bytes``/``max_depth`` giới hạn kích thước và độ sâu lồng (chống tài nguyên cạn)."""
    if isinstance(text, bytes):
        try:
            text = text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _fail("không phải UTF-8") from exc
    if not isinstance(text, str):
        raise _fail("cần str/bytes")
    if len(text) > max_bytes:
        raise _fail(f"JSON lớn hơn {max_bytes} ký tự")
    if _max_depth(text) > max_depth:
        raise _fail(f"JSON lồng sâu hơn {max_depth}")
    try:
        d = json.loads(text, parse_constant=_no_const, object_pairs_hook=_no_dup)
    except NavExportError:
        raise
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise _fail(f"JSON hỏng: {exc}") from exc
    if not isinstance(d, dict):
        raise _fail("gốc phải là object")
    extra = set(d) - _TOP_KEYS
    miss = _TOP_KEYS - set(d)
    if extra or miss:
        raise _fail(f"khóa gốc lạ {sorted(extra)} / thiếu {sorted(miss)}")
    if d["schema"] != SCHEMA_NAME:
        raise _fail(f"schema {d['schema']!r} != {SCHEMA_NAME!r}")
    if d["schema_version"] != SCHEMA_VERSION:
        raise _fail(f"schema_version {d['schema_version']!r} không được hỗ trợ (chỉ {SCHEMA_VERSION})")
    if d["label"] != RESEARCH_LABEL:
        raise _fail("thiếu nhãn RESEARCH ONLY")
    if d["coordinate_system"] != COORDINATE_SYSTEM:
        raise _fail(f"hệ tọa độ {d['coordinate_system']!r} != {COORDINATE_SYSTEM!r}")
    if d["unit"] != UNIT:
        raise _fail(f"đơn vị {d['unit']!r} != {UNIT!r}")
    if d["handedness"] != "right":
        raise _fail("handedness phải là 'right'")
    img = d["image"]
    if not isinstance(img, dict) or set(img) - _IMAGE_KEYS or "volume_sha256" not in img:
        raise _fail("image: khóa lạ hoặc thiếu volume_sha256")
    image = make_image(**{k: img.get(k) for k in _IMAGE_KEYS})
    prov = d["provenance"]
    if not isinstance(prov, dict) or set(prov) != _PROV_KEYS:
        raise _fail("provenance: khóa sai")
    if prov["generator"] is None or not isinstance(prov["generator"], str):
        raise _fail("provenance.generator")
    for k in ("generator_version",):
        _str(prov[k], f"provenance.{k}")
    for k in ("created_utc", "source"):
        if prov[k] is not None:
            _str(prov[k], f"provenance.{k}")
    _str(prov["generator"], "provenance.generator")
    if prov["approval"] != "not_approved":
        raise _fail("provenance.approval phải là 'not_approved'")
    raw = d["implants"]
    if not isinstance(raw, list) or not raw:
        raise _fail("implants: cần danh sách không rỗng")
    imps: List[NavImplant] = []
    for r in raw:
        if not isinstance(r, dict) or set(r) != _IMPLANT_KEYS:
            raise _fail("implant: khóa sai")
        imps.append(NavImplant(
            id=_str(r["id"], "id"), fdi=validate_fdi(r["fdi"]),
            platform_lps=_vec3(r["platform_lps"], "platform_lps"), apex_lps=_vec3(r["apex_lps"], "apex_lps"),
            axis_lps=_vec3(r["axis_lps"], "axis_lps"), matrix_4x4=_mat4(r["matrix_4x4"], "matrix_4x4"),
            length_mm=_num(r["length_mm"], "length_mm", positive=True),
            diameter_mm=_num(r["diameter_mm"], "diameter_mm", positive=True),
            manufacturer=None if r["manufacturer"] is None else _str(r["manufacturer"], "manufacturer"),
            model=None if r["model"] is None else _str(r["model"], "model"),
            drill=_opt_dict(r["drill"], _DRILL_KEYS, "drill", ("diameter_mm",)),
            sleeve=_opt_dict(r["sleeve"], _SLEEVE_KEYS, "sleeve",
                             ("inner_diameter_mm", "outer_diameter_mm", "height_mm")),
        ))
    plan = NavPlan(image, tuple(imps), dict(prov))
    _check_plan(plan, tol)
    return plan


def read_nav_plan(path: "str | Path", *, tol: NavTolerances = NavTolerances(), max_bytes: int = 8_000_000,
                  max_depth: int = 16) -> NavPlan:
    try:
        if Path(path).stat().st_size > max_bytes * 4:
            raise _fail("file quá lớn")
        data = Path(path).read_bytes()
    except OSError as exc:
        raise _fail(f"không đọc được file: {exc}") from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _fail("file không phải UTF-8") from exc
    return loads(text, tol=tol, max_bytes=max_bytes, max_depth=max_depth)

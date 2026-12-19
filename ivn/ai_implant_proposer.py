"""S3-AI-4: Prosthetic-Driven & Hazard-Aware AI Implant Auto-Proposer.

Kien truc: ``AI de xuat -> Loi toan hoc kiem dinh -> Bac si quyet dinh``.

NGUYEN TAC AN TOAN:
- He toa do duy nhat: ``CBCT_LPS`` (mm). Khong doi dau LPS <-> RAS tai day.
- Tai su dung kieu du lieu va ham hinh hoc chuan cua repo:
  - ``ivn.decision.model.ImplantPlan``
  - ``ivn.catalog.CatalogItem``
  - ``ivn.knowledge.corrections.angle_deg``
  - ``ivn.canal._segment_to_segments_distance_mm``
  - ``ivn.multi_implant._frustum_sd_local``, ``_solid_mesh_distance_mm``, ``ImplantSolid``
  - ``ivn.bone_quality.reject_quantitative_density``
- Tuan thu nghiem ngat F06: khong dung mat do xuong dinh luong CBCT (HU, Misch, Lekholm-Zarb, GV).
- Bat bien voi phep bien doi cung SE(3): toan bo uoc luong song ham, sinh ung vien, tinh chinh,
  loc cong cung va xep hang deu chay trong he truc truc chuan cuc bo ``(m_hat, b_hat, a_hat)``
  dat tai ``site_center_lps`` (``b_hat`` duoc dinh huong theo ``buccal_dir_lps`` khi duoc cung cap).
- Fail-closed o cong kiem dinh toan hoc: moi ung vien vi pham khoang cach an toan toi ong than
  kinh rang duoi, san xoang ham tren (tru khi co co ``allow_sinus_lift=True``), chan rang ke can,
  hoac do day thanh xuong ngoai-trong deu bi danh dau ``BLOCKED`` va khong bao gio duoc dua vao
  danh sach de xuat ``candidates``.
- Khong thay doi ``ReviewGraph``, khong tu duyet (``review_status="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``approval_implied=False``).
- Tuong thich Python 3.9+, chi dung thu vien chuan + numpy + scipy; khong import qt/slicer.
- RESEARCH ONLY: chi ho tro lap ke hoach duoi giam sat cua chuyen gia, khong dung dieu tri that.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields as dc_fields
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.canal import _segment_to_segments_distance_mm
from ivn.catalog import CatalogItem
from ivn.decision.model import ImplantPlan
from ivn.knowledge.corrections import angle_deg
from ivn.multi_implant import ImplantSolid, _frustum_sd_local, _solid_mesh_distance_mm
from ivn.phi_f06_guard import has_explicit_phi_text

FRAME = "CBCT_LPS"
VALID_JAW_VALUES: Tuple[str, ...] = ("lower", "upper")
VALID_STATUS_VALUES: Tuple[str, ...] = ("ESTIMATED", "NO_SAFE_CANDIDATE", "UNKNOWN")
VALID_CANDIDATE_STATUSES: Tuple[str, ...] = ("SAFE_ESTIMATED", "BLOCKED")
VALID_SINUS_LIFT_TYPES: Tuple[str, ...] = ("sinus_lift_crestal", "sinus_lift_lateral")

UPPER_FDI = frozenset(list(range(11, 19)) + list(range(21, 29)))
LOWER_FDI = frozenset(list(range(31, 39)) + list(range(41, 49)))

# Mac dinh ky thuat co gan nhan nguon ro rang — bac si phai xac nhan truoc khi duyet.
# Doi chieu voi config/presets/{planning_vns,canal,sinus}_bsr_observed.json:
# - canal: 2.0 mm (CImplantValidator, R-11 §6 / R-14 §3.4 / R-16 §2)
# - adjacent root: 1.5 mm (CImplantValidator guide-tube tol / dentistry-implant-planner)
# - sinus: 1.0 mm (OSS Dental-CBCT-Viewer guideValidate.ts; R-08 §1 xac nhan BSR khong co thuat toan xoang)
# - angle_soft_deg: 15.0 deg (CImplantValidator, R-11 §6 / R-14 §3.4)
# - canal_bsr_observed.json radius_mm = 1.25 mm (vi du huong dan BSR tr.76; truyen qua bsr_observed_proposer_config)
_PRESET_DIR = Path(__file__).resolve().parents[1] / "config" / "presets"


def load_proposer_bsr_presets(preset_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load canonical VNS, canal, and sinus preset values from ``config/presets/``.

    Fail-closed on missing files or invalid provenance. Preserves ``sinus_bsr_observed.json``
    as ``preset_source="ivn_synthetic_check"`` (R-08 §1 confirmed BSR has zero sinus algorithms).
    """
    base = _PRESET_DIR if preset_dir is None else Path(preset_dir)
    try:
        vns_data = json.loads((base / "planning_vns_bsr_observed.json").read_text(encoding="utf-8"))
        canal_data = json.loads((base / "canal_bsr_observed.json").read_text(encoding="utf-8"))
        sinus_data = json.loads((base / "sinus_bsr_observed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AIProposerError(f"khong doc duoc preset BSR cho proposer: {exc}") from exc

    if (
        not isinstance(vns_data, dict)
        or vns_data.get("preset_source") != "bsr_observed"
        or vns_data.get("requires_doctor_confirmation") is not True
    ):
        raise AIProposerError("planning_vns_bsr_observed.json: thieu nhan bsr_observed hoac requires_doctor_confirmation")
    if (
        not isinstance(canal_data, dict)
        or canal_data.get("preset_source") != "bsr_observed"
        or canal_data.get("requires_doctor_confirmation") is not True
    ):
        raise AIProposerError("canal_bsr_observed.json: thieu nhan bsr_observed hoac requires_doctor_confirmation")
    if (
        not isinstance(sinus_data, dict)
        or sinus_data.get("preset_source") not in ("ivn_synthetic_check", "bsr_observed")
        or sinus_data.get("requires_doctor_confirmation") is not True
    ):
        raise AIProposerError("sinus_bsr_observed.json: nhan nguon khong hop le")

    vvals = vns_data["values"]
    return {
        "vns_preset_source": str(vns_data["preset_source"]),
        "vns_kmax": int(vvals["vns.kmax"]["value"]),
        "vns_max_stall_rounds": int(vvals["vns.max_stall_rounds"]["value"]),
        "vns_epsilon": float(vvals["vns.epsilon"]["value"]),
        "vns_pos_large_mm": float(vvals["vns.pos_large_mm"]["value"]),
        "vns_pos_small_mm": float(vvals["vns.pos_small_mm"]["value"]),
        "vns_ang_large_deg": float(vvals["vns.ang_large_deg"]["value"]),
        "vns_ang_small_deg": float(vvals["vns.ang_small_deg"]["value"]),
        "vns_shake_pos_mm": float(vvals["vns.shake_pos_mm"]["value"]),
        "vns_shake_ang_deg": float(vvals["vns.shake_ang_deg"]["value"]),
        "canal_preset_source": str(canal_data["preset_source"]),
        "canal_example_radius_mm": float(canal_data["radius_mm"]),
        "sinus_preset_source": str(sinus_data["preset_source"]),
        "sinus_error_budget_mm": float(sinus_data["error_budget_mm"]),
        "requires_doctor_confirmation": True,
    }


_PROPOSER_BSR_PRESETS = load_proposer_bsr_presets()
DEFAULT_MIN_CANAL_MM = 2.0
DEFAULT_MIN_SINUS_MM = 1.0
DEFAULT_MIN_ROOT_MM = 1.5
DEFAULT_MIN_BONE_WALL_MM = 1.0
DEFAULT_ANGLE_SOFT_DEG = 15.0
DEFAULT_ANGLE_STEEP_DEG = 25.0
DEFAULT_TOP_K = 3
DEFAULT_BSR_CANAL_RADIUS_MM = float(_PROPOSER_BSR_PRESETS["canal_example_radius_mm"])
THRESHOLD_SOURCE_LABEL = "ivn_proposer_default_requires_doctor_confirmation"
BSR_THRESHOLD_SOURCE_LABEL = "bsr_observed_preset_requires_doctor_confirmation"


def bsr_observed_proposer_config(**overrides: Any) -> "AIProposerConfig":
    """Build an ``AIProposerConfig`` seeded from ``canal_bsr_observed.json`` (radius 1.25 mm)."""
    presets = load_proposer_bsr_presets()
    kwargs: Dict[str, Any] = {
        "canal_radius_mm": float(presets["canal_example_radius_mm"]),
        "threshold_source": BSR_THRESHOLD_SOURCE_LABEL,
        "requires_doctor_confirmation": True,
    }
    kwargs.update(overrides)
    return AIProposerConfig(**kwargs)

_MAX_COORD_ABS_MM = 1.0e6
_MAX_SIZE_MM = 1.0e3
_MIN_VEC_NORM = 1.0e-9
_PARALLEL_TOL = 1.0e-6
_IMPROVE_TOL = 1.0e-9
_EXACT_INT_TYPES = (int, np.integer)
_EXACT_REAL_TYPES = (int, float, np.integer, np.floating)
_SCORE_WEIGHTS: Dict[str, float] = {
    "bone_centering": 0.35,
    "prosthetic_alignment": 0.30,
    "root_clearance": 0.15,
    "hazard_apical": 0.15,
    "depth_and_length": 0.05,
}
_FORBIDDEN_F06_FALLBACK_RE = re.compile(
    r"(?:\bhounsfield\b|\bmisch\b|\blekholm\b|\bzarb\b|\bbmd\b|\bcort(?:ical|ex)?\b|"
    r"\bdensity\b|\bhu\b|\bgv\b|\bd[1-5]\b|mat\s*do|do\s*xam|gia\s*tri\s*xam)",
    re.IGNORECASE,
)


class AIProposerError(ValueError):
    """Loi fail-closed khi dau vao, cau hinh hoac hinh hoc cua AI Auto-Proposer khong hop le."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise AIProposerError(f"{name}: phai la bool thuan")
    return value


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, _EXACT_REAL_TYPES):
        raise AIProposerError(f"{name}: phai la so thuc huu han (khong nhan bool)")
    try:
        fv = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise AIProposerError(f"{name}: gia tri so khong hop le") from exc
    if not math.isfinite(fv):
        raise AIProposerError(f"{name}: phai huu han (khong nhan NaN hoac Inf)")
    if strictly_positive and fv <= 0.0:
        raise AIProposerError(f"{name}: phai > 0")
    if min_value is not None and fv < min_value:
        raise AIProposerError(f"{name}: phai >= {min_value}")
    if max_value is not None and fv > max_value:
        raise AIProposerError(f"{name}: phai <= {max_value}")
    return 0.0 if fv == 0.0 else fv


def _require_pos_int(value: Any, name: str, *, min_value: int = 1, max_value: Optional[int] = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, _EXACT_INT_TYPES):
        raise AIProposerError(f"{name}: phai la so nguyen thuan (khong nhan bool)")
    iv = int(value)
    if iv < min_value:
        raise AIProposerError(f"{name}: phai >= {min_value}")
    if max_value is not None and iv > max_value:
        raise AIProposerError(f"{name}: phai <= {max_value}")
    return iv


def _reject_bool_tree(obj: Any, name: str, depth: int = 0) -> None:
    if depth > 6:
        raise AIProposerError(f"{name}: cau truc du lieu long qua sau")
    if isinstance(obj, (bool, np.bool_)):
        raise AIProposerError(f"{name}: khong chap nhan gia tri bool")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool) or obj.dtype.kind == "b" or np.iscomplexobj(obj):
            raise AIProposerError(f"{name}: khong chap nhan mang bool hoac so phuc")
        if obj.dtype == object:
            for item in obj.flat:
                _reject_bool_tree(item, name, depth + 1)
        return
    if isinstance(obj, (str, bytes, bytearray, Mapping)):
        raise AIProposerError(f"{name}: khong nhan chuoi hoac dict")
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_bool_tree(item, name, depth + 1)
    elif hasattr(obj, "__iter__"):
        raise AIProposerError(f"{name}: can sequence hoac ndarray 3 chieu")


def _as_vec3(value: Any, name: str, *, check_coord_bound: bool = True) -> np.ndarray:
    _reject_bool_tree(value, name)
    if not isinstance(value, (np.ndarray, list, tuple)):
        raise AIProposerError(f"{name}: can vector 3 phan tu")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AIProposerError(f"{name}: khong chuyen duoc sang float64") from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise AIProposerError(f"{name}: phai co shape (3,) va huu han")
    if check_coord_bound and float(np.max(np.abs(arr))) > _MAX_COORD_ABS_MM:
        raise AIProposerError(f"{name}: toa do vuot gioi han an toan so hoc")
    return arr.copy()


def _as_unit_vec3(value: Any, name: str) -> np.ndarray:
    v = _as_vec3(value, name, check_coord_bound=False)
    max_abs = float(np.max(np.abs(v)))
    if not math.isfinite(max_abs) or max_abs <= _MIN_VEC_NORM:
        raise AIProposerError(f"{name}: vector suy bien (do dai gan 0)")
    scaled = v / max_abs
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm) or norm <= _MIN_VEC_NORM:
        raise AIProposerError(f"{name}: vector suy bien")
    unit = scaled / norm
    if not np.all(np.isfinite(unit)):
        raise AIProposerError(f"{name}: vector don vi khong huu han")
    return unit


def _as_points_nx3(
    value: Any,
    name: str,
    *,
    allow_empty: bool = False,
    min_points: int = 1,
) -> np.ndarray:
    _reject_bool_tree(value, name)
    if not isinstance(value, (np.ndarray, list, tuple)):
        raise AIProposerError(f"{name}: can mang diem shape (N, 3)")
    if isinstance(value, (list, tuple)) and len(value) == 0:
        if allow_empty:
            return np.empty((0, 3), dtype=np.float64)
        raise AIProposerError(f"{name}: danh sach diem rong")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AIProposerError(f"{name}: khong chuyen duoc sang mang diem float64") from exc
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise AIProposerError(f"{name}: phai co shape (N, 3)")
    if arr.shape[0] == 0:
        if allow_empty:
            return arr.copy()
        raise AIProposerError(f"{name}: mang diem rong")
    if arr.shape[0] < min_points and not allow_empty:
        raise AIProposerError(f"{name}: can toi thieu {min_points} diem")
    if not np.all(np.isfinite(arr)):
        raise AIProposerError(f"{name}: chua gia tri NaN hoac Inf")
    if float(np.max(np.abs(arr))) > _MAX_COORD_ABS_MM:
        raise AIProposerError(f"{name}: toa do vuot gioi han an toan so hoc")
    return arr.copy()


def _as_mesh(mesh: Any, name: str) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]:
    if not isinstance(mesh, (tuple, list)) or len(mesh) != 2:
        raise AIProposerError(f"{name}: phai la cap (vertices, faces)")
    verts = _as_points_nx3(mesh[0], f"{name}.vertices", allow_empty=False, min_points=3)
    raw_faces = mesh[1]
    _reject_bool_tree(raw_faces, f"{name}.faces")
    if not isinstance(raw_faces, (np.ndarray, list, tuple)):
        raise AIProposerError(f"{name}.faces: phai la mang chi so (M, 3)")
    raw_arr = np.asarray(raw_faces)
    if raw_arr.ndim != 2 or raw_arr.shape[1] != 3 or raw_arr.shape[0] < 1:
        raise AIProposerError(f"{name}.faces: phai co shape (M, 3) voi M >= 1")
    if raw_arr.dtype == np.dtype(bool) or raw_arr.dtype.kind not in "iu":
        raise AIProposerError(f"{name}.faces: chi so tam giac phai la so nguyen")
    faces = raw_arr.astype(np.int64, copy=True)
    nv = int(verts.shape[0])
    if int(faces.min()) < 0 or int(faces.max()) >= nv:
        raise AIProposerError(f"{name}.faces: chi so dinh vuot pham vi [0, {nv - 1}]")
    if (
        np.any(faces[:, 0] == faces[:, 1])
        or np.any(faces[:, 1] == faces[:, 2])
        or np.any(faces[:, 2] == faces[:, 0])
    ):
        raise AIProposerError(f"{name}.faces: tam giac chua dinh trung lap")
    # Kiem tra tam giac suy bien dien tich 0.
    e01 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e02 = verts[faces[:, 2]] - verts[faces[:, 0]]
    cr = np.cross(e01, e02)
    area2 = np.sum(cr * cr, axis=1)
    max_e2 = np.maximum(np.sum(e01 * e01, axis=1), np.sum(e02 * e02, axis=1))
    if not np.all(np.isfinite(area2)) or bool(np.any(area2 <= (1.0e-12 * max_e2) ** 2)):
        raise AIProposerError(f"{name}.faces: tam giac suy bien dien tich gan 0")
    closed_components = _detect_closed_components(verts, faces, nv, name)
    return verts, faces, closed_components


def _detect_closed_components(
    verts: np.ndarray,
    faces: np.ndarray,
    nv: int,
    name: str = "mesh",
) -> Tuple[np.ndarray, ...]:
    """Kiem tra da tap/dinh huong canh, tach thanh phan lien thong va tra cac thanh phan kin duong."""
    nf = int(faces.shape[0])
    d_edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    dkey = d_edges[:, 0] * nv + d_edges[:, 1]
    if np.unique(dkey).shape[0] != dkey.shape[0]:
        raise AIProposerError(f"{name}.faces: luoi khong da tap hoac dinh huong canh khong nhat quan")
    ukey = np.minimum(d_edges[:, 0], d_edges[:, 1]) * nv + np.maximum(d_edges[:, 0], d_edges[:, 1])
    _, u_counts = np.unique(ukey, return_counts=True)
    if bool(np.any(u_counts > 2)):
        raise AIProposerError(f"{name}.faces: canh khong da tap (>2 mat)")
    order = np.argsort(ukey, kind="mergesort")
    uk_sorted = ukey[order]
    parent = list(range(nf))

    def _find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    same = np.flatnonzero(uk_sorted[:-1] == uk_sorted[1:])
    for pos in same.tolist():
        fa = int(order[pos]) % nf
        fb = int(order[pos + 1]) % nf
        ra, rb = _find(fa), _find(fb)
        if ra != rb:
            parent[rb] = ra

    comp_map: Dict[int, List[int]] = {}
    for fi in range(nf):
        comp_map.setdefault(_find(fi), []).append(fi)

    closed: List[np.ndarray] = []
    for comp_idx in sorted(comp_map.keys()):
        fc = faces[comp_map[comp_idx]]
        dc = np.concatenate([fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]], axis=0)
        ukc = np.minimum(dc[:, 0], dc[:, 1]) * nv + np.maximum(dc[:, 0], dc[:, 1])
        if np.unique(ukc).shape[0] * 2 == dc.shape[0]:
            used_c = np.unique(fc)
            vc = verts - verts[used_c].mean(axis=0)
            vol = float(
                np.einsum("ij,ij->", vc[fc[:, 0]], np.cross(vc[fc[:, 1]], vc[fc[:, 2]])) / 6.0
            )
            if not math.isfinite(vol) or vol <= 0.0:
                raise AIProposerError(f"{name}.faces: luoi kin co the tich co dau <= 0 hoac khong huu han")
            closed.append(fc)
    return tuple(closed)


def _check_f06_text(text: str, field_name: str) -> str:
    if type(text) is not str:
        raise AIProposerError(f"{field_name}: phai la chuoi")
    if _FORBIDDEN_F06_FALLBACK_RE.search(text):
        raise AIProposerError(f"{field_name}: vi pham F06 (chua cum tu mat do xuong cam)")
    try:
        reject_quantitative_density(text, _path=field_name)
    except BoneQualityError as exc:
        raise AIProposerError(f"{field_name}: vi pham F06") from exc
    return text


def _check_clean_text(text: str, field_name: str) -> str:
    _check_f06_text(text, field_name)
    if has_explicit_phi_text(text):
        raise AIProposerError(f"{field_name}: chua thong tin dinh danh/PHI hoac duong dan cam")
    return text


def _check_clean_mapping(obj: Any, field_name: str, depth: int = 0) -> None:
    if depth > 6:
        raise AIProposerError(f"{field_name}: cau truc long qua sau")
    if type(obj) is dict:
        for k, v in obj.items():
            if type(k) is not str or not k.strip():
                raise AIProposerError(f"{field_name}: khoa phai la chuoi khong rong")
            _check_clean_text(k, f"{field_name}.key")
            _check_clean_mapping(v, f"{field_name}.{k}", depth + 1)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _check_clean_mapping(item, f"{field_name}[{idx}]", depth + 1)
    elif type(obj) is str:
        _check_clean_text(obj, field_name)
    elif obj is None or type(obj) is bool or type(obj) is int:
        return
    elif type(obj) is float:
        if not math.isfinite(obj):
            raise AIProposerError(f"{field_name}: gia tri so khong huu han")
    elif isinstance(obj, (np.bool_, np.integer)):
        return
    elif isinstance(obj, np.floating):
        if not math.isfinite(float(obj)):
            raise AIProposerError(f"{field_name}: gia tri so khong huu han")
    else:
        raise AIProposerError(f"{field_name}: kieu gia tri khong duoc phep ({type(obj).__name__})")


def _validate_jaw_and_fdi(jaw: Any, site_fdi: Any) -> Tuple[str, int]:
    if type(jaw) is not str or jaw not in VALID_JAW_VALUES:
        raise AIProposerError("jaw: phai la 'lower' hoac 'upper'")
    fdi = _require_pos_int(site_fdi, "site_fdi", min_value=11, max_value=48)
    if jaw == "upper" and fdi not in UPPER_FDI:
        raise AIProposerError(f"site_fdi={fdi} khong thuoc ham tren (upper)")
    if jaw == "lower" and fdi not in LOWER_FDI:
        raise AIProposerError(f"site_fdi={fdi} khong thuoc ham duoi (lower)")
    return jaw, fdi


def _json_safe(obj: Any) -> Any:
    if obj is None or type(obj) in (bool, int, str):
        return obj
    if type(obj) is float:
        if not math.isfinite(obj):
            raise AIProposerError("du lieu xuat chua so khong huu han")
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        fv = float(obj)
        if not math.isfinite(fv):
            raise AIProposerError("du lieu xuat chua so khong huu han")
        return fv
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    raise AIProposerError(f"khong tuan tu hoa duoc kieu {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AIProposerConfig:
    """Cau hinh tham so cho AI Implant Auto-Proposer (moi nguong deu phai duoc bac si xac nhan)."""

    min_canal_mm: float = DEFAULT_MIN_CANAL_MM
    min_sinus_mm: float = DEFAULT_MIN_SINUS_MM
    min_root_mm: float = DEFAULT_MIN_ROOT_MM
    min_bone_wall_mm: float = DEFAULT_MIN_BONE_WALL_MM
    canal_radius_mm: float = 0.0
    allow_sinus_lift: bool = False
    sinus_lift_type: str = "sinus_lift_crestal"
    angle_soft_deg: float = DEFAULT_ANGLE_SOFT_DEG
    angle_steep_deg: float = DEFAULT_ANGLE_STEEP_DEG
    max_tilt_deg: float = 25.0
    top_k: int = DEFAULT_TOP_K
    crest_subcrestal_mm: float = 0.0
    max_platform_offset_mm: float = 2.0
    max_depth_shift_mm: float = 2.0
    grid_bl_steps: int = 5
    grid_md_steps: int = 3
    grid_tilt_deg_options: Tuple[float, ...] = (0.0, 10.0, 20.0)
    grid_azimuth_steps: int = 4
    refine_max_iter: int = 60
    min_bone_surface_points: int = 8
    threshold_source: str = THRESHOLD_SOURCE_LABEL
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_canal_mm", _require_finite_float(self.min_canal_mm, "min_canal_mm", min_value=0.0))
        object.__setattr__(self, "min_sinus_mm", _require_finite_float(self.min_sinus_mm, "min_sinus_mm", min_value=0.0))
        object.__setattr__(self, "min_root_mm", _require_finite_float(self.min_root_mm, "min_root_mm", min_value=0.0))
        object.__setattr__(
            self, "min_bone_wall_mm", _require_finite_float(self.min_bone_wall_mm, "min_bone_wall_mm", min_value=0.0)
        )
        object.__setattr__(
            self, "canal_radius_mm", _require_finite_float(self.canal_radius_mm, "canal_radius_mm", min_value=0.0)
        )
        _require_bool(self.allow_sinus_lift, "allow_sinus_lift")
        if type(self.sinus_lift_type) is not str or self.sinus_lift_type not in VALID_SINUS_LIFT_TYPES:
            raise AIProposerError(f"sinus_lift_type: phai thuoc {VALID_SINUS_LIFT_TYPES}")
        soft = _require_finite_float(self.angle_soft_deg, "angle_soft_deg", min_value=0.0, max_value=80.0)
        steep = _require_finite_float(self.angle_steep_deg, "angle_steep_deg", min_value=0.0, max_value=85.0)
        if steep < soft:
            raise AIProposerError("angle_steep_deg phai >= angle_soft_deg")
        object.__setattr__(self, "angle_soft_deg", soft)
        object.__setattr__(self, "angle_steep_deg", steep)
        max_tilt = _require_finite_float(self.max_tilt_deg, "max_tilt_deg", min_value=0.0, max_value=60.0)
        object.__setattr__(self, "max_tilt_deg", max_tilt)
        object.__setattr__(self, "top_k", _require_pos_int(self.top_k, "top_k", min_value=1, max_value=20))
        object.__setattr__(
            self,
            "crest_subcrestal_mm",
            _require_finite_float(self.crest_subcrestal_mm, "crest_subcrestal_mm", min_value=0.0, max_value=10.0),
        )
        object.__setattr__(
            self,
            "max_platform_offset_mm",
            _require_finite_float(
                self.max_platform_offset_mm, "max_platform_offset_mm", min_value=0.0, max_value=10.0
            ),
        )
        object.__setattr__(
            self,
            "max_depth_shift_mm",
            _require_finite_float(self.max_depth_shift_mm, "max_depth_shift_mm", min_value=0.0, max_value=10.0),
        )
        object.__setattr__(
            self, "grid_bl_steps", _require_pos_int(self.grid_bl_steps, "grid_bl_steps", min_value=1, max_value=21)
        )
        object.__setattr__(
            self, "grid_md_steps", _require_pos_int(self.grid_md_steps, "grid_md_steps", min_value=1, max_value=21)
        )
        if not isinstance(self.grid_tilt_deg_options, (tuple, list)) or len(self.grid_tilt_deg_options) == 0:
            raise AIProposerError("grid_tilt_deg_options phai la tuple khong rong")
        tilts = tuple(
            _require_finite_float(x, "grid_tilt_deg_options", min_value=0.0, max_value=max_tilt)
            for x in self.grid_tilt_deg_options
        )
        if 0.0 not in tilts:
            tilts = (0.0,) + tilts
        object.__setattr__(self, "grid_tilt_deg_options", tuple(sorted(set(tilts))))
        object.__setattr__(
            self,
            "grid_azimuth_steps",
            _require_pos_int(self.grid_azimuth_steps, "grid_azimuth_steps", min_value=4, max_value=36),
        )
        object.__setattr__(
            self,
            "refine_max_iter",
            _require_pos_int(self.refine_max_iter, "refine_max_iter", min_value=1, max_value=500),
        )
        object.__setattr__(
            self,
            "min_bone_surface_points",
            _require_pos_int(self.min_bone_surface_points, "min_bone_surface_points", min_value=2, max_value=1000),
        )
        if type(self.threshold_source) is not str or not self.threshold_source.strip():
            raise AIProposerError("threshold_source phai la chuoi khong rong")
        _check_clean_text(self.threshold_source, "threshold_source")
        if _require_bool(self.requires_doctor_confirmation, "requires_doctor_confirmation") is not True:
            raise AIProposerError("requires_doctor_confirmation bat buoc la True")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_canal_mm": self.min_canal_mm,
            "min_sinus_mm": self.min_sinus_mm,
            "min_root_mm": self.min_root_mm,
            "min_bone_wall_mm": self.min_bone_wall_mm,
            "canal_radius_mm": self.canal_radius_mm,
            "allow_sinus_lift": self.allow_sinus_lift,
            "sinus_lift_type": self.sinus_lift_type,
            "angle_soft_deg": self.angle_soft_deg,
            "angle_steep_deg": self.angle_steep_deg,
            "max_tilt_deg": self.max_tilt_deg,
            "top_k": self.top_k,
            "crest_subcrestal_mm": self.crest_subcrestal_mm,
            "max_platform_offset_mm": self.max_platform_offset_mm,
            "max_depth_shift_mm": self.max_depth_shift_mm,
            "threshold_source": self.threshold_source,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
        }


@dataclass(frozen=True)
class ImplantSizeOption:
    """Mot tuy chon kich thuoc implant do nguoi goi hoac catalog that cung cap (khong tu bia ma catalog)."""

    diameter_mm: float
    length_mm: float
    implant_kind: str = "unspecified"
    catalog_ref: Optional[str] = None
    apex_diameter_mm: Optional[float] = None

    def __post_init__(self) -> None:
        d = _require_finite_float(self.diameter_mm, "diameter_mm", strictly_positive=True, max_value=_MAX_SIZE_MM)
        ln = _require_finite_float(self.length_mm, "length_mm", strictly_positive=True, max_value=_MAX_SIZE_MM)
        if type(self.implant_kind) is not str or not self.implant_kind.strip():
            raise AIProposerError("implant_kind phai la chuoi khong rong")
        _check_clean_text(self.implant_kind, "implant_kind")
        if self.catalog_ref is not None:
            if type(self.catalog_ref) is not str or not self.catalog_ref.strip():
                raise AIProposerError("catalog_ref phai la chuoi khong rong hoac None")
            _check_clean_text(self.catalog_ref, "catalog_ref")
        apex_d: Optional[float] = None
        if self.apex_diameter_mm is not None:
            apex_d = _require_finite_float(
                self.apex_diameter_mm, "apex_diameter_mm", strictly_positive=True, max_value=_MAX_SIZE_MM
            )
            if apex_d > d:
                raise AIProposerError("apex_diameter_mm khong duoc lon hon diameter_mm")
        object.__setattr__(self, "diameter_mm", d)
        object.__setattr__(self, "length_mm", ln)
        object.__setattr__(self, "apex_diameter_mm", apex_d)

    @classmethod
    def from_catalog_item(cls, item: CatalogItem) -> "ImplantSizeOption":
        if not isinstance(item, CatalogItem):
            raise AIProposerError("item phai la ivn.catalog.CatalogItem")
        return cls(
            diameter_mm=item.diameter_mm,
            length_mm=item.length_mm,
            implant_kind=item.kind,
            catalog_ref=item.ref,
            apex_diameter_mm=item.apex_diameter_mm,
        )


def _normalize_size_options(
    implant_sizes: Sequence[Union[Tuple[float, float], ImplantSizeOption, CatalogItem]]
) -> Tuple[ImplantSizeOption, ...]:
    if isinstance(implant_sizes, (str, bytes, bytearray, Mapping)) or not isinstance(
        implant_sizes, (tuple, list)
    ):
        raise AIProposerError("implant_sizes: phai la danh sach khong rong cac kich thuoc implant")
    if len(implant_sizes) == 0:
        raise AIProposerError("implant_sizes: danh sach rong")
    out: List[ImplantSizeOption] = []
    seen = set()
    for idx, item in enumerate(implant_sizes):
        if isinstance(item, ImplantSizeOption):
            opt = item
        elif isinstance(item, CatalogItem):
            opt = ImplantSizeOption.from_catalog_item(item)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            opt = ImplantSizeOption(diameter_mm=item[0], length_mm=item[1])
        else:
            raise AIProposerError(
                f"implant_sizes[{idx}]: phai la (diameter_mm, length_mm), ImplantSizeOption hoac CatalogItem"
            )
        key = (opt.diameter_mm, opt.length_mm, opt.implant_kind, opt.catalog_ref, opt.apex_diameter_mm)
        if key not in seen:
            seen.add(key)
            out.append(opt)
    out.sort(
        key=lambda o: (
            o.diameter_mm,
            o.length_mm,
            o.apex_diameter_mm if o.apex_diameter_mm is not None else o.diameter_mm,
            o.catalog_ref or "",
            o.implant_kind,
        )
    )
    return tuple(out)


@dataclass(frozen=True)
class BoneRidgeEstimate:
    """Uoc luong hinh thai song ham o xuong tai vi tri dat implant (he CBCT_LPS, mm)."""

    ridge_center_local_mm: Tuple[float, float, float]
    ridge_center_lps: Tuple[float, float, float]
    crest_z_up_mm: float
    buccal_extent_mm: float
    lingual_extent_mm: float
    buccolingual_width_mm: float
    available_bone_height_mm: Optional[float]
    ridge_tilt_buccolingual_deg: float
    bone_point_count: int
    source: str

    def to_dict(self) -> Dict[str, Any]:
        return _json_safe(
            {
                "ridge_center_local_mm": list(self.ridge_center_local_mm),
                "ridge_center_lps": list(self.ridge_center_lps),
                "crest_z_up_mm": self.crest_z_up_mm,
                "buccal_extent_mm": self.buccal_extent_mm,
                "lingual_extent_mm": self.lingual_extent_mm,
                "buccolingual_width_mm": self.buccolingual_width_mm,
                "available_bone_height_mm": self.available_bone_height_mm,
                "ridge_tilt_buccolingual_deg": self.ridge_tilt_buccolingual_deg,
                "bone_point_count": self.bone_point_count,
                "source": self.source,
            }
        )


@dataclass(frozen=True)
class AIImplantCandidate:
    """Mot ung vien dat implant da qua kiem dinh hinh hoc doc lap (Stage 2)."""

    rank: int
    plan: ImplantPlan
    status: str
    canal_clearance_mm: Optional[float]
    sinus_clearance_mm: Optional[float]
    adjacent_root_clearance_mm: Optional[float]
    buccal_wall_mm: Optional[float]
    lingual_wall_mm: Optional[float]
    min_bone_wall_mm: Optional[float]
    prosthetic_angle_deg: float
    platform_offset_mm: float
    composite_score: float
    score_breakdown: Dict[str, float]
    blocking_reasons: Tuple[str, ...]
    rationale_vi: str
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    approval_implied: bool = False

    def __post_init__(self) -> None:
        if type(self) is not AIImplantCandidate:
            raise AIProposerError("khong chap nhan lop con cua AIImplantCandidate")
        expected = {f.name for f in dc_fields(AIImplantCandidate)}
        if set(object.__getattribute__(self, "__dict__").keys()) != expected:
            raise AIProposerError("AIImplantCandidate chua thuoc tinh la")
        if type(self.plan) is not ImplantPlan:
            raise AIProposerError("plan phai la ivn.decision.model.ImplantPlan")
        _check_clean_text(self.plan.implant_kind, "plan.implant_kind")
        _check_clean_text(self.plan.graft_type, "plan.graft_type")
        if self.plan.catalog_ref is not None:
            _check_clean_text(self.plan.catalog_ref, "plan.catalog_ref")
        if type(self.status) is not str or self.status not in VALID_CANDIDATE_STATUSES:
            raise AIProposerError(f"status ung vien khong hop le: {self.status!r}")
        if type(self.rank) is not int or self.rank < 0:
            raise AIProposerError("rank phai la int >= 0")
        if type(self.blocking_reasons) is not tuple:
            raise AIProposerError("blocking_reasons phai la tuple")
        if type(self.score_breakdown) is not dict:
            raise AIProposerError("score_breakdown phai la dict thuan")
        for sk, sv in self.score_breakdown.items():
            if type(sk) is not str or not sk.strip():
                raise AIProposerError("score_breakdown khoa phai la chuoi khong rong")
            _check_clean_text(sk, "score_breakdown.key")
            _require_finite_float(sv, f"score_breakdown[{sk}]")
        if self.status == "SAFE_ESTIMATED" and self.blocking_reasons:
            raise AIProposerError("ung vien SAFE_ESTIMATED khong duoc co blocking_reasons")
        if self.status == "BLOCKED" and (self.rank != 0 or not self.blocking_reasons):
            raise AIProposerError("ung vien BLOCKED phai co rank=0 va blocking_reasons khong rong")
        if self.review_status != "draft_ai":
            raise AIProposerError("review_status bat buoc la 'draft_ai'")
        if self.requires_doctor_confirmation is not True:
            raise AIProposerError("requires_doctor_confirmation bat buoc la True")
        if self.approval_implied is not False:
            raise AIProposerError("approval_implied bat buoc la False")
        _require_finite_float(self.prosthetic_angle_deg, "prosthetic_angle_deg", min_value=0.0, max_value=180.0)
        _require_finite_float(self.platform_offset_mm, "platform_offset_mm", min_value=0.0)
        _require_finite_float(self.composite_score, "composite_score")
        for fld in (
            "canal_clearance_mm",
            "sinus_clearance_mm",
            "adjacent_root_clearance_mm",
            "buccal_wall_mm",
            "lingual_wall_mm",
            "min_bone_wall_mm",
        ):
            val = getattr(self, fld)
            if val is not None:
                _require_finite_float(val, fld)
        for reason in self.blocking_reasons:
            _check_f06_text(reason, "blocking_reasons")
        _check_f06_text(self.rationale_vi, "rationale_vi")

    def to_dict(self) -> Dict[str, Any]:
        return _json_safe(
            {
                "rank": self.rank,
                "plan": self.plan.to_dict(),
                "status": self.status,
                "canal_clearance_mm": self.canal_clearance_mm,
                "sinus_clearance_mm": self.sinus_clearance_mm,
                "adjacent_root_clearance_mm": self.adjacent_root_clearance_mm,
                "buccal_wall_mm": self.buccal_wall_mm,
                "lingual_wall_mm": self.lingual_wall_mm,
                "min_bone_wall_mm": self.min_bone_wall_mm,
                "prosthetic_angle_deg": self.prosthetic_angle_deg,
                "platform_offset_mm": self.platform_offset_mm,
                "composite_score": self.composite_score,
                "score_breakdown": dict(self.score_breakdown),
                "blocking_reasons": list(self.blocking_reasons),
                "rationale_vi": self.rationale_vi,
                "review_status": self.review_status,
                "requires_doctor_confirmation": self.requires_doctor_confirmation,
                "approval_implied": self.approval_implied,
            }
        )


@dataclass(frozen=True)
class AIImplantProposalReport:
    """Bao cao de xuat vi tri implant AI (nhap) kem kiem dinh toan hoc fail-closed."""

    status: str
    jaw: str
    site_fdi: int
    candidates: Tuple[AIImplantCandidate, ...]
    blocked_summary: Tuple[str, ...]
    top_blocked_diagnostics: Tuple[AIImplantCandidate, ...]
    ridge_estimate: Optional[BoneRidgeEstimate]
    evaluated_candidate_count: int
    safe_candidate_count: int
    blocked_candidate_count: int
    thresholds_used: Dict[str, Any]
    summary_vi: str
    frame: str = FRAME
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    approval_implied: bool = False
    f06_compliant: bool = True

    def __post_init__(self) -> None:
        if type(self) is not AIImplantProposalReport:
            raise AIProposerError("khong chap nhan lop con cua AIImplantProposalReport")
        expected = {f.name for f in dc_fields(AIImplantProposalReport)}
        if set(object.__getattribute__(self, "__dict__").keys()) != expected:
            raise AIProposerError("AIImplantProposalReport chua thuoc tinh la")
        if type(self.status) is not str or self.status not in VALID_STATUS_VALUES:
            raise AIProposerError(f"status bao cao khong hop le: {self.status!r}")
        _validate_jaw_and_fdi(self.jaw, self.site_fdi)
        if self.frame != FRAME:
            raise AIProposerError("frame bat buoc la 'CBCT_LPS'")
        if self.review_status != "draft_ai":
            raise AIProposerError("review_status bat buoc la 'draft_ai'")
        if self.requires_doctor_confirmation is not True:
            raise AIProposerError("requires_doctor_confirmation bat buoc la True")
        if self.approval_implied is not False:
            raise AIProposerError("approval_implied bat buoc la False")
        if self.f06_compliant is not True:
            raise AIProposerError("f06_compliant bat buoc la True")
        if type(self.candidates) is not tuple:
            raise AIProposerError("candidates phai la tuple")
        if type(self.blocked_summary) is not tuple:
            raise AIProposerError("blocked_summary phai la tuple")
        if type(self.top_blocked_diagnostics) is not tuple:
            raise AIProposerError("top_blocked_diagnostics phai la tuple")
        if self.ridge_estimate is not None and type(self.ridge_estimate) is not BoneRidgeEstimate:
            raise AIProposerError("ridge_estimate phai la BoneRidgeEstimate hoac None")
        for cnt_name in ("evaluated_candidate_count", "safe_candidate_count", "blocked_candidate_count"):
            cnt_val = getattr(self, cnt_name)
            if type(cnt_val) is not int or cnt_val < 0:
                raise AIProposerError(f"{cnt_name} phai la int >= 0")
        if self.safe_candidate_count + self.blocked_candidate_count != self.evaluated_candidate_count:
            raise AIProposerError("tong safe_candidate_count + blocked_candidate_count phai bang evaluated_candidate_count")
        if type(self.thresholds_used) is not dict:
            raise AIProposerError("thresholds_used phai la dict thuan")
        _check_clean_mapping(self.thresholds_used, "thresholds_used")
        if self.status == "ESTIMATED":
            if len(self.candidates) == 0:
                raise AIProposerError("status='ESTIMATED' yeu cau it nhat 1 ung vien an toan")
            if self.safe_candidate_count < len(self.candidates):
                raise AIProposerError("safe_candidate_count khong duoc nho hon so luong candidates")
            t_canal = self.thresholds_used.get("min_canal_mm")
            t_sinus = self.thresholds_used.get("min_sinus_mm")
            t_root = self.thresholds_used.get("min_root_mm")
            t_wall = self.thresholds_used.get("min_bone_wall_mm")
            allow_lift = self.thresholds_used.get("allow_sinus_lift", False)
            for idx, cand in enumerate(self.candidates, 1):
                if type(cand) is not AIImplantCandidate or cand.status != "SAFE_ESTIMATED":
                    raise AIProposerError("candidates chi duoc chua ung vien SAFE_ESTIMATED")
                if cand.rank != idx:
                    raise AIProposerError("rank cua candidates phai danh so lien tuc tu 1")
                if (
                    isinstance(t_canal, (int, float))
                    and not isinstance(t_canal, bool)
                    and cand.canal_clearance_mm is not None
                    and cand.canal_clearance_mm < float(t_canal)
                ):
                    raise AIProposerError("ung vien SAFE_ESTIMATED vi pham nguong min_canal_mm")
                if (
                    isinstance(t_root, (int, float))
                    and not isinstance(t_root, bool)
                    and cand.adjacent_root_clearance_mm is not None
                    and cand.adjacent_root_clearance_mm < float(t_root)
                ):
                    raise AIProposerError("ung vien SAFE_ESTIMATED vi pham nguong min_root_mm")
                if (
                    isinstance(t_sinus, (int, float))
                    and not isinstance(t_sinus, bool)
                    and allow_lift is not True
                    and cand.sinus_clearance_mm is not None
                    and cand.sinus_clearance_mm < float(t_sinus)
                ):
                    raise AIProposerError("ung vien SAFE_ESTIMATED vi pham nguong min_sinus_mm")
                if isinstance(t_wall, (int, float)) and not isinstance(t_wall, bool):
                    if cand.buccal_wall_mm is None or cand.lingual_wall_mm is None or cand.min_bone_wall_mm is None:
                        raise AIProposerError("ung vien SAFE_ESTIMATED thieu so do thanh xuong")
                    if (
                        cand.buccal_wall_mm < float(t_wall)
                        or cand.lingual_wall_mm < float(t_wall)
                        or cand.min_bone_wall_mm < float(t_wall)
                    ):
                        raise AIProposerError("ung vien SAFE_ESTIMATED vi pham nguong min_bone_wall_mm")
        else:
            if len(self.candidates) != 0:
                raise AIProposerError("status != 'ESTIMATED' khong duoc phep dua ung vien vao candidates")
            if self.safe_candidate_count != 0:
                raise AIProposerError("status != 'ESTIMATED' yeu cau safe_candidate_count == 0")
            if len(self.blocked_summary) == 0:
                raise AIProposerError("status != 'ESTIMATED' bat buoc co ly do trong blocked_summary")
        for diag in self.top_blocked_diagnostics:
            if type(diag) is not AIImplantCandidate or diag.status != "BLOCKED":
                raise AIProposerError("top_blocked_diagnostics chi chua ung vien BLOCKED")
        for msg in self.blocked_summary:
            _check_f06_text(msg, "blocked_summary")
        _check_f06_text(self.summary_vi, "summary_vi")

    def to_dict(self) -> Dict[str, Any]:
        payload = _json_safe(
            {
                "status": self.status,
                "jaw": self.jaw,
                "site_fdi": self.site_fdi,
                "frame": self.frame,
                "review_status": self.review_status,
                "requires_doctor_confirmation": self.requires_doctor_confirmation,
                "approval_implied": self.approval_implied,
                "f06_compliant": self.f06_compliant,
                "candidates": [c.to_dict() for c in self.candidates],
                "blocked_summary": list(self.blocked_summary),
                "top_blocked_diagnostics": [c.to_dict() for c in self.top_blocked_diagnostics],
                "ridge_estimate": None if self.ridge_estimate is None else self.ridge_estimate.to_dict(),
                "evaluated_candidate_count": self.evaluated_candidate_count,
                "safe_candidate_count": self.safe_candidate_count,
                "blocked_candidate_count": self.blocked_candidate_count,
                "thresholds_used": dict(self.thresholds_used),
                "summary_vi": self.summary_vi,
            }
        )
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
        return payload


# ---------------------------------------------------------------------------
# SE(3)-equivariant local frame: (m_hat, b_hat, a_hat), a_hat = -occlusal_up
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _LocalFrame:
    origin: np.ndarray   # (3,) site_center_lps
    m_hat: np.ndarray    # (3,) mesiodistal tangent
    b_hat: np.ndarray    # (3,) buccolingual transverse (b_hat = m_hat x a_hat, or flipped to buccal_dir)
    a_hat: np.ndarray    # (3,) apical direction (-occlusal_up)
    basis_cols: np.ndarray  # (3, 3) [m_hat, b_hat, a_hat]

    def to_local(self, pts: np.ndarray) -> np.ndarray:
        return (pts - self.origin[None, :]) @ self.basis_cols

    def vec_to_local(self, v: np.ndarray) -> np.ndarray:
        return self.basis_cols.T @ v

    def pt_to_lps(self, p_loc: np.ndarray) -> Tuple[float, float, float]:
        w = self.origin + self.basis_cols @ p_loc
        return (float(w[0]), float(w[1]), float(w[2]))

    def vec_to_lps(self, v_loc: np.ndarray) -> Tuple[float, float, float]:
        w = self.basis_cols @ v_loc
        n = float(np.linalg.norm(w))
        if not math.isfinite(n) or n <= _MIN_VEC_NORM:
            raise AIProposerError("truc implant sau bien doi bi suy bien")
        w = w / n
        return (float(w[0]), float(w[1]), float(w[2]))


def _build_canonical_frame(
    site_center_lps: Sequence[float],
    arch_tangent_lps: Sequence[float],
    occlusal_up_lps: Sequence[float],
    buccal_dir_lps: Optional[Sequence[float]] = None,
) -> _LocalFrame:
    origin = _as_vec3(site_center_lps, "site_center_lps")
    up_hat = _as_unit_vec3(occlusal_up_lps, "occlusal_up_lps")
    a_hat = -up_hat

    t_unit = _as_unit_vec3(arch_tangent_lps, "arch_tangent_lps")
    m_proj = t_unit - float(np.dot(t_unit, a_hat)) * a_hat
    m_norm = float(np.linalg.norm(m_proj))
    if not math.isfinite(m_norm) or m_norm <= _PARALLEL_TOL:
        raise AIProposerError("arch_tangent_lps song song hoac suy bien so voi occlusal_up_lps")
    m_hat = m_proj / m_norm

    b_hat = np.cross(m_hat, a_hat)
    b_norm = float(np.linalg.norm(b_hat))
    if not math.isfinite(b_norm) or b_norm <= _PARALLEL_TOL:
        raise AIProposerError("khong dung duoc truc ngoai-trong truc chuan")
    b_hat = b_hat / b_norm

    if buccal_dir_lps is not None:
        bu_unit = _as_unit_vec3(buccal_dir_lps, "buccal_dir_lps")
        bu_proj = bu_unit - float(np.dot(bu_unit, a_hat)) * a_hat
        bu_norm = float(np.linalg.norm(bu_proj))
        if not math.isfinite(bu_norm) or bu_norm <= _PARALLEL_TOL:
            raise AIProposerError("buccal_dir_lps song song voi occlusal_up_lps")
        bu_dot = float(np.dot(bu_proj / bu_norm, b_hat))
        if abs(bu_dot) <= _PARALLEL_TOL:
            raise AIProposerError("buccal_dir_lps vuong goc voi truc ngoai-trong (khong xac dinh chieu)")
        if bu_dot < 0.0:
            b_hat = -b_hat

    basis_cols = np.column_stack([m_hat, b_hat, a_hat])
    return _LocalFrame(origin=origin, m_hat=m_hat, b_hat=b_hat, a_hat=a_hat, basis_cols=basis_cols)


# ---------------------------------------------------------------------------
# Exact SE(3)-invariant geometry primitives (local frame)
# ---------------------------------------------------------------------------

def _dedupe_polyline(poly: np.ndarray, min_seg_mm: float = 1.0e-9) -> np.ndarray:
    keep = [0]
    for i in range(1, int(poly.shape[0])):
        d = float(np.linalg.norm(poly[i] - poly[keep[-1]]))
        if d > min_seg_mm:
            keep.append(i)
    return poly[keep]


def _frustum_sd_scalar(
    px: float,
    py: float,
    pz: float,
    ux: float,
    uy: float,
    uz: float,
    length_mm: float,
    r0: float,
    r1: float,
    dr: float,
    inv_seg_l2: float,
) -> float:
    """Ban scalar toc do cao cua ``ivn.multi_implant._frustum_sd_local`` (cung cong thuc giai tich)."""
    t = px * ux + py * uy + pz * uz
    rx = px - t * ux
    ry = py - t * uy
    rz = pz - t * uz
    rho = math.sqrt(rx * rx + ry * ry + rz * rz)
    rho0 = 0.0 if rho < 0.0 else (r0 if rho > r0 else rho)
    d0 = math.hypot(rho - rho0, t)
    s = ((rho - r0) * dr + t * length_mm) * inv_seg_l2
    if s < 0.0:
        s = 0.0
    elif s > 1.0:
        s = 1.0
    d1 = math.hypot(rho - (r0 + s * dr), t - s * length_mm)
    rho1 = 0.0 if rho < 0.0 else (r1 if rho > r1 else rho)
    d2 = math.hypot(rho - rho1, t - length_mm)
    dist = d0 if d0 < d1 else d1
    if d2 < dist:
        dist = d2
    r_at_t = r0 + dr * (t / length_mm)
    if 0.0 < t < length_mm and rho < r_at_t:
        return -dist
    return dist


def _frustum_to_polyline_clearance_mm(
    p0: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    poly: np.ndarray,
    tube_radius_mm: float = 0.0,
) -> float:
    """Khoang cach Euclid chinh xac tu hinh tru-non cut phang toi polyline (tru tube_radius_mm)."""
    clean = _dedupe_polyline(poly)
    if clean.shape[0] == 1:
        sd = float(_frustum_sd_local(clean - p0[None, :], u, length_mm, r0, r1)[0])
        return sd - tube_radius_mm

    qa = clean[:-1]
    qb = clean[1:]
    p1 = p0 + length_mm * u
    # Tai su dung cong thuc chinh xac doan-doan tu ivn.canal (khong nhan ban logic) de loc/neo.
    d_axis = _segment_to_segments_distance_mm(p0, p1, qa, qb)
    r_max = max(r0, r1)
    # Can duoi bao thu cua khoang cach tru phang la (d_axis - r_max).
    lb = d_axis - r_max
    best_sd = float("inf")
    order = np.argsort(lb, kind="mergesort")

    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    dr = r1 - r0
    inv_seg_l2 = 1.0 / (dr * dr + length_mm * length_mm)
    phi = 0.5 * (math.sqrt(5.0) - 1.0)

    for j in order.tolist():
        if float(lb[j]) >= best_sd:
            break
        a_loc = qa[j] - p0
        seg = qb[j] - qa[j]
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 <= 1.0e-18:
            sd_seg = float(_frustum_sd_local(a_loc[None, :], u, length_mm, r0, r1)[0])
        else:
            ax, ay, az = float(a_loc[0]), float(a_loc[1]), float(a_loc[2])
            sx, sy, sz = float(seg[0]), float(seg[1]), float(seg[2])
            # Cac diem toi han giai tich doc doan [a_loc, a_loc + seg] + luoi tho 17 diem.
            t_list: List[float] = [i / 16.0 for i in range(17)]
            ta = ax * ux + ay * uy + az * uz
            td = sx * ux + sy * uy + sz * uz
            if abs(td) > 1.0e-12:
                for target_t in (0.0, length_mm):
                    tc = (target_t - ta) / td
                    if 0.0 <= tc <= 1.0:
                        t_list.append(tc)
            wax, way, waz = ax - ta * ux, ay - ta * uy, az - ta * uz
            wdx, wdy, wdz = sx - td * ux, sy - td * uy, sz - td * uz
            wd2 = wdx * wdx + wdy * wdy + wdz * wdz
            if wd2 > 1.0e-18:
                t_rho = -(wax * wdx + way * wdy + waz * wdz) / wd2
                if t_rho < 0.0:
                    t_rho = 0.0
                elif t_rho > 1.0:
                    t_rho = 1.0
                t_list.append(t_rho)

            t_star = 0.0
            f_star = float("inf")
            for tv in t_list:
                fv = _frustum_sd_scalar(
                    ax + tv * sx, ay + tv * sy, az + tv * sz,
                    ux, uy, uz, length_mm, r0, r1, dr, inv_seg_l2,
                )
                if fv < f_star:
                    f_star = fv
                    t_star = tv

            # Tinh chinh golden-section quanh t_star de dat chinh xac <= 1e-11 mm ca voi doan dai.
            seg_len = math.sqrt(seg_len2)
            lo = max(0.0, t_star - 1.0 / 16.0)
            hi = min(1.0, t_star + 1.0 / 16.0)
            x1 = hi - phi * (hi - lo)
            x2 = lo + phi * (hi - lo)
            f1 = _frustum_sd_scalar(
                ax + x1 * sx, ay + x1 * sy, az + x1 * sz,
                ux, uy, uz, length_mm, r0, r1, dr, inv_seg_l2,
            )
            f2 = _frustum_sd_scalar(
                ax + x2 * sx, ay + x2 * sy, az + x2 * sz,
                ux, uy, uz, length_mm, r0, r1, dr, inv_seg_l2,
            )
            for _ in range(64):
                if (hi - lo) * seg_len <= 1.0e-11:
                    break
                if f1 <= f2:
                    hi, x2, f2 = x2, x1, f1
                    x1 = hi - phi * (hi - lo)
                    f1 = _frustum_sd_scalar(
                        ax + x1 * sx, ay + x1 * sy, az + x1 * sz,
                        ux, uy, uz, length_mm, r0, r1, dr, inv_seg_l2,
                    )
                else:
                    lo, x1, f1 = x1, x2, f2
                    x2 = lo + phi * (hi - lo)
                    f2 = _frustum_sd_scalar(
                        ax + x2 * sx, ay + x2 * sy, az + x2 * sz,
                        ux, uy, uz, length_mm, r0, r1, dr, inv_seg_l2,
                    )
            t_best = 0.5 * (lo + hi)
            cand_pts = np.vstack([a_loc + t_star * seg, a_loc + t_best * seg])
            # Kiem tra lai bang _frustum_sd_local chinh thuc cua repo.
            sd_seg = float(np.min(_frustum_sd_local(cand_pts, u, length_mm, r0, r1)))

        if sd_seg < best_sd:
            best_sd = sd_seg

    if not math.isfinite(best_sd):
        raise AIProposerError("khong tinh duoc khoang cach toi duong ong")
    return best_sd - tube_radius_mm


def _frustum_to_points_clearance_mm(
    p0: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    pts: np.ndarray,
) -> float:
    sd = _frustum_sd_local(pts - p0[None, :], u, length_mm, r0, r1)
    val = float(np.min(sd))
    if not math.isfinite(val):
        raise AIProposerError("khoang cach toi tap diem khong huu han")
    return val


def _local_transverse_basis(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dung cap truc truc chuan vuong goc voi ``u`` trong he cuc bo ``_LocalFrame`` (bat bien SE(3))."""
    b_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    b_perp = b_ref - float(np.dot(b_ref, u)) * u
    b_norm = float(np.linalg.norm(b_perp))
    if b_norm <= _PARALLEL_TOL:
        b_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        b_perp = b_ref - float(np.dot(b_ref, u)) * u
        b_norm = float(np.linalg.norm(b_perp))
        if b_norm <= _PARALLEL_TOL:
            raise AIProposerError("khong dung duoc co so vuong goc voi truc implant")
    b_perp = b_perp / b_norm
    m_perp = np.cross(u, b_perp)
    m_norm = float(np.linalg.norm(m_perp))
    if m_norm <= _PARALLEL_TOL:
        raise AIProposerError("khong dung duoc co so vuong goc voi truc implant")
    return m_perp / m_norm, b_perp


def _frustum_to_sinus_points_clearance_mm(
    p0: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    pts: np.ndarray,
    median_spacing_mm: Optional[float] = None,
) -> float:
    """Khoang cach Euclid chinh xac toi diem san xoang; chan ca xuyen san voi dam diem thua."""
    rel = pts - p0[None, :]
    d_euclid = float(np.min(_frustum_sd_local(rel, u, length_mm, r0, r1)))
    t_ax = rel @ u
    r_vec = rel - t_ax[:, None] * u[None, :]
    rho = np.linalg.norm(r_vec, axis=1)
    r_max = max(r0, r1)
    footprint = rho <= (r_max + 0.25)
    if bool(np.any(footprint)):
        # Neu chop implant vuot qua san xoang ngay tren footprint, do am theo truc doc.
        floor_min = float(np.min(t_ax[footprint]))
        d_euclid = min(d_euclid, floor_min - length_mm)
    else:
        h_nn = median_spacing_mm if median_spacing_mm is not None else _median_nn_spacing_mm(pts)
        search_r = max(r_max + 0.25, 2.0 * min(max(h_nn, 0.5), 6.0))
        near_idx = np.flatnonzero(rho <= search_r)
        if near_idx.size >= 2:
            if near_idx.size > 16:
                ord_n = np.argsort(rho[near_idx], kind="mergesort")[:16]
                near_idx = near_idx[ord_n]
            m_perp, b_perp = _local_transverse_basis(u)
            xy = np.column_stack([r_vec[near_idx] @ m_perp, r_vec[near_idx] @ b_perp])
            t_near = t_ax[near_idx]
            interp_floor: Optional[float] = None
            if xy.shape[0] >= 3:
                try:
                    tri = Delaunay(xy)
                    simp = int(tri.find_simplex(np.array([[0.0, 0.0]], dtype=np.float64))[0])
                    if simp >= 0:
                        verts_i = tri.simplices[simp]
                        t_mat = tri.transform[simp, :2, :]
                        r_orig = -tri.transform[simp, 2, :]
                        b01 = t_mat @ r_orig
                        weights = np.array([b01[0], b01[1], 1.0 - b01[0] - b01[1]], dtype=np.float64)
                        interp_floor = float(np.dot(weights, t_near[verts_i]))
                except QhullError:
                    interp_floor = None
            if interp_floor is None:
                # Truong hop diem thua thang hang (collinear) qua truc implant.
                xy_c = xy - np.mean(xy, axis=0, keepdims=True)
                _, svals, vt = np.linalg.svd(xy_c, full_matrices=False)
                if svals[0] > 1.0e-9:
                    d_dir = vt[0]
                    n_dir = np.array([-d_dir[1], d_dir[0]], dtype=np.float64)
                    if float(np.max(np.abs(xy @ n_dir))) <= max(r_max, 0.5):
                        s_proj = xy @ d_dir
                        neg = np.flatnonzero(s_proj <= 1.0e-9)
                        pos = np.flatnonzero(s_proj >= -1.0e-9)
                        if neg.size > 0 and pos.size > 0:
                            i_neg = int(neg[int(np.argmax(s_proj[neg]))])
                            i_pos = int(pos[int(np.argmin(s_proj[pos]))])
                            denom = float(s_proj[i_pos] - s_proj[i_neg])
                            if abs(denom) <= 1.0e-12:
                                interp_floor = float(min(t_near[i_neg], t_near[i_pos]))
                            else:
                                alpha = max(0.0, min(1.0, float(-s_proj[i_neg] / denom)))
                                interp_floor = float((1.0 - alpha) * t_near[i_neg] + alpha * t_near[i_pos])
            if interp_floor is not None:
                d_euclid = min(d_euclid, interp_floor - length_mm)
    if not math.isfinite(d_euclid):
        raise AIProposerError("khoang cach toi san xoang khong huu han")
    return d_euclid


def _ray_mesh_all_hits_mm(
    origin: np.ndarray,
    direction: np.ndarray,
    tri_a: np.ndarray,
    tri_e1: np.ndarray,
    tri_e2: np.ndarray,
) -> np.ndarray:
    """Giao tia Moller-Trumbore vector hoa; tra mang t_hit duong da sap xep va khu trung."""
    pvec = np.cross(direction[None, :], tri_e2)
    det = np.einsum("ij,ij->i", tri_e1, pvec)
    valid = np.abs(det) > 1.0e-12
    if not bool(np.any(valid)):
        return np.empty(0, dtype=np.float64)
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]
    tvec = origin[None, :] - tri_a
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    mask = valid & (u >= -1.0e-9) & (u <= 1.0 + 1.0e-9)
    if not bool(np.any(mask)):
        return np.empty(0, dtype=np.float64)
    qvec = np.cross(tvec[mask], tri_e1[mask])
    v = (qvec @ direction) * inv_det[mask]
    u_m = u[mask]
    mask2 = (v >= -1.0e-9) & ((u_m + v) <= 1.0 + 1.0e-9)
    if not bool(np.any(mask2)):
        return np.empty(0, dtype=np.float64)
    t_hit = np.einsum("ij,ij->i", tri_e2[mask][mask2], qvec[mask2]) * inv_det[mask][mask2]
    pos = np.sort(t_hit[t_hit > 1.0e-12])
    if pos.size <= 1:
        return pos
    keep = [float(pos[0])]
    for val in pos[1:].tolist():
        if val - keep[-1] > 1.0e-7:
            keep.append(float(val))
    return np.asarray(keep, dtype=np.float64)


def _ray_mesh_min_hit_mm(
    origin: np.ndarray,
    direction: np.ndarray,
    tri_a: np.ndarray,
    tri_e1: np.ndarray,
    tri_e2: np.ndarray,
) -> Optional[float]:
    """Giao tia Moller-Trumbore vector hoa; tra t_hit duong nho nhat hoac None."""
    hits = _ray_mesh_all_hits_mm(origin, direction, tri_a, tri_e1, tri_e2)
    if hits.size == 0:
        return None
    return float(hits[0])


def _ray_mesh_radial_min_hits_mm(
    origin: np.ndarray,
    directions: np.ndarray,
    tri_a: np.ndarray,
    tri_e1: np.ndarray,
    tri_e2: np.ndarray,
    tri_n: np.ndarray,
) -> Optional[np.ndarray]:
    """Ban lo K tia dong goc ``origin`` (K, 3) bang Moller-Trumbore da rut gon tich hon tap.

    Tra mang shape ``(K,)`` chua ``t_hit > 1e-12`` nho nhat theo tung tia, hoac ``None`` neu co tia khong trung.
    """
    tvec = origin[None, :] - tri_a
    cross_e2t = np.cross(tri_e2, tvec)
    qvec = np.cross(tvec, tri_e1)
    t_raw = np.einsum("ij,ij->i", tri_e2, qvec)
    det = -(tri_n @ directions.T)
    valid = np.abs(det) > 1.0e-12
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]
    u = (cross_e2t @ directions.T) * inv_det
    v = (qvec @ directions.T) * inv_det
    t_hit = t_raw[:, None] * inv_det
    hit_mask = (
        valid
        & (u >= -1.0e-9)
        & (u <= 1.0 + 1.0e-9)
        & (v >= -1.0e-9)
        & ((u + v) <= 1.0 + 1.0e-9)
        & (t_hit > 1.0e-12)
    )
    if not bool(np.all(np.any(hit_mask, axis=0))):
        return None
    masked = np.where(hit_mask, t_hit, np.inf)
    return np.min(masked, axis=0)


def _winding_inside_closed(pt: np.ndarray, verts: np.ndarray, closed_components: Tuple[np.ndarray, ...]) -> bool:
    """Kiem tra diem nam ben trong it nhat 1 thanh phan luoi kin bang goc khoi 4*pi (tu multi_implant)."""
    for fc in closed_components:
        tri_c = verts[fc] - pt[None, :]
        a, b, c = tri_c[:, 0], tri_c[:, 1], tri_c[:, 2]
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
        nc = np.linalg.norm(c, axis=1)
        if bool(np.any((na <= 1.0e-9) | (nb <= 1.0e-9) | (nc <= 1.0e-9))):
            return False
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (
            na * nb * nc
            + np.einsum("ij,ij->i", a, b) * nc
            + np.einsum("ij,ij->i", b, c) * na
            + np.einsum("ij,ij->i", c, a) * nb
        )
        omega = float(np.sum(2.0 * np.arctan2(num, den))) / (4.0 * math.pi)
        if abs(omega) > 0.5:
            return True
    return False


def _frustum_to_mesh_clearance_mm(
    p0: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    verts: np.ndarray,
    faces: np.ndarray,
    closed_components: Tuple[np.ndarray, ...],
    *,
    axial_pierce_check: bool = False,
) -> float:
    """Tai su dung ``ivn.multi_implant._solid_mesh_distance_mm`` (exact GJK + winding test)."""
    solid = ImplantSolid(
        "candidate",
        (float(p0[0]), float(p0[1]), float(p0[2])),
        (float(u[0]), float(u[1]), float(u[2])),
        length_mm,
        2.0 * r0,
        2.0 * r1,
    )
    res = _solid_mesh_distance_mm(solid, verts, faces, closed_components)
    if res.overlap:
        sd_v = float(np.min(_frustum_sd_local(verts - p0[None, :], u, length_mm, r0, r1)))
        return -max(1.0e-6, -sd_v)
    dist = float(res.distance_mm)
    if axial_pierce_check:
        tri_a = verts[faces[:, 0]]
        tri_e1 = verts[faces[:, 1]] - tri_a
        tri_e2 = verts[faces[:, 2]] - tri_a
        m_perp, b_perp = _local_transverse_basis(u)
        # Kiem tra ca chieu tien (+u) va chieu lui (-u) tren truc tam va 4 duong sinh bien
        # de chan truong hop implant da xuyen han qua mat san xoang mo.
        hit_fwd = _ray_mesh_min_hit_mm(p0, u, tri_a, tri_e1, tri_e2)
        if hit_fwd is not None:
            dist = min(dist, hit_fwd - length_mm)
        hit_back = _ray_mesh_min_hit_mm(p0, -u, tri_a, tri_e1, tri_e2)
        if hit_back is not None:
            dist = min(dist, -hit_back - length_mm)
        dr = r1 - r0
        l_gen = math.hypot(length_mm, dr)
        ax_scale = length_mm / l_gen
        for radial in (m_perp, -m_perp, b_perp, -b_perp):
            rim_p0 = p0 + r0 * radial
            g_vec = (length_mm * u + dr * radial) / l_gen
            hf = _ray_mesh_min_hit_mm(rim_p0, g_vec, tri_a, tri_e1, tri_e2)
            if hf is not None:
                dist = min(dist, (hf - l_gen) * ax_scale)
            hb = _ray_mesh_min_hit_mm(rim_p0, -g_vec, tri_a, tri_e1, tri_e2)
            if hb is not None:
                dist = min(dist, (-hb - l_gen) * ax_scale)
    return dist


# ---------------------------------------------------------------------------
# Bone context & ridge estimation (local frame)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _BoneContext:
    source: str  # "point_cloud" | "mesh"
    points_local: Optional[np.ndarray]
    median_spacing_mm: float
    verts_local: Optional[np.ndarray]
    faces: Optional[np.ndarray]
    closed_components: Tuple[np.ndarray, ...]
    tri_a: Optional[np.ndarray]
    tri_e1: Optional[np.ndarray]
    tri_e2: Optional[np.ndarray]
    tri_n: Optional[np.ndarray]
    a_crest_mm: float
    a_base_mm: float
    b_crest_min_mm: float
    b_crest_max_mm: float
    ridge_center_b_mm: float
    ridge_tilt_deg: float
    point_count: int


def _median_nn_spacing_mm(pts: np.ndarray) -> float:
    if pts.shape[0] < 2:
        return 1.0
    # Xac dinh khoang cach lan can gan nhat de co do day lat cat thich ung bat bien SE(3).
    tree = cKDTree(pts)
    k_query = min(4, int(pts.shape[0]))
    dists, _ = tree.query(pts, k=k_query)
    if dists.ndim == 1:
        dists = dists[:, None]
    # Lay khoang cach duong dau tien cho moi diem.
    nz = np.where(dists > 1.0e-6, dists, np.inf)
    first_pos = np.min(nz, axis=1)
    finite = first_pos[np.isfinite(first_pos)]
    if finite.size == 0:
        return 1.0
    return float(np.median(finite))


def _estimate_ridge_from_points(
    pts_loc: np.ndarray,
    frame: _LocalFrame,
    config: AIProposerConfig,
) -> Optional[Tuple[_BoneContext, BoneRidgeEstimate]]:
    if pts_loc.shape[0] < config.min_bone_surface_points:
        return None
    # Hanh lang gan-xa cuc bo quanh vi tri mat rang.
    local_mask = np.abs(pts_loc[:, 0]) <= 4.0
    corridor = pts_loc[local_mask]
    if corridor.shape[0] < config.min_bone_surface_points:
        local_mask = np.abs(pts_loc[:, 0]) <= 8.0
        corridor = pts_loc[local_mask]
    if corridor.shape[0] < config.min_bone_surface_points:
        corridor = pts_loc

    a_crest = float(np.min(corridor[:, 2]))
    a_base = float(np.max(corridor[:, 2]))
    height = a_base - a_crest
    if not math.isfinite(height) or height <= 1.0e-3:
        return None

    h_nn = _median_nn_spacing_mm(pts_loc)
    slice_half = min(2.5, max(0.75, 0.85 * h_nn))

    # Do be rong mao xuong va do nghieng truc song ham qua 5 lat cat do sau.
    a_samples = np.linspace(a_crest, a_crest + 0.8 * height, 5)
    centers_b: List[float] = []
    centers_a: List[float] = []
    crest_b_min: Optional[float] = None
    crest_b_max: Optional[float] = None
    for idx_s, a_val in enumerate(a_samples):
        sl = corridor[np.abs(corridor[:, 2] - a_val) <= slice_half]
        if sl.shape[0] < 2:
            continue
        b_lo = float(np.min(sl[:, 1]))
        b_hi = float(np.max(sl[:, 1]))
        if idx_s == 0 or crest_b_min is None or crest_b_max is None:
            crest_b_min, crest_b_max = b_lo, b_hi
        centers_a.append(float(a_val))
        centers_b.append(0.5 * (b_lo + b_hi))

    if crest_b_min is None or crest_b_max is None:
        crest_b_min = float(np.min(corridor[:, 1]))
        crest_b_max = float(np.max(corridor[:, 1]))
    width = crest_b_max - crest_b_min
    if not math.isfinite(width) or width <= 1.0e-3:
        return None

    center_b = float(np.median(centers_b)) if centers_b else 0.5 * (crest_b_min + crest_b_max)
    tilt_deg = 0.0
    if len(centers_a) >= 2:
        aa = np.asarray(centers_a, dtype=np.float64)
        bb = np.asarray(centers_b, dtype=np.float64)
        aa_c = aa - float(np.mean(aa))
        denom = float(np.dot(aa_c, aa_c))
        if denom > 1.0e-9:
            slope = float(np.dot(aa_c, bb - float(np.mean(bb)))) / denom
            tilt_deg = max(-35.0, min(35.0, math.degrees(math.atan(slope))))

    ridge_center_loc = np.array([0.0, center_b, a_crest], dtype=np.float64)
    ctx = _BoneContext(
        source="point_cloud",
        points_local=pts_loc,
        median_spacing_mm=h_nn,
        verts_local=None,
        faces=None,
        closed_components=(),
        tri_a=None,
        tri_e1=None,
        tri_e2=None,
        tri_n=None,
        a_crest_mm=a_crest,
        a_base_mm=a_base,
        b_crest_min_mm=crest_b_min,
        b_crest_max_mm=crest_b_max,
        ridge_center_b_mm=center_b,
        ridge_tilt_deg=tilt_deg,
        point_count=int(pts_loc.shape[0]),
    )
    est = BoneRidgeEstimate(
        ridge_center_local_mm=(0.0, float(center_b), float(a_crest)),
        ridge_center_lps=frame.pt_to_lps(ridge_center_loc),
        crest_z_up_mm=float(-a_crest),
        buccal_extent_mm=float(crest_b_max),
        lingual_extent_mm=float(crest_b_min),
        buccolingual_width_mm=float(width),
        available_bone_height_mm=None,
        ridge_tilt_buccolingual_deg=float(tilt_deg),
        bone_point_count=int(pts_loc.shape[0]),
        source="point_cloud",
    )
    return ctx, est


def _estimate_ridge_from_mesh(
    verts_loc: np.ndarray,
    faces: np.ndarray,
    closed_components: Tuple[np.ndarray, ...],
    frame: _LocalFrame,
) -> Optional[Tuple[_BoneContext, BoneRidgeEstimate]]:
    tri_a = verts_loc[faces[:, 0]]
    tri_e1 = verts_loc[faces[:, 1]] - tri_a
    tri_e2 = verts_loc[faces[:, 2]] - tri_a
    tri_n = np.cross(tri_e1, tri_e2)

    # Neu co nhieu thanh phan kin (vi du cung ham 2 ben), chon thanh phan gan goc (0,0,0) nhat
    # de uoc luong mao xuong/do sau khong bi dinh ham doi dien.
    if len(closed_components) > 1:
        best_fc = closed_components[0]
        best_d = math.inf
        for fc in closed_components:
            uc = np.unique(fc)
            d_comp = float(np.min(np.linalg.norm(verts_loc[uc], axis=1)))
            if d_comp < best_d:
                best_d = d_comp
                best_fc = fc
        r_faces = best_fc
        r_verts = verts_loc[np.unique(best_fc)]
    else:
        r_faces = faces
        r_verts = verts_loc
    r_tri_a = verts_loc[r_faces[:, 0]]
    r_tri_e1 = verts_loc[r_faces[:, 1]] - r_tri_a
    r_tri_e2 = verts_loc[r_faces[:, 2]] - r_tri_a

    # Ban tia doc truc chuan tu phia mat nhai va tu phia day de tim mao xuong va day xuong.
    a_min_all = float(np.min(r_verts[:, 2])) - 5.0
    a_max_all = float(np.max(r_verts[:, 2])) + 5.0
    b_mid = 0.5 * (float(np.min(r_verts[:, 1])) + float(np.max(r_verts[:, 1])))
    b_half = max(1.0, 0.5 * (float(np.max(r_verts[:, 1])) - float(np.min(r_verts[:, 1]))))

    crest_hits: List[float] = []
    base_hits: List[float] = []
    dir_down = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dir_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for b_probe in np.linspace(b_mid - 0.6 * b_half, b_mid + 0.6 * b_half, 5):
        h_top = _ray_mesh_min_hit_mm(np.array([0.0, float(b_probe), a_min_all]), dir_down, r_tri_a, r_tri_e1, r_tri_e2)
        if h_top is not None:
            crest_hits.append(a_min_all + h_top)
        h_bot = _ray_mesh_min_hit_mm(np.array([0.0, float(b_probe), a_max_all]), dir_up, r_tri_a, r_tri_e1, r_tri_e2)
        if h_bot is not None:
            base_hits.append(a_max_all - h_bot)

    a_crest = min(crest_hits) if crest_hits else float(np.min(r_verts[:, 2]))
    a_base = max(base_hits) if base_hits else float(np.max(r_verts[:, 2]))
    height = a_base - a_crest
    if not math.isfinite(height) or height <= 1.0e-3:
        return None

    # Do be rong ngoai-trong quanh b=0 (hoac khoang giao gan b=0 nhat) de tranh dinh ben doi dien tren cung chu U.
    b_far_neg = float(np.min(r_verts[:, 1])) - 5.0
    dir_pos_b = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    dir_neg_b = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    centers_a: List[float] = []
    centers_b: List[float] = []
    crest_b_min: Optional[float] = None
    crest_b_max: Optional[float] = None
    for idx_s, frac in enumerate((0.05, 0.25, 0.45, 0.65, 0.85)):
        a_val = a_crest + frac * height
        b_lo: Optional[float] = None
        b_hi: Optional[float] = None
        hits_all = _ray_mesh_all_hits_mm(np.array([0.0, b_far_neg, a_val]), dir_pos_b, r_tri_a, r_tri_e1, r_tri_e2)
        if hits_all.size >= 2:
            ys = b_far_neg + hits_all
            pairs = [(float(ys[2 * k]), float(ys[2 * k + 1])) for k in range(ys.size // 2) if ys[2 * k + 1] > ys[2 * k] + 1.0e-3]
            if pairs:
                # Uu tien khoang chua b=0; neu khong thi chon khoang co tam gan b=0 nhat.
                containing = [p for p in pairs if p[0] <= 0.0 <= p[1]]
                chosen = containing[0] if containing else min(pairs, key=lambda p: abs(0.5 * (p[0] + p[1])))
                b_lo, b_hi = chosen
        if b_lo is None or b_hi is None:
            # Du phong cho luoi mo: ban tia tu tam (0,0,a_val) ra hai huong.
            h_neg = _ray_mesh_min_hit_mm(np.array([0.0, 0.0, a_val]), dir_neg_b, r_tri_a, r_tri_e1, r_tri_e2)
            h_pos = _ray_mesh_min_hit_mm(np.array([0.0, 0.0, a_val]), dir_pos_b, r_tri_a, r_tri_e1, r_tri_e2)
            if h_neg is None or h_pos is None:
                continue
            b_lo = -h_neg
            b_hi = h_pos
        if b_hi <= b_lo + 1.0e-3:
            continue
        if idx_s == 0 or crest_b_min is None or crest_b_max is None:
            crest_b_min, crest_b_max = b_lo, b_hi
        centers_a.append(float(a_val))
        centers_b.append(0.5 * (b_lo + b_hi))

    if crest_b_min is None or crest_b_max is None:
        return None
    width = crest_b_max - crest_b_min
    center_b = float(np.median(centers_b)) if centers_b else 0.5 * (crest_b_min + crest_b_max)
    tilt_deg = 0.0
    if len(centers_a) >= 2:
        aa = np.asarray(centers_a, dtype=np.float64)
        bb = np.asarray(centers_b, dtype=np.float64)
        aa_c = aa - float(np.mean(aa))
        denom = float(np.dot(aa_c, aa_c))
        if denom > 1.0e-9:
            slope = float(np.dot(aa_c, bb - float(np.mean(bb)))) / denom
            tilt_deg = max(-35.0, min(35.0, math.degrees(math.atan(slope))))

    ridge_center_loc = np.array([0.0, center_b, a_crest], dtype=np.float64)
    ctx = _BoneContext(
        source="mesh",
        points_local=None,
        median_spacing_mm=0.0,
        verts_local=verts_loc,
        faces=faces,
        closed_components=closed_components,
        tri_a=tri_a,
        tri_e1=tri_e1,
        tri_e2=tri_e2,
        tri_n=tri_n,
        a_crest_mm=a_crest,
        a_base_mm=a_base,
        b_crest_min_mm=crest_b_min,
        b_crest_max_mm=crest_b_max,
        ridge_center_b_mm=center_b,
        ridge_tilt_deg=tilt_deg,
        point_count=int(verts_loc.shape[0]),
    )
    est = BoneRidgeEstimate(
        ridge_center_local_mm=(0.0, float(center_b), float(a_crest)),
        ridge_center_lps=frame.pt_to_lps(ridge_center_loc),
        crest_z_up_mm=float(-a_crest),
        buccal_extent_mm=float(crest_b_max),
        lingual_extent_mm=float(crest_b_min),
        buccolingual_width_mm=float(width),
        available_bone_height_mm=None,
        ridge_tilt_buccolingual_deg=float(tilt_deg),
        bone_point_count=int(verts_loc.shape[0]),
        source="mesh",
    )
    return ctx, est


def _measure_bone_walls_mm(
    ctx: _BoneContext,
    p0: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    min_wall_req_mm: float = 0.0,
) -> Tuple[Optional[float], Optional[float], Optional[float], bool]:
    """Do chinh xac be day thanh xuong ngoai (+b), trong (-b) va chu vi 360 do doc toan bo chieu dai.

    Tra ``(buccal_wall_mm, lingual_wall_mm, min_radial_wall_mm, inside_vertical_bounds)``.
    Tra ``None`` khi khong du bang chung hinh hoc de do (fail closed).
    """
    m_perp, b_perp = _local_transverse_basis(u)

    apex = p0 + length_mm * u
    # Tinh chinh xac gioi han dung cua hai vanh tron platform va chop khi implant nghieng.
    sin_theta = math.sqrt(max(0.0, 1.0 - min(1.0, float(u[2]) * float(u[2]))))
    z_min_solid = min(float(p0[2]) - r0 * sin_theta, float(apex[2]) - r1 * sin_theta)
    z_max_solid = max(float(p0[2]) + r0 * sin_theta, float(apex[2]) + r1 * sin_theta)
    inside_vert = (
        z_min_solid >= ctx.a_crest_mm - 1.0e-6
        and z_max_solid <= ctx.a_base_mm + 1.0e-6
    )

    if ctx.source == "mesh":
        assert (
            ctx.verts_local is not None
            and ctx.tri_a is not None
            and ctx.tri_e1 is not None
            and ctx.tri_e2 is not None
            and ctx.tri_n is not None
        )
        fracs = (0.002, 0.05, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 0.95, 0.998)
        # 16 tia phan bo deu 360 do trong mat phang vuong goc truc implant (bat ca MD va goc cheo lom).
        angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        radial_dirs = np.cos(angles)[:, None] * b_perp[None, :] + np.sin(angles)[:, None] * m_perp[None, :]
        min_buccal = math.inf
        min_lingual = math.inf
        min_radial = math.inf
        is_closed = len(ctx.closed_components) > 0
        for f_t in fracs:
            c_k = p0 + (f_t * length_mm) * u
            r_k = r0 + (r1 - r0) * f_t
            if is_closed and not _winding_inside_closed(c_k, ctx.verts_local, ctx.closed_components):
                # Tam implant da ra ngoai khoi xuong kin.
                d_out = float(np.min(_frustum_sd_local(ctx.verts_local - p0[None, :], u, length_mm, r0, r1)))
                pen = -max(r_k + 0.01, abs(d_out))
                return pen, pen, pen, False
            hits = _ray_mesh_radial_min_hits_mm(c_k, radial_dirs, ctx.tri_a, ctx.tri_e1, ctx.tri_e2, ctx.tri_n)
            if hits is None:
                return None, None, None, inside_vert
            walls = hits - r_k
            min_buccal = min(min_buccal, float(walls[0]))
            min_lingual = min(min_lingual, float(walls[8]))
            w_min = float(np.min(walls))
            if w_min < min_radial:
                min_radial = w_min
        return float(min_buccal), float(min_lingual), float(min_radial), inside_vert

    # Point-cloud mode: kiem tra thanh ngoai-trong theo dai gan-xa doi xung (bat cho eo hep cuc bo)
    # va bien gan-xa tong the quanh implant.
    pts = ctx.points_local
    assert pts is not None
    r_max = max(r0, r1)
    slice_half = min(2.5, max(0.75, 0.85 * ctx.median_spacing_mm))
    # Giu md_half vuot xa (r_max + min_wall_req_mm) hon it nhat 2 buoc luoi de khong cat nham
    # bien gan-xa do nhieu so hoc SE(3) tren dam diem deu.
    md_half = max(
        r_max + min_wall_req_mm + 2.0 * ctx.median_spacing_mm + 1.0,
        4.0 * ctx.median_spacing_mm,
    )
    bin_w = max(0.5, 1.05 * ctx.median_spacing_mm)
    rel0 = pts - p0[None, :]
    m_all = rel0 @ m_perp
    in_md = np.abs(m_all) <= md_half
    if int(np.count_nonzero(in_md)) < 2:
        return None, None, None, False
    rel_md = rel0[in_md]
    t_ax = rel_md @ u
    m_sub = m_all[in_md]
    b_all = rel_md @ b_perp
    min_buccal = math.inf
    min_lingual = math.inf
    min_radial = math.inf
    for i in range(11):
        f_t = i / 10.0
        t_k = f_t * length_mm
        r_k = r0 + (r1 - r0) * f_t
        sl_mask = np.abs(t_ax - t_k) <= slice_half
        if int(np.count_nonzero(sl_mask)) < 2:
            return None, None, None, False
        m_sl = m_sub[sl_mask]
        b_sl = b_all[sl_mask]
        # Bien gan-xa (mesiodistal).
        md_pos = float(np.max(m_sl)) - r_k
        md_neg = float(-np.min(m_sl)) - r_k
        min_radial = min(min_radial, md_pos, md_neg)
        # Dai trung tam de bao cao thanh ngoai (+b) va trong (-b).
        center_mask = np.abs(m_sl) <= max(0.55 * bin_w, 0.5)
        if int(np.count_nonzero(center_mask)) >= 2:
            b_ctr = b_sl[center_mask]
            cb_w = float(np.max(b_ctr)) - r_k
            cl_w = float(-np.min(b_ctr)) - r_k
            min_buccal = min(min_buccal, cb_w)
            min_lingual = min(min_lingual, cl_w)
            min_radial = min(min_radial, cb_w, cl_w)
        else:
            cb_w = float(np.max(b_sl)) - r_k
            cl_w = float(-np.min(b_sl)) - r_k
            min_buccal = min(min_buccal, cb_w)
            min_lingual = min(min_lingual, cl_w)
            min_radial = min(min_radial, cb_w, cl_w)
        # Kiem tra cac dai gan-xa ben canh chong lap len than implant (bat eo xuong cuc bo).
        k_max = int(math.ceil(r_k / bin_w))
        for k_bin in range(1, k_max + 1):
            m_lo = (k_bin - 0.5) * bin_w
            m_hi = (k_bin + 0.5) * bin_w
            if m_lo >= r_k:
                break
            chord_half = math.sqrt(max(0.0, r_k * r_k - m_lo * m_lo))
            for sgn in (1.0, -1.0):
                b_mask = (sgn * m_sl > m_lo) & (sgn * m_sl <= m_hi)
                if int(np.count_nonzero(b_mask)) >= 2:
                    b_bin = b_sl[b_mask]
                    min_radial = min(
                        min_radial,
                        float(np.max(b_bin)) - chord_half,
                        float(-np.min(b_bin)) - chord_half,
                    )
    return float(min_buccal), float(min_lingual), float(min_radial), inside_vert


# ---------------------------------------------------------------------------
# Stage 2 evaluation & transparent scoring (local frame)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _HazardContext:
    canal_poly: Optional[np.ndarray]
    sinus_pts: Optional[np.ndarray]
    sinus_median_spacing_mm: Optional[float]
    sinus_mesh: Optional[Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]]
    roots_pts: Optional[np.ndarray]
    root_meshes: Tuple[Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]], ...]
    crown_center_local: Optional[np.ndarray]
    crown_axis_local: Optional[np.ndarray]


@dataclass(frozen=True)
class _PoseEval:
    size: ImplantSizeOption
    q: Tuple[float, float, float, float, float]
    p0_local: np.ndarray
    u_local: np.ndarray
    graft_type: str
    canal_clearance_mm: Optional[float]
    sinus_clearance_mm: Optional[float]
    adjacent_root_clearance_mm: Optional[float]
    buccal_wall_mm: Optional[float]
    lingual_wall_mm: Optional[float]
    min_bone_wall_mm: Optional[float]
    prosthetic_angle_deg: float
    platform_offset_mm: float
    composite_score: float
    score_breakdown: Dict[str, float]
    blocking_reasons: Tuple[str, ...]
    violation_penalty: float
    is_safe: bool


def _axis_from_angles(alpha_deg: float, beta_deg: float) -> np.ndarray:
    v = np.array(
        [math.tan(math.radians(alpha_deg)), math.tan(math.radians(beta_deg)), 1.0],
        dtype=np.float64,
    )
    return v / float(np.linalg.norm(v))


def _angles_from_axis(u_loc: np.ndarray) -> Tuple[float, float]:
    ca = max(1.0e-6, float(u_loc[2]))
    alpha = math.degrees(math.atan2(float(u_loc[0]), ca))
    beta = math.degrees(math.atan2(float(u_loc[1]), ca))
    return alpha, beta


def _evaluate_pose(
    size: ImplantSizeOption,
    q: Tuple[float, float, float, float, float],
    anchor_local: np.ndarray,
    bone: _BoneContext,
    hazards: _HazardContext,
    config: AIProposerConfig,
    *,
    exact_closed_bone_check: bool = False,
) -> _PoseEval:
    dm, db, da, alpha_deg, beta_deg = q
    p0 = anchor_local + np.array([dm, db, da], dtype=np.float64)
    u = _axis_from_angles(alpha_deg, beta_deg)
    r0 = 0.5 * size.diameter_mm
    r1 = 0.5 * (size.apex_diameter_mm if size.apex_diameter_mm is not None else size.diameter_mm)
    length_mm = size.length_mm

    # 1. Exact bone wall measurements (including tilted rims & 360-degree radial / MD walls).
    buccal_w, lingual_w, radial_w, inside_vert = _measure_bone_walls_mm(
        bone, p0, u, length_mm, r0, r1, min_wall_req_mm=config.min_bone_wall_mm
    )
    min_wall: Optional[float] = None
    if buccal_w is not None and lingual_w is not None and radial_w is not None:
        min_wall = min(buccal_w, lingual_w, radial_w)

    # 2. Exact hazard clearances.
    canal_clr: Optional[float] = None
    if hazards.canal_poly is not None:
        canal_clr = _frustum_to_polyline_clearance_mm(
            p0, u, length_mm, r0, r1, hazards.canal_poly, tube_radius_mm=config.canal_radius_mm
        )

    sinus_clr: Optional[float] = None
    sinus_vals: List[float] = []
    if hazards.sinus_pts is not None:
        sinus_vals.append(
            _frustum_to_sinus_points_clearance_mm(
                p0,
                u,
                length_mm,
                r0,
                r1,
                hazards.sinus_pts,
                median_spacing_mm=hazards.sinus_median_spacing_mm,
            )
        )
    if hazards.sinus_mesh is not None:
        sv, sf, sc = hazards.sinus_mesh
        sinus_vals.append(
            _frustum_to_mesh_clearance_mm(p0, u, length_mm, r0, r1, sv, sf, sc, axial_pierce_check=True)
        )
    if sinus_vals:
        sinus_clr = min(sinus_vals)

    root_clr: Optional[float] = None
    root_vals: List[float] = []
    if hazards.roots_pts is not None:
        root_vals.append(_frustum_to_points_clearance_mm(p0, u, length_mm, r0, r1, hazards.roots_pts))
    for rv, rf, rc in hazards.root_meshes:
        root_vals.append(_frustum_to_mesh_clearance_mm(p0, u, length_mm, r0, r1, rv, rf, rc))
    if root_vals:
        root_clr = min(root_vals)

    # 3. Prosthetic alignment (tai su dung ivn.knowledge.corrections.angle_deg).
    ref_axis = hazards.crown_axis_local if hazards.crown_axis_local is not None else np.array([0.0, 0.0, 1.0])
    pros_angle = float(angle_deg(u, ref_axis))
    target_mb = hazards.crown_center_local[:2] if hazards.crown_center_local is not None else np.zeros(2)
    plat_offset = float(math.hypot(float(p0[0] - target_mb[0]), float(p0[1] - target_mb[1])))

    # 4. Hard safety gates (fail-closed!).
    reasons: List[str] = []
    violation = 0.0
    graft_type = "none"

    if not inside_vert:
        reasons.append("Chiều dài hoặc vị trí implant vượt ngoài biên xương theo trục đứng")
        sin_theta = math.sqrt(max(0.0, 1.0 - min(1.0, float(u[2]) * float(u[2]))))
        z_min_solid = min(float(p0[2]) - r0 * sin_theta, float(p0[2] + length_mm * u[2]) - r1 * sin_theta)
        z_max_solid = max(float(p0[2]) + r0 * sin_theta, float(p0[2] + length_mm * u[2]) + r1 * sin_theta)
        apex_over = max(0.0, z_max_solid - bone.a_base_mm)
        crest_over = max(0.0, bone.a_crest_mm - z_min_solid)
        violation += 5.0 + apex_over + crest_over

    if buccal_w is None or lingual_w is None or min_wall is None:
        reasons.append("Không đủ dữ liệu xương bao quanh để đo thành xương ngoài-trong")
        violation += 10.0
    else:
        if buccal_w < config.min_bone_wall_mm:
            reasons.append(
                f"Thành xương ngoài mỏng ({buccal_w:.2f} mm < {config.min_bone_wall_mm:.2f} mm)"
            )
            violation += 3.0 * (config.min_bone_wall_mm - buccal_w)
        if lingual_w < config.min_bone_wall_mm:
            reasons.append(
                f"Thành xương trong mỏng ({lingual_w:.2f} mm < {config.min_bone_wall_mm:.2f} mm)"
            )
            violation += 3.0 * (config.min_bone_wall_mm - lingual_w)
        if min_wall < config.min_bone_wall_mm and buccal_w >= config.min_bone_wall_mm and lingual_w >= config.min_bone_wall_mm:
            reasons.append(
                f"Thành xương chu vi và gần-xa mỏng ({min_wall:.2f} mm < {config.min_bone_wall_mm:.2f} mm)"
            )
            violation += 3.0 * (config.min_bone_wall_mm - min_wall)

    # Kiem tra chong lan chinh xac voi tam giac bien cua luoi xuong kin o buoc re-audit
    # (truyen closed_components=() vi tam implant da duoc xac nhan nam trong khoi xuong;
    # chi bat truong hop than implant cham/xuyen qua mat bien vo xuong giua cac tia).
    if (
        exact_closed_bone_check
        and len(reasons) == 0
        and bone.source == "mesh"
        and len(bone.closed_components) > 0
        and bone.verts_local is not None
        and bone.faces is not None
    ):
        eps = min(0.05, 0.01 * length_mm)
        if length_mm > 2.0 * eps:
            p0_in = p0 + eps * u
            dr_f = (r1 - r0) * (eps / length_mm)
            solid_in = ImplantSolid(
                "candidate_inset",
                (float(p0_in[0]), float(p0_in[1]), float(p0_in[2])),
                (float(u[0]), float(u[1]), float(u[2])),
                length_mm - 2.0 * eps,
                2.0 * (r0 + dr_f),
                2.0 * (r1 - dr_f),
            )
            res_bone = _solid_mesh_distance_mm(solid_in, bone.verts_local, bone.faces, ())
            if res_bone.overlap:
                reasons.append("Thân implant xuyên thủng bề mặt lưới xương kín")
                violation += 8.0

    if canal_clr is not None and canal_clr < config.min_canal_mm:
        reasons.append(
            f"Khoảng cách tới ống thần kinh răng dưới không đạt ({canal_clr:.2f} mm < {config.min_canal_mm:.2f} mm)"
        )
        violation += 5.0 * (config.min_canal_mm - canal_clr)

    if root_clr is not None and root_clr < config.min_root_mm:
        reasons.append(
            f"Khoảng cách tới chân răng kế cận không đạt ({root_clr:.2f} mm < {config.min_root_mm:.2f} mm)"
        )
        violation += 4.0 * (config.min_root_mm - root_clr)

    sinus_lift_needed = False
    if sinus_clr is not None and sinus_clr < config.min_sinus_mm:
        if config.allow_sinus_lift:
            sinus_lift_needed = True
            graft_type = config.sinus_lift_type
        else:
            reasons.append(
                f"Khoảng cách tới sàn xoang hàm trên không đạt ({sinus_clr:.2f} mm < {config.min_sinus_mm:.2f} mm)"
            )
            violation += 4.0 * (config.min_sinus_mm - sinus_clr)

    # 5. Transparent bounded scoring breakdown (all components in [0, 1]).
    if buccal_w is not None and lingual_w is not None and min_wall is not None:
        wall_margin = max(0.0, min_wall - config.min_bone_wall_mm)
        wall_depth_term = min(wall_margin, 2.0) / 2.0
        denom_sym = max(max(buccal_w, 0.0) + max(lingual_w, 0.0), 1.0e-6)
        symmetry_term = max(0.0, 1.0 - abs(buccal_w - lingual_w) / denom_sym)
        bone_score = 0.55 * wall_depth_term + 0.45 * symmetry_term
    else:
        bone_score = 0.0

    if pros_angle <= config.angle_soft_deg:
        if config.angle_soft_deg <= 1.0e-9:
            ang_score = 1.0 if pros_angle <= 1.0e-9 else 0.0
        else:
            ang_score = 1.0 - 0.30 * (pros_angle / config.angle_soft_deg)
    elif pros_angle <= config.angle_steep_deg:
        span = max(config.angle_steep_deg - config.angle_soft_deg, 1.0e-6)
        ang_score = 0.70 - 0.45 * ((pros_angle - config.angle_soft_deg) / span)
    else:
        ang_score = max(0.0, 0.25 - 0.025 * (pros_angle - config.angle_steep_deg))
    offset_scale = max(config.max_platform_offset_mm, 1.0)
    offset_term = max(0.0, 1.0 - plat_offset / offset_scale)
    pros_score = 0.75 * ang_score + 0.25 * offset_term

    if root_clr is not None:
        root_score = min(max(root_clr - config.min_root_mm, 0.0), 2.5) / 2.5
    else:
        root_score = 0.5

    apical_terms: List[float] = []
    if canal_clr is not None:
        apical_terms.append(min(max(canal_clr - config.min_canal_mm, 0.0), 3.0) / 3.0)
    if sinus_clr is not None:
        if sinus_lift_needed:
            apical_terms.append(0.20)
        else:
            apical_terms.append(min(max(sinus_clr - config.min_sinus_mm, 0.0), 3.0) / 3.0)
    hazard_apical_score = min(apical_terms) if apical_terms else 0.5

    depth_term = max(0.0, 1.0 - min(abs(da), 2.0) / 2.0)
    length_term = min(length_mm / 10.0, 1.0)
    depth_length_score = 0.60 * depth_term + 0.40 * length_term

    composite = (
        _SCORE_WEIGHTS["bone_centering"] * bone_score
        + _SCORE_WEIGHTS["prosthetic_alignment"] * pros_score
        + _SCORE_WEIGHTS["root_clearance"] * root_score
        + _SCORE_WEIGHTS["hazard_apical"] * hazard_apical_score
        + _SCORE_WEIGHTS["depth_and_length"] * depth_length_score
    )
    breakdown: Dict[str, float] = {
        "bone_centering": float(bone_score),
        "prosthetic_alignment": float(pros_score),
        "root_clearance": float(root_score),
        "hazard_apical": float(hazard_apical_score),
        "depth_and_length": float(depth_length_score),
        "sinus_lift_flagged": 1.0 if sinus_lift_needed else 0.0,
        "root_measured": 1.0 if root_clr is not None else 0.0,
        "canal_measured": 1.0 if canal_clr is not None else 0.0,
        "sinus_measured": 1.0 if sinus_clr is not None else 0.0,
    }
    return _PoseEval(
        size=size,
        q=q,
        p0_local=p0,
        u_local=u,
        graft_type=graft_type,
        canal_clearance_mm=canal_clr,
        sinus_clearance_mm=sinus_clr,
        adjacent_root_clearance_mm=root_clr,
        buccal_wall_mm=buccal_w,
        lingual_wall_mm=lingual_w,
        min_bone_wall_mm=min_wall,
        prosthetic_angle_deg=pros_angle,
        platform_offset_mm=plat_offset,
        composite_score=float(composite),
        score_breakdown=breakdown,
        blocking_reasons=tuple(reasons),
        violation_penalty=float(violation),
        is_safe=(len(reasons) == 0),
    )


def _rank_key_eval(ev: _PoseEval) -> Tuple[int, float, float, float, float, float, Tuple[float, ...]]:
    q_key = tuple(round(x, 6) for x in ev.q)
    apex_d = ev.size.apex_diameter_mm if ev.size.apex_diameter_mm is not None else ev.size.diameter_mm
    if ev.is_safe:
        return (0, -round(ev.composite_score, 9), ev.size.diameter_mm, ev.size.length_mm, apex_d, round(ev.prosthetic_angle_deg, 6), q_key)
    return (1, round(ev.violation_penalty, 9), -round(ev.composite_score, 9), ev.size.diameter_mm, ev.size.length_mm, apex_d, q_key)


def _is_strictly_better(cand: _PoseEval, current: _PoseEval) -> bool:
    if cand.is_safe and not current.is_safe:
        return True
    if not cand.is_safe and current.is_safe:
        return False
    if cand.is_safe:
        return cand.composite_score > current.composite_score + _IMPROVE_TOL
    if cand.violation_penalty < current.violation_penalty - _IMPROVE_TOL:
        return True
    if abs(cand.violation_penalty - current.violation_penalty) <= _IMPROVE_TOL:
        return cand.composite_score > current.composite_score + _IMPROVE_TOL
    return False


# ---------------------------------------------------------------------------
# Stage 1: Deterministic grid + bounded coordinate & Nelder-Mead refinement
# ---------------------------------------------------------------------------

def _clamp_q(
    q: Sequence[float],
    lo: Tuple[float, ...],
    hi: Tuple[float, ...],
    max_tilt_deg: float,
) -> Tuple[float, float, float, float, float]:
    c = [max(lo[i], min(hi[i], float(q[i]))) for i in range(5)]
    ta = math.tan(math.radians(c[3]))
    tb = math.tan(math.radians(c[4]))
    theta = math.degrees(math.atan(math.hypot(ta, tb)))
    if theta > max_tilt_deg and theta > 1.0e-12:
        scale = math.tan(math.radians(max_tilt_deg)) / math.hypot(ta, tb)
        c[3] = math.degrees(math.atan(ta * scale))
        c[4] = math.degrees(math.atan(tb * scale))
    return (c[0], c[1], c[2], c[3], c[4])


def _optimize_from_seed(
    seed_eval: _PoseEval,
    lo: Tuple[float, ...],
    hi: Tuple[float, ...],
    anchor_local: np.ndarray,
    bone: _BoneContext,
    hazards: _HazardContext,
    config: AIProposerConfig,
    cache: Dict[Tuple[float, ...], _PoseEval],
) -> _PoseEval:
    """Tinh chinh tat dinh bang tim kiem toa do (compass) + Nelder-Mead bi chan."""
    size = seed_eval.size
    max_iter = config.refine_max_iter

    def eval_q(q_raw: Sequence[float]) -> _PoseEval:
        q_c = _clamp_q(q_raw, lo, hi, config.max_tilt_deg)
        key = tuple(round(x, 9) for x in q_c)
        cached = cache.get(key)
        if cached is not None:
            return cached
        res = _evaluate_pose(size, q_c, anchor_local, bone, hazards, config)
        cache[key] = res
        return res

    cur = seed_eval
    pos_step = float(_PROPOSER_BSR_PRESETS["vns_pos_small_mm"])
    ang_step = 0.5 * float(_PROPOSER_BSR_PRESETS["vns_ang_large_deg"])
    steps = [pos_step, pos_step, 0.4, ang_step, ang_step]
    min_steps = [0.02, 0.02, 0.05, 0.1, 0.1]
    evals_used = 0
    max_evals = max(20, max_iter * 4)

    # Buoc 1: Tim kiem toa do tat dinh.
    for _ in range(max_iter):
        if evals_used >= max_evals:
            break
        active = [i for i in range(5) if steps[i] >= min_steps[i] and hi[i] > lo[i]]
        if not active:
            break
        moved = False
        for i in active:
            for sgn in (1.0, -1.0):
                if evals_used >= max_evals:
                    break
                cand_q = list(cur.q)
                cand_q[i] += sgn * steps[i]
                cand_clamped = _clamp_q(cand_q, lo, hi, config.max_tilt_deg)
                if math.dist(cand_clamped, cur.q) <= 1.0e-10:
                    continue
                ev = eval_q(cand_clamped)
                evals_used += 1
                if _is_strictly_better(ev, cur):
                    cur = ev
                    moved = True
                    break
            if moved:
                break
        if not moved:
            steps = [s * 0.5 for s in steps]

    # Buoc 2: Tinh chinh Nelder-Mead tat dinh tren khong gian 5D (dm, db, da, alpha, beta).
    def obj(ev: _PoseEval) -> float:
        if ev.is_safe:
            return -ev.composite_score
        return 100.0 + ev.violation_penalty - 0.01 * ev.composite_score

    simplex_q: List[np.ndarray] = [np.asarray(cur.q, dtype=np.float64)]
    init_delta = (0.25, 0.25, 0.25, 1.0, 1.0)
    for i in range(5):
        v = np.asarray(cur.q, dtype=np.float64)
        if hi[i] > lo[i]:
            step_i = init_delta[i] if (v[i] + init_delta[i] <= hi[i]) else -init_delta[i]
            v[i] = max(lo[i], min(hi[i], v[i] + step_i))
        simplex_q.append(v)
    simplex_ev = [eval_q(v.tolist()) for v in simplex_q]

    nm_iters = max(1, min(25, max_iter // 2))
    for _ in range(nm_iters):
        if evals_used >= max_evals + 40:
            break
        order = sorted(range(6), key=lambda idx: (round(obj(simplex_ev[idx]), 9), idx))
        simplex_q = [simplex_q[idx] for idx in order]
        simplex_ev = [simplex_ev[idx] for idx in order]
        if obj(simplex_ev[0]) < obj(cur) - _IMPROVE_TOL and _is_strictly_better(simplex_ev[0], cur):
            cur = simplex_ev[0]
        if float(np.max(np.linalg.norm(np.vstack(simplex_q) - simplex_q[0][None, :], axis=1))) < 1.0e-3:
            break
        centroid = np.mean(np.vstack(simplex_q[:-1]), axis=0)
        worst = simplex_q[-1]
        xr = np.asarray(_clamp_q((centroid + (centroid - worst)).tolist(), lo, hi, config.max_tilt_deg))
        ev_r = eval_q(xr.tolist())
        evals_used += 1
        fr = obj(ev_r)
        f0 = obj(simplex_ev[0])
        fn1 = obj(simplex_ev[-2])
        fn = obj(simplex_ev[-1])

        if f0 - _IMPROVE_TOL <= fr < fn1 - _IMPROVE_TOL:
            simplex_q[-1], simplex_ev[-1] = xr, ev_r
        elif fr < f0 - _IMPROVE_TOL:
            xe = np.asarray(_clamp_q((centroid + 2.0 * (xr - centroid)).tolist(), lo, hi, config.max_tilt_deg))
            ev_e = eval_q(xe.tolist())
            evals_used += 1
            if obj(ev_e) < fr - _IMPROVE_TOL:
                simplex_q[-1], simplex_ev[-1] = xe, ev_e
            else:
                simplex_q[-1], simplex_ev[-1] = xr, ev_r
        else:
            if fr < fn - _IMPROVE_TOL:
                xc = np.asarray(_clamp_q((centroid + 0.5 * (xr - centroid)).tolist(), lo, hi, config.max_tilt_deg))
            else:
                xc = np.asarray(_clamp_q((centroid + 0.5 * (worst - centroid)).tolist(), lo, hi, config.max_tilt_deg))
            ev_c = eval_q(xc.tolist())
            evals_used += 1
            if obj(ev_c) < min(fr, fn) - _IMPROVE_TOL:
                simplex_q[-1], simplex_ev[-1] = xc, ev_c
            else:
                base = simplex_q[0]
                for i in range(1, 6):
                    sq = np.asarray(_clamp_q((base + 0.5 * (simplex_q[i] - base)).tolist(), lo, hi, config.max_tilt_deg))
                    simplex_q[i] = sq
                    simplex_ev[i] = eval_q(sq.tolist())
                    evals_used += 1

    best_s = min(simplex_ev, key=lambda e: (round(obj(e), 9), _rank_key_eval(e)))
    if _is_strictly_better(best_s, cur):
        cur = best_s
    return cur


def _build_seed_axes(
    hazards: _HazardContext,
    bone: _BoneContext,
    config: AIProposerConfig,
) -> List[Tuple[float, float]]:
    axes: List[Tuple[float, float]] = [(0.0, 0.0)]
    seen = {(0.0, 0.0)}

    def _add(al: float, be: float) -> None:
        ta = math.tan(math.radians(al))
        tb = math.tan(math.radians(be))
        theta = math.degrees(math.atan(math.hypot(ta, tb)))
        if theta > config.max_tilt_deg and theta > 1.0e-12:
            scale = math.tan(math.radians(config.max_tilt_deg)) / math.hypot(ta, tb)
            al = math.degrees(math.atan(ta * scale))
            be = math.degrees(math.atan(tb * scale))
        key = (round(al, 6), round(be, 6))
        if key not in seen:
            seen.add(key)
            axes.append((al, be))

    if hazards.crown_axis_local is not None:
        _add(*_angles_from_axis(hazards.crown_axis_local))
    if abs(bone.ridge_tilt_deg) > 1.0e-3:
        _add(0.0, bone.ridge_tilt_deg)
    for tilt in config.grid_tilt_deg_options:
        if tilt <= 0.0:
            continue
        for k in range(config.grid_azimuth_steps):
            phi = 2.0 * math.pi * k / float(config.grid_azimuth_steps)
            r_tan = math.tan(math.radians(tilt))
            al = math.degrees(math.atan(r_tan * math.cos(phi)))
            be = math.degrees(math.atan(r_tan * math.sin(phi)))
            _add(al, be)
    return axes


def _dedupe_sorted_floats(vals: List[float], tol: float = 1.0e-6) -> List[float]:
    if not vals:
        return []
    ordered = sorted(vals)
    out = [ordered[0]]
    for v in ordered[1:]:
        if abs(v - out[-1]) > tol:
            out.append(v)
    return out


def _build_grid_positions(
    bone: _BoneContext,
    hazards: _HazardContext,
    anchor_local: np.ndarray,
    config: AIProposerConfig,
) -> List[Tuple[float, float, float]]:
    off = config.max_platform_offset_mm
    b_vals: List[float] = [0.0]
    if config.grid_bl_steps > 1 and off > 0.0:
        for v in np.linspace(-off, off, config.grid_bl_steps):
            b_vals.append(float(v))
    if hazards.crown_center_local is not None:
        b_vals.append(max(-off, min(off, float(hazards.crown_center_local[1] - anchor_local[1]))))
    b_unique = _dedupe_sorted_floats(b_vals)

    m_vals: List[float] = [0.0]
    if config.grid_md_steps > 1 and off > 0.0:
        for v in np.linspace(-off, off, config.grid_md_steps):
            m_vals.append(float(v))
    if hazards.crown_center_local is not None:
        m_vals.append(max(-off, min(off, float(hazards.crown_center_local[0] - anchor_local[0]))))
    if hazards.roots_pts is not None:
        mes = hazards.roots_pts[hazards.roots_pts[:, 0] < -1.0e-3]
        dis = hazards.roots_pts[hazards.roots_pts[:, 0] > 1.0e-3]
        if mes.size > 0 and dis.size > 0:
            mid_m = 0.5 * (float(np.max(mes[:, 0])) + float(np.min(dis[:, 0])))
            m_vals.append(max(-off, min(off, mid_m - float(anchor_local[0]))))
    m_unique = _dedupe_sorted_floats(m_vals)

    da_vals: List[float] = [0.0]
    if config.max_depth_shift_mm > 0.0:
        da_vals.append(min(1.0, config.max_depth_shift_mm))
    # Luon dua diem tam (0, 0, 0) len dau tien de giu bat bien tie-break doi xung.
    out: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    seen = {(0.0, 0.0, 0.0)}
    for da in da_vals:
        for dm in m_unique:
            for db in b_unique:
                key = (round(dm, 9), round(db, 9), round(da, 9))
                if key not in seen:
                    seen.add(key)
                    out.append((dm, db, da))
    return out


# ---------------------------------------------------------------------------
# Rationale & formatting (strictly F06-clean Vietnamese)
# ---------------------------------------------------------------------------

def _build_rationale_vi(ev: _PoseEval, config: AIProposerConfig) -> str:
    parts: List[str] = [
        f"Kích thước {ev.size.diameter_mm:g}×{ev.size.length_mm:g} mm",
    ]
    if ev.buccal_wall_mm is not None and ev.lingual_wall_mm is not None:
        parts.append(f"thành ngoài {ev.buccal_wall_mm:.2f} mm, thành trong {ev.lingual_wall_mm:.2f} mm")
    if ev.canal_clearance_mm is not None:
        parts.append(f"cách ống thần kinh {ev.canal_clearance_mm:.2f} mm")
    if ev.sinus_clearance_mm is not None:
        parts.append(f"cách sàn xoang {ev.sinus_clearance_mm:.2f} mm")
    if ev.adjacent_root_clearance_mm is not None:
        parts.append(f"cách chân răng kề {ev.adjacent_root_clearance_mm:.2f} mm")
    parts.append(f"lệch trục phục hình {ev.prosthetic_angle_deg:.1f}°")
    if ev.prosthetic_angle_deg > config.angle_steep_deg:
        parts.append("cảnh báo góc nghiêng lớn")
    elif ev.prosthetic_angle_deg > config.angle_soft_deg:
        parts.append("lưu ý cân nhắc trụ nghiêng")
    if ev.score_breakdown.get("sinus_lift_flagged", 0.0) > 0.5:
        parts.append("cần đánh giá nâng xoang hàm trên trước khi thực hiện")
    if ev.is_safe:
        return "Đề xuất nháp AI đạt mọi cổng an toàn hình học: " + ", ".join(parts) + ". Cần bác sĩ xác nhận."
    return "BỊ CHẶN bởi cổng an toàn: " + "; ".join(ev.blocking_reasons) + "."


def _to_public_candidate(ev: _PoseEval, frame: _LocalFrame, rank: int, config: AIProposerConfig) -> AIImplantCandidate:
    plan = ImplantPlan(
        implant_kind=ev.size.implant_kind,
        diameter_mm=ev.size.diameter_mm,
        length_mm=ev.size.length_mm,
        platform_lps=frame.pt_to_lps(ev.p0_local),
        axis_lps=frame.vec_to_lps(ev.u_local),
        graft_type=ev.graft_type,
        graft_volume_mm3=None,
        catalog_ref=ev.size.catalog_ref,
        apex_diameter_mm=ev.size.apex_diameter_mm,
    )
    return AIImplantCandidate(
        rank=rank if ev.is_safe else 0,
        plan=plan,
        status="SAFE_ESTIMATED" if ev.is_safe else "BLOCKED",
        canal_clearance_mm=ev.canal_clearance_mm,
        sinus_clearance_mm=ev.sinus_clearance_mm,
        adjacent_root_clearance_mm=ev.adjacent_root_clearance_mm,
        buccal_wall_mm=ev.buccal_wall_mm,
        lingual_wall_mm=ev.lingual_wall_mm,
        min_bone_wall_mm=ev.min_bone_wall_mm,
        prosthetic_angle_deg=ev.prosthetic_angle_deg,
        platform_offset_mm=ev.platform_offset_mm,
        composite_score=ev.composite_score,
        score_breakdown=dict(ev.score_breakdown),
        blocking_reasons=ev.blocking_reasons,
        rationale_vi=_build_rationale_vi(ev, config),
    )


def _select_top_k_diverse(safe_evals: List[_PoseEval], top_k: int) -> List[_PoseEval]:
    ordered = sorted(safe_evals, key=_rank_key_eval)
    chosen: List[_PoseEval] = []
    seen_sizes = set()
    # Uu tien moi kich thuoc implant mot phuong an tot nhat truoc.
    for ev in ordered:
        skey = (
            ev.size.diameter_mm,
            ev.size.length_mm,
            ev.size.apex_diameter_mm if ev.size.apex_diameter_mm is not None else ev.size.diameter_mm,
            ev.size.catalog_ref or "",
            ev.size.implant_kind,
        )
        if skey in seen_sizes:
            continue
        chosen.append(ev)
        seen_sizes.add(skey)
        if len(chosen) >= top_k:
            return chosen
    # Neu so kich thuoc it hon top_k, bo sung cac tu the khac biet ro ret.
    for ev in ordered:
        if len(chosen) >= top_k:
            break
        distinct = True
        for prev in chosen:
            pos_dist = float(np.linalg.norm(ev.p0_local - prev.p0_local))
            ang_diff = float(angle_deg(ev.u_local, prev.u_local))
            if (
                ev.size == prev.size
                and pos_dist < 0.4
                and ang_diff < 3.0
            ):
                distinct = False
                break
        if distinct:
            chosen.append(ev)
    return chosen


def _compute_available_height_mm(
    bone: _BoneContext,
    hazards: _HazardContext,
    config: AIProposerConfig,
) -> Optional[float]:
    top_a = bone.a_crest_mm + config.crest_subcrestal_mm
    limits: List[float] = [bone.a_base_mm - top_a]
    if hazards.canal_poly is not None:
        near = hazards.canal_poly[np.abs(hazards.canal_poly[:, 0]) <= 4.0]
        target = near if near.shape[0] > 0 else hazards.canal_poly
        limits.append(float(np.min(target[:, 2])) - config.canal_radius_mm - config.min_canal_mm - top_a)
    if hazards.sinus_pts is not None and not config.allow_sinus_lift:
        near_s = hazards.sinus_pts[np.abs(hazards.sinus_pts[:, 0]) <= 4.0]
        target_s = near_s if near_s.shape[0] > 0 else hazards.sinus_pts
        limits.append(float(np.min(target_s[:, 2])) - config.min_sinus_mm - top_a)
    if hazards.sinus_mesh is not None and not config.allow_sinus_lift:
        sv = hazards.sinus_mesh[0]
        near_sv = sv[np.abs(sv[:, 0]) <= 4.0]
        target_sv = near_sv if near_sv.shape[0] > 0 else sv
        limits.append(float(np.min(target_sv[:, 2])) - config.min_sinus_mm - top_a)
    val = min(limits)
    if not math.isfinite(val):
        return None
    return max(0.0, float(val))


def _dedupe_reason_categories(all_evals: List[_PoseEval]) -> Tuple[str, ...]:
    seen_prefixes = set()
    ordered_reasons: List[str] = []
    # Lay ly do theo ung vien gan an toan nhat truoc de bac si de doc.
    for ev in sorted(all_evals, key=lambda e: (e.violation_penalty, -e.composite_score)):
        for r in ev.blocking_reasons:
            prefix = r.split("(", 1)[0].strip()
            if prefix not in seen_prefixes:
                seen_prefixes.add(prefix)
                ordered_reasons.append(r)
    if not ordered_reasons:
        return ("Không tìm thấy vị trí đặt implant an toàn thỏa mọi ràng buộc hình học",)
    return tuple(ordered_reasons)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def propose_implant_placements(
    *,
    site_center_lps: Sequence[float],
    arch_tangent_lps: Sequence[float],
    occlusal_up_lps: Sequence[float],
    jaw: str,
    site_fdi: int,
    implant_sizes: Sequence[Union[Tuple[float, float], ImplantSizeOption, CatalogItem]],
    bone_points_lps: Optional[Sequence[Sequence[float]]] = None,
    bone_mesh: Optional[Tuple[Sequence[Sequence[float]], Sequence[Sequence[int]]]] = None,
    crown_center_lps: Optional[Sequence[float]] = None,
    crown_axis_lps: Optional[Sequence[float]] = None,
    adjacent_roots_lps: Optional[Sequence[Sequence[float]]] = None,
    adjacent_root_meshes: Optional[Sequence[Tuple[Sequence[Sequence[float]], Sequence[Sequence[int]]]]] = None,
    canal_points_lps: Optional[Sequence[Sequence[float]]] = None,
    sinus_points_lps: Optional[Sequence[Sequence[float]]] = None,
    sinus_mesh: Optional[Tuple[Sequence[Sequence[float]], Sequence[Sequence[int]]]] = None,
    buccal_dir_lps: Optional[Sequence[float]] = None,
    config: Optional[AIProposerConfig] = None,
) -> AIImplantProposalReport:
    """De xuat Top-K vi tri dat implant an toan co kiem dinh toan hoc doc lap (CBCT_LPS, mm)."""
    cfg = AIProposerConfig() if config is None else config
    if type(cfg) is not AIProposerConfig:
        raise AIProposerError("config phai la AIProposerConfig")

    jaw_v, fdi_v = _validate_jaw_and_fdi(jaw, site_fdi)
    sizes = _normalize_size_options(implant_sizes)
    frame = _build_canonical_frame(
        site_center_lps=site_center_lps,
        arch_tangent_lps=arch_tangent_lps,
        occlusal_up_lps=occlusal_up_lps,
        buccal_dir_lps=buccal_dir_lps,
    )

    if bone_points_lps is not None and bone_mesh is not None:
        raise AIProposerError("chi truyen mot trong hai: bone_points_lps hoac bone_mesh")

    # Validate & transform optional crown target.
    crown_center_loc: Optional[np.ndarray] = None
    if crown_center_lps is not None:
        cc = _as_vec3(crown_center_lps, "crown_center_lps")
        crown_center_loc = frame.to_local(cc[None, :])[0]

    crown_axis_loc: Optional[np.ndarray] = None
    if crown_axis_lps is not None:
        ca = _as_unit_vec3(crown_axis_lps, "crown_axis_lps")
        ca_loc = frame.vec_to_local(ca)
        if abs(float(ca_loc[2])) <= _PARALLEL_TOL:
            raise AIProposerError("crown_axis_lps vuong goc voi occlusal_up_lps (khong xac dinh duoc chieu chop)")
        if float(ca_loc[2]) < 0.0:
            ca_loc = -ca_loc
        crown_axis_loc = ca_loc / float(np.linalg.norm(ca_loc))

    # Validate & transform hazards (fail closed on empty/non-finite supplied hazards).
    canal_poly_loc: Optional[np.ndarray] = None
    if canal_points_lps is not None:
        canal_poly_loc = frame.to_local(_as_points_nx3(canal_points_lps, "canal_points_lps", min_points=1))

    roots_pts_loc: Optional[np.ndarray] = None
    if adjacent_roots_lps is not None:
        roots_pts_loc = frame.to_local(_as_points_nx3(adjacent_roots_lps, "adjacent_roots_lps", min_points=1))

    root_meshes_loc: List[Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]] = []
    if adjacent_root_meshes is not None:
        if not isinstance(adjacent_root_meshes, (tuple, list)):
            raise AIProposerError("adjacent_root_meshes phai la danh sach cac cap (vertices, faces)")
        for idx, rm in enumerate(adjacent_root_meshes):
            rv, rf, rc = _as_mesh(rm, f"adjacent_root_meshes[{idx}]")
            root_meshes_loc.append((frame.to_local(rv), rf, rc))

    sinus_pts_loc: Optional[np.ndarray] = None
    sinus_median_spacing_mm: Optional[float] = None
    if sinus_points_lps is not None:
        sinus_pts_loc = frame.to_local(_as_points_nx3(sinus_points_lps, "sinus_points_lps", min_points=1))
        sinus_median_spacing_mm = _median_nn_spacing_mm(sinus_pts_loc)

    sinus_mesh_loc: Optional[Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]] = None
    if sinus_mesh is not None:
        sv, sf, sc = _as_mesh(sinus_mesh, "sinus_mesh")
        sinus_mesh_loc = (frame.to_local(sv), sf, sc)

    hazards = _HazardContext(
        canal_poly=canal_poly_loc,
        sinus_pts=sinus_pts_loc,
        sinus_median_spacing_mm=sinus_median_spacing_mm,
        sinus_mesh=sinus_mesh_loc,
        roots_pts=roots_pts_loc,
        root_meshes=tuple(root_meshes_loc),
        crown_center_local=crown_center_loc,
        crown_axis_local=crown_axis_loc,
    )

    # Validate & estimate bone ridge (insufficient/missing bone -> status="UNKNOWN", fail closed).
    bone_res: Optional[Tuple[_BoneContext, BoneRidgeEstimate]] = None
    unknown_reason: Optional[str] = None
    if bone_mesh is not None:
        bv, bf, bc = _as_mesh(bone_mesh, "bone_mesh")
        bone_res = _estimate_ridge_from_mesh(frame.to_local(bv), bf, bc, frame)
        if bone_res is None:
            unknown_reason = "Lưới xương không đủ biên dạng để xác định mào xương và thành ngoài-trong"
    elif bone_points_lps is not None:
        bpts = _as_points_nx3(bone_points_lps, "bone_points_lps", allow_empty=True)
        bone_res = _estimate_ridge_from_points(frame.to_local(bpts), frame, cfg)
        if bone_res is None:
            unknown_reason = "Dữ liệu điểm bề mặt xương quá ít hoặc suy biến để đo thành xương ngoài-trong"
    else:
        unknown_reason = "Thiếu dữ liệu bề mặt xương (bone_points_lps hoặc bone_mesh)"

    thresholds_dict = cfg.to_dict()
    thresholds_dict["vns_preset_source"] = str(_PROPOSER_BSR_PRESETS["vns_preset_source"])
    thresholds_dict["canal_preset_source"] = str(_PROPOSER_BSR_PRESETS["canal_preset_source"])
    thresholds_dict["sinus_preset_source"] = str(_PROPOSER_BSR_PRESETS["sinus_preset_source"])
    thresholds_dict["bsr_example_canal_radius_mm"] = float(_PROPOSER_BSR_PRESETS["canal_example_radius_mm"])
    thresholds_dict["canal_radius_mode"] = (
        "surface_radius_subtracted"
        if cfg.canal_radius_mm > 0.0
        else ("centerline_only_unpadded" if canal_poly_loc is not None else "no_canal_supplied")
    )
    if bone_res is None:
        reason = unknown_reason or "Không đủ dữ liệu giải phẫu xương để lập đề xuất an toàn"
        return AIImplantProposalReport(
            status="UNKNOWN",
            jaw=jaw_v,
            site_fdi=fdi_v,
            candidates=(),
            blocked_summary=(reason,),
            top_blocked_diagnostics=(),
            ridge_estimate=None,
            evaluated_candidate_count=0,
            safe_candidate_count=0,
            blocked_candidate_count=0,
            thresholds_used=thresholds_dict,
            summary_vi=f"Không thể đề xuất implant tại răng {fdi_v}: {reason}. Cần bổ sung dữ liệu và bác sĩ kiểm tra.",
        )

    bone_ctx, ridge_est_raw = bone_res
    avail_h = _compute_available_height_mm(bone_ctx, hazards, cfg)
    ridge_est = BoneRidgeEstimate(
        ridge_center_local_mm=ridge_est_raw.ridge_center_local_mm,
        ridge_center_lps=ridge_est_raw.ridge_center_lps,
        crest_z_up_mm=ridge_est_raw.crest_z_up_mm,
        buccal_extent_mm=ridge_est_raw.buccal_extent_mm,
        lingual_extent_mm=ridge_est_raw.lingual_extent_mm,
        buccolingual_width_mm=ridge_est_raw.buccolingual_width_mm,
        available_bone_height_mm=avail_h,
        ridge_tilt_buccolingual_deg=ridge_est_raw.ridge_tilt_buccolingual_deg,
        bone_point_count=ridge_est_raw.bone_point_count,
        source=ridge_est_raw.source,
    )

    # Anchor tai tam song ham theo chieu ngoai-trong, tai dinh mao xuong theo truc dung.
    anchor_m = 0.0
    if crown_center_loc is not None:
        anchor_m = max(-cfg.max_platform_offset_mm, min(cfg.max_platform_offset_mm, float(crown_center_loc[0])))
    anchor_local = np.array(
        [anchor_m, bone_ctx.ridge_center_b_mm, bone_ctx.a_crest_mm + cfg.crest_subcrestal_mm],
        dtype=np.float64,
    )

    # Bounds trong he truc cuc bo.
    max_da = max(0.0, min(cfg.max_depth_shift_mm, max(0.0, bone_ctx.a_base_mm - anchor_local[2])))
    lo = (-cfg.max_platform_offset_mm, -cfg.max_platform_offset_mm, 0.0, -cfg.max_tilt_deg, -cfg.max_tilt_deg)
    hi = (cfg.max_platform_offset_mm, cfg.max_platform_offset_mm, max_da, cfg.max_tilt_deg, cfg.max_tilt_deg)

    grid_positions = _build_grid_positions(bone_ctx, hazards, anchor_local, cfg)
    seed_axes = _build_seed_axes(hazards, bone_ctx, cfg)
    # Luon dung mot so truc cot loi (thang, phuc hinh, nghieng theo song ham) trong luoi, sau do them nghieng theo huong.
    all_evals: List[_PoseEval] = []
    safe_evals: List[_PoseEval] = []
    blocked_evals: List[_PoseEval] = []

    for size in sizes:
        cache: Dict[Tuple[float, ...], _PoseEval] = {}
        size_evals: List[_PoseEval] = []
        for dm, db, da in grid_positions:
            for al, be in seed_axes:
                q_c = _clamp_q((dm, db, da, al, be), lo, hi, cfg.max_tilt_deg)
                key = tuple(round(x, 9) for x in q_c)
                if key in cache:
                    continue
                ev = _evaluate_pose(size, q_c, anchor_local, bone_ctx, hazards, cfg)
                cache[key] = ev
                size_evals.append(ev)

        # Chon 2 seed tot nhat cho kich thuoc nay (1 tot nhat chung + 1 khac biet) de tinh chinh.
        size_sorted = sorted(size_evals, key=_rank_key_eval)
        seeds_to_refine: List[_PoseEval] = []
        if size_sorted:
            seeds_to_refine.append(size_sorted[0])
            for cand_s in size_sorted[1:]:
                if (
                    float(np.linalg.norm(cand_s.p0_local - seeds_to_refine[0].p0_local)) >= 0.5
                    or float(angle_deg(cand_s.u_local, seeds_to_refine[0].u_local)) >= 5.0
                ):
                    seeds_to_refine.append(cand_s)
                    break

        for seed_ev in seeds_to_refine:
            _optimize_from_seed(seed_ev, lo, hi, anchor_local, bone_ctx, hazards, cfg, cache)

        # Gom toan bo ung vien da duoc danh gia va kiem dinh doc lap o Stage 2.
        for ev in cache.values():
            all_evals.append(ev)
            if ev.is_safe:
                safe_evals.append(ev)
            else:
                blocked_evals.append(ev)

    # Stage 2: Re-audit doc lap (kem kiem tra chong lan chinh xac voi luoi xuong kin).
    verified_safe: List[_PoseEval] = []
    for ev in safe_evals:
        re_ev = _evaluate_pose(
            ev.size, ev.q, anchor_local, bone_ctx, hazards, cfg, exact_closed_bone_check=True
        )
        if re_ev.is_safe:
            verified_safe.append(re_ev)
        else:
            blocked_evals.append(re_ev)

    if not verified_safe:
        blocked_summary = _dedupe_reason_categories(blocked_evals)
        blocked_sorted = sorted(blocked_evals, key=lambda e: (e.violation_penalty, -e.composite_score))
        diag_top = tuple(
            _to_public_candidate(e, frame, 0, cfg) for e in blocked_sorted[: min(cfg.top_k, len(blocked_sorted))]
        )
        return AIImplantProposalReport(
            status="NO_SAFE_CANDIDATE",
            jaw=jaw_v,
            site_fdi=fdi_v,
            candidates=(),
            blocked_summary=blocked_summary,
            top_blocked_diagnostics=diag_top,
            ridge_estimate=ridge_est,
            evaluated_candidate_count=len(all_evals),
            safe_candidate_count=0,
            blocked_candidate_count=len(blocked_evals),
            thresholds_used=thresholds_dict,
            summary_vi=(
                f"Không có phương án implant an toàn tại răng {fdi_v} sau khi kiểm định "
                f"{len(all_evals)} ứng viên. Lý do chặn chính: {blocked_summary[0]}."
            ),
        )

    top_safe = _select_top_k_diverse(verified_safe, cfg.top_k)
    candidates = tuple(
        _to_public_candidate(ev, frame, rank, cfg) for rank, ev in enumerate(top_safe, 1)
    )
    top = candidates[0]
    blocked_summary = _dedupe_reason_categories(blocked_evals) if blocked_evals else ()
    canal_note = ""
    if canal_poly_loc is not None and cfg.canal_radius_mm == 0.0:
        canal_note = (
            f" (ống thần kinh đang đo theo tâm: canal_radius_mm=0.0; "
            f"có thể đặt bán kính ví dụ bsr_observed={DEFAULT_BSR_CANAL_RADIUS_MM:.2f} mm nếu nhập polyline tâm)."
        )
    return AIImplantProposalReport(
        status="ESTIMATED",
        jaw=jaw_v,
        site_fdi=fdi_v,
        candidates=candidates,
        blocked_summary=blocked_summary,
        top_blocked_diagnostics=(),
        ridge_estimate=ridge_est,
        evaluated_candidate_count=len(all_evals),
        safe_candidate_count=len(verified_safe),
        blocked_candidate_count=len(blocked_evals),
        thresholds_used=thresholds_dict,
        summary_vi=(
            f"Đã đề xuất {len(candidates)} phương án nháp AI an toàn về mặt hình học tại răng {fdi_v} "
            f"(đứng đầu {top.plan.diameter_mm:g}×{top.plan.length_mm:g} mm, lệch trục {top.prosthetic_angle_deg:.1f}°). "
            f"Kết quả chỉ ở mức ước lượng nháp AI và bắt buộc bác sĩ xác nhận trước khi quyết định.{canal_note}"
        ),
    )


__all__ = [
    "FRAME",
    "DEFAULT_MIN_CANAL_MM",
    "DEFAULT_MIN_SINUS_MM",
    "DEFAULT_MIN_ROOT_MM",
    "DEFAULT_MIN_BONE_WALL_MM",
    "DEFAULT_ANGLE_SOFT_DEG",
    "DEFAULT_ANGLE_STEEP_DEG",
    "DEFAULT_TOP_K",
    "DEFAULT_BSR_CANAL_RADIUS_MM",
    "THRESHOLD_SOURCE_LABEL",
    "BSR_THRESHOLD_SOURCE_LABEL",
    "load_proposer_bsr_presets",
    "bsr_observed_proposer_config",
    "AIProposerError",
    "AIProposerConfig",
    "ImplantSizeOption",
    "BoneRidgeEstimate",
    "AIImplantCandidate",
    "AIImplantProposalReport",
    "propose_implant_placements",
]

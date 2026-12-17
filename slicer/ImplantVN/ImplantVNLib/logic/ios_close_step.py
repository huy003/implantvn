"""A11-07: bước đóng lưới IOS hở ở lớp CAD (logic thuần Python, test được ngoài Slicer).

Bọc ``ivn.ios_close``: đóng từng lưới IOS của ca thật thành bản CAD kín (nhãn ESTIMATED, cần bác sĩ xác nhận),
KHÔNG thay lưới gốc trong bundle; kết quả chỉ là nháp, không tự ``approved`` (cổng ReviewGraph giữ nguyên).
Lỗi đóng được ghi lại bằng chữ (fail closed: không có lưới CAD), không chặn việc nạp ca.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ivn import ios_close
from ivn.ios_close import IOSCloseError, IOSCloseParams
from ivn.mesh_ops import MeshOpsError, mesh_topology_report

from .demo_case import MeshData

LABEL_VI = "ƯỚC LƯỢNG (ESTIMATED) — lưới IOS đã đóng ở lớp CAD, cần bác sĩ xác nhận; không phải dữ liệu quét gốc"
CLOSED_SUFFIX = "_CAD_closed"


def _has_bool_elements(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool):
            return True
        if obj.dtype == object:
            return any(_has_bool_elements(item) for item in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_bool_elements(item) for item in obj)
    return False


def _sanitize_close_error(exc: BaseException) -> str:
    """Map exceptions to fixed Vietnamese technical reasons without raw path/PHI echo."""
    if isinstance(exc, IOSCloseError):
        return "IOSCloseError: lưới IOS không đạt điều kiện hình học/tô-pô để đóng an toàn"
    if isinstance(exc, OSError):
        return "OSError: không đọc được cấu hình đóng lưới IOS"
    if isinstance(exc, (ValueError, TypeError)):
        return "ValueError: dữ liệu lưới IOS không hợp lệ"
    return "Error: lỗi không xác định khi đóng lưới IOS"


def _weld_coincident_vertices(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weld coincident vertices within ``<= 1e-9 * max(1.0, scale)`` before topology checks."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    scale = float(np.max(np.abs(v))) if v.size else 1.0
    tol = 1e-9 * max(1.0, scale)
    u, inv_exact = np.unique(v, axis=0, return_inverse=True)
    inv_exact = np.asarray(inv_exact, dtype=np.int64).reshape(-1)
    if len(u) >= 2 and tol > 0.0:
        pairs = cKDTree(u).query_pairs(r=tol, output_type="ndarray")
        if len(pairs) > 0:
            rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
            cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
            graph = coo_matrix(
                (np.ones(len(rows), dtype=np.int8), (rows, cols)),
                shape=(len(u), len(u)),
            )
            n_comp, labels = connected_components(graph, directed=False)
            if n_comp < len(u):
                first_idx = np.full(n_comp, len(u), dtype=np.int64)
                np.minimum.at(first_idx, labels, np.arange(len(u), dtype=np.int64))
                order = np.argsort(first_idx)
                remap_comp = np.empty(n_comp, dtype=np.int64)
                remap_comp[order] = np.arange(n_comp, dtype=np.int64)
                canon_labels = remap_comp[labels]
                u_new = u[first_idx[order]]
                f_new = canon_labels[inv_exact[f]]
                return u_new, np.ascontiguousarray(f_new, dtype=np.int64)
    if len(u) == len(v):
        return v, f
    return u, np.ascontiguousarray(inv_exact[f], dtype=np.int64)


def _check_closed_components_positive_volume(v: np.ndarray, f: np.ndarray) -> None:
    """Reject any closed connected component that has pinch vertices or signed volume <= 1e-9."""
    from ivn.mesh_ops import _build_edge_table, _face_labels, _has_pinch, _signed_volume

    distinct = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    fv = f[distinct]
    if len(fv) == 0:
        raise IOSCloseError("Lưới không có mặt tam giác hợp lệ sau khi gộp đỉnh trùng")
    et = _build_edge_table(fv, len(v))
    n_comp, lab = _face_labels(et)
    edge_first_half = et.order[et.group_start]
    edge_comp = lab[edge_first_half // 3]
    comp_is_open_or_bad = np.zeros(n_comp, dtype=bool)
    bad_edge = et.group_count != 2
    two_mask = et.group_count == 2
    if np.any(two_mask):
        two_starts = et.group_start[two_mask]
        h0 = et.order[two_starts]
        h1 = et.order[two_starts + 1]
        incons = et.a[h0] == et.a[h1]
        if np.any(incons):
            bad_edge[np.flatnonzero(two_mask)[incons]] = True
    if np.any(bad_edge):
        comp_is_open_or_bad[edge_comp[bad_edge]] = True
    for cid in range(n_comp):
        if comp_is_open_or_bad[cid]:
            continue
        fc = fv[lab == cid]
        if len(fc) < 4 or _has_pinch(fc, len(v)):
            raise IOSCloseError("Thành phần lưới kín suy biến hoặc có đỉnh thắt")
        vol_c = float(_signed_volume(v, fc))
        if not math.isfinite(vol_c) or vol_c <= 1e-9:
            raise IOSCloseError("Thành phần lưới kín bị đảo hướng hoặc có thể tích có dấu <= 0")


def is_open(vertices: Any, faces: Any) -> bool:
    """Return True for valid open surface meshes, False for valid closed positive-volume manifolds.

    Raises ``IOSCloseError`` (fail closed) on empty, OOB, bool/float-face, non-finite,
    non-manifold (raw or welded), inconsistent, inverted/mixed-orientation, zero-area,
    or zero-volume degenerate meshes.
    """
    if _has_bool_elements(vertices) or _has_bool_elements(faces):
        raise IOSCloseError("Lưới không chấp nhận kiểu boolean")
    if np.iscomplexobj(vertices) or np.iscomplexobj(faces):
        raise IOSCloseError("Lưới không chấp nhận số phức")
    try:
        v = np.asarray(vertices, dtype=np.float64)
        f_raw = np.asarray(faces)
    except (TypeError, ValueError) as exc:
        raise IOSCloseError("Không chuyển đổi được mảng đỉnh/mặt hợp lệ") from exc
    if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 3 or not np.all(np.isfinite(v)):
        raise IOSCloseError("Đỉnh lưới rỗng hoặc chứa giá trị không hữu hạn")
    if f_raw.ndim != 2 or f_raw.shape[1] != 3 or f_raw.shape[0] < 1:
        raise IOSCloseError("Danh sách mặt lưới rỗng hoặc sai kích thước")
    if f_raw.dtype.kind not in "iu":
        raise IOSCloseError("Chỉ số mặt lưới phải là số nguyên")
    f = f_raw.astype(np.int64, copy=False)
    if int(f.min()) < 0 or int(f.max()) >= int(v.shape[0]):
        raise IOSCloseError("Chỉ số đỉnh mặt lưới vượt ngoài phạm vi số đỉnh")

    v_weld, f_weld = _weld_coincident_vertices(v, f)
    try:
        rep = mesh_topology_report(v_weld, f_weld)
        rep_raw = mesh_topology_report(v, f)
    except (MeshOpsError, ValueError, TypeError) as exc:
        raise IOSCloseError("Tô-pô lưới không hợp lệ") from exc
    if (
        rep.n_nonmanifold_edges > 0
        or rep.n_inconsistent_edges > 0
        or rep_raw.n_nonmanifold_edges > 0
        or rep_raw.n_inconsistent_edges > 0
    ):
        raise IOSCloseError("Lưới không đa tạp hoặc định hướng cạnh mâu thuẫn")
    if not math.isfinite(float(rep.surface_area)) or float(rep.surface_area) <= 1e-12:
        raise IOSCloseError("Lưới suy biến có diện tích bề mặt bằng 0")
    _check_closed_components_positive_volume(v_weld, f_weld)
    if rep.n_boundary_edges > 0:
        return True
    if (
        not rep.is_closed_manifold
        or rep.n_index_degenerate_faces > 0
        or rep.n_zero_area_faces > 0
        or rep.signed_volume is None
        or not math.isfinite(float(rep.signed_volume))
        or float(rep.signed_volume) <= 1e-9
        or not rep_raw.is_closed_manifold
        or rep_raw.n_index_degenerate_faces > 0
        or rep_raw.n_zero_area_faces > 0
    ):
        raise IOSCloseError("Lưới kín không phải đa tạp hướng dương hợp lệ hoặc chưa gộp đỉnh trùng")
    return False


def close_mesh_data(mesh: MeshData, params: Optional[IOSCloseParams] = None) -> Dict[str, Any]:
    """``{"ok": True, "mesh": MeshData, "report": dict}`` hoặc ``{"ok": False, "error": str}``; không raise."""
    try:
        if mesh is None or not hasattr(mesh, "vertices_lps") or not hasattr(mesh, "faces"):
            raise IOSCloseError("Thiếu dữ liệu lưới IOS")
        if _has_bool_elements(mesh.vertices_lps) or _has_bool_elements(mesh.faces):
            raise IOSCloseError("Lưới không chấp nhận kiểu boolean")
        if np.iscomplexobj(mesh.vertices_lps) or np.iscomplexobj(mesh.faces):
            raise IOSCloseError("Lưới không chấp nhận số phức")
        if np.asarray(mesh.faces).dtype.kind not in "iu":
            raise IOSCloseError("Chỉ số mặt lưới phải là số nguyên")
        p = params if params is not None else ios_close.load_preset(ios_close.default_preset_path())
        v, f, rep = ios_close.close_open_scan(mesh.vertices_lps, mesh.faces, params=p)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": _sanitize_close_error(exc), "status": "UNKNOWN"}
    out = MeshData(name=mesh.name + CLOSED_SUFFIX, vertices_lps=v, faces=f)
    return {"ok": True, "mesh": out, "report": rep.as_dict(), "label_vi": LABEL_VI}


def _mesh_content_sha256(mesh: Any) -> Optional[str]:
    """Compute strict content SHA-256 fingerprint of a ``MeshData`` in ``CBCT_LPS``."""
    if mesh is None or not hasattr(mesh, "vertices_lps") or not hasattr(mesh, "faces"):
        return None
    if _has_bool_elements(mesh.vertices_lps) or _has_bool_elements(mesh.faces):
        return None
    if np.iscomplexobj(mesh.vertices_lps) or np.iscomplexobj(mesh.faces):
        return None
    try:
        v = np.ascontiguousarray(np.asarray(mesh.vertices_lps, dtype=np.float64))
        f_raw = np.asarray(mesh.faces)
    except (TypeError, ValueError):
        return None
    if f_raw.dtype.kind not in "iu" or v.ndim != 2 or v.shape[1] != 3 or not np.all(np.isfinite(v)):
        return None
    f = np.ascontiguousarray(f_raw.astype(np.int64, copy=False))
    if f.ndim != 2 or f.shape[1] != 3:
        return None
    # Normalize -0.0 -> +0.0 before byte hashing for platform-independent float64 representation.
    v_norm = np.where(v == 0.0, 0.0, v)
    h = hashlib.sha256()
    h.update(str(getattr(mesh, "name", "")).encode("utf-8"))
    h.update(b"\x00")
    h.update(repr(v_norm.shape).encode("ascii"))
    h.update(b"\x00")
    h.update(v_norm.tobytes())
    h.update(b"\x00")
    h.update(repr(f.shape).encode("ascii"))
    h.update(b"\x00")
    h.update(f.tobytes())
    for extra_attr in ("frame", "revision", "transform_revision"):
        val = getattr(mesh, extra_attr, None)
        if val is not None:
            h.update(b"\x00")
            h.update(f"{extra_attr}={val!r}".encode("utf-8"))
    return h.hexdigest()


def _json_fingerprint_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else str(val)
    if isinstance(val, np.ndarray):
        arr = np.ascontiguousarray(val)
        return {"shape": list(arr.shape), "dtype": str(arr.dtype), "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}
    if isinstance(val, (list, tuple)):
        return [_json_fingerprint_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _json_fingerprint_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    return repr(val)


def _bundle_context_fingerprint(bundle: Any, params: Optional[IOSCloseParams]) -> Optional[str]:
    """Bind cache entries to case/frame/transform revision AND closure settings (P0-08)."""
    try:
        eff_params = params if params is not None else ios_close.load_preset(ios_close.default_preset_path())
        params_dict = asdict(eff_params)
    except Exception:  # noqa: BLE001
        return None

    ctx: Dict[str, Any] = {"params": _json_fingerprint_value(params_dict), "bundle": {}, "meta": {}}
    for attr_name in (
        "case_id",
        "case_key",
        "frame",
        "revision",
        "transform_revision",
        "pose_revision",
        "reg_revision",
        "reg_transform_lps",
        "ios_to_lps",
        "transform_lps",
    ):
        val = getattr(bundle, attr_name, None)
        if val is not None:
            ctx["bundle"][attr_name] = _json_fingerprint_value(val)
    meta = getattr(bundle, "meta", None)
    if isinstance(meta, dict):
        for meta_key in (
            "case_id",
            "case_key",
            "frame",
            "revision",
            "transform_revision",
            "pose_revision",
            "reg_revision",
            "reg_transform_lps",
            "ios_transform_lps",
        ):
            if meta_key in meta:
                ctx["meta"][meta_key] = _json_fingerprint_value(meta[meta_key])
    raw = json.dumps(ctx, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _closure_cache_signature(mesh_sha: Optional[str], ctx_sha: Optional[str]) -> Optional[str]:
    if mesh_sha is None or ctx_sha is None:
        return None
    return hashlib.sha256(f"{mesh_sha}:{ctx_sha}".encode("utf-8")).hexdigest()


def _is_valid_cached_closure(
    name: str,
    expected_sig: Optional[str],
    cad: Any,
    info: Any,
) -> bool:
    """Verify both cached report & closed mesh match source/context signature and closed topology."""
    if expected_sig is None or not isinstance(cad, dict) or not isinstance(info, dict):
        return False
    rep = info.get(name)
    cached_mesh = cad.get(name)
    if not isinstance(rep, dict) or cached_mesh is None:
        return False
    if rep.get("status") != "ESTIMATED" or rep.get("source_sha256") != expected_sig:
        return False
    expected_out_sha = rep.get("closed_sha256")
    if not isinstance(expected_out_sha, str) or not expected_out_sha:
        return False
    if _mesh_content_sha256(cached_mesh) != expected_out_sha:
        return False
    try:
        return is_open(cached_mesh.vertices_lps, cached_mesh.faces) is False
    except IOSCloseError:
        return False


def close_bundle_meshes(bundle: Any, params: Optional[IOSCloseParams] = None, *, force: bool = False) -> Dict[str, Dict[str, Any]]:
    """Đóng mọi lưới hở của bundle -> ``bundle.cad_meshes[name]`` và ``bundle.meta["ios_close"][name]`` (JSON-safe)."""
    cad = getattr(bundle, "cad_meshes", None)
    if not isinstance(cad, dict):
        cad = {}
        bundle.cad_meshes = cad
    meta = getattr(bundle, "meta", None)
    if not isinstance(meta, dict):
        meta = {}
        bundle.meta = meta
    info = meta.get("ios_close")
    if not isinstance(info, dict):
        info = {}
        meta["ios_close"] = info

    meshes = list(getattr(bundle, "meshes", ()) or ())
    name_counts: Dict[Any, int] = {}
    for m in meshes:
        m_name = getattr(m, "name", None)
        if m_name is not None:
            name_counts[m_name] = name_counts.get(m_name, 0) + 1
    active_names = set(name_counts.keys())
    ambiguous_names = {k for k, cnt in name_counts.items() if cnt > 1}
    for stale_key in list(cad.keys()):
        if stale_key not in active_names:
            cad.pop(stale_key, None)
    for stale_key in list(info.keys()):
        if stale_key not in active_names:
            info.pop(stale_key, None)
    for dup_name in ambiguous_names:
        cad.pop(dup_name, None)
        info[dup_name] = {
            "status": "UNKNOWN",
            "error": "IOSCloseError: trùng tên lưới trong bundle — không xác định được lưới nguồn",
        }

    ctx_sha = _bundle_context_fingerprint(bundle, params)
    for m in meshes:
        if getattr(m, "name", None) in ambiguous_names:
            continue
        try:
            mesh_is_open = is_open(m.vertices_lps, m.faces)
        except IOSCloseError as exc:
            cad.pop(m.name, None)
            info[m.name] = {"status": "UNKNOWN", "error": _sanitize_close_error(exc)}
            continue
        sig = _closure_cache_signature(_mesh_content_sha256(m), ctx_sha)
        if not mesh_is_open:
            cad.pop(m.name, None)
            not_needed: Dict[str, Any] = {"status": "NOT_NEEDED", "reason": "lưới đã kín"}
            if sig is not None:
                not_needed["source_sha256"] = sig
            info[m.name] = not_needed
            continue
        if not force and _is_valid_cached_closure(m.name, sig, cad, info):
            continue
        cad.pop(m.name, None)
        info.pop(m.name, None)
        res = close_mesh_data(m, params)
        if res["ok"]:
            closed_mesh = res["mesh"]
            out_sha = _mesh_content_sha256(closed_mesh)
            try:
                closed_valid = out_sha is not None and is_open(closed_mesh.vertices_lps, closed_mesh.faces) is False
            except IOSCloseError:
                closed_valid = False
            if closed_valid and sig is not None and out_sha is not None:
                rep_entry = dict(res["report"])
                rep_entry["source_sha256"] = sig
                rep_entry["closed_sha256"] = out_sha
                cad[m.name] = closed_mesh
                info[m.name] = rep_entry
            elif closed_valid:
                cad[m.name] = closed_mesh
                info[m.name] = dict(res["report"])
            else:
                cad.pop(m.name, None)
                info[m.name] = {
                    "status": "UNKNOWN",
                    "error": "IOSCloseError: lưới IOS đã đóng không vượt qua kiểm định đa tạp kín",
                }
        else:
            cad.pop(m.name, None)
            info[m.name] = {"status": "UNKNOWN", "error": res["error"]}
    return info


def cad_mesh_for(bundle: Any, name: str, params: Optional[IOSCloseParams] = None) -> Optional[MeshData]:
    """Lưới dùng cho CAD (offset/SDF/thân máng): bản đóng nếu cần, ``None`` nếu không đóng được (fail closed)."""
    cad = getattr(bundle, "cad_meshes", None)
    meta = getattr(bundle, "meta", None)
    info = meta.get("ios_close") if isinstance(meta, dict) else None

    matches = [
        m for m in (getattr(bundle, "meshes", ()) or ())
        if getattr(m, "name", None) == name
    ]
    if len(matches) != 1:
        if isinstance(cad, dict):
            cad.pop(name, None)
        if len(matches) > 1:
            if isinstance(meta, dict):
                ios_info = meta.get("ios_close")
                if not isinstance(ios_info, dict):
                    ios_info = {}
                    meta["ios_close"] = ios_info
                ios_info[name] = {
                    "status": "UNKNOWN",
                    "error": "IOSCloseError: trùng tên lưới trong bundle — không xác định được lưới nguồn",
                }
        elif isinstance(info, dict):
            info.pop(name, None)
        return None
    src = matches[0]
    try:
        mesh_is_open = is_open(src.vertices_lps, src.faces)
    except IOSCloseError as exc:
        if isinstance(cad, dict):
            cad.pop(name, None)
        if isinstance(meta, dict):
            meta.setdefault("ios_close", {})[name] = {
                "status": "UNKNOWN",
                "error": _sanitize_close_error(exc),
            }
        return None
    ctx_sha = _bundle_context_fingerprint(bundle, params)
    sig = _closure_cache_signature(_mesh_content_sha256(src), ctx_sha)
    if not mesh_is_open:
        if isinstance(cad, dict):
            cad.pop(name, None)
        if isinstance(meta, dict):
            not_needed: Dict[str, Any] = {"status": "NOT_NEEDED", "reason": "lưới đã kín"}
            if sig is not None:
                not_needed["source_sha256"] = sig
            meta.setdefault("ios_close", {})[name] = not_needed
        return src
    if not _is_valid_cached_closure(name, sig, cad, info):
        if isinstance(cad, dict):
            cad.pop(name, None)
        if isinstance(info, dict):
            info.pop(name, None)
        close_bundle_meshes(bundle, params)
        cad = getattr(bundle, "cad_meshes", None)
        meta = getattr(bundle, "meta", None)
        info = meta.get("ios_close") if isinstance(meta, dict) else None
        if sig is not None and not _is_valid_cached_closure(name, sig, cad, info):
            return None
    return cad.get(name) if isinstance(cad, dict) else None


def report_lines(info: Dict[str, Dict[str, Any]]) -> List[str]:
    lines = [LABEL_VI]
    for name, r in info.items():
        if r.get("status") == "ESTIMATED":
            lines.append(
                f"{name}: {r['n_boundary_loops']} vòng biên, vá {r['filled_area_mm2']:.1f} mm² "
                f"({100 * r['filled_area_fraction']:.0f}% diện tích gốc), lỗ lớn nhất chu vi {r['max_hole_perimeter_mm']:.1f} mm, "
                f"phương pháp {r['method']} [{r['backend_used']}], nguồn tham số {r['preset_source']}, "
                f"Euler χ={r['euler_characteristic']}; cần bác sĩ xác nhận.")
        elif r.get("status") == "NOT_NEEDED":
            lines.append(f"{name}: lưới đã kín, không cần đóng.")
        else:
            lines.append(f"{name}: KHÔNG ĐÓNG ĐƯỢC (UNKNOWN) — {r.get('error')}")
    return lines


# =============================================================================
# V2-99 (BSP-M6/M8): Tamper-proof, PHI-free SLA Printability & Decimation QC
# =============================================================================

import json as _json
import math as _math
import re as _re
from dataclasses import fields as _dc_fields

from ivn.mesh_decimate import (
    DECIMATION_QC_FAILURE_REASONS,
    DecimationDeviationQC,
)
from ivn.mesh_qc import (
    PRINTABILITY_FAILURE_REASONS,
    GuidePrintabilityMeshQC,
)

_QC_MAX_ABS_VAL: float = 1e100
_QC_MAX_PART_ID_LEN: int = 128
_QC_ALLOWED_STATUSES = frozenset({"PASS", "FAIL"})
_QC_DEC_ALLOWED_STATUSES = frozenset({"PASS", "FAIL", "UNKNOWN"})
_QC_PRINT_FIELDS = frozenset(f.name for f in _dc_fields(GuidePrintabilityMeshQC))
_QC_DEC_FIELDS = frozenset(f.name for f in _dc_fields(DecimationDeviationQC))
_QC_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_QC_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_QC_MIDDOT_MAP = {cp: "." for cp in (0x00B7, 0x0387, 0x2022, 0x2027, 0x2219, 0x22C5, 0x30FB)}

_QC_PHI_PATH_RE = _re.compile(r"(?:[/\\]|(?<!\w)[A-Za-z]:|[~])", _re.IGNORECASE)
_QC_PHI_EMAIL_RE = _re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_QC_MAX_EXTRA_SAMPLES: int = 12_000
_QC_PHI_SUBSTR_RE = _re.compile(
    r"(?:"
    r"patient(?:[\s_.\-]*(?:name|birth[\s_.\-]*date|birth[\s_.\-]*time|id|birth|comments?|address|telephone))?"
    r"|other[\s_.\-]*patient(?:[\s_.\-]*(?:names?|ids?))?"
    r"|accession[\s_.\-]*number|accessionnumber"
    r"|requested[\s_.\-]*procedure[\s_.\-]*id|requestedprocedureid"
    r"|requested[\s_.\-]*procedure[\s_.\-]*description|requestedproceduredescription"
    r"|scheduled[\s_.\-]*procedure[\s_.\-]*step[\s_.\-]*id|scheduledprocedurestepid"
    r"|performed[\s_.\-]*procedure[\s_.\-]*step[\s_.\-]*id|performedprocedurestepid"
    r"|admission[\s_.\-]*id|admissionid"
    r"|admitting[\s_.\-]*diagnos\w*|admittingdiagnoses"
    r"|issuer[\s_.\-]*of[\s_.\-]*(?:admission|patient)[\s_.\-]*id|issuerofadmissionid|issuerofpatientid"
    r"|service[\s_.\-]*episode[\s_.\-]*id|serviceepisodeid"
    r"|study[\s_.\-]*(?:id|date|time)|studyid|studydate|studytime"
    r"|series[\s_.\-]*(?:date|time)|seriesdate|seriestime"
    r"|acquisition[\s_.\-]*(?:date|time)|acquisitiondate|acquisitiontime"
    r"|content[\s_.\-]*(?:date|time)|contentdate|contenttime"
    r"|study[\s_.\-]*instance[\s_.\-]*uid|studyinstanceuid"
    r"|series[\s_.\-]*instance[\s_.\-]*uid|seriesinstanceuid"
    r"|sop[\s_.\-]*instance[\s_.\-]*uid|sopinstanceuid"
    r"|frame[\s_.\-]*of[\s_.\-]*reference[\s_.\-]*uid|frameofreferenceuid"
    r"|institution[\s_.\-]*(?:name|address)|institutionname|institutionaddress"
    r"|institutional[\s_.\-]*department[\s_.\-]*name|institutionaldepartmentname"
    r"|referring[\s_.\-]*physician|referringphysician"
    r"|performing[\s_.\-]*physician|performingphysician"
    r"|requesting[\s_.\-]*physician|requestingphysician"
    r"|physicians?[\s_.\-]*of[\s_.\-]*record|physiciansofrecord"
    r"|name[\s_.\-]*of[\s_.\-]*physicians[\s_.\-]*reading[\s_.\-]*study|nameofphysiciansreadingstudy"
    r"|operators?[\s_.\-]*name|operatorsname"
    r"|reviewer[\s_.\-]*name|reviewername"
    r"|verifying[\s_.\-]*observer|verifyingobserver"
    r"|person[\s_.\-]*name|personname"
    r"|station[\s_.\-]*name|stationname"
    r"|device[\s_.\-]*serial|deviceserial"
    r"|medical[\s_.\-]*record|medicalrecord"
    r"|visit[\s_.\-]*comments?|visitcomments"
    r"|ethnic[\s_.\-]*group|ethnicgroup"
    r"|occupation"
    r"|military[\s_.\-]*rank|militaryrank"
    r"|branch[\s_.\-]*of[\s_.\-]*service|branchofservice"
    r"|birth[\s_.\-]*(?:date|time)"
    r"|benh[\s_.\-]*nhan"
    r"|ngay[\s_.\-]*sinh"
    r"|ho[\s_.\-]*va[\s_.\-]*ten"
    r"|(?:^|[\W_])ho[\s_.\-]+ten"
    r"|hovaten|hoten"
    r"|mat[\s_./\-]*do[\s_./\-]*xuong"
    r"|do[\s_./\-]*xam"
    r"|hounsfield|misch|lekholm|zarb|density|cort|trabec|mineral|bmd"
    r")",
    _re.IGNORECASE,
)
_QC_DICOM_TAG_RE = _re.compile(
    r"(?<![0-9a-fA-F])(?:"
    r"\(?\s*(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0042|0050|0054|0070|0088|0400|3006)\s*[,:]\s*[0-9a-fA-F]{4}\s*\)?"
    r"|(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0042|0050|0054|0070|0088|0400|3006)[0-9a-fA-F]{4}"
    r")(?![0-9a-fA-F])"
)
_QC_PHI_PREFIXED_CODE_RE = _re.compile(
    r"(?:DOB|MRN|CCCD|CMND|SDT|SSN)(?=\d|[:=_\-.\s\"'\]\)]|$)"
    r"|(?i:(?:dob|mrn|cccd|cmnd|sdt|ssn)(?=[:=]))"
    r"|[A-Z]{2,}BN(?=[:=])"
)
_QC_PHI_SEP_UNIT_RE = _re.compile(
    r"(?i:(?:^|[\W_])(?:h[._\-\s]+u|g[._\-\s]+v|gr[ae]y[\s_.\-]*values?)(?:$|[\W_]))"
    r"|(?i:h\.u\.|g\.v\.)"
    r"|(?:H[._\-\s]+U|G[._\-\s]+V)(?:$|[\W_]|\d)"
    r"|(?i:[0-9]+[\s_.\-]*h[._\-\s]*u\.?(?:$|[\W_]))"
    r"|(?i:[0-9]+[\s_.\-]*g[._\-\s]*v\.?(?:$|[\W_]))"
    r"|(?i:(?:hu|gv)[\s_.\-:=]*\d+)"
    r"|(?-i:(?<![a-z]))(?i:(?:hu|gv)[\s_.\-]*(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading))"
    r"|(?i:(?:hu|gv)[\s_.\-]+(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading))"
    r"|(?i:(?:hu|gv)[\s_.\-]*(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading)[\s_.\-]*\d+)"
    r"|(?:HU|GV)(?=\d|[:=_\-.]|$)"
    r"|(?<=[A-Z]{2})(?:hu|gv)(?=\d|[:=_\-.]|$)"
)
_QC_CLEAN_PARTICIPLE_D_RE = _re.compile(
    r"(?<![A-Za-z0-9])(?:GUIDED|FIXED|CLOSED|MERGED|ALIGNED|PLANNED|PRINTED|SCANNED|TRIMMED"
    r"|FILLED|CROPPED|SHAPED|SIGNED|CHECKED|VERIFIED|APPROVED|LOCKED|SAVED|LOADED|MIXED"
    r"|TILED|FUSED|SCALED|CURVED|ANGLED|STEPPED|CAPPED|BORDERED|CEMENTED|MILLED|EXTRUDED"
    r"|REPAIRED)[1-4](?=$|[\W_])"
)
_QC_F06_D_GRADE_RE = _re.compile(
    r"(?i:(?:^|[\W_])d[\s_.\-]*[1-4](?:$|[\W_]))"
    r"|[A-Z]{2,}d[1-4](?:$|[\W_])"
    r"|(?<=[a-z])D[1-4](?:$|[\W_])"
    r"|(?:^|[\W_])(?!(?:GUIDED|FIXED|CLOSED|MERGED|ALIGNED|PLANNED|PRINTED|SCANNED|TRIMMED"
    r"|FILLED|CROPPED|SHAPED|SIGNED|CHECKED|VERIFIED|APPROVED|LOCKED|SAVED|LOADED|MIXED"
    r"|TILED|FUSED|SCALED|CURVED|ANGLED|STEPPED|CAPPED|BORDERED|CEMENTED|MILLED|EXTRUDED"
    r"|REPAIRED)[1-4](?:$|[\W_]))[A-Z]{2,}D[1-4](?:$|[\W_])"
)
_QC_FORBIDDEN_TOKENS = frozenset(
    {
        "patient",
        "mrn",
        "dob",
        "cccd",
        "cmnd",
        "ssn",
        "bn",
        "sdt",
        "hu",
        "gv",
        "misch",
        "lekholm",
        "zarb",
        "hounsfield",
        "nan",
        "inf",
        "infinity",
        "true",
        "false",
    }
)


class MeshPrintQCError(Exception):
    """Fail-closed validation error for SLA printability & decimation fidelity QC summaries."""


def _qc_fold_diacritics(text: str) -> str:
    from ivn.phi_f06_guard import _fold_diacritics_ascii

    return _fold_diacritics_ascii(text.translate(_QC_MIDDOT_MAP))


def _qc_validate_part_id(value: Any, name: str = "part_id") -> Optional[str]:
    """Independent zero-echo PHI/DICOM/F06/PII guard on part_id."""
    import unicodedata as _ud
    from ivn.phi_f06_guard import (
        PhiF06GuardError,
        _has_forbidden_unicode,
        _has_non_latin_script_letter,
        validate_clean_identifier,
    )

    if value is None:
        return None
    if type(value) is not str:
        raise MeshPrintQCError(f"{name}: chỉ chấp nhận chuỗi str thuần hoặc None")
    if not value or not value.strip() or len(value) > _QC_MAX_PART_ID_LEN:
        raise MeshPrintQCError(f"{name}: chuỗi rỗng hoặc vượt độ dài cho phép")
    nfkc_raw = _ud.normalize("NFKC", value)
    if _has_forbidden_unicode(value) or _has_forbidden_unicode(nfkc_raw):
        raise MeshPrintQCError(f"{name}: chứa ký tự điều khiển hoặc Unicode ẩn bị cấm; không lặp lại giá trị")
    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc_raw):
        raise MeshPrintQCError(f"{name}: chứa ký tự không thuộc bảng chữ Latin/homoglyph bị cấm; không lặp lại giá trị")
    dot_norm = value.translate(_QC_MIDDOT_MAP)
    guard_probe = _QC_CLEAN_PARTICIPLE_D_RE.sub("CLEANPART", dot_norm.strip())
    try:
        validate_clean_identifier(guard_probe, field_name=name, max_len=_QC_MAX_PART_ID_LEN)
    except PhiF06GuardError:
        raise MeshPrintQCError(f"{name}: từ chối nhãn nghi là PHI/DICOM hoặc mật độ xương F06; không lặp lại giá trị") from None
    norm = _ud.normalize("NFKC", dot_norm).translate(_QC_DASH_MAP)
    folded = _qc_fold_diacritics(norm)
    if _QC_PHI_PATH_RE.search(norm) or _QC_PHI_PATH_RE.search(folded):
        raise MeshPrintQCError(f"{name}: từ chối dữ liệu nghi là đường dẫn tệp (PHI); không lặp lại giá trị")
    for m in _QC_PHI_EMAIL_RE.finditer(folded):
        dom = m.group("dom")
        if _re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            raise MeshPrintQCError(f"{name}: từ chối dữ liệu nghi là email (PHI); không lặp lại giá trị")
    compact_digits = _re.sub(r"[\s_.\-()/+,:'\";:|]+", "", folded)
    if _re.search(r"\d{9,}", compact_digits):
        raise MeshPrintQCError(f"{name}: từ chối chuỗi chứa >= 9 chữ số (nghi PHI/PII); không lặp lại giá trị")
    camel = _re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", folded)
    camel = _re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", camel)
    alnum = _re.sub(r"([A-Za-z])(\d)", r"\1 \2", camel)
    alnum = _re.sub(r"(\d)([A-Za-z])", r"\1 \2", alnum)
    stripped_sep = _re.sub(r"[\s_.\-]+", "", folded)
    if (
        _QC_DICOM_TAG_RE.search(folded)
        or _QC_PHI_SUBSTR_RE.search(norm)
        or _QC_PHI_SUBSTR_RE.search(folded)
        or _QC_PHI_SUBSTR_RE.search(camel)
        or _QC_PHI_SUBSTR_RE.search(stripped_sep)
        or _QC_PHI_PREFIXED_CODE_RE.search(folded)
        or _QC_PHI_SEP_UNIT_RE.search(folded)
        or _QC_PHI_SEP_UNIT_RE.search(camel)
        or _QC_PHI_SEP_UNIT_RE.search(alnum)
        or _QC_F06_D_GRADE_RE.search(folded)
        or _QC_F06_D_GRADE_RE.search(camel)
    ):
        raise MeshPrintQCError(f"{name}: từ chối nhãn nghi là PHI/DICOM hoặc mật độ xương F06; không lặp lại giá trị")
    tokens = {tok for tok in _re.split(r"[^A-Za-z0-9]+", alnum.lower()) if tok}
    if tokens & _QC_FORBIDDEN_TOKENS:
        raise MeshPrintQCError(f"{name}: từ chối mã nghi là PHI/F06 hoặc literal bị cấm; không lặp lại giá trị")
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density

    try:
        reject_quantitative_density(value, _path=name)
    except BoneQualityError:
        raise MeshPrintQCError(f"{name}: từ chối chỉ số mật độ xương bị cấm (F06); không lặp lại giá trị") from None
    return value


def _qc_exact_float(
    value: Any,
    name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
    min_value: Optional[float] = None,
) -> float:
    if type(value) is not float:
        raise MeshPrintQCError(f"{name}: yêu cầu float thuần (từ chối bool/lớp con)")
    if not _math.isfinite(value) or abs(value) > _QC_MAX_ABS_VAL:
        raise MeshPrintQCError(f"{name}: giá trị không hữu hạn hoặc vượt giới hạn số học")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise MeshPrintQCError(f"{name}: giá trị ngoài miền dương hợp lệ")
    if min_value is not None and value < min_value:
        raise MeshPrintQCError(f"{name}: giá trị < {min_value}")
    return 0.0 if value == 0.0 else value


def _qc_exact_int(
    value: Any,
    name: str,
    *,
    min_value: int = 0,
    max_value: int = (1 << 62),
) -> int:
    if type(value) is not int:
        raise MeshPrintQCError(f"{name}: yêu cầu int thuần (từ chối bool/lớp con)")
    if value < min_value or value > max_value:
        raise MeshPrintQCError(f"{name}: giá trị nguyên nằm ngoài phạm vi hợp lệ")
    return value


def _qc_exact_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise MeshPrintQCError(f"{name}: yêu cầu bool thuần")
    return value


def _verify_and_serialize_printability(qc: Any) -> Dict[str, Any]:
    if type(qc) is not GuidePrintabilityMeshQC:
        raise MeshPrintQCError("printability_qc phải là đúng kiểu GuidePrintabilityMeshQC (từ chối lớp con)")
    inst_dict = object.__getattribute__(qc, "__dict__")
    if (
        type(inst_dict) is not dict
        or "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != _QC_PRINT_FIELDS
    ):
        raise MeshPrintQCError("printability_qc: __dict__ không khớp định nghĩa hoặc có thuộc tính giả mạo")
    try:
        GuidePrintabilityMeshQC.validate(qc)
    except Exception:
        raise MeshPrintQCError("printability_qc không vượt qua kiểm định nội tại; không lặp lại giá trị") from None

    # Independent algebraic re-verification
    part_id = _qc_validate_part_id(inst_dict["part_id"], "printability_qc.part_id")
    n_v = _qc_exact_int(inst_dict["n_vertices"], "printability_qc.n_vertices", min_value=3)
    n_f = _qc_exact_int(inst_dict["n_faces"], "printability_qc.n_faces", min_value=1)
    n_ref = _qc_exact_int(inst_dict["n_referenced_vertices"], "printability_qc.n_referenced_vertices", min_value=3, max_value=min(n_v, 3 * n_f))
    n_e = _qc_exact_int(inst_dict["n_edges"], "printability_qc.n_edges", min_value=3, max_value=3 * n_f)
    n_bnd = _qc_exact_int(inst_dict["n_boundary_edges"], "printability_qc.n_boundary_edges", min_value=0, max_value=n_e)
    n_nme = _qc_exact_int(inst_dict["n_non_manifold_edges"], "printability_qc.n_non_manifold_edges", min_value=0, max_value=n_e)
    n_nmv = _qc_exact_int(inst_dict["n_non_manifold_vertices"], "printability_qc.n_non_manifold_vertices", min_value=0, max_value=n_ref)
    n_inc = _qc_exact_int(inst_dict["n_inconsistent_edges"], "printability_qc.n_inconsistent_edges", min_value=0, max_value=n_e)
    n_comp = _qc_exact_int(inst_dict["n_components"], "printability_qc.n_components", min_value=1, max_value=n_f)
    euler = _qc_exact_int(inst_dict["euler_characteristic"], "printability_qc.euler_characteristic", min_value=-(1 << 60), max_value=(1 << 60))
    if euler != n_ref - n_e + n_f:
        raise MeshPrintQCError("printability_qc: đặc trưng Euler không khớp V_ref - E + F")

    wt = _qc_exact_bool(inst_dict["is_watertight"], "printability_qc.is_watertight")
    cm = _qc_exact_bool(inst_dict["is_closed_manifold"], "printability_qc.is_closed_manifold")
    if wt is not ((n_bnd == 0) and (n_nme == 0)):
        raise MeshPrintQCError("printability_qc: is_watertight không nhất quán")
    if cm is not (wt and (n_inc == 0) and (n_nmv == 0)):
        raise MeshPrintQCError("printability_qc: is_closed_manifold không nhất quán")
    if wt and (n_f < 4 or n_ref < 4 or n_f < 4 * n_comp or 2 * n_e != 3 * n_f):
        raise MeshPrintQCError("printability_qc: lưới kín tam giác vi phạm 2*E == 3*F và F >= 4*n_components")

    chk_si = _qc_exact_bool(inst_dict["check_self_intersections"], "printability_qc.check_self_intersections")
    max_pairs = n_f * (n_f - 1) // 2
    if chk_si:
        n_si: Optional[int] = _qc_exact_int(inst_dict["n_self_intersections"], "printability_qc.n_self_intersections", min_value=0, max_value=max_pairs)
    else:
        if inst_dict["n_self_intersections"] is not None:
            raise MeshPrintQCError("printability_qc: n_self_intersections phải là None khi check_self_intersections=False")
        n_si = None

    min_edge_m = _qc_exact_float(inst_dict["min_edge_length_mm_measured"], "printability_qc.min_edge_length_mm_measured")
    max_ar_m = _qc_exact_float(inst_dict["max_aspect_ratio_measured"], "printability_qc.max_aspect_ratio_measured", min_value=1.0)
    area = _qc_exact_float(inst_dict["surface_area_mm2"], "printability_qc.surface_area_mm2")

    raw_cvols = inst_dict["component_signed_volumes_mm3"]
    if type(raw_cvols) is not tuple or len(raw_cvols) > n_comp:
        raise MeshPrintQCError("printability_qc: component_signed_volumes_mm3 phải là tuple có độ dài <= n_components")
    cvols = [
        _qc_exact_float(vc, f"printability_qc.component_signed_volumes_mm3[{i}]", allow_zero=True, allow_negative=True)
        for i, vc in enumerate(raw_cvols)
    ]
    n_inv = _qc_exact_int(inst_dict["n_inverted_components"], "printability_qc.n_inverted_components", min_value=0, max_value=len(cvols))
    if n_inv != sum(1 for vc in cvols if vc <= 0.0):
        raise MeshPrintQCError("printability_qc: n_inverted_components không khớp component_signed_volumes_mm3")
    n_nest = _qc_exact_int(
        inst_dict["n_nested_shell_pairs"],
        "printability_qc.n_nested_shell_pairs",
        min_value=0,
        max_value=len(cvols) * (len(cvols) - 1) // 2,
    )

    if cm:
        if len(cvols) != n_comp:
            raise MeshPrintQCError("printability_qc: lưới kín đa tạp phải có đủ thể tích thành phần")
        vol: Optional[float] = _qc_exact_float(inst_dict["volume_mm3"], "printability_qc.volume_mm3", allow_zero=True, allow_negative=True)
        if not _math.isclose(vol, _math.fsum(cvols), rel_tol=1e-9, abs_tol=1e-9):
            raise MeshPrintQCError("printability_qc: volume_mm3 không khớp tổng thể tích thành phần")
        if n_inv == 0 and vol <= 0.0:
            raise MeshPrintQCError("printability_qc: n_inverted_components=0 nhưng volume_mm3 <= 0")
        if n_inv == n_comp and vol > 0.0:
            raise MeshPrintQCError("printability_qc: mọi thành phần đều âm nhưng volume_mm3 > 0")
        vol_abs_sum = _math.fsum(abs(vc) for vc in cvols)
        vol_iso = max(abs(vol), vol_abs_sum)
        if vol_iso > 0.0:
            lhs = _math.log(36.0 * _math.pi) + 2.0 * _math.log(vol_iso)
            rhs = 3.0 * _math.log(area) + _math.log(1.0 + 1e-6)
            if lhs > rhs:
                raise MeshPrintQCError("printability_qc: vi phạm bất đẳng thức đẳng chu 36*pi*V^2 <= A^3*(1+1e-6)")
    else:
        if inst_dict["volume_mm3"] is not None:
            raise MeshPrintQCError("printability_qc: lưới hở/non-manifold phải có volume_mm3=None")
        vol = None

    min_edge_t = _qc_exact_float(inst_dict["min_edge_length_mm"], "printability_qc.min_edge_length_mm")
    max_ar_t = _qc_exact_float(inst_dict["max_aspect_ratio"], "printability_qc.max_aspect_ratio", min_value=1.0)
    min_vol_t = _qc_exact_float(inst_dict["min_wall_volume_mm3"], "printability_qc.min_wall_volume_mm3")
    max_si_t = _qc_exact_int(inst_dict["max_self_intersections"], "printability_qc.max_self_intersections", min_value=0)
    max_nm_t = _qc_exact_int(inst_dict["max_non_manifold_edges"], "printability_qc.max_non_manifold_edges", min_value=0)
    max_bnd_t = _qc_exact_int(inst_dict["max_boundary_edges"], "printability_qc.max_boundary_edges", min_value=0)
    edge_ulp = _qc_exact_float(inst_dict["edge_length_ulp_tol_mm"], "printability_qc.edge_length_ulp_tol_mm", allow_zero=True)
    if edge_ulp > min(1e-7, 1e-3 * min_edge_t):
        raise MeshPrintQCError("printability_qc: edge_length_ulp_tol_mm vượt giới hạn ULP hợp lệ")

    exp_reasons: List[str] = []
    if n_bnd > max_bnd_t:
        exp_reasons.append("BOUNDARY_EDGES_EXCEEDED")
    if n_nme > max_nm_t:
        exp_reasons.append("NON_MANIFOLD_EDGES_EXCEEDED")
    if n_nmv > 0:
        exp_reasons.append("NON_MANIFOLD_VERTICES_DETECTED")
    if n_inc > 0:
        exp_reasons.append("INCONSISTENT_WINDING")
    if chk_si and n_si is not None and n_si > max_si_t:
        exp_reasons.append("SELF_INTERSECTIONS_EXCEEDED")
    if min_edge_m + edge_ulp < min_edge_t:
        exp_reasons.append("MIN_EDGE_LENGTH_BELOW_THRESHOLD")
    if max_ar_m > max_ar_t:
        exp_reasons.append("MAX_ASPECT_RATIO_EXCEEDED")
    if n_inv > 0:
        exp_reasons.append("INVERTED_COMPONENT_VOLUME")
    if n_nest > 0:
        exp_reasons.append("NESTED_CLOSED_SHELLS")
    if vol is None:
        exp_reasons.append("VOLUME_UNVERIFIABLE_OPEN_OR_NONMANIFOLD")
    elif vol < min_vol_t:
        exp_reasons.append("MIN_WALL_VOLUME_BELOW_THRESHOLD")

    raw_reasons = inst_dict["failure_reasons"]
    if type(raw_reasons) is not tuple or any(type(r) is not str or r not in PRINTABILITY_FAILURE_REASONS for r in raw_reasons):
        raise MeshPrintQCError("printability_qc: failure_reasons không hợp lệ")
    if list(raw_reasons) != exp_reasons:
        raise MeshPrintQCError("printability_qc: failure_reasons mâu thuẫn với các chỉ số đo")
    exp_passed = len(exp_reasons) == 0
    exp_status = "PASS" if exp_passed else "FAIL"
    status = inst_dict["status"]
    passed = _qc_exact_bool(inst_dict["passed"], "printability_qc.passed")
    if type(status) is not str or status not in _QC_ALLOWED_STATUSES or status != exp_status or passed is not exp_passed:
        raise MeshPrintQCError("printability_qc: status/passed mâu thuẫn với failure_reasons")

    return {
        "part_id": part_id,
        "status": exp_status,
        "passed": exp_passed,
        "n_vertices": n_v,
        "n_referenced_vertices": n_ref,
        "n_faces": n_f,
        "n_edges": n_e,
        "n_boundary_edges": n_bnd,
        "n_non_manifold_edges": n_nme,
        "n_non_manifold_vertices": n_nmv,
        "n_inconsistent_edges": n_inc,
        "n_components": n_comp,
        "euler_characteristic": euler,
        "is_watertight": wt,
        "is_closed_manifold": cm,
        "check_self_intersections": chk_si,
        "n_self_intersections": n_si,
        "min_edge_length_mm_measured": min_edge_m,
        "max_aspect_ratio_measured": max_ar_m,
        "surface_area_mm2": area,
        "volume_mm3": vol,
        "component_signed_volumes_mm3": cvols,
        "n_inverted_components": n_inv,
        "n_nested_shell_pairs": n_nest,
        "thresholds": {
            "min_edge_length_mm": min_edge_t,
            "max_aspect_ratio": max_ar_t,
            "min_wall_volume_mm3": min_vol_t,
            "max_self_intersections": max_si_t,
            "max_non_manifold_edges": max_nm_t,
            "max_boundary_edges": max_bnd_t,
        },
        "edge_length_ulp_tol_mm": edge_ulp,
        "failure_reasons": exp_reasons,
    }


def _verify_and_serialize_decimation(qc: Any) -> Dict[str, Any]:
    if type(qc) is not DecimationDeviationQC:
        raise MeshPrintQCError("decimation_qc phải là đúng kiểu DecimationDeviationQC (từ chối lớp con)")
    inst_dict = object.__getattribute__(qc, "__dict__")
    if (
        type(inst_dict) is not dict
        or "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != _QC_DEC_FIELDS
    ):
        raise MeshPrintQCError("decimation_qc: __dict__ không khớp định nghĩa hoặc có thuộc tính giả mạo")
    try:
        DecimationDeviationQC.validate(qc)
    except Exception:
        raise MeshPrintQCError("decimation_qc không vượt qua kiểm định nội tại; không lặp lại giá trị") from None

    # Independent algebraic re-verification
    o_nf = _qc_exact_int(inst_dict["orig_n_faces"], "decimation_qc.orig_n_faces", min_value=1)
    d_nf = _qc_exact_int(inst_dict["dec_n_faces"], "decimation_qc.dec_n_faces", min_value=1)
    red_ratio = _qc_exact_float(inst_dict["face_reduction_ratio"], "decimation_qc.face_reduction_ratio", allow_zero=True, allow_negative=True)
    if not _math.isclose(red_ratio, 1.0 - (d_nf / o_nf), rel_tol=1e-12, abs_tol=1e-12):
        raise MeshPrintQCError("decimation_qc: face_reduction_ratio không khớp")

    n_os = _qc_exact_int(inst_dict["n_orig_samples"], "decimation_qc.n_orig_samples", min_value=o_nf + 6, max_value=7 * o_nf + _QC_MAX_EXTRA_SAMPLES)
    n_ds = _qc_exact_int(inst_dict["n_dec_samples"], "decimation_qc.n_dec_samples", min_value=d_nf + 6, max_value=7 * d_nf + _QC_MAX_EXTRA_SAMPLES)

    fwd_h = _qc_exact_float(inst_dict["forward_hausdorff_mm"], "decimation_qc.forward_hausdorff_mm", allow_zero=True)
    bwd_h = _qc_exact_float(inst_dict["backward_hausdorff_mm"], "decimation_qc.backward_hausdorff_mm", allow_zero=True)
    haus = _qc_exact_float(inst_dict["hausdorff_mm"], "decimation_qc.hausdorff_mm", allow_zero=True)
    if not _math.isclose(haus, max(fwd_h, bwd_h), rel_tol=1e-12, abs_tol=1e-12):
        raise MeshPrintQCError("decimation_qc: hausdorff_mm không khớp max(forward, backward)")

    fwd_r = _qc_exact_float(inst_dict["forward_rms_mm"], "decimation_qc.forward_rms_mm", allow_zero=True)
    bwd_r = _qc_exact_float(inst_dict["backward_rms_mm"], "decimation_qc.backward_rms_mm", allow_zero=True)
    rms = _qc_exact_float(inst_dict["rms_mm"], "decimation_qc.rms_mm", allow_zero=True)
    if fwd_r > fwd_h + 1e-9 or bwd_r > bwd_h + 1e-9 or rms > haus + 1e-9:
        raise MeshPrintQCError("decimation_qc: vi phạm bất đẳng thức rms <= hausdorff + 1e-9")
    if not _math.isclose(rms, _math.hypot(fwd_r, bwd_r) / _math.sqrt(2.0), rel_tol=1e-9, abs_tol=1e-12):
        raise MeshPrintQCError("decimation_qc: rms_mm không khớp công thức kết hợp hai chiều")

    o_euler = _qc_exact_int(inst_dict["orig_euler"], "decimation_qc.orig_euler", min_value=-3 * o_nf, max_value=4 * o_nf)
    d_euler = _qc_exact_int(inst_dict["dec_euler"], "decimation_qc.dec_euler", min_value=-3 * d_nf, max_value=4 * d_nf)
    o_comp = _qc_exact_int(inst_dict["orig_n_components"], "decimation_qc.orig_n_components", min_value=1, max_value=o_nf)
    d_comp = _qc_exact_int(inst_dict["dec_n_components"], "decimation_qc.dec_n_components", min_value=1, max_value=d_nf)
    o_bnd = _qc_exact_int(inst_dict["orig_n_boundary_edges"], "decimation_qc.orig_n_boundary_edges", min_value=0, max_value=3 * o_nf)
    d_bnd = _qc_exact_int(inst_dict["dec_n_boundary_edges"], "decimation_qc.dec_n_boundary_edges", min_value=0, max_value=3 * d_nf)
    o_nme = _qc_exact_int(inst_dict["orig_n_non_manifold_edges"], "decimation_qc.orig_n_non_manifold_edges", min_value=0, max_value=3 * o_nf)
    d_nme = _qc_exact_int(inst_dict["dec_n_non_manifold_edges"], "decimation_qc.dec_n_non_manifold_edges", min_value=0, max_value=3 * d_nf)
    o_nmv = _qc_exact_int(inst_dict["orig_n_non_manifold_vertices"], "decimation_qc.orig_n_non_manifold_vertices", min_value=0, max_value=3 * o_nf)
    d_nmv = _qc_exact_int(inst_dict["dec_n_non_manifold_vertices"], "decimation_qc.dec_n_non_manifold_vertices", min_value=0, max_value=3 * d_nf)
    o_inc = _qc_exact_int(inst_dict["orig_n_inconsistent_edges"], "decimation_qc.orig_n_inconsistent_edges", min_value=0, max_value=3 * o_nf)
    d_inc = _qc_exact_int(inst_dict["dec_n_inconsistent_edges"], "decimation_qc.dec_n_inconsistent_edges", min_value=0, max_value=3 * d_nf)

    o_closed = _qc_exact_bool(inst_dict["orig_is_closed_manifold"], "decimation_qc.orig_is_closed_manifold")
    d_closed = _qc_exact_bool(inst_dict["dec_is_closed_manifold"], "decimation_qc.dec_is_closed_manifold")
    if o_closed is not ((o_bnd == 0) and (o_nme == 0) and (o_nmv == 0) and (o_inc == 0)):
        raise MeshPrintQCError("decimation_qc: orig_is_closed_manifold không nhất quán")
    if d_closed is not ((d_bnd == 0) and (d_nme == 0) and (d_nmv == 0) and (d_inc == 0)):
        raise MeshPrintQCError("decimation_qc: dec_is_closed_manifold không nhất quán")
    if o_closed and o_nf < 4 * o_comp:
        raise MeshPrintQCError("decimation_qc: orig kín đa tạp phải có orig_n_faces >= 4*orig_n_components")
    if d_closed and d_nf < 4 * d_comp:
        raise MeshPrintQCError("decimation_qc: dec kín đa tạp phải có dec_n_faces >= 4*dec_n_components")

    o_inv = _qc_exact_int(inst_dict["orig_n_inverted_components"], "decimation_qc.orig_n_inverted_components", min_value=0, max_value=o_comp)
    d_inv = _qc_exact_int(inst_dict["dec_n_inverted_components"], "decimation_qc.dec_n_inverted_components", min_value=0, max_value=d_comp)
    if (not o_closed and o_inv != 0) or (not d_closed and d_inv != 0):
        raise MeshPrintQCError("decimation_qc: lưới hở không được có n_inverted_components != 0")

    if o_closed:
        o_vol: Optional[float] = _qc_exact_float(inst_dict["orig_volume_mm3"], "decimation_qc.orig_volume_mm3", allow_zero=True, allow_negative=True)
        if o_vol <= 0.0 and o_inv == 0:
            raise MeshPrintQCError("decimation_qc: orig_volume_mm3 <= 0 nhưng orig_n_inverted_components == 0")
        if o_inv == o_comp and o_vol > 0.0:
            raise MeshPrintQCError("decimation_qc: mọi thành phần orig đều âm nhưng orig_volume_mm3 > 0")
    else:
        if inst_dict["orig_volume_mm3"] is not None:
            raise MeshPrintQCError("decimation_qc: orig_volume_mm3 phải là None")
        o_vol = None

    if d_closed:
        d_vol: Optional[float] = _qc_exact_float(inst_dict["dec_volume_mm3"], "decimation_qc.dec_volume_mm3", allow_zero=True, allow_negative=True)
        if d_vol <= 0.0 and d_inv == 0:
            raise MeshPrintQCError("decimation_qc: dec_volume_mm3 <= 0 nhưng dec_n_inverted_components == 0")
        if d_inv == d_comp and d_vol > 0.0:
            raise MeshPrintQCError("decimation_qc: mọi thành phần dec đều âm nhưng dec_volume_mm3 > 0")
    else:
        if inst_dict["dec_volume_mm3"] is not None:
            raise MeshPrintQCError("decimation_qc: dec_volume_mm3 phải là None")
        d_vol = None

    if o_vol is not None and d_vol is not None and o_vol != 0.0:
        v_drift: Optional[float] = _qc_exact_float(inst_dict["volume_drift_pct"], "decimation_qc.volume_drift_pct", allow_zero=True)
        exp_drift = 100.0 * abs(d_vol - o_vol) / abs(o_vol)
        if not _math.isfinite(exp_drift) or not _math.isclose(v_drift, exp_drift, rel_tol=1e-9, abs_tol=1e-9):
            raise MeshPrintQCError("decimation_qc: volume_drift_pct không khớp")
    else:
        if inst_dict["volume_drift_pct"] is not None:
            raise MeshPrintQCError("decimation_qc: volume_drift_pct phải là None")
        v_drift = None

    def _qc_val_comp_eulers(raw_ce: Any, name: str, n_comp_val: int, nf_val: int, tot_euler: int, closed_flag: bool):
        if type(raw_ce) is not tuple or len(raw_ce) != n_comp_val:
            raise MeshPrintQCError(f"decimation_qc: {name} phải là tuple có độ dài == n_components")
        vals = [
            _qc_exact_int(c, f"decimation_qc.{name}[{i}]", min_value=-3 * nf_val, max_value=4 * nf_val)
            for i, c in enumerate(raw_ce)
        ]
        if vals != sorted(vals):
            raise MeshPrintQCError(f"decimation_qc: {name} phải được sắp xếp tăng dần")
        if closed_flag:
            if sum(vals) != tot_euler:
                raise MeshPrintQCError(f"decimation_qc: tổng {name} không khớp euler tổng")
            if any(c > 2 or (c % 2 != 0) for c in vals):
                raise MeshPrintQCError(f"decimation_qc: {name} vi phạm tính chẵn <= 2 của mặt kín định hướng")
        return vals

    o_comp_eulers = _qc_val_comp_eulers(
        inst_dict["orig_component_eulers"], "orig_component_eulers", o_comp, o_nf, o_euler, o_closed
    )
    d_comp_eulers = _qc_val_comp_eulers(
        inst_dict["dec_component_eulers"], "dec_component_eulers", d_comp, d_nf, d_euler, d_closed
    )

    topo_pres = _qc_exact_bool(inst_dict["topology_preserved"], "decimation_qc.topology_preserved")
    req_topo = _qc_exact_bool(inst_dict["require_topology_preservation"], "decimation_qc.require_topology_preservation")
    exp_topo = (
        o_euler == d_euler
        and o_comp == d_comp
        and o_comp_eulers == d_comp_eulers
        and o_bnd == d_bnd
        and o_nme == d_nme
        and o_nmv == d_nmv
        and o_inc == d_inc
    )
    if topo_pres is not exp_topo:
        raise MeshPrintQCError("decimation_qc: topology_preserved không nhất quán")

    max_h_t = _qc_exact_float(inst_dict["max_hausdorff_mm"], "decimation_qc.max_hausdorff_mm")
    max_r_t = _qc_exact_float(inst_dict["max_rms_mm"], "decimation_qc.max_rms_mm")
    max_v_t = _qc_exact_float(inst_dict["max_volume_drift_pct"], "decimation_qc.max_volume_drift_pct")

    h_ver = _qc_exact_bool(inst_dict["hausdorff_verified"], "decimation_qc.hausdorff_verified")
    raw_hub = inst_dict["hausdorff_upper_bound_mm"]
    if raw_hub is None:
        h_ub: Optional[float] = None
    else:
        h_ub = _qc_exact_float(raw_hub, "decimation_qc.hausdorff_upper_bound_mm", allow_zero=True)
        if h_ub + 1e-9 < haus:
            raise MeshPrintQCError("decimation_qc: hausdorff_upper_bound_mm < hausdorff_mm")
    if not h_ver:
        if haus > max_h_t:
            raise MeshPrintQCError("decimation_qc: hausdorff_verified=False mâu thuẫn với haus > max_hausdorff_mm")
        if h_ub is None or h_ub <= max_h_t:
            raise MeshPrintQCError("decimation_qc: hausdorff_verified=False yêu cầu hausdorff_upper_bound_mm > max_hausdorff_mm")
    elif haus <= max_h_t and h_ub is not None and h_ub > max_h_t + 1e-12:
        raise MeshPrintQCError("decimation_qc: hausdorff_verified=True mâu thuẫn với hausdorff_upper_bound_mm > max_hausdorff_mm")

    exp_reasons: List[str] = []
    if haus > max_h_t:
        exp_reasons.append("HAUSDORFF_EXCEEDED")
    elif not h_ver:
        exp_reasons.append("HAUSDORFF_UPPER_BOUND_UNVERIFIED")
    if rms > max_r_t:
        exp_reasons.append("RMS_EXCEEDED")
    has_bad_sign = (
        o_inv > 0
        or d_inv > 0
        or (o_vol is not None and o_vol <= 0.0)
        or (d_vol is not None and d_vol <= 0.0)
    )
    if has_bad_sign:
        exp_reasons.append("ORIENTATION_OR_VOLUME_SIGN_INVALID")
    if v_drift is None or o_vol is None or d_vol is None:
        exp_reasons.append("VOLUME_DRIFT_UNVERIFIABLE")
    elif v_drift > max_v_t:
        exp_reasons.append("VOLUME_DRIFT_EXCEEDED")
    if req_topo and not topo_pres:
        exp_reasons.append("TOPOLOGY_NOT_PRESERVED")

    raw_reasons = inst_dict["failure_reasons"]
    if type(raw_reasons) is not tuple or any(type(r) is not str or r not in DECIMATION_QC_FAILURE_REASONS for r in raw_reasons):
        raise MeshPrintQCError("decimation_qc: failure_reasons không hợp lệ")
    if list(raw_reasons) != exp_reasons:
        raise MeshPrintQCError("decimation_qc: failure_reasons mâu thuẫn với các chỉ số đo")
    exp_passed = len(exp_reasons) == 0
    if exp_passed:
        exp_status = "PASS"
    elif exp_reasons == ["HAUSDORFF_UPPER_BOUND_UNVERIFIED"]:
        exp_status = "UNKNOWN"
    else:
        exp_status = "FAIL"
    status = inst_dict["status"]
    passed = _qc_exact_bool(inst_dict["passed"], "decimation_qc.passed")
    if type(status) is not str or status not in _QC_DEC_ALLOWED_STATUSES or status != exp_status or passed is not exp_passed:
        raise MeshPrintQCError("decimation_qc: status/passed mâu thuẫn với failure_reasons")

    return {
        "status": exp_status,
        "passed": exp_passed,
        "orig_n_faces": o_nf,
        "dec_n_faces": d_nf,
        "face_reduction_ratio": red_ratio,
        "n_orig_samples": n_os,
        "n_dec_samples": n_ds,
        "forward_hausdorff_mm": fwd_h,
        "backward_hausdorff_mm": bwd_h,
        "hausdorff_mm": haus,
        "hausdorff_verified": h_ver,
        "hausdorff_upper_bound_mm": h_ub,
        "forward_rms_mm": fwd_r,
        "backward_rms_mm": bwd_r,
        "rms_mm": rms,
        "orig_volume_mm3": o_vol,
        "dec_volume_mm3": d_vol,
        "orig_n_inverted_components": o_inv,
        "dec_n_inverted_components": d_inv,
        "volume_drift_pct": v_drift,
        "orig_euler": o_euler,
        "dec_euler": d_euler,
        "orig_component_eulers": o_comp_eulers,
        "dec_component_eulers": d_comp_eulers,
        "orig_n_components": o_comp,
        "dec_n_components": d_comp,
        "orig_n_boundary_edges": o_bnd,
        "dec_n_boundary_edges": d_bnd,
        "orig_n_non_manifold_edges": o_nme,
        "dec_n_non_manifold_edges": d_nme,
        "orig_n_non_manifold_vertices": o_nmv,
        "dec_n_non_manifold_vertices": d_nmv,
        "orig_n_inconsistent_edges": o_inc,
        "dec_n_inconsistent_edges": d_inc,
        "orig_is_closed_manifold": o_closed,
        "dec_is_closed_manifold": d_closed,
        "topology_preserved": topo_pres,
        "require_topology_preservation": req_topo,
        "thresholds": {
            "max_hausdorff_mm": max_h_t,
            "max_rms_mm": max_r_t,
            "max_volume_drift_pct": max_v_t,
        },
        "failure_reasons": exp_reasons,
    }


def print_and_decimation_qc_summary(
    printability_qc: Optional[GuidePrintabilityMeshQC] = None,
    decimation_qc: Optional[DecimationDeviationQC] = None,
    *,
    part_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Read-only, tamper-proof, PHI-free, ``allow_nan=False`` SLA printability & decimation QC summary.

    Enforces exact dataclass types, exact ``__dict__`` keys, absence of shadowed ``validate``,
    class-level ``validate`` plus independent algebraic re-verification, zero-echo ASCII PHI/F06/PII
    guard on ``part_id``, ``ESTIMATED`` / ``draft_ai`` / ``requires_doctor_confirmation=True`` labels,
    and never mutates ``ReviewGraph``.
    """
    clean_part_id = _qc_validate_part_id(part_id, "part_id")
    evaluated_checks: List[str] = []
    blocking_reasons: List[str] = []

    print_payload: Dict[str, Any]
    if printability_qc is None:
        print_payload = {"status": "NOT_EVALUATED", "passed": False}
    else:
        print_payload = _verify_and_serialize_printability(printability_qc)
        evaluated_checks.append("guide_printability_mesh_qc")
        blocking_reasons.extend(print_payload["failure_reasons"])
        if clean_part_id is not None and print_payload["part_id"] is not None and clean_part_id != print_payload["part_id"]:
            raise MeshPrintQCError("part_id không khớp với printability_qc.part_id")

    dec_payload: Dict[str, Any]
    if decimation_qc is None:
        dec_payload = {"status": "NOT_EVALUATED", "passed": False}
    else:
        dec_payload = _verify_and_serialize_decimation(decimation_qc)
        evaluated_checks.append("decimation_geometric_fidelity")
        blocking_reasons.extend(dec_payload["failure_reasons"])

    effective_part_id = clean_part_id if clean_part_id is not None else print_payload.get("part_id")

    if not evaluated_checks:
        overall_status = "UNKNOWN"
        blocking_reasons.append("NO_QC_INPUTS_PROVIDED")
    elif print_payload["status"] == "FAIL" or dec_payload["status"] == "FAIL":
        overall_status = "FAIL"
    elif dec_payload["status"] == "UNKNOWN":
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "summary_kind": "sla_guide_printability_and_decimation_fidelity_qc",
        "part_id": effective_part_id,
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "label": "ESTIMATED",
        "measurement_label": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "evaluated_checks": evaluated_checks,
        "blocking_reasons": blocking_reasons,
        "printability_qc": print_payload,
        "decimation_qc": dec_payload,
    }
    _json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload

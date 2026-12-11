"""A11-07: bước đóng lưới IOS hở ở lớp CAD (logic thuần Python, test được ngoài Slicer).

Bọc ``ivn.ios_close``: đóng từng lưới IOS của ca thật thành bản CAD kín (nhãn ESTIMATED, cần bác sĩ xác nhận),
KHÔNG thay lưới gốc trong bundle; kết quả chỉ là nháp, không tự ``approved`` (cổng ReviewGraph giữ nguyên).
Lỗi đóng được ghi lại bằng chữ (fail closed: không có lưới CAD), không chặn việc nạp ca.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ivn import ios_close
from ivn.ios_close import IOSCloseError, IOSCloseParams

from .demo_case import MeshData

LABEL_VI = "ƯỚC LƯỢNG (ESTIMATED) — lưới IOS đã đóng ở lớp CAD, cần bác sĩ xác nhận; không phải dữ liệu quét gốc"
CLOSED_SUFFIX = "_CAD_closed"


def is_open(vertices: Any, faces: Any) -> bool:
    f = np.asarray(faces, dtype=np.int64)
    if f.ndim != 2 or f.shape[0] == 0:
        return False
    nv = int(np.asarray(vertices).shape[0])
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    k, r = d[:, 0] * nv + d[:, 1], d[:, 1] * nv + d[:, 0]
    return bool(np.any(~np.isin(r, k)))


def close_mesh_data(mesh: MeshData, params: Optional[IOSCloseParams] = None) -> Dict[str, Any]:
    """``{"ok": True, "mesh": MeshData, "report": dict}`` hoặc ``{"ok": False, "error": str}``; không raise."""
    try:
        p = params if params is not None else ios_close.load_preset(ios_close.default_preset_path())
        v, f, rep = ios_close.close_open_scan(mesh.vertices_lps, mesh.faces, params=p)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "status": "UNKNOWN"}
    out = MeshData(name=mesh.name + CLOSED_SUFFIX, vertices_lps=v, faces=f)
    return {"ok": True, "mesh": out, "report": rep.as_dict(), "label_vi": LABEL_VI}


def close_bundle_meshes(bundle: Any, params: Optional[IOSCloseParams] = None, *, force: bool = False) -> Dict[str, Dict[str, Any]]:
    """Đóng mọi lưới hở của bundle -> ``bundle.cad_meshes[name]`` và ``bundle.meta["ios_close"][name]`` (JSON-safe)."""
    cad = getattr(bundle, "cad_meshes", None)
    if cad is None:
        cad = {}
        bundle.cad_meshes = cad
    info: Dict[str, Dict[str, Any]] = bundle.meta.setdefault("ios_close", {})
    for m in bundle.meshes:
        if m.name in info and not force:
            continue
        if not is_open(m.vertices_lps, m.faces):
            info[m.name] = {"status": "NOT_NEEDED", "reason": "lưới đã kín"}
            continue
        res = close_mesh_data(m, params)
        if res["ok"]:
            cad[m.name] = res["mesh"]
            info[m.name] = res["report"]
        else:
            cad.pop(m.name, None)
            info[m.name] = {"status": "UNKNOWN", "error": res["error"]}
    return info


def cad_mesh_for(bundle: Any, name: str, params: Optional[IOSCloseParams] = None) -> Optional[MeshData]:
    """Lưới dùng cho CAD (offset/SDF/thân máng): bản đóng nếu cần, ``None`` nếu không đóng được (fail closed)."""
    src = next((m for m in bundle.meshes if m.name == name), None)
    if src is None:
        return None
    if not is_open(src.vertices_lps, src.faces):
        return src
    if name not in getattr(bundle, "cad_meshes", {}):
        close_bundle_meshes(bundle, params)
    return getattr(bundle, "cad_meshes", {}).get(name)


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

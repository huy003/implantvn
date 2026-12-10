"""Đẩy :class:`DemoCaseBundle` vào MRML (lazy ``slicer``/``vtk``; test bằng fake module).

Mọi chuyển đổi LPS->RAS đi qua ``logic.mrml_bridge`` (-> ``ivn.frames``).
Trụ implant dựng từ D, L và trục (hình trụ có nắp) chỉ để HIỂN THỊ, không phải số đo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .demo_case import DEMO_DISCLAIMER_VI, SEGMENT_SPECS, DemoCaseBundle, ImplantPose, MeshData
from .mrml_bridge import (
    array_and_affine_lps_to_volume_node,
    line_markup_from_points_lps,
    model_node_from_mesh_lps,
    segmentation_node_from_masks_lps,
)

COLOR_CROWN = (0.95, 0.95, 0.98)
COLOR_IOS = (0.85, 0.80, 0.75)
COLOR_IMPLANT_SELECTED = (1.0, 0.45, 0.05)
COLOR_IMPLANT_CANDIDATE = (0.65, 0.70, 0.78)
COLOR_AXIS = (1.0, 0.1, 0.1)

# Bước workflow mà từng nhóm node thuộc về (ẩn khi bước chưa mở khóa).
STEP_OF_GROUP: Dict[str, int] = {
    "volume": 1,
    "segmentation": 3,
    "ios": 4,
    "crown": 6,
    "implant_candidates": 7,
    "implant_axis": 7,
}
# Map sang layer của logic.layers để sync_layer_display_nodes dùng được.
LAYER_OF_GROUP: Dict[str, str] = {
    "volume": "cbct_volume",
    "ios": "ios",
    "crown": "virtual_crown",
    "implant_candidates": "implant_envelope",
}


def build_implant_cylinder_mesh(
    pose: ImplantPose, *, n_segments: int = 24
) -> Tuple[np.ndarray, np.ndarray]:
    """Hình trụ kín (platform -> apex) theo D, L và trục, trong ``CBCT_LPS``."""
    if n_segments < 3:
        raise ValueError("n_segments phải >= 3")
    axis = np.asarray(pose.axis_lps, dtype=float)
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Trục implant suy biến")
    axis = axis / norm
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - axis * float(np.dot(ref, axis))
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    radius = 0.5 * float(pose.diameter_mm)
    plat = np.asarray(pose.platform_lps, dtype=float)
    apex = plat + axis * float(pose.length_mm)
    ang = np.linspace(0.0, 2.0 * np.pi, n_segments, endpoint=False)
    ring = np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v)
    verts = np.vstack([plat + radius * ring, apex + radius * ring, plat[None, :], apex[None, :]])
    top_c, bot_c = 2 * n_segments, 2 * n_segments + 1
    faces: List[Tuple[int, int, int]] = []
    for i in range(n_segments):
        j = (i + 1) % n_segments
        faces.append((i, j, n_segments + j))
        faces.append((i, n_segments + j, n_segments + i))
        faces.append((top_c, j, i))
        faces.append((bot_c, n_segments + i, n_segments + j))
    return verts, np.asarray(faces, dtype=np.int64)


@dataclass
class DemoSceneRefs:
    """Tham chiếu node đã tạo, nhóm theo bước workflow."""

    volume_node: Any = None
    segmentation_node: Any = None
    groups: Dict[str, List[Any]] = field(default_factory=dict)
    implant_nodes: Dict[str, Any] = field(default_factory=dict)
    axis_node: Any = None
    disclaimer: str = DEMO_DISCLAIMER_VI

    def all_nodes(self) -> List[Any]:
        out: List[Any] = []
        for nodes in self.groups.values():
            out.extend(nodes)
        return out

    def remove_all(self) -> None:
        """Xóa mọi node demo khỏi scene (dùng khi nạp lại ca)."""
        import slicer  # type: ignore

        for node in self.all_nodes():
            slicer.mrmlScene.RemoveNode(node)
        self.groups.clear()
        self.implant_nodes.clear()

    def layer_node_map(self) -> Dict[str, Any]:
        """Map layer_id -> node, dùng với ``sync_layer_display_nodes``."""
        mapping: Dict[str, Any] = {}
        for group, layer_id in LAYER_OF_GROUP.items():
            nodes = self.groups.get(group) or []
            if nodes:
                mapping[layer_id] = nodes[0]
        return mapping

    def apply_gate_visibility(self, can_open_step: Callable[[int], bool]) -> Dict[str, bool]:
        """Chỉ hiện node của bước đã mở khóa; trả về {nhóm: hiện/ẩn}."""
        result: Dict[str, bool] = {}
        for group, nodes in self.groups.items():
            visible = bool(can_open_step(STEP_OF_GROUP[group]))
            result[group] = visible
            for node in nodes:
                disp = node.GetDisplayNode() if hasattr(node, "GetDisplayNode") else None
                if disp is not None and hasattr(disp, "SetVisibility"):
                    disp.SetVisibility(1 if visible else 0)
        return result


def _add_mesh(mesh: MeshData, *, name: str, color: Sequence[float], opacity: float) -> Any:
    return model_node_from_mesh_lps(
        mesh.vertices_lps, mesh.faces, name=name, color_rgb=color, opacity=opacity
    )


def load_demo_scene(bundle: DemoCaseBundle) -> DemoSceneRefs:
    """Tạo volume, segmentation, mô hình IOS/mão/trụ implant và markup trục trong MRML."""
    refs = DemoSceneRefs(disclaimer=bundle.disclaimer_vi)
    prefix = f"ImplantVN_{bundle.case_key.upper()}"

    vol_node = array_and_affine_lps_to_volume_node(
        bundle.volume_data, bundle.volume_affine_lps, name=f"{prefix}_CBCT"
    )
    refs.volume_node = vol_node
    refs.groups["volume"] = [vol_node]

    mask_arrays = {k: m.data for k, m in bundle.masks.items()}
    refs.segmentation_node = segmentation_node_from_masks_lps(
        mask_arrays, SEGMENT_SPECS, vol_node, name=f"{prefix}_Segmentation"
    )
    refs.groups["segmentation"] = [refs.segmentation_node]

    refs.groups["ios"] = [_add_mesh(bundle.ios_mesh, name=f"{prefix}_IOS", color=COLOR_IOS, opacity=0.8)]
    refs.groups["crown"] = [
        _add_mesh(bundle.crown_mesh, name=f"{prefix}_Crown", color=COLOR_CROWN, opacity=0.9)
    ]

    cand_nodes: List[Any] = []
    for opt in bundle.options:
        if opt.is_pipeline_selected:
            continue  # trụ đã chọn dựng từ kế hoạch đã duyệt bên dưới
        pose = ImplantPose(
            opt.diameter_mm, opt.length_mm, opt.platform_lps, opt.axis_lps, opt.catalog_ref, opt.graft_type
        )
        verts, faces = build_implant_cylinder_mesh(pose)
        node = model_node_from_mesh_lps(
            verts, faces, name=f"{prefix}_Cand_{opt.option_id}", color_rgb=COLOR_IMPLANT_CANDIDATE, opacity=0.35
        )
        refs.implant_nodes[opt.option_id] = node
        cand_nodes.append(node)
    sel_verts, sel_faces = build_implant_cylinder_mesh(bundle.selected_implant)
    sel_node = model_node_from_mesh_lps(
        sel_verts,
        sel_faces,
        name=f"{prefix}_Implant_{bundle.selected_option_id}",
        color_rgb=COLOR_IMPLANT_SELECTED,
        opacity=0.85,
    )
    refs.implant_nodes[bundle.selected_option_id] = sel_node
    cand_nodes.append(sel_node)
    refs.groups["implant_candidates"] = cand_nodes

    pose = bundle.selected_implant
    axis = np.asarray(pose.axis_lps, dtype=float)
    axis = axis / np.linalg.norm(axis)
    plat = np.asarray(pose.platform_lps, dtype=float)
    apex = plat + axis * pose.length_mm
    refs.axis_node = line_markup_from_points_lps(
        tuple(plat), tuple(apex), name=f"{prefix}_ImplantAxis", color_rgb=COLOR_AXIS
    )
    refs.groups["implant_axis"] = [refs.axis_node]
    return refs


__all__ = [
    "DemoSceneRefs",
    "STEP_OF_GROUP",
    "build_implant_cylinder_mesh",
    "load_demo_scene",
]

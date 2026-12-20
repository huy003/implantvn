"""Bước 4: tư thế IOS → CBCT_LPS và các số đo nháp để bác sĩ xem lại."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import logging
import math
import threading
import warnings
from dataclasses import dataclass, field, fields as dc_fields
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn import bite, frames, reg, reg_auto, reg_crown, reg_init_triplet, reg_metrics, reg_p2v, reg_stability
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import GeometryError, LabelMap, assert_affine_matches
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_strict_dataclass_dict,
)

from .demo_case import _find_repo_root

MODES = ("triplet", "landmark", "crown")
Mesh = tuple[np.ndarray, np.ndarray]


@dataclass
class RegistrationVolume(Volume):
    target_teeth: Optional[LabelMap] = None
    opposing_teeth: Optional[LabelMap] = None


@dataclass(frozen=True)
class RegistrationSurface:
    """Keep acquisition evidence with the cached VTK surface across manual edits."""

    mesh: Mesh
    volume: Volume
    iso_value: Optional[float] = None

    def __iter__(self):
        return iter(self.mesh)


def _enamel_options(volume: Optional[Volume]) -> dict:
    if isinstance(volume, RegistrationVolume):
        return dict(target_teeth=volume.target_teeth, opposing_teeth=volume.opposing_teeth)
    return {}


def _rejections(support: tuple[reg.LandmarkSupport, ...]) -> str:
    labels = {
        "outside_fov": "ngoài FOV", "soft_tissue": "mô mềm", "metal": "kim loại",
        "opposing_enamel": "men hàm đối diện", "ambiguous_jaw": "không phân biệt được hai hàm",
        "jaw_unconfirmed": "thiếu bằng chứng đúng hàm", "indeterminate": "không đánh giá được men",
        "no_volume": "thiếu volume, không đánh giá được men",
    }
    return ", ".join(f"mốc {s.landmark_id} ({labels[s.reason]})" for s in support if not s.supported)


@dataclass(frozen=True)
class RegistrationPreset:
    default_mode: str
    registration: reg.RegistrationConfig
    triplet: dict
    crown: dict
    stability: reg_stability.StabilityConfig
    surface_match_radius_mm: float
    crown_mask_match_radius_mm: float
    preset_source: str
    auto: dict = field(default_factory=dict)  # A11-16: tham so de xuat tu dong (config/presets, can bac si duyet)


def load_registration_preset(path: Optional[Path] = None, approved: Any = None) -> RegistrationPreset:
    if path is None:
        path = _find_repo_root() / "config" / "presets" / "registration_bsr_observed.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["preset_source"] != "bsr_observed"
            or data["requires_doctor_confirmation"] is not True
            or data["default_mode"] not in MODES):
        raise reg.RegistrationError("Preset đăng ký thiếu nguồn hoặc yêu cầu bác sĩ xác nhận")
    ivn = data["ivn_parameters"]
    reg_params, stab_params = dict(ivn["registration"]), dict(ivn["stability"])
    if approved is not None:  # A11-14: giá trị bác sĩ đã duyệt (real_unlock) ghi đè preset quan sát BSR
        for key, val in approved.values.items():
            group, name = key.split(".", 1)
            tgt = reg_params if group == "registration" else stab_params if group == "stability" else None
            if tgt is not None and name in tgt:
                tgt[name] = int(val) if isinstance(tgt[name], int) and not isinstance(tgt[name], bool) else float(val)
    config = reg.RegistrationConfig(**reg_params)
    reg._validate_config(config)
    stability = reg_stability.StabilityConfig(**stab_params)
    reg_stability._validate_stability_config(stability, has_poi=False)
    return RegistrationPreset(
        data["default_mode"], config,
        {**ivn["triplet"], **data["bsr_observations"]["triplet"]},
        ivn["crown"], stability,
        reg_init_triplet._require_pos(ivn["surface_match_radius_mm"], "surface_match_radius_mm"),
        reg_init_triplet._require_pos(ivn["crown_mask_match_radius_mm"], "crown_mask_match_radius_mm"),
        data["preset_source"],
        dict(ivn.get("auto", {})),
    )


@dataclass(frozen=True)
class BitePreset:
    """Preset quan sát BSR cho khớp cắn (BuccalBite) và Scanbody (SHOT352) ở Bước 4."""

    bite_config: bite.BiteConfig
    bsr_observations: dict
    scanbody_descriptor_radius: float
    scanbody_support_radius_min_mm: float
    scanbody_support_radius_edge_factor: float
    preset_source: str
    requires_doctor_confirmation: bool = True


_REQUIRED_BSR_BUCCAL_KEYS = {
    "source": str,
    "icp_class": str,
    "single_bite_required_meshes": int,
    "dual_bite_required_meshes": int,
    "arch_decimate_max_elements": int,
    "dual_scan_decimate_max_elements": int,
    "initial_correspondence_field_mm": float,
    "max_icp_iterations": int,
}
_REQUIRED_BSR_SCANBODY_KEYS = {
    "source": str,
    "source_dihedral_min_deg": float,
    "target_curvature_score_min": float,
    "target_curvature_score_max": float,
    "voxel_grid_edge_factor": float,
    "shot_support_radius_mm": float,
    "shot_min_neighbors": int,
    "sac_max_iterations": int,
    "sac_samples": int,
    "sac_k_correspondences": int,
    "sac_edge_similarity": float,
    "sac_inlier_threshold_mm": float,
    "sac_min_inlier_fraction": float,
    "icp_max_iterations": int,
    "icp_max_correspondence_mm": float,
    "perturbation_starts": int,
}


def _strict_json_dict(text: str, label: str) -> dict:
    def _no_dup(pairs: list[tuple[str, Any]]) -> dict:
        out: dict = {}
        for k, val in pairs:
            if k in out:
                raise reg.RegistrationError(f"{label}: khóa JSON bị trùng ({k!r})")
            out[k] = val
        return out

    def _no_const(tok: str) -> Any:
        raise reg.RegistrationError(f"{label}: hằng số JSON không hữu hạn ({tok})")

    try:
        data = json.loads(text, object_pairs_hook=_no_dup, parse_constant=_no_const)
    except json.JSONDecodeError as exc:
        raise reg.RegistrationError(f"{label}: JSON không hợp lệ ({exc})") from exc
    if not isinstance(data, dict):
        raise reg.RegistrationError(f"{label}: gốc JSON phải là object")
    return data


def _positive_finite_float(val: Any, label: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise reg.RegistrationError(f"{label}: cần số thực dương hữu hạn")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise reg.RegistrationError(f"{label}: cần số thực dương hữu hạn") from exc
    if not math.isfinite(out) or out <= 0.0:
        raise reg.RegistrationError(f"{label}: cần số thực dương hữu hạn")
    return out


def _validate_observed_block(block: Any, spec: dict[str, type], label: str) -> dict:
    if not isinstance(block, dict) or set(block.keys()) != set(spec.keys()):
        raise reg.RegistrationError(f"{label}: thiếu hoặc thừa trường quan sát BSR")
    checked: dict = {}
    for key, expected in spec.items():
        val = block[key]
        if isinstance(val, (bool, np.bool_)):
            raise reg.RegistrationError(f"{label}.{key}: không chấp nhận bool")
        if expected is str:
            if not isinstance(val, str) or not val.strip():
                raise reg.RegistrationError(f"{label}.{key}: cần chuỗi nguồn BSR khác rỗng")
            checked[key] = val.strip()
        elif expected is int:
            if not isinstance(val, int) or val <= 0:
                raise reg.RegistrationError(f"{label}.{key}: cần số nguyên dương")
            checked[key] = int(val)
        else:
            checked[key] = _positive_finite_float(val, f"{label}.{key}")
    return checked


def load_bite_preset(path: Optional[Path] = None) -> BitePreset:
    """Nạp và kiểm tra fail-closed ``config/presets/bite_bsr_observed.json``."""
    if path is None:
        path = _find_repo_root() / "config" / "presets" / "bite_bsr_observed.json"
    if not path.is_file():
        raise reg.RegistrationError(f"Không tìm thấy preset bite_bsr_observed: {path}")
    data = _strict_json_dict(path.read_text(encoding="utf-8"), "bite_bsr_observed")
    if set(data.keys()) != {"preset_source", "requires_doctor_confirmation", "bsr_observations", "ivn_parameters"}:
        raise reg.RegistrationError("Preset khớp cắn thiếu hoặc thừa trường cấp gốc")
    if data.get("preset_source") != "bsr_observed" or data.get("requires_doctor_confirmation") is not True:
        raise reg.RegistrationError("Preset khớp cắn thiếu nhãn bsr_observed hoặc requires_doctor_confirmation=true")

    obs = data.get("bsr_observations")
    if not isinstance(obs, dict) or set(obs.keys()) != {"buccal_bite", "scanbody"}:
        raise reg.RegistrationError("Preset khớp cắn thiếu mục bsr_observations.{buccal_bite, scanbody}")
    obs_checked = {
        "buccal_bite": _validate_observed_block(obs["buccal_bite"], _REQUIRED_BSR_BUCCAL_KEYS, "buccal_bite"),
        "scanbody": _validate_observed_block(obs["scanbody"], _REQUIRED_BSR_SCANBODY_KEYS, "scanbody"),
    }

    ivn = data.get("ivn_parameters")
    if not isinstance(ivn, dict) or set(ivn.keys()) != {"source", "bite_config", "scanbody"}:
        raise reg.RegistrationError("Preset khớp cắn thiếu mục ivn_parameters.{source, bite_config, scanbody}")
    if not isinstance(ivn["source"], str) or not ivn["source"].strip():
        raise reg.RegistrationError("Preset khớp cắn thiếu nguồn ivn_parameters.source")

    raw_bite = ivn["bite_config"]
    expected_bite_fields = set(bite.BiteConfig.__dataclass_fields__.keys())
    if not isinstance(raw_bite, dict) or set(raw_bite.keys()) != expected_bite_fields:
        raise reg.RegistrationError("Preset khớp cắn thiếu hoặc thừa trường BiteConfig")
    try:
        bite_cfg = bite.BiteConfig(**raw_bite)
        bite._validate_config(bite_cfg)
    except (bite.BiteError, TypeError, ValueError, OverflowError) as exc:
        raise reg.RegistrationError(f"BiteConfig không hợp lệ: {exc}") from exc

    raw_sb = ivn["scanbody"]
    req_sb = {"descriptor_radius", "support_radius_min_mm", "support_radius_edge_factor"}
    if not isinstance(raw_sb, dict) or set(raw_sb.keys()) != req_sb:
        raise reg.RegistrationError("Preset scanbody thiếu hoặc thừa trường")
    sb_vals: dict[str, float] = {}
    for k in req_sb:
        sb_vals[k] = _positive_finite_float(raw_sb[k], f"ivn_parameters.scanbody.{k}")
    if sb_vals["descriptor_radius"] > math.sqrt(2.0):
        raise reg.RegistrationError("descriptor_radius vượt giới hạn chuẩn hóa L2 sqrt(2)")

    return BitePreset(
        bite_config=bite_cfg,
        bsr_observations=obs_checked,
        scanbody_descriptor_radius=sb_vals["descriptor_radius"],
        scanbody_support_radius_min_mm=sb_vals["support_radius_min_mm"],
        scanbody_support_radius_edge_factor=sb_vals["support_radius_edge_factor"],
        preset_source="bsr_observed",
        requires_doctor_confirmation=True,
    )


def _pairs(ios: Any, cbct: Any, *, minimum: int, name: str) -> Mesh:
    source = reg._validate_points(ios, f"{name} IOS", min_count=minimum)
    target = reg._validate_points(cbct, f"{name} CBCT", min_count=minimum)
    if source.shape != target.shape:
        raise reg.RegistrationError(f"{name}: số điểm IOS và CBCT phải bằng nhau")
    for points in (source, target):
        if not reg_p2v.distinct_point_mask(points).all():
            raise reg.RegistrationError(f"{name}: có điểm trùng")
    return source, target


def fit_landmark_pairs(ios: Any, cbct: Any, config: reg.RegistrationConfig) -> Mesh:
    source, target = _pairs(ios, cbct, minimum=config.min_landmark_pairs, name="Landmark khớp")
    if min(reg._landmark_spread_ratio(source), reg._landmark_spread_ratio(target)) < config.min_landmark_spread_ratio:
        raise reg.RegistrationError("Landmark khớp suy biến hoặc gần thẳng hàng")
    return source, target


def heldout_pairs(
    fit_ios: np.ndarray, fit_cbct: np.ndarray,
    eval_ios: Optional[np.ndarray], eval_cbct: Optional[np.ndarray],
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Check both lists before extracting a surface or starting a refinement."""
    if eval_ios is None and eval_cbct is None:
        return None, None
    source, target = _pairs(eval_ios, eval_cbct, minimum=1, name="Landmark kiểm định")
    for fit, held in ((fit_ios, source), (fit_cbct, target)):
        if not _unpicked(fit, held).all():
            raise reg.RegistrationError("Landmark kiểm định phải độc lập với landmark khớp")
    return source, target


def _unpicked(vertices: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Exclude every vertex within the inclusive Euclidean pick tolerance in mm."""
    return cKDTree(held).query(vertices)[0] > reg_p2v.COINCIDENT_MM


def _exclude_vertices(mesh: Mesh, held: Optional[np.ndarray]) -> tuple[Mesh, Optional[np.ndarray]]:
    """Omit picked mesh vertices and incident triangles, preserving the original row order."""
    if held is None:
        return mesh, None
    vertices, faces = mesh
    keep = _unpicked(vertices, held)
    if keep.all():
        return mesh, None
    faces = faces[keep[faces].all(axis=1)]
    if not len(faces):
        raise reg.RegistrationError("Không đủ bề mặt sau khi tách mốc kiểm định")
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    return (vertices[used], (np.cumsum(used) - 1)[faces]), used


def _checked_pose(pose: np.ndarray) -> np.ndarray:
    _reject_bool_input(pose, "pose")
    if isinstance(pose, (str, bytes, bytearray)) or np.ma.isMaskedArray(pose):
        raise frames.FrameError("Tư thế đăng ký không phải ma trận số thực 4x4 hữu hạn")
    try:
        raw = np.asarray(pose)
        if raw.dtype == np.dtype(bool):
            raise reg.RegistrationError("pose: không chấp nhận mảng bool")
        if raw.dtype == np.dtype(object):
            for elem in raw.flat:
                if isinstance(elem, (bool, np.bool_)):
                    raise reg.RegistrationError("pose: không chấp nhận giá trị bool")
                if not isinstance(elem, (int, float, np.integer, np.floating)):
                    raise frames.FrameError("Tư thế đăng ký không phải ma trận số thực 4x4 hữu hạn")
        elif raw.dtype.kind not in "iuf":
            raise frames.FrameError("Tư thế đăng ký không phải ma trận số thực 4x4 hữu hạn")
        mat = np.asarray(raw, dtype=np.float64)
    except (reg.RegistrationError, frames.FrameError):
        raise
    except (TypeError, ValueError, OverflowError, NotImplementedError):
        raise frames.FrameError("Tư thế đăng ký không phải ma trận số thực 4x4 hữu hạn") from None
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise frames.FrameError("Tư thế đăng ký chứa NaN/Inf hoặc sai kích thước 4x4")
    frames.assert_rigid(mat, tol=1e-9, name="transform_ios_to_cbct")
    if not np.array_equal(mat[3], [0, 0, 0, 1]) or not np.allclose(
        mat[:3, :3].T @ mat[:3, :3], np.eye(3), atol=1e-9, rtol=0
    ):
        raise frames.FrameError("Tư thế đăng ký không cứng (scale/shear hoặc hàng cuối sai)")
    return mat


@dataclass(frozen=True)
class BiteScanQC:
    """Read-only preview. No transform or review decision is published."""

    reason: str = ""
    upper_rms_mm: Optional[float] = None
    lower_rms_mm: Optional[float] = None
    scanbody_rms_mm: Optional[float] = None
    requires_doctor_confirmation: bool = True
    antagonist_transform_lps: Optional[np.ndarray] = None
    bite_transform_lps: Optional[np.ndarray] = None
    scanbody_transform_lps: Optional[np.ndarray] = None
    preset_source: str = "bsr_observed"
    review_status: str = reg_auto.REVIEW_STATUS

    @property
    def status(self) -> str:
        measurements = ((self.scanbody_rms_mm,) if self.scanbody_rms_mm is not None
                        else (self.upper_rms_mm, self.lower_rms_mm))
        if self.reason or any(v is None or not np.isfinite(v) or v < 0 for v in measurements):
            return "BLOCKED"
        return reg_auto.STATUS_ESTIMATED


def _polydata_to_ras_mesh(poly: Any, role: str) -> Mesh:
    """Trích mảng ``(vertices_ras_f64, faces_i64)`` từ ``vtkPolyData`` qua ``vtkTriangleFilter``."""
    if poly is None or not hasattr(poly, "GetNumberOfPoints") or int(poly.GetNumberOfPoints()) == 0:
        raise reg.RegistrationError(f"{role}: lưới MRML rỗng (không có đỉnh)")
    try:
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkFiltersCore import vtkTriangleFilter
    except Exception as exc:  # noqa: BLE001
        raise reg.RegistrationError(f"{role}: cần runtime VTK/Slicer để đọc vtkPolyData ({exc})") from exc

    tri_filter = vtkTriangleFilter()
    tri_filter.SetInputData(poly)
    tri_filter.PassLinesOff()
    tri_filter.PassVertsOff()
    tri_filter.Update()
    mesh = tri_filter.GetOutput()
    if mesh is None or int(mesh.GetNumberOfPolys()) == 0:
        raise reg.RegistrationError(f"{role}: lưới MRML không có mặt tam giác")
    pts_obj = mesh.GetPoints()
    if pts_obj is None or pts_obj.GetData() is None:
        raise reg.RegistrationError(f"{role}: thiếu mảng tọa độ đỉnh")
    v_ras = np.ascontiguousarray(vtk_to_numpy(pts_obj.GetData()), dtype=np.float64)
    if v_ras.ndim != 2 or v_ras.shape[1] != 3 or not np.all(np.isfinite(v_ras)):
        raise reg.RegistrationError(f"{role}: đỉnh MRML sai kích thước hoặc chứa NaN/Inf")
    n_polys = int(mesh.GetNumberOfPolys())
    conn = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray())
    if conn is None or conn.size != n_polys * 3:
        raise reg.RegistrationError(f"{role}: kết nối tam giác MRML không hợp lệ")
    faces = np.ascontiguousarray(conn, dtype=np.int64).reshape(n_polys, 3)
    return v_ras, faces


def extract_mrml_mesh_lps(model_node: Any, *, role: str = "Lưới MRML") -> Mesh:
    """Đọc ``vtkMRMLModelNode`` ngoài bundle (Slicer RAS -> ``CBCT_LPS`` qua ``ivn.frames``), fail-closed."""
    if model_node is None:
        raise reg.RegistrationError(f"{role}: chưa chọn node lưới MRML")
    if hasattr(model_node, "GetAttribute") and model_node.GetAttribute("ImplantVN.BitePreview") == "1":
        raise reg.RegistrationError(f"{role}: không được chọn lại node xem trước nháp")
    if hasattr(model_node, "GetParentTransformNode") and model_node.GetParentTransformNode() is not None:
        raise reg.RegistrationError(f"{role}: node MRML đang có transform cha; hãy Harden hoặc dùng lưới gốc")
    poly = model_node.GetPolyData() if hasattr(model_node, "GetPolyData") else None
    v_ras, faces = _polydata_to_ras_mesh(poly, role)
    v_lps = np.ascontiguousarray(frames.ras_to_lps_points(v_ras), dtype=np.float64)
    return reg._validate_mesh(v_lps, faces, role)


def external_bite_scan_qc(
    bundle: Any,
    primary: int,
    *,
    reference_mesh: Optional[Mesh],
    bite_mesh: Optional[Mesh] = None,
    scanbody: bool,
    pose: Optional[np.ndarray],
    preset: RegistrationPreset,
    bite_preset: Optional[BitePreset] = None,
    reference_name: str = "external_reference",
    bite_name: str = "external_bite",
) -> BiteScanQC:
    """Khớp nháp ``ESTIMATED / draft_ai`` với lưới MRML ngoài ca (Bite 2 hàm hoặc Scanbody SHOT352 nội tại).

    Không bao giờ sửa ``ReviewGraph`` hay tự duyệt. Mọi ma trận đầu ra đều ở ``CBCT_LPS`` và qua ``assert_rigid``.
    """
    meshes_list = getattr(bundle, "meshes", None)
    if meshes_list is None or primary < 0 or primary >= len(meshes_list):
        return BiteScanQC("thiếu lưới IOS hàm chính")
    if preset is None:
        return BiteScanQC("thiếu preset đăng ký")
    if pose is None:
        return BiteScanQC("thiếu tư thế IOS → CBCT")
    if reference_mesh is None:
        return BiteScanQC("thiếu bite/SHOT · chưa chọn node MRML đối kháng / Scanbody")
    if not scanbody and bite_mesh is None:
        return BiteScanQC("thiếu bite/SHOT · chưa chọn node MRML lưới cắn")

    try:
        bp = load_bite_preset() if bite_preset is None else bite_preset
        if (
            not isinstance(bp, BitePreset)
            or bp.preset_source != "bsr_observed"
            or bp.requires_doctor_confirmation is not True
        ):
            raise reg.RegistrationError("Preset khớp cắn không hợp lệ")
        bite._validate_config(bp.bite_config)

        t_primary = _checked_pose(pose)
        prim_obj = meshes_list[primary]
        prim_name = str(getattr(prim_obj, "name", "primary"))
        prim_v, prim_f = reg._validate_mesh(prim_obj.vertices_lps, prim_obj.faces, "primary_ios")
        ref_v, ref_f = reg._validate_mesh(*reference_mesh, "external_reference")
        if reference_name == prim_name:
            return BiteScanQC("thiếu bite/SHOT · trùng tên lưới đối chứng", preset_source=bp.preset_source)

        if scanbody:
            _, step_b = reg._scanbody_source_edges(ref_v, ref_f)
            mean_edge = float(step_b) / float(np.float32(0.6))
            support_rad = max(
                float(bp.scanbody_support_radius_min_mm),
                float(bp.scanbody_support_radius_edge_factor) * mean_edge,
            )
            features = reg_auto.ScanbodyFeatures(
                target_faces=prim_f,
                source_shot=None,
                target_shot=None,
                descriptor_radius=float(bp.scanbody_descriptor_radius),
                support_radius_mm=support_rad,
            )
            target_pts = frames.apply(t_primary, prim_v)
            target_nrm = reg._compute_vertex_normals(target_pts, prim_f)
            proposal = reg_auto.propose_ios_to_cbct(
                ref_v,
                ref_f,
                target_pts,
                target_nrm,
                scanbody=features,
                config=reg_auto.AutoRegConfig(**preset.auto["config"]),
                gates=preset.registration,
                stability=preset.stability,
            )
            if (
                proposal.status != reg_auto.STATUS_ESTIMATED
                or proposal.method != "scanbody"
                or proposal.transform_ios_to_cbct is None
            ):
                return BiteScanQC(
                    ", ".join(proposal.reasons) or "không khớp được scanbody",
                    preset_source=bp.preset_source,
                )
            t_sb = _checked_pose(proposal.transform_ios_to_cbct)
            return BiteScanQC(
                scanbody_rms_mm=proposal.metrics.get("surface_rms_mm"),
                scanbody_transform_lps=t_sb,
                preset_source=bp.preset_source,
            )

        assert bite_mesh is not None
        bt_v, bt_f = reg._validate_mesh(*bite_mesh, "external_bite")
        if len({prim_name, reference_name, bite_name}) != 3:
            return BiteScanQC("thiếu bite/SHOT · chọn các lưới riêng biệt", preset_source=bp.preset_source)

        pathway = getattr(bundle, "pathway", None)
        if pathway == "maxilla":
            res = bite.align_bite(
                prim_v, prim_f, ref_v, ref_f, bt_v, bt_f,
                T_upper_to_cbct=t_primary,
                config=bp.bite_config,
            )
            if not res.passed:
                return BiteScanQC(
                    ", ".join(res.reasons) or "QC khớp cắn không đạt",
                    preset_source=bp.preset_source,
                )
            t_ant = _checked_pose(res.T_lower_to_cbct)
            t_bite = _checked_pose(res.T_bite_to_cbct)
        elif pathway == "mandible":
            # Khớp tương đối trong hệ IOS_UPPER (T_upper = I_4), sau đó chuyển cứng sang CBCT_LPS qua T_lower_to_cbct.
            res = bite.align_bite(
                ref_v, ref_f, prim_v, prim_f, bt_v, bt_f,
                T_upper_to_cbct=None,
                config=bp.bite_config,
            )
            if not res.passed:
                return BiteScanQC(
                    ", ".join(res.reasons) or "QC khớp cắn không đạt",
                    preset_source=bp.preset_source,
                )
            t_lower_in_upper = _checked_pose(res.T_lower_to_cbct)
            t_bite_in_upper = _checked_pose(res.T_bite_to_cbct)
            t_ant = _checked_pose(t_primary @ frames.inverse_rigid(t_lower_in_upper))
            t_bite = _checked_pose(t_ant @ t_bite_in_upper)
        else:
            return BiteScanQC("không xác định được hàm", preset_source=bp.preset_source)

        return BiteScanQC(
            upper_rms_mm=res.upper_residual_mm,
            lower_rms_mm=res.lower_residual_mm,
            antagonist_transform_lps=t_ant,
            bite_transform_lps=t_bite,
            preset_source=bp.preset_source,
        )
    except (
        bite.BiteError, reg.RegistrationError, frames.FrameError, ValueError, TypeError,
        KeyError, OverflowError, np.linalg.LinAlgError,
    ) as exc:
        return BiteScanQC(f"Dữ liệu bite/SHOT không hợp lệ · {exc}")


def bite_scan_qc(bundle: Any, primary: int, reference: int, bite_index: int, *,
                 scanbody: bool, pose: Optional[np.ndarray], preset: RegistrationPreset) -> BiteScanQC:
    """Indices are zero-based. Only use evidence supplied with this bundle.

    meta.bite_config contains explicit BiteConfig parameters. For a mandibular
    case the opposing upper mesh also needs its own upper_to_cbct[name].
    meta.scanbody binds the two original SHOT arrays to source/target mesh names.
    """
    indices = (primary, reference) if scanbody else (primary, reference, bite_index)
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(bundle.meshes) for i in indices):
        return BiteScanQC("thiếu bite/SHOT · chọn các lưới riêng biệt")
    meshes = [bundle.meshes[i] for i in indices]
    if len({m.name for m in meshes}) != len(indices):
        return BiteScanQC("thiếu bite/SHOT · tên lưới trùng")
    meta = getattr(bundle, "meta", None)
    if not isinstance(meta, dict):
        return BiteScanQC("thiếu bite/SHOT · cần dữ liệu đối chứng")
    try:
        if scanbody:
            target, source = meshes
            data = meta.get("scanbody")
            if (not isinstance(data, dict) or data.get("source") != source.name
                    or data.get("target") != target.name
                    or not {"source_shot", "target_shot", "descriptor_radius"} <= data.keys()):
                return BiteScanQC("thiếu bite/SHOT · cần SHOT đúng cặp scanbody và IOS")
            if pose is None:
                return BiteScanQC("thiếu tư thế IOS → CBCT")
            vertices, faces = reg._validate_mesh(target.vertices_lps, target.faces, "scanbody_target")
            features = reg_auto.ScanbodyFeatures(faces, np.asarray(data["source_shot"]),
                                                 np.asarray(data["target_shot"]), data["descriptor_radius"])
            points = frames.apply(_checked_pose(pose), vertices)
            normals = reg._compute_vertex_normals(points, faces)
            proposal = reg_auto.propose_ios_to_cbct(
                source.vertices_lps, source.faces, points, normals, scanbody=features,
                config=reg_auto.AutoRegConfig(**preset.auto["config"]),
                gates=preset.registration, stability=preset.stability,
            )
            if proposal.status != reg_auto.STATUS_ESTIMATED or proposal.method != "scanbody":
                return BiteScanQC(", ".join(proposal.reasons) or "không khớp được scanbody")
            _checked_pose(proposal.transform_ios_to_cbct)
            return BiteScanQC(scanbody_rms_mm=proposal.metrics.get("surface_rms_mm"))

        if bundle.pathway == "maxilla":
            upper, lower, scan = meshes
            upper_pose = pose
        elif bundle.pathway == "mandible":
            lower, upper, scan = meshes
            transforms = meta.get("upper_to_cbct")
            upper_pose = transforms.get(upper.name) if isinstance(transforms, dict) else None
        else:
            return BiteScanQC("không xác định được hàm")
        if upper_pose is None:
            return BiteScanQC("thiếu tư thế hàm trên → CBCT")
        if not isinstance(meta.get("bite_config"), dict):
            return BiteScanQC("thiếu cấu hình QC khớp cắn")
        result = bite.align_bite(
            upper.vertices_lps, upper.faces, lower.vertices_lps, lower.faces,
            scan.vertices_lps, scan.faces, T_upper_to_cbct=_checked_pose(upper_pose),
            config=bite.BiteConfig(**meta["bite_config"]),
        )
        if not result.passed:
            return BiteScanQC(", ".join(result.reasons) or "QC khớp cắn không đạt")
        _checked_pose(result.T_lower_to_cbct)
        _checked_pose(result.T_bite_to_cbct)
        return BiteScanQC(upper_rms_mm=result.upper_residual_mm, lower_rms_mm=result.lower_residual_mm)
    except (bite.BiteError, reg.RegistrationError, frames.FrameError, ValueError, TypeError,
            KeyError, OverflowError, np.linalg.LinAlgError) as exc:
        return BiteScanQC(f"Dữ liệu bite/SHOT không hợp lệ · {exc}")


def _reject_bool_input(value: Any, label: str, *, _depth: int = 0) -> None:
    if _depth > 8:
        raise reg.RegistrationError(f"{label}: cấu trúc đầu vào lồng nhau quá sâu")
    if isinstance(value, (bool, np.bool_)):
        raise reg.RegistrationError(f"{label}: không chấp nhận kiểu bool")
    if isinstance(value, memoryview):
        if value.format == "?":
            raise reg.RegistrationError(f"{label}: không chấp nhận memoryview kiểu bool")
        try:
            arr_mv = np.asarray(value)
        except Exception:  # noqa: BLE001
            raise reg.RegistrationError(f"{label}: memoryview đầu vào không hợp lệ") from None
        if arr_mv.dtype == np.dtype(bool):
            raise reg.RegistrationError(f"{label}: không chấp nhận mảng bool")
        if arr_mv.dtype == np.dtype(object):
            for x in arr_mv.flat:
                _reject_bool_input(x, label, _depth=_depth + 1)
        return
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool):
            raise reg.RegistrationError(f"{label}: không chấp nhận mảng bool")
        if value.dtype == np.dtype(object):
            for x in value.flat:
                _reject_bool_input(x, label, _depth=_depth + 1)
        return
    if hasattr(value, "__array__") or hasattr(value, "__array_interface__"):
        try:
            arr_custom = np.asarray(value)
        except Exception:  # noqa: BLE001
            raise reg.RegistrationError(f"{label}: đối tượng mảng đầu vào không hợp lệ") from None
        if arr_custom.dtype == np.dtype(bool):
            raise reg.RegistrationError(f"{label}: không chấp nhận mảng bool")
        if arr_custom.dtype == np.dtype(object):
            for x in arr_custom.flat:
                _reject_bool_input(x, label, _depth=_depth + 1)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            _reject_bool_input(item, label, _depth=_depth + 1)


def manual_transform(
    base_pose: np.ndarray,
    translation_mm: Sequence[float],
    rotation_deg: Sequence[float],
    pivot_lps: Sequence[float],
) -> np.ndarray:
    """Xoay quanh mốc đích (LPS cố định, lần lượt X/Y/Z), rồi dịch trong CBCT_LPS."""
    _reject_bool_input(base_pose, "base_pose")
    _reject_bool_input(translation_mm, "translation_mm")
    _reject_bool_input(rotation_deg, "rotation_deg")
    _reject_bool_input(pivot_lps, "pivot_lps")
    base = _checked_pose(base_pose)
    try:
        values = np.asarray([translation_mm, rotation_deg, pivot_lps], dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise reg.RegistrationError("Dịch, xoay và tâm xoay phải là 3-vector hữu hạn") from exc
    if values.shape != (3, 3) or not np.all(np.isfinite(values)):
        raise reg.RegistrationError("Dịch, xoay và tâm xoay phải là 3-vector hữu hạn")
    translation, angles, pivot = values
    delta = np.eye(4)
    rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    delta[:3, :3] = rotation
    delta[:3, 3] = pivot - rotation @ pivot + translation
    frames.assert_rigid(delta, name="manual_delta_lps")
    return _checked_pose(delta @ base)


def manual_parameters(base_pose: np.ndarray, pose: np.ndarray, pivot_lps: Sequence[float]) -> np.ndarray:
    """Invert manual_transform in fixed LPS axes. Translation is the pivot displacement."""
    _reject_bool_input(base_pose, "base_pose")
    _reject_bool_input(pose, "pose")
    _reject_bool_input(pivot_lps, "pivot_lps")
    if isinstance(pivot_lps, (str, bytes, bytearray)) or np.ma.isMaskedArray(pivot_lps):
        raise reg.RegistrationError("Tâm xoay CBCT không hợp lệ")
    try:
        pivot = np.asarray(pivot_lps, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise reg.RegistrationError("Tâm xoay CBCT không hợp lệ") from None
    if pivot.shape != (3,) or not np.isfinite(pivot).all():
        raise reg.RegistrationError("Tâm xoay CBCT không hợp lệ")
    base, current = _checked_pose(base_pose), _checked_pose(pose)
    delta = _checked_pose(current @ frames.inverse_rigid(base))
    with warnings.catch_warnings():
        # At pitch ±90° SciPy returns the equivalent XYZ representation with Z=0.
        warnings.filterwarnings("ignore", message="Gimbal lock detected", category=UserWarning)
        angles = Rotation.from_matrix(delta[:3, :3]).as_euler("xyz", degrees=True)
    return np.r_[frames.apply(delta, pivot)[0] - pivot, angles]


def rotation_center(volume: Volume, fit_cbct: np.ndarray) -> np.ndarray:
    """Use the CBCT landmark centroid, falling back to the physical volume centre."""
    if len(fit_cbct):
        return reg._validate_points(fit_cbct, "Tâm mốc CBCT", min_count=1).mean(axis=0)
    return volume.index_to_lps((np.array(volume.data.shape[::-1]) - 1) / 2)[0]


def _triplet_seed(ios: Mesh, target: Mesh, preset: RegistrationPreset) -> np.ndarray:
    points = []
    for vertices, faces in (ios, target):
        normals = reg._compute_vertex_normals(vertices, faces)
        valid = np.linalg.norm(normals, axis=1) > 1e-9
        points.extend((vertices[valid], normals[valid]))
    result = reg_init_triplet.triplet_initial_pose(*points, **preset.triplet)
    if not result.ok:
        raise reg.RegistrationError(f"Triplet không tìm được tư thế đủ tin cậy ({result.reason}). Chọn landmark + ICP.")
    return _checked_pose(result.transform)


_MAX_DIAG_COORD_MM = 1e100
_MAX_DIAG_INFO_ENTRY = 1e200


def _checked_observability_ratio(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise reg.RegistrationError("observability_ratio: cần số thực hữu hạn trong [0, 1]")
    try:
        out = float(value)
    except OverflowError:
        raise reg.RegistrationError("observability_ratio: vượt phạm vi float64") from None
    if not math.isfinite(out) or out < 0.0 or out > 1.0 + 1e-12:
        raise reg.RegistrationError("observability_ratio: cần số thực hữu hạn trong [0, 1]")
    return min(out, 1.0)


def _checked_diag_pose(pose: Any, field_name: str) -> np.ndarray:
    try:
        mat = _checked_pose(pose)
    except (reg.RegistrationError, frames.FrameError, TypeError, ValueError, OverflowError, NotImplementedError):
        raise reg.RegistrationError(f"{field_name} không phải biến đổi cứng SE(3) hợp lệ") from None
    if float(np.max(np.abs(mat[:3, 3]))) > _MAX_DIAG_COORD_MM:
        raise reg.RegistrationError(f"{field_name} có thành phần tịnh tiến vượt giới hạn an toàn")
    return mat


def _checked_numeric_ndarray(raw_val: Any, field_name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    _reject_bool_input(raw_val, field_name)
    if isinstance(raw_val, (str, bytes, bytearray)) or np.ma.isMaskedArray(raw_val):
        raise reg.RegistrationError(f"{field_name}: cần mảng số thực hữu hạn kích thước {expected_shape}")
    try:
        arr0 = np.asarray(raw_val)
        if arr0.dtype == np.dtype(bool):
            raise reg.RegistrationError(f"{field_name}: không chấp nhận mảng bool")
        if arr0.dtype == np.dtype(object):
            for elem in arr0.flat:
                if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, float, np.integer, np.floating)):
                    raise reg.RegistrationError(f"{field_name}: cần mảng số thực hữu hạn kích thước {expected_shape}")
        elif arr0.dtype.kind not in "iuf":
            raise reg.RegistrationError(f"{field_name}: cần mảng số thực hữu hạn kích thước {expected_shape}")
        arr = np.asarray(arr0, dtype=np.float64)
    except reg.RegistrationError:
        raise
    except (TypeError, ValueError, OverflowError, NotImplementedError):
        raise reg.RegistrationError(f"{field_name}: cần mảng số thực hữu hạn kích thước {expected_shape}") from None
    if arr.shape != expected_shape or not np.all(np.isfinite(arr)):
        raise reg.RegistrationError(f"{field_name}: cần mảng số thực hữu hạn kích thước {expected_shape}")
    return arr


def _checked_p2v_info_matrix(raw_info: Any) -> np.ndarray:
    info = _checked_numeric_ndarray(raw_info, "information_matrix", (6, 6))
    max_abs = float(np.max(np.abs(info)))
    if max_abs > _MAX_DIAG_INFO_ENTRY:
        raise reg.RegistrationError("information_matrix vượt giới hạn số học an toàn")
    if not np.allclose(info, info.T, atol=1e-6, rtol=1e-6):
        raise reg.RegistrationError("information_matrix phải đối xứng 6x6")
    try:
        eigs = np.linalg.eigvalsh(0.5 * (info + info.T))
    except np.linalg.LinAlgError:
        raise reg.RegistrationError("information_matrix không phân rã trị riêng được") from None
    if not np.all(np.isfinite(eigs)) or float(eigs[0]) < -1e-6 * max(1.0, max_abs):
        raise reg.RegistrationError("information_matrix phải xác định không âm (PSD)")
    return info


def _checked_p2v_center(raw_center: Any) -> np.ndarray:
    center = _checked_numeric_ndarray(raw_center, "center_lps_mm", (3,))
    if float(np.max(np.abs(center))) > _MAX_DIAG_COORD_MM:
        raise reg.RegistrationError("center_lps_mm vượt giới hạn tọa độ an toàn")
    return center


def _checked_diag_real(
    value: Any,
    field_name: str,
    *,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    allow_none: bool = False,
) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise reg.RegistrationError(f"{field_name}: thiếu giá trị số hữu hạn")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise reg.RegistrationError(f"{field_name}: cần số thực hữu hạn (từ chối bool/kiểu khác)")
    try:
        fval = float(value)
    except OverflowError:
        raise reg.RegistrationError(f"{field_name}: vượt phạm vi float64") from None
    if not math.isfinite(fval):
        raise reg.RegistrationError(f"{field_name}: không hữu hạn")
    if lo is not None and fval < lo:
        raise reg.RegistrationError(f"{field_name}: nhỏ hơn giới hạn tối thiểu {lo}")
    if hi is not None and fval > hi:
        raise reg.RegistrationError(f"{field_name}: vượt quá giới hạn tối đa {hi}")
    return fval


def p2v_diagnostics(result: reg_p2v.PointToVolumeResult) -> dict[str, Any]:
    """Chẩn đoán P2V thuần số hữu hạn (0 PHI, 0 NaN/Inf), ghi nhận khoảng cách trên ngưỡng observability & nhiễu kim loại."""
    if type(result) is not reg_p2v.PointToVolumeResult:
        raise reg.RegistrationError("Kết quả P2V không hợp lệ: cần đúng kiểu PointToVolumeResult")
    init_fields = frozenset(f.name for f in dc_fields(reg_p2v.PointToVolumeResult) if f.init)
    all_fields = frozenset(f.name for f in dc_fields(reg_p2v.PointToVolumeResult))
    try:
        raw_dict = object.__getattribute__(result, "__dict__")
    except AttributeError:
        raise reg.RegistrationError("Kết quả P2V không hợp lệ: thiếu __dict__") from None
    if type(raw_dict) is not dict or not all(type(k) is str for k in raw_dict.keys()):
        raise reg.RegistrationError("Kết quả P2V không hợp lệ: __dict__ bị giả mạo")
    raw_keys = frozenset(raw_dict.keys())
    if not (init_fields <= raw_keys <= all_fields):
        raise reg.RegistrationError("Kết quả P2V không hợp lệ: tập thuộc tính bị thay đổi")
    try:
        validate_strict_dataclass_dict(
            result,
            raw_keys,
            label="p2v_result",
            expected_type=reg_p2v.PointToVolumeResult,
        )
    except PhiF06GuardError as exc:
        raise reg.RegistrationError(f"Kết quả P2V không hợp lệ: {exc}") from None

    if type(result.status) is not str or result.status != "ESTIMATED":
        raise reg.RegistrationError("Trạng thái P2V bắt buộc là 'ESTIMATED'")
    if type(result.frame) is not str or result.frame != "CBCT_LPS":
        raise reg.RegistrationError("Hệ tọa độ P2V bắt buộc là 'CBCT_LPS'")
    if result.requires_doctor_confirmation is not True:
        raise reg.RegistrationError("P2V bắt buộc giữ requires_doctor_confirmation=True")
    _checked_diag_pose(result.T_lps_from_ios, "T_lps_from_ios")
    _checked_p2v_info_matrix(result.information_matrix)
    _checked_p2v_center(result.center_lps_mm)

    obs_ratio = _checked_observability_ratio(result.observability_ratio)
    threshold = float(reg_p2v._OBS_MIN_SV_RATIO)
    margin = None if obs_ratio is None else float(obs_ratio - threshold)
    headroom_ratio = None if obs_ratio is None else float(obs_ratio / threshold)
    metal_frac = _checked_diag_real(result.metal_artifact_fraction, "metal_artifact_fraction", lo=0.0, hi=1.0)
    weight_mode = result.robust_weight_mode
    if type(weight_mode) is not str or weight_mode not in reg_p2v._VALID_ROBUST_WEIGHT_MODES:
        raise reg.RegistrationError("robust_weight_mode không hợp lệ")
    rms_mm = _checked_diag_real(result.rms_mm, "rms_mm", lo=0.0)
    inlier_fraction = _checked_diag_real(result.inlier_fraction, "inlier_fraction", lo=0.0, hi=1.0)
    spread_ratio = _checked_diag_real(result.spread_ratio, "spread_ratio", lo=0.0)
    raw_iter = result.iterations
    if isinstance(raw_iter, (bool, np.bool_)) or not isinstance(raw_iter, (int, np.integer)):
        raise reg.RegistrationError("iterations: cần số nguyên không âm")
    iterations = int(raw_iter)
    if iterations < 0:
        raise reg.RegistrationError("iterations: không được âm")
    tre = _checked_diag_real(result.heldout_tre_mm, "heldout_tre_mm", lo=0.0, allow_none=True)
    normal_agree = _checked_diag_real(
        result.normal_agreement_fraction, "normal_agreement_fraction", lo=0.0, hi=1.0, allow_none=True
    )
    payload: dict[str, Any] = {
        "status": "ESTIMATED",
        "frame": "CBCT_LPS",
        "requires_doctor_confirmation": True,
        "observability_ratio": obs_ratio,
        "observability_threshold": threshold,
        "observability_margin": margin,
        "observability_headroom_ratio": headroom_ratio,
        "metal_artifact_fraction": metal_frac,
        "robust_weight_mode": weight_mode,
        "rms_mm": rms_mm,
        "inlier_fraction": inlier_fraction,
        "spread_ratio": spread_ratio,
        "iterations": iterations,
        "normal_agreement_fraction": normal_agree,
        "heldout_tre_mm": tre,
    }
    try:
        validate_clean_nested_payload(payload)
        json.dumps(payload, allow_nan=False)
    except (PhiF06GuardError, TypeError, ValueError):
        raise reg.RegistrationError("Chẩn đoán P2V vi phạm an toàn PHI/F06/JSON") from None
    return payload


@dataclass(frozen=True)
class RegistrationQC:
    registration: reg.RegistrationResult
    fit_rms_mm: Optional[float]
    surface: reg_metrics.SurfaceDistanceStats
    stability: Optional[reg_stability.StabilityReport]
    failed_checks: tuple[str, ...]
    mode: str
    user_edited: bool
    preset_source: str
    requires_doctor_confirmation: bool = True
    estimated: bool = False
    observability_ratio: Optional[float] = None

    @property
    def heldout_tre_mm(self) -> Optional[float]:
        return self.registration.heldout_tre_mm

    @property
    def rms_mm(self) -> Optional[float]:
        """ivn.reg defines held-out TRE as RMS of 3-D target errors in mm."""
        return self.heldout_tre_mm

    @property
    def status(self) -> str:
        if self.estimated:
            return reg_auto.STATUS_ESTIMATED
        return "QC_FAILED" if self.failed_checks else "AWAITING_DOCTOR_CONFIRMATION"


@dataclass(frozen=True)
class AutoSurface:
    """Segmented target points for a preview without fitting landmarks."""

    points: np.ndarray


def _auto_pose_qc(
    ios_mesh: Mesh, target: AutoSurface, pose: np.ndarray, preset: RegistrationPreset,
    eval_ios: Optional[np.ndarray], eval_cbct: Optional[np.ndarray], tooth_count: Optional[int],
    *, observability_ratio: Optional[float] = None,
) -> RegistrationQC:
    pose = _checked_pose(pose)
    obs_ratio = _checked_observability_ratio(observability_ratio)
    vertices, _ = reg._validate_mesh(*ios_mesh, "ios")
    surface = reg_metrics.surface_distance_stats(vertices, pose, target.points,
                                                 match_radius_mm=preset.surface_match_radius_mm)
    tre = None
    if eval_ios is not None or eval_cbct is not None:
        source, dest = _pairs(eval_ios, eval_cbct, minimum=1, name="Landmark kiểm định")
        tre = reg._rms_distance(frames.apply(pose, source), dest)
    det = float(np.linalg.det(pose[:3, :3]))
    # No scale, fit landmarks or ICP stability can be inferred from the preview.
    gate = reg.evaluate_registration_gates(
        config=preset.registration, det_rotation=det, estimated_scale=None, landmark_pairs=0,
        landmark_spread_ratio=None, icp_fitness=None, surface_rms_mm=surface.rms_mm,
        landmark_drift_mm=None, heldout_tre_mm=tre, require_heldout_tre=True,
        reference_tooth_count=tooth_count,
    )
    result = reg.RegistrationResult(
        transform_ios_to_cbct=pose, heldout_tre_mm=tre, surface_rms_mm=surface.rms_mm,
        icp_fitness=None, landmark_drift_mm=None, estimated_scale=None, det_rotation=det, gate=gate,
    )
    return RegistrationQC(result, None, surface, None, gate.failed_gates, "auto", True,
                          preset.preset_source, estimated=True, observability_ratio=obs_ratio)


def evaluate_registration(
    ios_mesh: Mesh,
    cbct_mesh: Mesh | RegistrationSurface | AutoSurface,
    fit_ios: np.ndarray,
    fit_cbct: np.ndarray,
    *,
    preset: RegistrationPreset,
    mode: Optional[str] = None,
    eval_ios: Optional[np.ndarray] = None,
    eval_cbct: Optional[np.ndarray] = None,
    reference_tooth_count: Optional[int] = None,
    crown_vertex_mask: Optional[np.ndarray] = None,
    fixed_pose: Optional[np.ndarray] = None,
    user_edited: bool = False,
    landmark_volume: Optional[Volume] = None,
    observability_ratio: Optional[float] = None,
) -> RegistrationQC:
    """Run the selected registration or recompute all QC at the exact manual pose."""
    obs_ratio = _checked_observability_ratio(observability_ratio)
    mode = preset.default_mode if mode is None else mode
    if type(mode) is not str or mode not in MODES:
        raise reg.RegistrationError("Chế độ đăng ký không hợp lệ")
    if isinstance(cbct_mesh, AutoSurface):
        if fixed_pose is None or len(fit_ios) or len(fit_cbct):
            raise reg.RegistrationError("Xem trước tự động cần tư thế cố định và không có mốc khớp")
        return _auto_pose_qc(
            ios_mesh, cbct_mesh, fixed_pose, preset, eval_ios, eval_cbct, reference_tooth_count,
            observability_ratio=obs_ratio,
        )
    fit_ios, fit_cbct = fit_landmark_pairs(fit_ios, fit_cbct, preset.registration)
    eval_ios, eval_cbct = heldout_pairs(fit_ios, fit_cbct, eval_ios, eval_cbct)
    if ios_mesh is None or cbct_mesh is None:
        raise reg.RegistrationError("Thiếu lưới IOS hoặc bề mặt CBCT")
    ios, used = _exclude_vertices(reg._validate_mesh(*ios_mesh, "ios"), eval_ios)
    if mode == "crown" and used is not None:
        if np.shape(crown_vertex_mask) != used.shape:
            raise reg.RegistrationError("Mặt nạ thân răng không khớp lưới IOS")
        crown_vertex_mask = np.asarray(crown_vertex_mask)[used]
    if isinstance(cbct_mesh, RegistrationSurface):
        if landmark_volume is not None and landmark_volume is not cbct_mesh.volume:
            raise reg.RegistrationError("Volume không khớp bề mặt CBCT")
        landmark_volume = cbct_mesh.volume
    target, _ = _exclude_vertices(reg._validate_mesh(*cbct_mesh, "cbct"), eval_cbct)
    kwargs = dict(
        fit_landmarks_ios=fit_ios, fit_landmarks_cbct=fit_cbct,
        eval_landmarks_ios=eval_ios, eval_landmarks_cbct=eval_cbct,
        config=preset.registration, reference_tooth_count=reference_tooth_count,
        landmark_volume=landmark_volume, **_enamel_options(landmark_volume),
    )
    if fixed_pose is not None:
        kwargs["fixed_transform_ios_to_cbct"] = _checked_pose(fixed_pose)
    elif mode == "triplet":
        kwargs["initial_transform_ios_to_cbct"] = _triplet_seed(ios, target, preset)

    qc_mesh = ios
    actual_mode = mode
    if mode == "crown":
        crown = reg_crown.register_ios_to_cbct_crowns(
            *ios, target, crown_vertex_mask=crown_vertex_mask, **preset.crown, **kwargs,
        )
        result = crown.result
        actual_mode = crown.provenance["registration_mode"]
        if crown.used_crown_mask:
            qc_mesh = reg_crown.crown_submesh(*ios, crown_vertex_mask)
    else:
        result = reg.register_ios_to_cbct(*ios, target, **kwargs)

    pose = _checked_pose(result.transform_ios_to_cbct)
    if "landmark_pairs" in result.gate.failed_gates:
        raise reg.RegistrationError("Không đủ mốc hợp lệ để khớp. " + _rejections(result.enamel_support)
                                    + " " + ", ".join(result.gate.failed_gates))
    metrics = result.gate.metrics
    fit_rms = metrics.get("landmark_rms_after_mm", metrics.get("landmark_rms_at_pose_mm"))
    if fit_rms is None:
        raise reg.RegistrationError("Thiếu RMS mốc khớp. " + ", ".join(result.gate.failed_gates))
    surface = reg_metrics.surface_distance_stats(qc_mesh[0], pose, target[0],
                                                 match_radius_mm=preset.surface_match_radius_mm)
    stability = reg_stability.check_registration_stability(*qc_mesh, *target, pose, config=preset.stability)
    failed = [gate for gate in result.gate.failed_gates if gate != reg.FIXED_POSE_REQUIRES_STABILITY]
    if result.heldout_tre_mm is None and "heldout_tre_mm" not in failed:
        failed.append("heldout_tre_mm")
    if reference_tooth_count is None:
        failed.append("reference_tooth_count")
    if surface.rms_mm is None:
        failed.append("surface_distance_unavailable")
    failed.extend(stability.reasons)
    if stability.n_converged != stability.n_starts:
        failed.append("stability_not_converged")
    if failed and _rejections(result.enamel_support):
        failed.append(_rejections(result.enamel_support))
    return RegistrationQC(result, fit_rms, surface, stability, tuple(failed), actual_mode,
                          user_edited or fixed_pose is not None, preset.preset_source,
                          observability_ratio=obs_ratio)


def volume_from_bundle(bundle: Any) -> RegistrationVolume:
    data = getattr(bundle, "volume_data", None)
    affine = np.asarray(getattr(bundle, "volume_affine_lps", None), dtype=np.float64)
    if data is None or affine.shape != (4, 4):
        raise reg.RegistrationError("Thiếu volume CBCT hoặc affine IJK→LPS")
    meta = getattr(bundle, "meta", None)
    if isinstance(meta, Mapping) and "frame" in meta and meta["frame"] is not None:
        frame_val = meta["frame"]
        if type(frame_val) is not str or frame_val != "CBCT_LPS":
            raise reg.RegistrationError("Hệ tọa độ CBCT phải là chuỗi thuần 'CBCT_LPS'")
    vol = RegistrationVolume(
        data,
        affine,
        tuple(np.linalg.norm(affine[:3, :3], axis=0)),
        "",
        provenance={"frame": "CBCT_LPS"},
    )
    reg._validate_volume(vol)
    masks = getattr(bundle, "masks", None) or {}

    def teeth(key: str) -> Optional[LabelMap]:
        layer = masks.get(key)
        if layer is None or isinstance(layer, LabelMap):
            return layer
        if isinstance(layer, np.ndarray):
            return LabelMap(layer, affine)
        return LabelMap(layer.data, layer.affine_ijk_to_lps)

    if getattr(bundle, "pathway", None) in ("mandible", "maxilla"):
        lower = bundle.pathway == "mandible"
        vol.target_teeth = teeth("lower_teeth" if lower else "upper_teeth")
        vol.opposing_teeth = teeth("upper_teeth" if lower else "lower_teeth")
    return vol


def cbct_surface_from_volume(
    volume: Volume, ios: Mesh, fit_ios: np.ndarray, fit_cbct: np.ndarray,
) -> RegistrationSurface:
    """Lưới men răng trong ROI: ngưỡng theo landmark của ivn.reg, isosurface VTK."""
    import vtk
    from vtk.util import numpy_support

    ios_v, _ = reg._validate_mesh(*ios, "ios")
    affine, spacing = reg._validate_volume(volume)
    support = reg.landmark_enamel_support(volume, fit_cbct, **_enamel_options(volume))
    keep = np.array([s.supported is True for s in support])
    if keep.sum() < 3:
        raise reg.RegistrationError("Thiếu mốc có men. " + _rejections(support))
    fit_ios, fit_cbct = fit_ios[keep], fit_cbct[keep]
    seed = _checked_pose(reg._kabsch_se3(fit_ios, fit_cbct))
    anchors = np.vstack((fit_cbct, frames.apply(seed, ios_v)))
    roi, roi_affine = reg._crop_volume_roi(volume, affine, anchors, margin_mm=reg._VOLUME_ROI_MARGIN_MM)
    estimate = reg._estimate_iso_and_metal_mask(roi, roi_affine, spacing, fit_cbct, None)
    if estimate is None:
        raise reg.RegistrationError("Không tách được bề mặt men răng quanh các landmark CBCT")
    iso, enamel, _, metal, valid = estimate
    smooth = gaussian_filter(np.where(metal, enamel, roi),
                             sigma=reg._VOLUME_SMOOTH_SIGMA_MM / np.asarray(spacing)[::-1])
    image = vtk.vtkImageData()
    image.SetDimensions(*reversed(roi.shape))
    image.GetPointData().SetScalars(numpy_support.numpy_to_vtk(smooth.ravel(), deep=True))
    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputData(image)
    contour.ComputeNormalsOff()
    contour.SetValue(0, iso)
    contour.Update()
    poly = contour.GetOutput()
    if not poly.GetNumberOfPolys():
        raise reg.RegistrationError("Không tìm thấy bề mặt CBCT trong ROI")
    ijk = numpy_support.vtk_to_numpy(poly.GetPoints().GetData())
    faces = numpy_support.vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    # Loại tam giác cắt qua halo kim loại để phép đo bề mặt không lấy lõi kim loại làm đích.
    usable = map_coordinates(valid, ijk.T[::-1], order=0, mode="constant", cval=0)
    faces = faces[usable[faces].all(axis=1)]
    used, indices = np.unique(faces, return_inverse=True)
    points = ijk[used] @ roi_affine[:3, :3].T + roi_affine[:3, 3]
    return RegistrationSurface(reg._validate_mesh(points, indices.reshape(-1, 3), "cbct"), volume, iso)


def crown_mask_from_cbct(
    tooth_mask: np.ndarray, volume: Volume, ios_vertices: np.ndarray, seed_pose: np.ndarray, radius_mm: float,
) -> np.ndarray:
    """Chiếu nhãn răng CBCT lên đỉnh IOS ở tư thế khởi tạo để chọn thân răng."""
    mask = np.asarray(tooth_mask)
    if mask.dtype != bool or mask.shape != volume.data.shape:
        raise reg.RegistrationError("Mặt nạ răng phải là mảng bool chung lưới với CBCT")
    posed = frames.apply(_checked_pose(seed_pose), ios_vertices)
    volume_roi, crop_aff = reg._crop_volume_roi(volume, volume.affine, posed, margin_mm=radius_mm)
    offset = np.rint(volume.lps_to_index(crop_aff[:3, 3])[0]).astype(int)
    # Cắt mặt nạ cùng ROI, không tạo mảng dilation trên toàn volume.
    i, j, k = offset
    nk, nj, ni = volume_roi.shape
    roi = mask[k:k + nk, j:j + nj, i:i + ni]
    if not roi.any():
        raise reg.RegistrationError("Mặt nạ răng rỗng trong ROI của IOS")
    halo = reg._build_ellipsoid_struct(volume.spacing, radius_mm)
    expanded = binary_dilation(roi, structure=halo)
    ijk = volume.lps_to_index(posed) - offset
    return map_coordinates(expanded, ijk.T[::-1], order=0, mode="constant", cval=0)


def _tooth_iso(volume: RegistrationVolume) -> float:
    """V2-23 half contrast between the target jaw and its two-voxel shell."""
    teeth = volume.target_teeth
    if teeth is None or teeth.data.shape != volume.data.shape:
        raise reg.RegistrationError("Cần mặt nạ răng cùng lưới CBCT")
    try:
        assert_affine_matches(teeth.affine, volume.affine, "teeth")
    except GeometryError as exc:
        raise reg.RegistrationError(str(exc)) from exc
    box = find_objects(teeth.data, max_label=1)[0]
    if box is None:
        raise reg.RegistrationError("Mặt nạ răng rỗng")
    roi = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in box)
    mask = teeth.data[roi]
    shell = binary_dilation(mask, iterations=2) & ~mask
    if not shell.any():
        raise reg.RegistrationError("Thiếu vùng nền quanh răng")
    low = float(np.median(volume.data[roi][shell]))
    high = float(np.median(volume.data[roi][mask]))
    if not high > low or not np.isfinite([low, high]).all():
        raise reg.RegistrationError("Không đủ tương phản răng trên CBCT")
    return (high + low) / 2


def refine_p2v(
    vertices: np.ndarray, volume: RegistrationVolume, seed: np.ndarray, base_pose: np.ndarray,
    preset: RegistrationPreset, *, landmark_iso: Optional[float] = None,
    eval_ios: Optional[np.ndarray] = None, eval_cbct: Optional[np.ndarray] = None,
    robust_metal_clip_percentile: Optional[float] = None, robust_weight_mode: str = "huber",
) -> reg_p2v.PointToVolumeResult:
    """Select crowns at the original pose and solve from the current, unrounded preview."""
    seed, base_pose = _checked_pose(seed), _checked_pose(base_pose)
    if volume.target_teeth is not None:
        iso = _tooth_iso(volume)
        crown = crown_mask_from_cbct(volume.target_teeth.data, volume, vertices, base_pose,
                                     preset.crown_mask_match_radius_mm)
        vertices = vertices[crown]
    elif landmark_iso is not None:
        iso = landmark_iso  # Same enamel estimate as the landmark surface, even without segmentation.
    else:
        raise reg.RegistrationError("Cần mặt nạ răng hoặc bề mặt men từ mốc khớp để chạy P2V")
    if eval_ios is not None or eval_cbct is not None:
        eval_ios, eval_cbct = _pairs(eval_ios, eval_cbct, minimum=1, name="Landmark kiểm định")
        # A manually picked validation vertex must never also drive the solver.
        vertices = vertices[_unpicked(vertices, eval_ios)]
    # Preserve the previous xyz ordering before seeded sampling.
    points = vertices[np.lexsort(vertices.T[::-1])]
    points = points[reg_p2v.distinct_point_mask(points)]
    if len(points) < reg_p2v.MIN_IOS_POINTS:
        raise reg.RegistrationError("Không đủ điểm IOS để tinh chỉnh 6 bậc tự do")
    config = reg_auto.AutoRegConfig(**preset.auto["config"])
    reg_auto._validate_cfg(config)
    rng = np.random.default_rng(config.seed)
    sample = points[rng.permutation(len(points))[:config.final_ios_points]]
    result = reg_p2v.register_points_to_volume(
        sample, volume.data, volume.affine, seed, iso_value=iso,
        heldout_ios_mm=eval_ios, heldout_lps_mm=eval_cbct,
        min_spread_ratio=preset.registration.min_landmark_spread_ratio,
        min_inlier_fraction=preset.registration.min_icp_fitness,
        robust_metal_clip_percentile=robust_metal_clip_percentile,
        robust_weight_mode=robust_weight_mode,
    )
    if isinstance(result, reg_p2v.PointToVolumeResult):
        _checked_observability_ratio(result.observability_ratio)
    elif result is not None and (
        "observability_ratio" in getattr(result, "__dict__", ())
        or hasattr(type(result), "observability_ratio")
    ):
        _checked_observability_ratio(result.observability_ratio)
    return result


def register_reg_step(session: Any) -> None:
    """Bật adapter Bước 4 trên ShellSession, giữ nguyên ReviewGraph."""
    session.registration_enabled = True


# --- A11-16: đề xuất đăng ký IOS -> CBCT tự động (không landmark) -------------------------------------

_LOGGER = logging.getLogger(__name__)
_TEETH_TARGET_CACHE_MAX = 4
_TEETH_TARGET_CACHE_LOCK = threading.Lock()
_TEETH_TARGET_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray, dict]]" = OrderedDict()


def clear_teeth_target_cache() -> None:
    """Release cached CBCT teeth surface clouds (call on bundle switch or scene close)."""
    with _TEETH_TARGET_CACHE_LOCK:
        _TEETH_TARGET_CACHE.clear()


def _mask_cache_digest(
    arr: np.ndarray,
    seg_sha: Any,
    *,
    source_writeable: Optional[bool] = None,
    source_is_view: Optional[bool] = None,
) -> tuple[str, Any]:
    """Return a cheap mutation-safe fingerprint for a boolean segmentation array.

    The ``("meta_ro", seg_sha)`` fast-path is permitted ONLY for an owning
    (non-view) read-only buffer; a read-only view over a potentially writable
    base array must still be content-hashed so base mutations invalidate the cache.
    """
    is_immutable = (not arr.flags.writeable) if source_writeable is None else (not source_writeable)
    is_owning = (arr.base is None) if source_is_view is None else (not source_is_view)
    if isinstance(seg_sha, str) and seg_sha and is_immutable and is_owning:
        return ("meta_ro", seg_sha)
    if arr.flags.c_contiguous:
        digest = hashlib.blake2b(memoryview(arr), digest_size=16).digest()
    else:
        digest = hashlib.blake2b(np.ascontiguousarray(arr).tobytes(), digest_size=16).digest()
    return ("blake2b", digest)


def _preset_surface_cache_key(preset: RegistrationPreset, exposed_crowns_only: bool) -> tuple[Any, ...]:
    surf = json.dumps(preset.auto["surface"], sort_keys=True, separators=(",", ":"))
    return (surf, float(preset.surface_match_radius_mm) if exposed_crowns_only else None)


def _readonly_teeth_result(pts: np.ndarray, nrm: np.ndarray, info: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    pts_ro = np.array(pts, dtype=np.float64, copy=True)
    nrm_ro = np.array(nrm, dtype=np.float64, copy=True)
    pts_ro.setflags(write=False)
    nrm_ro.setflags(write=False)
    return pts_ro, nrm_ro, dict(info)


def teeth_target_from_bundle(
    bundle: Any,
    preset: RegistrationPreset,
    exposed_crowns_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Điểm + pháp tuyến bề mặt răng của đúng hàm từ phân đoạn AI (``seg.npz``, nhãn ``draft_ai``).

    Mặc định ``exposed_crowns_only=False`` giữ nguyên toàn bộ răng + chân răng cho ``occlusal_axis`` và dựng máng.
    Khi ``exposed_crowns_only=True`` (dùng cho ``propose_auto_registration``), loại phần bề mặt chân răng chìm trong
    xương ổ cùng hàm (``mandible`` / ``maxilla_skull``) một cách bất biến ``SE(3)`` và bảo toàn chu vi toàn cung.
    Kết quả trả về là mảng chỉ-đọc (read-only) được đệm an toàn theo ``(id(bundle), id(mask), shape, preset_key)``
    kèm dấu kiểm nội dung chống ghi đè tại chỗ; gọi :func:`clear_teeth_target_cache` khi đổi ca hoặc đóng scene.
    """
    if not preset.auto:
        raise reg.RegistrationError("Preset thiếu mục auto (đề xuất tự động)")
    if not isinstance(exposed_crowns_only, bool):
        raise reg.RegistrationError("exposed_crowns_only: cần bool")
    pathway = getattr(bundle, "pathway", None)
    if type(pathway) is not str or pathway not in ("mandible", "maxilla"):
        raise reg.RegistrationError("pathway không hợp lệ hoặc mơ hồ cho bề mặt răng (cần 'mandible' hoặc 'maxilla')")
    jaw = "lower" if pathway == "mandible" else "upper"
    masks = getattr(bundle, "masks", None)
    mask = masks.get(f"{jaw}_teeth") if masks else None
    if mask is None:
        raise reg.RegistrationError("Chưa có phân đoạn răng của hàm này (chạy DentalSegmentator ở Bước 3)")
    raw_arr = np.asarray(getattr(mask, "data", mask))
    source_writeable = bool(raw_arr.flags.writeable)
    source_is_view = raw_arr.base is not None
    arr = raw_arr.astype(bool, copy=False)
    affine = np.asarray(getattr(bundle, "volume_affine_lps", None), dtype=np.float64)
    mask_aff = getattr(mask, "affine", getattr(mask, "affine_ijk_to_lps", None))
    if mask_aff is not None:
        try:
            assert_affine_matches(np.asarray(mask_aff, dtype=np.float64), affine, f"{jaw}_teeth")
        except GeometryError as exc:
            raise reg.RegistrationError(str(exc)) from exc

    seg_meta = getattr(bundle, "seg_meta", None)
    seg_sha = seg_meta.get("mask_sha256") if isinstance(seg_meta, Mapping) else None
    preset_key = _preset_surface_cache_key(preset, exposed_crowns_only)
    aff_bytes = np.ascontiguousarray(affine, dtype=np.float64).tobytes()

    bone_key = "mandible" if jaw == "lower" else "maxilla_skull"
    bone_layer = masks.get(bone_key) if (exposed_crowns_only and masks) else None
    bone_arr: Optional[np.ndarray] = None
    bone_clearance_mm: Optional[float] = None
    bone_cache_token: Any = None
    if exposed_crowns_only and bone_layer is not None:
        bone_aff = getattr(bone_layer, "affine", getattr(bone_layer, "affine_ijk_to_lps", None))
        if bone_aff is not None:
            try:
                assert_affine_matches(np.asarray(bone_aff, dtype=np.float64), affine, bone_key)
            except GeometryError as exc:
                raise reg.RegistrationError(str(exc)) from exc
        raw_bone = np.asarray(getattr(bone_layer, "data", bone_layer))
        if raw_bone.shape != arr.shape:
            raise reg.RegistrationError(
                f"Mask xương {bone_key!r} có kích thước {raw_bone.shape} không khớp mask răng {arr.shape}"
            )
        aff_checked = reg_auto._aff(affine)
        max_sp = float(np.linalg.norm(aff_checked[:3, :3], axis=0).max())
        bone_writeable = bool(raw_bone.flags.writeable)
        bone_is_view = raw_bone.base is not None
        bone_arr = raw_bone.astype(bool, copy=False)
        bone_clearance_mm = max(float(preset.surface_match_radius_mm), 2.0 * max_sp)
        bone_cache_token = (
            id(bone_layer),
            bone_arr.shape,
            _mask_cache_digest(
                bone_arr,
                seg_sha,
                source_writeable=bone_writeable,
                source_is_view=bone_is_view,
            ),
        )

    cache_key = (
        id(bundle),
        id(mask),
        arr.shape,
        pathway,
        exposed_crowns_only,
        preset_key,
        aff_bytes,
        _mask_cache_digest(
            arr,
            seg_sha,
            source_writeable=source_writeable,
            source_is_view=source_is_view,
        ),
        bone_cache_token,
    )
    with _TEETH_TARGET_CACHE_LOCK:
        hit = _TEETH_TARGET_CACHE.get(cache_key)
        if hit is not None:
            _TEETH_TARGET_CACHE.move_to_end(cache_key)
            return hit[0], hit[1], dict(hit[2])

    if not exposed_crowns_only:
        raw_pts, raw_nrm, raw_info = reg_auto.teeth_surface_from_mask(arr, affine, **preset.auto["surface"])
    else:
        raw_pts, raw_nrm, raw_info = reg_auto.teeth_surface_from_mask(
            arr, affine, bone_mask=bone_arr, bone_clearance_mm=bone_clearance_mm, **preset.auto["surface"]
        )
    cached_val = _readonly_teeth_result(raw_pts, raw_nrm, raw_info)
    with _TEETH_TARGET_CACHE_LOCK:
        _TEETH_TARGET_CACHE[cache_key] = cached_val
        _TEETH_TARGET_CACHE.move_to_end(cache_key)
        while len(_TEETH_TARGET_CACHE) > _TEETH_TARGET_CACHE_MAX:
            _TEETH_TARGET_CACHE.popitem(last=False)
    return cached_val[0], cached_val[1], dict(cached_val[2])


def propose_auto_registration(
    bundle: Any, mesh_index: int, preset: RegistrationPreset,
    *, eval_ios: Optional[np.ndarray] = None, eval_cbct: Optional[np.ndarray] = None,
) -> reg_auto.AutoRegProposal:
    """Chạy đề xuất tự động cho lưới IOS ``bundle.meshes[mesh_index]``; trả ESTIMATED/draft_ai hoặc UNKNOWN."""
    import time

    meshes = getattr(bundle, "meshes", None)
    if meshes is None or isinstance(mesh_index, (bool, np.bool_)) or not isinstance(mesh_index, (int, np.integer)):
        raise reg.RegistrationError("Chỉ số lưới IOS không hợp lệ")
    idx = int(mesh_index)
    if idx < 0 or idx >= len(meshes):
        raise reg.RegistrationError("Chỉ số lưới IOS nằm ngoài danh sách lưới của ca")
    t0 = time.perf_counter()
    pts, nrm, info = teeth_target_from_bundle(bundle, preset, True)
    t_surface = time.perf_counter() - t0
    # Warm the full-teeth (exposed_crowns_only=False) read-only cache on this background thread
    # so Step 7 / interactive pose drags never pay a cold extraction on the Qt main thread.
    try:
        teeth_target_from_bundle(bundle, preset, False)
    except Exception as exc:  # noqa: BLE001 - optional cache warm must never break auto-registration
        _LOGGER.debug("reg_step: full-teeth cache warm skipped (%s)", type(exc).__name__)
    mesh = meshes[idx]
    ios = np.asarray(mesh.vertices_lps, dtype=np.float64), np.asarray(mesh.faces)
    if eval_ios is not None or eval_cbct is not None:
        source, target = _pairs(eval_ios, eval_cbct, minimum=1, name="Landmark kiểm định")
        ios, _ = _exclude_vertices(reg._validate_mesh(*ios, "ios"), source)
        keep = _unpicked(pts, target)
        pts, nrm = pts[keep], nrm[keep]
    cfg = reg_auto.AutoRegConfig(**preset.auto["config"])
    triplet = {**preset.triplet, **preset.auto["triplet_overrides"]}
    prop = reg_auto.propose_ios_to_cbct(
        *ios, pts, nrm,
        config=cfg, gates=preset.registration, stability=preset.stability, triplet_params=triplet,
    )
    prop.seconds["teeth_surface"] = t_surface
    prop.seconds["total"] = prop.seconds.get("total", 0.0) + t_surface
    prop.metrics["target_surface"] = info
    return prop


def auto_mesh_index(bundle: Any) -> int:
    """Chỉ số lưới IOS ứng với hàm của ca; -1 nếu không xác định duy nhất (không đoán).

    Hàm dưới: tên chứa 'mandib'/'lower' hoặc kết thúc '_l'; hàm trên: 'maxill'/'upper' hoặc kết thúc '_u'.
    """
    lower = bundle.pathway == "mandible"
    words = ("mandib", "lower") if lower else ("maxill", "upper")
    suffix = "_l" if lower else "_u"
    hits = [i for i, m in enumerate(bundle.meshes)
            if any(w in m.name.lower() for w in words) or m.name.lower().endswith(suffix)]
    return hits[0] if len(hits) == 1 else -1


# --- V2-83: đề xuất đăng ký Dual-Scan bằng hạt cản quang (hàm mất răng toàn bộ) ------------------------

def dual_scan_diagnostics(proposal: reg_auto.DualScanMarkerProposal) -> dict[str, Any]:
    """Chẩn đoán Dual-Scan thuần số hữu hạn (0 PHI, 0 NaN/Inf, an toàn JSON allow_nan=False)."""
    expected_fields = frozenset(f.name for f in dc_fields(reg_auto.DualScanMarkerProposal))
    try:
        validate_strict_dataclass_dict(
            proposal,
            expected_fields,
            label="dual_scan_proposal",
            expected_type=reg_auto.DualScanMarkerProposal,
        )
    except PhiF06GuardError as exc:
        raise reg.RegistrationError(f"proposal không hợp lệ: {exc}") from None

    if type(proposal.status) is not str or proposal.status not in (reg_auto.STATUS_ESTIMATED, reg_auto.STATUS_UNKNOWN):
        raise reg.RegistrationError("Trạng thái Dual-Scan không hợp lệ")
    if (
        type(proposal.review_status) is not str
        or proposal.review_status != reg_auto.REVIEW_STATUS
        or proposal.requires_doctor_confirmation is not True
    ):
        raise reg.RegistrationError("Đề xuất Dual-Scan phải giữ nhãn draft_ai và requires_doctor_confirmation=True")
    if type(proposal.frame) is not str or proposal.frame != "CBCT_LPS":
        raise reg.RegistrationError("Hệ tọa độ Dual-Scan phải là CBCT_LPS")

    try:
        clean_method = validate_clean_identifier(proposal.method, field_name="method", ascii_only=True)
    except PhiF06GuardError as exc:
        raise reg.RegistrationError(f"method không hợp lệ: {exc}") from None

    if type(proposal.reasons) is not tuple:
        raise reg.RegistrationError("reasons phải là tuple chuỗi mã lý do")
    clean_reasons: list[str] = []
    for idx_r, raw_reason in enumerate(proposal.reasons):
        try:
            clean_reasons.append(
                validate_clean_identifier(raw_reason, field_name=f"reasons[{idx_r}]", ascii_only=True)
            )
        except PhiF06GuardError as exc:
            raise reg.RegistrationError(f"reasons không hợp lệ: {exc}") from None

    rms_val = _checked_diag_real(proposal.rms_mm, "rms_mm", lo=0.0, allow_none=True)
    max_val = _checked_diag_real(proposal.max_error_mm, "max_error_mm", lo=0.0, allow_none=True)
    if rms_val is not None and max_val is not None and rms_val > max_val + 1e-9:
        raise reg.RegistrationError("rms_mm không thể lớn hơn max_error_mm")

    def _checked_index_tuple(raw_seq: Any, label: str) -> list[int]:
        if type(raw_seq) is not tuple:
            raise reg.RegistrationError(f"{label} phải là tuple chỉ số nguyên không âm")
        out_idx: list[int] = []
        seen_idx: set[int] = set()
        for item in raw_seq:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise reg.RegistrationError(f"{label} chứa kiểu không phải số nguyên")
            iv = int(item)
            if iv < 0 or iv in seen_idx:
                raise reg.RegistrationError(f"{label} chứa chỉ số âm hoặc trùng lặp")
            seen_idx.add(iv)
            out_idx.append(iv)
        return out_idx

    cbct_idx = _checked_index_tuple(proposal.matched_cbct_indices, "matched_cbct_indices")
    denture_idx = _checked_index_tuple(proposal.matched_denture_indices, "matched_denture_indices")
    if len(cbct_idx) != len(denture_idx):
        raise reg.RegistrationError("matched_cbct_indices và matched_denture_indices phải cùng độ dài")

    if proposal.status == reg_auto.STATUS_ESTIMATED:
        if proposal.transform_denture_to_cbct is None:
            raise reg.RegistrationError("ESTIMATED bắt buộc có transform_denture_to_cbct hợp lệ")
        _checked_diag_pose(proposal.transform_denture_to_cbct, "transform_denture_to_cbct")
        if len(cbct_idx) < 3 or rms_val is None or max_val is None:
            raise reg.RegistrationError("ESTIMATED bắt buộc có >= 3 cặp hạt và rms_mm/max_error_mm hữu hạn")
    elif proposal.transform_denture_to_cbct is not None:
        raise reg.RegistrationError("UNKNOWN không được mang transform_denture_to_cbct hoạt động")

    if proposal.best_candidate is not None:
        _checked_diag_pose(proposal.best_candidate, "best_candidate")

    if type(proposal.seconds) is not dict:
        raise reg.RegistrationError("seconds phải là dict thuần")
    for sec_key, sec_val in proposal.seconds.items():
        try:
            clean_sec_key = validate_clean_identifier(sec_key, field_name="seconds_key", ascii_only=True)
        except PhiF06GuardError as exc:
            raise reg.RegistrationError(f"Khóa thời gian Dual-Scan không hợp lệ: {exc}") from None
        _checked_diag_real(sec_val, f"seconds[{clean_sec_key}]", lo=0.0)

    if type(proposal.metrics) is not dict:
        raise reg.RegistrationError("metrics phải là dict thuần")
    clean_metrics: dict[str, Any] = {}
    for key, val in proposal.metrics.items():
        try:
            clean_key = validate_clean_identifier(key, field_name="metric_key", ascii_only=True)
        except PhiF06GuardError as exc:
            raise reg.RegistrationError(f"Khóa chỉ số Dual-Scan không hợp lệ: {exc}") from None
        if val is None:
            clean_metrics[clean_key] = None
        elif isinstance(val, (bool, np.bool_)):
            clean_metrics[clean_key] = bool(val)
        elif isinstance(val, (int, np.integer)):
            clean_metrics[clean_key] = int(val)
        elif isinstance(val, (float, np.floating)):
            try:
                fval = float(val)
            except OverflowError:
                raise reg.RegistrationError(f"Chỉ số Dual-Scan {clean_key!r} vượt phạm vi float64") from None
            if not math.isfinite(fval):
                raise reg.RegistrationError(f"Chỉ số Dual-Scan {clean_key!r} không hữu hạn")
            clean_metrics[clean_key] = fval
        else:
            raise reg.RegistrationError(f"Chỉ số Dual-Scan {clean_key!r} chứa kiểu không được phép")

    payload: dict[str, Any] = {
        "status": proposal.status,
        "review_status": proposal.review_status,
        "frame": proposal.frame,
        "method": clean_method,
        "requires_doctor_confirmation": True,
        "n_matched": int(len(cbct_idx)),
        "matched_cbct_indices": cbct_idx,
        "matched_denture_indices": denture_idx,
        "rms_mm": rms_val,
        "max_error_mm": max_val,
        "reasons": clean_reasons,
        "metrics": clean_metrics,
    }
    try:
        validate_clean_nested_payload(payload)
        json.dumps(payload, allow_nan=False)
    except (PhiF06GuardError, TypeError, ValueError):
        raise reg.RegistrationError("Chẩn đoán Dual-Scan vi phạm an toàn PHI/F06/JSON") from None
    return payload


def propose_dual_scan_registration(
    cbct_markers_lps: Any,
    denture_markers_lps: Any,
    *,
    preset: Optional[RegistrationPreset] = None,
    session: Any = None,
    max_rms_mm: Optional[float] = None,
    max_marker_error_mm: Optional[float] = None,
    pair_distance_tol_mm: Optional[float] = None,
    min_matched_markers: int = 4,
    max_markers: int = 12,
    min_marker_separation_mm: float = 1.0,
    min_spread_ratio: Optional[float] = None,
    min_planarity_sv_ratio: float = 0.05,
    max_scale_deviation: Optional[float] = None,
    ambiguity_rms_ratio: float = 0.75,
    ambiguity_rms_margin_mm: float = 0.25,
    distinct_angle_deg: float = 5.0,
    distinct_shift_mm: float = 1.0,
) -> reg_auto.DualScanMarkerProposal:
    """API mỏng Bước 4 cho đăng ký Dual-Scan hạt cản quang (hàm mất răng toàn bộ).

    Trả về ``DualScanMarkerProposal`` nhãn ``ESTIMATED / draft_ai`` (hoặc ``UNKNOWN`` fail-closed).
    Tuyệt đối bất biến ``ReviewGraph`` (không bao giờ tự duyệt Bước 4/8/9 hay ghi vào trạng thái đã duyệt).
    """
    if preset is not None:
        if not isinstance(preset, RegistrationPreset) or preset.preset_source != "bsr_observed":
            raise reg.RegistrationError("Preset đăng ký Dual-Scan không hợp lệ")
    # session (nếu truyền vào) chỉ kiểm tra tính tồn tại hợp lệ, TUYỆT ĐỐI không ghi/duyệt ReviewGraph.
    _ = session

    eff_rms = (
        (float(preset.registration.max_heldout_tre_mm) if preset is not None else 0.5)
        if max_rms_mm is None
        else max_rms_mm
    )
    eff_spread = (
        (float(preset.registration.min_landmark_spread_ratio) if preset is not None else 0.10)
        if min_spread_ratio is None
        else min_spread_ratio
    )
    eff_scale = (
        (min(float(preset.registration.max_scale_deviation), 0.025) if preset is not None else 0.025)
        if max_scale_deviation is None
        else max_scale_deviation
    )

    proposal = reg_auto.register_dual_scan_markers(
        cbct_markers_lps,
        denture_markers_lps,
        max_rms_mm=eff_rms,
        max_marker_error_mm=max_marker_error_mm,
        pair_distance_tol_mm=pair_distance_tol_mm,
        min_matched_markers=min_matched_markers,
        max_markers=max_markers,
        min_marker_separation_mm=min_marker_separation_mm,
        min_spread_ratio=eff_spread,
        min_planarity_sv_ratio=min_planarity_sv_ratio,
        max_scale_deviation=eff_scale,
        ambiguity_rms_ratio=ambiguity_rms_ratio,
        ambiguity_rms_margin_mm=ambiguity_rms_margin_mm,
        distinct_angle_deg=distinct_angle_deg,
        distinct_shift_mm=distinct_shift_mm,
    )

    if proposal.status == reg_auto.STATUS_ESTIMATED:
        if proposal.transform_denture_to_cbct is None:
            raise reg.RegistrationError("Đề xuất Dual-Scan ESTIMATED thiếu ma trận biến đổi")
        _checked_pose(proposal.transform_denture_to_cbct)
    elif proposal.transform_denture_to_cbct is not None:
        raise reg.RegistrationError("Đề xuất Dual-Scan UNKNOWN không được xuất ma trận biến đổi")

    # Kiểm chứng chẩn đoán thuần số hữu hạn (0 NaN/Inf, 0 PHI)
    dual_scan_diagnostics(proposal)
    return proposal

"""Nạp ca demo phantom R46/R16 cho module ImplantVN (thuần Python, không chạm slicer/qt).

Chạy ĐÚNG chuỗi pipeline của ``scripts/run_demo.py`` (hàm ``run_case_pipeline``, dùng chung
với ``_run_full_chain_pipeline``), rồi gói kết quả thành :class:`DemoCaseBundle` để
``logic/demo_scene.py`` đẩy vào MRML và ``logic/demo_steps.py`` hiển thị theo từng bước.

Không tính hình học / quyết định / chi phí ở đây: chỉ đọc kết quả của ``ivn.*``.
100% PHANTOM TỔNG HỢP — KHÔNG DÙNG LÂM SÀNG.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from ivn.prosthetic import ProstheticInputs, ProstheticResult

DEMO_DISCLAIMER_VI = "PHANTOM TỔNG HỢP — KHÔNG DÙNG LÂM SÀNG"
DEMO_DISCLAIMER_EN = "Synthetic phantom, not for clinical use"
DEMO_CASE_KEYS: Tuple[str, ...] = ("r46", "r16")

# Kích thước mão minh họa (tham số hiển thị demo, KHÔNG phải số đo lâm sàng).
DEMO_CROWN_BUCCOLINGUAL_MM = 10.0
DEMO_CROWN_MESIODISTAL_MM = 10.0

PATHWAY_BY_CASE: Dict[str, str] = {"r46": "mandible", "r16": "maxilla"}


class DemoCaseError(RuntimeError):
    """Lỗi fail-closed khi dựng ca demo."""


@dataclass(frozen=True)
class SegmentSpec:
    """Quy ước cố định cho một segment (id, tên, màu RGB 0..1, layer của ``logic.layers``)."""

    key: str
    segment_id: str
    name_vi: str
    color_rgb: Tuple[float, float, float]
    layer_id: str


SEGMENT_SPECS: Dict[str, SegmentSpec] = {
    "bone": SegmentSpec("bone", "ivn_bone", "Xương hàm", (0.93, 0.86, 0.66), "bone"),
    "adjacent_roots": SegmentSpec("adjacent_roots", "ivn_teeth", "Răng kề (chân răng)", (1.00, 1.00, 0.95), "teeth"),
    "mandibular_canal": SegmentSpec("mandibular_canal", "ivn_canal", "Ống thần kinh hàm dưới", (1.00, 0.85, 0.10), "canal"),
    "maxillary_sinus": SegmentSpec("maxillary_sinus", "ivn_sinus", "Xoang hàm trên", (0.25, 0.55, 0.95), "sinus"),
    "planned_graft": SegmentSpec("planned_graft", "ivn_graft", "Vùng ghép xương mô phỏng", (0.20, 0.75, 0.30), "planned_augmentation"),
}
# Thứ tự dựng segment (cố định).
SEGMENT_ORDER: Tuple[str, ...] = (
    "bone",
    "adjacent_roots",
    "mandibular_canal",
    "maxillary_sinus",
    "planned_graft",
)


@dataclass(frozen=True)
class MaskLayer:
    """Mask nhị phân ``[k, j, i]`` trên cùng lưới với volume CBCT demo."""

    key: str
    data: np.ndarray
    affine_ijk_to_lps: np.ndarray

    @property
    def voxel_count(self) -> int:
        return int(np.count_nonzero(self.data))


@dataclass(frozen=True)
class MeshData:
    """Mesh tam giác trong ``CBCT_LPS`` (mm)."""

    name: str
    vertices_lps: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class OptionRow:
    """Một phương án implant (đọc từ kết quả ``ivn.options`` + ``ivn.cost``)."""

    option_id: str
    section: str
    front_index: Optional[int]
    diameter_mm: float
    length_mm: float
    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    graft_type: str
    catalog_ref: Optional[str]
    total_vnd: Optional[int]
    metrics: Dict[str, Any]
    is_pipeline_selected: bool


@dataclass(frozen=True)
class ImplantPose:
    """Trụ implant để dựng hình: platform, trục (platform -> apex), D, L."""

    diameter_mm: float
    length_mm: float
    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    catalog_ref: Optional[str]
    graft_type: str


@dataclass
class DemoCaseBundle:
    """Gói dữ liệu một ca demo: toàn bộ thứ cần để dựng cảnh MRML và nội dung 9 bước."""

    case_key: str
    case_id: str
    site_fdi: int
    pathway: str
    data_kind: str
    disclaimer_vi: str
    volume_data: np.ndarray
    volume_affine_lps: np.ndarray
    masks: Dict[str, MaskLayer]
    ios_mesh: MeshData
    crown_mesh: MeshData
    selected_option_id: str
    selected_implant: ImplantPose
    options: List[OptionRow]
    measurement_rows: List[Dict[str, Any]]
    registration: Dict[str, Any]
    bite: Dict[str, Any]
    cost: Dict[str, Any]
    pdf_path: Path
    case_json_path: Path
    out_dir: Path
    # Đối tượng miền để nối Decision Panel (Bước 8).
    decision_candidates: Sequence[Any] = field(default_factory=tuple)
    decision_config: Any = None
    decision_result_dict: Dict[str, Any] = field(default_factory=dict)
    reviewer_id: str = ""
    notes: List[str] = field(default_factory=list)
    # A10-01: tham số đo cho kiểm tra an toàn khi bác sĩ chỉnh tay (lấy từ config đã duyệt của ca
    # + ProstheticTarget; rỗng = bundle cũ -> các số đo cần chúng báo UNKNOWN, không đoán).
    measurement_params: Dict[str, Any] = field(default_factory=dict)
    # Kết quả nghiên cứu trong phiên hiện tại, khi pipeline cung cấp prep và điểm điều khiển.
    prosthetic_result: Optional[ProstheticResult] = None
    # A11-12: provenance chọn catalog BSR (A12) + tinh chỉnh VNS BSR (A06) của ``ivn.plan_default``; rỗng = bundle cũ (UNKNOWN).
    planning_provenance: Dict[str, Any] = field(default_factory=dict)

    @property
    def title_vi(self) -> str:
        return f"{self.case_id} — R{self.site_fdi} ({self.disclaimer_vi})"


# ---------------------------------------------------------------------------
# Tìm repo root & hàm dùng chung trong scripts/run_demo.py
# ---------------------------------------------------------------------------


def _find_repo_root() -> Path:
    env_root = os.environ.get("IMPLANTVN_ROOT", "").strip()
    candidates: List[Path] = []
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.extend(Path(__file__).resolve().parents)
    for cand in candidates:
        if (cand / "ivn" / "__init__.py").is_file() and (cand / "scripts" / "run_demo.py").is_file():
            return cand.resolve()
    raise DemoCaseError(
        "Không tìm thấy repo ImplantVN (cần ivn/ và scripts/run_demo.py). "
        "Đặt biến môi trường IMPLANTVN_ROOT trỏ tới thư mục repo."
    )


def _load_run_demo_module() -> Any:
    root = _find_repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    name = "_ivn_run_demo_shared"
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(name, str(root / "scripts" / "run_demo.py"))
    if spec is None or spec.loader is None:
        raise DemoCaseError("Không nạp được scripts/run_demo.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


# ---------------------------------------------------------------------------
# Chuyển kết quả pipeline thành bundle
# ---------------------------------------------------------------------------


def _tuple3(value: Sequence[float]) -> Tuple[float, float, float]:
    return (float(value[0]), float(value[1]), float(value[2]))


def _pose_from_plan(plan: Any) -> ImplantPose:
    if isinstance(plan, dict):
        return ImplantPose(
            diameter_mm=float(plan["diameter_mm"]),
            length_mm=float(plan["length_mm"]),
            platform_lps=_tuple3(plan["platform_lps"]),
            axis_lps=_tuple3(plan["axis_lps"]),
            catalog_ref=plan.get("catalog_ref"),
            graft_type=str(plan.get("graft_type", "none")),
        )
    return ImplantPose(
        diameter_mm=float(plan.diameter_mm),
        length_mm=float(plan.length_mm),
        platform_lps=_tuple3(plan.platform_lps),
        axis_lps=_tuple3(plan.axis_lps),
        catalog_ref=plan.catalog_ref,
        graft_type=str(plan.graft_type),
    )


def _transform_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=float)
    return arr @ np.asarray(m, dtype=float)[:3, :3].T + np.asarray(m, dtype=float)[:3, 3]


def _build_masks(trace: Dict[str, Any]) -> Dict[str, MaskLayer]:
    volume = trace["volume"]
    out: Dict[str, MaskLayer] = {}
    raw: Dict[str, np.ndarray] = {}
    for key, lm in trace["masks"].items():
        raw[key] = np.asarray(lm.data, dtype=bool)
    eff = np.asarray(trace["effective_bone"].data, dtype=bool)
    if "bone" in raw:
        graft = eff & ~raw["bone"]
        if graft.any():
            raw["planned_graft"] = graft
    for key in SEGMENT_ORDER:
        if key in raw:
            if raw[key].shape != tuple(volume.data.shape):
                raise DemoCaseError(f"Mask {key!r} không cùng lưới với volume CBCT demo")
            out[key] = MaskLayer(key=key, data=raw[key].copy(), affine_ijk_to_lps=np.array(volume.affine, dtype=float))
    return out


def _build_crown(trace: Dict[str, Any], site_fdi: int) -> MeshData:
    from ivn.crown import VirtualCrownSpec, generate_virtual_crown

    pro = trace["prosthetic"]
    axis = np.asarray(pro.ideal_axis_lps, dtype=float)
    axis = axis / np.linalg.norm(axis)
    height = float(pro.prosthetic_space_mm)
    # Chân mão (cervical) nằm tại platform lý tưởng, mão nhô ngược chiều trục implant.
    center = np.asarray(pro.ideal_platform_lps, dtype=float) - axis * (0.5 * height)
    spec = VirtualCrownSpec(
        site_fdi=int(site_fdi),
        center_lps=_tuple3(center),
        axis_lps=_tuple3(axis),
        buccolingual_mm=DEMO_CROWN_BUCCOLINGUAL_MM,
        mesiodistal_mm=DEMO_CROWN_MESIODISTAL_MM,
        height_mm=height,
        buccolingual_dir_lps=_tuple3(pro.buccolingual_dir_lps),
    )
    verts, faces = generate_virtual_crown(spec)
    return MeshData("Mao_ao", np.asarray(verts, dtype=float), np.asarray(faces, dtype=np.int64))


def _build_options(trace: Dict[str, Any], selected_id: str) -> List[OptionRow]:
    rows: List[OptionRow] = []
    for entry in trace["exported_options"]:
        pose = _pose_from_plan(entry["plan"])
        rows.append(
            OptionRow(
                option_id=str(entry["id"]),
                section=str(entry.get("section", "")),
                front_index=entry.get("front_index"),
                diameter_mm=pose.diameter_mm,
                length_mm=pose.length_mm,
                platform_lps=pose.platform_lps,
                axis_lps=pose.axis_lps,
                graft_type=pose.graft_type,
                catalog_ref=pose.catalog_ref,
                total_vnd=(int(entry["total_vnd"]) if entry.get("total_vnd") is not None else None),
                metrics=dict(entry.get("metrics", {})),
                is_pipeline_selected=(str(entry["id"]) == selected_id),
            )
        )
    return rows


_MEASUREMENT_KEYS: Dict[str, Tuple[Tuple[str, str, str, Optional[str]], ...]] = {
    # (metric key, nhãn VI, đơn vị, cờ liên quan) — cờ True = va chạm.
    "mandible": (
        ("clearance_canal_mm", "Khoảng cách tới ống thần kinh", "mm", "collision_canal"),
        ("clearance_canal_effective_mm", "Khoảng cách tới ống thần kinh (sau sai số)", "mm", None),
        ("collision_canal", "Cờ va chạm ống thần kinh", "bool", None),
        ("clearance_root_mm", "Khoảng cách tới chân răng kề", "mm", "collision_root"),
        ("collision_root", "Cờ va chạm chân răng kề", "bool", None),
        ("min_bone_wall_mm", "Thành xương tối thiểu", "mm", None),
        ("min_ridge_width_mm", "Bề rộng sống hàm tối thiểu", "mm", None),
        ("max_width_deficit_mm", "Thiếu hụt bề rộng tối đa", "mm", None),
    ),
    "maxilla": (
        ("residual_bone_height_mm", "Chiều cao xương còn lại (RBH)", "mm", None),
        ("clearance_sinus_mm", "Khoảng cách tới đáy xoang", "mm", "collision_sinus"),
        ("clearance_sinus_effective_mm", "Khoảng cách tới đáy xoang (sau sai số)", "mm", None),
        ("collision_sinus", "Cờ chạm/thủng đáy xoang", "bool", None),
        ("sinus_lift_mm", "Mức nâng xoang dự kiến", "mm", None),
        ("min_bone_wall_mm", "Thành xương tối thiểu", "mm", None),
        ("min_ridge_width_mm", "Bề rộng sống hàm tối thiểu", "mm", None),
    ),
}


def _build_measurement_rows(pathway: str, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key, label, unit, flag_key in _MEASUREMENT_KEYS[pathway]:
        value = metrics.get(key)
        flagged = bool(metrics.get(flag_key)) if flag_key and metrics.get(flag_key) is not None else (
            bool(value) if unit == "bool" and value is not None else False
        )
        rows.append(
            {
                "key": key,
                "label_vi": label,
                "unit": unit,
                "value": value,
                "flag": flagged,
            }
        )
    return rows


def _build_registration(result: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    reg = result["reg_res"]
    bite = result["bite_res"]
    registration = {
        "tre_mm": None if reg.heldout_tre_mm is None else float(reg.heldout_tre_mm),
        "icp_fitness": None if reg.icp_fitness is None else float(reg.icp_fitness),
        "surface_rms_mm": None if reg.surface_rms_mm is None else float(reg.surface_rms_mm),
        "landmark_drift_mm": None if reg.landmark_drift_mm is None else float(reg.landmark_drift_mm),
        "estimated_scale": None if reg.estimated_scale is None else float(reg.estimated_scale),
        "det_rotation": float(reg.det_rotation),
        "gate_passed": bool(reg.gate.passed),
        "failed_gates": tuple(str(g) for g in reg.gate.failed_gates),
        "transform_ios_to_cbct": np.array(reg.transform_ios_to_cbct, dtype=float),
    }
    bite_info = {
        "passed": bool(bite.passed),
        "occlusal_clearance_mm": float(bite.occlusal_clearance_mm),
        "interpenetration_mm": float(bite.interpenetration_mm),
        "det_rotation_bite": float(bite.det_rotation_bite),
        "reasons": tuple(str(r) for r in bite.reasons),
    }
    return registration, bite_info


def _build_cost(trace: Dict[str, Any], selected_id: str) -> Dict[str, Any]:
    priced = next((p for p in trace["priced_options"] if p["id"] == selected_id), None)
    if priced is None:
        raise DemoCaseError(f"Không có bảng giá cho phương án {selected_id!r}")
    return {
        "option_id": selected_id,
        "currency": str(priced.get("currency", "VND")),
        "catalog_version": str(priced.get("catalog_version", "")),
        "total_vnd": int(priced["total_vnd"]),
        "has_uncertain_components": bool(priced.get("has_uncertain_components", False)),
        "components": [dict(c) for c in priced.get("components", [])],
    }


def _build_measurement_params(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Tham số đo của ca (config đã duyệt trong case JSON + hướng má–lưỡi của ProstheticTarget)."""
    import json

    params: Dict[str, Any] = {}
    try:
        data = json.loads(Path(trace["case_json_path"]).read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        for key in ("error_budget_mm", "min_wall_mm", "config_source", "approved_by"):
            if cfg.get(key) is not None:
                params[key] = cfg[key]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    pro = trace.get("prosthetic")
    if pro is not None:
        params["bl_dir_lps"] = list(_tuple3(pro.buccolingual_dir_lps))
        params["ideal_axis_lps"] = list(_tuple3(pro.ideal_axis_lps))
        params["ideal_platform_lps"] = list(_tuple3(pro.ideal_platform_lps))
    return params


def build_bundle_from_pipeline(
    case_key: str,
    result: Dict[str, Any],
    trace: Dict[str, Any],
    spec: Any,
    *,
    out_dir: Path,
) -> DemoCaseBundle:
    """Đóng gói ca demo và chạy bước phục hình khi trace có ``prosthetic_inputs``.

    ``trace["prosthetic_inputs"]`` nhận một ``ivn.prosthetic.ProstheticInputs`` trong CBCT_LPS.
    Ca demo cũ không cung cấp bước này.
    """
    key = case_key.lower()
    if key not in PATHWAY_BY_CASE:
        raise DemoCaseError(f"Mã ca không hợp lệ: {case_key!r} (chỉ hỗ trợ {DEMO_CASE_KEYS})")
    pathway = PATHWAY_BY_CASE[key]
    site_fdi = int(result["fdi_detected"])
    selected_cand = result["selected_cand"]
    selected_id = str(selected_cand.id)

    prosthetic_result = None
    if "prosthetic_inputs" in trace:
        from ivn.prosthetic import ProstheticError, run_prosthetic_pipeline

        try:
            prosthetic_result = run_prosthetic_pipeline(trace["prosthetic_inputs"])
        except ProstheticError as exc:
            raise DemoCaseError(f"Bước phục hình không tính được: {exc}") from exc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_dst = out_dir / f"report_r{site_fdi}.pdf"
    shutil.copy2(Path(result["pdf_path"]), pdf_dst)
    json_dst = out_dir / f"case_r{site_fdi}.json"
    shutil.copy2(Path(trace["case_json_path"]), json_dst)

    vol = trace["volume"]
    registration, bite = _build_registration(result)
    ios = trace["ios_mesh"]
    ios_lps = _transform_points(registration["transform_ios_to_cbct"], ios["vertices"])
    options = _build_options(trace, selected_id)

    notes = [
        "Mesh IOS được đưa về CBCT_LPS bằng ma trận ivn.reg của phantom đăng ký riêng; "
        "phantom đăng ký và phantom CBCT lập kế hoạch là hai bộ dữ liệu tổng hợp độc lập "
        "nên mesh IOS không trùng khít với xương trong cảnh.",
    ]
    if "adjacent_roots" not in trace["masks"] and pathway == "maxilla":
        notes.append("Ca R16 không có mask răng kề trong phantom; segment răng không có.")

    return DemoCaseBundle(
        case_key=key,
        case_id=str(spec.case_id),
        site_fdi=site_fdi,
        pathway=pathway,
        data_kind="SYNTHETIC_PHANTOM",
        disclaimer_vi=DEMO_DISCLAIMER_VI,
        volume_data=np.asarray(vol.data, dtype=np.float32),
        volume_affine_lps=np.array(vol.affine, dtype=float),
        masks=_build_masks(trace),
        ios_mesh=MeshData("IOS", ios_lps, np.asarray(ios["faces"], dtype=np.int64)),
        crown_mesh=_build_crown(trace, site_fdi),
        selected_option_id=selected_id,
        selected_implant=_pose_from_plan(trace["approved_plan"]),
        options=options,
        measurement_rows=_build_measurement_rows(pathway, dict(selected_cand.metrics)),
        registration=registration,
        bite=bite,
        cost=_build_cost(trace, selected_id),
        pdf_path=pdf_dst,
        case_json_path=json_dst,
        out_dir=out_dir,
        decision_candidates=tuple(trace["candidates"]),
        decision_config=trace["decision_config"],
        decision_result_dict=trace["decision_result"].to_dict(),
        reviewer_id=str(trace.get("reviewer", "")),
        notes=notes,
        measurement_params=_build_measurement_params(trace),
        prosthetic_result=prosthetic_result,
        planning_provenance=dict(trace.get("planning_provenance") or {}),
    )


def build_demo_bundle(
    case_key: str,
    out_dir: Optional[Path] = None,
    *,
    prosthetic_inputs: Optional[ProstheticInputs] = None,
) -> DemoCaseBundle:
    """Chạy pipeline demo R46/R16, nhận đầu vào phục hình của ca khi có."""
    run_demo = _load_run_demo_module()
    dest = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix=f"implantvn_demo_{case_key}_"))
    with tempfile.TemporaryDirectory(prefix=f"implantvn_demo_work_{case_key}_") as work:
        result, trace, spec = run_demo.run_case_pipeline(case_key, Path(work))
        if prosthetic_inputs is not None:
            trace["prosthetic_inputs"] = prosthetic_inputs
        return build_bundle_from_pipeline(case_key, result, trace, spec, out_dir=dest)


BUNDLE_DIR_ENV = "IMPLANTVN_DEMO_BUNDLE_DIR"
BUILD_SCRIPT_HINT = "python scripts/build_demo_bundles.py"


def default_bundle_root() -> Path:
    """Thư mục gốc bundle: ``$IMPLANTVN_DEMO_BUNDLE_DIR`` hoặc ``<repo>/outputs/demo_bundles``."""
    env = os.environ.get(BUNDLE_DIR_ENV, "").strip()
    if env:
        return Path(env).expanduser()
    return _find_repo_root() / "outputs" / "demo_bundles"


def bundle_dir_for(case_key: str) -> Path:
    return default_bundle_root() / case_key.lower()


def _matplotlib_available() -> bool:
    try:
        import matplotlib  # noqa: F401
        from matplotlib.backends.backend_pdf import PdfPages  # noqa: F401
    except ImportError:
        return False
    return True


def demo_bundle_source(case_key: str) -> str:
    """``"bundle"`` (có bundle dựng sẵn), ``"pipeline"`` (có matplotlib) hoặc ``"none"``."""
    if (bundle_dir_for(case_key) / "manifest.json").is_file():
        return "bundle"
    return "pipeline" if _matplotlib_available() else "none"


def get_demo_bundle(case_key: str) -> DemoCaseBundle:
    """Thứ tự: bundle hợp lệ -> chạy pipeline (nếu có matplotlib) -> lỗi tiếng Việt.

    Bundle có nhưng sai hash thì raise (không lặng lẽ chạy lại). Không tự cài gói.
    """
    key = case_key.lower()
    if key not in PATHWAY_BY_CASE:
        raise DemoCaseError(f"Mã ca không hợp lệ: {case_key!r} (chỉ hỗ trợ {DEMO_CASE_KEYS})")
    source = demo_bundle_source(key)
    if source == "bundle":
        from .demo_bundle_io import load_bundle

        return load_bundle(bundle_dir_for(key))
    if source == "pipeline":
        return build_demo_bundle(key)
    raise DemoCaseError(
        f"Chưa có bundle demo cho ca {key.upper()} tại {bundle_dir_for(key)} và Slicer chưa có "
        "matplotlib để chạy pipeline. Hãy dựng bundle bên ngoài Slicer bằng lệnh "
        f"`{BUILD_SCRIPT_HINT}` (Python có matplotlib) rồi bấm nạp lại; "
        "hoặc tự cài matplotlib cho Slicer theo RUNBOOK (hệ thống không tự cài)."
    )


# ---------------------------------------------------------------------------
# Ngữ cảnh Decision Panel (Bước 8)
# ---------------------------------------------------------------------------


def build_decision_slot_context(
    bundle: DemoCaseBundle,
    *,
    clinician_id: str,
    review_graph: Any = None,
    upstream_approved: bool = True,
    kb_path: Optional[Path] = None,
) -> Any:
    """Dựng ``DecisionSlotContext`` mới (KB sạch, chưa có review) từ bundle."""
    from ..decision_panel import DecisionSlotContext
    from ivn.decision.engine import decide
    from ivn.knowledge.corrections import PlanTolerance
    from ivn.knowledge.store import KnowledgeBase

    reviewers_path = _find_repo_root() / "config" / "reviewers.json"
    path = Path(kb_path) if kb_path is not None else bundle.out_dir / "ekb_demo_panel.jsonl"
    if path.exists():
        path.unlink()
    kb = KnowledgeBase(path)
    candidates = list(bundle.decision_candidates)
    result = decide(candidates, bundle.decision_config)
    rid = kb.record_proposal(
        case_ref=bundle.case_id,
        site_fdi=bundle.site_fdi,
        candidates=candidates,
        result=result,
        config=bundle.decision_config,
    )
    tolerance = PlanTolerance(
        position_mm=0.5,
        angle_deg=3.0,
        diameter_mm=0.0,
        length_mm=0.0,
        approved_by=bundle.reviewer_id,
    )
    return DecisionSlotContext(
        case_id=bundle.case_id,
        site_fdi=bundle.site_fdi,
        clinician_id=clinician_id,
        decision_result_dict=result.to_dict(),
        candidates=candidates,
        decision_config=bundle.decision_config,
        plan_tolerance=tolerance,
        knowledge_base=kb,
        proposal_record_id=rid,
        reviewers_config_path=reviewers_path,
        upstream_approved=upstream_approved,
        review_graph=review_graph,
    )


__all__ = [
    "DEMO_CASE_KEYS",
    "DEMO_DISCLAIMER_EN",
    "DEMO_DISCLAIMER_VI",
    "DemoCaseBundle",
    "DemoCaseError",
    "ImplantPose",
    "MaskLayer",
    "MeshData",
    "OptionRow",
    "PATHWAY_BY_CASE",
    "SEGMENT_ORDER",
    "SEGMENT_SPECS",
    "SegmentSpec",
    "build_bundle_from_pipeline",
    "build_decision_slot_context",
    "build_demo_bundle",
    "bundle_dir_for",
    "default_bundle_root",
    "demo_bundle_source",
    "get_demo_bundle",
]

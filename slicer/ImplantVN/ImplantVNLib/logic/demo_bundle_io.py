"""Luu/nap DemoCaseBundle ở dạng an toàn: ``arrays.npz`` + ``meta.json`` + sha256 manifest.

Không dùng pickle. ``np.load(..., allow_pickle=False)``. Mọi file được băm sha256 trong
``manifest.json``; sai hash / thiếu file -> ``DemoCaseError``. (Manifest chống hỏng/sửa nhầm,
không phải chữ ký mật mã: ai ghi được cả thư mục thì ghi được cả manifest.)
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .demo_case import (
    DemoCaseBundle,
    DemoCaseError,
    ImplantPose,
    MaskLayer,
    MeshData,
    OptionRow,
)

BUNDLE_FORMAT = "implantvn-demo-bundle/1"
_FILES = ("arrays.npz", "meta.json", "report.pdf", "case.json")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None  # NaN/Inf = "không tính được"
    if isinstance(value, Path):
        return str(value)
    return value


def _pose_dict(p: ImplantPose) -> Dict[str, Any]:
    return {
        "diameter_mm": p.diameter_mm,
        "length_mm": p.length_mm,
        "platform_lps": list(p.platform_lps),
        "axis_lps": list(p.axis_lps),
        "catalog_ref": p.catalog_ref,
        "graft_type": p.graft_type,
    }


def _config_dict(cfg: Any) -> Dict[str, Any]:
    return {
        "version": cfg.version,
        "approved_by": cfg.approved_by,
        "constraints": [
            {"id": c.id, "metric": c.metric, "op": c.op, "value": c.value, "source": c.source}
            for c in cfg.constraints
        ],
        "objectives": [{"metric": o.metric, "sense": o.sense, "label": o.label} for o in cfg.objectives],
    }


def save_bundle(bundle: DemoCaseBundle, dest_dir: Path) -> Path:
    """Ghi bundle vào *dest_dir* (tạo/ghi đè các file của bundle)."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {
        "volume_data": np.asarray(bundle.volume_data, dtype=np.float32),
        "volume_affine_lps": np.asarray(bundle.volume_affine_lps, dtype=float),
        "ios_vertices": np.asarray(bundle.ios_mesh.vertices_lps, dtype=float),
        "ios_faces": np.asarray(bundle.ios_mesh.faces, dtype=np.int64),
        "crown_vertices": np.asarray(bundle.crown_mesh.vertices_lps, dtype=float),
        "crown_faces": np.asarray(bundle.crown_mesh.faces, dtype=np.int64),
        "transform_ios_to_cbct": np.asarray(bundle.registration["transform_ios_to_cbct"], dtype=float),
    }
    for key, mask in bundle.masks.items():
        arrays[f"mask__{key}"] = np.asarray(mask.data, dtype=bool)
    np.savez_compressed(dest / "arrays.npz", **arrays)

    registration = {k: v for k, v in bundle.registration.items() if k != "transform_ios_to_cbct"}
    meta = _jsonable(
        {
            "format": BUNDLE_FORMAT,
            "case_key": bundle.case_key,
            "case_id": bundle.case_id,
            "site_fdi": bundle.site_fdi,
            "pathway": bundle.pathway,
            "data_kind": bundle.data_kind,
            "disclaimer_vi": bundle.disclaimer_vi,
            "mask_keys": list(bundle.masks),
            "selected_option_id": bundle.selected_option_id,
            "selected_implant": _pose_dict(bundle.selected_implant),
            "options": [
                {
                    "option_id": o.option_id,
                    "section": o.section,
                    "front_index": o.front_index,
                    "diameter_mm": o.diameter_mm,
                    "length_mm": o.length_mm,
                    "platform_lps": list(o.platform_lps),
                    "axis_lps": list(o.axis_lps),
                    "graft_type": o.graft_type,
                    "catalog_ref": o.catalog_ref,
                    "total_vnd": o.total_vnd,
                    "metrics": o.metrics,
                    "is_pipeline_selected": o.is_pipeline_selected,
                }
                for o in bundle.options
            ],
            "measurement_rows": bundle.measurement_rows,
            "registration": registration,
            "bite": bundle.bite,
            "cost": bundle.cost,
            "decision_candidates": [c.to_dict() for c in bundle.decision_candidates],
            "decision_config": _config_dict(bundle.decision_config),
            "decision_result_dict": bundle.decision_result_dict,
            "reviewer_id": bundle.reviewer_id,
            "notes": list(bundle.notes),
            "measurement_params": bundle.measurement_params,
            "planning_provenance": bundle.planning_provenance,
        }
    )
    (dest / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for src, name in ((bundle.pdf_path, "report.pdf"), (bundle.case_json_path, "case.json")):
        if Path(src).resolve() != (dest / name).resolve():
            shutil.copy2(src, dest / name)
    manifest = {"format": BUNDLE_FORMAT, "sha256": {n: _sha256(dest / n) for n in _FILES}}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return dest


def verify_bundle_dir(bundle_dir: Path) -> None:
    """Raise ``DemoCaseError`` nếu thiếu file hoặc sai sha256."""
    root = Path(bundle_dir)
    man_path = root / "manifest.json"
    if not man_path.is_file():
        raise DemoCaseError(f"Bundle {root}: thiếu manifest.json")
    try:
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        hashes = manifest["sha256"]
    except (ValueError, KeyError, TypeError) as exc:
        raise DemoCaseError(f"Bundle {root}: manifest.json hỏng ({exc})") from exc
    if manifest.get("format") != BUNDLE_FORMAT:
        raise DemoCaseError(f"Bundle {root}: định dạng không hỗ trợ {manifest.get('format')!r}")
    for name in _FILES:
        f = root / name
        if name not in hashes or not f.is_file():
            raise DemoCaseError(f"Bundle {root}: thiếu {name}")
        if _sha256(f) != hashes[name]:
            raise DemoCaseError(f"Bundle {root}: sai sha256 ở {name} (file bị sửa hoặc hỏng)")


def load_bundle(bundle_dir: Path) -> DemoCaseBundle:
    """Nạp bundle sau khi kiểm sha256 (không pickle)."""
    from ivn.decision.model import Candidate, Constraint, DecisionConfig, Objective

    root = Path(bundle_dir)
    verify_bundle_dir(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    try:
        with np.load(root / "arrays.npz", allow_pickle=False) as npz:
            arrays = {k: npz[k] for k in npz.files}
        affine = arrays["volume_affine_lps"]
        masks = {
            k: MaskLayer(key=k, data=arrays[f"mask__{k}"].astype(bool), affine_ijk_to_lps=affine.copy())
            for k in meta["mask_keys"]
        }
        registration = dict(meta["registration"])
        registration["transform_ios_to_cbct"] = arrays["transform_ios_to_cbct"]
        registration["failed_gates"] = tuple(registration.get("failed_gates", ()))
        bite = dict(meta["bite"])
        bite["reasons"] = tuple(bite.get("reasons", ()))
        sel = meta["selected_implant"]
        cfg = meta["decision_config"]
        decision_config = DecisionConfig(
            version=cfg["version"],
            approved_by=cfg["approved_by"],
            constraints=tuple(
                Constraint(c["id"], c["metric"], c["op"], c["value"], source=c["source"])
                for c in cfg["constraints"]
            ),
            objectives=tuple(Objective(o["metric"], o["sense"], o.get("label", "")) for o in cfg["objectives"]),
        )
        options: List[OptionRow] = [
            OptionRow(
                option_id=o["option_id"],
                section=o["section"],
                front_index=o["front_index"],
                diameter_mm=float(o["diameter_mm"]),
                length_mm=float(o["length_mm"]),
                platform_lps=tuple(o["platform_lps"]),
                axis_lps=tuple(o["axis_lps"]),
                graft_type=o["graft_type"],
                catalog_ref=o["catalog_ref"],
                total_vnd=o["total_vnd"],
                metrics=dict(o["metrics"]),
                is_pipeline_selected=bool(o["is_pipeline_selected"]),
            )
            for o in meta["options"]
        ]
        return DemoCaseBundle(
            case_key=meta["case_key"],
            case_id=meta["case_id"],
            site_fdi=int(meta["site_fdi"]),
            pathway=meta["pathway"],
            data_kind=meta["data_kind"],
            disclaimer_vi=meta["disclaimer_vi"],
            volume_data=arrays["volume_data"],
            volume_affine_lps=affine,
            masks=masks,
            ios_mesh=MeshData("IOS", arrays["ios_vertices"], arrays["ios_faces"]),
            crown_mesh=MeshData("Mao_ao", arrays["crown_vertices"], arrays["crown_faces"]),
            selected_option_id=meta["selected_option_id"],
            selected_implant=ImplantPose(
                float(sel["diameter_mm"]),
                float(sel["length_mm"]),
                tuple(sel["platform_lps"]),
                tuple(sel["axis_lps"]),
                sel["catalog_ref"],
                sel["graft_type"],
            ),
            options=options,
            measurement_rows=list(meta["measurement_rows"]),
            registration=registration,
            bite=bite,
            cost=dict(meta["cost"]),
            pdf_path=root / "report.pdf",
            case_json_path=root / "case.json",
            out_dir=root,
            decision_candidates=tuple(Candidate.from_dict(c) for c in meta["decision_candidates"]),
            decision_config=decision_config,
            decision_result_dict=dict(meta["decision_result_dict"]),
            reviewer_id=meta["reviewer_id"],
            notes=list(meta["notes"]),
            measurement_params=dict(meta.get("measurement_params", {})),
            planning_provenance=dict(meta.get("planning_provenance", {})),
        )
    except DemoCaseError:
        raise
    except (KeyError, ValueError, TypeError) as exc:
        raise DemoCaseError(f"Bundle {root}: nội dung không hợp lệ ({type(exc).__name__}: {exc})") from exc

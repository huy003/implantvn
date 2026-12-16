"""1-command 35/35 L6 Data Readiness & Quantitative Benchmark Harness (DIBIX Studio / ImplantVN).

Evaluates the four data-blocked L6 unlock groups from Wave 10 parity
(``docs/audit/FEATURE_PARITY_UPDATE_2026-12-16_WAVE10.md``) without opening Slicer GUI,
without fabricating commercial manufacturer data or L7 claims, and without leaking PHI or
local filesystem paths:

- Group A (``BSP-M5-01``): Commercial Implant + Sleeve + Drill Kit bundle validation.
- Group B (``BSP-M3-05``, ``BSP-M5-05``): Maxillary sinus RBH + sinus lift + ridge graft
  (``Euler=2``, ``SI=0``, certified RBH != ``UNKNOWN``).
- Group C (``BSP-M4-05``): Buccal bite / Scanbody alignment via intrinsic ``compute_shot352``
  SE(3) invariance + ``external_bite_scan_qc`` (``SE(3)`` & RMS).
- Group D (``BSP-M7-02``, ``BSP-M7-03``): Prepared tooth closed margin snapping
  (``snap_margin_curve_geodesic``) + ``assess_steep_surface`` + ``crown_bottom`` intaglio
  (``margin_length_mm``, ``steep_deg``, ``Euler=2``, ``SI=0``).

Plus honest tracking of the two Windows RTX GPU inference items (``BSP-M3-01``, ``BSP-M3-03``)
and optional read-only inspection of ``real_lower`` / ``real_upper`` demo bundles.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Keep BLAS/OMP/VTK/ITK single-threaded before importing numerical libraries.
for _env_k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VTK_SMP_MAX_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
):
    os.environ.setdefault(_env_k, "1")

ROOT = Path(globals().get("__file__", sys.argv[0])).resolve().parents[1]
SLICER_PKG = ROOT / "slicer" / "ImplantVN"
for _p in (str(SLICER_PKG), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_UTF8_REEXEC_ENV = "_IVN_UTF8_REEXEC"

SCHEMA_VERSION = "implantvn.l6_data_readiness/1"
BASELINE_L6_COUNT = 27
TOTAL_BSP_FEATURES = 35
L7_COUNT = 0
GPU_WORKSTATION_PENDING_IDS: Tuple[str, ...] = ("BSP-M3-01", "BSP-M3-03")

GROUP_META: Dict[str, Dict[str, Any]] = {
    "A_commercial_catalog": {
        "group_code": "A",
        "feature_ids": ["BSP-M5-01"],
        "cli_flag": "--catalog [--kit]",
        "description": "Authorized commercial Implant + Sleeve + Drill Kit JSON (non-placeholder, 0 PHI).",
    },
    "B_sinus_lift_graft": {
        "group_code": "B",
        "feature_ids": ["BSP-M3-05", "BSP-M5-05"],
        "cli_flag": "--sinus-case",
        "description": "Maxillary sinus CBCT + bone/sinus masks with certified RBH (non-UNKNOWN) for lift & ridge graft.",
    },
    "C_bite_scanbody": {
        "group_code": "C",
        "feature_ids": ["BSP-M4-05"],
        "cli_flag": "--bite-scanbody-dir",
        "description": "External buccal bite scan and/or scanbody meshes for SHOT352 SE(3) + external_bite_scan_qc.",
    },
    "D_prep_tooth_margin": {
        "group_code": "D",
        "feature_ids": ["BSP-M7-02", "BSP-M7-03"],
        "cli_flag": "--prep-tooth-mesh [--margin-points]",
        "description": "Closed prepared tooth mesh + closed margin control points for K21/K23 crown_bottom intaglio.",
    },
}


def _ensure_utf8_mode() -> Optional[int]:
    """Re-exec under ``-X utf8`` with ``PYTHONUTF8=1`` when launched without UTF-8 mode."""
    if bool(getattr(sys.flags, "utf8_mode", 0)) or os.environ.get(_UTF8_REEXEC_ENV) == "1":
        return None
    if not sys.executable or not sys.argv:
        return None
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", *sys.argv],
        env={**os.environ, "_IVN_UTF8_REEXEC": "1", "PYTHONUTF8": "1"},
        check=False,
    )
    return int(proc.returncode)


def _safe_python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _safe_round(value: Any, digits: int = 6) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    return round(fval, digits)


def _read_strict_json(path: Path, *, allow_list: bool = False) -> Any:
    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("DUPLICATE_JSON_KEY")
            out[k] = v
        return out

    def _reject_const(_tok: str) -> Any:
        raise ValueError("NON_FINITE_NUMBER")

    def _finite_float(tok: str) -> float:
        num = float(tok)
        if not math.isfinite(num):
            raise ValueError("NON_FINITE_NUMBER")
        return num

    raw = json.loads(
        path.read_text(encoding="utf-8-sig"),
        object_pairs_hook=_no_dup,
        parse_constant=_reject_const,
        parse_float=_finite_float,
    )
    if allow_list and isinstance(raw, list):
        return raw
    if not isinstance(raw, dict):
        raise ValueError("ROOT_NOT_OBJECT")
    return raw


def _load_mesh_any(path: Path) -> Tuple[Any, Any]:
    """Load triangle mesh ``(vertices_lps, faces)`` from ``.stl/.ply/.obj/.npz`` without Slicer."""
    import numpy as np

    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(str(path), allow_pickle=False) as z:
            v_key = "vertices_lps" if "vertices_lps" in z else "vertices"
            f_key = "faces" if "faces" in z else "triangles"
            if v_key not in z or f_key not in z:
                raise ValueError("NPZ_MISSING_MESH_ARRAYS")
            verts = np.ascontiguousarray(z[v_key], dtype=np.float64)
            faces = np.ascontiguousarray(z[f_key], dtype=np.int64)
        return verts, faces

    from ivn.mesh_io import load_mesh

    mesh = load_mesh(path)
    return (
        np.ascontiguousarray(mesh.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh.faces, dtype=np.int64),
    )


def _extract_closed_mask_surface_qc(cropped_mask: Any) -> Dict[str, Any]:
    """Convert a ``CroppedMask`` / ``LabelMap`` to a closed triangle mesh in CBCT_LPS and measure Euler & SI."""
    import numpy as np
    from scipy import ndimage

    from ivn.mesh_offset import iso_surface_closed
    from ivn.mesh_ops import mesh_topology_report
    from ivn.mesh_selfint import self_intersections

    arr = np.asarray(cropped_mask.data, dtype=bool)
    if arr.ndim != 3 or not arr.any():
        raise ValueError("EMPTY_MASK")
    offset_kji = getattr(cropped_mask, "offset_kji", (0, 0, 0))
    affine = np.asarray(cropped_mask.affine, dtype=np.float64)

    # Keep the largest 6-connected foreground component to prevent isolated 1-voxel islands.
    labeled, n_cc = ndimage.label(arr)
    if n_cc > 1:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        arr = labeled == int(np.argmax(counts))

    # Pad by 2 voxels so the iso-surface is guaranteed strictly interior and watertight.
    pad = 2
    padded = np.pad(arr, pad_width=pad, mode="constant", constant_values=False)
    # Signed Euclidean distance field in index coordinates: negative inside mask, positive outside.
    dist_out = ndimage.distance_transform_edt(~padded)
    dist_in = ndimage.distance_transform_edt(padded)
    phi_kji = (dist_out - dist_in).astype(np.float32)
    # iso_surface_closed expects (nx, ny, nz) matching (i, j, k) index ordering.
    phi_ijk = np.ascontiguousarray(np.transpose(phi_kji, (2, 1, 0)), dtype=np.float32)
    verts_pad_ijk, faces, is_closed, _euler_iso = iso_surface_closed(
        phi_ijk,
        spacing_mm=1.0,
        origin=(0.0, 0.0, 0.0),
        method="marching_tets",
    )
    k0, j0, i0 = (int(offset_kji[0]), int(offset_kji[1]), int(offset_kji[2]))
    verts_ijk = verts_pad_ijk - np.array([float(pad - i0), float(pad - j0), float(pad - k0)], dtype=np.float64)
    verts_lps = np.ascontiguousarray((affine[:3, :3] @ verts_ijk.T).T + affine[:3, 3], dtype=np.float64)
    faces_arr = np.ascontiguousarray(faces, dtype=np.int64)
    if float(np.linalg.det(affine[:3, :3])) < 0.0:
        faces_arr = faces_arr[:, [0, 2, 1]].copy()

    topo = mesh_topology_report(verts_lps, faces_arr)
    si_count, _ = self_intersections(verts_lps, faces_arr, check_patch=True)
    return {
        "vertices": int(len(verts_lps)),
        "faces": int(len(faces_arr)),
        "is_closed_manifold": bool(is_closed and topo.is_closed_manifold and topo.n_components == 1),
        "n_components": int(topo.n_components),
        "euler": int(topo.euler_characteristic),
        "si": int(si_count),
    }


def inspect_real_cases(real_cases_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Read-only inspection of ``real_lower`` / ``real_upper`` bundles (0 PHI, 0 paths)."""
    candidates: List[Path] = []
    if real_cases_dir is not None:
        candidates.append(Path(real_cases_dir))
    else:
        env_bundle = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
        if env_bundle:
            candidates.append(Path(env_bundle))
        default_local = ROOT / "outputs" / "demo_bundles"
        if default_local.is_dir():
            candidates.append(default_local)
        env_ext = os.environ.get("IVN_EXTERNAL_SAMPLES_DIR", "").strip()
        if env_ext:
            candidates.append(Path(env_ext))

    source_dir: Optional[Path] = None
    for cand in candidates:
        if cand.is_dir():
            source_dir = cand
            break

    cases_out: Dict[str, Dict[str, Any]] = {
        "real_lower": {"present": False},
        "real_upper": {"present": False},
    }
    if source_dir is None:
        return {
            "available": False,
            "layout": "none",
            "cases": cases_out,
        }

    from ImplantVNLib.logic import real_sample as rs

    layout = "none"
    for key in ("real_lower", "real_upper"):
        bundle_path = source_dir / key
        if (bundle_path / "arrays.npz").is_file() and (bundle_path / "meta.json").is_file():
            layout = "prebuilt_bundles"
            try:
                bundle = rs.load_real_bundle(bundle_path)
                cases_out[key] = {
                    "present": True,
                    "pathway": str(bundle.pathway),
                    "data_kind": str(bundle.data_kind),
                    "dims_kji": [int(x) for x in bundle.volume_data.shape],
                    "mesh_count": int(len(bundle.meshes)),
                    "mask_count": int(len(bundle.masks)),
                    "sinus_rbh_certified": False,
                    "has_buccal_bite_mesh": False,
                    "has_prep_tooth_margin": False,
                }
            except Exception:
                cases_out[key] = {"present": False, "error_code": "BUNDLE_LOAD_FAILED"}
        else:
            sub = "lower" if key == "real_lower" else "upper"
            if (source_dir / sub).is_dir():
                layout = "external_raw_cases"
                try:
                    bundle = rs.build_real_sample_bundle(key, source_dir)
                    cases_out[key] = {
                        "present": True,
                        "pathway": str(bundle.pathway),
                        "data_kind": str(bundle.data_kind),
                        "dims_kji": [int(x) for x in bundle.volume_data.shape],
                        "mesh_count": int(len(bundle.meshes)),
                        "mask_count": int(len(bundle.masks)),
                        "sinus_rbh_certified": False,
                        "has_buccal_bite_mesh": False,
                        "has_prep_tooth_margin": False,
                    }
                except Exception:
                    cases_out[key] = {"present": False, "error_code": "RAW_CASE_LOAD_FAILED"}

    available = any(c.get("present") is True for c in cases_out.values())
    return {
        "available": available,
        "layout": layout,
        "cases": cases_out,
    }


def evaluate_group_a_catalog(
    catalog_path: Optional[Path],
    kit_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Group A (BSP-M5-01): Validate commercial catalog + drill kit via ``ivn.catalog``."""
    from ivn.catalog import validate_commercial_catalog_bundle

    meta = GROUP_META["A_commercial_catalog"]
    if catalog_path is None:
        return {
            "group": "A",
            "feature_ids": list(meta["feature_ids"]),
            "status": "MISSING_DATA",
            "reason_code": "CATALOG_NOT_PROVIDED",
            "metrics": {
                "clinic_unlock_allowed": False,
                "is_placeholder": False,
                "phi_detected": False,
                "implant_count": 0,
                "sleeve_count": 0,
                "drill_protocol_count": 0,
                "drill_step_count": 0,
                "error_codes": ["CATALOG_MISSING"],
            },
        }

    report = validate_commercial_catalog_bundle(catalog_path, kit_path=kit_path)
    summary = report["summary"]
    raw_status = report["status"]
    if report["valid"] and report["clinic_unlock_allowed"] and raw_status == "READY_FOR_L6":
        status = "READY_FOR_L6"
        reason_code = "OK"
    elif raw_status == "MISSING_DATA":
        status = "MISSING_DATA"
        reason_code = summary["error_codes"][0] if summary["error_codes"] else "CATALOG_MISSING"
    else:
        status = "INVALID_DATA"
        reason_code = "PLACEHOLDER_ONLY" if raw_status == "PLACEHOLDER_ONLY" else (
            summary["error_codes"][0] if summary["error_codes"] else "CATALOG_INVALID"
        )

    return {
        "group": "A",
        "feature_ids": list(meta["feature_ids"]),
        "status": status,
        "reason_code": reason_code,
        "metrics": {
            "validation_status": raw_status,
            "clinic_unlock_allowed": bool(report["clinic_unlock_allowed"]),
            "is_placeholder": bool(report["is_placeholder"]),
            "phi_detected": bool(report["phi_detected"]),
            "bundle_mode": str(report["bundle_mode"]),
            "implant_count": int(summary["implant_count"]),
            "sleeve_count": int(summary["sleeve_count"]),
            "drill_protocol_count": int(summary["drill_protocol_count"]),
            "drill_step_count": int(summary["drill_step_count"]),
            "error_count": int(summary["error_count"]),
            "error_codes": list(summary["error_codes"]),
        },
    }


def evaluate_group_b_sinus(sinus_case_path: Optional[Path]) -> Dict[str, Any]:
    """Group B (BSP-M3-05, BSP-M5-05): Validate sinus CBCT/mask + RBH + sinus lift + ridge graft."""
    meta = GROUP_META["B_sinus_lift_graft"]
    if sinus_case_path is None:
        return {
            "group": "B",
            "feature_ids": list(meta["feature_ids"]),
            "status": "MISSING_DATA",
            "reason_code": "SINUS_CASE_NOT_PROVIDED",
            "metrics": {},
        }

    p = Path(sinus_case_path)
    if _is_reparse_or_symlink(p):
        return {
            "group": "B",
            "feature_ids": list(meta["feature_ids"]),
            "status": "INVALID_DATA",
            "reason_code": "SINUS_EVAL_ERROR:ValueError",
            "metrics": {},
        }
    if not p.exists():
        return {
            "group": "B",
            "feature_ids": list(meta["feature_ids"]),
            "status": "MISSING_DATA",
            "reason_code": "SINUS_CASE_NOT_FOUND",
            "metrics": {},
        }

    try:
        if p.is_dir():
            base_dir = p
            manifest_path = _safe_child_path(base_dir, "sinus_case.json", label="sinus_manifest")
        elif p.suffix.lower() == ".json":
            base_dir = p.parent
            manifest_path = _safe_child_path(base_dir, p.name, label="sinus_manifest")
        else:
            return {
                "group": "B",
                "feature_ids": list(meta["feature_ids"]),
                "status": "INVALID_DATA",
                "reason_code": "SINUS_UNSUPPORTED_INPUT",
                "metrics": {},
            }

        if not manifest_path.is_file():
            return {
                "group": "B",
                "feature_ids": list(meta["feature_ids"]),
                "status": "INVALID_DATA",
                "reason_code": "SINUS_MANIFEST_MISSING",
                "metrics": {},
            }

        manifest = _read_strict_json(manifest_path)
        vol_rel = manifest.get("volume_file", "volume.npz")
        if not isinstance(vol_rel, str) or not vol_rel.strip():
            raise ValueError("INVALID_VOLUME_FILE")
        vol_path = _safe_child_path(base_dir, vol_rel, label="volume_file")
        if not vol_path.is_file():
            return {
                "group": "B",
                "feature_ids": list(meta["feature_ids"]),
                "status": "MISSING_DATA",
                "reason_code": "SINUS_VOLUME_NOT_FOUND",
                "metrics": {},
            }

        import numpy as np

        from ImplantVNLib.logic import sinus_step
        from ivn.decision.model import _validate_reviewer
        from ivn.geom.dicom_io import Volume
        from ivn.geom.grid import LabelMap
        from ivn.sinus import residual_bone_height, segment_sinus_roi
        from ivn.sinus_lift import SinusLiftPlanSpec, simulate_sinus_lift

        with np.load(str(vol_path), allow_pickle=False) as z:
            data_key = "data" if "data" in z else "volume"
            if data_key not in z or "affine" not in z:
                raise ValueError("VOLUME_NPZ_INCOMPLETE")
            vol_data = np.asarray(z[data_key])
            affine = np.asarray(z["affine"], dtype=np.float64)
            bone_arr = np.asarray(z["bone_mask"], dtype=bool) if "bone_mask" in z else None
            sinus_arr = np.asarray(z["sinus_mask"], dtype=bool) if "sinus_mask" in z else None

        spacing = tuple(float(x) for x in np.linalg.norm(affine[:3, :3], axis=0))
        vol = Volume(vol_data, affine, spacing, "l6_sinus_case")

        use_seg = bool(manifest.get("use_segmentation", False))
        seg_result = None
        if use_seg or bone_arr is None or sinus_arr is None:
            roi_raw = manifest.get("roi_lps")
            if not isinstance(roi_raw, list) or len(roi_raw) != 2:
                raise ValueError("MISSING_SINUS_ROI_OR_MASKS")
            roi_lps = (
                (float(roi_raw[0][0]), float(roi_raw[0][1]), float(roi_raw[0][2])),
                (float(roi_raw[1][0]), float(roi_raw[1][1]), float(roi_raw[1][2])),
            )
            seg_result = segment_sinus_roi(
                vol,
                roi_lps,
                bone_threshold=float(manifest["bone_threshold"]),
                air_threshold=float(manifest["air_threshold"]),
            )
            bone_lm = LabelMap(seg_result.bone_mask, seg_result.affine)
            sinus_lm = LabelMap(seg_result.air_mask, seg_result.affine)
            sinus_input: Any = seg_result
        else:
            bone_lm = LabelMap(bone_arr, affine)
            sinus_lm = LabelMap(sinus_arr, affine)
            sinus_input = sinus_lm

        site_lps = tuple(float(v) for v in manifest["site_lps"])
        axis_lps = tuple(float(v) for v in manifest["axis_lps"])
        error_budget_mm = float(manifest.get("error_budget_mm", 0.5))

        rbh_res = residual_bone_height(
            bone_lm,
            sinus_lm,
            vol,
            site_lps=site_lps,
            axis_lps=axis_lps,
            error_budget_mm=error_budget_mm,
        )

        spec = SinusLiftPlanSpec(
            site_lps=site_lps,
            axis_lps=axis_lps,
            elevation_height_mm=float(manifest["elevation_height_mm"]),
            lift_radius_mm=float(manifest["lift_radius_mm"]),
            approach=str(manifest["approach"]),
            shape=str(manifest.get("shape", "dome")),
        )
        lift_res = simulate_sinus_lift(
            bone_lm,
            sinus_input,
            vol,
            spec,
            error_budget_mm=error_budget_mm,
            supersample=int(manifest.get("supersample", 3)),
        )

        lift_mesh_qc = _extract_closed_mask_surface_qc(lift_res.graft_mask)

        ridge_checked = False
        ridge_vol: Optional[float] = None
        ridge_euler: Optional[int] = None
        ridge_si: Optional[int] = None
        ridge_ok = True
        ridge_cfg = manifest.get("ridge_graft")
        if isinstance(ridge_cfg, dict):
            ridge_checked = True
            imp_mock = SimpleNamespace(
                diameter_mm=float(ridge_cfg.get("implant_diameter_mm", 4.0)),
                length_mm=float(ridge_cfg.get("implant_length_mm", 8.0)),
                platform_lps=tuple(float(v) for v in ridge_cfg.get("platform_lps", site_lps)),
                axis_lps=tuple(float(v) for v in ridge_cfg.get("axis_lps", axis_lps)),
            )
            ridge_res = sinus_step.plan_ridge_graft(
                vol,
                bone_lm,
                imp_mock,
                tuple(float(v) for v in ridge_cfg["direction_lps"]),
                height_mm=float(ridge_cfg["height_mm"]),
                thickness_mm=float(ridge_cfg["thickness_mm"]),
                angle_deg=float(ridge_cfg["angle_deg"]),
            )
            ridge_qc = _extract_closed_mask_surface_qc(ridge_res.graft_mask)
            ridge_vol = _safe_round(ridge_res.planned_volume_mm3, 4)
            ridge_euler = int(ridge_qc["euler"])
            ridge_si = int(ridge_qc["si"])
            ridge_ok = (
                ridge_vol is not None
                and ridge_vol > 0.0
                and bool(ridge_qc["is_closed_manifold"])
                and ridge_euler == 2
                and ridge_si == 0
            )

        truncated_sinus = bool(rbh_res.provenance.get("truncated_sinus", False))
        has_cert_cell = bool(rbh_res.provenance.get("ray_has_certified_bone_cell", False))
        cert_span_mm = float(rbh_res.provenance.get("ray_certified_bone_span_mm", 0.0))

        # K11h strict certification: accept either direct K11h CERTIFIED lower bound, or
        # non-truncated sinus with certified 8-corner interior bone cell PLUS explicit
        # clinician-confirmed manual_rbh_mm (validated non-AI actor, consistent with mask span).
        manual_rbh_val: Optional[float] = None
        effective_rbh_status = "UNKNOWN"
        if (
            not truncated_sinus
            and rbh_res.rbh_lower_bound_mm is not None
            and lift_res.rbh_status == "CERTIFIED"
            and lift_res.rbh_lower_bound_mm is not None
        ):
            effective_rbh_status = "CERTIFIED"
        elif (
            not truncated_sinus
            and has_cert_cell
            and cert_span_mm > 0.0
            and "manual_rbh_mm" in manifest
            and manifest["manual_rbh_mm"] is not None
        ):
            raw_m = manifest["manual_rbh_mm"]
            if isinstance(raw_m, bool) or not isinstance(raw_m, (int, float)) or not math.isfinite(float(raw_m)) or float(raw_m) <= 0.0:
                raise ValueError("INVALID_MANUAL_RBH")
            reviewer = manifest.get("rbh_confirmed_by")
            _validate_reviewer(reviewer, err_cls=ValueError)
            m_val = float(raw_m)
            hi_consistent = float(rbh_res.rbh_mm) + 2.0 * float(rbh_res.discretization_mm) + 1e-6
            if cert_span_mm - 1e-6 <= m_val <= hi_consistent:
                manual_rbh_val = m_val
                effective_rbh_status = "CLINICIAN_CONFIRMED"

        rbh_ok = effective_rbh_status in ("CERTIFIED", "CLINICIAN_CONFIRMED")
        lift_ok = (
            rbh_ok
            and lift_res.not_a_biological_prediction is True
            and float(lift_res.planned_volume_mm3) > 0.0
            and bool(lift_mesh_qc["is_closed_manifold"])
            and int(lift_mesh_qc["euler"]) == 2
            and int(lift_mesh_qc["si"]) == 0
        )

        ready = lift_ok and ridge_ok
        reason = "OK" if ready else ("RBH_UNKNOWN" if not rbh_ok else "SINUS_GEOMETRY_QC_FAILED")
        return {
            "group": "B",
            "feature_ids": list(meta["feature_ids"]),
            "status": "READY_FOR_L6" if ready else "INVALID_DATA",
            "reason_code": reason,
            "metrics": {
                "rbh_mm": _safe_round(rbh_res.rbh_mm, 4),
                "rbh_lower_bound_mm": _safe_round(rbh_res.rbh_lower_bound_mm, 4),
                "ray_certified_bone_span_mm": _safe_round(cert_span_mm, 4),
                "ray_has_certified_bone_cell": has_cert_cell,
                "manual_rbh_mm": _safe_round(manual_rbh_val, 4),
                "k11h_rbh_status": str(lift_res.rbh_status),
                "rbh_status": effective_rbh_status,
                "volume_mm3": _safe_round(lift_res.planned_volume_mm3, 4),
                "euler": int(lift_mesh_qc["euler"]),
                "si": int(lift_mesh_qc["si"]),
                "closed_manifold": bool(lift_mesh_qc["is_closed_manifold"]),
                "ridge_graft_checked": ridge_checked,
                "ridge_graft_volume_mm3": ridge_vol,
                "ridge_graft_euler": ridge_euler,
                "ridge_graft_si": ridge_si,
                "not_a_biological_prediction": bool(lift_res.not_a_biological_prediction),
            },
        }
    except Exception as exc:
        return {
            "group": "B",
            "feature_ids": list(meta["feature_ids"]),
            "status": "INVALID_DATA",
            "reason_code": f"SINUS_EVAL_ERROR:{type(exc).__name__}",
            "metrics": {},
        }


_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_IS_JUNCTION = getattr(os.path, "isjunction", None)


def _is_reparse_or_symlink(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        if callable(_IS_JUNCTION) and _IS_JUNCTION(path):
            return True
        st = path.lstat()
        attrs = getattr(st, "st_file_attributes", 0)
        if isinstance(attrs, int) and (attrs & _FILE_ATTRIBUTE_REPARSE_POINT):
            return True
        if getattr(st, "st_reparse_tag", 0):
            return True
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    return False


def _safe_child_path(base_dir: Path, rel_name: str, *, label: str) -> Path:
    """Resolve *rel_name* strictly inside *base_dir*, blocking traversal, absolute paths, ADS, and symlinks."""
    if not isinstance(rel_name, str) or not rel_name.strip() or rel_name != rel_name.strip():
        raise ValueError(f"UNSAFE_PATH:{label}")
    if "\x00" in rel_name or ":" in rel_name or rel_name.startswith(("/", "\\")):
        raise ValueError(f"UNSAFE_PATH:{label}")
    raw_tokens = rel_name.replace("\\", "/").split("/")
    if ".." in raw_tokens:
        raise ValueError(f"UNSAFE_PATH:{label}")
    norm_tokens = [tok for tok in raw_tokens if tok not in ("", ".")]
    if not norm_tokens:
        raise ValueError(f"UNSAFE_PATH:{label}")
    rel_path = Path(*norm_tokens)
    if rel_path.is_absolute() or rel_path.drive or rel_path.anchor or ".." in rel_path.parts:
        raise ValueError(f"UNSAFE_PATH:{label}")
    if _is_reparse_or_symlink(base_dir):
        raise ValueError(f"UNSAFE_SYMLINK:{label}")
    base_resolved = base_dir.resolve()
    cur = base_resolved
    for part in rel_path.parts:
        cur = cur / part
        if _is_reparse_or_symlink(cur):
            raise ValueError(f"UNSAFE_SYMLINK:{label}")
    resolved = cur.resolve()
    if base_resolved not in resolved.parents:
        raise ValueError(f"PATH_TRAVERSAL:{label}")
    return resolved


def _find_mesh_in_dir(folder: Path, stem: str, explicit_name: Optional[str] = None) -> Optional[Path]:
    if explicit_name is not None:
        if not isinstance(explicit_name, str) or not explicit_name.strip():
            raise ValueError("UNSAFE_PATH:explicit_mesh")
        cand = _safe_child_path(folder, explicit_name, label="explicit_mesh")
        return cand if cand.is_file() else None
    for ext in (".stl", ".ply", ".obj", ".npz"):
        cand = _safe_child_path(folder, f"{stem}{ext}", label=f"{stem}{ext}")
        if cand.is_file():
            return cand
    return None


def _rigid_matrix_metrics(mat: Any) -> Tuple[bool, Optional[float], Optional[float]]:
    import numpy as np

    from ivn import frames

    try:
        m = np.asarray(mat, dtype=np.float64)
        frames.assert_rigid(m)
        rot = m[:3, :3]
        det = float(np.linalg.det(rot))
        ortho = float(np.linalg.norm(rot.T @ rot - np.eye(3)))
        return True, _safe_round(det, 12), _safe_round(ortho, 12)
    except Exception:
        return False, None, None


def evaluate_group_c_bite_scanbody(bite_dir: Optional[Path]) -> Dict[str, Any]:
    """Group C (BSP-M4-05): Verify SHOT352 SE(3) invariance + ``external_bite_scan_qc``."""
    meta = GROUP_META["C_bite_scanbody"]
    if bite_dir is None:
        return {
            "group": "C",
            "feature_ids": list(meta["feature_ids"]),
            "status": "MISSING_DATA",
            "reason_code": "BITE_SCANBODY_DIR_NOT_PROVIDED",
            "metrics": {},
        }

    folder = Path(bite_dir)
    if _is_reparse_or_symlink(folder):
        return {
            "group": "C",
            "feature_ids": list(meta["feature_ids"]),
            "status": "INVALID_DATA",
            "reason_code": "BITE_SCANBODY_EVAL_ERROR:ValueError",
            "metrics": {},
        }
    if not folder.is_dir():
        return {
            "group": "C",
            "feature_ids": list(meta["feature_ids"]),
            "status": "MISSING_DATA",
            "reason_code": "BITE_SCANBODY_DIR_NOT_FOUND",
            "metrics": {},
        }

    try:
        cfg: Dict[str, Any] = {}
        meta_path = _safe_child_path(folder, "meta.json", label="bite_meta")
        if meta_path.is_file():
            cfg = _read_strict_json(meta_path)

        primary_path = _find_mesh_in_dir(folder, "primary", cfg.get("primary_mesh"))
        scanbody_path = _find_mesh_in_dir(folder, "scanbody", cfg.get("scanbody_mesh"))
        antagonist_path = _find_mesh_in_dir(folder, "antagonist", cfg.get("antagonist_mesh"))
        bite_path = _find_mesh_in_dir(folder, "bite", cfg.get("bite_mesh"))

        if primary_path is None or (scanbody_path is None and (antagonist_path is None or bite_path is None)):
            return {
                "group": "C",
                "feature_ids": list(meta["feature_ids"]),
                "status": "MISSING_DATA",
                "reason_code": "BITE_OR_SCANBODY_MESHES_INCOMPLETE",
                "metrics": {},
            }

        import numpy as np
        from scipy.spatial.transform import Rotation

        from ImplantVNLib.logic import reg_step
        from ImplantVNLib.logic.demo_case import MeshData
        from ivn import frames, reg, reg_auto

        prim_v, prim_f = _load_mesh_any(primary_path)
        pathway = str(cfg.get("pathway", "mandible"))
        if pathway not in ("mandible", "maxilla"):
            raise ValueError("INVALID_PATHWAY")

        if "pose_ios_to_cbct" in cfg:
            pose = np.asarray(cfg["pose_ios_to_cbct"], dtype=np.float64)
        else:
            pose = np.eye(4, dtype=np.float64)
        frames.assert_rigid(pose)

        reg_preset = reg_step.load_registration_preset()
        bite_preset = reg_step.load_bite_preset()
        bundle = SimpleNamespace(meshes=[MeshData("primary_ios", prim_v, prim_f)], pathway=pathway)

        # 1. Intrinsic SE(3)-invariant SHOT352 check on scanbody (or primary if bite-only).
        if scanbody_path is not None:
            sb_v, sb_f = _load_mesh_any(scanbody_path)
            shot_v, shot_f = sb_v, sb_f
        else:
            sb_v = sb_f = None
            shot_v, shot_f = prim_v, prim_f

        # Derive support radius from preset & mesh mean edge (same formula as external_bite_scan_qc).
        _, step_b = reg._scanbody_source_edges(shot_v, shot_f)
        mean_edge = float(step_b) / float(np.float32(0.6))
        support_rad = float(
            cfg.get(
                "support_radius_mm",
                max(
                    float(bite_preset.scanbody_support_radius_min_mm),
                    float(bite_preset.scanbody_support_radius_edge_factor) * mean_edge,
                ),
            )
        )
        # Subsample keypoints deterministically when mesh is large to stay fast (<2s).
        n_verts = len(shot_v)
        max_kp = int(cfg.get("shot352_max_keypoints", 256))
        if n_verts > max_kp:
            kp_idx = np.linspace(0, n_verts - 1, max_kp, dtype=np.int64)
        else:
            kp_idx = None

        shot0 = reg_auto.compute_shot352(shot_v, faces=shot_f, support_radius_mm=support_rad, keypoint_indices=kp_idx)
        valid0 = np.isfinite(shot0).all(axis=1)
        n_valid = int(valid0.sum())
        if n_valid < 4:
            raise ValueError("SHOT352_INSUFFICIENT_VALID_DESCRIPTORS")

        rot_test = Rotation.from_euler("xyz", [35.0, -48.0, 112.0], degrees=True).as_matrix()
        shift_test = np.array([120.0, -90.0, 75.0], dtype=np.float64)
        shot_v_rot = shot_v @ rot_test.T + shift_test
        shot1 = reg_auto.compute_shot352(shot_v_rot, faces=shot_f, support_radius_mm=support_rad, keypoint_indices=kp_idx)
        valid1 = np.isfinite(shot1).all(axis=1)
        if not np.array_equal(valid0, valid1):
            raise ValueError("SHOT352_VALIDITY_NOT_SE3_INVARIANT")
        shot_se3_err = float(np.max(np.abs(shot1[valid0, :352] - shot0[valid0, :352])))
        lrf0 = shot0[valid0, 352:].reshape(-1, 3, 3)
        lrf_det_err = float(np.max(np.abs(np.linalg.det(lrf0) - 1.0)))

        # 2. Run external_bite_scan_qc for scanbody and/or bite.
        scanbody_rms: Optional[float] = None
        upper_rms: Optional[float] = None
        lower_rms: Optional[float] = None
        rigid_checks: List[Tuple[bool, Optional[float], Optional[float]]] = []
        qc_errors: List[str] = []
        modes_run: List[str] = []

        if sb_v is not None and sb_f is not None:
            modes_run.append("scanbody")
            sb_qc = reg_step.external_bite_scan_qc(
                bundle,
                0,
                reference_mesh=(sb_v, sb_f),
                scanbody=True,
                pose=pose,
                preset=reg_preset,
                bite_preset=bite_preset,
                reference_name="external_scanbody",
            )
            if bool(sb_qc.reason) or sb_qc.scanbody_transform_lps is None:
                qc_errors.append("SCANBODY_QC_FAILED")
            else:
                scanbody_rms = _safe_round(sb_qc.scanbody_rms_mm, 6)
                rigid_checks.append(_rigid_matrix_metrics(sb_qc.scanbody_transform_lps))

        if antagonist_path is not None and bite_path is not None:
            modes_run.append("bite")
            ant_v, ant_f = _load_mesh_any(antagonist_path)
            bt_v, bt_f = _load_mesh_any(bite_path)
            bt_qc = reg_step.external_bite_scan_qc(
                bundle,
                0,
                reference_mesh=(ant_v, ant_f),
                bite_mesh=(bt_v, bt_f),
                scanbody=False,
                pose=pose,
                preset=reg_preset,
                bite_preset=bite_preset,
                reference_name="external_antagonist",
                bite_name="external_bite",
            )
            if bool(bt_qc.reason) or bt_qc.antagonist_transform_lps is None or bt_qc.bite_transform_lps is None:
                qc_errors.append("BITE_QC_FAILED")
            else:
                upper_rms = _safe_round(bt_qc.upper_rms_mm, 6)
                lower_rms = _safe_round(bt_qc.lower_rms_mm, 6)
                rigid_checks.append(_rigid_matrix_metrics(bt_qc.antagonist_transform_lps))
                rigid_checks.append(_rigid_matrix_metrics(bt_qc.bite_transform_lps))

        rms_values = [x for x in (scanbody_rms, upper_rms, lower_rms) if x is not None]
        se3_all_ok = (
            bool(rigid_checks)
            and all(item[0] for item in rigid_checks)
            and shot_se3_err <= 1e-6
            and lrf_det_err <= 1e-9
        )
        ready = (not qc_errors) and se3_all_ok and bool(rms_values)
        max_ortho = max((item[2] for item in rigid_checks if item[2] is not None), default=None)
        det_val = rigid_checks[0][1] if rigid_checks else None
        mode_str = "both" if len(modes_run) == 2 else (modes_run[0] if modes_run else "none")

        return {
            "group": "C",
            "feature_ids": list(meta["feature_ids"]),
            "status": "READY_FOR_L6" if ready else "INVALID_DATA",
            "reason_code": "OK" if ready else (qc_errors[0] if qc_errors else "SE3_OR_RMS_CHECK_FAILED"),
            "metrics": {
                "mode": mode_str,
                "shot352_valid_vertices": n_valid,
                "shot352_se3_max_err": _safe_round(shot_se3_err, 12),
                "shot352_lrf_det_max_err": _safe_round(lrf_det_err, 12),
                "se3_rigid_ok": se3_all_ok,
                "transform_det": det_val,
                "transform_ortho_err": max_ortho,
                "scanbody_rms_mm": scanbody_rms,
                "upper_rms_mm": upper_rms,
                "lower_rms_mm": lower_rms,
                "rms_mm": _safe_round(max(rms_values), 6) if rms_values else None,
            },
        }
    except Exception as exc:
        return {
            "group": "C",
            "feature_ids": list(meta["feature_ids"]),
            "status": "INVALID_DATA",
            "reason_code": f"BITE_SCANBODY_EVAL_ERROR:{type(exc).__name__}",
            "metrics": {},
        }


def _resolve_margin_points_path(prep_mesh_path: Path, explicit: Optional[Path]) -> Optional[Path]:
    if _is_reparse_or_symlink(prep_mesh_path):
        raise ValueError("UNSAFE_SYMLINK:prep_tooth_mesh")
    base_dir = prep_mesh_path.parent
    if _is_reparse_or_symlink(base_dir):
        raise ValueError("UNSAFE_SYMLINK:prep_tooth_dir")
    if explicit is not None:
        exp_path = Path(explicit)
        if _is_reparse_or_symlink(exp_path) or _is_reparse_or_symlink(exp_path.parent):
            raise ValueError("UNSAFE_SYMLINK:margin_points")
        return exp_path if exp_path.is_file() else None
    for rel_name in (
        f"{prep_mesh_path.stem}_margin.json",
        "margin_points.json",
        f"{prep_mesh_path.stem}_margin.npz",
    ):
        cand = _safe_child_path(base_dir, rel_name, label=rel_name)
        if cand.is_file():
            return cand
    return None


def _load_margin_points_and_params(path: Path) -> Tuple[Any, Dict[str, Any]]:
    import numpy as np

    if path.suffix.lower() == ".npz":
        with np.load(str(path), allow_pickle=False) as z:
            key = "control_points_lps" if "control_points_lps" in z else "points"
            if key not in z:
                raise ValueError("MARGIN_NPZ_MISSING_POINTS")
            pts = np.asarray(z[key], dtype=np.float64)
        return pts, {}

    parsed = _read_strict_json(path, allow_list=True)
    if isinstance(parsed, list):
        return np.asarray(parsed, dtype=np.float64), {}
    if isinstance(parsed, dict):
        raw_pts = parsed.get("control_points_lps")
        if raw_pts is None:
            raw_pts = parsed.get("points")
        if raw_pts is None:
            raise ValueError("MARGIN_JSON_MISSING_POINTS")
        params_override = parsed.get("crown_bottom_params")
        if not isinstance(params_override, dict):
            params_override = {}
        return np.asarray(raw_pts, dtype=np.float64), params_override
    raise ValueError("MARGIN_JSON_INVALID_ROOT")


def evaluate_group_d_prep_tooth(
    prep_mesh_path: Optional[Path],
    margin_points_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Group D (BSP-M7-02, BSP-M7-03): Snap geodesic margin + assess steep surface + build crown_bottom."""
    meta = GROUP_META["D_prep_tooth_margin"]
    if prep_mesh_path is None:
        return {
            "group": "D",
            "feature_ids": list(meta["feature_ids"]),
            "status": "MISSING_DATA",
            "reason_code": "PREP_TOOTH_MESH_NOT_PROVIDED",
            "metrics": {},
        }

    mp = Path(prep_mesh_path)
    if _is_reparse_or_symlink(mp) or _is_reparse_or_symlink(mp.parent):
        return {
            "group": "D",
            "feature_ids": list(meta["feature_ids"]),
            "status": "INVALID_DATA",
            "reason_code": "PREP_TOOTH_EVAL_ERROR:ValueError",
            "metrics": {},
        }
    if not mp.is_file():
        return {
            "group": "D",
            "feature_ids": list(meta["feature_ids"]),
            "status": "MISSING_DATA",
            "reason_code": "PREP_TOOTH_MESH_NOT_FOUND",
            "metrics": {},
        }

    try:
        resolved_margin = _resolve_margin_points_path(mp, margin_points_path)
        if resolved_margin is None:
            return {
                "group": "D",
                "feature_ids": list(meta["feature_ids"]),
                "status": "MISSING_DATA",
                "reason_code": "MARGIN_POINTS_NOT_FOUND",
                "metrics": {},
            }

        import numpy as np

        from ivn.crown_bottom import (
            CrownBottomParams,
            assess_steep_surface,
            build_crown_bottom,
            snap_margin_curve_geodesic,
        )
        from ivn.mesh_ops import mesh_topology_report
        from ivn.mesh_selfint import self_intersections

        verts, faces = _load_mesh_any(mp)
        ctrl_pts, overrides = _load_margin_points_and_params(resolved_margin)

        snap = snap_margin_curve_geodesic(
            verts,
            faces,
            ctrl_pts,
            max_control_distance_mm=float(overrides.get("max_control_distance_mm", 5.0)),
        )

        # Estimate local edge scale near the margin so benchmark parameters adapt cleanly
        # without being skewed by distant base cap triangles or embedding clinical defaults.
        from scipy.spatial import cKDTree

        margin_pts = verts[snap.vertex_ids]
        dists_to_margin, _ = cKDTree(margin_pts).query(verts)
        local_v_mask = dists_to_margin <= 1.2
        local_f_mask = local_v_mask[faces[:, 0]] & local_v_mask[faces[:, 1]] & local_v_mask[faces[:, 2]]
        ref_faces = faces[local_f_mask] if np.any(local_f_mask) else faces
        e0 = np.linalg.norm(verts[ref_faces[:, 1]] - verts[ref_faces[:, 0]], axis=1)
        e1 = np.linalg.norm(verts[ref_faces[:, 2]] - verts[ref_faces[:, 1]], axis=1)
        e2 = np.linalg.norm(verts[ref_faces[:, 0]] - verts[ref_faces[:, 2]], axis=1)
        local_max_edge = float(max(e0.max(), e1.max(), e2.max()))

        no_cement_gap = float(overrides.get("no_cement_gap_mm", max(0.8, 1.15 * local_max_edge)))
        transition_len = float(overrides.get("transition_len_mm", max(1.0, 1.15 * local_max_edge)))
        cement_spacer = float(overrides.get("cement_spacer_mm", 0.20))
        spacing = float(overrides.get("spacing_mm", 0.15))
        gap_tol = float(overrides.get("gap_tol_mm", min(0.08, 0.45 * cement_spacer)))
        profile = str(overrides.get("profile", "dentcraft_smoothstep"))
        bias_c = overrides.get("bias_c", -0.28) if profile == "bsr_rational" else None

        steep = assess_steep_surface(
            verts,
            faces,
            snap.vertex_ids,
            cutoff_mm=no_cement_gap + transition_len,
            steep_dihedral_deg=float(overrides.get("steep_dihedral_warning_deg", 45.0)),
        )

        params = CrownBottomParams(
            cement_spacer_mm=cement_spacer,
            no_cement_gap_mm=no_cement_gap,
            transition_len_mm=transition_len,
            profile=profile,
            bias_c=bias_c,
            spacing_mm=spacing,
            geodesic_method="dijkstra_ks",
            gap_tol_mm=gap_tol,
            max_grid_to_gap_ratio=float(overrides.get("max_grid_to_gap_ratio", 1.5)),
            n_monotone_bins=int(overrides.get("n_monotone_bins", 3)),
            max_penetration_mm=float(overrides.get("max_penetration_mm", 0.08)),
            max_edge_to_transition_ratio=float(overrides.get("max_edge_to_transition_ratio", 1.0)),
            max_concave_dihedral_deg=float(overrides.get("max_concave_dihedral_deg", 120.0)),
            min_margin_vertices=int(overrides.get("min_margin_vertices", 3)),
            min_margin_perimeter_mm=float(overrides.get("min_margin_perimeter_mm", 1.0)),
            steep_dihedral_warning_deg=float(overrides.get("steep_dihedral_warning_deg", 45.0)),
            fail_on_steep_surface=bool(overrides.get("fail_on_steep_surface", False)),
        )
        cb = build_crown_bottom(verts, faces, snap.vertex_ids, params)
        topo = mesh_topology_report(cb.vertices, cb.faces)
        si_count, _ = self_intersections(cb.vertices, cb.faces, check_patch=False)

        closed_ok = bool(topo.is_closed_manifold and topo.n_components == 1)
        ready = (
            closed_ok
            and int(topo.euler_characteristic) == 2
            and int(si_count) == 0
            and float(snap.total_length_mm) > 0.0
        )
        intaglio_ver = cb.verification.get("intaglio", {})
        return {
            "group": "D",
            "feature_ids": list(meta["feature_ids"]),
            "status": "READY_FOR_L6" if ready else "INVALID_DATA",
            "reason_code": "OK" if ready else "CROWN_BOTTOM_QC_FAILED",
            "metrics": {
                "margin_length_mm": _safe_round(snap.total_length_mm, 4),
                "margin_vertex_count": int(len(snap.vertex_ids)),
                "geodesic_method": str(snap.geodesic_method),
                "steep_deg": _safe_round(steep["max_dihedral_deg"], 4),
                "steep_surface_warning": bool(steep["steep_surface_warning"]),
                "n_steep_edges": int(steep["n_steep_edges"]),
                "intaglio_vertices": int(len(cb.vertices)),
                "intaglio_faces": int(len(cb.faces)),
                "euler": int(topo.euler_characteristic),
                "si": int(si_count),
                "closed_manifold": closed_ok,
                "max_gap_error_mm": _safe_round(intaglio_ver.get("max_abs_gap_error_mm"), 6),
            },
        }
    except Exception as exc:
        return {
            "group": "D",
            "feature_ids": list(meta["feature_ids"]),
            "status": "INVALID_DATA",
            "reason_code": f"PREP_TOOTH_EVAL_ERROR:{type(exc).__name__}",
            "metrics": {},
        }


def run_l6_data_readiness(
    *,
    real_cases_dir: Optional[Path] = None,
    catalog_path: Optional[Path] = None,
    kit_path: Optional[Path] = None,
    sinus_case_path: Optional[Path] = None,
    bite_scanbody_dir: Optional[Path] = None,
    prep_tooth_mesh_path: Optional[Path] = None,
    margin_points_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run all four L6 data readiness checks and assemble a fixed PHI-safe JSON report."""
    real_cases = inspect_real_cases(real_cases_dir)
    groups: Dict[str, Dict[str, Any]] = {
        "A_commercial_catalog": evaluate_group_a_catalog(catalog_path, kit_path=kit_path),
        "B_sinus_lift_graft": evaluate_group_b_sinus(sinus_case_path),
        "C_bite_scanbody": evaluate_group_c_bite_scanbody(bite_scanbody_dir),
        "D_prep_tooth_margin": evaluate_group_d_prep_tooth(prep_tooth_mesh_path, margin_points_path),
    }

    ready_groups = 0
    ready_feature_ids: List[str] = []
    missing_data_items: List[Dict[str, Any]] = []
    pending_data_feature_ids: List[str] = []

    for key, res in groups.items():
        meta = GROUP_META[key]
        if res["status"] == "READY_FOR_L6":
            ready_groups += 1
            ready_feature_ids.extend(res["feature_ids"])
        else:
            pending_data_feature_ids.extend(res["feature_ids"])
            missing_data_items.append({
                "group": meta["group_code"],
                "group_key": key,
                "feature_ids": list(meta["feature_ids"]),
                "status": res["status"],
                "reason_code": res["reason_code"],
                "required_cli_flag": meta["cli_flag"],
                "description": meta["description"],
            })

    all_data_groups_ready = ready_groups == len(groups)
    return {
        "schema": SCHEMA_VERSION,
        "research_only": True,
        "python_version": _safe_python_version(),
        "utf8_mode": bool(getattr(sys.flags, "utf8_mode", 0)),
        "current_l6": BASELINE_L6_COUNT,
        "total_features": TOTAL_BSP_FEATURES,
        "current_l6_ratio": f"{BASELINE_L6_COUNT}/{TOTAL_BSP_FEATURES}",
        "l7_count": L7_COUNT,
        "potential_l6_after_verified_data": BASELINE_L6_COUNT + len(ready_feature_ids),
        "unlockable_data_groups_ready": ready_groups,
        "unlockable_data_groups_total": len(groups),
        "all_data_groups_ready": all_data_groups_ready,
        "ready_feature_ids": ready_feature_ids,
        "pending_data_feature_ids": pending_data_feature_ids,
        "gpu_workstation_pending_ids": list(GPU_WORKSTATION_PENDING_IDS),
        "real_cases": real_cases,
        "groups": groups,
        "missing_data_items": missing_data_items,
    }


def format_report_text(report: Dict[str, Any]) -> str:
    """Format a concise PHI-safe text summary table."""
    lines = [
        "DIBIX Studio (ImplantVN) — 35/35 L6 Data Readiness Harness (RESEARCH ONLY)",
        f"Baseline L6: {report['current_l6_ratio']} | L7: {report['l7_count']}/{report['total_features']} | "
        f"Data groups ready: {report['unlockable_data_groups_ready']}/{report['unlockable_data_groups_total']} | "
        f"Python {report['python_version']} (UTF-8={report['utf8_mode']})",
        "-" * 76,
    ]
    for key, grp in report["groups"].items():
        ids = ",".join(grp["feature_ids"])
        lines.append(
            f"  [{grp['status']:12s}] Group {grp['group']} ({ids:19s}) reason={grp['reason_code']}"
        )
    lines.append(
        "  [GPU_PENDING ] Windows RTX nnU-Net Dataset112: "
        + ", ".join(report["gpu_workstation_pending_ids"])
    )
    lines.append("-" * 76)
    rc = report["real_cases"]
    rl = rc["cases"]["real_lower"]
    ru = rc["cases"]["real_upper"]
    lines.append(
        f"  real_cases available={rc['available']} layout={rc['layout']} "
        f"(real_lower={rl.get('present')}, real_upper={ru.get('present')})"
    )
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="check_l6_data_readiness.py",
        description="1-command 35/35 L6 Data Readiness & Quantitative Benchmark Harness (PHI-safe, headless).",
    )
    parser.add_argument("--json", action="store_true", help="Emit PHI-safe JSON report.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 2 if any of the 4 L6 data groups is MISSING_DATA or INVALID_DATA.",
    )
    parser.add_argument("--real-cases-dir", type=Path, default=None, help="Directory with real_lower/real_upper bundles or raw cases.")
    parser.add_argument("--catalog", type=Path, default=None, help="Commercial catalog JSON for Group A (BSP-M5-01).")
    parser.add_argument("--kit", type=Path, default=None, help="Optional separate commercial drill kit JSON for Group A.")
    parser.add_argument("--sinus-case", type=Path, default=None, help="Sinus case folder or manifest JSON for Group B (BSP-M3-05, BSP-M5-05).")
    parser.add_argument("--bite-scanbody-dir", type=Path, default=None, help="Folder with bite/scanbody meshes for Group C (BSP-M4-05).")
    parser.add_argument("--prep-tooth-mesh", type=Path, default=None, help="Closed prepared tooth mesh for Group D (BSP-M7-02, BSP-M7-03).")
    parser.add_argument("--margin-points", type=Path, default=None, help="Optional margin control points JSON/NPZ for Group D.")
    parser.add_argument(
        "--generate-catalog-template",
        type=Path,
        default=None,
        help="Generate non-clinical commercial catalog + drill kit JSON templates into target directory and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.generate_catalog_template is not None:
        from ivn.catalog import CatalogError, generate_commercial_catalog_template

        try:
            created = generate_commercial_catalog_template(args.generate_catalog_template)
        except CatalogError:
            payload = {
                "schema": SCHEMA_VERSION,
                "template_generated": False,
                "reason_code": "TEMPLATE_GENERATION_FAILED",
            }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print("FAIL: Cannot generate commercial catalog templates (target exists or invalid).")
            return 1
        payload = {
            "schema": SCHEMA_VERSION,
            "template_generated": True,
            "files": sorted(p.name for p in created.values()),
            "clinic_unlock_allowed": False,
        }
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print("OK: Generated non-clinical commercial catalog templates:", ", ".join(payload["files"]))
        return 0

    report = run_l6_data_readiness(
        real_cases_dir=args.real_cases_dir,
        catalog_path=args.catalog,
        kit_path=args.kit,
        sinus_case_path=args.sinus_case,
        bite_scanbody_dir=args.bite_scanbody_dir,
        prep_tooth_mesh_path=args.prep_tooth_mesh,
        margin_points_path=args.margin_points,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(format_report_text(report))

    if args.strict and not report["all_data_groups_ready"]:
        return 2
    return 0


if __name__ == "__main__":
    try:
        reexec_code = _ensure_utf8_mode()
        if reexec_code is not None:
            raise SystemExit(reexec_code)
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        print("L6 data readiness harness failed unexpectedly.", file=sys.stderr)
        raise SystemExit(1)

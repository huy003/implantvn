"""RESEARCH ONLY benchmark for the local demo bundles and an in-memory phantom.

Run ``python scripts/bench_a11_19_oss_eval.py --research-only`` for the two
real demo keys. See K27 for the optional registered inputs and reference masks.
The report contains aggregate values and fixed case aliases only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivn.bone_audit import (  # noqa: E402
    BoneAuditError, SocketAuditConfig, audit_extraction_socket, audit_sinus_fov, inward_boundary_error,
)
from ivn.crown import CrownError  # noqa: E402
from ivn.crown_eval import CrownEvalConfig, evaluate_crown_contacts, margin_seal_gap_mm  # noqa: E402
from ivn.crown_tibase import CrownTiBaseError, build_crown_on_tibase, load_crown_tibase_params  # noqa: E402
from ivn.geom.grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine  # noqa: E402

CASE_KEYS = ("real_lower", "real_upper")
STRUCTURES = ("mandible", "maxilla_skull", "lower_teeth", "upper_teeth", "mandibular_canal",
              "maxillary_sinus", "sinus_left", "sinus_right")
SINUS_STRUCTURES = ("maxillary_sinus", "sinus_left", "sinus_right")
# Experimental benchmark settings. The audit modules require caller-supplied settings.
CROWN_CONFIG = CrownEvalConfig(
    occlusal_band_mm=(-0.10, 0.25), proximal_band_mm=(-0.10, 0.25), occlusal_region_max_gap_mm=0.8,
    cluster_radius_mm=0.45, cluster_min_samples=3, max_penetration_mm=0.4, max_margin_gap_mm=0.3,
    min_wall_mm=0.5, surface_sample_count=1024,
)
SOCKET_CONFIG = SocketAuditConfig(
    probe_radius_mm=3.0, search_depth_mm=9.0, sample_step_mm=0.5, min_bone_run_mm=2.0,
    cortical_cap_depth_mm=1.0, min_capped_fraction=0.9, min_center_recess_mm=2.0, peripheral_inner_radius_mm=2.0,
)
TIBASE_GAP_MM = 0.05
CERVICAL_BAND_MM = 1.0


def _unknown(reason):
    return {"status": "UNKNOWN", "reason": reason}


def _verified_file(folder, name, hashes):
    path = folder / name
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("bundle entry escapes its case directory")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if hashes.get(name) != digest.hexdigest():
        raise ValueError("bundle integrity check failed")
    return path


def _mesh(inputs, prefix):
    return inputs[f"{prefix}_vertices_lps"], inputs[f"{prefix}_faces"]


def _contact_summary(audit):
    return {
        "n_contact_samples": audit.contact_samples,
        "n_clusters": len(audit.clusters),
        "cluster_sizes": [cluster.sample_count for cluster in audit.clusters],
        "n_noise_samples": audit.noise_samples,
        "max_penetration_mm": audit.max_penetration_mm,
        "deep_penetration": audit.deep_penetration,
    }


def _crown_audit(inputs):
    if "crown_vertices_lps" not in inputs:
        return _unknown("crown placement and Ti-base inputs unavailable")
    params = load_crown_tibase_params(gap_mm=TIBASE_GAP_MM, backend="sdf", screw_channel_enabled=False)
    try:
        axis = inputs["tibase_axis_lps"]
        crown = build_crown_on_tibase(
            *_mesh(inputs, "crown"), *_mesh(inputs, "tibase"), axis_lps=axis,
            axis_origin_lps=inputs["tibase_origin_lps"], params=params,
        )
    except (CrownTiBaseError, KeyError, TypeError, ValueError):
        return _unknown("unable to build crown on Ti-base from the prepared placement")
    wall = crown.verification.get("min_wall_mm")
    result = {
        "status": "ESTIMATED", "face_count": len(crown.faces),
        "builder_wall_mm": wall, "wall_below_minimum": None if wall is None else wall < CROWN_CONFIG.min_wall_mm,
    }
    try:
        neighbors = {name: _mesh(inputs, name) for name in ("mesial", "distal") if f"{name}_vertices_lps" in inputs}
        contact = evaluate_crown_contacts(crown, _mesh(inputs, "opposing"), neighbors,
                                          config=CROWN_CONFIG, seed=19)
        result["contact"] = {
            "occlusal_contact_ratio": contact.occlusal_contact_ratio,
            "occlusal_region_samples": contact.occlusal_region_samples,
            "opposing": _contact_summary(contact.opposing),
            "adjacent": {name: _contact_summary(audit) for name, audit in contact.adjacent.items()},
        }
    except (CrownError, KeyError, TypeError, ValueError):
        result["contact"] = _unknown("registered closed contact meshes or measurable occlusal region unavailable")
    try:
        reference = inputs["reference_margin_lps"]
        axis = axis / np.linalg.norm(axis)
        projection = crown.vertices_lps @ axis
        levels = reference @ axis
        use = np.all((projection[crown.faces] >= levels.min() - CERVICAL_BAND_MM)
                     & (projection[crown.faces] <= levels.max() + CERVICAL_BAND_MM), axis=1)
        result["margin"] = asdict(margin_seal_gap_mm(reference, (crown.vertices_lps, crown.faces[use]), config=CROWN_CONFIG))
    except (CrownError, KeyError, TypeError, ValueError):
        result["margin"] = _unknown("reference finish line or generated cervical surface unavailable")
    return result


def _bone_audits(seg, extra, affine, shape, jaw):
    def label(source, key):
        mask = LabelMap(source[key], affine)
        if mask.shape != shape:
            raise BoneAuditError("mask does not match the acquisition grid")
        return mask

    result = {"segmentation": {}, "inward": {}, "sinus_fov": {}}
    for name in STRUCTURES:
        key = f"mask__{name}"
        source = seg if key in seg else extra
        if key not in source:
            if name in SINUS_STRUCTURES:
                result["sinus_fov"][name] = _unknown("sinus mask unavailable")
            continue
        try:
            mask = label(source, key)
        except GeometryError:
            result["segmentation"][name] = _unknown("invalid mask grid")
            continue
        result["segmentation"][name] = int(np.count_nonzero(mask.data))
        if name in SINUS_STRUCTURES:
            try:
                fov = audit_sinus_fov(mask)
                result["sinus_fov"][name] = {"status": "FOV_TRUNCATED" if fov.truncated else "NO_FOV_CONTACT",
                                              "touched_faces": fov.touched_faces}
            except BoneAuditError:
                result["sinus_fov"][name] = _unknown("empty sinus mask")
        reference_key = f"ref__{name}"
        result["inward"][name] = _unknown("independent reference unavailable")
        if reference_key in extra:
            try:
                result["inward"][name] = asdict(inward_boundary_error(label(extra, reference_key), mask))
            except GeometryError:
                result["inward"][name] = _unknown("invalid, empty or FOV-clipped comparison mask")

    try:
        cortical_key = "mask__cortical_bone"
        cortex = label(seg if cortical_key in seg else extra, cortical_key)
        result["socket"] = asdict(audit_extraction_socket(
            label(seg, f"mask__{jaw}"), cortex, site_lps=extra["socket_site_lps"],
            apical_axis_lps=extra["socket_apical_axis_lps"], config=SOCKET_CONFIG,
        ))
    except KeyError:
        result["socket"] = _unknown("registered socket site, bone or cortical evidence unavailable")
    except GeometryError:
        result["socket"] = _unknown("socket probe or mask grid insufficient")
    return result


def _case_report(folder, key):
    if folder.is_symlink():
        raise ValueError("expected a local case directory")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["sha256"]
    meta = json.loads(_verified_file(folder, "meta.json", hashes).read_text(encoding="utf-8"))
    if meta["case_key"] != key or meta["data_kind"] != "REAL_ANONYMIZED_CBCT":
        raise ValueError("unexpected bundle type")
    shape = tuple(meta["info"]["dims_kji"])
    with np.load(_verified_file(folder, "arrays.npz", hashes), allow_pickle=False) as arrays:
        affine = validate_voxel_affine(arrays["volume_affine_lps"])
    has_seg = (folder / "seg.npz").is_file() or "seg.npz" in hashes
    seg_source = np.load(_verified_file(folder, "seg.npz", hashes), allow_pickle=False) if has_seg else nullcontext({})
    supplemental = folder / "a11_19_inputs.npz"
    jaw = "mandible" if key == "real_lower" else "maxilla_skull"
    with seg_source as seg:
        if not supplemental.is_file():
            return {"bone": _bone_audits(seg, {}, affine, shape, jaw), "crown": _crown_audit({})}
        if not supplemental.resolve().is_relative_to(folder.resolve()):
            raise ValueError("supplemental inputs must be inside the case bundle")
        with np.load(supplemental, allow_pickle=False) as extra:
            if extra["frame"].item() != "CBCT_LPS":
                raise ValueError("unexpected supplemental frame")
            assert_affine_matches(extra["volume_affine_lps"], affine, "supplemental inputs")
            return {"bone": _bone_audits(seg, extra, affine, shape, jaw), "crown": _crown_audit(extra)}


def _synthetic_report():
    from ivn.crown_tibase import cylinder_mesh
    from scripts.bench_a11_06_tibase import uv_sphere

    inputs = {"tibase_axis_lps": np.array([0, 0, 1]), "tibase_origin_lps": np.zeros(3),
              "reference_margin_lps": np.array([[2, 0, 0], [0, 2, 0], [-2, 0, 0], [0, -2, 0]])}
    for key, mesh in (
        ("crown", uv_sphere(5, [0, 0, 2], 12, 24)),
        ("tibase", cylinder_mesh(2, 4, [0, 0, 2], [0, 0, 1], 32)),
        ("opposing", uv_sphere(2, [0, 0, 9.1], 10, 20)),
        ("mesial", uv_sphere(2, [7.1, 0, 2], 10, 20)),
    ):
        inputs[f"{key}_vertices_lps"], inputs[f"{key}_faces"] = mesh

    shape = (20, 17, 17)
    bone = np.zeros(shape, bool)
    bone[5:16, 2:15, 2:15] = True
    bone[5:8, 7:10, 7:10] = False
    cortex = np.zeros(shape, bool)
    cortex[5] = bone[5]
    sinus = np.zeros(shape, bool)
    sinus[:6, 3:8, 3:8] = True
    ref = np.zeros(shape, bool)
    ref[4:9, 6:11, 6:11] = True
    canal = ref.copy()
    canal[4] = False
    inputs.update(mask__sinus_left=sinus, mask__cortical_bone=cortex,
                  ref__mandibular_canal=ref, socket_site_lps=(8, 8, 3), socket_apical_axis_lps=(0, 0, 1))
    return {"bone": _bone_audits({"mask__mandible": bone, "mask__mandibular_canal": canal}, inputs, np.eye(4), shape,
                                 "mandible"), "crown": _crown_audit(inputs)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-only", action="store_true", required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--bundle-root", type=Path,
                        default=Path(os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", ROOT / "outputs" / "demo_bundles")))
    args = parser.parse_args(argv)
    if not args.synthetic and args.bundle_root.resolve().parts[-2:] != ("outputs", "demo_bundles"):
        parser.error("bundle root must be an outputs/demo_bundles directory")
    ok = True
    for key in (("synthetic",) if args.synthetic else CASE_KEYS):
        start = perf_counter()
        try:
            report = _synthetic_report() if args.synthetic else _case_report(args.bundle_root / key, key)
        except (OSError, EOFError, BadZipFile, KeyError, TypeError, ValueError, GeometryError):
            report = _unknown("bundle, manifest or grid unavailable or invalid")
            ok = False
        print(json.dumps({"label": "RESEARCH ONLY", "case": key, "seconds": round(perf_counter() - start, 3), **report},
                         ensure_ascii=False, allow_nan=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

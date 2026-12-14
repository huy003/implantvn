"""Run with PythonSlicer --real and IMPLANTVN_DEMO_BUNDLE_DIR.

Use the cached DentalSegmentator masks. The FDI suggestions and simulated
clicks next to the gap are estimates. Print aggregate diagnostics only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from threading import Event
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "slicer" / "ImplantVN"))
sys.path.insert(0, str(ROOT))

import ivn
from ImplantVNLib.logic import real_fdi, real_sample
from ImplantVNLib.logic.tooth_seg_step import ToothSegStep
from ivn import frames, guide_pipeline, sdf_vtk
from ivn.fdi_assign import tooth_neighbors
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.seg_runner import SegmentationCancelled
from ivn.tooth_isolate import ToothIsolationError


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _near_gap(mask, affine, jaw, missing):
    """Click the first two tooth cores toward the midline from the arch gap.

    Use the local maxima of the inscribed radius along the arch tangent.
    These clicks never create or edit the segmentation.
    """
    kji = np.argwhere(mask)
    points = frames.apply(affine, kji[:, ::-1])
    up = guide_pipeline.occlusal_axis(points, jaw)
    params = guide_pipeline.default_arch_site_params()
    site = guide_pipeline.find_arch_site(points, params, up)
    radial = site.center_lps - points.mean(axis=0)
    radial /= np.linalg.norm(radial)
    tangent = np.cross(up, radial) * np.sign(-site.theta_deg)
    delta = points - site.center_lps
    distance = delta @ tangent
    widths = real_fdi.MESIODISTAL_MM[jaw]
    in_band = ((np.abs(delta @ radial) <= params.band_half_width_mm)
               & (distance > 0) & (distance < site.gap_width_mm / 2 + 2 * max(widths)))
    selected = np.flatnonzero(in_band)
    _require(len(selected), "Empty gap flank")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)[::-1]
    # Include enough context to evaluate the EDT without an artificial cut.
    padding = np.ceil(max(widths) / spacing).astype(int)
    lo = np.maximum(0, kji[selected].min(axis=0) - padding)
    hi = kji[selected].max(axis=0) + padding + 1
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    depth = ndi.distance_transform_edt(mask[box], sampling=spacing)[tuple((kji[selected]-lo).T)]
    pitch = np.radians(params.bin_deg) * site.radius_mm
    bins = (distance[selected] / pitch).astype(int)
    profile = np.zeros(bins.max() + 1)
    np.maximum.at(profile, bins, depth)
    # Require an actual drop of at least one voxel between radius maxima.
    peaks, _ = find_peaks(profile, prominence=spacing.min())
    _require(len(peaks) >= 2, "Two adjacent cores are required")
    clicks = []
    for peak in peaks[:2]:
        group = selected[(bins == peak) & (depth == profile[peak])]
        clicks.append(group[np.argmin(np.linalg.norm(points[group] - points[group].mean(axis=0), axis=1))])
    neighbors, _ = tooth_neighbors(missing, system="FDI")
    target = next(n for n in neighbors if n % 10 < missing % 10)
    return target, points[clicks], up, site.gap_width_mm


def _check_pose_and_cancel(step, kwargs, tooth):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [135, 28, 77], degrees=True).as_matrix()
    pose[:3, 3] = [13., -7., 4.]
    frames.assert_rigid(pose)
    moved = step.submit(**dict(
        kwargs, affine_lps_mm=pose @ kwargs["affine_lps_mm"],
        seed_lps=frames.apply(pose, kwargs["seed_lps"]),
        occlusal_direction_lps=pose[:3, :3] @ kwargs["occlusal_direction_lps"])).result()
    _require(np.array_equal(tooth.mask.data, moved.mask.data), "Pose changed selected voxels")
    for name in ("apex_lps", "neck_lps", "crown_tip_lps", "vertices_lps"):
        expected = frames.apply(pose, getattr(tooth, name))
        np.testing.assert_allclose(np.atleast_2d(getattr(moved, name)), expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(moved.axis_lps, pose[:3, :3] @ tooth.axis_lps, atol=1e-10, rtol=0)
    np.testing.assert_allclose([moved.volume_mm3, moved.mesh_volume_mm3],
                               [tooth.volume_mm3, tooth.mesh_volume_mm3], atol=1e-9, rtol=0)
    del moved
    entered, release = Event(), Event()

    def late_runner(mask, **unused):
        entered.set()
        _require(release.wait(30), "Cancellation control timed out")
        return mask

    future = step.submit(**kwargs, runner_fn=late_runner)
    try:
        _require(entered.wait(30), "Runner did not start")
        step.set_context(kwargs["case_id"], tooth_neighbors(tooth.target_fdi, system="FDI")[0][0], tooth.jaw)
    finally:
        release.set()
    try:
        future.result()
    except SegmentationCancelled:
        _require(step.result is None, "Stale runner published")
    else:
        raise RuntimeError("Stale runner accepted")


def _run(step, key):
    _require((real_sample.real_bundle_dir(key) / "manifest.json").is_file(), "Missing demo bundle")
    bundle = real_sample.get_real_bundle(key)
    jaw = key.split("_")[1]
    mask, affine = bundle.masks[jaw + "_teeth"], bundle.volume_affine_lps
    missing = bundle.fdi_suggestion["suggested_fdi"]
    _require(missing is not None, "Missing FDI suggestion")
    target, seeds, up, gap = _near_gap(mask, affine, jaw, missing)
    labels = np.zeros(mask.shape, dtype=np.uint8)
    for code, name in enumerate(("maxilla_skull", "mandible", "upper_teeth", "lower_teeth",
                                 "mandibular_canal"), 1):
        labels[bundle.masks[name]] = code
    _require(np.array_equal(labels == (3 if jaw == "upper" else 4), mask), "Ambiguous tooth labels")
    kwargs = dict(case_id=key, target_fdi=target, jaw=jaw, labels=labels,
                  affine_lps_mm=affine, seed_lps=seeds, occlusal_direction_lps=up)
    start = time.perf_counter()
    tooth = step.submit(**kwargs).result()
    duration = time.perf_counter() - start
    metrics = step.measurements()
    _require(tooth is step.result and tooth.status == "ESTIMATED" and tooth.requires_doctor_confirmation
             and tooth.review_status == "draft_ai", "Review flags")
    qc = mesh_topology_report(tooth.vertices_lps, tooth.faces)
    _require(qc.is_closed_manifold and qc.n_components == 1 and qc.euler_characteristic == 2
             and qc.signed_volume > 0 and self_intersections(tooth.vertices_lps, tooth.faces, check_patch=True)[0] == 0,
             "Invalid LPS surface")
    _require(tooth.mesh_method == "flying_edges" and tooth.volume_mm3 > 0 and tooth.axis_lps @ up > 0
             and np.isclose(np.linalg.norm(tooth.axis_lps), 1.), "Invalid measurements")
    length = np.linalg.norm(tooth.crown_tip_lps - tooth.apex_lps)
    _require(tooth.neck_lps is not None and 0 < (tooth.neck_lps - tooth.apex_lps) @ tooth.axis_lps < length,
             "Missing or invalid cervical estimate")
    ijk = frames.apply(np.linalg.inv(affine), tooth.vertices_lps)
    box = ndi.find_objects(tooth.mask.data, max_label=1)[0]
    origin = np.array([s.start for s in box[::-1]])
    roi = tooth.mask.data[box].T
    inside = sdf_vtk.stencil_inside(ijk, tooth.faces, origin, 1., roi.shape)
    exterior = ndi.binary_fill_holes(roi, structure=ndi.generate_binary_structure(3, 3))
    void_mm3 = (inside.sum() - roi.sum()) * abs(np.linalg.det(affine[:3, :3]))
    _require(np.array_equal(inside, exterior) and np.all(mask[box].T[roi])
             and np.isclose(void_mm3, tooth.enclosed_void_mm3), "VTK exterior round trip")
    coords = np.rint(frames.apply(np.linalg.inv(affine), seeds)).astype(int)[:, ::-1]
    _require(tooth.mask.data[tuple(coords.T)].tolist() == [True, False], "Bad click membership")
    _check_pose_and_cancel(step, kwargs, tooth)
    background = frames.apply(affine, np.zeros(3))[0]
    _require(labels[0, 0, 0] == 0, "Background control is foreground")
    opposite = np.argwhere(labels == (3 if jaw == "lower" else 4))
    opposite_seed = frames.apply(affine, opposite[len(opposite)//2, ::-1])[0]
    for change in (dict(seed_lps=background), dict(seed_lps=opposite_seed),
                   dict(target_fdi=11 if jaw == "lower" else 31)):
        try:
            step.submit(**dict(kwargs, **change)).result()
        except ToothIsolationError:
            _require(step.result is None and step.measurements() is None, "Stale result")
        else:
            raise RuntimeError("Invalid seed or opposite jaw accepted")
    print(json.dumps(dict(case=key, suggested_gap_fdi=missing, gap_mm=gap, target_fdi=target,
                          status=metrics["status"], volume_mm3=metrics["volume_mm3"],
                          mesh_volume_mm3=metrics["mesh_volume_mm3"], axis_lps=metrics["axis_lps"],
                          enclosed_void_mm3=metrics["enclosed_void_mm3"],
                          axial_extent_mm=length, neck_method=tooth.neck_method,
                          apex_to_neck_mm=np.linalg.norm(tooth.neck_lps - tooth.apex_lps), mesh=tooth.mesh_method,
                          faces=qc.n_faces, components=qc.n_components, euler=qc.euler_characteristic,
                          intersections=tooth.self_intersections, stencil_match=True, seconds=duration,
                          background_blocked=True, wrong_jaw_blocked=True, pose_match=True,
                          late_runner_blocked=True), ensure_ascii=False, allow_nan=False),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", required=True)
    parser.parse_args()
    print(sys.version, ivn.__file__, flush=True)
    _require(Path(ivn.__file__).resolve().parents[1] == ROOT, "Wrong worktree")
    _require(os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"), "Set IMPLANTVN_DEMO_BUNDLE_DIR")
    with ToothSegStep() as step:
        for key in ("real_lower", "real_upper"):
            _run(step, key)

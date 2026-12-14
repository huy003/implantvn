"""PythonSlicer probe on the two local BlueSky demo bundles. Aggregate output only.

The surface registration estimate is a repeatable pose reference, not clinical
ground truth. The held-out vertices measure recovery relative to that estimate.
The refinement itself samples the original CBCT intensities.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "slicer" / "ImplantVN")]

import ivn
from ImplantVNLib.logic import real_sample, reg_step
from ivn import frames, reg_p2v


def _iso_level(data, teeth):
    """Estimate half contrast using tooth and adjacent voxel medians in a local ROI."""
    roi = ndimage.find_objects(teeth, max_label=1)[0]
    if roi is None:
        raise RuntimeError("Empty tooth mask")
    roi = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in roi)
    mask = teeth[roi]
    shell = ndimage.binary_dilation(mask, iterations=2) & ~mask
    low = np.median(data[roi][shell])
    high = np.median(data[roi][mask])
    if not high > low:
        raise RuntimeError("No tooth contrast")
    return float((low + high) / 2)


def _perturb(pose, center):
    axis = np.array([1., -2., 3.])
    rot = Rotation.from_rotvec(np.deg2rad(8) * axis / np.linalg.norm(axis)).as_matrix()
    delta = np.eye(4)
    delta[:3, :3] = rot
    delta[:3, 3] = center - rot @ center + np.array([3., -3., 3.])
    frames.assert_rigid(delta)
    seed = delta @ pose
    frames.assert_rigid(seed)
    return seed


def _bench(case):
    start = time.perf_counter()
    if not (real_sample.real_bundle_dir(case) / "manifest.json").is_file():
        raise RuntimeError("Prebuilt demo bundles required")
    bundle = real_sample.get_real_bundle(case)
    preset = reg_step.load_registration_preset()
    index = reg_step.auto_mesh_index(bundle)
    if index < 0:
        raise RuntimeError("Ambiguous IOS")
    proposal = reg_step.propose_auto_registration(bundle, index, preset)
    reference = proposal.transform_ios_to_cbct
    if proposal.status != "ESTIMATED" or reference is None:
        raise RuntimeError("No estimated surface reference")
    frames.assert_rigid(reference)
    volume = reg_step.volume_from_bundle(bundle)
    mask = volume.target_teeth.data
    iso = _iso_level(volume.data, mask)
    ios = bundle.meshes[index].vertices_lps
    crown = reg_step.crown_mask_from_cbct(mask, volume, ios, reference, preset.crown_mask_match_radius_mm)
    # One common extraction rule for both jaws. The reference labels the
    # crown subset before the perturbation, never the target of the solver.
    rng = np.random.default_rng(23)
    vertices = ios[crown]
    _, first = np.unique(vertices, axis=0, return_index=True)
    subset = rng.permutation(vertices[np.sort(first)])[:5000]
    evaluation = subset[::5]
    fit = subset[np.arange(len(subset)) % 5 != 0]
    targets = frames.apply(reference, evaluation)
    seed = _perturb(reference, frames.apply(reference, fit).mean(0))
    initial = np.linalg.norm(frames.apply(seed, evaluation) - targets, axis=1)
    ready = time.perf_counter()
    result = reg_p2v.register_points_to_volume(
        fit, volume.data, volume.affine, seed, iso_value=iso,
        heldout_ios_mm=evaluation, heldout_lps_mm=targets,
        min_spread_ratio=preset.registration.min_landmark_spread_ratio,
        min_inlier_fraction=preset.registration.min_icp_fitness,
    )
    elapsed = time.perf_counter() - ready
    frames.assert_rigid(result.T_lps_from_ios)
    initial_rms = float(np.sqrt(np.mean(initial**2)))
    print(json.dumps(dict(
        case=case, status=result.status, reference="ESTIMATED surface registration",
        n_fit=len(fit), n_eval=len(evaluation), iso_value=iso, initial_tre_mm=initial_rms,
        rms_mm=result.rms_mm, recovery_tre_mm=result.heldout_tre_mm,
        fitness=result.inlier_fraction, iterations=result.iterations,
        prep_s=ready-start, fit_s=elapsed,
    ), allow_nan=False), flush=True)
    # A regression alarm relative to this reference only, never a clinical pass.
    if not (result.heldout_tre_mm < initial_rms
            and result.heldout_tre_mm <= preset.registration.max_heldout_tre_mm):
        raise RuntimeError("Insufficient recovery of the reference pose")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", required=True)
    parser.parse_args()
    if not os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"):
        parser.error("Set IMPLANTVN_DEMO_BUNDLE_DIR")
    print(sys.version.split()[0], ivn.__file__, flush=True)
    for case in ("real_lower", "real_upper"):
        _bench(case)


if __name__ == "__main__":
    main()

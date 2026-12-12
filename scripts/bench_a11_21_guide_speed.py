# -*- coding: utf-8 -*-
"""A11-21 benchmark (ASCII only): seconds of ivn.guide_pipeline.run_guide_from_pose on the 2 real scans + STL checks.

  IMPLANTVN_DEMO_BUNDLE_DIR=<demo_bundles> PythonSlicer scripts/bench_a11_21_guide_speed.py [--cases real_lower,real_upper]
      [--spacing 0.23] [--profile] [--out /tmp/a1121]
Pose = simulated doctor pose on the auto-found slot (platform at bone crest, axis = -up), as in A11-20 (ESTIMATED / RESEARCH ONLY).
Real data are READ ONLY; no patient name/path printed; STL goes to a temp dir under /tmp (removed unless --out). Gate unchanged.
"""
from __future__ import annotations

import argparse
import cProfile
import json
import os
import pstats
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(os.environ.get("IVN_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "slicer" / "ImplantVN"))

import numpy as np  # noqa: E402

from ivn import guide_pipeline as gp, mesh_io, mesh_selfint  # noqa: E402


def _say(tag, obj):
    print("[A11-21] %s %s" % (tag, json.dumps(obj, ensure_ascii=True, default=float)), flush=True)


def prepare(key):
    from ImplantVNLib.logic import real_sample, reg_step

    bundle = real_sample.get_real_bundle(key)
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    idx = reg_step.auto_mesh_index(bundle)
    preset = reg_step.load_registration_preset()
    prop = reg_step.propose_auto_registration(bundle, idx, preset)
    pose = prop.transform_ios_to_cbct if prop.transform_ios_to_cbct is not None else prop.best_candidate
    mesh = bundle.meshes[idx]
    V = np.asarray(mesh.vertices_lps, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]
    F = np.asarray(mesh.faces, dtype=np.int64)
    teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, preset)
    prm = gp.default_arch_site_params()
    up = gp.occlusal_axis(teeth, jaw)
    site = gp.find_arch_site(teeth, prm, up)
    bone = bundle.masks["mandible" if jaw == "lower" else "maxilla_skull"]
    crest = gp.bone_crest_height(np.asarray(getattr(bone, "data", bone)).astype(bool), bundle.volume_affine_lps, site, prm.bone_window_mm)
    platform = site.center_lps + crest * site.up_lps
    return dict(key=key, jaw=jaw, V=V, F=F, teeth=teeth, platform=platform, axis=-site.up_lps, prm=prm)


def run(c, spacing, out_dir, profile):
    res = {"case": c["key"], "spacing_mm": spacing, "label": "RESEARCH ONLY / ESTIMATED"}
    prof = cProfile.Profile() if profile else None
    t0 = time.perf_counter()
    try:
        if prof:
            prof.enable()
        r = gp.run_guide_from_pose(c["V"], c["F"], platform_lps=c["platform"], axis_lps=c["axis"], diameter_mm=4.0, length_mm=10.0,
                                   teeth_points_lps=c["teeth"], jaw=c["jaw"], output_dir=out_dir, spacing_mm=spacing, site_params=c["prm"])
    except gp.GuidePipelineError as exc:
        if prof:
            prof.disable()
        res.update(status="BLOCKED_FAIL_CLOSED", reason=str(exc)[:300], seconds=round(time.perf_counter() - t0, 1))
        _say("GUIDE", res)
        return res
    if prof:
        prof.disable()
        pstats.Stats(prof).sort_stats("cumulative").print_stats(30)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    v, f = mesh_io.load_mesh(r.stl_path)
    from ivn.mesh_ops import mesh_topology_report
    v = np.asarray(v, dtype=np.float64)
    rep = mesh_topology_report(v, f)
    hits = mesh_selfint.self_intersections(v, f)[0]
    md = r.metadata
    res.update(status="EXPORTED", triangles=int(len(f)), closed_manifold=bool(rep.is_closed_manifold), components=int(rep.n_components),
               self_intersections=int(hits), min_thickness_mm=md.get("min_thickness_mm"),
               timings_s={k: round(x, 1) for k, x in md["timings_s"].items()}, opening_attempts=md.get("opening_attempts"),
               insertion_status=(md.get("insertion") or {}).get("status"))
    _say("GUIDE", res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="real_lower,real_upper")
    ap.add_argument("--spacing", type=float, default=0.23)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    for key in [k.strip() for k in args.cases.split(",") if k.strip()]:
        c = prepare(key)
        tmp = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="a1121_", dir="/tmp"))
        try:
            run(c, args.spacing, tmp / key, args.profile)
        finally:
            if not args.out:
                shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

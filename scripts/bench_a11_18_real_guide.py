# -*- coding: utf-8 -*-
"""A11-18 benchmark (ASCII only: Slicer reads scripts as ASCII).

(1) A/B seconds, old (numpy) vs new (VTK C++) for ivn.insertion + ivn.mesh_selfint on the 2 real scans.
(2) Run ivn.guide_pipeline.run_guide_pipeline on the real scans (after A11-16 auto registration) and verify guide.stl.

Run with Slicer's Python (VTK C++ present):
  IMPLANTVN_DEMO_BUNDLE_DIR=<demo_bundles> PythonSlicer scripts/bench_a11_18_real_guide.py [--cases real_lower,real_upper]
      [--ab] [--guide] [--full-upper] [--crop-depth 10] [--polygon-half-width 10] [--big 0]
Without flags: --ab --guide. Real data are READ ONLY; nothing about the patient (name/path/case id) is printed;
STL goes to a temp directory that is removed at the end (never into the repo). RESEARCH ONLY / ESTIMATED.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(os.environ.get("IVN_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "slicer" / "ImplantVN"))

import numpy as np  # noqa: E402

from ivn import guide_pipeline as gp  # noqa: E402
from ivn import insertion, ios_close as ic, mesh_io, mesh_selfint  # noqa: E402


def _say(tag, obj):
    print("[A11-18] %s %s" % (tag, json.dumps(obj, ensure_ascii=True, default=float)), flush=True)


def prepare(key, args):
    """Load bundle (read only), A11-16 auto registration, arch site + footprint + implant for one case."""
    from ImplantVNLib.logic import real_sample, reg_step

    t = {}
    t0 = time.perf_counter()
    bundle = real_sample.get_real_bundle(key)
    t["load"] = time.perf_counter() - t0
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    idx = reg_step.auto_mesh_index(bundle)
    preset = reg_step.load_registration_preset()
    t0 = time.perf_counter()
    prop = reg_step.propose_auto_registration(bundle, idx, preset)
    t["registration"] = time.perf_counter() - t0
    pose = prop.transform_ios_to_cbct if prop.transform_ios_to_cbct is not None else prop.best_candidate
    mesh = bundle.meshes[idx]
    V = np.asarray(mesh.vertices_lps, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]
    F = np.asarray(mesh.faces, dtype=np.int64)
    teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, preset)
    prm = dataclasses.replace(gp.default_arch_site_params(), band_half_width_mm=float(args.polygon_half_width))
    up = gp.occlusal_axis(teeth, jaw)
    site = gp.find_arch_site(teeth, prm, up)
    bone = bundle.masks["mandible" if jaw == "lower" else "maxilla_skull"]
    crest = gp.bone_crest_height(np.asarray(getattr(bone, "data", bone)).astype(bool), bundle.volume_affine_lps, site, prm.bone_window_mm)
    occ = gp.occlusal_level_h(V, site, prm)
    sleeve = gp.research_sleeve_input(site, crest, occ, prm)
    _roi, cap_h, _ = gp.research_crop(site, site.footprint_points_lps, V, F, depth_mm=args.crop_depth)
    fpts, ext, levels = gp.footprint_with_levels(site, V, 3.2, prm, crop_cap_h=cap_h)
    if args.big > 0:                      # diagnostic only: footprint much larger than the crop box (no lateral cuts)
        e1, e2 = gp._basis(site.up_lps)
        mid = fpts[0] - ((fpts[0] - site.center_lps) @ e1) * e1 - ((fpts[0] - site.center_lps) @ e2) * e2
        fpts = np.array([mid + args.big * (sx * e1 + sy * e2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    roi, _, crop_prov = gp.research_crop(site, fpts, V, F, depth_mm=args.crop_depth)
    del bundle
    return dict(key=key, jaw=jaw, V=V, F=F, site=site, params=prm, sleeve=sleeve, fpts=fpts, ext=ext, roi=roi,
                crop_prov=crop_prov, levels=levels, reg_status=prop.status, reg_rms=prop.metrics.get("rms_mm"), t=t)


def _closed_mesh(c, crop, check_si):
    """Close like run_guide_pipeline: VTK first, numpy retry when VTK fill fails."""
    base = ic.load_preset(ic.default_preset_path())
    last = None
    t0 = time.perf_counter()
    for be in (["vtk"] if ic.vtk_available() else []) + ["numpy"]:
        p = dataclasses.replace(base, backend=be, check_self_intersections=check_si)
        try:
            v, f, rep = ic.close_open_scan(c["V"], c["F"], params=p, crop_roi=c["roi"] if crop else None)
            return v, f, rep, time.perf_counter() - t0
        except ic.IOSCloseError as exc:
            last = exc
    raise last


def run_ab(c, args):
    """A/B seconds: old numpy vs new VTK for insertion check and self-intersection check on the same closed mesh."""
    out = {"case": c["key"], "vtk_available": insertion.vtk_available()}
    variants = [("crop", True)] + ([("full_nocrop", False)] if (args.full_upper and c["jaw"] == "upper") else [])
    for name, crop in variants:
        try:
            v, f, rep, t_close = _closed_mesh(c, crop, check_si=True)
            note = "closed"
        except Exception as exc:  # noqa: BLE001  - lower jaw: ios_close crop cap self-intersects (diagnostic mesh below)
            v, f, rep, t_close = _closed_mesh(c, crop, check_si=False)
            note = "closed_with_unchecked_selfint (%s)" % str(exc)[:60]
        row = {"variant": name, "faces": int(len(f)), "close_s": round(t_close, 2), "mesh": note}
        d = tuple(-c["site"].up_lps)
        fp = gp._footprint(c["fpts"], d, c["ext"])
        for be in ("numpy", "vtk"):
            if be == "vtk" and not insertion.vtk_available():
                continue
            t0 = time.perf_counter()
            chk = insertion.insertion_direction_check((v, f), d, eps=0.05, max_undercut_fraction=0.5, jaw=c["jaw"],
                                                      footprint=fp, backend=be)
            row["insertion_%s_s" % be] = round(time.perf_counter() - t0, 2)
            row["insertion_%s_fraction" % be] = round(chk.fraction, 6)
            row["insertion_%s_backend_used" % be] = chk.backend
        nq = int(len(f) - rep.n_faces_in) if rep.n_faces_in < len(f) else int(len(f) * 0.01)
        q = np.arange(max(len(f) - max(nq, 1), 0), len(f))
        for label, qq in (("query", q), ("full", None)):
            for be in ("numpy", "vtk"):
                if be == "vtk" and not mesh_selfint.vtk_available():
                    continue
                t0 = time.perf_counter()
                hits = mesh_selfint.self_intersections(v, f, query=qq, backend=be)
                row["selfint_%s_%s_s" % (label, be)] = round(time.perf_counter() - t0, 2)
                row["selfint_%s_%s_hits" % (label, be)] = int(hits[0])
        _say("AB", {**out, **row})


def run_guide(c, args):
    """Full pipeline -> guide.stl in a temp dir, then independent checks of the written STL."""
    tmp = Path(tempfile.mkdtemp(prefix="a1118_"))
    res = {"case": c["key"], "label": "RESEARCH ONLY / ESTIMATED"}
    try:
        settings = gp.GuidePipelineSettings(c["jaw"], 0.5, 0.05, 0.23, 1e-6, 1.0, insertion_backend="auto",
                                            undercut_mode=args.undercut)
        t0 = time.perf_counter()
        try:
            r = gp.run_guide_pipeline(
                c["V"], c["F"], footprint_points_lps=c["fpts"], sleeves=(c["sleeve"],), settings=settings,
                output_dir=tmp / "guide", insertion_direction=tuple(-c["site"].up_lps), footprint_extension_mm=c["ext"],
                ios_crop=c["roi"])
        except gp.GuidePipelineError as exc:
            res.update(status="BLOCKED_FAIL_CLOSED", reason=str(exc)[:300], seconds=round(time.perf_counter() - t0, 1))
            _say("GUIDE", res)
            return res
        res["seconds"] = round(time.perf_counter() - t0, 1)
        v, f = mesh_io.load_mesh(r.stl_path)
        from ivn.mesh_ops import mesh_topology_report
        rep = mesh_topology_report(np.asarray(v, dtype=np.float64), f)
        t1 = time.perf_counter()
        hits = mesh_selfint.self_intersections(np.asarray(v, dtype=np.float64), f)[0]
        res.update(status="EXPORTED", triangles=int(len(f)), closed_manifold=bool(rep.is_closed_manifold),
                   components=int(rep.n_components), signed_volume_mm3=float(rep.signed_volume), self_intersections=int(hits),
                   selfint_check_s=round(time.perf_counter() - t1, 1), insertion=r.metadata["insertion"],
                   timings_s={k: round(x, 1) for k, x in r.metadata["timings_s"].items()}, crop=c["crop_prov"])
        _say("GUIDE", res)
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="real_lower,real_upper")
    ap.add_argument("--ab", action="store_true")
    ap.add_argument("--guide", action="store_true")
    ap.add_argument("--full-upper", action="store_true", help="also A/B on the uncropped upper mesh (slow numpy baseline)")
    ap.add_argument("--crop-depth", type=float, default=10.0)
    ap.add_argument("--polygon-half-width", type=float, default=10.0)
    ap.add_argument("--big", type=float, default=0.0)
    ap.add_argument("--undercut", default="block")
    args = ap.parse_args()
    if not args.ab and not args.guide:
        args.ab = args.guide = True
    for key in [k.strip() for k in args.cases.split(",") if k.strip()]:
        t0 = time.perf_counter()
        c = prepare(key, args)
        _say("PREP", {"case": key, "jaw": c["jaw"], "registration": c["reg_status"], "seconds": {k: round(v, 1) for k, v in c["t"].items()},
                      "gap_width_mm": round(c["site"].gap_width_mm, 1), "levels": c["levels"], "prep_total_s": round(time.perf_counter() - t0, 1)})
        if args.ab:
            run_ab(c, args)
        if args.guide:
            run_guide(c, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

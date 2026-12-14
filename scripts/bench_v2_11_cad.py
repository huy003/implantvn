"""Reproduce the V2-11 offline comparisons with python -m scripts.bench_v2_11_cad [--real].

Use PythonSlicer and IMPLANTVN_DEMO_BUNDLE_DIR for --real. Only aggregate
diagnostics leave memory. No artifact is exported or marked as reviewed.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np

import ivn
from ivn import frames
from ivn.canal import CanalPath, centerline_from_mask
from ivn.geom.grid import LabelMap
from ivn.crown_tibase import cylinder_mesh
from ivn.geom.phantom_crown import _build_subdivided_box_mesh
from ivn.geom.phantom_ios import _build_icosphere
from ivn.mesh_decimate import decimate_quadric
from ivn.mesh_offset import iso_surface, signed_distance_grid, unsigned_distance_to_mesh
from ivn.seg_post import nearest_seed_labels_2d
from scripts.v2_11_curves import CollapsedLoop, batch_parameters, canal_reference, smooth_loop
from scripts.v2_11_fields import (antagonist_cut, block_comparison, dexel_top, insertion_pose,
                                  top_surface, tube_probe)


def boolean_target(flags, reduction):
    """CAD!1801ddb90. Flags are per triangle, one per vertex."""
    flags = np.asarray(flags)
    if (flags.ndim != 2 or flags.shape[1] != 3 or not len(flags)
            or flags.dtype != bool or not np.isfinite(reduction)):
        raise ValueError("Expected per-corner protection bits and finite reduction")
    eligible = int((~flags.any(axis=1)).sum())
    protected = len(flags) - eligible
    r = np.clip(reduction, 0., 1.)
    k = protected + math.floor((1-r)*eligible + .5)
    return k, bool(r in (0, 1) or k in (0, eligible))


def cost_passes(face_cost, edge_cost, iteration):
    """CAD!1801e3f80. Test separately from IVN's QEM error bound."""
    if (type(iteration) is not int or not 0 <= iteration < 100
            or not np.isfinite([face_cost, edge_cost]).all() or min(face_cost, edge_cost) < 0):
        raise ValueError("Invalid decimation probe")
    threshold = 1e-9 * (iteration + 3)**5
    return face_cost <= threshold, edge_cost < threshold


def _profile(fn):
    # Trace allocations of the warm-up separately from timing. This excludes
    # the prebuilt inputs and any native allocations outside tracemalloc.
    tracemalloc.start()
    try:
        fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        out = fn()
        times.append(1000*(time.perf_counter()-start))
    return out, round(float(np.median(times)), 4), peak


def _offsets(v, f, h, origin, shape, *, phantom=None):
    d = .43
    start = time.perf_counter()
    grid = signed_distance_grid(v, f, origin=origin, shape=shape, spacing_mm=h, band_mm=d+2*h)
    elapsed = 1000*(time.perf_counter()-start)
    phi = grid.phi
    src = top_surface(phi, h)
    sdf, sdf_ms, sdf_peak = _profile(lambda: top_surface(phi, h, d))

    def error(z):
        if phantom is None:
            return float(np.ma.abs(z-sdf).max())
        if phantom == "plate":
            return float(np.ma.abs(z + origin[2] - (.5+d)).max())
        x, y = np.indices(z.shape)*h + np.asarray(origin[:2])[:, None, None]
        return float(np.ma.abs(np.sqrt(x*x + y*y + (z+origin[2])**2) - (2+d)).max())

    print("grid", phantom, grid.backend, len(f), shape, "build_ms", round(elapsed, 2),
          "input_bytes_sdf/dexel", phi.nbytes, src.data.nbytes + src.mask.nbytes,
          "sdf_ms/error/peak", sdf_ms, error(sdf), sdf_peak, flush=True)
    for bias in (0., .5, .51):
        top, ms, peak = _profile(lambda: dexel_top(src, distance=d, res=1/h, correction=bias))
        print("bias/ms/error/peak/support_xor", bias, ms, error(top), peak, np.count_nonzero(top.mask ^ sdf.mask))
    return phi


def _collars():
    for n in (24, 64, 128):
        v, f = cylinder_mesh(3, 5, (0, 0, 0), (0, 0, 1), sides=n)
        for cosine in (None, .1, .2):
            for protect in (False, True):
                out = decimate_quadric(v, f, keep_fraction=.5, max_error_mm=.5, preserve_stl=True,
                                       pre_boolean_min_cosine=cosine,
                                       protected_vertices=np.arange(n) if protect else None)
                error = unsigned_distance_to_mesh(out.vertices, out.faces, v[:n]).max()
                print("collar", len(f), cosine, protect, out.faces_after, error, out.max_collapse_error_mm)


def synthetic():
    for res, sub in ((3, 1), (5, 2), (9, 3)):
        for kind in ("plate", "sphere"):
            if kind == "plate":
                v, f = _build_subdivided_box_mesh((-4, 4), (-4, 4), (-.5, .5), nx=res, ny=res, nz=1)
            else:
                v, f = _build_icosphere(sub)
                v *= 2.
            _offsets(v, f, 1/res, (-3.,)*3, (6*res+1,)*3, phantom=kind)
    _collars()
    for m in (3, 156, 157, 200):
        p = np.zeros((m+1, 3))
        p[:, 0] = np.arange(m+1)
        ivn_points = CanalPath.bsr_reproduction(p, np.ones(m+1)).bsr_sampled_points()
        t = np.linspace(0., 1., len(ivn_points))
        print("canal", m, {mode: np.abs(ivn_points - canal_reference(p, t, mode)).max()
                           for mode in ("clip", "slot12", "arch")})
        print("batch", np.abs(ivn_points - canal_reference(p, batch_parameters(len(t)), "batch")).max())
    for axis in ((0, 0, 1), (1, 2, 3), (-2, 5, -3)):
        for h in (.25, .125):
            print("tube", axis, h, tube_probe(insertion_pose(axis, (13, 25, -17)), inner=2, outer=3,
                                             length=4, half_open=.6, spacing=h))


def _ios_loop(mesh):
    """A closed plane section of actual IOS, not an annotated preparation margin."""
    import vtk
    from ivn.sdf_vtk import build_polydata

    v, f = mesh.vertices_lps, mesh.faces
    poly = build_polydata(v, f)
    plane = vtk.vtkPlane()
    plane.SetNormal(0., 0., 1.)
    cutter = vtk.vtkCutter()
    cutter.SetInputData(poly)
    cutter.SetCutFunction(plane)
    strips = vtk.vtkStripper()
    strips.SetInputConnection(cutter.GetOutputPort())
    strips.SetMaximumLength(100000)
    loops = []
    for z in np.quantile(v[:, 2], [.2, .35, .5, .65, .8]):
        plane.SetOrigin(0., 0., z)
        strips.Update()
        section = strips.GetOutput()
        for i in range(section.GetNumberOfCells()):
            cell = section.GetCell(i)
            n = cell.GetNumberOfPoints()
            if n > 80 and cell.GetPointId(0) == cell.GetPointId(n-1):
                loops.append(np.array([cell.GetPoints().GetPoint(j) for j in range(n)]))
    if not loops:
        raise ValueError("No closed IOS section")
    loop = max(loops, key=len)
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(poly)
    locator.BuildLocator()

    def project(p):
        closest = np.empty_like(p)
        cell_id, sub_id, d2 = vtk.reference(0), vtk.reference(0), vtk.reference(0.)
        for j, point in enumerate(p):
            locator.FindClosestPoint(point, closest[j], cell_id, sub_id, d2)
            if cell_id.get() < 0:
                raise ValueError("Missing IOS projection")
        return closest

    def deviation(p):
        return np.linalg.norm(p-project(p), axis=1).max()

    for size in (80, 200):
        arc = np.linspace(0., s[-1], size, endpoint=False)
        p = project(np.column_stack([np.interp(arc, s, x) for x in loop.T]))
        for method in ("jacobi", "gaussian", "hc"):
            kwargs = dict(method=method, rounds=10, radius=5, sigma=6.)
            free = smooth_loop(p, **kwargs)
            try:
                on_surface = smooth_loop(p, **kwargs, project=project)
            except CollapsedLoop:
                print("IOS faces/n/method/free_mm", len(f), size, method, deviation(free),
                      "BLOCKED: zero-length projected edge", flush=True)
                continue
            print("IOS faces/n/method/free_mm/projected_mm/shift_mm", len(f), size, method,
                  deviation(free), deviation(on_surface), np.linalg.norm(on_surface-p, axis=1).max(), flush=True)


def _tooth_fields(bundle, jaw):
    """Local opposing patches, in physical IJK axes. Cap both cropped ROIs.

    Only interior single-interval columns are used for the subtraction probe.
    A tooth patch stands in for a slab. No guide or clinical wall is inferred.
    """
    affine = bundle.volume_affine_lps.copy()
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    affine[:3, :3] /= spacing
    frames.assert_rigid(affine)
    h = float(spacing[0])
    if not np.allclose(spacing, h):
        raise ValueError("Comparison requires isotropic masks")
    masks = [bundle.masks[k+"_teeth"] for k in ("lower", "upper")]
    target = masks[0 if jaw == "lower" else 1]
    seed = target[np.argmax(target.sum(axis=(1, 2)))]
    ids = np.arange(seed.size).reshape(seed.shape)
    labels, d2 = nearest_seed_labels_2d(seed, ids)
    if not np.all(seed.ravel()[labels]) or np.any(d2[seed]):
        raise ValueError("Invalid label transfer")
    print("slice seeds/max_d2", seed.sum(), d2.max(), flush=True)

    masks.sort(key=lambda a: np.argmax(a.sum(axis=(1, 2))))
    # Pick a narrow positive interarch gap with occupied columns on both
    # sides. Locate the center in the joint footprint, not from case IDs.
    count = [m.sum(axis=0) for m in masks]
    last = len(masks[0])-1-np.argmax(masks[0][::-1], axis=0)
    first = np.argmax(masks[1], axis=0)
    valid = (count[0] >= 8) & (count[1] >= 8) & (first > last)
    if not valid.any():
        raise ValueError("Missing opposing tooth patches")
    j, i = np.unravel_index(np.argmin(np.where(valid, first-last, len(masks[0]))), valid.shape)
    k = (first[j, i] + last[j, i])//2
    r = math.ceil(3/h)
    crop = np.s_[k-r:k+r+1, j-r:j+r+1, i-r:i+r+1]
    pad = math.ceil(1./h)
    shape = (2*(r+pad)+1,)*3
    fields = []
    for m in masks:
        roi = m[crop].T
        if roi.shape != (2*r+1,)*3:
            raise ValueError("Crop touches volume boundary")
        surface = iso_surface(.5-np.pad(roi, 1).astype(np.float32), h, (-h,)*3)
        v, f = surface.vertices, surface.faces
        origin = (-pad*h,)*3
        if m is target:
            phi = _offsets(v, f, h, origin, shape)
            print("block", block_comparison(phi, h, area=1.))
            lock = np.flatnonzero(np.abs(v[:, 2] - np.median(v[:, 2])) <= h)
            out = decimate_quadric(v, f, keep_fraction=.8, max_error_mm=h, protected_vertices=lock,
                                   pre_boolean_min_cosine=.2, preserve_stl=True)
            print("protected ROI", len(lock), len(f), out.faces_after, out.max_collapse_error_mm,
                  unsigned_distance_to_mesh(out.vertices, out.faces, v[lock]).max(), flush=True)
        else:
            phi = signed_distance_grid(v, f, origin=origin, shape=shape, spacing_mm=h, band_mm=.43+2*h).phi
        fields.append(phi)
    core = np.zeros(shape[:2], bool)
    core[2*pad:-2*pad, 2*pad:-2*pad] = True
    for phi in fields:
        core &= (np.diff(phi < 0, axis=2).sum(axis=2) == 2)
    if not core.any():
        raise ValueError("No supported columns for subtraction")
    body, opposing = (p[core, None] for p in fields)
    print("opposing rays", core.sum(), antagonist_cut(body, opposing, h, .43))
    # Also exercise removal when the natural gap exceeds D. Intersect a
    # synthetic slab with the actual antagonist on each supported ray.
    start = (len(phi)-1)*h - top_surface(opposing[..., ::-1], h).data
    depth = np.arange(len(phi))*h - start[..., None]
    slab = np.maximum(-2.-depth, depth-.1)
    print("overlap stress", antagonist_cut(slab, opposing, h, .43))
    print("tube at scan orientation", tube_probe(affine, inner=2, outer=3, length=4,
                                                half_open=.6, spacing=.125), flush=True)


def _canal_samples(bundle):
    """Use the largest connected canal mask only for spline sampling."""
    from scipy import ndimage

    mask = bundle.masks.get("mandibular_canal")
    if mask is None or not mask.any():
        print("canal UNKNOWN: no mask")
        return
    extent = ndimage.find_objects(mask, max_label=1)[0]
    connectivity = ndimage.generate_binary_structure(3, 3)
    components, _ = ndimage.label(mask[extent], structure=connectivity)
    component = components == np.argmax(np.bincount(components.ravel())[1:]) + 1
    offset = np.array([s.start for s in extent])
    # K2 caps the Dijkstra bounding box at two million voxels. Measure a
    # connected subpath around a central foreground voxel (125^3 < cap).
    if component.size > 2_000_000:
        points = np.argwhere(component)
        center = points[np.argmin(np.linalg.norm(points-points.mean(axis=0), axis=1))]
        lo = np.maximum(0, center - 62)
        roi = tuple(slice(a, b+63) for a, b in zip(lo, center))
        local, _ = ndimage.label(component[roi], structure=connectivity)
        component = local == local[tuple(center-lo)]
        offset += lo
    affine = bundle.volume_affine_lps.copy()
    affine[:3, 3] += affine[:3, :3] @ offset[::-1]
    lm = LabelMap(component, affine)
    pose = lm.affine.copy()
    pose[:3, :3] /= lm.spacing
    frames.assert_rigid(pose)
    # Opposite extremes supply reproducible test endpoints, never a plan.
    ijk = np.argwhere(component)[:, ::-1]
    axis = np.argmax(np.ptp(ijk, axis=0))
    ends = ijk[[ijk[:, axis].argmin(), ijk[:, axis].argmax()]]
    path = centerline_from_mask(lm, *frames.apply(pose, ends * lm.spacing))
    p = path.points
    clip = CanalPath.bsr_reproduction(p, path.radii_mm).bsr_sampled_points()
    slot = canal_reference(p, np.linspace(0., 1., len(clip)), "slot12")
    batch = canal_reference(p, batch_parameters(len(clip)), "batch")
    print("canal segments/slot_delta/batch_delta", len(p)-1,
          np.linalg.norm(slot-clip, axis=1).max(), np.linalg.norm(batch-clip, axis=1).max())


def real():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
    from ImplantVNLib.logic import real_sample, reg_step

    for key in ("real_lower", "real_upper"):
        if not (real_sample.real_bundle_dir(key) / "manifest.json").is_file():
            raise ValueError("Prebuilt BlueSky demo bundles required")
        bundle = real_sample.get_real_bundle(key)
        index = reg_step.auto_mesh_index(bundle)
        if index < 0:
            raise ValueError("Ambiguous IOS")
        print(key, "ESTIMATED", flush=True)
        _ios_loop(bundle.meshes[index])
        _tooth_fields(bundle, "lower" if bundle.pathway == "mandible" else "upper")
        _canal_samples(bundle)
        del bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true")
    print(sys.version, ivn.__file__, flush=True)
    if Path(ivn.__file__).resolve().parent.parent != Path(__file__).resolve().parents[1]:
        raise RuntimeError("Wrong ivn worktree")
    synthetic()
    if parser.parse_args().real:
        real()

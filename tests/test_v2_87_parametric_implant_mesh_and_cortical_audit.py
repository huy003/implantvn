"""WP V2-87 (BSP-M5): Parametric watertight implant mesh & peri-implant 3D cortical bone envelope audit.

Covers:
1. ``ivn.catalog_select``: ``ParametricImplantSpec``, ``ParametricImplantMesh``,
   ``build_parametric_implant_mesh`` — Euler=2, exact analytical frustum+collar+dome volume,
   0 boundary/non-manifold/zero-area faces, exact SE(3) 1000 mm invariance, zero fabricated vendor
   specs, fail-closed validation on NaN/Inf/bool/np.bool_/non-positive/inverted/non-rigid/reflection/EvilStr.
2. ``ivn.bone_audit``: ``PeriImplantBoneEnvelope``, ``evaluate_peri_implant_bone_envelope`` —
   analytical cylinder-in-slab exact wall thickness, tapered surface radius tracking, buccal
   dehiscence & fenestration detection, SE(3) 1000 mm invariance, mandatory caller thresholds,
   FOV-truncation -> UNKNOWN, mask_certified=False -> UNKNOWN, empty mask -> UNKNOWN, fail-closed errors.
3. ``ImplantVNLib.logic.implant_edit``: PHI-free ``implant_bone_envelope_summary`` —
   ``allow_nan=False``, ``ESTIMATED``/``draft_ai``, ``requires_doctor_confirmation=True``,
   ``ReviewGraph`` immutability, rejecting bool/np.bool_/NaN/Inf/EvilStr/forged states.
4. Real anonymized CBCT smoke on BOTH ``real_lower`` and ``real_upper``.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
from collections import UserList, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_EXT = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(REPO_ROOT), str(SLICER_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.bone_audit import (  # noqa: E402
    SECTOR_NAMES,
    BoneAuditError,
    PeriImplantBoneEnvelope,
    evaluate_peri_implant_bone_envelope,
)
from ivn.catalog import CatalogError, CatalogItem, FspRing, FspSize, ReviewedImplant, load_catalog  # noqa: E402
from ivn.catalog_select import (  # noqa: E402
    CatalogSelectError,
    ParametricImplantMesh,
    ParametricImplantSpec,
    build_parametric_implant_mesh,
    catalog_subset_refs,
    compare_catalog_rankings,
    select_catalog_refs,
)
from ivn.frames import inverse_rigid  # noqa: E402
from ivn.geom.grid import GeometryError, LabelMap  # noqa: E402
from ivn.mesh_ops import mesh_topology_report  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402

from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    ENVELOPE_SUMMARY_SCHEMA,
    PlacementEditError,
    implant_bone_envelope_summary,
)
from ImplantVNLib.logic.real_sample import attach_segmentation, load_real_bundle, real_bundle_dir  # noqa: E402
from ImplantVNLib.logic.real_segmentation import load_segmentation  # noqa: E402


class EvilStr(str):
    """str subclass whose C buffer looks clean while __str__ returns a hostile payload."""

    def __new__(cls, base: str, rendered: str) -> "EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


class NestedEvilStr(str):
    """str subclass whose __str__ returns another EvilStr."""

    def __new__(cls, base: str, inner_base: str, inner_rendered: str) -> "NestedEvilStr":
        obj = super().__new__(cls, base)
        obj._inner = EvilStr(inner_base, inner_rendered)
        return obj

    def __str__(self) -> str:
        return self._inner


class RaisingEvilStr(str):
    """str subclass whose __str__ raises RuntimeError."""

    def __str__(self) -> str:
        raise RuntimeError("boom-from-evil-str")


class FlipFlopEvilStr(str):
    """Stateful str subclass returning clean value first, then hostile payload."""

    def __new__(cls, base: str, payload: str, *, clean_calls: int = 1) -> "FlipFlopEvilStr":
        obj = super().__new__(cls, base)
        obj._payload = payload
        obj._clean_calls = clean_calls
        obj._count = 0
        return obj

    def __str__(self) -> str:
        self._count += 1
        return str.__str__(self) if self._count <= self._clean_calls else self._payload


class _BoolArrayLike:
    """Custom object implementing __array__ returning a bool matrix."""

    def __array__(self, dtype=None):
        arr = np.eye(4, dtype=bool)
        return arr if dtype is None else arr.astype(dtype)


def _random_se3(seed: int, *, translation_norm_mm: float = 1000.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    t_dir = rng.standard_normal(3)
    t_dir /= np.linalg.norm(t_dir)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = q
    pose[:3, 3] = t_dir * float(translation_norm_mm)
    return pose


def _make_slab_mask(
    *,
    shape_kji: tuple[int, int, int] = (32, 41, 31),
    spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin_lps: tuple[float, float, float] = (-15.0, -20.0, -6.0),
    x_bounds: tuple[float, float] = (-4.5, 4.5),
    y_bounds: tuple[float, float] = (-12.5, 12.5),
    z_bounds: tuple[float, float] = (-3.5, 14.5),
) -> tuple[np.ndarray, np.ndarray]:
    nk, nj, ni = shape_kji
    sx, sy, sz = spacing_xyz
    ox, oy, oz = origin_lps
    affine = np.array(
        [
            [sx, 0.0, 0.0, ox],
            [0.0, sy, 0.0, oy],
            [0.0, 0.0, sz, oz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    kk, jj, ii = np.meshgrid(
        np.arange(nk, dtype=np.float64),
        np.arange(nj, dtype=np.float64),
        np.arange(ni, dtype=np.float64),
        indexing="ij",
    )
    xs = ox + sx * ii
    ys = oy + sy * jj
    zs = oz + sz * kk
    mask = (
        (xs >= x_bounds[0])
        & (xs <= x_bounds[1])
        & (ys >= y_bounds[0])
        & (ys <= y_bounds[1])
        & (zs >= z_bounds[0])
        & (zs <= z_bounds[1])
    )
    return mask.astype(bool), affine


def _find_real_bundle_dir(key: str) -> Path | None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / key)
    candidates.append(real_bundle_dir(key))
    candidates.append(REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles" / key)
    for cand in candidates:
        if (cand / "manifest.json").is_file() and (cand / "seg.npz").is_file():
            return cand
    return None


# ===========================================================================
# Part 1: ParametricImplantSpec & build_parametric_implant_mesh
# ===========================================================================


def test_parametric_mesh_pure_cylinder_euler_and_exact_volume():
    spec = ParametricImplantSpec(
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        collar_height_mm=0.0,
        platform_diameter_mm=4.0,
        apical_dome_height_mm=0.0,
    )
    mesh = build_parametric_implant_mesh(spec, n_segments=36)
    assert isinstance(mesh, ParametricImplantMesh)
    assert mesh.euler_characteristic == 2
    assert mesh.is_watertight is True
    assert mesh.n_boundary_edges == 0
    assert mesh.n_nonmanifold_edges == 0
    assert mesh.n_zero_area_faces == 0
    assert mesh.signed_volume_mm3 > 0.0

    # Exact analytical cylinder volume pi * R^2 * L and exact N-gon prism volume.
    r = 2.0
    exact_vol = math.pi * r * r * 10.0
    ngon_vol = (36 / 2.0) * math.sin(2.0 * math.pi / 36.0) * r * r * 10.0
    assert mesh.analytical_volume_mm3 == pytest.approx(exact_vol, rel=1e-12)
    assert mesh.signed_volume_mm3 == pytest.approx(ngon_vol, rel=1e-11)
    assert abs(mesh.signed_volume_mm3 - exact_vol) / exact_vol < 0.006

    topo = mesh_topology_report(mesh.vertices_lps, mesh.faces)
    assert topo.euler_characteristic == 2
    assert topo.is_closed_manifold is True
    assert topo.n_boundary_edges == 0
    assert topo.n_nonmanifold_edges == 0
    assert topo.n_inconsistent_edges == 0
    assert topo.n_zero_area_faces == 0
    assert topo.n_duplicate_vertices == 0
    assert topo.n_unreferenced_vertices == 0


def test_parametric_mesh_frustum_collar_dome_analytical_volume_and_convergence():
    spec = ParametricImplantSpec(
        diameter_mm=4.2,
        apical_diameter_mm=3.0,
        length_mm=11.5,
        collar_height_mm=1.5,
        platform_diameter_mm=3.6,
        apical_dome_height_mm=1.0,
    )
    # Manual analytical verification: V_collar + V_body + V_dome
    rp, rb, ra = 1.8, 2.1, 1.5
    hc, hb, hd = 1.5, 9.0, 1.0
    expected = (
        (math.pi * hc / 3.0) * (rp * rp + rp * rb + rb * rb)
        + (math.pi * hb / 3.0) * (rb * rb + rb * ra + ra * ra)
        + (2.0 / 3.0) * math.pi * (ra * ra) * hd
    )
    assert spec.analytical_volume_mm3 == pytest.approx(expected, rel=1e-12)

    errs = []
    for n_seg in (18, 36, 72, 144):
        mesh = build_parametric_implant_mesh(spec, n_segments=n_seg)
        assert mesh.euler_characteristic == 2
        assert mesh.n_boundary_edges == 0
        assert mesh.n_nonmanifold_edges == 0
        assert mesh.n_zero_area_faces == 0
        assert mesh.signed_volume_mm3 > 0.0
        rel_err = abs(mesh.signed_volume_mm3 - expected) / expected
        errs.append(rel_err)

    assert errs[1] < 0.01  # n_segments=36 within 1%
    assert errs[-1] < 0.001  # n_segments=144 within 0.1%
    assert errs[0] > errs[1] > errs[2] > errs[3]  # strictly monotonic convergence


def test_parametric_mesh_flared_collar_hemisphere_and_outward_normals():
    spec = ParametricImplantSpec(
        diameter_mm=4.0,
        apical_diameter_mm=2.8,
        length_mm=10.0,
        collar_height_mm=1.2,
        platform_diameter_mm=4.8,
        apical_dome_height_mm=1.4,  # exact hemisphere (radius = 1.4)
    )
    mesh = build_parametric_implant_mesh(spec, n_segments=48)
    assert mesh.euler_characteristic == 2
    assert mesh.is_watertight is True

    # Verify outward face orientation: centroid->face-center dot face-normal > 0 for convex body,
    # and cap normals at z=0 point -Z while apical dome pole faces have +Z normal component.
    v = mesh.vertices_lps
    f = mesh.faces
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(normals, axis=1)
    assert np.all(areas > 0.0)
    top_cap_mask = np.all(np.isclose(v[f, 2], 0.0, atol=1e-12), axis=1)
    assert np.count_nonzero(top_cap_mask) == 48
    assert np.all(normals[top_cap_mask, 2] < 0.0)
    apical_mask = np.any(np.isclose(v[f, 2], 10.0, atol=1e-12), axis=1)
    assert np.count_nonzero(apical_mask) == 48
    assert np.all(normals[apical_mask, 2] > 0.0)

    # Check radius_at_depth matches exact analytical profile across all zones.
    assert spec.radius_at_depth(0.0) == pytest.approx(2.4)
    assert spec.radius_at_depth(1.2) == pytest.approx(2.0)
    assert spec.radius_at_depth(8.6) == pytest.approx(1.4)
    assert spec.radius_at_depth(10.0) == pytest.approx(0.0)


def test_parametric_mesh_from_catalog_item_fsp_reviewed_and_mapping():
    synth_items = load_catalog(REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json")
    item = synth_items[0]
    m_item = build_parametric_implant_mesh(item, n_segments=24)
    assert m_item.spec.diameter_mm == item.diameter_mm
    assert m_item.spec.apical_diameter_mm == item.diameter_mm  # zero fabricated taper
    assert m_item.spec.collar_height_mm == 0.0  # zero fabricated collar
    assert m_item.spec.apical_dome_height_mm == 0.0  # zero fabricated dome
    assert m_item.spec.catalog_ref == item.ref
    assert m_item.euler_characteristic == 2

    tapered_item = CatalogItem("M", "Mod", "TAP-1", 4.5, 10.0, "tapered", "RP", apex_diameter_mm=3.2)
    m_tap = build_parametric_implant_mesh(tapered_item, n_segments=24)
    assert m_tap.spec.apical_diameter_mm == 3.2
    assert m_tap.euler_characteristic == 2

    fsp = FspSize(
        "Brand", "Sys", "implant", "4.2/10.0", 4.2, 3.1, 10.0, 9.0, "platform",
        FspRing(5.5, 4.5, 5.0), "MIT-test",
    )
    m_fsp = build_parametric_implant_mesh(fsp, n_segments=24)
    assert m_fsp.spec.diameter_mm == 4.2 and m_fsp.spec.apical_diameter_mm == 3.1
    assert m_fsp.euler_characteristic == 2

    reviewed = ReviewedImplant("REV-1", 4.0, 3.0, 12.0)
    m_rev = build_parametric_implant_mesh(reviewed, n_segments=24)
    assert m_rev.spec.length_mm == 12.0 and m_rev.euler_characteristic == 2

    entry_dict = {
        "ref": "DICT-1",
        "diameter_mm": 4.0,
        "apical_diameter_mm": 3.2,
        "length_mm": 10.0,
        "collar_height_mm": 1.0,
        "platform_diameter_mm": 3.8,
        "apical_dome_height_mm": 0.6,
    }
    m_dict = build_parametric_implant_mesh(entry_dict, n_segments=24)
    assert m_dict.spec.collar_height_mm == 1.0 and m_dict.spec.platform_diameter_mm == 3.8
    assert m_dict.euler_characteristic == 2

    entry_ns = SimpleNamespace(
        catalog_ref="NS-1",
        diameter_mm=4.0,
        apex_diameter_mm=3.4,
        length_mm=8.5,
        collar_height_mm=0.5,
        platform_diameter_mm=4.0,
        apical_dome_height_mm=0.5,
    )
    m_ns = build_parametric_implant_mesh(entry_ns, n_segments=24)
    assert m_ns.spec.apical_diameter_mm == 3.4 and m_ns.euler_characteristic == 2


@pytest.mark.parametrize("seed", [11, 23, 47, 89, 131])
def test_parametric_mesh_se3_1000mm_invariance(seed: int):
    spec = ParametricImplantSpec(
        diameter_mm=4.3,
        apical_diameter_mm=3.1,
        length_mm=11.0,
        collar_height_mm=1.2,
        platform_diameter_mm=3.9,
        apical_dome_height_mm=0.9,
    )
    base = build_parametric_implant_mesh(spec, pose_lps=None, n_segments=36)
    pose = _random_se3(seed, translation_norm_mm=1000.0)
    moved = build_parametric_implant_mesh(spec, pose_lps=pose, n_segments=36)

    assert moved.euler_characteristic == 2
    assert moved.is_watertight is True
    assert moved.n_boundary_edges == 0
    assert moved.n_nonmanifold_edges == 0
    assert moved.n_zero_area_faces == 0
    assert moved.signed_volume_mm3 == pytest.approx(base.signed_volume_mm3, rel=1e-9, abs=1e-9)
    assert moved.surface_area_mm2 == pytest.approx(base.surface_area_mm2, rel=1e-9, abs=1e-9)
    assert np.array_equal(moved.faces, base.faces)

    inv = inverse_rigid(pose)
    recovered = (moved.vertices_lps @ inv[:3, :3].T) + inv[:3, 3]
    assert np.max(np.abs(recovered - base.vertices_lps)) < 1e-10


def test_parametric_mesh_immutability_and_metadata():
    spec = ParametricImplantSpec(4.0, 3.2, 10.0, collar_height_mm=1.0, platform_diameter_mm=3.8)
    mesh = build_parametric_implant_mesh(spec, n_segments=24)
    assert mesh.frame == "CBCT_LPS"
    assert mesh.status == "ESTIMATED"
    assert mesh.requires_doctor_confirmation is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.diameter_mm = 5.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        mesh.n_segments = 12  # type: ignore[misc]
    with pytest.raises(ValueError):
        mesh.vertices_lps[0, 0] = 999.0
    with pytest.raises(ValueError):
        mesh.faces[0, 0] = 0
    with pytest.raises(ValueError):
        mesh.pose_lps[0, 3] = 5.0


@pytest.mark.parametrize(
    "bad_val",
    [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), np.bool_(False), "4.0", 1 + 0j],
)
@pytest.mark.parametrize(
    "field_name",
    ["diameter_mm", "apical_diameter_mm", "length_mm", "collar_height_mm", "platform_diameter_mm", "apical_dome_height_mm"],
)
def test_parametric_spec_rejects_nan_inf_bool_npbool(field_name: str, bad_val: Any):
    kwargs: dict[str, Any] = {
        "diameter_mm": 4.0,
        "apical_diameter_mm": 3.0,
        "length_mm": 10.0,
        "collar_height_mm": 1.0,
        "platform_diameter_mm": 3.8,
        "apical_dome_height_mm": 0.5,
    }
    kwargs[field_name] = bad_val
    with pytest.raises((CatalogSelectError, CatalogError, ValueError)):
        ParametricImplantSpec(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"diameter_mm": 0.0, "apical_diameter_mm": 3.0, "length_mm": 10.0},
        {"diameter_mm": -4.0, "apical_diameter_mm": 3.0, "length_mm": 10.0},
        {"diameter_mm": 4.0, "apical_diameter_mm": 0.0, "length_mm": 10.0},
        {"diameter_mm": 4.0, "apical_diameter_mm": -1.0, "length_mm": 10.0},
        {"diameter_mm": 4.0, "apical_diameter_mm": 3.0, "length_mm": 0.0},
        {"diameter_mm": 4.0, "apical_diameter_mm": 3.0, "length_mm": -10.0},
        {"diameter_mm": 4.0, "apical_diameter_mm": 4.5, "length_mm": 10.0},  # apical > diameter
        {"diameter_mm": 4.0, "apical_diameter_mm": 3.0, "length_mm": 10.0, "collar_height_mm": -0.1},
        {"diameter_mm": 4.0, "apical_diameter_mm": 3.0, "length_mm": 10.0, "collar_height_mm": 10.0},
        {"diameter_mm": 4.0, "apical_diameter_mm": 3.0, "length_mm": 10.0, "collar_height_mm": 12.0},
        {"diameter_mm": 4.0, "apical_diameter_mm": 3.0, "length_mm": 10.0, "collar_height_mm": 1.0, "platform_diameter_mm": 0.0},
        {"diameter_mm": 4.0, "apical_diameter_mm": 3.0, "length_mm": 10.0, "collar_height_mm": 0.0, "platform_diameter_mm": 3.5},
        {"diameter_mm": 4.0, "apical_diameter_mm": 3.0, "length_mm": 10.0, "apical_dome_height_mm": -0.2},
        {"diameter_mm": 4.0, "apical_diameter_mm": 3.0, "length_mm": 10.0, "collar_height_mm": 6.0, "apical_dome_height_mm": 4.0},
    ],
)
def test_parametric_spec_rejects_nonpositive_and_invalid_ratios(kwargs: dict[str, Any]):
    with pytest.raises(CatalogSelectError):
        ParametricImplantSpec(**kwargs)


def test_parametric_mesh_rejects_nonrigid_reflection_bool_pose_and_bad_segments():
    spec = ParametricImplantSpec(4.0, 3.2, 10.0, collar_height_mm=1.0, platform_diameter_mm=3.8)
    bad_poses: list[Any] = [
        np.diag([-1.0, 1.0, 1.0, 1.0]),  # reflection det = -1
        np.diag([2.0, 2.0, 2.0, 1.0]),   # uniform scale
        np.array([[1, 0.2, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float),  # shear
        np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]], dtype=float),    # bad bottom row
        np.array([[1, 0, 0, float("nan")], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float),
        np.array([[1, 0, 0, float("inf")], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float),
        np.eye(4, dtype=bool),
        [[np.bool_(True), 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        _BoolArrayLike(),
        np.eye(3, dtype=float),
        "not-a-matrix",
    ]
    for bad_pose in bad_poses:
        with pytest.raises(CatalogSelectError):
            build_parametric_implant_mesh(spec, pose_lps=bad_pose, n_segments=24)

    for bad_seg in (0, 3, 7, -8, True, False, np.bool_(True), 36.0, "36"):
        with pytest.raises(CatalogSelectError):
            build_parametric_implant_mesh(spec, n_segments=bad_seg)  # type: ignore[arg-type]

    for bad_ref in (EvilStr("REF-1", "patient=Nguyen"), NestedEvilStr("R", "R2", "bad"), RaisingEvilStr("R")):
        with pytest.raises(CatalogSelectError):
            ParametricImplantSpec(4.0, 3.0, 10.0, catalog_ref=bad_ref)

    pin = FspSize("B", "S", "fixation_pin", "2.0/10.0", 2.0, 2.0, 10.0, 5.0, "p", FspRing(4, 2, 3), "MIT")
    with pytest.raises(CatalogSelectError):
        build_parametric_implant_mesh(pin)


def test_catalog_select_existing_apis_backward_compatible():
    assert issubclass(CatalogSelectError, CatalogError)
    assert issubclass(CatalogSelectError, ValueError)
    items = load_catalog(REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json")
    ranked = select_catalog_refs(items, 4.0, 10.0)
    assert ranked[0].diameter_mm == 4.0 and ranked[0].length_mm == 10.0
    assert catalog_subset_refs(ranked, top_n=2) == (ranked[0].ref, ranked[1].ref)
    cmp = compare_catalog_rankings(
        items, 4.0, 10.0, rel_tol_d=0.2, rel_tol_l=0.2, allow_wider=True, allow_longer=True
    )
    assert cmp.same_first is True


# ===========================================================================
# Part 2: PeriImplantBoneEnvelope & evaluate_peri_implant_bone_envelope
# ===========================================================================


def test_bone_envelope_analytical_cylinder_in_slab_exact_wall_thickness():
    # Voxels i=11..19 have centers x=-4..+4 => continuous iso-0.5 boundary at x = +-4.5 mm.
    # Implant cylinder radius = 2.0 mm => exact residual bone wall along +X and -X is 4.5 - 2.0 = 2.5 mm!
    mask, affine = _make_slab_mask(
        shape_kji=(32, 41, 31),
        x_bounds=(-4.0, 4.0),   # centers -4..+4 -> iso-0.5 face at +-4.5 mm
        y_bounds=(-12.0, 12.0), # centers -12..+12 -> iso-0.5 face at +-12.5 mm
        z_bounds=(-3.0, 14.0),
    )
    pose = np.eye(4, dtype=np.float64)
    env = evaluate_peri_implant_bone_envelope(
        pose,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=True,
    )
    assert isinstance(env, PeriImplantBoneEnvelope)
    assert env.status == "PASS"
    assert env.requires_doctor_confirmation is True
    assert env.fov_truncated is False
    assert env.bone_mask_empty is False
    assert env.unknown_reasons == ()
    assert env.total_rays == 24 * 5

    # Exact analytical wall thickness on +X and -X sectors (cardinal ray at 0 deg / 180 deg)
    assert env.sector("+X").min_wall_mm == pytest.approx(2.5, abs=1e-9)
    assert env.sector("-X").min_wall_mm == pytest.approx(2.5, abs=1e-9)
    assert env.sector("+X").mean_wall_mm == pytest.approx(env.sector("-X").mean_wall_mm, abs=1e-9)
    # +Y / -Y along slab stay inside bone for at least 6.0 mm (max_probe_mm)
    assert env.sector("+Y").min_wall_mm is not None and env.sector("+Y").min_wall_mm >= 4.0
    assert env.sector("-Y").min_wall_mm is not None and env.sector("-Y").min_wall_mm >= 4.0
    assert env.min_wall_mm == pytest.approx(2.5, abs=1e-9)
    assert env.dehiscence_fraction == 0.0
    assert env.fenestration_fraction == 0.0
    assert env.dehiscence_fenestration_fraction == 0.0
    assert env.below_min_wall_fraction == 0.0


def test_bone_envelope_tapered_implant_surface_radius_exact():
    # Slab iso-0.5 boundary at x = +-5.5 mm; tapered implant D=5.0 -> apical=3.0 over L=10.0.
    # Depths (n_depths=5): z = [1, 3, 5, 7, 9] mm; r(1.0) = 2.5 - 0.1*(1) = 2.4 mm => exact min wall = 3.1 mm!
    mask, affine = _make_slab_mask(x_bounds=(-5.0, 5.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    env = evaluate_peri_implant_bone_envelope(
        np.eye(4, dtype=np.float64),
        diameter_mm=5.0,
        apical_diameter_mm=3.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env.status == "PASS"
    assert env.sector("+X").min_wall_mm == pytest.approx(3.1, abs=1e-9)
    assert env.sector("-X").min_wall_mm == pytest.approx(3.1, abs=1e-9)
    assert env.min_wall_mm == pytest.approx(3.1, abs=1e-9)


def test_bone_envelope_asymmetric_thin_wall_obeys_caller_threshold():
    # +X iso-0.5 face at +3.5 mm (wall = 1.5 mm for R=2.0), -X iso-0.5 face at -5.5 mm (wall = 3.5 mm).
    mask, affine = _make_slab_mask(x_bounds=(-5.0, 3.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    env_pass = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        mask_certified=True,
    )
    assert env_pass.status == "PASS"
    assert env_pass.sector("+X").min_wall_mm == pytest.approx(1.5, abs=1e-9)
    assert env_pass.sector("-X").min_wall_mm == pytest.approx(3.5, abs=1e-9)

    env_fail = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=2.0,
        max_probe_mm=6.0,
        mask_certified=True,
    )
    assert env_fail.status == "FAIL"
    assert env_fail.dehiscence_fenestration_fraction == 0.0
    assert env_fail.sector("+X").below_min_wall_fraction is not None
    assert env_fail.sector("+X").below_min_wall_fraction > 0.0
    assert env_fail.sector("-X").below_min_wall_fraction == 0.0


def test_bone_envelope_buccal_dehiscence_detection():
    mask, affine = _make_slab_mask(x_bounds=(-5.0, 5.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    # Carve out coronal +X buccal bone (z <= 4.0 mm, x >= 1.0 mm) to expose coronal buccal implant surface!
    nk, nj, ni = mask.shape
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    xs = affine[0, 3] + affine[0, 0] * ii
    zs = affine[2, 3] + affine[2, 2] * kk
    mask[(xs >= 1.0) & (zs <= 4.0)] = False

    env = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.0,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env.status == "FAIL"
    pos_x = env.sector("+X")
    neg_x = env.sector("-X")
    assert pos_x.min_wall_mm == pytest.approx(0.0, abs=1e-9)
    assert pos_x.dehiscence_fraction is not None and pos_x.dehiscence_fraction > 0.0
    assert pos_x.fenestration_fraction == 0.0
    assert pos_x.dehiscence_fenestration_fraction == pytest.approx(pos_x.dehiscence_fraction, abs=1e-12)
    assert neg_x.dehiscence_fenestration_fraction == 0.0
    assert neg_x.min_wall_mm == pytest.approx(3.5, abs=1e-9)
    assert env.dehiscence_fraction is not None and env.dehiscence_fraction > 0.0
    assert env.fenestration_fraction == 0.0


def test_bone_envelope_buccal_fenestration_detection():
    mask, affine = _make_slab_mask(x_bounds=(-5.0, 5.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    # Keep coronal crest intact (z < 4.0), carve a mid-root buccal window (4.0 <= z <= 6.0, x >= 1.0)!
    nk, nj, ni = mask.shape
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    xs = affine[0, 3] + affine[0, 0] * ii
    zs = affine[2, 3] + affine[2, 2] * kk
    mask[(xs >= 1.0) & (zs >= 4.0) & (zs <= 6.0)] = False

    env = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.0,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env.status == "FAIL"
    pos_x = env.sector("+X")
    assert pos_x.min_wall_mm == pytest.approx(0.0, abs=1e-9)
    assert pos_x.dehiscence_fraction == 0.0
    assert pos_x.fenestration_fraction is not None and pos_x.fenestration_fraction > 0.0
    assert pos_x.dehiscence_fenestration_fraction == pytest.approx(pos_x.fenestration_fraction, abs=1e-12)


@pytest.mark.parametrize("seed", [7, 19, 41, 73, 109])
def test_bone_envelope_se3_1000mm_invariance(seed: int):
    # Asymmetric slab + coronal buccal dehiscence -> tests both finite walls & 0.0 dehiscence under SE(3).
    mask, affine = _make_slab_mask(x_bounds=(-5.0, 4.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    nk, nj, ni = mask.shape
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    xs = affine[0, 3] + affine[0, 0] * ii
    zs = affine[2, 3] + affine[2, 2] * kk
    mask[(xs >= 1.5) & (zs <= 2.0)] = False

    base_pose = np.eye(4, dtype=np.float64)
    base = evaluate_peri_implant_bone_envelope(
        base_pose,
        diameter_mm=4.2,
        apical_diameter_mm=3.2,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=True,
    )
    t_se3 = _random_se3(seed, translation_norm_mm=1000.0)
    moved = evaluate_peri_implant_bone_envelope(
        t_se3 @ base_pose,
        diameter_mm=4.2,
        apical_diameter_mm=3.2,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=t_se3 @ affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=True,
    )

    assert moved.status == base.status
    assert moved.fov_truncated == base.fov_truncated
    assert moved.fov_truncated_rays == base.fov_truncated_rays
    assert moved.min_wall_mm == pytest.approx(base.min_wall_mm, abs=1e-9)
    assert moved.mean_wall_mm == pytest.approx(base.mean_wall_mm, abs=1e-9)
    assert moved.dehiscence_fraction == pytest.approx(base.dehiscence_fraction, abs=1e-12)
    assert moved.fenestration_fraction == pytest.approx(base.fenestration_fraction, abs=1e-12)
    assert moved.dehiscence_fenestration_fraction == pytest.approx(base.dehiscence_fenestration_fraction, abs=1e-12)
    assert moved.below_min_wall_fraction == pytest.approx(base.below_min_wall_fraction, abs=1e-12)
    for name in SECTOR_NAMES:
        sb, sm = base.sector(name), moved.sector(name)
        assert sm.min_wall_mm == pytest.approx(sb.min_wall_mm, abs=1e-9)
        assert sm.mean_wall_mm == pytest.approx(sb.mean_wall_mm, abs=1e-9)
        assert sm.dehiscence_fenestration_fraction == pytest.approx(sb.dehiscence_fenestration_fraction, abs=1e-12)


def test_bone_envelope_anisotropic_labelmap_and_affine_mismatch():
    mask, affine = _make_slab_mask(
        shape_kji=(24, 51, 51),
        spacing_xyz=(0.5, 0.5, 1.0),
        origin_lps=(-12.5, -12.5, -5.0),
        x_bounds=(-4.0, 4.0),   # spacing 0.5 -> iso-0.5 boundary at +-4.25 mm!
        y_bounds=(-9.0, 9.0),
        z_bounds=(-3.0, 14.0),
    )
    t_rot = _random_se3(55, translation_norm_mm=50.0)
    rot_aff = t_rot @ affine
    lm = LabelMap(mask, rot_aff)
    env = evaluate_peri_implant_bone_envelope(
        t_rot,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=lm,
        bone_affine=rot_aff,
        min_wall_thickness_mm=1.5,
        max_probe_mm=5.0,
        mask_certified=True,
    )
    assert env.status == "PASS"
    assert env.sector("+X").min_wall_mm == pytest.approx(2.25, abs=1e-9)
    assert env.sector("-X").min_wall_mm == pytest.approx(2.25, abs=1e-9)

    bad_aff = rot_aff.copy()
    bad_aff[0, 3] += 0.5
    with pytest.raises(BoneAuditError, match="match"):
        evaluate_peri_implant_bone_envelope(
            t_rot,
            diameter_mm=4.0,
            apical_diameter_mm=4.0,
            length_mm=10.0,
            bone_mask=lm,
            bone_affine=bad_aff,
            min_wall_thickness_mm=1.5,
            max_probe_mm=5.0,
        )


def test_bone_envelope_fov_truncation_fails_closed_unknown():
    # Bone fills all the way to +X FOV edge (x = +5.0 mm = i_max), while max_probe_mm = 6.0 mm reaches x = 8.0 mm.
    mask, affine = _make_slab_mask(
        shape_kji=(32, 41, 21),
        origin_lps=(-15.0, -20.0, -6.0),  # i=0..20 => x in [-15, +5]
        x_bounds=(-5.0, 5.0),             # +X touches i=20 FOV face!
        y_bounds=(-12.0, 12.0),
        z_bounds=(-3.0, 14.0),
    )
    env = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        mask_certified=True,
    )
    assert env.status == "UNKNOWN"
    assert env.fov_truncated is True
    assert env.fov_truncated_rays > 0
    assert "fov_truncated" in env.unknown_reasons
    assert env.min_wall_mm is None
    assert env.mean_wall_mm is None
    assert env.sector("+X").fov_truncated_rays > 0
    assert env.sector("+X").min_wall_mm is None
    assert env.sector("-X").fov_truncated_rays == 0
    assert env.sector("-X").min_wall_mm == pytest.approx(3.5, abs=1e-9)
    assert env.requires_doctor_confirmation is True


def test_bone_envelope_terminating_before_fov_edge_is_not_truncated():
    # +X FOV edge at x = +7.0, bone ends at x = +4.5 (wall = 2.5 mm), max_probe = 10.0 extends to x = +12.0.
    # Because rays exit bone at x = +4.5 BEFORE leaving FOV at x = +7.0, they are NOT FOV-truncated!
    mask, affine = _make_slab_mask(
        shape_kji=(32, 41, 23),
        origin_lps=(-15.0, -20.0, -6.0),  # x in [-15, +7]
        x_bounds=(-4.0, 4.0),             # iso-0.5 boundary at +-4.5 mm (strictly inside FOV!)
        y_bounds=(-8.0, 8.0),             # iso-0.5 boundary at +-8.5 mm (strictly inside FOV!)
        z_bounds=(-3.0, 14.0),
    )
    env = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=10.0,
        mask_certified=True,
    )
    assert env.fov_truncated is False
    assert env.fov_truncated_rays == 0
    assert env.status == "PASS"
    assert env.sector("+X").min_wall_mm == pytest.approx(2.5, abs=1e-9)


def test_bone_envelope_implant_outside_fov_unknown():
    mask, affine = _make_slab_mask()
    far_pose = np.eye(4, dtype=np.float64)
    far_pose[:3, 3] = [500.0, 500.0, 500.0]
    env = evaluate_peri_implant_bone_envelope(
        far_pose,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=5.0,
        mask_certified=True,
    )
    assert env.status == "UNKNOWN"
    assert env.fov_truncated is True
    assert env.fov_truncated_rays == env.total_rays
    assert env.requires_doctor_confirmation is True


def test_bone_envelope_mask_certified_false_fails_closed_unknown():
    mask, affine = _make_slab_mask(x_bounds=(-5.0, 5.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    env = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        mask_certified=False,
    )
    assert env.status == "UNKNOWN"
    assert env.mask_certified is False
    assert env.unknown_reasons == ("mask_not_certified",)
    assert env.requires_doctor_confirmation is True
    assert env.min_wall_mm == pytest.approx(3.5, abs=1e-9)  # raw measurement visible, never PASS


def test_bone_envelope_empty_mask_fails_closed_unknown():
    empty = np.zeros((20, 20, 20), dtype=bool)
    affine = np.eye(4, dtype=np.float64)
    env = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=3.5,
        length_mm=10.0,
        bone_mask=empty,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        mask_certified=True,
    )
    assert env.status == "UNKNOWN"
    assert env.bone_mask_empty is True
    assert env.unknown_reasons == ("bone_mask_empty",)
    assert env.min_wall_mm is None
    assert env.dehiscence_fenestration_fraction is None
    assert env.requires_doctor_confirmation is True
    assert all(sec.min_wall_mm is None and sec.valid_ray_count == 0 for sec in env.sectors)


def test_bone_envelope_mandatory_thresholds_zero_defaults():
    mask, affine = _make_slab_mask()
    with pytest.raises(TypeError):
        evaluate_peri_implant_bone_envelope(  # type: ignore[call-arg]
            np.eye(4),
            diameter_mm=4.0,
            apical_diameter_mm=4.0,
            length_mm=10.0,
            bone_mask=mask,
            bone_affine=affine,
            max_probe_mm=6.0,
        )
    with pytest.raises(TypeError):
        evaluate_peri_implant_bone_envelope(  # type: ignore[call-arg]
            np.eye(4),
            diameter_mm=4.0,
            apical_diameter_mm=4.0,
            length_mm=10.0,
            bone_mask=mask,
            bone_affine=affine,
            min_wall_thickness_mm=1.5,
        )


@pytest.mark.parametrize(
    "bad_val",
    [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), np.bool_(False)],
)
@pytest.mark.parametrize(
    "param_name",
    ["diameter_mm", "apical_diameter_mm", "length_mm", "min_wall_thickness_mm", "max_probe_mm", "step_mm"],
)
def test_bone_envelope_rejects_nan_inf_bool_npbool_params(param_name: str, bad_val: Any):
    mask, affine = _make_slab_mask()
    kwargs: dict[str, Any] = {
        "diameter_mm": 4.0,
        "apical_diameter_mm": 3.5,
        "length_mm": 10.0,
        "bone_mask": mask,
        "bone_affine": affine,
        "min_wall_thickness_mm": 1.5,
        "max_probe_mm": 6.0,
        "step_mm": 0.25,
    }
    kwargs[param_name] = bad_val
    with pytest.raises((BoneAuditError, GeometryError)):
        evaluate_peri_implant_bone_envelope(np.eye(4), **kwargs)


def test_bone_envelope_rejects_nonrigid_pose_and_bad_masks_and_counts():
    mask, affine = _make_slab_mask()
    base_kw: dict[str, Any] = dict(
        diameter_mm=4.0,
        apical_diameter_mm=3.5,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
    )
    for bad_pose in (
        np.diag([-1.0, 1.0, 1.0, 1.0]),
        np.diag([1.5, 1.5, 1.5, 1.0]),
        np.eye(4, dtype=bool),
        _BoolArrayLike(),
        np.array([[1, 0, 0, float("nan")], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
    ):
        with pytest.raises(BoneAuditError):
            evaluate_peri_implant_bone_envelope(bad_pose, **base_kw)

    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "bone_affine": np.eye(4, dtype=bool)})
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "bone_mask": mask.astype(np.uint8)})
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "bone_mask": mask[0]})
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "apical_diameter_mm": 4.5})
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "max_probe_mm": 1.0})
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "n_angles": 3})
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "n_angles": True})
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "n_depths": 0})
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "mask_certified": np.bool_(True)})  # type: ignore[arg-type]
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "mask_certified": 1})  # type: ignore[arg-type]


# ===========================================================================
# Part 3: PHI-free implant_bone_envelope_summary & ReviewGraph immutability
# ===========================================================================


def test_envelope_summary_pass_fail_unknown_and_allow_nan_false():
    mask, affine = _make_slab_mask(x_bounds=(-4.0, 4.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    for certified, thresh, expected_status in (
        (True, 1.5, "PASS"),
        (True, 3.0, "FAIL"),
        (False, 1.5, "UNKNOWN"),
    ):
        env = evaluate_peri_implant_bone_envelope(
            np.eye(4),
            diameter_mm=4.0,
            apical_diameter_mm=4.0,
            length_mm=10.0,
            bone_mask=mask,
            bone_affine=affine,
            min_wall_thickness_mm=thresh,
            max_probe_mm=6.0,
            mask_certified=certified,
        )
        summary = implant_bone_envelope_summary(env)
        assert summary["schema"] == ENVELOPE_SUMMARY_SCHEMA
        assert summary["frame"] == "CBCT_LPS"
        assert summary["label"] == "ESTIMATED"
        assert summary["review_status"] == "draft_ai"
        assert summary["requires_doctor_confirmation"] is True
        assert summary["approval_implied"] is False
        assert summary["status"] == expected_status
        assert set(summary["sectors"].keys()) == set(SECTOR_NAMES)

        raw = json.dumps(summary, allow_nan=False, sort_keys=True)
        parsed = json.loads(raw)
        assert parsed == summary
        # Pure builtin types only (no numpy scalars)
        assert type(summary["min_wall_mm"]) is float
        assert type(summary["total_rays"]) is int
        assert type(summary["requires_doctor_confirmation"]) is bool
        assert type(summary["status"]) is str


def test_envelope_summary_rejects_evil_str_subclasses():
    mask, affine = _make_slab_mask()
    base = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        mask_certified=False,
    )
    hostile_strs = [
        EvilStr("UNKNOWN", "patient=Nguyen Van A"),
        NestedEvilStr("UNKNOWN", "UNKNOWN", "/" + "Users/secret/case"),
        RaisingEvilStr("UNKNOWN"),
        FlipFlopEvilStr("UNKNOWN", "0901234567"),
    ]
    for hs in hostile_strs:
        for field_name in ("status", "frame", "label", "review_status"):
            bad = dataclasses.replace(base, **{field_name: hs})
            with pytest.raises(PlacementEditError) as exc_info:
                implant_bone_envelope_summary(bad)
            assert "Nguyen" not in str(exc_info.value)
            assert "0901234567" not in str(exc_info.value)

        bad_reason = dataclasses.replace(base, unknown_reasons=(EvilStr("mask_not_certified", "patient=Bob"),))
        with pytest.raises(PlacementEditError):
            implant_bone_envelope_summary(bad_reason)

    bad_sec = dataclasses.replace(base.sectors[0], sector=EvilStr("+X", "patient=Alice"))
    bad_env_sec = dataclasses.replace(base, sectors=(bad_sec,) + base.sectors[1:])
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(bad_env_sec)


def test_envelope_summary_rejects_bool_npbool_nan_inf_and_forged_states():
    mask, affine = _make_slab_mask()
    base = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        mask_certified=True,
    )
    for bad_obj in (None, {}, [], "PASS", 123):
        with pytest.raises(PlacementEditError):
            implant_bone_envelope_summary(bad_obj)

    for bad_num in (True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), -0.5):
        with pytest.raises(PlacementEditError):
            implant_bone_envelope_summary(dataclasses.replace(base, min_wall_mm=bad_num))

    for bad_sec_num in (True, np.bool_(False), float("nan"), float("inf")):
        bad_sec = dataclasses.replace(base.sectors[0], mean_wall_mm=bad_sec_num)
        with pytest.raises(PlacementEditError):
            implant_bone_envelope_summary(dataclasses.replace(base, sectors=(bad_sec,) + base.sectors[1:]))

    # np.bool_ on bool flags and forged states
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, requires_doctor_confirmation=False))
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, mask_certified=np.bool_(True)))  # type: ignore[arg-type]
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, status="PASS", mask_certified=False))
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, status="PASS", min_wall_mm=0.2))
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, n_angles=True))  # type: ignore[arg-type]


def test_review_graph_immutable_across_mesh_audit_and_summary():
    g = ReviewGraph()
    g.add(Artifact("cbct", "volume", version=1, state="draft_ai"))
    g.add(Artifact("seg", "segmentation", version=1, state="draft_ai", depends_on=["cbct"]))
    g.add(Artifact("implant_candidates", "plan", version=1, state="draft_ai", depends_on=["seg"]))
    g.add(Artifact("report", "pdf", version=1, state="draft_ai", depends_on=["implant_candidates"]))

    snap_arts = {aid: (a.version, a.state, list(a.depends_on)) for aid, a in g.a.items()}
    snap_log = [dict(entry) for entry in g.log]

    spec = ParametricImplantSpec(4.0, 3.2, 10.0, collar_height_mm=1.0, platform_diameter_mm=3.8)
    mesh = build_parametric_implant_mesh(spec, n_segments=24)
    assert mesh.requires_doctor_confirmation is True

    mask, affine = _make_slab_mask()
    env = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=spec.diameter_mm,
        apical_diameter_mm=spec.apical_diameter_mm,
        length_mm=spec.length_mm,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        mask_certified=True,
    )
    summary = implant_bone_envelope_summary(env)
    assert summary["requires_doctor_confirmation"] is True
    assert summary["approval_implied"] is False

    assert {aid: (a.version, a.state, list(a.depends_on)) for aid, a in g.a.items()} == snap_arts
    assert g.log == snap_log
    assert g.can_render("report") is False


def test_parametric_mesh_tapered_frustum_no_collar_no_dome_exact_volume():
    spec = ParametricImplantSpec(
        diameter_mm=4.6,
        apical_diameter_mm=3.0,
        length_mm=12.0,
        collar_height_mm=0.0,
        platform_diameter_mm=4.6,
        apical_dome_height_mm=0.0,
    )
    mesh = build_parametric_implant_mesh(spec, n_segments=36)
    rb, ra, length = 2.3, 1.5, 12.0
    exact_frustum = (math.pi * length / 3.0) * (rb * rb + rb * ra + ra * ra)
    ngon_frustum = (36 / 2.0) * math.sin(2.0 * math.pi / 36.0) * (length / 3.0) * (rb * rb + rb * ra + ra * ra)
    assert mesh.euler_characteristic == 2
    assert mesh.n_boundary_edges == 0
    assert mesh.n_nonmanifold_edges == 0
    assert mesh.n_zero_area_faces == 0
    assert mesh.analytical_volume_mm3 == pytest.approx(exact_frustum, rel=1e-12)
    assert mesh.signed_volume_mm3 == pytest.approx(ngon_frustum, rel=1e-11)


def test_parametric_mesh_min_segments_boundary_and_radius_at_depth_bounds():
    spec = ParametricImplantSpec(
        diameter_mm=4.0,
        apical_diameter_mm=3.0,
        length_mm=10.0,
        collar_height_mm=1.0,
        platform_diameter_mm=3.6,
        apical_dome_height_mm=0.8,
    )
    mesh = build_parametric_implant_mesh(spec, n_segments=8)
    assert mesh.n_segments == 8
    assert mesh.euler_characteristic == 2
    assert mesh.is_watertight is True
    assert mesh.n_boundary_edges == 0
    assert mesh.n_nonmanifold_edges == 0
    assert mesh.n_zero_area_faces == 0
    assert mesh.signed_volume_mm3 > 0.0

    for bad_z in (-0.1, 10.01, float("nan"), float("inf"), True, np.bool_(False)):
        with pytest.raises(CatalogSelectError):
            spec.radius_at_depth(bad_z)  # type: ignore[arg-type]


def test_bone_envelope_minimal_four_angles_and_single_depth():
    mask, affine = _make_slab_mask(x_bounds=(-4.0, 4.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    env = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        n_angles=4,
        n_depths=1,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env.status == "PASS"
    assert env.total_rays == 4
    assert all(sec.ray_count == 1 for sec in env.sectors)
    assert env.sector("+X").min_wall_mm == pytest.approx(2.5, abs=1e-9)
    assert env.sector("-X").min_wall_mm == pytest.approx(2.5, abs=1e-9)


def test_bone_envelope_non_multiple_step_reaches_exact_max_probe():
    mask, affine = _make_slab_mask(x_bounds=(-8.0, 8.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    env = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=3.0,
        n_angles=8,
        n_depths=3,
        step_mm=0.4,  # 3.0 is not an integer multiple of 0.4
        mask_certified=True,
    )
    assert env.status == "PASS"
    assert env.fov_truncated is False
    assert env.probe_saturated_rays == env.total_rays
    assert env.min_wall_mm == pytest.approx(3.0, abs=1e-9)


def test_envelope_summary_rejects_sector_and_reason_tampering():
    mask, affine = _make_slab_mask()
    base = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        mask_certified=False,
    )
    # Free-text / PHI reason string rejected by allowlist
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, unknown_reasons=("patient_name_leak",)))
    # Duplicate sector names rejected
    dup_sec = (base.sectors[0], base.sectors[0], base.sectors[2], base.sectors[3])
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, sectors=dup_sec))
    # Missing sector rejected
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, sectors=base.sectors[:3]))
    # Inconsistent fov_truncated flag vs ray count rejected
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, fov_truncated=True, fov_truncated_rays=0))
    # Inconsistent total_rays rejected
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(base, total_rays=base.total_rays + 1))


# ===========================================================================
# Part 4: Real anonymized CBCT smoke (real_lower & real_upper)
# ===========================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_lower_and_real_upper_mesh_and_bone_envelope_smoke(case_key: str):
    bdir = _find_real_bundle_dir(case_key)
    if bdir is None:
        pytest.skip(f"Real demo bundle {case_key} not available on disk")

    bundle = attach_segmentation(load_real_bundle(bdir), load_segmentation(bdir))
    bone_key = "mandible" if bundle.pathway == "mandible" else "maxilla_skull"
    bone_mask = np.asarray(bundle.masks[bone_key], dtype=bool)
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    assert bone_mask.any()

    # Select a deterministic voxel inside the segmented jaw bone as a research probe site.
    k_idx, j_idx, i_idx = np.nonzero(bone_mask)
    mid = len(k_idx) // 2
    probe_ijk = np.array([float(i_idx[mid]), float(j_idx[mid]), float(k_idx[mid])], dtype=np.float64)
    probe_lps = affine[:3, :3] @ probe_ijk + affine[:3, 3]

    pose = np.eye(4, dtype=np.float64)
    if bundle.pathway == "mandible":
        # Flip +Z apical downward while preserving right-handedness (det = +1).
        pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = probe_lps

    spec = ParametricImplantSpec(
        diameter_mm=4.0,
        apical_diameter_mm=3.2,
        length_mm=10.0,
        collar_height_mm=1.0,
        platform_diameter_mm=3.8,
        apical_dome_height_mm=0.6,
    )
    mesh = build_parametric_implant_mesh(spec, pose_lps=pose, n_segments=36)
    assert mesh.euler_characteristic == 2
    assert mesh.is_watertight is True
    assert mesh.n_boundary_edges == 0
    assert mesh.n_nonmanifold_edges == 0
    assert mesh.n_zero_area_faces == 0
    assert mesh.signed_volume_mm3 > 0.0

    # Real AI segmentation is draft_ai (mask_certified=False) -> MUST fail closed to UNKNOWN!
    env = evaluate_peri_implant_bone_envelope(
        pose,
        diameter_mm=spec.diameter_mm,
        apical_diameter_mm=spec.apical_diameter_mm,
        length_mm=spec.length_mm,
        bone_mask=bone_mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=False,
    )
    assert env.status == "UNKNOWN"
    assert env.requires_doctor_confirmation is True
    assert "mask_not_certified" in env.unknown_reasons

    # SE(3) 1000 mm invariance on real CBCT volume!
    t_se3 = _random_se3(2026 if case_key == "real_lower" else 2027, translation_norm_mm=1000.0)
    env_moved = evaluate_peri_implant_bone_envelope(
        t_se3 @ pose,
        diameter_mm=spec.diameter_mm,
        apical_diameter_mm=spec.apical_diameter_mm,
        length_mm=spec.length_mm,
        bone_mask=bone_mask,
        bone_affine=t_se3 @ affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=False,
    )
    assert env_moved.status == env.status
    assert env_moved.fov_truncated == env.fov_truncated
    if env.min_wall_mm is not None:
        assert env_moved.min_wall_mm == pytest.approx(env.min_wall_mm, abs=1e-9)

    summary = implant_bone_envelope_summary(env)
    assert summary["status"] == "UNKNOWN"
    assert summary["label"] == "ESTIMATED"
    assert summary["review_status"] == "draft_ai"
    assert summary["requires_doctor_confirmation"] is True
    assert summary["approval_implied"] is False
    raw = json.dumps(summary, allow_nan=False)
    assert ("/" + "Users/") not in raw
    assert case_key not in raw


# ===========================================================================
# Part 5: AUDIT-V287 R2 Regression Tests (P1-1, P2-1..3, P3-1..2)
# ===========================================================================


def test_r2_p1_1_summary_rejects_all_forged_contradictory_envelopes():
    mask, affine = _make_slab_mask(x_bounds=(-4.0, 4.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    env_pass = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        mask_certified=True,
    )
    assert env_pass.status == "PASS"

    # (a) Subclass of PeriImplantBoneEnvelope rejected (exact type check)
    class _ForgedEnvelope(PeriImplantBoneEnvelope):
        pass

    forged_sub = _ForgedEnvelope(**{f.name: getattr(env_pass, f.name) for f in dataclasses.fields(env_pass)})
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(forged_sub)

    # (b) Forged sector FOV truncation while top-level claims PASS
    trunc_sec = dataclasses.replace(
        env_pass.sectors[0],
        valid_ray_count=0,
        fov_truncated_rays=env_pass.sectors[0].ray_count,
        min_wall_mm=None,
        mean_wall_mm=None,
        dehiscence_fraction=None,
        fenestration_fraction=None,
        dehiscence_fenestration_fraction=None,
        below_min_wall_fraction=None,
    )
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(env_pass, sectors=(trunc_sec,) + env_pass.sectors[1:]))

    # (c) Forged sector dehiscence / below-threshold wall while top-level claims PASS
    deh_sec = dataclasses.replace(
        env_pass.sectors[0],
        min_wall_mm=0.0,
        dehiscence_fraction=1.0,
        fenestration_fraction=0.0,
        dehiscence_fenestration_fraction=1.0,
        below_min_wall_fraction=1.0,
    )
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(env_pass, sectors=(deh_sec,) + env_pass.sectors[1:]))

    thin_sec = dataclasses.replace(
        env_pass.sectors[0],
        min_wall_mm=0.5,
        below_min_wall_fraction=0.5,
    )
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(env_pass, sectors=(thin_sec,) + env_pass.sectors[1:]))

    # (d) Non-empty unknown_reasons with status="PASS"
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(
            dataclasses.replace(env_pass, unknown_reasons=("mask_not_certified", "fov_truncated"))
        )

    # (e) Wall exceeding max_probe_mm
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(env_pass, min_wall_mm=999.0, mean_wall_mm=999.0))

    # (f) probe_saturated_rays + fov_truncated_rays > total_rays
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(
            dataclasses.replace(
                env_pass,
                status="UNKNOWN",
                fov_truncated=True,
                fov_truncated_rays=10,
                probe_saturated_rays=env_pass.total_rays,
                unknown_reasons=("fov_truncated",),
                min_wall_mm=None,
                mean_wall_mm=None,
                dehiscence_fraction=None,
                fenestration_fraction=None,
                dehiscence_fenestration_fraction=None,
                below_min_wall_fraction=None,
            )
        )

    # (g) dehiscence + fenestration != dehiscence_fenestration_fraction
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(
            dataclasses.replace(
                env_pass,
                dehiscence_fraction=0.2,
                fenestration_fraction=0.2,
                dehiscence_fenestration_fraction=0.9,
            )
        )

    # (h) status="FAIL" with passing measurements or None wall
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(env_pass, status="FAIL"))
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(dataclasses.replace(env_pass, status="FAIL", min_wall_mm=None))

    # (i) fov_truncated=True or bone_mask_empty=True with non-None top-level wall
    with pytest.raises(PlacementEditError):
        implant_bone_envelope_summary(
            dataclasses.replace(
                env_pass,
                status="UNKNOWN",
                bone_mask_empty=True,
                unknown_reasons=("bone_mask_empty",),
                min_wall_mm=5.0,
            )
        )

    # (j) Valid non-divisible n_angles (5) still passes exact weighted sector cross-check
    env_n5 = evaluate_peri_implant_bone_envelope(
        np.eye(4),
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
        n_angles=5,
        n_depths=3,
        mask_certified=True,
    )
    summ_n5 = implant_bone_envelope_summary(env_n5)
    assert summ_n5["status"] == "PASS" and summ_n5["total_rays"] == 15


def test_r2_p2_1_recursive_bool_rejected_in_userlist_and_deque():
    spec = ParametricImplantSpec(4.0, 3.2, 10.0, collar_height_mm=1.0, platform_diameter_mm=3.8)
    mask, affine = _make_slab_mask()
    base_kw: dict[str, Any] = dict(
        diameter_mm=4.0,
        apical_diameter_mm=3.5,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
    )

    ul_bool = UserList([
        UserList([True, 0.0, 0.0, 0.0]),
        UserList([0.0, 1.0, 0.0, 0.0]),
        UserList([0.0, 0.0, 1.0, 0.0]),
        UserList([0.0, 0.0, 0.0, 1.0]),
    ])
    dq_npbool = deque([
        deque([np.bool_(True), 0.0, 0.0, 0.0]),
        deque([0.0, 1.0, 0.0, 0.0]),
        deque([0.0, 0.0, 1.0, 0.0]),
        deque([0.0, 0.0, 0.0, 1.0]),
    ])
    for bad_mat in (ul_bool, dq_npbool):
        with pytest.raises(CatalogSelectError):
            build_parametric_implant_mesh(spec, pose_lps=bad_mat, n_segments=24)
        with pytest.raises(BoneAuditError):
            evaluate_peri_implant_bone_envelope(bad_mat, **base_kw)
        with pytest.raises(BoneAuditError):
            evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "bone_affine": bad_mat})

    # Clean UserList / deque of pure floats still accepted
    dq_clean = deque([
        deque([1.0, 0.0, 0.0, 0.0]),
        deque([0.0, 1.0, 0.0, 0.0]),
        deque([0.0, 0.0, 1.0, 0.0]),
        deque([0.0, 0.0, 0.0, 1.0]),
    ])
    mesh_ok = build_parametric_implant_mesh(spec, pose_lps=dq_clean, n_segments=24)
    assert mesh_ok.euler_characteristic == 2


def test_r2_p2_2_oom_caps_and_huge_int_overflow_fail_closed():
    spec = ParametricImplantSpec(4.0, 3.2, 10.0)
    for bad_seg in (513, 10**400):
        with pytest.raises(CatalogSelectError):
            build_parametric_implant_mesh(spec, n_segments=bad_seg)
    with pytest.raises(CatalogSelectError):
        ParametricImplantSpec(10**400, 3.0, 10.0)  # type: ignore[arg-type]

    mask, affine = _make_slab_mask()
    base_kw: dict[str, Any] = dict(
        diameter_mm=4.0,
        apical_diameter_mm=3.5,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1.5,
        max_probe_mm=6.0,
    )
    for bad_ang in (721, 10**400):
        with pytest.raises(BoneAuditError):
            evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "n_angles": bad_ang})
    for bad_dep in (257, 10**400):
        with pytest.raises(BoneAuditError):
            evaluate_peri_implant_bone_envelope(np.eye(4), **{**base_kw, "n_depths": bad_dep})
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(
            np.eye(4), **{**base_kw, "max_probe_mm": 100.0, "step_mm": 0.001}
        )
    with pytest.raises(BoneAuditError):
        evaluate_peri_implant_bone_envelope(
            np.eye(4), **{**base_kw, "max_probe_mm": 1e300, "step_mm": 1e-300}
        )


def test_r2_p2_3_and_p3_2_sub_ulp_dome_and_infinite_analytical_volume_rejected():
    # P2-3: sub-ULP dome where length - dome == length in float64
    with pytest.raises(CatalogSelectError):
        ParametricImplantSpec(
            diameter_mm=4.0,
            apical_diameter_mm=0.2,
            length_mm=1.0,
            collar_height_mm=1.0 - 2.0**-53,
            platform_diameter_mm=4.0,
            apical_dome_height_mm=0.4 * 2.0**-53,
        )
    with pytest.raises(CatalogSelectError):
        ParametricImplantSpec(
            diameter_mm=4.0,
            apical_diameter_mm=3.0,
            length_mm=1.0,
            collar_height_mm=0.0,
            apical_dome_height_mm=1e-18,
        )
    # P3-2: overflow in analytical_volume_mm3 rejected at spec construction
    with pytest.raises(CatalogSelectError):
        ParametricImplantSpec(1e150, 1e150, 1e150)


def test_r2_p3_1_tiny_threshold_never_passes_with_nonzero_dehiscence():
    # Construct a slab whose +X iso-0.5 boundary sits at x = 2.0 + 5e-10 mm (tiny positive wall < 1e-9).
    mask, affine = _make_slab_mask(x_bounds=(-5.0, 2.0), y_bounds=(-12.0, 12.0), z_bounds=(-3.0, 14.0))
    # Shift implant +X so surface x = 2.0 + 0.5 - 5e-10 = 2.5 - 5e-10 (exact wall = 5e-10 mm).
    pose = np.eye(4, dtype=np.float64)
    pose[0, 3] = 0.5 - 5e-10
    env_tiny = evaluate_peri_implant_bone_envelope(
        pose,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1e-10,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=True,
    )
    # Wall is 5e-10 >= 1e-10 -> PASS MUST have dehiscence == 0.0 and below_min_wall == 0.0!
    assert env_tiny.status == "PASS"
    assert env_tiny.dehiscence_fraction == 0.0
    assert env_tiny.fenestration_fraction == 0.0
    assert env_tiny.below_min_wall_fraction == 0.0
    assert implant_bone_envelope_summary(env_tiny)["status"] == "PASS"

    # Now shift surface so wall = 5e-11 < min_wall_thickness_mm = 1e-10 -> MUST FAIL with dehiscence > 0!
    pose_fail = np.eye(4, dtype=np.float64)
    pose_fail[0, 3] = 0.5 - 5e-11
    env_fail = evaluate_peri_implant_bone_envelope(
        pose_fail,
        diameter_mm=4.0,
        apical_diameter_mm=4.0,
        length_mm=10.0,
        bone_mask=mask,
        bone_affine=affine,
        min_wall_thickness_mm=1e-10,
        max_probe_mm=6.0,
        n_angles=24,
        n_depths=5,
        step_mm=0.25,
        mask_certified=True,
    )
    assert env_fail.status == "FAIL"
    assert env_fail.dehiscence_fraction is not None and env_fail.dehiscence_fraction > 0.0
    assert env_fail.below_min_wall_fraction is not None and env_fail.below_min_wall_fraction > 0.0
    assert implant_bone_envelope_summary(env_fail)["status"] == "FAIL"

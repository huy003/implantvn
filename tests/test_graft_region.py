"""Contract and analytic tests for A6-02: clinician-drawn graft region (ivn/graft_region.py).

100% SYNTHETIC — NOT patient data.

Written in Step 1 (Carbon contract test-first author) before Step 2 (Neon) implements
``ivn/graft_region.py`` on branch ``wp/A6-02``.

All thresholds marked ``THAM_SO_MO`` are SYNTHETIC test parameters ONLY — NOT clinical
defaults. ``min_size_mm`` and ``max_size_mm`` are mandatory keyword-only parameters with
no hardcoded defaults in ``ivn.graft_region``.
"""
from __future__ import annotations

import gc
import inspect
import struct
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from ivn.frames import apply, assert_rigid
from ivn.geom import phantom as P
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import CroppedMask, CroppedOccupancy, planned_augmentation
from ivn.geom.grid import LabelMap
from ivn.geom.phantom_crown import _build_subdivided_box_mesh, _write_mesh_file
from ivn.graft_region import (
    GraftRegionError,
    load_graft_mesh_to_occupancy,
    mesh_to_occupancy,
    plan_graft_from_mesh,
)

# THAM_SO_MO: synthetic test parameters ONLY (NOT clinical defaults).
THAM_SO_MO_MIN_GRAFT_SIZE_MM = 1.0
THAM_SO_MO_MAX_GRAFT_SIZE_MM = 100.0
PEAK_MEM_LIMIT_BYTES = 100 * 1024 * 1024  # 100 MiB (vs ~824 MiB full-volume float32 on 600^3)


# ---------------------------------------------------------------------------
# Synthetic watertight mesh & grid helpers
# ---------------------------------------------------------------------------
def _make_box_mesh(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return a closed watertight 2-manifold box mesh with outward normals."""
    return _build_subdivided_box_mesh(x_bounds, y_bounds, z_bounds, nx=1, ny=1, nz=1)


def _make_graft_bbox_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Closed 7.0 x 8.0 x 6.0 mm (= 336.0 mm^3) box matching ``phantom.GRAFT_BBOX``."""
    (x0, y0, z0), (x1, y1, z1) = P.GRAFT_BBOX
    return _make_box_mesh((x0, x1), (y0, y1), (z0, z1))


def _make_icosphere(
    radius: float,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    subdivisions: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed, watertight, outward-oriented icosphere mesh in CBCT_LPS (mm)."""
    t = (1.0 + np.sqrt(5.0)) / 2.0
    verts = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ]
    faces = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    unit_verts = [np.asarray(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    for _ in range(subdivisions):
        edge_mid: dict[tuple[int, int], int] = {}
        next_faces: list[list[int]] = []

        def _midpoint(i0: int, i1: int) -> int:
            key = (i0, i1) if i0 < i1 else (i1, i0)
            if key in edge_mid:
                return edge_mid[key]
            p = 0.5 * (unit_verts[i0] + unit_verts[i1])
            p = p / np.linalg.norm(p)
            idx = len(unit_verts)
            unit_verts.append(p)
            edge_mid[key] = idx
            return idx

        for a, b, c in faces:
            ab = _midpoint(a, b)
            bc = _midpoint(b, c)
            ca = _midpoint(c, a)
            next_faces.extend(
                [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
            )
        faces = next_faces

    v = np.asarray(unit_verts, dtype=np.float64) * float(radius) + np.asarray(center, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return v, f


def _write_stl_binary(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    header = b"SYNTHETIC GRAFT BINARY STL".ljust(80, b"\x00")[:80]
    chunks = [header, struct.pack("<I", len(faces))]
    for i0, i1, i2 in faces:
        p0, p1, p2 = vertices[int(i0)], vertices[int(i1)], vertices[int(i2)]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm > 0.0:
            n = n / norm
        chunks.append(struct.pack("<3f", *n.astype(np.float32)))
        for p in (p0, p1, p2):
            chunks.append(struct.pack("<3f", *p.astype(np.float32)))
        chunks.append(struct.pack("<H", 0))
    path.write_bytes(b"".join(chunks))


def _write_ply_binary(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(vertices)}",
            "property double x",
            "property double y",
            "property double z",
            f"element face {len(faces)}",
            "property list uchar int vertex_indices",
            "end_header",
            "",
        ]
    ).encode("utf-8")
    chunks = [header]
    for vx, vy, vz in vertices:
        chunks.append(struct.pack("<3d", float(vx), float(vy), float(vz)))
    for i0, i1, i2 in faces:
        chunks.append(struct.pack("<B3i", 3, int(i0), int(i1), int(i2)))
    path.write_bytes(b"".join(chunks))


def _write_mesh_variant(path: Path, vertices: np.ndarray, faces: np.ndarray, variant: str) -> None:
    if variant == "stl_ascii":
        _write_mesh_file(path, vertices, faces, fmt="stl", name="graft_region")
    elif variant == "stl_binary":
        _write_stl_binary(path, vertices, faces)
    elif variant == "ply_ascii":
        _write_mesh_file(path, vertices, faces, fmt="ply", name="graft_region")
    elif variant == "ply_binary":
        _write_ply_binary(path, vertices, faces)
    elif variant == "obj":
        _write_mesh_file(path, vertices, faces, fmt="obj", name="graft_region")
    else:
        raise ValueError(f"Unknown mesh variant: {variant!r}")


def _rigid_z_transform(angle_deg: float, translation_lps: tuple[float, float, float]) -> np.ndarray:
    rad = np.deg2rad(angle_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    t[:3, 3] = np.asarray(translation_lps, dtype=np.float64)
    assert_rigid(t, name="graft_rigid_z")
    return t


def _assert_cropped_occ_valid(occ: CroppedOccupancy, vol: Volume) -> float:
    assert isinstance(occ, CroppedOccupancy)
    assert occ.full_shape == vol.data.shape
    assert occ.dtype == np.dtype(np.float32)
    assert np.allclose(occ.affine, vol.affine, rtol=0.0, atol=1e-6)
    assert occ.data.size > 0
    assert occ.data.size < vol.data.size
    assert float(occ.data.min()) >= 0.0
    assert float(occ.data.max()) <= 1.0
    voxel_vol = float(np.prod(vol.spacing))
    return float(occ.sum()) * voxel_vol


def _make_600_cubed_volume() -> Volume:
    shape = (600, 600, 600)
    spacing = (0.3, 0.3, 0.3)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing
    affine[:3, 3] = [-90.0, -90.0, -90.0]
    return Volume(
        data=np.broadcast_to(np.float32(0.0), shape),
        affine=affine,
        spacing=spacing,
        series_uid="SYNTH-600-GRAFT",
    )


def _make_symmetric_grid_volume(*, flipped: bool) -> Volume:
    """Create a 40^3 grid symmetric about (0, 0, 0) in standard or row-flipped orientation."""
    shape = (40, 40, 40)
    spacing = (0.3, 0.3, 0.3)
    affine = np.eye(4, dtype=np.float64)
    if not flipped:
        affine[:3, :3] = np.diag(spacing)
        affine[:3, 3] = [-5.85, -5.85, -5.85]
    else:
        row_dir = np.array([-1.0, 0.0, 0.0])
        col_dir = np.array([0.0, 1.0, 0.0])
        normal = np.cross(row_dir, col_dir)
        affine[:3, 0] = row_dir * spacing[0]
        affine[:3, 1] = col_dir * spacing[1]
        affine[:3, 2] = normal * spacing[2]
        affine[:3, 3] = [5.85, -5.85, 5.85]
    return Volume(
        data=np.broadcast_to(np.float32(0.0), shape),
        affine=affine,
        spacing=spacing,
        series_uid=f"SYNTH-SYM-{'FLIP' if flipped else 'STD'}",
    )


# ---------------------------------------------------------------------------
# Module-scoped synthetic CBCT fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def std_vol(tmp_path_factory: pytest.TempPathFactory) -> Volume:
    d = tmp_path_factory.mktemp("graft_std")
    P.write_phantom(d)
    return load_series(d)


@pytest.fixture(scope="module")
def std_bone_lm(std_vol: Volume) -> LabelMap:
    return LabelMap.from_volume(std_vol.data > 800, std_vol)


@pytest.fixture(scope="module")
def flipped_vol(tmp_path_factory: pytest.TempPathFactory) -> Volume:
    d = tmp_path_factory.mktemp("graft_flipped")
    P.write_phantom(d, row_dir=(-1, 0, 0), col_dir=(0, 1, 0))
    return load_series(d)


@pytest.fixture(scope="module")
def flipped_bone_lm(flipped_vol: Volume) -> LabelMap:
    return LabelMap.from_volume(flipped_vol.data > 800, flipped_vol)


# ---------------------------------------------------------------------------
# 1. API contract: signatures and zero hardcoded unit-range defaults
# ---------------------------------------------------------------------------
def test_api_signatures_require_explicit_size_bounds(
    tmp_path: Path, std_vol: Volume, std_bone_lm: LabelMap
) -> None:
    assert issubclass(GraftRegionError, Exception)

    for fn in (mesh_to_occupancy, load_graft_mesh_to_occupancy, plan_graft_from_mesh):
        sig = inspect.signature(fn)
        for req_kw in ("min_size_mm", "max_size_mm"):
            assert req_kw in sig.parameters
            param = sig.parameters[req_kw]
            assert param.kind is inspect.Parameter.KEYWORD_ONLY
            assert param.default is inspect.Parameter.empty

        ss_param = sig.parameters["supersample"]
        assert ss_param.kind is inspect.Parameter.KEYWORD_ONLY
        assert ss_param.default == 5

    plan_sig = inspect.signature(plan_graft_from_mesh)
    roi_param = plan_sig.parameters["roi"]
    assert roi_param.kind is inspect.Parameter.KEYWORD_ONLY
    assert roi_param.default is None

    v, f = _make_graft_bbox_mesh()
    mesh_path = tmp_path / "graft.stl"
    _write_mesh_file(mesh_path, v, f, fmt="stl", name="graft")

    with pytest.raises(TypeError):
        mesh_to_occupancy(v, f, std_vol)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        mesh_to_occupancy(v, f, std_vol, min_size_mm=1.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        load_graft_mesh_to_occupancy(mesh_path, std_vol)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        load_graft_mesh_to_occupancy(mesh_path, std_vol, max_size_mm=100.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        plan_graft_from_mesh((v, f), std_bone_lm, std_vol)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        plan_graft_from_mesh(mesh_path, std_bone_lm, std_vol, min_size_mm=1.0)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 2. Analytic box mesh across STL (ASCII/binary), PLY (ASCII/binary), and OBJ
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("variant", "ext", "match_atol"),
    [
        ("stl_ascii", ".stl", 1e-5),
        ("stl_binary", ".stl", 1e-3),
        ("ply_ascii", ".ply", 1e-5),
        ("ply_binary", ".ply", 1e-5),
        ("obj", ".obj", 1e-5),
    ],
)
def test_analytic_box_mesh_stl_ply_obj_occupancy(
    tmp_path: Path,
    std_vol: Volume,
    variant: str,
    ext: str,
    match_atol: float,
) -> None:
    """7.0 x 8.0 x 6.0 mm (= 336.0 mm^3) box saved as STL/PLY/OBJ matches 336.0 mm^3 within +-3%."""
    v, f = _make_graft_bbox_mesh()
    mesh_path = tmp_path / f"graft_{variant}{ext}"
    _write_mesh_variant(mesh_path, v, f, variant)

    occ_path = load_graft_mesh_to_occupancy(
        mesh_path,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    occ_str = load_graft_mesh_to_occupancy(
        str(mesh_path),
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    occ_direct = mesh_to_occupancy(
        v,
        f,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )

    vol_mm3 = _assert_cropped_occ_valid(occ_path, std_vol)
    vol_str_mm3 = _assert_cropped_occ_valid(occ_str, std_vol)
    vol_direct_mm3 = _assert_cropped_occ_valid(occ_direct, std_vol)

    assert vol_mm3 == pytest.approx(336.0, rel=0.03)
    assert vol_str_mm3 == pytest.approx(vol_mm3, rel=0.0, abs=1e-6)
    assert vol_direct_mm3 == pytest.approx(vol_mm3, rel=0.0, abs=match_atol)


# ---------------------------------------------------------------------------
# 3. Analytic rotated box (SE(3) via ivn.frames.assert_rigid) & icosphere
# ---------------------------------------------------------------------------
def test_rotated_box_rigid_se3_matches_analytic_volume(tmp_path: Path, std_vol: Volume) -> None:
    """30-deg rotated 6.0 x 8.0 x 5.0 mm (= 240.0 mm^3) box matches 240.0 mm^3 within +-3%."""
    v_local, f = _make_box_mesh((-3.0, 3.0), (-4.0, 4.0), (-2.5, 2.5))
    tf = _rigid_z_transform(30.0, (0.0, 0.0, -25.0))
    v_rot = apply(tf, v_local)

    # Verify AABB is much larger than 240.0 mm^3 so AABB shortcuts cannot pass.
    aabb_extents = v_rot.max(axis=0) - v_rot.min(axis=0)
    assert float(np.prod(aabb_extents)) > 400.0

    occ = mesh_to_occupancy(
        v_rot,
        f,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    vol_mm3 = _assert_cropped_occ_valid(occ, std_vol)
    assert vol_mm3 == pytest.approx(240.0, rel=0.03)

    obj_path = tmp_path / "rot_box.obj"
    _write_mesh_file(obj_path, v_rot, f, fmt="obj", name="rot_box")
    occ_file = load_graft_mesh_to_occupancy(
        obj_path,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    assert _assert_cropped_occ_valid(occ_file, std_vol) == pytest.approx(240.0, rel=0.03)


def test_icosphere_mesh_matches_analytic_sphere_volume(tmp_path: Path, std_vol: Volume) -> None:
    """Closed icosphere (R=3.5 mm) matches analytic 4/3*pi*R^3 within +-3% with soft boundary."""
    radius = 3.5
    analytic_vol = (4.0 / 3.0) * np.pi * (radius ** 3)
    v, f = _make_icosphere(radius=radius, center=(0.0, 0.0, -25.0), subdivisions=3)

    occ = mesh_to_occupancy(
        v,
        f,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    vol_mm3 = _assert_cropped_occ_valid(occ, std_vol)
    assert vol_mm3 == pytest.approx(analytic_vol, rel=0.03)
    assert np.any((occ.data > 0.0) & (occ.data < 1.0))

    ply_path = tmp_path / "sphere.ply"
    _write_mesh_file(ply_path, v, f, fmt="ply", name="icosphere")
    occ_file = load_graft_mesh_to_occupancy(
        ply_path,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    assert _assert_cropped_occ_valid(occ_file, std_vol) == pytest.approx(analytic_vol, rel=0.03)


# ---------------------------------------------------------------------------
# 4. End-to-end plan_graft_from_mesh on R46 phantom + single source of truth
# ---------------------------------------------------------------------------
def test_plan_graft_from_mesh_r46_phantom_matches_analytic_gt(
    tmp_path: Path,
    std_vol: Volume,
    std_bone_lm: LabelMap,
) -> None:
    """End-to-end R46 augmentation volume matches GT_AUG_MM3=72.0 mm^3 within +-3% and avoids ss=1 bias."""
    v, f = _make_graft_bbox_mesh()
    ply_path = tmp_path / "graft_r46.ply"
    _write_mesh_file(ply_path, v, f, fmt="ply", name="graft_r46")

    aug_mask, aug_info = plan_graft_from_mesh(
        ply_path,
        std_bone_lm,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    assert isinstance(aug_mask, CroppedMask)
    assert aug_mask.shape == std_vol.data.shape
    assert aug_mask.sum() == aug_info["voxel_count"]
    assert aug_info["not_a_biological_prediction"] is True
    # TargetBone = CurrentBone union graft_region -> no existing bone voxels removed.
    assert aug_info["target_removes_existing_bone_voxels"] == 0
    assert aug_info["voxel_volume_mm3"] == pytest.approx(0.30 * 0.25 * 0.40, rel=1e-6)
    assert aug_info["planned_volume_cm3"] == pytest.approx(
        aug_info["planned_volume_mm3"] / 1000.0, rel=1e-6
    )
    assert aug_info["planned_volume_mm3"] == pytest.approx(P.GT_AUG_MM3, rel=0.03)

    # Compare against supersample=1 (naive voxel-center sampling exhibits >3% fencepost bias, ~+22%).
    _, naive_info = plan_graft_from_mesh(
        ply_path,
        std_bone_lm,
        std_vol,
        supersample=1,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    naive_err = abs(naive_info["planned_volume_mm3"] - P.GT_AUG_MM3)
    ss5_err = abs(aug_info["planned_volume_mm3"] - P.GT_AUG_MM3)
    assert naive_err > 0.03 * P.GT_AUG_MM3
    assert ss5_err < naive_err

    # Verify (vertices, faces) tuple input and strict single-source-of-truth delegation to planned_augmentation.
    vf_mask, vf_info = plan_graft_from_mesh(
        (v, f),
        std_bone_lm,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    occ = mesh_to_occupancy(
        v,
        f,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    ref_mask, ref_info = planned_augmentation(occ.union_with(std_bone_lm), std_bone_lm, std_vol)
    assert np.array_equal(np.asarray(vf_mask, dtype=bool), np.asarray(ref_mask, dtype=bool))
    assert vf_info == ref_info

    # Verify optional roi forwarding against planned_augmentation.
    _, y, _ = P.voxel_world(std_vol.affine, std_vol.data.shape)
    half_roi_lm = LabelMap.from_volume(y >= 0.0, std_vol)
    roi_mask, roi_info = plan_graft_from_mesh(
        (v, f),
        std_bone_lm,
        std_vol,
        roi=half_roi_lm,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    ref_roi_mask, ref_roi_info = planned_augmentation(
        occ.union_with(std_bone_lm), std_bone_lm, std_vol, roi=half_roi_lm
    )
    assert np.array_equal(np.asarray(roi_mask, dtype=bool), np.asarray(ref_roi_mask, dtype=bool))
    assert roi_info == ref_roi_info
    assert roi_info["planned_volume_mm3"] == pytest.approx(0.5 * P.GT_AUG_MM3, rel=0.05)


# ---------------------------------------------------------------------------
# 5. Flipped acquisition orientation (row_dir=(-1, 0, 0))
# ---------------------------------------------------------------------------
def test_flipped_acquisition_orientation_invariant(
    tmp_path: Path,
    std_vol: Volume,
    std_bone_lm: LabelMap,
    flipped_vol: Volume,
    flipped_bone_lm: LabelMap,
) -> None:
    """Flipped acquisition (row_dir=(-1,0,0)) reproduces occupancy and planned volumes."""
    assert flipped_vol.affine[0, 0] < 0.0
    assert np.linalg.det(flipped_vol.affine[:3, :3]) > 0.0

    v_box, f_box = _make_graft_bbox_mesh()
    stl_path = tmp_path / "graft_flip.stl"
    _write_mesh_file(stl_path, v_box, f_box, fmt="stl", name="graft_flip")

    occ_std = load_graft_mesh_to_occupancy(
        stl_path,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    occ_flip = load_graft_mesh_to_occupancy(
        stl_path,
        flipped_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    vol_std = _assert_cropped_occ_valid(occ_std, std_vol)
    vol_flip = _assert_cropped_occ_valid(occ_flip, flipped_vol)
    assert vol_flip == pytest.approx(vol_std, rel=0.03)
    assert vol_flip == pytest.approx(336.0, rel=0.03)

    # Also check rotated 240.0 mm^3 box on flipped acquisition.
    v_rot_local, f_rot = _make_box_mesh((-3.0, 3.0), (-4.0, 4.0), (-2.5, 2.5))
    v_rot = apply(_rigid_z_transform(30.0, (0.0, 0.0, -25.0)), v_rot_local)
    rot_std = _assert_cropped_occ_valid(
        mesh_to_occupancy(
            v_rot,
            f_rot,
            std_vol,
            supersample=5,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        ),
        std_vol,
    )
    rot_flip = _assert_cropped_occ_valid(
        mesh_to_occupancy(
            v_rot,
            f_rot,
            flipped_vol,
            supersample=5,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        ),
        flipped_vol,
    )
    assert rot_flip == pytest.approx(rot_std, rel=0.03)
    assert rot_flip == pytest.approx(240.0, rel=0.03)

    # End-to-end R46 phantom plan on flipped_vol (matches test_geometry.py rel=0.05 due to
    # binary CurrentBone phase shift on the 40.0 / 0.30 mm phantom grid).
    _, std_info = plan_graft_from_mesh(
        stl_path,
        std_bone_lm,
        std_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    _, flip_info = plan_graft_from_mesh(
        stl_path,
        flipped_bone_lm,
        flipped_vol,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    assert flip_info["planned_volume_mm3"] == pytest.approx(std_info["planned_volume_mm3"], rel=0.05)

    # On a grid whose voxel centers coincide under row_dir=(-1,0,0), planned augmentation matches <= +-3%.
    sym_std = _make_symmetric_grid_volume(flipped=False)
    sym_flip = _make_symmetric_grid_volume(flipped=True)
    v_sym, f_sym = _make_box_mesh((-3.5, 3.5), (-4.0, 4.0), (-3.0, 3.0))

    def _half_bone(vol: Volume) -> LabelMap:
        kk, jj, ii = np.meshgrid(
            np.arange(vol.data.shape[0]),
            np.arange(vol.data.shape[1]),
            np.arange(vol.data.shape[2]),
            indexing="ij",
        )
        pts = vol.index_to_lps(np.c_[ii.ravel(), jj.ravel(), kk.ravel()]).reshape(*vol.data.shape, 3)
        return LabelMap.from_volume(pts[..., 0] <= 0.0, vol)

    _, sym_std_info = plan_graft_from_mesh(
        (v_sym, f_sym),
        _half_bone(sym_std),
        sym_std,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    _, sym_flip_info = plan_graft_from_mesh(
        (v_sym, f_sym),
        _half_bone(sym_flip),
        sym_flip,
        supersample=5,
        min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
    )
    assert sym_flip_info["planned_volume_mm3"] == pytest.approx(
        sym_std_info["planned_volume_mm3"], rel=0.03
    )
    assert sym_flip_info["planned_volume_mm3"] == pytest.approx(168.0, rel=0.03)


# ---------------------------------------------------------------------------
# 6. Memory safety: 600^3 CBCT volume (< 100 MiB peak via tracemalloc)
# ---------------------------------------------------------------------------
def test_600_cubed_volume_memory_budget() -> None:
    """mesh_to_occupancy and plan_graft_from_mesh stay < 100 MiB peak on a 600^3 Volume."""
    vol = _make_600_cubed_volume()
    v, f = _make_box_mesh((-3.5, 3.5), (-4.0, 4.0), (-6.0, 0.0))  # 7 x 8 x 6 mm = 336.0 mm^3

    gc.collect()
    tracemalloc.start()
    try:
        occ = mesh_to_occupancy(
            v,
            f,
            vol,
            supersample=5,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
        _, peak_occ_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_occ_bytes < PEAK_MEM_LIMIT_BYTES, (
        f"mesh_to_occupancy peak {peak_occ_bytes / (1024 * 1024):.1f} MiB "
        f"exceeded {PEAK_MEM_LIMIT_BYTES / (1024 * 1024):.0f} MiB"
    )
    occ_vol = _assert_cropped_occ_valid(occ, vol)
    assert occ.data.size < 200_000
    assert occ_vol == pytest.approx(336.0, rel=0.03)
    del occ

    bone_arr = np.zeros(vol.data.shape, dtype=bool)
    b_lo = np.floor(vol.lps_to_index([[-2.0, -10.0, -15.0]])[0]).astype(int)
    b_hi = np.ceil(vol.lps_to_index([[2.0, 10.0, 0.0]])[0]).astype(int) + 1
    bone_arr[b_lo[2] : b_hi[2], b_lo[1] : b_hi[1], b_lo[0] : b_hi[0]] = True
    bone_lm = LabelMap(bone_arr, vol.affine)

    roi_arr = np.zeros(vol.data.shape, dtype=bool)
    r_lo = np.floor(vol.lps_to_index([[-4.5, -5.0, -7.0]])[0]).astype(int)
    r_hi = np.ceil(vol.lps_to_index([[4.5, 5.0, 1.0]])[0]).astype(int) + 1
    roi_arr[r_lo[2] : r_hi[2], r_lo[1] : r_hi[1], r_lo[0] : r_hi[0]] = True
    roi_lm = LabelMap(roi_arr, vol.affine)

    gc.collect()
    tracemalloc.start()
    try:
        aug_mask, aug_info = plan_graft_from_mesh(
            (v, f),
            bone_lm,
            vol,
            roi=roi_lm,
            supersample=5,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
        _, peak_plan_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        del roi_lm, roi_arr, bone_lm, bone_arr
        gc.collect()

    assert peak_plan_bytes < PEAK_MEM_LIMIT_BYTES, (
        f"plan_graft_from_mesh peak {peak_plan_bytes / (1024 * 1024):.1f} MiB "
        f"exceeded {PEAK_MEM_LIMIT_BYTES / (1024 * 1024):.0f} MiB"
    )
    assert isinstance(aug_mask, CroppedMask)
    assert aug_info["voxel_count"] > 0
    assert aug_info["target_removes_existing_bone_voxels"] == 0
    assert aug_info["not_a_biological_prediction"] is True


# ---------------------------------------------------------------------------
# 7. Fail-closed validation (GraftRegionError)
# ---------------------------------------------------------------------------
def test_fail_closed_open_non_watertight_and_degenerate_meshes(
    tmp_path: Path, std_vol: Volume, std_bone_lm: LabelMap
) -> None:
    v, f = _make_graft_bbox_mesh()

    # 1. Open mesh missing 1 triangle face
    f_open = f[:-1]
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v,
            f_open,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    with pytest.raises(GraftRegionError):
        plan_graft_from_mesh(
            (v, f_open),
            std_bone_lm,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    for ext in ("stl", "ply", "obj"):
        open_path = tmp_path / f"open_box.{ext}"
        _write_mesh_file(open_path, v, f_open, fmt=ext, name="open_box")
        with pytest.raises(GraftRegionError):
            load_graft_mesh_to_occupancy(
                open_path,
                std_vol,
                min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
                max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
            )

    # 2. Open planar sheet
    v_plane = np.array(
        [[-3.0, -3.0, -24.0], [3.0, -3.0, -24.0], [3.0, 3.0, -24.0], [-3.0, 3.0, -24.0]],
        dtype=np.float64,
    )
    f_plane = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v_plane,
            f_plane,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # 3. Non-manifold closed boxes sharing an edge (4 faces share 1 edge)
    v1, f1 = _make_box_mesh((-3.5, 0.0), (-4.0, 4.0), (-27.0, -24.0))
    v2, f2 = _make_box_mesh((0.0, 3.5), (-4.0, 4.0), (-24.0, -21.0))
    remap: dict[int, int] = {}
    for i2, p2 in enumerate(v2):
        matches = np.flatnonzero(np.all(np.isclose(v1, p2, atol=1e-9), axis=1))
        if len(matches) > 0:
            remap[i2] = int(matches[0])
    next_idx = len(v1)
    extra_v = []
    for old_idx in range(len(v2)):
        if old_idx not in remap:
            remap[old_idx] = next_idx
            extra_v.append(v2[old_idx])
            next_idx += 1
    f2_remapped = np.vectorize(remap.__getitem__)(f2).astype(np.int64)
    v_nm = np.vstack([v1, np.asarray(extra_v, dtype=np.float64)])
    f_nm = np.vstack([f1, f2_remapped])
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v_nm,
            f_nm,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # 4. Closed 2-manifold box containing a degenerate zero-area triangle
    a, b, c = int(f[0, 0]), int(f[0, 1]), int(f[0, 2])
    mid = 0.5 * (v[a] + v[b])
    m_idx = len(v)
    v_deg = np.vstack([v, mid])
    f_deg = np.vstack(
        [np.array([[a, b, m_idx], [a, m_idx, c], [m_idx, b, c]], dtype=np.int64), f[1:]]
    )
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v_deg,
            f_deg,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )


def test_fail_closed_inverted_and_inconsistent_normals(
    tmp_path: Path, std_vol: Volume, std_bone_lm: LabelMap
) -> None:
    v, f = _make_graft_bbox_mesh()

    # 1. All faces inverted (signed_volume < 0)
    f_inv = f[:, [0, 2, 1]]
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v,
            f_inv,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    with pytest.raises(GraftRegionError):
        plan_graft_from_mesh(
            (v, f_inv),
            std_bone_lm,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    inv_ply = tmp_path / "inverted.ply"
    _write_mesh_file(inv_ply, v, f_inv, fmt="ply", name="inverted")
    with pytest.raises(GraftRegionError):
        load_graft_mesh_to_occupancy(
            inv_ply,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # 2. Single triangle flipped (inconsistent half-edge winding even though net volume > 0)
    f_mixed = f.copy()
    f_mixed[0] = f_mixed[0, [0, 2, 1]]
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v,
            f_mixed,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )


def test_fail_closed_corrupt_missing_and_wrong_unit_meshes(
    tmp_path: Path, std_vol: Volume
) -> None:
    v, f = _make_graft_bbox_mesh()

    # Missing file
    with pytest.raises(GraftRegionError):
        load_graft_mesh_to_occupancy(
            tmp_path / "missing.stl",
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # Unsupported extension
    bad_ext = tmp_path / "mesh.txt"
    bad_ext.write_text("solid x\nendsolid x\n", encoding="utf-8")
    with pytest.raises(GraftRegionError):
        load_graft_mesh_to_occupancy(
            bad_ext,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # Corrupt & empty files
    corrupt_stl = tmp_path / "corrupt.stl"
    corrupt_stl.write_bytes(b"corrupt binary garbage")
    empty_ply = tmp_path / "empty.ply"
    empty_ply.write_bytes(b"")
    for p in (corrupt_stl, empty_ply):
        with pytest.raises(GraftRegionError):
            load_graft_mesh_to_occupancy(
                p,
                std_vol,
                min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
                max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
            )

    # Wrong-unit meshes: micrometers (x1000) and meters (x0.001)
    for scale, tag in ((1000.0, "um"), (0.001, "m")):
        v_scaled = v * scale
        with pytest.raises(GraftRegionError):
            mesh_to_occupancy(
                v_scaled,
                f,
                std_vol,
                min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
                max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
            )
        p_scaled = tmp_path / f"scaled_{tag}.ply"
        _write_mesh_file(p_scaled, v_scaled, f, fmt="ply", name=f"scaled_{tag}")
        with pytest.raises(GraftRegionError):
            load_graft_mesh_to_occupancy(
                p_scaled,
                std_vol,
                min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
                max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
            )

    # Non-finite vertices and invalid shapes/dtypes/indices
    v_nan = v.copy()
    v_nan[0, 0] = np.nan
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v_nan,
            f,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v[:, :2],
            f,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v,
            f.astype(np.float64),
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    f_oob = f.copy()
    f_oob[0, 0] = len(v)
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v,
            f_oob,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )


def test_fail_closed_mesh_outside_fov(std_vol: Volume, std_bone_lm: LabelMap) -> None:
    v_out, f_out = _make_box_mesh((90.0, 97.0), (90.0, 98.0), (90.0, 96.0))
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v_out,
            f_out,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    with pytest.raises(GraftRegionError):
        plan_graft_from_mesh(
            (v_out, f_out),
            std_bone_lm,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )


def test_fail_closed_bare_ndarray_mismatched_affines_and_bad_inputs(
    std_vol: Volume,
    std_bone_lm: LabelMap,
    flipped_bone_lm: LabelMap,
) -> None:
    v, f = _make_graft_bbox_mesh()
    bare_bone = std_vol.data > 800

    # Bare ndarray without affine
    with pytest.raises(GraftRegionError):
        plan_graft_from_mesh(
            (v, f),
            bare_bone,  # type: ignore[arg-type]
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # Mismatched LabelMap affine (same shape, flipped affine)
    assert flipped_bone_lm.shape == std_bone_lm.shape
    with pytest.raises(GraftRegionError):
        plan_graft_from_mesh(
            (v, f),
            flipped_bone_lm,
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # Shifted affine and truncated shape
    shifted_aff = std_vol.affine.copy()
    shifted_aff[0, 3] += 1.0
    with pytest.raises(GraftRegionError):
        plan_graft_from_mesh(
            (v, f),
            LabelMap(bare_bone, shifted_aff),
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    with pytest.raises(GraftRegionError):
        plan_graft_from_mesh(
            (v, f),
            LabelMap(bare_bone[:-1], std_vol.affine),
            std_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # Bare ndarray or mismatched LabelMap as roi
    with pytest.raises(GraftRegionError):
        plan_graft_from_mesh(
            (v, f),
            std_bone_lm,
            std_vol,
            roi=bare_bone,  # type: ignore[arg-type]
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )
    with pytest.raises(GraftRegionError):
        plan_graft_from_mesh(
            (v, f),
            std_bone_lm,
            std_vol,
            roi=flipped_bone_lm,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # Invalid Volume (reflection affine det < 0)
    bad_aff = std_vol.affine.copy()
    bad_aff[:3, 0] *= -1.0
    bad_vol = Volume(
        data=std_vol.data,
        affine=bad_aff,
        spacing=std_vol.spacing,
        series_uid="BAD-REFLECT",
    )
    with pytest.raises(GraftRegionError):
        mesh_to_occupancy(
            v,
            f,
            bad_vol,
            min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
        )

    # Invalid mesh_path_or_vf types
    for bad_input in (None, 123, (v,)):
        with pytest.raises(GraftRegionError):
            plan_graft_from_mesh(
                bad_input,  # type: ignore[arg-type]
                std_bone_lm,
                std_vol,
                min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
                max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
            )


def test_fail_closed_invalid_supersample_and_size_bounds(
    tmp_path: Path, std_vol: Volume, std_bone_lm: LabelMap
) -> None:
    v, f = _make_graft_bbox_mesh()
    ply_path = tmp_path / "valid.ply"
    _write_mesh_file(ply_path, v, f, fmt="ply", name="valid")

    for bad_ss in (0, -1, -5, True, False, 2.5, "5"):
        with pytest.raises(GraftRegionError):
            mesh_to_occupancy(
                v,
                f,
                std_vol,
                supersample=bad_ss,  # type: ignore[arg-type]
                min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
                max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
            )
        with pytest.raises(GraftRegionError):
            load_graft_mesh_to_occupancy(
                ply_path,
                std_vol,
                supersample=bad_ss,  # type: ignore[arg-type]
                min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
                max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
            )
        with pytest.raises(GraftRegionError):
            plan_graft_from_mesh(
                (v, f),
                std_bone_lm,
                std_vol,
                supersample=bad_ss,  # type: ignore[arg-type]
                min_size_mm=THAM_SO_MO_MIN_GRAFT_SIZE_MM,
                max_size_mm=THAM_SO_MO_MAX_GRAFT_SIZE_MM,
            )

    bad_bounds = [
        (0.0, 100.0),
        (-1.0, 100.0),
        (1.0, 0.0),
        (50.0, 50.0),
        (60.0, 10.0),
        (float("nan"), 100.0),
        (1.0, float("inf")),
        (True, 100.0),
        (1.0, True),
    ]
    for min_s, max_s in bad_bounds:
        with pytest.raises(GraftRegionError):
            mesh_to_occupancy(
                v,
                f,
                std_vol,
                min_size_mm=min_s,  # type: ignore[arg-type]
                max_size_mm=max_s,  # type: ignore[arg-type]
            )
        with pytest.raises(GraftRegionError):
            load_graft_mesh_to_occupancy(
                ply_path,
                std_vol,
                min_size_mm=min_s,  # type: ignore[arg-type]
                max_size_mm=max_s,  # type: ignore[arg-type]
            )
        with pytest.raises(GraftRegionError):
            plan_graft_from_mesh(
                ply_path,
                std_bone_lm,
                std_vol,
                min_size_mm=min_s,  # type: ignore[arg-type]
                max_size_mm=max_s,  # type: ignore[arg-type]
            )

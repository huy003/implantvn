"""V2-131 regression & generalization tests closing XA-CORE-GEO3 Astra findings:
- #02 (P0): rigid SE(3) +1000 mm pose invariance in ivn/tooth_isolate.py
- #15 (P2): full metric tensor G = B[:3,:3]^T B[:3,:3] in ivn/seg_post.py & ivn/tooth_isolate.py
- #19 (P2): empty QC expectations fail-closed in ivn/seg_post.py
- #20 (P2): mixed Boolean direction & seed validation in ivn/tooth_isolate.py
"""
from __future__ import annotations

from collections import UserList, deque
from collections.abc import Mapping
import itertools
from types import MappingProxyType

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames, seg_post as sp, tooth_isolate as ti
from ivn.geom.grid import LabelMap
from ivn.seg_post import LabelExpectation, SegPostError, _ellipsoid_structure, mask_qc_report, morph
from ivn.tooth_isolate import ToothIsolationError, isolate_tooth


def _pose(angles_deg, translation=(1000.0, 0.0, 0.0)) -> np.ndarray:
    p = np.eye(4, dtype=np.float64)
    p[:3, :3] = Rotation.from_euler("xyz", angles_deg, degrees=True).as_matrix()
    p[:3, 3] = translation
    frames.assert_rigid(p)
    return p


def _astra_02_mask() -> np.ndarray:
    d = np.zeros((21, 11, 11), dtype=bool)
    d[1:6, 4:8, 2:6] = True
    d[6, 5, 3] = True
    d[6, 3:6, 5] = True
    d[7:19, 5:9, 5:8] = True
    return d


def _exhaustive_lps_partition(mask: np.ndarray, affine: np.ndarray, seeds_ijk) -> np.ndarray:
    """Brute-force 3-D LPS Euclidean Voronoi partition with canonical (i, -j, k) ties."""
    from scipy import ndimage as ndi

    seeds_ijk = np.asarray(seeds_ijk, dtype=np.int64)
    kji = np.argwhere(mask)
    ijk = kji[:, ::-1]
    pts = frames.apply(affine, ijk)
    seed_pts = frames.apply(affine, seeds_ijk)
    order = sorted(range(len(seeds_ijk)), key=lambda n: (int(seeds_ijk[n, 0]), -int(seeds_ijk[n, 1]), int(seeds_ijk[n, 2])))
    d2 = np.array([np.sum((pts - seed_pts[n]) ** 2, axis=1) for n in order])
    min_d2 = d2.min(axis=0)
    tol = 128.0 * float(np.finfo(float).eps)
    owner = np.full(len(kji), -1, dtype=np.intp)
    for rank, row in enumerate(d2):
        win = (owner < 0) & (row <= min_d2 * (1.0 + tol))
        owner[win] = rank
    target_rank = order.index(0)
    raw = np.zeros_like(mask, dtype=bool)
    raw[tuple(kji.T)] = owner == target_rank
    src = np.zeros_like(mask, dtype=bool)
    src[tuple(seeds_ijk[0, ::-1])] = True
    return ndi.binary_propagation(src, mask=raw, structure=ndi.generate_binary_structure(3, 1))


# ---------------------------------------------------------------------------
# Finding #02 (P0): Rigid transform at +1000 mm pose stability
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sx", [1.0, 1.0 + 9.0 * float(np.finfo(float).eps), 1.0 + 25.0 * float(np.finfo(float).eps)])
def test_p0_02_astra_repro_rigid_pose_1000mm_identical_selection(sx: float):
    d = _astra_02_mask()
    p_rot = _pose((4, 31, 53), (1000.0, 0.0, 0.0))
    b_id = np.diag([sx, 1.0, 1.0, 1.0])
    b_rot = p_rot @ b_id

    q_id = isolate_tooth(
        d, b_id, frames.apply(b_id, [[3, 5, 6], [5, 3, 6]]), 46,
        jaw="lower", occlusal_direction_lps=np.array([0.0, 0.0, 1.0]),
    )
    q_rot = isolate_tooth(
        d, b_rot, frames.apply(b_rot, [[3, 5, 6], [5, 3, 6]]), 46,
        jaw="lower", occlusal_direction_lps=p_rot[:3, 2],
    )

    assert int(q_id.mask.data.sum()) == 185
    assert int(q_rot.mask.data.sum()) == 185
    assert int(np.count_nonzero(q_id.mask.data ^ q_rot.mask.data)) == 0
    assert bool(q_id.mask.data[6, 5, 5]) is True
    assert bool(q_rot.mask.data[6, 5, 5]) is True
    assert q_id.neck_method == "axial_profile_waist"
    assert q_rot.neck_method == "axial_profile_waist"
    len_id = float(np.linalg.norm(q_id.crown_tip_lps - q_id.apex_lps))
    len_rot = float(np.linalg.norm(q_rot.crown_tip_lps - q_rot.apex_lps))
    assert len_id == pytest.approx(len_rot, abs=1e-10)
    assert len_id > 18.0


def test_p0_02_multi_so3_poses_invariant_for_tie_and_clear_anisotropy():
    d = _astra_02_mask()
    eps = float(np.finfo(float).eps)
    rng = np.random.default_rng(131)
    poses = [np.eye(4)] + [
        _pose(rng.uniform(-180.0, 180.0, size=3), rng.uniform(-1000.0, 1000.0, size=3))
        for _ in range(10)
    ]

    for sx, expected_voxels in ((1.0, 185), (1.0 + 9.0 * eps, 185), (1.0 + 1e-6, 71)):
        b0 = np.diag([sx, 1.0, 1.0, 1.0])
        expected_mask = _exhaustive_lps_partition(d, b0, [[3, 5, 6], [5, 3, 6]])
        assert int(expected_mask.sum()) == expected_voxels
        for p in poses:
            b = p @ b0
            q = isolate_tooth(
                d, b, frames.apply(b, [[3, 5, 6], [5, 3, 6]]), 46,
                jaw="lower", occlusal_direction_lps=p[:3, 2],
            )
            assert int(q.mask.data.sum()) == expected_voxels
            assert int(np.count_nonzero(q.mask.data ^ expected_mask)) == 0


def test_p0_02_razor_edge_near_tie_fails_closed_never_splits_across_so3():
    d = _astra_02_mask()
    eps = float(np.finfo(float).eps)
    # Strictly inside the (128*eps, 1e-11] safety buffer: fails closed in every pose.
    b_buf = np.diag([1.0 + 1e-12, 1.0, 1.0, 1.0])
    for p in (np.eye(4), _pose((4, 31, 53)), _pose((135, 28, 77), (-800.0, 900.0, 400.0))):
        b = p @ b_buf
        with pytest.raises(ToothIsolationError, match="Ambiguous"):
            isolate_tooth(
                d, b, frames.apply(b, [[3, 5, 6], [5, 3, 6]]), 46,
                jaw="lower", occlusal_direction_lps=p[:3, 2],
            )

    # Straddling either boundary of the safety buffer can NEVER silently yield
    # two different teeth (185 vs 76) across SO(3) rotations.
    rng = np.random.default_rng(2026)
    poses = [np.eye(4), _pose((4, 31, 53))] + [
        _pose(rng.uniform(-180.0, 180.0, size=3), (1000.0, -500.0, 250.0))
        for _ in range(10)
    ]
    for sx in (1.0 + 64.0 * eps, 1.0 + 5e-12):
        b0 = np.diag([sx, 1.0, 1.0, 1.0])
        observed_counts = set()
        for p in poses:
            b = p @ b0
            try:
                q = isolate_tooth(
                    d, b, frames.apply(b, [[3, 5, 6], [5, 3, 6]]), 46,
                    jaw="lower", occlusal_direction_lps=p[:3, 2],
                )
            except ToothIsolationError:
                continue
            observed_counts.add(int(q.mask.data.sum()))
        assert len(observed_counts) <= 1, f"sx={sx} silently flipped across poses: {observed_counts}"


def test_p0_02_three_site_order_independence():
    m = np.zeros((17, 13, 13), dtype=bool)
    m[2:15, 2:11, 2:11] = True
    b = _pose((21, -43, 67), (500.0, -300.0, 200.0)) @ np.diag([1.0 + 9.0 * float(np.finfo(float).eps), 1.0, 1.0, 1.0])
    target_ijk = [4, 6, 8]
    others_ijk = [[8, 6, 8], [6, 4, 8]]
    masks = []
    for perm in itertools.permutations(others_ijk):
        seeds = [target_ijk, *perm]
        q = isolate_tooth(m, b, frames.apply(b, seeds), 46, jaw="lower", occlusal_direction_lps=b[:3, 2])
        masks.append(q.mask.data)
    for mask in masks[1:]:
        np.testing.assert_array_equal(mask, masks[0])


# ---------------------------------------------------------------------------
# Finding #15 (P2): Full metric G = B^T B for accepted affine cross terms
# ---------------------------------------------------------------------------
def test_p2_15_astra_repro_morph_shear_exact_9_voxels_and_se3():
    b = np.eye(4, dtype=np.float64)
    b[0, 1] = 8e-5
    m = np.zeros((7, 7, 7), dtype=bool)
    m[3, 3, 3] = True

    out, rep = morph(LabelMap(m, b), "canal", "dilate", 1.4142, structure_role="hazard")
    assert int(out.data.sum()) == 9
    assert rep.warnings == ()
    assert bool(out.data[3, 3, 3]) is True
    # Exact ±(1, -1, 0) in IJK corresponds to KJI (3, 2, 4) and (3, 4, 2).
    assert bool(out.data[3, 2, 4]) is True
    assert bool(out.data[3, 4, 2]) is True
    assert bool(out.data[3, 4, 4]) is False
    assert bool(out.data[3, 2, 2]) is False

    # Verify against exhaustive LPS center distances.
    kji = np.indices(m.shape).reshape(3, -1).T
    pts = frames.apply(b, kji[:, ::-1])
    center = frames.apply(b, [3, 3, 3])[0]
    expected = (np.linalg.norm(pts - center, axis=1) <= 1.4142 + 1e-12).reshape(m.shape)
    np.testing.assert_array_equal(out.data, expected)

    # Invariant under SE(3) +1000 mm pose and symmetric shear (sx == sy).
    p_rot = _pose((4, 31, 53), (1000.0, -400.0, 200.0))
    out_rot, rep_rot = morph(LabelMap(m, p_rot @ b), "canal", "dilate", 1.4142, structure_role="hazard")
    np.testing.assert_array_equal(out_rot.data, expected)
    assert rep_rot.warnings == ()

    b_sym = np.eye(4, dtype=np.float64)
    b_sym[0, 1] = 4e-5
    b_sym[1, 0] = 4e-5
    out_sym, _ = morph(LabelMap(m, b_sym), "canal", "dilate", 1.4142, structure_role="hazard")
    assert int(out_sym.data.sum()) == 9
    np.testing.assert_array_equal(out_sym.data, expected)


def test_p2_15_morph_conservative_search_extent_captures_sheared_tip():
    # Accepted shear (rot off-diag = 9e-4 <= 1e-3) where floor(r / sx) = 29
    # misses integer offset (dk=0, dj=-1, di=30) whose exact physical distance
    # is sqrt((30 - 1.8e-5)^2 + 0.02^2) = 29.99998867 < 29.99999.
    b = np.eye(4, dtype=np.float64)
    b[0, 0] = 1.0
    b[1, 1] = 0.02
    b[0, 1] = 1.8e-5
    lm = LabelMap(np.ones((1, 1, 1), dtype=bool), b)
    r = 29.99999
    a_kji = b[:3, [2, 1, 0]]
    g_kji = a_kji.T @ a_kji
    st, rv = _ellipsoid_structure(r, (1.0, lm.spacing[1], lm.spacing[0]), metric_kji=g_kji)
    assert rv[2] == 30
    ck, cj, ci = rv
    # Offset (dk=0, dj=-1, di=+30) and (-dk=0, dj=+1, di=-30) MUST be included.
    assert bool(st[ck, cj - 1, ci + 30]) is True
    assert bool(st[ck, cj + 1, ci - 30]) is True
    assert bool(st[ck, cj, ci + 30]) is False


def test_p2_15_astra_repro_isolate_tooth_shear_exact_312_voxels_and_se3():
    b = np.eye(4, dtype=np.float64)
    b[0, 1] = 8e-5
    m = np.zeros((17, 11, 11), dtype=bool)
    m[2:15, 2:9, 2:9] = True
    seeds_ijk = [[7, 5, 6], [3, 5, 6]]

    q = isolate_tooth(
        m, b, frames.apply(b, seeds_ijk), 46,
        jaw="lower", occlusal_direction_lps=b[:3, 2],
    )
    expected = _exhaustive_lps_partition(m, b, seeds_ijk)
    assert int(expected.sum()) == 312
    assert int(q.mask.data.sum()) == 312
    assert bool(q.mask.data[6, 6, 5]) is True  # IJK (5, 6, 6) strictly closer to seed 0
    np.testing.assert_array_equal(q.mask.data, expected)

    # Identical under SE(3) +1000 mm pose.
    p_rot = _pose((4, 31, 53), (1000.0, 250.0, -300.0))
    b_rot = p_rot @ b
    q_rot = isolate_tooth(
        m, b_rot, frames.apply(b_rot, seeds_ijk), 46,
        jaw="lower", occlusal_direction_lps=b_rot[:3, 2],
    )
    np.testing.assert_array_equal(q_rot.mask.data, expected)

    # Symmetric shear (sx == sy) must also keep cross-term (never collapse to 2D isotropic).
    b_sym = np.eye(4, dtype=np.float64)
    b_sym[0, 1] = 4e-5
    b_sym[1, 0] = 4e-5
    q_sym = isolate_tooth(
        m, b_sym, frames.apply(b_sym, seeds_ijk), 46,
        jaw="lower", occlusal_direction_lps=b_sym[:3, 2],
    )
    assert int(q_sym.mask.data.sum()) == 312
    np.testing.assert_array_equal(q_sym.mask.data, expected)

    # Negative shear flips which side of j=5 is nearer while preserving total 312.
    b_neg = np.eye(4, dtype=np.float64)
    b_neg[0, 1] = -8e-5
    q_neg = isolate_tooth(
        m, b_neg, frames.apply(b_neg, seeds_ijk), 46,
        jaw="lower", occlusal_direction_lps=b_neg[:3, 2],
    )
    expected_neg = _exhaustive_lps_partition(m, b_neg, seeds_ijk)
    assert int(q_neg.mask.data.sum()) == 312
    assert bool(q_neg.mask.data[6, 6, 5]) is False
    assert bool(q_neg.mask.data[6, 4, 5]) is True
    np.testing.assert_array_equal(q_neg.mask.data, expected_neg)


# ---------------------------------------------------------------------------
# Finding #19 (P2): Empty QC expectations must not silently pass
# ---------------------------------------------------------------------------
class _DrainingMapping(Mapping):
    """Adversarial mapping that returns 1 item on first iteration and 0 thereafter."""

    def __init__(self, data):
        self._data = dict(data)
        self._iterated = False

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        if self._iterated:
            return iter(())
        self._iterated = True
        return iter(self._data)

    def __len__(self):
        return 0 if self._iterated else len(self._data)


def test_p2_19_astra_repro_empty_expectations_rejected_fail_closed():
    lm = LabelMap(np.zeros((3, 3, 3), dtype=bool), np.eye(4))

    with pytest.raises(SegPostError):
        mask_qc_report({"canal": lm}, expectations={})

    with pytest.raises(SegPostError):
        mask_qc_report({"canal": lm}, expectations=MappingProxyType({}))

    with pytest.raises(SegPostError):
        mask_qc_report({"canal": lm}, expectations={"": LabelExpectation(max_components=1)})

    # Forged empty LabelExpectation bypassing __post_init__ must also fail closed.
    forged = object.__new__(LabelExpectation)
    object.__setattr__(forged, "volume_mm3_range", None)
    object.__setattr__(forged, "max_components", None)
    object.__setattr__(forged, "may_touch_fov", None)
    with pytest.raises(SegPostError):
        mask_qc_report({"canal": lm}, expectations={"canal": forged})

    # None remains explicitly unevaluated (unknown).
    rep_none = mask_qc_report({"canal": lm}, expectations=None)
    assert rep_none.evaluated is False
    assert rep_none.passed is None
    assert rep_none.unchecked_labels == ("canal",)
    assert rep_none.review_effect == "none"

    # Partial coverage remains explicitly preserved when at least one criterion runs.
    bone = np.zeros((3, 3, 3), dtype=bool)
    bone[1, 1, 1] = True
    rep_partial = mask_qc_report(
        {"canal": lm, "bone": LabelMap(bone, np.eye(4))},
        expectations={"bone": LabelExpectation(max_components=1, may_touch_fov=False)},
    )
    assert rep_partial.evaluated is True
    assert rep_partial.passed is True
    assert rep_partial.unchecked_labels == ("canal",)

    # Draining mapping is materialized once and still enforces the failing expectation.
    draining = _DrainingMapping({"bone": LabelExpectation(volume_mm3_range=(10.0, 20.0))})
    rep_drain = mask_qc_report({"bone": LabelMap(bone, np.eye(4))}, expectations=draining)
    assert rep_drain.evaluated is True
    assert rep_drain.passed is False


# ---------------------------------------------------------------------------
# Finding #20 (P2): Mixed Boolean occlusal_direction_lps & seed_lps rejected
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_dir",
    [
        [0, 0, True],
        [0, 0, False],
        (0.0, 0.0, True),
        [0, 0, np.bool_(True)],
        [False, False, True],
        deque([0, 0, True]),
        UserList([0, 0, True]),
        np.array([0, 0, True], dtype=object),
        np.array([False, False, True], dtype=bool),
        [0, 0, 1e200],
        [np.nan, 0, 1],
        [0, np.inf, 0],
        [0, 0, 0],
    ],
)
def test_p2_20_astra_repro_mixed_bool_and_invalid_occlusal_direction_rejected(bad_dir):
    m = np.zeros((19, 11, 11), dtype=bool)
    m[2:17, 3:8, 3:8] = True
    with pytest.raises(ToothIsolationError):
        isolate_tooth(m, np.eye(4), [5, 5, 5], 46, jaw="lower", occlusal_direction_lps=bad_dir)


@pytest.mark.parametrize(
    "bad_seed",
    [
        [5, 5, True],
        (5.0, 5.0, np.bool_(True)),
        [[5, 5, 5], [5, 5, True]],
        deque([5, 5, True]),
        np.array([5, 5, True], dtype=object),
    ],
)
def test_p2_20_mixed_bool_seed_lps_rejected(bad_seed):
    m = np.zeros((19, 11, 11), dtype=bool)
    m[2:17, 3:8, 3:8] = True
    with pytest.raises(ToothIsolationError):
        isolate_tooth(m, np.eye(4), bad_seed, 46, jaw="lower")


def test_p2_20_valid_numeric_direction_controls_succeed():
    m = np.zeros((19, 11, 11), dtype=bool)
    m[2:17, 3:8, 3:8] = True
    for valid_dir in ([0, 0, 1], (0.0, 0.0, 2.5), np.array([0, 0, 1], dtype=np.int64)):
        q = isolate_tooth(m, np.eye(4), [5, 5, 5], 46, jaw="lower", occlusal_direction_lps=valid_dir)
        assert q.volume_mm3 == pytest.approx(375.0)
        np.testing.assert_allclose(q.axis_lps, [0.0, 0.0, 1.0], atol=1e-12)

"""K24 - đáp án giải tích cho ivn.crown_axis, ivn.catalog_select và hook planner ``extra_axes_lps``.

100% SYNTHETIC. Mọi tham số là THAM_SO_MO, không phải ngưỡng lâm sàng.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from ivn.catalog import CatalogItem, load_catalog
from ivn.catalog_select import CatalogSelectError, catalog_subset_refs, select_catalog_refs
from ivn.crown_axis import CrownAxisConfig, CrownAxisError, estimate_crown_axis, surface_pca
from ivn.geom import phantom as P
from ivn.geom.dicom_io import load_series
from ivn.geom.grid import LabelMap
from ivn.planner import (
    AnatomyMasks,
    CatalogMetadata,
    MeasurementConfig,
    PlannerConfig,
    PlannerError,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    plan_with_diagnostics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------- mesh helpers
def rot(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


R_TEST = rot([1.0, 2.0, 0.5], 37.0)


def grid_face(origin, u, v, nu, nv, flip=False, ugrid=None, vgrid=None):
    """Lưới tam giác phẳng; ugrid/vgrid là các mốc [0,1] (có thể không đều)."""
    ug = np.linspace(0, 1, nu + 1) if ugrid is None else np.asarray(ugrid)
    vg = np.linspace(0, 1, nv + 1) if vgrid is None else np.asarray(vgrid)
    pts = np.array([origin + a * u + b * v for b in vg for a in ug])
    w = len(ug)
    tris = []
    for j in range(len(vg) - 1):
        for i in range(len(ug) - 1):
            p00, p10, p01, p11 = j * w + i, j * w + i + 1, (j + 1) * w + i, (j + 1) * w + i + 1
            tris += [(p00, p10, p11), (p00, p11, p01)]
    tris = np.array(tris)
    if flip:
        tris = tris[:, ::-1]
    return pts, tris


def box_mesh(half, n=2, nonuniform_face=None):
    hx, hy, hz = half
    vs, fs, off = [], [], 0
    specs = [
        (np.array([-hx, -hy, hz]), np.array([2 * hx, 0, 0]), np.array([0, 2 * hy, 0])),
        (np.array([-hx, -hy, -hz]), np.array([2 * hx, 0, 0]), np.array([0, 2 * hy, 0])),
        (np.array([hx, -hy, -hz]), np.array([0, 2 * hy, 0]), np.array([0, 0, 2 * hz])),
        (np.array([-hx, -hy, -hz]), np.array([0, 2 * hy, 0]), np.array([0, 0, 2 * hz])),
        (np.array([-hx, hy, -hz]), np.array([2 * hx, 0, 0]), np.array([0, 0, 2 * hz])),
        (np.array([-hx, -hy, -hz]), np.array([2 * hx, 0, 0]), np.array([0, 0, 2 * hz])),
    ]
    for fi, (o, u, v) in enumerate(specs):
        ug = vg = None
        nn = n
        if nonuniform_face is not None and fi in nonuniform_face:
            # chia rất dày ở một góc: mật độ đỉnh lệch mạnh nhưng hình học bề mặt giữ nguyên
            ug = 1 - np.linspace(1, 0, 25) ** 4
            vg = 1 - np.linspace(1, 0, 25) ** 4
            nn = 24
        p, t = grid_face(o, u, v, nn, nn, ugrid=ug, vgrid=vg)
        vs.append(p)
        fs.append(t + off)
        off += len(p)
    return np.vstack(vs), np.vstack(fs)


def ellipsoid_mesh(radii, nth=40, nph=80):
    th = np.linspace(0, math.pi, nth + 1)
    ph = np.linspace(0, 2 * math.pi, nph, endpoint=False)
    pts = [np.array([0, 0, radii[2]])]
    for t in th[1:-1]:
        for p in ph:
            pts.append(np.array([radii[0] * math.sin(t) * math.cos(p), radii[1] * math.sin(t) * math.sin(p), radii[2] * math.cos(t)]))
    pts.append(np.array([0, 0, -radii[2]]))
    pts = np.array(pts)
    tris = []
    for k in range(nph):
        tris.append((0, 1 + k, 1 + (k + 1) % nph))
    for r in range(nth - 2):
        for k in range(nph):
            a, b = 1 + r * nph + k, 1 + r * nph + (k + 1) % nph
            c, d = 1 + (r + 1) * nph + k, 1 + (r + 1) * nph + (k + 1) % nph
            tris += [(a, c, d), (a, d, b)]
    last = len(pts) - 1
    base = 1 + (nth - 2) * nph
    for k in range(nph):
        tris.append((last, base + (k + 1) % nph, base + k))
    return pts, np.array(tris)


def cone_mesh(r, h, n=96):
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n)])
    pts = np.vstack([ring, [[0, 0, h]], [[0, 0, 0]]])
    apex, cen = n, n + 1
    tris = []
    for k in range(n):
        k2 = (k + 1) % n
        tris.append((k, k2, apex))
        tris.append((k2, k, cen))
    return pts, np.array(tris)


def volume_centroid(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    cen = (a + b + c) / 4.0
    return (vol6[:, None] * cen).sum(0) / vol6.sum()


def make_bone(fn, shape=(60, 60, 60), spacing=1.0, origin=(-30.0, -30.0, -30.0)):
    """LabelMap LPS: voxel (i,j,k) -> origin + spacing*(i,j,k); fn(x,y,z)->bool."""
    aff = np.eye(4)
    aff[:3, :3] *= spacing
    aff[:3, 3] = origin
    k, j, i = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    x, y, z = i * spacing + origin[0], j * spacing + origin[1], k * spacing + origin[2]
    return LabelMap(np.asarray(fn(x, y, z), dtype=bool), aff)


def cfg(rule="max_var", **kw):
    base = dict(axis_rule=rule, min_eigengap_ratio=0.05, max_extent_mm=40.0, max_angle_to_reference_deg=60.0,
                min_bone_fraction_diff=0.3, ray_length_mm=6.0, ray_step_mm=0.5)
    base.update(kw)
    return CrownAxisConfig(**base)


def parallel(a, b):
    return abs(abs(float(np.dot(a, b))) - 1.0) < 1e-9


HALF_Z_BONE = make_bone(lambda x, y, z: z < -2.0)   # xương ở nửa không gian z<-2 (chóp hướng -z)


# ------------------------------------------------------------- 1. quay bởi R
def test_box_rotated_axes_exact():
    v, f = box_mesh((7.0, 4.0, 2.0))
    vr = v @ R_TEST.T
    _, w, vec, _ = surface_pca(vr, f)
    for k, e in enumerate(np.eye(3)):
        assert np.linalg.norm(np.cross(vec[:, k], R_TEST @ e)) < 1e-9
    # giá trị riêng giảm dần khớp hộp (thứ tự x,y,z)
    assert w[0] > w[1] > w[2]


def test_ellipsoid_rotated_axes_exact():
    v, f = ellipsoid_mesh((9.0, 5.0, 3.0))
    _, w, vec, _ = surface_pca(v @ R_TEST.T, f)
    for k, e in enumerate(np.eye(3)):
        assert np.linalg.norm(np.cross(vec[:, k], R_TEST @ e)) < 1e-9


# ------------------------------------------------- 2. lưới không đều
def test_area_weighted_pca_independent_of_meshing_vertex_pca_is_biased():
    half = (7.0, 6.0, 2.0)
    v0, f0 = box_mesh(half, n=4)
    v1, f1 = box_mesh(half, n=4, nonuniform_face=(2, 3, 4, 5))  # dày đặc ở 4 mặt bên
    _, w0, vec0, _ = surface_pca(v0, f0)
    _, w1, vec1, _ = surface_pca(v1, f1)
    assert np.allclose(w0, w1, rtol=1e-9)           # cùng bề mặt -> cùng phương sai
    assert parallel(vec1[:, 0], np.array([1.0, 0, 0])) and parallel(vec1[:, 1], np.array([0, 1.0, 0]))
    # PCA theo đỉnh (DenCT) thay đổi theo mật độ lưới: đảo thứ tự x/y (7 vs 6 chỉ chênh nhẹ)
    c = v1 - v1.mean(0)
    wv, ev = np.linalg.eigh(c.T @ c / len(c))
    top_vertex = ev[:, np.argmax(wv)]
    assert not parallel(top_vertex, np.array([1.0, 0, 0]))


# ------------------------------------------------------ 3. cầu / lập phương
def test_sphere_and_cube_fail_closed_on_eigengap():
    vs, fs = ellipsoid_mesh((5.0, 5.0, 5.0))
    vc, fc = box_mesh((4.0, 4.0, 4.0))
    for v, f in ((vs, fs), (vc, fc)):
        for rule in ("max_var", "min_var", "nearest_to_reference"):
            with pytest.raises(CrownAxisError, match="eigengap"):
                estimate_crown_axis(v, f, (0, 0, -1), HALF_Z_BONE, cfg(rule))


# ------------------------------------------------------ 4. mão răng hàm
def test_molar_wider_than_tall_max_var_wrong_min_var_and_nearest_right():
    # rộng 10 (x) x 9 (y), cao 7 (z): chiều lớn nhất là ngang
    v, f = box_mesh((5.0, 4.5, 3.5))
    v = v + np.array([0.0, 0.0, 5.0])        # mão nằm trên xương (z>2), chóp = -z
    ref = (0.0, 0.0, -1.0)
    # max_var: trục ngang x -> bị chặn bởi góc tham chiếu (hoặc, nếu nới, là trục sai)
    with pytest.raises(CrownAxisError):
        estimate_crown_axis(v, f, ref, HALF_Z_BONE, cfg("max_var"))
    # nới mọi cổng để chứng minh trục max_var là SAI (ngang), không phải trục răng
    _, w, vec, _ = surface_pca(v, f)
    assert parallel(vec[:, 0], np.array([1.0, 0, 0]))
    for rule in ("min_var", "nearest_to_reference"):
        r = estimate_crown_axis(v, f, ref, HALF_Z_BONE, cfg(rule))
        assert np.allclose(r.axis_lps, (0, 0, -1), atol=1e-9)
        assert r.angle_to_reference_deg < 1e-6


# ----------------------------------------------------------- 5. mask xương
def test_apex_orientation_into_bone_and_symmetric_mask_fails():
    v, f = box_mesh((3.0, 3.5, 6.0))
    v = v + np.array([0.0, 0.0, 6.0])   # z in [0,12]; hai đầu: z=12 (coronal), z=0
    # xương ở z<-2: tia từ đầu z=0 đi xuống gặp xương, tia từ z=12 đi lên không
    r = estimate_crown_axis(v, f, (0, 0, -1), HALF_Z_BONE, cfg("max_var", ray_length_mm=12.0, ray_step_mm=0.5))
    assert np.allclose(r.axis_lps, (0, 0, -1), atol=1e-9)
    assert r.bone_fraction_apical > 0.5 and r.bone_fraction_coronal == 0.0
    # đảo mão (xương ở +z): trục phải đổi dấu theo xương, rồi bị chặn vì ngược tham chiếu
    bone_up = make_bone(lambda x, y, z: z > 14.0, origin=(-30, -30, -20.0), shape=(60, 60, 80))
    with pytest.raises(CrownAxisError, match="lệch trục tham chiếu"):
        estimate_crown_axis(v, f, (0, 0, -1), bone_up, cfg("max_var", ray_length_mm=12.0))
    r2 = estimate_crown_axis(v, f, (0, 0, 1), bone_up, cfg("max_var", ray_length_mm=12.0))
    assert np.allclose(r2.axis_lps, (0, 0, 1), atol=1e-9)
    # mask đối xứng: xương ở cả hai phía -> mơ hồ -> fail closed
    sym = make_bone(lambda x, y, z: (z < -2.0) | (z > 14.0), origin=(-30, -30, -20.0), shape=(60, 60, 70))
    with pytest.raises(CrownAxisError, match="mơ hồ"):
        estimate_crown_axis(v, f, (0, 0, -1), sym, cfg("max_var", ray_length_mm=12.0))
    # ra ngoài FOV -> fail closed (không đoán)
    tiny = make_bone(lambda x, y, z: z < 0, shape=(4, 4, 4), origin=(-2, -2, -2))
    with pytest.raises(CrownAxisError, match="FOV"):
        estimate_crown_axis(v, f, (0, 0, -1), tiny, cfg("max_var"))


# ------------------------------------------------------------- 6. nón
def test_cone_end_is_centroid_plus_max_projection_denct_formula_off_by_h_over_4():
    h, rad = 12.0, 3.0
    v, f = cone_mesh(rad, h)
    v = v + np.array([0.0, 0.0, 4.0])          # nón nằm trên mặt xương, đáy z=4, đỉnh z=16
    apex = np.array([0.0, 0.0, 16.0])
    bone = make_bone(lambda x, y, z: z > 18.0, origin=(-30, -30, -5.0), shape=(60, 60, 60))
    r = estimate_crown_axis(v, f, (0, 0, 1), bone, cfg("max_var", ray_length_mm=8.0, min_eigengap_ratio=0.01))
    assert np.allclose(r.axis_lps, (0, 0, 1), atol=1e-9)
    assert np.allclose(r.apical_end_lps, apex, atol=1e-9)             # centroid + max chiếu = đỉnh nón
    # công thức DenCT: tâm (thể tích) + extent/2 lệch h/4
    cv = volume_centroid(v, f)
    denct = cv + np.array(r.axis_lps) * (r.extent_mm / 2.0)
    assert abs(np.linalg.norm(denct - apex) - h / 4.0) < 1e-9
    # đầu đúng với CÙNG tâm thể tích
    proj_max = float(((v - cv) @ np.array(r.axis_lps)).max())
    assert np.allclose(cv + proj_max * np.array(r.axis_lps), apex, atol=1e-9)


# ------------------------------------------------------ 7. biến đổi cứng
def test_rigid_transform_equivariance():
    v, f = box_mesh((3.0, 4.0, 7.0))
    base = np.array([0.0, 0.0, -1.0])
    ref_axis = estimate_crown_axis(v + [0, 0, 8.0], f, base, make_bone(lambda x, y, z: z < 2.0), cfg("max_var", ray_length_mm=6.0))
    Rm = rot([0, 1, 0], 25.0)
    t = np.array([2.0, -1.0, 3.0])
    vt = (v + [0, 0, 8.0]) @ Rm.T + t
    # mask xoay: điều kiện (p-t)ᵀR có thành phần z < 2
    bone_t = make_bone(lambda x, y, z: ((np.stack([x, y, z], -1) - t) @ Rm)[..., 2] < 2.0, shape=(80, 80, 80), origin=(-40, -40, -40))
    r = estimate_crown_axis(vt, f, Rm @ base, bone_t, cfg("max_var", ray_length_mm=6.0))
    assert np.allclose(r.axis_lps, Rm @ np.array(ref_axis.axis_lps), atol=1e-9)
    assert np.allclose(r.eigenvalues, ref_axis.eigenvalues, rtol=1e-9)


def test_config_requires_all_params_and_rejects_bad():
    with pytest.raises(TypeError):
        CrownAxisConfig(axis_rule="max_var")  # type: ignore[call-arg]
    for kw in ({"axis_rule": "x"}, {"max_angle_to_reference_deg": 90.0}, {"min_eigengap_ratio": 0.0},
               {"max_extent_mm": float("nan")}, {"min_bone_fraction_diff": 0.0}, {"ray_step_mm": 99.0}):
        with pytest.raises(CrownAxisError):
            cfg(**kw)


def test_extent_gate():
    v, f = box_mesh((3.0, 4.0, 7.0))
    with pytest.raises(CrownAxisError, match="max_extent_mm"):
        estimate_crown_axis(v + [0, 0, 8.0], f, (0, 0, -1), make_bone(lambda x, y, z: z < 2.0), cfg("max_var", max_extent_mm=10.0))


# -------------------------------------------------- 8. hồi quy bit-identical
GOLDEN_SHA256 = "473b25b0a79c3fdf56684f737756b4e51b88530243b3128aa5504179191f09b4"  # planner TRƯỚC K24 + K11h (wp/K11h@d434cb9, Lead tính lại 10/12; trước K11h: 9414094577f5...)


_POST_GOLDEN_OPTIONAL_PLAN_FIELDS = ("platform_diameter_mm", "collar_height_mm", "apex_diameter_mm", "apical_dome_height_mm")


def _plan_dict(plan):
    # V2-174+V2-164 (2f555410, merged e46bc6a4) appended four optional catalog-dimension fields to
    # ImplantPlan after this golden was frozen. They are None for every candidate here; drop them ONLY
    # when None so the pre-K24 golden still proves bit-identical poses and metrics (a value would count).
    d = dataclasses.asdict(plan)
    for k in _POST_GOLDEN_OPTIONAL_PLAN_FIELDS:
        if k in d and d[k] is None:
            del d[k]
    return d


def _digest(out):
    parts = [repr((c.id, _plan_dict(c.plan), sorted(c.metrics.items()))) for c in out.candidates]
    parts.append(repr(sorted((k, val) for k, val in out.provenance.items() if k != "series_uid")))
    parts.append(repr((out.pose_count, out.catalog_count, out.scenario_count, out.roi_bbox_ijk)))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


@pytest.fixture(scope="module")
def r46(tmp_path_factory):
    d = tmp_path_factory.mktemp("k24_r46")
    P.write_phantom(d, noise_sd=0.0, seed=0)
    vol = load_series(d)
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    return {
        "vol": vol,
        "bone": LabelMap.from_volume(P.bone_fn(x, y, z), vol),
        "canal": LabelMap.from_volume(P.canal_fn(x, y, z), vol),
        "catalog": load_catalog(REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json"),
    }


def _run(r46, **grid_kw):
    meta = CatalogMetadata(catalog_id="SYNTH-CAT-01", version="2026.1-synth", approved_by="SYNTHETIC-REVIEWER-1",
                           source="config/catalogs/SYNTHETIC.json")
    meas = MeasurementConfig(config_version="MEAS-SYNTH-1", approved_by="SYNTHETIC-REVIEWER-1", min_wall_mm=1.5,
                             error_budget_mm=1.0, roi_padding_mm=15.0)
    pro = ProstheticTarget(site_fdi=46, ideal_platform_lps=(0.0, 0.0, P.CREST_Z), ideal_axis_lps=(0.0, 0.0, -1.0),
                           buccolingual_dir_lps=(1.0, 0.0, 0.0), prosthetic_space_mm=9.5)
    base = dict(apical_offsets_mm=(0.0, -1.0), buccolingual_offsets_mm=(0.0, 0.5), mesiodistal_offsets_mm=(0.0,),
                tilt_angles_deg=(0.0, 10.0), tilt_azimuths_deg=(0.0, 90.0, 180.0), max_candidates=500,
                catalog_subset_refs=("SYNTH-3.0x10.0", "SYNTH-4.0x10.0"))
    base.update(grid_kw)
    inp = PlannerInput(case_ref="IVN-SYNTH-K24", volume=r46["vol"], masks=AnatomyMasks(bone=r46["bone"], mandibular_canal=r46["canal"]),
                       prosthetic=pro, catalog=r46["catalog"], catalog_meta=meta,
                       config=PlannerConfig(search_grid=SearchGridConfig(**base), measurement=meas))
    return plan_with_diagnostics(inp)


def test_extra_axes_empty_is_bit_identical_to_pre_k24_golden(r46):
    out = _run(r46)
    assert len(out.candidates) == 32
    assert _digest(out) == GOLDEN_SHA256
    assert _digest(_run(r46, extra_axes_lps=())) == GOLDEN_SHA256
    assert "pose_sources" not in out.provenance


def test_extra_axes_hook_labels_counts_and_prefix_unchanged(r46):
    t = math.radians(8.0)
    ax = (math.sin(t), 0.0, -math.cos(t))
    base = _run(r46)
    out = _run(r46, extra_axes_lps=(ax,))
    n_off = 2 * 2 * 1
    assert out.pose_count == base.pose_count + n_off
    assert len(out.candidates) == len(base.candidates) + n_off * 2
    # các ứng viên cũ giữ nguyên (chỉ số pose cũ không đổi)
    old = {c.id: c for c in base.candidates}
    for c in out.candidates:
        if c.id in old:
            assert c.metrics == old[c.id].metrics
    new = [c for c in out.candidates if c.id not in old]
    assert len(new) == n_off * 2
    src = out.provenance["pose_sources"]
    assert set(src.values()) == {"crown_pca"} and len(src) == n_off
    for c in new:
        assert c.metrics["prosthetic_angle_deg"] == pytest.approx(8.0, abs=1e-9)
        assert set(c.metrics) == set(old[next(iter(old))].metrics)  # đầy đủ metric canonical
        assert str(int(c.id.split("__p")[1][:4])) in src
    # max_candidates tính cả trục thêm
    with pytest.raises(PlannerError, match="max_candidates"):
        _run(r46, extra_axes_lps=(ax,), max_candidates=len(base.candidates) + n_off * 2 - 1)
    # trục không đơn vị / ngược chiều bị từ chối
    with pytest.raises(PlannerError):
        _run(r46, extra_axes_lps=((0.0, 0.0, -2.0),))
    with pytest.raises(PlannerError, match="90"):
        _run(r46, extra_axes_lps=((0.0, 0.0, 1.0),))


# ------------------------------------------------------------------- 9. I1
def item(ref, d, l):
    return CatalogItem("M", "mod", ref, d, l, "standard", "P")


CAT = [item("A", 4.0, 10.0), item("B", 3.5, 10.0), item("C", 4.5, 10.0), item("D", 4.0, 11.5), item("E", 4.0, 8.0),
       item("F", 5.0, 13.0)]


def sel(items=CAT, **kw):
    base = dict(method="ivn_maxscore", rel_tol_d=0.125, rel_tol_l=0.2, allow_wider=True, allow_longer=True)
    base.update(kw)
    return select_catalog_refs(items, 4.0, 10.0, **base)


def test_i1_hand_computed_scores_and_ranking():
    m = {x.ref: x for x in sel()}
    assert m["A"].score == 0.0 and m["A"].eps_d == 0.0 and m["A"].eps_l == 0.0
    assert m["B"].eps_d == pytest.approx(0.125) and m["B"].score == pytest.approx(1.0)   # đúng biên -> đạt
    assert m["D"].eps_l == pytest.approx(0.15) and m["D"].score == pytest.approx(0.75)
    assert m["E"].score == pytest.approx(1.0)
    assert "F" not in m                                       # eD=.25 -> score 2
    assert catalog_subset_refs(sel()) == ("A", "D", "E", "B", "C")
    # A 0; D 0.75; B,C,E cùng score 1.0 (biên) -> eps_d: E=0 < B=C=.125 -> ref: B < C


def test_i1_tiebreak_boundary_permutation():
    r = sel()
    assert [x.ref for x in r] == ["A", "D", "E", "B", "C"]
    for perm in (CAT[::-1], CAT[3:] + CAT[:3]):
        assert sel(perm) == r
    # ref quyết định khi (score, eD, eL) bằng nhau
    a = sel([item("Z", 3.5, 10.0), item("Y", 4.5, 10.0)])
    assert [x.ref for x in a] == ["Y", "Z"]


def test_i1_one_sided_and_fail_closed():
    assert {x.ref for x in sel(allow_wider=False)} == {"A", "B", "D", "E"}
    assert {x.ref for x in sel(allow_longer=False)} == {"A", "B", "C", "E"}
    assert {x.ref for x in sel(allow_wider=False, allow_longer=False)} == {"A", "B", "E"}
    with pytest.raises(CatalogSelectError):          # không lùi về mục gần nhất
        select_catalog_refs([item("F", 5.0, 13.0)], 4.0, 10.0, method="ivn_maxscore", rel_tol_d=0.1, rel_tol_l=0.1, allow_wider=True, allow_longer=True)
    with pytest.raises(CatalogSelectError):
        sel(allow_wider=False, items=[item("C", 4.5, 10.0)])
    with pytest.raises(CatalogSelectError):
        sel(items=[])


@pytest.mark.parametrize("kw", [dict(rel_tol_d=float("nan")), dict(rel_tol_l=0.0), dict(rel_tol_d=-1.0),
                                dict(rel_tol_l=float("inf")), dict(allow_wider=1)])
def test_i1_invalid_params_raise(kw):
    with pytest.raises(CatalogSelectError):
        sel(**kw)


@pytest.mark.parametrize("d,l", [(float("nan"), 10.0), (0.0, 10.0), (4.0, -1.0), (True, 10.0), (4.0, float("inf"))])
def test_i1_invalid_targets_raise(d, l):
    with pytest.raises(CatalogSelectError):
        select_catalog_refs(CAT, d, l, method="ivn_maxscore", rel_tol_d=0.1, rel_tol_l=0.1, allow_wider=True, allow_longer=True)


def test_i1_required_args_and_nan_item():
    with pytest.raises(CatalogSelectError):  # ivn_maxscore: thiếu dung sai bắt buộc -> fail closed
        select_catalog_refs(CAT, 4.0, 10.0, method="ivn_maxscore")
    bad = type("I", (), {"ref": "N", "diameter_mm": float("nan"), "length_mm": 10.0})()
    with pytest.raises(CatalogSelectError):
        sel(items=[bad])

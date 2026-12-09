"""Test đáp án giải tích cho ivn.seg_post (K8) — synthetic."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.seg_post import (
    LabelExpectation, SegPostError, fill_holes, filter_islands, mask_qc_report, morph,
)
from ivn.seg_runner import (
    DEFAULT_MODEL_VERSION, REVIEW_STATUS_DRAFT_AI, SegRunnerConfig, run_segmentation,
)


def _aff(spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), rot_deg=0.0):
    a = np.eye(4)
    a[:3, :3] = np.diag(spacing)  # cột 0=i(sx),1=j(sy),2=k(sz)
    if rot_deg:
        t = math.radians(rot_deg)
        r = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
        a[:3, :3] = r @ a[:3, :3]
    a[:3, 3] = origin
    return a


def _ball(shape, center_kji, r_mm, spacing):
    sx, sy, sz = spacing
    k, j, i = np.indices(shape)
    d2 = ((k - center_kji[0]) * sz) ** 2 + ((j - center_kji[1]) * sy) ** 2 + ((i - center_kji[2]) * sx) ** 2
    return d2 <= r_mm ** 2


def test_keep_largest_two_spheres():
    m = _ball((40, 40, 60), (20, 20, 15), 8, (1, 1, 1)) | _ball((40, 40, 60), (20, 20, 48), 3, (1, 1, 1))
    lm = LabelMap(m, _aff())
    out, rep = filter_islands(lm, "x", structure_role="support", keep_largest_n=1)
    assert rep.components_before == 2 and rep.components_after == 1
    assert np.array_equal(out.data, _ball((40, 40, 60), (20, 20, 15), 8, (1, 1, 1)))
    assert len(rep.removed_volumes_mm3) == 1
    assert rep.removed_volumes_mm3[0] == pytest.approx(int(_ball((40, 40, 60), (20, 20, 48), 3, (1, 1, 1)).sum()))
    # giải tích: 4/3 pi r^3 trong ~5%
    assert rep.kept_volumes_mm3[0] == pytest.approx(4 / 3 * math.pi * 512, rel=0.05)
    assert np.array_equal(out.affine, lm.affine) and out.shape == lm.shape
    assert out.data is not lm.data


def test_min_volume_boundary_and_spacing():
    sp = (0.5, 0.5, 2.0)  # voxel 0.5 mm3
    m = np.zeros((10, 20, 20), bool)
    m[1:3, 1:3, 1:3] = True   # 8 vox = 4.0 mm3
    m[6:9, 10:13, 10:13] = True  # 27 vox = 13.5 mm3
    lm = LabelMap(m, _aff(sp))
    o, rep = filter_islands(lm, "x", structure_role="support", min_volume_mm3=4.0)  # bằng đúng ngưỡng -> giữ
    assert rep.components_after == 2
    o, rep = filter_islands(lm, "x", structure_role="support", min_volume_mm3=4.0001)
    assert rep.components_after == 1 and rep.removed_voxels == 8
    assert rep.removed_volumes_mm3 == (4.0,)
    o, rep = filter_islands(lm, "x", structure_role="support", min_volume_mm3=13.5)
    assert rep.components_after == 1 and rep.kept_volumes_mm3 == (13.5,)


def test_connectivity_param():
    m = np.zeros((6, 6, 6), bool)
    m[1, 1, 1] = True
    m[2, 2, 2] = True  # chỉ chạm đỉnh
    lm = LabelMap(m, _aff())
    assert filter_islands(lm, "x", structure_role="support", keep_largest_n=5, connectivity=26)[1].components_before == 1
    assert filter_islands(lm, "x", structure_role="support", keep_largest_n=5, connectivity=6)[1].components_before == 2


def test_filter_invalid_inputs():
    lm = LabelMap(np.ones((3, 3, 3), bool), _aff())
    with pytest.raises(SegPostError):
        filter_islands(np.ones((3, 3, 3), bool), "x", structure_role="support", keep_largest_n=1)
    for kw in ({}, {"min_volume_mm3": 1.0, "keep_largest_n": 1}, {"min_volume_mm3": -1.0},
               {"min_volume_mm3": float("nan")}, {"keep_largest_n": 0}, {"keep_largest_n": True}):
        with pytest.raises(SegPostError):
            filter_islands(lm, "x", structure_role="support", **kw)
    with pytest.raises(SegPostError):
        filter_islands(lm, "", structure_role="support", keep_largest_n=1)
    with pytest.raises(SegPostError):
        filter_islands(lm, "x", structure_role="support", keep_largest_n=1, connectivity=7)


def test_empty_mask_ok():
    lm = LabelMap(np.zeros((3, 3, 3), bool), _aff())
    o, rep = filter_islands(lm, "x", structure_role="support", keep_largest_n=1)
    assert rep.components_before == 0 and rep.warnings and not o.data.any()


def test_fill_hollow_sphere_volume():
    sp = (1.0, 1.0, 1.0)
    shell = _ball((50, 50, 50), (25, 25, 25), 15, sp) & ~_ball((50, 50, 50), (25, 25, 25), 9, sp)
    lm = LabelMap(shell, _aff())
    out, rep = fill_holes(lm, "x", structure_role="support")
    assert np.array_equal(out.data, _ball((50, 50, 50), (25, 25, 25), 15, sp))
    vol = out.data.sum()
    assert vol == pytest.approx(4 / 3 * math.pi * 15 ** 3, rel=0.02)
    assert rep.voxels_added == int(_ball((50, 50, 50), (25, 25, 25), 9, sp).sum())
    assert rep.volume_added_mm3 == pytest.approx(rep.voxels_added * 1.0)


def test_fill_open_cavity_not_filled():
    sp = (1.0, 1.0, 1.0)
    shell = _ball((50, 50, 50), (25, 25, 25), 15, sp) & ~_ball((50, 50, 50), (25, 25, 25), 9, sp)
    shell[25, 25, 25:] = False  # đục ống thông ra mặt +i (biên mảng)
    lm = LabelMap(shell, _aff())
    out, rep = fill_holes(lm, "x", structure_role="support")
    assert rep.voxels_added == 0 and np.array_equal(out.data, shell)


def test_fill_per_slice_vs_3d():
    # Hình trụ rỗng dọc k, hở 2 đầu: 3D không lấp, per-slice (axis 0) lấp
    m = np.zeros((10, 20, 20), bool)
    k, j, i = np.indices(m.shape)
    rr = np.hypot(j - 10, i - 10)
    m[(rr <= 6) & (rr > 3)] = True
    lm = LabelMap(m, _aff())
    assert fill_holes(lm, "x", structure_role="support", mode="3d")[1].voxels_added == 0
    o, rep = fill_holes(lm, "x", structure_role="support", mode="per_slice_axis=0")
    assert np.array_equal(o.data, (rr <= 6) & np.ones_like(m))
    # tương đương vòng lặp scipy theo lát
    from scipy import ndimage as ndi
    ref = np.stack([ndi.binary_fill_holes(m[s]) for s in range(10)])
    assert np.array_equal(o.data, ref)
    assert fill_holes(lm, "x", structure_role="support", mode="per_slice_axis=1")[0].shape == lm.shape
    w = fill_holes(lm, "x", structure_role="support", mode="per_slice_axis=0", max_added_fraction=0.01)[1].warnings
    assert w
    for bad in ("2d", "per_slice_axis=3", "per_slice_axis=x", None):
        with pytest.raises(SegPostError):
            fill_holes(lm, "x", structure_role="support", mode=bad)


def test_morph_anisotropic_extents():
    sp = (0.25, 0.25, 1.0)
    shape = (24, 100, 100)
    R, d = 4.0, 1.0
    lm = LabelMap(_ball(shape, (12, 50, 50), R, sp), _aff(sp))
    for op, sign in (("dilate", 1), ("erode", -1)):
        out, rep = morph(lm, "x", op, d, structure_role="support")
        idx = np.argwhere(out.data)
        ext_k = (idx[:, 0].max() - idx[:, 0].min()) * 1.0 / 2
        ext_j = (idx[:, 1].max() - idx[:, 1].min()) * 0.25 / 2
        ext_i = (idx[:, 2].max() - idx[:, 2].min()) * 0.25 / 2
        assert abs(ext_k - (R + sign * d)) <= 1.0 + 1e-9
        assert abs(ext_j - (R + sign * d)) <= 0.25 + 1e-9
        assert abs(ext_i - (R + sign * d)) <= 0.25 + 1e-9
        assert rep.radius_voxels_kji == (1, 4, 4)
        assert out.shape == lm.shape and np.array_equal(out.affine, lm.affine)
    # dilate ⊇ original ⊇ erode ; open ⊆ orig ⊆ close
    assert (morph(lm, "x", "dilate", d, structure_role="support")[0].data | lm.data).sum() == morph(lm, "x", "dilate", d, structure_role="support")[0].data.sum()
    assert not (morph(lm, "x", "open", d, structure_role="support")[0].data & ~lm.data).any()
    assert not (lm.data & ~morph(lm, "x", "close", d, structure_role="support")[0].data).any()


def test_morph_isotropic_volume_and_noop_warn():
    lm = LabelMap(_ball((40, 40, 40), (20, 20, 20), 8, (1, 1, 1)), _aff())
    out, rep = morph(lm, "x", "dilate", 2.0, structure_role="support")
    # tổng Minkowski của hai cầu lưới nằm trong cầu R=10, thiếu vài % do lượng tử hóa
    assert 4 / 3 * math.pi * 10 ** 3 * 0.87 <= out.data.sum() <= 4 / 3 * math.pi * 10 ** 3 * 1.02
    assert np.argwhere(out.data)[:, 0].max() - 20 == 10
    o2, r2 = morph(lm, "x", "dilate", 0.4, structure_role="support")
    assert r2.warnings and np.array_equal(o2.data, lm.data)
    for bad in (0, -1, float("inf"), True, "a"):
        with pytest.raises(SegPostError):
            morph(lm, "x", "dilate", bad, structure_role="support")
    with pytest.raises(SegPostError):
        morph(lm, "x", "blur", 1.0, structure_role="support")
    with pytest.raises(SegPostError):
        morph(lm.data, "x", "dilate", 1.0, structure_role="support")


def test_morph_edge_crop_equivalence():
    # kết quả crop-bbox phải bằng kết quả toàn mảng (kể cả mask sát biên)
    from ivn.seg_post import _ellipsoid_structure
    from scipy import ndimage as ndi
    rng = np.random.default_rng(0)
    m = np.zeros((20, 24, 22), bool)
    m[0:5, 3:9, 15:22] = rng.random((5, 6, 7)) > 0.3
    lm = LabelMap(m, _aff((0.5, 0.5, 1.0)))
    st, _ = _ellipsoid_structure(1.0, (1.0, 0.5, 0.5))
    for op, f in (("dilate", lambda a: ndi.binary_dilation(a, st)),
                  ("erode", lambda a: ndi.binary_erosion(a, st, border_value=0)),
                  ("close", lambda a: ndi.binary_erosion(ndi.binary_dilation(a, st), st, border_value=0)),
                  ("open", lambda a: ndi.binary_dilation(ndi.binary_erosion(a, st, border_value=0), st))):
        assert np.array_equal(morph(lm, "x", op, 1.0, structure_role="support")[0].data, f(m)), op


def test_qc_touch_fov_bbox_overlap_rotated_affine():
    aff = _aff((0.5, 0.5, 1.0), origin=(10, 20, 30), rot_deg=30)
    a = np.zeros((10, 20, 20), bool)
    a[0:4, 5:10, 5:10] = True  # chạm k_min
    b = np.zeros_like(a)
    b[5:8, 5:8, 5:8] = True
    c = np.zeros_like(a)
    c[6:8, 6:8, 6:8] = True  # nằm trong b -> chồng lấn 8 voxel
    ma, mb, mc = (LabelMap(x, aff) for x in (a, b, c))
    rep = mask_qc_report({"a": ma, "b": mb, "c": mc})
    assert rep.passed is None and not rep.evaluated and rep.review_effect == "none"
    assert rep.labels["a"].touches_fov_faces == ("k_min",)
    assert rep.labels["b"].touches_fov_faces == ()
    assert rep.overlaps == (("b", "c", 8, 8 * 0.25),)
    assert rep.labels["a"].volume_mm3 == pytest.approx(4 * 25 * 0.25)
    # bbox LPS: góc voxel (i=5,j=5,k=0) -> affine @ ...
    lo = (aff @ np.array([5, 5, 0, 1.0]))[:3]
    hi = (aff @ np.array([9, 9, 3, 1.0]))[:3]
    corners = np.array([aff @ np.array([i, j, k, 1.0]) for i in (5, 9) for j in (5, 9) for k in (0, 3)])[:, :3]
    assert np.allclose(rep.labels["a"].bbox_lps_min, corners.min(0))
    assert np.allclose(rep.labels["a"].bbox_lps_max, corners.max(0))
    assert rep.labels["a"].components == 1
    assert rep.to_dict()["labels"]["a"]["touches_fov_faces"] == ["k_min"]


def test_qc_expectations():
    aff = _aff()
    a = np.zeros((10, 10, 10), bool)
    a[0:3, 0:3, 0:3] = True
    a[6:8, 6:8, 6:8] = True  # 2 thành phần, 27+8=35 mm3
    ma = LabelMap(a, aff)
    ok = mask_qc_report({"a": ma}, expectations={"a": LabelExpectation(volume_mm3_range=(30, 40), max_components=2, may_touch_fov=True)})
    assert ok.passed is True and not ok.warnings
    bad = mask_qc_report({"a": ma, "z": ma}, expectations={
        "a": LabelExpectation(volume_mm3_range=(100, 200), max_components=1, may_touch_fov=False),
        "missing": LabelExpectation(max_components=1)})
    assert bad.passed is False and len(bad.warnings) >= 5  # vol, comp, fov, missing, overlap a/z
    assert bad.unchecked_labels == ("z",)
    with pytest.raises(SegPostError):
        LabelExpectation()
    with pytest.raises(SegPostError):
        LabelExpectation(volume_mm3_range=(5, 1))
    with pytest.raises(SegPostError):
        mask_qc_report({"a": ma}, expectations={"a": (1, 2)})
    with pytest.raises(SegPostError):
        mask_qc_report({"a": np.ones((2, 2, 2), bool)})
    with pytest.raises(SegPostError):
        mask_qc_report({})
    mb = LabelMap(a, _aff(origin=(1, 0, 0)))
    with pytest.raises(SegPostError):
        mask_qc_report({"a": ma, "b": mb})


def test_rotated_affine_preserved_all_ops():
    aff = _aff((0.3, 0.3, 0.8), origin=(5, 6, 7), rot_deg=47)
    lm = LabelMap(_ball((20, 40, 40), (10, 20, 20), 4, (0.3, 0.3, 0.8)), aff)
    for out in (filter_islands(lm, "x", structure_role="support", keep_largest_n=1)[0], fill_holes(lm, "x", structure_role="support")[0], morph(lm, "x", "erode", 0.5, structure_role="support")[0]):
        assert np.array_equal(out.affine, aff) and out.shape == lm.shape and out.affine is not lm.affine


def test_seg_post_does_not_touch_review():
    src = Path(__file__).resolve().parent.parent / "ivn" / "seg_post.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [getattr(n, "module", "") or ""] + [a.name for a in n.names]
            assert not any("review" in x for x in names)


def test_seg_runner_island_opt_in(tmp_path):
    shape = (12, 30, 30)
    aff = _aff((0.5, 0.5, 1.0))
    vol = Volume(data=np.random.default_rng(1).normal(size=shape).astype(np.float32), affine=aff,
                 spacing=(0.5, 0.5, 1.0), series_uid="S", provenance={})
    raw = np.zeros(shape, np.int16)
    raw[2:8, 2:20, 2:20] = 1
    raw[10, 25, 25] = 1       # đảo 0.25 mm3
    raw[2:5, 22:24, 22:24] = 5  # canal nhỏ, không bị lọc
    cfg = SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=tmp_path / "c", model_version=DEFAULT_MODEL_VERSION)
    run = lambda v, d, c: raw
    base = run_segmentation(vol, cfg, runner_fn=run)
    assert base.metadata["island_filtered_labels"] == []
    assert base.labels["maxilla_upper_skull"].data.sum() == raw[raw == 1].size
    res = run_segmentation(vol, cfg, runner_fn=run, island_filter_min_volume_mm3=10.0)  # từ cache
    assert res.metadata["island_filtered_labels"] == ["maxilla_upper_skull"]
    assert res.metadata["review_status"] == REVIEW_STATUS_DRAFT_AI
    assert res.labels["maxilla_upper_skull"].data.sum() == 6 * 18 * 18
    assert res.labels["mandibular_canal"].data.sum() == 12
    assert res.metadata["island_filter_reports"]["maxilla_upper_skull"]["components_before"] == 2
    assert base.labels["maxilla_upper_skull"].data[10, 25, 25]  # kết quả gốc không bị sửa


# ----------------------------------------------------------------- K8R hồi quy
def _canal():
    m = np.zeros((10, 20, 20), bool)
    m[2:4, 2:4, 0:8] = True
    m[2:4, 2:4, 12:20] = True  # canal đứt 2 đoạn
    return LabelMap(m, _aff())


def test_k8r1_hazard_cannot_lose_voxels():
    lm = _canal()
    with pytest.raises(SegPostError):
        filter_islands(lm, "mandibular_canal", structure_role="hazard", keep_largest_n=1)
    for op in ("erode", "open"):
        with pytest.raises(SegPostError):
            morph(lm, "mandibular_canal", op, 1.0, structure_role="hazard")
    # chỉ-thêm thì được
    o, _ = morph(lm, "c", "dilate", 1.0, structure_role="hazard")
    assert (o.data | lm.data).sum() == o.data.sum() >= lm.data.sum()
    o, _ = morph(lm, "c", "close", 2.0, structure_role="hazard")
    assert not (lm.data & ~o.data).any()
    fill_holes(lm, "c", structure_role="hazard")


def test_k8r1_role_required_and_validated():
    lm = _canal()
    for bad in (None, "", "bone", True):
        with pytest.raises(SegPostError):
            fill_holes(lm, "x", structure_role=bad)
        with pytest.raises(SegPostError):
            filter_islands(lm, "x", structure_role=bad, keep_largest_n=1)
        with pytest.raises(SegPostError):
            morph(lm, "x", "dilate", 1.0, structure_role=bad)
    with pytest.raises(TypeError):
        fill_holes(lm, "x")  # thiếu structure_role


def test_k8r2_support_loss_reported_mm3_and_percent():
    lm = _canal()
    o, rep = morph(lm, "bone", "erode", 1.0, structure_role="support")
    assert rep.voxels_after == 0 and rep.voxels_removed == 64
    assert any("MẤT 64.000 mm³" in w and "100.00%" in w for w in rep.warnings)
    o, r2 = filter_islands(lm, "bone", structure_role="support", keep_largest_n=1)
    assert r2.removed_voxels == 32 and any("50.00%" in w and "32.000 mm³" in w for w in r2.warnings)
    # close hazard ở biên FOV không được mòn
    m = np.zeros((8, 8, 8), bool)
    m[0:3, 3:5, 3:5] = True
    o, rep = morph(LabelMap(m, _aff()), "c", "close", 1.0, structure_role="hazard")
    assert not (m & ~o.data).any()


def test_k8r5_fill_always_warns_when_added():
    sp = (1.0, 1.0, 1.0)
    shell = _ball((30, 30, 30), (15, 15, 15), 9, sp) & ~_ball((30, 30, 30), (15, 15, 15), 4, sp)
    o, rep = fill_holes(LabelMap(shell, _aff()), "bone", structure_role="support")
    assert rep.voxels_added > 0 and any("THÊM" in w for w in rep.warnings)
    assert not fill_holes(LabelMap(o.data, _aff()), "bone", structure_role="support")[1].warnings


def _mini_result(tmp_path, ids=None):
    shape = (12, 30, 30)
    vol = Volume(data=np.random.default_rng(1).normal(size=shape).astype(np.float32), affine=_aff((0.5, 0.5, 1.0)),
                 spacing=(0.5, 0.5, 1.0), series_uid="S", provenance={})
    raw = np.zeros(shape, np.int16)
    raw[2:8, 2:20, 2:20] = 1
    raw[10, 25, 25] = 1
    raw[2:4, 2:4, 22:24] = 5
    raw[2:4, 8:10, 22:24] = 5
    cfg = SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=tmp_path / "c", model_version=DEFAULT_MODEL_VERSION)
    return run_segmentation(vol, cfg, runner_fn=lambda v, d, c: raw)


def test_k8r3_k8r4_runner_name_guard_and_warnings(tmp_path):
    from dataclasses import replace
    from ivn.seg_runner import SegmentationError, apply_island_filter
    base = _mini_result(tmp_path)
    res = apply_island_filter(base, min_volume_mm3=10.0)
    assert res.labels["mandibular_canal"].data.sum() == base.labels["mandibular_canal"].data.sum()
    assert any("maxilla_upper_skull" in w and "MẤT" in w for w in res.metadata["warnings"])
    assert res.metadata["review_status"] == REVIEW_STATUS_DRAFT_AI
    # label_ids bị xóa mục 5: canal vẫn không bị lọc theo tên? -> fail closed vì tên không có trong label_ids
    bad_ids = {k: v for k, v in base.label_ids.items() if k != 5}
    tampered = replace(base, label_ids=bad_ids) if hasattr(base, "__dataclass_fields__") else None
    if tampered is None:
        tampered = type(base)(labels=base.labels, label_ids=bad_ids, model_version=base.model_version,
                              device_used=base.device_used, input_sha256=base.input_sha256,
                              from_cache=base.from_cache, runtime_seconds=base.runtime_seconds,
                              metadata=base.metadata)
    with pytest.raises(SegmentationError):
        apply_island_filter(tampered, min_volume_mm3=10.0)
    # id 5 gắn tên khác -> mâu thuẫn
    swapped = type(base)(labels=base.labels, label_ids={**base.label_ids, 5: "x"}, model_version=base.model_version,
                         device_used=base.device_used, input_sha256=base.input_sha256, from_cache=base.from_cache,
                         runtime_seconds=base.runtime_seconds, metadata=base.metadata)
    with pytest.raises(SegmentationError):
        apply_island_filter(swapped, min_volume_mm3=10.0)

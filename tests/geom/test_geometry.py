"""Tests on SYNTHETIC phantoms with analytic ground truth."""
import numpy as np
import pytest

from ivn.geom import phantom as P
from ivn.geom.dicom_io import IngestError, load_series
from ivn.geom.geometry import (
    GeometryError,
    Implant,
    clearance_to_structure,
    conservative_clearance_bound_mm,
    planned_augmentation,
)
from ivn.geom.grid import LabelMap
from ivn.geom.pipeline import run_case

CFG = dict(min_wall_mm=1.5, error_budget_mm=1.0)  # DEMO values, not clinical


@pytest.fixture(scope="module")
def std_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("std")
    P.write_phantom(d)
    return d


@pytest.fixture(scope="module")
def std_case(std_dir):
    return run_case(std_dir, **CFG)


# --- Ingestion -------------------------------------------------------------
def test_ingest_sorts_by_position_and_keeps_anisotropic_spacing(std_dir):
    vol = load_series(std_dir)
    assert vol.spacing == pytest.approx((0.30, 0.25, 0.40))
    # voxel (0,0,0) phải là góc BOX_MIN với hướng chuẩn
    assert vol.index_to_lps([0, 0, 0])[0] == pytest.approx(P.BOX_MIN)
    # z tăng đơn điệu theo k dù tên file ngẫu nhiên và InstanceNumber bị đảo
    zs = vol.index_to_lps(np.c_[np.zeros(5), np.zeros(5), np.arange(5)])[:, 2]
    assert np.all(np.diff(zs) > 0)


def test_missing_slice_fails_closed(tmp_path):
    P.write_phantom(tmp_path, drop_slice=30)
    with pytest.raises(IngestError, match="không đều"):
        load_series(tmp_path)


def test_mixed_series_fails_closed(tmp_path):
    P.write_phantom(tmp_path / "a")
    P.write_phantom(tmp_path / "b", seed=1)
    for f in (tmp_path / "b").iterdir():
        f.rename(tmp_path / "a" / f.name)
    with pytest.raises(IngestError, match="series"):
        load_series(tmp_path / "a")


# --- Measurements vs analytic ground truth ---------------------------------
def test_canal_clearance_matches_analytic(std_case, std_dir):
    c = std_case["measurements"][0]
    assert not c["collision"]
    # K7 (Lead duyệt phương án A, 2026-12-09): value_mm là cận dưới bảo thủ = EDT − ‖spacing‖ − cận lấy mẫu ⇒ một chiều:
    # GT − (‖spacing‖ + s_c) − 0.4 ≤ v ≤ GT + 1e-9.
    bound = conservative_clearance_bound_mm(Implant(**P.IMPLANT), load_series(std_dir).spacing, 0.1)
    assert P.GT_CLEARANCE_MM - bound - 0.4 <= c["value_mm"] <= P.GT_CLEARANCE_MM + 1e-9
    assert c["value_after_budget_mm"] == pytest.approx(c["value_mm"] - 1.0)


def test_width_profile_matches_analytic(std_case):
    for row in std_case["width_before"]:
        z = P.CREST_Z - row["depth_mm"]
        assert row["width_mm"] == pytest.approx(float(P.ridge_width(z)), abs=0.35)


def test_deficit_only_near_crest(std_case):
    d = {r["depth_mm"]: r["deficit_mm"] for r in std_case["width_before"]}
    assert d[0] == pytest.approx(3.0, abs=0.35)
    assert d[8] == 0 and d[10] == 0
    # depth 0 nằm đúng mặt phẳng biên trên của vùng ghép (ca suy biến) -> kiểm từ 1.5 mm
    assert all(r["deficit_mm"] <= 0.35 for r in std_case["width_after_target"] if r["depth_mm"] >= 1.5)


def test_graft_volume_formula_exact_and_close_to_analytic(std_case):
    a = std_case["augmentation"]
    assert a["voxel_volume_mm3"] == pytest.approx(0.30 * 0.25 * 0.40, rel=1e-6)
    assert a["planned_volume_cm3"] == pytest.approx(a["planned_volume_mm3"] / 1000, rel=1e-6)
    assert a["planned_volume_mm3"] == pytest.approx(P.GT_AUG_MM3, rel=0.05)
    assert abs(a["planned_volume_mm3"] - P.GT_AUG_MM3) <= a["discretization_uncertainty_mm3"]
    # đếm nhị phân theo tâm voxel lệch lớn — lý do dùng occupancy
    assert a["naive_center_sampling_mm3"] > 1.1 * P.GT_AUG_MM3
    assert a["not_a_biological_prediction"] is True
    assert a["target_removes_existing_bone_voxels"] == 0


# --- Orientation independence ----------------------------------------------
def test_flipped_acquisition_gives_same_numbers(tmp_path, std_case):
    # cột chạy theo -x, lát chồng theo -z (normal = row x col = -z)
    P.write_phantom(tmp_path, row_dir=(-1, 0, 0), col_dir=(0, 1, 0))
    flipped = run_case(tmp_path, **CFG)
    assert flipped["measurements"][0]["value_mm"] == pytest.approx(std_case["measurements"][0]["value_mm"], abs=0.2)
    assert flipped["augmentation"]["planned_volume_mm3"] == pytest.approx(std_case["augmentation"]["planned_volume_mm3"], rel=0.05)


# --- Fail-closed geometry ---------------------------------------------------
def test_collision_detected(std_case):
    m = std_case["_masks"]
    deep = Implant(entry_lps=(0, 0, -21), apex_lps=(0, 0, -37), diameter_mm=4.0)
    c = clearance_to_structure(
        deep, LabelMap.from_volume(m["canal"], m["vol"]), m["vol"], error_budget_mm=1.0, structure_name="canal"
    )
    assert c["collision"] and c["value_mm"] == 0.0


def test_empty_structure_refused(std_case):
    m = std_case["_masks"]
    imp = Implant(**P.IMPLANT)
    with pytest.raises(GeometryError, match="rỗng"):
        clearance_to_structure(
            imp, LabelMap.from_volume(np.zeros_like(m["canal"]), m["vol"]), m["vol"],
            error_budget_mm=1.0, structure_name="canal",
        )


def test_implant_outside_fov_refused(std_case):
    m = std_case["_masks"]
    imp = Implant(entry_lps=(0, 0, -10), apex_lps=(0, 0, -20), diameter_mm=4.0)
    with pytest.raises(GeometryError, match="FOV"):
        clearance_to_structure(
            imp, LabelMap.from_volume(m["canal"], m["vol"]), m["vol"], error_budget_mm=1.0, structure_name="canal"
        )


def test_grid_mismatch_refused(std_case):
    m = std_case["_masks"]
    with pytest.raises(GeometryError, match="shape"):
        planned_augmentation(
            LabelMap(m["target"][:-1], m["vol"].affine),
            LabelMap.from_volume(m["bone"], m["vol"]),
            m["vol"],
        )


# --- Regression: lỗi do review ngoài phát hiện (04/12/2026) -------------------
def test_structure_fully_inside_implant_is_collision(std_case):
    """Trước khi sửa: báo collision=False, clearance 1.33 mm (false-safe)."""
    m = std_case["_masks"]; vol = m["vol"]
    s = np.zeros_like(m["canal"])
    c = vol.lps_to_index([[0, 0, -26]])[0].round().astype(int)
    s[c[2]-1:c[2]+2, c[1]-1:c[1]+2, c[0]-1:c[0]+2] = True
    r = clearance_to_structure(
        Implant(**P.IMPLANT), LabelMap.from_volume(s, vol), vol, error_budget_mm=1.0, structure_name="inner"
    )
    assert r["collision"] and r["interior_overlap"] and r["value_mm"] == 0.0


def test_near_contact_flagged_and_never_negative(std_case):
    m = std_case["_masks"]
    imp = Implant(entry_lps=(0, 0, -21), apex_lps=(0, 0, -35.6), diameter_mm=4.0)  # cách bề mặt ống 0.15 mm
    r = clearance_to_structure(
        imp, LabelMap.from_volume(m["canal"], m["vol"]), m["vol"], error_budget_mm=1.0, structure_name="canal"
    )
    assert r["value_mm"] >= 0
    assert r["collision"] or r["contact_within_discretization"]


def test_non_unit_orientation_rejected(tmp_path):
    import pydicom
    P.write_phantom(tmp_path)
    for f in tmp_path.iterdir():
        ds = pydicom.dcmread(f); ds.ImageOrientationPatient = [2, 0, 0, 0, 1, 0]; ds.save_as(f)
    with pytest.raises(IngestError, match="đơn vị"):
        load_series(tmp_path)


def test_left_handed_orientation_rejected(tmp_path):
    """normal = row x col luôn thuận tay phải; kiểm tra spacing âm/ affine phản chiếu bị chặn."""
    import pydicom
    P.write_phantom(tmp_path)
    for f in tmp_path.iterdir():
        ds = pydicom.dcmread(f); ds.PixelSpacing = [-0.25, 0.30]; ds.save_as(f)
    with pytest.raises(IngestError):
        load_series(tmp_path)


def test_occupancy_bbox_restricted_and_fast(std_case):
    import time
    from ivn.geom.geometry import rasterize_occupancy
    vol = std_case["_masks"]["vol"]
    t = time.time()
    occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=5)
    dt = time.time() - t
    assert dt < 1.0, dt
    vv = 0.30 * 0.25 * 0.40
    assert occ.sum() * vv == pytest.approx(2 * 3.5 * 8 * 6, rel=0.05)  # hộp 7 x 8 x 6 mm = 336 mm³
    with pytest.raises(GeometryError):
        rasterize_occupancy(P.graft_region_fn, vol, ((100, 100, 100), (101, 101, 101)))

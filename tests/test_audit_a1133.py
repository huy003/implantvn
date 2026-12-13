"""AUDIT-33: independent hostile probes for A11-33 (``6360a31``).

Strict xfails are open findings, see docs/audit/AUDIT_A11_33.md. Passing tests
either verify a claim against an analytical answer or pin current behaviour that
the Lead should know about. All data is synthetic except the upstream schema
check, which reads a local OSS clone and skips when it is absent. Real-case
Slicer evidence is recorded in the audit report.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ivn.bone_audit import SocketAuditConfig, audit_extraction_socket
from ivn.bone_quality import GRAY_VALUE_LABEL, BoneQualityError, implant_gray_profile
from ivn.catalog import CatalogError, CatalogItem, load_fsp_catalog
from ivn.catalog_select import CatalogSelectError, compare_catalog_rankings, select_catalog_refs
from ivn.geom import phantom_sinus as ps
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.grid import LabelMap
from ivn.graft_region import GraftRegionError, RidgeProbe
from ivn.sinus_lift import (
    RidgeLiftPlanSpec,
    SinusLiftError,
    SinusLiftPlanSpec,
    simulate_sinus_lift,
)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "slicer" / "ImplantVN"))

from ImplantVNLib.logic.reslice import build_implant_frame  # noqa: E402
from ImplantVNLib.logic.reslice_measure_step import (  # noqa: E402
    ResliceMeasureError,
    sample_raw_intensity,
)


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _affine(seed: int, spacing, shape_kji) -> np.ndarray:
    """Oblique anisotropic voxel->LPS with the grid centre at the origin."""
    affine = np.eye(4)
    affine[:3, :3] = _rotation(seed) * np.asarray(spacing)
    affine[:3, 3] = -affine[:3, :3] @ ((np.asarray(shape_kji[::-1]) - 1) / 2)
    return affine


# --- Bone quality -----------------------------------------------------------

def _profile(data, affine, platform, axis, length=8.0, diameter=4.0):
    frame = build_implant_frame(platform, axis)
    return implant_gray_profile(
        frame.T_lps, length, diameter,
        lambda p, a, t: sample_raw_intensity(data, affine, p, a, t).raw_intensity,
    )


@pytest.mark.parametrize("seed", range(6))
def test_profile_on_oblique_anisotropic_grid_matches_bruteforce_nearest_voxel(seed):
    rng = np.random.default_rng(100 + seed)
    shape = (71, 81, 91)  # odd: the origin is a voxel centre, not a rounding tie
    affine = _affine(seed, (0.25, 0.4, 0.55), shape)
    data = rng.integers(-1000, 3000, size=shape).astype(np.int16)
    axis = _rotation(50 + seed)[:, 2]
    platform = -4 * axis
    res = _profile(data, affine, platform, axis)
    frame = build_implant_frame(platform, axis)
    inverse = np.linalg.inv(affine)

    def voxel(point):
        i, j, k = np.floor(inverse[:3, :3] @ point + inverse[:3, 3] + 0.5).astype(int)
        return float(data[k, j, i])

    u, v = np.asarray(frame.u_bl_lps), np.asarray(frame.v_md_lps)
    centres = platform + np.asarray(res.depths_mm)[:, None] * axis
    assert res.axis_gv == pytest.approx([voxel(c) for c in centres])
    assert res.ring_mean_gv == pytest.approx(
        [np.mean([voxel(c + 1.2 * d) for d in (u, -u, v, -v)]) for c in centres])


def test_profile_is_raw_and_follows_scanner_gain_without_relabelling():
    shape = (41, 41, 41)
    affine = _affine(3, (0.5, 0.5, 0.5), shape)
    data = np.random.default_rng(1).integers(0, 1500, size=shape).astype(float)
    base = _profile(data, affine, (0, 0, -4), (0, 0, 1))
    gained = _profile(2.6 * data - 700, affine, (0, 0, -4), (0, 0, 1))
    assert gained.axis_gv == pytest.approx(2.6 * np.asarray(base.axis_gv) - 700)
    assert gained.ring_mean_gv == pytest.approx(2.6 * np.asarray(base.ring_mean_gv) - 700)
    for word in ("HU", "Misch", "D1", "Lekholm"):
        assert word not in GRAY_VALUE_LABEL
    assert "chưa hiệu chuẩn" in GRAY_VALUE_LABEL


def test_profile_refuses_when_only_the_ring_leaves_the_fov_or_reads_nan():
    data = np.ones((21, 21, 21))
    # Axis voxel column is inside, the 1.2 mm ring around i=0 is not.
    _ = sample_raw_intensity(data, np.eye(4), (0, 10, 2), (0, 0, 1), np.linspace(0, 8, 11))
    with pytest.raises(ResliceMeasureError):
        _profile(data, np.eye(4), (0, 10, 2), (0, 0, 1))
    frame = build_implant_frame((10, 10, 2), (0, 0, 1))
    i, j, k = np.floor(np.asarray((10, 10, 2)) + 1.2 * np.asarray(frame.u_bl_lps) + 0.5).astype(int)
    data[k, j, i] = np.nan
    with pytest.raises(ResliceMeasureError):
        _profile(data, np.eye(4), (10, 10, 2), (0, 0, 1))


@pytest.mark.parametrize("length,diameter", [(0, 4), (-1, 4), (True, 4), (8, np.nan), (8, "4")])
def test_profile_refuses_bad_implant_sizes(length, diameter):
    with pytest.raises(BoneQualityError):
        implant_gray_profile(np.eye(4), length, diameter, lambda p, a, t: t)


# --- Ridge and socket -------------------------------------------------------

CONFIG = SocketAuditConfig(
    probe_radius_mm=2, search_depth_mm=6, sample_step_mm=0.5, min_bone_run_mm=1,
    cortical_cap_depth_mm=0.5, min_capped_fraction=0.75, min_center_recess_mm=1,
    peripheral_inner_radius_mm=1.5,
)
PROBE = RidgeProbe(CONFIG, air_gv=-100, cancellous_gv=100)


@pytest.mark.parametrize("seed", range(8))
def test_roi_crop_equals_full_grid_audit_on_oblique_grids(seed):
    rng = np.random.default_rng(seed)
    shape = (111, 111, 111)  # odd, as above
    affine = _affine(seed, (0.3, 0.35, 0.45), shape)
    axis = _rotation(20 + seed)[:, 0]
    # Half space beyond a plane, with random gray so cortical hits are irregular.
    idx = np.indices(shape)[::-1].reshape(3, -1).T
    along = ((idx @ affine[:3, :3].T + affine[:3, 3]) @ axis).reshape(shape)
    bone = along > 0
    data = np.where(bone, rng.choice([100.0, 170.0], size=shape, p=[0.3, 0.7]), 0.0)
    vol = Volume(data, affine, (0.3, 0.35, 0.45), "synthetic")
    mask = LabelMap(bone, affine)
    site = -2.0 * axis
    cropped = PROBE.audit(mask, vol, site, axis)
    cortical = LabelMap(bone & (data >= 170), affine)
    full = audit_extraction_socket(mask, cortical, site_lps=site, apical_axis_lps=axis, config=CONFIG)
    assert cropped == full


@pytest.mark.parametrize("kwargs", [
    dict(air_gv=np.nan), dict(cancellous_gv=np.inf), dict(air_gv=None), dict(cancellous_gv=True),
    dict(air_gv=100), dict(air_gv=500), dict(cortical_ratio=1.0),
])
def test_missing_or_inverted_calibration_is_refused(kwargs):
    with pytest.raises(GraftRegionError):
        replace(PROBE, **kwargs)
    with pytest.raises(TypeError):
        RidgeProbe(CONFIG)


@pytest.fixture(scope="module")
def sinus_case(tmp_path_factory):
    out = tmp_path_factory.mktemp("sinus")
    truth = ps.write_sinus_phantom(out, seed=11)
    vol = load_series(out)
    vol.data[truth["bone_mask"]] = 170
    return truth, vol


def _sinus_masks(sinus_case):
    truth, vol = sinus_case
    return (LabelMap(truth["bone_mask"].copy(), vol.affine),
            LabelMap(truth["sinus_cavity_mask"].copy(), vol.affine), vol)


def test_ridge_lift_refuses_a_probe_without_config_and_a_site_inside_bone(sinus_case):
    bone, sinus, vol = _sinus_masks(sinus_case)
    spec = RidgeLiftPlanSpec((0, 0, 3), ps.AXIS_LPS, 2, 2, "crestal")
    with pytest.raises(SinusLiftError, match="RidgeProbe"):
        simulate_sinus_lift(bone, sinus, vol, spec, error_budget_mm=0.2)
    # An implant platform sits at or under the crest. run_sinus_step substitutes
    # exactly that point, so a RidgeLiftPlanSpec cannot pass through the UI path.
    inside = replace(spec, site_lps=(0, 0, 6), ridge=PROBE)
    with pytest.raises(SinusLiftError, match="coronal"):
        simulate_sinus_lift(bone, sinus, vol, inside, error_budget_mm=0.2)


def test_lift_on_truncated_sinus_is_refused_outright(sinus_case):
    """Behaviour change (M2): 9bb1c9e returned volume, display RBH and UNKNOWN here."""
    bone, sinus, vol = _sinus_masks(sinus_case)
    sinus.data[-1, 0, 0] = True
    spec = SinusLiftPlanSpec((0, 0, 3), ps.AXIS_LPS, 2, 2, "crestal")
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(bone, sinus, vol, spec, error_budget_mm=0.2)


@pytest.mark.xfail(strict=True, reason="M2: English exception text reaches the Vietnamese UI")
def test_truncated_sinus_refusal_is_worded_for_the_clinician(sinus_case):
    bone, sinus, vol = _sinus_masks(sinus_case)
    sinus.data[-1, 0, 0] = True
    spec = SinusLiftPlanSpec((0, 0, 3), ps.AXIS_LPS, 2, 2, "crestal")
    with pytest.raises(SinusLiftError, match="biên"):
        simulate_sinus_lift(bone, sinus, vol, spec, error_budget_mm=0.2)


@pytest.mark.xfail(strict=True, reason="M1: RidgeProbe has no caller in the pipeline or Slicer UI")
def test_ridge_audit_is_reachable_from_the_application():
    own = {"graft_region.py", "sinus_lift.py"}
    files = [*(REPO / "ivn").rglob("*.py"), *(REPO / "slicer" / "ImplantVN" / "ImplantVNLib").rglob("*.py")]
    assert any("RidgeProbe" in f.read_text(encoding="utf-8") for f in files if f.name not in own)


# --- FSP catalog and ranking ------------------------------------------------

META = dict(component="implant", units="mm", offset_reference="fixture origin",
            source_license="synthetic audit fixture")


def _library(path: Path, sizes, system="S", **top):
    rows = {f"{d:g}/{length:g}": dict(D_top=d, D_base=2, L=length, Offset=9,
                                       Ring_OD=8, Ring_ID=5, Ring_H=6) for d, length in sizes}
    path.write_text(json.dumps(dict(Brand="SYNTHETIC", System=system, Sizes=rows, **top)),
                    encoding="utf-8")
    return path


@pytest.mark.parametrize("top", [dict(units="cm"), dict(units=None), dict(component="fixation_pin"),
                                 dict(offset_reference="other")])
def test_fsp_conflicting_file_metadata_is_refused(tmp_path, top):
    with pytest.raises(CatalogError):
        load_fsp_catalog(_library(tmp_path / "a.json", [(4, 10)], **top), **META)


def test_fsp_projection_needs_kind_and_platform_and_pins_never_rank(tmp_path):
    path = _library(tmp_path / "a.json", [(4, 10)])
    implant, = load_fsp_catalog(path, **META)
    for kind, platform in (("", "p"), ("k", " "), (None, "p")):
        with pytest.raises(CatalogError):
            implant.to_catalog_item(kind=kind, platform=platform)
    pin, = load_fsp_catalog(path, **dict(META, component="fixation_pin"))
    with pytest.raises(CatalogError, match="pin"):
        select_catalog_refs([pin], 4, 10)


def test_overflowing_float_literal_is_refused(tmp_path):
    path = _library(tmp_path / "a.json", [(4, 10)])
    path.write_text(path.read_text(encoding="utf-8").replace('"Offset": 9', '"Offset": 1e400'),
                    encoding="utf-8")
    with pytest.raises(CatalogError):
        load_fsp_catalog(path, **META)


@pytest.mark.xfail(strict=True, raises=OverflowError, reason="M3: huge JSON integer escapes CatalogError")
def test_huge_integer_is_a_catalog_error(tmp_path):
    path = _library(tmp_path / "a.json", [(4, 10)])
    path.write_text(path.read_text(encoding="utf-8").replace('"Offset": 9', '"Offset": ' + "9" * 400),
                    encoding="utf-8")
    with pytest.raises(CatalogError):
        load_fsp_catalog(path, **META)


def _item(ref, d, length):
    return CatalogItem("m", "s", ref, d, length, "k", "p")


def test_ties_are_input_order_dependent_only_for_identical_sizes_in_bsr():
    options = dict(rel_tol_d=0.25, rel_tol_l=0.25, allow_wider=True, allow_longer=True)
    a, b = _item("a", 4, 10), _item("b", 4, 10)
    forward = compare_catalog_rankings([a, b], 4, 10, **options)
    backward = compare_catalog_rankings([b, a], 4, 10, **options)
    assert (forward.bsr[0].ref, backward.bsr[0].ref) == ("a", "b")
    assert forward.max_score[0].ref == backward.max_score[0].ref == "a"
    assert not backward.same_first  # a pure tie, not a disagreement about size
    # Distinct sizes at equal distance are ordered by (D, L), whatever the input order.
    small, large = _item("z-small", 3.5, 10), _item("a-large", 4.5, 10)
    for pool in ([small, large], [large, small]):
        assert select_catalog_refs(pool, 4, 10)[0].ref == "z-small"


def test_tolerance_edge_has_no_epsilon_and_refusal_drops_the_bsr_result():
    options = dict(rel_tol_l=0.1, allow_wider=True, allow_longer=True)
    exact = compare_catalog_rankings([_item("a", 4.5, 10)], 4, 10, rel_tol_d=0.125, **options)
    assert exact.max_score[0].score == 1.0 and exact.bsr[0].within_tolerance
    # |4.4 - 4| / 4 rounds to 0.10000000000000009 (K24 behaviour, older than A11-33).
    with pytest.raises(CatalogSelectError):
        compare_catalog_rankings([_item("a", 4.4, 10)], 4, 10, rel_tol_d=0.1, **options)
    assert select_catalog_refs([_item("a", 4.4, 10)], 4, 10)[0].ref == "a"


# --- Local Slicer-FSP libraries (read only, never copied) -------------------

FSP_LIBRARIES = Path(os.environ.get("IVN_OPENSOURCE_DIR", str(REPO.parents[1] / "opensource"))).joinpath(
    "Slicer-FSP", "Modules", "GenericImplCreator", "Resources", "Libraries")


@pytest.mark.skipif(not FSP_LIBRARIES.is_dir(), reason="Slicer-FSP clone not present")
@pytest.mark.parametrize("name,component", [
    ("Mis-7.json", "implant"), ("Sleeved.json", "fixation_pin"), ("Sleeveless.json", "fixation_pin"),
])
def test_loader_accepts_the_upstream_schema(name, component):
    path = FSP_LIBRARIES / name
    items = load_fsp_catalog(path, **dict(META, component=component))
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert [i.size for i in items] == list(raw["Sizes"])
    assert len({i.ref for i in items}) == len(items)

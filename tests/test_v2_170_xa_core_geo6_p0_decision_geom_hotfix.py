"""Regression tests for V2-170 (XA-CORE-GEO6 Core P0/P1/P2 decision & geometry hotfix).

Covers:
- P0-1: DecisionConfig.__post_init__ & decide() generator exhaustion and post-init list mutation.
- P0-2: K11h case-insensitive uncertified/display metric rejection in Objective & Constraint.
- P0-3: Exact vol.spacing vs ||vol.affine[:3, j]||_2 consistency across canonical geometry helpers.
- P1-1: width_profile exact t=0.0 central sample for non-integer max_half_mm/step_mm & width_deficit guards.
- P1-4: bool dtype / bool scalar rejection in validate_voxel_affine & assert_affine_matches.
- P1-10: OverflowError fail-closed handling on huge integers (10**400) in decision & geometry.
- P2-2: dicom_write F06 default rescale_type='US', synthetic=False PatientName, symlink & atomic write.
- P2-3: CroppedMask/CroppedOccupancy integer metadata guards & rasterize_occupancy bbox_lps bool rejection.

100% SYNTHETIC data — zero patient data.
"""
from __future__ import annotations

import importlib.util
import math
import os
import pickle
import sys
from pathlib import Path
from types import ModuleType
import uuid

import numpy as np
import pytest

_HAS_REAL_PYDICOM = importlib.util.find_spec("pydicom") is not None

if not _HAS_REAL_PYDICOM and "pydicom" not in sys.modules:
    # Minimal in-process stub used ONLY in isolated CLI sandboxes lacking pydicom;
    # never activated in .venv or PythonSlicer where genuine pydicom is installed.
    _shim = ModuleType("pydicom")
    _shim.__version__ = "2.4.4"

    class _InvalidDicomError(Exception):
        pass

    class _MultiValue(list):
        pass

    class _Sequence(list):
        pass

    class _Elem:
        def __init__(self, value, vr: str = "UN") -> None:
            self.value = value
            self.VR = vr
            self.is_undefined_length = False

    class _Dataset:
        def __init__(self) -> None:
            object.__setattr__(self, "_store", {})
            object.__setattr__(self, "_elems", {})

        def __setattr__(self, name: str, value: object) -> None:
            if name in ("_store", "_elems", "file_meta"):
                object.__setattr__(self, name, value)
                return
            self._store[name] = value
            self._elems[name] = _Elem(value)

        def __getattr__(self, name: str) -> object:
            store = object.__getattribute__(self, "_store")
            if name in store:
                return store[name]
            raise AttributeError(name)

        def __contains__(self, key: object) -> bool:
            return key in self._store

        def __getitem__(self, key: str) -> _Elem:
            self._elems[key].value = self._store[key]
            return self._elems[key]

        def get(self, key: str, default: object = None) -> object:
            return self._store.get(key, default)

    class _FileMetaDataset(_Dataset):
        pass

    class _UID(str):
        @property
        def name(self) -> str:
            return str(self)

        @property
        def is_compressed(self) -> bool:
            return False

    def _dcmwrite(filename: object, dataset: _Dataset, enforce_file_format: bool = True) -> None:
        if not isinstance(dataset, _Dataset):
            raise TypeError("dataset must be Dataset")
        Path(os.fspath(filename)).write_bytes(b"\x00" * 128 + b"DICMSHIM" + pickle.dumps(dataset))

    def _dcmread(fp: object, stop_before_pixels: bool = False, force: bool = False, specific_tags: object = None) -> _Dataset:
        raw = Path(os.fspath(fp)).read_bytes()
        if not raw[128:].startswith(b"DICMSHIM"):
            raise _InvalidDicomError("invalid")
        return pickle.loads(raw[136:])

    _shim.Dataset = _Dataset  # type: ignore[attr-defined]
    _shim.Sequence = _Sequence  # type: ignore[attr-defined]
    _shim.dcmwrite = _dcmwrite  # type: ignore[attr-defined]
    _shim.dcmread = _dcmread  # type: ignore[attr-defined]
    sys.modules["pydicom"] = _shim

    for _sub, _attrs in (
        ("dataset", {"Dataset": _Dataset, "FileMetaDataset": _FileMetaDataset}),
        ("errors", {"InvalidDicomError": _InvalidDicomError}),
        ("multival", {"MultiValue": _MultiValue}),
        ("sequence", {"Sequence": _Sequence}),
        (
            "uid",
            {
                "UID": _UID,
                "CTImageStorage": _UID("1.2.840.10008.5.1.4.1.1.2"),
                "SecondaryCaptureImageStorage": _UID("1.2.840.10008.5.1.4.1.1.7"),
                "ExplicitVRLittleEndian": _UID("1.2.840.10008.1.2.1"),
                "ImplicitVRLittleEndian": _UID("1.2.840.10008.1.2"),
                "generate_uid": lambda: _UID(f"2.25.{uuid.uuid4().int % (10 ** 38)}"),
            },
        ),
    ):
        _m = ModuleType(f"pydicom.{_sub}")
        for _k, _v in _attrs.items():
            setattr(_m, _k, _v)
        setattr(_shim, _sub, _m)
        sys.modules[f"pydicom.{_sub}"] = _m

import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from ivn.decision import (
    Candidate,
    Constraint,
    DecisionConfig,
    DecisionError,
    ImplantPlan,
    Objective,
    decide,
)
from ivn.decision.constraints import filter_feasible
from ivn.decision.pareto import dominates, non_dominated_sort
from ivn.geom.batch import BatchClearanceEvaluator, surface_containment_ratio
from ivn.geom.dicom_io import Volume
from ivn.geom.dicom_write import write_dicom, write_multiframe_ct
from ivn.geom.geometry import (
    CanalContinuity,
    CroppedMask,
    CroppedOccupancy,
    Implant,
    _trace_axial_bone_height,
    axial_height_to_structure,
    bone_wall_profile,
    clearance_to_adjacent_roots,
    clearance_to_structure,
    conservative_clearance_bound_mm,
    implant_surface_points,
    mask_discretization_bound_mm,
    planned_augmentation,
    rasterize_occupancy,
    width_deficit,
    width_profile,
)
from ivn.geom.grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine

REVIEWER = "SYNTHETIC-REVIEWER-1"


def _make_plan(
    diameter_mm: float = 4.0,
    length_mm: float = 10.0,
    graft_type: str = "none",
    graft_volume_mm3: float | None = None,
) -> ImplantPlan:
    return ImplantPlan(
        implant_kind="standard",
        diameter_mm=diameter_mm,
        length_mm=length_mm,
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        graft_type=graft_type,
        graft_volume_mm3=graft_volume_mm3,
    )


def _make_volume(
    shape_kji: tuple[int, int, int],
    spacing_xyz: tuple[float, float, float],
    *,
    origin_lps: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: np.ndarray | None = None,
    override_spacing: object = None,
) -> Volume:
    sx, sy, sz = spacing_xyz
    rot = np.eye(3, dtype=np.float64) if rotation is None else np.asarray(rotation, dtype=np.float64)
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = rot @ np.diag([sx, sy, sz])
    aff[:3, 3] = np.asarray(origin_lps, dtype=np.float64)
    sp = spacing_xyz if override_spacing is None else override_spacing
    return Volume(
        data=np.zeros(shape_kji, dtype=np.float32),
        affine=aff,
        spacing=sp,  # type: ignore[arg-type]
        series_uid="SYNTH-V2-170",
        provenance={"frame": "CBCT_LPS"},
    )


def _make_symlink_or_skip(link_path: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link_path.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if os.name == "nt":
            pytest.skip(f"Symlink creation requires elevated privilege on Windows: {exc}")
        raise


# ---------------------------------------------------------------------------
# 1. P0-1: DecisionConfig & decide() generator exhaustion + list immutability
# ---------------------------------------------------------------------------


def test_p0_1_decision_config_materializes_generators_and_blocks_list_mutation() -> None:
    canal_min = Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synth-p0-1")
    in_cat = Constraint("C-CAT", "in_catalog", "==", True, source="synth-p0-1")
    obj_cost = Objective("cost_mvnd", "min")
    obj_inv = Objective("invasiveness", "min")

    # 1. Generator inputs must NOT be exhausted during __post_init__ validation.
    cfg_gen = DecisionConfig(
        version="V-GEN",
        approved_by=REVIEWER,
        constraints=(c for c in (canal_min, in_cat)),  # type: ignore[arg-type]
        objectives=(o for o in (obj_cost, obj_inv)),  # type: ignore[arg-type]
    )
    assert isinstance(cfg_gen.constraints, tuple)
    assert isinstance(cfg_gen.objectives, tuple)
    assert cfg_gen.constraints == (canal_min, in_cat)
    assert cfg_gen.objectives == (obj_cost, obj_inv)

    unsafe = Candidate("UNSAFE", _make_plan(), {"clearance_ian_mm": 0.4, "in_catalog": True, "cost_mvnd": 5.0, "invasiveness": 0})
    safe = Candidate("SAFE", _make_plan(), {"clearance_ian_mm": 3.0, "in_catalog": True, "cost_mvnd": 20.0, "invasiveness": 1})
    res1 = decide([unsafe, safe], cfg_gen)
    res2 = decide([unsafe, safe], cfg_gen)
    assert res1.pareto == ["SAFE"] and "UNSAFE" in res1.rejected
    assert res2.pareto == ["SAFE"] and "UNSAFE" in res2.rejected

    # 2. Mutable list passed to DecisionConfig cannot strip safety gates post-construction.
    mutable_cons = [canal_min, in_cat]
    mutable_objs = [obj_cost, obj_inv]
    cfg_list = DecisionConfig(
        version="V-LIST",
        approved_by=REVIEWER,
        constraints=mutable_cons,  # type: ignore[arg-type]
        objectives=mutable_objs,  # type: ignore[arg-type]
    )
    mutable_cons.clear()
    mutable_objs.clear()
    assert isinstance(cfg_list.constraints, tuple)
    assert len(cfg_list.constraints) == 2
    assert len(cfg_list.objectives) == 2
    with pytest.raises(AttributeError):
        cfg_list.constraints.clear()  # type: ignore[attr-defined]

    res_after_clear = decide([unsafe, safe], cfg_list)
    assert "UNSAFE" in res_after_clear.rejected
    assert res_after_clear.pareto == ["SAFE"]


def test_p0_1_decide_and_filter_feasible_never_exhaust_generators() -> None:
    canal_min = Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synth-p0-1")
    cfg = DecisionConfig(
        version="V-CAND-GEN",
        approved_by=REVIEWER,
        constraints=(canal_min,),
        objectives=(Objective("cost_mvnd", "min"), Objective("axis_deg", "min")),
    )
    c_unsafe = Candidate("U", _make_plan(), {"clearance_ian_mm": 0.5, "cost_mvnd": 1.0, "axis_deg": 0.0})
    c_dom = Candidate("B", _make_plan(), {"clearance_ian_mm": 3.0, "cost_mvnd": 25.0, "axis_deg": 8.0})
    c_best = Candidate("A", _make_plan(), {"clearance_ian_mm": 3.0, "cost_mvnd": 18.0, "axis_deg": 4.0})

    res = decide((c for c in (c_unsafe, c_dom, c_best)), cfg)
    assert "U" in res.rejected
    assert res.pareto == ["A"]
    assert res.fronts == [["A"], ["B"]]
    assert res.dominated_by["B"] == ["A"]

    # K10 optional safety metric inside a generator must STILL enforce require_constraints_for.
    c_opt_safety = Candidate(
        "OPT",
        _make_plan(),
        {
            "clearance_ian_mm": 3.0,
            "clearance_drill_canal_effective_mm": 0.1,
            "cost_mvnd": 10.0,
            "axis_deg": 1.0,
        },
    )
    with pytest.raises(DecisionError):
        decide((c for c in (c_opt_safety,)), cfg)

    # Direct filter_feasible with generator constraints must enforce constraints on ALL candidates.
    c_u2 = Candidate("U2", _make_plan(), {"clearance_ian_mm": 0.2, "cost_mvnd": 2.0, "axis_deg": 1.0})
    ok, rej = filter_feasible((c for c in (c_unsafe, c_u2, c_best)), (k for k in (canal_min,)))
    assert [c.id for c in ok] == ["A"]
    assert set(rej) == {"U", "U2"}

    # Non-iterable / string / mapping inputs rejected cleanly.
    for bad_seq in ("not-seq", b"bytes", {"a": 1}, 123):
        with pytest.raises(DecisionError):
            DecisionConfig("v", REVIEWER, bad_seq, (Objective("cost_mvnd", "min"),))  # type: ignore[arg-type]
        with pytest.raises(DecisionError):
            decide(bad_seq, cfg)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. P0-2: K11h uncertified/display metric rejection in Objective & Constraint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_metric",
    [
        "residual_bone_height_display_uncertified_mm",
        "RESIDUAL_BONE_HEIGHT_DISPLAY_UNCERTIFIED_MM",
        "Residual_Bone_Height_Display_Uncertified_mm",
        "residual_bone_height_display_mm",
        "RESIDUAL_BONE_HEIGHT_DISPLAY_MM",
        "rbh_display_uncertified_mm",
        "rbh_display_mm",
        "uncertified_rbh_mm",
        "UNCERTIFIED_CLEARANCE_MM",
        "clearance_Uncertified_mm",
        "UNCERT\u0130F\u0130ED_metric",
    ],
)
def test_p0_2_objective_and_constraint_reject_uncertified_metrics_case_insensitively(
    bad_metric: str,
) -> None:
    for sense in ("min", "max"):
        with pytest.raises(DecisionError):
            Objective(bad_metric, sense)
        with pytest.raises(DecisionError):
            DecisionConfig.from_dict(
                {
                    "version": "V-P0-2",
                    "approved_by": REVIEWER,
                    "constraints": [],
                    "objectives": [{"metric": bad_metric, "sense": sense}],
                }
            )
    for op, val in ((">=", 4.0), ("<=", 10.0), ("==", 5.0), ("!=", 0.0)):
        with pytest.raises(DecisionError):
            Constraint("C-K11H", bad_metric, op, val, source="synth-p0-2")

    # Certified RBH metrics remain valid.
    ok_obj = Objective("residual_bone_height_mm", "max")
    ok_cons = Constraint("C-RBH", "residual_bone_height_effective_mm", ">=", 4.0, source="synth-p0-2")
    assert ok_obj.metric == "residual_bone_height_mm"
    assert ok_cons.metric == "residual_bone_height_effective_mm"


# ---------------------------------------------------------------------------
# 3. P0-3: Exact vol.spacing vs vol.affine column-norm consistency
# ---------------------------------------------------------------------------


def test_p0_3_rejects_spacing_affine_mismatch_preventing_false_nerve_clearance_and_37x_volume() -> None:
    # Analytic setup: 0.3 mm isotropic voxel grid (40x40x60), origin (-6, -6, -18).
    shape = (60, 40, 40)
    origin = (-6.0, -6.0, -18.0)
    vol_true = _make_volume(shape, (0.3, 0.3, 0.3), origin_lps=origin)

    # Implant Ø3.6, L=6.0 from z=-3.0 to apex z=-9.0; nerve canal directly at z <= -9.15 (0.5 voxel gap -> 0.0 mm conservative).
    kk, jj, ii = np.indices(shape)
    xw = origin[0] + ii * 0.3
    yw = origin[1] + jj * 0.3
    zw = origin[2] + kk * 0.3
    bone_arr = (np.abs(xw) <= 3.6) & (np.abs(yw) <= 4.5) & (zw >= -15.0) & (zw <= -2.1)
    canal_arr = (np.abs(xw) <= 1.2) & (np.abs(yw) <= 4.5) & (zw >= -11.4) & (zw <= -9.0)

    bone_lm = LabelMap.from_volume(bone_arr, vol_true)
    canal_lm = LabelMap.from_volume(canal_arr, vol_true)
    imp = Implant(entry_lps=(0.0, 0.0, -3.0), apex_lps=(0.0, 0.0, -9.0), diameter_mm=3.6)

    clr_true = clearance_to_structure(
        imp, canal_lm, vol_true, error_budget_mm=0.0, structure_name="mandibular_canal"
    )
    assert clr_true["value_mm"] == 0.0

    # Analytic augmentation block: 10x10x10 voxels at 0.3 mm = 1000 * 0.027 = 27.0 mm^3 (NOT 1000.0 mm^3 = 37.037x!).
    curr_arr = np.zeros(shape, dtype=bool)
    curr_arr[10:20, 10:20, 10:20] = True
    tgt_arr = curr_arr.copy()
    tgt_arr[20:30, 15:25, 15:25] = True  # +1000 voxels
    curr_lm = LabelMap.from_volume(curr_arr, vol_true)
    tgt_lm = LabelMap.from_volume(tgt_arr, vol_true)
    _, aug_true = planned_augmentation(tgt_lm, curr_lm, vol_true)
    assert aug_true["voxel_count"] == 1000
    assert aug_true["voxel_volume_mm3"] == pytest.approx(0.027, rel=1e-12)
    assert aug_true["planned_volume_mm3"] == pytest.approx(27.0, abs=1e-9)

    # Mismatched volumes: (a) 0.3 mm affine + (1,1,1) spacing; (b) KJI-swapped (1.0, 0.2, 0.2) vs diag(0.2, 0.2, 1.0).
    vol_inflated = _make_volume(
        shape, (0.3, 0.3, 0.3), origin_lps=origin, override_spacing=(1.0, 1.0, 1.0)
    )
    vol_kji_swapped = _make_volume(
        shape, (0.2, 0.2, 1.0), origin_lps=origin, override_spacing=(1.0, 0.2, 0.2)
    )
    canal_kji = LabelMap(canal_arr, vol_kji_swapped.affine)
    bone_kji = LabelMap(bone_arr, vol_kji_swapped.affine)
    curr_kji = LabelMap(curr_arr, vol_kji_swapped.affine)
    tgt_kji = LabelMap(tgt_arr, vol_kji_swapped.affine)

    occ_true = CroppedOccupancy(
        data=np.ones((5, 5, 5), dtype=np.float32),
        offset_kji=(20, 15, 15),
        full_shape=shape,
        affine=vol_true.affine,
    )
    occ_kji = CroppedOccupancy(
        data=np.ones((5, 5, 5), dtype=np.float32),
        offset_kji=(20, 15, 15),
        full_shape=shape,
        affine=vol_kji_swapped.affine,
    )

    for bad_vol, b_lm, c_lm, cur_m, tg_m, occ_m in (
        (vol_inflated, bone_lm, canal_lm, curr_lm, tgt_lm, occ_true),
        (vol_kji_swapped, bone_kji, canal_kji, curr_kji, tgt_kji, occ_kji),
    ):
        with pytest.raises(GeometryError):
            clearance_to_structure(imp, c_lm, bad_vol, error_budget_mm=0.0, structure_name="canal")
        with pytest.raises(GeometryError):
            clearance_to_adjacent_roots(imp, c_lm, bad_vol, error_budget_mm=0.0)
        with pytest.raises(GeometryError):
            BatchClearanceEvaluator(c_lm, bad_vol, ((0, 0, 0), (20, 20, 20)), structure_name="canal")
        with pytest.raises(GeometryError):
            surface_containment_ratio(b_lm, bad_vol, imp)
        with pytest.raises(GeometryError):
            width_profile(b_lm, bad_vol, imp, (1.0, 0.0, 0.0), [1.0, 3.0])
        with pytest.raises(GeometryError):
            bone_wall_profile(b_lm, bad_vol, imp, (1.0, 0.0, 0.0), [1.0, 3.0])
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                b_lm, c_lm, bad_vol, imp, error_budget_mm=0.0, structure_name="canal"
            )
        with pytest.raises(GeometryError):
            _trace_axial_bone_height(
                b_lm.data,
                c_lm.data,
                bad_vol,
                np.array([0.0, 0.0, -3.0]),
                np.array([0.0, 0.0, -1.0]),
                error_budget_mm=0.0,
                structure_name="canal",
                walk_back_to_crest=False,
                stop_at_struct_entry=True,
            )
        with pytest.raises(GeometryError):
            rasterize_occupancy(lambda x, y, z: x <= 0.0, bad_vol, ((-1.0, -1.0, -8.0), (1.0, 1.0, -6.0)))
        with pytest.raises(GeometryError):
            planned_augmentation(tg_m, cur_m, bad_vol)
        with pytest.raises(GeometryError):
            planned_augmentation(occ_m, cur_m, bad_vol)


def test_p0_3_oblique_se3_generalization_and_invalid_spacing_vectors() -> None:
    # Rotated right-handed SE(3) volume (36.87 deg around Z, then 20 deg around X) with anisotropic spacing.
    ang_z = math.atan2(0.6, 0.8)
    rz = np.array(
        [[math.cos(ang_z), -math.sin(ang_z), 0.0], [math.sin(ang_z), math.cos(ang_z), 0.0], [0.0, 0.0, 1.0]]
    )
    ang_x = math.radians(20.0)
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(ang_x), -math.sin(ang_x)], [0.0, math.sin(ang_x), math.cos(ang_x)]]
    )
    rot = rx @ rz
    sp = (0.25, 0.35, 0.50)
    vol_rot = _make_volume((40, 40, 40), sp, origin_lps=(12.0, -8.0, 5.0), rotation=rot)

    curr = np.zeros((40, 40, 40), dtype=bool)
    curr[5:10, 5:10, 5:10] = True
    tgt = curr.copy()
    tgt[10:14, 10:15, 10:16] = True  # 4 * 5 * 6 = 120 voxels
    _, info = planned_augmentation(LabelMap.from_volume(tgt, vol_rot), LabelMap.from_volume(curr, vol_rot), vol_rot)
    assert info["planned_volume_mm3"] == pytest.approx(120 * 0.25 * 0.35 * 0.50, abs=1e-9)

    vol_rot_swapped = _make_volume(
        (40, 40, 40), sp, origin_lps=(12.0, -8.0, 5.0), rotation=rot, override_spacing=(0.50, 0.35, 0.25)
    )
    with pytest.raises(GeometryError):
        planned_augmentation(
            LabelMap(tgt, vol_rot_swapped.affine), LabelMap(curr, vol_rot_swapped.affine), vol_rot_swapped
        )

    for bad_sp in (
        (0.0, 0.3, 0.3),
        (-0.3, 0.3, 0.3),
        (float("nan"), 0.3, 0.3),
        (float("inf"), 0.3, 0.3),
        (True, 0.3, 0.3),
        (0.3, 0.3),
        (10**400, 0.3, 0.3),
    ):
        with pytest.raises(GeometryError):
            mask_discretization_bound_mm(bad_sp)  # type: ignore[arg-type]
        with pytest.raises(GeometryError):
            conservative_clearance_bound_mm(
                Implant((0.0, 0.0, 0.0), (0.0, 0.0, -8.0), 4.0), bad_sp  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 4. P1-1: width_profile exact t=0.0 sample & width_deficit strict validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "max_half_mm,step_mm",
    [
        (1.0, 0.3),   # 3.333... (previously ts[mid] = +0.2 mm!)
        (1.1, 0.4),   # 2.75     (previously ts[mid] = +0.1 mm!)
        (7.0, 0.3),   # 23.333...
        (5.2, 0.35),  # 14.857...
    ],
)
def test_p1_1_width_profile_non_integer_ratio_always_evaluates_exact_axis_zero(
    max_half_mm: float,
    step_mm: float,
) -> None:
    # Fine 0.05 mm grid: bone slab sits strictly on +X side [0.075, 2.50] mm, so axis x = 0.0 is OUTSIDE bone.
    shape = (30, 30, 160)
    origin = (-4.0, -0.75, -1.5)
    vol = _make_volume(shape, (0.05, 0.05, 0.1), origin_lps=origin)
    _, _, ii = np.indices(shape)
    xw = origin[0] + ii * 0.05
    bone_off_axis = (xw >= 0.075) & (xw <= 0.65)
    bone_lm = LabelMap.from_volume(bone_off_axis, vol)
    imp = Implant(entry_lps=(0.0, 0.0, -0.2), apex_lps=(0.0, 0.0, -1.2), diameter_mm=3.5)

    prof_out = width_profile(
        bone_lm,
        vol,
        imp,
        bl_dir_lps=(1.0, 0.0, 0.0),
        depths_mm=[0.2, 0.6],
        step_mm=step_mm,
        max_half_mm=max_half_mm,
    )
    for row in prof_out:
        assert row["axis_in_bone"] is False
        assert row["width_mm"] is None

    # Centered bone slab [-0.55, +0.55] mm inside [-max_half_mm, +max_half_mm]: matches bone_wall_profile sum.
    bone_centered = LabelMap.from_volume(np.abs(xw) <= 0.55, vol)
    wp = width_profile(
        bone_centered,
        vol,
        imp,
        bl_dir_lps=(1.0, 0.0, 0.0),
        depths_mm=[0.5],
        step_mm=step_mm,
        max_half_mm=max_half_mm,
    )
    bwp = bone_wall_profile(
        bone_centered,
        vol,
        imp,
        bl_dir_lps=(1.0, 0.0, 0.0),
        depths_mm=[0.5],
        step_mm=step_mm,
        max_half_mm=max_half_mm,
    )
    assert wp[0]["axis_in_bone"] is True
    assert wp[0]["width_mm"] == pytest.approx(
        bwp[0]["buccal_bone_mm"] + bwp[0]["lingual_bone_mm"], abs=1e-9
    )


def test_p1_1_width_deficit_rejects_bool_negative_and_nonfinite() -> None:
    valid_prof = [
        {"depth_mm": 0.0, "width_mm": 5.5, "axis_in_bone": True},
        {"depth_mm": 2.0, "width_mm": None, "axis_in_bone": False},
    ]
    ok = width_deficit(valid_prof, implant_diameter_mm=4.0, min_wall_mm=1.5)
    assert ok[0]["required_mm"] == pytest.approx(7.0)
    assert ok[0]["deficit_mm"] == pytest.approx(1.5)
    assert ok[1]["deficit_mm"] is None

    # min_wall_mm = 0.0 remains allowed; negative / bool / NaN / Inf / 10**400 rejected.
    ok_zero_wall = width_deficit(valid_prof, implant_diameter_mm=4.0, min_wall_mm=0.0)
    assert ok_zero_wall[0]["deficit_mm"] == 0.0

    for bad_d in (True, False, np.bool_(True), 0.0, -4.0, float("nan"), float("inf"), float("-inf"), 10**400):
        with pytest.raises(GeometryError):
            width_deficit(valid_prof, implant_diameter_mm=bad_d, min_wall_mm=1.0)  # type: ignore[arg-type]

    for bad_w in (True, False, np.bool_(False), -0.1, float("nan"), float("inf"), float("-inf"), 10**400):
        with pytest.raises(GeometryError):
            width_deficit(valid_prof, implant_diameter_mm=4.0, min_wall_mm=bad_w)  # type: ignore[arg-type]

    for bad_row in (
        [{"depth_mm": 0.0, "width_mm": True, "axis_in_bone": True}],
        [{"depth_mm": 0.0, "width_mm": -1.0, "axis_in_bone": True}],
        [{"depth_mm": 0.0, "width_mm": float("nan"), "axis_in_bone": True}],
        [{"depth_mm": 0.0, "width_mm": float("inf"), "axis_in_bone": True}],
        [{"depth_mm": True, "width_mm": 5.0, "axis_in_bone": True}],
        [{"depth_mm": 0.0, "width_mm": 5.0, "axis_in_bone": 1}],
    ):
        with pytest.raises(GeometryError):
            width_deficit(bad_row, implant_diameter_mm=4.0, min_wall_mm=1.0)


# ---------------------------------------------------------------------------
# 5. P1-4: validate_voxel_affine & assert_affine_matches bool rejection
# ---------------------------------------------------------------------------


def test_p1_4_grid_rejects_bool_affine_and_bool_atol() -> None:
    with pytest.raises(GeometryError):
        validate_voxel_affine(np.eye(4, dtype=bool))
    with pytest.raises(GeometryError):
        LabelMap(np.ones((3, 3, 3), dtype=bool), np.eye(4, dtype=bool))

    # Nested Python list of bools, mixed bool + float, and object array with bool.
    bool_list = [[i == j for j in range(4)] for i in range(4)]
    mixed_list = [
        [True, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    obj_arr = np.eye(4, dtype=object)
    obj_arr[0, 3] = False
    for bad_aff in (bool_list, mixed_list, obj_arr, True, False):
        with pytest.raises(GeometryError):
            validate_voxel_affine(bad_aff)

    aff1 = np.eye(4, dtype=np.float64)
    aff2 = np.eye(4, dtype=np.float64)
    aff2[0, 3] = 0.5  # 0.5 mm shift would silently pass if atol=True were treated as 1.0!
    for bad_atol in (True, False, np.bool_(True), np.bool_(False), -1e-6, float("nan"), float("inf"), 10**400):
        with pytest.raises(GeometryError):
            assert_affine_matches(aff1, aff1, "grid", atol=bad_atol)  # type: ignore[arg-type]
        with pytest.raises(GeometryError):
            assert_affine_matches(aff1, aff2, "grid", atol=bad_atol)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. P1-10: OverflowError fail-closed on huge integers (10**400)
# ---------------------------------------------------------------------------


def test_p1_10_huge_int_overflow_fails_closed_in_decision_and_geometry() -> None:
    huge = 10**400
    neg_huge = -(10**400)

    cfg = DecisionConfig(
        version="V-OVF",
        approved_by=REVIEWER,
        constraints=(
            Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synth-p1-10"),
            Constraint("C-TIER", "tier", "==", 1, source="synth-p1-10"),
        ),
        objectives=(
            Objective("cost_mvnd", "min"),
            Objective("bone_contact", "max"),
        ),
    )
    good = Candidate(
        "GOOD",
        _make_plan(),
        {"clearance_ian_mm": 3.0, "tier": 1, "cost_mvnd": 20.0, "bone_contact": 0.85},
    )
    bad_cons_pos = Candidate(
        "BAD-CONS-POS",
        _make_plan(),
        {"clearance_ian_mm": huge, "tier": 1, "cost_mvnd": 1.0, "bone_contact": 0.99},
    )
    bad_cons_neg = Candidate(
        "BAD-CONS-NEG",
        _make_plan(),
        {"clearance_ian_mm": neg_huge, "tier": 1, "cost_mvnd": 1.0, "bone_contact": 0.99},
    )
    bad_eq = Candidate(
        "BAD-EQ",
        _make_plan(),
        {"clearance_ian_mm": 3.0, "tier": huge, "cost_mvnd": 1.0, "bone_contact": 0.99},
    )
    bad_obj_min = Candidate(
        "BAD-OBJ-MIN",
        _make_plan(),
        {"clearance_ian_mm": 3.0, "tier": 1, "cost_mvnd": neg_huge, "bone_contact": 0.99},
    )
    bad_obj_max = Candidate(
        "BAD-OBJ-MAX",
        _make_plan(),
        {"clearance_ian_mm": 3.0, "tier": 1, "cost_mvnd": 10.0, "bone_contact": huge},
    )

    res = decide([bad_cons_pos, bad_cons_neg, bad_eq, bad_obj_min, bad_obj_max, good], cfg)
    assert res.pareto == ["GOOD"]
    assert res.presented == ["GOOD"]
    for cid in ("BAD-CONS-POS", "BAD-CONS-NEG", "BAD-EQ", "BAD-OBJ-MIN", "BAD-OBJ-MAX"):
        assert cid in res.rejected and res.rejected[cid]

    # Model & Pareto direct constructors raise DecisionError, never raw OverflowError.
    with pytest.raises(DecisionError):
        Constraint("C-HUGE", "m", ">=", huge, source="s")
    with pytest.raises(DecisionError):
        Constraint("C-HUGE-EQ", "m", "==", huge, source="s")
    with pytest.raises(DecisionError):
        _make_plan(diameter_mm=huge)  # type: ignore[arg-type]
    with pytest.raises(DecisionError):
        ImplantPlan("standard", 4.0, 10.0, (huge, 0.0, 0.0), (0.0, 0.0, -1.0), "none")  # type: ignore[arg-type]
    with pytest.raises(DecisionError):
        dominates((huge, 1.0), (1.0, 1.0))  # type: ignore[arg-type]
    with pytest.raises(DecisionError):
        non_dominated_sort({"a": (huge, 1.0)})  # type: ignore[arg-type]

    # Geometry helpers raise GeometryError, never raw OverflowError.
    vol = _make_volume((10, 10, 10), (0.5, 0.5, 0.5))
    lm = LabelMap.from_volume(np.ones((10, 10, 10), dtype=bool), vol)
    imp_ok = Implant((2.0, 2.0, 4.0), (2.0, 2.0, 1.0), 1.0)
    imp_huge = Implant((huge, 0.0, 0.0), (0.0, 0.0, -5.0), 4.0)  # type: ignore[arg-type]

    with pytest.raises(GeometryError):
        implant_surface_points(imp_huge)
    with pytest.raises(GeometryError):
        clearance_to_structure(imp_ok, lm, vol, error_budget_mm=huge, structure_name="canal")  # type: ignore[arg-type]
    with pytest.raises(GeometryError):
        clearance_to_structure(imp_huge, lm, vol, error_budget_mm=0.1, structure_name="canal")
    with pytest.raises(GeometryError):
        width_profile(lm, vol, imp_ok, (huge, 0.0, 0.0), [1.0])
    with pytest.raises(GeometryError):
        width_profile(lm, vol, imp_ok, (1.0, 0.0, 0.0), [huge])
    with pytest.raises(GeometryError):
        bone_wall_profile(lm, vol, imp_ok, (1.0, 0.0, 0.0), [huge])
    with pytest.raises(GeometryError):
        rasterize_occupancy(lambda x, y, z: True, vol, ((0.0, 0.0, 0.0), (huge, 1.0, 1.0)))
    with pytest.raises(GeometryError):
        CanalContinuity((1, 1), step_mm=huge, site_index=0.5, site_side=1, window_mm=5.0, max_gap_mm=1.0).require_continuous()  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 7. P2-2 & P2-3: dicom_write F06/PatientName/symlink/atomic & cropped/bbox guards
# ---------------------------------------------------------------------------


def test_p2_2_dicom_write_f06_default_rescale_patient_name_symlink_and_atomic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = np.arange(24, dtype=np.int16).reshape(3, 2, 4)
    positions = [[0.0, 0.0, float(k) * 0.4] for k in range(3)]

    # 1. Default rescale_type is 'US' (never silently 'HU' under F06); synthetic=True vs False tags.
    p_synth = tmp_path / "synth_mf.dcm"
    write_multiframe_ct(p_synth, frames, positions=positions)
    ds_synth = pydicom.dcmread(p_synth)
    pvt_synth = ds_synth.SharedFunctionalGroupsSequence[0].PixelValueTransformationSequence[0]
    assert pvt_synth.RescaleType == "US"
    assert ds_synth.PatientName == "SYNTHETIC^PHANTOM"
    assert ds_synth.PatientID == "IVN-SYNTH-001"

    p_nonsynth = tmp_path / "nonsynth_mf.dcm"
    write_multiframe_ct(p_nonsynth, frames, positions=positions, synthetic=False)
    ds_nonsynth = pydicom.dcmread(p_nonsynth)
    pvt_nonsynth = ds_nonsynth.SharedFunctionalGroupsSequence[0].PixelValueTransformationSequence[0]
    assert pvt_nonsynth.RescaleType == "US"
    assert str(ds_nonsynth.PatientName) == ""
    assert "SYNTHETIC^PHANTOM" not in str(ds_nonsynth.PatientName)
    assert ds_nonsynth.PatientID == "NOT-SYNTH"

    if _HAS_REAL_PYDICOM:
        from ivn.geom.dicom_io import inspect_dicom_geometry_and_calibration, load_series

        mf_dir = tmp_path / "mf_f06"
        mf_dir.mkdir()
        write_multiframe_ct(mf_dir / "cbct.dcm", frames, positions=positions, synthetic=False)
        loaded = load_series(mf_dir)
        assert loaded.provenance["intensity_unit"] != "HU"
        assert loaded.provenance["calibration_provenance"]["intensity_unit"] == "GV_uncalibrated"
        assert loaded.provenance["calibration_provenance"]["allows_misch_hu_classification"] is False
        assert loaded.provenance["synthetic_marker"] is False
        qc = inspect_dicom_geometry_and_calibration(pydicom.dcmread(mf_dir / "cbct.dcm"), max_spacing_rel_tol=0.05)
        assert qc.intensity_unit == "GV_uncalibrated"
        assert qc.allows_misch_hu_classification is False

    # 2. Symlink target file and symlink parent directory MUST be rejected without clobbering victim.
    victim = tmp_path / "victim.txt"
    victim.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    sym_file = tmp_path / "sym_out.dcm"
    _make_symlink_or_skip(sym_file, victim)

    minimal_ds = Dataset()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    minimal_ds.file_meta = meta

    with pytest.raises(ValueError):
        write_dicom(sym_file, minimal_ds)
    with pytest.raises(ValueError):
        write_multiframe_ct(sym_file, frames, positions=positions)
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    real_dir = tmp_path / "real_sub"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_sub"
    _make_symlink_or_skip(sym_dir, real_dir, target_is_directory=True)
    with pytest.raises(ValueError):
        write_dicom(sym_dir / "inside.dcm", minimal_ds)
    assert not (real_dir / "inside.dcm").exists()

    # 3. Atomic write: mid-write failure preserves pre-existing target bytes and cleans staging temp dir.
    atomic_dir = tmp_path / "atomic"
    atomic_dir.mkdir()
    existing = atomic_dir / "keep.dcm"
    existing.write_bytes(b"ORIGINAL_DICOM_BYTES")

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(pydicom, "dcmwrite", _boom)
    with pytest.raises(OSError, match="simulated disk write failure"):
        write_dicom(existing, minimal_ds)
    assert existing.read_bytes() == b"ORIGINAL_DICOM_BYTES"
    assert list(atomic_dir.iterdir()) == [existing]


def test_p2_3_cropped_mask_occupancy_and_rasterize_bbox_reject_bool_and_floats() -> None:
    aff = np.eye(4, dtype=np.float64)
    b_data = np.ones((2, 2, 2), dtype=bool)
    f_data = np.ones((2, 2, 2), dtype=np.float32) * np.float32(0.5)

    for bad_offset in (
        (True, 0, 0),
        (0, False, 0),
        (np.bool_(True), 0, 0),
        np.array([True, False, False]),
        (1.5, 0, 0),
        (0, 0.25, 0),
        (1.0, 0.0, 0.0),
        (float("nan"), 0, 0),
        "000",
    ):
        with pytest.raises(GeometryError):
            CroppedMask(data=b_data, offset_kji=bad_offset, full_shape=(6, 6, 6), affine=aff)  # type: ignore[arg-type]
        with pytest.raises(GeometryError):
            CroppedOccupancy(data=f_data, offset_kji=bad_offset, full_shape=(6, 6, 6), affine=aff)  # type: ignore[arg-type]

    for bad_shape in (
        (True, 6, 6),
        (6, False, 6),
        np.array([True, True, True]),
        (6.5, 6, 6),
        (6.0, 6.0, 6.0),
        (float("inf"), 6, 6),
        "666",
    ):
        with pytest.raises(GeometryError):
            CroppedMask(data=b_data, offset_kji=(0, 0, 0), full_shape=bad_shape, affine=aff)  # type: ignore[arg-type]
        with pytest.raises(GeometryError):
            CroppedOccupancy(data=f_data, offset_kji=(0, 0, 0), full_shape=bad_shape, affine=aff)  # type: ignore[arg-type]

    vol = _make_volume((8, 8, 8), (0.5, 0.5, 0.5))
    for bad_bbox in (
        ((True, 0.0, 0.0), (2.0, 2.0, 2.0)),
        ((0.0, 0.0, 0.0), (2.0, False, 2.0)),
        ((np.bool_(False), 0.0, 0.0), (1.0, 1.0, 1.0)),
        np.array([[False, False, False], [True, True, True]], dtype=bool),
        True,
    ):
        with pytest.raises(GeometryError):
            rasterize_occupancy(lambda x, y, z: True, vol, bad_bbox, supersample=2)


def test_worktree_hygiene_ast_39_and_zero_legacy_branding() -> None:
    import ast
    import ivn

    repo_root = Path(__file__).resolve().parents[1]
    assert Path(ivn.__file__).resolve().is_relative_to(repo_root)
    forbidden = "".join(["ce", "ph", "vn"])
    touched = (
        repo_root / "ivn" / "decision" / "model.py",
        repo_root / "ivn" / "decision" / "engine.py",
        repo_root / "ivn" / "decision" / "constraints.py",
        repo_root / "ivn" / "geom" / "geometry.py",
        repo_root / "ivn" / "geom" / "grid.py",
        repo_root / "ivn" / "geom" / "dicom_write.py",
        Path(__file__).resolve(),
    )
    for path in touched:
        src = path.read_text(encoding="utf-8")
        assert forbidden not in src.lower()
        ast.parse(src, filename=str(path), feature_version=(3, 9))


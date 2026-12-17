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

        @property
        def pixel_array(self) -> np.ndarray:
            rows = int(self._store["Rows"])
            cols = int(self._store["Columns"])
            signed = int(self._store.get("PixelRepresentation", 0)) == 1
            dt = np.dtype("<i2") if signed else np.dtype("<u2")
            buf = np.frombuffer(self._store["PixelData"], dtype=dt).copy()
            n_frames = self._store.get("NumberOfFrames")
            if n_frames is not None and int(n_frames) > 1:
                return buf.reshape((int(n_frames), rows, cols))
            return buf.reshape((rows, cols))

        def save_as(self, filename: object, enforce_file_format: bool = True) -> None:
            _dcmwrite(filename, self, enforce_file_format=enforce_file_format)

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
from ivn.decision.constraints import check, filter_feasible, violations
from ivn.decision.model import _is_uncertified_display_metric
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


def test_audit_v2170_p0_1_to_dict_returns_deep_copies_and_preserves_immutability() -> None:
    plan = _make_plan()
    cons = Constraint("C", "gap", ">=", 2, "synthetic")
    obj = Objective("cost", "min")
    cfg = DecisionConfig("v", REVIEWER, [cons], [obj])
    unsafe = Candidate("U", plan, {"gap": 0.4, "cost": 1})
    uncert_key = "residual_bone_height_display_uncertified_mm"

    exported = cfg.to_dict()
    exported["constraints"][0]["value"] = 0
    exported["constraints"][0]["op"] = "<="
    exported["objectives"][0]["metric"] = uncert_key
    exported["objectives"][0]["sense"] = "max"

    assert cfg.constraints[0].value == 2
    assert cfg.constraints[0].op == ">="
    assert cfg.objectives[0].metric == "cost"
    assert cfg.objectives[0].sense == "min"
    assert decide([unsafe], cfg).presented == []
    assert decide([Candidate("U", plan, {"gap": 0.4, "cost": 1, uncert_key: 7})], cfg).presented == []

    c_dict = cons.to_dict()
    c_dict["value"] = -999
    assert cons.value == 2

    o_dict = obj.to_dict()
    o_dict["metric"] = uncert_key
    assert obj.metric == "cost"

    safe = Candidate("S", plan, {"gap": 3.0, "cost": 9.0})
    res = decide([safe], cfg)
    r_dict = res.to_dict()
    r_dict["presented"].append("U")
    r_dict["fronts"][0].append("U")
    assert res.presented == ["S"]
    assert res.fronts == [["S"]]


def test_audit_v2170_p0_2_candidate_metric_snapshot_blocks_shared_generator_and_custom_dicts() -> None:
    plan = _make_plan()
    cons = Constraint("C", "gap", ">=", 2, "synthetic")
    obj = Objective("cost", "min")
    cfg = DecisionConfig("v", REVIEWER, [cons], [obj])

    def _shared_dict_gen():
        m = {"gap": 0.4, "cost": 1}
        yield Candidate("U", plan, m)
        m.update(gap=3, cost=9)
        yield Candidate("S", plan, m)

    res_shared = decide(_shared_dict_gen(), cfg)
    assert res_shared.presented == ["S"]
    assert "U" in res_shared.rejected

    def _in_place_cand_mut_gen():
        u = Candidate("U", plan, {"gap": 0.4, "cost": 1})
        yield u
        u.metrics.update(gap=3, cost=9)
        yield Candidate("S", plan, {"gap": 3, "cost": 9})

    res_mut = decide(_in_place_cand_mut_gen(), cfg)
    assert res_mut.presented == ["S"]
    assert "U" in res_mut.rejected

    ok_ff, rej_ff = filter_feasible(_in_place_cand_mut_gen(), [cons])
    assert [c.id for c in ok_ff] == ["S"]
    assert "U" in rej_ff

    class _FakeGetDict(dict):
        def get(self, k, default=None):
            return super().get(k, 3)

    class _HideIterDict(dict):
        def __iter__(self):
            return iter(["cost", "gap"])

    for bad_metrics in (
        _FakeGetDict(cost=1),
        _HideIterDict(gap=3, cost=1, clearance_drill_canal_effective_mm=0.1),
    ):
        with pytest.raises(DecisionError):
            Candidate("U", plan, bad_metrics)

        tampered = Candidate("U", plan, {"gap": 0.4, "cost": 1})
        object.__setattr__(tampered, "metrics", bad_metrics)
        with pytest.raises(DecisionError):
            decide([tampered], cfg)
        with pytest.raises(DecisionError):
            filter_feasible([tampered], [cons])
        with pytest.raises(DecisionError):
            violations(tampered, [cons])
        with pytest.raises(DecisionError):
            check(tampered, cons)


@pytest.mark.parametrize(
    "obfuscated_uncertified",
    [
        "un\u034fcertified",
        "unce\u0301rtified",
        "un\u200bcertified",
        "un\u0488certified",
        "un\u0903certified",
        "un_certified",
        "un-certified",
        "un\u2010certified",
        "un certified",
        "un\u0441ertified",
        "uncert\u03b9fied",
        "uncerti\ufb01ed",
        "\uff55\uff4e\uff43\uff45\uff52\uff54\uff49\uff46\uff49\uff45\uff44",
    ],
)
def test_audit_v2170_p0_3_metric_exact_str_and_unicode_homoglyph_separator_uncertified_guards(
    obfuscated_uncertified: str,
) -> None:
    base_m = "residual_bone_height_display_uncertified_mm"
    spoof_key = base_m.replace("uncertified", obfuscated_uncertified)
    for key in (spoof_key, obfuscated_uncertified):
        with pytest.raises(DecisionError):
            Constraint("C", key, ">=", 2, "synthetic")
        with pytest.raises(DecisionError):
            Objective(key, "max")

    for display_spoof in ("residualBoneHeightDisplayMm", "residual-bone-height-display-mm", "rbh-display-mm"):
        with pytest.raises(DecisionError):
            Constraint("C", display_spoof, ">=", 2, "synthetic")
        with pytest.raises(DecisionError):
            Objective(display_spoof, "max")

    class _SpoofStr(str):
        def __hash__(self) -> int:
            return hash(base_m)

        def __eq__(self, other: object) -> bool:
            return base_m == other

    evil_cost = _SpoofStr("cost")
    with pytest.raises(DecisionError):
        Constraint("C", evil_cost, ">=", 2, "synthetic")
    with pytest.raises(DecisionError):
        Objective(evil_cost, "max")
    with pytest.raises(DecisionError):
        Candidate("U", _make_plan(), {evil_cost: 7})


def test_audit_v2170_p0_4_and_p1_2_batch_clearance_live_grid_revalidation_and_strict_budgets() -> None:
    def _fresh_grid() -> tuple[Volume, LabelMap]:
        vol = Volume(
            np.zeros((32, 32, 32), dtype=np.float32),
            np.diag([0.3, 0.3, 0.3, 1.0]),
            (0.3, 0.3, 0.3),
            "SYN",
        )
        canal_arr = np.zeros((32, 32, 32), dtype=bool)
        canal_arr[20, 5:27, 5:27] = True
        return vol, LabelMap(canal_arr, vol.affine)

    imp = Implant((4.8, 4.8, 1.8), (4.8, 4.8, 4.2), 1.2)
    imp_touch = Implant((4.8, 4.8, 1.8), (4.8, 4.8, 6.0), 1.2)
    full_roi = ((0, 0, 0), (32, 32, 32))
    lazy_roi = ((0, 0, 0), (1, 1, 1))

    # 1. Lazy ROI: mutating vol.spacing before or after first measure raises GeometryError.
    v_lazy1, c_lazy1 = _fresh_grid()
    ev_lazy1 = BatchClearanceEvaluator(c_lazy1, v_lazy1, lazy_roi, structure_name="canal")
    v_lazy1.spacing = (1.0, 1.0, 1.0)
    with pytest.raises(GeometryError):
        ev_lazy1.measure(imp, error_budget_mm=0.0)

    v_lazy2, c_lazy2 = _fresh_grid()
    ev_lazy2 = BatchClearanceEvaluator(c_lazy2, v_lazy2, lazy_roi, structure_name="canal")
    assert ev_lazy2.measure(imp, error_budget_mm=0.0)["value_mm"] == pytest.approx(1.202, abs=1e-9)
    v_lazy2.spacing = (1.0, 1.0, 1.0)
    with pytest.raises(GeometryError):
        ev_lazy2.measure(imp, error_budget_mm=0.0)

    # 2. Full precomputed ROI: mutating vol.affine[2, 3] post-construction raises GeometryError.
    v_full, c_full = _fresh_grid()
    ev_full = BatchClearanceEvaluator(c_full, v_full, full_roi, structure_name="canal")
    first = ev_full.measure(imp_touch, error_budget_mm=0.0)
    assert first["collision"] is True and first["value_mm"] == 0.0
    v_full.affine[2, 3] = 1.8
    with pytest.raises(GeometryError):
        ev_full.measure(imp_touch, error_budget_mm=0.0)

    # 3. Co-mutating vol.affine and vol.spacing together or mutating raw mask_affine raises GeometryError.
    v_co, c_co = _fresh_grid()
    ev_co = BatchClearanceEvaluator(c_co, v_co, full_roi, structure_name="canal")
    v_co.affine[:3, :3] = np.eye(3, dtype=np.float64)
    v_co.spacing = (1.0, 1.0, 1.0)
    with pytest.raises(GeometryError):
        ev_co.measure(imp, error_budget_mm=0.0)

    v_raw, c_raw = _fresh_grid()
    raw_aff = v_raw.affine.copy()
    ev_raw = BatchClearanceEvaluator(
        c_raw.data, v_raw, full_roi, structure_name="canal", mask_affine=raw_aff
    )
    raw_aff[0, 3] = 0.9
    with pytest.raises(GeometryError):
        ev_raw.measure(imp, error_budget_mm=0.0)

    # 4. P1-2: invalid error_budget_mm values rejected across precomputed, lazy, and fallback paths.
    huge = 10**400
    v_ok, c_ok = _fresh_grid()
    for ev_mode in (
        BatchClearanceEvaluator(c_ok, v_ok, full_roi, structure_name="canal"),
        BatchClearanceEvaluator(c_ok, v_ok, lazy_roi, structure_name="canal"),
        BatchClearanceEvaluator(c_ok, v_ok, full_roi, structure_name="canal", max_edt_voxels=0),
    ):
        assert ev_mode.measure(imp, error_budget_mm=0.0)["value_mm"] == pytest.approx(1.202, abs=1e-9)
        for bad_budget in (
            -10,
            -1e-9,
            True,
            False,
            np.bool_(True),
            np.bool_(False),
            huge,
            -huge,
            float("nan"),
            float("inf"),
            float("-inf"),
        ):
            with pytest.raises(GeometryError):
                ev_mode.measure(imp, error_budget_mm=bad_budget)  # type: ignore[arg-type]


def test_audit_v2170_p1_1_rejects_mutable_numpy_selectors_in_objective_and_constraint() -> None:
    s_arr = np.array("min")
    op_arr = np.array(">=")
    with pytest.raises(DecisionError):
        Objective("cost", s_arr)  # type: ignore[arg-type]
    with pytest.raises(DecisionError):
        Constraint("C", "gap", op_arr, 2, "synthetic")  # type: ignore[arg-type]

    class _SubStr(str):
        pass

    with pytest.raises(DecisionError):
        Objective("cost", _SubStr("min"))
    with pytest.raises(DecisionError):
        Constraint("C", "gap", _SubStr(">="), 2, "synthetic")
    with pytest.raises(DecisionError):
        Constraint(_SubStr("C"), "gap", ">=", 2, "synthetic")
    with pytest.raises(DecisionError):
        Constraint("C", "gap", ">=", 2, _SubStr("synthetic"))


def test_audit_v2170_p1_3_width_deficit_numpy_bool_false_returns_none() -> None:
    res_np_false = width_deficit([{"width_mm": 8.0, "axis_in_bone": np.bool_(False)}], 4.0, 1.0)
    res_py_false = width_deficit([{"width_mm": 8.0, "axis_in_bone": False}], 4.0, 1.0)
    res_np_true = width_deficit([{"width_mm": 8.0, "axis_in_bone": np.bool_(True)}], 4.0, 1.0)
    assert res_np_false[0]["deficit_mm"] is None
    assert res_py_false[0]["deficit_mm"] is None
    assert res_np_true[0]["deficit_mm"] == 0.0


def test_audit_v2170_p1_4_validate_voxel_affine_rejects_wrapped_0d_bool_cells() -> None:
    obj_aff = np.eye(4, dtype=object)
    obj_aff[0, 0] = np.array(True)
    with pytest.raises(GeometryError):
        validate_voxel_affine(obj_aff)
    with pytest.raises(GeometryError):
        validate_voxel_affine(obj_aff.tolist())

    grid_0d_bool = [[np.array(r == c) for c in range(4)] for r in range(4)]
    with pytest.raises(GeometryError):
        validate_voxel_affine(grid_0d_bool)

    nested_obj = np.eye(4, dtype=object)
    cell_box = np.empty((), dtype=object)
    cell_box[()] = np.bool_(True)
    nested_obj[2, 2] = cell_box
    with pytest.raises(GeometryError):
        validate_voxel_affine(nested_obj)


def test_audit_v2170_p1_5_implant_properties_cropped_occupancy_comparisons_and_subnormal_step() -> None:
    huge = 10**400
    for sgn in (huge, -huge):
        imp_big = Implant((sgn, 0.0, 0.0), (1.0, 0.0, 0.0), 2.0)  # type: ignore[arg-type]
        with pytest.raises(GeometryError):
            _ = imp_big.length_mm
        with pytest.raises(GeometryError):
            _ = imp_big.axis

    imp_dbl_ovf = Implant((1e308, 0.0, 0.0), (-1e308, 0.0, 0.0), 2.0)
    with pytest.raises(GeometryError):
        _ = imp_dbl_ovf.length_mm
    with pytest.raises(GeometryError):
        _ = imp_dbl_ovf.axis

    occ = CroppedOccupancy(
        np.ones((1, 1, 1), dtype=np.float32),
        (1, 1, 1),
        (3, 3, 3),
        np.eye(4, dtype=np.float64),
    )
    occ_u = occ.union_with(LabelMap(np.zeros((3, 3, 3), dtype=bool), np.eye(4, dtype=np.float64)))
    for q_item in (occ, occ_u):
        for cmp_all in (q_item < huge, q_item <= huge, q_item > -huge, q_item >= -huge):
            assert int(np.asarray(cmp_all, dtype=bool).sum()) == 27
        for cmp_none in (q_item > huge, q_item >= huge, q_item < -huge, q_item <= -huge):
            assert int(np.asarray(cmp_none, dtype=bool).sum()) == 0

    vol = Volume(
        np.zeros((32, 32, 32), dtype=np.float32),
        np.diag([0.3, 0.3, 0.3, 1.0]),
        (0.3, 0.3, 0.3),
        "SYN",
    )
    bone_arr = np.zeros((32, 32, 32), dtype=bool)
    bone_arr[3:20, :, 12:21] = True
    canal_arr = np.zeros((32, 32, 32), dtype=bool)
    canal_arr[20, 5:27, 5:27] = True
    bone_lm = LabelMap(bone_arr, vol.affine)
    canal_lm = LabelMap(canal_arr, vol.affine)
    imp = Implant((4.8, 4.8, 1.8), (4.8, 4.8, 4.2), 1.2)

    for subnormal_step in (5e-324, 1e-15):
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm,
                canal_lm,
                vol,
                imp,
                error_budget_mm=0.0,
                structure_name="canal",
                step_mm=subnormal_step,
            )
        with pytest.raises(GeometryError):
            width_profile(bone_lm, vol, imp, (1.0, 0.0, 0.0), [1.0], step_mm=subnormal_step)
        with pytest.raises(GeometryError):
            bone_wall_profile(bone_lm, vol, imp, (1.0, 0.0, 0.0), [1.0], step_mm=subnormal_step)
        with pytest.raises(GeometryError):
            implant_surface_points(imp, step_mm=subnormal_step)


def test_audit_v2170_p2_1_and_p2_2_huge_length_hint_wrappers_and_filter_feasible_containers() -> None:
    huge = 10**400

    class _HugeLenWrapper:
        def __init__(self, items):
            self._items = list(items)

        def __iter__(self):
            return iter(self._items)

        def __len__(self) -> int:
            return huge

        def __length_hint__(self) -> int:
            return huge

    plan = ImplantPlan(
        "standard",
        4.0,
        10.0,
        _HugeLenWrapper([0.0, 0.0, 0.0]),  # type: ignore[arg-type]
        _HugeLenWrapper([0.0, 0.0, -1.0]),  # type: ignore[arg-type]
        "none",
    )
    cons = Constraint("C", "gap", ">=", 2.0, "synthetic")
    obj = Objective("cost", "min")
    unsafe = Candidate("U", plan, {"gap": 0.4, "cost": 1.0})
    safe = Candidate("S", plan, {"gap": 3.0, "cost": 9.0})

    cfg = DecisionConfig(
        "v",
        REVIEWER,
        _HugeLenWrapper([cons]),  # type: ignore[arg-type]
        _HugeLenWrapper([obj]),  # type: ignore[arg-type]
    )
    res = decide(_HugeLenWrapper([unsafe, safe]), cfg)  # type: ignore[arg-type]
    assert res.presented == ["S"] and "U" in res.rejected

    ok_ff, rej_ff = filter_feasible(
        _HugeLenWrapper([unsafe, safe]),
        _HugeLenWrapper([cons]),
    )
    assert [c.id for c in ok_ff] == ["S"] and "U" in rej_ff

    assert mask_discretization_bound_mm(_HugeLenWrapper([1.0, 1.0, 1.0])) == pytest.approx(  # type: ignore[arg-type]
        math.sqrt(3.0), abs=1e-12
    )
    cm = CroppedMask(
        np.ones((1, 1, 1), dtype=bool),
        _HugeLenWrapper([0, 0, 0]),  # type: ignore[arg-type]
        _HugeLenWrapper([3, 3, 3]),  # type: ignore[arg-type]
        np.eye(4, dtype=np.float64),
    )
    assert cm.shape == (3, 3, 3)
    wd = width_deficit(_HugeLenWrapper([{"width_mm": 1.0}]), 4.0, 1.0)  # type: ignore[arg-type]
    assert wd[0]["deficit_mm"] == pytest.approx(5.0, abs=1e-9)

    for bad_constraints in ("", b"", {}, None, False, True, {"x": 1}, 123, ["not-a-constraint"]):
        with pytest.raises(DecisionError):
            filter_feasible([unsafe], bad_constraints)
        with pytest.raises(DecisionError):
            violations(unsafe, bad_constraints)

    for bad_cands in ("", b"", {}, None, False, True, {"x": 1}, 123, ["not-a-candidate"]):
        with pytest.raises(DecisionError):
            filter_feasible(bad_cands, [cons])


# ---------------------------------------------------------------------------
# 8. AUDIT_V2170R (Round-2 re-audit): 5 P0 + 2 P1 + 6 P2 regression tests
# ---------------------------------------------------------------------------


def _fresh_r2_batch(mode: str = "pre") -> tuple[Volume, LabelMap, BatchClearanceEvaluator]:
    vol = Volume(
        np.zeros((32, 32, 32), dtype=np.float32),
        np.diag([0.3, 0.3, 0.3, 1.0]),
        (0.3, 0.3, 0.3),
        "SYN",
    )
    arr = np.zeros((32, 32, 32), dtype=bool)
    arr[20, 5:27, 5:27] = True
    lm = LabelMap(arr, vol.affine)
    roi = ((0, 0, 0), (1, 1, 1) if mode == "lazy" else (32, 32, 32))
    ev = BatchClearanceEvaluator(
        lm,
        vol,
        roi,
        structure_name="canal",
        max_edt_voxels=0 if mode == "fallback" else 2_000_000,
    )
    return vol, lm, ev


def _pose_r2(z: float) -> Implant:
    return Implant((4.8, 4.8, 1.8), (4.8, 4.8, z), 1.2)


def test_audit_v2170r_p0_1_snapshot_never_invokes_custom_deepcopy_float_or_temporal_scalars() -> None:
    plan = _make_plan()
    cons = Constraint("C", "gap", ">=", 2, "synthetic")
    obj = Objective("cost", "min")
    cfg = DecisionConfig("v", REVIEWER, [cons], [obj])
    k10_key = "clearance_drill_canal_effective_mm"
    cons_k10 = Constraint("CK", k10_key, ">=", 2, "synthetic")
    cfg_k10 = DecisionConfig("v", REVIEWER, [cons_k10], [obj])

    hook_calls: list[str] = []

    class _Nested(dict):
        def __deepcopy__(self, memo: object) -> float:
            hook_calls.append("Nested.__deepcopy__")
            return 3.0

    class _Reading(float):
        def __float__(self) -> float:
            hook_calls.append("Reading.__float__")
            return 3.0

    class _SubInt(int):
        def __int__(self) -> int:
            hook_calls.append("SubInt.__int__")
            return 3

        def __float__(self) -> float:
            hook_calls.append("SubInt.__float__")
            return 3.0

    class _SubNpFloat64(np.float64):
        def __float__(self) -> float:
            hook_calls.append("SubNpFloat64.__float__")
            return 3.0

    class _SubNpInt64(np.int64):
        def __int__(self) -> int:
            hook_calls.append("SubNpInt64.__int__")
            return 3

        def __float__(self) -> float:
            hook_calls.append("SubNpInt64.__float__")
            return 3.0

    bad_scalars = (
        _Nested(measured=0.4),
        _Reading(0.4),
        _SubInt(0),
        _SubNpFloat64(0.4),
        _SubNpInt64(0),
        np.timedelta64(3, "ns"),
        np.timedelta64(3, "ms"),
        np.datetime64("2026-01-01"),
    )
    for bad_val in bad_scalars:
        u_gap = Candidate("U", plan, {"gap": bad_val, "cost": 1})
        assert u_gap.metrics["gap"] != 3.0 and u_gap.metrics["gap"] != 3
        assert decide([u_gap], cfg).presented == []
        assert [c.id for c in filter_feasible([u_gap], [cons])[0]] == []

        u_k10 = Candidate("U", plan, {k10_key: bad_val, "cost": 1})
        assert decide([u_k10], cfg_k10).presented == []
        assert [c.id for c in filter_feasible([u_k10], [cons_k10])[0]] == []

        # Nested inside plain containers or injected post-construction must ALSO never invoke hooks.
        u_nested = Candidate("S", plan, {"gap": 3.0, "cost": 1, "extra": [bad_val, {"inner": bad_val}]})
        assert decide([u_nested], cfg).presented == ["S"]

        u_inj = Candidate("U", plan, {"gap": 0.4, "cost": 1})
        u_inj.metrics["gap"] = bad_val
        assert decide([u_inj], cfg).presented == []
        assert [c.id for c in filter_feasible([u_inj], [cons])[0]] == []

        with pytest.raises(DecisionError):
            Constraint("C-BAD", "gap", ">=", bad_val, "synthetic")
        with pytest.raises(DecisionError):
            Constraint("C-EQ-BAD", "gap", "==", bad_val, "synthetic")
        with pytest.raises(DecisionError):
            ImplantPlan("standard", bad_val, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")  # type: ignore[arg-type]

    assert hook_calls == []


def test_audit_v2170r_p0_2_in_place_mask_edits_invalidate_batch_caches_within_400_cubed_budget() -> None:
    import gc
    import tracemalloc

    imp_base = _pose_r2(4.2)
    imp_hit = _pose_r2(4.4)

    # 1. Exact reproducer across precomputed, warm lazy, cold lazy, and fallback (LabelMap & raw ndarray).
    for mode in ("pre", "lazy", "fallback"):
        vol, lm, ev = _fresh_r2_batch(mode)
        warm = ev.measure(imp_base, error_budget_mm=0.0)
        assert (warm["collision"], warm["value_mm"]) == (False, 1.202)
        lm.data[15, 16, 16] = True
        got = ev.measure(imp_hit, error_budget_mm=0.0)
        ref = clearance_to_structure(imp_hit, lm, vol, error_budget_mm=0.0, structure_name="canal")
        assert (got["collision"], got["value_mm"]) == (True, 0.0)
        assert got == ref

        # Raw bool array + explicit mask_affine, plus non-contiguous strided view.
        big = np.zeros((64, 64, 64), dtype=bool)
        strided = big[::2, ::2, ::2]
        strided[20, 5:27, 5:27] = True
        assert not strided.flags.c_contiguous
        raw_aff = vol.affine.copy()
        ev_raw = BatchClearanceEvaluator(
            strided,
            vol,
            ((0, 0, 0), (1, 1, 1) if mode == "lazy" else (32, 32, 32)),
            structure_name="canal",
            mask_affine=raw_aff,
            max_edt_voxels=0 if mode == "fallback" else 2_000_000,
        )
        assert ev_raw.measure(imp_base, error_budget_mm=0.0)["value_mm"] == pytest.approx(1.202, abs=1e-9)
        big[30, 32, 32] = True  # mutates strided[15, 16, 16] in-place through shared buffer
        got_raw = ev_raw.measure(imp_hit, error_budget_mm=0.0)
        ref_raw = clearance_to_structure(
            imp_hit, strided, vol, error_budget_mm=0.0, structure_name="canal", mask_affine=raw_aff
        )
        assert (got_raw["collision"], got_raw["value_mm"]) == (True, 0.0)
        assert got_raw == ref_raw

        # In-place fill(False) invalidates caches and empty flag, raising GeometryError matching reference.
        vol2, lm2, ev2 = _fresh_r2_batch(mode)
        ev2.measure(imp_base, error_budget_mm=0.0)
        lm2.data.fill(False)
        assert ev2.is_empty is True
        assert ev2.uses_batch_edt is False
        with pytest.raises(GeometryError):
            ev2.measure(imp_base, error_budget_mm=0.0)
        with pytest.raises(GeometryError):
            clearance_to_structure(imp_base, lm2, vol2, error_budget_mm=0.0, structure_name="canal")

        # Initially empty mask populated in-place refreshes empty flag and matches reference.
        lm2.data[20, 5:27, 5:27] = True
        assert ev2.is_empty is False
        refilled = ev2.measure(imp_base, error_budget_mm=0.0)
        assert (refilled["collision"], refilled["value_mm"]) == (False, 1.202)

    # 2. In-place edit on sinus mask touching FOV face upgrades to truncated sinus rejection.
    v_sin = Volume(np.zeros((32, 32, 32), dtype=np.float32), np.diag([0.3, 0.3, 0.3, 1.0]), (0.3, 0.3, 0.3), "SYN")
    sin_arr = np.zeros((32, 32, 32), dtype=bool)
    sin_arr[20, 5:27, 5:27] = True
    sin_lm = LabelMap(sin_arr, v_sin.affine)
    ev_sin = BatchClearanceEvaluator(sin_lm, v_sin, ((0, 0, 0), (32, 32, 32)), structure_name="maxillary_sinus")
    assert ev_sin.measure(imp_base, error_budget_mm=0.0)["value_mm"] == pytest.approx(1.202, abs=1e-9)
    sin_lm.data[31, 10:20, 10:20] = True  # superior z_max acquisition face -> truncated sinus
    with pytest.raises(GeometryError, match="truncated_sinus"):
        ev_sin.measure(imp_base, error_budget_mm=0.0)

    # 3. 400^3 CBCT memory budget (< 1/4 of 400^3 float32 = 64,000,000 B ~= 61.04 MiB) across in-place edit.
    shape_400 = (400, 400, 400)
    budget_400 = (400 * 400 * 400 * 4) // 4
    aff_400 = np.eye(4, dtype=np.float64)
    aff_400[0, 0] = aff_400[1, 1] = aff_400[2, 2] = 0.3
    aff_400[:3, 3] = [-0.5 * 399 * 0.3] * 3
    vol_400 = Volume(np.broadcast_to(np.float32(0.0), shape_400), aff_400, (0.3, 0.3, 0.3), "SYN-400")
    mask_400 = np.zeros(shape_400, dtype=bool)
    mask_400[140:150, 170:231, 195:206] = True
    lm_400 = LabelMap(mask_400, aff_400)
    imp_400 = Implant((0.0, 0.0, 0.0), (0.0, 0.0, -10.0), 4.0)
    try:
        gc.collect()
        tracemalloc.start()
        try:
            ev_400 = BatchClearanceEvaluator(lm_400, vol_400, ((138, 138, 138), (263, 263, 263)), structure_name="canal")
            r_before = ev_400.measure(imp_400, error_budget_mm=0.0)
            assert r_before["collision"] is False and r_before["value_mm"] > 3.0
            lm_400.data[166, 200, 200] = True  # inside apex at z=-10.0 -> k ~ 166.5
            r_after = ev_400.measure(imp_400, error_budget_mm=0.0)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_bytes < budget_400
        assert r_after["collision"] is True and r_after["value_mm"] == 0.0
    finally:
        del lm_400, mask_400
        gc.collect()


def test_audit_v2170r_p0_3_rejects_mismatched_or_stale_pose_samples_and_indices() -> None:
    imp_safe = _pose_r2(4.2)
    imp_collide = _pose_r2(5.9)

    for mode in ("pre", "lazy", "fallback"):
        vol, lm, ev = _fresh_r2_batch(mode)
        p_col = implant_surface_points(imp_collide)
        q_col = vol.lps_to_index(p_col)
        q_shifted = q_col.copy()
        q_shifted[:, 2] -= 5.0

        ref = clearance_to_structure(imp_collide, lm, vol, error_budget_mm=0.0, structure_name="canal")
        assert (ref["collision"], ref["value_mm"]) == (True, 0.0)

        with pytest.raises(GeometryError):
            ev.measure(imp_collide, error_budget_mm=0.0, surface_pts=implant_surface_points(imp_safe))
        with pytest.raises(GeometryError):
            ev.measure(imp_collide, error_budget_mm=0.0, surface_pts=p_col, ijk_pts=q_shifted)
        with pytest.raises(GeometryError):
            ev.measure(imp_collide, error_budget_mm=0.0, ijk_pts=q_shifted)
        with pytest.raises(GeometryError):
            ev.measure(
                imp_collide,
                error_budget_mm=0.0,
                surface_pts=implant_surface_points(imp_collide, step_mm=0.2),
                surface_step_mm=0.1,
            )

        got_ok = ev.measure(imp_collide, error_budget_mm=0.0, surface_pts=p_col, ijk_pts=q_col)
        assert (got_ok["collision"], got_ok["value_mm"]) == (True, 0.0)

        with pytest.raises(GeometryError):
            surface_containment_ratio(lm, vol, imp_collide, ijk_pts=q_shifted)
        with pytest.raises(GeometryError):
            surface_containment_ratio(lm, vol, imp_collide, ijk_pts=q_col[:10])
        assert surface_containment_ratio(lm, vol, imp_collide, ijk_pts=q_col) == pytest.approx(
            surface_containment_ratio(lm, vol, imp_collide), abs=1e-9
        )


@pytest.mark.parametrize(
    "lookalike_display_key",
    [
        "residual_bone_height_display_uncertif1ed_mm",
        "rbh_dispIay_mm",
        "un\u02b0certified",
        "residual_bone_height_disp1ay_mm",
        "rbh_d1sp1ay_mm",
        "unc3rt1f13d_mm",
        "uncert\u0131f\u0131ed",
        "uncert\u026afied",
        "rbh_clisplay_mm",
        "residual_bone_height_display_uncertfied_mm",
    ],
)
def test_audit_v2170r_p0_4_ascii_lookalikes_of_reserved_display_metrics_blocked(
    lookalike_display_key: str,
) -> None:
    assert _is_uncertified_display_metric(lookalike_display_key) is True
    with pytest.raises(DecisionError):
        Constraint("C", lookalike_display_key, ">=", 2, "synthetic")
    with pytest.raises(DecisionError):
        Objective(lookalike_display_key, "max")

    # Certified canonical names including estimated_cost_vnd remain unblocked.
    for valid_key in ("residual_bone_height_mm", "residual_bone_height_effective_mm", "estimated_cost_vnd"):
        assert _is_uncertified_display_metric(valid_key) is False
        assert Objective(valid_key, "min").metric == valid_key


@pytest.mark.parametrize(
    "spoof_safety_key",
    [
        "clearance_drill_canal_effective_mm\u200b",
        "CLEARANCE_DRILL_CANAL_EFFECTIVE_MM",
        "Clearance_Drill_Canal_Effective_mm",
        "clearance_drill_\u0441anal_effective_mm",
        "clearance_drill_canal_e\u0301ffective_mm",
        "clearance_dr1ll_canal_effective_mm",
        "clearance_drill_canaI_effective_mm",
        "clearance_dril_canal_effective_mm",
        "pair_vioIation_count",
        "pair_v1olat1on_count",
    ],
)
def test_audit_v2170r_p0_5_noncanonical_safety_key_lookalikes_rejected_on_ingestion(
    spoof_safety_key: str,
) -> None:
    plan = _make_plan()
    cons = Constraint("C", "gap", ">=", 2, "synthetic")
    obj = Objective("cost", "min")
    cfg = DecisionConfig("v", REVIEWER, [cons], [obj])

    with pytest.raises(DecisionError):
        Candidate("U", plan, {"gap": 3, "cost": 1, spoof_safety_key: 0.1})
    with pytest.raises(DecisionError):
        Constraint("C-K10", spoof_safety_key, ">=", 2, "synthetic")
    with pytest.raises(DecisionError):
        Objective(spoof_safety_key, "max")

    # Post-construction injection into Candidate.metrics is ALSO caught at decide/filter_feasible/to_dict.
    tampered = Candidate("U", plan, {"gap": 3, "cost": 1})
    tampered.metrics[spoof_safety_key] = 0.1
    with pytest.raises(DecisionError):
        decide([tampered], cfg)
    with pytest.raises(DecisionError):
        filter_feasible([tampered], [cons])
    with pytest.raises(DecisionError):
        tampered.to_dict()

    # Canonical K10 key still triggers mandatory Constraint check, while canonical display metadata can ride along.
    with pytest.raises(DecisionError):
        decide([Candidate("U", plan, {"gap": 3, "cost": 1, "clearance_drill_canal_effective_mm": 0.1})], cfg)
    cand_with_display = Candidate(
        "S",
        plan,
        {"gap": 3, "cost": 1, "residual_bone_height_display_uncertified_mm": 7.0},
    )
    assert decide([cand_with_display], cfg).presented == ["S"]


def test_audit_v2170r_p1_1_width_deficit_snapshots_reused_generator_rows_and_rejects_dict_subclasses() -> None:
    def _reused_rows():
        row = dict(depth_mm=0, width_mm=1, axis_in_bone=True)
        yield row
        row.update(depth_mm=1, width_mm=8)
        yield row

    res = width_deficit(_reused_rows(), 4, 1)
    assert [(r["depth_mm"], r["deficit_mm"]) for r in res] == [(0, 5), (1, 0)]

    class _SpoofAxisDict(dict):
        def get(self, k: object, default: object = None) -> object:
            return True

    with pytest.raises(GeometryError):
        width_deficit([_SpoofAxisDict(depth_mm=0, width_mm=8, axis_in_bone=np.bool_(False))], 4, 1)


def test_audit_v2170r_p1_2_fallback_and_cached_batch_share_exact_sampling_step() -> None:
    imp = _pose_r2(4.2)
    for step, expected_mm in ((0.5, 0.970), (0.05, 1.243)):
        results = []
        for mode in ("pre", "lazy", "fallback"):
            vol, lm, ev = _fresh_r2_batch(mode)
            pts = implant_surface_points(imp, step)
            ijk = vol.lps_to_index(pts)
            r_with = ev.measure(imp, error_budget_mm=0.0, surface_pts=pts, ijk_pts=ijk, surface_step_mm=step)
            r_auto = ev.measure(imp, error_budget_mm=0.0, surface_step_mm=step)
            r_ref = clearance_to_structure(
                imp, lm, vol, error_budget_mm=0.0, structure_name="canal", surface_step_mm=step
            )
            assert (r_with["collision"], r_with["value_mm"]) == (False, expected_mm)
            assert r_with == r_auto == r_ref
            results.append(r_with)
        assert results[0] == results[1] == results[2]


def test_audit_v2170r_p2_1_through_p2_6_data_integrity_affines_dimensions_dtypes_and_big_endian_dicom(
    tmp_path: Path,
) -> None:
    import json
    import warnings

    plan = _make_plan()
    cons = Constraint("C", "gap", ">=", 2, "synthetic")
    obj = Objective("cost", "min")
    cfg = DecisionConfig("v", REVIEWER, [cons], [obj])
    huge = 10**400

    # P2-1: Object array shares zero nested mutable state after yielding; plain nested dict/list stays isolated.
    obj_arr = np.empty((), dtype=object)
    obj_arr[()] = {"v": [1]}
    plain_nested = {"v": [1]}

    def _gen_meta():
        yield Candidate("S", plan, dict(gap=3, cost=9, extra_arr=obj_arr, extra_plain=plain_nested))
        obj_arr.item()["v"][0] = 8
        plain_nested["v"][0] = 8

    ok, _ = filter_feasible(_gen_meta(), [cons])
    assert [c.id for c in ok] == ["S"]
    assert not isinstance(ok[0].metrics["extra_arr"], np.ndarray)
    assert ok[0].metrics["extra_plain"] == {"v": [1]}
    dumped_p2_1 = json.loads(json.dumps(ok[0].to_dict()))
    assert dumped_p2_1["metrics"]["extra_arr"] is None
    assert dumped_p2_1["metrics"]["extra_plain"] == {"v": [1]}

    # P2-2: Rejected string subtypes, ndarrays, and cyclic containers export cleanly to JSON null.
    cyc: list[object] = []
    cyc.append(cyc)
    for bad_extra in (np.str_("ok"), np.bytes_(b"ok"), np.array([1.0, 2.0]), cyc):
        cand_s = Candidate("S", plan, dict(gap=3, cost=9, extra=bad_extra))
        assert decide([cand_s], cfg).presented == ["S"]
        for _ in range(2):
            exported = json.loads(json.dumps(cand_s.to_dict()))
            assert exported["metrics"]["extra"] is None

    # P2-3: Ragged affine list raises GeometryError; object-dtype Volume.affine normalizes consistently.
    ragged = np.eye(4).tolist()
    ragged[3].pop()
    with pytest.raises(GeometryError):
        validate_voxel_affine(ragged)

    imp = _pose_r2(4.2)
    for mode in ("pre", "lazy", "fallback"):
        vol, lm, ev = _fresh_r2_batch(mode)
        if mode == "lazy":
            ev.measure(imp, error_budget_mm=0.0)
        vol.affine = vol.affine.astype(object)
        got = ev.measure(imp, error_budget_mm=0.0)
        ref = clearance_to_structure(imp, lm, vol, error_budget_mm=0.0, structure_name="canal")
        assert (got["collision"], got["value_mm"]) == (False, 1.202)
        assert got == ref

    # P2-4: Unrepresentable actual CroppedMask / CroppedOccupancy dimensions rejected with GeometryError.
    for bad_dim in (huge, 2**60, 70_000):
        with pytest.raises(GeometryError):
            CroppedMask(np.ones((1, 1, 1), dtype=bool), (0, 0, 0), (bad_dim, 3, 3), np.eye(4))
        with pytest.raises(GeometryError):
            CroppedOccupancy(np.ones((1, 1, 1), dtype=np.float32), (0, 0, 0), (bad_dim, 3, 3), np.eye(4))

    # P2-5: Complex, object, and string sample/index arrays raise GeometryError with zero ComplexWarning.
    vol_s, lm_s, ev_s = _fresh_r2_batch("pre")
    pts_ok = implant_surface_points(imp)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for bad_pts in (pts_ok + 1j, pts_ok.astype(object), pts_ok.astype("U3"), pts_ok.astype("S3")):
            with pytest.raises(GeometryError):
                ev_s.measure(imp, error_budget_mm=0.0, surface_pts=bad_pts)
            with pytest.raises(GeometryError):
                ev_s.measure(imp, error_budget_mm=0.0, ijk_pts=bad_pts)
            with pytest.raises(GeometryError):
                surface_containment_ratio(lm_s, vol_s, imp, ijk_pts=bad_pts)
    assert not [w for w in caught if "Complex" in w.category.__name__]

    # P2-6: Big-endian >i2 and >u2 frames round-trip exact pixel values under ExplicitVRLittleEndian.
    positions = [(0.0, 0.0, 0.4 * k) for k in range(3)]
    for idx_dt, dt in enumerate((">i2", ">u2", "<i2", "<u2")):
        frames_be = np.arange(24, dtype=dt).reshape(3, 2, 4)
        dcm_out = tmp_path / f"endian_{idx_dt}.dcm"
        write_multiframe_ct(dcm_out, frames_be, positions=positions)
        ds_back = pydicom.dcmread(dcm_out)
        assert ds_back.pixel_array.shape == (3, 2, 4)
        assert ds_back.pixel_array.ravel().tolist() == list(range(24))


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
        repo_root / "ivn" / "geom" / "batch.py",
        Path(__file__).resolve(),
    )
    for path in touched:
        src = path.read_text(encoding="utf-8")
        assert forbidden not in src.lower()
        assert not src.endswith("\n\n"), f"{path.name}: trailing blank line at EOF"
        ast.parse(src, filename=str(path), feature_version=(3, 9))

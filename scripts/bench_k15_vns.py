"""Benchmark K15: tinh chinh K6 (compass) vs VNS tren phantom R46 + bien the (SYNTHETIC, tat dinh)."""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ivn.catalog import load_catalog
from ivn.geom import phantom as P
from ivn.geom.dicom_io import load_series
from ivn.geom.grid import LabelMap
from ivn.plan_refine import RefineConfig, SlackTerm, refine_candidates, select_seed_candidates
from ivn.planner import (AnatomyMasks, CatalogMetadata, MeasurementConfig, PlannerConfig, PlannerInput,
                         ProstheticTarget, SearchGridConfig, plan_with_diagnostics)
from ivn.vns_refine import BsrVnsConfig, VnsConfig, refine_candidates_vns

ROOT = Path(__file__).resolve().parent.parent
REF = "SYNTH-3.0x10.0"
BUDGET = 150


def make_env(vol_dir):
    P.write_phantom(Path(vol_dir), noise_sd=0.0, seed=0)
    vol = load_series(Path(vol_dir))
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    bone = LabelMap.from_volume(P.bone_fn(x, y, z), vol)
    canal = LabelMap.from_volume(P.canal_fn(x, y, z), vol)
    return vol, bone, canal


def make_input(vol, bone, canal, ideal_x, ideal_y, axis, grid_bl, tilts, azim):
    import math
    nrm = math.sqrt(sum(a * a for a in axis))
    axis = tuple(a / nrm for a in axis)
    meta = CatalogMetadata(catalog_id="SYNTH-CAT-01", version="2026.1-synth",
                           approved_by="SYNTHETIC-REVIEWER-1", source="config/catalogs/SYNTHETIC.json")
    meas = MeasurementConfig(config_version="MEAS-K15", approved_by="SYNTHETIC-REVIEWER-1",
                             min_wall_mm=1.0, error_budget_mm=0.2, roi_padding_mm=15.0)
    pr = ProstheticTarget(site_fdi=46, ideal_platform_lps=(ideal_x, ideal_y, P.CREST_Z), ideal_axis_lps=axis,
                          buccolingual_dir_lps=(1.0, 0.0, 0.0), prosthetic_space_mm=9.5)
    grid = SearchGridConfig(apical_offsets_mm=(0.0,), buccolingual_offsets_mm=grid_bl,
                            mesiodistal_offsets_mm=(0.0,), tilt_angles_deg=tilts, tilt_azimuths_deg=azim,
                            max_candidates=100, catalog_subset_refs=(REF,))
    return PlannerInput(case_ref="IVN-SYNTH-K15", volume=vol, masks=AnatomyMasks(bone=bone, mandibular_canal=canal),
                        prosthetic=pr, catalog=load_catalog(ROOT / "config" / "catalogs" / "SYNTHETIC.json"),
                        catalog_meta=meta, config=PlannerConfig(search_grid=grid, measurement=meas))


VARIANTS = {
    "R46_off0.7": dict(ideal_x=0.7, ideal_y=0.0, axis=(0.0, 0.0, -1.0), grid_bl=(-1.0, 0.0, 1.0),
                       tilts=(0.0, 5.0), azim=(0.0, 180.0)),
    "R46_off1.1_tiltaxis": dict(ideal_x=1.1, ideal_y=0.5, axis=(0.1, 0.05, -1.0), grid_bl=(-1.0, 0.0, 1.0),
                                tilts=(0.0, 5.0), azim=(0.0, 90.0, 180.0)),
    "R46_off-0.9_wide": dict(ideal_x=-0.9, ideal_y=-0.4, axis=(-0.08, 0.1, -1.0), grid_bl=(-1.0, 1.0),
                             tilts=(4.0,), azim=(0.0, 180.0)),
}


def vcfg():
    return VnsConfig(shake_step_mm=0.4, shake_step_deg=1.5, kmax=4, max_stall_rounds=2, rng_seed=15,
                     local_step_mm=0.2, local_step_deg=0.8, local_min_step_mm=0.02, local_min_step_deg=0.1,
                     local_max_evaluations=25)


def rcfg():
    return RefineConfig(slack_terms=(SlackTerm("min_bone_wall_mm", 0.0), SlackTerm("clearance_canal_mm", 1.0)),
                        max_abs_offset_mm=(1.5, 1.5, 1.5), max_tilt_deg=10.0, max_evaluations=BUDGET,
                        max_total_evaluations=1000, initial_step_mm=0.5, initial_step_deg=2.0,
                        min_step_mm=0.01, min_step_deg=0.05, forbidden_true_flags=("collision_canal",))


RADIUS_REFS = ("SYNTH-3.0x10.0", "SYNTH-4.0x10.0", "SYNTH-4.5x10.0", "SYNTH-5.0x10.0")


def bcfg(radius=False):
    # Hang so thuat toan BSR da giai ma (K15 §2) la mac dinh cua BsrVnsConfig; chi hat giong do nguoi goi dat.
    return BsrVnsConfig(rng_seed=15, radius_candidate_refs=RADIUS_REFS if radius else None)


def main() -> None:
    rows = []
    with tempfile.TemporaryDirectory() as td:
        vol, bone, canal = make_env(td)
        for name, kw in VARIANTS.items():
            inp = make_input(vol, bone, canal, **kw)
            cfg = rcfg()
            cands = plan_with_diagnostics(inp).candidates
            seeds = select_seed_candidates(cands, cfg, 2)
            for label, fn in (
                ("K6", lambda: refine_candidates(inp, seeds, cfg)),
                ("ivn_k6_vns", lambda: refine_candidates_vns(inp, seeds, cfg, vcfg(), method="ivn_k6_vns")),
                ("bsr_vns", lambda: refine_candidates_vns(inp, seeds, cfg, bcfg())),
                ("bsr_vns+radius", lambda: refine_candidates_vns(inp, seeds, cfg, bcfg(radius=True))),
            ):
                t = time.perf_counter()
                res = fn()
                dt = time.perf_counter() - t
                for r in res.reports:
                    rows.append((name, label, r.seed_id[-24:], r.slack_before, r.slack_after, r.evaluations, dt))
    print("variant | alg | seed | slack_before | slack_after | evals | t_total_s (2 seeds)")
    for r in rows:
        print(" | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r))


if __name__ == "__main__":
    main()

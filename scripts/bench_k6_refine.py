"""Benchmark K6: luoi roi rac vs luoi + tinh chinh lien tuc tren phantom R46 (SYNTHETIC)."""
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

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        P.write_phantom(Path(td), noise_sd=0.0, seed=0)
        vol = load_series(Path(td))
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    bone = LabelMap.from_volume(P.bone_fn(x, y, z), vol)
    canal = LabelMap.from_volume(P.canal_fn(x, y, z), vol)
    meta = CatalogMetadata(catalog_id="SYNTH-CAT-01", version="2026.1-synth",
                           approved_by="SYNTHETIC-REVIEWER-1", source="config/catalogs/SYNTHETIC.json")
    meas = MeasurementConfig(config_version="MEAS-K6", approved_by="SYNTHETIC-REVIEWER-1",
                             min_wall_mm=1.0, error_budget_mm=0.2, roi_padding_mm=15.0)
    pr = ProstheticTarget(site_fdi=46, ideal_platform_lps=(0.7, 0.0, P.CREST_Z), ideal_axis_lps=(0.0, 0.0, -1.0),
                          buccolingual_dir_lps=(1.0, 0.0, 0.0), prosthetic_space_mm=9.5)
    grid = SearchGridConfig(apical_offsets_mm=(0.0,), buccolingual_offsets_mm=(-1.0, 0.0, 1.0),
                            mesiodistal_offsets_mm=(0.0,), tilt_angles_deg=(0.0, 5.0),
                            tilt_azimuths_deg=(0.0, 180.0), max_candidates=100,
                            catalog_subset_refs=("SYNTH-3.0x10.0",))
    inp = PlannerInput(case_ref="IVN-SYNTH-K6", volume=vol, masks=AnatomyMasks(bone=bone, mandibular_canal=canal),
                       prosthetic=pr, catalog=load_catalog(ROOT / "config" / "catalogs" / "SYNTHETIC.json"),
                       catalog_meta=meta, config=PlannerConfig(search_grid=grid, measurement=meas))
    cfg = RefineConfig(slack_terms=(SlackTerm("min_bone_wall_mm", 0.0), SlackTerm("clearance_canal_mm", 1.0)),
                       max_abs_offset_mm=(1.5, 1.5, 1.5), max_tilt_deg=10.0, max_evaluations=150,
                       max_total_evaluations=600, initial_step_mm=0.5, initial_step_deg=2.0,
                       min_step_mm=0.01, min_step_deg=0.05, forbidden_true_flags=("collision_canal",))
    t0 = time.perf_counter()
    cands = plan_with_diagnostics(inp).candidates
    t_grid = time.perf_counter() - t0
    seeds = select_seed_candidates(cands, cfg, 2)
    t1 = time.perf_counter()
    res = refine_candidates(inp, seeds, cfg)
    t_ref = time.perf_counter() - t1
    keys = ("min_bone_wall_mm", "clearance_canal_mm", "prosthetic_angle_deg", "platform_offset_mm")
    print(f"grid: {len(cands)} ung vien, {t_grid:.2f} s; refine: {len(seeds)} seed, {t_ref:.2f} s, "
          f"{res.provenance['total_evaluations']} danh gia")
    print("seed_id | " + " | ".join(keys) + " | slack")
    by = {c.id: c for c in cands}
    for r in res.reports:
        c0 = by[r.seed_id]
        print(f"{r.seed_id} [{r.status}] " + " ".join(f"{k}={c0.metrics[k]:.3f}" for k in keys)
              + f" slack={r.slack_before:.3f}")
        if r.refined_id:
            c1 = [c for c in res.refined if c.id == r.refined_id][0]
            print(f"  -> refined " + " ".join(f"{k}={c1.metrics[k]:.3f}" for k in keys)
                  + f" slack={r.slack_after:.3f} q={tuple(round(v, 3) for v in r.q_after)} evals={r.evaluations}")


if __name__ == "__main__":
    main()

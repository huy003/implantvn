VERDICT: FAIL

# AUDIT-V256R2 · Independent Adversarial Re-Audit Round 2 (`5d0bd68..7c6e710`)

**Block merge of `7c6e710`.** Diff `5d0bd68..7c6e710` cleanly closes **S-2a (P0)**, **PN-1 (P1)**, and **PN-2 (P1)** from `AUDIT_V256R.md`, plus the 5-tier/3D-bridged S-2b case, `[0,20]`/`[-20,0]` PN-4 cases, and slope `3/7` PN-6 case. However, independent adversarial testing exposes **1 P0** (`sinus.py` S-2b regression verified on **real `real_upper`** & atrophic sinus-lift anatomy), **1 P1** (`pano.py` PN-4), and **1 P2** (`pano.py` PN-6 regression), reproduced identically on `.venv` 3.14.6 and `PythonSlicer` 3.9.10 (`ivn.__file__` inside `AUDIT-V256R2`).

## Open / Regressed Findings (1 P0 · 1 P1 · 1 P2)
- **P0 S-2b (regression in `7c6e710`) · `ivn/sinus.py:590–677, 714–731` (`first_tier_pool` actively rejects the true maxillary sinus and selects the inferior ORAL CAVITY on real `real_upper` & atrophic sinus-lift anatomy).** Bottom-cap stripping only drops lower-jaw bone when `bz_min <= z0 + 2.5*max_sp` AND `t_alv >= t_cap` (`ocnt >= b_cnt`). Whenever mandibular bone/crowns enter the ROI without meeting those thresholds, `alveolar_bone` retains the mandible, so `first_tier_pool` (`lines 714–731`) misclassifies the **maxillary alveolar floor** as a "sinus roof" and eliminates the true maxillary sinus even when it is **2.4×–4.6× larger**:
  - **Real `real_upper` (`PythonSlicer` 3.9.10):** `ROI = crest + [-12..12, -12..12, -18..18]` selects the maxillary sinus (**`74,719` vox, `dz = +13.709 mm`**); extending the ROI bottom to `z_lo = -25 mm` or `-35 mm` (capturing opposing lower arch) discards the 74,719-vox sinus and selects the **16,100-vox oral cavity (`dz = -9.091 mm` BELOW the maxillary crest)**.
  - **Atrophic sinus-lift synthetic (`2.0 mm` maxillary floor vs `4.0 mm` lower bone touching `z0`, `2.4×` larger truncated sinus):** selects oral cavity (**`mean_z = 7.25 mm`, `truncated_sinus = False`** instead of sinus `15.5 mm, True`); `RBH` fails at maxillary crest (`z=9.5/10.5`, `SinusError`) and reports bogus `rbh=4.00, floor_z=4.75, trunc=False` at `z=3.0`.
  - **Lower bone `2.0 mm` above `z0` (`bz_min = 2.0 > 1.25`, thicker `3.5 mm` maxillary floor, truncated sinus):** selects oral cavity (**`mean_z = 6.75 mm`, `truncated_sinus = False`** instead of sinus `16.25 mm, True`).
- **P1 PN-4 · `ivn/pano.py:2125–2175` (Z-translation invariance still breaks on symmetric volume & tighter-Z FOV).**
  - `is_dedicated_world_window` (`lines 2125–2145`) falsely triggers on symmetric 81-slice `vol Z ∈ [-15, 25]` (`vol_z_mid = 5.0`), `arch_z = 5.0`, standard window `cfg = [-10, 20]` (`cfg_mid = 5.0`) even though 100% of `arch_relative` `[-5, 25]` is inside FOV: `Z=0` uses `world_lps` while `+1000 Z` uses `arch_relative` (**`5.000000 GV` shift**).
  - Tighter-Z `vol Z ∈ [-15, 22]`, `arch_z = 13.0`, `cfg = [-10, 20]` (`rel_in_fov_frac = 0.633 < 0.65`): `Z=0` succeeds in `world_lps` while pure `+1000 Z` crashes with `PanoError` (outside FOV).
- **P2 PN-6 (regression in `7c6e710`) · `ivn/pano.py:931–935` (steep negative-slope far rays shift 109/110 pixels by 1 px → `None`).** `minor = np.trunc(base + delta + eps_dir)` with `eps_dir = -1e-11` for `delta < 0` disagrees with near-branch `base + int(delta)` whenever `base > 0` and `delta < 0` (`trunc(60 - 0.4) = 59 ≠ 60`, `trunc(60 - 1 - 1e-11) = 58 ≠ 59`). On steep slope `-1/5` from `(60, 10)` to `(38, 120)` vs `(60 - 2e8, 10 + 1e9)`, **109/110 pixels shift by 1 px** and `scan_arch_median` drops **`(49.0, 65.0) → None`**.

## Standalone Repro (Identical on `.venv` 3.14.6 & `PythonSlicer` 3.9.10)
```python
import numpy as np, ivn
from pathlib import Path
from ivn import sinus as s, pano as p
from ivn.geom.dicom_io import Volume
assert Path(ivn.__file__).resolve() == Path.cwd() / "ivn/__init__.py" and Path.cwd().name == "AUDIT-V256R2"
vol = lambda d, A: Volume(d, A, tuple(np.linalg.norm(A[:3,:3], axis=0)), "r2")
A = np.diag([.5,.5,.5,1.])
da = np.full((56,48,48), 100, np.int16)
da[2:10,6:42,6:42], da[10:20,6:42,6:42], da[20:24,6:42,6:42], da[24:,6:42,6:42] = 850, -900, 850, -950
ga = s.segment_sinus_roi(vol(da,A), ((4,4,1),(19,19,24)), bone_threshold=500., air_threshold=-500.)
db = np.full((56,48,48), 100, np.int16)
db[4:8,6:42,6:42], db[8:20,6:42,6:42], db[20:27,6:42,6:42], db[27:,6:42,6:42] = 850, -900, 850, -950
gb = s.segment_sinus_roi(vol(db,A), ((4,4,0),(19,19,24)), bone_threshold=500., air_threshold=-500.)
print("P0-S2b", round(float(np.nonzero(ga.air_mask)[0].mean()*.5),2), ga.provenance["truncated_sinus"],
      round(float(np.nonzero(gb.air_mask)[0].mean()*.5),2), gb.provenance["truncated_sinus"])
C4 = p.PanoConfig(3,201,.5,.5,10.,.5,-10.,20.,"mip",5,.6,1.6,1.5,10.)
A4 = A.copy(); A4[:3,3] = [-32,-32,-15]; A4s = A4.copy(); A4s[2,3] += 1000.
q = np.linspace(-2.,2.,11); d81 = np.broadcast_to((.5*np.arange(81,dtype=np.float32)-15)[:,None,None],(81,129,129)).copy()
c5 = np.c_[22*np.sin(q),-22*np.cos(q),np.full_like(q,5.)]
im0 = p.render_panoramic(vol(d81,A4), p.fit_arch_curve(c5,config=C4,volume=vol(d81,A4)), config=C4)
im1 = p.render_panoramic(vol(d81,A4s), p.fit_arch_curve(c5+[0,0,1000.],config=C4,volume=vol(d81,A4s)), config=C4)
d75 = d81[:75]; c13 = np.c_[22*np.sin(q),-22*np.cos(q),np.full_like(q,13.)]
p.render_panoramic(vol(d75,A4), p.fit_arch_curve(c13,config=C4,volume=vol(d75,A4)), config=C4)
try: p.render_panoramic(vol(d75,A4s), p.fit_arch_curve(c13+[0,0,1000.],config=C4,volume=vol(d75,A4s)), config=C4); eb = "OK"
except p.PanoError: eb = "PanoError"
print("P1-PN4", im0.provenance["z_window_mode"], im1.provenance["z_window_mode"], round(float(np.max(np.abs(im0.image-im1.image))),4), eb)
I = np.zeros((120,120), np.int16)
for yv in range(10,120): I[yv, 60+int((yv-10)*(-22.)/110.)] = 1600 if ((yv-10)%5==0 and yv>10) else 900
print("P2-PN6", p.scan_arch_median(I,(60,10),(38,120)), p.scan_arch_median(I,(60,10),(60-200000000,10+1000000000)))
# Output: P0-S2b 7.25 False 6.75 False | P1-PN4 world_lps arch_relative 5.0 PanoError | P2-PN6 (49.0, 65.0) None
```

## Verified Closures, Real BlueSky Bundles & Gates
- **Closed from `AUDIT_V256R.md`:**
  - **S-2a (CLOSED):** `_SEG_AIR_META_CACHE` removed (0 caches in `sinus.py`); stateless `bone_med > 50` + `-400 HU` passes `real_upper` across `SE(3)+100Z`, 1-vox edit, and 36 calls (`trunc=True, prot(L=2.0)=None` for all 3), synthetic `-950/-450 (bone=350)`, `PV -998`, `bone=180 (-950/-700)`, and keeps `-350` enclosed soft tissue `trunc=False`.
  - **S-2b verbatim cases (PASS):** 5-tier no-mandible (`mean_z=16.25, trunc=True, rbh=4.50`), 5-tier + 3D bridge (`mean_z=16.25, trunc=True`), 5-tier `SE(3) (14,8,12)+(600,-400,800)` (`mean_z_rel=+3.00`), `real_upper` `oral_dz=+11.454 mm`, `tall_dz(+28)=+19.272 mm`. (Still fails on `real_upper z_lo=-25/-35` & atrophic/offset mandible above.)
  - **PN-1 (CLOSED):** `_CAUSTIC_MIN_JACOBIAN=0.05`; `R=12` & `real_lower` slab `16 mm` give `caustic_clamped=False, masked=0`; horseshoe `r_min=9.247 > 8.0` gives 1 band for all non-straddling off-center spheres (`x=0.85/0.90/1.00, r=0.8`); V-arch 87-pos sweep has `0` multi-band splits (`y=-16.0 → 1 band [78..85]`, col 41 `J_num=0.068156 >= 0.05`).
  - **PN-2 (CLOSED):** `_MAX_POSTERIOR_CHORD_TILT_SIN=0.35` passes all 7 poses (`yaw -90/-85/-22/+22/+85/+90`, `Euler(17,35,45)+(600,0,800)`) on `real_lower` (`max_mid_err=2.84e-14`), `real_upper` (`2.40e-07`), and `q∈[-1.8,2.0]` (`mid=41.8014`), plus strong Euler `(30,30,60)/(40,-35,75)/(45,45,45)` with exact FDI. (Minor note: extreme unilateral `q∈[-0.8,2.0]`, tilt `24.3°` still exceeds `0.35` at `yaw=+85/+90°`.)
  - **PN-4 partial / PN-6 partial:** `[0,20]` `z=5`, `[-20,0]` `z=10`, `tight[-10,20]` `z=10 vol[-15,25]`, and `real_lower`/`real_upper` `+1000 Z` all give `0.000000 GV`; slope `3/7` matches `(61.5, 14.5)`.
- **Tests & Gates (`resource_guard.py`, no GUI):** `pytest -q -n 1 tests/test_v2_56_sinus_and_pano_p0_p1.py tests/test_sinus_extra.py tests/test_pano_extra.py` → **`39 passed in 26.74s`**; `AST_39_OK 3`; `check_portability.py` → `0 violations`; `check_windows_readiness.py ivn slicer scripts` → `257 files, 0 findings`; `check_wp_gate.py --wp V2-56 --base main` → `OK`; `git merge-tree --write-tree main HEAD` → clean tree `1f768b96d1c4d3b9935d303c12c3c4b9656bb9fb`.

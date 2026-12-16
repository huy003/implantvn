VERDICT: FAIL

# AUDIT-V256R · Independent Adversarial Re-Audit of V2-56 (`a1a7519..3db23b9`)

**Block merge of `3db23b9`.** Diff `a1a7519..3db23b9` (`ivn/sinus.py`, `ivn/pano.py`, `tests/test_v2_56_sinus_and_pano_p0_p1.py`, `V2-56_DONE.md`) closes all verbatim counterexamples from `AUDIT_V256.md` (6 items fully closed: **S-1, S-3, S-4, S-5, PN-3, PN-5**), but independent edge & real-CBCT testing exposes **2 P0** (1 incomplete safety fix + 1 new regression in `sinus.py`), **3 P1** (`pano.py`), and **1 P2** (`pano.py`), verified identically on `.venv` 3.14.6 and `PythonSlicer` 3.9.10 (`ivn.__file__` inside `AUDIT-V256R`).

## Open P0 Findings (Blocking)
- **P0 S-2a · `ivn/sinus.py:258–311, 364–393, 1283–1288` (`truncated_sinus` silently flips `True → False` → false-safe `0.0 mm` via `LabelMap`).** `3db23b9` masks the broken `LabelMap` path with a 32-entry process-local global LRU cache (`_SEG_AIR_META_CACHE`) plus a hardcoded `air_hi < -500 and bone_lo > 200` fallback, while `bone_lo = float(bone_vals.min()); if not (air_hi < bone_lo): return base_fov` still aborts whenever an anatomical bone mask contains any partial-volume air voxel. On real **`real_upper`** (`maxilla_skull` `min HU = -998.0 < air_hi = -400.0`), without touching private APIs, **all three** normal paths miss the cache and flip `truncated_sinus: True → False` with **`implant_sinus_protrusion_mm(L=2.0) = 0.0 mm`**: (1) pure `SE(3) +100 Z` shift, (2) 1-voxel interior mask edit, (3) 33 normal `segment_sinus_roi` calls (or reloaded `LabelMap` / `decision/adapter.py:666`). Same on synthetic `-400`-threshold (`-950/-450`, `bone=350`) and low-bone (`bone=180`, `-950/-700`) phantoms.
- **P0 S-2b (new regression) · `ivn/sinus.py:665–691` (`top_floor_z` discards the true maxillary sinus beneath a bony roof).** Selecting only air above `top_floor_z` (highest bone below any `sup_pool` air) assumes no bone exists above the sinus. In normal maxillary anatomy (no mandible): oral cavity `z=0..7.5`, alveolar floor `z=8..12`, large truncated maxillary sinus `z=12.5..20.0` (19,656 vox, `i_max` truncated), bony roof `z=20.5..21.5`, smaller enclosed roof/ethmoid air `z=22..24.5` (5,766 vox). `3db23b9` locks `top_floor_z` onto the **sinus roof**, discards the entire maxillary sinus, picks the smaller roof air (`mean_z = 23.25 mm`, `truncated_sinus = False`), and fails `residual_bone_height` (`SinusError`).

## Open P1 & P2 Findings
- **P1 PN-2 · `ivn/pano.py:679, 1209` (`yaw = ±90°` / `-85°` crashes on real & asymmetric arches).** `if float(a_init[1]) > 1e-6` (and `_validate_arch_curve:679` `> 1e-3`) only passes `±90°` on symmetric arches (`a_init[0] == 0`). For every arch with nonzero posterior chord tilt `a_init[0]`, one of `+90°` or `-90°` mathematically guarantees `a_init'[1] > 1e-6` and raises `PanoError`. On real bundles: **`real_lower`** (`a_init=[+0.02372,-0.99972]`, tilt `+1.36°`) crashes at `yaw=+90°`; **`real_upper`** (`a_init=[-0.09533,-0.99545]`, tilt `-5.47°`) crashes at **`yaw=-90°` and `yaw=-85°`**.
- **P1 PN-1 · `ivn/pano.py:144, 2170–2206` (non-caustic medial-axis ghosting + false clamping on normal arches).** (a) Voronoi ownership is gated on `caustic_regime` (`half_slab >= r_min`), so a narrow horseshoe (`R_ant=10.5`, posterior `x=±5.5`, `r_min=9.247 > 8.0 mm`) skips `arch_tree` and double-samples an off-center sphere `(1, 20, 0)` into **2 ghost bands** (`cols [1..3]` & `[153..155]`). (b) Raising `_CAUSTIC_MIN_JACOBIAN` to `0.45` falsely triggers `caustic_clamped=True` on non-caustic arches (`r_min > half_slab = 8.0`): **`real_lower`** (`r_min=12.857`) loses `610` valid lingual samples at default `16 mm` slab (`R=12` loses `1,060`).
- **P1 PN-4 · `ivn/pano.py:2107–2126` (Z-translation invariance breaks at `z_min == 0` and tight-Z FOV).** Line `2107` uses strict `z_min < 0 < z_max` while line `2120` uses `<=`, shifting `[0, 20]` at `z=5` from `world_lps` to `arch_relative` (**`5.000000 GV`** diff under `+1000 Z`). For `arch_z=10`, `vol Z ∈ [-15, 25]`, `cfg=[-10, 20]`, base succeeds (`world_lps`) while `+1000 Z` crashes with `PanoError` (outside FOV).
- **P2 PN-6 · `ivn/pano.py:900–926` (non-integer clip rounds slope).** Slope `3/7` from `(100, 31)` to `(-40, -29)` vs `(-1399999900, -599999969)` rounds border hit `(27.667, 0) → (28, 0)` before integer scanline (`31/72 ≠ 3/7`), shifting 10/72 pixels and `scan_arch_median`: `(61.5, 14.5) → (63.5, 15.0)`.

## Standalone Repro (Identical on `.venv` 3.14.6 & `PythonSlicer` 3.9.10)
```python
import math, numpy as np, ivn
from pathlib import Path
from scipy.spatial.transform import Rotation
from ivn import sinus as s, pano as p
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap as LM
assert Path(ivn.__file__).resolve() == Path.cwd() / "ivn/__init__.py" and Path.cwd().name == "AUDIT-V256R"
vol = lambda d, A: Volume(d, A, tuple(np.linalg.norm(A[:3,:3], axis=0)), "audit_r")
A, Z = np.diag([.5,.5,.5,1.]), (0.,0.,1.)
d = np.full((48,48,48), 100, np.int16)
d[:16,6:42,6:42], d[16:25,6:42,6:42], d[25:33,6:42,6:42], d[33:,6:42,6:42] = -900, 350, -950, -450
g = s.segment_sinus_roi(vol(d,A), ((4,4,1),(19,19,16)), bone_threshold=300., air_threshold=-400.)
Am = A.copy(); Am[2,3] += 100.
r = s.residual_bone_height(LM(g.bone_mask,Am), LM(g.air_mask,Am), vol(d,Am), site_lps=(12,12,107), axis_lps=Z, error_budget_mm=.5)
print("P0-S2a", g.provenance["truncated_sinus"], r.provenance["truncated_sinus"], s.implant_sinus_protrusion_mm(r,(12,12,108),Z,3.))
d2 = np.full((52,48,48), 100, np.int16)
d2[:16,6:42,6:42], d2[16:25,6:42,6:42], d2[25:41,6:42,6:48] = -900, 850, -950
d2[41:44,6:42,6:42], d2[44:50,6:42,6:42] = 850, -900
g2 = s.segment_sinus_roi(vol(d2,A), ((4,4,1),(19,19,25)), bone_threshold=500., air_threshold=-500.)
print("P0-S2b", round(float(np.nonzero(g2.air_mask)[0].mean()*.5), 2), g2.provenance["truncated_sinus"])
C = p.PanoConfig(3,200,.5,.5,16.,.5,-1.,1.,"mip",5,.6,1.6,1.5,10.)
qa = np.linspace(-1.8, 2.0, 11); cpa = np.c_[22*np.sin(qa), -22*np.cos(qa), 0*qa]
try: p.fit_arch_curve(cpa @ Rotation.from_euler("z", 90, degrees=True).as_matrix().T, config=C); e_pn2 = "OK"
except p.PanoError: e_pn2 = "PanoError"
print("P1-PN2", e_pn2)
tt = np.linspace(-math.pi, 0., 7)
H = np.vstack([[[-5.5,22,0],[-8.5,11,0]], np.c_[10.5*np.cos(tt), 10.5*np.sin(tt), 0*tt], [[8.5,11,0],[5.5,22,0]]])
ah = p.fit_arch_curve(H, config=C); Ap = A.copy(); Ap[:3,3] = [-34,-34,-2]
k,j,i = np.ogrid[:9,:137,:137]
im = p.render_panoramic(vol(np.where((.5*i-35)**2+(.5*j-54)**2+(.5*k-2)**2<=.8**2,2000,0).astype(np.int16),Ap), ah, config=C)
print("P1-PN1", round(ah.min_curvature_radius_mm,3), np.flatnonzero(im.image[2]>500).tolist())
C4 = p.PanoConfig(3,201,.5,.5,10.,.5,0.,20.,"mip",5,.6,1.6,1.5,10.)
A4 = A.copy(); A4[:3,3] = [-32,-32,-15]; d4 = np.broadcast_to((.5*np.arange(91,dtype=np.float32)-15)[:,None,None],(91,129,129)).copy()
q = np.linspace(-2.,2.,11); c4 = np.c_[22*np.sin(q),-22*np.cos(q),np.full_like(q,5.)]
im0 = p.render_panoramic(vol(d4,A4), p.fit_arch_curve(c4,config=C4,volume=vol(d4,A4)), config=C4)
A4s = A4.copy(); A4s[2,3] += 1000.
im1 = p.render_panoramic(vol(d4,A4s), p.fit_arch_curve(c4+[0,0,1000.],config=C4,volume=vol(d4,A4s)), config=C4)
print("P1-PN4", im0.provenance["z_window_mode"], im1.provenance["z_window_mode"], round(float(np.max(np.abs(im0.image-im1.image))),4))
# Output: P0-S2a True False 0.0 | P0-S2b 23.25 False | P1-PN2 PanoError | P1-PN1 9.247 [1,2,3,153,154,155] | P1-PN4 world_lps arch_relative 5.0
```

## Closed Verbatim Checks, Real Bundles & Gates
- **Closed from `AUDIT_V256.md`:** **S-1** (`0.5°/1.0°/2.5° → None`, `5.0° → SinusError`, 3D UB `11.7`); **S-2 verbatim** (`-950/-700` 6 SO(3) poses `True`, 2-plate `mean_z=14.25`); **PN-1 verbatim** (`V-arch y=-16/-17.2/-11.5 → 0/1/0` bands, col 41 `mip_y=-17.4347`, `J_num=0.4605 >= 0.05`, analytic `J` err `1.20e-10`); **PN-2 verbatim** (`Euler(17,35,45)°+(600,0,800)` & symmetric `±90°` exact `[16..11,21..26]`, `mid=44.001804`); **S-3** (`rd==R+rho` UB `6.098076`/`8.366025`, `Δ ≤ 1.78e-15`); **S-4** (`disc=0.100000`, `UNKNOWN`); **PN-3** (`du=dv=0.500000`); **PN-4 verbatim** (`z=5 +1000 Z`: `0.000000 GV`); **PN-5** (`38°` MIP & median `[0,-12,0]`); **S-5** (`det=0.12499999999999992`, `min_vox=2`, island kept); **PN-6 verbatim** (`(57.0, 31.0)`).
- **Real BlueSky (`PythonSlicer` 3.9.10, `resource_guard.py`, no GUI):** `real_lower` (`61×166, mid=46.073697`) & `real_upper` (`61×176, mid=46.451649`): `tz+1000` `max_gv_diff=0.000000 GV` (`fov_clip 0→0`, `1589→1589`), `yaw ±22°` & `Euler(17,35,45)°+(600,0,800)` preserve FDI; `real_upper` sinus `oral_dz=+11.454 mm`, `rbh=4.900 UNKNOWN`, `prot(tilt 2.5°)=None`, `SE(3)` UB `3.256217784` (`Δ=4.44e-16`), cached `LabelMap trunc=True` — **but** fails S-2a uncached/SE(3)/1-vox edit (`trunc=False, prot=0.0`), PN-2 `real_lower yaw+90°` & `real_upper yaw-90°/-85°` (`PanoError`), and PN-1 `real_lower` 16 mm slab (`caustic_clamped=True, 610 masked`).
- **Tests & Gates:** `pytest -q -n 1` (5 targeted files) → **`69 passed in 34.21s`**; `AST_39_OK 3`; `check_portability.py` → `0 violations`; `check_windows_readiness.py ivn slicer scripts` → `257 files, 0 findings`; `check_wp_gate.py --wp V2-56 --base main` → `OK`; `git merge-tree --write-tree main HEAD` → clean tree `6d138c5a2cff151fda220cbe5e301e703c647f5f`.

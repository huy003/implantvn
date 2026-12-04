# I006 DONE — WP A2-03 (phantom xoang + contract WP-04bc)
- Branch: `wp/A2-03` | Model/Role: `pro`/Carbon | Verification: `synthetic/contract-stub`
- Files: `ivn/geom/phantom_sinus.py`, `ivn/sinus.py` (stub only), `tests/contracts/test_wp04b_sinus.py`
- Contract: RBH đo strictly từ `bone_mask` (crest -> bony sinus floor, `CBCT_LPS` mm), không đo biên air; fail closed (`SinusError`), không ngưỡng mặc định.
| Parameter (`CBCT_LPS` mm) | Value | Notes |
|---|---|---|
| `CREST_Z` / `SINUS_FLOOR_Z` / `GT_RBH_MM` | `5.0` / `10.0` / `5.0` mm | Curved floor `10 + 0.05x^2 + 0.02y^2`; `(4,0)=5.80` mm |
| `mucosa_thickness_mm` | `0.0` / `4.0` mm | `MUCOSA=80`, `AIR=-1000`, `BONE=1200`, `BG=0` (`noise_sd=25`) |
| `spacing` / `ROI_LPS` | `(0.30, 0.25, 0.40)` / `(-10,-10,2)..(10,10,23)` | `site=(0,0,5)`, `axis=(0,0,1)`, `tol=0.40` (`THAM_SO_MO`) |
- Command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A2-03 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Result: `91 passed, 9 xfailed in 3.39s` (`6/6` phantom+signature passed, `9/9` A2-04 contract `xfailed` strict; 0 failed, 0 xpassed)
TIẾP: Neon thực hiện I006R kiểm chéo wp/A2-03, sau đó Lead duyệt trước khi mở A2-04

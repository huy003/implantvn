# A2-04 DONE — Implement ivn/sinus.py (ROI segmentation & RBH)
- Branch: `wp/A2-04` | Models: Step 1 `pro`/Carbon (`0dc0c82`) + Step 2 `inherit`/Neon XHigh | Verification: `synthetic/analytic-unit` (chưa chạy Windows/ca thật)
- Files: `ivn/sinus.py`, `tests/test_sinus_extra.py`, `tests/contracts/test_wp04b_sinus.py` (chỉ gỡ `XFAIL_A2_04`), `outputs/agent_mailbox/to_claude/A2-04_DONE.md`
- Impl: lưới qua `ivn.geom.grid` (`LabelMap`/`assert_affine_matches`/`validate_voxel_affine`, bọc `GeometryError->SinusError`); crop ROI + tia O(N) (16 GB RAM); RBH strictly qua `bone_mask`, kiểm gặp xoang sau đáy xương; không ngưỡng mặc định; Py3.9+ & numpy 1.26+.
| Trường hợp (phantom synthetic, spacing 0.30×0.25×0.40 mm) | GT (mm) | Đo được (mm) | Sai số (mm) |
|---|---|---|---|
| Center `(0,0)` 0°, `mucosa=0.0` / `mucosa=4.0` | 5.000 | 4.800 / 4.800 | -0.200 / -0.200 |
| Off-center `(4,0)` 0°, `mucosa=0.0` / `mucosa=4.0` | 5.800 | 5.600 / 5.600 | -0.200 / -0.200 |
| Oblique 15° `(0,0)`, `mucosa=0.0` / `mucosa=4.0` | 5.273 | 4.982 / 4.982 | -0.291 / -0.291 |
| Flipped `row_dir=(-1,0,0)` center 0° / oblique 15° | 5.000 / 5.273 | 4.800 / 4.969 | -0.200 / -0.304 |
- Recall phân đoạn (cả 3 phantom): `bone=100.0%`, `air=100.0%`, `0` voxel niêm mạc/nền lọt vào mask.
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A2-04 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest: `638 passed, 44 xfailed, 7 warnings in 8.36s` (19/19 `test_wp04b_sinus.py` + 16/16 `test_sinus_extra.py` pass, 0 xfail xoang; 44 xfail thuộc `test_wp07_reg.py`).
- Portability & AST: `scripts/check_portability.py ivn/sinus.py` exit 0 (`OK: 0 portability violations found.`); `ast.parse(..., feature_version=(3, 9))` OK.
TIẾP: Lead review từng dòng wp/A2-04

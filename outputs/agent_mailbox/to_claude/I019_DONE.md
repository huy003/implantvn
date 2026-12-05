# I019 DONE — WP A7-03 Contract Adapter (đã sửa đủ I019R)
- Branch: `wp/A7-03` | Model/Role: `pro` / Carbon | Mức kiểm chứng: **synthetic/contract-stub** (không ca thật)
- Files: `ivn/decision/adapter.py` (stub + docstring), `tests/contracts/test_de03_adapter.py` (3 pass, 8 xfail strict), `outputs/agent_mailbox/to_claude/I019_DONE.md`
- I019R fixes: pose lệch+nghiêng 10° bất đối xứng (root y=+6.5/-8.0, offset 1.118 mm) chuẩn+lật & R16 off-center (4,0); chốt `cost_inputs` (`today_iso`, helper chưa-duyệt/hằng `ivn.cost`, cấm `approved=True`); siết `C-COL`/`C-CANAL`/`R16-PERF` qua `decide()` đủ objective; `sinus_lift_mm` theo `sinus_floor_point_lps` (gồm dưới mào); thêm `target_bone`/empty bone/missing key/`ideal_*=None`/`site_fdi` 32 răng/ghi chú metric hoãn.

| Phép đo synthetic (`CBCT_LPS`, `THAM_SO_MO`) | GT giải tích | Kỳ vọng / đo lõi (±1e-6 với adapter) | Sai số / ghi chú |
|---|---|---|---|
| R46 `clearance_canal_mm` / `clearance_root_mm` | 4.750 / 3.000 mm | 4.600 / 3.050 mm (asym+10°: root 1.501/1.473) | ≤0.40; lật ≤0.20 (chặn `-x,-y`) |
| R46 `min_ridge_width_mm` / `max_width_deficit_mm` | 4.000 / 3.000 mm | 4.200 / 2.800 mm (asym min_w 4.25/4.20) | ±0.200 mm (≤0.35); `gbr` `26M` VND |
| R46 `planned_graft_volume_mm3` (GBR) | 72.000 mm³ | 73.841 mm³ (flip: 71.059 mm³) | +2.56% (≤5%) |
| R16 RBH (`mucosa=4.0`) / `sinus_lift_mm` | 5.000 / 3.000 mm | 4.800 `(4,0: 5.600)` / 3.100 mm (subcrestal 3.100) | ≤0.40; KHÔNG `9.00` hay `L-rbh` |

- Portability & Py3.9 AST: `scripts/check_portability.py ivn/decision/adapter.py` -> `OK: 0 portability violations found.`; Py3.9 AST OK
- Test cmd: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A7-03 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest tests/contracts/test_de03_adapter.py -v` -> `3 passed, 8 xfailed`; `pytest -q` -> `871 passed, 67 xfailed in 43.04s`
TIẾP: Neon kiểm lại I019R trên wp/A7-03, sau đó Lead duyệt contract

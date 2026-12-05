# I019 DONE — WP A7-03 Contract Adapter (`ivn/decision/adapter.py`)
- Branch: `wp/A7-03` | Model/Role: `pro` / Carbon | Mức kiểm chứng: **synthetic/contract-stub** (không ca thật)
- Files: `ivn/decision/adapter.py` (stub + docstring), `tests/contracts/test_de03_adapter.py` (3 pass, 7 xfail strict), `outputs/agent_mailbox/to_claude/I019_DONE.md`
- Contract: `AdapterError`, `AdapterMeasurementConfig` (4 tham số bắt buộc `THAM_SO_MO`, Py3.9+), `build_candidate(...)` gọi thẳng `ivn.geom.geometry.*`, `ivn.sinus.residual_bone_height`, `ivn.knowledge.corrections.angle_deg`, `ivn.cost` (cấm tự cài lại); mask rỗng/ngoài FOV/lệch affine/ndarray trần -> `None` -> `decide()` loại; collision/interior -> `0.0` + `<0` -> `decide()` loại; thiếu `catalog_ref` -> `in_catalog=False`.

| Phép đo synthetic (`CBCT_LPS`, `THAM_SO_MO`) | GT giải tích | Kỳ vọng / đo lõi (±1e-6 với adapter) | Sai số / ghi chú |
|---|---|---|---|
| R46 `clearance_canal_mm` / `clearance_root_mm` | 4.750 / 3.000 mm | 4.600 / 3.050 mm (`eff`: 3.600 / 2.050) | -0.150 / +0.050 mm (≤0.40); flip Δ=0.0 |
| R46 `min_ridge_width_mm` / `max_width_deficit_mm` | 4.000 / 3.000 mm | 4.200 / 2.800 mm (`min_wall=1.5`) | ±0.200 mm (≤0.35); `gbr` cost `26M` VND |
| R46 `planned_graft_volume_mm3` (GBR) | 72.000 mm³ | 73.841 mm³ (flip: 71.059 mm³) | +2.56% (≤5%) |
| R16 `residual_bone_height_mm` (`mucosa=4.0` mm) | 5.000 mm | 4.800 mm (KHÔNG 9.000 mm tới khí) | -0.200 mm (≤0.40); `sinus_cav` safe/perf 0.9/0.0 |

- Portability & Py3.9 AST: `scripts/check_portability.py ivn/decision/adapter.py` -> `OK: 0 portability violations found.`; Py3.9 AST OK
- Test command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A7-03 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q` -> `871 passed, 66 xfailed in 50.44s` (`test_de03_adapter.py`: `3 passed, 7 xfailed`, 0 failed, 0 xpassed)
TIẾP: Neon thực hiện I019R kiểm chéo wp/A7-03, sau đó Lead duyệt contract

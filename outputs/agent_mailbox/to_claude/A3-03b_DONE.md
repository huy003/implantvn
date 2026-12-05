# A3-03b DONE — Độ bền registration khi landmark nhiễu (nhánh wp/A3-03b)
- File sửa: `ivn/reg.py`, `tests/contracts/test_wp07b_reg_robustness.py` (Step 1 `17bfbf8` Carbon; Step 2 chỉ gỡ xfail), `outputs/agent_mailbox/to_claude/A3-03b_DONE.md`. `RegistrationConfig` giữ nguyên 8 trường bắt buộc.
- Sửa `ivn/reg.py`: chỉ chặn tiền ICP lỗi bất khả hồi (`scale > 35%` chặn sai đơn vị 1000×/25.4×); ước lượng lại scale 8-DoF point-to-plane trên bề mặt dày đặc sau ICP sạch (bảo thủ về `lm_scale` khi ICP kém); LOO chuẩn hóa tỷ số ngoại lai (`>=7×RMS`, giảm `<=50%`); multi-start ICP dự phòng (LOO + xoay trục chính cung răng, zero eval leakage).
- Ghi chú χ₆ ở nhiễu 1.0 mm: ngay với oracle `T_final=T_gt`, RMS drift Kabsch có max 1.447 mm (đủ răng) / 1.574 mm (mất răng 6), nên `REG_CONFIG_1MM` giữ chặt `max_scale_deviation=0.02` và đặt `max_landmark_drift_mm=1.80` (`RegistrationConfig` không đổi).
| Nhiễu · Cấu hình (40 surf · 10 DICOM) | Trước: Gate · TRE≤0.5 · max TRE | Sau: Gate · TRE≤0.5 · max TRE | False pass |
|---|---|---|---:|
| 0.5 mm · SYNTH (surf / DICOM) | 40/40 · 40/40 · 0.007 / 10/10 · 10/10 · 0.017 | 40/40 · 40/40 · 0.007 / 10/10 · 10/10 · 0.017 | 0 |
| 1.0 mm · REG_CONFIG_1MM (surf / DICOM) | 29/40 · 32/40 · 1.160 / 8/10 · 8/10 · 1.160 | 40/40 (100%) · 40/40 · 0.007 / 10/10 (100%) · 10/10 · 0.017 | 0 |
| 1.0 mm · SYNTH (surf / DICOM) | 17/40 · 32/40 · 1.160 / 5/10 · 8/10 · 1.160 | 24/40 · 40/40 (100%) · 0.007 / 6/10 · 10/10 (100%) · 0.017 | 0 |
| 1.5 mm · SYNTH (surf / DICOM) | 5/40 · 21/40 · 2.339 / 2/10 · 5/10 · 2.339 | 7/40 · 40/40 (100%) · 0.007 / 2/10 · 10/10 (100%) · 0.017 | 0 |
| 1.5 mm · COARSE (surf / DICOM) | 35/40 · 40/40 · 0.007 / 9/10 · 10/10 · 0.016 | 40/40 · 40/40 (100%) · 0.007 / 10/10 · 10/10 (100%) · 0.017 | 0 |
- Lệnh kiểm: `PYTHONPATH=. ../../implantvn/.venv/bin/python -m pytest -q` · `pytest tests/contracts/test_wp07_reg.py tests/contracts/test_wp07b_reg_robustness.py tests/test_reg_extra.py -v` · `scripts/check_portability.py ivn/reg.py` (0 violations) · Python 3.9 AST OK.
- Pytest dòng cuối: `895 passed, 59 xfailed in 112.51s (0:01:52)` (103/103 test registration pass, 0 xfail reg; 59 xfail còn lại thuộc A5-03).
- Model tier: `pro` (Carbon Step 1) + `inherit`/Neon XHigh (Step 2) · Mức kiểm chứng: `synthetic/analytic-multi-seed` (chưa chạy trên máy trạm Windows / ca thật).
TIẾP: Lead review từng dòng wp/A3-03b

# I013 DONE — WP A3-03 (ivn/reg.py, nhánh wp/A3-03)
- File sửa: `ivn/reg.py`, `tests/test_reg_extra.py`, `tests/contracts/test_wp07_reg.py` (chỉ gỡ xfail), `outputs/agent_mailbox/to_claude/I013_DONE.md`. Dependency mới: không (chỉ `numpy` + `scipy`; Python 3.9+ / NumPy 1.26+).
- Thiết kế: Kabsch+LOO ngoài mẫu; cắt ROI `Volume` trước khi trích biên sub-voxel + gradient hiệp biến; không hardcode ngưỡng kim loại 3000 (`metal_gray_threshold` tùy chọn hoặc ước lượng bất biến dịch/co `a*I+b`); ICP point-to-plane 2 chiều pháp tuyến + IRLS; mọi transform qua `ivn.frames.assert_rigid`; zero eval leakage.
- Lệnh kiểm: `PYTHONPATH=. .venv/bin/python -m pytest -q` · `scripts/check_portability.py ivn/reg.py tests/test_reg_extra.py` (0 violations) · `ast.parse(..., feature_version=(3, 9))` OK.
- Pytest: `675 passed, 11 xfailed, 7 warnings in 25.94s` (55/55 `test_wp07_reg.py` + 21/21 `test_reg_extra.py` pass; 11 xfail còn lại thuộc `test_wp04b_sinus.py`).
| Kịch bản synthetic | Init TRE (mm) | Sai góc (°) | Sai tịnh tiến (mm) | Held-out TRE (mm) | Gate |
|---|---:|---:|---:|---:|:---:|
| Clean surface (seed=1) | 0.0520 | 0.0136 | 0.0039 | 0.0034 | PASS |
| Coarse surface (lm_sd=1.5) | 1.5639 | 0.0136 | 0.0039 | 0.0034 | PASS |
| Coarse DICOM (lm_sd=1.5) | 1.5639 | 0.0108 | 0.0075 | 0.0082 | PASS |
| Metal + mất răng DICOM | 1.1385 | 0.0165 | 0.0071 | 0.0135 | PASS |
| Inverted winding (lm_sd=1.5) | 1.6522 | 0.0122 | 0.0078 | 0.0043 | PASS |
- Model tier: `inherit` (Neon XHigh) · Mức kiểm chứng: `synthetic/analytic-unit` (chưa chạy trên ca thật / máy trạm Windows).
TIẾP: Carbon thực hiện I013R kiểm wp/A3-03, sau đó Lead review từng dòng

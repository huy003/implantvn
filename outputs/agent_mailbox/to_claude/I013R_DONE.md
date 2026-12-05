# I013R DONE — Carbon cross-review A3-03 / I013 (wp/A3-03)
- Verdict: **PASS** · Model tier: `pro` (Carbon role) · Commit reviewed: `a575002` · Mức kiểm chứng: `synthetic/analytic-unit` (chưa chạy ca thật / máy trạm Windows).
- Scope & diff: `git diff 1a56680...HEAD -- tests/contracts/test_wp07_reg.py` chỉ gỡ `_XFAIL_A3_03` và 19 decorator; 0 assertion/config bị nới; không sửa `ivn/frames.py`, `ivn/geom/`, `requirements.txt`, `THIRD_PARTY.md`.
- Frames & rigidity: thuần `CBCT_LPS` (mm), 0 hack `* -1` RAS↔LPS, mọi transform trả về đều qua `ivn.frames.assert_rigid` (kể cả khi fail gate; kiểm cả affine xoay xiên & đảo trục voxel).
- No hardcoded HU/clinical defaults: 8 trường `RegistrationConfig` bắt buộc; 0 hằng số `3000`; `metal_gray_threshold` tường minh hoặc auto-mode bất biến affine `a*I+b` (kiểm từ `1e-4*I+0.5` đến `2.5*I+5000`); các hằng nội bộ ICP/enamel đều là tham số giải thuật, không phải cổng chặn ẩn.
- Fail-closed gates & zero leakage: phản chiếu (`det=-1`), scale `1.15×`, sai đơn vị (`1000×`, `1/25.4`), thiếu răng, landmark thẳng hàng, fitness thấp, drift cao, RMS thấp+TRE cao, `require_heldout_tre=True` với `None` đều fail closed; `eval_landmarks_*` bỏ qua khi fit (bất biến tuyệt đối với nhiễu `+500 mm`) và trả `None` khi thiếu.
- Memory & portability: `_crop_volume_roi` chỉ cắt ROI `float32` (`136.2 MB` peak traced trên volume memmap `100.7M` voxel / `402.7 MB`); `ast.parse(..., feature_version=(3, 9))` OK, không API chỉ-NumPy 2/Py3.10+; `scripts/check_portability.py ivn/reg.py` thoát `0` (`0 violations`).
- Findings (0 chặn, 0 nên sửa, 3 ghi chú):
  - `ivn/reg.py:1156-1175,1207` — `_analyze_landmarks` đo `estimated_scale` trước LOO nên outlier đơn lẻ làm lệch scale vượt `max_scale_deviation` bị chặn sớm (an toàn fail-closed, hạn chế LOO với outlier lớn) — `ghi chú`.
  - `ivn/reg.py:593,597-610` — Auto-mode (`metal_gray_threshold=None`) dùng `median(hi_arr)` nên nếu ≥50% `fit_landmarks_cbct` nằm trực tiếp trên kim loại thì mức men dâng cao khiến ICP fail closed (`gate.passed=False`; truyền `metal_gray_threshold` tường minh thì PASS), và giả định tương phản ROI `> 1e-6` — `ghi chú`.
  - `ivn/reg.py:389-392` — Nếu tập landmark phẳng hoàn toàn (`sv[2] <= 1e-10*sv[0]`), `det_unc` chuẩn hóa `+1.0`; trường hợp `reflect=True` vẫn bị cổng `landmark_drift_mm`/`heldout_tre_mm` chặn (`gate.passed=False`) — `ghi chú`.
- Pytest cmd: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A3-03 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest last line: `675 passed, 11 xfailed, 7 warnings in 26.34s` (76/76 `test_wp07_reg.py` + `test_reg_extra.py` pass in `20.49s`; 11 xfail ngoài phạm vi thuộc `test_wp04b_sinus.py`).
TIẾP: Lead kiểm từng dòng wp/A3-03 (I013 + I013R PASS)

VERDICT: PASS

# AUDIT-V283R — Tái kiểm định đối kháng độc lập `V2-83 R2` (`712bce0`) · Gemini 4 Neon Extra

**`0 P0 · 0 P1 · 1 P2 · 2 P3`.** Tái kiểm định độc lập trên `team/AUDIT-V283 @ 712bce0` (không sửa code/test, không mở Slicer GUI, không merge/push; mọi lệnh Python/`pytest`/`PythonSlicer` chạy qua `resource_guard.py --kind python --wait`, `-q -n 1`). `ivn.__file__` và `ImplantVNLib.__file__` trỏ đúng `AUDIT-V283` trên cả `.venv` (`3.14.6`) và `PythonSlicer` (`3.9.10`).

## 1. Xác minh đóng 5 hạng mục `AUDIT-V283` (chạy trực tiếp trên cả `.venv 3.14.6` & `PythonSlicer 3.9.10`)
- **P1-1 (`ivn/reg_auto.py` — ĐÓNG 100%):**
  - 50 cung mất răng ngẫu nhiên `40–50 mm` (`seed=4242`, `SE(3) 1000 mm`) + 35 cung gốc `AUDIT-V283` (gồm Trial 27/42/43/49) + chùm nhỏ `0.35x`/`0.40x*CATALOG[:4,:6]` dưới `0.97x`/`1.03x`/`1.05x` đồng đều & dị hướng: **`0` ca lọt `ESTIMATED`** (`100%` trả `UNKNOWN` kèm `dual_scan_scale_mismatch`), giữ nguyên **`50/50`** và **`35/35`** ca chuẩn `1.000x` `ESTIMATED` (`rms < 1e-10`, `det=+1`).
  - Đòn tấn công mới (`1.028x`, `0.972x`, `0.96x`, `1.08x`, `aniso 1.028`, `aniso(1.08,0.93)`, `aniso(1.28,1,1)`, `shear 0.06` × sạch / nhiễu `0.03 mm` / `1–2` outlier, `k=5..9`, 25 vòng): **`0` ca lọt `ESTIMATED`** trên cả hai thông dịch; `n=12` bất biến hoán vị (`perm_diff=0.0`, `0.48s` / `1.17s`).
- **P1-2 (`ivn/reg_p2v.py` — ĐÓNG 100%):**
  - `60/60` phép thử mặt cầu (`1.0`/`0.5`/`(0.2,0.6,1.2)`) và trụ có nắp (`1.0`/`1.2`) kèm khối kim loại `+10000..+15000 GV` tách rời ở `r+2.2..3.2 mm` (`r_blob=1.2/2.5 mm`, `init=eye/rot35–40°`) dưới `robust_weight_mode="metal_tukey"`: **`0/60` lọt `ESTIMATED`** (`100%` `RegistrationError`) trên cả `.venv` & `PythonSlicer`; dải tối HU thực tế (`-1024..-5000 HU`) cũng chặn **`6/6`**.
  - Ca thật trên cả `.venv 3.14.6` & `PythonSlicer 3.9.10`: `real_lower` (`huber_obs=0.4822`, `metal_obs=0.4835`, `mf=0.0`) & `real_upper` (`huber_obs=0.4864`, `metal_obs=0.4290`, `mf=0.2125`) đều **`ESTIMATED` (`obs_ratio > 0.40`)**, JSON `allow_nan=False`.
- **P2-1 (`ivn/reg_p2v.py` — ĐÓNG 100%):** Khởi tạo lệch lớn (`tree_at_init=None`) dưới `SE(3) 1000 mm` + biến đổi cường độ affine `2.5*I-1024` làm mới `metal_tree` qua từng tầng tháp & sau hội tụ: **`TRE=0.0213 mm < 0.05 mm`**, **`mf=0.1647 == ref`**, `0 RuntimeWarning` trên cả `.venv` & `PythonSlicer`.
- **P3-1 (`reg_step.py`) & P3-2 (`V2-83_DONE.md` / `reg_p2v.py`) — ĐÓNG:** Chặn `bool`/`np.bool_`/`str`/`NaN`/`Inf`/`<0` ở `rms_mm`/`max_error_mm` và `matched_*_indices`; `np.bool_` trong `metrics` xuất JSON `allow_nan=False`; `0` chuỗi thương hiệu ortho cũ trong toàn bộ code, test và `V2-83_DONE.md` (trên `4d68d63..712bce0` chỉ có vết mô tả cũ trong `AUDIT_V283.md`); tái dùng `base_df` & `data_override=obs_roi`.
- **Tích hợp `#86 V2-84`:** `git merge-tree --write-tree main HEAD` (`main @ 9db8ba1`, `HEAD @ 712bce0`) sạch **`0` xung đột** (`4252227d`); chạy `pytest -q -n 1` trên cây gộp tạm (`test_v2_44` + `test_v2_27` + `test_v2_84`): **`198 passed, 2 skipped`**.

## 2. Pytest & 4 cổng tĩnh
- `pytest -q -n 1 --tb=short` (`tests/test_v2_83_dual_scan_markers_and_metal_artifact_resilience.py`, `tests/test_v2_70*.py`, `tests/test_v2_77*.py`): **`111 passed, 0 skipped, 0 failed`** (`324.34s`).
- 4 cổng tĩnh: `AST_39_OK 4`, `check_portability.py` (`0` vi phạm), `check_windows_readiness.py ivn slicer scripts` (`266` tệp, `0` phát hiện), `check_wp_gate.py --repo "$PWD" --wp V2-83 --base main` -> **`OK`**.

## 3. Ghi chú không chặn (`1 P2 · 2 P3`) & kết luận
- **P2-1 (`ivn/reg_p2v.py:793`):** `obs_roi = np.minimum(roi, obs_cap)` chỉ cắt trần dương; xung âm phi vật lý (`-10000 GV` trên nền `0..1000 GV`) có thể làm nghiêng gradient (`obs=0.0839/0.1402`), còn dải tối HU thực tế `-1024..-5000 HU` bị chặn `6/6`. Có thể kẹp 2 phía `np.clip` ở đợt củng cố sau.
- **P3-1 (`reg_step.py:1153`):** `float(raw)` trên `10**400` ném `OverflowError` thay vì `RegistrationError` (tương tự ghi chú `AUDIT_V284`). **P3-2 (`ivn/reg_auto.py:2902`):** `aff_aniso_dev <= 0.025` hơi chặt ở cấu hình tối thiểu `n=4` hoặc `Z=4 mm` khi nhiễu cao (`sigma=0.08..0.12 mm`, fail-closed `12–14/20`; `20/20` ở `0.04–0.05 mm`).
- **Kết luận:** Mức kiểm chứng: synthetic đối kháng + `real_lower`/`real_upper` trên `.venv 3.14.6` & `PythonSlicer 3.9.10` headless (không mở Slicer GUI, chưa kiểm thử Windows/lâm sàng). **VERDICT: PASS — đủ điều kiện merge `V2-83` (`0 P0 · 0 P1`).**

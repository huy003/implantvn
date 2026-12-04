# I004R DONE — Kiểm chéo A3-02 / I004 (Neon XHigh)
- Kết luận: **PASS** · Branch: `wp/A3-02` · Commit kiểm: `752289c` (`50a7bec...752289c`) · Model: `inherit` (Neon XHigh).
- Danh sách lỗi còn lại: **Không có** (0 chặn, 0 nên sửa, 0 ghi chú mở — toàn bộ lỗi vòng 1 & vòng 2 đã được sửa dứt điểm).
- Xác minh `ivn/geom/phantom_ios.py`: `T_gt` SE(3) (`assert_rigid`), `eval_landmarks` tách biệt (TRE `<1e-9` mm), cung răng bất đối xứng gương, 0 đỉnh giao cắt (`min r/rho=1.3059`, khe `1.09 mm`), mọi fit/eval landmark nằm mặt ngoài, GT→DICOM half-max RMS `0.072 mm` (voxel `[1275,3200]` RMS `0.237 mm`, max `0.420 mm`), `reflect`/`scale_factor`/`metal_artifact`/`invert_winding` giữ nguyên GT.
- Xác minh `tests/contracts/test_wp07_reg.py`: cheat Kabsch thuần và cổng `det`-only bị chặn 13/13; ca `landmark_noise_sd_mm=1.5` (Kabsch TRE `1.14–1.65 mm > 1.0`) buộc ICP thật trên cả surface & DICOM + `COARSE_INIT_REG_CONFIG` (`max_landmark_drift_mm=2.5`, `max_scale_deviation=0.08`) khả thi cho A3-03 và có assert bất biến `eval_landmarks` (`atol=1e-9`, `heldout_tre_mm is None`); 30 test cô lập mọi cổng (gồm RMS thấp/TRE cao) + đủ test `RegistrationError`.
- Xác minh `ivn/reg.py` & portability: giữ đúng stub (`NotImplementedError`), 8 ngưỡng `THAM_SO_MO` bắt buộc không default, chốt `estimated_scale = d_cbct/d_ios` + biên đối xứng, không hack `* -1` LPS↔RAS; cross-platform Win/Py3.10+ sạch (`pathlib`, không lib chỉ-Mac, không `datetime.UTC`).
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A3-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Kết quả pytest: `96 passed, 44 xfailed in 3.66s`
TIẾP: Lead kiểm và duyệt wp/A3-02 (I004 + I004R PASS) trước khi mở A3-03

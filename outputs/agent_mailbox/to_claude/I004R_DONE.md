# I004R DONE — Kiểm lại A3-02 / I004 sau commit `d23254a` (Neon XHigh)
- Kết luận: **CHANGES-REQUESTED** (còn 1 lỗi chặn mới phát sinh từ `d23254a`) · Branch: `wp/A3-02` · Model: `inherit` (Neon XHigh).
- Đã khắc phục sạch 3 lỗi chặn + 3 ghi chú vòng 1:
  - `phantom_ios.py`: 0 đỉnh giao cắt (`min r/rho=1.3059`, khe `1.09 mm`), mọi fit/eval landmark nằm ngoài tuyệt đối, GT→DICOM sạch half-max RMS `0.072 mm` (voxel `[1275,3200]` RMS `0.237 mm`, max `0.420 mm`), nhánh `buccal`/`occlusal` an toàn.
  - `test_wp07_reg.py`: cheat Kabsch thuần + cổng `det`-only bị chặn **13/13** (Kabsch TRE `1.14–1.65 mm > 1.0`, có test bỏ `eval_landmarks_*` kiểm `heldout_tre_mm is None`, 30 test cổng cô lập gồm RMS thấp/TRE cao, đủ test input/config lỗi).
  - `ivn/reg.py`: vẫn đúng stub (`NotImplementedError`), 8 ngưỡng `THAM_SO_MO` không default, chốt `estimated_scale = d_cbct/d_ios` + biên đối xứng; cross-platform Win/Py3.10+ sạch.
- `tests/contracts/test_wp07_reg.py:57,375-414,451-478` — Lỗi mới phát sinh: `COARSE_INIT_REG_CONFIG` nới `max_landmark_drift_mm=2.5` nhưng giữ nguyên `max_scale_deviation=0.02`, trong khi `landmark_noise_sd_mm=1.5` trên 6 điểm làm scale Umeyama (theo `ivn/reg.py:111-115,211`) lệch `2.55%` (`seed=1`: `s=1.0255`, `s_rms=1.0293`) và `4.00%` (`seed=8`: `s=0.9615`, `s_rms=0.9644`) > `0.02` → implementation A3-03 đúng hợp đồng không thể qua 3/4 test khởi tạo thô (`coarse[False/True]`, `invert_winding`) — chặn
- `tests/contracts/test_wp07_reg.py:375-414` — Có thể kiểm thêm bất biến `transform_ios_to_cbct` khi có/không truyền `eval_landmarks_*` trên ca khởi tạo thô (theo `ivn/reg.py:208-209`) để chặn cả cheat rò rỉ `eval` có điều kiện — ghi chú
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A3-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Kết quả pytest: `96 passed, 44 xfailed in 3.92s`
TIẾP: Carbon sửa `COARSE_INIT_REG_CONFIG` (`test_wp07_reg.py:57`, vd `max_scale_deviation=0.06` hoặc `0.08`, vẫn chặn mạnh `1.15×`), rồi Neon kiểm nhanh để chốt `PASS` trước khi Lead duyệt và mở A3-03.

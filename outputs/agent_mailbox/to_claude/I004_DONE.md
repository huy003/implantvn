# I004 DONE — WP A3-02 (Đã chốt sau I004R vòng 2)
- Branch: `wp/A3-02` · Role/Model: Carbon (`pro`) · Mức kiểm chứng: **synthetic/contract-stub** (không ca thật).
- File: `ivn/geom/phantom_ios.py`, `ivn/reg.py` (stub `NotImplementedError`), `tests/contracts/test_wp07_reg.py`.

| Tham số phantom / sửa lỗi I004R | Giá trị / kết quả kiểm chứng |
|---|---|
| Cung răng tách rời (12 răng) | `min r/rho` răng khác `1.306`, khe ≥`1.09 mm` (0 giao cắt); GT→DICOM half-max RMS `0.072` mm (max `0.341`), bbox `63.1×37.5×11.0` mm |
| Landmarks & `COARSE_INIT_REG_CONFIG` | `landmark_noise_sd_mm=1.5` mm (Kabsch TRE `1.14–1.65` mm); `COARSE_INIT_REG_CONFIG` đặt `max_landmark_drift_mm=2.5`, `max_scale_deviation=0.08` (chặn `1.15×`, `SYNTH_REG_CONFIG` giữ `0.02`) |
| Hợp đồng `reg.py` & kiểm bất biến | Chốt `s = d_cbct/d_ios`, kiểm bất biến `eval_landmarks` (`atol=1e-9`) trên ca khởi tạo thô, tách 44 xfail test độc lập mọi cổng & input lỗi |

- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A3-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Kết quả pytest: `96 passed, 44 xfailed` (11/11 phantom/config pass, 44/44 contract xfail strict, 0 failed, 0 xpassed).
TIẾP: Neon xác nhận PASS I004R trên `wp/A3-02`, sau đó Lead duyệt contract trước khi mở A3-03

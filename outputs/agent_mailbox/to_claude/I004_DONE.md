# I004 DONE — WP A3-02 (Đã sửa đủ 3 lỗi chặn từ I004R)
- Branch: `wp/A3-02` · Role/Model: Carbon (`pro`) · Mức kiểm chứng: **synthetic/contract-stub** (không ca thật).
- File sửa: `ivn/geom/phantom_ios.py`, `ivn/reg.py` (vẫn stub `NotImplementedError`), `tests/contracts/test_wp07_reg.py`.

| Tham số phantom / sửa lỗi I004R | Giá trị / kết quả kiểm chứng |
|---|---|
| Cung răng tách rời (12 răng) | `min r/rho` răng khác `1.306`, khe ≥`1.09 mm` (0 giao cắt); GT→DICOM half-max RMS `0.072` mm (max `0.341`), bbox `63.1×37.5×11.0` mm |
| Landmarks & `landmark_noise_sd_mm` | 6 fit + 4 eval (TRE `<1e-9` mm); với `landmark_noise_sd_mm=1.5` mm, Kabsch thuần TRE `1.14–1.65` mm (>1.0) buộc ICP thật |
| Hợp đồng `reg.py` & `evaluate_registration_gates` | Chốt `estimated_scale = d_cbct/d_ios` + biên đối xứng; tách 44 xfail test (gồm bỏ `eval_landmarks`, RMS thấp/TRE cao, đủ gate & input lỗi) |

- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A3-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Kết quả pytest: `96 passed, 44 xfailed` (11/11 phantom/config pass, 44/44 contract xfail strict, 0 failed, 0 xpassed).
TIẾP: Neon thực hiện I004R kiểm lại `wp/A3-02`, sau đó Lead duyệt contract trước khi mở A3-03

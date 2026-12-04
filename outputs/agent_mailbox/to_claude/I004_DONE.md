# I004 DONE — WP A3-02 (Phantom IOS–CBCT + Contract Stub ivn/reg.py)
- Branch: `wp/A3-02` · Role/Model: Carbon (`pro`) · Mức kiểm chứng: **synthetic/contract-stub** (không ca thật).
- File đã tạo: `ivn/geom/phantom_ios.py`, `ivn/reg.py` (stub + contract), `tests/contracts/test_wp07_reg.py`.

| Tham số phantom | Giá trị mặc định / thiết kế |
|---|---|
| Cung răng CBCT_LPS | 12 răng bất đối xứng (mặc định khuyết idx 6 → 11 răng, 1782 đỉnh / 3520 mặt), bbox 60.2×36.0×11.5 mm |
| Biến đổi & DICOM | SE(3) rigid (`assert_rigid`), rot (12,-8,25)°, trans (15,-10,8) mm, noise 0.05 mm; CBCT (0.35,0.35,0.40) mm |
| Landmarks & stress | 6 fit + 4 held-out eval (TRE < 1e-9 mm); hỗ trợ `reflect`, `scale_factor` (1.15/1000/÷25.4), `metal_artifact`, `invert_winding` |

- Hợp đồng `ivn/reg.py`: `RegistrationConfig` 8 ngưỡng `THAM_SO_MO` bắt buộc (không mặc định), `GateReport`, `RegistrationResult` (`CBCT_LPS`), stub raise `NotImplementedError`.
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A3-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Kết quả pytest: `95 passed, 11 xfailed` (10/10 phantom/config pass, 11/11 contract xfail strict, 0 failed, 0 xpassed).
TIẾP: Neon thực hiện I004R kiểm chéo wp/A3-02, sau đó Lead duyệt contract trước khi mở A3-03

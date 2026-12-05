# A5-03R DONE — Neon XHigh cross-review of A5-03 (vòng 2)
- Verdict: **CHANGES-REQUESTED** | Branch: `wp/A5-03` (`c7c17b3`) | Model/Role: `inherit` / Neon XHigh
- Đã sửa sạch 3 lỗi chặn vòng 1 + mục nên sửa: opposing/adjacent thô (`nx=ny=nz=1`, `v2v>2.0/0.85 mm`), pyramid 2 chiều (`-0.80` vs 1 chiều `-0.239`) & cạnh chéo (`+1.50`), mesh kín suy biến/non-manifold/đảo pháp tuyến, QC đủ `opposing`/`mesial`/`distal` + khóa `qc_reports`, `buccolingual_dir_lps` + kích thước dọc/nghiêng 20°, witness `0.0`, `site_fdi=True`, `spec=invalid`.
- Probe 7 cheater: **7/7 bị chặn** (v2v: 9 fail; 1-chiều: fail 3b; thiếu cạnh-cạnh: fail 3b; bỏ `check_mesh`: 5 fail; bỏ outward normal: 4 fail; bỏ QC đối kháng/kế cận: 13 fail; cube 5×5×5 + `area=None`: 3 fail).
- `ivn/crown.py` thuần stub (`NotImplementedError`), 0 ngưỡng lâm sàng mặc định, `CBCT_LPS`, không `*-1`, Py3.9 AST & `check_portability.py` sạch (0 vi phạm).
- Lỗi mới phát hiện ở `c7c17b3` (1 lỗi chặn duy nhất):
- `tests/contracts/test_wp08_crown.py:610` — `assert res_wide.contact_area_mm2 <= 99.0 + 1e-3` chặn sai đáp án giải tích đúng của `ivn/crown.py:183`: vì `opp` phủ tràn 4 cạnh tại `z=-11.85`, dải thành đứng `z∈[-12.10,-12.00]` (chu vi `40 mm × 0.10 mm = 4.0 mm²`) cũng có `sd ≤ 0.25 mm`, nên diện tích chính xác là **`99.0 + 4.0 = 103.0000 mm²`** (probe `n_sub=40` = `103.0000 mm²` fail dòng 610, còn centroid thô `99.0` lại pass); cần nới trần lên `<= 103.0 + 1e-3` — **chặn**
- Probe khả thi: solver tham chiếu trung thực pass **59/59** với diện tích centroid và **58/59** (chỉ fail dòng 610) với tích phân diện tích chính xác.
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-03 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest: `619 passed, 114 xfailed, 7 warnings in 8.63s` (`tests/contracts/test_wp08_crown.py`: `9 passed, 59 xfailed`)
TIẾP: Carbon sửa 1 dòng `tests/contracts/test_wp08_crown.py:610` (`<= 103.0 + 1e-3`) trên wp/A5-03, sau đó Neon chốt PASS (A5-03R) và Lead duyệt mở A5-03b

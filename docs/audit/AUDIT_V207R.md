# AUDIT-V207R — tái thanh tra bản sửa `3a3cf5d` của `team/V2-07`

**VERDICT: PASS** — P0: 0, P1: 0. Còn 1 ghi chú P2 (có từ trước, không chặn) và 1 ghi chú P3.
Ngày 14/12/2026. Claude (khác hãng với thợ `codex`). Không sửa `ivn/`, `slicer/`, `config/`, tracker.
`import ivn` trỏ đúng `.../AUDIT-V207R/ivn/__init__.py` ở cả `.venv` (Python 3.14.6) và `PythonSlicer` (3.9.10, numpy 1.26.4, VTK 9.2).

## 1. Diff `tests/test_audit_v207.py`
Chỉ xóa 3 decorator `xfail strict` (4 ca P1-1, P1-2, P2-1×2). Không đổi assertion nào.

## 2. Tấn công lại (probe độc lập, chạy ngoài repo, CBCT_LPS mm)
| Phép thử | Đáp án | Kết quả |
|---|---|---|
| P1-1: cạnh 0,8 / 4 mm; 5 lượt xoay vòng × đảo chiều × 3 pose × 4 cutoff (120 lượt mỗi cỡ) | 0,04 / 0,20 | sai tối đa 1,5e-15; cutoff dưới đáp án → `inf` |
| P1-1: `build_crown_bottom` cạnh 0,8, 6 thứ tự vòng | w=0,04, kín | đạt, 1 mảnh, χ=2 |
| P1-1: `build_crown_bottom` cạnh cuối 4 mm (L=5) | w=0,20 | đạt ở spacing 0,03 / tol 0,02 và 0,04 / 0,03. Spacing 0,04 / tol 0,02 bị cổng đo khe từ chối (0,0215 mm, sai số lưới SDF, không phải trắc địa) |
| P1-2: gấp 3D, lá cách 0,5 / 0,2 / 0,05 / 1e-3 / 1e-7 mm, 48 lượt xoay, đảo, lặp ID | 1,0 | sai tối đa 2,3e-15; `7cc3d1f` trả 0,7071 |
| Hai vòng phẳng nhiễu tọa độ (3 dạng vòng × 60 seed × 3 = 540 lượt) | w ≥ khoảng cách tới toàn vòng | min(w − đúng) ≥ −7,1e-15 |
| Hai lá chồng nhau nối mép, h = 0,5 / 0,05 / 1e-7 (180 lượt) | w ≥ cận Euclid | ≥ −5,8e-15 |
| P2-1: waxup 5/7/8/11/32, ±X/±Y/±Z, 200 quay khứ hồi (6000 lượt mỗi cấu hình) | hòa → 0; lệch 1e-9 → 1 | hòa: 0 lỗi với điểm lệch gốc (tịnh tiến 0 / 20 / 250 mm) và điểm ở gốc tịnh tiến 20 mm (ngoại lệ: P3); lệch 1e-9 chọn 1 ở mọi lượt |

## 3. Ghi chú không chặn
**P2 (có từ trước, `R-12-02`): KS nội suy tuyến tính vẫn có thể thấp hơn trắc địa nội tại trên mặt gấp.**
Cận dưới mới là Euclid 3D tới vòng, nên trên mặt gấp nó yếu hơn khoảng cách theo mặt. Probe: gấp đẳng cự lưới theo hàng (khoảng cách nội tại = khoảng cách phẳng, gấp 60–178°), 900 ca.
- Bước lưới 1 mm: hụt tối đa 0,26 mm; chia đôi lưới còn 0,13 → 0,063 → 0,038 (h=0,125). Đây là sai số bậc một của KS, không phải đi tắt dây cung giữa hai nguồn.
- Gốc `85ac4be` (trước V2-07) tệ hơn nhiều (663 / 3173 / 2643 đỉnh hụt so với 33 / 241 / 261).
- So `7cc3d1f`: 29/900 ca có đỉnh mới thấp hơn cả bản cũ lẫn trắc địa nội tại, thêm tối đa 0,053 mm ở h=1 (cận hai đoạn cũ chặt hơn, đổi lại chặn nhầm cập nhật đúng).
- Mặt cong trơn (trụ R=1,5–3 mm, h=0,1–0,3): hụt ≤ 0,0011 mm, trùng `7cc3d1f`.
- Dijkstra thuần không hụt. `_check_geodesic_independent` chỉ so Euclid nên không bắt được loại sai này.

**P3 (`R-17-07`): cận γ₇ tính theo chuẩn tọa độ đầu vào.** Điểm ở quanh gốc (|p|≈3 mm) quay khứ hồi kèm tịnh tiến lớn mất hòa: 30 mm 0/2000; 60 mm 100/2000; 150 mm 793/2000. Đầu vào không lưu lịch sử phép biến đổi nên cận này không bao được. Giá trị chỉ dùng cho ID chẩn đoán `lowest_phase_pair_vertex_id`, không dời bờ.

## 4. Giữ nguyên
- `git diff 85ac4be..HEAD -- ivn/crown.py ivn/crown_eval.py config/ tests/contracts` rỗng.
- Diff `7cc3d1f..3a3cf5d` trong `ivn/` chỉ ở `_ks_updates`, `geodesic_from_margin`, `_opposite_pairs`; không đổi cổng hay ngưỡng (`G1–G3`, hash K23, chặn `vtkCleanPolyData`); test V2-02 và `test_r17_08_*` pass.

## 5. Ca thật `real_lower` / `real_upper` (PythonSlicer UTF-8)
ROI do tôi tự dựng từ mask răng DentalSegmentator: cửa sổ dọc cung, biên xuyên tâm 29 lát × 96 góc, làm mượt Gaussian (4, 8), đóng hai đầu, 5568 mặt, 12 mốc, `run_prosthetic_pipeline` preset gốc, khe 0,2 mm. Đây là hình kỹ thuật, không phải cùi răng đã mài.

| Ca | Cửa sổ đạt | K21 đỉnh | K23 mặt | Kín |
|---|---|---|---|---|
| real_lower | 4/5 (0,12 0,2 0,3 0,7) | 207–224 | 38900–69428 | 1 mảnh, χ=2, 0 cạnh biên / non-manifold |
| real_upper | 5/6 (0,12 0,2 0,8 0,88 0,5) | 280–404 | 79738–116040 | như trên |

- Tự cắt: đo `self_intersections` trên cửa sổ 0,12 của mỗi ca: 0 cặp cắt.
- min(w − Euclid) ≥ −4,8e-13 mm trên mọi ca đạt.
- Hai cửa sổ bị từ chối (fail closed): lower 0,5 (K21 đỉnh lặp), upper 0,7 (K23 đỉnh không tới được). Cả hai bị từ chối y hệt trên `7cc3d1f`.
- So `7cc3d1f` cùng ROI: 9 cửa sổ so được (lower 4, upper 0,12 0,2 0,8 0,88) trùng số đỉnh K21, chu vi, số mặt K23 và topology. Upper 0,5 chưa so (lượt chạy bản cũ hết giờ nền); bản mới đạt.
- Ở làm mượt nhẹ hơn (2, 4), nhiều cửa sổ upper bị K21/K23 từ chối; đó là độ gồ ghề của ROI tự dựng, chưa so với bản cũ.
- Chưa nghiệm thu máy trạm, Windows hay lâm sàng.

## 6. Test và cổng
- `.venv` `pytest -q -n 2 --dist loadfile` (`test_v2_07_*`, `test_v2_02_*`, `test_audit_v202*`, `test_audit_v207.py`, `test_prosthetic_step.py`): **260 passed, 4 skipped, 1 xfailed** (70 s).
- `PythonSlicer` (`pytest 8.4.2` cài vào thư mục tạm) `test_v2_07_*` + `test_audit_v207.py`: **64 passed** (5,2 s).
- `check_portability.py`: OK, 0 vi phạm.
- Không chạy full suite (theo đề bài). Không đọc lại BSR/OSS: diff không đổi công thức BSR.
- Tracker `R-12-02`, `R-17-07` vẫn `independent_review=pending`; Lead cập nhật khi nhận.

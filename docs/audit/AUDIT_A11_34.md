# AUDIT-34: thanh tra độc lập `team/A11-34` (`97506f6` trên nền `376c827`, codex1)

RESEARCH ONLY. Thanh tra: Claude Sonnet 5.5 (`claude/pro`), 13/12/2026. Không sửa code sản phẩm; chỉ thêm báo cáo, probe, thư DONE.

## Kết luận: **PASS WITH FINDINGS** (không có lỗi chặn `B*`)

- **M1 là hồi quy mới, fail-closed**, nằm trên đường margin một click đã tới UI. Nên sửa trước hoặc ngay sau merge.
- **M2 và M3 phải xử lý trước khi nối `resolve_collisions_bsr` vào pipeline/UI** (hiện chưa nối).
- `main` đã tiến thêm (`6617bd7`, R-33) sau điểm tách nhánh. `git diff main..team/A11-34` hiện R-33 như "bị xoá"; diff thật là `376c827..97506f6`. Chưa thử merge.

## Đã kiểm và đạt
| Mục | Kết quả |
|---|---|
| BVH/giao tam giác so với định lý trục tách | Hộp xoay ngẫu nhiên khớp ở mọi ca không chạm khít; ca chạm khít fail-closed giống code cũ |
| Mảnh mỏng 1e-3…1e-7 mm, hai vỏ chung một đỉnh, cầu nghiêng xuyên 1e-7 mm / hở 1e-4 mm, lồng nhau | Đúng |
| Bờ cổ nghiêng **có** `ThicknessProfile`, xuyên 0,1 và 0,8 mm | Đỉnh bờ dịch 0 mm |
| Trần dời 1 mm trong tư thế xoay, co hai bên | Từ chối đúng |
| M6 phá hòa: wall>occlusal và ngược lại, xoay + tịnh tiến xa, mọi phép xoay vòng thứ tự mặt | Phán quyết không đổi |
| PLY: cụt, thừa bản ghi, `\r` đơn, hai dòng trống | Từ chối; LF/CRLF được nhận (test A11-34) |
| STL `strict=True`, mặt suy biến lẫn vào | Đúng |
| 5 `xfail` của AUDIT-31 | Gỡ marker, assertion giữ nguyên |

## Phát hiện

### M1: margin một click bị từ chối trên trụ có lỗ giữa (hồi quy)
A11-34 bỏ điều kiện `pháp tuyến·trục > 0,9`, chỉ còn so độ cao với "chóp" trong trụ bán kính `snap_radius_mm` quanh trục. Trụ có lỗ/kênh giữa sâu hơn bờ (bán kính lỗ 1–2 mm, tổng hợp): click **đúng bờ vai** `[5,0,3]`
- `376c827`: trả đúng vòng z=3;
- `97506f6`: `insufficient shoulder coverage around top click`.

Ca tương tự có thể gặp: trụ abutment có lỗ vít, lỗ mở tủy (suy đoán, chưa thử trên scan thật). Ngoài ra nếu không có đỉnh nào trong trụ (trục lệch, lưới thưa) thì nay raise cả khi click thành bên (đọc code, chưa probe). Gợi ý (chưa thử): so với mọi đỉnh trong bán kính bằng bán kính của điểm click.

### M2: không có profile, bờ cổ nghiêng vẫn bị kéo đủ liều dời
`_cervical_weights` lấy mức cổ = mẫu thành trong **thấp nhất**. Bờ nghiêng 2 mm: nửa cao nằm trong vùng trộn w=1, dời đúng 0,1 / 0,8 mm (nửa thấp đứng yên), trả `ESTIMATED`, không kiểm khe. Trần thực tế là `max_move_mm` = 1 mm, không phải `max_margin_gap_mm` = 0,35 mm.
Thêm: `margin_seal_gap_mm` đo một chiều (điểm bờ → mặt), nên **mù với trượt dọc thành**: probe trên đo khe 0 dù mép mão đã đi 0,8 mm. Đề xuất: bắt buộc profile khi dời, hoặc gắn cờ "bờ cổ chưa kiểm" và kẹp dời ≤ `max_margin_gap_mm`.

### M3: chạm khít / đồng phẳng vẫn rơi về đường vét cũ (M1 cũ chưa hết)
Khi `_surface_crossing` trả `None` (chạm mà không có cặp cắt ngang):

| Lưới | Ca | `_overlaps` |
|---|---|---|
| Khối từ mask răng `real_lower` 320.896 mặt và `real_upper` 327.552 mặt, lân cận soi gương chạm khít, tư thế nghiêng | chạm khít | **> 150 s (dừng)** cả hai ca |
| Cầu 57.120 mặt | chạm một điểm | 37 s rồi raise |
| Cầu 57.120 mặt | trùng nhau | 89 s |
| Cầu 57.120 mặt | chạm dọc trục cực | 316 s rồi raise |

Không phải hồi quy (đường cũ giữ nguyên). Ca chạm phẳng vuông góc trục địa phương được mặt đỡ chặn sớm (0 s).

### M4: mép nhai phía thấp của mặt nhai nghiêng trả vòng nhai, không lỗi (có từ trước)
Trụ vai, mặt nhai nghiêng 0,10–0,15, click `[-4,0,7-4s]`: trả vòng mép nhai (lệch bờ 4,5–4,7 mm). A11-34 sửa được độ nghiêng 0,05 và một số phương vị; phía thấp ở 0,10/0,15 vẫn như cũ. Nghiêng 0,2 thì fail-closed.

### M5: nhỏ
- Có profile: khoá toàn bộ phần dưới điểm bờ **cao nhất**; tiếp xúc nằm trong vùng khoá lặp tới hết trần rồi báo lỗi giới hạn (fail-closed, chậm và khó hiểu).
- `translation_mm` là tổng bước danh nghĩa, không phải dời thật khi trọng số < 1.
- Ramp khi không có profile mượn `min_wall_mm` (ngưỡng vật liệu làm chiều dài trộn). DentCraft `crown.rs` chọn span ≥ 2·|dời dọc trục| để không gập; IVN chỉ bắt lật pháp tuyến.
- `translations * 0.005 > max_move` lệch ulp: `max_move_mm=0.175` từ chối bước 35 (tương tự n=41, 47, 57…).

## Đo tốc độ M1 (phần đạt)
PythonSlicer, `LANG/LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `import ivn` trỏ worktree AUDIT-34. Lưới: ROI 41³ quanh cực đại EDT của mask răng, marching cubes + windowed sinc + Loop 2 lần; lân cận là bản soi gương.

| Kiểm | real_lower | real_upper |
|---|---|---|
| `_overlaps` xuyên 0,008 mm (nghiêng) | True, 0,174 s | True, 0,054 s |
| `_overlaps` xuyên 0,005 mm | True, 0,033 s | tương tự dưới 0,2 s |
| `resolve_collisions_bsr`, một mẫu thành trong | 2 bước mode 1, dời 0,010 mm, 2,77 s | 2 bước mode 1, dời 0,010 mm, 2,45 s |

Cầu 3.480 mặt so `376c827`: xuyên 0,037 → 0,001 s; hở 0,2 → 0,002–0,011 s. Không tái lập đúng ROI của codex1 nên không đối chiếu con số 22,479 s của họ. Trong lần đo resolver đầu (mẫu thành trong rải, trục toàn cục), real_lower raise sau 58 s (`displacement limit`), real_upper raise `inner wall samples leave the outer envelope`: do cách dựng probe, không tính là lỗi.

## Đối chiếu nguồn (phạm vi đã đọc)
- BSR `functions.sqlite` `BSP_CAD!0x180105200`: `0x3ba3d70a`, `100`, `1000` khớp. `!0x180106b10` chỉ xác nhận tồn tại, dựa vào AUDIT-31 cho nhánh mode. Không mở lại `x/tools/output` và archive 7z.
- DentCraft `contacts.rs` (`max_move: 1.0`, kẹp theo đỉnh), `crown.rs` (span trộn, smoothstep). DentCraft kẹp từng đỉnh; IVN raise.

## Test
- 7 file yêu cầu: **141 passed, 6 xfailed** (`xfail` strict = M1×2, M2×2, M4×2).
- `check_portability.py` → OK, 0 violations.
- Toàn bộ `tests slicer/ImplantVN/tests`: **3507 passed, 43 skipped, 6 xfailed** (`-n 6 --dist loadfile`, 575 s).
- Chưa chạy: GUI Slicer, Windows, nghiệm thu lâm sàng. `scripts/test_py39.py` đã khởi chạy nhưng tôi dừng trước khi có kết quả.

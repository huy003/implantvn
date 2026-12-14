VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (đều là phần còn lại của AUDIT-V208, không phải hồi quy mới)

# AUDIT-V208R · tái thanh tra `d9e9cea` của `team/V2-08` (so với `0666714`)

Mức kiểm chứng: synthetic (`.venv`) + PythonSlicer UTF-8 trên `real_lower`/`real_upper` (máy dev macOS). Chưa chạy Windows, chưa nghiệm thu lâm sàng. Không sửa `ivn/`, `slicer/`, `config/`, không push. `ivn.__file__` ở `.venv` (dùng chung của repo gốc, `PYTHONPATH` = worktree) và PythonSlicer đều trỏ về worktree AUDIT-V208R.

## P1-1 · tự giao giả ở đỉnh/cạnh chung — ĐÃ SỬA

**Oracle chính xác** (script ngoài repo): giao tam giác–tam giác bằng `Fraction`, phân ba loại: chỉ chạm ở đơn hình chung / chạm thêm / phần trong giao nhau. Fuzz 36 tổ hợp × 1.500 mẫu (tọa độ nguyên 3D, nguyên 2D, gần đồng phẳng nhiễu 1e-16..1e-4; 0/1/2 đỉnh chung; không xoay / xoay+tịnh tiến / thêm tỷ lệ / làm tròn float32). So ba bản `73459bb`, `f4f463e`, `d9e9cea`.

| Đo | Kết quả |
|---|---|
| Giao thật trên đúng dữ liệu nhị phân bị bỏ lọt (9.260 ca) | 97 ở cả ba bản, cùng số ở từng tổ hợp: có sẵn từ trước, không tăng |
| Chạm đơn hình chung nhưng bị đếm | 3 (tổ hợp 2 2 2, 2 2 3, gần đồng phẳng 0 2) |
| Chồng phẳng theo hình thiết kế (nhiễu ≤1e-7 mm), `f4f463e` đếm mà bản mới không đếm | 256; hình nhị phân không giao. Cả 256 bị tầng kiểm STL float32 đếm lại ở tọa độ bệnh nhân (xem P3-1) |

**Quét đúng yêu cầu đề bài** (451 pose = gốc + 150 phép xoay × tỷ lệ 0,1/1/10, tịnh tiến ±150 mm), float64: chung đỉnh chồng góc 30°→0,01° (đếm 1) và hở góc tương ứng (0); tam giác lồng trong góc (1); hai góc phần tư đối đỉnh, tia thẳng hàng ngược chiều (0); xuyên mặt 0,5→0,0005 mm (1), nằm trên mặt (0); cắt xuyên thành (1); chung cạnh gập đối diện / nhị diện cùng phía (0), chồng đồng phẳng (1), lân cận phẳng (0). **0 sai lệch.**

Float32: sau khi làm tròn, phần lớn pose của ca chồng đồng phẳng không còn giao nhau về hình học chính xác (oracle: "clean") nên không bị đếm; `73459bb` cho cùng số lệch. Đường xuất vẫn bắt được vì kiểm cả lưới float64 trước khi làm tròn.

**Đường UI thật** (`GuideExportPanel._run_from_pose` / `_run_preview`, PythonSlicer), 15 pose × 3 chế độ (xuất 0,23; xem thử 0,38; 0,22) × 2 hàm = **90 lượt mỗi bản, HEAD trùng `73459bb` 90/90** (đạt/chặn, số mặt, lý do chặn). Lượt đạt: STL kín, 1 mảnh, 0 tự giao. Gồm đúng 7 pose của thợ: **29 đạt / 13 chặn thành mỏng**, khớp DONE; 8 pose thêm cũng không lệch.

## P2 của AUDIT-V208

| Mục | Kết quả |
|---|---|
| P2-1 nướu dày | Đóng. 509 cung ngẫu nhiên (bước 0,02–0,45 mm, có pose) đều đạt, giữ hai đầu, khoảng cách ID giữ >0,3 mm. Mặc định `filter_margin_pairs` trùng `f4f463e` trên 3.000 mẫu. Giữ điểm đuôi là khác biệt có chủ đích so với BSR `140b09d30`, chỉ bật cho đường nướu máng |
| P2-2 giảm mặt | Đóng. Icosphere sub 4 đạt đúng 90/50/25 %; khi không đạt thì báo `error_bound` + tỷ lệ thực, 0 tự giao LPS/STL, Euler 2. Ca thật: 97,5 % đạt; 50 % / 25 % bị chặn fail-closed (cận 0,2066–0,2444 mm ≥ khe 0,2 mm), tức trên máng thật mới chứng minh được mức giảm nhỏ |
| P2-4 góc nếp | Đóng phần ngưỡng: cấu hình được (0, 90], nếp 44,9/45,1/89,9° khóa đúng qua 3 pose. Mặc định vẫn 90°, ghi nguồn là quy tắc hình học IVN |

### P2 còn mở
- **P2-3 · chưa nối Slicer UI.** `gingival_curve`, `decimate`, `hugging` chỉ có ở `run_guide_pipeline`. Ngoài phạm vi file của bản sửa; Lead cần mở việc riêng (V2-UX).
- **P2-4b · hug chưa có tác dụng đo được trên ca thật.** Dịch tối đa 0,00043–0,00047 mm, thoát `good_enough` sau 1 vòng, RMS đổi ở chữ số thứ 6. Bằng chứng hiệu quả hiện chỉ là synthetic.

## Ghi chú P3 (không chặn merge)
1. `_separated_projection` nay áp cả cho cặp chung đỉnh/cạnh và không có biên ulp như `same_side`: nếp gập cách nhau ≤1e-7 mm được coi là không giao ở tầng float64. Đúng về hình học nhị phân; tầng STL vẫn bắt ở tọa độ thực. `guide_hug` preview chỉ kiểm float64, nhưng máng xuất ra vẫn qua `check_prepared_surface`.
2. Bộ dò Möller bỏ lọt giao thật cỡ làm tròn (97/9.260) và chồng đồng phẳng đã bị float32 bẻ lệch: có từ `73459bb`.

## Test và cổng
- Gỡ 3 `xfail` (P1-1, P2-1, P2-2) trong `tests/test_audit_v208.py`; thêm probe chồng góc/xuyên/hở chung đỉnh, lân cận phẳng chung đơn hình, nếp dưới 90°.
- `.venv`, `-n 1`, 1 luồng BLAS: V2-08, V2-04, audit_v204, V2-07, audit_v207, test_guide*, audit_v208 → **555 passed, 4 skipped, 2 xfailed**. Riêng `test_audit_v208.py` → 185 passed.
- Lượt trước khi gỡ marker (thêm V2-12, audit_v212): 492 passed, 3 XPASS strict đúng là ba test trên, 4 skipped, 2 xfailed.
- PythonSlicer, luồng nướu của thợ ở 0,23 (gợi ý và `--manual`), hai hàm: 37.712 / 47.830 và 37.534 / 47.810 mặt, STL 1 mảnh, 0 tự giao, khớp DONE.
- Không chạy lại toàn bộ `tests/` ngoài nhóm trên (số 4368 passed trong DONE của thợ không được tôi kiểm).
- `check_portability.py` → 0 vi phạm. `check_wp_gate.py --wp AUDIT-V208R --base team/V2-08` → xem DONE.

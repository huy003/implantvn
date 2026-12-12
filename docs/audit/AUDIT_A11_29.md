# AUDIT-29 · Soi chéo `team/A11-29` (`c8bf406`, gồm A11-26)

**Kết luận: PASS — không có lỗi chặn merge.** Ba lưu ý (M1–M3) cần Lead xử lý hoặc ghi nhận sau merge.
Ngày 12/12/2026 · macOS, PythonSlicer (Slicer 5.8.1) + `.venv` · `real_lower`/`real_upper`, pose mô phỏng · chưa Windows, chưa nghiệm thu lâm sàng · RESEARCH ONLY / ESTIMATED.

## 1. Kết quả đo độc lập trên 2 ca

| Hạng mục | real_lower | real_upper |
|---|---|---|
| Xuất STL lượt 1 (bench, s = 0,23) | 26,9 s · 38496 mặt | 23,0 s · 49036 mặt |
| Kín / thành phần / tự cắt / mặt diện tích 0 | kín / 1 / 0 / 0 (genus 1) | kín / 1 / 0 / 0 (genus 1) |
| Cổng độ dày trên STL đọc lại (ngưỡng 2,60117) | 2,638246 | 2,622052 |
| Tia riêng (`vtkOBBTree`, từ tâm mặt, thành đối diện): min t_⊥ | 2,7525 | 2,6888 |
| Dây cung < 1 mm không đối diện (nêm mép) | 2 mặt, 0,013 mm² | 2 mặt, 0,007 mm² |
| Thước đo của `main` áp lên STL mới | 2,6382 (0 mẫu dưới ngưỡng) | 2,7387 (0 mẫu) |
| VTK so KD trên STL | 0/128500 mẫu khác | 0/163902 mẫu khác |
| `slicer_e2e_real_chain.py` (preview 0,38) | PASS, STL 14556 mặt | PASS, STL 17868 mặt |

## 2. Thước đo t_⊥ và G1–G3

- Ngưỡng `T − 2·tol` không đổi. A11-29 chỉ đổi phần tìm ứng viên trong `min_wall_thickness`; Möller, t_⊥, vành, đo lại, fail closed giữ nguyên.
- Hộp 8×8×τ (12 mặt), τ = 0,01 / 0,1116 / 2,59, 40 pose ngẫu nhiên, cả hai `fail_fast`: `min − τ` ≤ 1,8e-15.
- Tấm lưới dày τ = 0,01 … 2,61, nghiêng 0/30/60°: sai ≤ 1e-9. Tấm đảo pháp tuyến: `n_invalid > 0`.
- G1 (255 mặt), 120 biến thể z/pose: 120/120 bị từ chối, không lần nào trả lưới tự cắt.
- Nêm 20°, G2 và bộ test nhánh: 209 passed, 2 skipped, 4 xfailed (body/hug/window/ios/opening/audit-2122).
- So với `main` (thay đổi của A11-26, không phải A11-29): tia nón đo lại không còn nhân `cos 20°` cho dây cung **không** đối diện (nới tối đa 6,4% ở mép xiên). Trên 2 STL thật thước cũ vẫn đạt nên không che lỗi ở đây.

## 3. M1 · `housing_inflate_mm`: kích thước đúng như tác giả nói, nhưng dẫn nguồn BSR chưa đúng

Đo trên mesh (nominal → đo):

| | lower | upper |
|---|---|---|
| Bán kính ngoài vỏ ống (5,80) | 6,063 | 6,057 |
| Bán kính kênh khoan nhỏ nhất (1,60; trong dung sai lưới) | 1,588 | 1,591 |
| Bán kính hốc sleeve (3,10) | 3,093 | 3,094 |
| Mặt đỉnh ống lệch | +0,004 mm | +0,004 mm |
| Khe tới IOS nhỏ nhất (offset 0,2) | 0,1545 | 0,1674 |

- Lòng ống, hốc, vai, mặt đầu **không đổi** (các số bore/hốc giống hệt khi tắt gia cường). Đường vào trụ không hẹp đi.
- Đường kính ngoài 11,6 → khoảng 12,11 mm (+0,5). Phần thêm vẫn qua kiểm "thân ống chạm giải phẫu < offset" (fail closed). Răng kề/dụng cụ ngoài mesh IOS đưa vào không được kiểm thêm.
- **Cần thiết:** tắt gia cường thì cả 2 ca bị chặn (2,5902 / 2,5895 < 2,60117). Preview 0,38 nới e = 0,42 mm (Ø≈12,4), khác bản 0,23.
- **Đối chiếu BSR (`x/tech/functions.sqlite`):** `BSP!0x140b0f150` nới danh sách `+0x4d0` (bước 0x140): **cả hai** bán kính `(√r²+e)²` (`+0x30`, `+0x40`), thêm `+2e` ở `+0x58` và `+e` ở `+0x60`. Danh sách này do `0x140df7d20` nạp với bán kính `0.5(g+d1)`, `0.5(g+d2)` (ctor `0x140eaec80`). Trụ hốc `D = 2lip+d1+g` (`0x140df85f0`, danh sách `+0x4e8/+0x500`) không bị nới ở hàm này. `res` = 9/12/15 (R-F §2; đơn vị voxel/mm ở mức [S], R-E §10.1) → e = 0,122 / 0,092 / 0,073 mm.
- IVN: e = 1,1·0,23 = **0,253 mm (gấp 2,1–3,5 lần BSR)**, chỉ nới bán kính ngoài. Đây là **lượng gia cường của IVN lấy ý từ BSR**, không phải "theo BSP". `metadata.sleeves` vẫn ghi Ø 11,6; chỉ `thin_opening.housing_inflate_mm` ghi phần thêm.
- Đề nghị: sửa câu dẫn nguồn, ghi đường kính ngoài hiệu dụng vào metadata/PDF, bác sĩ xác nhận Ø 12,1.

## 4. M2 · Làm trơn SDF làm hở thêm mặt tựa răng (tác giả chưa đo)

So cùng đầu vào, bật/tắt `_smooth_opening` (bản tắt dùng làm đối chứng, không qua cổng: 2,5078 / 0,1202). Điểm IOS cách máng đối chứng < 0,35 mm (1250 / 2306 điểm):

| Khe (mm) | p50 | p90 | p99 | max | điểm hở thêm > 0,1 |
|---|---|---|---|---|---|
| lower đối chứng → A11-29 | 0,211 → 0,220 | 0,308 → 0,346 | 0,344 → 0,412 | 0,350 → 0,453 | 1,7% |
| upper đối chứng → A11-29 | 0,200 → 0,201 | 0,291 → 0,310 | 0,340 → 0,379 | 0,349 → 0,430 | 0,5% |

Không điểm nào hở thêm quá 0,2 mm, khe tối thiểu không xấu đi đáng kể. Cổng cuối chỉ kiểm khe **tối thiểu**, không có cổng khe tối đa. Cần bác sĩ đánh giá độ khít; WP sau nên giữ nguyên trường ở dải sát `offset` hoặc ghi khe p99/max vào metadata.

## 5. M3 · `vtkStaticCellLocator` không trùng bit với KD trong ca đối kháng

- Tia đi **đúng qua đỉnh/cạnh**: `FindCellsAlongLine` bỏ sót tam giác (43 lần trên lưới gấp nếp, 143 và 89 trên hai tấm; không lần nào ở trong lòng tam giác; có lần mất hẳn giao điểm đầu). Tăng `pad` (1e-7…1e-5 × đường chéo) không đổi kết quả.
- 240 cấu hình gấp sắc/tấm lưới: 49 có mẫu lệch (cả hai chiều, tối đa +0,41 mm). Nhưng min toàn mesh VTK **không bao giờ lớn hơn** KD, `n_invalid` như nhau, quyết định cổng 0 lần đảo. STL thật: 0 mẫu khác.
- Câu "VTK/KD trùng bit" chỉ đúng cho mesh đã thử. Đề nghị: khi mẫu gần ngưỡng hoặc mặt thoát không có thì đo lại bằng KD, hoặc ghi giới hạn này.

## 6. Ghi nhận khác

- Quy tắc cửa sổ BSR của A11-26 vẫn chưa nối vào luồng chính (đã khai trong `A11-26_DONE.md`).
- Gộp thử `main` + `team/A11-29` (`git merge-tree`): không xung đột.

Probe: [`tests/test_audit_a1129.py`](../../tests/test_audit_a1129.py) (tự bỏ qua khi chưa merge A11-29; phần VTK chạy bằng PythonSlicer).

# K29 - Tốc độ "Xuất máng" từ pose trên ca thật: đo profile, bỏ việc thừa, giữ nguyên mọi cổng (WP A11-21)

Trạng thái: ESTIMATED / RESEARCH ONLY. Đo 12/12/2026, Mac CPU, Slicer 5.8.1 (PythonSlicer, Python 3.9, scipy 1.13, numpy 1.26), 2 ca thật chỉ đọc (không tên/đường dẫn ca trong repo), `scripts/bench_a11_21_guide_speed.py`. Không nới cổng nào: độ dày >= T - 2*cận (2,60 mm), 0 tự cắt, kín/1 mảnh, cận lưới.

## 1. Profile (trước) - con số khác K28
Trên PythonSlicer, cùng pose mô phỏng, `run_guide_from_pose` ở HEAD 53f797c đo 137,9 s (hàm dưới) và 52,4 s (hàm trên), không phải 760 s / 320 s của K28 (đó là đo trong GUI Slicer lúc máy tải khác; không tái hiện được ở đây). Phân bổ (cProfile):
| Bước | hàm dưới | hàm trên |
|---|---|---|
| kiểm tự cắt nắp crop (`mesh_selfint`, ~70k mặt nắp) | ~73 s (82 s chuẩn bị) | ~10 s |
| kiểm độ dày cuối `min_wall_thickness` (tia, KD-tree) | 2 x 17 s | 21 s |
| dựng thân lần 1 thất bại (`final_opening=True`: thân mỏng 0,032 mm) rồi lần 2 | 2 lần | 1 lần |
| SDF + opening (`morphological_opening_field`) | ~8 s | ~5 s (không phải điểm nghẽn như K28 nghĩ) |

## 2. Thay đổi (đều chính xác, không đổi kết quả)
1. `ios_close._selfint_new_faces`: nắp crop (70094 mặt trên ca dưới, 3152 mặt ear-clip chia cạnh <= 1,5 mm) KHÔNG còn quét với toàn lưới. Hai tam giác nắp cùng mặt phẳng là đồng phẳng (`mesh_selfint` không bao giờ tính là cắt); phần được giữ nằm trong `n.v >= level` của mọi mặt cắt nên chỉ mặt chạm mặt phẳng (<= level + 0,05 mm) mới cắt được nắp. Kiểm = (mặt vá/đùn so với toàn lưới) + (mỗi mặt phẳng: mặt chạm mặt phẳng + nắp khác mặt phẳng so với nắp của nó), cặp khử trùng lặp. Test giải tích `test_cap_selfint_reduced_check_matches_full_scan_clean_and_defective`: vòm cầu + hộp bên, kết quả bằng quét đầy đủ cả khi sạch (0) lẫn khi cài lỗi (đỉnh vòm kéo xuyên nắp). Trên ca thật hàm dưới: chuẩn bị 82 -> ~16 s; lưới đóng đầy đủ kiểm lại bằng quét NumPy toàn lưới (mục 4).
2. `mesh_selfint`: loại sớm cặp ứng viên có hộp bao rời nhau (đệm eps) trước Möller (6 triệu cặp giả của tam giác dài mảnh -> ~10 s). `_tri_tri` đã loại các cặp này ở bước cuối nên số cắt/đồng phẳng không đổi.
3. `guide_body.min_wall_thickness`: broadphase tia theo K = 4 đoạn (cầu bán kính cap/8 quanh trung điểm từng đoạn, hợp phủ trọn đoạn tia) bằng `sparse_distance_matrix` (C, không danh sách Python), rồi lọc hướng mặt và khoảng cách tâm-tia <= bán kính tam giác trước Möller-Trumbore. Độ dày từng tia GIỐNG HỆT bản cũ (chênh lệch max 0,0 trên 125724 / 165952 phép đo của 2 STL thật); 17,4 -> 2,4 s và 22,3 -> 2,7 s. Cấu hình mở thất bại (`fail_fast`): các mẫu dày đặc chỉ thêm giá trị nên min chỉ giảm; đã dưới ngưỡng ở bước đỉnh thì cổng chắc chắn từ chối, bỏ phần mẫu.
4. `guide_body._cached_sdf`: SDF của hai cấu hình mở (cùng lưới, cùng mesh) dùng chung (nhớ 1 kết quả, chỉ-đọc, xóa ở cuối `run_guide_pipeline`).

## 3. Đối chiếu BSR / OSS
- BSR: `CHollowOpeningRMOperator` / `CMaskedHollowOpeningRMOperator` chỉ có tên (L1, K28 §2); không có công thức voxel cube hay hằng số để bám. Không đổi thiết kế mở hình thái.
- OSS (`~/Desktop/implant/opensource/`): không có mã tương đương cho kiểm tự cắt nắp phẳng hay đo độ dày tia trên SDF; hướng "VTK C++ cho `mesh_selfint`" của K26 đã thử lại: truy vấn có tam giác dài mảnh làm `FindCellsWithinBounds` trả hàng triệu ứng viên giả (bản này: 4,3 s so với lưới băm), nên giữ lưới băm NumPy + lọc hộp bao.
- Đã thử và bỏ: giảm `CAP_MAX_EDGE_MM`/decimate nắp (đổi tam giác nắp ảnh hưởng KD-tree cách khoảng ở hạ nguồn, và kiểm tự cắt đã xuống ~7 s nên không đáng); mở hình thái bằng EDT cục bộ (không còn nghẽn sau mục 2-3).

## 4. Số liệu sau (Slicer 5.8.1, giây thật, `real_*`; xem A11-21_DONE.md)
Hàm dưới 137,9 -> ~33 s; hàm trên 52,4 -> ~22 s; độ dày STL đo độc lập 2,603 / 2,604 mm (>= 2,60), kín, 1 mảnh, 0 tự cắt (kiểm toàn lưới bằng `mesh_selfint` trên STL cuối).

## 5. Giới hạn / việc cần Owner quyết
- Mục tiêu 20-30 s đạt ở hàm trên (~22 s); hàm dưới ~30 s vì crop nhiều ứng viên (10 lần thử) + lần dựng thân thất bại đầu (`final_opening=True`) + SDF/iso. Còn ~7 s ở `min_unsigned_distance_to_mesh` (mesh_offset, ngoài phạm vi WP).
- `preview_fast` với spacing 0,35-0,40 mm KHÔNG chạy được mà không nới cổng: cận lưới = 0,866*s + 1e-3*s phải <= `max_grid_bound_fraction` x offset (0,2 mm) => s <= ~0,23 mm; ở 0,35 mm pipeline từ chối (fail closed: "cận lưới 0,3035 mm > 0,2 mm", sau ~6-16 s). Bản xem trước nhanh cần Owner quyết nới cổng cho riêng chế độ xem thử (không làm ở đây), hoặc tăng offset preset. Không thêm tham số `preview_fast` vô tác dụng.
- Pose trong đo là điểm mô phỏng kéo trên khe tự tìm (như A11-20); ghép IOS-CBCT và footprint vẫn ESTIMATED.

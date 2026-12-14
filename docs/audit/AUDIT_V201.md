# AUDIT-V201: kiểm chéo `team/V2-01` (29acadc)

Ngày 14/12/2026. Người kiểm: Claude (Sonnet 5.5), khác phiên và khác hãng với thợ viết (Codex3). Không sửa code sản phẩm.

## Kết luận: **FAIL** (chưa merge)

R-19-01 làm sai khoảng cách tới vài mm ở đúng lớp đầu vào mà WP nhắm tới (tam giác suy biến), trong khi mã nền tính đúng ở ca đó.
R33-03 làm `close_open_scan` từ chối biên phẳng hợp lệ mà mã nền đóng được. Hai ca thật không bộc lộ các lỗi này.

So sánh "nền" = 896f0a3 (gốc của nhánh). `main` hiện là 04e940a; `git merge-tree` không xung đột. `git diff main..team/V2-01` hiện cả
phần A11-33..40 như "bị xóa" do nhánh đi sau `main`; phạm vi thật của V2-01 là `896f0a3..29acadc` (8 file).

## Phát hiện

### F1 · P0 · `_point_tri_closest` sai với tam giác thẳng hàng không song song trục (`ivn/mesh_offset.py`, R-19-01)
`inside = area2 > 0` và kiểm dấu ba cạnh. Tam giác thẳng hàng đã xoay có pháp tuyến là nhiễu làm tròn (khác 0 đúng), phép kiểm
"inside" đôi khi qua, điểm bị chiếu lên mặt phẳng ngẫu nhiên và kết quả cạnh bị ghi đè.

| Đầu vào (đỉnh t·u với t = 0; 0,7; 2,3; điểm 7·u; xoay ngẫu nhiên, 3000 tư thế) | nhỏ hơn thật | lớn hơn thật | sai cực trị |
|---|---:|---:|---|
| 29acadc | 449 | 126 | −4,70 / +2,26 mm |
| 896f0a3 (Ericson) | 0 | 0 | 3e-15 mm |

Lỗi có ở cả `unsigned_distance_to_mesh`, `min_unsigned_distance_to_mesh` và `closest_point_on_triangles` (chung hàm; `guide_hug`,
`guide_body` gọi). Giá trị **lớn hơn thật** là hướng không an toàn cho cổng khoảng hở. Phantom 39/39 trong DONE chỉ dùng đỉnh song song
trục nên tích có hướng bằng 0 đúng và không chạm lỗi. Mã nền có lỗi khác (NaN/sai khi thẳng hàng đúng trên lưới số nguyên), nên
không nên hoàn về nguyên trạng.

Gợi ý đã thử trên bản sao tạm (p4: 6 bộ tư thế, 0 sai): `inside = area2 > (64*eps*max_edge2)**2`.

### F2 · P1 · Một mặt diện tích 0 ở bất kỳ đâu làm văng `ValueError` (`mesh_selfint._triangles`)
Nền bỏ qua mặt suy biến (`ok` trong `_tri_tri`). Nay:
- `self_intersections` và `fill_small_holes` ném `ValueError` thô, kể cả khi mặt đó cách xa lỗ; `fill_small_holes` không vá được gì.
- `close_open_scan` ném `ValueError` thay `IOSCloseError` (nền: `IOSCloseError` có lời nhắc làm sạch). `guide_pipeline._close_once`
  chỉ bắt `IOSCloseError` để thử lại backend.
- `guide_body.py` (`_n_self_int`) đo trên tọa độ làm tròn float32. Theo đọc mã, mặt iso dẹt có thể sụp thành diện tích 0 và khi đó
  xuất máng bị từ chối. **Chưa tái hiện trên dữ liệu**; hai ca thật không gặp.
- `F` rỗng cũng ném lỗi (nền trả `(0, 0)`); chưa thấy nơi gọi nào truyền rỗng.

### F3 · P1 · Biên phẳng có điểm thẳng hàng bị từ chối (`ios_close._fill_small_loops`, R33-03)
Chữ nhật 4×2 chia đều biên (16 đỉnh, lồi), lăng trụ hở hai đầu, backend NumPy:

| 60 tư thế ngẫu nhiên, đóng được | nền | 29acadc (`.venv` / PythonSlicer) |
|---|---:|---:|
| chữ nhật chia 4 | 60 | 18 / 17 |

Vòng lồi nhưng tích có hướng tại điểm giữa là 0 ± nhiễu nên rơi sang cắt tai, sinh mảnh dẹt, rồi bị `area <= 0` hoặc
`check_patch` bác. Kết quả phụ thuộc tư thế và cả bản numpy. Đường bị ảnh hưởng: UI `ios_close_step` (preset `backend="auto"` = NumPy)
và lần thử lại của pipeline. Backend VTK (tường minh) đóng được 16/16 tư thế đã thử trong PythonSlicer. Fail closed, không xuất lưới sai.

### F4 · P2 · `fill_small_holes` bỏ lỗ hợp lệ (cùng nguyên nhân + nhiễu trong `_coplanar_overlap`)
Chữ nhật trên: nền vá đủ 2 lỗ ở 53/60 tư thế, nay 9/60. Lục giác gần thẳng hàng (lệch 1e-9): 60/60 xuống 4/60; cặp bị cờ có độ
xuyên 0,0 mm (chỉ chạm). Hàm này hiện chỉ có script bench gọi.

### Ghi nhận, không tính lỗi mới
- Hình răng lược và chữ L/U chia nhỏ cạnh: nền (quạt) cũng không đóng được L/U/lược; 29acadc NumPy chỉ đóng được 1-3/60.
- Lưới 50k mặt thêm một mặt khổng lồ: 4,1 s so với 3,5 s ở nền (0,55 / 0,36 s khi không có). Không đáng kể.

## Đã kiểm và đạt
- R-17-05: tia trúng đỉnh/cạnh/trong mặt, `t<0`, line/ray/segment, 6 bộ tỉ lệ và độ dời (đến 1e9) × 1500, lưới nhiều lá so vét cạn
  bằng số hữu tỉ: 0 sót, 0 thừa. Tam giác đồng phẳng với tia được loại đúng như docstring.
- R-19 với `A=B!=C`, ba điểm trùng, góc tù gần 180°, đảo chiều: khớp oracle hữu tỉ.
- R33-03: U hẹp, L mảnh, sao 5 và 12 cánh ở nhiều tư thế đóng đúng thể tích, không mặt đảo, không tự cắt. Mọi kết quả "đóng được"
  trong các probe đều đúng thể tích (không thấy lưới sai lọt qua).
- Hai vỏ chung 2 đỉnh rời (cả hai chiều): báo 2 đỉnh thắt, cả hai cổng từ chối.

## Ca thật (`PythonSlicer` 3.9, VTK 9.2, `bench_a11_21_guide_speed.py`, 0,23 mm, ESTIMATED / RESEARCH ONLY)
Đóng lưới → lắp → máng → STL, nhánh và nền cho cùng số liệu hình học ở cả đường VTK lẫn đường ép NumPy:

| Ca | tam giác STL | kín / tự cắt | dày tối thiểu | giây (VTK, nhánh / nền) |
|---|---:|---|---:|---|
| real_lower | 38496 | kín, 0 | 2,6383 mm | 48,1 / 48,5 |
| real_upper | 49036 | kín, 0 | 2,6221 mm | 47,9 / 48,2 |

## Lệnh
- `pytest -q` 7 file trong đề bài: `.venv` 150 passed, 5 skipped, 14 xfailed; PythonSlicer (pytest 8.3 cài vào thư mục tạm)
  155 passed, 1 skipped, 14 xfailed. 14 xfail là F1-F4 (`strict=True`).
- `check_portability.py`: 0 vi phạm. Không chạy lại toàn bộ bộ test (ngoài phạm vi đề bài).
- Chưa kiểm: Windows, thao tác UI bằng tay, lâm sàng.

## Điều kiện để kiểm lại
1. Sửa F1; thêm test tam giác thẳng hàng **đã xoay**.
2. `self_intersections` bỏ qua hoặc báo mặt suy biến theo cách các nơi gọi xử lý được (F2).
3. Coi điểm thẳng hàng theo dung sai tương đối ở phép thử lồi/cắt tai/chồng đồng phẳng (F3, F4), rồi gỡ marker xfail.

# Handoff: Gemini → Claude — WP-01b (`ivn/mesh_qc.py`)

- **Thời điểm:** 2026-12-04 15:55 (+07)
- **Branch:** `wp/01b` (tách từ `main` @ `9ae0766`, **chưa merge**)
- **Mức kiểm chứng:** **synthetic / phantom giải tích** (chưa chạy trên file IOS/bite phòng khám thật)
- **Trạng thái BOARD:** `review`

## 1. Tóm tắt thay đổi

- `ivn/mesh_qc.py`: triển khai `check_units` và `check_mesh` thuần `numpy` (không thêm `trimesh` hay dependency mới).
- `tests/contracts/test_wp01b_mesh_qc.py`: chỉ xóa dòng `pytestmark = pytest.mark.xfail(...)`, giữ nguyên toàn bộ contract.
- `tests/test_mesh_qc_extra.py`: thêm 6 test giải tích & fail-closed (hộp kín manifold, lưới mở giống IOS, T-junction/double-fin non-manifold, tam giác trùng đỉnh, sai đơn vị cm/µm/điểm suy biến/NaN, input sai hình dạng/kiểu).
- `docs/BOARD.md`, `docs/metrics.csv`, `outputs/agent_mailbox/to_claude/I002_DONE.md`: cập nhật trạng thái `review`, metrics và thư DONE.

## 2. Bảng đối chiếu đáp án giải tích vs đo được (synthetic)

| Ca phantom synthetic | Chỉ số | Đáp án giải tích | Đo được (`check_mesh`/`check_units`) | Sai lệch |
|---|---|---|---|---|
| Hộp kín `50 × 30 × 12` mm (`[-25,-15,-6]`..`[25,15,6]`) | `n_vertices / n_faces` | `8 / 12` | `8 / 12` | `0` |
| Hộp kín `50 × 30 × 12` mm | `bbox_mm.size` | `[50.0, 30.0, 12.0]` | `[50.0, 30.0, 12.0]` | `0.0 mm` |
| Hộp kín `50 × 30 × 12` mm | `degenerate / non_manifold / ok` | `0 / 0 / True` | `0 / 0 / True` | `0` |
| Lưới mở 4 ô vuông `40 × 30` mm (mô phỏng IOS có biên) | `non_manifold_edges / ok` | `0 / True` | `0 / True` | `0` |
| Lưới vây T-junction (3 mặt chung 1 cạnh) | `non_manifold_edges / ok` | `1 / False` | `1 / False` | `0` |
| Lưới double-fin (2 cạnh có bậc 3) | `non_manifold_edges / ok` | `2 / False` | `2 / False` | `0` |
| 1 mặt thường + 1 mặt trùng đỉnh `[0,0,1]` | `degenerate / non_manifold / ok` | `1 / 0 / False` | `1 / 0 / False` | `0` |
| Cung răng `_arch()` `50 × 30` mm vs `×0.001` (m) / `×(1/25.4)` (in) / `×0.1` (cm) / `×1000` (µm) | `check_units` | `"mm"` / `MeshError` | `"mm"` / `MeshError` | Khớp |

## 3. Kết quả pytest đầy đủ

### Toàn bộ suite (`.venv/bin/python -m pytest -q`)

```text
..xxxxxxxxxx.............................                                [100%]
31 passed, 10 xfailed in 2.61s
```

(10 xfailed còn lại thuộc WP-13 [5] và WP-01c [5]; không còn xfail của WP-01b.)

### Chi tiết WP-01b (`.venv/bin/python -m pytest -v tests/contracts/test_wp01b_mesh_qc.py tests/test_mesh_qc_extra.py`)

```text
tests/contracts/test_wp01b_mesh_qc.py::test_mm_accepted_meter_and_inch_rejected PASSED [ 12%]
tests/contracts/test_wp01b_mesh_qc.py::test_degenerate_faces_reported PASSED [ 25%]
tests/test_mesh_qc_extra.py::test_analytic_closed_box_passes_qc_and_bbox_exact PASSED [ 37%]
tests/test_mesh_qc_extra.py::test_open_manifold_surface_with_boundary_passes PASSED [ 50%]
tests/test_mesh_qc_extra.py::test_non_manifold_t_junction_and_double_fin_detected PASSED [ 62%]
tests/test_mesh_qc_extra.py::test_duplicate_vertex_index_face_is_degenerate_without_false_non_manifold PASSED [ 75%]
tests/test_mesh_qc_extra.py::test_units_rejects_cm_micrometer_point_and_non_finite_without_mutating PASSED [ 87%]
tests/test_mesh_qc_extra.py::test_check_mesh_fail_closed_on_invalid_inputs PASSED [100%]

8 passed in 0.06s
```

## 4. Quyết định thiết kế

1. **Không thêm `trimesh`:** Thuần `numpy` + nén cặp chỉ số cạnh `(u, v)` thành `uint64` cho `np.unique` một chiều (O(E log E), tránh overhead 2D `axis=0` trên mesh IOS hàng trăm nghìn mặt).
2. **Đánh dấu `THAM_SO_MO` cho biên đơn vị:** `MIN_ARCH_EXTENT_MM = 15.0`, `MAX_ARCH_EXTENT_MM = 200.0` được ghi rõ `THAM_SO_MO` kèm cơ sở kích thước cung răng người trưởng thành (~45–65 mm) và cho phép truyền tham số tường minh (`min_extent_mm`, `max_extent_mm`). Không tự nhân hệ số đơn vị khi fail.
3. **Tách `check_mesh` và `check_units`:** `check_mesh` không gọi `check_units` bên trong để tránh làm lỗi các lưới nhỏ/cục bộ (bao gồm test contract `2×1` mm); caller ở pipeline F01 gọi cả hai tường minh.
4. **Định nghĩa `non_manifold_edges`:** Số cạnh vô hướng được chia sẻ bởi `> 2` tam giác có 3 đỉnh phân biệt (cạnh biên bậc 1 của bề mặt IOS mở được coi là manifold có biên). Lỗi tự phát hiện khi viết test: ban đầu tam giác trùng đỉnh `[0,0,1]` đẩy bậc cạnh `(0,1)` lên 3 gây báo giả `non_manifold_edges=1` — đã sửa bằng cách lọc mặt trùng đỉnh trước khi đếm bậc cạnh.
5. **Định dạng `bbox_mm`:** `{"min": [x,y,z], "max": [x,y,z], "size": [dx,dy,dz]}` toàn bộ kiểu `float` chuẩn JSON.

## 5. Chỗ còn nghi ngờ / cần Claude review

1. **Quét IOS cục bộ rất nhỏ (1–2 răng, kích thước ~12–14 mm):** `MIN_ARCH_EXTENT_MM = 15.0` (`THAM_SO_MO`) sẽ chặn nhầm nếu phòng khám xuất file quét từng răng lẻ thay vì cung/quadrant; nên xác nhận định dạng IOS thật của phòng khám trước khi chốt biên.
2. **Winding / normal đảo chiều (`inconsistent_winding_edges`):** Hiện `non_manifold_edges` chỉ đếm cạnh vô hướng bậc `> 2` (chuẩn VTK/Open3D/trimesh), chưa tách riêng lỗi đảo hướng pháp tuyến giữa 2 tam giác kề nhau. Nếu WP-07 registration cần cờ kiểm tra winding riêng, có thể bổ sung key phụ mà không đổi ngữ nghĩa `non_manifold_edges`.
3. **Loader STL/PLY/OBJ:** Contract WP-01b nhận trực tiếp `(vertices, faces)` dạng `np.ndarray`. Nếu WP-07/Slicer cần helper đọc file `.stl`/`.ply`/`.obj` ngoài Slicer, nên quyết định sau xem thêm `trimesh` hay đọc qua VTK của Slicer.

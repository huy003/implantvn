# A11-07 — Đóng lưới IOS hở ở lớp CAD

Trạng thái: nhãn **ESTIMATED**, `requires_doctor_confirmation = true`, không bao giờ tự `approved`.

## 1. Bằng chứng BSR (time-box ~30 phút) — mức L1–L2, KHÔNG có công thức

Nguồn tra: `x/kb/K9_prosthetic_mesh_dossier.md` (mục "Vá lỗ"), `x/kb/findings/*`, SQLite `functions.sqlite` (module BlueSkyPlan.exe), không có hàm nào tên FillHole/CloseHole (hàm đều ẩn danh `FUN_`).

| Địa chỉ (BlueSkyPlan.exe) | Phát hiện | Mức |
|---|---|---|
| `0x1402f74e0` | `CModelEditWidget` (hàm dịch UI): "Holes Closing Tool", "Select All Holes", "Deselect All Holes", "Close Selected Holes", "Close All Holes", "Select Holes Manually" (chuột trái chọn 1 lỗ, SHIFT chọn nhiều), "Clean and smooth boundary", "Cut Selected Area", "Selection Brush". Chỉ là nhãn UI. | L1 |
| `0x140c31fb0` | Đóng lỗ theo từng răng; thuộc tính OpenMesh `initialBoundaryProp`, `is_patch_face` (mặt vá được đánh dấu), thông báo "Failed to close all holes connected to the tooth" (đóng không hết => báo lỗi, tức fail closed). Callee `0x140312750`, `0x140c2ef70`, `0x140c31270` chưa đọc ra thuật toán tam giác hóa. | L2 (luồng) |
| K9 dossier | Tham số "Hole Diameter" do người dùng nhập; ngưỡng lỗ là đầu vào, không cố định. Không có hằng số số học nào. | L1 |

Kết luận: BSR (a) tìm vòng biên, (b) chỉ vá lỗ có đường kính ≤ tham số người dùng, (c) đánh dấu mặt vá, (d) làm sạch/làm mịn biên sau vá, (e) báo lỗi nếu không đóng hết. **Công thức tam giác hóa vá và thuật toán làm mịn biên chưa tìm thấy.** Không tìm thấy BSR đóng đáy hàm quét (cắt phẳng/đùn đáy) trước offset/máng.

## 2. Phương pháp triển khai (nguồn nhãn `method_source`)

- Lỗ nhỏ (đường kính vòng ≤ `max_hole_diameter_mm`): sát luồng BSR ("Hole Diameter" là tham số bắt buộc) — `vtkFillHolesFilter` (Slicer/VTK C++, `HoleSize` = đường kính/2) hoặc quạt trọng tâm numpy khi không có VTK; vòng 3 đỉnh = 1 tam giác. Đường kính vòng = 2 × khoảng cách lớn nhất từ trọng tâm vòng.
- Vòng lớn (đáy cắt của hàm quét): phương án **IVN, không có bằng chứng BSR** — đùn vòng dọc pháp tuyến mặt phẳng khớp nhất (SVD, hướng ra xa thân) tới mặt phẳng cách điểm xa nhất `base_extrusion_depth_mm`, rồi nắp quạt. (Thử đùn theo hướng tâm lưới→tâm vòng làm lưới tự cắt, số quấn=2, offset từ chối; PCA khắc phục.)
- Chưa làm "clean and smooth boundary" của BSR (chưa có công thức).
- Tiền xử lý: gộp đỉnh trùng tọa độ tuyệt đối + bỏ mặt đỉnh lặp (4 mặt/scan trong ca thật); bỏ thành phần liên thông nhỏ (`min_component_faces`).
- Fail closed (`IOSCloseError`): đầu vào không đa tạp/định hướng, kết quả còn cạnh biên / cạnh có hướng lặp / mặt diện tích 0, thể tích ≤ 0, số vòng lớn > `max_base_loops`, diện tích vá/diện tích gốc > `max_filled_area_fraction`.
- Preset `config/presets/ios_close_ivn.json`: `preset_source = "ivn_estimated_no_bsr_formula"`; mọi giá trị là tham số mở chờ bác sĩ xác nhận (30 mm, đùn 8 mm, 1 vòng đáy, tỉ lệ vá ≤ 4,0). Tỉ lệ vá lớn (2–3×) là bình thường: nắp đáy lớn hơn diện tích bề mặt hàm.

## 3. Giới hạn đã biết

- Euler χ báo cáo thật (mandible χ=-7, maxilla χ=1 trên ca thật): lưới gốc có tay cầm/đỉnh thắt; chỉ ép χ=2 khi đầu vào đơn giản (test giải tích).
- Chưa kiểm tự cắt toàn cục; offset (`signed_distance_grid`) là cổng kiểm cuối (từ chối nếu số quấn ngoài {0,1}).
- Bằng chứng lâm sàng: không có. Lưới đóng chỉ dùng cho CAD, không dùng đo xương/đăng ký.

## 4. Benchmark thật (3D Slicer 5.8 Python, máy dev, máy đang tải do agent khác chạy pytest; giây wall-clock)

Xem `outputs/agent_mailbox/to_claude/A11-07_DONE.md` cho bảng số. Kết luận: bước đóng (≈2 s cho ~0,5 triệu mặt) nhỏ hơn nhiều so với SDF/offset (≈26 s); `vtkFillHolesFilter` không nhanh hơn numpy (chi phí chuyển mảng; vòng biên + validate chiếm thời gian) và trên 1/2 scan cho mặt vá sai chiều ở vòng thắt (phải lật vá bằng `_orient_patches`, vẫn còn 4 cạnh trùng hướng) => `backend="auto"` chọn numpy; VTK chỉ khi yêu cầu tường minh (fail closed nếu kết quả không hợp lệ). Không tuyên bố VTK nhanh hơn.

Chạy benchmark: `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IVN_REPO=<repo> IVN_BENCH_MESHES="a.ply;b.ply" Slicer --no-splash --no-main-window --python-script scripts/bench_a11_07_ios_close.py --exit-after-startup` (đặt UTF-8, nếu không Python của Slicer đọc file có tiếng Việt như ASCII và lỗi UnicodeDecodeError).

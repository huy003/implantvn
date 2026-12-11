# A10-06 + A10-07 DONE — Parity Đợt 1
- Nhánh `team/A10-06`. Thư A10-06 của đợt Python 3.9 còn trong lịch sử tại `9cf7e03`.
- `ivn.guide_pipeline.run_guide_pipeline` nối đóng IOS → kiểm undercut và dấu theo hàm → CSG thân, cửa sổ, sleeve → `guide.stl` + `metadata.json` trong thư mục xuất mới.
- Nạp hai preset hiện có, giữ nguồn và xác nhận bác sĩ. Artifact `RESEARCH ONLY`, `ESTIMATED`, `draft`. Ngưỡng undercut do người gọi nhập. Dùng ROI của footprint ở lớp CAD, đóng trên lưới đầu vào.
- Bước 7 dùng `attach_guide_export_panel(layout, session)` hoặc `register_guide_export_step(session)`. Phần gắn vào shell do Lead thực hiện.
- Tái dùng R-F/K18 (CSG), R-H/K22 (dấu hướng lắp, epsilon) và R-02/A11-05 (cửa sổ/hốc) sau khi đối chiếu DenCT.
- Hai suite synthetic trong venv đạt `6 passed in 7.08s`. Portability báo `OK: 0 portability violations found.`
- Synthetic trên Slicer 5.8.1 `python-real` (Python 3.9.10, VTK 9.2) đạt `6 passed in 5.24s`. Phantom hở dùng `vtkFillHolesFilter` + `flying_edges` trong 1,729 s. Phantom kín dùng `flying_edges` trong 1,523 s. Cả hai xuất 9.096 tam giác, STL đọc lại khớp float32.
- Model MRML có transform cứng và MarkupsClosedCurve thật xuất qua VTK trong 1,256 s.
- Phantom dùng preset thử riêng cho hộp nhỏ. Slicer GUI báo lỗi PasteBoard khi khởi động trong sandbox. Chưa bấm widget trên GUI, chưa chạy Windows hay ca thật.

| Đại lượng phantom | Giải tích | Đo |
|---|---:|---:|
| Diện tích vá / thể tích IOS / tỉ lệ undercut | 36 mm² / 288 mm³ / 0 | 36 mm² / 288 mm³ / 0 |
| Winding tại tâm cửa sổ, nắp cạnh, trục khoan, hốc trên, vai dưới | 0, 1, 0, 0, 1 | 0, 1, 0, 0, 1 |

# THIRD_PARTY.md
| Thành phần | Version/commit | License code | License weights/data | Dùng ở | Ghi chú |
|---|---|---|---|---|---|
| numpy, scipy, pydicom, matplotlib | xem requirements | BSD/MIT | — | ivn.geom | |
| 3D Slicer | ≥ 5.8 | BSD-style Slicer | — | UI, seg edit | |
| DentalSegmentator | 90e1ecc (2026-11-24) | Apache-2.0 | CC BY 4.0 (Zenodo 10829674) | WP-04a | CPU-only trên Apple Silicon |
| SlicerAutomatedDentalTools | 73af787 (2026-11-30) | BSD-style | từng release — chưa xác minh | WP-07 | AREG_IOSCBCT |
| ToothSeg (tùy chọn) | b29d101 | Apache-2.0 | CC BY 4.0, train trên ToothFairy2 | WP-02, K20 (`ivn/fdi_assign.py`) | chỉ nghiên cứu nội bộ; K20: ý tưởng DP min-cost FDI (`assign_mincost_tooth_labels.py`), mã viết lại độc lập, không dùng weights; giữ bản quyền gốc (LICENSE Apache-2.0 của repo ToothSeg, không có NOTICE) |
| SlicerAutomatedDentalTools (AREG_IOSCBCT) | ceebe4e (2026-12-07) | 3D Slicer License v1.0 (BSD-style) | không dùng weights/dữ liệu | K19 `ivn/reg_crown.py` | Chỉ lấy ý tưởng chọn đỉnh thân răng (`AREG_IOSCBCT.py:545-576`); code numpy viết độc lập, KHÔNG chép mã. Đã đọc và đối chiếu `:40-125,191-460,462-803,835-1008` (K19.md) |
| Dental-CBCT-Viewer ("DenCT") | 3251032 | MIT (© 2026 Zoltán Dul) | — | K19 (chỉ đối chiếu) | `src/core/registration.ts:96-348` đọc để so với ICP của reg.py; KHÔNG dùng code (TypeScript, thử mô phỏng ICP cắt tỉa cho kết quả không ổn định) |
| DentCraft (port thuật toán sang numpy, không thêm dependency) | 70882f9 (2026-11-16) | MIT OR Apache-2.0 | không có weights | `ivn/margin_line.py` (K21) | port từ `crates/dentcraft-design/src/margin.rs`, `dentcraft-mesh/src/{curvature,path,smooth}.rs`: chi phí k1 khử nhiễu, chuẩn hóa phân vị 95, đường Dijkstra có chặn đỉnh; giữ ghi nguồn trong docstring; không port hành lang góc/propose/follow/region; lệch nhỏ so với Rust: k1 dự phòng dùng H lưới gốc (Rust: lưới đã làm mịn), ngưỡng suy biến khớp |det| > 1e-14 tr^3 |
| Dental-CBCT-Viewer (DenCT) | 3251032 (2026-11-23) | MIT | — | WP K18 (`ivn/guide_body.py`) | Chỉ đọc tham khảo thuật toán (guideBuilder/guideGeom/guideValidate: union − kênh, túi sleeve, kiểm in). KHÔNG port mã trong K18; nếu sau này port `planSleeveSeat`/`validateGuide` phải giữ header MIT + ghi tên tại đây |
| Slicer-FSP | e016978 | không có file LICENSE (README ghi Apache-2.0) | — | WP K18 | Chỉ tham khảo thuật toán bằng lời (clip theo đường cong, Hollow, Margin); KHÔNG chép mã; muốn dùng mã phải báo Owner quyết |
| DentCraft crates/dentcraft-design/src/axis.rs | 70882f9 | MIT OR Apache-2.0 | — | K22 (`ivn/insertion.py`) | Chỉ tham khảo ý tưởng (tia che khuất, độ sâu ngang, tìm trục nón); KHÔNG port code; viết độc lập |
| Slicer-FSP RegisterModule.py | e016978 | không có LICENSE | — | K22 | Chỉ đọc (undercut theo góc pháp tuyến); không dùng code |
| DentCraft crates/dentcraft-design/src/inner.rs (`gap`) | 70882f9 | MIT OR Apache-2.0 | — | K23 (`ivn/crown_bottom.py`, `smoothstep_s`) | Chỉ công thức khe smoothstep (3 dòng) viết lại độc lập bằng numpy; KHÔNG port lưới độ cao 2D của inner.rs. Giữ ghi nguồn trong docstring |

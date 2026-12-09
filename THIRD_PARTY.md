# THIRD_PARTY.md
| Thành phần | Version/commit | License code | License weights/data | Dùng ở | Ghi chú |
|---|---|---|---|---|---|
| numpy, scipy, pydicom, matplotlib | xem requirements | BSD/MIT | — | ivn.geom | |
| 3D Slicer | ≥ 5.8 | BSD-style Slicer | — | UI, seg edit | |
| DentalSegmentator | 90e1ecc (2026-11-24) | Apache-2.0 | CC BY 4.0 (Zenodo 10829674) | WP-04a | CPU-only trên Apple Silicon |
| SlicerAutomatedDentalTools | 73af787 (2026-11-30) | BSD-style | từng release — chưa xác minh | WP-07 | AREG_IOSCBCT |
| ToothSeg (tùy chọn) | b29d101 | Apache-2.0 | CC BY 4.0, train trên ToothFairy2 | WP-02 | chỉ nghiên cứu nội bộ |
| DentCraft (port thuật toán sang numpy, không thêm dependency) | 70882f9 (2026-11-16) | MIT OR Apache-2.0 | không có weights | `ivn/margin_line.py` (K21) | port từ `crates/dentcraft-design/src/margin.rs`, `dentcraft-mesh/src/{curvature,path,smooth}.rs`: chi phí k1 khử nhiễu, chuẩn hóa phân vị 95, đường Dijkstra có chặn đỉnh; giữ ghi nguồn trong docstring; không port hành lang góc/propose/follow/region; lệch nhỏ so với Rust: k1 dự phòng dùng H lưới gốc (Rust: lưới đã làm mịn), ngưỡng suy biến khớp |det| > 1e-14 tr^3 |

# THIRD_PARTY.md
| Thành phần | Version/commit | License code | License weights/data | Dùng ở | Ghi chú |
|---|---|---|---|---|---|
| numpy, scipy, pydicom, matplotlib | xem requirements | BSD/MIT | — | ivn.geom | |
| 3D Slicer | ≥ 5.8 | BSD-style Slicer | — | UI, seg edit | |
| DentalSegmentator | 90e1ecc (2026-11-24) | Apache-2.0 | CC BY 4.0 (Zenodo 10829674) | WP-04a | CPU-only trên Apple Silicon |
| SlicerAutomatedDentalTools | 73af787 (2026-11-30) | BSD-style | từng release — chưa xác minh | WP-07 | AREG_IOSCBCT |
| ToothSeg (tùy chọn) | b29d101 | Apache-2.0 | CC BY 4.0, train trên ToothFairy2 | WP-02 | chỉ nghiên cứu nội bộ |
| Dental-CBCT-Viewer (DenCT) | 3251032 (2026-11-23) | MIT | — | WP K18 (`ivn/guide_body.py`) | Chỉ đọc tham khảo thuật toán (guideBuilder/guideGeom/guideValidate: union − kênh, túi sleeve, kiểm in). KHÔNG port mã trong K18; nếu sau này port `planSleeveSeat`/`validateGuide` phải giữ header MIT + ghi tên tại đây |
| Slicer-FSP | e016978 | không có file LICENSE (README ghi Apache-2.0) | — | WP K18 | Chỉ tham khảo thuật toán bằng lời (clip theo đường cong, Hollow, Margin); KHÔNG chép mã; muốn dùng mã phải báo Owner quyết |

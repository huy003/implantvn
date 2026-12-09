# THIRD_PARTY.md
| Thành phần | Version/commit | License code | License weights/data | Dùng ở | Ghi chú |
|---|---|---|---|---|---|
| numpy, scipy, pydicom, matplotlib | xem requirements | BSD/MIT | — | ivn.geom | |
| 3D Slicer | ≥ 5.8 | BSD-style Slicer | — | UI, seg edit | |
| DentalSegmentator | 90e1ecc (2026-11-24) | Apache-2.0 | CC BY 4.0 (Zenodo 10829674) | WP-04a | CPU-only trên Apple Silicon |
| SlicerAutomatedDentalTools | 73af787 (2026-11-30) | BSD-style | từng release — chưa xác minh | WP-07 | AREG_IOSCBCT |
| ToothSeg (tùy chọn) | b29d101 | Apache-2.0 | CC BY 4.0, train trên ToothFairy2 | WP-02, K20 (`ivn/fdi_assign.py`) | chỉ nghiên cứu nội bộ; K20: ý tưởng DP min-cost FDI (`assign_mincost_tooth_labels.py`), mã viết lại độc lập, không dùng weights; giữ bản quyền gốc (LICENSE Apache-2.0 của repo ToothSeg, không có NOTICE) |

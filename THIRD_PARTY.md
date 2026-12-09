# THIRD_PARTY.md
| Thành phần | Version/commit | License code | License weights/data | Dùng ở | Ghi chú |
|---|---|---|---|---|---|
| numpy, scipy, pydicom, matplotlib | xem requirements | BSD/MIT | — | ivn.geom | |
| 3D Slicer | ≥ 5.8 | BSD-style Slicer | — | UI, seg edit | |
| DentalSegmentator | 90e1ecc (2026-11-24) | Apache-2.0 | CC BY 4.0 (Zenodo 10829674) | WP-04a | CPU-only trên Apple Silicon |
| SlicerAutomatedDentalTools | 73af787 (2026-11-30) | BSD-style | từng release — chưa xác minh | WP-07 | AREG_IOSCBCT |
| ToothSeg (tùy chọn) | b29d101 | Apache-2.0 | CC BY 4.0, train trên ToothFairy2 | WP-02 | chỉ nghiên cứu nội bộ |
| SlicerAutomatedDentalTools (AREG_IOSCBCT) | ceebe4e (2026-12-07) | 3D Slicer License v1.0 (BSD-style) | không dùng weights/dữ liệu | K19 `ivn/reg_crown.py` | Chỉ lấy ý tưởng chọn đỉnh thân răng (`AREG_IOSCBCT.py:545-576`); code numpy viết độc lập, KHÔNG chép mã. Đã đọc và đối chiếu `:40-125,191-460,462-803,835-1008` (K19.md) |
| Dental-CBCT-Viewer ("DenCT") | 3251032 | MIT (© 2026 Zoltán Dul) | — | K19 (chỉ đối chiếu) | `src/core/registration.ts:96-348` đọc để so với ICP của reg.py; KHÔNG dùng code (TypeScript, thử mô phỏng ICP cắt tỉa cho kết quả không ổn định) |

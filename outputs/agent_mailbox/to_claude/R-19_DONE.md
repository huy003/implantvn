# R-19 · BlueSkyPlan phần A · team/R-19
Hồ sơ docs/research/R-19_blueskyplan_partA_l3.md và docs/research/R-19_new_gaps.json có 7 mục cần kiểm độc lập.
TRACKER_IDS: BSR-SLICE-DICOM BSR-SEG-AIRWAY BSR-MESH-REPAIR BSR-WIZARD-BITE-CATALOG BSR-VNS-BITE-UNCLASSIFIED
BSR_READ: /Users/dinhphuhuy/Desktop/blue/ gồm x/kb/exhaust/inspect_db.py, x/tech/functions.sqlite immutable=1, x/tools/output/inventory/unique_binaries.csv, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/ và 01_Original_Archive-004.7z. BlueSkyPlan.exe 5.1.1.1 khớp SHA-256, VA 0x140942940, 0x140948420, 0x141228850, 0x140c70680, 0x140d56430, 0x140a12e30, 0x14023c890, 0x1409b22e0.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm DentCraft/crates/dentcraft-mesh/src/bvh.rs:279–301, Dental-CBCT-Viewer/src/core/dicomLoader.ts:139,200, ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py:46–56, mouthtwin/src/features/pipeline/model/segModel.ts:84–89. Chi tiết 13 kho trong hồ sơ.
BSR_VS_OSS: Giữ BSR làm chuẩn mô tả. Khi B=C khác A, nhánh hòa của BSR chọn BC dài 0. Đề xuất kiểm độc lập phép chiếu lên đủ ba cạnh của DentCraft. Giữ cổng lưới kín và kiểm spacing của IVN.
GENERALIZATION: 39 tổ hợp thứ tự đỉnh và tư thế cứng, 33 khoảng cách đúng và 6 NaN kèm ValueError ở hàm min khi A=B khác C. Probe spacing hai khung và đủ 32 mã FDI. Không thay G1–G3.
Đối chiếu 11 lô với manifest, khớp 288/288 lớp (256 L2, 32 L3) và 176/176 FUN một bước ≥2500 B (165 L2, 11 L3). Tổng 464 khóa wp=R-19, 0 L1 trong phạm vi, 1.558 FUN ngoài bộ lọc. Không ghi lại manifest.
PYTHONPATH=$PWD, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-19/ivn/__init__.py
Chỉ tài liệu và probe tổng hợp. Không sửa runtime hoặc tracker. Lần tiếp tục không chạy full pytest hay ca Slicer. Chờ kiểm chéo độc lập, chưa nghiệm thu lâm sàng.

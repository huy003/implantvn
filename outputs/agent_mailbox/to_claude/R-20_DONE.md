# R-20 — Phân tích tĩnh BlueSkyPlan.exe phần B
Hồ sơ docs/research/R-20_blueskyplan_partB_l3.md và docs/research/R-20_new_gaps.json gồm 463 dòng bằng chứng và 5 điểm cần kiểm độc lập.
TRACKER_IDS: BSR-SLICE-DICOM BSR-SEG-AIRWAY BSR-MESH-REPAIR BSR-WIZARD-BITE-CATALOG BSR-VNS-BITE-UNCLASSIFIED
BSR_READ: /Users/dinhphuhuy/Desktop/blue/ gồm x/kb/exhaust/inspect_db.py, x/tech/functions.sqlite?immutable=1, x/tools/output/inventory/unique_binaries.csv, BlueSkyPlan_Anatomy/report.json và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe. VA 0x1406fbc80, 0x14095f1d0, 0x14095f290, 0x140b5ab40, 0x140b5c350. SHA-256 khớp inventory.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm Dental-CBCT-Viewer/src/core/guideGeom.ts:233–258, guideValidate.ts:90–128, DentCraft/crates/dentcraft-mesh/src/decimate.rs:87–102,221–245 và Slicer-FSP/Modules/RegisterModule/RegisterModule.py:503–528.
BSR_VS_OSS: BSR xác định bốn DriverLength trừ GT Offset, đính chính R16-GUIDE-METAL-LIP. Giữ tách LipSpec và drill kit. DentCraft gợi ý kiểm BVH riêng vì trọng số diện tích BSR làm đổi đơn vị quadric.
GENERALIZATION: D(O) hai float kề 4,3 và O=12,5 cho H=8,607 hoặc 0,141. H=1/res không bật chặn ở generator. Hai tam giác cạnh 1 và 2 cho Qzz ImplantVN 1/1, theo diện tích 0,5/2. Không đổi G1–G3.
Manifest 11 lô đã so từng khóa, mức và note. cls 287/287 (254 L2, 33 L3), FUN một bước ≥2500 B 176/176 (164 L2, 12 L3), hai mục đầu dựa trên assembly. Còn 1557 FUN ngoài bộ lọc.
Import ivn từ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-20/ivn/__init__.py.
python -m pytest -q -n 3 --dist loadfile → 3130 passed, 39 skipped, 46 warnings in 775.13s.
Chỉ tài liệu, giữ nguyên tracker theo giao việc. Chưa chạy hai ca Slicer hay nghiệm thu lâm sàng. Cần kiểm chéo độc lập.
python scripts/check_wp_gate.py --wp R-20 --base main → OK.

# R-26 — Nghiên cứu tĩnh, KHÔNG đạt 100% L2; chờ kiểm chéo độc lập
Hồ sơ: docs/research/R-26_blueskyplan_last_classes_funA.md, docs/research/R-26_new_gaps.json (2 gap).
TRACKER_IDS: BSR-SLICE-DICOM BSR-SEG-AIRWAY BSR-MESH-REPAIR BSR-WIZARD-BITE-CATALOG
Lớp 285: L3 1, L2 275, L1 9. FUN_* >= 500B 1369: L2 129, L1 1234, giữ mức cũ >= L2 6.
Còn lại: 1234 hàm và 9 lớp mới ở L1 (digest chuỗi/call), cần đợt đọc tiếp; không coi shard này đã vét xong.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite (immutable=1); x/kb/findings/R_B_registration_safety_L3.md (mục 1.4); 01_Original_Archive-004.7z (.rdata BlueSkyPlan.exe); 0x14096d9e0, 0x1407ebe50, 0x1407d4410, 0x1405e86f0, 0x1405e8c40, 0x140bacf40, 0x1402f3970.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ dentistry-implant-planner/dentistry/implants.py, dentistry-implant-planner/dentistry/plan_safety.py (grep hằng margin), DentCraft/crates/dentcraft-case/src/case.rs.
BSR_VS_OSS: BSR hơn OSS đã đọc ở cảnh báo lệch catalog và tương thích drill kit. Giữ IVN ở ngưỡng check implant (bắt buộc truyền, không lấy margin cố định của OSS).
Gap: R-26-01 đối chiếu catalog khi mở lại plan (mở rộng phát hiện scanbody ở R-21 sang implant/abutment/pin); R-26-02 cổng tương thích drill kit.
Đã mark coverage_manifest qua coverage.py mark-batch (wp R-26).
Không sửa ivn/, slicer/, tracker. Không chạy binary BSR, pytest, PythonSlicer, ca mẫu; chưa nghiệm thu lâm sàng.

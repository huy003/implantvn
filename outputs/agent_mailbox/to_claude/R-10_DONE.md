# R-10 · Audit tĩnh 13 repo OSS tại team/R-10
Bằng chứng và bảng quyết định trong docs/research/R-10_oss_vs_bsr_deep_audit.md (nền IVN 83777a0).
TRACKER_IDS: OSS-DENTISTRY-PLANNER, OSS-DCV, OSS-SLICER-FSP, OSS-SADT, OSS-DENTCRAFT, OSS-PANO-SEG-CROWN
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite (BSP!0x140b2eb30, 0x1402ca560, 0x140bad360, 0x140b13140, 0x140bbeb50, 0x140d66fe0, CAD!0x180cac380, 0x180106b10), x/kb/findings/R_{B,C,E,F,G,G2}*, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe (0x1402cb126 → 0x14279f918 = 30.0).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm dentistry-implant-planner/dentistry/plan_safety.py, Dental-CBCT-Viewer/src/core/guideGeom.ts, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py, SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py, DentCraft/crates/dentcraft-mesh/src/bvh.rs và 8 repo §6. Dossier ghi pin, file và dòng từng nguồn.
BSR_VS_OSS: BSR_FLOOR cho FSP vì S ∪ (S ∩ E) = S. HYBRID cho 5 nhóm còn lại. Giữ cận hình học IVN và ICP hai dấu, ưu tiên QC đứt ống theo bên, xoang cắt cụt và từng landmark trên men.
GENERALIZATION: §1–6 nêu đáp án và test đề xuất cho đảo cung, sát ngưỡng, affine xiên, cổ nối, cạnh chung, hai pose cạnh tranh và thiếu dữ liệu. Chưa chạy các test đề xuất.
Mức DECODED_L3, ported_to chỉ đối chiếu mã có sẵn. Không sửa runtime, không nhập mã, weights hay tài sản. Không chạy pytest, Slicer, ca mẫu hoặc nghiệm thu lâm sàng theo phạm vi nghiên cứu.
Cổng trước commit dùng check_portability.py và check_wp_gate.py --wp R-10.

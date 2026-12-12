# R-12 · Nghiên cứu tĩnh CAD, Worker và Launcher · team/R-12
TRACKER_IDS: BSR-MESH-REPAIR BSR-COLLISION BSR-GUIDE-CURVE-DS BSR-SLICE-DICOM OSS-DENTCRAFT
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/RESEARCH_STANDARD.md, x/tech/functions.sqlite immutable, x/metadata/export/*/assembly.tsv, x/tools/output/logs/BSP_CAD.dll_0A36E0CD3BAC.log, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z (CAD!0x1800bc070, 0x18009f7c0, Worker!0x1400ecaf0, 0x140067bd0, Launcher!0x1403c00a0, 0x140757960).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm DentCraft/crates/dentcraft-design/src/contacts.rs và margin.rs, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py, Dental-CBCT-Viewer/src/core/registration.ts, SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py, CrownBench/evaluators.py, CrownFusion/train_ae.py và đối chiếu §6.
BSR_VS_OSS: Dùng vòng có trọng số và luồng scanbody BSR làm mốc. Giữ kiểm pose cạnh tranh và manifold IVN, đối chứng bằng landmark AREG và cụm tiếp xúc CrownBench. Chưa có benchmark để thay thuật toán.
GENERALIZATION: _ks_updates trên ba chiều cao × ba góc xoay và tịnh tiến, sai số tối đa 2.23e-16 trở xuống. Chỉ probe IVN, không phải L4 BSR.
Manifest mark-batch 4213 khóa R-12, đọc lại còn 0/2572 mục chính và 0/1641 FUN chưa khảo sát. 47 L3, 12 L2, 4154 L1.
Delta Launcher 531 RTTI (413 tên) + 62 hàm, bằng chứng lưu trong docs/research/R-12_new_gaps.json. Không đưa class Launcher vào bảng functions.
Hồ sơ docs/research/R-12_bsr_exhaustion_bspcad_worker.md. Còn mở ý nghĩa score qua Worker 0x14003bbe0 chỉ có assembly và đường xuất STL đầy đủ của Launcher.
PYTHONPATH trỏ worktree /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-12/ivn/__init__.py. pytest -q tests/test_check_wp_gate.py → 6 passed.
Chỉ sửa tài liệu, giữ nguyên tracker theo phân công. Chưa chạy toàn bộ pytest, Slicer, ca mẫu hay nghiệm thu lâm sàng. Chờ kiểm chéo độc lập.
Cổng trước commit đạt OK với --wp R-12 --base main. check_portability.py báo 0 vi phạm.

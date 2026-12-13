# R-23 — Nghiên cứu tĩnh, chờ kiểm chéo độc lập
Hồ sơ docs/research/R-23_p2_p3_exhaustion_l3.md và docs/research/R-23_new_gaps.json (4 chênh lệch).
TRACKER_IDS: BSR-MESH-REPAIR BSR-COLLISION BSR-GUIDE-CURVE-DS BSR-SLICE-DICOM BSR-WIZARD-BITE-CATALOG
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G_verification.md, x/tech/functions.sqlite immutable=1, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z (.rdata và asm BP 140ded380/14121dd20, CAD 180ca7df0/180caef40/180cac180/18025fee0, SP 140587e10/14099eb60).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ DentCraft/crates/dentcraft-design/src/{margin,contacts,inner}.rs, DentCraft/crates/dentcraft-io/src/stl.rs, Dental-CBCT-Viewer/src/core/dicomLoader.ts, Slicer-FSP/Modules/OralSurgModuleHome/OralSurgModuleHome.py.
BSR_VS_OSS: BSR xét L>20 và 8 mẫu theo chỉ số ở nhánh một điểm và một chế độ hai điểm. DentCraft cần ≥3 mốc và chặn đỉnh đã dùng. Giữ IVN kiểm vòng quấn, tự cắt, chu vi cấu hình và STL đúng kích thước.
GENERALIZATION: Probe NumPy trên vòng 7/8/10/15/16 đỉnh. Cùng bát giác chèn hai điểm, đổi đầu dãy làm d_min đổi 0,306147 thành 5,656854 qua mốc 2,756289. Probe IVN thêm 6 STL và 3 tình huống rescale.
Đã đối soát manifest 59 lô 30–50. P2 39/39, lớp P3 249/249, hàm tên 1233/1233, FUN 1206/1206. Tổng 2727 khóa R-23 gồm 2657 L2 và 70 L3. Lớp tính theo slot đại diện.
Không ghi khóa R-19…R-22, không sửa tracker, ivn/ hay slicer/. Import từ implantvn-team-wt/R-23/ivn/__init__.py.
Chỉ tài liệu và probe synthetic. Không chạy binary BSR, full pytest, PythonSlicer hay ca mẫu. Chưa nghiệm thu lâm sàng.
Cần kiểm chéo CAD 180caebb3/180cafadc, 180cac1f6/31a và biến thể dời đầu dãy trước khi quyết định chuyển thuật toán.
Kiểm tra trước commit đạt check_wp_gate.py --wp R-23 --base main và check_portability.py (0 vi phạm).

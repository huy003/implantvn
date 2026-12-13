# AUDIT-31: thanh tra A11-31 (3ca34c6): PASS để merge, không có B*; M1–M9 trong docs/audit/AUDIT_A11_31.md
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite CAD!0x180105200, 0x180106b10; BSP!0x141219610, 0x1412196e0 (lướt); x/kb/K1_dicom_dossier.md; docs/research/R-08 mục 3.
OSS_READ: opensource/DentCraft/crates/dentcraft-design/src/margin.rs, crown.rs (@70882f9), LICENSE-MIT; contacts.rs chỉ xem danh sách hàm.
BSR_VS_OSS: Vòng dời/co khớp BSR; công thức bề dày và join_ring khớp DentCraft. Chưa đạt phần signed distance VTK của quyết định R-08 (M1).
GENERALIZATION: tests/test_audit_a1131.py: RLE cụt/thiếu frame, nhiễu, gốc trục lệch, vỏ hở/lộn, thứ tự mặt, co cực đoan.
REAL_CASES: PythonSlicer real_lower + real_upper: DICOM/affine khớp bundle, RLE qua GDCM khớp, PLY/OBJ round-trip khớp, margin một click fail-closed.
Giải va chạm trên răng phân đoạn thật: một lần kiểm chồng lấn 28,7 s (lower) / 4,3 s (upper); chạy trọn không xong trong 10 phút.
Trước khi nối giải va chạm vào luồng: sửa M1 (tốc độ) và M2 (bờ cổ lệch, không trần co/dời).
Test nhánh: 210 passed, 1 skipped, 5 xfailed. Cây merge main: 559 passed, 3 skipped, 5 xfailed; merge-tree không xung đột; portability OK.
Chưa chạy: full suite, GUI Slicer, Windows, lâm sàng. Không sửa file sản phẩm.

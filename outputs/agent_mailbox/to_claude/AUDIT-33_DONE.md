# AUDIT-33 · team/AUDIT-33 · Thanh tra A11-33 (`6360a31`): PASS WITH FINDINGS
Báo cáo: docs/audit/AUDIT_A11_33.md. Probe: tests/test_audit_a1133.py. Không sửa code sản phẩm.
M1 (lớn): RidgeProbe, RidgeLiftPlanSpec, load_fsp_catalog, compare_catalog_rankings chưa có nơi gọi trong pipeline/UI. lift.note không hiện. Tracker ghi ported_to rộng hơn thực tế.
M2 (vừa): mask xoang chạm FOV, trước trả thể tích + UNKNOWN, nay từ chối nâng xoang, thông báo tiếng Anh. DONE A11-33 không nêu.
M3 (nhỏ): số nguyên JSON cực lớn ném OverflowError (xfail).
Lead cần quyết: M1 (mở WP nối UI) và M2 (giữ từ chối hay trả ESTIMATED).
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/{R_C_seg_bone_L3.md §B,R_I_verification.md}, x/kb/K5_sinus_graft_bone_dossier.md, x/tech/functions.sqlite 0x140ee9b30 0x140ee7d50 0x140952d80 (chỉ xác nhận có mặt). Chưa đọc lại archive 7z.
OSS_READ: opensource/dentistry-implant-planner/dentistry/ridge.py, Dental-CBCT-Viewer/src/core/boneQuality.ts, Slicer-FSP/Modules/GenericImplCreator/GenericImplCreator.py + 3 JSON.
REAL_CASES: PythonSlicer/Slicer 5.8.1: real_lower PASS và real_upper PASS (e2e STL/PDF nháp; probe tạm Bước 7→5 hồ sơ GV, GV một điểm, RidgeProbe).
pytest toàn bộ `-n 4`: 3386 passed, 41 skipped, 6 xfailed. Nhóm liên quan trên cây gộp main 376c827: 351 passed, 3 xfailed.
Chỉ kiểm kỹ thuật trên macOS. Chưa kiểm Windows, chưa nghiệm thu lâm sàng.

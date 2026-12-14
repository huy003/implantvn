# AUDIT-V215 · VERDICT: PASS (P0 0 · P1 0 · P2 3) · đối tượng team/V2-15 706e816
Phạm vi 706e816: đúng 7 tệp, không đụng ivn/, guide_export_*, session_panel.py. Không sửa mã sản phẩm, không push.
Probe tests/test_audit_v215.py: affine det<=0/shear, 0/2 series DICOM, lát lệch 2 mm, IOS hở/đảo mặt/NaN/phản chiếu/sai đơn vị, FDI sai hàm.
Probe atomic & quyền: lỗi rename/replace & thiếu SHA giữ nguyên ca cũ; hủy worker cũ & bỏ kết quả muộn; thiếu model không sinh mask giả.
Probe phiên & cách ly: chặn lưu/mở .ivnsess.json với LOCAL_CLINIC_CBCT; không tự duyệt ReviewGraph; python-real con xóa PYTHONHOME/PYTHONPATH.
P2 (không chặn): trailing pathsep khi PYTHONPATH rỗng (clinic_case_import.py:178), ẩn stderr con, nhãn nút Nạp ca mẫu & is_ai_actor nền.
REAL_CASES: Slicer 5.8.1 UTF-8 trên real_lower/real_upper: slicer_l5_widgets_check, slicer_chairside_check, slicer_e2e_real_chain, test_v2_15 PASS.
Pytest 9 tệp (-q -n 1, 1 luồng BLAS): 129 passed in 11.48s. check_portability 0 vi phạm. check_wp_gate --wp AUDIT-V215 --base team/V2-15 OK.
Chi tiết: docs/audit/AUDIT_V215.md. Chưa chạy Windows/full suite/nnU-Net thật trong lượt thanh tra này.

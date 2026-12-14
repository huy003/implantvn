VERDICT: PASS
# AUDIT-V204 · team/V2-04 (a540aaa, gốc fefbab5) · 14/12/2026 · 0 P0, 0 P1, 2 P2
Báo cáo: docs/audit/AUDIT_V204.md. Probe: tests/test_audit_v204.py. Không sửa code sản phẩm.
P2-1: check_jaw_orientation dùng any() nên 1 trục đảo lẫn trong nhiều implant vẫn CONSISTENT (chỉ qua API, panel truyền 1 implant).
P2-2: kéo điểm đường viền (ClosedCurve) không đổi MTime nên panel giữ kết quả cũ; trục thủ công chỉ cập nhật khi có refresh. Xuất lại vẫn đọc và đo mới.
A11-18 (dòng 24 V2-04_DONE): tái hiện y hệt trên fefbab5, 7/8 ở cả gốc và HEAD. Có sẵn từ gốc.
slicer_l5_widgets_check.py hỏng từ A11-33 (đổi nhãn đo), không thuộc V2-04, cần WP sửa script.
BSR_READ: BlueSkyPlan.exe (SHA 7427c840 khớp) hằng 14279f450/f578/f388/f0f8/f1d8; functions.sqlite 140275540/140269860/140b2b240/140b2f340; K3, K8 dossier.
OSS_READ: opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts, implantGeometry.ts.
BSR_VS_OSS: ngưỡng hàm V2-04 khớp BSR; cổng sleeve-mô hình chặt hơn OSS (OSS không kiểm).
GENERALIZATION: tiếp xúc vành 0/±1e-6 với pose ngẫu nhiên, 1500+160 tứ diện so chuẩn lồi độc lập: 0 CLEAR giả.
REAL_CASES: PythonSlicer UTF-8 real_lower/real_upper: hở 0,5 mm (cận dưới 0,4307/0,4406), STL kín 1 mảnh 0 tự cắt; ±1e-6 đúng dấu; xuyên, sai/thiếu hàm, đảo trục đều chặn không xuất.
Slicer 5.8.1 Qt/MRML: slicer_e2e_real_chain PASS 2 ca; chuỗi Bước 4→7 kéo pose/sửa đường kính xóa kết quả PASS 2 ca; không bước nào approved.
pytest -n 2: nhóm guide 180 passed, 2 skipped; nhóm panel/kit/audit 210 passed, 2 xfailed. Không chạy full suite.
check_portability.py OK. Chưa chạy Windows, chưa nghiệm thu lâm sàng.

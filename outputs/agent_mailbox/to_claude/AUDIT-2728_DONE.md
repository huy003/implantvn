# AUDIT-2728 · thanh tra A11-27 / A11-28 (Claude soi Astra)
- A11-27: PASS có điều kiện. M1: gỡ 4 xfail(strict) U1–U4 trong cùng commit merge, nếu không `main` đỏ 4 test.
- A11-28: BLOCKING B1. RBH/axial bị tắt khi mask XƯƠNG chạm biên FOV; `maxilla_skull` của cả hai ca thật đều chạm. Lộ ra khi có nhãn xoang.
- ADVISORY lớn: kiểm đứt ống và inward_p95 chưa nối vào luồng chạy; panel phục hình xóa cả margin/đáy mão làm tay khi đổi FDI/pose.
- Báo cáo: docs/audit/AUDIT_A11_27_28.md · probe: tests/test_audit_a1127_28.py (tự skip trên cây chưa merge).
- Cây gộp cả hai: pytest 3296 passed, 4 failed (XPASS U1–U4), 41 skipped, 3 xfailed; probe mới 10 passed, 5 xfailed.
BSR_READ: không mở lại /Users/dinhphuhuy/Desktop/blue ngoài việc tìm từ khóa trong x/kb/findings/R_B_registration_safety_L3.md (không khớp); đối chiếu qua R-10 §3.
OSS_READ: không mở trực tiếp mã opensource/ (AREG_IOSCBCT.py, plan_metrics.py); chỉ đối chiếu qua trích dẫn file:dòng trong docs/research/R-10_oss_vs_bsr_deep_audit.md.
REAL_CASES: PythonSlicer/Slicer 5.8.1 UTF-8 trên cây gộp, slicer_e2e_real_chain.py PASS real_lower và real_upper; đo mặt FOV mask xương trên cả hai ca.
- Còn mở: chưa bấm mốc men tay trong Slicer, chưa chạy lại slicer_auto_reg_check.py, chưa kiểm Windows, chưa nghiệm thu lâm sàng.

# AUDIT-37 · thanh tra A11-37 (`3f0d814`) · PASS WITH FINDINGS
Báo cáo: docs/audit/AUDIT_A11_37.md. Probe: tests/test_audit_a1137.py. Không sửa code sản phẩm.
B1–B4 đóng đúng đề bài. Biên B2 2,4/2,5 nhận, 2,6 từ chối; B3 599 đánh giá được, 600/601 không.
E1 (cao, hồi quy): bật nâng xoang mà B1 từ chối thì mất RBH tham khảo và độ nhô implant vào xoang.
E2 (vừa–cao): xoang trọn vẹn thông ra mũi bị khóa và báo sai "mặt nạ chạm biên"; chưa kiểm trên ca thật, cần chốt chính sách.
E3 (vừa): ổ nhổ sâu ≥ 3 mm bị từ chối do cửa sổ 2,5 mm và mất cảnh báo ổ nhổ.
Khuyến nghị: sửa E1, E2 trước khi merge.
pytest 9 tệp được yêu cầu: 287 passed, 4 xfailed (strict, E1–E3). Không chạy full suite.
check_portability: 0 vi phạm.
REAL_CASES: PythonSlicer/Slicer 5.8.1 UTF-8 e2e real_lower PASS và real_upper PASS; probe tạm bước xoang trên hai ca không nâng được ca nào (seed giả định).
Chưa chạy Windows, chưa nghiệm thu lâm sàng.

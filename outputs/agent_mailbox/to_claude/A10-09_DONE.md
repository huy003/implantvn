# A10-09 DONE — Save/Open phiên ca và Undo/Redo CAD
- Nhánh `team/A10-09`, BSP-M1-02. Phạm vi gồm logic, panel, unit test và thư này.
- `.ivnsess.json` v1 lưu metadata CBCT_LPS (mm), tham chiếu bundle tương đối, SHA-256 nội dung/manifest và nhật ký ReviewGraph.
- Cổng kiểm schema, transform rigid, danh tính bundle và lịch sử duyệt trước khi mở. Nội dung chứa đường dẫn cục bộ được ẩn.
- Undo/Redo phục hồi snapshot CAD và ghi version mới qua ReviewGraph. Artifact phụ thuộc thành `superseded` và các lần duyệt cũ không được phục hồi bởi Undo/Redo.
- Đối chiếu BSR BSP-M1-02 trong parity matrix và snapshot `CNervesSnapshot` (K2). Dùng bundle/hash và ReviewGraph sẵn có của ImplantVN.
- Lead gắn `attach_session_panel` vào shell, gọi `bind_case` khi đổi ca và `record_edit` ở điểm chốt thao tác. `capture_shell_session` / `restore_shell_session` hỗ trợ nối metadata. Callback scene áp snapshot và chặn observer ghi lại lệnh.
- Test mục tiêu theo yêu cầu: `100 passed in 1.10s`. `scripts/check_portability.py` toàn repo mặc định và ba file Python mới: `0 portability violations`. AST ghép chuẩn Python 3.9 đạt.
- Phantom synthetic, đỉnh implant giải tích ↔ đo (mm): gốc (10.25, −20.5, 42.125) ↔ trùng, dịch (11.5, −23.75, 42.625) ↔ trùng, xoay/đổi cỡ (11.5, −11.75, 32.625) ↔ trùng.
- Smoke nạp lại bundle phantom R46 dựng sẵn đạt. Chờ Lead nối shell/editor và kiểm widget trên Slicer thật. Chưa kiểm Windows hoặc ca thật.

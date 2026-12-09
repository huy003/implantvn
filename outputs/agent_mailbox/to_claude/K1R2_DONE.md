# K1R2 — re-audit (Sonnet) — VERDICT: PASS (còn 2 tồn dư mức thấp)
Kiểm tại c8e6fca. Chạy lại p1..p9 trên py3.14/pydicom3.0.2 và py3.9.6/pydicom2.4.4/numpy1.26.4: không có ngoại lệ thô, không hồi quy. pytest tests/geom + test_schema + case_store/kb_link: 403 passed (cả hai env); case_store 17 passed; check_portability 0 vi phạm.
Đã xác nhận sửa:
- H1: headerless Explicit LE và Implicit LE đúng dữ liệu (py3.14 và py3.9); Explicit BE bị từ chối; PixelData ngắn/dài hơn kỳ vọng (36/48 vs 40 byte) bị từ chối.
- M1: chmod 000 -> "lỗi hệ thống tệp (PermissionError, errno=13)", không lộ đường dẫn; lỗi cắt cụt không lộ tên.
- M2: đuôi `.1980`/`.a` -> "other"; provenance không còn chuỗi PHI.
- M3: MONOCHROME1 không đảo: u12 slope2 icpt-1000 cho [-800,-600,-400,-200] đúng slope*stored+intercept; signed12 giữ nguyên; display_inverted=True.
- M4: file SC cùng SeriesInstanceUID ở đầu/giữa/cuối -> IngestError; SC khác UID thì bỏ qua bình thường.
- L1: `._x.dcm` và file ẩn được bỏ qua; AppleDouble (magic) mang đuôi .dcm được bỏ qua; .dcm rác vẫn lỗi (fail closed). L2: case_id/review_status = UNVERIFIED, schema có enum mới, salt truyền được.
Tồn dư (LOW, không chặn):
- File cùng series nhưng không parse được (hỏng dấu DICM, không đuôi; headerless Implicit BE) vẫn bị bỏ qua âm thầm -> có thể rút ngắn volume ở đầu/cuối; chỉ có mục skipped_files/n_skipped_files. Khuyến nghị fail closed hoặc cảnh báo nếu n_skipped có file không đuôi parse lỗi.
- File ẩn (tên bắt đầu '.') bị bỏ qua vô điều kiện, kể cả khi thực chất là lát CT.
Probe: scratchpad/k1_audit/p1..p9.py.

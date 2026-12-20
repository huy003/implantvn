# S3-CAT-7-FLUSH-STOP — DONE

Quyết định của Owner 20/12/2026: mũi khoan chạm khít (W == total_reach) hợp lệ với cữ cơ khí của hãng (`integrated_collar`, `sleeve_in_sleeve`); `c_stop` (collar in) vẫn cấm. Không thêm dung sai.

- `ivn/catalog.py`: W == R chỉ báo `DRILL_FLUSH_SHOULDER_NO_COLLAR` khi `c_stop`; hai chế độ cữ hãng hợp lệ khi collar vắng/0, collar > 0 báo `DRILL_COLLAR_HEIGHT_MISMATCH`. W < R vẫn chặn mọi chế độ.
- `ivn/drill_protocol.py`: `build_drilling_sequence` dùng cùng quy tắc, so sánh Fraction chính xác.
- Test: `tests/test_s3_cat_5_vendor_mechanics_and_vision_ocr.py` thêm ca cho 3 chế độ.
- Staging Osstem (gitignored, chép tay vào main checkout): TS3S4006S/4506S dài 7 mm; 3 protocol xương bình thường theo EU Cat tr.352–353; tip = Y-Dim + 0.5 mm (tạm tính khoan sâu thêm).
- Kiểm: pytest vùng catalog/drill 458 passed (1 fail do worktree thiếu bundle ca thật, chạy ở main checkout PASS); portability 0.
- Review: Lead đọc diff.

# AUDIT-34 · thanh tra `team/A11-34` (`97506f6`) · **PASS WITH FINDINGS**
Báo cáo: `docs/audit/AUDIT_A11_34.md`. Probe: `tests/test_audit_a1134.py`. Không sửa code sản phẩm.
M1 (hồi quy, fail-closed): trụ có lỗ giữa, click đúng bờ vai nay bị từ chối; `376c827` trả đúng. Nên sửa.
M2: không profile, bờ cổ nghiêng bị dời đủ liều (tới max_move 1 mm), vẫn ESTIMATED; khe bờ một chiều mù với trượt dọc.
M3: chạm khít nghiêng vẫn rơi về đường vét cũ (>150 s trên lưới ~320k mặt). Xử lý M2/M3 trước khi nối UI.
M4 (có từ trước): mép phía thấp của mặt nhai nghiêng 0,10–0,15 trả vòng nhai không lỗi.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite BSP_CAD.dll!0x180105200 (đọc), !0x180106b10 (xác nhận tồn tại).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/contacts.rs và crown.rs (trích đoạn).
BSR_VS_OSS: không đổi code; nhận xét span trộn của DentCraft (≥2·|dời|) an toàn hơn ramp mượn min_wall_mm.
REAL_CASES: PythonSlicer UTF-8, real_lower và real_upper: khối răng từ mask, xuyên 0,008 mm _overlaps 0,17/0,05 s; bộ giải 2,8/2,5 s; chạm khít >150 s cả hai.
Test 7 file: 141 passed, 6 xfailed. check_portability OK.
Toàn bộ suite: 3507 passed, 43 skipped, 6 xfailed (-n 6, 575 s).
Còn mở: chưa chạy GUI, Windows, lâm sàng, test_py39 (dừng giữa chừng); chưa thử merge với main `6617bd7`.

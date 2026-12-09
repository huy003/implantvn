# Knowledge base kỹ thuật (tích lũy theo work package)

Mỗi WP dùng kho BlueSkyResearch (BSR) ghi một file `docs/knowledge/<WP-ID>.md`. Đây là "Technical Encyclopedia" mọc ra từ quá trình phát triển, không phải dự án riêng.

## Quy tắc nguồn gốc (bắt buộc, để chứng minh triển khai độc lập)
1. **Hai lớp tách biệt.** Lớp Discovery (Haiku) truy vấn BSR (function, class/RTTI, pseudocode, call graph, xref, import/dependency) và viết **bản tóm tắt sự kiện kỹ thuật bằng lời**: hành vi, tham số, cấu trúc dữ liệu, luồng xử lý, công thức toán. Không dán pseudocode, không dán hằng số "ma thuật" không giải thích được, không dán tên biến nội bộ ngoài tên class/function công khai (RTTI/export) cần để trích dẫn.
2. Lớp R&D (Sonnet) đọc bản tóm tắt + tài liệu khoa học/mã nguồn mở, **tự thiết kế và viết code**. Căn cứ chính là tài liệu khoa học/mã nguồn mở có trích dẫn; BSR chỉ là bằng chứng "một hệ thống thương mại giải quyết vấn đề này theo hướng X".
3. Mỗi quyết định thiết kế ghi: căn cứ (paper/OSS có link), BSR cho thấy gì (trích dẫn bằng `module!địa_chỉ` hoặc tên class), vì sao chọn/không chọn.
4. Không sao chép mã proprietary. Pseudocode ≠ mã nguồn gốc. Không tuyên bố an toàn lâm sàng.

## Khuôn mỗi file WP (trả lời 7 câu nghiệm thu)
1. ImplantVN trước đây giải quyết thế nào?
2. BSR cho thấy gì? (truy vấn đã chạy, class/function, call graph — dạng tóm tắt)
3. Nguyên lý áp dụng được (công thức, cấu trúc dữ liệu) + nguồn khoa học/OSS
4. Implementation đã đổi/bổ sung (file, hàm)
5. Trước/sau (số đo, test)
6. Bằng chứng (lệnh pytest, đáp án giải tích, benchmark)
7. Giới hạn/rủi ro; phát hiện BSR không áp dụng + lý do

Kho BSR trên Mac: `~/Desktop/blue/x/tech/functions.sqlite` (giải nén từ `05_Technical_Database.7z`), công cụ `~/Desktop/blue/x/tools/scripts/research_query.py`. Không commit dữ liệu BSR vào repo.

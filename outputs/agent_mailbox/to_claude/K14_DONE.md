# K14_DONE - Báo cáo implant: bảng vị trí, cảnh báo an toàn, giới hạn

Nhánh `wp/K14`. Mức kiểm chứng: SYNTHETIC (Mac, py3.14); chưa ca thật/Windows.

- Mới `ivn/report_data.py` (thuần Python, tách render): bảng implant theo vị trí (FDI, hãng/catalog, Ø x L, abutment, trục/góc, độ sâu khoan), bảng khoảng cách an toàn (cận dưới bảo thủ, K10: thân/mũi khoan–ống, implant kề) kèm ngưỡng từ Constraint, bảng cảnh báo, giới hạn từ `KNOWN_LIMITATIONS` (một nguồn).
- `ivn/report_pdf.py`: chèn mục 5.1/5.2/5.3; mục cũ không đổi.
- Schema: chỉ thêm trường tùy chọn (`manufacturer, abutment, drill_depth_mm, sleeve_ref`, `decision.constraints`, `qc.registration_stability`, `implant_sites`); case cũ vẫn validate.
- Hiển thị: khoảng cách floor 2 chữ số (kể cả âm), góc tối đa implant kề ceil; dữ liệu không làm tròn; None/thiếu -> "không đo được"; "không tính được" là cảnh báo, không hiển thị như đạt.
- Không ngưỡng mặc định; ràng buộc hỏng -> cảnh báo. Không đụng sinus.py, planner, decision, safety_link, tests/contracts.
- Test: `tests/test_report_k14.py` 12 passed; test_report_pdf/schema/explain 217 passed.
- Full pytest: xem dòng cuối bên dưới.
- Portability: 0 violations (report_data, report_pdf, test).
- Docs: `docs/knowledge/K14.md`, DECISIONS.md; coverage BSR đã đánh dấu 4 lớp báo cáo.
- Giới hạn: số liệu an toàn phải do caller đưa vào case; ràng buộc áp theo tên metric cho mọi vị trí; chưa có bảng trình tự khoan đầy đủ; chưa kiểm bố cục PDF trên Windows.

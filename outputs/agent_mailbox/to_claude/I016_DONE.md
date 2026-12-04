# I016 DONE — A7-02 Khảo sát đối thủ & tính mới Decision Engine
- Branch: `wp/A7-02` (chưa merge `main`, không sửa code). Model tier: `inherit` (Neon XHigh).
- Mức kiểm chứng: **research/web-verified** (xác minh nguồn gốc qua web search ngày 2026-12-05; không dữ liệu bệnh nhân; không ngưỡng mặc định).
- File tạo mới: `docs/research/I016_decision_support_landscape.md` (62 dòng, ≤3 trang).
- Quy mô nguồn đã xác minh: 24 dòng bảng gồm **9 sản phẩm thương mại** (8 nha khoa + 1 đối chiếu xạ trị RayStation MCO; 9 hồ sơ FDA 510(k)), **11 nhóm bài báo/preprint 2018–2026** (**18 DOI** độc nhất), **4 nhóm patent** (**6 patent/đơn Mỹ** độc nhất); tổng **40 URL** độc nhất; mọi mục thiếu nguồn công khai ghi `KHÔNG ĐỦ`.
- Điểm trùng chính: pipeline CBCT+IOS→AI segmentation→mão ảo→đặt 1 implant đã phổ biến (FDA/CE + nhiều bài 2021–2026); tối ưu hình học đa mục tiêu có ràng buộc cứng đã có dạng lexicographic (Zeng 2026); Pareto không trọng số + học từ hiệu chỉnh chuyên gia đã có ở xạ trị (RayStation MCO; Wheeler 2019 / Foster 2023).
- Khoảng trống hẹp (không thổi phồng): chưa thấy nguồn công khai trong implant nha khoa tích hợp đồng thời (i) sinh đa chiến lược phẫu thuật (implant ngắn/hẹp vs GBR/nâng xoang) kèm định lượng thể tích ghép & chi phí trên CBCT–IOS, (ii) tập Pareto không trọng số + ràng buộc fail-closed có người duyệt, (iii) kho nhật ký hiệu chỉnh-kèm-mã-lý-do bất biến (lưu ≠ đã học ở V1; cần FTO độc lập nếu thương mại hóa).
- Lệnh kiểm lại: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A7-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Kết quả pytest: `85 passed in 2.46s`
TIẾP: Lead kiểm ngẫu nhiên ≥3 nguồn trong I016_decision_support_landscape.md

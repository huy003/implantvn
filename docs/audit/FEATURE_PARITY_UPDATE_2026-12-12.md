# Feature Parity ImplantVN ngày 12/12/2026

Phạm vi Implant gồm **N = 35** tính năng. Mốc gốc là `72c3e11` ngày 10/12 và mốc rà soát là `53f797c` ngày 12/12. Ma trận ghi mã nguồn, commit, kiểm thử, điểm nối và phần còn thiếu theo từng ID. [Ma trận CSV](IMPLANTVN_PARITY_MATRIX_2026-12-12.csv)

## So sánh hai mốc

| Mức tích lũy | 10/12 · `72c3e11` | 12/12 · `53f797c` | Chênh lệch số tính năng |
|---|---:|---:|---:|
| L2+ | 30/35 (85,7%) | 33/35 (94,3%) | +3 |
| L3+ | 28/35 (80,0%) | 33/35 (94,3%) | +5 |
| L4+ | 15/35 (42,9%) | 30/35 (85,7%) | +15 |
| L5+ | 6/35 (17,1%) | 8/35 (22,9%) | +2 |
| L6+ | 3/35 (8,6%) | 4/35 (11,4%) | +1 |
| L7 | 0/35 (0,0%) | 0/35 (0,0%) | 0 |

Tỷ lệ 10/12 lấy từ backlog đã công bố. Ma trận Gemini gốc lưu ngoài Git. Các mức theo ID sử dụng những mức truy được từ backlog và bằng chứng tại `72c3e11`. Năm mức lịch sử tái dựng từ cây mã là M2-02 (L5, MPR nền chạy trong Slicer), M3-02, M4-03 và M7-04 (L0, chưa có chức năng), M7-05 (L2, có đo tiếp xúc làm tiền đề). Tổng theo các dòng khớp mốc đã công bố. Hai dòng M2-02 và M2-03 được chấm lại L4 theo phạm vi tính năng và bằng chứng thao tác cụ thể tại 12/12. Đối với M2-02, bằng chứng runtime bao phủ MPR nền, còn bộ điều khiển reslice theo implant chỉ có probe MRML. Đối với M2-03, mở Bước 2 hiển thị kết quả Pano/CPR đã tính, còn thao tác dựng hoặc sửa cung cần kiểm riêng. [Quy tắc và mốc gốc](../PARITY_BACKLOG.md) · [Walkthrough Slicer](../../scripts/slicer_demo_walkthrough.py)

## Độ phủ theo lớp bằng chứng tại 12/12

| Lớp | Có | Một phần | Không |
|---|---:|---:|---:|
| Có code cho ít nhất một phần chức năng | 33/35 (94,3%) | — | 2/35 (5,7%) |
| Nối pipeline có kiểm thử tích hợp | 30/35 (85,7%) | 3/35 (8,6%) | 2/35 (5,7%) |
| Dùng được trên UI Slicer, có click-through phù hợp | 8/35 (22,9%) | 25/35 (71,4%) | 2/35 (5,7%) |
| Đã chạy thật trên cả `real_lower` và `real_upper`, có kết quả theo tính năng | 6/35 (17,1%) | 7/35 (20,0%) | 22/35 (62,9%) |

Độ phủ từng lớp đếm riêng từ CSV. Điểm L tích lũy yêu cầu bằng chứng các lớp trước đó. L4 cần điểm gọi trong đường thực thi và kiểm thử chuỗi tới đầu ra. L5 cần kết quả script Slicer thao tác đúng widget. Cột UI ghi “Một phần” khi mới có mã panel, hiển thị kết quả, probe MRML hoặc chứng cứ thao tác chưa đủ phạm vi. L6 cần số liệu trên cả hai mẫu thật ẩn danh và đủ L5. R46/R16 trong script click-through là **phantom synthetic**.

- **L6 (4 ID)** gồm Shell/Wizard, DICOM ingest, đặt/kéo implant và nhập/QC mesh. Đường kéo qua tay cầm 3D và lát Red ghi nhận đồng bộ ô số/MPR trên hai ca, ở chế độ xem thử `ESTIMATED/UNKNOWN`. Đường mesh đã có bằng chứng nhập/QC hai ca và xuất STL nghiên cứu. Xuất PLY/OBJ vẫn còn mở. [Kiểm nạp ca mẫu Slicer](../../scripts/slicer_real_sample_check.py) · [A11-17](../../outputs/agent_mailbox/to_claude/A11-17_DONE.md) · [K28](../knowledge/K28.md)
- **Ca thật có số, còn thiếu L5** gồm ghép IOS–CBCT tự động và hướng lắp/undercut. Ghép tự động ghi RMS lower/upper 0,375/0,387 mm trong 33,6/24,2 s. Đề xuất tự kích hoạt khi mở ca. Còn thiếu kết quả bấm nút ghép và TRE từ mốc kiểm độc lập. Kiểm hướng lắp trên ROI ghi 3,72→0,50 s ở lower và 12,87→0,62 s ở upper. Còn thiếu script thao tác panel để xác nhận đường hướng lắp/block-out. Hai dòng có “Có” ở cột chạy thật và giữ L4. [K25](../knowledge/K25.md) · [Probe ghép tự động](../../scripts/slicer_auto_reg_check.py) · [K26](../knowledge/K26.md)
- **Thân máng và sleeve có số trên hai ca**, theo đường xuất từ pose A11-20. STL kín, một mảnh, 0 tự cắt, dày 2,603/2,604 mm, tổng thời gian khoảng 760/320 s. Đường này không truyền cửa sổ kiểm tra và repo chưa có kết quả script bấm dựng/xuất tổ hợp thân, sleeve và cửa sổ. M6-03 giữ L4, cột chạy thật ghi “Một phần”. [A11-20](../../outputs/agent_mailbox/to_claude/A11-20_DONE.md) · [K28](../knowledge/K28.md) · [E2E máng phantom](../../tests/test_guide_pipeline.py)
- **PDF và XNav ở L5**. Script đã bấm xuất trên cả hai phantom. Nhánh mẫu thật giữ cổng duyệt. XNav xuất nghiên cứu dùng `image_position` giả định, còn thiếu kiểm nhập thiết bị và định dạng Navident đã xác nhận. [Script click-through](../../scripts/slicer_full_clickthrough_check.py) · [A11-12](../../outputs/agent_mailbox/to_claude/A11-12_DONE.md) · [A11-14](../../outputs/agent_mailbox/to_claude/A11-14_DONE.md)

## Blocker lên L6–L7

| Phạm vi | Bằng chứng còn thiếu |
|---|---|
| Bước 2–5, FDI, mask, đăng ký và phép đo | Đối chiếu FDI từng instance, QC mask xương và ống/xoang theo hàm. Cần các mốc đăng ký fit và held-out, TRE đối chứng, thước đo tay/RBH và nguồn hiệu chuẩn giá trị xám. Các ngưỡng cần giá trị có xác nhận. |
| Bước 6–8, phục hình và lập kế hoạch | Cần đầu vào phục hình, catalog thật có giấy phép cho implant/abutment/kit khoan, kích thước và mốc đã xác nhận, dữ liệu ràng buộc và lựa chọn kế hoạch. Chạy và ghi số liệu editor, planner, an toàn, margin, spacer và Ti-base trên hai mẫu. |
| Máng, bảng khoan và xuất mesh | Kiểm thao tác vẽ footprint, hướng lắp, cửa sổ, sleeve và độ vừa trên hai mẫu. Cần tham số đã xác minh cho drill-stop, trình tự/bảng khoan và đường chạy Hugging. Bổ sung xử lý mesh độc lập và kiểm các định dạng xuất. |
| Bước 9, PDF và dẫn đường | Hoàn tất chuỗi duyệt trên cả hai mẫu và cung cấp bảng giá thật còn hạn. Kiểm số liệu PDF với nguồn, xác minh tọa độ và nhập thiết bị cho export dẫn đường. |
| L7 và môi trường đích | Kiểm lại trên máy trạm Windows/Slicer, có đối chứng số đo và nghiệm thu theo ca bởi bác sĩ. Hồ sơ repo chưa ghi tính năng nào có đủ bằng chứng L7. |

`real_unlock` chỉ dùng giá trị đã duyệt và hiện rõ đầu vào còn thiếu. Chế độ Trải nghiệm và các bản xuất máng `ESTIMATED / RESEARCH ONLY` cung cấp bằng chứng chạy kỹ thuật. Các kết quả đó chưa xác nhận tính phù hợp lâm sàng. [Danh sách mở khóa và mốc cần cung cấp](../clinical/MO_KHOA_CA_THAT.md) · [Cổng mở khóa tại commit rà soát](../../slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py)

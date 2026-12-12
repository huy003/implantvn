# Feature Parity ImplantVN ngày 12/12/2026

Phạm vi Implant gồm **N = 35** tính năng. A11-25 cập nhật mốc A11-23 sau khi merge A11-21/22/23 vào `8abe0af`. [Ma trận CSV](IMPLANTVN_PARITY_MATRIX_2026-12-12.csv) · [Audit và phản ví dụ](AUDIT_A11_21_22_23.md)

## So sánh ba mốc

| Mức tích lũy | 10/12 · `72c3e11` | 12/12 · `53f797c` | 12/12 · `8abe0af` |
|---|---:|---:|---:|
| L0+ | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L1+ | 30/35 (85,7%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L2+ | 30/35 (85,7%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L3+ | 28/35 (80,0%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L4+ | 15/35 (42,9%) | 30/35 (85,7%) | 30/35 (85,7%) |
| L5+ | 6/35 (17,1%) | 8/35 (22,9%) | 9/35 (25,7%) |
| L6+ | 3/35 (8,6%) | 4/35 (11,4%) | 4/35 (11,4%) |
| L7 | 0/35 (0,0%) | 0/35 (0,0%) | 0/35 (0,0%) |

Tại `8abe0af`, số ID ở **đúng từng mức** từ L0 đến L7 lần lượt là **2, 0, 0, 3, 21, 5, 4, 0**. Chỉ BSP-M7-04 tăng một mức so với `53f797c`.

Tỷ lệ 10/12 lấy từ backlog đã công bố. Ma trận Gemini gốc lưu ngoài Git. Các mức theo ID sử dụng những mức truy được từ backlog và bằng chứng tại `72c3e11`. Năm mức lịch sử tái dựng từ cây mã là M2-02 (L5, MPR nền chạy trong Slicer), M3-02, M4-03 và M7-04 (L0, chưa có chức năng), M7-05 (L2, có đo tiếp xúc làm tiền đề). Tổng theo các dòng khớp mốc đã công bố. Hai dòng M2-02 và M2-03 được chấm lại L4 theo phạm vi tính năng và bằng chứng thao tác cụ thể tại 12/12. Đối với M2-02, bằng chứng runtime bao phủ MPR nền, còn bộ điều khiển reslice theo implant chỉ có probe MRML. Đối với M2-03, mở Bước 2 hiển thị kết quả Pano/CPR đã tính, còn thao tác dựng hoặc sửa cung cần kiểm riêng. [Quy tắc và mốc gốc](../PARITY_BACKLOG.md) · [Walkthrough Slicer](../../scripts/slicer_demo_walkthrough.py)

## Độ phủ theo lớp bằng chứng tại 12/12

| Lớp | Có | Một phần | Không |
|---|---:|---:|---:|
| Có code cho ít nhất một phần chức năng | 33/35 (94,3%) | — | 2/35 (5,7%) |
| Nối pipeline có kiểm thử tích hợp | 30/35 (85,7%) | 3/35 (8,6%) | 2/35 (5,7%) |
| Dùng được trên UI Slicer, có click-through phù hợp | 9/35 (25,7%) | 24/35 (68,6%) | 2/35 (5,7%) |
| Đã chạy thật trên cả `real_lower` và `real_upper`, có kết quả theo tính năng | 6/35 (17,1%) | 10/35 (28,6%) | 19/35 (54,3%) |

Độ phủ từng lớp đếm riêng từ CSV. Điểm L tích lũy yêu cầu bằng chứng các lớp trước đó. L4 cần điểm gọi trong đường thực thi và kiểm thử chuỗi tới đầu ra. L5 cần kết quả script Slicer thao tác đúng widget. Cột UI ghi “Một phần” khi mới có mã panel, hiển thị kết quả, probe MRML hoặc chứng cứ thao tác chưa đủ phạm vi. L6 cần số liệu trên cả hai mẫu thật ẩn danh và đủ L5. R46/R16 trong script click-through là **phantom synthetic**.

- **L6 (4 ID)** gồm Shell/Wizard, DICOM ingest, đặt/kéo implant và nhập/QC mesh. Đường kéo qua tay cầm 3D và lát Red ghi nhận đồng bộ ô số/MPR trên hai ca, ở chế độ xem thử `ESTIMATED/UNKNOWN`. Đường mesh đã có bằng chứng nhập/QC hai ca và xuất STL nghiên cứu. Xuất PLY/OBJ vẫn còn mở. [Kiểm nạp ca mẫu Slicer](../../scripts/slicer_real_sample_check.py) · [A11-17](../../outputs/agent_mailbox/to_claude/A11-17_DONE.md) · [K28](../knowledge/K28.md)
- **Ca thật có số, còn thiếu L5** gồm ghép IOS–CBCT tự động và hướng lắp/undercut. Ghép tự động ghi RMS lower/upper 0,375/0,387 mm trong 33,6/24,2 s. Đề xuất tự kích hoạt khi mở ca. Còn thiếu kết quả bấm nút ghép và TRE từ mốc kiểm độc lập. Kiểm hướng lắp trên ROI ghi 3,72→0,50 s ở lower và 12,87→0,62 s ở upper. Còn thiếu script thao tác panel để xác nhận đường hướng lắp/block-out. Hai dòng có “Có” ở cột chạy thật và giữ L4. [K25](../knowledge/K25.md) · [Probe ghép tự động](../../scripts/slicer_auto_reg_check.py) · [K26](../knowledge/K26.md)
- **PDF và XNav ở L5**. Script đã bấm xuất trên hai phantom. XNav nghiên cứu dùng `image_position` giả định, còn thiếu kiểm nhập thiết bị và định dạng Navident đã xác nhận. [Script click-through](../../scripts/slicer_full_clickthrough_check.py) · [A11-12](../../outputs/agent_mailbox/to_claude/A11-12_DONE.md) · [A11-14](../../outputs/agent_mailbox/to_claude/A11-14_DONE.md)

## A11-21 và A11-22 đo hai đường chạy khác nhau

| Mẫu | Xuất nghiên cứu 0,23 mm trước → sau A11-21 | Dày tối thiểu báo cáo | A11-22 qua widget | STL xem trước 0,38 mm | PDF nháp |
|---|---:|---:|---|---:|---:|
| `real_lower` | 137,9 → 32,7 s | 2,6030 mm | PASS | 14132 mặt | 23824 byte |
| `real_upper` | 52,4 → 21,8 s | 2,6038 mm | PASS | 17892 mặt | 23658 byte |

**A11-21** dùng [benchmark](../../scripts/bench_a11_21_guide_speed.py) trong PythonSlicer 5.8.1 trên Mac CPU, cùng pose mô phỏng. Hai STL nghiên cứu kín, mỗi STL một mảnh, quét cuối ghi 0 cặp tự cắt. Hàm dưới còn vượt 30 s. K28 ghi 760/320 s trong GUI ở tải máy khác. [K28](../knowledge/K28.md) · [K29](../knowledge/K29_guide_speed.md) · [Số đo A11-21](../../outputs/agent_mailbox/to_claude/A11-21_DONE.md). G1–G3 trong audit giới hạn khả năng suy rộng kết quả này.

**A11-22** chạy [chuỗi widget Trải nghiệm](../../scripts/slicer_e2e_real_chain.py#L75-L137) 4→7→6→7→9. Số PASS và kích thước đầu ra hai mẫu do bên giao A11-25 cung cấp sau [thư A11-22](../../outputs/agent_mailbox/to_claude/A11-22_DONE.md), vốn chỉ ghi kết quả phantom. A11-25 kiểm mã runner và chạy probe synthetic, không mở bundle nội bộ. Ba dòng M7-01, M7-04 và M9-01 chuyển từ “Không” sang “Một phần” ở cột chạy thật.

| ID | Kết luận tại `8abe0af` | Giới hạn của bằng chứng |
|---|---|---|
| M1-01, M5-02, M8-01 | Giữ L6. Bấm chuyển bước, đặt transform MRML, kiểm cùng pose và đọc header STL nháp. | Chưa thử kéo rồi xem ngay trong cùng bước (U1). |
| M4-01 | Giữ L4. Bước 4 kiểm đề xuất ESTIMATED và model có transform. | Runner chỉ bấm ghép nếu chưa có đề xuất. Chưa chứng minh bấm ghép độc lập. |
| M7-04 | **L4 → L5**. Bấm Ti-base với khe 0,05 mm và kênh 2,0 mm thử nghiệm, kiểm kín, node trong scene, gốc và trục theo pose. | Trụ minh họa. [Test synthetic](../../slicer/ImplantVN/tests/test_prosthetic_step.py) kiểm thể tích kênh đã cắt. Hai lượt thật thiếu số đo kênh và độ khít. STL trong bảng là máng. |
| M7-01, M6-01/02/03, M8-02 | Giữ L4. Mão, hướng lắp và đường viền tự sinh. Preview dùng spacing và khe 0,38 mm. | Thiếu thao tác thư viện, hướng lắp, sửa contour, dựng/xuất có cửa sổ và xử lý mesh tổng quát. Preview giữ `step.last_result` rỗng khi bắt đầu với phiên sạch. |
| M9-01 | Giữ L5. Nút PDF nháp tạo file có header và EOF. Cổng chính thức đóng và không bước nào `approved`. | Runner không trích nội dung PDF. [Probe A11-25](../../tests/test_audit_a1121_22.py) kiểm nhãn trong HTML gửi Qt. Còn thiếu PDF phẫu thuật và bảng khoan đã duyệt trên cả hai mẫu. |

## Blocker lên L6–L7

| Phạm vi | Bằng chứng còn thiếu |
|---|---|
| Bước 2–5, FDI, mask, đăng ký và phép đo | Đối chiếu FDI từng instance, QC mask xương và ống/xoang theo hàm. Cần các mốc đăng ký fit và held-out, TRE đối chứng, thước đo tay/RBH và nguồn hiệu chuẩn giá trị xám. Các ngưỡng cần giá trị có xác nhận. |
| Bước 6–8, phục hình và lập kế hoạch | Cần đầu vào phục hình, catalog thật có giấy phép cho implant/abutment/kit khoan, kích thước và mốc đã xác nhận, dữ liệu ràng buộc và lựa chọn kế hoạch. Chạy và ghi số liệu editor, planner, an toàn, margin, spacer và Ti-base trên hai mẫu. |
| Máng, bảng khoan và xuất mesh | Kiểm thao tác vẽ footprint, hướng lắp, cửa sổ, sleeve và độ vừa trên hai mẫu. Cần tham số đã xác minh cho drill-stop, trình tự/bảng khoan và đường chạy Hugging. Bổ sung xử lý mesh độc lập và kiểm các định dạng xuất. |
| Bước 9, PDF và dẫn đường | Hoàn tất chuỗi duyệt trên cả hai mẫu và cung cấp bảng giá thật còn hạn. Kiểm số liệu PDF với nguồn, xác minh tọa độ và nhập thiết bị cho export dẫn đường. |
| L7 và môi trường đích | Kiểm lại trên máy trạm Windows/Slicer, có đối chứng số đo và nghiệm thu theo ca bởi bác sĩ. Hồ sơ repo chưa ghi tính năng nào có đủ bằng chứng L7. |

`real_unlock` chỉ dùng giá trị đã duyệt và hiện rõ đầu vào còn thiếu. Chế độ Trải nghiệm và các bản xuất máng `ESTIMATED / RESEARCH ONLY` cung cấp bằng chứng chạy kỹ thuật. Các kết quả đó chưa xác nhận tính phù hợp lâm sàng. [Danh sách mở khóa và mốc cần cung cấp](../clinical/MO_KHOA_CA_THAT.md) · [Cổng mở khóa tại commit rà soát](../../slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py)

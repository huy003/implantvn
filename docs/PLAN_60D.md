> **LỖI THỜI (05/12/2026):** Lịch cổng D10/D25/D45/D60 vẫn là giả thuyết tham khảo; bảng 'Trạng thái hiện tại' đã cũ — xem `CURRENT_STATE.md`. Nguồn chính thức: `PROJECT_CONTEXT.md`, `TASK_BOARD.md`, `CURRENT_STATE.md`. Giữ file này để tra cứu lịch sử.

# PLAN_60D.md — ImplantVN Demo V1, mô hình agent-first

> Mục tiêu: **một Demo V1 đủ F01–F14** để kiểm thử và dùng nội bộ dưới giám sát chuyên gia.
> 60 ngày là **giả thuyết**, chưa phải cam kết. Ngày 10 sẽ đo tốc độ thật và dự báo lại.
> Bán tự động + bác sĩ hiệu chỉnh được chấp nhận ở mọi bước, nhưng phải hiển thị rõ bước nào có bác sĩ sửa.

## Hạ tầng

| Máy | Dùng cho | Không dùng cho |
|---|---|---|
| Mac M1 16 GB | Agent viết code, chạy pytest, phantom | Dữ liệu bệnh nhân |
| Máy trạm Windows (phòng khám) | Slicer, DentalSegmentator, chạy ca thật, bác sĩ đo/sửa | Agent truy cập từ xa vào dữ liệu thật |
| Google Colab | GPU cho dữ liệu **public / synthetic** (benchmark, thử model) | **Bất kỳ file nào của bệnh nhân** |

Luồng code: Mac → git repo private → máy trạm `git pull` → chạy. Luồng kết quả ngược về: chỉ số đo/log **không chứa định danh**, do người chép ra.

## Trạng thái hiện tại (04/12/2026)

| Đã có | Bằng chứng | Mức |
|---|---|---|
| Ingest DICOM fail-closed, affine kiểm tra trực chuẩn/đơn vị/thuận tay phải | 8 test | Synthetic |
| Clearance (bắt cả ca cấu trúc nằm trong thân implant), width, deficit, thể tích ghép occupancy theo bbox | 9 test, sai số so đáp án: clearance 0.15 mm, thể tích 2.6% | Synthetic |
| `frames` (LPS↔RAS, kiểm tra rigid), `review` (state machine + superseded), `report_guard` (chặn số bịa) | 6 test | Unit |
| Contract cho WP-13, WP-01b | 7 xfail | Chờ implement |
| **Chưa có gì chạy trên ca thật** | — | — |

## Lịch & cổng (gate)

### Ngày 1–10: chứng minh môi trường + đo tốc độ
- **WP-00 (Huy, người làm):** chạy `scripts/workstation_check.py` trên máy trạm, cài Slicer + DentalSegmentator, chạy 1 CBCT **public**, ghi thời gian/VRAM.
- Gemini: WP-01b, WP-01c, WP-03 (vỏ extension), WP-04a, WP-13.
- Claude: viết contract cho WP-04b, WP-07, WP-09, phantom xoang + phantom IOS.
- **Gate D10:** (1) DentalSegmentator chạy được trên máy trạm; (2) 1 CBCT thật của phòng khám ingest pass + hiển thị mask **trên máy trạm**; (3) `metrics.csv` có ≥ 5 WP → tính hệ số tốc độ, dự báo lại ngày bàn giao.
  Nếu (1) fail → đổi sang chạy inference trên Mac CPU / Colab với **dữ liệu public** để phát triển, và giải quyết GPU máy trạm song song.

### Ngày 11–25: giải phẫu + đo + registration (rủi ro cao nhất)
- WP-04b xoang, WP-05 mở rộng (bản xương, chân răng kế cận), **WP-07 registration**, WP-02 pano/FDI, WP-14a schema.
- **Gate D25 (trên ca thật hàm dưới):** bác sĩ sửa canal; clearance và chiều rộng ở 3 độ sâu do phần mềm đo được so với bác sĩ đo tay trên cùng mặt cắt. Registration IOS–CBCT overlay đạt QC trên ≥ 3 mặt cắt.
  Lệch không giải thích được, hoặc WP-07 không qua gate sau 2 vòng agent → **đây là điểm thuê chuyên gia kỹ thuật theo giờ** (chỉ cho đúng bài toán đó).

### Ngày 26–45: phục hình → implant → ghép → phương án
- WP-08 mão + tiếp xúc tĩnh, WP-09 planner, WP-11b nâng xoang, WP-12 phương án, WP-14b PDF, WP-14c giải thích LLM.
- **Gate D45:** ca hàm dưới chạy hết F01–F14 trên máy trạm, bác sĩ duyệt từng bước, report 0 số bịa.

### Ngày 46–60: ca hàm trên + ca lỗi + đóng gói
- Ca hàm trên (xoang) end-to-end; chạy 10 nhóm ca lỗi (spec §11.2); cài lại từ đầu trên máy trạm theo README.
- **Gate D60 = nghiệm thu V1:** checklist §11.3 của spec. Không đạt → lùi ngày, **không đổi định nghĩa V1**.

## Đo tốc độ multi-agent (bắt buộc từ ngày 1)

`docs/metrics.csv` (chỉ Lead ghi, lấy từ `tools/metrics.py` + thư DONE/kiểm), mỗi việc một dòng. Cột:
`wp, owner_model, start, end, agent_sessions, human_minutes, review_rounds, defects_contract, defects_cross_review, defects_real_case, status`

Ba con số quyết định có đi tiếp được theo mô hình 100% agent hay không:
1. **WP hoàn thành / tuần** so với kế hoạch.
2. **`defects_real_case`**: lỗi chỉ lộ ra khi chạy ca thật. Đây là lỗi agent + test không bắt được. Con số này tăng thì mô hình đang thiếu kiểm chứng.
3. **`human_minutes`** của bác sĩ trên mỗi WP. Đây là nút thắt thật của mô hình agent-first.

## Còn thiếu từ phía người (chặn D10)
1. File `workstation_report.json` từ máy trạm.
2. Xác nhận phòng khám có ít nhất 1 ca hàm dưới mất 1 răng với CBCT + IOS + bite cùng giai đoạn.
3. Định dạng xuất IOS (STL/PLY/OBJ) và bite có kèm transform không.
4. Bản ghi đồng ý dùng dữ liệu nội bộ (một trang là đủ cho giai đoạn này).

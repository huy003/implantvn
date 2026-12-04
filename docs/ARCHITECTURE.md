# ARCHITECTURE.md — ImplantVN V1 (chốt 04/12/2026)

> ImplantVN — AI Implant Treatment Decision Support System. Hỗ trợ quyết định dưới giám sát chuyên gia, **không dùng điều trị thật**.
> Bộ não là Decision Engine + Expert Knowledge Base; phần mềm 3D là công cụ để phân tích, mô phỏng và trình bày cho bác sĩ.

## Thành phần và chiến lược

| Thành phần | Chiến lược | Module | F |
|---|---|---|---|
| CBCT, DICOM, 3D | Tận dụng mã nguồn mở (Slicer, pydicom) | `ivn/geom/dicom_io.py`, `slicer/` | F01, F03 |
| AI Segmentation | Pretrained (DentalSegmentator) | `ivn/seg_runner.py`, `ivn/sinus.py` | F04 |
| IOS Registration | Kế thừa thuật toán có sẵn (AREG, ICP) | `ivn/reg.py` | F07 |
| Implant Planning | Tích hợp và phát triển thêm | `ivn/planner.py`, `ivn/crown.py` | F08, F09 |
| **Decision Engine** | **Lõi nghiên cứu riêng** | `ivn/decision/` | F09, F12 |
| Ghép xương, nâng xoang | Phát triển tích hợp | `ivn/geom/geometry.py`, `ivn/sinus_lift.py` | F10, F11 |
| **Expert Knowledge Base** | **Tài sản dữ liệu dài hạn** | `ivn/knowledge/` | F12, F14 |
| Tư vấn, báo giá | Lớp ứng dụng | `ivn/cost.py`, `ivn/report_pdf.py`, `ivn/explain.py` | F13, F14 |

## Luồng quyết định

```
planner (F09) sinh ứng viên + ivn.geom/ivn.cost đo chỉ số
  → ivn.decision.decide(candidates, DecisionConfig có người duyệt)
      1. loại theo ràng buộc chuyên môn cứng (thiếu số = loại, fail closed)
      2. tập Pareto theo các mục tiêu (không trọng số; có thể nhiều phương án)
  → bác sĩ chọn phương án gốc, hiệu chỉnh trong Slicer
  → ivn.knowledge.KnowledgeBase: proposal → review (sửa gì, bao nhiêu, mã lý do) → followup
  → ivn.knowledge.evaluation: chỉ số đánh giá engine
```

- Không có "phương án tốt nhất tuyệt đối". Thứ tự trình bày tạm thời: front trước, trong front theo số phương án bị trội, không trọng số.
- Ngưỡng ràng buộc, mục tiêu, ngưỡng so khớp (`PlanTolerance`) đều là config bắt buộc, có người duyệt, có nguồn. AI/agent không được là người duyệt.
- Kho tri thức append-only, chuỗi hash, mã ca giả danh, chặn khóa định danh.

## Đánh giá engine

Top-1/Top-3 agreement · tỷ lệ vi phạm ràng buộc (chuyên gia đánh dấu) · tỷ lệ chấp nhận / sửa / bác bỏ · mức hiệu chỉnh (trung vị, p90) · thời gian lập kế hoạch so với cách thông thường.
Độ đồng thuận giữa hai chuyên gia là **mốc tham chiếu, không phải giới hạn trên**.

## Ranh giới

- Lưu dữ liệu hiệu chỉnh ≠ AI đã học. Học từ dữ liệu là quy trình riêng (sau V1), có tập kiểm chứng tách biệt, khóa trước khi chạy (PROTOCOL §4).
- Chưa tuyên bố tính mới: khảo sát đối thủ là việc I016, đang mở.

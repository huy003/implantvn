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

## Hợp đồng giữa các module (05/12/2026)

| Module | Vào | Ra | Ghi chú |
|---|---|---|---|
| `ivn.case_store` | file gốc (CBCT thư mục, pano, IOS, bite), `case_id` `IVN-...` | `cases/<id>/raw/` + `manifest.json` (sha256), `audit.log` | chỉ trên máy trạm |
| `ivn.geom.dicom_io.load_series` | thư mục 1 series | `Volume(data[k,j,i], affine voxel→LPS mm, spacing)` | fail closed |
| `ivn.mesh_io` (A1-04) → `ivn.mesh_qc` | STL/PLY/OBJ | `(vertices mm, faces)` + báo cáo QC | không tự đổi đơn vị |
| `ivn.seg_runner` (A2-02) | `Volume`, config `device` | label map cùng lưới (`LabelMap`) + phiên bản model + hash | chạy thật trên Windows |
| `ivn.geom.grid` (A4-01) | — | `LabelMap(data bool, affine)` | mọi hàm hình học nhận LabelMap, từ chối lưới khác |
| `ivn.reg` (A3) | `Volume`/bề mặt răng từ CBCT, mesh IOS, landmark | transform 4x4 rigid (qua `frames.assert_rigid`), TRE, gate | chặn phản chiếu/scale/đơn vị |
| `ivn.geom.geometry` | `Implant`, `LabelMap`, `Volume`, tham số do người duyệt | clearance, width, deficit, thể tích ghép kèm sai số rời rạc | không ngưỡng mặc định |
| `ivn.catalog` (A5-02) | JSON catalog | `CatalogItem` | catalog thật do phòng khám cung cấp |
| `ivn.planner` (A5-04) | catalog, mão/trục phục hình, giải phẫu | list `ivn.decision.Candidate` (plan + metrics, None = không đo được) | không xếp hạng |
| `ivn.decision` | Candidates, `DecisionConfig` (người duyệt) | `DecisionResult` (rejected + lý do, fronts, presented) | không trọng số |
| `ivn.knowledge` | proposal / review / followup | JSONL append-only, chuỗi hash; `evaluation_report` | mã ca giả danh |
| `ivn.options` (A7-04) | `DecisionResult`, `ivn.review` | phương án đã duyệt cho báo cáo | chỉ artifact `approved` |
| `ivn.cost` | phương án đã duyệt, bảng giá còn hạn | chi phí cấu phần, cờ ước lượng | ngân sách chỉ sắp xếp |
| `ivn.report_*`, `ivn.explain` | case JSON (schema A9-02) | PDF/PNG/JSON/mesh; chữ LLM qua `report_guard` | |
| `slicer/ImplantVN` | gọi `ivn.*` | UI | không chứa logic tính toán |

## Đồ thị phụ thuộc

```
A1 ingest/case_store/mesh_io ──┬─> A2 segmentation ──┬─> A4 geometry (grid → ROI crop → F05 mở rộng) ──┬─> A6 ghép xương / nâng xoang
                               │                     └─> A2 xoang ─────────────────────────────────────┘
                               └─> A3 registration ──> A5 mão + khớp cắn ──┐
A5 catalog + SPEC planner ─────────────────────────────────────────────────┴─> A5 planner ─> A7 adapter ─> A7 Decision Engine ─> A7 options ─> A9 báo cáo/PDF
A7 Decision Engine ─> A8 Knowledge Base (báo cáo đánh giá, nối hồ sơ ca)
A9 SPEC shell ─> A9 vỏ Slicer ─> A9 bảng quyết định
A10 script Windows + portability ─> (mọi nhóm) ─> A10 E2E phantom ─> chạy máy trạm ─> ca thật R46/R16
```

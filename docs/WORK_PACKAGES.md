> **LỖI THỜI (05/12/2026):** Thay bằng `TASK_BOARD.md` (nhóm A1–A10); bảng dưới vẫn đúng về phạm vi F của từng WP. Nguồn chính thức: `PROJECT_CONTEXT.md`, `TASK_BOARD.md`, `CURRENT_STATE.md`. Giữ file này để tra cứu lịch sử.

# WORK_PACKAGES.md

Kiến trúc tổng: `docs/ARCHITECTURE.md`.
Trạng thái: `draft-review` = Lead viết nháp, chờ kiểm khác hãng · `done-synth` = xong trên synthetic, chưa chạy ca thật · `contract` = có contract test, sẵn sàng giao · `spec` = cần Technical Lead viết contract trước · `human` = người làm.
"Ca thật?" = bắt buộc xác nhận trên máy trạm trước khi coi là xong.

| WP | F | Phạm vi file | Việc | Nền tận dụng | Owner | Trạng thái | Ca thật? |
|---|---|---|---|---|---|---|---|
| WP-00 | — | `scripts/workstation_check.py` | Cấu hình máy trạm, cài Slicer + extensions, chạy DentalSegmentator trên CBCT public | Slicer, DentalSegmentator | Huy | human | — |
| WP-01a | F01 | `ivn/geom/dicom_io.py` | Ingest DICOM fail-closed | pydicom | Claude | done-synth | **Có** |
| WP-01b | F01 | `ivn/mesh_qc.py` | QC mesh IOS/bite: đơn vị, suy biến, non-manifold, bbox | trimesh | Gemini | **contract** | Có |
| WP-01c | F01 | `ivn/case_store.py` | Thư mục ca, liên kết nguồn, hash file gốc, quét tag định danh DICOM | pydicom | Gemini | spec | Có |
| WP-02 | F02 | `slicer/ImplantVN/pano.py` | Pano tái tạo theo cung + UI bác sĩ đánh dấu FDI; `pano_source` bắt buộc | Slicer Curved Planar Reformat (SlicerSandbox) | Gemini | spec | Có |
| WP-03 | F03 | `slicer/ImplantVN/` | Vỏ extension: workflow 9 bước, layout, lớp bật/tắt, mặt cắt theo trục implant | Slicer ScriptedLoadableModule | Gemini | spec | Có |
| WP-04a | F04 | `ivn/seg_runner.py` | Chạy DentalSegmentator batch trên máy trạm, cache theo hash(volume, model) | DentalSegmentator (nnU-Net) | Gemini | spec | **Có** |
| WP-04b | F04 | `ivn/sinus.py` | Xoang bán tự động trong ROI (region growing) + chiều cao xương theo mask xương | scipy/SimpleITK | Gemini | spec (phantom xoang: Claude) | **Có** |
| WP-05 | F05 | `ivn/geom/geometry.py` | Mở rộng: độ dày bản xương ngoài/trong, clearance chân răng kế cận | — | Claude | done-synth (phần lõi) | **Có** |
| WP-06 | F06 | `ivn/bone_quality.py` | Form đánh giá định tính; cấm xuất D1–D4/HU định lượng | — | Gemini | spec | — |
| WP-07 | F07 | `ivn/reg.py` | IOS–CBCT: landmark → ICP trên bề mặt răng → gates (phản chiếu, scale, drift, trái/phải); bite | SADT `AREG_IOSCBCT`, Open3D | Gemini, Claude review sát | spec (phantom IOS: Claude) | **Có** |
| WP-08 | F08 | `ivn/crown.py` | Import mão (thư viện/labo STL), đặt mão, signed-distance tiếp xúc tĩnh | trimesh | Gemini | spec | Có |
| WP-09 | F09 | `ivn/planner.py` | Sinh ứng viên từ catalog → đưa vào Decision Engine (WP-16); planner KHÔNG tự xếp hạng | `ivn.geom` | Gemini | spec | Có |
| WP-10 | F10 | `ivn/geom/geometry.py` | Deficit map | — | Claude | done-synth | Có |
| WP-11a | F11 | `ivn/geom/geometry.py` | Thể tích ghép occupancy theo bbox + sai số | — | Claude | done-synth | Có |
| WP-11b | F11 | `ivn/sinus_lift.py` | Nâng xoang: target trong xoang trên đáy, thể tích = target ∩ xoang | `ivn.geom` | Gemini | spec | **Có** |
| WP-12 | F12 | `ivn/options.py` | Phương án = tập Pareto của WP-16, chỉ từ artifact `approved` (dùng `ivn.review`) | `ivn.review` | Gemini | spec | — |
| WP-13 | F13 | `ivn/cost.py` | Chi phí deterministic, bảng giá có hạn, ngân sách chỉ sắp xếp | — | Gemini | **contract** | — |
| WP-14a | F14 | `ivn/schema/case.schema.json` | Schema case.json (null ≠ 0), validate, round-trip | jsonschema | Claude → Gemini | spec | — |
| WP-14b | F14 | `ivn/report_pdf.py` | PDF bác sĩ + PDF bệnh nhân tiếng Việt | HTML→PDF | Gemini | spec | Có |
| WP-14c | F14 | `ivn/explain.py` | LLM viết giải thích từ JSON, qua `report_guard`, fallback văn mẫu | `ivn.report_guard` | Gemini | spec | — |
| WP-16 | F09, F12 | `ivn/decision/` | **Decision Engine**: ràng buộc cứng → tập Pareto → bác sĩ chọn. Config có người duyệt, không trọng số | — | Lead (nháp) → kiểm I014R (Carbon) + I014N (Neon) | **draft-review** | Có |
| WP-17 | F12, F14 | `ivn/knowledge/` | **Expert Knowledge Base**: proposal / review (sửa gì, bao nhiêu, mã lý do) / followup; chỉ số đánh giá | — | Lead (nháp) → kiểm I014R + I014N; báo cáo I015 (Neon) | **draft-review** | — |
| WP-16a | F09 | `ivn/decision/adapter.py` | Đổi kết quả planner + `ivn.geom`/`ivn.cost` thành `Candidate.metrics` | `ivn.geom` | Carbon contract I019 → Neon implement | spec (chờ I005) | **Có** |
| WP-16b | F03 | `slicer/ImplantVN/decision_panel.py` | Bảng so sánh Pareto + form hiệu chỉnh và lý do | Slicer | Neon (SPEC I017 của Carbon) | spec | Có |
| WP-15 | all | `tests/e2e/` | E2E trên phantom + kịch bản chạy ca thật | — | Claude + người | spec | **Có** |

**Thứ tự giao ngay cho Gemini (không phụ thuộc gì):** WP-13, WP-01b. Song song đó Claude viết contract cho WP-01c, WP-04a, WP-04b, WP-07, WP-09.

# Changelog — ImplantVN

Tất cả mốc dưới đây phản ánh tiến độ thực tế trên nhánh `main` và sóng đóng gói 8 (dựa trên `TASK_BOARD.md` và `git log`), **chỉ mới kiểm chứng trên dữ liệu phantom synthetic và unit/E2E test — chưa kiểm chứng trên ca bệnh nhân thật**.

## [0.1.0-demo] — 2026-12-06 (Demo V1 Packaging)

### Wave 8 — Chế độ khẩn (Test Hardening & Đóng gói Demo V1)
- **A10-12 (Mốc đóng gói cuối `0.1.0-demo`):**
  - Thêm `scripts/run_demo.py`: CLI một lệnh chạy trọn chuỗi F01–F14 trên hai ca phantom synthetic `R46` và `R16`, xuất `demo_out/` (`case_r*.json`, `options_table.json`, `report_r*.pdf`, `ekb_report.json`, `corrections.csv`, `demo_summary.json`) không gọi mạng, không PHI.
  - Thêm `tests/test_run_demo.py`, `docs/DEMO_V1.md`, `CHANGELOG.md`; gắn phiên bản `0.1.0-demo` trong `pyproject.toml` và thêm `demo_out/` vào `.gitignore`.
- **Các nhánh song song trong Sóng 8 (theo `TASK_BOARD.md` §2):**
  - `A5-05H` (hardening planner/adapter/decide), `A3-06H` (hardening reg/bite), `A10-11` (`scripts/run_all_checks.py` & `docs/RUNBOOK_WINDOWS.md`), `A9-11` (`scripts/slicer_smoke.py` & `docs/RUNBOOK_SLICER.md`).

### Wave 7 — Tối ưu bộ nhớ $10^8$ voxel, E2E toàn chuỗi & F02 trong Slicer
- **A4-02:** Tối ưu bộ nhớ `ivn/geom/` cho CBCT $10^8$ voxel (EDT low-memory, crop lười theo batch, từ chối ndarray trần).
- **A10-10:** E2E toàn chuỗi F02 → F07 → planner → decide → options → KB → `ekb_report` → PDF cho R46, R16 và kịch bản bite gương fail-closed (`tests/e2e/test_e2e_full_chain.py`).
- **A9-10:** Bổ sung bước pano/FDI (`slicer/ImplantVN/logic/pano_step.py`) vào vỏ Slicer.
- **A9-08e:** Loại bỏ đường dẫn tuyệt đối của allowlist người duyệt khỏi log audit của Knowledge Base.
- Mốc kiểm chứng sau merge sóng 7 trên `main` (`59dc75b`, ghi trong `CURRENT_STATE.md`): `1433 passed, 0 failed` (Python 3.10 với numpy 2.2.6 và numpy 1.26.4/pydicom 2.4.4), AST và kiểm thử Python 3.9 đạt.

### Wave 6 — F02 Panoramic/FDI, Độ bền Bite & Thống nhất định nghĩa nâng xoang
- **A2-06b:** Hoàn thiện `ivn/pano.py` (dựng cung hàm, CPR panoramic, đánh số FDI không lật trái/phải).
- **A3-05 FIX:** Gia cố chọn tư thế toàn cục trong `ivn/bite.py` bền vững đa nền tảng và bất biến hoán vị đỉnh.
- **A7-03c:** Thống nhất một định nghĩa nâng xoang (`ivn.sinus.implant_sinus_protrusion_mm`) và hàm `ivn.cost.graft_units` dùng chung cho planner, adapter và cost.
- **A10-09 & A9-08d:** Chia sẻ helper đọc luồng PDF theo `/Length` giữa test PDF và E2E; KB ghi nhận allowlist người duyệt + SHA-256.

### Wave 5 — Hợp nhất lõi RBH & Tương thích Python 3.9 / Slicer 5.8
- **A2-04c:** Hợp nhất một lõi `_trace_axial_bone_height` cho RBH và chiều cao theo trục, bỏ làm tròn trung gian, thêm `implant_sinus_protrusion_mm`.
- **A2-06:** Contract F02 panoramic/FDI và phantom cung hàm `ivn/geom/phantom_arch.py`.
- **A10-08:** Tương thích Python 3.9 / Slicer 5.8 (`roi_crop` float64, `matplotlib` lazy-import, không cắt đôi mã phương án trong PDF, cập nhật ngưỡng `pyproject.toml`/`requirements.txt`).
- **A9-08c:** Truyền `reviewers_path` tường minh vào `_validate_reviewer` và `record_review`.

### Wave 4 — Khớp cắn Bite, Nâng xoang 3D & E2E R46/R16 đầu tiên
- **A3-04:** Contract và triển khai `ivn/bite.py` (đồng bộ khớp cắn tĩnh `SE(3)` + phantom `phantom_bite.py`).
- **A6-01b:** Hoàn thiện `ivn/sinus_lift.py` (dò đáy xoang từng cột, chặn trần/vách và thủng đáy fail-closed).
- **A5-04c & A7-03b:** Planner (`ivn/geom/batch.py`, dùng thành xương từ `bone_wall_profile`) và adapter `ivn/decision/adapter.py`.
- **A10-03, A10-07, A9-08b:** E2E R46 + R16 ban đầu, tương thích `pydicom` 2.4 và ≥3 trong `dicom_write.py`, kiểm người duyệt qua `_validate_reviewer`.

### Wave 3 — Planner, Adapter, Trình bày phương án, EKB & Bảng quyết định
- **A5-04, A7-03, A7-04:** Planner tất định không xếp hạng `ivn/planner.py`, adapter chuyển `ImplantPlan → Candidate`, cầu nối trình bày phương án qua cổng review `ivn/options.py`.
- **A8-01, A8-02:** CLI báo cáo đánh giá EKB (`scripts/ekb_report.py`), salt ngẫu nhiên theo ca (`.case_salt`) và liên kết KB theo thư mục ca.
- **A2-04b, A3-03b, A4-03, A5-03b, A6-01, A6-02:** Bắt buộc affine cho `ivn/sinus.py`, kiểm tra độ bền registration, hàm đo F05 (`width_profile`, clearance), tiếp xúc mão ảo, contract nâng xoang và vùng ghép bác sĩ vẽ (`ivn/graft_region.py`).
- **A9-08 & A10-06:** Bảng quyết định trong Slicer (`slicer/ImplantVN/decision_panel.py`) và script kiểm thử môi trường Python 3.9 (`scripts/test_py39.py`).

### Wave 2 — Hardening lõi, Module lâm sàng chính, Vỏ Slicer & Báo cáo PDF
- **A7-01F:** Khắc phục toàn bộ phát hiện kiểm toán độc lập cho Decision Engine (`ivn/decision/`) và Expert Knowledge Base (`ivn/knowledge/`).
- **A2-02, A2-04, A3-03, A5-03, A4-02 (bước 1):** Mock `ivn/seg_runner.py`, `ivn/sinus.py`, `ivn/reg.py` (thuần numpy/scipy), `ivn/crown.py`, và test bộ nhớ/crop ROI.
- **A9-04, A9-05, A9-06, A9-07:** Vỏ 3D Slicer `slicer/ImplantVN/`, SPEC bảng quyết định, xuất PDF tiếng Việt `ivn/report_pdf.py` (nhúng DejaVu Sans) và `ivn/explain.py` qua `ivn/report_guard.py`.
- **A10-01, A10-05:** Script Windows (`setup_windows.ps1`, `run_tests_windows.bat`), gom log không PHI (`scripts/collect_logs.py`), tạo snapshot (`scripts/make_snapshot.py`), sửa encoding `scripts/run_poe.py`.

### Wave 1 — Nền tảng dữ liệu, Quy chuẩn `CBCT_LPS`, Contract & Nghiên cứu nền
- **A1-00, A1-02, A1-04:** Ingest DICOM fail-closed (`ivn/geom/dicom_io.py`), case store ẩn danh (`ivn/case_store.py`), đọc và QC mesh STL/PLY/OBJ (`ivn/mesh_io.py`, `ivn/mesh_qc.py`).
- **A4-01, A2-03, A3-02, A7-01a/b:** `LabelMap` bắt buộc affine (`ivn/geom/grid.py`), contract xoang & registration, kiểm toán độc lập Decision Engine & KB.
- **A9-01, A9-02, A9-03, A10-02:** SPEC vỏ Slicer, schema ca `ivn/schema/case.schema.json` + `ivn/schema_validate.py`, đánh giá chất lượng xương định tính `ivn/bone_quality.py`, máy quét portability `scripts/check_portability.py`.
- **Nghiên cứu & đặc tả (A2-01, A2-05, A3-01, A5-01, A5-02, A7-02):** Ghi chú API Slicer/DentalSegmentator, pano FDI, AREG_IOSCBCT, SPEC planner, catalog `config/catalogs/SYNTHETIC.json` và khảo sát đối thủ.

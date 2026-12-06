# ImplantVN Demo V1 (`0.1.0-demo`) — Tài liệu vận hành & phạm vi

> **Cảnh báo bắt buộc:** Đây là prototype nghiên cứu nội bộ (**internal research prototype — synthetic phantom only, not for clinical use**). Hệ thống mới chỉ được kiểm thử trên phantom tổng hợp và unit/E2E test; **chưa có kiểm chứng trên bệnh nhân thật** và **TUYỆT ĐỐI KHÔNG dùng để quyết định phẫu thuật hay điều trị lâm sàng**.

---

## 1. Chạy nhanh (Quick-start)

### Yêu cầu môi trường
- Python `>= 3.9` (đã thiết kế tương thích Python 3.9 như Slicer 5.8 và Python 3.10+).
- Phụ thuộc lõi trong `pyproject.toml`: `numpy>=1.26`, `scipy>=1.11`, `pydicom>=2.4`.
- Phụ thuộc xuất PDF tiếng Việt: `matplotlib>=3.8` (nếu thiếu `matplotlib`, `scripts/run_demo.py` sẽ dừng fail-closed và hướng dẫn cài đặt bằng tiếng Việt).
- Chạy hoàn toàn **offline**, **không gọi mạng**, **không chứa PHI**.

### Lệnh chạy một bước
```bash
python scripts/run_demo.py --out demo_out
```

Tùy chọn chạy riêng một ca (`r46` hoặc `r16`):
```bash
python scripts/run_demo.py --out demo_out --cases r46
python scripts/run_demo.py --out demo_out --cases r16
```

### Cấu trúc thư mục đầu ra (`demo_out/`)
Thư mục `demo_out/` được liệt kê trong `.gitignore` để không vô tình commit artifact chạy thử.

```text
demo_out/
├── demo_summary.json          # Phiên bản 0.1.0-demo, git commit, thời gian chạy, cảnh báo synthetic
├── r46/                       # Ca hàm dưới mất răng 46 (ống thần kinh + GBR)
│   ├── case_r46.json          # Hồ sơ ca JSON đã validate theo ivn/schema/case.schema.json
│   ├── options_table.json     # Bảng phương án Pareto & chi phí (không trọng số, không "tốt nhất")
│   ├── report_r46.pdf         # Báo cáo tóm tắt tiếng Việt (nhúng DejaVu Sans, số liệu grounded)
│   ├── ekb_report.json        # Báo cáo đánh giá Expert Knowledge Base (chuỗi hash xác thực)
│   └── corrections.csv        # Bảng ghi nhận hiệu chỉnh từ EKB
└── r16/                       # Ca hàm trên mất răng 16 (xoang hàm + nâng xoang)
    ├── case_r16.json
    ├── options_table.json
    ├── report_r16.pdf
    ├── ekb_report.json
    └── corrections.csv
```

Bên trong `scripts/run_demo.py`, toàn bộ chuỗi xử lý tái sử dụng trực tiếp `_run_full_chain_pipeline` từ `tests/e2e/test_e2e_full_chain.py`, không nhân bản logic hình học, xoang, registration, bite, planner hay quyết định.

---

## 2. Ánh xạ mô-đun F01–F14 trong mã nguồn

| Mã | Nhóm tính năng (V1) | Mô-đun `ivn/` | Mô-đun `slicer/ImplantVN/` & script | Ghi chú trạng thái |
|---|---|---|---|---|
| **F01** | Nhập CBCT DICOM, pano, IOS hai hàm, bite; hồ sơ ca & hash | `ivn/geom/dicom_io.py`, `ivn/geom/dicom_write.py`, `ivn/case_store.py`, `ivn/mesh_io.py`, `ivn/mesh_qc.py` | — | Fail-closed, HMAC salt theo ca, đổi tên file ẩn danh |
| **F02** | Cung hàm, panoramic CPR, xác định vị trí mất răng & đánh số FDI | `ivn/pano.py` | `slicer/ImplantVN/logic/pano_step.py` | Kiểm tra ngược trái/phải trong `CBCT_LPS` |
| **F03** | Vỏ xem CBCT/MPR/3D & cổng workflow trong 3D Slicer | `ivn/frames.py` | `slicer/ImplantVN/ImplantVN.py`, `slicer/ImplantVN/ui/main_shell.py`, `slicer/ImplantVN/logic/shell_logic.py`, `slicer/ImplantVN/logic/layers.py`, `slicer/ImplantVN/logic/mrml_bridge.py`, `slicer/ImplantVN/logic/reslice.py`, `slicer/ImplantVN/logic/workflow_gate.py`, `slicer/ImplantVN/logic/env_check.py` | Kiểm thử ngoài Slicer; chưa nạp thử Slicer thật (`A9-09`) |
| **F04** | Phân đoạn giải phẫu (xương, răng, ống thần kinh, xoang) | `ivn/seg_runner.py`, `ivn/sinus.py`, `ivn/geom/grid.py` | — | `seg_runner.py` hiện mới test mock; chờ GPU thật (`A2-02b`) |
| **F05** | Đo xương: bề rộng sống hàm, clearance mốc nguy cơ, RBH | `ivn/geom/geometry.py`, `ivn/geom/batch.py`, `ivn/geom/pipeline.py`, `ivn/sinus.py` | — | Hệ quy chiếu `CBCT_LPS` (mm), tối ưu bộ nhớ $10^8$ voxel |
| **F06** | Đánh giá chất lượng/hình thái xương định tính | `ivn/bone_quality.py` | — | Chặn tuyên bố mật độ HU / D1–D4 định lượng |
| **F07** | Đồng bộ CBCT–IOS–bite & kiểm định `SE(3)` | `ivn/reg.py`, `ivn/bite.py`, `ivn/frames.py` | — | Cổng fail-closed TRE / fitness / gương (`det = -1`) |
| **F08** | Tạo mão ảo phục hình & tiếp xúc răng lân cận/đối kháng | `ivn/crown.py` | — | Kiểm chứng trên phantom giải tích |
| **F09** | Sinh ứng viên implant & đo chỉ số theo mục tiêu phục hình | `ivn/catalog.py`, `ivn/planner.py`, `ivn/decision/adapter.py` | — | Không tự xếp hạng trong planner; đối chiếu parity với adapter |
| **F10** | Phát hiện thiếu xương so với kích thước trụ & mão mục tiêu | `ivn/geom/geometry.py` (`width_deficit`, `planned_augmentation`), `ivn/planner.py` | — | Hình học 3D, không phải dự đoán sinh học |
| **F11** | Mô phỏng vùng ghép xương (GBR) & nâng xoang | `ivn/geom/geometry.py` (`rasterize_occupancy`, `planned_augmentation`), `ivn/graft_region.py`, `ivn/sinus_lift.py` | — | Dùng `implant_sinus_protrusion_mm`; chặn thủng đáy xoang |
| **F12** | Decision Engine (ràng buộc cứng → Pareto) & Expert Knowledge Base | `ivn/decision/model.py`, `ivn/decision/constraints.py`, `ivn/decision/pareto.py`, `ivn/decision/engine.py`, `ivn/options.py`, `ivn/review.py`, `ivn/knowledge/store.py`, `ivn/knowledge/corrections.py`, `ivn/knowledge/evaluation.py` | `slicer/ImplantVN/decision_panel.py`, `scripts/ekb_report.py` | Không trọng số ẩn, không nhãn "tốt nhất"; AI không thể duyệt `approved` |
| **F13** | Tính chi phí tất định theo cấu phần & ngân sách | `ivn/cost.py` | `slicer/ImplantVN/decision_panel.py` | Ngân sách chỉ dùng sắp xếp trình bày, dùng chung `graft_units` |
| **F14** | Kiểm chứng schema, guard văn bản giải thích & xuất PDF tiếng Việt | `ivn/schema_validate.py`, `ivn/schema/case.schema.json`, `ivn/explain.py`, `ivn/report_guard.py`, `ivn/report_pdf.py` | `scripts/run_demo.py`, `scripts/ekb_report.py` | Kiểm tra grounding 100% số liệu trong PDF so với JSON ca |

---

## 3. Phạm vi, giả định và giới hạn trung thực của V1 (`0.1.0-demo`)

1. **Chỉ mới kiểm chứng trên phantom tổng hợp & unit/E2E test:**
   - Hai ca `R46` và `R16` trong `scripts/run_demo.py` chạy trên dữ liệu phantom synthetic (`ivn/geom/phantom*.py`), chưa chạy trên CBCT/IOS/bite thật của bệnh nhân.
2. **Chưa kiểm chứng trên bệnh nhân thật (Zero clinical patient validation):**
   - **KHÔNG dùng cho điều trị thật.** Mọi kết quả chỉ phục vụ phát triển kỹ thuật và chuẩn bị kiểm thử nội bộ dưới giám sát chuyên gia.
3. **DentalSegmentator (`ivn/seg_runner.py`) hiện đang ở trạng thái mock (`A2-02b` đang chờ):**
   - Chưa chạy inference mô hình DentalSegmentator/nnU-Net thật; cần máy trạm Windows có GPU/CUDA hoặc Google Colab (chỉ với dữ liệu public/synthetic) để xác minh hiệu năng và nhãn phân đoạn thật.
4. **Giao diện 3D Slicer (`slicer/ImplantVN/`) chưa nạp thử trong Slicer thật (`A9-09` đang chờ):**
   - Các test hiện tại cho vỏ Slicer chạy thuần Python ngoài ứng dụng 3D Slicer; cần kiểm tra nạp module thực tế trên Slicer 5.8/5.10.
5. **Cấu hình máy trạm Windows phòng khám chưa xác nhận (`A10-04` đang chờ):**
   - Chưa có file `workstation_report.json` từ `scripts/workstation_check.py` (GPU, VRAM, RAM, phiên bản Slicer và Python/numpy đi kèm).
6. **Mọi ngưỡng lâm sàng đều là `THAM_SO_MO`:**
   - Toàn bộ các giá trị như `min_wall_mm`, `error_budget_mm`, khoảng cách an toàn ống thần kinh, ngưỡng `PlanTolerance`, catalog `SYNTHETIC.json` và bảng giá `VND` trong demo đều là **tham số synthetic do caller truyền vào để kiểm thử**, chưa phải chuẩn lâm sàng hay bảng giá phòng khám đã ký duyệt.
7. **Giới hạn nghiệp vụ đã chốt của V1:**
   - Chỉ hỗ trợ lập kế hoạch implant **một răng đơn lẻ**.
   - Khớp cắn (`ivn/bite.py`) là khớp cắn tĩnh, không mô phỏng vận động hàm động.
   - Đánh giá chất lượng xương (`ivn/bone_quality.py`) chỉ mang tính định tính có giới hạn, không suy ra mật độ HU chuẩn hóa, D1–D4 hay độ ổn định sơ khởi từ ảnh CBCT.
   - Expert Knowledge Base (`ivn/knowledge/`) chỉ ghi nhận và thống kê hiệu chỉnh; **V1 chưa huấn luyện lại mô hình từ dữ liệu EKB**.

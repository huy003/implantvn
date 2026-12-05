# WP03_slicer_shell_SPEC.md — Đặc tả Vỏ Extension 3D Slicer (`slicer/ImplantVN/`)

> **Mã công việc:** A9-01 / I007 · **WP:** WP-03 (F03 + khung tích hợp F01–F14)  
> **Trạng thái:** Đặc tả thiết kế (SPEC) — chờ Lead chốt để mở A9-04 (`slicer/ImplantVN/`) và A9-05 / I017 (`WP16b_decision_panel_SPEC.md`)  
> **Tài liệu nguồn:** `PROJECT_CONTEXT.md`, `AGENTS.md`, `ENVIRONMENT.md`, `docs/ARCHITECTURE.md`, `TASK_BOARD.md`, `docs/WORK_PACKAGES.md`, `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md`, `docs/reference/deep-research-report.md`, `outputs/agent_mailbox/to_carbon/I007.md`, `outputs/agent_mailbox/to_carbon/I017.md`.

---

## 1. Mục tiêu, Phạm vi & Nguyên tắc Bất biến

1. **Một giao diện desktop duy nhất cho Demo V1:** `slicer/ImplantVN/` là extension của **3D Slicer ≥5.8** (`THIRD_PARTY.md:5`, `docs/reference/deep-research-report.md:51`), tích hợp trọn vẹn **F01–F14** cho kế hoạch implant **một răng** (hai ca mục tiêu: hàm dưới **R46** có ống thần kinh và hàm trên **R16** có xoang hàm, `PROJECT_CONTEXT.md:15-16`). Không tách sản phẩm V0.x và không dựng web UI song song (`outputs/agent_mailbox/DECISIONS.md:3-4`).
2. **Tách tuyệt đối UI và Logic (`docs/ARCHITECTURE.md:63`):** `slicer/ImplantVN/` chỉ làm hiển thị MRML, điều phối quy trình 9 bước, thu thập thao tác bác sĩ và gọi xuống package Python thuần `ivn.*`. **Cấm tuyệt đối** nhúng logic tính toán hình học, phân loại/xếp hạng phương án, tính tiền, kiểm tra quy tắc duyệt hay đổi dấu tọa độ bên trong code UI.
3. **Một hệ tọa độ chuẩn `CBCT_LPS` (mm) (`AGENTS.md:20`):** Mọi dữ liệu vào/ra giữa `slicer/ImplantVN/` và `ivn.*` sử dụng `CBCT_LPS` (mm). Đổi `CBCT_LPS` ↔ Slicer `RAS` **chỉ được phép** qua `ivn.frames` (`ivn/frames.py:1-53`). Cấm nhân `-1` trực tiếp lên tọa độ hoặc ma trận ở bất kỳ file nào trong `slicer/ImplantVN/`.
4. **Con người làm chủ, AI không bao giờ tự duyệt (`AGENTS.md:25`, `ivn/review.py:57-58`):** Mọi bước AI/thuật toán tạo ra đều bắt đầu ở trạng thái nháp (`draft_ai`). Bác sĩ là người duy nhất được kích hoạt chuyển trạng thái sang `approved` hoặc ghi quyết định vào `ivn.knowledge.KnowledgeBase`. Mọi bước có chỉnh sửa thủ công phải được đánh dấu rõ ràng trên giao diện (`PROJECT_CONTEXT.md:19`).
5. **Fail closed & không ngưỡng lâm sàng mặc định (`AGENTS.md:23-24`):** Thiếu dữ liệu, sai frame/lưới, registration lỗi, hoặc upstream chưa `approved` thì khóa các bước phụ thuộc (trạng thái `BLOCKED`), không bao giờ trả `0` hoặc nhãn `"an toàn"`. Mọi ngưỡng chưa có phê duyệt chuyên môn phải đọc từ cấu hình được duyệt hoặc đánh dấu `THAM_SO_MO`.
6. **Không dữ liệu bệnh nhân trong repo/log/cloud (`AGENTS.md:19`, `ENVIRONMENT.md:43-44`):** Demo/phát triển trên Mac dùng dữ liệu synthetic/public; dữ liệu thật chỉ nằm trong `cases/<case_id>/` trên máy trạm phòng khám với mã giả danh `IVN-...` (`ivn/case_store.py:27`).
7. **Không dùng cho điều trị thật (`PROJECT_CONTEXT.md:22`, `AGENTS.md:4`):** Mọi màn hình tư vấn và báo cáo phải mang cảnh báo rõ ràng đây là nguyên mẫu hỗ trợ lập kế hoạch dưới giám sát chuyên gia.

---

## 2. Cấu trúc `ScriptedLoadableModule` dưới `slicer/ImplantVN/`

### 2.1. Cây thư mục chuẩn của Extension

Tuân thủ cấu trúc `ScriptedLoadableModule` của 3D Slicer ≥5.8 (`docs/WORK_PACKAGES.md:15-16,35`, `TASK_BOARD.md:39,64-65`):

```text
slicer/ImplantVN/
├── CMakeLists.txt                   # (nếu đóng gói Slicer extension chuẩn) khai báo MODULE_NAME=ImplantVN
├── ImplantVN.py                     # Entry point Slicer: ImplantVN, ImplantVNWidget, ImplantVNLogic, ImplantVNTest
├── ui/
│   ├── __init__.py
│   ├── main_shell.py                # Khung 3 cột: Sidebar hồ sơ + 9 bước | Viewport MPR/3D/Mode | Inspector + Audit
│   ├── stepper_bar.py               # Thanh 9 bước tiếng Việt, icon khóa/mở, badge AI vs Bác sĩ sửa
│   ├── layer_panel.py               # Bảng 10 lớp bật/tắt, opacity, slider Before/After
│   ├── mode_patient_view.py         # Khung Chế độ Tư vấn Bệnh nhân (read-only, approved-only, cost + guard)
│   └── step_panels/                 # Các panel nhập liệu/hiển thị thuần Qt cho từng bước (không chứa logic tính toán)
│       ├── __init__.py
│       ├── step1_intake_qc.py       # F01: case_id, nạp DICOM/IOS/Bite/Pano, hiển thị lỗi scan_dicom_identifiers/mesh_qc
│       ├── step2_pano_fdi.py        # F02: bọc giao diện WP-02 (pano.py)
│       ├── step3_anatomy_seg.py     # F04: gọi job phân đoạn nền, nút "Sửa phân đoạn" mở Segment Editor
│       ├── step4_registration.py    # F07: nút "Ghép IOS", "Xem khớp cắn", bảng TRE/RMS/p95 & QC 3 vùng
│       ├── step5_bone_eval.py       # F05+F06: nút "Đo lại", bảng width_profile + form chất lượng xương định tính
│       ├── step6_crown_occl.py      # F08: nạp/chỉnh mão ảo, bản đồ tiếp xúc tĩnh
│       ├── step7_implant_graft.py   # F09+F10+F11: nút "Tạo implant", "Mô phỏng ghép", vẽ TargetBone/nâng xoang
│       ├── step8_decision_slot.py   # F12+F13: Container nhúng decision_panel.py (SPEC riêng I017)
│       └── step9_consult_export.py  # F14: nút "Xuất báo cáo", preview văn bản đã qua report_guard, xuất PDF/JSON/PNG/STL
├── logic/
│   ├── __init__.py
│   ├── shell_logic.py               # ImplantVNLogic (kế thừa ScriptedLoadableModuleLogic): điều phối state & MRML
│   ├── mrml_bridge.py               # Đổi RAS <-> CBCT_LPS qua ivn.frames; đồng bộ Volume/Segmentation/Model/Transform
│   ├── workflow_gate.py             # Ánh xạ 9 bước <-> ivn.review.ReviewGraph; tính trạng thái khóa/mở & badge
│   ├── reslice.py                   # Dựng trục trực giao implant & cập nhật vtkMRMLSliceNode (SetSliceToRAS)
│   ├── layers.py                    # Quản lý MRML display nodes, màu, opacity, safety envelope visual
│   ├── jobs.py                      # Hàng đợi tác vụ nặng không chặn GUI (QProcess/QThread + QTimer + Cancel + hash cache)
│   └── env_check.py                 # Kiểm tra môi trường Slicer/Python/numpy/CUDA & đọc workstation_report.json
├── pano.py                          # WP-02 (F02): tái tạo pano cong (CPR) & gán FDI (docs/WORK_PACKAGES.md:15)
├── decision_panel.py                # WP-16b (F12): Slot triển khai theo SPEC riêng I017 (WP16b_decision_panel_SPEC.md)
└── Resources/
    ├── Icons/                       # Icon bước, khóa/mở, AI/BS-sửa, chế độ Bác sĩ/Bệnh nhân
    └── Fonts/                       # (Tùy chọn) Font TTF hỗ trợ đầy đủ dấu tiếng Việt cho VTK text actor nếu cần
```

### 2.2. Ranh giới Widget — Logic — `ivn.*`

| Lớp | Vai trò được phép | Cấm tuyệt đối |
|---|---|---|
| `ImplantVNWidget` + `ui/**` | Render widget Qt (tiếng Việt UTF-8), bắt sự kiện nút bấm/slider, hiển thị bảng số liệu và thông báo lỗi `BLOCKED` | Không import `numpy`/`scipy`/`pydicom` để tính toán; không tính khoảng cách/thể tích/chi phí; không gọi `ReviewGraph.transition("approved", ...)` tự động |
| `ImplantVNLogic` + `logic/**` | Giữ `case_dir`, `ReviewGraph`, `KnowledgeBase`, MRML node IDs; gọi hàm `ivn.*`; đổi frame qua `ivn.frames`; điều phối job nền | Không viết lại thuật toán clearance/width/occupancy/Pareto/giá; không nhân `-1` thủ công lên tọa độ; không gán ngưỡng lâm sàng mặc định |
| `ivn.*` (pure Python ngoài Slicer) | Toàn bộ tính toán khoa học, IO fail-closed, QC, hình học, Decision Engine, chi phí, Knowledge Base, review state machine, report guard, PDF | Không `import slicer` hoặc `import qt` hoặc `import vtk` bắt buộc (giữ khả năng test độc lập bằng `pytest` ngoài Slicer, `outputs/agent_mailbox/PROJECT_BRIEF.md:11`) |

### 2.3. Cơ chế nạp `ivn.*` bên trong Python của Slicer

- Khi khởi chạy `ImplantVN.py` trong Slicer, extension xác định thư mục gốc repo bằng `pathlib.Path(__file__).resolve().parents[2]` (trỏ về thư mục chứa `ivn/` và `slicer/`) hoặc biến cấu hình `IMPLANTVN_ROOT` nếu chạy ở chế độ cài đặt tách rời, và chèn vào `sys.path` nếu chưa có (chỉ dùng `pathlib.Path`, không hardcode `/Users/...` hay `C:\...`, `ENVIRONMENT.md:15`).
- `slicer/ImplantVN/` **không được tự chạy `pip install` làm thay đổi `numpy` có sẵn của Slicer** (`ENVIRONMENT.md:19`).

### 2.4. Bảng ánh xạ Lệnh UI → Module `ivn.*`

| Thành phần / Nút UI | Trạng thái `ivn.*` đã có (`main`) | Module `ivn.*` đích (đã có hoặc theo `TASK_BOARD.md`) | Hợp đồng vào / ra (CBCT_LPS mm) |
|---|---|---|---|
| Tạo/Mở hồ sơ ca (`IVN-...`) | `ivn.case_store` (`ivn/case_store.py:152-440`) | `create_case`, `register_source`, `verify_integrity`, `scan_dicom_identifiers`, `assert_purpose` | Đường dẫn `Path` → `cases/<id>/raw/manifest.json`, `audit.log`, danh sách findings (không lộ PHI thô) |
| Nạp CBCT DICOM | `ivn.geom.dicom_io` (`ivn/geom/dicom_io.py:40-123`) | `load_series(folder) -> Volume` | Thư mục series → `Volume(data[k,j,i], affine, spacing, series_uid)` |
| Nạp & QC mesh IOS / Bite | `ivn.mesh_qc` (`ivn/mesh_qc.py:78-157`) | `ivn.mesh_io.load_mesh` (A1-04) + `check_units` + `check_mesh` | File STL/PLY/OBJ → `(vertices, faces)` mm + dict QC; fail closed `MeshError` |
| Đổi tọa độ LPS ↔ RAS | `ivn.frames` (`ivn/frames.py:17-53`) | `lps_to_ras_points`, `ras_to_lps_points`, `lps_to_ras_matrix`, `ras_to_lps_matrix`, `assert_rigid` | Điểm `[N,3]` hoặc ma trận `4x4` rigid |
| Phân đoạn AI xương/răng/canal | Chưa có (`TASK_BOARD.md:50`) | `ivn.seg_runner` (A2-02) | `Volume` + `device` config (`cpu`/`cuda`/`mps`) → `LabelMap` (A4-01) + hash/version |
| Phân đoạn xoang hàm (R16) | Chưa có (`TASK_BOARD.md:30,51`) | `ivn.sinus` (A2-03/04: `segment_sinus_roi`, `residual_bone_height`) | `Volume` + ROI + mask xương → mask xoang + chiều cao xương còn lại |
| `"Ghép IOS"` / `"Xem khớp cắn"` | Chưa có (`TASK_BOARD.md:33,52-53`) | `ivn.reg` (A3-02/03/04) + `ivn.frames.assert_rigid` | `Volume`/răng + IOS/Bite → ma trận rigid 4x4 trong `CBCT_LPS` + TRE/RMS/p95 + gate |
| `"Đo lại"` (F05) | `ivn.geom.geometry` (`ivn/geom/geometry.py:69-166`) | `clearance_to_structure`, `width_profile`, `width_deficit` + `ivn.geom.grid.LabelMap` (A4-01) | `Implant` + `LabelMap` + `Volume` + ngưỡng cấu hình (`min_wall_mm`, `error_budget_mm`) |
| Form chất lượng xương (F06) | Chưa có (`TASK_BOARD.md:41`) | `ivn.bone_quality` (A9-03 / I012) | Mô tả cortical/trabecular/khuyết hổng + 3 chỉ báo cố định; cấm D1–D4/HU |
| Thiết kế mão & khớp cắn tĩnh | Chưa có (`TASK_BOARD.md:56`) | `ivn.crown` (A5-03) | Thư viện/STL mão + IOS + bite → pose mão + bản đồ tiếp xúc tĩnh |
| `"Tạo implant"` (F09) | `ivn.decision` (`ivn/decision/engine.py:44-64`) | `ivn.catalog` (A5-02) + `ivn.planner` (A5-01/04) + `ivn.decision.adapter` (A7-03) + `ivn.decision.decide` | Catalog + trục mão + giải phẫu + `DecisionConfig` → `DecisionResult` |
| `"Mô phỏng ghép"` (F10/F11) | `ivn.geom.geometry` (`ivn/geom/geometry.py:169-239`) | `rasterize_occupancy`, `planned_augmentation`, `ivn.sinus_lift` (A6-01/02) | `TargetBone` do BS vẽ + `CurrentBone` + ROI → mask + `planned_volume_mm3/cm3` + sai số rời rạc |
| `"So sánh"` (Bảng quyết định) | `ivn.decision`, `ivn.knowledge`, `ivn.cost` | `decision_panel.py` (**I017**) gọi `ivn.cost`, `ivn.knowledge.KnowledgeBase`, `ivn.knowledge.corrections` | `DecisionResult` + `Candidate[]` + `PlanTolerance` → `record_review` + `approved_plan` |
| `"Xuất báo cáo"` (F14) | `ivn.review`, `ivn.report_guard`, `ivn.cost` | `ivn.review.can_render`, `ivn.options` (A7-04), `ivn.schema_validate` (A9-02), `ivn.explain` + `report_guard.guard`, `ivn.report_pdf` (A9-06) | `case.json` đã duyệt toàn chuỗi → PDF, JSON, PNG, STL nghiên cứu |

---

## 3. Quy trình Lâm sàng 9 bước (Tiếng Việt) & Cổng khóa `ivn.review`

### 3.1. Bố cục chính của Giao diện (`ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:117-126`)

1. **Sidebar trái (Quản lý ca & Thanh 9 bước):**
   - Header ca bệnh nhân ẩn danh (`case_id` dạng `IVN-...`, vị trí răng `FDI`, đường lâm sàng `R46 / Ống thần kinh` hoặc `R16 / Xoang hàm`, cảnh báo `"NGHIÊN CỨU NỘI BỘ — KHÔNG DÙNG ĐIỀU TRỊ THẬT"`).
   - Danh sách tệp nguồn đầu vào (`CBCT`, `Pano`, `IOS trên`, `IOS dưới`, `Bite`) kèm đèn trạng thái QC và SHA-256 (`ivn.case_store.verify_integrity`).
   - Danh sách **9 bước đánh số 1→9**, mỗi bước hiển thị: icon khóa/mở, trạng thái `ivn.review`, và nhãn nguồn gốc (`[AI nháp]`, `[Bác sĩ đã sửa]`, `[Đã duyệt]`, `[Lỗi thời]`, `[Từ chối]`, `[Bị khóa]`).
2. **Khu vực trung tâm (3D Slicer Viewers & Điều khiển hiển thị):**
   - Thanh chuyển chế độ trên cùng: **`Chế độ Bác sĩ`** vs **`Chế độ Tư vấn Bệnh nhân`**.
   - Thanh bật/tắt nhanh **10 lớp giải phẫu** + thanh trượt **Trước / Sau (Before/After)** cho ghép xương/nâng xoang.
   - Bố cục khung nhìn (tùy biến qua `vtkMRMLLayoutNode`): mặc định **3 mặt cắt trục Implant (`Ngoài–Trong`, `Gần–Xa`, `Vuông góc trục`) + `3D View`**; có nút chuyển sang layout `MPR chuẩn + Pano CPR` hoặc `3D toàn màn hình` (cho tư vấn).
3. **Bảng bên phải (Inspector theo bước & Lịch sử phiên bản):**
   - Tab 1 — **Thao tác & Số đo bước hiện tại:** các nút nghiệp vụ (`"Đo lại"`, `"Sửa phân đoạn"`, `"Ghép IOS"`, `"Xem khớp cắn"`, `"Tạo implant"`, `"Mô phỏng ghép"`, `"So sánh"`, `"Xuất báo cáo"`), bảng số đo có đơn vị `mm`, `error_budget_mm`, `discretization_mm`, và cụm nút duyệt của bác sĩ (`"Bắt đầu rà soát"`, `"Đánh dấu đã sửa"`, `"Duyệt bước này"`, `"Từ chối"`).
   - Tab 2 — **Lịch sử phiên bản & Audit:** đọc trực tiếp từ `ReviewGraph.log` (`ivn/review.py:39,98-100`) và `audit.log` của ca, hiển thị: dữ liệu gốc → kết quả AI (`v1`) → phần bác sĩ sửa (`v2+`) → ai duyệt và lúc nào (`ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:125`).

### 3.2. Định nghĩa Đồ thị Phụ thuộc `ivn.review.ReviewGraph` cho 9 bước

Mỗi bước ánh xạ tới một hoặc nhiều `Artifact` trong `ivn.review.ReviewGraph` (`ivn/review.py:27-38`). Đồ thị phụ thuộc bắt buộc đảm bảo `Artifact.depends_on` tồn tại trước khi `ReviewGraph.add(...)` (`ivn/review.py:41-47`):

```text
case_intake (B1)
  └──► fdi_site (B2)
        ├──► anatomy_bone (B3) ──► bone_quality_form (B5b)
        ├──► anatomy_teeth (B3)
        ├──► anatomy_canal (B3, bắt buộc đường hàm dưới / R46)
        └──► anatomy_sinus (B3, bắt buộc đường hàm trên / R16 — lane độc lập)
               │
               ▼ (anatomy_teeth + case_intake)
        registration (B4)
               │
               ├──► bone_measurements (B5a, depends_on: anatomy_bone, registration, + canal/sinus)
               └──► prosthetic_plan (B6, depends_on: registration, fdi_site)
                      │
                      ▼ (prosthetic_plan + bone_measurements + bone_quality_form)
               implant_candidates (B7a)
                      │
                      ▼
               augmentation_plan (B7b, bắt buộc BS xác nhận: 'không chỉ định' hoặc 'mô phỏng ghép/nâng xoang')
                      │
                      ▼
               approved_plan (B8 — Slot SPEC I017, depends_on: implant_candidates, augmentation_plan)
                      │
                      ▼
               report_bundle (B9, depends_on: approved_plan)
```

### 3.3. Bảng Chi tiết 9 bước, Điều kiện Khóa/Mở & Hành vi Chuyển trạng thái

| Bước | Tên tiếng Việt trên UI | F | `Artifact.id` trong `ReviewGraph` | Điều kiện MỞ KHÓA bước (Gate vào) | Hành động của hệ thống & Bác sĩ trong bước | Điều kiện HOÀN TẤT / DUYỆT bước |
|---|---|---|---|---|---|---|
| **1** | **Nhập hồ sơ ca & QC đầu vào** | F01 | `case_intake` (`depends_on=[]`) | Luôn mở khi mở module; fail closed nếu thiếu `consent_and_rights.json` hoặc `assert_purpose` lỗi (`ivn/case_store.py:415-440`) | Chọn/tạo `case_id` (`IVN-...`); copy nguồn vào `raw/` qua `register_source`; chạy `verify_integrity`, `scan_dicom_identifiers`, `dicom_io.load_series`, `mesh_io.load_mesh` + `mesh_qc`. Nếu DICOM/mesh lỗi → khóa `BLOCKED`. Bác sĩ xác nhận bằng mắt không có chữ PHI đốt lên ảnh (`docs/handoff/20261204-1630-gemini-to-claude-wp01c.md:57`). | Không còn finding định danh DICOM; volume & mesh đạt QC; bác sĩ chuyển `case_intake` → `under_review` → `approved`. |
| **2** | **Pano & Vị trí mất răng FDI** | F02, F03 | `fdi_site` (`depends_on=["case_intake"]`) | `case_intake.state == "approved"` | Chạy hoặc nạp pano qua `pano.py` (**WP-02**). Bắt buộc khai báo `pano_source` (`"radiograph"` hoặc `"cbct_reconstruction"`, `ivn/case_store.py:25`). Bác sĩ kiểm tra/sửa số răng FDI và xác nhận vị trí mất răng mục tiêu (vd `46` hoặc `16`). Hiển thị cảnh báo cố định: *"Không dùng pano để đo chiều rộng ngoài–trong"* (`ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:190`). | Đã chọn đúng `site_fdi` và xác định đường giải phẫu (`mandible/canal` hoặc `maxilla/sinus`); `fdi_site` → `approved`. |
| **3** | **Phân đoạn giải phẫu 3D** *(Gate A)* | F04 | `anatomy_bone`, `anatomy_teeth`, `anatomy_canal` / `anatomy_sinus` (`depends_on=["fdi_site"]`) | `fdi_site.state == "approved"` | Chạy `ivn.seg_runner` (xương/răng/canal) ở job nền; nếu hàm trên, chạy lane riêng `ivn.sinus` (không suy xoang từ maxilla, `deep-research-report.md:134`). Nút **`"Sửa phân đoạn"`** mở Slicer Segment Editor trên vùng ROI; mọi sửa đổi tạo revision mới qua `new_version(..., state="edited_by_clinician")`. | Mọi mask bắt buộc theo site (xương, răng kề, và canal hoặc đáy xoang) đều `approved` bởi bác sĩ tại ROI quanh site (`deep-research-report.md:292`). |
| **4** | **Ghép IOS – CBCT – Bite** *(Gate B)* | F07 | `registration` (`depends_on=["anatomy_teeth", "case_intake"]`) | `anatomy_teeth.state == "approved"` và có đủ mesh `ios_upper`/`ios_lower`/`bite` đạt `mesh_qc` | Nút **`"Ghép IOS"`** chạy `ivn.reg` ở nền (landmark + robust ICP); kiểm tra mọi ma trận 4x4 qua `ivn.frames.assert_rigid` (chặn phản chiếu `det=-1`, sai scale/đơn vị). Nút **`"Xem khớp cắn"`** bật/tắt lớp bite & khớp cắn tĩnh. Bác sĩ kiểm tra TRE, RMS/p95 và rà thị giác tại ≥3 vùng trên MPR (`deep-research-report.md:144`); có thể đặt/sửa landmark thủ công nếu ICP lệch. | Các gate `ivn.reg` pass và bác sĩ xác nhận khớp trên lát cắt; `registration` → `approved`. Fail gate → giữ trạng thái `BLOCKED`, khóa Bước 5–9 (`ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:242`). |
| **5** | **Đo xương & Chất lượng xương định tính** | F05, F06 | `bone_measurements` (`depends_on=["anatomy_bone", "registration", <canal\|sinus>]`), `bone_quality_form` (`depends_on=["anatomy_bone"]`) | `anatomy_bone`, `<canal\|sinus>`, `registration` đều `approved` | Nút **`"Đo lại"`** tính chiều cao xương tới canal/đáy xoang và `width_profile` qua `ivn.geom` trên `LabelMap` đã duyệt (trả `None` nếu trục ngoài xương, `TASK_BOARD.md:34`). Form F06 gọi `ivn.bone_quality` để bác sĩ nhập nhận xét hình thái vỏ/xốp và hiển thị **3 chỉ báo cố định** (không xuất D1–D4 / HU định lượng, `outputs/agent_mailbox/to_neon/I012.md:6-9`). | Bảng số đo có provenance mặt cắt & version mask; bác sĩ duyệt `bone_measurements` và `bone_quality_form` → `approved`. |
| **6** | **Thiết kế mão ảo & Khớp cắn tĩnh** | F08 | `prosthetic_plan` (`depends_on=["registration", "fdi_site"]`) | `registration.state == "approved"` | Tạo/import mão ảo qua `ivn.crown` từ thư viện/wax-up; hiển thị bản đồ khoảng cách tiếp xúc gần–xa và răng đối diện trên bite tĩnh (cảnh báo không đại diện khớp cắn động, `ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:249`). Bác sĩ kéo/xoay/chỉnh trục phục hình mục tiêu trong 3D và MPR. | Bác sĩ xác nhận hình thể mão, tiếp xúc tĩnh và trục phục hình; `prosthetic_plan` → `approved`. |
| **7** | **Ứng viên Implant, Thiếu xương & Mô phỏng ghép** *(Gate C/D)* | F09, F10, F11 | `implant_candidates` (`depends_on=["prosthetic_plan", "bone_measurements", "bone_quality_form"]`), `augmentation_plan` (`depends_on=["implant_candidates"]`) | `prosthetic_plan`, `bone_measurements`, `bone_quality_form` đều `approved` | Nút **`"Tạo implant"`** gọi `ivn.planner` (dùng catalog nạp qua `ivn.catalog`, không tự xếp hạng) + `ivn.geom` (`clearance_to_structure`, `width_deficit`). Nếu thiếu xương và **bác sĩ bật chỉ định ghép/nâng xoang** (hệ thống không tự kết luận chỉ định, `deep-research-report.md:150,253`), nút **`"Mô phỏng ghép"`** cho vẽ/chỉnh `TargetBone` hoặc vùng nâng xoang trong ROI, gọi `rasterize_occupancy` + `planned_augmentation` / `ivn.sinus_lift` (gắn watermark *"Mô phỏng hình học dự kiến"*). Nếu không ghép, bác sĩ xác nhận tường minh `"Không chỉ định ghép"`. Chạy `ivn.decision.adapter` + `ivn.cost` + `ivn.decision.decide` và gọi `KnowledgeBase.record_proposal(...)`. | Đã sinh `DecisionResult` và ghi `proposal` (`record_id`) vào kho tri thức; bác sĩ duyệt cả `implant_candidates` và `augmentation_plan` (dù có ghép hay xác nhận không chỉ định ghép, `ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:372`) → `approved`. |
| **8** | **So sánh phương án (Bảng quyết định — *SPEC I017*) & Chốt kế hoạch** | F12, F13, WP-16b, WP-17 | `approved_plan` (`depends_on=["implant_candidates", "augmentation_plan"]`) | `implant_candidates.state == "approved"` và `augmentation_plan.state == "approved"` + `DecisionResult` hợp lệ | **Slot dành riêng cho `I017` (`WP16b_decision_panel_SPEC.md`):** Nhúng `decision_panel.py`. Hiển thị phương án bị loại kèm lý do, tập Pareto (không nhãn "tốt nhất"), phương án bị trội (thu gọn), bảng chi phí từ `ivn.cost`; bác sĩ chọn phương án gốc, hiệu chỉnh trực tiếp 3D (xem `plan_deltas`), điền lý do theo `REASON_CODES`, bấm **"Duyệt"** (hoặc "Bác bỏ tất cả") → ghi `KnowledgeBase.record_review(...)`. | Bác sĩ thật bấm **"Duyệt"** trong `decision_panel.py`, ghi thành công `record_review` (trừ trường hợp `rejected_all` không có kế hoạch xuất báo cáo), `approved_plan` → `approved`. |
| **9** | **Tư vấn & Xuất báo cáo tiếng Việt** | F14 | `report_bundle` (`depends_on=["approved_plan"]`) | `ReviewGraph.can_render("report_bundle") == True` **TRƯỚC KHI** mở bất kỳ nút xuất nào (`ivn/review.py:95-96`) | Nút **`"Xuất báo cáo"`** gọi `ivn.options` (chỉ nhận phương án đã duyệt), `ivn.cost.present_options` (`approved=True`), đóng gói `case.json` qua `ivn.schema_validate` (`null` ≠ `0`), sinh giải thích qua `ivn.explain` **bắt buộc lọc qua `ivn.report_guard.guard`** (`ivn/report_guard.py:56-58`), và xuất PDF (`ivn.report_pdf`), JSON, PNG snapshot, STL nghiên cứu (kèm cảnh báo không phải máng phẫu thuật). | Các tệp xuất được ghi vào `cases/<id>/exports/` với SHA-256/provenance; `report_bundle` → `approved`. |

### 3.4. Quy tắc Chuyển trạng thái Chính xác theo `ivn/review.py`

UI và `ImplantVNLogic` bắt buộc tuân thủ máy trạng thái định nghĩa tại `ivn/review.py:13-100`:

1. **Tập trạng thái và chuyển đổi hợp lệ (`ALLOWED`, `ivn/review.py:13-20`):**
   - `draft_ai` $\rightarrow$ `{"under_review", "edited_by_clinician", "rejected"}`
   - `edited_by_clinician` $\rightarrow$ `{"under_review"}`
   - `under_review` $\rightarrow$ `{"approved", "rejected", "edited_by_clinician"}`
   - `approved` $\rightarrow$ `{"superseded"}`
   - `rejected` $\rightarrow$ `set()`
   - `superseded` $\rightarrow$ `set()`
2. **Chặn AI/agent duyệt (`ivn/review.py:57-58` & `ivn/decision/model.py:24-26`):**
   - `ReviewGraph.transition(..., "approved", by=...)` từ chối mọi `by == "ai"` hoặc `by.startswith("agent")`.
   - `ImplantVNLogic` phải kiểm tra danh tính người dùng hiện tại (`clinician_id`) ngay ở tầng UI trước khi gọi `transition` hoặc `record_review`: từ chối chuỗi rỗng, `"ai"`, `"system"`, `"claude"`, `"gemini"`, hoặc tiền tố `"agent"` (đồng bộ với `_is_ai` tại `ivn/decision/model.py:24-26` và `ivn/knowledge/store.py:83-84`).
   - Nút `"Duyệt"` chỉ hiển thị ở **Chế độ Bác sĩ**, không bao giờ tự động kích hoạt khi job AI hoàn thành.
3. **Luồng chuẩn khi Bác sĩ giữ nguyên kết quả AI vs khi Bác sĩ chỉnh sửa:**
   - **Giữ nguyên bản AI (`version=1`):** `draft_ai` $\xrightarrow{\text{transition("under\_review")}}$ `under_review` $\xrightarrow{\text{transition("approved")}}$ `approved`.
   - **Sửa ngay từ bản AI đầu (`version=1`):** `draft_ai` $\xrightarrow{\text{transition("edited\_by\_clinician")}}$ `edited_by_clinician` $\xrightarrow{\text{transition("under\_review")}}$ `under_review` $\xrightarrow{\text{transition("approved")}}$ `approved`.
   - **Sửa lại một artifact ĐÃ `approved` (hoặc tạo lại artifact đang `superseded` / `rejected`):** Vì `ALLOWED["approved"]` chỉ cho phép `{"superseded"}`, còn `rejected` và `superseded` có tập chuyển tiếp rỗng (`ivn/review.py:17-19`), `ImplantVNLogic` **bắt buộc gọi `ReviewGraph.new_version(aid, by=actor, state=...)`** (`ivn/review.py:62-74`):
     - Nếu bác sĩ sửa tay: gọi `new_version(aid, by=clinician_id, state="edited_by_clinician")`, sau đó bác sĩ rà lại qua `transition(aid, "under_review", ...)` $\rightarrow$ `transition(aid, "approved", ...)`.
     - Nếu hệ thống chạy lại AI sau khi bước trước đổi: gọi `new_version(aid, by="system", state="draft_ai")` (tăng `version += 1` và giữ vết lịch sử AI mới).
4. **Lan truyền `superseded` tự động (`ivn/review.py:68-74`):**
   - Bất kỳ khi nào `new_version(aid, ...)` được gọi trên bước $k$ (ví dụ bác sĩ sửa lại ống thần kinh ở Bước 3, hoặc sửa vị trí mão ở Bước 6), `ReviewGraph` tự động trả về danh sách `hit = downstream(aid)` và chuyển mọi artifact phía sau sang `"superseded"`.
   - Ngay khi nhận danh sách `hit`, UI phải:
     1. Khóa ngay nút `"Xuất báo cáo"` (vì `can_render("report_bundle")` lập tức thành `False`, `ivn/review.py:95-96`) và ẩn các kế hoạch cũ khỏi **Chế độ Tư vấn Bệnh nhân**.
     2. Hiển thị banner cảnh báo màu hổ phách/đỏ trên từng bước thuộc `hit`: *"Dữ liệu đầu vào từ Bước X (vN) đã thay đổi — kết quả bước này đã lỗi thời (`superseded`), cần tính lại và duyệt lại."*
     3. Không tự động xóa phiên bản cũ trên đĩa; lưu vết phiên bản để đối chiếu (`deep-research-report.md:126`).
5. **Phân biệt trực quan bước AI tạo vs bước có người sửa (`PROJECT_CONTEXT.md:19`):**
   - Trên cả thanh 9 bước (trái) và header panel (phải), mọi bước đều gắn **hai thông tin độc lập**:
     - **Trạng thái duyệt (`state`):** `Nháp` / `Đang rà soát` / `Đã duyệt` / `Lỗi thời` / `Từ chối` / `Bị khóa`.
     - **Nhãn nguồn gốc (`provenance_tag`):**
       - `[AI tạo]` (màu xanh dương nhạt): artifact tạo bởi AI/thuật toán và trong chuỗi lịch sử của `version` hiện tại chưa có sự kiện `to == "edited_by_clinician"`.
       - `[Bác sĩ đã sửa • vN]` (màu tím/ngọc nổi bật + icon bút): `state == "edited_by_clinician"` hoặc `ReviewGraph.log` ghi nhận sự kiện chỉnh sửa thủ công cho phiên bản hiện hành, kèm tooltip: người sửa, thời điểm, tóm tắt khác biệt (ví dụ số voxel sửa hoặc `plan_deltas`).
       - `[Bác sĩ nhập]` (màu xanh lá nhạt): bước thuần do con người khởi tạo (vd Bước 5 Form F06, Bước 7 `TargetBone`).

### 3.5. Hợp đồng Slot Bước 8 với SPEC riêng `I017` (`WP16b_decision_panel_SPEC.md`)

Theo `outputs/agent_mailbox/to_carbon/I007.md:9` và `outputs/agent_mailbox/to_carbon/I017.md:1-16`, shell `WP-03` **không tự thiết kế nội dung bảng so sánh Pareto**, mà định nghĩa **ranh giới slot** để `slicer/ImplantVN/decision_panel.py` (`WP-16b`) cắm vào Bước 8:

- **Dữ liệu shell truyền vào slot (`DecisionSlotContext`):**
  - `case_id: str`, `site_fdi: int`, `clinician_id: str`
  - `decision_result_dict: dict` (`DecisionResult.to_dict()`, `ivn/decision/engine.py:37-41`)
  - `candidates: list[Candidate]` (`ivn/decision/model.py:73-90`)
  - `decision_config: DecisionConfig` (`ivn/decision/model.py:124-155`)
  - `plan_tolerance: PlanTolerance` (`ivn/knowledge/corrections.py:19-32`)
  - `knowledge_base: KnowledgeBase` (`ivn/knowledge/store.py:55-158`) và `proposal_record_id: str`
  - `price_catalog: dict | None` (nếu có từ `ivn.cost.load_price_catalog`)
- **Callback shell cung cấp cho slot (chỉ cầu nối MRML, zero calculation):**
  - `preview_plan_in_3d(plan: ImplantPlan)` → cập nhật node mô phỏng implant trong RAS qua `mrml_bridge.py` + gọi `reslice.align_to_implant(...)` (**strictly via `ivn.frames`**).
  - `bind_3d_interaction_callback(on_pose_changed_lps)` → chuyển động kéo trục/platform từ Slicer interaction handle về tọa độ `CBCT_LPS` (qua `ivn.frames.ras_to_lps_matrix`) để `decision_panel.py` gọi `ivn.knowledge.plan_deltas` hiển thị trực tiếp.
  - `on_review_committed(verdict: str, approved_plan: ImplantPlan | None)` → chuyển `approved_plan` trong `ReviewGraph` theo đúng quy tắc §3.4 và mở khóa Bước 9 (nếu `verdict != "rejected_all"` và `approved_plan is not None`).

---

## 4. Chế độ Bác sĩ vs Chế độ Tư vấn Bệnh nhân

| Tiêu chí | Chế độ Bác sĩ (`clinician`) | Chế độ Tư vấn Bệnh nhân (`patient_consultation`) |
|---|---|---|
| **Mục đích** | Phân tích, đo đạc, hiệu chỉnh, kiểm soát rủi ro và phê duyệt (`ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:124`) | Giải thích trực quan tình trạng, phương án **đã duyệt** và chi phí minh bạch cho bệnh nhân |
| **Điều kiện dữ liệu hiển thị** | Xem được `draft_ai`, `edited_by_clinician`, `under_review`, `approved`, `superseded`, và bảng phương án `BLOCKED`/bị loại | **CHỈ hiển thị dữ liệu có `state == "approved"`**. Nếu `approved_plan` chưa `"approved"` → khóa màn hình chi tiết phương án, hiện thông báo *"Đang chờ bác sĩ xác nhận phương án"* |
| **Quyền chỉnh sửa** | Đầy đủ (Segment Editor, landmark/ICP, crown, implant handle, `TargetBone`, form F06, nút Duyệt) | **Chỉ đọc (Read-only)** — ẩn toàn bộ nút chỉnh sửa kỹ thuật, ẩn nút duyệt |
| **Bảng số liệu & thuật ngữ** | Đầy đủ `value_mm`, `error_budget_mm`, `value_after_budget_mm`, `discretization_mm`, TRE/RMS/p95, `REASON_CODES`, `ReviewGraph.log` | Ngôn ngữ tiếng Việt phổ thông; không hiển thị chỉ số lỗi kỹ thuật rối mắt; không hiển thị D1–D4/HU (`ivn.bone_quality`) |
| **So sánh phương án & Chi phí** | Đầy đủ bảng Pareto + phương án bị loại + bị trội (`I017`) | Chỉ các phương án **đã được bác sĩ duyệt** qua `ivn.options` & `ivn.cost.present_options` (`approved=True`, `ivn/cost.py:99,173`); ngân sách chỉ gắn cờ `within_budget` để sắp xếp, không lọc bỏ phương án; đánh dấu rõ mục ước lượng (`has_uncertain_components`, vd ghép xương làm tròn `0.5 cc`, `ivn/cost.py:134-147`) |
| **Hiển thị ghép xương / nâng xoang** | Bật/tắt `CurrentBone`, `TargetBone`, `PlannedAugmentation` + kiểm tra `voxel_count` & sai số biên | Thanh trượt **Trước / Sau (Before/After)** kèm nhãn cố định: *"Mô phỏng hình học dự kiến để giải thích phương án — không dự đoán lành thương hay lượng vật liệu thực"* (`ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:289`) |
| **Giải thích văn bản (LLM)** | Xem bản nháp JSON + kiểm tra lỗi `report_guard` | Mọi đoạn văn giải thích bắt buộc đã qua `ivn.report_guard.guard(...)` (`ivn/report_guard.py:56-58`); nếu bất kỳ con số nào lệch case JSON → tự động dùng văn mẫu an toàn |
| **An toàn PHI** | Chỉ hiện `case_id` ẩn danh (`IVN-...`) | Chỉ hiện `case_id` ẩn danh + `site_fdi`; không lưu/chụp màn hình tên bệnh nhân vào file export |

---

## 5. Các lớp hiển thị 3D/2D & Mặt cắt theo Trục Implant

### 5.1. Danh sách 10 lớp hiển thị bật/tắt (`layers.py`)

Mỗi lớp có: checkbox bật/tắt (`visible`), thanh kéo độ trong suốt (`opacity 0–100%`), màu chuẩn phân biệt rõ, và nhãn `[AI]` / `[BS sửa]` / `[Đã duyệt]`:

| # | Lớp hiển thị (Tiếng Việt) | ID lớp / Nguồn dữ liệu | Loại MRML Node (Slicer RAS) | Quy tắc hiển thị & An toàn |
|---|---|---|---|---|
| 1 | **Ảnh CBCT gốc** | `cbct_volume` (`ivn.geom.dicom_io.Volume`) | `vtkMRMLScalarVolumeNode` | Hỗ trợ chỉnh Window/Level (`Xương` / `Răng` / `Mô mềm`); gán tag provenance `"CBCT gray value ≠ calibrated HU"` (`ivn/geom/dicom_io.py:121`). |
| 2 | **Xương hàm (CurrentBone)** | `bone` (`ivn.seg_runner` / Segment Editor) | `vtkMRMLSegmentationNode` (segment `bone`) | Màu ngà trung tính; nguồn tính `width_profile` và `CurrentBone` (`ivn/geom/geometry.py:129,208`). |
| 3 | **Ống thần kinh hàm dưới (IAN)** | `canal` (`ivn.seg_runner` / BS sửa) | `vtkMRMLSegmentationNode` (segment `mandibular_canal`) | Màu cam/đỏ cảnh báo; **bắt buộc hiển thị nổi bật trên đường R46**; giữ segment riêng để không lẫn vào xương. |
| 4 | **Xoang hàm & Đáy xoang** | `sinus` (`ivn.sinus`, lane riêng) | `vtkMRMLSegmentationNode` (segment `maxillary_sinus`) | Màu xanh ngọc/cyan; **bắt buộc tách khỏi maxilla** (`ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:201`); trọng tâm đường R16. |
| 5 | **Răng & Chân răng kế cận** | `teeth` (`ivn.seg_runner` / BS sửa) | `vtkMRMLSegmentationNode` (segment `teeth`) | Màu trắng kem mờ; dùng kiểm tra khoảng cách tới chân răng kề (`R45/R47` hoặc `R15/R17`). |
| 6 | **Scan trong miệng (IOS trên/dưới)** | `ios_upper`, `ios_lower` (`ivn.mesh_io` + `ivn.reg`) | `vtkMRMLModelNode` dưới `vtkMRMLLinearTransformNode` | Hiển thị đường viền giao cắt (slice intersection) trên MPR để bác sĩ kiểm registration; **không bao giờ bake transform xóa parent node** (`deep-research-report.md:100`). |
| 7 | **Bite scan (Khớp cắn tĩnh)** | `bite` (`ivn.mesh_io` + `ivn.reg`) | `vtkMRMLModelNode` dưới `vtkMRMLLinearTransformNode` | Mặc định tắt ngoài Bước 4 & Bước 6; nút `"Xem khớp cắn"` bật cùng 2 hàm IOS ở trạng thái khớp tĩnh. |
| 8 | **Mão phục hình ảo** | `virtual_crown` (`ivn.crown`) | `vtkMRMLModelNode` (tùy chọn colormap tiếp xúc tĩnh) | Màu trắng ngà bán trong suốt; hiện trục phục hình mục tiêu; chuyển màu cảnh báo tại vùng xuyên/chạm răng đối kháng hoặc răng kề. |
| 9 | **Hình bao Implant & Vùng an toàn** | `implant_envelope`, `safety_margin` (`ImplantPlan` / `Implant`) | `vtkMRMLModelNode` (khối trụ catalog + vỏ biên bao mờ) | Khối trụ đúng `diameter_mm` × `length_mm` từ catalog; vỏ `safety_margin` lấy bán kính từ `error_budget_mm` / chính sách được duyệt (**không hardcode 2.0 mm** — nếu chưa cấu hình, gắn nhãn `THAM_SO_MO` và ẩn vỏ hoặc đọc giá trị từ config test có nhãn cảnh báo). |
| 10 | **Vùng ghép xương / Nâng xoang dự kiến** | `planned_augmentation` (`TargetBone \ CurrentBone`) | `vtkMRMLSegmentationNode` / `vtkMRMLModelNode` | Màu xanh lá/hổ phách tương phản + thanh trượt **Before/After** (`ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:284-285`); luôn kèm chú thích thể tích là **hình học dự kiến**, không phải lượng vật liệu hay dự đoán sinh học (`ivn/geom/geometry.py:237-238`). |

### 5.2. Mặt cắt theo Trục Implant (Oblique MPR) & Pano Cong (CPR) (`reslice.py`)

Mọi tính toán vector cơ sở phải cho kết quả nhất quán với `ivn/geom/geometry.py:47-51,129-135` và chuyển đổi sang `RAS` **chỉ qua `ivn.frames`**:

1. **Xây dựng khung trực chuẩn implant trong `CBCT_LPS` (mm):**
   - Đầu vào từ `ImplantPlan` (`ivn/decision/model.py:35-36`): `platform_lps` ($P_0$), vector trục đơn vị `axis_lps` ($\hat{a}$, chiều từ platform về apex), và vector hướng ngoài–trong tham chiếu `bl_dir_lps` ($\vec{b}_{ref}$, tương tự tham số `bl_dir_lps` trong `ivn/geom/geometry.py:129-135`).
   - Chiếu vuông góc $\vec{b}_{ref}$ lên mặt phẳng trực giao $\hat{a}$:
     $$\vec{b}_\perp = \vec{b}_{ref} - (\vec{b}_{ref} \cdot \hat{a})\hat{a}, \qquad \hat{u}_{bl} = \frac{\vec{b}_\perp}{\|\vec{b}_\perp\|}$$
     (nếu $\|\vec{b}_\perp\| < 10^{-6}$, fallback sang phép trực chuẩn ổn định kiểu `_orthonormal(axis_lps)` tại `ivn/geom/geometry.py:47-51` và cảnh báo bác sĩ chọn hướng ngoài–trong).
   - Chọn vector hướng gần–xa trực giao sao cho hệ 3 trục thuận tay phải:
     $$\hat{v}_{md} = \hat{a} \times \hat{u}_{bl} \quad \text{(kiểm tra } \det([\hat{u}_{bl}, \hat{v}_{md}, \hat{a}]) = +1\text{)}$$
   - Ma trận tư thế implant 4×4 trong `CBCT_LPS` tại độ sâu $t \in [0, L]$ (mm) với tâm $C(t) = P_0 + t\,\hat{a}$:
     $$T_{\text{LPS}}(t) = \begin{bmatrix} \hat{u}_{bl} & \hat{v}_{md} & \hat{a} & C(t) \\ 0 & 0 & 0 & 1 \end{bmatrix}$$
   - Kiểm tra bắt buộc bằng `ivn.frames.assert_rigid(T_lps, name="implant_reslice_lps")` (`ivn/frames.py:36-48`).
2. **Chuyển đổi `CBCT_LPS` $\rightarrow$ Slicer `RAS` (CẤM tự nhân `-1`):**
   - Gọi duy nhất:
     `T_ras = ivn.frames.lps_to_ras_matrix(T_lps)` (`ivn/frames.py:25-30`)
   - Kiểm tra lại sau chuyển đổi:
     `ivn.frames.assert_rigid(T_ras, name="implant_reslice_ras")`
   - Lưu ý quan trọng: vì $\det(\operatorname{diag}(-1,-1,1,1)) = +1$, `lps_to_ras_matrix` bảo toàn tính thuận tay phải ($\det = +1$), không làm đảo trái/phải của giải phẫu bệnh nhân.
3. **Gán vào 3 `vtkMRMLSliceNode` liên kết (Oblique MPR):**
   - Với `T_ras` có 3 cột xoay là $(\vec{u}_{ras}, \vec{v}_{ras}, \vec{a}_{ras})$ và cột tịnh tiến $C_{ras}(t)$:
     - **Khung 1 — Mặt cắt Ngoài–Trong (`Slice_BL`, thay thế/cấu hình `Red` hoặc custom view):** Trục X màn hình = $\vec{u}_{ras}$ (ngoài–trong), Trục Y màn hình = $-\vec{a}_{ras}$ (đỉnh sống hàm hướng lên trên, apex hướng xuống dưới), Pháp tuyến = $\vec{u}_{ras} \times (-\vec{a}_{ras}) = \vec{v}_{ras}$, Gốc = $C_{ras}(t)$. Kiểm tra `assert_rigid` trước khi gọi `sliceNode.SetSliceToRAS(vtkMatrix)`. Đây là mặt cắt dùng để đối chiếu trực tiếp với `width_profile` (`ivn/geom/geometry.py:129-156`) và độ dày bản xương ngoài/trong.
     - **Khung 2 — Mặt cắt Gần–Xa (`Slice_MD`, `Yellow` hoặc custom view):** Trục X màn hình = $\vec{v}_{ras}$ (gần–xa), Trục Y màn hình = $-\vec{a}_{ras}$ (trên–dưới), Pháp tuyến = $\vec{v}_{ras} \times (-\vec{a}_{ras}) = -\vec{u}_{ras}$, Gốc = $C_{ras}(t)$. Dùng kiểm tra răng kề cận, mão đối kháng và khoảng cách đỉnh/đáy tới ống thần kinh hoặc đáy xoang.
     - **Khung 3 — Mặt cắt Vuông góc trục (`Slice_AxialImplant`, `Green` hoặc custom view):** Trục X = $\vec{u}_{ras}$, Trục Y = $\vec{v}_{ras}$, Pháp tuyến = $\vec{a}_{ras}$, Gốc = $C_{ras}(t)$. Có thanh trượt độ sâu $t$ (mm) dọc thân implant ($t = 0$ tại platform, $t = L$ tại apex) khớp chính xác với danh sách `depths_mm` của `width_profile`.
   - **Liên kết Crosshair & Đo đối chiếu:** Khi bác sĩ chọn một phương án hoặc kéo con trỏ trên 1 lát cắt, `reslice.py` đồng bộ tâm `C(t)` trên cả 3 mặt cắt và 3D View; giữ thanh thước tỉ lệ mm vật lý và chữ định hướng giải phẫu (`B/L`, `M/D`, `R/L`, `A/P`, `S/I`) khớp với Slicer `RAS`.
4. **Mặt cắt Pano cong (CPR) trong `pano.py` (WP-02):**
   - Dùng spline cung hàm đặt trên lát axial tại mức thân/cổ răng; tạo bản tái tạo cong (Curved Planar Reformat) dọc cung răng khi chọn `pano_source="cbct_reconstruction"`, hiển thị kèm lát cắt ngang (cross-section) vuông góc đường cong cung hàm tại site mất răng.

---

## 6. Tương thích Đa nền tảng (Windows x64 + macOS ARM64) & Thực thi Không treo UI

### 6.1. Ràng buộc Môi trường & Tương thích Python/NumPy của Slicer (`ENVIRONMENT.md:12-22`)

1. **Hai đích vận hành:**
   - **Windows x64 (máy trạm phòng khám — đích chính):** 3D Slicer ≥5.8, DentalSegmentator + pretrained model, CUDA nếu có GPU NVIDIA, dữ liệu thật `cases/` (`ENVIRONMENT.md:10`).
   - **macOS ARM64 (MacBook Pro M1 16 GB — máy phát triển):** viết code, pytest, chạy Slicer UI với synthetic phantom; không có GPU acceleration cho DentalSegmentator trên Apple Silicon (`THIRD_PARTY.md:6`, `deep-research-report.md:17`).
2. **Phiên bản Python & NumPy bên trong Slicer (`ENVIRONMENT.md:19`, `CURRENT_STATE.md:57`):**
   - Code chạy trong `slicer/ImplantVN/` và các hàm `ivn.*` được gọi từ Slicer chạy bằng **Python nhúng của Slicer**, hiện **chưa xác minh** phiên bản chính xác cho tới khi Huy chạy `scripts/workstation_check.py` trên máy trạm để thu `workstation_report.json`.
   - **Quy tắc bắt buộc:**
     - **Không bao giờ** `pip install` ghi đè `numpy` đi kèm Slicer.
     - Tránh dùng tính năng chỉ có ở `numpy >= 2.0` (như `np.trapezoid`, thay đổi hành vi ép kiểu `NEP 50` hoặc `copy=False` mới) và tránh cú pháp Python ≥3.11 (như `datetime.UTC`, `Self`, `tomllib`) trong cả `slicer/ImplantVN/` lẫn đường gọi runtime của `ivn.*`, bảo đảm chạy sạch từ **Python 3.10+** và cả NumPy `1.26.x` lẫn `2.x` (`ENVIRONMENT.md:19`).
3. **Kiểm tra phần cứng lúc khởi động (`env_check.py`):**
   - Khi mở module `ImplantVN`, `env_check.py` kiểm tra trực tiếp từ runtime Slicer (dùng logic tương đương `slicer_info()`, `torch_info()`, `ram_gb()` trong `scripts/workstation_check.py:17-70`) và đối chiếu với `scripts/workstation_report.json` nếu tồn tại:
     - Hiển thị rõ: phiên bản Slicer (`>= 5.8`), trạng thái extension `DentalSegmentator` & `SegmentEditorExtraEffects`, backend `cuda` vs `cpu` (truyền tường minh tham số `device` xuống `ivn.seg_runner`, không giả định có GPU, `ENVIRONMENT.md:18`), dung lượng RAM trống.
     - Nếu thiếu `DentalSegmentator` → không crash; vô hiệu hóa nút chạy AI tự động và hướng dẫn chuyển sang luồng phân đoạn bán tự động (`Segment Editor`) + thông báo rõ nguồn gốc thủ công (`deep-research-report.md:134`).

### 6.2. Đường dẫn, Mã hóa UTF-8 & Render Font tiếng Việt

1. **Đường dẫn (`ENVIRONMENT.md:15`):** Dùng `pathlib.Path` 100%; không nối chuỗi bằng `/` hay `\`; khi lưu vào `manifest.json` hoặc `case.json` dùng `.as_posix()` (`ivn/case_store.py:201`). Xử lý an toàn đường dẫn có dấu cách trên Windows (vd `C:\Users\<user>\AppData\Local\slicer.org\Slicer 5.8.x\...`, `scripts/workstation_check.py:5`) và trường hợp không phân biệt hoa/thường trên NTFS/APFS.
2. **UTF-8 (`ENVIRONMENT.md:16`):** Mọi thao tác đọc/ghi file text, JSON, log bắt buộc truyền `encoding="utf-8"`, `json.dumps(..., ensure_ascii=False)`.
3. **Hiển thị tiếng Việt có dấu trên Windows & macOS:**
   - Mọi widget Qt (`QLabel`, `QPushButton`, `QTableWidget`, `QMessageBox`) sử dụng chuỗi Unicode Python chuẩn và danh sách fallback font có hỗ trợ tiếng Việt (`Segoe UI`, `Arial`, `DejaVu Sans` trên Windows; `.AppleSystemUIFont`, `Helvetica Neue`, `DejaVu Sans` trên macOS) — không hardcode font chỉ có trên macOS.
   - **Cảnh báo kỹ thuật cho VTK overlay:** các actor chữ mặc định của VTK (`vtkCornerAnnotation`, `vtkTextActor`) sử dụng bitmap font ASCII tích hợp nên **sẽ bị lỗi ô vuông/mất dấu tiếng Việt**. Do đó, mọi chú thích tiếng Việt trên khung nhìn 2D/3D phải ưu tiên render bằng Qt overlay widget gắn trên viewport hoặc cấu hình `vtkTextProperty.SetFontFamily(vtk.VTK_FONT_FILE)` trỏ tới file `.ttf` đa nền tảng đóng gói trong `slicer/ImplantVN/Resources/Fonts/`.

### 6.3. Thực thi Bất đồng bộ Không treo Giao diện & Giới hạn RAM 16 GB

1. **Kiến trúc tác vụ nền (`jobs.py`, `deep-research-report.md:126,487`):**
   - Các tác vụ nặng (`SEGMENT_CBCT` qua `ivn.seg_runner`, `REGISTER_IOS` qua `ivn.reg`, `EVALUATE_IMPLANT_CANDIDATES` qua `ivn.planner` + `ivn.decision.adapter`) **bắt buộc chạy không chặn luồng Qt chính** (dùng `qt.QProcess` gọi `PythonSlicer` hoặc Slicer CLI module, hoặc `QThread` cho tác vụ thuần CPU không đụng VTK/MRML, giám sát qua `qt.QTimer`).
   - **Luật an toàn luồng:** Thread/Process nền **không bao giờ đọc hoặc sửa trực tiếp MRML node**; chỉ đọc/ghi file đầu vào/ra trong `cases/<id>/derived/` (dưới định dạng chuẩn `CBCT_LPS`) và phát tín hiệu hoàn tất về luồng Qt chính để `mrml_bridge.py` nạp kết quả vào MRML scene và cập nhật `ReviewGraph`.
   - Giao diện bắt buộc có: thanh tiến trình, trạng thái tác vụ, nút **`"Hủy tác vụ"`** (cancel sạch process con, không cập nhật dở dang vào `ReviewGraph`), và log không chứa PHI (`ENVIRONMENT.md:43`).
2. **Cache bất biến theo hash đầu vào (`deep-research-report.md:126`, `TASK_BOARD.md:50`):**
   - Trước khi chạy phân đoạn AI hoặc registration, `jobs.py` kiểm tra hash đầu vào (`cbct_sha256 + model_commit + config_hash`). Nếu đã có kết quả khớp hash trong `cases/<id>/derived/`, đề xuất nạp lại ngay để tránh chạy lại tốn nhiều phút trên CPU.
3. **Giới hạn RAM 16 GB (`ENVIRONMENT.md:22`, `CURRENT_STATE.md:24`):**
   - CBCT thật ~10⁸ voxel (~400 MB cho một mảng `float32`). UI không giữ bản sao `float32`/`float64` toàn volume trong Python ngoài `vtkMRMLScalarVolumeNode` của Slicer; mọi phép đo vùng ghép (`rasterize_occupancy`, `planned_augmentation`) và EDT chạy qua `ivn.geom` phải truyền `roi` / `bbox_lps` crop theo vùng site (sau khi A4-02 hoàn tất), tránh tràn RAM trên máy dev 16 GB và máy phòng khám.

---

## 7. Xử lý Lỗi Fail-Closed & Danh mục `THAM_SO_MO`

### 7.1. Bảng Tương tác Fail-Closed (UI Status = `BLOCKED`)

| Tình huống lỗi từ `ivn.*` | Ngoại lệ / Tín hiệu nguồn | Phản ứng bắt buộc của Shell UI |
|---|---|---|
| Sai/thiếu quyền mục đích hoặc thu hồi | `CaseError` từ `ivn.case_store.assert_purpose` (`ivn/case_store.py:415-440`) | Chặn mở/xử lý ca; hiển thị lý do; không nạp dữ liệu vào MRML |
| Phát hiện thẻ PHI DICOM hoặc sai checksum | `scan_dicom_identifiers` có finding hoặc `verify_integrity` raise `CaseError` (`ivn/case_store.py:287-412`) | Khóa Bước 2–9 ở `BLOCKED`; liệt kê **chỉ tên tag và tên file tương đối** (không in giá trị PHI thô, `ivn/case_store.py:9`) |
| DICOM thiếu lát, lệch orientation, gantry tilt | `IngestError` từ `ivn.geom.dicom_io.load_series` (`ivn/geom/dicom_io.py:40-111`) | Khóa Bước 2–9; thông báo lỗi hình học DICOM rõ bằng tiếng Việt; cấm tự đoán spacing |
| IOS/Bite sai đơn vị (m/cm/inch/µm) hoặc suy biến | `MeshError` từ `ivn.mesh_qc.check_units` / `check_mesh` (`ivn/mesh_qc.py:78-157`) | Từ chối mesh; **không tự nhân 1000 hay 25.4**; yêu cầu bác sĩ/kỹ thuật viên xuất lại đúng mm |
| Transform phản chiếu / có scale / lệch grid | `FrameError` (`ivn/frames.py:36-48`) hoặc `GeometryError` (`ivn/geom/geometry.py:40-44` + A4-01) | Hủy cập nhật MRML; chuyển bước sang `BLOCKED` với cảnh báo *"Nguy cơ đảo trái/phải hoặc lệch lưới tọa độ"* |
| Mask rỗng / Implant ngoài FOV / Trục ngoài xương | `GeometryError` (`ivn/geom/geometry.py:78-86,144-145`) hoặc `width_mm is None` (A4-01) | Hiển thị `"Không tính được"` (`—`), **tuyệt đối không hiển thị `0.0 mm` hay `"An toàn"`** |
| Registration fail gate / thiếu răng tham chiếu | `RegistrationResult` fail gate (`to_carbon/I004.md:11`) | Cho phép xem 3D/MPR, nhưng khóa Bước 5–9 (`BLOCKED`) |
| Không có phương án đạt ràng buộc cứng | `DecisionResult.no_feasible == True` (`ivn/decision/engine.py:34-35`) | Chuyển vào Bước 8 (`I017`) hiển thị rõ toàn bộ lý do loại; không tự nới ngưỡng |
| Bảng giá hết hạn / thiếu mục / chưa duyệt | `CostError` (`ivn/cost.py:48-187`) | Ẩn tổng tiền ước lượng, hiển thị cảnh báo *"Bảng giá hết hạn/chưa hợp lệ"* |
| Chuỗi hash EKB hỏng hoặc upstream chưa duyệt | `KnowledgeError` (`ivn/knowledge/store.py:151-157`) hoặc `can_render == False` (`ivn/review.py:95-96`) | Khóa hoàn toàn Bước 9 (`"Xuất báo cáo"`) và ẩn Chế độ Bệnh nhân |

### 7.2. Bảng Tham số Mở (`THAM_SO_MO`) — Cấm Hardcode trong Code UI

Mọi tham số dưới đây **không được gán giá trị mặc định mang tính quyết định lâm sàng trong `slicer/ImplantVN/`**; phải đọc từ file cấu hình có trường `approved_by` là chuyên gia thật (không phải AI/agent):

| Mã tham số | Ý nghĩa sử dụng trong Slicer Shell | Nguồn đọc / Trạng thái hiện tại |
|---|---|---|
| `THAM_SO_MO-01` | Biên phát hiện đơn vị cung răng IOS (`MIN_ARCH_EXTENT_MM`, `MAX_ARCH_EXTENT_MM`) | Hiện có giá trị tạm `[15.0, 200.0] mm` gắn nhãn `THAM_SO_MO` tại `ivn/mesh_qc.py:9-11,19-21`; UI chỉ truyền vào nếu có config phòng khám |
| `THAM_SO_MO-02` | Bán kính vỏ `safety_margin` hiển thị quanh implant trên 3D/MPR (tương ứng `error_budget_mm` / margin chính sách) | Đọc từ `DecisionConfig` / policy profile có người duyệt (`deep-research-report.md:138`, `ivn/geom/geometry.py:70`) |
| `THAM_SO_MO-03` | Độ dày thành xương tối thiểu `min_wall_mm` và danh sách độ sâu `depths_mm` đo `width_profile` | Bắt buộc cấu hình theo hãng trụ/ca (`ivn/geom/geometry.py:130,162`); không có mặc định lâm sàng |
| `THAM_SO_MO-04` | Ngưỡng gate registration (TRE tối đa, RMS/p95, số răng tham chiếu tối thiểu) | Đang mở theo `to_carbon/I004.md:11`, chờ A3-02/03 + bác sĩ/Lead chốt |
| `THAM_SO_MO-05` | Ngưỡng `PlanTolerance` (`position_mm`, `angle_deg`, `diameter_mm`, `length_mm`) | Bắt buộc chuyên gia duyệt (`ivn/knowledge/corrections.py:20-32`) |
| `THAM_SO_MO-06` | Thời gian timeout tối đa cho background job AI/ICP trên máy trạm | Chờ số liệu benchmark từ `workstation_report.json` (`ENVIRONMENT.md:12,28`) |

---

## 8. Checklist Kiểm thử Bằng Tay cho Bác sĩ tại Máy trạm Windows (Manual Verification)

> Thực hiện trên **máy trạm Windows x64 phòng khám** với **3D Slicer ≥5.8** sau khi WP-03 (`A9-04`) và `I017` được triển khai. Dùng ca phantom synthetic trước, sau đó mới thử trên 2 ca thật đã ẩn danh (R46 hàm dưới và R16 hàm trên) có `consent_and_rights.json`.

- [ ] **M1 — Môi trường & Font tiếng Việt:** Mở Slicer ≥5.8, kích hoạt module `ImplantVN`. Kiểm tra bảng trạng thái đọc được `workstation_report.json` (hiển thị đúng GPU/CUDA hoặc CPU, RAM, phiên bản Slicer), **không** có lỗi import `ivn` hay xung đột `numpy`, toàn bộ chữ tiếng Việt 9 bước hiển thị rõ dấu (không ô vuông/lỗi font).
- [ ] **M2 — Nhập ca & Chống lộ PHI (F01):** Thử nạp thư mục CBCT chứa tag định danh giả chưa xóa hoặc thiếu `consent_and_rights.json` → kiểm tra UI chuyển `BLOCKED` và không in giá trị tên/ngày sinh ra màn hình hay log. Nạp ca chuẩn `IVN-...` → kiểm tra toàn bộ nguồn `raw/` đúng hash.
- [ ] **M3 — Đọc nhầm đơn vị IOS & Lỗi DICOM (F01):** Nạp thử một file IOS xuất ở đơn vị mét hoặc inch → kiểm tra UI báo lỗi `MeshError` và từ chối (không tự scale). Xác nhận chỉ nạp tiếp khi đủ IOS trên/dưới/bite đạt QC.
- [ ] **M4 — Khóa tuần tự 9 bước & Pano FDI (F02):** Khi Bước 1 chưa bấm `"Duyệt"`, xác nhận Bước 2–9 bị khóa nút thao tác chính. Duyệt Bước 1 → mở Bước 2, kiểm tra `pano_source` hiển thị đúng (`radiograph` hay `cbct_reconstruction`), xác nhận FDI `46` (ca R46) hoặc `16` (ca R16) và thấy cảnh báo không dùng pano đo bề rộng xương.
- [ ] **M5 — Phân đoạn giải phẫu không treo UI & Nhãn BS sửa (F04):** Bấm chạy phân đoạn AI ở Bước 3 → kiểm tra cửa sổ Slicer vẫn kéo/zoom mượt và có nút `"Hủy tác vụ"`. Khi xong, xác nhận bước mang nhãn **`[AI tạo]`**. Mở nút `"Sửa phân đoạn"` chỉnh vài voxel ống thần kinh (R46) hoặc đáy xoang (R16) → kiểm tra nhãn tự đổi thành **`[Bác sĩ đã sửa]`**, và thử đường R16 xác nhận xoang tách riêng khỏi xương hàm trên.
- [ ] **M6 — Khớp tọa độ, Trái/Phải & Registration (F07):** Ở Bước 4 bấm `"Ghép IOS"` và `"Xem khớp cắn"`. Kiểm tra trên 3 lát cắt chữ định hướng `R/L` (phải/trái) khớp đúng răng thật của ca (không lộn gương), viền IOS ôm sát men răng trên CBCT tại ≥3 vùng khác nhau.
- [ ] **M7 — Đo đối chiếu trên Mặt cắt Trục Implant (F05, F06):** Chọn một vị trí/trục implant; kiểm tra 3 mặt cắt `Ngoài–Trong`, `Gần–Xa`, `Vuông góc trục` xoay theo đúng trục implant và thanh trượt độ sâu hoạt động. Bác sĩ dùng thước đo tay trên chính mặt cắt `Ngoài–Trong` / `Gần–Xa` so với bảng `width_profile` và clearance tới ống thần kinh/đáy xoang của phần mềm (ghi biên bản sai số). Kiểm tra Form chất lượng xương F06 **không** hiện bất kỳ giá trị D1–D4 hay HU định lượng nào.
- [ ] **M8 — Lan truyền `superseded` khi sửa ngược bước trước (`ivn.review`):** Sau khi đã duyệt tới Bước 6 hoặc Bước 7, quay lại Bước 3 chỉnh nhẹ mask ống thần kinh/xoang rồi lưu phiên bản mới. Xác nhận Bước 4–9 lập tức chuyển cảnh báo **`[Lỗi thời — superseded]`**, nút `"Xuất báo cáo"` bị khóa cứng, và Chế độ Bệnh nhân không còn hiện kế hoạch cũ.
- [ ] **M9 — Cấm AI duyệt & Mô phỏng ghép xương / nâng xoang (F10, F11):** Xác nhận mọi bước chuyển `approved` đều yêu cầu thao tác bấm nút của người dùng có `clinician_id` hợp lệ. Ở Bước 7, thử ca không có chỉ định ghép (hệ thống không tự bật ghép); sau đó bật `"Mô phỏng ghép"`, vẽ vùng mục tiêu, kéo thanh trượt **Before/After** và kiểm tra nhãn *"Mô phỏng hình học dự kiến — không dự đoán lành thương"* luôn hiển thị.
- [ ] **M10 — Chế độ Bệnh nhân, Xuất báo cáo & Thu log sạch (F12–F14):** Hoàn tất duyệt Bước 8 (`I017`), chuyển sang **`Chế độ Tư vấn Bệnh nhân`** → xác nhận ẩn nút chỉnh sửa, chỉ hiện phương án đã duyệt và bảng giá đúng cấu phần (`ivn.cost`), văn bản giải thích không có số lạ ngoài `case.json` (`report_guard`). Bấm `"Xuất báo cáo"` ra `exports/` (PDF, JSON, PNG, STL nghiên cứu). Cuối cùng chạy `scripts/collect_logs.py` kiểm tra file zip gửi về Mac **không chứa bất kỳ file DICOM/mesh nào**.

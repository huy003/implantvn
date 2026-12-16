# DIBIX Studio (ImplantVN) · Bảng Parity Chính Thức Wave 10 (16/12/2026)

**35/35 tính năng đã nối vào pipeline (`L4+`), 33/35 có thao tác tương tác kiểm trong Slicer (`L5+`), 27/35 có kết quả định lượng trên cả hai mẫu ẩn danh BlueSky (`L6+`).** So với mốc `15/12 FINAL` (`f5d94ef`, `23/35 L6`), có **4 ID nâng bậc `L5 → L6`** (`BSP-M5-03`, `BSP-M5-04`, `BSP-M9-01`, `BSP-M9-03`), **31 ID giữ nguyên bậc** kèm chiều sâu hình học/an toàn mới từ Wave 4–10. **Mức `L7` tuyệt đối giữ `0/35 (0,0%)`** vì chưa chạy máy trạm Windows RTX, chưa kiểm trên dữ liệu bệnh nhân thật, chưa có catalog/kit hãng thật và chưa nghiệm thu lâm sàng. Đây là kiểm chứng kỹ thuật của nguyên mẫu nghiên cứu trên macOS — **không dùng để điều trị thật**.

[Ma trận Wave 10 CSV](IMPLANTVN_PARITY_MATRIX_2026-12-16_WAVE10.csv) · [15/12 FINAL](FEATURE_PARITY_UPDATE_2026-12-15_FINAL.md) · [14/12](FEATURE_PARITY_UPDATE_2026-12-14.md) · [12/12](FEATURE_PARITY_UPDATE_2026-12-12.md) · [Quy tắc chấm](../PARITY_BACKLOG.md)

> **Định hướng sản phẩm đã chốt:** Giai đoạn 1 tập trung **100% vào Implant (`DIBIX Implant`)** trên nền `DIBIX Studio (DITHABI)`; Giai đoạn 2 mở rộng thành hệ sinh thái nha khoa số toàn diện kiểu **BlueSkyPlan** (`DIBIX Studio`: Implant · Guide · Crown & Bridge · Model · Ortho/Aligners · Dentures). **Gỡ bỏ hoàn toàn tên `CephVN`** (khóa phân hệ mở rộng chỉnh nha chuyển sang `DIBIXOrtho`, chưa kích hoạt).

Mốc chấm chính thức là nhánh `main` tại `d123d19a0c038e9badf23abeccae2338039a9124` (cây Git `ae15826d4ee64b0f9e2f2d7a0b119edf3ae739d6`, sau 81 lượt merge trên nhánh chính Wave 1–10; gồm 39 lượt merge WP độc lập `V2-38..V2-78` từ sau `15/12 FINAL @ f5d94ef`). Các bản vá hậu mốc chấm của `V2-79` (`AUDIT-V278 P2-1/P3-1/P3-2` và gỡ `CephVN`) không làm thay đổi bậc L.

| Mức tích lũy | 12/12 · `8abe0af` | 14/12 · `031033d` | 15/12 · `33f47b3` | 15/12 FINAL · `f5d94ef` | Wave 10 · `d123d19` |
|---|---:|---:|---:|---:|---:|
| L0+ | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L1+ | 33/35 (94,3%) | 33/35 (94,3%) | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L2+ | 33/35 (94,3%) | 33/35 (94,3%) | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L3+ | 33/35 (94,3%) | 33/35 (94,3%) | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L4+ | 30/35 (85,7%) | 30/35 (85,7%) | 34/35 (97,1%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L5+ | 9/35 (25,7%) | 15/35 (42,9%) | 20/35 (57,1%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L6+ | 4/35 (11,4%) | 8/35 (22,9%) | 12/35 (34,3%) | 23/35 (65,7%) | **27/35 (77,1%)** |
| L7 | 0/35 (0,0%) | 0/35 (0,0%) | 0/35 (0,0%) | 0/35 (0,0%) | **0/35 (0,0%)** |

Phân bố chính xác từng mức `L0` đến `L7` tại `d123d19` là **`0, 0, 0, 0, 2, 6, 27, 0`**. Cột `tested_on_real_data` trong CSV có **27 “Có”** và **8 “Một phần”** (0 “Không”). Mọi cặp số liệu dưới đây theo thứ tự **`real_lower / real_upper`**; nhãn `ESTIMATED / RESEARCH ONLY` vẫn bắt buộc bác sĩ xác nhận.

## 1. Bốn tính năng nâng bậc `L5 → L6` từ `15/12 FINAL` đến Wave 10 (`23 → 27/35 L6`)

| ID | Mức | WP & commit (`main`) | Bằng chứng mã nguồn & số liệu `real_lower / real_upper` | Giới hạn trung thực (chưa L7) |
|---|---|---|---|---|
| **BSP-M5-03** | L5 → L6 | [V2-73](AUDIT_V273.md) `f82be1a` | `ivn/vns_refine.py:search_local_gap_seed` + `_gap_md_bounds_mm` (dò hạt giống cục bộ `3×3×2` tất định bất biến `SE(3)` trước 50 vòng VNS). `PythonSlicer 3.9.10` trên khe mất răng tự nhiên: `seed_off=(1.5, -2.0, -1.5)` / `(0.0, -2.0, -1.5)`, `67 / 67` lượt (`40,71 / 0,84 s`), `ESTIMATED`, `ReviewGraph` bất biến. | Chưa có mô hình CNN đặt implant hoặc chọn kích thước tự động theo hãng; chỉ gợi ý nháp `draft_ai`. |
| **BSP-M5-04** | L5 → L6 | [V2-47](AUDIT_V247.md) `74129d4`, [V2-50](AUDIT_V250R3.md) `d714fa6`, [V2-52](AUDIT_V252.md) `e47a0d7`, [V2-60](AUDIT_V260R.md) `cc41298`, [V2-61](AUDIT_V261.md) `e326840`, [V2-68](AUDIT_V268.md) `19698c8` | [slicer_v250_canal_consistency_check.py](../../scripts/slicer_v250_canal_consistency_check.py) trên `PythonSlicer` & `Slicer 5.8.1` đồng bộ Bước 7 = 8 = PDF (`real_lower`: ống AI `2,065 mm` PASS, ống sửa `+0,8 mm` FAIL, `-0,3 mm` va chạm FAIL, lỗi UNKNOWN; `real_upper`: `34,833 mm` UNKNOWN). Nối sống ống Bước 3 vào đa trụ & cầu WaxUp (`-3,200 mm` blocked / `canal=None`), khóa `EditPose.same_as` theo `graft_type` & `implant_kind`. | Hàm trên thiếu mask xoang xác nhận (`sinus_unknown`); chưa đối chứng clearance trên ca bệnh nhân thật. |
| **BSP-M9-01** | L5 → L6 | [V2-41](AUDIT_V241R5.md) `9b9f44b`, [V2-64](AUDIT_V264R.md) `b6b13ce`, [V2-65](AUDIT_V265.md) `0e01687`, [V2-69](AUDIT_V269.md) `f91d797`, [V2-74](AUDIT_V274R.md) `669049d`, [V2-78](AUDIT_V278.md) `d123d19` | [slicer_report_drill_pdf_check.py](../../scripts/slicer_report_drill_pdf_check.py) (`PythonSlicer` & `Slicer 5.8.1`) xuất PDF bảng khoan 8 cột BSR + chuỗi băm `EKB` SHA-256 (`11.694 / 11.510 B`, 3 bước, `17,0/17,5 mm`). `V2-74` bổ sung biểu đồ tiếng Việt K10 & GV chưa hiệu chuẩn (`10.572 / 10.549 B`, 3 biểu đồ, `F06=0`), thương hiệu `DIBIX Studio (DITHABI)`, TopBar 1-Click dưới cổng `CS-2`, quét PHI `0/60k` FP, chặn bool NumPy 2.x & nhãn `nan/inf/bool`. | Chưa phát hành PDF lâm sàng có đủ hồ sơ duyệt, bảng giá và kit hãng thật. `AUDIT-V278 P3-1` đóng ở `V2-79`. |
| **BSP-M9-03** | L5 → L6 | [V2-48](AUDIT_V248.md) `2c8a3a4`, [V2-66](AUDIT_V266.md) `242c45a` | [slicer_nav_export_check.py](../../scripts/slicer_nav_export_check.py) (`PythonSlicer 3.9.10` & `Slicer 5.8.1` headless, 5 gói/ca): XNav `C=M·B` (`platform ≤ 2,93×10⁻¹⁴ mm`, `apex ≤ 2,94×10⁻¹⁴ mm`, `trục ≤ 1,64×10⁻¹⁵°`), Navident `R=A·M` (`apex ≤ 4,77×10⁻¹⁴ mm`), GPI `≤ 4,97×10⁻¹⁴ mm`, 70 trường descriptor, MRML `IJK→RAS→LPS` lệch `0,00 mm`. `V2-66` đóng sạch 5 P2 `AUDIT-V248`. | Pose là tổng hợp trong FOV mẫu; `image_position` preset `(0,0,0)`; chưa nạp thử lên thiết bị XNav/Navident. |

## 2. Chiều sâu kỹ thuật mới ở nhóm giữ vững `L6` (Wave 4–10, không tăng bậc ảo)

- **`BSP-M1-01` & `BSP-M1-02` (`L6`):** `V2-55/63/65/75` hoàn thiện giao diện thương mại `DIBIX Studio (DITHABI)` (`branding.py`, `studio_chrome.py`), launcher Windows CRLF whitelist không dùng `%*` trần (`Launch_DIBIX_Studio.bat`, `.gitattributes`), `windows_smoke_bundle.py` và `run_release_gate.py`. `V2-78` bảo toàn `implant_kind` qua `.ivnsess.json` và `CADCommandStack` (`AUDIT-V278 P2-1/P3-2` đóng ở `V2-79`).
- **`BSP-M2-03` & `BSP-M2-04` (`L6`):** `V2-56/66/67/75` đóng toàn bộ lỗi hình học Pano (`PN-1..PN-6`, bất biến dịch Z, chặn `k<3`/zig-zag và cung cong tự cắt 2D bằng `orient2d` hữu tỷ). `V2-73` bổ sung `implant_concentric_gv_profile` 11 độ sâu × 3 lớp đồng tâm (`r=0, 0,6R, 1,0R`, trilinear float64: `[789,2..2161,1]` / `[229,0..1167,7]`, tuân tuyệt đối F06).
- **`BSP-M4-01` & `BSP-M4-03` (`L6`):** `V2-57/62/77` khôi phục ghép tự động 1-Click trên dải thân răng bất biến `SE(3)` (`RMS 0,3547 / 0,3633 mm`, `cov 0,710 / 0,749`) kèm 7 cổng Cholesky chặn mảnh `4/14..6/14` và mask xương ~20%. `V2-66/70/77` thêm `check_observability` chặn `79/79` mặt suy biến, lọc đẳng hướng `sigma_vox_min=2,3` (`obs_ratio 0,4822 / 0,4864`) và xuất `p2v_diagnostics` phi-PHI.
- **`BSP-M6-01..05` (`L6`):** `V2-42/58/60/61/65/69/71` đóng sạch `G-1..G-7`, mở hướng lắp thủ công & hốc `drill_stop` ở nhánh cửa sổ, bịt lỗ hổng `P0-1` cổng `CS-2` ở `GuideWindowPanel` + `dispose()` đa luồng, thêm đường viền đóng `Catmull-Rom` bám IOS, bản đồ nhiệt lẹm VTK bất biến `SE(3)`, và phủ quyết tia `-axis` / `UNKNOWN` cho sleeve trên lưới IOS hở.
- **`BSP-M7-01/04/05` & `BSP-M8-01/02` (`L6`):** `V2-46` thêm `MeshIOStep`/`MeshIOPanel` nhập xuất & QC đủ 3 định dạng STL/PLY/OBJ; `V2-53` bất biến `SE(3)` cho `tooth_isolate` & `print_model`; `V2-67` đóng 27 hồi quy chéo và `AUDIT-V267 P0-1` tiếp xúc góc lõm; `V2-72` thêm biên dạng thoát Ti-base vát 45° chuẩn BSR (`Euler=2, SI=0`).

## 3. Tám tính năng giữ nguyên dưới `L6` (`2 L4 + 6 L5`) — phần còn thiếu

| ID | Mức | Tiến độ Wave 4–10 đã hoàn thành | Phần còn thiếu để lên `L6` |
|---|---|---|---|
| **BSP-M3-01** | L4 | Giữ cổng đánh số FDI fail-closed khi mơ hồ (`not_computable`). | Cần chạy lượt suy luận GPU `Dataset112` mới trên Windows RTX và đối chiếu đủ 32 vị trí FDI trong Slicer. |
| **BSP-M3-03** | L4 | `V2-45/51/59/63/75` khóa `model_version` cache, tìm `nnUNetv2_predict.exe`, bootstrap CUDA RTX (`setup_windows_nnunet_gpu.ps1`) và giữ mã lỗi OOM phi-PHI. | Trên macOS vẫn dùng mask lưu cache; cần chạy lượt suy luận GPU `Dataset112` mới cho 5 nhãn trên máy trạm Windows RTX. |
| **BSP-M3-05** | L5 | `V2-56` (`AUDIT-V256R3` PASS) đóng sạch `S-1..S-5` ở `ivn/sinus.py`. | Cả hai mẫu BlueSky giữ `RBH = UNKNOWN` theo `K11h`, chặn nâng xoang; chưa kiểm phồng mô nướu. |
| **BSP-M4-05** | L5 | `V2-70` (`AUDIT-V270R` PASS) cài `compute_shot352` bất biến `SE(3)` (`err ≤ 5,33×10⁻¹⁴` trên hai mẫu), `bite_bsr_observed.json` & chọn lưới MRML ngoài bundle. | Hai mẫu BlueSky gốc không có lưới khớp cắn má riêng hoặc lưới scanbody thật để đo TRE/RMS ghép thật. |
| **BSP-M5-01** | L5 | `V2-41/74/77/78` siết đối chiếu catalog theo `(component, ref)`, `implant_kind` và khóa sớm PDF TopBar khi thiếu kit. | Chưa có bộ catalog/kit hãng thật có bản quyền sử dụng hợp lệ. |
| **BSP-M5-05** | L5 | `V2-45/56` gia cố hình học xoang và panel Bước 3; ghép sống hàm tách biệt đã kiểm ở `V2-34`. | Hàm trên `RBH = UNKNOWN`, nâng xoang `BLOCKED`; hai vòm chỉ thử với cận giả lập. |
| **BSP-M7-02** | L5 | `V2-49` trắc địa nội tại K21 bất biến `SE(3)`; `V2-72` vòng `vtkMRMLMarkupsClosedCurveNode` bám IOS; `V2-77` gom sự kiện kéo `120 ms` (`50 → ≤ 1` lần tính). | Hai mẫu IOS không có cùi mài thật có bờ hoàn tất lâm sàng; kiểm tự cắt vòng nháp (`AUDIT-V272 P2-1`) xử lý song song ở `V2-76`. |
| **BSP-M7-03** | L5 | `V2-49` bất biến `SE(3)`; `V2-72` thêm cảnh báo bề mặt gấp gắt `assess_steep_surface` (`AUDIT-V207R`). | Thiếu cùi mài thật có đường hoàn tất và trục chuẩn để đo khe xi măng thực tế. |

## 4. Kiểm chứng cơ học trên cây Git `d123d19` & hậu mốc chấm

Bộ kiểm thử [test_v2_79_session_legacy_clinic_and_str_subclass.py](../../tests/test_v2_79_session_legacy_clinic_and_str_subclass.py) đối chiếu trực tiếp toàn bộ ma trận `IMPLANTVN_PARITY_MATRIX_2026-12-16_WAVE10.csv` và tài liệu này với cây Git `main @ d123d19`:
- **35/35 ID** đầy đủ, giữ nguyên lịch sử từ 10/12 đến `15/12 FINAL`, `L7 == 0/35`.
- **474 đường dẫn tệp nội bộ** đều tồn tại thật trên đĩa và trong cây Git `d123d19`.
- **145 cặp `tệp:ký hiệu`** đều được xác nhận tồn tại qua AST Python.
- **134 commit SHA** đều trỏ duy nhất tới một commit trong lịch sử `main @ d123d19`.
- Sau mốc `d123d19`, WP `V2-79` đóng dứt điểm 3 ghi chú cuối của [AUDIT-V278](AUDIT_V278.md) (`P2-1` khôi phục `implant_kind` từ catalog cho phiên phòng khám 6 trường cũ, `P3-2` siết `catalog_ref=None → custom` ở chế độ phòng khám, `P3-1` chuẩn hóa lớp con `str` về `str` thuần trong `ivn/report_pdf.py`) và gỡ sạch `CephVN` khỏi `branding.py`/`studio_chrome.py`.

---

## 5. Checklist 8 bước thực chiến 1 ngày trên máy trạm Windows RTX 3060 / 4070 (4–6 giờ, sau thi 18/12)

1. **`[00:00–00:30]` Kiểm tra phần cứng & Chép gói Offline (0 Internet phòng khám / 0 PHI):**
   - Xác nhận Windows 10/11 x64, `3D Slicer 5.8.1+`, `Python 3.11 x64`, `nvidia-smi` thấy RTX 3060 (`sm_86`) hoặc RTX 4070 (`sm_89`, VRAM ≥ 8–12 GB). Đặt repo và `%USERPROFILE%\ImplantVN_seg` trên ổ NTFS thường (**không** đặt trong OneDrive/Junction/Symlink vì `_has_symlink_in_chain` sẽ chặn fail-closed).
   - Đặt `$env:IMPLANTVN_DEMO_BUNDLE_DIR = "<repo>\outputs\demo_bundles"` (`real_lower`, `real_upper`); chép offline trọng số `Dataset112` (Zenodo `10829675`, CC BY 4.0) vào `%USERPROFILE%\ImplantVN_seg\nnUNet_results\Dataset112_DentalSegmentator_v100\nnUNetTrainer__nnUNetPlans__3d_fullres\fold_0\checkpoint_final.pth`.
2. **`[00:30–01:00]` Khởi tạo `.venv` & Kiểm cổng tĩnh Windows (`setup_windows.ps1`):**
   - Chạy: `powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1`
   - Đạt khi: tạo `.venv`, bật `PYTHONUTF8=1` + khóa 1 luồng BLAS/OMP/VTK/ITK, pass 5 bộ smoke pytest Windows + `check_portability.py` + `check_windows_readiness.py` (`exit 0`).
3. **`[01:00–01:40]` Bootstrap & Xác thực GPU `nnU-Net` CUDA (`setup_windows_nnunet_gpu.ps1`):**
   - Chạy: `powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CudaTag cu124` (hoặc `-CudaTag cu121` nếu driver cũ hơn), rồi chạy chỉ-đọc `... -CheckOnly`.
   - Đạt khi: `7/7 [PASS]` (`cuda_available=True`, hỗ trợ `sm_86`/`sm_89`, có native `venv\Scripts\nnUNetv2_predict.exe`, thấy `checkpoint_final.pth`) → `OVERALL: PASS`.
4. **`[01:40–02:05]` Chạy `clinic_preflight.py` & `windows_smoke_bundle.py`:**
   - Chạy: `.venv\Scripts\python.exe scripts\clinic_preflight.py --json > preflight_win.json` và `.venv\Scripts\python.exe scripts\windows_smoke_bundle.py --json > smoke_win.json` (thử luôn từ `cmd.exe` trần không đặt `PYTHONUTF8` để xác nhận `_ensure_utf8_mode()`).
   - Đạt khi: `ok=true, runtime_ok=true, utf8_ok=true, local_predictor=true, seg_device="cuda"`, hai bundle `ready`, `overall_ok=true`.
5. **`[02:05–02:50]` Thực nghiệm GUI Thương mại qua `Launch_DIBIX_Studio.bat` (`cmd.exe` thật):**
   - Chạy `scripts\Launch_DIBIX_Studio.bat --check` (`exit 0`), sau đó bấm đúp `scripts\Launch_DIBIX_Studio.bat` mở giao diện `DIBIX Studio (DITHABI)`.
   - Click-through `real_lower` & `real_upper`: đổi 3 bố cục (`FourUp`/`OneUp3D`/`Conventional`), đi hết 4 trang Chairside (`6` lần bấm), kéo gizmo 3D/MPR, thử nút TopBar 1-Click `Bảng khoan` & `Xuất PDF` nháp, và xác nhận chế độ `audit` khóa cứng `CS-2` (`0` STL/PDF khi chưa duyệt).
6. **`[02:50–04:05]` Suy luận GPU `Dataset112` mới trên `real_lower`/`real_upper` (Mục tiêu nâng `BSP-M3-01` & `BSP-M3-03` `L4 → L6`):**
   - Tách tạm `seg_cache` trên bản sao bundle kiểm thử để ép chạy `nnUNetv2_predict.exe` trên CUDA:
     - `.venv\Scripts\python.exe scripts\run_real_segmentation.py --case real_lower --device cuda`
     - `.venv\Scripts\python.exe scripts\run_real_segmentation.py --case real_upper --device cuda`
   - Ghi nhận thời gian suy luận, VRAM đỉnh (`nvidia-smi`), xác nhận đủ 5 nhãn `draft_ai` khớp kích thước gốc `(450,550,550)` / `(262,394,394)`. Mở lại trong Slicer (`slicer_real_sample_check.py`, `slicer_pano_cpr_check.py`, `slicer_tooth_seg_check.py`) để kiểm gán/xác nhận 32 vị trí FDI và QC mask xương hàm → thu đủ biên bản nâng **`BSP-M3-01` & `BSP-M3-03` lên `L6` (`29/35 L6 = 82,9%`, xóa sạch `L4`)**.
7. **`[04:05–05:25]` Chạy trọn bộ Cổng Phát hành Slicer (`run_release_gate.py --quick --slicer`):**
   - Chạy: `.venv\Scripts\python.exe scripts\run_release_gate.py --quick --slicer --json > release_gate_win.json`
   - Đạt khi: `"ok": true`, toàn bộ cổng tĩnh và kịch bản Slicer 5.8.1 headless đều `"status": "passed"` trên cả `real_lower` & `real_upper`.
8. **`[05:25–05:50]` Thu biên bản Phi-PHI & Dọn sạch triệt để trước khi trả máy:**
   - Chỉ mang về 3 tệp JSON tổng hợp đã lọc đường dẫn (`preflight_win.json`, `smoke_win.json`, `release_gate_win.json`) cùng số đo tổng hợp (thời gian CUDA, voxel, FDI, RMS); **tuyệt đối không** sao chép bất kỳ DICOM/STL/ảnh chụp ca phòng khám nào ra ngoài.
   - Đóng Slicer, kiểm `tasklist | findstr /I "Slicer python nnUNet"` = `0` tiến trình sót; xóa sạch `%USERPROFILE%\ImplantVN_demo_reports`, `%TEMP%\ivn_*`, `%TEMP%\guide-preview-draft-*`, `%USERPROFILE%\ImplantVN_seg`, `%APPDATA%\NA-MIC`, thư mục repo + `outputs\demo_bundles`, lịch sử PowerShell (`Remove-Item (Get-PSReadLineOption).HistorySavePath -Force`), và làm rỗng thùng rác (`Clear-RecycleBin -Force`).

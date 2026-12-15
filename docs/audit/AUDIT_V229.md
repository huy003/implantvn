VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V229: kiểm chéo độc lập `team/V2-29` (`3da2939`, nền `main` `e1d5ba7`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V229` (nhánh `team/AUDIT-V229` từ `team/V2-29` `3da2939fcd3faaea48f80b9d5dabc48054918b51`, nền `main` `e1d5ba732a5b1f5015689802c786ea5320393930`). Không chỉnh sửa mã sản phẩm; chỉ kiểm tra diff/mã nguồn, chạy bộ test mục tiêu, chạy benchmark `PythonSlicer` & `Slicer 5.8.1` trên `real_lower`/`real_upper`, và thực hiện probe giải tích/CAD/ULP/schema/Qt-MRML độc lập.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv`, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless trên `real_lower` và `real_upper`); chưa chạy trên máy trạm Windows thật và chưa có dữ liệu kit lâm sàng hãng xác nhận cho hai ca mẫu.

## 1. Phạm vi diff và tính toàn vẹn module bảo vệ

- **Đường dẫn nạp `ivn`:** `PythonSlicer` nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V229/ivn/__init__.py`; kiểm tra cú pháp AST Python 3.9.10 qua cả 5 tệp Python sửa/thêm đều đạt (`AST_39_OK`).
- **Phạm vi `git diff main...HEAD` (6 tệp, `+841 / -4` dòng):**
  - [drill_protocol.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V229/ivn/drill_protocol.py) (`+258`)
  - [report_data.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V229/ivn/report_data.py) (`+61 / -4`)
  - [drill_protocol_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V229/slicer/ImplantVN/ImplantVNLib/ui/drill_protocol_panel.py) (`+92`)
  - [bench_v2_29_drill_protocol.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V229/scripts/bench_v2_29_drill_protocol.py) (`+185`)
  - [test_v2_29_drill_protocol.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V229/tests/test_v2_29_drill_protocol.py) (`+223`)
  - [V2-29_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V229/outputs/agent_mailbox/to_claude/V2-29_DONE.md) (`+22`)
- **Không làm yếu module lõi:** `ivn/guide.py` (`drill_depth_mm`, `check_catalog_drill`, `place_sleeve`) và `ivn/guide_window.py` (chặn fail-closed khi truyền `drill_stop` vào `build_guide_with_windows`) không bị sửa trong diff. Trong `ivn/drill_protocol.py`, không có giá trị mặc định tự chế cho chiều dài, đường kính hay vai trò mũi khoan khi thiếu dữ liệu kit; mọi kết quả (`DrillingSequence`, `DrillingStep`, `DrillStopMesh`, `build_drill_protocol_table`) đều mang `status="ESTIMATED"` và `requires_doctor_confirmation=True` và được kiểm lại qua `DrillingSequence.validate()`.

## 2. Xác minh checklist & probe độc lập

1. **Oracle giải tích & hình học (ngoài repo, `.venv`):**
   - **Độ sâu dừng danh định & chiều cao cữ:** kiểm tra khớp giải tích `sleeve.offset_mm + sleeve.height_mm + lip_height + implant_length` (`18.5 mm` khi có lip `1.5 mm`, `17.0 mm` khi không có lip), `tip_depth_mm = 19.0 / 17.5 mm`, `collar_height_mm = working_length_mm - tip_depth_mm`, và từ chối fail-closed khi `working_length_mm <= tip_depth_mm` (`19.0` và `nextafter(19.0, -inf)`).
   - **Thể tích đa giác giải tích (`segments=64`, không lip):** lý thuyết `64 * 0.5 * (4.725^2 - 2.475^2) * sin(radians(210)/64) * 0.5 = 14.835912640937785 mm³`, đo từ mesh `14.835912640937783 mm³` (sai lệch `< 1e-11 mm³`), `260` đỉnh, `516` mặt.
   - **Tô-pô & đối chiếu vòng kín 360°:** cữ chữ `C` đạt `is_closed_manifold=True`, `n_components=1`, `euler_characteristic=2`, `self_intersections(..., check_patch=True) == 0`; đối chiếu với ống trụ kín `sleeve_mesh` (360°) cho `euler_characteristic=0`.
   - **Đẳng biến `SO(3)` + tịnh tiến (10 phép biến đổi cứng ngẫu nhiên):** sai lệch tọa độ đỉnh tối đa `4.263e-14 mm <= 1e-10 mm`, giữ nguyên cấu trúc mặt và tính chất manifold.
2. **Shaping/final, biên ±1 ULP & fail-closed:**
   - Hỗ trợ `["pilot", "twist", "shaping", "final"]` với đường kính tăng nghiêm ngặt; từ chối sai thứ tự (`final` trước `shaping`), thiếu `twist`, hoặc không tăng nghiêm ngặt.
   - Biên `±1 ULP` cho điều kiện thành tối thiểu `D >= A + 2m` (`9.0` và `nextafter(9.0, +inf)` đạt; `nextafter(9.0, -inf)` raise `GuideError`).
   - Từ chối (`GuideError` / `CatalogError`) khi catalog chưa đối chiếu/lệch phiên bản, sai `implant_ref`/`sleeve_ref`/`catalog_version`, hoặc giả mạo `status="APPROVED"` / `requires_doctor_confirmation=False` / `1` ở bất kỳ cấp nào.
   - `build_guide_with_windows(..., drill_stop=...)` vẫn raise `GuideWindowError`.
3. **K14 read-only & vòng đời Qt/MRML `DrillProtocolPanel`:**
   - `build_k14_sections(case, drilling_sequence=seq)` trên hồ sơ đã qua `validate_case(case)`: `case` giữ nguyên tuyệt đối (bất biến trước/sau `validate_case`), chỉ nối thêm 1 bảng đọc `ESTIMATED` + `requires_doctor_confirmation=True`, và từ chối hồ sơ lệch `platform_lps` hoặc hệ tọa độ không phải `CBCT_LPS`.
   - Probe Qt/MRML độc lập trong `Slicer 5.8.1`: `refresh()` điền đủ 3 hàng và tạo node MRML tạm (`SaveWithScene=False`, gắn nhãn `ESTIMATED` & `RESEARCH ONLY`); chuyển bước `0 -> 1 -> 2 -> 0` hoán đổi node sạch không để lại node mồ côi; `clear()` (khi đổi pose) và `refresh()` với `opening_direction_lps` song song trục implant hoặc kit lỗi xóa sạch bảng/node và hiện `BLOCKED`; `dispose()` (kể cả gọi lặp 2 lần) gỡ callback/node sạch và thoát mã `0`, không gặp lỗi crash `139`.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (ghi chú nhỏ, không chặn merge)**
  1. **P2-1 ([drill_protocol_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V229/slicer/ImplantVN/ImplantVNLib/ui/drill_protocol_panel.py#L34-L55)):** `DrillProtocolPanel` là widget độc lập chưa gắn vào `ImplantVN` shell; bên gọi tương lai phải gọi `clear()` khi đổi pose/ca và `dispose()` trước khi hủy widget cha (đúng theo docstring module).
  2. **P2-2 (phạm vi kiểm chứng):** Mọi phép thử ca thật `real_lower`/`real_upper` dùng bộ thông số kit mô phỏng V2-03 (`_simulation` trong `bench_v2_29_drill_protocol.py`), và chưa kiểm nghiệm trên phần cứng Windows thật.

## 4. Kết quả chạy kiểm thử & cổng kiểm định

- **Pytest targeted (`-n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`):**
  `tests/test_v2_29_drill_protocol.py tests/test_guide.py tests/test_report_k14.py tests/test_v2_03_catalog_sleeve_kit.py tests/test_safety_link.py`
  → **143 passed in 5.10s** (exit `0`).
- **`PythonSlicer` 3.9.10 (`scripts/bench_v2_29_drill_protocol.py --real`):** exit `0` (`real_lower` & `real_upper` PASS: `ESTIMATED steps=3 stop=17 tip=17.5 components=1 Euler=2 intersections=0 SO(3) invalid=BLOCKED Qt/MRML=False`).
- **`Slicer 5.8.1` (`--no-main-window --no-splash --additional-module-paths slicer/ImplantVN --python-script scripts/bench_v2_29_drill_protocol.py`):** exit `0` (`real_lower` & `real_upper` PASS với `Qt/MRML=True`).
- **Probe giải tích/CAD/ULP/K14 độc lập (`.venv`) & probe Qt/MRML độc lập (`Slicer 5.8.1`):** cả hai exit `0` (`ALL AUDIT PROBES PASSED`, `QT_MRML_LIFECYCLE_PROBE PASS`).
- **`scripts/check_portability.py` (toàn repo & scoped 5 tệp Python):** `OK: 0 portability violations found.` (exit `0`).
- **`scripts/check_windows_readiness.py`:** `Windows readiness: 234 files, 0 findings (advisory)` (exit `0`).
- **`scripts/check_wp_gate.py --wp V2-29 --base main`:** `OK: WP V2-29 passed anti-shortcut & anti-overfit gate.` (exit `0`).

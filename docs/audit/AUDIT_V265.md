VERDICT: PASS

# AUDIT-V265 · Kiểm toán đối kháng độc lập khác model cho V2-65 (e326840..95d0d4b)

Ngày 16/12/2026 · Nhánh `team/AUDIT-V265` (từ `95d0d4b`) · Kiểm toán viên: **Gemini 4 Carbon (High)** (độc lập với Neon Extra).
Phạm vi diff `e326840..95d0d4b`: **8 tệp** (+1912/−14 dòng), **0 tệp** trong `tests/contracts/`, `git merge-tree --write-tree main HEAD` sạch (`f14f5dc699cb8c707a38a340fd5a272c43b47928`).
Phán quyết: **ĐỦ ĐIỀU KIỆN GHÉP (`0 P0 · 0 P1 · 0 P2 · 2 P3`)**. Không sửa mã sản phẩm, không merge, không push.

## 1. Tấn công đối kháng CS-2, TOCTOU & Bảng khoan / Xuất PDF 1-Click

- **Cổng 1-Click `Xuất PDF` & `MainShell._on_export_pdf` (`ui/studio_chrome.py:188–339, 1223–1244`, `ui/main_shell.py:1004–1030, 1380–1385`):** Tự viết và chạy **66 kịch bản tấn công CS-2** qua `resource_guard.py`:
  - Chưa mở ca; `LOCAL_CLINIC_CBCT × (demo, audit)` trên cả hai hàm (`0` duyệt, duyệt Bước 1–8, hoặc đủ Bước 1–9 nhưng thiếu `real_decision_pose`); `REAL_ANONYMIZED_CBCT × audit` thiếu từng Bước 1..9 hoặc bị `superseded` sau chỉnh sửa Bước 3 → **100% khóa nút & chặn fail-closed (`0` tệp PDF, `0` tệp tạm)**; đồng thời sửa đúng nhãn `MainShell.pdf_export_button` không còn hiện "PDF Nháp" trên `LOCAL_CLINIC_CBCT × demo`.
  - **20 mẫu actor rỗng/AI** (`""`, `"   "`, `"claude"`, `"gemini-4"`, `"gpt-6.3"`, `"auto_agent"`, `"gpt-4o"`, `"neon"`, `"carbon"`, `"codex"`, `"sonnet"`, `"opus"`, `"none"`, `"null"`, `"BS.Claude"`, `"deskCodex6"`...) trên ca clinic đã duyệt đủ Bước 1–9 + vendor kit hợp lệ → **20/20 bị chặn (`0` PDF)**.
  - **Ma trận lệch pose TOCTOU (8 kịch bản)** sau khi duyệt Bước 8/9 (dịch `2 µm > 1e-6 mm`, nghiêng `1e-5 rad`, đổi `diameter`/`length`/`catalog_ref`/`graft_type`, và `PlacementEditor` đang kéo dở `pending=True` chưa flush debounce), cùng khóa QC `is_intake_blocked=True` và `patient_consultation` → **100% bị chặn (`0` PDF)**.
  - **Nhánh `drilling_sequence_provider`:** Mọi nhánh trên ca thật cần duyệt đều đi qua `real_plan.export_real_report` → `_require_export` + `_validate_sequence_for_pose` + `_verify_real_catalog_match` + quét PHI `render_sections_pdf`. Thử `None`, trả `None`, kit mô phỏng `V2-03`/`V2-42`, giả mạo `source` simulated/unverified, lệch pose, xóa catalog trên đĩa, provider ném lỗi, và tiêm SĐT PHI vào `real_fdi_confirmed_by` → **100% chặn fail-closed (`0` PDF, `0` `.ivn_pdf_*.tmp.pdf`, `0` echo PHI)**. Đối chứng dương với bác sĩ thật + vendor kit khớp catalog sinh đúng 1 PDF chứa `DIBIX Studio`, `sha256[:16]` và mã mũi khoan.
- **Nút 1-Click `Bảng khoan` (`ui/chairside_panel.py:328–397`, `ui/main_shell.py:972–1002`):** Kiểm đủ chưa mở ca, `_loading`/`_closing`, `patient_consultation`, khóa QC, cả **4 trang cơ bản (1..4)** (giữ nguyên trang gốc khi bấm `Trở về`) và chế độ **9 bước**: không crash, `ReviewGraph` bất biến 100%, và trên ca `clinic`/`audit` tuyệt đối **không** tự mở hoặc kích hoạt kit mô phỏng `V2-03`.

## 2. Bộ chuyển `DIBIX Implant | DIBIX Ortho` (`CephVN`) & Vòng đời `GuideWindowPanel`

- **Chuyển đổi hệ sinh thái (`branding.py:15–112`, `ui/studio_chrome.py:130–186, 891–948, 1176–1199`):** Kiểm cả nhánh có `CephVN` (`selectModule("CephVN")` ↔ `selectModule("ImplantVN")`) và nhánh thiếu `CephVN` / `selectModule` lỗi `--no-main-window` (`StudioOrthoCard`): không rò PHI khi `case_id` mang tên/SĐT/email giả định, không đóng phiên Implant, snapshot `ReviewGraph` trước == trong == sau. QSS dark-slate `0` `!important`, bảo toàn toàn bộ test `V2-55`.
- **Vòng đời `GuideWindowPanel.dispose()` & đồng bộ `refresh()` (`ui/guide_window_panel.py:173, 495–570`, `ui/main_shell.py:630, 1216, 1246, 1376`):** Kiểm gọi lặp 3 lần (idempotent) khi idle, khi widget/VTK C++ đã hủy ném `RuntimeError`, và **đua đa luồng thật (`ThreadPoolExecutor`)** khi worker đang ghi vào `.ivn-windows-*/inspection` lúc gọi `dispose()` → `_timer` dừng hẳn, gỡ `100%` observer/signal, `add_done_callback` xóa sạch `.ivn-windows-*` ngay khi worker kết thúc (`0` tệp rò rỉ). `MainShell._refresh_impl` & `_on_pose_change` gọi ngay `guide_window_panel.refresh()` (đóng `AUDIT-V261 P3`); `scene_closing` & `dispose_panels` đều gọi `dispose()`. Chạy lại `M58_probe_window.py` gắn trực tiếp `AUDIT-V265` (gồm biến thể có actor bác sĩ + giả mạo `can_export_report=True`) → **0 STL**.

## 3. Ghi chú P3 (không ảnh hưởng an toàn lâm sàng, không chặn ghép)

1. **[P3-1]** `compute_pdf_action_state` (`ui/studio_chrome.py:188–339`) chỉ đánh giá `session` (không gọi `drilling_sequence_provider` mỗi nhịp refresh và mặc định `getattr(gate, "is_intake_blocked", False)` cho stub thiếu `gate`), nên ca `clinic`/`audit` đã duyệt đủ Bước 1–9 nhưng chưa gắn kit hãng vẫn bật nút `Xuất PDF` rồi chặn fail-closed (`MISSING_KIT`, `0` tệp) khi bấm.
2. **[P3-2]** `tests/test_v2_65_topbar_drill_pdf_and_ortho_hook.py:1109` dư 1 dòng trống cuối tệp khi chạy `git diff --check`.

## 4. Bằng chứng thực thi, Cổng tĩnh & Mức kiểm chứng

- **Import worktree:** Cả `.venv` (3.14.6) và `PythonSlicer` (3.9.10) đều xác nhận `ivn.__file__` và `ImplantVNLib.__file__` trỏ đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V265`.
- **Probe `PythonSlicer` 3.9.10 headless trên 2 ca mẫu thật (`resource_guard.py`, không mở Slicer GUI):** PASS trên **`real_lower` (`450×550×550`, PDF nháp `11,717 B`)** và **`real_upper` (`262×394×394`, PDF nháp `11,540 B`)**: `Implant <-> Ortho` bất biến `ReviewGraph`, `REAL_ANONYMIZED_CBCT × audit` và bản gắn nhãn `LOCAL_CLINIC_CBCT × (demo, audit)` đều khóa cửa sổ máng & chặn `0` PDF / `0` STL, `dispose()` sạch.
- **Pytest đích (`-q -n 1` qua `resource_guard.py`, 8 tệp yêu cầu):** **`534 passed, 0 failed in 81.47s`** (`test_v2_65`, `test_v2_55`, `test_v2_43`, `test_v2_61`, `test_v2_64`, `test_v2_41`, `test_v2_50`, `test_guide_window_step.py`).
- **Cổng tĩnh & BSR/OSS:** `AST_39_OK (7 files)`; `check_portability.py` → `0 violations`; `check_windows_readiness.py ivn slicer scripts` → `266 files, 0 findings`; `check_wp_gate.py --repo "$PWD" --wp V2-65 --base main` → `OK`; đã xác minh tồn tại đủ các tệp BSR (`BlueSkyPlan4_wizard.xml`, `R-02_R-03_bsr_dossier.md`) & OSS (`Slicer-FSP`, `ADT`, `Dental-CBCT-Viewer`).
- **Mức kiểm chứng:** **Synthetic** (534 pytest + 85 probe đối kháng CS-2/TOCTOU/đa luồng) + **headless `PythonSlicer` 3.9.10 trên 2 bundle ca mẫu `real_lower` và `real_upper`** (macOS ARM64, không mở Slicer GUI); **chưa kiểm live Slicer GUI / máy trạm Windows phòng khám và chưa nghiệm thu lâm sàng**.

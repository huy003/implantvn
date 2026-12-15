VERDICT: PASS — P0: 0 · P1: 0 · P2: 1 (không chặn merge)

# AUDIT-V243: kiểm chéo độc lập `team/V2-43` (`9c41caa`, nền `112f7aa`)

Ngày 15/12/2026. Thanh tra viên độc lập (Antigravity / Gemini — khác hãng với tác giả OpenAI `codex8` của `V2-43`) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243` (nhánh `team/AUDIT-V243`, HEAD `9c41caa` trước commit báo cáo này). Không sửa mã sản phẩm (`ivn/`, `slicer/`, `scripts/`, `config/`, `tests/`), không đụng `main`, không merge hay push.

## 1. Phạm vi diff, xung đột `main` & đường dẫn nạp mô-đun

- **Đường dẫn nạp `ivn`:** cả `.venv` (`PYTHONPATH="$PWD"`), `PythonSlicer 3.9.10` và `Slicer 5.8.1` đều nạp đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/ivn/__init__.py`.
- **`git diff --stat 112f7aa..HEAD` (5 tệp, `+360 / -14` dòng):**
  - `A` [V2-43_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/outputs/agent_mailbox/to_claude/V2-43_DONE.md) (`+20`)
  - `M` [chairside_flow.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/slicer/ImplantVN/ImplantVNLib/logic/chairside_flow.py) (`+34`)
  - `M` [chairside_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py) (`+110 / -6`)
  - `M` [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py) (`+20 / -8`)
  - `A` [test_v2_43_chairside_streamline.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/tests/test_v2_43_chairside_streamline.py) (`+190`)
- **Kiểm tra vùng cấm:** `git diff --stat 112f7aa..HEAD -- ivn/ config/ tests/contracts/` rỗng hoàn toàn — không chạm G1–G3, `ivn/`, `config/`, `tests/contracts/`.
- **Kiểm xung đột với `main` (`74129d4`):** `git merge-tree --write-tree main HEAD` trả về tree `123255c96b22eb918bd3c18a4ea2a45f067685e5` (exit `0`, không xung đột); `git diff --name-only main..123255c96b22eb918bd3c18a4ea2a45f067685e5` chỉ liệt kê đúng 5 tệp trên.
- **Tương thích cú pháp Python 3.9:** `ast.parse(..., feature_version=(3, 9))` đạt trên cả 4 tệp `.py` thay đổi (`AST_PY39_OK`).

## 2. Kiểm chứng phản ví dụ độc lập

### 2.1. Luồng rút gọn chairside 4 bước (`chairside_flow.py`, `chairside_panel.py`)

1. **Số lượt bấm và bố cục gọn mặc định:**
   - Trong `Slicer 5.8.1` (`width=350`, `scripts/slicer_chairside_check.py`), tuyến 4 bước giữ nguyên `clicks=6`, `changes=[2, 3, 4]` trên cả `real_lower` và `real_upper`; thanh trên bố trí 5 nút (`Lùi`, `Hoàn tác`, `Làm lại`, `Lưu phiên`, `Đổi ca`) vừa khung `350 px`.
   - `self.quick_tools` được ẩn ngay bằng `.hide()` khi khởi tạo và gắn tín hiệu vào `self.quick_toggle` (`checkable`, mặc định tắt), chỉ hiển thị nút mở ở Trang 3–4 và tự đóng khi rời trang, đang bận (`busy`), bật `Nâng cao`, đổi ca (`before_load`), hoặc bị chặn `IntakeGate`.
2. **`next_action_vi` — một dòng duy nhất, không suy diễn phê duyệt:**
   - Probe phản ví dụ kiểm tra đủ trang sai (`0`, `5`, `-1` -> `ValueError`), chế độ tư vấn/không phải bác sĩ (`"patient_consultation"`, `"reviewer"`, `None`, `""`), mọi biến thể truthiness của `gate.is_intake_blocked` (`True`, `None`, `0`, `""`, `[]`, `"False"` -> chặt `is not False`, đều trả `"Kiểm tra lại dữ liệu đầu vào."`), chưa mở ca, đang bận, cần phân đoạn ca phòng khám, và chế độ `audit` (Trang 3 / bước chưa duyệt).
   - Không bao giờ thay đổi `ReviewGraph` (`vars(graph)` bất biến) và không gợi ý hay ngụ ý đã phê duyệt khi mới có máng nháp.
3. **`Undo` / `Redo` / `Lưu phiên` qua adapter có kiểm quyền lúc bấm:**
   - `_session_target(action)` kiểm tra lại `shell._loading`, `shell._closing`, `demo_bundle is None`, `layers.mode != "clinician"`, `gate.is_intake_blocked is not False` cả khi `refresh()` lẫn lúc bấm nút (`_session_action`).
   - Giữ tách biệt rạch ròi: `undo` trên editor nháp/đang chờ (`preview_only or pending`) gọi `implant_edit_panel.undo_btn` (không gọi `session_panel._buttons["undo"]`); `save` trên ca phòng khám (`is_clinic_case()`) chỉ gọi `panel._clinic_save` (từ chối khi `None`, bị ẩn `isHidden()`, hoặc disabled), tuyệt đối không đụng nút xuất bundle di động `panel._buttons["save"]`.
   - `before_load()` có kiểm `hasattr(self, "quick_toggle")` nên không gây `AttributeError` trên stub không Qt (hồi quy `AUDIT-V215` đạt).
4. **Ngăn công cụ nhanh (`_open_quick`, `_close_quick`, `_sync`, `_back`):**
   - `_open_quick` chặn khi ở Trang 1–2, đang mở công cụ khác, đang ở `Nâng cao`, nút `quick_toggle` tắt/khóa, hoặc `is_intake_blocked is not False`; luôn đi qua `self.open_tool(step)` -> `self.go(...)` -> `page_state(...)` nên chế độ `audit` khóa chặt S6/S7 khi chưa duyệt S1 (`tool` giữ `None`, `box.collapsed` giữ `True`).
   - Probe `_sync()` xác nhận thu hồi giữa chừng: nếu `is_intake_blocked` bị bật hoặc `step_available(self.tool)` trở thành `False` trong khi đang mở công cụ nhanh từ Trang 3/4, `_sync()` gọi ngay `technical_step(step)` -> `_close_quick()` đóng `_quick_box` và trả `tool = None`.
   - Khi bấm `Lùi` / `Trở về`, quay đúng về trang gốc (Trang 3 -> S7, Trang 4 -> S9), gập lại `drill_box`/`draft_box` và tắt `quick_toggle`.

### 2.2. Xử lý 3 lỗi P2 của `guide_export_panel.py` (từ `AUDIT-V233` & `AUDIT-V240`)

1. **`AUDIT-V240 P2-1` (`self.session.layers.mode` khi `demo_mode=True`):**
   - [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L875-L876) đã đổi sang `allowed = self._clinician_allowed()` và `demo = allowed and self.session.demo_mode and self.session.is_real_case()`.
   - Probe 9 trạng thái bất thường (`layers=None`, thiếu thuộc tính `layers`, `layers.mode="reviewer"`, `gate=None`, thiếu `gate`, `is_intake_blocked` là `None`/`0`/`""`/`"False"`) xác nhận `refresh()` không còn ném `AttributeError`, ẩn & khóa `preview_button`, khóa `export_button`, `insertion_button`, trả `_drill_available() is False`. Đồng thời `_finish_preview()` khi `layers=None` cũng fail-closed nhờ ngắn mạch `self._preview_inputs != self._preview_key()` trước `self.session.layers.mode`.
2. **`AUDIT-V233 P2-1` (`insertion_button` ở chế độ đầu vào thủ công):**
   - [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L917) bật `insertion_button` theo `ready and context[2] is not None and not context[5]`.
   - Probe xác nhận cả 4 bộ chọn thủ công (`ios`, `rim`, `implant_axis`, `window`) đều làm tắt `insertion_button` trong khi vẫn giữ `export_button` bật (khi hướng hợp lệ), và mở lại `insertion_button` khi bỏ chọn; khi hướng lỗi (`0`, `±∞`, `NaN`, `±1000`, ngược hàm, đường tham chiếu thiếu/lỗi, hoặc `TypeError`), cả `insertion_button`, `preview_button` và `export_button` đều bị khóa.
3. **`AUDIT-V233 P2-2` (`_reset_insertion()` & kiểm `occlusal_up`):**
   - [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L344-L359) hiển thị đúng nguồn hướng theo chế độ (`0`: tự động theo mặt nhai quanh trục implant; `1`: đường tham chiếu; `2`: vector LPS đã nhập), bắt thêm `TypeError` và bảo đảm chuỗi lỗi khác rỗng (`str(exc) or "Hướng lắp không hợp lệ."`) để không bao giờ bị bypass truthiness.
   - Kiểm tra `np.dot(direction, occlusal_up) < 0` được giữ đúng chỗ tại `prepare_pose()` (tránh dựng lại bề mặt răng trên luồng Qt sau mỗi lần gõ spinbox) và probe độc lập xác nhận từ chối `GuidePipelineError` chứa `"mặt nhai"` trên cả hàm trên lẫn hàm dưới với `dot == 0` (`x=1`) và `dot > 0` (`x=2, 5`) ngay cả khi `checked_direction()` đã qua.

### 2.3. Đối chiếu nguồn BSR (`/Users/dinhphuhuy/Desktop/blue`) & OSS (`/Users/dinhphuhuy/Desktop/implant/opensource`)

Đã kiểm tra trực tiếp trên đĩa khớp với trích dẫn trong `V2-43_DONE.md`:
- **BSR:** tồn tại [R_H_insertion_nav_L3.md](file:///Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_H_insertion_nav_L3.md) (mục 1.3 ghi nhận kiểm tra dấu theo hàm ở `SP!14034d6f0`, `CWizardUndercutsStep.cpp` `FUN_140138480`, panel `FUN_14054a1e0`); truy vấn trực tiếp `x/tech/functions.sqlite` xác nhận đủ 3 địa chỉ `14034d6f0`, `140138480`, `14054a1e0` thuộc `Splint.exe_8B5BB9FCAD06`; tồn tại `BlueSkyPlan4_wizard.xml` và `01_Original_Archive-004.7z`.
- **OSS:** tồn tại đúng dòng trích dẫn tại [OralSurgModuleHome.py](file:///Users/dinhphuhuy/Desktop/implant/opensource/Slicer-FSP/Modules/OralSurgModuleHome/OralSurgModuleHome.py#L1221-L1224) (`ctkCollapsibleButton` mặc định `collapsed = True`), [base_widget.py](file:///Users/dinhphuhuy/Desktop/implant/opensource/SlicerAutomatedDentalTools/Visor/SADTCore/SADTCoreLib/base_widget.py#L1069-L1085) (ghi chú lỗi lộ widget con của `ctkCollapsibleButton` trước khi widget hiện lên màn hình), và [workflow_panel.rs](file:///Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft/src/workflow_panel.rs#L672-L676) (nút thao tác bật/tắt theo trạng thái hiện hành).

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 1 (ghi chú kỹ thuật nhỏ, không chặn merge)**
  1. **P2-1 ([guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L917)):** Biểu thức `self.insertion_button.setEnabled(ready and context[2] is not None and not context[5])` không kiểm tra thêm `context[3] is not None` (`registered_ios_key(model)`, trong khi `_preview_key()` ở dòng 870 có kiểm `key[3] is not None`). Khi probe với `ios_provider=lambda: None` (chưa ghép IOS ở Bước 4 nhưng đã có pose Bước 7 và không chọn đầu vào thủ công), `insertion_button` vẫn bật (`NO_IOS_INSERTION_BTN_ENABLED: True PREVIEW_KEY: None`). Nếu bấm lúc này, `_check_insertion()` vẫn **fail-closed** (`_registered_mesh()` ném lỗi -> `_block_insertion()` đặt `_insertion_error` và khóa các nút cho tới khi ghép IOS hoặc đổi đầu vào làm đổi `context`). Hoàn toàn an toàn về cổng kiểm soát, chỉ là điểm nhất quán nhỏ về UX.

## 4. Lệnh kiểm chứng và kết quả nguyên văn

Tất cả lệnh nặng đều bọc qua `resource_guard.py` (khóa tuần tự M1 16GB) trong `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243`:

1. **Đường dẫn `ivn` & Probe phản ví dụ độc lập (`.venv`, `resource_guard.py --kind python --wait`):**
   - `PROBE_IVN: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/ivn/__init__.py`
   - `AST_PY39_OK`
   - `NEXT_ACTION_PROBE: PASS`
   - `CHAIRSIDE_PROBE: PASS`
   - `GUIDE_V240_P2_1_PROBE: PASS`
   - `NO_IOS_INSERTION_BTN_ENABLED: True PREVIEW_KEY: None`
   - `GUIDE_V233_P2_1_2_PROBE: PASS`
   - `SYNC_REVOCATION_AND_PREVIEW_GUARD_PROBE: PASS`

2. **Pytest (`resource_guard.py --kind python --wait`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ...`, `-q -n 1`):**
   - `tests/test_v2_43_chairside_streamline.py`:
     → `23 passed in 1.10s` (exit `0`)
   - `tests/test_v2_43_chairside_streamline.py tests/test_v2_40_panel_regressions.py tests/test_audit_v2ux.py tests/test_audit_v204.py tests/test_audit_v214.py tests/test_audit_v215.py slicer/ImplantVN/tests` (gồm toàn bộ 35 tệp trong `slicer/ImplantVN/tests`, bao gồm `test_v2_33_guide_insertion_drill_ui.py` và `test_v2_ux_chairside.py`):
     → `666 passed, 4 skipped, 1 xfailed, 3 warnings in 148.21s (0:02:28)` (exit `0`; `1 xfailed` là `AUDIT-V204 P2-1` có sẵn; `4 skipped` là test VTK chỉ chạy trong Slicer).

3. **`PythonSlicer 3.9.10` (`resource_guard.py --kind slicer --wait`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
   - `PythonSlicer scripts/slicer_insertion_and_drill_check.py` (exit `0`, `2m58s`):
     - `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/ivn/__init__.py`
     - `[V2-33] real_lower PythonSlicer PASS 0.097758% -> 0.024306% backend=vtk steps=3 Euler=2`
     - `[V2-33] real_upper PythonSlicer PASS 0.000000% -> 0.277407% backend=vtk steps=3 Euler=2`

4. **`Slicer 5.8.1` Qt/MRML headless (`resource_guard.py --kind slicer --wait`, `--no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImplantVN"`):**
   - `scripts/slicer_chairside_check.py` (exit `0`, `13m53s`):
     - `[V2-UX] Slicer 5.8.1, width=350`
     - `[V2-UX] real_lower four PASS overlay=66.14s preview=114.47s drag=1 clicks=6 changes=[2, 3, 4] elapsed=158.43s`
     - `[V2-UX] real_lower nine-demo PASS overlay=67.98s preview=116.03s drag=1 clicks=7 changes=[4, 7, 9] elapsed=158.32s`
     - `[V2-UX] real_lower audit BLOCKED S2 requires S1 review clicks=2 changes=[] elapsed=30.38s`
     - `[V2-UX] real_upper four PASS overlay=36.87s preview=72.67s drag=1 clicks=6 changes=[2, 3, 4] elapsed=113.28s`
     - `[V2-UX] real_upper nine-demo PASS overlay=37.31s preview=73.12s drag=1 clicks=7 changes=[4, 7, 9] elapsed=114.15s`
     - `[V2-UX] real_upper audit BLOCKED S2 requires S1 review clicks=2 changes=[] elapsed=11.52s`
     - `[V2-UX] scene close PASS`
   - `scripts/slicer_insertion_and_drill_check.py` (exit `0`, `12m55s`):
     - `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V243/ivn/__init__.py`
     - `[V2-33] real_lower auto=0.097758% tilted=0.024306%`
     - `[V2-33] real_lower PASS 2 previews, reference, 0/NaN/reverse/kit BLOCKED, steps=3 Euler=2, pose clear, dispose, ReviewGraph unchanged`
     - `[V2-33] case switch PASS`
     - `[V2-33] real_upper auto=0.000000% tilted=0.277407%`
     - `[V2-33] real_upper PASS 2 previews, reference, 0/NaN/reverse/kit BLOCKED, steps=3 Euler=2, pose clear, dispose, ReviewGraph unchanged`
   - `scripts/slicer_l5_widgets_check.py` (exit `0`, `30m42s` gồm thời gian chờ khóa tuần tự):
     - `real_lower`: `M4-01`, `M2-04 distance (5.000 mm)`, `M2-04 angle (90.00 deg)`, `M2-04 profile (11 depths, UNCALIBRATED)`, `M2-02`, `M7-02/M7-03 IOS`, `M7-02 (5.024953 mm)`, `M7-03`, `M7-04 (tibase_top, removed=11.095 mm3)`, `M6-03 preview (draft 0.38 mm)`, `M6-03 export (0.23 mm body+sleeve, RESEARCH ONLY, invalid input blocked)` — **ALL PASS**.
     - `real_upper`: `M4-01`, `M2-04 distance (5.000 mm)`, `M2-04 angle (90.00 deg)`, `M2-04 profile`, `M2-02`, `M7-02/M7-03 IOS`, `M7-02 (5.024953 mm)`, `M7-03`, `M7-04 (tibase_top, removed=14.582 mm3)`, `M6-03 preview (draft 0.38 mm)`, `M6-03 export (0.23 mm body+sleeve, RESEARCH ONLY, invalid input blocked)` — **ALL PASS**.

5. **Portability, Windows Readiness & WP Gate:**
   - `scripts/check_portability.py` → `OK: 0 portability violations found.`
   - `scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"` → `Windows readiness: 255 files, 0 findings (advisory)`
   - `scripts/check_wp_gate.py --repo "$PWD" --wp V2-43 --base 112f7aa` → `OK: WP V2-43 passed anti-shortcut & anti-overfit gate.`

## 5. Ranh giới đã kiểm vs chưa kiểm

- **Đã kiểm:** diff & merge-tree với `main` (`74129d4`), cú pháp Python 3.9, đối chiếu nguồn BSR + OSS trên đĩa, 666 test mục tiêu + toàn bộ `slicer/ImplantVN/tests` (gồm 23 test mới của V2-43), probe phản ví dụ độc lập không Qt cho `next_action_vi` / `_session_target` / `_open_quick` / `_sync` thu hồi giữa chừng / 3 lỗi P2 `GuideExportPanel`, chạy thực thi `PythonSlicer` + cả 3 kịch bản `Slicer 5.8.1` Qt/MRML headless trên `real_lower` & `real_upper` (`ESTIMATED`), portability, Windows readiness và WP gate.
- **Chưa kiểm:** toàn bộ bộ `tests/` toàn repo ngoài 666 test liên quan nêu trên; lượt bấm tương tác bổ sung riêng cho hộp thoại lưu phiên / mở từng nút `QuickTools` trong `Slicer 5.8.1` bị hết hạn chờ khóa chia sẻ `/tmp/ivn_slicer.lock` sau `40m` (hành vi đã được kiểm qua `slicer_chairside_check.py`, `test_v2_43_chairside_streamline.py` và probe `_sync`/`_open_quick` độc lập); chưa chạy trên máy trạm Windows thật, chưa chạy phân đoạn lạnh không cache và chưa nghiệm thu lâm sàng.

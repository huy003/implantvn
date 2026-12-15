VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V225: kiểm chéo độc lập `team/V2-25` (`8a07ef6`, gốc `33f47b3`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225` (nhánh `team/AUDIT-V225` từ `team/V2-25` `8a07ef6`), không sửa mã sản phẩm, chỉ kiểm tra diff/mã nguồn, chạy kiểm thử, probe phản ví dụ/Qt/MRML độc lập, và ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless trên `real_lower` và `real_upper`, cùng probe Python/Slicer độc lập); chưa chạy trên Windows thật, chưa chạy lại toàn bộ `tests/` ngoài nhóm tệp chỉ định, chưa nghiệm thu lâm sàng.

## 1. Xác nhận phạm vi diff, tài liệu lịch sử và môi trường

- **Worktree ban đầu sạch:** `git status --short` rỗng tại `8a07ef6`; `git log -n 3 --oneline`: `8a07ef6`, `47bbbba`, `33f47b3`.
- **Đường dẫn `import ivn`:** Slicer probe xác nhận `ivn.__file__=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/ivn/__init__.py`.
- **Phạm vi `git diff --stat main...HEAD` (đúng 6 tệp, `+447 / -10` dòng):**
  - [FEATURE_PARITY_UPDATE_2026-12-15.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/docs/audit/FEATURE_PARITY_UPDATE_2026-12-15.md) (`+73`)
  - [IMPLANTVN_PARITY_MATRIX_2026-12-15.csv](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/docs/audit/IMPLANTVN_PARITY_MATRIX_2026-12-15.csv) (`+36`)
  - [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py) (`+40 / -?`)
  - [guide_window_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py) (`+26 / -?`)
  - [test_v2_25_parity_and_p2_polish.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/tests/test_v2_25_parity_and_p2_polish.py) (`+258`)
  - [V2-25_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/outputs/agent_mailbox/to_claude/V2-25_DONE.md) (`+24`)
- **Tài liệu gốc không bị sửa:** `git diff main...HEAD` rỗng trên `FEATURE_PARITY_UPDATE_2026-12-12.md`, `FEATURE_PARITY_UPDATE_2026-12-14.md`, `IMPLANTVN_PARITY_MATRIX_2026-12-12.csv`, `IMPLANTVN_PARITY_MATRIX_2026-12-14.csv`, và `docs/research/BSR_OSS_EXHAUSTION_TRACKER.json`.

## 2. Xác minh checklist kiểm định

1. **Đối chiếu độc lập ma trận & báo cáo parity 15/12 (`33f47b3fc2487a091d4855db65dcd97ab7a2c3f3`, tree `7e7cde6b9ff44275f6a764a2899d404bf23a0dc3`):**
   - Kiểm tra Python độc lập trên 35 dòng của [IMPLANTVN_PARITY_MATRIX_2026-12-15.csv](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/docs/audit/IMPLANTVN_PARITY_MATRIX_2026-12-15.csv) so với [IMPLANTVN_PARITY_MATRIX_2026-12-14.csv](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/docs/audit/IMPLANTVN_PARITY_MATRIX_2026-12-14.csv): **35/35** dòng vượt L0 (`L3: 1`, `L4: 14`, `L5: 8`, `L6: 12`, `L7: 0`; tích lũy `L0+: 35`, `L1+: 35`, `L2+: 35`, `L3+: 35`, `L4+: 34`, `L5+: 20`, `L6+: 12`, `L7: 0`; `tested_on_real_data`: `Có: 16`, `Một phần: 15`, `Không: 4`).
   - Đúng 7 tính năng tăng mức: `BSP-M3-02` (`L0 -> L4`), `BSP-M4-03` (`L0 -> L4`), `BSP-M5-01` (`L4 -> L5`), `BSP-M6-02` (`L4 -> L6`), `BSP-M6-03` (`L4 -> L6`), `BSP-M6-04` (`L3 -> L6`), `BSP-M7-05` (`L3 -> L6`). `BSP-M3-02` và `BSP-M4-03` dừng ở `L4` (có đường chạy `PythonSlicer` nhưng thiếu thao tác widget); `BSP-M6-05` giữ nguyên `L3` và ghi rõ từ chối `drill_stop`; bằng chứng và số đo `BSP-M6-03` khớp với [AUDIT_V220.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/docs/audit/AUDIT_V220.md) và kết quả chạy lại `Slicer 5.8.1`.
   - Đối chiếu AST, đường dẫn và lịch sử commit trên cây `33f47b3`:
     - Tracker: `145` đường dẫn nội bộ riêng biệt, `131` cặp `file:symbol` nhóm A trong AST, `14` commit thuộc lịch sử `33f47b3`.
     - CSV: `288` đường dẫn nội bộ riêng biệt, `92` cặp `file:symbol` trong AST, `82` commit thuộc lịch sử `33f47b3`.
   - `tests/test_audit_v217.py` nằm trong lượt chạy pytest targeted và PASS.

2. **`GuideWindowPanel` (`AUDIT-V220 P2-1`):**
   - [guide_window_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py#L137-L140) nối 5 tín hiệu (`clearance_spin`, `wall_spin`, `arch_margin_spin` `valueChanged(double)`, `implant_combo` `currentIndexChanged(int)`, `reference_line` `currentNodeChanged(vtkMRMLNode*)`) tới `_preview_input_changed()` ([L308-L312](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py#L308-L312)), gọi `_clear()` (`_discard_preview()` + `step.invalidate()`) và `_show_summary(...)` mà không ghi đè `size_spins` đang nhập.
   - `_changed()` ([L165-L169](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py#L165-L169)) gọi `_discard_preview()` để tránh tăng `step.revision` hai lần sau các hàm sửa cửa sổ (`on_add`, `on_apply_size`, `on_remove`, `on_auto`) vốn đã gọi `step.invalidate()`.
   - Probe Slicer 5.8.1 Qt/MRML độc lập trên cả `real_lower` và `real_upper` xác nhận:
     - Cả `10/10` lần đổi 5 điều khiển sau khi dựng xong đều tắt ngay `export_btn`, xóa `_draft`, `_preview_key`, `step.preview_node`, gỡ node khỏi `slicer.mrmlScene`, giữ nguyên giá trị đang nhập ở `size_spins`, và khi đổi ngược về giá trị cũ vẫn chặn `on_export()` (`"Không thể tạo máng có cửa sổ"`), không xuất tệp nào.
     - Đổi `clearance_spin` trong lúc worker `on_build()` đang chạy giữ `_timer.isActive() == True`, đặt `_preview_key = None`, và khi `_poll()` hoàn tất sẽ hủy kết quả muộn, giữ `export_btn` tắt và bật lại `build_btn`.
     - `on_add`, `on_apply_size`, `on_remove`, `on_auto` và `on_build` hoạt động sạch, không có bước nào ở trạng thái `approved` trong `ReviewGraph`.

3. **`GuideExportPanel` (`AUDIT-V219 P2-1 & P2-2`):**
   - Kiểm tra regex xác nhận không còn lệnh gọi `id(...)` nào trong [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py) và [guide_window_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py). Thay bằng `_Identity` ([L45-L52](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L45-L52)) và `_bundle_key()` ([L293-L296](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L293-L296)) giữ tham chiếu mạnh mà không so sánh mảng NumPy.
   - Probe độc lập (`.venv` & Slicer 5.8.1) xác nhận hai đối tượng bundle khác nhau có cùng `case_id` và cùng buffer NumPy vẫn cho `_export_key()` và `_suggestion_key()` khác nhau, và giữ mảng cũ sống trong `_Identity` để không trùng địa chỉ khi cấp phát mảng mới.
   - `_option_lines()` ([L577-L594](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L577-L594)) xử lý an toàn khi `hugging` có mặt nhưng thiếu/`None`/rỗng/khuyết `hugging_parameters`, sai kiểu (`bool`/`str`), hoặc thiếu chỉ số đo trong `hugging` mà không phát sinh `KeyError`.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (ghi chú kỹ thuật, không chặn merge)**
  1. **P2-1 ([guide_window_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py#L137-L140), [main_shell.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V225/slicer/ImplantVN/ImplantVNLib/ui/main_shell.py#L502-L514)):** `_preview_input_changed` theo dõi tín hiệu đổi lựa chọn node của `reference_line` (`currentNodeChanged`) và các điều khiển trực tiếp của `GuideWindowPanel`; kéo pose implant ở Bước 7 hoặc sửa trường trong `GuideExportPanel` chưa tự gọi lại `GuideWindowPanel` để gỡ `preview_node` tức thì trên cảnh 3D. Tuy nhiên `on_export()` và `_poll()` vẫn fail-closed qua `self._preview_key != self._key(guide)` (trong đó `_key()` chứa `guide._export_key()`).
  2. **P2-2 (phạm vi ngoài V2-25 & nền tảng):** `chairside_export.py` (`AUDIT-V219 P2-2`), lỗi nền `tests/test_audit_v2ux.py::test_vns_autoplan_cancelled_on_step_change_and_pose_drag` trong `implant_edit.py` (từ `main 33f47b3`, đã giao nhánh song song `V2-28`), kiểm chứng Windows, và suy luận nnU-Net đầy đủ nhãn nằm ngoài phạm vi V2-25.

## 4. Kết quả kiểm chứng thực thi

- **Pytest targeted (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1`):**
  - `tests/test_v2_25_parity_and_p2_polish.py` riêng lẻ: **17 passed in 3.87s**.
  - Tổ hợp 6 tệp (`tests/test_v2_25_parity_and_p2_polish.py`, `tests/test_audit_v217.py`, `tests/test_audit_v219.py`, `tests/test_audit_v220.py`, `slicer/ImplantVN/tests/test_guide_export_step.py`, `slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py`): **101 passed, 1 warning in 333.77s (0:05:33)** (1 `DeprecationWarning` `start_index` cũ).
- **`Slicer 5.8.1` & `PythonSlicer` (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
  - `scripts/slicer_window_check.py`: exit `0` (`4m34s`) — `real_lower` (`2.010636 x 2.042426 mm`, `wall=2.604453 >= 2.601168`, `clearance>=4.740080`, `triangles=47876`, `Euler=-2`, `components=1`, `boundary=0`, `self=0`) và `real_upper` (`1.500458 x 1.526196 mm`, `wall=2.602917 >= 2.601168`, `clearance>=1.443040`, `triangles=62012`, `Euler=-2`, `components=1`, `boundary=0`, `self=0`).
  - `PythonSlicer scripts/slicer_window_check.py --read-back ...`: exit `0`, khớp toàn bộ số đo VTK của cả hai ca.
  - `scripts/slicer_l5_widgets_check.py`: exit `0` (`5m7s`) — `real_lower` và `real_upper` PASS (`M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03`, `M7-04` `11.095` / `14.582 mm3`, `M6-03 preview` `0.38 mm`, `M6-03 export` `0.23 mm`).
  - Probe Qt/MRML độc lập (`probe_v225.py`, scratch): exit `0` (`12m55s`) — `[AUDIT-V225] ALL SLICER PROBES PASS` cho cả `real_lower` và `real_upper` (`10/10` tín hiệu hủy tức thì + đổi lại giá trị cũ vẫn chặn xuất, hủy worker đang chạy, `on_add`/`on_apply_size`/`on_remove`/`on_auto`, `_bundle_key` & `_option_lines`, `ReviewGraph` bất biến qua các lượt hủy preview và không có bước `approved`).
- **Portability & WP Gate:**
  - `scripts/check_portability.py`: `OK: 0 portability violations found.`
  - `scripts/check_portability.py slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py tests/test_v2_25_parity_and_p2_polish.py`: `OK: 0 portability violations found.`
  - `scripts/check_wp_gate.py --wp V2-25 --base main`: `OK: WP V2-25 passed anti-shortcut & anti-overfit gate.`

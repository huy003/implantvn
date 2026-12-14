VERDICT: PASS — P0: 0 · P1: 0 · P2: 2

# AUDIT-V218: kiểm chéo độc lập `team/V2-18` (`3aae2af`, gốc `031033d`)

Ngày 14/12/2026. Thanh tra độc lập (Antigravity / Gemini) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218` (nhánh `team/AUDIT-V218`, gốc `team/V2-18` `3aae2af`), không sửa mã sản phẩm (`ivn/`, `slicer/`, `config/`) hoặc `scripts/check_wp_gate.py` / `scripts/check_portability.py`, không push. Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14.6 + `PythonSlicer` 3.9.10 + Slicer 5.8.1 Qt/MRML headless trên `r46`, `r16`, `real_lower`, `real_upper`); **chưa** chạy trên máy Windows thật, **chưa** nghiệm thu lâm sàng.

## 1. Xác nhận môi trường, phạm vi diff và tính toàn vẹn AST

- **Worktree ban đầu sạch:** `git status --short` rỗng trước khi thêm tệp audit.
- **Đường dẫn import `ivn`:**
  - `.venv` (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/ivn/__init__.py`
  - `PythonSlicer` 3.9.10 (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/ivn/__init__.py`
- **Phạm vi `git diff 031033d..HEAD` (đúng 6 tệp của `V2-18`, 0 tệp sản phẩm):**
  - [slicer_implant_edit_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/scripts/slicer_implant_edit_check.py)
  - [slicer_session_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/scripts/slicer_session_check.py)
  - [slicer_real_sample_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/scripts/slicer_real_sample_check.py)
  - [check_windows_readiness.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/scripts/check_windows_readiness.py)
  - [test_v2_18_scripts_regression.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/tests/test_v2_18_scripts_regression.py)
  - [V2-18_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/outputs/agent_mailbox/to_claude/V2-18_DONE.md)
- **Kiểm tra AST (`031033d` vs `HEAD`) & biên dịch ASCII (`LANG=C LC_ALL=C PYTHONUTF8=0`):**
  - `scripts/slicer_implant_edit_check.py`: `(assert, raise, need, total)` từ `(0, 2, 33, 35)` → `(0, 2, 40, 42)` (giữ đủ `35/35`, thêm `7` `need`).
  - `scripts/slicer_session_check.py`: `(assert, raise, need, total)` từ `(1, 2, 35, 38)` → `(1, 2, 39, 42)` (giữ đủ `38/38`, thêm `4` `need`).
  - `scripts/slicer_real_sample_check.py`: `(assert, raise, need, total)` từ `(0, 11, 0, 11)` → `(0, 15, 0, 15)` (giữ đủ `11/11`, thêm `4` `raise`, gỡ nhánh `[REAL] SKIP`).
  - Cả 3 script + `slicer_smoke.py`, `slicer_l5_widgets_check.py`, `slicer_chairside_check.py` đều đọc được ở locale `LANG=C LC_ALL=C PYTHONUTF8=0`, giải mã `ascii` sạch và `compile(ast.parse(..., feature_version=(3, 9)))` thành công.
  - Không có `_clinician_input`, không khởi tạo `Approval(...)` giả hay gọi `gate.approve(...)` trực tiếp; cả 3 script bật chế độ `audit` bằng `shell.chairside.advanced.setChecked(True)` + `shell.set_workflow_mode("audit")` và đặt `IMPLANTVN_NO_AUTOLOAD="1"` (cùng `IVN_SHOW_PHANTOM="1"` ở 2 script phantom) trước `createNewWidgetRepresentation()`.

## 2. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2 (2 mục ghi nhận hậu kiểm / lưu ý khi merge lên `main`):**
  1. **Rủi ro khớp nhãn nút nạp ca sau khi merge lên `main` (`V2-15`):** Trên nhánh `main` hiện tại (`fe4a693`), [main_shell.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/slicer/ImplantVN/ImplantVNLib/ui/main_shell.py) đã được `V2-15` cập nhật ở dòng 1085 thành `self._load_btn.setText("Nạp ca mẫu đã chọn" if clinic else "Nạp ca đã chọn")`. Trong khi đó `slicer_session_check.py` (dòng 21, 96), `slicer_implant_edit_check.py` (dòng 18, 113) và `slicer_real_sample_check.py` (dòng 15, 66) đều dùng so sánh bằng tuyệt đối `str(shell._load_btn.text) == "Nạp ca đã chọn"`, và `test_v2_18_scripts_regression.py` (dòng 40) kiểm tra tập nhãn tĩnh `{"Nạp ca đã chọn", ...}`. Với `IMPLANTVN_NO_AUTOLOAD="1"`, lúc mới khởi động `is_clinic_case()` là `False` nên nút vẫn mang nhãn `"Nạp ca đã chọn"`; tuy nhiên nếu chạy trong phiên đã nạp ca phòng khám hoặc khi bật clinic import mặc định, so sánh tuyệt đối này sẽ nhạy chữ — cần theo dõi/nới sang tập `{"Nạp ca đã chọn", "Nạp ca mẫu đã chọn"}` sau khi merge lên `main`.
  2. **`check_windows_readiness.py` (advisory) còn 9 cảnh báo `SUBPROCESS_UTF8` & phạm vi khối cục bộ:** Quét thực tế toàn bộ `ivn/`, `slicer/`, `scripts/` (208 tệp Python) ghi nhận 0 `HARDCODED_PATH`, 0 `POSIX_FORK`, 0 `POSIX_SIGNAL`, 0 `SCAN_ERROR`, và 9 cảnh báo `SUBPROCESS_UTF8` tại `ivn/seg_runner.py:1121` cùng 8 tệp trong `scripts/` (`build_demo_video.py:114`, `check_wp_gate.py:92`, `collect_logs.py:152`, `make_snapshot.py:13`, `run_all_checks.py:68`, `run_demo.py:156`, `test_py39.py:50`, `workstation_check.py:46`). Ngoài ra `_explicit_utf8()` chỉ dò gán `env` trong cùng khối lệnh bao quanh nên các helper dùng biến môi trường cấp mô-đun vẫn bị báo bảo thủ.

## 3. Probe phản ví dụ độc lập (`tests/test_audit_v218.py`)

Đã viết [test_audit_v218.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V218/tests/test_audit_v218.py) (5 test độc lập):
- Thiếu `real_lower` hoặc thiếu `real_upper` khi unset `IVN_EXTERNAL_SAMPLES_DIR` / `IMPLANTVN_DEMO_BUNDLE_DIR`: `slicer_real_sample_check.main()` ném `AssertionError`, **không** SKIP.
- Kiểm tra AST cả 3 script không gọi `Approval(...)`, không gán `_clinician_input`, không có chuỗi `SYNTHETIC-REVIEWER-1` / `BYPASS` / `SKIP_`, không gọi `gate.approve(...)` trực tiếp.
- Kiểm tra `PureWindowsPath(r"C:\Users\clinician\ImplantVN\bundles\r46")` không kích hoạt false-positive `HARDCODED_PATH`, trong khi literal `/Users/...` và `/Applications/Slicer.app/...` bị bắt đúng; `display_root` không phải thư mục cha không gây lỗi.
- Phản ví dụ `PYTHONUTF8=1` và guard POSIX: bắt đúng `env={**os.environ, "PYTHONUTF8": "1", **extra_env}`, `env={"PYTHONUTF8": "0"}`, gọi `subprocess.run` trong hàm con tách scope, và guard sai `if sys.platform.startswith("win"): signal.alarm(2)`.
- Chạy subprocess thật với `LANG=C LC_ALL=C PYTHONUTF8=0` đọc và compile cả 6 script headless → exit 0.

## 4. Kết quả thực thi bắt buộc

- **Pytest (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" pytest -q -n 1`, không chạy full suite):**
  - Nhóm 8 tệp (`tests/test_audit_v218.py`, `tests/test_v2_18_scripts_regression.py`, `slicer/ImplantVN/tests/test_real_chain_e2e.py`, `test_real_sample.py`, `test_session_state.py`, `test_session_adapter.py`, `test_implant_edit.py`, `test_slicer_shell.py`): **125 passed in 4.66s**.
- **Slicer 5.8.1 Qt/MRML thật (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
  1. `scripts/slicer_session_check.py`: exit 0 (18s), 0 traceback — `[SESSION] edit: platform (0.0, 0.0, -21.0) -> (1.5, -0.75, -20.75); windows=1; implant v2`, `undo x2`, `redo x2`, `open ... scene-center err=0.000 mm`, `[SESSION] PASS`.
  2. `scripts/slicer_implant_edit_check.py`: exit 0 (17s), 0 traceback — `baseline verdict=PASS clearance_canal_eff=3.970`, `+2mm toward canal: verdict=FAIL clearance_canal_eff=1.970 (delta -2.000)`, `approve blocked on FAIL: ok`, `gizmo drag moved platform by 2.700 mm`, `diameter 3.0->4.0; width 3.00->4.00; verdict=UNKNOWN`, `undo + restore AI: back to baseline, state=draft_ai v6`, `approved step reopened by edit: ok`, `[EDIT] PASS`.
  3. `scripts/slicer_real_sample_check.py`: exit 0 (43s), 0 traceback — `real_lower` (550×550×450, FDI 47, `DA DUYET 3/9 buoc: [1, 2, 3]`, bước 4–9 khóa đúng lý do) và `real_upper` (394×394×262, FDI 25, `DA DUYET 3/9 buoc: [1, 2, 3]`, bước 4–9 khóa đúng lý do), `[REAL] PASS`.
  4. `scripts/slicer_smoke.py`: exit 0 (15s), 0 traceback — `PASS: 8/8` (`env_info`, `sys_path_setup`, `import_module`, `pano_step_phantom`, `decision_panel_phantom`, `slicer_registration_check`, `demo_scene_r46`, `demo_scene_r16`).
  5. `scripts/slicer_chairside_check.py`: exit 0 (7m54s), 0 traceback — `real_lower` (`four`, `nine-demo` PASS; `audit` chặn S2 đòi S1) + `real_upper` (`four`, `nine-demo` PASS; `audit` chặn S2 đòi S1) + `[V2-UX] scene close PASS`.
  6. `scripts/slicer_l5_widgets_check.py`: exit 0 (4m49s), 0 traceback — cả `real_lower` & `real_upper` qua `M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03`, `M7-04`, `M6-03` preview & export.
- **Portability, Windows Readiness & WP Gate:**
  - `scripts/check_portability.py` (mặc định & thêm `slicer/`): `OK: 0 portability violations found.`
  - `scripts/check_windows_readiness.py`: `Windows readiness: 208 files, 9 findings (advisory)` (exit 0).
  - `scripts/check_wp_gate.py --wp AUDIT-V218 --base team/V2-18`: `OK: WP AUDIT-V218 passed anti-shortcut & anti-overfit gate.`

VERDICT: PASS — P0: 0 · P1: 0 · P2: 3 (không chặn merge)

# AUDIT-V215 · thanh tra chéo độc lập `706e816` của `team/V2-15` (cơ sở `eaa8bfb`)

Thanh tra viên: Antigravity / Gemini (khác hãng với codex7).
Worktree: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V215` (nhánh `team/AUDIT-V215`). Không sửa mã sản phẩm (`ivn/`, `slicer/`, `config/`) hay `scripts/check_wp_gate.py` / `scripts/check_portability.py`, không push.

## 1. Kiểm tra phạm vi file (`eaa8bfb..706e816`)
- `git show --stat 706e816`: đúng 7 tệp thay đổi (`outputs/agent_mailbox/to_claude/V2-15_DONE.md`, `slicer/ImplantVN/ImplantVNLib/logic/clinic_case_import.py`, `slicer/ImplantVN/ImplantVNLib/logic/real_sample.py`, `slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py`, `slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py`, `slicer/ImplantVN/ImplantVNLib/ui/main_shell.py`, `slicer/ImplantVN/tests/test_v2_15_clinic_import.py`).
- Không đụng `ivn/`, `guide_export_*`, `session_panel.py`, `config/`, `scripts/`.

## 2. Tổng kết phát hiện (P0 / P1 / P2)
- **P0: 0**
- **P1: 0**
- **P2: 3 (lưu ý kỹ thuật, không chặn merge)**:
  1. **P2-1 (`clinic_case_import.py:178-179`)**: khi dựng `env["PYTHONPATH"]` cho tiến trình con `python-real`, biểu thức `os.pathsep.join((str(root), str(root / "slicer" / "ImplantVN"), env.get("PYTHONPATH", "")))` để lại dấu `:` ở cuối nếu biến `PYTHONPATH` ban đầu rỗng (đưa thư mục làm việc hiện tại vào `sys.path` của bước trung gian trước khi `__main__` xóa `PYTHONPATH`). Nên lọc chuỗi rỗng.
  2. **P2-2 (`clinic_case_import.py:183`)**: `_run_segmentator` chuyển `stdout`/`stderr` sang `DEVNULL`, nên mọi lỗi bên trong tiến trình con `python-real` (OOM, thiếu gói venv, v.v.) đều quy về cùng thông báo `ClinicImportError` chung (an toàn PHI, nhưng khó phân loại OOM khi hỗ trợ).
  3. **P2-3 (`main_shell.py:1085` & ghi chú nền `workflow_gate.py:22,32`)**: `main_shell.py:1085` giữ nhãn `"Nạp ca mẫu đã chọn"` khi `clinic` bật (`"Nạp ca đã chọn"` khi tắt) — khác biệt nhỏ về chữ. Ngoài phạm vi diff V2-15, `WorkflowGate.is_ai_actor` chỉ kiểm tập tĩnh `{"", "ai", "system", "claude", "gemini"}` + tiền tố `"agent"`, nên chuỗi kiểu `"ai-assistant"` bị chặn bởi `ivn.decision.model._is_ai` trong `confirm_real_fdi` (`PanoStepError`) nhưng không bị `WorkflowGate.approve_step` chặn (UI thật luôn dùng `LOCAL_CLINICIAN_ID`).

## 3. Probe phản ví dụ độc lập (`tests/test_audit_v215.py`)
1. `test_probe_reject_abnormal_affine_tilt_and_reflection`: từ chối affine phản chiếu (`det <= 0`), shear không trực giao, spacing 0, hàng đồng nhất `[0, 0, 0, 2]`; fail-closed, không tạo thư mục ca.
2. `test_probe_reject_dicom_0_and_2_mixed_series`: từ chối thư mục 0 series và thư mục lẫn 2 series CT; fail-closed.
3. `test_probe_reject_2mm_lateral_slice_shift`: dịch ngang lát giữa 2,0 mm theo X vuông góc pháp tuyến lát -> bị chặn `ClinicImportError`, không ghi bundle.
4. `test_probe_ios_open_flipped_normals_nan_reflection_and_units`: chấp nhận IOS hở định hướng hợp lệ mà không suy ra trái/phải từ tên tệp (`site_fdi is None`, kèm cảnh báo kiểm tra trái/phải); chặn IOS hở đảo pháp tuyến cục bộ, IOS kín đảo mặt hoặc phản chiếu (`signed_volume < 0`), NaN nhị phân PLY, và sai đơn vị (0,001x / 1000x).
5. `test_probe_fdi_jaw_mismatch_rejected`: chặn FDI sai hàm (`lower` với 11/26, `upper` với 36/46), ngoài miền (39/19), sai kiểu (`"46"`), và hàm không hợp lệ trước khi ghi đĩa.
6. `test_probe_replace_failure_and_missing_sha_fail_closed_preserving_old_case`: lỗi `Path.rename` khi xuất bản bundle hoặc lỗi `Path.replace` khi lưu `manifest.json` phân đoạn và thiếu SHA-256 trong `manifest.json` đều fail-closed, giữ nguyên ca cũ (`demo_bundle`, `gate`, `session_panel._stack`).
7. `test_probe_cancel_old_worker_no_fake_mask_no_ivnsess_no_auto_approve`: mở ca mới hủy worker `_seg_job` đang chạy (`flag.set()`, `_seg_job = None`), bỏ qua kết quả đến muộn của ca cũ; thiếu trọng số AI (`SegmentationUnavailable`) không sinh mask giả và khóa Bước 2–9 ở cả `audit` lẫn `demo`; từ chối lưu/mở `.ivnsess.json` với `LOCAL_CLINIC_CBCT` ở cả `save_session`, `SessionPanel.save` và `load_session`; giữ `review_status="draft_ai"`, `site_fdi=None`, không tự duyệt `ReviewGraph`, chặn actor AI.
8. `test_probe_python_real_child_env_isolation`: xác minh `SLICER_HOME` gọi `bin/python-real` với `-m ImplantVNLib.logic.clinic_case_import`, không sửa `PYTHONHOME`/`PYTHONPATH` của tiến trình Slicer cha, và tiến trình con `__main__` xóa sạch `PYTHONHOME` và `PYTHONPATH` trước khi gọi `run_real_segmentation`.

## 4. Kiểm chứng thực thi
- **Đường dẫn import `ivn`**:
  - `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` (`PYTHONPATH="$PWD"`) → `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V215/ivn/__init__.py`
  - `/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer` (`PYTHONPATH="$PWD"`) → `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V215/ivn/__init__.py`
- **Pytest (`.venv`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, không chạy full suite)** trên 9 tệp (`tests/test_audit_v215.py`, `slicer/ImplantVN/tests/test_v2_15_clinic_import.py`, `test_v2_ux_chairside.py`, `test_slicer_shell.py`, `test_real_sample.py`, `test_real_unlock.py`, `test_workflow_modes.py`, `test_real_chain_e2e.py`, `tests/test_audit_v2ux.py`): **129 passed in 11.48s**.
- **Slicer 5.8.1 Qt/MRML thật** (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, `PYTHONPATH="$PWD"`, exit 0, 0 traceback):
  - `scripts/slicer_l5_widgets_check.py`: `real_lower` và `real_upper` PASS (`M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03`, `M7-04` 11.095 / 14.582 mm³, `M6-03 preview` 0.38 mm, `M6-03 export` 0.23 mm).
  - `scripts/slicer_chairside_check.py`: `width=350`, `real_lower` (`four` 6 clicks 215.56s, `nine-demo` 7 clicks 143.94s, `audit` 2 clicks 26.62s) + `real_upper` (`four` 6 clicks 99.01s, `nine-demo` 7 clicks 100.59s, `audit` 2 clicks 8.77s) + `scene close PASS`.
  - `scripts/slicer_e2e_real_chain.py`: `real_lower` PASS (STL 14556 faces, PDF 23822 bytes), `real_upper` PASS (STL 17868 faces, PDF 23651 bytes).
  - `slicer/ImplantVN/tests/test_v2_15_clinic_import.py`: `[V2-15] Slicer 5.8.1, width=350, DICOM + PLY, missing model, S1 locked downstream PASS`, `[V2-15] retry -> real_lower, cancellation, fresh MRML and history PASS`.
- **Cổng kỹ thuật**:
  - `python scripts/check_portability.py` (mặc định và trên 7 tệp V2-15/audit): `OK: 0 portability violations found.`
  - `python scripts/check_wp_gate.py --wp AUDIT-V215 --base team/V2-15`: `OK: WP AUDIT-V215 passed anti-shortcut & anti-overfit gate.`

Chưa chạy Windows, chưa chạy full suite `tests/`, chưa chạy mô hình `nnU-Net` thật trong phiên thanh tra này (nhánh `nnU-Net` chạy bằng test double ở `runner_fn` và kiểm tra cô lập tiến trình con `python-real`).

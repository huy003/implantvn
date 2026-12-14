VERDICT: PASS — P0: 0 · P1: 0 · P2: 3 (không chặn merge)

# AUDIT-V219: thanh tra chéo độc lập `team/V2-19` (`f0f0bcf`, gốc `b3a5f13`)

Ngày 15/12/2026. Thanh tra viên độc lập (Antigravity / Gemini — khác hãng với codex9) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219` (nhánh `team/AUDIT-V219`, gốc `team/V2-19` `f0f0bcf`). Không sửa mã sản phẩm (`ivn/`, `slicer/`, `config/`, `scripts/`), không sửa `check_wp_gate.py` / `check_portability.py`, không push. Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14.6 + `PythonSlicer` 3.9.10 + `Slicer 5.8.1` Qt/MRML headless trên `r46`, `real_lower`, `real_upper`); **chưa** chạy trên Windows thật, **chưa** chạy full suite toàn repo, **chưa** chạy suy luận nnU-Net với trọng số thật hay nghiệm thu lâm sàng.

## 1. Xác nhận môi trường, đường dẫn `ivn` và phạm vi diff

- **Worktree ban đầu sạch:** `git status --short` rỗng tại `f0f0bcf` trước khi thêm tệp audit.
- **Đường dẫn `import ivn`:**
  - `.venv` (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/ivn/__init__.py`
  - `PythonSlicer` (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/ivn/__init__.py`
- **Phạm vi `git diff b3a5f13..HEAD` (`git merge-base main HEAD` = `b3a5f13092932910b84e83d7a9830ad2d5004d54`):** đúng 17 tệp (`+351 / -33` dòng) khớp [V2-19_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/outputs/agent_mailbox/to_claude/V2-19_DONE.md):
  - [seg_runner.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/ivn/seg_runner.py)
  - [chairside_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/slicer/ImplantVN/ImplantVNLib/logic/chairside_export.py), [clinic_case_import.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/slicer/ImplantVN/ImplantVNLib/logic/clinic_case_import.py), [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py)
  - 10 tệp `scripts/`: `build_demo_video.py`, `collect_logs.py`, `make_snapshot.py`, `run_all_checks.py`, `run_demo.py`, `slicer_implant_edit_check.py`, `slicer_real_sample_check.py`, `slicer_session_check.py`, `test_py39.py`, `workstation_check.py`
  - [test_v2_18_scripts_regression.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/tests/test_v2_18_scripts_regression.py), [test_v2_19_hardening.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/tests/test_v2_19_hardening.py), [V2-19_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/outputs/agent_mailbox/to_claude/V2-19_DONE.md)

## 2. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 3 (ghi nhận kỹ thuật nhỏ, không chặn merge)**
  1. **P2-1 ([guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L283), [L606](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L606)):** Đổi ca đã dùng tham chiếu đối tượng `self._option_bundle is not self.session.demo_bundle` (loại bỏ rủi ro tái sử dụng `id()`), nhưng `_suggestion_key()` (dòng 283) và `_export_key()` (dòng 606) vẫn còn dùng `id(self.session.demo_bundle)`. Vì `self._option_bundle` giữ tham chiếu mạnh tới bundle cũ cho tới lần `refresh()` tiếp theo và `_reset_case_options()` hủy job gợi ý, không xảy ra nhầm ca qua `refresh()`.
  2. **P2-2 ([chairside_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/slicer/ImplantVN/ImplantVNLib/logic/chairside_export.py#L39-L42)):** Khi `options.hugging` là `False`, `_validate_postprocessing()` kiểm tra `hugging is not None and hugging is not False` rồi return sớm mà chưa kiểm `md.get("hugging_parameters")` có rỗng/vắng mặt không (trên pipeline thật `GuideOptions.postprocess` không phát sinh `hugging_parameters` khi tắt làm khít).
  3. **P2-3 ([check_wp_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/scripts/check_wp_gate.py#L92)):** Toàn repo chỉ còn đúng 1 cảnh báo advisory `SUBPROCESS_UTF8` tại dòng 92 của `scripts/check_wp_gate.py` (ngoài phạm vi V2-19, được giữ nguyên đúng quy định).

## 3. Probe phản ví dụ độc lập ([test_audit_v219.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V219/tests/test_audit_v219.py), 59/59 passed)

1. **`AUDIT_V214` P2-1/2/3 & fix `test_audit_a1121_22::test_preview_cleanup_and_no_promotion`:**
   - `validate_package`: từ chối `requested_fraction != 0.975` (`0.95`, `0.9750000001`, `0.9749999999`, `"0.975"`, `True`, thiếu khóa, hoặc `decimation` không phải `dict`); từ chối `reach_mm` lệch `±1e-6` mm so với `offset_mm + 0.005` trên cả 3 mức `offset_mm` (`0.0`, `0.2`, `0.4`) trong khi nhận sai số `1e-12` mm; từ chối `md["hugging"]` không phải `dict`, thiếu `rms_gap_mm`/`initial_rms_gap_mm`, hoặc `hugging_parameters` sai kiểu/thiếu khóa; giữ từ chối các sai lệch RMS (`nan`, `inf`, âm, `bool`, chuỗi), `target_gap_mm != offset_mm`, và `approval_implied=True` / `review_status="approved"` / `requires_doctor_confirmation=False`.
   - Đổi ca qua tham chiếu `_option_bundle`: ngay cả khi ép `id()` trả hằng số trùng (`0xDEADBEEF`), đổi sang `demo_bundle` mới vẫn reset sạch tùy chọn về mặc định (tắt `decimate_check`/`hugging_check`, `margins=0`, `advanced.collapsed=True`), còn refresh trên cùng đối tượng vẫn giữ nguyên tùy chọn.
   - `_on_preview()` và `start_package()` đều gọi `_place.setPlaceModeEnabled(False)` **trước** khi kiểm tra `_preview_key()` / `require_export()`.
   - Tương thích preview chỉ có hình: khi `decimate_check` và `hugging_check` đều TẮT, kết quả không có `result.metadata` vẫn giữ `preview_node` và `last_preview` (không xóa node); khi bật `decimate_check` hoặc `hugging_check`, thiếu `metadata` vẫn chặn fail-closed với `"Thiếu thông tin xử lý"`.
2. **`AUDIT_V215` P2-1/2 (`clinic_case_import.py`):**
   - `PYTHONPATH` con loại bỏ mọi thành phần rỗng (thử với `""`, `":"`, `"::/tmp/alpha::/tmp/beta:"`, và biến môi trường chưa đặt), đặt `PYTHONUTF8=1` chỉ cho tiến trình con và giữ nguyên `PYTHONPATH`/`PYTHONUTF8`/`LANG`/`LC_ALL` của tiến trình cha.
   - Tiến trình con sinh `> 1,2 MiB` `stderr` chứa đường dẫn giả bệnh nhân (`Nguyen_Van_A_patient_secret_2026.dcm`, `/secret/phi/dir`) và byte không hợp lệ UTF-8 (`\xff\xfe`) cùng từ khóa lỗi vắt ngang ranh giới 4096 byte: `_segmentator_diagnostic` xả sạch theo khối `<= 4096` byte (>250 lần đọc), không treo pipe cả khi thất bại lẫn khi hủy giữa chừng (`SegmentationCancelled`), chỉ báo mã thoát cố định và nhóm lỗi (`OOM`, `thư viện`, `Kiểm tra môi trường`), **không** lộ tên tệp/PHI trong exception hay stdout/stderr.
3. **`AUDIT_V218` P2-1/2 (`check_windows_readiness.py` & nhãn kép 3 script Slicer):**
   - `check_windows_readiness.main(["--json"])` trên toàn repo (`>= 200` tệp) ghi nhận `<= 1` cảnh báo (chỉ tại `scripts/check_wp_gate.py`, `SUBPROCESS_UTF8`), 0 `HARDCODED_PATH`, 0 `POSIX_FORK`, 0 `POSIX_SIGNAL`, 0 `SCAN_ERROR`.
   - So sánh AST `b3a5f13` vs `HEAD` xác nhận giữ nguyên `99/99` nút `assert`/`raise`/`need` (`slicer_session_check.py`: `(1, 2, 39, 42)`, `slicer_implant_edit_check.py`: `(0, 2, 40, 42)`, `slicer_real_sample_check.py`: `(0, 15, 0, 15)`). Probe thực thi `slicer_real_sample_check.main()` chấp nhận đúng 2 nhãn `{"Nạp ca đã chọn", "Nạp ca mẫu đã chọn"}` và từ chối nhãn khác (`"Nạp ca"`, `"Nạp ca khác"`).

## 4. Kiểm chứng thực thi bắt buộc

- **Pytest (`.venv`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-q -n 1`, không chạy full suite):**
  - `tests/test_audit_v219.py` riêng lẻ: **59 passed in 4.11s**.
  - Tổ hợp 9 tệp (`tests/test_audit_v219.py`, `tests/test_v2_19_hardening.py`, `tests/test_audit_a1121_22.py`, `tests/test_audit_v214.py`, `tests/test_audit_v215.py`, `tests/test_audit_v218.py`, `tests/test_v2_18_scripts_regression.py`, `slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py`, `slicer/ImplantVN/tests/test_v2_15_clinic_import.py`): **169 passed in 35.68s**.
- **`Slicer 5.8.1` Qt/MRML thật (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, 0 traceback):**
  - `scripts/slicer_session_check.py`: exit `0` — `[SESSION] edit: platform (0.0, 0.0, -21.0) -> (1.5, -0.75, -20.75); windows=1; implant v2`, `saved r46.ivnsess.json (13233 bytes)`, `undo x2`, `redo x2`, `open ... scene-center err=0.000 mm`, `[SESSION] PASS`.
  - `scripts/slicer_implant_edit_check.py`: exit `0` — `baseline verdict=PASS clearance_canal_eff=3.970`, `+2mm toward canal: verdict=FAIL clearance_canal_eff=1.970 (delta -2.000)`, `approve blocked on FAIL: ok`, `gizmo drag moved platform by 2.700 mm`, `diameter 3.0->4.0; width 3.00->4.00; verdict=UNKNOWN`, `undo + restore AI: back to baseline, state=draft_ai v6`, `approved step reopened by edit: ok`, `[EDIT] PASS`.
  - `scripts/slicer_real_sample_check.py`: exit `0` — `real_lower` (`(550, 550, 450)`, FDI 47, `DA DUYET 3/9 buoc: [1, 2, 3]`, bước 4–9 khóa đúng) & `real_upper` (`(394, 394, 262)`, FDI 25, `DA DUYET 3/9 buoc: [1, 2, 3]`, bước 4–9 khóa đúng), `[REAL] PASS`.
  - `scripts/slicer_l5_widgets_check.py`: exit `0` (`4m45s`) — `real_lower` & `real_upper` PASS (`M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03`, `M7-04` `11.095` / `14.582 mm3`, `M6-03 preview` `0.38 mm`, `M6-03 export` `0.23 mm`).
  - `scripts/slicer_chairside_check.py`: exit `0` (`7m52s`) — `width=350`, `real_lower` (`four` 6 clicks 118.09s, `nine-demo` 7 clicks 119.37s, `audit` 2 clicks 22.66s) + `real_upper` (`four` 6 clicks 76.48s, `nine-demo` 7 clicks 76.43s, `audit` 2 clicks 8.40s) + `[V2-UX] scene close PASS`.
- **Portability, Windows Readiness & WP Gate:**
  - `scripts/check_windows_readiness.py`: `Windows readiness: 215 files, 1 findings (advisory)` (`scripts/check_wp_gate.py:92`).
  - `scripts/check_portability.py` (mặc định & `ivn slicer scripts/`): `OK: 0 portability violations found.`
  - `scripts/check_wp_gate.py --wp AUDIT-V219 --base team/V2-19`: `OK: WP AUDIT-V219 passed anti-shortcut & anti-overfit gate.`

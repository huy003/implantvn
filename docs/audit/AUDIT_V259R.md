VERDICT: PASS

# AUDIT-V259R · Wave 7 Surgical Re-Audit of `V2-59` (`849b41f..a4c53d1`)

Kiểm toán đối kháng vòng 2 (`Carbon High`, độc lập với builder) trên nhánh `team/AUDIT-V259R` tại commit `a4c53d1` (diff gọn `849b41f..a4c53d1`: 11 tệp, `+926/-112`; toàn nhánh `main...a4c53d1`: 25 tệp), đối chiếu trực tiếp **3 P1 + 3 P2** của [`AUDIT_V259.md`](AUDIT_V259.md). **P0 = 0 · P1 = 0 · P2 = 0 · P3 = 2** (ghi nhận nhỏ, không chặn merge). Đủ điều kiện merge `V2-59` vào `main`.

## Đối chiếu 6 phản ví dụ vòng 1 (`AUDIT_V259.md`)

1. **P1-1 (`WIN-2` · `_resolve_venv_python`) — ĐÃ ĐÓNG:** [seg_runner.py:590–699](../../ivn/seg_runner.py#L590) bắt buộc `exe.is_absolute()`, duyệt `_has_symlink_in_chain` trên toàn chuỗi thư mục cha của cả `exe` lẫn `candidate`, chặn NTFS junction `0xA0000003`/`os.path.isjunction` ở `venv\Scripts`, chặn symlink/reparse `0xA000000C` ở lá `python.exe` trên Windows, và trên POSIX chỉ chấp nhận lá symlink khi `resolve(strict=True)` là tệp thường có quyền thực thi khớp `^python(?:3(?:\.\d+)?)?$` (vẫn trả đường dẫn chưa resolve để giữ `pyvenv.cfg`). Chạy lại cả 4 hướng tấn công + vòng lặp symlink trên `.venv` 3.14.6 và `PythonSlicer` 3.9.10: `0` mã lạ thực thi; đối chứng venv Windows sạch và venv POSIX symlink chuẩn tới `python3.11` đều qua (`probe_venv_cuda_available=True`).
2. **P1-2 (`WIN-2` + `WIN-7` · `_drain_stream` & marker) — ĐÃ ĐÓNG:**
   - [seg_runner.py:702–757,1755–1762](../../ivn/seg_runner.py#L702) giữ đầu `16 KiB` + đuôi vòng `64 KiB` và ghép `stderr_text + "\n" + stdout_text` cho `_failure_type` kèm `keep_tail=True`. Subprocess thật xả `~60 KiB` `tqdm` trên `stderr` trước `torch.cuda.OutOfMemoryError`, cũng như `UserWarning` ở `stderr` + `>60 KiB` log + OOM ở `stdout`, đều lùi sang `cpu` đúng 1 lần (`devices=['cuda', 'cpu']`, `cuda_oom_fallback=True`).
   - [clinic_preflight.py:104–166,284–294](../../scripts/clinic_preflight.py#L104) bắt trực tiếp dòng `IVN_PREFLIGHT ` trên luồng `bytes` theo từng dòng hoàn chỉnh. Slicer giả xả `>120 KiB` trước marker **và** `>80 KiB` sau marker (tổng `>200 KiB`, marker nằm giữa stream kèm `\r\n`) vẫn trích trọn JSON payload.
3. **P1-3 (`PHI-1` + `WIN-5` · Chống lộ tên bệnh nhân & khóa tệp PDF) — ĐÃ ĐÓNG:**
   - [seg_runner.py:168–176,310–331](../../ivn/seg_runner.py#L168): cả 5/5 mẫu đường dẫn không ngoặc có khoảng trắng `"BN Nguyễn Văn A - 1980"` (Windows `C:\...`, POSIX `/Users/...`, UNC `\\CLINIC-NAS\...`, tên tệp có khoảng trắng, tương đối `..\...`) đều bị che sạch (`0/5` rò), giữ nguyên thông số kỹ thuật (`128/64`, `4 GiB`).
   - [shell_logic.py:275–309](../../slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py#L275): `_render_draft_pdf` dùng `staged = work / "draft.pdf"` + `atomic_replace_with_retry` (thử lại thành công sau lỗi `WinError 32` tạm thời; khi lỗi cố định sau 5 lần chỉ báo mã lỗi hệ thống, `0` rò đường dẫn).
   - [report_pdf.py:1636–1674,1907–1973](../../ivn/report_pdf.py#L1636) & [real_sample.py:311–326](../../slicer/ImplantVN/ImplantVNLib/logic/real_sample.py#L311): đưa `is_dir()`, `mkdir`, `mkstemp(prefix=".ivn_pdf_")` vào trong `try:`, bỏ `target.name` và `{root}`/`{exc}` khỏi thông báo lỗi (`0` rò trên cả nhánh Matplotlib lẫn pure-Python và khi sai SHA-256/hỏng `manifest.json`).
4. **P2-1 (`WIN-3` · Cây tiến trình 3 tầng khi `python-real` treo) — ĐÃ ĐÓNG:** [clinic_case_import.py:209–234](../../slicer/ImplantVN/ImplantVNLib/logic/clinic_case_import.py#L209) truyền `IVN_IN_ISOLATED_PGROUP=1` với ngưỡng hủy `0.8s`; [seg_runner.py:854–905](../../ivn/seg_runner.py#L854) giữ `nnUNetv2_predict` cùng `PGID_1` (hủy thường quét `_list_posix_descendants`, còn khi `python-real` treo + cháu `SIG_IGN` thì `os.killpg` giết sạch cả 3 tầng, `0` tiến trình mồ côi). [chairside_panel.py:506–511](../../slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py#L506) tăng wait của `aboutToQuit`/`dispose()` lên `2.5s > 0.8s`.
5. **P2-2 (`WIN-5` · Rollback `_write_cache_atomic`) — ĐÃ ĐÓNG:** [seg_runner.py:1968–1997](../../ivn/seg_runner.py#L1968) sao lưu `.bak` / xóa sạch `npz_path` khi bước thay `meta_path` lỗi (kiểm cả ghi mới lẫn ghi đè cache cũ: `0` tệp `.npz`/`.tmp`/`.bak` mồ côi, lần chạy kế tiếp thành công và hit cache).
6. **P2-3 (`WIN-1/7` · Đồng bộ smoke bundle & launcher) — ĐÃ ĐÓNG:** [windows_smoke_bundle.py:84–90,145–151,186](../../scripts/windows_smoke_bundle.py#L84) nâng timeout lên `330s > 300s` và lọc whitelist `seg_device`, `probe_status`, `slicer_timed_out`; [launcher.py:68–76](../../slicer/ImplantVN/ImplantVNLib/logic/launcher.py#L68) gỡ không phân biệt hoa thường `PYTHONHOME`/`PYTHONPATH`/`PYTHONNOUSERSITE`/`VIRTUAL_ENV`/`PYTHONOPTIMIZE`/`PYTHONSTARTUP`.

## Ghi nhận P3 (không chặn nghiệm thu)

- **P3-1 (POSIX Python 3.9 symlink loop):** Trên Python 3.9 (`PythonSlicer`), `Path.resolve(strict=True)` ở [seg_runner.py:664](../../ivn/seg_runner.py#L664) ném `RuntimeError` thay vì `OSError` nếu lá `venv/bin/python` trên POSIX tự trỏ vòng lặp (không ảnh hưởng Windows vì Windows cấm symlink lá trước khi gọi `resolve()`, `0` mã thực thi, UI/preflight đã bọc `Exception`). Có thể gộp thêm `RuntimeError` vào `except (OSError, ValueError):` ở đợt dọn sau.
- **P3-2 (Đường dẫn không ngoặc chứa `)` hoặc `,` giữa chừng):** `_UNQUOTED_ABS_PATH_RE` dừng ở ký tự đóng ngoặc/dấu phẩy nếu chuỗi lỗi tự chế không đặt đường dẫn trong dấu nháy; thực tế `OSError` chuẩn của Python luôn bọc `'...'` (đã che trọn bởi `_QUOTED_ABS_PATH_RE`) và luồng ca phòng khám không bao giờ in `stderr` thô ra UI.

## Bằng chứng kiểm chứng độc lập & Phạm vi

- **Phạm vi & hợp nhất:** Không chạm `G1–G3`, `ivn/frames.py`, `ivn/geom/`, `ivn/review.py`, `ivn/report_guard.py`, `config/`, `tests/contracts/`. `git merge-tree --write-tree main HEAD` sạch (`37c458a6c2f72925d295f4bc83b2c0432cf9aa78`, rc `0`).
- **Thực thi qua `resource_guard.py` (1 luồng, không mở Slicer GUI):**
  - `ivn.__file__` xác nhận trỏ đúng `.../AUDIT-V259R/ivn/__init__.py` trên cả `.venv` `3.14.6` và `PythonSlicer` `3.9.10`.
  - `AST_39_OK 23`; 8 bộ `pytest` đích: **`251 passed in 40.60s`**; `check_portability.py`: `0 violations`; `check_windows_readiness.py`: `265 files, 0 findings`; `check_wp_gate.py --wp V2-59 --base main`: `OK`.

```text
AUDIT_V259R_PROBE_OK (.venv 3.14.6 & PythonSlicer 3.9.10) | ivn=.../AUDIT-V259R/ivn/__init__.py | AST_39_OK 23
P1_1: ntfs_junction=False isjunction=False win_leaf_sym=False evil_exec=False sym_parent=False rel_hijack=False legit_ok=True
P1_2: tqdm_60kb=['cuda','cpu'] warn_stderr_oom_stdout=['cuda','cpu'] fallback=True preflight_200kb_midstream=True
P1_3: stderr_5_unquoted_leaks=0 qt_draft_retry=4 pdf_leaks=0 bundle_hash_leak=False
P2_1: stuck_pyreal_3_levels_dead=True dispose_waits=[2.5,2.5] | P2_2: fresh_&_overwrite_rollback=True | P2_3: timeout=330>300
REAL_CASES (PythonSlicer 3.9.10): real_lower (450,550,550) & real_upper (262,394,394) -> 5 masks draft_ai, can_export=False
GATES: pytest 251 passed (40.60s) | portability 0 | win_readiness 0/265 | wp_gate V2-59 OK | merge-tree 37c458a6c2
```

- **Đối chiếu BSR/OSS & mức kiểm chứng:** Khớp trạng thái `CANCELED`/`NOT_ENOUGH_MEMORY` + dò thiết bị (`BlueSkyPlan.exe!0x140d77720`, `0x140d7c570` trong `K8_segmentation_dossier.md`) và luồng dừng/kiểm thiết bị `SlicerDentalSegmentator` (`SegmentationWidget.py:241–311`). Kiểm chứng ở mức **synthetic + 2 ca mẫu BlueSky `real_lower`/`real_upper` chạy bằng `PythonSlicer` 3.9.10 headless**; **chưa chạy trên máy trạm Windows RTX 4070 thật** và **chưa nghiệm thu lâm sàng**.

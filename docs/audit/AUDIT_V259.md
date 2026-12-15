VERDICT: FAIL

# AUDIT-V259 · Wave 7 · Windows RTX 4070 Hardening (`WIN-1..5`, `PHI-1`, `WIN-7`)

Kiểm toán đối kháng độc lập (khác họ model với builder `Neon Extra`) trên commit `afbac03` nhánh `team/AUDIT-V259` ngày 16/12/2026, đối chiếu báo cáo Opus 5.5 (`WIN-1..WIN-5`, `PHI-1`, `WIN-7`). **P0 = 0 · P1 = 3 · P2 = 3**. Đề nghị giữ `V2-59` để vá 3 lỗi P1 trước khi merge.

## P1 · Chặn nghiệm thu

1. **`WIN-2` · `_resolve_venv_python` không chặn symlink, NTFS junction và đường dẫn tương đối → `probe_venv_cuda_available` thực thi mã lạ.** [seg_runner.py:548–594,776–810](../../ivn/seg_runner.py#L548) chỉ gọi `candidate.is_file()` (tự đi theo liên kết) và không bắt buộc đường dẫn tuyệt đối, trái với bộ lọc `_has_symlink_in_chain` ở [real_segmentation.py:120–163](../../slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L120). Ngay cả sau khi `_segmentator_paths` duyệt sạch `nnUNetv2_predict`, `resolve_device("auto", executable_path=...)` vẫn bị vượt qua ở cả 4 hướng trên `.venv` 3.14.6 và `PythonSlicer` 3.9.10:
   - Windows có `venv\bin\nnUNetv2_predict.exe` sạch nhưng `venv\Scripts` là NTFS junction `0xA0000003` (không cần quyền Admin) → đi qua `parent.parent / "Scripts" / "python.exe"` (`ntfs_junction_accepted=True`).
   - Windows có `venv\Scripts\nnUNetv2_predict.exe` thật nhưng `venv\Scripts\python.exe` là symlink trỏ tệp ngoài → chấp nhận (`win_leaf_symlink_accepted=True`), dù `venv` Windows chuẩn luôn tạo `python.exe` là tệp PE thật.
   - POSIX có `venv/bin/python -> evil_not_python.sh` (đích không phải `python*`) hoặc `venv/bin` là symlink → **thực thi ngay tệp lạ trên đĩa** (`evil_target_executed=True`, `sym_parent_accepted=True`).
   - Đường dẫn tương đối `executable_path="sub/nnUNetv2_predict"` → chạy `./sub/python` trong `cwd` (`cwd_relative_hijack_executed=True`).
   - *Hướng vá:* bắt buộc `exe.is_absolute()`, kiểm chuỗi cha không có symlink/reparse tag (`0xA0000003`, `0xA000000C`, `isjunction`); trên Windows cấm symlink ở lá `python.exe`, trên POSIX nếu lá là symlink thì `resolve()` phải là tệp thực thi khớp `_PYTHON_STEM_RE`.

2. **`WIN-2` + `WIN-7` · `_drain_stream` chỉ giữ phần đầu (32 KiB / 64 KiB) và vứt phần đuôi, làm gãy lùi CUDA OOM → CPU và làm `clinic_preflight` âm tính giả.**
   - [seg_runner.py:153,596–611,1554–1556](../../ivn/seg_runner.py#L596): `nnUNetv2_predict` ghi thanh tiến độ `tqdm` ra `stderr`, còn traceback `torch.cuda.OutOfMemoryError` nằm ở **cuối** `stderr`. Vì `_drain_stream` bỏ mọi byte sau `32768`, tiến trình con xả ~45 KiB tiến độ trước khi OOM bị phân loại thành `SegmentationError` thường và **không thử lại trên `cpu`** (`raised=SegmentationError, devices_tried=['cuda']`). Ngoài ra dòng 1554 `stderr_text or stdout_text` bỏ qua `stdout_text` khi `stderr` có 1 dòng `UserWarning`, cũng làm mất lùi CPU.
   - [clinic_preflight.py:104–118,236–242](../../scripts/clinic_preflight.py#L104): marker `IVN_PREFLIGHT {...}` luôn in ở cuối `stdout`. Khi Slicer xả ~75 KiB log khởi động trước marker, `_drain_stream(max_bytes=65536)` cắt mất marker và `_query_slicer` trả `{}` (`BLOCKED` giả).
   - *Hướng vá:* giữ buffer đầu + đuôi (deque vòng 64 KiB cuối) trong `_drain_stream`, ghép `stderr_text + "\n" + stdout_text` cho `_failure_type`, và bắt dòng `_MARKER` trực tiếp khi đọc stream ở `clinic_preflight`.

3. **`PHI-1` + `WIN-5` · Lộ tên thư mục bệnh nhân `"BN Nguyễn Văn A - 1980"` ở 4 đường lỗi sản xuất.**
   - *Stderr không ngoặc có khoảng trắng:* [seg_runner.py:158–163,297–305](../../ivn/seg_runner.py#L158) kết thúc regex bằng `[^\s...]+`, dừng ngay ở khoảng trắng đầu sau dấu `/` hoặc `\` cuối. Cả 4/4 mẫu (`C:\Cases\BN Nguyễn Văn A - 1980`, `/Users/clinic/BN Nguyễn Văn A - 1980`, `D:\Clinic\BN Nguyễn Văn A - 1980.nii.gz`, `...\scan of BN Nguyễn Văn A - 1980.nii.gz`) đều lọt `<redacted_path> Nguyễn Văn A - 1980` ra `SegmentationError` / [chairside_panel.py:502](../../slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py#L502).
   - *PDF nháp Qt trong Slicer:* [shell_logic.py:290](../../slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py#L290) (`_render_draft_pdf` khi có `qt.QPrinter`) vẫn gọi thẳng `staged.replace(target)` (**0 lần retry `WinError 32`**, `attempts=1`) và không khử đường dẫn, đẩy nguyên `.../BN Nguyễn Văn A - 1980/report_real_lower_DRAFT.pdf` ra [guide_export_panel.py:1105](../../slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L1105).
   - *`report_pdf.py` ngoài khối `try:`:* [report_pdf.py:1636–1642,1905,1935–1943](../../ivn/report_pdf.py#L1905) đặt `mkdir`/`mkstemp` trước `try:` nên `PermissionError` rò nguyên đường dẫn `.../BN Nguyễn Văn A - 1980/.report_tmp.pdf`; dòng 1905 in `'{target.name}'` làm lộ tên bệnh nhân khi `out_path` là thư mục bệnh nhân.
   - *Bundle lỗi hash:* [real_sample.py:314–324](../../slicer/ImplantVN/ImplantVNLib/logic/real_sample.py#L314) (`load_real_bundle` khi `arrays.npz`/`meta.json` sai SHA-256) vẫn chèn `{root}`, lộ `Bundle ca thật .../BN Nguyễn Văn A - 1980: thiếu hoặc sai sha256 ở arrays.npz`.

## P2 · Cần sửa

1. **`WIN-3` · Tiến trình cháu ở session thứ hai khi `python-real` treo:** [clinic_case_import.py:202,227–229](../../slicer/ImplantVN/ImplantVNLib/logic/clinic_case_import.py#L202) mở `python-real` với `start_new_session=True` (`PGID_1`), còn `seg_runner` mở tiếp `nnUNetv2_predict` ở `start_new_session=True` (`PGID_2`). Nếu `python-real` treo không đọc `stop_file`, `terminate_process_tree(proc)` trên POSIX chỉ giết `PGID_1`, để `PGID_2` sống (`nnunet_orphan_survived=True`). Ngoài ra `ChairsidePanel.dispose()` chờ `1.5s` ngang ngưỡng `1.5s` của `_run_segmentator` (nên tăng wait của `dispose` lên `>=2.2s` hoặc giảm ngưỡng kill của `_run_segmentator` xuống `0.8s`).
2. **`WIN-5` · Cache phân đoạn nửa chừng khóa cứng lần chạy sau:** [seg_runner.py:1763–1768](../../ivn/seg_runner.py#L1763) (`_write_cache_atomic`) không xóa/rollback `npz_path` khi `atomic_replace_with_retry(tmp_meta, meta_path)` thất bại, khiến lần gọi `run_segmentation` kế tiếp vấp `Incomplete segmentation cache ... npz_exists=True, meta_exists=False`.
3. **`WIN-1` / `WIN-7` · Đồng bộ helper:** [windows_smoke_bundle.py:137–155,179](../../scripts/windows_smoke_bundle.py#L179) vẫn bọc `clinic_preflight.py` với `timeout=150` (< `300s`) và chưa giữ `seg_device`/`probe_status`; [launcher.py:68–69](../../slicer/ImplantVN/ImplantVNLib/logic/launcher.py#L68) chưa gỡ `PYTHONNOUSERSITE` và key chữ thường `pythonhome` trên dict truyền vào.

## Bằng chứng độc lập & Hạng mục đạt

- **Phạm vi & cổng tĩnh:** `afbac03` sửa/thêm 21 tệp (`2125 insertions, 168 deletions`), không chạm `G1–G3`, `ivn/review.py`, `config/`, `tests/contracts/`. `git merge-tree --write-tree main HEAD` sạch (`64be59c9a3383811f224e430244a647212e04b63`, rc 0). Mọi lệnh chạy qua `resource_guard.py --kind python --wait` với giới hạn 1 luồng; `ivn.__file__` xác nhận trỏ đúng `AUDIT-V259` trên cả `.venv` 3.14.6 và `PythonSlicer` 3.9.10. `AST_39_OK 20`; 7 bộ pytest đích đạt `378 passed in 17.99s`; `check_portability.py` `0 violations`; `check_windows_readiness.py` `265 files, 0 findings`; `check_wp_gate.py --wp V2-59 --base main` `OK`.
- **Các mục đạt:** `WIN-1` `build_subprocess_env` & `probe_venv_cuda_available` gỡ sạch `PYTHONHOME`/`pythonhome`/`PYTHONPATH`/`PYTHONNOUSERSITE` không làm bẩn `os.environ`, `BatBadBut` giữ nguyên; `WIN-2` mặc định `IVN_SEG_DEVICE=auto`, OOM ngắn lùi `cpu` đúng 1 lần (`cuda_oom_fallback=True`), `device="cuda"` và OOM kép fail-closed, `clinic_preflight._safe_fields` lọc whitelist `seg_device`; `WIN-3` `seg_runner` giết sạch cây 3 tầng `SIG_IGN` kèm xả `300 KiB` stdout/stderr (`cancel_dt=1.16–1.26s < 2s`, `0` PID sống sót), `win32` gọi `taskkill /T /F /PID`, `ChairsidePanel` dùng daemon thread + ngắt `aboutToQuit`; `WIN-4` cả 6 loader đọc UTF-8 BOM và ghi không BOM; `WIN-5` `save_segmentation` retry `WinError 5/32` và rollback nguyên vẹn SHA-256 (`0` tệp `.bak`/`.tmp`); `WIN-7` timeout giết cây Slicer và báo `probe_status="timeout"`.

```text
RUNTIME=3.14.6 & 3.9.10 IVN_FILE=.../AUDIT-V259/ivn/__init__.py | AST_39_OK 20 | pytest 378 passed
WIN2_SYMLINK_PROBE: sym_parent_accepted=True evil_target_executed=True ntfs_junction_accepted=True win_leaf_symlink_accepted=True cwd_relative_hijack_executed=True
WIN2_OOM_AFTER_40KB_STDERR: raised=SegmentationError devices_tried=['cuda']
WIN3_SEG_RUNNER_TREE: cancel_dt=1.16s all_dead_cancel=True all_dead_timeout=True | WIN3_CLINIC_STUCK_PYREAL: nnunet_orphan_survived=True
WIN4_ALL_6_LOADERS_AND_WRITES=OK | WIN5_SAVE_SEG_ROLLBACK=OK (0 .bak/.tmp) | WIN5_CACHE_STEP2_FAIL_BRICKS_NEXT_RUN=True
PHI1_STDERR_UNQUOTED_SPACE_LEAKS=4/4 | PHI1_PDF_LEAKS=4 | PHI1_LOAD_REAL_BUNDLE_HASH_LEAK=True | WIN7_NOISY_STDOUT_75KB_QUERY_RESULT={}
REAL_CASE_OK real_lower (450, 550, 550) & real_upper (262, 394, 394): 5 masks draft_ai, can_export=False
```

- **Đối chiếu BSR/OSS & mức kiểm chứng:** Khớp phân loại `CANCELED`/`NOT_ENOUGH_MEMORY` (`BlueSkyPlan.exe!0x140d77720`, `K8_segmentation_dossier.md`) và luồng dừng/kiểm thiết bị trong `SlicerDentalSegmentator` (`SegmentationWidget.py:241–311`). Kiểm chứng ở mức **synthetic + 2 ca mẫu `real_lower`/`real_upper` bằng `PythonSlicer` 3.9.10 headless** (không mở Slicer GUI); **chưa chạy trên máy trạm Windows RTX 4070 thật** và **chưa nghiệm thu lâm sàng**.

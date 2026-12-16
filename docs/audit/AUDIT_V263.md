VERDICT: PASS — 0 P0 · 0 P1 · 3 P2 · 4 P3
# AUDIT V2-63 — Windows UTF-8 / RTX 4070 bootstrap / DIBIX Studio launchers

Auditor: Claude Sonnet 5.5 High (khác hãng với Gemini 4 Neon Extra). Đối tượng: `git diff main..b314bc7` (14 tệp, +1076/−43), nhánh `team/AUDIT-V263`. Không sửa `ivn/ slicer/ tests/ scripts/`.
Mức kiểm chứng: **synthetic + macOS thật**. Batch/PowerShell/taskkill **chưa chạy trên Windows thật** (đọc tĩnh + kiểm ASCII/CRLF); chưa mở Slicer GUI (đúng quy định).

## Kết quả chạy độc lập (tất cả qua `resource_guard.py --kind python --wait`)
| Lệnh | Kết quả |
|---|---|
| `env -i PATH=… windows_smoke_bundle.py --json --skip-preflight --skip-pytest` | exit 0, `utf8_mode=true, utf8_ok=true, overall_ok=true` (266 tệp, 0 finding) |
| `run_release_gate.py --quick --json` | exit 0, JSON hợp lệ `{"ok": true, 3 steps passed}` |
| pytest 8 tệp (`-n 1`: v2_63, v2_59, v2_55, v2_39, seg_runner, v2_26, v2_51, v2_38) | **257 passed**, 40.8 s |
| `AST_39_OK` (PythonSlicer 3.9.10) | `AST_39_OK 7` (6 tệp .py sửa + test mới) |
| `check_portability.py` / `check_windows_readiness.py ivn slicer scripts` | 0 violation / 266 tệp 0 finding |
| `check_wp_gate.py --repo "$PWD" --wp V2-63 --base main` | OK |
| `git merge-tree --write-tree main HEAD` | sạch, tree `b8cc63b` |

## Kiểm tra theo yêu cầu
- **`_ensure_utf8_mode()` (3 tệp):** không vòng lặp — probe thật với `LC_ALL=en_US.UTF-8` (không `PYTHONUTF8`): lần 1 `utf8_mode=0` → re-exec đúng 1 lần (`_IVN_UTF8_REEXEC=1`, `utf8_mode=1`, rc truyền ngược 0). Đường dẫn `/tmp/ivn audit v263 (Ca Nguyen, Van A)/probe reexec.py` + đối số `"arg with space"`, `"a&b"` giữ nguyên (list-argv, `shell=False`). Chỉ gọi dưới `__main__` → import từ pytest không re-exec; nhánh Slicer `--probe` của `clinic_preflight.py` nằm TRƯỚC re-exec nên không bị ảnh hưởng. Lưu ý: dưới `env -i` locale C, Python tự bật UTF-8 mode (PEP 540) nên smoke `utf8_mode=true` không chứng minh re-exec; re-exec đã được chứng minh riêng ở trên.
- **`--json` của `run_release_gate.py`:** cờ no-op (JSON vốn là mặc định) — chấp nhận; `ok = bool(results) and …` sửa đúng trường hợp rỗng.
- **`Launch_*.bat`:** `chcp 65001 >nul`, `DisableDelayedExpansion`, mọi biến bọc `"…"`; lỗi chỉ in mã thoát, `>nul 2>nul`, không in đường dẫn/ca → không rò PHI. `Slicer.exe` gọi trực tiếp (không qua `.cmd`) nên không dính BatBadBut. `Launch_DIBIX_Studio.command`: mode `100755`, `#!/bin/zsh`, `"$@"`/biến bọc quote, `[[ -f && -x ]]` bỏ qua biến rỗng, exit code truyền đúng, stderr/stdout Slicer về `/dev/null`.
- **PowerShell:** 3 tệp `.ps1/.bat` 100% ASCII, không có `/Users/`, không `Invoke-Expression`/nối chuỗi lệnh; mọi lệnh native dùng `&` + mảng đối số. `-CheckOnly` không tạo thư mục/không cài gói (khối bootstrap bọc `if (-not $CheckOnly)`); `-PrintCommandsOnly` chỉ in. Kiểm `nnUNetv2_predict.exe` thật sự ưu tiên `.exe`, `.cmd/.bat` chỉ cảnh báo và FAIL; có kiểm reparse-point cho venv.
- **`sanitize_diagnostic_text`:** probe `Ca Nguyen, Van A (2026)` (Windows + POSIX, ngoặc kép/đơn/không quote, Unicode `Nguyễn Văn Á`) → toàn bộ đường dẫn bị che, không lộ phần sau dấu phẩy/ngoặc; ReDoS 100k ký tự 0.01 s; `a/b`, `1/2` giữ nguyên. `_resolve_taskkill_exe` ưu tiên `%SystemRoot%\System32\taskkill.exe` rồi `WINDIR` rồi `C:\Windows`, fallback `taskkill` (macOS trả `taskkill`, đúng).
- **`clinic_case_import`:** `mkdtemp` + `try/finally` + `_cleanup_dir_with_retry` (3 lần × 0.2 s rồi `ignore_errors`), `TMP/TEMP/TMPDIR` cô lập về `seg_tmp` trong cùng cây xoá; child bị `terminate_process_tree` trước khi `finally` chạy (cả đường `BaseException`).

## Phát hiện
- **P2-1 (fail-safe, mất chẩn đoán):** regex đường dẫn không quote bỏ dấu `,` `)` khỏi tập kết thúc → che luôn phần đuôi dòng: `Failed to read /Users/bs/Ca Nguyen, Van A (2026)/ct.nii.gz, retry later` → `Failed to read <redacted_path>`; `Loi: C:\Ca Tran (2026)\x.nii, OOM` mất `OOM`. Ưu tiên PHI nên chấp nhận; lý do OOM/ImportError vẫn lấy riêng từ `_segmentator_diagnostic`.
- **P2-2 (tồn tại từ trước, mở rộng sang tệp mới):** `-- %*` không quote trong `.bat` → ký tự `& | ^` trong đối số do người dùng gõ sẽ bị cmd diễn giải. Nguồn là người vận hành tại chỗ, không phải đầu vào từ xa; nên chuyển sang kiểm chặt `%~1`/danh sách cho phép.
- **P2-3:** `.bat`/`.ps1` lưu LF (`git ls-files --eol`: i/lf), repo không có `.gitattributes`; cmd.exe có lỗi `goto`/nhãn với LF-only trên một số bản dựng. Khuyến nghị `.gitattributes` `*.bat text eol=crlf`, `*.ps1 text eol=crlf`. `Launch_DIBIX_Studio.bat` trùng byte-by-byte (blob `2c6edcb`) với `Launch_ImplantVN.bat`.
- **P3-1:** thông báo `UTF-8=1, Slicer=detected` in cố định, không phản ánh trạng thái thực (chỉ mang tính nhãn).
- **P3-2:** `_ensure_utf8_mode` nhân bản 3 lần; rc âm (bị signal) thành `SystemExit(<0)`; Ctrl+C trong cha in traceback; không giữ cờ `-u/-W` của tiến trình cha; `python -c` không bao giờ vào đường này (an toàn vì chỉ chạy dưới `__main__`).
- **P3-3:** `setup_windows_nnunet_gpu.ps1 -CheckOnly` vẫn chạy `venv\python.exe -c "import torch…"` (thực thi mã trong venv, có thể ghi `.pyc`) — "read-only" theo nghĩa không tạo/cài đặt; nên ghi rõ trong tiêu đề.
- **P3-4:** `taskkill` fallback tên trần và `SystemRoot` lấy từ môi trường (kẻ kiểm soát env đã đủ quyền); chưa xác nhận trên máy Windows.

## Kết luận
0 P0 · 0 P1: bản vá an toàn để merge vào `main` ở mức synthetic/macOS. Trước khi coi là xong cho máy trạm cần chạy thật `Launch_DIBIX_Studio.bat`, `setup_windows.ps1` (5.1) và `setup_windows_nnunet_gpu.ps1 -CheckOnly` trên Windows RTX 4070 và ghi nghiệm thu bác sĩ/chuyên gia.

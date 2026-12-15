VERDICT: PASS

# AUDIT-V255R · Wave 7 · V2-55

Codex8 kiểm lại [năm phát hiện vòng trước](AUDIT_V255.md) trên `team/AUDIT-V255R`, ngày 16/12/2026.
Diff `f83f8c1..15312f8` gồm 7 tệp, 315 dòng thêm và 58 dòng xóa. `git diff --check` sạch.
**Cả 3 P1 và 2 P2 đều đạt điều kiện kiểm lại của vòng trước. Không còn P0 hoặc P1 trong phạm vi này.**

## P1-1 · Bộ lọc batch

Hai module dùng cùng đối tượng `WINDOWS_CMD_METACHARS`. Ma trận gồm `(`, `)`, `(())`, `'`, `&|<>^%!"`, CR, LF, NUL.
Thử riêng bốn đuôi `".cMd."`, `".bat "`, `".Bat. "`, `".CMD.."` với đối số sạch. Kết quả dưới đây tính **trên mỗi runtime**.

| Đường gọi trên win32 và nt mô phỏng | Chặn ký tự | Chặn đuôi | Cho qua đối chứng |
|---|---:|---:|---:|
| `build_command` qua hai backend, bốn trường | 960/960 | 16/16 | 16/16 |
| `_run_subprocess_backend` qua hai backend, hai trường cấu hình | 480/480 | 16/16 | 16/16 |
| `_resolve_nnunet_predict` qua venv, PATH và IVN_NNUNET_PREDICT | 300/300 | 24/24 | 24/24 |

- Hai backend là `nnunet_cli` và `slicer_headless`. Cả hai nhận `executable_path`, `extra_args` và tự tạo đường dẫn vào/ra. Thử thêm `input_path`, `output_dir` trực tiếp ở `build_command`. Dùng `.cmd`, `.bat`, `.CMD`, `.Bat`. Riêng venv tự ghép tên với hai đuôi chữ thường.
- Mỗi hàng trong hai hàng đầu tính cả 32 trường hợp NUL bị chặn khi tạo cấu hình. Kiểm trực tiếp `validate_windows_batch_command` chặn 976/976 danh sách đối số. Không đầu vào bị cấm nào tới stub `subprocess.run`. Đối chứng tới stub với `shell=False`. Không chạy batch.
- Resolver dùng `Path` với kiểm tra tệp mô phỏng. Thử thêm bằng tệp rỗng thật trên macOS, chặn 32/32 tên batch có ký tự cấm, nhận 4/4 batch tiếng Việt và 2/2 `.exe` dưới `Program Files (x86)` kèm tiếng Việt.
- Lưu ý [test_v2_55 dòng 530](../../tests/test_v2_55_studio_shell_and_windows_hardening.py#L530). `str(SimpleNamespace(...))` bỏ qua `__str__` gán trên instance. Đặt `bad_char=""` vẫn bị từ chối ở cả hai đuôi, trong khi `PureWindowsPath` sạch được nhận. Nên dùng đối tượng đường dẫn có đối chứng sạch như phép kiểm độc lập trên.

## P1-2 · CLI độc lập

Với `env -i PATH="$PATH" /usr/bin/python3` (3.9.6), chạy `scripts/windows_smoke_bundle.py --json --skip-pytest --skip-preflight`, lặp lại với `-S` và chạy `-S scripts/windows_smoke_bundle.py --help`.
Lặp đủ ba lệnh qua symlink đổi tên trong thư mục tạm có chuỗi nhận diện, đặt thư mục đó làm cwd. **6/6 mã 0**, stderr rỗng, cả hai luồng không có đường dẫn repo/script, chuỗi nhận diện hay traceback. Cả 4 JSON đều có `overall_ok=true` và `static_gates=PASS`.

## P1-3 · Tên Win32 và Python 3.9

Đối chiếu AST và nơi gọi cả 7 lệnh `mkdir` tại dòng 406, 411, 419, 510, 558, 706, 855. `ntpath.isreserved` và kiểm dấu phân cách cho 0 vi phạm, gồm 8 token × 2 đuôi. Các ký tự Win32 cấm chỉ xuất hiện trong phép thử không tạo thư mục.
Chạy nguyên hàm `fake_lstat` dòng 478 lấy từ AST trên PythonSlicer 3.9.10. `st_mode` khớp, nhận tệp sạch rồi từ chối junction giả `0xA0000003` trên cả win32 và nt.

## P2-1 · Gỡ listener

Khởi tạo `ShellSession`, `ImplantVNShellView` và `StudioChrome` thật. Tắt dựng widget Qt, mô phỏng tín hiệu bằng bảng callback theo định danh. Giữ view, cửa sổ và nút sống qua 4 lượt gắn, đổi chế độ, gọi `dispose()` hai lần, bỏ tham chiếu và `gc.collect()`.
PythonSlicer nạp bundle và mask của `real_lower` và `real_upper` qua `IMPLANTVN_DEMO_BUNDLE_DIR`. Mỗi ca có 4/4 lượt đưa số listener (refresh, advanced.toggled) từ (1,1) lên (2,2) rồi về (1,1), giữ nguyên callback ban đầu. Phiên trống (0,0) → (1,1) → (0,0). Kiểm bằng `weakref` cho thấy **0/12 đối tượng StudioChrome còn sống**.

## P2-2 · Lỗi đọc seg_meta.json

Tính lại SHA-256 theo từng nội dung. UTF-8 sai, JSON cụt và tệp rỗng đều vào nhánh đọc JSON, 3/3 trả cùng `RealSampleError` trên mỗi runtime, không chứa thư mục hoặc chuỗi nhận diện. Kết luận áp dụng khi hash khớp như vòng trước. Nhánh sai hash tại [dòng 354](../../slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L354) vẫn chèn `{d}`.

## Bằng chứng và giới hạn

- `.venv` 3.14.6 và PythonSlicer 3.9.10 cùng nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V255R/ivn/__init__.py`. Pytest và PythonSlicer đều qua `resource_guard.py --kind python --wait`, UTF-8, giới hạn luồng 1 và VTK Sequential.
- `pytest -q -n 1` trên 6 tệp chỉ định (V2-55, V2-26, V2-51, seg_runner, V2 UX chairside, V2-43) cho `219 passed in 6.83s`. `AST_39_OK 8` trên 8 tệp Python của V2-55, gồm cả 6 tệp Python của bản vá.
- `check_portability.py` 0 vi phạm. `check_windows_readiness.py` 259 tệp, 0 phát hiện. `check_wp_gate.py --repo "$PWD" --wp V2-55 --base main` OK.
- `git merge-tree --write-tree main HEAD` trước commit báo cáo, `main 7018b33` và `HEAD 15312f8`, mã 0, cây `db3d9f3c34256e9421162776119e260693f43d57`.
- Chạy kỹ thuật trên macOS. Qt/MRML Slicer 5.8.1 có bằng chứng ở vòng trước. Vòng này không mở GUI, không chạy toàn bộ pytest, chưa kiểm Windows/NTFS thật hay nghiệm thu lâm sàng.

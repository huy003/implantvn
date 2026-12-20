# DIBIX Studio · Thử trên Windows x64

**Chỉ thử kỹ thuật, không dùng để điều trị.** Cần Python 3.10+ x64, 3D Slicer 5.8.1 và ít nhất 10 GiB trống. Không nhập dữ liệu bệnh nhân. Không gửi ảnh, hồ sơ hay đường dẫn máy qua chat.

## Từ ZIP đến ca đầu tiên

1. Đối chiếu `Get-FileHash .\handoff.zip` với SHA-256 nhận riêng từ người bàn giao. Giải nén vào thư mục mới, chỉ bạn có quyền ghi, tên thuần ASCII như `%LOCALAPPDATA%\DIBIX_Test`. Tránh OneDrive và đường dẫn có dấu. Đặt ZIP cạnh thư mục `DIBIX_Studio`, mở PowerShell trong `DIBIX_Studio`.
   ```powershell
   py -3 scripts\package_windows_handoff.py --verify-zip ..\handoff.zip
   ```
   Chỉ tiếp tục khi SHA-256 khớp và lệnh trên báo `OK`. Trong đúng thư mục `DIBIX_Studio` vừa giải nén, gỡ dấu tải xuống của Windows (Mark-of-the-Web, `Zone.Identifier`). Đặt `RemoteSigned` riêng cho phiên PowerShell này, giữ nguyên chính sách hệ thống. Chạy tiếp trong cùng cửa sổ.
   ```powershell
   Get-ChildItem -Recurse | Unblock-File
   Set-ExecutionPolicy -Scope Process RemoteSigned
   py -3 scripts\dibix_windows_package_check.py --json
   ```
   Dừng khi kiểm tra máy trả mã 2 trở lên. Mã 1 (`UNDER_SPEC`) cần kiểm tra RAM và ổ trống. ZIP thiếu tài liệu nghiên cứu dùng trong kiểm thử phát hành nên riêng demo dùng `-SkipTests` sau khi kiểm tra ZIP và máy. Tùy chọn này bỏ kiểm thử tự động. Bản clone đầy đủ chạy `.\scripts\setup_windows.ps1 -Launch`.
2. **CPU 16 GB** chạy `.\scripts\setup_windows.ps1 -SkipTests -Launch`. Lệnh cài gói Python qua pip và dựng hai phantom tại máy. Thiếu trình biên dịch thì dùng VTK/Python. Dừng nếu DLL lỗi xác minh.
   - Bản mới dùng 6 hàm `ivn_bvh`: phải dựng lại DLL sạch trên Windows và không dùng lại `NATIVE_DLL_MANIFEST.json` 3 hàm cũ.
3. **NVIDIA RTX** chép trọng số DentalSegmentator ngoại tuyến vào `%USERPROFILE%\ImplantVN_seg\nnUNet_results\Dataset112_DentalSegmentator_v100\nnUNetTrainer__nnUNetPlans__3d_fullres`, gồm `plans.json`, `dataset.json`, `fold_0\checkpoint_final.pth`. Chạy `.\scripts\setup_windows.ps1 -InstallGPU -SkipTests -Launch` để cài PyTorch CUDA và nnU-Net.
4. Gặp `Slicer=not_found` thì đặt `$env:IMPLANTVN_SLICER_EXE` trỏ tới `Slicer.exe` và chạy lại. Mở lại bằng `.\scripts\Launch_DIBIX_Studio.bat --mode demo`. Từ màn hình chào mừng, lần lượt chọn **R46** (`r46`, hàm dưới) và **R16** (`r16`, hàm trên). Xoay 3D, đổi lát cắt, xem cảnh báo, lưu và mở lại. Không cần bộ dữ liệu ngoài.
5. **Chỉ dùng nội bộ** chép hai mẫu ẩn danh `real_lower` và `real_upper` ra ngoài Git. Đặt `$env:IMPLANTVN_DEMO_BUNDLE_DIR` trỏ tới thư mục cha của chúng trước khi mở lại. Không đưa mẫu vào ZIP.

## Phiếu kiểm · 7/12 đã kiểm kỹ thuật trên Mac, 5/12 chờ thực địa

Ghi đạt, lỗi hoặc chưa thử cho từng dòng trên Windows. Cột cuối dẫn tới tệp trong kho nguồn đầy đủ. Các tên `AUDIT_*` nằm trong `docs/audit/`.

| # | Thao tác | Bằng chứng hiện có |
|---|---|---|
| 1 | Nhập CBCT + IOS | Mac · `AUDIT_S3_DOD1_CLINIC_INTAKE_HARDENING.md` |
| 2 | Chạy AI nnU-Net trên RTX thật | Chờ · `AUDIT_S3_AI_3_WIN_RTX_VERIFY.md` |
| 3 | Khớp CBCT–IOS | Mac · `AUDIT_S3_PERF_21_AUTOREG_AND_NATIVE_BUILD.md` |
| 4 | Đặt trụ đơn, đa trụ, All-on-X | Mac · `tests/test_s2_1_multi_implant_allonx_ui.py` |
| 5 | Dựng máng phẫu thuật | Mac · `AUDIT_S3_DOD5_STACKABLE_GUIDE_CAD.md` |
| 6 | Kiểm tra an toàn và xuất STL/PDF | Mac · `tests/test_s2_2_guide_export_qc_ui.py`, `tests/test_v2_41_report_drill_pdf.py` |
| 7 | Lưu và mở lại ca | Mac · `tests/test_s2_3_dashboard_and_session_roundtrip.py` |
| 8 | Bác sĩ ký duyệt catalog và kit hãng thật T24 | Chờ · `AUDIT_CLUSTER_D_S3_CAT_1_3_CATALOG_T24.md` |
| 9 | Kiểm tra độ ổn định 3D | macOS Slicer 5.8.1 `live_run17`, cần thử lại trên Windows · `AUDIT_S3_UX_12_PERFECT_CHAIRSIDE_POLISH.md` |
| 10 | Cài và chạy bản độc lập trên Windows thật | Chờ · `AUDIT_CLUSTER_B_S3_PKG_1_2_WIN_INSTALLER.md` |
| 11 | Đối chiếu cùng ca với Blue Sky Plan | Chờ · `AUDIT_S3_BENCH_1_BSR_BENCHMARK_KIT.md` |
| 12 | In 3D và đo độ khít trên mẫu hàm thật | Chờ · `docs/qa/BSR_BENCHMARK_AND_3DPRINT_PROTOCOL.md` |

Gói mã nguồn này dùng Slicer. Chạy demo thành công chưa nghiệm thu mục 10 hay xác nhận lâm sàng.

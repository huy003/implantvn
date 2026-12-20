# Ca trực 24 giờ · Đối chiếu DIBIX và Blue Sky Plan

**0–2 giờ · Chuẩn bị.** Giữ toàn bộ AI Agent và tài khoản AI trên Mac. Tuyệt đối không đăng nhập AI trên máy Windows RTX thuê. Máy thuê chỉ chạy Slicer, công cụ đo DIBIX, RTX và Blue Sky Plan. Làm theo `docs/RUNBOOK_WINDOWS_FRIEND_TEST_VI.md`. Chỉ dùng mẫu kỹ thuật ẩn danh được phép dùng tại chỗ, không dùng hồ sơ bệnh nhân. Nếu chưa được phép chuyển mẫu, chỉ thử phantom và ghi mục 11 còn chờ.

## 2–12 giờ · Vai 1 “Bác sĩ”

Mở PowerShell tại gốc DIBIX. Tạo thư mục riêng ngoài Git cho từng lượt, đổi `lower01` thành `upper01` khi chuyển hàm. Khi đã đặt `IMPLANTVN_DEMO_BUNDLE_DIR` cho cả hai mẫu, chạy kiểm tra giao diện và đo thời gian xử lý nền một lần.

```powershell
$py = ".\.venv\Scripts\python.exe"
$out = Join-Path $env:LOCALAPPDATA "DIBIX_QA\lower01"
$cap = "scripts\bsr_windows_capture.py"
& $py $cap init --out-dir $out --case-label BENCH-LOWER-01
& $py scripts\doctor_qa_e2e.py --out "$out\ui"
& $py scripts\bench_dibix_implant_dod11.py --out-dir "$out\baseline"
& $py $cap step --out-dir $out --step 01 --start
& $py $cap step --out-dir $out --step 01 --stop --screenshot "$out\clean.png" --notes manual
```

- Tự đăng nhập Blue Sky Plan Premium và tự xử lý CAPTCHA. Mở cùng CBCT và IOS, kiểm tra bên, đơn vị mm và ba mốc bất đối xứng trong `CBCT_LPS`. Thống nhất điểm đầu/cuối của từng bước `01` đến `09` trên hai phần mềm. Chạy hai lệnh cuối trước và sau từng bước BSR, thay số bước và ảnh. Có thể dùng `--elapsed-s` với số giây đo tay.
- Ảnh là tùy chọn. Chỉ dùng PNG đã kiểm tra hoặc `--capture-screen` khi màn hình chính không còn thông tin riêng tư. Ở mức thu phóng 125–150%, kiểm tra ảnh có đủ bốn góc. Bộ lọc PNG giữ điểm ảnh, bảng màu, độ trong suốt và thông tin màu. Chữ hiển thị trên màn hình vẫn còn trong ảnh. **Ảnh BSR chỉ giữ cục bộ ngoài repo trên máy trạm cho người giám sát. Tuyệt đối không đưa vào ZIP handoff, Git, chat hay dịch vụ AI.**
- Ghi riêng `$out\dibix.csv` với hai cột `step,dibix_seconds` và cùng mã bước hai chữ số. Không thay thời gian thao tác bằng tổng thời gian thuật toán trong báo cáo nền. Trong `bsr_plan.json`, thay `"sites":[]` bằng đối tượng theo mã FDI, mỗi mục có `platform_lps`, `apex_lps` và `diameter_mm` đo được. Không khớp lại STL sau xuất.

## 12–18 giờ · Vai 2 “Nhân viên Giám sát”

Đặt `$dibix_stl`, `$bsr_stl`, `$dibix_plan` trỏ tới ba tệp xuất riêng ngoài Git và `$bsr_plan = "$out\bsr_plan.json"`. Đối chiếu mã băm nguồn. Chỉ thêm `--pairing-attestation operator_attested` nếu người vận hành đã xác nhận cùng nguồn khi thiếu mã băm.

```powershell
& $py $cap finalize --out-dir $out --dibix-stl $dibix_stl --bsr-stl $bsr_stl --dibix-plan $dibix_plan --bsr-plan $bsr_plan --dibix-timings "$out\dibix.csv" --run-benchmark
```

Đọc `benchmark_report.md` do `benchmark_vs_bsr.py` tạo, kiểm tra ghép cặp, lệch trụ, mặt máng, QC và mọi bước DIBIX chậm hơn (`BSR/DIBIX < 1`). Thiếu bằng chứng thì ghi rõ. Trên Mac, cho **Carbon High Vision** và **Opus 5.5** chấm mù độc lập bằng bản tái hiện phantom sạch, không kèm kết luận trước. Người giám sát đối chiếu tại máy và lập phiếu gồm phiên bản, bước, kỳ vọng, thực tế và cách tái hiện. **P0** dừng ngay nếu lộ dữ liệu, vượt khóa hoặc sập ứng dụng. **P1** chặn quy trình. **P2** khó đọc hoặc khó thao tác.

**18–22 giờ** sửa và kiểm thử trên Mac. Sau khi chủ dự án phát hành, chạy `git pull --ff-only` trong bản clone được phép trên Windows hoặc nhận ZIP mới và kiểm lại nếu dùng gói giải nén. Lặp đúng ca và bước lỗi trong thư mục mới. **22–24 giờ** chỉ giữ phiếu đã loại thông tin riêng tư. Đăng xuất Blue Sky Plan và Git, thu hồi phiên, xóa mẫu, ảnh, STL, báo cáo, cache, bản cài và thông tin đăng nhập, dọn thùng rác rồi xác nhận xóa máy thuê. Không tự duyệt kết quả lâm sàng.

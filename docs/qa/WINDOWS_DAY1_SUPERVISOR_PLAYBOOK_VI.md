# Ca trực 24 giờ · Đối chiếu DIBIX và Blue Sky Plan

**UNVERIFIED_ON_WINDOWS_AND_LIVE_RDP** · Chỉ dùng để kiểm thử có người giám sát. Chưa nghiệm thu trên Windows, RDP thật hoặc lâm sàng.

**0–2 giờ · Chuẩn bị.** Giữ toàn bộ AI Agent và tài khoản AI trên Mac. Tuyệt đối không đăng nhập AI trên máy Windows RTX thuê. Máy thuê chỉ chạy Slicer, công cụ đo DIBIX, RTX và Blue Sky Plan. Làm theo `docs/RUNBOOK_WINDOWS_FRIEND_TEST_VI.md`. Chỉ dùng mẫu kỹ thuật ẩn danh được phép dùng tại chỗ, không dùng hồ sơ bệnh nhân. Nếu chưa được phép chuyển mẫu, chỉ thử phantom và ghi mục 11 còn chờ.

## 2–12 giờ · Vai 1 “Bác sĩ”

**Tách quyền từ đầu ca.** Người vận hành chạy bridge Mac trong Terminal.app riêng. Chỉ Terminal này được cấp Accessibility và Screen Recording. Doctor Agent chạy MCP trong một ứng dụng khác Terminal, không có cả hai quyền. Supervisor Agent dùng một ứng dụng hoặc tài khoản tách biệt, cũng không có hai quyền này. Nếu một trong hai quyền đã bật, MCP và chương trình giám sát trên Mac dừng với `POLICY_DENIED` và mã thoát 2. Không khởi chạy AI từ Terminal được cấp quyền. Cấm agent dùng Bash gọi `open`, `osascript`, `swift*` hoặc `screencapture` trong phiên QA. Người vận hành quản lý quyền, tệp và ngắt khẩn cấp.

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

### Tùy chọn · Điều khiển có giám sát từ Mac (UNVERIFIED_ON_WINDOWS)

Chọn **một** đường điều khiển cho mỗi lượt. Trước khi khởi động lại sau ngắt, người vận hành kiểm tra nguyên nhân, nhả tổ hợp phím, đưa chuột ra khỏi góc và xóa tệp `STOP` đúng thư mục lượt đo. Bridge sẽ từ chối khởi động khi tệp còn tồn tại. Trên Windows dùng `Remove-Item -LiteralPath (Join-Path $out "STOP")` sau khi xác nhận. Trên Mac dùng Finder. Khi dùng `--save-token`, bridge thay tệp token nguyên tử. Xóa biến token cũ trước khi cần tạo token mới.

Chỉ dùng phantom sạch. Chuẩn bị thư mục mới đến hết lệnh `baseline` ở trên. Bỏ hai lệnh `step` thủ công vì bridge ghi thời gian cho cả hai ứng dụng. Người vận hành tự đăng nhập, chọn tệp, đo chính xác và duyệt.

**Windows** · Chạy bridge bằng PowerShell tương tác trong phiên RDP của DIBIX và BSR với quyền thường. Không khởi chạy từ shell SSH. Giữ RDP kết nối, mở và không thu nhỏ. Thiếu `comtypes` thì không có UI Automation (UIA), chỉ quan sát được.

```powershell
& $py -m pip install -r requirements-win-agent.txt
& $py -m scripts.win_doctor_agent.win_desktop_bridge --out-dir $out
```

Bridge chỉ nghe `127.0.0.1:18765`. Dùng `IVN_WIN_BRIDGE_TOKEN` (ít nhất 32 ký tự ngẫu nhiên) hoặc nhận token tự sinh hiện một lần tại console Windows. Chuyển riêng sang Mac qua biến cùng tên hoặc `--token-file` trỏ tới tệp cá nhân `0600`, không chấp nhận symlink. Không dùng `--token` hay ghi token vào lệnh, cấu hình, log hoặc chat. Cuối phiên đóng tunnel và xóa token.

**Chỉ mở một tunnel SSH qua LAN hoặc Tailscale.** Khi Windows có `sshd`, chạy trên Mac và giữ Terminal mở.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 28765:127.0.0.1:18765 -4 <win_user>@<ip>
```

Nếu Windows thiếu `sshd`, Mac phải bật Remote Login (`sshd`). Chạy lệnh dự phòng từ PowerShell thứ hai trên Windows.

```powershell
ssh.exe -N -o ExitOnForwardFailure=yes -R 28765:127.0.0.1:18765 <mac_user>@<tailscale_or_lan_mac_ip>
```

Mac **chỉ được bind `127.0.0.1`**. Kiểm tra bằng `lsof -nP -iTCP:28765 -sTCP:LISTEN`. Nếu thấy địa chỉ khác, đóng tunnel. Với tunnel ngược, có thể chỉ rõ `-R 127.0.0.1:28765:127.0.0.1:18765` rồi kiểm tra lại.

**MCP trên Mac** · Trong Antigravity hoặc Claude, thay `<repo>` bằng đường dẫn tuyệt đối tới DIBIX. Đảm bảo tiến trình `python -m scripts.win_doctor_agent.doctor_agent_mcp` nhận biến token trên.

```json
{
  "mcpServers": {
    "dibix-qa": {
      "command": "python",
      "env": {"PYTHONPATH": "<repo>"},
      "args": ["-m", "scripts.win_doctor_agent.doctor_agent_mcp", "--port", "28765"]
    }
  }
}
```

- **Thử ngắt trước khi đo.** Khi gọi `list_windows`, lần lượt đặt chuột ở góc trên trái 8×8 px, tạo tệp `$out\STOP` hoặc giữ `Ctrl+Alt+F12`. Mỗi lần phải nhận `KILLED`. Gỡ tác nhân, khởi động lại bridge và đồng bộ token sau mỗi lần thử. Với `YIELDED`, xử lý tại máy rồi nhấn Enter trong console bridge.
- **Đo chín bước.** Kiểm tra `SlicerApp-real.exe` và `BlueSkyPlan.exe` hoặc `BlueSkyPlan4.exe` bằng `list_windows`, UIA bằng `get_state`. Theo `get_protocol`, gọi `record_benchmark_step` với `start` và `stop` cho từng ứng dụng. Giữ BSR ở trước khi dừng đo BSR. Đo lại bước dở dang nếu khởi động lại bridge.

**Ảnh BSR** · Mặc định `--bsr-vision-policy uia_only` giữ mọi pixel BSR tại Windows, chỉ trả siêu dữ liệu qua HTTP/MCP. Ngoại lệ SoM chỉ dành cho phantom không PHI đã có quyết định cho phép của Owner. Bắt buộc thêm `--bsr-vision-policy operator_som_allowed --owner-decision-ref "DECISIONS.md#<ma-quyet-dinh>"` và gõ đúng `YES-PHANTOM` tại console Windows. Không áp dụng cho ca mẫu.

### Tùy chọn · Pure-RDP trên Mac, cổng 18766

1. Chỉ dùng phantom sạch trong cả hai phần mềm. Dùng Mac có macOS 14 trở lên, Command Line Tools, Windows App và `.venv` của dự án. Chuyển riêng ZIP đã xác minh qua thư mục chuyển hướng `\\tsclient\handoff\`, giải nén trên Windows rồi ngắt chia sẻ. Không chia sẻ token, thư mục cá nhân hay thư mục kết quả. Không cần SSH hoặc bridge Windows cho lượt này.
2. Người vận hành đăng nhập trước. Đặt bàn phím Mac **ABC** hoặc **U.S.**, Windows guest **EN-US**. Hiển thị Windows App ở chế độ cửa sổ, nằm trọn một màn hình. Giữ nguyên vị trí, kích thước và tỉ lệ. Không đặt màn hình phụ sát cạnh trên hoặc trái của màn hình chính. Đóng menu, banner và cửa sổ che phủ. Giữ tiêu đề DIBIX Studio, DiThaBi, HUD có bước hoặc Blue Sky Plan nhìn thấy được. Chuyển ứng dụng bên trong guest bằng tay.
3. Tại gốc repo trên Mac, mở Terminal của người vận hành. Tạo lượt đo riêng ngoài Git rồi chạy thử.

```sh
OUT="$HOME/DIBIX_QA/phantom01"
.venv/bin/python scripts/bsr_windows_capture.py init --out-dir "$OUT" --case-label BENCH-PHANTOM-01
.venv/bin/python -m scripts.win_doctor_agent.mac_rdp_bridge --out-dir "$OUT" --preflight
```

4. Làm theo từng lời nhắc trong 60 giây. Đưa chuột vào vùng 8 × 8 **pt** trên trái màn hình chính rồi ra ngoài. Tạo `$OUT/STOP` trong Terminal thứ hai bằng `touch "$OUT/STOP"` sau khi đặt cùng biến `OUT`, rồi xóa tệp. Giữ `Ctrl+Option+Shift` rồi nhả. Đưa Windows App lên trước trong 5 giây để chụp thử ScreenCaptureKit. Xác nhận bundle `com.microsoft.rdc.macos` và ghi `list_windows_p95_ms` của 10 lượt. Nếu p95 vượt 2.500 ms, báo Lead mở WP riêng. Cờ `--non-interactive-self-test` chỉ đo tự động khi cửa sổ đã sẵn sàng, bỏ thử ngắt và thoát, không thay cho kiểm tra Ngày 1. Nếu báo `observe_only`, chỉ quan sát với 28 pt phía trên đã cắt, cấm mọi input.
5. Khởi động bridge sau khi thử thành công. Đưa Windows App lên trước khi Doctor Agent gọi MCP.

```sh
.venv/bin/python -m scripts.win_doctor_agent.mac_rdp_bridge --out-dir "$OUT" --save-token
```

6. Cấu hình **riêng Doctor Agent** như mẫu MCP ở trên, thay đối số bằng `-m scripts.win_doctor_agent.doctor_agent_mcp --port 18766 --token-file <đường-dẫn-tuyệt-đối>`. Tệp `${OUT}.operator/bridge.token` ở thư mục bên cạnh kết quả, quyền `0600` trong thư mục `0700`. Không ghi giá trị token vào lệnh hoặc chat. Bridge chỉ nghe `127.0.0.1`. Watchdog kiểm tra ba kênh mỗi 50 ms. Sau `KILLED` phải khởi động lại. Sau lỗi ghi trace `BENCHMARK_FAILED` phải kiểm tra thư mục và tính toàn vẹn nhật ký trước khi mở lượt mới.
7. Trên phantom, thử sửa đổi có thể hoàn tác và kiểm tra Windows App có nhận **`kVK_Control` + Z** tổng hợp hay không. Nếu không nhận, ghi `INPUT_FAILED` và dừng thử phím đó. Không thay bằng Command. Chỉ nhập số ASCII, tối đa 4 chữ số nguyên và 3 chữ số thập phân, có thể có dấu trừ, dấu phẩy hoặc chấm. Dùng Tab để rời ô. Enter và Space luôn bị chặn. Người vận hành tự xử lý “Xác nhận” ở bước 02 và 05, duyệt, mua và trừ tín dụng.
8. Kiểm tra cụm **`exports remaining`** có thường trực trên thanh công cụ BSR không. Nếu có, dừng lượt BSR khi gặp `AUTH_SURFACE_BLOCKED` và báo Lead xét chuyển sang chặn theo điểm nhấp ở WP sau. Không tắt bộ lọc. Mặc định `uia_only` chỉ trả OCR đã lọc cho BSR. Ảnh sạch của bước BSR nằm cục bộ tại `$OUT/bsr/screenshots/<step>.png` trên Mac. Ngoại lệ `operator_som_allowed` vẫn cần quyết định Owner và `YES-PHANTOM` tại Terminal. Không gửi ảnh mẫu lên AI.
9. Đo lần lượt từng cặp ứng dụng và bước bằng `record_benchmark_step`. Dùng `start` trước thao tác và `stop` sau cùng. Ghi `inventory` theo `present`, `missing`, `uncertain` và `friction` theo `P0`, `P1`, `P2`. Không xen hai đồng hồ. Nếu nhường người dùng, người vận hành xử lý và nhấn Enter tại console bridge rồi đưa cửa sổ trở lại phía trước. Tắt bridge sau khi đo, thu hồi token và cả hai quyền TCC cuối ca.

## 12–18 giờ · Vai 2 “Nhân viên Giám sát”

**Người vận hành** hoàn tất đối chiếu trong thư mục của bridge. Với Pure-RDP, chuyển riêng STL và kế hoạch phantom đã kiểm tra về Mac, chạy cùng lệnh `finalize` dưới đây bằng `.venv/bin/python scripts/bsr_windows_capture.py` với đường dẫn cục bộ. Với bridge Windows, sau `finalize` chỉ chép các tệp số liệu dưới đây sang thư mục riêng trên Mac.

Đặt `$dibix_stl`, `$bsr_stl`, `$dibix_plan` trỏ tới ba tệp xuất riêng ngoài Git và `$bsr_plan = "$out\bsr_plan.json"`. Đối chiếu mã băm nguồn. Chỉ thêm `--pairing-attestation operator_attested` nếu người vận hành đã xác nhận cùng nguồn khi thiếu mã băm.

```powershell
& $py $cap finalize --out-dir $out --dibix-stl $dibix_stl --bsr-stl $bsr_stl --dibix-plan $dibix_plan --bsr-plan $bsr_plan --dibix-timings "$out\dibix.csv" --run-benchmark
```

**Supervisor Agent** chỉ đọc dữ liệu trong `$OUT`. Không cấp token bridge, biến `IVN_WIN_BRIDGE_TOKEN`, tool MCP, Accessibility hay Screen Recording. Người vận hành chỉ cấp quyền đọc các tệp `session_trace.jsonl`, `timings.csv`, `dibix.csv`, `ui_inventory.json`, `doctor_friction_log.json` và `benchmark_report.json` nếu có. Không cấp ảnh, STL hay hồ sơ gốc. Dùng `.venv` dự án để tạo báo cáo cục bộ.

```sh
.venv/bin/python -m scripts.win_doctor_agent.supervisor_report --out-dir "$OUT"
```

Chỉ dùng `SUPERVISOR_COMPARISON_DOSSIER_VI.md` khi lệnh thành công. Nếu nhận `INVALID_OUTPUT`, dừng, không dùng báo cáo cũ. Đối chiếu từng bước 01–09. Cột nhấp đếm lệnh nhấp thành công, nhấp đúp tính một lệnh. Thử lại là lặp ngay cùng công cụ sau lỗi. p50 và p95 lấy thứ hạng làm tròn lên trên toàn bộ lệnh của bước. `NA` là thiếu phép đo. Số `missing` và `uncertain` cho biết chỗ cần kiểm tra thêm. **P0** dừng ngay nếu lộ dữ liệu, vượt khóa hoặc sập ứng dụng. **P1** chặn quy trình. **P2** khó đọc hoặc khó thao tác.

Người vận hành kiểm tra ghép cặp, lệch trụ, mặt máng, QC và mọi bước DIBIX chậm hơn (`BSR/DIBIX < 1`) tại máy. Thiếu bằng chứng thì ghi rõ. Trên Mac, cho **Carbon High Vision** và **Opus 5.5** chấm mù độc lập bằng bản tái hiện phantom sạch, không kèm kết luận trước. Người giám sát lập phiếu gồm phiên bản, bước, kỳ vọng, thực tế và cách tái hiện.

**18–22 giờ** sửa và kiểm thử trên Mac. Sau khi chủ dự án phát hành, chạy `git pull --ff-only` trong bản clone được phép trên Windows hoặc nhận ZIP mới và kiểm lại nếu dùng gói giải nén. Lặp đúng ca và bước lỗi trong thư mục mới. **22–24 giờ** chỉ giữ phiếu đã loại thông tin riêng tư. Đăng xuất Blue Sky Plan và Git, thu hồi phiên, xóa mẫu, ảnh, STL, báo cáo, cache, bản cài và thông tin đăng nhập, dọn thùng rác rồi xác nhận xóa máy thuê. Không tự duyệt kết quả lâm sàng.

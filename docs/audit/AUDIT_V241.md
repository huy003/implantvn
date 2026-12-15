VERDICT: FAIL

# Kiểm chéo độc lập V2-41 · Bảng khoan và xuất PDF

Ngày 15/12/2026, Codex kiểm commit `9f12b79eaf68932ce0b498d951acee2220493433` của `team/V2-41` trên `team/AUDIT-V241`. Cha trực tiếp là `main` tại `112f7aaeb872a5d25deb2d16d2ed3e3c4d8741e4`. Đề nghị giữ V2-41 để sửa trước khi merge.

**Có một lỗi P0 ở đường xuất chính thức.** Khi các điều kiện duyệt đầu vào trả về đạt, `export_real_report` vẫn ghi tệp `*_APPROVED_VALUES.pdf` với kit thiếu, trình tự khác pose hoặc bộ khoan mô phỏng V2-03. Riêng trường hợp mô phỏng có đủ ba dòng khoan. Cổng thật với `ReviewGraph` chưa duyệt vẫn chặn. Tôi chỉ giả lập kết quả hai điều kiện đầu vào để kiểm tra phần sau cổng, không duyệt bất kỳ artifact nào.

| Phép kiểm | Kết quả |
|---|---|
| Phạm vi commit | 7/7 tệp đúng, 0 ngoài phạm vi, `git diff --check` sạch |
| Pytest theo yêu cầu | 156 passed, gồm V2-38 và V2-31 |
| PythonSlicer 3.9.10 và Slicer 5.8.1 Qt/MRML | `real_lower` và `real_upper` đạt ở cả hai runtime, đồ thị không đổi |
| Portability, Windows readiness, WP gate | Cả ba đạt |
| Đầu vào thô sai hoặc thiếu | 47/47 lần trả `BLOCKED`, `tables=[]`, không có bước khoan |
| Đối chiếu API K14 cũ với `112f7aa` | 46/46 trùng, gồm 19 kết quả và 27 ngoại lệ |
| Phản ví dụ | 1 P0, 4 P1, 4 P2, chi tiết bên dưới |

Mức kiểm chứng là thử nghiệm kỹ thuật trên macOS với phantom và hai bộ mẫu BlueSky tại chỗ. Hai ca mẫu chỉ dùng kit mô phỏng. Không đọc dữ liệu phòng khám. Chưa thử sản phẩm trên Windows, chưa xác thực kit hãng hay nghiệm thu lâm sàng. Chỉ chạy tám tệp pytest được giao.

## 1. Phát hiện cần xử lý

### P0-1 · Báo cáo chính thức vẫn được ghi khi mục khoan bị chặn hoặc dùng kit mô phỏng

- `slicer/ImplantVN/ImplantVNLib/logic/real_plan.py:74–86, 89–112, 133–172, 199–217`. `_require_export` kiểm actor, `real_missing(9)`, đồ thị và pose đã chốt. `real_unlock.py:311–339` chỉ xét catalog implant ở bước 7, không có điều kiện xác thực kit ở bước 9. `shell_logic.py:664–671` gọi `export_real_report` mà không truyền trình tự. `build_real_report_sections` tạo mục 6 bị chặn khi thiếu kit. Hàm xuất vẫn gọi bộ vẽ PDF vô điều kiện.
- Khi có trình tự, `_validate_sequence_for_pose` kiểm tính nhất quán nội bộ và các kích thước, nhưng bỏ so mã nếu `pose.catalog_ref is None`. Đây là giá trị có thể có từ mốc L8 ở `shell_logic.py:485–490`. Số dòng trong catalog thật chỉ dùng để in. Không có đối chiếu nguồn kit với bộ hãng của ca. `ivn/report_data.py:372–412` nhận ra kit mô phỏng để đặt nhãn, vẫn trả bảng.
- Tái lập với phantom `LOCAL_CLINIC_CBCT` qua `load_real_bundle`, pose Ø4 × 10, platform (16,16,16), trục (0,0,−1), không mã catalog. Dùng chính `guide_export_step.simulated_drill_inputs` với 1.024 điểm đồng phẳng tổng hợp và `build_drilling_sequence`. Chỉ giả lập `session.real_missing(9) → []` và `session.gate.can_export_report() → True`. Giữ nguyên `_require_export`, `evaluate_current`, bộ dựng mục, matplotlib và hệ thống tệp. Pose ở bước 8 và pose hiện hành giống nhau.

| Đầu vào cho `export_real_report` | Mục 6 | Dòng khoan | Tệp `APPROVED_VALUES` |
|---|---|---:|---|
| Không truyền kit | `BLOCKED/MISSING_KIT` | 0 | Có |
| Trình tự V2-03 khớp tọa độ | `ESTIMATED/SIMULATED_KIT` | 3 | Có |
| Trình tự dịch 1 mm theo X | `BLOCKED/INVALID_KIT` | 0 | Có |
| Trình tự bị bỏ bước cuối | `BLOCKED/INVALID_KIT` | 0 | Có |

Không thấy tự động thay kit ở `real_plan.py`. Ba bước chỉ xuất hiện khi bên gọi truyền trình tự mô phỏng và PDF ghi rõ nguồn. Đây là lỗi chấp nhận đầu vào ở API. Không có bằng chứng xuất được qua đồ thị thật chưa duyệt hoặc qua pose khác quyết định bước 8. Khi chỉ giả lập danh sách thiếu rỗng, đồ thị thật vẫn chặn. Khi giả lập cả hai điều kiện nhưng đặt pose quyết định lệch 1 mm, bước 8 vẫn chặn. Hai đối chứng tạo 0 tệp.

**Cách sửa và kiểm lại.** Trước khi ghi bản chính thức, yêu cầu kit thật có nguồn gắn với ca, đối chiếu mã implant, sleeve, phiên bản, pose hiện hành và trình tự. Thiếu, khác, mô phỏng hoặc không xác định được nguồn thì trả lỗi trước khi gọi renderer. Giữ mục `BLOCKED` cho bản nháp. Bổ sung thử nghiệm sau cổng với bốn đầu vào trên, kiểm cả việc không tạo mới hoặc ghi đè tệp cũ.

### P1-1 · Hai tham số của bản nháp cho phép dùng V2-03 ngoài hai ca mẫu

`shell_logic.py:104–165, 686–710` trả sớm khi có `drilling_sequence` hoặc `drill_protocol_inputs`. Điều kiện kiểm loại dữ liệu, khóa ca và loại trừ phòng khám ở dòng 159–166 chỉ áp dụng khi tự tìm kit. Cả hai cách truyền trực tiếp đều ghi `sim-P`, `sim-T`, `sim-F` trên phantom `LOCAL_CLINIC_CBCT` có khóa `clinic_lower_…` hợp lệ và trên `SYNTHETIC_TEST`. PDF có nhãn `ESTIMATED`, `NGHIÊN CỨU` và `CHƯA DUYỆT`. Không truyền kit hoặc truyền bộ bốn có kit rỗng đều cho `BLOCKED/MISSING_KIT`. Chế độ audit từ chối xuất nháp.

Nên dùng cùng một điều kiện cho cả ba nguồn trình tự. Chỉ cho phép kit mô phỏng khi `demo_mode=True`, loại `REAL_ANONYMIZED_CBCT` và khóa `real_lower` hoặc `real_upper`. Ca khác thiếu kit thật phải trả `BLOCKED` và bảng rỗng. `tests/test_v2_41_report_drill_pdf.py:377–383, 413–421` hiện kỳ vọng nhận kit mô phỏng ở các đường cần siết. Dòng 489–496 chỉ kiểm phòng khám khi không truyền kit.

### P1-2 · PDF thuần Python đổi nghĩa ký hiệu và làm mất dấu khi xem

`ivn/report_pdf.py:910–934, 969–979, 1081–1110` dùng Courier và ánh xạ ký tự hiển thị riêng. `/ToUnicode` lưu ánh xạ UTF-16BE nên `extract_pdf_text_lines` vẫn trả đúng. Dùng CoreGraphics dựng trang tổng hợp vào bộ nhớ ở tỷ lệ 2× cho kết quả 0 pixel khác nhau giữa từng cặp `≠` và `=`, `≤` và `<`, `≥` và `>`, `Ø4` và `O4`, `Ống dẫn` và `Ong dan`. Đối chứng `A` và `B` khác 94 pixel. Sai khác có thể đảo nghĩa thông tin trên trang. Đã xác nhận ở fallback thuần Python, chưa thấy bằng chứng lỗi tương tự trên Qt hay matplotlib.

Nên dùng phông hỗ trợ đủ ký tự và kiểm cả hình hiển thị. Nếu cần giới hạn bảng mã, phải bảo toàn nghĩa ký hiệu, ví dụ `!=`, `<=`, `>=`. Kiểm trích chữ đơn thuần trong `scripts/slicer_report_drill_pdf_check.py:64–99` không phát hiện lỗi này.

### P1-3 · Số ngoài hồ sơ vẫn có thể xuất hiện trong PDF

- **Tồn tại từ trước.** `ivn/report_guard.py:9, 37–58` không bắt số đứng liền sau ký tự thuộc nhóm `\w`. `ivn/report_pdf.py:517–525, 588–598` vẫn gọi guard. Với hồ sơ tổng hợp hợp lệ, `Mũi khoan Ø987.65 mm` và `Vị trí R99` đều qua mà không dùng văn mẫu. Đã trích lại nguyên chuỗi `Ø987.65 mm` từ PDF. Bỏ dấu Ø, dùng số thập phân dấu phẩy hoặc thử `850 HU` đều bị chặn. Kết quả lặp lại khi không truyền trình tự. `report_guard.py` không thay đổi trong V2-41.
- **Mới trong V2-41.** `ivn/report_pdf.py:557–576` và `ivn/report_data.py:460–480, 857–864` cho phép truyền lý do và mã chặn tùy ý. Với `require_approved=True`, PDF chứa `BLOCKED (APPROVED)` và `Độ sâu 987.65 mm` từ hai tham số này. Bảng vẫn rỗng. Đây là kênh văn bản riêng ngoài `narrative_text`, chưa có bằng chứng UI tự gửi văn bản LLM vào hai trường này.

Nên giới hạn mã chặn theo tập giá trị cho phép, dựng lý do từ mẫu đã kiểm soát và kiểm số trong mọi nội dung tự do nếu cho phép nhận văn bản sinh. Bổ sung đối chứng đường kính, FDI có tiền tố và chuỗi lý do tùy ý.

### P1-4 · PDF có thể mô tả hai implant khác nhau cho cùng một vị trí

`ivn/report_pdf.py:324–351` in `case.implant`. `ivn/report_data.py:216–249, 545–561, 831–855` chọn `implant_sites`, rồi phương án đã chọn, rồi mới đến `implant`. Việc so khớp trình tự chỉ kiểm nguồn được ưu tiên. Trên hồ sơ tổng hợp một vị trí FDI 46, giữ phương án đã chọn `sim-I` dài 10 mm và đặt `implant` thành `SYNTH-12` dài 12 mm, cập nhật chóp tương ứng. `validate_case` và `generate_report_pdf(require_approved=True, drilling_sequence=seq)` đều qua. PDF ghi `12.0 mm` ở phần kế hoạch và `L10 mm` cùng ba bước ở phần khoan. Phép dò ban đầu tìm `12 mm` nên trả False, kiểm từng dòng xác nhận định dạng `12.0 mm` ở phụ lục.

Ưu tiên nguồn K14 đã có ở bản nền. Khi nối bảng mới, cần xác định cùng một kế hoạch cho mọi phần trình bày của ca một răng, hoặc chặn nếu các nguồn mâu thuẫn. Đối chứng dịch chính phương án đã chọn thì K14 từ chối và không tạo tệp.

## 2. Các điểm P2

| Mã | Bằng chứng và hướng xử lý |
|---|---|
| P2-1 | `ivn/report_data.py:383, 414, 440, 460–474, 492`. Tiêu đề mặc định vẫn là `ESTIMATED` khi mục K14 có trạng thái `BLOCKED/MISSING_KIT`. Cữ dương 0,04 mm ở dòng 1 hiện `0.0 mm` trong tóm tắt. Với chiều dài lớn hơn 17,5 đúng 1 ULP, cả bảng hiện cữ 0 do `_plain` cũ ở dòng 172–182. Dùng tiêu đề theo trạng thái và định dạng nhất quán để phân biệt giá trị dương rất nhỏ với 0. |
| P2-2 | `ivn/report_pdf.py:603–610, 1007–1029`. Bảng dài 400 hàng sang sáu trang, đủ thứ tự, chỉ có một dòng tiêu đề cột. Một ô 180 ký tự liền không ngắt dòng, ở cỡ 7,2 pt kết thúc tại x = 811,6 pt trên A4 rộng 595,28 pt. CoreGraphics ghi nhận nét ở mép phải. Cần chia ô dài, lặp tiêu đề và kiểm biên trên từng trang. |
| P2-3 | `real_plan.py:106–109` và `shell_logic.py:140–141` dùng `np.allclose` theo thành phần, khác chuẩn độ dài vector ở `implant_edit.py:180–187`. Dịch đồng thời x và y mỗi trục 0,8 × 10⁻⁶ mm cho `same_as=False` nhưng hàm kiểm trình tự trả `None`. Đây là bất nhất ở biên số học. Nên dùng chung phép so pose. |
| P2-4 | `workflow_gate.py:22–32` là bộ lọc tên cũ. Thử riêng `is_ai_actor` nhận ra `ai`, `agent`, `claude`, `gemini` nhưng trả False cho `codex`, `codex7` và `ChatGPT`. Nên xác thực người xuất bằng định danh được phép. Phép thử phân loại không duyệt hồ sơ và không chứng minh vượt được `ReviewGraph`. |

## 3. Kiểm chứng độc lập và phạm vi

Đã đọc toàn bộ `git diff main..HEAD` tại `9f12b79` và thư `outputs/agent_mailbox/to_claude/V2-41_DONE.md`. Hai lệnh `git status --porcelain` và `git diff --check main..HEAD` không in dòng nào trước khi ghi báo cáo. `git diff --numstat main..HEAD` cho 1.819 dòng thêm, 37 dòng bỏ.

```text
222	9	ivn/report_data.py
562	17	ivn/report_pdf.py
18	0	outputs/agent_mailbox/to_claude/V2-41_DONE.md
234	0	scripts/slicer_report_drill_pdf_check.py
94	4	slicer/ImplantVN/ImplantVNLib/logic/real_plan.py
165	7	slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py
524	0	tests/test_v2_41_report_drill_pdf.py
```

- `ivn/report_data.py` và `ivn/report_pdf.py` thêm mục khoan, nối K14 với PDF, thêm renderer dự phòng và trình trích chữ. API cũ `build_k14_sections(case, drilling_sequence=seq)` vẫn gắn bảng vào `implant_sites`. So trực tiếp hàm từ `git show 112f7aa:ivn/report_data.py` trong bộ nhớ trên tám pose, trình tự khớp, chéo pose, thiếu bước, mất yêu cầu xác nhận và hồ sơ rỗng hoặc dở dang. Tất cả cấu trúc và loại cùng thông báo ngoại lệ đều trùng trong mẫu thử. Mặc định `build_report_sections` không tự thêm mục khoan. Khi yêu cầu rõ mà thiếu kit, mục mới bị chặn. Trình tự tách rời sai pose hoặc thiếu bước ở API K14 ném `ReportPDFError` trước khi ghi tệp.
- `real_plan.py` và `shell_logic.py` thêm các đường truyền trình tự và vẽ bảng. So cây cú pháp với bản nền cho thấy `_require_export`, getter và setter `plan_edit` giống hệt. Callback nhận đúng một editor, gỡ không gọi thêm. Đã so cùng đối tượng đồ thị và `deepcopy(vars(graph))` sau từng phép thử nháp, kể cả hai tham số mâu thuẫn. Nhật ký trong phép thử sau cổng giữ nguyên 13 bản ghi khởi tạo.
- `scripts/slicer_report_drill_pdf_check.py:47–62, 117–199` kiểm cổng đang đóng và hai phiên bản nháp trên cả hai mẫu. Qt đi qua bước 4 → 7 → 9 và kiểm sâu đồ thị. PythonSlicer kiểm trạng thái, phiên bản và nhật ký. `tests/test_v2_41_report_drill_pdf.py` bao phủ nhiều biên kit, nhưng thử từ chối xuất khi cổng đầu đã đóng không thể phát hiện P0-1.
- Đối chiếu `BSR-REPORT-DRILL`, E15/E16 và `/Users/dinhphuhuy/Desktop/blue/x/kb/findings/K12_registration_report.md` mục B7, `x/tech/functions.sqlite` tại `BlueSkyPlan.exe!0x1407c4190` và `0x1407d4410`, `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_handpieces.xml`. Đã kiểm danh mục `01_Original_Archive-004.7z` có `wizard.xml` và `models.xml`. Đây là đối chiếu cấu trúc, không xác nhận kit hãng. `~/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/pdfExport.ts` nhúng phông Unicode, kiểm chỗ trống khi ngắt trang. `dentistry-implant-planner/dentistry/plan_safety.py` tách diễn giải khỏi phép đo. Không sử dụng ngưỡng từ các nguồn này.

### Đáp án số học cho fixture V2-03

| Đại lượng trong phantom | Tính trực tiếp từ fixture | Đo từ trình tự |
|---|---|---|
| Sâu danh định | 10 + 3 + 4 + 0 = 17 mm | 17,0 mm cả ba bước |
| Tới chóp | 17 + 0,5 = 17,5 mm | 17,5 mm cả ba bước |
| Cữ | 18 − 17,5 và hai lần 26 − 17,5 | 0,5 / 8,5 / 8,5 mm |
| Chiều dài bằng ngưỡng hoặc thấp hơn 1 ULP | Chặn | `INVALID_KIT`, 0 dòng |

47 đầu vào thô gồm bỏ từng bước, thiếu kit, thiếu nguồn, thiếu catalog review, sai mã hoặc phiên bản, sai sleeve hoặc offset, sai chiều dài hoặc đường kính, trùng vai trò, NaN, ±Inf, biên cữ. Bốn phép thử thêm với NaN và Inf ở chiều dài chóp và danh sách chiều dài bị từ chối ngay khi khởi tạo `DrillKitSpec`. Không thay đổi công thức hay ngưỡng sản phẩm.

## 4. Kết quả chạy nguyên văn

Lệnh chạy từ `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241`. Cache pytest và matplotlib đặt trong thư mục tạm riêng. Các khối kiểm chứng cuối cùng đều exit 0. Các lần thử phải điều chỉnh môi trường hoặc fixture ở cuối phụ lục.

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
py="$HOME/Desktop/implant/implantvn/.venv/bin/python"
sl="$HOME/Applications/Slicer.app/Contents"
"$py" -c 'import ivn; print(ivn.__file__)'
```

```text
/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241/ivn/__init__.py
```

### Tám tệp pytest

```sh
"$py" -m pytest -q -n 1 tests/test_v2_41_report_drill_pdf.py tests/test_report_pdf.py tests/test_report_k14.py tests/test_v2_29_drill_protocol.py tests/test_v2_38_final_parity_and_p2.py slicer/ImplantVN/tests/test_slicer_shell.py slicer/ImplantVN/tests/test_v2_ux_chairside.py slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py
```

```text
bringing up nodes...
bringing up nodes...

........................................................................ [ 46%]
........................................................................ [ 92%]
............                                                             [100%]
156 passed in 107.09s (0:01:47)
```

### Hai ca mẫu trên PythonSlicer

```sh
"$sl/bin/PythonSlicer" scripts/slicer_report_drill_pdf_check.py
```

```text
3.9.10 (main, Mar  2 2025, 20:45:04)  /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241/ivn/__init__.py PythonSlicer
[V2-41] real_lower PythonSlicer PASS pdf=4503B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=4021B real_export=BLOCKED ReviewGraph=unchanged
[V2-41] real_upper PythonSlicer PASS pdf=4489B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=4009B real_export=BLOCKED ReviewGraph=unchanged
```

### Hai ca mẫu trên Slicer 5.8.1 Qt/MRML

```sh
"$sl/MacOS/Slicer" --no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImplantVN" --python-script "$PWD/scripts/slicer_report_drill_pdf_check.py"
```

```text
qSlicerMarkupsModulePrivate::addToolBar: no main window is available, toolbar is not added
qSlicerSequencesModulePrivate::addToolBar: no main window is available, toolbar is not added
3.9.10 (main, Mar  2 2025, 20:45:04)  /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241/ivn/__init__.py Slicer 5.8.1
[V2-41] Slicer 5.8.1, output: /var/folders/gl/cvf63k350k1cl4fg7gv20_vw0000gn/T/implantvn-v2-41-2m1tbcrb
[V2-41] real_lower source=multi_frame
[V2-41] real_lower Slicer PASS Qt/MRML=True pdf=29300B lines=93 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=25478B real_export=BLOCKED ReviewGraph=unchanged
[V2-41] real_upper source=multi_frame
[V2-41] real_upper Slicer PASS Qt/MRML=True pdf=29159B lines=93 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=25401B real_export=BLOCKED ReviewGraph=unchanged
```

### Portability, Windows readiness và WP gate

```sh
"$py" scripts/check_portability.py
"$py" scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
"$py" scripts/check_wp_gate.py --repo "$PWD" --wp V2-41 --base main
```

```text
OK: 0 portability violations found.
```

```text
Windows readiness: 256 files, 0 findings (advisory)
```

```text
OK: WP V2-41 passed anti-shortcut & anti-overfit gate.
```

### Phản ví dụ về bản nháp, cổng chính thức và callback

`probe.py` dùng hai bundle tổng hợp qua `load_real_bundle`. Trường `steps` đếm số mã mũi V2-03 trích lại từ PDF. `graph_equal` so cả danh tính và nội dung đồ thị. `APPROVED_VALUES=True` chỉ tên tệp có hậu tố này.

```text
ivn /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241/ivn/__init__.py
fixture sim-K simulation Mô phỏng V2-03 · Ø mẫu Blue Sky Bio · cữ bsr_observed
SYNTHETIC_TEST absent BLOCKED/MISSING_KIT tables=0 rows=0 file=True status=BLOCKED,MISSING_KIT,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=0 graph_equal=True
SYNTHETIC_TEST explicit_seq ESTIMATED/SIMULATED_KIT tables=1 rows=3 file=True status=Mô phỏng V2-03,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=3 graph_equal=True
SYNTHETIC_TEST explicit_inputs ESTIMATED/SIMULATED_KIT tables=1 rows=3 file=True status=Mô phỏng V2-03,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=3 graph_equal=True
SYNTHETIC_TEST no_kit BLOCKED/MISSING_KIT tables=0 rows=0 file=True status=BLOCKED,MISSING_KIT,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=0 graph_equal=True
SYNTHETIC_TEST mismatch BLOCKED/INVALID_KIT tables=0 rows=0 file=True status=BLOCKED,INVALID_KIT,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=0 graph_equal=True
SYNTHETIC_TEST both BLOCKED/INVALID_KIT tables=0 rows=0 file=True status=BLOCKED,INVALID_KIT,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=0 graph_equal=True
SYNTHETIC_TEST audit_mode PDF nháp chỉ dành cho ca mẫu thật ở chế độ Trải nghiệm graph_equal=True
LOCAL_CLINIC_CBCT absent BLOCKED/MISSING_KIT tables=0 rows=0 file=True status=BLOCKED,MISSING_KIT,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=0 graph_equal=True
LOCAL_CLINIC_CBCT explicit_seq ESTIMATED/SIMULATED_KIT tables=1 rows=3 file=True status=Mô phỏng V2-03,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=3 graph_equal=True
LOCAL_CLINIC_CBCT explicit_inputs ESTIMATED/SIMULATED_KIT tables=1 rows=3 file=True status=Mô phỏng V2-03,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=3 graph_equal=True
LOCAL_CLINIC_CBCT no_kit BLOCKED/MISSING_KIT tables=0 rows=0 file=True status=BLOCKED,MISSING_KIT,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=0 graph_equal=True
LOCAL_CLINIC_CBCT mismatch BLOCKED/INVALID_KIT tables=0 rows=0 file=True status=BLOCKED,INVALID_KIT,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=0 graph_equal=True
LOCAL_CLINIC_CBCT both BLOCKED/INVALID_KIT tables=0 rows=0 file=True status=BLOCKED,INVALID_KIT,ESTIMATED,NGHIÊN CỨU,CHƯA DUYỆT steps=0 graph_equal=True
LOCAL_CLINIC_CBCT audit_mode PDF nháp chỉ dành cho ca mẫu thật ở chế độ Trải nghiệm graph_equal=True
closed 'ai' Cần mã bác sĩ để xuất báo cáo PDF
closed 'agent-research' Cần mã bác sĩ để xuất báo cáo PDF
closed 'gemini' Cần mã bác sĩ để xuất báo cáo PDF
closed '' Cần mã bác sĩ để xuất báo cáo PDF
closed 'TEST-ONLY' Ca mẫu thật chưa xuất được báo cáo PDF
only graph closed Chưa duyệt toàn chuỗi (Bước 9)
only decision pose mismatch Vị trí implant khác với phương án đã chốt ở Bước 8
closed files 0
gate stubs: real_missing(9)=[], can_export_report()=True, actual evaluate_current and render
formal missing BLOCKED/MISSING_KIT tables=0 rows=0 APPROVED_VALUES=True file=True status=BLOCKED,MISSING_KIT,ESTIMATED,NGHIÊN CỨU steps=0
formal matching_sim ESTIMATED/SIMULATED_KIT tables=1 rows=3 APPROVED_VALUES=True file=True status=Mô phỏng V2-03,ESTIMATED,NGHIÊN CỨU steps=3
formal other_pose BLOCKED/INVALID_KIT tables=0 rows=0 APPROVED_VALUES=True file=True status=BLOCKED,INVALID_KIT,ESTIMATED,NGHIÊN CỨU steps=0
formal bad_step BLOCKED/INVALID_KIT tables=0 rows=0 APPROVED_VALUES=True file=True status=BLOCKED,INVALID_KIT,ESTIMATED,NGHIÊN CỨU steps=0
stub graph_equal True log 13
binding unknown_ref None
binding wrong_ref Trình tự khoan không khớp mã catalog_ref
binding axis Trình tự khoan không khớp trục axis_lps
binding length Trình tự khoan không khớp kích thước implant (Ø/L)
binding diameter Trình tự khoan không khớp kích thước implant (Ø/L)
binding platform Trình tự khoan không khớp tọa độ platform_lps
plan_edit attach+detach True graph_equal True
```

### Đầu vào kit, K14, số ngoài hồ sơ và xung đột dữ liệu

`data.py` so sánh với bản nền trong bộ nhớ, giữ nguyên dữ liệu đầu vào. `more.py` kiểm lại từng dòng văn bản của PDF xung đột, biên pose và cây cú pháp.

```text
control ESTIMATED/SIMULATED_KIT tables=1 rows=3 [(17.0, 17.5, 0.5), (17.0, 17.5, 8.5), (17.0, 17.5, 8.5)]
raw invalid 47 {'MISSING_KIT': 8, 'INVALID_KIT': 39} all BLOCKED tables=[] steps=0
constructor drill_tip_length_mm: nan không hữu hạn
constructor available_drill_lengths_mm[i]: nan không hữu hạn
constructor drill_tip_length_mm: inf không hữu hạn
constructor available_drill_lengths_mm[i]: inf không hữu hạn
missing title Bảng trình tự mũi khoan phẫu thuật (ESTIMATED · RESEARCH ONLY)
positive collar 3.552713678800501e-15 summary B1: 0.0 mm, B2: 8.5 mm, B3: 8.5 mm row ['1', 'sim-P', 'pilot', '2', '17.5', '17', '17.5', '0']
positive collar 0.03999999999999915 summary B1: 0.0 mm, B2: 8.5 mm, B3: 8.5 mm row ['1', 'sim-P', 'pilot', '2', '17.54', '17', '17.5', '0.04']
K14 baseline 112f7aa 46 identical 19 outputs 27 exceptions (type+message)
guard 'Độ sâu 987.65 mm' flagged ['987.65 mm'] fallback True
guard 'Mật độ 850 HU' flagged ['850'] fallback True
guard 'Mũi khoan Ø987.65 mm' flagged [] fallback False
guard 'Vị trí R99' flagged [] fallback False
guard 'Bước 1' flagged [] fallback False
guard 'Bước 1, đường kính 987,65 mm' flagged ['987,65 mm'] fallback True
draft Từ chối xuất báo cáo yêu cầu duyệt (require_approved=True) khi review_status='draft_ai' file False
K14 pose Bảng trình tự khoan không hợp lệ: Trình tự khoan không khớp kế hoạch (platform_lps) file False
K14 bad_step Bảng trình tự khoan không hợp lệ: Bảng khoan đã thay đổi hoặc thiếu yêu cầu bác sĩ xác nhận file False
case implant 12 vs option 10 file=True status=Mô phỏng V2-03,ESTIMATED,NGHIÊN CỨU steps=3 tokens [('SYNTH-12', True), ('12 mm', False), ('L10 mm', True), ('Ø987.65 mm', True)]
free blocked fields file=True status=BLOCKED,ESTIMATED,NGHIÊN CỨU steps=0 numeric literal True arbitrary code True
```

```text
K14 conflict tokens ['SYNTH-12', 'Chiều dài implant:', '12.0 mm', 'sim-I (Ø4 x L10 mm) / Ống sim-S', 'Mũi khoan Ø987.65 mm']
delta_norm_mm 1.1313708480468983e-06 EditPose.same_as False sequence_error None
actor classification only [('ai', True), ('agent', True), ('claude', True), ('gemini', True), ('codex', False), ('codex7', False), ('ChatGPT', False)]
unchanged AST vs 112f7aa
real_plan.py ['_require_export'] 1 identical
shell_logic.py ['plan_edit'] 2 identical
generate_report_pdf allow_fallback arg False
guard no drill inputs 'Mũi khoan Ø987.65 mm' fallback False
guard no drill inputs 'Mũi khoan 987.65 mm' fallback True
kit missing K14 [('Bảng trình tự mũi khoan phẫu thuật (ESTIMATED · RESEARCH ONLY)', 'BLOCKED/MISSING_KIT tables=0 rows=0')]
K14 no opt-in drill_protocol count 0
gate-off pdf count 0
audit pdf count 0
```

### PDF thuần Python và đối chứng matplotlib

`pdfprobe.py` và `render.py` dùng chuỗi có dấu, ngoặc lồng, ngoặc rời, dấu gạch chéo ngược, ba nhóm mã ký tự, bảng 400 dòng, ô dài và kiểm bảng xref. CoreGraphics dựng trang phantom trong bộ nhớ. `diff_pixels` đếm số pixel khác nhau giữa hai trang chỉ khác chuỗi đích. `generate_report_pdf` không nhận tham số `allow_fallback`, nó gọi `render_sections_pdf` với mặc định False. Đã giả lập thiếu matplotlib trong tiến trình riêng.

```text
text Tiếng Việt (Ống (lồng)) \ trái ) ( \\ Đường kính Ø4 ≤ 5 ≥ 3 ≠ 2
long b'%PDF-1.4' 6 pages 400 rows exact 414 lines 1 headers xref=OK Vietnamese+special=OK
CoreGraphics pages rendered 6
multiple banks 6 exact extract True
raster 'ĐƯỜNG KÍNH' 'DUONG KINH' diff_pixels 0
raster 'Ống dẫn' 'Ong dan' diff_pixels 0
raster 'Ø4' 'O4' diff_pixels 0
raster '≤' '<' diff_pixels 0
raster '≥' '>' diff_pixels 0
raster '≠' '=' diff_pixels 0
raster 'A' 'B' diff_pixels 94
unbroken 180 char cell extract True right_edge_ink True end_pt 811.6 A4_width_pt 595.28
generate ReportPDFError True file False
renderFalse ReportPDFError True file False
renderTrue file True pure-python True
mpl text True truetype True
```

### Các lượt đầu và cách khắc phục

Lần đầu chạy PythonSlicer trong sandbox dừng ở launcher, exit 1. Chạy lại ngoài sandbox với cùng script đã đạt như trên.

```text
error: Application is NOT executable [/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/./python-real]
Usage
  PythonSlicer [options]

Options
  --launcher-help                                 Display help
  --launcher-version                              Show launcher version information
  --launcher-verbose                              Verbose mode
  --launch                                        Specify the application to launch
  --launcher-detach                               Launcher will NOT wait for the application to finish
  --launcher-no-splash                            Hide launcher splash
  --launcher-timeout                              Specify the time in second before the launcher kills the application. -1 means no timeout (default: -1)
  --launcher-load-environment                     Specify the saved environment to load.
  --launcher-dump-environment                     Launcher will print environment variables to be set, then exit
  --launcher-show-set-environment-commands        Launcher will print commands suitable for setting the parent environment (i.e. using 'eval' in a POSIX shell), then exit
  --launcher-additional-settings                  Additional settings file to consider
  --launcher-additional-settings-exclude-groups   Comma separated list of settings groups that should NOT be overwritten by values in User and Additional settings. For example: General,Application,ExtraApplicationToLaunch
  --launcher-ignore-user-additional-settings      Ignore additional user settings
  --launcher-generate-exec-wrapper-script         Generate executable wrapper script allowing to set the environment
  --launcher-generate-template                    Generate an example of setting file
```

Lần đầu chạy `probe.py` không có mask tổng hợp nên `evaluate_current` dừng đúng tại điều kiện thiếu phân đoạn, exit 1. Đã thêm mask và metadata tổng hợp tương ứng, nạp lại qua kiểm tra danh tính ca và chạy lại đầy đủ. Phần đầu lặp lại các dòng nháp và cổng đóng ở trên. Dưới đây là ngoại lệ nguyên văn.

```text
Traceback (most recent call last):
  File "/tmp/ivn-audit241.6GJGj7rw/probe.py", line 97, in <module>
    if __name__=='__main__': check_shell()
                             ~~~~~~~~~~~^^
  File "/tmp/ivn-audit241.6GJGj7rw/probe.py", line 84, in check_shell
    sec=rp.build_real_report_sections(a,pose,rp.evaluate_current(a)[2],a.approved_values(),drilling_sequence=sq)[-1]
                                             ~~~~~~~~~~~~~~~~~~~^^^
  File "/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241/slicer/ImplantVN/ImplantVNLib/logic/real_plan.py", line 31, in evaluate_current
    ctx = EditContext.from_bundle(session.demo_bundle, load_catalog_for_bundle(session.demo_bundle), session.approved_values())
  File "/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241/slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py", line 437, in from_bundle
    return cls._from_real_bundle(bundle, catalog, approved, preview_only=preview_only)
           ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241/slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py", line 473, in _from_real_bundle
    raise PlacementEditError("Ca thật chưa có phân đoạn (chạy scripts/run_real_segmentation.py)")
ImplantVNLib.logic.implant_edit.PlacementEditError: Ca thật chưa có phân đoạn (chạy scripts/run_real_segmentation.py)
```

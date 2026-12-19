# Step 5 · Kiểm chéo S3-UX-8-RUN4-P1-LAYOUT-AND-VIET-LABELS

**R2 (`a84d3739`) Verdict HOLD — P0 = 0, P1 = 2, P2 = 1, P3 = 0.** Xem mục R2 ở cuối tệp.

**R1 (`252b1621`) Verdict HOLD — P0 = 1, P1 = 6, P2 = 1, P3 = 0.**

Codex · 19/12/2026 · `0b9b483a...252b1621` · đối chiếu `outputs/doctor_qa/live_run4_353d5d11/DOCTOR_QA_REPORT.md` §2–3. Mức lỗi theo `docs/qa/DOCTOR_QA_RUBRIC.md` §3. Số đếm chỉ gồm các phát hiện trong phạm vi S3-UX-8. Các đường dẫn UI dưới đây tính từ `slicer/ImplantVN/ImplantVNLib/ui/`.

Chưa thể nghiệm thu. Tooltip MRML mới hiển thị được chuỗi mà bộ lọc PHI/F06 từ chối. Trên cả hai ca, mở Bảng khoan rồi cuộn theo đúng Doctor-QA vẫn không thấy trọn một hàng. Một test mới thất bại trên PythonSlicer. Phần Caldwell-Luc, đổi tab QC và xóa cache phục hình theo pose đạt các phép thử thông thường.

## Phát hiện cần xử lý

### P0-1 · Tên node chưa kiểm tra đi thẳng vào tooltip và ô chọn

`multi_implant_panel.py:64–72, 975–1039` trả nguyên tên lạ từ `GetName()`, lưu trong `_node_display_labels`, gọi `setToolTip` và ghi lại vào `lineEdit` ngay lập tức lẫn qua timer. Delegate popup cũng dùng cùng hàm. Chọn node Model trên Slicer 5.8.1 với bốn tên tổng hợp đại diện cho trường định danh, đường dẫn, định lượng HU và rich text. Cả 4/4 bị `ivn.phi_f06_guard.validate_clean_identifier` từ chối nhưng xuất hiện trong tooltip mới, ô chọn và cache. Đối chứng qMRMLNodeComboBox ban đầu cũng hiện tên thô ở ô chọn, riêng tooltip gốc chứa 0/4. Đây là đường hiển thị mới được xác nhận bằng dữ liệu giả. Không có dữ liệu bệnh nhân hoặc bằng chứng truyền dữ liệu ra ngoài.

Chỉ dùng nhãn tiếng Việt đã ánh xạ hoặc tên đã qua kiểm tra PHI/F06 và an toàn cho tooltip. Với tên bị từ chối, dùng nhãn theo vai trò kèm số thứ tự an toàn để phân biệt node. Áp dụng cùng quy tắc cho popup, đổi tên, ô chọn và tooltip. Giữ nguyên ID và tên MRML gốc. Kiểm thử lại cả khi đổi tên sau khi chọn.

### P1-1 · Bảng khoan vẫn nằm ngoài khung nhìn khi mở

`drill_protocol_panel.py:101–163, 568–585, 874–898` đã thu gọn đúng tám cột, đủ tám tooltip. Bảng rộng 312 px, cao 192 px, tối thiểu 175 px, có `ScrollBarAsNeeded`, `ElideNone` và cuộn ngang 7 px. Mỗi ca có ba hàng cao 19 px. Lỗi còn lại nằm ở vị trí cuộn bên ngoài bảng.

| Thao tác ở thanh bên 374 px | real_lower | real_upper |
|---|---:|---:|
| Bấm Bảng khoan ở bước 7 và chờ Qt cập nhật, chiều cao bảng thực sự nhìn thấy | 0 px | 0 px |
| Chọn ô (1, 0), cuộn tới nhãn trạng thái như ảnh 08, chiều cao bảng nhìn thấy | 21 px | 21 px |
| Chiều cao phần dữ liệu nhìn thấy sau cuộn, đo bằng `table.viewport().visibleRegion().boundingRect()` | 1 px | 1 px |
| Số hàng trọn vẹn | 0/3 | 0/3 |

`studio_chrome.py:2089–2105` chuyển tiếp sang luồng chỉ đưa ô chọn kit vào tầm nhìn ở `chairside_panel.py:1055–1093`. `scripts/doctor_qa_e2e.py:1874–1888` cuộn đến `dp.status` cao 160 px. Sau khi mở rộng và hoàn tất bố cục, hãy đưa chính bảng vào vùng nhìn thấy, kiểm tra vùng dữ liệu qua widget thật sau cả hai thao tác. Tăng chiều cao tối thiểu của bảng con chưa giải quyết vị trí cuộn.

### P1-2 · Thanh trên và tiêu đề cửa sổ vẫn ghi mã ca

`studio_chrome.py:58–63, 740–742, 860–904, 1392–1401, 2152–2153` thêm `_CASE_LABELS_VI` nhưng đường hiển thị vẫn lấy `state.case_status`. Chỉ tooltip dùng `case_display_label`. Cả thanh trên và tiêu đề Slicer thực tế còn `real_lower` rồi `real_upper`. Header của Bảng QC ở `case_qc_dashboard.py:2342–2356, 2563` đã sạch. Dùng nhãn clinician cho đúng hai bề mặt còn thiếu, giữ mã cho dữ liệu máy. Cần điều phối với Lead vì `tests/test_v2_55_studio_shell_and_windows_hardening.py:348–349` đang đòi chuỗi thô. Test mới ở dòng 608–629 chỉ kiểm tra bảng ánh xạ, helper và header QC.

### P1-3 · Vẫn lộ mã nguồn dữ liệu và tên kỹ thuật trong kết quả khoan, phục hình và cầu

- Cả hai ca cho thấy `drill_protocol_panel.py:898` ghép nguyên tiêu đề, nguồn và dòng QC. Các chuỗi `sim-K`, `sim-I`, `sim-S`, `bsr_observed`, `ivn_estimated_no_bsr_formula` còn xuất hiện. Xem `ivn/report_data.py:455–483` và `../logic/drill_sequence_qc_step.py:1295–1359`.
- `prosthetic_panel.py:455, 1015–1035, 1679, 1780` hiển thị trực tiếp banner, nguồn mẫu in và thông báo của presenter. `../logic/prosthetic_step.py:81–83, 439–440, 621–623` chứa `preset bsr_observed` và tên backend/phương pháp. Dòng 886 của panel còn yêu cầu giữ `ANATOMICAL_CI_RATIO_EXCEEDED` trong nhãn lỗi. Test cũ `tests/test_v2_197_wire_crown_implant_ratio_qc.py:653` và test mới dòng 657–665 khóa hành vi đó.
- `multi_implant_panel.py:1521` vẫn hiển thị nguyên `multi.describe(result)`. `../logic/multi_implant_step.py:1179–1201` ghép nguồn và mã vi phạm của cầu. Phần cập nhật nhãn gai nướu riêng không đi qua đường này.

Ánh xạ ở điểm hiển thị cuối, gồm cả các nhánh FAIL và UNKNOWN. Giữ cảnh báo mô phỏng, ESTIMATED, trạng thái nháp, yêu cầu bác sĩ xác nhận, nguồn và mã gốc trong diagnostics, MRML và dữ liệu xuất có cấu trúc. Phối hợp cập nhật các kỳ vọng UI cũ với Lead.

### P1-4 · Hai bản dịch khẳng định vị trí giải phẫu quá mức bằng chứng

`multi_implant_panel.py:160–162` diễn giải độ chìm chưa đủ thành “trên mào xương” và thiếu chiều cao cổ trụ thành “bị chìm dưới mào xương”. Các phép so ở `ivn/papilla_platform_qc.py:1083–1098` chỉ xác định vi phạm ngưỡng. Hai test giải tích `test_03` và `test_04` trong `tests/test_v2_144_papilla_and_crestal_platform_qc.py:390–483` đã chạy đạt và cho phản ví dụ sau.

| Dữ liệu phantom | Kết quả được xác nhận | Nhãn đề xuất |
|---|---|---|
| Bệ thấp hơn mào 0,2 mm, ngưỡng thử 0,5 mm | `PLATFORM_SINK_TOO_SHALLOW` dù bệ nằm dưới mào | Độ chìm bệ implant chưa đạt mức tối thiểu |
| Bệ cao hơn mào 2,5 mm, cổ trụ dài 1,0 mm, ngưỡng thử 1,8 mm | `TISSUE_LEVEL_COLLAR_SUBMERGED` dù bệ nằm trên mào | Chiều cao phần cổ trụ trên mào xương chưa đủ |

Các số trên là tham số test. Không suy ra ngưỡng lâm sàng. Giữ nguyên phép tính và điều kiện biên.

### P1-5 · Đổi ca khi lỗi thu thập QC có thể để lại bảng của ca trước

Ở `studio_chrome.py:2167–2181`, đổi ca đặt cờ `_show_qc_drawer=False` nhưng lệnh ẩn widget nằm sau việc thu thập và dựng trạng thái mới, bên trong `try`. Phép thử lỗi tổng hợp mở bảng hàm dưới, chuyển sang hàm trên và đưa `draft.path.points` không có độ dài vào `case_qc_dashboard.py:2060–2067`. Sau khi bắt lỗi, cờ đã tắt nhưng lần cuối widget nhận `setVisible(True)`, nút vẫn được đánh dấu và bảng còn ghi hàm dưới. Chưa thấy tình huống này khi chuyển bình thường trên hai mẫu. Hãy ẩn bảng và bỏ đánh dấu ngay khi đổi ca, trước mọi thao tác có thể thất bại. Khi tính lại lỗi, hiển thị trạng thái chưa xác định.

### P1-6 · Test xoang mới thất bại trong PythonSlicer 3.9.10

`tests/test_s3_ux_8_run4_p1_layout_viet_labels.py:444–473` giả lập `qt` và `slicer` nhưng để PythonSlicer nạp `ctk` thật chưa khởi tạo GUI. `sinus_panel.py:769–774` chỉ bắt `ImportError` nên gọi vào thuộc tính `ctkCollapsibleButton` không tồn tại. Cùng `AttributeError` khi chạy cả nhóm và chạy riêng. Trong Slicer GUI lớp này tồn tại. Cô lập CTK trong fixture hoặc dùng cùng cách kiểm tra khả năng của CTK như `_make_collapsible_section` ở dòng 456–469. Chạy lại nguyên nhóm, không bỏ test.

### P2-1 · Ô MRML trở lại tiếng Anh sau đổi tên

Trên Slicer 5.8.1, chọn node `gingiva` hiển thị “Lưới nướu”. Delegate thực sự đặt nhãn tiếng Việt trong `QStyleOptionViewItem`. Đổi tên cùng node thành `opposing`, bơm sự kiện Qt, ô chọn hiện nguyên `opposing`. `multi_implant_panel.py:489–504, 999–1057` chỉ làm mới theo `currentNodeChanged` và một timer. Theo dõi thay đổi dữ liệu hiển thị của node đang chọn, kiểm tra lại ID khi timer chạy và tháo kết nối khi hủy panel.

## Đối chiếu và phần đạt

- `git diff 0b9b483a...HEAD` đúng sáu mô-đun UI theo thư việc và duy nhất test mới, 1.494 dòng thêm, 41 dòng xóa. Không đổi `tests/contracts/`, logic, cấu hình hoặc ngưỡng. `git diff --check` sạch. Không thấy thay đổi nới CS-2, điều kiện xuất, ReviewGraph hay quyết định F06. Rủi ro hiển thị PHI/F06 được ghi riêng ở P0-1.
- **Slicer 5.8.1 trên macOS, Python 3.9.10** chạy ChairsideWindow ẩn với `IMPLANTVN_DEMO_BUNDLE_DIR` tại chỗ, lần lượt mở hai mẫu, ghép IOS ESTIMATED, chỉnh pose và xác nhận seed theo harness, mở các panel liên quan. Cửa sổ thực tế 1.765 × 900, thanh bên 374 px. Cả hai ca 0/9 bước được duyệt. Dọn scene và thoát mã 0. Không chụp hay xuất ảnh ca. Đây là phép đo widget có mục tiêu, chưa chạy lại toàn bộ ba persona, chưa kiểm Windows hay nghiệm thu lâm sàng.
- **Caldwell-Luc ở hàm trên** cho `MISSING_CERTIFIED_FLOOR`, giữ UNKNOWN, ESTIMATED và draft_ai. Tại bề rộng nhãn 294 px, ghi chú cao 96 px và trạng thái cao 80 px, đúng `heightForWidth` tương ứng. Không thấy thiếu chiều cao trong bố cục này.
- **Bảng QC** mở được bằng nút, cao 280 px, vùng cuộn 198 px, phạm vi cuộn 80 px. Năm nút đầu thấy đủ 36 px, hai nút còn lại nằm dưới vùng cuộn. Chọn tab Kiểm định ẩn bảng trên, bỏ đánh dấu và giữ widget bên trái hiện trên cả hai ca. Điều kiện `qc_dashboard_topbar_visible` ở `scripts/doctor_qa_e2e.py:1968–1991` vẫn đúng vì kiểm widget bên trái sau khi chuyển tab. Trở về Quy trình mở lại được. Đổi hàm dưới sang hàm trên tự ẩn. Ngoại lệ xem P1-5.
- **PythonQt và MRML** đã rà từng lệnh Qt thêm vào diff. Các thao tác đo dùng thuộc tính `currentIndex`, `visible`, `checked`, `enabled`, `text`, `collapsed` và setter đúng kiểu, không gặp TypeError trên luồng ứng dụng. Sáu lựa chọn `samples`, `gingiva`, `opposing`, `left`, `right`, `buccal` hiển thị đúng khi chọn và giữ nguyên ID. Với `samples` và `buccal`, glyph 1,2 mm, opacity 0,75, tắt chiếu lát. Có gọi tắt vòng tương tác MPR cho các editor. Chưa đánh giá thẩm mỹ qua ảnh.
- **Phép thử combo độc lập** lần đầu thoát với mã 139 trong Qt khi hủy scene. Lúc đó widget thử vẫn còn gắn với scene. Chạy lại với `setMRMLScene(None)` và `deleteLater()` thoát 0 hai lần. Luồng ChairsideWindow đầy đủ cũng thoát 0. Chưa có bằng chứng quy lỗi thoát này cho panel trong ứng dụng.
- **Phục hình** kiểm tra trực tiếp đủ 15/15 mã gai nướu và 9/9 mã trụ đã có bản dịch, gồm `PLATFORM_SINK_TOO_SHALLOW` và `MARGIN_EXPOSED_SUPRAGINGIVAL`. Còn 1/7 mã C-I xuất hiện nguyên văn. Các nhãn QC giữ ESTIMATED, ý nghĩa nháp và yêu cầu xác nhận. Dữ liệu phục vụ máy giữ mã gốc.
- **Cache phục hình** được kiểm tra thêm bằng PythonSlicer với hai bundle thật và session thử có seed cố định. Dùng `EditPose` đổi vị trí, trục, đường kính, chiều dài hoặc xóa draft ở mỗi chế độ. 30/30 đạt. `prosthetic_panel.py:1681–1692, 1712–1779` xóa cả hai cache QC cùng diagnostics trong Demo qua `refresh()` và `dispose()` thật. Audit và Clinic bỏ qua thay đổi riêng của draft. Seed và ReviewGraph không đổi. Test mới dòng 696–702 chỉ kiểm tra lời gọi `dispose` giả. Kết quả này chỉ chứng minh việc vô hiệu hóa cache. Tính lại ở dòng 792, 1367 và 1439 vẫn đọc `current_real_pose()` theo ưu tiên seed ở `../logic/shell_logic.py:687–697`.

## Kiểm tra kỹ thuật

Cả hai runtime dùng `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `PYTHONPATH` ưu tiên worktree, PythonSlicer thêm bảy thư mục cache được giao. Cả hai xác nhận `ivn.__file__` kết thúc bằng `implantvn-team-wt/AUDIT-S3-UX-8/ivn/__init__.py`. Mọi lượt pytest chạy tuần tự với `-o addopts="" -q`, tắt ghi bytecode và cache pytest.

| Kiểm tra | Kết quả |
|---|---|
| .venv Python 3.14.6, bảy tệp được giao theo thứ tự UX-8, UX-5, Wire-4, Wire-5, V2-106, S2-1, S2-3 | 285 passed in 81.84s |
| PythonSlicer 3.9.10, UX-8, UX-5, V2-106 | 1 failed, 223 passed in 22.94s |
| PythonSlicer chạy riêng test P1-6 | 1 failed in 4.29s |
| .venv bổ sung V2-197, V2-198, V2-202, V2-55, S3-UX-3 | 244 passed in 60.46s |
| .venv bổ sung V2-144 test 03 và 04 | 2 passed in 1.21s |
| PythonSlicer `ast.parse` trực tiếp | 7/7 tệp |
| `scripts/check_windows_readiness.py --strict` và `scripts/check_portability.py` | 371 files, 0 findings và 0 violations |
| `scripts/check_wp_gate.py --base 0b9b483a` | FAIL do thiếu thư DONE ở worktree audit với cả ID đầy đủ và `S3-UX-8`. Cần Lead kiểm tra bằng chứng bàn giao của nhánh triển khai. Không tự tạo thư trong audit. |

## Đối chiếu clean-room

1. **BlueSkyResearch** đọc `x/kb/K3_guide_dossier.md`, `K4_multi_implant_dossier.md`, `K5_sinus_graft_bone_dossier.md`, `K9_prosthetic_mesh_dossier.md`. Xác nhận địa chỉ BlueSkyPlan.exe `1407c4190`, `1407d4410`, `140b2e640` qua `x/tech/functions.sqlite` chỉ đọc, đối chiếu `x/tools/output/inventory/unique_binaries.csv` và danh mục kit implant trong `01_Original_Archive-004.7z`. Giữ đơn vị, nguồn và cảnh báo thiếu kit khi rút gọn nhãn.
2. **OSS** đọc `opensource/INDEX.md`, `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/Utils.py:20–42` về thuộc tính CTK và tooltip, `dentistry-implant-planner/dentistry/ridge.py:1–25` về giới hạn FOV và dữ liệu thiếu.
3. **Parity** đối chiếu `parity_audit/ALGORITHM_TRANSFER_MATRIX.csv` B08–B09, E01, F15, H02–H03 và `FEATURE_PARITY_REPORT.md` về trình tự khoan và RBH.
4. **Nghiên cứu nội bộ** đối chiếu tracker BSR-SINUS-GRAFT, BSR-REPORT-DRILL và các hồ sơ liên quan trong R-02…R-33, đặc biệt R-08 §1 và §5.2, R-10 §1, R-17 về trụ, R-26 về kit và R-31 mục 21. Bảng báo cáo BSR và bảng trình tự từng mũi của ImplantVN có mục đích khác nhau. Kiểm tra ở đây giữ nguyên tám trường của `build_drill_protocol_table` và kiểm cách hiển thị chúng.

Các hạng mục Run #4 ngoài sáu file gồm hướng MPR và ô GV bước 5, tiêu đề tab trong main_shell, nội dung ghép tự động, khoảng trống ở ImplantEditPanel, camera 3D và các ticket P0 về guide, xuất và treo UI. Báo cáo này không xác nhận đóng các mục đó. Trong nhóm P2 gốc, phần được giao là thu nhỏ glyph MPR của panel đa implant.

---

# R2 · Kiểm chéo độc lập khác hãng sau bản sửa `a84d3739`

**Verdict R2: HOLD — P0 = 0, P1 = 2, P2 = 1, P3 = 0.**

Claude Opus 5.5 (max5x), khác phiên và khác hãng với thợ sửa · 19/12/2026 · `252b1621...a84d3739` (R2), `0b9b483a...a84d3739` (toàn WP). Chỉ đọc mã nguồn, test và cấu hình. Chỉ sửa tệp này. Probe chạy ngoài repo (`/tmp`), không chụp ảnh ca, không lưu dữ liệu bệnh nhân.

Đã đóng 6/8 phát hiện R1: P0-1, P1-2, P1-4, P1-5, P1-6, P2-1. Còn mở 2 phát hiện vì đo trên widget thật trong Slicer vẫn thất bại: **P1-1** (bảng khoan vẫn 0/3 hàng trọn trong khung nhìn) và **P1-3** (dòng QC khoan và mã vi phạm cầu vẫn hiện nguyên văn). Bản sửa R2 cũng thêm một lỗi P2 mới: số thứ tự nhãn an toàn trong popup lệch với số ở ô chọn.

## 1. Phạm vi và vệ sinh

| Kiểm tra | Kết quả |
|---|---|
| `git diff --stat 0b9b483a...a84d3739` | Đúng 10 tệp được phép: 7 UI (`case_qc_dashboard`, `chairside_panel`, `drill_protocol_panel`, `multi_implant_panel`, `prosthetic_panel`, `sinus_panel`, `studio_chrome`) và 3 test (`test_s3_ux_8_…`, `test_v2_197_…`, `test_v2_55_…`). +2206 / −71. R2 riêng: 9 tệp, +764 / −82. |
| `tests/contracts/*` | 0 thay đổi |
| `git diff --check` | Sạch |
| `ast.parse(..., feature_version=(3,9))` bằng PythonSlicer 3.9.10 | 10/10 tệp |
| `scripts/check_windows_readiness.py --strict` | 371 files, 0 findings |
| `scripts/check_portability.py` | 0 violations |
| `scripts/check_wp_gate.py --wp S3-UX-8-RUN4-P1-LAYOUT-AND-VIET-LABELS --base 0b9b483a` | FAIL, cùng lý do R1: thiếu thư `_DONE.md` trong worktree audit. Lead cần kiểm thư bàn giao ở nhánh triển khai. Auditor không tạo thư. |
| Logic, ngưỡng, ReviewGraph | Không đổi. Diagnostics, thuộc tính MRML và mã gốc trong dict vẫn giữ nguyên (V2-197 kiểm `failure_reasons` còn `ANATOMICAL_CI_RATIO_EXCEEDED`). |

## 2. Kiểm thử

Môi trường `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH` ưu tiên worktree, `-o addopts="" -p no:cacheprovider`, chạy tuần tự, không dùng `-n`.

| Runtime | Bộ test | Kết quả |
|---|---|---|
| PythonSlicer 3.9.10 (`~/Applications/Slicer.app`) + `PY_CACHED` (7 thư mục) | UX-8 + UX-5 + V2-106 | **229 passed in 13.00s** |
| `.venv` | UX-8, UX-5, UX-3, V2-106, V2-55, V2-144, V2-197, V2-198, V2-202, Wire-4, Wire-5, S2-1, S2-3 (13 tệp) | **698 passed, 10 skipped in 86.04s** |

## 3. Probe trên widget thật: Slicer 5.8.1, ChairsideWindow, `real_lower` và `real_upper`

Cách chạy theo đúng harness `scripts/doctor_qa_e2e.py`: `--no-main-window --disable-settings`, `ChairsideWindow(smoke=False)`, cửa sổ hiển thị thực tế 1738 × 900, `IMPLANTVN_DEMO_BUNDLE_DIR` trỏ tới bundle tại chỗ. Mở lần lượt hai ca bằng `shell.open_case`, bấm `topbar.drill_btn` ở cả Basic lẫn Full (sau khi chọn Bước 7), rồi mở `ie.open_multi()`. Probe không chờ đăng ký IOS xong vì phép đo hình học bảng khoan và nhãn MRML không phụ thuộc bước này. Cả hai lượt thoát mã 0.

## 4. Đối chiếu 8 phát hiện R1

### P0-1 · Bộ lọc PHI/F06 cho nhãn node MRML — ĐÃ ĐÓNG

`multi_implant_panel.py:96–174` chỉ cho hiển thị hai loại chuỗi. Loại thứ nhất là nhãn tiếng Việt trong allowlist. Loại thứ hai là tên vượt qua đồng thời regex chặn `<>\/:` và thực thể HTML, chặn ký tự điều khiển, giới hạn 64 ký tự và `validate_clean_identifier(ascii_only=False, allow_iso_utc=False, allow_dicom_geometry_keys=False)`. Mọi tên còn lại hiển thị thành nhãn vai trò kèm số thứ tự. Tooltip, `lineEdit`, cache `_node_display_labels` và delegate popup dùng chung bộ lọc này. Timer hoãn kiểm lại ID node đang chọn trước khi ghi.

Probe trên Slicer, ô `gingiva`, dùng 7 tên tổng hợp: trường định danh `PatientName^…`, đường dẫn POSIX, đường dẫn Windows, chuỗi HU, `<b>…<img>`, thực thể `&lt;…`, tên và ngày sinh tiếng Việt có dấu. Kết quả:

- Guard từ chối cả 7/7 tên.
- Tooltip, `lineEdit`, cache và delegate đều hiện `Lưới mô hình #n`. Có 0/7 trường hợp lộ nguyên văn.
- Đổi tên sau khi đã chọn, theo chuỗi `gingiva` → `opposing` → `PatientName^LE THI C 0901234567` → `<a href='file:///etc'>`, hiển thị lần lượt `Lưới nướu` → `Lưới hàm đối` → `Lưới mô hình #8` → `Lưới mô hình #8`. Không lộ chuỗi PHI hay HTML nào.
- Chọn lại cùng một node cho lại đúng nhãn cũ. Thứ tự chọn #1, #2, #1 cho kết quả ổn định.

Ghi chú: Qt bọc tooltip thành rich text (`<p>…</p>`). Đây chính là lý do việc chặn HTML ở R1 là bắt buộc. Bộ lọc mới chặn được đường này.

### P1-1 · Bảng khoan nằm trong khung nhìn — CÒN MỞ (P1)

R2 thêm `_activate_and_reveal` (`chairside_panel.py:1081–1123`), gồm `layout.activate()`, `processEvents()`, `ensureWidgetVisible(table, 0, 12)` và đẩy thanh cuộn tới đáy bảng. R2 cũng thêm `StudioChrome._reveal_drill_table` (`studio_chrome.py:2091–2120`) chạy bằng `singleShot(0)` sau `sync()`. Test R2 (`test_r2_p1_1_…`, dòng 1003–1067) chỉ kiểm bằng mock rằng hàm `ensureWidgetVisible` **được gọi**. Test không đo hình học. Đo trên widget thật vẫn thất bại:

| Sau khi bấm Bảng khoan (chờ khoảng 0,4 s, `processEvents`) | real_lower Basic | real_lower Full | real_upper Basic | real_upper Full |
|---|---:|---:|---:|---:|
| `table.visibleRegion().height()` (cao 192 px) | 28 | **0** | 28 | 28 |
| `table.viewport().visibleRegion().height()` | 10 | **0** | 10 | 10 |
| Số hàng trọn vẹn / 3 | **0** | **0** | **0** | **0** |
| Sau `setCurrentCell(1, 0)` | 0/3 | 0/3 | 0/3 | 0/3 |

Chuỗi widget cha ở real_lower Basic: khung con cao 465 px nhưng chỉ thấy 213 px, `ctkCollapsibleButton` cao 577 px thấy 321 px, `QScrollArea` cao 644 px. Ở Full, khung con của bảng thấy 0 px, `ctkCollapsibleButton` cao 885 px thấy 301 px, `QScrollArea` cao 700 px. Nghĩa là vị trí cuộn cuối cùng vẫn chỉ đưa phần đầu ô thu gọn vào tầm nhìn, không đưa bảng.

Giả thuyết chưa xác minh: lệnh cuộn chạy trước khi animation mở rộng của `ctkCollapsibleButton` kết thúc, hoặc trước một lượt `refresh`/relayout sau đó, nên tọa độ đích bị cũ. Cách sửa gợi ý: cuộn lại sau khi animation hoặc layout ổn định, ví dụ theo `contentsCollapsed`/`LayoutRequest` hoặc thêm một nhịp hoãn có kiểm tra. Bắt buộc thêm phép đo `viewport().visibleRegion()` ≥ 1 hàng trọn trên Slicer thật cho cả hai ca và cả hai chế độ. Kiểm bằng mock lời gọi hàm là chưa đủ.

### P1-2 · Thanh trên và tiêu đề cửa sổ — ĐÃ ĐÓNG

`compute_chrome_state` dùng `format_case_clinician_label` cho `window_title`, và `StudioTopBar.apply_state` hiển thị `case_display_label`. Trên Slicer thật, thanh trên và tiêu đề hiện `Ca mẫu hàm dưới` / `DIBIX Studio — Implant · Ca mẫu hàm dưới`, tương tự cho hàm trên. Không còn `real_lower`/`real_upper`. `state.case_status` vẫn giữ mã cho máy. Chỉnh sửa kỳ vọng ở `test_v2_55` dòng 348–349 khớp đúng ý R1.

### P1-3 · Token thô ở kết quả khoan, phục hình và cầu — CÒN MỞ một phần (P1)

- **Phục hình: đạt.** `_show`, `report_text`, banner, `ci_ratio_label`, nguồn mẫu in và combo backend đều qua `_localize_prosthetic_qc_text_vi`. Đã bỏ `preserve_ci_codes=True`. V2-197 vẫn giữ mã gốc trong `last_ci_ratio_diagnostics["failure_reasons"]` và giữ ESTIMATED cùng câu cần bác sĩ xác nhận.
- **Khoan: chưa đạt.** Tiêu đề và nguồn đã được dịch (`sim-K/I/S` → `… mô phỏng`, `bsr_observed` → `tham khảo BSR`). Riêng `qc_line` từ `format_drill_sequence_qc_status` được ghép thẳng ở `drill_protocol_panel.py:920, 922`, không qua `_localize_drill_display_vi`. Trên Slicer thật cả hai ca hiện `QC trình tự khoan: PASS · ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · …` ở cả nhãn lẫn tooltip. Nhánh FAIL (`drill_sequence_qc_step.py:1354–1357`) còn ghép nguyên các mã `blocking`. Nhánh UNKNOWN còn `draft_ai`.
- **Cầu: chưa đạt.** R2 thêm vào `_TOKEN_VI_MAP` các mã chữ hoa `BRIDGE_CONNECTOR_AREA_TOO_SMALL`, `CONNECTOR_AREA_BELOW_MIN`, `PONTIC_SOFT_TISSUE_OVERCOMPRESSION`… Logic không phát ra mã nào trong số này. `multi.describe` (`multi_implant_step.py:1197–1198`) ghép `summary["violations"]` có dạng `bridge:<id>:connector_area_below_min`, `section_modulus_below_min`, `occluso_gingival_height_below_min`, `pontic_compression_exceeds_limit`, `pontic_ridge_lap_overhang`, `tibase:<id>:radial_wall_below_min`… (dòng 1674–1696, 1823–1833, 1916–1924). Gọi trực tiếp `_format_clinician_vi_text` với chuỗi đó trả lại **nguyên văn** mọi mã vi phạm. Chỉ `bsr_observed` được dịch. `test_r2_p1_3_…` (dòng 1150–1157) kiểm bằng chính các mã tự đặt, nên test đạt nhưng không phản ánh đầu ra thật.

Cách sửa gợi ý: dịch `qc_line` ở điểm hiển thị cuối của DrillProtocolPanel, cho cả PASS, FAIL và UNKNOWN. Ánh xạ đúng các mã chữ thường mà `bridge_and_tibase_biomechanics_summary` thực sự phát ra, kèm tiền tố `bridge:`/`tibase:`. Test phải lấy chuỗi từ `multi.describe`/`format_drill_sequence_qc_status` thật. Vẫn giữ ESTIMATED, nghĩa nháp và câu cần bác sĩ xác nhận. Không đổi logic.

### P1-4 · Diễn giải vị trí giải phẫu quá mức — ĐÃ ĐÓNG

`PLATFORM_SINK_TOO_SHALLOW` → `Độ chìm bệ implant chưa đạt mức tối thiểu`. `TISSUE_LEVEL_COLLAR_SUBMERGED` → `Chiều cao phần cổ trụ trên mào xương chưa đủ`. Đúng nhãn R1 đề xuất. Không khẳng định bệ nằm trên hay dưới mào. Phép tính ở `ivn/papilla_platform_qc.py` không đổi. V2-144 và V2-202 đạt.

### P1-5 · Bảng QC khi đổi ca — ĐÃ ĐÓNG

`studio_chrome.py:2223–2234`: khi `case_changed` hoặc đang ở tab Kiểm định, code đặt `_show_qc_drawer=False`, gọi `qc_drawer.widget.setVisible(False)` và `apply_qc_badge(…0/7…, checked=False)` **trước** khối `try`. Khi đổi ca, code còn `apply_state(build_case_qc_dashboard_state(None))` trong một `try` riêng. Test R2 tiêm `RuntimeError` vào `collect_live_case_qc_inputs`. Kết quả: bảng ẩn, nút bỏ chọn, tooltip `0/7`, `case_label == "Chưa mở ca"`. Khi tính lại thất bại, bảng không còn hiện dữ liệu của ca trước.

### P1-6 · PythonSlicer — ĐÃ ĐÓNG

`sinus_panel.py:768–779` dùng `getattr(ctk, "ctkCollapsibleButton", None)` và quay về `QGroupBox` khi lớp này không có. PythonSlicer 3.9.10 chạy UX-8 + UX-5 + V2-106 được **229/229**, không bỏ test nào.

### P2-1 · Làm mới nhãn sau đổi tên và tháo observer — ĐÃ ĐÓNG

`_attach_combo_node_observer` gắn `vtkCommand.ModifiedEvent` lên node đang chọn. Callback kiểm lại ID node trước khi đồng bộ và có cờ chống gọi lồng `_syncing_combo_display`. `dispose()` gọi `_clear_combo_node_observers()`. Trên Slicer: đổi tên đã làm mới nhãn (xem P0-1). Trước `dispose` có 1 observer. Sau `dispose` còn 0, `GetCommand(tag)` trả `None`. Đổi tên node sau `dispose` không gây lỗi.

## 5. Phát hiện mới ở R2

### P2-R2-1 · Số thứ tự nhãn an toàn trong popup lệch với ô chọn

Ô chọn, tooltip và cache đánh số theo `(vai trò, MRML ID)` qua `_safe_index_for_node` (`multi_implant_panel.py:1110–1123`). Delegate popup lại đánh số bằng một bộ đếm riêng, theo băm SHA-256 của **tên** (`_make_mrml_vi_delegate`, dòng 139–174). Trên Slicer thật, cùng một node hiện `Lưới mô hình #1` ở ô chọn nhưng `Lưới mô hình #4` trong popup. Kết quả tương tự với 7/7 node: popup #4…#10, ô chọn #1…#7. Hai node khác nhau trùng tên bị từ chối sẽ gộp về một số trong popup.

Không lộ PHI. Tuy vậy bác sĩ không đối chiếu được mục đã chọn trong popup với nội dung ô chọn, trong khi R1 yêu cầu "áp dụng cùng quy tắc cho popup… và ô chọn". Cách sửa gợi ý: delegate lấy MRML ID của mục (`Qt.UserRole`/`qMRMLSceneModel.UIDRole`) rồi dùng chung `_safe_index_for_node` với panel.

## 6. Tổng hợp

| Mục R1 | Trạng thái R2 | Bằng chứng |
|---|---|---|
| P0-1 | Đóng | Probe Slicer 7/7 tên bị từ chối, 0 lộ nguyên văn, kể cả sau đổi tên |
| P1-1 | **Mở · P1** | 0/3 hàng trọn trên cả 2 ca × 2 chế độ |
| P1-2 | Đóng | Thanh trên và tiêu đề hiện `Ca mẫu hàm dưới/trên` |
| P1-3 | **Mở một phần · P1** | Khoan: `draft_ai`, `ivn_estimated_no_bsr_formula` (thật). Cầu: mã chữ thường không được dịch |
| P1-4 | Đóng | Nhãn đúng đề xuất R1 |
| P1-5 | Đóng | Ẩn, bỏ chọn và đặt lại trước `try` |
| P1-6 | Đóng | PythonSlicer 229/229 |
| P2-1 | Đóng | Observer làm mới nhãn và được tháo khi `dispose` |
| Mới P2-R2-1 | **Mở · P2** | Số popup khác số ô chọn |

**Verdict R2: HOLD — P0 = 0, P1 = 2, P2 = 1, P3 = 0.** Chưa merge `main`. Cần R3 sửa P1-1 (đo bằng widget thật) và P1-3 (dịch mã thật). P2-R2-1 nên sửa cùng đợt. Mức kiểm chứng: PythonSlicer và Slicer 5.8.1 macOS trên `real_lower`/`real_upper`, phép đo widget có mục tiêu. Chưa chạy Windows, chưa nghiệm thu lâm sàng.

---

# R3 · Kiểm chéo delta `a84d3739...5b489a4d`

**Verdict R3: HOLD — P0 = 0, P1 = 0, P2 = 1, P3 = 1.**

Claude Opus 5.5 (max5x), khác phiên và khác hãng với thợ sửa · 19/12/2026. Chỉ đọc delta R3 và không sửa mã nguồn hay test. Probe chạy ngoài repo (`/tmp/ux8r2_probe/`).

Đã đóng P1-1 và P1-3, đo trên widget thật. **P2-R2-1 vẫn mở.** Trên Slicer 5.8.1, popup không lấy được MRML ID nên mọi node bị từ chối đều hiện cùng một nhãn `Lưới mô hình` không có số. Trong khi đó ô chọn hiện `#1…#6`. Kết quả này trái với mô tả của commit R3.

## Phạm vi và kiểm thử

- Delta gồm 5 tệp: `chairside_panel.py`, `drill_protocol_panel.py`, `multi_implant_panel.py`, `studio_chrome.py` và `tests/test_s3_ux_8_…`. Cả 5 nằm trong danh sách được phép.
- Không thay đổi `tests/contracts/`. `git diff --check` sạch.
- Cả 5 tệp parse được với Python 3.9.
- `check_windows_readiness.py --strict` báo 0 findings. `check_portability.py` báo 0 violations.
- PythonSlicer 3.9.10 với `PY_CACHED` và `-o addopts=""`, chạy tuần tự, bộ UX-8 + UX-5 + V2-106: **230 passed** (15.79 s).

## P1-1 · Bảng khoan nằm trong khung nhìn — ĐÃ ĐÓNG

Bản R3 dùng helper đọc được cả thuộc tính int lẫn hàm cho `height`, `value`, `minimum`, `maximum` và `y`. Code duyệt mọi `QScrollArea` tổ tiên đang hiển thị, kích hoạt lại layout dọc chuỗi widget cha, rồi cuộn lại một lần ngay, một lần ở 0 ms và một lần ở 150 ms. Có điều kiện chặn khi panel đã `_disposed`, khi ô khoan đang `collapsed` và khi bảng bị ẩn. Giá trị cuộn được kẹp trong khoảng `[minimum, maximum]`.

Đo trên Slicer 5.8.1 thật (ChairsideWindow 1440 × 900, bấm `topbar.drill_btn`):

| | real_lower Basic | real_lower Full | real_upper Basic | real_upper Full |
|---|---:|---:|---:|---:|
| `table.visibleRegion` / 192 px | 192 | 192 | 192 | 192 |
| `viewport().visibleRegion` | 159 | 159 | 159 | 159 |
| Hàng trọn vẹn (kể cả sau `setCurrentCell(1,0)`) | 3/3 | 3/3 | 3/3 | 3/3 |

## P1-3 · Token thô ở khoan và cầu — ĐÃ ĐÓNG

- **Khoan.** `qc_line` nay đi qua `_localize_drill_display_vi` ở cả nhãn lẫn tooltip. Bảng ánh xạ có đủ 10/10 mã trong `_ALLOWED_REASONS`, thêm `draft_ai` → `bản nháp chưa duyệt`. Trên Slicer, cả hai ca hiện `… PASS · ESTIMATED · bản nháp chưa duyệt · nguồn ước lượng nội bộ ImplantVN · cần bác sĩ xác nhận …`. Không còn token thô nào. Nhánh FAIL thử bằng chuỗi đúng định dạng của `format_drill_sequence_qc_status` cũng đã được dịch hết.
- **Cầu.** Hai regex `bridge:<id>:<code>` và `tibase:<id>:<code>`, cùng bảng `_BRIDGE_TIBASE_VIOLATION_VI`, phủ đủ 11 mã chữ thường mà logic phát ra. Chuỗi theo đúng định dạng `multi.describe` được dịch toàn bộ, ví dụ `cầu B1: diện tích cầu nối dưới ngưỡng`, `mão Ti-base C1: …`. ESTIMATED, `FAIL` và câu cần bác sĩ xác nhận vẫn còn. Logic và diagnostics không đổi.

## P2-R2-1 · Số thứ tự trong popup lệch với ô chọn — VẪN MỞ (P2)

Đo trên Slicer 5.8.1, ô `gingiva`, 6 node có tên tổng hợp bị guard từ chối, chọn theo thứ tự ngược. `view.itemDelegate()` đúng là delegate của panel.

| Ô chọn / tooltip / cache | Popup (`initStyleOption`) |
|---|---|
| `Lưới mô hình #1` … `#6` | `Lưới mô hình` (cả 6 dòng giống hệt nhau) |

Nguyên nhân, đã đo trực tiếp, nằm ở `_resolve_index_node_uid` (`multi_implant_panel.py:210–248`):

1. Trong PythonQt không có `slicer.qMRMLSceneModel.UIDRole`.
2. Vì vậy code thử `Qt.UserRole`. Vai trò này trả `None`. MRML ID nằm ở **`Qt.UserRole + 1`**, ví dụ `vtkMRMLModelNode12`. `+2` là con trỏ.
3. `box.nodeFromIndex(QModelIndex)` ném `ValueError` vì PythonQt chỉ có overload `nodeFromIndex(int)`. Code bắt lỗi rồi trả `""`.
4. `safe_idx=None` dẫn tới nhãn không có số.

Không lộ PHI: 0/6 nguyên văn. Hàng popup vẫn hiển thị (cao 15 px, rộng 260 px). Tuy vậy bác sĩ **không phân biệt được** các node bị từ chối trong popup. Mức này kém hơn R2, khi popup còn có số dù lệch với ô chọn. Test R3 đạt chỉ vì mock trả ID ở `UserRole`.

Cách sửa gợi ý: thử `Qt.UserRole + 1` (UIDRole của Slicer) trước `Qt.UserRole`, hoặc đổi sang chỉ số hàng rồi gọi `nodeFromIndex(int)`. Kiểm lại trên Slicer thật rằng nhãn popup trùng nhãn ô chọn.

## P3-R3-1 · Thiếu import `List`

`multi_implant_panel.py:215` có chú thích kiểu cục bộ `roles: List[Any] = []` nhưng `List` chưa được import. Lúc chạy không lỗi, vì Python không đánh giá chú thích kiểu của biến cục bộ và tệp đã có `from __future__ import annotations`. Linter sẽ báo F821. Nên thêm `List` vào dòng `from typing import …`.

Ghi chú, không tính vào số lỗi: gọi `dlg.sizeHint(...)` trực tiếp từ Python trả về chiều rộng 0, trong khi delegate gốc trả 150–244 px. Bố cục popup thật vẫn rộng 260 px nên chưa thấy ảnh hưởng.

## Tổng hợp R3

| Mục | Trạng thái |
|---|---|
| P1-1 | Đóng · 3/3 hàng, viewport 159 px trên 2 ca × 2 chế độ |
| P1-3 | Đóng · khoan PASS/FAIL/UNKNOWN và 11 mã cầu/Ti-base đã dịch |
| P2-R2-1 | **Mở · P2** · popup không có số vì đọc sai role UID |
| P3-R3-1 | Mới · P3 · thiếu import `List` |

**Verdict R3: HOLD — P0 = 0, P1 = 0, P2 = 1, P3 = 1.** Không còn P0 hay P1. Phần còn lại là sửa nhỏ: đổi role thành `Qt.UserRole + 1` và kiểm lại trên Slicer thật. Lead có thể chọn chấp nhận P2 làm việc tiếp theo, nhưng mô tả "popup #N luôn trùng ô chọn" trong commit R3 hiện không đúng. Mức kiểm chứng: PythonSlicer và Slicer 5.8.1 macOS trên `real_lower`/`real_upper`. Chưa chạy Windows, chưa nghiệm thu lâm sàng.

---

# R4 · Kiểm chéo delta `5b489a4d...0c43333e`

**Verdict R4: PASS — P0 = 0, P1 = 0, P2 = 0, P3 = 0.**

Claude Opus 5.5 (max5x), khác phiên và khác hãng với thợ sửa · 19/12/2026. Chỉ đọc và không sửa mã nguồn hay test. Probe nằm ngoài repo (`/tmp/ux8r2_probe/popup_r3b.py`), chạy lại không chỉnh sửa gì.

## Phạm vi

- Delta gồm 2 tệp: `multi_implant_panel.py` (+30/−12 cùng test) và `tests/test_s3_ux_8_run4_p1_layout_viet_labels.py`.
- Không thay đổi `tests/contracts/`. `git diff --check` sạch.
- Cả 2 tệp parse được với Python 3.9.
- `check_windows_readiness.py --strict` báo 0 findings. `check_portability.py` báo 0 violations.

## P3-R3-1 · Thiếu import `List` — ĐÃ ĐÓNG

Dòng 9 nay là `from typing import Any, Dict, List, Optional, Sequence, Tuple`.

## P2-R2-1 · Số trong popup khớp ô chọn — ĐÃ ĐÓNG

`_resolve_index_node_uid` nay thử `int(Qt.UserRole) + 1` trước `Qt.UserRole`. Nếu không được, hàm lấy số hàng rồi gọi `box.nodeFromIndex(int(row))`.

Đo trên Slicer 5.8.1, ChairsideWindow, `real_lower`, Bước 7, ô `gingiva`. Dùng 6 node có tên tổng hợp mà guard PHI/F06 từ chối: trường định danh, đường dẫn POSIX, chuỗi HU, HTML, đường dẫn Windows, tên và ngày sinh tiếng Việt. Mở popup rồi chọn lần lượt theo thứ tự ngược. `view.itemDelegate()` đúng là delegate của panel.

| Ô chọn (`lineEdit`) | Popup (`initStyleOption`) | `data(UserRole+1)` == MRML ID | Hàng popup |
|---|---|---|---|
| `Lưới mô hình #7` | `Lưới mô hình #7` | đúng | 260 × 15 px |
| `#6` | `#6` | đúng | 260 × 15 |
| `#5` | `#5` | đúng | 260 × 15 |
| `#4` | `#4` | đúng | 260 × 15 |
| `#3` | `#3` | đúng | 260 × 15 |
| `#2` | `#2` | đúng | 260 × 15 |

Popup khớp ô chọn ở 6/6 node. Không lộ nguyên văn tên nào (0/6). Các hàng popup vẫn hiển thị bình thường. Số thứ tự được gán theo lần đầu panel gặp node, có thể ngay khi popup vẽ. Số này ổn định theo MRML ID suốt phiên và dùng chung cho popup, ô chọn, tooltip và cache.

## Kiểm thử

PythonSlicer 3.9.10 với `PY_CACHED` (7 thư mục) và `-o addopts=""`, chạy tuần tự:

- `test_s3_ux_8_run4_p1_layout_viet_labels.py`: **19 passed**.
- UX-8 + UX-5 + V2-106: **230 passed**.

## Tổng hợp toàn WP (R1 → R4)

Cả 8 phát hiện R1 và 2 phát hiện mới ở R2/R3 đã đóng:

- **R1:** P0-1, P1-1, P1-2, P1-3, P1-4, P1-5, P1-6, P2-1.
- **Mới ở R2/R3:** P2-R2-1, P3-R3-1.

Ở R2 và R3 đã đo trên widget thật trên cả `real_lower` và `real_upper`:

- Bảng khoan thấy 3/3 hàng, viewport 159 px, ở cả 2 ca × 2 chế độ.
- Không còn token thô ở khoan, phục hình và cầu.
- Thanh trên và tiêu đề cửa sổ hiện nhãn tiếng Việt.
- Bộ lọc PHI/F06 cho nhãn MRML không lộ nguyên văn, kể cả sau đổi tên.
- Observer được tháo khi `dispose`.

**Verdict R4: PASS — P0 = 0, P1 = 0, P2 = 0, P3 = 0.** Còn một việc ngoài phạm vi auditor: `check_wp_gate.py` vẫn FAIL vì worktree audit thiếu thư `_DONE.md`. Lead cần kiểm thư bàn giao ở nhánh triển khai trước khi merge.

Mức kiểm chứng: PythonSlicer và Slicer 5.8.1 trên macOS với `real_lower`/`real_upper`, phép đo widget có mục tiêu. Chưa chạy Windows, chưa nghiệm thu lâm sàng.

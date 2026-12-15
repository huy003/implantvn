VERDICT: FAIL

# Kiểm chéo độc lập V2-41 lần hai · BSP-M9-01

Ngày 16/12/2026 · Codex · `team/AUDIT-V241R` · HEAD được kiểm `660bdbb58663911f50bd8d0c6377726c2aad0d2f`.

**Đề nghị giữ V2-41 trước khi merge.** Bốn phản ví dụ P0 cũ đã bị chặn. Tuy nhiên, sau hai điều kiện duyệt đầu vào giả lập, API vẫn ghi đè `*_APPROVED_VALUES.pdf` với nguồn tự khai `simulated` hoặc với ống cùng mã nhưng sai chiều cao. Trong phép thử thứ hai, cả ba dòng đổi độ sâu từ 17/17,5 thành 16/16,5 mm. Đồ thị chưa duyệt thật vẫn chặn xuất. Không duyệt artifact nào.

| Mã từ [AUDIT_V241](AUDIT_V241.md) | Kết luận tại `660bdbb` | Bằng chứng quyết định |
|---|---|---|
| P0-1 | Còn mở | Đối chiếu catalog chưa ràng buộc nguồn, danh sách mũi và hình học ống với ca. |
| P1-1 | Đạt với V2-03, còn mở với nguồn mô phỏng khác | Sáu lượt ngoài phạm vi chặn V2-03. Hai đường truyền trực tiếp vẫn in ba bước cho nguồn `simulated` khi thiếu catalog. |
| P1-2 | Đạt với tiếng Việt NFC và các ký hiệu yêu cầu, còn lỗi NFD | CoreGraphics phân biệt mọi cặp cũ. Bộ xuất thuần Python in mã Unicode thay cho dấu tổ hợp. |
| P1-3 | Đạt với mã chặn và lý do, còn mở với lời giải thích | Số đứng ngay trước dấu phẩy hoặc chấm vẫn lọt vào PDF. |
| P1-4 | Đạt với xung đột chiều dài khi bật bảng, còn mở | Cùng một PDF in FDI 46 ở đầu và 16 ở bảng khoan. Đường mặc định thiếu kiểm nhất quán implant. |
| P2-1 | Đạt | Tiêu đề `BLOCKED` đúng trạng thái. Cữ 0,04 mm và cữ dương 1 ULP giữ giá trị khác 0. |
| P2-2 | Đạt ở mép A4, còn mở giữa các cột và trên Qt | Chữ của mã mũi đè lên `pilot` trong matplotlib. Qt có một tiêu đề cột cho 10 trang. |
| P2-3 | Đạt | 45/45 phép so với `EditPose.same_as` đồng nhất trên ba đường gọi. |

P2-4 về phân loại actor nằm ngoài tám mục được giao. Không đánh giá lại mục đó. Thêm một sai khác về nhãn bản nháp ở API PDF dùng chung, ghi riêng dưới P2.

## P0-1 · Nguồn kit và kích thước ống

Dùng các fixture `_synthetic_bundle`, `_write_vendor_catalog`, `KIT_VENDOR`, `SLEEVE_PLAIN` từ `tests/test_v2_41_report_drill_pdf.py:111–154,185–252`. Bổ sung khóa ca giả hợp lệ, IOS mang tên của hàm, mask răng và metadata khớp hash tổng hợp để đi qua `load_real_bundle` và kiểm danh tính. Ca `LOCAL_CLINIC_CBCT` này hoàn toàn tổng hợp. Pose FDI 46, Ø4 × 10, platform (16,16,16), trục (0,0,−1), ref `VEND-4010`. Giữ pose Bước 8 trùng hiện tại.

Chỉ giả lập `real_missing(9) → []` và `can_export_report() → True` để kiểm phần sau cổng. Giữ nguyên `_require_export`, đọc JSON catalog qua `ENV_CATALOG_FILE`, `evaluate_current`, dựng mục, matplotlib và ghi tệp. Mỗi lần đặt trước một tệp chứa `unchanged` đúng tên đích rồi kiểm lại byte và trích nội dung PDF. Khi bỏ cả hai giả lập hoặc chỉ giả lập danh sách thiếu, tệp giữ nguyên. Kết thúc có `graph_equal True log 13`.

| Đầu vào sau cổng, thay từng điều kiện độc lập | Kết quả đo |
|---|---|
| Thiếu trình tự, V2-03, dịch 1 mm theo X, bỏ bước cuối | 4/4 `WorkflowGateError`, giữ tệp cũ |
| Khác phiên bản hoặc mã ống khi catalog có hai trường này | 2/2 chặn, giữ tệp cũ |
| Đối chứng fixture khớp | Ghi đè, `17.0 mm / 17.5 mm` |
| Catalog chỉ còn `units, items, catalog_kind`, trình tự có phiên bản và mã ống khác | Ghi đè, `17.0 mm / 17.5 mm` |
| Ống `VEND-SLV-1` trong catalog đổi cao 4 → 5 mm, trình tự giữ 4 mm | Ghi đè, `17.0 mm / 17.5 mm` |
| Catalog giữ 4 mm, trình tự dựng từ bản đối chiếu riêng cao 3 mm cùng mã | Ghi đè, `16.0 mm / 16.5 mm` |
| Giữ nguyên `ok.catalog_review`, chỉ đổi `kit.source` rồi gọi lại `build_drilling_sequence` | `simulated` và `unverified` ghi đè. `unknown` và `V2-03` bị chặn |
| Nguồn `OFF-CATALOG`, đổi mũi đầu thành `UNLISTED-P`, dài 26 thay vì 18 mm | Ghi đè, trích được cả hai chuỗi. Cữ bước đầu đổi 0,5 → 8,5 mm, hai `CatalogReview` vẫn bằng nhau |

Đếm các dòng chỉ chứa một số trong hai PDF đối chứng để kiểm cả ba bước, độc lập với dòng tóm tắt độ sâu.

```text
control {'17': 3, '17.5': 3, '16': 0, '16.5': 0, '0.5': 1, '8.5': 2, '9.5': 0}
diff_seq_height {'17': 0, '17.5': 0, '16': 3, '16.5': 3, '0.5': 0, '8.5': 0, '9.5': 2}
```

`ivn/drill_protocol.py:89–100,122–175` dựng lại trình tự và `ivn/guide.py:239–250` so với bản đối chiếu do bên gọi cung cấp. `real_plan.py:138–190,304–341` kiểm mã và Ø/L của implant, bỏ qua kiểm phiên bản khi thiếu, chỉ xét mã ống trong tập mã nếu có. Nguồn được lọc bằng chuỗi. Không có phép so hình học ống, nguồn và danh sách mũi với dữ liệu kit xác thực của ca. `real_unlock.py:253–267` nạp được catalog implant thiếu metadata kit. Đây là nguyên nhân các đối chứng nội bộ vẫn đạt.

Cần ràng buộc trình tự với bản kit của ca đã được đối chiếu đầy đủ, gồm phiên bản, nguồn, mã và hình học ống, mã mũi, vai trò, kích thước và chiều dài. Thiếu căn cứ thì từ chối trước renderer. `shell_logic.py:674–681` hiện gọi xuất chính thức không truyền trình tự, nên sau cổng sẽ gặp `MISSING_KIT`. Chưa chứng minh UI có đường xuất chính thức thành công, cũng không có bằng chứng vượt đồ thị chưa duyệt.

## P1 · Nội dung và hiển thị

### P1-1 · Nguồn bản nháp

`shell_logic.py:107–206,696–746` áp điều kiện demo, loại dữ liệu, khóa mẫu cho cả tự tìm, `drilling_sequence` và `drill_protocol_inputs`. Ép lại V2-03 trên phantom phòng khám và `SYNTHETIC_TEST` qua ba đường cho 6/6 `BLOCKED/MISSING_KIT`, 0 mã mũi, đồ thị giữ nguyên. Hai mẫu hợp lệ tự tìm đúng V2-03.

`ivn/report_data.py:419–444` nhận diện bằng tiền tố và từ khóa, nhận `simulation` nhưng bỏ sót `simulated`. Với phantom phòng khám có mã implant khớp, trỏ catalog tới tệp không tồn tại rồi truyền trực tiếp trình tự hoặc bộ bốn đầu vào. Cả hai đường đều in 3 bước với từng nguồn `simulated`, `unknown`, `unverified`, có `CHƯA DUYỆT`, thiếu `Kit mô phỏng` và `BLOCKED`. Đổi riêng nguồn thành `V2-03` thì cả hai bị chặn. Nên kiểm bằng nguồn đã liên kết với ca cho kit ngoài mẫu, tránh mở rộng danh sách từ khóa vô hạn.

### P1-2 · Glyph và dấu tiếng Việt

CoreGraphics dựng từng cặp trang tổng hợp cùng vị trí ở 2×, đếm pixel thang xám khác nhau. Mỗi cặp chỉ thay chuỗi kiểm tra. Dòng cuối là hai cách mã hóa cùng chữ, kỳ vọng 0.

| Cặp | Thuần Python | matplotlib | Qt trong Slicer 5.8.1 |
|---|---:|---:|---:|
| `≠` / `=` | 61 | 59 | 59 |
| `≤` / `<` | 68 | 86 | 125 |
| `≥` / `>` | 69 | 86 | 129 |
| `Ø4` / `O4` | 74 | 58 | 122 |
| `Ống dẫn` / `Ong dan` | 55 | 542 | 74 |
| `ĐƯỜNG KÍNH` / `DUONG KINH` | 68 | 1062 | 1469 |
| `A` / `B` | 78 | 118 | 156 |
| `Tiếng Việt` NFC / NFD | 2139 | 0 | 0 |

- Thuần Python, 144 nguyên âm thường và hoa với đủ thanh, `DdĐđ` và `≤≥≠Ø<>=`. Mỗi kiểu chữ có 155/155 mẫu raster riêng, 12.090 cặp kể cả ô trắng, 0 cặp trùng. Chênh nhỏ nhất 6 pixel thường và 5 pixel đậm. Phạm vi này không cho thấy ô trống hay ký tự cùng biến thành một hình vuông.
- Theo `ToUnicode → CID → GID` và đường nét phông nhúng trên 19 PDF Qt (gồm 4 PDF mẫu) và 16 PDF matplotlib, kiểm lần lượt 1.172 và 1.525 ánh xạ hiển thị. Không có GID 0, nét rỗng hay hai chuỗi khác nhau dùng chung đường nét. Bốn PDF Qt mẫu đều một trang, 0 pixel mực trong 4 pt cuối bên phải.
- `ivn/report_pdf.py:1051–1088,1208–1212` xét từng code point trước khi ghép dấu. Đầu vào `unicodedata.normalize("NFD", "Tiếng Việt")` cho `[!] Tie[U+0302][U+0301]ng Vie[U+0323][U+0302]t`. Lặp lại với `kit.source` hợp lệ trong mục khoan cũng xuất mã dấu. Cần chuẩn hóa NFC trước khi phân loại và ngắt dòng. Không quan sát thấy lỗi này ở hai bộ mẫu.

### P1-3 · Số ngoài hồ sơ

Dùng `_case_matching_plan()` có sẵn trạng thái duyệt tổng hợp. `APPROVED` làm mã chặn gây `ReportPDFError`. Lý do tự do `Độ sâu 987.65 mm` bị thay bằng mẫu, không còn số đó trong PDF. `Ø987.65 mm` và `R99` đứng riêng đều chuyển sang văn mẫu.

`ivn/report_guard.py:9` bỏ qua số sát chữ. Biểu thức bổ sung ở `ivn/report_pdf.py:517–519,542–579` loại cả dấu chấm và phẩy ngay sau số. Hồ sơ không chứa 99 hay 987,65. Cả hai lần `generate_report_pdf(require_approved=True)`, có và không có trình tự, đều trích lại được `Vị trí R99, cần xem lại. Đường kính Ø987.65.` trong phần giải thích. Cần phân biệt dấu câu kết thúc với dấu phân cách theo sau bởi chữ số.

```text
narr Vị trí R99 fallback True
narr Vị trí R99. fallback False
narr Vị trí R99, cần xem lại. fallback False
narr Đường kính Ø987.65. fallback False
narr Vị trí FDI99. fallback False
```

### P1-4 · Vị trí và kế hoạch

- Tái lập `implant` dài 12 mm, mã `SYNTH-12`, chóp cập nhật, phương án chọn dài 10 mm. Khi có trình tự, `ReportPDFError` chặn trước khi ghi. Không truyền tham số khoan, cùng hồ sơ vẫn sinh PDF chứa `SYNTH-12`, `12.0 mm` và `SYNTHETIC-4.0x10`. Kiểm tại `report_data.py:1009–1010` chỉ chạy khi yêu cầu bảng. Đường mặc định này đã có ưu tiên nguồn khác nhau từ trước.
- Với hồ sơ khớp implant, giữ `site_fdi=46`, thêm đúng một `implant_sites` có `fdi=16`, cùng plan, cùng ID phương án, `metrics={}`. `validate_case` và xuất với `require_approved=True, drilling_sequence=seq` đều qua. Hai nhãn FDI theo thứ tự là `['46', '16']`, các dòng chỉ chứa mã răng trong PDF là `['46', '16', '16', '16']`. `report_pdf.py:148–165` lấy FDI gốc, `report_data.py:243–260,653–729,1022–1023` chọn vị trí khác và chỉ so thông số plan. Cần kiểm một định danh vị trí và một kế hoạch nhất quán cho mọi phần trước khi vẽ.

## P2 · Biên số học, trình bày và nhãn

**P2-1.** `report_data.py:372–388,497–500,546–564` cho tiêu đề `Bảng trình tự mũi khoan phẫu thuật (BLOCKED · MISSING_KIT)`. Cảnh báo nghiên cứu chung vẫn có `ESTIMATED`. Với độ sâu tới chóp 17,5 mm, đối chiếu chiều dài làm việc của bước đầu với biên nghiêm ngặt trong `drill_protocol.py:155–175`.

| Chiều dài thử (mm) | Đáp án | Trạng thái và cữ đo ở cả bảng lẫn tóm tắt |
|---|---|---|
| 17.499999999999996 | Chặn | `INVALID_KIT []` |
| 17.5 | Chặn | `INVALID_KIT []` |
| 17.500000000000004 | 3.552713678800501e-15 | `SIMULATED_KIT` · `3.55e-15` |
| 17.54 | 0.04 | `SIMULATED_KIT` · `0.04` |

**P2-2.** Bảng ba cột 15/25/60%, 400 hàng, ô cuối của hàng đầu có 180 chữ W liền. Trích được 400 mã theo đúng thứ tự và đủ 180 chữ W ở cả ba bộ xuất. Raster 2× không có mực trong dải 4 pt ở mép phải trên cả 27 trang.

| Bộ xuất | Trang | Số tiêu đề cột |
|---|---:|---:|
| Thuần Python | 6 | 6 |
| matplotlib | 11 | 11 |
| Qt trong Slicer | 10 | 1 |

`shell_logic.py:228–249` dùng một hàng `th` ngoài `thead`. Cần lặp đầu bảng khi Qt ngắt trang. Với bảng khoan tám cột thật, `report_pdf.py:917–928,946–972` cho phép 48 ký tự trước khi ngắt ở cột hẹp, cỡ chữ tối thiểu 4,5 pt. Đổi riêng ref bước đầu thành 24 chữ W. Hộp chữ Agg trải từ x = 72,82 đến 176,50 pt, phủ hết bề ngang của `pilot` (152,31–168,15 pt). Với 180 chữ W, dựng PDF gốc và các đối chứng bỏ chữ từng ô nhưng giữ nguyên chiều cao hàng. Ở 4× có 142 pixel nét mã trùng vào 533 pixel tối của `pilot` (mức xám < 180, nền ≥ 230). Cần ngắt theo bề rộng thực của **từng ô**.

**P2-3.** `real_plan.py:89–135` và `shell_logic.py:124–174` dùng chuẩn Euclid của `implant_edit.py:180–187`. Dịch hai trục cùng 0,6 × 10⁻⁶ mm được nhận, cùng 0,8 × 10⁻⁶ mm bị loại. Đối chiếu từng phép với `same_as` ở ba đường kiểm trình tự, nháp trực tiếp và nháp bộ bốn. Các cột sau tương ứng 0,6×, 0,8×, 1 ULP dưới, bằng, 1 ULP trên mốc 10⁻⁶ mm cho dịch hoặc 10⁻⁷ cho thành phần ngang của trục đơn vị. Trục so theo toàn vector.

```text
diagonal [1, 0, 0, 0, 0]
platform [1, 1, 1, 1, 0]
axis [1, 1, 0, 0, 0]
pose checks 45
```

**Nhãn nháp ở API dùng chung.** `generate_report_pdf` với hồ sơ `draft_ai`, `clinician_approval.status=pending`, người và thời gian duyệt rỗng, in mã trạng thái và cảnh báo nghiên cứu. Thiếu hai nhãn tiếng Việt mà `export_draft_report` in trên đủ bốn lượt mẫu. Khi bật `require_approved=True`, bản nháp bị chặn, 0 tệp. Nên dùng chung nhãn chưa duyệt cho hai đường xuất nháp.

```text
generic draft [('draft_ai', 2), ('pending', 1), ('CHƯA DUYỆT', 0), ('BẢN NHÁP', 0), ('ESTIMATED', 4), ('RESEARCH ONLY', 3), ('NGHIÊN CỨU', 1), ('Cần bác sĩ xác nhận', 3)]
```

## Đối chiếu K14, dữ liệu và PDF

Phantom khớp kế hoạch với lip 1,5 mm cho 18,5/19 mm, cữ 1/3/3 mm. So `build_k14_sections` với phần K14 trong `build_report_sections` bằng so sánh toàn cấu trúc. Bảng của API K14 cũ bằng `build_drill_protocol_table`. So lần lượt tiêu đề, ghi chú, nhãn, giá trị, đầu bảng và ô với `extract_pdf_text_lines` sau chuẩn hóa NFC và bỏ khoảng trắng, cho phép đầu trang và tiêu đề lặp xen giữa. Khớp 305/305 phần tử theo thứ tự trên PDF matplotlib, gồm 52 ở mục khoan, 19 ở cảnh báo và 5 ở giới hạn. Đây là phép kiểm chuỗi hiển thị. Kiểm raster độc lập ở trên phát hiện các lỗi mà phép so chữ bỏ sót.

Trên hai mẫu, chạy `scripts/slicer_report_drill_pdf_check.py:main` qua trình kiểm tạm. Ghi nhận đầu ra của hàm dựng trình tự và đầu vào bộ vẽ, gọi lại nguyên hàm gốc. Đối chiếu mục khoan với K14 dựng trong bộ nhớ từ plan, FDI hiển thị và frame `CBCT_LPS`, kiểm `asdict` của từng bước, thứ tự, cờ yêu cầu bác sĩ xác nhận và trạng thái. Qt/MRML thực hiện Bước 4 → 7 → 9, kéo pose qua MRML và bấm xuất. PythonSlicer dùng pose từ cung hàm. Mỗi runtime kiểm thêm bản bị chặn do thiếu kit. Không có ca nào được duyệt.

- Bốn lượt có trình tự đều khớp 87/87 phần tử, bốn bản bị chặn khớp 46/46, tổng 532/532. Mỗi lượt đều có `missing_indices [] U+escapes 0 replacement 0`. Có nhãn bản nháp, `CHƯA DUYỆT`, `ESTIMATED`, `RESEARCH ONLY`, `NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG`. Mục bị chặn có `BLOCKED · MISSING_KIT`, không có bước khoan.
- Fixture V2-03 cho sâu danh định 10 + 3 + 4 + 0 = 17 mm, tới chóp 17 + 0,5 = 17,5 mm. Cữ bằng dài làm việc trừ 17,5 mm. Dưới đây là tám trường theo thứ tự bước, mã, loại, Ø, dài làm việc, sâu danh định, sâu tới chóp, cao cữ. Đơn vị kích thước là mm.

```text
ROWS [['1', 'sim-P', 'pilot', '2', '18', '17', '17.5', '0.5'], ['2', 'sim-T', 'twist', '2.5', '26', '17', '17.5', '8.5'], ['3', 'sim-F', 'final', '3', '26', '17', '17.5', '8.5']]
K14_equal True legacy_table_equal True rows_equal True steps= 3 depths= [(17.0, 17.5, 0.5), (17.0, 17.5, 8.5), (17.0, 17.5, 8.5)]
```

## BSP-M9-01 · Nguồn đối chiếu

Đối chiếu E15/E16 trong `~/Desktop/implant/parity_audit/ALGORITHM_TRANSFER_MATRIX.csv`, `BSR-REPORT-DRILL` và ghi chú R-08 §5, R-31. Nguồn BSR dưới `/Users/dinhphuhuy/Desktop/blue/` gồm các mục sau.

1. `x/kb/findings/K12_registration_report.md` B6–B7 và `x/kb/K3_guide_dossier.md` E16–E17 phân biệt bảng implant, bảng theo kit và xác nhận xem báo cáo.
2. `x/tech/functions.sqlite`, module `BlueSkyPlan.exe_7427C8405226`. `0x1407c4190` cho tám trường số implant/răng, mã implant, Ø, chiều cao, loại khoan, mã ống kim loại, độ sâu, chiều dài mũi dài nhất. So với `0x1407c15d0`, đường `0x1407bebe0 → 0x1407c16e0 → 0x140974d90` và cảnh báo `0x1405eb930`. `0x1407d4410` có cảnh báo dùng kit hiện hành khi kit thiếu. Không suy ra kit thực được xuất từ chuỗi cảnh báo.
3. `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_handpieces.xml` có chiều dài tay khoan, `BlueSkyPlan4_ChangeLog.txt:805,1572` ghi lịch sử kit lỗi và thiếu trình tự. Kiểm `x/tools/output/inventory/all_files.csv`. Đọc trực tiếp `BlueSkyPlan/BlueSkyPlan4/wizard.xml` trong `01_Original_Archive-004.7z` bằng `tar -xOf`, thấy `saveProjectGuideAndReport` ở STLMODEL, CTMODEL, IMPRESSIONCT và IMPRESSIONCT_MARKERS. Xác nhận có `CNNRuntime/models/models.xml` trong danh mục kho.

Quét mã `.py/.ts/.rs` của 13 repo dưới `/Users/dinhphuhuy/Desktop/implant/opensource/`. Đọc `Dental-CBCT-Viewer/src/core/pdfExport.ts:74–89,195–251` về nhúng Unicode, ngắt trang, thông số ống, offset và cảnh báo, `Dental-CBCT-Viewer/src/core/guideValidate.ts:20–30` về phần vượt chóp riêng, `dentistry-implant-planner/dentistry/implants.py:1–20,66–77` về giới hạn suy ra kit từ Ø/L và `plan_safety.py:44–89` về bất định theo cấu trúc. Không lấy ngưỡng OSS thay dữ liệu kit.

V2-41 phân bố thông tin implant và ống trong phần tóm tắt, bảng tám cột mô tả **từng bước**. K14 chỉ in cột mũi dài nhất khi plan cung cấp thông tin kích hoạt bảng cũ (`report_data.py:347–369`). Không có nhãn tổng hợp mũi dài nhất trên mẫu chỉ có trình tự. Chiều dài từng bước không chứng minh được chiều dài tối đa của toàn kit. Chưa đủ căn cứ nâng BSP-M9-01 khỏi L5.

## Phạm vi và nhật ký kiểm tra

`git diff 112f7aa..HEAD` có 8 tệp, 3.113 dòng thêm, 47 dòng bỏ, gồm báo cáo cũ. `git diff --check` sạch. Bộ xuất là `ivn/report_pdf.py`. Không có `ivn/pdf_export.py` ở HEAD. `ivn/drill_protocol.py` là phụ thuộc không đổi. `git merge-tree --write-tree main HEAD` tại `main=74129d47ceb3b11bd77d985e4eeda0695dc98d32` trả `b6245b4eb057e58f0912c0cb94cd28d60aeff3ef`, exit 0. So cây này với HEAD không thấy khác biệt ở các mô-đun báo cáo, kit, cổng và pose đã kiểm. Chạy kiểm thử trên HEAD, không merge.

Dùng `/Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py` tuần tự. Lượt đầu sandbox chặn `top` trước khi pytest khởi động. Chạy lại qua khóa ngoài sandbox, `--kind python --wait`, `PYTHONPATH="$PWD"`, một luồng cho OpenBLAS, OMP, MKL, vecLib, NumExpr, VTK và ITK. Dùng `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q -n 1` với 22 tệp sau, cache riêng.

```text
tests/test_v2_41_report_drill_pdf.py
tests/test_report_pdf.py
tests/test_report_k14.py
tests/test_v2_29_drill_protocol.py
tests/test_v2_38_final_parity_and_p2.py
slicer/ImplantVN/tests/test_slicer_shell.py
slicer/ImplantVN/tests/test_v2_ux_chairside.py
slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py
slicer/ImplantVN/tests/test_real_chain_e2e.py
slicer/ImplantVN/tests/test_real_unlock.py
tests/test_audit_a1121_22.py
slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py
tests/test_ekb_report.py
tests/test_check_wp_gate.py
tests/test_core.py
tests/test_cost_extra.py
tests/test_explain.py
tests/test_k11h_closing.py
tests/test_run_demo.py
tests/test_schema.py
tests/e2e/test_e2e_full_chain.py
tests/e2e/test_e2e_r46_r16.py
```

Hai runtime Slicer đều qua `--kind slicer --wait`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Slicer dùng `--no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImplantVN"`. Trích log cuối, đường dẫn đầu tiên là `ivn.__file__` từ .venv.

```text
/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241R/ivn/__init__.py
bringing up nodes...
bringing up nodes...

........................................................................ [ 13%]
........................................................................ [ 26%]
........................................................................ [ 39%]
........................................................................ [ 52%]
........................................................................ [ 65%]
........................................................................ [ 78%]
........................................................................ [ 91%]
.............................................                            [100%]
549 passed in 120.02s (0:02:00)

3.9.10 (main, Mar  2 2025, 20:45:04)  /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241R/ivn/__init__.py PythonSlicer
[V2-41] real_lower PythonSlicer PASS pdf=11557B lines=43 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9959B real_export=BLOCKED ReviewGraph=unchanged
[V2-41] real_upper PythonSlicer PASS pdf=11376B lines=43 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9780B real_export=BLOCKED ReviewGraph=unchanged

3.9.10 (main, Mar  2 2025, 20:45:04)  /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241R/ivn/__init__.py Slicer 5.8.1
[V2-41] real_lower Slicer PASS Qt/MRML=True pdf=29290B lines=93 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=25703B real_export=BLOCKED ReviewGraph=unchanged
[V2-41] real_upper Slicer PASS Qt/MRML=True pdf=29154B lines=93 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=25553B real_export=BLOCKED ReviewGraph=unchanged

$ python scripts/check_portability.py
OK: 0 portability violations found.
$ python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
Windows readiness: 256 files, 0 findings (advisory)
$ python scripts/check_wp_gate.py --repo "$PWD" --wp V2-41 --base 112f7aa
OK: WP V2-41 passed anti-shortcut & anti-overfit gate.
```

Mức kiểm chứng là kỹ thuật trên macOS, gồm phantom và hai bộ mẫu BlueSky tại chỗ dùng kit mô phỏng. Chỉ chạy bộ pytest liên quan. Chưa kiểm Windows thực, kit hãng, ca phòng khám hay nghiệm thu lâm sàng. Không đưa ảnh, PDF mẫu, binary hoặc dữ liệu gốc vào git.

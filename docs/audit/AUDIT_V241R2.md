VERDICT: FAIL

# Tái kiểm độc lập V2-41 · BSP-M9-01

16/12/2026 · Codex · `team/AUDIT-V241R2` · kiểm `d9e7ffdbabbb42ac478785e2973051fe7ffc9d23` từ `team/V2-41`.

**Đề nghị giữ V2-41 trước khi merge.** Các đầu vào lỗi nêu đích danh trong [AUDIT_V241R](AUDIT_V241R.md) đã được chặn hoặc hiển thị đúng. Hai mục còn mở khi thay đổi một điều kiện trong cùng phép thử. **P0-1** cho ghi số liệu kit thiếu căn cứ từ catalog sau cổng duyệt giả lập. **P1-4** cho in hai trục implant vuông góc trong cùng PDF khi bỏ bảng khoan. P1-1, P1-2, P1-3 và P2-2 đạt trong phạm vi dưới đây.

## P0-1 · Còn mở ở đối chiếu catalog

Dùng `_synthetic_bundle`, `_write_vendor_catalog`, `KIT_VENDOR`, `SLEEVE_PLAIN` của `tests/test_v2_41_report_drill_pdf.py`. Nạp phantom `LOCAL_CLINIC_CBCT` qua `load_real_bundle` với định danh, IOS và hash tổng hợp như lần trước. FDI 46, `VEND-4010`, Ø4 × 10 mm, platform (16,16,16), trục (0,0,−1), pose Bước 8 trùng hiện tại. Ghi JSON qua `ENV_CATALOG_FILE`, đặt trước đúng tệp `*_APPROVED_VALUES.pdf` chứa `b'unchanged'`, đếm lời gọi `ivn.report_pdf.render_sections_pdf` bằng `wraps` giữ nguyên renderer.

Giữ cổng gốc hoặc chỉ giả lập `real_missing(9) → []` đều cho `WorkflowGateError render 0 unchanged True` ngay với kit khớp. Các thử nghiệm sau cổng giả lập thêm `can_export_report() → True`. Giữ nguyên `_require_export`, đọc catalog, dựng trình tự, `evaluate_current` và ghi PDF. Kết thúc `graph_equal True log 13`. Không duyệt artifact.

| Thử sau cổng, thay độc lập từng đầu vào | Kết quả |
|---|---|
| Thiếu trình tự, kit V2-03, dịch X 1 mm, bỏ bước cuối, sai phiên bản, sai mã ống | 6/6 chặn |
| Thiếu tệp, chỉ còn `units/items/catalog_kind` kèm sai phiên bản và mã ống, bỏ riêng `catalog_version`, `components` hoặc `drill_kits` | 5/5 chặn |
| Cùng `VEND-SLV-1`, catalog cao 5 thay 4 mm hoặc trình tự đối chiếu riêng cao 3 thay 4 mm | 2/2 chặn |
| Dùng lại `good.catalog_review`, đổi nguồn thành `simulated`, `unverified`, `unknown`, `V2-03`, `OFF-CATALOG`, `Vendor IFU other` | 6/6 chặn |
| `UNLISTED-P` dài 26 thay 18 mm với `OFF-CATALOG` hoặc giữ nguồn hãng, chỉ đổi chiều dài 18 → 26, catalog ghi [18,25] thay [18,26] | 4/4 chặn |
| Khớp đủ metadata, ống, tay khoan, cữ và danh sách mũi | `control EXPORTED render 1 unchanged False bytes 72415` |

Tất cả 23 lượt chặn đều cho `WorkflowGateError render 0 unchanged True`. Đối chứng có đủ ba dòng `VEND-P20/VEND-T25/VEND-F30`. Danh định 10 + 3 + 4 = 17 mm, tới chóp 17 + 0,5 = 17,5 mm. Cữ 18 − 17,5 = 0,5 mm và 26 − 17,5 = 8,5 mm. Đếm các dòng số trích nguyên văn được `{'17': 3, '17.5': 3, '16': 0, '16.5': 0, '0.5': 1, '8.5': 2}`.

**Phản ví dụ quyết định.** Giữ nguyên ba mũi, nguồn, ống và chính đối tượng `good.catalog_review`. Đặt `drill_kits[0].available_drill_lengths_mm=[18,26,null]`. Gọi lại `build_drilling_sequence` với `replace(KIT_VENDOR, available_drill_lengths_mm=(18,26,x))`. Cùng tệp catalog cho phép cả hai giá trị không có trong tệp. PDFKit đọc lại được cả hai kết quả. Ba bước vẫn sâu 17/17,5 mm.

```text
longest_30 EXPORTED render 1 unchanged False bytes 72417
computed ['Chiều dài mũi dài nhất trong bộ kit:', '30 mm']
longest_35 EXPORTED render 1 unchanged False bytes 72416
computed ['Chiều dài mũi dài nhất trong bộ kit:', '35 mm']
```

`slicer/ImplantVN/ImplantVNLib/logic/real_plan.py:273–287` so độ dài danh sách trước khi lọc bỏ giá trị sai kiểu. `zip` bỏ phần đuôi chưa đối chiếu, thậm chí `all` nhận dãy rỗng với `[false,"bogus"]`. `[18,null]` và `[18,"25"]` cũng ghi đè với kit [18,26]. `ivn/report_data.py:556` in `max` từ kit bên gọi. Cần từ chối từng phần tử thiếu, sai kiểu hoặc không hữu hạn trước khi so đủ hai danh sách.

Kiểm chéo lại với phần tử cuối là số thật 30 hoặc 35. Hai cặp khớp xuất được, hai cặp chéo đều chặn, thay số cuối bằng `null` lại xuất được cả hai. Hai biên khác của cùng phép đối chiếu cũng chưa đóng.

- **Trùng mã ống.** `real_plan.py:219–233` chọn bản ghi đầu tiên. Cùng hai ống `VEND-SLV-1` cao 4 và 3 mm, thử cả hai trình tự trên mỗi thứ tự. Với [4,3] chỉ bản 4 mm ghi đè (`72418` B, ba lần 17/17,5 mm). Đảo thành [3,4] chỉ bản 3 mm ghi đè (`72328` B, ba lần 16/16,5 mm). PDFKit xác nhận hai cặp độ sâu. Cần từ chối mã có hình học mâu thuẫn trước khi chọn.
- **Thiếu phiên bản.** `real_plan.py:209–214` dùng `version` thay `catalog_version`, trong khi `ivn/catalog.py:421–424` so đúng khóa `catalog_version`. Thêm `version="vendor-2026.1"` và lần lượt bỏ `catalog_version`, đặt `null`, `""`, `false` đều cho `EXPORTED render 1 unchanged False` (4/4). Yêu cầu chặn 100% khi thiếu `catalog_version` chưa đạt.

## P1 · Nội dung PDF

**P1-1 đạt.** Cùng phantom ở chế độ demo, trỏ catalog tới tệp vắng. Truyền cả `drilling_sequence` lẫn `drill_protocol_inputs=(plan,sleeve,kit,review)` qua `export_draft_report`. Với `simulated/unknown/unverified` có 6/6 `BLOCKED MISSING_KIT tables 0 leaks []`. Thêm `OFF-CATALOG` và nguồn fixture gốc đạt 4/4. PDF có `CHƯA DUYỆT`, không có ba mã mũi hay cặp độ sâu. `draft graph_equal True`.

**P1-2 đạt.** CoreGraphics thang xám 2×, mỗi cặp đổi đúng chuỗi tại cùng vị trí. Theo thứ tự `≠/=`, `≤/<`, `≥/>`, `Ø4/O4`, `Ống dẫn/Ong dan`, `Tiếng Việt` NFC so với `unicodedata.normalize("NFD", "Tiếng Việt")`. Bộ thuần Python trích đủ 12/12 chuỗi, không có `[U+03xx]` và hai bản NFC/NFD giống từng byte.

```text
pure diff2x [61, 68, 69, 74, 55, 0] escapes 0 tokens 12
mpl diff2x [59, 86, 86, 58, 542, 0] escapes 0 tokens 12
qt diff2x [59, 125, 129, 122, 74, 0]
```

**P1-3 đạt.** Gọi `generate_report_pdf(require_approved=True)` trên fixture tổng hợp `_case_matching_plan()` có sẵn trạng thái duyệt, có và không có trình tự. Thử riêng `Vị trí R99, cần xem lại. Đường kính Ø987.65.`, `Vị trí FDI99.` và hai vế của câu đầu. 8/8 `fallback True verbatim False leak []`, trích đủ `SAFE_NARRATIVE_FALLBACK`. PDFKit cũng không thấy R99, FDI99 hay 987.65. Đối chứng `Vị trí R46, trụ Ø4.0 mm, dài L10 mm.` giữ nguyên 2/2.

**P1-4 còn mở.** Cả hai đường trên đều chặn thay đồng thời mã và dài thành `SYNTH-12`/12 mm, đổi riêng mã, dài, Ø hoặc thêm một `implant_sites[0].fdi=16` khi `site_fdi=46`. Tổng 10/10 `ReportPDFError`, `render 0 unchanged True`. Đối chứng 46/46 xuất được 2/2.

Giữ mã, kích thước và platform (0,0,−21). Chỉ đổi `implant.axis_lps=[1,0,0]`, chóp tương ứng `[10,0,-21]`, giữ phương án chọn trục (0,0,−1), không khai `implant_sites`. `validate_case` qua. Khi bỏ bảng khoan, PDFKit xác nhận PDF bốn trang có cả hai trục lệch 90°. Dịch riêng platform và chóp 10 mm theo X cũng được nhận ở đường mặc định. Có bảng khoan thì chặn cả hai.

```text
plan 0 axis EXPORTED 86625 render 1 unchanged False
axis [1.0, 0.0, 0.0] k14 ['[0, 0, -1]; 0.0 độ so với trục S']
plan 1 axis ReportPDFError  (axis_lps) render 0 unchanged True
plan 0 default_shift EXPORTED 86623 render 1 unchanged False
plan 1 default_shift ReportPDFError  (platform_lps) render 0 unchanged True
```

`ivn/report_data.py:694–695,743–744,1064` bỏ toàn bộ so pose khi không có bảng và vị trí tường minh. `ivn/report_pdf.py:352–354` lấy trục từ implant, K14 lấy trục của phương án chọn. Cần dùng cùng kế hoạch đã kiểm tra ở mọi mục, giới hạn ngoại lệ cho chỉnh sửa có căn cứ. Ca EKB R16 tại `tests/e2e/test_e2e_r46_r16.py:1758–1778` chỉ dịch 0,25 mm, giữ nguyên trục.

## P2-2 · Đạt trong phạm vi đo

Matplotlib dùng bảng khoan tám cột, ref rộng 15%, vai trò 12%. So PDF gốc với ba bản ẩn riêng chữ W, `pilot` hoặc cả hai sau dàn trang. CoreGraphics 4×, điểm nét < 180 trên nền ≥ 230. Kiểm riêng hai đầu trên bảng ba bước rồi quét mọi độ dài nguyên 24–180. Trích đúng từng độ dài và đủ 157 chữ `pilot`.

```text
short pages 1 W_px 3080 pilot_px 533 overlap_px 0 beyond_ref_px 0
long pages 1 W_px 23112 pilot_px 533 overlap_px 0 beyond_ref_px 0
sweep matched True refs 157 Ws 16014 pilots 157
sweep pages 23 W_px 2071760 pilot_px 83915 overlap_px 0 beyond_ref_px 0
Qt-table 1250 11 59213
Qt PDFKit pages 11 headers [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] rows 400 ordered true W 180
```

Qt trong Slicer 5.8.1 dùng `shell_logic._render_draft_pdf`, 400 hàng, cột 15/25/60%, 180 chữ W ở hàng đầu. Từng đối tượng trang đều có đúng một bộ `COL_IDX/COL_NAME/COL_VAL` trước dữ liệu. PDFKit tách dấu gạch dưới khi trích chữ, kiểm riêng ba cặp từ trên từng trang. Số hàng lần lượt 34, chín trang × 40 và 6.

## Hồi quy và ranh giới kiểm chứng

`git diff 112f7aa..HEAD` tại `d9e7ffd` có `10 files changed, 3905 insertions(+), 51 deletions(-)`, `git diff --check` sạch. `git merge-tree --write-tree main HEAD` với `main=74129d4` trả `f23fcf386cca6dc39e8c519f6e611c65ffd5c790`, exit 0. So cây này với HEAD không có thay đổi ở các mô-đun báo cáo, catalog, kit, pose, cổng và script được kiểm. Chạy trên HEAD, không merge.

Dùng `resource_guard.py --kind python --wait` cho pytest và PythonSlicer, `--kind slicer --wait` cho Slicer Qt. Sau `--` dùng `env PYTHONPATH="$PWD" LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Chạy `.venv/bin/python -m pytest -q -n 1` đúng 22 tệp liệt kê ở [nhật ký lần trước](AUDIT_V241R.md#phạm-vi-và-nhật-ký-kiểm-tra). `scripts/slicer_report_drill_pdf_check.py` dùng pose cung hàm ở PythonSlicer và Bước 4 → 7 → 9, kéo pose, bấm xuất trong Slicer 5.8.1. Ba runtime đều nạp đúng worktree.

```text
/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241R2/ivn/__init__.py
549 passed in 150.90s (0:02:30)
[V2-41] real_lower PythonSlicer PASS pdf=11693B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9959B real_export=BLOCKED ReviewGraph=unchanged
[V2-41] real_upper PythonSlicer PASS pdf=11510B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9779B real_export=BLOCKED ReviewGraph=unchanged
[V2-41] real_lower Slicer PASS Qt/MRML=True pdf=29367B lines=95 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=25634B real_export=BLOCKED ReviewGraph=unchanged
[V2-41] real_upper Slicer PASS Qt/MRML=True pdf=29219B lines=95 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=25557B real_export=BLOCKED ReviewGraph=unchanged
AST_39_OK 7
$ python scripts/check_portability.py
OK: 0 portability violations found.
$ python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
Windows readiness: 256 files, 0 findings (advisory)
$ python scripts/check_wp_gate.py --repo "$PWD" --wp V2-41 --base 112f7aa
OK: WP V2-41 passed anti-shortcut & anti-overfit gate.
```

Đọc lại bốn PDF Qt tại chỗ. Cả hai bản nháp có ba mã mũi và 26 mm. Hai bản thiếu kit có `BLOCKED · MISSING_KIT` ở mục khoan, không có ba mã hay 26 mm. Cả bốn có `escapes 0 replacement 0`. PDF nháp chung trên phantom có một nhãn `BẢN NHÁP` và một `CHƯA DUYỆT`.

Đối chiếu E15/E16 và `BSR-REPORT-DRILL` với `~/Desktop/blue/x/kb/K3_guide_dossier.md`, `x/tech/functions.sqlite` (BlueSkyPlan.exe `0x1407c4190` có trường chiều dài mũi dài nhất, `0x1407d4410` xử lý kit), `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt`, `BlueSkyPlan4_handpieces.xml` và `01_Original_Archive-004.7z` → `BlueSkyPlan/BlueSkyPlan4/wizard.xml` (`saveProjectGuideAndReport`). Trong `~/Desktop/implant/opensource/`, `Dental-CBCT-Viewer/src/core/pdfExport.ts:74–89,195–251` xử lý Unicode, phân trang và thông số ống, `dentistry-implant-planner/dentistry/implants.py:9–17,69–74` nêu giới hạn của kích thước chung. Không suy ra nguồn kit từ Ø/L.

Mức kiểm chứng kỹ thuật trên macOS với phantom và hai bộ mẫu BlueSky dùng kit mô phỏng. Chỉ chạy bộ pytest liên quan. Chưa kiểm Windows thực, kit hãng, ca phòng khám, xuất chính thức qua chuỗi duyệt thật hay nghiệm thu lâm sàng. Chỉ lưu báo cáo vào Git.

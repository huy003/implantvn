VERDICT: FAIL

# Kiểm chéo độc lập V2-41 vòng 3 · BSP-M9-01

16/12/2026 · Codex · `team/AUDIT-V241R3` · kiểm `8b88a13719fcea5df9b0895415f13ebf0998c039` của `team/V2-41`.

**Đề nghị giữ V2-41 trước khi merge.** Bản vá chặn đúng các ví dụ gốc của [vòng 2](AUDIT_V241R2.md). Hai nhóm phản ví dụ mới vẫn cho ghi đè PDF.

| Mức | Kết luận | Tác động quan sát được |
|---|---|---|
| P0-1 | Còn mở ở biên A và B. Biên C đạt. | Hai ống trùng `ref` có thể lọt qua đối chiếu sau cổng giả lập. Độ sâu in trên cả ba dòng thay đổi 1 mm. Hoán vị danh sách cũng được nhận trái tiêu chí vòng 3. |
| P1-4 | Chặn sai trục, sai chóp và dịch quá mức. Còn mở ở chứng cứ EKB. | PDF không có bảng khoan nhận hash rỗng, hash của ca khác và cả tọa độ khác bản ghi đã kiểm hash. |
| P2 | Sai loại ngoại lệ khi số nguyên quá lớn | Ba lượt ném `OverflowError` trước khi vẽ. Tệp đích nguyên vẹn. |

## P0-1 · Phép thử xuất sau cổng

Dùng `_synthetic_bundle`, `_write_vendor_catalog`, `KIT_VENDOR`, `SLEEVE_PLAIN` từ `tests/test_v2_41_report_drill_pdf.py`. Nạp phantom `LOCAL_CLINIC_CBCT` qua `ShellSession.load_real_bundle` với định danh, IOS, mask và hash tổng hợp. FDI 46, `VEND-4010`, Ø4 × 10 mm, platform (16,16,16), trục (0,0,−1), pose Bước 8 trùng hiện tại. Ghi từng JSON vào tệp do `ENV_CATALOG_FILE` trỏ tới. Trước mỗi lượt đặt `b'unchanged'` tại đúng `report_<case_key>_APPROVED_VALUES.pdf`, đếm lời gọi `ivn.report_pdf.render_sections_pdf` bằng `wraps` và đọc lại tệp.

Giữ nguyên cổng, rồi chỉ giả lập `real_missing(9) → []`, cả hai đều chặn kit khớp. Để kiểm lớp đối chiếu tiếp theo, giả lập thêm `gate.can_export_report() → True`. Gọi `export_real_report` nguyên bản, giữ kiểm pose, dựng lại trình tự, đọc catalog, tính và vẽ thật. Không chuyển trạng thái duyệt. Lượt chính có 103 phép thử gồm 76 `WorkflowGateError`, 24 lần xuất kể cả đối chứng và 3 `OverflowError`. Mọi lượt lỗi đều có `render 0 unchanged True`, thư mục không phát sinh tệp khác. Kiểm đồ thị sau từng lượt cho `graph_equal True log 13`.

### B · Cùng mã ống, khác chiều cao

Với hai `component="sleeve"` cùng `ref="VEND-SLV-1"`, cả [4,3], [3,4] và [4,4] mm đều chặn khi thử lần lượt trình tự cao 4 và 3 mm (6/6). Thêm riêng `catalog_ref` bằng `"OTHER"`, `""` hoặc `123` vào bản ghi thứ hai. Thử hai thứ tự [4,3] và [3,4] với trình tự khớp bản ghi đầu. **6/6 ghi đè**.

Kiểm bổ sung giữ nguyên [4,3] và cả hai `ref`. Chỉ chuyển trường `catalog_ref="OTHER"` từ phần tử 0 sang 1. Dùng hai trình tự đã tạo với `catalog_review` tương ứng từ catalog sạch. Gọi riêng `ivn.catalog.review_catalog` với từng kế hoạch và chính JSON đang trên đĩa. Cả 4 lượt báo `CatalogError Loại hoặc ref catalog không hợp lệ hoặc trùng`. Đường xuất lại nhận một trình tự cho mỗi tệp. PDFKit đọc lại hai PDF, mỗi tệp hai trang.

```text
fixed_alias0_seq4 WorkflowGateError render 0 unchanged True Hình học ống dẫn không khớp catalog thật (height_mm)
fixed_alias0_seq3 EXPORTED render 1 unchanged False bytes 72346
1 VEND-P20 pilot 2 18 16 16.5 1.5
2 VEND-T25 twist 2.5 26 16 16.5 9.5
3 VEND-F30 final 3 26 16 16.5 9.5
fixed_alias1_seq4 EXPORTED render 1 unchanged False bytes 72438
fixed_alias1_seq3 WorkflowGateError render 0 unchanged True Hình học ống dẫn không khớp catalog thật (height_mm)
1 VEND-P20 pilot 2 18 17 17.5 0.5
2 VEND-T25 twist 2.5 26 17 17.5 8.5
3 VEND-F30 final 3 26 17 17.5 8.5
```

`slicer/ImplantVN/ImplantVNLib/logic/real_plan.py:165–174,245–257` trả `None` khi hai khóa mâu thuẫn rồi lọc mất bản ghi trước khi đếm trùng. `ivn/catalog.py:361–377,410–430` lập chỉ mục theo `(component, ref)` và bắt được lỗi. Cần từ chối định danh ống lỗi và kiểm trùng trên catalog hiện hành trước khi chọn ống.

**Kit.** Nhân đôi nguyên bản, đổi chiều dài đầu mũi hoặc phiên bản ở một bản và đảo thứ tự đều chặn (5/5). Giữ `kit_ref="VEND-KIT-1"` ở cả hai, đổi riêng `implant_ref` hoặc `sleeve_ref` của bản thứ hai thành `OTHER` thì xuất 2/2. `real_plan.py:275–292` kiểm duy nhất bộ ba khóa. Tiêu chí vòng 3 yêu cầu duy nhất theo mã kit. Hai lượt này giữ nguyên số đo.

### A · Chiều dài và danh sách mũi

| Biến đổi độc lập | Kết quả |
|---|---|
| `[18,26,null]` với kit (18,26,30) và (18,26,35), `[18,null]`, `[18,"25"]`, `[false,"bogus"]`, rỗng, trùng lệch kit, đảo kèm giá trị sai, NaN, ±Inf, 0, −5 ở vị trí thứ hai hoặc cuối | 22/22 chặn |
| Chiều dài cuối 30 và 35, ghép chéo hai kit | 2/2 chặn. Ghép đúng xuất 2/2, trích đúng `30 mm` và `35 mm` |
| `diameter_mm` và `working_length_mm` của mũi đầu, mỗi trường thử null, false, chuỗi số đúng giá trị, `"25"`, `"bogus"`, NaN, ±Inf, 0, −5 | 20/20 chặn |
| `drills` rỗng, thiếu, thêm, lặp mã, phần tử sai kiểu, đảo kèm lỗi. Đảo riêng `sequence.steps` | 11/11 và 1/1 chặn |
| Chỉ đảo `[18,26]`, thử cả năm hoán vị khác của `[18,26,30]`, giữ kit chuẩn | **6/6 ghi đè** |
| Chỉ hoán vị ba bản ghi `drills` trên đĩa, giữ kit và các bước chuẩn | **5/5 ghi đè** |
| Thêm trùng đồng thời ở catalog và kit thành `[18,18,26]` hoặc `[18,26,26]` | **2/2 ghi đè** |

```text
length_n30 WorkflowGateError render 0 unchanged True Danh sách chiều dài mũi khả dụng không khớp catalog thật
length_n35 WorkflowGateError render 0 unchanged True Danh sách chiều dài mũi khả dụng không khớp catalog thật
orderL_26_18 EXPORTED render 1 unchanged False bytes 72438
orderD_ftp EXPORTED render 1 unchanged False bytes 72438
bothDup_1 EXPORTED render 1 unchanged False bytes 72439
control EXPORTED render 1 unchanged False bytes 72438
control refs ['VEND-P20', 'VEND-T25', 'VEND-F30'] cells {'17': 3, '17.5': 3, '16': 0, '16.5': 0, '0.5': 1, '8.5': 2, '1.5': 0, '9.5': 0} max ['26 mm']
```

`real_plan.py:303–312,336–381` sắp xếp hai phía, chỉ kiểm trùng mã mũi. `ivn/guide.py:197–206` sắp chiều dài từ khi tạo kit. `ivn/drill_protocol.py:161–174` dựng bước theo đường kính tăng. Để đáp ứng tiêu chí chặn hoán vị, cần kiểm thứ tự gốc của catalog trước khi sắp và từ chối chiều dài lặp. PDFKit xác nhận `orderD_ftp` (final, twist, pilot) vẫn in pilot, twist, final. Các hoán vị vi phạm yêu cầu chặn ghi, chưa thấy sai số đo do riêng thứ tự.

Đối chứng khớp đủ có nhãn `ESTIMATED` và `RESEARCH ONLY`. Ba dòng đúng như phép tính 10 + 3 + 4 = 17 mm, tới chóp 17 + 0,5 = 17,5 mm. Cữ 18 − 17,5 = 0,5 mm và 26 − 17,5 = 8,5 mm. Đổi sang ống 3 mm cho 16 và 16,5 mm, cữ 1,5 và 9,5 mm, đúng các ô đã trích ở biên B.

### C · Phiên bản đạt

Giữ `version="vendor-2026.1"`, lần lượt bỏ `catalog_version`, đặt `null`, `""`, `"   "`, `false`, `123`, `" vendor-2026.1 "`. Cả 7/7 cho `WorkflowGateError render 0 unchanged True`. `real_plan.py:238–243` yêu cầu đúng khóa.

## P1-4 · Báo cáo không có bảng khoan

Gọi `generate_report_pdf(require_approved=True, drilling_sequence=None)` trên `_case_matching_plan()` và bản sao JSON tổng hợp R16/R46 từ chính lượt pytest bên dưới. Không khai `implant_sites`. Kiểm `validate_case`, đặt tệp đích và đếm renderer như trên. Tất cả 49 đầu vào qua schema, 30 lượt bị chặn trước khi vẽ, 19 lượt ghi PDF gồm cả đối chứng và thử sát biên. Hai lượt kiểm chéo bật thêm `include_drill_protocol=True`. Dữ liệu truyền vào không đổi.

**Đã chặn đúng.** Trên fixture trục (0,0,−1) và R46 có EKB, đổi trục 90°, 1° hoặc 180° và tính lại chóp theo trục mới. Thử riêng chóp lệch X 0,1 mm, chỉ đổi trục 90° giữ nguyên chóp, dịch cả platform và chóp 10 hoặc 0,6 mm theo X. Cả 14/14 cho `ReportPDFError render 0 unchanged True`. Dịch X 0,25 mm không EKB cũng chặn.

Với R16, bỏ ghi chú, thiếu một trong hai chuỗi `EKB` và `last_hash=`, bỏ các artifact hoặc bỏ cả hai nguồn đều chặn (5/5). Dịch X 0,6 mm, dịch đồng thời X và Y mỗi trục 0,4 mm, lệch trục 1°, sai chóp 0,1 mm hoặc bật mục khoan đều chặn. Với hash rỗng, đổi trục, dịch 0,6 mm hoặc bật mục khoan cũng chặn (3/3).

**Còn mở.** Kiểm độc lập `KnowledgeBase.verify()` trên hai tệp JSONL tổng hợp, đối chiếu mã ca, phương án chọn, toàn bộ `approved_plan` trong sự kiện review và hash cuối với JSON gốc. R16 có chỉnh Y +0,25 mm ở `tests/e2e/test_e2e_r46_r16.py:1758–1797,1895–1939`. R46 giữ nguyên pose. Cả hai đối chứng xuất được.

```text
R16 events 2 hash_len 64 hash_match True verdict edited platform [0.0, 0.25, 5.3] axis [0.0, 0.0, 1.0]
R46 events 3 hash_len 64 hash_match True verdict accepted platform [0.0, 0.0, -21.0] axis [0.0, 0.0, -1.0]
control_r16 EXPORTED render 1 unchanged False schema True bytes 131469
plain_X025 ReportPDFError render 0 unchanged True schema True platform_lps)
r16_X06 ReportPDFError render 0 unchanged True schema True platform_lps)
r16_axis1 ReportPDFError render 0 unchanged True schema True axis_lps)
bad_empty_end EXPORTED render 1 unchanged False schema True bytes 131469
bad_foreign EXPORTED render 1 unchanged False schema True bytes 131469
r16_otherPose EXPORTED render 1 unchanged False schema True bytes 131476
ekb_X025 EXPORTED render 1 unchanged False schema True bytes 116707
```

1. Giữ nguyên pose và artifact R16. Thay riêng giá trị hash bằng chuỗi rỗng, ba dấu cách, `?bogus!`, 63 ký tự a, 64 ký tự g, 65 ký tự a, 64 số 0 hoặc hash thật của R46. Thay riêng toàn bộ ghi chú bằng `EKB last_hash=` hoặc `NOEKB xlast_hash=bogus`. **10/10 ghi đè**.
2. Giữ nguyên ghi chú chứa hash thật và mọi artifact. Chuyển dịch R16 từ Y sang X cùng 0,25 mm hoặc dịch mới R46 theo X 0,25 mm. **2/2 ghi đè** dù khác kế hoạch lưu trong EKB. PDFKit xác nhận tọa độ in ở R16 đổi từ `[0.0, 0.25, 5.3] mm` sang `[0.25, 0.0, 5.3] mm`, chóp `[0.25, 0.0, 13.8] mm`. R46 in platform `[0.25, 0.0, -21.0] mm`.
3. Dùng `math.nextafter` kiểm ngay dưới, đúng và ngay trên mốc 1e−6 mm khi thiếu EKB và 0,5 mm khi giữ ghi chú R16. Cả hai lần lượt cho xuất, xuất, chặn. Đây là biên quan sát trong mã. `config/presets/real_case_unlock_TEMPLATE.json:358–367` ghi 0,5 là giá trị demo với `approved_value: null`.

`ivn/report_data.py:679–703,794–798` kiểm trạng thái và tìm hai chuỗi con trong ghi chú để nới mức dịch. Cần ràng buộc ngoại lệ với sự kiện chỉnh sửa đã kiểm chuỗi hash, đúng ca, phương án và pose thực sự ghi nhận. Nếu thiếu liên kết thì giữ mức kiểm chặt. Chỉ kiểm định dạng 64 ký tự hex vẫn lọt hash mượn và hai ca giữ nguyên hash thật.

## P2 · Ngoại lệ số học

Ghi số nguyên 10⁴⁰⁰ (401 chữ số trong JSON) lần lượt vào chiều dài khả dụng thứ hai, đường kính và chiều dài làm việc của mũi đầu. Cả 3/3 cho `OverflowError render 0 unchanged True int too large to convert to float`. `real_plan.py:158,356,360` chuyển sang float trước khi kiểm hữu hạn. Cần quy lỗi này về đường từ chối catalog bằng `WorkflowGateError`.

## Phạm vi, hồi quy và giới hạn

- `git diff 8982b7b..8b88a13` có `4 files changed, 325 insertions(+), 114 deletions(-)` ở `real_plan.py`, `ivn/report_data.py`, `tests/test_v2_41_report_drill_pdf.py`, `outputs/agent_mailbox/to_claude/V2-41_DONE.md`. Renderer Qt, `shell_logic.py` và `ivn/report_pdf.py` giữ nguyên từ `d9e7ffd`. Không chạy lại Slicer Qt/MRML vòng này.
- `git diff 112f7aa..HEAD` tại `8b88a13` có `11 files changed, 4227 insertions(+), 51 deletions(-)`, gồm các thay đổi renderer trước vòng 3, ba báo cáo cũ, script kiểm và `tests/test_report_pdf.py`. Cả hai khoảng `git diff --check` sạch, không sửa G1–G3, `config/` hay `tests/contracts/`.
- `git merge-tree --write-tree main HEAD` với `main=3e55b013bddc012351fad64e36a8315336a381ba` trả `a1590adf5356142268eea79c2cd45755c33a674e`, exit 0. So với HEAD không khác ở 11 tệp V2-41. Kiểm trên HEAD, chưa chạy trên cây ghép.

Chạy `resource_guard.py --kind python --wait` với `PYTHONPATH="$PWD" LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, một luồng cho OpenBLAS, OMP, MKL, vecLib, NumExpr, VTK, ITK và `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Dùng Python của `.venv` chung, `-m pytest -q -n 1` trên [22 tệp của lần kiểm trước](AUDIT_V241R.md#phạm-vi-và-nhật-ký-kiểm-tra), cache riêng. Chạy `PythonSlicer scripts/slicer_report_drill_pdf_check.py` trên cả hai mẫu.

```text
/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241R3/ivn/__init__.py
549 passed in 130.04s (0:02:10)
3.9.10 (main, Mar  2 2025, 20:45:04)  /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241R3/ivn/__init__.py PythonSlicer
[V2-41] real_lower PythonSlicer PASS pdf=11694B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9961B real_export=BLOCKED ReviewGraph=unchanged
[V2-41] real_upper PythonSlicer PASS pdf=11510B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9780B real_export=BLOCKED ReviewGraph=unchanged
AST_39_OK 7
$ python scripts/check_portability.py
OK: 0 portability violations found.
$ python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
Windows readiness: 256 files, 0 findings (advisory)
$ python scripts/check_wp_gate.py --repo "$PWD" --wp V2-41 --base 112f7aa
OK: WP V2-41 passed anti-shortcut & anti-overfit gate.
```

Đối chiếu E15/E16 và `BSR-REPORT-DRILL` tại `~/Desktop/blue/x/kb/K3_guide_dossier.md`, `x/tech/functions.sqlite` (BlueSkyPlan.exe `0x1407c4190`, `0x1407c15d0` có trường mũi dài nhất, `0x1407d4410` có xử lý kit), `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt`, `BlueSkyPlan4_handpieces.xml` và `01_Original_Archive-004.7z` → `BlueSkyPlan/BlueSkyPlan4/wizard.xml` (4 dòng `saveProjectGuideAndReport`). Quét 13 kho tại `~/Desktop/implant/opensource/`. `Dental-CBCT-Viewer/src/core/pdfExport.ts:195–251` in thông số ống và mũi. `dentistry-implant-planner/dentistry/implants.py:9–17,69–74` giới hạn ý nghĩa của kích thước chung. Tiêu chí chặn hoán vị và kiểm hash ở đây đến từ yêu cầu vòng 3.

Mức kiểm chứng kỹ thuật trên macOS, gồm phantom, E2E tổng hợp và hai mẫu BlueSky tại chỗ dùng kit mô phỏng. P1-1, P1-2, P1-3 và P2-2 giữ kết luận vòng 2 trong phạm vi hồi quy. Chưa lặp phép đo ảnh Qt, chạy toàn bộ repo, kiểm Windows thực, kit hãng, ca phòng khám, chuỗi duyệt thật hay nghiệm thu lâm sàng.

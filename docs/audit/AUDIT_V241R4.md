VERDICT: FAIL

# Kiểm chéo độc lập V2-41 vòng 4 · BSP-M9-01

16/12/2026 · Codex · `team/AUDIT-V241R4` · kiểm `89706c9..9c78a0de631e9399068a8caa1d99492645aafa70` của `team/V2-41`.

**Đề nghị giữ V2-41 vì P1-4.** Khi implant trùng phương án chọn, đường xuất PDF bỏ qua EKB. R46 vẫn ghi đè tệp sau khi sửa một byte trong KB. Trên R16, chỉ cần hoàn nguyên tọa độ implant về phương án ban đầu là PDF mất hiệu chỉnh Y +0,25 mm đã lưu trong EKB.

| Mức | Kết quả |
|---|---|
| P0-1 A, B | Đạt. Chặn 43/43 biến thể catalog, cả ba đối chứng đúng số đo. |
| P1-4 | Chặn đủ 10/10 hash lỗi ở R16 và dịch riêng implant theo X ở cả hai ca. Còn mở khi hai pose trùng nhau. Tiêu chí KB sai chuỗi phải bị chặn 100% không đạt. |
| P2 số học | Đạt. 8/8 số nguyên cực lớn trả `WorkflowGateError`, không có `OverflowError`. |
| P2 tài liệu | Tên KB mặc định trong docstring và thư DONE khác đường đọc thực tế. |

## P1-4 · Chứng cứ EKB khi xuất không có bảng khoan

Dùng bản sao JSON và JSONL tổng hợp từ chính lượt `tests/e2e/test_e2e_r46_r16.py` bên dưới. Kiểm độc lập `KnowledgeBase.verify()`, mã ca, FDI, mã phương án, người duyệt, kích thước, platform và trục. Mỗi lượt qua `validate_case`, đặt `b'unchanged'` ở đích, gọi `require_approved=True`, không truyền trình tự. Đếm lời gọi hàm vẽ và `verify()` trong khi vẫn chạy hàm gốc. Lặp riêng các phản ví dụ không gắn bộ đếm và đọc PDF bằng PDFKit.

```text
R16 ekb.jsonl events 2 hash_match True verdict edited base [0.0, 0.0, 5.3] implant [0.0, 0.25, 5.3] apex [0.0, 0.25, 13.8]
R46 ekb.jsonl events 3 hash_match True verdict accepted base [0.0, 0.0, -21.0] implant [0.0, 0.0, -21.0] apex [0.0, 0.0, -31.0]
control_R16 auto EXPORTED render 1 unchanged False verify 1 bytes 131469
control_R46 auto EXPORTED render 1 unchanged False verify 0 bytes 116688
```

**Một byte sai.** Giữ nguyên JSON, ghi chú và hash cuối. Trên hai bản sao độc lập, đổi đúng một ký tự ASCII thành `Z` trong mã ca ở sự kiện proposal hoặc người duyệt ở review. JSONL vẫn đọc được, kiểm độc lập báo lỗi ở đúng dòng. Thử mỗi bản qua ba đường sau.

- `auto` gọi `generate_report_pdf_from_file` với `<case_id>/exports/case.json` và `<case_id>/plan/ekb.jsonl`.
- `explicit` gọi cùng hàm, truyền `knowledge_base_path` tới `<case_id>/plan/knowledge_base.jsonl`.
- `api` gọi `generate_report_pdf` với dict và đường dẫn tường minh như trên.

R16 chặn 6/6. R46 nguyên pose **ghi đè 6/6**. Giữ nguyên KB lỗi đó rồi dịch riêng implant R46 theo X 0,25 mm thì chặn 6/6. R46 nguyên pose cũng xuất với tệp giả chỉ chứa trường `hash`, hoặc khi thay hash trong ghi chú bằng hash thật R16. Riêng lỗi một byte ở R46 không làm đổi số đo in trên PDF.

```text
one_byte 46 review delta=1 JSON_OK KnowledgeError kho tri thức bị sửa hoặc hỏng ở dòng 2
byte_R16_review explicit ReportPDFError render 0 unchanged True verify 1 (platform_lps)
byte_R46_review explicit EXPORTED render 1 unchanged False verify 0 bytes 116688
byteShift_R46_review explicit ReportPDFError render 0 unchanged True verify 1 (platform_lps)
raw46_corrupt_auto auto bad_chain schema True EXPORTED unchanged False bytes 116688
raw46_corrupt_explicit explicit bad_chain schema True EXPORTED unchanged False bytes 116688
raw46_fake api bad_chain schema True EXPORTED unchanged False bytes 116688
raw46_hash16 auto wrong_hash schema True EXPORTED unchanged False bytes 116688
```

**Sai tọa độ với KB và hash đúng.** R16 giữ nguyên phương án chọn, chỉ đưa Y của `implant.platform_lps` và `implant.apex_lps` từ 0,25 về 0. Thử riêng trên mỗi ca, đổi đồng thời cặp (X,Y) thành (0,25 mm, 0 mm) trong implant và trong `options[].plan` có `id == decision.selected_option_id` cho platform và chóp nếu có. Cả ba đầu vào qua schema, giữ nguyên trục, kích thước, tệp KB và ghi chú. Kết quả không gắn bộ đếm và trích PDFKit theo từng tệp như sau.

```text
raw16_revertY auto valid_chain schema True EXPORTED unchanged False bytes 131461
Tọa độ platform (CBCT_LPS): [0.0, 0.0, 5.3] mm
Tọa độ chóp (CBCT_LPS): [0.0, 0.0, 13.8] mm
raw16_bothX auto valid_chain schema True EXPORTED unchanged False bytes 131476
Tọa độ platform (CBCT_LPS): [0.25, 0.0, 5.3] mm
Tọa độ chóp (CBCT_LPS): [0.25, 0.0, 13.8] mm
raw46_bothX auto valid_chain schema True EXPORTED unchanged False bytes 116707
Tọa độ platform (CBCT_LPS): [0.25, 0.0, -21.0] mm
Tọa độ chóp (CBCT_LPS): [0.25, 0.0, -31.0] mm
```

**Nguyên nhân.** `ivn/report_data.py:900–914` trả về ngay khi `_plans_disagree_key(imp_plan, selected_plan)` cho `None`. Chỉ khi hai kế hoạch lệch platform hoặc chóp mới gọi `_verify_ekb_edited_plan`. `ivn/report_pdf.py:352–354` in tọa độ từ implant. Cần kiểm chuỗi và hash khi báo cáo có liên kết EKB trước khi trả về vì hai pose trùng. Đối chiếu phương án chọn với đề xuất gốc và implant với kế hoạch được ghi nhận cho cả `accepted` và `edited`. Giữ kiểm chặt cho ca không viện dẫn EKB và đường có bảng khoan.

**Các phản ví dụ [vòng 3](AUDIT_V241R3.md) đã chặn.** Mỗi lượt lỗi dưới đây đều trả `ReportPDFError render 0 unchanged True`.

| Biến đổi | Kết quả |
|---|---|
| R16 thay hash bằng rỗng, ba dấu cách, `?bogus!`, 63 chữ a, 64 chữ g, 65 chữ a, 64 số 0, hash thật R46, hoặc thay cả ghi chú bằng `EKB last_hash=` hay `NOEKB xlast_hash=bogus` | 10/10 qua `auto` và 10/10 qua `api` |
| Giữ phương án chọn và EKB, chỉ đổi platform và chóp implant R16 từ Y sang X 0,25 mm hoặc dịch R46 theo X 0,25 mm | 4/4 qua hai đường |
| R16 dùng KB rỗng, giả, hoặc cắt sự kiện cuối | 6/6 qua `auto` và `explicit` |
| R16 thiếu tệp, không truyền liên kết qua API, dùng tệp R46 với hash R16 hoặc R46, hoặc bật mục khoan | 5/5 |

Giữ Y +0,25 mm của R16, cộng X ngay dưới, đúng và ngay trên 1e−6 mm bằng `math.nextafter`. Kết quả lần lượt xuất, xuất, chặn.

**P2 tài liệu.** `ivn/report_pdf.py:1960,1974` và `V2-41_DONE.md` mô tả tự tìm `knowledge_base.jsonl`. `KnowledgeBase.for_case` dùng `ekb.jsonl` theo `ivn/knowledge/store.py:41` và `ivn/case_store.py:32`. Chỉ đặt tệp hợp lệ tên dài thì R16 tự tìm trả `ReportPDFError`, truyền tường minh xuất được 131469 B. Nên sửa mô tả theo tên chuẩn E2E.

## P0-1 và P2 · Catalog sau cổng duyệt

Nạp phantom `LOCAL_CLINIC_CBCT` qua `ShellSession.load_real_bundle` với định danh, IOS, mask và hash tổng hợp. Dùng fixture `_synthetic_bundle`, `_write_vendor_catalog`, `KIT_VENDOR`, `SLEEVE_PLAIN` trong `tests/test_v2_41_report_drill_pdf.py`. FDI 46, `VEND-4010`, Ø4 × 10 mm, platform (16,16,16), trục (0,0,−1), pose Bước 8 trùng hiện tại.

Cổng gốc và lượt chỉ giả lập `real_missing(9) → []` đều chặn kit đúng. Giả lập thêm `gate.can_export_report() → True` để thử riêng lớp sau cổng. Ghi từng JSON vào tệp catalog, đặt `b'unchanged'` trong `report_<case_key>_APPROVED_VALUES.pdf` rồi gọi `export_real_report`. Đếm renderer bằng `wraps`, kiểm tệp đích, thư mục và trạng thái, phiên bản, nhật ký ReviewGraph sau từng lượt. Không chuyển trạng thái duyệt.

| Biến đổi | Số lượt `WorkflowGateError render 0 unchanged True` |
|---|---:|
| B · Hai ống cùng `VEND-SLV-1`, cao [4,3] hoặc [3,4]. Đặt `catalog_ref` trên bản đầu hoặc sau thành `"OTHER"`, `""` hoặc `123`. Thử cả trình tự 3 và 4 mm | 24/24 |
| B · Hai kit cùng `VEND-KIT-1`, đổi `implant_ref` hoặc `sleeve_ref` thành `"OTHER"` ở từng vị trí | 4/4 |
| A · [26,18] và 5 hoán vị khác thứ tự tăng của [18,26,30] | 6/6 |
| A · [18,18,26] hoặc [18,26,26], chỉ ở tệp rồi lặp ở cả tệp và kit | 4/4 |
| A · Cả 5 hoán vị khác thứ tự pilot, twist, final trong `drills` | 5/5 |
| P2 · `10**400` ở từng chiều dài khả dụng, từng `diameter_mm` và `working_length_mm` của ba mũi | 8/8 |

```text
orderD_ftp WorkflowGateError render 0 unchanged True Thứ tự đường kính mũi khoan trong catalog thật không tăng nghiêm ngặt
huge_lengths_1 WorkflowGateError render 0 unchanged True Danh sách chiều dài mũi khả dụng không khớp catalog thật
huge_diameter_mm_0 WorkflowGateError render 0 unchanged True Khai báo danh sách mũi khoan trong catalog thật không đầy đủ hoặc không hợp lệ
P0/P2 56 errors [] graph_equal True log 13
```

`real_plan.py:138–165,244–267,287–308,320–331,356–404` xử lý số tràn, kiểm định danh và thứ tự trước khi vẽ. Tổng 56 lượt gồm 51 biến thể lỗi, 2 lượt chặn ở cổng và 3 đối chứng sau cổng. PDFKit đọc được hai trang mỗi đối chứng với nhãn `ESTIMATED · RESEARCH ONLY`. Độ sâu danh định bằng 10 + 3 + chiều cao ống, tới chóp cộng 0,5 mm. Cữ bằng chiều dài làm việc trừ độ sâu tới chóp.

| Ống / mũi dài nhất (mm) | Giải tích, danh định / chóp / ba cữ (mm) | Đọc PDF (mm) |
|---|---|---|
| 4 / 26 | 17 / 17,5 / 0,5 · 8,5 · 8,5 | 17 / 17,5 / 0,5 · 8,5 · 8,5 |
| 3 / 26 | 16 / 16,5 / 1,5 · 9,5 · 9,5 | 16 / 16,5 / 1,5 · 9,5 · 9,5 |
| 4 / 30 | 17 / 17,5 / 0,5 · 8,5 · 8,5 | 17 / 17,5 / 0,5 · 8,5 · 8,5 |

```text
control_4 EXPORTED render 1 unchanged False bytes 72477
1 VEND-P20 pilot 2 18 17 17.5 0.5
2 VEND-T25 twist 2.5 26 17 17.5 8.5
3 VEND-F30 final 3 26 17 17.5 8.5
```

## Phạm vi và nhật ký

- `git diff 89706c9..9c78a0d` có `5 files changed, 461 insertions(+), 164 deletions(-)` tại `slicer/ImplantVN/ImplantVNLib/logic/real_plan.py`, `ivn/report_data.py`, `ivn/report_pdf.py`, `tests/test_v2_41_report_drill_pdf.py`, `outputs/agent_mailbox/to_claude/V2-41_DONE.md`. Không sửa G1–G3, `config/` hay `tests/contracts/`. `git diff --check` sạch trên khoảng này và `112f7aa..9c78a0d`. Bộ hồi quy có `tests/test_audit_a1121_22.py`.
- `git merge-tree --write-tree main HEAD` trước commit báo cáo, `main=1b2c33a9f3a3bf192788ef840adbf760912178da`, trả `b1d9447d65b63397ad8025f340da99801afbbddc`, exit 0. Cả 5 tệp trùng HEAD. Chạy kiểm trên `9c78a0d`, chưa chạy trên cây ghép.
- Dùng `resource_guard.py --kind python --wait`, `PYTHONPATH="$PWD" LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, một luồng cho OpenBLAS, OMP, MKL, vecLib, NumExpr, VTK, ITK và `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Lượt đầu sandbox chặn `top`, sau đó chạy qua guard ngoài sandbox. Dùng Python của `.venv` chung, `-m pytest -q -n 1` trên [đúng 22 tệp](AUDIT_V241R.md#phạm-vi-và-nhật-ký-kiểm-tra), cache và thư mục tạm riêng. Cả ba test `tests/e2e/test_e2e_r46_r16.py` đạt. Chạy `PythonSlicer scripts/slicer_report_drill_pdf_check.py` tại chỗ.

```text
/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241R4/ivn/__init__.py
549 passed in 133.46s (0:02:13)
3.9.10 (main, Mar  2 2025, 20:45:04)  /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241R4/ivn/__init__.py PythonSlicer
[V2-41] real_lower PythonSlicer PASS pdf=11695B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9960B real_export=BLOCKED ReviewGraph=unchanged
[V2-41] real_upper PythonSlicer PASS pdf=11513B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9781B real_export=BLOCKED ReviewGraph=unchanged
$ python scripts/check_portability.py
OK: 0 portability violations found.
$ python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
Windows readiness: 256 files, 0 findings (advisory)
$ python scripts/check_wp_gate.py --repo "$PWD" --wp V2-41 --base 112f7aa
OK: WP V2-41 passed anti-shortcut & anti-overfit gate.
```

Đối chiếu E15/E16 và `BSR-REPORT-DRILL` tại `~/Desktop/blue/x/kb/K3_guide_dossier.md`, `x/tech/functions.sqlite` (BlueSkyPlan.exe `0x1407c4190`, `0x1407c15d0` có trường mũi dài nhất, `0x1407d4410` xử lý kit), `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt` và `BlueSkyPlan4_handpieces.xml`, `01_Original_Archive-004.7z` → `BlueSkyPlan/BlueSkyPlan4/wizard.xml` (4 dòng `saveProjectGuideAndReport`). Quét mã tại 13 kho `~/Desktop/implant/opensource/`. `Dental-CBCT-Viewer/src/core/pdfExport.ts:195–251` in thông số ống và mũi. `dentistry-implant-planner/dentistry/implants.py:9–17,69–74` giới hạn ý nghĩa kích thước chung. Tiêu chí chặn hoán vị và kiểm EKB theo yêu cầu vòng 4.

Mức kiểm chứng kỹ thuật trên macOS gồm phantom, E2E tổng hợp, PDFKit và hai mẫu BlueSky với kit mô phỏng. Biên C, P1-1/2/3 và P2-2 giữ kết luận cũ trong phạm vi hồi quy. Không chạy Slicer GUI, toàn bộ repo, Windows thực, kit hãng, ca phòng khám, quy trình duyệt thật hoặc nghiệm thu lâm sàng.

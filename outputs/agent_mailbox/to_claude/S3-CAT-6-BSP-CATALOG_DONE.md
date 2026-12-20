# S3-CAT-6-BSP-CATALOG — DONE

Phạm vi sau thay đổi của Owner: bỏ hạng mục cổng loader; KHÔNG sửa `ivn/catalog.py` hay đường nhập catalog.

## File
- `scripts/extract_bsp_catalog.py` — trích bản sao `catalog_8_10.bsc` (khôi phục chữ ký local header, deflate thô, kiểm CRC, sai CRC loại cả tệp), dựng `bsp_catalog.sqlite` (chỉ đọc, bỏ cột `password` trước khi thực thi; `dbdump.sql` không bao giờ ghi ra đĩa), manifest sha256, staging CSV theo bố cục S3-CAT-5 + `source`=BlueSky + `source_detail`. Từ chối `--out` nằm trong repo.
- `scripts/bsp_crosswalk_report.py` — đối chiếu 205 dòng phiếu (không sửa phiếu) với sqlite; ghi `crosswalk.md/csv/summary.json`.
- `tests/test_bsp_catalog_extract.py` — 13 test, dữ liệu tổng hợp.
- Kết quả thật (ngoài repo): `~/Desktop/implant/bsr_catalog_extract/` (raw, manifest.json, bsp_catalog.sqlite, staging/, crosswalk/).

## Số liệu thật (catalog 8.10, 20260925)
- Staging: OSSTEM 34 implant / 10 sleeve / 1248 bước; Dentium 277 / 2 / 840; Straumann 50 / 1 / 47. Sleeve = metal_cylinders nối qua bộ kit của chính hãng (gồm ống TUBE* của Blue Sky Bio dùng trong kit "BSB Sleeve").
- Thời gian (s): sha256 archive 1,4; tar 28,2; đọc .bsc 0,07; dựng sqlite 3,4; staging 0,17; tổng 33,3; crosswalk 0,22.
- 205 dòng phiếu: KHỚP 92, LỆCH 60, CHỈ PDF 53; thêm 231 dòng CHỈ BSP. 62 dòng ghép theo kích thước.
  Theo hãng/loại (KHỚP/LỆCH/CHỈ PDF): Osstem implant 0/19/25, sleeve 6/0/3, bước 12/2/0; Dentium implant 34/30/4, sleeve 0/0/4, bước 4/6/2; Straumann implant 36/0/0 (toàn bộ theo kích thước: mã 033.xxx của phiếu khác 021-xxxx của BlueSky), sleeve 0/0/9, bước 0/3/6.
- 149 dòng có ô MISSING_IN_PDF; BlueSky điền chắc chắn 137 ô (119 apex_diameter_mm; 18 ô inner/outer/lip_height của 6 sleeve Osstem), 22 ô mơ hồ (16 working_length_mm từ drills.length; 6 offset_mm).

## Điểm chưa rõ (không tự giải)
- Đơn vị giả định mm. Osstem: `occlusal_diameter` BlueSky (3,75/4,25...) khác Ø danh nghĩa phiếu (3,5/4,0) ở 19/19 dòng khớp mã, nên là LỆCH thật hoặc khác định nghĩa Ø; Dentium tương tự (3,56 vs 3,4).
- `drills.length`: chưa rõ chiều dài tổng hay làm việc (Straumann 20/24 trùng "Guided L" phiếu, chưa đủ để khẳng định). Không có cột đường kính mũi khoan.
- `implant_guides` (hole_diameter, drill_short/long_length) không gắn với implant nào của 3 hãng; `metal_cylinders` nối với implant qua `implant_kits` (có offset riêng mỗi cặp implant-kit), không qua implant_guides.
- Thế hệ bộ kit: cờ is_old_kit không bật cho kit của 3 hãng; catalog BlueSky không ghi ấn bản catalog hãng nên không khẳng định cùng thế hệ với PDF. Quan sát khác biệt: Straumann BlueSky chỉ có "Straumann Large" 1 bước (Medium/Long Drill) so với 2–4 bước 034.2xx của phiếu; Osstem BlueSky 8 biến thể kit so với 1 bộ OOGK; Dentium "Full/Simple Kit" (tên gợi XGSFK/XGSSK, chưa xác nhận). Mã mũi khoan Osstem khác hậu tố WC (OGTPD3510WC vs OGTPD3510) cho 2 dòng LỆCH.
- Thứ tự bước BlueSky = (sequence_no, ord) phẳng; chọn bộ kit cho từng dòng phiếu theo điểm (mũi khoan trùng > sleeve trùng); ghép sleeve theo mã, rồi mã khác 1 ký tự hậu tố (S), rồi chiều cao duy nhất.
- Stretch convert mesh .ctm → STL: không làm (bỏ qua).
- Bản sao `catalog_8_10.bsc` trong raw/ giữ nguyên byte gốc (nén), nên vẫn chứa dữ liệu cột password ở dạng nén như archive; sqlite/CSV/manifest không chứa.

## Kiểm thử
- `pytest -n 4 --dist loadfile tests slicer/ImplantVN/tests`: 21299 passed, 54 skipped, 1 xfailed, 35 failed (3408 s, máy tải cao). 35 test lỗi thuộc GUI/launcher/perf/audit (vd test_v2_40_panel_regressions, test_v2_26_launcher, test_s3_perf_6b_guide_vox_wiring, test_audit_v214), không liên quan 3 file mới (nhánh chỉ thêm file mới, không sửa file cũ); test_audit_v214 vẫn lỗi khi chạy riêng. 13/13 test mới đạt.
- `check_portability.py`: 0 violations.

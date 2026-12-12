# R-08 DONE (claude/pro) — RESEARCH ONLY, chỉ đọc mã; không chạy pytest/Slicer theo chỉ thị
- BSR_READ: functions.sqlite + x/tools/output + nhị phân/.rdata từ 01_Original_Archive-004.7z (đã xóa bản trích); xem docs/research/R-08_bsr_exhaustion_part1.md
- OSS_READ: ridge.py, measureStats.ts, boneQuality.ts, guideValidate.ts, archCurve.ts, guideBuilder.ts, pdfExport.ts, contacts.rs, crown.rs (grep)
- BSR_VS_OSS: xoang: BSR không có; va chạm: BSR dời/co cứng, DentCraft biến dạng cục bộ có cổng độ dày; đường viền: cùng Catmull-Rom; khoan: OSS kiểm thành giữa lỗ, BSR không
- TRACKER_IDS: BSR-SINUS-GRAFT, BSR-BONE-MEASURE, BSR-COLLISION, BSR-GUIDE-CURVE-DS, BSR-REPORT-DRILL
- CXM_EXHAUSTED: phần còn [S] (mục 6 dossier) đã tra sqlite, RTTI/xref, .rdata, sổ tay, x/tools/output và OSS; không chặn WP đích
- Đính chính 1: CBSPModelCurve 0x1402f7820 thuộc Splint.exe (tracker ghi BlueSkyPlan.exe); xDistanceMap không phải HU
- Đính chính 2: K14 — 0x140974d90 là Longest Drill Length; độ sâu L = offset + dài implant + tip + lip/ống (khớp ivn/guide.py)
- Đính chính 3: preset crown_tibase ghi +0x3f0 cùng nguồn cement_spacer, hộp thoại CAD ghi "Minimal thickness" (chưa sửa, ngoài phạm vi)
- Còn mở: các WP đích trong tracker chưa triển khai; cụm Splint mới ở L2

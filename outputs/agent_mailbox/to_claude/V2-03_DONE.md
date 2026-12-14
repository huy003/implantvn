# V2-03 · team/V2-03 · Sửa sau AUDIT-V203 d7acf55 · Chờ kiểm chéo độc lập
TRACKER_IDS: R11-HANDPIECE-PRESET, R-21-02, R-25-03, R-26-01, R-26-02, R33-01
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md, x/tech/functions.sqlite?immutable=1 BlueSkyPlan.exe!140d477b0, 14025d990, 1401c5ba0, 1401c68e0, 14096d9e0, 1407ebe50, 1407eb900, 1405db110.
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_handpieces.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/handpieces.xml cùng SHA1 c71fcf4fe7f25cbd88526cfbe1bc4292d964a849.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideBuilder.ts, Dental-CBCT-Viewer/src/core/guideValidate.ts, dentistry-implant-planner/dentistry/implants.py, DentCraft/crates/dentcraft-case/src/case.rs.
BSR_VS_OSS: 1407eb900 kiểm từng slot tới 32. IVN kiểm tất cả mã trong review trước khi đo một vị trí, chặn sai lệch ở bất kỳ slot nào và giữ kiểm đủ pose/sleeve khi dựng máng. OSS kiểm thành và kênh, thiếu quan hệ kit tương đương.
load_case_plan đọc plan/plan.json, trả nguyên bản cùng CatalogReview. Catalog và plan dùng units mm, catalog_version chuỗi, plan có schema_version và components theo thứ tự. Cổ thiếu ở schema ≤10 được đánh dấu chưa xác minh.
P1 · measure_safety đối chiếu sleeve của vị trí đang đo, kể cả lip. Nếu nhiều implant trùng ref/kích thước và không phân biệt được vị trí thì các sleeve phải cùng hình học.
P2 · Số nguyên quá miền float trả lỗi miền tương ứng, load_case_plan trả CaseError. Giữ _positive_finite giống main. Thử ghép ivn/catalog.py bằng git merge-file -p không xung đột.
GENERALIZATION: 1/2/32/34 slot, ±1 ULP, hai sleeve khác nhau, kit khớp một phần, lệch slot khác, lip âm/0/dương, 40 phép thử bổ sung về tràn số. Giữ G1–G3 và chặn tiếp xúc ống tại cận dưới ≤0.
| Phép thử synthetic (mm) | Giải tích | Đo |
|---|---|---|
| D ngoài chung / slot h=1 / h=2,7 | 6,95 / 6,95 / 10,35 | 6,95 / 6,95 / 10,35 |
| Lòng 4,95 + gap 0,2 / hốc 5 + 0,2 + 2×0,5 | 5,15 / 6,2 | 5,15 / 6,2 |
| Hai vị trí, clearance mũi–ống (mm) | 0 / −3 | −1,02e−12 / −2,99999952 |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer, bench_a11_21_guide_speed.prepare → load_case_plan → run_guide_from_pose, bước 0,23 mm. Kit khớp xuất STL ESTIMATED kín 1 mảnh, 0 tự cắt. real_lower 38.496 mặt / 2,638322 mm, real_upper 49.036 mặt / 2,622053 mm.
Cả hai ca chặn sai kit và schema 1/9/10 thiếu cổ. Với kit, ống và vị trí thứ hai mô phỏng, measure_safety đo được cả 2 vị trí, chặn thiếu mã kit hoặc lệch 1 ULP ở vị trí khác. run_guide_from_pose chặn xuất một pose khi plan có hai implant.
PYTHONPATH=$PWD với .venv chung → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-03/ivn/__init__.py.
Chỉ kiểm kỹ thuật trên macOS, chưa nghiệm thu máy trạm hoặc lâm sàng. Cần codex2/gpro kiểm chéo.
CXM_EXHAUSTED: Trạng thái cổ thiếu mô tả dữ liệu ca cũ. functions.sqlite!14096d9e0 so cổ ở version >10. x/tools/output và bản 7z của handpieces.xml chỉ cho cặp ngắn/dài, implants.py có kích thước chung. Không nguồn nào cho phép khôi phục số đo cổ bị thiếu theo ref của ca.
AUDIT-V203R cần kiểm lại giá trị kỳ vọng tại test_audit_v203.py:431. Lead xác minh độc lập và cho phép sửa duy nhất 9 → 8 mm. Hai trục song song cách 12 mm, khoảng cách nhỏ nhất tại cổ là 12 − 2 − 2 = 8 mm. 9 mm chỉ đúng tại chóp. Gỡ 2 xfail, giữ nguyên các assertion khác.
pytest -q -n 4 --dist loadfile nhóm 11 tệp (49 probe audit, 31 test V2-03) → 353 passed, 2 warnings in 4071.58s, 0 xfail.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3549 passed, 43 skipped, 5 xfailed, 54 warnings in 4120.39s. Không có xfail mới.
Cú pháp Python 3.9 OK. check_portability.py → OK, 0 vi phạm. check_wp_gate.py --wp V2-03 --base main → OK.

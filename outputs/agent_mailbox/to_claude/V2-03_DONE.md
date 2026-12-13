# V2-03 · team/V2-03 · Chờ kiểm chéo độc lập
TRACKER_IDS: R11-HANDPIECE-PRESET, R-21-02, R-25-03, R-26-01, R-26-02, R33-01
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md, x/tech/functions.sqlite?immutable=1 BlueSkyPlan.exe!140d477b0, 14025d990, 1401c5ba0, 1401c68e0, 14096d9e0, 1407ebe50, 1407eb900, 1405db110.
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_handpieces.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/handpieces.xml cùng SHA1 c71fcf4fe7f25cbd88526cfbe1bc4292d964a849.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideBuilder.ts, Dental-CBCT-Viewer/src/core/guideValidate.ts, dentistry-implant-planner/dentistry/implants.py, DentCraft/crates/dentcraft-case/src/case.rs.
BSR_VS_OSS: 1407eb900 tra khóa kit từng implant tới 32 slot. IVN kiểm toàn plan, chặn thiếu hoặc lệch, bỏ lựa chọn tiếp tục của BSR. Giữ so sánh chính xác và hình học lỗ như BSR. OSS có kiểm thành và kênh, thiếu quan hệ kit tương đương.
load_case_plan đọc plan/plan.json, trả nguyên bản cùng CatalogReview. Catalog và plan dùng units mm, catalog_version chuỗi, plan có schema_version và components theo thứ tự. Cổ thiếu ở schema ≤10 được đánh dấu chưa xác minh.
Truyền catalog_review cho SafetyLinkConfig và pipeline. Pose mở lại dùng saved_input, kiểm trước đóng IOS. Đường nghiên cứu mới không gắn ref giữ chức năng dựng hình ESTIMATED.
Nguồn sleeve ưu tiên bản lưu, sau đó catalog rồi dự phòng BSR khi khởi tạo. Hốc bậc thang nghiên cứu dùng preset riêng. Cặp short/long chỉ là metadata tay khoan.
GENERALIZATION: Kiểm nextafter từng trường, thiếu ref/item, kit đổi hoặc khớp một phần, cặp đảo, lip thiếu/âm/0/dương với cả hai cờ, pose thay đổi. Giữ G1–G3, tiếp xúc ống kiểm cận dưới ≤0 và collision.
| Phép thử synthetic (mm) | Giải tích | Đo |
|---|---|---|
| D ngoài chung / slot h=1 / h=2,7 | 6,95 / 6,95 / 10,35 | 6,95 / 6,95 / 10,35 |
| Lòng 4,95 + gap 0,2 / hốc 5 + 0,2 + 2×0,5 | 5,15 / 6,2 | 5,15 / 6,2 |
| Độ sâu / mũi làm việc / khoảng cách hai implant | 17,5 / 18 / 6 | 17,5 / 18 / 6 |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer, bench_a11_21_guide_speed.prepare → load_case_plan → run_guide_from_pose, kit synthetic, bước 0,23 mm. real_lower 38.496 mặt / 2,638322 mm, real_upper 49.036 mặt / 2,622053 mm. Cả hai chặn kit đổi, kit khớp xuất STL kín 1 mảnh 0 tự cắt, đọc lại metadata tay khoan, sleeve_ref và lip.
Bench cũ A11-18 cắt cố định 10 mm bị chặn ở hàm dưới vì vá tự cắt, hàm trên vì thân mỏng. Đường pose chuẩn dùng close_research_scan, không nới ngưỡng.
PYTHONPATH=$PWD với .venv chung → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-03/ivn/__init__.py.
Chỉ kiểm kỹ thuật trên macOS, chưa nghiệm thu máy trạm hoặc lâm sàng. Cần codex2/gpro kiểm chéo.
CXM_EXHAUSTED: Trạng thái cổ thiếu mô tả dữ liệu ca cũ. functions.sqlite!14096d9e0 so cổ ở version >10. x/tools/output và bản 7z của handpieces.xml chỉ cho cặp ngắn/dài, implants.py có kích thước chung. Không nguồn nào cho phép khôi phục số đo cổ bị thiếu theo ref của ca.
pytest -q trên 8 file được giao → 267 passed in 598.53s (30 test V2-03). check_portability.py → OK, 0 vi phạm.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3499 passed, 43 skipped, 5 xfailed, 54 warnings in 629.36s. Cú pháp Python 3.9 OK. check_wp_gate.py --wp V2-03 --base main → OK.

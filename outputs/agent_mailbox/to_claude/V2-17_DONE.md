# V2-17 · 14/12/2026 · Chờ kiểm chéo độc lập
Phạm vi gồm tracker, ma trận 35 ID, báo cáo và backlog. Mốc chấm là commit `031033d`, cây `c83a7536`, gồm V2-01 đến V2-13 và V2-UX. V2-14/15/16 ngoài mốc.
TRACKER_IDS: 60/60 mục A trong `exhaust_gap_backlog.gaps` dẫn tới 13 commit kiểm chéo PASS của WP triển khai. Giữ 41 mục B, các P2/P3, R-34 pending, R31-01/02/03 OPEN, 5 REVIEW và 93 mục không có trạng thái nguồn.
BSR_READ: ~/Desktop/blue/x/kb/coverage_manifest.md, x/tech/functions.sqlite (BlueSkyPlan.exe!140b532d0, BSPWorker.exe!14003bbe0 trong meta_functions), x/tools/output/inventory/unique_binaries.csv, 01_Original_Archive-004.7z (wizard.xml, models.xml, handpieces.xml).
OSS_READ: ~/Desktop/implant/opensource/ · dentistry-implant-planner/dentistry/ridge.py, Dental-CBCT-Viewer/src/core/guideValidate.ts, DentCraft/crates/dentcraft-design/src/margin.rs, ToothSeg/toothseg/toothseg/postprocess_predictions/assign_majority_tooth_labels.py.
BSR_VS_OSS: Đối chiếu nguồn BSR và mã OSS để truy vết từng mục. Chấm L theo đường chạy và phép thử của ImplantVN. Giữ nguyên thuật toán, ngưỡng và quyết định đối chứng.
Kiểm Python · json.load, 101 ID từ 20 nguồn, 3 SHA-256 R-25, tệp ngoài repo tại chỗ. Tracker và CSV lần lượt có 145/228 đường dẫn nội bộ, 131/66 cặp tệp và hàm riêng biệt hợp lệ qua AST ở mốc chấm và trên main `fe4a693`.
CSV có 71 commit thuộc lịch sử tại mốc chấm. Đối chiếu CSV 12/12 và hai bảng Markdown đạt. 7 tăng, 28 giữ, L5+ 15/35, L6+ 8/35, L7 0/35.
REAL_CASES: Kế thừa lượt V2-17 của codex5 trên macOS, Slicer 5.8.1 Qt/MRML và PythonSlicer, LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. Đối chiếu log widget PASS real_lower / real_upper, 11 độ sâu GV mỗi mẫu, kênh vít 11,095 / 14,582 mm³, STL 0,23 mm 38.496 / 49.036 mặt, 0 cửa sổ.
Luồng 4 trang và chuỗi 4→7→6→7→9 theo AUDIT_V2UX. M7-02/03 chỉ đạt trên trụ tổng hợp. Chưa nghiệm thu máy trạm Windows hoặc lâm sàng.
Venv chung với PYTHONPATH=$PWD · import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-17/ivn/__init__.py.
Pytest riêng cho tracker và cổng WP trên bản cuối → 7 passed.
`python -m pytest -q -n auto --dist loadfile tests slicer/ImplantVN/tests` → 5444 passed, 46 skipped, 3 xfailed, 54 warnings in 775.95s (0:12:55).
Kiểm lại 3 xfail có sẵn bằng -rxs · A11-41R P3 vách có khe, V202R2 P2 chạm đáy rãnh, V204 P2-1 một trục đảo trong nhiều implant.
`scripts/check_portability.py` → 0 vi phạm. `scripts/check_wp_gate.py --wp V2-17 --base main` → OK. Không sửa mã sản phẩm hoặc kiểm thử.

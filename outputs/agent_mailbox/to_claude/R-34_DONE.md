# R-34 · Tổng hợp EXHAUST-BLUE và đề xuất WP V2 · Chờ kiểm chéo độc lập
TRACKER_IDS: BSR-COLLISION BSR-GUIDE-CURVE-DS BSR-WIZARD-BITE-CATALOG BSR-SEG-AIRWAY BSR-MESH-REPAIR BSR-SLICE-DICOM BSR-VNS-BITE-UNCLASSIFIED BSR-REPORT-DRILL OSS-DENTCRAFT OSS-DCV OSS-SADT OSS-DENTISTRY-PLANNER OSS-PANO-SEG-CROWN
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/coverage_manifest.json, x/tech/functions.sqlite, x/tools/output/inventory/unique_binaries.csv, 01_Original_Archive-004.7z (BlueSkyPlan/BlueSkyPlan4/wizard.xml). CAD!18004ae70, EXE!140845040/140856130/140dc9890/14025d990.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/crown.rs, opensource/ToothSeg/toothseg/toothseg/postprocess_predictions/assign_majority_tooth_labels.py, opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts
BSR_VS_OSS: BSR xác định nhánh. OSS đối chiếu vòng ghép, nhãn và lỗ dẫn. Giữ cổng IVN, chưa có benchmark thay thuật toán.
GENERALIZATION: Đối soát ID và đường dẫn. Tính lại ví dụ đổi thứ tự nút, float32 kề hai mốc, D² và t cắt. Đề xuất kiểm vòng 7/11, nhiều pose và đỉnh thắt. Giữ G1–G3.
docs/research/EXHAUST_GAP_BACKLOG.md và BSR_OSS_EXHAUSTION_TRACKER.json · main 6617bd7 cùng bản chụp team/R-25 trên nền 33e0ea9.
19 JSON trên main + R-25 = 101 ID duy nhất. A 60 (19 P0, 23 P1, 18 P2) trong 13 WP đề xuất. B 41 giữ nguyên. Bảo toàn 3 OPEN, 5 REVIEW và 93 mục thiếu status.
Đã so từng dòng Markdown với tracker và nguồn, kiểm đường dẫn, SHA-256 cả hai tệp R-25 và giữ nguyên bảy bản ghi. EXE!140dc9890 ở phần bổ sung.
R-24, R-29, R-30 không có JSON riêng. Khớp hai SHA-256 R-33 cho 347 khóa R-29. Manifest 18.736 L2 + 2.258 L3 = 20.994/20.994.
Chỉ tài liệu. Không sửa sản phẩm, không chạy lại luồng Slicer hai ca hoặc nghiệm thu lâm sàng. Số liệu M1/M2 dẫn từ audit cũ.
PYTHONPATH=$PWD · venv chung · import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-34/ivn/__init__.py
python -m pytest -q -n auto --dist loadfile tests slicer/ImplantVN/tests → 3469 passed, 43 skipped, 5 xfailed, 54 warnings in 763.02s (0:12:43)
python3 scripts/check_portability.py → OK: 0 portability violations found.
python3 scripts/check_wp_gate.py --wp R-34 --base main → OK: WP R-34 passed anti-shortcut & anti-overfit gate.

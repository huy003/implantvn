# R-17 · Báo cáo nghiên cứu tĩnh, chờ kiểm chéo
Nhánh team/R-17 từ 09b972c. Dossier docs/research/R-17_bspcad_worker_deep_l3.md và docs/research/R-17_new_gaps.json có 10 điểm cần kiểm, 337 ghi chú từng khóa và hàng còn mở.
TRACKER_IDS: BSR-MESH-REPAIR BSR-COLLISION BSR-GUIDE-CURVE-DS OSS-DENTCRAFT
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/exhaust/inspect_db.py class-dump, fn-dump trên x/tech/functions.sqlite immutable=1. BSPWorker.exe 14003bbe0 ASM → 140046d60 → 140049100, 140049700, 14004aa40. BSP_CAD.dll 1800e1550, 180250300, 180284970. x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z/BlueSkyPlan/BlueSkyPlan4 PE .rdata, wizard.xml, CNNRuntime/models/models.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm DentCraft/crates/dentcraft-design/src/contacts.rs và margin.rs, Dental-CBCT-Viewer/src/core/registration.ts, CrownBench/utils.py, Slicer-FSP/Modules/RegisterModule/RegisterModule.py. Đủ 13 kho trong mục 5.
BSR_VS_OSS: Worker dùng hình chiếu độ cong có dấu và che dãy biên đông đỉnh nhất. ivn/margin_line.py dùng norm có dấu và che mọi biên. Khớp tâm hộp trước SAC khác centroid của SlicerAutomatedDentalTools. Không đổi G1–G3.
GENERALIZATION: Probe NumPy h=i và 2i+7 giữ id 77…92, −i giữ 7…22. Đã thử biên, b=a, nextafter, NaN, ghép quay và dịch, hộp xoay ba góc sai số tối đa 4,44e−16.
COVERAGE: mark-batch 13 lô 25–28, so lại 337 key/wp/status/note. Chính 93/93 (81 L2, 12 L3). Hidden 244/1366 (220 L2, 24 L3), đủ 119 Worker và 125 CAD gồm cả 69 CAD đồng thời 1-hop và ≥2500 B.
OPEN: 1122 FUN CAD chưa ghi, 586 chỉ 1-hop và 536 chỉ ≥2500 B. Cần kiểm lane góc tù ở 14003bbe0 và đối chiếu runtime. Không sửa tracker theo thư R-17.
REAL_CASES: Chỉ tài liệu nghiên cứu tĩnh, không sửa pipeline, CAD hoặc UI. Không chạy real_lower, real_upper hay nghiệm thu lâm sàng.
PYTHONPATH: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-17/ivn/__init__.py
TESTS: python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3431 passed, 43 skipped, 50 warnings in 566.46s.

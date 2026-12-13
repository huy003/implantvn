# R-31 · Nghiên cứu tĩnh, chờ kiểm chéo độc lập
TRACKER_IDS: BSR-SLICE-DICOM BSR-REPORT-DRILL BSR-MESH-REPAIR
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/exhaust/inspect_db.py fn-dump và class-dump trên x/tech/functions.sqlite?immutable=1, x/kb/findings/R_C_seg_bone_L3.md, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_handpieces.xml, 01_Original_Archive-004.7z (BSP_CAD.dll!1800fd710, BlueSkyPlan.exe!140aa34c0, 140d4e2d0, 140275540, Launcher!140085a80).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm Dental-CBCT-Viewer/src/core/archDetect.ts, implantGeometry.ts, DentCraft/crates/dentcraft-mesh/src/smooth.rs, Slicer-FSP/Modules/RegisterModule/RegisterModule.py. Chi tiết 13 kho trong hồ sơ.
BSR_VS_OSS: BP lọc điểm theo hướng quét và độ phân tán, archDetect.ts lấy tâm điểm MIP, ivn/pano.py nhận điểm sẵn. Giữ riêng phép kiểm hướng máng với dấu trục PCA.
GENERALIZATION: Đường thẳng 3,156,157,200 đoạn, 6.561 bộ sai lệch bậc, ngưỡng σ=29/30, điểm hướng 2/10 đến 8/10. Tính lại công thức, không chạy PE, giữ G1–G3.
Hồ sơ docs/research/R-31_final_exhaust.md và R-31_new_gaps.json. Ba gap R31-01..03 chờ đối chiếu. Ba mục tracker giữ DECODED_L3.
R-31_final_exhaust.jsonl đã đọc và ghi 892/1756, 814 L2, 78 L3. Manifest 20130/20994, còn 864. next_line_index=892 tính từ 0.
notes_sha256=f90f87d28bdac8e1921a980c3971281851a609280e6c1711758abeb19e5f8441
Đọc lại từng key/wp/status/note khớp. Tái kiểm bằng đoạn Python cuối hồ sơ.
Venv chung trỏ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-31/ivn/__init__.py.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3469 passed, 43 skipped, 5 xfailed, 54 warnings in 505.55s.
Chỉ tài liệu nghiên cứu. Không chạy Slicer hoặc ca mẫu, không nghiệm thu lâm sàng.

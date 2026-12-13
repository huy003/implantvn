# R-32 · 864 hàm cuối, chờ kiểm chéo độc lập
TRACKER_IDS: BSR-SLICE-DICOM BSR-MESH-REPAIR BSR-GUIDE-CURVE-DS BSR-VNS-BITE-UNCLASSIFIED
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/exhaust/inspect_db.py fn-dump trên x/tech/functions.sqlite?immutable=1, x/kb/findings/R_A_autoplacement_L3.md, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z (BlueSkyPlan.exe!1409e05b0, 140a80150, 14144cba0 và BSP_CAD.dll!1800d3040, 180171850).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm Dental-CBCT-Viewer/src/core/planIO.ts, DentCraft/crates/dentcraft-io/src/stl.rs, Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py. Bảng 13 kho trong docs/research/R-32_final864.md.
BSR_VS_OSS: BP kẹp rộng theo tâm, planIO kẹp riêng. CAD trả thành công mà bỏ qua kết quả ghi, DentCraft truyền lỗi ghi tệp. Giữ kiểm lỗi của ivn/mesh_io.py, không thêm dung sai khép đường.
GENERALIZATION: Thử float32 ngay dưới, bằng và trên 1,5, 4 cửa sổ, 6 bộ tag pixel, đảo thứ tự đỉnh hòa, tam giác 6 mm² qua 3 pose, STL 134 byte và lỗi đích thư mục. Giữ G1–G3.
R-32_final864.jsonl ghi 18 × 48 = 864, gồm 835 L2 và 29 L3. Manifest 18.940 L2 + 2.054 L3 trở lên = 20.994/20.994 (100,00%), còn 0 dưới L2.
Đọc lại key/wp/status/note của 864 hàm và SHA-256 của 18 lô khớp, 0 sai khác. Mã tái kiểm trong báo cáo.
shard_sha256=d1c5e4bdf2fb3374afd58c69affb4b1d356999e42460913beb107e61804a97e5
notes_sha256=e995b837be582283378f5a328858f5f870529a09e14cea52b643b4bcec22278d
docs/research/R-32_new_gaps.json ghi R32-01 (cửa sổ mật độ) và R32-02 (khép đường) ở REVIEW. Bổ sung bằng chứng cho 4 mục tracker đã ở DECODED_L3.
Venv chung import ivn từ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-32/ivn/__init__.py.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3469 passed, 43 skipped, 5 xfailed, 54 warnings in 525.15s.
Chỉ nghiên cứu tĩnh và thử tổng hợp. Không sửa sản phẩm, không chạy PE, Slicer hay ca mẫu. Chưa nghiệm thu lâm sàng.
python3 scripts/check_portability.py → OK, 0 portability violations found.
python3 scripts/check_wp_gate.py --wp R-32 --base main → OK, WP R-32 passed anti-shortcut & anti-overfit gate.

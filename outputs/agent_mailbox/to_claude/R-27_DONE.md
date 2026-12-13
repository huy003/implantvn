# R-27 — nghiên cứu tĩnh, chờ kiểm chéo
TRACKER_IDS: BSR-MESH-REPAIR BSR-COLLISION BSR-GUIDE-CURVE-DS
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/exhaust/inspect_db.py → x/tech/functions.sqlite?immutable=1, meta_calls/meta_xrefs, x/metadata/export/*/assembly.tsv, x/tools/output/inventory/unique_binaries.csv, 01_Original_Archive-004.7z (7 PE, wizard.xml). BP!140970a70, 140b09d30, 140b19db0, 140b107d0, 14148a7f0, CAD!1802611d0, Worker!140053b00.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm DentCraft/crates/dentcraft-mesh/src/decimate.rs, DentCraft/crates/dentcraft-design/src/margin_smooth.rs và contacts.rs, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py, dentistry-implant-planner/worker/meshes.py, SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py.
BSR_VS_OSS: Giữ công thức BSR cho đối chiếu đường kính và sửa tay. Chưa mở drill-stop. Quadric BSR có trọng số diện tích, giữ kiểm sai số mm của IVN và đề xuất điểm chứng DentCraft.
GENERALIZATION: Replay Python trên 3 trục × 2 tịnh tiến, n=2/3/4, ngưỡng 25, hit thiếu, biên chiều dày, trọng số ôm và gradient. Bảng §6. Không thay G1–G3.
Đọc bằng script 1.369 FUN, 2.188 lớp, 4.807 thunk. Ghi và đối soát 8.289 khóa R-27 (8.144 L2, 145 L3). Dòng FUN 1–75 trùng R-25, để R-25 ghi.
1.148 lớp có cạnh vào theo scope. 85 có đích riêng, 1.063 chỉ có đích chung. 4.807 thunk khớp PE và SQLite. Mức lớp áp dụng cho slot dẫn trong note.
Hồ sơ docs/research/R-27_funB_thuvien_thunks.md và R-27_new_gaps.json. Script tái kiểm §7. Cần xác nhận V[i−1] của CTeethCut và trường +400h của generator.
Chỉ sửa tài liệu, giữ tracker theo giao việc. Không chạy full pytest, Slicer hoặc binary BSR. Chưa nghiệm thu lâm sàng.
Kiểm tra trên team/R-27, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-27/ivn/__init__.py. check_wp_gate.py --wp R-27 --base main OK, check_portability.py OK (0), script §7 OK.

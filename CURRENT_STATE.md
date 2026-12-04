# CURRENT_STATE.md — tiến độ thật (Lead kiểm bằng code + test, 05/12/2026)

`main` = commit sau `3a91335`. **pytest: 85 passed, 0 xfailed** (Python 3.13, container của Lead, trên bản tích hợp đúng các file đang ở `main`). `compileall` sạch với Python 3.10.12. **Mọi kết quả là synthetic. Chưa có gì chạy trên Windows hay ca thật.**

Mức: **①** đã implement + có test chạy đạt · **②** đã implement, chưa test · **③** mới có thiết kế/tài liệu · **④** chưa có gì · **⑤** có lỗi đã biết / chưa xác minh.

## 1. Theo module

| F | Module | Mức | Bằng chứng | Còn thiếu / lỗi |
|---|---|---|---|---|
| F01 | `ivn/geom/dicom_io.py` ingest CBCT | ① | 8 test trong `tests/geom/test_geometry.py` (sắp lát theo vị trí, thiếu lát, trộn series, orientation, tay trái) | Chưa chạy DICOM thật; chưa đọc được series nén (JPEG2000) — chưa kiểm |
| F01 | `ivn/case_store.py` hồ sơ ca, hash, quét tag định danh | ① (merge 05/12 từ `wp/01c`, Neon) | 11 contract + extra test | ⑤ giữ tên file gốc khi copy vào `raw/` (có thể chứa tên bệnh nhân) → A1-02; không phát hiện chữ in trên ảnh nếu thiếu tag |
| F01 | `ivn/mesh_qc.py` QC mesh IOS/bite | ① (merge từ `wp/01b`, Neon) | 8 test, đáp án giải tích | Chưa có bộ đọc STL/PLY/OBJ → A1-04; biên đơn vị 15–200 mm là `THAM_SO_MO` |
| F02 | Pano + FDI | ④ | — | A2-05 nghiên cứu |
| F03 | Slicer extension | ③ | `slicer/README.md` chỉ 1 dòng; SPEC chưa viết (I007) | A9 |
| F04 | Segmentation (DentalSegmentator), xoang | ④ | `THIRD_PARTY.md` có commit tham chiếu; chưa có `seg_runner.py`, `sinus.py` | A2 |
| F05 | Clearance, width profile | ① | test giải tích: clearance sai 0.15 mm, collision kể cả cấu trúc nằm trong thân implant | ⑤ mask cùng shape khác affine KHÔNG bị chặn; full-volume EDT; width trả 0.0 khi trục ngoài xương → A4-01/02/03 |
| F06 | Form chất lượng xương | ③ thư I012 | — | A9-03 |
| F07 | Registration IOS–CBCT–bite | ④ | `ivn/reg.py` không tồn tại | A3 — rủi ro cao nhất |
| F08 | Mão ảo + tiếp xúc | ④ | — | A5-03 |
| F09 | Planner | ③ thư I005 (SPEC chưa viết) | — | A5 |
| F09/F12 | **Decision Engine** `ivn/decision/` | ① **nháp của Lead, chưa ai kiểm** | 31 test contract DE-01/02 | A7-01 kiểm độc lập (Carbon + Neon) |
| F10 | Deficit map | ① | test giải tích | — |
| F11 | Thể tích ghép (occupancy) | ① | sai 2.6% trên phantom 72 mm³ (đếm tâm voxel sai +22%) | ⑤ `rasterize_occupancy` và `planned_augmentation` vẫn cấp phát mảng float32 toàn volume (~400 MB/10⁸ voxel) → A4-02 |
| F11 | Nâng xoang `sinus_lift.py` | ④ | — | A6 |
| F12 | `ivn/options.py` | ④ | — | A7-03 |
| F12/F14 | **Expert Knowledge Base** `ivn/knowledge/` | ① nháp của Lead, chưa kiểm | trong 31 test DE | A7-01; báo cáo A8-01 |
| F13 | `ivn/cost.py` | ① (merge từ `wp/13`, Neon) | 12 test, Lead thử thêm làm tròn 0.5 cc | Bảng giá thật của phòng khám chưa có |
| F14 | `review.py`, `report_guard.py` | ① | 6 test | — |
| F14 | Schema, PDF, giải thích LLM | ③ thư I011 / ④ | — | A9 |
| — | `scripts/workstation_check.py` | ② | chưa chạy trên máy trạm | Huy chạy (A10-04) |
| — | Dispatcher `outputs/agent_mailbox/tools/` | ② | chưa chạy; `QUEUE.jsonl` trống | Tùy chọn (`HANDOFF.md` §4) |

## 2. Lỗi kỹ thuật đã biết — kiểm lại 05/12

| Lỗi | Trạng thái | Bằng chứng |
|---|---|---|
| Collision bỏ sót cấu trúc nằm trong thể tích implant | **Đã sửa** | `_structure_inside_implant` (`ivn/geom/geometry.py`); test `test_structure_fully_inside_implant_is_collision` |
| Mask cùng shape nhưng khác affine | **CÒN** | `_check_grid` chỉ so shape + dtype; mask là `ndarray` trần, không mang affine. `test_grid_mismatch_refused` chỉ thử khác shape. DECISIONS 04/12 "kiểm tra affine tường minh" là ở bước ingest DICOM, không phải ở mask → A4-01 |
| Sai số voxel khi tính thể tích ghép | **Đã sửa có điều kiện** | occupancy supersampled; nếu truyền mask bool thì vẫn đếm tâm voxel (được ghi trong docstring) |
| Supersampling toàn volume gây quá tải | **Sửa một phần** | vòng lặp chỉ chạy trong bbox, nhưng mảng kết quả `occ`, và `tgt`/`frac` trong `planned_augmentation`, cùng EDT trong `clearance_to_structure` vẫn tính trên toàn volume → A4-02 |
| LPS/RAS, PixelSpacing, transform | **Đúng trên synthetic** | PixelSpacing đọc (hàng, cột) đúng chuẩn; affine kiểm trực chuẩn + thuận tay phải; LPS↔RAS chỉ qua `ivn.frames`; test lật trục cho cùng số đo. Chưa thử với dữ liệu Slicer/RAS thật |
| Registration chưa kiểm chứng trên ca thật | **Chưa có code** | không có `ivn/reg.py` |
| Decision Engine + Knowledge Base của Lead | **Chưa kiểm độc lập** | Lead tự viết 04–05/12 → không tự duyệt; A7-01 |

## 3. Mâu thuẫn tài liệu đã phát hiện (đã xử lý hoặc gắn cảnh báo)
1. `outputs/agent_mailbox/STATE.md`, `LEAD_HANDOFF.md` ghi "chưa agent nào nhận việc", nhưng repo có 3 nhánh `wp/13`, `wp/01b`, `wp/01c` Gemini đã làm xong từ 04/12 (thư DONE ghi "TIẾP: Astra kiểm") → Lead kiểm + merge 05/12.
2. `GEMINI_START.md` bảo dùng branch; `DECISIONS.md` 04/12 bỏ branch-per-WP; Owner 05/12 yêu cầu branch/worktree → chốt lại: worktree + nhánh `wp/<ID>` (DECISIONS 05/12).
3. `PROTOCOL.md`, `PROJECT_BRIEF.md`, `AGENTS.md` còn nhắc Sol/Astra/cc ở bản cũ → đã sửa ở commit `1541261`.
4. `README.md` và `GEMINI_START.md` ghi "23 passed, 12 xfailed" → nay 85 passed.
5. `docs/PLAN_60D.md` dùng mốc D10/D25/D45/D60 nhưng bảng "trạng thái hiện tại" đã cũ → trạng thái chuyển sang file này.
6. `DECISIONS.md` 04/12 ghi mục tiêu "chưa ưu tiên thương mại/gọi vốn" trong khi memory dự án ghi "đích cuối là gọi vốn" → Owner 05/12: không sa đà gọi vốn ở giai đoạn này (`PROJECT_CONTEXT.md` thắng).
7. `run_team.sh` vẫn kiểm `codex` (Sol/Astra) và `claude` CLI; `agents.json` còn mục cc/sol/astra → không ai gọi; giữ nguyên để không phá tool.
8. `../NEON_ANTIGRAVITY_48H_COMPANY.md` (thư mục cha) là lệnh cho dự án khác → nguy cơ Antigravity đọc nhầm; `PROJECT_CONTEXT.md` và prompt đã cảnh báo.

## 4. Thông tin còn thiếu thật sự chặn việc
1. `workstation_report.json` từ máy trạm (GPU/VRAM/RAM, phiên bản Slicer + Python của Slicer). Chặn: A2-02 chạy thật, A10, quyết định numpy.
2. Cách đồng bộ Mac → Windows: tạo repo GitHub private hay dùng snapshot zip.
3. Có ít nhất 1 ca hàm dưới (R46 hoặc tương đương) đủ CBCT + IOS + bite cùng giai đoạn, và 1 ca hàm trên (R16); định dạng IOS (STL/PLY/OBJ), bite có transform không.
4. Bản đồng ý dùng dữ liệu nội bộ (một trang).
5. Catalog implant thật phòng khám dùng (hãng, model, đường kính, chiều dài) và bảng giá thật. Chặn: A5-02 dữ liệu thật (code làm được với catalog synthetic).
6. Giá trị ràng buộc lâm sàng (khoảng cách an toàn tới ống thần kinh, xoang, chân răng kế cận, độ dày thành xương tối thiểu) + ngưỡng so khớp `PlanTolerance` do chuyên gia duyệt. Code đã để là tham số bắt buộc; chỉ chặn chạy ca thật.
7. Antigravity chạy được `agy -p` headless trên Mac không (để Lead điều phối trực tiếp qua Remote Control) — chưa xác minh.

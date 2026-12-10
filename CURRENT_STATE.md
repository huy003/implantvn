**CHẾ ĐỘ KHẨN 06/12 16:30: Gemini Ultra có thể mất bất cứ lúc nào → `ULTRA_DOWN_RUNBOOK.md`.**

`main` = sóng 1–8 + 3/4 nhánh sóng 9 (06/12 22:45, commit dfcbf0d: A4-03F, A3-07F, A3-08F; snapshot zip trong `~/Desktop/implant/snapshots/`). **Lead chạy pytest trên đúng cây đã merge (Linux aarch64, Python 3.10, numpy 2.2.6): 1739 passed, 4 xfailed, 0 failed**; numpy 1.26.4/pydicom 2.4.4 đạt (trừ 3 file reg/bite nặng do Gemini chạy Py3.9 thật). 4 lỗi báo đạt sai ở reg/bite đã vá (mẫu cắn 2 răng → `ambiguous_pose`; IOS 1 răng; IOS gương; scale dị hướng). Còn 4 xfail = lỗi adapter/planner của A5-06F (đang sửa, ASK đã duyệt). Demo `scripts/run_demo.py` R46 + R16. Mọi kết quả vẫn synthetic; chưa chạy Windows/Slicer thật hay ca thật. GitHub private `huy003/implantvn`.

**Cập nhật 10/12/2026 (khuya):** merge K18 (thân guide), K19 (đăng ký theo thân răng), K20 (gán FDI), K21 (margin line), K11c (vá 3 phản ví dụ Codex về xoang: RBH và cận nâng xoang); thêm K22 (xuất navigation, undercut); **pytest `main`: 2528 passed, 18 skipped (có chủ đích), 0 failed**. L3 có kiểm chứng độc lập: R-A, R-B, R-E, R-F, R-G (phục hình). Kho OSS `~/Desktop/implant/opensource/` đã vào quy trình. Vẫn synthetic.

**Cập nhật 10/12/2026 (tối):** merge thêm K11b, K15, K16, K17; **pytest `main`: 2380 passed, 18 skipped (có chủ đích), 0 failed**. L3 có kiểm chứng độc lập: R-A, R-B, R-E, R-F (guide). Kho OSS `~/Desktop/implant/opensource/` đã vào quy trình. Vẫn synthetic.

**Cập nhật 10/12/2026 (Integrated R&D):** merge thêm K10, K11, K13, K14; **pytest `main` (Mac, .venv): 1970 passed, 0 failed**. Nghiên cứu BSR đạt L3 có kiểm chứng độc lập ở auto-placement/VNS (R-A) và registration + kiểm an toàn (R-B); coverage theo binary/mức L: `coverage.py report` (BlueSkyPlan.exe 49 mục L3, các binary chuyên ngành khác mới L0–L1, đang mở rộng). Phân loại manifest không còn đưa class vào backlog theo từ khóa (`b946622`). K11b, K15 đang audit; K16, R-C đang chạy. Vẫn synthetic; chưa Windows/ca thật.

**Cập nhật 09/12/2026 (sóng K, knowledge-driven):** đã merge K1–K4, K6–K9 vào `main` (DICOM ingest chặt hơn, ống thần kinh, máng hướng dẫn, đa implant GJK, tinh chỉnh kế hoạch, clearance bảo thủ, hậu xử lý mask, thao tác mesh). Mỗi WP có audit độc lập + probe giải tích; ghi chú ở `docs/knowledge/K*.md`. **Mức nghiên cứu BSR của K1–K14: phần lớn L0–L2 (nhận diện, call graph, luồng), chưa WP nào xác minh công thức/hằng số BSR (L3)** — thiết kế chủ yếu từ tài liệu khoa học theo quy tắc cũ; quy tắc đã thay ngày 10/12 (`docs/knowledge/README.md`). **Pytest trên `main` sau merge K7 (Mac, .venv): 1871 passed, 0 failed, 0 xfail.** Vẫn synthetic; chưa chạy Windows/Slicer thật hay ca thật (A10-04, A9-09 của Huy).

Mức: **①** đã implement + có test chạy đạt · **②** đã implement, chưa test · **③** mới có thiết kế/tài liệu · **④** chưa có gì · **⑤** có lỗi đã biết / chưa xác minh.

## 1. Theo module

| F | Module | Mức | Bằng chứng | Còn thiếu / lỗi |
|---|---|---|---|---|
| F01 | `ivn/geom/dicom_io.py` ingest CBCT | ① | 8 test trong `tests/geom/test_geometry.py` (sắp lát theo vị trí, thiếu lát, trộn series, orientation, tay trái) | Chưa chạy DICOM thật; chưa đọc được series nén (JPEG2000) — chưa kiểm |
| F01 | `ivn/case_store.py` hồ sơ ca, hash, quét tag định danh | ① (+A1-02 05/12) | contract + extra test | Tên file gốc đã thay bằng `slice_NNNN`/`<kind>`; `original_name_sha256` chưa có salt → A8-02; không phát hiện chữ in trên ảnh |
| F01 | `ivn/mesh_qc.py` QC mesh IOS/bite | ① + `ivn/mesh_io.py` (A1-04) | test giải tích + round-trip 3 định dạng | biên đơn vị 15–200 mm là `THAM_SO_MO` |
| F02 | `ivn/pano.py` cung hàm + pano cong + FDI | ① synthetic | 28 contract + 8 extra; Lead dò 4 tư thế xoay mới | chưa có bước trong Slicer → A9-10; chưa chạy CBCT thật |
| F03 | Slicer extension | ① ngoài Slicer | vỏ `slicer/ImplantVN/` + bước pano (A9-10) + bảng quyết định; 75 test ngoài Slicer | chưa nạp thử trong Slicer thật (A9-09, A9-11) |
| F04 | Segmentation (DentalSegmentator), xoang | ① synthetic | `ivn/sinus.py` (19 contract); `ivn/seg_runner.py` chỉ test mock | chạy DentalSegmentator thật trên máy trạm |
| F05 | Clearance, width profile | ① | + `tests/geom/test_grid.py` (A4-01); Lead thử: lệch 0.25 mm bị chặn, width 20.0 mm đúng đáp án | ⑤ ndarray trần vẫn chạy (cảnh báo); full-volume EDT → A4-02 |
| F06 | Form chất lượng xương | ① | `ivn/bone_quality.py` + test (A9-03) | — |
| F07 | Registration IOS–CBCT–bite | ① synthetic | reg 55 contract + 21 test; bite 46 contract + test quét 40 seed; Lead dò 60 seed mới trên Linux | chưa chạy ca thật — vẫn là rủi ro cao nhất |
| F08 | `ivn/crown.py` mão ảo + tiếp xúc | ① synthetic | A5-03/A5-03b | — |
| F09 | `ivn/planner.py` + adapter `ivn/decision/adapter.py` | ① synthetic | A5-04/A5-04c, A7-03b; E2E A10-03 | nâng xoang đã một định nghĩa (A7-03c) |
| F09/F12 | **Decision Engine** `ivn/decision/` | ① | 31 test DE + 66 test hardening (A7-01F) | chưa có dữ liệu chuyên gia thật |
| F10 | Deficit map | ① | test giải tích | — |
| F11 | Thể tích ghép (occupancy) | ① | sai 2.6% trên phantom 72 mm³ (đếm tâm voxel sai +22%) | ⑤ `rasterize_occupancy` và `planned_augmentation` vẫn cấp phát mảng float32 toàn volume (~400 MB/10⁸ voxel) → A4-02 |
| F11 | Nâng xoang `ivn/sinus_lift.py` | ① synthetic | 41 test (A6-01b); thủng đáy xoang → fail closed (Lead dò 6 ca) | — |
| F12 | `ivn/options.py` | ① synthetic | A7-04 | — |
| F12/F14 | **Expert Knowledge Base** `ivn/knowledge/` | ① | như trên | A8-01, A8-02 |
| F13 | `ivn/cost.py` | ① (merge từ `wp/13`, Neon) | 12 test, Lead thử thêm làm tròn 0.5 cc | Bảng giá thật của phòng khám chưa có |
| F14 | `review.py`, `report_guard.py` | ① | 6 test | — |
| F14 | Schema ① (A9-02); PDF, giải thích LLM ④ | `ivn/schema_validate.py` + test | A9-06, A9-07 |
| — | `scripts/workstation_check.py` | ② | chưa chạy trên máy trạm | Huy chạy (A10-04) |
| — | Dispatcher `outputs/agent_mailbox/tools/` | ② | chưa chạy; `QUEUE.jsonl` trống | Tùy chọn (`HANDOFF.md` §4) |

## 2. Lỗi kỹ thuật đã biết — kiểm lại 05/12

| Lỗi | Trạng thái | Bằng chứng |
|---|---|---|
| Collision bỏ sót cấu trúc nằm trong thể tích implant | **Đã sửa** | `_structure_inside_implant` (`ivn/geom/geometry.py`); test `test_structure_fully_inside_implant_is_collision` |
| Mask cùng shape nhưng khác affine | **Đã sửa với LabelMap/affine (A4-01)**; ndarray trần còn chạy kèm cảnh báo → A4-02 | Trước đây: `_check_grid` chỉ so shape + dtype; mask là `ndarray` trần, không mang affine. `test_grid_mismatch_refused` chỉ thử khác shape. DECISIONS 04/12 "kiểm tra affine tường minh" là ở bước ingest DICOM, không phải ở mask → A4-01 |
| Sai số voxel khi tính thể tích ghép | **Đã sửa có điều kiện** | occupancy supersampled; nếu truyền mask bool thì vẫn đếm tâm voxel (được ghi trong docstring) |
| Supersampling toàn volume gây quá tải | **Sửa một phần** | vòng lặp chỉ chạy trong bbox, nhưng mảng kết quả `occ`, và `tgt`/`frac` trong `planned_augmentation`, cùng EDT trong `clearance_to_structure` vẫn tính trên toàn volume → A4-02 |
| LPS/RAS, PixelSpacing, transform | **Đúng trên synthetic** | PixelSpacing đọc (hàng, cột) đúng chuẩn; affine kiểm trực chuẩn + thuận tay phải; LPS↔RAS chỉ qua `ivn.frames`; test lật trục cho cùng số đo. Chưa thử với dữ liệu Slicer/RAS thật |
| Registration chưa kiểm chứng trên ca thật | **Contract đã duyệt, chưa có code** | A3-03 |
| Decision Engine + Knowledge Base của Lead | **Đã kiểm độc lập: CHANGES-REQUESTED** | `to_claude/I014R_DONE.md`, `I014N_DONE.md` → A7-01F |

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
2. Đồng bộ Mac → Windows: đã có GitHub private `huy003/implantvn` (06/12); Huy `git push` sau mỗi lần Lead merge, máy Windows `git clone`/`git pull`.
3. Có ít nhất 1 ca hàm dưới (R46 hoặc tương đương) đủ CBCT + IOS + bite cùng giai đoạn, và 1 ca hàm trên (R16); định dạng IOS (STL/PLY/OBJ), bite có transform không.
4. Bản đồng ý dùng dữ liệu nội bộ (một trang).
5. Catalog implant thật phòng khám dùng (hãng, model, đường kính, chiều dài) và bảng giá thật. Chặn: A5-02 dữ liệu thật (code làm được với catalog synthetic).
6. Giá trị ràng buộc lâm sàng (khoảng cách an toàn tới ống thần kinh, xoang, chân răng kế cận, độ dày thành xương tối thiểu) + ngưỡng so khớp `PlanTolerance` do chuyên gia duyệt. Code đã để là tham số bắt buộc; chỉ chặn chạy ca thật.
7. Antigravity chạy được `agy -p` headless trên Mac không (để Lead điều phối trực tiếp qua Remote Control) — chưa xác minh.

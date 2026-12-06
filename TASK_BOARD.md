# TASK_BOARD.md — trạng thái mọi work package (nguồn sự thật, thay `docs/BOARD.md` và `docs/WORK_PACKAGES.md`)

Cập nhật: 06/12/2026 (sóng 7, sau review sóng 6) · Lead. Chỉ Lead sửa cột Trạng thái sau khi review. Agent ghi tiến độ vào thư DONE của mình.
Trạng thái: `ready` (giao được ngay) · `blocked` · `in-progress` · `review` · `merged-synth` · `merged-windows` · `merged-realcase`.
Mã I0xx = thư việc chi tiết trong `outputs/agent_mailbox/to_<agent>/`. Prompt để dán vào Antigravity: `ANTIGRAVITY_PROMPTS.md`.

**Luật chung cho mọi WP** (không lặp lại ở từng dòng): làm trong worktree `../implantvn-wt/<ID>` trên nhánh `wp/<ID>` tạo từ `main` mới nhất; chỉ sửa file trong cột "File"; không sửa `tests/contracts/` trừ khi WP là việc viết contract; `python -m pytest -q` toàn bộ phải pass trước khi báo xong; tuân `AGENTS.md` + `ENVIRONMENT.md`; bàn giao = commit trên nhánh + `outputs/agent_mailbox/to_claude/<ID>_DONE.md` (≤15 dòng: file đã sửa, lệnh kiểm, output pytest dòng cuối, bảng đáp án giải tích nếu có hình học, mức kiểm chứng, `TIẾP:`).
**Lead approve khi** đạt tiêu chí nghiệm thu + pytest xanh + đúng phạm vi + không vi phạm luật cứng. **Reject khi** một trong các điều trên sai, hoặc có ngưỡng lâm sàng mặc định, hoặc trả 0/"an toàn" thay cho "không tính được".

Model gợi ý: **Neon (gemini-4-neon-xhigh)** = thuật toán khó, nghiên cứu sâu · **Carbon (gemini-4-carbon-high)** = contract/phantom, SPEC, kiểm · **Hydrogen** (nhanh) = script, UI, boilerplate, debug đơn giản · Orchestrator khi WP có nhiều bước sửa-chạy-sửa.

## 1. Đã xong (không làm lại)
| ID | Việc | Mức | Ghi chú |
|---|---|---|---|
| A1-00 | Ingest DICOM fail-closed | merged-synth | `ivn/geom/dicom_io.py` |
| A1-01 / A1-02 | Case store + đổi tên file gốc | merged-synth 05/12 | ghi chú: `original_name_sha256` chưa có salt (tên ngắn đoán được) → A8-02 |
| A1-03 / A1-04 | Mesh QC + đọc STL/PLY/OBJ (thuần numpy) | merged-synth 05/12 | |
| A2-01 (I009) | Nghiên cứu Slicer API + DentalSegmentator | merged 05/12 | Slicer 5.8 = Python 3.9.10/numpy 1.26.4; 5.10 = 3.12.10/2.0.2; chưa khảo sát 5.12 |
| A2-03 / A2-04 / A2-04b | Phantom xoang + contract + `ivn/sinus.py` (RBH theo mask xương, trục xiên 15°, bắt buộc affine) | merged-synth 05/12 | RBH trùng chức năng với `geometry.axial_height_to_structure` (A4-03) → A2-04c (ASK đã duyệt 06/12) |
| A2-05 | Nghiên cứu pano FDI | merged 05/12 | Lead kiểm 3 trích dẫn: đạt |
| A3-01 (I008) | Nghiên cứu AREG_IOSCBCT | merged 05/12 | |
| A3-02 / A3-03 / A3-03b | Contract + `ivn/reg.py` registration + độ bền | merged-synth 05/12 | 103 test; nhiễu landmark ≤1.5 mm TRE ≤0.017 mm, 0 báo đạt sai. Cấu hình thử ở nhiễu 1 mm dùng drift 1.80 mm (bằng drift của chính đáp án đúng); ngưỡng thật do bác sĩ chốt theo độ lệch chấm landmark đo được |
| A4-00…A4-03 | Hình học + `LabelMap` + crop ROI + thành xương ngoài/trong, clearance chân răng kế cận, chiều cao theo trục | merged-synth 05/12 | |
| A5-01 (I005) | SPEC planner | merged 05/12, Lead chốt làm v0 | |
| A5-02 | Catalog implant + SYNTHETIC | merged-synth 05/12 | |
| A7-01a/b/T/F | Kiểm độc lập + sửa Decision Engine + KB | merged-synth 05/12 | 66 test hardening; người duyệt theo `config/reviewers.json` |
| A7-02 (I016) | Khảo sát đối thủ / tính mới | merged 05/12 | |
| A9-00 | Chi phí (I001), review state machine, report_guard | merged-synth | |
| A9-01 (I007) | SPEC vỏ Slicer | merged 05/12, Lead chốt làm v0 | |
| A9-02 (I011) | JSON schema case + validate | merged-synth 05/12 | |
| A9-03 (I012) | Form chất lượng xương định tính | merged-synth 05/12 | |
| A10-01 / A10-02 / A10-05 | Script Windows, gom log (allowlist + chặn DICOM theo magic), scanner portability, sửa run_poe | merged-synth 05/12 | |
| A7-00 / A8-00 | Decision Engine + Knowledge Base | merged-synth 05/12 | sau A7-01F |
| A2-02 | `ivn/seg_runner.py` (mock) | merged-synth 05/12 | chưa chạy DentalSegmentator thật |
| A5-03 / A5-03b | Mão ảo + khoảng cách có dấu + diện tích tiếp xúc | merged-synth 05/12 | Lead thử 9 phép đặt ngẫu nhiên (khe 1.5 / 0 / −0.8 mm): đúng đáp án |
| A5-04 / A5-04c | Planner (gọi `ivn.geom`/`ivn.sinus`, `ivn/geom/batch.py`); thành xương lấy từ `bone_wall_profile` | merged-synth 06/12 | còn `sinus_lift_mm = length − rbh` tự tính → A7-03c |
| A6-01 / A6-01b | Contract + `ivn/sinus_lift.py` (nâng xoang: dò đáy xoang từng cột, chặn trần/vách, thủng đáy → fail closed) | merged-synth 06/12 | 41 test; còn `_sample_mask_trilinear` riêng (không phải số đo lâm sàng, để sau) |
| A6-02 | Vùng ghép bác sĩ vẽ → occupancy | merged-synth 05/12 | |
| A7-03 / A7-03b | Contract + `ivn/decision/adapter.py` (ImplantPlan → Candidate) | merged-synth 06/12 | còn 2 công thức tự tính (`sinus_lift_mm`, làm tròn đơn vị ghép) → A7-03c |
| A7-04 / A8-01 / A8-02 | `ivn/options.py`, báo cáo kho tri thức, salt theo ca + kho tri thức trong hồ sơ ca | merged-synth 05/12 | |
| A9-08 / A9-08b | Bảng quyết định trong Slicer, kiểm người duyệt qua `_validate_reviewer` | merged-synth 06/12 | đổi đường dẫn reviewers bằng cách gán biến module → A9-08c |
| A10-06 / A10-07 | `scripts/test_py39.py`; `ivn/geom/dicom_write.py` (pydicom 2.4 và ≥3) | merged 06/12 | Lead chạy lại Python 3.9.25 + numpy 1.26.4 + pydicom 2.4.4: xem CURRENT_STATE; Slicer 5.8/5.10 kèm pydicom 2.4.4, KHÔNG kèm matplotlib → A10-08 |
| A10-03 | E2E R46 + R16 (planner → decide → options → kho tri thức → ekb_report → PDF) | merged-synth 06/12 | 3 test, ~22 s trên Mac |
| A3-04 / A3-05 | Contract + `ivn/bite.py` (bite IOS) | merged-synth 06/12 (sóng 6) | FIX chạy bền đa nền tảng; Lead dò 60/60 seed mới trên Linux kèm hoán vị đỉnh, TRE ≤0.118 mm |
| A9-04 | Vỏ Slicer `slicer/ImplantVN/` | merged-synth 05/12 | 23 test ngoài Slicer; chưa nạp thử trong Slicer |
| A9-05 (I017) | SPEC bảng quyết định | merged 05/12, Lead chốt làm v0 | đã có quy tắc cấm nhãn "tốt nhất" |
| A9-06 / A9-07 | PDF tiếng Việt (matplotlib), giải thích LLM qua report_guard | merged-synth 05/12 | matplotlib có sẵn trong Slicer chưa xác minh |
| A2-04c | Một lõi `_trace_axial_bone_height` cho RBH + chiều cao theo trục, bỏ làm tròn (R1), `ivn.sinus.implant_sinus_protrusion_mm` | merged-synth 06/12 (sóng 5) | Lead dò độc lập: slab xiên 0–30°, affine xoay, 135 tia: lệch ≤1 voxel, trùng bit với main cũ; tia ngược fail closed. Mở khóa A7-03c |
| A10-08 | Py3.9/Slicer 5.8: roi_crop float64, requirements/pyproject ≥3.9/numpy≥1.26/pydicom≥2.4, matplotlib lazy, PDF không cắt đôi mã | merged-synth 06/12 (sóng 5) | |
| A9-08c | `_validate_reviewer(..., reviewers_path=)` + `record_review(..., reviewers_path=)`, bỏ gán biến module | merged-synth 06/12 (sóng 5) | KB chưa ghi lại allowlist nào đã dùng → A9-08d |
| A2-06 / A2-06b | Contract + `ivn/pano.py` (cung hàm, pano cong, đánh số FDI) | merged-synth 06/12 (sóng 6) | Lead dò mất R46/R16 với 4 tư thế xoay mới (gồm 180°): đúng răng mất, không lật trái-phải |
| A7-03c | Một định nghĩa nâng xoang (`implant_sinus_protrusion_mm`) + `ivn.cost.graft_units` dùng chung | merged-synth 06/12 (sóng 6) | planner/adapter/cost; discretization = max của các phép đo, None khi không đo được |
| A10-09 | Đọc luồng PDF theo `/Length` trong E2E | merged 06/12 (sóng 6) | |
| A9-08d | KB ghi allowlist người duyệt đã dùng + sha256 | merged-synth 06/12 (sóng 6) | đường dẫn tuyệt đối ngoài cwd/KB còn lộ thư mục người dùng → A9-08e |

## 2. Giao được ngay (sóng 7, không chồng file)

| ID | Mục tiêu | File được sửa | Agent | Nghiệm thu |
|---|---|---|---|---|
| **A4-02** | Bộ nhớ trên CBCT thật (~10⁸ voxel): bỏ mọi mảng float toàn volume còn lại trong `rasterize_occupancy`, `planned_augmentation` (`tgt`/`frac`/`occ`), EDT trong `clearance_to_structure` (chỉ tính trong bbox cấu trúc + lề); ndarray trần không affine → fail closed thay cảnh báo (nếu không phá contract; nếu phá thì ghi ASK) | `ivn/geom/geometry.py`, `ivn/geom/grid.py`, `ivn/geom/batch.py`, test mới `tests/geom/test_memory_budget.py` | Neon; Carbon kiểm A4-02R | kết quả trùng bản cũ ≤1e-9 trên mọi test; test `tracemalloc` volume 400×400×400 (6.4·10⁷ voxel): đỉnh bộ nhớ mỗi hàm < 1/4 kích thước float32 toàn volume; thời gian không tệ hơn 1.5×. **Ưu tiên 1** |
| **A10-10** | E2E đầy đủ R46 + R16 thêm F02 và F07: phantom → `ivn.pano` (FDI, răng mất) → `ivn.reg` + `ivn.bite` → planner → decide → options → KB → PDF; mã răng mất trong PDF phải khớp FDI do `ivn.pano` tìm ra | `tests/e2e/test_e2e_full_chain.py` (mới), `ivn/geom/phantom_*.py` chỉ thêm hàm ghép phantom nếu cần (không sửa hàm cũ) | Carbon; Neon kiểm A10-10R | chạy <120 s trên Mac; R46 và R16 đều qua; một kịch bản lỗi (bite lệch gương) phải dừng chuỗi fail closed, không ra PDF "đạt" |
| **A9-10** | Vỏ Slicer: bước F02 (vẽ/nhận điểm cung hàm → pano cong → bảng FDI, chọn răng mất) gọi `ivn.pano`, chỉ là UI + logic mỏng | `slicer/ImplantVN/logic/pano_step.py` (mới), `slicer/ImplantVN/ImplantVN.py` (chỉ đăng ký bước), `slicer/ImplantVN/tests/test_pano_step.py` | Hydrogen; Carbon kiểm A9-10R | test ngoài Slicer xanh; không tự tính lại số đo; `needs_manual_selection` hiện cảnh báo và bắt bác sĩ chọn răng |
| **A9-08e** | `_allowlist_audit_metadata`: khi đường dẫn không tương đối được với cwd/thư mục KB thì chỉ ghi tên file (không ghi đường dẫn tuyệt đối chứa thư mục người dùng); đọc file một lần dùng cho cả kiểm người duyệt lẫn sha256 nếu làm được không đổi API | `ivn/knowledge/store.py` (chỉ hàm đó), `tests/test_decision_hardening.py` | Hydrogen; Lead đọc từng dòng | bản ghi cũ verify được; test đường dẫn tuyệt đối ngoài cwd chỉ còn tên file |

## 3. Việc của Huy (không giao Gemini)
- A10-04: chạy `scripts/workstation_check.py` trên máy trạm Windows.
- A9-09: nạp thử `slicer/ImplantVN/` trong Slicer trên Mac (và Windows nếu được), báo lỗi nạp.
- Chạy `tests/e2e/test_e2e_r46_r16.py` trên máy Windows sau A10-04 (E2E trên máy vận hành).
- Chốt cách đồng bộ Mac → Windows (GitHub private hay zip snapshot).

## 4. Bị chặn (chưa giao)
| ID | Việc | Chặn bởi |
|---|---|---|
| A2-02b | Chạy DentalSegmentator thật | máy trạm (A10-04) |

# TASK_BOARD.md — trạng thái mọi work package (nguồn sự thật, thay `docs/BOARD.md` và `docs/WORK_PACKAGES.md`)

Cập nhật: 06/12/2026 (sóng 6, sau review sóng 5) · Lead. Chỉ Lead sửa cột Trạng thái sau khi review. Agent ghi tiến độ vào thư DONE của mình.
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
| A3-04 | Contract + phantom bite | **contract đã duyệt** 06/12 | 36 xfail strict; mở A3-05 |
| A9-04 | Vỏ Slicer `slicer/ImplantVN/` | merged-synth 05/12 | 23 test ngoài Slicer; chưa nạp thử trong Slicer |
| A9-05 (I017) | SPEC bảng quyết định | merged 05/12, Lead chốt làm v0 | đã có quy tắc cấm nhãn "tốt nhất" |
| A9-06 / A9-07 | PDF tiếng Việt (matplotlib), giải thích LLM qua report_guard | merged-synth 05/12 | matplotlib có sẵn trong Slicer chưa xác minh |
| A2-04c | Một lõi `_trace_axial_bone_height` cho RBH + chiều cao theo trục, bỏ làm tròn (R1), `ivn.sinus.implant_sinus_protrusion_mm` | merged-synth 06/12 (sóng 5) | Lead dò độc lập: slab xiên 0–30°, affine xoay, 135 tia: lệch ≤1 voxel, trùng bit với main cũ; tia ngược fail closed. Mở khóa A7-03c |
| A10-08 | Py3.9/Slicer 5.8: roi_crop float64, requirements/pyproject ≥3.9/numpy≥1.26/pydicom≥2.4, matplotlib lazy, PDF không cắt đôi mã | merged-synth 06/12 (sóng 5) | |
| A9-08c | `_validate_reviewer(..., reviewers_path=)` + `record_review(..., reviewers_path=)`, bỏ gán biến module | merged-synth 06/12 (sóng 5) | KB chưa ghi lại allowlist nào đã dùng → A9-08d |
| A2-06 | Contract F02 pano + FDI, `ivn/geom/phantom_arch.py`, `ivn/pano.py` stub | **contract đã duyệt** 06/12 | 6 passed + 22 xfail strict; mở A2-06b |

## 2. Giao được ngay (sóng 6, không chồng file)

| ID | Mục tiêu | File được sửa | Agent | Nghiệm thu |
|---|---|---|---|---|
| **A3-05** (FIX) | Bite tìm sai tư thế ở `test_contract_noisy_bite_scan_recovery_and_determinism[2]` khi Lead chạy trên Linux aarch64 (numpy 2.2.6 và numpy 1.26.4): residual 2.8 mm, `passed=False` (fail closed nhưng đỏ contract). Trên Mac đạt → tìm kiếm toàn cục nhạy với sai khác số thực giữa nền tảng; Windows có thể gặp. Chi tiết: `to_neon/A3-05_FIX.md` | `ivn/bite.py`, `tests/test_bite_extra.py` | Neon sửa trên `wp/A3-05`; Carbon kiểm A3-05R2 | seed 2 đạt; quét seed 0–39 nhiễu 0.15 mm đều đạt; test nhiễu loạn 1e-9 / hoán vị thứ tự đỉnh+mặt cho cùng kết quả đạt/không đạt. **Ưu tiên 1** |
| **A7-03c** | Một định nghĩa nâng xoang: planner + adapter gọi `ivn.sinus.implant_sinus_protrusion_mm` thay `length − rbh` / `length − t_floor`; thêm `ivn.cost.graft_units(volume_cm3)` dùng chung cho `price_option` và adapter; `discretization_uncertainty_mm` của adapter lấy từ kết quả hàm đo thay `0.5·max(spacing)` | `ivn/planner.py`, `ivn/decision/adapter.py`, `ivn/cost.py`, test tương ứng (không sửa `tests/contracts/`) | Neon; Carbon kiểm A7-03cR | đặt dưới mào 1 mm → nâng xoang tăng đúng 1 mm (đáp án giải tích); grep không còn công thức `length − rbh`/làm tròn 0.5 cc chép lại; E2E R46/R16 xanh. **Ưu tiên 2** |
| **A2-06b** | Implement `ivn/pano.py` cho pass contract A2-06 (đã duyệt), gỡ xfail | `ivn/pano.py`, `tests/test_pano_extra.py` (mới); gỡ xfail `tests/contracts/test_wp02_pano.py` | Neon (agent riêng); Carbon kiểm A2-06bR | 28/28 contract đạt; dùng `vol.affine` + `ivn.geom.grid`, không lật trái-phải; mọi ngưỡng từ `PanoConfig` |
| **A10-09** | Regex đọc luồng PDF trong E2E: `tests/e2e/test_e2e_r46_r16.py:625` (`stream\r?\n(.*?)\r?\nendstream`) có thể ăn mất byte `0x0d` cuối luồng FlateDecode → đọc theo `/Length` như `tests/test_report_pdf.py:595`; dùng chung một helper | `tests/e2e/test_e2e_r46_r16.py`, `tests/test_report_pdf.py` (chỉ tách helper nếu cần) | Hydrogen | test mới: luồng kết thúc bằng `0x0d` vẫn giải nén đúng; E2E xanh trên Py3.9 |
| **A9-08d** | Kho tri thức ghi lại allowlist đã dùng khi `reviewers_path` khác mặc định (đường dẫn tương đối + sha256 nội dung) trong bản ghi review, để audit biết người duyệt được kiểm theo danh sách nào | `ivn/knowledge/store.py` (chỉ `record_review`), test mới trong `tests/test_decision_hardening.py` | Hydrogen; Lead đọc từng dòng (code lõi KB, không xóa gì) | bản ghi cũ đọc được như trước; có trường mới khi truyền `reviewers_path` |

## 3. Việc của Huy (không giao Gemini)
- A10-04: chạy `scripts/workstation_check.py` trên máy trạm Windows.
- A9-09: nạp thử `slicer/ImplantVN/` trong Slicer trên Mac (và Windows nếu được), báo lỗi nạp.
- Chạy `tests/e2e/test_e2e_r46_r16.py` trên máy Windows sau A10-04 (E2E trên máy vận hành).
- Chốt cách đồng bộ Mac → Windows (GitHub private hay zip snapshot).

## 4. Bị chặn (chưa giao)
| ID | Việc | Chặn bởi |
|---|---|---|
| A2-02b | Chạy DentalSegmentator thật | máy trạm (A10-04) |

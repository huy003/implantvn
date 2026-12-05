# TASK_BOARD.md — trạng thái mọi work package (nguồn sự thật, thay `docs/BOARD.md` và `docs/WORK_PACKAGES.md`)

Cập nhật: 06/12/2026 (sóng 5, sau review sóng 4) · Lead. Chỉ Lead sửa cột Trạng thái sau khi review. Agent ghi tiến độ vào thư DONE của mình.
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

## 2. Giao được ngay (sóng 5, không chồng file)

| ID | Mục tiêu | File được sửa | Agent | Nghiệm thu |
|---|---|---|---|---|
| **A2-04c** (tiếp) | Một lõi `_trace_axial_bone_height` cho RBH và chiều cao theo trục; sửa nhấp nháy 0.290 mm; bỏ làm tròn (R1); thêm `implant_sinus_protrusion_mm`. Chi tiết: `to_neon/A2-04c_ANSWER.md` | `ivn/geom/geometry.py`, `ivn/sinus.py`, `tests/test_rbh_equivalence.py`, test hồi quy mới; sửa test cũ chỉ ở chỗ so số đã làm tròn (liệt kê trong DONE) | Neon sửa trên nhánh `wp/A2-04c` hiện có; Carbon kiểm A2-04cR | `test_rbh_equivalence.py` 0 failed; tia 0.290 mm lệch ≤1e-6. **Ưu tiên 1** |
| **A10-08** | Chạy được trên Python 3.9/Slicer: (a) `tests/geom/test_roi_crop.py:380,481` dùng `.sum(dtype=np.float64)`; (b) `requirements.txt` + `pyproject.toml` khớp ENVIRONMENT (Python ≥3.9, numpy ≥1.26, pydicom ≥2.4); (c) `ivn/report_pdf.py` import matplotlib khi gọi hàm, thiếu thì raise lỗi rõ ràng tiếng Việt nói cách cài trong Slicer (`slicer.util.pip_install("matplotlib")`), không làm hỏng import `ivn`; (d) bảng trong PDF không cắt đôi mã phương án/số giữa chừng (`textwrap` đang `break_long_words` → `SYNTH-4.0x3.` + `5__p0000__no`, làm E2E R16 đỏ trên Python 3.9 và đọc như kích thước sai) | `tests/geom/test_roi_crop.py`, `requirements.txt`, `pyproject.toml`, `ivn/report_pdf.py`, `ENVIRONMENT.md` (mục Slicer) | Hydrogen | `python scripts/test_py39.py` 0 failed 0 error (hiện 3 failed: 2 roi_crop + E2E R16); test mới: thiếu matplotlib → lỗi rõ; mọi mã phương án xuất hiện nguyên vẹn trong text PDF |
| **A3-05** | Implement `ivn/bite.py` cho pass contract A3-04 (đã duyệt), gỡ xfail | `ivn/bite.py`, `tests/test_bite_extra.py` (mới); gỡ xfail `tests/contracts/test_wp07c_bite.py` | Neon; Carbon kiểm A3-05R | dùng `ivn.reg`/`ivn.frames`/`ivn.mesh_qc`, không tự viết lại ICP nếu `ivn.reg` có; mọi ngưỡng từ `BiteConfig` |
| **A9-08c** | `_validate_reviewer(who, *, reviewers_path=None, ...)` nhận đường dẫn; `decision_panel` truyền tham số thay vì gán `_decision_model._REVIEWERS_PATH` | `ivn/decision/model.py` (chỉ hàm đọc reviewers + `_validate_reviewer`), `slicer/ImplantVN/decision_panel.py`, test tương ứng | Hydrogen | không còn gán biến module; test DE + panel xanh |
| **A2-06** | F02 pano + đánh số FDI: contract + phantom (cung hàm cong tổng hợp có răng đánh số sẵn), dựa `docs/research/A2-05_pano_fdi.md`. Không implement | `ivn/pano.py` (stub), `ivn/geom/phantom_arch.py` (mới), `tests/contracts/test_wp02_pano.py` (xfail strict) | Carbon; Neon kiểm chéo A2-06R | đáp án giải tích: độ dài cung, vị trí từng răng theo FDI, thứ tự trái/phải đúng LPS (không lật trái-phải) |

**Mở sau khi A2-04c merge:** A7-03c — planner và adapter gọi `ivn.sinus.implant_sinus_protrusion_mm` thay `length − rbh` / `length − t_floor`; thêm `ivn.cost.graft_units(volume_cm3)` dùng chung cho `price_option` và adapter; `discretization_uncertainty_mm` của adapter lấy từ kết quả hàm đo thay `0.5·max(spacing)`. File: `ivn/planner.py`, `ivn/decision/adapter.py`, `ivn/cost.py`, test tương ứng.

## 3. Việc của Huy (không giao Gemini)
- A10-04: chạy `scripts/workstation_check.py` trên máy trạm Windows.
- A9-09: nạp thử `slicer/ImplantVN/` trong Slicer trên Mac (và Windows nếu được), báo lỗi nạp.
- Chạy `tests/e2e/test_e2e_r46_r16.py` trên máy Windows sau A10-04 (E2E trên máy vận hành).
- Chốt cách đồng bộ Mac → Windows (GitHub private hay zip snapshot).

## 4. Bị chặn (chưa giao)
| ID | Việc | Chặn bởi |
|---|---|---|
| A7-03c | Một định nghĩa nâng xoang + làm tròn đơn vị ghép | A2-04c merge |
| A2-02b | Chạy DentalSegmentator thật | máy trạm (A10-04) |

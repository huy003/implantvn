# TASK_BOARD.md — trạng thái mọi work package (nguồn sự thật, thay `docs/BOARD.md` và `docs/WORK_PACKAGES.md`)

Cập nhật: 05/12/2026 (sóng 4, sau review sóng 3) · Lead. Chỉ Lead sửa cột Trạng thái sau khi review. Agent ghi tiến độ vào thư DONE của mình.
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
| A2-03 / A2-04 / A2-04b | Phantom xoang + contract + `ivn/sinus.py` (RBH theo mask xương, trục xiên 15°, bắt buộc affine) | merged-synth 05/12 | RBH trùng chức năng với `geometry.axial_height_to_structure` (A4-03) → A2-04c |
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
| A5-04 | Planner (gọi `ivn.geom`/`ivn.sinus`, `ivn/geom/batch.py`) | merged-synth 05/12 | còn `batch.directional_buccolingual_half_widths` trùng `bone_wall_profile` → A5-04c |
| A6-01 | Contract nâng xoang | **contract đã duyệt** 05/12 | mở A6-01b |
| A6-02 | Vùng ghép bác sĩ vẽ → occupancy | merged-synth 05/12 | |
| A7-03 (I019) | Contract adapter | **contract đã duyệt** 05/12 | mở A7-03b |
| A7-04 / A8-01 / A8-02 | `ivn/options.py`, báo cáo kho tri thức, salt theo ca + kho tri thức trong hồ sơ ca | merged-synth 05/12 | |
| A9-08 | Bảng quyết định trong Slicer | merged-synth 05/12 | tự kiểm người duyệt riêng → A9-08b |
| A10-06 | `scripts/test_py39.py` | merged 05/12 | Python 3.9 + numpy 1.26 không lỗi; pydicom 2.4 lỗi `enforce_file_format` (148 test) → A10-07 |
| A9-04 | Vỏ Slicer `slicer/ImplantVN/` | merged-synth 05/12 | 23 test ngoài Slicer; chưa nạp thử trong Slicer |
| A9-05 (I017) | SPEC bảng quyết định | merged 05/12, Lead chốt làm v0 | đã có quy tắc cấm nhãn "tốt nhất" |
| A9-06 / A9-07 | PDF tiếng Việt (matplotlib), giải thích LLM qua report_guard | merged-synth 05/12 | matplotlib có sẵn trong Slicer chưa xác minh |

## 2. Giao được ngay (sóng 4, không chồng file)

| ID | Mục tiêu | File được sửa | Agent | Nghiệm thu |
|---|---|---|---|---|
| **A10-07** | Tương thích pydicom 2.4 (đi kèm Python 3.9/Slicer 5.8): thay `enforce_file_format=True` bằng helper chọn đối số theo phiên bản; ghi phiên bản pydicom/matplotlib có sẵn trong Slicer 5.8 và 5.10 (có nguồn) vào DONE | `ivn/geom/dicom_write.py` (mới), `ivn/geom/phantom.py`, `ivn/geom/phantom_sinus.py`, `ivn/geom/phantom_ios.py` (chỉ dòng gọi `dcmwrite`) | Hydrogen | `python scripts/test_py39.py` → 0 failed, 0 error; venv chính vẫn xanh. **Ưu tiên 1** |
| **A10-03** | E2E trên phantom R46 + R16: planner → `decide` → `options` → kho tri thức (review giả lập bởi `SYNTHETIC-REVIEWER-1`) → `ekb_report` → PDF | `tests/e2e/test_e2e_r46_r16.py` (mới) | Carbon | chạy < 5 phút; mọi số trong PDF có trong JSON nguồn; kho verify được |
| **A6-01b** | Implement `ivn/sinus_lift.py` cho pass contract A6-01 | `ivn/sinus_lift.py`, `tests/test_sinus_lift_extra.py`; gỡ xfail `tests/contracts/test_wp11b_sinus_lift.py` | Neon; Carbon kiểm A6-01bR | Lead review từng dòng; dùng `ivn.sinus`, `ivn.geom` (không tự đo lại) |
| **A7-03b** | Implement `ivn/decision/adapter.py` cho pass contract I019 | `ivn/decision/adapter.py`, `tests/test_adapter_extra.py`; gỡ xfail `tests/contracts/test_de03_adapter.py` | Neon; Carbon kiểm I019bR | metric lấy từ cùng hàm với planner (không đo lại) |
| **A2-04c** | Một cài đặt cho chiều cao xương dưới xoang: `ivn.sinus.residual_bone_height` và `ivn.geom.geometry.axial_height_to_structure` phải cho cùng số; chọn một hàm làm lõi, hàm kia gọi lại | `ivn/sinus.py`, `tests/test_rbh_equivalence.py` (mới, Carbon viết trước) | Carbon test, Neon sửa | ≥30 trục/điểm ngẫu nhiên trên phantom xoang (có/không niêm mạc): bằng nhau ±1e-6 |
| **A5-04c** | Planner dùng `bone_wall_profile` (A4-03); xóa `directional_buccolingual_half_widths` khỏi `ivn/geom/batch.py` | `ivn/planner.py`, `ivn/geom/batch.py`, `tests/test_planner_equivalence.py` (chỉ thêm) | Neon | test tương đương vẫn 0 lệch |
| **A9-08b** | Bảng quyết định gọi `ivn.decision.model._validate_reviewer` thay bộ kiểm riêng | `slicer/ImplantVN/decision_panel.py`, `slicer/ImplantVN/tests/test_decision_panel.py` | Hydrogen | danh sách người duyệt hỏng → từ chối (không bỏ qua mục lỗi) |
| **A3-04** | Bite: contract + phantom (ghép hàm trên–dưới theo bite scan) | `ivn/geom/phantom_bite.py` (mới), `ivn/bite.py` (stub), `tests/contracts/test_wp07c_bite.py` (xfail strict) | Carbon; Neon kiểm chéo | KHÔNG sửa `phantom_ios.py` (A10-07 đang giữ); không implement |

## 3. Việc của Huy (không giao Gemini)
- A10-04: chạy `scripts/workstation_check.py` trên máy trạm Windows.
- A9-09: nạp thử `slicer/ImplantVN/` trong Slicer trên Mac (và Windows nếu được), báo lỗi nạp.
- Chốt cách đồng bộ Mac → Windows (GitHub private hay zip snapshot).

## 4. Bị chặn (chưa giao)
| ID | Việc | Chặn bởi |
|---|---|---|
| A3-05 | Implement bite | A3-04 qua Lead |
| A2-02b | Chạy DentalSegmentator thật | máy trạm (A10-04) |

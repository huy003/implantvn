# TASK_BOARD.md — trạng thái mọi work package (nguồn sự thật, thay `docs/BOARD.md` và `docs/WORK_PACKAGES.md`)

Cập nhật: 05/12/2026 (sóng 3, sau review sóng 2) · Lead. Chỉ Lead sửa cột Trạng thái sau khi review. Agent ghi tiến độ vào thư DONE của mình.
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
| A2-03 / A2-04 | Phantom xoang + contract + `ivn/sinus.py` (RBH theo mask xương, trục xiên 15°) | merged-synth 05/12 | Lead thử: lỗ trong xương / trục ngược → `SinusError`. Còn: ndarray trần không affine vẫn nhận (theo contract cũ) → A2-04b |
| A2-05 | Nghiên cứu pano FDI | merged 05/12 | Lead kiểm 3 trích dẫn: đạt |
| A3-01 (I008) | Nghiên cứu AREG_IOSCBCT | merged 05/12 | |
| A3-02 / A3-03 (I004, I013) | Contract + `ivn/reg.py` registration | merged-synth 05/12 | 55/55 contract; Lead quét seed: nhiễu landmark 1 mm chỉ 4/10 qua gate (0 báo sai) → A3-03b |
| A4-00 / A4-01 / A4-02 | Hình học + `LabelMap` + crop ROI (không cấp phát toàn volume) | merged-synth 05/12 | ndarray trần không affine → `GeometryError`; Lead so 25 ca ngẫu nhiên với bản cũ: trùng khớp |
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
| A5-03 | Phantom mão + contract (59 xfail) | **contract đã duyệt** 05/12 | mở A5-03b |
| A9-04 | Vỏ Slicer `slicer/ImplantVN/` | merged-synth 05/12 | 23 test ngoài Slicer; chưa nạp thử trong Slicer |
| A9-05 (I017) | SPEC bảng quyết định | merged 05/12, Lead chốt làm v0 | đã có quy tắc cấm nhãn "tốt nhất" |
| A9-06 / A9-07 | PDF tiếng Việt (matplotlib), giải thích LLM qua report_guard | merged-synth 05/12 | matplotlib có sẵn trong Slicer chưa xác minh |

## 2. Giao được ngay (sóng 3, không chồng file)

| ID (thư) | Mục tiêu | File được sửa | Agent | Nghiệm thu |
|---|---|---|---|---|
| **A5-04** (FIX) | Planner gọi thẳng `ivn.geom`/`ivn.sinus`, bỏ phép đo tự viết | xem `to_neon/A5-04_FIX.md`; tăng tốc theo lô chỉ trong `ivn/geom/batch.py` (mới) | Carbon test tương đương trước, Neon sửa, nhánh cũ `wp/A5-04` | Mọi metric bằng hàm lõi ±1e-6. **Ưu tiên 1: mở khóa A10-03 E2E** |
| **A3-03b** | Độ bền registration khi landmark nhiễu ~1 mm | `ivn/reg.py`, `tests/contracts/test_wp07b_reg_robustness.py` (mới) | Carbon contract trước, Neon sửa (`to_carbon/A3-03b.md`) | 0 báo đạt sai; nhiễu ≤1 mm qua gate ≥95% |
| **A5-03b** | Implement `ivn/crown.py` cho pass contract A5-03 | `ivn/crown.py`, `tests/test_crown_extra.py`; gỡ xfail `tests/contracts/test_wp08_crown.py` | Neon; Carbon kiểm A5-03bR | 59 contract pass, Lead review từng dòng |
| **A4-03** | F05 mở rộng: thành xương ngoài/trong, clearance chân răng kế cận, chiều cao tới ống/đáy xoang theo trục | `ivn/geom/geometry.py`, `tests/geom/test_f05_ext.py` (mới, Carbon viết trước) | Carbon test, Neon implement | đáp án giải tích; dùng `LabelMap`; không ngưỡng mặc định |
| **A7-03** (I019) | Contract adapter planner → `Candidate` | theo `to_carbon/I019.md` | Carbon; Neon kiểm chéo | Lead duyệt contract. Adapter phải gọi cùng hàm đo với planner (xem A5-04_FIX) |
| **A7-04** | `ivn/options.py`: kết quả Decision Engine → các phương án trình bày qua `ivn.review` | `ivn/options.py`, `tests/test_options.py` | Neon | không trọng số, không nhãn "tốt nhất"; giữ `ordering_rule` |
| **A8-01** (I015) | Báo cáo đánh giá từ kho tri thức | theo `to_neon/I015.md` | Neon | None in "—", kho hỏng → mã thoát ≠ 0 |
| **A8-02** | Nối kho tri thức với hồ sơ ca (`cases/<id>/plan/`), thêm salt bí mật theo ca cho `original_name_sha256` | `ivn/case_store.py`, `ivn/knowledge/store.py` (chỉ phần đường dẫn kho), `tests/test_case_kb_link.py` | Neon | salt không ghi vào manifest; contract WP-01c, DE-02 vẫn pass |
| **A6-01** | Nâng xoang: contract + phantom | `ivn/sinus_lift.py` (stub), `tests/contracts/test_wp11b_sinus_lift.py` (xfail strict) | Carbon; Neon kiểm chéo | dùng phantom xoang A2-03; thể tích ghép qua occupancy A4-02 |
| **A6-02** | Vùng ghép do bác sĩ vẽ (mesh/ROI → occupancy) | `ivn/graft_region.py`, `tests/test_graft_region.py` | Carbon test trước, Neon implement | mesh kín qua `ivn.mesh_io`/`mesh_qc`; thể tích khớp giải tích ±3% |
| **A9-08** | Bảng quyết định trong Slicer theo SPEC A9-05 | `slicer/ImplantVN/decision_panel.py`, `slicer/ImplantVN/tests/test_decision_panel.py` | Hydrogen | checklist C1–C… trong SPEC; logic test được ngoài Slicer |
| **A10-06** | Chạy toàn bộ test trên Python 3.9 + numpy 1.26.4 (mô phỏng Slicer 5.8) | `scripts/test_py39.py` (tạo venv tạm, chạy pytest), ghi kết quả vào DONE | Hydrogen | báo danh sách test lỗi thật trên 3.9/numpy 1.26 (nếu có) |
| **A2-04b** | Bỏ nhận ndarray trần không affine trong `ivn/sinus.py` (đồng bộ A4-02) | `ivn/sinus.py`, `tests/contracts/test_wp04b_sinus.py` (chỉ chỗ gọi thiếu affine) | Carbon sửa contract, Neon sửa code | thiếu affine → `SinusError` |

Không hai WP sửa cùng file: A4-03 giữ `geometry.py`; A5-04 chỉ thêm `ivn/geom/batch.py`; A2-04b giữ `ivn/sinus.py`.

## 3. Bị chặn (chưa giao)
| ID | Việc | Chặn bởi |
|---|---|---|
| A3-04 | Bite: ghép hàm trên–dưới theo bite scan | A3-03b |
| A6-01b | Implement nâng xoang | A6-01 qua Lead |
| A10-03 | E2E trên phantom (`tests/e2e/`) | A5-04 FIX, A7-04 |
| A10-04 | Chạy `workstation_check.py` trên máy trạm | **Huy** (người) |

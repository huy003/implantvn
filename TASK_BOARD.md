# TASK_BOARD.md — trạng thái mọi work package (nguồn sự thật, thay `docs/BOARD.md` và `docs/WORK_PACKAGES.md`)

Cập nhật: 05/12/2026 (sóng 2, sau review 18 nhánh) · Lead. Chỉ Lead sửa cột Trạng thái sau khi review. Agent ghi tiến độ vào thư DONE của mình.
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
| A2-03 (I006) | Phantom xoang + contract RBH (11 xfail) | **contract đã duyệt** 05/12 | mở A2-04 |
| A2-05 | Nghiên cứu pano FDI | merged 05/12 | Lead kiểm 3 trích dẫn: đạt |
| A3-01 (I008) | Nghiên cứu AREG_IOSCBCT | merged 05/12 | |
| A3-02 (I004) | Phantom IOS + contract registration (44 xfail) | **contract đã duyệt** 05/12 | mở A3-03 |
| A4-00 / A4-01 | Hình học + `LabelMap` mang affine, `width_profile` trả `None` | merged-synth 05/12 | ndarray trần vẫn chạy kèm DeprecationWarning → gỡ ở A4-02 |
| A5-01 (I005) | SPEC planner | merged 05/12, Lead chốt làm v0 | |
| A5-02 | Catalog implant + SYNTHETIC | merged-synth 05/12 | |
| A7-01a/b (I014R/N) | Kiểm độc lập Decision Engine + KB | merged 05/12 | CHANGES-REQUESTED, nhiều lỗi chặn → A7-01F |
| A7-02 (I016) | Khảo sát đối thủ / tính mới | merged 05/12 | |
| A9-00 | Chi phí (I001), review state machine, report_guard | merged-synth | |
| A9-01 (I007) | SPEC vỏ Slicer | merged 05/12, Lead chốt làm v0 | |
| A9-02 (I011) | JSON schema case + validate | merged-synth 05/12 | |
| A9-03 (I012) | Form chất lượng xương định tính | merged-synth 05/12 | |
| A10-02 | `check_portability.py` | merged-synth 05/12 | đã báo `scripts/run_poe.py:54` thiếu `encoding=` |
| A7-00 / A8-00 | Decision Engine + Knowledge Base | **draft, CHƯA đạt** | chờ A7-01F |

## 2. Giao được ngay (sóng 2, không chồng file)

| ID (thư) | Mục tiêu | File được sửa | Agent | Nghiệm thu |
|---|---|---|---|---|
| **A7-01F** (A7-01T → A7-01F) | Sửa mọi lỗi chặn của I014R/I014N. Bước 1 Carbon viết contract bổ sung (xfail), bước 2 Neon sửa code | xem 2 thư `to_carbon/A7-01T.md`, `to_neon/A7-01F.md` | Carbon rồi Neon, cùng nhánh `wp/A7-01F` | test mới pass, 31 test DE cũ pass, Lead review từng dòng. **Ưu tiên số 1: mở khóa A7-03, A7-04, A8-01, A8-02** |
| **A10-01** (FIX) | collect_logs chuyển sang allowlist + chặn DICOM theo magic | xem `to_hydrogen/A10-01_FIX.md` | Hydrogen, nhánh cũ `wp/A10-01` | test DICOM không đuôi không vào zip |
| **A2-04** | Implement `ivn/sinus.py` cho pass contract A2-03 | `ivn/sinus.py`, `tests/test_sinus_extra.py`; gỡ xfail trong `tests/contracts/test_wp04b_sinus.py` | Carbon bước 1 (commit riêng): thêm 1 contract trục xiên 15° vào file contract; Neon bước 2 implement | Dùng `ivn.geom.grid.assert_affine_matches`/`LabelMap` để kiểm lưới (bọc `GeometryError` thành `SinusError`); không ngưỡng mặc định; Lead review từng dòng |
| **A3-03** (I013) | Implement registration cho pass contract A3-02 | theo thư `to_neon/I013.md` | Neon; Carbon kiểm I013R | Ngưỡng kim loại phải là tham số trong `RegistrationConfig` hoặc đối số (KHÔNG hardcode 3000 như docstring — gray CBCT không phải HU); chỉ numpy/scipy; bảng TRE trong DONE; Lead review từng dòng |
| **A4-02** | Crop theo ROI cho EDT/occupancy/planned_augmentation + gỡ đường ndarray trần (đổi DeprecationWarning thành `GeometryError`, chuyển test cũ sang `LabelMap`) | `ivn/geom/geometry.py`, `ivn/geom/pipeline.py`, `tests/geom/test_geometry.py` (chỉ chỗ chuyển sang LabelMap), `tests/geom/test_roi_crop.py` (mới, Carbon viết trước) | Carbon test trước, Neon implement | kết quả trên phantom trùng bản toàn volume ±1e-6; benchmark 600³ không cấp phát mảng float toàn volume (đo `tracemalloc`); 0 DeprecationWarning |
| **A5-03** | Mão ảo + tiếp xúc tĩnh (signed distance) — bước contract | `ivn/geom/phantom_crown.py`, `ivn/crown.py` (stub), `tests/contracts/test_wp08_crown.py` (xfail strict) | Carbon; Neon kiểm chéo; implement là A5-03b sau khi Lead duyệt | đáp án giải tích khoảng cách mão–răng đối diện; mesh qua `ivn.mesh_io` + `mesh_qc` |
| **A5-04** | Implement planner theo `docs/specs/WP09_planner_SPEC.md` | `ivn/planner.py`, `tests/test_planner.py` | Neon (Carbon viết contract trước nếu SPEC chưa có test) | Đầu ra `list[Candidate]`, không lọc, không xếp hạng; trước khi merge phải `git merge main` sau A7-01F |
| **A2-02** | `ivn/seg_runner.py`: gọi DentalSegmentator qua Slicer/nnU-Net, device từ config, cache theo hash; test bằng mock | `ivn/seg_runner.py`, `tests/test_seg_runner.py` | Neon | chạy thật để sau khi có `workstation_report.json` |
| **A9-04** | Vỏ Slicer extension theo SPEC A9-01 | `slicer/ImplantVN/**` | Hydrogen | load được trong Slicer ≥5.8 (Huy thử trên Mac); logic thuần Python test được ngoài Slicer |
| **A9-05** (I017) | SPEC bảng quyết định | theo thư `to_carbon/I017.md` | Carbon | Lead chốt |
| **A9-06** | PDF báo cáo tiếng Việt từ case JSON đã validate | `ivn/report_pdf.py`, `tests/test_report_pdf.py` | Hydrogen | font Unicode tiếng Việt nhúng, không đường dẫn Mac; số `None` in "không đo được" |
| **A9-07** | Giải thích LLM chỉ qua `report_guard` | `ivn/explain.py`, `tests/test_explain.py` | Neon | không gọi mạng trong test; mọi số trong lời giải thích phải có trong JSON nguồn |
| **A10-05** | Sửa vi phạm portability A10-02 tìm thấy | `scripts/run_poe.py` | Hydrogen | `python scripts/check_portability.py` exit 0 trên main |

Không hai WP sửa cùng file: A4-02 giữ `ivn/geom/geometry.py` nên A4-03 chờ.

## 3. Bị chặn (chưa giao)
| ID | Việc | Chặn bởi |
|---|---|---|
| A3-04 | Bite: ghép hàm trên–dưới theo bite scan | A3-03 |
| A4-03 | Mở rộng F05: thành xương ngoài/trong, clearance chân răng kế cận, chiều cao tới ống/đáy xoang theo trục | A4-02 (cùng file) |
| A5-03b | Implement mão ảo + tiếp xúc | A5-03 qua Lead |
| A6-01 | `ivn/sinus_lift.py` | A2-04, A4-02 |
| A6-02 | Vùng ghép do bác sĩ vẽ (mesh/ROI → occupancy) | A4-02 |
| A7-03 (I019) | Contract adapter planner → Candidate | A7-01F |
| A7-04 | `ivn/options.py`: tập Pareto → phương án qua `ivn.review` | A7-01F |
| A8-01 (I015) | Báo cáo đánh giá từ kho tri thức | A7-01F |
| A8-02 | Nối kho tri thức với hồ sơ ca (`case_id` `IVN-...`, kho ở `cases/<id>/plan/`); salt cho `original_name_sha256` | A7-01F |
| A10-03 | E2E trên phantom (`tests/e2e/`) | A3-03, A4-02, A5-04, A7-04 |
| A10-04 | Chạy `workstation_check.py` trên máy trạm | **Huy** (người) |

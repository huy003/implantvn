# A5-04_FIX — planner tự viết lại phép đo lõi (Lead review 05/12: CHANGES-REQUESTED)

Nhánh `wp/A5-04` (chưa merge). Test xanh (628 passed) và đúng tinh thần SPEC (không lọc, không xếp hạng). Lý do chưa merge là kiến trúc, không phải test.

## Lỗi chặn
1. `ivn/planner.py` tự cài lại các phép đo đã được Lead review từng dòng: `_prepare_structure_edt`, `_exact_surface_points_edt_fallback`, `_structure_inside_implant_fast`, `_measure_clearance_from_context` (clearance/collision), `_compute_planned_augmentation_roi` (thể tích ghép), `_measure_walls_and_width` (bề rộng), `_measure_residual_bone_height` (RBH). Hai bản cài đặt cho cùng một số đo an toàn sẽ lệch nhau theo thời gian. Quy tắc: mỗi số đo lâm sàng chỉ có MỘT cài đặt, nằm ở `ivn/geom/` hoặc `ivn/sinus.py`.
2. `_is_ai_actor` / `_AI_ACTOR_EXACT` là bản thứ ba của bộ chặn AI. Dùng `ivn.decision.model._validate_reviewer` (allowlist `config/reviewers.json`).

## Sửa (main đã có A4-02, A2-04, A7-01F: `git merge main` trước)
- Bước 1 (Carbon, commit riêng): `tests/test_planner_equivalence.py` — với ≥20 tư thế implant ngẫu nhiên (seed cố định) trên phantom R46 và R16, mọi metric clearance/collision/width/deficit/thể tích ghép/RBH trong `Candidate.metrics` phải BẰNG kết quả gọi trực tiếp `ivn.geom.geometry.*` và `ivn.sinus.residual_bone_height` (±1e-6 mm, cùng None/không None).
- Bước 2 (Neon): planner gọi thẳng các hàm trên. Nếu cần tăng tốc theo lô (EDT dùng chung cho nhiều tư thế), đưa phần đó vào file MỚI `ivn/geom/batch.py` (không sửa `geometry.py`, A4-03 đang giữ file đó) kèm test tương đương với `clearance_to_structure`. Xóa các hàm đo trùng trong planner.
- Không đổi chữ ký `plan_candidates`/`plan_with_diagnostics` trừ khi viết `A5-04_ASK.md` trước.

## Đầu ra
`pytest -q` toàn bộ pass, 0 DeprecationWarning. Cập nhật `to_claude/A5-04_DONE.md` (thời gian chạy trước/sau trên phantom), `TIẾP: Lead review A5-04`.

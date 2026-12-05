# I017 DONE — A9-05 / WP-16b (SPEC bảng quyết định trong Slicer)
- Branch/Worktree: `wp/A9-05` (`implantvn-wt/A9-05`). Model tier: `pro` (Carbon SPEC role). Mức kiểm chứng: `spec/design`.
- File tạo mới: `docs/specs/WP16b_decision_panel_SPEC.md` (không sửa file code nào).
- §1–§2 Hợp đồng & Zero-Logic UI: slot Bước 8 (`WP03_slicer_shell_SPEC.md:156,194-210`), tách `DecisionPanelPresenter` thuần Python vs `DecisionPanelWidget`; nhận `DecisionResult.to_dict()`, `Candidate[]`, `DecisionConfig`, `PlanTolerance`, `KnowledgeBase`; không tự tính Pareto/constraints/deltas/chi phí/RAS↔LPS.
- §3 Bảng so sánh 3 khu vực: banner `ordering_rule` (cấm nhãn "Tốt nhất"); cột động từ `DecisionConfig.objectives` + hình học (`diameter_mm`, `length_mm`, `graft_type`, `graft_volume_mm3`, `catalog_ref`) kèm đơn vị (`mm`, `deg`, `mm³`, `VND`); `None`/`NaN`/`±Inf` → `"không tính được"`; Front 2+ thu gọn hiện `"Bị trội bởi: ..."`; Rejected tách riêng + gate `_override`.
- §4 Hiệu chỉnh & Duyệt: chọn gốc → sửa 3D/inspector (`CBCT_LPS`) → delta sống qua `ivn.knowledge.plan_deltas` / `changed_fields` (gồm `catalog_ref` & `graft_volume_mm3` `None↔float`, đồng bộ `A7-01F`) + `same_plan`; form `REASON_CODES` bắt buộc (chặn `None`/trống); `"Duyệt"` xác thực qua `config/reviewers.json` + `ivn.review` (chặn AI/agent).
- §5–§6 Gắn cờ & Timer: `flagged_violation_ids` không trùng trên `presented`; `"Bác bỏ tất cả"` bắt buộc `_overall` + tùy chọn kế hoạch thủ công; `PlanningTimer` monotonic (start/pause/resume/stop/reset audit) → `planning_minutes > 0` + `baseline_minutes` cho `evaluation_report`.
- §7–§8 Đa nền tảng & Kiểm thử: Python 3.9+ / Qt 5.15 / Slicer ≥5.8 (Windows + macOS, `pathlib`, UTF-8, cấm `qt.Signal`), 8 trạng thái `BLOCKED` (`no_feasible`, hỏng hash `KnowledgeBase`, thiếu `reviewers.json`), checklist 14 mục kiểm thử tay trên Windows.
- Nguồn trích dẫn: `ivn/decision/{model,engine,constraints,pareto}.py`, `ivn/knowledge/{corrections,store,evaluation}.py`, `ivn/review.py`, `ivn/cost.py`, `WP03_slicer_shell_SPEC.md`, `WP09_planner_SPEC.md`, `A7-01T.md`, `A7-01F.md`.
- Lệnh kiểm lại: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A9-05 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Kết quả pytest (dòng cuối): `610 passed, 55 xfailed, 7 warnings in 10.00s`
TIẾP: Lead đọc và chốt WP16b_decision_panel_SPEC.md

# A5-04c DONE — Planner uses canonical `bone_wall_profile` (`wp/A5-04c`)
- Model: `Neon / inherit` | Mức kiểm chứng: `synthetic/unit` (chưa chạy Windows/ca thật).
- File sửa: `ivn/planner.py`, `ivn/geom/batch.py`, `tests/test_planner_equivalence.py` (append-only, +410/-0), `tests/test_planner.py` (dọn tối thiểu dòng 30 & 1610-1617 bỏ import `directional_buccolingual_half_widths` đã xóa, đổi sang kiểm `bone_wall_profile` vs `width_profile`), `outputs/agent_mailbox/to_claude/A5-04c_DONE.md`.
- Không sửa `ivn/geom/geometry.py`, `tests/contracts/`, `ivn/frames.py`, `ivn/sinus.py`, `ivn/decision/*`.
- Refactor: `ivn/planner.py` gọi trực tiếp `ivn.geom.geometry.bone_wall_profile` (cùng `width_profile`/`width_deficit`), giữ nguyên thành âm (protrusion), fail-closed `None` khi `axis_in_bone=False` hoặc `GeometryError` chạm biên (`max_half_mm`/FOV); xóa hẳn `directional_buccolingual_half_widths` khỏi `ivn/geom/batch.py` (giữ `BatchClearanceEvaluator` & `surface_containment_ratio`).
- Kết quả tương đương: **0 mismatch** (`±1e-6`) trên toàn bộ ứng viên R46 (288 cands gồm Ø3.0/4.0/5.0 protrusion + GBR) và R16 (288 cands 0/4 mm mucosa + sinus lift) so trực tiếp `bone_wall_profile` & `width_profile`/`width_deficit`; fail-closed pass cho `axis_in_bone=False`, biên `max_half_mm`, biên FOV.
- Timing phantom (median 5 lần): R46 (72 pose / 288 cands, canal+roots+GBR) **1002.2 ms** (min 983.5 ms); R16 (75 pose / 300 cands, mucosa 4 mm + lift) **717.6 ms** (min 698.4 ms).
- Lệnh kiểm 1: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -v -W error::DeprecationWarning tests/test_planner.py tests/test_planner_equivalence.py` → `32 passed in 48.12s` (0 warnings).
- Lệnh kiểm 2: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q` → `1142 passed, 24 xfailed in 387.86s (0:06:27)` (`slicer/ImplantVN/tests`: `40 passed in 0.90s`; tổng 1182 passed, 24 xfailed).
- Portability & Py3.9: `scripts/check_portability.py ivn/planner.py ivn/geom/batch.py` → `OK: 0 portability violations found.`; `PY39_AST_OK`.
TIẾP: Claude review & merge wp/A5-04c.

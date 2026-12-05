# A9-08b DONE — Ủy quyền xác thực người duyệt sang ivn.decision.model._validate_reviewer
- Nhánh / worktree: `wp/A9-08b` (`../implantvn-wt/A9-08b`)
- File đã sửa: `slicer/ImplantVN/decision_panel.py`, `slicer/ImplantVN/tests/test_decision_panel.py`
- Thay đổi: xóa `_load_reviewers_allowlist`, `_DEFAULT_REVIEWERS_PATH`, `_is_ai`, `import json` trong `decision_panel.py`; ủy quyền 100% kiểm tra danh tính bác sĩ và đọc `reviewers.json` cho `ivn.decision.model._validate_reviewer` (fail-closed khi file hỏng/thiếu hoặc có dù chỉ 1 mục lỗi/AI).
- Lệnh kiểm 1: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q tests slicer/ImplantVN/tests`
- Kết quả pytest: `1203 passed, 24 xfailed in 252.31s (0:04:12)` (riêng `slicer/ImplantVN/tests`: `64 passed in 1.69s`)
- Lệnh kiểm 2: `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py slicer/ImplantVN/decision_panel.py` → `OK: 0 portability violations found.`
- Mức kiểm chứng: `synthetic/unit`
- Model tier: `Hydrogen / flash`
- TIẾP: Claude review & merge wp/A9-08b.

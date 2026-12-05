# I005 DONE — WP-09 / A5-01 SPEC planner implant
- Branch/Worktree: `wp/A5-01` (`implantvn-wt/A5-01`). Model/Role: `pro` / Carbon (SPEC).
- Mức kiểm chứng: `spec/design` (không sửa code; bộ test giữ nguyên xanh).
- File đã tạo: `docs/specs/WP09_planner_SPEC.md`.
- Nội dung (§1–§9): ranh giới zero-ranking/zero-weight (`ivn.decision.decide` xử lý lọc & Pareto); dataclasses Python 3.10+ (`PlannerInput`, `PlannerConfig`, `SearchGridConfig`, `MeasurementConfig`, `ProstheticTarget`, `AnatomyMasks`, `GraftScenario`, `PlannerOutput`); lưới pose tất định `CBCT_LPS`; bảng 27 khóa `Candidate.metrics` thống nhất `DecisionConfig`, `corrections`, `cost`.
- Nguồn & fail-closed: trích `ivn/geom/geometry.py:54-239`, `ivn/decision/model.py:29-155`, `ivn/decision/engine.py:44-64`, `ivn/cost.py:48-156`, `ivn/knowledge/corrections.py:35-55`, `ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md` §4.6–4.8; ngưỡng lâm sàng `THAM_SO_MO` bắt buộc từ config người duyệt; không đo được → `None`, lỗi cấu hình/lưới → `PlannerError`/`GeometryError`.
- Tối ưu 16 GB (Windows/Mac): ROI crop 1 lần/batch cho EDT & augmentation; ma trận 25 test case cho `I019` (`test_de03_adapter.py`) & `A5-04` (R46/R16 giải tích, fail-closed, bất biến).
- Điểm cần Lead chốt: tách hàm thuần tính giá khỏi gate `approved=True` ở `ivn/cost.py`; xác nhận hành vi lưới lệch ở `build_candidate` đơn lẻ (`I019` vs `A4-01`).
- Lệnh kiểm:
```bash
cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-01 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q
```
- Kết quả pytest (dòng cuối): `85 passed in 2.35s`
TIẾP: Lead đọc và chốt WP09_planner_SPEC.md để mở I019 và A5-04

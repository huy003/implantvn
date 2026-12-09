# K10_DONE — nối canal / multi_implant / guide vào planner -> adapter (opt-in)

Nhánh `wp/K10`. Mức: SYNTHETIC. Không sửa `tests/contracts/`, không push.

## File
- Mới: `ivn/safety_link.py`, `tests/test_safety_link.py` (24 test), `docs/knowledge/K10.md`.
- Sửa: `ivn/planner.py` (`PlannerConfig.safety=None`, gọi `measure_safety`, provenance `safety_link_metrics`), `ivn/decision/adapter.py` (`build_candidate(..., safety=None)`, nhận tên metric tùy chọn), `outputs/agent_mailbox/DECISIONS.md` (+1 dòng).

## API mới
`SafetyLinkConfig(canal=CanalSafetyConfig(path: CanalPath, drill=DrillSafetyConfig(sleeve, kit, drill_diameter_mm=None)), pairs=PairSafetyConfig(others, min_surface_distance_mm, max_axis_angle_deg, undirected_axes))`; `measure_safety(...) -> SafetyMetrics(metrics, reasons)`; `require_constraints_for(metric_names, constraints)`; `SafetyLinkError`.
Metric (ngoài CANONICAL_METRIC_NAMES cũ): `clearance_canal_path_mm/_effective_mm`, `collision_canal_path`, `clearance_drill_canal_mm/_effective_mm`, `collision_drill_canal`, `clearance_canal_min_effective_mm` (min mask K7, đường ống K2, mũi khoan), `pair_min_surface_distance_mm`, `pair_max_axis_angle_deg`, `pair_violation_count`, `pair_overlap`.

## Quyết định thiết kế
- Dùng `CanalClearance.clearance_mm` (bảo thủ), không `clearance_estimate_mm`. Quyết định ống = min các nguồn đã cấp; nguồn đã cấp mà không đo được (mask rỗng, no_fit...) -> None.
- Mũi khoan = trụ đầu cầu từ platform tới chóp mũi ĐÃ CHỌN (gồm dư `spare`), bán kính = đường kính implant (hoặc cấp tay).
- Không ngưỡng mặc định: cặp/góc bắt buộc trong `PairSafetyConfig`; khoảng cách ống = Constraint của người dùng, `require_constraints_for` raise nếu thiếu. Thiếu cấu hình con mà xin metric -> `AdapterError`.

## Kết quả
- `python -m pytest -q -p no:cacheprovider`: 1895 passed, 0 failed (11:48).
- `scripts/check_portability.py ivn/safety_link.py ivn/planner.py ivn/decision/adapter.py tests/test_safety_link.py`: 0 vi phạm; `ast` feature_version 3.9 OK.
- Opt-out: sha256 metric của 8 candidate R46 trên `main` == nhánh này (safety=None); test so `==` chính xác. Parity planner<->adapter 1e-9; quyết định biên ±1e-9 giống nhau.

## Giới hạn
Chỉ `CanalPath` (đường từ mask do caller tạo + bác sĩ xác nhận); mũi khoan là bao ngoài (chưa mô hình nón, đường kính kit thật); cặp chỉ với implant đã cố định (chưa candidate–candidate), thân một đường kính; chưa dùng cho xoang; chưa ca thật/Windows. BSR: chỉ xác nhận cảnh báo "độ sâu khoan > mũi khoan" và nhóm kiểm tra thần kinh cùng widget implant; công thức/ngưỡng không xác minh, không dùng; không có key coverage để mark.

## K10R fix (M1/L1)
- M1: `decide()` (ivn/decision/engine.py) raise `DecisionError` nếu ứng viên mang metric an toàn opt-in mà thiếu Constraint tương ứng (qua `require_constraints_for`). Test đường thật `test_decide_raises_when_enabled_safety_metrics_have_no_constraint` (canal, drill, pairs).
- L1: mask_canal_effective_mm bool/kiểu lạ -> raise; NaN/±inf -> None (không đo được) -> tổng hợp None.
- Pytest toàn bộ: 1898 passed, 0 failed; portability OK.

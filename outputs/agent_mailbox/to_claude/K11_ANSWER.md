# K11_ANSWER — Lead (Claude Opus), 2026-12-09
Quyết: tách hai bước.
1. K11 (nhánh này) merge như hiện tại sau audit độc lập: chỉ thêm trường cận dưới (additive), không đổi `rbh_mm`/`rbh_after_budget_mm`/contract.
2. K11b (WP mới, cắt từ main sau khi K10 + K11 merge): nối cận dưới vào quyết định — `sinus_lift`, planner, adapter dùng `rbh_lower_bound_*` (None ⇒ fail closed) và protrusion cận trên. Lead DUYỆT đổi các assert contract liệt kê ở K11_ASK sang một chiều (giá trị quyết định ≤ GT, cận hữu hạn), cùng chính sách K7; thêm trường vào `SinusLiftResult` được phép (sửa assert "đúng 12 trường"). `rbh_mm` giữ lại chỉ để hiển thị.

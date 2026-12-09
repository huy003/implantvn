# K7_DONE — DỪNG CHỜ LEAD (xem K7_ASK.md)
- Tái hiện: công thức cũ `EDT − 0.5·max(spacing)` vượt đáp án giải tích +0.12/+0.17/+0.26 mm (0.2/0.3/0.5 mm đẳng hướng), +0.49 mm ở (0.25,0.25,1.0); 14–30 % ca (mặt phẳng, cầu, ống thẳng/cong; lưới xoay; lệch nửa voxel).
- Quyết định dùng giá trị raw/effective đều từ `value_mm`; `error_budget_mm` là tham số tay (có thể 0) => không bảo đảm bù. Cần sửa chính `value_mm`.
- Sửa: `value = EDT_nội_suy_min − ‖spacing‖ − cận_lấy_mẫu` (geometry.py + batch.py; planner truyền `surface_step_mm`). Chứng minh trong docs/knowledge/K7.md. Parity planner↔adapter giữ nguyên.
- Mới: mọi phantom giá trị ≤ thật (max −0.14 mm). Test: tests/geom/test_clearance_conservative.py (11 test).
- Đổi hành vi: giá trị thấp hơn 0.3–0.7 mm. Phantom R46 canal 4.60→4.17 (GT 4.75); xoang R16 →0.47 (GT 1.0).
- Pytest (bộ lệnh WP): 22 fail / 1057 pass. Tất cả fail = test ghim đáp án cũ hai chiều ±0.4/±1e-6 (tests/contracts/test_de03_adapter.py x3 — KHÔNG sửa; e2e x1; geom x14; test_planner x2; hardening x2 aniso). Không có fail parity/quyết định.
- Cần Lead: duyệt phương án A/B/C trong K7_ASK.md; sau đó tôi cập nhật các test không-contract.
- discretization_mm / contact_within_discretization / collision không đổi. sinus RBH ngoài phạm vi.

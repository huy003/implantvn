VERDICT: PASS — team/V2-02 (75bb75d) đủ điều kiện merge lên main. P0 0, P1 0, P2 mới 1 (không chặn).
# AUDIT-V202R2 · chi tiết: docs/audit/AUDIT_V202R2.md · không sửa code sản phẩm
- P1 cạnh–cạnh đã sửa: 30°/45°/ngẫu nhiên 5–85° đo đúng 0 ở cả hai API; fuzz SAT 300 cặp × 6 khe: 0 số sai.
- ±1e-12: +1e-12 đo khe, xuyên 0; −1e-12 từ chối. −0.1@45°: 0.0706865–0.0707107 (trong dung sai BnB 5e-5).
- vtk_loop nhiều vỏ có giao tuyến: từ chối sạch; vtk_boolean đúng 461/4/445/12.
- P2 (đã ném từ f3881a0, 01db266 trả 0): chạm đúng 0 mm ở chỗ lõm/đỉnh cực trị vẫn CrownEvalError; real_upper 1/36. Fail closed. Lead có thể nâng mức.
- test_audit_v202r.py so team/AUDIT-V202R: chỉ bỏ 3 decorator xfail. P1-2/P1-3/P2-1/P3-1/M2/G1–G3/vật liệu: diff không đụng, test nhóm đạt.
- REAL_CASES: PythonSlicer 3.9.10 UTF-8, real_lower / real_upper pass (trừ ca P2 trên); Ti-base 435.962 / 436.075 mm³.
- pytest -n 2 nhóm: 430 passed, 2 skipped, 1 xfailed. check_portability 0 vi phạm.
- Một lượt full suite khởi chạy nhầm đã dừng, không tính. Chưa chạy GUI/Windows.

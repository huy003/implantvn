# K7_DONE — phương án A (Lead duyệt 2026-12-09), CÒN 1 test contract cần Lead
- `clearance_to_structure` + `BatchClearanceEvaluator.measure`: value = EDT nội suy − ‖spacing‖ − cận lấy mẫu bề mặt (cận dưới chứng minh, docs/knowledge/K7.md). Parity planner↔adapter giữ (bit-identical).
- Test mới tests/geom/test_clearance_conservative.py (11): giá trị ≤ thật trên mọi phantom (max −0.14 mm); cũ vượt tới +0.49 mm.
- Contract de03: sửa đúng 3 assert hai chiều → một chiều (bình luận trích duyệt). e2e/geom/test_planner/hardening: ghim số cũ → một chiều; oracle roi_crop/memory_budget dùng cùng cận.
- DECISIONS.md đã ghi; K7.md mục giới hạn đã thêm (RBH sinus → WP sau; mức bảo thủ ~‖spacing‖).
- Toàn bộ pytest: 1 fail còn lại (sau khi sửa e2e): tests/contracts/test_de03_adapter.py::test_r16_thick_mucosa_rbh_matches_sinus_module_not_air dòng ~708.
  Nguyên nhân: INPUT contract `Constraint("C-SINUS","clearance_sinus_mm",">=",0.5)`; ca "an toàn" R16-CAV-SAFE nay có clearance 0.47 (<0.5, GT 1.0) nên bị loại. Ngoài 3 assert được phép → không sửa.
  Đề xuất: đổi ngưỡng test-synthetic 0.5 → 0.4 (một dòng input, nguồn "synthetic-test"); không đụng config thật.

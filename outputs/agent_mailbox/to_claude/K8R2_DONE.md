# K8R2 — re-audit (Sonnet) — VERDICT: PASS (1 ghi chú LOW)
HEAD 8c733e2. pytest tests/test_seg_post.py tests/test_seg_runner.py tests/geom = 227 passed; check_portability OK. Probe: scratchpad/k8_audit/p2.py
- #1/#2 hazard: filter_islands/erode/open với structure_role="hazard" -> SegPostError (canal, Mandibular_Canal, inferior_alveolar_nerve, sinus_left, MAXILLARY_SINUS, IAN, canal_L đều raise). structure_role bắt buộc.
- Hazard close/dilate ⊇ mask gốc: 320 ca ngẫu nhiên (spacing dị hướng, mask chạm biên FOV, 4 bán kính) -> 0 vi phạm.
- support + keep_largest_n: báo đúng 40.000 mm³ (35.71%) mất; erode canal 2x2 báo 112 mm³ (100%) cần duyệt.
- #3 apply_island_filter: label_ids thiếu nhãn hoặc mâu thuẫn bảng chuẩn (5<->mandible) -> SegmentationError; nhãn "inferior_alveolar_nerve" (id lạ) không bị lọc (chặn theo tên). #4: cảnh báo gộp vào metadata["warnings"], review_status vẫn draft_ai. #5: fill_holes luôn báo.
- LOW (không chặn merge): ở seg_post, structure_role do người gọi tự khai; gọi "support" cho nhãn tên canal/sinus vẫn chạy được (có cảnh báo mất thể tích). Có thể cân nhắc raise khi tên hazard mà role=support trừ khi có cờ tường minh.

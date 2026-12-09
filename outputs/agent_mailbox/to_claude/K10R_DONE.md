# K10R — independent audit (Sonnet)
VERDICT: CHANGES-REQUESTED (nhỏ; lõi đo đúng, không có lỗi hình học/bảo thủ)
Tests: 887 passed (test_safety_link 24, planner, contracts, e2e, hardening, geom); check_portability OK; tests/contracts không bị sửa.
Phát hiện:
- M1 (Medium) `require_constraints_for` KHÔNG được gọi ở planner/adapter/engine (grep: chỉ tests). Bật canal/drill mà người dùng không cấp Constraint thì metric chỉ để hiển thị, không ràng buộc -> candidate vẫn "đạt". Docstring nói "raise nếu thiếu". Cần nối vào lớp có constraints (engine/CLI) hoặc sửa docstring + test.
- L1 (Low) `mask_canal_effective_mm` không kiểm hữu hạn/kiểu: NaN đứng đầu -> min = NaN (min([nan,x]) phụ thuộc thứ tự; mask luôn đứng đầu nên ra NaN, nhưng nên raise/None); bool -> 1.0; -inf lan truyền. Adapter đã _clean_float (NaN->None) nên chỉ đường gọi trực tiếp.
- L2 (Info) PairSafetyConfig.undirected_axes mặc định False (hướng có hướng, bảo thủ hơn); `others` rỗng -> raise (tốt).
Đã kiểm đúng: clearance_mm (không dùng estimate); min mask/đường/mũi khoan, None lan truyền (no_fit, mask thiếu -> None); chóp = platform + (L+tip)*axis, spare tính vào (bảo thủ); axis platform->apex, đảo trục thì ống phía sau platform không bị cờ; đầu cầu ⊇ đầu phẳng; không số ma thuật lâm sàng; NaN/Inf/bool/âm ở ngưỡng cặp, budget, drill_diameter -> raise; opt-out bit-identical; parity planner↔adapter dùng chung measure_safety, không làm tròn.
Probe (scratchpad/k10_audit/probe.py): ống thẳng z=14 r=1, implant L10 d4: thân 1.0 (đúng giải tích), mũi 13mm -> -2.0 (cờ va chạm, thân không); nghiêng 45° ống y: 4.0711 = giải tích; đảo trục: ống z=-13.5 thân 0.5/mũi -2.5; mũi dài 30 (tổng 20) -> -3.0; no_fit -> None; cặp song song gap 4.0, chồng lấn 0 + 2 vi phạm, nghiêng 20° góc 20.0, đầu-đầu gap 10.0.

# K21R_DONE - audit độc lập wp/K21 (Sonnet Reviewer)
VERDICT: PASS-WITH-FINDINGS (0 HIGH, 3 MEDIUM, 4 LOW). Test 28 pass, check_portability 0 vi phạm. Probe: scratchpad/k21_audit/p1-p4.py
- OK toán: Meyer mixed (Voronoi/ A/2 / A/4), dấu, H biên=0, tổng diện tích = tổng tam giác; probe tự viết khớp WP 1e-16; cầu/trụ/xuyến H sai 7e-3..3e-4 (giảm theo độ phân giải), trụ chính xác 1e-15; mặt lật -> H âm đúng.
- OK đường: nằm trên cạnh mesh, khép kín, chứa mọi waypoint đúng thứ tự (p2); ngoài mesh >max_dist, NaN, axis 0/NaN, mesh non-manifold/trùng mặt -> lỗi. Bench số khớp K21.md (p3 h=0.4: 0.160/0.380/0.216).
- OK port: hằng số DentCraft (0.45, 0.25x2, cap 0.1, p95, 8.0, 1e-6, 1.4+0.3, 0.02) và commit 70882f9 khớp margin.rs/curvature.rs; THIRD_PARTY đúng (MIT OR Apache, có LICENSE). Không công thức bịa. Lệch nhỏ chưa ghi: k1 dự phòng dùng H của lưới gốc (Rust: lưới đã làm mịn) và nhân 2 nếu h_convention=sum; ngưỡng suy biến fit khác (1e-14 tr^3 vs 1e-12 scale).
- M1 dentcraft phụ thuộc chiều mặt, trả OK im lặng: p2 stump lật mặt -> lệch 0.3 mm (0 mm nếu đúng chiều); chỉ có provenance.normal_orientation="inward", không lỗi/cờ. Mesh hở luôn "unverified_open".
- M2 1 điểm với axis sai (vd [1,0,0] trên trụ z) -> OK vòng 2.16 mm quanh chỗ trục đâm mặt; _validate_loop dùng tâm của chính vòng nên kiểm tra số vòng gần như tautology (p2).
- M3 không kiểm kích thước/bao quanh: 3 điểm sát nhau -> OK vòng 1.48 mm (p3); dentcraft thứ tự 0,2,1,3 -> OK vòng 48 mm gấp khúc, không cờ.
- L1 nhánh 1 điểm và 2 điểm lỗi "đỉnh lặp" trên stump sạch (fail closed nhưng gần như vô dụng; p2). L2 bsr nhiễu 0.05 lệch 0.56 mm vẫn OK, không cờ chất lượng. L3 đường vòng qua lỗ mesh (+0.66 mm) OK không cờ. L4 bench chỉ ghi "mô phỏng, không phải BlueSky" trong docstring/doc, không in lúc chạy.
- Phạm vi: không ngưỡng mặc định (params bắt buộc), not_for_clinical_use=True; DentCraft oracle chưa so số (đã ghi).

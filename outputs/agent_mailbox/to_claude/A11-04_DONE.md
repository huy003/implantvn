# A11-04 — Nối pipeline phục hình K21 → K23
- Commit triển khai `c95bc1e` trên `team/A11-04`.
- `ivn/prosthetic.py:run_prosthetic_pipeline` nối `trace_margin_line` → `crown_bottom_from_margin` → `analyze_crown_contacts` khi có cặp mesh mão–đối diện.
- `slicer/ImplantVN/ImplantVNLib/logic/demo_case.py:build_bundle_from_pipeline` chạy khi trace có `prosthetic_inputs` và gắn `DemoCaseBundle.prosthetic_result`.
- Preset `config/presets/prosthetic_bsr_observed.json` tách giá trị BSR và cấu hình mô phỏng IVN. Ca cung cấp `cement_spacer_mm`. Kết quả gắn `ESTIMATED`, `RESEARCH ONLY` và yêu cầu bác sĩ xác nhận.
- Bộ pytest bắt buộc `242 passed in 191.36s`, gồm 127 test Slicer offline và 6 test A11-04.
- Full pytest `2746 passed, 18 skipped, 44 warnings in 1493.49s` (cảnh báo deprecation pydicom ở test DICOM). Portability 0 vi phạm. Cú pháp Python 3.9 qua AST.
- Fail closed khi thiếu hoặc rỗng control points, prep hở, thiếu spacer hoặc bias. Trace thiếu dữ liệu không xuất bundle.

| Phantom (mm) | Giải tích | Đo được |
|---|---:|---:|
| Chu vi margin | 5.024953424 | 5.024953424 |
| Khe (dải sát mép / chuyển tiếp / vùng xa) | 0 / 0.036 / 0.200 | −0.000549 / 0.036223 / 0.199445 |
| Khoảng cách mão–đối diện | 2.000 | 2.000 |
- Kết quả synthetic trên macOS, trong bundle của phiên. Chờ Claude Lead review/merge và kiểm chứng trên máy trạm.

# A11-06 (WP-B) - mão trên Ti-base + kênh vít, nối prosthetic + Slicer
- Commit: xem `git log team/A11-06 -1` (nhánh `team/A11-06`, chưa push). Nhãn mọi kết quả: ESTIMATED / RESEARCH ONLY / bsr_observed / requires_doctor_confirmation, review_status=draft.
- Nối: `ivn/crown_tibase.py:build_crown_on_tibase` (+ `carve_meshes`, `load_crown_tibase_params`) <- `ivn/prosthetic.py:run_prosthetic_pipeline` (tầng tùy chọn `ProstheticInputs.tibase: CrownTiBaseInputs`, `ProstheticResult.crown_tibase`; khe = cement_spacer_mm; thiếu tibase = hành vi cũ). Preset `config/presets/crown_tibase_bsr_observed.json` (mỗi giá trị kèm địa chỉ nguồn).
- Slicer: `logic/prosthetic_step.py` (K21/K23/WP-B + cầu MRML) + `ui/prosthetic_panel.py`; đăng ký 6 dòng ở `ui/main_shell.py` (Bước 6, import cục bộ). Nút: "Vẽ đường viền (margin)", "Tạo đáy mão", "Tạo mão trên Ti-base"; ô khe xi măng, kênh vít bật/tắt + D, min thickness, ống khói, backend. Panel không duyệt bước.
- Thứ tự BSR: Ti-base -> ống khói (cắt h-0.05, đùn +1.0) -> M_gap/M_thk -> mão ∪ M_thk -> − M_gap -> − kênh trụ; carve tolerance 1.0: rời nhau thì A-B giữ nguyên A, A∪B ghép 2 thành phần (báo).
- Benchmark A/B (Slicer VTK 9.2, giây thật, mão cầu UV, spacing 0.1, có kênh vít; scripts/bench_a11_06_tibase.py):
  | backend | 99k mặt | 299k mặt |
  | sdf + FlyingEdges (THẮNG, mặc định) | 16.5 s, 117.6k mặt, kín | 28.9 s, 117.7k mặt, kín |
  | sdf + marching tets | 20.0 s | 33.1 s |
  | vtk_loop (vtkLoopBoolean) | 10.0 s, kín | 14.1 s FAIL kín/đa tạp |
  | vtk_boolean | 10.3 s, kín | 15.4 s FAIL kín/đa tạp |
  Sai số lòng 0.003 mm, kênh 0.001 mm (sdf). Selfcheck ca có giao tuyến: vtk_loop khớp sdf thể tích 0.03%, vtk_boolean fail-closed. Chọn sdf vì ổn định; vtk_* giữ gọi được. Chỉ ca synthetic (không dùng ca thật).
- Test: 5 giải tích §7 (lòng 2.05±c, kênh 1.25 + thể tích, min thickness 0.5, kênh lệch trục cảnh báo thành mỏng, carve rời nhau) + fail-closed + preset + prosthetic + 10 Slicer offline. Full `tests slicer/ImplantVN/tests`: 2977 passed, 23 skipped (31m40). check_portability: 0 vi phạm.
- Còn L2: công thức M_gap/M_thk (CAD!0x18027fca0) dùng offset Euclid khe và khe+t; hình phụ 0x1802582e0 thay bằng cắt vỏ M_thk theo [đáy, đỉnh] mão [S]; tibase_margin_mm chưa tác động hình học; simplify 0.5 không áp.
- Cần Lead quyết: ống khói "tới đỉnh mão +1.0" (brief/§7, mặc định preset, lòng xuyên hết mão nên kênh vít thành thừa) khác §4.1 "quá đỉnh Ti-base 1.0" (tibase_top, kênh vít có tác dụng); UI chọn được.
- Hạn chế: bước SDF mão 22 s ở 300k mặt (numpy); chưa đo thành mỏng ở backend vtk_*; kiểm thành bỏ đỉnh sát mép mở (<1.5 spacing).

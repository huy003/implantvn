# AUDIT-V258 · Wave 7 · Kiểm chéo V2-58

VERDICT: FAIL

**Chưa ghép. Còn 1 P0 (G-1), 1 P1 (G-3) và 1 P2 (G-6), đếm theo mã Carbon.** Trục implant ngược vẫn có thể được ghi `CONSISTENT`. Độ cao nắp ở biên thay đổi theo phép quay. Đường tìm khe tự động chưa trả đúng loại lỗi khi đường kính implant không hợp lệ.

Codex kiểm độc lập ngày 16/12/2026 trên `team/AUDIT-V258`, CBCT_LPS, mm. Đối chiếu `carbon_round2_deep_geometry.md` mục 3, mô-đun 1 và mục 4. Các phép thử dưới đây chạy ngoài pytest, trừ mục ghi rõ pytest.

## P0 · G-1 vẫn nhận nhầm hướng implant

[guide_pipeline.py L977–991](../../ivn/guide_pipeline.py#L977) chọn trục PCA gần ±Z nhất khi thiếu `reference_up_lps`. Qua vùng mơ hồ quanh 45°, trục ngoài–trong có thể thắng với độ tách lớn. [L190–222](../../ivn/guide_pipeline.py#L190) kiểm dấu trên chính trục vừa chọn. `run_guide_from_pose` ở L1572 không truyền tham chiếu giải phẫu hay mặt lưới.

Tái hiện bằng đám mây 2000 điểm của Carbon, `default_rng(42)`, ba lượt uniform độc lập theo X, ngoài–trong `(0,cos θ,−sin θ)` và hướng nhai `up=(0,−sin θ,−cos θ)`, kích thước 30 × 7,5 × 22 mm. Giữ `bad=(0,−√(1−0.15²),0.15)`, chỉ đổi θ. Cột cuối dùng `strict_per_implant=True` trên bản vá.

| Hàm trên | Sai góc so với up | bad·up thật | bad·up đo | Kết quả cho bad |
|---|---:|---:|---:|---|
| 32° nền `689631e` | 90.46407016° | +0.39671654 | −0.92112379 | CONSISTENT |
| 32° bản vá | 3.52929558° | +0.39671654 | +0.38859891 | WARNING |
| 45° | GuidePipelineError | +0.59304056 | — | UNKNOWN |
| 48° | 90.46407016° | +0.63436729 | −0.77814408 | CONSISTENT |
| 60° | 90.46407016° | +0.78122719 | −0.63055355 | CONSISTENT |

- Seed 0..99, số lần nhận nhầm ở 32°/45°/48°/60° lần lượt **0/0/97/100** trên 100. Ở 32°, implant đúng 38° chuyển từ `WARNING` sang `CONSISTENT`. Ở 60°, trục đúng `−up` bị `WARNING`. Truyền `reference_up_lps=up` phục hồi sai số 3.52929558° và chặn bad.
- Ở 60° với seed 42, mặc định cũng trả `CONSISTENT`, `score=1.0`. Hai phép kiểm dấu ở implant và hướng lắp `−up_đo` đều `PASS`, tích vô hướng `0.6305535451855937`. Thử `run_guide_pipeline(prepare_only=True)` trên hộp tổng hợp với trục lắp trùng bad đã qua kiểm hướng và tới dựng thân, rồi bị chặn vì `iso-surface tự cắt 17 cặp tam giác`. Không kết luận có thể xuất STL sai.
- Bốn khối răng riêng 7 × 7,5 × 22 mm, mở đáy phía chóp, cho sai góc 0.00000000° ở 32°/45°/60°. Lưới kín ở 60° lệch 90.00000000°. **Đảo winding** `F[:,::-1]` trên lưới hở 32° cho `err=180.00000000° valid=WARNING bad=CONSISTENT`. [L941–948](../../ivn/guide_pipeline.py#L941) trả ngay pháp tuyến tổng nếu thiếu tham chiếu.
- Hoán vị đỉnh có ánh xạ lại mặt và xáo thứ tự mặt, giữ chiều quấn, 64 lần SE(3) ở 32° với ‖t‖ = 1000 mm. Max ‖n′−Rn‖ của đám mây, lưới hở, lưới kín lần lượt `8.23831119e-16 / 7.71185559e-15 / 7.60082270e-15`. Hai nhánh PCA dùng tham chiếu −Z quay cùng dữ liệu.
- Đúng phản ví dụ thiểu số hàm dưới 1/3 có mô hình và 1/4 không mô hình, điểm `0.5 / 0.25`. Chế độ strict trả `WARNING / WARNING`, mặc định vẫn `CONSISTENT / CONSISTENT` khi thiếu điểm răng. Pipeline còn kiểm dấu từng sleeve ở L616–620.

**Cần sửa** bằng cách kiểm chứng hướng từ mốc giải phẫu độc lập, truyền qua đường chạy chính và trả `UNKNOWN` khi không phân biệt được trục hay chiều pháp tuyến. Giữ test 48°/60° và đảo winding ở cổng hướng.

## P1 · G-3 còn mất chiều cao ngay trên cạnh

Cả sáu hướng ±X, ±Y, ±Z đều có `det=1.0` và 0 NaN. Phản ví dụ Carbon với đỉnh trong đa giác cho `I=1.4558809370648094 Rx=1.4558809370648094 abs(I-Rx)=0.0`. Sai số lớn nhất của 64 phép quay bất kỳ là `1.3322676295501878e-15` mm.

Đối chứng bằng tứ diện qua `validate_closed_mesh`. Dùng `up=(0,−1,0)`, footprint vuông `x,z∈[−5,5]` tại y=0, `n=(0,−cos 20°,sin 20°)`, độ sâu 2. Ba đỉnh đáy là `(±2,0,0)` và `(x,−4tan 20°,−4)`, đỉnh còn lại `2n`. Quay cả cảnh quanh X góc −90°.

| x (mm) | I (mm) | Rx (mm) | 24 phép quay bảo toàn trục có dấu |
|---|---:|---:|---|
| 4.99999999 | 1.4558809370648094 | 1.4558809370648094 | 24/24 cùng kết quả |
| 5 | 1.4558809370648094 | 0.0 | 12 lần mỗi giá trị |
| 5.00000001 | 0.0 | 0.0 | 24/24 cùng kết quả |

[guide_pipeline.py L1164–1171](../../ivn/guide_pipeline.py#L1164) dùng [insertion.py L467–478](../../ivn/insertion.py#L467). Phép đếm giao tia nhận một phía biên, bỏ phía kia khi cơ sở đổi. Cần xét riêng điểm trên đoạn cạnh trước khi lấy max, giữ cùng quy ước biên cho `footprint_with_levels`.

## P2 · G-6 còn lệch loại lỗi ở đường tìm khe

`site_from_pose` chặn đủ năm trường hợp bằng `GuidePipelineError` gồm nửa bề rộng −4/0, margin −1 và đường kính −1/0. `find_arch_site` chặn bề rộng và margin nhưng bỏ kiểm đường kính tại [L1045](../../ivn/guide_pipeline.py#L1045). Trên cung bán kính 21 mm khuyết 49°–62°, cả hai đường kính −1 và 0 đều cho `site_gap 4.129011756038693`. Hàm tìm khe đo bề rộng từ răng, nên lỗi chỉ xuất hiện khi `research_sleeve_input` dùng cùng cấu hình ở L1515 và để lọt `DecisionError`. Cần báo `GuidePipelineError` trước khi tạo plan. Không tạo được implant đường kính âm.

## Các phép thử còn lại

| Mã | Đáp án và số đo độc lập |
|---|---|
| P0 G-2 | `GuidePipelineError 61/61` gồm affine toàn 0, det 0, 1e−15 và −1, sai shape/hàng cuối, NaN/±Inf ở từng ô, window 0/âm/không hữu hạn/bool. Mask đặc (10,4,4), bước 2 × 2 × 0,2, tâm giữa bốn cột, r=1,3. Kỳ vọng tâm/biên 1,8/1,9 mm, đo `[1.8, 1.9000000000000001]`. Qua 256 SE(3), ‖t‖=1000 mm, `max errors [1.58539848e-13 1.58761893e-13]` mm, đều < 1e−10. Bước 0,2 × 0,2 × 2 cho `[18.0, 19.0]`. |
| P1 G-4 | `r=5.500000 N=358 area=479.873238663 intersections=0` với đường kính 5 và margin 16. Bán kính 5,0001 với margin 1e9 cho `area=442.016262991`. Sáu lần `find_arch_site` ở hai hướng ±Z với margin 1e6, bán kính đo 3.755158–19.714579. Kiểm độc lập từng cặp cạnh không kề cho 0 giao, diện tích có dấu theo up dương. r=4,9999 bị chặn ở `site_from_pose`. |
| P1 G-5 | Bốn lần `run_guide_pipeline(prepare_only=True)` trên hộp tổng hợp với/không `frame_lps`, mốc xáo thứ tự. FDI (46,) chọn (43,), (16,) chọn (13,). Cả bốn cho `Y.up=+1.000000000000 center_delta=0 dep=0`. `bsr_placed_fdi` đúng răng khi có frame. |
| P2 G-7 | `platform_lps=[NaN,0,0]` và ±Inf đều trả `GuidePipelineError`. Sleeve đã lưu thiếu catalog trả `Thiếu đối chiếu catalog (catalog_review) khi dùng saved_input`, thư mục đích không được tạo. |

**Giới hạn G-2.** L1493–1496 lấy tâm voxel giao trụ, tùy chọn cộng nửa độ dài chiếu của cả ô. Với ô [−1,1]³, up=(1,0,1)/√2, tâm trụ (1,0,−1)/√2 và r=0,1, tâm/cận trên là `0.0 / 1.4142135623730951` mm. Cực đại phần giao thực là √2−0,9 = `0.5142135623730951` mm. Chỉ diễn giải tùy chọn này là cận trên khi trụ xiên.

## Hai ca mẫu và kiểm tra tích hợp

`PythonSlicer 3.9.10`, NumPy 1.26.4, macOS, không GUI. Lấy đoạn trước `y ≤ P25(y)` theo Carbon. Kiểm trục mô phỏng `−up_toàn_cung / +up_toàn_cung` cho `CONSISTENT / WARNING` ở cả hai mẫu. Độ lệch so với toàn cung chỉ dùng đối chiếu nội bộ.

| Mẫu | Số điểm P25 | Lệch | Mào xương toàn cung (mm) | Sai số SE(3) (mm) |
|---|---:|---:|---:|---:|
| real_lower | 10603 | 15.5017° | −1.03143988 | 4.641e-14 |
| real_upper | 8739 | 21.8307° | −1.96274062 | 6.151e-14 |

`auto_window_specs` với mốc mô phỏng theo trục P25 cũng cho `Y.up=+1.000000000000 dep=0` ở cả hai. Kết quả nguyên văn từ `scripts/slicer_insertion_and_drill_check.py`

```text
[V2-33] real_lower PythonSlicer PASS 0.106190% -> 0.024128% backend=vtk steps=3 Euler=2
[V2-33] real_upper PythonSlicer PASS 0.000000% -> 0.277219% backend=vtk steps=3 Euler=2
```

- Pytest mục tiêu `test_v2_58*`, `test_guide.py`, `test_guide_pipeline*`, `test_v2_04*`, `test_audit_v204*`, `test_v2_47*` và `slicer/ImplantVN/tests/test_v2_33*` cho `163 passed, 2 skipped in 36.85s`. Hai test cần VTK.
- Chạy tiếp `PythonSlicer tests/test_guide_pipeline_real.py` cho `Ran 8 tests in 226.277s`, `FAILED (errors=1)`. `test_real_backend_ab_identical_results_and_faster` dừng tại `real_lower` trước so sánh do `ivn.ios_close.IOSCloseError: vòng vá tự cắt khi chiếu` (L325). Tái hiện đúng lỗi với module nền `689631e` nạp riêng từ blob `9be1a029`. Đây là lỗi đã có. Test cho phép chặn xuất đạt với `BLOCKED_FAIL_CLOSED` cả hai mẫu ở crop/half-width 10/10 mm. Hàm dưới lỗi vòng vá, hàm trên `đo 0.0001 mm < 3.0 mm - cận 0.3988 mm`. Không có STL thành công từ bench này.
- Mọi lệnh pytest và PythonSlicer qua `resource_guard.py --kind python --wait`, UTF-8 en_US, giới hạn luồng bằng 1. Cả .venv 3.14.6 và PythonSlicer nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V258/ivn/__init__.py`. Không chạy full suite, GUI, Windows hay nghiệm thu lâm sàng.

## Phạm vi và nguồn đối chiếu

- Trước commit audit, `git diff 689631e..3511244` đúng `ivn/guide_pipeline.py`, `tests/test_v2_58_guide_pipeline_p0_p1.py`, `outputs/agent_mailbox/to_claude/V2-58_DONE.md` (+919/−79). `git diff --check` sạch. Không sửa `ivn/guide_window.py`, G1–G3, `config/`, `tests/contracts/`. `git merge-tree --write-tree main HEAD` trả mã 0, cây `9d499667b032addcb95998498350d2295d147369` trùng HEAD, main ở `689631e`.
- Hai tệp Python đạt `AST_39_OK`. `OK: 0 portability violations found.` · `Windows readiness: 257 files, 0 findings (advisory)` · `check_wp_gate.py --repo "$PWD" --wp V2-58 --base main` cho `OK: WP V2-58 passed anti-shortcut & anti-overfit gate.`
- BSR tại `~/Desktop/blue` gồm `x/kb/K3_guide_dossier.md`, `x/tech/functions.sqlite` (BlueSkyPlan.exe 0x140275540, 0x140269860, 0x140b532d0, 0x140b51fb0, 0x140b53a30, 0x140b540e0), `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` và `01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml`. Quy tắc bỏ phiếu và đặt cửa sổ không chứng minh PCA nhận đúng trục.
- OSS tại `~/Desktop/implant/opensource`, đối chiếu dấu platform → apex và cơ sở thuận trong `Dental-CBCT-Viewer/src/core/{implantGeometry,guideGeom}.ts`, `DentCraft/crates/dentcraft-design/src/geometry.rs` và kiểm hướng theo hàm trong `dentistry-implant-planner/dentistry/{plan_geometry,ridge}.py`. Không dùng ngưỡng mới để phân loại kết quả.

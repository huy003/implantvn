# AUDIT-V253R · Wave 6 · V2-53 · Kiểm chéo vòng 2

VERDICT: FAIL

**0 P0, 1 P1 còn tái hiện, 2 P2** trong phạm vi kiểm lại. Codex kiểm độc lập bản vá `50d5bf9` của Gemini 4 Carbon High trên `team/AUDIT-V253R`.

**P1 · P3-R.** X vẫn phụ thuộc thứ tự đỉnh khi các moment không xác định được hướng hoặc dấu. Trên yên ngựa, chỉ đổi chỉ số đỉnh đã làm mẫu in từ `draft_print_model` lệch **0.701592306613 mm**. Cùng lỗi xuất hiện sau khi gộp đỉnh trùng và xoay ca quét. Bản vá đã khắc phục sai lệch vòng 1 trên `real_lower`. Hai hàm đạt cả 10 lần dựng lại dưới SE(3).

## 1. Phạm vi và cách đo

- `git diff 322561f..50d5bf9` chỉ sửa `ivn/print_model.py`, `ivn/tooth_isolate.py`, `tests/test_v2_53_tooth_and_print_model_p1.py` và `outputs/agent_mailbox/to_claude/V2-53_DONE.md`. `4 files changed, 267 insertions(+), 38 deletions(-)`. `git diff --check` sạch. Không đổi G1–G3, `config/`, `tests/contracts/` hay các module Lead bảo vệ. So với `main...HEAD` còn có báo cáo vòng 1 từ trước bản vá.
- `git merge-tree --write-tree main HEAD` tại `main 689631e`, `HEAD 50d5bf9` trả `2e62e01ca98ecad56d0308f27e9a9ae206911f1c`, rc=0. Không merge hay push.
- Ghi lại khung do chính `_frame` trả về bên trong `_hollow`. Hoàn nguyên tư thế bằng `frames.inverse_rigid` sau `frames.assert_rigid`. Đo góc bằng `atan2(‖a×b‖, a·b)` theo độ, giữ dấu trục. `surf_hausdorff_mm` (HD) lấy max khoảng cách từ **mọi đỉnh** sang tam giác của lưới kia, cả hai chiều, bằng `mesh_offset.unsigned_distance_to_mesh` như bài V2-53. Đây là phép đo lấy mẫu ở đỉnh, không chứng minh cận trên liên tục cho mọi điểm trên mặt. Đo lại topology và `self_intersections(check_patch=True)` trên từng đầu ra.

## 2. P1 · Phản ví dụ tái lập được

Yên ngựa 11×11 của bài P-3 có `x=1.2i, y=1.2j, z=0.2((x−6)²−(y−6)²)` mm, i,j từ 0 đến 10. Ô có góc đầu a = 11i+j, hai tam giác (a,a+11,a+12) và (a,a+12,a+1). Dùng `np.random.default_rng(seed)`, hoán vị đỉnh, ánh xạ chỉ số bằng hoán vị nghịch, hoán vị mặt rồi xoay vòng từng bộ ba 0/1/2 bước sang trái. Giữ nguyên chiều pháp tuyến. Đối chứng V chỉ đổi chỉ số đỉnh, F chỉ đổi thứ tự mặt và xoay vòng.

| Đường chạy | Biến đổi | x_deg | z_deg | surf_hausdorff_mm |
|---|---|---:|---:|---:|
| `hollow_print_model` wall 1.2, base 6, không mịn/giảm | V+F 2531 | 180 | 5.81023130115e-15 | 0.565515261785 |
| `draft_print_model` wall 1.5 | V 2531 | 180 | 0 | 0.701592306613 |
| như trên | F 2531 | 2.38544957514e-15 | 3.97569335183e-15 | 3.07674029821e-15 |
| như trên | V+F 2531 | 180 | 5.81023130115e-15 | 0.701592306613 |
| như trên, yên ngựa có đỉnh trùng | SE(3) 419 | 180 | 1.19684218781e-13 | 0.701592306613 |
| như trên, mặt phẳng 15×19 bước 1 mm có đỉnh trùng | SE(3) 263 | 180 | 7.65737143145e-14 | 1.49097469363 |

Để kích hoạt `ios_close._weld_exact`, thêm bản sao đỉnh 0, thay duy nhất `f[0,0]` bằng chỉ số mới. So với mẫu cũng có đỉnh trùng ở tư thế gốc. Ở tư thế gốc, thêm đỉnh trùng cho HD = 0 ở cả hai hình. `draft_print_model` gọi `hollow_print_model(prepare_open_ios=True)` với base 4, sm 1, dec 0.05. Yên ngựa giữ `F=12662 removed=0 Euler=2 components=1 hits=0 wall=1.486058389`, mặt phẳng giữ `F=8724 removed=0 Euler=2 components=1 hits=0 wall=1.490126580`.

**Lỗ thoát đổi vị trí.** Tại `ivn/print_model.py:410–411`, `clearance.argmax()` lấy ô đầu trong nhiều ô đồng hạng. Khi X lật, ô đó ứng với điểm khác trên đáy. Đọc tâm lỗ trên mặt phẳng đáy từ chính `_hollow`, đưa về cùng tư thế và kiểm HD độc lập bằng `vtkStaticCellLocator` cho kết quả sau.

```text
saddle 419 drain_argmax_ties 4 4 drain_shift_mm=0.707106781186 vtk_hd=0.701592306613
flat 263 drain_argmax_ties 20 20 drain_shift_mm=4.52769256907 vtk_hd=1.49097469363
```

### Kiểm tra đối xứng và đối chứng

Mỗi hình chạy 32 seed 2530…2561 cho từng chế độ V+F, V và F. Đĩa quạt có tâm và 48 điểm, θ = 2πk/48, r = 9 + 1.5 cos(nθ) mm với n = 2,3,4 hoặc r = 9 mm cho đường tròn. Cột đếm dùng `x_deg > 1e-4`. Cột HD là một lần dựng vỏ với seed ghi trong bảng, wall 1.5, base 4, không mịn/giảm, trừ yên ngựa dùng 1.2/6.

| Hình | Số lần X đổi V+F / V / F | max x_deg V+F | Seed V+F | HD (mm) |
|---|---:|---:|---:|---:|
| Mesa lệch tâm 15×19 | 0 / 0 / 0 | 4.03213307754e-15 | 2530…2532, max | 7.1054273576e-15 |
| Yên ngựa | 16 / 16 / 0 | 180 | 2531 | 0.565515261785 |
| C2 | 19 / 19 / 0 | 180 | 2531 | 1.47987768767 |
| C3 | 26 / 26 / 0 | 120 | 2531 | 0.306107417363 |
| C4 | 26 / 26 / 0 | 180 | 2531 | 0.499999937569 |
| Tròn đều | 32 / 32 / 0 | 180 | 2530 | 0.642660911349 |
| C3, cộng 0.0001 mm vào r tại k=3 | 26 / 26 / 0 | 120.000034503 | 2531 | 0.30610733727 |

Tất cả khung trong bảng hữu hạn, `|det−1| ≤ 2.22e-16`, `max z_deg=7.05547295462e-15`. Ca gần C3 đã phá đối xứng chính xác mà lỗi vẫn còn. Các bài mới trong diff chỉ hoán vị hoặc gộp đỉnh trên mesa **lệch tâm**. Bài yên ngựa chỉ đổi tư thế, giữ nguyên chỉ số.

**Nguyên nhân.** `ivn/print_model.py:275` lấy đỉnh đầu tiên trong nhóm bán kính cực đại khi các tensor hòa. Dòng 298–299 dùng đỉnh đầu tiên trong nhóm |u| cực đại để chốt dấu khi mọi moment lẻ đều nhỏ. Hai phép chọn đều phụ thuộc thứ tự mảng. Với hình đối xứng quay chính xác, không thể suy ra một X có dấu duy nhất vừa bất biến đánh số vừa đẳng biến theo mọi phép quay chỉ từ hình học. Cần quy định hướng tham chiếu đi cùng tư thế hoặc xử lý rõ trường hợp mơ hồ và bảo đảm vỏ cùng lỗ thoát bất biến. Thêm kiểm thử hoán vị và gộp đỉnh trên yên ngựa, gồm so sánh đầu ra.

**P2 · Z khi triệt tiêu pháp tuyến.** `ivn/print_model.py:321` thay DCT bằng `support[0]`. Bát diện kín với sáu đỉnh ±8 mm trên ba trục, tám mặt cùng diện tích, chỉ hoán vị F làm Z đổi **28/32**, tối đa **180°**. Đây là biến thể của P2-5 vòng 1, chỉ đo `_frame`. Hai IOS hở không đi nhánh này.

## 3. P2-2 · Nhiễu 2 ppm đạt, còn nhạy tại đúng 1.01

Phantom nhãn 4 tại `[k,j,i] = [2:19,4:6,4:6]`, kích thước 2×2×17. Chóp giải tích ở `(4.5 sx, 4.5 sy, 1.5 sz)`, chiều dài `17 sz`. Đọc sub thực tế từ gốc lưới truyền cho `iso_surface`, kiểm lại bằng kích thước trường EDT. Đo chuẩn Euclid sai số chóp sau hoàn nguyên tư thế. Tất cả dùng `flying_edges`, Euler 2, một thành phần, 0 tự giao.

| Spacing (mm) | sub | F | Chóp z / dài chuẩn (mm) | Sai số chóp lớn nhất (mm) | Tư thế |
|---|---|---:|---:|---:|---|
| (0.2,0.2,0.2) | [1,1,1] | 284 | 0.3 / 3.4 | 2.48253415325e-16 | gốc |
| (0.2,0.2,0.2000004) | [1,1,1] | 284 | 0.3000006 / 3.4000068 | 9.53676213555e-08 | gốc, `2ppm faces_equal True` |
| (0.2,0.2,2.0) | [2,2,20] | 10940 | 3 / 34 | 3.78427884832e-13 | gốc + 5 SE(3) |
| (0.1,0.1,2.0) | [2,2,40] | 21820 | 3 / 34 | 2.36289382135e-13 | gốc + 5 SE(3) |

Hai tỷ lệ 1/10 và 1/20 đạt ngưỡng sai số chóp 1e-11 mm. Cả hai có `apex_z=3` ở tư thế gốc. Tăng spacing trục k 2 ppm trên hai ca mẫu giữ sub [1,1,1], F 27532→27532 và 9380→9380. Với hai seed cạnh khoảng mất răng, `real_lower` đổi 3 voxel ở bước phân vùng (58235→58232), `real_upper` đổi 0. Khi cố định mask đã chọn trước khi đổi spacing, cả hai cho `same_selection True same_faces True`.

**P2 · Ngưỡng 1.01.** Dòng 284 của `ivn/tooth_isolate.py` so sánh trực tiếp với `s_min * 1.01` sau khi tính chuẩn các cột affine. Ở (0.2,0.2,0.202) mm, xoay cùng phantom với seed 0…9 làm **4/10** tư thế (1,4,6,9) đổi lưới. Tại sz = 0.20199999 và 0.20200001 mm, hai phía lần lượt cho F = 284 và 1692.

```text
thin (0.2, 0.2, 0.202) None sub [1, 1, 1] F 284 apex_z=0.3035024831295013 err3D_mm=0.000502483129501 len_err_mm=-0.00100489401817
thin (0.2, 0.2, 0.202) 1 sub [2, 2, 3] F 1692 apex_z=0.303000000000111 err3D_mm=1.47413664e-13 len_err_mm=-1.86517468137e-14
```

Nên xử lý sai số làm tròn của chuẩn cột ngay tại ngưỡng và kiểm hai phía dưới SE(3). Nắp sub-voxel sau làm tròn ở dòng 289–291 không đổi trong diff, chưa kiểm lại mức RAM cực đại vòng 1.

## 4. Hai ca mẫu qua đường sản xuất

Dùng `auto_mesh_index` như script chuẩn. `real_lower` có 2 đỉnh trùng, `real_upper` có 0. Dựng lại từ IOS ban đầu bằng `draft_print_model(v,f,1.5)` ở từng tư thế, không xoay kết quả cũ để thay cho dựng lại. Mọi SE(3) trong báo cáo dùng `Rotation.random(random_state=seed)` với t = (1000,−1000,1000) mm. Năm seed chung là 263, 301, 419, 577, 811.

```text
real_lower MAX x_deg=7.08911751728e-13 z_deg=7.45494238696e-13 surf_hausdorff_mm=0.00518628375222
real_upper MAX x_deg=7.30822819857e-13 z_deg=7.82036769689e-13 surf_hausdorff_mm=1.24471804641e-12
real_lower raw perm 2530 x_deg=8.75409652714e-14 z_deg=6.06719984188e-14 surf_hausdorff_mm=6.86142979441e-14 F=130966 removed=109 Euler=2 components=1 hits=0 wall=1.452750329
real_lower raw perm 2531 x_deg=7.67435621773e-14 z_deg=1.42527913549e-13 surf_hausdorff_mm=1.05180727012e-13 F=130966 removed=109 Euler=2 components=1 hits=0 wall=1.452750329
```

**10/10 đạt** X < 1e-4°, HD ≤ 0.1 mm và `Euler=2 components=1 hits=0`. Cả năm tư thế mỗi hàm giữ nguyên F, số mặt bỏ và sampled_min đến chín chữ số thập phân, lần lượt `F=130966 removed=109 wall=1.452750329` và `F=133376 removed=157 wall=1.431283080`. HD lớn nhất của hàm dưới xuất hiện ở seed 263 và 419, hàm trên ở 811.

Với `real_lower`, hoán vị thêm V+F **sau** prepare để tránh `_weld_exact` sắp lại đỉnh và che phụ thuộc chỉ số. Đo riêng khung qua seed 2530…2532 cho max X = 1.76586194796e-13°, Z = 4.24151890523e-13°. Các sai số cỡ 1e-13 tương ứng với độ chính xác số học của phép đo.

## 5. Kiểm tra bắt buộc

- Mọi lệnh pytest và PythonSlicer qua `resource_guard.py --kind python --wait`, `PYTHONPATH="$PWD"`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, giới hạn một luồng cho OPENBLAS, OMP, MKL, VECLIB, NUMEXPR, VTK SMP, ITK và `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Cả .venv 3.14.6 và PythonSlicer 3.9.10 nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V253R/ivn/__init__.py`.
- `pytest -q -rs` trên `tests/test_v2_53_tooth_and_print_model_p1.py`, `tests/test_v2_22_tooth_isolate.py`, `tests/test_v2_37_print_model_prosthetic.py`, `slicer/ImplantVN/tests/test_v2_30_tooth_seg_ui.py`, `slicer/ImplantVN/tests/test_prosthetic_step.py`. .venv thiếu vtkmodules ở dòng 276. Kiểm riêng cùng phép chuyển mesh cầu VTK và RAS→LPS trong PythonSlicer cho `PythonSlicer VTK roundtrip PASS`, giữ nguyên số skip của pytest.
- `scripts/slicer_prosthetic_print_check.py` và `scripts/bench_v2_22_tooth_isolate.py --real` đều trả rc=0 trong PythonSlicer. Trích log kiểm mẫu in và các cổng bên dưới.

```text
154 passed, 1 skipped in 458.89s (0:07:38)
[V2-37] real_lower F=130966 Euler=2 components=1 hits=0 area=13093.99 volume=10004.87 sampled_min=1.453 removed=109
[V2-37] PythonSlicer real_lower PASS
[V2-37] real_upper F=133376 Euler=2 components=1 hits=0 area=13178.57 volume=10076.90 sampled_min=1.431 removed=157
[V2-37] PythonSlicer real_upper PASS
AST_39_OK ivn/print_model.py
AST_39_OK ivn/tooth_isolate.py
AST_39_OK tests/test_v2_53_tooth_and_print_model_p1.py
OK: 0 portability violations found.
Windows readiness: 256 files, 0 findings (advisory)
OK: WP V2-53 passed anti-shortcut & anti-overfit gate.
```

| Bench `--real` | FDI | volume_mm3 | mesh_volume_mm3 | axial_extent_mm | faces |
|---|---:|---:|---:|---:|---:|
| real_lower | 46 | 465.8800000000027 | 465.44266666666937 | 22.52926175022144 | 27532 |
| real_upper | 24 | 482.2151250000007 | 480.3661406250005 | 19.037352780098825 | 9380 |

Hai ca có `mesh=flying_edges`, `components=1`, `euler=2`, `intersections=0`, `stencil_match=true`, `pose_match=true`. Giá trị sampled_min của mẫu in khác vòng 1 (1.469/1.461 mm) và khớp DONE mới. Đã chạy `ast.parse(feature_version=(3,9))` và `compile`, `check_portability.py`, `check_windows_readiness.py`, `check_wp_gate.py --repo "$PWD" --wp V2-53 --base main`. Hai module sửa không nằm trong `ALGO_PREFIXES` hoặc `UI_REAL_CASE_PREFIXES` của gate nên đã kiểm bằng chứng riêng.

## 6. Nguồn và giới hạn

- BSR tại `/Users/dinhphuhuy/Desktop/blue` gồm `x/kb/K8_segmentation_dossier.md`, `K9_prosthetic_mesh_dossier.md` và `x/tech/functions.sqlite`. Đối chiếu tám địa chỉ của DONE, BlueSkyPlan.exe 0x140d65f80, 0x140d77720, 0x140bc4840, Splint.exe 0x1403da610, BSP_CAD.dll 0x18027dd50, 0x18027f6f0, 0x1806eb920, 0x1801e3920. Soát `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_*` và đọc trực tiếp `01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{ChangeLog.txt,wizard.xml,CNNRuntime/models/models.xml}` bằng bsdtar. Có mô tả Hollow và làm phẳng đế. Chưa thấy quy tắc phá hòa X hoặc ngưỡng 1.01 trong phần đối chiếu.
- OSS tại `/Users/dinhphuhuy/Desktop/implant/opensource`. `DentCraft/crates/dentcraft-design/src/orient.rs` tính covariance trọng số diện tích và xử lý hướng mơ hồ. `Dental-CBCT-Viewer/src/core/toothSetup.ts` ghi rõ dấu trục PCA tùy ý. `dentistry-implant-planner/dentistry/metrics.py` dùng EDT theo spacing. `Slicer-FSP/Modules/RegisterModule/RegisterModule.py` dùng chênh lệch tuyệt đối, khác ngưỡng tỷ lệ của V2-53.
- Mức kiểm chứng gồm phantom và hai ca mẫu nội bộ bằng backend PythonSlicer trên macOS. Không chạy toàn bộ pytest, GUI Qt/MRML, máy trạm Windows hay nghiệm thu lâm sàng. Không lặp toàn bộ ma trận vòng 1 ngoài diff. Giữ kết quả ở mức ESTIMATED. Cần vá P1 và kiểm chéo lại trước khi chấp nhận V2-53.

# AUDIT-V249 — kiểm chéo độc lập V2-49

VERDICT: FAIL

**P0 = 0 · P1 = 1 · P2 = 2.** Đề nghị chặn merge vì P1. Một lưới rất nhỏ có mặt trùng làm số cửa sổ trắc địa tăng theo cấp số nhân trước khi giới hạn số bước có tác dụng. Trên lưới hợp lệ còn một trường hợp dải chạy vòng quanh trụ. Hai ca mẫu đều qua K21/K23.

Ngày 16/12/2026, Codex kiểm chéo bản của Gemini 4 Carbon High. Đối tượng là `team/V2-49` tại `3830d0e4242e0b0930510301ab7e3ca5a3229704`, nền `112f7aa`, worktree `team/AUDIT-V249`. Các probe độc lập chạy ngoài repo. Đơn vị mm, frame CBCT_LPS cho hình học đã đặt tư thế.

## Phát hiện và cách tái hiện

### P1 — API trắc địa có thể dùng hết RAM khi cạnh có nhiều mặt kề

Ở `ivn/crown_bottom.py:372–380`, cạnh có k mặt sinh k(k−1) chuyển tiếp. Dòng 446–462 nhân bản cửa sổ theo từng chuyển tiếp. Dòng 505 chỉ xét loại dải kém hơn khi hình chiếu đỉnh nằm hẳn bên trong dải. Dòng 569–574 nối toàn bộ kết quả. `max_hops` ở dòng 820 giới hạn chiều sâu, không giới hạn số cửa sổ cùng sống hay dung lượng cấp phát.

**Tái hiện có giới hạn.** Dùng hai hàng điểm `V[j*n+i]=(i*h,j*h,0)`, mỗi ô i có hai mặt `(i,i+1,i+n+1)`, `(i,i+n+1,i+n)`. Xếp nhóm mặt thứ nhất trước, rồi nhóm thứ hai. Gọi `geodesic_from_margin` với `method="dijkstra_ks"`, cutoff 1.5. Dùng `sys.settrace` đọc `len(cur_he)` tại dòng 480, ngắt ngay khi vượt 50.000. Không chạy bản nhân đôi đến khi hết bộ nhớ.

| Đầu vào | Số cửa sổ sống theo lượt, đo trực tiếp |
|---|---|
| n=3, h=0.1, vòng [0,1,4], 4 mặt | 5, 4, 1. max(w)=0.1 |
| Cùng vòng, `np.repeat(F,2,axis=0)`, 8 mặt | 10, 30, 46, 114, 190, 478, 682, 1754, 2902, 7658, 10794, 28826, 47058, **129194** rồi ngắt |
| n=16, h=0.0625, nguồn [0,16], 30 mặt | 1 cửa sổ mỗi lượt × 30. max(w)=0.9375 |
| Cùng nguồn, 60 mặt sau nhân đôi | 2, 6, 14, 42, 74, 222, 486, 1458, 2738, 8214, 18014, **54042** rồi ngắt |

Trên 8 mặt, một lần gọi riêng `_expand_he_transitions` đã trả 89.480 hàng. Bản nền trả max(w)=0.1 trên 8 mặt và 0.9375 trên 60 mặt. Nguồn đơn [0] trên 8 mặt vẫn kết thúc với w[5]=0.223606797749979.

**Cận dưới suy ra, tách khỏi số đo.** Trên dải 30 mặt, bề rộng nhỏ nhất đo được là 0.062499999999999924, khoảng lệch lớn nhất của τ tại đỉnh tới đầu dải là 7.632783294297951e-17, nhỏ hơn 1e-13. Đường đi thẳng không thỏa `straddle`, đi hết 30 mặt với s lớn nhất 0.9375000000000001. Khi nhân đôi, mỗi mặt tiếp theo có hai bản sao hoàn toàn đồng nhất, giữ nguyên hình học và phép thử này. Chỉ tính đường tiến thẳng đã có ít nhất 2³⁰ bản ở lượt 30. Sáu mảng `cur_he,U,t_vec,n_vec,tau0,tau1` cần 72 byte/cửa sổ, suy ra **77.309.411.328 byte (72 GiB)**, vượt RAM 16 GB. Chưa tính nhánh phản xạ hay mảng tạm. Không có phép đo RSS 72 GiB.

**Phạm vi.** API công khai nhận trực tiếp lưới này qua `_distance_mesh`. Đường dựng K23 gọi `validate_closed_mesh` trước và đã từ chối mẫu trùng với lỗi cạnh có hướng lặp. Không ghi nhận OOM trên hai ca mẫu. Đề nghị từ chối mặt trùng và cạnh hơn hai mặt trước khi mở rộng, hoặc quản lý cửa sổ trùng và bị lấn át nếu cần hỗ trợ lưới đó. Kiểm ngân sách trước `repeat` và `concatenate`, trả `CrownBottomError` khi vượt. Không hàn các đỉnh gần nhau. Kiểm lại hai mẫu trên với trần tài nguyên.

### P2-1 — tăng cutoff làm mất kết quả trên trụ đa tạp

Dựng hai vòng đều 256 đỉnh bán kính 0.05, z=0 và 0.499, đánh số lần lượt. Nối i tới j=(i+1) mod 256 bằng `(i,j,j+256)` và `(i,j+256,i+256)`. Vòng nguồn `[0,1,2,3,259,258,257,256]` dài 1.005362922971432. Bản kín thêm hai quạt tam giác tâm nắp hướng ra ngoài, 1 thành phần, χ=2, qua `validate_closed_mesh`.

| Lưới | Nền tại cutoff 1.5 | V2-49 tại 0.25 và 0.8 | V2-49 tại 1.4 và 1.5 |
|---|---:|---:|---|
| Hở, 512 mặt | 0.15462138240007114 | 0.1546213824000674 | `trải phẳng dải trắc địa không hội tụ sau 2000 bước` |
| Kín, 1024 mặt | 0.1 | 0.09996988186962058 | `trải phẳng dải trắc địa không hội tụ sau 2048 bước` |

Số hữu hạn trong bảng là max(w). Khi trải phẳng thành trụ hở, xa nhất là 126 dây cung, tức `126 × 2R sin(π/256) = 0.15462138240007106`. Tăng cutoff quá khoảng cách này phải giữ các kết quả. Dải quay lại cạnh cũ khi hình chiếu ở đầu dải, không bị loại ở dòng 505. Vòng lặp có giới hạn và báo lỗi ở dòng 575. Nên loại cửa sổ bị lấn át khi quay lại cùng cạnh có hướng và cùng khoảng, kể cả khi chạm đầu mút.

Với preset gốc và khe 0.2, `build_crown_bottom` trên trụ kín cũng báo lỗi 2048 bước. Bản nền qua bước trắc địa nhưng bị cổng thể tích từ chối ở bước sau. Đây là hồi quy về hội tụ, chưa chứng minh mất một kết quả CAD vốn đạt đầy đủ các cổng.

### P2-2 — cận hòa đổi cực tiểu gần nhau và vẫn phụ thuộc sai số biến đổi

`ivn/margin_line.py:1477–1488` dùng `tol = 16384 × 2⁻⁵³ × max‖p−centroid‖` trên tổng hai độ cao. Với vòng tròn đều bán kính 3, n=8, trục +Z, chỉ đặt z[1]=−1e-12. Tổng độ cao là `[0,-1e-12,0,0,0,-1e-12,0,0]`, tol=5.4569682106375694e-12. Cực tiểu đầu tiên là 1. Nền trả 1, V2-49 trả 0 ngay tại gốc. Với z[1]=−5.5115378927439456e-12, đầu vào trả 1 nhưng 35/100 khứ hồi ở t=1000 đổi ID (seed 249, SO(3) ngẫu nhiên, hướng t ngẫu nhiên chuẩn hóa).

Đo trên n=3,4,5,7,8,11,32, mỗi n có 60 phép quay cho mỗi t. Dùng `default_rng(249)`, duyệt t rồi n, mỗi lượt `Rotation.random(random_state=rng)` rồi chuẩn hóa ba mẫu chuẩn cho hướng t. Ma trận và nghịch đảo qua `ivn.frames`. Số dưới đây là số lần sai trên 420 so với hòa → 0 hoặc hạ điểm 1 → 1.

| ‖t‖ | Hòa R=3 một chiều | Hòa R=3 khứ hồi | Hòa R=0.05 khứ hồi | R=3 khứ hồi, lệch 1e-12 / 1e-11 | R=3 khứ hồi, từng mức 1e-10…1e-6 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 420 / 60 | 0 |
| 60 | 0 | 0 | 0 | 420 / 60 | 0 |
| 150 | 0 | 0 | 0 | 420 / 60 | 0 |
| 500 | 0 | 0 | 17 | 420 / 60 | 0 |
| 1000 | 0 | 0 | 115 | 420 / 60 | 0 |
| 100000 | 63 | 162 | 271 | 322 / 129 | 0 |

Vòng R=0.05 là phép thử API dưới chu vi tối thiểu preset K21. Ở R=3 và t≤1000, lỗi hòa gốc của AUDIT-V207R không tái hiện. Cả 140 dịch vòng và đảo thứ tự ở lệch 1e-6 cho đúng cặp và ID đầu theo thứ tự mới, kể cả n chẵn có hai biểu diễn của một cặp. Vòng trùng điểm hoặc thẳng hàng cho ID 0 ở hàm nội bộ, API `waxup_opposites` từ chối bằng `MarginLineError` ở cả 7 cỡ. ID chỉ ghi vào `quality["lowest_phase_pair_vertex_id"]`, không dời bờ. Cần mô tả khoảng hòa số học và miền tư thế đã kiểm, tránh khẳng định bất biến tuyệt đối khi đầu vào mất chính xác.

## Đối chứng hình học độc lập

Các phép thử dưới dùng seed 20261216, SO(3) ngẫu nhiên, ‖t‖=0,60,150,500,1000. E là khoảng cách Euclid tới đoạn gần nhất trên toàn vòng hoặc tới nguồn đơn. Kiểm hai chiều trên cạnh có hai giá trị hữu hạn. Các sai lệch cỡ làm tròn được giữ nguyên trong bảng.

| Hình học | Đáp án và phép thử | Số đo V2-49 |
|---|---|---|
| 360 mặt gấp đẳng cự | Lưới hở 13×11, bước 1, bản lề y=4. Vòng chữ nhật từ (1,1) tới (11,9), nhiễu nội thất đến 0.19, giữ bản lề. So với khoảng cách điểm–đoạn trước khi gấp, đổi thứ tự vòng, lật toàn bộ hoặc một phần mặt | max sai số tuyệt đối 1.7785772854495008e-13, min(w−E)=−3.552713678800501e-15, max vi phạm cạnh 1.3322676295501878e-15 |
| 60 quạt yên ngựa | 6/8/12/24 tia bán kính ngang 1, cao luân phiên ±0.5/1/2, bốn vòng đồng dạng. Tổng góc >2π. Với góc ngắn hơn α giữa hai tia, dùng định lý cos tại min(α,π), gồm 2080 so sánh qua đỉnh | max sai số 1.509903313490213e-13, min(w−E)=−3.552713678800501e-15, max vi phạm cạnh 2.4424906541753444e-15 |
| 75 phép thử tam giác mảnh | Diện tích nhỏ nhất 1.0000000000287557e-06 mm², nguồn điểm, cạnh và vòng. So với khoảng cách phẳng | max sai số 1.0702549957386509e-13, min(w−E)=−1.7763568394002505e-15, max vi phạm cạnh 9.992007221626409e-16 |
| 25 tư thế hai lá cách 1e-7 | Hai lưới 10×8 nối tại x=9. Đỉnh đối diện nguồn (1,1) phải đi qua mép, w=13.0000001. Tháo mép để kiểm hai thành phần | 13.000000099999852…13.00000010000011. max sai số toàn lưới 2.717825964282383e-13, min(w−E)=−5.329070518200751e-15, max vi phạm cạnh 5.329070518200751e-15. Khi tháo mép có 0 đỉnh hữu hạn ở lá kia |

| Góc gấp | Hụt lớn nhất nền chưa đặt pose | Hụt lớn nhất V2-49 trên 60 lượt mỗi góc |
|---:|---:|---:|
| 30° | 0.0629807361817516 | 1.7785772854495008e-13 |
| 60° | 0.29289321881345254 | 1.4366285938649526e-13 |
| 90° | 0.29289321881345254 | 1.7363888105137448e-13 |
| 120° | 0.32696739252438434 | 1.4588330543574557e-13 |
| 150° | 0.3709212274068414 | 1.341149413747189e-13 |
| 178° | 0.39544953712410535 | 1.376676550535194e-13 |

Nguồn rỗng, đỉnh cô lập, mặt thẳng hàng, cạnh lặp chỉ số đều ném `CrownBottomError`. Lặp nguồn [0,0,0] cho w cuối = 5.385164807134504 = √29. Trên lưới 12², 24², 40² và 64² đỉnh, bước 1.5/n, nguồn giữa, cutoff 1.5, hai mặt `z=1.2(x−0.75)(y−0.75)` và `z=0.015 sin(35x) cos(31y)` đều kết thúc. Ở 7938 mặt lần lượt 0.51643 s và 0.37089 s, tối đa 23550 và 13398 hàng mỗi lần mở rộng. RSS đỉnh tích lũy cả tiến trình probe là 190038016 byte. Không thấy vòng lặp vô hạn.

## Phạm vi, nguồn và kiểm tra tích hợp

- `git diff 112f7aa..HEAD` trước báo cáo chỉ có `ivn/crown_bottom.py`, `ivn/margin_line.py`, `tests/test_v2_49_geodesic_and_se3_invariance.py`, `outputs/agent_mailbox/to_claude/V2-49_DONE.md` (+921/−27). `git diff --check` sạch. So AST cho thấy sáu hàm mới ở crown_bottom, chỉ hai hàm cũ thay đổi là `geodesic_from_margin` và `_opposite_pairs`. Docstring dòng 21–24 và 887–895 vẫn mô tả KS cũ.
- Không sửa `ivn/crown.py`, `ivn/crown_eval.py`, `config/`, `tests/contracts/`, G1–G3 hay kiểm `margin_mesh_sha256` của K23. Không thêm `vtkCleanPolyData`. Các test đối kháng sẵn có chủ động làm đổi topology để kiểm chặn hash. `git merge-tree --write-tree main HEAD` với main `74129d4` trả `3023e8e17d8d6e8ed1bce732c23057ad773f1664`, mã 0. Đây là kiểm xung đột cây, chưa chạy trên cây ghép.
- Đọc lại `docs/audit/AUDIT_V207R.md`, tracker R-12-02/R-17-07 và ma trận F08–F10. Trong `/Users/dinhphuhuy/Desktop/blue`, đối chiếu `x/kb/findings/R_G2_crown_bottom_L3.md` §2, shard R-17 và `x/tech/functions.sqlite`, module `BSP_CAD.dll_0A36E0CD3BAC`. Các địa chỉ 1800fc800, 1800b24f0, 1800b3000, 18009ff70, 1800a0d30, 1800fcd60 cho thấy đường FMM/GW, scalar ≤0 và cutoff g+L. K23 dùng ID vòng tường minh. Trải phẳng là lựa chọn riêng của V2-49. Nhóm 1800e1550, 1800caf10, 1800ca6a0, 1800cab60 đối chiếu ghép lệch π và giữ cực tiểu đầu. Không có căn cứ từ đó cho hệ số 16384.
- SHA-256 của `01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/BSP_CAD.dll` đọc trực tiếp bằng luồng giải nén là `0a36e0cd3bac0cbf591facec64462aa901a8254a66710ab2977c2e8813149412`, khớp `x/tools/output/inventory/unique_binaries.csv`. Kiểm thêm `wizard.xml` và `CNNRuntime/models/models.xml` trong cùng archive. Chưa chạy đối chiếu số trực tiếp trên binary BSR.
- Quét mã 13 repo ở `/Users/dinhphuhuy/Desktop/implant/opensource/`. DentCraft `70882f9`, `crates/dentcraft-design/src/inner.rs:731–774` dùng khoảng cách Euclid tới đa tuyến cho vòng kề rồi lan qua cạnh, `margin.rs:275–306` quy tâm và dựng trục, `crates/dentcraft-mesh/src/path.rs:69–156` dùng A* có chi phí cạnh. CrownBench `442dfb2`, `evaluators.py:75–103` đo mean/max khoảng cách điểm bờ tới mặt mão. Các phép đo đó không thay được đối chứng nội tại trên lá gấp.

## Hai ca mẫu tại chỗ và cổng kiểm thử

Cả Python 3.14.6 của .venv chung và PythonSlicer 3.9.10 (NumPy 1.26.4, VTK 9.2.20230607) nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V249/ivn/__init__.py`. Đặt `PYTHONPATH="$PWD"`, cả bảy biến giới hạn luồng bằng 1. Mọi lượt PythonSlicer chạy tuần tự qua `python3 /Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py --kind slicer --wait --`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.

| Phép kiểm | real_lower | real_upper |
|---|---|---|
| IOS trực tiếp, vòng ba ID ở mặt giữa, cutoff 1.5 | 466789 mặt thô bị từ chối `degenerate distance triangle`. Bỏ đúng 4 mặt diện tích 0, còn 466785 | 347801 mặt thô, 0 mặt suy biến |
| Đỉnh hữu hạn, min(w−E), max vi phạm cạnh, thời gian | 596, −2.7755575615628914e-17, 0.0, 2.346 s | 407, 0.0, 0.0, 1.617 s |
| `run_prosthetic_pipeline` K21 đỉnh / K23 mặt, thời gian | 219 / 49536, 40.91 s | 312 / 70748, 69.45 s |
| max_abs_gap_error_mm / estimated_geodesic_error_mm | 0.009911021230062267 / 0.005409224513199584 | 0.010643669671890565 / 0.0189624192377027 |
| Chỉ số pha gốc / quay và t=1000 / khứ hồi | 1 / 1 / 1 | 135 / 135 / 135 |
| `scripts/slicer_prosthetic_print_check.py` | PASS, 125126 mặt, χ=2, hits=0 | PASS, 133640 mặt, χ=2, hits=0 |

IOS dùng `auto_mesh_index`, không gộp đỉnh. Cả hai ca có 0 cạnh dẫn đến đỉnh bị bỏ sót trong cutoff. Đầu vào K21/K23 là ROI kỹ thuật dựng tại chỗ từ mask răng từng hàm theo cách chọn chuỗi lát cắt ổn định của probe V207, 29×96 mẫu xuyên tâm, làm mượt và đóng nắp, 5568 mặt, 12 mốc. Không dùng lưới IOS hở làm cùi kín. Preset gốc, khe 0.2. Hai kết quả đều kín, 1 thành phần, χ=2, `ESTIMATED`, yêu cầu bác sĩ xác nhận. Script in phát thông báo `No module named 'logic'` lúc khởi động, sau đó thực thi đủ hai ca và thoát 0.

- `pytest -q -n 1` với `-rs` trả `217 passed, 3 skipped in 195.53s (0:03:15)`. Trong `tests/` đã chạy `test_v2_49_geodesic_and_se3_invariance.py`, `test_audit_v207.py`, `test_v2_07_margin_crown_bottom.py`, `test_crown_bottom.py`, `test_margin_line.py`, `test_v2_02_crown_post_collision.py`. Tệp thứ bảy là `slicer/ImplantVN/tests/test_prosthetic_step.py`.
- Ba hàm bị bỏ qua do .venv thiếu VTK được gọi riêng, tuần tự trong PythonSlicer với pytest 8.4.2. Cả `test_r17_08_vtk_clean_topology_change_blocked_by_k23`, `test_slicer_select_edges_and_clean_on_close_sheets` và `test_model_node_real_vtk_roundtrip` đều PASS.
- `check_portability.py` trả `OK: 0 portability violations found.` · `check_windows_readiness.py ivn slicer scripts` trả `Windows readiness: 255 files, 0 findings (advisory)` · `check_wp_gate.py --repo "$PWD" --wp V2-49 --base 112f7aa` trả `OK: WP V2-49 passed anti-shortcut & anti-overfit gate.`
- Chỉ kiểm các test đích và backend PythonSlicer trên macOS. Chưa chạy toàn bộ repo, giao diện Qt/MRML liên hoàn, máy trạm Windows hay nghiệm thu lâm sàng. Hai ROI không có đường bờ chuẩn do bác sĩ đánh dấu. Chỉ dùng cho nghiên cứu nội bộ.

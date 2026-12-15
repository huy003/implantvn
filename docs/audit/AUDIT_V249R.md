# AUDIT-V249R — Tái kiểm chéo độc lập V2-49

VERDICT: FAIL

**P0 = 0 · P1 = 0 · P2 = 2.** Bản vá đã chặn tăng cửa sổ theo cấp số nhân trên mặt trùng và khôi phục hội tụ trên trụ. Còn hai phản ví dụ. Khứ hồi SE(3) làm đổi ID khi hòa ngay trong miền đã công bố. Bộ kiểm ngân sách cho phép cấp phát quá 250.000 cửa sổ của lượt kế trước khi báo lỗi. Đề nghị sửa và kiểm lại hai điểm này trước khi đóng V2-49.

Ngày 16/12/2026, Codex kiểm chéo bản Gemini 4 Carbon High tại `23cccf2285a8bd0b9e68dd32733e956498979880` trên `team/AUDIT-V249R`. Đối chứng trước vá `b95580d`, nền `112f7aa`, báo cáo gốc [AUDIT_V249.md](AUDIT_V249.md). Các phép đo dưới đây chạy lại tại chỗ, đơn vị mm, tọa độ CBCT_LPS. Mã thử và log nằm ngoài repo.

## P2-A — Mất hòa sau khứ hồi trên vòng lệch gốc

`ivn/margin_line.py:1460–1467,1486–1497` quy tâm rồi so **tổng** hai độ cao với `tol = 4096 × 2⁻⁵³ × max‖p−centroid‖`. Dữ liệu đã chịu sai số làm tròn khi quay, cộng tịnh tiến và đổi ngược trước khi được quy tâm. Vòng 32 đỉnh bán kính 1.01, tâm (0,0,250), chu vi 6.335827950902797, trục +Z có mọi cặp hòa chính xác. Chọn tịnh tiến 999 dọc trục đã quay. ID kỳ vọng là 0 ở cả ba bước.

| Môi trường | Lượt đầu sai, đếm từ 0 | Gốc / quay / khứ hồi | H[0] − min(H) | tol |
|---|---:|---|---:|---:|
| Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1 | 54 | 0 / 0 / 1 | 5.684341886080801e-13 | 4.592948243953638e-13 |
| PythonSlicer 3.9.10, NumPy 1.26.4, SciPy 1.13.1 | 55 | 0 / 0 / 1 | 6.821210263296962e-13 | 4.592948243953334e-13 |

Đoạn sau tái hiện lỗi qua API công khai. Để kiểm từng hàng trong bảng, thay bán kính và tọa độ z của tâm rồi khởi tạo lại bộ sinh số ngẫu nhiên.

```python
import numpy as np
from scipy.spatial.transform import Rotation
from ivn.frames import apply, assert_rigid, inverse_rigid
from ivn.margin_line import waxup_opposites

rng = np.random.default_rng(249)
a = np.arange(32) * 2 * np.pi / 32
p = np.c_[1.01*np.cos(a), 1.01*np.sin(a), np.full(32, 250.)]
axis = np.array([0., 0., 1.])
for j in range(3000):
    T = np.eye(4)
    Q = Rotation.random(random_state=rng).as_matrix()
    T[:3, :3] = Q
    T[:3, 3] = 999. * Q[:, 2]
    assert_rigid(T)
    q = apply(T, p)
    back = apply(inverse_rigid(T), q)
    low = waxup_opposites(back, axis=axis)[1]
    if low:
        print(j, waxup_opposites(q, axis=Q[:, 2])[1], low)
```

| R, z tâm | Mất hòa sau 3.000 khứ hồi ở `b95580d`, mỗi môi trường | `23cccf2` .venv | `23cccf2` PythonSlicer |
|---|---:|---:|---:|
| 1.01, 0 | 0 | 0 | 0 |
| 1.01, 100 | 0 | 34 | 29 |
| 1.01, 250 | 0 | 72 | 80 |
| 3, 250 | 0 | 0 | 0 |

Đếm bằng `_opposite_pairs`, xác nhận từng lỗi bằng `waxup_opposites`. Ở lượt đi, cả bốn hàng đều giữ hòa. Với R=3, z tâm 250 và hạ đỉnh 1 đi 1e-11, cả hai môi trường chọn 1 sau đủ 3.000 khứ hồi. Tại `margin_line.py:1762–1763`, K21 chỉ ghi ID vào `quality["lowest_phase_pair_vertex_id"]`. Phép chọn không dời đường bờ.

**Đối chứng ở gốc.** Trong .venv dùng `default_rng(249)`, lần lượt ‖t‖ = 0, 60, 150, 500, 1000, mỗi n từ 3 đến 32 lấy 60 quay ngẫu nhiên và hướng t từ ba mẫu chuẩn rồi chuẩn hóa. Mỗi cấu hình bán kính/nhiễu có 9.000 lượt đi và 9.000 khứ hồi. Hòa ở R=1, 1.5, 3, 7 đều có 0 lỗi. Hạ z[1] đi 1e-11 ở R=3 hoặc 1e-10 ở R=1 cũng có 0 lỗi cả hai chiều. `b95580d` sai 60/1.800 khứ hồi mỗi mức t ở R=3, lệch 1e-11. Bản vá đúng cả 1.050 lượt dịch vòng và đảo thứ tự ở mức lệch này. Với n=8, R=3, lệch 1e-12 vẫn cho 0 vì nằm trong dải 1.3642420526593924e-12.

**Giới hạn docstring.** `config/presets/prosthetic_bsr_observed.json:36` ghi `min_perimeter_mm = 1.0`, trong khi docstring nêu ≥6.0. Với R=0.25, tại ‖t‖=1000 có 102/1.800 lỗi lượt đi và 255/1.800 lỗi khứ hồi. Đây là miền dưới R=1. Trên một vòng phẳng 32 đỉnh do `trace_margin_line` tạo với preset gốc, chu vi 2.1430272212445027, khứ hồi ‖t‖=999 đổi chỉ số 0 → 1, tương ứng ID 16 → 252. Mẫu này dùng năm vòng bát giác tại z=−0.6, −0.3, 0, 0.3, 0.6, R=0.35 ở giữa và 0.27 ở bốn vòng còn lại, hai nắp quạt và mốc 16/18/20/22. Lỗi ở lượt 34 từ 0 với seed 249 và hướng t ngẫu nhiên như đối chứng ở gốc.

Dải hòa tăng theo R nên phát biểu tách 1e-11 ở mọi R≥3 cần điều kiện về chênh lệch tổng độ cao. Ví dụ API với n=8, R=22, t=0, z[1]=−1e-11 trả 0 vì tol=1.000444171950221e-11. Vòng này vượt chu vi tối đa preset.

**Đề nghị** kiểm thêm tâm lệch gốc và t song song trục trong cả hai runtime. Xác định cận sai số theo miền tọa độ thực sự hỗ trợ, giữ đối chứng lệch thật 1e-11 ở R=3 và ghi rõ cách xử lý chênh lệch nằm trong dải hòa.

## P2-B — Kiểm tổng cửa sổ sau khi đã cấp phát cả hai nhánh

`ivn/crown_bottom.py:459,463` kiểm theo từng lần mở rộng. Tại `889–901`, từng nhánh đã dựng tọa độ nguồn, khoảng, độ dài tích lũy và thêm vào các danh sách. Dòng 905 mới kiểm tổng trước `concatenate`. Dải pháp tuyến có thứ tự tương tự tại `653–662`. Có kiểm trước `repeat` và `concatenate`, nhưng số cửa sổ đã tồn tại trong các danh sách vẫn vượt trần.

**Tái hiện với trần thật, không đổi hằng.** Lưới phẳng n=301, h=0.03125, `V[j*n+i]=(i*h,j*h,0)`. Với mỗi ô có góc trái dưới a, xếp toàn bộ `(a,a+1,a+n+1)` rồi toàn bộ `(a,a+n+1,a+n)`. Gọi `geodesic_from_margin` với `method="dijkstra_ks"`, cutoff 1.5. Ghi số hàng tại mỗi lần gọi `_check_window_budget`, đọc biến cục bộ của bên gọi trước khi chuyển tiếp đến hàm gốc.

| Nguồn trên 180.000 mặt | Số đo |
|---|---|
| Đỉnh giữa | 7.213 đỉnh hữu hạn, tối đa 2.472 cửa sổ, 0.69073 s |
| Vòng vuông đi từng cạnh qua (110,110), (190,110), (190,190), (110,190) theo chỉ số lưới | 29.133 đỉnh hữu hạn, tối đa 3.120, 0.75449 s |
| `selection_scalars = i−150` cho từng đỉnh | Dòng 477 đếm 270.300 nửa cạnh nguồn, kể cả cạnh trong miền đã bằng 0. Từ chối ngay khi khởi tạo, 0.42716 s |
| `np.arange(n*n).reshape(n,n)[1::2,1::2].ravel()` | 22.500 nguồn điểm. 135.000 nón ban đầu, 134.400 hàng hiện tại, **267.604 hàng kế đã cấp phát**, từ chối ở dòng 905, 0.65162 s |

Hai hàng đầu khớp khoảng cách phẳng trên toàn lưới, sai số tối đa 4.440892098500626e-15, 0 sai phân loại hữu hạn. Hai hàng cuối là phép thử API với nhiều nguồn. K23 dùng vòng ID. Trích số đo ở hàng cuối và lỗi trả ra.

```text
over 905 267604 [('next_hes', [133802, 133802]), ('next_S', [133802, 133802]), ('next_w0', [133802, 133802]), ('next_d', [133802, 133802])] [('cur_he', 134400), ('ex_he0', 135000), ('S0', 135000)]
CrownBottomError số cửa sổ trắc địa (267604) vượt ngân sách an toàn (250000)
```

RSS đỉnh tích lũy của tiến trình chạy bốn hàng là 502808576 byte. Trần 250000 được chấp nhận và 250001 bị từ chối khi gọi trực tiếp hàm kiểm. Lỗi được chặn trước khi ghép và không có lượt lan tiếp theo. Không tái hiện OOM hay nhân theo cấp số nhân. Đề nghị tính số hàng đã giữ khi cấp ngân sách cho nhánh tiếp theo, kiểm trước khi dựng mảng cửa sổ hoặc xử lý theo lô. Với nguồn scalar đặc, cần phân biệt biên cần lan với phần trong đã có khoảng cách 0.

## Đối chứng P1 vòng trước — mặt trùng và lưới lỗi

Dùng hai hàng đỉnh và cách xếp mặt như trên, nhân đôi bằng `np.repeat(F,2,axis=0)`. Mỗi thời gian là trung vị 7 lần chạy có ghi số cửa sổ. Cột dải ghi số nửa cạnh khi khởi tạo và sau mỗi lần ghép dải, tách khỏi nón điểm.

| n, h, nguồn | Mặt | Dải theo lượt | max(w) | max sai khác toàn mảng so với `112f7aa` | ms |
|---|---|---|---:|---:|---:|
| 3, 0.1, [0,1,4] | 4 / 8 | 5, 4, 1 | 0.1 | 0.0 | 1.262959 / 1.244917 |
| Như trên, bản `(a,c,b)` đứng trước `(a,b,c)` | 8 | 5, 4, 1 | 0.1 | 0.0 | 1.239916 |
| 16, 0.0625, [0,16] | 30 / 60 | 1 × 30 | 0.9375 | 1.1102230246251565e-16 | 11.62925 / 12.122042 |
| Như trên, bản đảo đứng trước | 60 | 1 × 30 | 0.9374999999999999 | 4.440892098500626e-16 | 11.426833 |

- Cả hai bản nhân đôi cùng chiều giống hệt mảng của lưới đơn ở `23cccf2`. RSS đỉnh tiến trình đến hết loạt dải là 69500928 byte. Nguồn đơn [0] trên 8 mặt cho w[5]=0.223606797749979, đúng √0.05. Hai mẫu chính khởi tạo 8 và 3 nón trước lọc. Số cửa sổ dải lớn nhất lần lượt là 5 và 1.
- `_build_intrinsic_mesh` sắp ID từng mặt, giữ bản đầu theo thứ tự đầu vào. Ba hoặc bốn tam giác phân biệt cùng cạnh (kể cả thêm bản đảo) đều ném `CrownBottomError` với `lưới trắc địa không đa tạp: cạnh có > 2 mặt phân biệt cùng kề` trước cửa sổ đầu tiên. Phép kiểm này ở dòng 383–384, sau Dijkstra khởi tạo tại dòng 1044. Nhánh thuần `method="dijkstra"` vẫn trả khoảng cách đồ thị trên các lưới này. Nhánh dùng trong preset là `dijkstra_ks`.
- Mặt thẳng hàng và `(0,0,1)` đều trả `CrownBottomError: degenerate distance triangle`. NaN trả `CrownBottomError: invalid distance mesh: V chứa NaN hoặc vô cực` ở cả hai phương thức. Không gộp đỉnh gần nhau.

## Đối chứng P2-1 vòng trước — trụ hở và kín

Hai vòng 256 đỉnh đều, R=0.05, h=0.499. Mặt bên `(i,j,j+256)`, `(i,j+256,i+256)`, j=(i+1) mod 256. Bản kín thêm hai quạt tâm nắp hướng ra ngoài, qua `validate_closed_mesh`, χ=2, một thành phần. Đặt ℓ=2R sin(π/256), b=R cos(π/256). Với k bước ngắn nhất đến phần nguồn trên cùng vành, bản hở dùng kℓ và bản kín dùng dây 2R sin(kπ/256). Từ tâm nắp đến cạnh vành là b, đến đỉnh vành là R. Từ [0] tới đỉnh vành trên dùng hypot(h,kℓ), tới tâm nắp trên dùng hypot(h+b,ℓ/2) khi trải qua cạnh nắp.

Mỗi hàng dưới chạy cả `0.25, 0.8, 1.4, 1.5, 5.0, 20.0`. Tất cả 60 lần hội tụ, so từng đỉnh với đáp án đã cắt, 0 sai phân loại hữu hạn. Các giá trị cực đại trong bảng lấy tại cutoff 1.5. Sai số là max tuyệt đối trên mọi đỉnh hữu hạn và cả sáu cutoff.

| Nguồn | Hở 512 mặt, giải tích / đo | Kín 1024 mặt, giải tích / đo | Sai số hở / kín |
|---|---|---|---|
| [0,1,2,3,259,258,257,256] | 0.15462138240007106 / 0.1546213824000674 | 0.09996988186962043 / 0.09996988186962068 | 3.747002708109903e-15 / 2.636779683484747e-16 |
| Đảo vòng qua đường nối 254,255,0,1,2 và hàng trên | 0.15462138240007106 / 0.15462138240006734 | 0.09996988186962043 / 0.09996988186962062 | 3.747002708109903e-15 / 2.220446049250313e-16 |
| [57,313] | 0.15707569005721506 / 0.15707569005721117 | 0.1 / 0.1 | 3.885780586188048e-15 / 2.220446049250313e-16 |
| [0] | 0.5231383874339086 / 0.5231383874338906 | 0.5489965779690921 / 0.5489965779690921 | 1.7985612998927536e-14 / 2.3592239273284576e-16 |
| Cả vành dưới | 0.499 / 0.499 | 0.5489962350919573 / 0.548996235091957 | 1.6653345369377348e-16 / 2.220446049250313e-16 |

Theo đúng thứ tự cutoff trên, vòng gốc cho cùng max(w) tại cả sáu mức. Thời gian hở là `[0.13556, 0.14364, 0.14532, 0.14589, 0.14693, 0.14364]` s và kín là `[0.17998, 0.18803, 0.18892, 0.18854, 0.18829, 0.18748]` s. Thêm 30 lượt xáo trộn thứ tự và đảo ngẫu nhiên mặt, quay rồi tịnh tiến 0/100/999, cutoff 20, sai số tuyệt đối lớn nhất 1.137562266606551e-13.

`build_crown_bottom` với vòng gốc, preset gốc và khe 0.2 qua bước trắc địa trên trụ kín. Cổng thể tích phía sau vẫn từ chối như vòng 1 đã ghi cho nền. Với backend NumPy, lỗi là `intaglio: thể tích có dấu 3.658243302765108e-06 không lớn hơn mesh gốc (0.003918743370538617): offset sai chiều`.

## Hồi quy hình học giải tích

Chạy lại họ phép thử vòng 1 với `default_rng(20261216)`, ‖t‖=0/60/150/500/1000, đổi chiều vòng, lật toàn bộ hoặc một phần mặt. D là khoảng cách nội tại giải tích, E là khoảng cách 3D tới nguồn, vi phạm cạnh đo `|wᵢ−wⱼ|−ℓᵢⱼ` với hai đầu hữu hạn.

| Hình học và đối chứng | max(D−w) | max(w−D) | min(w−E) | max vi phạm cạnh |
|---|---:|---:|---:|---:|
| 360 mặt gấp 13×11, bản lề y=4, khoảng cách tới vòng trước gấp | 1.7785772854495008e-13 | 1.5765166949677223e-13 | −3.552713678800501e-15 | 1.3322676295501878e-15 |
| 60 quạt yên ngựa 6/8/12/24 tia, bốn vòng, định lý cos với góc chặn ở π, 2.080 đường qua đỉnh | 1.354472090042691e-13 | 1.509903313490213e-13 | −3.552713678800501e-15 | 2.4424906541753444e-15 |
| 75 lượt lưới phẳng, diện tích nhỏ nhất 1.0000000000287557e-06 mm², nguồn điểm/cạnh/vòng | 1.0258460747536446e-13 | 1.0702549957386509e-13 | −1.7763568394002505e-15 | 9.992007221626409e-16 |
| 25 tư thế hai lá cách 1e-7, nối ở x=9, trải qua mép | 2.717825964282383e-13 | 2.007283228522283e-13 | −5.329070518200751e-15 | 5.329070518200751e-15 |

- Với 30°, 60°, 90°, 120°, 150°, 178°, từng góc 60 lượt, max(w−D) lần lượt là `1.305622276959184e-13`, `1.3444800828210646e-13`, `9.325873406851315e-14`, `1.1035616864774056e-13`, `1.5765166949677223e-13`, `1.538769112130467e-13`.
- Thêm 240 lượt đổi ngẫu nhiên đường chéo và hướng mặt trên lưới 8×7 gấp tại y=2 sát hàng y=2.000002, hạt RNG 24916, bốn nguồn. Đo min/max(w−D) là `−2.62900812e-13 / 2.05169215e-13`. Có sai số dương ở mức làm tròn. Các mẫu đã thử không chứng minh bất đẳng thức tuyệt đối trên mọi lưới.
- Hai lá có w đối diện kỳ vọng 13.0000001, đo 13.000000099999852…13.00000010000011. Tháo mép, toàn bộ 25 lượt có 0 đỉnh hữu hạn bên lá rời.

## Phạm vi, tài liệu và nguồn đối chiếu

- `git diff b95580d..23cccf2` chỉ có `ivn/crown_bottom.py`, `ivn/margin_line.py`, `tests/test_v2_49_geodesic_and_se3_invariance.py`, `outputs/agent_mailbox/to_claude/V2-49_DONE.md` (+343/−61). `git diff 112f7aa..HEAD` trước báo cáo này có **5 tệp** (+1317/−33) vì `b95580d` thêm 108 dòng `docs/audit/AUDIT_V249.md`. Cả hai `git diff --check` sạch.
- So AST với `112f7aa` thấy bảy hàm mới ở `crown_bottom.py`, hàm cũ thay đổi là `geodesic_from_margin`, `_opposite_pairs` và docstring `waxup_opposites`. G1–G3, hash K23, `ivn/crown.py`, `ivn/crown_eval.py`, `config/` và `tests/contracts/` giữ nguyên. Docstring `crown_bottom.py:21–26,993–1003` đã mô tả trải phẳng và giãn cạnh đúng với `dijkstra_ks`. Khử lặp theo nửa cạnh có hướng nằm trong luồng dải. Cần làm rõ phạm vi trần theo P2-B.
- `git merge-tree --write-tree main HEAD` trả 0 với `main=3e55b01`, cây `e620b7b7b42ba0987677d1e6934385346c410c8f`. Kiểm thêm sau khi main tiến tới `1b2c33a`, mã 0, cây `a0084b738f9c52e90679903b22936aa38c0ed9e8`. Chỉ kiểm khả năng ghép cây, các phép thử chạy trên `23cccf2`.
- Đối chiếu R-12-02, R-17-07, F08–F10. Trong `/Users/dinhphuhuy/Desktop/blue`, đọc `x/kb/findings/R_G2_crown_bottom_L3.md` §2, `R_G2_verification.md`, shard R-12/R-17 và `x/tech/functions.sqlite` module `BSP_CAD.dll_0A36E0CD3BAC`. Nhóm `1800fc800, 1800b24f0, 1800b3000, 18009ff70, 1800a0d30, 1800fcd60` dùng FMM/GW, scalar ≤0 và cutoff g+L. Nhóm `1800e1550, 1800e2730, 1800caf10, 1800ca6a0, 1800cab60` dùng pha đối diện và giữ cực tiểu đầu. Hệ số 4096 và ngân sách cửa sổ là lựa chọn của V2-49.
- Đọc `x/tools/output/inventory/unique_binaries.csv` và tính SHA-256 trực tiếp từ `01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/BSP_CAD.dll`, khớp `0a36e0cd3bac0cbf591facec64462aa901a8254a66710ab2977c2e8813149412`. Tìm trong `wizard.xml` và `CNNRuntime/models/models.xml` cùng archive không thấy khóa geodesic/waxup. Chưa đo trực tiếp trên binary.
- Quét mã .rs/.py/.ts trong kho 13 repo `/Users/dinhphuhuy/Desktop/implant/opensource/`. Đọc DentCraft `70882f9`, `crates/dentcraft-design/src/inner.rs:731–774` khởi tạo Euclid cục bộ rồi lan theo cạnh, `margin.rs:275–306` quy tâm và dựng trục, `crates/dentcraft-mesh/src/path.rs:69–156` dùng A* theo cạnh. CrownBench `442dfb2`, `evaluators.py:75–103` đo khoảng cách điểm tới mặt. Đối chứng trên nếp gấp cần dùng khoảng cách nội tại sau trải phẳng.

## Hai ca mẫu BlueSky tại chỗ và cổng kiểm

Python .venv chung và PythonSlicer đều in `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V249R/ivn/__init__.py`. Mọi lượt pytest và PythonSlicer qua `python3 /Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py --kind python --wait -- env`, `PYTHONPATH="$PWD" LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, cả bảy biến giới hạn luồng bằng 1, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.

| PythonSlicer 3.9.10, VTK 9.2.20230607 | real_lower | real_upper |
|---|---|---|
| IOS, `auto_mesh_index`, vòng ba ID tại mặt giữa, cutoff 1.5 | 466789 mặt, từ chối `degenerate distance triangle`, bỏ đúng 4 mặt diện tích 0 còn 466785 | 347801 mặt, 0 suy biến |
| Đỉnh hữu hạn / min(w−E) / max vi phạm cạnh / đỉnh bỏ sót theo cạnh / giây | 596 / −2.7755575615628914e-17 / 0.0 / 0 / 3.007 | 407 / 0.0 / 0.0 / 0 / 2.052 |
| `run_prosthetic_pipeline` K21 đỉnh / K23 mặt / giây | 219 / 49536 / 51.92 | 312 / 70748 / 82.88 |
| `max_abs_gap_error_mm` / `estimated_geodesic_error_mm` | 0.009911021230062267 / 0.005409224513199584 | 0.010643669671890565 / 0.0189624192377027 |
| Chỉ số pha gốc / quay với t=(600,800,0) / khứ hồi | 1 / 1 / 1 | 135 / 135 / 135 |
| `scripts/slicer_prosthetic_print_check.py` | PASS, F=125126 Euler=2 components=1 hits=0 | PASS, F=133640 Euler=2 components=1 hits=0 |

Dùng lại cách chọn ROI kỹ thuật vòng 1 từ mask răng từng hàm, chuỗi lát có trọng tâm và diện tích ổn định, 29×96 mẫu xuyên tâm làm mượt, đóng nắp, 5.568 mặt, 12 mốc, preset gốc và khe 0.2. K21 và K23 chạy liên tiếp. Kiểm SE(3) trên điểm bờ đầu ra K21, không chạy lại toàn pipeline sau mỗi biến đổi. K23 cả hai ca kín, một thành phần, χ=2, `ESTIMATED`, yêu cầu bác sĩ xác nhận. Script in có dòng khởi động `No module named 'logic'`, sau đó qua cả hai ca và thoát 0.

- `pytest -q -n 1 -rs` trả `222 passed, 3 skipped in 229.81s (0:03:49)`. Sáu tệp trong `tests/` là `test_v2_49_geodesic_and_se3_invariance.py`, `test_audit_v207.py`, `test_v2_07_margin_crown_bottom.py`, `test_crown_bottom.py`, `test_margin_line.py`, `test_v2_02_crown_post_collision.py`. Tệp thứ bảy là `slicer/ImplantVN/tests/test_prosthetic_step.py`.
- Ba test bỏ qua vì .venv thiếu VTK đã gọi riêng trong PythonSlicer với pytest 8.4.2. `test_r17_08_vtk_clean_topology_change_blocked_by_k23`, `test_slicer_select_edges_and_clean_on_close_sheets` và `test_model_node_real_vtk_roundtrip` đều PASS.
- `check_portability.py` trả `OK: 0 portability violations found.` · `check_windows_readiness.py ivn slicer scripts` trả `Windows readiness: 255 files, 0 findings (advisory)` · `check_wp_gate.py --repo "$PWD" --wp V2-49 --base 112f7aa` trả `OK: WP V2-49 passed anti-shortcut & anti-overfit gate.`
- Phạm vi gồm phép thử giải tích, bảy tệp đích và backend PythonSlicer trên macOS. Chưa chạy toàn bộ repo, giao diện Qt/MRML liên hoàn hay máy trạm Windows. Hai ROI không có bờ chuẩn bác sĩ. Chưa nghiệm thu lâm sàng, chỉ dùng nghiên cứu nội bộ.

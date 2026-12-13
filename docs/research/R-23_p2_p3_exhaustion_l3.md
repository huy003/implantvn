# R-23 — Đường hoàn tất, lưới, DICOM và các lớp ứng dụng còn lại

Nghiên cứu tĩnh trên nhánh `team/R-23`, mốc đối chiếu ImplantVN `31c8ae5`. Chỉ dùng cho prototype nội bộ. [Danh sách chênh lệch](R-23_new_gaps.json) ghi riêng việc cần kiểm chéo và quyết định đề xuất. Chưa chạy executable BlueSky, chưa nghiệm thu lâm sàng.

**Phát hiện chính.** Hai nhánh tìm đường hoàn tất có bộ lọc phụ thuộc thứ tự và mật độ đỉnh. Chỉ cần chia nhỏ một cạnh thẳng của bát giác là kết quả bộ lọc có thể đảo. Nên giữ kiểm tra hình học của ImplantVN và dùng bộ lọc vừa giải mã để đối chiếu khi tái hiện BSR.

## 1. Phạm vi và cách đếm

Đã đọc lại `x/kb/coverage_manifest.json` sau 59 lô `coverage.py mark-batch` (30–50 khóa/lô). So sánh chính xác tập khóa hai shard với các lô, rồi đối chiếu từng `wp`, `status`, `note` trong manifest. Cả 2.727 khóa đều duy nhất và thuộc R-23. Không ghi các khóa R-19 đến R-22. Không thay tracker.

| Phần của shard theo thứ tự giao | L2 | L3 | Đã ghi / giao |
|---|---:|---:|---:|
| P2_CONNECTED, lớp BlueSkyPlan | 28 | 11 | 39 / 39 |
| P3_3HOP_OR_BIG, lớp | 230 | 19 | 249 / 249 |
| P3_3HOP_OR_BIG, hàm có tên | 1.229 | 4 | 1.233 / 1.233 |
| FUN 1-hop, 2.490 xuống 400 byte | 1.170 | 36 | 1.206 / 1.206 |
| **Tổng** | **2.657** | **70** | **2.727 / 2.727** |

- L2 ghi nhận thân hoặc nhánh đã đọc. L3 ghi phân tích cụ thể, gồm công thức, hằng hoặc luồng quyết định. Mức của lớp áp dụng cho slot được dẫn trong note. 39 lớp P2 trỏ tới 28 cặp module/địa chỉ đại diện, 249 lớp P3 tới 187 cặp, trong đó có 32 lớp gdcm. Nhiều lớp dùng chung một slot. Phạm vi này không bao hàm mọi phương thức và mọi hàm con của lớp.
- Đã đọc pseudocode theo địa chỉ qua `x/kb/exhaust/inspect_db.py` (class-dump, fn-dump và truy vấn theo module/address qua DB_URI immutable) trên `x/tech/functions.sqlite`. Dùng đối chiếu thân trùng và đọc nhánh riêng. Không gán mức theo tên hoặc kích thước. Ví dụ 1.185 hàm có tên có max_size 6. CAD `180239990` chỉ ghi 5 byte trong shard nhưng thân SetMethodName kiểm tra tự gán, chọn buffer ngoài khi capacity > 15 rồi chuyển độ dài cho `1800380b0`.
- 440 FUN của CAD và 766 của SP. Trong SP, 339 bản 1.047 byte có pseudocode chỉ khác định danh/địa chỉ và lời gọi worker. Đã so toàn thân nhóm này. Chúng kiểm tra context, chia theo `min((end−begin)/p6,4·p4)`, tạo ParallelInvokeState và đồng bộ qua `140de2730`. L2 chỉ mô tả điều phối, không suy chức năng của từng worker.
- Có thể tái tra bằng khóa gốc trong `x/kb/exhaust/shards/R-23_P2_P3_cls_fn.jsonl` và `R-23_1hop_FUN_ge400.jsonl`, so với hai bảng classes/functions. SHA-256 trong JSON đi kèm. Phép đếm chỉ áp dụng hai shard.

Gốc BSR là `/Users/dinhphuhuy/Desktop/blue`. Địa chỉ dưới đây là VA hex. Trong `01_Original_Archive-004.7z`, BP là `BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe` (7427C8405226), CAD là `BlueSkyPlan/BlueSkyPlan4/BSP_CAD.dll` (0A36E0CD3BAC), SP là `BlueSkyPlan/Launcher/Splint.exe` (8B5BB9FCAD06). Hằng đọc little-endian từ .rdata của đúng PE. Mã OSS tính từ `/Users/dinhphuhuy/Desktop/implant/opensource/`. Những helper ngoài shard được lần theo để giải thích nhánh, không ghi đè quyền sở hữu trong manifest.

## 2. K21 — Điều kiện nhận đường một và hai điểm [L3]

Đối chiếu [K21](../knowledge/K21.md), `x/kb/findings/R_G_verification.md` mục 5–7 với CAD `180ca7df0`. Với cạnh ab, trọng số nền từ `180cac380` là trung bình của hai giá trị `1/(1+|H|)`. Cộng `c·||a−b||` với chiều dài từ `180ca65f0`. Hệ số c là 0,001 cho một điểm và 1/128 cho cả hai nhánh hai điểm.

| Đầu vào | Đường gọi CAD | Hành vi quan sát |
|---|---|---|
| Một điểm | `180ca820d → 180caef40` | Đặt khoảng cách gốc 0, lưu tiền nhiệm và first_halfedge. Từ gốc ghi cạnh đầu, xuống tiếp kế thừa cạnh đầu. Nới lỏng khi chi phí nhỏ hơn, quét tìm phần tử nhỏ nhất. `180cad340` kiểm ứng viên, `180cada40` dựng đường. Cộng chiều dài rồi xét `180cabbe0`. |
| Hai điểm, cờ +10h bằng 0 | `180ca841b → 180ca9b00 → 180cae040` | Hai chỉ số bằng nhau chuyển về `180caef40`. Khác nhau khởi hai gốc bằng 0, tích lũy hai nửa. Khi còn thiếu nửa, lưu cạnh đầu và cạnh ngược `h xor 1` vào tập loại trừ. Khi đủ thì cộng chiều dài cả hai, kiểm `180cab980` trước khi nối. |
| Hai điểm, cờ +10h khác 0 | `180ca8411 → 180ca9f90` | Gọi `180cafcf0`, phạt cạnh đã dùng ×100 (f64 `180e231b8`), đảo cặp và tìm lượt về. Lỗi xóa đường. Không thấy lời gọi trực tiếp bộ lọc tám mẫu ở wrapper này. |

Cờ hai điểm có thể bị ghi đè bằng `atoi` của `BSP_AIF_UseHalfPathsApproach`. Cần ghi giá trị thực khi so kết quả. Tên biến dễ gây nhầm khi gán đường chạy. Hai lệnh gọi ở `180ca8411/41b` loại trừ nhau.

### Điều kiện hình học của hai đường gọi đầu

1. Gọi L là tổng chiều dài cạnh ứng viên theo đơn vị mesh. Tại `180ca81ed` và `180ca9d66`, đối số thứ năm lấy f64 **20,0** từ `180e38f98`. Nhánh `jbe` tại `180cafadc` và `180caebb3` quay lại nếu **L ≤ 20**. Khi L lớn hơn mới xét hình dạng. Đây là điều kiện chọn ứng viên bên trong vòng tìm kiếm.
2. `180cabbe0` lấy một dãy tọa độ, `180cab980` ghép hai dãy. Mỗi tọa độ có 3 double lấy theo nửa cạnh đối. Cả hai gọi `180cac180` tại `180cabd29` và `180cabb2d` với 8 và **T² = L²/(8π²)**. Hằng 2, π, 0,5 ở `180e23190/180e23060/180e23048`.
3. Với N tọa độ, cần N ≥ 8. `divq` tại `180cac1f6` lấy bước **s = floor(N/8)**. Mẫu j là tọa độ ở chỉ số **j·s**, j từ 0 đến 7. Bỏ cặp trùng, cặp kế tiếp và cặp 0–7. Trong 20 cặp vô hướng còn lại, chỉ cần một khoảng cách 3D bình phương **< T²** là trượt (`vcomisd`, `ja` tại `180cac31a/31e`). Bằng T² qua phép so này. Kết quả trượt khiến thuật toán tiếp tục tìm ứng viên.
4. Mốc 20 và T chỉ mô tả các lệnh gọi đã dẫn. Chưa có căn cứ dùng làm ngưỡng lâm sàng hoặc áp cho chế độ ≥3 điểm. Kiểm tra thưa theo chỉ số không chứng minh vòng đơn.

### Phản ví dụ và kết quả đo synthetic

Tính lại bộ lọc bằng NumPy với float64, đo song song `ivn.margin_line._route_single_point` trên đồ thị vòng cạnh đơn vị chi phí, tất cả cạnh được phép, tâm O và trục +Z. Gọi riêng `_polygon_self_intersects` trên tọa độ. Không chạy solver gốc BSR. Với đa giác đều bán kính R, L = 2NR sin(π/N). Bát giác R=4 có T ≈ 2,756289 và dây cung cách hai đỉnh 4√2.

| Dữ liệu | L đo | d nhỏ nhất của mẫu không kề | T | Bộ lọc mô phỏng | Số đỉnh đường IVN |
|---|---:|---:|---:|---|---:|
| 7 đều R=5 | 30,371862 | — | 3,418035 | thiếu mẫu | 7 |
| 8 đều R=3 | 18,368805 | 4,242641 | 2,067217 | thiếu chiều dài | 8 |
| 8 đều R=4 | 24,491740 | 5,656854 | 2,756289 | qua | 8 |
| Cùng bát giác, chèn hai đỉnh tại 5% và 10% cạnh đầu | 24,491740 | 0,306147 | 2,756289 | trượt | 10 |
| Cùng 10 đỉnh, dời đầu dãy đi 3 vị trí | 24,491740 | 5,656854 | 2,756289 | qua | 10 |
| 15 đều R=4 | 24,949403 | 3,253893 | 2,807794 | qua, s=1 | 15 |
| 16 đều R=4 | 24,971561 | 5,656854 | 2,810288 | qua, s=2 | 16 |

Hai điểm chèn thẳng hàng không đổi hình hay chu vi. Khoảng cách 0,306147 đúng bằng 10% chiều dài cạnh. Cả ba biểu diễn bát giác cho kết quả tự cắt bằng false. Đây là phép thử riêng bước dựng đường và bộ lọc, không phải kết quả của toàn bộ trace_margin_line hay khẳng định BSR sẽ hết ứng viên.

**Quyết định đề xuất.** Giữ `ivn/margin_line.py:744–875,982–1018,1189–1199`. Một điểm dùng đồ thị phủ hai lớp, hai điểm chặn đỉnh trong của lượt đi ngoài phạt cạnh, hai điểm snap trùng bị từ chối. Kiểm chu vi cấu hình, đỉnh lặp, biên mở, tự cắt chiếu, độ dao động trục và tổng góc. DentCraft `crates/dentcraft-design/src/margin.rs:246–268,275–357,498,1503` cần ≥3 mốc, chi phí dùng phân vị 95 và hàm mũ, chặn đỉnh đã đi, thay đường nếu dài hơn 1,4 lần đường ngắn cộng 0,3. Hàm validate_proposal riêng còn kiểm chu vi 8–45 và tâm nằm trong đa giác. Không nhập các số này làm mặc định. Khi tái hiện BSR nên ghi L, N, s, cặp vi phạm và chế độ. Chưa đo tốc độ solver gốc.

## 3. Lưới, trường khoảng cách và undercut

### Nhập dữ liệu và gộp điểm

- CAD `18084ca80` đọc 80 byte đầu và 4 byte đếm, dự trù theo số lớn hơn giữa số khai báo và floor((bytes−84)/50), rồi đọc từng bản ghi đủ 50 byte đến khi fread không trả đủ. Đây là vòng đọc, chưa chứng minh toàn ứng dụng chấp nhận file lỗi.
- `ivn/mesh_io.py:167–182,266–282` và DentCraft `crates/dentcraft-io/src/stl.rs:9–40` nhận dạng binary theo đẳng thức 84+50n. IVN chuẩn hóa ±0, kiểm hữu hạn, gộp tọa độ bằng nhau. Giữ xác thực chặt. Với header toàn 0 trừ số đếm, một tam giác (0,0,0), (1,0,0), (0,1,0), thử trực tiếp _load_stl được một mặt cho (n,bytes)=(1,134). Cả (2,134), (1,184), (1,135), (0,134), (1,133) đều ném MeshIOError đúng dự kiến.
- CAD `1801dbcb0` là lối nhập mảng khác. Sao chép 12 byte mỗi điểm float, ghi bộ (3,i,j,k) mỗi mặt. Assembly `1801dbf1f–4e` so kết quả slot +178h với 3 lần slot +180h, bằng nhau mới gọi MergePoints `1801da6e0`. `180175cb0` dùng lối này trước khi cập nhật xCrownProperties cho nhãn loại 1. Không suy ra dung sai hàn điểm từ điều kiện số đếm.

### Offset và hậu xử lý

- CAD `180760220` yêu cầu ba chiều ≥2. `18075eef0` dùng bounds dataset nếu bounds đầu vào suy biến. Đặt B=max(0,Δx,Δy,Δz), khi bật +11Ch nở aB mỗi phía, bước từng trục bằng kích thước mới chia (nᵢ−1). Đây là helper lưới. `ivn/mesh_offset.py:978–993` chọn bước đẳng hướng s, băng |d|+2s, chừa thêm s, nᵢ=ceil(Δᵢ/s)+1 và giới hạn số voxel. Chưa chứng minh cùng caller và tham số, giữ chính sách IVN.
- Củng cố [K17](../knowledge/K17.md) bằng CAD `18027f6f0`. Đặt contour 0 từ p3, chọn đường xử lý theo p5, Mesh Clean rồi xét p4. Cùng slot +180h cho N₀ và N₁ trước/sau. Khi N₁ dương, **r = min(1−1.1·N₀/N₁, 0.9)**. Chỉ đơn giản hóa khi bật và r>0. Assembly `18027f83e–878` lấy f64 1,1 và 0,9 ở `180e24220/180e23220`, đổi r sang float trước `18027f8d5 → 1801ddb90`. Với N₀=100 và N₁ lần lượt 100, 200, 2.000, công thức cho bỏ qua, 0,45 và 0,9. Chưa xác định ý nghĩa tham số 5f ở `180e23068`. Không dùng tỷ lệ này làm bảo đảm sai số bề mặt.

### Rẽ nhánh undercut [L3]

CAD `180263bb0` kiểm handle và đầu ra +60h. Khi rỗng, so hai float A=+178h, B=+17Ch. `vcmpless` và `vblendvps` tại `180263c5c/69` chọn **−1f nếu B≤A, ngược lại A** cho đối số thứ tư của `18025fee0`. Hằng ở `180e2cb6c`. Chỉ sau thành công mới đẩy undo `180265900`. Giá trị âm chọn nhánh khác trong `18025fca0`, chưa đủ để diễn giải là một lỗi hoặc khoảng cách giải phẫu.

1. `18025fee0` tạo vtkImageData qua `1804850c0`. `18025ff3c/4f` chuyển p4 cho `18025fca0`, nơi nhánh âm gọi `1802809f0`, còn lại dùng `180280660`. Có đối tượng tùy chọn thì xuất hiện thao tác Posterior palatal seal.
2. `18025ff59/6b` chuyển p3 cho `1802600a0`, đặt contour 0 qua `180c9ab30`, xử lý đầu ra và Mesh Clean.
3. Gọi d=p3, h là kết quả `180187c30(p5)`. Khi có p5, `18025ffb0–ffd2` tính **d + max(0.1f, h−d+0.1f)** theo thứ tự float32, không có thì d+0,1f. Hằng `180e2e720`. Kết quả đổi sang double, qua xmm3 tới `1801c8e30`. Có p5 mới gọi `1801cf670` giữa hai lần `1801e11b0` cờ 0 rồi 1. Đây là tham số trung gian, chưa gán đơn vị.
4. SP `1403cdc40` có CModifiedDistanceFilter với FLT_MAX ở `141883ca4`. Sau lọc chỉ chép kết quả tại pixel có mask thứ nhất và ngoài mask thứ hai, dùng stride riêng. Chưa có bằng chứng đây là cùng đường gọi CAD.

IVN `ivn/guide_body.py:1336–1344` dùng min tích lũy trường khoảng cách theo trục 2 khi chọn block. DentCraft `crates/dentcraft-design/src/inner.rs:68–102,325–351` dùng giao đầu tiên và bao cao độ max(hⱼ + √(g²−d²)) trong bán kính g cho mặt trong mão. Các đối tượng và đầu vào khác nhau. Giữ riêng nhánh có seal khi lập phép so, không đưa hằng 0,1 vào preset.

## 4. Pose, xuất hình học và tiếp xúc

| Nguồn | Điều đã kiểm | Hệ quả đối chiếu |
|---|---|---|
| P2 BP `140ded380` | CDraggerOnSurface tách ma trận +420h, dùng liên hợp q chia norm² cho mặt phẳng (0,0,−1,0) tại `1427a1bc0`. Tại `140ded426` chuyển xmm0 sang xmm2 trước call, giải thích mẫu số có vẻ bằng 0 ở pseudocode. | Kiểm thứ tự phần tử quaternion trước khi tái hiện. CAD `1800cb900` nhân q·(0,v)·conj(q) với vô hướng trước, không chia norm² tại đây. |
| CAD `18003ecb0`, `1800e5130` | Góc atan2(norm(a×b),a·b). Bỏ qua ≤10⁻⁵, đổi trục phụ khi >π−10⁻⁵, còn lại chuẩn hóa tích chéo. f64 `180e23028/58`, hệ số đổi độ float `180e2306c` ở bản đầu. | Các bản +Z tới trục đích `180125790/18013d410/18019d0d0` dùng vector phụ (0.5, 0, 1) trước chuẩn hóa ở nhánh gần đối. `ivn/crown_tibase.py:269–274` dựng cơ sở trực chuẩn từ vector phụ X hoặc Y. Cùng trục vẫn có thể lệch góc xoay quanh trục. |
| P3 SP `140587e10`, BP `140ec5450` | Slot chung ba lệnh scale trong SP sao chép, lấy 1/s từ +168h cho ba trục rồi đổi dấu vector +150h..160h. `vdivsd` tại `140587eea`, mask `1418851e0`. BP kiểm s ở +140h khác 0 trước nghịch đảo. | Thuộc lệnh tương tác. Phép có scale không thay thế biến đổi rigid qua `ivn/frames.py:36`. DentCraft `crates/dentcraft/src/design_objects.rs:446–451` dựng camera test bằng hai rotation arc từ +Z và −Z. |
| CAD `180171f80`, `180179a00`, `180178020` | Nhãn 6 và xImplantProperties hợp lệ mới trả con trỏ điểm, cấp bộ ba chỉ số 32 bit/mặt và lấy transform. Ti-base chấp nhận nhãn 3/6, cập nhật bốn trường hoặc tạo xTibaseProperties. SetMeshLabelTransform kiểm chỉ số, detach, cast và đổi float sang double trước undo. | Tách sao chép chỉ số khỏi vòng đời con trỏ điểm. Cần đo pose đủ sáu bậc tự do với mẫu bất đối xứng trước khi đề xuất chuyển dữ liệu. |
| CAD `1804eabd0`, BP `140d918d0`, BSPWorker `140239850` | Bán kính tại lá dùng d²≤ngưỡng, KNN loại d≥worst. Hai phép tìm khác điều kiện bằng. | DentCraft `crates/dentcraft-design/src/contacts.rs:147–176` bỏ nhánh khi cận biên độ ≤ best. `ivn/crown.py:1207–1232` lọc AABB trước đo diện tích theo khoảng cách có dấu. Không chuyển phép cắt nhánh tìm cực đại sang cổng tiếp xúc. |

CAD `18003b510` đăng ký 116 tên API, gồm ComputeContact, MeshLabelProtectionMask, ParentToothIds và SetAntagonistModel. Bảng tên không cho biết công thức ComputeContact. Trong MininavidentExport, NavidentExport, XNavExport, các slot codecvt lần lượt `14012bb60/140117e10/140135060` từ chối byte đầu 80h–BFh. PropertyT `14019f950/14018af90/1401e1b60` tách nhóm 8 bit và đuôi, lấy bit từ word theo i>>5 và i&31. Chưa suy ra định dạng xuất kế hoạch từ các helper này.

## 5. P2/P3 — DICOM, hiển thị và lưu trữ

- **Đọc hình học.** BP `14121dd20` sau khi đọc cơ sở, xử lý PixelSpacing (0028,0030) theo hai double thứ tự 0,1 ở `14121de2d–49`. Khi thấy (0020,0030), khởi vùng tạm vị trí bằng 0. Khi thấy (0020,0035), khởi hướng bằng (1,0,0,0,1,0) từ `1427a02e0`. Hai mã này khác cặp (0020,0032)/(0020,0037) của ImagePositionPatient và ImageOrientationPatient mà IVN yêu cầu. Không suy ra chính sách khi thiếu tag hay hoán trục từ bước khởi tạo. SP `140997ec0` xét cả số chiều <3 khi xử lý position.
- **Khung và cường độ.** SP `14099dbb0` xét (5200,9229) rồi (5200,9230) nếu thất bại. SP `14099eb60` khởi intercept/slope 0 và 1, nhánh 2Bh đọc (3004,000E), giá trị 0 thay bằng 1 ở đường này. Không áp quy tắc đó cho RescaleSlope của CT. IVN `ivn/geom/dicom_io.py:473–535,602–626` ưu tiên per-frame rồi shared trong _fg_value, yêu cầu hình học, xét hướng đơn vị, trực giao và spacing dương với sy=ps[0], sx=ps[1]. Probe _rescale_of cho thiếu cả hai trả (1,0,None,False), slope 0 ném IngestError, chuỗi 2 và −8 trả (2,−8,None,True).
- **So OSS.** `Dental-CBCT-Viewer/src/core/dicomLoader.ts:130–139,200` lấy thành phần spacing đầu cho metadata series. `Slicer-FSP/Modules/OralSurgModuleHome/OralSurgModuleHome.py:95–109` đọc file đầu bằng force và stop_before_pixels. Hai bước này không kiểm chứng được hình học toàn bộ volume. Với ps=(0.4 mm, 0.7 mm), giữ riêng sy=0,4 và sx=0,7.
- **Codec và bộ đệm.** BP `1412dff20`, SP `140a49590` dành n+(n&1) byte cho ByteValue, xử lý riêng VL toàn bit 1. BP `141244390` mã hóa PackBits theo hàng, dài tối đa 128, literal dùng n−1 rồi n byte, run dùng 1−n rồi một byte. Slot BP `1412427d0` swap từng cặp khi cờ +1Eh và width 16. Khác với CRLE16Compressor `1411ea0e0` BP và `140883bf0` SP cần số byte dương chẵn và xử lý phần dư trước. Việc có codec trong binary chưa chứng minh đường ingest thực tế dùng codec đó.
- **Hiển thị.** P2 BP `1404c0a10` lấy min kích thước theo trục, rỗng trả false, hai lượt qua ảnh tạm với `141a1cd90/141a1d000`, lượt đầu cộng short×float. BP `140b21ad0` scale chữ (0,005·h/w, 0,005, 0,005), f32 tại `14279efe0`. BP `1410ddca0` xử lý sự kiện 17/18 của thanh cuộn, chặn dưới chiều rộng cột ở 100 và phục hồi trạng thái blockSignals. Đây là tham số giao diện.
- **Catalog và wizard.** BP `140d48650` đọc hai trường 4 byte, truy entry 0x579+i, thiếu dữ liệu hoặc handle rỗng thì throw. BP `140be9bb0` cho COI lại chặn số mục ở min(n,96) với base 0x6a5. Không dùng giới hạn COI cho scanbody. SP `14055b260` xét cờ +88h và weak context +78h trước callback +440h. Đối chiếu `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml:33,37,126` và `BlueSkyPlan/BlueSkyPlan4/wizard.xml` trong archive thấy cặp setImplantViewUpAsVolume, restoreImplantViewUp và removeGeneratedData có điều kiện hasAutomaticAndHasNotImplants. IVN `ivn/catalog.py:35–69` kiểm danh tính, platform và kích thước hữu hạn dương. Index lưu trữ không thay thế mã tham chiếu catalog.

## 6. Giới hạn kiểm chứng

Các số đo là probe synthetic cục bộ trên module IVN và công thức dựng lại, không có dữ liệu ca. Đã xác nhận `ivn.__file__` trỏ đến `implantvn-team-wt/R-23/ivn/__init__.py`. Chưa chạy pytest toàn bộ, PythonSlicer, real_lower, real_upper hoặc Windows vì WP chỉ ghi tài liệu và manifest. Chưa thực hiện kiểm chéo độc lập. Không đổi G1–G3, dung sai, preset, mã chạy hay trạng thái duyệt. Đề nghị người kiểm độc lập tái đọc trước tiên các lệnh so sánh và mẫu lệch chỉ số ở §2.

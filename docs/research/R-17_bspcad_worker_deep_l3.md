# R-17 · CAD và Worker sau R-12

**Kết luận chính.** Worker lọc đỉnh bằng **độ cong trung bình có dấu chiếu lên pháp tuyến đỉnh, sau chuẩn hóa theo từng lưới**. Hai mốc 0,6 và 0,95 là giới hạn trên thang điểm [−1,1]. Chúng không có đơn vị mm, không biểu diễn xác suất và không đánh giá chất lượng ICP. Phân biệt ba hàm trong BSPWorker.exe. `14003bbe0` dựng ma trận thưa, `140046d60` tính điểm, `140049100` chọn đỉnh. Đây là bước chọn đặc trưng của HealingScanbodyAlign.

## Phạm vi và cách kiểm

Nghiên cứu tĩnh trên nhánh team/R-17, gốc 09b972c. Không chạy PE, không thay đổi IVN, UI, tracker hay ngưỡng G1–G3. Chưa kiểm chéo độc lập. L2 áp dụng cho nhánh đã đọc, L3 cho công thức hoặc cấu trúc cụ thể, không mở rộng cho toàn bộ phương thức của một lớp. [Sổ bằng chứng](R-17_new_gaps.json) chứa khóa, VA, nhận xét từng mục và các phép kiểm cần làm.

| Shard và module | L2 | L3 | Đã ghi | Tổng |
|---|---:|---:|---:|---:|
| Chính CAD | 78 | 7 | 85 | 85 |
| Chính Worker | 3 | 5 | 8 | 8 |
| FUN Worker | 106 | 13 | 119 | 119 |
| FUN CAD | 114 | 11 | 125 | 1247 |

Đã so lại 337 khóa sau 13 lô (4×25, 4×28, 5×25). Đủ 93/93 mục chính và 244/1366 FUN. Bao gồm toàn bộ FUN Worker và toàn bộ 69 FUN CAD thỏa đồng thời ít nhất một chiều 1-hop và size ≥2500 byte. Đọc thêm 56 FUN CAD ngắn, gồm các hàm widget gọi trực tiếp. Còn 1122 FUN CAD chưa ghi, trong đó 586 chỉ thỏa điều kiện 1-hop, 536 chỉ thỏa điều kiện kích thước. Chỉ số hàng trong JSON bắt đầu từ 1. Các lớp ngoài shard đối chiếu bên dưới không tính vào các tổng này.

- Gốc BSR tại `/Users/dinhphuhuy/Desktop/blue`. Đọc chuẩn `x/kb/RESEARCH_STANDARD.md`, hồ sơ R-12 và ma trận B03, D10, F03–F04. Chạy `x/kb/exhaust/inspect_db.py` qua class-dump, fn-dump và trực tiếp hai hàm dump cùng tên với `x/tech/functions.sqlite?immutable=1`. Đọc các nhánh, công thức và caller liên quan. Dùng Python chung với `-I x/kb/coverage.py mark-batch`, đối chiếu lại key/wp/status/note.
- Kiểm PE từ `01_Original_Archive-004.7z`, thư mục `BlueSkyPlan/BlueSkyPlan4`. SHA-256 CAD `0a36e0cd3bac0cbf591facec64462aa901a8254a66710ab2977c2e8813149412`, Worker `c0cf729c7b3a346313879950d34605e10a9c52f034e54d08506795aa565325f3`. Đọc little-endian theo raw_offset + VA − image base − section RVA, dùng pe_sections và objdump -d x86-64. Worker .rdata RVA 272000 hex, raw 2557952 thập phân. Trong các bảng VA viết hex, W thêm tiền tố 140, C thêm 180.
- `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` trùng SHA-256 với wizard.xml trong archive. Dòng 225–231 là chuyển bước căn model, có manual và undo. `CNNRuntime/models/models.xml` dòng 210–230 khai báo căn STL hai giai đoạn bằng CNN. Không thấy căn cứ dùng cấu hình này để giải thích score trong Worker.

## 1. Giải mã score [L3 ở phép chuẩn hóa, L2 ở phân nhánh diện tích]

### Từ lưới đến đại lượng có dấu

1. W047b00 đọc hai lưới qua W047f70, tiền xử lý W04b0c0, gọi W049700 rồi W04aa40 và ghi qua W0486a0. Ký hiệu W049700(out, A, B). W049100 nhận **A** (đối số thứ hai). W04bbd0 lấy vertex property +1a8 thành V dạng double N×3 và chỉ số mặt F dạng int M×3. ASM W04917a–189 khôi phục đủ ba đối số output, V, F mà khai báo gọi trong Ghidra làm mất.
2. W03a7b0 tính bình phương độ dài cạnh. W038f40 lấy căn theo lane. W03a5f0 dùng tích bốn thừa số Heron và nhân 2·0,25 sau căn, trả D = 2A. W03ae20 cho cạnh a đối góc α, trọng số **w = (b²+c²−a²)/(4D) = cot(α)/2**. W03b420 lấy các cặp (1,2), (2,0), (0,1). Mỗi cạnh đóng góp +w cho hai vị trí đối xứng ngoài đường chéo, −w ở hai đầu trên đường chéo. Dấu đảo bởi W2cfc40. Gọi ma trận này là L. Hàng có tổng 0 trước sai số làm tròn.
3. W03ac00 lấy độ dài. W046e17–e2e truyền max(F)+1, F, các độ dài và output vào **W03bbe0**. SQLite không có pseudocode cho VA này. ASM W03bc4a–bc86 lưu output và kích thước, gọi W03a5f0. W03bca4 lấy 3M. W03cecf–cedc và W03d048–d050 cộng hai bình phương, trừ bình phương còn lại rồi chia theo tích cạnh. W03ef96, W040b73, W04117f nạp lần lượt 1/2, 1/4 và 1/8. W0437f0/7f6 so âm rồi chọn theo mặt nạ, W0438bc–3911 có đường vector. W03c633–c675 tái dùng dãy chỉ số cho dãy thứ hai. W044dd1 kết thúc vòng, W044de3–e0d chuyển ba dãy và hai kích thước bằng nhau tới W04b630, tạo triplet 16 byte và nén qua W056c30. Đây là ma trận khối lượng đỉnh Mv. Các nhánh phù hợp với diện tích hỗn hợp Voronoi và hiệu chỉnh góc tù. Chưa truy từng lane để chứng minh ánh xạ chính xác 1/2 và 1/4 vào ba đỉnh trong mọi trường hợp suy biến.
4. W046d60 dựng I, W046f7f nạp 10⁻⁸, W046fe8 → W04bb70 → W0665c0 gộp theo chỉ số cột thưa thành Mv + 10⁻⁸ I. W047065–707f chỉ lấy nghịch đảo khi row = col. W0470b8 nạp −0,5, W04722b → W0736f0 → W079700 tính tích với LV. W044ec0 lấy tích có hướng và chuẩn hóa từng pháp tuyến mặt. W045520 → W0451e0 cộng theo ba đỉnh với trọng số chuẩn tích có hướng từ W03a1f0, W0552a0 chuẩn hóa lại. W0472d7–732c nhân cộng từng hàng, cho **hᵢ = nᵢ · [−½ (Mv + 10⁻⁸ I)⁻¹ LV]ᵢ** trên đường chéo đã thấy. Dấu phụ thuộc chiều mặt, độ lớn là phép chiếu. Không thay bằng norm tuyệt đối hoặc trị riêng nhỏ nhất của PCA.
5. W046120 kiểm láng giềng mặt bằng −1, W046310 ghép các dãy biên, W046bb0 chỉ thay ứng viên khi số chỉ số lớn hơn hẳn. Vì vậy **lấy dãy nhiều đỉnh nhất**, giữ dãy đầu nếu hòa, chưa có bằng chứng so chu vi mm. W047427 ghi 0 vào h tại các id đó trước sắp xếp. W04781a ghi 0 lần hai vào điểm trả về. Biên vẫn góp vào phân bố giá trị. Không giả định tất cả các lỗ được che.

### Từ h đến tập đỉnh

W04747f gọi W05ce80 sắp bản sao tăng dần. Với N dương, đặt a = h_sorted[⌊0,05N⌋], b = h_sorted[⌊0,95N⌋]. W04748d–74ba dùng chuyển số thực sang int cắt phần lẻ, không nội suy và không nhân N−1. W04761f lấy b−a. Khi b>a, trước lần ghi 0 cuối,

**sᵢ = 2·(min(b,max(a,hᵢ))−a)/(b−a) − 1.**

W047720–773b thực hiện min, max, trừ, nhân, chia và trừ theo nhóm bốn double. W0477b9–77e2 cùng công thức cho đuôi. W049955–996c nạp hai đối số. W0491bb–91c9 so hai chiều với nhảy khi nhỏ hơn. Điều kiện là **0,60 ≤ sᵢ ≤ 0,95**. Hai mốc tương ứng **80% và 97,5% độ rộng [a,b]**, tức h trong [a+0,8(b−a), a+0,975(b−a)] ở số thực. Đây không phải percentile 80 và 97,5 của lưới. Cực đại bị bão hòa về 1 nên bị loại. Khi tái hiện phải so trên s vì thứ tự làm tròn có thể đổi kết quả sát biên.

| VA .rdata W | Kiểu | Giá trị | Nơi dùng |
|---|---|---|---|
| 2cf718 / 920 | f64 | 1e−8 / −0,5 | ổn định đường chéo và hệ số nhân |
| 2cf768 / 7c8 | f64 | 0,05 / 0,95 | chỉ số sắp thứ tự |
| 2cf7a0 / 7c8 | f64 | 0,6 / 0,95 | lọc score, dùng lại hằng trên |
| 2cf7d0 / 800 / 830 | f64 | 1 / 2 / 4 | nghịch đảo, chuẩn hóa, trọng số cạnh |
| 2cfda0 / dc0 | 4×f64 | 1 / 2 | trừ và nhân theo SIMD |
| 2cf780 / 788 / 798 | f64 | 0,125 / 0,25 / 0,5 | nhánh hình học |
| 2cf7a8 | f64 | 0,6000000238418579 | bước voxel, địa chỉ khác mốc score |

**Rủi ro tái hiện.** Không thấy guard b=a trước phép chia SIMD, cũng không thấy guard N=0 ngay tại hai truy cập theo hạng. Lưới phẳng hoặc toàn biên có thể làm hai mốc bằng nhau. W0491bb dùng so có thứ tự nên NaN không qua hai phép so. Đề xuất dừng với lý do tường minh khi thiếu đỉnh, diện tích suy biến, sai orientation, b≤a hoặc không đủ cặp sau lọc. Không dùng 0 thay kết quả không tính được.

## 2. Hai tập đặc trưng và phép căn Worker

### Khởi tạo và lấy mẫu

W048820 lấy vị trí và pháp tuyến từ thuộc tính OpenMesh +1a8, +1ac sang PointNormal 48 byte. W049420 gọi W0571e0 hai lần lấy min và max từng trục, ở cloud không dense kiểm cả xyz. Với c(X) = (min X + max X)/2 (W2cf740 float), dịch B theo c(A)−c(B). W0563c0 xử lý cloud, W04c490 áp lên bản sao mesh B. Thay c bằng trung bình đỉnh sẽ làm kết quả phụ thuộc mật độ lấy mẫu cục bộ.

| Nguồn | Chọn đỉnh | Dữ liệu đi tiếp |
|---|---|---|
| B | W048c30 gọi W005c00 bỏ cạnh biên nếu một trong hai mặt âm. W056fd0 chuẩn hóa hai pháp tuyến, kẹp dot vào [−1,1] rồi lấy acos. So **>40°** (W2cf868, W2cf828, W2cf878), đưa hai đầu cạnh từ halfedge 2e và 2e xor 1 vào tập khử trùng. | W048a30 lấy điểm theo id trên B đã dịch. W04c860 dùng callback W035a80 luôn trả 1, W003dd0 lấy căn độ dài bình phương, tính trung bình chiều dài cạnh trên B gốc. |
| A | W049100 lọc theo mục 1 trên A. | W04998b dùng **0,6000000238418579 × độ dài cạnh trung bình của B** làm bước voxel trên A. W054760 nhận cùng float ba trục. W054490 tách vùng khi input trùng output và đặt width=n, height=1 khi tích cũ sai. |

W04a140 dựng SHOT qua W054a10. ASM W049bdf nạp 1,0f tại W2cf760, theo xmm3 ở các điểm gọi W049bee, W049c70, W049d18, W049d9a tùy nhánh. Đối số này được nâng thành double. W050160 yêu cầu chỉ một trong K và radius khác 0. W04f100 yêu cầu normals cùng số điểm với surface và từ chối K khác 0. W05de30 có đường trả ma trận NaN nếu ít hơn năm mẫu.

**Kiểm SHOT352.** ASM W04a575–a59f bắt đầu ở byte 0x580 = 352×4, kiểm chín float của hệ trục cục bộ. W04a5a1–a5d0 kiểm xyz qua W038570. W04a4c0 chép đồng bộ bản ghi 0x5a4 và điểm 0x30. Chưa thấy kiểm đủ 352 bin trong vòng này. Thử riêng NaN trong bin, trong hệ trục và trong tọa độ.

### Tìm láng giềng và ước lượng thô

- W2311c0 khởi tạo KdTreeFLANN SHOT352, L2_Simple float, hai SearchParams với checks=−1, sort bằng 1 và cờ truyền vào. Có cảnh báo sao chép do kiểu index. W24b1d0 truyền float(r²), giới hạn 0 hoặc >n thành n. W239370 nhận **d² < bound**, lập heap khi đủ k và lấy phần tử đầu cập nhật bound. Trái lại W0621e0 ở nhánh reciprocal kiểm **d² ≤ ngưỡng²** cả hai chiều và id tìm ngược trùng nguồn. Sự có mặt của overload này chưa chứng minh mỗi lượt ICP đều dùng reciprocal.
- W049700 ghi đè mặc định. +74 = 125000, +260 = 3, +264 = 15. Rejector polygon +60 = 0,85f và +64 = 0,85f² (W2cf754), trong khi W072b10 khởi tạo 0,75f và 0,5625 (W2cf750), cardinality 3. +178 chứa double từ 0,6f và +288 chứa float 0,6. Hai trường này thuộc bước căn thô, khác cặp hằng chọn đỉnh.
- Sau W050f60, nếu +188 tắt thì ghi lỗi và W04c2e0 chỉ trả T₀ (dịch tâm hộp). Nếu bật, W04cc00 ghép T_SAC·T₀. W047b00 gọi tiếp W04aa40 trong cả hai trường hợp. Có ma trận cuối chưa đủ kết luận bước thô thành công.

### ICP và cách đọc ma trận

W04aa40 biến đổi B trước bằng T_thô. Trên đối tượng bắt đầu ở local_3a0, +74 = 150, +160 = 10⁻⁹, +170 = 10⁻⁶, +178 lấy từ 0,2f (W2cf710, W2cf738, W2cf720). W0521b0 chuyển ngưỡng vào bộ kiểm hội tụ, có nhánh dùng 1−ε cho cosine và hạ cờ khi số cặp dưới +18c. Không suy tham số thực thi từ riêng constructor Registration.

| VA Worker | Điều kiện đã đọc | Hệ quả kiểm chứng |
|---|---|---|
| W25a920, Registration | setIndices kiểm biên theo width, height trước khi sinh row·width+col. | Giữ mapping id sau lọc, thử vùng vượt hàng cuối. |
| W062740 → W0678f0, W067bd0 | TransformationEstimationPointToPlaneLLS lấy id nguồn và đích tại +0, +4 trong cặp 12 byte. Với p nguồn, n đích ở +10/+14/+18 hex, hàng tuyến tính gồm p×n và n. Tích lũy double. | Trên một mặt phẳng, tịnh tiến tiếp tuyến không xác định từ residual pháp tuyến. Phải kiểm hạng và độ phủ. |
| W060290 → W06ba00, W06d5c0 | Nhánh ước lượng qua phân rã kiểm tích hai định thức. Khi âm sửa dấu ba phần tử trục cuối bằng −1f W2cf914. | Tách nhánh này khỏi LLS. Kiểm rigid và chirality độc lập sau ghép. |
| W053380 | +60 ghi mã 1 hoặc 6 khi hết lượt tùy +34. Mã 2 kiểm (trace R−1)/2 ≥ ngưỡng và ‖t‖² ≤ ngưỡng. Mã 3,4 xét thay đổi tuyệt đối và tương đối của trung bình trường +8 từng cặp, có bộ đếm +58/+5c. | Không so ‖t‖ trực tiếp với ngưỡng bình phương. Cần thử MSE trước bằng 0 và tập cặp rỗng. |
| W04c2e0, W055de0 → W05bcf0 | Đổi float sang double theo nhóm [0,4,8,12], [1,5,9,13]… rồi nhân hàng với cột và sắp lại kết quả. W04aa40 chuyển delta trước, T_thô sau. | Theo vector cột, đọc là ΔICP·T_thô. Thử phép không giao hoán bên dưới. Chưa chạy đối chiếu PE. |

## 3. Lưới, tiếp xúc và va chạm

- **Cinolib.** Triangle W087d80 phân loại W0863d0 bằng ==1 hoặc >0 theo cờ. W087dc0 và W087e10 dùng W086ca0, W087060 với >1 hoặc >0. Không gán nghĩa chung cho số nguyên giữa các overload. W087ae0 → W087810 loại |det|<10⁻⁷, có cờ cho det<−10⁻⁷ (W2cf728/908), nhận u,v ≥0 và u+v≤1 kể cả biên. Ghi t mà chưa thấy kiểm t≥0 ở đây. Cần caller kiểm hướng tia. W09c400 phân riêng mã 2..4 và 6 khi gọi W08c050, W08dd70. Các slot hủy AABB W085790 và Octree W0881d0 không chứng minh thuật toán duyệt.
- **t3d::meshell::CFaceAABBTree.** W0aada0, W0aac50 lập hộp p±r. W0aa580 → W0af7d0 với W0af270 và W0aa630 → W0b0180 với W0b1410 có đường xét lá riêng. W0aa600 → W0afd60 dùng W0afcf0 theo ứng viên. W0b16f0 và W0b1040 dồn record 32 byte bỏ id âm. W0aab30 chọn min float tại +1c. Chưa xác định đơn vị trường này. Hộp chỉ cung cấp ứng viên.
- **OpenMesh.** W139fb0 dồn phần tử theo bit 0. Đối chiếu thêm W00df60 và W0a83d0 ở bước gắn thuộc tính Scale theo đỉnh và InitialBoundaryEdge theo cạnh. Sau dồn, cần kiểm ánh xạ id trước dùng lại score hoặc cặp PCL.
- **Bullet.** btGImpactMeshShape C284970 lấy c=(lo+hi)/2, h=hi−c. Hộp mới có tâm Rc+t và bán kích thước |R|h, dùng C e23030 = 0,5f và mặt nạ C e2e1a0 = 0x7fffffff theo float32. btGjkCollisionDescription C24b300 là slot hủy có cờ giải phóng. Không suy simplex, margin hay giới hạn lặp GJK từ slot này.
- **Tiếp xúc.** GetMeshLabelComputeContact C03d3f0 trả byte thấp 0 nếu global 181283fe0 vắng. C1726e0 kiểm biên và cast xMeshLabel rồi ghi cờ từ C279cb0. Phân biệt trạng thái gọi và giá trị cờ. C0f4320 bỏ cặp null và tự ghép. Các bước này chưa đo được khoảng hở có dấu.
- **GW::GW_Mesh và GW::GW_GeodesicMesh.** C09d850 chung kiểm giới hạn đỉnh và mảng khi chép. C09fe10 thử tối đa floor(n/10) trước khi trả null, n<10 không thử. Chỉ số floor(n·(rand()%10000)/10000) với C e247b8. Khi cờ bằng 1 bỏ ứng viên có trường +d8 khác 0. Đây là cách chọn mẫu, chưa xác định chi phí geodesic từ slot đó.

## 4. Hình học và trạng thái CAD

### Abutment, waxup, denture

- **xAbutmentWaxup.** C0e1550 xét +90, +94, dùng tan(angle·π/180), sin và cos π/4, có bước lấy max(0,5h, h−0,15) (C e23030, e2da60, e2da5c, e2da6c). C0caf10 lấy n ở +7c, ghép hai pha θ và θ+π chuẩn hóa theo 2π, θ=2πi/n, i<floor(n/2). Với n lẻ phải kiểm mẫu còn lại. C0e2730 → C0b66d0 yêu cầu điểm và tiếp tuyến cùng số lượng, n≥2. C2421b0 có đường riêng cho một điểm.
- C0ca6a0 lấy θ=atan2(‖u×v‖,u·v), chỉ áp quaternion nửa góc khi trục và góc khác 0, rồi lấy tích có hướng với hướng ở +18. Trường hợp đối song song có góc π nhưng trục bằng 0. C0cab60 biến đổi trung điểm hai đỉnh đối nhau và lấy z nhỏ nhất, so nghiêm nên hòa giữ đầu. Không đồng nhất với min z của từng đỉnh.
- **xAbutmentSelectionWidget.** C0d6290 dùng −1 ở +11c/+120/+144 và cờ manual +160. C0d8140, C0d7f70 phục hồi snapshot. C0d9210 lấy +168, chuyển hằng double 0,05 tại C e2d978 qua Cca9440 trước bước Two Point Margin Line Detection Cca7df0. Chưa có bằng chứng đây là dung sai mm. C0d3180 tìm gần nhất theo d²≤best nên hòa lấy id cuối. Tập rỗng vẫn cho khoảng cách hữu hạn √10²⁹⁹ với id −1.
- **xCustomAbutmentReductionWidget.** C12a950 với +104 dùng d²<r², còn +105 và +120 chi phối nhánh biến đổi. C12b810 có hai bước offset, làm sạch, IntersectionCurve và ExtractMinZCurve trước dựng xCutSelection và tính normals. C1d8f30 gọi IntersectionCurve cả khi không bật replay. C132550 yêu cầu giao tuyến kín. C12f3b0 có bước simplify, Boolean và kiểm độ dày. Cần kiểm tính kín sau từng bước trên phần mỏng.
- **xDentureWidget.** C1616a0 đọc ActiveJaw, TeethIds, **UdercutOffset** (đúng chính tả lưu trong PE). Có điều kiện theo bước khi đọc UndercutId, Direction và VolumeMask. Đọc lại sau undo cần phân biệt khóa thiếu với offset bằng 0.

### Biến dạng, nhãn và chuỗi răng

| Nhóm | Dấu vết | Điểm cần bảo toàn |
|---|---|---|
| xMeshGlobalReshapeWidget | C19df70 kiểm xPickWidget và xMeshLabel, cờ +88. C19c1e0 kiểm đổi điểm điều khiển. C19ee60 chép 12 byte theo id, C19cab0 chuyển 12n byte. | Phân biệt chọn, bắt đầu Global Deform và kéo tiếp. Nếu đổi topology phải kiểm lại id điểm điều khiển. |
| xMeshLabelTransformWidget | C1be530 có Rotate, Translate, Translate Origin, Scale với vtkTransform. Cc84ca0 và Cc86fe0 chặn tham chiếu vòng. C1af7e0 lưu Transform, TransformInv, EnableScale. | Khi nhập pose phải kiểm nghịch đảo và frames.assert_rigid. Scale của widget thuộc sửa hình học. |
| Chọn bằng đường | C4a7230 double và C0cbdf0 float dùng D=(u·u)(v·v)−(u·v)². D≥10⁻⁶ (C e23bd0) giải hai tham số tự do. D nhỏ đặt tham số đầu bằng 0, chọn mẫu giữa v·v và u·v. Trả d². C4a7610 có nhánh đầu mút. | D đổi theo lũy thừa bốn khi scale, không dùng hằng này làm epsilon góc. Kiểm vector 0 và phân biệt đường vô hạn với đoạn. |
| xTeethChainWidget | C24e0c0 kiểm picker và hằng tại 181161588. C1790e0 kiểm cả hai mảng id trong [0,count) trước ghi. C24faa0 thiếu pseudo, ASM C24facc thoát nếu C171e10 trả null và C24fb10–fc7f bỏ cập nhật transform khi hai con trỏ bằng nhau. | Kiểm chọn rỗng, id ngoài dãy và undo sau xóa. |
| xTeethChainToothRotateWidget | C244e10 dựng ba bước. C246140 nhận mode 0..2, so độ lệch khỏi π/2 với 0,01 (C e249e8, e249a0). Riêng C250300 từ widget chuỗi lấy atan2 như trên, ≤10⁻⁵ bỏ quay, >π−10⁻⁵ dùng trục dự phòng 180°, giữa hai mốc chuẩn hóa cross và nhân 57,29578f (C e23028/58/6c, e23478). | Tách ngưỡng chọn trục khỏi nhánh chống suy biến của phép quay. |
| ConnectTeethChains, CreateTeethChainShape | C03b210 → C16e340 kiểm số lượng >1 khi dựng Connected Teeth cho hai hàm răng. C03b3c0 → C170510 kiểm +88 và dữ liệu +18 hoặc +30 trước C24b3b0. | Không dựng cầu từ trạng thái chỉ có một răng. |

## 5. Đối chiếu mã thật và quyết định chuyển giao

Đường dẫn OSS tính từ `/Users/dinhphuhuy/Desktop/implant/opensource/`. Chỉ tham khảo thuật toán. Không nhập mã, phụ thuộc hay dữ liệu. Các khác biệt dưới đây cần đo trên cùng đầu vào trước khi kết luận hiệu năng hay tương đương.

| Đường chạy | Mã đã đọc | Quyết định kỹ thuật |
|---|---|---|
| Độ cong và biên | `ivn/margin_line.py:193–303` kiểm mặt suy biến, winding và nonmanifold, dùng diện tích hỗn hợp Meyer, che mọi biên, lấy sign(dot)·norm. `DentCraft/crates/dentcraft-design/src/margin.rs:81–114` kiểm adjacency và trường hợp toàn mặt suy biến. | Giữ kiểm topology. Đối chứng riêng phép chiếu Worker, tập biên lớn nhất và hạng sau ghi 0 trước khi tái sử dụng cho scanbody. |
| Căn | `Dental-CBCT-Viewer/src/core/registration.ts:310–346` dùng PointGrid, RMS trim giữ tỷ lệ 0,05…1 và tối thiểu ba điểm, giữ nghiệm tốt nhất kể cả seed, ghép delta bên trái, mặc định 40 và 10⁻⁴. `SlicerAutomatedDentalTools/ASO_IOS/ASO_IOS_utils/icp.py:141–143` chọn rigid, 100 vòng, khớp centroid. `ivn/reg.py:1974,2365–2444` có điều kiện khoảng cách cuối <d, cosine ≥, robust ICP và nhiều seed. | Thử riêng seed tâm hộp và seed SAC. Giữ kiểm scale, chirality, độ phủ, rigid và ngưỡng cuối IVN. Không dùng trạng thái dừng PCL làm quyết định duyệt. |
| Tiếp xúc | `DentCraft/crates/dentcraft-design/src/contacts.rs:65–98` lấy dấu theo pháp tuyến tam giác gần nhất, dùng normal khi gradient bằng 0 và có nhánh NaN. `ivn/crown_eval.py:134–148` đếm dải kể hai đầu, tập rỗng báo lỗi. `ivn/mesh_selfint.py:1–12,130–222` tách ứng viên VTK/NumPy và đồng phẳng. | Tách lỗi truy vấn, cờ contact, khoảng cách có dấu và giao tam giác. Kiểm riêng mép hở và tiếp xúc đúng biên. |
| So hình dạng | `CrownBench/utils.py:411` và phần tiếp theo đo Chamfer hai chiều và Hausdorff không dấu trên mẫu 10k. `CrownFusion/train_ae.py:68–89` lọc occupancy hoặc điểm gần 0 trước FPS tối đa 4096. | Cố định tập mẫu khi so hình dạng. Cả hai phép đo đều thiếu hướng xuyên, không thay kiểm tiếp xúc. |
| Làm sạch | `Slicer-FSP/Modules/RegisterModule/RegisterModule.py:683–707` ước số mẫu từ area/(0,433h²), clean, triangulate, fill_holes(1e6) và pyacvd. `mouthtwin/scripts/build_reference_anatomy.py:50–67` giảm mặt, Taubin và giữ phần diện tích lớn nhất. | Cả hai có thể thay số vòng biên và điểm số. Đo trước/sau trên lưới nhiều lỗ, giữ id tham chiếu và không bỏ mảnh chỉ vì nhỏ. |

Đã kiểm phạm vi của sáu kho còn lại. `dentistry-implant-planner/dentistry/arch.py:218–239` nội suy sector thiếu và lấy lại mẫu theo độ dài cung, chỉ hữu ích khi kiểm phân bố. `ToothSeg/toothseg/toothseg/test_set_prediction_and_eval/resize_test_set.py:30–42` đổi spacing khi resample ảnh. `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:94–101` đặt slider giảm mặt 0,9 cho xuất. `Dental-Segment/code/nnUNetTrainer_noMirror.py:21–29` tắt mirror. `HierarchicalDet/hierarchialdet/test_time_augmentation.py:215–228` và `DENTEX/HierarchialDet-InitialPhase-Docker/hierarchialdet/test_time_augmentation.py:215–228` gộp hộp 2D theo IoU≥ngưỡng. Không chuyển các thông số này vào căn cứng hay va chạm 3D.

## 6. Phép kiểm giải tích độc lập với PE

Đo bằng NumPy float64 trên dữ liệu tự tạo, id từ 0. Đây là kiểm công thức đã suy ra. Chưa chạy Worker, ca mẫu Slicer hay kiểm định lâm sàng.

| Đầu vào | Đáp án giải tích | Đo được |
|---|---|---|
| hᵢ=i, N=100 | a=5, b=95, 77 ≤ h ≤ 92,75, giữ 16 id | 77…92 |
| hᵢ=2i+7 | a=17, b=197, tập giữ bất biến | 77…92 |
| hᵢ=−i | a=−94, b=−4, đảo tập theo dấu | 7…22 |
| hᵢ=i, biên {78,95} | ghi 0 hai lần cho a=3, b=94, loại 78 | 76…91 trừ 78 |
| hᵢ=1 | b−a=0, điểm không xác định | probe dừng trước chia |
| s ngay dưới 0,6 bằng nextafter, 0,6, 0,95, ngay trên 0,95, NaN | chỉ hai đầu mút qua | sai, đúng, đúng, sai, sai |
| p=(1,0,0), T dịch x thêm 2, Δ quay z 90° | ΔTp=(0,3,0), TΔp=(2,1,0) | đúng cả hai thứ tự |
| Hộp [1,3]×[−2,4]×[0,8], quay z 0 / 0,4 / 1,2 rad | max tám góc bằng Rc+abs(R)h | sai số lớn nhất 4,44×10⁻¹⁶ |

Cần kiểm chéo độc lập các nhánh phân bố diện tích, thứ tự ghép khi đọc file và độ ổn định sau đổi mật độ. Không thay đổi G1–G3. Các hằng quan sát ở đây chỉ mô tả binary đã băm.

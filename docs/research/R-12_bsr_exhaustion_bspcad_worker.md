# R-12 · BSP_CAD, BSPWorker và phần riêng của BlueSkyLauncher

Ngày 13/12/2026 · Nền ImplantVN `9bb1c9e` · Nghiên cứu tĩnh phục vụ kiểm tra độc lập.

**Ba phát hiện ảnh hưởng tới cách chuyển thuật toán**

- CAD chọn đường cắt bằng trọng số Gaussian và có đường phục hồi khi dò cạnh thất bại. Một nhánh đáy mão lấy mọi đỉnh có scalar không dương làm nguồn khoảng cách.
- Worker dùng SAC rồi ICP có pháp tuyến cho tác vụ **HealingScanbodyAlign**. Không có căn cứ từ dispatcher này để đặt các hằng số đó làm mặc định đăng ký IOS–CBCT.
- Launcher có đường gọi từ thêm mẫu cắn đến ICP, tạo mẫu bỏ undercut, điều phối boolean và cắt phẳng, mở catalog và xử lý tín dụng xuất. Chưa chứng minh Launcher tự xuất STL hoàn chỉnh.

## 1. Phạm vi và cách kiểm lại

Gốc BSR là `/Users/dinhphuhuy/Desktop/blue`. Địa chỉ trong từng mục là VA hệ 16 của module ghi ở tiêu đề. Kiểm SHA-256 của PE trong `01_Original_Archive-004.7z`. Hai bản Worker ở `BlueSkyPlan/BlueSkyPlan4/` và `BlueSkyPlan/Launcher/` trùng cả 32 byte băm. CAD nằm ở thư mục thứ nhất, Launcher ở thư mục thứ hai. Không thực thi PE.

| Module và tiền tố SHA-256 | Lô | Mục | L1 | L2 | L3 | Chưa khảo sát |
|---|---|---:|---:|---:|---:|---:|
| BSP_CAD.dll · 0A36E0CD3BAC | chính | 2230 | 2212 | 4 | 14 | 0 |
| BSPWorker.exe · C0CF729C7B3A | chính | 342 | 328 | 1 | 13 | 0 |
| BSP_CAD.dll | FUN | 1480 | 1463 | 3 | 14 | 0 |
| BSPWorker.exe | FUN | 161 | 151 | 4 | 6 | 0 |
| Tổng | | 4213 | 4154 | 12 | 47 | 0 |

1. Đọc `x/kb/RESEARCH_STANDARD.md`, `coverage.py`, các dossier `findings/H_bspcad_unclassified.md`, `H_specialty_binaries.md`, `R_B_registration_safety_L3.md`, ma trận chuyển giao B03, D01–D10, F03–F12. Chạy Python chung với `-I x/kb/exhaust/inspect_db.py` qua `batch-profile`, `class-dump BSP btGjkCollisionDescription` và `fn-dump BSP 18003d3f0`. Với `R-12_BSPCAD_Worker.jsonl`, biên lô thứ i là floor(2572i/36), tức 36 lô 71–72 mục. P1/P2/P3/P4 lần lượt 161/760/307/1344.
2. Đọc trực tiếp `x/tech/functions.sqlite?immutable=1` cho cả ba shard. Sau lượt profile, duyệt lại không lọc tên, kích thước hay thunk. Gom theo module và tên RTTI, so bases, lấy tất cả slot `class_methods`, khử trùng VA, nối `meta_functions` và `functions`. Kiểm tên và body_size từng hàm. Duyệt hai chiều `meta_calls`, tra `meta_xrefs` tới descriptor, vtable, hàm. Lô FUN chia 23 phần, delta chia 9 phần. Mỗi mục có số liệu riêng, L1 chỉ xác nhận bản đồ tĩnh. Các tổng if/loop là số dấu hiệu cú pháp trong pseudocode.
3. Trong ghi chú manifest, in/out đếm cặp VA riêng có đích/nguồn thuộc tập phương thức. Đường app≤4 tìm tối đa bốn cạnh từ hoặc tới các VA implant trước lần mark, thêm dispatcher và các đầu vào Worker (047b00, 049700, 04aa40, 005e70, 0068a0, 09d0a0, 0d9430, 2622d0, 09c400, tiền tố 140). Seed đếm VA trùng gốc, ∅ chỉ thiếu đường dương trong giới hạn. Hàm dùng chung qua kế thừa, con trỏ hàm và callback làm số hop khác khả năng gọi lúc chạy. Ví dụ slot 79 tại CAD 1800bc070 không có caller trực tiếp nhưng hai nơi dựng bộ lọc có thể truy được.
4. Đối chiếu `x/tools/output/logs/BSP_CAD.dll_0A36E0CD3BAC.log` và `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` với archive. `wizard.xml` dòng 225–243, 309, 390 phân biệt căn mô hình, xác nhận và đặt mão. Điều kiện tự căn phụ thuộc implant/mão đã có. `CNNRuntime/models/models.xml` mô tả tác vụ mô hình, không xác lập tham số ICP. Dùng `raw_offsets` đọc `x/metadata/export/<module>/assembly.tsv`, giải DAT theo section PE, độ rộng lệnh load và VA, đặc biệt khi Ghidra gộp hai số float.
5. `coverage.py mark-batch` cập nhật 4213 khóa dưới flock. Đọc lại, so từng key/wp/note/status. L3 chỉ áp dụng cho hành vi mô tả, không khẳng định toàn bộ lớp đã tái hiện. `carve::exception` chỉ có TD 1811f49c0, 0 slot, 0 xref tĩnh tới TD, hai lần xuất hiện RVA trong PE. CAD 180910410 thiếu pseudo, 9552 dòng assembly, 1045 CALL. Chuỗi 18077c1b0 → 18091a420 → 180910410 → 1809022b0/180902420 thuộc khởi tạo extension GL. Worker 14003bbe0 thiếu pseudo, xem §4.
6. `BlueSkyLauncher.exe_C61C98DA57D6` ngoài nhóm class được generate. Mark một class mới sẽ tạo mục trong **functions**. Vì vậy lưu chứng cứ tại [R-12_new_gaps.json](R-12_new_gaps.json), cùng SHA-256 các shard và tám việc cần kiểm. `launcher_delta.rows` gộp theo tên RTTI, giữ mọi VA descriptor và từng VA hàm. Gốc đường đi là các phương thức CLicenseManager, ImplantDatabase, CPlanePlaneICP, BlueSkyPlanApplication, CrownManager và 1403c00a0, 140408e80, 1407b6350, 1407b4ad0, 140176460, 140210050. Mảng rỗng không loại trừ dispatch gián tiếp.

## 2. BSP_CAD.dll · Vòng cắt, nguồn và khoảng cách

### Hai bộ lọc cùng tồn tại

Đối chiếu `vtkSelectPolyData` 180762e40 và [Kitware VTK v9.2.6, dòng 92–205 và 310–322](https://github.com/Kitware/VTK/blob/v9.2.6/Filters/Modeling/vtkSelectPolyData.cxx#L92-L322). Bản chuẩn chọn Greedy hoặc Dijkstra theo mode. Greedy xóa danh sách và báo lỗi nếu không theo được cạnh. Phiên bản 9.2.6 khớp đường dẫn build ở 180762e40.

**Biến thể BSP** có factory 1800bbbe0, ba cổng ra, hai byte +0xc0/+0xc1 khởi tạo 0. 1800fc800 và 18014fce0 dựng bộ lọc. 1800bc070 kiểm điểm và vòng ít nhất ba mẫu. Nhánh +0xc1=0, +0xc0≠0 tạo mảng Weights một thành phần. Không giả định nhánh này luôn bật. 1800badc0 tìm mẫu gần nhất trên vòng, lấy hai đoạn kề có quấn đầu cuối. Với điểm p và đoạn ab, lấy hình chiếu với t=(p−a)·(b−a)/‖b−a‖² kẹp vào [0,1]. d² là min bình phương khoảng cách của **hai đoạn đó**, không phải min toàn bộ đoạn.

- w = 1 + 10 exp(−d²/(2σ²)), σ² = 0.00250000018 float tại 180e2c4b8. Các VA 180e23040, 180e231ac cho 1 và 10. Assembly 1800bb10d đảo dấu trước exp, 1800bb126 nhân hệ số.
- 180168150 dựng xDijkstraGraphGeodesicPath. 180168910 đặt tên mảng +0x140, 180168570 lấy dữ liệu, slot 96 tại 180167720 tính chi phí nền ‖pᵢ−pⱼ‖/wⱼ² nếu cờ +0x12c bật và wⱼ² khác 0, còn lại dùng độ dài. 180168990 cộng thêm chi phí động khi nới cạnh. Do dùng đỉnh đến, chi phí có hướng. Với cạnh đơn vị và d=0, 0.05, 0.10, tính lại được 0.00826446, 0.02003263, 0.18056181 theo σ² lý tưởng.
- Ở nhánh greedy trong cùng RequestData, 1800bc070 dòng 716–768 bỏ đỉnh vừa qua, yêu cầu tích vô hướng tiến về đích dương, chọn ứng viên gần đường. Nếu kẹt, đặt lại danh sách tạm, chạy truy đường giữa hai ID và ghép ngược từ vị trí n−2 tới 0. Không gộp nhánh phục hồi với nhánh Gaussian. Cần thử vòng tự cắt, cạnh dài bằng 0 và hai lớp bề mặt sát nhau.
- 1801a4f90 gọi 18014fce0, xử lý mô hình và gọi 1801508d0 khi đối số thứ sáu khác 0. Thông báo Remesh ở cuối không chứng minh có tái chia lưới đồng đều mọi lần.

### GW và đáy mão

1800fc800 lấy scalar đầu ra ≤0 vào danh sách ID rồi dựng vtkFastMarchingGeodesicDistance qua 1800b24f0. Hàm truyền tổng hai float ở +0x88 và +0x64. Nhánh này thu hẹp bất định của F10, chưa xác định mọi nguồn của mọi caller. 1800b3000 dựng GW_GeodesicMesh, GW_Mesh lưu bảng con trỏ đỉnh +8, số đỉnh +0x10 và miền con trỏ mặt [+0x18,+0x20). 18009eaf0 và 18009e8e0 quản lý đổi kích thước. Bộ chọn riêng 18009fe10 giới hạn floor(N/10) lần thử với chỉ số floor(N·(rand mod 10000)/10000), N<10 trả null ngay. Không suy đây là cách lấy seed đáy mão.

1800b1cd0 kiểm danh sách rỗng, đặt d=0 ở +0xd0, state=1 ở +0xd8 và tự trỏ nguồn +0xe0, đưa vào hàng đợi. Nhánh ID≥N ghi lỗi rồi vẫn có truy cập theo ID trong pseudo, cần kiểm miền trước khi port. 1800b20c0 lặp 18009ff70, chuyển đỉnh lấy ra sang state 2. 1800b2a30 dùng trọng số 1 nếu mảng sai kích thước. Callback 1800b2250 ưu tiên d≥giới hạn dương, nếu giới hạn không dương thì xét danh sách đích.

18009ff70 → 18009f9f0 → 18009f7c0 cho cập nhật tam giác. Khi cần xét đỉnh phụ, 1800a0d30 trả độ dài và hai cosine, 18009f9f0 xét hai ứng viên. Theo đúng thứ tự sáu đối số (u,v,a,b,c,w), đặt Δ=v−u, A=a²+b²−2abc, B=(ac−b)Δb, C=(Δ²−w²a²(1−c²))b². Với D=B²−AC≥0 và |A|>10⁻⁹ (180e247b0), thử t=(−B−√D)/A rồi nghiệm dấu cộng nếu nghiệm đầu ngoài miền. Chấp nhận u+t khi t>Δ và ac<b(t−Δ)/t<a/c. Ngoài miền trả min(v+aw,u+bw). Giá trị khởi tạo −10⁹ ở 180e24998. Khi A gần 0 và B khác 0, assembly 18009f941–949 chia −C cho B. Đây là điểm cần kiểm riêng vì phương trình trên có hệ số tuyến tính 2B.

## 3. BSP_CAD.dll · Tương tác, chuỗi răng và hình học

| Thành phần | Dấu vết và giới hạn đã kiểm |
|---|---|
| xMeshLabelTransformWidget | 1801be530 tách Rotate, Translate, Translate Origin, Scale. Nhánh góc tính atan2 từ chuẩn và tích, chỉ vào phép chiếu chia cho mẫu khi abs(θ−π/2)≥0.01 rad, DAT 180e249e8 và 180e249a0. Đây là điều kiện tương tác. Scale phải tách khỏi transform rigid. |
| xAbutmentSelectionWidget | 1800d6290 chọn min d², lấy căn rồi bỏ chỉ số về −1 khi d>r. Nhánh khác kiểm d≤2s. 180001820 đọc r,s qua 180187c50/+0x20 và 180187c90/+0x28, đặt r/2 và số 10 ở 1812843d8. 1800d4b10 dùng atan2f và số này cộng 1 khi lấy mẫu. Chưa có căn cứ coi r là dung sai chế tác. |
| xMeshLabel | GetMeshLabelComputeContact 18003d3f0 → 1801726e0 → 180279cb0. Khi có document, ID hợp lệ và cast thành công, ghi byte +0xb3 ra tham số rồi trả thành công. Nếu lỗi không dùng byte đầu ra. Setter 18003e140 → 180176a20 tạo lệnh 18027ada0, chọn 180265d00/180265050 theo trạng thái. |
| CreateTeethChainShape | 18003b3c0 → 180170510 kiểm có chuỗi → 18024b3b0 duyệt hai dãy ID 32 bit. Lấy mesh từng label, gọi 18027eb30 với nửa đối số x (18024b621–629, 180e23048=0.5). Sau đó 1801ddb90 nhận mức giảm từ 180187d00 và tham số cuối 5.0f (180e23068, 18024b79a). Chưa gán đơn vị cho tham số cuối. |
| ConnectTeethChains | 18003b210 → 18016e340 kiểm 1801717c0. Duyệt hai cung tại +0x88 cách 0x18, lấy label theo ID. Chỉ khi số mục thu được >1 mới dựng xConnectTeeth 1800f5020. Phân biệt khởi tạo kết nối và hợp nhất lưới cuối. |
| xTeethChainWidget | 18024e0c0 xét hai cung với điều kiện khoảng cách ≤1 ở 181161588. Hai hàm ẩn 180250740/180253370 đi ngược chiều từ chỉ số +0x1f0. 180250740 có nhánh giới hạn góc ở π/2 và nhánh ở 1.3962634 rad (80°, 181161598). |
| Bullet | btGjkCollisionDescription chỉ có slot hủy 18024b300. Trong hai hàm ẩn và 1802472a0 thấy vectơ khởi tạo (0,1,0), 1000, 10³⁰f, 10⁻⁶f (180e3bf90, 18025254c, 180e3bf7c, 180e3bf74). 180106b10 và 1802472a0 → 180285070 → 180283b90 dựng btGImpactMeshShape. 180284970 biến AABB có tâm c=(lo+hi)/2, nửa chiều h=(hi−lo)/2 thành tâm Rc+t và bán kính từng trục Σⱼ abs(Rᵢⱼ)hⱼ. Hộp chồng nhau chưa chứng minh xuyên mặt. |

**Giảm mặt và song song.** 1800f9040 có các bước Boolean, Clean và Simplify, gọi 1801ddb90. Với N là số phần tử xử lý và b là phần bù số phần tử giữ ngoài nhóm, đích = round((1−clamp(r,0,1))N)+b. Khi r bằng 0 hoặc 1, hoặc đích bằng 0 hoặc N, đi nhánh 1801cd070 thay cho lambda QuadricDecimate. Không đồng nhất công thức đổi tỉ lệ này với cách chọn r sau offset của D05.

CutOffset 180149bd0 → 180144e50 fork 180144be0 và gọi 180146ac0. Fork thứ hai chỉ yêu cầu song song khi chênh chỉ số >0x20000. Callback 180146780 lấy min/max xyz trên ba đỉnh mỗi tam giác và hợp nhất trong vùng critical 181284448. Đây là ngưỡng chia việc, không phải epsilon giao tia.

## 4. BSPWorker.exe · Từ lệnh tới thuật toán

1400edf60 gọi 1400ecaf0. Đọc các phép so độ dài và hằng little-endian tại dòng 56–279, kể cả chuỗi bị compiler chia thành 8+8+4 byte. Tên không khớp đi nhánh báo lỗi.

| Job | Handler | Bằng chứng |
|---|---|---|
| BooleanUnion, BooleanDifference, BooleanIntersection | 140005e70 | Ba callback riêng, kiểm shared memory và báo lỗi thao tác. |
| BooleanChainedUnion, BooleanChainedDifference, BooleanChainedIntersection | 1400068a0 | Cần ít nhất hai mesh, báo lỗi bước đầu hoặc bước tiếp theo. Cần giữ thứ tự với phép trừ. |
| PlaneCut | 1400d9430 | Đọc qua 1400d9970, có đường báo lỗi cắt. |
| MeshCut | 14009d0a0 | 14009d8e0 đọc đầu vào, 14009ffe0 cắt polygon, dựng 1400aa130 và gọi 1400a2330. |
| HealingScanbodyAlign | 140047b00 | 140047f70 đọc đầu vào, 14004b0c0 tiền xử lý, 140049700 căn thô, 14004aa40 tinh chỉnh, 1400486a0 ghi kết quả. |

**Boolean và cắt.** Từ 14009ccc0 → 14009c400 thấy 14008be70 → 14008b9b0 dựng cinolib Octree và 140093990 phát công việc. Assembly 140093eaa nạp callback 1402622d0 trước CALL 140093ebb. Chuỗi 140094040 → 140096bf0 → 1400970e0 → 140097640 kiểm ánh xạ ID của FastTrimesh, ghi trong critical 14031d050. 140087ba0 của cinolib Triangle giải hai hệ số barycentric qua định thức Gram, trả (1−u−v,u,v). Khi định thức bằng 0, thành phần cuối là +∞. Cần từ chối kết quả không hữu hạn.

Trong MeshCut, CFaceAABBTree 1400aada0 dùng hộp [p−r,p+r] theo ba trục, gọi 1400b1910 rồi trả begin≠end. 1400aac50 mở rộng hộp bằng biên r. Đây là bước lọc ứng viên. 1400a2330 refineResultMesh tính (1.2h)² và (0.3h)² từ đối số h, chuẩn bị π/4, π/6, π/16 và cos(π/16) tại 1402cf764, 1402cf730, 1402cf828, 1402cf830, 1402cf840, 1402cf858. 1400a83d0 đăng ký thuộc tính biên, đích collapse, trọng số umbrella và chất lượng mặt. Chỉ tên thuộc tính chưa đủ để gán một quy tắc collapse.

**Đăng ký scanbody.**

1. 140049700 → 140049100 giữ mẫu có đại lượng tính qua 140046d60 nằm trong [0.6,0.95], kể cả hai đầu (1402cf7a0/7c8). 14003bbe0 là hàm con 37590 byte, 8131 dòng assembly, 1089 lệnh CALL, 43 đích. Không có pseudo. Chưa xác định ý nghĩa score, không gán là độ cong. VoxelGrid 1400547c0, 140054760 dùng cùng bước cả ba trục với hệ số 0.60000002 (1402cf7a8). 1401bf620 tính từng chiều int(span·invLeaf)+1. Tích vượt INT_MAX (1400385b0) thì cảnh báo và sao chép input.
2. 14004a140 → 140054a10 tạo SHOT. 14004e690 bỏ mô tả khi dưới 5 láng giềng, điền NaN (1400385e0 → 1402cf8e0), 14004ea10 kiểm hệ trục. pcl::KdTreeFLANN 14024b1d0 kiểm hữu hạn, truyền float(r²), cap bằng 0 hoặc vượt n thành n, biểu diễn tìm đủ bằng −1. flann::KDTreeSingleIndex 140247390 kiểm chiều truy vấn, hàng đầu ra và số cột ≥k. Việc có nhiều kiểu index không cho biết kiểu mặc định.
3. SAC prerejective tại 140049700 ghi +0x74=125000, +0x260=3 mẫu, +0x264=15, 0.85 và bình phương 0.85 (1402cf754), +0x288=0.6. 1400505c0 kiểm feature, k≥1 và fraction trong [0,1]. Không áp các số này cho ICP.
4. Registration kế thừa PCLBase. 14025a920 kiểm miền hàng/cột theo kích thước đám mây có tổ chức và sinh row·width+col. 14004aa40 biến đổi theo pose thô, 140053b00 dựng IterativeClosestPointWithNormals. Ghi đè số vòng 150 ở +0x74, ε dịch bình phương 10⁻⁹ ở +0x160, ngưỡng thay đổi MSE tương đối 10⁻⁶ ở +0x170 và khoảng tìm cặp 0.2 ở +0x178. Đối chiếu các load 14004adc6–adf4, 1402cf710/738/720 và nơi dùng 1400521b0 dòng 208–215, 275. Slot 8 dùng chung cho ICP và WithNormals. Dưới min số cặp +0x18c thì xóa cờ hội tụ +0x188. 140053380 so (trace R−1)/2 ≥ ngưỡng quay và ‖t‖² ≤ ngưỡng dịch, có bộ đếm, nhánh MSE và giới hạn vòng. Không lấy đạt giới hạn làm bằng chứng pose đúng.
5. TransformationEstimationPointToPlaneLLS 140062740 → 140067bd0 dùng J=(p×n,n), b=n·(q−p), cộng JᵀJ và Jᵀb kiểu double, pháp tuyến đích tại +0x10,+0x14,+0x18. 14004aa40 đưa ma trận kết quả và pose ban đầu vào 140055de0. Chưa kiểm thứ tự nhân qua probe chạy binary.

## 5. BlueSkyLauncher.exe · Delta so với BlueSkyPlan.exe

531 bản ghi RTTI thuộc 413 tên, 62 hàm có tên riêng (48 thân 6 byte, 13 thân 7 byte, một Create_symlink 94 byte ở 140caab3c). Đối chiếu theo descriptor để giữ các template trùng tên. CPatientTranslator::CException TD 1423ebad8 thiếu vtable. Phát hiện nghiệp vụ nằm trong các hàm ẩn gọi qua giao diện và các phương thức, vượt xa danh sách 62 tên.

- **Mẫu cắn.** 1403c00a0 kiểm có mô hình hàm, gọi 1402dfbf0 → 1402e3190 hoặc 1402e4110 → 1402e6090. Hàm sau dựng CPlanePlaneICP qua 1402e61a0, sao chép 16 phần tử ma trận vào +0x20, ghi 0.2 ở +0xb8 (14211a930), truyền 200 cho 1404e5a10. Có nhánh tính lại +0xb8 theo hộp bao, nên chưa kết luận giá trị cuối. Solver chỉ gọi bước tiếp nếu khởi tạo thành công. Đây là đường gọi xác định bằng phân tích tĩnh, chưa chạy giao diện.
- **Tạo mẫu.** 1403f01c0 → 140757760 và 140757960 (slot 3 của guides::CUndercutsRemovedModel). 14075be20 dựng CSimpleRMVolume với nghịch đảo của float +0x100. 140757960 có stage cubes, cờ +0x110 bật giảm mặt qua 140777f10 với 0.0001 và 1 (14211a850/14211aa00), +0x111 điều khiển hai lần gọi 140777c60 bao quanh bước này. +0x112 bật làm khít, 1407586f0 xử lý đỉnh khóa, chuẩn bị 3/float(+0x160) rồi gọi 140845090. Nếu trả sai thì báo lỗi Face hugger. Tách đoạn tạo mesh khỏi 140415c90 → 140416e70/1404179e0, nơi dùng thuộc tính hiển thị undercut.
- **Worker và dữ liệu.** CModelPlaneCutWidget có xử lý 140408b60 → 140408e80. 1407b5070 lập đối số boolean, 1407b4ad0 và 1407b6350 gọi 1407b7b80, đường dẫn Worker ở 1407b6e40, hai channel ở 1407b8040. Có handler lỗi riêng cho scanbody 1407ba490. 14014a6c0 → 140176460 mở catalog và database implant. 140626c20 chứa trường ID, vendor, type, đường kính, chiều dài, offset, tâm và model scanbody. 140639460, 140639cf0, 14063b690 xử lý drill stop, shaft và sequence. data::Crown 14023d130 có thuộc tính chọn mặt/đỉnh. Các trường này chưa chứng minh có bộ sinh mão tại Launcher.
- **Cấp phép và xuất.** 14016d110/14016dc00 có kiểm quyền wizard tự động. 1402145e0 → 140210050 đọc chi tiết module và tín dụng mỗi lần xuất. 14021c310 → 1406c5fd0 xử lý số lần, tín dụng và metadata. 140106940 và 14022a290 hiển thị mua hoặc tổng hợp lượt xuất. Không thấy literal ExportSTL hay BSP_CAD.dll trong 42424 thân hàm Launcher có pseudo trên 42430 meta functions. Không loại trừ liên kết động. Không đưa xử lý cấp phép vào ImplantVN.

## 6. Đối chiếu và đề nghị kiểm chéo

Gốc mã OSS là `/Users/dinhphuhuy/Desktop/implant/opensource/`. Quyết định dưới đây chỉ định hướng thử nghiệm. Không thay đổi preset, mã chạy hay cổng duyệt.

| Mảng | Đối chiếu mã thực và quyết định |
|---|---|
| Cắt vòng và geodesic | `Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py:249–259` lấy điểm world, mesh cục bộ, chọn vùng lớn và clip bằng VTK chuẩn. `DentCraft/crates/dentcraft-design/src/margin.rs:272–326` so đường có trọng số với geodesic. Thử nhánh Gaussian BSP riêng trên mesh và vòng cùng frame, kiểm ID lặp, đường không kín, sai số biên. `ivn/margin_line.py` đi theo độ cong. `ivn/crown_bottom.py:271–331` dùng Dijkstra rồi cập nhật theo tam giác. Chưa có số đo để thay bằng một trong hai thuật toán OSS. |
| Tiếp xúc | `DentCraft/crates/dentcraft-design/src/contacts.rs:62–104` lấy dấu theo normal tam giác gần nhất, dễ đổi dấu tại mép hở. `CrownBench/evaluators.py:111–159` gom cụm DBSCAN. `CrownFusion/train_ae.py:68–89` dùng Chamfer để đánh giá hình dạng. So với `ivn/crown.py:1616`, `ivn/crown_eval.py:222`, dùng GImpact cho ứng viên và kiểm độc lập độ xuyên, bề dày, dấu và cụm. Không dùng ComputeContact làm khoảng hở. |
| Mesh | `mouthtwin/scripts/build_reference_anatomy.py:40–69` giảm mặt theo 1−target/N, Taubin và giữ thành phần lớn nhất, có nguy cơ loại mảnh hợp lệ. `ivn/mesh_decimate.py:185` chọn max(4,ceil(kN)), `ivn/crown_tibase.py:493–517` có nhánh lồng nhau và kiểm kín. Giữ QC, đối chứng Worker từng bước trên cùng đầu vào, gồm cả khi lưới rời hoặc đồng phẳng. `ivn/insertion.py` kiểm bản đồ hướng lắp, chưa chứng minh tương đương tạo volume và làm khít. |
| Pose | `Dental-CBCT-Viewer/src/core/registration.ts:312–348` ICP point-to-point, trim và giữ RMS tốt nhất. `SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py:114–188` kiểm drift landmark và độ ổn định. `ivn/reg.py:1239–1338` có IRLS và Kabsch khi suy hạng, `ivn/bite.py:1552` kiểm pose cạnh tranh. Giữ các kiểm tra đó khi đo SAC/ICP và plane-plane trên cung ngắn, đối xứng, đảo pháp tuyến. |
| Catalog | `ivn/catalog.py:35–75` kiểm cấu trúc và kích thước, `ivn/nav_export.py:172–205` kiểm ma trận và implant. Dùng schema BSR để tìm trường thiếu. Không nhập nội dung catalog. |

Đã kiểm ranh giới áp dụng ở `dentistry-implant-planner/dentistry/arch.py` (nội suy vùng thiếu), `ToothSeg/toothseg/toothseg/test_set_prediction_and_eval/resize_test_set.py` (resample), `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py` (chọn node), `Dental-Segment/code/nnUNetTrainer_noMirror.py` (tắt mirror), `HierarchicalDet/hierarchialdet/test_time_augmentation.py` và `DENTEX/HierarchialDet-InitialPhase-Docker/hierarchialdet/test_time_augmentation.py` (gộp hộp IoU). Các đoạn này không cung cấp phép thay trực tiếp cho boolean hay ICP 3D.

### Probe hình học nội bộ

Chạy `ivn.crown_bottom._ks_updates` với A=(0,0,0), B=(1,0,0), C=(0.5,h,0), khoảng cách (0,0,∞). Xoay quanh z với góc 0, 0.7, 2 rad rồi tịnh tiến (4,2,0). Đáp án tại C là khoảng cách đến đoạn AB.

| h | Đáp án | Đo được ở góc 0 | Sai số tuyệt đối lớn nhất qua ba góc |
|---:|---:|---:|---:|
| √3/2 | 0.8660254037844386 | 0.8660254037844384 | 2.23×10⁻¹⁶ trở xuống |
| 0.25 | 0.25 | 0.25 | 1.12×10⁻¹⁶ trở xuống |
| 1.5 | 1.5 | 1.5 | 2.23×10⁻¹⁶ trở xuống |

Chỉ kiểm bước cập nhật cục bộ IVN. Chưa kiểm L4 đối với BSR, tốc độ tương đối, ca mẫu Slicer hay nghiệm thu lâm sàng. Phép thử tiếp theo và giới hạn từng kết luận nằm trong trường `gaps` của JSON đi kèm.

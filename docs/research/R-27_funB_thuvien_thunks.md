# R-27 — FUN phần B, lớp thư viện và thunk

Nghiên cứu tĩnh ngày 13/12/2026, ImplantVN `33e0ea9`. **Đã tìm thấy nơi tính đường kính ngoài của drill-stop** tại BP `140970a70`, bao gồm cách áp bề dày tối thiểu và điều kiện giữ chiều cao đã sửa. Trường vành của generator cần được kiểm riêng trước khi mở đường xuất. Một phát hiện khác ở `CTeethCut` là hai dãy điểm và vector có thể lệch một chỉ số khi bỏ điểm gần nhau.

[JSON đối soát](R-27_new_gaps.json) ghi sáu vấn đề, các dòng L3, phân nhóm đủ 2.188 lớp theo số dòng gốc và SHA-256. Không thay mã chạy, preset, tracker hoặc tiêu chí nghiệm thu. Chưa có kiểm chéo độc lập hay nghiệm thu lâm sàng.

## 1. Phạm vi thực tế

| Tập | Đọc bằng script | Ghi L2 | Ghi L3 | Chuyển R-25 |
|---|---:|---:|---:|---:|
| FUN phần B, 3.086 xuống 500 byte | 1.369 | 1.153 | 141 | 75 |
| Lớp thu-vien | 2.188 | 2.184 | 4 | 0 |
| Thunk | 4.807 | 4.807 | 0 | 0 |
| Tổng | 8.364 | 8.144 | 145 | 75 |

- Hai shard có 8.364 khóa duy nhất. **Dòng 1–75** của `R-27_codex2_funB.jsonl` trùng khóa với `R-25_codex4_named_and_topFUN.jsonl`. Đã đọc cả đoạn và dành quyền ghi cho R-25. Khi chốt số liệu, 75 khóa còn mang WP cũ. Chưa tính chúng vào số hoàn tất. Tập ghi không giao với R-19_partA, R-25 hay R-26. Danh sách trước khi chia `R-19_hidden_FUN_L23.jsonl` giao 484 khóa, cũng nằm trong danh sách đầu vào R-20_partB_FUN. Không khóa nào trong lô ghi mang WP R-19 hoặc R-20 trước khi ghi.
- 1.294 FUN ghi gồm BP 1.150, CAD 132, Worker 10, XNavExport 2. Script đọc thân theo thứ tự shard bằng kết nối immutable của `inspect_db.py`, phân tích điều kiện, vòng lặp, lời gọi, chuỗi và đối chiếu phép tính với assembly khi cần. L2 là bằng chứng điều khiển tĩnh được trích bằng script. Đã đọc kỹ các nhóm và nhánh nêu dưới đây. Không khẳng định đã duyệt thủ công từng dòng của mọi thân hoặc giải đủ mọi thuật toán ẩn. L3 chỉ áp dụng cho công thức hoặc cấu trúc ghi trong note. Tên hàm, dung lượng và số lệnh dấu phẩy động riêng lẻ không quyết định L3.
- Ví dụ BP có 85 thân 1.047 byte giống nhau sau chuẩn hóa VA. Chúng kiểm context rồi chia việc Ceres theo min(trunc((end−begin)/grain), 4·workers), dùng ParallelInvokeState. 68 thân 520 byte kiểm khởi tạo và chèn node danh sách có khóa. 24 thân 576 byte xử lý CStorageEntry với đường ném ngoại lệ. CAD `18013ec50` là UI có nhãn Mesh Simplify và Merge crown. Những nhãn này không chứng minh có triển khai boolean trong slot đó.
- Một lần `coverage.py mark-batch` dưới khóa của công cụ. Đọc lại 8.289 khóa theo wp, status và note sau chuẩn hóa khoảng trắng đầu cuối của `_apply_mark`. Sáu FUN đã có tag cũ dạng mở rộng được giữ dẫn chứng trước trong note. Không dùng auto-profile.

Gốc BSR `/Users/dinhphuhuy/Desktop/blue`. Tra `x/kb/RESEARCH_STANDARD.md`, `x/kb/exhaust/shards/`, `x/tech/functions.sqlite?immutable=1` qua `x/kb/exhaust/inspect_db.py`. Đối chiếu `x/tools/output/inventory/{unique_binaries,binaries,all_files}.csv`. Dùng raw_offsets trỏ `x/metadata/export/<module>/assembly.tsv` khi có, đọc byte/hằng little-endian từ section PE theo VA. Đã so 12 ký tự SHA-256 của cả bảy binary trong `01_Original_Archive-004.7z` với khóa module. BP, CAD, Worker và ba Export nằm tại `BlueSkyPlan/BlueSkyPlan4/`, SP tại `BlueSkyPlan/Launcher/Splint.exe`. `wizard.xml` có thao tác đường cong và đổi hướng nhìn, không dùng nhãn wizard để suy ra công thức. VA dưới đây ở hệ 16. Mã OSS tính từ `/Users/dinhphuhuy/Desktop/implant/opensource/`.

## 2. Ai gọi thư viện

Ghép đúng module và địa chỉ qua class_methods, meta_calls, meta_xrefs. Loại cạnh nội bộ cùng lớp. Coi caller là ứng viên ứng dụng khi hàm hoặc lớp sở hữu nó mang scope `implant` hay `chua-phan-loai` trong manifest. Scope gồm cả hàm FUN chưa định danh và một số lớp bên thứ ba. Một callsite có thể khớp nhiều vtable. Không đồng nhất số lớp với số điểm gọi hay số thuật toán BSP tùy biến.

| Tiền tố | Đích riêng | Chỉ đích chung | Chỉ xref vtable từ ứng dụng | Còn lại |
|---|---:|---:|---:|---:|
| vtk | 31 | 665 | 5 | 181 |
| OpenMesh | 2 | 54 | 27 | 146 |
| ceres | 4 | 43 | 5 | 102 |
| flann | 0 | 21 | 2 | 36 |
| pcl | 2 | 1 | 0 | 7 |
| carve | 0 | 1 | 1 | 8 |
| std | 39 | 214 | 0 | 151 |
| **Mọi tiền tố** | **85** | **1.063** | **91** | **949** |

Các dòng tiền tố là tập con. Với mỗi lớp có ít nhất một đích riêng, xếp vào cột đầu. 1.148 lớp có ít nhất một cặp callsite/đích khớp xref. Cột ba dùng địa chỉ tham chiếu vtable trong khoảng [VA, VA+body_size) của caller, có thể bỏ sót thân rời. Cột cuối gồm cả caller chưa phân loại được theo khóa, alias và lớp không có slot. Không thể kết luận thư viện không bao giờ chạy từ việc thiếu cạnh tĩnh.

Quét độc lập tên mangled và chuỗi ở slot để tìm BSP, BlueSky, implant, crown, guide generator, tooth/teeth, drill, abutment, xMesh, xVtk, dental, nerve, jaw, gingiva, mandible, maxilla, surgical. Loại nhiễu vtkBSPCuts và vtkBSPIntersections. Có 95 lớp mang tín hiệu, 91 trùng nhóm có cạnh gọi. Các dấu này gợi ý kiểm tiếp template hay lambda ứng dụng. Không có cơ sở tuyên bố nhà cung cấp sửa mã nguồn thư viện. Không có tên bắt đầu bằng Eigen, gdcm, Bullet hay bt trong shard lớp. Vẫn thấy phép ghép biến đổi trong FUN CAD `1808d0de0` có chuỗi btCompoundCompoundLeafCallback.

Đã truy 33.115 cặp module/VA có thân trong 2.182 lớp có slot. Note mỗi lớp dẫn một phương thức, kèm đích gọi nếu khác. Sáu lớp ngoại lệ không có slot được lần theo TypeDescriptor → CatchableType → hàm sao chép của PE. CAD carve::exception `180051c50`, BP/SP _com_error `141a0d510/140d91390`, charls::jpegls_error `14125ac00/1409c4510`. BP c10::ValueError `14120c6e9` nhảy qua `141b671c8` đến copy constructor c10.dll theo pe_imports. Không gán thân thư viện ngoài cho stub.

| Dấu vết tĩnh | Kết luận có thể dùng |
|---|---|
| BP bsp::nats::NavigationDataProvider `14077ada0@14077b66d → 1411b16f0` | BetterIO::STLWriter kiểm mở tệp và có nhánh báo lỗi. CAD `18017f260` là đường khác, tự tính pháp tuyến bằng tích chéo rồi chỉ chia khi chuẩn khác 0. |
| CAD `180977a90@180977b45 → 180c6d290` | Đích chung của nhiều lớp VTK. Thân riêng vtkIntersectionPolyDataFilter `180a110a0` kiểm polydata và giữ ID ô nguồn. Cạnh chung không chứng minh xCrownCollision gọi bộ lọc đó. |
| CAD `180108510@18010ba9b → 180044a50` | Gặp nhiều std callable cùng đích, kể cả lớp có xMesh và Crown trong RTTI. Không quy toàn bộ về một solver Bullet. |
| Worker `140062740@140062840 → 14006c1d0` | PCL ConstIteratorIdx giải phóng theo bit 0. Phép giải point-to-plane không nằm trong nhánh dọn bộ nhớ. |
| BP `14153c320@14153cc64 → 141522880`, SP `140df4b90` | Ceres TrustRegionMinimizer dừng khi abs(C−C′) ≤ tol·C với các trường +2d8,+2f0,+40. Plus lỗi được xem là bước chi phí vô hạn. Không suy dung sai hình học từ điều kiện dừng. |

**4.807 thunk.** Mỗi dòng có meta_functions.thunk=true. Đọc đúng 5, 6 hay 7 byte PE, giải displacement có dấu và cộng VA ngay sau lệnh. 46 E9 khớp UNCONDITIONAL_JUMP. 4.643 FF25 và 118 48FF25 khớp địa chỉ slot INDIRECTION và đích COMPUTED_JUMP. 4.011 stub không có meta_calls đi vào. Giữ số 0 và xref riêng. Không suy ra caller khi thiếu cạnh. Hai tên rỗng ở cuối shard là BP `140a4b200 → 140a4caf0` và `140a97f70 → 140a97ae0`. Bản dịch ngược thứ hai hiển thị cả vòng lặp của hàm đích. Mức L2 chỉ bao phủ lệnh nhảy. Worker `1400249d0 → 140262c5a → slot 140272b30` là ví dụ qua hai bước.

## 3. Drill-stop và đường kính ống [L3]

BP `140970a70` có 17 callsite, gồm thêm implant `14095175c` và chọn tự động `140954055`. Đặt F là trường của đối tượng và R là bản ghi 0x4e2. Offset sau chữ F/R tính theo hex. Các biểu thức dưới đây áp dụng cho số hữu hạn.

1. Mode 0 đặt F6b8 = −1 trước kiểm ID tại +c. ID −1 kết thúc sớm. Nếu `140974d90` trả giá trị âm, đặt F6b8 = −1. Ghi chiều cao tính mới từ `140970cc0` vào F6c8 khi hợp lệ.
2. Tìm w qua `140971980` trên dữ liệu +110. Ưu tiên giá trị không âm của bản ghi khớp kit tại +88, kế đến float +74 của đối tượng R4a8 khi có, cuối cùng double R518. Số 0 hợp lệ. Đường lấy chiều cao `140971570 → 140971750` dùng các trường khác (+84, +70, R510 trong nhánh tương ứng).
3. Ghi A = 2w + F54c + 2R570 vào F698. Ghi B = F550 + R578 vào F6a0. Chỉ khi (B−A)/2 < R598 mới thay F6a0 bằng A + 2R598. Hằng 0,5 ở `14279f4e0`. Như vậy đường kính ngoài D = max(B, A + 2R598). BP `140b595d0` đọc F6a0 và F6b8. [R-02](R-02_R-03_bsr_dossier.md) xác định R570 là khoảng cách và R598 là bề dày tối thiểu.
4. Mode 1 bỏ qua khối cập nhật góc và chiều cao sử dụng. Mode 0 lấy H mới. Mode 2 chỉ thay H nếu H cũ âm hoặc abs(H cũ−F6c8 cũ) < 10⁻⁵ (`14279f150`). Bằng ngưỡng thì giữ. Ghi F6c0 = F548 + H khi đi qua khối này. F6a8 lấy R588. `1401fb400` và `1401fbbc0` nhân góc với 180/π. Không nhìn số độ trong UI rồi ghi thẳng vào trường góc.
5. Với đầu vào hợp lệ, `140970cc0` dùng float32 của hiệu kết quả `140974d90` và float32(`140973210`), cộng kết quả `140971570` trong double rồi trả float. Phân biệt kết quả này với nhánh chọn driver của [R-20](R-20_blueskyplan_partB_l3.md) trên bản sao.

BP `1400970b0` nạp QSettings GuideTubeDistance g (mặc định 0,2 tại `14279f428`). Ba control lấy g+f7c, f78−f84 và fc0 của bản ghi ống. `140039070` đi chiều ngược với giá trị nhập P, lưu P−g và P−g+2h, h là DrillGuideWallThickness (2,7 tại `14279f758`). `1405df400` kiểm sai khác >0,01 (`14279f2a0`), dùng R578 khi ghi lại và giữ chênh đường kính cũ. Đây là bằng chứng nối ở nơi đọc. Không suy R578 luôn đồng bộ với QSettings.

**Quyết định.** `ivn/guide_body.py:369-383` tính hốc và kênh. `ivn/guide_window.py:317` chặn drill-stop. Giữ chặn cho tới khi xác nhận quan hệ giữa w và +400 của đúng generator. Cùng offset ở hai loại đối tượng không chứng minh cùng trường. Slicer-FSP `Modules/SurgicalGuide/SurgicalGuide.py:440-474` tam giác hóa, làm sạch và định hướng normal trước boolean. Cách này bổ sung tiền xử lý, không xác nhận công thức đường kính.

## 4. Đường vẽ và khung tọa độ [L3]

**Đường cắt răng.** BP `alg::CTeethCut 140c527e0 → 140b08cb0 → 140b09d30`. Hàm gọi tạo P và vector V từ `140b0a010`. Với n≤2, bỏ qua lọc. Với n>2, giữ cặp đầu. Duyệt i từ 1, so bình phương khoảng cách tới điểm cuối đã giữ với float32(t²). Tại `140b08e01`, t là float32(0,3) từ `14279f0f8`. Bình phương làm tròn trước khi mở rộng double. VCOMISD rồi JBE bỏ trường hợp bằng, không ép giữ điểm cuối.

Con trỏ P bắt đầu tại P₁ còn RDI vẫn trỏ V₀ sau khi chép cặp đầu. Khi nhận Pᵢ, lần append thứ hai dùng RDI trước bước tăng 24 byte cho mọi vòng. Do đó lấy Vᵢ₋₁. `140b09180` biến đổi hai mảng riêng. Hệ quả trên bề mặt phụ thuộc cách diễn giải vector theo đỉnh hoặc đoạn. Cần kiểm quy ước này trước khi kết luận lỗi. DentCraft `crates/dentcraft-design/src/margin_smooth.rs:91-120` lấy mẫu lại rồi tách hình chiếu lên trục và thành phần ngang từ cùng chỉ số. `ivn/margin_line.py:1417` liệt kê lấy mẫu lại trong phần còn thiếu. Với dữ liệu ghép theo đỉnh, dùng một dãy chỉ số cho cả hai.

**Đường máng.** `osg::CGuideCurveVisualizer 140b16c00 → 140b17780 → 140b19db0` so hai cách hiểu tọa độ. Vòng đầu truy vấn trực tiếp, vòng sau dùng ma trận nghịch đảo của phép ghép có tịnh tiến −½ kích thước. `1403fc740 → 1403f13d0` cập nhật bình phương khoảng cách nhỏ nhất tại +1c. Chỉ cộng hit hợp lệ nhưng chia tổng cho toàn bộ số bản ghi 36 byte. Rỗng trả 0. Cả hai trung bình >25 trả 1. Còn lại trả 2 khi sau nhỏ hơn trước, nếu hòa trả 0. Caller xử lý riêng mã 1 và áp ma trận ở mã 2. Đây là phân nhánh hiển thị.

BP `140b25240` cần 2 hoặc 3 điểm theo cờ +28h. Nếu bước h dương thì n = ceil(L/h), nếu không giữ số lượng cũ. Khi n>0, lấy kL/n với k từ 0 đến n−1. Slicer-FSP `SurgicalGuide.py:240-276` lấy đường world và mesh từ model. `ivn/guide_pipeline.py:90-115` kiểm tọa độ hữu hạn, loại đầu cuối trùng chính xác và tạo frame cứng. Giữ chuyển frame tường minh, tránh tự đổi theo điểm số có mẫu thiếu.

## 5. Ma trận, lưới và thể tích [L3]

### Khóa và ôm bề mặt

BP `140262c90` có chuỗi Fabricating undercut model. Nhánh `140b297d0` gọi lần lượt lọc 0,5, smoothing với λ=0,35+0,0333r, giảm lưới 0,75 rồi `140b2a4c0`. Hằng tại `14279f160, 14279f488, 14279f310, 14279f1e0`. Kiểu callback là guide::CShoeTreeGenerator. Nhánh thất bại ôm mặt có thông báo Face hugger failed. Trình tự khác nhau giữa các generator cần được giữ riêng.

- `140b2a4c0` gọi `140b2a7a0` trước khi bật cờ bản ghi 78c+28h, đặt R=3/r với r ở +138h. Truyền tiếp 0,2R và 1,03672552 vào `140bbe0d0`, kèm cờ float[1c] > FLT_MIN.
- `140b2a7a0` khởi tạo trường −1. Đỉnh có bit 0x02 được ghi 0 và đếm. Với các đỉnh còn lại khi cờ đầu vào bật, assembly trước CALL `140b107d0` cho thấy ba đối số trên stack là s ở +18h, s+R và 0,3. Đếm khi kết quả ≥0. Log là 100·count/n.
- `140b107d0` chuẩn hóa từng normal quanh đỉnh. Đặt z là trung bình trị tuyệt đối thành phần thứ ba và p là tỷ lệ có trị tuyệt đối này <0,01. Vòng rỗng trả 0. Nếu p<0,3 hoặc không có hit, trả −FLT_MAX. Với hit, trọng số là (s+R−q)·max(0.1, z)·(1−p+0,3)/R, trong đó max lấy số lớn hơn giữa 0,1 và z. Hằng tại `14279eff0, 14279f098, 14279ffc0`. q ở vị trí stack +5c tương ứng kết quả +1c của `1403f1340` tại +40. Helper khởi tạo bằng nextafter của bình phương bán kính, rồi gọi tìm kiếm ở §4. Vì vậy q là d². Không tự thêm căn để khớp thứ nguyên. Chưa có bằng chứng s và R cùng đơn vị với q.
- CAD `1802611d0` là xUndercutWidget. Dựng hai đầu C±Lu/2 khi có nguồn, tính D bằng khoảng cách hai đầu, lưu D, 0,6D và 0,075D tại +120h, +128h, +130h. Hằng `180e23048, 180e23218, 180e247c0`. Đây là tỷ lệ widget.

`ivn/guide_hug.py:103-110,279-309` dùng R=max(1,5/r, 0,45·thickness) và mặt nạ khóa. Giữ preset này cho K18. `dentistry-implant-planner/worker/meshes.py:68-88` luân phiên bước Laplacian trên adjacency chuẩn hóa, không có trọng số ShoeTree.

### Quadric và va chạm

OpenMesh ModQuadricT ở BP `14011ab70` và SP `14038ba70` tích lũy 10 double đối xứng mỗi đỉnh, stride 80 byte. Với chuẩn tích chéo l > FLT_MIN, chia pháp tuyến cho l, nhân trọng số l/2, lấy mặt phẳng π=(n,−n·P). Đóng góp Aππᵀ với A=l/2. Không gán nhánh chuẩn hóa cho l bằng ngưỡng. BP `14148a7f0` và SP `14038e400` tính E=vᵀ(Qa+Qb)v cho v=(x,y,z,1), nhân đôi các tích ngoài đường chéo. VCMPLTSD và VBLENDVPD ở BP chọn E khi E < giới hạn +20h, còn lại −1. Hằng BP `14279efb0,14279f4e0,14279fe78` và SP `1418835f0,141883898,141883d38`.

Nếu mọi chiều dài nhân k, E có trọng số diện tích nhân k⁴. `ivn/mesh_decimate.py:6-12,60-86` dùng trọng số 1 nên chi phí nhân k². DentCraft `crates/dentcraft-mesh/src/decimate.rs:1-45` theo dõi điểm chứng ở đỉnh, trung điểm cạnh và tâm tam giác, có khóa biên. Giữ giới hạn mm và kiểm sau giảm mặt. Không lấy căn trực tiếp chi phí có trọng số diện tích để đặt ngưỡng mm.

CAD `18017f260`, `ivn/mesh_io.py:803-809` và DentCraft `crates/dentcraft-io/src/stl.rs:119-134` cùng tính normal từ tam giác, có đường xử lý chuẩn 0. `dentistry-implant-planner/worker/meshes.py:161-169` dùng mẫu số tối thiểu 10⁻¹². Với tiếp xúc, DentCraft `crates/dentcraft-design/src/contacts.rs:62-79` cho dấu theo normal mặt gần nhất và trả NaN khi không có hit. `ivn/crown.py:1706-1748` kiểm lại chiều mặt và thành trong. Giữ các kiểm tra đó. Cạnh đến callable ở §2 không chứng minh đã giải mã Cut/Merge hay cách tính dấu.

### Lấy mẫu và ICP

- BP `140b8a2c0/140b8a840` từ `140b832b0` tính hiệu hai mặt đối diện theo trục chỉ số thứ nhất và thứ ba. Mỗi mặt dùng trọng số tích ngoài (1,2,1) với chính nó, chia 16. Hằng float 4 và 1/16 ở `14279fa98,14279f084`. Độ dốc tuyến tính a cho 2a. Muốn diễn giải thành đạo hàm vật lý còn cần bước trục.
- BP `140dcd4a0` nội suy int16 theo nửa ô, tích trọng số ba trục. Chỉ cộng góc trong phạm vi, không chuẩn hóa lại, ép int rồi short nếu số góc hợp lệ >0. `ivn/geom/geometry.py:752-783` kẹp tọa độ và nội suy mask bool. `dentistry-implant-planner/worker/smooth.py:36-54` kiểm số chiều spacing trước Gaussian. Giữ riêng quy ước biên từng kiểu dữ liệu.
- Worker `140053b00` tạo DefaultConvergenceCriteria cho ICPWithNormals. Trường +38h, +40h, +48h, +50h lần lượt nhận 0,99999, (0,0003)², 10⁻⁵, 10⁻¹². Kiểm cast sang SymmetricPointToPlaneLLS. Hằng double tại `1402cf748`. `140056fd0` chuẩn hóa hai bộ ba và chặn dot trong [−1,1]. SlicerAutomatedDentalTools `AREG_IOSCBCT/AREG_IOSCBCT.py:627-673` lọc theo khoảng cách và đồng thuận normal với tùy chọn đảo dấu. `ivn/reg.py:1247-1279` chuyển về Kabsch khi thiếu hạng, bước quay hoặc tịnh tiến quá lớn. Giữ kiểm hạng. Các hằng khởi tạo không chứng minh cấu hình cuối của caller.

## 6. Kiểm tra số học

Tái hiện công thức độc lập bằng Python, chưa chạy binary BSR. Các số là đầu vào tổng hợp. Chưa chạy Slicer, ca mẫu hoặc full pytest trong WP chỉ sửa tài liệu.

| Kiểm tra | Đáp án giải tích | Kết quả tính |
|---|---|---|
| A=5, R598=2,25, B lần lượt 8 / 9,5 / 10 | D tối thiểu 9,5 | 9,5 / 9,5 / 10 |
| P=(0, 0.30, 0.31, 0.62) trên một trục, sáu tổ hợp trục và tịnh tiến | t² float32=0,09000000357627869, giữ 0/2/3 | P 0/2/3, V 0/1/2 cả sáu |
| P=(0, 0.5, 1) | Giữ mọi điểm | P 0/1/2, V 0/0/1 |
| Hai điểm cách 0,1 | Bỏ qua lọc | P và V đều 0/1 |
| Điểm số trước/sau 25/25, 26/26, 26/25, rỗng | Mã 0/1/2/0 | 0/1/2/0 |
| Trước có d²=32 và một miss, sau 26 và 26 | 16 so với 26 | Mã 0 |
| s=0, R=1, p=0,5, z=0,2, q=0,5 / 1 / 2 | Đổi dấu tại q=1 | 0,08 / 0 / −0,16 |
| Sai phân trục x trên hằng và trên 3x+2y+z | 0 và 6 | 0 và 6 |

Không thay G1–G3. Không suy ngưỡng lâm sàng hoặc lợi thế tốc độ từ kiểm tra tĩnh.

## 7. Script kiểm chéo chỉ đọc

Chạy bằng Python từ thư mục gốc worktree trên máy có BSR. Script xác thực shard, các note đã ghi và giao của hai bảng cạnh. Nếu scope manifest đổi sau thời điểm này, cần so với mốc ghi trước khi kết luận sai lệch.

```python
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json, sqlite3, sys

root = Path.home() / "Desktop/blue/x/kb"
sys.path.insert(0, str(root / "exhaust"))
from inspect_db import DB_URI

db = sqlite3.connect(DB_URI, uri=True)
audit = json.loads(Path("docs/research/R-27_new_gaps.json").read_text(encoding="utf-8"))
manifest = json.loads((root / "coverage_manifest.json").read_text(encoding="utf-8"))
entries = {**manifest["classes"], **manifest["functions"]}
coverage = audit["coverage"]
def read_shard(name):
    raw = (root / "exhaust/shards" / name).read_bytes()
    assert sha256(raw).hexdigest() == coverage["shards_sha256"][name]
    return [json.loads(line)["key"] for line in raw.splitlines()]

fun = read_shard("R-27_codex2_funB.jsonl")
lib = read_shard("R-27_thuvien_and_thunks.jsonl")
for kind, keys in [("funB", fun[75:]), ("classes", lib[:2188]), ("thunks", lib[2188:])]:
    digest = sha256()
    for key in keys:
        item = entries[key]
        assert item["wp"] == "R-27"
        digest.update(f"{key}\t{item['status']}\t{item['note']}\n".encode())
    assert digest.hexdigest() == coverage[kind]["marked_digest"]

app = {"implant", "chua-phan-loai"}
counts, jumps = Counter(), Counter()
for mod in audit["modules"]:
    prefix = mod + "!"
    classes = {k[len(prefix):] for k in lib[:2188] if k.startswith(prefix)}
    thunks = {k[len(prefix):] for k in lib[2188:] if k.startswith(prefix)}
    owners, targets = defaultdict(set), defaultdict(set)
    for name, va in db.execute("SELECT class_name,function_address FROM class_methods WHERE module=?", (mod,)):
        owners[va].add(name)
        if name in classes:
            targets[va].add(name)
    def application(va):
        return any(entries.get(prefix + n, {}).get("scope") in app
                   for n in [va, *owners.get(va, ())])
    links = defaultdict(set)
    for src, dst, site in db.execute("SELECT caller,callee,callsite FROM meta_calls WHERE module=?", (mod,)):
        if dst in targets and application(src):
            links[site, dst].update(targets[dst] - owners.get(src, set()))
    direct, unique = set(), set()
    for src, dst, op in db.execute("SELECT [from],[to],type FROM meta_xrefs WHERE module=?", (mod,)):
        if (src, dst) in links:
            direct.update(links[src, dst])
            if len(owners[dst]) == 1:
                unique.update(links[src, dst])
        if src in thunks and op in {"COMPUTED_JUMP", "UNCONDITIONAL_JUMP"}:
            jumps[op] += 1
    counts.update(unique=len(unique), shared=len(direct - unique))
assert counts == {"unique": 85, "shared": 1063}
assert jumps == {"COMPUTED_JUMP": 4761, "UNCONDITIONAL_JUMP": 46}
print(counts, jumps)
```

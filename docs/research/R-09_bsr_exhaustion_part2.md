# R-09 · Đối chiếu BSR và mã nguồn mở, phần 2

Ngày 12/12/2026 · nhánh `team/R-09` · nghiên cứu tĩnh L3 cho năm mục. Các địa chỉ là VA của bản Windows x64. Bảng tracker ghi **đích đề nghị** trong `ported_to`. Chưa chuyển mã, đo tốc độ, chạy Slicer hoặc kiểm định lâm sàng trong WP này.

Ba kết luận thay đổi cách đọc ma trận chuyển giao B06, B11, C06, D07–D08 và tracker hiện tại.

- `PartitionedMatrixView` thuộc Ceres. Hàm dựng các cửa sổ nằm ở BSP!0x140638850.
- BSP!0x1402f74e0 tạo nhãn và hướng dẫn công cụ. Hai nhánh vá theo răng cùng đi tới BSP!0x140302f90.
- Scanbody có bảng 13 cặp nhưng vòng lặp chấm điểm duyệt tối đa 3 × 5 tổ hợp. Biến mà log gọi là HD thực chất lấy **trung bình** khoảng cách tìm được.

## Cách kiểm tra lại

Gốc BSR là `/Users/dinhphuhuy/Desktop/blue`. Gốc OSS là `/Users/dinhphuhuy/Desktop/implant/opensource/`. Ma trận tham chiếu nằm ở `~/Desktop/implant/parity_audit/ALGORITHM_TRANSFER_MATRIX.csv`. Đường dẫn mã ImplantVN tính từ gốc worktree.

1. Mở `x/tech/functions.sqlite` ở chế độ immutable. Tra `functions` theo module và filename dạng VA chữ thường + `.c`. Dùng `functions_fts` tìm thông báo và tên kiểu, đối chiếu `class_methods`, `meta_functions`, `meta_calls`, `meta_symbols`, `meta_xrefs`. Với lời gọi ảo, tra slot trước khi kết luận từ đồ thị gọi trực tiếp. Lấy assembly theo `raw_offsets` trong `x/metadata/export/<module>/assembly.tsv`.
2. Đọc `x/tools/output/BlueSkyPlan_Anatomy/report.json` và `snippets/texts/BlueSkyPlan4_ChangeLog.txt` cùng thư mục. Lịch sử có sửa lỗi multiframe, hiển thị scanbody trên lát cong, đóng lỗ và thêm airway. Đây là chỉ dẫn tìm kiếm. Các thư mục assembly/callgraphs của output trống, bằng chứng lệnh lấy từ export ở bước 1.
3. Trích tạm từ `01_Original_Archive-004.7z`, nhánh `BlueSkyPlan/BlueSkyPlan4/`. BSP = `BlueSkyPlan.exe` (49.035.448 byte, SHA-256 bắt đầu `7427c8405226`), CAD = `BSP_CAD.dll` (20.119.224 byte, `0a36e0cd3bac`). Kích thước khớp report, tiền tố hash khớp module. Đọc hằng số little-endian trong PE bằng offset tệp của section cộng (VA − ImageBase − RVA section). Hai XML trùng từng byte với `snippets/texts/BlueSkyPlan4_wizard.xml` và `BlueSkyPlan4_CNNRuntime_models_models.xml`. Chỉ xét cấu trúc gói catalog trong bộ nhớ. Không giữ bản trích trong repo.

Đối chiếu `x/kb/coverage_manifest.json` theo khóa (module, tên lớp), bỏ scope backlog. Tổng theo mảng có giao nhau. Đếm lại các hàm ảo duy nhất theo (module, VA) cho segmentation được 1.963 hàm trên 337 vtable của 214 lớp, mesh có 1.200 hàm trên 170 vtable của 131 lớp, planning có 1.187 hàm trên 184 vtable của 112 lớp và bite có 410 hàm trên 46 vtable của 20 lớp. Đã rà danh sách top40 của từng mảng. Xếp hạng nhiều hàm ảo ưu tiên lớp đồ họa, do đó cần truy tiếp hàm ngoài vtable như các worker OpenMP. Mức L3 áp dụng cho các đường xử lý dưới đây, không hàm ý mọi hàm của mọi lớp đều được dịch lại.

## 1. BSR-SLICE-DICOM

### Nạp DICOM và phân nhánh giải nén

- BSP!0x140783ea0 (`MainWindow::openAnyDICOM`, 1.101 dòng) xử lý đường dẫn, thư mục/DICOMdir, ZIP, số frame, quét với tiến trình rồi chọn dataset. Điểm vào gọi 0x140d5cd90 → 0x141218ed0 → 0x14121dc20 (ImageReader). Cụm 0x140efb530/0x140efaef0/0x140efb410 thu thập dữ liệu, 0x140ef87f0 và 0x140ef8480 đi qua danh sách. Danh sách rỗng có lỗi riêng. Sau chọn, kết quả gọi ảo nạp bằng 0 báo lỗi, bằng 2 cảnh báo giới hạn bộ nhớ GPU cho 3D.
- `data::CDicomLoaderGDCM` slot 11 và 12 tại 0x140f07c00/0x140f07c80 đi tới 0x140efd060/0x140efcb70. Nhánh sau kiểm tra khả năng đọc qua 0x140f038e0 (`DicomSliceLoaderGDCM.cpp`), đọc kích thước các chiều, tính cỡ đệm. 0x141219610 từ chối độ dài cần bằng 0 hoặc đệm nhỏ hơn yêu cầu, seek về dữ liệu rồi thử lần lượt đến khi thành công. Đối chiếu constructor codec trong từng nhánh.

| Đường | Hàm thử BSP | Hàm nhận diện codec |
|---|---|---|
| RAW | 0x141219ec0 | 0x141243630 |
| RLE | 0x14121a340 | 0x141243fa0 |
| JPEG | 0x141219980 | 0x14124a4a0 |
| JPEG-LS | 0x141219c20 | 0x14124cf60 |
| JPEG 2000 | 0x1412196e0 | 0x141246ca0 |

0x140f08570 thuộc `CDicomSerieSaverGDCM`. Sự có mặt của codec trong nhánh ghi không chứng minh nạp thành công. `ivn/geom/dicom_io.py:384–414` dùng `pixel_array`, báo Transfer Syntax UID và gợi ý codec, kiểm shape và kiểu nguyên. **R-04** nên kiểm đường đọc nén trong runtime đích, so pixel, thứ tự frame, affine, spacing và rescale với bản không nén tương ứng. Thiếu codec, frame hỏng hoặc hình học không nhất quán phải trả lỗi rõ ràng. Không coi cảnh báo GPU là lỗi giải mã pixel.

### Khung implant, lát cong và thao tác

Có 209 lớp dicom_volume, 56 coordinate và 499 visualization. Đường cập nhật `data::CImplantSlice` slot 3 tại BSP!0x140de60a0 dựng khung qua 0x140de6140, chỉ gọi lấy mẫu 0x140de74f0 khi dựng được.

1. 0x140de6140 đọc tịnh tiến từ ma trận implant, chuẩn hóa trục và giữ hướng trước. Khi đổi pose, lấy quaternion quay tương đối từ hướng cũ và mới để chuyển các vector đang dùng. Nhánh theo cung tìm tham số gần điểm qua 0x140aa6110, dùng tích có hướng tiếp tuyến với trục, có nhánh riêng khi trị tuyệt đối tích vô hướng bằng 1. Nhánh khác dùng hướng đã lưu. Cặp hướng gốc ở +0x1cc và +0x1e4 được chuẩn hóa, sao sang +0x1c0 và +0x1d8. Góc điều khiển tại +0x1a8 nhân π (0x14279f780) trước khi quay. Có nhánh giữ hướng lên theo Z, đảo dấu để cố định chiều hiển thị và lập hướng còn lại bằng tích có hướng. Không dùng phép so bằng 1 làm kiểm tra gần song song trong ImplantVN.
2. Với spacing S theo ba chiều và hướng vật lý d, 0x140de74f0 dùng bước chỉ số `q = unit(d / S)` theo từng thành phần, bước vật lý `h = ‖q ⊙ S‖`. Dừng nếu h bằng 0. Đổi tâm theo tỷ lệ từng chiều rồi trừ 0,5 (0x14279f4e0), dịch chỉ số ảnh quanh `(N−1)/2` cho từng trục. Worker 0x141a394f0 gọi 0x1404d99b0 nội suy ba tuyến tính, 0x141a39800 có kiểm tra biên riêng. Các bước ở đây thuộc hệ lưới nội bộ BSP.
3. `CCurvedPlaneImplantVisualizer` slot 10 tại 0x140d128d0 đổi trạng thái hiển thị. Slot 78 tại 0x140e79810 dùng 0x140de3f20/0x140de42c0 để đặt ma trận, slot 84 tại 0x140e7a920 gọi 0x140de49e0 theo chiều ngược. Với điểm P có hình chiếu C tại tham số t, trục dọc cung là chiều dài tới t (0x140a89170, đối số 64 trong đoạn). Ngoài đoạn dùng khoảng cách âm trước đầu hoặc tổng chiều dài cộng phần vượt cuối, lấy hướng ở 0,01 hoặc 0,995 (0x14279f2a0/0x14279f5f8). Pháp tuyến phẳng `n = unit((Ty,−Tx,0))` từ tiếp tuyến T. Độ lệch ngang là độ dài phần XY của P−C, âm khi tích với n âm. Phép biến đổi dùng tịnh tiến về tâm, quaternion đưa n về hướng −Y và quay thêm π/2 quanh −X rồi đặt lại theo chiều dài, cao độ và độ lệch. Chỉ dùng kết quả trải cong để hiển thị.
4. `CImplantSliceModelDraggerHolder` 0x140557f90 ghép tay nắm, gán parent và mặt phẳng. `CImplantPlaneRotationDragger` slot 90 tại 0x140ed45e0 lấy nghịch đảo ma trận cha, tách quay, dựng lại từ identity, kết hợp ma trận cục bộ rồi biến đổi plane cho projector. Cùng mẫu ở 0x140ed3f00 (dịch), 0x1405555e0/0x140555ab0 (xoay/dịch model trên lát). `CModelCutVisualizerForSlice` có sáu biến thể slot 75, ví dụ 0x140653100 dựng lại mảng đỉnh đường cắt, đánh dấu dirty cả bounds và cập nhật matrix. Không suy ngược pose từ contour.
5. `PartitionedMatrixView<...>` có 249 phương thức ảo gộp theo tên mẫu, mangled chứa `internal@ceres`. BSP!0x140638850 (`maincreate.cpp`) dựng 3D và các cảnh XY/XZ/YZ qua 0x140cb5710/0x140cb6640/0x140cb7680, giữ tham chiếu tại +0x458/+0x460/+0x468, còn tạo Curved và Implant. Bốn cảnh là một tập hiển thị, không có bằng chứng bắt buộc luôn chia 2×2.

**Đích A10-02/A11-17/A11-23.** Giữ `slicer/ImplantVN/ImplantVNLib/logic/reslice.py:87–197`. Với a là trục đơn vị, u là hướng ngoài–trong đã chiếu vuông góc a, v = a × u, tâm = platform + depth·a, ba hệ cột BL, MD, axial là (u,−a,v), (v,−a,−u), (u,v,a). Khi thiếu hướng hoặc chuẩn hình chiếu < 10⁻⁶, báo dùng hướng dự phòng. Đồng bộ từ cùng pose vào 3D và ba node, kiểm rigid và chỉ đổi LPS/RAS qua `ivn.frames`. Tránh vòng callback khi kéo.

So với `Slicer-FSP` e016978, `Modules/VirtualProsth/VirtualProsth.py:574–645` dùng NTP, hướng up dự phòng và RotateWXYZ. `Modules/DentImplImaging/DentImplImaging.py:812–845` lấy sai phân một phía ở đầu mút, hai phía ở giữa, rồi chuẩn hóa tích chéo. Cần chặn điểm trùng và tiếp tuyến song song hướng phụ. `Dental-CBCT-Viewer/src/core/cprEngine.ts:85–140` 3251032 chia đều cung, lấy mẫu theo pháp tuyến, slab với bước danh nghĩa 1 mm, MIP hoặc trung bình. Phép trừ origin rồi chia spacing ở đây cần thay bằng affine nghịch đảo với volume xiên.

## 2. BSR-WIZARD-BITE-CATALOG

### Đồ thị thao tác

Đọc hết `wizard.xml` bằng cây XML. Có 8 wizard, 85 định nghĩa bước, 85 init, 49 reset, 53 end, 30 ui, 36 button, 15 xbutton, 8 customop và 1.478 action. Có 1.400 action trong wizard và 78 trong customop. 85 là tổng các nhánh, không phải số lần bấm Next.

| Nhánh theo thứ tự XML | Bước | Action | Đường đi |
|---|---:|---:|---|
| Mẫu STL | 13 | 295 | Thần kinh nếu cần → nhập STL khi thiếu mẫu hợp lệ → A → G |
| Mẫu CT | 15 | 224 | Thần kinh → CT → ngưỡng bề mặt → dựng mẫu → A → G |
| Dấu CT | 16 | 243 | Thần kinh → CT → ngưỡng → dựng dấu → đảo và kiểm → A → G |
| Dấu CT có marker | 10 | 185 | Thần kinh → CT → căn dấu → đảo và kiểm → G |
| Nhập dấu | 11 | 150 | Thư mục → ngưỡng → dựng dấu → đảo → lựa chọn bỏ qua căn → A nếu cần → kết thúc |
| Nhập mẫu DICOM | 10 | 136 | Thư mục → ngưỡng → dựng mẫu → lựa chọn bỏ qua căn → A nếu cần → kết thúc |
| Nhập dấu có marker | 4 | 70 | Thư mục → căn → đảo và kiểm → kết thúc |
| Nhập mặt | 6 | 97 | Mẫu có texture → marker → căn → đường cong → cắt → kết thúc |

- **A** gồm tự căn và hai cặp căn/xác nhận có điều kiện đối nhau theo `usePointsBasedModelAlignment`. Nhánh phủ định có kiểm `hasAlignmentPoints@CModelAlignmentWidget`. `if` quyết định có vào bước, `condition` quyết định có thể đi tiếp. Không gộp hai cặp thành hai lần căn liên tiếp.
- **G** gồm đặt mão → chỉnh trụ → vẽ đường bao → tạo và xem lại máng → lưu máng/ca/báo cáo → đặt linh kiện và kết thúc. STL cho phép qua bước mão với `hasImplantOrNoMissingTeeth`, ba nhánh CT dùng `hasImplant`. Kiểm đường bao đóng, máng và điều kiện xuất STL rồi mới lưu. Cho phép bỏ qua bước thần kinh trong wizard BSP không cấp quyền bỏ qua dữ liệu bắt buộc của Decision Engine.
- `sgbeginop` lưu workspace, toolbar, panel, chế độ VR và dataset. `sgendop` khôi phục hướng implant, khóa, workspace, thanh công cụ, panel và chế độ chuột. Các thao tác lặp gồm khôi phục mẫu căn, xóa máng, hoàn lại ngưỡng và đổi dữ liệu chính/phụ. Với ImplantVN, việc quay lui đổi pose hoặc mẫu cần vô hiệu kết quả phụ thuộc và lưu lịch sử trước khi dựng lại.

### Danh mục model

Đã duyệt 10 task và 29 model của `CNNRuntime/models/models.xml`. Mỗi task có taskid, tên hiển thị, mô tả, nhóm giải phẫu. Mỗi model có id, tên, mô tả, filename. Có hai phần tử clearmltask. Quan hệ này không mô tả đầy đủ chuẩn hóa đầu vào hay trọng số.

| Nhóm | Số model | Phân biệt chức năng |
|---|---:|---|
| Thần kinh | 4 | axial, frontal, thể tích, 2D |
| Răng CT | 3 | tương tác 3D, phát hiện tự động 3D, biến thể có implant |
| Hàm CT | 11 | hàm trên, dưới, đường thở × (2D, lateral, interpolation) và hai local cho hàm |
| Sinh mão | 3 | hai cấu hình giai đoạn một, trong đó có đối hàm, và giai đoạn hai |
| Click, landmark chỉnh nha, phân răng STL | 1 + 1 + 1 | ba task riêng |
| Định hướng và phân loại STL | 2 | thô rồi tinh kèm phân loại |
| Perfect smile, đặt implant | 2 + 1 | hai biến thể smile và một model placement |

### Schema và bộ khoan

Kiểm đủ **13 gói** theo phạm vi implant gồm `catalog/catalog_8_10.bsc` và 12 tệp `catalog/implants/catalog_*.bsc`. Gói lõi có hai thành phần SQL, trong đó một định nghĩa DDL, cùng XML tương thích. Đã đối chiếu tên bảng DDL trong hai luồng SQL, chỉ đọc schema. Trong 12 gói bổ sung chỉ thấy thành phần CTM và hash. Các thư mục brackets, buttons, teeth ngoài tập này. BSP!0x140fe8210 kiểm mount PhysFS và phiên bản, 0x140fec610 khởi tạo, 0x140ffa430 xét gói tương thích, 0x1407aea30 tải kit dùng lần trước.

| Cấu trúc 24 bảng | Quan hệ và ràng buộc cần giữ |
|---|---|
| vendors, version, types, platforms | Tách nhà cung cấp, phiên bản, loại và platform |
| implants, implant_guides, analog_holes, implant_types, implant_platforms | Khóa trụ nối thông số dẫn hướng và lỗ analog. Hai đường kính đầu khác nhau. Loại và platform qua bảng nối |
| abutments, abutment_types, abutment_platforms, compatible_abutments | Góc, hình học, cờ Ti-base/multiunit, liên kết loại và platform, cặp trụ–abutment cụ thể |
| kits, implant_kits, metal_cylinders | Duy nhất theo trụ + tên kit, kèm cylinder, offset, cảnh báo và kiểu. Phân biệt chiều cao/rộng lip với đường kính trong/ngoài |
| drill_sequences, drills, handles, drill_stops, drill_shafts | Duy nhất theo trụ + kit + số chuỗi + thứ tự. Mỗi bước tham chiếu mũi, tay cầm, chặn và trục |
| pins, scanbody_types, scanbodies | Pin liên kết cylinder/mũi riêng. Scanbody có kiểu, offset, tâm, kích thước và tham chiếu model |

Từ cây XML `supportedKits → implantSystem → drillKit` và DDL, quy trình đề nghị là lọc theo hệ, kiểm cặp trụ–kit, hiện cảnh báo, chọn cylinder và chuỗi, sắp theo ord **trong** sequence_no rồi kiểm các tham chiếu trước khi xuất. Kit gần nhất chỉ là gợi ý. Không ghép mọi chuỗi thành một, không suy bộ khoan từ đường kính. `ivn/catalog.py:35–70` hiện có manufacturer/model/ref/diameter_mm/length_mm/kind/platform. Đích A5-02 và K3 (`ivn/guide.py`) cần quan hệ phiên bản và tương thích từ nguồn được phép, từ chối khóa trùng hoặc thiếu. Không nhập gói BSR, giá trị linh kiện hay tài sản gốc.

### Mặt phẳng cắn và bite

- BSP!0x140c00b30 tạo `COcclusalPlaneDragger` qua 0x140e35510. Composite chứa 0x140e35b10 với tay dịch và xoay có hướng. Hai liên kết tới 0x140c020e0 ghi ma trận 16 số tại +0xc0 rồi thông báo storage với cờ 0x10. Đây là chỉnh mặt phẳng, tách khỏi ước lượng tương quan hai hàm.
- `CBuccalBiteAddDialog` 0x14015e590/0x14015f260 cho chọn hoặc nhập scan, kiểu centric, protrusive, mediotrusive, laterotrusive và tùy chọn trái/phải. Qt metacall 0x14003dbc0 → 0x14003d770 có 7 slot nội bộ. `CBuccalBiteRegistrationWidget` 0x14003f690 → 0x14003dd60 có 52 mục. 0x140171be0 kiểm trạng thái chỉnh nha, 0x14016dc30 đọc selection và cờ dual, 0x14016d790 → 0x140a196a0 tính lại.
- Nhánh đơn 0x140a135b0 gọi giảm lưới 0x140111120 với tham số 500.000 cho ba đầu vào. Nhánh đôi 0x140a14b80 dùng 500.000 cho hai mẫu và 250.000 cho mỗi scan phụ. Đây là đối số của nhánh giảm lưới, không phải số điểm khớp tối thiểu. Cả hai dùng 0x140d892c0 (có CFlannTree qua 0x140a28690), lấy đỉnh có callback tiến độ 0x140d8f2e0, khớp qua 0x140a1d9e0 → 0x140d89850 (hai tập vào, tạo và tinh chỉnh tương ứng, trả transform). Nhánh đôi còn có bước khớp sau khi kết hợp. Thông báo storage sau tính toán, có các đường dọn dữ liệu khi hủy.
- Đích A3-05/K13. `ivn/bite.py` dùng FPS, đề xuất PPF, ICP point-to-plane rồi tam giác, dò pose cạnh tranh, phản chiếu, tỷ lệ và kiểm cắn. Nếu B→U và B→L cùng xuất phát từ scan bite B, dùng `T(L→U) = T(B→U) · inverse(T(B→L))`. Với hai scan riêng phải kiểm tính nhất quán từng bên trước khi hợp nhất. Giữ gate mơ hồ và scale. `SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py:1240–1295` ceebe4e kiểm fitness theo hàm và kiểm độc lập sau ICP. `ASO_IOS/ASO_IOS_utils/icp.py:121–145` cùng repo dùng VTK rigid, khởi tạo centroid, tối đa 100 vòng. Một ma trận hội tụ chưa đủ xác nhận đúng bên.

## 3. BSR-SEG-AIRWAY

Đọc toàn bộ BSP!0x140835920 đến return cuối (mục ghi 1.402 dòng, bản SQLite có 51.412 ký tự, 1.400 dòng theo splitlines). Trong 214 lớp ngoài backlog có 146 BSP, 62 Splint, 4 CAD, 2 XNav. Top40 có cả dragger model, thao tác răng phân đoạn và `CASegmentationHandler`. Không dùng số lớp làm số thuật toán CNN.

| Vùng dòng của hàm chính | Xử lý và nhánh thoát |
|---|---|
| 1–324 | Lấy volume và vùng nhãn 0x1f5, xóa nhãn, đọc spacing tại +0x58/60/68, tỷ số từng chiều với 0,300000011921 (0x14279f458), làm tròn kích thước, tạo callback tiến độ |
| 325–494 | 0x1408350e0 chọn model. Mode 0/1/2 lần lượt maxilla/mandible/airway, 3/4 là local maxilla/mandible. Tọa độ tùy chọn chia spacing, mặc định bộ ba −1. Nhánh local gọi 0x140d798e0, chuyển kết quả qua 0x14083bd30, đánh dấu và thông báo, thoát sớm |
| 495–729 | Nhánh thường qua 0x140d75540. Mã 2 lỗi CNN, 3 thiếu bộ nhớ, 4 hủy. Hộp tiến độ đổi nhãn theo đúng cấu trúc |
| 730–932 và 1252–1359 | Tạo bản sao xác suất và bộ tích lũy. 0x140d6c300 lưu tensor, 0x140d727f0 tìm lát nhiều pixel. Nhánh thành công nhảy tới đoạn cuối hàm để tìm seed, flood fill và đếm rồi quay về 0x14083736b. Trạng thái 6, 7 hoặc số voxel dưới ngưỡng làm sạch và trả 5 |
| 933–1138 | Tối đa 10 lượt i = 0…9. Lọc lại phần dư, lưu tensor, tìm lát, seed, giải phóng tensor qua 0x140d6c4a0, thu thành phần và đếm. Tiến độ 9i+12, 9i+14, 9(i+2). Có nhánh dừng sớm khi hết lát hoặc seed |
| 1139–1251 và 1360–cuối | Hợp nhãn qua 0x14083bd90, hậu xử lý 0x14083c5a0, mode khác 2 cập nhật trạng thái hàm và Next. Thông báo 0x1f6 và volume nhãn, hoàn tất trả 1. Đường hủy dọn buffer, khóa và trả 4 |

**Tách xác suất thành các thành phần.** 0x140d75540 gọi 0x140d72210 với chỉ số 0 rồi 2, qua 0x140d6f8a0, 0x140d71f70 và 0x140d73ee0 để đưa tensor ra volume. Đối chiếu bộ ba tên 2D/lateral/interpolation ở 0x1408350e0 với XML. Đây là xử lý volume bằng nhiều hướng và nội suy. Model răng tương tác 3D thuộc task khác.

1. 0x140d749e0 tìm dòng có tổng lớn qua 0x140d74620, quét dòng bằng 0x140d74840. Mẫu ≤ 0,1 ngắt đoạn. Giữ đoạn dài nhất và dùng chỉ số cuối trừ phần nguyên nửa chiều dài, kèm dòng và lát thành seed ba tọa độ. Không có đoạn trả 7.
2. 0x14083beb0 đánh dấu ứng viên khi xác suất ≥ 0,1 (double 0x14279f388), lưu trạng thái trước và đặt nhãn tạm bằng nhãn đích + 1. Có đủ ba tọa độ mới đi qua 0x14080f5c0 → 0x140813170 (mode 11) → 0x14082f8b0. 0x140831d60 dựng các đoạn liên tiếp theo X. 0x140d6bc10 tìm đoạn chứa seed, đánh dấu và đẩy vào danh sách. 0x140d6bdc0 thăm bốn hàng kề theo ±Y, ±Z nếu hai khoảng X đóng giao nhau. Suy ra liên thông 6 mặt, tiếp xúc góc đơn thuần không nối. 0x140832390 ghi lại kết quả.
3. 0x14083bc60 → 0x141a229e0 đếm nhãn đúng bằng 1. Assembly 0x14083738f–0x1408373b5 dùng double 0,027 và 6.500 tại 0x14279f2e8/0x14279fb00, rồi VCVTTSD2SI và JL. Với spacing dương mm, `Nmin = trunc(0,027 × 6500 / (sx·sy·sz))`, so **nhỏ hơn**. Mốc danh nghĩa 175,5 mm³ là tham số phần mềm quan sát được. Worker có INC tại 0x141a22a92, cần kiểm tính lặp lại đa luồng trước khi dùng số đếm.
4. Trong khoảng lát đang xử lý, 0x141a228c0 ghi 1,0 vào tích lũy A ở nhãn 1. 0x141a22c60 chỉ giữ xác suất gốc P khi P ≥ 0,1f và A bằng 0. Lần gặp thành phần nhỏ đầu tiên chuyển cờ, lượt kế dùng 0x141a22ad0 loại thêm vùng nhãn hiện tại khỏi phần dư. Gặp nhỏ khi cờ đã đặt thì xóa và thoát. Cuối cùng 0x141a22e20 ghi nhãn 1 khi A **> 0,5f** (0x14279f160). Không diễn giải thành cắt xác suất CNN toàn khối ở 0,5.

**Đích A9-21/R-05.** `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:293–310,379,676–689` 90e1ecc chọn device, fold 0, khởi động và nhận tín hiệu của SegmentationLogic. Wrapper này không chứng minh có chuỗi airway BSP. `ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py:39–68` b29d101 đảo spacing về thứ tự array, chuyển border/core sang instance, lọc theo thể tích chia thể tích voxel, hậu xử lý rồi chép geometry. CLI đặt 16/0/16 cho tâm, border cô lập và instance, khác mặc định hàm. Giữ label map cùng affine, tách răng khỏi mask hàm, lưu gốc trước lọc, cấm xóa voxel hazard theo `ivn/seg_post.py`. Thiếu model/seed, hủy hoặc OOM cần trạng thái riêng. Không biến đường thở thành xoang hay số đo an toàn.

## 4. BSR-MESH-REPAIR

**Phân luồng.** Mảng mesh gồm BSP 65, CAD 31, Splint 29, XNav 5, Worker 1. Có cả `CHighlightedHolesView`, `CHighlightedHoleVisualizer`, `CModelHolesManager`, `CGuideWithHolesGenerator`, lỗ analog và các operator cắt/giảm lưới. Lỗ chủ đích của thiết kế phải được phân biệt với khuyết lưới. BSP!0x1402f5770 → 0x1402f74e0 dựng chữ cho chọn một lỗ, Shift chọn nhiều, chọn tất cả, đóng phần chọn hoặc tất cả. Qt dispatch 0x14004a590 → 0x140049be0 có tiến độ. Hai đường xử lý theo răng dưới đây được xác định riêng qua thuộc tính và lời gọi.

1. 0x1404dea70 → 0x1404e27f0 cần thuộc tính vùng răng và biên ban đầu. 0x1404e4820 thu lại các đường biên. Bộ đếm bắt đầu 1, chỉ gọi 0x1404e5510 khi còn đường và bộ đếm ≤ 9. Hàm này kiểm chỉ số và kích thước polyline, bỏ đường đã mất hiệu lực, ghi số mặt thêm. 0x1404e8de0 → 0x1404ea440 xử lý vòng biên rồi gọi 0x140302f90 với cờ refine bật. Dừng khi hết đường hoặc hàm con báo xong. Khi quá lượt có log và xử lý tiếp, nên phải kiểm topology sau cùng.
2. 0x140c2ef70 → 0x140c31fb0 xét biên nửa cạnh, đối chiếu `initialBoundaryProp`, duyệt liên kết thuộc tính để nhận diện lỗ liên quan răng, chuyển handle vào cùng 0x140302f90. Có nhánh báo không đóng hết. Không có cơ sở từ nhóm này để tự động phủ kín toàn bộ bờ ngoài của scan hở.
3. 0x140302f90 → 0x140309c90 tạo tam giác ban đầu, có nhánh thử vét cạn và nhánh thất bại. Cập nhật qua 0x14030af90 sau mỗi lần ghép đỉnh 0x140309370 tới khi danh sách rỗng, lỗi ghép đi đường thất bại. 0x14030b790 xử lý flip cạnh. Khi bật refine, 0x14030b540 gọi 0x14030f3f0, làm mới, 0x14030f170, đo lại, tối đa 5 lượt. Đo độ dài cạnh trung bình trên hai tập bù nhau theo bit thuộc tính (0x140310cd0 chọn bit 0, 0x1403109d0 chọn bit 1, cùng căn bậc hai từ 0x1403133a0). Điều kiện dừng sớm là trung bình tập 1 < 1,2 × trung bình tập 0 ban đầu (0x14279f688). Đây là điều kiện độ mịn.
4. CAD!0x18052c740 → 0x1805283f0, chuỗi tại 0x180e70df0 xác định VTK 9.2.6 `Common/DataModel/vtkPolyhedron.cxx`. Duyệt vòng mặt, chuẩn hóa hai đầu cạnh vô hướng, lập ánh xạ cạnh → các mặt. Kiểm số khóa bằng số cạnh cell rồi yêu cầu **đúng hai mặt** cho từng cạnh. Sai số lượng trả false. Cạnh hai mặt vẫn có thể gặp đỉnh thắt, winding sai hay mặt xuyên nhau.
5. OpenMesh `ModQuadricT` (0x140117a30, 0x14105cb00, 0x141489ce0) có nhiều specialization. Bản BSP slot 2 tại 0x14011ab70 lấy pháp tuyến từ tích chéo, khi chuẩn vượt FLT_MIN thì chuẩn hóa và cân bằng diện tích tam giác (hệ số ½ tại 0x14279f4e0). Với p = (n, −n·v), cộng A·ppᵀ vào quadric đỉnh, lưu 10 hệ số đối xứng. Slot 3 tại 0x14011ded0 cộng hai quadric và đánh giá tại điểm đích +0x24 qua 0x140125650. Chỉ nhận cost < giới hạn +0x20, ngược lại trả −1. Slot 5 tại 0x14011ddf0 cộng dồn sau co cạnh. `ivn/mesh_decimate.py:60–87,128–158` dùng trọng số 1 và thử hai đầu cùng trung điểm. Với trọng số diện tích, cost thay đổi theo kích thước mũ bốn khi scale đồng dạng. Không chuyển nguyên ngưỡng căn cost tính bằng mm giữa hai cách.
6. `COffsetCurveVisualizer` 0x140d2bad0 tạo tay kéo 1D và constraint. 0x140d2c360 đặt/đọc translation theo điểm. Tại 0x140d2dbe0, với N điểm và tham số p, bước h = (1−p)/(N−1). Hai mode đầu mút +0x168 là 1 và 2 truyền lần lượt p+i·h và (1−p)−i·h tới callback, rồi làm mới qua 0x140d31a90. Đó là tái phân bố tham số hiển thị, không phải offset pháp tuyến của vỏ CAD. Chặn N < 2 khi tái hiện.

**Đích K9/K18/A11-10.** `ivn/mesh_ops.py:158–184,284,684–729` kiểm pinch và vòng biên, dùng quy hoạch động tối thiểu tổng diện tích cho lỗ nhỏ. `ivn/ios_close.py:846–1018` có ROI, hàn trùng, tách bờ làm đế, vá VTK hoặc fan và kiểm phần thêm tự cắt. Giữ các kiểm này, thêm provenance vùng răng, biên gốc và so topology sau từng đợt nếu triển khai vá theo răng. `DentCraft/crates/dentcraft-mesh/src/bvh.rs:47–184` 70882f9 chia theo tâm hộp trên trục trải rộng, lá ≤ 4 tam giác, cắt nhánh AABB cho tia/điểm gần nhất. BVH giúp chọn mặt cần kiểm, không thay được kiểm incidence. Chưa có số đo chứng minh thay thế VTK nhanh hơn.

## 5. BSR-VNS-BITE-UNCLASSIFIED

### VNS 6 bậc tự do và hàm giá

**Phân định slot.** `geometry::VNSPositionFittingAlg` và `VNSSimpleFitter` dùng chung slot 0 BSP!0x140ed9ab0. Lệnh 0x140ed9d61 đọc slot +8, gọi ảo tại 0x140ed9d65. Đích slot 1 của lớp dẫn xuất là **0x140ec5700**, có tên `runLocalSearch` trong kiểu lambda. Đường đi từ JawMeshFitting 0x140b6f860 qua 0x140e20a10 tạo fitter 0x140ec55f0. Hai chỗ gọi tại 0x140e212bc và 0x140e21a6f đặt số vòng cục bộ lần lượt 3 và 8. Hàm này tối thiểu hóa sai khác điểm–volume, khác bài toán tối đa hóa điểm ứng viên đặt trụ A06.

- Kiểm số điểm n ≥ 1 và offset+n ≤ số có sẵn, nếu sai thì cờ kết quả +0xa0 bằng 0. 0x140ed9a70 khởi tạo sáu số 0. 0x140eda090 tách (ω,t), θ = ‖ω‖, W là ma trận tích chéo của ω. Nhánh θ ≥ 10⁻⁹ (0x14279f0a8) dùng Rodrigues `I + sin(θ)/θ W + (1−cos θ)/θ² W²`, nhánh nhỏ dùng I + W để tránh chia 0. Chấm điểm ban đầu bằng callback.
- 0x140ec55f0 khởi tạo 624 từ với seed random_device, hệ số 0x6c078965. 0x1409428d0 ghép hai mẫu thành U theo bước 2⁻⁵³ (0x14279f008). Tại mỗi k từ 1 tới **trước** giới hạn +0x1c, cộng độc lập `(2U−1)·k·σ` cho sáu tọa độ. Assembly 0x140ed9c26–0x140ed9cd1 xác nhận ba góc dùng +0x28, ba dịch dùng +0x20. Chấm pose đã lắc rồi tìm cục bộ.
- 0x140ec5700 luân phiên translation 0x140eda7c0 rồi rotation 0x140edaf40. 0x140eda990 duyệt từng bước, mỗi bước thử ba tọa độ, chỉ nhận giảm nghiêm ngặt, dừng khi một lượt không cải thiện hoặc đủ 10 lượt. Dịch dùng hệ số (−1, −0,6, −0,2, −0,05, 0,05, 0,2, 0,6, 1) nhân biên dịch kσ, đọc cặp double tại 0x1427a1970, 0x1427a1910, 0x1427a1490, 0x1427a15c0. Quay có bảng khởi tạo sáu số nhưng 0x140ec5b35–0x140ec5b51 gọi 0x140edace0 thay bằng 10 bước đều giữa −kσ quay và +kσ quay khi khoảng đủ lớn, kể cả hai đầu. Vòng ngoài cục bộ dừng khi cả hai khối không giảm hoặc đủ giới hạn +0x30.
- Tốt hơn thì cập nhật và về k=1, còn lại tăng k. Chỉ đánh dấu cải thiện đáng kể nếu `cũ−mới > |cũ|·10⁻⁴` (0x14279f198, 0x140ed9d81–0x140ed9d97). Nếu bật +0x34, cờ này đặt lại bộ đếm vòng ngoài, nếu không thì đếm tới +0x18. Callback tiến độ trả false làm mất hiệu lực kết quả.

**Hàm giá được lắp ở 0x140b723f0.** Có hai VolumeSampler, AngularDistanceCostFunction và OrientationAwareHuberCostFunction. 0x140b6bad0 gộp bằng callback, ở đây là phép nhân từ 1. Đường 0x140e26340 → worker 0x141a3ccb0 chia tọa độ đồng nhất cho w rồi lấy mẫu 0x140e26070 → 0x1404d99b0, ngoài miền dùng giá trị nền cấu hình. Gọi M là giá trị tham chiếu kiểu int16 tại +0x2a của sampler thứ nhất, r = M − mẫu trung tâm, D là hiệu hai mẫu có hướng của sampler thứ hai theo thứ tự tham số 6 trừ 5 của worker.

- δ = 0,1·M. Huber H = r²/2 nếu |r| ≤ δ, ngược lại δ·(|r|−δ/2). Nhân với `1 − 0,2·(1+tanh(D/1000))`, sau đó cộng các phần song song và chia n. 0x140b72851–0x140b72872 truyền 0,1 và 1000 (0x14279f388, 0x14279fab0), worker đọc 0,4 và 0,5 (0x14279f4a0, 0x14279f4e0).
- Thành phần góc 0x140b6a910 dùng độ lớn góc tương đối α từ quaternion (0x140b75670). 0x140b6b760 tính `s(t)=t²(3−2t)` với t chặn trong [0,1]. Giá trị mặc định 0x140b6a810 là ngưỡng 0, hai mức 1 và 2. Khi α vượt ngưỡng a, hệ số là `2−s((α−π)/(a−π))`, còn lại 1. Đây là mặc định constructor. Cần giữ cấu hình thực của caller khi tái hiện.

**Đích R-06/BSP-M4-03.** So với `ivn/vns_refine.py:276–286,454–478` có bán kính rời rạc và hai tham số góc, không dùng chung hàm giá hay luật dừng. Nên kiểm 6-DOF như bước tinh chỉnh seed rigid trước cổng registration, so TRE độc lập, coverage, độ ổn định đa seed và thời gian với landmark + ICP. Không thay kiểm hình học bằng cường độ volume.

### Scanbody và tiêu chí chọn

0x14093b880 và 0x14093ce20 gọi BSP!0x1409399e0. Chuẩn bị hai tập bằng 0x140937ad0, lấy điểm qua 0x140d8f2e0, chuẩn bị tập đánh giá 0x140938a60, tính điểm gốc tại 0x14093aa8e. Có ba chi tiết dễ nhầm khi đọc log.

1. Vector dịch dọc Z có 0, −0,15, +0,15 (0x1427a1920, 0x14279f3e0). Mảng 13 cặp gồm tâm và hai vòng xen kẽ được dựng vào [RBP+0x140] tại 0x14093ace6, sau đó chỉ thấy tham chiếu dọn vùng này tại 0x14093b792. Vector góc riêng tại [RBP+0x110] nhận 0, −1, +1, −2, +2 từ 0x1427a2540 và 0x14279f710. Vòng 0x14093aeb0–0x14093b736 tăng R15 và RBX mỗi lần 8 byte trên hai vector góc và dịch. Đổi góc bằng π/180 tại 0x14093afc3, quay Z rồi phối hợp dịch. Tối đa **15** tổ hợp kể cả tâm nếu không hủy.
2. 0x140939380 biến đổi từng điểm, truy vấn 0x1403f1340 với đối số 10 (XMM13, 0x14279f858), bỏ kết quả có chỉ số âm. Với m kết quả hợp lệ trên N điểm, xuất mean = Σd/m, RMS = √(Σd²/m), max, min và trả m/N. 0x1409395d2–0x1409395df ghi **mean** qua R12 (đối số 5). 0x14093b0e1 truyền ô +0xc8 làm đối số 5, 0x14093b10f–0x14093b117 đọc chính ô đó so với tốt nhất. Sau ICP dùng +0x10 tại 0x14093b4bb và 0x14093b4e6. Vì vậy không dùng Hausdorff cực đại làm oracle cho nhánh này.
3. XMM15 giữ mean gốc, XMM7 giữ tốt nhất. Nếu tốt hơn kỷ lục thì lưu trực tiếp. 0x14093b310 chỉ cho thử ICP khi mean trước tinh chỉnh **nhỏ hơn gốc**, rồi so lại với kỷ lục, cập nhật tiến độ hoặc thoát khi hủy. Không có bảo đảm m đủ lớn từ mean. Đích K13/A3 cần loại m=0, N=0, điểm không hữu hạn và đối sánh thiếu vùng, kiểm cạnh tranh pose. Không áp dãy nhiễu scanbody cho bite hai hàm.

### Quét 1.823 lớp chưa phân loại

Manifest sinh 10/12/2026 01:33:37. Duyệt toàn bộ `classes` có scope `chua-phan-loai`. Đây là phép lọc ứng viên có thể tái lập, gồm lớp giao diện và thư viện. Quy trình dùng chung cho bảy module.

1. Nối tên lớp với tên mangled, vtable và tập hàm ảo V. Với xref có đích là vtable, gán địa chỉ nguồn trong dải hàm cho entry gần nhất phía trước theo `meta_functions` (địa chỉ 9 chữ số hex). Gọi tập entry này là R. Đây là xấp xỉ khi có khoảng trống giữa hàm.
2. H là lớp khớp tên hoặc mangled, so không phân biệt hoa thường theo biểu thức dưới đây. Tạo tập địa chỉ gốc từ symbol khớp, hàm ảo có tối đa ba lớp sở hữu và ít nhất một tên lớp khớp, hàm tham chiếu vtable lớp khớp. Bổ sung kết quả FTS từng từ nguyên `implant implants abutment drill sleeve bite scanbody surgical buccal guide occlusal crown sinus`.

```text
implant|abutment|sleeve|surgical|drill|buccalbite|scanbod|occlus|osteotom|guide|crown|bite|vnsposition|gingiva|jawarticul|screw|fittingalg|sinus|mandib|alveol|bonegraft
```

3. L là lớp có ít nhất một địa chỉ trong V ∪ R trùng gốc hoặc nối trực tiếp với gốc qua `meta_calls` theo một trong hai chiều. Bỏ địa chỉ ứng viên có > 3 lớp sở hữu phương thức hoặc tham chiếu vtable của > 3 lớp. Gộp H ∪ L một lần theo khóa manifest. Bổ sung truy vết sâu từ slot và callback ở các mục trên để không bỏ các lớp không khớp bộ lọc.

| Module | Lớp | Có V | Có R | H | L | H ∪ L | Ngoài bộ lọc |
|---|---:|---:|---:|---:|---:|---:|---:|
| BlueSkyPlan | 812 | 812 | 812 | 41 | 251 | 253 | 559 |
| BSP_CAD | 172 | 172 | 172 | 9 | 42 | 42 | 130 |
| Splint | 700 | 700 | 700 | 9 | 93 | 93 | 607 |
| BSPWorker | 41 | 41 | 41 | 0 | 0 | 0 | 41 |
| XNavExport | 76 | 76 | 76 | 0 | 16 | 16 | 60 |
| NavidentExport | 10 | 10 | 10 | 0 | 5 | 5 | 5 |
| MininavidentExport | 12 | 12 | 12 | 0 | 5 | 5 | 7 |
| **Tổng** | **1.823** | **1.823** | **1.823** | **59** | **412** | **414** | **1.409** |

Phân nhóm 414 ứng viên theo tên, mỗi lớp lấy nhóm khớp đầu tiên. Tìm chuỗi con không phân biệt hoa thường trừ dấu ^ chỉ đầu tên.

| Mẫu tìm theo thứ tự | Số | Diễn giải |
|---|---:|---|
| `scanbod` | 16 | Scanbody, kể cả callback |
| `jawarticul / articulator / activejaw` | 14 | Hàm động, trạng thái và UI |
| `gingiva / undercut / marginline / restoration / bsbparts / kitinfo / pininfo / unitbridge` | 18 | Nướu, phục hình, kit và pin |
| `vns / fittingalg / flanntree / icpbase / inclination / aif:: / markerdetector / delaunay` | 9 | Khớp, mục tiêu, công cụ hình học |
| `scene / dragger / osg / visualiz / gizmo / eventhandler / screenshot` | 49 | Cảnh, tương tác và ảnh |
| `wizard / wiz::` | 18 | Bước và trạng thái |
| `^Q / widget / dialog / button / style / window / panel / toolbar / label / menu` | 90 | Điều khiển và cửa sổ |
| Còn lại | 200 | Có cả template, serializer, storage, progress, export và runtime |

**Các lớp bị ẩn bởi phân loại ban đầu cần giữ trong bản đồ phụ thuộc**

- BSP có `CAddScanbodyDialog`, `CScanbodyDraggerHolder`, `data::CAllScanbodies`, `CScanbody`, `CScanbodyCut`, `CScanbodyManager`, `CScanbodySnapshot`, ba kiểu db::v4 CDBScanbodyInfo/CDBScanbodyTypeInfo/CScanbodyInfo, gizmo, handler, preview và ba callback. Kiểm cạnh 0x1409a5550 với vùng 0x1409a5590/0x1409ae400 theo đồ thị hai chiều, tham chiếu 0x140c9f0a0 và 0x1400b3ee0. Bite có `data::CJawArticulator`, snapshot, holder, handler và callback (0x140a241d0, 0x140ca4800). Các lớp buccal bite chính đã ở mảng bite.
- `geometry::IPointsFittingAlg`, `VNSPositionFittingAlg`, `VNSSimpleFitter`, `CFlannTree`, `CICPBase`, `aif::InclinationObjectiveFunction`, `aif::operators::IOperator`, `reg::CMarkerDetector`, `ice::Delaunay` là chín ứng viên nhóm khớp/hình học. Các mốc kiểm gồm 0x140ed9ab0, 0x14093b880, 0x1402ae9f0, 0x14145ca80, 0x140b7f730 và 0x140ed4ff0. Truy theo slot còn dẫn tới `SimpleStepsOptimizer<...>` và `geometry::IFittingCostFunction` ngoài nhóm chín. Không coi riêng tên Delaunay là chứng cứ thuật toán đặt trụ.
- `db::v4::CDBKitInfo` tại 0x140fb4c40, `CPinInfo` tại 0x140097db0, `omtools::CGingivaInflate` tại 0x140c5ed70. CAD có `xMarginLineBorder` 0x180190bb0, `xUndercutWidget` 0x1802611d0, `xUnitBridgeWidget` 0x18011d070 và nhóm xGingiva. Splint có JawArticulator, JawMovementPanel và wizard. XNav có các kiểu calibration và dữ liệu xuất. Hai Navident trả về chủ yếu buffer/stream dùng chung.
- **Giới hạn kết luận.** Đã quét hết 1.823 khóa, tìm thấy các phụ thuộc trên. Chưa thấy bằng chứng về một bộ giải đặt implant độc lập khác trong các đường đã lần. 1.409 lớp ngoài bộ lọc không thể mặc định là vô can. Hàm inline, callback gián tiếp và gộp tên template làm phép lọc một cạnh không đầy đủ.

## 6. Đối chiếu bổ sung và tiêu chí chuyển giao

Ngoài sáu repo đối chiếu trực tiếp ở trên, đã đọc mã của bảy repo còn lại. Các đường dẫn sau tính từ gốc OSS.

| Nguồn và revision | Chi tiết mã quyết định phạm vi tái dùng |
|---|---|
| `CrownBench/evaluators.py:30–54` 442dfb2 | Mẫu trên mão, SDF đối hàm và răng kề, tách hai phía theo X. Hữu ích để kiểm tiếp xúc sau đăng ký. Cần quy ước trục và không coi tập trống là khoảng hở hợp lệ |
| `CrownFusion/dataset.py:15–36` 1d767de | Lấy mẫu FPS từ point cloud với 2.048 mẫu mặc định. Không bảo toàn incidence hay bờ lưới để kiểm kín |
| `Dental-Segment/code/nnUNetTrainer_noMirror.py:21–29` b6944f5 | Trả trục mirror rỗng. Ghi rõ quy ước bên và checkpoint trước khi so mask |
| `dentistry-implant-planner/dentistry/plan_safety.py:114–148` 4934dc0 | Tăng bất định theo nửa bước lượng tử khi sửa, có fallback prior xấu nhất. Không dùng prior điền thay số đo thiếu |
| `mouthtwin/src/features/pipeline/model/postprocess.ts:17–43` 9b9a106 | Thành phần 4 láng giềng lớn nhất mỗi nhãn trên ảnh 2D. Có thể mất đảo hợp lệ nếu áp từng lát 3D |
| `DENTEX/HierarchialDet-InitialPhase-Docker/detectron2/layers/nms.py:9–20,91–135` a33bc4c | NMS theo lớp với hộp float và nhánh rỗng. Không suy ra phân tách instance thể tích |
| `HierarchicalDet/hierarchialdet/loss.py:161–182` 1574e02 | Lấy mẫu lớp âm trong huấn luyện. Không có phép kiểm mask 3D từ bước này |

Các phép thử dưới đây là **đáp án đề nghị cho WP đích**, chưa chạy trong nghiên cứu tĩnh này. Không nới G1–G3 hoặc chuyển artifact sang approved.

| Biên cần kiểm | Đáp án giải tích hoặc bất biến |
|---|---|
| Trục Z, BL hướng X, depth 2 mm | v hướng Y, tâm dịch 2 mm theo Z, ba định thức +1. Quay cả phantom và affine phải bảo toàn khoảng cách |
| DICOM cùng pixel nén lossless và không nén | Trùng mảng sau giải mã và affine. Đệm ngắn hoặc frame thiếu phải lỗi |
| Spacing 0,25 × 0,25 × 0,25 mm | Nmin = 11.232. Kiểm ngay dưới, bằng và trên ngưỡng với đúng kiểu double. Hai khối chỉ chạm góc vẫn tách |
| Hai tứ diện chỉ chung một đỉnh | Mỗi cạnh có hai mặt nhưng đỉnh thắt, không được coi là một manifold hợp lệ |
| Hai khoảng cách 1 và 3, thêm một điểm trượt | mean 2, RMS √5, max 3, coverage 2/3. Không có điểm hợp lệ thì từ chối |
| VNS với chi phí cũ 10.000, mới 9.999 | Có giảm nhưng đúng mức 1 nên không đặt lại bộ đếm theo điều kiện nghiêm ngặt |

Bước kiểm sau triển khai gồm phantom đa pose, đối chiếu chuyên gia và hai ca mẫu tại chỗ theo quy trình của từng WP. Các giá trị BSP nêu trên chỉ mô tả phiên bản đã khảo sát.

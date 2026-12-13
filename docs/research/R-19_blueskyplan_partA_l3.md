# R-19 · BlueSkyPlan phần A

**Phát hiện cần ưu tiên kiểm chéo** — Trên cùng một đoạn thẳng biểu diễn bằng ba đỉnh, đổi thứ tự hai đỉnh trùng có thể làm `unsigned_distance_to_mesh` trả NaN và `min_unsigned_distance_to_mesh` ném ValueError. Tái hiện ở 6/39 cấu hình tổng hợp. Đường kiểm lưới kín có chốt riêng để loại mặt suy biến. Kết quả này giới hạn ở hai hàm đo, chưa chứng minh lỗi đi qua chốt đó.

## Phạm vi và nguồn bằng chứng

Ngày 13/12/2026, nhánh `team/R-19`, gốc `6f8078f`. [Sổ bằng chứng](R-19_new_gaps.json) lưu SHA-256 của hai shard, số dòng gốc tính từ 1, khóa đầy đủ, ghi chú từng mục và bảy câu hỏi cho người kiểm độc lập. VA trong tài liệu thuộc `BlueSkyPlan.exe_7427C8405226`. L2 mô tả nhánh đã đọc. L3 áp dụng cho công thức, hằng số hoặc cấu trúc cụ thể trong phương thức được dẫn. Một slot dùng chung có thể xuất hiện trong nhiều lớp.

| Tập được giao | L2 | L3 | Dưới L2 | Tổng khóa |
|---|---:|---:|---:|---:|
| R-19_partA_cls.jsonl | 256 | 32 | 0 | 288 |
| R-19_partA_FUN.jsonl sau lọc | 165 | 11 | 0 | 176 |
| Tổng | 421 | 43 | 0 | 464 |

- Quét metadata của toàn bộ 1.734 dòng FUN và lọc theo `size >= 2500 and (hop_from_imp == 1 or hop_to_imp == 1)` trước khi tra manifest. Có 82 dòng chỉ thỏa chiều đi, 81 chỉ chiều về, 13 cả hai. Các dòng được chọn trải từ 1 đến 1.388. Còn 1.284 hàm một bước nhỏ hơn 2.500 B và 274 hàm lớn thiếu điều kiện một bước ngoài phạm vi. Không gán mức cho 1.558 mục này.
- So 11 lô cũ với `x/kb/coverage_manifest.json` theo khóa, wp, status và note. Cả 464 khớp `wp=R-19`, L2 đi kèm “đã khảo sát”, L3 đi kèm “đã phân tích”. Đếm theo VA đầu mỗi ghi chú được 409 địa chỉ khác nhau, trong đó 28 ở L3. Không cần ghi lại manifest.
- Gốc BSR là `/Users/dinhphuhuy/Desktop/blue`. Tra `x/kb/exhaust/shards/`, `x/kb/RESEARCH_STANDARD.md` rồi `x/tech/functions.sqlite` ở chế độ immutable. Có thể kiểm lại bằng `python x/kb/exhaust/inspect_db.py fn-dump BlueSkyPlan.exe 140942940 --max-lines 2000`. Lần tiếp tục đọc lại các nhánh chính và đi sâu thêm vào hàm con. Hai FUN 14040e9d0 và 140686ee0 dùng assembly của phần khởi tạo giao diện vì thiếu pseudocode.
- `x/tools/output/inventory/unique_binaries.csv` ghi bản 5.1.1.1. Đọc trực tiếp `BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe` trong `01_Original_Archive-004.7z`, SHA-256 khớp đủ 64 chữ số trong JSON. Đối chiếu lệnh bằng objdump và đọc little-endian tại offset thô của section cộng RVA trừ RVA đầu section. Cấu hình đối chiếu ở `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml`.
- Mã OSS dưới `/Users/dinhphuhuy/Desktop/implant/opensource/`. Đối chiếu các hàng D01, D07, H01, B11 và G02 trong `../parity_audit/ALGORITHM_TRANSFER_MATRIX.csv` tính từ kho OSS. Các phát hiện dưới đây giới hạn theo đường gọi đã thấy.

## 1. Khoảng cách và co cạnh · R-19-01, R-19-02

**Khoảng cách bình phương.** Ở 0x140942940, đặt S = ‖(B−A)×(C−A)‖². Nhánh suy biến kiểm −2⁻¹²⁶ < S < 2⁻¹²⁶ bằng float32 (0x14279fd40, 0x14279ef98). Đây là phép so trên bình phương chuẩn tích có hướng. Không đổi nó thành dung sai chiều dài. Khi cờ thứ sáu tắt, hàm ghi lỗi và trả −1 (0x14279fdb0). Khi bật, hàm chọn AB nếu AB² lớn hơn hẳn cả AC² và BC², rồi thử AC tương tự, còn lại chọn BC. Kiểm lệnh 0x140942bc0–0x140942c07 và hàm chiếu đoạn 0x140948420. Nếu B=C khác A thì AB²=AC²>BC², nhánh cuối chuyển đoạn dài 0 vào phép chia theo bình phương chiều dài. Chưa đo kết quả của PE tại điểm này.

**Phản ví dụ IVN.** Trong `ivn/mesh_offset.py:165–204`, khi A=B và điểm thử chiếu vào trong đoạn AC, nhánh AB có thể nhận d1=d3=0 và tính 0/0. Cờ `done` giữ giá trị đó. Ở dòng 258–268, NaN đi vào cận trên khiến tập ứng viên trống rồi phép lấy min thất bại. `_check_closed_mesh` ở dòng 141–145 đã từ chối diện tích bằng 0 trước khi offset lưới kín.

Đặt P=(0.5, 1, 0) mm, ba đỉnh trên Ox với hoành độ trong bảng và mặt có ba chỉ số riêng biệt. Thử mọi hoán vị phân biệt. Với k=0,1,2, dịch vòng hàng ma trận đơn vị k lần và tịnh tiến k·(10,−4,3) mm cho cả điểm và lưới. Kiểm mỗi phép cứng qua `ivn.frames.assert_rigid`. Mỗi dòng cộng cả ba tư thế.

| Hoành độ (mm) | Chuẩn giải tích (mm) | Số lượt | Khoảng cách đúng | NaN / lỗi min |
|---|---:|---:|---:|---:|
| 0, 0, 2 | 1 | 9 | 6 | 3 / 3 |
| 0, 2, 2 | 1 | 9 | 6 | 3 / 3 |
| 0, 1, 2 | 1 | 18 | 18 | 0 / 0 |
| 2, 2, 2 | √3,25 | 3 | 3 | 0 / 0 |

Hai thứ tự lỗi là (0,0,2) và (2,2,0). `ivn/mesh_qc.py::check_mesh` đánh dấu mặt suy biến ở cả 39 lượt. Trong `DentCraft/crates/dentcraft-mesh/src/bvh.rs:279–301,533–543`, khi tích có hướng bằng 0, hàm so ba hình chiếu đoạn, kẹp tham số vào [0,1] và dùng đầu đoạn nếu chiều dài bằng 0. Cách này cho đúng đáp án giải tích cả khi hai cạnh dài bằng nhau. Đề xuất kiểm độc lập thuật toán đó cho API chấp nhận lưới hở, giữ nguyên chốt lưới kín. `CrownBench/evaluators.py:91–100` lấy trị tuyệt đối rồi max hoặc mean, nên cần kiểm tính hữu hạn trước tổng hợp. `CrownFusion/create_omages_dataset.py:63–86` tính pháp tuyến đỉnh và ánh xạ UV, không cung cấp đáp án khoảng cách.

**Co cạnh.** 0x1403e9490 duyệt vòng đỉnh lân cận, bỏ chỉ số âm hoặc cờ bit 0, từ chối khi tích vô hướng float32 nhỏ hơn trường +0x0c. So sánh ở 0x1403e9686–0x1403e96bf cho qua trường hợp bằng ở chốt này. `ivn/mesh_decimate.py:217–225` loại khi chuẩn mới ≤ 10⁻⁶ lần chuẩn cũ hoặc tích vô hướng ≤ 0. `DentCraft/crates/dentcraft-mesh/src/decimate.rs:522` cũng chặn tích ≤ 0 và pháp tuyến mới không hữu hạn hoặc bằng 0. Cần truy nơi gán +0x0c và quy ước chuẩn hóa trước khi so ngưỡng. Chưa có lý do nới biên IVN.

## 2. DICOM nhiều khung và dữ liệu mật độ · R-19-03

0x141228850 dùng hai mặt nạ 0x788200 và 0xbfd4805 để chọn một nhánh xử lý. Nhánh này thử nhóm chung (5200,9229), rồi nhóm từng khung (5200,9230) nếu lần đầu thất bại. 0x141229450 dò Pixel Measures (0028,9110) và Pixel Spacing (0028,0030). Cả hai lần thất bại dẫn tới ba double 1. Không suy rộng hành vi helper này cho mọi series hay cho quyết định nhận ảnh cuối cùng.

`ivn/geom/dicom_io.py:494–535` lấy spacing từng khung, rồi chung, rồi mức trên cùng. Probe hai khung tổng hợp có vị trí z=0 và 1, hướng hàng/cột theo Ox/Oy cho kết quả sau.

| Nguồn spacing hàng × cột (mm) | Kết quả _recs_multiframe |
|---|---|
| Thiếu cả ba nguồn | IngestError tại khung 0 |
| Chỉ mức trên cùng 0,7 × 0,8 | Cả hai lấy 0,7 × 0,8 |
| Thêm nhóm chung 0,3 × 0,4 | Cả hai lấy 0,3 × 0,4 |
| Thêm riêng khung 0 giá trị 0,2 × 0,5 | Khung 0 lấy riêng, khung 1 lấy chung |
| Thêm cùng giá trị riêng cho khung 1 | Cả hai lấy 0,2 × 0,5 |

`load_series` dòng 620–626 còn kiểm dương, hữu hạn và nhất quán giữa khung. Bảng chỉ đo bước đọc bản ghi. `Dental-CBCT-Viewer/src/core/dicomLoader.ts:139,200` giữ thành phần đầu làm scalar và đổi 0 thành undefined khi tổng hợp. Giữ cả hai thành phần và chặn thiếu ở IVN. Đề xuất thử thêm affine của series hoàn chỉnh khi hai nguồn xung đột.

Các hàm liên quan có mục đích khác nhau.

- `CDensityPredictor` 0x1411eb500 ghép byte cao và thấp từ hai nửa, bắt đầu s=0 và cập nhật s=(s+256H+L−8500) mod 65536. Đọc thiếu trả 0. Kiểm 0x1411eb5c0 và hai số 8500 trong .data tại 0x142b24288/28c, chiều ngược 0x1411eb620. Không dùng 8500 làm rescale intercept.
- `CDensityData` 0x1409e3d10 nhận diện trạng thái rỗng bằng nhiều điều kiện đồng thời, gồm 64³, ba trường double bằng 1, mọi short bằng −1500 và các dãy phụ rỗng. Một giá trị −1500 riêng lẻ không đủ.
- `LinearSegment` 0x1412508b0 yêu cầu có phần tử trước A. Với N dương, thêm llround(A+(B−A)i/N) cho 0 ≤ i < N. N bằng 0 không thêm gì và vẫn thành công khi đã có A. Không giả định mẫu cuối luôn bằng B.

## 3. Lát cắt và thao tác kéo · R-19-04

| VA | Điều kiện quan sát được |
|---|---|
| 0x140cdb4e0 | Ba lớp virtual teeth dùng chung. Event 1 nút 1 lưu XY. Event 2 cùng nút loại gốc NaN hoặc độ dịch tuyệt đối trên một trục > 2. Qua chốt thì xóa gốc bằng qNaN. |
| 0x140557390 | Chuyển cho CompositeDragger. Khi cờ +0x418 bật, ánh xạ event 1, 2, 8 sang 1, 4, 2 cho 0x1400c5410. |
| 0x140c7ee00 | Khi đang kéo ở event 8, thử chiếu nếu chênh tick ≥ 5.000.000 hoặc max của hai độ dịch tuyệt đối ≥ 10. Kiểm 0x140c7ef02 và float 0x14279fb5c. Chưa quy đổi tick ra giây. |
| 0x140c70680 | Góc hữu hạn nhỏ hơn π/18000 rad (0,01°) trả sớm. Đúng ngưỡng đi tiếp. Kiểm double 0x14279f1c0 và lệnh so ở 0x140c70875. |
| 0x140ed45e0, 0x140ed3f00, 0x1405555e0, 0x140555ab0 | Nhóm plane và slice lấy phần quay sau đảo ma trận để biến đổi mặt phẳng, kiểm thay đổi trước cập nhật. |

`slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:173–181` so hai pose bằng khoảng cách platform ≤ 10⁻⁶ mm và chênh vector trục ≤ 10⁻⁷ cùng các điều kiện kích thước và catalog. `Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py:647–689` lấy mẫu lại đường cong khi bước mm dương và dựng view axial. Các điều kiện này không xác lập đơn vị màn hình OSG. Trước khi giảm số lần vẽ cần đo lần nhả cuối, undo và pose sau đổi DPI. Giữ tiêu chí so pose riêng.

## 4. Mask, màu và bộ lọc · R-19-05

- `CIsolateVolumeCullingEntry` 0x140d56430 xóa byte tạm khi int16 ngoài đoạn đóng [+0x18,+0x1a]. Lượt cuối dịch min(byte,1) theo +0x14. Trường +0x10 bằng 0 thì OR, khác 0 thì AND với phần bù. Cần kiểm bit khác vẫn giữ nguyên khi xóa một nhãn.
- 0x14085ee70 phân biệt SurfaceMaskPatient (101) và SurfaceMaskAux (201). 0x1409e28b0 phối từng kênh kể cả alpha theo trunc(cũ·(1−a)+mới·a), a=A/255 (double 0x14279f250). Không dùng màu để suy ngược nhãn. 0x140cb0880 lọc sự kiện thần kinh theo cờ, nút và tập {1,2,4}. 0x140e73e60 thay chế độ kiểm chiều sâu khi vẽ.
- 0x140499f20 khởi tạo S trước bằng 1, sau lượt song song dừng khi |S/S trước−1| < 0,1 hoặc đạt giới hạn dương ở +0x40, có đường hủy. Hai double ở 0x14279f640 và 0x14279f388. Đây là điều kiện dừng bộ lọc, chưa xác định S là đại lượng nào trong một quy trình airway cụ thể.

`ivn/seg_post.py::filter_islands` nhận thể tích mm³ hoặc số thành phần giữ lại. `ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py:46–56` đổi thể tích tối thiểu sang số voxel theo tích spacing, loại khi số voxel nhỏ hơn ngưỡng. `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:35–54` tách node volume và segmentation. `SlicerAutomatedDentalTools/AMASSS_CLI/AMASSS_CLI.py:75–84` chọn thiết bị tính. Cấu hình `CNNRuntime/models/models.xml` có tác vụ răng và hàm riêng. Chưa có liên kết đủ để thay điều kiện hậu xử lý của IVN bằng hằng của bộ lọc hay preset màu.

## 5. Bite, wizard và bảng mã răng · R-19-06, R-19-07

**Cấu trúc lưu.** `data::CBuccalBite` 0x140a12e30 đọc hai khối tại +0x60 và +0xe0. Truy tiếp 0x14023c890 cho thấy mỗi khối bắt đầu bằng hai số 4 byte phải cùng bằng 4, rồi đọc 16 phần tử 8 byte vào offset 8·(4i+j). Sai kích thước hoặc đọc ngắn đều ném lỗi. Mỗi khối tiêu thụ 136 byte trên luồng, chiếm 128 byte phần tử trong đối tượng. Sau hai ma trận là cờ +0x160 và hai số 4 byte +0x164/+0x168. Slot 0x1400c7ef0 của widget chỉ cho thấy điều phối theo khóa.

**Trạng thái.** 0x140892b40 thử wizard.xml rồi thư mục Resources trước khi xét wizard.def. Trong bản trích wizard.xml dòng 242–243, đi tới khi hàm chính chưa có implant hoặc mão có bước căn tự động và sao lưu ma trận đối kháng. Dòng 317 và 382 có điều kiện đang căn hàm chính. Đây là bằng chứng về thời điểm sao lưu. Chưa thể gán hai khối trên cho hai chiều biến đổi cụ thể hoặc kết luận về VNS B11. `ivn/bite.py::align_bite` kiểm `T_bite_to_cbct` và `T_lower_to_cbct` bằng `assert_rigid`. Cần landmark độc lập và hai phép quay dịch không giao hoán để xác nhận chiều, gốc và thứ tự. Tương tự, bảy trường 8 byte của `SDrillStopInfo` 0x14097a690 chỉ cho biết bố cục, chưa xác định đơn vị hay thông số kit.

**Mã răng.** Switch 0x1409b22e0 đi từ răng cối ba trên phải tới trên trái, rồi dưới trái tới dưới phải. `ivn/nav_export.py:151–159,577–581` kiểm FDI và đổi theo góc phần tư q, vị trí n bằng (9−n,8+n,25−n,24+n). Probe đủ 32 FDI trả 32 mã khác nhau. Tám mốc 18,11,21,28,38,31,41,48 cho 1,8,9,16,17,24,25,32.

`mouthtwin/src/features/pipeline/model/segModel.ts:84–89` đếm n tăng từ 1 đến 8 trong cả bốn góc. Cùng số 1 ở đó nghĩa là FDI 11, còn switch BSR dùng cho FDI 18. So đủ dãy, có 16/32 vị trí khác nhau ở góc 1 và 3. `dentistry-implant-planner/dentistry/toothfairy3.py:152–172` tách sáu nhãn đệm. `Dental-Segment/code/nnUNetTrainer_noMirror.py:19–29` tắt lật ảnh. `DENTEX/HierarchialDet-InitialPhase-Docker/hierarchialdet/head.py` và `HierarchicalDet/hierarchialdet/head.py` dòng 319–334 tách logits góc phần tư và thứ tự. Ghi rõ hệ mã ở adapter rồi kiểm qua FDI. Chưa phát hiện lỗi đánh số trên luồng xuất đang dùng.

## Giới hạn và bàn giao

Giữ BSR làm chuẩn mô tả hành vi. Ưu tiên kiểm độc lập cách xét đủ ba đoạn của DentCraft cho trường hợp suy biến. Chưa đo tốc độ đối đầu hoặc chạy binary BlueSky. Không đổi runtime, tracker, preset, contract, điều kiện G1–G3 hay trạng thái phê duyệt. Chỉ chạy probe tổng hợp và kiểm tài liệu. Không chạy toàn bộ pytest hoặc hai ca Slicer trong lần tiếp tục này. Chờ kiểm chéo độc lập, chưa có nghiệm thu lâm sàng.

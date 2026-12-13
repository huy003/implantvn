# EXHAUST-BLUE · Từ nghiên cứu đến lộ trình ImplantVN V2

**R-34 · 13/12/2026 · main `6617bd7` + bản chụp R-25 · Chờ kiểm chéo độc lập**

**101 ID duy nhất** từ 19 JSON trên main và một JSON R-25 ngoài nhánh. **A có 60 mục** cần viết code hoặc kiểm chứng (19 P0, 23 P1, 18 P2). **B có 41 mục** giữ thiết kế hiện tại. Đề xuất bắt đầu bằng V2-01, V2-03 và V2-05. Kết quả đo hình học của V2-01 là đầu vào của V2-02 và V2-04.

[Tracker](BSR_OSS_EXHAUSTION_TRACKER.json) lưu từng quyết định tại `exhaust_gap_backlog.gaps`. `source_status` giữ 3 OPEN, 5 REVIEW và 93 null do nguồn không ghi trạng thái. Nhóm A/B và ưu tiên là đề xuất R-34, không sửa mức gốc hoặc tự đóng gap. Các mã V2 bên dưới chưa được giao trên TASK_BOARD.

| Phạm vi | Kết quả kiểm kê |
|---|---|
| Manifest BSR | 5.347 lớp + 15.647 hàm = 20.994/20.994 khóa từ L2 (100,00%). Đếm tiền tố ghi chú cho 18.736 L2 và 2.258 L3, không còn khóa dưới L2. |
| [R-33 kiểm lại R-29](R-33_verify_r29_347.md) | 347/347 qua fn-dump, 302 L2 + 45 L3 chuyển thành 98 L2 + 249 L3. Đã tính 204 mục nâng mức trong manifest. R-34 đối chiếu lại SHA-256 của shard và ghi chú theo thứ tự 347 khóa, cả hai khớp JSON R-33. |
| Phạm vi triển khai | L2/L3 ở đây đo độ sâu nghiên cứu tĩnh. Giữ riêng [mức triển khai](../PARITY_BACKLOG.md), ba thiếu hụt ngoài BSR/OSS và nghiệm thu lâm sàng. R-34 chỉ sửa tài liệu. |

## Cách giao việc

- **P0** xử lý khả năng trả sai phép đo, nhầm dữ liệu hoặc bỏ sót va chạm trước khi dựa vào đầu ra. **P1** kiểm chứng và nối luồng chính sau khi có các chốt P0. **P2** đối chiếu thuật toán và tính năng mở rộng. Lặp lại kiểm tra phụ thuộc khi đầu vào đổi.
- Mọi WP code kiểm tình trạng hiện hành trước khi sửa. Đối chiếu công thức BSR và OSS trên cùng đầu vào, ghi sai số, thời gian, bộ nhớ. Chỉ đổi thuật toán khi có bằng chứng. Nối kết quả đã kiểm vào pipeline và Slicer. Cột OSS nêu tệp so sánh gần nhất theo chức năng, không khẳng định có bộ giải hoặc codec tương đương.
- Giữ CBCT_LPS (mm), đổi hệ qua `ivn/frames.py`, `assert_rigid`, G1–G3 và ReviewGraph. Thiếu dữ liệu trả lỗi hoặc UNKNOWN. Ước lượng hiển thị phải có nhãn ESTIMATED. Hằng BSR chỉ là quan sát, mọi preset cần nguồn `bsr_observed` và bác sĩ xác nhận.
- Với WP sản phẩm, yêu cầu contract độc lập, phantom có đáp án, thử hai phía biên và nhiều pose. Chạy pytest và luồng PythonSlicer UTF-8 trên cả `real_lower`, `real_upper` cho WP liên quan. Bác sĩ nghiệm thu riêng. Các phép thử dưới đây là yêu cầu bàn giao, số đo cũ được dẫn theo nguồn.

## A · WP kỹ thuật đề xuất

Đường dẫn `ivn/` và `slicer/` tính từ gốc ImplantVN, `opensource/` từ thư mục implant. Mỗi dòng nêu một điểm vào BSR. VA khác, giới hạn và phép kiểm gốc tra theo ID ở bảng nguồn cuối tài liệu. EXE là BlueSkyPlan, CAD là BSP_CAD, Worker là BSPWorker, Launcher là BlueSkyLauncher, SP là Splint, XN/NV/MN lần lượt là XNav, Navident và Mininavident.

### V2-01 · P0 · Tính khoảng cách và kiểm lưới (3)

Kiểm cả hai API khoảng cách và topology trước khi dùng kết quả cho mão hay máng.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R-17-05`<br>`Worker!140087810` | `ivn/mesh_selfint.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/bvh.rs` | So cặp tam giác với vét cạn khi tia có t âm, trúng đỉnh chung hoặc đồng phẳng. Phân biệt đường thẳng với tia, loại ID không hợp lệ. |
| `R-19-01`<br>`EXE!140942940` | `ivn/mesh_offset.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/bvh.rs` | Tái hiện 6/39 cấu hình lỗi của unsigned_distance_to_mesh và min_unsigned_distance_to_mesh. So ba hình chiếu đoạn, kể cả cạnh dài 0, hoán vị A=B≠C và trộn mặt tốt/xấu. Giữ cổng lưới kín. |
| `R33-03` · REVIEW<br>`EXE!1404e5510` | `ivn/ios_close.py`<br>`ivn/mesh_ops.py`<br>`ivn/mesh_selfint.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/fill.rs`<br>`opensource/DentCraft/crates/dentcraft-mesh/src/topology.rs` | Truy nhánh quạt n mặt và tam giác hóa n−2 trên vòng lõm. Kiểm hướng, tự giao và hai khối chung một đỉnh bằng mesh_topology_report dù mọi cạnh có hai mặt. |

#### Kết quả V2-01 ngày 14/12/2026 · chờ kiểm chéo độc lập

- **R-17-05.** Worker `140087810` nhận biên barycentric và có thể ghi `t < 0`. Với `TriangleBVH.intersections`, đường thẳng giữ mọi t, tia giữ t ≥ 0, đoạn giữ 0 ≤ t ≤ 1. Mỗi mặt trúng giữ ID riêng. Đường nằm trong mặt phẳng không có giao cắt ngang duy nhất. Phép chiếu theo trục chính tham khảo DentCraft `bvh.rs`. Khi dấu sát sai số làm tròn, tính lại bằng phân số chính xác của đầu vào. Khi kiểm mảnh vá, `check_patch=True` xét cả cặp chung đỉnh và kiểm diện tích chồng đồng phẳng theo trục phân tách. Mặc định vẫn báo ứng viên đồng phẳng riêng.
- **R-19-01.** EXE `140942940` có thể chọn BC dài 0 khi AB và AC hòa. Ở IVN cũ, cạnh AB dài 0 có thể gây 0/0. Bản mới chiếu vào mặt nếu ở trong, so ba đoạn đóng với đầu mút khi cạnh co thành điểm. Giữ kiểm diện tích và hướng của lưới kín. VTK kiểm giới hạn theo số nút lấy mẫu vì không cung cấp số cặp trong locator.
- **R33-03.** EXE `1404e5510 → 1404e8de0` gọi `1404ea440` rồi `140302f90` với refine bật. Đường CAD riêng `1801faef0 → 1801f9d90 → 1801fbe60 → 1801f73b0` truyền cờ thứ 3/4 bằng 0/1 (PE tại `1801fb733`, `1801fa88f`, `1801fd10c`). Khi n ≥ 4, có hai đỉnh không kề bằng nhau ở ít nhất một tọa độ float thì chọn quạt n mặt, ngược lại đi qua `180209f20` và `18021b650` trả n−2. Điều kiện này có thể chọn quạt trên vòng lõm nằm ngang. IVN dùng quạt cho vòng lồi, cắt tai cho vòng lõm ở nhánh NumPy, kiểm chồng sau vá cả VTK và quy hoạch động. Báo riêng số đỉnh thắt bằng số quạt rời quanh đỉnh. Giữ nghĩa `is_watertight` theo cạnh, dùng `is_closed_manifold` để xét cả đỉnh.
- **Nguồn.** Đối chiếu tĩnh SQLite, bảng gọi và PE 5.1.1.1 từ kho BlueSky. SHA-256 của ba binary khớp inventory. Chưa chạy ứng dụng BlueSky. DentCraft `70882f9` (MIT), xem `THIRD_PARTY.md`. Không đổi trạng thái nguồn R-34.

| Phép thử tổng hợp | Đáp án giải tích hoặc vét cạn | Đo trên IVN |
|---|---|---|
| Hoán vị R-19, 3 tư thế | 36 × 1 mm và 3 × √3,25 mm | Gốc 6 NaN và 6 lỗi min, sau sửa cả hai API đúng 39/39 |
| Lưới trộn, 24 phép cứng ngẫu nhiên (seed 147) | Cực tiểu trên đỉnh, đoạn, mặt | 480 điểm, sai số lớn nhất 4,27 × 10⁻¹⁴ mm (làm tròn lên) |
| Ba seed, mỗi seed 42 tam giác, 15 đường × 3 miền t | Giải hệ tuyến tính từng mặt, vét cạn 861 cặp/seed | Trùng ID và cặp cắt. Thử thêm 2.000 đoạn xiên chạm biên chung ở t = 1 đều giữ hai ID |
| Vòng chữ C 8 đỉnh, lăng trụ cao 2 mm | 10 mm² mỗi nắp, 20 mm³ | Quạt 8 mặt có 3 mặt đảo, tổng diện tích 18,5 mm², 7 cặp chồng. Cắt tai và quy hoạch động 6 mặt đạt 10 mm², 0 cặp chồng |
| Hai tứ diện chung đúng một đỉnh | 0 cạnh biên, 1 đỉnh thắt | Đúng 0 và 1, IOS và offset đều từ chối |
| G1–G3 theo `test_audit_a1121_22.py` | 1 cặp gần phẳng, 0 cặp mới gốc–gốc, thành 2,59 mm dưới 2,60 mm | 15/15 qua kể cả hai phía của ngưỡng |

**PythonSlicer 3.9.10, VTK 9.2, UTF-8 trên macOS.** Dùng `bench_a11_21_guide_speed.prepare` và `guide_pipeline.close_research_scan` quanh vị trí mô phỏng với vỏ 3,2 mm. Đo lại ở trọng tâm 32 mặt cách đều theo ID, tia từ 1 mm dọc pháp tuyến về từng trọng tâm, đối chiếu cặp cắt với `check_patch=True`. RSS đỉnh cả tiến trình khoảng 1.518 MiB. Thời gian một lượt có tải pytest đồng thời, chỉ để tham khảo.

| Ca nội bộ | Đóng IOS | Mặt | Biên / thắt / tự giao mới | max khoảng cách tới mặt (mm) | Dựng BVH và 32 tia | Truy vấn 32 mặt VTK / BVH / NumPy |
|---|---:|---:|---|---:|---:|---|
| real_lower | 17,934 s | 160.720 | 0 / 0 / 0 | 7,95 × 10⁻¹⁵ | 1,084 s | 0,181 / 1,051 / 1,968 s |
| real_upper | 13,335 s | 94.592 | 0 / 0 / 0 | 1,64 × 10⁻¹⁴ | 0,768 s | 0,195 / 1,189 / 0,904 s |

Hai ca đều trúng 32/32 mặt đích, min 0 mm và cùng 0 cặp giao trong truy vấn. VTK/BVH giữ 3.129 và 2.360 ứng viên đồng phẳng, lưới băm chia nhỏ hộp bao còn 2.678 và 2.322. Số ứng viên phụ thuộc cách chia hộp. Giữ VTK cho truy vấn nhỏ khi phù hợp, dùng BVH để tránh chia quá nhiều mảnh khi kích thước mặt chênh lớn. Kết quả chỉ ở mức ESTIMATED, chưa nghiệm thu Windows hay lâm sàng.

### V2-02 · P0 · Mão sau va chạm (4)

Dùng kết quả V2-01. Đo thời gian phát hiện va chạm (M1) riêng với kiểm biến dạng bờ (M2). Chỉ trả hình học đã đo lại sau ghép.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R-12-03`<br>`CAD!18024b3b0` | `ivn/crown.py`<br>`ivn/crown_eval.py` | `opensource/DentCraft/crates/dentcraft-design/src/contacts.rs` | Phân biệt cờ ComputeContact, GJK và khoảng hở thực. So một răng với hai răng đổi thứ tự, nửa offset, ID thiếu và xuyên sau dịch. |
| `R-12-04`<br>`Worker!1400ecaf0` | `ivn/crown_tibase.py`<br>`ivn/mesh_decimate.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/topology.rs` | Đảo thứ tự toán hạng và số luồng cho PlaneCut, MeshCut, Boolean, refine. Ghi bước lỗi, Euler và thể tích khi lồng, rời, chung cạnh, đồng phẳng. |
| `R-17-06`<br>`CAD!18003d3f0` | `ivn/crown_eval.py`<br>`ivn/crown.py` | `opensource/DentCraft/crates/dentcraft-design/src/contacts.rs` | Tách cờ contact tắt và ID sai khỏi khoảng xuyên. So hộp xoay chạm, hở, xuyên và mặt hở với khoảng cách bề mặt thật. |
| `R-25-01`<br>`CAD!180108510` | `ivn/crown.py`<br>`ivn/crown_bottom.py`<br>`ivn/crown_eval.py` | `opensource/DentCraft/crates/dentcraft-design/src/crown.rs`<br>`opensource/DentCraft/crates/dentcraft-design/src/contacts.rs` | Giữ M2 mở. Lưu bờ gốc, tách pose và biến dạng, báo tổng dịch/co. Ghép lại rồi đo khe hai chiều, thành, xuyên và manifold. Vòng 7/11 phải có 18 mặt nếu ghép kiểu DentCraft. |

### V2-03 · P0 · Catalog, ống dẫn và kit (6)

Giữ bản ghi gốc khi mở ca. Hiện sai khác từng trường và khóa đầu ra phụ thuộc nếu không xác minh được.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R11-HANDPIECE-PRESET`<br>`handpieces.xml` | `ivn/catalog.py`<br>`ivn/guide.py` | `opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts` | Ràng buộc tay khoan với cặp chiều dài ngắn/dài có nguồn. Thử đảo cặp, thiếu tay khoan và đổi kit. Không lấy giá trị UI làm độ sâu. |
| `R-21-02`<br>`EXE!140d477b0` | `ivn/case_store.py`<br>`ivn/catalog.py`<br>`ivn/multi_implant.py` | `opensource/dentistry-implant-planner/dentistry/implants.py` | Khi mở ca, đối chiếu kích thước scanbody và sleeve với phiên bản catalog. Thử thiếu ref và đổi kích thước. Báo lệch, không tự ghi đè. Mở rộng ở R-26-01. |
| `R-25-03`<br>`EXE!14025d990` | `ivn/guide_body.py`<br>`ivn/guide.py`<br>`ivn/catalog.py` | `opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts` | Ghi nguồn chiều cao lip riêng/chung và cờ, kiểm lưu rồi nạp lại khi thiếu, âm, 0, dương. Tách chiều cao khỏi bề rộng hướng kính và gap. |
| `R-26-01`<br>`EXE!14096d9e0` | `ivn/multi_implant.py`<br>`ivn/safety_link.py`<br>`ivn/catalog.py` | `opensource/dentistry-implant-planner/dentistry/implants.py` | Mở rộng R-21-02 sang implant, abutment và pin. So chóp, cổ theo version và chiều dài khi nạp catalog_ref. Thử bỏ catalog_item, báo từng sai khác, không sửa plan. |
| `R-26-02`<br>`EXE!1407ebe50` | `ivn/catalog.py`<br>`ivn/guide.py`<br>`ivn/guide_pipeline.py` | `opensource/dentistry-implant-planner/dentistry/implants.py`<br>`opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts` | Biểu diễn tập implant tương thích từng kit, kiểm toàn plan trước dựng. Thử mất kit cũ và chỉ khớp một phần. Không tự dùng kit hiện tại. Xác minh helper 1407eb900. |
| `R33-01` · REVIEW<br>`EXE!1405db110` | `ivn/guide.py`<br>`ivn/guide_body.py`<br>`ivn/guide_pipeline.py` | `opensource/Dental-CBCT-Viewer/src/core/guideBuilder.ts` | Truy thời điểm nạp và ghi đè SleeveSpec. So bộ chung 9/4,95/6,95/4 với đường kính ngoài 4,95+2h khi h=1 và h khác 1. Tách lòng, gap và thành. |

### V2-04 · P0 · Va chạm và hướng hàm (2)

Dùng kết quả V2-01 và V2-03. Đổi hàm, pose hoặc kit phải vô hiệu kết quả cũ và đo lại trước xuất.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R16-GUIDE-SLEEVE-MODEL-COLLISION`<br>`EXE!140b2f340` | `ivn/guide.py`<br>`ivn/guide_pipeline.py` | `opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts` | Nối sleeve_clearance_to_mesh với mô hình khi đổi pose và trước xuất. Thử chạm, xuyên, hở, mô hình thiếu. Không có số đo phải báo UNKNOWN dù cảnh báo UI tắt. |
| `R31-03` · OPEN<br>`EXE!140275540` | `ivn/guide_pipeline.py` | `opensource/Dental-CBCT-Viewer/src/core/implantGeometry.ts` | Kiểm dấu PCA theo hàm khai báo với hướng implant và model. Thử hai hàm, đảo trục, thiếu nhãn và tỷ phần z>0,1 sát 0,3/0,7. Cảnh báo để xác nhận, không tự đổi hàm. |

### V2-05 · P0 · Nhãn, trạng thái và dữ liệu cũ (4)

Kiểm tra danh tính, phiên xử lý và kết quả cuối trước khi chuyển từ giao diện sang kế hoạch.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R-19-04`<br>`EXE!140557390` | `ivn/frames.py`<br>`slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py` | `opensource/Dental-CBCT-Viewer/src/core/implantGeometry.ts` | Tách giảm tần suất vẽ khỏi chốt pose cuối. Đổi DPI, nhả ngay trước mốc thời gian và Undo. So transform và kết quả phụ thuộc sau từng sự kiện. |
| `R-20-05`<br>`EXE!140835920` | `ivn/seg_runner.py`<br>`slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py` | `opensource/SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py` | Hủy có thể báo 100/100. Thử hủy cuối, hết bộ nhớ, lỗi tensor và cache cũ. Chỉ dùng volume đã kiểm đúng phiên, không ánh xạ mã lỗi giữa runner. |
| `R-25-04`<br>`EXE!140845040` | `ivn/fdi_assign.py`<br>`ivn/planner.py` | `opensource/ToothSeg/toothseg/toothseg/postprocess_predictions/assign_majority_tooth_labels.py` | Lưu mọi ứng viên implant kèm hệ mã. Đảo thứ tự nút và kiểm d=T, cờ tắt. Báo mơ hồ thay vì lấy lần ghi cuối hoặc nhãn instance. |
| `R-25-06`<br>`EXE!140847b80` | `ivn/fdi_assign.py` | `opensource/ToothSeg/toothseg/datasets/toothfairy2/gt_instances.py` | Loại trùng và khác hàm trước đếm. Kiểm Universal 1/15/16/17/18/32, ngoài miền và nơi dùng cả hai danh sách. Không lấy số FDI liền nhau làm láng giềng. |

### V2-06 · P1 · Khởi tạo, đăng ký và bite (8)

So sai số trên landmark độc lập, độ ổn định và thời gian với cùng bộ cặp. Duy trì kiểm tra rigid và nghiệm cạnh tranh.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R-12-05`<br>`Worker!140047b00` | `ivn/reg.py`<br>`ivn/reg_auto.py` | `opensource/Dental-CBCT-Viewer/src/core/registration.ts` | Đối chiếu SAC → ICP scanbody đối xứng, thiếu mặt và đảo normal. Dùng R-17-01 để kiểm score và tái hiện nhánh thất bại. |
| `R-12-06`<br>`Launcher!1403c00a0` | `ivn/bite.py`<br>`ivn/reg.py` | `opensource/SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py` | So ICP plane-plane của Launcher ở cả hai hàm với pose biết trước. Kiểm mất một hàm và vùng bite ngắn. |
| `R14-REG-TOOTH-ID-INIT`<br>`EXE!140b6bb90` | `ivn/reg_auto.py`<br>`ivn/reg.py` | `opensource/SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py` | Tạo ứng viên từ ít nhất ba tâm răng cùng mã trên IOS và CBCT rồi crop. Thử sai một răng, thẳng hàng, thiếu nhãn và nhầm hàm. |
| `R14-REG-ROTATION-PENALTY`<br>`EXE!140b6a910` | `ivn/reg.py`<br>`ivn/reg_stability.py` | `opensource/Dental-CBCT-Viewer/src/core/registration.ts` | So có và không phạt xoay quanh khởi tạo đúng và sai. Đo lỗi pose ở hai phía các mốc quan sát, không nới QC. |
| `R-17-01`<br>`Worker!14003bbe0` | `ivn/reg.py`<br>`ivn/margin_line.py` | `opensource/DentCraft/crates/dentcraft-design/src/margin.rs` | Bổ sung R-12-05. Đối chiếu chiếu có dấu, che biên dài theo số đỉnh và hạng 5–95%. Thử hai lỗ, winding đảo, mẫu rỗng, đồng hạng và hai đầu đóng 0,60/0,95. |
| `R-17-02`<br>`Worker!140049420` | `ivn/reg.py`<br>`ivn/reg_auto.py` | `opensource/Dental-CBCT-Viewer/src/core/registration.ts` | So dịch tâm hộp với centroid khi đổi mật độ B, kiểm cạnh quanh 40° và bước voxel A phụ thuộc B. Báo số keypoint và lỗi rigid. |
| `R-17-03`<br>`Worker!14004a4c0` | `ivn/reg.py`<br>`ivn/reg_auto.py` | `opensource/Dental-CBCT-Viewer/src/core/registration.ts` | Kiểm SHOT và lân cận bằng NaN riêng từng bin, trục và xyz. So điều kiện nghiêm của heap với reciprocal tại bán kính, hòa và k lớn hơn số mẫu. |
| `R-17-04`<br>`Worker!140047b00` | `ivn/reg.py`<br>`ivn/reg_stability.py` | `opensource/SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py` | Thử SAC thất bại vẫn vào ICP, thiếu cặp, LLS phẳng, MSE trước bằng 0 và hết lượt. Kiểm thứ tự nhân, hạng và chirality, không tự nhận hội tụ. |

### V2-07 · P1 · Đường hoàn tất và đáy mão (6)

Đối chiếu trên cùng lưới, ghi ID, khoảng cách hai chiều, topology và thời gian. Chạy lại V2-02 khi đổi đường biên.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R-12-01`<br>`CAD!1800bc070` | `ivn/margin_line.py`<br>`ivn/crown_bottom.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/path.rs` | So Gaussian, chi phí đỉnh đến và phục hồi khi greedy kẹt. Với vòng lõm, điểm lặp và hai lá sát nhau, đo Hausdorff và số thành phần. |
| `R-12-02`<br>`CAD!1800fc800` | `ivn/crown_bottom.py` | `opensource/DentCraft/crates/dentcraft-design/src/inner.rs` | So seed do caller truyền với mọi scalar ≤0 trên lưới phẳng xoay và tam giác tù. Kiểm trùng seed, ID lỗi và mẫu số suy biến. |
| `R-17-07`<br>`CAD!1800e1550` | `ivn/margin_line.py` | `opensource/DentCraft/crates/dentcraft-design/src/margin.rs` | Thử ghép waxup lệch π với số điểm chẵn/lẻ và trục đối song song. Kiểm vòng kín khi quay chung và hòa độ cao. |
| `R-17-08`<br>`CAD!1800d3180` | `ivn/margin_line.py`<br>`ivn/crown_bottom.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/region.rs` | Theo dõi ID gần nhất khi hòa, index âm dù khoảng cách hữu hạn và thay topology sau clean. Kiểm giao tuyến hở, lồng và khe hẹp. |
| `R-17-10`<br>`CAD!18009d850` | `ivn/margin_line.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/path.rs` | So seed GW với vét cạn ở n=9, 10 và trên 10.000. Ghi seed hợp lệ bị bỏ qua do ngân sách floor(n/10) và chặn danh sách rỗng. |
| `R-25-02`<br>`CAD!18004c3e0` | `ivn/margin_line.py`<br>`ivn/crown_bottom.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/region.rs` | Chọn cell khi cả ba scalar hữu hạn ≤0. Thử bit ID 31/32, 0 và số dương kế tiếp. Kiểm riêng giao tuyến rỗng, hở, nhiều thành phần và tính đơn của vòng. |

### V2-08 · P1 · Tiền xử lý và đường viền máng (4)

Đo sai lệch sau đóng, loại undercut và bám mặt. Chạy lại V2-04 sau mọi thay đổi.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R11-GUIDE-CURVE-SUGGEST`<br>`EXE!140276f50` | `ivn/guide_pipeline.py`<br>`ivn/guide_window.py` | `opensource/Dental-CBCT-Viewer/src/core/guideBuilder.ts` | Gợi ý đường theo nướu và số răng mở rộng từng phía. Thử mất răng đầu cung, vòng tự cắt và sửa tay. |
| `R-12-07`<br>`Launcher!1403f01c0` | `ivn/insertion.py`<br>`ivn/guide_hug.py` | `opensource/DentCraft/crates/dentcraft-design/src/inner.rs` | Đo lại bề mặt sau block-out, giảm mặt và làm khít trên lõm, khóa biên và nếp gấp. Kiểm tự giao cả khi bản đồ undercut hợp lệ. |
| `R14-GUIDE-COMPONENT-FILTER`<br>`EXE!140b585d0` | `ivn/guide_body.py`<br>`ivn/mesh_ops.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/topology.rs` | So drop_thin_islands với lọc theo số mặt. Thử hai khối ngang nhau và mảnh nhỏ sát sleeve. Báo số mảnh, không tự xóa theo mốc 50%. |
| `R-27-02`<br>`EXE!140c527e0` | `ivn/margin_line.py`<br>`ivn/guide_pipeline.py` | `opensource/DentCraft/crates/dentcraft-design/src/margin_smooth.rs` | Lọc theo điểm cuối được giữ phải bảo toàn cặp điểm–vector. Với x=0/0,30/0,31/0,62 so ID điểm 0/2/3 và vector 0/1/2. Kiểm sau quay và dịch. |

### V2-09 · P1 · Dữ liệu ảnh và phân đoạn (3)

Kiểm chứng affine, kiểu nhãn, ROI và sai số sau đổi hướng trước khi dùng cho đăng ký.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R11-DICOM-GANTRY-TILT`<br>`EXE!140ad1cd0` | `ivn/geom/dicom_io.py` | `opensource/Dental-CBCT-Viewer/src/core/dicomLoader.ts` | Đối chiếu resample gantry nghiêng trên phantom có landmark và spacing bất đẳng hướng. Giữ từ chối nếu affine hay sai số chưa kiểm được. |
| `R15-SEG-ARCH-ORIENT-CROP`<br>`EXE!14147c4c0` | `ivn/seg_runner.py`<br>`ivn/seg_post.py` | `opensource/Dental-CBCT-Viewer/src/core/toothSetup.ts` | So căn hướng cung và cắt đế với đầu vào nguyên khi thiếu nhãn. Thử quay, lật, đế dày và kiểm bảo toàn trái/phải. |
| `R33-02` · REVIEW<br>`EXE!140d749e0` | `ivn/seg_post.py`<br>`ivn/pano.py` | `opensource/Dental-CBCT-Viewer/src/core/measureStats.ts` | Xác minh tín hiệu từ hai helper trước khi chọn điểm. Thử dãy >0,1f dài nhất hòa lấy đầu, chẵn lấy giữa thấp, float kề và mẫu cuối. Không đổi mốc sang HU. |

### V2-10 · P1 · Đặt implant và kiểm mão gợi ý (2)

Dùng kết quả V2-05, V2-06 và V2-09. Đo lỗi pose theo seed, ghi đường gọi thực tế và giữ bác sĩ chọn.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R11-CROWN-SIZE-GUARD`<br>`EXE!1414444d0` | `ivn/crown.py`<br>`ivn/crown_eval.py` | `opensource/Dental-CBCT-Viewer/src/core/toothSetup.ts` | Kiểm từng chiều và độ dời của mão tự sinh ngay hai phía biên preset. Chặn hình học hỏng và ghi lý do, không tự co cho vừa. |
| `R15-AUTOPLAN-UI-BRANCH`<br>`EXE!1406d5470` | `ivn/plan_default.py`<br>`ivn/plan_refine.py`<br>`ivn/vns_refine.py` | `opensource/dentistry-implant-planner/dentistry/plan_safety.py` | Truy UI tới VNS và phạt voxel. So với K15 cùng seed khi đổi gain. Tách thử nghiệm R11 khỏi đường UI này, giữ loại phạt mật độ chưa chuẩn hóa khỏi quyết định. |

### V2-11 · P2 · Đối chiếu thuật toán CAD (8)

Đo theo nhiều độ phân giải và kích thước lưới. Chỉ thay thuật toán khi có lợi thế đo được và không giảm độ chính xác.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R-13-06`<br>`SP!1403da610` | `ivn/seg_post.py` | `opensource/ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py` | So truyền nhãn gần nhất bằng khoảng cách bình phương với vét cạn khi hai seed hòa, mask rỗng, một cột và vượt uint16. Không thay SDF có dấu. |
| `R14-GUIDE-OPEN-TUBE`<br>`EXE!140eb10a0` | `ivn/guide_body.py`<br>`ivn/guide.py` | `opensource/Dental-CBCT-Viewer/src/core/guideBuilder.ts` | Thử ống chữ C theo cửa góc trên nhiều hướng chèn, đo thành và liên thông tại hai mép. Giữ chặn xuất khi chưa kiểm được. |
| `R-20-03`<br>`EXE!140eae0c0` | `ivn/guide_body.py`<br>`ivn/sdf_vtk.py` | `opensource/DentCraft/crates/dentcraft-design/src/inner.rs` | Đối chiếu phân lớp theo 0,49h với block-out cùng spacing. Thử 0/1/9/10/20 cột có dữ liệu, span sát 1 và hướng chèn nghiêng. Không giả định SDF tương đương. |
| `R-21-01`<br>`CAD!1801b7a50` | `ivn/margin_line.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/path.rs` | So HC chống co với Jacobi trên vòng tròn, đo bán kính theo R′=R·(1−(1−k)²) và lệch mặt. Bộ 10/5/6,0 chưa xác nhận. |
| `R-22-01`<br>`SP!1403ee000` | `ivn/bite.py`<br>`ivn/guide_body.py`<br>`ivn/mesh_offset.py` | `opensource/DentCraft/crates/dentcraft-design/src/inner.rs` | Đối chiếu giãn D rồi trừ hàm đối bằng SDF trên hai mặt phẳng có khe biết trước. Kiểm thành và xuyên sau cắt. Chưa chuyển mặc định Splint sang guide. |
| `R-22-02`<br>`SP!1405eb1c0` | `ivn/mesh_offset.py`<br>`ivn/sdf_vtk.py` | `opensource/DentCraft/crates/dentcraft-design/src/inner.rs` | So dexel ellipsoid H=D, R=D+0,51/res hoặc 0,5/res với SDF trên tấm và cầu. Đo sai số, bộ nhớ và thời gian khi đổi res. |
| `R-25-07`<br>`CAD!180042f90` | `ivn/mesh_decimate.py`<br>`ivn/crown_tibase.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/decimate.rs` | Đo biến dạng bờ trước Boolean với cosine 0,1/0,2 và độ thẳng 0,999, cost=T và P>0 khi K=E. Giữ kiểm topology, diện tích, sai số. |
| `R31-01` · OPEN<br>`EXE!140aa34c0` | `ivn/canal.py` | `opensource/Dental-CBCT-Viewer/src/core/archCurve.ts` | Đối chiếu riêng slot 12/13 giữ 0<t<1, batch từ 0 và clip hai đầu. Tái kiểm 157 đoạn ×64 bước, chênh báo cáo 4,644×10⁻⁶ mm. Giữ đường chính. |

### V2-12 · P2 · Gợi ý vị trí và tương tác (8)

Thử trên giao diện với dữ liệu đã xác minh. Tách gợi ý khỏi kết quả bác sĩ xác nhận.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R11-AUTOPLAN-CENTERING`<br>`EXE!141438510` | `ivn/plan_default.py`<br>`ivn/planner.py` | `opensource/dentistry-implant-planner/dentistry/ridge.py` | Thử căn giữa sống hàm bằng hai tia và giới hạn xương trên sống đối xứng, lệch, thiếu một giao. Chỉ thêm ứng viên sau so sánh với nhánh UI của R15-AUTOPLAN-UI-BRANCH. |
| `R11-AUTOPLAN-INCLINATION`<br>`EXE!14145ca80` | `ivn/vns_refine.py` | `opensource/dentistry-implant-planner/dentistry/ridge.py` | Đối chiếu góc theo profile dọc trục với gradient đã biết. Xác minh thứ tự cửa sổ độ sâu và độ nhạy với gain trước khi dùng. |
| `R11-MISSING-TEETH-COUNT`<br>`EXE!14143d420` | `ivn/fdi_assign.py` | `opensource/dentistry-implant-planner/dentistry/arch.py` | Ước lượng số vị trí trống từ khoảng cách và bề rộng. Thử mất liền kề, đổi hàm và bảng chưa rõ nguồn. Hiện mơ hồ. |
| `R11-AUTO-IMPLANT-FROM-CT-TEETH`<br>`EXE!14084fc10` | `ivn/planner.py`<br>`ivn/fdi_assign.py` | `opensource/dentistry-implant-planner/dentistry/arch.py` | Chỉ gợi ý vị trí từ răng CT khi đủ nhãn cùng hàm. Thử nhãn trùng, danh sách rỗng và đảo thứ tự. Không tự đặt khi mơ hồ. |
| `R-21-04`<br>`EXE!1402f15f0` | `ivn/mesh_ops.py` | `opensource/DentCraft/crates/dentcraft-mesh/src/region.rs` | Thử chọn vùng bằng BFS theo bán kính và loại mặt sau trên hai lá gần nhau. So với vùng liên thông và kiểm ID biên trước chỉnh. |
| `R-22-03`<br>`SP!1406c6b20` | `ivn/mesh_ops.py`<br>`ivn/guide_hug.py` | `opensource/DentCraft/crates/dentcraft-design/src/contacts.rs` | Thử biến dạng cục bộ cos²(πt/2), t=d²/R², tâm 1 và biên 0. Khóa ngoài vùng, đo lại thành và tự giao. Không gán hệ số +1a0h chưa rõ. |
| `R31-02` · OPEN<br>`EXE!140d4e2d0` | `ivn/pano.py`<br>`slicer/ImplantVN/ImplantVNLib/logic/pano_step.py` | `opensource/Dental-CBCT-Viewer/src/core/archDetect.ts` | So trung vị từng trục của mẫu int16 (>527 khi trị tuyệt đối dx lớn hơn trị tuyệt đối dy, còn lại >749, giữ v≥μ+0,1σ) với tâm MIP và điểm nhập tay. Thử đổi hướng tại đường chéo, gain, σ=30 và mẫu rỗng. Ghi nguồn hiệu chuẩn. |
| `R32-01` · REVIEW<br>`EXE!1409e05b0` | `ivn/geom/dicom_io.py`<br>`slicer/ImplantVN/ImplantVNLib/logic/layers.py` | `opensource/Dental-CBCT-Viewer/src/core/volume3DPreset.ts` | Đối chiếu thu hẹp cửa sổ ở hai biên trên Slicer. Kiểm width=0 và tâm sát biên. So hash voxel và phép đo trước/sau, chỉ đổi hiển thị. |

### V2-13 · P2 · Trao đổi dữ liệu nghiên cứu (2)

Kiểm đọc lại schema và frame bằng bộ đọc độc lập. Chỉ dùng dữ liệu tổng hợp, giữ chặn gói hãng.

| Gap và nguồn | File đích | File đối chiếu | Hành vi và phép kiểm |
|---|---|---|---|
| `R11-COORD-EXPORT`<br>`EXE!1404d3ec0` | `ivn/nav_export.py`<br>`ivn/frames.py` | `opensource/Dental-CBCT-Viewer/src/core/fiducials.ts` | Đối chiếu GPI với tọa độ marker qua hai pose đã biết và nghịch đảo. Tách schema, từ chối thiếu marker hoặc frame. |
| `R-13-02`<br>`XN!1405daadd` | `ivn/nav_export.py` | `opensource/Dental-CBCT-Viewer/src/core/planIO.ts` | Sửa chú thích và kiểm descriptor độc lập. ImplantPB 3–5 là double, PlanPB có 47 trường tới tag 49. Phân biệt khai báo và trường phát, OSS chỉ đối chiếu version. |

## B · Giữ nguyên thiết kế

Những quyết định này bảo vệ một bất biến, tránh suy diễn từ BSR hoặc giữ phạm vi một răng. REVIEW vẫn cần kiểm chéo. Chỉ xét lại khi có bằng chứng giải quyết lý do ở cột phải.

| Gap và nguồn | Lý do không đổi code |
|---|---|
| `R11-DICOM-MISSING-SLICE`<br>`EXE!140ad1cd0` | Giữ từ chối series thiếu lát trong geom/dicom_io. Nội suy có thể che vùng mất dữ liệu. Nếu mở xem riêng phải ghi ESTIMATED. |
| `R-12-08`<br>`Launcher!140176460` | Chỉ dùng schema linh kiện làm đối chứng. Tín dụng Launcher nằm ngoài sản phẩm và đường xuất STL hoàn chỉnh chưa được chứng minh. |
| `R-13-01`<br>`XN!1405e3959` | Giữ chặn RowMajorMatrixPB. Chiều là sint32 ZigZag, double packed theo hàng. Nhánh ép uint 4 giải thành 2. Trước mọi sửa phải giải I₄ độc lập ra 4×4, 16 double, 135 byte. |
| `R-13-03`<br>`XN!14016c440` | Giữ ESTIMATED cho frame CT. XNav cộng imageposition, Navident dùng nghịch đảo, Mininavident ghi trục nguồn. Chưa chứng minh cùng LPS, xem R-18-01…03. |
| `R-13-04`<br>`XN!1405db7f4` | Kiểu fiducial và calibration chưa chứng minh payload đã phát hay thiết bị đã hiệu chuẩn. Fit landmark không thay validity. |
| `R-13-05`<br>`SP!1403cf460` | Tách Splint khỏi guide. D+2/res giới hạn miền, D dùng giãn, 0,001 dùng cache. Không chuyển sang khe máng. |
| `R-13-07`<br>`EXE!140e897e0` | Tên Ortho có thể chỉ lớp dùng chung. Kiểm đích gọi và vtable khi phân loại nghiên cứu, không tạo tính năng sản phẩm theo tên. |
| `R14-PAIR-ANGLE-SCOPE`<br>`EXE!140b2e640` | Giữ kiểm góc mọi cặp trong multi_implant. Lọc theo dấu trục z và khoảng cách 100 của BSR có thể bỏ sót cặp. Xem R-20-02. |
| `R15-DICOM-CLINICAL-EXPORT`<br>`EXE!140f08570` | Giữ geom/dicom_write trong test. Xuất DICOM đã cắt cần phạm vi riêng, kiểm hướng ảnh, định danh và khử định danh. |
| `R15-CEPH-ANALYSIS`<br>`cephalometry.xml (7z gốc)` | Chín bộ đo sọ ngoài phạm vi một răng. Không chép cephalometry.xml hoặc dùng mặc định làm chuẩn. |
| `R16-GUIDE-METAL-LIP`<br>`EXE!140b5ab40` | R-20-01 đã sửa diễn giải. Bốn giá trị là chiều dài driver, không lập bảng lip theo ngưỡng đường kính 4,3. Xem riêng R-25-03. |
| `R16-CEPH-ENGINE`<br>`EXE!140a3c2e0` | Bộ tính sọ bổ sung R15-CEPH-ANALYSIS, ngoài phạm vi. Các kiểu 7–9 không có phép tính để chuyển. |
| `R-17-09`<br>`CAD!1801be530` | Widget có thể scale, trong khi đăng ký đòi rigid. Giữ assert_rigid, tách biến dạng và kiểm chiều nghịch đảo kể cả gần 0, π và Undo. |
| `R-18-01`<br>`EXE!14077e180` | Hai lần đọc V có thể khác nhau. Lưu G,V và kiểm dịch gốc đúng một lần với quay kèm dịch, w=0. Chưa gán A=((G·V)⁻¹)ᵀ cho LPS. |
| `R-18-02`<br>`EXE!140781c40` | Hàng âm của H và cột local IVN chưa cùng cơ sở. Không đổi trục theo suy đoán. So cả ba trục, det và hai pose cùng chóp khác roll. |
| `R-18-03`<br>`MN!140132610` | Mininavident dịch nửa voxel theo loại dữ liệu và cờ. Chưa áp chung cho curve, nerve, XML và STL. Cần đếm lần dịch với spacing lệch. |
| `R-18-04`<br>`XN!1405e2192` | Mask Plan 0x10 kèm count dương và Surgery 0x1000 chỉ cho phép ghi tag 9 và 4. Giữ calibration chưa xác định nếu thiếu payload hoặc validity. |
| `R-18-05`<br>`SP!1403b9710` | Trường +780h chưa định danh. Giữ D, D+2/res, cache 0,001 và tầm tác động guide độc lập, kể cả khi đổi độ phân giải. |
| `R-18-06`<br>`SP!140313f10` | Giữ kiểm owner và kiểu node. Hai điểm trùng cho vector 0 làm góc không xác định, không trả 0° hay dùng node hết hạn. |
| `R-19-02`<br>`EXE!1403e9490` | Thiếu khởi tạo và chuẩn hóa +0x0c. Không đổi kiểm diện tích và hướng ở cosine bằng 0 theo dấu so sánh BSR. Xem thử nghiệm R-25-07. |
| `R-19-03`<br>`EXE!141228850` | Giữ spacing per-frame, shared rồi top-level có kiểm nhất quán. Không suy mm từ fallback (1,1,1) khi thiếu hoặc xung đột. |
| `R-19-05`<br>`EXE!140d56430` | Giữ membership theo bit nhãn, tách màu và alpha. Đổi alpha 0/255 hoặc hủy lọc không chứng minh mask hợp lệ. |
| `R-19-06`<br>`EXE!140a12e30` | Hai khối bite 4×4 chưa cho biết chiều. Giữ nguồn, đích và assert_rigid, không tự nhân khi thiếu frame. Dùng phép quay dịch không giao hoán để phân biệt. |
| `R-19-07`<br>`EXE!1409b22e0` | 16/32 mã mouthtwin khác Universal. Giữ ánh xạ qua FDI có kiểm miền, tách nền và sáu nhãn đệm. Chưa có bằng chứng lỗi xuất. |
| `R-20-01`<br>`EXE!1406fbc80` | Thay diễn giải R16-GUIDE-METAL-LIP. D(O) chọn Thin/Thick, offset chọn Short/Long. Hai ngưỡng chiều cao khác nhau. Không suy hốc drill_stop từ driver hay LipSpec. |
| `R-20-02`<br>`EXE!140b2d340` | Mask 6, OR cờ và icon 0x40 không biểu diễn đủ vi phạm từng cặp. Giữ đo mọi cặp, kể cả khi xóa lỗi của một trong ba implant. |
| `R-20-04`<br>`EXE!140307db0` | Quadric nhân diện tích đổi thứ nguyên. Giữ cận mm hiện có, so thứ tự co và khoảng cách BVH riêng khi chia nhỏ mặt. |
| `R-21-03`<br>`SP!1400dee50` | Dialog Splint 1,5 và observer K18 3,0 chưa có đường nối xác nhận. Không chọn một số làm độ dày guide. |
| `R-23-01`<br>`CAD!180ca7df0` | Lấy tám điểm theo floor(N/8) phụ thuộc điểm bắt đầu. Cùng vòng chèn hai điểm đổi kết quả khi xoay chỉ số. Giữ kiểm hình học, không áp L>20. |
| `R-23-02`<br>`CAD!180ca840a` | Phạt cạnh ×100 và đảo cặp theo cờ half-path chưa bảo đảm vòng đơn. Giữ từ chối snap trùng và cấm chung đỉnh trong giữa hai đường. |
| `R-23-03`<br>`CAD!180263bb0` | Undercut có nhánh seal riêng. Chưa rõ trường A/B/d/h và đơn vị nên giữ block-out theo hướng chèn, không áp offset mão cho máng. |
| `R-23-04`<br>`CAD!18084ca80` | Giữ kích thước STL binary 84+50n. Đọc đủ bản ghi đến EOF có thể che header sai hoặc phần dư. Không tự sửa. |
| `R-25-05`<br>`EXE!140856130` | Giữ thể tích mask bool theo trị tuyệt đối định thức affine. Tổng hai vùng int32 chưa chắc đếm voxel. Không dùng 50 và 1851,8516845703125 để duyệt. |
| `R-27-01`<br>`EXE!140970a70` | Giữ chặn drill_stop. D=max(B,A+2m) và điều kiện cập nhật H mode 2 không xác định trường +400h trong generator. Không ghi đè H sửa tay. |
| `R-27-03`<br>`EXE!140b16c00` | Mẫu thiếu vẫn có trong mẫu số khi chấm điểm đường vẽ. Mã 0 không chứng minh đăng ký đúng. Giữ frame và độ phủ tường minh. |
| `R-27-04`<br>`EXE!140262c90` | Trọng số ShoeTree dùng R=3/r và d², đếm cả w=0. Chưa khớp thứ nguyên với K18, giữ bán kính guide_hug. |
| `R-27-05`<br>`EXE!140b8a2c0` | Sai phân chỉ số và nội suy int16 bỏ góc ngoài không chuẩn hóa khác đạo hàm/mm và mask bool. Giữ ngữ nghĩa riêng tại biên. |
| `R-27-06`<br>`EXE!14011ab70` | Theo R-20-04, nhân đôi chiều dài làm cost có diện tích ×16, không trọng số ×4. Giữ cận mặt phẳng, không đọc E như mm. |
| `R-28-01`<br>`SP!14054b3f0` | Splint AboveLimit so trực tiếp min D² chiếu với +260, bằng mốc thì tắt. Δ ngang 0,25 cho 0,0625 dù dọc 3. Chưa rõ đơn vị cấu hình, giữ phép thoát theo pháp tuyến. |
| `R-28-02`<br>`EXE!140276740` | Manager ép bật/tắt hoặc đọc UseDrillStops. Visible chi phối lưu, enabled chi phối byte +708, ID thiếu trả −1. Chưa xác định hốc nên giữ chặn drill_stop. |
| `R32-02` · REVIEW<br>`EXE!140a80150` | Khép đường mở hơn hai điểm bằng trung điểm khi d²<2,25 phụ thuộc caller và đơn vị chưa rõ. Giữ FootprintSpec với đa giác đơn đã xác định. |

## R-25 chưa merge · Bằng chứng đi kèm quyết định

Nguồn tại worktree `R-25/docs/research/` trên nền `33e0ea9` gồm `R-25_named_and_top_fun_l3.md` và `R-25_new_gaps.json`. Hai tệp chưa được Git theo dõi ở thời điểm đọc. Tracker lưu SHA-256 của cả hai và giữ nguyên bảy đối tượng `gaps` trong `exhaust_gap_backlog.r25_snapshot.gaps`. Đối chiếu theo ID, không cộng các dòng dưới đây vào tổng 101.

JSON ghi 72 hàm có tên (11 L3) và 664 FUN (96 L3), tổng 736 dòng đầu khớp thứ tự shard. Cờ `shards_exhausted=false` và 336 còn lại là trạng thái riêng của bản chụp. Tra lại theo khóa của cả 1.072 dòng trong manifest cho 921 dưới R-25 (795 L2, 126 L3) và 151 dưới R-31 (146 L2, 5 L3). Không gán 336 dòng sau cho tác giả của tệp hoặc nâng cấp bằng chứng cho chúng.

### Mão, cắt và ghép · R-25-01, 02, 07

- [Audit A11-31](../audit/AUDIT_A11_31.md) ghi dịch bờ 0,1 mm khi dịch vỏ 0,1 mm và bề rộng từ 10 xuống 1,99 mm khi kẹp hai bên. Với trục đơn vị, mode 2 của `ivn/crown.py` cho W·0,995ⁿ. `CollisionResult` chưa báo lệch bờ hay co tích lũy. M1 vẫn cần đo tốc độ riêng. Audit ghi `_overlaps` mất 28,7 s trên `real_lower`, 4,3 s trên `real_upper`, cả vòng bị dừng sau 10 phút. Đối chiếu `ivn/sdf_vtk.py` với NumPy và `opensource/DentCraft/crates/dentcraft-mesh/src/bvh.rs` trên cùng lưới trước khi nối UI.
- `CAD!180108510` khi có đáy dùng R lớn nhất trong hai tỷ số rộng đáy/mão và hệ số (1,05²R, 1,05R, 1). Nhánh hai vùng lấy s=max(1,d/m) với m là chiều nhỏ hơn, dùng (1,25s,s,s). Kiểm mẫu số dương, không gán các mã 12/11/9/8 cho FDI. `CAD!180049e00 CutCrownIntersection` đánh dấu AreaScalars, cờ 19 cho nhãn cắt và cờ 18 kèm đối diện cho nhánh kia. Kiểm ID trước khi ghi.
- `CAD!18004ae70 MergeCrownWithCrownBottom` nhận cặp 8/9 trước 6/7. `180043ff0` chuyển vector, Merge nhận 0,5f và 0,05f, tiếp đến `1801cc6c0` với 0,05f, Boolean mã 2 ghi vào đầu vào thứ nhất, `180180f60` xử lý ConnectCrownBottom B/A rồi cập nhật nhãn, ghi mesh 11/12 và ma trận 13. Không suy chiều Boolean từ mã. Wizard `18011f070/180142bc0` có Undo ở state 5 và Adapt Occlusal Contacts. Tên bước không chứng minh mọi ca đều gọi export, có trần co hay đã so với bờ gốc.
- Đối chứng DentCraft khóa vòng ngoài, chia đôi bước khi cần và ghép vòng theo góc. Đo 7+11 mặt dải, cạnh ngược triệt tiêu, thể tích dương, đảo winding, lệch pha, kẹp hai phía, xoay chung và đáy rỗng. `opensource/CrownBench/evaluators.py` đo mean/max tới toàn mão. Giữ vùng cổ riêng trong `ivn/crown_eval.py` để mặt khác không che khe.
- `CAD!18004c3e0 getMeshInsideLoop` xét ba ID đầu, bit theo từ 32, s≤0 kể cả zero, NaN trượt. Không cắt tam giác qua biên. `CAD!180181b20 IntersectionCurve` biến đổi, clean, giao rồi strip có thể trả rỗng hoặc nhiều đường. Kiểm riêng tính kín. Với `CAD!1808d9900`, phân loại ở ε=2⁻²³ nhưng nội suy tại 0 nên ε/2 và 2ε cho t=−1/3. `CAD!1800693d0` xử lý hòa m=6 chọn 4, kiểm một bit cũng đúng với m=0, cần tách rỗng.
- `CAD!180042f90 → 1801ddb90 → 1801e3f80 → 1801e3920` có r=0,5 và a=5. E đếm mặt có cả ba cờ đỉnh bằng 0, P đếm phần còn lại, K=P+trunc((1−clamp(r,0,1))·E+0,5). Sao chép nếu r=0/1 hoặc K=0/E. Tᵢ=10⁻⁹(i+3)ᵃ, i=0…99, cập nhật mỗi 5 lượt. Mặt cần cost≤T, cạnh <T. Loại nếu trị tuyệt đối dot hướng >0,999 hoặc cosine pháp tuyến <0,2 ở một trong hai chiều. IVN loại cosine ≤0. Đo tại biên và hai float kề, giữ topology. LOD của `opensource/dentistry-implant-planner/api/mesh_lod.py` và giảm theo nhãn của `opensource/SlicerAutomatedDentalTools/BATCHDENTALSEG/BATCHDENTALSEGLib/SegmentationWidget.py` chưa chứng minh nhanh hơn trên mão.

### Ống dẫn, nhãn và mảng voxel · R-25-03 đến 06

- `EXE!14025d990` bỏ ID −1. Lấy chiều cao lip float ở (+4a8)+70 khi bản ghi tồn tại, giá trị ≥0 và +520 tắt, kể cả 0. Nếu khác, `1401c5ba0` lấy double +510. `14026d820` xác nhận, `1401c68e0` trình bày. Lưu riêng cờ dùng chung. Không tạo LipSpec chiều cao 0 từ metadata. Hốc d₁+g+2lip và kênh d₂+g trong `ivn/guide_body.py` dùng chiều hướng kính. Không gộp hai khóa GuideTubeDistance và SurgicalGuideOffset cùng mặc định 0,2.
- `EXE!140845040` đo d từ trung điểm đến nút. Nhánh cập nhật min tách khỏi nhánh ghi nhãn khi cờ +8 bật và d<T. Lần ghi hợp lệ cuối có thể đè ứng viên gần hơn. T=3 giả định, thứ tự d=(1,2,3) cho nút ở 2, đảo hai nút đầu cho 1. Không suy thứ tự ID. Tách Universal của implant, FDI theo cung và histogram trong instance của ToothSeg.
- `EXE!140856130 → 140857560 → 141a234e0` khi cờ thứ ba tắt cộng mã int32 theo stride cho hai vùng A, B. V là tích ba spacing. Nhánh lỗi khi float(A·V)>1851,8516845703125 hoặc float(B·V)<50, bằng mốc đi tiếp. Cờ bật đi nhánh chọn nút. Hai voxel mã 2 cho tổng 4, số voxel 2. Chưa rõ hai vùng có nhị phân hay không. Kiểm spacing lệch và float sát biên, giữ mask bool của IVN.
- `EXE!140847b80 → 1400a04f0` thêm đầu mút rồi xét tiếp, không khử trùng. Universal 16 cho gần [15,15,17], xa [14,18], 17 cho gần [18,16,18], xa [15,19]. `140848bc0` có nhánh cộng hai kích thước thành 5. Chưa biết nơi sau dùng bao nhiêu. So với 1/32 có một láng giềng, 15/18 có hai. R-33 xác nhận `140843100` duyệt vector, không giới hạn hai ID.

### Phát hiện bổ sung từ dossier R-25

| Nhóm và đích | Bằng chứng tĩnh và hệ quả |
|---|---|
| A · P1 · V2-09 | `EXE!140dc9890` theo vết ống thần kinh. Số vòng trunc(L/s), bề rộng trunc(max(1, 0.75·p5)/spacing) ép lẻ. p4 đổi hướng, hệ số bước tại mốc i là max(1−i/100, 0.4). Với dot≤−0,01 có hiệu chỉnh theo −0,01/dot. Cửa sổ đầu mở ít nhất 300 mỗi phía, cập nhật trung bình online. Sau mốc 10 có điều kiện cục bộ <0,3 và căn >0,01, phối tâm 0,9/0,1, kẹp [100,500] rồi ±400. Đối chiếu s và spacing dương, chu kỳ khác 0, đổi chiều, điểm cuối và đoạn thiếu. `ivn/canal.py` chỉ lấy mẫu lại theo cung, `opensource/SlicerAutomatedDentalTools/ALI/ALI_Method/CBCT.py` chỉ ánh xạ MCAN. Chưa có đối chứng tương đương. Không dùng hằng ảnh làm ngưỡng an toàn. |
| A · P0 · V2-02 | `CAD!1808eac70` xét 6 trục hộp rồi 9 tích có hướng. Chạm đúng vẫn đi tiếp, cộng 10⁻⁵f vào trị tuyệt đối ma trận, so khe thô với 2⁻²³ và ưu tiên trục theo 1,05. So `ivn/crown.py` với `opensource/DentCraft/crates/dentcraft-design/src/contacts.rs` ở chạm, hở, xuyên, gần song song. Không đổi epsilon thành mm. |
| A · P0 · V2-04 | `EXE!140266700` có tự xử lý dù ẩn cảnh báo. `14039a8b0` phân rã lồi thất bại có thể tắt va chạm. `1405e75d0` có cờ kiểm độ sâu theo mode. Kiểm `ivn/guide_pipeline.py` với `opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts` khi tắt cảnh báo, hủy và lỗi tính. Giữ UNKNOWN khi không đo được. |
| B · trạng thái | `EXE!140261570` cần cả hai cờ AutoSave. `1406730d0` chọn đối diện theo ID lưu trữ cộng 2504, không suy FDI. `CAD!18016d990/180178ce0` kiểm ID và kiểu nhãn. Replay `180235080/180235b90` có năm cây nhưng Clear chỉ thấy giải phóng hai, không giả định scalar sạch. |
| B · tùy chọn | `EXE!140462e10/140477e50/14053d610` cho thành guide 2,7 và mặc định mão/spacer 1/0,1/0,1. Tách khởi tạo CAD `18023f150/18023f070`. `140511a10` dùng role 0x100/0x101 cho short/long. `140740590` có bước quay π/1800, `140161ba0` là control bite. Không áp mặc định UI vào solver. |
| B · hình học | `CAD!180151180` dùng asin và N−1, phải kiểm miền. `180126310` tách góc gần 0/π. `EXE!140c3e070` báo thiếu dưới ba landmark. `CAD!1800f5620` nhân hệ số theo k rồi lấy nửa, chưa rõ hệ mã. `EXE!140b32b70` kiểm cạnh và 2A/ℓ <0,001, không suy ra khe an toàn. |
| B · bề mặt | `EXE!1403d3080` dùng max(ceil(4.5/t), q) cho aligner. `1402c8360` tạo bề mặt CT với sàn 700 và chênh 500 ngoài mode 5. `1408682d0` dùng trunc(0,0005N) và trunc(0,75M), chưa rõ đơn vị M. Không chuyển thành preset máng. Widget chỉnh nha và kernel biểu thức `140351690/141924440/180c0a5a0` không bổ sung quy tắc implant. |

### Kiểm phép tính trong R-34

Tái tính từ công thức của hồ sơ, chưa chạy binary BSR hoặc kiểm định trên ca. Các số sau là đối chứng cho WP code, không phải ngưỡng lâm sàng.

| Phép kiểm | Dự kiến từ hồ sơ | Tính lại |
|---|---|---|
| EXE!140845040, T=3, cờ bật | Nút cuối thỏa d<T | (1,2,3) → 2, (2,1,3) → 1 |
| EXE!140856130, float32 dưới / bằng / trên mốc | Lỗi nếu A·V vượt mốc trên hoặc B·V dưới mốc dưới | A·V lần lượt không / không / có lỗi, B·V có / không / không lỗi khi xét riêng |
| CAD!1801e3f80, i=0 và a=5 | 10⁻⁹×3⁵ | 2,43×10⁻⁷ |
| CAD!1808d9900, hai khoảng cách cùng dấu | (ε/2)/(ε/2−2ε) | −1/3, ngoài đoạn |
| R-28-01, dịch ngang 0,25 | Bình phương thành phần chiếu | 0,0625 |

## Sổ nguồn và đối soát

Đọc mảng gốc hoặc khóa ghi trong bảng. Giữ đúng cả các ID có dấu gạch khác nhau. Không cộng sổ hàm, lớp, alias, xác nhận hoặc phép thử vào số gap. R-24, R-29 và R-30 không có JSON gap riêng trên main tại mốc này. Không suy ra chúng không có phát hiện. R-33 là nguồn kiểm lại R-29.

| Hồ sơ | Vị trí mảng | A | B | Tổng |
|---|---|---:|---:|---:|
| [R-11](R-11_new_gaps.json) | `root` | 9 | 1 | 10 |
| [R-12](R-12_new_gaps.json) | `gaps` | 7 | 1 | 8 |
| [R-13](R-13_new_gaps.json) | `gaps` | 2 | 5 | 7 |
| [R-14](R-14_new_gaps.json) | `root` | 4 | 1 | 5 |
| [R-15](R-15_new_gaps.json) | `root` | 2 | 2 | 4 |
| [R-16](R-16_new_gaps.json) | `root` | 1 | 2 | 3 |
| [R-17](R-17_new_gaps.json) | `gaps` | 9 | 1 | 10 |
| [R-18](R-18_new_gaps.json) | `gaps` | 0 | 6 | 6 |
| [R-19](R-19_new_gaps.json) | `gaps` | 2 | 5 | 7 |
| [R-20](R-20_new_gaps.json) | `gaps` | 2 | 3 | 5 |
| [R-21](R-21_new_gaps.json) | `gaps` | 3 | 1 | 4 |
| [R-22](R-22_new_gaps.json) | `gaps` | 3 | 0 | 3 |
| [R-23](R-23_new_gaps.json) | `gaps` | 0 | 4 | 4 |
| R-25 · bản chụp trong tracker | `gaps` | 6 | 1 | 7 |
| [R-26](R-26_new_gaps.json) | `gaps` | 2 | 0 | 2 |
| [R-27](R-27_new_gaps.json) | `gaps` | 1 | 5 | 6 |
| [R-28](R-28_new_gaps.json) | `new_gaps` | 0 | 2 | 2 |
| [R-31](R-31_new_gaps.json) | `new_gaps` | 3 | 0 | 3 |
| [R-32](R-32_new_gaps.json) | `new_gaps` | 1 | 1 | 2 |
| [R-33](R-33_new_gaps.json) | `new_gaps` | 3 | 0 | 3 |
| **20 JSON** | | **60** | **41** | **101** |

Bằng chứng phụ được giữ ở nguồn. R-12 có 475 dòng Launcher, R-13 có 57 lớp backlog và 2.737 dòng hidden. R-21 xác nhận nhánh đáy K23 và luân phiên dịch/quay. R-22 ghi nhận CPR và lọc đảo. R-28 nhắc kiểm lỗ khi đổi sleeve, ngoại suy cung, bridge, bilateral, gradient và codec bit. R-31 giữ việc so tám cột báo cáo với sáu cột IVN trong BSR-REPORT-DRILL. Các xác nhận này không sinh thêm ID.

TRACKER_IDS: BSR-COLLISION BSR-GUIDE-CURVE-DS BSR-WIZARD-BITE-CATALOG BSR-SEG-AIRWAY BSR-MESH-REPAIR BSR-SLICE-DICOM BSR-VNS-BITE-UNCLASSIFIED BSR-REPORT-DRILL OSS-DENTCRAFT OSS-DCV OSS-SADT OSS-DENTISTRY-PLANNER OSS-PANO-SEG-CROWN

BSR_READ: x/kb/coverage_manifest.json, x/tech/functions.sqlite, x/tools/output/inventory/unique_binaries.csv, 01_Original_Archive-004.7z (BlueSkyPlan/BlueSkyPlan4/wizard.xml). CAD!18004ae70, EXE!140845040/140856130/140dc9890/14025d990.

OSS_READ: opensource/DentCraft/crates/dentcraft-design/src/crown.rs, opensource/ToothSeg/toothseg/toothseg/postprocess_predictions/assign_majority_tooth_labels.py, opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts

BSR_VS_OSS: BSR xác định nhánh. OSS đối chiếu vòng ghép, nhãn và lỗ dẫn. Giữ cổng IVN, chưa có benchmark thay thuật toán.

GENERALIZATION: Đối soát ID và đường dẫn. Tính lại ví dụ đổi thứ tự nút, float32 kề hai mốc, D² và t cắt. Đề xuất kiểm vòng 7/11, nhiều pose và đỉnh thắt. Giữ G1–G3.

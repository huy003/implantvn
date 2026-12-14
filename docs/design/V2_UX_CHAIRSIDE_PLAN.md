# V2-UX · Bốn bước lập kế hoạch một răng tại ghế nha

**Đề xuất cho đợt tiếp theo, đối chiếu mã tại `087ab46`.** Prototype nghiên cứu nội bộ dưới giám sát chuyên gia. **KHÔNG DÙNG ĐIỀU TRỊ THẬT.** Phạm vi V2-UX-PREP chỉ gồm thiết kế và sửa phép kiểm L5. Các điều khiển mới dưới đây chưa được triển khai.

## 1. Bác sĩ sẽ làm gì

Giữ nguyên màn hình 3D và ba lát cắt. Bên trái chỉ hiện tên ca giả danh, hàm, răng, chế độ, bốn số bước với tiêu đề bước hiện tại, một vùng thao tác và một nút chính. Dòng cảnh báo luôn hiện. **Nâng cao / Kiểm định** mặc định đóng, mở tại chỗ và trả lại đúng vị trí khi gập. Nút Lùi, Hoàn tác và Đổi ca dễ tìm ngay cả khi đang cuộn. Khi bị chặn, hiện lý do đầu tiên và nút đi thẳng tới dữ liệu cần sửa.

| Bước nhìn thấy | Thao tác chính | Kết quả tại chỗ | Ví dụ khi thiếu dữ liệu |
|---|---|---|---|
| 1. Nhập ca & Tự chuẩn bị | **Mở ca** hoặc chọn CBCT và IOS trong cùng biểu mẫu | Tiến độ kiểm tệp → phân đoạn → ghép thử, ảnh chồng IOS và CBCT | “Chưa xác định được hàm. Chọn lưới hàm dưới hoặc trên.” |
| 2. Đặt Implant & Xem an toàn tức thì | Chọn răng mất trên sơ đồ hoặc điểm trên ảnh, xem đề xuất, đổi cỡ ngay bên cạnh | Một trụ, ba lát cắt bám trục, đèn kèm chữ và số đo, nút về vị trí ban đầu | “Chưa thể đánh giá. Đặt điểm kiểm tra khớp hàm.” |
| 3. Tạo Máng 1 chạm | **Tạo máng xem trước** | Máng bán trong suốt, kit và hướng lắp đang dùng, vùng vướng và kết quả kiểm | “Ống dẫn chạm mô hình. Xem vị trí chạm.” |
| 4. Xuất STL & Phiếu ca | Chọn nơi lưu một lần, kiểm nội dung rồi **Xuất gói** có nhãn phù hợp | Danh sách STL nghiên cứu, thông tin kèm theo và phiếu PDF đúng phiên bản | “Vị trí trụ đã đổi. Xem lại kế hoạch.” |

Đường nhanh áp dụng khi đầu vào đã đủ. Chuyển trang, tạo đề xuất, xem trước và xuất đều không ghi duyệt. Trong Kiểm định, hiện từng việc bác sĩ phải xác nhận ngay trong bước đang làm. Khi đã duyệt xong một việc, chuyển tiêu điểm tới việc còn thiếu tiếp theo. Không duyệt hàng loạt.

## 2. Những chỗ đang tốn thao tác

Đường dẫn trong bảng tính từ [ImplantVNLib](../../slicer/ImplantVN/ImplantVNLib). Đã rà 13 module trong `ui/` và `ui/__init__.py` (chỉ xuất `ImplantVNShellView`). Số ô và nút dưới đây đếm từ mã, chưa phải thời gian thao tác đo với bác sĩ.

| File cần xử lý ở V2-UX | Hiện trạng và chi phí thao tác | Thay đổi cụ thể |
|---|---|---|
| `ui/main_shell.py` | Khung trái ưu tiên **26%** chiều rộng, trần 30% trong `panel_width_for`. Chín nút dọc đứng trước nội dung. Có cả combo chọn ca, hai nút mở nhanh và nút nạp. Hai tab, hai loại chế độ, tiêu đề F-code và nhiều dòng khóa. | Giữ khung hẹp. Dùng một hàng bốn vị trí, thu về “2/4 · Đặt implant” và Lùi/Tiếp khi thiếu chỗ. Một bộ chọn ca. Gập danh sách kỹ thuật, 10 lớp, nhật ký và bảng số liệu. Hiện thông báo cần xử lý ngay phía trên nút chính. |
| `ui/main_shell.py` và `logic/shell_logic.py` | Chế độ Kiểm định tạo bốn nút rà/sửa/duyệt/từ chối trên mỗi trang. Đường bấm đủ 9 lần “Bắt đầu rà soát” rồi 9 lần “Duyệt bước này” có 18 thao tác riêng. Demo đã ẩn nhóm này. | Một thẻ cho **một bước kỹ thuật** ghi rõ mục, phiên bản, nguồn và thay đổi. Dùng nút duyệt hiện có khi đủ điều kiện. `WorkflowGate._approve_single` đã chuyển nháp qua `under_review` trong chính thao tác đó. Giữ nút bắt đầu rà riêng, sửa và từ chối trong chi tiết. |
| `ui/canal_panel.py` | Đặt tuần tự từng điểm, quản lý danh sách, xóa và sửa bán kính khi vẽ ống. | Chỉ dẫn theo hàm, hiển thị đường hiện có. Mở trình sửa ngay tại lát cắt, giữ nguyên thứ tự và khả năng di chuyển từng điểm. |
| `ui/sinus_panel.py` | Hạt giống, điểm mào, ba ô ROI, ngưỡng khí/xương, sai số, tùy chọn nâng xoang và ba ô khảo sát. Nút đặt mào tắt khi đã có implant. | Đưa hai mốc cần thiết lên trước khi tạo trụ ở hàm trên. Gập ROI, ngưỡng, mô phỏng. Nếu thiếu mốc sau khi đặt trụ, trở về công cụ đúng trạng thái với cảnh báo trước khi bỏ bản nháp. |
| `ui/reg_panel.py` | Ba cách khớp, bốn danh sách điểm, số răng, hai nút chạy và sáu ô chỉnh trục. Demo đã tự đề xuất một lần mỗi ca trong `refresh`. | Giữ ảnh chồng làm mặc định. Tách “Kiểm tra khớp” khỏi “Chỉnh lệch”. Dẫn từng cặp IOS/CBCT theo thứ tự, đếm số còn thiếu. Chỉ mở sáu ô khi yêu cầu chỉnh. |
| `ui/ios_close_panel.py` | Có nút đóng IOS riêng trong khi đường máng đã xử lý ROI và đóng lưới. | Đưa báo cáo và chạy lại thủ công vào chi tiết. Không buộc bấm thêm khi đường CAD đã xử lý thành công. |
| `ui/real_seed_panel.py` | Tám ô cho nền XYZ, trục XYZ, đường kính và chiều dài ở bước 5. Tâm ảnh minh họa dễ bị hiểu thành đề xuất. | Điền từ gợi ý có nguồn, xem trên ảnh và xác nhận L8 tại chỗ. Giữ nhập số chính xác khi cần. Tâm ảnh chỉ dùng xem thử. |
| `ui/implant_edit.py` | Bước 7 lặp D/L, thêm nền, chóp, góc, catalog, lịch sử. Đổi cỡ phải tìm trong bảng dài. | Một hàng “Cỡ trụ” nối catalog và D/L. Tay kéo luôn cạnh kết quả. Gập tọa độ, góc, báo cáo chi tiết và lịch sử. Tách hoàn tác lần sửa khỏi khôi phục đề xuất. |
| `ui/reslice_measure_panel.py` | Từ 7 quay về 5 để bật MPR, đo khoảng cách, góc, GV hoặc ký ba lựa chọn định tính. | Nút bám trục ngay cạnh trụ, các thước và biểu mẫu hiện theo nhu cầu. Giữ cảnh báo GV chưa hiệu chuẩn ngay cạnh số đo. |
| `ui/prosthetic_panel.py` | Năm bộ chọn node, thông số kênh và khe, backend CSG, ba nút tạo hình. Nháp Ti-base phải tìm pose ở 7 rồi trở lại 6. | Thẻ “Mão và khớp cắn” cùng màn hình trụ. Gợi ý đầu vào hiện có, mở đúng công cụ khi thiếu đường hoàn tất, trục hoặc mesh. Đưa backend vào Kiểm định. |
| `ui/guide_window_panel.py` | Ba ô kích thước và năm nút, gồm “Dựng máng nháp”. Hàm tạo mặc định dùng `synthetic_demo_context`. | Tách công cụ cửa sổ thử nghiệm, chỉ nối vào máng của ca khi có ngữ cảnh thật đã kiểm. Giữ điều khiển cho phantom và lịch sử CAD. |
| `ui/guide_export_panel.py` | Năm bộ chọn node, mười ô số, phía mở hốc, nút vẽ, xem trước và xuất cùng trong bước 7. Cách tự động phụ thuộc việc để trống một số ô. | Hiện rõ “Từ vị trí trụ hiện tại” hoặc “Đường viền thủ công”. Gập các tham số. Đặt xem trước ở bước 3, hành động xuất ở bước 4. |
| `ui/session_panel.py` | Lưu, mở, hoàn tác và làm lại nằm trong nhóm gập dưới trang. | Đưa lệnh thường dùng lên thanh cố định, giữ đối tượng nút và điều kiện bật. |
| `ui/session_adapter.py` | Lịch sử CAD, hoàn tác riêng của editor và pose demo có vòng đời khác nhau. | Dùng một lệnh theo ngữ cảnh, ghi rõ “Hoàn tác di chuyển” hoặc “Hoàn tác cửa sổ”. Mỗi thao tác đi qua đúng một ngăn lịch sử. |

Chuỗi [E2E hiện có](../../scripts/slicer_e2e_real_chain.py) đi **4 → 7 → 6 → 7 → 9**. [L5](../../scripts/slicer_l5_widgets_check.py) còn phải đi **7 → 5 → 7 → 5** để kiểm bám trục và GV. Hai kịch bản này cho thấy cơ hội giảm số lần bác sĩ phải tìm trang khi thao tác trên cùng một trụ. Số lần bấm thực tế cần đo tại phòng nha.

## 3. Bốn bước hiển thị, chín bước kiểm định

Giữ [WorkflowGate](../../slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py) và [ShellSession](../../slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py) làm nguồn trạng thái. Ký hiệu S1–S9 dưới đây là chỉ số cũ của `STEPS`. Mỗi đường hàm đơn có 13 mục trong `ReviewGraph`, đường `both` có 14. Máng chưa có mục duyệt riêng trong đồ thị.

| Trang chính | Bước kỹ thuật và dữ liệu được giữ | Điều kiện chuyển |
|---|---|---|
| 1. Chuẩn bị | S1 `case_intake`, S2 `fdi_site`, S3 `anatomy_bone`, `anatomy_teeth`, `anatomy_canal` hoặc `anatomy_sinus`, S4 `registration` | Kiểm định đi qua S1 và S2 trước khi mở S3. S4 phụ thuộc răng và hồ sơ. Việc dựng nháp không thay đổi trạng thái của các mục này. |
| 2. Đặt trụ | Trở về S2 khi đổi răng. S5 `bone_measurements`, `bone_quality_form`. S6 `prosthetic_plan`. S7 `implant_candidates`, `augmentation_plan`. S8 `approved_plan`. | Giữ thứ tự theo phụ thuộc. Có thể làm S6 trước S5 sau khi đủ điều kiện riêng. S7 cần cả hai. S8 cần S7 và xác nhận của bác sĩ. |
| 3. Máng | Dùng lại **S7** với công cụ máng, đọc pose đã chọn và trạng thái S8 khi có. | Xem thử theo đúng quyền hiện có. Đối chiếu lại phương án đã chốt trước khi đóng gói qua Kiểm định. Không phát sinh trạng thái “đã duyệt máng”. |
| 4. Xuất | S9 `report_bundle`, gọi lại đường xuất máng của S7. | Quyền xuất từng loại tệp độc lập. Chỉ báo thành công khi đủ các tệp đã chọn và cùng phiên bản. |

### Thay đổi trong Slicer

1. **Thêm `logic/chairside_flow.py`** thuần Python. Hàm dựng trạng thái nhận phiên, trang đang xem và công cụ đang dùng. Trả về bước kỹ thuật đích, việc tiếp theo, khả năng thao tác, lý do chặn và đích sửa. Đọc `step_status`, `step_available`, `step_available_strict`, `real_missing`, `blocking_steps`, `missing_note`. Không sao chép quy tắc phụ thuộc hay so lại ngưỡng trong UI.
2. **Thêm `ui/chairside_panel.py`**, gắn trong `ui/main_shell.py`. Một thanh điều hướng 4 bước và một vùng nội dung. Giữ `_step_buttons[1..9]` ở phần nâng cao và `_step_stack.widget(n-1)` là chín trang thật. Tái sử dụng các nhóm điều khiển trong trang, gập/mở theo công cụ. Chuyển qua `_on_select_step` → `session.select_step`, sau đó đọc lại `current_step`. Nếu khóa, giữ nguyên trang và chỉ dẫn cách sửa. Chặn tín hiệu lặp khi đồng bộ `toggled`, hỗ trợ bàn phím và AXPress. Nút chính dùng chung hàm xử lý với nút gốc.
3. **Xử lý S7 dùng chung** bằng trạng thái trình bày cục bộ “trụ” hoặc “máng”. Chuyển giữa hai trang này không đổi S7, không đóng editor và không chạy lại ghép. Đến từ nút kỹ thuật S7 thì mở trụ, cho phép mở cả nhóm máng. Khi mở lại phiên, suy ra trang mặc định từ S1–S9, S7 về trụ. Giữ nguyên định dạng lưu phiên và `ShellSession.current_step`.
4. **Giữ `slicer/ImplantVN/ImplantVN.py` là điểm gắn module.** Bảo toàn `PanoStepWidget` tại trang S2, `enter/exit/cleanup`, `IMPLANTVN_NO_AUTOLOAD`, nút mở nhanh và ca Slicer tự nạp `real_lower` khi có mẫu. Phân biệt rõ “Ca mẫu” với “Nhập ca mới”. Không ghi đè ca đang mở khi bộ hẹn giờ khởi động chạy muộn. Giữ khung nhìn FourUp và trả lại thanh công cụ khi thoát.
5. **Giữ hai loại chế độ độc lập.** Mở ngăn nâng cao chỉ thay đổi hiển thị. Muốn đổi `demo` ↔ `audit` phải dùng `set_workflow_mode`. Trong demo chỉ xem và thử, không duyệt. Vào audit bỏ pose thử, xóa kết quả máng cũ, trở lại bước hợp lệ. Chế độ `patient_consultation` chỉ qua `switch_mode` và `can_enter_patient_mode`, chỉ đọc dữ liệu đã duyệt. Khóa cả lệnh tắt, tay kéo, đặt mốc, xuất và callback đến trễ trong chế độ này.

### Điều kiện còn thiếu

[real_unlock.py](../../slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py) liệt kê **29 khóa cấu hình**. Nạp một lần từ cấu hình cục bộ qua `approved_values()` để bác sĩ không phải nhập lại từng ca. Dùng `keys_for_step` và `missing_for_step` để tạo danh sách đúng hàm. Bảng sau giúp kiểm khi chuyển giao, không dùng làm bảng logic thứ hai.

| Bước | Khóa đang dùng để mở bước trên ca mẫu thật | Điều kiện riêng đáng chú ý |
|---|---|---|
| S4 | T01–T10 | Có CBCT và IOS. Khi kiểm định cần mốc khớp và mốc đo sai số độc lập, số răng tham chiếu và QC. |
| S5 | T15–T16 | S4 đã duyệt. Đặt nền/trục L8 và ký đánh giá định tính trong bước. |
| S6 | T17–T19 | S4 đã duyệt. Đường hoàn tất, trục và mesh phục hình L9–L11 theo tác vụ. |
| S7 | T23, T25 và T20 cho hàm dưới | S5, S6 đã duyệt, có catalog thật và L8. Hàm dưới cần L1 ít nhất hai điểm có thứ tự. Hàm trên cần L2 và L3. |
| S8 | T26, T28–T29 và T27 cho hàm trên | S7 đã duyệt, dùng cấu hình quyết định và dung sai có người xác nhận. |
| S9 | Không thêm khóa T | S8 đã duyệt và có bảng giá còn hạn. Quyền xuất còn phụ thuộc S9. |

T11–T14, T21–T22 và T24 thuộc công cụ chuyên biệt, không tự biến thành khóa chung. Nhóm thông báo thành “Cần bác sĩ kiểm tra”, “Thiếu dữ liệu” và “Thiếu cấu hình tại máy”. Mỗi nhóm cho mở toàn bộ lý do, mã T, giá trị, nguồn, người và thời điểm xác nhận. Sau khi nạp lại cấu hình qua `reload_approved_values()`, so phiên bản nguồn, loại kết quả phụ thuộc đã cũ và tính lại quyền. Không đưa `proposed`, preset quan sát `bsr_observed`, giá trị thiếu hoặc file mẫu vào nhóm đã duyệt.

## 4. Luồng xử lý cụ thể

### 1 · Nhập ca & Tự chuẩn bị

- **Chọn nguồn.** Hiện tại `ImplantVNLogic.loadRealSampleCase` đọc bundle mẫu. Đề xuất thêm `logic/chairside_intake.py` để nạp ca cục bộ trên máy trạm. Dùng `ivn.case_store` cho mục đích sử dụng, mã giả danh, nguồn, kiểm toàn vẹn và rà định danh. Đọc một series CBCT, kiểm affine, đơn vị, lưới IOS và hàm. Gặp nhiều series hoặc lưới mơ hồ thì yêu cầu chọn. Lỗi đầu vào gọi `set_intake_blocked`, dừng tác vụ và nêu tệp cần thay. Không đưa dữ liệu phòng khám vào bundle mẫu, log, ảnh kiểm thử hoặc dịch vụ ngoài.
- **Chuẩn bị tự động.** Đối với mẫu, `logic/real_sample.py` và `logic/real_segmentation.py` đã có kiểm hash, nhãn, shape và cache. Dùng `load_segmentation` nếu hợp lệ. Thiếu phân đoạn thì chạy `run_real_segmentation` với môi trường đã cấu hình. Sai hash phải dừng. Ca nhập mới cần adapter gọi `ivn.seg_runner` theo volume thật, không gán khóa `real_lower` hoặc `real_upper` giả. Thiếu model thì hiện bước cần cài tại máy và cho thử lại. Giữ `draft_ai` và khả năng hủy. DentalSegmentator hiện không cung cấp mask xoang.
- **Ghép thử.** Dùng đúng một lần `logic/reg_step.py:auto_mesh_index` và `propose_auto_registration` cho bộ đầu vào hiện tại. Dùng chung kết quả với `RegistrationPanel._auto_propose`, tránh chạy thêm từ `refresh`. Kiểm ma trận trước khi gắn transform MRML có thể hoàn tác. Hiện ảnh chồng và “Khớp tạm, cần kiểm tra”. Không áp dụng kết quả `UNKNOWN`. Cho chọn lại lưới hoặc mở chỉnh lệch khi cần.
- **Kiểm định.** S2 cần bác sĩ xác nhận FDI trước S3. Đưa thao tác này vào cuối phần nhập khi ở audit rồi dùng lại ở trang 2. Trình đặt mốc S4 tự chuyển tiêu điểm IOS → CBCT và tách hẳn cặp khớp L4/L5 khỏi cặp kiểm tra L6. Giữ số cặp tối thiểu theo T05, ít nhất một cặp kiểm tra độc lập, số răng L7, kiểm vùng, TRE, RMS, fitness và độ ổn định ICP qua `evaluate_registration`. Đề xuất khớp tự động không cung cấp TRE độc lập. Dù ảnh chồng có vẻ khớp vẫn phải hoàn tất QC trong audit.

### 2 · Đặt Implant & Xem an toàn tức thì

- Chọn răng trên sơ đồ FDI hoặc chấm vùng mất răng ở MPR/3D. Tách mã răng khỏi điểm 3D. Không suy tọa độ từ số FDI hoặc chiều rộng ngoài–trong từ pano. Nếu gợi ý và lựa chọn khác nhau, hiện cả hai và yêu cầu bác sĩ xác nhận qua `confirm_real_fdi`. Đã xác nhận thì không hỏi lại khi chuyển trang. Đổi FDI sau duyệt phải tạo phiên bản mới cho `fdi_site` qua gate và hủy các kết quả phụ thuộc.
- **Phần cần nối mới** nằm trong `logic/real_plan.py`. Hiện `build_real_decision_context` chỉ lập ứng viên `doctor-placed`. Nối điểm và mục tiêu phục hình hợp lệ, volume, mask, catalog và cấu hình vào `ivn.plan_default.plan_default` sau khi đối chiếu V2-10. Nhận danh sách ứng viên và nguồn, giữ lọc ràng buộc và so sánh Pareto. Không tự chọn thay bác sĩ khi có nhiều phương án. Thiếu nguồn cỡ trụ hoặc mục tiêu thì chỉ ra phần cần nhập. Không lấy cỡ phantom, tâm CBCT hay so sánh R11 để tạo phương án thật.
- **Phân biệt gợi ý và vị trí đã xác nhận.** Chỉ hiển thị gợi ý trên ảnh khi có đầu ra hợp lệ. Nút “Dùng vị trí này” do bác sĩ bấm ở S5 mới gọi `set_real_implant_seed`. Có thể nhập tay qua `RealSeedPanel`. Dùng `current_real_pose()` theo thứ tự editor → L8 → pose xem thử chỉ trong demo. Khi S7 mở, một hàng chọn cỡ gọi `PlacementEditor.pick_catalog` hoặc `set_size`. Giữ `set_platform`, `set_tip`, `set_tilt`, tay kéo và hoàn tác. Không lấy lại bản minh họa đè lên vị trí đã chỉnh.
- **Giữ S5, S6, S8 ngay trong trang.** Thước, GV và ký hình thái xương ở S5. Mão, đường hoàn tất, đáy mão, Ti-base, kênh vít và bite ở S6. Không thay mesh trụ mài thật bằng IOS hay mão minh họa. Gọi `bind_demo_decision_panel` cho S8 theo điều kiện hiện tại, giữ lựa chọn, lý do sửa/từ chối và dấu vết trong `decision_panel.py`. Khi bác sĩ đã chốt tại đây, phản ánh trạng thái mới, tránh yêu cầu bấm duyệt lại cùng mục.

| Chỉ báo có chữ và biểu tượng | Điều kiện lấy từ `logic/implant_edit.py` | Phản hồi |
|---|---|---|
| Vàng · Đang đo lại | Đang kéo, `pending`, kết quả cũ hoặc đang xử lý | Bỏ ngay màu và số đo cũ. Khi nhả chuột đọc transform cuối, chốt một lần, cập nhật MPR và kiểm lại. |
| Đỏ · Không đạt | Báo cáo hiện hành có `FAIL` | Nêu tiêu chí vi phạm, nhảy đến lát cắt liên quan, cho chỉnh hoặc hoàn tác. |
| Vàng · Chưa đủ dữ liệu | `preview_only`, thiếu báo cáo, `UNKNOWN`, chỉ có ước lượng, thiếu ngưỡng hay cần xác nhận | Hiện việc cần làm. RBH chứng nhận vẫn `UNKNOWN` theo K11, cần bác sĩ đo tay. |
| Xanh · Đạt các kiểm tra đã cấu hình | Báo cáo hiện hành, `report_is_current`, đúng pose và phiên đầu vào, `PASS`, đủ dữ liệu và ngưỡng đã duyệt cho các kiểm tra bắt buộc | Cho xem từng số đo và nguồn. Màu xanh không cấp quyền duyệt, xuất hoặc dùng điều trị. |

Thứ tự xét từ trên xuống. Trong demo xem thử, phản hồi tức thì có thể luôn vàng. Dùng chữ “Cần xem lại” cho `REVIEW`, “Ước lượng, chưa duyệt” cho `ESTIMATED`, “Chưa đo được” cho `UNKNOWN`. Giữ trạng thái gốc, nguồn BSR và cảnh báo trong chi tiết, metadata, nhật ký và tệp xuất. Cảnh báo nháp và giới hạn sử dụng luôn hiện kể cả khi gập.

### 3 · Tạo Máng 1 chạm

1. Nút chính chạy khi đã có pose và IOS đã ghép đúng ca, đúng hàm, đủ đầu vào theo chế độ. Chụp một bản dữ liệu bất biến. Gọi lại `GuideExportPanel._on_preview` trong **demo ca mẫu thật** như hiện tại. Đường xem trước trong audit cần triển khai riêng sau khi đủ các điều kiện chặt, không chuyển sang demo để mở nút.
2. Tìm kit theo mã implant, catalog và phiên bản. Chỉ điền tự động khi có một bộ tương thích. Nhiều bộ thì đưa danh sách ngắn, thiếu hoặc lệch phiên bản thì dừng nhánh dùng kit. Nối `saved_input`, `catalog_review`, `kit` vào `run_guide_from_pose`, giữ `check_catalog_guide` và `check_kit_compatibility`. Hiện `_run_from_pose` chưa truyền bộ này. Cho phép giữ đường minh họa nghiên cứu riêng, luôn báo chưa xác nhận kit. Không âm thầm đổi từ kit bị lỗi sang preset.
3. Dùng đường CAD hiện có cho kiểm hướng hàm, cắt và đóng ROI IOS, đường viền, hướng lắp, xử lý undercut, sleeve và thân máng. Giữ cổng G1–G3, thành mỏng, khe hở, lỗ, va chạm sleeve–mô hình, tự giao, kín nước và một thành phần. Không nới sai số, tự tăng giới hạn undercut hay dùng `UNKNOWN` để xuất. Lỗi có nút mở đúng chỉnh sửa. Đường thủ công vẫn đi qua `GuideExportStep.export`.
4. Xem trước 3D đọc `last_preview`, `preview_node`, nhãn `PREVIEW_LABEL`, `preview_only=true` ở 0,38 mm. Bản này có offset riêng, **không dùng in**. Giữ tách `step.last_result` của đường xuất. Đường thủ công phải nêu rõ nếu chưa có xem trước khớp dữ liệu chỉnh tay, không hiển thị hình tự động làm đại diện.

### 4 · Xuất STL & Phiếu ca

Thêm `logic/chairside_export.py` để điều phối, giữ `ui/guide_export_panel.py` và `ui/main_shell.py` làm nơi nhận lệnh. Trước khi bấm, hiển thị hàm, FDI đã xác nhận hoặc “Chưa xác nhận”, vị trí, cỡ trụ, kit, loại tệp, phiên bản và các cảnh báo. Nút chính nói rõ **Xuất gói nháp** hoặc **Xuất gói nghiên cứu**. Không chuyển loại tệp khi một cổng bị chặn.

| Loại tệp | Đường chạy cần tái sử dụng | Giới hạn giữ nguyên |
|---|---|---|
| STL nghiên cứu và metadata | Tách phần dựng trong `_export_from_pose` hoặc `GuideExportStep.export` khỏi hộp thoại. Dựng lại và kiểm ở độ phân giải xuất, mặc định 0,23 mm ở đường tự động. | Không sao chép STL xem trước. Kiểm header `RESEARCH ONLY`, `ESTIMATED`, trạng thái nháp, `approval_implied=false`, `requires_doctor_confirmation=true`. Không cấp nhãn sản xuất. |
| PDF nháp | `ShellSession.export_draft_report` | Chỉ demo ca mẫu thật có pose. Giữ dấu nháp, giá chưa định, kết luận an toàn chưa biết. Không đổi trạng thái duyệt. |
| PDF qua kiểm định | `export_demo_report` → `logic/real_plan.py:export_real_report` trên ca mẫu thật | Giữ `_require_export`, bác sĩ hợp lệ, `real_missing(9)` rỗng, `can_export_report()`, pose trùng `real_decision_pose`. Giữ chặn PDF dựng sẵn của phantom sau chỉnh tay. |
| XNav | `export_xnav_research` trong Nâng cao | Riêng biệt, chủ động chọn, cùng cổng duyệt báo cáo, nhãn nghiên cứu. Không gộp mặc định. |

**Một lần chốt xuất.** Chốt thay đổi đang chờ bằng `flush()`, chụp phiên bản đầu vào, kiểm quyền từng tệp, chọn thư mục một lần. Kiểm lại sau khi hộp thoại đóng. Dựng vào thư mục tạm cùng ổ đĩa, đọc lại nhãn, số mặt, kích thước STL và tính toàn vẹn PDF. Chỉ đổi tên thư mục mới sau khi mọi tệp đều đạt và phiên bản, chế độ, quyền vẫn khớp. Hủy, hết dung lượng, đổi ca hoặc một tệp lỗi thì bỏ bản tạm, giữ nguyên gói cũ và hiện nguyên nhân. Không ghi đè ngầm. Lệnh xuất riêng vẫn có trong phần nâng cao và chịu cùng cổng.

## 5. Bất biến và vòng đời

- **Hệ tọa độ.** `CBCT_LPS` theo mm cho mọi pose, điểm, lưới và số đo. `logic/mrml_bridge.py` chuyển RAS ↔ LPS qua `ivn.frames` đúng một lần. Kiểm biến đổi cứng bằng `frames.assert_rigid`, từ chối scale, phản chiếu, sai hệ, số không hữu hạn. Kiểm affine voxel, spacing và lưới mask riêng. Không tự đảo dấu trong UI.
- **Quyền.** Giữ `logic/workflow_gate.py`, `logic/real_unlock.py`, `ivn.review.ReviewGraph`, `ivn.report_guard` và các contract. Hành động duyệt đi qua `_review_allowed`, `_require_actor`, `_step_open_or_explain(strict=True)`, `approval_blocker`, chặn lỗi ống thần kinh S3 và `step_precondition_message`. Giữ `begin_review`, `mark_clinician_edited`, `approve_step`, `reject_step`, kiểm người duyệt và log. AI, agent, tác vụ nền và thao tác điều hướng không được duyệt. Mọi chữ LLM vào phiếu phải qua `guard_patient_explanation` và `ivn.report_guard`. Thiếu số hợp lệ dùng văn mẫu.
- **Tác vụ nền.** Sao chép mảng cần dùng trên luồng chính, truyền dữ liệu thuần vào worker. Chỉ luồng Qt đọc/ghi MRML, widget, QPrinter. Học theo `_preview_future`, `_preview_timer`, `_finish_preview`. Mỗi yêu cầu mang mã phiên tăng dần cùng khóa đầu vào. Không chạy hai tác vụ nặng cho cùng yêu cầu. Hủy bằng cờ và kiểm trước khi công bố. Nếu worker không dừng được, bỏ kết quả khi trả về và dọn tệp riêng sau khi hoàn tất.
- **Đổi dữ liệu.** Khóa gồm ca và phiên, hash volume/mask, hàm, FDI, nhận dạng IOS và ma trận thế giới, pose và cỡ, cấu hình, kit, phiên bản đồ thị, các điểm/tham số CAD liên quan và chế độ. Đổi đầu vào làm mất hiệu lực ngay các kết quả phụ thuộc, kể cả khi kéo rồi Undo trong một vòng sự kiện. So lại khóa khi nhận kết quả và ngay trước khi xuất. Không chỉ dựa vào `GetMTime()` của đường viền. [AUDIT-V204](../audit/AUDIT_V204.md) ghi nhận kéo điểm có thể giữ nguyên MTime. Theo dõi sự kiện điểm, mesh, transform và đọc lại tọa độ đã đặt khi chốt.
- **Phiên bản và cảnh.** Dùng `record_placement_edit`, `record_ai_restore` và `mark_ai_regenerated` đúng nguồn. Giữ lan truyền `superseded` và tạo phiên bản nháp khi tính lại. Xóa báo cáo an toàn cũ, GV, mô phỏng xoang, mão, máng, liên kết S8 và pose đã chốt nếu đầu vào của chúng đổi. Không tái sử dụng ngữ cảnh S8 chỉ vì trùng người duyệt. Bảo toàn lịch sử hiệu chỉnh. Giữ `ShellSessionAdapter.suppressed`, `CADCommandStack` và kiểm hash khi mở phiên. Không khôi phục quyền duyệt cũ bằng Undo. Khi đổi ca hoặc đóng cảnh, dừng đặt điểm, gỡ observer, hẹn giờ và node tạm, trả lại các lát cắt. Giữ thứ tự refresh editor trước MPR.

## 6. Hợp đồng kiểm tra phải bảo toàn

Giữ toàn bộ kiểm tra L5 qua widget thật. Không đổi chỉ số, thứ tự combo, khóa dữ liệu, nhãn mà script đang so khớp hoặc thay bằng widget giả. Khi cần câu chữ ngắn hơn, đặt ở phần tóm tắt mới, giữ nút chức năng gốc trong ngăn chi tiết. Gán `objectName` ổn định cho điều khiển mới và tên truy cập tiếng Việt. Phải kiểm thêm luồng bốn trang khi ngăn nâng cao **đóng**, tránh trường hợp script bấm được nút nhưng bác sĩ không thể tìm thấy nó.

| Script trong [scripts/](../../scripts) | Nút, hành vi và đối chứng cần giữ |
|---|---|
| `slicer_l5_widgets_check.py` | S4 `reg_panel._auto_btn` tạo đề xuất mới và ma trận IOS thế giới đúng. S5 `follow`, `angle`, `depth`, `_RULERS`, `_ruler_labels`, `profile_button`, `profile`. Đúng 5,000 mm, 90°, cảnh báo GV, 11 độ sâu trục và vòng kể cả chóp. Red/Yellow/Green quay +30°, sâu 4 mm, kéo và trả pose cập nhật ngay, xóa GV cũ, tắt bám. |
| Cùng script, phần CAD | S6 `combos`, `margin_btn`, `bottom_btn`, `tibase_btn`, `cement_spin`, `channel_check`, `channel_d_spin`, `reach_combo` với `tibase_top`. IOS thiếu mốc phải bị chặn. Phép đo dương đường hoàn tất và đáy mão chỉ trên trụ tổng hợp. S7 `preview_button`, `export_button`, `fields`, `output_dir_provider`. Sai undercut không tạo tệp. Phân biệt preview 0,38 và STL 0,23 mm, đúng nhãn, hình học, metadata, số mặt, độ dày và kích thước tệp. |
| `slicer_e2e_real_chain.py`, `slicer_auto_reg_check.py` | Tự mở hàm dưới, `_quick_buttons["real_upper"]`, `_step_buttons`, `reg_panel._model`, `last_proposal`, `implant_edit_panel.editor.scene`, Ti-base, kết quả worker và node preview. `pdf_export_button` giữ “Xuất PDF Nháp (Trải nghiệm)”. PDF nháp hợp lệ, không mục nào được duyệt, báo cáo qua cổng vẫn khóa. |
| `slicer_full_clickthrough_check.py`, `slicer_step_toggle_check.py`, `slicer_panel_rebind_check.py` | Phantom R46/R16 đúng chế độ. `_demo_case_combo`, “Nạp ca đã chọn”, `_status_label`, `_next_step_label`, `_step_stack`, nút bước checkable, bấm lại vẫn chọn. “Bắt đầu rà soát”, “Đánh dấu đã sửa”, “Duyệt bước này”, “Từ chối”. Khi S6 xong mà S5 còn nháp, S7 vẫn khóa. Giữ bảng Pareto, “Chọn”, “Duyệt (Approve)”, PDF, XNav và gắn lại đúng ca. |
| `slicer_implant_edit_check.py`, `slicer_session_check.py` | `platform_spins`, `diameter_spin`, `theta_spin`, `undo_btn`, `restore_btn`, `report_text`, `history_text`. Giữ nút cửa sổ, `session_panel._buttons` với `save/open/undo/redo`, `session_bundle_dir_provider`, kiểm lại pose, số đo, lịch sử và khóa sau khi mở phiên. |
| `slicer_real_sample_check.py`, `slicer_smoke.py`, `slicer_demo_walkthrough.py`, `slicer_demo_capture.py` | Kiểm khởi động, dữ liệu mẫu, FDI, nút mở nhanh, chuyển demo/audit và trạng thái hiển thị. Ảnh và tệp đầu ra chỉ lưu cục bộ. |

**Rủi ro từ trước khi đổi UI.** Một số script như `slicer_implant_edit_check.py`, `slicer_session_check.py` và `slicer_real_sample_check.py` tìm chuỗi cũ `ca demo (phantom`. Một số đường còn gọi `_clinician_input.setText` dù mặc định đã là `None`. Lập bảng kết quả trên cùng commit gốc trước khi sửa UI. Giao việc cập nhật bộ chọn lỗi thời riêng, dùng điều khiển đang hoạt động, không bỏ phép kiểm và không thêm ô bác sĩ giả. Danh sách trên là yêu cầu hồi quy cho V2-UX. Phạm vi chạy thực tế của V2-UX-PREP ghi trong [biên bản bàn giao](../../outputs/agent_mailbox/to_claude/V2-UX-PREP_DONE.md).

## 7. Trình tự triển khai và đo hiệu quả

1. **Chốt điểm tích hợp sau các nhánh lõi.** So lại đầu vào và lỗi của V2-07 (đường hoàn tất, đáy mão), V2-08 (ROI, đường viền, undercut), V2-10 (đề xuất trụ và kiểm mão) và V2-11 (CAD). Giữ kiểm kit V2-03, hướng hàm và va chạm V2-04, hủy phân đoạn và chốt pose V2-05, QC khớp V2-06. Không đưa thuật toán hình học vào widget.
2. **Đổi điều hướng trước.** Triển khai ánh xạ và ngăn chi tiết, kiểm S7 dùng chung, màn hình hẹp, phóng to chữ, bàn phím, focus sau lỗi và chuyển ca. Giữ lối mở chín bước trong Kiểm định để đối chiếu cùng một phiên. Nếu có hồi quy, trả lại bố cục cũ mà không đổi định dạng phiên hoặc đồ thị.
3. **Nối tự động hóa theo thứ tự chuẩn bị → đặt trụ → máng → xuất.** Sau mỗi phần chạy lại các test trong `slicer/ImplantVN/tests` liên quan, nhất là `test_workflow_modes`, `test_slicer_shell`, `test_real_unlock`, `test_reslice_measure_step`, `test_session_adapter`, `test_u1_u4_lifecycle` và `test_real_chain_e2e`. Lead hoặc reviewer độc lập viết/duyệt contract mới. Kiểm đổi hàm giữa lúc chạy, mất model, FDI mâu thuẫn, thiếu TRE, sai kit, sai hướng, thay cỡ khi đang dựng, kéo đường viền, Undo trước khi worker trả về, xuất lỗi một tệp và chuyển chế độ chỉ đọc.
4. **Đo trên cùng máy và hai giao diện.** Chạy Slicer 5.8.1 bằng `--no-splash --no-main-window --additional-module-paths slicer/ImplantVN --python-script scripts/slicer_l5_widgets_check.py` và lặp với `slicer_e2e_real_chain.py`. Đặt `LANG=en_US.UTF-8`, `LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1` và `IMPLANTVN_DEMO_BUNDLE_DIR` đến bộ mẫu có phân đoạn. Luôn chạy **real_lower và real_upper**. Kiểm riêng ca chưa có cache, phantom, lượt tương tác trên màn hình thật và máy trạm Windows. Không suy ra kết quả inference từ lần nạp cache.
5. **Nghiệm thu độc lập.** Với từng ca, đo từ mở đến ảnh chồng, từ chọn răng đến phản hồi đầu tiên và kết quả đo cuối, thời gian tới preview và gói xuất. Tách thời gian cầm chuột khỏi thời gian chờ, đếm lượt đổi trang, nhấp, nhập số, mốc và xác nhận. Đo riêng demo và audit, cache nóng và lạnh. So trung vị nhiều lượt cùng tác vụ và ghi cả lượt bị chặn. Mục tiêu đề xuất là không cần tìm trang kỹ thuật trên đường nháp đủ đầu vào, một nơi đổi cỡ, một lần dựng xem trước, một lần chốt xuất và giảm thời gian thao tác. Không tính bỏ qua bước kiểm là tiết kiệm thời gian. Yêu cầu không phát sinh duyệt tự động, báo xanh sai, kết quả cũ hay tệp sai phiên. Chạy portability, WP gate và bộ hồi quy theo quy định trước khi tích hợp. Kết quả kỹ thuật tách khỏi nghiệm thu lâm sàng.

### Nguồn đối chiếu cho quyết định thiết kế

Trong kho BSR cục bộ, `BlueSkyPlan/BlueSkyPlan4/wizard.xml` trong `01_Original_Archive-004.7z` có 8 wizard, 85 bước, điều kiện và xử lý quay lại. Giữ hướng điều phối theo điều kiện. Các chức năng đo khoảng cách, góc và mật độ tách riêng ở `BlueSkyPlan.exe!0x1406967a0` (ma trận C10–C11). Đối chiếu `Dental-CBCT-Viewer/src/core/measureStats.ts` và `boneQuality.ts` về trục, vòng và độ sâu. Giữ quy tắc ImplantVN dùng GV chưa hiệu chuẩn, từ chối thiếu mẫu, không gán HU hay phân loại xương. Tham khảo `DentCraft/crates/dentcraft-workflow/src/lib.rs` về từng bước theo nhu cầu và `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py` về tiến độ và kết thúc tác vụ. Không chuyển preset lâm sàng, tài sản hay dependency từ các nguồn này.

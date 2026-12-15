VERDICT: FAIL

# AUDIT-V246R · Tái kiểm V2-46 sau bản vá 0ca7860

**Đề nghị giữ ngoài main.** Khi bật cả QC chặt và kiểm tự giao, STL vẫn được công bố nếu một cặp tự giao cũ biến mất và một cặp khác xuất hiện. Khi tắt kiểm tự giao, giao diện báo kiểm khứ hồi hình học đạt cho STL có 11 cặp mới. Một lần nhập lỗi cũng có thể để nút xuất trỏ sang nguồn khác. Đây là các phản ví dụ độc lập ngoài pytest.

OpenAI Codex kiểm chéo bản vá của Google Gemini 4 Neon Extra trên `team/AUDIT-V246R`, ngày 16/12/2026. Đối chiếu [sáu P1 và ba P2 vòng đầu](AUDIT_V246.md). Mọi số đo trên ca mẫu là kiểm chứng kỹ thuật nội bộ tại máy Mac. Chưa chạy Windows, chưa kiểm định lâm sàng.

| Mục vòng 1 | Kết luận tái kiểm | Bằng chứng quyết định |
|---|---|---|
| P1-1 | Đạt | Ngăn gập sẵn ở Bước 4, luồng bốn trang giữ 6 lần bấm trên cả hai ca |
| P1-2 | Còn lỗi | Đổi ca bình thường đã dọn sạch, nhập hỏng còn cho xuất với nguồn khác |
| P1-3 | Còn lỗi | Cặp (0,1) biến mất, (2,3) phát sinh, kết luận vẫn đạt |
| P1-4 | Còn lỗi | Thư mục cha tương đối là liên kết vẫn được ghi trong PythonSlicer |
| P1-5 | Còn lỗi | SI lỗi giữ kết luận cũ, dấu thể tích tổng che một vỏ đảo |
| P1-6 | Đạt với mặt phẳng | 40/40 chữ U đúng diện tích, 20/20 trường hợp lỗi bị chặn |
| P2-1 | Còn giới hạn | Cờ CAD thay đổi khi xoay khối 12 mm |
| P2-2 | Còn giới hạn | Tên có khoảng trắng và tên node vẫn lọt vào thông báo |
| P2-3 | Sửa một phần | Đã nêu rõ OBJ chỉ đọc hình học, cách bọc đường dẫn trong `Path` cho kết quả khác chuỗi |

## P0

Không ghi nhận thay đổi G1–G3, tự duyệt hay chuyển dữ liệu ra ngoài. Các phép thử lỗi ghi và tên tệp dùng tệp đánh dấu tổng hợp trong thư mục tạm. Không suy rộng từ API cục bộ sang hành vi từ xa.

## P1 · Các lỗi chặn tích hợp

### P1-3 · Vẫn công bố STL có cặp tự giao mới

[So sánh dòng 481–520](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L481) chỉ chặn khi **tổng** tăng hoặc một cờ CAD bị hạ. [QC nguồn](../../ivn/mesh_qc.py#L181) bỏ chỉ số các cặp. Tôi so tập chỉ số mặt bằng `self_intersections(check_patch=True, return_pairs=True)` và kiểm độc lập dấu của z − 100 − x. Thứ tự mặt giữ nguyên khi đọc STL.

Dựng bốn tam giác rời chỉ số, theo thứ tự A, B, A′, B′. A có ba đỉnh (0,0,100), (20,0,120), (0,20,100) mm. B bắt đầu từ (4,3,104), (10,3,110), (4,8,104). Tính theo đơn vị 10⁻⁶ mm, đặt `Δx(B)=6` cho cả ba đỉnh, `Δz(B)=(4.2, 10, 10)`. Cặp sau dùng cùng tọa độ gốc, cộng 30 mm vào y của A′ và B′ rồi chỉ dịch B′ với `Δx(B′)=1.5`, `Δz(B′)=(2.8, 9, 9)` theo đơn vị 10⁻⁶ mm. Hình chiếu B và B′ nằm trọn trong tam giác tương ứng. Dấu hỗn hợp chứng minh có giao xuyên, cùng dấu chứng minh tách rời.

```text
                         10^6 (z - 100 - x) tại ba đỉnh
B   nguồn                -1.79999999   4.           4.
B   float32               1.43051148   1.90734863   1.43051148
B′  nguồn                 1.30000001   7.50000001   7.50000001
B′  float32              -1.43051148   5.7220459    6.19888306
swap source [(0, 1)] float32 [(2, 3)]
swap strict=True published= True si_preserved= True delta= 0 pairs [(2, 3)]
```

Chạy riêng A′ và B′ thì chặn đúng `0 -> 1 (+1)`. Hai lập phương cạnh 20 mm ở (50,0,0) và (70.000002,3,4) bị chặn đúng `0 -> 11 (+11)` và giữ nguyên tệp `previous`. Khi bỏ chọn kiểm tự giao, [panel](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L498) truyền cờ cho cả nguồn lẫn đích. [So sánh](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L489) giữ `si_ok=True` khi cả hai cùng thiếu. Kiểm lại độc lập tệp đã xuất cho kết quả sau.

```text
cube UI noSI strict= True success= True si= None cad= False pairs_after= 11 roundtrip= ĐẠT · Δarea=0.00e+00 mm² · Δsi=None
verify_roundtrip=False published eq= False after= 11
shift 0.0009765625 enc False eq False
shift 7.62939453125e-06 enc False eq False
```

Hai dòng cuối là phép dịch giả 1/1024 mm và 1 ULP tại x=100 mm. [So khớp từng góc float32](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L415) đã sửa đúng. Cờ `verify_roundtrip=False` là nhánh API riêng ở [dòng 928](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L928), UI luôn truyền True. Cần chặn hiệu tập `pairs_after - pairs_before` khác rỗng khi xuất chặt, yêu cầu có phép đo SI cho STL chặt và hiện “chưa kiểm” nếu chỉ lưu thô.

### P1-2 · Nguồn sau nhập lỗi và sau khi phiên mất hiệu lực

[Panel dòng 277–288](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L277) xóa bảng và `last_import` nhưng giữ `last_export`, node đã nhập, đường dẫn xuất và nguồn bundle. [Dòng 344–370](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L344) trả mesh đầu khi không còn lựa chọn. Test của WP [dòng 537–560](../../tests/test_v2_46_mesh_io_formats_ui.py#L537) dùng bundle trống. Với bundle có mesh, probe ngoài Qt cho kết quả sau.

```text
bad import last_import False last_export True rows 0 source MeshA
switch before refresh wrote True source MeshB
disposed active False exported True
closed export False closed import True rows 21
```

Lượt đổi bundle trực tiếp gọi xuất vào đường dẫn dành cho A trước khi refresh, ghi **B**. Gọi lại panel đã dispose vẫn xuất được khi session có bundle. Đóng ca thì xuất bị chặn, nhưng [slot nhập](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L396) bỏ qua giá trị False của `_sync_case_binding()`. Gọi trực tiếp `MeshIOStep` sau nhập hoặc xuất lỗi cũng còn `last_import` hoặc `last_export` từ lần thành công. Đây là phép mô phỏng callback trễ qua API. Phần bên dưới kiểm riêng đường chuyển ca thông thường trong shell. Cần kiểm tra phiên trước khi đọc đường dẫn, vô hiệu hóa callback đã dispose và yêu cầu chọn lại nguồn sau nhập lỗi.

Trên PythonSlicer, nạp `real_upper`, chọn IOS ở chỉ số 1 bằng cách đặt `currentIndex` trên bộ chọn giả cho panel không Qt. Nhập A.obj, ghi lưới đối chứng 12 mặt bằng đối số tường minh vào A.ply, nhập B.obj không tồn tại rồi xuất lại vào A.ply mà không truyền mesh. Tệp bị thay bởi IOS của **cùng ca**. Đây là lỗi chuyển nguồn sau nhập hỏng, chưa phải bằng chứng rò ca ở đường chuyển ca chuẩn.

```text
real_upper index 1 error True valid_source True last_export True
real_upper .ply facesBefore 12 facesAfter 347801 exactBundle True error False
```

Kiểm lại bằng nút thật trong `MeshIOPanel` Qt độc lập trên Slicer 5.8.1, giữ QC chặt và kiểm tự giao. Chọn IOS ở chỉ số 1 trước khi nhập A.obj. Bấm xuất A.ply, nhập B.obj thiếu rồi bấm xuất lần nữa, không đổi lựa chọn hay đường dẫn giữa hai lần xuất. Đọc tệp thực và so cả tọa độ lẫn chỉ số mặt. Ở chỉ số mặc định 0, nguồn dự phòng có 5 mặt suy biến nên chặn và giữ 12 mặt của đối chứng STL. Ở chỉ số 1, nguồn hợp lệ được ghi đè vào tệp đối chứng PLY.

```text
[R246] real_upper .stl index 0 targetFaces 291759 blockedImport True retainedPath True enabled True mrmlNone True
[R246] real_upper .ply index 1 targetFaces 347801 blockedImport True retainedPath True enabled True mrmlNone True
[R246] real_upper .ply facesBefore 12 facesAfter 347801 exactBundle True error None
[R246] reviewUnchanged True
```

**Bất thường khi hủy widget.** Sau khi in các số trên, lượt bổ sung tạo hai panel độc lập không có widget cha thoát với mã 245. Báo cáo hệ điều hành lúc 03:11:58 ghi `SIGSEGV EXC_BAD_ACCESS`, ngăn xếp có `QWidget::~QWidget()`, `PythonQtInstanceWrapper_deleteObject`, `PythonQtSignalReceiver::~PythonQtSignalReceiver()` và `PythonQtShell_QGroupBox::~PythonQtShell_QGroupBox()`. Cần kiểm thêm quyền sở hữu widget và thời điểm `deleteLater()`. Chưa quy được lỗi hủy cho riêng bản vá. Không tính lượt này là PASS. Các phép đo ghi nhầm trước khi thoát khớp với PythonSlicer. Hai script chính và phép chuyển ca trong shell đều trả 0 trên Slicer 5.8.1.

### P1-4 · Còn trường hợp ghi qua thư mục liên kết

[Kiểm thư mục cha](../../ivn/mesh_io.py#L133) bỏ qua mọi cha có tối đa hai thành phần. Trong thư mục tạm, tạo thư mục đích và liên kết thư mục tương đối, rồi kiểm ba đuôi từ thư mục làm việc đó. Với Python 3.14, cả ba lượt `write_mesh` trực tiếp cho `relative_parent_blocked False published True`. `MeshIOStep` chặn cả ba vì lần kiểm đường dẫn tạm tuyệt đối tiếp theo. Trong PythonSlicer 3.9.10, cả `MeshIOStep` và `write_mesh` đều ghi qua cùng thư mục liên kết tương đối với cả ba đuôi. Ví dụ nguyên văn `.stl step relative_parent_blocked False published True` và `.ply writer relative_parent_blocked False published True`. Cần kiểm đủ các thư mục do người dùng chỉ định, kể cả đường dẫn tương đối, trước khi tạo vùng tạm.

- Kiểm từng tệp bằng `MeshIOStep` trên Python 3.14 chặn liên kết ở chính đích, liên kết đứt và cha tuyệt đối. Chèn `OSError` vào đúng lần `os.replace` cuối, cả STL/PLY/OBJ đều cho `replace_failed= True old_intact= True temp_left= 0`. Mỗi lần ghi thành công với tên tiếng Việt đọc lại đủ 12 mặt. Chưa thử ghi đồng thời hoặc ngắt điện.
- [compare_formats](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L1025) chặn 7 stem sai gồm `../outside`, không tạo tệp ngoài. API xuất một tệp chấp nhận đường dẫn đích tường minh có `..`, API này không có tham số giới hạn thư mục. Tính nguyên tử chỉ áp dụng cho từng tệp. Cho đích PLY là liên kết thì `compare_formats later error True STL intact False OBJ exists False`. Nên kiểm trước cả ba đích và nêu rõ phạm vi cam kết khi lỗi giữa chừng.

### P1-5 · QC cũ sau lỗi tính SI và kết luận sai hướng nhiều khối

[QC](../../ivn/mesh_qc.py#L185) ép `int(hits)`. [Bước kiểm](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L768) chỉ bắt `MeshError`. Sau một lần đạt, thay phép đo SI bằng hàm ném `ValueError` hoặc trả `(None,0)`. Lệnh xuất dừng trước khi ghi, nhưng lỗi vượt khỏi slot và bảng cũ vẫn ghi đạt. Đây là lỗi tiêm có kiểm soát, khác với người dùng chủ động bỏ chọn SI.

```text
SI failure ValueError old_intact True last_error None staleCAD True
SI failure TypeError old_intact True last_error None staleCAD True
```

[Hướng mặt](../../ivn/mesh_qc.py#L200) dựa trên dấu thể tích tổng. Hai lập phương ngoài nhau, cạnh 20 mm hướng ra ở gốc và cạnh 10 mm **đảo toàn bộ mặt** ở (30,0,0), có thể tích lần lượt +8000 và −1000 mm³. Tổng dương che khuất thành phần đảo. Kết quả nguyên văn `mix nmV=0 nmE=0 si=0 chi=4 bnd=0 vol=7000.0 orientation=POSITIVE_OUTWARD units=True cad=True strictBlocked=False`. UI ghi “ĐẠT (sẵn sàng CAD nghiên cứu)”. Cần kiểm hướng từng vỏ với quan hệ chứa nhau, trả chưa xác định nếu chưa phân giải được. Xóa QC cũ và báo tình trạng chưa đo khi backend lỗi.

## P2 · Các giới hạn còn lại

1. **Đơn vị và tư thế.** Hai hệ số 0,001 và 1000 trên khối cạnh 20 mm đều giữ số gốc, hiện cảnh báo và `cad=False`. Đảo toàn khối cho `vol=-8000.0 orientation=INVERTED_NEGATIVE_VOLUME units=True cad=False`. Tuy vậy, [check_units](../../ivn/mesh_qc.py#L89) dùng cạnh lớn nhất của hộp bao theo trục. [Kết luận CAD](../../ivn/mesh_qc.py#L211) coi việc lọt miền này là xác nhận đơn vị. Khối 12 mm xoay 45° quanh z đổi `units=False cad=False` thành `units=True cad=True` trong khi thể tích 1728 mm³ bất biến. Ghi STL với cạnh `14.9999999` hoặc `200.0000001` mm đều cho `cad False -> True warnings 1 -> 0` vì làm tròn vào biên. Nên coi miền 15–200 mm là cảnh báo kích thước, giữ cảnh báo nguồn và tách xác nhận đơn vị khỏi tư thế.
2. **Tên và đường dẫn.** Nhập tệp bình thường tạo tên nội bộ, không còn marker trong tóm tắt. [Bộ lọc](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L46) tách theo khoảng trắng. Với tên thiếu `file SYNTH_MARK_246 missing.obj`, kết quả có `Mesh file not found: <tệp đã chọn> SYNTH_MARK_246 <tệp đã chọn>`. Truyền riêng `source_name="SYNTH_MARK_246.obj"` cho `source marker summary True qc True payload False`. Cần mã nguồn nội bộ cả với tên MRML, thông báo theo mã lỗi và đuôi hợp lệ. Chưa thấy marker trong nội dung tệp xuất.
3. **Hợp đồng OBJ và đường dẫn Windows trên POSIX.** [load_mesh](../../ivn/mesh_io.py#L1036) đã ghi rõ chỉ đọc hình học. `1/999/99 2/0/0 3/42/34 4/-99/0` vẫn được chấp nhận, hậu tố không phải số như `1/x/1` bị chặn. Dạng `1/ 2/ 3/ 4/` cũng được nhận. [Chuẩn hóa đầu ra](../../ivn/mesh_io.py#L157) chặn chuỗi `str(PureWindowsPath(dest))` đúng cả ba đuôi. Bọc chính chuỗi trong `Path(...)` trên macOS thì cả ba cho `Path(win-text) blocked= False literal= True`. Chưa kết luận hành vi trên Windows.

## Các đối chứng đã qua và ranh giới

### P1-1 và P1-2 · Đường chạy Slicer

[Shell Bước 4](../../slicer/ImplantVN/ImplantVNLib/ui/main_shell.py#L426) gắn ngăn `mesh_io_box` gập sẵn và tạo panel khi mở. [Hàm dọn](../../slicer/ImplantVN/ImplantVNLib/ui/main_shell.py#L524) được gọi trước `chairside.before_load()`, sau cài phiên, khi đóng scene và khi hủy panel. Đã mở bằng nút Bước 4 ở giao diện nâng cao, giữ panel đang có kết quả hoặc lỗi khi bấm chuyển `real_lower → real_upper → real_lower`, rồi `slicer.mrmlScene.Clear(0)`. Thử riêng này dùng Slicer 5.8.1 qua cùng khóa tài nguyên, trả 0. Không còn model, display node do panel tạo hay model của ca cũ theo các ID đã ghi. Panel cũ được gỡ, bảng, đường dẫn, lỗi và cache đã trống. Bộ chọn ngắt khỏi scene. Không thấy observer do panel tự đăng ký bằng `AddObserver`. Chưa đếm được mọi observer nội bộ của Qt/VTK.

```text
[R246] real_lower step 4 enabled True collapsed True initial True
[R246] lower->upper disposed True drawer True noPanel True values 0 rows 0 cache 0 ownedModel/display 0 0 prevModels 0 detach/path/rows/export [True, False, False, 0, True]
[R246] real_upper step 4 enabled True collapsed True initial True
[R246] real_upper badImport last_import False last_export True rows 0 owned 1 exportEnabled True outRetained True errMarker True
[R246] real_upper siFailure ValueError err None rows 21 staleCAD True staleStatus True
[R246] upper->lower disposed True drawer True noPanel True values 0 rows 0 cache 0 ownedModel/display 0 0 prevModels 0 detach/path/rows/export [True, False, False, 0, True]
[R246] real_lower step 4 enabled True collapsed True initial True
[R246] clear disposed True drawer True noPanel True values 0 rows 0 cache 0 ownedModel/display 0 0 prevModels 0 detach/path/rows/export [True, False, False, 0, True]
[R246] sceneClosed True
```

Năm giá trị cuối lần lượt là bộ chọn đã tách scene, đường nhập còn chữ, đường xuất còn chữ, số dòng QC và nút xuất còn bật ngay sau `dispose`. Giá trị cuối True thuộc **widget đã ẩn**, không chứng minh bấm được trên màn hình sau đổi ca. Ở `real_upper`, probe Qt tái hiện P1-3 với `swap True pairs [[2, 3]]` và P2-2 với `renamed summary True status True`. `ReviewGraph` của mỗi ca không đổi. Trên đường chạy shell, bấm xuất sau lần nhập tệp thiếu với lựa chọn mặc định giữ 12 mặt STL ban đầu và báo lỗi. Trường hợp ghi nhầm ở P1-2 dùng lựa chọn IOS khác.

### P1-5 · Phân biệt QC cơ bản, CAD và quyền ghi nháp

Đọc chỉ số ở chế độ kiểm thô, sau đó thử xuất PLY theo mặc định. `strict=True` chỉ chặn một phần lỗi, nhãn CAD là kết luận riêng. Không có căn cứ buộc mọi lưới phải có χ=2.

| Probe | Kỳ vọng giải tích | Đo được | Xuất mặc định |
|---|---|---|---|
| Hai lập phương chung một đỉnh | χ=3, V=16000 mm³ | nmV=1, nmE=0, si=0, χ=3, V=16000, CAD=False | Chặn |
| Thêm mặt (0,1,5) vào khối có hai cạnh này đã kín | Hai cạnh có ba mặt | nmE=2, nmV=3, CAD=False | Chặn |
| Đảo một mặt | Hướng mâu thuẫn | INCONSISTENT, V=None, CAD=False | Chặn |
| Bỏ hai tam giác một bên | χ=1, bốn cạnh biên | χ=1, bnd=4, V=None, CAD=False | Ghi |
| Hai khối rời cùng hướng | χ=4, V=16000 mm³ | χ=4, si=0, V=16000, CAD=True | Ghi |
| Xuyến bán kính 15 và 4 mm, 20×12 | χ=0, genus=1 | χ=0, genus=1, si=0, CAD=True | Cả ba định dạng qua |
| Tắt SI trên khối kín | Không gán 0 | `CHƯA KIỂM (si=None)`, CAD=False | Ghi |

Hai khối cắt nhau lệch (12,3,4) mm cho `.ply cross 15 warn 1 1 cad False` và `.obj cross 15 warn 1 1 cad False`. Cảnh báo nguồn đã được giữ khi nạp lại. QC hiện riêng số đỉnh thắt và các lý do chưa đạt.

### P1-6 · Đa giác lõm và GENERALIZATION

[Newell và cắt tai](../../ivn/mesh_io.py#L257) cho kết quả đúng trên chữ U của vòng 1, diện tích 40² − 20×30 = 1000 mm². Dùng seed 24606, 10 lần mỗi định dạng, gồm mặt gốc và các mặt nghiêng 3D, đổi đỉnh đầu cùng chiều hoặc đảo chiều. OBJ dùng chỉ số vị trí âm với `v/vt/vn`. Mỗi lượt đều có 6 tam giác cùng hướng đường bao. Mỗi định dạng chặn 5 mặt lỗi gồm hai đường bao tự cắt, lặp chỉ số, thẳng hàng và trùng tọa độ. Chỉ số vị trí 0, âm quá miền và vượt số đỉnh cũng bị chặn.

```text
obj U n 10 area 1000.0 maxerr 6.821210263296962e-13 maxSI 0 min_signed_cross 200.0 badBlocked 5
a U n 10 area 1000.0 maxerr 5.684341886080801e-13 maxSI 0 min_signed_cross 200.0 badBlocked 5
< U n 10 area 1000.0 maxerr 4.547473508864641e-13 maxSI 0 min_signed_cross 200.0 badBlocked 5
> U n 10 area 1000.0 maxerr 7.958078640513122e-13 maxSI 0 min_signed_cross 200.0 badBlocked 5
```

Ba dòng sau là PLY ASCII, nhị phân little-endian và big-endian. Giới hạn ngoài lớp đa giác phẳng là tứ giác vênh cạnh chiếu 40 mm có một góc nâng 30 mm. Đổi đỉnh đầu luân phiên cho `nonplanar quad cyclic areas 2000.0 1966.190379 2000.0 1966.190379`. Mặt vênh không có phép tam giác hóa duy nhất. Nên cảnh báo hoặc nêu rõ quy ước đường chéo.

Khối cạnh 20 mm, seed 24603, 18 tư thế SE(3) với mỗi trục tịnh tiến trong [−125,125] mm, dùng `frames.assert_rigid` và `ivn.frames`. Cả 54 tệp tên tiếng Việt giữ χ=2, CAD=True. STL đúng từng góc sau ép float32, OBJ/PLY giữ tọa độ float64. Bốn số cuối lần lượt là sai khác tọa độ cực đại theo trục so với nguồn (mm), sai số diện tích so với 2400 mm², thể tích so với 8000 mm³ và sai khác LPS→RAS→LPS (mm).

```text
.stl 18 max_xyz_dA_dV_frame 4.86780649567e-06 0.000300181625335 0.00159277205148 0
.ply 18 max_xyz_dA_dV_frame 0 1.81898940355e-12 1.00044417195e-11 0
.obj 18 max_xyz_dA_dV_frame 0 1.81898940355e-12 1.00044417195e-11 0
```

## Phạm vi Git và bằng chứng chạy

- HEAD được kiểm là `0ca78605cb108cc3206f5e22e2c239adb6b5e026`, gốc chung `112f7aaeb872a5d25deb2d16d2ed3e3c4d8741e4`. `git diff 112f7aa..HEAD` có 9 tệp, +3561/−60, gồm `ivn/mesh_io.py`, `ivn/mesh_qc.py`, ba tệp Slicer `mesh_io_step.py`, `main_shell.py`, `mesh_io_panel.py`, script kiểm định dạng, unit test WP, thư DONE và báo cáo vòng 1. Riêng bản vá có 8 tệp, +1248/−216. `git diff --check` sạch. Diff giới hạn ở `config/`, `tests/contracts/`, `ivn/geom/`, `frames.py`, `review.py`, `safety_link.py`, `canal.py`, `guide.py`, `guide_body.py` trả 0 với `--quiet`.
- `git merge-tree --write-tree main HEAD` với `main=3e55b013bddc012351fad64e36a8315336a381ba` trả 0, cây `b938d7a8796f0617a93933e2feb9b95b66711c53`. Hai diff từ gốc đến HEAD và từ main đến cây trên có cùng `git patch-id --stable` là `2facb4c7a05a04334a6478f3c8d5ac7f22ef9220`. Dùng `git archive` của cây trên để kiểm V2-43 vì tệp đó chưa có ở HEAD. Không merge hoặc chuyển nhánh.
- Trong lúc kiểm, `main` tiến tới `1b2c33a9f3a3bf192788ef840adbf760912178da`. Kiểm lại `merge-tree` trả 0, cây `76c64a4d391073c77b10c2651715a284d065b028`, cùng patch-id. Kết quả 346 kiểm thử dưới đây thuộc cây với `3e55b01`. Cây mới chỉ được kiểm Git.
- `resource_guard.py --kind python --wait` bọc mọi lượt pytest/PythonSlicer, `--kind slicer --wait` cho Qt. Sandbox chặn `top` lần đầu, chạy lại với quyền đọc tải máy. Dùng `PYTHONPATH="$PWD" LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, giới hạn 1 luồng cho OpenBLAS, OMP, MKL, vecLib, NumExpr, VTK và ITK, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.
- `ivn.__file__` trong .venv và PythonSlicer là `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V246R/ivn/__init__.py`. Lượt kiểm cây kết hợp dùng `/private/tmp/v246r.1gfXjKBA/merged/ivn/__init__.py` như dự kiến. Chỉ chạy bộ liên quan theo yêu cầu, không chạy toàn kho.

```text
python -m pytest -q -n 1 tests/test_v2_46_mesh_io_formats_ui.py tests/test_mesh_io.py tests/contracts/test_wp01b_mesh_qc.py tests/test_mesh_qc_extra.py tests/test_a1134_crown.py tests/test_mesh_ops.py tests/test_v2_01_mesh_distance_topology.py tests/test_audit_v201.py slicer/ImplantVN/tests/test_real_sample.py slicer/ImplantVN/tests/test_u1_u4_lifecycle.py slicer/ImplantVN/tests/test_v2_15_clinic_import.py slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py slicer/ImplantVN/tests/test_v2_ux_chairside.py slicer/ImplantVN/tests/test_slicer_shell.py tests/test_guide_pipeline.py tests/test_guide.py tests/test_audit_v215.py tests/test_audit_a1134.py tests/test_a1131_dicom_crown.py tests/test_audit_a1131.py
323 passed in 25.93s
Cây kết hợp, cùng lệnh thêm tests/test_v2_43_chairside_streamline.py
346 passed in 21.39s
python scripts/check_portability.py ivn slicer scripts
OK: 0 portability violations found.
python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
Windows readiness: 258 files, 0 findings (advisory)
python scripts/check_wp_gate.py --repo "$PWD" --wp V2-46 --base 112f7aa
OK: WP V2-46 passed anti-shortcut & anti-overfit gate.
```

### REAL_CASES · Hai bundle tại chỗ

Chạy `scripts/slicer_mesh_io_formats_check.py` bằng `PythonSlicer` và Slicer 5.8.1 với `--no-splash --no-main-window --disable-settings --exit-after-startup --additional-module-paths "$PWD/slicer/ImplantVN" --python-script` cho Qt. Cả hai trả mã 0 và xác nhận cùng đường dẫn `ivn` trong worktree. Các đoạn log sau chỉ bỏ tên gốc của lưới.

```text
[V2-46] PythonSlicer real_lower PASS | raw_deg=4 si=26 STL(V=234445,F=466789,chi=-5,area=3114.185,si=22) PLY(V=234459,F=466789,chi=-5,exact=True) OBJ(V=234459,F=466789,chi=-5,exact=True) closed(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
[V2-46] PythonSlicer real_upper PASS | raw_deg=0 si=118 STL(V=174239,F=347801,chi=-23,area=4337.382,si=118) PLY(V=174239,F=347801,chi=-23,exact=True) OBJ(V=174239,F=347801,chi=-23,exact=True) closed(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
[V2-46] Slicer5.8 real_lower PASS | raw_deg=4 si=26 STL(V=234445,F=466789,chi=-5,area=3114.185,si=22) PLY(V=234459,F=466789,chi=-5,float64_exact=True) OBJ(V=234459,F=466789,chi=-5,float64_exact=True) closed_tf(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
[V2-46] Slicer5.8 real_upper PASS | raw_deg=0 si=118 STL(V=174239,F=347801,chi=-23,area=4337.382,si=118) PLY(V=174239,F=347801,chi=-23,float64_exact=True) OBJ(V=174239,F=347801,chi=-23,float64_exact=True) closed_tf(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
```

Bốn mặt suy biến của `real_lower` chặn xuất mặc định, sau đó chạy lưu thô. `real_upper` được xuất mặc định dù có 118 cặp tự giao ban đầu. [Script](../../scripts/slicer_mesh_io_formats_check.py#L138) bật SI khi kiểm nguồn và xuất STL, tắt khi xuất PLY/OBJ và nhập lại cả ba. `exact=True` kiểm mảng tọa độ và mặt. `vol=24000.000` là số in cố định cho hộp đối chứng 40×30×20 mm tại tâm IOS, có kiểm sai số dưới 0,25 mm³. Tôi chạy thêm PythonSlicer, đối chiếu từng góc và tập cặp tự giao nguồn với STL đã đọc lại, tách riêng số cặp mất và phát sinh. Không gặp cặp mới trên hai ca này.

```text
slicer pairs [(0, 1)] [(2, 3)] passed True
real_lower pairs raw 26 STL 22 lost 4 gained 0
real_upper pairs raw 118 STL 118 lost 0 gained 0
```

Dòng đầu là bốn tam giác nghiêng tổng hợp kiểm lại trong cùng runtime. Lệnh `PythonSlicer scripts/slicer_chairside_check.py` trả 1 trước khi mở ca. [Script cần module đã nạp](../../scripts/slicer_chairside_check.py#L130) và báo `AttributeError: module 'modules' has no attribute 'implantvn'`, tiếp theo là lỗi thiếu `slicer.util` khi thoát. Chạy đúng script trong ứng dụng Slicer 5.8.1 Qt/MRML trả 0. Hai ca giữ 6 lần bấm ở luồng bốn trang, 7 lần ở demo chín bước và chặn bước 2 trong chế độ kiểm định. Thời gian là của script gồm cả tính toán trên máy đang chia sẻ.

```text
[V2-UX] Slicer 5.8.1, width=350
[V2-UX] real_lower four PASS overlay=61.97s preview=113.49s drag=1 clicks=6 changes=[2, 3, 4] elapsed=161.88s
[V2-UX] real_lower nine-demo PASS overlay=72.17s preview=128.73s drag=1 clicks=7 changes=[4, 7, 9] elapsed=174.30s
[V2-UX] real_lower audit BLOCKED S2 requires S1 review clicks=2 changes=[] elapsed=28.40s
[V2-UX] real_upper four PASS overlay=36.88s preview=72.00s drag=1 clicks=6 changes=[2, 3, 4] elapsed=112.17s
[V2-UX] real_upper nine-demo PASS overlay=36.80s preview=73.59s drag=1 clicks=7 changes=[4, 7, 9] elapsed=114.93s
[V2-UX] real_upper audit BLOCKED S2 requires S1 review clicks=2 changes=[] elapsed=10.80s
[V2-UX] scene close PASS
```

## Nguồn đối chiếu trực tiếp

**BSR_READ** · D08 trong `/Users/dinhphuhuy/Desktop/implant/parity_audit/ALGORITHM_TRANSFER_MATRIX.csv` và `/Users/dinhphuhuy/Desktop/blue/x/kb/K9_prosthetic_mesh_dossier.md` §E6 mô tả đếm mặt theo cạnh. Trong kho BlueSkyResearch đã kiểm các nguồn sau.

- Truy vấn chỉ đọc `x/tech/functions.sqlite` xác nhận `BSP_CAD.dll_0A36E0CD3BAC` tại `0x18003dbd0` gọi `0x180174510`, tại `0x18003b490` gọi `0x180171850` có thao tác ghi, `0x1805283f0` có thông báo non-manifold. `BlueSkyPlan.exe_7427C8405226` có dấu vết cả ba đuôi tại `0x1403266e0`, OBJ/PLY tại `0x140328990`, STL tại `0x14020a5e0`. Chưa chứng minh BSR xuất đủ ba đuôi hoặc kiểm lại SI sau ghi.
- Đối chiếu `x/tools/output/inventory/binaries.csv`, `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt:860` về lỗi ghi STL với ký tự không hỗ trợ và `BlueSkyPlan4_wizard.xml:185,209,215` cùng thư mục. Đọc trực tiếp `01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml` xác nhận bước mở STL. Không dùng các tài liệu này để đặt dung sai.

**OSS_READ** · Quét 13 kho dưới `/Users/dinhphuhuy/Desktop/implant/opensource/`. Đọc `DentCraft/crates/dentcraft-io/src/{obj,stl,ply}.rs`, `DentCraft/crates/dentcraft-mesh/src/topology.rs` về chỉ số âm, chia quạt, float32, endian và cạnh biên. `dentistry-implant-planner/worker/meshes.py:161` và `Dental-CBCT-Viewer/src/core/guideExport.ts:38` ghi STL float32. `CrownBench/utils.py:184` đọc lưới thô, `CrownFusion/create_omages_dataset.py:63` chuẩn hóa hình học để học. Đối chiếu `SlicerAutomatedDentalTools/ADT/ADTLib/io/surface.py:192`, `Slicer-FSP/Modules/RegisterModule/RegisterModule.py:414`, `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:563` và `mouthtwin/src/store/useMouthTwin.ts:96` về ghi, lựa chọn nguồn và xóa trạng thái. Mã kiểm thêm ở `Dental-Segment/code/nnUNetTrainer_noMirror.py`, `DENTEX/DentexChallenge-AlgorithmPhases-Evaluation-Docker/evaluation.py`, `HierarchicalDet/demo.py`, `ToothSeg/toothseg/evaluation/evaluate_instances.py` xử lý ảnh hoặc đánh giá, không làm chuẩn kiểm khứ hồi lưới.

**BSR_VS_OSS** · Giữ cắt tai cho đa giác phẳng lõm, chuyển hệ qua `ivn.frames`, kiểm lại hình học tại đích và đối chiếu góc float32. Chia quạt từ đỉnh đầu của DentCraft không bảo toàn chữ U chung. Đếm số mặt mỗi cạnh hoặc chỉ xác nhận có tệp cũng không phát hiện được cặp giao thay thế hay vỏ đảo hướng. Không thay mã nguồn, ngưỡng hoặc hợp đồng kiểm thử trong đợt tái kiểm này.

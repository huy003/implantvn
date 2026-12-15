VERDICT: FAIL

# AUDIT-V246R2 · V2-46 · BSP-M8-01 · STL / PLY / OBJ và QC

**Đề nghị giữ ngoài main.** Trên cả Slicer 5.8.1 và PythonSlicer 3.9.10, nhập tên tệp quá dài để lại kết luận CAD cũ và cho phép ghi đè tệp 12 mặt bằng lưới 347.801 mặt của `real_upper`. Hai lập phương rời nhau có một vỏ đảo vẫn qua xuất chặt ở cả ba định dạng khi hộp bao lồng nhau. API xuất STL cũng có thể công bố cặp tự giao mới dù đã phát hiện. Ba tệp pytest và script chính trên hai bundle đều qua.

Codex kiểm chéo độc lập bản vá Neon Extra `e0d4f7b053d5500d8d8ed4ef686544297b5ea62d..1aea85d1b88517ffefc74786ac9868eb1e141942` trên `team/AUDIT-V246R2`, 16/12/2026. Dùng [báo cáo vòng trước](AUDIT_V246R.md) làm mốc. Chỉ tái kiểm sâu bốn P1 và hai P2 được giao.

| Mục | Phản ví dụ gốc ở chế độ mặc định | Kết quả kiểm thêm |
|---|---|---|
| P1-2 | Tệp thiếu và tệp hỏng bị chặn, xóa cache và đường xuất. Đổi ca chưa refresh, đóng ca và dispose đều chặn callback. | **Còn lỗi** khi hệ tệp ném `OSError` và khi chọn lại nguồn không Qt |
| P1-3 | Chặn hoán đổi cặp và STL chặt tắt SI. Lưu thô ghi rõ chưa kiểm. | **Còn lỗi** ở hai tùy chọn API xuất chặt |
| P1-4 | Chặn liên kết tương đối ở cả hai Python và tiền kiểm đủ ba đích | **Đạt** trong phạm vi tệp tĩnh |
| P1-5 | Bốn lỗi SI được giao đều xóa QC. Hai lập phương đặt như vòng trước bị chặn, vỏ lồng chưa xác định. | **Còn lỗi với hai vỏ rời có hộp bao lồng nhau**, và khi tiêm kết quả SI mâu thuẫn |
| P2-2 | Không lộ tên thiếu có khoảng trắng hoặc `SYNTH_MARK_246.obj` trong lỗi, bảng, tóm tắt | Nhãn giả khớp mẫu nội bộ còn lọt |
| P2-3 | Chặn chuỗi và `Path` chứa dấu gạch chéo ngược trên POSIX | `PurePosixPath` còn lọt |

## P0 và phạm vi Git

Không phát hiện P0 trong diff. `git diff e0d4f7b..1aea85d` có 7 tệp, +929/−162, gồm `ivn/mesh_io.py`, `ivn/mesh_qc.py`, hai tệp Slicer `mesh_io_step.py`, `mesh_io_panel.py`, script kiểm định dạng, unit test V2-46 và thư DONE. Không đổi G1–G3, không tự duyệt. `git diff --check` và `git diff --quiet` giới hạn ở `config/`, `tests/contracts/`, `ivn/geom/`, `ivn/frames.py`, `ivn/review.py`, `ivn/safety_link.py`, `ivn/canal.py`, `ivn/guide.py`, `ivn/guide_body.py` đều trả 0 cho cả diff trên và `112f7aa..1aea85d`.

`git merge-tree --write-tree main HEAD` trước commit báo cáo trả 0 với `main=689631e91a8dcf232310d9085dc46948ed6f01b7`, cây `b9ca9f55e94870b82f70cc6ecd046cf03b1ce060`. Diff từ gốc chung `112f7aa` đến HEAD và từ main đến cây này có cùng `git patch-id --stable` là `a444a4c176bde8e5fc871d911ec584474f5d6579`. Chỉ kiểm Git trên cây kết hợp. Mọi lượt chạy dưới đây dùng mã `1aea85d` trong worktree.

## P1-2 · Nhập lỗi và nguồn xuất

**Lỗi hệ tệp có thể làm ghi nhầm lưới.** Trong thư mục tạm, chọn index 0 hoặc 1, nhập A.obj là lập phương 20 mm, xuất A.ply 12 mặt thành công. Nhập tên gồm 256 chữ `a` rồi `.obj`. Trên PythonSlicer, [kiểm tồn tại](../../ivn/mesh_io.py#L127) ném `OSError: [Errno 63]` trước [khối bắt lỗi đọc](../../ivn/mesh_io.py#L1069). [Bước nhập](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L933) chỉ bắt `MeshIOError`. [Slot](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L519) bỏ lọt `OSError` nên không gọi hàm dọn. Còn cả ba kết quả panel và `step.last_export`. Nếu giữ nguồn A thì ghi lại cùng byte. Để kiểm nhánh bundle, chọn lại index 1 **trước** lần nhập tên dài thứ hai, giữ đường xuất cũ và gọi xuất ngay sau lỗi. Không đổi lựa chọn hay đường dẫn giữa lỗi và lần xuất này. So sánh toàn bộ đỉnh và mặt đọc lại với bundle cùng ca.

```text
[R2] upper 0 long cached 4 rows 23 pathIn/Out True True enabled True nodes 0 staleCAD True lastError False
[R2] upper 1 import errno 63
[R2] upper 1 long cached 4 rows 23 pathIn/Out True True enabled True nodes 0 staleCAD True lastError False
[R2] upper 1 retry calls 1 sameBytes True
[R2] upper 1 before 12 after 347801 intact False exactBundle True
[R2] upper 1 graphUnchanged True
```

Đây là phép thử PythonSlicer với bộ chọn mô phỏng trên bundle mẫu. Thử thêm với hai nguồn tổng hợp hợp lệ, ghi tệp đối chứng bằng đối số đỉnh và mặt tường minh trong khi nguồn vẫn là bundle. PythonSlicer ghi đè ở cả hai index. Python 3.14.6 chặn và giữ nguyên cả hai. Đường **xuất** quá dài cũng làm [kiểm liên kết](../../ivn/mesh_io.py#L141) ném lỗi ở 3.9.10.

```text
explicit prior 0 long errno 63 enabled True published True intact False exactBundle True
explicit prior 1 long errno 63 enabled True published True intact False exactBundle True
long export errno 63
long output rows 23 staleCAD True lastError None
```

**Kiểm độc lập bằng nút Qt thật.** Trên Slicer 5.8.1, tạo `MeshIOPanel` có widget cha với `ShellSession` nạp `real_upper`. Bấm nút nhập và xuất PLY trên panel, giữ QC chặt và SI. Sau lần nhập tên dài đầu tiên, node A còn được chọn, bấm xuất ghi lại A. Ở index 1, bỏ chọn node MRML **trước** khi nhập lại tên dài để bộ chọn trỏ vào bundle. Bấm xuất ngay sau lỗi, tệp 12 mặt bị thay bởi đúng lưới 347.801 mặt. Không có chuyển ca trong phép ghi này.

Có ba traceback qua [nút nhập](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L175) tới `pathlib.stat` với `OSError: [Errno 63]`. Script riêng in đến `DONE` và thoát **1**. Đây là lượt tái hiện lỗi, tách riêng khỏi script chính thoát 0. Các dòng dưới trích theo thứ tự chạy, bỏ phần ngăn xếp. `cached` đếm kết quả còn lại trong ba trường panel và hai trường step. Ở index 1, phép thử SI xen giữa đã xóa kết quả xuất, nên còn hai trường và 21 dòng ở lần nhập tên dài đầu. Các bộ ba cuối là chặn nhập, xuất theo nguồn và xuất bằng mảng tường minh khi đổi ca chưa refresh, đóng ca và ngay sau dispose. Đếm lời gọi IO qua hai hàm của step.

```text
[R2] version 5.8.1 ivn /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V246R2/ivn/__init__.py
[R2] upper 0 missing cached 0 rows 0 pathIn/Out True False enabled False nodes 0 staleCAD False leakedStatus False error True
[R2] upper 0 normal blocked True intact True
[R2] upper 0 long cached 4 rows 23 pathIn/Out True True enabled True nodes 1 staleCAD True lastError False
[R2] upper 0 retry calls 1 sameBytes True
[R2] upper 0 graphUnchanged True
[R2] upper 0 switch/closed/disposed [True, True, True] [True, True, True] [True, True, True] io 0 0
[R2] upper 1 missing cached 0 rows 0 pathIn/Out True False enabled False nodes 0 staleCAD False leakedStatus False error True
[R2] upper 1 normal blocked True intact True
[R2] renamed marker False
[R2] Qt SI ValueError rows 0 stale False staleStatus False error True
[R2] Qt SI TypeError rows 0 stale False staleStatus False error True
[R2] Qt SI RuntimeError rows 0 stale False staleStatus False error True
[R2] Qt SI None0 rows 0 stale False staleStatus False error True
[R2] upper 1 long cached 2 rows 21 pathIn/Out True True enabled True nodes 1 staleCAD True lastError False
[R2] upper 1 retry calls 1 sameBytes True
[R2] upper 1 bundle selected before long cached 4 rows 23 pathIn/Out True True enabled True nodes 1 staleCAD True
[R2] upper 1 before 12 after 347801 intact False exactBundle True
[R2] upper 1 graphUnchanged True
[R2] upper 1 switch/closed/disposed [True, True, True] [True, True, True] [True, True, True] io 0 0
[R2] DONE
```

**Chọn lại sai nguồn khi không có Qt.** Sau nhập thiếu, xuất ngay bị chặn. Sau đó gọi [select_bundle_mesh(1)](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L278) trên panel không có combo. Hàm bỏ chỉ số và mở khóa. [Bộ chọn](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L425) trả lưới 0. Với hai lập phương cạnh 30 và 40 mm ở hai vị trí khác nhau, cả hai runtime cho cùng kết quả khi truyền lại đường đích tường minh. Mỗi dòng bắt đầu với phiên mới và tệp đối chứng mới.

```text
noQt reselection 0 published True bundleMatch [0] oldIntact False
noQt reselection 1 published True bundleMatch [0] oldIntact False
noQt reselection 2 published True bundleMatch [0] oldIntact False
noQt reselection -1 published True bundleMatch [0] oldIntact False
```

**Đối chứng đã qua.** Tên thiếu `file SYNTH_MARK_246 missing.obj` và OBJ có một đỉnh nhưng mặt tham chiếu ba đỉnh đều làm trống `last_import`, `last_export`, `last_qc`, hai cache step, bảng và đường xuất ở index 0/1. Ô nhập còn tên vừa nhập. Nút xuất bị khóa, gọi lại với đường đích cũ giữ nguyên byte. Gọi trực tiếp `MeshIOStep.import_mesh` chỉ xóa `step.last_import`, còn `step.last_export`. Khi đổi bundle chưa refresh, đóng ca hoặc dispose, thử hai thứ tự nhập trước / xuất trước, mỗi thứ tự lặp hai lần bốn thao tác nhập, xuất ngầm, xuất với mảng tường minh và xem QC. Mỗi runtime chặn 48/48, không vào hàm đọc/ghi. Sau refresh hợp lệ nhập được lại.

**Để ngăn ghi nhầm**, cần bắt lỗi hệ tệp ngay từ bước kiểm đường dẫn. Dọn cả hai ô đường dẫn, nguồn và QC khi nhập lỗi. Lưu chỉ số bundle độc lập với Qt và chỉ mở khóa sau khi kiểm chỉ số hợp lệ.

## P1-3 · Tập cặp tự giao và STL chặt

**Mặc định đã chặn đúng.** Dựng lại bốn tam giác A, B, A′, B′ đúng tọa độ vòng trước. B và B′ chiếu trọn vào A và A′. Dấu hỗn hợp của `d=z−100−x` chứng minh giao xuyên. Đọc lại STL đối chứng ghi bằng `write_mesh` và kiểm từng góc theo float32, thứ tự mặt, tập cặp qua `self_intersections(check_patch=True, return_pairs=True)`. Cả 24 hoán vị thứ tự mặt bị chặn ở mỗi runtime, tệp cũ giữ nguyên.

```text
source B/B' 1e6*d [[-1.79999999, 4.0, 4.0], [1.3, 7.50000001, 7.50000001]]
float32 B/B' 1e6*d [[1.43051147, 1.90734863, 1.43051147], [-1.43051147, 5.7220459, 6.19888306]]
swap [(0, 1)] -> [(2, 3)] delta 0 gained ((2, 3),) lost ((0, 1),) passed False
strict=True verify True blocked True intact True temps 0 error Kiểm chứng roundtrip .STL thất bại: Định dạng .STL phát sinh 1 cặp tự giao mới (gained=[(2, 3)], lost=1, tổng 1->1)
swap face permutations blocked+intact 24 / 24
swap UI blocked True intact True
strict noSI UI blocked True intact True err CHẶN XUẤT (FAIL-CLOSED): Xuất STL ở chế độ QC chặt (strict=True) bắt buộc bật kiểm tra tự giao (check_self_intersections=True).
raw noSI 0 -> 11 CAD False checked False geometry False row CHƯA KIỂM TỰ GIAO (si=None) · Δarea=0.00e+00 mm²
```

Hai dòng cuối dùng lập phương cạnh 20 mm ở (50,0,0) và (70.000002,3,4). Đếm lại độc lập có 11 cặp mới khi lưu thô. [Dòng QC khứ hồi](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L634) hiển thị đúng. API chặn `strict=True, check_self_intersections=False` với cả hai giá trị `verify_roundtrip`.

**Hai tùy chọn API còn cho ghi.** Giữ `strict=True, check_self_intersections=True`. Với cùng bốn tam giác, [điều kiện công bố](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L1045) bỏ qua kết quả âm khi truyền `verify_roundtrip=False`. Tùy chọn này đã có ở vòng trước. Lượt khác giữ `verify_roundtrip=True` nhưng đặt `self_intersection_check_patch=False`. Dùng tam giác ngoài có đỉnh (0,0), (20,0), (0,20) ở z=100 mm và tam giác trong (4,3), (10,3), (4,8) ở z=100.000001 mm. Sau ép float32 hai mặt đồng phẳng và chồng 15 mm². [Backend](../../ivn/mesh_selfint.py#L464) chỉ tính chồng đồng phẳng khi bật `check_patch`. [Bước so sánh](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L544) vẫn đánh dấu đã kiểm và đạt.

```text
strict=True verify False blocked False intact False temps 0 eq+published (False, [(2, 3)])
coplanar strict patch True blocked True before [] published None eqPassed None checked None
coplanar strict patch False blocked False before [] published [(0, 1)] eqPassed True checked True
```

[Panel](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L608) luôn yêu cầu kiểm khứ hồi và dùng mặc định kiểm chồng đồng phẳng. Nên ràng buộc cả hai điều kiện tại API STL chặt trước khi công bố.

## P1-4 · Đường dẫn liên kết

Trong thư mục tạm, tạo liên kết tương đối `rel_symlink → real` rồi ghi `rel_symlink/out.stl`, `.ply`, `.obj`. Hai runtime × hai API × hai dạng `str` và `Path` × ba đuôi, chặn 24/24 đúng lỗi liên kết, không có tệp trong thư mục thật. Đối chứng tên tiếng Việt ghi và đọc lại đủ 12 mặt. [Tiền kiểm compare_formats](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L1155) với đích thứ hai là liên kết tới tệp đánh dấu cho 0 lần gọi `export_mesh` ở cả bốn lượt. Tệp đánh dấu và STL cũ nguyên vẹn.

```text
writer Path linkBlocked winBlocked validOK [3, 3, 3] leaks 0
step Path linkBlocked winBlocked validOK [3, 3, 3] leaks 0
compare previous False blocked True calls 0 new 0 intact True error Tiền kiểm đường dẫn đích (.ply) thất bại: Từ chối đường dẫn hoặc thư mục cha là symbolic link.
compare previous True blocked True calls 0 new 0 intact True error Tiền kiểm đường dẫn đích (.ply) thất bại: Từ chối đường dẫn hoặc thư mục cha là symbolic link.
```

Chưa thử thay liên kết đồng thời hoặc ngắt giữa lúc ghi. Tính nguyên tử áp dụng cho từng tệp.

## P1-5 · Lỗi SI và hướng từng vỏ

**Hai lập phương rời vẫn qua xuất chặt khi đổi tư thế.** Kết quả dưới đây dùng panel mặc định, không tiêm lỗi. Hai runtime đều ghi đè ba tệp đích dù khối nhỏ đảo hướng và nằm bên ngoài. Sau một phép quay cứng toàn bộ cụm, cả ba lượt đều bị chặn. CAD vẫn False ở cả hai tư thế.

1. Tạo lập phương cạnh 20 mm tâm O, hướng ngoài. Quay bằng ma trận `R = (2/3) J − I` với J là ma trận 3×3 toàn số 1. Hộp bao theo trục của khối đã quay là [−50/3, 50/3]³.
2. Thêm lập phương cạnh 10 mm song song các trục, góc nhỏ nhất (−16.5, 6.5, 6.5), đảo hướng cả 12 mặt. Hộp bao nằm trọn trong hộp của khối lớn. Tuy nhiên, chiếu lên pháp tuyến đơn vị `n = (−1,2,2)/3` cho cực đại khối lớn 10 và cực tiểu khối nhỏ 65/6 mm. Khoảng tách theo n bằng 5/6 mm, đủ chứng minh hai khối rời.
3. Xuất từng đuôi rồi áp dụng R cho cả cụm qua `ivn.frames` và xuất lại. [Kiểm bao chứa theo trục](../../ivn/mesh_qc.py#L200) chỉ tìm ứng viên lồng nhau. [Chốt strict](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L898) cho qua trạng thái chưa xác định. Nên kiểm quan hệ chứa trên vỏ kín sau bước lọc hộp bao, hoặc chặn xuất chặt khi còn vỏ âm chưa phân giải. Vẫn có thể cho lưu thô kèm cảnh báo.

```text
support 10.0 10.833333333333332 gap 0.8333333333333321
native vol [7999.999999999999, -1000.0] total 6999.999999999997 SI 0 status NESTED_OR_UNDETERMINED cad False
native .stl strict True blocked False intact False RT True orientation NESTED_OR_UNDETERMINED error None
native .ply strict True blocked False intact False RT True orientation NESTED_OR_UNDETERMINED error None
native .obj strict True blocked False intact False RT True orientation NESTED_OR_UNDETERMINED error None
rigid vol [7999.999999999995, -1000.0000000000001] total 6999.999999999994 SI 0 status MIXED_COMPONENT_ORIENTATION cad False
rigid .stl strict True blocked True intact True RT None orientation None error CHẶN XUẤT (FAIL-CLOSED): Từ chối fail-closed: hướng mặt vỏ kín không hợp lệ (MIXED_COMPONENT_ORIENTATION; số vỏ bị đảo: 1).
```

Đoạn trên trích PythonSlicer. Tái hiện thêm trên hai runtime với tứ diện đỉnh O, (40,0,0), (0,40,0), (0,0,30) và lập phương đảo cạnh 10 ở (25,25,15). Các cực trị tách theo `3x+3y+4z` là 120 và 210. Cùng kết quả ghi cả ba rồi chặn cả ba khi quay trục z theo pháp tuyến mặt xiên.

Sau **mỗi** lần có CAD đạt, tiêm lỗi vào `ivn.mesh_selfint.self_intersections` ở bốn vị trí độc lập. Với lỗi đọc lại STL, lần đo nguồn trả 0 và mảng rỗng (0,2) trên lập phương hợp lệ, lần thứ hai mới phát lỗi. Mỗi runtime qua 16/16, có thông báo lỗi, không còn kết luận CAD, bảng hay kết quả xuất cũ, giữ nguyên tệp. Mỗi dòng ghi bốn phép kiểm riêng.

```text
fault ValueError inspect/export/import/reload clean [True, True, True, True] rows 0 staleCAD False
fault TypeError inspect/export/import/reload clean [True, True, True, True] rows 0 staleCAD False
fault RuntimeError inspect/export/import/reload clean [True, True, True, True] rows 0 staleCAD False
fault None0 inspect/export/import/reload clean [True, True, True, True] rows 0 staleCAD False
```

**Giới hạn khi tiêm lỗi ngoài bốn mẫu.** [Chuẩn hóa kết quả](../../ivn/mesh_qc.py#L276) không so số cặp với tập chỉ số. Trả `(0,0,[[0,1]])` trên lập phương cho CAD đạt. Trả `(1,0,empty((0,2),int))` ở cả hai lần đo trên phản ví dụ hoán đổi khiến panel mặc định ghi STL và báo đạt. Hai ngoại lệ bổ sung thoát khỏi slot QC. Đây là lỗi tiêm có kiểm soát. Chưa thấy backend thật trả dữ liệu mâu thuẫn trên hai bundle. Cần xác nhận số lượng, kiểu và miền chỉ số từng cặp trước khi dùng, dọn QC cả khi đo thất bại ngoài nhóm ngoại lệ đang liệt kê.

```text
inconsistent count 0 pairs [[0, 1]] cad True
incomplete swap published True checked True RT ĐẠT · Δarea=7.73e-06 mm² · gained=0 · lost=0
extra fault OSError escaped OSError rows 23 staleCAD True
extra fault OverflowError escaped OverflowError rows 23 staleCAD True
```

**GENERALIZATION.** Lập phương ngoài cạnh 20 mm ở gốc. Khối nhỏ cạnh 10 mm ở (30,0,0) nếu rời, (5,5,5) nếu lồng. Mỗi hàng đo SI=0. [Hàm phân loại](../../ivn/mesh_qc.py#L160) dùng thể tích thành phần và bao chứa hộp theo trục. Quan hệ chứa hình học chính xác chưa được chứng minh.

| Cấu hình | V giải tích (mm³) | V đo (mm³) | Hướng đo | CAD | Xuất chặt STL / PLY / OBJ |
|---|---:|---:|---|---|---|
| Rời, đảo vỏ nhỏ | 8000 − 1000 | 7000.0 | MIXED_COMPONENT_ORIENTATION | False | Chặn cả ba |
| Lồng, đảo vỏ nhỏ | 8000 − 1000 | 7000.0 | NESTED_OR_UNDETERMINED | False | Ghi cả ba |
| Lồng, cùng hướng | 8000 + 1000 | 9000.0 | NESTED_OR_UNDETERMINED | False | Ghi cả ba |
| Rời, cùng hướng | 8000 + 1000 | 9000.0 | POSITIVE_OUTWARD | True | Ghi cả ba |

Seed 24602, 15 tư thế SE(3) với tịnh tiến mỗi trục trong [−100,100] mm, `frames.assert_rigid`, `frames.apply` và hoán vị mặt cho hai cấu hình đảo vỏ nhỏ. Kiểm từng thể tích trong 10⁻⁹ mm³, nhãn hướng và CAD.

```text
mixed vol 7000.0 [8000.0, -1000.0] si 0 MIXED_COMPONENT_ORIENTATION cad False strictBlocked [True, True, True]
nested- vol 7000.0 [8000.0, -1000.0] si 0 NESTED_OR_UNDETERMINED cad False strictBlocked [False, False, False]
random pose+face order orientation/CAD/vol 30 / 30
```

## P2 · Tên và đường dẫn

**P2-2.** Ba đuôi đều ẩn marker trong lỗi thiếu tên có khoảng trắng. Với `source_name="SYNTH_MARK_246.obj"`, cả tóm tắt nguồn và đích, bảng và nội dung tệp đều sạch. [Biểu thức nhãn](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L47) vẫn cho truyền tên tùy ý khớp tiền tố nội bộ. Nên sinh mã từ nguồn tin cậy. Chỉ dùng marker tổng hợp trong thử nghiệm cục bộ.

```text
.obj missing error CHẶN NHẬP (FAIL-CLOSED): Không nạp được tệp lưới (.obj): Không tìm thấy tệp lưới đã chọn.
.obj source marker summary False qc False payload False
SYNTH_MARK_246.obj summary False rows False
ImplantVN_SYNTH_MARK_246 summary True rows True
ImportedMesh_SYNTH_MARK_246 summary True rows True
```

**P2-3.** `Path(r"C:\Windows\out.stl")` bị chặn trên macOS, cả chuỗi và `Path` đều chặn đủ ba đuôi. [Nhánh PurePath](../../ivn/mesh_io.py#L183) bỏ qua kiểm tra sau chuyển đổi. Dùng `PurePosixPath` có cùng dấu gạch chéo ngược, thêm hậu tố phân biệt hai API và thử cả ba đuôi. Chỉ STL trực tiếp chặn do [kiểm đường dẫn lần nữa](../../ivn/mesh_io.py#L1141). Nên kiểm trên đường dẫn POSIX sau chuẩn hóa ở mọi nhánh.

```text
PurePosixPath direct (ext,blocked,literal) [('.stl', True, False), ('.ply', False, True), ('.obj', False, True)]
PurePosixPath step (ext,blocked,literal) [('.stl', False, True), ('.ply', False, True), ('.obj', False, True)]
```

## Lệnh kiểm và mức xác minh

Dùng `resource_guard.py --kind python --wait` cho pytest, PythonSlicer và các probe Python, `--kind slicer --wait` cho GUI. Sandbox chặn `top` lần đầu, chạy lại với quyền đo tải máy. `PYTHONPATH="$PWD" LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, một luồng cho OpenBLAS, OMP, MKL, vecLib, NumExpr, VTK và ITK. `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Dùng `.venv` của repo gốc. Các probe độc lập dùng thư mục tạm, không lấy hàm dựng lưới từ pytest.

```text
runtime 3.14.6 ivn /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V246R2/ivn/__init__.py
runtime 3.9.10 ivn /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V246R2/ivn/__init__.py
python -m pytest -q -n 1 tests/test_v2_46_mesh_io_formats_ui.py slicer/ImplantVN/tests/test_slicer_shell.py slicer/ImplantVN/tests/test_v2_ux_chairside.py
63 passed in 2.13s
python scripts/check_portability.py ivn slicer scripts
OK: 0 portability violations found.
python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
Windows readiness: 258 files, 0 findings (advisory)
python scripts/check_wp_gate.py --repo "$PWD" --wp V2-46 --base 112f7aa
OK: WP V2-46 passed anti-shortcut & anti-overfit gate.
```

**REAL_CASES.** Chạy `scripts/slicer_mesh_io_formats_check.py` bằng PythonSlicer và một lượt Slicer 5.8.1. Cả hai trả 0. Lệnh GUI dùng `--no-splash --no-main-window --disable-settings --exit-after-startup --additional-module-paths "$PWD/slicer/ImplantVN" --python-script`. Log trích nguyên số đo, đã bỏ tên lưới gốc.

```text
[V2-46] mode=PythonSlicer ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V246R2/ivn/__init__.py
[V2-46] PythonSlicer real_lower PASS | raw_deg=4 si=26 STL(V=234445,F=466789,chi=-5,area=3114.185,si=22) PLY(V=234459,F=466789,chi=-5,exact=True) OBJ(V=234459,F=466789,chi=-5,exact=True) closed(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
[V2-46] PythonSlicer real_upper PASS | raw_deg=0 si=118 STL(V=174239,F=347801,chi=-23,area=4337.382,si=118) PLY(V=174239,F=347801,chi=-23,exact=True) OBJ(V=174239,F=347801,chi=-23,exact=True) closed(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
[V2-46] PythonSlicer AUDIT-V246R probes PASS | rel_parent_symlink=BLOCKED si_pair_swap=BLOCKED
[V2-46] mode=Slicer5.8 ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V246R2/ivn/__init__.py
[V2-46] Slicer5.8 real_lower PASS | raw_deg=4 si=26 STL(V=234445,F=466789,chi=-5,area=3114.185,si=22) PLY(V=234459,F=466789,chi=-5,float64_exact=True) OBJ(V=234459,F=466789,chi=-5,float64_exact=True) closed_tf(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
[V2-46] Slicer5.8 real_upper PASS | raw_deg=0 si=118 STL(V=174239,F=347801,chi=-23,area=4337.382,si=118) PLY(V=174239,F=347801,chi=-23,float64_exact=True) OBJ(V=174239,F=347801,chi=-23,float64_exact=True) closed_tf(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
```

Các probe tạm trên PythonSlicer có dòng `No module named 'logic'` lúc nạp. Kiểm riêng `__file__` của `ivn`, `ivn.mesh_io`, `ivn.mesh_qc`, `ImplantVNLib.logic.mesh_io_step` và `ImplantVNLib.ui.mesh_io_panel` đều đúng worktree, mã thoát 0. Chưa xác định nguồn dòng này.

Với `real_lower`, bốn mặt suy biến chặn chế độ chặt, sau đó script lưu thô. `real_upper` dùng chế độ chặt. [Script](../../scripts/slicer_mesh_io_formats_check.py#L138) đo SI nguồn và STL, tắt SI khi xuất PLY/OBJ và khi nhập lại cả ba. Hai định dạng sau kiểm chính xác đỉnh và mặt. `vol=24000.000` là hằng in cho hộp đối chứng 40×30×20 mm, có kiểm sai số dưới 0,25 mm³.

Chỉ kiểm kỹ thuật tại máy Mac với lưới tổng hợp và hai bundle mẫu. Không chạy toàn kho, không đo lại số lần bấm P1-1, chữ U P1-6 hoặc hiệu chuẩn đơn vị P2-1. Chưa chạy máy trạm Windows, chưa nghiệm thu lâm sàng.

## Nguồn kiểm trực tiếp

**BSR_READ.** D08 trong `/Users/dinhphuhuy/Desktop/implant/parity_audit/ALGORITHM_TRANSFER_MATRIX.csv`, mục BSR-MESH-REPAIR của tracker và `/Users/dinhphuhuy/Desktop/blue/x/kb/K9_prosthetic_mesh_dossier.md` §E6 về kiểm mặt theo cạnh. Trong kho BlueSkyResearch đã đọc ba tầng sau.

- `x/tech/functions.sqlite` ở chế độ chỉ đọc. `BSP_CAD.dll_0A36E0CD3BAC` có dấu vết STL tại `0x18003b490` gọi `0x180171850` và thông báo non-manifold ở `0x1805283f0`. Đối chiếu các chuỗi liên quan STL, PLY, OBJ trong `BlueSkyPlan.exe_7427C8405226` tại `0x1403266e0`, `0x140328990`, `0x14020a5e0`.
- `x/tools/output/inventory/binaries.csv`, `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt:860` về lỗi ghi STL khi gặp ký tự không hỗ trợ và `BlueSkyPlan4_wizard.xml:185,209,215` cùng thư mục về mở STL.
- `01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml` có quy trình Model STL. Các bằng chứng trên chưa xác nhận BSR kiểm tập cặp SI sau ghi hay xuất đủ ba đuôi.

**OSS_READ.** Dưới `/Users/dinhphuhuy/Desktop/implant/opensource/`, kiểm `DentCraft/crates/dentcraft-io/src/{obj,ply,stl}.rs` và `DentCraft/crates/dentcraft-mesh/src/topology.rs` về chỉ số, float32, endian và cạnh. `dentistry-implant-planner/worker/meshes.py:161` và `Dental-CBCT-Viewer/src/core/guideExport.ts:38` ghi STL float32. Đối chiếu chọn nguồn, xuất và xóa kết quả trong `SlicerAutomatedDentalTools/ADT/ADTLib/io/surface.py:192`, `Slicer-FSP/Modules/RegisterModule/RegisterModule.py:414`, `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:563`, `mouthtwin/src/store/useMouthTwin.ts:96`. Đọc cách nạp ở `CrownBench/utils.py:184` và `CrownFusion/create_omages_dataset.py:63`. Rà thêm `Dental-Segment/code/nnUNetTrainer_noMirror.py`, `DENTEX/DentexChallenge-AlgorithmPhases-Evaluation-Docker/evaluation.py`, `HierarchicalDet/demo.py`, `ToothSeg/toothseg/evaluation/evaluate_instances.py` để loại các luồng ảnh và đánh giá ngoài phạm vi kiểm khứ hồi.

**BSR_VS_OSS.** Dùng kiểm cạnh và kiểu mã hóa làm đối chứng. Cần đo lại tập cặp SI và phân giải từng thành phần vì số mặt trên cạnh, số byte và dấu thể tích tổng đều có thể giữ nguyên khi các phép thử trên thất bại. Không thay mã nguồn, dung sai hay hợp đồng kiểm thử.

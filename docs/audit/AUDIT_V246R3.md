VERDICT: FAIL

# AUDIT-V246R3 · V2-46 · Kiểm lại [năm mục vòng 2](AUDIT_V246R2.md)

**Đề nghị giữ ngoài main.** Không phát hiện P0 trong 7 tệp của `1cc8f99..34c2ff9` (+416/−82). P1-5 còn cho xuất vỏ đảo và có thể báo CAD đạt khi backend tự giao trả dữ liệu sai. P1-2 còn giữ kết quả cũ ở API trực tiếp. Các phản ví dụ tổng hợp dưới đây tái hiện trên cả Python 3.14.6 và PythonSlicer 3.9.10.

## P1-5 · Còn lỗi ở hướng vỏ và dữ liệu tự giao

**Đối chứng vòng 2 đã chặn.** Quay lập phương cạnh 20 mm tâm O bằng `R=(2/3)J−I` (J toàn 1), qua `frames.assert_rigid` và `frames.apply`. Đảo 12 mặt lập phương cạnh 10 mm có góc nhỏ nhất (−16,5 / 6,5 / 6,5) mm. Dọc (−1,2,2)/3, khoảng cách giải tích 5/6 mm, đo 0,8333333333 mm. Hộp bao lồng nhau nhưng hai khối rời. Thể tích từng vỏ dự kiến và đo được +8000, −1000 mm³, SI=0.

| Hình học | Hướng, số vỏ đảo | Kết quả xuất chặt STL / PLY / OBJ |
|---|---|---|
| Hai khối trên | NESTED_OR_UNDETERMINED, 1 | Chặn 3/3, giữ nguyên byte |
| Quay cả cụm thêm R | MIXED_COMPONENT_ORIENTATION, 1 | Chặn 3/3 |
| Chuyển khối nhỏ về tâm O | NESTED_OR_UNDETERMINED, 1 | Chặn 3/3 |
| Hai khối 20 mm rời cùng hướng | POSITIVE_OUTWARD, 0 | Ghi 3/3, CAD đạt |
| Hai khối ban đầu cộng một mặt hở rời | OPEN_UNVERIFIED, 0 | **Ghi đè 3/3**, khứ hồi đạt, CAD không đạt |

**Tái hiện không tiêm lỗi.** Nối thêm đúng một tam giác (50,0,0), (55,0,0), (50,5,0) vào cuối lưới đầu bảng. Dùng `MeshIOPanel.on_export_clicked` mặc định với từng tệp đích đã có. Đọc lại, bỏ mặt cuối và đo hai vỏ còn lại được +7999,99943 và −1000 mm³ ở STL, +8000 và −1000 ở PLY/OBJ. Lặp lại với một lập phương đảo cạnh 20 mm và mặt hở này cũng ghi đủ ba đuôi, còn −8000 mm³.

[Hàm xét hướng](../../ivn/mesh_qc.py#L173) trả sớm khi toàn lưới thiếu thể tích nên [chốt xuất](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L905) không thấy vỏ âm. Cần xét riêng từng thành phần kín kể cả khi có thành phần hở.

**Tái hiện có tiêm lỗi SI.** [Hàm kiểm kết quả](../../ivn/mesh_qc.py#L278) chỉ yêu cầu ít nhất ba phần tử, bỏ qua `res[1]`. Đặt `E=np.empty((0,2),np.int64)`. Với lập phương 12 mặt, thay `ivn.mesh_selfint.self_intersections` bằng hàm trả `(0,c,E)` với c lần lượt là `-1, None, False, 1.5, 67`, hoặc trả `(0,0,E,False)`. Cả sáu cho `strict_cad_ok=True`. [Trường thứ hai](../../ivn/mesh_selfint.py#L471) đếm ứng viên đồng phẳng, có thể lớn hơn số giao thật. Đối chứng trả `(0,6,E)`.

1. Dựng hai lập phương hướng ngoài cạnh 20 mm, góc nhỏ nhất (50,0,0) và (70.000002,3,4). Đánh số đáy 0..3 theo −−, +−, ++, −+ trong mặt xy, nắp 4..7 tương ứng. Dùng các đường chéo 02, 46, 05, 36, 07, 16. Lưới nguồn có 0 cặp SI. Sau ép float32, hai mặt ở x=70 chạm nhau. Panel mặc định chặn STL và giữ nguyên tệp.
2. Lặp lại với `unittest.mock.patch("ivn.mesh_selfint.self_intersections", side_effect=[kết_quả_nguồn_thật, (0,-1,E)])`. Chỉ kết quả đọc lại sai. Panel **ghi đè, khứ hồi đạt, CAD đạt, gained=()**. Bỏ patch rồi chạy `self_intersections(*load_mesh(path), check_patch=True, return_pairs=True)` trên tệp vừa ghi được **9 cặp**.
3. Trên cặp tam giác P1-3 bên dưới, tiêm `(1,0,[[False,1]])` ở nguồn, giữ kết quả thật ở đích. [NumPy ép kiểu](../../ivn/mesh_qc.py#L288) thành `[[0,1]]`, che đúng cặp mới. STL được ghi, khứ hồi đạt, CAD không đạt.

Cần kiểm đúng ba trường, hai số đếm nguyên không âm và chỉ số nguyên loại trừ bool trước ép kiểu. Không thấy backend thật trả các bộ sai trên hai ca mẫu.

**Phần đã đạt.** Chặn 14/14 bộ sai gồm thiếu trường, sai kiểu/shape, số âm, lệch số cặp, chỉ số −1 hoặc bằng số mặt, tự ghép, lặp cùng chiều và đảo chiều. Tiêm `OSError` và `OverflowError` lúc xem QC, nhập, xuất và đọc lại STL sau một lần đạt. Cả 8/8 xóa bảng và kết quả xuất, báo lỗi, giữ byte cũ.

## P1-2 · Panel chặn ghi nhầm sau nhập lỗi, API trực tiếp còn trạng thái cũ

- `os.stat` với 256 chữ a và đuôi tệp trả errno 63. `load_mesh` và `write_mesh` trả `MeshIOError` cho cả ba đuôi với `str`, `Path`, `PurePosixPath`. Python 3.14 báo thiếu tệp khi nhập, Python 3.9 giữ nguyên nhân errno 63.
- **Tái hiện trực tiếp.** Cùng một `MeshIOStep`, nhập A.obj là lập phương cạnh 20 mm, lưu `old=step.export_mesh(v,f,b)` ra PLY rồi gọi `step.import_mesh(long_obj)`. Ngay sau `MeshIOStepError`, `last_import is None` nhưng `step.last_export is old` và `old.reloaded.qc["strict_cad_ok"]` đều True. [Dòng 940](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L940) cần xóa cả hai kết quả. [Test hiện tại](../../tests/test_v2_46_mesh_io_formats_ui.py#L966) chỉ kiểm trường thứ hai sau một lỗi xuất khác.
- Panel với ô nhập, ô xuất, bảng và nút mô phỏng, chọn nguồn 0 hoặc 1 trước khi nhập tên dài. Cả năm trường kết quả, bảng và hai ô trống, khóa xuất. Thử lại không gọi hàm ghi, tệp 12 mặt nguyên vẹn. PythonSlicer cũng qua ở cả hai chỉ số trên mỗi bundle. Nếu chính đường **xuất** quá dài, bảng và kết quả xuất bị xóa nhưng cả hai ô vẫn có chữ và nút xuất vẫn bật khi nguồn còn hợp lệ.
- Có và không có combo mô phỏng, `select_bundle_mesh` chặn −1, 2, 101, True, False trên bundle hai lưới. Khi chọn lại 0 và 1, toàn bộ đỉnh khớp đúng nguồn, thể tích đo được 27000 và 64000 mm³, đúng với cạnh 30 và 40 mm.

## P1-3 · Đạt với backend bình thường

Trên lập phương hợp lệ, cả 7 tổ hợp tắt ít nhất một trong `check_self_intersections`, `verify_roundtrip`, `self_intersection_check_patch` đều bị chặn khi `strict=True`. Bật đủ thì ghi được. Với tam giác (0,0), (20,0), (0,20) ở z=100 và (4,3), (10,3), (4,8) ở z=100.000001 mm, ép float32 làm chồng 6×5/2 = 15 mm². Cả 8 tổ hợp giữ nguyên tệp, không sót thư mục tạm. Bật đủ báo đúng `gained=[(0,1)]`.

## P2-2 và P2-3

- **P2-2 còn lọt nhãn giả.** Đã ẩn marker vòng 2 trong 12/12 lượt kiểm tóm tắt, bảng và nội dung ba định dạng. Tuy nhiên, truyền `source_name="ImplantVN_ImportedMesh_PLY_000_ESTIMATED"` hoặc `"ImportedMesh_STL_１２３"` vào `inspect_mesh` vẫn hiện nguyên văn trong tóm tắt và bảng. [Bộ sinh](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L826) bắt đầu ở 001 và dùng số ASCII. [Regex](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L47) không xác minh nguồn sinh nhãn.
- **P2-3 đạt trên macOS.** Với `PurePosixPath` chứa dấu `\` ở tên, dạng ổ đĩa hoặc thư mục cha, cả 9 đường dẫn đều bị chặn ở hai giá trị `require_supported_ext`, `write_mesh` và `export_mesh`. Không tạo tệp.

## Bằng chứng chạy ngày 16/12/2026

- Dùng `resource_guard.py --kind python --wait`, UTF-8, giới hạn một luồng, VTK Sequential. Cả hai runtime nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V246R3/ivn/__init__.py`. PythonSlicer in thêm `No module named 'logic'` rồi thoát 0. Đã kiểm đường dẫn thực của cả hai module Slicer và các module QC trong probe.
- `python -m pytest -q -p no:cacheprovider` trên `test_v2_46_mesh_io_formats_ui.py`, `test_slicer_shell.py`, `test_v2_ux_chairside.py`, `test_mesh_io.py`, `test_wp01b_mesh_qc.py` → `75 passed in 1.57s`.
- `PythonSlicer scripts/slicer_mesh_io_formats_check.py` qua cả hai ca. `real_lower` có 4 mặt suy biến, chặn chặt rồi lưu thô, STL 466789 mặt, SI 26→22. `real_upper` lưu chặt, STL 347801 mặt, SI 118→118. Cả hai PLY/OBJ khớp đỉnh và mặt, SI tắt ở hai đuôi này, ReviewGraph không đổi.
- `check_portability.py ivn slicer scripts` báo 0 lỗi. `check_windows_readiness.py` báo 0 phát hiện trên 258 tệp. `check_wp_gate.py --repo "$PWD" --wp V2-46 --base main` trả OK.
- `git diff --check 1cc8f99..34c2ff9` sạch. Trước commit báo cáo, `git merge-tree --write-tree main HEAD` với main `d714fa6` trả 0, cây `a41d2f7652db0e7f903b29ef6d7bc0c21aabc572`. Chạy kiểm thử trên `34c2ff9`. Không mở GUI, không chạy toàn kho, chưa kiểm máy Windows hay nghiệm thu lâm sàng.
- Đối chiếu D08, BSR `x/kb/K9_prosthetic_mesh_dossier.md`, `x/tech/functions.sqlite` (BSP_CAD 0x18003b490, 0x180171850, 0x1805283f0), `x/tools/output/inventory/binaries.csv`, `01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml`. Kiểm cách mã hóa float32 ở `DentCraft/crates/dentcraft-io/src/stl.rs`, `dentistry-implant-planner/worker/meshes.py` và `Dental-CBCT-Viewer/src/core/guideExport.ts`. Đo lại SI trên tệp đã ghi để kiểm tác động của làm tròn.

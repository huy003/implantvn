VERDICT: PASS

# AUDIT-V246R4 · V2-46 · 16/12/2026

**0 P0, 0 P1 còn mở** trong bốn mục của [vòng 3](AUDIT_V246R3.md). Đã xem 5 tệp của `7c975b5..e07bb4a` (+353/−57). Chạy tại `e07bb4a`. Các phép thử độc lập dưới đây tự dựng lưới và cho cùng kết luận trên Python 3.14.6 và PythonSlicer 3.9.10.

## P1-5a · Phát hiện vỏ đảo dù lưới có phần hở

Lặp lại phép quay `R = (2/3)J − I` của vòng 3 qua `frames.assert_rigid` và `frames.apply`. Khe giữa hai khối theo trục (−1,2,2)/3 dự kiến 5/6 mm, đo 0,8333333333 mm. Thêm tam giác rời (50,0,0), (55,0,0), (50,5,0) mm vào từng mẫu. Mỗi mẫu có 3 cạnh biên và 0 cặp tự giao.

| Thể tích giải tích từng vỏ (mm³) | QC nguồn đo (mm³) | Số vỏ đảo | Xuất chặt STL / PLY / OBJ | Đọc lại STL (mm³) |
|---|---|---|---|---|
| +8000, −1000 | +8000, −1000 | 1 | Chặn 3/3 | Lưu thô +7999,99943 và −1000 |
| −8000 | −8000 | 1 | Chặn 3/3 | Lưu thô −8000 |
| +8000 | +8000 | 0 | Ghi 3/3 | +8000 |

Hai mẫu đảo đều báo `OPEN_WITH_INVERTED_CLOSED_COMPONENT` và `n_inverted_components=1`. Với `strict=True`, cả panel và API giữ nguyên từng byte tệp có sẵn, không sót thư mục tạm. Với `strict=False`, lưu 6/6, có cảnh báo đảo hướng trong bảng và `strict_cad_ok=False`. Đo độc lập bằng tổng định thức chia 6 trên PLY/OBJ khớp giải tích trong 10⁻⁹ mm³. Đảo thứ tự thành phần và xáo mặt với seed 46 vẫn đếm đúng.

## P1-5b · Chặn dữ liệu tự giao sai

- Lập phương 12 mặt, `E=np.empty((0,2),np.int64)`. Tiêm vào `ivn.mesh_selfint.self_intersections` các bộ `(0,c,E)` với `c ∈ {-1, None, False, 1.5, 67}`, thêm `(0,0,E,False)` và `(1,0,[[False,1]])`. Cả 7/7 gây `MeshError`. Đối chứng `(0,6,E)` khớp backend thật, QC nguồn và STL đọc lại đều có `strict_cad_ok=True`.
- Tiêm riêng tại nguồn rồi riêng khi đọc lại STL. Panel chặn 14/14, xóa QC và kết quả xuất, giữ nguyên tệp. Hai khối cách nhau 0,000002 mm có 0→9 cặp sau ép float32. Tiêm `(0,-1,E)` chỉ khi đọc lại vẫn chặn. Với hai tam giác vòng 3 chồng 15 mm² sau ép kiểu, chỉ số `False` bị chặn ngay ở nguồn trước khi có thể che cặp (0,1).

## P1-2 · Xóa kết quả cũ sau lỗi

Sau khi nhập OBJ và xuất thành công, dùng tên 256 chữ a cộng từng đuôi STL/PLY/OBJ, xác nhận `os.stat` trả errno 63. Cả 3 lần `MeshIOStep.import_mesh` lỗi đều xóa `last_import`, `last_export`, `last_qc`. Sau một lượt xuất đạt, cả 3 lần `MeshIOPanel.on_export_clicked` lỗi đều xóa ô `export_path_edit` và đưa bảng mô phỏng cùng danh sách QC về 0 dòng. Cả panel và step đều xóa `last_export` và `last_qc`.

## P2-2 · Lọc nhãn chưa cấp

`ImplantVN_ImportedMesh_PLY_000_ESTIMATED`, `ImportedMesh_STL_１２３`, `ImportedMesh_STL_001` chưa cấp đều thành `Mesh_Internal` ở nguồn. Không lọt nguyên văn vào tóm tắt hay bảng khi kiểm trực tiếp 3/3 và khi xuất 9/9. Sau nhập STL thật, nhãn 001 được giữ trên chính step đã cấp, bị lọc ở step khác và sau `clear()`.

## Kiểm chứng kỹ thuật

- `resource_guard.py --kind python --wait`, UTF-8, một luồng, VTK Sequential. Sandbox chặn `top` lúc đầu nên chạy lại với quyền đo tải. Cả hai runtime nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V246R4/ivn/__init__.py`. PythonSlicer in `No module named 'logic'` khi khởi động, thoát 0. Đã xác nhận đường dẫn các module QC, step và panel trong worktree.
- `pytest -q -p no:cacheprovider` trên `test_v2_46_mesh_io_formats_ui.py`, `test_slicer_shell.py`, `test_v2_ux_chairside.py`, `test_mesh_io.py`, `test_wp01b_mesh_qc.py` → `79 passed in 1.86s`.
- `PythonSlicer scripts/slicer_mesh_io_formats_check.py` PASS. `real_lower` có 4 mặt suy biến nên chế độ chặt chặn xuất. Bản lưu thô STL có 466789 mặt, tự giao 26→22. `real_upper` xuất chặt, STL 347801 mặt, tự giao 118→118. Cả hai giữ nguyên đỉnh và mặt ở PLY/OBJ (tắt kiểm tự giao cho hai đuôi này), `ReviewGraph` không đổi.
- `AST_39_OK` trên 7 tệp Python của `main...HEAD`. `check_portability.py ivn slicer scripts` có 0 lỗi, `check_windows_readiness.py` có 0 phát hiện trên 258 tệp. `check_wp_gate.py --repo "$PWD" --wp V2-46 --base main` trả OK.
- `git diff --check 7c975b5..e07bb4a` sạch. Trước commit báo cáo, `git merge-tree --write-tree main HEAD` với main `d714fa6` trả 0, cây `4a83b355a1a9f7748d5ebc689b1a91a7ea71db50`.
- Đối chiếu D08, BSR `x/kb/K9_prosthetic_mesh_dossier.md`, `x/tech/functions.sqlite` (BSP_CAD 0x1805283f0, 0x180171850), `x/tools/output/inventory/unique_binaries.csv`, `01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml`. So cạnh chung ở `DentCraft/crates/dentcraft-mesh/src/topology.rs` và ghi float32 ở `DentCraft/crates/dentcraft-io/src/stl.rs`, `Dental-CBCT-Viewer/src/core/guideExport.ts`.
- Phạm vi macOS, không mở Slicer GUI, không chạy toàn bộ pytest. Chưa kiểm trên máy Windows hoặc nghiệm thu lâm sàng.

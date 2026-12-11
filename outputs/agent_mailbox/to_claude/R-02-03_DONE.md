# R-02-03 DONE — dossier BSR L3: cửa sổ máng, hốc sleeve/drill-stop, thickness/g, Ti-base + kênh vít, CSG mão
Dossier: `docs/research/R-02_R-03_bsr_dossier.md`. Chỉ nghiên cứu (không sửa code). Mức: L3 đọc binary/asm, chưa có L4 probe.
1. Cửa sổ máng = `guide::CBoxGenerator` hộp có hướng trừ ở mức voxel, nửa kích thước 0.5·(X,Y,Z), phép thử |x|<h nghiêm ngặt (`BSP!0x140b14680`, `0x140e0f650`). Mặc định BSP là X10/Y5/Z10 (`0x1406fbc80`). Chế độ tự sinh: mỗi 3 răng, kích thước 0.9·w_t × (1.5T+5) × max(2, 3T) (`0x140b540e0`).
2. Đã giải mã hàm phân loại voxel `BSP!0x140df77c0` (asm), 9 bước ưu tiên. Theo đó trụ `+0x4e8` là **hốc trừ cứng**, không phải "đường kính ngoài ống" như R-F/K18 ghi. Cần sửa cách hiểu trong K18.
3. Nguồn thickness đã tìm ra: QSettings `DefaultGuideThickness` mặc định 3.0, kẹp ≥0.5 (`0x14024b4f0`); endo 0.5. g = `rec0x4e2+0x578` ↔ `GuideTubeDistance` 0.2 [S mạnh]. Ống SW mặc định: trong 4.95, ngoài = trong + 2·2.7, cao 4.0, offset 9.0 (`0x1405e2b80`).
4. Drill-stop (`BSP!0x140b595d0`): có thêm trụ Ø đầu tay khoan (mặc định 9) và công thức hốc khác. Trường `+0x400` chưa rõ [CXM].
5. Trọng số undercut `0x140b107d0`: p6 = offset, p7 = offset + 3/res, p8 = 0.1 (asm).
6. Crown on Ti-base (`CAD!0x18013ec50`): cắt Ti-base ở h−0.05, đùn thẳng tới đỉnh +1.0 ("ống khói"), rồi carve theo thứ tự: A−B, ∪ min thickness (0.5 [0.05, 2.5]), − Ti-base, − kênh vít. Kênh vít mặc định bật.
7. Mã op carve (`CAD!0x1800577a0`): 0 Union, 2 A−B. Carve chỉ chạy trên vùng lân cận giao (dung sai 1.0); khi không giao, Union = ghép, A−B = giữ A.
8. ResolveCollisions: máy trạng thái chế độ 0/1/2 (tịnh tiến theo đối hàm / tịnh tiến rời láng giềng / co 0.5% mỗi vòng), mức L2.
Preset đề xuất (`bsr_observed`, cần bác sĩ duyệt): bảng dossier §6 (thickness 3.0, offset 0.2, g 0.2, lip 0.5, wall 2.7, cửa sổ, drill defaults, Ti-base min thk 0.5…).
WP code tiếp theo, contract test ở dossier §7:
- **WP-A** (`guide_body`, lõi): `WindowSpec` + hốc bậc thang seat/channel trong trường SDF, kèm 6 test giải tích.
- **WP-B** (lớp CAD): mão trên Ti-base + kênh vít bằng CSG trường hoặc VTK Slicer, kèm 5 test giải tích.
Còn mở: dấu trục trụ nửa vô hạn, `+0x400`, offset Ti-base L2, `narrowCurved`.

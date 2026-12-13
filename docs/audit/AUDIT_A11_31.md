# AUDIT-31: thanh tra độc lập nhánh `team/A11-31` (`3ca34c6`, codex1)

RESEARCH ONLY. Thanh tra: Claude (`claude/pro`), 13/12/2026. Chỉ thêm báo cáo, probe và thư DONE.

## Kết luận: **PASS để merge** (không có lỗi chặn `B*`), kèm lưu ý `M*`

PASS không có nghĩa tính năng giải va chạm đã dùng được trên ca thật. **M1 và M2 phải xử lý trước khi nối `resolve_collisions_bsr` vào pipeline/UI.** Đường một-click margin thì đã tới được UI (`min_points=1`).

## Phạm vi và merge
- `git diff 3b02a32...HEAD`: 9 file, +775/-26. Không đụng `review.py`, `report_guard.py`, `frames.py`.
- `git merge-tree --write-tree main HEAD`: không xung đột (tree `8798584e`), kể cả tracker JSON và `THIRD_PARTY.md`.
- `THIRD_PARTY.md`: commit DentCraft `70882f9` khớp clone; nội dung MIT và dòng bản quyền khớp `LICENSE-MIT`.

## Đối chiếu BSR / OSS
| Điểm | Nguồn đọc | Kết quả |
|---|---|---|
| Mặc định 0,005 / 0,005 / 1000 | `CAD!0x180105200` (`0x3ba3d70a`, `1000`) | Khớp |
| Ưu tiên đối hàm, dời theo hướng, co chỉ X quanh trọng tâm | `CAD!0x180106b10` | Khớp các ca nêu trong R-08. BSR giữ chế độ cũ ở ca không liệt kê; IVN lấy chế độ theo số bên chạm |
| Chuỗi codec | `BSP!0x141219610`, `0x1412196e0` (xem lướt), dossier K1 E1 | BSR dùng GDCM; IVN dùng GDCM làm dự phòng, cùng hướng |
| `required_thickness`, `polyline_distance` | DentCraft `crown.rs` | Khớp công thức |
| `_join_ring`, `_wall_profile`, `_wall_band` | DentCraft `margin.rs` | Khớp ràng buộc vòng, phí bỏ sector, cửa sổ 4 mẫu |
| Đề xuất một click | `margin.rs` `propose_pass` | Chỉ port lượt sector đầu: không tinh chỉnh trục, không lọc tia che khuất, không làm mịn, không thử tâm đỉnh trụ |

`CAD!0x180108510`, `0x180cac380` và `0x14121a340`, `0x141219c20` chỉ xác nhận tồn tại, không đọc kỹ. `contacts.rs` chỉ xem danh sách hàm (A11-31 không port).

## Đã kiểm và đạt
- DICOM: RLE có dấu 12/16 bit và J2K lossless qua pydicom lẫn GDCM khớp voxel; affine không đổi. RLE/J2K cụt, thiếu hoặc thừa frame, sai dtype đều bị từ chối (không trả volume).
- Mesh: PLY/OBJ round-trip đúng từng đỉnh/mặt; NaN, mặt suy biến toàn phần, file cụt bị từ chối.
- Margin: click đỉnh trụ có vai nay ra đúng bờ z=3 (bản `3b02a32` trả vòng sai hoặc lỗi). Click trên vai cho kết quả y hệt bản trước. `dentcraft` thiếu điểm vẫn lỗi.
- Crown: thiếu/sai mẫu thành trong, mẫu ngoài vỏ, vỏ hở hoặc lộn mặt, bề dày dưới sàn, không hội tụ đều raise; mesh đầu vào không bị sửa; không có settings thì giữ phân tích tĩnh, contact thiếu là `None` chứ không `0`.

## Lưu ý không chặn
- **M1 Tốc độ.** Hai khối răng kín cắt từ phân đoạn ca thật (46–95 nghìn mặt), một lần `_overlaps` mất **28,7 s** (real_lower) và **4,3 s** (real_upper). Chạy trọn `resolve_collisions_bsr` bị dừng sau 10 phút, chưa có kết quả. Cần SDF VTK C++ (đúng quyết định R-08 "signed distance VTK"), hiện là NumPy. Test của A11-31 chỉ dùng bao lồi nhỏ.
- **M2 Vỏ ngoài dời cả bờ cổ răng.** Probe: dời 0,1 mm thì bờ cũng lệch 0,1 mm so đáy mão cố định; không gọi `margin_seal_gap_mm`, chưa có bước MergeCrownWithCrownBottom. Không trần dời/co: kẹp hai bên lấn 4 mm vẫn trả `ESTIMATED` với bề rộng 10 → 1,99 mm (xfail). `CollisionResult` không báo tổng dời/tỉ lệ co. Một mẫu thành trong duy nhất cũng được chấp nhận.
- **M3** PLY nhị phân thừa một newline cuối nay bị từ chối; bản trước nhận (xfail).
- **M4** `load_mesh(strict=True)` không áp dụng cho STL (xfail).
- **M5 Margin một click.** (a) Chỉ đề xuất khi pháp tuyến·trục > 0,9; mặt nhai nghiêng hoặc mép nhai đi đường cũ và có thể trả vòng sai ở z=7 mà không lỗi (có từ trước, xfail). (b) UI chỉ hiện nhãn chung, không nói đây là vòng tự đề xuất. (c) Nhiễu 0,05 mm: lệch bờ tới 0,38 mm.
- **M6** Mẫu cách đều thành và mặt nhai: yêu cầu bề dày đổi theo thứ tự mặt (xfail).
- **M7** Mặt chạm khít, nghiêng so với hai trục tách: raise "iteration limit" (fail-closed, nhưng từ chối ca chạm hợp lệ).
- **M8** J2K hỏng giữa dòng mã (giữ đầu/cuối) được cả pillow lẫn GDCM giải im lặng, ~4096 voxel sai. Giới hạn của codec, đường pydicom cũ cũng vậy.
- **M9** `CollisionSettings`, `ThicknessProfile`, `write_mesh` chưa nối vào `CrownContactInputs`/pipeline/UI (CLAUDE.md mục "Chuyển giao vào luồng chạy chính"). Cần WP nối.

## Ca thật (PythonSlicer, UTF-8, `import ivn` trỏ worktree AUDIT-31)
| Kiểm | real_lower | real_upper |
|---|---|---|
| DICOM gốc so bundle (dữ liệu + affine) | khớp, 450 lát | khớp, 262 lát |
| RLE trên ROI 3×128×128, tắt handler pydicom | GDCM khớp | GDCM khớp |
| PLY/OBJ round-trip 2 lưới IOS của bundle | khớp | khớp |
| Nạp IOS gốc | 2 PLY, mỗi file cảnh báo 4 mặt suy biến | file gốc là STL, đường nạp STL không đổi |
| Margin một click trên IOS thô (preset bsr) | 4/4 fail-closed | 4/4 fail-closed |
| Margin một click trên khối răng phân đoạn | fail-closed (tự cắt) | fail-closed (đỉnh lặp) |
| Giải va chạm trên khối răng phân đoạn | không xong (M1) | không xong (M1) |

Chưa chạy: full suite, chuỗi GUI Slicer, Windows, nghiệm thu lâm sàng. `ReviewGraph` không bị sửa; chỉ được kiểm qua contract test.

## Test
- Nhánh: audit + DICOM K1 + mesh_io + margin_line + crown + a1131 → **210 passed, 1 skipped, 5 xfailed**.
- Cây merge với `main`: prosthetic + audit + a1131 + a1132 + margin + mesh_io + ios_close + contracts → **559 passed, 3 skipped, 5 xfailed**.
- `check_portability.py` → OK.

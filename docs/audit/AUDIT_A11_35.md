# AUDIT-35 · Thanh tra độc lập A11-35 (`53e5267` trên nền `6759dc7`), 13–14/12/2026

Người soi: Claude (`claude-sonnet-5-5`), khác hãng với người viết (Codex1). Soi `git diff team/AUDIT-33..team/A11-35`.
Không sửa code sản phẩm. Probe: `tests/test_audit_a1135.py`.

## Kết luận: PASS WITH FINDINGS

M1–M3 của AUDIT-33 đã đóng. Không tìm thấy đường làm ra cận dưới RBH "an toàn" sai do diff này.
Phần khảo sát mào xương mới nối có hai góc chết (B2, B3) làm mất cảnh báo trong im lặng. Nên sửa
trước khi coi việc "không có cảnh báo" là có nghĩa.

| Mảng | Kết luận |
|---|---|
| M1: nối `RidgeProbe` vào Bước 3, hiện `lift.note` | Đóng; B2, B3, B4 |
| Xóa mốc GV khi đổi ca, thiếu một phần mốc | PASS |
| M2: chặn mặt nạ xoang chạm 6 mặt ảnh, thông báo tiếng Việt | Đóng; B1, C2 |
| M3: số nguyên JSON quá lớn, gỡ 3 xfail | PASS |
| Tracker | Trung thực với phạm vi đã nối; C5 |

## Phát hiện

Mỗi mục B có một test `xfail(strict=True)`.

- **B2 (vừa, mới lộ do A11-35). Không có gì buộc mào được khảo sát phải là mào tại vị trí implant.**
  Probe nhận cụm xương đầu tiên nó gặp, không so độ sâu với platform hay `crest_point_lps` của RBH.
  Phantom có ổ nhổ: lùi 3 mm thì cảnh báo; thêm một bản xương phía thân răng (như răng đối) và lùi 7 mm
  thì ghi chú chỉ còn "ESTIMATED · cần bác sĩ duyệt", giống như đã khảo sát và không thấy gì.
  Trên `real_lower` (pose kéo thử), lùi 8 mm bắt một cấu trúc ở **-6,5 mm** so với platform, trong khi
  lùi 1–3 mm bắt mào ở +1,5 mm. Ở các mốc đã thử, ca thật vẫn bật cờ, nhưng cờ đó nói về cấu trúc sai.
  Đề xuất: so `origin + peripheral_bone_depth_mm` với mào RBH; lệch quá dung sai thì từ chối khảo sát,
  và hiện độ sâu mào tìm được cho bác sĩ.
- **B3 (vừa). Tiêu chí "thiếu vỏ mào" trở thành rỗng khi GV xốp thấp.** Mặt nạ xương là `GV ≥ 600`,
  vỏ là `ratio ≥ 1,35`. Khi `khí + 1,35 × (xốp − khí) ≤ 600` thì mọi voxel xương đều là "vỏ", cờ thiếu vỏ
  không thể bật (chỉ còn cờ lõm tâm). Với khí −850 thì ngưỡng rỗng là xốp ≤ 224. Trên hai ca mẫu (khí = phân vị 1)
  là xốp ≤ 170 và ≤ 185. `real_lower`, lùi 1–2 mm: xốp 100 không cảnh báo, xốp 300 cảnh báo.
  Đề xuất: ngưỡng vỏ ≤ ngưỡng xương thì ghi "không đánh giá được vỏ mào".
- **B1 (vừa, có từ A11-33). Chặn M2 chỉ thấy mặt nạ đã cắt theo ROI.** Cùng phantom, khí nối tới mặt x
  của ảnh: ROI tới đúng voxel cuối thì từ chối; ROI ngắn hơn một voxel thì vẫn trả thể tích 3,5 mm³ dù
  xoang bị ảnh cắt. ROI vượt ảnh bị từ chối nên bác sĩ phải thu ROI, dễ để hụt mép vài voxel. Đề xuất: mặt nạ chạm
  mặt ROI thì từ chối hoặc nở vùng liên thông tới mặt ảnh để kiểm.
- **B4 (nhỏ). Kết quả khảo sát bị bỏ khi nâng xoang lỗi sau bước audit.** Phantom có ổ nhổ, chiều cao
  50 mm: UI ghi "Chưa khảo sát vỏ mào và ổ nhổ răng", không còn "kiểm tra ổ nhổ răng". RBH vẫn bị xóa
  (fail closed), chỉ sai thông tin.

### Advisory

- **C1.** Test và bảng đáp án của A11-35 dùng GV xốp = 950, đúng bằng GV bản xương, nên `ratio = 1` và cờ
  luôn bật, kể cả trên bản xương nguyên vẹn. "Nghi thiếu vỏ mào" trong
  `test_coronal_probe_does_not_move_platform_or_hide_socket_warning` không chứng minh phát hiện được ổ nhổ.
  Probe của audit dùng GV xốp 400 và kiểm cả hai chiều (có ổ thì cảnh báo, nguyên vẹn thì không).
- **C2.** Thông báo FOV đã tiếng Việt, nhưng các lỗi khác vẫn ra UI bằng tiếng Anh thô, ví dụ
  "Planned sinus lift envelope exceeds volume FOV — fail closed" và nhiều `SinusError`. Có từ trước.
- **C3.** `register_sinus_step.get_implant` nay dùng `current_real_pose()` cho ca thật. Đây là đổi hành vi
  (bật khối nâng xoang, tắt nút đặt điểm mào khi có pose) mà DONE không nêu. Chạy thật không thấy lỗi.
- **C4.** A1 của AUDIT-33 còn nguyên: trên hai ca thật, với xốp ≥ 300, mọi khảo sát chạy được đều bật cờ.
  Chưa đo được tỷ lệ báo động giả. UI chưa có cách chọn mốc GV từ ảnh.
- **C5.** `docs/PARITY_BACKLOG.md` không được cập nhật cho phần còn thiếu (FSP chưa vào planner/UI,
  nguồn mốc GV).

## Đã kiểm và đạt

- M2: một voxel khí trên từng mặt trong 6 mặt (lưới dị hướng 0,4 × 0,5 × 0,6) bị từ chối; lùi vào một
  voxel thì chạy. Qua `run_sinus_step`, khí liên thông tới ±x, ±y, ±z đều ra thông báo tiếng Việt.
- Biên ROI của khảo sát: tại mặt phía thân răng nhận lùi 7,25 mm, từ chối 7,26 mm; tại mặt bên nhận ROI
  4,5 mm, từ chối 4,4 mm (đúng bằng bán kính 2 + nửa voxel). Điểm trong hoặc sát xương bị từ chối, RBH bị xóa.
- Panel: đổi ca, gỡ volume, không volume, đóng scene đều xóa khoảng lùi và hai mốc GV; bấm chạy ngay sau
  khi đổi ảnh mà shell chưa refresh cũng xóa trước khi đọc. Đổi pose chỉ xóa khoảng lùi. Thiếu một phần,
  NaN, vô hạn, khoảng lùi ≤ 0, GV đảo đều từ chối.
- M3: số nguyên 309, 400, 5000 chữ số, cả hai dấu, ở loader thường và FSP đều ra `CatalogError`
  (5000 chữ số đi qua nhánh `ValueError` của trình đọc JSON).
- `tests/test_audit_a1133.py`: ba marker xfail của M1–M3 đã gỡ, chạy đạt. Test M1 chỉ tìm chuỗi tên
  trong mã; bằng chứng luồng chạy nằm ở `test_sinus_step.py` và probe này.

## Đã chạy (macOS)

- Nhóm 7 tệp yêu cầu + probe mới: 245 passed, 4 xfailed (B1–B4).
- Toàn bộ `tests slicer/ImplantVN/tests` (`-n 4`): 3438 passed, 41 skipped, 7 xfailed (G1–G3 và B1–B4), 0 fail (772 s)
- `scripts/check_portability.py`: 0 vi phạm.
- Slicer 5.8.1, UTF-8, `scripts/slicer_e2e_real_chain.py`: `real_lower` PASS (STL 14132 mặt, PDF 23890 byte),
  `real_upper` PASS (STL 17892 mặt, PDF 23656 byte).
- Probe Slicer tạm (không commit) trên cả hai ca: Bước 4 → 7 (kéo pose) → 3, khối nâng xoang bật, khảo sát
  ở 6 khoảng lùi × 4 mốc xốp trên mặt nạ ngưỡng 600; mốc nhập ở ca trước không còn khi sang ca sau.
  Pose là pose kéo thử, không phải vị trí lâm sàng; chưa chạy trọn nâng xoang trên ca mẫu.
- Đối chiếu nguồn chỉ cho B3: `dentistry-implant-planner/dentistry/ridge.py` (tỷ lệ 1,35; có nhánh dự phòng
  khi không thấy vỏ). Không đọc lại BSR vì audit không đổi thuật toán.
- Chưa chạy Windows, chưa nghiệm thu lâm sàng.

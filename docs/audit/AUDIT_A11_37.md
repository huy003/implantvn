# AUDIT-37 · Thanh tra độc lập A11-37 (`3f0d814` trên nền `c36ea46`), 14/12/2026

Người soi: Claude (`claude-sonnet-5-5`), khác hãng với người viết (Codex). Soi `git diff team/AUDIT-35..team/A11-37`.
Không sửa code sản phẩm. Probe: `tests/test_audit_a1137.py`.

## Kết luận: PASS WITH FINDINGS (nên sửa E1 và E2 trước khi merge)

B1–B4 đã đóng đúng theo đề bài AUDIT-35. Bản sửa B1 và B2 kéo theo ba hệ quả mới.
Không tìm thấy đường cho ra cận dưới RBH "an toàn" sai.

| Mục | Kết quả |
|---|---|
| B1 khí liên thông tới mặt ảnh gốc | Đóng; sinh E1, E2 |
| B2 đối chiếu độ sâu mào với RBH, 2,5 mm | Đóng; sinh E3 |
| B3 ngưỡng vỏ ≤ ngưỡng xương | PASS |
| B4 giữ cảnh báo khi nâng lỗi sau audit | PASS |

## Biên đã thử

- B1: hầm khí đi ra khỏi ROI, vòng lại, tới mặt `k_max` thì từ chối; dừng trước mặt 1 voxel thì chạy.
  Sáu hướng ±x/y/z đã có test của A11-37. Đọc code: chỉ lan theo 6 liên thông, cùng ngưỡng khí; không thấy
  đường hở nào khác được xét ngoài vùng liên thông từ mặt nạ đã chọn. Phép kiểm nằm ở `sinus_step`,
  không nằm trong `simulate_sinus_lift` (hiện chỉ có `sinus_step` gọi).
- B2: lệch 2,4 và 2,5 mm được nhận, 2,6 mm bị từ chối, cả hai dấu, khoảng lùi 1 và 6 mm không đổi cửa sổ.
  Bản xương đối trên phantom có ổ nhổ (ba vị trí) không còn thay được mào trong im lặng.
- B3: ngưỡng xương 599 đánh giá được, 600 và 601 không (ngưỡng vỏ 600). Đầu-cuối với ngưỡng vỏ
  598,65 / 600 / 601,35 cho đúng nhãn và RBH `UNKNOWN`. Nâng lỗi sau đó vẫn giữ nhãn.

## Phát hiện

Mỗi mục có test `xfail(strict=True)`.

- **E1 (cao, hồi quy do A11-37).** `run_sinus_step` trả về ngay khi phép kiểm B1 từ chối
  (`sinus_step.py`, khối `require_connected_air_in_fov`), trước khi đo RBH và độ nhô implant.
  Trên phantom: tắt nâng xoang thì hiện "implant vượt đáy 7 mm" và RBH tham khảo 4 mm; bật lên thì cả hai
  biến mất, không có `protrusion_error` hay `rbh_reason`, ổ nhổ cũng không được khảo sát.
  Trên `real_upper` (một hốc khí bị cắt ở đỉnh ảnh, không chắc là xoang) RBH tham khảo 0,70 mm cũng mất.
  Đề xuất: đo RBH và độ nhô trước, chỉ chặn phần mô phỏng nâng; thêm test giữ hai số đó.
- **E2 (vừa đến cao).** Phép lan không phân biệt "xoang bị cắt" với "xoang thông ra mũi". Phantom xoang
  trọn vẹn, có lỗ thông → hốc mũi → mặt ảnh: bị từ chối với câu "Mặt nạ xoang chạm biên ảnh CBCT", trong khi
  mặt nạ không chạm. Giải phẫu bình thường có lỗ thông xoang, nên ảnh đủ rộng và lỗ thông đủ lớn để phân giải
  sẽ bị khóa nâng xoang. **Chưa kiểm được trên ca thật**: cả hai ca mẫu không cho một xoang trọn vẹn đo được.
  Đề xuất hướng AUDIT-35 đưa ra ("nở vùng liên thông tới mặt ảnh") chính là nguồn của hệ quả này.
  Theo luật "gắn cờ, không cản trở", nên giữ mô phỏng `ESTIMATED`, RBH `UNKNOWN`, và ghi đúng rằng khí
  liên thông tới biên ảnh. Cần Lead/Owner chốt chính sách, vì test AUDIT-35 đang đòi từ chối hầm khí mỏng.
- **E3 (vừa).** Mốc so của B2 là xương đầu tiên **từ platform về phía chóp** trên tia tâm. Khi platform nằm
  trong khoảng rỗng (ổ nhổ, tủy thưa dưới ngưỡng 600), mốc đó là đáy ổ hoặc sàn xoang, không phải mào.
  Ổ sâu 3 và 4 mm: từ chối với câu "Kiểm tra lại khoảng lùi" và mất câu "Cần kiểm tra ổ nhổ răng"
  (ổ 1,5 và 2,5 mm vẫn hiện). Đổi khoảng lùi không giải quyết được. Vẫn fail closed.
  Đề xuất: khi lệch cửa sổ, giữ cờ ổ nhổ/lõm tâm trong ghi chú và nêu khả năng platform nằm trong ổ.

### Advisory

- Vỏ mào mỏng ≤ 1,0 mm trên tủy dưới ngưỡng: đầu dò không thấy đoạn xương đủ dài, chỉ báo
  "Không khảo sát được mào xương" (có từ A11-35).
- Voxel NaN bị coi là thành chắn khi lan khí (đọc code, DICOM số nguyên không gặp).
- 2,5 mm là giả định kỹ thuật, chưa có ngưỡng lâm sàng (A11-37 đã ghi).

## Đã chạy (macOS)

- 9 tệp được yêu cầu: 287 passed, 4 xfailed (E1, E2, E3 × 2). Không chạy full suite theo đề bài.
- `scripts/check_portability.py`: 0 vi phạm.
- Slicer 5.8.1, UTF-8, `scripts/slicer_e2e_real_chain.py`: `real_lower` PASS (STL 14132 mặt, PDF 23824 byte),
  `real_upper` PASS (STL 17892 mặt, PDF 23649 byte). Kịch bản này không chạy bước xoang.
- Probe `PythonSlicer` tạm (không commit), `run_sinus_step` tắt/bật nâng xoang trên các hốc khí của cả hai ca,
  ROI thu còn 16 × 16 × 14 mm: hốc chạm đỉnh ảnh bị từ chối, hốc kín đi tiếp; không ca nào nâng thành công.
  Seed và pose là giả định, không phải vị trí lâm sàng. Phép kiểm B1 mất dưới 0,06 s mỗi lần.
- Không đọc lại BSR/OSS vì audit không đổi thuật toán. Chưa chạy Windows, chưa nghiệm thu lâm sàng.

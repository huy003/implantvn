# AUDIT-40 · Thanh tra độc lập A11-40 (`2ad2df3` trên nền `b241f7c`), 14/12/2026

Người soi: Claude (`claude-sonnet-5-5`), khác hãng với người viết (Codex). Soi `git diff team/AUDIT-37..team/A11-40`.
Không sửa code sản phẩm. Probe: `tests/test_audit_a1140.py` (177 passed, 5 xfailed).

## Kết luận: PASS WITH FINDINGS (không mục nào chặn merge)

E1, E2, E3 đã đóng đúng theo phạm vi AUDIT-37. Không tìm thấy đường cho ra cận dưới RBH "an toàn" khi
mặt nạ hoặc khí liên thông chạm biên ảnh và nâng xoang đang bật. F1 và F2 lệch về phía chặn. F3 là lỗi có
từ trước, lệch về phía không cảnh báo, nên đưa vào WP kế tiếp.

| Mục | Kết quả |
|---|---|
| E1 bật/tắt nâng xoang khi bị từ chối | PASS. 24 cặp (6 hướng × ổ nhổ × 2 loại spec) và 24 cặp cổ nối giữ nguyên RBH tham khảo, lý do, độ nhô, `protrusion_error` |
| E2 hầm ra thẳng biên | PASS. Rộng 1, 2, 3, 5 voxel, 6 hướng, lệch trục đều bị chặn |
| E2 cổ nối tới khoang khí thứ hai | 1×1 và 2×2: `ESTIMATED`, RBH `UNKNOWN`, hai cận `None`. 3×3: chặn (F1). Đúng cho cả lưới dị hướng 0,4×0,5×0,6 |
| E3 ổ nhổ 3–4 mm, bán kính 0,5–1,5 mm | PASS. Giữ cảnh báo ổ nhổ và gợi ý khoảng rỗng, không nâng |
| E3 ổ nhổ rộng hơn đĩa dò | Không cảnh báo (F3, có từ trước) |

## Phát hiện (mỗi mục có test `xfail(strict=True)`)

- **F1 (trung bình, giới hạn của E2).** `_separate_outlets` coi chỗ nối là "hẹp" khi rộng ≤ 2 voxel. Từ 3 voxel trở
  lên, lõi co một lớp đi xuyên qua và kết quả là chặn. Ngưỡng theo mm vì thế đổi theo cỡ voxel: lưới 0,5 mm cho qua
  cổ 1,0 mm, lưới 0,2 mm (`real_lower`) chỉ cho qua ≤ 0,4 mm. Theo hiểu biết giải phẫu chung (chưa đối chiếu BSR hay
  tài liệu), lỗ thông xoang thông thoáng thường rộng hơn mức đó, nên trên CBCT thật phần lớn xoang có khí thông ra biên
  vẫn bị chặn. Cờ cảnh báo mới hiếm khi được dùng. Đề xuất: đặt bề rộng theo mm, gắn nhãn preset, chờ bác sĩ duyệt.
- **F2 (thấp).** Hạt nằm ở voxel sát vách không thuộc lõi (`core[seed]` sai) nên cùng một ảnh đổi từ cảnh báo sang chặn.
  Thông báo không gợi ý dời hạt. Đề xuất: lấy thành phần lõi nối với hạt, hoặc nhắc đặt hạt giữa khoang.
- **F3 (trung bình, có từ trước A11-40; chạy lại trên `team/AUDIT-37` cho cùng kết quả).** Ổ nhổ có bán kính từ 2,5 mm
  (rộng hơn đĩa dò 2,0 mm) sâu 2,5–3,5 mm: platform (sâu 1,5 mm) nằm trong khoảng rỗng, mào tìm được ở đáy ổ, lệch
  +1,0 đến +2,0 mm nên lọt cửa sổ 2,5 mm. Mô phỏng vẫn chạy, không có cảnh báo ổ nhổ hay khoảng rỗng. Ổ răng cối thật
  thường cỡ này. RBH vẫn là phần xương còn lại (đúng số), hai cận vẫn `UNKNOWN` trên phantom. Đề xuất: kiểm riêng voxel
  tại platform có phải xương không, độc lập với đĩa dò.

## Giới hạn chấp nhận được (đã ghim bằng test thường)

- Hầm nở dần 1×1 → 2×2 → 3×3 tới biên được đọc là khoang thứ hai: `ESTIMATED`, không chặn.
- Xoang bị cắt nằm sau vách ngăn có cửa sổ ≤ 2 voxel cũng ra `ESTIMATED`. Lưới không phân biệt được với lỗ thông.
- Nhánh cảnh báo chỉ chạy khi ROI dừng trước mặt ảnh. ROI chạm mặt có khoang thứ hai thì mặt nạ chạm biên và bị chặn.

## Ghi nhận nhỏ

- Khi từ chối vì lệch cửa sổ mà không nghi ổ nhổ, `ridge_note` không còn câu "Khảo sát mào xương UNKNOWN."; lý do vẫn
  nằm ở `lift_error`.
- Hạt đặt nhầm trong khí ngoài mặt: phép kiểm lan ra toàn ảnh, mất 18,2 s (`real_lower`, 136 triệu voxel) và 7,7 s
  (`real_upper`) trước khi chặn. A11-37 dừng ngay ở mặt đầu tiên.

## Kiểm chứng

- Nhóm 9 tệp theo đề bài và `test_audit_a1140.py`: 416 passed, 5 xfailed. `test_sinus_lift_extra.py`: 23 passed.
  `tests/test_audit_a1137.py` không còn `xfail`. Không chạy full suite theo đề bài.
- `import ivn` trỏ đúng worktree `AUDIT-40`. `scripts/check_portability.py`: 0 vi phạm.
- Slicer 5.8.1, UTF-8, `scripts/slicer_e2e_real_chain.py`: `real_lower` PASS (STL 14132 mặt, PDF 23826 byte),
  `real_upper` PASS (STL 17892 mặt, PDF 23656 byte). Kịch bản này không chạy bước xoang.
- Probe `PythonSlicer` tạm (không commit) trên mảng CBCT của hai ca: bật/tắt nâng xoang không lệch số đo ở hốc nào;
  `real_lower` chặn 4/4 lượt, `real_upper` 1 lượt chặn, 2 lượt hốc kín đi tiếp; không lượt nào nâng thành công.
  Hạt và pose là giả định, không phải vị trí lâm sàng, nên không kiểm được nhánh `ESTIMATED` trên ca thật.
- Không đọc lại BSR/OSS vì audit không đổi thuật toán. Chưa chạy Windows, chưa nghiệm thu lâm sàng.

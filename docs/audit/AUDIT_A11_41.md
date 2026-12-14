# AUDIT-41 · Thanh tra độc lập A11-41 (`13f1f64` so với `main` `04e940a`), 14/12/2026

Người soi: Claude (`claude-sonnet-5-5`), khác hãng với người viết (Codex). Không sửa code sản phẩm.
Probe: `tests/test_audit_a1141.py` (34 passed, 7 xfailed strict). Dữ liệu trong test đều là synthetic.

## VERDICT: FAIL (P0: 0 · P1: 1 · P2: 3)

F3 đóng đúng. F1 đúng trên lưới có bước "tròn". Nhánh cảnh báo (ESTIMATED) vẫn mở cho xoang bị cắt không qua cổ nối
nào, và trên lưới mịn A11-41 làm việc đó xảy ra nhiều hơn `main`. Không tìm thấy trường hợp nào tự sinh cận dưới RBH.

## P1 · Mảnh lõi vụn được coi là "khoang", phần xoang bị cắt được coi là "khoang thứ hai"

`ivn/sinus_lift.py`, `_separate_outlets`: không kiểm kích thước của buồng chứa hạt cũng như của buồng ở biên. Chỉ cần
lõi của hạt là một mảnh rời không chạm lớp `inner`, thân xoang bị cắt trực tiếp bởi mặt ảnh trở thành "outlet" hợp lệ
và hàm trả `True` (cảnh báo, cho mô phỏng nâng xoang).

| Phản ví dụ | Kết quả |
|---|---|
| Khoang cắt rộng, thêm 6 voxel không phải khí quanh hạt, lưới 0,2 và 0,5 | WARN (đúng phải chặn). `main` cũng WARN |
| Như trên qua `run_sinus_step` | Nâng xoang được mô phỏng trên xoang bị cắt |
| Khoang cắt rộng, thành nhám 10 % voxel, 800 hạt cùng mặt nạ | Lưới 0,2: WARN 143 (`main` 10). Lưới 0,5: 18 (`main` 10) |
| Ống thẳng xiên ra biên, không có khoang thứ hai (0,35 và ⌀1,0; 0,5 và ⌀1,4) | WARN. `main` cũng WARN ở hai ca này |
| Ống xiên ngẫu nhiên, lưới 0,2 (150 ống) | WARN tới ⌀1,13 mm (`main` tới ⌀0,64) |

Trên `real_upper`, hốc khí bị cắt ở đỉnh ảnh (`k+`), gọi `require_connected_air_in_fov` với hạt lấy ngẫu nhiên:

| Hốc (nhãn thành phần khí ≤ −400) | A11-41 WARN | `main` WARN | Ví dụ buồng chứa hạt / lõi lớn nhất |
|---|---|---|---|
| 263 (5809 voxel) | 25/279 | 6/279 | 206 / 3207 voxel |
| 467 (3634 voxel) | 6/200 | 0/200 | 9 / 2131 voxel, hạt ngoài lõi (đường mới của F2) |
| 421 (2115 voxel) | 14/233 | 5/233 | 14 / 1199 voxel |

Cùng một hốc, đa số hạt cho "chặn", một số cho "cảnh báo". Tuyên bố F2 "kết quả không phụ thuộc vị trí hạt" và
tuyên bố "giữ chặn khoang bị cắt rộng" của `A11-41_DONE.md` không đúng. Lỗ hổng gốc có từ A11-40 (AUDIT-40 đã bỏ sót).
Giới hạn mức hại: kết quả vẫn mang nhãn `ESTIMATED`, RBH `UNKNOWN`, hai cận `None`.

Hướng sửa (chưa thử): yêu cầu buồng chứa hạt và từng buồng ở biên, sau khi giãn lại có điều kiện, đủ lớn so với
`air_mask`; hoặc tắt nhánh cảnh báo (chặn) cho tới khi có cách phân biệt. Ngưỡng kích thước cần gắn nhãn preset.

## P2

1. **Sai số dấu phẩy động đúng trên `real_lower`.** Spacing z là `0.20000000000000107`, `floor(1.0/s) = 4`, nên cổ
   đúng 1,0 mm hẹp theo z bị chặn (x, y cho 5). Lệch về phía chặn. Sửa: cộng dung sai tương đối trước `floor`.
2. **Nhãn nguồn sai.** `outlet_preset_source="bsr_observed"` nhưng BSR K5 không có ngưỡng này (`note_vi` và DONE tự
   ghi vậy). 1,0 mm suy từ phép thử AUDIT-40 (2 × 0,5 mm). Nên là `ivn_synthetic_check`. DONE ghi nhãn đặt "theo WP":
   Lead/Owner quyết.
3. **F3 báo "khoảng rỗng" khi platform nằm trong xương mật độ thấp.** Phép kiểm dùng mặt nạ ≥ 600 GV. Trên các cột dò
   dưới hốc khí của hai ca thật (không phải vị trí sống hàm lâm sàng), platform sâu 2 mm dưới lần vào xương đầu tiên
   bị báo ở 5/5 (`real_lower`) và 11/12 (`real_upper`) lượt có điểm trong ROI. Lệch về phía an toàn, nhưng bác sĩ sẽ gặp
   cảnh báo "ổ nhổ răng" trên xương xốp lành. Platform trên mào từ nửa voxel trở lên cũng nhận cùng câu này.

## Đã kiểm và chấp nhận

- F3: platform ra ngoài xương 1 voxel, trục nghiêng 10/20/35°, tắt nâng, không khảo sát mào, khảo sát mào lỗi: đều
  cảnh báo và bỏ cận (kiểm bằng cận giả lập 5,0/4,8 vì phantom gốc luôn cho cận `None`, nên các test của A11-40/41
  không tự quan sát được việc bỏ cận). Vỏ mỏng trên khoảng rỗng và khoảng rỗng dưới sàn xoang với platform trong
  xương: không trả chiều cao nào. Platform có tâm voxel ngoài ROI: báo mở rộng ROI.
- F1: lưới 0,2 × 0,4 × 0,8 đúng theo mm ở 6 hướng. Cổ tròn xoay ngẫu nhiên: ⌀0,8/1,0 cảnh báo, ⌀1,8 chặn
  (⌀1,4 còn cảnh báo 57/60 trên lưới 0,5 do lấy mẫu voxel). Thiếu bề rộng thì chặn. Bề rộng không hợp lệ bị từ chối.
- `tests/test_audit_a1140.py`: chỉ gỡ 3 decorator `xfail` và sửa docstring, không nới assertion.
- Trích dẫn OSS (`ridge.py`, `cc_filter.py`, `border_core_to_instances.py`) có đúng nội dung ở dòng nêu. K5 không có
  ngưỡng lỗ thông (grep). Không đọc lại `functions.sqlite`/archive vì không phát hiện tuyên bố nào phụ thuộc vào chúng.

## Giới hạn ghi nhận

- Liên thông 6 hướng: khí chỉ chạm nhau ở đỉnh voxel được coi là tách rời (có từ A11-35, đã ghim bằng test).
- "Hẹp" đo theo trục lưới: khe mỏng 1 voxel nhưng rất dài cũng tính là cổ hẹp (suy từ code, chưa chạy riêng).

## Kiểm chứng

- `import ivn` trỏ đúng worktree `AUDIT-41` ở `.venv` và PythonSlicer 3.9.10.
- `.venv`, nhóm 46 tệp sinus/graft/RBH/audit/sinus_step: 1782 passed, 18 skipped, 8 xfailed (7 của AUDIT-41, 1 của
  AUDIT-39), chạy trước khi ghim hạt `default_rng(0)` trong một test; tệp đó chạy lại: 34 passed, 7 xfailed.
- PythonSlicer không có pytest (bản trong `.venv` không chạy trên 3.9). Chạy bằng trình thay thế tối thiểu:
  `test_audit_a1140` 182 passed; `test_audit_a1141` 34 passed, 7 xfailed; `test_audit_a1135` 26 passed, 22 ca cần
  fixture `tmp_path`/`panel` không chạy được. Các tệp còn lại chỉ chạy ở `.venv`.
- Ca thật (`run_sinus_step`, PythonSlicer, UTF-8, hạt và pose giả định, ROI thu cho nằm trong ảnh): số RBH tham khảo
  bật/tắt nâng khớp ở mọi lượt, không có cận dưới nào được trả. `real_lower` không lượt nào nâng thành công.
  `real_upper` nâng thành công 4 lượt ở một hốc kín không chạm biên (212, 3,3 mm³); không xác định đó là xoang.
  Cảnh báo cổ nối xuất hiện 3 lượt ở hốc 263 (bảng P1), chưa tới mức mô phỏng thành công.
- Không chạy `slicer_e2e_real_chain.py`, không chạy full suite, chưa chạy Windows, chưa nghiệm thu lâm sàng.

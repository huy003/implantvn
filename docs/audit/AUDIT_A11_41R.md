# AUDIT-41R · Tái thanh tra bản sửa A11-41 (`3615fdf`), 14/12/2026

VERDICT: PASS (P0: 0 · P1: 0 · P2: 1 tồn dư, có từ trước · P3: 4). Đủ điều kiện merge `team/A11-41` lên `main`.

Người soi: Claude (`claude-sonnet-5-5`), khác hãng với người viết. Không sửa `config/`, `ivn/`, `slicer/`.
Probe mới: `tests/test_audit_a1141r.py` (synthetic). Phạm vi đọc: `git diff 13f1f64..3615fdf`, `main..3615fdf`.

## Đóng các phát hiện của AUDIT-41

| Mục | Kết quả |
|---|---|
| `tests/test_audit_a1141.py` so với `ef41752` | Chỉ gỡ 5 decorator `xfail` (7 ca). Không đổi assertion, không xóa ca |
| P1 mảnh lõi vụn | Đóng. 263/467/421: 0 WARN trên 400 hạt mỗi hốc (`main`: 18/2/3) |
| P2a sai số `floor` | Đóng. Bội số k = 1..1000 của spacing 0,05..0,4 (kể cả giá trị lệch 1e-15) giữ đúng k |
| P2b nhãn nguồn | Đóng. Preset và code đều dùng `ivn_synthetic_check`, `bsr_observed` bị từ chối, panel hiện `note_vi` |
| P2c khoảng rỗng / xương xốp | Đóng. 234 tổ hợp GV × độ cao × (tắt, nâng, khảo sát mào) với cận giả lập 5,0/4,8: 0 ca dưới 600 GV còn cận |

## Kết quả tấn công `_separate_outlets`

- Nhiễu hạt ngẫu nhiên 0,5–7 % trên khoang cắt rộng, 4 bước lưới, 180 hạt mỗi tổ hợp: 0 WARN (`main` 3/180 ở 7 %).
- Ống xiên ngẫu nhiên có 1–5 nhánh cụt, không có khoang thứ hai: 271/271 ống thông biên bị chặn.
- Hốc phụ trong nối khoang cắt qua khe: bán kính 5–8 voxel bị chặn (`main` cho WARN).

## P2 · Tồn dư: vách ngăn có khe đọc như lỗ thông (có từ A11-40, `main` cũng vậy)

Khoang cắt rộng chia hai bởi vách mỏng có khe 2×2 voxel: hạt ở ngăn không chạm biên, chiếm từ khoảng 14–19 % vùng
khí, cho WARN và mở mô phỏng nâng; hạt ở ngăn chạm biên thì chặn. Về tô-pô trường hợp này giống hệt xoang thông ra
đường thở qua lỗ thông, phép thử trên lưới không phân biệt được. Ngưỡng 5 % chỉ loại ngăn nhỏ. So với `main`, cổ
3–5 voxel ở 0,2 mm nay cũng được coi là hẹp (đúng yêu cầu F1). Giới hạn mức hại: `ESTIMATED`, hai cận RBH `None`,
cảnh báo yêu cầu kiểm tra lỗ thông và phạm vi ảnh. Không chặn merge. Lead/Owner quyết có giữ nhánh cảnh báo này.

## P3

1. **Lưới điểm một lớp cắt đứt lõi.** Bỏ voxel theo đường chéo chu kỳ 6 trên đúng một lớp (khoảng 1/6 lớp đó) làm
   khoang cắt rộng thành WARN (`main` chặn ở 0,2/0,25 mm). Mẫu nhân tạo, nhiễu ngẫu nhiên không tạo ra. Ghim bằng
   `xfail` strict.
2. **Spacing float32.** 0,2000000029802 mm cho giới hạn 4 voxel, cổ 5 voxel bị chặn. Lệch về phía chặn, đúng số học.
3. **Câu chữ GV trung gian.** Mô hạt viêm hoặc cục máu đông 101–599 GV trong ổ mới nhổ sẽ được gọi là "có thể là xương
   xốp", không kèm "ổ nhổ răng". Cận vẫn bị bỏ. Bác sĩ cần xem lát cắt như lời nhắc ghi.
4. **Phụ.** `_separate_outlets` còn mặc định `min_core_fraction=0.05` trong chữ ký (luồng chính truyền từ preset). Mẫu số
   là toàn bộ khí liên thông nên xoang thông ra đường thở lớn có thể bị chặn (suy từ code, chưa đo trên ca thật).

## Ca thật (PythonSlicer 3.9, UTF-8, hạt và pose giả định)

- `real_lower` (spacing z 0,20000000000000107, giới hạn 5/5/5): 240 hạt trên 4 vùng khí chạm biên, 0 WARN.
  `run_sinus_step` 16 lượt: 0 nâng thành công, 0 cận.
- `real_upper` (0,35 mm, giới hạn 2): 40/1080 WARN (`main` 37/1080), đều ở ba hốc nhỏ 314/814/2149 voxel.
  `run_sinus_step` 15 lượt chung: 0 nâng, 0 cận.
- Ba hốc, cột dò +2 mm, ROI thu theo đỉnh ảnh: 263 40/40 chặn, 421 40/40 chặn (35 lượt báo ROI), 467 chỉ 1 lượt có cột
  xương (chặn). Không WARN, không cận. Lượt này không tái lập được mô phỏng nâng nào ở hốc 212.

## Kiểm chứng

- `import ivn` trỏ đúng worktree `AUDIT-41R` ở `.venv` và PythonSlicer.
- 26 tệp sinus/graft/RBH/K11/audit: `.venv` 1322 passed, 18 skipped, 2 xfailed. PythonSlicer (pytest 8.4.2 đặt ở `/tmp`)
  1390 passed, 18 skipped, 3 xfailed; số dôi là do `test_audit_a1141r.py` bị liệt kê hai lần.
- `check_portability.py`: 0 vi phạm. Trích dẫn `quality.py` (≥5 %) đúng nội dung; K5 không có ngưỡng lỗ thông (grep).
- Không chạy full suite, không chạy `slicer_e2e_real_chain.py`, chưa chạy Windows, chưa nghiệm thu lâm sàng.
